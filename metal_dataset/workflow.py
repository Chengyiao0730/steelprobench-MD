"""Resumable parallel multi-agent extraction workflow on top of LangGraph.

Key pipeline stages and guarantees:
  1. Concurrent XML-to-JSON conversion and deterministic steel pre-screening.
  2. Agent 1 (``main_agent``) base extraction followed by immediate deterministic
     pruning of records missing required mechanical/composition fields.
  3. Lazy post-Agent-1 figure downloading (parallel per paper, skipped for
     screened-out articles) executed concurrently with Agent 2.
  4. Parallel fan-out of Agent 2 (``principle_analyst``) and Agent 3
     (``image_analyst``), joining into Agent 4 (``source_verifier``).
  5. Verification-guided semantic repair loop:
     - Non-retryable issues (``retryable=False``) bypass automated repair and
       route directly to ``manual_review``.
     - Retryable issues route back to the earliest required stage with full
       structured ``repair_feedback`` error descriptions.
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
from queue import Empty, Queue
from threading import BoundedSemaphore, Lock, Thread
from typing import Any

from tqdm import tqdm

from metal_dataset.contracts import (
    AgentCallbacks,
    ArticlePlanState,
    FigureStageOutput,
    PrincipleStageOutput,
    RecordState,
    VerificationStageOutput,
    as_agent_result,
)
from metal_dataset.database import FileDatabase
from metal_dataset.io import build_source_context, iter_article_batches
from metal_dataset.record_schema import (
    RECORD_SCHEMA_VERSION,
    missing_record_requirements,
    normalize_final_record,
    normalize_record_shape,
)
from metal_dataset.scope_filter import filter_steel_records
from metal_dataset.xml_ingest import download_article_figures, iter_xml_article_batches


_PROGRESS_LOCK = Lock()

# Agent 4 issue taxonomy. Values are persisted and therefore stay stable and
# English-only so repair routing remains deterministic.
_ISSUE_CATEGORY_TO_STAGE = {
    "BASE_EXTRACTION_ERROR": ("base_extraction", "main_agent"),
    "PRINCIPLE_EXTRACTION_ERROR": ("principle_analysis", "principle_analyst"),
    "FIGURE_ASSOCIATION_ERROR": ("image_analysis", "image_analyst"),
}
_STAGE_ORDER = {"base_extraction": 0, "principle_analysis": 1, "image_analysis": 2}
_DEFAULT_SUBCATEGORIES = {
    "BASE_EXTRACTION_ERROR": "unsupported_base_claim",
    "PRINCIPLE_EXTRACTION_ERROR": "unsupported_principle",
    "FIGURE_ASSOCIATION_ERROR": "caption_not_supportive",
}


def _parse_retryable(value: Any) -> bool:
    """Parse Agent 4's retryable flag strictly, honoring explicit false values."""
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().casefold()
    if text in {"false", "0", "no", "non_retryable", "non-retryable"}:
        return False
    return True


def _normalize_verification_issues(value: Any) -> list[dict[str, Any]]:
    """Normalize Agent 4 issues and enforce the three-category routing contract."""
    if not isinstance(value, list):
        return []
    normalized: list[dict[str, Any]] = []
    for raw in value:
        if not isinstance(raw, dict):
            continue
        category = str(raw.get("major_category") or "").strip().upper()
        if category not in _ISSUE_CATEGORY_TO_STAGE:
            category = str(raw.get("category") or "").strip().upper()
        if category not in _ISSUE_CATEGORY_TO_STAGE:
            continue
        stage, agent = _ISSUE_CATEGORY_TO_STAGE[category]
        fields = raw.get("affected_fields")
        if not isinstance(fields, list):
            fields = []
        figure_ids = raw.get("figure_ids")
        if not isinstance(figure_ids, list):
            figure_ids = []
        evidence = raw.get("source_evidence")
        if not isinstance(evidence, dict):
            evidence = None
        normalized.append(
            {
                "major_category": category,
                "subcategory": str(raw.get("subcategory") or _DEFAULT_SUBCATEGORIES[category]),
                "target_agent": agent,
                "target_stage": stage,
                "affected_fields": sorted({str(item) for item in fields if item is not None}),
                "figure_ids": sorted({str(item) for item in figure_ids if item is not None}),
                "description": str(raw.get("description") or raw.get("reason") or "Unspecified source mismatch."),
                "source_evidence": deepcopy(evidence),
                "retryable": _parse_retryable(raw.get("retryable", True)),
            }
        )
    return normalized


def _has_non_retryable_issue(issues: list[dict[str, Any]]) -> bool:
    """Return True if any verification issue is explicitly marked non-retryable."""
    return any(
        isinstance(issue, dict) and not _parse_retryable(issue.get("retryable", True))
        for issue in issues
    )


def _issue_signature(issue: dict[str, Any]) -> str:
    payload = {
        "major_category": issue.get("major_category"),
        "subcategory": issue.get("subcategory"),
        "target_stage": issue.get("target_stage"),
        "affected_fields": sorted(issue.get("affected_fields") or []),
        "figure_ids": sorted(issue.get("figure_ids") or []),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _repair_start_stage(issues: list[dict[str, Any]]) -> str | None:
    """Return the earliest repair stage, or None if any issue is non-retryable."""
    if not issues or _has_non_retryable_issue(issues):
        return None
    stages = [str(issue.get("target_stage")) for issue in issues if issue.get("target_stage") in _STAGE_ORDER]
    return min(stages, key=lambda stage: _STAGE_ORDER[stage]) if stages else None


def _build_repair_feedback(
    issues: list[dict[str, Any]],
    *,
    repair_round: int,
    target_stage: str,
    record_id: str,
    previous_record: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build structured verification error feedback attached to repair requests."""
    if not issues:
        return None
    compact_issues: list[dict[str, Any]] = []
    error_descriptions: list[str] = []
    for item in issues:
        if not isinstance(item, dict):
            continue
        category = str(item.get("major_category") or "")
        subcategory = str(item.get("subcategory") or "")
        description = str(item.get("description") or "").strip() or "Unspecified source mismatch."
        affected_fields = [str(f) for f in (item.get("affected_fields") or []) if f is not None]
        figure_ids = [str(f) for f in (item.get("figure_ids") or []) if f is not None]
        compact_issues.append(
            {
                "major_category": category,
                "subcategory": subcategory,
                "target_stage": item.get("target_stage"),
                "target_agent": item.get("target_agent"),
                "affected_fields": affected_fields,
                "figure_ids": figure_ids,
                "description": description,
                "source_evidence": deepcopy(item.get("source_evidence")),
                "retryable": _parse_retryable(item.get("retryable", True)),
            }
        )
        scope_parts: list[str] = []
        if affected_fields:
            scope_parts.append("fields=" + ",".join(affected_fields))
        if figure_ids:
            scope_parts.append("figures=" + ",".join(figure_ids))
        scope_suffix = f" ({'; '.join(scope_parts)})" if scope_parts else ""
        label = f"[{category}/{subcategory}]{scope_suffix}" if category else "[VERIFICATION_ERROR]"
        error_descriptions.append(f"{label}: {description}")

    if not compact_issues:
        return None

    feedback: dict[str, Any] = {
        "is_repair": True,
        "repair_round": int(repair_round),
        "target_stage": target_stage,
        "target_record_id": record_id,
        "error_descriptions": error_descriptions,
        "error_summary": " | ".join(error_descriptions),
        "issues": compact_issues,
    }
    if isinstance(previous_record, dict) and previous_record.get("material_name"):
        feedback["target_material_name"] = previous_record.get("material_name")
    return feedback


def _attach_repair_feedback(payload: dict[str, Any], repair_feedback: Any) -> dict[str, Any]:
    """Inject verification error feedback into both instructions and top-level payload."""
    if not isinstance(repair_feedback, dict) or not repair_feedback.get("issues"):
        return payload
    instructions = payload.get("instructions")
    if not isinstance(instructions, dict):
        instructions = {}
        payload["instructions"] = instructions
    instructions["repair_mode"] = True
    instructions["repair_round"] = int(repair_feedback.get("repair_round", 1))
    instructions["repair_errors"] = list(repair_feedback.get("error_descriptions", []))
    payload["repair_feedback"] = deepcopy(repair_feedback)
    return payload


def _progress(
    article_id: str,
    stage: str,
    status: str,
    *,
    record_id: str | None = None,
    detail: str | None = None,
) -> None:
    fields = [f"article={article_id}", f"stage={stage}", f"status={status}"]
    if record_id:
        fields.append(f"record={record_id}")
    if detail:
        fields.append(f"detail={detail}")
    with _PROGRESS_LOCK:
        print("[progress] " + " ".join(fields), flush=True)


def build_base_extraction_graph(callbacks: AgentCallbacks):
    """Build the article-wide base-record extraction graph (Agent 1)."""
    StateGraph, START, END = _langgraph_api()

    def extract_base_records(state: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "article_id": state["article_id"],
            "source_file": state["relative_path"],
            "article": deepcopy(state["source_context"]),
            "instructions": {
                "scope": "Extract base material records from this complete article.",
                "do_not_split_chapters": True,
                "one_record_per": "One distinct material/sample treatment and test condition. Keep all reported properties for that state in the same record.",
                "return": "An object with a records array. Return every fixed record field; use null for missing scalars/objects and [] for missing arrays. Store all composition only in elemental_composition; do not emit flat element columns or an elements field.",
            },
        }
        _attach_repair_feedback(payload, state.get("repair_feedback"))
        result = as_agent_result(callbacks["main_agent"](payload), "main_agent")
        nested = result.get("base_extraction")
        if isinstance(nested, dict):
            result = nested
        return {"base_extraction": result}

    builder = StateGraph(ArticlePlanState)
    builder.add_node("extract_base_records", extract_base_records)
    builder.add_edge(START, "extract_base_records")
    builder.add_edge("extract_base_records", END)
    return builder.compile()


def _stage_payload(state: dict[str, Any], stage: str) -> dict[str, Any]:
    payload = {
        "article_id": state["article_id"],
        "source_file": state["relative_path"],
        "article": deepcopy(state["source_context"]),
        "base_records": deepcopy(state["base_records"]),
        "base_record": deepcopy(state["base_record"]),
        "complete_entry": deepcopy(state.get("complete_entry", state["base_record"])),
        "figure_candidates": deepcopy(state.get("figure_candidates", [])),
        "figure_review_context": deepcopy(state.get("figure_review_context", [])),
        "record_id": state["record_id"],
        "instructions": deepcopy(state["instructions"][stage]),
    }
    # Carry verification error feedback for repair stages, but never for Agent 4
    # so source verification remains independent.
    if stage != "source_verification":
        _attach_repair_feedback(payload, state.get("repair_feedback"))
    return payload


def _image_stage_payload(state: dict[str, Any]) -> dict[str, Any]:
    """Keep image association compact and grounded in supplied captions."""
    payload = {
        "article_id": state["article_id"],
        "source_file": state["relative_path"],
        "base_records": deepcopy(state["base_records"]),
        "base_record": deepcopy(state["base_record"]),
        "complete_entry": deepcopy(state.get("complete_entry", state["base_record"])),
        "figure_candidates": deepcopy(state.get("figure_candidates", [])),
        "record_id": state["record_id"],
        "instructions": deepcopy(state["instructions"]["image_analysis"]),
    }
    _attach_repair_feedback(payload, state.get("repair_feedback"))
    return payload


def _run_checkpointed_agent(
    callbacks: AgentCallbacks,
    database: FileDatabase,
    state: dict[str, Any],
    *,
    stage_name: str,
    callback_name: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    cached = database.get_stage(state["state_path"], state["record_id"], stage_name)
    if (
        cached
        and cached.get("status") == "completed"
        and state.get("force_stage") != stage_name
    ):
        _progress(
            state["article_id"],
            stage_name,
            "reused_checkpoint",
            record_id=state["record_id"],
        )
        return cached.get("result", {}), None

    _progress(state["article_id"], stage_name, "started", record_id=state["record_id"])
    database.mark_stage_running(state["state_path"], state["record_id"], stage_name)
    try:
        result = as_agent_result(callbacks[callback_name](payload), callback_name)
    except Exception as exc:
        error = _safe_error(exc)
        database.save_stage_error(state["state_path"], state["record_id"], stage_name, error)
        _progress(
            state["article_id"],
            stage_name,
            "failed",
            record_id=state["record_id"],
            detail=error["error_type"],
        )
        return None, error

    database.save_stage_result(state["state_path"], state["record_id"], stage_name, result)
    _progress(state["article_id"], stage_name, "completed", record_id=state["record_id"])
    return result, None


def build_principle_graph(callbacks: AgentCallbacks, database: FileDatabase):
    """Build the independent per-record research-principle graph (Agent 2)."""
    StateGraph, START, END = _langgraph_api()

    def principle_analysis(state: dict[str, Any]) -> dict[str, Any]:
        result, error = _run_checkpointed_agent(
            callbacks,
            database,
            state,
            stage_name="principle_analysis",
            callback_name="principle_analyst",
            payload=_stage_payload(state, "principle_analysis"),
        )
        entry = result.get("complete_entry") if isinstance(result, dict) else None
        if not isinstance(entry, dict) and isinstance(result, dict):
            entry = result.get("record")
        if not isinstance(entry, dict) and isinstance(result, dict):
            entry = result
        if error is None and not isinstance(entry, dict):
            error = _safe_error(
                ValueError("principle_analyst must return a complete_entry object.")
            )
            database.save_stage_error(
                state["state_path"], state["record_id"], "principle_analysis", error
            )
        if not isinstance(entry, dict):
            entry = deepcopy(state["base_record"])
        else:
            entry = {**deepcopy(state["base_record"]), **deepcopy(entry)}
        entry = normalize_record_shape(entry)
        entry["record_id"] = state["record_id"]
        return {"complete_entry": entry, "principle_error": error}

    builder = StateGraph(RecordState, output_schema=PrincipleStageOutput)
    builder.add_node("principle_analysis", principle_analysis)
    builder.add_edge(START, "principle_analysis")
    builder.add_edge("principle_analysis", END)
    return builder.compile()


def build_image_analysis_graph(callbacks: AgentCallbacks, database: FileDatabase):
    """Build the caption-based structural/phase figure association graph (Agent 3)."""
    StateGraph, START, END = _langgraph_api()

    def image_analysis(state: dict[str, Any]) -> dict[str, Any]:
        result, error = _run_checkpointed_agent(
            callbacks,
            database,
            state,
            stage_name="image_analysis",
            callback_name="image_analyst",
            payload=_image_stage_payload(state),
        )
        figure_ids = result.get("figure_ids", []) if isinstance(result, dict) else []
        if not isinstance(figure_ids, list) or not all(
            isinstance(value, str) for value in figure_ids
        ):
            error = _safe_error(ValueError("image_analyst must return a figure_ids string array."))
            database.save_stage_error(
                state["state_path"], state["record_id"], "image_analysis", error
            )
            figure_ids = []
        return {"figure_ids": figure_ids, "image_analysis_error": error}

    builder = StateGraph(RecordState, output_schema=FigureStageOutput)
    builder.add_node("image_analysis", image_analysis)
    builder.add_edge(START, "image_analysis")
    builder.add_edge("image_analysis", END)
    return builder.compile()


def build_verification_graph(callbacks: AgentCallbacks, database: FileDatabase):
    """Build the independent per-record source-verification graph (Agent 4)."""
    StateGraph, START, END = _langgraph_api()

    def verify_source(state: dict[str, Any]) -> dict[str, Any]:
        verification_state = deepcopy(state)
        verification_entry = normalize_record_shape(
            deepcopy(state.get("complete_entry", state.get("base_record", {})))
        )
        # Agent 4 verifies figure associations from captions and record context
        # only, without receiving image pixels.
        images = verification_entry.get("structural_phase_images")
        if isinstance(images, list):
            verification_state["figure_review_context"] = [
                {
                    "figure_id": item.get("figure_id"),
                    "figure": item.get("figure"),
                    "caption": item.get("caption"),
                    "image_path": item.get("image_path"),
                }
                for item in images
                if isinstance(item, dict)
            ]
        verification_entry.pop("structural_phase_images", None)
        verification_state["complete_entry"] = verification_entry
        result, error = _run_checkpointed_agent(
            callbacks,
            database,
            verification_state,
            stage_name="source_verification",
            callback_name="source_verifier",
            payload=_stage_payload(verification_state, "source_verification"),
        )
        return {"source_verification": result or {}, "verification_error": error}

    builder = StateGraph(RecordState, output_schema=VerificationStageOutput)
    builder.add_node("source_verification", verify_source)
    builder.add_edge(START, "source_verification")
    builder.add_edge("source_verification", END)
    return builder.compile()


def run_directory(
    callbacks: AgentCallbacks,
    input_dir: str | Path,
    database_dir: str | Path,
    *,
    max_concurrency: int = 4,
    base_concurrency: int | None = None,
    principle_concurrency: int | None = None,
    image_concurrency: int | None = None,
    verification_concurrency: int | None = None,
    xml_converter_script: str | Path | None = None,
    figure_settings: dict[str, Any] | None = None,
    xml_preparation_concurrency: int = 8,
    figure_download_concurrency: int = 6,
    xml_startup_batch_size: int = 1,
    batch_size: int = 16,
    failed_article_policy: str = "skip",
    screening_enabled: bool = True,
    strict_steel_scope: bool = True,
    repair_enabled: bool = True,
    max_repair_rounds: int = 2,
    repair_base_concurrency: int = 2,
    repair_principle_concurrency: int = 2,
    repair_image_concurrency: int = 2,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Run the resumable parallel article/record extraction pipeline."""
    source = Path(input_dir).expanduser().resolve()
    database_path = Path(database_dir).expanduser().resolve()
    if source == database_path:
        raise ValueError("Input and database directories must differ.")
    failed_article_policy = str(failed_article_policy).strip().casefold()
    if failed_article_policy not in {"skip", "retry"}:
        raise ValueError("failed_article_policy must be either 'skip' or 'retry'.")

    base_workers = max_concurrency if base_concurrency is None else base_concurrency
    principle_workers = max_concurrency if principle_concurrency is None else principle_concurrency
    image_workers = max_concurrency if image_concurrency is None else image_concurrency
    verification_workers = (
        max_concurrency if verification_concurrency is None else verification_concurrency
    )
    if min(
        max_concurrency,
        base_workers,
        principle_workers,
        image_workers,
        verification_workers,
        xml_preparation_concurrency,
        figure_download_concurrency,
        xml_startup_batch_size,
        batch_size,
        max_repair_rounds if repair_enabled else 1,
        repair_base_concurrency if repair_enabled else 1,
        repair_principle_concurrency if repair_enabled else 1,
        repair_image_concurrency if repair_enabled else 1,
    ) < 1:
        raise ValueError("Concurrency settings and batch_size must be at least 1")

    database = FileDatabase(database_path)
    base_graph = build_base_extraction_graph(callbacks)
    principle_graph = build_principle_graph(callbacks, database)
    image_graph = build_image_analysis_graph(callbacks, database)
    verification_graph = build_verification_graph(callbacks, database)
    summaries: list[dict[str, Any]] = []
    try:
        source.relative_to(database.inputs_dir)
        excluded_database_root: Path | None = None
    except ValueError:
        excluded_database_root = database_path
    total_articles = _count_article_files(
        source,
        excluded_database_root,
        suffix=".xml" if xml_converter_script is not None else ".json",
    )

    base_futures: dict[Future[Any], dict[str, Any]] = {}
    figure_download_futures: dict[Future[Any], dict[str, Any]] = {}
    repair_base_futures: dict[Future[Any], dict[str, Any]] = {}
    principle_futures: dict[Future[Any], dict[str, Any]] = {}
    image_futures: dict[Future[Any], dict[str, Any]] = {}
    verification_futures: dict[Future[Any], dict[str, Any]] = {}
    article_trackers: dict[str, dict[str, Any]] = {}
    finished_article_paths: set[str] = set()
    status_counts = {"ok": 0, "skip": 0, "fail": 0}
    article_slots = BoundedSemaphore(max(1, batch_size))
    progress_bar = tqdm(
        ascii=" #",
        total=total_articles,
        desc="extraction",
        unit="article",
        file=sys.stdout,
        dynamic_ncols=True,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]\n",
        disable=not show_progress,
    )

    def eligible_figures(job: dict[str, Any]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for figure in job.get("figures", []):
            if not isinstance(figure, dict):
                continue
            caption = str(figure.get("caption") or "").strip()
            path_text = str(figure.get("image_path") or "").strip()
            if (
                not caption
                or not path_text
                or not figure.get("caption_valid")
                or not figure.get("image_valid")
            ):
                continue
            path = Path(path_text)
            try:
                with path.open("rb") as stream:
                    valid_jpeg = stream.read(3) == b"\xff\xd8\xff"
            except OSError:
                valid_jpeg = False
            if valid_jpeg:
                rows.append({
                    "figure_id": str(figure.get("figure_id") or figure.get("locator") or ""),
                    "figure": str(figure.get("figure") or ""),
                    "caption": caption,
                    "image_path": str(path.resolve()),
                })
        return rows

    def apply_selected_figures(context: dict[str, Any]) -> None:
        candidates = context.get("figure_candidates", [])
        figure_ids = context.get("selected_figure_ids", [])
        by_id = {
            str(candidate["figure_id"]): candidate
            for candidate in candidates
            if isinstance(candidate, dict) and candidate.get("figure_id")
        }
        selected: list[dict[str, Any]] = []
        if isinstance(figure_ids, list):
            for figure_id in figure_ids:
                candidate = by_id.get(str(figure_id))
                if candidate is not None:
                    selected.append({
                        "figure_id": candidate["figure_id"],
                        "figure": candidate.get("figure", ""),
                        "caption": candidate.get("caption", ""),
                        "image_path": candidate["image_path"],
                    })
        entry = normalize_record_shape(context["complete_entry"])
        entry["structural_phase_images"] = selected
        context["complete_entry"] = entry

    def submit_verification(context: dict[str, Any]) -> None:
        apply_selected_figures(context)
        stage_state = deepcopy(context["initial_state"])
        stage_state["complete_entry"] = deepcopy(context["complete_entry"])
        stage_state["principle_error"] = context.get("principle_error")
        if context.get("repair_round"):
            stage_state["force_stage"] = "source_verification"
        future = verification_pool.submit(verification_graph.invoke, stage_state)
        verification_futures[future] = context

    def maybe_submit_verification(context: dict[str, Any]) -> None:
        if context.get("principle_done") and context.get("image_done"):
            submit_verification(context)

    def submit_image_analysis(
        context: dict[str, Any], *, force: bool = False, repair: bool = False
    ) -> None:
        candidates = context.get("figure_candidates", [])
        if not candidates:
            database.save_stage_result(
                context["job"]["state_path"],
                context["record_id"],
                "image_analysis",
                {"figure_ids": []},
            )
            context["selected_figure_ids"] = []
            context["image_done"] = True
            maybe_submit_verification(context)
            return
        stage = database.get_stage(
            context["job"]["state_path"], context["record_id"], "image_analysis"
        )
        if stage and stage.get("status") == "completed" and not force:
            context["selected_figure_ids"] = stage.get("result", {}).get("figure_ids", [])
            context["image_done"] = True
            maybe_submit_verification(context)
            return
        stage_state = deepcopy(context["initial_state"])
        stage_state["complete_entry"] = deepcopy(context["complete_entry"])
        stage_state["figure_candidates"] = deepcopy(candidates)
        if force:
            stage_state["force_stage"] = "image_analysis"
        if repair and context.get("repair_issues"):
            repair_round = max(1, int(context.get("repair_round", 1)))
            stage_state["repair_round"] = repair_round
            stage_state["repair_issues"] = deepcopy(context["repair_issues"])
            stage_state["repair_feedback"] = _build_repair_feedback(
                context["repair_issues"],
                repair_round=repair_round,
                target_stage="image_analysis",
                record_id=context["record_id"],
                previous_record=context.get("complete_entry") or context.get("record_plan"),
            )
        pool = repair_image_pool if repair else image_pool
        future = pool.submit(image_graph.invoke, stage_state)
        image_futures[future] = context

    def submit_principle_analysis(
        context: dict[str, Any], *, force: bool = False, repair: bool = False
    ) -> None:
        if not force:
            stage = database.get_stage(
                context["job"]["state_path"], context["record_id"], "principle_analysis"
            )
            if stage and stage.get("status") == "completed":
                context["complete_entry"] = _complete_entry(
                    stage.get("result", {}), context["record_plan"], context["record_id"]
                )
                context["principle_error"] = None
                context["principle_done"] = True
                maybe_submit_verification(context)
                return
        stage_state = deepcopy(context["initial_state"])
        stage_state["complete_entry"] = deepcopy(context["complete_entry"])
        if force:
            stage_state["force_stage"] = "principle_analysis"
        if repair and context.get("repair_issues"):
            repair_round = max(1, int(context.get("repair_round", 1)))
            stage_state["repair_round"] = repair_round
            stage_state["repair_issues"] = deepcopy(context["repair_issues"])
            stage_state["repair_feedback"] = _build_repair_feedback(
                context["repair_issues"],
                repair_round=repair_round,
                target_stage="principle_analysis",
                record_id=context["record_id"],
                previous_record=context.get("complete_entry") or context.get("record_plan"),
            )
        pool = repair_principle_pool if repair else principle_pool
        future = pool.submit(principle_graph.invoke, stage_state)
        principle_futures[future] = context

    def ensure_figures_then_image(
        context: dict[str, Any], *, force: bool = False, repair: bool = False
    ) -> None:
        job = context["job"]
        tracker = article_trackers[job["relative_path"]]
        if tracker["figures_ready"]:
            context["figure_candidates"] = tracker["figure_candidates"]
            submit_image_analysis(context, force=force, repair=repair)
            return
        tracker["waiting_for_figures"].append((context, force, repair))
        if not tracker["figures_submitted"]:
            tracker["figures_submitted"] = True
            if xml_converter_script is None or job.get("figures_downloaded"):
                tracker["figures_ready"] = True
                tracker["figure_candidates"] = eligible_figures(job)
                pending_waiters = list(tracker["waiting_for_figures"])
                tracker["waiting_for_figures"].clear()
                for ctx, f_flag, r_flag in pending_waiters:
                    ctx["figure_candidates"] = tracker["figure_candidates"]
                    submit_image_analysis(ctx, force=f_flag, repair=r_flag)
            else:
                fut = figure_pool.submit(
                    download_article_figures,
                    job["source_path"],
                    job["relative_path"],
                    database.figures_dir,
                    figure_settings,
                )
                figure_download_futures[fut] = tracker

    def update_article_progress(job: dict[str, Any], status: str) -> None:
        relative_path = job["relative_path"]
        if relative_path in finished_article_paths:
            return
        finished_article_paths.add(relative_path)
        if status == "completed":
            status_counts["ok"] += 1
        elif status.startswith("screened_out"):
            status_counts["skip"] += 1
        else:
            status_counts["fail"] += 1
        progress_bar.set_postfix(
            ok=status_counts["ok"],
            skip=status_counts["skip"],
            fail=status_counts["fail"],
            last=status,
            refresh=False,
        )
        progress_bar.update(1)
        article_slots.release()

    def finish_article(job: dict[str, Any], plan: dict[str, Any]) -> None:
        relative_path = job["relative_path"]
        tracker = article_trackers.get(relative_path)
        if tracker is None or tracker.get("finished"):
            return
        if plan.get("scope_status"):
            status = str(plan["scope_status"])
            final_state = database.finish_article(job["state_path"], status)
            tracker["finished"] = True
            _progress(
                job["article_id"],
                "article",
                status,
                detail=f"rejected_records={plan.get('rejected_record_count', 0)}",
            )
            summaries.append(_summary(final_state))
            update_article_progress(job, status)
            return
        duplicate_map = database.deduplicate_completed_records(job["state_path"])
        if duplicate_map:
            _progress(
                job["article_id"],
                "deduplication",
                "completed",
                detail=f"duplicates={len(duplicate_map)}",
            )
        state = database.load_state(job["state_path"])
        records = state.get("records", {})
        record_states = [records.get(row["record_id"], {}) for row in plan["records"]]
        statuses = [str(row.get("status", "pending")) for row in record_states]
        # Scope-exclusion warnings (non-steel rows dropped by the steel filter)
        # are informational and do not keep an otherwise completed article partial.
        blocking_warnings = [
            w for w in (plan.get("validation_warnings") or [])
            if "outside the allowed steel taxonomy" not in str(w)
        ]
        if blocking_warnings or "partial" in statuses or "pending" in statuses or "unqualified" in statuses:
            status = "partial"
        elif "manual_review" in statuses:
            status = "manual_review"
        elif all(value in {"qualified", "completed", "filtered_out", "deduplicated"} for value in statuses):
            status = "completed"
        else:
            status = "partial"
        final_state = database.finish_article(job["state_path"], status)
        tracker["finished"] = True
        _progress(job["article_id"], "article", status, detail=f"records={len(plan['records'])}")
        summaries.append(_summary(final_state))
        update_article_progress(job, status)

    def submit_repair_from_verification(
        context: dict[str, Any], issues: list[dict[str, Any]]
    ) -> bool:
        """Schedule targeted repair with verification error descriptions when retryable."""
        if not repair_enabled:
            return False
        if _has_non_retryable_issue(issues):
            return False
        round_number = int(context.get("repair_round", 0))
        if round_number >= max_repair_rounds:
            return False
        history = context.setdefault("repair_history", [])
        signatures = {str(item.get("signature")) for item in history if isinstance(item, dict)}
        normalized = []
        for issue in issues:
            signature = _issue_signature(issue)
            if signature in signatures:
                return False
            issue = deepcopy(issue)
            issue["signature"] = signature
            normalized.append(issue)
        if not normalized:
            return False
        start_stage = _repair_start_stage(normalized)
        if start_stage is None:
            return False
        next_round = round_number + 1
        repair_feedback = _build_repair_feedback(
            normalized,
            repair_round=next_round,
            target_stage=start_stage,
            record_id=context["record_id"],
            previous_record=context.get("complete_entry") or context.get("record_plan"),
        )
        history.extend(
            {
                "round": next_round,
                "signature": item["signature"],
                "major_category": item["major_category"],
                "subcategory": item["subcategory"],
                "target_stage": item["target_stage"],
                "description": item.get("description", ""),
            }
            for item in normalized
        )
        context["repair_round"] = next_round
        context["repair_issues"] = normalized
        context["repair_feedback"] = repair_feedback
        context["repair_start_stage"] = start_stage
        context["force_stage"] = start_stage
        context["principle_error"] = None
        context["image_analysis_error"] = None
        context["verification_error"] = None

        if start_stage == "base_extraction":
            context["principle_done"] = False
            context["image_done"] = False
            future = repair_base_pool.submit(_repair_base_record, context, base_graph)
            repair_base_futures[future] = context
        elif start_stage == "principle_analysis":
            context["principle_done"] = False
            context["image_done"] = True
            submit_principle_analysis(context, force=True, repair=True)
        else:
            context["principle_done"] = True
            context["image_done"] = False
            ensure_figures_then_image(context, force=True, repair=True)

        _progress(
            context["job"]["article_id"],
            "repair",
            "scheduled",
            record_id=context["record_id"],
            detail=f"stage={start_stage} round={context['repair_round']}",
        )
        return True

    def finalize_record(
        context: dict[str, Any],
        verification: dict[str, Any],
        verification_error: dict[str, Any] | None,
    ) -> None:
        job = context["job"]
        record_id = context["record_id"]
        principle_error = context.get("principle_error")
        image_analysis_error = context.get("image_analysis_error")
        errors = [
            error
            for error in (principle_error, image_analysis_error, verification_error)
            if error
        ]
        issues = _normalize_verification_issues(
            verification.get("issues", []) if isinstance(verification, dict) else []
        )
        review_status = (
            str(verification.get("status", "")).casefold()
            if isinstance(verification, dict)
            else ""
        )
        legacy_qualified = review_status in {"verified", "supported", "passed", "completed"}
        if legacy_qualified:
            review_status = "qualified"
        if review_status in {"needs_review", "insufficient_source", "failed"}:
            review_status = "unqualified"
        review_passed = (
            review_status == "qualified"
            and not errors
            and issues in (None, [])
        )

        warnings: list[str] = []
        manual_reasons: list[str] = []
        if principle_error:
            warnings.append("Principle analysis did not complete successfully.")
            manual_reasons.append("principle_analysis_failed")
        if verification_error:
            warnings.append("Source verification did not complete successfully.")
            manual_reasons.append("source_verification_failed")
        if image_analysis_error:
            warnings.append("Figure association did not complete successfully.")
            manual_reasons.append("figure_association_failed")
        if review_status != "qualified":
            warnings.append("Source review marked the record as unqualified.")
            manual_reasons.append("source_review_not_qualified")
        if isinstance(issues, list) and issues:
            warnings.append(f"Source review reported {len(issues)} issue(s).")
            manual_reasons.extend(
                f"{item['major_category']}:{item['subcategory']}" for item in issues
            )
        elif issues not in (None, []):
            warnings.append("Source review issues must be an array when provided.")
            manual_reasons.append("invalid_source_review_issues")

        record_status = (
            "partial" if errors else "completed" if legacy_qualified and review_passed else
            "qualified" if review_passed else "unqualified"
        )
        result = normalize_final_record(context["complete_entry"])
        normalized_verification = deepcopy(verification) if isinstance(verification, dict) else {}
        normalized_verification["status"] = "qualified" if review_passed else "unqualified"
        normalized_verification["issues"] = issues
        result.update({
            "schema_version": RECORD_SCHEMA_VERSION,
            "article_id": job["article_id"],
            "record_id": record_id,
            "record_order": context["record_order"],
            "record_status": record_status,
            "source_verification": normalized_verification,
            "manual_review_required": False,
            "manual_review_reasons": [],
            "repair_round": int(context.get("repair_round", 0)),
            "repair_history": deepcopy(context.get("repair_history", [])),
            "pending_repair_stage": None,
            "rule_check": {
                "completed": True,
                "passed": review_passed,
                "warnings": warnings,
            },
            "errors": errors,
            "filter_reasons": [],
        })
        result = normalize_final_record(result)
        filter_reasons = missing_record_requirements(result)
        if filter_reasons:
            result["record_status"] = "filtered_out"
            result["manual_review_required"] = False
            result["manual_review_reasons"] = []
            result["filter_reasons"] = filter_reasons
            result["rule_check"] = {
                "completed": True,
                "passed": False,
                "warnings": [
                    "Record was excluded because required extracted data is missing: "
                    + ", ".join(filter_reasons)
                ],
            }
            write_status = "filtered_out"
        else:
            write_status = (
                "completed" if legacy_qualified and review_passed else
                "qualified" if review_passed else "unqualified"
            )

        if errors:
            result["record_status"] = "partial"
            result["manual_review_required"] = True
            result["manual_review_reasons"] = manual_reasons or ["pipeline_stage_failed"]
            write_status = "partial"

        if write_status == "unqualified":
            if _has_non_retryable_issue(issues):
                # Non-retryable verification defects bypass automated repair and
                # route immediately to manual review.
                warnings.append(
                    "Source review reported non-retryable issue(s); routed directly to manual review without automated repair."
                )
                manual_reasons.append("non_retryable_verification_issue")
                result["record_status"] = "manual_review"
                result["manual_review_required"] = True
                result["manual_review_reasons"] = list(dict.fromkeys(manual_reasons))
                result["pending_repair_stage"] = None
                result["rule_check"]["warnings"] = warnings
                write_status = "manual_review"
                _progress(
                    job["article_id"],
                    "verification",
                    "manual_review",
                    record_id=record_id,
                    detail="non_retryable_issue",
                )
            else:
                result["manual_review_required"] = False
                candidate_stage = _repair_start_stage(issues)
                if (
                    repair_enabled
                    and candidate_stage is not None
                    and int(context.get("repair_round", 0)) < max_repair_rounds
                ):
                    result["pending_repair_stage"] = candidate_stage
                database.save_record_result(
                    job["state_path"], record_id, result, "unqualified", []
                )
                repaired = submit_repair_from_verification(context, issues)
                if repaired:
                    _progress(
                        job["article_id"],
                        "verification",
                        "unqualified",
                        record_id=record_id,
                        detail="repair_scheduled",
                    )
                    return
                result["record_status"] = "manual_review"
                result["manual_review_required"] = True
                result["manual_review_reasons"] = list(dict.fromkeys(manual_reasons)) or ["unqualified_after_retry"]
                result["pending_repair_stage"] = None
                write_status = "manual_review"

        _progress(
            job["article_id"],
            "rule_check",
            "completed",
            record_id=record_id,
            detail=result["record_status"],
        )
        database.save_record_result(
            job["state_path"], record_id, result, result["record_status"], errors
        )
        _progress(job["article_id"], "write_jsonl", write_status, record_id=record_id)

        tracker = article_trackers[job["relative_path"]]
        tracker["pending"].discard(record_id)
        if not tracker["pending"]:
            finish_article(job, tracker["plan"])

    def save_early_filtered_record(
        job: dict[str, Any],
        record_plan: dict[str, Any],
        order: int,
        filter_reasons: list[str],
    ) -> None:
        """Prune records missing required fields immediately after Agent 1."""
        record_id = record_plan["record_id"]
        database.start_record(job["state_path"], record_id, record_plan, order)
        result = normalize_final_record(record_plan)
        result.update({
            "schema_version": RECORD_SCHEMA_VERSION,
            "article_id": job["article_id"],
            "record_id": record_id,
            "record_order": order,
            "record_status": "filtered_out",
            "source_verification": {
                "status": "skipped_early_filter",
                "summary": "Skipped downstream stages due to missing required base fields.",
                "issues": [],
            },
            "manual_review_required": False,
            "manual_review_reasons": [],
            "repair_round": 0,
            "repair_history": [],
            "pending_repair_stage": None,
            "rule_check": {
                "completed": True,
                "passed": False,
                "warnings": [
                    "Record was excluded early after base extraction because required data is missing: "
                    + ", ".join(filter_reasons)
                ],
            },
            "errors": [],
            "filter_reasons": filter_reasons,
        })
        result = normalize_final_record(result)
        database.save_record_result(job["state_path"], record_id, result, "filtered_out", [])
        _progress(
            job["article_id"],
            "early_filter",
            "filtered_out",
            record_id=record_id,
            detail=",".join(filter_reasons),
        )

    def schedule_record(
        job: dict[str, Any],
        plan: dict[str, Any],
        record_plan: dict[str, Any],
        order: int,
    ) -> None:
        record_id = record_plan["record_id"]
        state = database.load_state(job["state_path"])
        previous = state.get("records", {}).get(record_id, {})
        if previous.get("status") in {"qualified", "completed", "manual_review", "filtered_out", "deduplicated"} and isinstance(
            previous.get("result"), dict
        ):
            return

        database.start_record(job["state_path"], record_id, record_plan, order)
        initial_state = {
            "article_id": job["article_id"],
            "relative_path": job["relative_path"],
            "source_context": build_source_context(job["article"]),
            "article_plan": plan,
            "record_plan": record_plan,
            "base_record": deepcopy(record_plan),
            "base_records": deepcopy(plan["records"]),
            "record_id": record_id,
            "record_order": order,
            "state_path": job["state_path"],
            "instructions": {
                "principle_analysis": {
                    "scope": "Add research principles for this target record, using the complete article and all base records for context.",
                    "preserve_base_fields": True,
                    "target_record_id": record_id,
                    "do_not_split_chapters": True,
                },
                "image_analysis": {
                    "scope": "Associate successfully downloaded structural or phase figures with this target record using supplied captions.",
                    "caption_grounded": True,
                    "use_only_supplied_figure_ids": True,
                    "allow_many_figures_per_record": True,
                    "allow_one_figure_for_multiple_records": True,
                },
                "source_verification": {
                    "scope": "Review the supplied complete entry against the complete original article.",
                    "only_review_present_claims": True,
                    "missing_optional_fields_are_not_errors": True,
                },
            },
            "complete_entry": normalize_record_shape(record_plan),
            "principle_error": None,
            "verification_error": None,
            "source_verification": {},
        }
        prev_result = previous.get("result") if isinstance(previous.get("result"), dict) else {}
        prev_images = prev_result.get("structural_phase_images") if isinstance(prev_result, dict) else []
        prev_fig_ids = [
            str(item.get("figure_id"))
            for item in (prev_images or [])
            if isinstance(item, dict) and item.get("figure_id")
        ]
        context = {
            "job": job,
            "plan": plan,
            "record_plan": record_plan,
            "record_order": order,
            "record_id": record_id,
            "initial_state": initial_state,
            "complete_entry": normalize_record_shape(record_plan),
            "figure_candidates": [],
            "selected_figure_ids": prev_fig_ids,
            "principle_done": False,
            "image_done": False,
            "principle_error": None,
            "image_analysis_error": None,
            "repair_round": int(prev_result.get("repair_round", 0)) if prev_result else 0,
            "repair_history": deepcopy(prev_result.get("repair_history", [])) if prev_result else [],
        }

        pending_repair_stage = prev_result.get("pending_repair_stage") if prev_result else None
        if pending_repair_stage in _STAGE_ORDER and repair_enabled:
            resumed_issues: list[dict[str, Any]] = []
            if prev_result:
                context["complete_entry"] = normalize_record_shape(prev_result)
                initial_state["complete_entry"] = deepcopy(context["complete_entry"])
                prev_verification = prev_result.get("source_verification")
                if isinstance(prev_verification, dict):
                    resumed_issues = _normalize_verification_issues(
                        prev_verification.get("issues", [])
                    )
            context["repair_start_stage"] = pending_repair_stage
            context["repair_round"] = max(1, context.get("repair_round", 0))
            context["repair_issues"] = resumed_issues
            context["repair_feedback"] = _build_repair_feedback(
                resumed_issues,
                repair_round=context["repair_round"],
                target_stage=pending_repair_stage,
                record_id=record_id,
                previous_record=context.get("complete_entry") or record_plan,
            )
            context["force_stage"] = pending_repair_stage
            if pending_repair_stage == "base_extraction":
                future = repair_base_pool.submit(_repair_base_record, context, base_graph)
                repair_base_futures[future] = context
            elif pending_repair_stage == "principle_analysis":
                context["image_done"] = True
                submit_principle_analysis(context, force=True, repair=True)
            else:
                context["principle_done"] = True
                ensure_figures_then_image(context, force=True, repair=True)
            return

        # Normal path: run Agent 2 (principles) and Figure Download -> Agent 3 in parallel.
        submit_principle_analysis(context, force=False, repair=False)
        ensure_figures_then_image(context, force=False, repair=False)

    def enqueue_article_plan(job: dict[str, Any], plan: dict[str, Any]) -> None:
        relative_path = job["relative_path"]
        state = database.load_state(job["state_path"])
        already_terminal = {
            record_plan["record_id"]
            for record_plan in plan["records"]
            if (
                state.get("records", {}).get(record_plan["record_id"], {}).get("status")
                in {"qualified", "completed", "manual_review", "filtered_out", "deduplicated"}
                and isinstance(
                    state.get("records", {}).get(record_plan["record_id"], {}).get("result"),
                    dict,
                )
            )
        }

        active_records: list[tuple[int, dict[str, Any]]] = []
        for order, record_plan in enumerate(plan["records"], start=1):
            rec_id = record_plan["record_id"]
            if rec_id in already_terminal:
                continue
            reasons = missing_record_requirements(record_plan)
            if reasons:
                save_early_filtered_record(job, record_plan, order, reasons)
                continue
            active_records.append((order, record_plan))

        pending = {rp["record_id"] for _, rp in active_records}
        article_trackers[relative_path] = {
            "job": job,
            "plan": plan,
            "pending": pending,
            "finished": False,
            "figures_ready": bool(xml_converter_script is None or job.get("figures_downloaded")),
            "figures_submitted": False,
            "figure_candidates": eligible_figures(job) if (xml_converter_script is None or job.get("figures_downloaded")) else [],
            "waiting_for_figures": [],
        }
        if not pending:
            finish_article(job, plan)
            return
        for order, record_plan in active_records:
            schedule_record(job, plan, record_plan, order)

    def finish_article_error(job: dict[str, Any], exc: Exception, status: str) -> None:
        error = _safe_error(exc)
        try:
            state = database.finish_article(job["state_path"], status, error=error)
            summaries.append(_summary(state))
        except Exception:
            summaries.append({
                "article_id": job["article_id"],
                "relative_path": job["relative_path"],
                "status": status,
                "error": error,
            })
        _progress(job["article_id"], "article", status, detail=error["error_type"])
        update_article_progress(job, status)

    def process_completed(done: set[Future[Any]]) -> None:
        for future in done:
            if future in figure_download_futures:
                tracker = figure_download_futures.pop(future)
                job = tracker["job"]
                try:
                    figures, fig_err = future.result()
                except Exception as exc:
                    figures, fig_err = [], _safe_error(exc)
                job["figures"] = figures
                job["figure_error"] = fig_err
                job["figures_downloaded"] = True
                database.save_article_figures(job["state_path"], figures, fig_err)
                tracker["figures_ready"] = True
                tracker["figure_candidates"] = eligible_figures(job)
                waiters = list(tracker["waiting_for_figures"])
                tracker["waiting_for_figures"].clear()
                for ctx, f_flag, r_flag in waiters:
                    ctx["figure_candidates"] = tracker["figure_candidates"]
                    submit_image_analysis(ctx, force=f_flag, repair=r_flag)
                continue

            if future in repair_base_futures:
                context = repair_base_futures.pop(future)
                try:
                    result = future.result()
                    context["complete_entry"] = _complete_entry(
                        result, context["record_plan"], context["record_id"]
                    )
                    context["initial_state"]["base_record"] = deepcopy(context["complete_entry"])
                    context["initial_state"]["complete_entry"] = deepcopy(context["complete_entry"])
                    context["principle_done"] = False
                    context["image_done"] = False
                    submit_principle_analysis(context, force=True, repair=True)
                    ensure_figures_then_image(context, force=True, repair=True)
                except Exception as exc:
                    context["principle_error"] = _safe_error(exc)
                    context["complete_entry"] = deepcopy(context["record_plan"])
                    context["principle_done"] = True
                    context["image_done"] = False
                    ensure_figures_then_image(context, force=True, repair=True)
                continue

            if future in base_futures:
                job = base_futures.pop(future)
                try:
                    plan, failure_summary = future.result()
                    if failure_summary is not None:
                        summaries.append(failure_summary)
                        update_article_progress(job, failure_summary.get("status", "failed"))
                    elif plan is not None:
                        enqueue_article_plan(job, plan)
                except Exception as exc:
                    finish_article_error(job, exc, "failed")
                continue

            if future in principle_futures:
                context = principle_futures.pop(future)
                job = context["job"]
                try:
                    result = future.result()
                    context["complete_entry"] = result["complete_entry"]
                    context["principle_error"] = result.get("principle_error")
                except Exception as exc:
                    error = _safe_error(exc)
                    database.save_stage_error(
                        job["state_path"], context["record_id"], "principle_analysis", error
                    )
                    context["complete_entry"] = deepcopy(context["record_plan"])
                    context["principle_error"] = error
                    _progress(
                        job["article_id"],
                        "principle_analysis",
                        "failed",
                        record_id=context["record_id"],
                        detail=error["error_type"],
                    )
                context["principle_done"] = True
                maybe_submit_verification(context)
                continue

            if future in image_futures:
                context = image_futures.pop(future)
                try:
                    result = future.result()
                    context["image_analysis_error"] = result.get("image_analysis_error")
                    context["selected_figure_ids"] = result.get("figure_ids", [])
                except Exception as exc:
                    error = _safe_error(exc)
                    database.save_stage_error(
                        context["job"]["state_path"], context["record_id"], "image_analysis", error
                    )
                    context["image_analysis_error"] = error
                    context["selected_figure_ids"] = []
                    _progress(
                        context["job"]["article_id"],
                        "image_analysis",
                        "failed",
                        record_id=context["record_id"],
                        detail=error["error_type"],
                    )
                context["image_done"] = True
                maybe_submit_verification(context)
                continue

            if future in verification_futures:
                context = verification_futures.pop(future)
                job = context["job"]
                try:
                    result = future.result()
                    verification = result.get("source_verification", {})
                    verification_error = result.get("verification_error")
                except Exception as exc:
                    verification = {}
                    verification_error = _safe_error(exc)
                    database.save_stage_error(
                        job["state_path"], context["record_id"], "source_verification", verification_error
                    )
                    _progress(
                        job["article_id"],
                        "source_verification",
                        "failed",
                        record_id=context["record_id"],
                        detail=verification_error["error_type"],
                    )
                finalize_record(context, verification, verification_error)

    with (
        ThreadPoolExecutor(max_workers=base_workers, thread_name_prefix="extract-base") as base_pool,
        ThreadPoolExecutor(max_workers=figure_download_concurrency, thread_name_prefix="extract-figdl") as figure_pool,
        ThreadPoolExecutor(max_workers=principle_workers, thread_name_prefix="extract-principle") as principle_pool,
        ThreadPoolExecutor(max_workers=image_workers, thread_name_prefix="extract-images") as image_pool,
        ThreadPoolExecutor(max_workers=verification_workers, thread_name_prefix="extract-verify") as verification_pool,
        ThreadPoolExecutor(max_workers=repair_base_concurrency, thread_name_prefix="repair-base") as repair_base_pool,
        ThreadPoolExecutor(max_workers=repair_principle_concurrency, thread_name_prefix="repair-principle") as repair_principle_pool,
        ThreadPoolExecutor(max_workers=repair_image_concurrency, thread_name_prefix="repair-image") as repair_image_pool,
    ):
        batches = (
            iter_xml_article_batches(
                source,
                converted_json_dir=database.converted_json_dir,
                converter_script=xml_converter_script,
                batch_size=batch_size,
                preparation_concurrency=xml_preparation_concurrency,
                startup_batch_size=xml_startup_batch_size,
                output_dir=excluded_database_root,
                screening_enabled=screening_enabled,
                strict_steel_scope=strict_steel_scope,
            )
            if xml_converter_script is not None
            else iter_article_batches(
                source,
                output_dir=excluded_database_root,
                batch_size=batch_size,
                screening_enabled=screening_enabled,
                strict_steel_scope=strict_steel_scope,
            )
        )
        source_queue: Queue[Any] = Queue(maxsize=max(1, batch_size))
        source_done_marker = object()
        source_errors: list[BaseException] = []

        def produce_source_inputs() -> None:
            try:
                for batch in batches:
                    for article_input in batch:
                        article_slots.acquire()
                        source_queue.put(article_input)
            except BaseException as exc:
                source_errors.append(exc)
            finally:
                source_queue.put(source_done_marker)

        def submit_article_input(article_input: dict[str, Any]) -> None:
            try:
                job = database.register_article(article_input)
            except Exception as exc:
                error = _safe_error(exc)
                relative_path = str(article_input.get("relative_path") or "unknown.xml")
                failed_job = {"article_id": Path(relative_path).stem, "relative_path": relative_path}
                _progress(failed_job["article_id"], "database_register", "failed", detail=error["error_type"])
                summaries.append({
                    **failed_job,
                    "status": "failed",
                    "record_count": 0,
                    "record_status_counts": {},
                    "error": error,
                })
                update_article_progress(failed_job, "failed")
                return

            try:
                state = database.load_state(job["state_path"])
                screening = job.get("screening") or state.get("screening") or {}
                if (
                    not job.get("load_error")
                    and screening.get("enabled", screening_enabled)
                    and not screening.get("eligible", True)
                ):
                    screened_status = str(screening.get("status") or "screened_out_non_metal")
                    final_state = database.finish_article(job["state_path"], screened_status)
                    _progress(
                        job["article_id"],
                        "article_screening",
                        screened_status,
                        detail=str(screening.get("reason") or "excluded_by_vocabulary"),
                    )
                    summaries.append(_summary(final_state, skipped=True))
                    update_article_progress(job, screened_status)
                    return

                terminal_statuses = {
                    "completed",
                    "manual_review",
                    "screened_out_non_metal",
                    "screened_out_non_steel",
                    "screened_out_no_valid_steel_records",
                }
                if failed_article_policy == "skip":
                    terminal_statuses.add("failed")
                if state.get("status") in terminal_statuses:
                    checkpoint_status = str(state["status"])
                    _progress(job["article_id"], "article", f"skipped_{checkpoint_status}_checkpoint")
                    summaries.append(_summary(state, skipped=True))
                    update_article_progress(job, checkpoint_status)
                    return

                database.start_article(job["state_path"])
                if job.get("load_error"):
                    input_stage = "input_xml" if xml_converter_script is not None else "input_json"
                    _progress(
                        job["article_id"],
                        input_stage,
                        "failed",
                        detail=job["load_error"].get("error_type", "parse_error"),
                    )
                    _save_article_failure(job, database, "__input_parse__", job["load_error"])
                    failed_state = database.finish_article(
                        job["state_path"], "failed", error=job["load_error"]
                    )
                    summaries.append(_summary(failed_state))
                    update_article_progress(job, "failed")
                    return

                state = database.load_state(job["state_path"])
                plan = state.get("article_plan") if state.get("plan_status") == "completed" else None
                if isinstance(plan, dict) and plan.get("base_extraction_version") == 1:
                    _progress(job["article_id"], "base_extraction", "reused_checkpoint")
                    enqueue_article_plan(job, plan)
                else:
                    database.mark_plan_running(job["state_path"])
                    future = base_pool.submit(_extract_base_plan, job, database, base_graph)
                    base_futures[future] = job
            except Exception as exc:
                finish_article_error(job, exc, "failed")

        source_thread = Thread(
            target=produce_source_inputs,
            name="article-input-producer",
            daemon=True,
        )
        source_thread.start()
        source_finished = False
        try:
            while (
                not source_finished
                or base_futures
                or figure_download_futures
                or repair_base_futures
                or principle_futures
                or image_futures
                or verification_futures
            ):
                received_input = False
                try:
                    source_item = source_queue.get(timeout=0.05)
                except Empty:
                    source_item = None
                if source_item is source_done_marker:
                    source_finished = True
                elif source_item is not None:
                    received_input = True
                    submit_article_input(source_item)

                pending = (
                    set(base_futures)
                    | set(figure_download_futures)
                    | set(repair_base_futures)
                    | set(principle_futures)
                    | set(image_futures)
                    | set(verification_futures)
                )
                if pending:
                    done, _ = wait(
                        pending,
                        timeout=0 if received_input else 0.05,
                        return_when=FIRST_COMPLETED,
                    )
                    if done:
                        process_completed(done)
        finally:
            progress_bar.close()

        source_thread.join()
        if source_errors:
            raise source_errors[0]
    return summaries


def _extract_base_plan(
    job: dict[str, Any],
    database: FileDatabase,
    base_graph: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract and persist one article's base plan on the dedicated pool."""
    _progress(job["article_id"], "base_extraction", "started")
    try:
        extracted = base_graph.invoke(
            {
                "article_id": job["article_id"],
                "relative_path": job["relative_path"],
                "source_context": _build_base_extraction_context(job["article"]),
            }
        )
        plan = _normalize_base_extraction(
            extracted.get("base_extraction"), job["article_id"]
        )
        database.save_plan(job["state_path"], plan)
        _progress(
            job["article_id"],
            "base_extraction",
            "completed",
            detail=f"records={len(plan['records'])}",
        )
        return plan, None
    except Exception as exc:
        error = _safe_error(exc)
        database.mark_plan_failed(job["state_path"], error)
        _save_article_failure(job, database, "__base_extraction__", error)
        failed_state = database.finish_article(
            job["state_path"], "failed", error=error
        )
        _progress(
            job["article_id"],
            "base_extraction",
            "failed",
            detail=error["error_type"],
        )
        return None, _summary(failed_state)


def _repair_base_record(context: dict[str, Any], base_graph: Any) -> dict[str, Any]:
    """Re-run the article-level base extractor with verification error feedback."""
    job = context["job"]
    repair_issues = deepcopy(context.get("repair_issues", []))
    repair_round = max(1, int(context.get("repair_round", 1)))
    repair_feedback = _build_repair_feedback(
        repair_issues,
        repair_round=repair_round,
        target_stage="base_extraction",
        record_id=context["record_id"],
        previous_record=context.get("complete_entry") or context.get("record_plan"),
    ) or deepcopy(context.get("repair_feedback"))
    extracted = base_graph.invoke(
        {
            "article_id": job["article_id"],
            "relative_path": job["relative_path"],
            "source_context": _build_base_extraction_context(job["article"]),
            "force_stage": "base_extraction",
            "repair_round": repair_round,
            "repair_issues": repair_issues,
            "repair_feedback": repair_feedback,
        }
    )
    plan = _normalize_base_extraction(extracted.get("base_extraction"), job["article_id"])
    target_order = int(context.get("record_order", 1))
    candidates = plan.get("records", [])
    if target_order > 0 and target_order <= len(candidates):
        target = candidates[target_order - 1]
    else:
        target = next(
            (
                row for row in candidates
                if row.get("material_name") == context["record_plan"].get("material_name")
            ),
            None,
        )
    if not isinstance(target, dict):
        raise ValueError("base_extraction repair did not return the target record.")
    target = normalize_record_shape(target)
    target["record_id"] = context["record_id"]
    return {"complete_entry": target}


def _count_article_files(
    source: Path, excluded_root: Path | None, *, suffix: str
) -> int:
    count = 0
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix.lower() != suffix.lower():
            continue
        if suffix.lower() == ".xml" and path.name.lower().endswith(".caption.xml"):
            continue
        if excluded_root is not None:
            try:
                path.resolve().relative_to(excluded_root)
                continue
            except ValueError:
                pass
        count += 1
    return count


def _complete_entry(
    result: Any, base_record: dict[str, Any], record_id: str
) -> dict[str, Any]:
    entry = result.get("complete_entry") if isinstance(result, dict) else None
    if not isinstance(entry, dict) and isinstance(result, dict):
        entry = result.get("record")
    if not isinstance(entry, dict) and isinstance(result, dict):
        entry = result
    if not isinstance(entry, dict):
        entry = deepcopy(base_record)
    else:
        entry = {**deepcopy(base_record), **deepcopy(entry)}
    entry = normalize_record_shape(entry)
    entry["record_id"] = record_id
    return entry


def _normalize_base_extraction(value: Any, article_id: str) -> dict[str, Any]:
    """Assign stable row IDs and normalize every record to the canonical shape."""
    result = as_agent_result(value, "main_agent")
    raw_records = result.get("records")
    if not isinstance(raw_records, list):
        raise ValueError("main_agent base extraction must contain a 'records' array.")
    valid_records: list[dict[str, Any]] = []
    warnings: list[str] = []
    for index, raw in enumerate(raw_records, start=1):
        if not isinstance(raw, dict):
            warnings.append(f"Base extraction item {index} is not an object and was skipped.")
            continue
        valid_records.append(normalize_record_shape(raw))

    accepted, rejected = filter_steel_records(valid_records)
    for row in rejected:
        warnings.append(
            "Base extraction item "
            f"{row['index']} was excluded because its classification is missing "
            f"or outside the allowed steel taxonomy ({row['reason']})."
        )

    records: list[dict[str, Any]] = []
    for index, raw in enumerate(accepted, start=1):
        record = normalize_record_shape(raw)
        record["doi"] = article_id
        record["record_id"] = f"record_{index:04d}"
        records.append(record)
    plan = {
        "base_extraction_version": 1,
        "records": records,
        "validation_warnings": warnings,
        "rejected_record_count": len(rejected),
        "rejected_records": rejected,
    }
    if not records:
        plan["scope_status"] = "screened_out_no_valid_steel_records"
    return plan


def _build_base_extraction_context(article: dict[str, Any]) -> dict[str, Any]:
    """Build compact article context for Agent 1 while preserving tables."""
    context = build_source_context(article)
    if "sections_tree" not in context and isinstance(context.get("predata"), list):
        context["predata"] = context["predata"][1:-1]
    if isinstance(article.get("tables"), list):
        context["tables"] = deepcopy(article["tables"])
    return context


def _save_article_failure(
    job: dict[str, Any],
    database: FileDatabase,
    record_id: str,
    error: dict[str, Any],
) -> None:
    row = normalize_final_record(
        {
            "doi": job.get("article_id"),
            "schema_version": RECORD_SCHEMA_VERSION,
            "article_id": job["article_id"],
            "record_id": record_id,
            "record_order": 0,
            "record_status": "failed",
            "manual_review_required": True,
            "manual_review_reasons": ["article_processing_failed"],
            "complete_entry": {},
            "source_verification": {"status": "not_run"},
            "rule_check": {
                "completed": True,
                "passed": False,
                "warnings": [error.get("message", "Article-level processing failed.")],
            },
            "filter_reasons": [],
            "errors": [error],
        }
    )
    database.save_record_result(job["state_path"], record_id, row, "failed", [error])


def _summary(state: dict[str, Any], *, skipped: bool = False) -> dict[str, Any]:
    counts: dict[str, int] = {}
    records = state.get("records", {})
    for record in records.values():
        status = str(record.get("status", "pending"))
        counts[status] = counts.get(status, 0) + 1
    return {
        "article_id": state.get("article_id"),
        "relative_path": state.get("relative_path"),
        "status": state.get("status"),
        "record_count": len(records),
        "record_status_counts": counts,
        "output_path": state.get("output_path"),
        "unqualified_path": state.get("unqualified_path"),
        "manual_review_path": state.get("manual_review_path"),
        "screening": deepcopy(state.get("screening", {})),
        "skipped_completed": skipped,
    }


def _safe_error(exc: Exception) -> dict[str, str]:
    message = str(exc)
    message = re.sub(r"(?i)(sk-[a-z0-9_-]{12,})", "[REDACTED]", message)
    message = re.sub(r"(?i)(bearer\s+)[a-z0-9._~+/-]+=*", r"\1[REDACTED]", message)
    message = re.sub(r"(?i)(api[_-]?key\s*[:=]\s*)\S+", r"\1[REDACTED]", message)
    return {"error_type": type(exc).__name__, "message": message[:500] or "No error message provided."}


def _langgraph_api() -> tuple[Any, Any, Any]:
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError(
            "LangGraph is required to run the extraction workflow. Install dependencies with `pip install -r requirements.txt`."
        ) from exc
    return StateGraph, START, END
