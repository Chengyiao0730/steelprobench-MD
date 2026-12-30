"""Folder-backed article database, resumable checkpoints, and JSONL materialization."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from metal_dataset.contracts import ArticleInput
from metal_dataset.io import build_article_id
from metal_dataset.record_schema import (
    RECORD_SCHEMA_VERSION,
    choose_duplicate_groups,
    normalize_final_record,
)


WORKFLOW_VERSION = 10


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _figure_manifest_hash(figures: list[dict[str, Any]]) -> str:
    manifest = [
        {
            key: figure.get(key)
            for key in (
                "figure_id",
                "figure",
                "caption",
                "caption_path",
                "image_path",
                "caption_valid",
                "image_valid",
            )
        }
        for figure in figures
        if isinstance(figure, dict)
    ]
    return hashlib.sha256(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _refresh_identifiers(state: dict[str, Any], article_id: str, doi: str | None) -> None:
    """Correct legacy identifiers in cached records without rerunning agents."""
    for row in (state.get("article_plan") or {}).get("records", []):
        row["doi"] = doi
    for record in state.get("records", {}).values():
        if isinstance(record.get("record_plan"), dict):
            record["record_plan"]["doi"] = doi
        for stage in record.get("stages", {}).values():
            entry = (stage.get("result") or {}).get("complete_entry")
            if isinstance(entry, dict):
                entry["doi"] = doi
        result = record.get("result")
        if isinstance(result, dict):
            result.update(article_id=article_id, doi=doi)


class FileDatabase:
    """A file-backed database for source files, article state, deferred figures, and JSONL rows."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.inputs_dir = self.root / "inputs"
        self.outputs_dir = self.root / "outputs"
        self.unqualified_dir = self.root / "unqualified"
        self.manual_review_dir = self.root / "manual_review"
        self.states_dir = self.root / "states"
        self.converted_json_dir = self.root / "converted_json"
        self.figures_dir = self.root / "figures"
        self._lock = threading.RLock()
        for directory in (
            self.inputs_dir,
            self.outputs_dir,
            self.unqualified_dir,
            self.manual_review_dir,
            self.states_dir,
            self.converted_json_dir,
            self.figures_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def register_article(self, article_input: ArticleInput) -> dict[str, Any]:
        """Archive one source input and initialize or reuse its persistent state."""
        deferred = bool(article_input.get("figures_deferred", False))
        relative = _safe_relative_path(article_input["relative_path"])
        source_path = Path(article_input["source_path"]).expanduser().resolve()
        load_error = deepcopy(article_input.get("load_error"))
        screening = deepcopy(article_input.get("screening", {}))
        screening_policy = {
            "enabled": bool(screening.get("enabled", True)),
            "strict_steel_scope": bool(screening.get("strict_steel_scope", True)),
        }
        try:
            source_bytes: bytes | None = source_path.read_bytes()
            input_hash = hashlib.sha256(source_bytes).hexdigest()
        except OSError as exc:
            source_bytes = None
            input_hash = hashlib.sha256(f"unreadable:{source_path}:{type(exc).__name__}".encode()).hexdigest()
            load_error = {
                "error_type": type(exc).__name__,
                "message": "The input file could not be read or archived.",
            }
        archive_path = self.inputs_dir / relative
        converted_json_path = self.converted_json_dir / relative.with_suffix(".json")
        output_path = self.outputs_dir / relative.with_suffix(".jsonl")
        unqualified_path = self.unqualified_dir / relative.with_suffix(".jsonl")
        manual_review_path = self.manual_review_dir / relative.with_suffix(".jsonl")
        state_path = self.states_dir / relative.with_suffix(".state.json")
        article_id, id_source = build_article_id(article_input["article"], str(source_path))
        doi = article_id if id_source == "doi" else None
        figures = deepcopy(article_input.get("figures", []))
        figure_error = deepcopy(article_input.get("figure_error"))

        with self._lock:
            if source_bytes is not None and archive_path.resolve() != source_path:
                _atomic_write_bytes(archive_path, source_bytes)
            old_state = self._read_state(state_path)
            if deferred and old_state is not None and old_state.get("figures_downloaded"):
                figures = deepcopy(old_state.get("figures", []))
                figure_error = deepcopy(old_state.get("figure_error"))
            figure_manifest_sha256 = _figure_manifest_hash(figures)
            same_input = old_state is not None and old_state.get("input_sha256") == input_hash
            screening_policy_changed = (
                same_input
                and old_state is not None
                and old_state.get("screening_policy") != screening_policy
            )
            workflow_changed = same_input and (
                old_state.get("workflow_version") != WORKFLOW_VERSION
                or screening_policy_changed
            )
            if workflow_changed and old_state is not None:
                self._archive_old_workflow(old_state, state_path, output_path)
            changed = old_state is None or not same_input or workflow_changed
            if changed:
                now = utc_now()
                state = {
                    "schema_version": 1,
                    "workflow_version": WORKFLOW_VERSION,
                    "article_id": article_id,
                    "id_source": id_source,
                    "relative_path": relative.as_posix(),
                    "source_path": str(source_path),
                    "archived_input": str(archive_path),
                    "converted_json_path": str(converted_json_path),
                    "output_path": str(output_path),
                    "unqualified_path": str(unqualified_path),
                    "manual_review_path": str(manual_review_path),
                    "input_sha256": input_hash,
                    "figure_manifest_sha256": figure_manifest_sha256,
                    "figures": figures,
                    "figure_error": figure_error,
                    "figures_downloaded": not deferred,
                    "screening": screening,
                    "screening_policy": screening_policy,
                    "status": "queued",
                    "attempts": 0,
                    "article_plan": None,
                    "plan_status": "pending",
                    "plan_attempts": 0,
                    "records": {},
                    "load_error": deepcopy(load_error),
                    "last_error": None,
                    "created_at": now,
                    "updated_at": now,
                }
                _atomic_write_json(state_path, state)
                _atomic_write_text(output_path, "")
                _atomic_write_text(unqualified_path, "")
                _atomic_write_text(manual_review_path, "")
            else:
                state = old_state
                if not load_error and (state.get("id_source") != "doi" or state.get("article_id") != article_id):
                    _refresh_identifiers(state, article_id, doi)
                figures_changed = state.get("figure_manifest_sha256") != figure_manifest_sha256
                if figures_changed and state.get("figure_manifest_sha256") is not None:
                    # New downloads/captions require refreshing image association
                    # and final JSONL rows, while cached text extraction remains valid.
                    for record in state.get("records", {}).values():
                        record.setdefault("stages", {}).pop("image_analysis", None)
                        record.pop("result", None)
                        record["status"] = "pending"
                    if state.get("plan_status") == "completed":
                        state["status"] = "queued"
                state["article_id"] = article_id
                state["id_source"] = id_source
                state["source_path"] = str(source_path)
                state["archived_input"] = str(archive_path)
                state["converted_json_path"] = str(converted_json_path)
                state["output_path"] = str(output_path)
                state["unqualified_path"] = str(unqualified_path)
                state["manual_review_path"] = str(manual_review_path)
                state["figure_manifest_sha256"] = figure_manifest_sha256
                state["figures"] = figures
                state["figure_error"] = figure_error
                state["screening"] = screening
                state["screening_policy"] = screening_policy
                if load_error:
                    state["load_error"] = deepcopy(load_error)
                else:
                    state.pop("load_error", None)
                state["updated_at"] = utc_now()
                _atomic_write_json(state_path, state)
                self._sync_jsonl(state)

            figures_downloaded = bool(state.get("figures_downloaded", not deferred))

        return {
            "article_id": article_id,
            "doi": doi,
            "id_source": id_source,
            "relative_path": relative.as_posix(),
            "source_path": str(source_path),
            "archive_path": str(archive_path),
            "converted_json_path": str(converted_json_path),
            "state_path": str(state_path),
            "output_path": str(output_path),
            "unqualified_path": str(unqualified_path),
            "manual_review_path": str(manual_review_path),
            "input_sha256": input_hash,
            "article": deepcopy(article_input["article"]),
            "figures": figures,
            "figure_error": figure_error,
            "figures_downloaded": figures_downloaded,
            "screening": screening,
            "load_error": load_error,
        }

    def save_article_figures(
        self,
        state_path: str | Path,
        figures: list[dict[str, Any]],
        figure_error: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Persist lazily downloaded figures after Agent 1 confirms qualifying records."""
        with self._lock:
            state = self.load_state(state_path)
            state["figures"] = deepcopy(figures)
            state["figure_error"] = deepcopy(figure_error)
            state["figure_manifest_sha256"] = _figure_manifest_hash(figures)
            state["figures_downloaded"] = True
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)
            return state

    def _archive_old_workflow(
        self,
        old_state: dict[str, Any],
        state_path: Path,
        output_path: Path,
    ) -> None:
        """Keep prior workflow artifacts before resetting to a new pipeline."""
        raw_version = old_state.get("workflow_version")
        old_version = "legacy" if raw_version is None else str(raw_version)
        version_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", old_version)[:40] or "legacy"
        legacy_root = self.root / "legacy_workflows" / f"v{version_label}"
        relative = _safe_relative_path(str(old_state.get("relative_path", state_path.name)))
        archived_state = legacy_root / "states" / relative.with_suffix(".state.json")
        archived_output = legacy_root / "outputs" / relative.with_suffix(".jsonl")
        unqualified_path = Path(old_state.get("unqualified_path", ""))
        archived_unqualified = legacy_root / "unqualified" / relative.with_suffix(".jsonl")
        manual_review_path = Path(old_state.get("manual_review_path", ""))
        archived_manual_review = (
            legacy_root / "manual_review" / relative.with_suffix(".jsonl")
        )
        if state_path.exists() and not archived_state.exists():
            _atomic_write_bytes(archived_state, state_path.read_bytes())
        if output_path.exists() and not archived_output.exists():
            _atomic_write_bytes(archived_output, output_path.read_bytes())
        if unqualified_path.is_file() and not archived_unqualified.exists():
            _atomic_write_bytes(archived_unqualified, unqualified_path.read_bytes())
        if manual_review_path.is_file() and not archived_manual_review.exists():
            _atomic_write_bytes(archived_manual_review, manual_review_path.read_bytes())

    def load_state(self, state_path: str | Path) -> dict[str, Any]:
        # Reads can race with worker-thread writes and with Windows antivirus,
        # indexers, or backup tools briefly opening the state file. Serialize
        # in-process reads with writes and let _read_state retry short locks.
        with self._lock:
            state = self._read_state(Path(state_path))
        if state is None:
            raise FileNotFoundError(f"Missing article state file: {state_path}")
        return state

    def start_article(self, state_path: str | Path) -> dict[str, Any]:
        with self._lock:
            state = self.load_state(state_path)
            state["status"] = "running"
            state["attempts"] = int(state.get("attempts", 0)) + 1
            state["last_error"] = None
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)
            return state

    def save_plan(self, state_path: str | Path, plan: dict[str, Any]) -> None:
        with self._lock:
            state = self.load_state(state_path)
            state["article_plan"] = deepcopy(plan)
            state["plan_status"] = "completed"
            state["plan_attempts"] = int(state.get("plan_attempts", 0))
            state["last_error"] = None
            state.setdefault("records", {}).pop("__article_plan__", None)
            state.setdefault("records", {}).pop("__base_extraction__", None)
            state.setdefault("records", {}).pop("__input_parse__", None)
            for order, plan_record in enumerate(plan.get("records", []), start=1):
                record_id = plan_record.get("record_id")
                if not isinstance(record_id, str) or not record_id:
                    continue
                record = state.setdefault("records", {}).setdefault(record_id, _new_record_state(record_id))
                record["record_plan"] = deepcopy(plan_record)
                record["record_order"] = order
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)
            self._sync_jsonl(state)

    def start_record(
        self,
        state_path: str | Path,
        record_id: str,
        record_plan: dict[str, Any],
        record_order: int,
    ) -> None:
        with self._lock:
            state = self.load_state(state_path)
            record = state.setdefault("records", {}).setdefault(record_id, _new_record_state(record_id))
            record["record_plan"] = deepcopy(record_plan)
            record["record_order"] = record_order
            record["status"] = "running"
            record["attempts"] = int(record.get("attempts", 0)) + 1
            record["updated_at"] = utc_now()
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)

    def mark_plan_running(self, state_path: str | Path) -> None:
        with self._lock:
            state = self.load_state(state_path)
            state["plan_status"] = "running"
            state["plan_attempts"] = int(state.get("plan_attempts", 0)) + 1
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)

    def mark_plan_failed(self, state_path: str | Path, error: dict[str, Any]) -> None:
        with self._lock:
            state = self.load_state(state_path)
            state["plan_status"] = "failed"
            state["last_error"] = deepcopy(error)
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)

    def get_stage(
        self, state_path: str | Path, record_id: str, stage_name: str
    ) -> dict[str, Any] | None:
        state = self.load_state(state_path)
        record = state.get("records", {}).get(record_id, {})
        stage = record.get("stages", {}).get(stage_name)
        return deepcopy(stage) if isinstance(stage, dict) else None

    def mark_stage_running(self, state_path: str | Path, record_id: str, stage_name: str) -> None:
        with self._lock:
            state = self.load_state(state_path)
            record = state.setdefault("records", {}).setdefault(record_id, _new_record_state(record_id))
            stage = record.setdefault("stages", {}).setdefault(stage_name, {})
            stage.update(
                {
                    "status": "running",
                    "attempts": int(stage.get("attempts", 0)) + 1,
                    "updated_at": utc_now(),
                }
            )
            record["status"] = "running"
            record["updated_at"] = utc_now()
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)

    def save_stage_result(
        self,
        state_path: str | Path,
        record_id: str,
        stage_name: str,
        result: dict[str, Any],
    ) -> None:
        self._update_stage(state_path, record_id, stage_name, {"status": "completed", "result": result})

    def save_stage_error(
        self,
        state_path: str | Path,
        record_id: str,
        stage_name: str,
        error: dict[str, Any],
    ) -> None:
        self._update_stage(state_path, record_id, stage_name, {"status": "failed", "error": error})

    def save_record_result(
        self,
        state_path: str | Path,
        record_id: str,
        result: dict[str, Any],
        status: str,
        errors: list[dict[str, Any]],
    ) -> None:
        with self._lock:
            state = self.load_state(state_path)
            record = state.setdefault("records", {}).setdefault(record_id, _new_record_state(record_id))
            record.update(
                {
                    "status": status,
                    "result": deepcopy(result),
                    "errors": deepcopy(errors),
                    "updated_at": utc_now(),
                }
            )
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)
            self._sync_jsonl(state)

    def deduplicate_completed_records(self, state_path: str | Path) -> dict[str, str]:
        """Deduplicate verified same-state records without calling a model.

        Duplicate rows remain in the state file as ``deduplicated`` audit rows,
        but are excluded from both materialized JSONL files. The richer winner
        keeps the union of principles, figures, and source evidence.
        """
        with self._lock:
            state = self.load_state(state_path)
            records = state.setdefault("records", {})
            candidates = {
                str(record_id): record.get("result")
                for record_id, record in records.items()
                if isinstance(record, dict)
                and record.get("status") == "completed"
                and isinstance(record.get("result"), dict)
            }
            updated, duplicate_of = choose_duplicate_groups(candidates)
            now = utc_now()
            if not duplicate_of:
                return {}

            for record_id, result in updated.items():
                record = records.get(record_id)
                if isinstance(record, dict) and record_id not in duplicate_of:
                    record["result"] = deepcopy(result)
                    record["updated_at"] = now

            for duplicate_id, winner_id in duplicate_of.items():
                record = records.get(duplicate_id)
                if not isinstance(record, dict):
                    continue
                result = deepcopy(updated.get(duplicate_id, record.get("result", {})))
                result["schema_version"] = RECORD_SCHEMA_VERSION
                result["record_status"] = "deduplicated"
                result["manual_review_required"] = False
                result["manual_review_reasons"] = []
                result["filter_reasons"] = []
                result["deduplication"] = {"status": "duplicate", "duplicate_of": winner_id}
                result["rule_check"] = {
                    "completed": True,
                    "passed": True,
                    "warnings": [f"Duplicate of {winner_id}; excluded from JSONL outputs."],
                }
                record["status"] = "deduplicated"
                record["result"] = result
                record["errors"] = []
                record["updated_at"] = now

            state["deduplication"] = {
                "last_run_at": now,
                "duplicate_count": len(duplicate_of),
                "duplicate_of": deepcopy(duplicate_of),
            }
            state["updated_at"] = now
            _atomic_write_json(Path(state_path), state)
            self._sync_jsonl(state)
            return duplicate_of

    def finish_article(
        self,
        state_path: str | Path,
        status: str,
        *,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            state = self.load_state(state_path)
            state["status"] = status
            state["last_error"] = deepcopy(error)
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)
            self._sync_jsonl(state)
            return state

    def list_status(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for state_path in sorted(self.states_dir.rglob("*.state.json")):
            state = self._read_state(state_path)
            if state is None:
                continue
            records = state.get("records", {})
            counts: dict[str, int] = {}
            for record in records.values():
                status = str(record.get("status", "pending"))
                counts[status] = counts.get(status, 0) + 1
            rows.append(
                {
                    "article_id": state.get("article_id"),
                    "relative_path": state.get("relative_path"),
                    "status": state.get("status"),
                    "record_count": len(records),
                    "record_status_counts": counts,
                    "updated_at": state.get("updated_at"),
                    "output_path": state.get("output_path"),
                    "unqualified_path": state.get("unqualified_path"),
                    "manual_review_path": state.get("manual_review_path"),
                    "figure_count": len(state.get("figures", [])),
                    "screening": deepcopy(state.get("screening", {})),
                    "plan_status": state.get("plan_status"),
                    "last_error": state.get("last_error"),
                }
            )
        return rows

    def _update_stage(
        self,
        state_path: str | Path,
        record_id: str,
        stage_name: str,
        updates: dict[str, Any],
    ) -> None:
        with self._lock:
            state = self.load_state(state_path)
            record = state.setdefault("records", {}).setdefault(record_id, _new_record_state(record_id))
            stage = record.setdefault("stages", {}).setdefault(stage_name, {})
            attempts = int(stage.get("attempts", 0))
            stage.update(deepcopy(updates))
            stage["attempts"] = attempts
            if updates.get("status") == "completed":
                stage.pop("error", None)
            elif updates.get("status") == "failed":
                stage.pop("result", None)
            stage["updated_at"] = utc_now()
            if stage_name in {"structured_extraction", "principle_analysis"}:
                record.setdefault("stages", {}).pop("source_verification", None)
            record["updated_at"] = utc_now()
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)

    def _sync_jsonl(self, state: dict[str, Any]) -> None:
        output_path = Path(state["output_path"])
        unqualified_path = Path(
            state.get(
                "unqualified_path",
                self.unqualified_dir
                / _safe_relative_path(str(state.get("relative_path", "article.json"))).with_suffix(".jsonl"),
            )
        )
        manual_review_path = Path(
            state.get(
                "manual_review_path",
                self.manual_review_dir
                / _safe_relative_path(str(state.get("relative_path", "article.json"))).with_suffix(".jsonl"),
            )
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        all_rows = []
        for record in state.get("records", {}).values():
            if not isinstance(record, dict) or not isinstance(record.get("result"), dict):
                continue
            row = record["result"]
            # Current workflow rows are normalized final records. Re-normalize
            # them while materializing JSONL so resumed articles also receive
            # the canonical key order. Keep tiny legacy test/audit rows intact.
            if "schema_version" in row or any(
                field in row for field in ("doi", "material_name", "elemental_composition")
            ):
                row = normalize_final_record(row)
            all_rows.append(row)
        all_rows.sort(
            key=lambda row: (int(row.get("record_order", 0)), str(row.get("record_id", "")))
        )
        def needs_manual_review(row: dict[str, Any]) -> bool:
            return bool(row.get("manual_review_required")) or row.get(
                "record_status"
            ) in {"manual_review", "partial", "failed"}

        def excluded_by_quality_rules(row: dict[str, Any]) -> bool:
            return row.get("record_status") in {"filtered_out", "deduplicated"}

        manual_rows = [
            row
            for row in all_rows
            if not excluded_by_quality_rules(row) and needs_manual_review(row)
        ]
        unqualified_rows = [
            row
            for row in all_rows
            if not excluded_by_quality_rules(row)
            and row.get("record_status") == "unqualified"
        ]
        output_rows = [
            row
            for row in all_rows
            if not excluded_by_quality_rules(row)
            and (
                row.get("record_status") in {"qualified", "completed"}
                or "record_status" not in row
            )
        ]

        def jsonl_text(rows: list[dict[str, Any]]) -> str:
            return "".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                + "\n"
                for row in rows
            )

        _atomic_write_text(output_path, jsonl_text(output_rows))
        _atomic_write_text(unqualified_path, jsonl_text(unqualified_rows))
        _atomic_write_text(manual_review_path, jsonl_text(manual_rows))

    @staticmethod
    def _read_state(path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        last_error: PermissionError | None = None
        for attempt in range(8):
            try:
                with path.open("r", encoding="utf-8") as stream:
                    state = json.load(stream)
                break
            except PermissionError as exc:
                last_error = exc
                if attempt == 7:
                    raise
                # Windows may temporarily deny a read while another process
                # replaces/scans the file. Back off without hiding a lasting
                # permission problem.
                time.sleep(0.05 * (2**attempt))
        else:  # pragma: no cover - the loop either breaks or raises above.
            if last_error is not None:
                raise last_error
            raise RuntimeError(f"Unable to read state file: {path}")
        if not isinstance(state, dict) or not isinstance(state.get("records", {}), dict):
            raise ValueError(f"Invalid article state file: {path}")
        return state


def _new_record_state(record_id: str) -> dict[str, Any]:
    return {"record_id": record_id, "status": "pending", "attempts": 0, "stages": {}, "updated_at": utc_now()}


def _safe_relative_path(relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe article-relative path: {relative_path}")
    return relative


def _atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = stream.name
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(temp_path, path)
    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def _atomic_write_bytes(path: str | Path, content: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_with_retry(temp_path, path)
    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def _replace_with_retry(source: str | Path, destination: str | Path) -> None:
    """Retry transient Windows file-lock denials during atomic replacement."""
    for attempt in range(6):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * (2**attempt))
