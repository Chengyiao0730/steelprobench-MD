"""Fast text-only XML preparation before Agent 1 + lazy figure download after Agent 1."""

from __future__ import annotations

import json
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Iterator, Mapping

from metal_dataset.scope_filter import screen_article
from metal_dataset.xml_ingest import (
    _convert_xml,
    _failed_article_input,
    _is_within,
    _normalize_figure_rows,
    _safe_error,
)
from v2.figure_downloader import process_paper_parallel


def iter_xml_article_batches_v2(
    input_dir: str | Path,
    *,
    converted_json_dir: str | Path,
    converter_script: str | Path,
    batch_size: int = 24,
    preparation_concurrency: int = 8,
    startup_batch_size: int = 1,
    output_dir: str | Path | None = None,
    screening_enabled: bool = True,
    strict_steel_scope: bool = True,
) -> Iterator[list[dict[str, Any]]]:
    """Convert XML->JSON and run deterministic screening WITHOUT blocking on figure downloads.

    Figures are downloaded lazily AFTER Agent 1 confirms >= 1 qualifying steel record.
    """
    if min(batch_size, preparation_concurrency, startup_batch_size) < 1:
        raise ValueError("Batch size and XML preparation settings must be at least 1")
    source_root = Path(input_dir).expanduser().resolve()
    if not source_root.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {source_root}")
    excluded_root = Path(output_dir).expanduser().resolve() if output_dir else None
    paths = sorted(
        path
        for path in source_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".xml"
        and not path.name.lower().endswith(".caption.xml")
        and not _is_within(path.resolve(), excluded_root)
    )
    if not paths:
        raise FileNotFoundError(f"No XML files found under {source_root}")

    converted_root = Path(converted_json_dir).expanduser().resolve()
    path_iter = iter(paths)
    startup_batch: list[dict[str, Any]] = []
    pending: dict[Future[dict[str, Any]], Path] = {}
    worker_count = min(preparation_concurrency, max(batch_size, 1))

    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="v2-xml-prepare",
    ) as pool:
        def submit_next() -> bool:
            try:
                xml_path = next(path_iter)
            except StopIteration:
                return False
            future = pool.submit(
                _prepare_xml_text_only,
                xml_path,
                source_root,
                converted_root,
                converter_script,
                screening_enabled,
                strict_steel_scope,
            )
            pending[future] = xml_path
            return True

        for _ in range(min(worker_count, len(paths))):
            submit_next()

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                xml_path = pending.pop(future)
                try:
                    prepared = future.result()
                except Exception as exc:
                    prepared = dict(_failed_article_input(exc, xml_path, source_root))
                    prepared["figures_deferred"] = True
                if len(startup_batch) < startup_batch_size:
                    startup_batch.append(prepared)
                    if len(startup_batch) >= startup_batch_size:
                        yield startup_batch
                        startup_batch = []
                else:
                    yield [prepared]
                submit_next()

        if startup_batch:
            yield startup_batch


def _prepare_xml_text_only(
    xml_path: Path,
    source_root: Path,
    converted_root: Path,
    converter_script: str | Path,
    screening_enabled: bool,
    strict_steel_scope: bool,
) -> dict[str, Any]:
    """Convert one XML file to structured JSON (reusing cached JSON) and run deterministic screening.

    Figure downloading is intentionally deferred until Agent 1 confirms that the
    paper contains at least one qualifying metallic/steel material record.
    """
    relative = xml_path.relative_to(source_root).as_posix()
    json_path = converted_root / Path(relative).with_suffix(".json")
    article: dict[str, Any] = {}
    load_error: dict[str, str] | None = None
    try:
        # Reuse already converted JSON when present and non-empty to speed up resumes
        if not (json_path.is_file() and json_path.stat().st_size > 0):
            _convert_xml(xml_path, json_path, converter_script)
        with json_path.open("r", encoding="utf-8") as stream:
            converted = json.load(stream)
        if not isinstance(converted, dict):
            raise TypeError("Converted JSON root must be an object.")
        article = converted
        screening = screen_article(
            article,
            enabled=screening_enabled,
            strict_steel_scope=strict_steel_scope,
        )
    except Exception as exc:
        load_error = _safe_error(exc)
        screening = {
            "enabled": bool(screening_enabled),
            "strict_steel_scope": bool(strict_steel_scope),
            "eligible": False,
            "status": "screened_out_invalid_input",
            "reason": "input_parse_failed",
            "metal_hits": [],
            "steel_hits": [],
            "excluded_hits": [],
        }

    return {
        "source_path": str(xml_path.resolve()),
        "relative_path": relative,
        "article": article,
        "load_error": load_error,
        "figures": [],
        "figure_error": None,
        "figures_deferred": True,
        "screening": screening,
    }


def download_article_figures_v2(
    xml_path: str | Path,
    relative_path: str,
    figures_root: str | Path,
    figure_settings: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str] | None]:
    """Download and validate figures lazily for one article after Agent 1."""
    src = Path(xml_path)
    if src.suffix.lower() != ".xml" or not src.is_file():
        return [], None
    figure_output = Path(figures_root).expanduser().resolve() / Path(relative_path).parent
    settings = dict(figure_settings or {})
    try:
        rows = process_paper_parallel(src, figure_output, settings=settings)
        normalized = _normalize_figure_rows(rows)
        successful = sum(1 for row in normalized if row.get("image_valid"))
        print(
            f"[v2:figures] article={src.name} total={len(normalized)} "
            f"downloaded_or_cached={successful}",
            flush=True,
        )
        return normalized, None
    except Exception as exc:
        err = _safe_error(exc)
        print(
            f"[v2:figures] article={src.name} status=failed error={err['error_type']}",
            flush=True,
        )
        return [], err
