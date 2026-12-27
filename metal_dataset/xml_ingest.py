"""Prepare Elsevier XML articles for the extraction workflow."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from threading import RLock
from typing import Any, Iterator, Mapping

from metal_dataset.contracts import ArticleInput
from metal_dataset.scope_filter import screen_article


_CONVERTER_CACHE: dict[Path, Any] = {}
_MODULE_LOAD_LOCK = RLock()


def iter_xml_article_batches(
    input_dir: str | Path,
    *,
    converted_json_dir: str | Path,
    figures_dir: str | Path,
    converter_script: str | Path,
    figure_settings: Mapping[str, Any] | None = None,
    batch_size: int = 8,
    preparation_concurrency: int = 4,
    startup_batch_size: int = 1,
    output_dir: str | Path | None = None,
    screening_enabled: bool = True,
    strict_steel_scope: bool = True,
) -> Iterator[list[ArticleInput]]:
    """Prepare XMLs concurrently and yield as soon as the startup batch is ready.

    The converter's JSON is stored as a resumable intermediate artifact. Image
    download failures are recorded in ``figure_error`` and do not prevent text
    extraction; only figures with a non-empty caption and a valid local image
    are offered to the figure-linking agent. XML conversion and image download
    run in a bounded worker pool, so ready papers can enter extraction while
    the remaining input papers are still being prepared.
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
    figures_root = Path(figures_dir).expanduser().resolve()
    settings = dict(figure_settings or {})
    path_iter = iter(paths)
    startup_batch: list[ArticleInput] = []
    pending: dict[Future[ArticleInput], Path] = {}
    worker_count = min(preparation_concurrency, batch_size)

    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="metal-xml-prepare",
    ) as pool:
        def submit_next() -> bool:
            try:
                xml_path = next(path_iter)
            except StopIteration:
                return False
            prepare_settings = {
                **settings,
                "__screening_enabled": screening_enabled,
                "__strict_steel_scope": strict_steel_scope,
            }
            future = pool.submit(
                _prepare_xml_article,
                xml_path,
                source_root,
                converted_root,
                figures_root,
                converter_script,
                prepare_settings,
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
                    # The worker normally converts article failures into a
                    # per-paper result, but preserve isolation for unexpected
                    # preparation exceptions as well.
                    prepared = _failed_article_input(exc, xml_path, source_root)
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


def _prepare_xml_article(
    xml_path: Path,
    source_root: Path,
    converted_root: Path,
    figures_root: Path,
    converter_script: str | Path,
    figure_settings: dict[str, Any],
) -> ArticleInput:
    screening_enabled = bool(figure_settings.pop("__screening_enabled", True))
    strict_steel_scope = bool(figure_settings.pop("__strict_steel_scope", True))
    relative = xml_path.relative_to(source_root).as_posix()
    json_path = converted_root / Path(relative).with_suffix(".json")
    figure_output = figures_root / Path(relative).parent
    article: dict[str, Any] = {}
    load_error: dict[str, str] | None = None
    figures: list[dict[str, Any]] = []
    figure_error: dict[str, str] | None = None
    screening: dict[str, Any]
    try:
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

    if load_error is None and screening.get("eligible"):
        try:
            rows = _download_figures(xml_path, figure_output, figure_settings)
            figures = _normalize_figure_rows(rows)
        except Exception as exc:
            figure_error = _safe_error(exc)
            print(
                f"[figures] article={xml_path.name} status=failed "
                f"error={figure_error['error_type']}",
                flush=True,
            )

    item: dict[str, Any] = {
        "source_path": str(xml_path.resolve()),
        "relative_path": relative,
        "article": article,
        "load_error": load_error,
        "figures": figures,
        "figure_error": figure_error,
        "screening": screening,
    }
    return item  # type: ignore[return-value]


def _failed_article_input(
    exc: Exception, xml_path: Path, source_root: Path
) -> ArticleInput:
    error = _safe_error(exc)
    return {
        "source_path": str(xml_path.resolve()),
        "relative_path": xml_path.relative_to(source_root).as_posix(),
        "article": {},
        "load_error": error,
        "figures": [],
        "figure_error": None,
        "screening": {
            "enabled": True,
            "strict_steel_scope": True,
            "eligible": False,
            "status": "screened_out_invalid_input",
            "reason": "preparation_failed",
        },
    }


def _convert_xml(xml_path: Path, output_path: Path, converter_script: str | Path) -> None:
    converter = _load_module(Path(converter_script), "metal_dataset_xml2json")
    process_xml_file = getattr(converter, "process_xml_file", None)
    if not callable(process_xml_file):
        raise TypeError("xml2json module must expose process_xml_file(xml_path, output_dir).")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove stale derived JSON first because the user's converter catches
    # exceptions internally and otherwise might leave a previous conversion.
    output_path.unlink(missing_ok=True)
    # The supplied helper prints emoji status lines; suppress helper stdout so
    # a Windows code page cannot turn a successful conversion into an encoding
    # exception. The workflow emits its own ASCII-safe progress events.
    # Replace only this helper module's print function; redirect_stdout would
    # mutate process-global stdout and race with concurrent preparations.
    converter.print = lambda *_args, **_kwargs: None
    process_xml_file(str(xml_path), str(output_path.parent))
    if not output_path.is_file():
        raise RuntimeError(f"xml2json did not create the expected file: {output_path.name}")
    print(f"[xml] converted source={xml_path.name} json={output_path.name}", flush=True)


def _download_figures(
    xml_path: Path, output_dir: Path, settings: dict[str, Any]
) -> list[dict[str, Any]]:
    module_path = Path(__file__).resolve().parent.parent / "xmldimg.py"
    module = _load_module(module_path, "metal_dataset_xmldimg")
    process_paper = getattr(module, "process_paper", None)
    if not callable(process_paper):
        raise TypeError("xmldimg module must expose process_paper(xml_path, output_dir, settings=...).")
    module.print = lambda *_args, **_kwargs: None
    rows = process_paper(xml_path, output_dir, settings=settings)
    if not isinstance(rows, list):
        raise TypeError("xmldimg.process_paper must return a list of figure metadata rows.")
    successful = sum(
        isinstance(row, dict) and str(row.get("status", "")).lower()
        in {"downloaded", "already_exists"}
        for row in rows
    )
    print(
        f"[figures] article={xml_path.name} total={len(rows)} "
        f"downloaded_or_cached={successful}",
        flush=True,
    )
    return rows


def _load_module(path: Path, module_name: str) -> Any:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Required script was not found: {resolved}")
    with _MODULE_LOAD_LOCK:
        if module_name == "metal_dataset_xml2json" and resolved in _CONVERTER_CACHE:
            return _CONVERTER_CACHE[resolved]
        module = sys.modules.get(module_name)
        if module is not None and Path(getattr(module, "__file__", "")).resolve() == resolved:
            return module
        spec = importlib.util.spec_from_file_location(module_name, resolved)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not import helper script: {resolved}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
        if module_name == "metal_dataset_xml2json":
            _CONVERTER_CACHE[resolved] = module
        return module


def _normalize_figure_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        caption = str(row.get("caption") or "").strip()
        caption_path = str(row.get("caption_path") or "").strip()
        image_path = str(row.get("image_path") or "").strip()
        status = str(row.get("status") or "").strip().lower()
        valid_caption = bool(caption and caption_path and _is_nonempty_text(Path(caption_path)))
        valid_image = (
            status in {"downloaded", "already_exists"}
            and bool(image_path)
            and _is_valid_jpeg(Path(image_path))
        )
        normalized.append(
            {
                "figure_id": str(row.get("ref") or row.get("figure") or f"figure_{index:04d}"),
                "figure": str(row.get("figure") or row.get("ref") or f"Figure {index}"),
                "locator": str(row.get("ref") or ""),
                "caption": caption,
                "image_path": str(Path(image_path).resolve()) if valid_image else "",
                "caption_path": str(Path(caption_path).resolve()) if caption_path else "",
                "status": status,
                "image_quality": str(row.get("image_quality") or ""),
                "download_error": str(row.get("error") or ""),
                "caption_valid": valid_caption,
                "image_valid": valid_image,
            }
        )
    return normalized


def _is_valid_jpeg(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return stream.read(3) == b"\xff\xd8\xff"
    except OSError:
        return False


def _is_nonempty_text(path: Path) -> bool:
    try:
        return bool(path.is_file() and path.read_text(encoding="utf-8").strip())
    except (OSError, UnicodeError):
        return False


def _is_within(path: Path, parent: Path | None) -> bool:
    if parent is None:
        return False
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _safe_error(exc: Exception) -> dict[str, str]:
    message = str(exc)
    message = re.sub(r"(?i)(sk-[a-z0-9_-]{12,})", "[REDACTED]", message)
    message = re.sub(r"(?i)(bearer\s+)[a-z0-9._~+/-]+=*", r"\1[REDACTED]", message)
    message = re.sub(r"(?i)(api[_-]?key\s*[:=]\s*)\S+", r"\1[REDACTED]", message)
    return {"error_type": type(exc).__name__, "message": message[:500] or "Unspecified error."}
