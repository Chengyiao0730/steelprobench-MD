"""Fast text-only XML preparation before Agent 1 and lazy figure download after Agent 1."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from threading import RLock
from typing import Any, Iterator, Mapping

from metal_dataset.figure_downloader import process_paper_parallel
from metal_dataset.scope_filter import screen_article


_CONVERTER_CACHE: dict[Path, Any] = {}
_MODULE_LOAD_LOCK = RLock()
_BUNDLED_CONVERTER = Path(__file__).resolve().parents[1] / "tools" / "xml2json.py"


def iter_xml_article_batches(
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
    """Convert XML to JSON and run steel pre-screening without blocking on figure downloads.

    Figures are downloaded lazily only after Agent 1 confirms at least one
    qualifying steel record for the article.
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
        thread_name_prefix="xml-prepare",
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


def download_article_figures(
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
            f"[figures] article={src.name} total={len(normalized)} "
            f"downloaded_or_cached={successful}",
            flush=True,
        )
        return normalized, None
    except Exception as exc:
        err = _safe_error(exc)
        print(
            f"[figures] article={src.name} status=failed error={err['error_type']}",
            flush=True,
        )
        return [], err


def _prepare_xml_text_only(
    xml_path: Path,
    source_root: Path,
    converted_root: Path,
    converter_script: str | Path,
    screening_enabled: bool,
    strict_steel_scope: bool,
) -> dict[str, Any]:
    relative = xml_path.relative_to(source_root).as_posix()
    json_path = converted_root / Path(relative).with_suffix(".json")
    article: dict[str, Any] = {}
    load_error: dict[str, str] | None = None
    try:
        # Old bundled conversions omitted the DOI key. A present null is a
        # genuine missing DOI and must not trigger conversion on every resume.
        bundled = Path(converter_script).resolve() == _BUNDLED_CONVERTER
        refresh = not json_path.is_file() or json_path.stat().st_size == 0
        if not refresh:
            article = _read_converted(json_path)
            refresh = bundled and (
                "doi" not in article or xml_path.stat().st_mtime_ns > json_path.stat().st_mtime_ns
            )
        if refresh:
            article = _convert_xml(xml_path, json_path, converter_script)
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


def _failed_article_input(
    exc: Exception, xml_path: Path, source_root: Path
) -> dict[str, Any]:
    return {
        "source_path": str(xml_path.resolve()),
        "relative_path": xml_path.relative_to(source_root).as_posix(),
        "article": {},
        "load_error": _safe_error(exc),
        "figures": [],
        "figure_error": None,
        "figures_deferred": True,
        "screening": {
            "enabled": True,
            "strict_steel_scope": True,
            "eligible": False,
            "status": "screened_out_invalid_input",
            "reason": "preparation_failed",
        },
    }


def _read_converted(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        article = json.load(stream)
    if not isinstance(article, dict):
        raise TypeError("Converted JSON root must be an object.")
    return article


def _convert_xml(xml_path: Path, output_path: Path, converter_script: str | Path) -> dict[str, Any]:
    converter = _load_module(Path(converter_script), "metal_dataset_xml2json")
    process_xml_file = getattr(converter, "process_xml_file", None)
    if not callable(process_xml_file):
        raise TypeError("xml2json module must expose process_xml_file(xml_path, output_dir).")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Suppress converter stdout in worker threads; emit ASCII-safe progress instead.
    converter.print = lambda *_args, **_kwargs: None
    # A failed refresh must neither delete the last good file nor reuse it as
    # if the conversion had succeeded.
    with tempfile.TemporaryDirectory(dir=output_path.parent) as tmp:
        process_xml_file(str(xml_path), tmp)
        generated = Path(tmp) / output_path.name
        if not generated.is_file():
            raise RuntimeError(f"xml2json did not create the expected file: {output_path.name}")
        article = _read_converted(generated)
        generated.replace(output_path)
    print(f"[xml] converted source={xml_path.name} json={output_path.name}", flush=True)
    return article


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
