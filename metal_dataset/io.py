"""JSON input/output helpers. These functions do not call any model or API."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from metal_dataset.contracts import ArticleInput
from metal_dataset.scope_filter import screen_article


def load_article_directory(
    input_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    recursive: bool = True,
) -> list[ArticleInput]:
    """Load all JSON objects for callers that explicitly need a list in memory."""
    return [
        article
        for batch in iter_article_batches(
            input_dir,
            output_dir=output_dir,
            recursive=recursive,
            batch_size=256,
        )
        for article in batch
    ]


def iter_article_batches(
    input_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    recursive: bool = True,
    batch_size: int = 16,
    screening_enabled: bool = True,
    strict_steel_scope: bool = True,
) -> Iterator[list[ArticleInput]]:
    """Read a directory in bounded article batches to limit memory use."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    source_root = Path(input_dir).expanduser().resolve()
    if not source_root.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {source_root}")

    excluded_root = Path(output_dir).expanduser().resolve() if output_dir else None
    candidates = source_root.rglob("*") if recursive else source_root.glob("*")
    paths = sorted(
        path for path in candidates
        if path.is_file()
        and path.suffix.lower() == ".json"
        and not _is_within(path.resolve(), excluded_root)
    )
    if not paths:
        raise FileNotFoundError(f"No JSON files found under {source_root}")

    for offset in range(0, len(paths), batch_size):
        batch: list[ArticleInput] = []
        for path in paths[offset : offset + batch_size]:
            batch.append(
                _read_article(
                    path,
                    source_root,
                    screening_enabled=screening_enabled,
                    strict_steel_scope=strict_steel_scope,
                )
            )
        yield batch


def _read_article(
    path: Path,
    source_root: Path,
    *,
    screening_enabled: bool = True,
    strict_steel_scope: bool = True,
) -> ArticleInput:
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            article = json.load(stream, parse_constant=_reject_nonstandard_constant)
        if not isinstance(article, dict):
            raise TypeError("JSON root must be an object.")
        load_error = None
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        article = {}
        load_error = {
            "error_type": type(exc).__name__,
            "message": str(exc)[:500] or "Could not parse input JSON.",
        }
    screening = (
        screen_article(
            article,
            enabled=screening_enabled,
            strict_steel_scope=strict_steel_scope,
        )
        if load_error is None
        else {
            "enabled": bool(screening_enabled),
            "strict_steel_scope": bool(strict_steel_scope),
            "eligible": False,
            "status": "screened_out_invalid_input",
            "reason": "input_parse_failed",
            "metal_hits": [],
            "steel_hits": [],
            "excluded_hits": [],
        }
    )
    return {
        "source_path": str(path),
        "relative_path": path.relative_to(source_root).as_posix(),
        "article": article,
        "load_error": load_error,
        "figures": [],
        "figure_error": None,
        "screening": screening,
    }


def _reject_nonstandard_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant: {value}")


def build_article_id(article: dict[str, Any], source_path: str) -> tuple[str, str]:
    """Return (article_id, id_source); use the filename when DOI is absent."""
    for key in ("doi", "DOI"):
        value = article.get(key)
        if isinstance(value, str) and value.strip():
            doi = value.strip()
            for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
                if doi.lower().startswith(prefix):
                    doi = doi[len(prefix):].strip()
                    break
            return doi, "doi"
    return Path(source_path).stem, "filename"


def build_source_context(article: dict[str, Any]) -> dict[str, Any]:
    """Keep the whole article intact while avoiding a known duplicate text copy.

    In the supplied JSON format, ``predata`` is a flattened copy of the parsed
    section text. When ``sections_tree`` exists, the tree and tables are the
    canonical full-article context and ``predata`` is omitted from model input.
    Other article fields are preserved.
    """
    context = dict(article)
    if isinstance(article.get("sections_tree"), list):
        context.pop("predata", None)
    return context


def build_output_path(
    output_dir: str | Path,
    relative_path: str,
    *,
    source_path: str | None = None,
) -> Path:
    """Map an input-relative JSON path into the output tree without overwriting input."""
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe article-relative path: {relative_path}")
    if relative.suffix.lower() != ".json":
        relative = relative.with_suffix(".json")

    destination = Path(output_dir).expanduser().resolve() / relative
    if source_path and destination == Path(source_path).expanduser().resolve():
        destination = destination.with_name(f"{destination.stem}.enriched{destination.suffix}")
    return destination


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write UTF-8 JSON atomically so an interrupted write leaves no partial file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = stream.name
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, destination)
    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
        raise
    return destination


def _is_within(path: Path, parent: Path | None) -> bool:
    if parent is None:
        return False
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False
