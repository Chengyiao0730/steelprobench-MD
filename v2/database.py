"""FileDatabase extension for v2 deferred figure downloads and safe resuming."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from metal_dataset.database import (
    FileDatabase,
    _atomic_write_json,
    _safe_relative_path,
    utc_now,
)


def _figure_manifest_hash(figures: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 digest of figure metadata for resume validation."""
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


class V2FileDatabase(FileDatabase):
    """Extends FileDatabase so deferred post-Agent-1 figure downloads stay resumable."""

    def register_article(self, article_input: dict[str, Any]) -> dict[str, Any]:
        """Register an article job while preserving lazily downloaded figures across resumes."""
        deferred = bool(article_input.get("figures_deferred", False))
        patched = dict(article_input)
        if deferred:
            relative = _safe_relative_path(article_input["relative_path"])
            state_path = self.states_dir / relative.with_suffix(".state.json")
            with self._lock:
                old_state = self._read_state(state_path)
            if old_state is not None and old_state.get("figures_downloaded"):
                patched["figures"] = deepcopy(old_state.get("figures", []))
                patched["figure_error"] = deepcopy(old_state.get("figure_error"))

        job = super().register_article(patched)  # type: ignore[arg-type]
        state = self.load_state(job["state_path"])
        job["figures_downloaded"] = bool(state.get("figures_downloaded", not deferred))
        return job

    def save_article_figures(
        self,
        state_path: str | Path,
        figures: list[dict[str, Any]],
        figure_error: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Persist lazily downloaded figures after Agent 1 succeeds."""
        with self._lock:
            state = self.load_state(state_path)
            state["figures"] = deepcopy(figures)
            state["figure_error"] = deepcopy(figure_error)
            state["figure_manifest_sha256"] = _figure_manifest_hash(figures)
            state["figures_downloaded"] = True
            state["updated_at"] = utc_now()
            _atomic_write_json(state_path, state)
            return state
