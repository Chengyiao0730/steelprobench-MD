"""Single CLI entry point for the SteelProBench-MD multi-agent extraction pipeline.

Configuration precedence (highest to lowest):
  1. Command-line flags (``--input-dir``, ``--database-dir``, ``--base-url``, etc.)
  2. Environment variables (loaded automatically from a local ``.env`` file if present)
  3. Safe local defaults pointing to ``http://127.0.0.1:8000/v1``
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metal_dataset.openai_adapter import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_SAFETY_MARGIN_TOKENS,
    RECOMMENDED_MAX_TOKENS,
    build_agent_callbacks,
)
from metal_dataset.workflow import SUCCESSFUL_ARTICLE_STATUSES, run_directory


ROLE_LABELS = {
    "main_agent": "Agent 1 - base material / composition / process / properties / test conditions",
    "principle_analyst": "Agent 2 - research principles",
    "image_analyst": "Agent 3 - caption-based structural/phase figure linking",
    "source_verifier": "Agent 4 - independent source verifier",
}


def load_dotenv_if_present(dotenv_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from ``.env`` without overriding existing env vars."""
    target = dotenv_path or (PROJECT_ROOT / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().casefold() not in {"0", "false", "no", "off", ""}


def _build_role_config(
    role: str,
    *,
    default_base_url: str,
    default_model: str,
    default_api_key: str,
    default_max_context: int,
    default_timeout: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    prefix = f"METAL_AGENT_{role.upper()}"
    base_url = (os.getenv(f"{prefix}_BASE_URL") or default_base_url).rstrip("/")
    model = os.getenv(f"{prefix}_MODEL") or default_model
    api_key = os.getenv(f"{prefix}_API_KEY") or default_api_key
    max_tokens = int(os.getenv(f"{prefix}_MAX_TOKENS", str(RECOMMENDED_MAX_TOKENS[role])))
    max_context = int(os.getenv(f"{prefix}_MAX_CONTEXT_TOKENS", str(default_max_context)))
    timeout_seconds = int(os.getenv(f"{prefix}_TIMEOUT_SECONDS", str(default_timeout)))
    temperature = float(os.getenv(f"{prefix}_TEMPERATURE", "0"))
    role_thinking = _env_bool(f"{prefix}_ENABLE_THINKING", enable_thinking)

    request_params: dict[str, Any] = {
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if _env_bool("METAL_SEND_CHAT_TEMPLATE_KWARGS", True):
        request_params["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": role_thinking}
        }

    return {
        "base_url": base_url,
        "model": model,
        "api_key": api_key,
        "max_context_tokens": max_context,
        "timeout_seconds": timeout_seconds,
        "max_retries": int(os.getenv(f"{prefix}_MAX_RETRIES", os.getenv("METAL_AGENT_MAX_RETRIES", "1"))),
        "request_params": request_params,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the SteelProBench-MD multi-agent extraction pipeline over XML or JSON articles."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(os.getenv("EXTRACTION_INPUT_DIR", str(PROJECT_ROOT / "data" / "sample_papers"))),
        help="Directory containing input .xml (or .json with --json-input) papers.",
    )
    parser.add_argument(
        "--database-dir",
        type=Path,
        default=Path(os.getenv("EXTRACTION_DATABASE_DIR", str(PROJECT_ROOT / "output" / "db"))),
        help="Output database directory for checkpoints, figures, and JSONL exports.",
    )
    parser.add_argument(
        "--xml-converter",
        type=Path,
        default=Path(os.getenv("XML_CONVERTER_SCRIPT", str(PROJECT_ROOT / "tools" / "xml2json.py"))),
        help="Path to xml2json.py converter script (ignored when --json-input is set).",
    )
    parser.add_argument(
        "--json-input",
        action="store_true",
        help="Treat --input-dir as pre-converted JSON files instead of XML files.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="Default OpenAI-compatible API base URL for all agents.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "Qwen3-32B"),
        help="Default served model name for all agents.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", "EMPTY"),
        help="Default API key for OpenAI-compatible endpoints.",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=int(os.getenv("MAX_CONTEXT_TOKENS", str(DEFAULT_MAX_CONTEXT_TOKENS))),
        help="Maximum model context length used for dynamic token budgeting.",
    )
    parser.add_argument(
        "--safety-margin-tokens",
        type=int,
        default=int(os.getenv("SAFETY_MARGIN_TOKENS", str(DEFAULT_SAFETY_MARGIN_TOKENS))),
        help="Safety margin reserved below max-context-tokens.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=int(os.getenv("METAL_AGENT_TIMEOUT_SECONDS", "300")),
        help="Per-request HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("BATCH_SIZE", "16")),
        help="Maximum number of articles in flight simultaneously.",
    )
    parser.add_argument("--base-workers", type=int, default=int(os.getenv("BASE_WORKERS", "4")))
    parser.add_argument("--principle-workers", type=int, default=int(os.getenv("PRINCIPLE_WORKERS", "4")))
    parser.add_argument("--image-workers", type=int, default=int(os.getenv("IMAGE_WORKERS", "4")))
    parser.add_argument("--verify-workers", type=int, default=int(os.getenv("VERIFY_WORKERS", "4")))
    parser.add_argument("--xml-prep-workers", type=int, default=int(os.getenv("XML_PREP_WORKERS", "8")))
    parser.add_argument("--fig-dl-workers", type=int, default=int(os.getenv("FIG_DL_WORKERS", "6")))
    parser.add_argument(
        "--max-repair-rounds",
        type=int,
        default=int(os.getenv("MAX_REPAIR_ROUNDS", "2")),
        help="Maximum automated verification-guided repair rounds per record.",
    )
    parser.add_argument(
        "--disable-repair",
        action="store_true",
        help="Disable automated verification-guided repair rounds.",
    )
    parser.add_argument(
        "--failed-article-policy",
        choices=("skip", "retry"),
        default=os.getenv("FAILED_ARTICLE_POLICY", "skip"),
        help="Whether previously failed articles are skipped or retried on resume.",
    )
    parser.add_argument(
        "--disable-screening",
        action="store_true",
        help="Disable deterministic vocabulary pre-screening before Agent 1.",
    )
    parser.add_argument(
        "--disable-figure-downloads",
        action="store_true",
        help="Extract figure captions only without downloading image files.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable reasoning/thinking tokens on compatible Qwen3/vLLM servers.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the tqdm progress bar.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args(argv)

    agent_config = {
        role: _build_role_config(
            role,
            default_base_url=args.base_url,
            default_model=args.model,
            default_api_key=args.api_key,
            default_max_context=args.max_context_tokens,
            default_timeout=args.timeout_seconds,
            enable_thinking=args.enable_thinking,
        )
        for role in ROLE_LABELS
    }

    figure_settings: dict[str, Any] = {
        "api_key": os.getenv("ELSEVIER_API_KEY", ""),
        "institution_token": os.getenv("ELSEVIER_INSTITUTION_TOKEN", ""),
        "download_images": not args.disable_figure_downloads,
        "image_quality": os.getenv("FIGURE_IMAGE_QUALITY", "high"),
        "fallback_to_standard": True,
        "include_graphical_abstract": False,
        "per_paper_workers": int(os.getenv("FIGURE_PER_PAPER_WORKERS", "4")),
        "wait_open_cdn_seconds": float(os.getenv("FIGURE_WAIT_OPEN_CDN_SECONDS", "0.05")),
        "wait_publisher_seconds": float(os.getenv("FIGURE_WAIT_PUBLISHER_SECONDS", "0.3")),
        "request_timeout_seconds": int(os.getenv("FIGURE_TIMEOUT_SECONDS", "45")),
        "max_retries": int(os.getenv("FIGURE_MAX_RETRIES", "2")),
    }

    xml_converter: Path | None = None if args.json_input else args.xml_converter.expanduser().resolve()

    print(f"[extract] Input directory: {args.input_dir.expanduser().resolve()}", flush=True)
    if xml_converter is not None:
        print(f"[extract] XML-to-JSON converter: {xml_converter}", flush=True)
    else:
        print("[extract] Input mode: pre-converted JSON", flush=True)
    print(f"[extract] Database directory: {args.database_dir.expanduser().resolve()}", flush=True)
    print(
        f"[extract] Batch size={args.batch_size}; workers: base={args.base_workers}, "
        f"principle={args.principle_workers}, image={args.image_workers}, "
        f"verify={args.verify_workers}, xml_prep={args.xml_prep_workers}, "
        f"fig_dl={args.fig_dl_workers}; max_ctx={args.max_context_tokens}, "
        f"safety_margin={args.safety_margin_tokens}",
        flush=True,
    )
    for role, label in ROLE_LABELS.items():
        cfg = agent_config[role]
        print(
            f"[extract] {label} -> {cfg['model']} @ {cfg['base_url']} "
            f"max_tokens={cfg['request_params']['max_tokens']} "
            f"timeout={cfg['timeout_seconds']}s",
            flush=True,
        )

    callbacks = build_agent_callbacks(
        agent_config=agent_config,
        timeout_seconds=args.timeout_seconds,
        max_context_tokens=args.max_context_tokens,
        safety_margin_tokens=args.safety_margin_tokens,
    )

    summaries = run_directory(
        callbacks=callbacks,
        input_dir=args.input_dir,
        database_dir=args.database_dir,
        base_concurrency=args.base_workers,
        principle_concurrency=args.principle_workers,
        image_concurrency=args.image_workers,
        verification_concurrency=args.verify_workers,
        xml_converter_script=xml_converter,
        figure_settings=figure_settings,
        xml_preparation_concurrency=args.xml_prep_workers,
        figure_download_concurrency=args.fig_dl_workers,
        batch_size=args.batch_size,
        failed_article_policy=args.failed_article_policy,
        screening_enabled=not args.disable_screening,
        strict_steel_scope=True,
        repair_enabled=not args.disable_repair,
        max_repair_rounds=max(1, args.max_repair_rounds),
        show_progress=not args.no_progress,
    )

    status_counts = Counter(item.get("status") or "unknown" for item in summaries)
    print("\n[extract] Run summary:", flush=True)
    print(f"  Total articles processed: {len(summaries)}", flush=True)
    for status, count in sorted(status_counts.items()):
        print(f"  - {status}: {count}", flush=True)
    # Skipping a failed checkpoint leaves that article unresolved.
    if not summaries or status_counts.keys() - SUCCESSFUL_ARTICLE_STATUSES:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
