#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2 high-throughput multi-agent extraction CLI entrypoint.

Supports both:
  - Single OpenAI-compatible endpoint (e.g., OpenAI API, local vLLM, SGLang, Ollama)
  - Multi-endpoint routing (up to 4 independent GPU servers for Agents 1-4)

Configuration priority (highest to lowest):
  1. Command-line flags (e.g., --input-dir, --output-dir, --base-url, --model)
  2. Environment variables (loaded automatically from `.env` if present)
  3. Built-in portable defaults relative to the project root
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v2.openai_adapter import build_agent_callbacks
from v2.workflow import run_directory


# ---------------------------------------------------------------------------
# Lightweight stdlib `.env` loader (avoids mandatory external dotenv install)
# ---------------------------------------------------------------------------
def _load_dotenv(env_path: Path) -> None:
    """Load KEY=VALUE pairs from a local `.env` file without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw and raw.strip() else default


# ---------------------------------------------------------------------------
# Per-agent OpenAI-compatible API configuration builder
# ---------------------------------------------------------------------------
def build_agent_api_config(
    *,
    default_base_url: str,
    default_model: str,
    default_api_key: str,
    max_context_tokens: int,
    disable_thinking: bool,
    vllm_top_k: int | None,
) -> dict[str, dict[str, Any]]:
    """Construct per-role API routing for Agents 1-4 with optional per-agent env overrides.

    Each role falls back cleanly to the global ``OPENAI_BASE_URL`` / ``OPENAI_MODEL``
    / ``OPENAI_API_KEY`` settings, while still allowing power users to point
    Agents 1-4 at separate vLLM servers via ``AGENT1_BASE_URL``..``AGENT4_BASE_URL``
    (or legacy ``METAL_AGENT_<ROLE>_BASE_URL`` variables).
    """
    role_specs = (
        ("main_agent", "AGENT1", "Agent 1 - material/composition/process/properties/test conditions", 12288, 360),
        ("principle_analyst", "AGENT2", "Agent 2 - research principles", 4096, 300),
        ("image_analyst", "AGENT3", "Agent 3 - caption-based structural/phase figure linking", 1024, 120),
        ("source_verifier", "AGENT4", "Agent 4 - source verifier (attributes + caption-based figure review)", 2048, 240),
    )
    config: dict[str, dict[str, Any]] = {}
    for role, short_prefix, label, default_max_tok, default_timeout in role_specs:
        legacy_prefix = f"METAL_AGENT_{role.upper()}"
        base_url = (
            os.getenv(f"{short_prefix}_BASE_URL")
            or os.getenv(f"{legacy_prefix}_BASE_URL")
            or default_base_url
        ).rstrip("/")
        model = (
            os.getenv(f"{short_prefix}_MODEL")
            or os.getenv(f"{legacy_prefix}_MODEL")
            or default_model
        )
        api_key = (
            os.getenv(f"{short_prefix}_API_KEY")
            or os.getenv(f"{legacy_prefix}_API_KEY")
            or default_api_key
        )
        max_tok = _env_int(
            f"{short_prefix}_MAX_TOKENS",
            _env_int(f"{legacy_prefix}_MAX_TOKENS", default_max_tok),
        )
        timeout_sec = _env_int(f"{short_prefix}_TIMEOUT_SECONDS", default_timeout)

        request_params: dict[str, Any] = {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tok,
            "stream": False,
        }
        # Optional vLLM/Qwen3-specific extras (disabled automatically if not requested)
        extra_body: dict[str, Any] = {}
        if vllm_top_k is not None and vllm_top_k > 0:
            extra_body["top_k"] = vllm_top_k
        if disable_thinking:
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        if extra_body:
            request_params["extra_body"] = extra_body

        config[role] = {
            "label": label,
            "base_url": base_url,
            "model": model,
            "api_key": api_key,
            "max_context_tokens": _env_int(f"{short_prefix}_MAX_CONTEXT_TOKENS", max_context_tokens),
            "timeout_seconds": timeout_sec,
            "request_params": request_params,
        }
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the V2 4-agent steel/metallic materials extraction framework.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Input / output paths
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(os.getenv("INPUT_DIR", str(PROJECT_ROOT / "data" / "sample_papers"))),
        help="Directory containing input scientific .xml (or .json with --json-input) papers.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.getenv("DATABASE_DIR", str(PROJECT_ROOT / "output" / "db"))),
        help="Output database directory for JSONL records, checkpoints, and downloaded figures.",
    )
    parser.add_argument(
        "--xml-converter",
        type=Path,
        default=Path(os.getenv("XML2JSON_SCRIPT", str(PROJECT_ROOT / "tools" / "xml2json.py"))),
        help="Path to the bundled XML-to-JSON converter script.",
    )
    parser.add_argument(
        "--json-input",
        action="store_true",
        help="Read pre-converted .json articles directly instead of converting .xml inputs.",
    )

    # OpenAI-compatible API settings
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="Default OpenAI-compatible API base URL (can be overridden per agent in .env).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "Qwen3-32B"),
        help="Default model name served by the endpoint (can be overridden per agent in .env).",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", "EMPTY"),
        help="Default API key (use 'EMPTY' for local vLLM servers).",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=_env_int("MODEL_MAX_CONTEXT_TOKENS", 40960),
        help="Server context length used by dynamic prompt budgeting.",
    )
    parser.add_argument(
        "--safety-margin-tokens",
        type=int,
        default=_env_int("CONTEXT_SAFETY_MARGIN_TOKENS", 512),
        help="Safety headroom reserved below max-context-tokens.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=_env_int("MODEL_TIMEOUT_SECONDS", 300),
        help="Default HTTP timeout per LLM call in seconds.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=_env_int("MODEL_MAX_RETRIES", 1),
        help="SDK retry count for transient transport errors.",
    )
    parser.add_argument(
        "--disable-thinking",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("DISABLE_THINKING", False),
        help="Pass vLLM extra_body.chat_template_kwargs.enable_thinking=False (useful for Qwen3 on vLLM).",
    )
    parser.add_argument(
        "--vllm-top-k",
        type=int,
        default=_env_int("VLLM_TOP_K", 0),
        help="Optional vLLM extra_body.top_k (0 omits extra_body.top_k for standard OpenAI API compatibility).",
    )

    # Concurrency & pipeline policy
    parser.add_argument("--batch-size", type=int, default=_env_int("BATCH_SIZE", 24), help="Max in-flight articles.")
    parser.add_argument("--base-workers", type=int, default=_env_int("BASE_CONCURRENCY", 3), help="Agent 1 workers.")
    parser.add_argument("--principle-workers", type=int, default=_env_int("PRINCIPLE_CONCURRENCY", 4), help="Agent 2 workers.")
    parser.add_argument("--image-workers", type=int, default=_env_int("IMAGE_CONCURRENCY", 4), help="Agent 3 workers.")
    parser.add_argument("--verify-workers", type=int, default=_env_int("VERIFICATION_CONCURRENCY", 4), help="Agent 4 workers.")
    parser.add_argument("--xml-prep-workers", type=int, default=_env_int("XML_PREPARATION_CONCURRENCY", 8), help="XML->JSON workers.")
    parser.add_argument("--figure-workers", type=int, default=_env_int("FIGURE_DOWNLOAD_CONCURRENCY", 6), help="Article-level figure download workers.")
    parser.add_argument(
        "--failed-policy",
        choices=("skip", "retry"),
        default=os.getenv("FAILED_ARTICLE_POLICY", "skip"),
        help="Whether to skip or retry articles previously checkpointed as failed.",
    )
    parser.add_argument(
        "--no-screening",
        action="store_true",
        help="Disable deterministic steel/metal article screening before Agent 1.",
    )
    parser.add_argument(
        "--relaxed-metal-scope",
        action="store_true",
        help="Allow general metallic materials instead of enforcing strict steel-domain scope.",
    )
    parser.add_argument(
        "--no-repair",
        action="store_true",
        help="Disable the Agent 4 semantic verification repair loop.",
    )
    parser.add_argument(
        "--max-repair-rounds",
        type=int,
        default=_env_int("MAX_REPAIR_ROUNDS", 2),
        help="Maximum repair rounds per record when Agent 4 reports issues.",
    )
    parser.add_argument(
        "--no-download-images",
        action="store_true",
        help="Extract figure captions from XML without downloading remote JPEG images.",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    return parser.parse_args()


def main() -> None:
    # Load `.env` from project root before parsing defaults
    _load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()

    if not args.input_dir.exists() or not args.input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {args.input_dir}")

    converter_script: Path | None = None
    if not args.json_input:
        if not args.xml_converter.is_file():
            raise FileNotFoundError(f"XML converter script not found: {args.xml_converter}")
        converter_script = args.xml_converter

    agent_api = build_agent_api_config(
        default_base_url=args.base_url,
        default_model=args.model,
        default_api_key=args.api_key,
        max_context_tokens=args.max_context_tokens,
        disable_thinking=args.disable_thinking,
        vllm_top_k=args.vllm_top_k if args.vllm_top_k > 0 else None,
    )

    figure_settings: dict[str, Any] = {
        "api_key": os.getenv("ELSEVIER_API_KEY") or None,
        "institution_token": os.getenv("ELSEVIER_INSTITUTION_TOKEN") or None,
        "download_images": not args.no_download_images,
        "image_quality": "high",
        "fallback_to_standard": True,
        "include_graphical_abstract": False,
        "save_caption_txt": True,
        "save_original_caption_xml": True,
        "save_json": True,
        "save_csv": True,
        "request_timeout_seconds": 45,
        "max_retries": 3,
        "per_paper_workers": 4,
        "wait_open_cdn_seconds": 0.05,
        "wait_publisher_seconds": 0.30,
    }

    print(f"[v2] Input directory      : {args.input_dir.resolve()}")
    print(f"[v2] Output database dir  : {args.output_dir.resolve()}")
    print(f"[v2] XML-to-JSON converter: {converter_script or 'disabled (--json-input)'}")
    print(
        f"[v2] Batch size={args.batch_size}; workers: base={args.base_workers}, "
        f"principle={args.principle_workers}, image={args.image_workers}, "
        f"verify={args.verify_workers}, xml_prep={args.xml_prep_workers}, "
        f"fig_dl={args.figure_workers}; max_ctx={args.max_context_tokens}, "
        f"safety_margin={args.safety_margin_tokens}"
    )
    for config in agent_api.values():
        params = config.get("request_params", {})
        print(
            f"[v2] {config['label']} -> {config['model']} @ {config['base_url']} "
            f"max_tokens={params.get('max_tokens')} timeout={config.get('timeout_seconds')}s"
        )

    summaries = run_directory(
        callbacks=build_agent_callbacks(
            agent_config=agent_api,
            timeout_seconds=args.timeout_seconds,
            max_retries=args.max_retries,
            max_context_tokens=args.max_context_tokens,
            safety_margin_tokens=args.safety_margin_tokens,
        ),
        input_dir=args.input_dir,
        database_dir=args.output_dir,
        batch_size=args.batch_size,
        base_concurrency=args.base_workers,
        principle_concurrency=args.principle_workers,
        image_concurrency=args.image_workers,
        verification_concurrency=args.verify_workers,
        xml_converter_script=converter_script,
        figure_settings=figure_settings,
        xml_preparation_concurrency=args.xml_prep_workers,
        figure_download_concurrency=args.figure_workers,
        xml_startup_batch_size=1,
        failed_article_policy=args.failed_policy,
        screening_enabled=not args.no_screening,
        strict_steel_scope=not args.relaxed_metal_scope,
        repair_enabled=not args.no_repair,
        max_repair_rounds=args.max_repair_rounds,
        repair_base_concurrency=1,
        repair_principle_concurrency=2,
        repair_image_concurrency=2,
        show_progress=not args.no_progress,
    )

    for summary in summaries:
        print(
            f"{summary['article_id']} [{summary['status']}] "
            f"records={summary.get('record_count', 0)} "
            f"{summary.get('record_status_counts', {})} "
            f"-> {summary.get('output_path', '')}"
        )


if __name__ == "__main__":
    main()
