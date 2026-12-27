"""Command-line entry point for the folder-backed extraction workflow."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
from typing import Any

from metal_dataset.contracts import AgentCallbacks
from metal_dataset.database import FileDatabase
from metal_dataset.workflow import run_directory


_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_callback_factory(spec: str) -> AgentCallbacks:
    if ":" not in spec:
        raise ValueError("Adapter must use the form 'python_module:factory_function'.")
    module_name, attribute_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute_name)
    callbacks: Any = factory()
    required = {"main_agent", "principle_analyst", "image_analyst", "source_verifier"}
    if not isinstance(callbacks, dict) or not required.issubset(callbacks):
        raise TypeError(f"Adapter factory must return a mapping containing: {', '.join(sorted(required))}")
    if not all(callable(callbacks[name]) for name in required):
        raise TypeError("Every adapter entry must be callable.")
    return callbacks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume-safe extraction of metal materials literature JSON files."
    )
    parser.add_argument("--input", default=os.getenv("METAL_DATASET_INPUT_DIR"), help="Folder of source article JSON files")
    parser.add_argument(
        "--database",
        default=os.getenv(
            "METAL_DATASET_DATABASE_DIR", str(_PROJECT_ROOT / "metal_dataset_db")
        ),
        help="File-backed database folder (inputs, outputs, and states)",
    )
    parser.add_argument(
        "--adapter",
        default=os.getenv("METAL_DATASET_AGENT_ADAPTER"),
        help="User model adapter in module:function form",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=int(os.getenv("METAL_DATASET_MAX_CONCURRENCY", "4")),
        help="Maximum number of articles processed at once",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("METAL_DATASET_BATCH_SIZE", "16")),
        help="Number of article files loaded per batch",
    )
    parser.add_argument(
        "--list-status",
        action="store_true",
        help="List saved article and record statuses without calling models",
    )
    args = parser.parse_args()

    if args.list_status:
        for row in FileDatabase(args.database).list_status():
            print(json.dumps(row, ensure_ascii=False))
        return

    if not args.input or not args.adapter:
        parser.error("--input and --adapter are required to process articles.")
    callbacks = _load_callback_factory(args.adapter)
    results = run_directory(
        callbacks,
        args.input,
        args.database,
        max_concurrency=args.max_concurrency,
        batch_size=args.batch_size,
    )
    print(f"Processed {len(results)} article(s).")
    for item in results:
        counts = item.get("record_status_counts", {})
        print(
            f"{item['article_id']} [{item['status']}] "
            f"records={item.get('record_count', 0)} {counts} "
            f"-> {item.get('output_path', '')} "
            f"manual_review={item.get('manual_review_path', '')}"
        )


if __name__ == "__main__":
    main()
