# Steel Extraction V2 — Multi-Agent Literature Extraction Framework

A standalone, resumable multi-agent pipeline built on **LangGraph** and **OpenAI-compatible / vLLM** endpoints to extract structured steel materials data (composition, processing, mechanical properties, test conditions, research principles, and microstructural/phase figures) from academic XML/JSON papers.

## Architecture Overview

The pipeline coordinates four specialized agents with deterministic quality gates, checkpointing, and a verification-guided semantic repair loop:

1. **Deterministic Ingestion & Steel Pre-Screening** (`tools/xml2json.py`, `v2/xml_ingest.py`, `metal_dataset/scope_filter.py`):
   - Converts Elsevier XML and JATS/NLM/PMC XML articles into structured JSON (`sections_tree`, `tables`, `predata`).
   - Screens out non-steel papers before invoking any LLM.
2. **Agent 1 — Base Data Extractor (`main_agent`)**:
   - Processes the full article once and emits normalized steel records adhering to the closed 51-class steel taxonomy (`metal_dataset/scope_filter.py`).
   - Records missing required mechanical/composition fields are pruned immediately (`early_filter`) before downstream stages or figure downloads run.
3. **Parallel Fan-Out: Agent 2 + Lazy Figure Download -> Agent 3**:
   - **Agent 2 (`principle_analyst`)**: Extracts concise, article-grounded `research_principles` (returning a slim JSON payload merged automatically into `base_record`).
   - **Lazy Figure Downloader + Agent 3 (`image_analyst`)**: Downloads figures only for papers with qualifying steel records (`v2/figure_downloader.py`, `xmldimg.py`) and associates microstructural/phase figures strictly from captions.
4. **Agent 4 — Independent Source Verifier (`source_verifier`) & Semantic Repair Loop**:
   - Independently verifies every claim and figure association against the full source article and classifies issues into `BASE_EXTRACTION_ERROR`, `PRINCIPLE_EXTRACTION_ERROR`, or `FIGURE_ASSOCIATION_ERROR`.
   - **Non-Retryable Direct-to-Manual-Review Policy**: If Agent 4 marks any issue with `"retryable": false`, the workflow immediately bypasses automated repair and routes the record directly to `manual_review/` with reason `non_retryable_verification_issue`.
   - **Error-Guided Repair Requests**: For retryable issues (`"retryable": true`), the workflow routes the record back to the earliest required stage (`base_extraction` -> `principle_analysis` -> `image_analysis`) and attaches structured `repair_feedback` (including `error_descriptions`, `error_summary`, and per-issue metadata) to both `payload["repair_feedback"]` and `payload["instructions"]["repair_errors"]` so the target agent corrects the exact verification defects.

## Project Structure

```text
steel_extraction_v2/
├── run_extraction.py              # Top-level CLI entry point
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── xmldimg.py                     # Multi-source Elsevier & JATS figure downloader
├── tools/
│   └── xml2json.py                # Elsevier & JATS XML-to-JSON converter
├── data/
│   └── sample_papers/
│       └── sample_316l_steel.xml  # Sample JATS XML paper for quick smoke testing
├── v2/
│   ├── __init__.py                # V2 package exports
│   ├── run_extraction.py          # Active V2 CLI argument parser & configuration builder
│   ├── workflow.py                # Active V2 parallel orchestrator, early pruning & repair loop
│   ├── openai_adapter.py          # Active V2 OpenAI/vLLM adapter with dynamic context budgeting
│   ├── xml_ingest.py              # Text-only XML preparation + lazy post-Agent-1 figure download
│   ├── figure_downloader.py       # Concurrent per-paper downloader with adaptive host pacing
│   ├── database.py                # V2FileDatabase extension for deferred figure persistence
│   └── test_v2_pipeline.py        # Offline unit & integration test suite
└── metal_dataset/
    ├── __init__.py                # Core package exports
    ├── __main__.py                # Module entry point for legacy CLI
    ├── contracts.py               # Typed LangGraph state & callback contracts
    ├── workflow.py                # Core LangGraph subgraphs & repair feedback helpers
    ├── openai_adapter.py          # Canonical system prompts & JSON response schemas
    ├── database.py                # Atomic file-backed checkpoints & JSONL exports
    ├── record_schema.py           # Canonical schema_version=3 record normalizer & filters
    ├── scope_filter.py            # 51-class steel taxonomy & vocabulary screening
    ├── io.py                      # JSON article batch loader & source context builder
    ├── xml_ingest.py              # Shared XML conversion & figure row normalization
    ├── alignment.py               # Record alignment helpers
    └── cli.py                     # Legacy V1 CLI wrapper
```

## Core Modules

The active extraction runtime executes through **`run_extraction.py` -> `v2/`**, which builds on shared schemas, LangGraph subgraphs, and persistence primitives from **`metal_dataset/`**:

| Module | Role in Runtime Pipeline |
| :--- | :--- |
| `run_extraction.py` / `v2/run_extraction.py` | Entry point: loads `.env`, parses CLI arguments, builds per-agent endpoint configs, and launches `v2.workflow.run_directory`. |
| `v2/workflow.py` | Main orchestrator: manages concurrent pools (base, figure download, principle, image, verification, and dedicated repair pools), early deterministic pruning, parallel Agent 2 + Agent 3 fan-out/join, non-retryable direct-to-manual-review routing, and error-guided repair loops. |
| `v2/openai_adapter.py` | LLM transport layer: slimmed Agent 2 prompt/schema (`{"research_principles": [...]}` merged into `base_record`), prefix-cache-friendly payload ordering, dynamic token budgeting, context-overflow auto-trimming, and `repair_feedback` preservation. |
| `v2/xml_ingest.py` & `v2/figure_downloader.py` | Fast text-only XML preparation prior to Agent 1, followed by lazy per-paper concurrent figure downloading only for papers with qualifying steel records. |
| `v2/database.py` | Extends `metal_dataset.database.FileDatabase` with deferred figure manifest hashing and resumable figure state persistence. |
| `metal_dataset/contracts.py` & `metal_dataset/workflow.py` | Shared LangGraph state definitions (`ArticlePlanState`, `RecordState`), compiled single-stage graphs, verification issue normalization, non-retryable checks, and `repair_feedback` payload builders. |
| `metal_dataset/openai_adapter.py` | Canonical system prompts and JSON schemas for Agents 1–4 (including `retryable` semantics and repair-mode instructions). |
| `metal_dataset/record_schema.py` & `metal_dataset/scope_filter.py` | Enforces canonical `schema_version = 3` field ordering, deterministic completeness filtering, deduplication, and the closed 51-class steel taxonomy. |
| `tools/xml2json.py` & `xmldimg.py` | Standalone Elsevier and JATS/NLM/PMC XML parsers for text/table conversion and figure/caption extraction. |

## Quick Start

### 1. Install Dependencies

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

### 2. Configure Model Endpoints

Copy `.env.example` to `.env` and set your OpenAI-compatible or vLLM server details:

```bash
cp .env.example .env
```

All four agents can share a single endpoint (`OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY`) or be routed independently via per-role environment variables (`METAL_AGENT_MAIN_AGENT_*`, `METAL_AGENT_PRINCIPLE_ANALYST_*`, `METAL_AGENT_IMAGE_ANALYST_*`, `METAL_AGENT_SOURCE_VERIFIER_*`).

If you download figures from Elsevier Full-Text XML, also set `ELSEVIER_API_KEY` (and optionally `ELSEVIER_INSTITUTION_TOKEN`) in `.env`. Open-access JATS/PMC/PLOS XML articles do not require an Elsevier key.

### 3. Run the Pipeline

Run on the bundled sample paper:

```bash
python run_extraction.py \
  --input-dir data/sample_papers \
  --database-dir output/sample_db \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen3-32B
```

Common CLI options:

- `--json-input`: Process pre-converted JSON articles instead of XML.
- `--disable-figure-downloads`: Extract captions only without downloading images.
- `--max-context-tokens 40960`: Set model context window for dynamic token budgeting.
- `--batch-size 16 --base-workers 4 --principle-workers 4 --image-workers 4 --verify-workers 4`: Tune pipeline concurrency.
- `--max-repair-rounds 2` / `--disable-repair`: Configure verification-guided repair rounds.
- `--failed-article-policy retry`: Retry previously failed articles when resuming an existing `--database-dir`.

### 4. Inspect Outputs

Inside `--database-dir`:

- `outputs/*.jsonl` — Verified (`qualified`) steel records (`schema_version = 3`).
- `manual_review/*.jsonl` — Records routed to manual review (non-retryable verification issues, exhausted retries, or stage errors).
- `unqualified/*.jsonl` — Intermediate audit trail for retryable unqualified records.
- `states/*.state.json` — Per-article resumable checkpoints.
- `converted_json/` & `figures/` — Cached converted article JSONs and downloaded figures/captions.

## Running Tests

The unit and integration test suite runs completely offline using mocked agent callbacks:

```bash
python -m unittest -v v2/test_v2_pipeline.py
```
