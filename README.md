# Multi-Agent Steel Literature Extraction Framework (V2)

A standalone, high-throughput, resumable **4-agent LLM extraction framework** for building structured steel and metallic materials datasets from full-text scientific XML or JSON papers (Elsevier ScienceDirect XML, JATS/NLM/PubMed Central XML, MDPI, Springer, Frontiers, J-STAGE, etc.).

Every extracted record conforms to a fixed canonical JSONL schema (`schema_version = 3`), enforces a closed **51-class steel taxonomy** (`Major/Sub`, zero catch-all categories), links validated microstructure/phase figures via captions, and undergoes independent LLM source verification with an automatic semantic repair loop.

---

## Architecture Overview

```text
Input XML / JSON Papers
        │
        ▼
[0] Fast Text-Only XML -> JSON + Deterministic Steel Screening (No LLM cost)
        │   (screened-out non-steel papers stop immediately)
        ▼
[1] Agent 1 — Base Extractor (`main_agent`)
        │   Extracts material identity, composition, processing,
        │   mechanical properties, test conditions, and 51-class taxonomy.
        │   Deterministic gate prunes incomplete / non-steel rows immediately.
        ├──────────────────────────────┐
        ▼                              ▼
[2] Agent 2 — Principle Analyst    [2b] Lazy Parallel Figure Downloader (`xmldimg`)
    (`principle_analyst`)              │  (runs only for articles with >= 1 valid record)
    Extracts concise mechanism-        ▼
    property principles and       [3] Agent 3 — Image Analyst (`image_analyst`)
    merges them into base_record       Links structural/microstructural & phase figures
        │                              based solely on validated figure captions
        └──────────────┬───────────────┘
                       ▼  (order-independent barrier join)
[4] Agent 4 — Source Verifier (`source_verifier`)
        │   Audits extracted attributes, principles, and linked figures
        │   against the complete source article.
        ├── qualified   ──► Atomic upsert into `records.jsonl` & `articles.jsonl`
        └── unqualified ──► Semantic repair loop (routes back to Agent 1/2/3,
                            up to `max_repair_rounds`, else `manual_review`)
```

### Key V2 Engineering Optimizations
- **Dynamic Context Budgeting (`v2/openai_adapter.py`)**: Strips boilerplate trailing sections (acknowledgements, funding, references), estimates input tokens conservatively, dynamically clamps `max_tokens`, and automatically trims tail body prose (preserving Abstract and Tables) with one self-healing retry if the server still reports an exact context overflow.
- **Prefix-Cache-Friendly Payloads**: Orders payload keys (`article_id -> source_file -> article -> record-specific fields`) so vLLM automatic prefix caching (`--enable-prefix-caching`) reuses KV cache across records from the same paper.
- **Slimmed Agent 2 Output**: Agent 2 outputs only `{"research_principles": [...]}` and merges into `base_record` deterministically in Python, cutting redundant output tokens by ~46% and preventing accidental field corruption.
- **Lazy Parallel Figure Downloading**: Figures are downloaded concurrently per article *only after* Agent 1 confirms at least one qualifying steel record, with adaptive per-host rate pacing.
- **Crash-Safe Checkpointing & Resuming (`v2/database.py`)**: Every article and stage writes atomic `.state.json` checkpoints, so interrupted runs resume cleanly without redoing completed work.

---

## Project Structure

```text
steel_extraction_v2/
├── README.md                  # Documentation (this file)
├── requirements.txt           # Python dependencies
├── .env.example               # Configuration template (copy to `.env`)
├── run_extraction.py          # Top-level CLI launcher
├── xmldimg.py                 # Multi-source XML figure & caption extractor (Elsevier + JATS/PMC)
├── tools/
│   └── xml2json.py            # Bundled Elsevier & JATS/NLM XML -> structured JSON converter
├── v2/
│   ├── __init__.py
│   ├── run_extraction.py      # Full CLI + `.env`-aware pipeline entrypoint
│   ├── workflow.py            # Parallel 4-agent orchestration, barrier join, and repair loop
│   ├── openai_adapter.py      # OpenAI/vLLM client adapter, dynamic budgeting, payload slimming
│   ├── database.py            # FileDatabase extension for resumable deferred figure downloads
│   ├── xml_ingest.py          # Fast text-only XML preparation + lazy figure download hook
│   ├── figure_downloader.py   # Per-paper concurrent figure downloader with host pacing
│   └── test_v2_pipeline.py    # Offline unit & end-to-end integration test suite
├── metal_dataset/             # Core canonical schema, 51-class steel taxonomy, screening, and graphs
│   ├── alignment.py           # Canonical record/figure alignment helpers
│   ├── cli.py                 # Legacy v1 CLI wrapper
│   ├── contracts.py           # Typed callback contracts
│   ├── database.py            # Atomic JSONL & checkpoint FileDatabase
│   ├── io.py                  # Source context builder & JSON batch iterator
│   ├── openai_adapter.py      # Canonical system prompts & JSON schemas
│   ├── record_schema.py       # Schema v3 normalizer & quality-requirement checks
│   ├── scope_filter.py        # Deterministic article screener & closed 51-class steel taxonomy
│   ├── workflow.py            # LangGraph per-stage graph builders
│   └── xml_ingest.py          # XML conversion subprocess & normalization helpers
└── data/
    └── sample_papers/
        └── sample_316l_steel.xml  # Ready-to-run sample JATS XML article
```

---

## Prerequisites & Installation

- **Python**: 3.10+ recommended
- **LLM Backend**: Any OpenAI-compatible API server (e.g., [vLLM](https://docs.vllm.ai/), SGLang, OpenAI API, or DeepSeek API)

```bash
# 1. Create and activate a virtual environment (venv or conda)
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Install required dependencies
pip install -r requirements.txt
```

### Verify Installation (Offline — No LLM Required)

Run the built-in unit and end-to-end integration test suite to verify XML conversion, dynamic context budgeting, screening, checkpointing, and repair routing:

```bash
python -m unittest v2/test_v2_pipeline.py
```

All tests should pass (`OK`).

---

## Configuration

Copy `.env.example` to `.env` and set your LLM endpoint credentials:

```bash
cp .env.example .env
```

### Option A: Single OpenAI-Compatible Endpoint (Simplest)

Edit `.env`:

```dotenv
OPENAI_BASE_URL=http://127.0.0.1:8000/v1
OPENAI_MODEL=Qwen3-32B
OPENAI_API_KEY=EMPTY
MODEL_MAX_CONTEXT_TOKENS=40960
DISABLE_THINKING=true
VLLM_TOP_K=20
```

> **Note:** For hosted OpenAI API (`https://api.openai.com/v1`), set `OPENAI_API_KEY=sk-...`, `OPENAI_MODEL=gpt-4o`, `DISABLE_THINKING=false`, and `VLLM_TOP_K=0`.

### Option B: Multi-GPU vLLM Deployment (Maximum Throughput)

You can serve separate vLLM instances (recommended with `--enable-prefix-caching`) and route Agents 1–4 independently in `.env`:

```dotenv
AGENT1_BASE_URL=http://127.0.0.1:8000/v1
AGENT1_MODEL=qwen3-32b-a

AGENT2_BASE_URL=http://127.0.0.1:8001/v1
AGENT2_MODEL=qwen3-32b-b

AGENT3_BASE_URL=http://127.0.0.1:8002/v1
AGENT3_MODEL=qwen3-32b-c

AGENT4_BASE_URL=http://127.0.0.1:8003/v1
AGENT4_MODEL=qwen3-32b-d
```

Recommended vLLM server flags for 40,960-token context with prefix caching:

```bash
vllm serve /path/to/Qwen3-32B \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 2 \
  --served-model-name Qwen3-32B \
  --gpu-memory-utilization 0.90 \
  --max-model-len 40960 \
  --enable-prefix-caching
```

---

## Quick Start & Usage

### 1. Smoke Test on the Included Sample Paper

```bash
python run_extraction.py \
  --input-dir data/sample_papers \
  --output-dir output/sample_db \
  --no-download-images
```

### 2. Run on Your Own Corpus of XML Papers

Place your `.xml` articles into a folder (for example `data/my_papers/`) and run:

```bash
python run_extraction.py \
  --input-dir data/my_papers \
  --output-dir output/my_db \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen3-32B \
  --api-key EMPTY \
  --disable-thinking \
  --vllm-top-k 20
```

### 3. Run on Pre-Converted JSON Papers

If your articles are already converted to JSON (`sections_tree`, `tables`, `predata`), pass `--json-input`:

```bash
python run_extraction.py \
  --input-dir data/my_json_papers \
  --output-dir output/my_db \
  --json-input
```

### 4. Resume an Interrupted Batch or Retry Failed Articles

Simply re-run the exact same command pointing to the same `--output-dir`. Completed and screened-out articles are skipped automatically from checkpoints. To re-process articles previously marked `failed`:

```bash
python run_extraction.py \
  --input-dir data/my_papers \
  --output-dir output/my_db \
  --failed-policy retry
```

### Full CLI Reference

Run `python run_extraction.py --help` to view all options (concurrency limits, context window, repair rounds, strict vs. relaxed scope, figure download controls, etc.).

---

## Output Directory Layout & Schema

Running the pipeline creates the following structure inside `--output-dir`:

```text
output/my_db/
├── records.jsonl              # Final qualified & normalized material records (schema_version=3)
├── articles.jsonl             # Per-article summary ledger (status, record counts, timestamps)
├── articles/                  # Per-article final JSON outputs
├── states/                    # Atomic per-article resumable checkpoints (*.state.json)
├── converted_json/            # Cached XML -> JSON conversions (reused on resume)
└── figures/                   # Lazily downloaded JPEG figures, captions (.txt/.xml), captions.json
```

Each line in `records.jsonl` is a JSON object with fixed field ordering (`RECORD_SCHEMA_VERSION = 3`):
- **Material & Taxonomy**: `doi`, `material_name`, `classification` (one of 51 closed `Major/Sub` steel classes)
- **Primary Mechanical Properties**: `tensile_strength` / `tensile_unit`, `yield_strength` / `yield_unit`, `elongation` / `elongation_unit`
- **Extended Mechanical Properties**: `mechanical_properties` (array of `{name, value, unit, test_type, condition, source_text}`)
- **Chemistry**: `elemental_composition` (`{as_reported, representation, basis, unit, components}`) — preserves exact reported notation and basis without unverified conversions
- **Processing & Testing**: `process_description`, `process_structured_summary`, `test_conditions`
- **Principles & Figures**: `research_principles` (`[{claim, claim_type, relation, evidence}]`), `structural_phase_images` (`[{figure_id, figure, caption, image_path}]`), `source_evidence`
- **Verification Metadata**: `schema_version`, `article_id`, `record_id`, `status`, `source_verification`, `repair_rounds`

---

## Troubleshooting

- **Windows console / redirected log encoding**: When redirecting stdout to a log file on Windows PowerShell, set `$env:PYTHONIOENCODING="utf-8"` and run Python with `-u` (`python -u run_extraction.py ... > run.log 2>&1`).
- **Context length errors (`HTTP 400`)**: Ensure `--max-context-tokens` matches your server's actual `--max-model-len`. The v2 adapter automatically clamps `max_tokens` and trims long articles if needed.
- **Non-vLLM / OpenAI API rejects `extra_body`**: Make sure `--no-disable-thinking` (or `DISABLE_THINKING=false`) and `--vllm-top-k 0` are set so vLLM-only parameters are omitted.
- **Elsevier figure downloads fail with HTTP 401/403**: Set `ELSEVIER_API_KEY` (and optional `ELSEVIER_INSTITUTION_TOKEN`) in `.env`, or run with `--no-download-images` to extract text captions only.
