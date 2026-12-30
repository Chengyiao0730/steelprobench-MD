# SteelProBench-MD — Multi-Agent Steel Literature Extraction Framework

A standalone, resumable multi-agent pipeline built on **LangGraph** and **OpenAI-compatible / vLLM** endpoints to extract structured steel materials data (composition, processing, mechanical properties, test conditions, mechanistic research principles, and caption-grounded microstructural/phase figures) from academic XML or JSON papers.

> **Looking for the released dataset?**  
> See [`codereadme.md`](codereadme.md) for the schema, copyright-compliant figure access policy, and loading guide for `dataset.zip` and `oa_figures_manifest.csv`.

---

## How to Use (Quick Start)

There is **one single entry point**: **`run_extraction.py`** in the repository root.

### Step 1: Install Dependencies

Requires **Python 3.10+**.

```bash
pip install -r requirements.txt
```

### Step 2: Configure Your Model Server

Start any OpenAI-compatible LLM server (such as vLLM serving `Qwen3-32B`, or another OpenAI-compatible API) and copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Edit `.env` to point to your server:

```dotenv
OPENAI_BASE_URL=http://127.0.0.1:8000/v1
OPENAI_MODEL=Qwen3-32B
OPENAI_API_KEY=EMPTY
```

- **Single server**: Leave the per-agent overrides commented out; all four agents will share `OPENAI_BASE_URL` and `OPENAI_MODEL`.
- **Multi-GPU / multi-server deployment**: Uncomment `METAL_AGENT_MAIN_AGENT_*`, `METAL_AGENT_PRINCIPLE_ANALYST_*`, `METAL_AGENT_IMAGE_ANALYST_*`, and `METAL_AGENT_SOURCE_VERIFIER_*` in `.env` to route each agent to its own endpoint and token limit.
- **Elsevier figure downloads (optional)**: Set `ELSEVIER_API_KEY` (and optionally `ELSEVIER_INSTITUTION_TOKEN`) if your input folder contains Elsevier Full-Text XML files. Open-access JATS/NLM/PMC/PLOS XML files do not require an Elsevier key.

### Step 3: Run Extraction via `run_extraction.py`

Run a quick smoke test on the bundled sample paper (`data/sample_papers/sample_316l_steel.xml`):

```bash
python run_extraction.py \
  --input-dir data/sample_papers \
  --database-dir output/sample_db
```

You can also override endpoint settings directly on the command line without editing `.env`:

```bash
python run_extraction.py \
  --input-dir /path/to/your_xml_papers \
  --database-dir /path/to/output_db \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen3-32B \
  --max-context-tokens 40960 \
  --batch-size 16 \
  --base-workers 4 \
  --principle-workers 4 \
  --image-workers 4 \
  --verify-workers 4
```

### Common Usage Scenarios

- **Use pre-converted JSON files instead of XML**:
  ```bash
  python run_extraction.py --input-dir /path/to/json_papers --database-dir output/db --json-input
  ```
- **Skip image downloads (extract captions and text only)**:
  ```bash
  python run_extraction.py --input-dir /path/to/xml_papers --database-dir output/db --disable-figure-downloads
  ```
- **Resume an interrupted run**: Re-run the exact same command pointing to the same `--database-dir`. Completed, screened-out, and manual-review articles are skipped automatically via checkpoints. Add `--failed-article-policy retry` to re-attempt previously failed articles.
- **Tune verification repair rounds**: Use `--max-repair-rounds 2` (default) or `--disable-repair`.
- **See all CLI options**:
  ```bash
  python run_extraction.py --help
  ```

### Step 4: Inspect the Outputs

Inside `--database-dir`, the pipeline creates:

| Path | Contents |
| :--- | :--- |
| `outputs/*.jsonl` | Verified (`qualified`) steel records (`schema_version = 3`). |
| `manual_review/*.jsonl` | Records routed to manual review (non-retryable verification issues, exhausted repair retries, or stage errors). |
| `unqualified/*.jsonl` | Intermediate audit records for retryable verification failures awaiting repair. |
| `states/*.state.json` | Per-article resumable checkpoints. |
| `converted_json/` | Cached JSON articles converted from input XML files. |
| `figures/` | Downloaded JPEGs and extracted figure captions (only for articles with qualifying steel records). |

### Article identity and resumes

The bundled converter extracts the article DOI from JATS/NLM or Elsevier metadata and strips resolver prefixes. The sample should produce `10.9999/sample.steel.316l.001` in both `article_id` and `doi`. When source metadata has no usable DOI, `article_id` falls back to the filename stem and `doi` remains JSON `null`. Output filenames still follow input paths.

To refresh older XML results, rerun the original command with the same input and database directories. The bundled converter refreshes cached JSON that lacks the `doi` key. For unchanged sources, completed checkpoints and exported rows receive the corrected identifiers without repeating model calls. For `--json-input`, supply the DOI in the source JSON under `doi` or `DOI`.

### Batch exit codes

Check the printed run summary and the process exit code.

| Code | Meaning |
|---|---|
| `0` | All articles completed, went to manual review, or were screened out normally. |
| `1` | At least one article failed, was partial, or had an unknown result, or the batch returned no results. A skipped failed checkpoint still counts as a failure. Use `--failed-article-policy retry` to retry it. |
| `2` | Invalid command-line arguments. |

---

## Pipeline Architecture

1. **Ingestion & Steel Pre-Screening (`tools/xml2json.py`, `metal_dataset/xml_ingest.py`, `metal_dataset/scope_filter.py`)**:
   - Converts Elsevier XML and JATS/NLM/PMC XML articles to structured JSON (`sections_tree`, `tables`, `predata`).
   - Screens out non-steel papers deterministically before invoking any LLM.
2. **Agent 1 — Base Data Extractor (`main_agent`)**:
   - Processes the full article once and extracts normalized steel records constrained to the closed 51-class steel taxonomy (`metal_dataset/scope_filter.py`).
   - Records missing required composition or mechanical-property fields are pruned immediately (`early_filter`) before downstream stages or figure downloads run.
3. **Parallel Fan-Out: Agent 2 + Lazy Figure Download -> Agent 3**:
   - **Agent 2 (`principle_analyst`)**: Extracts concise, article-grounded `research_principles` via a slim JSON schema merged back into `base_record` automatically.
   - **Lazy Figure Downloader + Agent 3 (`image_analyst`)**: Downloads figures only for papers with qualifying steel records (`metal_dataset/figure_downloader.py`, `xmldimg.py`) and links microstructural/phase figures strictly from captions.
4. **Agent 4 — Independent Source Verifier (`source_verifier`) & Semantic Repair Loop**:
   - Independently verifies every extracted claim and figure link against the complete source article and classifies issues into `BASE_EXTRACTION_ERROR`, `PRINCIPLE_EXTRACTION_ERROR`, or `FIGURE_ASSOCIATION_ERROR`.
   - **Non-Retryable Direct-to-Manual-Review Policy**: If Agent 4 marks any issue with `"retryable": false`, the pipeline immediately bypasses automated repair and routes the record directly to `manual_review/` with reason `non_retryable_verification_issue`.
   - **Error-Guided Repair Requests**: For retryable issues (`"retryable": true`), the pipeline routes the record back to the earliest required stage (`base_extraction` -> `principle_analysis` -> `image_analysis`) and attaches structured `repair_feedback` (including `error_descriptions`, `error_summary`, and per-issue details) in both `payload["repair_feedback"]` and `payload["instructions"]["repair_errors"]`.

---

## Repository Structure & Core Modules

```text
steelprobench-MD/
├── run_extraction.py              # Single CLI entry point for running extraction
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── README.md                      # Framework documentation & usage guide (this file)
├── codereadme.md                  # Released dataset guide & figure access policy
├── dataset.zip                    # Released SteelProBench-MD dataset archive
├── oa_figures_manifest.csv        # Open-access figure index & SHA-256 manifest
├── xmldimg.py                     # Multi-source Elsevier & JATS figure parser/downloader
├── tools/
│   ├── article_doi.py             # Shared article DOI extraction and normalization
│   └── xml2json.py                # Multi-source Elsevier & JATS XML-to-JSON converter
├── data/
│   └── sample_papers/
│       └── sample_316l_steel.xml  # Sample JATS XML paper for smoke testing
├── metal_dataset/
│   ├── __init__.py                # Public package exports
│   ├── contracts.py               # Typed LangGraph state & callback contracts
│   ├── workflow.py                # Parallel orchestrator, LangGraph subgraphs & repair loop
│   ├── openai_adapter.py          # OpenAI/vLLM adapter, dynamic context budgeting & schemas
│   ├── database.py                # Atomic file-backed checkpoints, JSONL exports & figure state
│   ├── xml_ingest.py              # Text-only XML preparation & lazy post-Agent-1 figure download
│   ├── figure_downloader.py       # Concurrent per-paper downloader with adaptive host pacing
│   ├── record_schema.py           # Canonical schema_version=3 normalizer & quality filters
│   ├── scope_filter.py            # Closed 51-class steel taxonomy & vocabulary pre-screening
│   └── io.py                      # JSON batch reader & source context builder
└── tests/
    ├── test_cli.py                # Batch exit codes and failure reporting
    └── test_pipeline.py           # Offline unit & integration test suite
```

| Module | Responsibility |
| :--- | :--- |
| `run_extraction.py` | Single user-facing entry point: loads `.env`, parses CLI flags, configures agents, and starts `metal_dataset.workflow.run_directory`. |
| `metal_dataset/workflow.py` | Core LangGraph subgraphs and concurrent orchestrator: manages worker/repair pools, early deterministic pruning, parallel Agent 2 + Agent 3 fan-out/join, non-retryable direct-to-manual-review routing, and error-guided repair loops. |
| `metal_dataset/openai_adapter.py` | OpenAI/vLLM client layer: canonical prompts & JSON schemas, slimmed Agent 2 output merge, prefix-cache-friendly payload ordering, dynamic token budgeting, context-overflow auto-trimming, and `repair_feedback` preservation. |
| `metal_dataset/xml_ingest.py` & `metal_dataset/figure_downloader.py` | Fast text-only XML preparation prior to Agent 1, followed by lazy per-paper concurrent figure downloading with host pacing. |
| `metal_dataset/database.py` | Resumable per-article checkpoints, deferred figure manifest persistence, deduplication, and atomic JSONL materialization (`outputs/`, `unqualified/`, `manual_review/`). |
| `metal_dataset/contracts.py`, `record_schema.py`, `scope_filter.py`, `io.py` | Typed state contracts, canonical `schema_version = 3` normalization, 51-class steel taxonomy filtering, and JSON input streaming. |
| `tools/xml2json.py` & `xmldimg.py` | Elsevier and JATS/NLM/PMC XML parsers for section/table extraction and figure/caption retrieval. |

---

## Running Tests

Run the offline unit and integration tests with mocked agent callbacks.

```bash
python -m unittest discover -s tests -v
```
