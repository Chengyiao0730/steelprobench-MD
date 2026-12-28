# SteelProBench-MD — Dataset Guide & Figure Access Policy (`codereadme.md`)

**SteelProBench-MD** is a multidimensional, evidence-grounded benchmark dataset of **20,587 material-state records** extracted from **12,280 steel research articles** across 10 canonical steel families and 51 classes. Every record binds elemental composition, ordered processing routes and mechanical properties with structured testing conditions, mechanistic research principles and caption-grounded figure links.

---

## 1. Repository & Release Files

| File | Location | Size | Description |
|---|---|---:|---|
| `dataset.zip` | Main repository | 28.11 MB | Single unsharded archive containing `dataset.csv` (**20,587 rows × 30 canonical columns**, UTF-8, 190.56 MB uncompressed). Packaged as a single ZIP to comply with GitHub's 100 MB per-file Git limit without sharding the dataset. |
| `oa_figures_manifest.csv` | Main repository | 4.18 MB | Complete index of all **17,725** redistributable open-access (OA) figures with `doi`, `article_id`, `figure_id`, `figure`, relative `image_path`, `figure_archive`, SHA-256 checksum, byte size and `doi_url`. |
| `codereadme.md` | Main repository | — | Dataset schema, copyright-compliant figure access policy and Python usage guide (this file). |
| `oa-figures-1.zip` | GitHub Releases | 1.61 GB | Open-access figure archive part 1 (**9,084** JPEGs stored under `figures/<article_id>/<filename>`). |
| `oa-figures-2.zip` | GitHub Releases | 1.26 GB | Open-access figure archive part 2 (**8,641** JPEGs stored under `figures/<article_id>/<filename>`). |

---

## 2. How Linked Figures Are Handled (Open-Access vs. Subscription Articles)

Across all 20,587 records, `structural_phase_images` contains **68,271 caption-grounded figure links** referring to **42,564 distinct source figures**. All local workstation file paths have been stripped. To ensure strict compliance with publisher copyright and text-and-data-mining (TDM) policies while maximizing reproducibility, linked figures are separated into two explicit access tiers via the `access_tier` key:

| Access Tier (`access_tier`) | Coverage | Original JPEGs Redistributed? | How Readers Access the Figures |
|---|---|---|---|
| **`open_access`** | **17,725** unique figures (**22,386** links; **2.87 GB**) from gold/free OA DOI prefixes (`10.3390` MDPI, `10.2355` ISIJ, `10.2320` JIM, `10.1371` PLOS, `10.1155` Hindawi, `10.1186` BMC, `10.3389` Frontiers) | **Yes** — hosted in GitHub Releases as `oa-figures-1.zip` (1.61 GB) and `oa-figures-2.zip` (1.26 GB) | Download and extract both release archives into the same directory as `dataset.zip` to form a unified `figures/<article_id>/<filename>` tree. Every `open_access` entry in `dataset.csv` gives the exact relative `image_path`, the `figure_archive` name, and a verified SHA-256 checksum in `oa_figures_manifest.csv`. |
| **`subscription_metadata_only`** | **24,839** unique figures (**45,885** links) from subscription or hybrid publishers (e.g., Elsevier `10.1016`, Springer `10.1007`, Nature hybrid `10.1038`, ACS `10.1021`, RSC `10.1039`, Wiley `10.1002`) | **No** — copyrighted publisher JPEGs are excluded from public redistribution | Full `caption`, `figure` label (e.g., `Fig. 3`), `figure_id` (e.g., `gr3`), and clickable `doi_url` are preserved directly in `dataset.csv` (`image_path = null`, `figure_archive = null`). Readers can perform caption-based analysis directly from `dataset.csv` and view or fetch the original figures via institutional subscription access using `doi_url` + `figure`/`figure_id`. |

> **Why are OA figures split into two Release archives (`oa-figures-1.zip` and `oa-figures-2.zip`)?**  
> GitHub enforces a hard **100 MB** per-file limit on regular Git commits and a **2 GB** per-asset limit on GitHub Releases. Because the 17,725 redistributable OA JPEGs total **2.87 GB**, they are packaged into two Release archives (`1.61 GB` and `1.26 GB`) that merge seamlessly into one `figures/` folder upon extraction.

### Example `structural_phase_images` Entries in `dataset.csv`

**1. Open-access figure (`access_tier = "open_access"`):**
```json
{
  "figure_id": "fig8",
  "figure": "Figure 8",
  "caption": "SEM fractographic images of 316L stainless steel specimens deformed at strain rate of 5 x 10^3 s^-1 and temperatures of (a) 25 C and (b) 200 C.",
  "doi_url": "https://doi.org/10.1155/2011_173782",
  "access_tier": "open_access",
  "image_path": "figures/10.1155_2011_173782/Fig_8.jpg",
  "figure_archive": "oa-figures-1.zip"
}
```

**2. Subscription-article figure (`access_tier = "subscription_metadata_only"`):**
```json
{
  "figure_id": "gr3",
  "figure": "Fig. 3",
  "caption": "(a) LOM of AB samples showing melt pools in the build direction plane...",
  "doi_url": "https://doi.org/10.1016/j.addma.2021.102509",
  "access_tier": "subscription_metadata_only",
  "image_path": null,
  "figure_archive": null
}
```

---

## 3. Canonical Record Schema (`dataset.csv` — 17 Scientific Fields + 13 Metadata Keys)

Every row across all **20,587** material-state records conforms to the exact same **30 columns** (nested dictionaries and lists are serialized as UTF-8 JSON strings):

- **17 Scientific Fields:**
  `doi`, `material_name`, `tensile_strength`, `tensile_unit`, `yield_strength`, `yield_unit`, `elongation`, `elongation_unit`, `mechanical_properties`, `elemental_composition`, `classification`, `process_description`, `process_structured_summary`, `test_conditions`, `research_principles`, `structural_phase_images`, `source_evidence`
- **13 Metadata Keys:**
  `article_id`, `record_id`, `record_order`, `record_status`, `source_verification`, `manual_review_required`, `manual_review_reasons`, `rule_check`, `filter_reasons`, `errors`, `repair_round`, `repair_history`, `pending_repair_stage`

### Release Hygiene Applied
- All 20,587 records populated across all 30 canonical columns (`record_status = "qualified"`, `source_verification.status = "qualified"`).
- All elemental composition blocks normalized into the canonical structured representation (`as_reported`, `representation`, `basis`, `unit`, `components`).
- Crosshead speed values (e.g., `mm/min`, `mm/s`) previously stored under `test_conditions.strain_rate` moved cleanly into `test_conditions.crosshead_speed` (`strain_rate = null`) across 1,599 affected records.
- Malformed/truncated principle array entries removed (5 corrupt elements dropped; leaked parent keys stripped from 6 valid principle items), yielding **117,312** valid structured principles.
- Zero local workstation paths anywhere in the release.

---

## 4. Quick Start (Python)

```python
import csv
import json
import os
import sys
import zipfile

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

JSON_COLS = {
    "mechanical_properties", "elemental_composition", "process_structured_summary",
    "test_conditions", "research_principles", "structural_phase_images",
    "source_verification", "manual_review_reasons", "rule_check",
    "filter_reasons", "errors", "repair_history",
}

with zipfile.ZipFile("dataset.zip") as zf:
    with zf.open("dataset.csv") as f:
        reader = csv.DictReader(line.decode("utf-8") for line in f)
        records = []
        for row in reader:
            for col in JSON_COLS:
                row[col] = json.loads(row[col])
            records.append(row)

print(f"Loaded {len(records)} records.")

# Example: resolve linked figures for any record
for rec in records[:5]:
    for fig in rec["structural_phase_images"]:
        if fig["access_tier"] == "open_access":
            # Available locally after extracting oa-figures-1.zip and oa-figures-2.zip
            print("OA local image:", fig["image_path"], "| archive:", fig["figure_archive"])
        else:
            # Copyrighted publisher figure: inspect caption locally and view image via DOI
            print("Subscription figure:", fig["figure"], "| DOI:", fig["doi_url"])
```
