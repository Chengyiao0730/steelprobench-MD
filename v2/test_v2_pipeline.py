"""Comprehensive unit and integration tests for the v2 high-efficiency pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metal_dataset.record_schema import RECORD_FIELD_ORDER, FINAL_METADATA_ORDER, RECORD_SCHEMA_VERSION
from v2.openai_adapter import (
    V2_RESPONSE_SCHEMAS,
    V2OpenAIAdapter,
    compute_dynamic_budget,
    prepare_role_payload,
)
from v2.workflow import run_directory


SAMPLE_JATS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front>
    <article-meta>
      <article-id pub-id-type="doi">10.9999/v2.steel.001</article-id>
      <title-group><article-title>Tensile Properties of Austenitic 316L Stainless Steel</article-title></title-group>
      <abstract><p>316L stainless steel exhibits yield strength 310 MPa and tensile strength 620 MPa.</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec id="s1"><title>1. Introduction</title><p>Austenitic stainless steel 316L was hot rolled and annealed.</p></sec>
    <sec id="s2"><title>2. Results</title><p>Tensile strength reached 620 MPa with 48% elongation.</p></sec>
    <fig id="f1">
      <label>Fig. 1</label>
      <caption><p>SEM microstructure of annealed 316L stainless steel.</p></caption>
      <graphic xlink:href="https://example.org/fig1.jpg"/>
    </fig>
  </body>
</article>
"""


def _valid_base_record(material_name: str = "316L stainless steel") -> dict:
    return {
        "doi": "10.9999/v2.steel.001",
        "material_name": material_name,
        "tensile_strength": 620,
        "tensile_unit": "MPa",
        "yield_strength": 310,
        "yield_unit": "MPa",
        "elongation": 48,
        "elongation_unit": "%",
        "mechanical_properties": [],
        "elemental_composition": {
            "as_reported": "Fe-17Cr-12Ni-2Mo wt.%",
            "representation": "numeric_composition",
            "basis": "mass_percent",
            "unit": "wt.%",
            "components": [
                {"component": "Cr", "value_type": "numeric_value", "value": 17, "unit": "wt.%"},
                {"component": "Ni", "value_type": "numeric_value", "value": 12, "unit": "wt.%"},
            ],
        },
        "classification": "Stainless Steels/Austenitic",
        "process_description": "Hot rolled and annealed at 1050 C.",
        "process_structured_summary": [{"step": "Annealing", "parameters": {"temp": "1050 C"}}],
        "test_conditions": {"temperature": "room temperature"},
        "research_principles": [],
        "structural_phase_images": [],
        "source_evidence": [],
    }


def _incomplete_base_record() -> dict:
    rec = _valid_base_record("Incomplete steel")
    rec["tensile_strength"] = None
    rec["tensile_unit"] = None
    rec["yield_strength"] = None
    rec["yield_unit"] = None
    rec["elongation"] = None
    rec["elongation_unit"] = None
    rec["mechanical_properties"] = []
    return rec


class V2AdapterBudgetTests(unittest.TestCase):
    def test_dynamic_budget_clamps_max_tokens_and_trims_huge_article(self) -> None:
        huge_article = {
            "sections_tree": [
                {"title": "Abstract", "text": "316L stainless steel study.", "subsections": []},
                {"title": "1. Experimental", "text": "A" * 160000, "subsections": []},
                {"title": "Acknowledgements", "text": "Thank you " * 5000, "subsections": []},
            ],
            "tables": [{"label": "Table 1", "caption": "Comp", "header": ["C"], "rows": [["0.02"]]}],
        }
        payload = {"article_id": "10.1/huge", "source_file": "huge.xml", "article": huge_article, "instructions": {}}
        prepared, eff_max, est_in = compute_dynamic_budget(
            "main_agent",
            payload,
            configured_max_tokens=12288,
            max_context_tokens=40960,
            safety_margin_tokens=512,
        )
        # Boilerplate section stripped
        titles = [s["title"] for s in prepared["article"]["sections_tree"]]
        self.assertNotIn("Acknowledgements", titles)
        self.assertIn("Abstract", titles)
        # Budget strictly stays within 40960
        self.assertLessEqual(est_in + eff_max, 40960)
        self.assertGreaterEqual(eff_max, 2048)

    def test_role_payload_slimming_removes_duplicates_and_keeps_prefix_order(self) -> None:
        raw = {
            "article_id": "10.1/a",
            "source_file": "a.xml",
            "article": {"sections_tree": [{"title": "Abstract", "text": "steel", "subsections": []}]},
            "base_records": [_valid_base_record()],
            "base_record": _valid_base_record(),
            "complete_entry": _valid_base_record(),
            "figure_candidates": [{"figure_id": "f1", "caption": "SEM"}],
            "figure_review_context": [{"figure_id": "f1", "caption": "SEM"}],
            "record_id": "record_0001",
            "instructions": {"scope": "test"},
        }
        p2 = prepare_role_payload("principle_analyst", raw)
        self.assertNotIn("complete_entry", p2)
        self.assertNotIn("figure_candidates", p2)
        self.assertNotIn("base_records", p2)
        self.assertIn("base_records_summary", p2)
        self.assertIn("base_record", p2)
        self.assertEqual(list(p2.keys())[:3], ["article_id", "source_file", "article"])

        p3 = prepare_role_payload("image_analyst", raw)
        self.assertNotIn("article", p3)
        self.assertNotIn("base_record", p3)
        self.assertIn("figure_candidates", p3)

        p4 = prepare_role_payload("source_verifier", raw)
        self.assertNotIn("base_record", p4)
        self.assertNotIn("figure_candidates", p4)
        self.assertEqual(list(p4.keys())[:3], ["article_id", "source_file", "article"])

    def test_principle_analyst_slim_schema_merges_into_base_record(self) -> None:
        schema = V2_RESPONSE_SCHEMAS["principle_analyst"]
        self.assertEqual(schema["required"], ["research_principles"])
        self.assertNotIn("complete_entry", schema["properties"])

        adapter = V2OpenAIAdapter()
        base_rec = _valid_base_record("316L stainless steel")
        fake_principles = [{
            "claim": "Annealing relieves residual stress and raises ductility.",
            "claim_type": "author_explicit",
            "relation": {"factor": "annealing", "direction": "increases", "outcome": "elongation"},
            "evidence": {"quote": "Tensile strength reached 620 MPa with 48% elongation.", "location": "2. Results"},
        }]
        with patch.object(adapter, "_call", return_value={"research_principles": fake_principles}):
            out = adapter.principle_analyst({
                "record_id": "record_0001",
                "base_record": base_rec,
            })
        self.assertIn("complete_entry", out)
        entry = out["complete_entry"]
        self.assertEqual(entry["record_id"], "record_0001")
        self.assertEqual(entry["material_name"], "316L stainless steel")
        self.assertEqual(entry["tensile_strength"], 620)
        self.assertEqual(entry["elemental_composition"], base_rec["elemental_composition"])
        self.assertEqual(entry["research_principles"], fake_principles)


class V2WorkflowTests(unittest.TestCase):
    def _make_fake_figure_downloader(self, call_log: list[str], delay: float = 0.0):
        def fake_download(xml_path, relative_path, figures_root, figure_settings=None):
            call_log.append(Path(xml_path).name)
            if delay:
                time.sleep(delay)
            fig_dir = Path(figures_root) / Path(xml_path).stem
            fig_dir.mkdir(parents=True, exist_ok=True)
            img = fig_dir / "Fig_1.jpg"
            img.write_bytes(b"\xff\xd8\xff\xe0dummyjpeg")
            cap = fig_dir / "Fig_1.txt"
            cap.write_text("Fig. 1\nSEM microstructure of annealed 316L stainless steel.\n", encoding="utf-8")
            return (
                [{
                    "figure_id": "f1",
                    "figure": "Fig. 1",
                    "locator": "f1",
                    "caption": "SEM microstructure of annealed 316L stainless steel.",
                    "image_path": str(img.resolve()),
                    "caption_path": str(cap.resolve()),
                    "status": "downloaded",
                    "image_quality": "high",
                    "download_error": "",
                    "caption_valid": True,
                    "image_valid": True,
                }],
                None,
            )
        return fake_download

    def test_early_pruning_and_lazy_figure_skip(self) -> None:
        """Records missing mechanical properties are filtered right after Agent 1;
        articles with zero qualifying records NEVER download figures or call Agents 2/3/4."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            (in_dir / "10.9999_v2.steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

            fig_calls: list[str] = []
            downstream_calls = {"principle": 0, "image": 0, "verify": 0}

            def main_agent(_payload):
                return {"records": [_incomplete_base_record()]}

            def principle_agent(payload):
                downstream_calls["principle"] += 1
                return {"complete_entry": payload["base_record"]}

            def image_agent(_payload):
                downstream_calls["image"] += 1
                return {"figure_ids": []}

            def verify_agent(_payload):
                downstream_calls["verify"] += 1
                return {"status": "qualified", "summary": "ok", "issues": []}

            with patch("v2.workflow.download_article_figures_v2", side_effect=self._make_fake_figure_downloader(fig_calls)):
                summaries = run_directory(
                    callbacks={
                        "main_agent": main_agent,
                        "principle_analyst": principle_agent,
                        "image_analyst": image_agent,
                        "source_verifier": verify_agent,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=PROJECT_ROOT / "tools" / "xml2json.py",
                    base_concurrency=2,
                    principle_concurrency=2,
                    image_concurrency=2,
                    verification_concurrency=2,
                )

            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0]["status"], "completed")
            self.assertEqual(summaries[0]["record_status_counts"], {"filtered_out": 1})
            self.assertEqual(fig_calls, [])
            self.assertEqual(downstream_calls, {"principle": 0, "image": 0, "verify": 0})

    def test_parallel_agent2_and_agent3_join_and_resume(self) -> None:
        """Agent 2 & Agent 3 run concurrently, join into Agent 4 with figures attached,
        produce canonical schema_version=3 JSONL, and skip on resume."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            (in_dir / "10.9999_v2.steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

            fig_calls: list[str] = []
            events: list[tuple[str, float]] = []
            lock = threading.Lock()
            agent2_started = threading.Event()
            agent3_started = threading.Event()
            ran_in_parallel = {"overlap": False}
            verify_seen_figs: list[list[dict]] = []

            def main_agent(_payload):
                return {"records": [_valid_base_record()]}

            def principle_agent(payload):
                agent2_started.set()
                # Wait briefly so Agent 3 starts concurrently while Agent 2 is running
                if agent3_started.wait(timeout=1.5):
                    ran_in_parallel["overlap"] = True
                time.sleep(0.05)
                entry = dict(payload["base_record"])
                entry["research_principles"] = [{
                    "claim": "Annealing improves ductility of 316L.",
                    "claim_type": "author_explicit",
                    "relation": {"factor": "annealing", "direction": "positive", "outcome": "elongation"},
                    "evidence": "Tensile strength reached 620 MPa with 48% elongation.",
                    "location": "2. Results",
                }]
                with lock:
                    events.append(("agent2_done", time.monotonic()))
                return {"complete_entry": entry}

            def image_agent(_payload):
                agent3_started.set()
                if agent2_started.is_set():
                    ran_in_parallel["overlap"] = True
                with lock:
                    events.append(("agent3_done", time.monotonic()))
                return {"figure_ids": ["f1"]}

            def verify_agent(payload):
                verify_seen_figs.append(payload.get("figure_review_context", []))
                return {"status": "qualified", "summary": "Verified.", "issues": []}

            with patch("v2.workflow.download_article_figures_v2", side_effect=self._make_fake_figure_downloader(fig_calls)):
                summaries = run_directory(
                    callbacks={
                        "main_agent": main_agent,
                        "principle_analyst": principle_agent,
                        "image_analyst": image_agent,
                        "source_verifier": verify_agent,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=PROJECT_ROOT / "tools" / "xml2json.py",
                    base_concurrency=2,
                    principle_concurrency=2,
                    image_concurrency=2,
                    verification_concurrency=2,
                    figure_download_concurrency=2,
                )

            self.assertEqual(summaries[0]["status"], "completed")
            self.assertEqual(len(fig_calls), 1)
            self.assertTrue(ran_in_parallel["overlap"], "Agent 2 and Agent 3 did not execute in parallel!")
            self.assertEqual(len(verify_seen_figs), 1)
            self.assertEqual(verify_seen_figs[0][0]["figure_id"], "f1")

            out_jsonl = Path(summaries[0]["output_path"])
            rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 1)
            rec = rows[0]
            self.assertEqual(rec["schema_version"], RECORD_SCHEMA_VERSION)
            self.assertEqual(list(rec.keys()), list(RECORD_FIELD_ORDER + FINAL_METADATA_ORDER))
            self.assertEqual(len(rec["structural_phase_images"]), 1)
            self.assertEqual(rec["structural_phase_images"][0]["figure_id"], "f1")
            self.assertEqual(len(rec["research_principles"]), 1)

            # Second run should skip cleanly without re-running models or re-downloading figures!
            fig_calls.clear()
            re_called = {"any": False}

            def fail_if_called(_payload):
                re_called["any"] = True
                raise AssertionError("Should not re-call LLM on completed checkpoint resume")

            with patch("v2.workflow.download_article_figures_v2", side_effect=self._make_fake_figure_downloader(fig_calls)):
                resumed = run_directory(
                    callbacks={
                        "main_agent": fail_if_called,
                        "principle_analyst": fail_if_called,
                        "image_analyst": fail_if_called,
                        "source_verifier": fail_if_called,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=PROJECT_ROOT / "tools" / "xml2json.py",
                )
            self.assertFalse(re_called["any"])
            self.assertEqual(fig_calls, [])
            self.assertTrue(resumed[0]["skipped_completed"])

    def test_semantic_repair_loop_on_principle_error(self) -> None:
        """Unqualified principle issue routes cleanly to repair_principle_pool and qualifies on round 1."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            (in_dir / "10.9999_v2.steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

            fig_calls: list[str] = []
            counts = {"principle": 0, "image": 0, "verify": 0}

            def main_agent(_payload):
                return {"records": [_valid_base_record()]}

            def principle_agent(payload):
                counts["principle"] += 1
                entry = dict(payload["base_record"])
                entry["research_principles"] = [{"claim": f"Round {counts['principle']}"}]
                return {"complete_entry": entry}

            def image_agent(_payload):
                counts["image"] += 1
                return {"figure_ids": ["f1"]}

            def verify_agent(_payload):
                counts["verify"] += 1
                if counts["verify"] == 1:
                    return {
                        "status": "unqualified",
                        "summary": "Unsupported principle claim.",
                        "issues": [{
                            "major_category": "PRINCIPLE_EXTRACTION_ERROR",
                            "subcategory": "unsupported_claim",
                            "target_agent": "principle_analyst",
                            "target_stage": "principle_analysis",
                            "affected_fields": ["research_principles"],
                            "figure_ids": [],
                            "description": "Please fix principle wording.",
                            "source_evidence": None,
                            "retryable": True,
                        }],
                    }
                return {"status": "qualified", "summary": "Fixed.", "issues": []}

            with patch("v2.workflow.download_article_figures_v2", side_effect=self._make_fake_figure_downloader(fig_calls)):
                summaries = run_directory(
                    callbacks={
                        "main_agent": main_agent,
                        "principle_analyst": principle_agent,
                        "image_analyst": image_agent,
                        "source_verifier": verify_agent,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=PROJECT_ROOT / "tools" / "xml2json.py",
                    repair_enabled=True,
                    max_repair_rounds=2,
                )

            self.assertEqual(summaries[0]["status"], "completed")
            # Agent 2 ran twice (initial + repair), Agent 3 ran ONLY ONCE (reused!), Agent 4 ran twice
            self.assertEqual(counts, {"principle": 2, "image": 1, "verify": 2})
            out_jsonl = Path(summaries[0]["output_path"])
            row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(row["repair_round"], 1)
            self.assertEqual(row["structural_phase_images"][0]["figure_id"], "f1")

    def test_scope_exclusion_warnings_do_not_force_partial_status(self) -> None:
        """Non-steel rows excluded by steel filter must not keep an otherwise qualified article in 'partial'."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            (in_dir / "10.9999_v2.steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

            non_steel = _valid_base_record("Ti-6Al-4V control")
            non_steel["classification"] = "Titanium Alloys"
            fig_calls: list[str] = []

            def main_agent(_payload):
                return {"records": [_valid_base_record(), non_steel]}

            def principle_agent(payload):
                entry = dict(payload["base_record"])
                entry["research_principles"] = [{"claim": "Annealing improves ductility.", "claim_type": "author_explicit"}]
                return {"complete_entry": entry}

            def image_agent(_payload):
                return {"figure_ids": []}

            def verify_agent(_payload):
                return {"status": "qualified", "summary": "ok", "issues": []}

            with patch("v2.workflow.download_article_figures_v2", side_effect=self._make_fake_figure_downloader(fig_calls)):
                summaries = run_directory(
                    callbacks={
                        "main_agent": main_agent,
                        "principle_analyst": principle_agent,
                        "image_analyst": image_agent,
                        "source_verifier": verify_agent,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=PROJECT_ROOT / "tools" / "xml2json.py",
                )
            self.assertEqual(summaries[0]["status"], "completed")
            self.assertEqual(summaries[0]["record_status_counts"], {"qualified": 1})


if __name__ == "__main__":
    unittest.main()
