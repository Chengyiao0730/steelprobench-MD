"""Unit and integration tests for the SteelProBench-MD multi-agent extraction pipeline."""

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

XML_CONVERTER = PROJECT_ROOT / "tools" / "xml2json.py"

from metal_dataset.openai_adapter import (
    RESPONSE_SCHEMAS,
    OpenAIAdapter,
    compute_dynamic_budget,
    prepare_role_payload,
)
from metal_dataset.record_schema import FINAL_METADATA_ORDER, RECORD_FIELD_ORDER, RECORD_SCHEMA_VERSION
from metal_dataset.workflow import run_directory
from metal_dataset.io import build_article_id
from tools.xml2json import process_xml_file


SAMPLE_JATS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front>
    <article-meta>
      <article-id pub-id-type="doi">10.9999/steel.001</article-id>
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
        "doi": "10.9999/steel.001",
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


class ArticleIdentityTests(unittest.TestCase):
    def test_converter_preserves_article_doi_only(self) -> None:
        sample = (PROJECT_ROOT / "data/sample_papers/sample_316l_steel.xml").read_text(encoding="utf-8")
        elsevier = """<full-text-retrieval-response xmlns:p="http://prismstandard.org/namespaces/basic/2.0/"
                  xmlns:ce="http://www.elsevier.com/xml/common/dtd">
          <coredata><p:doi>https://dx.doi.org/10.1016/J.Sample.123</p:doi></coredata>
          <originalText><ce:section><ce:section-title>Results</ce:section-title>
            <ce:para>Tensile test of steel.</ce:para></ce:section></originalText>
          <references><ref><p:doi>10.1000/cited</p:doi></ref></references>
        </full-text-retrieval-response>"""
        no_doi = SAMPLE_JATS_XML.replace('pub-id-type="doi"', 'pub-id-type="publisher-id"').replace(
            "</article>", '<back><ref-list><ref><pub-id pub-id-type="doi">10.1000/cited</pub-id>'
            '</ref></ref-list></back></article>'
        )
        cases = [
            (sample, "10.9999/sample.steel.316l.001"),
            (SAMPLE_JATS_XML.replace('<article ', '<article xmlns="urn:jats" ')
             .replace('type="doi">', 'type="DOI">doi: '), "10.9999/steel.001"),
            (elsevier, "10.1016/J.Sample.123"),
            (elsevier.replace("https://dx.doi.org/10.1016/J.Sample.123", ""), None),
            (no_doi, None),
            (no_doi.replace("</article>", '<sub-article><front><article-meta>'
                            '<article-id pub-id-type="doi">10.1000/child</article-id>'
                            '</article-meta></front></sub-article></article>'), None),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, (xml, expected) in enumerate(cases):
                with self.subTest(case=i):
                    src = Path(tmp) / f"arbitrary_name_{i}.xml"
                    src.write_text(xml, encoding="utf-8")
                    process_xml_file(src, tmp)
                    article = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
                    self.assertEqual(article["doi"], expected)
                    identity = (expected, "doi") if expected else (src.stem, "filename")
                    self.assertEqual(build_article_id(article, str(src)), identity)

    def test_legacy_xml_resume_corrects_identifiers_without_model_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp) / "inputs"
            inputs.mkdir()
            db = Path(tmp) / "db"
            (inputs / "plain.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")
            args = dict(input_dir=inputs, database_dir=db, xml_converter_script=XML_CONVERTER,
                        show_progress=False)
            callbacks = {
                "main_agent": lambda _: {"records": [_valid_base_record()]},
                "principle_analyst": lambda p: {"complete_entry": p["base_record"]},
                "image_analyst": lambda _: {"figure_ids": []},
                "source_verifier": lambda _: {"status": "qualified", "summary": "ok", "issues": []},
            }
            with patch("metal_dataset.workflow.download_article_figures", return_value=([], None)):
                first = run_directory(callbacks=callbacks, **args)[0]
            self.assertEqual(first["status"], "completed")
            output = Path(first["output_path"])
            doi = "10.9999/steel.001"
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["doi"], doi)
            # Reproduce pre-fix caches, keeping the original XML hash and lifecycle state.
            cache = db / "converted_json/plain.json"
            article = json.loads(cache.read_text(encoding="utf-8"))
            del article["doi"]
            cache.write_text(json.dumps(article), encoding="utf-8")
            state = db / "states/plain.state.json"
            legacy = json.loads(state.read_text(encoding="utf-8").replace(doi, "plain"))
            legacy["id_source"] = "filename"
            state.write_text(json.dumps(legacy), encoding="utf-8")
            output.write_text(output.read_text(encoding="utf-8").replace(doi, "plain"), encoding="utf-8")
            with patch("metal_dataset.workflow.download_article_figures") as download:
                resumed = run_directory(callbacks={}, **args)[0]
            self.assertTrue(resumed["skipped_completed"])
            self.assertEqual(resumed["article_id"], doi)
            download.assert_not_called()
            self.assertEqual(json.loads(cache.read_text(encoding="utf-8"))["doi"], doi)
            saved = json.loads(state.read_text(encoding="utf-8"))
            self.assertEqual(saved["id_source"], "doi")
            self.assertEqual(saved["attempts"], legacy["attempts"])
            self.assertEqual(saved["article_plan"]["records"][0]["doi"], doi)
            entry = saved["records"]["record_0001"]
            self.assertEqual(entry["record_plan"]["doi"], doi)
            self.assertEqual(entry["stages"]["principle_analysis"]["result"]["complete_entry"]["doi"], doi)
            self.assertEqual(entry["result"]["doi"], doi)
            row = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual((row["article_id"], row["doi"]), (doi, doi))


class AdapterBudgetTests(unittest.TestCase):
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
        titles = [s["title"] for s in prepared["article"]["sections_tree"]]
        self.assertNotIn("Acknowledgements", titles)
        self.assertIn("Abstract", titles)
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
        schema = RESPONSE_SCHEMAS["principle_analyst"]
        self.assertEqual(schema["required"], ["research_principles"])
        self.assertNotIn("complete_entry", schema["properties"])

        adapter = OpenAIAdapter()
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


class ExtractionWorkflowTests(unittest.TestCase):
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
        """Records missing required properties are filtered immediately after Agent 1."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            (in_dir / "10.9999_steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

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

            with patch(
                "metal_dataset.workflow.download_article_figures",
                side_effect=self._make_fake_figure_downloader(fig_calls),
            ):
                summaries = run_directory(
                    callbacks={
                        "main_agent": main_agent,
                        "principle_analyst": principle_agent,
                        "image_analyst": image_agent,
                        "source_verifier": verify_agent,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=XML_CONVERTER,
                    base_concurrency=2,
                    principle_concurrency=2,
                    image_concurrency=2,
                    verification_concurrency=2,
                    show_progress=False,
                )

            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0]["status"], "completed")
            self.assertEqual(summaries[0]["record_status_counts"], {"filtered_out": 1})
            self.assertEqual(fig_calls, [])
            self.assertEqual(downstream_calls, {"principle": 0, "image": 0, "verify": 0})

    def test_parallel_agent2_and_agent3_join_and_resume(self) -> None:
        """Agent 2 & Agent 3 run in parallel, join into Agent 4, and skip on resume."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            (in_dir / "10.9999_steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

            fig_calls: list[str] = []
            agent2_started = threading.Event()
            agent3_started = threading.Event()
            ran_in_parallel = {"overlap": False}
            verify_seen_figs: list[list[dict]] = []

            def main_agent(_payload):
                return {"records": [_valid_base_record()]}

            def principle_agent(payload):
                agent2_started.set()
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
                return {"complete_entry": entry}

            def image_agent(_payload):
                agent3_started.set()
                if agent2_started.is_set():
                    ran_in_parallel["overlap"] = True
                return {"figure_ids": ["f1"]}

            def verify_agent(payload):
                verify_seen_figs.append(payload.get("figure_review_context", []))
                return {"status": "qualified", "summary": "Verified.", "issues": []}

            with patch(
                "metal_dataset.workflow.download_article_figures",
                side_effect=self._make_fake_figure_downloader(fig_calls),
            ):
                summaries = run_directory(
                    callbacks={
                        "main_agent": main_agent,
                        "principle_analyst": principle_agent,
                        "image_analyst": image_agent,
                        "source_verifier": verify_agent,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=XML_CONVERTER,
                    base_concurrency=2,
                    principle_concurrency=2,
                    image_concurrency=2,
                    verification_concurrency=2,
                    figure_download_concurrency=2,
                    show_progress=False,
                )

            self.assertEqual(summaries[0]["status"], "completed")
            self.assertEqual(len(fig_calls), 1)
            self.assertTrue(ran_in_parallel["overlap"], "Agent 2 and Agent 3 did not execute in parallel.")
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

            # Second run skips cleanly via checkpoint without calling models or downloading figures
            fig_calls.clear()
            re_called = {"any": False}

            def fail_if_called(_payload):
                re_called["any"] = True
                raise AssertionError("Should not re-call LLM on completed checkpoint resume")

            with patch(
                "metal_dataset.workflow.download_article_figures",
                side_effect=self._make_fake_figure_downloader(fig_calls),
            ):
                resumed = run_directory(
                    callbacks={
                        "main_agent": fail_if_called,
                        "principle_analyst": fail_if_called,
                        "image_analyst": fail_if_called,
                        "source_verifier": fail_if_called,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=XML_CONVERTER,
                    show_progress=False,
                )
            self.assertFalse(re_called["any"])
            self.assertEqual(fig_calls, [])
            self.assertTrue(resumed[0]["skipped_completed"])

    def test_semantic_repair_loop_on_principle_error(self) -> None:
        """Retryable principle error routes only to Agent 2 repair pool and qualifies on round 1."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            (in_dir / "10.9999_steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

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

            with patch(
                "metal_dataset.workflow.download_article_figures",
                side_effect=self._make_fake_figure_downloader(fig_calls),
            ):
                summaries = run_directory(
                    callbacks={
                        "main_agent": main_agent,
                        "principle_analyst": principle_agent,
                        "image_analyst": image_agent,
                        "source_verifier": verify_agent,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=XML_CONVERTER,
                    repair_enabled=True,
                    max_repair_rounds=2,
                    show_progress=False,
                )

            self.assertEqual(summaries[0]["status"], "completed")
            self.assertEqual(counts, {"principle": 2, "image": 1, "verify": 2})
            out_jsonl = Path(summaries[0]["output_path"])
            row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(row["repair_round"], 1)
            self.assertEqual(row["structural_phase_images"][0]["figure_id"], "f1")

    def test_scope_exclusion_warnings_do_not_force_partial_status(self) -> None:
        """Non-steel rows excluded by steel filter do not keep an otherwise qualified article partial."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            (in_dir / "10.9999_steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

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

            with patch(
                "metal_dataset.workflow.download_article_figures",
                side_effect=self._make_fake_figure_downloader(fig_calls),
            ):
                summaries = run_directory(
                    callbacks={
                        "main_agent": main_agent,
                        "principle_analyst": principle_agent,
                        "image_analyst": image_agent,
                        "source_verifier": verify_agent,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=XML_CONVERTER,
                    show_progress=False,
                )
            self.assertEqual(summaries[0]["status"], "completed")
            self.assertEqual(summaries[0]["record_status_counts"], {"qualified": 1})

    def test_non_retryable_issue_routes_directly_to_manual_review(self) -> None:
        """Any issue with retryable=False must bypass automated repair and go directly to manual_review."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            (in_dir / "10.9999_steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

            fig_calls: list[str] = []
            counts = {"main": 0, "principle": 0, "image": 0, "verify": 0}

            def main_agent(_payload):
                counts["main"] += 1
                return {"records": [_valid_base_record()]}

            def principle_agent(payload):
                counts["principle"] += 1
                entry = dict(payload["base_record"])
                entry["research_principles"] = [{"claim": "Initial principle", "claim_type": "author_explicit"}]
                return {"complete_entry": entry}

            def image_agent(_payload):
                counts["image"] += 1
                return {"figure_ids": ["f1"]}

            def verify_agent(_payload):
                counts["verify"] += 1
                return {
                    "status": "unqualified",
                    "summary": "Source paper contains irreconcilable contradictory tensile values.",
                    "issues": [
                        {
                            "major_category": "PRINCIPLE_EXTRACTION_ERROR",
                            "subcategory": "unsupported_claim",
                            "target_agent": "principle_analyst",
                            "target_stage": "principle_analysis",
                            "affected_fields": ["research_principles"],
                            "figure_ids": [],
                            "description": "Minor wording issue (retryable).",
                            "source_evidence": None,
                            "retryable": True,
                        },
                        {
                            "major_category": "BASE_EXTRACTION_ERROR",
                            "subcategory": "source_contradiction",
                            "target_agent": "main_agent",
                            "target_stage": "base_extraction",
                            "affected_fields": ["tensile_strength"],
                            "figure_ids": [],
                            "description": "Table 1 and text give contradictory UTS values with no resolution.",
                            "source_evidence": None,
                            "retryable": False,
                        },
                    ],
                }

            with patch(
                "metal_dataset.workflow.download_article_figures",
                side_effect=self._make_fake_figure_downloader(fig_calls),
            ):
                summaries = run_directory(
                    callbacks={
                        "main_agent": main_agent,
                        "principle_analyst": principle_agent,
                        "image_analyst": image_agent,
                        "source_verifier": verify_agent,
                    },
                    input_dir=in_dir,
                    database_dir=db_dir,
                    xml_converter_script=XML_CONVERTER,
                    repair_enabled=True,
                    max_repair_rounds=2,
                    show_progress=False,
                )

            self.assertEqual(counts, {"main": 1, "principle": 1, "image": 1, "verify": 1})
            self.assertEqual(summaries[0]["status"], "manual_review")
            self.assertEqual(summaries[0]["record_status_counts"], {"manual_review": 1})

            out_jsonl = Path(summaries[0]["output_path"])
            unq_jsonl = Path(summaries[0]["unqualified_path"])
            manual_jsonl = Path(summaries[0]["manual_review_path"])
            self.assertEqual(out_jsonl.read_text(encoding="utf-8").strip(), "")
            self.assertEqual(unq_jsonl.read_text(encoding="utf-8").strip(), "")

            rows = [json.loads(line) for line in manual_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["record_status"], "manual_review")
            self.assertTrue(row["manual_review_required"])
            self.assertEqual(row["repair_round"], 0)
            self.assertIsNone(row["pending_repair_stage"])
            self.assertIn("non_retryable_verification_issue", row["manual_review_reasons"])

    def test_repair_requests_carry_error_descriptions_for_all_stages(self) -> None:
        """Repair requests for Agent 1, Agent 2, and Agent 3 must carry verification error descriptions."""
        cases = [
            (
                "main_agent",
                "BASE_EXTRACTION_ERROR",
                "wrong_value",
                "base_extraction",
                ["tensile_strength"],
                [],
                "Tensile strength was extracted as 620 MPa but Table 2 reports 645 MPa.",
            ),
            (
                "principle_analyst",
                "PRINCIPLE_EXTRACTION_ERROR",
                "overstated_causality",
                "principle_analysis",
                ["research_principles"],
                [],
                "Principle claims guaranteed improvement whereas authors state it may increase ductility.",
            ),
            (
                "image_analyst",
                "FIGURE_ASSOCIATION_ERROR",
                "wrong_figure_type",
                "image_analysis",
                ["structural_phase_images"],
                ["f1"],
                "Figure f1 was wrongly omitted; caption explicitly shows SEM microstructure of annealed 316L.",
            ),
        ]

        for role, category, subcategory, stage, fields, fig_ids, err_desc in cases:
            with self.subTest(role=role, category=category):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    in_dir = tmp_path / "inputs"
                    db_dir = tmp_path / "db"
                    in_dir.mkdir()
                    (in_dir / "10.9999_steel.001.xml").write_text(SAMPLE_JATS_XML, encoding="utf-8")

                    fig_calls: list[str] = []
                    captured: dict[str, list[dict]] = {
                        "main_agent": [],
                        "principle_analyst": [],
                        "image_analyst": [],
                        "source_verifier": [],
                    }
                    verify_calls = {"n": 0}

                    def main_agent(payload):
                        captured["main_agent"].append(payload)
                        return {"records": [_valid_base_record()]}

                    def principle_agent(payload):
                        captured["principle_analyst"].append(payload)
                        entry = dict(payload["base_record"])
                        entry["research_principles"] = [{
                            "claim": "Annealing may increase ductility.",
                            "claim_type": "author_interpretation",
                        }]
                        return {"complete_entry": entry}

                    def image_agent(payload):
                        captured["image_analyst"].append(payload)
                        return {"figure_ids": ["f1"]}

                    def verify_agent(payload):
                        captured["source_verifier"].append(payload)
                        verify_calls["n"] += 1
                        if verify_calls["n"] == 1:
                            return {
                                "status": "unqualified",
                                "summary": err_desc,
                                "issues": [{
                                    "major_category": category,
                                    "subcategory": subcategory,
                                    "target_agent": role,
                                    "target_stage": stage,
                                    "affected_fields": fields,
                                    "figure_ids": fig_ids,
                                    "description": err_desc,
                                    "source_evidence": {"section": "2. Results"},
                                    "retryable": True,
                                }],
                            }
                        return {"status": "qualified", "summary": "Verified after repair.", "issues": []}

                    with patch(
                        "metal_dataset.workflow.download_article_figures",
                        side_effect=self._make_fake_figure_downloader(fig_calls),
                    ):
                        summaries = run_directory(
                            callbacks={
                                "main_agent": main_agent,
                                "principle_analyst": principle_agent,
                                "image_analyst": image_agent,
                                "source_verifier": verify_agent,
                            },
                            input_dir=in_dir,
                            database_dir=db_dir,
                            xml_converter_script=XML_CONVERTER,
                            repair_enabled=True,
                            max_repair_rounds=2,
                            show_progress=False,
                        )

                    self.assertEqual(summaries[0]["status"], "completed")
                    role_calls = captured[role]
                    self.assertEqual(len(role_calls), 2)
                    self.assertNotIn("repair_feedback", role_calls[0])

                    repair_payload = role_calls[1]
                    self.assertIn("repair_feedback", repair_payload)
                    feedback = repair_payload["repair_feedback"]
                    self.assertTrue(feedback["is_repair"])
                    self.assertEqual(feedback["repair_round"], 1)
                    self.assertEqual(feedback["issues"][0]["description"], err_desc)
                    self.assertTrue(any(err_desc in item for item in feedback["error_descriptions"]))
                    self.assertTrue(repair_payload["instructions"].get("repair_mode"))
                    self.assertTrue(
                        any(err_desc in item for item in repair_payload["instructions"]["repair_errors"])
                    )

                    prepared = prepare_role_payload(role, repair_payload)
                    self.assertIn("repair_feedback", prepared)
                    self.assertEqual(prepared["repair_feedback"]["issues"][0]["description"], err_desc)
                    self.assertTrue(
                        any(err_desc in item for item in prepared["instructions"]["repair_errors"])
                    )

                    for v_payload in captured["source_verifier"]:
                        self.assertNotIn("repair_feedback", v_payload)
                        prepared_v = prepare_role_payload("source_verifier", v_payload)
                        self.assertNotIn("repair_feedback", prepared_v)

    def test_json_input_mode_runs_without_xml_converter(self) -> None:
        """Pre-converted JSON articles run cleanly without XML conversion or figure downloads."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "inputs"
            db_dir = tmp_path / "db"
            in_dir.mkdir()
            sample_json = {
                "sections_tree": [
                    {"title": "Abstract", "text": "316L austenitic stainless steel tensile study.", "subsections": []},
                    {"title": "Results", "text": "Yield strength 310 MPa, UTS 620 MPa, elongation 48%.", "subsections": []},
                ],
                "tables": [],
                "predata": ["1. Abstract\n316L austenitic stainless steel", "2. Results\nUTS 620 MPa"],
            }
            (in_dir / "sample_steel.json").write_text(json.dumps(sample_json), encoding="utf-8")

            def main_agent(_payload):
                return {"records": [_valid_base_record()]}

            def principle_agent(payload):
                entry = dict(payload["base_record"])
                entry["research_principles"] = [{"claim": "Annealing improves ductility.", "claim_type": "author_explicit"}]
                return {"complete_entry": entry}

            def image_agent(_payload):
                return {"figure_ids": []}

            def verify_agent(_payload):
                return {"status": "qualified", "summary": "Verified.", "issues": []}

            summaries = run_directory(
                callbacks={
                    "main_agent": main_agent,
                    "principle_analyst": principle_agent,
                    "image_analyst": image_agent,
                    "source_verifier": verify_agent,
                },
                input_dir=in_dir,
                database_dir=db_dir,
                xml_converter_script=None,
                show_progress=False,
            )

            self.assertEqual(summaries[0]["status"], "completed")
            self.assertEqual(summaries[0]["record_status_counts"], {"qualified": 1})

            # No DOI was supplied by this JSON source, even though the G1 stub returned one.
            row = json.loads(Path(summaries[0]["output_path"]).read_text(encoding="utf-8"))
            self.assertEqual(row["article_id"], "sample_steel")
            self.assertIsNone(row["doi"])


if __name__ == "__main__":
    unittest.main()
