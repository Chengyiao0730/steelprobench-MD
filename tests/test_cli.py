"""Offline regression tests for extraction CLI exit codes and summaries."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import run_extraction


class ExitCodeTests(unittest.TestCase):
    def run_cli(self, *args: str) -> tuple[int, str]:
        output = io.StringIO()
        with (
            patch.object(run_extraction, "load_dotenv_if_present"),
            patch.object(run_extraction, "build_agent_callbacks", return_value={}),
            redirect_stdout(output),
        ):
            code = run_extraction.main(["--no-progress", *args])
        return code, output.getvalue()

    def test_failure_or_partial_preserves_summary_and_fails_batch(self) -> None:
        for statuses in (["failed"] * 6, ["completed", "failed"], ["completed", "partial"]):
            with self.subTest(statuses=statuses):
                summaries = [{"status": status} for status in statuses]
                with patch.object(run_extraction, "run_directory", return_value=summaries):
                    code, text = self.run_cli()
                self.assertEqual(code, 1)
                self.assertIn(f"Total articles processed: {len(statuses)}", text)
                for status in set(statuses):
                    self.assertIn(f"- {status}: {statuses.count(status)}", text)

    def test_review_and_screening_are_normal_outcomes(self) -> None:
        summaries = [
            {"status": "completed"},
            {"status": "manual_review"},
            {"status": "screened_out_non_metal"},
            {"status": "screened_out_non_steel"},
            {"status": "screened_out_no_valid_steel_records"},
        ]
        with patch.object(run_extraction, "run_directory", return_value=summaries):
            code, text = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("- manual_review: 1", text)

    def test_missing_results_or_status_do_not_report_success(self) -> None:
        for summaries in ([], [{}], [{"status": "completed"}, {"status": None}]):
            with self.subTest(summaries=summaries):
                with patch.object(run_extraction, "run_directory", return_value=summaries):
                    code, _ = self.run_cli()
                self.assertEqual(code, 1)

    def test_parse_failure_and_skipped_failed_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp) / "inputs"
            inputs.mkdir()
            (inputs / "bad.json").write_text("{", encoding="utf-8")
            args = ("--json-input", "--input-dir", str(inputs), "--database-dir", str(Path(tmp) / "db"))
            code, text = self.run_cli(*args)
            self.assertEqual(code, 1)
            self.assertIn("- failed: 1", text)
            code, text = self.run_cli(*args, "--failed-article-policy", "skip")
            self.assertEqual(code, 1)
            self.assertIn("skipped_failed_checkpoint", text)
            self.assertIn("- failed: 1", text)


if __name__ == "__main__":
    unittest.main()
