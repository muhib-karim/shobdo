"""Unit tests for Karpathy AutoResearch ledger validation, keep/discard rules, and zero-drift Markdown rendering."""

from __future__ import annotations

from pathlib import Path
import unittest

from scripts.autoresearch_ledger import (
    DEFAULT_DOC,
    DEFAULT_TSV,
    ExperimentRow,
    decide_keep_or_discard,
    load_results,
    render_markdown,
)


class TestAutoResearchLedger(unittest.TestCase):
    def test_committed_ledger_and_markdown_are_in_sync(self) -> None:
        rows = load_results(DEFAULT_TSV)
        self.assertGreaterEqual(len(rows), 4)
        self.assertTrue(DEFAULT_DOC.is_file())
        self.assertEqual(DEFAULT_DOC.read_text(encoding="utf-8"), render_markdown(rows))

    def test_keep_discard_rules_enforce_improvement_and_gates(self) -> None:
        from scripts.autoresearch_ledger import best_by_track

        rows = load_results(DEFAULT_TSV)
        ear_best = best_by_track(rows)["ear"].primary_val
        self.assertEqual(decide_keep_or_discard(rows, "ear", round(ear_best - 1.5, 2), gates_passed=True), "KEEP")
        self.assertEqual(decide_keep_or_discard(rows, "ear", round(ear_best + 5.0, 2), gates_passed=True), "DISCARD")
        self.assertEqual(decide_keep_or_discard(rows, "ear", 1.0, gates_passed=False), "DISCARD")
        self.assertEqual(decide_keep_or_discard(rows, "new_track", 5.0, gates_passed=True), "KEEP")

    def test_program_md_exists_and_documents_invariants(self) -> None:
        prog = Path(__file__).resolve().parents[1] / "autoresearch" / "program.md"
        txt = prog.read_text(encoding="utf-8")
        self.assertIn("Zero Fabricated Metrics", txt)
        self.assertIn("Zero Colab Idle Burn", txt)
        self.assertIn("ConvInteger", txt)


if __name__ == "__main__":
    unittest.main()
