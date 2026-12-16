"""Tests for v2.1 zero-manual-numbers LaTeX pipeline, new telemetry ingestion, and Shobdo-Bench v2.0 docs."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from tests._helpers import EM_DASH, REPO_ROOT

PAPER_DIR = REPO_ROOT / "paper"
_MACRO_DEF_RE = re.compile(r"\\newcommand\{\\(Shobdo[A-Za-z0-9]+)\}\{([^}]*)\}")
_BAD_MACRO_VAL_RE = re.compile(r"(?:n/a|\bpending\b|\bnan\b|\bundefined\b)", re.IGNORECASE)
REQUIRED_NEW_MACROS = (
    "ShobdoReadWildCamCer", "ShobdoReadTessWildCamCer", "ShobdoWaveCReadBypassPct", "ShobdoWaveCReadAmortMs",
    "ShobdoChainOptTau", "ShobdoChainOptMaxEdit", "ShobdoChainSubakRecovery", "ShobdoChainFleursRecovery",
    "ShobdoChainPrintRecovery", "ShobdoChainSynthRecovery", "ShobdoInterpVoiceDspDb", "ShobdoInterpSenseAlpha",
    "ShobdoInterpSenseRTwo", "ShobdoTotalBundleMb", "ShobdoQuantPermP", "ShobdoQuantMeanDriftPp", "ShobdoRedTeamCategories",
)


class TestPaperLatexV2(unittest.TestCase):
    def test_ingest_loads_backward_compat_and_v2_telemetry_keys(self) -> None:
        from scripts.reporting.ingest import load_unified_telemetry
        uni = load_unified_telemetry(REPO_ROOT)
        for k in ("voice", "sense", "rambler_eval", "voice_v2", "sense_v2", "ear_v1", "read_v1", "edge_quant", "inside", "wave_c", "generated_utc"):
            self.assertIn(k, uni)
        for k in ("chain_calibration", "interp_deep", "statistical_audit", "redteam_audit", "live_showcase"):
            self.assertTrue(isinstance(uni.get(k), dict) and uni[k], k)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "results" / "telemetry"
            tdir.mkdir(parents=True)
            (tdir / "bench_v2.json").write_text(json.dumps({"schema_version": 2, "suite": "v2", "axes": []}), encoding="utf-8")
            self.assertEqual(load_unified_telemetry(Path(tmp))["bench_v2"]["schema_version"], 2)

    def test_all_new_macros_generated_non_pending_and_match_live_telemetry(self) -> None:
        macros_path = PAPER_DIR / "generated" / "macros.tex"
        self.assertTrue(macros_path.is_file())
        defined = dict(_MACRO_DEF_RE.findall(macros_path.read_text(encoding="ascii")))
        for name in REQUIRED_NEW_MACROS:
            val = defined[name].strip()
            self.assertTrue(val and _BAD_MACRO_VAL_RE.search(val) is None, name)
        tdir = REPO_ROOT / "results" / "telemetry"
        read_j, wc_j, ch_j, in_j, st_j, rt_j = (json.loads((tdir / f).read_text(encoding="utf-8")) for f in (
            "read_v1.json", "wave_c_release_eval.json", "chain_calibration_v1.json", "interp_deep_v1.json", "statistical_audit_v1.json", "redteam_audit_v1.json"))
        wc_pr = wc_j["cross_modal_read_to_sense"]["printed_multifont"]
        sub_o = ch_j["modalities"]["ear_to_sense"]["splits"]["subakko_bd_test"]["optimal_guard"]
        prt_o = ch_j["modalities"]["read_to_sense"]["splits"]["printed_multifont"]["optimal_guard"]
        voice_dr = max(float(m["weight_profile_summary"]["max_dynamic_range_db"]) for m in in_j["onnx_graph_and_weight_audit"]["models"].values() if m.get("family") == "voice")
        s2_s = st_j["scaling_laws"]["sense_v2_looped_encoder_depth"]["banglatlit_cer_power_law"]
        qp = st_j["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]
        self.assertEqual(
            (defined["ShobdoReadWildCamCer"], defined["ShobdoReadTessWildCamCer"], defined["ShobdoWaveCReadBypassPct"], defined["ShobdoWaveCReadAmortMs"],
             defined["ShobdoChainOptTau"], defined["ShobdoChainOptMaxEdit"], defined["ShobdoChainSubakRecovery"], defined["ShobdoChainPrintRecovery"],
             defined["ShobdoInterpVoiceDspDb"], defined["ShobdoTotalBundleMb"], defined["ShobdoInterpSenseAlpha"], defined["ShobdoInterpSenseRTwo"],
             defined["ShobdoQuantPermP"], defined["ShobdoRedTeamCategories"]),
            (f"{read_j['benchmarks_int8']['wild_camera_printed']['cer_pct']:.2f}\\%", f"{read_j['tesseract_ben_baseline']['wild_camera_printed']['cer_pct']:.2f}\\%",
             f"{wc_pr['bypass_rate_pct']:.2f}\\%", f"{wc_pr['total_ms_per_line']:.2f} ms", f"{sub_o['conf_threshold']:.2f}", f"{sub_o['max_edit_ratio']:.2f}",
             f"{sub_o['delta_cer_vs_unconditional_pct']:.2f} pp", f"{prt_o['delta_cer_vs_unconditional_pct']:.2f} pp", f"{voice_dr:.1f} dB",
             f"{in_j['onnx_graph_and_weight_audit']['gates']['total_suite_mb']:.2f} MB", f"{s2_s['exponent_alpha']:.3f}", f"{s2_s['r_squared_loglog']:.4f}",
             f"{qp['p_value']:.4f}", str(rt_j["categories_total"])),
        )

    def test_wild_camera_printed_row_in_tab_ear_read_tex(self) -> None:
        content = (PAPER_DIR / "generated" / "tables" / "tab_ear_read.tex").read_text(encoding="ascii")
        rj = json.loads((REPO_ROOT / "results" / "telemetry" / "read_v1.json").read_text(encoding="utf-8"))
        wc = rj["benchmarks_int8"]["wild_camera_printed"]
        self.assertIn("Read OCR on Wild Camera Print", content)
        self.assertIn(f"Read OCR on Wild Camera Print & {wc['cer_pct']:.2f}\\% & {wc['exact_pct']:.2f}\\% exact & {rj['onnx_export']['total_mb']:.2f} MB \\\\", content)

    def test_paper_sources_pure_ascii_linter_clean_and_v21_content(self) -> None:
        from scripts.reporting.renderers.latex import lint_paper_sections
        sections = sorted((PAPER_DIR / "sections").glob("*.tex"))
        self.assertTrue(lint_paper_sections(sections) == [] and lint_paper_sections([PAPER_DIR / "shobdo_paper.tex", *sections]) == [])
        for p in sorted(PAPER_DIR.rglob("*.tex")):
            self.assertNotIn(EM_DASH, p.read_bytes().decode("ascii"))
        main_tex, sec05, sec06 = ((PAPER_DIR / r).read_text(encoding="ascii") for r in ("shobdo_paper.tex", "sections/05_ear_read.tex", "sections/06_bench_interp.tex"))
        for tok in ("Shobdo Read v2.3", "Shobdo-Bench v2.0", "\\ShobdoReadWildCamCer{}", "\\ShobdoReadTessWildCamCer{}", "\\ShobdoRedTeamCategories{}"):
            self.assertIn(tok, main_tex)
        for tok in ("Shobdo Read v2.3", "\\ShobdoReadWildCamCer{}", "\\ShobdoReadTessWildCamCer{}", "\\ShobdoWaveCReadBypassPct{}", "\\ShobdoWaveCReadAmortMs{}"):
            self.assertIn(tok, sec05)
        for tok in ("Shobdo-Bench v2.0", "\\ShobdoWaveCReadBypassPct{}", "\\ShobdoWaveCReadAmortMs{}", "\\ShobdoChainSubakRecovery{}",
                    "\\ShobdoChainPrintRecovery{}", "\\ShobdoInterpVoiceDspDb{}", "\\ShobdoInterpSenseAlpha{}", "\\ShobdoInterpSenseRTwo{}",
                    "\\ShobdoTotalBundleMb{}", "\\ShobdoQuantPermP{}", "\\ShobdoRedTeamCategories{}", "eval/redteam\\_suite.py", "shobdo doctor"):
            self.assertIn(tok, sec06)
        for stale in ("180 of 200", "57.07 ms/line", "0.5352"):
            self.assertNotIn(stale, sec06)

    def test_reporting_cli_paper_check_passes(self) -> None:
        res = subprocess.run([sys.executable, "-m", "scripts.reporting.cli", "--target", "paper", "--check"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

    def test_shobdo_bench_v2_doc_complete_and_zero_em_dash(self) -> None:
        txt = (REPO_ROOT / "docs" / "SHOBDO_BENCH.md").read_text(encoding="utf-8")
        self.assertNotIn(EM_DASH, txt)
        for needle in ("Shobdo-Bench v2.0", "--suite v1", "--suite v2", "cross_modal_calibration", "deep_mechanistic_and_scaling",
                       "EXP-CHAIN-001", "EXP-INTERP-001", "137.1 dB", "alpha = 1.729", "eval/redteam_suite.py", "shobdo doctor", "shobdo bench", "shobdo demo"):
            self.assertIn(needle, txt)


if __name__ == "__main__":
    unittest.main()
