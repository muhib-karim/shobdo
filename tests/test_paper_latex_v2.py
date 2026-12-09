"""Tests for v2.1 zero-manual-numbers LaTeX pipeline, new telemetry ingestion, and Shobdo-Bench v2.0 docs."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_MACRO_DEF_RE = re.compile(r"\\newcommand\{\\(Shobdo[A-Za-z0-9]+)\}\{([^}]*)\}")
_BAD_MACRO_VAL_RE = re.compile(r"(?:n/a|\bpending\b|\bnan\b|\bundefined\b)", re.IGNORECASE)

REQUIRED_NEW_MACROS: tuple[str, ...] = (
    "ShobdoReadWildCamCer",
    "ShobdoReadTessWildCamCer",
    "ShobdoWaveCReadBypassPct",
    "ShobdoWaveCReadAmortMs",
    "ShobdoChainOptTau",
    "ShobdoChainOptMaxEdit",
    "ShobdoChainSubakRecovery",
    "ShobdoChainFleursRecovery",
    "ShobdoChainPrintRecovery",
    "ShobdoChainSynthRecovery",
    "ShobdoInterpVoiceDspDb",
    "ShobdoInterpSenseAlpha",
    "ShobdoInterpSenseRTwo",
    "ShobdoTotalBundleMb",
    "ShobdoQuantPermP",
    "ShobdoQuantMeanDriftPp",
    "ShobdoRedTeamCategories",
)


class TestPaperLatexV2(unittest.TestCase):
    def test_ingest_loads_backward_compat_and_v2_telemetry_keys(self) -> None:
        from scripts.reporting.ingest import load_unified_telemetry

        uni = load_unified_telemetry(REPO_ROOT)
        for legacy_key in (
            "voice",
            "sense",
            "rambler_eval",
            "voice_v2",
            "sense_v2",
            "ear_v1",
            "read_v1",
            "edge_quant",
            "inside",
            "wave_c",
            "generated_utc",
        ):
            self.assertIn(legacy_key, uni, f"Backward-compatible key missing: {legacy_key}")

        for new_key in (
            "chain_calibration",
            "interp_deep",
            "statistical_audit",
            "redteam_audit",
            "live_showcase",
        ):
            self.assertIn(new_key, uni, f"New live telemetry key missing: {new_key}")
            self.assertIsInstance(uni[new_key], dict)
            self.assertTrue(uni[new_key], f"Expected non-empty payload for {new_key}")

        # Verify optional bench_v2.json is loaded when present
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            tdir = tmp_root / "results" / "telemetry"
            tdir.mkdir(parents=True)
            (tdir / "bench_v2.json").write_text(
                json.dumps({"schema_version": 2, "suite": "v2", "axes": []}),
                encoding="utf-8",
            )
            tmp_uni = load_unified_telemetry(tmp_root)
            self.assertIn("bench_v2", tmp_uni)
            self.assertEqual(tmp_uni["bench_v2"]["schema_version"], 2)

    def test_all_new_macros_generated_non_pending_and_match_live_telemetry(self) -> None:
        macros_path = PAPER_DIR / "generated" / "macros.tex"
        self.assertTrue(macros_path.is_file(), f"Missing {macros_path}")
        macros_text = macros_path.read_text(encoding="ascii")
        defined = dict(_MACRO_DEF_RE.findall(macros_text))

        for name in REQUIRED_NEW_MACROS:
            self.assertIn(name, defined, f"Missing generated macro \\{name}")
            val = defined[name].strip()
            self.assertTrue(val, f"Macro \\{name} must be non-empty")
            self.assertIsNone(
                _BAD_MACRO_VAL_RE.search(val),
                f"Macro \\{name} resolved to placeholder value {val!r}",
            )

        # Cross-check live JSON telemetry verbatim (zero hardcoded drift)
        tdir = REPO_ROOT / "results" / "telemetry"
        read_json = json.loads((tdir / "read_v1.json").read_text(encoding="utf-8"))
        wc_json = json.loads((tdir / "wave_c_release_eval.json").read_text(encoding="utf-8"))
        chain_json = json.loads((tdir / "chain_calibration_v1.json").read_text(encoding="utf-8"))
        interp_json = json.loads((tdir / "interp_deep_v1.json").read_text(encoding="utf-8"))
        stat_json = json.loads((tdir / "statistical_audit_v1.json").read_text(encoding="utf-8"))
        rt_json = json.loads((tdir / "redteam_audit_v1.json").read_text(encoding="utf-8"))

        self.assertEqual(
            defined["ShobdoReadWildCamCer"],
            f"{read_json['benchmarks_int8']['wild_camera_printed']['cer_pct']:.2f}\\%",
        )
        self.assertEqual(
            defined["ShobdoReadTessWildCamCer"],
            f"{read_json['tesseract_ben_baseline']['wild_camera_printed']['cer_pct']:.2f}\\%",
        )
        wc_print = wc_json["cross_modal_read_to_sense"]["printed_multifont"]
        self.assertEqual(defined["ShobdoWaveCReadBypassPct"], f"{wc_print['bypass_rate_pct']:.2f}\\%")
        self.assertEqual(defined["ShobdoWaveCReadAmortMs"], f"{wc_print['total_ms_per_line']:.2f} ms")

        subak_opt = chain_json["modalities"]["ear_to_sense"]["splits"]["subakko_bd_test"]["optimal_guard"]
        print_opt = chain_json["modalities"]["read_to_sense"]["splits"]["printed_multifont"]["optimal_guard"]
        self.assertEqual(defined["ShobdoChainOptTau"], f"{subak_opt['conf_threshold']:.2f}")
        self.assertEqual(defined["ShobdoChainOptMaxEdit"], f"{subak_opt['max_edit_ratio']:.2f}")
        self.assertEqual(
            defined["ShobdoChainSubakRecovery"],
            f"{subak_opt['delta_cer_vs_unconditional_pct']:.2f} pp",
        )
        self.assertEqual(
            defined["ShobdoChainPrintRecovery"],
            f"{print_opt['delta_cer_vs_unconditional_pct']:.2f} pp",
        )

        voice_dr = max(
            float(m["weight_profile_summary"]["max_dynamic_range_db"])
            for m in interp_json["onnx_graph_and_weight_audit"]["models"].values()
            if m.get("family") == "voice"
        )
        self.assertEqual(defined["ShobdoInterpVoiceDspDb"], f"{voice_dr:.1f} dB")
        self.assertEqual(
            defined["ShobdoTotalBundleMb"],
            f"{interp_json['onnx_graph_and_weight_audit']['gates']['total_suite_mb']:.2f} MB",
        )
        s2_scale = stat_json["scaling_laws"]["sense_v2_looped_encoder_depth"]["banglatlit_cer_power_law"]
        self.assertEqual(defined["ShobdoInterpSenseAlpha"], f"{s2_scale['exponent_alpha']:.3f}")
        self.assertEqual(defined["ShobdoInterpSenseRTwo"], f"{s2_scale['r_squared_loglog']:.4f}")
        quant_perm = stat_json["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]
        self.assertEqual(defined["ShobdoQuantPermP"], f"{quant_perm['p_value']:.4f}")
        self.assertEqual(defined["ShobdoRedTeamCategories"], str(rt_json["categories_total"]))

    def test_wild_camera_printed_row_in_tab_ear_read_tex(self) -> None:
        tab_path = PAPER_DIR / "generated" / "tables" / "tab_ear_read.tex"
        self.assertTrue(tab_path.is_file(), f"Missing {tab_path}")
        content = tab_path.read_text(encoding="ascii")
        self.assertIn("Read OCR on Wild Camera Print", content)

        read_json = json.loads((REPO_ROOT / "results" / "telemetry" / "read_v1.json").read_text(encoding="utf-8"))
        wc = read_json["benchmarks_int8"]["wild_camera_printed"]
        expected_row = (
            f"Read OCR on Wild Camera Print & {wc['cer_pct']:.2f}\\% & "
            f"{wc['exact_pct']:.2f}\\% exact & {read_json['onnx_export']['total_mb']:.2f} MB \\\\"
        )
        self.assertIn(expected_row, content)

    def test_paper_sources_pure_ascii_linter_clean_and_v21_content(self) -> None:
        from scripts.reporting.renderers.latex import lint_paper_sections

        sections = sorted((PAPER_DIR / "sections").glob("*.tex"))
        authored = [PAPER_DIR / "shobdo_paper.tex", *sections]
        self.assertEqual(lint_paper_sections(sections), [])
        self.assertEqual(lint_paper_sections(authored), [])

        for tex_path in sorted(PAPER_DIR.rglob("*.tex")):
            raw = tex_path.read_bytes()
            try:
                decoded = raw.decode("ascii")
            except UnicodeDecodeError as exc:
                self.fail(f"Non-ASCII byte found in {tex_path.relative_to(REPO_ROOT)}: {exc}")
            self.assertNotIn("\u2014", decoded, f"Em-dash found in {tex_path}")

        main_tex = (PAPER_DIR / "shobdo_paper.tex").read_text(encoding="ascii")
        sec05 = (PAPER_DIR / "sections" / "05_ear_read.tex").read_text(encoding="ascii")
        sec06 = (PAPER_DIR / "sections" / "06_bench_interp.tex").read_text(encoding="ascii")

        self.assertIn("Shobdo Read v2.2", main_tex)
        self.assertIn("Shobdo-Bench v2.0", main_tex)
        self.assertIn("\\ShobdoReadWildCamCer{}", main_tex)
        self.assertIn("\\ShobdoReadTessWildCamCer{}", main_tex)
        self.assertIn("\\ShobdoRedTeamCategories{}", main_tex)

        self.assertIn("Shobdo Read v2.2", sec05)
        self.assertIn("\\ShobdoReadWildCamCer{}", sec05)
        self.assertIn("\\ShobdoReadTessWildCamCer{}", sec05)
        self.assertIn("\\ShobdoWaveCReadBypassPct{}", sec05)
        self.assertIn("\\ShobdoWaveCReadAmortMs{}", sec05)

        self.assertIn("Shobdo-Bench v2.0", sec06)
        self.assertIn("\\ShobdoWaveCReadBypassPct{}", sec06)
        self.assertIn("\\ShobdoWaveCReadAmortMs{}", sec06)
        self.assertIn("\\ShobdoChainSubakRecovery{}", sec06)
        self.assertIn("\\ShobdoChainPrintRecovery{}", sec06)
        self.assertIn("\\ShobdoInterpVoiceDspDb{}", sec06)
        self.assertIn("\\ShobdoInterpSenseAlpha{}", sec06)
        self.assertIn("\\ShobdoInterpSenseRTwo{}", sec06)
        self.assertIn("\\ShobdoTotalBundleMb{}", sec06)
        self.assertIn("\\ShobdoQuantPermP{}", sec06)
        self.assertIn("\\ShobdoRedTeamCategories{}", sec06)
        self.assertIn("eval/redteam\\_suite.py", sec06)
        self.assertIn("shobdo doctor", sec06)

        # Ensure stale Wave C and statistical audit numbers are removed
        self.assertNotIn("180 of 200", sec06)
        self.assertNotIn("57.07 ms/line", sec06)
        self.assertNotIn("0.5352", sec06)

    def test_reporting_cli_paper_check_passes(self) -> None:
        res = subprocess.run(
            [sys.executable, "-m", "scripts.reporting.cli", "--target", "paper", "--check"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

    def test_shobdo_bench_v2_doc_complete_and_zero_em_dash(self) -> None:
        doc_path = REPO_ROOT / "docs" / "SHOBDO_BENCH.md"
        txt = doc_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", txt, "Found forbidden em-dash in docs/SHOBDO_BENCH.md")
        for needle in (
            "Shobdo-Bench v2.0",
            "--suite v1",
            "--suite v2",
            "cross_modal_calibration",
            "deep_mechanistic_and_scaling",
            "EXP-CHAIN-001",
            "EXP-INTERP-001",
            "137.1 dB",
            "alpha = 1.729",
            "eval/redteam_suite.py",
            "shobdo doctor",
            "shobdo bench",
            "shobdo demo",
        ):
            self.assertIn(needle, txt, f"docs/SHOBDO_BENCH.md missing {needle!r}")


if __name__ == "__main__":
    unittest.main()
