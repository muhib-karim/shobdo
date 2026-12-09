"""Contract unit tests for Wave C release evaluation (scripts/colab_wave_c_eval_release.py)
and Sense v2.1 Karpathy AutoResearch runner (scripts/autoresearch_sense_v21.py).
"""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
import py_compile
import random
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WAVE_C_SCRIPT = REPO_ROOT / "scripts" / "colab_wave_c_eval_release.py"
SENSE_V21_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_sense_v21.py"
INTRA_REPO_ROOTS = frozenset({
    "shobdo",
    "shobdo_voice",
    "shobdo_sense",
    "shobdo_ear",
    "shobdo_read",
    "shobdo_norm",
    "shobdo_interp",
    "scripts",
    "bench",
})


def _resolve_module_file(module_name: str) -> Path | None:
    rel = Path(*module_name.split("."))
    py_file = REPO_ROOT / f"{rel}.py"
    if py_file.is_file():
        return py_file
    pkg_init = REPO_ROOT / rel / "__init__.py"
    if pkg_init.is_file():
        return pkg_init
    return None


def _ast_defined_symbols(py_path: Path) -> set[str]:
    """Collect module-level functions, classes, assignments, and re-exported imports from AST."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    syms: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            syms.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    syms.add(tgt.id)
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            syms.add(elt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            syms.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                syms.add(alias.asname or alias.name)
        elif isinstance(node, ast.Try):
            for branch in (*node.body, *node.orelse, *node.finalbody, *(h.body[i] for h in node.handlers for i in range(len(h.body)))):
                if isinstance(branch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    syms.add(branch.name)
                elif isinstance(branch, ast.Assign):
                    for tgt in branch.targets:
                        if isinstance(tgt, ast.Name):
                            syms.add(tgt.id)
                elif isinstance(branch, ast.ImportFrom):
                    for alias in branch.names:
                        syms.add(alias.asname or alias.name)
    return syms


def _make_sample_wave_c_and_sense_payloads():
    from scripts.autoresearch_sense_v21 import EXPERIMENTS, build_sense_v21_payload
    from scripts.colab_wave_c_eval_release import build_wave_c_payload

    rambler_greedy = {
        "dataset": "Rambler-Bangla tests/dictation/bangla_eval.jsonl (strict zero-shot held-out)",
        "n": 158,
        "n_bn": 80,
        "n_mixed": 78,
        "beam_size": 1,
        "before_cer_pct": 4.0,
        "before_wer_pct": 15.98,
        "before_exact_pct": 12.0,
        "before_chrf2": 88.1,
        "after_cer_pct": 2.65,
        "after_wer_pct": 8.92,
        "after_exact_pct": 56.3,
        "after_chrf2": 93.7,
        "elapsed_s": 11.4,
        "mean_latency_ms": 72.15,
        "examples": [],
    }
    rambler_beam4 = {
        **rambler_greedy,
        "beam_size": 4,
        "after_cer_pct": 2.31,
        "after_wer_pct": 7.85,
        "after_exact_pct": 60.1,
        "after_chrf2": 94.4,
        "elapsed_s": 18.2,
        "mean_latency_ms": 115.19,
    }
    blocklist_audit = {
        "blocklist_path": str(REPO_ROOT / "eval" / "frozen_blocklist.json"),
        "blocklist_present": True,
        "blocklist_schema_version": 1,
        "blocklist_hashes": 353,
        "eval_rows_checked": 158,
        "eval_rows_protected_by_blocklist": 158,
        "train_overlap_violations": 0,
        "telemetry_leakage_violations": 0,
        "zero_overlap_verified": True,
    }
    ear_to_sense = {
        "subakko_bd_test": {
            "before": {"n": 150, "cer_pct": 24.5, "wer_pct": 52.1, "exact_pct": 8.0, "chrf2": 66.2},
            "after_sense_fix": {"n": 150, "cer_pct": 19.2, "wer_pct": 43.4, "exact_pct": 14.0, "chrf2": 72.8},
            "delta_cer_pct": -5.3,
            "delta_wer_pct": -8.7,
            "route_mode_counts": {"<fix>": 144, "<mix>": 6},
            "ear_ms_per_utt": 98.4,
            "sense_ms_per_utt": 84.2,
            "combined_ms_per_utt": 182.6,
            "ear_rtf": 0.024,
            "combined_rtf": 0.045,
            "total_audio_s": 612.0,
            "examples": [],
        },
        "fleurs_bn_test": {
            "before": {"n": 150, "cer_pct": 38.4, "wer_pct": 71.2, "exact_pct": 2.0, "chrf2": 54.0},
            "after_sense_fix": {"n": 150, "cer_pct": 33.1, "wer_pct": 63.8, "exact_pct": 5.3, "chrf2": 59.6},
            "delta_cer_pct": -5.3,
            "delta_wer_pct": -7.4,
            "route_mode_counts": {"<fix>": 148, "<mix>": 2},
            "ear_ms_per_utt": 132.0,
            "sense_ms_per_utt": 95.0,
            "combined_ms_per_utt": 227.0,
            "ear_rtf": 0.025,
            "combined_rtf": 0.043,
            "total_audio_s": 790.0,
            "examples": [],
        },
    }
    read_to_sense = {
        "printed_multifont": {
            "before": {"n": 200, "cer_pct": 2.56, "wer_pct": 9.4, "exact_pct": 66.5, "chrf2": 95.1},
            "after_sense_fix": {"n": 200, "cer_pct": 1.84, "wer_pct": 6.8, "exact_pct": 74.0, "chrf2": 96.8},
            "delta_cer_pct": -0.72,
            "delta_wer_pct": -2.6,
            "conf_threshold": 0.92,
            "mean_conf": 0.9412,
            "routed_count": 46,
            "bypassed_count": 154,
            "bypass_rate_pct": 77.0,
            "read_ms_per_line": 10.1,
            "sense_ms_per_routed_line": 68.0,
            "total_ms_per_line": 25.74,
            "examples": [],
        },
        "bengali_ocr_synthetic_test": {
            "before": {"n": 200, "cer_pct": 4.28, "wer_pct": 12.6, "exact_pct": 76.5, "chrf2": 93.2},
            "after_sense_fix": {"n": 200, "cer_pct": 3.12, "wer_pct": 9.4, "exact_pct": 81.5, "chrf2": 95.0},
            "delta_cer_pct": -1.16,
            "delta_wer_pct": -3.2,
            "conf_threshold": 0.92,
            "mean_conf": 0.9288,
            "routed_count": 58,
            "bypassed_count": 142,
            "bypass_rate_pct": 71.0,
            "read_ms_per_line": 4.4,
            "sense_ms_per_routed_line": 62.5,
            "total_ms_per_line": 22.52,
            "examples": [],
        },
    }
    four_modality = {
        "onnx_audit": {
            "files": {
                "shobdo-voice-v2-lite-int8.onnx": {"size_bytes": 9_130_998, "size_mb": 9.13, "under_30mb": True, "op_count": 210, "conv_integer_count": 0, "matmul_nbits_count": 0, "sgm_node_count": 0},
                "shobdo-voice-v2-pro-int8.onnx": {"size_bytes": 9_947_394, "size_mb": 9.95, "under_30mb": True, "op_count": 260, "conv_integer_count": 0, "matmul_nbits_count": 0, "sgm_node_count": 0},
                "shobdo-sense-encoder-int8.onnx": {"size_bytes": 20_430_574, "size_mb": 20.43, "under_30mb": True, "op_count": 620, "conv_integer_count": 0, "matmul_nbits_count": 0, "sgm_node_count": 0},
                "shobdo-sense-decoder-int8.onnx": {"size_bytes": 26_942_646, "size_mb": 26.94, "under_30mb": True, "op_count": 780, "conv_integer_count": 0, "matmul_nbits_count": 0, "sgm_node_count": 0},
                "shobdo-ear-fc22-int8.onnx": {"size_bytes": 23_907_912, "size_mb": 23.91, "under_30mb": True, "op_count": 3249, "conv_integer_count": 0, "matmul_nbits_count": 0, "sgm_node_count": 0},
                "shobdo-read-det-int8.onnx": {"size_bytes": 1_505_779, "size_mb": 1.51, "under_30mb": True, "op_count": 120, "conv_integer_count": 0, "matmul_nbits_count": 0, "sgm_node_count": 0},
                "shobdo-read-rec-int8.onnx": {"size_bytes": 4_688_971, "size_mb": 4.69, "under_30mb": True, "op_count": 240, "conv_integer_count": 0, "matmul_nbits_count": 0, "sgm_node_count": 0},
            },
            "file_count": 7,
            "max_file_bytes": 26_942_646,
            "max_file_mb": 26.94,
            "all_files_under_30mb": True,
            "total_conv_integer": 0,
            "zero_conv_integer": True,
        },
        "voice": {
            "voice_v2_lite": {"file": "shobdo-voice-v2-lite-int8.onnx", "size_mb": 9.13, "cpu_1t_rtf_x": 43.7, "smoke_ok": True},
            "voice_v2_pro": {"file": "shobdo-voice-v2-pro-int8.onnx", "size_mb": 9.95, "cpu_1t_rtf_x": 29.7, "smoke_ok": True},
        },
        "sense": {"encoder_mb": 20.43, "decoder_mb": 26.94, "total_mb": 47.37, "cpu_1t_tokens_per_sec": 74.2, "smoke_ok": True},
        "ear": {"size_mb": 23.91, "cpu_1t_chunk_320ms_ms": 8.26, "cpu_1t_rtf": 0.0258, "smoke_ok": True},
        "read": {"det_mb": 1.51, "rec_mb": 4.69, "total_mb": 6.19, "cpu_1t_page_10lines_total_ms": 141.8, "smoke_ok": True},
        "gates": {"all_files_under_30mb": True, "zero_conv_integer": True, "all_four_modalities_smoke_ok": True},
    }
    wave_c = build_wave_c_payload(
        elapsed_s=142.5,
        models_dir="/content/shobdo/wave_c_eval/models",
        model_sources={"web_models_copied": [], "bundles_extracted": []},
        rambler_blocklist_audit=blocklist_audit,
        rambler_greedy=rambler_greedy,
        rambler_beam4=rambler_beam4,
        ear_to_sense=ear_to_sense,
        read_to_sense=read_to_sense,
        four_modality_smoke_latency=four_modality,
    )
    pol_summary = {
        "params": 45_257_734,
        "config": {"enc_layers": 6, "enc_loops": 4, "dec_layers": 8},
        "best_val_nll": 0.241,
        "soup_val_nll": 0.236,
        "benchmarks": {
            "banglatlit_bn": {"n": 800, "cer_pct": 3.42, "wer_pct": 11.2, "exact_pct": 54.0, "chrf2": 92.4, "bleu": 78.1},
            "code_mix": {"n": 700, "cer_pct": 3.1, "wer_pct": 9.8, "exact_pct": 58.0, "chrf2": 93.1, "bleu": 81.2},
            "asr_fix": {"n": 700, "cer_pct": 1.85, "wer_pct": 6.4, "exact_pct": 68.5, "chrf2": 96.1, "bleu": 88.4},
            "vashantor_dialect_bn": {
                "n": 1000,
                "cer_pct": 8.45,
                "wer_pct": 17.8,
                "exact_pct": 42.1,
                "chrf2": 84.6,
                "bleu": 67.2,
                "region_acc_pct": 91.4,
                "by_region": {
                    "Barishal": {"cer_pct": 8.1, "wer_pct": 16.4, "bleu": 68.0, "region_acc_pct": 92.0},
                    "Chittagong": {"cer_pct": 10.9, "wer_pct": 21.5, "bleu": 61.2, "region_acc_pct": 91.5},
                    "Mymensingh": {"cer_pct": 5.2, "wer_pct": 11.0, "bleu": 76.5, "region_acc_pct": 93.0},
                    "Noakhali": {"cer_pct": 9.8, "wer_pct": 19.6, "bleu": 64.1, "region_acc_pct": 90.5},
                    "Sylhet": {"cer_pct": 8.2, "wer_pct": 17.2, "bleu": 66.2, "region_acc_pct": 90.0},
                },
            },
        },
        "onnx_export": {"cpu_1t_tokens_per_sec": 74.2},
    }
    new_modes = {
        m: {"n": 200, "cer_pct": 2.4, "wer_pct": 6.8, "exact_pct": 71.0, "chrf2": 94.5, "bleu": 84.2}
        for m in ("<punct>", "<norm>", "<g2p>", "<roman>", "<en>", "<register>")
    }
    sense_v21 = build_sense_v21_payload(
        exp_cfg=EXPERIMENTS["EXP-SENSE-001"],
        gpu_name="NVIDIA L4",
        elapsed_s=2850.0,
        warm_started_from="/content/shobdo/sense_v2_work/run_polish_v2/final_soup.pt",
        ds_info={"totals": {"train": 240000, "validation": 5000, "test": 6000}, "leakage_violations": 0},
        pol_summary=pol_summary,
        new_mode_bench=new_modes,
        loop2_acc=89.6,
        loop2_per_reg={"Barishal": 90.5, "Chittagong": 90.0, "Mymensingh": 91.2, "Noakhali": 88.4, "Sylhet": 87.9},
        enc_bytes=20_430_574,
        dec_bytes=26_942_646,
        bundle_gate={"ok": True, "mode": "pure_int8", "files": 2, "total_bytes": 47_373_220, "total_mb": 47.37},
        loop_interp={"loop_cka_steps": [{"from_loop": 1, "to_loop": 2, "linear_cka": 0.88}]},
        rambler_eval=rambler_beam4,
        ledger_decision="KEEP",
    )
    return wave_c, rambler_beam4, sense_v21


class TestWaveCAndSenseV21Contract(unittest.TestCase):
    def test_scripts_compile_parse_no_emdash_and_cli_help(self) -> None:
        for script_p in (WAVE_C_SCRIPT, SENSE_V21_SCRIPT):
            self.assertTrue(script_p.is_file(), f"Missing script {script_p}")
            src = script_p.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", src, f"Raw em-dash found in {script_p}")
            ast.parse(src, filename=str(script_p))
            with tempfile.TemporaryDirectory() as tmp:
                py_compile.compile(str(script_p), cfile=str(Path(tmp) / f"{script_p.stem}.pyc"), doraise=True)
            res = subprocess.run([sys.executable, str(script_p), "--help"], cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"--help failed for {script_p}: {res.stderr}")

        # Verify clean import without /content permissions or optional ML deps
        import scripts.autoresearch_sense_v21 as s21
        import scripts.colab_wave_c_eval_release as wc

        self.assertTrue(callable(wc.main))
        self.assertTrue(callable(s21.main))

    def test_provenance_zero_violations(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast

        res = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(res["violations"], [], f"Provenance violations: {res['violations']}")

    def test_zero_missing_intra_repo_symbol_imports(self) -> None:
        missing: list[str] = []
        for script_p in (WAVE_C_SCRIPT, SENSE_V21_SCRIPT):
            tree = ast.parse(script_p.read_text(encoding="utf-8"), filename=str(script_p))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                top_pkg = node.module.split(".")[0]
                if top_pkg not in INTRA_REPO_ROOTS:
                    continue
                mod_file = _resolve_module_file(node.module)
                if mod_file is None:
                    missing.append(f"{script_p.name}:{node.lineno}: missing module {node.module}")
                    continue
                ast_syms = _ast_defined_symbols(mod_file)
                try:
                    mod_obj = importlib.import_module(node.module)
                except ImportError:
                    mod_obj = None
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    has_runtime = mod_obj is not None and hasattr(mod_obj, alias.name)
                    has_ast = alias.name in ast_syms
                    has_submod = _resolve_module_file(f"{node.module}.{alias.name}") is not None
                    if not (has_runtime or has_ast or has_submod):
                        missing.append(f"{script_p.name}:{node.lineno}: missing symbol {alias.name!r} in {node.module}")
        self.assertEqual(missing, [], f"Missing intra-repo imports:\n" + "\n".join(missing))

    def test_wave_c_and_sense_v21_schema_compatibility_with_axes_latex_and_web(self) -> None:
        from bench.axes import axis_04_sense, axis_06_s2s_chain, axis_07_i2s_chain
        from scripts.colab_wave_c_eval_release import validate_wave_c_payload
        from scripts.reporting.renderers.latex import build_edge_table_tex, build_macros_tex, build_sense_table_tex

        wave_c, rambler_beam4, sense_v21 = _make_sample_wave_c_and_sense_payloads()
        self.assertEqual(validate_wave_c_payload(wave_c, rambler_beam4), [])

        fake_telemetry = {
            "wave_c_release_eval.json": wave_c,
            "rambler_eval.json": rambler_beam4,
            "sense_v2.json": sense_v21,
            "ear_v1.json": {"onnx_export": {"size_mb": 23.91}, "cpu_1t_chunk_320ms_latency_ms": 8.26, "cpu_1t_rtf": 0.0261},
            "read_v1.json": {"onnx_export": {"total_mb": 6.19}, "cpu_1t_page_10lines_total_ms": 141.82},
            "voice_v2.json": {"voice_v2_verification": {"onnx_safe_int8_mb": 9.13, "cpu_1t_rtf": 43.7}},
        }

        def _fake_load(name: str):
            return fake_telemetry.get(name)

        with patch.object(axis_04_sense, "_load_telemetry", side_effect=_fake_load):
            a4 = axis_04_sense.run()
        self.assertEqual(a4["status"], "ok")
        self.assertTrue(a4["gates"]["zero_leakage"])
        self.assertTrue(a4["gates"]["loop2_region_acc_ge_80"])
        self.assertEqual(a4["metrics"]["rambler_zero_shot"]["before_wer_pct"], 15.98)
        self.assertEqual(a4["metrics"]["rambler_zero_shot"]["after_wer_pct"], 7.85)
        self.assertEqual(a4["metrics"]["rambler_zero_shot"]["after_cer_pct"], 2.31)
        self.assertTrue(all(a4["gates"]["beats_banglat5_regions"].values()))

        with patch.object(axis_06_s2s_chain, "_load_telemetry", side_effect=_fake_load):
            a6 = axis_06_s2s_chain.run()
        self.assertEqual(a6["status"], "ok")
        self.assertIn("subakko_bd_test", a6["metrics"]["cross_modal_ear_to_sense"])
        self.assertIn("fleurs_bn_test", a6["metrics"]["cross_modal_ear_to_sense"])

        with patch.object(axis_07_i2s_chain, "_load_telemetry", side_effect=_fake_load):
            a7 = axis_07_i2s_chain.run()
        self.assertEqual(a7["status"], "ok")
        self.assertIn("printed_multifont", a7["metrics"]["cross_modal_read_to_sense"])
        self.assertIn("bengali_ocr_synthetic_test", a7["metrics"]["cross_modal_read_to_sense"])

        # Verify LaTeX macros & tables render concrete numbers from Wave C + Sense v2.1 payloads
        unified = {
            "rambler_eval": rambler_beam4,
            "sense_v2": sense_v21,
            "wave_c": wave_c,
            "ear_v1": fake_telemetry["ear_v1.json"],
            "read_v1": fake_telemetry["read_v1.json"],
            "voice_v2": fake_telemetry["voice_v2.json"],
        }
        macros = build_macros_tex(unified)
        for macro_name, expected_val in (
            ("ShobdoSenseRamblerRawWer", "15.98\\%"),
            ("ShobdoSenseRamblerBeamWer", "7.85\\%"),
            ("ShobdoWaveCEarSenseBeforeWer", "52.10\\%"),
            ("ShobdoWaveCEarSenseAfterWer", "43.40\\%"),
            ("ShobdoWaveCReadSenseBeforeCer", "2.56\\%"),
            ("ShobdoWaveCReadSenseAfterCer", "1.84\\%"),
            ("ShobdoSenseVTwoLoopTwoRegAcc", "89.60\\%"),
        ):
            self.assertIn(f"\\newcommand{{\\{macro_name}}}{{{expected_val}}}", macros)

        sense_tbl = build_sense_table_tex(unified)
        for mode_lbl in ("Punctuation Restoration", "Text Normalization", "Register Conversion"):
            self.assertIn(mode_lbl, sense_tbl)
        edge_tbl = build_edge_table_tex(unified)
        self.assertIn("20.43 MB + 26.94 MB", edge_tbl)

        # Verify web/src/benchmarks.js required keys exist in emitted payload
        bjs = (REPO_ROOT / "web" / "src" / "benchmarks.js").read_text(encoding="utf-8")
        for key in ("cross_modal_ear_to_sense", "cross_modal_read_to_sense", "rambler_zero_shot_greedy", "rambler_zero_shot_beam4"):
            self.assertIn(key, bjs)
            self.assertIn(key, wave_c)
        for key in ("before_cer_pct", "before_wer_pct", "before_exact_pct", "before_chrf2", "after_cer_pct", "after_wer_pct", "after_exact_pct", "after_chrf2"):
            self.assertIn(key, rambler_beam4)

    def test_rambler_blocklist_integrity_and_bundle_precedence(self) -> None:
        from scripts.antileak_global import LeakageError
        from scripts.colab_wave_c_eval_release import _extract_bundle, resolve_models_dir, verify_rambler_blocklist_integrity

        blocklist = REPO_ROOT / "eval" / "frozen_blocklist.json"
        eval_rows = [{"id": "bn-1", "lang": "bn", "say": "আমি আজ সকালে বাড়ি যাব।"}]
        clean_train = [{"src": "কম্পিউটার বিজ্ঞানের নতুন অধ্যায় শুরু হয়েছে।", "tgt": "কম্পিউটার বিজ্ঞানের নতুন অধ্যায় শুরু হয়েছে।"}]
        audit = verify_rambler_blocklist_integrity(eval_rows, blocklist, train_rows=clean_train)
        self.assertTrue(audit["zero_overlap_verified"])
        self.assertEqual(audit["train_overlap_violations"], 0)
        self.assertGreaterEqual(audit["blocklist_hashes"], 158)

        # Fail closed when a train row leaks an eval utterance
        leaked_train = [{"src": "আমি আজ সকালে বাড়ি যাব।", "tgt": "আমি আজ সকালে বাড়ি যাব।"}]
        with self.assertRaises(LeakageError):
            verify_rambler_blocklist_integrity(eval_rows, blocklist, train_rows=leaked_train)

        # Fail closed when telemetry sense_v2.json reports non-zero leakage
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "sense_v2.json").write_text(json.dumps({"leakage_violations": 2}), encoding="utf-8")
            with self.assertRaises(LeakageError):
                verify_rambler_blocklist_integrity(eval_rows, blocklist, telemetry_dir=tdir)

        # Verify safe tar extraction blocks path traversal & resolve_models_dir respects precedence
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo = root / "repo"
            (fake_repo / "web" / "models").mkdir(parents=True)
            (fake_repo / "web" / "models" / "m.onnx").write_bytes(b"repo_v1")

            uploaded = root / "uploaded"
            uploaded.mkdir()
            (uploaded / "m.onnx").write_bytes(b"uploaded_v2")

            bundles = root / "bundles"
            bundles.mkdir()
            tar_p = bundles / "sense_v2_bundle.tar.gz"
            with tarfile.open(tar_p, "w:gz") as tf:
                good = root / "good.onnx"
                good.write_bytes(b"bundle_v3")
                tf.add(good, arcname="nested/m.onnx")
                evil = root / "evil.onnx"
                evil.write_bytes(b"pwned")
                tf.add(evil, arcname="../evil.onnx")

            extracted = _extract_bundle(tar_p, root / "ext")
            self.assertEqual([p.name for p in extracted], ["m.onnx"])
            self.assertFalse((root / "evil.onnx").read_bytes() != b"pwned" and (root / "ext" / "evil.onnx").exists())
            self.assertFalse((root / "ext" / "evil.onnx").exists())

            staged, _ = resolve_models_dir(
                root / "work1",
                bundles_dir=bundles,
                uploaded_models_dir=uploaded,
                repo_root=fake_repo,
                include_telemetry_bundles=False,
            )
            self.assertEqual((staged / "m.onnx").read_bytes(), b"bundle_v3")

            explicit = root / "explicit"
            explicit.mkdir()
            (explicit / "m.onnx").write_bytes(b"explicit_v4")
            staged2, _ = resolve_models_dir(
                root / "work2",
                models_dir=explicit,
                bundles_dir=bundles,
                uploaded_models_dir=uploaded,
                repo_root=fake_repo,
                include_telemetry_bundles=False,
            )
            self.assertEqual((staged2 / "m.onnx").read_bytes(), b"explicit_v4")

    def test_autoresearch_sense_v21_presets_register_norm_dialect_and_gates(self) -> None:
        from scripts.antileak_global import assert_zero_leakage, filter_leaked_train_rows
        from scripts.autoresearch_ledger import DEFAULT_TSV, decide_keep_or_discard, load_results
        from scripts.autoresearch_sense_v21 import (
            EXPERIMENTS,
            boost_dialect_sampling,
            build_rich_norm_splits,
            build_rich_register_splits,
            sadhuify_cholit_sentence,
        )
        from shobdo_norm import normalize_text
        from shobdo_sense.export import validate_sense_export_bundle
        from shobdo_sense.frontend import MODE_DIALECT, normalize_input

        # 1. Verify EXP-SENSE-001 & EXP-SENSE-002 presets fit 45-60 min budget and prioritize Sylhet/Noakhali
        for eid in ("EXP-SENSE-001", "EXP-SENSE-002"):
            self.assertIn(eid, EXPERIMENTS)
            cfg = EXPERIMENTS[eid]
            self.assertGreaterEqual(cfg["max_minutes"], 45.0)
            self.assertLessEqual(cfg["max_minutes"], 60.0)
            self.assertGreater(cfg["region_extra_upsample"]["Sylhet"][0], cfg["region_extra_upsample"]["Barishal"][0])
            self.assertGreater(cfg["region_extra_upsample"]["Noakhali"][0], cfg["region_extra_upsample"]["Mymensingh"][0])
            self.assertGreater(cfg["ear_mine_limit"], 0)

        # 2. Verify rich <register> corpus breaks the 6-pair bottleneck with zero train/val/test/blocklist leakage
        rng = random.Random(20261207)
        reg_full = build_rich_register_splits(rng)
        self.assertGreaterEqual(len(reg_full["train"]), 4000)
        self.assertGreaterEqual(len(reg_full["validation"]), 150)
        self.assertGreaterEqual(len(reg_full["test"]), 200)
        sd, hits = sadhuify_cholit_sentence("তারা আজ স্কুল থেকে বাড়ি যাচ্ছে এবং কাজ করছে।")
        self.assertGreaterEqual(hits, 4)
        self.assertIn("তাহারা", sd)
        self.assertIn("হইতে", sd)

        # Verify MinHash-64 + frozen_blocklist anti-leakage on a fast representative slice (runs in <2s without numpy)
        reg_tr_slice = reg_full["train"][:240]
        held_reg = reg_full["validation"][:40] + reg_full["test"][:40]
        clean_reg_tr, reg_scrub = filter_leaked_train_rows(reg_tr_slice, held_reg, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
        self.assertGreaterEqual(len(clean_reg_tr), 200, f"Too many register rows scrubbed: {reg_scrub}")
        reg_audit = assert_zero_leakage(clean_reg_tr, held_reg, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
        self.assertEqual(reg_audit["violations"], 0)

        # 3. Verify rich 10-stage <norm> corpus covers all 11 sub-stages and matches shobdo_norm.normalize_text
        norm_splits = build_rich_norm_splits(rng, n_train=220, n_val=44, n_test=44)
        sources_seen = {r["source"] for r in norm_splits["train"]}
        self.assertEqual(len(sources_seen), 11, f"Expected all 11 norm template stages, got {sorted(sources_seen)}")
        for row in norm_splits["test"][:30]:
            self.assertEqual(row["tgt"], normalize_input(normalize_text(row["src"])))
        held_norm = norm_splits["validation"] + norm_splits["test"]
        clean_norm_tr, norm_scrub = filter_leaked_train_rows(norm_splits["train"], held_norm, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
        self.assertGreaterEqual(len(clean_norm_tr), 180, f"Too many norm rows scrubbed: {norm_scrub}")
        norm_audit = assert_zero_leakage(clean_norm_tr, held_norm, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
        self.assertEqual(norm_audit["violations"], 0)

        # 4. Verify Sylhet & Noakhali targeted dialect sampling boost
        seed_rows = [
            {"mode": MODE_DIALECT, "src": "তোর নাম কিতা? আজ বাড়ি যাব।", "tgt": "[Sylhet] তোমার নাম কি?", "source": "vashantor_bn", "region": "Sylhet"},
            {"mode": MODE_DIALECT, "src": "আঁই আজকে বাড়ি যামু।", "tgt": "[Noakhali] আমি আজ বাড়ি যাব।", "source": "vashantor_bn", "region": "Noakhali"},
            {"mode": MODE_DIALECT, "src": "মুই আইজ বাড়ি যামু।", "tgt": "[Barishal] আমি আজ বাড়ি যাব।", "source": "vashantor_bn", "region": "Barishal"},
        ]
        boosted, bcounts = boost_dialect_sampling(
            seed_rows,
            region_extra_upsample=EXPERIMENTS["EXP-SENSE-001"]["region_extra_upsample"],
            dialect_noisy_aug_copies=EXPERIMENTS["EXP-SENSE-001"]["dialect_noisy_aug_copies"],
            rng=rng,
        )
        self.assertGreater(bcounts.get("bn_boost_Sylhet", 0), 0)
        self.assertGreater(bcounts.get("bn_boost_Noakhali", 0), 0)
        self.assertEqual(bcounts.get("bn_boost_Barishal", 0), 0)
        self.assertGreater(len(boosted), len(seed_rows) + 10)

        # 5. Verify Pure-INT8 export gate (<49 MB total, <30 MB/file, 0 ConvInteger) & Karpathy ledger decision
        gate_ok = validate_sense_export_bundle(
            {
                "shobdo-sense-encoder-int8.onnx": (20_430_574, ["MatMulInteger", "Conv"]),
                "shobdo-sense-decoder-int8.onnx": (26_942_646, ["MatMulInteger", "Gather"]),
            },
            mode="pure_int8",
        )
        self.assertTrue(gate_ok["ok"])
        self.assertLessEqual(gate_ok["total_bytes"], 49_000_000)

        ledger_rows = load_results(DEFAULT_TSV)
        self.assertEqual(decide_keep_or_discard(ledger_rows, "sense", 8.45, gates_passed=True), "KEEP")
        self.assertEqual(decide_keep_or_discard(ledger_rows, "sense", 11.20, gates_passed=True), "DISCARD")


if __name__ == "__main__":
    unittest.main()
