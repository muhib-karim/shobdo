"""Contract unit tests for Wave C release evaluation and Sense v2.1 AutoResearch runner."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import REPO_ROOT

WAVE_C_SCRIPT = REPO_ROOT / "scripts" / "colab_wave_c_eval_release.py"
SENSE_V21_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_sense_v21.py"
INTRA_REPO_ROOTS = frozenset({"shobdo", "shobdo_voice", "shobdo_sense", "shobdo_ear", "shobdo_read", "shobdo_norm", "shobdo_interp", "scripts", "bench"})


def _resolve_module_file(module_name: str) -> Path | None:
    rel = Path(*module_name.split("."))
    for p in (REPO_ROOT / f"{rel}.py", REPO_ROOT / rel / "__init__.py"):
        if p.is_file():
            return p
    return None


def _ast_defined_symbols(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    syms: set[str] = set()
    def _collect(nodes):
        for n in nodes:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): syms.add(n.name)
            elif isinstance(n, ast.Assign):
                for tgt in n.targets:
                    if isinstance(tgt, ast.Name): syms.add(tgt.id)
                    elif isinstance(tgt, (ast.Tuple, ast.List)):
                        syms.update(e.id for e in tgt.elts if isinstance(e, ast.Name))
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name): syms.add(n.target.id)
            elif isinstance(n, ast.ImportFrom): syms.update(a.asname or a.name for a in n.names)
    for node in tree.body:
        if isinstance(node, ast.Try):
            _collect([*node.body, *node.orelse, *node.finalbody, *(st for h in node.handlers for st in h.body)])
        else:
            _collect([node])
    return syms


def _make_sample_wave_c_and_sense_payloads():
    from scripts.autoresearch_sense_v21 import EXPERIMENTS, build_sense_v21_payload
    from scripts.colab_wave_c_eval_release import build_wave_c_payload

    rambler_g = {"dataset": "Rambler-Bangla tests/dictation/bangla_eval.jsonl (strict zero-shot held-out)", "n": 158, "n_bn": 80, "n_mixed": 78, "beam_size": 1, "before_cer_pct": 4.0, "before_wer_pct": 15.98, "before_exact_pct": 12.0, "before_chrf2": 88.1, "after_cer_pct": 2.65, "after_wer_pct": 8.92, "after_exact_pct": 56.3, "after_chrf2": 93.7, "elapsed_s": 11.4, "mean_latency_ms": 72.15, "examples": []}
    rambler_b4 = {**rambler_g, "beam_size": 4, "after_cer_pct": 2.31, "after_wer_pct": 7.85, "after_exact_pct": 60.1, "after_chrf2": 94.4, "elapsed_s": 18.2, "mean_latency_ms": 115.19}
    blocklist = {"blocklist_path": str(REPO_ROOT / "eval" / "frozen_blocklist.json"), "blocklist_present": True, "blocklist_schema_version": 1, "blocklist_hashes": 353, "eval_rows_checked": 158, "eval_rows_protected_by_blocklist": 158, "train_overlap_violations": 0, "telemetry_leakage_violations": 0, "zero_overlap_verified": True}
    ear_to_sense = {
        "subakko_bd_test": {"before": {"n": 150, "cer_pct": 24.5, "wer_pct": 52.1, "exact_pct": 8.0, "chrf2": 66.2}, "after_sense_fix": {"n": 150, "cer_pct": 19.2, "wer_pct": 43.4, "exact_pct": 14.0, "chrf2": 72.8}, "delta_cer_pct": -5.3, "delta_wer_pct": -8.7, "route_mode_counts": {"<fix>": 144, "<mix>": 6}, "ear_ms_per_utt": 98.4, "sense_ms_per_utt": 84.2, "combined_ms_per_utt": 182.6, "ear_rtf": 0.024, "combined_rtf": 0.045, "total_audio_s": 612.0, "examples": []},
        "fleurs_bn_test": {"before": {"n": 150, "cer_pct": 38.4, "wer_pct": 71.2, "exact_pct": 2.0, "chrf2": 54.0}, "after_sense_fix": {"n": 150, "cer_pct": 33.1, "wer_pct": 63.8, "exact_pct": 5.3, "chrf2": 59.6}, "delta_cer_pct": -5.3, "delta_wer_pct": -7.4, "route_mode_counts": {"<fix>": 148, "<mix>": 2}, "ear_ms_per_utt": 132.0, "sense_ms_per_utt": 95.0, "combined_ms_per_utt": 227.0, "ear_rtf": 0.025, "combined_rtf": 0.043, "total_audio_s": 790.0, "examples": []},
    }
    read_to_sense = {
        "printed_multifont": {"before": {"n": 200, "cer_pct": 2.56, "wer_pct": 9.4, "exact_pct": 66.5, "chrf2": 95.1}, "after_sense_fix": {"n": 200, "cer_pct": 1.84, "wer_pct": 6.8, "exact_pct": 74.0, "chrf2": 96.8}, "delta_cer_pct": -0.72, "delta_wer_pct": -2.6, "conf_threshold": 0.92, "mean_conf": 0.9412, "routed_count": 46, "bypassed_count": 154, "bypass_rate_pct": 77.0, "read_ms_per_line": 10.1, "sense_ms_per_routed_line": 68.0, "total_ms_per_line": 25.74, "examples": []},
        "bengali_ocr_synthetic_test": {"before": {"n": 200, "cer_pct": 4.28, "wer_pct": 12.6, "exact_pct": 76.5, "chrf2": 93.2}, "after_sense_fix": {"n": 200, "cer_pct": 3.12, "wer_pct": 9.4, "exact_pct": 81.5, "chrf2": 95.0}, "delta_cer_pct": -1.16, "delta_wer_pct": -3.2, "conf_threshold": 0.92, "mean_conf": 0.9288, "routed_count": 58, "bypassed_count": 142, "bypass_rate_pct": 71.0, "read_ms_per_line": 4.4, "sense_ms_per_routed_line": 62.5, "total_ms_per_line": 22.52, "examples": []},
    }
    _f = lambda b, mb, ops: {"size_bytes": b, "size_mb": mb, "under_30mb": True, "op_count": ops, "conv_integer_count": 0, "matmul_nbits_count": 0, "sgm_node_count": 0}
    four_modality = {
        "onnx_audit": {"files": {"shobdo-voice-v2-lite-int8.onnx": _f(9_130_998, 9.13, 210), "shobdo-voice-v2-pro-int8.onnx": _f(9_947_394, 9.95, 260), "shobdo-sense-encoder-int8.onnx": _f(20_430_574, 20.43, 620), "shobdo-sense-decoder-int8.onnx": _f(26_942_646, 26.94, 780), "shobdo-ear-fc22-int8.onnx": _f(23_907_912, 23.91, 3249), "shobdo-read-det-int8.onnx": _f(1_505_779, 1.51, 120), "shobdo-read-rec-int8.onnx": _f(4_688_971, 4.69, 240)}, "file_count": 7, "max_file_bytes": 26_942_646, "max_file_mb": 26.94, "all_files_under_30mb": True, "total_conv_integer": 0, "zero_conv_integer": True},
        "voice": {"voice_v2_lite": {"file": "shobdo-voice-v2-lite-int8.onnx", "size_mb": 9.13, "cpu_1t_rtf_x": 43.7, "smoke_ok": True}, "voice_v2_pro": {"file": "shobdo-voice-v2-pro-int8.onnx", "size_mb": 9.95, "cpu_1t_rtf_x": 29.7, "smoke_ok": True}},
        "sense": {"encoder_mb": 20.43, "decoder_mb": 26.94, "total_mb": 47.37, "cpu_1t_tokens_per_sec": 74.2, "smoke_ok": True},
        "ear": {"size_mb": 23.91, "cpu_1t_chunk_320ms_ms": 8.26, "cpu_1t_rtf": 0.0258, "smoke_ok": True},
        "read": {"det_mb": 1.51, "rec_mb": 4.69, "total_mb": 6.19, "cpu_1t_page_10lines_total_ms": 141.8, "smoke_ok": True},
        "gates": {"all_files_under_30mb": True, "zero_conv_integer": True, "all_four_modalities_smoke_ok": True},
    }
    wave_c = build_wave_c_payload(elapsed_s=142.5, models_dir="/content/shobdo/wave_c_eval/models", model_sources={"web_models_copied": [], "bundles_extracted": []}, rambler_blocklist_audit=blocklist, rambler_greedy=rambler_g, rambler_beam4=rambler_b4, ear_to_sense=ear_to_sense, read_to_sense=read_to_sense, four_modality_smoke_latency=four_modality)
    pol_summary = {
        "params": 45_257_734, "config": {"enc_layers": 6, "enc_loops": 4, "dec_layers": 8}, "best_val_nll": 0.241, "soup_val_nll": 0.236,
        "benchmarks": {
            "banglatlit_bn": {"n": 800, "cer_pct": 3.42, "wer_pct": 11.2, "exact_pct": 54.0, "chrf2": 92.4, "bleu": 78.1},
            "code_mix": {"n": 700, "cer_pct": 3.1, "wer_pct": 9.8, "exact_pct": 58.0, "chrf2": 93.1, "bleu": 81.2},
            "asr_fix": {"n": 700, "cer_pct": 1.85, "wer_pct": 6.4, "exact_pct": 68.5, "chrf2": 96.1, "bleu": 88.4},
            "vashantor_dialect_bn": {"n": 1000, "cer_pct": 8.45, "wer_pct": 17.8, "exact_pct": 42.1, "chrf2": 84.6, "bleu": 67.2, "region_acc_pct": 91.4, "by_region": {"Barishal": {"cer_pct": 8.1, "wer_pct": 16.4, "bleu": 68.0, "region_acc_pct": 92.0}, "Chittagong": {"cer_pct": 10.9, "wer_pct": 21.5, "bleu": 61.2, "region_acc_pct": 91.5}, "Mymensingh": {"cer_pct": 5.2, "wer_pct": 11.0, "bleu": 76.5, "region_acc_pct": 93.0}, "Noakhali": {"cer_pct": 9.8, "wer_pct": 19.6, "bleu": 64.1, "region_acc_pct": 90.5}, "Sylhet": {"cer_pct": 8.2, "wer_pct": 17.2, "bleu": 66.2, "region_acc_pct": 90.0}}},
        },
        "onnx_export": {"cpu_1t_tokens_per_sec": 74.2},
    }
    new_modes = {m: {"n": 200, "cer_pct": 2.4, "wer_pct": 6.8, "exact_pct": 71.0, "chrf2": 94.5, "bleu": 84.2} for m in ("<punct>", "<norm>", "<g2p>", "<roman>", "<en>", "<register>")}
    sense_v21 = build_sense_v21_payload(exp_cfg=EXPERIMENTS["EXP-SENSE-001"], gpu_name="NVIDIA L4", elapsed_s=2850.0, warm_started_from="/content/shobdo/sense_v2_work/run_polish_v2/final_soup.pt", ds_info={"totals": {"train": 240000, "validation": 5000, "test": 6000}, "leakage_violations": 0}, pol_summary=pol_summary, new_mode_bench=new_modes, loop2_acc=89.6, loop2_per_reg={"Barishal": 90.5, "Chittagong": 90.0, "Mymensingh": 91.2, "Noakhali": 88.4, "Sylhet": 87.9}, enc_bytes=20_430_574, dec_bytes=26_942_646, bundle_gate={"ok": True, "mode": "pure_int8", "files": 2, "total_bytes": 47_373_220, "total_mb": 47.37}, loop_interp={"loop_cka_steps": [{"from_loop": 1, "to_loop": 2, "linear_cka": 0.88}]}, rambler_eval=rambler_b4, ledger_decision="KEEP")
    return wave_c, rambler_b4, sense_v21


class TestWaveCAndSenseV21Contract(unittest.TestCase):
    def test_scripts_compile_parse_no_emdash_and_cli_help(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for sp in (WAVE_C_SCRIPT, SENSE_V21_SCRIPT):
                self.assertTrue(sp.is_file())
                src = sp.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", src)
                ast.parse(src, filename=str(sp))
                py_compile.compile(str(sp), cfile=str(Path(tmp) / f"{sp.stem}.pyc"), doraise=True)
                self.assertEqual(subprocess.run([sys.executable, str(sp), "--help"], cwd=str(REPO_ROOT), capture_output=True, text=True).returncode, 0)
        import scripts.autoresearch_sense_v21 as s21, scripts.colab_wave_c_eval_release as wc
        self.assertTrue(callable(wc.main) and callable(s21.main))

    def test_provenance_zero_violations(self) -> None:
        from scripts.verify_provenance import verify_registry_and_ast
        self.assertEqual(verify_registry_and_ast(REPO_ROOT)["violations"], [])

    def test_zero_missing_intra_repo_symbol_imports(self) -> None:
        missing: list[str] = []
        for sp in (WAVE_C_SCRIPT, SENSE_V21_SCRIPT):
            for node in ast.walk(ast.parse(sp.read_text(encoding="utf-8"), filename=str(sp))):
                if not isinstance(node, ast.ImportFrom) or not node.module or node.module.split(".")[0] not in INTRA_REPO_ROOTS:
                    continue
                if (mod_file := _resolve_module_file(node.module)) is None:
                    missing.append(f"{sp.name}:{node.lineno}: missing module {node.module}"); continue
                ast_syms = _ast_defined_symbols(mod_file)
                try: mod_obj = importlib.import_module(node.module)
                except ImportError: mod_obj = None
                for a in node.names:
                    if a.name != "*" and not ((mod_obj is not None and hasattr(mod_obj, a.name)) or a.name in ast_syms or _resolve_module_file(f"{node.module}.{a.name}") is not None):
                        missing.append(f"{sp.name}:{node.lineno}: missing {a.name!r} in {node.module}")
        self.assertEqual(missing, [], "\n".join(missing))

    def test_wave_c_and_sense_v21_schema_compatibility_with_axes_latex_and_web(self) -> None:
        from bench.axes import axis_04_sense, axis_06_s2s_chain, axis_07_i2s_chain
        from scripts.colab_wave_c_eval_release import validate_wave_c_payload
        from scripts.reporting.renderers.latex import build_edge_table_tex, build_macros_tex, build_sense_table_tex

        wave_c, rambler_b4, sense_v21 = _make_sample_wave_c_and_sense_payloads()
        self.assertEqual(validate_wave_c_payload(wave_c, rambler_b4), [])
        fake_tel = {"wave_c_release_eval.json": wave_c, "rambler_eval.json": rambler_b4, "sense_v2.json": sense_v21, "ear_v1.json": {"onnx_export": {"size_mb": 23.91}, "cpu_1t_chunk_320ms_latency_ms": 8.26, "cpu_1t_rtf": 0.0261}, "read_v1.json": {"onnx_export": {"total_mb": 6.19}, "cpu_1t_page_10lines_total_ms": 141.82}, "voice_v2.json": {"voice_v2_verification": {"onnx_safe_int8_mb": 9.13, "cpu_1t_rtf": 43.7}}}

        with patch.object(axis_04_sense, "_load_telemetry", side_effect=fake_tel.get): a4 = axis_04_sense.run()
        self.assertEqual((a4["status"], a4["gates"]["zero_leakage"], a4["gates"]["loop2_region_acc_ge_80"], a4["metrics"]["rambler_zero_shot"]["before_wer_pct"], a4["metrics"]["rambler_zero_shot"]["after_wer_pct"], a4["metrics"]["rambler_zero_shot"]["after_cer_pct"]), ("ok", True, True, 15.98, 7.85, 2.31))
        self.assertTrue(all(a4["gates"]["beats_banglat5_regions"].values()))
        with patch.object(axis_06_s2s_chain, "_load_telemetry", side_effect=fake_tel.get): a6 = axis_06_s2s_chain.run()
        self.assertTrue(a6["status"] == "ok" and {"subakko_bd_test", "fleurs_bn_test"} <= set(a6["metrics"]["cross_modal_ear_to_sense"]))
        with patch.object(axis_07_i2s_chain, "_load_telemetry", side_effect=fake_tel.get): a7 = axis_07_i2s_chain.run()
        self.assertTrue(a7["status"] == "ok" and {"printed_multifont", "bengali_ocr_synthetic_test"} <= set(a7["metrics"]["cross_modal_read_to_sense"]))

        unified = {"rambler_eval": rambler_b4, "sense_v2": sense_v21, "wave_c": wave_c, "ear_v1": fake_tel["ear_v1.json"], "read_v1": fake_tel["read_v1.json"], "voice_v2": fake_tel["voice_v2.json"]}
        macros = build_macros_tex(unified)
        for mname, val in (("ShobdoSenseRamblerRawWer", "15.98\\%"), ("ShobdoSenseRamblerBeamWer", "7.85\\%"), ("ShobdoWaveCEarSenseBeforeWer", "52.10\\%"), ("ShobdoWaveCEarSenseAfterWer", "43.40\\%"), ("ShobdoWaveCReadSenseBeforeCer", "2.56\\%"), ("ShobdoWaveCReadSenseAfterCer", "1.84\\%"), ("ShobdoSenseVTwoLoopTwoRegAcc", "89.60\\%")):
            self.assertIn(f"\\newcommand{{\\{mname}}}{{{val}}}", macros)
        sense_tbl = build_sense_table_tex(unified)
        for lbl in ("Punctuation Restoration", "Text Normalization", "Register Conversion"): self.assertIn(lbl, sense_tbl)
        self.assertIn("20.43 MB + 26.94 MB", build_edge_table_tex(unified))

        bjs = (REPO_ROOT / "web" / "src" / "benchmarks.js").read_text(encoding="utf-8")
        for k in ("cross_modal_ear_to_sense", "cross_modal_read_to_sense", "rambler_zero_shot_greedy", "rambler_zero_shot_beam4"):
            self.assertTrue(k in bjs and k in wave_c)
        for k in ("before_cer_pct", "before_wer_pct", "before_exact_pct", "before_chrf2", "after_cer_pct", "after_wer_pct", "after_exact_pct", "after_chrf2"):
            self.assertIn(k, rambler_b4)

    def test_rambler_blocklist_integrity_and_bundle_precedence(self) -> None:
        from scripts.antileak_global import LeakageError
        from scripts.colab_wave_c_eval_release import _extract_bundle, resolve_models_dir, verify_rambler_blocklist_integrity

        blocklist = REPO_ROOT / "eval" / "frozen_blocklist.json"
        eval_rows = [{"id": "bn-1", "lang": "bn", "say": "আমি আজ সকালে বাড়ি যাব।"}]
        audit = verify_rambler_blocklist_integrity(eval_rows, blocklist, train_rows=[{"src": "কম্পিউটার বিজ্ঞানের নতুন অধ্যায় শুরু হয়েছে।", "tgt": "কম্পিউটার বিজ্ঞানের নতুন অধ্যায় শুরু হয়েছে।"}])
        self.assertTrue(audit["zero_overlap_verified"] and audit["train_overlap_violations"] == 0 and audit["blocklist_hashes"] >= 158)
        with self.assertRaises(LeakageError):
            verify_rambler_blocklist_integrity(eval_rows, blocklist, train_rows=[{"src": "আমি আজ সকালে বাড়ি যাব।", "tgt": "আমি আজ সকালে বাড়ি যাব।"}])

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp); (tdir / "sense_v2.json").write_text(json.dumps({"leakage_violations": 2}), encoding="utf-8")
            with self.assertRaises(LeakageError): verify_rambler_blocklist_integrity(eval_rows, blocklist, telemetry_dir=tdir)

            root = tdir / "b"; fake_repo, uploaded, bundles, explicit = root / "repo", root / "up", root / "bd", root / "ex"
            (fake_repo / "web" / "models").mkdir(parents=True); (fake_repo / "web" / "models" / "m.onnx").write_bytes(b"repo_v1")
            uploaded.mkdir(); (uploaded / "m.onnx").write_bytes(b"uploaded_v2")
            bundles.mkdir()
            with tarfile.open(bundles / "sense_v2_bundle.tar.gz", "w:gz") as tf:
                g, ev = root / "g.onnx", root / "ev.onnx"; g.write_bytes(b"bundle_v3"); ev.write_bytes(b"pwned")
                tf.add(g, arcname="nested/m.onnx"); tf.add(ev, arcname="../evil.onnx")
            self.assertEqual([p.name for p in _extract_bundle(bundles / "sense_v2_bundle.tar.gz", root / "ext")], ["m.onnx"])
            self.assertFalse((root / "ext" / "evil.onnx").exists())
            self.assertEqual((resolve_models_dir(root / "w1", bundles_dir=bundles, uploaded_models_dir=uploaded, repo_root=fake_repo, include_telemetry_bundles=False)[0] / "m.onnx").read_bytes(), b"bundle_v3")
            explicit.mkdir(); (explicit / "m.onnx").write_bytes(b"explicit_v4")
            self.assertEqual((resolve_models_dir(root / "w2", models_dir=explicit, bundles_dir=bundles, uploaded_models_dir=uploaded, repo_root=fake_repo, include_telemetry_bundles=False)[0] / "m.onnx").read_bytes(), b"explicit_v4")

    def test_autoresearch_sense_v21_presets_register_norm_dialect_and_gates(self) -> None:
        from scripts.antileak_global import assert_zero_leakage, filter_leaked_train_rows
        from scripts.autoresearch_ledger import DEFAULT_TSV, decide_keep_or_discard, load_results
        from scripts.autoresearch_sense_v21 import EXPERIMENTS, boost_dialect_sampling, build_rich_norm_splits, build_rich_register_splits, sadhuify_cholit_sentence
        from shobdo_norm import normalize_text
        from shobdo_sense.export import validate_sense_export_bundle
        from shobdo_sense.frontend import MODE_DIALECT, normalize_input

        for eid in ("EXP-SENSE-001", "EXP-SENSE-002"):
            cfg = EXPERIMENTS[eid]
            self.assertTrue(45.0 <= cfg["max_minutes"] <= 60.0 and cfg["region_extra_upsample"]["Sylhet"][0] > cfg["region_extra_upsample"]["Barishal"][0] and cfg["region_extra_upsample"]["Noakhali"][0] > cfg["region_extra_upsample"]["Mymensingh"][0] and cfg["ear_mine_limit"] > 0)

        rng = random.Random(20261207)
        reg_full = build_rich_register_splits(rng)
        self.assertTrue(len(reg_full["train"]) >= 4000 and len(reg_full["validation"]) >= 150 and len(reg_full["test"]) >= 200)
        sd, hits = sadhuify_cholit_sentence("তারা আজ স্কুল থেকে বাড়ি যাচ্ছে এবং কাজ করছে।")
        self.assertTrue(hits >= 4 and "তাহারা" in sd and "হইতে" in sd)

        bl_path = REPO_ROOT / "eval" / "frozen_blocklist.json"
        held_reg = reg_full["validation"][:40] + reg_full["test"][:40]
        clean_reg_tr, _ = filter_leaked_train_rows(reg_full["train"][:240], held_reg, blocklist_path=bl_path)
        self.assertGreaterEqual(len(clean_reg_tr), 200)
        self.assertEqual(assert_zero_leakage(clean_reg_tr, held_reg, blocklist_path=bl_path)["violations"], 0)

        norm_splits = build_rich_norm_splits(rng, n_train=220, n_val=44, n_test=44)
        self.assertEqual(len({r["source"] for r in norm_splits["train"]}), 11)
        for row in norm_splits["test"][:30]: self.assertEqual(row["tgt"], normalize_input(normalize_text(row["src"])))
        held_norm = norm_splits["validation"] + norm_splits["test"]
        clean_norm_tr, _ = filter_leaked_train_rows(norm_splits["train"], held_norm, blocklist_path=bl_path)
        self.assertGreaterEqual(len(clean_norm_tr), 180)
        self.assertEqual(assert_zero_leakage(clean_norm_tr, held_norm, blocklist_path=bl_path)["violations"], 0)

        seed_rows = [{"mode": MODE_DIALECT, "src": s, "tgt": t, "source": "vashantor_bn", "region": r} for s, t, r in (("তোর নাম কিতা? আজ বাড়ি যাব।", "[Sylhet] তোমার নাম কি?", "Sylhet"), ("আঁই আজকে বাড়ি যামু।", "[Noakhali] আমি আজ বাড়ি যাব।", "Noakhali"), ("মুই আইজ বাড়ি যামু।", "[Barishal] আমি আজ বাড়ি যাব।", "Barishal"))]
        boosted, bc = boost_dialect_sampling(seed_rows, region_extra_upsample=EXPERIMENTS["EXP-SENSE-001"]["region_extra_upsample"], dialect_noisy_aug_copies=EXPERIMENTS["EXP-SENSE-001"]["dialect_noisy_aug_copies"], rng=rng)
        self.assertTrue(bc.get("bn_boost_Sylhet", 0) > 0 and bc.get("bn_boost_Noakhali", 0) > 0 and bc.get("bn_boost_Barishal", 0) == 0 and len(boosted) > len(seed_rows) + 10)

        gate_ok = validate_sense_export_bundle({"shobdo-sense-encoder-int8.onnx": (20_430_574, ["MatMulInteger", "Conv"]), "shobdo-sense-decoder-int8.onnx": (26_942_646, ["MatMulInteger", "Gather"])}, mode="pure_int8")
        self.assertTrue(gate_ok["ok"] and gate_ok["total_bytes"] <= 49_000_000)
        rows = load_results(DEFAULT_TSV)
        self.assertEqual((decide_keep_or_discard(rows, "sense", 8.45, gates_passed=True), decide_keep_or_discard(rows, "sense", 11.20, gates_passed=True)), ("KEEP", "DISCARD"))


if __name__ == "__main__":
    unittest.main()
