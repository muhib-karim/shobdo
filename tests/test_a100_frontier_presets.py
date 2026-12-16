"""Unit tests for A100/L4 frontier presets (EXP-SENSE-005, EXP-VOICE-004, EXP-EAR-007), UTF-8 byte-BPE decoding, RIR hardening, BlankCollapseWatchdog, and --dry-run."""
from __future__ import annotations

import ast
import inspect
import json
import math
from pathlib import Path
import py_compile
import random
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import EM_DASH, REPO_ROOT

SENSE_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_sense_v21.py"
VOICE_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_voice_v21.py"
EAR_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_ear_v13.py"


class TestSense005A100PresetAndGuards(unittest.TestCase):
    def test_exp_sense_005_a100_preset_and_gpu_schedules(self) -> None:
        from scripts.autoresearch_sense_v21 import EXPERIMENTS, SENSE_PRESETS, build_parser, resolve_exp_id, resolve_sense_stage_schedule

        self.assertEqual(SENSE_PRESETS["exp_sense_005_a100"], "EXP-SENSE-005")
        self.assertIn("EXP-SENSE-005", EXPERIMENTS)
        cfg = EXPERIMENTS["EXP-SENSE-005"]
        args = build_parser().parse_args(["--preset", "exp_sense_005_a100"])
        self.assertEqual(resolve_exp_id(args.exp_id, preset=args.preset, env={}), "EXP-SENSE-005")
        for args_bad in (("EXP-SENSE-003", "exp_sense_005_a100"), (None, "unknown_preset")):
            with self.assertRaises(ValueError):
                resolve_exp_id(args_bad[0], preset=args_bad[1], env={})

        a100 = resolve_sense_stage_schedule(cfg, "NVIDIA A100-SXM4-40GB")
        for k, v in (("exp_id", "EXP-SENSE-005"), ("precision", "bf16"), ("bf16_capable", True), ("batch_size", 64), ("grad_accum", 1), ("effective_batch_size", 64), ("stage1_steps", 12000), ("stage2_steps", 3500), ("ear_mine_limit", 2500), ("tail_swa_k", 4), ("vashantor_val_guard", True), ("max_minutes", 105.0), ("eval_max_steps", 160)):
            self.assertEqual(a100[k], v)
        self.assertAlmostEqual(a100["stage1_rdrop_alpha"], 0.10)
        self.assertAlmostEqual(a100["stage2_rdrop_alpha"], 0.20)
        self.assertLessEqual(a100["stage2_lr"], 1.0e-4)
        self.assertIn(a100["swa_points_cli"], (3, 5))
        self.assertAlmostEqual(a100["stage1_minutes"] + a100["stage2_minutes"], 105.0)
        self.assertEqual(cfg["dialect_noisy_aug_copies"], {})

        l4 = resolve_sense_stage_schedule(cfg, "NVIDIA L4")
        self.assertEqual((l4["precision"], l4["batch_size"], l4["grad_accum"], l4["effective_batch_size"], l4["stage1_steps"], l4["stage2_steps"]), ("bf16", 32, 2, 64, 12000, 3500))

    def test_stage2_polish_preserves_real_corpus_dominance_without_starving_register(self) -> None:
        from scripts.autoresearch_sense_v21 import EXPERIMENTS, build_stage2_polish_rows

        cfg = {**EXPERIMENTS["EXP-SENSE-005"], "polish_max_rows": 1000, "polish_extra_dialect_cap": 50, "polish_aux_caps": {"banglagec": 120, "banglapr": 120, "ocr_fix_synth": 40, "shobdo_norm_v21": 80, "register": 80, "real_ear_onnx": 60}}
        regs = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
        rows: list[dict] = (
            [{"mode": "<dialect>", "src": f"v_{i}", "tgt": f"[{regs[i % 5]}] s_{i}", "source": "vashantor_bn", "region": regs[i % 5]} for i in range(400)]
            + [{"mode": "<bn>", "src": f"t_{i}", "tgt": f"b_{i}", "source": "banglatlit"} for i in range(450)]
            + [{"mode": "<mix>", "src": f"m_{i}", "tgt": f"mb_{i}", "source": "mix_inline"} for i in range(350)]
        )
        for src, mode, n in (("banglagec", "<fix>", 300), ("banglapr", "<punct>", 300), ("ocr_fix_synth", "<fix>", 150), ("shobdo_norm_v21_currency", "<norm>", 120), ("register_curated", "<register>", 100), ("real_ear_onnx_fix", "<fix>", 100)):
            rows.extend({"mode": mode, "src": f"{src}_{i}", "tgt": f"{src}_t_{i}", "source": src} for i in range(n))
        polished, comp = build_stage2_polish_rows(rows, cfg, random.Random(42))
        self.assertEqual((comp["mode"], len(polished)), ("real_corpus_dominant", 1000))
        self.assertTrue(comp["real_core_share_pct"] >= 65.0 and comp["vashantor_rows"] >= 400 and comp["aux_rows"] > 200)
        modes = {r["mode"] for r in polished}
        for req_mode in ("<dialect>", "<bn>", "<register>", "<norm>", "<punct>", "<fix>"):
            self.assertIn(req_mode, modes)

    def test_vashantor_validation_guard_and_tail_swa_k4(self) -> None:
        from scripts.autoresearch_sense_v21 import select_tail_swa_checkpoints, select_vashantor_guarded_candidate

        picked = select_tail_swa_checkpoints([Path(f"tail_{s:06d}.pt") for s in (2800, 2975, 3150, 3325, 3500)], k=4)
        self.assertEqual([p.name for p, _ in picked], ["tail_002975.pt", "tail_003150.pt", "tail_003325.pt", "tail_003500.pt"])
        ws = [w for _, w in picked]
        self.assertAlmostEqual(sum(ws), 1.0, places=6)
        self.assertEqual(ws, sorted(ws))

        ok = select_vashantor_guarded_candidate([
            {"name": "stage1_best", "stage": "stage1", "vashantor_val_cer_pct": 14.5, "vashantor_val_region_acc_pct": 86.5},
            {"name": "stage2_best", "stage": "stage2", "vashantor_val_cer_pct": 13.8, "vashantor_val_region_acc_pct": 87.2},
            {"name": "stage2_tail_swa_k4", "stage": "stage2", "vashantor_val_cer_pct": 13.2, "vashantor_val_region_acc_pct": 88.1},
        ], stage1_val_cer=14.5, max_regression_pp=0.0)
        self.assertEqual((ok["selected"]["name"], ok["guard_triggered_fallback"], ok["rejected_candidates"]), ("stage2_tail_swa_k4", False, []))

        fb = select_vashantor_guarded_candidate([
            {"name": "stage1_best", "stage": "stage1", "vashantor_val_cer_pct": 14.5, "vashantor_val_region_acc_pct": 87.0},
            {"name": "stage2_best", "stage": "stage2", "vashantor_val_cer_pct": 17.9, "vashantor_val_region_acc_pct": 85.2},
            {"name": "stage2_tail_swa_k4", "stage": "stage2", "vashantor_val_cer_pct": 16.4, "vashantor_val_region_acc_pct": 86.0},
            {"name": "stage2_nan", "stage": "stage2", "vashantor_val_cer_pct": float("nan"), "vashantor_val_region_acc_pct": 0.0},
        ], stage1_val_cer=14.5, max_regression_pp=0.0)
        self.assertEqual((fb["selected"]["name"], fb["guard_triggered_fallback"], len(fb["rejected_candidates"])), ("stage1_best", True, 3))


class TestVoice004A100PresetAndUtf8Fix(unittest.TestCase):
    def test_exp_voice_004_a100_preset_and_pure_single_speaker_mode(self) -> None:
        from scripts.autoresearch_voice_v21 import VOICE_PRESETS, apply_voice_preset_to_args, build_arg_parser, build_voice_v21_plan, select_dominant_subak_speakers

        self.assertIn("exp_voice_004_a100", VOICE_PRESETS)
        args = apply_voice_preset_to_args(build_arg_parser().parse_args(["--preset", "exp_voice_004_a100"]))
        self.assertEqual((args.exp_id, args.lite_steps, args.pro_steps, args.target_bd_clips, args.swa_top_k, args.max_new_tokens, args.max_minutes), ("EXP-VOICE-004", 16000, 14000, 0, 5, 440, 105.0))
        self.assertAlmostEqual(args.lite_max_minutes + args.pro_max_minutes, 105.0)

        plan = build_voice_v21_plan(gpu_name="NVIDIA A100-SXM4-40GB", preset="exp_voice_004_a100")
        for k, v in (("experiment_id", "EXP-VOICE-004"), ("preset", "exp_voice_004_a100"), ("pure_bd_speaker_selection", True), ("single_speaker_bd_mode", True), ("target_bd_clips", 0), ("preferred_bd_speakers", {"bd_female": "d9", "bd_male": "d1"}), ("eval_max_new_tokens", 440), ("utf8_constrained_decoding", True), ("max_minutes", 105.0)):
            self.assertEqual(plan[k], v)
        for vname, expected_steps in (("lite_v2", 16000), ("pro_a_sf_plus", 14000)):
            sched = plan["variants"][vname]["schedule"]
            self.assertTrue((sched["total_steps"], sched["swa_top_k"]) == (expected_steps, 5) and sched["gan_start"] > sched["teacher_end_step"] and sched["decoupled_gap_steps"] > 0)

        synth_rows = (
            [{"id": f"d9_{i}", "file_path": f"studio/d9/utt_{i:04d}.wav", "text": f"বাক্য নারী {i}", "median_f0_hz": 214.0 + (i % 4) * 0.8, "spectral_centroid_hz": 1840.0, "mfcc": [1.2, -0.5, 0.3]} for i in range(218)]
            + [{"id": f"d12_{i}", "file_path": f"studio/d12/utt_{i:04d}.wav", "text": f"অন্য নারী {i}", "median_f0_hz": 195.0 + (i % 8) * 3.5, "spectral_centroid_hz": 1650.0, "mfcc": [0.9, -0.2, 0.6]} for i in range(210)]
            + [{"id": f"d1_{i}", "file_path": f"studio/d1/utt_{i:04d}.wav", "text": f"বাক্য পুরুষ {i}", "median_f0_hz": 124.0 + (i % 4) * 0.7, "spectral_centroid_hz": 1220.0, "mfcc": [-1.3, 0.6, -0.3]} for i in range(227)]
        )
        sel = select_dominant_subak_speakers(synth_rows, min_bd_clips=args.min_bd_clips, target_bd_clips=args.target_bd_clips)
        self.assertEqual((sel["summary"]["bd_female"]["selection_mode"], sel["summary"]["bd_female"]["speaker_key"], sel["summary"]["bd_female"]["count"]), ("metadata", "d9", 218))
        self.assertEqual((sel["summary"]["bd_male"]["selection_mode"], sel["summary"]["bd_male"]["speaker_key"], sel["summary"]["bd_male"]["count"]), ("metadata", "d1", 227))

    def test_utf8_byte_bpe_automaton_eliminates_replacement_chars_under_adversarial_decoding(self) -> None:
        from scripts.autoresearch_voice_v21 import apply_utf8_logit_mask_pure, build_utf8_token_transition_table, detect_whisper_repetition_loop, gpt2_bytes_to_unicode, gpt2_unicode_to_bytes, utf8_advance_state, utf8_tail_state_from_token_history

        b2u, u2b = gpt2_bytes_to_unicode(), gpt2_unicode_to_bytes()
        self.assertEqual((len(b2u), len(u2b)), (256, 256))
        self.assertTrue(all(u2b[b2u[b]] == b for b in range(256)))

        for st, chunk, exp in ((0, "বাংলা ড় ্".encode("utf-8"), 0), (0, b"\xe0", 2), (2, b"\xa7", 1), (1, b"\x8d", 0)):
            self.assertEqual(utf8_advance_state(st, chunk), exp)
        for st, chunk in ((0, b"\xa6"), (0, b"\xc0"), (2, b"\x80"), (4, b"\xa0"), (7, b"\x90"), (1, b" ")):
            self.assertIsNone(utf8_advance_state(st, chunk))

        vocab: list[bytes | None] = [bytes([b]) for b in range(256)] + [b"\xe0\xa6", b"\xe0\xa7", b"\x8d\xe0\xa7", "বাংলা".encode("utf-8"), None, None]
        special_ids = {260, 261}
        table = build_utf8_token_transition_table(vocab, special_ids)
        self.assertEqual(utf8_tail_state_from_token_history([261, 257, 258], vocab, special_ids), 1)

        rng = random.Random(2026)
        for max_new in (1, 2, 3, 4, 5, 8, 12, 15):
            history = [261]
            for step in range(max_new):
                raw_logits = [rng.uniform(-1.0, 1.0) for _ in range(len(vocab))]
                for tid, score in ((0xA6, 10.0), (0xE0, 9.5), (257, 9.8), (258, 9.9), (ord(" "), 9.0), (260, 8.5)):
                    raw_logits[tid] = score
                masked = apply_utf8_logit_mask_pure(history, raw_logits, table, remaining_after_step=(max_new - 1) - step)
                best_tid = max(range(len(masked)), key=lambda i: masked[i])
                self.assertTrue(math.isfinite(masked[best_tid]), f"All logits masked at step={step}")
                history.append(best_tid)
                if best_tid == 260:
                    break
            decoded = b"".join(vocab[t] for t in history if t not in special_ids and vocab[t] is not None).decode("utf-8", errors="strict")
            self.assertEqual(decoded.count("\ufffd"), 0)

        self.assertTrue(detect_whisper_repetition_loop(" भारुच्षुचीब ১" + "্" * 120))
        self.assertTrue(detect_whisper_repetition_loop("সैমু" + "য্য" * 40))
        self.assertFalse(detect_whisper_repetition_loop("নানা রোদ মিষ্টি হয় কী করে নানা এটা তুমি কোথায় পেলে"))
        self.assertFalse(detect_whisper_repetition_loop("বাদশাকে ভাত বেড়ে দিয়ে বলে তলে তলে কখন তুই ঠিক করলি"))


class TestEar007A100PresetRirFixAndWatchdog(unittest.TestCase):
    def test_exp_ear_007_a100_preset_and_rir_free_defaults(self) -> None:
        from scripts.autoresearch_ear_v13 import DEFAULT_COLLAPSE_WATCHDOG_STEP, DEFAULT_LR, DEFAULT_RIR_PROB, DEFAULT_RIR_START_STEP, DEFAULT_SPEC_AUG_START_STEP, EAR_PRESETS, build_ear_v13_plan, parse_args, spec_augment_v2_config, train_ear_fc22_v13

        self.assertEqual((DEFAULT_RIR_PROB, DEFAULT_RIR_START_STEP, DEFAULT_LR, DEFAULT_SPEC_AUG_START_STEP, DEFAULT_COLLAPSE_WATCHDOG_STEP), (0.0, 4000, 1.5e-3, 1200, 4500))
        sa_cfg = spec_augment_v2_config()
        self.assertEqual((sa_cfg["rir_prob"], sa_cfg["rir_start_step"], sa_cfg["rir_renormalize"], sa_cfg["spec_aug_start_step"]), (0.0, 4000, True, 1200))

        self.assertIn("exp_ear_007_a100", EAR_PRESETS)
        args = parse_args(["--preset", "exp_ear_007_a100"])
        self.assertEqual((args.exp_id, args.steps, args.batch_size, args.rir_prob, args.rir_start_step, args.spec_aug_start_step, args.subak_shards, args.collapse_watchdog_step), ("EXP-EAR-007", 28000, 32, 0.0, 4000, 1200, 36, 4500))
        for a, b in ((args.lr, 1.5e-3), (args.target_hours, 100.0), (args.synth_replay_ratio, 0.05), (args.ema_decay, 0.999), (args.max_minutes, 105.0)):
            self.assertAlmostEqual(a, b)
        args_ov = parse_args(["--preset", "exp_ear_007_a100", "--max-minutes", "90", "--rir-prob", "0.15"])
        self.assertEqual(args_ov.max_minutes, 90.0)
        self.assertAlmostEqual(args_ov.rir_prob, 0.15)

        plan = build_ear_v13_plan(gpu_name="NVIDIA A100-SXM4-40GB", preset="exp_ear_007_a100")
        self.assertEqual((plan["experiment_id"], plan["training"]["steps"], plan["training"]["batch_size"], plan["training"]["rir_prob"], plan["training"]["spec_aug_start_step"], plan["data_scale"]["subak_shards"], plan["training"]["collapse_watchdog"]["start_step"]), ("EXP-EAR-007", 28000, 32, 0.0, 1200, 36, 4500))
        self.assertAlmostEqual(plan["training"]["lr"], 1.5e-3)
        self.assertAlmostEqual(plan["data_scale"]["target_hours"], 100.0)
        self.assertAlmostEqual(plan["synth_replay"]["target_ratio"], 0.05)

        src = inspect.getsource(train_ear_fc22_v13)
        self.assertTrue("prob=0.35" not in src and "if rir_prob > 0.0 and step >= rir_start_step:" in src and "renormalize=True" in src)

    def test_early_blank_collapse_watchdog_and_gate_rejection(self) -> None:
        from scripts.autoresearch_ear_v13 import BlankCollapseWatchdog, decide_ear_v13_experiment, evaluate_ear_v13_gates

        wd = BlankCollapseWatchdog(start_step=4500, cer_threshold_pct=98.0, consecutive_evals=2)
        self.assertFalse(wd.observe(1500, 100.0, 5.85)["triggered"] or wd.observe(3000, 99.98, 5.82)["triggered"] or wd.streak != 0)
        obs1, obs2 = wd.observe(4500, 99.92, 5.81), wd.observe(6000, 99.96, 5.81)
        self.assertEqual((obs1["triggered"], obs1["streak"], obs2["triggered"], obs2["streak"]), (False, 1, True, 2))
        summ = wd.summary()
        self.assertEqual((summ["triggered"], summ["trigger_step"], summ["trigger_cer_pct"], len(summ["collapsed_events"])), (True, 6000, 99.96, 2))

        wd2 = BlankCollapseWatchdog(start_step=4500, cer_threshold_pct=98.0, consecutive_evals=2)
        self.assertFalse(wd2.observe(4500, 98.5, 5.1)["triggered"] or wd2.observe(6000, 62.3, 2.4)["triggered"] or wd2.streak != 0)
        self.assertFalse(wd2.observe(7500, 98.2, 4.9)["triggered"] or wd2.triggered)

        wd_off = BlankCollapseWatchdog(start_step=0)
        self.assertFalse(wd_off.observe(5000, 100.0)["triggered"] or wd_off.observe(6500, 100.0)["triggered"] or wd_off.summary()["enabled"])

        collapsed_report = {
            "family": "ear_v1", "gpu": "NVIDIA A100-SXM4-40GB", "elapsed_s": 900.0, "leakage_violations": 0,
            "streaming_parity_max_err": 1.0e-5, "onnx_export": {"size_bytes": 23_300_000, "size_mb": 23.3, "conv_integer_nodes": 0},
            "training": {"collapse_watchdog": summ}, "benchmarks_streaming_int8": {"subakko_bd_test": {"cer_pct": 99.96}},
        }
        gate_res = evaluate_ear_v13_gates(collapsed_report)
        self.assertTrue(not gate_res["passed"] and not gate_res["export_gates_passed"] and "no_blank_collapse" in gate_res["failures"])
        self.assertEqual(decide_ear_v13_experiment(collapsed_report, tsv_path=REPO_ROOT / "autoresearch" / "results.tsv")["status"], "DISCARD")


class TestAllThreeTrainersCompileAndDryRun(unittest.TestCase):
    def test_py_compile_all_three_trainers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for script in (SENSE_SCRIPT, VOICE_SCRIPT, EAR_SCRIPT):
                ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
                py_compile.compile(str(script), cfile=str(Path(tmp) / (script.stem + ".pyc")), doraise=True)
        self.assertNotIn(EM_DASH, SENSE_SCRIPT.read_text(encoding="utf-8"))

    def test_dry_run_cli_all_three_a100_presets(self) -> None:
        def _dry(script: Path, preset: str) -> dict:
            res = subprocess.run([sys.executable, str(script), "--preset", preset, "--dry-run"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"{script.name} --dry-run failed:\n{res.stdout}\n{res.stderr}")
            return json.loads(res.stdout)

        js_s = _dry(SENSE_SCRIPT, "exp_sense_005_a100")
        self.assertEqual((js_s["mode"], js_s["exp_id"], js_s["schedule_a100"]["batch_size"], js_s["schedule_l4"]["batch_size"], js_s["split_isolation_self_check"]["leakage_violations"], js_s["vashantor_val_guard_self_check"]["promote_selected"], js_s["vashantor_val_guard_self_check"]["regression_selected"], js_s["vashantor_val_guard_self_check"]["regression_fallback"]), ("dry_run", "EXP-SENSE-005", 64, 32, 0, "stage2_tail_swa_k4", "stage1_best", True))
        js_v = _dry(VOICE_SCRIPT, "exp_voice_004_a100"); p = js_v["plan"]
        self.assertEqual((js_v["mode"], p["experiment_id"], p["variants"]["lite_v2"]["schedule"]["total_steps"], p["variants"]["pro_a_sf_plus"]["schedule"]["total_steps"], p["variants"]["lite_v2"]["schedule"]["swa_top_k"], p["target_bd_clips"], p["max_minutes"], js_v["utf8_decoder_self_check"]["ok"], js_v["gates_self_check"]["passed"]), ("dry_run", "EXP-VOICE-004", 16000, 14000, 5, 0, 105.0, True, True))
        js_e = _dry(EAR_SCRIPT, "exp_ear_007_a100"); tr, ds = js_e["plan"]["training"], js_e["plan"]["data_scale"]
        self.assertEqual((js_e["mode"], js_e["experiment_id"], tr["steps"], tr["batch_size"], tr["rir_prob"], tr["spec_aug_start_step"], ds["subak_shards"], js_e["watchdog_self_check"]["before_start_step_triggered"], js_e["watchdog_self_check"]["first_eval_triggered"], js_e["watchdog_self_check"]["second_consecutive_triggered"], js_e["watchdog_self_check"]["healthy_reset_triggered"]), ("dry_run", "EXP-EAR-007", 28000, 32, 0.0, 1200, 36, False, False, True, False))
        self.assertAlmostEqual(tr["lr"], 1.5e-3)
        self.assertAlmostEqual(ds["target_hours"], 100.0)
        self.assertAlmostEqual(js_e["plan"]["synth_replay"]["target_ratio"], 0.05)


if __name__ == "__main__":
    unittest.main()
