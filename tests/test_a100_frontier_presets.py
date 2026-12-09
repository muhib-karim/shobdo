"""Unit tests for A100/L4 frontier presets (EXP-SENSE-005, EXP-VOICE-004, EXP-EAR-007),
Whisper/BanglaASR UTF-8 byte-BPE decoding fix, RIR-free/delayed-SpecAug hardening,
Early Blank-Collapse Watchdog, --dry-run on all 3 trainers, and py_compile.
"""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SENSE_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_sense_v21.py"
VOICE_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_voice_v21.py"
EAR_SCRIPT = REPO_ROOT / "scripts" / "autoresearch_ear_v13.py"


class TestSense005A100PresetAndGuards(unittest.TestCase):
    def test_exp_sense_005_a100_preset_and_gpu_schedules(self) -> None:
        from scripts.autoresearch_sense_v21 import (
            EXPERIMENTS,
            SENSE_PRESETS,
            build_parser,
            resolve_exp_id,
            resolve_sense_stage_schedule,
        )

        self.assertEqual(SENSE_PRESETS["exp_sense_005_a100"], "EXP-SENSE-005")
        self.assertIn("EXP-SENSE-005", EXPERIMENTS)
        cfg = EXPERIMENTS["EXP-SENSE-005"]

        args = build_parser().parse_args(["--preset", "exp_sense_005_a100"])
        self.assertEqual(resolve_exp_id(args.exp_id, preset=args.preset, env={}), "EXP-SENSE-005")
        with self.assertRaises(ValueError):
            resolve_exp_id("EXP-SENSE-003", preset="exp_sense_005_a100", env={})
        with self.assertRaises(ValueError):
            resolve_exp_id(None, preset="unknown_preset", env={})

        # A100 schedule: bf16, batch_size=64, grad_accum=1, S1 12k rdrop=0.10 -> S2 3.5k low-LR rdrop=0.20, 105m
        a100 = resolve_sense_stage_schedule(cfg, "NVIDIA A100-SXM4-40GB")
        self.assertEqual(a100["exp_id"], "EXP-SENSE-005")
        self.assertEqual(a100["precision"], "bf16")
        self.assertTrue(a100["bf16_capable"])
        self.assertEqual(a100["batch_size"], 64)
        self.assertEqual(a100["grad_accum"], 1)
        self.assertEqual(a100["effective_batch_size"], 64)
        self.assertEqual(a100["stage1_steps"], 12000)
        self.assertAlmostEqual(a100["stage1_rdrop_alpha"], 0.10)
        self.assertEqual(a100["stage2_steps"], 3500)
        self.assertAlmostEqual(a100["stage2_rdrop_alpha"], 0.20)
        self.assertLessEqual(a100["stage2_lr"], 1.0e-4)
        self.assertEqual(a100["ear_mine_limit"], 2500)
        self.assertEqual(a100["tail_swa_k"], 4)
        self.assertIn(a100["swa_points_cli"], (3, 5))  # valid choice for shobdo_sense/train.py
        self.assertTrue(a100["vashantor_val_guard"])
        self.assertEqual(a100["max_minutes"], 105.0)
        self.assertAlmostEqual(a100["stage1_minutes"] + a100["stage2_minutes"], 105.0)
        self.assertEqual(a100["eval_max_steps"], 160)
        self.assertEqual(cfg["dialect_noisy_aug_copies"], {})

        # L4 schedule: bf16, batch_size=32, grad_accum=2 (same effective batch 64)
        l4 = resolve_sense_stage_schedule(cfg, "NVIDIA L4")
        self.assertEqual(l4["precision"], "bf16")
        self.assertEqual(l4["batch_size"], 32)
        self.assertEqual(l4["grad_accum"], 2)
        self.assertEqual(l4["effective_batch_size"], 64)
        self.assertEqual(l4["stage1_steps"], 12000)
        self.assertEqual(l4["stage2_steps"], 3500)

    def test_stage2_polish_preserves_real_corpus_dominance_without_starving_register(self) -> None:
        from scripts.autoresearch_sense_v21 import EXPERIMENTS, build_stage2_polish_rows

        cfg = dict(EXPERIMENTS["EXP-SENSE-005"])
        cfg["polish_max_rows"] = 1000
        cfg["polish_extra_dialect_cap"] = 50
        cfg["polish_aux_caps"] = {
            "banglagec": 120,
            "banglapr": 120,
            "ocr_fix_synth": 40,
            "shobdo_norm_v21": 80,
            "register": 80,
            "real_ear_onnx": 60,
        }

        # Simulate realistic overflow: 1,200 real rows (> polish_max_rows=1000) + 1,000 aux rows
        rows: list[dict] = []
        for i in range(400):
            reg = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")[i % 5]
            rows.append({"mode": "<dialect>", "src": f"v_{i}", "tgt": f"[{reg}] s_{i}", "source": "vashantor_bn", "region": reg})
        for i in range(450):
            rows.append({"mode": "<bn>", "src": f"t_{i}", "tgt": f"b_{i}", "source": "banglatlit"})
        for i in range(350):
            rows.append({"mode": "<mix>", "src": f"m_{i}", "tgt": f"mb_{i}", "source": "mix_inline"})
        for src, mode, n in (
            ("banglagec", "<fix>", 300),
            ("banglapr", "<punct>", 300),
            ("ocr_fix_synth", "<fix>", 150),
            ("shobdo_norm_v21_currency", "<norm>", 120),
            ("register_curated", "<register>", 100),
            ("real_ear_onnx_fix", "<fix>", 100),
        ):
            for i in range(n):
                rows.append({"mode": mode, "src": f"{src}_{i}", "tgt": f"{src}_t_{i}", "source": src})

        polished, comp = build_stage2_polish_rows(rows, cfg, random.Random(42))
        self.assertEqual(comp["mode"], "real_corpus_dominant")
        self.assertEqual(len(polished), 1000)
        self.assertGreaterEqual(comp["real_core_share_pct"], 65.0)
        # All 400 base Vashantor rows preserved
        self.assertGreaterEqual(comp["vashantor_rows"], 400)
        # Auxiliary multi-task slices (<register>, <norm>, <punct>, real EarONNX <fix>) are NOT starved
        self.assertGreater(comp["aux_rows"], 200)
        modes_present = {r["mode"] for r in polished}
        for required_mode in ("<dialect>", "<bn>", "<register>", "<norm>", "<punct>", "<fix>"):
            self.assertIn(required_mode, modes_present)

    def test_vashantor_validation_guard_and_tail_swa_k4(self) -> None:
        from scripts.autoresearch_sense_v21 import (
            select_tail_swa_checkpoints,
            select_vashantor_guarded_candidate,
        )

        tails = [Path(f"tail_{s:06d}.pt") for s in (2800, 2975, 3150, 3325, 3500)]
        picked = select_tail_swa_checkpoints(tails, k=4)
        self.assertEqual([p.name for p, _ in picked], ["tail_002975.pt", "tail_003150.pt", "tail_003325.pt", "tail_003500.pt"])
        self.assertAlmostEqual(sum(w for _, w in picked), 1.0, places=6)
        # Weights strictly ascending toward latest tail step
        ws = [w for _, w in picked]
        self.assertEqual(ws, sorted(ws))

        # Case 1: Tail SWA k=4 improves over Stage 1 -> promoted
        ok = select_vashantor_guarded_candidate(
            [
                {"name": "stage1_best", "stage": "stage1", "vashantor_val_cer_pct": 14.5, "vashantor_val_region_acc_pct": 86.5},
                {"name": "stage2_best", "stage": "stage2", "vashantor_val_cer_pct": 13.8, "vashantor_val_region_acc_pct": 87.2},
                {"name": "stage2_tail_swa_k4", "stage": "stage2", "vashantor_val_cer_pct": 13.2, "vashantor_val_region_acc_pct": 88.1},
            ],
            stage1_val_cer=14.5,
            max_regression_pp=0.0,
        )
        self.assertEqual(ok["selected"]["name"], "stage2_tail_swa_k4")
        self.assertFalse(ok["guard_triggered_fallback"])
        self.assertEqual(ok["rejected_candidates"], [])

        # Case 2: Stage 2 regresses Vashantor CER (EXP-SENSE-003 failure mode) -> guard falls back to Stage 1
        fb = select_vashantor_guarded_candidate(
            [
                {"name": "stage1_best", "stage": "stage1", "vashantor_val_cer_pct": 14.5, "vashantor_val_region_acc_pct": 87.0},
                {"name": "stage2_best", "stage": "stage2", "vashantor_val_cer_pct": 17.9, "vashantor_val_region_acc_pct": 85.2},
                {"name": "stage2_tail_swa_k4", "stage": "stage2", "vashantor_val_cer_pct": 16.4, "vashantor_val_region_acc_pct": 86.0},
                {"name": "stage2_nan", "stage": "stage2", "vashantor_val_cer_pct": float("nan"), "vashantor_val_region_acc_pct": 0.0},
            ],
            stage1_val_cer=14.5,
            max_regression_pp=0.0,
        )
        self.assertEqual(fb["selected"]["name"], "stage1_best")
        self.assertTrue(fb["guard_triggered_fallback"])
        self.assertEqual(len(fb["rejected_candidates"]), 3)


class TestVoice004A100PresetAndUtf8Fix(unittest.TestCase):
    def test_exp_voice_004_a100_preset_and_pure_single_speaker_mode(self) -> None:
        from scripts.autoresearch_voice_v21 import (
            VOICE_PRESETS,
            apply_voice_preset_to_args,
            build_arg_parser,
            build_voice_v21_plan,
            select_dominant_subak_speakers,
        )

        self.assertIn("exp_voice_004_a100", VOICE_PRESETS)
        args = apply_voice_preset_to_args(build_arg_parser().parse_args(["--preset", "exp_voice_004_a100"]))
        self.assertEqual(args.exp_id, "EXP-VOICE-004")
        self.assertEqual(args.lite_steps, 16000)
        self.assertEqual(args.pro_steps, 14000)
        self.assertEqual(args.target_bd_clips, 0)
        self.assertEqual(args.swa_top_k, 5)
        self.assertEqual(args.max_new_tokens, 440)
        self.assertEqual(args.max_minutes, 105.0)
        self.assertAlmostEqual(args.lite_max_minutes + args.pro_max_minutes, 105.0)

        plan = build_voice_v21_plan(gpu_name="NVIDIA A100-SXM4-40GB", preset="exp_voice_004_a100")
        self.assertEqual(plan["experiment_id"], "EXP-VOICE-004")
        self.assertEqual(plan["preset"], "exp_voice_004_a100")
        self.assertTrue(plan["pure_bd_speaker_selection"])
        self.assertTrue(plan["single_speaker_bd_mode"])
        self.assertEqual(plan["target_bd_clips"], 0)
        self.assertEqual(plan["preferred_bd_speakers"], {"bd_female": "d9", "bd_male": "d1"})
        self.assertEqual(plan["eval_max_new_tokens"], 440)
        self.assertTrue(plan["utf8_constrained_decoding"])
        self.assertEqual(plan["max_minutes"], 105.0)

        for vname, expected_steps in (("lite_v2", 16000), ("pro_a_sf_plus", 14000)):
            sched = plan["variants"][vname]["schedule"]
            self.assertEqual(sched["total_steps"], expected_steps)
            self.assertEqual(sched["swa_top_k"], 5)
            self.assertGreater(sched["gan_start"], sched["teacher_end_step"])
            self.assertGreater(sched["decoupled_gap_steps"], 0)

        # Verify pure single-speaker mode (target_bd_clips=0, min_bd_clips=200) picks clean single d9 & d1
        synth_rows: list[dict] = []
        for i in range(218):
            synth_rows.append({
                "id": f"d9_{i}", "file_path": f"studio/d9/utt_{i:04d}.wav", "text": f"বাক্য নারী {i}",
                "median_f0_hz": 214.0 + (i % 4) * 0.8, "spectral_centroid_hz": 1840.0, "mfcc": [1.2, -0.5, 0.3],
            })
        for i in range(210):
            synth_rows.append({
                "id": f"d12_{i}", "file_path": f"studio/d12/utt_{i:04d}.wav", "text": f"অন্য নারী {i}",
                "median_f0_hz": 195.0 + (i % 8) * 3.5, "spectral_centroid_hz": 1650.0, "mfcc": [0.9, -0.2, 0.6],
            })
        for i in range(227):
            synth_rows.append({
                "id": f"d1_{i}", "file_path": f"studio/d1/utt_{i:04d}.wav", "text": f"বাক্য পুরুষ {i}",
                "median_f0_hz": 124.0 + (i % 4) * 0.7, "spectral_centroid_hz": 1220.0, "mfcc": [-1.3, 0.6, -0.3],
            })
        sel = select_dominant_subak_speakers(synth_rows, min_bd_clips=args.min_bd_clips, target_bd_clips=args.target_bd_clips)
        self.assertEqual(sel["summary"]["bd_female"]["selection_mode"], "metadata")
        self.assertEqual(sel["summary"]["bd_female"]["speaker_key"], "d9")
        self.assertEqual(sel["summary"]["bd_female"]["count"], 218)
        self.assertEqual(sel["summary"]["bd_male"]["selection_mode"], "metadata")
        self.assertEqual(sel["summary"]["bd_male"]["speaker_key"], "d1")
        self.assertEqual(sel["summary"]["bd_male"]["count"], 227)

    def test_utf8_byte_bpe_automaton_eliminates_replacement_chars_under_adversarial_decoding(self) -> None:
        from scripts.autoresearch_voice_v21 import (
            apply_utf8_logit_mask_pure,
            build_utf8_token_transition_table,
            detect_whisper_repetition_loop,
            gpt2_bytes_to_unicode,
            gpt2_unicode_to_bytes,
            utf8_advance_state,
            utf8_tail_state_from_token_history,
        )

        # 1. Exact GPT-2 byte<->unicode bijection across all 256 byte values
        b2u = gpt2_bytes_to_unicode()
        u2b = gpt2_unicode_to_bytes()
        self.assertEqual(len(b2u), 256)
        self.assertEqual(len(u2b), 256)
        for b in range(256):
            self.assertEqual(u2b[b2u[b]], b)

        # 2. RFC 3629 UTF-8 state machine validity & rejection cases
        self.assertEqual(utf8_advance_state(0, "বাংলা ড় ্".encode("utf-8")), 0)
        self.assertEqual(utf8_advance_state(0, b"\xe0"), 2)
        self.assertEqual(utf8_advance_state(2, b"\xa7"), 1)
        self.assertEqual(utf8_advance_state(1, b"\x8d"), 0)
        self.assertIsNone(utf8_advance_state(0, b"\xa6"))          # orphan continuation
        self.assertIsNone(utf8_advance_state(0, b"\xc0"))          # overlong 2-byte lead
        self.assertIsNone(utf8_advance_state(2, b"\x80"))          # overlong 3-byte after 0xE0
        self.assertIsNone(utf8_advance_state(4, b"\xa0"))          # UTF-16 surrogate 0xED 0xA0
        self.assertIsNone(utf8_advance_state(7, b"\x90"))          # > U+10FFFF (0xF4 0x90)
        self.assertIsNone(utf8_advance_state(1, b" "))             # ASCII interrupting incomplete Bengali char

        # 3. Build realistic Whisper-like byte-BPE vocab:
        #    tid 0..255 = all single raw bytes; tid 256 = b"\xe0\xa6" (partial Bengali lead+cont);
        #    tid 257 = b"\xe0\xa7" (partial virama lead+cont); tid 258 = b"\x8d\xe0\xa7" (cross-boundary!);
        #    tid 259 = "বাংলা".encode("utf-8"); tid 260 = EOS (special); tid 261 = BOS (special).
        vocab: list[bytes | None] = [bytes([b]) for b in range(256)] + [
            b"\xe0\xa6",
            b"\xe0\xa7",
            b"\x8d\xe0\xa7",
            "বাংলা".encode("utf-8"),
            None,
            None,
        ]
        special_ids = {260, 261}
        table = build_utf8_token_transition_table(vocab, special_ids)

        # Cross-boundary tail state detection: [BOS, b"\xe0\xa7", b"\x8d\xe0\xa7"] -> state 1 (needs 1 cont byte)
        st_cross = utf8_tail_state_from_token_history([261, 257, 258], vocab, special_ids)
        self.assertEqual(st_cross, 1)

        # Adversarial greedy simulation across step budgets 1..15 where logits strongly prefer
        # invalid transitions (orphan bytes, EOS mid-char, starting 3-byte Bengali at rem=0/1, space mid-char).
        rng = random.Random(2026)
        for max_new in (1, 2, 3, 4, 5, 8, 12, 15):
            history = [261]  # BOS
            for step in range(max_new):
                rem_after = (max_new - 1) - step
                # Adversarial logits: highest scores on partial Bengali prefixes, orphan cont bytes, space, EOS
                raw_logits = [rng.uniform(-1.0, 1.0) for _ in range(len(vocab))]
                raw_logits[0xA6] = 10.0   # orphan continuation byte
                raw_logits[0xE0] = 9.5    # 3-byte Bengali lead byte
                raw_logits[257] = 9.8     # 2-byte incomplete b"\xe0\xa7"
                raw_logits[258] = 9.9     # cross-boundary b"\x8d\xe0\xa7"
                raw_logits[ord(" ")] = 9.0
                raw_logits[260] = 8.5     # EOS
                masked = apply_utf8_logit_mask_pure(history, raw_logits, table, remaining_after_step=rem_after)
                best_tid = max(range(len(masked)), key=lambda i: masked[i])
                self.assertTrue(math.isfinite(masked[best_tid]), f"All logits masked at step={step}, rem={rem_after}")
                history.append(best_tid)
                if best_tid == 260:
                    break

            raw_bytes = b"".join(vocab[t] for t in history if t not in special_ids and vocab[t] is not None)
            # Must decode STRICTLY as valid UTF-8 with ZERO \ufffd replacement chars!
            decoded = raw_bytes.decode("utf-8", errors="strict")
            self.assertEqual(decoded.count("\ufffd"), 0)

        # 4. Repetition-loop detector catches real voice_v2_reeval.json loops without false positives
        self.assertTrue(detect_whisper_repetition_loop(" भारुच्षुचीब ১" + "্" * 120))
        self.assertTrue(detect_whisper_repetition_loop("সैমু" + "য্য" * 40))
        self.assertFalse(detect_whisper_repetition_loop("নানা রোদ মিষ্টি হয় কী করে নানা এটা তুমি কোথায় পেলে"))
        self.assertFalse(detect_whisper_repetition_loop("বাদশাকে ভাত বেড়ে দিয়ে বলে তলে তলে কখন তুই ঠিক করলি"))


class TestEar007A100PresetRirFixAndWatchdog(unittest.TestCase):
    def test_exp_ear_007_a100_preset_and_rir_free_defaults(self) -> None:
        from scripts.autoresearch_ear_v13 import (
            DEFAULT_COLLAPSE_WATCHDOG_STEP,
            DEFAULT_LR,
            DEFAULT_RIR_PROB,
            DEFAULT_RIR_START_STEP,
            DEFAULT_SPEC_AUG_START_STEP,
            EAR_PRESETS,
            build_ear_v13_plan,
            parse_args,
            spec_augment_v2_config,
            train_ear_fc22_v13,
        )

        # Hardened defaults after EXP-EAR-005 blank-collapse root-cause fix
        self.assertEqual(DEFAULT_RIR_PROB, 0.0)
        self.assertEqual(DEFAULT_RIR_START_STEP, 4000)
        self.assertEqual(DEFAULT_LR, 1.5e-3)
        self.assertEqual(DEFAULT_SPEC_AUG_START_STEP, 1200)
        self.assertEqual(DEFAULT_COLLAPSE_WATCHDOG_STEP, 4500)

        sa_cfg = spec_augment_v2_config()
        self.assertEqual(sa_cfg["rir_prob"], 0.0)
        self.assertEqual(sa_cfg["rir_start_step"], 4000)
        self.assertTrue(sa_cfg["rir_renormalize"])
        self.assertEqual(sa_cfg["spec_aug_start_step"], 1200)

        # EXP-EAR-007 preset parameters
        self.assertIn("exp_ear_007_a100", EAR_PRESETS)
        args = parse_args(["--preset", "exp_ear_007_a100"])
        self.assertEqual(args.exp_id, "EXP-EAR-007")
        self.assertEqual(args.steps, 28000)
        self.assertEqual(args.batch_size, 32)
        self.assertAlmostEqual(args.lr, 1.5e-3)
        self.assertEqual(args.rir_prob, 0.0)
        self.assertEqual(args.rir_start_step, 4000)
        self.assertEqual(args.spec_aug_start_step, 1200)
        self.assertEqual(args.subak_shards, 36)
        self.assertAlmostEqual(args.target_hours, 100.0)
        self.assertAlmostEqual(args.synth_replay_ratio, 0.05)
        self.assertAlmostEqual(args.ema_decay, 0.999)
        self.assertAlmostEqual(args.max_minutes, 105.0)
        self.assertEqual(args.collapse_watchdog_step, 4500)

        # CLI overrides still override preset cleanly
        args_ov = parse_args(["--preset", "exp_ear_007_a100", "--max-minutes", "90", "--rir-prob", "0.15"])
        self.assertEqual(args_ov.max_minutes, 90.0)
        self.assertAlmostEqual(args_ov.rir_prob, 0.15)

        plan = build_ear_v13_plan(gpu_name="NVIDIA A100-SXM4-40GB", preset="exp_ear_007_a100")
        self.assertEqual(plan["experiment_id"], "EXP-EAR-007")
        self.assertEqual(plan["training"]["steps"], 28000)
        self.assertEqual(plan["training"]["batch_size"], 32)
        self.assertAlmostEqual(plan["training"]["lr"], 1.5e-3)
        self.assertEqual(plan["training"]["rir_prob"], 0.0)
        self.assertEqual(plan["training"]["spec_aug_start_step"], 1200)
        self.assertEqual(plan["data_scale"]["subak_shards"], 36)
        self.assertAlmostEqual(plan["data_scale"]["target_hours"], 100.0)
        self.assertAlmostEqual(plan["synth_replay"]["target_ratio"], 0.05)
        self.assertEqual(plan["training"]["collapse_watchdog"]["start_step"], 4500)

        # Verify train_ear_fc22_v13 never applies unconditional step-0 prob=0.35 RIR
        src = inspect.getsource(train_ear_fc22_v13)
        self.assertNotIn("prob=0.35", src)
        self.assertIn("if rir_prob > 0.0 and step >= rir_start_step:", src)
        self.assertIn("renormalize=True", src)

    def test_early_blank_collapse_watchdog_and_gate_rejection(self) -> None:
        from scripts.autoresearch_ear_v13 import (
            BlankCollapseWatchdog,
            decide_ear_v13_experiment,
            evaluate_ear_v13_gates,
        )

        # 1. Never triggers before start_step=4500, even on 100% CER
        wd = BlankCollapseWatchdog(start_step=4500, cer_threshold_pct=98.0, consecutive_evals=2)
        self.assertFalse(wd.observe(1500, 100.0, 5.85)["triggered"])
        self.assertFalse(wd.observe(3000, 99.98, 5.82)["triggered"])
        self.assertEqual(wd.streak, 0)

        # 2. 1st collapsed eval at step>=4500 increments streak to 1 without triggering
        obs1 = wd.observe(4500, 99.92, 5.81)
        self.assertFalse(obs1["triggered"])
        self.assertEqual(obs1["streak"], 1)

        # 3. 2nd consecutive collapsed eval triggers immediately with clean diagnostic telemetry
        obs2 = wd.observe(6000, 99.96, 5.81)
        self.assertTrue(obs2["triggered"])
        self.assertEqual(obs2["streak"], 2)
        summ = wd.summary()
        self.assertTrue(summ["triggered"])
        self.assertEqual(summ["trigger_step"], 6000)
        self.assertEqual(summ["trigger_cer_pct"], 99.96)
        self.assertEqual(len(summ["collapsed_events"]), 2)

        # 4. Intervening healthy eval resets streak cleanly
        wd2 = BlankCollapseWatchdog(start_step=4500, cer_threshold_pct=98.0, consecutive_evals=2)
        self.assertFalse(wd2.observe(4500, 98.5, 5.1)["triggered"])
        self.assertFalse(wd2.observe(6000, 62.3, 2.4)["triggered"])
        self.assertEqual(wd2.streak, 0)
        self.assertFalse(wd2.observe(7500, 98.2, 4.9)["triggered"])
        self.assertFalse(wd2.triggered)

        # 5. Disabled when start_step=0
        wd_off = BlankCollapseWatchdog(start_step=0)
        self.assertFalse(wd_off.observe(5000, 100.0)["triggered"])
        self.assertFalse(wd_off.observe(6500, 100.0)["triggered"])
        self.assertFalse(wd_off.summary()["enabled"])

        # 6. Gate evaluator & Karpathy decision mark watchdog-collapsed run as DISCARD
        collapsed_report = {
            "family": "ear_v1",
            "gpu": "NVIDIA A100-SXM4-40GB",
            "elapsed_s": 900.0,
            "leakage_violations": 0,
            "streaming_parity_max_err": 1.0e-5,
            "onnx_export": {"size_bytes": 23_300_000, "size_mb": 23.3, "conv_integer_nodes": 0},
            "training": {"collapse_watchdog": summ},
            "benchmarks_streaming_int8": {"subakko_bd_test": {"cer_pct": 99.96}},
        }
        gate_res = evaluate_ear_v13_gates(collapsed_report)
        self.assertFalse(gate_res["passed"])
        self.assertFalse(gate_res["export_gates_passed"])
        self.assertIn("no_blank_collapse", gate_res["failures"])
        dec = decide_ear_v13_experiment(collapsed_report, tsv_path=REPO_ROOT / "autoresearch" / "results.tsv")
        self.assertEqual(dec["status"], "DISCARD")


class TestAllThreeTrainersCompileAndDryRun(unittest.TestCase):
    def test_py_compile_all_three_trainers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for script in (SENSE_SCRIPT, VOICE_SCRIPT, EAR_SCRIPT):
                src = script.read_text(encoding="utf-8")
                ast.parse(src, filename=str(script))
                py_compile.compile(str(script), cfile=str(Path(tmp) / (script.stem + ".pyc")), doraise=True)
        # Preserve Sense em-dash cleanliness guard
        self.assertNotIn("\u2014", SENSE_SCRIPT.read_text(encoding="utf-8"))

    def test_dry_run_cli_all_three_a100_presets(self) -> None:
        # 1. Sense EXP-SENSE-005
        res_s = subprocess.run(
            [sys.executable, str(SENSE_SCRIPT), "--preset", "exp_sense_005_a100", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_s.returncode, 0, f"Sense --dry-run failed:\n{res_s.stdout}\n{res_s.stderr}")
        js_s = json.loads(res_s.stdout)
        self.assertEqual(js_s["mode"], "dry_run")
        self.assertEqual(js_s["exp_id"], "EXP-SENSE-005")
        self.assertEqual(js_s["schedule_a100"]["batch_size"], 64)
        self.assertEqual(js_s["schedule_l4"]["batch_size"], 32)
        self.assertEqual(js_s["split_isolation_self_check"]["leakage_violations"], 0)
        self.assertEqual(js_s["vashantor_val_guard_self_check"]["promote_selected"], "stage2_tail_swa_k4")
        self.assertEqual(js_s["vashantor_val_guard_self_check"]["regression_selected"], "stage1_best")
        self.assertTrue(js_s["vashantor_val_guard_self_check"]["regression_fallback"])

        # 2. Voice EXP-VOICE-004
        res_v = subprocess.run(
            [sys.executable, str(VOICE_SCRIPT), "--preset", "exp_voice_004_a100", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_v.returncode, 0, f"Voice --dry-run failed:\n{res_v.stdout}\n{res_v.stderr}")
        js_v = json.loads(res_v.stdout)
        self.assertEqual(js_v["mode"], "dry_run")
        self.assertEqual(js_v["plan"]["experiment_id"], "EXP-VOICE-004")
        self.assertEqual(js_v["plan"]["variants"]["lite_v2"]["schedule"]["total_steps"], 16000)
        self.assertEqual(js_v["plan"]["variants"]["pro_a_sf_plus"]["schedule"]["total_steps"], 14000)
        self.assertEqual(js_v["plan"]["variants"]["lite_v2"]["schedule"]["swa_top_k"], 5)
        self.assertEqual(js_v["plan"]["target_bd_clips"], 0)
        self.assertEqual(js_v["plan"]["max_minutes"], 105.0)
        self.assertTrue(js_v["utf8_decoder_self_check"]["ok"])
        self.assertTrue(js_v["gates_self_check"]["passed"])

        # 3. Ear EXP-EAR-007
        res_e = subprocess.run(
            [sys.executable, str(EAR_SCRIPT), "--preset", "exp_ear_007_a100", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_e.returncode, 0, f"Ear --dry-run failed:\n{res_e.stdout}\n{res_e.stderr}")
        js_e = json.loads(res_e.stdout)
        self.assertEqual(js_e["mode"], "dry_run")
        self.assertEqual(js_e["experiment_id"], "EXP-EAR-007")
        self.assertEqual(js_e["plan"]["training"]["steps"], 28000)
        self.assertEqual(js_e["plan"]["training"]["batch_size"], 32)
        self.assertAlmostEqual(js_e["plan"]["training"]["lr"], 1.5e-3)
        self.assertEqual(js_e["plan"]["training"]["rir_prob"], 0.0)
        self.assertEqual(js_e["plan"]["training"]["spec_aug_start_step"], 1200)
        self.assertEqual(js_e["plan"]["data_scale"]["subak_shards"], 36)
        self.assertAlmostEqual(js_e["plan"]["data_scale"]["target_hours"], 100.0)
        self.assertAlmostEqual(js_e["plan"]["synth_replay"]["target_ratio"], 0.05)
        self.assertFalse(js_e["watchdog_self_check"]["before_start_step_triggered"])
        self.assertFalse(js_e["watchdog_self_check"]["first_eval_triggered"])
        self.assertTrue(js_e["watchdog_self_check"]["second_consecutive_triggered"])
        self.assertFalse(js_e["watchdog_self_check"]["healthy_reset_triggered"])


if __name__ == "__main__":
    unittest.main()
