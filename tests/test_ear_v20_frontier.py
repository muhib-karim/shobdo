"""Unit tests for Shobdo Ear v2.0 Frontier (EXP-EAR-010):
- Clean-room CC0-1.0 CommonVoice 17.0 registration & zero provenance violations
- shobdo_ear/ LOC cap (<= 1,500 LOC) & drop-in 14-layer FC22 streaming ABI
- Configurable sc_ctc_layers (4,8,12) & sc_ctc_weight (0.30) + VTLP/mic-EQ/colored-noise aug
- Ben-10 folder_1+folder_2 & CommonVoice 17.0 TSV/tar parsers + anti-leakage scrubbing
- Stratified 3,000-clip mel_mean/mel_inv_std across all 4 sources + balanced BPE-1024 corpus
- Cosine LR (2.0e-3 -> 5e-5, warmup=2000), top-8 tail SWA, backward-compat presets & --dry-run CLI.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestEarV20ProvenanceAndBudgets(unittest.TestCase):
    def test_common_voice_17_registered_and_zero_provenance_violations(self) -> None:
        from scripts.antileak_global import assert_registered_source
        from scripts.autoresearch_ear_scale import VERIFIED_PUBLIC_CORPORA as SCALE_CORPORA
        from scripts.autoresearch_ear_v13 import (
            VERIFIED_PUBLIC_CORPORA as V13_CORPORA,
            verify_ear_v13_provenance,
        )
        from scripts.verify_provenance import verify_registry_and_ast

        ent = assert_registered_source("fsicoli/common_voice_17_0", require_distillation=True)
        self.assertEqual(ent["spdx"], "CC0-1.0")
        self.assertEqual(ent["kind"], "dataset")
        self.assertIn("fsicoli/common_voice_17_0", SCALE_CORPORA)
        self.assertIn("fsicoli/common_voice_17_0", V13_CORPORA)

        # OpenSLR SLR53 must remain strictly blocked
        with self.assertRaises(ValueError):
            assert_registered_source("openslr.org/53")

        prov = verify_ear_v13_provenance()
        self.assertTrue(prov["ok"])
        self.assertEqual(prov["entries"]["fsicoli/common_voice_17_0"]["spdx"], "CC0-1.0")

        audit = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(audit["violations"], [], f"Provenance violations: {audit['violations']}")

    def test_shobdo_ear_loc_cap_and_streaming_abi_preserved(self) -> None:
        from shobdo_ear import EarConfig

        py_files = sorted((REPO_ROOT / "shobdo_ear").glob("*.py"))
        py_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in py_files)
        self.assertLessEqual(py_loc, 1500, f"shobdo_ear/*.py exceeded 1,500 LOC cap: {py_loc}")

        with tempfile.TemporaryDirectory() as td:
            for p in py_files:
                ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
                py_compile.compile(str(p), cfile=str(Path(td) / (p.stem + ".pyc")), doraise=True)

        # Exact 14-layer FC22 streaming cache ABI is 100% unchanged for sc_ctc_layers=(4,8,12)
        c_v1 = EarConfig()
        c_v2 = EarConfig(sc_ctc_layers=(4, 8, 12))
        self.assertEqual(c_v1.sc_ctc_layers, (5, 10))
        self.assertEqual(c_v2.sc_ctc_layers, (4, 8, 12))
        self.assertEqual(c_v1.num_layers, 14)
        self.assertEqual(c_v2.num_layers, 14)
        self.assertEqual(c_v1.cache_shapes(), c_v2.cache_shapes())
        self.assertEqual(c_v1.cache_ram_bytes(2), c_v2.cache_ram_bytes(2))

    def test_train_and_model_v20_signatures_and_optional_torch_checks(self) -> None:
        from shobdo_ear import train

        # New v2.0 training helpers exist with lazy torch imports
        sc_sig = inspect.signature(train.compute_sc_ctc_loss)
        self.assertAlmostEqual(sc_sig.parameters["sc_ctc_weight"].default, 0.15)
        vtlp_sig = inspect.signature(train.vtlp_warp_mel)
        self.assertAlmostEqual(vtlp_sig.parameters["f_hi"].default, 0.85)
        aug_sig = inspect.signature(train.apply_acoustic_robustness_mel)
        self.assertEqual(aug_sig.parameters["vtlp_range"].default, (0.90, 1.10))
        self.assertAlmostEqual(aug_sig.parameters["prob"].default, 0.65)

        tr_sig = inspect.signature(train.train_ear_fc22)
        self.assertAlmostEqual(tr_sig.parameters["sc_ctc_weight"].default, 0.15)
        self.assertEqual(tr_sig.parameters["aug_start_step"].default, 2000)
        self.assertAlmostEqual(tr_sig.parameters["acoustic_aug_prob"].default, 0.0)
        self.assertIsNone(tr_sig.parameters["warmup_steps"].default)
        self.assertIsNone(tr_sig.parameters["min_lr"].default)

        # Verify model.py supports configurable sc_ctc_layers via AST check
        model_src = (REPO_ROOT / "shobdo_ear" / "model.py").read_text(encoding="utf-8")
        self.assertIn("sc_ctc_layers: tuple[int, ...] | None = None", model_src)
        self.assertIn("if (idx + 1) in self.sc_ctc_layers:", model_src)

        try:
            import random
            import torch
            from shobdo_ear import EarConfig
            from shobdo_ear.model import ShobdoEarFC22
        except ImportError:
            return

        # If PyTorch is available, verify 0 extra params, 3 inter outputs, streaming parity, and VTLP/EQ aug
        m_v1 = ShobdoEarFC22(EarConfig(sc_ctc_layers=(5, 10))).eval()
        m_v2 = ShobdoEarFC22(EarConfig(sc_ctc_layers=(4, 8, 12))).eval()
        self.assertEqual(
            sum(p.numel() for p in m_v1.parameters()),
            sum(p.numel() for p in m_v2.parameters()),
        )
        with torch.no_grad():
            mel = torch.randn(1, 64, 80)
            lp, inter = m_v2(mel, return_inter=True)
            self.assertEqual(len(inter), 3)
            self.assertEqual(tuple(lp.shape), (1, 8, 1025))
            # Streaming vs offline parity for 3-depth SC-CTC
            sh = m_v2.config.cache_shapes()
            ck, cv, cc, cl = (torch.zeros(*sh[k]) for k in ("cache_k", "cache_v", "cache_conv", "cache_len"))
            cs1, cs2, cs3 = (torch.zeros(*sh[k]) for k in ("cache_s1", "cache_s2", "cache_s3"))
            parts = []
            for s in range(0, 64, 32):
                lc, ck, cv, cc, cl, cs1, cs2, cs3 = m_v2(mel[:, s : s + 32, :], ck, cv, cc, cl, cs1, cs2, cs3)
                parts.append(lc)
            self.assertLess(float((lp - torch.cat(parts, dim=1)).abs().max().item()), 1e-3)

            bmel = torch.randn(2, 48, 80)
            bmel[0, 32:, :] = 0.0
            aug = train.apply_acoustic_robustness_mel(bmel, random.Random(42), valid_lens=[32, 48], prob=1.0)
            self.assertEqual(tuple(aug.shape), (2, 48, 80))
            self.assertEqual(float(aug[0, 32:, :].abs().max().item()), 0.0)
            self.assertTrue(torch.isfinite(aug).all())


class TestEarV20CorporaStatsAndSchedule(unittest.TestCase):
    def test_ben10_folder1_folder2_and_common_voice_parsers_and_antileak(self) -> None:
        from scripts.antileak_global import assert_zero_leakage, filter_leaked_train_rows
        from scripts.autoresearch_ear_scale import (
            clean_ben10_transcript,
            parse_ben10_csv_rows,
            parse_common_voice_tsv_exclusions,
            parse_common_voice_tsv_stream,
            sort_cv_other_tars,
        )

        # 1. Ben-10 parser reads folder_1 + folder_2, strips <> tags, dedupes, excludes valid/
        self.assertEqual(clean_ben10_transcript("<> ভালোই   লাগছে।"), "ভালোই লাগছে।")
        wav_map = {
            "f1_a.wav": "train/folder_1/f1_a.wav",
            "f2_b.wav": "train/folder_2/f2_b.wav",
            "val_c.wav": "valid/val_c.wav",
        }
        csv1 = "file_name,transcripts,district\nf1_a.wav,<> বাংলা প্রথম বাক্য,barishal\nval_c.wav,হেল্ডআউট বাক্য,dhaka\n"
        csv2 = "file_name,transcripts,district\nf1_a.wav,<> বাংলা প্রথম বাক্য,barishal\nf2_b.wav,সিলেটের দ্বিতীয় বাক্য,sylhet\n"
        cands = parse_ben10_csv_rows([csv1, csv2], wav_map, max_chars=400)
        self.assertEqual(len(cands), 2)
        self.assertEqual({rel for rel, _ in cands}, {"train/folder_1/f1_a.wav", "train/folder_2/f2_b.wav"})
        self.assertNotIn("valid/val_c.wav", {rel for rel, _ in cands})

        # 2. CommonVoice 17.0 TSV exclusion + quality filter + numeric tar sorting
        ex_paths, ex_sents = parse_common_voice_tsv_exclusions([
            "client_id\tpath\tsentence_id\tsentence\tup_votes\tdown_votes",
            "c1\tcommon_voice_bn_999.mp3\ts1\tটেস্ট সেটের বাক্য।\t2\t0",
        ])
        self.assertIn("common_voice_bn_999.mp3", ex_paths)
        self.assertIn("টেস্ট সেটের বাক্য।", ex_sents)

        cv_rows = parse_common_voice_tsv_stream(
            [
                "client_id\tpath\tsentence_id\tsentence\tup_votes\tdown_votes",
                "c1\tcommon_voice_bn_999.mp3\ts1\tঅন্য বাক্য হলেও পাথ বাদ।\t3\t0",
                "c2\tcommon_voice_bn_100.mp3\ts2\tটেস্ট সেটের বাক্য।\t3\t0",
                "c3\tcommon_voice_bn_101.mp3\ts3\tখারাপ ডাউনভোট ক্লিপ।\t2\t1",
                "c4\tcommon_voice_bn_102.mp3\ts4\tOnly English text ignored\t2\t0",
                "c5\tcommon_voice_bn_103.mp3\ts5\tবাংলা ভাষা আমাদের গর্ব।\t2\t0",
                "c6\tcommon_voice_bn_104.mp3\ts6\tবাংলা ভাষা আমাদের গর্ব।\t1\t0",
                "c7\tcommon_voice_bn_105.mp3\ts7\tবাংলা ভাষা আমাদের গর্ব।\t1\t0",
            ],
            excluded_paths=ex_paths,
            excluded_sentences=ex_sents,
            min_up_votes=1,
            max_down_votes=0,
            max_per_sentence=2,
        )
        self.assertEqual(set(cv_rows.keys()), {"common_voice_bn_103.mp3", "common_voice_bn_104.mp3"})

        tars = sort_cv_other_tars([
            "audio/bn/train/bn_train_0.tar",
            "audio/bn/other/bn_other_10.tar",
            "audio/bn/other/bn_other_2.tar",
            "audio/bn/other/bn_other_0.tar",
            "audio/bn/test/bn_test_0.tar",
        ])
        self.assertEqual(
            tars,
            ["audio/bn/other/bn_other_0.tar", "audio/bn/other/bn_other_2.tar", "audio/bn/other/bn_other_10.tar"],
        )

        # 3. Anti-leakage scrubs overlapping heldout sentences cleanly across CV17 + Ben-10
        held = [{"src": "বাংলা ভাষা আমাদের গর্ব।", "tgt": "বাংলা ভাষা আমাদের গর্ব।"}]
        tr = [
            {"src": txt, "tgt": txt}
            for txt in ["বাংলা ভাষা আমাদের গর্ব।", "সিলেটের নতুন পরিষ্কার বাক্য আজকের।"]
        ]
        clean, scrub = filter_leaked_train_rows(tr, held, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
        self.assertEqual(len(clean), 1)
        self.assertEqual(scrub["exact_dropped"], 1)
        self.assertEqual(assert_zero_leakage(clean, held, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")["violations"], 0)

    def test_stratified_mel_stats_balanced_bpe_cosine_lr_and_top8_swa(self) -> None:
        from scripts.autoresearch_ear_scale import compute_stratified_mel_stats, select_stratified_stat_items
        from scripts.autoresearch_ear_v13 import (
            build_balanced_bpe_corpus_texts,
            compute_cosine_lr,
            compute_swa_tail_steps,
            parse_sc_ctc_layers,
        )

        # Skewed multi-source pool: 2500 SUBAK + 500 IndicTTS + 500 Ben-10 + 1500 CommonVoice + 200 Replay
        pool = (
            [{"mel": [[0.0, 10.0]] * 2, "text": f"সুবাক {i}", "source": "subakko"} for i in range(2500)]
            + [{"mel": [[4.0, 14.0]] * 2, "text": f"ইন্ডিক {i}", "source": "indictts"} for i in range(500)]
            + [{"mel": [[8.0, 18.0]] * 2, "text": f"বেনটেন {i}", "source": "ben10"} for i in range(500)]
            + [{"mel": [[12.0, 22.0]] * 2, "text": f"কমনভয়েস {i}", "source": "common_voice"} for i in range(1500)]
            + [{"mel": [[99.0, 99.0]] * 2, "text": f"রিপ্লে {i}", "source": "voice_v2_replay_bd"} for i in range(200)]
        )
        sel, counts = select_stratified_stat_items(pool, total_n=3000)
        self.assertEqual(len(sel), 3000)
        self.assertNotIn("voice_replay", counts)
        self.assertEqual(counts, {"ben10": 500, "common_voice": 1000, "indictts": 500, "subakko": 1000})

        mean_v, inv_std_v, summary = compute_stratified_mel_stats(pool, total_n=3000)
        self.assertEqual(summary["total_clips"], 3000)
        self.assertEqual(summary["total_frames"], 6000)
        # Expected weighted mean of bin 0: (1000*0 + 500*4 + 500*8 + 1000*12) / 3000 = 18000 / 3000 = 6.0
        self.assertAlmostEqual(float(mean_v[0]), 6.0, places=4)
        self.assertAlmostEqual(float(mean_v[1]), 16.0, places=4)
        self.assertGreater(float(inv_std_v[0]), 0.0)

        # Balanced BPE-1024 corpus boosts smaller real domains cleanly and caps replay <= 10%
        bpe_lines, bpe_info = build_balanced_bpe_corpus_texts(pool, max_per_source=2500, max_repeat=4, replay_max_share=0.10)
        self.assertEqual(bpe_info["per_source"]["subakko"], 2500)
        self.assertEqual(bpe_info["per_source"]["common_voice"], 2500)
        self.assertEqual(bpe_info["per_source"]["indictts"], 2000)  # 500 * 4x cap
        self.assertEqual(bpe_info["per_source"]["ben10"], 2000)
        self.assertLessEqual(bpe_info["per_source"]["voice_replay"] / float(len(bpe_lines)), 0.105)

        # Cosine LR schedule: 2.0e-3 -> 5e-5 with warmup=2000 over 80,000 steps
        self.assertAlmostEqual(compute_cosine_lr(0, 80000, peak_lr=2.0e-3, min_lr=5e-5, warmup_steps=2000), 1e-6, places=9)
        self.assertAlmostEqual(compute_cosine_lr(1999, 80000, peak_lr=2.0e-3, min_lr=5e-5, warmup_steps=2000), 2.0e-3, places=9)
        self.assertAlmostEqual(compute_cosine_lr(41000, 80000, peak_lr=2.0e-3, min_lr=5e-5, warmup_steps=2000), 1.025e-3, places=5)
        self.assertAlmostEqual(compute_cosine_lr(80000, 80000, peak_lr=2.0e-3, min_lr=5e-5, warmup_steps=2000), 5e-5, places=9)

        # Top-8 tail SWA steps + SC-CTC layer parser validation
        tails8 = compute_swa_tail_steps(80000, 8)
        self.assertEqual(len(tails8), 8)
        self.assertEqual(tails8[0], 64000)
        self.assertEqual(tails8[-1], 80000)
        self.assertEqual(tails8, sorted(set(tails8)))
        self.assertEqual(parse_sc_ctc_layers("4, 8, 12"), (4, 8, 12))
        with self.assertRaises(ValueError):
            parse_sc_ctc_layers("0,14")


class TestEarV20PresetBackwardCompatAndDryRun(unittest.TestCase):
    def test_exp_ear_010_h100_preset_and_backward_compat_presets(self) -> None:
        from scripts.autoresearch_ear_v13 import EAR_PRESETS, build_ear_v13_plan, parse_args

        for pname in ("exp_ear_007_a100", "exp_ear_008_a100", "exp_ear_010_h100"):
            self.assertIn(pname, EAR_PRESETS)

        # EXP-EAR-010 H100/A100 v2.0 frontier args & plan
        a10 = parse_args(["--preset", "exp_ear_010_h100"])
        self.assertEqual(a10.exp_id, "EXP-EAR-010")
        self.assertEqual(a10.revision, "v2.0")
        self.assertEqual(a10.subak_shards, 47)
        self.assertEqual(a10.subak_cap, 0)
        self.assertEqual(a10.ben10_cap, 15000)
        self.assertEqual(a10.common_voice_cap, 45000)
        self.assertAlmostEqual(a10.max_sec, 20.0)
        self.assertAlmostEqual(a10.target_hours, 0.0)
        self.assertEqual(a10.batch_size, 64)
        self.assertEqual(a10.steps, 80000)
        self.assertAlmostEqual(a10.lr, 2.0e-3)
        self.assertAlmostEqual(a10.min_lr, 5.0e-5)
        self.assertEqual(a10.warmup_steps, 2000)
        self.assertAlmostEqual(a10.ema_decay, 0.9995)
        self.assertEqual(a10.swa_tail_k, 8)
        self.assertEqual(a10.spec_aug_start_step, 1500)
        self.assertEqual(a10.aug_start_step, 2000)
        self.assertAlmostEqual(a10.acoustic_aug_prob, 0.65)
        self.assertEqual(a10.rir_prob, 0.0)
        self.assertEqual(a10.sc_ctc_layers, (4, 8, 12))
        self.assertAlmostEqual(a10.sc_ctc_weight, 0.30)
        self.assertAlmostEqual(a10.max_minutes, 175.0)
        self.assertEqual(a10.mel_stat_samples, 3000)
        self.assertTrue(a10.balanced_bpe_vocab)

        # Explicit CLI override beats preset cleanly
        a10_ov = parse_args(["--preset", "exp_ear_010_h100", "--steps", "40000", "--sc-ctc-layers", "5,10", "--common-voice-cap", "20000"])
        self.assertEqual(a10_ov.steps, 40000)
        self.assertEqual(a10_ov.sc_ctc_layers, (5, 10))
        self.assertEqual(a10_ov.common_voice_cap, 20000)

        # EXP-EAR-008 preset remains 100% backward compatible
        a08 = parse_args(["--preset", "exp_ear_008_a100"])
        self.assertEqual(a08.exp_id, "EXP-EAR-008")
        self.assertEqual(a08.subak_shards, 47)
        self.assertEqual(a08.steps, 42000)
        self.assertEqual(a08.sc_ctc_layers, (5, 10))
        self.assertAlmostEqual(a08.sc_ctc_weight, 0.15)
        self.assertEqual(a08.common_voice_cap, 0)

        plan = build_ear_v13_plan(gpu_name="NVIDIA H100 80GB HBM3", preset="exp_ear_010_h100")
        self.assertEqual(plan["experiment_id"], "EXP-EAR-010")
        self.assertEqual(plan["revision"], "v2.0")
        self.assertEqual(plan["training"]["precision"], "bf16")
        self.assertTrue(plan["training"]["cold_start"])
        self.assertEqual(plan["architecture"]["sc_ctc_layers"], [4, 8, 12])
        self.assertAlmostEqual(plan["architecture"]["sc_ctc_weight"], 0.30)
        self.assertEqual(plan["data_scale"]["common_voice_cap"], 45000)
        self.assertEqual(plan["data_scale"]["ben10_cap"], 15000)
        self.assertEqual(plan["data_scale"]["subak_shards"], 47)

    def test_cli_dry_run_exp_ear_010_h100(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_ear_v13.py"), "--preset", "exp_ear_010_h100", "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"EXP-EAR-010 --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
        js = json.loads(proc.stdout)
        self.assertEqual(js["mode"], "dry_run")
        self.assertEqual(js["experiment_id"], "EXP-EAR-010")
        self.assertEqual(js["preset"], "exp_ear_010_h100")
        self.assertEqual(js["revision"], "v2.0")
        self.assertTrue(js["provenance"]["ok"])
        self.assertEqual(js["ear_v20_self_check"]["sc_ctc_layers"], [4, 8, 12])
        self.assertAlmostEqual(js["ear_v20_self_check"]["sc_ctc_weight"], 0.30)
        self.assertEqual(js["ear_v20_self_check"]["swa_tail_k"], 8)
        self.assertAlmostEqual(js["ear_v20_self_check"]["cosine_lr"]["warmup_peak"], 2.0e-3)
        self.assertAlmostEqual(js["ear_v20_self_check"]["cosine_lr"]["end"], 5.0e-5)
        self.assertTrue(js["ear_v20_self_check"]["ben10_and_cv17_parsers_ok"])
        self.assertEqual(js["gates_self_check"]["pass_case_status"], "KEEP")
        self.assertEqual(js["gates_self_check"]["fail_case_status"], "DISCARD")


if __name__ == "__main__":
    unittest.main()
