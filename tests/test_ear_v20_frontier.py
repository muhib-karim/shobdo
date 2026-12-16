"""Unit tests for Shobdo Ear v2.0 Frontier (EXP-EAR-010)."""

from __future__ import annotations

import ast
import inspect
import json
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


class TestEarV20ProvenanceAndBudgets(unittest.TestCase):
    def test_common_voice_17_registered_and_zero_provenance_violations(self) -> None:
        from scripts.antileak_global import assert_registered_source
        from scripts.autoresearch_ear_scale import VERIFIED_PUBLIC_CORPORA as SCALE_CORPORA
        from scripts.autoresearch_ear_v13 import VERIFIED_PUBLIC_CORPORA as V13_CORPORA, verify_ear_v13_provenance
        from scripts.verify_provenance import verify_registry_and_ast

        ent = assert_registered_source("fsicoli/common_voice_17_0", require_distillation=True)
        self.assertEqual((ent["spdx"], ent["kind"]), ("CC0-1.0", "dataset"))
        self.assertIn("fsicoli/common_voice_17_0", SCALE_CORPORA)
        self.assertIn("fsicoli/common_voice_17_0", V13_CORPORA)
        with self.assertRaises(ValueError):
            assert_registered_source("openslr.org/53")
        prov = verify_ear_v13_provenance()
        self.assertEqual((prov["ok"], prov["entries"]["fsicoli/common_voice_17_0"]["spdx"], verify_registry_and_ast(REPO_ROOT)["violations"]),
                         (True, "CC0-1.0", []))

    def test_shobdo_ear_loc_cap_and_streaming_abi_preserved(self) -> None:
        from shobdo_ear import EarConfig

        py_files = sorted((REPO_ROOT / "shobdo_ear").glob("*.py"))
        self.assertLessEqual(sum(len(p.read_text(encoding="utf-8").splitlines()) for p in py_files), 1500)
        with tempfile.TemporaryDirectory() as td:
            for p in py_files:
                ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
                py_compile.compile(str(p), cfile=str(Path(td) / (p.stem + ".pyc")), doraise=True)
        c1, c2 = EarConfig(), EarConfig(sc_ctc_layers=(4, 8, 12))
        self.assertEqual((c1.sc_ctc_layers, c2.sc_ctc_layers, c1.num_layers, c2.num_layers, c1.cache_shapes(), c1.cache_ram_bytes(2)),
                         ((5, 10), (4, 8, 12), 14, 14, c2.cache_shapes(), c2.cache_ram_bytes(2)))

    def test_train_and_model_v20_signatures_and_optional_torch_checks(self) -> None:
        from shobdo_ear import train

        self.assertAlmostEqual(inspect.signature(train.compute_sc_ctc_loss).parameters["sc_ctc_weight"].default, 0.15)
        self.assertAlmostEqual(inspect.signature(train.vtlp_warp_mel).parameters["f_hi"].default, 0.85)
        aug_sig = inspect.signature(train.apply_acoustic_robustness_mel)
        self.assertEqual(aug_sig.parameters["vtlp_range"].default, (0.90, 1.10))
        self.assertAlmostEqual(aug_sig.parameters["prob"].default, 0.65)
        tr_sig = inspect.signature(train.train_ear_fc22)
        self.assertAlmostEqual(tr_sig.parameters["sc_ctc_weight"].default, 0.15)
        self.assertEqual((tr_sig.parameters["aug_start_step"].default, tr_sig.parameters["warmup_steps"].default, tr_sig.parameters["min_lr"].default),
                         (2000, None, None))
        self.assertAlmostEqual(tr_sig.parameters["acoustic_aug_prob"].default, 0.0)

        model_src = (REPO_ROOT / "shobdo_ear" / "model.py").read_text(encoding="utf-8")
        self.assertTrue("sc_ctc_layers: tuple[int, ...] | None = None" in model_src and "if (idx + 1) in self.sc_ctc_layers:" in model_src)

        try:
            import torch
            from shobdo_ear import EarConfig
            from shobdo_ear.model import ShobdoEarFC22
        except ImportError:
            return

        m1, m2 = ShobdoEarFC22(EarConfig(sc_ctc_layers=(5, 10))).eval(), ShobdoEarFC22(EarConfig(sc_ctc_layers=(4, 8, 12))).eval()
        self.assertEqual(sum(p.numel() for p in m1.parameters()), sum(p.numel() for p in m2.parameters()))
        with torch.no_grad():
            mel = torch.randn(1, 64, 80)
            lp, inter = m2(mel, return_inter=True)
            self.assertEqual((len(inter), tuple(lp.shape)), (3, (1, 8, 1025)))
            sh = m2.config.cache_shapes()
            ck, cv, cc, cl, cs1, cs2, cs3 = (torch.zeros(*sh[k]) for k in ("cache_k", "cache_v", "cache_conv", "cache_len", "cache_s1", "cache_s2", "cache_s3"))
            parts = []
            for s in range(0, 64, 32):
                lc, ck, cv, cc, cl, cs1, cs2, cs3 = m2(mel[:, s:s + 32, :], ck, cv, cc, cl, cs1, cs2, cs3)
                parts.append(lc)
            self.assertLess(float((lp - torch.cat(parts, dim=1)).abs().max().item()), 1e-3)
            bmel = torch.randn(2, 48, 80)
            bmel[0, 32:, :] = 0.0
            aug = train.apply_acoustic_robustness_mel(bmel, random.Random(42), valid_lens=[32, 48], prob=1.0)
            self.assertEqual((tuple(aug.shape), float(aug[0, 32:, :].abs().max().item()), bool(torch.isfinite(aug).all())), ((2, 48, 80), 0.0, True))


class TestEarV20CorporaStatsAndSchedule(unittest.TestCase):
    def test_ben10_folder1_folder2_and_common_voice_parsers_and_antileak(self) -> None:
        from scripts.antileak_global import assert_zero_leakage, filter_leaked_train_rows
        from scripts.autoresearch_ear_scale import (
            clean_ben10_transcript, parse_ben10_csv_rows, parse_common_voice_tsv_exclusions, parse_common_voice_tsv_stream, sort_cv_other_tars,
        )

        self.assertEqual(clean_ben10_transcript("<> ভালোই   লাগছে।"), "ভালোই লাগছে।")
        cands = parse_ben10_csv_rows(
            ["file_name,transcripts,district\nf1_a.wav,<> বাংলা প্রথম বাক্য,barishal\nval_c.wav,হেল্ডআউট বাক্য,dhaka\n",
             "file_name,transcripts,district\nf1_a.wav,<> বাংলা প্রথম বাক্য,barishal\nf2_b.wav,সিলেটের দ্বিতীয় বাক্য,sylhet\n"],
            {"f1_a.wav": "train/folder_1/f1_a.wav", "f2_b.wav": "train/folder_2/f2_b.wav", "val_c.wav": "valid/val_c.wav"}, max_chars=400,
        )
        self.assertEqual((len(cands), {r for r, _ in cands}), (2, {"train/folder_1/f1_a.wav", "train/folder_2/f2_b.wav"}))

        ex_p, ex_s = parse_common_voice_tsv_exclusions(["client_id\tpath\tsentence_id\tsentence\tup_votes\tdown_votes",
                                                      "c1\tcommon_voice_bn_999.mp3\ts1\tটেস্ট সেটের বাক্য।\t2\t0"])
        self.assertTrue("common_voice_bn_999.mp3" in ex_p and "টেস্ট সেটের বাক্য।" in ex_s)
        cv_rows = parse_common_voice_tsv_stream([
            "client_id\tpath\tsentence_id\tsentence\tup_votes\tdown_votes",
            "c1\tcommon_voice_bn_999.mp3\ts1\tঅন্য বাক্য হলেও পাথ বাদ।\t3\t0",
            "c2\tcommon_voice_bn_100.mp3\ts2\tটেস্ট সেটের বাক্য।\t3\t0",
            "c3\tcommon_voice_bn_101.mp3\ts3\tখারাপ ডাউনভোট ক্লিপ।\t2\t1",
            "c4\tcommon_voice_bn_102.mp3\ts4\tOnly English text ignored\t2\t0",
            "c5\tcommon_voice_bn_103.mp3\ts5\tবাংলা ভাষা আমাদের গর্ব।\t2\t0",
            "c6\tcommon_voice_bn_104.mp3\ts6\tবাংলা ভাষা আমাদের গর্ব।\t1\t0",
            "c7\tcommon_voice_bn_105.mp3\ts7\tবাংলা ভাষা আমাদের গর্ব।\t1\t0",
        ], excluded_paths=ex_p, excluded_sentences=ex_s, min_up_votes=1, max_down_votes=0, max_per_sentence=2)
        self.assertEqual(set(cv_rows.keys()), {"common_voice_bn_103.mp3", "common_voice_bn_104.mp3"})
        self.assertEqual(sort_cv_other_tars(["audio/bn/train/bn_train_0.tar", "audio/bn/other/bn_other_10.tar",
                                            "audio/bn/other/bn_other_2.tar", "audio/bn/other/bn_other_0.tar", "audio/bn/test/bn_test_0.tar"]),
                         ["audio/bn/other/bn_other_0.tar", "audio/bn/other/bn_other_2.tar", "audio/bn/other/bn_other_10.tar"])

        held = [{"src": "বাংলা ভাষা আমাদের গর্ব।", "tgt": "বাংলা ভাষা আমাদের গর্ব।"}]
        tr = [{"src": t, "tgt": t} for t in ("বাংলা ভাষা আমাদের গর্ব।", "সিলেটের নতুন পরিষ্কার বাক্য আজকের।")]
        clean, scrub = filter_leaked_train_rows(tr, held, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
        self.assertEqual((len(clean), scrub["exact_dropped"],
                          assert_zero_leakage(clean, held, blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")["violations"]), (1, 1, 0))

    def test_stratified_mel_stats_balanced_bpe_cosine_lr_and_top8_swa(self) -> None:
        from scripts.autoresearch_ear_scale import compute_stratified_mel_stats, select_stratified_stat_items
        from scripts.autoresearch_ear_v13 import build_balanced_bpe_corpus_texts, compute_cosine_lr, compute_swa_tail_steps, parse_sc_ctc_layers

        pool = ([{"mel": [[0.0, 10.0]] * 2, "text": f"সুবাক {i}", "source": "subakko"} for i in range(2500)]
                + [{"mel": [[4.0, 14.0]] * 2, "text": f"ইন্ডিক {i}", "source": "indictts"} for i in range(500)]
                + [{"mel": [[8.0, 18.0]] * 2, "text": f"বেনটেন {i}", "source": "ben10"} for i in range(500)]
                + [{"mel": [[12.0, 22.0]] * 2, "text": f"কমনভয়েস {i}", "source": "common_voice"} for i in range(1500)]
                + [{"mel": [[99.0, 99.0]] * 2, "text": f"রিপ্লে {i}", "source": "voice_v2_replay_bd"} for i in range(200)])
        sel, counts = select_stratified_stat_items(pool, total_n=3000)
        self.assertEqual((len(sel), "voice_replay" not in counts, counts), (3000, True, {"ben10": 500, "common_voice": 1000, "indictts": 500, "subakko": 1000}))

        mean_v, inv_std_v, s = compute_stratified_mel_stats(pool, total_n=3000)
        self.assertEqual((s["total_clips"], s["total_frames"]), (3000, 6000))
        self.assertAlmostEqual(float(mean_v[0]), 6.0, places=4)
        self.assertAlmostEqual(float(mean_v[1]), 16.0, places=4)
        self.assertGreater(float(inv_std_v[0]), 0.0)

        bpe_lines, bpe_info = build_balanced_bpe_corpus_texts(pool, max_per_source=2500, max_repeat=4, replay_max_share=0.10)
        self.assertEqual((bpe_info["per_source"]["subakko"], bpe_info["per_source"]["common_voice"],
                          bpe_info["per_source"]["indictts"], bpe_info["per_source"]["ben10"]), (2500, 2500, 2000, 2000))
        self.assertLessEqual(bpe_info["per_source"]["voice_replay"] / float(len(bpe_lines)), 0.105)

        for st, exp, pl in ((0, 1e-6, 9), (1999, 2.0e-3, 9), (41000, 1.025e-3, 5), (80000, 5e-5, 9)):
            self.assertAlmostEqual(compute_cosine_lr(st, 80000, peak_lr=2.0e-3, min_lr=5e-5, warmup_steps=2000), exp, places=pl)
        tails8 = compute_swa_tail_steps(80000, 8)
        self.assertEqual((len(tails8), tails8[0], tails8[-1], tails8, parse_sc_ctc_layers("4, 8, 12")), (8, 64000, 80000, sorted(set(tails8)), (4, 8, 12)))
        with self.assertRaises(ValueError):
            parse_sc_ctc_layers("0,14")


class TestEarV20PresetBackwardCompatAndDryRun(unittest.TestCase):
    def test_exp_ear_010_h100_preset_and_backward_compat_presets(self) -> None:
        from scripts.autoresearch_ear_v13 import EAR_PRESETS, build_ear_v13_plan, parse_args

        self.assertTrue({"exp_ear_007_a100", "exp_ear_008_a100", "exp_ear_010_h100"}.issubset(EAR_PRESETS))
        a10 = parse_args(["--preset", "exp_ear_010_h100"])
        self.assertEqual((a10.exp_id, a10.revision, a10.subak_shards, a10.subak_cap, a10.ben10_cap, a10.common_voice_cap,
                          a10.batch_size, a10.steps, a10.warmup_steps, a10.swa_tail_k, a10.spec_aug_start_step,
                          a10.aug_start_step, a10.rir_prob, a10.sc_ctc_layers, a10.mel_stat_samples, a10.balanced_bpe_vocab),
                         ("EXP-EAR-010", "v2.0", 47, 0, 15000, 45000, 64, 80000, 2000, 8, 1500, 2000, 0.0, (4, 8, 12), 3000, True))
        for a, b in ((a10.max_sec, 20.0), (a10.target_hours, 0.0), (a10.lr, 2.0e-3), (a10.min_lr, 5e-5),
                     (a10.ema_decay, 0.9995), (a10.acoustic_aug_prob, 0.65), (a10.sc_ctc_weight, 0.30), (a10.max_minutes, 175.0)):
            self.assertAlmostEqual(a, b)

        ov = parse_args(["--preset", "exp_ear_010_h100", "--steps", "40000", "--sc-ctc-layers", "5,10", "--common-voice-cap", "20000"])
        self.assertEqual((ov.steps, ov.sc_ctc_layers, ov.common_voice_cap), (40000, (5, 10), 20000))
        a08 = parse_args(["--preset", "exp_ear_008_a100"])
        self.assertEqual((a08.exp_id, a08.subak_shards, a08.steps, a08.sc_ctc_layers, a08.common_voice_cap), ("EXP-EAR-008", 47, 42000, (5, 10), 0))
        self.assertAlmostEqual(a08.sc_ctc_weight, 0.15)

        plan = build_ear_v13_plan(gpu_name="NVIDIA H100 80GB HBM3", preset="exp_ear_010_h100")
        self.assertEqual((plan["experiment_id"], plan["revision"], plan["training"]["precision"], plan["training"]["cold_start"],
                          plan["architecture"]["sc_ctc_layers"], plan["data_scale"]["common_voice_cap"],
                          plan["data_scale"]["ben10_cap"], plan["data_scale"]["subak_shards"]),
                         ("EXP-EAR-010", "v2.0", "bf16", True, [4, 8, 12], 45000, 15000, 47))
        self.assertAlmostEqual(plan["architecture"]["sc_ctc_weight"], 0.30)

    def test_cli_dry_run_exp_ear_010_h100(self) -> None:
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_ear_v13.py"), "--preset", "exp_ear_010_h100", "--dry-run"],
                              cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        js = json.loads(proc.stdout)
        ec = js["ear_v20_self_check"]
        self.assertEqual((js["mode"], js["experiment_id"], js["preset"], js["revision"], js["provenance"]["ok"],
                          ec["sc_ctc_layers"], ec["swa_tail_k"], ec["ben10_and_cv17_parsers_ok"],
                          js["gates_self_check"]["pass_case_status"], js["gates_self_check"]["fail_case_status"]),
                         ("dry_run", "EXP-EAR-010", "exp_ear_010_h100", "v2.0", True, [4, 8, 12], 8, True, "KEEP", "DISCARD"))
        self.assertAlmostEqual(ec["sc_ctc_weight"], 0.30)
        self.assertAlmostEqual(ec["cosine_lr"]["warmup_peak"], 2.0e-3)
        self.assertAlmostEqual(ec["cosine_lr"]["end"], 5.0e-5)


if __name__ == "__main__":
    unittest.main()
