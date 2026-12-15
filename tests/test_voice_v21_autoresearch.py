"""Pure-Python unit tests for EXP-VOICE-002 (Shobdo Voice v2.1 AutoResearch): speaker purity, YouTube exclusion, leakage-free splits, decoupled schedules, gates, and syntax."""

from __future__ import annotations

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

from scripts.antileak_global import canon_text
from scripts.autoresearch_voice_v21 import (
    DEFAULT_MAX_NEW_TOKENS,
    build_voice_v21_plan,
    check_voice_v21_gates,
    cosine_learning_rate,
    decoupled_gan_ramp,
    decoupled_teacher_probability,
    extract_subak_speaker_key,
    is_allowed_subak_row_strict,
    select_dominant_subak_speakers,
    select_swa_candidates,
    split_multi_locale_leakage_free,
)
from shobdo_voice.ingest import is_allowed_subak_row
from shobdo_voice.sampler import SpeakerBalancedBucketSampler


class TestVoiceV21SpeakerSelectionAndYouTubeExclusion(unittest.TestCase):
    def test_youtube_exclusion_blocks_all_yt_variants(self) -> None:
        bad_rows = [
            {"file_path": "youtube/spk01/001.wav", "id": "1"},
            {"path": "subak/yt_split/clip_02.flac", "id": "2"},
            {"subset": "YouTube_12h", "file_path": "studio/a.wav", "id": "3"},
            {"source": "yt-scrape", "file_path": "read/b.wav", "id": "4"},
            {"file_path": "data/yt/clip_05.wav", "id": "5"},
            {"audio": {"path": "clips/youtu.be_abc.wav"}, "id": "6"},
        ]
        for row in bad_rows:
            self.assertFalse(is_allowed_subak_row_strict(row), f"Expected YouTube exclusion for {row}")
        self.assertTrue(is_allowed_subak_row({"path": "studio/spk_f01/utt_001.wav", "id": "ok_1"}))
        self.assertTrue(is_allowed_subak_row_strict({"file_path": "studio/spk_f01/utt_001.wav", "id": "ok_1"}))

    def test_metadata_speaker_key_extraction_distinguishes_numbered_speakers(self) -> None:
        self.assertEqual(extract_subak_speaker_key({"speaker_id": "subak_f03"}), "subak_f03")
        self.assertEqual(extract_subak_speaker_key({"file_path": "studio/spk_03/utt_0001.wav"}), "spk_03")
        self.assertEqual(extract_subak_speaker_key({"file_path": "train/spk_03_00045.wav"}), "spk_03")
        self.assertEqual(extract_subak_speaker_key({"file_path": "train/spk_04_00045.wav"}), "spk_04")
        self.assertEqual(extract_subak_speaker_key({"file_path": "read/F07_0012.flac"}), "F07")
        self.assertIsNone(extract_subak_speaker_key({"file_path": "audio/000012.wav"}))
        self.assertIsNone(extract_subak_speaker_key({"file_path": "studio/utt_00012.wav"}))
        self.assertIsNone(extract_subak_speaker_key({"speaker_id": "unknown", "file_path": "clip_0099.wav"}))

    def test_metadata_selection_picks_purest_dominant_speaker_and_rejects_impure_folder(self) -> None:
        rows: list[dict] = []
        # Pure dominant female speaker (50 clips, tight F0 & MFCC)
        for i in range(50):
            rows.append({
                "id": f"f_pure_{i}",
                "file_path": f"studio/spk_f01/utt_{i:04d}.wav",
                "text": f"ঢাকা শহরের সকালের রোদ সুন্দর {i}",
                "median_f0_hz": 212.0 + (i % 5) * 1.1,
                "spectral_centroid_hz": 1820.0 + (i % 4) * 12.0,
                "mfcc": [1.8, -0.9, 0.5, 0.1],
            })
        # Smaller pure female speaker (30 clips)
        for i in range(30):
            rows.append({
                "id": f"f_small_{i}",
                "file_path": f"studio/spk_f02/utt_{i:04d}.wav",
                "text": f"চট্টগ্রাম বন্দরের জাহাজ ছাড়ল {i}",
                "median_f0_hz": 248.0 + (i % 4) * 1.0,
                "spectral_centroid_hz": 2150.0 + (i % 3) * 10.0,
                "mfcc": [-1.2, 1.4, -0.6, 0.3],
            })
        # Impure mixed female folder with MORE clips (80 clips) but huge F0 spread (> 4.5 semitones IQR)
        for i in range(80):
            f0 = 175.0 if i % 2 == 0 else 285.0
            rows.append({
                "id": f"f_mixed_{i}",
                "file_path": f"studio/mixed_batch/utt_{i:04d}.wav",
                "text": f"মিশ্র বক্তার বাক্য নম্বর {i}",
                "median_f0_hz": f0,
                "spectral_centroid_hz": 1400.0 if i % 2 == 0 else 2800.0,
                "mfcc": [2.5, -2.0, 1.5, -1.0] if i % 2 == 0 else [-2.5, 2.0, -1.5, 1.0],
            })
        # Pure dominant male speaker (45 clips)
        for i in range(45):
            rows.append({
                "id": f"m_pure_{i}",
                "file_path": f"studio/spk_m01/utt_{i:04d}.wav",
                "text": f"সিলেটের চা বাগানে বৃষ্টি পড়ছে {i}",
                "median_f0_hz": 122.0 + (i % 5) * 0.9,
                "spectral_centroid_hz": 1180.0 + (i % 4) * 10.0,
                "mfcc": [-1.5, 0.7, -0.4, 0.2],
            })
        # YouTube distractor clips claiming to be spk_f01
        for i in range(10):
            rows.append({
                "id": f"yt_{i}",
                "file_path": f"youtube/spk_f01/yt_{i:04d}.wav",
                "text": f"ইউটিউব নমুনা {i}",
                "median_f0_hz": 213.0,
                "spectral_centroid_hz": 1825.0,
                "mfcc": [1.8, -0.9, 0.5, 0.1],
            })

        res = select_dominant_subak_speakers(rows, min_bd_clips=40)
        self.assertEqual(res["summary"]["youtube_excluded"], 10)
        self.assertEqual(res["summary"]["bd_female"]["selection_mode"], "metadata")
        self.assertEqual(res["summary"]["bd_female"]["speaker_key"], "spk_f01")
        self.assertEqual(len(res["bd_female"]), 50)
        self.assertTrue(all(r["id"].startswith("f_pure_") for r in res["bd_female"]))

        self.assertEqual(res["summary"]["bd_male"]["selection_mode"], "metadata")
        self.assertEqual(res["summary"]["bd_male"]["speaker_key"], "spk_m01")
        self.assertEqual(len(res["bd_male"]), 45)
        self.assertTrue(all(r["id"].startswith("m_pure_") for r in res["bd_male"]))

    def test_acoustic_cluster_fallback_isolates_pure_speaker_deterministically(self) -> None:
        # Flat numeric paths with NO speaker_id -> forces F0 + spectral-centroid + MFCC clustering fallback
        rows: list[dict] = []
        speakers_spec = [
            # (true_spk, n, base_f0, base_sc, base_mfcc)
            ("true_fA", 42, 208.0, 1750.0, [2.2, -1.3, 0.8, -0.4, 0.6]),
            ("true_fB", 34, 244.0, 2380.0, [-1.8, 2.1, -1.1, 0.9, -0.7]),
            ("true_fC", 24, 184.0, 1460.0, [0.3, 0.4, 2.3, 1.5, -1.8]),
            ("true_mA", 40, 118.0, 1120.0, [-2.1, 1.2, -0.9, 0.6, -0.5]),
            ("true_mB", 30, 146.0, 1520.0, [1.7, -1.9, 1.4, -1.2, 0.9]),
            ("true_mC", 22, 96.0, 920.0, [0.2, 2.0, -2.2, -0.5, 1.7]),
        ]
        idx = 0
        for true_spk, count, f0, sc, mfcc in speakers_spec:
            for j in range(count):
                jitter = ((j % 5) - 2) * 0.6
                rows.append({
                    "id": f"row_{idx:05d}",
                    "file_path": f"audio/{idx:05d}.wav",
                    "true_spk": true_spk,
                    "text": f"বাংলা বাক্য {idx}",
                    "median_f0_hz": f0 + jitter,
                    "spectral_centroid_hz": sc + jitter * 12.0,
                    "mfcc": [m + ((j % 3) - 1) * 0.04 for m in mfcc],
                })
                idx += 1

        res1 = select_dominant_subak_speakers(rows, min_bd_clips=30)
        res2 = select_dominant_subak_speakers(list(reversed(rows)), min_bd_clips=30)

        # Deterministic regardless of input ordering
        self.assertEqual([r["id"] for r in res1["bd_female"]], [r["id"] for r in res2["bd_female"]])
        self.assertEqual([r["id"] for r in res1["bd_male"]], [r["id"] for r in res2["bd_male"]])

        self.assertEqual(res1["summary"]["bd_female"]["selection_mode"], "acoustic_cluster")
        self.assertEqual(res1["summary"]["bd_male"]["selection_mode"], "acoustic_cluster")
        self.assertTrue(res1["summary"]["bd_female"]["meets_min_bd_clips"])
        self.assertTrue(res1["summary"]["bd_male"]["meets_min_bd_clips"])

        # Purity check: dominant selected cluster must be >= 95% single true speaker (true_fA and true_mA)
        fem_true = [r["true_spk"] for r in res1["bd_female"]]
        mal_true = [r["true_spk"] for r in res1["bd_male"]]
        fem_purity = fem_true.count("true_fA") / max(len(fem_true), 1)
        mal_purity = mal_true.count("true_mA") / max(len(mal_true), 1)
        self.assertGreaterEqual(fem_purity, 0.95, f"Female cluster impure: {fem_true[:10]}")
        self.assertGreaterEqual(mal_purity, 0.95, f"Male cluster impure: {mal_true[:10]}")

    def test_speaker_balanced_oversampling_equalizes_bd_gradient_share(self) -> None:
        # Realistic skew: in_male=2000, in_female=1400, bd_female=500, bd_male=250
        speakers = ["in_male"] * 2000 + ["in_female"] * 1400 + ["bd_female"] * 500 + ["bd_male"] * 250
        lengths = [120] * 2000 + [115] * 1400 + [150] * 500 + [145] * 250
        sampler = SpeakerBalancedBucketSampler(lengths=lengths, speakers=speakers, frame_budget=4800, max_batch=32, seed=42)
        frames = {"in_male": 0, "in_female": 0, "bd_female": 0, "bd_male": 0}
        for _ in range(120):
            for idx in sampler.next():
                frames[speakers[idx]] += lengths[idx]
        total = sum(frames.values())
        for spk, f_cnt in frames.items():
            share = f_cnt / total
            self.assertAlmostEqual(share, 0.25, delta=0.03, msg=f"Imbalanced frame share for {spk}: {share:.4f}")


class TestVoiceV21LeakageFreeSplit(unittest.TestCase):
    def test_leakage_free_split_across_bn_in_and_bn_bd(self) -> None:
        # Build lexically distinct bn-IN + bn-BD corpus so non-duplicate utterances stay genuinely distinct
        names = ("রহিম", "করিম", "মিনা", "সালমা", "তানভীর", "নাদিয়া", "আরিফ", "ফারহানা", "সোহেল", "অনন্যা", "ইমরান", "তাসনিম")
        cities = ("কলকাতা", "হাওড়া", "দুর্গাপুর", "শিলিগুড়ি", "আসানসোল", "ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল", "রংপুর")
        topics = ("বিজ্ঞান", "সাহিত্য", "সঙ্গীত", "ইতিহাস", "ভূগোল", "অর্থনীতি", "কৃষি", "চিকিৎসা", "প্রকৌশল", "স্থাপত্য", "গণিত", "দর্শন")
        verbs = ("পড়ছে", "লিখছে", "গাইছে", "আঁকছে", "বলছে", "শুনছে", "ভাবছে", "খুঁজছে", "দেখছে", "শিখছে", "জানছে", "বুঝছে")
        times = ("ভোরে", "সকালে", "দুপুরে", "বিকেলে", "সন্ধ্যায়", "রাতে", "বর্ষায়", "শীতে", "বসন্তে", "শরতে", "গ্রীষ্মে")

        def _distinct_bn(idx: int, salt: int) -> str:
            a = names[(idx + salt * 3) % len(names)]
            b = cities[(idx * 5 + salt * 7) % len(cities)]
            c = topics[(idx * 7 + salt * 11) % len(topics)]
            d = verbs[(idx * 11 + salt * 5) % len(verbs)]
            e = times[(idx * 3 + salt * 2) % len(times)]
            return f"{e} {a} {b} থেকে {c} নিয়ে গভীরভাবে {d}।"

        bn_in_rows = []
        for i in range(140):
            bn_in_rows.append({
                "id": f"in_f_{i}",
                "voice_id": "in_female",
                "text": _distinct_bn(i, 1),
                "origin": "IndicTTS_Bengali",
            })
            bn_in_rows.append({
                "id": f"in_m_{i}",
                "voice_id": "in_male",
                "text": _distinct_bn(i, 2),
                "origin": "IndicTTS_Bengali",
            })

        bn_bd_rows = []
        for i in range(140):
            bn_bd_rows.append({
                "id": f"bd_f_{i}",
                "voice_id": "bd_female",
                "file_path": f"studio/spk_f01/utt_{i:04d}.wav",
                "text": _distinct_bn(i, 3),
                "origin": "SUBAK.KO",
            })
            bn_bd_rows.append({
                "id": f"bd_m_{i}",
                "voice_id": "bd_male",
                "file_path": f"studio/spk_m01/utt_{i:04d}.wav",
                "text": _distinct_bn(i, 4),
                "origin": "SUBAK.KO",
            })

        # Inject a YouTube row into bn_bd_rows -> must be dropped
        bn_bd_rows.append({
            "id": "bd_yt_bad",
            "voice_id": "bd_female",
            "file_path": "youtube/bad_clip.wav",
            "text": "এই ইউটিউব বাক্যটি অবশ্যই বাদ পড়বে।",
            "origin": "SUBAK.KO",
        })
        # Inject cross-locale exact duplicate sentence spoken by both in_male and bd_female
        shared_sentence = "বিজ্ঞান ও প্রযুক্তির উন্নতিতে বাংলা কণ্ঠস্বর সংশ্লেষণ এগিয়ে চলেছে।"
        bn_in_rows.append({"id": "shared_in", "voice_id": "in_male", "text": shared_sentence, "origin": "IndicTTS_Bengali"})
        bn_bd_rows.append({"id": "shared_bd", "voice_id": "bd_female", "file_path": "studio/spk_f01/shared.wav", "text": shared_sentence, "origin": "SUBAK.KO"})
        # Inject a near-duplicate MinHash pair (>=0.80 Jaccard) differing by only 1 char to prove scrubbing works
        near_a = "বাংলাদেশের নদীমাতৃক প্রকৃতি ও সাংস্কৃতিক ঐতিহ্য বিশ্বের দরবারে অনন্য মর্যাদা বহন করে।"
        near_b = "বাংলাদেশের নদীমাতৃক প্রকৃতি ও সাংস্কৃতিক ঐতিহ্য বিশ্বের দরবারে অনন্য মর্যাদা বহন করে!"
        bn_in_rows.append({"id": "near_a", "voice_id": "in_female", "text": near_a, "origin": "IndicTTS_Bengali"})
        bn_bd_rows.append({"id": "near_b", "voice_id": "bd_male", "file_path": "studio/spk_m01/near.wav", "text": near_b, "origin": "SUBAK.KO"})

        splits, audit = split_multi_locale_leakage_free(bn_in_rows, bn_bd_rows)
        self.assertEqual(audit["status"], "CLEAN")
        self.assertEqual(audit["violations"], 0)
        self.assertEqual(audit["youtube_excluded"], 1)

        # Ensure all 3 splits are non-empty and contain both locales
        for sp in ("train", "validation", "test"):
            self.assertGreater(len(splits[sp]), 0, f"Split {sp} is unexpectedly empty")
            locales = {r["locale"] for r in splits[sp]}
            self.assertEqual(locales, {"bn-IN", "bn-BD"}, f"Split {sp} missing locale: {locales}")

        # Verify zero ID or canonical text overlap across every split pair
        id_sets = {sp: {r["id"] for r in rows} for sp, rows in splits.items()}
        txt_sets = {sp: {canon_text(r["text"]) for r in rows} for sp, rows in splits.items()}
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            self.assertTrue(id_sets[a].isdisjoint(id_sets[b]), f"ID overlap between {a} and {b}")
            self.assertTrue(txt_sets[a].isdisjoint(txt_sets[b]), f"Text overlap between {a} and {b}")
        # Ensure YouTube row never entered any split
        all_ids = id_sets["train"] | id_sets["validation"] | id_sets["test"]
        self.assertNotIn("bd_yt_bad", all_ids)


class TestVoiceV21PlanScheduleAndGates(unittest.TestCase):
    def test_plan_enforces_decoupled_prosody_gan_and_boosted_contrastive_losses(self) -> None:
        for warm_start in (False, True):
            plan = build_voice_v21_plan(gpu_name="NVIDIA L4", warm_start=warm_start, min_bd_clips=250)
            self.assertEqual(plan["eval_max_new_tokens"], DEFAULT_MAX_NEW_TOKENS)
            self.assertTrue(plan["exclude_subak_youtube"])
            self.assertTrue(plan["pure_bd_speaker_selection"])
            self.assertTrue(plan["speaker_balanced_oversampling"])
            losses = plan["losses"]
            self.assertGreater(losses["nasal_loss_weight"], 0.6)
            self.assertGreater(losses["flap_loss_weight"], 0.6)
            self.assertGreater(losses["margin_loss_weight"], 0.04)
            self.assertGreater(losses["articulatory_margin"], 7.5)
            for pair in (["a~", "a"], ["R", "r"], ["w", "t"], ["q", "d"]):
                self.assertIn(pair, losses["minimal_pairs"])

            for vname in ("lite_v2", "pro_a_sf_plus"):
                sched = plan["variants"][vname]["schedule"]
                self.assertEqual(sched["lr_schedule"], "cosine")
                self.assertGreater(sched["gan_start"], sched["teacher_hold"] + sched["teacher_ramp"])
                self.assertGreater(sched["decoupled_gap_steps"], 0)
                # At teacher_end_step, teacher_prob reaches final while GAN ramp is still 0.0
                t_end = sched["teacher_end_step"]
                self.assertAlmostEqual(
                    decoupled_teacher_probability(
                        t_end,
                        teacher_start=sched["teacher_start"],
                        teacher_hold=sched["teacher_hold"],
                        teacher_ramp=sched["teacher_ramp"],
                        teacher_final=sched["teacher_final"],
                    ),
                    sched["teacher_final"],
                    places=6,
                )
                self.assertEqual(decoupled_gan_ramp(t_end, gan_start=sched["gan_start"], gan_ramp=sched["gan_ramp"]), 0.0)
                self.assertGreater(decoupled_gan_ramp(sched["gan_start"], gan_start=sched["gan_start"], gan_ramp=sched["gan_ramp"]), 0.0)

    def test_cosine_lr_and_tail_swa_candidate_selection(self) -> None:
        lr_0 = cosine_learning_rate(0, 1000, base_lr=3e-4, min_lr=1e-5, warmup_steps=100)
        lr_peak = cosine_learning_rate(99, 1000, base_lr=3e-4, min_lr=1e-5, warmup_steps=100)
        lr_mid = cosine_learning_rate(550, 1000, base_lr=3e-4, min_lr=1e-5, warmup_steps=100)
        lr_end = cosine_learning_rate(1000, 1000, base_lr=3e-4, min_lr=1e-5, warmup_steps=100)
        self.assertLess(lr_0, lr_peak)
        self.assertAlmostEqual(lr_peak, 3e-4, places=9)
        self.assertGreater(lr_peak, lr_mid)
        self.assertGreater(lr_mid, lr_end)
        self.assertAlmostEqual(lr_end, 1e-5, places=9)

        history = [
            {"local_step": 1000, "swa_score": 0.50},  # early checkpoint (even if lower, outside tail)
            {"local_step": 7500, "swa_score": 0.92},
            {"local_step": 8000, "swa_score": 0.85},
            {"local_step": 8500, "swa_score": float("nan")},
            {"local_step": 9000, "swa_score": 0.81},
            {"local_step": 9500, "swa_score": 0.83},
            {"local_step": 10000, "swa_score": 0.88},
        ]
        cands = select_swa_candidates(history, total_steps=10000, swa_start_frac=0.75, top_k=3)
        self.assertEqual([c["local_step"] for c in cands], [9000, 9500, 8000])

    def _passing_report(self) -> dict:
        return {
            "family": "voice_v2",
            "eval_max_new_tokens": 440,
            "leakage_audit": {"violations": 0, "status": "CLEAN"},
            "lite_v2": {
                "eval": {
                    "onnx_safe_int8_mb": 9.13,
                    "delta_per_int8_vs_fp32": 0.08,
                    "utf8_replacement_chars": 0,
                    "bangla_asr_fp32": {"sample_transcripts": [{"voice": "bd_female", "ref": "বাংলা", "hyp": "বাংলা"}]},
                },
                "safe_int8": {"excluded_dsp_nodes": 6, "conv_integer_nodes": 0, "size_bytes": 9_130_998},
            },
            "pro_a_sf_plus": {
                "eval": {
                    "onnx_safe_int8_mb": 9.95,
                    "delta_per_int8_vs_fp32": 0.03,
                    "utf8_replacement_chars": 0,
                    "bangla_asr_fp32": {"sample_transcripts": [{"voice": "bd_male", "ref": "বাংলা", "hyp": "বাংলা"}]},
                },
                "safe_int8": {"excluded_dsp_nodes": 6, "conv_integer_nodes": 0, "size_bytes": 9_947_394},
            },
        }

    def test_gate_evaluator_passes_clean_report_and_rejects_every_violation(self) -> None:
        ok = check_voice_v21_gates(self._passing_report(), strict=True)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["failures"], [])

        # 1. Size >= 10.5 MB fails
        rep_size = self._passing_report()
        rep_size["lite_v2"]["eval"]["onnx_safe_int8_mb"] = 10.5
        res_size = check_voice_v21_gates(rep_size)
        self.assertFalse(res_size["passed"])
        self.assertIn("lite_size_under_10_5mb", res_size["failures"])

        # 2. Delta PER > 0.15% fails
        rep_delta = self._passing_report()
        rep_delta["lite_v2"]["eval"]["delta_per_int8_vs_fp32"] = 0.16
        res_delta = check_voice_v21_gates(rep_delta)
        self.assertFalse(res_delta["passed"])
        self.assertIn("lite_delta_per_le_0_15", res_delta["failures"])

        # 3. UTF-8 replacement character fails (both explicit counter and raw \ufffd in transcript)
        rep_utf8 = self._passing_report()
        rep_utf8["lite_v2"]["eval"]["bangla_asr_fp32"]["sample_transcripts"][0]["hyp"] = "বাংলা\ufffd"
        res_utf8 = check_voice_v21_gates(rep_utf8)
        self.assertFalse(res_utf8["passed"])
        self.assertIn("utf8_replacement_chars_zero", res_utf8["failures"])
        self.assertEqual(res_utf8["metrics"]["utf8_replacement_chars"], 1)

        # 4. DSP nodes preserved FP32 < 6 fails
        rep_dsp = self._passing_report()
        rep_dsp["lite_v2"]["safe_int8"]["excluded_dsp_nodes"] = 5
        res_dsp = check_voice_v21_gates(rep_dsp)
        self.assertFalse(res_dsp["passed"])
        self.assertIn("lite_dsp_nodes_fp32_ge_6", res_dsp["failures"])

        # 5. ConvInteger > 0 or leakage > 0 or max_new_tokens < 440 fails + strict raises ValueError
        rep_bad = self._passing_report()
        rep_bad["lite_v2"]["safe_int8"]["conv_integer_nodes"] = 2
        rep_bad["leakage_audit"]["violations"] = 1
        rep_bad["eval_max_new_tokens"] = 160
        res_bad = check_voice_v21_gates(rep_bad)
        self.assertFalse(res_bad["passed"])
        for key in ("zero_conv_integer", "zero_leakage", "untruncated_max_new_tokens"):
            self.assertIn(key, res_bad["failures"])
        with self.assertRaises(ValueError):
            check_voice_v21_gates(rep_bad, strict=True)

    def test_gate_evaluator_catches_real_v20_truncation_in_committed_telemetry(self) -> None:
        v2_json = REPO_ROOT / "results" / "telemetry" / "voice_v2.json"
        self.assertTrue(v2_json.is_file())
        data = json.loads(v2_json.read_text(encoding="utf-8"))
        res = check_voice_v21_gates(data)
        self.assertTrue(res["gates"]["lite_size_under_10_5mb"])
        self.assertTrue(res["gates"]["lite_delta_per_le_0_15"])
        self.assertTrue(res["gates"]["lite_dsp_nodes_fp32_ge_6"])
        self.assertTrue(res["gates"]["utf8_replacement_chars_zero"])
        self.assertEqual(res["metrics"]["utf8_replacement_chars"], 0)

        # Simulated v2.0-style truncated telemetry (max_new_tokens=160 + UTF-8 U+FFFD severance) must fail gate
        trunc_sim = json.loads(json.dumps(data))
        trunc_sim["eval_max_new_tokens"] = 160
        trunc_sim.setdefault("lite_v2", {}).setdefault("eval", {})["bangla_asr_fp32"] = {
            "sample_transcripts": [{"voice": "bd_female", "ref": "বাংলা", "hyp": "বাংলা\ufffd"}]
        }
        res_trunc = check_voice_v21_gates(trunc_sim)
        self.assertFalse(res_trunc["gates"]["utf8_replacement_chars_zero"])
        self.assertFalse(res_trunc["gates"]["untruncated_max_new_tokens"])
        self.assertGreater(res_trunc["metrics"]["utf8_replacement_chars"], 0)


class TestVoiceV21SyntaxAndDryRunCLI(unittest.TestCase):
    def test_py_compile_voice_v21_and_wave_a_scripts(self) -> None:
        for rel in ("scripts/autoresearch_voice_v21.py", "scripts/colab_wave_a_voice_v2.py"):
            target = REPO_ROOT / rel
            self.assertTrue(target.is_file(), f"Missing script {rel}")
            with tempfile.TemporaryDirectory() as td:
                cfile = str(Path(td) / (target.stem + ".pyc"))
                py_compile.compile(str(target), cfile=cfile, doraise=True)

    def test_wave_a_wires_max_new_tokens_440_and_clean_bd_speaker(self) -> None:
        src = (REPO_ROOT / "scripts" / "colab_wave_a_voice_v2.py").read_text(encoding="utf-8")
        self.assertIn("--clean-bd-speaker", src)
        self.assertIn("max_new_tokens", src)
        self.assertIn("440", src)

    def test_dry_run_cli_succeeds_in_pure_python(self) -> None:
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_voice_v21.py"), "--dry-run"]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"--dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["mode"], "dry_run")
        self.assertTrue(payload["gates_self_check"]["passed"])
        self.assertEqual(payload["leakage_self_check"]["violations"], 0)
        self.assertEqual(payload["selector_self_check"]["youtube_excluded"], 1)


if __name__ == "__main__":
    unittest.main()
