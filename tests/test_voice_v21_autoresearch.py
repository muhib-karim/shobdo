"""Pure-Python unit tests for EXP-VOICE-002 (Shobdo Voice v2.1 AutoResearch)."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.antileak_global import canon_text  # noqa: E402
from scripts.autoresearch_voice_v21 import (  # noqa: E402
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
from shobdo_voice.ingest import is_allowed_subak_row  # noqa: E402
from shobdo_voice.sampler import SpeakerBalancedBucketSampler  # noqa: E402


class TestVoiceV21SpeakerSelectionAndYouTubeExclusion(unittest.TestCase):
    def test_youtube_exclusion_blocks_all_yt_variants(self) -> None:
        for row in (
            {"file_path": "youtube/spk01/001.wav", "id": "1"}, {"path": "subak/yt_split/clip_02.flac", "id": "2"},
            {"subset": "YouTube_12h", "file_path": "studio/a.wav", "id": "3"}, {"source": "yt-scrape", "file_path": "read/b.wav", "id": "4"},
            {"file_path": "data/yt/clip_05.wav", "id": "5"}, {"audio": {"path": "clips/youtu.be_abc.wav"}, "id": "6"},
        ):
            self.assertFalse(is_allowed_subak_row_strict(row))
        self.assertTrue(is_allowed_subak_row({"path": "studio/spk_f01/utt_001.wav", "id": "ok_1"}))
        self.assertTrue(is_allowed_subak_row_strict({"file_path": "studio/spk_f01/utt_001.wav", "id": "ok_1"}))

    def test_metadata_speaker_key_extraction_distinguishes_numbered_speakers(self) -> None:
        for row, exp in (
            ({"speaker_id": "subak_f03"}, "subak_f03"), ({"file_path": "studio/spk_03/utt_0001.wav"}, "spk_03"),
            ({"file_path": "train/spk_03_00045.wav"}, "spk_03"), ({"file_path": "train/spk_04_00045.wav"}, "spk_04"),
            ({"file_path": "read/F07_0012.flac"}, "F07"), ({"file_path": "audio/000012.wav"}, None),
            ({"file_path": "studio/utt_00012.wav"}, None), ({"speaker_id": "unknown", "file_path": "clip_0099.wav"}, None),
        ):
            self.assertEqual(extract_subak_speaker_key(row), exp)

    def test_metadata_selection_picks_purest_dominant_speaker_and_rejects_impure_folder(self) -> None:
        rows = (
            [{"id": f"f_pure_{i}", "file_path": f"studio/spk_f01/utt_{i:04d}.wav", "text": f"ঢাকা শহরের সকালের রোদ সুন্দর {i}",
              "median_f0_hz": 212.0 + (i % 5) * 1.1, "spectral_centroid_hz": 1820.0 + (i % 4) * 12.0, "mfcc": [1.8, -0.9, 0.5, 0.1]} for i in range(50)]
            + [{"id": f"f_small_{i}", "file_path": f"studio/spk_f02/utt_{i:04d}.wav", "text": f"চট্টগ্রাম বন্দরের জাহাজ ছাড়ল {i}",
                "median_f0_hz": 248.0 + (i % 4) * 1.0, "spectral_centroid_hz": 2150.0 + (i % 3) * 10.0, "mfcc": [-1.2, 1.4, -0.6, 0.3]} for i in range(30)]
            + [{"id": f"f_mixed_{i}", "file_path": f"studio/mixed_batch/utt_{i:04d}.wav", "text": f"মিশ্র বক্তার বাক্য নম্বর {i}",
                "median_f0_hz": 175.0 if i % 2 == 0 else 285.0, "spectral_centroid_hz": 1400.0 if i % 2 == 0 else 2800.0,
                "mfcc": [2.5, -2.0, 1.5, -1.0] if i % 2 == 0 else [-2.5, 2.0, -1.5, 1.0]} for i in range(80)]
            + [{"id": f"m_pure_{i}", "file_path": f"studio/spk_m01/utt_{i:04d}.wav", "text": f"সিলেটের চা বাগানে বৃষ্টি পড়ছে {i}",
                "median_f0_hz": 122.0 + (i % 5) * 0.9, "spectral_centroid_hz": 1180.0 + (i % 4) * 10.0, "mfcc": [-1.5, 0.7, -0.4, 0.2]} for i in range(45)]
            + [{"id": f"yt_{i}", "file_path": f"youtube/spk_f01/yt_{i:04d}.wav", "text": f"ইউটিউব নমুনা {i}",
                "median_f0_hz": 213.0, "spectral_centroid_hz": 1825.0, "mfcc": [1.8, -0.9, 0.5, 0.1]} for i in range(10)]
        )
        res = select_dominant_subak_speakers(rows, min_bd_clips=40)
        self.assertEqual((res["summary"]["youtube_excluded"], res["summary"]["bd_female"]["selection_mode"],
                          res["summary"]["bd_female"]["speaker_key"], len(res["bd_female"]),
                          res["summary"]["bd_male"]["selection_mode"], res["summary"]["bd_male"]["speaker_key"], len(res["bd_male"])),
                         (10, "metadata", "spk_f01", 50, "metadata", "spk_m01", 45))
        self.assertTrue(all(r["id"].startswith("f_pure_") for r in res["bd_female"]))
        self.assertTrue(all(r["id"].startswith("m_pure_") for r in res["bd_male"]))

    def test_acoustic_cluster_fallback_isolates_pure_speaker_deterministically(self) -> None:
        rows, idx = [], 0
        for true_spk, count, f0, sc, mfcc in (
            ("true_fA", 42, 208.0, 1750.0, [2.2, -1.3, 0.8, -0.4, 0.6]), ("true_fB", 34, 244.0, 2380.0, [-1.8, 2.1, -1.1, 0.9, -0.7]),
            ("true_fC", 24, 184.0, 1460.0, [0.3, 0.4, 2.3, 1.5, -1.8]), ("true_mA", 40, 118.0, 1120.0, [-2.1, 1.2, -0.9, 0.6, -0.5]),
            ("true_mB", 30, 146.0, 1520.0, [1.7, -1.9, 1.4, -1.2, 0.9]), ("true_mC", 22, 96.0, 920.0, [0.2, 2.0, -2.2, -0.5, 1.7]),
        ):
            for j in range(count):
                jit = ((j % 5) - 2) * 0.6
                rows.append({"id": f"row_{idx:05d}", "file_path": f"audio/{idx:05d}.wav", "true_spk": true_spk, "text": f"বাংলা বাক্য {idx}",
                             "median_f0_hz": f0 + jit, "spectral_centroid_hz": sc + jit * 12.0, "mfcc": [m + ((j % 3) - 1) * 0.04 for m in mfcc]})
                idx += 1

        res1, res2 = select_dominant_subak_speakers(rows, min_bd_clips=30), select_dominant_subak_speakers(list(reversed(rows)), min_bd_clips=30)
        self.assertEqual([r["id"] for r in res1["bd_female"]], [r["id"] for r in res2["bd_female"]])
        self.assertEqual([r["id"] for r in res1["bd_male"]], [r["id"] for r in res2["bd_male"]])
        self.assertEqual((res1["summary"]["bd_female"]["selection_mode"], res1["summary"]["bd_male"]["selection_mode"],
                          res1["summary"]["bd_female"]["meets_min_bd_clips"], res1["summary"]["bd_male"]["meets_min_bd_clips"]),
                         ("acoustic_cluster", "acoustic_cluster", True, True))
        fem_true, mal_true = [r["true_spk"] for r in res1["bd_female"]], [r["true_spk"] for r in res1["bd_male"]]
        self.assertGreaterEqual(fem_true.count("true_fA") / max(len(fem_true), 1), 0.95)
        self.assertGreaterEqual(mal_true.count("true_mA") / max(len(mal_true), 1), 0.95)

    def test_speaker_balanced_oversampling_equalizes_bd_gradient_share(self) -> None:
        speakers = ["in_male"] * 2000 + ["in_female"] * 1400 + ["bd_female"] * 500 + ["bd_male"] * 250
        lengths = [120] * 2000 + [115] * 1400 + [150] * 500 + [145] * 250
        sampler = SpeakerBalancedBucketSampler(lengths=lengths, speakers=speakers, frame_budget=4800, max_batch=32, seed=42)
        frames = {k: 0 for k in ("in_male", "in_female", "bd_female", "bd_male")}
        for _ in range(120):
            for idx in sampler.next():
                frames[speakers[idx]] += lengths[idx]
        total = sum(frames.values())
        for f_cnt in frames.values():
            self.assertAlmostEqual(f_cnt / total, 0.25, delta=0.03)


class TestVoiceV21LeakageFreeSplit(unittest.TestCase):
    def test_leakage_free_split_across_bn_in_and_bn_bd(self) -> None:
        names = ("রহিম", "করিম", "মিনা", "সালমা", "তানভীর", "নাদিয়া", "আরিফ", "ফারহানা", "সোহেল", "অনন্যা", "ইমরান", "তাসনিম")
        cities = ("কলকাতা", "হাওড়া", "দুর্গাপুর", "শিলিগুড়ি", "আসানসোল", "ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল", "রংপুর")
        topics = ("বিজ্ঞান", "সাহিত্য", "সঙ্গীত", "ইতিহাস", "ভূগোল", "অর্থনীতি", "কৃষি", "চিকিৎসা", "প্রকৌশল", "স্থাপত্য", "গণিত", "দর্শন")
        verbs = ("পড়ছে", "লিখছে", "গাইছে", "আঁকছে", "বলছে", "শুনছে", "ভাবছে", "খুঁজছে", "দেখছে", "শিখছে", "জানছে", "বুঝছে")
        times = ("ভোরে", "সকালে", "দুপুরে", "বিকেলে", "সন্ধ্যায়", "রাতে", "বর্ষায়", "শীতে", "বসন্তে", "শরতে", "গ্রীষ্মে")
        _bn = lambda i, s: f"{times[(i*3+s*2)%11]} {names[(i+s*3)%12]} {cities[(i*5+s*7)%12]} থেকে {topics[(i*7+s*11)%12]} নিয়ে গভীরভাবে {verbs[(i*11+s*5)%12]}।"

        bn_in = [{"id": f"in_{v[0]}_{i}", "voice_id": f"in_{v}", "text": _bn(i, s), "origin": "IndicTTS_Bengali"}
                 for i in range(140) for v, s in (("female", 1), ("male", 2))]
        bn_bd = [{"id": f"bd_{v[0]}_{i}", "voice_id": f"bd_{v}", "file_path": f"studio/spk_{v[0]}01/utt_{i:04d}.wav",
                  "text": _bn(i, s), "origin": "SUBAK.KO"} for i in range(140) for v, s in (("female", 3), ("male", 4))]
        bn_bd.append({"id": "bd_yt_bad", "voice_id": "bd_female", "file_path": "youtube/bad_clip.wav", "text": "এই ইউটিউব বাক্যটি অবশ্যই বাদ পড়বে।", "origin": "SUBAK.KO"})
        shared = "বিজ্ঞান ও প্রযুক্তির উন্নতিতে বাংলা কণ্ঠস্বর সংশ্লেষণ এগিয়ে চলেছে।"
        bn_in.append({"id": "shared_in", "voice_id": "in_male", "text": shared, "origin": "IndicTTS_Bengali"})
        bn_bd.append({"id": "shared_bd", "voice_id": "bd_female", "file_path": "studio/spk_f01/shared.wav", "text": shared, "origin": "SUBAK.KO"})
        near = "বাংলাদেশের নদীমাতৃক প্রকৃতি ও সাংস্কৃতিক ঐতিহ্য বিশ্বের দরবারে অনন্য মর্যাদা বহন করে"
        bn_in.append({"id": "near_a", "voice_id": "in_female", "text": near + "।", "origin": "IndicTTS_Bengali"})
        bn_bd.append({"id": "near_b", "voice_id": "bd_male", "file_path": "studio/spk_m01/near.wav", "text": near + "!", "origin": "SUBAK.KO"})

        splits, audit = split_multi_locale_leakage_free(bn_in, bn_bd)
        self.assertEqual((audit["status"], audit["violations"], audit["youtube_excluded"]), ("CLEAN", 0, 1))
        for sp in ("train", "validation", "test"):
            self.assertGreater(len(splits[sp]), 0)
            self.assertEqual({r["locale"] for r in splits[sp]}, {"bn-IN", "bn-BD"})
        id_sets = {sp: {r["id"] for r in rows} for sp, rows in splits.items()}
        txt_sets = {sp: {canon_text(r["text"]) for r in rows} for sp, rows in splits.items()}
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            self.assertTrue(id_sets[a].isdisjoint(id_sets[b]) and txt_sets[a].isdisjoint(txt_sets[b]))
        self.assertNotIn("bd_yt_bad", id_sets["train"] | id_sets["validation"] | id_sets["test"])


class TestVoiceV21PlanScheduleAndGates(unittest.TestCase):
    def test_plan_enforces_decoupled_prosody_gan_and_boosted_contrastive_losses(self) -> None:
        for warm_start in (False, True):
            plan = build_voice_v21_plan(gpu_name="NVIDIA L4", warm_start=warm_start, min_bd_clips=250)
            self.assertEqual((plan["eval_max_new_tokens"], plan["exclude_subak_youtube"],
                              plan["pure_bd_speaker_selection"], plan["speaker_balanced_oversampling"]),
                             (DEFAULT_MAX_NEW_TOKENS, True, True, True))
            losses = plan["losses"]
            for k, thr in (("nasal_loss_weight", 0.6), ("flap_loss_weight", 0.6), ("margin_loss_weight", 0.04), ("articulatory_margin", 7.5)):
                self.assertGreater(losses[k], thr)
            for pair in (["a~", "a"], ["R", "r"], ["w", "t"], ["q", "d"]):
                self.assertIn(pair, losses["minimal_pairs"])
            for vname in ("lite_v2", "pro_a_sf_plus"):
                s = plan["variants"][vname]["schedule"]
                self.assertEqual(s["lr_schedule"], "cosine")
                self.assertGreater(s["gan_start"], s["teacher_hold"] + s["teacher_ramp"])
                self.assertGreater(s["decoupled_gap_steps"], 0)
                t_end = s["teacher_end_step"]
                self.assertAlmostEqual(decoupled_teacher_probability(t_end, teacher_start=s["teacher_start"], teacher_hold=s["teacher_hold"],
                                                                     teacher_ramp=s["teacher_ramp"], teacher_final=s["teacher_final"]), s["teacher_final"], places=6)
                self.assertEqual(decoupled_gan_ramp(t_end, gan_start=s["gan_start"], gan_ramp=s["gan_ramp"]), 0.0)
                self.assertGreater(decoupled_gan_ramp(s["gan_start"], gan_start=s["gan_start"], gan_ramp=s["gan_ramp"]), 0.0)

    def test_cosine_lr_and_tail_swa_candidate_selection(self) -> None:
        lr_0, lr_p, lr_m, lr_e = (cosine_learning_rate(st, 1000, base_lr=3e-4, min_lr=1e-5, warmup_steps=100) for st in (0, 99, 550, 1000))
        self.assertTrue(lr_0 < lr_p and lr_p > lr_m > lr_e)
        self.assertAlmostEqual(lr_p, 3e-4, places=9)
        self.assertAlmostEqual(lr_e, 1e-5, places=9)
        history = [{"local_step": st, "swa_score": sc} for st, sc in (
            (1000, 0.50), (7500, 0.92), (8000, 0.85), (8500, float("nan")), (9000, 0.81), (9500, 0.83), (10000, 0.88))]
        self.assertEqual([c["local_step"] for c in select_swa_candidates(history, total_steps=10000, swa_start_frac=0.75, top_k=3)], [9000, 9500, 8000])

    def _passing_report(self) -> dict:
        return {
            "family": "voice_v2", "eval_max_new_tokens": 440, "leakage_audit": {"violations": 0, "status": "CLEAN"},
            "lite_v2": {"eval": {"onnx_safe_int8_mb": 9.13, "delta_per_int8_vs_fp32": 0.08, "utf8_replacement_chars": 0,
                                 "bangla_asr_fp32": {"sample_transcripts": [{"voice": "bd_female", "ref": "বাংলা", "hyp": "বাংলা"}]}},
                        "safe_int8": {"excluded_dsp_nodes": 6, "conv_integer_nodes": 0, "size_bytes": 9_130_998}},
            "pro_a_sf_plus": {"eval": {"onnx_safe_int8_mb": 9.95, "delta_per_int8_vs_fp32": 0.03, "utf8_replacement_chars": 0,
                                       "bangla_asr_fp32": {"sample_transcripts": [{"voice": "bd_male", "ref": "বাংলা", "hyp": "বাংলা"}]}},
                              "safe_int8": {"excluded_dsp_nodes": 6, "conv_integer_nodes": 0, "size_bytes": 9_947_394}},
        }

    def test_gate_evaluator_passes_clean_report_and_rejects_every_violation(self) -> None:
        ok = check_voice_v21_gates(self._passing_report(), strict=True)
        self.assertEqual((ok["passed"], ok["failures"]), (True, []))

        r = self._passing_report(); r["lite_v2"]["eval"]["onnx_safe_int8_mb"] = 10.5
        self.assertIn("lite_size_under_10_5mb", check_voice_v21_gates(r)["failures"])
        r = self._passing_report(); r["lite_v2"]["eval"]["delta_per_int8_vs_fp32"] = 0.16
        self.assertIn("lite_delta_per_le_0_15", check_voice_v21_gates(r)["failures"])
        r = self._passing_report(); r["lite_v2"]["eval"]["bangla_asr_fp32"]["sample_transcripts"][0]["hyp"] = "বাংলা\ufffd"
        res_u = check_voice_v21_gates(r)
        self.assertFalse(res_u["passed"])
        self.assertIn("utf8_replacement_chars_zero", res_u["failures"])
        self.assertEqual(res_u["metrics"]["utf8_replacement_chars"], 1)
        r = self._passing_report(); r["lite_v2"]["safe_int8"]["excluded_dsp_nodes"] = 5
        self.assertIn("lite_dsp_nodes_fp32_ge_6", check_voice_v21_gates(r)["failures"])

        rep_bad = self._passing_report()
        rep_bad["lite_v2"]["safe_int8"]["conv_integer_nodes"] = 2
        rep_bad["leakage_audit"]["violations"] = 1
        rep_bad["eval_max_new_tokens"] = 160
        res_bad = check_voice_v21_gates(rep_bad)
        self.assertFalse(res_bad["passed"])
        for k in ("zero_conv_integer", "zero_leakage", "untruncated_max_new_tokens"):
            self.assertIn(k, res_bad["failures"])
        with self.assertRaises(ValueError):
            check_voice_v21_gates(rep_bad, strict=True)

    def test_gate_evaluator_catches_real_v20_truncation_in_committed_telemetry(self) -> None:
        data = json.loads((REPO_ROOT / "results" / "telemetry" / "voice_v2.json").read_text(encoding="utf-8"))
        res = check_voice_v21_gates(data)
        for gk in ("lite_size_under_10_5mb", "lite_delta_per_le_0_15", "lite_dsp_nodes_fp32_ge_6", "utf8_replacement_chars_zero"):
            self.assertTrue(res["gates"][gk])
        self.assertEqual(res["metrics"]["utf8_replacement_chars"], 0)

        trunc = json.loads(json.dumps(data))
        trunc["eval_max_new_tokens"] = 160
        trunc.setdefault("lite_v2", {}).setdefault("eval", {})["bangla_asr_fp32"] = {"sample_transcripts": [{"voice": "bd_female", "ref": "বাংলা", "hyp": "বাংলা\ufffd"}]}
        rt = check_voice_v21_gates(trunc)
        self.assertFalse(rt["gates"]["utf8_replacement_chars_zero"] or rt["gates"]["untruncated_max_new_tokens"])
        self.assertGreater(rt["metrics"]["utf8_replacement_chars"], 0)


class TestVoiceV21SyntaxAndDryRunCLI(unittest.TestCase):
    def test_py_compile_voice_v21_and_wave_a_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for rel in ("scripts/autoresearch_voice_v21.py", "scripts/colab_wave_a_voice_v2.py"):
                target = REPO_ROOT / rel
                self.assertTrue(target.is_file(), f"Missing script {rel}")
                py_compile.compile(str(target), cfile=str(Path(td) / (target.stem + ".pyc")), doraise=True)

    def test_wave_a_wires_max_new_tokens_440_and_clean_bd_speaker(self) -> None:
        src = (REPO_ROOT / "scripts" / "colab_wave_a_voice_v2.py").read_text(encoding="utf-8")
        for tok in ("--clean-bd-speaker", "max_new_tokens", "440"):
            self.assertIn(tok, src)

    def test_dry_run_cli_succeeds_in_pure_python(self) -> None:
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_voice_v21.py"), "--dry-run"],
                              cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        p = json.loads(proc.stdout)
        self.assertEqual((p["mode"], p["gates_self_check"]["passed"], p["leakage_self_check"]["violations"], p["selector_self_check"]["youtube_excluded"]),
                         ("dry_run", True, 0, 1))


if __name__ == "__main__":
    unittest.main()
