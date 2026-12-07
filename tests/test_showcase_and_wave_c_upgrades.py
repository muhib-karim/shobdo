"""Unit tests for Live Showcase LM discovery/rescoring and Wave C guarded/LM upgrades."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import py_compile
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo_ear.lm_rescore import CompactBigramLM, rescore_ctc_beam_hypotheses

SHOWCASE_SCRIPT = REPO_ROOT / "scripts" / "colab_generate_live_showcase_and_redteam.py"
WAVE_C_SCRIPT = REPO_ROOT / "scripts" / "colab_wave_c_eval_release.py"
THIS_TEST_FILE = Path(__file__).resolve()


def _build_distinct_lm(path: Path, sentences: list[str]) -> int:
    lm = CompactBigramLM.from_texts(sentences, max_json_bytes=280_000)
    return lm.save(path)


class _DummyEarEngine:
    def __init__(self, pieces: list[str] | None = None, blank_id: int = 0) -> None:
        self.pieces = pieces or ["<blk>", "\u2581বাংলা", "\u2581ভাষা", "\u2581সুন্দর", "\u2581কাজ"]
        self.blank_id = blank_id


class _FakeSenseEngine:
    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping

    def run(self, text: str, mode: str = "<fix>", max_new_tokens: int = 96, beam_size: int = 1) -> str:
        return self._mapping.get(text, text)


class TestLiveEarShowcaseUpgrades(unittest.TestCase):
    def test_lm_discovery_priority_models_dir_over_out_dir_over_repo_and_fallback(self) -> None:
        import scripts.colab_generate_live_showcase_and_redteam as showcase

        ear_eng = _DummyEarEngine()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            out_dir = root / "out"
            work_dir = root / "work"
            fake_repo = root / "repo"
            repo_models = fake_repo / "web" / "models"
            for d in (models_dir, out_dir, work_dir, repo_models):
                d.mkdir(parents=True, exist_ok=True)

            # Build 3 distinct LM artifacts with strictly distinct byte lengths
            models_lm_p = models_dir / "shobdo-ear-lm-v1.json"
            out_lm_p = out_dir / "shobdo-ear-lm-v1.json"
            repo_lm_p = repo_models / "shobdo-ear-lm-v1.json"

            models_bytes = _build_distinct_lm(
                models_lm_p,
                ["বাংলা ভাষা আমাদের গর্ব"] * 5,
            )
            out_bytes = _build_distinct_lm(
                out_lm_p,
                [
                    "ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে",
                    "কলকাতার সকালে গরম চায়ের গন্ধ মন ভরে দেয়",
                ]
                * 4,
            )
            repo_bytes = _build_distinct_lm(
                repo_lm_p,
                [
                    "বাংলা ভাষা আমাদের গর্ব",
                    "ঢাকার আকাশে আজ সুন্দর সাদা মেঘ জমেছে",
                    "শব্দ সম্পূর্ণ অফলাইনে বাংলা কথা বলতে পারে",
                    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ জীবন সহজ হয়েছে",
                ]
                * 4,
            )
            self.assertEqual(len({models_bytes, out_bytes, repo_bytes}), 3)

            with patch.object(showcase, "REPO_ROOT", fake_repo):
                # Priority 1: models_dir wins over out_dir and repo web/models
                self.assertEqual(
                    showcase._resolve_showcase_ear_lm_path(out_dir, models_dir=models_dir),
                    models_lm_p,
                )
                res1 = showcase._run_live_ear_showcase(
                    ear_eng,
                    [],
                    out_dir,
                    work_dir,
                    include_hf_ear=False,
                    models_dir=models_dir,
                )
                self.assertEqual(res1["lm_source"], "shobdo-ear-lm-v1.json")
                self.assertEqual(res1["lm_bytes"], models_bytes)

                # Priority 2: when models_dir has no LM (or models_dir=None), out_dir wins over repo
                models_lm_p.unlink()
                self.assertEqual(
                    showcase._resolve_showcase_ear_lm_path(out_dir, models_dir=models_dir),
                    out_lm_p,
                )
                res2 = showcase._run_live_ear_showcase(
                    ear_eng,
                    [],
                    out_dir,
                    work_dir,
                    include_hf_ear=False,
                    models_dir=models_dir,
                )
                self.assertEqual(res2["lm_source"], "shobdo-ear-lm-v1.json")
                self.assertEqual(res2["lm_bytes"], out_bytes)

                # Backwards-compatible call omitting models_dir still finds out_dir
                res2_compat = showcase._run_live_ear_showcase(
                    ear_eng,
                    [],
                    out_dir,
                    work_dir,
                    include_hf_ear=False,
                )
                self.assertEqual(res2_compat["lm_bytes"], out_bytes)

                # Priority 3: when neither models_dir nor out_dir has LM, repo web/models is used
                out_lm_p.unlink()
                self.assertEqual(
                    showcase._resolve_showcase_ear_lm_path(out_dir, models_dir=models_dir),
                    repo_lm_p,
                )
                res3 = showcase._run_live_ear_showcase(
                    ear_eng,
                    [],
                    out_dir,
                    work_dir,
                    include_hf_ear=False,
                    models_dir=models_dir,
                )
                self.assertEqual(res3["lm_source"], "shobdo-ear-lm-v1.json")
                self.assertEqual(res3["lm_bytes"], repo_bytes)

                # Fallback: when none exist, falls back cleanly to in_memory_compact_seed
                repo_lm_p.unlink()
                self.assertIsNone(showcase._resolve_showcase_ear_lm_path(out_dir, models_dir=models_dir))
                res4 = showcase._run_live_ear_showcase(
                    ear_eng,
                    [],
                    out_dir,
                    work_dir,
                    include_hf_ear=False,
                    models_dir=models_dir,
                )
                self.assertEqual(res4["lm_source"], "in_memory_compact_seed")
                self.assertGreater(res4["lm_bytes"], 0)

            # Real repo check: calling without models_dir discovers shipped 259 KB web/models/shobdo-ear-lm-v1.json
            shipped_lm = REPO_ROOT / "web" / "models" / "shobdo-ear-lm-v1.json"
            self.assertTrue(shipped_lm.is_file())
            res_real = showcase._run_live_ear_showcase(
                ear_eng,
                [],
                out_dir,
                work_dir,
                include_hf_ear=False,
            )
            self.assertEqual(res_real["lm_source"], "shobdo-ear-lm-v1.json")
            self.assertEqual(res_real["lm_bytes"], shipped_lm.stat().st_size)
            self.assertGreater(res_real["lm_bytes"], 200_000)

    def test_showcase_uses_exp_ear_006_rescore_weights_and_passes_models_dir(self) -> None:
        import scripts.colab_generate_live_showcase_and_redteam as showcase

        ear_eng = _DummyEarEngine()
        # Acoustic slightly prefers "বাংলা ভাষা কাজ", while LM favors "বাংলা ভাষা সুন্দর"
        lp_ambig = [
            [-5.0, -0.05, -4.0, -4.0, -4.0],
            [-0.05, -5.0, -5.0, -5.0, -5.0],
            [-5.0, -4.0, -0.05, -4.0, -4.0],
            [-5.0, -4.0, -4.0, -0.18, -0.10],
        ]
        captured_kwargs: list[dict[str, float]] = []

        def _spy_rescore(hyps, lm, lm_weight=0.25, word_bonus=0.15):
            captured_kwargs.append({"lm_weight": lm_weight, "word_bonus": word_bonus})
            return rescore_ctc_beam_hypotheses(hyps, lm, lm_weight=lm_weight, word_bonus=word_bonus)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            out_dir = root / "out"
            work_dir = root / "work"
            models_dir.mkdir()
            out_dir.mkdir()
            work_dir.mkdir()
            _build_distinct_lm(
                models_dir / "shobdo-ear-lm-v1.json",
                ["বাংলা ভাষা সুন্দর"] * 40 + ["বাংলা কাজ"],
            )
            spec = {"voice": "bd_female", "locale": "bn-BD", "text": "বাংলা ভাষা সুন্দর।"}
            with (
                patch.object(showcase, "_stream_ear_single", return_value=(lp_ambig, 1.5, 0.05)),
                patch.object(showcase, "rescore_ctc_beam_hypotheses", side_effect=_spy_rescore),
            ):
                res = showcase._run_live_ear_showcase(
                    ear_eng,
                    [(spec, [0.0], 24000)],
                    out_dir,
                    work_dir,
                    include_hf_ear=False,
                    models_dir=models_dir,
                )

        self.assertEqual(len(captured_kwargs), 1)
        self.assertAlmostEqual(captured_kwargs[0]["lm_weight"], 0.10, places=6)
        self.assertAlmostEqual(captured_kwargs[0]["word_bonus"], 0.20, places=6)
        row = res["voice_to_ear_roundtrip"][0]
        self.assertEqual(row["beam8"], "বাংলা ভাষা কাজ")
        self.assertEqual(row["beam8_lm_rescore"], "বাংলা ভাষা সুন্দর")
        self.assertLess(row["beam8_lm_cer_pct"], row["beam8_cer_pct"])

        # AST audit: main() passes models_dir=... and all rescore calls use lw=0.10, wb=0.20
        tree = ast.parse(SHOWCASE_SCRIPT.read_text(encoding="utf-8"), filename=str(SHOWCASE_SCRIPT))
        rescore_calls: list[tuple[float | None, float | None]] = []
        found_main_models_dir_kw = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id == "rescore_ctc_beam_hypotheses":
                    kw = {k.arg: k.value for k in node.keywords}
                    lw = kw["lm_weight"].value if "lm_weight" in kw and isinstance(kw["lm_weight"], ast.Constant) else None
                    wb = kw["word_bonus"].value if "word_bonus" in kw and isinstance(kw["word_bonus"], ast.Constant) else None
                    rescore_calls.append((lw, wb))
                elif node.func.id == "_run_live_ear_showcase":
                    if any(k.arg == "models_dir" for k in node.keywords):
                        found_main_models_dir_kw = True
        self.assertTrue(found_main_models_dir_kw, "Caller must pass models_dir=... to _run_live_ear_showcase")
        self.assertGreaterEqual(len(rescore_calls), 2)
        for lw, wb in rescore_calls:
            self.assertAlmostEqual(lw, 0.10, places=6)
            self.assertAlmostEqual(wb, 0.20, places=6)


class TestWaveCUpgrades(unittest.TestCase):
    def test_resolve_models_dir_stages_shobdo_ear_lm_and_respects_precedence(self) -> None:
        from scripts.colab_wave_c_eval_release import resolve_models_dir

        shipped_lm = REPO_ROOT / "web" / "models" / "shobdo-ear-lm-v1.json"
        self.assertTrue(shipped_lm.is_file())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_bundles = root / "empty_bundles"
            empty_uploaded = root / "empty_uploaded"
            empty_bundles.mkdir()
            empty_uploaded.mkdir()

            # 1. Real repo staging copies shobdo-ear-lm-v1.json verbatim
            staged_real, sources_real = resolve_models_dir(
                root / "work_real",
                bundles_dir=empty_bundles,
                uploaded_models_dir=empty_uploaded,
                repo_root=REPO_ROOT,
                include_telemetry_bundles=False,
            )
            staged_lm = staged_real / "shobdo-ear-lm-v1.json"
            self.assertTrue(staged_lm.is_file(), "resolve_models_dir must stage shobdo-ear-lm-v1.json")
            self.assertEqual(staged_lm.stat().st_size, shipped_lm.stat().st_size)
            self.assertIn("shobdo-ear-lm-v1.json", sources_real["web_models_copied"])

            # 2. Precedence check for shobdo-ear-lm-v1.json: explicit > bundles > uploaded > repo
            fake_repo = root / "fake_repo"
            (fake_repo / "web" / "models").mkdir(parents=True)
            (fake_repo / "web" / "models" / "shobdo-ear-lm-v1.json").write_text('{"src":"repo"}', encoding="utf-8")

            uploaded = root / "uploaded"
            uploaded.mkdir()
            (uploaded / "shobdo-ear-lm-v1.json").write_text('{"src":"uploaded"}', encoding="utf-8")

            bundles = root / "bundles"
            bundles.mkdir()
            tar_p = bundles / "ear_v1_bundle.tar.gz"
            bundle_lm_src = root / "bundle_lm.json"
            bundle_lm_src.write_text('{"src":"bundle"}', encoding="utf-8")
            with tarfile.open(tar_p, "w:gz") as tf:
                tf.add(bundle_lm_src, arcname="shobdo-ear-lm-v1.json")

            staged_b, _ = resolve_models_dir(
                root / "work_bundle",
                bundles_dir=bundles,
                uploaded_models_dir=uploaded,
                repo_root=fake_repo,
                include_telemetry_bundles=False,
            )
            self.assertEqual(json.loads((staged_b / "shobdo-ear-lm-v1.json").read_text(encoding="utf-8"))["src"], "bundle")

            explicit = root / "explicit"
            explicit.mkdir()
            (explicit / "shobdo-ear-lm-v1.json").write_text('{"src":"explicit"}', encoding="utf-8")
            staged_e, _ = resolve_models_dir(
                root / "work_explicit",
                models_dir=explicit,
                bundles_dir=bundles,
                uploaded_models_dir=uploaded,
                repo_root=fake_repo,
                include_telemetry_bundles=False,
            )
            self.assertEqual(json.loads((staged_e / "shobdo-ear-lm-v1.json").read_text(encoding="utf-8"))["src"], "explicit")

    def test_evaluate_guarded_repair_chain_for_ocr_and_asr(self) -> None:
        from scripts.colab_wave_c_eval_release import evaluate_guarded_repair_chain
        from scripts.eval_sense_rambler import score_lists

        # 3 cases:
        #   0: high-conf valid NFC (bypassed -> protects against bad Sense overwrite)
        #   1: low-conf with surgical <=8% edit-ratio fix (routed & accepted -> reduces CER/WER)
        #   2: low-conf with degenerate Sense hallucination (routed & abstained -> falls back to raw)
        refs = [
            "বাংলাদেশের রাজধানী ঢাকা একটি সুন্দর শহর",
            "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ জীবন সহজ হয়েছে",
            "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বড়",
        ]
        raws = [
            "বাংলাদেশের রাজধানী ঢাকা একটি সুন্দর শহর",
            "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ জিবন সহজ হয়েছে",
            "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বর",
        ]
        repaired = [
            "বাংলাদেশের রাজধানী কলকাতা সম্পূর্ণ অন্য বাক্য",
            "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ জীবন সহজ হয়েছে",
            "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বড় বড় বড় বড়",
        ]
        confs = [0.95, 0.45, 0.40]

        raw_scores = score_lists(refs, raws)
        unc_scores = score_lists(refs, repaired)

        for modality in ("ocr", "asr"):
            gm = evaluate_guarded_repair_chain(refs, raws, repaired, confs, modality=modality)
            for req_key in (
                "guarded_cer_pct",
                "guarded_wer_pct",
                "guarded_routed",
                "guarded_bypassed",
                "guarded_abstained",
            ):
                self.assertIn(req_key, gm, f"Missing {req_key} for modality={modality}")
            self.assertEqual(gm["guarded_bypassed"], 1)
            self.assertEqual(gm["guarded_routed"], 2)
            self.assertEqual(gm["guarded_accepted"], 1)
            self.assertEqual(gm["guarded_abstained"], 1)
            self.assertEqual(gm["guarded_routed"] + gm["guarded_bypassed"], len(refs))
            self.assertLess(gm["guarded_cer_pct"], raw_scores["cer_pct"])
            self.assertLess(gm["guarded_cer_pct"], unc_scores["cer_pct"])
            self.assertLess(gm["guarded_wer_pct"], unc_scores["wer_pct"])

    def test_ear_nbest_lm_rescoring_present_and_missing_safe(self) -> None:
        from scripts.colab_wave_c_eval_release import _load_optional_ear_lm, evaluate_ear_nbest_lm_rescoring

        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty"
            lm_dir = Path(tmp) / "with_lm"
            empty_dir.mkdir()
            lm_dir.mkdir()

            # Missing LM file must not crash
            lm_none, src_none, bytes_none = _load_optional_ear_lm(empty_dir)
            self.assertIsNone(lm_none)
            self.assertIsNone(src_none)
            self.assertEqual(bytes_none, 0)
            self.assertEqual(
                evaluate_ear_nbest_lm_rescoring(["বাংলা ভাষা সুন্দর"], [[("বাংলা ভাষা কাজ", -0.10)]], lm_none),
                {},
            )

            # Present LM file computes additive N-best rescoring metrics with lw=0.10, wb=0.20
            lm_p = lm_dir / "shobdo-ear-lm-v1.json"
            saved_bytes = _build_distinct_lm(lm_p, ["বাংলা ভাষা সুন্দর"] * 50 + ["বাংলা কাজ"])
            lm_obj, lm_src, lm_bytes = _load_optional_ear_lm(lm_dir)
            self.assertIsNotNone(lm_obj)
            self.assertEqual(lm_src, "shobdo-ear-lm-v1.json")
            self.assertEqual(lm_bytes, saved_bytes)

            refs = ["বাংলা ভাষা সুন্দর"]
            nbest_lists = [[("বাংলা ভাষা কাজ", -0.10), ("বাংলা ভাষা সুন্দর", -0.18)]]
            res = evaluate_ear_nbest_lm_rescoring(refs, nbest_lists, lm_obj, lm_source=lm_src, lm_bytes=lm_bytes)
            self.assertEqual(res["lm_source"], "shobdo-ear-lm-v1.json")
            self.assertEqual(res["lm_bytes"], saved_bytes)
            self.assertAlmostEqual(res["lm_weight"], 0.10, places=6)
            self.assertAlmostEqual(res["word_bonus"], 0.20, places=6)
            self.assertEqual(res["beam8_lm_cer_pct"], 0.0)
            self.assertEqual(res["beam8_lm_wer_pct"], 0.0)

    def test_eval_cross_modal_ear_to_sense_additive_fields_with_and_without_lm(self) -> None:
        import shobdo
        import scripts.colab_wave_c_eval_release as wc

        # High-conf utterance + low-conf ambiguous utterance
        lp_hi = [
            [math.log(0.98), math.log(0.005), math.log(0.005), math.log(0.005), math.log(0.005)],
            [math.log(0.01), math.log(0.96), math.log(0.01), math.log(0.01), math.log(0.01)],
            [math.log(0.98), math.log(0.005), math.log(0.005), math.log(0.005), math.log(0.005)],
            [math.log(0.01), math.log(0.01), math.log(0.96), math.log(0.01), math.log(0.01)],
            [math.log(0.01), math.log(0.01), math.log(0.01), math.log(0.96), math.log(0.01)],
        ]
        lp_ambig_low = [
            [-5.0, -0.60, -1.60, -1.60, -1.60],
            [-0.10, -4.0, -4.0, -4.0, -4.0],
            [-5.0, -1.60, -0.60, -1.60, -1.60],
            [-5.0, -2.00, -2.00, -0.68, -0.60],
        ]
        fake_splits = {
            "subakko_bd_test": [
                {"pcm": [0.0], "dur": 1.2, "ref": "বাংলা ভাষা সুন্দর"},
                {"pcm": [1.0], "dur": 1.4, "ref": "বাংলা ভাষা সুন্দর"},
            ],
            "fleurs_bn_test": [],
        }

        def _fake_stream(_ear, pcm):
            return (lp_hi, 12.0) if pcm[0] == 0.0 else (lp_ambig_low, 14.0)

        fake_sense = _FakeSenseEngine({
            "বাংলা ভাষা সুন্দর": "বাংলা ভাষা সুন্দর সুন্দর সুন্দর সুন্দর",
            "বাংলা ভাষা কাজ": "বাংলা ভাষা কাজ কাজ কাজ কাজ",
        })

        with tempfile.TemporaryDirectory() as tmp:
            models_root = Path(tmp) / "staged"
            models_root.mkdir()
            (models_root / "shobdo-ear-fc22-int8.onnx").write_bytes(b"stub")
            (models_root / "shobdo-sense-meta.json").write_text("{}", encoding="utf-8")

            # Pass 1: WITHOUT shobdo-ear-lm-v1.json -> pure-Python safe, guard fields present, LM fields omitted
            with (
                patch.object(shobdo, "EarONNX", return_value=_DummyEarEngine()),
                patch.object(shobdo, "SenseONNX", return_value=fake_sense),
                patch.object(wc, "_load_heldout_ear_splits", return_value=fake_splits),
                patch.object(wc, "_stream_ear_log_probs_fast", side_effect=_fake_stream),
            ):
                out_no_lm = wc.eval_cross_modal_ear_to_sense(models_root, n_per_split=2, threads=1)

            sub_no_lm = out_no_lm["subakko_bd_test"]
            for legacy_k in (
                "before",
                "after_sense_fix",
                "delta_cer_pct",
                "delta_wer_pct",
                "route_mode_counts",
                "ear_ms_per_utt",
                "sense_ms_per_utt",
                "combined_ms_per_utt",
                "ear_rtf",
                "combined_rtf",
                "total_audio_s",
                "examples",
            ):
                self.assertIn(legacy_k, sub_no_lm)
            for guard_k in (
                "guarded_cer_pct",
                "guarded_wer_pct",
                "guarded_routed",
                "guarded_bypassed",
                "guarded_abstained",
            ):
                self.assertIn(guard_k, sub_no_lm)
            self.assertEqual(sub_no_lm["guarded_bypassed"], 1)
            self.assertEqual(sub_no_lm["guarded_routed"], 1)
            self.assertEqual(sub_no_lm["guarded_abstained"], 1)
            self.assertLess(sub_no_lm["guarded_cer_pct"], sub_no_lm["after_sense_fix"]["cer_pct"])
            self.assertNotIn("beam8_lm_cer_pct", sub_no_lm)
            self.assertNotIn("lm_source", sub_no_lm)

            # Pass 2: WITH shobdo-ear-lm-v1.json -> additive LM rescoring metrics populated
            saved_bytes = _build_distinct_lm(
                models_root / "shobdo-ear-lm-v1.json",
                ["বাংলা ভাষা সুন্দর"] * 50 + ["বাংলা কাজ"],
            )
            with (
                patch.object(shobdo, "EarONNX", return_value=_DummyEarEngine()),
                patch.object(shobdo, "SenseONNX", return_value=fake_sense),
                patch.object(wc, "_load_heldout_ear_splits", return_value=fake_splits),
                patch.object(wc, "_stream_ear_log_probs_fast", side_effect=_fake_stream),
            ):
                out_with_lm = wc.eval_cross_modal_ear_to_sense(models_root, n_per_split=2, threads=1)

            sub_lm = out_with_lm["subakko_bd_test"]
            self.assertEqual(sub_lm["lm_source"], "shobdo-ear-lm-v1.json")
            self.assertEqual(sub_lm["lm_bytes"], saved_bytes)
            self.assertAlmostEqual(sub_lm["lm_weight"], 0.10, places=6)
            self.assertAlmostEqual(sub_lm["word_bonus"], 0.20, places=6)
            self.assertIn("beam8_lm_cer_pct", sub_lm)
            self.assertIn("beam8_lm_wer_pct", sub_lm)
            self.assertLessEqual(sub_lm["beam8_lm_cer_pct"], sub_lm["before"]["cer_pct"])

            # Strict finite JSON check
            raw_json = json.dumps(out_with_lm, ensure_ascii=False, allow_nan=False)
            self.assertNotIn("\u2014", raw_json)

    def test_eval_cross_modal_read_to_sense_additive_guard_fields(self) -> None:
        import shobdo
        import scripts.colab_wave_c_eval_release as wc

        # 3 OCR lines covering bypass, accepted clean fix, and abstained degenerate rewrite
        fake_splits = {
            "printed_multifont": [
                ("img_hi", "বাংলাদেশের রাজধানী ঢাকা একটি সুন্দর শহর"),
                ("img_fix", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ জীবন সহজ হয়েছে"),
                ("img_bad", "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বড়"),
            ],
            "bengali_ocr_synthetic_test": [],
        }
        rec_map = {
            "img_hi": ("বাংলাদেশের রাজধানী ঢাকা একটি সুন্দর শহর", 0.98, 0.95, 8.0),
            "img_fix": ("বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ জিবন সহজ হয়েছে", 0.80, 0.45, 9.0),
            "img_bad": ("তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বর", 0.78, 0.40, 10.0),
        }
        sense_calls: list[str] = []

        class _CountingSense:
            def __init__(self) -> None:
                self._map = {
                    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ জিবন সহজ হয়েছে": "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ জীবন সহজ হয়েছে",
                    "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বর": "তাদের উন্নয়নের স্তর ও দায়িত্ব অনেক বড় বড় বড় বড়",
                }

            def run(self, text: str, mode: str = "<fix>", max_new_tokens: int = 96, beam_size: int = 1) -> str:
                sense_calls.append(text)
                return self._map.get(text, text)

        with tempfile.TemporaryDirectory() as tmp:
            models_root = Path(tmp) / "staged"
            work_dir = Path(tmp) / "work"
            models_root.mkdir()
            work_dir.mkdir()
            (models_root / "shobdo-read-rec-int8.onnx").write_bytes(b"stub")
            (models_root / "shobdo-sense-meta.json").write_text("{}", encoding="utf-8")

            with (
                patch.object(shobdo, "ReadONNX", return_value=object()),
                patch.object(shobdo, "SenseONNX", return_value=_CountingSense()),
                patch.object(wc, "_load_heldout_read_splits", return_value=fake_splits),
                patch.object(wc, "_recognize_read_line_fast", side_effect=lambda _r, img: rec_map[img]),
            ):
                out = wc.eval_cross_modal_read_to_sense(models_root, work_dir, n_per_split=3, threads=1)

        pr = out["printed_multifont"]
        for legacy_k in (
            "before",
            "after_sense_fix",
            "delta_cer_pct",
            "delta_wer_pct",
            "conf_threshold",
            "mean_conf",
            "routed_count",
            "bypassed_count",
            "bypass_rate_pct",
            "read_ms_per_line",
            "sense_ms_per_routed_line",
            "total_ms_per_line",
            "examples",
        ):
            self.assertIn(legacy_k, pr)
        for guard_k in (
            "guarded_cer_pct",
            "guarded_wer_pct",
            "guarded_routed",
            "guarded_bypassed",
            "guarded_abstained",
        ):
            self.assertIn(guard_k, pr)

        # Already-routed lines must reuse Sense output without duplicate Sense calls
        self.assertEqual(len(sense_calls), 2)
        self.assertEqual(pr["guarded_bypassed"], 1)
        self.assertEqual(pr["guarded_routed"], 2)
        self.assertEqual(pr["guarded_accepted"], 1)
        self.assertEqual(pr["guarded_abstained"], 1)
        self.assertLess(pr["guarded_cer_pct"], pr["before"]["cer_pct"])
        self.assertLess(pr["guarded_cer_pct"], pr["after_sense_fix"]["cer_pct"])
        self.assertLess(pr["guarded_wer_pct"], pr["after_sense_fix"]["wer_pct"])

        # Strict finite JSON check
        raw_json = json.dumps(out, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("\u2014", raw_json)

    def test_zero_em_dashes_and_py_compile_on_all_upgraded_files(self) -> None:
        for path in (SHOWCASE_SCRIPT, WAVE_C_SCRIPT, THIS_TEST_FILE):
            self.assertTrue(path.is_file(), f"Missing file: {path}")
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", content, f"Unicode em-dash found in {path}")
            with tempfile.TemporaryDirectory() as tmp:
                py_compile.compile(str(path), cfile=str(Path(tmp) / f"{path.stem}.pyc"), doraise=True)


if __name__ == "__main__":
    unittest.main()
