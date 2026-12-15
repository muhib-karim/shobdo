"""Unit tests for KN3-LM v2 (`--preset exp_ear_011_v2`) and SOTA Baselines v2 upgrades.

Covers:
  1. `scripts/build_ear_kn_lm.py`:
     - Backward-compatible `exp_ear_009` defaults vs `--preset exp_ear_011_v2` scaled caps
       (`50k/80k/65k`, `<= 1.45 MB` gzipped, `schema_version=2`).
     - Clean-room provenance for all registered v2 sources (BanglaPRCorpus, BanglaGEC,
       SUBAK.KO, IndicTTS, BanglaTLit, Vashantor, optional Sangraha, FLEURS).
     - Strict 4-layer exact + 13-gram MinHash near-duplicate scrubbing (0 leakage).
     - Graceful fallback when optional `ai4bharat/sangraha` streaming is unavailable.
     - End-to-end `--preset exp_ear_011_v2 --dry-run` + Python (`shobdo/kn_lm.py`,
       `shobdo/ear.py`) and Node.js (`web/src/kn_lm.js`) drop-in score parity.
  2. `scripts/colab_exp_sota_baselines.py`:
     - Task 1 ASR evaluates BOTH raw Ear Beam-8 AND Ear + KN3 LM (`shobdo-ear-kn3-lm.json.gz`)
       across `SUBAK.KO`, `IndicTTS`, and `FLEURS-bn`.
     - Task 3 OCR reads live shipped `shobdo-read-meta.json` revision (`v2.2`/`v2.3`, never
       hardcoded `v2.1`) across Printed, Wild Camera, and `BN-HTRd`.
     - Optional `--include-sense-banglat5` Task 5 evaluates Shobdo Sense v2 INT8 (48.13 MB)
       vs clean-room Apache-2.0 `google/flan-t5-small` + published BanglaT5 (247M) reference
       while keeping `csebuetnlp/banglat5` strictly blocked (0 provenance violations).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_ear_kn_lm as kn_builder  # noqa: E402
from scripts import colab_exp_sota_baselines as sota  # noqa: E402
from scripts.verify_provenance import verify_registry_and_ast  # noqa: E402
from shobdo.ear import load_ear_lm  # noqa: E402
from shobdo.kn_lm import ModifiedKneserNeyLM  # noqa: E402


def _strict_json_load(path: Path) -> dict:
    def _reject(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant in {path}: {token!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


class TestKn3LmV2Preset(unittest.TestCase):
    def test_presets_backward_compat_and_exp_ear_011_v2_caps(self) -> None:
        self.assertIn("exp_ear_009", kn_builder.KN_LM_PRESETS)
        self.assertIn("exp_ear_011_v2", kn_builder.KN_LM_PRESETS)

        # Default (no --preset) stays 100% backward-compatible with EXP-EAR-009
        d_args = kn_builder.parse_args([])
        self.assertEqual(d_args.preset, "exp_ear_009")
        self.assertEqual(d_args.experiment_id, "EXP-EAR-009")
        self.assertEqual(d_args.max_unigrams, 30_000)
        self.assertEqual(d_args.max_bigrams, 45_000)
        self.assertEqual(d_args.max_trigrams, 35_000)
        self.assertEqual(d_args.max_gzip_bytes, 1_480_000)
        self.assertEqual(d_args.banglapr_cap, 80_000)
        self.assertEqual(d_args.banglagec_cap, 80_000)
        self.assertEqual(d_args.banglatlit_cap, 0)
        self.assertEqual(d_args.vashantor_cap, 0)
        self.assertEqual(d_args.sangraha_cap, 0)

        # --preset exp_ear_011_v2 expands vocab/n-gram caps cleanly under 1.45 MB gzip budget
        v2_args = kn_builder.parse_args(["--preset", "exp_ear_011_v2"])
        self.assertEqual(v2_args.preset, "exp_ear_011_v2")
        self.assertEqual(v2_args.experiment_id, "EXP-EAR-011")
        self.assertEqual(v2_args.max_unigrams, 50_000)
        self.assertEqual(v2_args.max_bigrams, 80_000)
        self.assertEqual(v2_args.max_trigrams, 65_000)
        self.assertLessEqual(v2_args.max_gzip_bytes, 1_450_000)
        self.assertLess(v2_args.max_gzip_bytes, kn_builder.MAX_GZIP_BUDGET_BYTES)
        self.assertGreater(v2_args.banglapr_cap, d_args.banglapr_cap)
        self.assertGreater(v2_args.banglagec_cap, d_args.banglagec_cap)
        self.assertGreater(v2_args.banglatlit_cap, 0)
        self.assertGreater(v2_args.vashantor_cap, 0)
        self.assertGreater(v2_args.sangraha_cap, 0)

        # Explicit CLI flags override preset cleanly
        ov_args = kn_builder.parse_args(
            ["--preset", "exp_ear_011_v2", "--max-unigrams", "42000", "--sangraha-cap", "0"]
        )
        self.assertEqual(ov_args.max_unigrams, 42_000)
        self.assertEqual(ov_args.max_bigrams, 80_000)
        self.assertEqual(ov_args.sangraha_cap, 0)

        with self.assertRaises(ValueError):
            kn_builder.get_kn_lm_preset("nonexistent_preset")

    def test_v2_provenance_all_clean_room_sources(self) -> None:
        prov = kn_builder.verify_kn_lm_provenance(preset="exp_ear_011_v2")
        self.assertTrue(prov["ok"])
        self.assertEqual(prov["preset"], "exp_ear_011_v2")
        self.assertEqual(prov["experiment_id"], "EXP-EAR-011")
        expected_sources = {
            "mehedihasanbijoy/BanglaPRCorpus": "MIT",
            "nahid-hub/BanglaGEC": "CC-BY-4.0",
            "SUST-CSE-Speech/SUBAK.KO": "CC-BY-4.0",
            "SPRINGLab/IndicTTS_Bengali": "CC-BY-4.0",
            "aplycaebous/BanglaTLit": "MIT",
            "zmsali/bangla-dialect-normalization": "Apache-2.0",
            "ai4bharat/sangraha": "CC-BY-4.0",
            "google/fleurs": "CC-BY-4.0",
        }
        for cid, spdx in expected_sources.items():
            self.assertIn(cid, prov["entries"], f"Missing registered v2 corpus {cid!r}")
            self.assertEqual(prov["entries"][cid]["spdx"], spdx)

    def test_v2_exact_and_minhash_near_dup_scrubbing_and_budget(self) -> None:
        heldout = [
            "গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে এবং পরীক্ষায় থাকবে",
            "জলপাইগুড়ি শহরে বৃষ্টি হতে পারে আগামীকাল",
        ]
        train = [
            "বাংলা ভাষা আমাদের গর্ব এবং সাংস্কৃতিক ঐতিহ্য",
            "বিজ্ঞান ও প্রযুক্তির উন্নতিতে শিক্ষার্থীরা এগিয়ে যাচ্ছে",
            "সিলেট ও চট্টগ্রামের আঞ্চলিক ভাষা আমাদের ঐতিহ্য",
            # Exact leak
            "জলপাইগুড়ি শহরে বৃষ্টি হতে পারে আগামীকাল",
            # 13-gram MinHash near-duplicate leak (trailing punctuation difference)
            "গোপন মূল্যায়ন বাক্য যা অবশ্যই বাদ যাবে এবং পরীক্ষায় থাকবে।",
        ]
        lm, summ = kn_builder.scrub_and_fit_kn_lm(
            train,
            heldout,
            max_unigrams=50_000,
            max_bigrams=80_000,
            max_trigrams=65_000,
            max_gzip_bytes=1_450_000,
        )
        self.assertEqual(summ["leakage_violations"], 0)
        self.assertEqual(summ["clean_sentences"], 3)
        self.assertGreaterEqual(summ["scrub"]["exact_dropped"], 1)
        self.assertGreaterEqual(summ["scrub"]["near_dup_dropped"], 1)
        self.assertEqual(summ["lm_schema_version"], 2)
        self.assertTrue(summ["under_target_budget"])
        self.assertTrue(summ["under_1_5mb"])
        self.assertLessEqual(summ["gzip_bytes"], 1_450_000)
        self.assertEqual(lm.to_dict()["schema_version"], 2)

    def test_optional_sangraha_graceful_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Disabled cap=0 returns immediately without network
            rows0, st0 = kn_builder._load_optional_sangraha_bn_sample(Path(tmp), cap=0)
            self.assertEqual(rows0, [])
            self.assertEqual(st0["status"], "disabled")

            # Simulated gated / offline failure degrades gracefully to empty list
            with mock.patch.dict(sys.modules, {"datasets": None, "huggingface_hub": None}):
                rows_fb, st_fb = kn_builder._load_optional_sangraha_bn_sample(Path(tmp), cap=100)
            self.assertEqual(rows_fb, [])
            self.assertEqual(st_fb["status"], "fallback_unavailable")
            self.assertIn("reason", st_fb)

    def test_exp_ear_011_v2_dry_run_cli_and_python_js_dropin_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "kn3_v2_dry"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "build_ear_kn_lm.py"),
                    "--preset",
                    "exp_ear_011_v2",
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"exp_ear_011_v2 --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["experiment_id"], "EXP-EAR-011")
            self.assertEqual(payload["preset"], "exp_ear_011_v2")
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["caps"]["max_unigrams"], 50_000)
            self.assertEqual(payload["caps"]["max_bigrams"], 80_000)
            self.assertEqual(payload["caps"]["max_trigrams"], 65_000)
            self.assertEqual(payload["caps"]["max_gzip_bytes"], 1_450_000)
            self.assertEqual(payload["lm_artifact"]["schema_version"], 2)
            self.assertEqual(payload["lm_artifact"]["leakage_violations"], 0)
            self.assertTrue(payload["lm_artifact"]["under_target_budget"])
            self.assertTrue(payload["lm_artifact"]["under_1_5mb"])
            self.assertLessEqual(payload["lm_artifact"]["gzip_bytes"], 1_450_000)
            self.assertEqual(payload["lm_artifact"]["roundtrip_max_abs_err"], 0.0)

            lm_path = out_dir / kn_builder.LM_ARTIFACT_NAME
            self.assertTrue(lm_path.is_file())
            self.assertTrue((out_dir / kn_builder.EVAL_REPORT_NAME).is_file())

            # Drop-in Python compatibility via both ModifiedKneserNeyLM.load and shobdo.ear.load_ear_lm
            py_lm = load_ear_lm(lm_path)
            self.assertIsInstance(py_lm, ModifiedKneserNeyLM)
            probes = [
                "বিজ্ঞান ও প্রযুক্তির উন্নতিতে",
                "জলপাইগুড়ি শহরে বৃষ্টি",
                "সিলেট ও চট্টগ্রামের আঞ্চলিক ভাষা",
            ]
            py_scores = {s: py_lm.score(s, char_backoff_weight=0.70) for s in probes}

            # Drop-in JS compatibility via web/src/kn_lm.js
            node_script = f"""
import fs from 'node:fs';
import {{ loadEarLmFromBytes, rescoreCtcNbestWithKnLm }} from './web/src/kn_lm.js';
const bytes = fs.readFileSync({json.dumps(str(lm_path))});
const lm = await loadEarLmFromBytes(bytes);
const probes = {json.dumps(probes, ensure_ascii=False)};
const scores = {{}};
for (const s of probes) scores[s] = lm.score(s, true, 0.70);
const rescored = rescoreCtcNbestWithKnLm([['বিগ্যান ও প্রযুক্তির', -1.10], ['বিজ্ঞান ও প্রযুক্তির', -1.20]], lm, 0.25, 0.15, 0.70);
console.log(JSON.stringify({{ vocabSize: lm.vocabSize, scores, top: rescored[0].text }}));
"""
            node_res = subprocess.run(
                ["node", "--input-type=module", "-e", node_script],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(node_res.returncode, 0, f"web/src/kn_lm.js parity check failed:\n{node_res.stderr}")
            js_out = json.loads(node_res.stdout)
            self.assertEqual(js_out["vocabSize"], py_lm.vocab_size)
            self.assertEqual(js_out["top"], "বিজ্ঞান ও প্রযুক্তির")
            for sent, py_sc in py_scores.items():
                self.assertAlmostEqual(js_out["scores"][sent], py_sc, places=6)


class TestSotaBaselinesV2Upgrades(unittest.TestCase):
    def test_ear_beam8_and_kn3_lm_evaluated_on_all_three_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = sota.main(["--dry-run", "--tasks", "asr", "--out-dir", tmp, "--seed", "20261209"])
            self.assertEqual(rc, 0)
            payload = _strict_json_load(Path(tmp) / "sota_baselines_v1.json")
            self.assertEqual(sota.validate_sota_baselines_payload(payload), [])

            asr = payload["tasks"]["asr"]
            self.assertIn("ear_kn3_lm", asr)
            self.assertEqual(asr["ear_kn3_lm"]["lm_artifact"], "shobdo-ear-kn3-lm.json.gz")
            self.assertTrue(asr["ear_kn3_lm"]["loaded"])
            self.assertEqual(asr["ear_kn3_lm"]["lm_schema_version"], 2)

            for sp in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
                rep = asr["splits"][sp]
                self.assertIn("shobdo_ear_v14_beam8", rep["models"])
                self.assertIn("ear_kn3_lm", rep)
                kn3 = rep["ear_kn3_lm"]
                self.assertEqual(kn3["model_id"], "shobdo_ear_v14_beam8_kn3_lm")
                self.assertEqual(kn3["lm_artifact"], "shobdo-ear-kn3-lm.json.gz")
                self.assertLessEqual(kn3["delta_cer_vs_beam8_pp"], 0.0)
                self.assertIn("cer", kn3["paired_vs_shobdo_beam8"])
                self.assertIn("wer", kn3["paired_vs_shobdo_beam8"])
                self.assertIn("pareto_frontier_with_kn3_lm", rep)
                self.assertIn(sp, asr["ear_kn3_lm"]["per_split"])

        # Direct helper test using live shipped KN3 LM
        lm_path = REPO_ROOT / "web" / "models" / "shobdo-ear-kn3-lm.json.gz"
        lm = load_ear_lm(lm_path)
        hyps, ms = sota.rescore_ear_nbest_hypotheses(
            [[("বিগ্যান ও প্রযুক্তির", -1.10), ("বিজ্ঞান ও প্রযুক্তির", -1.20)]],
            lm,
            lm_weight=0.25,
            word_bonus=0.15,
            char_backoff_weight=0.70,
        )
        self.assertEqual(hyps, ["বিজ্ঞান ও প্রযুক্তির"])
        self.assertGreaterEqual(ms, 0.0)

    def test_read_eval_reads_live_shipped_meta_v22_and_v23_dynamically(self) -> None:
        # 1. Live shipped repo meta (`web/models/shobdo-read-meta.json` is currently v2.2 / EXP-READ-005)
        shipped_meta = sota.load_shipped_read_meta(REPO_ROOT / "web" / "models")
        self.assertEqual(shipped_meta["revision"], "v2.3")
        self.assertEqual(shipped_meta["experiment_id"], "EXP-READ-006")
        self.assertAlmostEqual(shipped_meta["disk_mb"], 7.01, places=2)
        self.assertIn("v2.3", shipped_meta["display_label"])

        # 2. Simulated v2.3 upgrade in a temp models dir propagates dynamically without code edits
        with tempfile.TemporaryDirectory() as tmp:
            fake_models = Path(tmp) / "models_v23"
            fake_models.mkdir()
            (fake_models / "shobdo-read-meta.json").write_text(
                json.dumps(
                    {
                        "model": "shobdo-read",
                        "version": "2.3",
                        "experiment_id": "EXP-READ-006",
                        "preset": "exp_read_006_h100",
                        "det_file": "shobdo-read-det-int8.onnx",
                        "rec_file": "shobdo-read-rec-int8.onnx",
                        "max_w": 640,
                        "total_mb": 7.01,
                    }
                ),
                encoding="utf-8",
            )
            out_dir = Path(tmp) / "out"
            rc = sota.main(["--dry-run", "--tasks", "ocr", "--models-dir", str(fake_models), "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            payload = _strict_json_load(out_dir / "sota_baselines_v1.json")
            self.assertEqual(sota.validate_sota_baselines_payload(payload), [])

            ocr = payload["tasks"]["ocr"]
            self.assertEqual(ocr["read_revision"], "v2.3")
            self.assertEqual(ocr["read_experiment_id"], "EXP-READ-006")
            self.assertEqual(ocr["read_preset"], "exp_read_006_h100")
            self.assertEqual(payload["summary"]["ocr_read_revision"], "v2.3")
            self.assertEqual(
                set(ocr["splits"].keys()),
                {"printed_multifont", "wild_camera_printed", "bn_htrd_handwritten"},
            )
            for rep in ocr["splits"].values():
                self.assertEqual(rep["read_revision"], "v2.3")
                read_rec = rep["models"]["shobdo_read_v21_int8"]
                self.assertEqual(read_rec["model_revision"], "v2.3")
                self.assertIn("v2.3", read_rec["display_name"])
                self.assertAlmostEqual(read_rec["disk_mb"], 7.01, places=2)

    def test_optional_include_sense_banglat5_dry_run_and_cleanroom_governance(self) -> None:
        self.assertEqual(
            sota._strip_sense_dialect_output("[Sylhet] তোমার নাম কী? | What is your name?"),
            ("Sylhet", "তোমার নাম কী?"),
        )
        self.assertEqual(sota._strip_sense_dialect_output("আমি বাংলায় গান গাই"), (None, "আমি বাংলা\u09df গান গাই"))

        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "colab_exp_sota_baselines.py"),
                    "--dry-run",
                    "--include-sense-banglat5",
                    "--out-dir",
                    tmp,
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"--include-sense-banglat5 failed:\n{proc.stdout}\n{proc.stderr}")
            payload = _strict_json_load(Path(tmp) / "sota_baselines_v1.json")
            self.assertEqual(sota.validate_sota_baselines_payload(payload), [])
            self.assertEqual(payload["tasks_requested"], ["asr", "snr", "ocr", "tts", "sense"])
            self.assertEqual(payload["provenance"]["sense_cleanroom_baseline"], "google/flan-t5-small")
            self.assertTrue(payload["provenance"]["banglat5_blocked_reference_only"])

            sense = payload["tasks"]["sense"]
            self.assertEqual(sense["anchor_model"], "shobdo_sense_v2_int8")
            self.assertEqual(sense["cleanroom_live_baseline"], "google/flan-t5-small")
            self.assertAlmostEqual(sense["sense_disk_mb"], 48.13, delta=0.5)
            self.assertEqual(set(sense["splits"].keys()), {"vashantor_dialect_test", "banglatlit_bn_test"})

            vash = sense["splits"]["vashantor_dialect_test"]
            self.assertEqual(set(vash["models"].keys()), {"shobdo_sense_v2_int8", "flan_t5_small_cleanroom"})
            self.assertIn("cer", vash["models"]["flan_t5_small_cleanroom"]["paired_vs_shobdo_sense"])
            pub_bt5 = vash["published_banglat5_reference"]
            self.assertTrue(pub_bt5["blocked_from_download"])
            self.assertEqual(pub_bt5["n_regions"], 5)
            self.assertGreater(pub_bt5["size_ratio_vs_shobdo"], 20.0)
            self.assertIn("cer", pub_bt5["paired_5region_vs_shobdo_sense"])
            self.assertIn("wer", pub_bt5["paired_5region_vs_shobdo_sense"])


class TestOwnedFilesHygieneAndProvenance(unittest.TestCase):
    def test_zero_em_dashes_compile_and_zero_provenance_violations(self) -> None:
        owned = [
            REPO_ROOT / "scripts" / "build_ear_kn_lm.py",
            REPO_ROOT / "scripts" / "colab_exp_sota_baselines.py",
            Path(__file__).resolve(),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for p in owned:
                src = p.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", src, f"Forbidden Unicode em-dash found in {p}")
                ast.parse(src, filename=str(p))
                py_compile.compile(str(p), cfile=str(Path(tmp) / (p.stem + ".pyc")), doraise=True)

        prov_res = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(prov_res["violations"], [], f"Provenance violations: {prov_res['violations']}")


if __name__ == "__main__":
    unittest.main()
