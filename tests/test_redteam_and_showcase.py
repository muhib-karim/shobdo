"""Unit tests for Adversarial Bangla Red-Team Suite, Live Showcase Runner, and Fast Ear LM Rescoring."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.redteam_suite import REDTEAM_CATEGORIES, SHIPPED_V1_ONNX_SHARDS, audit_provenance_and_manifest_integrity, inspect_onnx_bytes, inspect_onnx_file, run_pure_python_redteam_audit
from scripts.colab_exp_ear_lm_rescore import _run_nbest_grid_and_top2_shallow_fusion
from shobdo.pipeline import CalibratedRepairGuard
from shobdo_ear.lm_rescore import CompactBigramLM
from tests._helpers import BAD_NUMERIC_RE, EM_DASH, REPO_ROOT, build_onnx_model, run_node_json, strict_json_loads

OWNED_FILES: tuple[Path, ...] = (REPO_ROOT / "eval" / "redteam_suite.py", REPO_ROOT / "scripts" / "colab_generate_live_showcase_and_redteam.py", REPO_ROOT / "scripts" / "colab_exp_ear_lm_rescore.py", REPO_ROOT / "tests" / "test_redteam_and_showcase.py")


class TestRedTeamAndShowcase(unittest.TestCase):
    def test_all_10_pure_python_redteam_categories_pass(self) -> None:
        report = run_pure_python_redteam_audit(REPO_ROOT)
        self.assertTrue(report["all_passed"], f"Red-team failed: {report['cases_failed']}")
        self.assertEqual((report["categories_total"], report["categories_passed"], report["cases_failed"], report["pass_rate_pct"], report["advisories_count"], report["advisories"], tuple(report["categories"].keys())), (14, 14, 0, 100.0, 0, [], REDTEAM_CATEGORIES))
        for cat_name in REDTEAM_CATEGORIES:
            cat = report["categories"][cat_name]
            self.assertTrue(cat["passed"] and cat["total_cases"] > 0 and (cat["failed_cases"], cat["advisories"]) == (0, []))

        d_case = {c["id"]: c for c in report["categories"]["numeric_currency_overflow"]["cases"]}["date_iso_yyyymmdd"]
        self.assertTrue(d_case["passed"] and d_case["advisory"] is None and "সাতই ডিসেম্বর দুই হাজার ছাব্বিশ" in d_case["observed"])
        s_case = {c["id"]: c for c in report["categories"]["ssml_injection_and_nesting"]["cases"]}["ssml_extreme_bounds"]
        self.assertTrue(s_case["passed"] and s_case["advisory"] is None)
        pm = report["categories"]["provenance_and_manifest_integrity"]["metrics"]
        self.assertTrue((pm["shipped_v1_onnx_count"], pm["shipped_v1_metadata_count"], pm["required_v1_files_verified"], pm["total_conv_integer"]) == (len(SHIPPED_V1_ONNX_SHARDS), 6, 13, 0) and pm["max_onnx_mb"] < 30.0)
        raw = json.dumps(report, ensure_ascii=False, allow_nan=False); self.assertNotIn(EM_DASH, raw); strict_json_loads(raw)

    def test_iso_date_ordering_and_py_js_parity(self) -> None:
        from shobdo_norm import normalize_text

        expected = {
            "2026-12-07": "সাতই ডিসেম্বর দুই হাজার ছাব্বিশ", "২০২৬-১২-০৭": "সাতই ডিসেম্বর দুই হাজার ছাব্বিশ",
            "1971-12-16": "ষোলোই ডিসেম্বর উনিশশো একাত্তর", "2026-01-01": "পহেলা জানুয়ারি দুই হাজার ছাব্বিশ",
            "1000-03-04": "চৌঠা মার্চ এক হাজার", "2999-11-30": "ত্রিশে নভেম্বর দুই হাজার নয়শো নিরানব্বই", "2026/12/07": "সাতই ডিসেম্বর দুই হাজার ছাব্বিশ",
            "আজ 2026-12-07 তারিখে সভা।": "আজ সাতই ডিসেম্বর দুই হাজার ছাব্বিশ তারিখে সভা।",
            "2026-12-07 থেকে 2026-12-08": "সাতই ডিসেম্বর দুই হাজার ছাব্বিশ থেকে আটই ডিসেম্বর দুই হাজার ছাব্বিশ",
            "10-20": "দশ থেকে বিশ", "১০-১৫": "দশ থেকে পনেরো", "2020-2025": "দুই হাজার বিশ থেকে দুই হাজার পঁচিশ", "২০২০-২০২৫": "দুই হাজার বিশ থেকে দুই হাজার পঁচিশ",
        }
        for src, exp in expected.items(): self.assertEqual(normalize_text(src), exp)
        self.assertEqual(normalize_text("2026-12-07"), normalize_text("০৭/১২/২০২৬"))
        invalid_iso = ["2026-13-07", "2026-00-07", "2026-12-32", "2026-12-00", "0999-12-07", "3000-12-07", "12026-12-07", "2026-12-07-08"]
        for bad in invalid_iso: self.assertNotIn("ডিসেম্বর", normalize_text(bad))
        all_cases = {s: normalize_text(s) for s in [*expected, *invalid_iso]}
        out = run_node_json("import fs from 'node:fs'; import { normalizeText } from './web/src/normalizer.js'; const pyMap = JSON.parse(fs.readFileSync(0, 'utf8')); for (const [src, exp] of Object.entries(pyMap)) { const got = normalizeText(src); if (got !== exp) throw new Error(`ISO MISMATCH: ${src} EXP=${exp} GOT=${got}`); } console.log(JSON.stringify({ n: Object.keys(pyMap).length }));", all_cases)
        self.assertEqual(out["n"], len(all_cases))

    def test_ssml_bounds_clamping_nan_inf_rejection_and_py_js_parity(self) -> None:
        from shobdo_voice.ssml import parse_ssml

        clamped_cases = [
            ('<prosody rate="99">দ্রুত</prosody>', "rate", 2.5), ('<prosody rate="2.5">সীমা</prosody>', "rate", 2.5),
            ('<prosody rate="0.25">সর্বনিম্ন</prosody>', "rate", 0.25), ('<prosody rate="0.01">অতি ধীর</prosody>', "rate", 0.25),
            ('<prosody rate="-5">ঋণাত্মক</prosody>', "rate", 0.25), ('<prosody pitch="+48st">উঁচু</prosody>', "pitch_st", 12.0),
            ('<prosody pitch="-48st">নিচু</prosody>', "pitch_st", -12.0), ('<prosody pitch="-0st">শূন্য</prosody>', "pitch_st", 0.0),
            ('<break time="99999ms"/>বিরতি', "break_ms", 5000), ('<break time="30s"/>বিরতি', "break_ms", 5000),
            ('<break time="-500ms"/>বিরতি', "break_ms", 0), ('<break time="0.5ms"/>বিরতি', "break_ms", 1), ('<break/>বিরতি', "break_ms", 250),
        ]
        py_clamped = {}
        for ssml_txt, field, exp_val in clamped_cases:
            segs = parse_ssml(ssml_txt); self.assertEqual(getattr(segs[0], field), exp_val); py_clamped[ssml_txt] = [s.to_dict() for s in segs]

        rejected = [
            '<prosody rate="NaN">বাংলা</prosody>', '<prosody rate="nan">বাংলা</prosody>', '<prosody rate="Inf">বাংলা</prosody>', '<prosody rate="-Inf">বাংলা</prosody>',
            '<prosody rate="Infinity">বাংলা</prosody>', '<prosody rate="-Infinity">বাংলা</prosody>', '<prosody rate="1e309">বাংলা</prosody>', '<prosody rate="">বাংলা</prosody>',
            '<prosody rate="   ">বাংলা</prosody>', '<prosody rate="0x10">বাংলা</prosody>', '<prosody rate="1_000">বাংলা</prosody>', '<prosody pitch="NaNst">বাংলা</prosody>',
            '<prosody pitch="infst">বাংলা</prosody>', '<prosody pitch="-Infinityst">বাংলা</prosody>', '<prosody pitch="st">বাংলা</prosody>', '<break time="NaNms"/>বাংলা',
            '<break time="Infms"/>বাংলা', '<break time="-Infs"/>বাংলা', '<break time="Infinityms"/>বাংলা', '<break time="1e308s"/>বাংলা',
            '<break time=""/>বাংলা', '<break time="ms"/>বাংলা', '<break time="s"/>বাংলা',
        ]
        for bad in rejected:
            with self.assertRaises(ValueError): parse_ssml(bad)

        out = run_node_json("import fs from 'node:fs'; import { parseSSML } from './web/src/ssml.js'; const { pyClamped, rejected } = JSON.parse(fs.readFileSync(0, 'utf8')); for (const [src, exp] of Object.entries(pyClamped)) if (JSON.stringify(parseSSML(src)) !== JSON.stringify(exp)) throw new Error('SSML MISMATCH: ' + src); for (const bad of rejected) { let threw = false; try { parseSSML(bad); } catch (e) { threw = e instanceof Error; } if (!threw) throw new Error('JS parseSSML DID NOT REJECT: ' + bad); } console.log(JSON.stringify({ ok: Object.keys(pyClamped).length, rej: rejected.length }));", {"pyClamped": py_clamped, "rejected": rejected})
        self.assertEqual((out["ok"], out["rej"]), (len(clamped_cases), len(rejected)))

    def test_provenance_category10_lean_v1_container_and_tamper_fail_closed(self) -> None:
        models_src = REPO_ROOT / "web" / "models"
        req_files = (*SHIPPED_V1_ONNX_SHARDS, "shobdo-voice-v2-lite-int8.json", "shobdo-voice-v2-pro-int8.json", "shobdo-sense-tokenizer.json", "shobdo-sense-meta.json", "shobdo-ear-meta.json", "shobdo-read-meta.json")
        legacy_files = ("shobdo-voice-v0.1.onnx", "shobdo-voice-v0.1.json", "shobdo-voice-lite-v0.1.onnx", "shobdo-voice-lite-v0.1.json")

        with tempfile.TemporaryDirectory() as tmp:
            lean_dir = Path(tmp) / "lean_models"; lean_dir.mkdir()
            for fn in ("manifest.v2.json", *req_files): os.symlink((models_src / fn).resolve(), lean_dir / fn)
            cat = audit_provenance_and_manifest_integrity(REPO_ROOT, models_dir=lean_dir)
            self.assertTrue(cat["passed"] and cat["failed_cases"] == 0)
            by_id = {c["id"]: c for c in cat["cases"]}
            for lfn in legacy_files: self.assertEqual((by_id[f"file_{lfn}"]["passed"], by_id[f"file_{lfn}"]["observed"]), (True, "optional_legacy_absent"))
            self.assertEqual((cat["metrics"]["required_v1_files_verified"], sorted(cat["metrics"]["optional_legacy_absent"]), cat["metrics"]["optional_legacy_present"]), (13, sorted(legacy_files), []))

            for drop_fn in ("shobdo-read-det-int8.onnx", "shobdo-read-meta.json"):
                (lean_dir / drop_fn).unlink()
                bad_cat = audit_provenance_and_manifest_integrity(REPO_ROOT, models_dir=lean_dir)
                self.assertTrue(not bad_cat["passed"] and bad_cat["failed_cases"] >= 1)
                os.symlink((models_src / drop_fn).resolve(), lean_dir / drop_fn)

            tampered = lean_dir / "shobdo-voice-v0.1.json"; shutil.copy2(models_src / "shobdo-voice-v0.1.json", tampered)
            raw = bytearray(tampered.read_bytes()); raw[-1] ^= 0x01; tampered.write_bytes(bytes(raw))
            cat_tamp = audit_provenance_and_manifest_integrity(REPO_ROOT, models_dir=lean_dir)
            self.assertTrue(not cat_tamp["passed"] and cat_tamp["failed_cases"] >= 1)

    def test_onnx_protobuf_inspector_detects_disallowed_ops_and_matches_shipped_counts(self) -> None:
        info = inspect_onnx_bytes(build_onnx_model([("conv_0", "ConvInteger"), ("qmm_1", "MatMulNBits"), ("sgm_head_proj", "MatMul")], graph_name="", opset=None, ir_version=None))
        self.assertEqual((info["graph_found"], info["op_count"], info["conv_integer_count"], info["matmul_nbits_count"], info["sgm_node_count"]), (True, 3, 1, 1, 1))
        det_info, rec_info = inspect_onnx_file(REPO_ROOT / "web" / "models" / "shobdo-read-det-int8.onnx"), inspect_onnx_file(REPO_ROOT / "web" / "models" / "shobdo-read-rec-int8.onnx")
        self.assertEqual((det_info["op_count"], rec_info["op_count"], det_info["conv_integer_count"], rec_info["conv_integer_count"], rec_info["sgm_node_count"]), (105, 413, 0, 0, 0))

    def test_repair_guard_adversarial_and_reduplication_preservation(self) -> None:
        guard = CalibratedRepairGuard.for_asr()
        for src, rw, reason in (("আমি বাড়ি যাচ্ছি", "আমি আমি আমি বাড়ি যাচ্ছি", "degenerate_repetition"), ("বাংলা ভাষা সুন্দর", "বাংলা language সুন্দর", "spurious_script_switch"), ("বাংলা ভাষা", "<fix> বাংলা ভাষা", "spurious_script_switch"), ("বাংলা ভাষা", "[Barishal] বাংলা ভাষা", "spurious_script_switch")):
            self.assertEqual(guard.evaluate_rewrite(src, rw, confidence=0.5).reason, reason)
        for src, rw in (("ধিরে ধিরে চলো", "ধীরে ধীরে চলো"), ("বড়ো বড়ো গাছ", "বড় বড় গাছ")):
            ok = guard.evaluate_rewrite(src, rw, confidence=0.5); self.assertEqual((ok.accepted, ok.text), (True, rw))

    def test_live_showcase_dry_run_generates_valid_xml_and_finite_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "colab_generate_live_showcase_and_redteam.py"), "--dry-run", "--out-dir", str(out_dir)], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"--dry-run failed:\n{proc.stdout}\n{proc.stderr}")
            voice_svg_p, ocr_svg_p, bundle_p = out_dir / "docs" / "charts" / "v2_live_voice_spectrogram.svg", out_dir / "docs" / "charts" / "v2_live_ocr_gallery.svg", out_dir / "live_showcase_bundle.tar.gz"
            s_raw, r_raw = (out_dir / "live_showcase_v1.json").read_text(encoding="utf-8"), (out_dir / "redteam_audit_v1.json").read_text(encoding="utf-8")
            self.assertTrue(EM_DASH not in s_raw and EM_DASH not in r_raw)
            s_data, r_data = strict_json_loads(s_raw), strict_json_loads(r_raw)
            self.assertEqual((s_data["dry_run"], r_data["all_passed"], len(s_data["sense"]["modes_covered"]), len(s_data["sense"]["regions_covered"]), len(s_data["voice"]["samples"]), len(s_data["read"]["samples"])), (True, True, 10, 5, 4, 4))

            for svg_path in (voice_svg_p, ocr_svg_p):
                raw_svg = svg_path.read_text(encoding="utf-8"); self.assertNotIn(EM_DASH, raw_svg)
                root = ET.fromstring(raw_svg); self.assertTrue(root.tag.endswith("svg") and root.attrib.get("viewBox"))
                for elem in root.iter():
                    for txt in (elem.text, elem.tail, *elem.attrib.values()):
                        if txt: self.assertIsNone(BAD_NUMERIC_RE.search(txt))
            img_elems = [e for e in ET.fromstring(ocr_svg_p.read_text(encoding="utf-8")).iter() if e.tag.endswith("image")]
            self.assertEqual(len(img_elems), 4)
            for ie in img_elems:
                href = ie.attrib.get("href", "")
                self.assertTrue(href.startswith("data:image/png;base64,") and base64.b64decode(href.split(",", 1)[1]).startswith(b"\x89PNG\r\n\x1a\n"))
            with tarfile.open(bundle_p, "r:gz") as tf: names = set(tf.getnames())
            self.assertTrue({"live_showcase_v1.json", "redteam_audit_v1.json", "docs/charts/v2_live_voice_spectrogram.svg", "docs/charts/v2_live_ocr_gallery.svg"} <= names)

    def test_ear_lm_rescore_dry_run_and_fast_nbest_grid(self) -> None:
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "colab_exp_ear_lm_rescore.py"), "--dry-run"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertTrue(proc.returncode == 0 and EM_DASH not in proc.stdout, f"ear_lm_rescore --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
        payload = strict_json_loads(proc.stdout)
        self.assertTrue((payload["dry_run"], payload["nbest_grid_cells"], payload["shallow_fusion_top2_count"]) == (True, 15, 2) and payload["lm_bytes"] < 300_000)

        pieces = ["<blk>", "\u2581বাংলা", "\u2581ভাষা", "\u2581সুন্দর", "\u2581কাজ"]
        lm = CompactBigramLM.from_texts(["বাংলা ভাষা সুন্দর"] * 25 + ["বাংলা কাজ"], max_json_bytes=280_000)
        lp_ambig = [[-5.0, -0.05, -4.0, -4.0, -4.0], [-0.05, -5.0, -5.0, -5.0, -5.0], [-5.0, -4.0, -0.05, -4.0, -4.0], [-5.0, -4.0, -4.0, -0.22, -0.10]]
        sweep = _run_nbest_grid_and_top2_shallow_fusion([lp_ambig], ["বাংলা ভাষা সুন্দর"], pieces, lm, beam_size=4)
        self.assertEqual((len(sweep["grid"]), len(sweep["shallow_fusion_top2"]), sweep["beam_hyps"][0], sweep["best_hyps"][0]), (15, 2, "বাংলা ভাষা কাজ", "বাংলা ভাষা সুন্দর"))
        self.assertTrue(all(r["lm_weight"] > 0.0 and r["method"] == "step_shallow_fusion" for r in sweep["shallow_fusion_top2"]) and sweep["best_cell"]["cer_pct"] < sweep["beam_res"]["cer_pct"])

    def test_py_compile_and_zero_em_dashes_across_owned_files(self) -> None:
        for path in OWNED_FILES:
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            py_compile.compile(str(path), doraise=True)
            self.assertNotIn(EM_DASH, path.read_text(encoding="utf-8"), f"Em-dash in {path}")


if __name__ == "__main__":
    unittest.main()
