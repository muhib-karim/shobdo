"""Unit tests for Adversarial Bangla Red-Team Suite, Live Showcase Runner, and Fast Ear LM Rescoring."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.redteam_suite import (
    REDTEAM_CATEGORIES,
    SHIPPED_V1_ONNX_SHARDS,
    audit_provenance_and_manifest_integrity,
    inspect_onnx_bytes,
    inspect_onnx_file,
    run_pure_python_redteam_audit,
)
from scripts.colab_exp_ear_lm_rescore import _run_nbest_grid_and_top2_shallow_fusion
from shobdo.pipeline import CalibratedRepairGuard
from shobdo_ear.lm_rescore import CompactBigramLM

_BAD_NUMERIC_RE = re.compile(r"(?:\bNaN\b|\bundefined\b|\bInfinity\b)", re.IGNORECASE)
_EM_DASH = "\u2014"

OWNED_FILES: tuple[Path, ...] = (
    REPO_ROOT / "eval" / "redteam_suite.py",
    REPO_ROOT / "scripts" / "colab_generate_live_showcase_and_redteam.py",
    REPO_ROOT / "scripts" / "colab_exp_ear_lm_rescore.py",
    REPO_ROOT / "tests" / "test_redteam_and_showcase.py",
)


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_bytes(field_no: int, payload: bytes) -> bytes:
    return _pb_varint((field_no << 3) | 2) + _pb_varint(len(payload)) + payload


def _build_synthetic_onnx(nodes: list[tuple[str, str]]) -> bytes:
    """Build a minimal valid ONNX ModelProto wire buffer with (node_name, op_type) pairs."""
    graph_parts = []
    for name, op_type in nodes:
        node_msg = _pb_bytes(3, name.encode("utf-8")) + _pb_bytes(4, op_type.encode("utf-8"))
        graph_parts.append(_pb_bytes(1, node_msg))
    graph_msg = b"".join(graph_parts)
    return _pb_bytes(7, graph_msg)


def _strict_json_loads(raw: str) -> dict:
    def _reject_const(tok: str):
        raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")

    return json.loads(raw, parse_constant=_reject_const)


class TestRedTeamAndShowcase(unittest.TestCase):
    def test_all_10_pure_python_redteam_categories_pass(self) -> None:
        report = run_pure_python_redteam_audit(REPO_ROOT)
        self.assertTrue(report["all_passed"], f"Red-team audit failed: {report['cases_failed']} failed cases")
        self.assertEqual(report["categories_total"], 10)
        self.assertEqual(report["categories_passed"], 10)
        self.assertEqual(report["cases_failed"], 0)
        self.assertEqual(report["pass_rate_pct"], 100.0)
        self.assertEqual(report["advisories_count"], 0, f"Unexpected open advisories: {report['advisories']}")
        self.assertEqual(report["advisories"], [])
        self.assertEqual(tuple(report["categories"].keys()), REDTEAM_CATEGORIES)

        for cat_name in REDTEAM_CATEGORIES:
            cat = report["categories"][cat_name]
            self.assertTrue(cat["passed"], f"Category {cat_name} failed")
            self.assertGreater(cat["total_cases"], 0)
            self.assertEqual(cat["failed_cases"], 0)
            self.assertEqual(cat["advisories"], [], f"Category {cat_name} has open advisories: {cat['advisories']}")

        num_cases = {c["id"]: c for c in report["categories"]["numeric_currency_overflow"]["cases"]}
        self.assertIn("date_iso_yyyymmdd", num_cases)
        self.assertTrue(num_cases["date_iso_yyyymmdd"]["passed"])
        self.assertIsNone(num_cases["date_iso_yyyymmdd"]["advisory"])
        self.assertIn("সাতই ডিসেম্বর দুই হাজার ছাব্বিশ", num_cases["date_iso_yyyymmdd"]["observed"])

        ssml_cases = {c["id"]: c for c in report["categories"]["ssml_injection_and_nesting"]["cases"]}
        self.assertIn("ssml_extreme_bounds", ssml_cases)
        self.assertTrue(ssml_cases["ssml_extreme_bounds"]["passed"])
        self.assertIsNone(ssml_cases["ssml_extreme_bounds"]["advisory"])

        prov_metrics = report["categories"]["provenance_and_manifest_integrity"]["metrics"]
        self.assertEqual(prov_metrics["shipped_v1_onnx_count"], len(SHIPPED_V1_ONNX_SHARDS))
        self.assertEqual(prov_metrics["shipped_v1_metadata_count"], 6)
        self.assertEqual(prov_metrics["required_v1_files_verified"], 13)
        self.assertEqual(prov_metrics["total_conv_integer"], 0)
        self.assertLess(prov_metrics["max_onnx_mb"], 30.0)

        raw = json.dumps(report, ensure_ascii=False, allow_nan=False)
        self.assertNotIn(_EM_DASH, raw)
        _strict_json_loads(raw)

    def test_iso_date_ordering_and_py_js_parity(self) -> None:
        from shobdo_norm import normalize_text

        expected_valid = {
            "2026-12-07": "সাতই ডিসেম্বর দুই হাজার ছাব্বিশ",
            "২০২৬-১২-০৭": "সাতই ডিসেম্বর দুই হাজার ছাব্বিশ",
            "1971-12-16": "ষোলোই ডিসেম্বর উনিশশো একাত্তর",
            "2026-01-01": "পহেলা জানুয়ারি দুই হাজার ছাব্বিশ",
            "1000-03-04": "চৌঠা মার্চ এক হাজার",
            "2999-11-30": "ত্রিশে নভেম্বর দুই হাজার নয়শো নিরানব্বই",
            "2026/12/07": "সাতই ডিসেম্বর দুই হাজার ছাব্বিশ",
            "আজ 2026-12-07 তারিখে সভা।": "আজ সাতই ডিসেম্বর দুই হাজার ছাব্বিশ তারিখে সভা।",
            "2026-12-07 থেকে 2026-12-08": "সাতই ডিসেম্বর দুই হাজার ছাব্বিশ থেকে আটই ডিসেম্বর দুই হাজার ছাব্বিশ",
        }
        for src, exp in expected_valid.items():
            got = normalize_text(src)
            self.assertEqual(got, exp, f"ISO date mismatch for {src!r}")
        self.assertEqual(normalize_text("2026-12-07"), normalize_text("০৭/১২/২০২৬"))

        # Non-date hyphenated numeric ranges remain untouched
        expected_ranges = {
            "10-20": "দশ থেকে বিশ",
            "১০-১৫": "দশ থেকে পনেরো",
            "2020-2025": "দুই হাজার বিশ থেকে দুই হাজার পঁচিশ",
            "২০২০-২০২৫": "দুই হাজার বিশ থেকে দুই হাজার পঁচিশ",
        }
        for src, exp in expected_ranges.items():
            self.assertEqual(normalize_text(src), exp, f"Range regressed for {src!r}")

        # Invalid calendar dates or multi-part codes must not falsely expand to month names
        invalid_iso = [
            "2026-13-07",
            "2026-00-07",
            "2026-12-32",
            "2026-12-00",
            "0999-12-07",
            "3000-12-07",
            "12026-12-07",
            "2026-12-07-08",
        ]
        for bad in invalid_iso:
            out = normalize_text(bad)
            self.assertNotIn("ডিসেম্বর", out, f"Invalid ISO date {bad!r} falsely matched date regex: {out!r}")

        all_cases = {src: normalize_text(src) for src in [*expected_valid.keys(), *expected_ranges.keys(), *invalid_iso]}
        js = f"""
import {{ normalizeText }} from './web/src/normalizer.js';
const pyMap = {json.dumps(all_cases, ensure_ascii=False)};
for (const [src, exp] of Object.entries(pyMap)) {{
  const got = normalizeText(src);
  if (got !== exp) {{
    console.error('ISO NORM MISMATCH:', src, 'EXP:', exp, 'GOT:', got);
    process.exit(1);
  }}
}}
console.log('ISO_NORM_PARITY_OK:' + Object.keys(pyMap).length);
"""
        proc = subprocess.run(["node", "--input-type=module", "-e", js], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"JS ISO norm parity failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("ISO_NORM_PARITY_OK:", proc.stdout)

    def test_ssml_bounds_clamping_nan_inf_rejection_and_py_js_parity(self) -> None:
        from shobdo_voice.ssml import parse_ssml

        clamped_cases = [
            ('<prosody rate="99">দ্রুত</prosody>', 0, "rate", 2.5),
            ('<prosody rate="2.5">সীমা</prosody>', 0, "rate", 2.5),
            ('<prosody rate="0.25">সর্বনিম্ন</prosody>', 0, "rate", 0.25),
            ('<prosody rate="0.01">অতি ধীর</prosody>', 0, "rate", 0.25),
            ('<prosody rate="-5">ঋণাত্মক</prosody>', 0, "rate", 0.25),
            ('<prosody pitch="+48st">উঁচু</prosody>', 0, "pitch_st", 12.0),
            ('<prosody pitch="-48st">নিচু</prosody>', 0, "pitch_st", -12.0),
            ('<prosody pitch="-0st">শূন্য</prosody>', 0, "pitch_st", 0.0),
            ('<break time="99999ms"/>বিরতি', 0, "break_ms", 5000),
            ('<break time="30s"/>বিরতি', 0, "break_ms", 5000),
            ('<break time="-500ms"/>বিরতি', 0, "break_ms", 0),
            ('<break time="0.5ms"/>বিরতি', 0, "break_ms", 1),
            ('<break/>বিরতি', 0, "break_ms", 250),
        ]
        py_clamped: dict[str, list[dict]] = {}
        for ssml_txt, idx, field, exp_val in clamped_cases:
            segs = parse_ssml(ssml_txt)
            self.assertEqual(getattr(segs[idx], field), exp_val, f"SSML clamp mismatch for {ssml_txt!r}")
            py_clamped[ssml_txt] = [s.to_dict() for s in segs]

        rejected_vectors = [
            '<prosody rate="NaN">বাংলা</prosody>',
            '<prosody rate="nan">বাংলা</prosody>',
            '<prosody rate="Inf">বাংলা</prosody>',
            '<prosody rate="-Inf">বাংলা</prosody>',
            '<prosody rate="Infinity">বাংলা</prosody>',
            '<prosody rate="-Infinity">বাংলা</prosody>',
            '<prosody rate="1e309">বাংলা</prosody>',
            '<prosody rate="">বাংলা</prosody>',
            '<prosody rate="   ">বাংলা</prosody>',
            '<prosody rate="0x10">বাংলা</prosody>',
            '<prosody rate="1_000">বাংলা</prosody>',
            '<prosody pitch="NaNst">বাংলা</prosody>',
            '<prosody pitch="infst">বাংলা</prosody>',
            '<prosody pitch="-Infinityst">বাংলা</prosody>',
            '<prosody pitch="st">বাংলা</prosody>',
            '<break time="NaNms"/>বাংলা',
            '<break time="Infms"/>বাংলা',
            '<break time="-Infs"/>বাংলা',
            '<break time="Infinityms"/>বাংলা',
            '<break time="1e308s"/>বাংলা',
            '<break time=""/>বাংলা',
            '<break time="ms"/>বাংলা',
            '<break time="s"/>বাংলা',
        ]
        for bad_ssml in rejected_vectors:
            with self.assertRaises(ValueError, msg=f"Python parse_ssml failed to reject {bad_ssml!r}"):
                parse_ssml(bad_ssml)

        js = f"""
import {{ parseSSML }} from './web/src/ssml.js';
const pyClamped = {json.dumps(py_clamped, ensure_ascii=False)};
for (const [src, exp] of Object.entries(pyClamped)) {{
  const got = parseSSML(src);
  if (JSON.stringify(got) !== JSON.stringify(exp)) {{
    console.error('SSML CLAMP MISMATCH:', src, 'EXP:', exp, 'GOT:', got);
    process.exit(1);
  }}
}}
const rejected = {json.dumps(rejected_vectors, ensure_ascii=False)};
for (const bad of rejected) {{
  let threw = false;
  try {{
    parseSSML(bad);
  }} catch (err) {{
    threw = err instanceof Error;
  }}
  if (!threw) {{
    console.error('JS parseSSML DID NOT REJECT:', bad);
    process.exit(2);
  }}
}}
console.log('SSML_HARDENING_PARITY_OK:' + Object.keys(pyClamped).length + ':' + rejected.length);
"""
        proc = subprocess.run(["node", "--input-type=module", "-e", js], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"JS SSML hardening parity failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("SSML_HARDENING_PARITY_OK:", proc.stdout)

    def test_provenance_category10_lean_v1_container_and_tamper_fail_closed(self) -> None:
        models_src = REPO_ROOT / "web" / "models"
        required_v1_files = (
            *SHIPPED_V1_ONNX_SHARDS,
            "shobdo-voice-v2-lite-int8.json",
            "shobdo-voice-v2-pro-int8.json",
            "shobdo-sense-tokenizer.json",
            "shobdo-sense-meta.json",
            "shobdo-ear-meta.json",
            "shobdo-read-meta.json",
        )
        legacy_v01_files = (
            "shobdo-voice-v0.1.onnx",
            "shobdo-voice-v0.1.json",
            "shobdo-voice-lite-v0.1.onnx",
            "shobdo-voice-lite-v0.1.json",
        )

        # Case A: Lean v1.0.0 container (7 ONNX + 6 metadata JSONs + manifest, NO v0.1 archive files)
        with tempfile.TemporaryDirectory() as tmp:
            lean_dir = Path(tmp) / "lean_models"
            lean_dir.mkdir()
            os.symlink((models_src / "manifest.v2.json").resolve(), lean_dir / "manifest.v2.json")
            for fn in required_v1_files:
                os.symlink((models_src / fn).resolve(), lean_dir / fn)

            cat_lean = audit_provenance_and_manifest_integrity(REPO_ROOT, models_dir=lean_dir)
            self.assertTrue(cat_lean["passed"], f"Lean v1.0.0 provenance failed: {cat_lean['cases']}")
            self.assertEqual(cat_lean["failed_cases"], 0)
            by_id = {c["id"]: c for c in cat_lean["cases"]}
            for lfn in legacy_v01_files:
                cid = f"file_{lfn}"
                self.assertIn(cid, by_id)
                self.assertTrue(by_id[cid]["passed"])
                self.assertEqual(by_id[cid]["observed"], "optional_legacy_absent")
            self.assertEqual(cat_lean["metrics"]["required_v1_files_verified"], 13)
            self.assertEqual(sorted(cat_lean["metrics"]["optional_legacy_absent"]), sorted(legacy_v01_files))
            self.assertEqual(cat_lean["metrics"]["optional_legacy_present"], [])

            # Case B: Missing required v1.0.0 ONNX shard must fail closed
            (lean_dir / "shobdo-read-det-int8.onnx").unlink()
            cat_miss_onnx = audit_provenance_and_manifest_integrity(REPO_ROOT, models_dir=lean_dir)
            self.assertFalse(cat_miss_onnx["passed"])
            self.assertGreaterEqual(cat_miss_onnx["failed_cases"], 1)
            os.symlink((models_src / "shobdo-read-det-int8.onnx").resolve(), lean_dir / "shobdo-read-det-int8.onnx")

            # Case C: Missing required v1.0.0 metadata JSON must fail closed
            (lean_dir / "shobdo-read-meta.json").unlink()
            cat_miss_meta = audit_provenance_and_manifest_integrity(REPO_ROOT, models_dir=lean_dir)
            self.assertFalse(cat_miss_meta["passed"])
            self.assertGreaterEqual(cat_miss_meta["failed_cases"], 1)
            os.symlink((models_src / "shobdo-read-meta.json").resolve(), lean_dir / "shobdo-read-meta.json")

            # Case D: Present legacy v0.1 file with tampered content must still fail SHA-256 closed
            tampered_legacy = lean_dir / "shobdo-voice-v0.1.json"
            shutil.copy2(models_src / "shobdo-voice-v0.1.json", tampered_legacy)
            raw = bytearray(tampered_legacy.read_bytes())
            raw[-1] ^= 0x01
            tampered_legacy.write_bytes(bytes(raw))
            cat_tamper_legacy = audit_provenance_and_manifest_integrity(REPO_ROOT, models_dir=lean_dir)
            self.assertFalse(cat_tamper_legacy["passed"])
            self.assertGreaterEqual(cat_tamper_legacy["failed_cases"], 1)

    def test_onnx_protobuf_inspector_detects_disallowed_ops_and_matches_shipped_counts(self) -> None:
        bad_proto = _build_synthetic_onnx([
            ("conv_0", "ConvInteger"),
            ("qmm_1", "MatMulNBits"),
            ("sgm_head_proj", "MatMul"),
        ])
        info = inspect_onnx_bytes(bad_proto)
        self.assertTrue(info["graph_found"])
        self.assertEqual(info["op_count"], 3)
        self.assertEqual(info["conv_integer_count"], 1)
        self.assertEqual(info["matmul_nbits_count"], 1)
        self.assertEqual(info["sgm_node_count"], 1)

        det_info = inspect_onnx_file(REPO_ROOT / "web" / "models" / "shobdo-read-det-int8.onnx")
        rec_info = inspect_onnx_file(REPO_ROOT / "web" / "models" / "shobdo-read-rec-int8.onnx")
        self.assertEqual(det_info["op_count"], 105)
        self.assertEqual(rec_info["op_count"], 341)
        self.assertEqual(det_info["conv_integer_count"], 0)
        self.assertEqual(rec_info["conv_integer_count"], 0)
        self.assertEqual(rec_info["sgm_node_count"], 0)

    def test_repair_guard_adversarial_and_reduplication_preservation(self) -> None:
        guard = CalibratedRepairGuard.for_asr()
        self.assertEqual(
            guard.evaluate_rewrite("আমি বাড়ি যাচ্ছি", "আমি আমি আমি বাড়ি যাচ্ছি", confidence=0.5).reason,
            "degenerate_repetition",
        )
        self.assertEqual(
            guard.evaluate_rewrite("বাংলা ভাষা সুন্দর", "বাংলা language সুন্দর", confidence=0.5).reason,
            "spurious_script_switch",
        )
        self.assertEqual(
            guard.evaluate_rewrite("বাংলা ভাষা", "<fix> বাংলা ভাষা", confidence=0.5).reason,
            "spurious_script_switch",
        )
        self.assertEqual(
            guard.evaluate_rewrite("বাংলা ভাষা", "[Barishal] বাংলা ভাষা", confidence=0.5).reason,
            "spurious_script_switch",
        )
        ok_dhire = guard.evaluate_rewrite("ধিরে ধিরে চলো", "ধীরে ধীরে চলো", confidence=0.5)
        ok_boro = guard.evaluate_rewrite("বড়ো বড়ো গাছ", "বড় বড় গাছ", confidence=0.5)
        self.assertTrue(ok_dhire.accepted)
        self.assertEqual(ok_dhire.text, "ধীরে ধীরে চলো")
        self.assertTrue(ok_boro.accepted)
        self.assertEqual(ok_boro.text, "বড় বড় গাছ")

    def test_live_showcase_dry_run_generates_valid_xml_and_finite_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "colab_generate_live_showcase_and_redteam.py"),
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"--dry-run failed:\n{proc.stdout}\n{proc.stderr}")

            showcase_json = out_dir / "live_showcase_v1.json"
            redteam_json = out_dir / "redteam_audit_v1.json"
            voice_svg_p = out_dir / "docs" / "charts" / "v2_live_voice_spectrogram.svg"
            ocr_svg_p = out_dir / "docs" / "charts" / "v2_live_ocr_gallery.svg"
            bundle_p = out_dir / "live_showcase_bundle.tar.gz"

            for p in (showcase_json, redteam_json, voice_svg_p, ocr_svg_p, bundle_p):
                self.assertTrue(p.is_file(), f"Missing output artifact: {p}")

            # Validate strict finite JSON & zero em-dashes
            s_raw = showcase_json.read_text(encoding="utf-8")
            r_raw = redteam_json.read_text(encoding="utf-8")
            self.assertNotIn(_EM_DASH, s_raw)
            self.assertNotIn(_EM_DASH, r_raw)
            s_data = _strict_json_loads(s_raw)
            r_data = _strict_json_loads(r_raw)
            self.assertTrue(s_data["dry_run"])
            self.assertTrue(r_data["all_passed"])
            self.assertEqual(len(s_data["sense"]["modes_covered"]), 10)
            self.assertEqual(len(s_data["sense"]["regions_covered"]), 5)
            self.assertEqual(len(s_data["voice"]["samples"]), 4)
            self.assertEqual(len(s_data["read"]["samples"]), 4)

            # Validate strict SVG XML, zero em-dashes, zero NaN/Infinity, and embedded PNG strips
            for svg_path in (voice_svg_p, ocr_svg_p):
                raw_svg = svg_path.read_text(encoding="utf-8")
                self.assertNotIn(_EM_DASH, raw_svg, f"Em-dash found in {svg_path.name}")
                root = ET.fromstring(raw_svg)
                self.assertTrue(root.tag.endswith("svg"))
                self.assertTrue(root.attrib.get("viewBox"))
                for elem in root.iter():
                    for txt in (elem.text, elem.tail):
                        if txt:
                            self.assertIsNone(_BAD_NUMERIC_RE.search(txt), f"Bad token in {svg_path.name}: {txt!r}")
                    for ak, av in elem.attrib.items():
                        self.assertIsNone(_BAD_NUMERIC_RE.search(av), f"Bad token in {svg_path.name} {ak}={av!r}")

            ocr_root = ET.fromstring(ocr_svg_p.read_text(encoding="utf-8"))
            img_elems = [e for e in ocr_root.iter() if e.tag.endswith("image")]
            self.assertEqual(len(img_elems), 4)
            for ie in img_elems:
                href = ie.attrib.get("href", "")
                self.assertTrue(href.startswith("data:image/png;base64,"))
                decoded = base64.b64decode(href.split(",", 1)[1])
                self.assertTrue(decoded.startswith(b"\x89PNG\r\n\x1a\n"))

            # Verify tar.gz bundle includes expected artifacts
            with tarfile.open(bundle_p, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertIn("live_showcase_v1.json", names)
            self.assertIn("redteam_audit_v1.json", names)
            self.assertIn("docs/charts/v2_live_voice_spectrogram.svg", names)
            self.assertIn("docs/charts/v2_live_ocr_gallery.svg", names)

    def test_ear_lm_rescore_dry_run_and_fast_nbest_grid(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "colab_exp_ear_lm_rescore.py"), "--dry-run"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"ear_lm_rescore --dry-run failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertNotIn(_EM_DASH, proc.stdout)
        payload = _strict_json_loads(proc.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["nbest_grid_cells"], 15)
        self.assertEqual(payload["shallow_fusion_top2_count"], 2)
        self.assertLess(payload["lm_bytes"], 300_000)

        # Direct test where N-best LM rescoring & top-2 shallow fusion beat acoustic Beam-8
        pieces = ["<blk>", "\u2581বাংলা", "\u2581ভাষা", "\u2581সুন্দর", "\u2581কাজ"]
        lm = CompactBigramLM.from_texts(["বাংলা ভাষা সুন্দর"] * 25 + ["বাংলা কাজ"], max_json_bytes=280_000)
        # Acoustic favors "বাংলা ভাষা কাজ" (-0.10 vs -0.22 on last frame), while LM strongly favors "বাংলা ভাষা সুন্দর"
        lp_ambig = [
            [-5.0, -0.05, -4.0, -4.0, -4.0],
            [-0.05, -5.0, -5.0, -5.0, -5.0],
            [-5.0, -4.0, -0.05, -4.0, -4.0],
            [-5.0, -4.0, -4.0, -0.22, -0.10],
        ]
        sweep = _run_nbest_grid_and_top2_shallow_fusion([lp_ambig], ["বাংলা ভাষা সুন্দর"], pieces, lm, beam_size=4)
        self.assertEqual(len(sweep["grid"]), 15)
        self.assertEqual(len(sweep["shallow_fusion_top2"]), 2)
        for sf_row in sweep["shallow_fusion_top2"]:
            self.assertGreater(sf_row["lm_weight"], 0.0)
            self.assertEqual(sf_row["method"], "step_shallow_fusion")
        self.assertEqual(sweep["beam_hyps"][0], "বাংলা ভাষা কাজ")
        self.assertEqual(sweep["best_hyps"][0], "বাংলা ভাষা সুন্দর")
        self.assertLess(sweep["best_cell"]["cer_pct"], sweep["beam_res"]["cer_pct"])

    def test_py_compile_and_zero_em_dashes_across_owned_files(self) -> None:
        for path in OWNED_FILES:
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            py_compile.compile(str(path), doraise=True)
            content = path.read_text(encoding="utf-8")
            self.assertNotIn(_EM_DASH, content, f"Literal em-dash found in {path}")


if __name__ == "__main__":
    unittest.main()
