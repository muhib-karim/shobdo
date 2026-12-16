"""Fail-closed unit tests for scripts/export_hf_release_pack.py and docs/HF_MODEL_HUB_CARD.md."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import export_hf_release_pack as hf_pack  # noqa: E402
from tests._helpers import EM_DASH, MODELS_DIR, build_onnx_model, read_strict_json, sha256_file  # noqa: E402

SCRIPT_PATH = REPO_ROOT / "scripts" / "export_hf_release_pack.py"
CARD_PATH = REPO_ROOT / "docs" / "HF_MODEL_HUB_CARD.md"
TELEMETRY_DIR = REPO_ROOT / "results" / "telemetry"
PROVENANCE_PATH = REPO_ROOT / "data" / "provenance_registry.json"
_REQUIRED_TAGS = ("bangla", "bengali", "onnx", "int8", "edge-ai", "wasm", "tts", "asr", "ocr", "clean-room")


def _parse_frontmatter(fm_text: str) -> dict:
    try:
        import yaml  # type: ignore
        parsed = yaml.safe_load(fm_text)
        if not isinstance(parsed, dict):
            raise AssertionError("YAML frontmatter did not parse to a mapping")
        return parsed
    except ModuleNotFoundError:
        top: dict[str, object] = {}
        lines, i = fm_text.splitlines(), 0
        while i < len(lines):
            ln = lines[i]
            if not ln.strip() or ln.startswith(" ") or ":" not in ln:
                i += 1
                continue
            key, rest = (x.strip() for x in ln.split(":", 1))
            if rest:
                top[key] = rest.strip('"')
                i += 1
            else:
                block: list[str] = []
                i += 1
                while i < len(lines) and (lines[i].startswith("  ") or not lines[i].strip()):
                    block.append(lines[i])
                    i += 1
                top[key] = [b.strip()[2:].strip().strip('"') for b in block if b.strip().startswith("- ")] if key in ("language", "tags", "base_model", "datasets", "metrics") else "\n".join(block)
        return top


class TestHFReleasePack(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ear_tel = read_strict_json(TELEMETRY_DIR / "ear_v1.json")
        cls.read_tel = read_strict_json(TELEMETRY_DIR / "read_v1.json")
        cls.voice_tel = read_strict_json(TELEMETRY_DIR / "voice_v2.json")
        cls.voice_reeval_tel = read_strict_json(TELEMETRY_DIR / "voice_v2_reeval.json")
        cls.sense_tel = read_strict_json(TELEMETRY_DIR / "sense_v2.json")
        cls.stat_tel = read_strict_json(TELEMETRY_DIR / "statistical_audit_v1.json")
        cls.redteam_tel = read_strict_json(TELEMETRY_DIR / "redteam_audit_v1.json")
        cls.provenance = read_strict_json(PROVENANCE_PATH)

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(SCRIPT_PATH), *args], cwd=str(REPO_ROOT), text=True, capture_output=True, check=False)

    def test_pure_stdlib_zero_third_party_imports(self) -> None:
        tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        self.assertEqual(roots & {"onnx", "huggingface_hub", "yaml", "numpy", "torch", "onnxruntime"}, set())
        self.assertEqual(roots - set(sys.stdlib_module_names), set())

    def test_pure_python_onnx_protobuf_inspector(self) -> None:
        clean = hf_pack.inspect_onnx_bytes(build_onnx_model(
            [(f"node_{i}", op) for i, op in enumerate(["DynamicQuantizeLinear", "MatMulInteger", "Add"])], graph_name="", opset=17, ir_version=8))
        self.assertEqual((clean["graph_found"], clean["ir_version"], clean["opsets"].get(""),
                          clean["op_count"], clean["conv_integer_count"], clean["zero_conv_integer"]), (True, 8, 17, 3, 0, True))
        bad = hf_pack.inspect_onnx_bytes(build_onnx_model(
            [("n0", "ConvInteger"), ("sgm_decoder_head", "MatMulNBits")], graph_name="", opset=17, ir_version=8))
        self.assertEqual((bad["conv_integer_count"], bad["matmul_nbits_count"], bad["sgm_node_count"], bad["zero_conv_integer"]), (1, 1, 1, False))

    def test_cli_dry_run(self) -> None:
        proc = self._run_cli("--dry-run")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        p = json.loads(proc.stdout)
        art = p["artifacts_summary"]
        self.assertEqual((p["ok"], p["dry_run"], p["package_version"], p["release_tag"], p["license"],
                          art["onnx_shards_count"], art["required_sidecars_count"], art["optional_ear_lm_present"],
                          art["all_under_30mb"], art["total_conv_integer"], art["total_matmul_nbits"],
                          art["total_sgm_nodes"], art["zero_conv_integer"]),
                         (True, True, "2.0.0", "v2.0.0", "Apache-2.0", 7, 6, True, True, 0, 0, 0, True))
        self.assertLess(art["max_shard_bytes"], 30_000_000)

    def test_cli_check_passes_and_detects_drift(self) -> None:
        self.assertTrue(CARD_PATH.is_file())
        proc = self._run_cli("--check")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        p = json.loads(proc.stdout)
        self.assertTrue(p["ok"] and p["card_check_passed"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_card = Path(tmp) / "HF_MODEL_HUB_CARD.md"
            self.assertEqual(self._run_cli("--write-card", "--card-path", str(tmp_card)).returncode, 0)
            self.assertEqual(tmp_card.read_bytes(), CARD_PATH.read_bytes())
            self.assertEqual(self._run_cli("--check", "--card-path", str(tmp_card)).returncode, 0)
            tmp_card.write_text(tmp_card.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            self.assertNotEqual(self._run_cli("--check", "--card-path", str(tmp_card)).returncode, 0)

    def test_fail_closed_on_tampered_onnx_or_conv_integer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_models = Path(tmp) / "models"
            tmp_models.mkdir()
            for src in MODELS_DIR.iterdir():
                if src.is_file():
                    if src.name == "shobdo-read-det-int8.onnx":
                        (tmp_models / src.name).write_bytes(build_onnx_model([("node_0", "ConvInteger")], graph_name="", opset=17, ir_version=8))
                    else:
                        shutil.copy2(src, tmp_models / src.name)
            proc = self._run_cli("--dry-run", "--models-dir", str(tmp_models))
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("ConvInteger", proc.stderr)
            self.assertIn("SHA-256 mismatch", proc.stderr)

    def test_full_out_dir_export_frontmatter_config_and_checksums(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "hf-shobdo-v1"
            proc = self._run_cli("--out-dir", str(out_dir))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["export"]["out_dir"], str(out_dir.resolve()))

            expected_all = {*hf_pack.CANONICAL_V1_ONNX_ORDER, *hf_pack.CANONICAL_V1_SIDECAR_ORDER,
                            hf_pack.OPTIONAL_EAR_LM_FILE, "README.md", "config.json", "manifest.v2.json", "SHA256SUMS.txt"}
            self.assertEqual({p.name for p in out_dir.iterdir() if p.is_file()}, expected_all)

            readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertEqual(readme_text, CARD_PATH.read_text(encoding="utf-8"))
            for bad in (EM_DASH, "/home/", "/Users/"):
                self.assertNotIn(bad, readme_text)

            assert readme_text.startswith("---\n")
            end_idx = readme_text.find("\n---\n", 4)
            assert end_idx >= 0
            fm_raw = readme_text[4:end_idx]
            fm = _parse_frontmatter(fm_raw)
            self.assertEqual((fm["license"], fm["language"], fm["library_name"], fm["pipeline_tag"]),
                             ("apache-2.0", ["bn", "en"], "onnx", "audio-to-audio"))
            for tag in _REQUIRED_TAGS:
                self.assertIn(tag, fm["tags"])

            allowed_spdx = set(self.provenance["allowed_spdx"])
            valid_ds = {e["id"] for e in self.provenance["entries"] if e.get("kind") == "dataset" and e.get("spdx") in allowed_spdx}
            blocked_ds = set(self.provenance["blocked_sources"])
            self.assertGreaterEqual(len(fm["datasets"]), 10)
            for ds in fm["datasets"]:
                self.assertIn(ds, valid_ds)
                self.assertNotIn(ds, blocked_ds)

            self.assertIn("model-index", fm)
            if isinstance(fm["model-index"], list):
                me = fm["model-index"][0]
                self.assertEqual(me["name"], "Shobdo v2.0.0")
                vals = {m["name"]: m["value"] for r in me["results"] for m in r["metrics"]}
                for mname, exp in (
                    ("SUBAK.KO (bn-BD) Streaming Beam-8 CER (%)", self.ear_tel["benchmarks_streaming_int8"]["subakko_bd_test"]["beam8_cer_pct"]),
                    ("IndicTTS (bn-IN) Streaming Beam-8 CER (%)", self.ear_tel["benchmarks_streaming_int8"]["indictts_in_test"]["beam8_cer_pct"]),
                    ("FLEURS-bn Zero-Shot Streaming Beam-8 CER (%)", self.ear_tel["benchmarks_streaming_int8"]["fleurs_bn_test"]["beam8_cer_pct"]),
                    ("CPU 1T 320ms Chunk Latency (ms)", self.ear_tel["cpu_1t_chunk_320ms_latency_ms"]),
                    ("UI Screenshots INT8 CER (%)", self.read_tel["benchmarks_int8"]["ui_screenshots"]["cer_pct"]),
                    ("Printed Multi-Font INT8 CER (%)", self.read_tel["benchmarks_int8"]["printed_multifont"]["cer_pct"]),
                    ("Wild Camera Printed INT8 CER (%)", self.read_tel["benchmarks_int8"]["wild_camera_printed"]["cer_pct"]),
                    ("BN-HTRd Real Handwritten INT8 CER (%)", self.read_tel["benchmarks_int8"]["bn_htrd_handwritten"]["cer_pct"]),
                    ("CPU 1T 10-Line Page Latency (ms)", self.read_tel["cpu_1t_page_10lines_total_ms"]),
                    ("Voice v2.0 Pro-A Safe-INT8 BanglaASR PER (%)", self.voice_reeval_tel["bangla_asr_untruncated"]["pro_a_safe_int8"]["overall"]["per_pct"]),
                    ("Voice v2.0 Lite Safe-INT8 BanglaASR PER (%)", self.voice_reeval_tel["bangla_asr_untruncated"]["lite_v2_safe_int8"]["overall"]["per_pct"]),
                    ("Voice v2.0 Lite CPU 1T Real-Time Factor", self.voice_tel["lite_v2"]["eval"]["cpu_1t_rtf"]),
                    ("Voice v2.0 Pro-A CPU 1T Real-Time Factor", self.voice_tel["pro_a_sf_plus"]["eval"]["cpu_1t_rtf"]),
                    ("Vashantor 5-Region ID Accuracy (%)", self.sense_tel["benchmarks"]["vashantor_dialect_bn"]["region_acc_pct"]),
                    ("Vashantor Dialect Normalization CER (%)", self.sense_tel["benchmarks"]["vashantor_dialect_bn"]["cer_pct"]),
                    ("BanglaTLit Transliteration CER (%)", self.sense_tel["benchmarks"]["banglatlit_bn"]["cer_pct"]),
                    ("ASR Error Repair (<fix>) CER (%)", self.sense_tel["benchmarks"]["asr_fix"]["cer_pct"]),
                    ("Punctuation Restoration (<punct>) CER (%)", self.sense_tel["new_modes_v2_benchmarks"]["<punct>"]["cer_pct"]),
                    ("CPU 1T Decode Throughput (tok/s)", self.sense_tel["onnx_export"]["cpu_1t_tokens_per_sec"]),
                    ("Matched 10-Task INT8 vs FP32 Permutation p-value", self.stat_tel["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]["p_value"]),
                    ("Live ONNX Red-Team Pass Rate (%)", self.redteam_tel["pass_rate_pct"]),
                ):
                    self.assertEqual(vals[mname], exp, mname)
            else:
                for needle in (
                    str(self.ear_tel["benchmarks_streaming_int8"]["subakko_bd_test"]["beam8_cer_pct"]),
                    str(self.read_tel["benchmarks_int8"]["printed_multifont"]["cer_pct"]),
                    str(self.voice_tel["lite_v2"]["eval"]["cpu_1t_rtf"]),
                    str(self.sense_tel["benchmarks"]["vashantor_dialect_bn"]["region_acc_pct"]),
                ):
                    self.assertIn(needle, fm_raw)

            cfg = read_strict_json(out_dir / "config.json")
            self.assertEqual((cfg["package_version"], cfg["release_tag"], cfg["schema_version"], cfg["license"],
                              cfg["runtime"]["max_file_bytes"], cfg["runtime"]["all_under_30mb"],
                              cfg["runtime"]["zero_conv_integer"], cfg["runtime"]["zero_matmul_nbits"],
                              cfg["runtime"]["zero_sgm_nodes"], cfg["artifacts"]["onnx_shards_count"],
                              cfg["artifacts"]["required_sidecars_count"], cfg["artifacts"]["optional_ear_lm_present"]),
                             ("2.0.0", "v2.0.0", 2, "Apache-2.0", 30_000_000, True, True, True, True, 7, 6, True))

            csum_txt = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
            pairs = re.findall(r"^([0-9a-f]{64})  (\S+)$", csum_txt, flags=re.MULTILINE)
            self.assertEqual((len(pairs), {fn for _, fn in pairs}), (len(csum_txt.strip().splitlines()), expected_all - {"SHA256SUMS.txt"}))
            onnx_n = 0
            for exp_sha, fname in pairs:
                fp = out_dir / fname
                self.assertEqual(sha256_file(fp), exp_sha)
                if fname.endswith(".onnx"):
                    onnx_n += 1
                    self.assertLess(fp.stat().st_size, 30_000_000)
                    info = hf_pack.inspect_onnx_file(fp)
                    self.assertEqual((info["conv_integer_count"], info["matmul_nbits_count"], info["sgm_node_count"]), (0, 0, 0))
            self.assertEqual(onnx_n, 7)


if __name__ == "__main__":
    unittest.main()
