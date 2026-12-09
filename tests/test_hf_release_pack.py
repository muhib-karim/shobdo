"""Fail-closed unit tests for scripts/export_hf_release_pack.py and docs/HF_MODEL_HUB_CARD.md."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "export_hf_release_pack.py"
CARD_PATH = REPO_ROOT / "docs" / "HF_MODEL_HUB_CARD.md"
MODELS_DIR = REPO_ROOT / "web" / "models"
TELEMETRY_DIR = REPO_ROOT / "results" / "telemetry"
PROVENANCE_PATH = REPO_ROOT / "data" / "provenance_registry.json"

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import export_hf_release_pack as hf_pack  # noqa: E402

_EM_DASH = "\u2014"
_REQUIRED_TAGS = (
    "bangla",
    "bengali",
    "onnx",
    "int8",
    "edge-ai",
    "wasm",
    "tts",
    "asr",
    "ocr",
    "clean-room",
)


def _strict_json_load(path: Path):
    def _reject(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant in {path}: {tok!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_bytes_field(field_no: int, payload: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(payload)) + payload


def _pb_varint_field(field_no: int, val: int) -> bytes:
    return _encode_varint((field_no << 3) | 0) + _encode_varint(val)


def _build_synthetic_onnx(op_types: list[str], node_names: list[str] | None = None) -> bytes:
    """Build a minimal valid ONNX ModelProto wire payload for protobuf parser tests."""
    names = node_names if node_names is not None else [f"node_{i}" for i in range(len(op_types))]
    graph_parts: list[bytes] = []
    for name, op_type in zip(names, op_types):
        node = _pb_bytes_field(3, name.encode("utf-8")) + _pb_bytes_field(4, op_type.encode("utf-8"))
        graph_parts.append(_pb_bytes_field(1, node))
    graph = b"".join(graph_parts)
    opset = _pb_bytes_field(1, b"") + _pb_varint_field(2, 17)
    return _pb_varint_field(1, 8) + _pb_bytes_field(7, graph) + _pb_bytes_field(8, opset)


def _extract_frontmatter_raw(markdown: str) -> str:
    if not markdown.startswith("---\n"):
        raise AssertionError("Markdown does not start with YAML frontmatter delimiter '---'")
    end_idx = markdown.find("\n---\n", 4)
    if end_idx < 0:
        raise AssertionError("YAML frontmatter closing delimiter '---' not found")
    return markdown[4:end_idx]


def _parse_frontmatter_values(fm_text: str) -> dict:
    """Parse YAML frontmatter using PyYAML when installed, else a strict stdlib fallback."""
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(fm_text)
        if not isinstance(parsed, dict):
            raise AssertionError("YAML frontmatter did not parse to a mapping")
        return parsed
    except ModuleNotFoundError:
        pass

    # Pure-stdlib verification parser for our deterministic YAML emitter
    top: dict[str, object] = {}
    lines = fm_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if not line.startswith(" ") and ":" in line:
            key, rest = line.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            if rest:
                top[key] = rest.strip('"')
                i += 1
            else:
                block: list[str] = []
                i += 1
                while i < len(lines) and (lines[i].startswith("  ") or not lines[i].strip()):
                    block.append(lines[i])
                    i += 1
                if key in ("language", "tags", "base_model", "datasets", "metrics"):
                    top[key] = [ln.strip()[2:].strip().strip('"') for ln in block if ln.strip().startswith("- ")]
                else:
                    top[key] = "\n".join(block)
        else:
            i += 1
    return top


class TestHFReleasePack(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ear_tel = _strict_json_load(TELEMETRY_DIR / "ear_v1.json")
        cls.read_tel = _strict_json_load(TELEMETRY_DIR / "read_v1.json")
        cls.voice_tel = _strict_json_load(TELEMETRY_DIR / "voice_v2.json")
        cls.voice_reeval_tel = _strict_json_load(TELEMETRY_DIR / "voice_v2_reeval.json")
        cls.sense_tel = _strict_json_load(TELEMETRY_DIR / "sense_v2.json")
        cls.stat_tel = _strict_json_load(TELEMETRY_DIR / "statistical_audit_v1.json")
        cls.redteam_tel = _strict_json_load(TELEMETRY_DIR / "redteam_audit_v1.json")
        cls.provenance = _strict_json_load(PROVENANCE_PATH)

    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
        )

    def test_pure_stdlib_zero_third_party_imports(self) -> None:
        src = SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(SCRIPT_PATH))
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])

        forbidden = {"onnx", "huggingface_hub", "yaml", "numpy", "torch", "onnxruntime"}
        self.assertEqual(imported_roots & forbidden, set(), f"Forbidden third-party imports: {imported_roots & forbidden}")
        non_stdlib = imported_roots - set(sys.stdlib_module_names)
        self.assertEqual(non_stdlib, set(), f"Non-stdlib imports detected in {SCRIPT_PATH.name}: {non_stdlib}")

    def test_pure_python_onnx_protobuf_inspector(self) -> None:
        clean_bytes = _build_synthetic_onnx(["DynamicQuantizeLinear", "MatMulInteger", "Add"])
        clean_info = hf_pack.inspect_onnx_bytes(clean_bytes)
        self.assertTrue(clean_info["graph_found"])
        self.assertEqual(clean_info["ir_version"], 8)
        self.assertEqual(clean_info["opsets"].get(""), 17)
        self.assertEqual(clean_info["op_count"], 3)
        self.assertEqual(clean_info["conv_integer_count"], 0)
        self.assertTrue(clean_info["zero_conv_integer"])

        bad_bytes = _build_synthetic_onnx(["ConvInteger", "MatMulNBits"], ["n0", "sgm_decoder_head"])
        bad_info = hf_pack.inspect_onnx_bytes(bad_bytes)
        self.assertEqual(bad_info["conv_integer_count"], 1)
        self.assertEqual(bad_info["matmul_nbits_count"], 1)
        self.assertEqual(bad_info["sgm_node_count"], 1)
        self.assertFalse(bad_info["zero_conv_integer"])

    def test_cli_dry_run(self) -> None:
        proc = self._run_cli("--dry-run")
        self.assertEqual(proc.returncode, 0, f"--dry-run failed: {proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["package_version"], "1.0.0")
        self.assertEqual(payload["release_tag"], "v1.0.0")
        self.assertEqual(payload["license"], "Apache-2.0")

        art = payload["artifacts_summary"]
        self.assertEqual(art["onnx_shards_count"], 7)
        self.assertEqual(art["required_sidecars_count"], 6)
        self.assertTrue(art["optional_ear_lm_present"])
        self.assertLess(art["max_shard_bytes"], 30_000_000)
        self.assertTrue(art["all_under_30mb"])
        self.assertEqual(art["total_conv_integer"], 0)
        self.assertEqual(art["total_matmul_nbits"], 0)
        self.assertEqual(art["total_sgm_nodes"], 0)
        self.assertTrue(art["zero_conv_integer"])

    def test_cli_check_passes_and_detects_drift(self) -> None:
        self.assertTrue(CARD_PATH.is_file(), "Missing docs/HF_MODEL_HUB_CARD.md")
        proc = self._run_cli("--check")
        self.assertEqual(proc.returncode, 0, f"--check failed: {proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["card_check_passed"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_card = Path(tmp) / "HF_MODEL_HUB_CARD.md"
            write_proc = self._run_cli("--write-card", "--card-path", str(tmp_card))
            self.assertEqual(write_proc.returncode, 0, write_proc.stderr)
            self.assertEqual(tmp_card.read_bytes(), CARD_PATH.read_bytes())

            ok_check = self._run_cli("--check", "--card-path", str(tmp_card))
            self.assertEqual(ok_check.returncode, 0, ok_check.stderr)

            # Mutate 1 byte -> --check must fail closed
            tmp_card.write_text(tmp_card.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            bad_check = self._run_cli("--check", "--card-path", str(tmp_card))
            self.assertNotEqual(bad_check.returncode, 0, "Expected --check to fail on card drift")

    def test_fail_closed_on_tampered_onnx_or_conv_integer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_models = Path(tmp) / "models"
            tmp_models.mkdir()
            for src in MODELS_DIR.iterdir():
                if src.is_file():
                    if src.name == "shobdo-read-det-int8.onnx":
                        # Write a synthetic ONNX containing ConvInteger (also mismatches SHA-256)
                        (tmp_models / src.name).write_bytes(_build_synthetic_onnx(["ConvInteger"]))
                    else:
                        shutil.copy2(src, tmp_models / src.name)

            proc = self._run_cli("--dry-run", "--models-dir", str(tmp_models))
            self.assertNotEqual(proc.returncode, 0, "Expected verification failure on tampered/ConvInteger ONNX")
            self.assertIn("ConvInteger", proc.stderr)
            self.assertIn("SHA-256 mismatch", proc.stderr)

    def test_full_out_dir_export_frontmatter_config_and_checksums(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "hf-shobdo-v1"
            proc = self._run_cli("--out-dir", str(out_dir))
            self.assertEqual(proc.returncode, 0, f"--out-dir failed: {proc.stderr}")
            summary = json.loads(proc.stdout)
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["export"]["out_dir"], str(out_dir.resolve()))

            # 1. Verify expected files exist
            expected_model_files = {
                *hf_pack.CANONICAL_V1_ONNX_ORDER,
                *hf_pack.CANONICAL_V1_SIDECAR_ORDER,
                hf_pack.OPTIONAL_EAR_LM_FILE,
            }
            expected_all_files = expected_model_files | {
                "README.md",
                "config.json",
                "manifest.v2.json",
                "SHA256SUMS.txt",
            }
            actual_files = {p.name for p in out_dir.iterdir() if p.is_file()}
            self.assertEqual(actual_files, expected_all_files)

            # 2. Verify README.md matches docs/HF_MODEL_HUB_CARD.md and hygiene rules
            readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertEqual(readme_text, CARD_PATH.read_text(encoding="utf-8"))
            self.assertNotIn(_EM_DASH, readme_text, "Em-dash forbidden in README.md")
            self.assertNotIn("/home/", readme_text, "Absolute /home/ path forbidden in README.md")
            self.assertNotIn("/Users/", readme_text, "Absolute /Users/ path forbidden in README.md")

            # 3. Verify YAML frontmatter structure & live telemetry values
            fm_raw = _extract_frontmatter_raw(readme_text)
            fm = _parse_frontmatter_values(fm_raw)
            self.assertEqual(fm["license"], "apache-2.0")
            self.assertEqual(fm["language"], ["bn", "en"])
            self.assertEqual(fm["library_name"], "onnx")
            self.assertEqual(fm["pipeline_tag"], "audio-to-audio")
            for tag in _REQUIRED_TAGS:
                self.assertIn(tag, fm["tags"], f"Missing required HF tag: {tag}")

            # Verify datasets come strictly from clean-room provenance registry
            allowed_spdx = set(self.provenance["allowed_spdx"])
            valid_dataset_ids = {
                e["id"]
                for e in self.provenance["entries"]
                if e.get("kind") == "dataset" and e.get("spdx") in allowed_spdx
            }
            blocked_sources = set(self.provenance["blocked_sources"])
            self.assertGreaterEqual(len(fm["datasets"]), 10)
            for ds in fm["datasets"]:
                self.assertIn(ds, valid_dataset_ids, f"Dataset {ds!r} not in verified provenance registry")
                self.assertNotIn(ds, blocked_sources, f"Blocked dataset leaked into frontmatter: {ds!r}")

            # Verify model-index structure and live telemetry parity
            self.assertIn("model-index", fm)
            if isinstance(fm["model-index"], list):
                model_entry = fm["model-index"][0]
                self.assertEqual(model_entry["name"], "Shobdo v1.0.0")
                all_metric_values = {
                    (m["name"], m["value"])
                    for res in model_entry["results"]
                    for m in res["metrics"]
                }
                values_by_name = dict(all_metric_values)
                # Ear v1.3 live metrics from results/telemetry/ear_v1.json
                self.assertEqual(
                    values_by_name["SUBAK.KO (bn-BD) Streaming Beam-8 CER (%)"],
                    self.ear_tel["benchmarks_streaming_int8"]["subakko_bd_test"]["beam8_cer_pct"],
                )
                self.assertEqual(
                    values_by_name["IndicTTS (bn-IN) Streaming Beam-8 CER (%)"],
                    self.ear_tel["benchmarks_streaming_int8"]["indictts_in_test"]["beam8_cer_pct"],
                )
                self.assertEqual(
                    values_by_name["FLEURS-bn Zero-Shot Streaming Beam-8 CER (%)"],
                    self.ear_tel["benchmarks_streaming_int8"]["fleurs_bn_test"]["beam8_cer_pct"],
                )
                self.assertEqual(
                    values_by_name["CPU 1T 320ms Chunk Latency (ms)"],
                    self.ear_tel["cpu_1t_chunk_320ms_latency_ms"],
                )
                # Read v2.1 live metrics from results/telemetry/read_v1.json
                self.assertEqual(
                    values_by_name["UI Screenshots INT8 CER (%)"],
                    self.read_tel["benchmarks_int8"]["ui_screenshots"]["cer_pct"],
                )
                self.assertEqual(
                    values_by_name["Printed Multi-Font INT8 CER (%)"],
                    self.read_tel["benchmarks_int8"]["printed_multifont"]["cer_pct"],
                )
                self.assertEqual(
                    values_by_name["Wild Camera Printed INT8 CER (%)"],
                    self.read_tel["benchmarks_int8"]["wild_camera_printed"]["cer_pct"],
                )
                self.assertEqual(
                    values_by_name["BN-HTRd Real Handwritten INT8 CER (%)"],
                    self.read_tel["benchmarks_int8"]["bn_htrd_handwritten"]["cer_pct"],
                )
                self.assertEqual(
                    values_by_name["CPU 1T 10-Line Page Latency (ms)"],
                    self.read_tel["cpu_1t_page_10lines_total_ms"],
                )
                # Voice v2.0 live metrics from results/telemetry/voice_v2.json & voice_v2_reeval.json
                self.assertEqual(
                    values_by_name["Voice v2.0 Pro-A Safe-INT8 BanglaASR PER (%)"],
                    self.voice_reeval_tel["bangla_asr_untruncated"]["pro_a_safe_int8"]["overall"]["per_pct"],
                )
                self.assertEqual(
                    values_by_name["Voice v2.0 Lite Safe-INT8 BanglaASR PER (%)"],
                    self.voice_reeval_tel["bangla_asr_untruncated"]["lite_v2_safe_int8"]["overall"]["per_pct"],
                )
                self.assertEqual(
                    values_by_name["Voice v2.0 Lite CPU 1T Real-Time Factor"],
                    self.voice_tel["lite_v2"]["eval"]["cpu_1t_rtf"],
                )
                self.assertEqual(
                    values_by_name["Voice v2.0 Pro-A CPU 1T Real-Time Factor"],
                    self.voice_tel["pro_a_sf_plus"]["eval"]["cpu_1t_rtf"],
                )
                # Sense v2.0 live metrics from results/telemetry/sense_v2.json
                self.assertEqual(
                    values_by_name["Vashantor 5-Region ID Accuracy (%)"],
                    self.sense_tel["benchmarks"]["vashantor_dialect_bn"]["region_acc_pct"],
                )
                self.assertEqual(
                    values_by_name["Vashantor Dialect Normalization CER (%)"],
                    self.sense_tel["benchmarks"]["vashantor_dialect_bn"]["cer_pct"],
                )
                self.assertEqual(
                    values_by_name["BanglaTLit Transliteration CER (%)"],
                    self.sense_tel["benchmarks"]["banglatlit_bn"]["cer_pct"],
                )
                self.assertEqual(
                    values_by_name["ASR Error Repair (<fix>) CER (%)"],
                    self.sense_tel["benchmarks"]["asr_fix"]["cer_pct"],
                )
                self.assertEqual(
                    values_by_name["Punctuation Restoration (<punct>) CER (%)"],
                    self.sense_tel["new_modes_v2_benchmarks"]["<punct>"]["cer_pct"],
                )
                self.assertEqual(
                    values_by_name["CPU 1T Decode Throughput (tok/s)"],
                    self.sense_tel["onnx_export"]["cpu_1t_tokens_per_sec"],
                )
                # Cross-modal audit metrics
                self.assertEqual(
                    values_by_name["Matched 10-Task INT8 vs FP32 Permutation p-value"],
                    self.stat_tel["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]["p_value"],
                )
                self.assertEqual(
                    values_by_name["Live ONNX Red-Team Pass Rate (%)"],
                    self.redteam_tel["pass_rate_pct"],
                )
            else:
                # Fallback check when PyYAML is not installed
                for needle in (
                    str(self.ear_tel["benchmarks_streaming_int8"]["subakko_bd_test"]["beam8_cer_pct"]),
                    str(self.read_tel["benchmarks_int8"]["printed_multifont"]["cer_pct"]),
                    str(self.voice_tel["lite_v2"]["eval"]["cpu_1t_rtf"]),
                    str(self.sense_tel["benchmarks"]["vashantor_dialect_bn"]["region_acc_pct"]),
                ):
                    self.assertIn(needle, fm_raw)

            # 4. Verify strict JSON config.json
            config_obj = _strict_json_load(out_dir / "config.json")
            self.assertEqual(config_obj["package_version"], "1.0.0")
            self.assertEqual(config_obj["release_tag"], "v1.0.0")
            self.assertEqual(config_obj["schema_version"], 2)
            self.assertEqual(config_obj["license"], "Apache-2.0")
            self.assertEqual(config_obj["runtime"]["max_file_bytes"], 30_000_000)
            self.assertTrue(config_obj["runtime"]["all_under_30mb"])
            self.assertTrue(config_obj["runtime"]["zero_conv_integer"])
            self.assertTrue(config_obj["runtime"]["zero_matmul_nbits"])
            self.assertTrue(config_obj["runtime"]["zero_sgm_nodes"])
            self.assertEqual(config_obj["artifacts"]["onnx_shards_count"], 7)
            self.assertEqual(config_obj["artifacts"]["required_sidecars_count"], 6)
            self.assertTrue(config_obj["artifacts"]["optional_ear_lm_present"])

            # 5. Verify SHA256SUMS.txt covers EVERY exported file & <30 MB / 0 ConvInteger on all ONNX shards
            checksum_text = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
            pairs = re.findall(r"^([0-9a-f]{64})  (\S+)$", checksum_text, flags=re.MULTILINE)
            self.assertEqual(len(pairs), len(checksum_text.strip().splitlines()))
            checksummed_names = {fname for _, fname in pairs}
            self.assertEqual(checksummed_names, expected_all_files - {"SHA256SUMS.txt"})

            onnx_verified = 0
            for expected_sha, fname in pairs:
                fpath = out_dir / fname
                self.assertTrue(fpath.is_file(), f"Checksummed file missing from export: {fname}")
                actual_sha = _sha256_file(fpath)
                self.assertEqual(actual_sha, expected_sha, f"SHA256SUMS.txt mismatch for {fname}")
                if fname.endswith(".onnx"):
                    onnx_verified += 1
                    fsize = fpath.stat().st_size
                    self.assertLess(fsize, 30_000_000, f"Exported ONNX {fname} exceeds 30 MB cap")
                    info = hf_pack.inspect_onnx_file(fpath)
                    self.assertEqual(info["conv_integer_count"], 0, f"ConvInteger found in {fname}")
                    self.assertEqual(info["matmul_nbits_count"], 0, f"MatMulNBits found in {fname}")
                    self.assertEqual(info["sgm_node_count"], 0, f"SGM node found in {fname}")
            self.assertEqual(onnx_verified, 7)


if __name__ == "__main__":
    unittest.main()
