"""Fail-closed integrity tests for docs/MODEL_ZOO.md against live manifests & telemetry.

Verifies zero drift across:
1. Every shipped v1.0.0 ONNX shard (7 files), required metadata sidecar (6 files),
   and optional clean-room Ear LM rescorer (web/models/shobdo-ear-lm-v1.json)
   against web/models/manifest.v2.json, shobdo/registry.v2.json, and live disk SHA-256.
2. Hard <30,000,000 byte edge shard cap and 0 ConvInteger / 0 MatMulNBits / 0 SGM invariants.
3. Exact live telemetry figures from statistical_audit_v1.json, interp_deep_v1.json,
   ear_lm_rescore_v1.json, redteam_audit_v1.json, voice_v2_reeval.json, sense_v2.json,
   ear_v1.json, and read_v1.json.
4. Markdown hygiene: zero Unicode em-dashes, zero absolute /home/ paths, and 100%
   valid relative markdown/image links.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ZOO_PATH = REPO_ROOT / "docs" / "MODEL_ZOO.md"
MANIFEST_PATH = REPO_ROOT / "web" / "models" / "manifest.v2.json"
REGISTRY_PATH = REPO_ROOT / "shobdo" / "registry.v2.json"
MODELS_DIR = REPO_ROOT / "web" / "models"
TELEMETRY_DIR = REPO_ROOT / "results" / "telemetry"

SHIPPED_V1_ONNX_SHARDS: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.onnx",
    "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-sense-encoder-int8.onnx",
    "shobdo-sense-decoder-int8.onnx",
    "shobdo-ear-fc22-int8.onnx",
    "shobdo-read-det-int8.onnx",
    "shobdo-read-rec-int8.onnx",
)

REQUIRED_V1_SIDECARS: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.json",
    "shobdo-voice-v2-pro-int8.json",
    "shobdo-sense-tokenizer.json",
    "shobdo-sense-meta.json",
    "shobdo-ear-meta.json",
    "shobdo-read-meta.json",
)

OPTIONAL_EAR_LM_FILE = "shobdo-ear-lm-v1.json"
OPTIONAL_EAR_KN3_LM_FILE = "shobdo-ear-kn3-lm.json.gz"
OPTIONAL_PULSE_ONNX_FILE = "shobdo-pulse-v1-int8.onnx"
OPTIONAL_PULSE_META_FILE = "shobdo-pulse-meta.json"
OPTIONAL_EMBED_ONNX_FILE = "shobdo-embed-v1-int8.onnx"
OPTIONAL_EMBED_META_FILE = "shobdo-embed-meta.json"
OPTIONAL_GUARD_ONNX_FILE = "shobdo-guard-v1-int8.onnx"
OPTIONAL_GUARD_META_FILE = "shobdo-guard-meta.json"

_EM_DASH = "\u2014"
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_HTML_SRC_HREF_RE = re.compile(r"""(?:src|href)=["']([^"']+)["']""")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_load(path: Path) -> dict:
    def _reject_const(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant in {path}: {tok!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)


def _index_manifest_files(manifest: dict) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for fam_entries in manifest["families"].values():
        for variant in fam_entries.values():
            for entry in variant.get("files", []):
                fname = entry["filename"]
                if fname in indexed:
                    assert indexed[fname]["bytes"] == entry["bytes"], f"Inconsistent bytes for {fname}"
                    assert indexed[fname]["sha256"] == entry["sha256"], f"Inconsistent sha256 for {fname}"
                indexed[fname] = entry
    return indexed


def _index_registry_files(registry: dict) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for fam_entries in registry["families"].values():
        for variant in fam_entries.values():
            for entry in variant.get("files", []):
                fname = entry["file"]
                if fname in indexed:
                    assert indexed[fname]["bytes"] == entry["bytes"], f"Inconsistent registry bytes for {fname}"
                    assert indexed[fname]["sha256"] == entry["sha256"], f"Inconsistent registry sha256 for {fname}"
                indexed[fname] = entry
    return indexed


class TestModelZooIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.zoo_text = MODEL_ZOO_PATH.read_text(encoding="utf-8")
        cls.manifest = _strict_json_load(MANIFEST_PATH)
        cls.registry = _strict_json_load(REGISTRY_PATH)
        cls.manifest_files = _index_manifest_files(cls.manifest)
        cls.registry_files = _index_registry_files(cls.registry)

        cls.interp = _strict_json_load(TELEMETRY_DIR / "interp_deep_v1.json")
        cls.stat_audit = _strict_json_load(TELEMETRY_DIR / "statistical_audit_v1.json")
        cls.ear_lm_tel = _strict_json_load(TELEMETRY_DIR / "ear_lm_rescore_v1.json")
        cls.ear_kn_tel = _strict_json_load(TELEMETRY_DIR / "ear_kn_lm_eval_v1.json")
        cls.redteam = _strict_json_load(TELEMETRY_DIR / "redteam_audit_v1.json")
        cls.voice_reeval = _strict_json_load(TELEMETRY_DIR / "voice_v2_reeval.json")
        cls.sense_tel = _strict_json_load(TELEMETRY_DIR / "sense_v2.json")
        cls.ear_tel = _strict_json_load(TELEMETRY_DIR / "ear_v1.json")
        cls.read_tel = _strict_json_load(TELEMETRY_DIR / "read_v1.json")

    def test_document_exists_and_hygiene(self) -> None:
        self.assertTrue(MODEL_ZOO_PATH.is_file(), "Missing docs/MODEL_ZOO.md")
        self.assertGreater(len(self.zoo_text), 4000, "docs/MODEL_ZOO.md unexpectedly short")
        self.assertNotIn(_EM_DASH, self.zoo_text, "Unicode em-dash (\\u2014) is forbidden in docs/MODEL_ZOO.md")
        self.assertNotIn("/home/", self.zoo_text, "Absolute /home/ path is forbidden in docs/MODEL_ZOO.md")
        self.assertNotIn("/Users/", self.zoo_text, "Absolute /Users/ path is forbidden in docs/MODEL_ZOO.md")

        # Also enforce hygiene on this test file itself (check source excluding the _EM_DASH literal escape)
        self_src = Path(__file__).read_text(encoding="utf-8")
        self.assertNotIn(_EM_DASH, self_src, "Raw em-dash found in tests/test_model_zoo.py")

    def test_all_relative_links_and_charts_resolve(self) -> None:
        raw_targets: list[str] = []
        raw_targets.extend(_MD_LINK_RE.findall(self.zoo_text))
        raw_targets.extend(_HTML_SRC_HREF_RE.findall(self.zoo_text))
        self.assertGreaterEqual(len(raw_targets), 15, "Expected rich relative cross-links in docs/MODEL_ZOO.md")

        resolved_rel_paths: set[str] = set()
        for raw in raw_targets:
            target = raw.strip().split()[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            self.assertFalse(
                Path(path_part).is_absolute(),
                f"Found absolute link target in docs/MODEL_ZOO.md: {target!r}",
            )
            resolved = (MODEL_ZOO_PATH.parent / path_part).resolve()
            self.assertTrue(
                resolved.exists(),
                f"Broken relative link in docs/MODEL_ZOO.md: {target!r} -> {resolved}",
            )
            try:
                resolved_rel_paths.add(resolved.relative_to(REPO_ROOT).as_posix())
            except ValueError as exc:
                self.fail(f"Link escapes repository root: {target!r} ({exc})")

        required_links = (
            "docs/charts/v2_pareto_frontier.svg",
            "docs/charts/v2_cka_and_scaling.svg",
            "docs/MODEL_CARD_VOICE.md",
            "docs/MODEL_CARD_SENSE.md",
            "docs/MODEL_CARD_EAR.md",
            "docs/MODEL_CARD_READ.md",
            "docs/SHOWCASE_OUTPUTS.md",
            "docs/RESEARCH_ATLAS.md",
            "docs/ARCHITECTURE_DEEP_DIVE.md",
            "docs/SHOBDO_BENCH.md",
            "web/models/manifest.v2.json",
            "shobdo/registry.v2.json",
        )
        for req in required_links:
            self.assertIn(req, resolved_rel_paths, f"docs/MODEL_ZOO.md missing required link to {req}")

    def test_manifest_and_registry_parity_and_30mb_cap(self) -> None:
        self.assertEqual(self.manifest["max_file_bytes"], 30_000_000)
        self.assertEqual(self.registry["max_file_bytes"], 30_000_000)
        self.assertEqual(self.manifest["release_tag"], "v1.0.0")
        self.assertEqual(self.registry["release_tag"], "v1.0.0")

        for fname in (*SHIPPED_V1_ONNX_SHARDS, *REQUIRED_V1_SIDECARS):
            self.assertIn(fname, self.manifest_files, f"{fname} missing from manifest.v2.json")
            self.assertIn(fname, self.registry_files, f"{fname} missing from shobdo/registry.v2.json")
            mf = self.manifest_files[fname]
            rf = self.registry_files[fname]
            self.assertEqual(mf["bytes"], rf["bytes"], f"Manifest vs registry byte mismatch for {fname}")
            self.assertEqual(mf["sha256"], rf["sha256"], f"Manifest vs registry sha256 mismatch for {fname}")
            self.assertLess(mf["bytes"], 30_000_000, f"{fname} exceeds 30,000,000 byte edge cap")

    def test_all_7_shipped_onnx_shards_exact_bytes_sha256_and_ops(self) -> None:
        redteam_shards = self.redteam["categories"]["provenance_and_manifest_integrity"]["metrics"]["onnx_shards"]
        interp_models = {
            m["filename"]: m for m in self.interp["onnx_graph_and_weight_audit"]["models"].values()
        }

        total_bytes = 0
        max_bytes = 0
        total_ops = 0
        total_quant_ops = 0

        for fname in SHIPPED_V1_ONNX_SHARDS:
            disk_path = MODELS_DIR / fname
            self.assertTrue(disk_path.is_file(), f"Missing ONNX shard on disk: {disk_path}")

            disk_bytes = disk_path.stat().st_size
            disk_sha256 = _sha256_file(disk_path)
            mf = self.manifest_files[fname]

            # Disk matches live manifest & registry
            self.assertEqual(disk_bytes, mf["bytes"], f"Disk bytes drifted from manifest for {fname}")
            self.assertEqual(disk_sha256, mf["sha256"], f"Disk SHA-256 drifted from manifest for {fname}")
            self.assertLess(disk_bytes, 30_000_000, f"{fname} violates <30 MB cap")

            # Verify exact filename, comma-formatted bytes, MB, full SHA-256, and 16-hex prefix in MODEL_ZOO.md
            size_mb = f"{disk_bytes / 1_000_000:.2f}"
            self.assertIn(fname, self.zoo_text, f"MODEL_ZOO.md missing filename {fname}")
            self.assertIn(f"{disk_bytes:,}", self.zoo_text, f"MODEL_ZOO.md missing exact byte size for {fname}")
            self.assertIn(size_mb, self.zoo_text, f"MODEL_ZOO.md missing MB size {size_mb} for {fname}")
            self.assertIn(disk_sha256, self.zoo_text, f"MODEL_ZOO.md missing full SHA-256 for {fname}")
            self.assertIn(disk_sha256[:16], self.zoo_text, f"MODEL_ZOO.md missing SHA-256 prefix for {fname}")

            # Verify op count & 0 ConvInteger / 0 MatMulNBits / 0 SGM against live redteam + interp telemetry
            rt_shard = redteam_shards[fname]
            im = interp_models[fname]
            self.assertEqual(rt_shard["bytes"], disk_bytes, f"Redteam telemetry bytes drifted for {fname}")
            self.assertEqual(rt_shard["conv_integer_count"], 0)
            self.assertEqual(rt_shard["matmul_nbits_count"], 0)
            self.assertEqual(rt_shard["sgm_node_count"], 0)
            self.assertEqual(rt_shard["op_count"], im["anatomy"]["node_count"])

            op_count_str = f"{rt_shard['op_count']:,}"
            self.assertIn(op_count_str, self.zoo_text, f"MODEL_ZOO.md missing op count {op_count_str} for {fname}")

            param_str = f"{im['anatomy']['parameter_count']:,}"
            self.assertIn(param_str, self.zoo_text, f"MODEL_ZOO.md missing parameter count {param_str} for {fname}")

            eff_rank_str = f"{im['weight_profile_summary']['mean_effective_rank_pct']:.2f}%"
            self.assertIn(eff_rank_str, self.zoo_text, f"MODEL_ZOO.md missing effective rank {eff_rank_str} for {fname}")

            total_bytes += disk_bytes
            max_bytes = max(max_bytes, disk_bytes)
            total_ops += rt_shard["op_count"]
            total_quant_ops += im["anatomy"]["quant_op_counts"]["total_quant_ops"]

        # Suite totals
        self.assertEqual(total_bytes, self.stat_audit["cross_modal_edge_pareto"]["combined_platform_footprint"]["all_seven_v2_onnx_shards_bytes"])
        self.assertEqual(max_bytes, self.stat_audit["cross_modal_edge_pareto"]["combined_platform_footprint"]["max_shipped_shard_bytes"])
        self.assertIn(f"{total_bytes:,}", self.zoo_text)
        self.assertIn(f"{total_bytes / 1_000_000:.2f}", self.zoo_text)
        self.assertIn(f"{max_bytes / 1_000_000:.2f}", self.zoo_text)
        self.assertIn(f"{total_ops:,}", self.zoo_text)
        self.assertEqual(total_quant_ops, self.interp["onnx_graph_and_weight_audit"]["gates"]["total_quant_ops"])
        self.assertIn(str(total_quant_ops), self.zoo_text)

    def test_required_sidecars_and_optional_ear_lm_exact_bytes_and_sha256(self) -> None:
        for fname in REQUIRED_V1_SIDECARS:
            disk_path = MODELS_DIR / fname
            self.assertTrue(disk_path.is_file(), f"Missing sidecar on disk: {disk_path}")
            disk_bytes = disk_path.stat().st_size
            disk_sha256 = _sha256_file(disk_path)
            mf = self.manifest_files[fname]

            self.assertEqual(disk_bytes, mf["bytes"], f"Disk bytes mismatch for sidecar {fname}")
            self.assertEqual(disk_sha256, mf["sha256"], f"Disk SHA-256 mismatch for sidecar {fname}")
            self.assertIn(fname, self.zoo_text, f"MODEL_ZOO.md missing sidecar {fname}")
            self.assertIn(f"{disk_bytes:,}", self.zoo_text, f"MODEL_ZOO.md missing byte size for sidecar {fname}")
            self.assertIn(disk_sha256, self.zoo_text, f"MODEL_ZOO.md missing full SHA-256 for sidecar {fname}")

        # Optional clean-room Ear LM rescorer (EXP-EAR-006)
        lm_path = MODELS_DIR / OPTIONAL_EAR_LM_FILE
        self.assertTrue(lm_path.is_file(), f"Missing optional Ear LM file: {lm_path}")
        lm_bytes = lm_path.stat().st_size
        lm_sha256 = _sha256_file(lm_path)
        lm_meta = self.ear_lm_tel["lm_artifact"]

        self.assertEqual(lm_bytes, lm_meta["bytes"], "Disk bytes mismatch for shobdo-ear-lm-v1.json")
        self.assertEqual(lm_bytes, 265_489)
        self.assertAlmostEqual(lm_bytes / 1024.0, lm_meta["kb"], places=2)
        self.assertEqual(lm_meta["leakage_violations"], 0)
        self.assertTrue(lm_meta["under_300kb"])

        self.assertIn(OPTIONAL_EAR_LM_FILE, self.zoo_text)
        self.assertIn(f"{lm_bytes:,}", self.zoo_text)
        self.assertIn(f"{lm_meta['kb']:.2f} KB", self.zoo_text)
        self.assertIn(lm_sha256, self.zoo_text)

        # Optional flagship clean-room Ear KN3-LM v2 rescorer (EXP-EAR-011)
        kn_path = MODELS_DIR / OPTIONAL_EAR_KN3_LM_FILE
        self.assertTrue(kn_path.is_file(), f"Missing optional Ear KN3-LM file: {kn_path}")
        kn_bytes = kn_path.stat().st_size
        kn_sha256 = _sha256_file(kn_path)
        kn_meta = self.ear_kn_tel["lm_artifact"]
        kn_op = self.ear_kn_tel["global_operating_point"]["per_split"]

        self.assertEqual(kn_bytes, kn_meta["gzip_bytes"], "Disk bytes mismatch for shobdo-ear-kn3-lm.json.gz")
        self.assertEqual(kn_bytes, 1_321_901)
        self.assertEqual(kn_meta["leakage_violations"], 0)
        self.assertIn(OPTIONAL_EAR_KN3_LM_FILE, self.zoo_text)
        self.assertIn(f"{kn_bytes:,}", self.zoo_text)
        self.assertIn(f"{kn_meta['gzip_kb']:,.2f} KB", self.zoo_text)
        self.assertIn(kn_sha256, self.zoo_text)
        for sp_key in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
            self.assertIn(f"{kn_op[sp_key]['cer_pct']:.2f}%", self.zoo_text)
            self.assertIn(f"{kn_op[sp_key]['wer_pct']:.2f}%", self.zoo_text)

        # Optional Modality #5: Shobdo Pulse v1.0 (<500 KB INT8 streaming VAD/endpointer, EXP-VAD-001)
        pulse_path = MODELS_DIR / OPTIONAL_PULSE_ONNX_FILE
        pulse_meta_path = MODELS_DIR / OPTIONAL_PULSE_META_FILE
        self.assertTrue(pulse_path.is_file(), f"Missing optional Pulse ONNX file: {pulse_path}")
        self.assertTrue(pulse_meta_path.is_file(), f"Missing optional Pulse meta file: {pulse_meta_path}")
        pulse_bytes = pulse_path.stat().st_size
        self.assertGreater(pulse_bytes, 0)
        self.assertLess(pulse_bytes, 500_000, f"Shobdo Pulse ONNX exceeded 500 KB cap: {pulse_bytes}")
        pulse_sha256 = _sha256_file(pulse_path)
        pulse_meta_sha256 = _sha256_file(pulse_meta_path)
        self.assertIn(OPTIONAL_PULSE_ONNX_FILE, self.zoo_text)
        self.assertIn(pulse_sha256, self.zoo_text)
        self.assertIn(OPTIONAL_PULSE_META_FILE, self.zoo_text)
        self.assertIn(pulse_meta_sha256, self.zoo_text)

        # Optional Modality #6: Shobdo Embed v1.0 (<15 MB INT8 MRL + 1-bit Binary, EXP-EMBED-001)
        embed_path = MODELS_DIR / OPTIONAL_EMBED_ONNX_FILE
        embed_meta_path = MODELS_DIR / OPTIONAL_EMBED_META_FILE
        self.assertTrue(embed_path.is_file(), f"Missing optional Embed ONNX file: {embed_path}")
        self.assertTrue(embed_meta_path.is_file(), f"Missing optional Embed meta file: {embed_meta_path}")
        embed_bytes = embed_path.stat().st_size
        self.assertGreater(embed_bytes, 0)
        self.assertLess(embed_bytes, 15_000_000, f"Shobdo Embed ONNX exceeded 15 MB cap: {embed_bytes}")
        embed_sha256 = _sha256_file(embed_path)
        embed_meta_sha256 = _sha256_file(embed_meta_path)
        self.assertIn(OPTIONAL_EMBED_ONNX_FILE, self.zoo_text)
        self.assertIn(embed_sha256, self.zoo_text)
        self.assertIn(OPTIONAL_EMBED_META_FILE, self.zoo_text)
        self.assertIn(embed_meta_sha256, self.zoo_text)

        # Optional Modality #7: Shobdo Guard v1.0 (<8 MB INT8 safety/PII/intent firewall, EXP-GUARD-001)
        guard_path = MODELS_DIR / OPTIONAL_GUARD_ONNX_FILE
        guard_meta_path = MODELS_DIR / OPTIONAL_GUARD_META_FILE
        self.assertTrue(guard_path.is_file(), f"Missing optional Guard ONNX file: {guard_path}")
        self.assertTrue(guard_meta_path.is_file(), f"Missing optional Guard meta file: {guard_meta_path}")
        guard_bytes = guard_path.stat().st_size
        self.assertGreater(guard_bytes, 0)
        self.assertLess(guard_bytes, 8_000_000, f"Shobdo Guard ONNX exceeded 8 MB cap: {guard_bytes}")
        guard_sha256 = _sha256_file(guard_path)
        guard_meta_sha256 = _sha256_file(guard_meta_path)
        self.assertIn(OPTIONAL_GUARD_ONNX_FILE, self.zoo_text)
        self.assertIn(guard_sha256, self.zoo_text)
        self.assertIn(OPTIONAL_GUARD_META_FILE, self.zoo_text)
        self.assertIn(guard_meta_sha256, self.zoo_text)

    def test_exact_live_telemetry_figures_grounded(self) -> None:
        footprint = self.stat_audit["cross_modal_edge_pareto"]["combined_platform_footprint"]
        quant_sens = self.stat_audit["quantization_sensitivity"]
        quant_boot = self.stat_audit["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]
        interp_gates = self.interp["onnx_graph_and_weight_audit"]["gates"]
        interp_models = self.interp["onnx_graph_and_weight_audit"]["models"]

        max_voice_dr = max(
            interp_models["voice_v2_lite"]["weight_profile_summary"]["max_dynamic_range_db"],
            interp_models["voice_v2_pro"]["weight_profile_summary"]["max_dynamic_range_db"],
        )
        self.assertEqual(max_voice_dr, 137.1)
        self.assertAlmostEqual(quant_boot["p_value"], 0.820312, places=5)
        self.assertEqual(quant_boot["n"], 10)
        self.assertEqual(quant_sens["shipped_v1_matched_task_count"], 10)
        self.assertEqual(self.redteam["cases_passed"], 119)
        self.assertEqual(self.redteam["cases_total"], 119)
        self.assertEqual(self.redteam["advisories_count"], 0)

        required_needles = (
            f"{footprint['all_seven_v2_onnx_shards_mb']:.2f} MB",
            f"{footprint['four_modality_default_lite_mb']:.2f} MB",
            f"{footprint['four_modality_with_pro_voice_mb']:.2f} MB",
            f"{footprint['max_shipped_shard_mb']:.2f} MB",
            f"{footprint['compression_ratio_4modality_vs_banglat5_alone']:.2f}x",
            f"{footprint['s2s_3model_chain_mb']:.2f} MB",
            f"{footprint['i2s_2model_chain_mb']:.2f} MB",
            f"{interp_gates['total_parameters']:,}",
            f"{max_voice_dr:.1f} dB",
            f"{quant_boot['p_value']:.4f}",
            f"{quant_sens['shipped_v1_mean_delta_pp']:+.3f} pp",
            f"{quant_sens['shipped_v1_max_abs_drift_pp']:.2f} pp",
            f"{self.redteam['cases_passed']}/{self.redteam['cases_total']}",
            "107/107",
            f"{self.voice_reeval['bangla_asr_untruncated']['pro_a_safe_int8']['overall']['per_pct']:.2f}%",
            f"{self.voice_reeval['bangla_asr_untruncated']['lite_v2_safe_int8']['overall']['per_pct']:.2f}%",
            f"{self.sense_tel['benchmarks']['vashantor_dialect_bn']['region_acc_pct']:.2f}%",
            f"{self.ear_tel['benchmarks_streaming_int8']['subakko_bd_test']['beam8_cer_pct']:.2f}%",
            f"{self.ear_tel['benchmarks_streaming_int8']['indictts_in_test']['beam8_cer_pct']:.2f}%",
            f"{self.ear_tel['cpu_1t_chunk_320ms_latency_ms']:.2f} ms",
            f"{self.read_tel['benchmarks_int8']['printed_multifont']['cer_pct']:.2f}%",
            f"{self.read_tel['benchmarks_int8']['wild_camera_printed']['cer_pct']:.2f}%",
            f"{self.read_tel['benchmarks_int8']['bn_htrd_handwritten']['cer_pct']:.2f}%",
            f"{self.read_tel['cpu_1t_page_10lines_total_ms']:.2f} ms",
        )
        for needle in required_needles:
            self.assertIn(needle, self.zoo_text, f"docs/MODEL_ZOO.md missing verified live telemetry figure: {needle!r}")

        # Verify all 5 engines' 1T, 2T, and 4T edge CPU thread-scaling latencies & 1T recommendation
        ts_modalities = self.interp["thread_scaling"]["modalities"]
        self.assertEqual(len(ts_modalities), 5)
        for mod_key, mod_val in ts_modalities.items():
            sc = mod_val["scaling"]
            self.assertIn(sc["recommended_edge_threads"], (1, 2), f"Expected 1T/2T recommendation for {mod_key}")
            for t_key in ("1", "2", "4"):
                lat_t = f"{sc['per_thread'][t_key]['latency_ms']:.2f} ms"
                self.assertIn(lat_t, self.zoo_text, f"docs/MODEL_ZOO.md missing {t_key}T latency {lat_t} for {mod_key}")

    def test_sha256sum_block_and_matched_quant_entries_exact(self) -> None:
        # Every entry in the copy-paste sha256sum block must parse and match disk byte-for-byte
        checksum_pairs = re.findall(r"^([0-9a-f]{64})  (\S+)$", self.zoo_text, flags=re.MULTILINE)
        expected_files = {
            *SHIPPED_V1_ONNX_SHARDS,
            *REQUIRED_V1_SIDECARS,
            OPTIONAL_EAR_LM_FILE,
            OPTIONAL_EAR_KN3_LM_FILE,
            OPTIONAL_PULSE_ONNX_FILE,
            OPTIONAL_PULSE_META_FILE,
            OPTIONAL_EMBED_ONNX_FILE,
            OPTIONAL_EMBED_META_FILE,
            OPTIONAL_GUARD_ONNX_FILE,
            OPTIONAL_GUARD_META_FILE,
        }
        parsed_files = {fname for _, fname in checksum_pairs}
        self.assertEqual(
            parsed_files,
            expected_files,
            f"sha256sum block file set mismatch: diff={parsed_files ^ expected_files}",
        )
        for digest, fname in checksum_pairs:
            actual = _sha256_file(MODELS_DIR / fname)
            self.assertEqual(digest, actual, f"sha256sum block digest drifted for {fname}")

        # Verify all 10 matched FP32-vs-INT8 task pairs appear verbatim from statistical_audit_v1.json
        matched_ids = set(
            self.stat_audit["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]["strata"]
        )
        self.assertEqual(len(matched_ids), 10)
        matched_entries = [
            e for e in self.stat_audit["quantization_sensitivity"]["entries"] if e["id"] in matched_ids
        ]
        self.assertEqual(len(matched_entries), 10)
        for entry in matched_entries:
            fp32_s = f"{entry['fp32_val']:.2f}%"
            int8_s = f"{entry['int8_val']:.2f}%"
            self.assertIn(fp32_s, self.zoo_text, f"Missing FP32 value {fp32_s} for {entry['id']}")
            self.assertIn(int8_s, self.zoo_text, f"Missing INT8 value {int8_s} for {entry['id']}")


if __name__ == "__main__":
    unittest.main()
