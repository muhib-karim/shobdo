"""Fail-closed integrity tests for docs/MODEL_ZOO.md against live manifests & telemetry."""

from __future__ import annotations

from pathlib import Path
import re
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests._helpers import EM_DASH, MODELS_DIR, read_strict_json, sha256_file  # noqa: E402

MODEL_ZOO_PATH = REPO_ROOT / "docs" / "MODEL_ZOO.md"
MANIFEST_PATH = MODELS_DIR / "manifest.v2.json"
REGISTRY_PATH = REPO_ROOT / "shobdo" / "registry.v2.json"
TELEMETRY_DIR = REPO_ROOT / "results" / "telemetry"

SHIPPED_V1_ONNX_SHARDS = ("shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-pro-int8.onnx", "shobdo-sense-encoder-int8.onnx",
                          "shobdo-sense-decoder-int8.onnx", "shobdo-ear-fc22-int8.onnx", "shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx")
REQUIRED_V1_SIDECARS = ("shobdo-voice-v2-lite-int8.json", "shobdo-voice-v2-pro-int8.json", "shobdo-sense-tokenizer.json",
                        "shobdo-sense-meta.json", "shobdo-ear-meta.json", "shobdo-read-meta.json")
OPTIONAL_EAR_LM_FILE = "shobdo-ear-lm-v1.json"
OPTIONAL_EAR_KN3_LM_FILE = "shobdo-ear-kn3-lm.json.gz"
OPTIONAL_PULSE_ONNX_FILE, OPTIONAL_PULSE_META_FILE = "shobdo-pulse-v1-int8.onnx", "shobdo-pulse-meta.json"
OPTIONAL_EMBED_ONNX_FILE, OPTIONAL_EMBED_META_FILE = "shobdo-embed-v1-int8.onnx", "shobdo-embed-meta.json"
OPTIONAL_GUARD_ONNX_FILE, OPTIONAL_GUARD_META_FILE = "shobdo-guard-v1-int8.onnx", "shobdo-guard-meta.json"
OPTIONAL_CLEAR_ONNX_FILE, OPTIONAL_CLEAR_META_FILE = "shobdo-clear-v1-int8.onnx", "shobdo-clear-meta.json"
OPTIONAL_ECHO_ONNX_FILE, OPTIONAL_ECHO_META_FILE = "shobdo-echo-v1-int8.onnx", "shobdo-echo-meta.json"
OPTIONAL_BRIDGE_ONNX_FILES = ("shobdo-bridge-audio-v1-int8.onnx", "shobdo-bridge-vision-v1-int8.onnx", "shobdo-bridge-text-v1-int8.onnx")
OPTIONAL_BRIDGE_META_FILE = "shobdo-bridge-meta.json"
OPTIONAL_VIBE_ONNX_FILE, OPTIONAL_VIBE_META_FILE = "shobdo-vibe-v1-int8.onnx", "shobdo-vibe-meta.json"
OPTIONAL_RANK_ONNX_FILE, OPTIONAL_RANK_META_FILE = "shobdo-rank-v1-int8.onnx", "shobdo-rank-meta.json"


def _index_files(doc: dict, key: str) -> dict[str, dict]:
    indexed: dict[str, dict] = {}
    for fam in doc["families"].values():
        for var in fam.values():
            for entry in var.get("files", []):
                fn = entry[key]
                if fn in indexed:
                    assert (indexed[fn]["bytes"], indexed[fn]["sha256"]) == (entry["bytes"], entry["sha256"]), fn
                indexed[fn] = entry
    return indexed


class TestModelZooIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.zoo_text = MODEL_ZOO_PATH.read_text(encoding="utf-8")
        cls.manifest = read_strict_json(MANIFEST_PATH)
        cls.registry = read_strict_json(REGISTRY_PATH)
        cls.manifest_files, cls.registry_files = _index_files(cls.manifest, "filename"), _index_files(cls.registry, "file")
        cls.interp = read_strict_json(TELEMETRY_DIR / "interp_deep_v1.json")
        cls.stat_audit = read_strict_json(TELEMETRY_DIR / "statistical_audit_v1.json")
        cls.ear_lm_tel = read_strict_json(TELEMETRY_DIR / "ear_lm_rescore_v1.json")
        cls.ear_kn_tel = read_strict_json(TELEMETRY_DIR / "ear_kn_lm_eval_v1.json")
        cls.redteam = read_strict_json(TELEMETRY_DIR / "redteam_audit_v1.json")
        cls.voice_reeval = read_strict_json(TELEMETRY_DIR / "voice_v2_reeval.json")
        cls.sense_tel = read_strict_json(TELEMETRY_DIR / "sense_v2.json")
        cls.ear_tel = read_strict_json(TELEMETRY_DIR / "ear_v1.json")
        cls.read_tel = read_strict_json(TELEMETRY_DIR / "read_v1.json")

    def test_document_exists_and_hygiene(self) -> None:
        self.assertTrue(MODEL_ZOO_PATH.is_file() and len(self.zoo_text) > 4000)
        for bad in (EM_DASH, "/home/", "/Users/"):
            self.assertNotIn(bad, self.zoo_text)
        self.assertNotIn(EM_DASH, Path(__file__).read_text(encoding="utf-8"))

    def test_all_relative_links_and_charts_resolve(self) -> None:
        raw_targets = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", self.zoo_text) + re.findall(r"""(?:src|href)=["']([^"']+)["']""", self.zoo_text)
        self.assertGreaterEqual(len(raw_targets), 15)
        resolved_rel: set[str] = set()
        for raw in raw_targets:
            target = raw.strip().split()[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            self.assertFalse(Path(path_part).is_absolute(), target)
            resolved = (MODEL_ZOO_PATH.parent / path_part).resolve()
            self.assertTrue(resolved.exists(), f"Broken link: {target!r}")
            resolved_rel.add(resolved.relative_to(REPO_ROOT).as_posix())
        for req in ("docs/charts/v2_pareto_frontier.svg", "docs/charts/v2_cka_and_scaling.svg", "docs/MODEL_CARD_VOICE.md",
                    "docs/MODEL_CARD_SENSE.md", "docs/MODEL_CARD_EAR.md", "docs/MODEL_CARD_READ.md", "docs/SHOWCASE_OUTPUTS.md",
                    "docs/RESEARCH_ATLAS.md", "docs/ARCHITECTURE_DEEP_DIVE.md", "docs/SHOBDO_BENCH.md",
                    "web/models/manifest.v2.json", "shobdo/registry.v2.json"):
            self.assertIn(req, resolved_rel)

    def test_manifest_and_registry_parity_and_30mb_cap(self) -> None:
        self.assertEqual((self.manifest["max_file_bytes"], self.registry["max_file_bytes"],
                          self.manifest["release_tag"], self.registry["release_tag"]), (30_000_000, 30_000_000, "v2.0.0", "v2.0.0"))
        for fname in (*SHIPPED_V1_ONNX_SHARDS, *REQUIRED_V1_SIDECARS):
            mf, rf = self.manifest_files[fname], self.registry_files[fname]
            self.assertEqual((mf["bytes"], mf["sha256"]), (rf["bytes"], rf["sha256"]))
            self.assertLess(mf["bytes"], 30_000_000)

    def test_all_7_shipped_onnx_shards_exact_bytes_sha256_and_ops(self) -> None:
        rt_shards = self.redteam["categories"]["provenance_and_manifest_integrity"]["metrics"]["onnx_shards"]
        im_map = {m["filename"]: m for m in self.interp["onnx_graph_and_weight_audit"]["models"].values()}
        total_bytes = max_bytes = total_ops = total_quant = 0
        for fname in SHIPPED_V1_ONNX_SHARDS:
            dp = MODELS_DIR / fname
            db, ds, mf = dp.stat().st_size, sha256_file(dp), self.manifest_files[fname]
            self.assertEqual((db, ds), (mf["bytes"], mf["sha256"]))
            self.assertLess(db, 30_000_000)
            rt, im = rt_shards[fname], im_map[fname]
            self.assertEqual((rt["bytes"], rt["conv_integer_count"], rt["matmul_nbits_count"], rt["sgm_node_count"], rt["op_count"]),
                             (db, 0, 0, 0, im["anatomy"]["node_count"]))
            for needle in (fname, f"{db:,}", f"{db / 1_000_000:.2f}", ds, ds[:16], f"{rt['op_count']:,}",
                           f"{im['anatomy']['parameter_count']:,}", f"{im['weight_profile_summary']['mean_effective_rank_pct']:.2f}%"):
                self.assertIn(needle, self.zoo_text)
            total_bytes += db; max_bytes = max(max_bytes, db); total_ops += rt["op_count"]
            total_quant += im["anatomy"]["quant_op_counts"]["total_quant_ops"]

        fp = self.stat_audit["cross_modal_edge_pareto"]["combined_platform_footprint"]
        self.assertEqual((total_bytes, max_bytes, total_quant),
                         (fp["all_seven_v2_onnx_shards_bytes"], fp["max_shipped_shard_bytes"],
                          self.interp["onnx_graph_and_weight_audit"]["gates"]["total_quant_ops"]))
        for needle in (f"{total_bytes:,}", f"{total_bytes / 1_000_000:.2f}", f"{max_bytes / 1_000_000:.2f}", f"{total_ops:,}", str(total_quant)):
            self.assertIn(needle, self.zoo_text)

    def test_required_sidecars_and_optional_ear_lm_exact_bytes_and_sha256(self) -> None:
        for fname in REQUIRED_V1_SIDECARS:
            dp = MODELS_DIR / fname
            db, ds, mf = dp.stat().st_size, sha256_file(dp), self.manifest_files[fname]
            self.assertEqual((db, ds), (mf["bytes"], mf["sha256"]))
            for needle in (fname, f"{db:,}", ds):
                self.assertIn(needle, self.zoo_text)

        lm_path, lm_meta = MODELS_DIR / OPTIONAL_EAR_LM_FILE, self.ear_lm_tel["lm_artifact"]
        lm_b, lm_s = lm_path.stat().st_size, sha256_file(lm_path)
        self.assertEqual((lm_b, lm_b, lm_meta["leakage_violations"], lm_meta["under_300kb"]), (lm_meta["bytes"], 265_489, 0, True))
        self.assertAlmostEqual(lm_b / 1024.0, lm_meta["kb"], places=2)
        for needle in (OPTIONAL_EAR_LM_FILE, f"{lm_b:,}", f"{lm_meta['kb']:.2f} KB", lm_s):
            self.assertIn(needle, self.zoo_text)

        kn_path, kn_meta = MODELS_DIR / OPTIONAL_EAR_KN3_LM_FILE, self.ear_kn_tel["lm_artifact"]
        kn_b, kn_s = kn_path.stat().st_size, sha256_file(kn_path)
        kn_op = self.ear_kn_tel["global_operating_point"]["per_split"]
        self.assertEqual((kn_b, kn_b, kn_meta["leakage_violations"]), (kn_meta["gzip_bytes"], 1_321_901, 0))
        for needle in (OPTIONAL_EAR_KN3_LM_FILE, f"{kn_b:,}", f"{kn_meta['gzip_kb']:,.2f} KB", kn_s):
            self.assertIn(needle, self.zoo_text)
        for sp in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
            self.assertIn(f"{kn_op[sp]['cer_pct']:.2f}%", self.zoo_text)
            self.assertIn(f"{kn_op[sp]['wer_pct']:.2f}%", self.zoo_text)

        for onnx_f, meta_f, cap in ((OPTIONAL_PULSE_ONNX_FILE, OPTIONAL_PULSE_META_FILE, 500_000),
                                    (OPTIONAL_EMBED_ONNX_FILE, OPTIONAL_EMBED_META_FILE, 15_000_000),
                                    (OPTIONAL_GUARD_ONNX_FILE, OPTIONAL_GUARD_META_FILE, 8_000_000),
                                    (OPTIONAL_CLEAR_ONNX_FILE, OPTIONAL_CLEAR_META_FILE, 2_500_000),
                                    (OPTIONAL_ECHO_ONNX_FILE, OPTIONAL_ECHO_META_FILE, 6_500_000),
                                    (OPTIONAL_VIBE_ONNX_FILE, OPTIONAL_VIBE_META_FILE, 4_000_000),
                                    (OPTIONAL_RANK_ONNX_FILE, OPTIONAL_RANK_META_FILE, 6_000_000)):
            op, mp = MODELS_DIR / onnx_f, MODELS_DIR / meta_f
            self.assertTrue(0 < op.stat().st_size < cap)
            for tok in (onnx_f, sha256_file(op), meta_f, sha256_file(mp)):
                self.assertIn(tok, self.zoo_text)

        bridge_total = 0
        bridge_mp = MODELS_DIR / OPTIONAL_BRIDGE_META_FILE
        for bf in OPTIONAL_BRIDGE_ONNX_FILES:
            bp = MODELS_DIR / bf
            bsz = bp.stat().st_size
            self.assertTrue(0 < bsz < 5_000_000)
            bridge_total += bsz
            for tok in (bf, sha256_file(bp)):
                self.assertIn(tok, self.zoo_text)
        self.assertTrue(0 < bridge_total < 15_000_000)
        for tok in (OPTIONAL_BRIDGE_META_FILE, sha256_file(bridge_mp)):
            self.assertIn(tok, self.zoo_text)

    def test_exact_live_telemetry_figures_grounded(self) -> None:
        fp = self.stat_audit["cross_modal_edge_pareto"]["combined_platform_footprint"]
        qs = self.stat_audit["quantization_sensitivity"]
        qb = self.stat_audit["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]
        ig = self.interp["onnx_graph_and_weight_audit"]["gates"]
        im = self.interp["onnx_graph_and_weight_audit"]["models"]
        max_dr = max(im["voice_v2_lite"]["weight_profile_summary"]["max_dynamic_range_db"],
                     im["voice_v2_pro"]["weight_profile_summary"]["max_dynamic_range_db"])
        self.assertEqual((max_dr, qb["n"], qs["shipped_v1_matched_task_count"],
                          self.redteam["cases_passed"], self.redteam["advisories_count"]),
                         (137.1, 10, 10, self.redteam["cases_total"], 0))
        self.assertGreaterEqual(self.redteam["cases_total"], 145)
        self.assertAlmostEqual(qb["p_value"], 0.820312, places=5)
        for needle in (
            f"{fp['all_seven_v2_onnx_shards_mb']:.2f} MB", f"{fp['four_modality_default_lite_mb']:.2f} MB",
            f"{fp['four_modality_with_pro_voice_mb']:.2f} MB", f"{fp['max_shipped_shard_mb']:.2f} MB",
            f"{fp['compression_ratio_4modality_vs_banglat5_alone']:.2f}x", f"{fp['s2s_3model_chain_mb']:.2f} MB",
            f"{fp['i2s_2model_chain_mb']:.2f} MB", f"{ig['total_parameters']:,}", f"{max_dr:.1f} dB",
            f"{qb['p_value']:.4f}", f"{qs['shipped_v1_mean_delta_pp']:+.3f} pp", f"{qs['shipped_v1_max_abs_drift_pp']:.2f} pp",
            f"{self.redteam['cases_passed']}/{self.redteam['cases_total']}", "107/107",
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
        ):
            self.assertIn(needle, self.zoo_text)

        ts = self.interp["thread_scaling"]["modalities"]
        self.assertEqual(len(ts), 5)
        for mod_val in ts.values():
            sc = mod_val["scaling"]
            self.assertIn(sc["recommended_edge_threads"], (1, 2))
            for tk in ("1", "2", "4"):
                self.assertIn(f"{sc['per_thread'][tk]['latency_ms']:.2f} ms", self.zoo_text)

    def test_sha256sum_block_and_matched_quant_entries_exact(self) -> None:
        pairs = re.findall(r"^([0-9a-f]{64})  (\S+)$", self.zoo_text, flags=re.MULTILINE)
        expected = {*SHIPPED_V1_ONNX_SHARDS, *REQUIRED_V1_SIDECARS, OPTIONAL_EAR_LM_FILE, OPTIONAL_EAR_KN3_LM_FILE,
                    OPTIONAL_PULSE_ONNX_FILE, OPTIONAL_PULSE_META_FILE, OPTIONAL_EMBED_ONNX_FILE, OPTIONAL_EMBED_META_FILE,
                    OPTIONAL_GUARD_ONNX_FILE, OPTIONAL_GUARD_META_FILE, OPTIONAL_CLEAR_ONNX_FILE, OPTIONAL_CLEAR_META_FILE,
                    OPTIONAL_ECHO_ONNX_FILE, OPTIONAL_ECHO_META_FILE, *OPTIONAL_BRIDGE_ONNX_FILES, OPTIONAL_BRIDGE_META_FILE,
                    OPTIONAL_VIBE_ONNX_FILE, OPTIONAL_VIBE_META_FILE, OPTIONAL_RANK_ONNX_FILE, OPTIONAL_RANK_META_FILE}
        self.assertEqual({fn for _, fn in pairs}, expected)
        for dig, fn in pairs:
            self.assertEqual(dig, sha256_file(MODELS_DIR / fn))

        matched_ids = set(self.stat_audit["paired_bootstrap_analyses"]["quantization_int8_minus_fp32_10matched_tasks"]["strata"])
        entries = [e for e in self.stat_audit["quantization_sensitivity"]["entries"] if e["id"] in matched_ids]
        self.assertEqual((len(matched_ids), len(entries)), (10, 10))
        for e in entries:
            self.assertIn(f"{e['fp32_val']:.2f}%", self.zoo_text)
            self.assertIn(f"{e['int8_val']:.2f}%", self.zoo_text)


if __name__ == "__main__":
    unittest.main()
