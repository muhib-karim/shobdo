"""Comprehensive unit and integration tests for Shobdo Embed v1.0 and ShobdoRAGIndex.

License: Apache-2.0
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestEmbedAndRAG(unittest.TestCase):
    def test_zero_top_level_heavy_dependencies_and_no_em_dash(self) -> None:
        probe = (
            "import sys\n"
            "import shobdo_embed\n"
            "import shobdo_embed.config\n"
            "import shobdo_embed.model\n"
            "import shobdo_embed.onnx_export\n"
            "import shobdo_embed.runtime\n"
            "import shobdo.rag\n"
            "heavy = {'torch', 'numpy', 'onnx', 'onnxruntime', 'datasets'}\n"
            "loaded = sorted(heavy & set(sys.modules))\n"
            "assert not loaded, f'Unexpected heavy imports: {loaded}'\n"
            "print('CLEAN')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(proc.stdout.strip(), "CLEAN")

        owned_files = [
            REPO_ROOT / "shobdo_embed" / "__init__.py",
            REPO_ROOT / "shobdo_embed" / "config.py",
            REPO_ROOT / "shobdo_embed" / "model.py",
            REPO_ROOT / "shobdo_embed" / "onnx_export.py",
            REPO_ROOT / "shobdo_embed" / "runtime.py",
            REPO_ROOT / "shobdo" / "rag.py",
            REPO_ROOT / "scripts" / "autoresearch_embed_v1.py",
            REPO_ROOT / "tests" / "test_embed_and_rag.py",
        ]
        for path in owned_files:
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", content, f"Unicode em-dash found in {path}")

    def test_embed_config_and_budget_estimates(self) -> None:
        from shobdo_embed import (
            MAX_EMBED_ONNX_BYTES,
            EmbedConfig,
            estimate_embed_int8_bytes,
            estimate_embed_param_count,
        )

        self.assertEqual(MAX_EMBED_ONNX_BYTES, 15_000_000)
        cfg = EmbedConfig()
        self.assertEqual(cfg.vocab_size, 8192)
        self.assertEqual(cfg.d_model, 384)
        self.assertEqual(cfg.n_layers, 4)
        self.assertEqual(cfg.n_heads, 6)
        self.assertEqual(cfg.d_ff, 1024)
        self.assertEqual(cfg.max_seq_len, 256)
        self.assertEqual(cfg.mrl_dims, (64, 128, 256, 384))
        self.assertEqual(cfg.head_dim, 64)

        params = estimate_embed_param_count(cfg)
        est_bytes = estimate_embed_int8_bytes(cfg)
        self.assertGreater(params, 5_000_000)
        self.assertLess(est_bytes, MAX_EMBED_ONNX_BYTES)

        reloaded = EmbedConfig.from_dict(cfg.to_dict())
        self.assertEqual(reloaded, cfg)

        with self.assertRaises(ValueError):
            EmbedConfig(d_model=384, n_heads=5)
        with self.assertRaises(ValueError):
            EmbedConfig(mrl_dims=(128, 64))

    def test_normalizer_and_deterministic_tokenizer(self) -> None:
        from shobdo_embed import EmbedConfig, encode_batch_ids, encode_text_ids, normalize_embed_text

        self.assertEqual(normalize_embed_text("  \uFF24\uFF48\uFF41\uFF4B\uFF41\u200B  "), "dhaka")
        # Nukta decomposition + split vowel sign normalization
        self.assertEqual(normalize_embed_text("বা\u09a1\u09bcি  ক\u09c7\u09beথায়"), "বাড়ি কোথায়")

        cfg = EmbedConfig()
        ids1, mask1 = encode_text_ids("আমার সোনার বাংলা", cfg)
        ids2, mask2 = encode_text_ids("আমার সোনার বাংলা", cfg)
        self.assertEqual(ids1, ids2)
        self.assertEqual(mask1, mask2)
        self.assertEqual(len(ids1), cfg.max_seq_len)
        self.assertEqual(len(mask1), cfg.max_seq_len)
        self.assertEqual(ids1[0], cfg.bos_id)
        self.assertIn(cfg.eos_id, ids1)
        self.assertGreater(sum(mask1), 2)
        self.assertTrue(all(0 <= tid < cfg.vocab_size for tid in ids1))

        # Empty text and very long text truncation safety
        empty_ids, empty_mask = encode_text_ids("", cfg)
        self.assertEqual(empty_ids[:2], [cfg.bos_id, cfg.eos_id])
        self.assertEqual(sum(empty_mask), 2)

        long_text = " ".join(["বাংলাদেশ"] * 300)
        long_ids, long_mask = encode_text_ids(long_text, cfg, max_seq_len=64)
        self.assertEqual(len(long_ids), 64)
        self.assertEqual(len(long_mask), 64)
        self.assertEqual(long_ids[-1], cfg.eos_id)

        b_ids, b_mask = encode_batch_ids(["hi", "amar sonar bangla ami tomay bhalobashi"], cfg)
        self.assertEqual(len(b_ids), 2)
        self.assertEqual(len(b_ids[0]), len(b_ids[1]))
        self.assertLess(sum(b_mask[0]), sum(b_mask[1]))

    def test_mrl_truncation_cosine_binary_packing_and_hamming(self) -> None:
        from shobdo_embed import (
            cosine_similarity,
            hamming_distance,
            hamming_similarity,
            pack_binary_embedding,
            truncate_and_normalize,
        )

        raw = [float((i % 13) - 6) + 0.25 for i in range(384)]
        for dim in (64, 128, 256, 384):
            vec = truncate_and_normalize(raw, dim)
            self.assertEqual(len(vec), dim)
            l2 = math.sqrt(sum(x * x for x in vec))
            self.assertAlmostEqual(l2, 1.0, places=5)
            self.assertAlmostEqual(cosine_similarity(vec, vec), 1.0, places=5)
            self.assertAlmostEqual(cosine_similarity(vec, [-x for x in vec]), -1.0, places=5)

            bits = pack_binary_embedding(vec, dim=dim)
            self.assertIsInstance(bits, bytes)
            self.assertEqual(len(bits), dim // 8)
            self.assertEqual(hamming_distance(bits, bits), 0)
            self.assertAlmostEqual(hamming_similarity(bits, bits), 1.0, places=6)

            neg_bits = pack_binary_embedding([-x for x in vec], dim=dim)
            self.assertAlmostEqual(hamming_similarity(bits, neg_bits), 0.0, places=6)

            int_a = pack_binary_embedding(vec, dim=dim, as_int=True)
            int_b = pack_binary_embedding([-x for x in vec], dim=dim, as_int=True)
            self.assertIsInstance(int_a, int)
            self.assertAlmostEqual(hamming_similarity(int_a, int_a, n_bits=dim), 1.0, places=6)
            self.assertAlmostEqual(hamming_similarity(int_a, int_b, n_bits=dim), 0.0, places=6)

        # Exact zero vector remains safely normalized to zero without NaN
        zeros = truncate_and_normalize([0.0] * 128, 64)
        self.assertEqual(zeros, [0.0] * 64)
        self.assertEqual(cosine_similarity(zeros, zeros), 0.0)
        with self.assertRaises(ValueError):
            truncate_and_normalize([1.0, float("nan")] + [0.0] * 62, 64)

    def test_embed_onnx_fallback_and_mrl_prefix_consistency(self) -> None:
        from shobdo_embed import EmbedONNX, cosine_similarity, hamming_similarity, truncate_and_normalize

        with tempfile.TemporaryDirectory() as tmp:
            # Missing ONNX directory triggers fallback_mode=True cleanly
            eng = EmbedONNX(models_dir=tmp, threads=1)
            self.assertTrue(eng.fallback_mode)

            # Fail closed when fallback_mode=False and ONNX missing
            with self.assertRaises(FileNotFoundError):
                EmbedONNX(models_dir=tmp, fallback_mode=False)

        vec_384 = eng.encode("amar sonar bangla", dim=384)
        self.assertIsInstance(vec_384, list)
        self.assertEqual(len(vec_384), 384)

        for dim in (64, 128, 256, 384):
            vec_d = eng.encode("amar sonar bangla", dim=dim)
            expected_d = truncate_and_normalize(vec_384, dim)
            for a, b in zip(vec_d, expected_d):
                self.assertAlmostEqual(a, b, places=6)

            bits = eng.encode(["amar sonar bangla", "আমার সোনার বাংলা"], dim=dim, binary=True)
            self.assertEqual(len(bits), 2)
            self.assertEqual(len(bits[0]), dim // 8)
            self.assertGreater(hamming_similarity(bits[0], bits[1]), 0.5)

        # Cross-script Banglish <-> Bangla semantic alignment in fallback mode
        embs = eng.encode(
            [
                "amar sonar bangla ami tomay bhalobashi",
                "আমার সোনার বাংলা আমি তোমায় ভালোবাসি",
                "আজকে চট্টগ্রাম বন্দরে জাহাজ এসেছে",
            ],
            dim=384,
        )
        sim_pos = cosine_similarity(embs[0], embs[1])
        sim_neg = cosine_similarity(embs[0], embs[2])
        self.assertGreater(sim_pos, sim_neg)

        with self.assertRaises(ValueError):
            eng.encode("hello", dim=999)

    def test_rag_hybrid_bm25_dense_binary_rrf_and_persistence(self) -> None:
        from shobdo.rag import ShobdoRAGIndex
        from shobdo_embed import EmbedONNX

        embedder = EmbedONNX(fallback_mode=True)
        idx = ShobdoRAGIndex(embedder=embedder, dim=384)
        docs = [
            {"id": "d_syl", "text": "সিলেটের চা বাগান ও পাহাড় খুব সুন্দর।", "metadata": {"region": "sylhet"}},
            {"id": "d_dhk", "text": "আজকে ঢাকা শহরে প্রবল বৃষ্টি হচ্ছে এবং আবহাওয়া ঠান্ডা।", "metadata": {"region": "dhaka"}},
            {"id": "d_riv", "text": "বাংলাদেশের নদীগুলো কৃষি ও যোগাযোগের জন্য অপরিহার্য।", "metadata": {"region": "national"}},
            {"id": "d_sch", "text": "সকালে ছাত্রছাত্রীরা বই নিয়ে স্কুলে যায়।", "metadata": {"region": "edu"}},
        ]
        added = idx.add_documents(docs)
        self.assertEqual(added, ["d_syl", "d_dhk", "d_riv", "d_sch"])
        self.assertEqual(idx.count(), 4)

        # Hybrid search (Banglish query retrieving Bangla document)
        res_hyb = idx.search("sylhet cha bagan", top_k=2, dim=128, alpha=0.5, mode="hybrid")
        self.assertEqual(len(res_hyb), 2)
        self.assertEqual(res_hyb[0]["id"], "d_syl")
        self.assertEqual(res_hyb[0]["metadata"]["region"], "sylhet")

        # BM25 lexical Bangla search
        res_bm25 = idx.search("ঢাকায় বৃষ্টি আবহাওয়া", top_k=2, mode="bm25")
        self.assertEqual(res_bm25[0]["id"], "d_dhk")
        self.assertGreater(res_bm25[0]["bm25_score"], 0.0)

        # Dense + 1-bit binary shortlist search
        res_bin = idx.search("rivers of bangladesh", top_k=2, dim=256, mode="dense", use_binary_shortlist=True, shortlist_k=3)
        self.assertEqual(res_bin[0]["id"], "d_riv")

        # Pure binary mode
        res_b = idx.search("rain in dhaka", top_k=2, dim=64, mode="binary")
        self.assertEqual(len(res_b), 2)

        # Strict finite JSON check on metadata
        with self.assertRaises(ValueError):
            idx.add_documents({"id": "bad", "text": "test", "metadata": {"bad_val": float("nan")}})

        with tempfile.TemporaryDirectory() as tmp:
            json_p = Path(tmp) / "rag_index.json"
            db_p = Path(tmp) / "rag_index.sqlite"

            idx.save(json_p)
            raw_json = json.loads(json_p.read_text(encoding="utf-8"))
            json.dumps(raw_json, ensure_ascii=False, allow_nan=False)
            loaded_json = ShobdoRAGIndex.load(json_p, embedder=embedder)
            self.assertEqual(loaded_json.count(), 4)
            self.assertEqual(
                loaded_json.search("sylhet cha bagan", top_k=2, dim=128)[0]["id"],
                "d_syl",
            )

            idx.save(db_p)
            loaded_db = ShobdoRAGIndex(embedder=embedder)
            loaded_db.load(db_p)
            self.assertEqual(loaded_db.count(), 4)
            self.assertEqual(
                loaded_db.search("ঢাকায় বৃষ্টি আবহাওয়া", top_k=2, mode="bm25")[0]["id"],
                "d_dhk",
            )

    def test_onnx_export_gates_and_optional_live_export(self) -> None:
        from shobdo_embed import (
            MAX_EMBED_ONNX_BYTES,
            EmbedConfig,
            build_embed_meta_dict,
            validate_embed_export_ops,
        )

        cfg = EmbedConfig()
        ok = validate_embed_export_ops(["Gather", "DynamicQuantizeLinear", "MatMulInteger"], size_bytes=10_500_000)
        self.assertTrue(ok["ok"])
        with self.assertRaises(ValueError):
            validate_embed_export_ops(["ConvInteger", "MatMulInteger"], size_bytes=10_500_000)
        with self.assertRaises(ValueError):
            validate_embed_export_ops(["MatMulNBits", "MatMulInteger"], size_bytes=10_500_000)
        with self.assertRaises(ValueError):
            validate_embed_export_ops(["MatMulInteger"], size_bytes=MAX_EMBED_ONNX_BYTES)

        meta = build_embed_meta_dict(
            cfg,
            onnx_file="shobdo-embed-v1-int8.onnx",
            size_bytes=10_500_000,
            parity_max_err=1e-6,
        )
        json.dumps(meta, allow_nan=False)
        self.assertEqual(meta["license"], "Apache-2.0")

        if all(importlib.util.find_spec(m) is not None for m in ("torch", "onnx", "onnxruntime", "numpy")):
            from shobdo_embed import EmbedONNX, build_embed_model, count_parameters, estimate_embed_param_count, export_embed_onnx

            model = build_embed_model(cfg)
            self.assertEqual(count_parameters(model), estimate_embed_param_count(cfg))
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                res = export_embed_onnx(model, out_dir / "shobdo-embed-v1-int8.onnx")
                self.assertLess(res["size_bytes"], MAX_EMBED_ONNX_BYTES)
                self.assertEqual(res["conv_integer_nodes"], 0)
                self.assertEqual(res["matmul_nbits_nodes"], 0)
                self.assertLessEqual(res["parity_max_err"], 1e-4)
                rt = EmbedONNX(models_dir=out_dir, threads=1, fallback_mode=False)
                self.assertFalse(rt.fallback_mode)
                vecs = rt.encode(["আমার বাংলা", "amar bangla"], dim=128)
                self.assertEqual(len(vecs), 2)
                self.assertEqual(len(vecs[0]), 128)

    def test_provenance_blocking_and_autoresearch_embed_dry_run(self) -> None:
        from scripts.antileak_global import assert_registered_source
        from scripts.autoresearch_embed_v1 import (
            CLEAN_ROOM_CORPORA,
            is_clean_aksharantar_row,
            is_clean_subak_row,
            verify_embed_provenance,
        )

        prov = verify_embed_provenance(CLEAN_ROOM_CORPORA)
        self.assertTrue(prov["verified"])
        self.assertEqual(len(prov["entries"]), 6)

        for bad_source in (
            "openslr.org/53",
            "csebuetnlp/BanglaNMT",
            "unregistered/malicious-corpus",
        ):
            with self.assertRaises(ValueError):
                assert_registered_source(bad_source)

        self.assertFalse(is_clean_aksharantar_row({"source": "Dakshina"}))
        self.assertFalse(is_clean_aksharantar_row({"origin": "ai4bharat/samanantar"}))
        self.assertTrue(is_clean_aksharantar_row({"source": "Aksharantar-Crowd"}))
        self.assertFalse(is_clean_subak_row({"split": "youtube_12h"}))
        self.assertTrue(is_clean_subak_row({"split": "studio_clean"}))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "embed_dry"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "autoresearch_embed_v1.py"),
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                    "--preset",
                    "exp_embed_001_t4",
                    "--seed",
                    "42",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed = time.perf_counter() - t0
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertLess(elapsed, 5.0)

            json_p = out_dir / "embed_v1.json"
            meta_p = out_dir / "shobdo-embed-meta.json"
            bundle_p = out_dir / "embed_v1_bundle.tar.gz"
            self.assertTrue(json_p.is_file())
            self.assertTrue(meta_p.is_file())
            self.assertTrue(bundle_p.is_file())

            payload = json.loads(json_p.read_text(encoding="utf-8"))
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["experiment_id"], "EXP-EMBED-001")
            self.assertEqual(payload["leakage_violations"], 0)
            self.assertTrue(payload["embed_v1_gates"]["all_passed"])
            for dim_key in ("64d", "128d", "256d", "384d", "binary_384b"):
                self.assertIn(dim_key, payload["heldout_overall"])
            for track in ("cross_dialect", "banglish_to_bangla", "cross_lingual_bn_en"):
                self.assertIn(track, payload["heldout_tracks"])
            self.assertEqual(
                payload["baselines"]["intfloat/multilingual-e5-small"]["status"],
                "skipped_offline",
            )
            self.assertEqual(
                payload["baselines"]["sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]["status"],
                "skipped_offline",
            )

            with tarfile.open(bundle_p, "r:gz") as tf:
                names = set(tf.getnames())
                self.assertIn("embed_v1.json", names)
                self.assertIn("shobdo-embed-meta.json", names)


if __name__ == "__main__":
    unittest.main()
