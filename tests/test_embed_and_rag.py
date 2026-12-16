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
            "import sys, shobdo_embed, shobdo_embed.config, shobdo_embed.model, "
            "shobdo_embed.onnx_export, shobdo_embed.runtime, shobdo.rag\n"
            "loaded = sorted({'torch', 'numpy', 'onnx', 'onnxruntime', 'datasets'} & set(sys.modules))\n"
            "assert not loaded, f'Unexpected heavy imports: {loaded}'\nprint('CLEAN')\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual((proc.returncode, proc.stdout.strip()), (0, "CLEAN"), proc.stderr)

        for rel in ("shobdo_embed/__init__.py", "shobdo_embed/config.py", "shobdo_embed/model.py",
                    "shobdo_embed/onnx_export.py", "shobdo_embed/runtime.py", "shobdo/rag.py",
                    "scripts/autoresearch_embed_v1.py", "tests/test_embed_and_rag.py"):
            self.assertNotIn("\u2014", (REPO_ROOT / rel).read_text(encoding="utf-8"), rel)

    def test_embed_config_and_budget_estimates(self) -> None:
        from shobdo_embed import MAX_EMBED_ONNX_BYTES, EmbedConfig, estimate_embed_int8_bytes, estimate_embed_param_count

        cfg = EmbedConfig()
        self.assertEqual((MAX_EMBED_ONNX_BYTES, cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.d_ff,
                          cfg.max_seq_len, cfg.mrl_dims, cfg.head_dim),
                         (15_000_000, 8192, 384, 4, 6, 1024, 256, (64, 128, 256, 384), 64))
        self.assertGreater(estimate_embed_param_count(cfg), 5_000_000)
        self.assertLess(estimate_embed_int8_bytes(cfg), MAX_EMBED_ONNX_BYTES)
        self.assertEqual(EmbedConfig.from_dict(cfg.to_dict()), cfg)
        for kw in ({"d_model": 384, "n_heads": 5}, {"mrl_dims": (128, 64)}):
            with self.assertRaises(ValueError):
                EmbedConfig(**kw)

    def test_normalizer_and_deterministic_tokenizer(self) -> None:
        from shobdo_embed import EmbedConfig, encode_batch_ids, encode_text_ids, normalize_embed_text

        self.assertEqual((normalize_embed_text("  \uFF24\uFF48\uFF41\uFF4B\uFF41\u200B  "),
                          normalize_embed_text("বা\u09a1\u09bcি  ক\u09c7\u09beথায়")), ("dhaka", "বাড়ি কোথায়"))
        cfg = EmbedConfig()
        ids1, mask1 = encode_text_ids("আমার সোনার বাংলা", cfg)
        ids2, mask2 = encode_text_ids("আমার সোনার বাংলা", cfg)
        self.assertEqual((ids1, mask1, len(ids1), len(mask1), ids1[0]), (ids2, mask2, cfg.max_seq_len, cfg.max_seq_len, cfg.bos_id))
        self.assertTrue(cfg.eos_id in ids1 and sum(mask1) > 2 and all(0 <= tid < cfg.vocab_size for tid in ids1))

        e_ids, e_mask = encode_text_ids("", cfg)
        self.assertEqual((e_ids[:2], sum(e_mask)), ([cfg.bos_id, cfg.eos_id], 2))
        l_ids, l_mask = encode_text_ids(" ".join(["বাংলাদেশ"] * 300), cfg, max_seq_len=64)
        self.assertEqual((len(l_ids), len(l_mask), l_ids[-1]), (64, 64, cfg.eos_id))
        b_ids, b_mask = encode_batch_ids(["hi", "amar sonar bangla ami tomay bhalobashi"], cfg)
        self.assertEqual((len(b_ids), len(b_ids[0])), (2, len(b_ids[1])))
        self.assertLess(sum(b_mask[0]), sum(b_mask[1]))

    def test_mrl_truncation_cosine_binary_packing_and_hamming(self) -> None:
        from shobdo_embed import cosine_similarity, hamming_distance, hamming_similarity, pack_binary_embedding, truncate_and_normalize

        raw = [float((i % 13) - 6) + 0.25 for i in range(384)]
        for dim in (64, 128, 256, 384):
            vec = truncate_and_normalize(raw, dim)
            self.assertEqual(len(vec), dim)
            for a, b in ((math.sqrt(sum(x * x for x in vec)), 1.0), (cosine_similarity(vec, vec), 1.0),
                         (cosine_similarity(vec, [-x for x in vec]), -1.0)):
                self.assertAlmostEqual(a, b, places=5)
            bits = pack_binary_embedding(vec, dim=dim)
            neg_bits = pack_binary_embedding([-x for x in vec], dim=dim)
            self.assertEqual((isinstance(bits, bytes), len(bits), hamming_distance(bits, bits)), (True, dim // 8, 0))
            self.assertAlmostEqual(hamming_similarity(bits, bits), 1.0, places=6)
            self.assertAlmostEqual(hamming_similarity(bits, neg_bits), 0.0, places=6)
            ia, ib = pack_binary_embedding(vec, dim=dim, as_int=True), pack_binary_embedding([-x for x in vec], dim=dim, as_int=True)
            self.assertIsInstance(ia, int)
            self.assertAlmostEqual(hamming_similarity(ia, ia, n_bits=dim), 1.0, places=6)
            self.assertAlmostEqual(hamming_similarity(ia, ib, n_bits=dim), 0.0, places=6)

        zeros = truncate_and_normalize([0.0] * 128, 64)
        self.assertEqual((zeros, cosine_similarity(zeros, zeros)), ([0.0] * 64, 0.0))
        with self.assertRaises(ValueError):
            truncate_and_normalize([1.0, float("nan")] + [0.0] * 62, 64)

    def test_embed_onnx_fallback_and_mrl_prefix_consistency(self) -> None:
        from shobdo_embed import EmbedONNX, cosine_similarity, hamming_similarity, truncate_and_normalize

        with tempfile.TemporaryDirectory() as tmp:
            eng = EmbedONNX(models_dir=tmp, threads=1)
            self.assertTrue(eng.fallback_mode)
            with self.assertRaises(FileNotFoundError):
                EmbedONNX(models_dir=tmp, fallback_mode=False)

        vec_384 = eng.encode("amar sonar bangla", dim=384)
        self.assertEqual((isinstance(vec_384, list), len(vec_384)), (True, 384))
        for dim in (64, 128, 256, 384):
            for a, b in zip(eng.encode("amar sonar bangla", dim=dim), truncate_and_normalize(vec_384, dim)):
                self.assertAlmostEqual(a, b, places=6)
            bits = eng.encode(["amar sonar bangla", "আমার সোনার বাংলা"], dim=dim, binary=True)
            self.assertEqual((len(bits), len(bits[0])), (2, dim // 8))
            self.assertGreater(hamming_similarity(bits[0], bits[1]), 0.5)

        embs = eng.encode(["amar sonar bangla ami tomay bhalobashi", "আমার সোনার বাংলা আমি তোমায় ভালোবাসি", "আজকে চট্টগ্রাম বন্দরে জাহাজ এসেছে"], dim=384)
        self.assertGreater(cosine_similarity(embs[0], embs[1]), cosine_similarity(embs[0], embs[2]))
        with self.assertRaises(ValueError):
            eng.encode("hello", dim=999)

    def test_rag_hybrid_bm25_dense_binary_rrf_and_persistence(self) -> None:
        from shobdo.rag import ShobdoRAGIndex
        from shobdo_embed import EmbedONNX

        embedder = EmbedONNX(fallback_mode=True)
        idx = ShobdoRAGIndex(embedder=embedder, dim=384)
        added = idx.add_documents([
            {"id": "d_syl", "text": "সিলেটের চা বাগান ও পাহাড় খুব সুন্দর।", "metadata": {"region": "sylhet"}},
            {"id": "d_dhk", "text": "আজকে ঢাকা শহরে প্রবল বৃষ্টি হচ্ছে এবং আবহাওয়া ঠান্ডা।", "metadata": {"region": "dhaka"}},
            {"id": "d_riv", "text": "বাংলাদেশের নদীগুলো কৃষি ও যোগাযোগের জন্য অপরিহার্য।", "metadata": {"region": "national"}},
            {"id": "d_sch", "text": "সকালে ছাত্রছাত্রীরা বই নিয়ে স্কুলে যায়।", "metadata": {"region": "edu"}},
        ])
        self.assertEqual((added, idx.count()), (["d_syl", "d_dhk", "d_riv", "d_sch"], 4))

        res_h = idx.search("sylhet cha bagan", top_k=2, dim=128, alpha=0.5, mode="hybrid")
        res_bm = idx.search("ঢাকায় বৃষ্টি আবহাওয়া", top_k=2, mode="bm25")
        self.assertEqual((len(res_h), res_h[0]["id"], res_h[0]["metadata"]["region"], res_bm[0]["id"]),
                         (2, "d_syl", "sylhet", "d_dhk"))
        self.assertGreater(res_bm[0]["bm25_score"], 0.0)
        self.assertEqual(idx.search("rivers of bangladesh", top_k=2, dim=256, mode="dense", use_binary_shortlist=True, shortlist_k=3)[0]["id"], "d_riv")
        self.assertEqual(len(idx.search("rain in dhaka", top_k=2, dim=64, mode="binary")), 2)
        with self.assertRaises(ValueError):
            idx.add_documents({"id": "bad", "text": "test", "metadata": {"bad_val": float("nan")}})

        with tempfile.TemporaryDirectory() as tmp:
            json_p, db_p = Path(tmp) / "rag_index.json", Path(tmp) / "rag_index.sqlite"
            idx.save(json_p)
            json.dumps(json.loads(json_p.read_text(encoding="utf-8")), ensure_ascii=False, allow_nan=False)
            lj = ShobdoRAGIndex.load(json_p, embedder=embedder)
            self.assertEqual((lj.count(), lj.search("sylhet cha bagan", top_k=2, dim=128)[0]["id"]), (4, "d_syl"))

            idx.save(db_p)
            ldb = ShobdoRAGIndex(embedder=embedder)
            ldb.load(db_p)
            self.assertEqual((ldb.count(), ldb.search("ঢাকায় বৃষ্টি আবহাওয়া", top_k=2, mode="bm25")[0]["id"]), (4, "d_dhk"))

    def test_onnx_export_gates_and_optional_live_export(self) -> None:
        from shobdo_embed import MAX_EMBED_ONNX_BYTES, EmbedConfig, build_embed_meta_dict, validate_embed_export_ops

        cfg = EmbedConfig()
        self.assertTrue(validate_embed_export_ops(["Gather", "DynamicQuantizeLinear", "MatMulInteger"], size_bytes=10_500_000)["ok"])
        for ops, sz in ((["ConvInteger", "MatMulInteger"], 10_500_000), (["MatMulNBits", "MatMulInteger"], 10_500_000), (["MatMulInteger"], MAX_EMBED_ONNX_BYTES)):
            with self.assertRaises(ValueError):
                validate_embed_export_ops(ops, size_bytes=sz)

        meta = build_embed_meta_dict(cfg, onnx_file="shobdo-embed-v1-int8.onnx", size_bytes=10_500_000, parity_max_err=1e-6)
        json.dumps(meta, allow_nan=False)
        self.assertEqual(meta["license"], "Apache-2.0")

        if all(importlib.util.find_spec(m) is not None for m in ("torch", "onnx", "onnxruntime", "numpy")):
            from shobdo_embed import EmbedONNX, build_embed_model, count_parameters, estimate_embed_param_count, export_embed_onnx
            model = build_embed_model(cfg)
            self.assertEqual(count_parameters(model), estimate_embed_param_count(cfg))
            with tempfile.TemporaryDirectory() as tmp:
                res = export_embed_onnx(model, Path(tmp) / "shobdo-embed-v1-int8.onnx")
                self.assertEqual((res["conv_integer_nodes"], res["matmul_nbits_nodes"]), (0, 0))
                self.assertTrue(res["size_bytes"] < MAX_EMBED_ONNX_BYTES and res["parity_max_err"] <= 1e-4)
                rt = EmbedONNX(models_dir=Path(tmp), threads=1, fallback_mode=False)
                vecs = rt.encode(["আমার বাংলা", "amar bangla"], dim=128)
                self.assertEqual((rt.fallback_mode, len(vecs), len(vecs[0])), (False, 2, 128))

    def test_provenance_blocking_and_autoresearch_embed_dry_run(self) -> None:
        from scripts.antileak_global import assert_registered_source
        from scripts.autoresearch_embed_v1 import CLEAN_ROOM_CORPORA, is_clean_aksharantar_row, is_clean_subak_row, verify_embed_provenance

        prov = verify_embed_provenance(CLEAN_ROOM_CORPORA)
        self.assertEqual((prov["verified"], len(prov["entries"])), (True, 6))
        for bad in ("openslr.org/53", "csebuetnlp/BanglaNMT", "unregistered/malicious-corpus"):
            with self.assertRaises(ValueError):
                assert_registered_source(bad)
        self.assertEqual((is_clean_aksharantar_row({"source": "Dakshina"}), is_clean_aksharantar_row({"origin": "ai4bharat/samanantar"}),
                          is_clean_aksharantar_row({"source": "Aksharantar-Crowd"}), is_clean_subak_row({"split": "youtube_12h"}),
                          is_clean_subak_row({"split": "studio_clean"})), (False, False, True, False, True))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "embed_dry"
            t0 = time.perf_counter()
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_embed_v1.py"),
                                   "--dry-run", "--out-dir", str(out_dir), "--preset", "exp_embed_001_t4", "--seed", "42"],
                                  cwd=REPO_ROOT, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertLess(time.perf_counter() - t0, 5.0)
            json_p, meta_p, bundle_p = out_dir / "embed_v1.json", out_dir / "shobdo-embed-meta.json", out_dir / "embed_v1_bundle.tar.gz"
            self.assertTrue(json_p.is_file() and meta_p.is_file() and bundle_p.is_file())
            payload = json.loads(json_p.read_text(encoding="utf-8"))
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
            self.assertEqual((payload["dry_run"], payload["experiment_id"], payload["leakage_violations"],
                              payload["embed_v1_gates"]["all_passed"],
                              payload["baselines"]["intfloat/multilingual-e5-small"]["status"],
                              payload["baselines"]["sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]["status"]),
                             (True, "EXP-EMBED-001", 0, True, "skipped_offline", "skipped_offline"))
            for dk in ("64d", "128d", "256d", "384d", "binary_384b"):
                self.assertIn(dk, payload["heldout_overall"])
            for tr in ("cross_dialect", "banglish_to_bangla", "cross_lingual_bn_en"):
                self.assertIn(tr, payload["heldout_tracks"])
            with tarfile.open(bundle_p, "r:gz") as tf:
                self.assertTrue({"embed_v1.json", "shobdo-embed-meta.json"}.issubset(set(tf.getnames())))


if __name__ == "__main__":
    unittest.main()
