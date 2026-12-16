"""Comprehensive unit, JS parity, ONNX gate, and AutoResearch tests for Shobdo Rank v1.0.

License: Apache-2.0
"""

from __future__ import annotations

import ast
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

from tests._helpers import run_node_check, run_node_json  # noqa: E402

OWNED_FILES: tuple[str, ...] = (
    "shobdo_rank/__init__.py",
    "shobdo_rank/config.py",
    "shobdo_rank/model.py",
    "shobdo_rank/onnx_export.py",
    "shobdo_rank/runtime.py",
    "scripts/autoresearch_rank_v1.py",
    "web/src/onnx_rank.js",
    "tests/test_rank_v1.py",
)


class TestRankV1(unittest.TestCase):
    def test_zero_top_level_heavy_dependencies_and_clean_hygiene(self) -> None:
        probe = (
            "import sys, shobdo_rank, shobdo_rank.config, shobdo_rank.model, "
            "shobdo_rank.onnx_export, shobdo_rank.runtime, scripts.autoresearch_rank_v1\n"
            "loaded = sorted({'torch', 'numpy', 'onnx', 'onnxruntime', 'scipy', 'datasets'} & set(sys.modules))\n"
            "assert not loaded, f'Unexpected heavy imports: {loaded}'\n"
            "print('CLEAN')\n"
        )
        proc = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        self.assertEqual((proc.returncode, proc.stdout.strip()), (0, "CLEAN"), proc.stderr)

        for rel in OWNED_FILES:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"Em-dash detected in {rel}")
            if rel.endswith(".py"):
                tree = ast.parse(txt, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                        if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                            kw_names = {kw.arg for kw in node.keywords}
                            self.assertIn("weights_only", kw_names, f"torch.load without weights_only in {rel}:{node.lineno}")

        js_path = REPO_ROOT / "web" / "src" / "onnx_rank.js"
        js_src = js_path.read_text(encoding="utf-8")
        for forbidden in ("innerHTML", "outerHTML", "eval(", "new Function", "window.", "document."):
            self.assertNotIn(forbidden, js_src, f"Forbidden JS pattern {forbidden!r} in onnx_rank.js")
        chk = run_node_check(js_path)
        self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_rank_config_and_budget_estimates(self) -> None:
        from shobdo_rank import (
            MAX_RANK_ONNX_BYTES,
            MAX_RANK_PARITY_ERR,
            RankConfig,
            estimate_rank_int8_bytes,
            estimate_rank_param_count,
        )

        cfg = RankConfig()
        self.assertEqual(
            (
                MAX_RANK_ONNX_BYTES,
                MAX_RANK_PARITY_ERR,
                cfg.max_len,
                cfg.byte_vocab,
                cfg.ngram_buckets,
                cfg.type_vocab,
                cfg.d_model,
                cfg.n_heads,
                cfg.num_layers,
                cfg.d_ff,
                cfg.dropout,
                cfg.head_dim,
            ),
            (6_000_000, 1e-4, 256, 260, 8192, 2, 256, 4, 4, 768, 0.1, 64),
        )
        est_params = estimate_rank_param_count(cfg)
        self.assertTrue(3_000_000 <= est_params <= 3_500_000, f"Unexpected param count {est_params}")
        est_bytes = estimate_rank_int8_bytes(cfg)
        self.assertLess(est_bytes, MAX_RANK_ONNX_BYTES)
        self.assertEqual(RankConfig.from_dict(cfg.to_dict()), cfg)
        for bad_kw in ({"d_model": 256, "n_heads": 5}, {"byte_vocab": 100}, {"d_ff": 128}, {"max_len": 4}):
            with self.assertRaises(ValueError):
                RankConfig(**bad_kw)

    def test_encode_rank_pair_and_batch_invariants(self) -> None:
        from shobdo_rank import CLS_ID, PAD_ID, SEP_ID, RankConfig, encode_rank_batch, encode_rank_pair, fnv1a_32_bytes

        cfg = RankConfig()
        self.assertEqual(fnv1a_32_bytes(b"dhaka"), fnv1a_32_bytes(b"dhaka"))
        self.assertNotEqual(fnv1a_32_bytes(b"dhaka"), fnv1a_32_bytes(b"sylhet"))

        nfd = encode_rank_pair("বা\u09a1\u09bcি কোথায়", "ঢা\u0995া শহরে")
        nfc = encode_rank_pair("বাড়ি কোথায়", "ঢাকা শহরে")
        self.assertEqual(nfd, nfc)

        bids, gids, sids, mask = encode_rank_pair("abc", "xy", cfg, pad_to_max=True)
        self.assertEqual((len(bids), len(gids), len(sids), len(mask)), (cfg.max_len,) * 4)
        self.assertEqual(bids[:8], [CLS_ID, 4 + ord("a"), 4 + ord("b"), 4 + ord("c"), SEP_ID, 4 + ord("x"), 4 + ord("y"), SEP_ID])
        self.assertEqual(sids[:8], [0, 0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(mask[:9], [1, 1, 1, 1, 1, 1, 1, 1, 0])
        self.assertTrue(all(x == PAD_ID for x in bids[8:]))
        self.assertTrue(all(0 <= g < cfg.ngram_buckets for g in gids))

        # Long query truncation leaves remaining budget for short doc, and dual overflow fills max_len
        long_q = "বাংলাদেশ " * 40
        lb, _, ls, lm = encode_rank_pair(long_q, "সিলেট", cfg, pad_to_max=True)
        d_len = len("সিলেট".encode("utf-8"))
        q_cap = cfg.max_len // 2 - 2
        expected_active = 1 + q_cap + 1 + d_len + 1
        self.assertEqual((len(lb), sum(lm), lb[0], lb[q_cap + 1], lb[expected_active - 1]), (cfg.max_len, expected_active, CLS_ID, SEP_ID, SEP_ID))
        self.assertEqual((ls[q_cap + 1], ls[q_cap + 2], ls[expected_active - 1], lm[expected_active]), (0, 1, 1, 0))

        fb, _, fs, fm = encode_rank_pair(long_q, "সিলেট " * 60, cfg, pad_to_max=True)
        self.assertEqual((len(fb), sum(fm), fb[0], fb[-1], fs[-1]), (cfg.max_len, cfg.max_len, CLS_ID, SEP_ID, 1))

        # Empty and batch encoding
        self.assertEqual(encode_rank_batch([], cfg), ([], [], [], []))
        bb, bg, bs, bm = encode_rank_batch([("hi", "ok"), ("amar bangla", "আমার বাংলা")], cfg, pad_to_max=False)
        self.assertEqual(len(bb), 2)
        self.assertEqual(len(bb[0]), len(bb[1]))
        self.assertLess(sum(bm[0]), sum(bm[1]))
        self.assertTrue(all(len(row) == len(bb[0]) for row in (bg[0], bs[0], bm[0])))

    def test_python_js_bit_exact_parity_and_mock_engine(self) -> None:
        from shobdo_rank import RankConfig, encode_rank_batch, encode_rank_pair, sigmoid

        cfg = RankConfig()
        small_cfg = RankConfig(max_len=32, ngram_buckets=512)
        cases = [
            ("empty", "", "", False),
            ("nfd_nfc", "বা\u09a1\u09bcি কোথায়", "ঢা\u0995ায় বৃষ্টি হ\u09dfেছে", False),
            ("banglish", "amar sonar bangla", "আমার সোনার বাংলা আমি তোমায় ভালোবাসি", False),
            ("emoji_sym", "🌟 ঢাকা + Dhaka 123!", "বাংলাদেশ @ 2026 #test", False),
            ("long_q", "বাংলাদেশ " * 30, "ঢাকা", False),
            ("long_d", "sylhet", "সিলেট শহরের চা বাগান " * 25, False),
            ("custom_cfg", "কিতা কররা", "আপনি কি করছেন আজকে এখানে", True),
        ]
        py_pairs = {}
        for name, q, d, use_small in cases:
            c = small_cfg if use_small else cfg
            b_p, g_p, s_p, m_p = encode_rank_pair(q, d, c, pad_to_max=True)
            b_u, g_u, s_u, m_u = encode_rank_pair(q, d, c, pad_to_max=False)
            py_pairs[name] = {
                "padded": {"byteIds": b_p, "ngramIds": g_p, "segmentIds": s_p, "attentionMask": m_p, "seqLen": len(b_p)},
                "unpadded": {"byteIds": b_u, "ngramIds": g_u, "segmentIds": s_u, "attentionMask": m_u, "seqLen": len(b_u)},
            }
        batch_in = [(q, d) for _, q, d, use_small in cases if not use_small]
        bb, bg, bs, bm = encode_rank_batch(batch_in, cfg, pad_to_max=False)
        py_batch = {"byteIds": bb, "ngramIds": bg, "segmentIds": bs, "attentionMask": bm, "seqLen": len(bb[0])}

        js = r"""
import fs from 'node:fs';
import { RankONNXEngine, encodeRankBatch, encodeRankPair, sigmoid } from './web/src/onnx_rank.js';

class MockTensor {
  constructor(type, data, dims) {
    this.type = type;
    this.data = data;
    this.dims = dims;
  }
}

const { cases, batchIn, smallCfg } = JSON.parse(fs.readFileSync(0, 'utf8'));
const jsPairs = {};
for (const c of cases) {
  const cfg = c.useSmall ? smallCfg : {};
  jsPairs[c.name] = {
    padded: encodeRankPair(c.q, c.d, cfg, { padToMax: true }),
    unpadded: encodeRankPair(c.q, c.d, cfg, { padToMax: false }),
  };
}
const jsBatch = encodeRankBatch(batchIn, {}, { padToMax: false });

let capturedInputs = null;
const mockOrt = { Tensor: MockTensor };
const mockSession = {
  run: async (feeds) => {
    capturedInputs = Object.keys(feeds).sort();
    const b = feeds.byte_ids.dims[0];
    const seqLen = feeds.byte_ids.dims[1];
    const score = new Float32Array(b);
    const clsRepr = new Float32Array(b * 256);
    for (let i = 0; i < b; i++) {
      let s = 0;
      for (let j = 0; j < seqLen; j++) {
        if (feeds.attention_mask.data[i * seqLen + j] > 0n) s += 1;
      }
      score[i] = (i === 1 ? 3.5 : 0.25 * i - 0.5) + s * 0.001;
      clsRepr[i * 256] = score[i];
    }
    return {
      score: new MockTensor('float32', score, [b]),
      cls_repr: new MockTensor('float32', clsRepr, [b, 256]),
    };
  },
};

const eng = new RankONNXEngine(mockOrt, mockSession, {});
const scores = await eng.scorePairs([['q', 'd0'], ['q', 'd1'], ['q', 'd2']]);
const reranked = await eng.rerank('q', ['d0', 'd1', 'd2'], 2);
console.log(JSON.stringify({
  jsPairs,
  jsBatch,
  capturedInputs,
  scores,
  reranked,
  sig0: sigmoid(0.0),
  sigPos: sigmoid(3.5),
}));
"""
        out = run_node_json(
            js,
            {
                "cases": [{"name": n, "q": q, "d": d, "useSmall": us} for n, q, d, us in cases],
                "batchIn": batch_in,
                "smallCfg": small_cfg.to_dict(),
            },
        )
        for name, _, _, _ in cases:
            self.assertEqual(out["jsPairs"][name], py_pairs[name], f"Python<->JS mismatch on case {name}")
        self.assertEqual(out["jsBatch"], py_batch)
        self.assertEqual(out["capturedInputs"], ["attention_mask", "byte_ids", "ngram_ids", "segment_ids"])
        self.assertEqual(len(out["scores"]), 3)
        self.assertEqual(out["reranked"][0]["index"], 1)
        self.assertEqual(len(out["reranked"]), 2)
        self.assertAlmostEqual(out["sig0"], sigmoid(0.0), places=7)
        self.assertAlmostEqual(out["sigPos"], sigmoid(3.5), places=6)

    def test_rank_onnx_fallback_and_runtime_session(self) -> None:
        from shobdo_rank import RankConfig, RankONNX, build_rank_meta_dict

        with tempfile.TemporaryDirectory() as tmp:
            eng = RankONNX(tmp, threads=1)
            self.assertTrue(eng.fallback_mode)
            with self.assertRaises(FileNotFoundError):
                RankONNX(tmp, fallback_mode=False)

        self.assertEqual(eng.score_pairs([]), [])
        self.assertEqual(eng.rerank("query", []), [])

        docs = [
            "চট্টগ্রাম বন্দরে নতুন জাহাজ এসেছে।",
            "আমার সোনার বাংলা আমি তোমায় ভালোবাসি",
            "আজকে ঢাকা বিশ্ববিদ্যালয়ে বিজ্ঞান মেলা।",
        ]
        res_bl = eng.rerank("amar sonar bangla ami tomay bhalobashi", docs, top_k=2)
        self.assertEqual(len(res_bl), 2)
        self.assertEqual(res_bl[0]["index"], 1)
        self.assertTrue(0.0 <= res_bl[0]["prob"] <= 1.0)
        self.assertGreaterEqual(res_bl[0]["score"], res_bl[1]["score"])

        res_en = eng.rerank("beautiful rivers of bangladesh", ["ঢাকায় আজ বৃষ্টি", "বাংলাদেশের সুন্দর নদীগুলো"], top_k=2)
        self.assertEqual(res_en[0]["index"], 1)

        if all(importlib.util.find_spec(m) is not None for m in ("onnx", "onnxruntime", "numpy")):
            import onnx
            from onnx import TensorProto, helper
            from scripts._train_core import write_strict_json

            cfg = RankConfig()
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                onnx_p = tmp_dir / "shobdo-rank-v1-int8.onnx"
                meta_p = tmp_dir / "shobdo-rank-meta.json"
                w_proj = [0.001 if i == j else 0.0 for i in range(1) for j in range(cfg.d_model)]
                graph = helper.make_graph(
                    nodes=[
                        helper.make_node("Cast", ["attention_mask"], ["mask_f"], to=TensorProto.FLOAT),
                        helper.make_node("ReduceSum", ["mask_f", "axes_1"], ["tok_sum"], keepdims=1),
                        helper.make_node("Mul", ["tok_sum", "scale_c"], ["cls_vec"]),
                        helper.make_node("Mul", ["cls_vec", "cls_expand"], ["cls_repr"]),
                        helper.make_node("ReduceSum", ["cls_repr", "axes_1"], ["raw_sum"], keepdims=0),
                        helper.make_node("Mul", ["raw_sum", "score_scale"], ["score"]),
                    ],
                    name="synthetic_rank_graph",
                    inputs=[
                        helper.make_tensor_value_info("byte_ids", TensorProto.INT64, ["batch_size", "seq_len"]),
                        helper.make_tensor_value_info("ngram_ids", TensorProto.INT64, ["batch_size", "seq_len"]),
                        helper.make_tensor_value_info("segment_ids", TensorProto.INT64, ["batch_size", "seq_len"]),
                        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch_size", "seq_len"]),
                    ],
                    outputs=[
                        helper.make_tensor_value_info("score", TensorProto.FLOAT, ["batch_size"]),
                        helper.make_tensor_value_info("cls_repr", TensorProto.FLOAT, ["batch_size", cfg.d_model]),
                    ],
                    initializer=[
                        helper.make_tensor("axes_1", TensorProto.INT64, [1], [1]),
                        helper.make_tensor("scale_c", TensorProto.FLOAT, [1, 1], [0.01]),
                        helper.make_tensor("cls_expand", TensorProto.FLOAT, [1, cfg.d_model], [1.0 / cfg.d_model] * cfg.d_model),
                        helper.make_tensor("score_scale", TensorProto.FLOAT, [1], [1.0 + sum(w_proj) * 0.0]),
                    ],
                )
                model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
                onnx.checker.check_model(model_proto)
                onnx.save(model_proto, str(onnx_p))
                write_strict_json(
                    meta_p,
                    build_rank_meta_dict(
                        cfg,
                        onnx_file=onnx_p.name,
                        size_bytes=onnx_p.stat().st_size,
                        parity_max_err=0.0,
                    ),
                )
                rt = RankONNX(tmp_dir, threads=1, fallback_mode=False)
                self.assertFalse(rt.fallback_mode)
                scores, reprs = rt.score_pairs_with_repr([("q", "short"), ("q", "much longer document text here")])
                self.assertEqual((len(scores), len(reprs), len(reprs[0])), (2, 2, cfg.d_model))
                self.assertGreater(scores[1], scores[0])
                ranked = rt.rerank("q", ["short", "much longer document text here"], top_k=2)
                self.assertEqual(ranked[0]["index"], 1)

    def test_onnx_export_gates_and_optional_torch_export(self) -> None:
        from shobdo_rank import MAX_RANK_ONNX_BYTES, RankConfig, build_rank_meta_dict, validate_rank_export_ops

        cfg = RankConfig()
        self.assertTrue(validate_rank_export_ops(["Gather", "DynamicQuantizeLinear", "MatMulInteger"], size_bytes=5_120_000)["ok"])
        for ops, sz in (
            (["ConvInteger", "MatMulInteger"], 5_120_000),
            (["MatMulNBits", "MatMulInteger"], 5_120_000),
            (["MatMulInteger"], MAX_RANK_ONNX_BYTES),
        ):
            with self.assertRaises(ValueError):
                validate_rank_export_ops(ops, size_bytes=sz)

        meta = build_rank_meta_dict(cfg, onnx_file="shobdo-rank-v1-int8.onnx", size_bytes=5_120_000, parity_max_err=1e-6)
        json.dumps(meta, allow_nan=False)
        self.assertEqual((meta["license"], meta["version"], meta["experiment_id"]), ("Apache-2.0", "1.0", "EXP-RANK-001"))
        with self.assertRaises(ValueError):
            build_rank_meta_dict(cfg, onnx_file="shobdo-rank-v1-int8.onnx", size_bytes=5_120_000, parity_max_err=float("nan"))

        if all(importlib.util.find_spec(m) is not None for m in ("torch", "onnx", "onnxruntime", "numpy")):
            from shobdo_rank import RankONNX, build_rank_model, count_parameters, estimate_rank_param_count, export_rank_onnx

            model = build_rank_model(cfg)
            self.assertEqual(count_parameters(model), estimate_rank_param_count(cfg))
            with tempfile.TemporaryDirectory() as tmp:
                res = export_rank_onnx(model, Path(tmp) / "shobdo-rank-v1-int8.onnx")
                self.assertEqual((res["conv_integer_nodes"], res["matmul_nbits_nodes"]), (0, 0))
                self.assertTrue(res["size_bytes"] < MAX_RANK_ONNX_BYTES and res["parity_max_err"] <= 1e-4)
                rt = RankONNX(Path(tmp), threads=1, fallback_mode=False)
                ranked = rt.rerank("amar bangla", ["আমার বাংলা", "unrelated text"], top_k=2)
                self.assertEqual((rt.fallback_mode, len(ranked)), (False, 2))

    def test_provenance_and_autoresearch_rank_dry_run(self) -> None:
        from scripts.antileak_global import assert_registered_source
        from scripts.autoresearch_rank_v1 import CLEAN_ROOM_CORPORA, verify_rank_provenance

        prov = verify_rank_provenance(CLEAN_ROOM_CORPORA)
        self.assertEqual((prov["verified"], len(prov["entries"])), (True, 4))
        with self.assertRaises(ValueError):
            assert_registered_source("unregistered/malicious-rank-corpus")

        prov_proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "verify_provenance.py")],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(prov_proc.returncode, 0, prov_proc.stderr + prov_proc.stdout)
        self.assertIn("0 violations", prov_proc.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rank_dry"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "autoresearch_rank_v1.py"),
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                    "--seed",
                    "42",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertLess(time.perf_counter() - t0, 10.0)
            json_p = out_dir / "rank_v1.json"
            meta_p = out_dir / "shobdo-rank-meta.json"
            bundle_p = out_dir / "rank_v1_bundle.tar.gz"
            self.assertTrue(json_p.is_file() and meta_p.is_file() and bundle_p.is_file())
            payload = json.loads(json_p.read_text(encoding="utf-8"))
            json.dumps(payload, ensure_ascii=False, allow_nan=False)
            self.assertEqual(
                (
                    payload["dry_run"],
                    payload["experiment_id"],
                    payload["leakage_violations"],
                    payload["rank_v1_gates"]["all_passed"],
                ),
                (True, "EXP-RANK-001", 0, True),
            )
            for tr in ("cross_dialect", "banglish_to_bangla", "cross_lingual_bn_en"):
                self.assertIn(tr, payload["heldout_tracks"])
                self.assertIn("stage2_rank_mrr10", payload["heldout_tracks"][tr])
            boot = payload["paired_bootstrap_stage2_vs_stage1"]
            self.assertTrue(math.isfinite(float(boot["p_value"])))
            with tarfile.open(bundle_p, "r:gz") as tf:
                self.assertTrue({"rank_v1.json", "shobdo-rank-meta.json"}.issubset(set(tf.getnames())))


if __name__ == "__main__":
    unittest.main()
