"""Tests for Modality #11 Shobdo Vibe v1.0, JS parity, ONNX gates, and EXP-VIBE-001 AutoResearch."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import EM_DASH, REPO_ROOT, run_node_check, run_node_json, strict_json_loads

VIBE_FILES = (
    "shobdo_vibe/__init__.py",
    "shobdo_vibe/config.py",
    "shobdo_vibe/model.py",
    "shobdo_vibe/onnx_export.py",
    "shobdo_vibe/runtime.py",
    "scripts/autoresearch_vibe_v1.py",
    "web/src/onnx_vibe.js",
    "tests/test_vibe_v1.py",
)


class TestVibeZeroDepAndHygiene(unittest.TestCase):
    def test_zero_top_level_heavy_deps_in_fresh_python(self) -> None:
        code = (
            "import sys, shobdo_vibe, scripts.autoresearch_vibe_v1; "
            "heavy = {'torch', 'numpy', 'onnx', 'onnxruntime', 'scipy', 'datasets', 'huggingface_hub'}; "
            "bad = sorted(m for m in sys.modules if m.split('.', 1)[0] in heavy); "
            "assert not bad, f'Heavy deps imported at top-level: {bad}'; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_no_em_dash_csp_hygiene_and_provenance(self) -> None:
        for rel in VIBE_FILES:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file(), f"Missing expected file: {rel}")
            raw = p.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, raw, f"Forbidden em-dash found in {rel}")
            if rel.endswith(".py") and "torch.load(" in raw:
                self.assertIn("weights_only=True", raw, f"torch.load without weights_only=True in {rel}")

        js_path = REPO_ROOT / "web" / "src" / "onnx_vibe.js"
        js_src = js_path.read_text(encoding="utf-8")
        for forbidden in ("innerHTML", "eval(", "new Function", "window.", "document."):
            self.assertNotIn(forbidden, js_src, f"CSP/Worker violation {forbidden!r} in onnx_vibe.js")
        chk = run_node_check(js_path)
        self.assertEqual(chk.returncode, 0, chk.stderr + chk.stdout)

        from scripts.verify_provenance import verify_registry_and_ast

        prov = verify_registry_and_ast(REPO_ROOT)
        self.assertEqual(prov["violations"], [], f"Provenance violations: {prov['violations']}")


class TestVibeConfigAndEncodingParity(unittest.TestCase):
    def test_config_budgets_and_validation(self) -> None:
        from shobdo_vibe import (
            EMOTION_LABELS,
            MAX_VIBE_ONNX_BYTES,
            MAX_VIBE_PARITY_ERR,
            REGISTER_LABELS,
            SENTIMENT_LABELS,
            VibeConfig,
            encode_vibe_text,
            estimate_vibe_int8_bytes,
            estimate_vibe_param_count,
        )

        self.assertEqual(SENTIMENT_LABELS, ("negative", "neutral", "positive"))
        self.assertEqual(
            EMOTION_LABELS,
            ("neutral", "joy", "anger", "sadness", "fear", "surprise", "disgust"),
        )
        self.assertEqual(REGISTER_LABELS, ("cholit", "sadhu", "banglish", "regional_dialect"))
        self.assertEqual(MAX_VIBE_ONNX_BYTES, 4_000_000)
        self.assertEqual(MAX_VIBE_PARITY_ERR, 1e-4)

        cfg = VibeConfig()
        self.assertEqual((cfg.max_len, cfg.byte_vocab, cfg.ngram_buckets), (192, 260, 8192))
        self.assertEqual((cfg.d_model, cfg.n_heads, cfg.num_layers, cfg.d_ff), (192, 4, 4, 512))
        self.assertAlmostEqual(cfg.dropout, 0.1)

        p_cnt = estimate_vibe_param_count(cfg)
        b_est = estimate_vibe_int8_bytes(cfg)
        self.assertTrue(1_500_000 <= p_cnt <= 2_200_000, f"Unexpected param count {p_cnt}")
        self.assertLess(b_est, MAX_VIBE_ONNX_BYTES)

        with self.assertRaises(ValueError):
            VibeConfig(d_model=190, n_heads=4)

        b_ids, ng_ids, mask = encode_vibe_text("  আমার সোনার বাংলা  ", cfg)
        self.assertEqual((len(b_ids), len(ng_ids), len(mask)), (cfg.max_len, cfg.max_len, cfg.max_len))
        self.assertEqual(b_ids[0], 1)
        self.assertIn(2, b_ids)
        self.assertTrue(all(0 <= x < cfg.byte_vocab for x in b_ids))
        self.assertTrue(all(0 <= x < cfg.ngram_buckets for x in ng_ids))

    def test_js_python_bit_exact_encoding_and_engine_parity(self) -> None:
        from shobdo_vibe import VibeConfig, encode_vibe_text

        cfg = VibeConfig()
        samples = [
            "",
            "   ",
            "আমার সোনার বাংলা, আমি তোমায় ভালোবাসি!",
            "তাঁহার কথা শুনিয\u09bcা আমার আনন্দ হইল।",
            "Ajke khub bhalo lagche bhai, dhonnobad!!",
            "Urgent SOS! Help 999 now!!",
            "বাংলা ও English mixed with emoji 🎉🔥 and digits ০১২৩৪৫৬৭৮৯",
            "অতি দীর্ঘ বাংলা বাক্য " * 40,
        ]
        js = (
            "import fs from 'node:fs';\n"
            "import { encodeVibeText, VibeONNXEngine } from './web/src/onnx_vibe.js';\n"
            "const payload = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            "const encs = payload.samples.map((s) => encodeVibeText(s, payload.cfg));\n"
            "const fbEng = new VibeONNXEngine({ fallbackMode: true });\n"
            "const fbRes = await fbEng.analyze('জরুরি সাহায্য করুন! আগুন লেগেছে!');\n"
            "const mockOrt = { Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } } };\n"
            "const mockSess = {\n"
            "  async run(feeds) {\n"
            "    if (feeds.byte_ids.type !== 'int64' || feeds.ngram_ids.type !== 'int64' || feeds.attention_mask.type !== 'int64') {\n"
            "      throw new Error('Expected int64 tensors');\n"
            "    }\n"
            "    return {\n"
            "      sentiment_logits: { data: new Float32Array([-1.0, 0.2, 3.0]), dims: [1, 3] },\n"
            "      emotion_logits: { data: new Float32Array([0.1, 3.5, 0.0, 0.0, 0.0, 0.0, 0.0]), dims: [1, 7] },\n"
            "      register_logits: { data: new Float32Array([2.8, 0.1, 0.2, 0.1]), dims: [1, 4] },\n"
            "      urgency_logit: { data: new Float32Array([1.8]), dims: [1, 1] },\n"
            "      pooled: { data: new Float32Array(192), dims: [1, 192] },\n"
            "    };\n"
            "  }\n"
            "};\n"
            "const onnxEng = new VibeONNXEngine(mockOrt, mockSess, { config: payload.cfg });\n"
            "const onnxRes = await onnxEng.analyze('দারুণ খবর!');\n"
            "console.log(JSON.stringify({ encs, fbRes, onnxRes }));"
        )
        out = run_node_json(js, {"samples": samples, "cfg": cfg.to_dict()})
        self.assertEqual(len(out["encs"]), len(samples))
        for txt, js_enc in zip(samples, out["encs"]):
            py_b, py_g, py_m = encode_vibe_text(txt, cfg)
            self.assertEqual(js_enc["byte_ids"], py_b, f"byte_ids mismatch for {txt!r}")
            self.assertEqual(js_enc["ngram_ids"], py_g, f"ngram_ids mismatch for {txt!r}")
            self.assertEqual(js_enc["attention_mask"], py_m, f"attention_mask mismatch for {txt!r}")

        self.assertTrue(out["fbRes"]["fallback_mode"])
        self.assertEqual(out["fbRes"]["urgency_label"], "high")
        self.assertFalse(out["onnxRes"]["fallback_mode"])
        self.assertEqual(out["onnxRes"]["sentiment"], "positive")
        self.assertEqual(out["onnxRes"]["emotion"], "joy")
        self.assertEqual(out["onnxRes"]["register"], "cholit")
        self.assertEqual(out["onnxRes"]["urgency_label"], "high")
        self.assertEqual(out["onnxRes"]["pooled_dim"], 192)


class TestVibeRuntimeAndOnnx(unittest.TestCase):
    def test_lexical_fallback_sentiment_emotion_register_urgency(self) -> None:
        from shobdo_vibe import EMOTION_LABELS, REGISTER_LABELS, SENTIMENT_LABELS, VibeONNX

        rt = VibeONNX(None, fallback_mode=True)
        self.assertTrue(rt.fallback_mode)

        cases = [
            ("আজকে আমার মন অনেক ভালো এবং খুব আনন্দ লাগছে!", "positive", "joy", "cholit", "low"),
            ("খাবারটা একদম ভালো না, খুব খারাপ লেগেছে।", "negative", None, "cholit", "low"),
            ("তাহারা প্রাতে গৃহে গমন করিয়া দুগ্ধ পান করিলেন।", "neutral", "neutral", "sadhu", "low"),
            ("আইজ কিতা হইসে হুনো, মোর মনডা ভালা না।", "negative", "sadness", "regional_dialect", "low"),
            ("Ajke khub bhalo lagche bhai, ami onek khushi!", "positive", "joy", "banglish", "low"),
            ("জরুরি সাহায্য করুন! আগুন লেগেছে, এখনই অ্যাম্বুলেন্স পাঠান!", "negative", "fear", "cholit", "high"),
        ]
        for text, exp_s, exp_e, exp_r, exp_u in cases:
            res = rt.analyze(text)
            self.assertEqual(res["sentiment"], exp_s, f"Sentiment mismatch on {text!r}: {res}")
            if exp_e is not None:
                self.assertEqual(res["emotion"], exp_e, f"Emotion mismatch on {text!r}: {res}")
            self.assertEqual(res["register"], exp_r, f"Register mismatch on {text!r}: {res}")
            self.assertEqual(res["urgency_label"], exp_u, f"Urgency mismatch on {text!r}: {res}")
            self.assertEqual(set(res["sentiment_probs"].keys()), set(SENTIMENT_LABELS))
            self.assertEqual(set(res["emotion_probs"].keys()), set(EMOTION_LABELS))
            self.assertEqual(set(res["register_probs"].keys()), set(REGISTER_LABELS))
            self.assertEqual(res["pooled_dim"], 192)
            self.assertTrue(res["fallback_mode"])
            json.dumps(res, ensure_ascii=False, allow_nan=False)

        batch = rt.analyze_batch(["ধন্যবাদ ভাই", "হতাশ লাগছে"])
        self.assertEqual(len(batch), 2)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                VibeONNX(tmp, fallback_mode=False)

    def test_live_ort_session_when_available(self) -> None:
        if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None:
            self.skipTest("onnx/onnxruntime not installed in this interpreter")

        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        from shobdo_vibe import VibeConfig, VibeONNX, build_vibe_meta_dict

        cfg = VibeConfig()
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            onnx_p = mdir / "shobdo-vibe-v1-int8.onnx"
            meta_p = mdir / "shobdo-vibe-meta.json"

            b_in = helper.make_tensor_value_info("byte_ids", TensorProto.INT64, ["batch", cfg.max_len])
            g_in = helper.make_tensor_value_info("ngram_ids", TensorProto.INT64, ["batch", cfg.max_len])
            m_in = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", cfg.max_len])

            s_out = helper.make_tensor_value_info("sentiment_logits", TensorProto.FLOAT, ["batch", 3])
            e_out = helper.make_tensor_value_info("emotion_logits", TensorProto.FLOAT, ["batch", 7])
            r_out = helper.make_tensor_value_info("register_logits", TensorProto.FLOAT, ["batch", 4])
            u_out = helper.make_tensor_value_info("urgency_logit", TensorProto.FLOAT, ["batch", 1])
            p_out = helper.make_tensor_value_info("pooled", TensorProto.FLOAT, ["batch", cfg.d_model])

            # Derive dynamic batch dim [batch, 1] by summing attention_mask along axis=1 * 0.0
            axes_1 = numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes_1")
            sum_node = helper.make_node("ReduceSum", ["attention_mask", "axes_1"], ["mask_sum"], keepdims=1)
            zero_scale = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="zero_scale")
            cast_node = helper.make_node("Cast", ["mask_sum"], ["mask_sum_f"], to=TensorProto.FLOAT)
            zero_batch = helper.make_node("Mul", ["mask_sum_f", "zero_scale"], ["zero_b1"])

            inits = [axes_1, zero_scale]
            nodes = [sum_node, cast_node, zero_batch]
            for out_name, arr in (
                ("sentiment_logits", np.array([[-1.0, 0.1, 3.2]], dtype=np.float32)),
                ("emotion_logits", np.array([[0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)),
                ("register_logits", np.array([[0.0, 2.5, 0.0, 0.0]], dtype=np.float32)),
                ("urgency_logit", np.array([[2.0]], dtype=np.float32)),
                ("pooled", np.zeros((1, cfg.d_model), dtype=np.float32)),
            ):
                cname = f"c_{out_name}"
                inits.append(numpy_helper.from_array(arr, name=cname))
                nodes.append(helper.make_node("Add", ["zero_b1", cname], [out_name]))

            # Reference byte_ids and ngram_ids so ORT binds all 3 graph inputs cleanly
            b_cast = helper.make_node("Cast", ["byte_ids"], ["b_f"], to=TensorProto.FLOAT)
            g_cast = helper.make_node("Cast", ["ngram_ids"], ["g_f"], to=TensorProto.FLOAT)
            bg_add = helper.make_node("Add", ["b_f", "g_f"], ["bg_f"])
            bg_sum = helper.make_node("ReduceSum", ["bg_f", "axes_1"], ["bg_sum"], keepdims=1)
            bg_zero = helper.make_node("Mul", ["bg_sum", "zero_scale"], ["bg_z"])
            u_raw_node = helper.make_node("Add", ["zero_b1", "c_urgency_logit"], ["u_pre"])
            u_final = helper.make_node("Add", ["u_pre", "bg_z"], ["urgency_logit"])
            nodes = [
                n for n in nodes if n.output[0] != "urgency_logit"
            ] + [b_cast, g_cast, bg_add, bg_sum, bg_zero, u_raw_node, u_final]

            graph = helper.make_graph(nodes, "vibe_smoke", [b_in, g_in, m_in], [s_out, e_out, r_out, u_out, p_out], initializer=inits)
            model_proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
            onnx.checker.check_model(model_proto)
            onnx.save(model_proto, str(onnx_p))

            meta = build_vibe_meta_dict(
                cfg,
                onnx_file=onnx_p.name,
                size_bytes=onnx_p.stat().st_size,
                parity_max_err=0.0,
            )
            meta_p.write_text(json.dumps(meta, allow_nan=False), encoding="utf-8")

            rt = VibeONNX(mdir, threads=1, fallback_mode=False)
            self.assertFalse(rt.fallback_mode)
            res = rt.analyze("তাহারা প্রাতে আনন্দিত হইলেন!")
            self.assertFalse(res["fallback_mode"])
            self.assertEqual(res["sentiment"], "positive")
            self.assertEqual(res["emotion"], "joy")
            self.assertEqual(res["register"], "sadhu")
            self.assertEqual(res["urgency_label"], "high")
            self.assertEqual(res["pooled_dim"], cfg.d_model)

    def test_pytorch_model_and_export_when_torch_available(self) -> None:
        if (
            importlib.util.find_spec("torch") is None
            or importlib.util.find_spec("onnx") is None
            or importlib.util.find_spec("onnxruntime") is None
        ):
            self.skipTest("torch/onnx/onnxruntime not all installed in this interpreter")

        import torch

        from shobdo_vibe import (
            MAX_VIBE_ONNX_BYTES,
            MAX_VIBE_PARITY_ERR,
            VibeConfig,
            VibeONNX,
            build_vibe_model,
            count_parameters,
            estimate_vibe_param_count,
            export_vibe_onnx,
        )

        cfg = VibeConfig()
        model = build_vibe_model(cfg)
        self.assertEqual(count_parameters(model), estimate_vibe_param_count(cfg))

        b = torch.ones((2, cfg.max_len), dtype=torch.long)
        g = torch.ones((2, cfg.max_len), dtype=torch.long)
        m = torch.ones((2, cfg.max_len), dtype=torch.long)
        sl, el, rl, ul, pooled = model(b, g, m)
        self.assertEqual(tuple(sl.shape), (2, 3))
        self.assertEqual(tuple(el.shape), (2, 7))
        self.assertEqual(tuple(rl.shape), (2, 4))
        self.assertEqual(tuple(ul.shape), (2, 1))
        self.assertEqual(tuple(pooled.shape), (2, cfg.d_model))

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            res = export_vibe_onnx(model, out_dir / "shobdo-vibe-v1-int8.onnx")
            self.assertEqual((res["conv_integer_nodes"], res["matmul_nbits_nodes"]), (0, 0))
            self.assertLess(res["size_bytes"], MAX_VIBE_ONNX_BYTES)
            self.assertLessEqual(res["parity_max_err"], MAX_VIBE_PARITY_ERR)
            rt = VibeONNX(out_dir, fallback_mode=False)
            out = rt.analyze("আমার সোনার বাংলা")
            self.assertFalse(out["fallback_mode"])
            self.assertEqual(out["pooled_dim"], cfg.d_model)


class TestVibeExportGatesAndMeta(unittest.TestCase):
    def test_op_validation_and_meta_strictness(self) -> None:
        from shobdo_vibe import (
            MAX_VIBE_ONNX_BYTES,
            VibeConfig,
            build_vibe_meta_dict,
            estimate_vibe_int8_bytes,
            validate_vibe_export_ops,
        )

        cfg = VibeConfig()
        est_b = estimate_vibe_int8_bytes(cfg)
        ok = validate_vibe_export_ops(["Gather", "MatMulInteger", "DynamicQuantizeLinear", "Softmax"], size_bytes=est_b)
        self.assertTrue(ok["ok"])
        for bad_ops, bad_sz in (
            (["ConvInteger", "MatMulInteger"], est_b),
            (["MatMulNBits"], est_b),
            (["MatMulInteger"], MAX_VIBE_ONNX_BYTES),
            (["MatMulInteger"], 0),
        ):
            with self.assertRaises(ValueError):
                validate_vibe_export_ops(bad_ops, size_bytes=bad_sz)

        with self.assertRaises(ValueError):
            build_vibe_meta_dict(cfg, onnx_file="x.onnx", size_bytes=est_b, parity_max_err=float("nan"))

        meta = strict_json_loads(
            json.dumps(
                build_vibe_meta_dict(cfg, onnx_file="shobdo-vibe-v1-int8.onnx", size_bytes=est_b, parity_max_err=1e-6),
                allow_nan=False,
            )
        )
        self.assertEqual(meta["version"], "1.0")
        self.assertEqual(meta["experiment_id"], "EXP-VIBE-001")
        self.assertEqual((meta["conv_integer_nodes"], meta["matmul_nbits_nodes"]), (0, 0))


class TestAutoresearchVibeV1DryRun(unittest.TestCase):
    def test_bnsentmix_dynamic_schema_and_provenance(self) -> None:
        from scripts.autoresearch_vibe_v1 import _extract_bnsentmix_text_and_label, verify_vibe_provenance

        prov = verify_vibe_provenance()
        self.assertTrue(prov["verified"] and prov["blocked_source_rejected"])

        self.assertEqual(_extract_bnsentmix_text_and_label({"sentence": "Valo laglo!", "label": 2}), ("Valo laglo!", "positive"))
        self.assertEqual(_extract_bnsentmix_text_and_label({"Comment": "Khub kharap", "Sentiment": "negative"}), ("Khub kharap", "negative"))
        self.assertEqual(_extract_bnsentmix_text_and_label({"text": "Normal news", "label": 0}, label_names=["neutral", "positive", "negative"]), ("Normal news", "neutral"))
        self.assertIsNone(_extract_bnsentmix_text_and_label({"text": "ok", "label": None}))

    def test_autoresearch_vibe_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "vibe_dry"
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "autoresearch_vibe_v1.py"),
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                    "--work-dir",
                    str(Path(tmp) / "work"),
                    "--seed",
                    "42",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertLess(time.perf_counter() - t0, 5.0)

            vibe_json = out_dir / "vibe_v1.json"
            meta_json = out_dir / "shobdo-vibe-meta.json"
            bundle_tgz = out_dir / "vibe_v1_bundle.tar.gz"
            self.assertTrue(vibe_json.is_file() and meta_json.is_file() and bundle_tgz.is_file())

            p = strict_json_loads(vibe_json.read_text(encoding="utf-8"))
            self.assertTrue(p["dry_run"])
            self.assertEqual(p["experiment_id"], "EXP-VIBE-001")
            self.assertEqual(int(p["leakage_violations"]), 0)
            self.assertTrue(p["provenance"]["verified"])
            self.assertTrue(p["provenance"]["blocked_source_rejected"])
            self.assertLess(p["onnx_export"]["size_bytes"], 4_000_000)
            self.assertEqual((p["onnx_export"]["conv_integer_nodes"], p["onnx_export"]["matmul_nbits_nodes"]), (0, 0))
            self.assertEqual(p["metrics"]["paired_bootstrap"]["n_resamples"], 1000)
            self.assertTrue(p["vibe_v1_gates"]["all_passed"], f"Gates failed: {p['vibe_v1_gates']}")

            with tarfile.open(bundle_tgz, "r:gz") as tf:
                self.assertTrue({"vibe_v1.json", "shobdo-vibe-meta.json"}.issubset(tf.getnames()))


if __name__ == "__main__":
    unittest.main()
