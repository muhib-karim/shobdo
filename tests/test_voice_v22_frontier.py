"""Unit tests for Voice v2.2 Frontier (EXP-VOICE-006): per-channel Safe-INT8 + expanded DSP exclusions,
ONNX large Constant deduplication, 47-shard metadata pre-filtering, worst-voice Tail SWA, and dry-run CLI."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.autoresearch_voice_v21 import (
    VOICE_PRESETS,
    apply_voice_preset_to_args,
    build_arg_parser,
    build_voice_v21_plan,
    compute_swa_score,
    ingest_clean_v21_corpus,
    prefilter_subak_metadata_rows,
    select_dominant_subak_speakers,
    select_swa_candidates,
    should_decode_subak_row,
    split_multi_locale_leakage_free,
)
from shobdo_voice.quantize import (
    _DSP_KEYWORDS,
    deduplicate_constant_nodes_in_graph,
    deduplicate_onnx_constants,
    find_dsp_nodes,
    quantize_safe_int8,
)


class _FakeTensorProto:
    def __init__(self, *, dims: list[int], data_type: int = 1, raw_data: bytes = b"", name: str = "", data_location: int = 0):
        self.dims = list(dims)
        self.data_type = data_type
        self.raw_data = raw_data
        self.name = name
        self.data_location = data_location
        self.float_data: list[float] = []
        self.int32_data: list[int] = []
        self.int64_data: list[int] = []
        self.double_data: list[float] = []
        self.uint64_data: list[int] = []


class _FakeAttributeProto:
    def __init__(self, *, name: str, t: _FakeTensorProto | None = None, atype: int = 4, g=None):
        self.name = name
        self.t = t
        self.type = atype
        self.g = g
        self.graphs: list = []

    def HasField(self, field: str) -> bool:
        return getattr(self, field, None) is not None


class _FakeNodeProto:
    def __init__(
        self,
        op_type: str,
        name: str,
        inputs: list[str] | None = None,
        outputs: list[str] | None = None,
        attribute: list[_FakeAttributeProto] | None = None,
    ):
        self.op_type = op_type
        self.name = name
        self.input = list(inputs or [])
        self.output = list(outputs or [])
        self.attribute = list(attribute or [])


class _FakeValueInfo:
    def __init__(self, name: str):
        self.name = name


class _FakeGraphProto:
    def __init__(self, nodes, outputs=None, value_info=None):
        self.node = list(nodes)
        self.output = list(outputs or [])
        self.value_info = list(value_info or [])


class _FakeModelProto:
    def __init__(self, graph: _FakeGraphProto):
        self.graph = graph


def _make_const_node(name: str, out_name: str, payload: bytes, dims: list[int], tensor_name: str = "") -> _FakeNodeProto:
    tp = _FakeTensorProto(dims=dims, data_type=1, raw_data=payload, name=tensor_name)
    attr = _FakeAttributeProto(name="value", t=tp, atype=4)
    return _FakeNodeProto("Constant", name, inputs=[], outputs=[out_name], attribute=[attr])


class TestSafeInt8PerChannelDspFilterAndConstantDedup(unittest.TestCase):
    def test_expanded_dsp_keywords_protect_sensitive_voice_nodes_without_overmatching(self) -> None:
        for kw in ("duration", "excitation_net", "/se/", "blocks.4/project"):
            self.assertIn(kw, _DSP_KEYWORDS)

        real_voice_nodes = [
            # Must STAY quantized (core encoder / prosody / acoustic transformer+FFN)
            "/encoder/blocks.0/attention/qkv/MatMul",
            "/encoder/blocks.3/project/MatMul",
            "/prosody_stack/blocks.1/expand/MatMul",
            "/prosody_stack/blocks.1/project/MatMul",
            "/acoustic_stack/blocks.2/expand/MatMul",
            "/acoustic_stack/blocks.3/project/MatMul",
            "/acoustic_stack/blocks.4/expand/MatMul",
            "/acoustic_stack/blocks.4/attention/qkv/MatMul",
            # Must STAY FP32 (high-kurtosis / SE-FiLM / duration / final project / DSP)
            "/speaker_film/speaker_film.1/Gemm",
            "/duration/out/MatMul",
            "/frame_position/MatMul",
            "/prosody_head/MatMul",
            "/prosody_projection/MatMul",
            "/acoustic_stack/blocks.0/se/se.0/MatMul",
            "/acoustic_stack/blocks.0/se/se.2/MatMul",
            "/acoustic_stack/blocks.4/se/se.0/MatMul",
            "/acoustic_stack/blocks.4/se/se.2/MatMul",
            "/acoustic_stack/blocks.4/project/MatMul",
            "/excitation_net/pw1/MatMul",
            "/excitation_net/pw2/MatMul",
            "/harmonic/MatMul",
            "/flap_gate/MatMul",
            "/noise/MatMul",
        ]
        excluded = set(find_dsp_nodes(real_voice_nodes))
        for must_quantize in real_voice_nodes[:8]:
            self.assertNotIn(must_quantize, excluded, f"Core block {must_quantize} should stay INT8")
        for must_keep_fp32 in real_voice_nodes[8:]:
            self.assertIn(must_keep_fp32, excluded, f"Sensitive node {must_keep_fp32} must stay FP32")

    def test_quantize_safe_int8_enables_per_channel_excludes_sensitive_nodes_and_enforces_caps(self) -> None:
        fp32_nodes = [
            _FakeNodeProto("MatMul", "/encoder/blocks.0/expand/MatMul"),
            _FakeNodeProto("MatMul", "/duration/out/MatMul"),
            _FakeNodeProto("MatMul", "/acoustic_stack/blocks.0/se/se.0/MatMul"),
            _FakeNodeProto("MatMul", "/acoustic_stack/blocks.4/project/MatMul"),
            _FakeNodeProto("MatMul", "/excitation_net/pw1/MatMul"),
            _FakeNodeProto("MatMul", "/harmonic/MatMul"),
        ]
        quant_calls: list[dict] = []

        def _fake_quantize_dynamic(**kwargs):
            quant_calls.append(dict(kwargs))
            Path(kwargs["model_output"]).write_bytes(b"\x00" * 8_900_000)

        fake_onnx = types.ModuleType("onnx")
        loaded_models = [
            _FakeModelProto(_FakeGraphProto(fp32_nodes)),
            _FakeModelProto(_FakeGraphProto([_FakeNodeProto("MatMulInteger", "/encoder/blocks.0/expand/MatMul_quant")])),
        ]
        fake_onnx.load = mock.MagicMock(side_effect=loaded_models)
        fake_onnx.save = mock.MagicMock()

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort_q = types.ModuleType("onnxruntime.quantization")
        fake_ort_q.QuantType = types.SimpleNamespace(QUInt8="QUInt8")
        fake_ort_q.quantize_dynamic = _fake_quantize_dynamic
        fake_ort.quantization = fake_ort_q

        with tempfile.TemporaryDirectory() as td:
            fp32_p = Path(td) / "lite-fp32.onnx"
            int8_p = Path(td) / "lite-int8.onnx"
            fp32_p.write_bytes(b"fp32")
            with mock.patch.dict(
                sys.modules,
                {"onnx": fake_onnx, "onnxruntime": fake_ort, "onnxruntime.quantization": fake_ort_q},
            ):
                info = quantize_safe_int8(fp32_p, int8_p, max_bytes=10_500_000)

        self.assertEqual(len(quant_calls), 1)
        call = quant_calls[0]
        self.assertTrue(call["per_channel"])
        self.assertEqual(call["op_types_to_quantize"], ["MatMul"])
        self.assertEqual(call["weight_type"], "QUInt8")
        for expected_excl in (
            "/duration/out/MatMul",
            "/acoustic_stack/blocks.0/se/se.0/MatMul",
            "/acoustic_stack/blocks.4/project/MatMul",
            "/excitation_net/pw1/MatMul",
            "/harmonic/MatMul",
        ):
            self.assertIn(expected_excl, call["nodes_to_exclude"])
        self.assertNotIn("/encoder/blocks.0/expand/MatMul", call["nodes_to_exclude"])
        self.assertTrue(info["per_channel"])
        self.assertEqual(info["conv_integer_nodes"], 0)
        self.assertEqual(info["excluded_dsp_nodes"], 5)
        self.assertLessEqual(info["size_bytes"], 10_500_000)

        # Fail-closed check: ConvInteger > 0 MUST raise ValueError
        fake_onnx_bad = types.ModuleType("onnx")
        fake_onnx_bad.load = mock.MagicMock(
            side_effect=[
                _FakeModelProto(_FakeGraphProto(fp32_nodes)),
                _FakeModelProto(_FakeGraphProto([_FakeNodeProto("ConvInteger", "/bad/ConvInteger")])),
            ]
        )
        fake_onnx_bad.save = mock.MagicMock()
        with tempfile.TemporaryDirectory() as td:
            fp32_p = Path(td) / "lite-fp32.onnx"
            int8_p = Path(td) / "lite-int8.onnx"
            fp32_p.write_bytes(b"fp32")
            with mock.patch.dict(
                sys.modules,
                {"onnx": fake_onnx_bad, "onnxruntime": fake_ort, "onnxruntime.quantization": fake_ort_q},
            ):
                with self.assertRaises(ValueError):
                    quantize_safe_int8(fp32_p, int8_p, max_bytes=10_500_000)

    def test_constant_dedup_frees_exact_1_15mb_duplicate_dsp_buffers_and_preserves_topology(self) -> None:
        # Exact sizes observed in Voice v2 ONNX: harmonic_real (98,688 B), synth_analysis_real/imag (526,336 B each)
        h_real_bytes = b"\x11\x22\x33\x44" * (98_688 // 4)
        s_re_bytes = b"\x55\x66\x77\x88" * (526_336 // 4)
        s_im_bytes = b"\x99\xaa\xbb\xcc" * (526_336 // 4)
        unique_bytes = b"\x01\x02\x03\x04" * (16_384 // 4)
        tiny_bytes = b"\x00\x00\x80\x3f" * 4  # 16 bytes (< min_bytes=4096 -> untouched)

        nodes = [
            _make_const_node("/Constant_122", "/Constant_122_output_0", h_real_bytes, [96, 257], "t0"),
            _FakeNodeProto("MatMul", "/MatMul", inputs=["/Concat_4_output_0", "/Constant_122_output_0"], outputs=["/MatMul_out"]),
            _make_const_node("/Constant_125", "/Constant_125_output_0", h_real_bytes, [96, 257], "t1"),
            _FakeNodeProto("MatMul", "/MatMul_1", inputs=["/Mul_15_output_0", "/Constant_125_output_0"], outputs=["/MatMul_1_out"]),
            _make_const_node("/Constant_254", "/Constant_254_output_0", s_re_bytes, [257, 1, 512]),
            _make_const_node("/Constant_255", "/Constant_255_output_0", s_im_bytes, [257, 1, 512]),
            _FakeNodeProto("Conv", "/Conv_3", inputs=["/Pad_3_output_0", "/Constant_254_output_0"], outputs=["/Conv_3_out"]),
            _FakeNodeProto("Conv", "/Conv_4", inputs=["/Pad_3_output_0", "/Constant_255_output_0"], outputs=["/Conv_4_out"]),
            _make_const_node("/Constant_266", "/Constant_266_output_0", s_re_bytes, [257, 1, 512]),
            _make_const_node("/Constant_267", "/Constant_267_output_0", s_im_bytes, [257, 1, 512]),
            _FakeNodeProto("Conv", "/Conv_5", inputs=["/Pad_4_output_0", "/Constant_266_output_0"], outputs=["/Conv_5_out"]),
            _FakeNodeProto("Conv", "/Conv_6", inputs=["/Pad_4_output_0", "/Constant_267_output_0"], outputs=["/Conv_6_out"]),
            _make_const_node("/Constant_unique", "/Constant_unique_out", unique_bytes, [4096]),
            _make_const_node("/Constant_tiny_a", "/Constant_tiny_a_out", tiny_bytes, [4]),
            _make_const_node("/Constant_tiny_b", "/Constant_tiny_b_out", tiny_bytes, [4]),
        ]
        graph = _FakeGraphProto(
            nodes,
            outputs=[_FakeValueInfo("/Conv_6_out")],
            value_info=[_FakeValueInfo("/Constant_125_output_0"), _FakeValueInfo("/Conv_5_out")],
        )

        res = deduplicate_constant_nodes_in_graph(graph, min_bytes=4096)
        self.assertEqual(res["removed_nodes"], 3)
        self.assertEqual(res["bytes_saved"], 98_688 + 526_336 + 526_336)  # 1,151,360 bytes (~1.15 MB)
        self.assertEqual(
            res["remapped_tensors"],
            {
                "/Constant_125_output_0": "/Constant_122_output_0",
                "/Constant_266_output_0": "/Constant_254_output_0",
                "/Constant_267_output_0": "/Constant_255_output_0",
            },
        )
        by_name = {n.name: n for n in graph.node}
        self.assertNotIn("/Constant_125", by_name)
        self.assertNotIn("/Constant_266", by_name)
        self.assertNotIn("/Constant_267", by_name)
        # Tiny constants untouched
        self.assertIn("/Constant_tiny_a", by_name)
        self.assertIn("/Constant_tiny_b", by_name)
        # Consumers rewired to canonical first occurrence
        self.assertEqual(by_name["/MatMul_1"].input[1], "/Constant_122_output_0")
        self.assertEqual(by_name["/Conv_5"].input[1], "/Constant_254_output_0")
        self.assertEqual(by_name["/Conv_6"].input[1], "/Constant_255_output_0")
        # Stale value_info pruned
        self.assertEqual([vi.name for vi in graph.value_info], ["/Conv_5_out"])

        # Idempotent second pass
        res2 = deduplicate_constant_nodes_in_graph(graph, min_bytes=4096)
        self.assertEqual(res2["removed_nodes"], 0)
        self.assertEqual(res2["bytes_saved"], 0)

    def test_deduplicate_onnx_constants_is_optional_locally_and_export_wires_it(self) -> None:
        with mock.patch.dict(sys.modules, {"onnx": None}):
            res = deduplicate_onnx_constants(Path("/nonexistent/model.onnx"))
        self.assertFalse(res["applied"])
        self.assertEqual(res["reason"], "onnx_not_installed")
        self.assertEqual(res["removed_nodes"], 0)

        export_path = REPO_ROOT / "shobdo_voice" / "export.py"
        src = export_path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(export_path))
        self.assertIn("deduplicate_onnx_constants", src)
        with tempfile.TemporaryDirectory() as td:
            py_compile.compile(str(export_path), cfile=str(Path(td) / "export.pyc"), doraise=True)


class TestExpVoice006H100PresetAndBackwardCompatibility(unittest.TestCase):
    def test_exp_voice_006_h100_preset_wiring_and_schedule(self) -> None:
        self.assertIn("exp_voice_006_h100", VOICE_PRESETS)
        self.assertIn("exp_voice_005_a100", VOICE_PRESETS)
        self.assertIn("exp_voice_004_a100", VOICE_PRESETS)

        args = apply_voice_preset_to_args(build_arg_parser().parse_args(["--preset", "exp_voice_006_h100"]))
        self.assertEqual(args.exp_id, "EXP-VOICE-006")
        self.assertEqual(args.max_subak_train_shards, 47)
        self.assertEqual(args.lite_steps, 24000)
        self.assertEqual(args.pro_steps, 22000)
        self.assertEqual(args.target_bd_clips, 0)
        self.assertEqual(args.swa_top_k, 5)
        self.assertEqual(args.max_new_tokens, 440)
        self.assertEqual(args.max_minutes, 230.0)
        self.assertEqual(args.lite_max_minutes, 110.0)
        self.assertEqual(args.pro_max_minutes, 120.0)

        plan = build_voice_v21_plan(gpu_name="NVIDIA H100 80GB HBM3", preset="exp_voice_006_h100")
        self.assertEqual(plan["experiment_id"], "EXP-VOICE-006")
        self.assertEqual(plan["revision"], "v2.2")
        self.assertEqual(plan["max_subak_train_shards"], 47)
        self.assertTrue(plan["metadata_prefilter_bd_speakers"])
        self.assertTrue(plan["pure_bd_speaker_selection"])
        self.assertTrue(plan["single_speaker_bd_mode"])
        self.assertEqual(plan["preferred_bd_speakers"], {"bd_female": "d9", "bd_male": "d1"})
        self.assertEqual(plan["swa_ranking"], "worst_voice_mel")
        self.assertTrue(plan["safe_int8"]["per_channel"])
        self.assertTrue(plan["safe_int8"]["deduplicate_constants"])

        losses = plan["losses"]
        self.assertAlmostEqual(losses["nasal_loss_weight"], 0.8)
        self.assertAlmostEqual(losses["flap_loss_weight"], 0.9)
        self.assertAlmostEqual(losses["articulatory_margin"], 8.0)
        self.assertAlmostEqual(losses["margin_loss_weight"], 0.05)

        lite = plan["variants"]["lite_v2"]["schedule"]
        pro = plan["variants"]["pro_a_sf_plus"]["schedule"]
        self.assertEqual(lite["total_steps"], 24000)
        self.assertEqual(pro["total_steps"], 22000)
        self.assertEqual(lite["gan_start"], 15000)
        self.assertEqual(pro["gan_start"], 14000)
        self.assertEqual(lite["decoupled_gap_steps"], 8000)
        self.assertEqual(pro["decoupled_gap_steps"], 7000)
        for sched in (lite, pro):
            self.assertEqual(sched["batch_frames"], 12000)
            self.assertEqual(sched["lr_schedule"], "cosine")
            self.assertAlmostEqual(sched["base_lr"], 3.0e-4)
            self.assertAlmostEqual(sched["min_lr"], 1.5e-5)
            self.assertAlmostEqual(sched["weight_decay"], 0.02)
            self.assertAlmostEqual(sched["grad_clip"], 5.0)
            self.assertEqual(sched["teacher_hold"], 2500)
            self.assertEqual(sched["teacher_ramp"], 4500)
            self.assertEqual(sched["teacher_end_step"], 7000)
            self.assertEqual(sched["gan_ramp"], 3000)
            self.assertAlmostEqual(sched["gan_ratio"], 0.5)
            self.assertEqual(sched["save_every"], 1000)
            self.assertAlmostEqual(sched["swa_start_frac"], 0.65)
            self.assertEqual(sched["swa_top_k"], 5)
            self.assertEqual(sched["swa_ranking"], "worst_voice_mel")

        # Verify ingest_clean_v21_corpus signature wires preferred_bd_speakers + metadata_prefilter
        sig = inspect.signature(ingest_clean_v21_corpus)
        self.assertIn("preferred_bd_speakers", sig.parameters)
        self.assertIn("metadata_prefilter", sig.parameters)

    def test_exp_voice_005_a100_preset_remains_intact(self) -> None:
        args = apply_voice_preset_to_args(build_arg_parser().parse_args(["--preset", "exp_voice_005_a100"]))
        self.assertEqual(args.exp_id, "EXP-VOICE-005")
        self.assertEqual(args.max_subak_train_shards, 16)
        self.assertEqual(args.lite_steps, 18000)
        self.assertEqual(args.pro_steps, 16000)
        self.assertEqual(args.lite_max_minutes, 90.0)
        self.assertEqual(args.pro_max_minutes, 95.0)

        plan = build_voice_v21_plan(gpu_name="NVIDIA A100-SXM4-40GB", preset="exp_voice_005_a100")
        self.assertEqual(plan["revision"], "v2.1")
        self.assertEqual(plan["max_subak_train_shards"], 16)
        self.assertFalse(plan["metadata_prefilter_bd_speakers"])
        self.assertEqual(plan["swa_ranking"], "mean_stft")
        self.assertAlmostEqual(plan["losses"]["nasal_loss_weight"], 1.0)
        self.assertAlmostEqual(plan["losses"]["flap_loss_weight"], 1.2)
        self.assertAlmostEqual(plan["losses"]["articulatory_margin"], 9.0)
        self.assertAlmostEqual(plan["losses"]["margin_loss_weight"], 0.10)
        lite = plan["variants"]["lite_v2"]["schedule"]
        self.assertEqual(lite["batch_frames"], 9000)
        self.assertAlmostEqual(lite["weight_decay"], 0.01)
        self.assertAlmostEqual(lite["grad_clip"], 10.0)
        self.assertAlmostEqual(lite["gan_ratio"], 0.7)
        self.assertAlmostEqual(lite["swa_start_frac"], 0.75)


class TestMetadataPrefilteringAcross47Shards(unittest.TestCase):
    def test_47_shard_prefilter_selects_pure_d9_d1_before_decode_with_zero_leakage(self) -> None:
        preferred = {"bd_female": "d9", "bd_male": "d1"}
        # Unit checks on should_decode_subak_row
        self.assertEqual(should_decode_subak_row({"file_path": "studio/d9/utt_001.wav"}, preferred_bd_speakers=preferred), (True, "d9"))
        self.assertEqual(should_decode_subak_row({"speaker_id": "D1"}, preferred_bd_speakers=preferred), (True, "D1"))
        self.assertEqual(should_decode_subak_row({"audio": {"path": "studio/d9/clip_02.flac"}}, preferred_bd_speakers=preferred), (True, "d9"))
        self.assertEqual(should_decode_subak_row({"file_path": "studio/d12/utt_003.wav"}, preferred_bd_speakers=preferred), (False, "d12"))
        self.assertEqual(should_decode_subak_row({"file_path": "youtube/d9/yt_004.wav"}, preferred_bd_speakers=preferred), (False, None))

        # Simulate all 47/47 SUBAK.KO train shards (~22 d9 + ~23 d1 + 40 distractor speakers + 4 YT rows per shard)
        w1 = ("রহিম", "করিম", "মিনা", "সালমা", "তানভীর", "নাদিয়া", "আরিফ", "ফারহানা", "সোহেল", "অনন্যা", "ইমরান", "তাসনিম", "জাহিদ", "নুসরাত", "কামাল", "রাবেয়া", "মাহমুদ")
        w2 = ("ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল", "রংপুর", "ময়মনসিংহ", "কুমিল্লা", "বগুড়া", "যশোর", "পাবনা", "দিনাজপুর", "নোয়াখালী", "ফেনী", "কক্সবাজার", "টাঙ্গাইল", "নাটোর", "সাতক্ষীরা")
        w3 = ("বিজ্ঞান", "সাহিত্য", "সঙ্গীত", "ইতিহাস", "ভূগোল", "অর্থনীতি", "কৃষি", "চিকিৎসা", "প্রকৌশল", "গণিত", "দর্শন", "স্থাপত্য", "জ্যোতির্বিদ্যা", "পরিবেশ", "শিল্পকলা", "ক্রীড়া", "সাংবাদিকতা", "রসায়ন", "পদার্থবিজ্ঞান", "উদ্ভিদবিজ্ঞান", "মনোবিজ্ঞান", "সমাজবিজ্ঞান", "আইনশাস্ত্র")
        w4 = ("পড়ছে", "লিখছে", "গাইছে", "আঁকছে", "বলছে", "শুনছে", "ভাবছে", "খুঁজছে", "দেখছে", "শিখছে", "জানছে", "বুঝছে", "গড়ছে", "চলছে", "আনছে", "রাখছে", "দিচ্ছে", "নিচ্ছে", "পাচ্ছে")
        w5 = ("সকালে", "দুপুরে", "বিকেলে", "সন্ধ্যায়", "রাতে", "বসন্তে", "বর্ষায়", "শরতে", "হেমন্তে", "শীতে", "গ্রীষ্মে", "ভোরে", "প্রভাতে")

        def _distinct_sentence(gid: int, salt: int) -> str:
            a = w1[(gid + salt * 3) % len(w1)]
            b = w2[(gid * 3 + salt * 5) % len(w2)]
            c = w3[(gid * 5 + salt * 7) % len(w3)]
            d = w4[(gid * 7 + salt * 11) % len(w4)]
            e = w5[(gid * 11 + salt * 13) % len(w5)]
            f = w3[(gid * 13 + salt * 2) % len(w3)]
            g = w2[(gid * 17 + salt * 9) % len(w2)]
            return f"{e} {a} {b} ও {g} ঘুরে {c} আর {f} {d}।"

        decoded_candidates: list[dict] = []
        decoded_call_count = 0
        total_skipped = 0
        total_yt = 0

        for shard_idx in range(47):
            shard_rows: list[dict] = []
            for j in range(22):
                gid = shard_idx * 31 + j
                shard_rows.append({
                    "id": f"s{shard_idx:02d}_d9_{j:03d}",
                    "file_path": f"studio/d9/utt_{gid:05d}.wav",
                    "transcription": _distinct_sentence(gid, 1),
                    "_true_spk": "d9",
                    "_f0": 214.0 + (j % 5) * 0.8,
                    "_sc": 1840.0 + (j % 4) * 10.0,
                    "_mfcc": [1.4, -0.6, 0.3, 0.1],
                })
            for j in range(23):
                gid = shard_idx * 31 + j
                shard_rows.append({
                    "id": f"s{shard_idx:02d}_d1_{j:03d}",
                    "file_path": f"studio/d1/utt_{gid:05d}.wav",
                    "transcription": _distinct_sentence(gid, 2),
                    "_true_spk": "d1",
                    "_f0": 124.0 + (j % 5) * 0.7,
                    "_sc": 1210.0 + (j % 4) * 9.0,
                    "_mfcc": [-1.3, 0.7, -0.4, 0.2],
                })
            # 40 non-preferred studio speakers per shard -> MUST NEVER be decoded
            for j in range(40):
                spk = f"d{2 + (j % 18)}"
                if spk == "d9":
                    spk = "d21"
                shard_rows.append({
                    "id": f"s{shard_idx:02d}_{spk}_{j:03d}",
                    "file_path": f"studio/{spk}/utt_{j:04d}.wav",
                    "transcription": f"অন্য বক্তার বাক্য শার্ড {shard_idx} ক্রম {j} যা ডিকোড হবে না।",
                    "_true_spk": spk,
                })
            # 4 YouTube rows claiming to be d9/d1 -> MUST NEVER be decoded
            for j in range(4):
                spk = "d9" if j % 2 == 0 else "d1"
                shard_rows.append({
                    "id": f"s{shard_idx:02d}_yt_{j}",
                    "file_path": f"youtube/{spk}/yt_{j:04d}.wav",
                    "transcription": "ইউটিউব নমুনা অবশ্যই আগে বাদ পড়বে।",
                    "_true_spk": "yt",
                })

            keep_idx, stats = prefilter_subak_metadata_rows(shard_rows, preferred_bd_speakers=preferred)
            total_skipped += stats["speaker_skipped"]
            total_yt += stats["youtube_excluded"]
            for idx in keep_idx:
                row = shard_rows[idx]
                decoded_call_count += 1
                self.assertIn(row["_true_spk"], ("d9", "d1"), "Non-preferred or YT row reached audio decode!")
                decoded_candidates.append({
                    "id": row["id"],
                    "file_path": row["file_path"],
                    "text": row["transcription"],
                    "origin": "SUBAK.KO",
                    "median_f0_hz": row["_f0"],
                    "spectral_centroid_hz": row["_sc"],
                    "mfcc": row["_mfcc"],
                })

        self.assertEqual(total_yt, 47 * 4)
        self.assertEqual(total_skipped, 47 * 40)
        self.assertEqual(decoded_call_count, 47 * (22 + 23))  # 2,115 decoded vs 4,183 total rows

        sel = select_dominant_subak_speakers(
            decoded_candidates,
            min_bd_clips=200,
            target_bd_clips=0,
            preferred_bd_speakers=preferred,
        )
        self.assertEqual(sel["summary"]["bd_female"]["speaker_key"], "d9")
        self.assertEqual(sel["summary"]["bd_male"]["speaker_key"], "d1")
        self.assertEqual(sel["summary"]["bd_female"]["count"], 47 * 22)  # 1,034 clips
        self.assertEqual(sel["summary"]["bd_male"]["count"], 47 * 23)    # 1,081 clips
        self.assertEqual(sel["summary"]["bd_female"]["selection_mode"], "metadata")
        self.assertEqual(sel["summary"]["bd_male"]["selection_mode"], "metadata")

        # Verify 0 leakage with bn-IN rows via split_multi_locale_leakage_free (bounded sample for fast CI)
        bn_in = [
            {"id": f"in_f_{i}", "voice_id": "in_female", "text": _distinct_sentence(i + 5000, 3), "origin": "IndicTTS_Bengali"}
            for i in range(60)
        ] + [
            {"id": f"in_m_{i}", "voice_id": "in_male", "text": _distinct_sentence(i + 8000, 4), "origin": "IndicTTS_Bengali"}
            for i in range(60)
        ]
        bd_sample = sel["bd_female"][:100] + sel["bd_male"][:100]
        splits, audit = split_multi_locale_leakage_free(bn_in, bd_sample)
        self.assertEqual(audit["status"], "CLEAN")
        self.assertEqual(audit["violations"], 0)
        self.assertGreater(len(splits["train"]), 180)
        self.assertGreater(len(splits["validation"]), 0)
        self.assertGreater(len(splits["test"]), 0)


class TestWorstVoiceAwareTailSWA(unittest.TestCase):
    def test_worst_voice_swa_formula_and_ranking_penalizes_bd_female_overfit(self) -> None:
        # Exact formula check: mean_val_mel + 0.5 * max_voice_val_mel
        balanced_rec = {"per_voice_val_mel": {"in_female": 0.46, "in_male": 0.46, "bd_female": 0.48, "bd_male": 0.46}}
        overfit_rec = {"per_voice_val_mel": {"in_female": 0.40, "in_male": 0.40, "bd_female": 0.64, "bd_male": 0.40}}
        # Mean mel is lower on overfit_rec (0.460 < 0.465), yet worst-voice score strictly favors balanced_rec!
        self.assertAlmostEqual(compute_swa_score(balanced_rec, ranking_mode="worst_voice_mel"), 0.465 + 0.5 * 0.48, places=6)
        self.assertAlmostEqual(compute_swa_score(overfit_rec, ranking_mode="worst_voice_mel"), 0.460 + 0.5 * 0.64, places=6)
        self.assertLess(
            compute_swa_score(balanced_rec, ranking_mode="worst_voice_mel"),
            compute_swa_score(overfit_rec, ranking_mode="worst_voice_mel"),
        )

        # 24,000-step Lite run evaluated every 1,000 steps across [0.65, 1.0] (cutoff = 15,600)
        history = [
            # Outside [0.65, 1.0] window -> MUST be excluded even with lower score
            {"local_step": 14000, "per_voice_val_mel": {"in_female": 0.35, "in_male": 0.35, "bd_female": 0.36, "bd_male": 0.35}},
            {"local_step": 15000, "per_voice_val_mel": {"in_female": 0.36, "in_male": 0.36, "bd_female": 0.37, "bd_male": 0.36}},
            # Inside [0.65, 1.0]: 5 well-balanced checkpoints (16k..20k) + 3 late bd_female-overfit checkpoints (21k..24k)
            {"local_step": 16000, "per_voice_val_mel": {"in_female": 0.46, "in_male": 0.46, "bd_female": 0.48, "bd_male": 0.46}},  # 0.705
            {"local_step": 17000, "per_voice_val_mel": {"in_female": 0.45, "in_male": 0.45, "bd_female": 0.47, "bd_male": 0.45}},  # 0.690
            {"local_step": 18000, "per_voice_val_mel": {"in_female": 0.44, "in_male": 0.44, "bd_female": 0.46, "bd_male": 0.44}},  # 0.675
            {"local_step": 19000, "per_voice_val_mel": {"in_female": 0.45, "in_male": 0.45, "bd_female": 0.48, "bd_male": 0.45}},  # 0.6975
            {"local_step": 20000, "per_voice_val_mel": {"in_female": 0.46, "in_male": 0.45, "bd_female": 0.49, "bd_male": 0.46}},  # 0.710
            {"local_step": 21000, "per_voice_val_mel": {"in_female": 0.41, "in_male": 0.41, "bd_female": 0.62, "bd_male": 0.41}},  # 0.7725
            {"local_step": 22000, "per_voice_val_mel": {"in_female": 0.40, "in_male": 0.40, "bd_female": 0.66, "bd_male": 0.40}},  # 0.795
            {"local_step": 23000, "per_voice_val_mel": {"in_female": 0.39, "in_male": 0.39, "bd_female": 0.70, "bd_male": 0.39}},  # 0.8175
            {"local_step": 24000, "per_voice_val_mel": {"in_female": 0.39, "in_male": 0.38, "bd_female": 0.72, "bd_male": 0.39}},  # 0.830
        ]
        top5 = select_swa_candidates(
            history,
            total_steps=24000,
            swa_start_frac=0.65,
            top_k=5,
            ranking_mode="worst_voice_mel",
        )
        self.assertEqual([c["local_step"] for c in top5], [18000, 17000, 19000, 16000, 20000])
        for c in top5:
            self.assertGreaterEqual(c["local_step"], 15600)
            self.assertNotIn(c["local_step"], (21000, 22000, 23000, 24000))


class TestExpVoice006DryRunCLI(unittest.TestCase):
    def test_exp_voice_006_h100_dry_run_cli(self) -> None:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "autoresearch_voice_v21.py"),
            "--preset",
            "exp_voice_006_h100",
            "--dry-run",
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"--dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["mode"], "dry_run")
        plan = payload["plan"]
        self.assertEqual(plan["experiment_id"], "EXP-VOICE-006")
        self.assertEqual(plan["max_subak_train_shards"], 47)
        self.assertTrue(plan["metadata_prefilter_bd_speakers"])
        self.assertEqual(plan["variants"]["lite_v2"]["schedule"]["total_steps"], 24000)
        self.assertEqual(plan["variants"]["pro_a_sf_plus"]["schedule"]["total_steps"], 22000)
        self.assertEqual(plan["variants"]["lite_v2"]["schedule"]["gan_start"], 15000)
        self.assertEqual(plan["variants"]["pro_a_sf_plus"]["schedule"]["gan_start"], 14000)
        self.assertTrue(payload["prefilter_self_check"]["ok"])
        self.assertTrue(payload["worst_voice_swa_self_check"]["ok"])
        self.assertTrue(payload["utf8_decoder_self_check"]["ok"])
        self.assertTrue(payload["gates_self_check"]["passed"])
        self.assertEqual(payload["leakage_self_check"]["violations"], 0)


if __name__ == "__main__":
    unittest.main()
