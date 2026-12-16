"""Unit tests for Voice v2.2 Frontier (EXP-VOICE-006): Safe-INT8, Constant dedup, 47-shard prefilter, Tail SWA, CLI."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.autoresearch_voice_v21 import VOICE_PRESETS, apply_voice_preset_to_args, build_arg_parser, build_voice_v21_plan, compute_swa_score, ingest_clean_v21_corpus, prefilter_subak_metadata_rows, select_dominant_subak_speakers, select_swa_candidates, should_decode_subak_row, split_multi_locale_leakage_free
from shobdo_voice.quantize import _DSP_KEYWORDS, deduplicate_constant_nodes_in_graph, deduplicate_onnx_constants, find_dsp_nodes, quantize_safe_int8
from tests._helpers import REPO_ROOT

ns = types.SimpleNamespace


def _fake_tensor(*, dims, data_type=1, raw_data=b"", name="", data_location=0):
    return ns(dims=list(dims), data_type=data_type, raw_data=raw_data, name=name, data_location=data_location, float_data=[], int32_data=[], int64_data=[], double_data=[], uint64_data=[])


class _FakeAttr:
    def __init__(self, *, name: str, t=None, atype: int = 4, g=None):
        self.name, self.t, self.type, self.g, self.graphs = name, t, atype, g, []
    def HasField(self, field: str) -> bool: return getattr(self, field, None) is not None


def _fake_node(op_type, name, inputs=(), outputs=(), attribute=()):
    return ns(op_type=op_type, name=name, input=list(inputs), output=list(outputs), attribute=list(attribute))


def _make_const_node(name: str, out_name: str, payload: bytes, dims: list[int], tensor_name: str = ""):
    return _fake_node("Constant", name, outputs=[out_name], attribute=[_FakeAttr(name="value", t=_fake_tensor(dims=dims, data_type=1, raw_data=payload, name=tensor_name))])


class TestSafeInt8PerChannelDspFilterAndConstantDedup(unittest.TestCase):
    def test_expanded_dsp_keywords_protect_sensitive_voice_nodes_without_overmatching(self) -> None:
        for kw in ("duration", "excitation_net", "/se/", "blocks.4/project"):
            self.assertIn(kw, _DSP_KEYWORDS)
        nodes = [
            "/encoder/blocks.0/attention/qkv/MatMul", "/encoder/blocks.3/project/MatMul", "/prosody_stack/blocks.1/expand/MatMul",
            "/prosody_stack/blocks.1/project/MatMul", "/acoustic_stack/blocks.2/expand/MatMul", "/acoustic_stack/blocks.3/project/MatMul",
            "/acoustic_stack/blocks.4/expand/MatMul", "/acoustic_stack/blocks.4/attention/qkv/MatMul",
            "/speaker_film/speaker_film.1/Gemm", "/duration/out/MatMul", "/frame_position/MatMul", "/prosody_head/MatMul", "/prosody_projection/MatMul",
            "/acoustic_stack/blocks.0/se/se.0/MatMul", "/acoustic_stack/blocks.0/se/se.2/MatMul", "/acoustic_stack/blocks.4/se/se.0/MatMul",
            "/acoustic_stack/blocks.4/se/se.2/MatMul", "/acoustic_stack/blocks.4/project/MatMul", "/excitation_net/pw1/MatMul",
            "/excitation_net/pw2/MatMul", "/harmonic/MatMul", "/flap_gate/MatMul", "/noise/MatMul",
        ]
        excl = set(find_dsp_nodes(nodes))
        for n in nodes[:8]: self.assertNotIn(n, excl)
        for n in nodes[8:]: self.assertIn(n, excl)

    def test_quantize_safe_int8_enables_per_channel_excludes_sensitive_nodes_and_enforces_caps(self) -> None:
        fp32_nodes = [_fake_node("MatMul", n) for n in ("/encoder/blocks.0/expand/MatMul", "/duration/out/MatMul", "/acoustic_stack/blocks.0/se/se.0/MatMul", "/acoustic_stack/blocks.4/project/MatMul", "/excitation_net/pw1/MatMul", "/harmonic/MatMul")]
        quant_calls: list[dict] = []
        fake_ort_q = types.ModuleType("onnxruntime.quantization")
        fake_ort_q.QuantType = ns(QUInt8="QUInt8")
        fake_ort_q.quantize_dynamic = lambda **kw: (quant_calls.append(dict(kw)), Path(kw["model_output"]).write_bytes(b"\x00" * 8_900_000))[0]
        fake_ort = types.ModuleType("onnxruntime"); fake_ort.quantization = fake_ort_q

        def _fake_onnx_mod(last_nodes):
            m = types.ModuleType("onnx")
            m.load = mock.MagicMock(side_effect=[ns(graph=ns(node=fp32_nodes, output=[], value_info=[])), ns(graph=ns(node=last_nodes, output=[], value_info=[]))])
            m.save = mock.MagicMock()
            return m

        with tempfile.TemporaryDirectory() as td:
            fp32_p, int8_p = Path(td) / "lite-fp32.onnx", Path(td) / "lite-int8.onnx"
            fp32_p.write_bytes(b"fp32")
            with mock.patch.dict(sys.modules, {"onnx": _fake_onnx_mod([_fake_node("MatMulInteger", "/encoder/blocks.0/expand/MatMul_quant")]), "onnxruntime": fake_ort, "onnxruntime.quantization": fake_ort_q}):
                info = quantize_safe_int8(fp32_p, int8_p, max_bytes=10_500_000)
            c = quant_calls[0]
            self.assertEqual((c["per_channel"], c["op_types_to_quantize"], c["weight_type"], info["per_channel"], info["conv_integer_nodes"], info["excluded_dsp_nodes"]), (True, ["MatMul"], "QUInt8", True, 0, 5))
            self.assertLessEqual(info["size_bytes"], 10_500_000)
            for n in fp32_nodes[1:]: self.assertIn(n.name, c["nodes_to_exclude"])
            self.assertNotIn("/encoder/blocks.0/expand/MatMul", c["nodes_to_exclude"])

            with mock.patch.dict(sys.modules, {"onnx": _fake_onnx_mod([_fake_node("ConvInteger", "/bad/ConvInteger")]), "onnxruntime": fake_ort, "onnxruntime.quantization": fake_ort_q}), self.assertRaises(ValueError):
                quantize_safe_int8(fp32_p, int8_p, max_bytes=10_500_000)

    def test_constant_dedup_frees_exact_1_15mb_duplicate_dsp_buffers_and_preserves_topology(self) -> None:
        h_real, s_re, s_im, uniq, tiny = b"\x11\x22\x33\x44" * (98_688 // 4), b"\x55\x66\x77\x88" * (526_336 // 4), b"\x99\xaa\xbb\xcc" * (526_336 // 4), b"\x01\x02\x03\x04" * 4096, b"\x00\x00\x80\x3f" * 4
        graph = ns(
            node=[
                _make_const_node("/Constant_122", "/Constant_122_output_0", h_real, [96, 257], "t0"), _fake_node("MatMul", "/MatMul", ["/Concat_4_output_0", "/Constant_122_output_0"], ["/MatMul_out"]),
                _make_const_node("/Constant_125", "/Constant_125_output_0", h_real, [96, 257], "t1"), _fake_node("MatMul", "/MatMul_1", ["/Mul_15_output_0", "/Constant_125_output_0"], ["/MatMul_1_out"]),
                _make_const_node("/Constant_254", "/Constant_254_output_0", s_re, [257, 1, 512]), _make_const_node("/Constant_255", "/Constant_255_output_0", s_im, [257, 1, 512]),
                _fake_node("Conv", "/Conv_3", ["/Pad_3_output_0", "/Constant_254_output_0"], ["/Conv_3_out"]), _fake_node("Conv", "/Conv_4", ["/Pad_3_output_0", "/Constant_255_output_0"], ["/Conv_4_out"]),
                _make_const_node("/Constant_266", "/Constant_266_output_0", s_re, [257, 1, 512]), _make_const_node("/Constant_267", "/Constant_267_output_0", s_im, [257, 1, 512]),
                _fake_node("Conv", "/Conv_5", ["/Pad_4_output_0", "/Constant_266_output_0"], ["/Conv_5_out"]), _fake_node("Conv", "/Conv_6", ["/Pad_4_output_0", "/Constant_267_output_0"], ["/Conv_6_out"]),
                _make_const_node("/Constant_unique", "/Constant_unique_out", uniq, [4096]), _make_const_node("/Constant_tiny_a", "/Constant_tiny_a_out", tiny, [4]), _make_const_node("/Constant_tiny_b", "/Constant_tiny_b_out", tiny, [4]),
            ],
            output=[ns(name="/Conv_6_out")], value_info=[ns(name="/Constant_125_output_0"), ns(name="/Conv_5_out")],
        )
        res = deduplicate_constant_nodes_in_graph(graph, min_bytes=4096)
        self.assertEqual((res["removed_nodes"], res["bytes_saved"], res["remapped_tensors"]), (3, 98_688 + 526_336 * 2, {"/Constant_125_output_0": "/Constant_122_output_0", "/Constant_266_output_0": "/Constant_254_output_0", "/Constant_267_output_0": "/Constant_255_output_0"}))
        by_name = {n.name: n for n in graph.node}
        self.assertTrue(all(k not in by_name for k in ("/Constant_125", "/Constant_266", "/Constant_267")) and "/Constant_tiny_a" in by_name and "/Constant_tiny_b" in by_name)
        self.assertEqual((by_name["/MatMul_1"].input[1], by_name["/Conv_5"].input[1], by_name["/Conv_6"].input[1], [vi.name for vi in graph.value_info]), ("/Constant_122_output_0", "/Constant_254_output_0", "/Constant_255_output_0", ["/Conv_5_out"]))
        self.assertEqual((deduplicate_constant_nodes_in_graph(graph, min_bytes=4096)["removed_nodes"], deduplicate_constant_nodes_in_graph(graph, min_bytes=4096)["bytes_saved"]), (0, 0))

    def test_deduplicate_onnx_constants_is_optional_locally_and_export_wires_it(self) -> None:
        with mock.patch.dict(sys.modules, {"onnx": None}):
            res = deduplicate_onnx_constants(Path("/nonexistent/model.onnx"))
        self.assertEqual((res["applied"], res["reason"], res["removed_nodes"]), (False, "onnx_not_installed", 0))
        export_p = REPO_ROOT / "shobdo_voice" / "export.py"
        src = export_p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(export_p))
        self.assertIn("deduplicate_onnx_constants", src)
        with tempfile.TemporaryDirectory() as td:
            py_compile.compile(str(export_p), cfile=str(Path(td) / "export.pyc"), doraise=True)


class TestExpVoice006H100PresetAndBackwardCompatibility(unittest.TestCase):
    def test_exp_voice_006_h100_preset_wiring_and_schedule(self) -> None:
        self.assertTrue({"exp_voice_006_h100", "exp_voice_005_a100", "exp_voice_004_a100"} <= set(VOICE_PRESETS))
        args = apply_voice_preset_to_args(build_arg_parser().parse_args(["--preset", "exp_voice_006_h100"]))
        self.assertEqual((args.exp_id, args.max_subak_train_shards, args.lite_steps, args.pro_steps, args.target_bd_clips, args.swa_top_k, args.max_new_tokens, args.max_minutes, args.lite_max_minutes, args.pro_max_minutes), ("EXP-VOICE-006", 47, 24000, 22000, 0, 5, 440, 230.0, 110.0, 120.0))

        plan = build_voice_v21_plan(gpu_name="NVIDIA H100 80GB HBM3", preset="exp_voice_006_h100")
        self.assertEqual((plan["experiment_id"], plan["revision"], plan["max_subak_train_shards"], plan["metadata_prefilter_bd_speakers"], plan["pure_bd_speaker_selection"], plan["single_speaker_bd_mode"], plan["preferred_bd_speakers"], plan["swa_ranking"], plan["safe_int8"]["per_channel"], plan["safe_int8"]["deduplicate_constants"]), ("EXP-VOICE-006", "v2.2", 47, True, True, True, {"bd_female": "d9", "bd_male": "d1"}, "worst_voice_mel", True, True))
        for k, v in (("nasal_loss_weight", 0.8), ("flap_loss_weight", 0.9), ("articulatory_margin", 8.0), ("margin_loss_weight", 0.05)):
            self.assertAlmostEqual(plan["losses"][k], v)
        lite, pro = plan["variants"]["lite_v2"]["schedule"], plan["variants"]["pro_a_sf_plus"]["schedule"]
        self.assertEqual((lite["total_steps"], pro["total_steps"], lite["gan_start"], pro["gan_start"], lite["decoupled_gap_steps"], pro["decoupled_gap_steps"]), (24000, 22000, 15000, 14000, 8000, 7000))
        for sc in (lite, pro):
            self.assertEqual((sc["batch_frames"], sc["lr_schedule"], sc["teacher_hold"], sc["teacher_ramp"], sc["teacher_end_step"], sc["gan_ramp"], sc["save_every"], sc["swa_top_k"], sc["swa_ranking"]), (12000, "cosine", 2500, 4500, 7000, 3000, 1000, 5, "worst_voice_mel"))
            for k, v in (("base_lr", 3.0e-4), ("min_lr", 1.5e-5), ("weight_decay", 0.02), ("grad_clip", 5.0), ("gan_ratio", 0.5), ("swa_start_frac", 0.65)):
                self.assertAlmostEqual(sc[k], v)
        sig = inspect.signature(ingest_clean_v21_corpus).parameters
        self.assertTrue("preferred_bd_speakers" in sig and "metadata_prefilter" in sig)

    def test_exp_voice_005_a100_preset_remains_intact(self) -> None:
        args = apply_voice_preset_to_args(build_arg_parser().parse_args(["--preset", "exp_voice_005_a100"]))
        self.assertEqual((args.exp_id, args.max_subak_train_shards, args.lite_steps, args.pro_steps, args.lite_max_minutes, args.pro_max_minutes), ("EXP-VOICE-005", 16, 18000, 16000, 90.0, 95.0))
        plan = build_voice_v21_plan(gpu_name="NVIDIA A100-SXM4-40GB", preset="exp_voice_005_a100")
        self.assertEqual((plan["revision"], plan["max_subak_train_shards"], plan["metadata_prefilter_bd_speakers"], plan["swa_ranking"], plan["variants"]["lite_v2"]["schedule"]["batch_frames"]), ("v2.1", 16, False, "mean_stft", 9000))
        for k, v in (("nasal_loss_weight", 1.0), ("flap_loss_weight", 1.2), ("articulatory_margin", 9.0), ("margin_loss_weight", 0.10)):
            self.assertAlmostEqual(plan["losses"][k], v)
        lite = plan["variants"]["lite_v2"]["schedule"]
        for k, v in (("weight_decay", 0.01), ("grad_clip", 10.0), ("gan_ratio", 0.7), ("swa_start_frac", 0.75)):
            self.assertAlmostEqual(lite[k], v)


class TestMetadataPrefilteringAcross47Shards(unittest.TestCase):
    def test_47_shard_prefilter_selects_pure_d9_d1_before_decode_with_zero_leakage(self) -> None:
        pref = {"bd_female": "d9", "bd_male": "d1"}
        for row, exp in (({"file_path": "studio/d9/utt_001.wav"}, (True, "d9")), ({"speaker_id": "D1"}, (True, "D1")), ({"audio": {"path": "studio/d9/clip_02.flac"}}, (True, "d9")), ({"file_path": "studio/d12/utt_003.wav"}, (False, "d12")), ({"file_path": "youtube/d9/yt_004.wav"}, (False, None))):
            self.assertEqual(should_decode_subak_row(row, preferred_bd_speakers=pref), exp)

        w1 = ("রহিম", "করিম", "মিনা", "সালমা", "তানভীর", "নাদিয়া", "আরিফ", "ফারহানা", "সোহেল", "অনন্যা", "ইমরান", "তাসনিম", "জাহিদ", "নুসরাত", "কামাল", "রাবেয়া", "মাহমুদ")
        w2 = ("ঢাকা", "চট্টগ্রাম", "সিলেট", "রাজশাহী", "খুলনা", "বরিশাল", "রংপুর", "ময়মনসিংহ", "কুমিল্লা", "বগুড়া", "যশোর", "পাবনা", "দিনাজপুর", "নোয়াখালী", "ফেনী", "কক্সবাজার", "টাঙ্গাইল", "নাটোর", "সাতক্ষীরা")
        w3 = ("বিজ্ঞান", "সাহিত্য", "সঙ্গীত", "ইতিহাস", "ভূগোল", "অর্থনীতি", "কৃষি", "চিকিৎসা", "প্রকৌশল", "গণিত", "দর্শন", "স্থাপত্য", "জ্যোতির্বিদ্যা", "পরিবেশ", "শিল্পকলা", "ক্রীড়া", "সাংবাদিকতা", "রসায়ন", "পদার্থবিজ্ঞান", "উদ্ভিদবিজ্ঞান", "মনোবিজ্ঞান", "সমাজবিজ্ঞান", "আইনশাস্ত্র")
        w4 = ("পড়ছে", "লিখছে", "গাইছে", "আঁকছে", "বলছে", "শুনছে", "ভাবছে", "খুঁজছে", "দেখছে", "শিখছে", "জানছে", "বুঝছে", "গড়ছে", "চলছে", "আনছে", "রাখছে", "দিচ্ছে", "নিচ্ছে", "পাচ্ছে")
        w5 = ("সকালে", "দুপুরে", "বিকেলে", "সন্ধ্যায়", "রাতে", "বসন্তে", "বর্ষায়", "শরতে", "হেমন্তে", "শীতে", "গ্রীষ্মে", "ভোরে", "প্রভাতে")
        _sent = lambda gid, s: f"{w5[(gid*11+s*13)%len(w5)]} {w1[(gid+s*3)%len(w1)]} {w2[(gid*3+s*5)%len(w2)]} ও {w2[(gid*17+s*9)%len(w2)]} ঘুরে {w3[(gid*5+s*7)%len(w3)]} আর {w3[(gid*13+s*2)%len(w3)]} {w4[(gid*7+s*11)%len(w4)]}।"

        decoded, dec_cnt, skipped, yt_cnt = [], 0, 0, 0
        for sh in range(47):
            rows = (
                [{"id": f"s{sh:02d}_d9_{j:03d}", "file_path": f"studio/d9/utt_{sh*31+j:05d}.wav", "transcription": _sent(sh * 31 + j, 1), "_true_spk": "d9", "_f0": 214.0 + (j % 5) * 0.8, "_sc": 1840.0 + (j % 4) * 10.0, "_mfcc": [1.4, -0.6, 0.3, 0.1]} for j in range(22)]
                + [{"id": f"s{sh:02d}_d1_{j:03d}", "file_path": f"studio/d1/utt_{sh*31+j:05d}.wav", "transcription": _sent(sh * 31 + j, 2), "_true_spk": "d1", "_f0": 124.0 + (j % 5) * 0.7, "_sc": 1210.0 + (j % 4) * 9.0, "_mfcc": [-1.3, 0.7, -0.4, 0.2]} for j in range(23)]
                + [{"id": f"s{sh:02d}_{s}_{j:03d}", "file_path": f"studio/{s}/utt_{j:04d}.wav", "transcription": f"অন্য বক্তার বাক্য শার্ড {sh} ক্রম {j} যা ডিকোড হবে না।", "_true_spk": s} for j in range(40) for s in ["d21" if f"d{2+(j%18)}" == "d9" else f"d{2+(j%18)}"]]
                + [{"id": f"s{sh:02d}_yt_{j}", "file_path": f"youtube/{'d9' if j%2==0 else 'd1'}/yt_{j:04d}.wav", "transcription": "ইউটিউব নমুনা অবশ্যই আগে বাদ পড়বে।", "_true_spk": "yt"} for j in range(4)]
            )
            keep_idx, stats = prefilter_subak_metadata_rows(rows, preferred_bd_speakers=pref)
            skipped += stats["speaker_skipped"]; yt_cnt += stats["youtube_excluded"]
            for idx in keep_idx:
                r = rows[idx]; dec_cnt += 1
                self.assertIn(r["_true_spk"], ("d9", "d1"))
                decoded.append({"id": r["id"], "file_path": r["file_path"], "text": r["transcription"], "origin": "SUBAK.KO", "median_f0_hz": r["_f0"], "spectral_centroid_hz": r["_sc"], "mfcc": r["_mfcc"]})

        self.assertEqual((yt_cnt, skipped, dec_cnt), (47 * 4, 47 * 40, 47 * 45))
        sel = select_dominant_subak_speakers(decoded, min_bd_clips=200, target_bd_clips=0, preferred_bd_speakers=pref)
        self.assertEqual((sel["summary"]["bd_female"]["speaker_key"], sel["summary"]["bd_male"]["speaker_key"], sel["summary"]["bd_female"]["count"], sel["summary"]["bd_male"]["count"], sel["summary"]["bd_female"]["selection_mode"], sel["summary"]["bd_male"]["selection_mode"]), ("d9", "d1", 47 * 22, 47 * 23, "metadata", "metadata"))

        bn_in = [{"id": f"in_f_{i}", "voice_id": "in_female", "text": _sent(i + 5000, 3), "origin": "IndicTTS_Bengali"} for i in range(60)] + [{"id": f"in_m_{i}", "voice_id": "in_male", "text": _sent(i + 8000, 4), "origin": "IndicTTS_Bengali"} for i in range(60)]
        splits, audit = split_multi_locale_leakage_free(bn_in, sel["bd_female"][:100] + sel["bd_male"][:100])
        self.assertEqual((audit["status"], audit["violations"]), ("CLEAN", 0))
        self.assertTrue(len(splits["train"]) > 180 and len(splits["validation"]) > 0 and len(splits["test"]) > 0)


class TestWorstVoiceAwareTailSWA(unittest.TestCase):
    def test_worst_voice_swa_formula_and_ranking_penalizes_bd_female_overfit(self) -> None:
        bal = {"per_voice_val_mel": {"in_female": 0.46, "in_male": 0.46, "bd_female": 0.48, "bd_male": 0.46}}
        ovf = {"per_voice_val_mel": {"in_female": 0.40, "in_male": 0.40, "bd_female": 0.64, "bd_male": 0.40}}
        self.assertAlmostEqual(compute_swa_score(bal, ranking_mode="worst_voice_mel"), 0.465 + 0.5 * 0.48, places=6)
        self.assertAlmostEqual(compute_swa_score(ovf, ranking_mode="worst_voice_mel"), 0.460 + 0.5 * 0.64, places=6)
        self.assertLess(compute_swa_score(bal, ranking_mode="worst_voice_mel"), compute_swa_score(ovf, ranking_mode="worst_voice_mel"))

        hist = [
            {"local_step": s, "per_voice_val_mel": {"in_female": v, "in_male": v2, "bd_female": bf, "bd_male": v}}
            for s, v, v2, bf in ((14000, .35, .35, .36), (15000, .36, .36, .37), (16000, .46, .46, .48), (17000, .45, .45, .47), (18000, .44, .44, .46), (19000, .45, .45, .48), (20000, .46, .45, .49), (21000, .41, .41, .62), (22000, .40, .40, .66), (23000, .39, .39, .70), (24000, .39, .38, .72))
        ]
        top5 = select_swa_candidates(hist, total_steps=24000, swa_start_frac=0.65, top_k=5, ranking_mode="worst_voice_mel")
        self.assertEqual([c["local_step"] for c in top5], [18000, 17000, 19000, 16000, 20000])
        self.assertTrue(all(c["local_step"] >= 15600 and c["local_step"] not in (21000, 22000, 23000, 24000) for c in top5))


class TestExpVoice006DryRunCLI(unittest.TestCase):
    def test_exp_voice_006_h100_dry_run_cli(self) -> None:
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_voice_v21.py"), "--preset", "exp_voice_006_h100", "--dry-run"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        pl = json.loads(proc.stdout)
        plan = pl["plan"]
        self.assertEqual((pl["mode"], plan["experiment_id"], plan["max_subak_train_shards"], plan["metadata_prefilter_bd_speakers"], plan["variants"]["lite_v2"]["schedule"]["total_steps"], plan["variants"]["pro_a_sf_plus"]["schedule"]["total_steps"], plan["variants"]["lite_v2"]["schedule"]["gan_start"], plan["variants"]["pro_a_sf_plus"]["schedule"]["gan_start"], pl["prefilter_self_check"]["ok"], pl["worst_voice_swa_self_check"]["ok"], pl["utf8_decoder_self_check"]["ok"], pl["gates_self_check"]["passed"], pl["leakage_self_check"]["violations"]), ("dry_run", "EXP-VOICE-006", 47, True, 24000, 22000, 15000, 14000, True, True, True, True, 0))


if __name__ == "__main__":
    unittest.main()
