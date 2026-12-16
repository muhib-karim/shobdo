"""ONNX graph canonicalization, tied INT8 decoder embedding rewrite, and dynamic-batch export for Shobdo Sense."""

from __future__ import annotations

from pathlib import Path
import time

from shobdo_sense.dataset import export_tokenizer_json
from shobdo_sense.eval import predict_one
from shobdo_sense.frontend import MODE_BN, MODE_DIALECT, MODE_FIX, MODE_MIX, frontend_meta

try:
    import numpy as np
except ImportError:
    np = None
try:
    import sentencepiece as spm
except ImportError:
    spm = None
try:
    import torch
    from shobdo_sense.model import DecoderStepOnnxWrapper, EncoderOnnxWrapper, SenseConfig, ShobdoSenseModel
except ImportError:
    torch = DecoderStepOnnxWrapper = EncoderOnnxWrapper = SenseConfig = ShobdoSenseModel = None

MAX_EDGE_FILE_BYTES = 30_000_000


def _canonicalize_onnx_weights(onnx_path: Path) -> None:
    from shobdo._core import dedup_canonicalize_onnx
    dedup_canonicalize_onnx(onnx_path)


def validate_sense_export_bundle(files_and_ops: dict[str, tuple[int, list[str]]], mode: str = "pure_int8") -> dict:
    from shobdo._core import validate_onnx_ops
    max_total, total = 49_000_000 if mode == "pure_int8" else 47_000_000, 0
    for fname, (size_bytes, op_types) in files_and_ops.items():
        if size_bytes >= MAX_EDGE_FILE_BYTES:
            raise ValueError(f"Sense artifact {fname} exceeds 30 MB edge cap: {size_bytes:,} bytes")
        if mode == "pure_int8" and not validate_onnx_ops(op_types, raise_on_fail=False)["ops_ok"]:
            raise ValueError(f"Pure-INT8 Sense artifact {fname} contains disallowed ops")
        total += int(size_bytes)
    if total > max_total:
        raise ValueError(f"Sense {mode} bundle exceeds {max_total / 1e6:.0f} MB cap: {total:,} bytes")
    return {"ok": True, "mode": mode, "files": len(files_and_ops), "total_bytes": total, "total_mb": round(total / 1e6, 2)}


def make_onnx_decoder(export_dir: Path, cfg: SenseConfig, sp: spm.SentencePieceProcessor, threads: int = 1):
    from shobdo import SenseONNX
    engine = SenseONNX(export_dir, threads=threads)

    def decode(text: str, mode: str, max_steps: int = 120, return_stats: bool = False, beam_size: int = 1, length_penalty: float = 1.0):
        t0 = time.perf_counter()
        out = engine.run(text, mode=mode, max_new_tokens=max_steps, mix_bias=1.5, beam_size=beam_size, length_penalty=length_penalty)
        ms = (time.perf_counter() - t0) * 1000.0
        return out if not return_stats else (out, ms, len(sp.encode(out, out_type=int)) if sp is not None else max(len(out.split()), 1))
    return decode


def _tie_decoder_embedding_int8(dec_int8_path: Path, c: SenseConfig) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(dec_int8_path))
    inits = {t.name: t for t in m.graph.initializer}
    lm = next((n for n in m.graph.node if n.op_type == "MatMulInteger" and n.input[1] in inits and list(inits[n.input[1]].dims) == [c.d_model, c.tgt_vocab_size]), None) if "model.tgt_emb.weight" in inits else None
    if lm is None or not (sc_init := inits.get(w_sc := lm.input[1].removesuffix("_quantized") + "_scale")) or not (zp_init := inits.get(w_zp := lm.input[3])):
        return
    w_q = lm.input[1]
    g_idx = next(i for i, n in enumerate(m.graph.node) if n.op_type == "Gather" and n.input[0] == "model.tgt_emb.weight")
    tok_in, out_name, mk = m.graph.node[g_idx].input[1], m.graph.node[g_idx].output[0], helper.make_node
    zp_1d, sc_1d = len(zp_init.dims) == 1, len(sc_init.dims) == 1
    repl = [mk("Gather", [w_q, tok_in], ["emb_q_raw"], axis=1), mk("Transpose", ["emb_q_raw"], ["emb_q_t"], perm=[1, 2, 0]), mk("Cast", ["emb_q_t"], ["emb_q_f"], to=TensorProto.FLOAT)]
    repl += ([mk("Gather", [w_zp, tok_in], ["emb_zp_raw"], axis=0), mk("Cast", ["emb_zp_raw"], ["emb_zp_f"], to=TensorProto.FLOAT), mk("Unsqueeze", ["emb_zp_f", "emb_unsq_axis"], ["emb_zp_u"])] if zp_1d else [mk("Cast", [w_zp], ["emb_zp_f"], to=TensorProto.FLOAT)])
    if sc_1d:
        repl += [mk("Gather", [w_sc, tok_in], ["emb_sc_raw"], axis=0), mk("Unsqueeze", ["emb_sc_raw", "emb_unsq_axis"], ["emb_sc_u"])]
    if zp_1d or sc_1d:
        m.graph.initializer.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name="emb_unsq_axis"))
    repl += [mk("Sub", ["emb_q_f", "emb_zp_u" if zp_1d else "emb_zp_f"], ["emb_centered"]), mk("Mul", ["emb_centered", "emb_sc_u" if sc_1d else w_sc], [out_name])]
    nodes = list(m.graph.node); nodes[g_idx : g_idx + 1] = repl
    del m.graph.node[:]; m.graph.node.extend(nodes)
    kept = [t for t in m.graph.initializer if t.name != "model.tgt_emb.weight"]
    del m.graph.initializer[:]; m.graph.initializer.extend(kept)
    onnx.save(m, str(dec_int8_path))


def export_int8_onnx(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, export_dir: Path) -> dict:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    export_dir.mkdir(parents=True, exist_ok=True)
    model, c = model.cpu().eval(), model.config

    def _export_quant(wrap, args, fp32: Path, int8: Path, ins, outs, dyn, pre=None, post=None):
        with torch.no_grad():
            torch.onnx.export(wrap, args, str(fp32), input_names=ins, output_names=outs, dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
        if pre: pre(fp32)
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul"])
        if post: post(int8)
        onnx.checker.check_model(str(int8)); fp32.unlink(missing_ok=True)

    dummy_s, dummy_past, mk_names = 24, 4, lambda p: [f"{p}_{kv}_{i}" for i in range(c.dec_layers) for kv in ("k", "v")]
    s_ids, s_feats, s_mask = torch.randint(1, c.src_vocab_size, (1, dummy_s)), torch.zeros((1, dummy_s, c.feature_dim)), torch.ones((1, dummy_s))
    cross_n, past_n, pres_n = mk_names("cross"), mk_names("past"), mk_names("present")
    enc_int8, dec_int8 = export_dir / "shobdo-sense-encoder-int8.onnx", export_dir / "shobdo-sense-decoder-int8.onnx"
    _export_quant(EncoderOnnxWrapper(model).eval(), (s_ids, s_feats, s_mask), export_dir / "encoder_fp32.onnx", enc_int8, ["src_ids", "src_feats", "src_mask"], cross_n,
                  {"src_ids": {1: "src_len"}, "src_feats": {1: "src_len"}, "src_mask": {1: "src_len"}, **{k: {2: "src_len"} for k in cross_n}},
                  pre=_canonicalize_onnx_weights, post=_canonicalize_onnx_weights)
    _export_quant(DecoderStepOnnxWrapper(model).eval(), (torch.zeros((2, 1), dtype=torch.long), torch.tensor([0]), s_mask, *[torch.randn(1, c.dec_n_heads, dummy_s, c.dec_d_kv) for _ in cross_n], *[torch.randn(2, c.dec_n_heads, dummy_past, c.dec_d_kv) for _ in past_n]),
                  export_dir / "decoder_fp32.onnx", dec_int8, ["token_id", "step_pos", "src_mask", *cross_n, *past_n], ["logits", *pres_n],
                  {"token_id": {0: "beam"}, "logits": {0: "beam"}, "src_mask": {1: "src_len"}, **{k: {2: "src_len"} for k in cross_n}, **{k: {0: "beam", 2: "past_len"} for k in past_n}, **{k: {0: "beam", 2: "total_len"} for k in pres_n}},
                  post=lambda p: _tie_decoder_embedding_int8(p, c))

    export_tokenizer_json(sp, export_dir / "shobdo-sense-tokenizer.json")
    es, ds, sv = enc_int8.stat().st_size, dec_int8.stat().st_size, (2 if c.src_vocab_size >= 197 else 1)
    meta = {"model": "shobdo-sense", "version": "0.3",
            "config": c.to_dict(), "frontend": frontend_meta(sv), "encoder_file": enc_int8.name, "decoder_file": dec_int8.name,
            "tokenizer_file": "shobdo-sense-tokenizer.json", "encoder_mb": round(es / 1e6, 2), "decoder_mb": round(ds / 1e6, 2), "total_mb": round((es + ds) / 1e6, 2)}
    if sv == 2:
        meta["version"] = "2.3" if getattr(c, "use_region_cond", False) else "2.0"
    onnx_decode, parity, tot_ms, tot_tok = make_onnx_decoder(export_dir, c, sp, threads=1), [], 0.0, 0
    for mode, text in ((MODE_BN, "ami banglay gan gai"), (MODE_MIX, "kal amar office e meeting ache"), (MODE_DIALECT, "তোর নাম কিতা?"), (MODE_FIX, "আমি আজ সকালে বারি যাব।")):
        pt_out = predict_one(model, sp, text, mode, torch.device("cpu"), beam_size=1)
        ox_out, ms, ntok = onnx_decode(text, mode, max_steps=96, return_stats=True)
        tot_ms += ms; tot_tok += max(ntok, 1)
        parity.append({"mode": mode, "src": text, "pytorch": pt_out, "onnx_int8": ox_out, "latency_ms": round(ms, 1)})
    meta["cpu_1t_tokens_per_sec"], meta["parity_probes"] = round(tot_tok / max(tot_ms / 1000.0, 1e-6), 1), parity
    from shobdo._core import write_strict_json
    write_strict_json(export_dir / "shobdo-sense-meta.json", meta)
    return meta
