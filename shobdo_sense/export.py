"""ONNX graph canonicalization, tied INT8 decoder embedding rewrite, and dynamic-batch export for Shobdo Sense."""

from __future__ import annotations

import hashlib
import json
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


def validate_sense_export_bundle(files_and_ops: dict[str, tuple[int, list[str]]], mode: str = "pure_int8") -> dict:
    """Fail-closed size & op-set validator for Sense v2 Pure-INT8 (<=49 MB) and opt-in Q4 (<=47 MB)."""
    max_total = 49_000_000 if mode == "pure_int8" else 47_000_000
    total = 0
    for fname, (size_bytes, op_types) in files_and_ops.items():
        if size_bytes >= MAX_EDGE_FILE_BYTES:
            raise ValueError(f"Sense artifact {fname} exceeds 30 MB edge cap: {size_bytes:,} bytes")
        if mode == "pure_int8":
            forbidden = [op for op in op_types if op in ("MatMulNBits", "ConvInteger")]
            if forbidden:
                raise ValueError(f"Pure-INT8 Sense artifact {fname} contains disallowed ops: {forbidden}")
        total += int(size_bytes)
    if total > max_total:
        raise ValueError(f"Sense {mode} bundle exceeds {max_total / 1e6:.0f} MB cap: {total:,} bytes")
    return {"ok": True, "mode": mode, "files": len(files_and_ops), "total_bytes": total, "total_mb": round(total / 1e6, 2)}


def make_onnx_decoder(export_dir: Path, cfg: SenseConfig, sp: spm.SentencePieceProcessor, threads: int = 1):
    """Build a reusable INT8 ONNX decoder delegating directly to shobdo.SenseONNX (single source of truth)."""
    from shobdo import SenseONNX

    engine = SenseONNX(export_dir, threads=threads)

    def decode(text: str, mode: str, max_steps: int = 120, return_stats: bool = False, beam_size: int = 1, length_penalty: float = 1.0):
        t0 = time.perf_counter()
        out = engine.run(text, mode=mode, max_new_tokens=max_steps, mix_bias=1.5, beam_size=beam_size, length_penalty=length_penalty)
        ms = (time.perf_counter() - t0) * 1000.0
        if not return_stats:
            return out
        ntok = len(sp.encode(out, out_type=int)) if sp is not None else max(len(out.split()), 1)
        return out, ms, ntok

    return decode


def _canonicalize_onnx_weights(onnx_path: Path) -> None:
    """Bypass Identity wrappers around shared looped weights and deduplicate identical initializers."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    id_map = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity"}

    def resolve(name: str) -> str:
        seen = set()
        while name in id_map and name not in seen:
            seen.add(name)
            name = id_map[name]
        return name

    for n in m.graph.node:
        for i, inp in enumerate(n.input):
            n.input[i] = resolve(inp)
    g_outs = {o.name for o in m.graph.output}
    kept = [n for n in m.graph.node if not (n.op_type == "Identity" and n.output[0] not in g_outs)]
    used = {inp for n in kept for inp in n.input} | g_outs
    seen_hash, dedup, final_inits = {}, {}, []
    for t in m.graph.initializer:
        if t.name not in used:
            continue
        arr = numpy_helper.to_array(t)
        key = (str(arr.dtype), arr.shape, hashlib.sha256(arr.tobytes()).hexdigest())
        if key in seen_hash:
            dedup[t.name] = seen_hash[key]
        else:
            seen_hash[key] = t.name
            final_inits.append(t)
    for n in kept:
        for i, inp in enumerate(n.input):
            if inp in dedup:
                n.input[i] = dedup[inp]
    del m.graph.node[:]
    m.graph.node.extend(kept)
    del m.graph.initializer[:]
    m.graph.initializer.extend(final_inits)
    onnx.save(m, str(onnx_path))


def _tie_decoder_embedding_int8(dec_int8_path: Path, c: SenseConfig) -> None:
    """Share lm_head's per-channel INT8 weight with tgt_emb Gather to eliminate the 16.8 MB FP32 duplicate."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(dec_int8_path))
    inits = {t.name: t for t in m.graph.initializer}
    if "model.tgt_emb.weight" not in inits:
        return
    lm = next((n for n in m.graph.node if n.op_type == "MatMulInteger" and n.input[1] in inits and list(inits[n.input[1]].dims) == [c.d_model, c.tgt_vocab_size]), None)
    if lm is None:
        return
    w_q, w_zp, w_sc = lm.input[1], lm.input[3], lm.input[1].removesuffix("_quantized") + "_scale"
    sc_init, zp_init = inits.get(w_sc), inits.get(w_zp)
    if sc_init is None or zp_init is None:
        return
    g_idx = next(i for i, n in enumerate(m.graph.node) if n.op_type == "Gather" and n.input[0] == "model.tgt_emb.weight")
    tok_in, out_name, mk = m.graph.node[g_idx].input[1], m.graph.node[g_idx].output[0], helper.make_node
    repl = [
        mk("Gather", [w_q, tok_in], ["emb_q_raw"], axis=1),
        mk("Transpose", ["emb_q_raw"], ["emb_q_t"], perm=[1, 2, 0]),
        mk("Cast", ["emb_q_t"], ["emb_q_f"], to=TensorProto.FLOAT),
    ]
    zp_1d, sc_1d = len(zp_init.dims) == 1, len(sc_init.dims) == 1
    repl += (
        [mk("Gather", [w_zp, tok_in], ["emb_zp_raw"], axis=0), mk("Cast", ["emb_zp_raw"], ["emb_zp_f"], to=TensorProto.FLOAT), mk("Unsqueeze", ["emb_zp_f", "emb_unsq_axis"], ["emb_zp_u"])]
        if zp_1d
        else [mk("Cast", [w_zp], ["emb_zp_f"], to=TensorProto.FLOAT)]
    )
    if sc_1d:
        repl += [mk("Gather", [w_sc, tok_in], ["emb_sc_raw"], axis=0), mk("Unsqueeze", ["emb_sc_raw", "emb_unsq_axis"], ["emb_sc_u"])]
    if zp_1d or sc_1d:
        m.graph.initializer.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name="emb_unsq_axis"))
    repl += [mk("Sub", ["emb_q_f", "emb_zp_u" if zp_1d else "emb_zp_f"], ["emb_centered"]), mk("Mul", ["emb_centered", "emb_sc_u" if sc_1d else w_sc], [out_name])]
    nodes = list(m.graph.node)
    nodes[g_idx : g_idx + 1] = repl
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    kept_inits = [t for t in m.graph.initializer if t.name != "model.tgt_emb.weight"]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept_inits)
    onnx.save(m, str(dec_int8_path))


def export_int8_onnx(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, export_dir: Path) -> dict:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    export_dir.mkdir(parents=True, exist_ok=True)
    model, c = model.cpu().eval(), model.config

    def _export_quant(wrap, args, fp32: Path, int8: Path, ins, outs, dyn, pre=None, post=None):
        with torch.no_grad():
            torch.onnx.export(wrap, args, str(fp32), input_names=ins, output_names=outs, dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
        if pre:
            pre(fp32)
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul"])
        if post:
            post(int8)
        onnx.checker.check_model(str(int8))
        fp32.unlink(missing_ok=True)

    dummy_s, dummy_past = 24, 4
    s_ids = torch.randint(1, c.src_vocab_size, (1, dummy_s), dtype=torch.long)
    s_feats, s_mask = torch.zeros((1, dummy_s, c.feature_dim)), torch.ones((1, dummy_s))
    mk_names = lambda pfx: [f"{pfx}_{kv}_{i}" for i in range(c.dec_layers) for kv in ("k", "v")]
    cross_n, past_n, pres_n = mk_names("cross"), mk_names("past"), mk_names("present")
    enc_int8, dec_int8 = export_dir / "shobdo-sense-encoder-int8.onnx", export_dir / "shobdo-sense-decoder-int8.onnx"
    _export_quant(
        EncoderOnnxWrapper(model).eval(), (s_ids, s_feats, s_mask), export_dir / "encoder_fp32.onnx", enc_int8,
        ["src_ids", "src_feats", "src_mask"], cross_n,
        {"src_ids": {1: "src_len"}, "src_feats": {1: "src_len"}, "src_mask": {1: "src_len"}, **{k: {2: "src_len"} for k in cross_n}},
        pre=_canonicalize_onnx_weights, post=_canonicalize_onnx_weights,
    )
    cross_t = [torch.randn(1, c.dec_n_heads, dummy_s, c.dec_d_kv) for _ in cross_n]
    dummy_b = 2
    past_t = [torch.randn(dummy_b, c.dec_n_heads, dummy_past, c.dec_d_kv) for _ in past_n]
    _export_quant(
        DecoderStepOnnxWrapper(model).eval(), (torch.zeros((dummy_b, 1), dtype=torch.long), torch.tensor([0], dtype=torch.long), s_mask, *cross_t, *past_t),
        export_dir / "decoder_fp32.onnx", dec_int8, ["token_id", "step_pos", "src_mask", *cross_n, *past_n], ["logits", *pres_n],
        {"token_id": {0: "beam"}, "logits": {0: "beam"}, "src_mask": {1: "src_len"}, **{k: {2: "src_len"} for k in cross_n}, **{k: {0: "beam", 2: "past_len"} for k in past_n}, **{k: {0: "beam", 2: "total_len"} for k in pres_n}},
        post=lambda p: _tie_decoder_embedding_int8(p, c),
    )

    export_tokenizer_json(sp, export_dir / "shobdo-sense-tokenizer.json")
    es, ds = enc_int8.stat().st_size, dec_int8.stat().st_size
    schema_ver = 2 if c.src_vocab_size >= 197 else 1
    meta = {
        "model": "shobdo-sense", "version": "0.3", "config": c.to_dict(), "frontend": frontend_meta(schema_ver),
        "encoder_file": enc_int8.name, "decoder_file": dec_int8.name, "tokenizer_file": "shobdo-sense-tokenizer.json",
        "encoder_mb": round(es / 1e6, 2), "decoder_mb": round(ds / 1e6, 2), "total_mb": round((es + ds) / 1e6, 2),
    }
    if schema_ver == 2:
        meta["version"] = "2.3" if getattr(c, "use_region_cond", False) else "2.0"
    (export_dir / "shobdo-sense-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    onnx_decode, parity, tot_ms, tot_tok = make_onnx_decoder(export_dir, c, sp, threads=1), [], 0.0, 0
    for mode, text in ((MODE_BN, "ami banglay gan gai"), (MODE_MIX, "kal amar office e meeting ache"), (MODE_DIALECT, "তোর নাম কিতা?"), (MODE_FIX, "আমি আজ সকালে বারি যাব।")):
        pt_out = predict_one(model, sp, text, mode, torch.device("cpu"), beam_size=1)
        ox_out, ms, ntok = onnx_decode(text, mode, max_steps=96, return_stats=True)
        tot_ms += ms
        tot_tok += max(ntok, 1)
        parity.append({"mode": mode, "src": text, "pytorch": pt_out, "onnx_int8": ox_out, "latency_ms": round(ms, 1)})
    meta["cpu_1t_tokens_per_sec"], meta["parity_probes"] = round(tot_tok / max(tot_ms / 1000.0, 1e-6), 1), parity
    (export_dir / "shobdo-sense-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta
