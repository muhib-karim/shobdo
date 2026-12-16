"""Pure-Python binary ONNX Protobuf graph, tensor-precision, compression & EP compatibility analyzer."""

from __future__ import annotations
from collections import Counter
import hashlib
from pathlib import Path
from typing import Any

ONNX_DTYPE_NAMES: dict[int, str] = {
    0: "UNDEFINED", 1: "FLOAT32", 2: "UINT8", 3: "INT8", 4: "UINT16", 5: "INT16", 6: "INT32",
    7: "INT64", 8: "STRING", 9: "BOOL", 10: "FLOAT16", 11: "DOUBLE", 12: "UINT32", 13: "UINT64", 16: "BFLOAT16",
}
ONNX_DTYPE_BYTES: dict[int, int] = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2, 11: 8, 12: 4, 13: 8, 16: 2}
SHIPPED_V1_SHARDS: tuple[dict[str, str], ...] = (
    {"file": "shobdo-voice-v2-lite-int8.onnx", "family": "voice", "label": "Voice v2 Lite"},
    {"file": "shobdo-voice-v2-pro-int8.onnx", "family": "voice", "label": "Voice v2 Pro-A"},
    {"file": "shobdo-sense-encoder-int8.onnx", "family": "sense", "label": "Sense v2 Enc"},
    {"file": "shobdo-sense-decoder-int8.onnx", "family": "sense", "label": "Sense v2 Dec"},
    {"file": "shobdo-ear-fc22-int8.onnx", "family": "ear", "label": "Ear v1.3 FC22"},
    {"file": "shobdo-read-det-int8.onnx", "family": "read", "label": "Read v2.1 Det"},
    {"file": "shobdo-read-rec-int8.onnx", "family": "read", "label": "Read v2.1 Rec"},
)


def _read_varint(buf: memoryview | bytes, pos: int, end: int) -> tuple[int, int]:
    val = sh = 0
    while pos < end:
        b = buf[pos]; pos += 1; val |= (b & 0x7F) << sh
        if not (b & 0x80): return val, pos
        if (sh := sh + 7) > 70: raise ValueError("Malformed protobuf varint (>70 bits)")
    raise ValueError("Truncated protobuf varint")


def _skip_field(buf: memoryview | bytes, pos: int, end: int, wt: int) -> int:
    if wt == 0: return _read_varint(buf, pos, end)[1]
    if wt == 1: return pos + 8
    if wt == 2: ln, pos = _read_varint(buf, pos, end); return pos + ln
    if wt == 5: return pos + 4
    raise ValueError(f"Unsupported protobuf wire type {wt}")


def _parse_node_proto(buf: memoryview, pos: int, end: int) -> tuple[str, str]:
    name = op_type = ""
    while pos < end:
        tag, pos = _read_varint(buf, pos, end); fn, wt = tag >> 3, tag & 7
        if wt == 2 and fn in (3, 4):
            ln, pos = _read_varint(buf, pos, end); chunk = bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace"); pos += ln
            if fn == 3: name = chunk
            else: op_type = chunk
        else: pos = _skip_field(buf, pos, end, wt)
    return op_type, name


def _parse_tensor_proto(buf: memoryview, pos: int, end: int) -> dict[str, Any]:
    dims: list[int] = []
    data_type, name, raw_b, typed_b = 0, "", 0, 0
    while pos < end:
        tag, pos = _read_varint(buf, pos, end); fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 0: d, pos = _read_varint(buf, pos, end); dims.append(d)
        elif fn == 1 and wt == 2:
            ln, pos = _read_varint(buf, pos, end); se = pos + ln
            while pos < se: d, pos = _read_varint(buf, pos, se); dims.append(d)
        elif fn == 2 and wt == 0: data_type, pos = _read_varint(buf, pos, end)
        elif fn == 8 and wt == 2: ln, pos = _read_varint(buf, pos, end); name = bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace"); pos += ln
        elif fn == 9 and wt == 2: ln, pos = _read_varint(buf, pos, end); raw_b += ln; pos += ln
        elif fn in (4, 5, 7, 10, 11):
            if wt == 2: ln, pos = _read_varint(buf, pos, end); typed_b += ln; pos += ln
            elif wt in (1, 5): sz = 8 if wt == 1 else 4; typed_b += sz; pos += sz
            elif wt == 0: _, pos = _read_varint(buf, pos, end); typed_b += 4
            else: pos = _skip_field(buf, pos, end, wt)
        else: pos = _skip_field(buf, pos, end, wt)
    numel = 1
    for d in dims: numel *= max(1, int(d))
    if not dims: numel = 1 if (raw_b > 0 or typed_b > 0) else 0
    bsz = raw_b if raw_b > 0 else (typed_b if typed_b > 0 else numel * ONNX_DTYPE_BYTES.get(data_type, 4))
    return {"name": name, "dims": dims, "numel": int(numel), "data_type": int(data_type),
            "dtype": ONNX_DTYPE_NAMES.get(data_type, f"TYPE_{data_type}"), "bytes": int(bsz)}


def _parse_opset_import(buf: memoryview, pos: int, end: int) -> tuple[str, int]:
    dom, ver = "", 0
    while pos < end:
        tag, pos = _read_varint(buf, pos, end); fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 2: ln, pos = _read_varint(buf, pos, end); dom = bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace"); pos += ln
        elif fn == 2 and wt == 0: ver, pos = _read_varint(buf, pos, end)
        else: pos = _skip_field(buf, pos, end, wt)
    return dom, int(ver)


def analyze_onnx_shard(onnx_path: Path, *, family: str = "", label: str = "") -> dict[str, Any]:
    """Deeply inspect a binary ONNX model using pure-Python protobuf parsing."""
    raw = onnx_path.read_bytes(); mv = memoryview(raw); pos, end = 0, len(mv)
    ir_version, producer, opsets, op_counts, tensors, gi, go = 0, "", [], Counter(), [], 0, 0
    while pos < end:
        tag, pos = _read_varint(mv, pos, end); fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt == 0: ir_version, pos = _read_varint(mv, pos, end)
        elif fn == 2 and wt == 2: ln, pos = _read_varint(mv, pos, end); producer = bytes(mv[pos : pos + ln]).decode("utf-8", errors="replace"); pos += ln
        elif fn == 8 and wt == 2:
            ln, pos = _read_varint(mv, pos, end); d, v = _parse_opset_import(mv, pos, pos + ln)
            opsets.append({"domain": d or "ai.onnx", "version": v}); pos += ln
        elif fn == 7 and wt == 2:
            ln, pos = _read_varint(mv, pos, end); gp, ge = pos, pos + ln; pos = ge
            while gp < ge:
                gt, gp = _read_varint(mv, gp, ge); gf, gw = gt >> 3, gt & 7
                if gf == 1 and gw == 2:
                    nl, gp = _read_varint(mv, gp, ge); ot, _ = _parse_node_proto(mv, gp, gp + nl)
                    if ot: op_counts[ot] += 1
                    gp += nl
                elif gf == 5 and gw == 2: tl, gp = _read_varint(mv, gp, ge); tensors.append(_parse_tensor_proto(mv, gp, gp + tl)); gp += tl
                elif gf in (11, 12) and gw == 2:
                    vl, gp = _read_varint(mv, gp, ge); gp += vl
                    if gf == 11: gi += 1
                    else: go += 1
                else: gp = _skip_field(mv, gp, ge, gw)
        else: pos = _skip_field(mv, pos, end, wt)

    fb, db, dp = len(raw), Counter(), Counter()
    for t in tensors: db[t["dtype"]] += t["bytes"]; dp[t["dtype"]] += t["numel"]
    i8b, fp32b = db["INT8"] + db["UINT8"], db["FLOAT32"]
    fp16b, idxb = db["FLOAT16"] + db["BFLOAT16"], db["INT64"] + db["INT32"]
    ovhb = max(0, fb - sum(db.values()))
    i8p, fp32p = dp["INT8"] + dp["UINT8"], dp["FLOAT32"]
    flp = i8p + fp32p + dp["FLOAT16"] + dp["BFLOAT16"]
    th_fp32 = flp * 4 + idxb + ovhb
    ci, mnb = op_counts.get("ConvInteger", 0), op_counts.get("MatMulNBits", 0)
    sgm = sum(c for o, c in op_counts.items() if "sgm" in o.lower() or "sequence" in o.lower())
    qops = op_counts.get("DynamicQuantizeLinear", 0) + op_counts.get("MatMulInteger", 0) + op_counts.get("QLinearMatMul", 0)
    ok_base, ok_cap = (ci == 0 and mnb == 0), (ci == 0 and mnb == 0 and fb < 30_000_000)
    return {
        "file": onnx_path.name, "family": family, "label": label or onnx_path.stem, "sha256": hashlib.sha256(raw).hexdigest(),
        "ir_version": int(ir_version), "producer": producer, "opsets": opsets, "file_bytes": fb, "file_mb": round(fb / 1e6, 2),
        "under_30mb_cap": fb < 30_000_000, "graph_inputs": gi, "graph_outputs": go, "total_nodes": int(sum(op_counts.values())),
        "unique_op_types": len(op_counts), "initializer_count": len(tensors), "total_params": int(sum(dp.values())),
        "float_and_quant_params": int(flp), "int8_params": int(i8p), "fp32_params": int(fp32p),
        "quant_param_coverage_pct": round(100.0 * i8p / flp, 2) if flp > 0 else 0.0,
        "bytes_breakdown": {"int8_uint8": int(i8b), "fp32": int(fp32b), "fp16_bf16": int(fp16b), "int32_int64": int(idxb), "graph_overhead": int(ovhb)},
        "theoretical_fp32_mb": round(th_fp32 / 1e6, 2), "compression_ratio_x": round(th_fp32 / max(1, fb), 2),
        "forbidden_ops": {"ConvInteger": int(ci), "MatMulNBits": int(mnb), "SGM": int(sgm)},
        "quant_ops": {"total": int(qops), "DynamicQuantizeLinear": int(op_counts.get("DynamicQuantizeLinear", 0)),
                      "MatMulInteger": int(op_counts.get("MatMulInteger", 0)), "MatMul_fp32": int(op_counts.get("MatMul", 0)), "Conv_fp32": int(op_counts.get("Conv", 0))},
        "ep_compatibility": {"wasm_simd": ok_cap, "webgpu_or_wasm_fallback": ok_cap, "android_xnnpack": ok_base, "ios_coreml_or_xnnpack": ok_base, "cpu_universal": ok_base},
        "top_ops": [{"op_type": o, "count": int(c)} for o, c in op_counts.most_common(10)],
        "top_tensors": [{"name": t["name"], "dims": t["dims"], "dtype": t["dtype"], "kb": round(t["bytes"] / 1000.0, 2)} for t in sorted(tensors, key=lambda x: x["bytes"], reverse=True)[:5]],
    }


def run_suite_onnx_graph_audit(models_dir: Path) -> dict[str, Any]:
    """Audit all 7 shipped v1.0.0 ONNX shards and compute aggregate roofline/precision statistics."""
    shards = []
    for sp in SHIPPED_V1_SHARDS:
        if not (p := models_dir / sp["file"]).is_file(): raise FileNotFoundError(f"Missing shipped ONNX shard: {p}")
        shards.append(analyze_onnx_shard(p, family=sp["family"], label=sp["label"]))
    tb = sum(s["file_bytes"] for s in shards); tfm = round(sum(s["theoretical_fp32_mb"] for s in shards), 2)
    tp, tip = sum(s["float_and_quant_params"] for s in shards), sum(s["int8_params"] for s in shards)
    return {
        "schema_version": 1, "models_dir": "web/models", "shards_count": len(shards),
        "summary": {
            "total_onnx_bytes": tb, "total_onnx_mb": round(tb / 1e6, 2), "theoretical_fp32_mb": tfm,
            "suite_compression_ratio_x": round((tfm * 1e6) / max(1, tb), 2), "max_shard_mb": max(s["file_mb"] for s in shards),
            "all_under_30mb": all(s["under_30mb_cap"] for s in shards), "total_nodes": sum(s["total_nodes"] for s in shards),
            "total_params": tp, "total_int8_params": tip, "suite_quant_param_coverage_pct": round(100.0 * tip / max(1, tp), 2),
            "total_int8_weight_mb": round(sum(s["bytes_breakdown"]["int8_uint8"] for s in shards) / 1e6, 2),
            "total_fp32_weight_mb": round(sum(s["bytes_breakdown"]["fp32"] for s in shards) / 1e6, 2),
            "total_conv_integer": sum(s["forbidden_ops"]["ConvInteger"] for s in shards),
            "total_matmul_nbits": sum(s["forbidden_ops"]["MatMulNBits"] for s in shards),
            "total_sgm": sum(s["forbidden_ops"]["SGM"] for s in shards),
            "all_ep_universal": all(all(s["ep_compatibility"].values()) for s in shards),
        },
        "shards": shards,
    }
