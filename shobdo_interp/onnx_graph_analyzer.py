"""Pure-Python binary ONNX Protobuf graph, tensor-precision, compression & EP compatibility analyzer.

Zero third-party dependencies: parses real binary `.onnx` files (`ModelProto -> GraphProto ->
NodeProto & TensorProto`) directly from protobuf wire format so CI and edge tooling can inspect
exact FP32 vs INT8 weight bytes, parameter counts, compression ratios, top-K heaviest tensors,
opset histograms, and cross-runtime EP compatibility without installing `onnx`.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

# ONNX TensorProto.DataType enum (onnx.proto3)
ONNX_DTYPE_NAMES: dict[int, str] = {
    0: "UNDEFINED",
    1: "FLOAT32",
    2: "UINT8",
    3: "INT8",
    4: "UINT16",
    5: "INT16",
    6: "INT32",
    7: "INT64",
    8: "STRING",
    9: "BOOL",
    10: "FLOAT16",
    11: "DOUBLE",
    12: "UINT32",
    13: "UINT64",
    16: "BFLOAT16",
}

ONNX_DTYPE_BYTES: dict[int, int] = {
    1: 4,
    2: 1,
    3: 1,
    4: 2,
    5: 2,
    6: 4,
    7: 8,
    9: 1,
    10: 2,
    11: 8,
    12: 4,
    13: 8,
    16: 2,
}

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
    val = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed protobuf varint (>70 bits)")
    raise ValueError("Truncated protobuf varint")


def _skip_field(buf: memoryview | bytes, pos: int, end: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos, end)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _parse_node_proto(buf: memoryview, start: int, end: int) -> tuple[str, str]:
    """Extract (op_type, name) from ONNX NodeProto (field 3=name, field 4=op_type)."""
    pos = start
    name = ""
    op_type = ""
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num, wire_type = tag >> 3, tag & 7
        if wire_type == 2 and field_num in (3, 4):
            length, pos = _read_varint(buf, pos, end)
            chunk = bytes(buf[pos : pos + length]).decode("utf-8", errors="replace")
            pos += length
            if field_num == 3:
                name = chunk
            else:
                op_type = chunk
        else:
            pos = _skip_field(buf, pos, end, wire_type)
    return op_type, name


def _parse_tensor_proto(buf: memoryview, start: int, end: int) -> dict[str, Any]:
    """Extract dims, data_type, name, and payload bytes from ONNX TensorProto."""
    pos = start
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_bytes = 0
    typed_bytes = 0
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num, wire_type = tag >> 3, tag & 7
        if field_num == 1:  # repeated int64 dims (packed or unpacked)
            if wire_type == 0:
                d, pos = _read_varint(buf, pos, end)
                dims.append(d)
            elif wire_type == 2:
                length, pos = _read_varint(buf, pos, end)
                sub_end = pos + length
                while pos < sub_end:
                    d, pos = _read_varint(buf, pos, sub_end)
                    dims.append(d)
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        elif field_num == 2 and wire_type == 0:  # int32 data_type
            data_type, pos = _read_varint(buf, pos, end)
        elif field_num == 8 and wire_type == 2:  # string name
            length, pos = _read_varint(buf, pos, end)
            name = bytes(buf[pos : pos + length]).decode("utf-8", errors="replace")
            pos += length
        elif field_num == 9 and wire_type == 2:  # bytes raw_data
            length, pos = _read_varint(buf, pos, end)
            raw_bytes += length
            pos += length
        elif field_num in (4, 5, 7, 10, 11):  # float_data, int32_data, int64_data, double_data, uint64_data
            if wire_type == 2:
                length, pos = _read_varint(buf, pos, end)
                typed_bytes += length
                pos += length
            elif wire_type == 5:
                typed_bytes += 4
                pos += 4
            elif wire_type == 1:
                typed_bytes += 8
                pos += 8
            elif wire_type == 0:
                _, pos = _read_varint(buf, pos, end)
                typed_bytes += 4
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        else:
            pos = _skip_field(buf, pos, end, wire_type)

    numel = 1
    for d in dims:
        numel *= max(1, int(d))
    if not dims:
        numel = 1 if (raw_bytes > 0 or typed_bytes > 0) else 0
    elem_size = ONNX_DTYPE_BYTES.get(data_type, 4)
    byte_size = raw_bytes if raw_bytes > 0 else (typed_bytes if typed_bytes > 0 else numel * elem_size)
    return {
        "name": name,
        "dims": dims,
        "numel": int(numel),
        "data_type": int(data_type),
        "dtype": ONNX_DTYPE_NAMES.get(data_type, f"TYPE_{data_type}"),
        "bytes": int(byte_size),
    }


def _parse_opset_import(buf: memoryview, start: int, end: int) -> tuple[str, int]:
    pos = start
    domain = ""
    version = 0
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num, wire_type = tag >> 3, tag & 7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            domain = bytes(buf[pos : pos + length]).decode("utf-8", errors="replace")
            pos += length
        elif field_num == 2 and wire_type == 0:
            version, pos = _read_varint(buf, pos, end)
        else:
            pos = _skip_field(buf, pos, end, wire_type)
    return domain, int(version)


def analyze_onnx_shard(onnx_path: Path, *, family: str = "", label: str = "") -> dict[str, Any]:
    """Deeply inspect a binary ONNX model using pure-Python protobuf parsing."""
    raw = onnx_path.read_bytes()
    mv = memoryview(raw)
    pos = 0
    end = len(mv)

    ir_version = 0
    producer = ""
    opsets: list[dict[str, Any]] = []
    op_counts: Counter[str] = Counter()
    tensors: list[dict[str, Any]] = []
    graph_inputs = 0
    graph_outputs = 0

    while pos < end:
        tag, pos = _read_varint(mv, pos, end)
        field_num, wire_type = tag >> 3, tag & 7
        if field_num == 1 and wire_type == 0:  # ir_version
            ir_version, pos = _read_varint(mv, pos, end)
        elif field_num == 2 and wire_type == 2:  # producer_name
            length, pos = _read_varint(mv, pos, end)
            producer = bytes(mv[pos : pos + length]).decode("utf-8", errors="replace")
            pos += length
        elif field_num == 8 and wire_type == 2:  # opset_import
            length, pos = _read_varint(mv, pos, end)
            dom, ver = _parse_opset_import(mv, pos, pos + length)
            opsets.append({"domain": dom or "ai.onnx", "version": ver})
            pos += length
        elif field_num == 7 and wire_type == 2:  # GraphProto graph
            length, pos = _read_varint(mv, pos, end)
            g_pos, g_end = pos, pos + length
            pos = g_end
            while g_pos < g_end:
                gtag, g_pos = _read_varint(mv, g_pos, g_end)
                gf, gw = gtag >> 3, gtag & 7
                if gf == 1 and gw == 2:  # NodeProto node
                    nlen, g_pos = _read_varint(mv, g_pos, g_end)
                    op_type, _ = _parse_node_proto(mv, g_pos, g_pos + nlen)
                    if op_type:
                        op_counts[op_type] += 1
                    g_pos += nlen
                elif gf == 5 and gw == 2:  # TensorProto initializer
                    tlen, g_pos = _read_varint(mv, g_pos, g_end)
                    tensors.append(_parse_tensor_proto(mv, g_pos, g_pos + tlen))
                    g_pos += tlen
                elif gf == 11 and gw == 2:  # ValueInfoProto input
                    vlen, g_pos = _read_varint(mv, g_pos, g_end)
                    graph_inputs += 1
                    g_pos += vlen
                elif gf == 12 and gw == 2:  # ValueInfoProto output
                    vlen, g_pos = _read_varint(mv, g_pos, g_end)
                    graph_outputs += 1
                    g_pos += vlen
                else:
                    g_pos = _skip_field(mv, g_pos, g_end, gw)
        else:
            pos = _skip_field(mv, pos, end, wire_type)

    file_bytes = len(raw)
    dtype_bytes: Counter[str] = Counter()
    dtype_params: Counter[str] = Counter()
    for t in tensors:
        dtype_bytes[t["dtype"]] += t["bytes"]
        dtype_params[t["dtype"]] += t["numel"]

    int8_bytes = dtype_bytes["INT8"] + dtype_bytes["UINT8"]
    fp32_bytes = dtype_bytes["FLOAT32"]
    fp16_bytes = dtype_bytes["FLOAT16"] + dtype_bytes["BFLOAT16"]
    index_bytes = dtype_bytes["INT64"] + dtype_bytes["INT32"]
    total_weight_bytes = sum(dtype_bytes.values())
    overhead_bytes = max(0, file_bytes - total_weight_bytes)

    int8_params = dtype_params["INT8"] + dtype_params["UINT8"]
    fp32_params = dtype_params["FLOAT32"]
    float_like_params = int8_params + fp32_params + dtype_params["FLOAT16"] + dtype_params["BFLOAT16"]
    total_params = sum(dtype_params.values())
    quant_param_pct = round(100.0 * int8_params / float_like_params, 2) if float_like_params > 0 else 0.0
    theoretical_fp32_bytes = float_like_params * 4 + index_bytes + overhead_bytes
    compression_ratio = round(theoretical_fp32_bytes / max(1, file_bytes), 2)

    conv_integer = op_counts.get("ConvInteger", 0)
    matmul_nbits = op_counts.get("MatMulNBits", 0)
    sgm_nodes = sum(cnt for op, cnt in op_counts.items() if "sgm" in op.lower() or "sequence" in op.lower())
    quant_ops = op_counts.get("DynamicQuantizeLinear", 0) + op_counts.get("MatMulInteger", 0) + op_counts.get("QLinearMatMul", 0)

    # Cross-runtime Execution Provider compatibility derived strictly from parsed op_types
    ep_compat = {
        "wasm_simd": bool(conv_integer == 0 and matmul_nbits == 0 and file_bytes < 30_000_000),
        "webgpu_or_wasm_fallback": bool(conv_integer == 0 and matmul_nbits == 0 and file_bytes < 30_000_000),
        "android_xnnpack": bool(conv_integer == 0 and matmul_nbits == 0),
        "ios_coreml_or_xnnpack": bool(conv_integer == 0 and matmul_nbits == 0),
        "cpu_universal": bool(conv_integer == 0 and matmul_nbits == 0),
    }

    top_tensors = sorted(tensors, key=lambda x: x["bytes"], reverse=True)[:5]
    top_ops = [{"op_type": op, "count": int(cnt)} for op, cnt in op_counts.most_common(10)]

    return {
        "file": onnx_path.name,
        "family": family,
        "label": label or onnx_path.stem,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "ir_version": int(ir_version),
        "producer": producer,
        "opsets": opsets,
        "file_bytes": file_bytes,
        "file_mb": round(file_bytes / 1_000_000.0, 2),
        "under_30mb_cap": bool(file_bytes < 30_000_000),
        "graph_inputs": graph_inputs,
        "graph_outputs": graph_outputs,
        "total_nodes": int(sum(op_counts.values())),
        "unique_op_types": len(op_counts),
        "initializer_count": len(tensors),
        "total_params": int(total_params),
        "float_and_quant_params": int(float_like_params),
        "int8_params": int(int8_params),
        "fp32_params": int(fp32_params),
        "quant_param_coverage_pct": quant_param_pct,
        "bytes_breakdown": {
            "int8_uint8": int(int8_bytes),
            "fp32": int(fp32_bytes),
            "fp16_bf16": int(fp16_bytes),
            "int32_int64": int(index_bytes),
            "graph_overhead": int(overhead_bytes),
        },
        "theoretical_fp32_mb": round(theoretical_fp32_bytes / 1_000_000.0, 2),
        "compression_ratio_x": compression_ratio,
        "forbidden_ops": {
            "ConvInteger": int(conv_integer),
            "MatMulNBits": int(matmul_nbits),
            "SGM": int(sgm_nodes),
        },
        "quant_ops": {
            "total": int(quant_ops),
            "DynamicQuantizeLinear": int(op_counts.get("DynamicQuantizeLinear", 0)),
            "MatMulInteger": int(op_counts.get("MatMulInteger", 0)),
            "MatMul_fp32": int(op_counts.get("MatMul", 0)),
            "Conv_fp32": int(op_counts.get("Conv", 0)),
        },
        "ep_compatibility": ep_compat,
        "top_ops": top_ops,
        "top_tensors": [
            {
                "name": t["name"],
                "dims": t["dims"],
                "dtype": t["dtype"],
                "kb": round(t["bytes"] / 1000.0, 2),
            }
            for t in top_tensors
        ],
    }


def run_suite_onnx_graph_audit(models_dir: Path) -> dict[str, Any]:
    """Audit all 7 shipped v1.0.0 ONNX shards and compute aggregate roofline/precision statistics."""
    shards: list[dict[str, Any]] = []
    for spec in SHIPPED_V1_SHARDS:
        p = models_dir / spec["file"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing shipped ONNX shard: {p}")
        shards.append(analyze_onnx_shard(p, family=spec["family"], label=spec["label"]))

    total_bytes = sum(s["file_bytes"] for s in shards)
    total_fp32_mb = round(sum(s["theoretical_fp32_mb"] for s in shards), 2)
    total_params = sum(s["float_and_quant_params"] for s in shards)
    total_int8_params = sum(s["int8_params"] for s in shards)
    total_nodes = sum(s["total_nodes"] for s in shards)
    total_int8_bytes = sum(s["bytes_breakdown"]["int8_uint8"] for s in shards)
    total_fp32_bytes = sum(s["bytes_breakdown"]["fp32"] for s in shards)
    total_conv_int = sum(s["forbidden_ops"]["ConvInteger"] for s in shards)
    total_nbits = sum(s["forbidden_ops"]["MatMulNBits"] for s in shards)
    total_sgm = sum(s["forbidden_ops"]["SGM"] for s in shards)

    return {
        "schema_version": 1,
        "models_dir": "web/models",
        "shards_count": len(shards),
        "summary": {
            "total_onnx_bytes": total_bytes,
            "total_onnx_mb": round(total_bytes / 1_000_000.0, 2),
            "theoretical_fp32_mb": total_fp32_mb,
            "suite_compression_ratio_x": round((total_fp32_mb * 1_000_000.0) / max(1, total_bytes), 2),
            "max_shard_mb": max(s["file_mb"] for s in shards),
            "all_under_30mb": all(s["under_30mb_cap"] for s in shards),
            "total_nodes": total_nodes,
            "total_params": total_params,
            "total_int8_params": total_int8_params,
            "suite_quant_param_coverage_pct": round(100.0 * total_int8_params / max(1, total_params), 2),
            "total_int8_weight_mb": round(total_int8_bytes / 1_000_000.0, 2),
            "total_fp32_weight_mb": round(total_fp32_bytes / 1_000_000.0, 2),
            "total_conv_integer": total_conv_int,
            "total_matmul_nbits": total_nbits,
            "total_sgm": total_sgm,
            "all_ep_universal": all(all(s["ep_compatibility"].values()) for s in shards),
        },
        "shards": shards,
    }
