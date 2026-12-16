"""Cross-family mechanistic interpretability and edge quantization scaling laws for Shobdo."""

from __future__ import annotations
from array import array as std_array
from collections import Counter
from collections.abc import Mapping, Sequence
import math, struct
from pathlib import Path
from typing import Any
from .common import roy_vetterli_effective_rank

MAX_EDGE_FILE_BYTES = 30_000_000
INT8_THEORETICAL_DYNAMIC_RANGE_DB = round(20.0 * math.log10(256.0), 2)
_DSP_KEYWORDS = ("vocoder", "stft", "istft", "cepstrum", "dirichlet", "pulse", "treble", "polish", "analysis", "synthesis", "harmonic", "noise", "flap_gate")
_ONNX_DTYPE_INFO: dict[int, tuple[str, int]] = {
    1: ("FP32", 4), 2: ("UINT8", 1), 3: ("INT8", 1), 4: ("UINT16", 2), 5: ("INT16", 2), 6: ("INT32", 4), 7: ("INT64", 8),
    8: ("STRING", 0), 9: ("BOOL", 1), 10: ("FP16", 2), 11: ("FP64", 8), 12: ("UINT32", 4), 13: ("UINT64", 8), 16: ("BF16", 2),
}
_CANONICAL_PRECISION_KEYS = ("FP32", "INT8", "UINT8", "INT64")


def _try_import_numpy() -> Any | None:
    try: import numpy as np; return np
    except ImportError: return None


def _percentile_sorted(sv: Sequence[float], pct: float) -> float:
    if not (n := len(sv)): return 0.0
    if n == 1: return float(sv[0])
    idx = (n - 1) * (float(pct) / 100.0); lo = int(idx); hi = min(lo + 1, n - 1); frac = idx - lo
    return float(sv[lo]) * (1.0 - frac) + float(sv[hi]) * frac


def _flatten_into(obj: Any, out: list[float]) -> None:
    if isinstance(obj, (list, tuple)):
        for it in obj: _flatten_into(it, out)
    elif isinstance(obj, std_array): out.extend(float(x) for x in obj)
    else: out.append(float(obj))


def _infer_shape_and_flatten_py(obj: Any) -> tuple[list[int], list[float]]:
    if hasattr(obj, "detach") and callable(obj.detach): obj = obj.detach().cpu()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        if hasattr(obj, "shape"):
            flat: list[float] = []; _flatten_into(obj.tolist(), flat); return [int(d) for d in obj.shape], flat
        obj = obj.tolist()
    if isinstance(obj, std_array): return [len(obj)], [float(x) for x in obj]
    if isinstance(obj, (int, float)): return [], [float(obj)]
    shape, cur = [], obj
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        if not cur: break
        cur = cur[0]
    flat_v: list[float] = []; _flatten_into(obj, flat_v); return shape, flat_v


def _reshape_to_2d_py(flat: Sequence[float], shape: Sequence[int], max_dim: int | None = None) -> tuple[list[list[float]], bool]:
    rows = int(shape[0]); cols = 1
    for d in shape[1:]: cols *= int(d)
    if rows <= 0 or cols <= 0 or len(flat) < rows * cols: return [], False
    sub, r_idx, c_idx = False, list(range(rows)), list(range(cols))
    if max_dim is not None and max_dim >= 2:
        if rows > max_dim: step = (rows - 1) / float(max_dim - 1); r_idx = [int(round(i * step)) for i in range(max_dim)]; sub = True
        if cols > max_dim: step = (cols - 1) / float(max_dim - 1); c_idx = [int(round(j * step)) for j in range(max_dim)]; sub = True
    return [[float(flat[r * cols + c]) for c in c_idx] for r in r_idx], sub


def _classify_quantization_sensitivity(kurt: float, outlier: float, dyn_db: float) -> str:
    if kurt >= 10.0 or outlier >= 12.0 or dyn_db >= 65.0: return "fp32_recommended"
    if kurt >= 3.0 or outlier >= 6.0 or dyn_db > INT8_THEORETICAL_DYNAMIC_RANGE_DB: return "int8_sensitive"
    return "int8_safe"


def _build_tensor_profile(shape: list[int], ndim: int, numel: int, mean: float = 0.0, std: float = 0.0, rms: float = 0.0,
                          kurt: float = 0.0, p50: float = 0.0, p999: float = 0.0, max_abs: float = 0.0, p01: float = 0.0,
                          outlier: float = 1.0, dyn_db: float = 0.0, crest_db: float = 0.0, er_val: float | None = None,
                          er_pct: float | None = None, max_r: int | None = None, rank_method: str = "empty") -> dict[str, Any]:
    return {
        "shape": shape, "ndim": ndim, "numel": numel, "mean": round(mean, 6), "std": round(std, 6), "rms": round(rms, 6),
        "excess_kurtosis": round(kurt, 4), "p50_abs": round(p50, 6), "p999_abs": round(p999, 6), "max_abs": round(max_abs, 6),
        "p01_nonzero_abs": round(p01, 6), "outlier_ratio_p999_to_median": round(outlier, 4), "dynamic_range_db": round(dyn_db, 2),
        "crest_factor_db": round(crest_db, 2), "exceeds_int8_dynamic_range": bool(dyn_db > INT8_THEORETICAL_DYNAMIC_RANGE_DB),
        "effective_rank": er_val, "effective_rank_pct": er_pct, "max_rank": max_r, "effective_rank_method": rank_method,
        "quantization_sensitivity": _classify_quantization_sensitivity(kurt, outlier, dyn_db) if numel > 0 else "int8_safe",
    }


def _profile_single_tensor_np(np: Any, raw_tensor: Any) -> dict[str, Any]:
    if hasattr(raw_tensor, "detach") and callable(raw_tensor.detach): raw_tensor = raw_tensor.detach().cpu().numpy()
    arr = np.asarray(raw_tensor, dtype=np.float64); shape, ndim = [int(d) for d in arr.shape], int(arr.ndim)
    flat = arr.reshape(-1); numel = int(flat.size)
    if numel == 0: return _build_tensor_profile(shape, ndim, 0)
    mean = float(np.mean(flat)); centered = flat - mean; var = float(np.mean(centered * centered))
    std, rms = math.sqrt(max(var, 0.0)), math.sqrt(max(float(np.mean(flat * flat)), 0.0))
    kurt = (float(np.mean((centered * centered) ** 2)) / (var * var) - 3.0) if var > 1e-24 else 0.0
    av = np.abs(flat); max_abs, p50, p999 = float(np.max(av)), float(np.percentile(av, 50.0)), float(np.percentile(av, 99.9))
    nz = av[av > 1e-12]
    p01, outlier, dyn = ((float(np.percentile(nz, 1.0)), p999 / max(p50 if p50 > 1e-12 else float(np.percentile(nz, 50.0)), 1e-12),
                          20.0 * math.log10(max(max_abs / max(float(np.percentile(nz, 1.0)), 1e-12), 1.0))) if nz.size > 0 else (0.0, 1.0, 0.0))
    crest = 20.0 * math.log10(max(max_abs / max(rms, 1e-12), 1.0)) if rms > 1e-12 else 0.0
    er_pct = er_val = max_r = None; rm = "na_1d"
    if ndim >= 2 and min(shape[0], numel // max(shape[0], 1)) >= 1:
        m2d = arr.reshape(shape[0], -1); rm = "exact"
        er_pct, er_val, max_r = roy_vetterli_effective_rank(m2d) if min(m2d.shape) >= 2 else (100.0, float(min(m2d.shape)), int(min(m2d.shape)))
    return _build_tensor_profile(shape, ndim, numel, mean, std, rms, kurt, p50, p999, max_abs, p01, outlier, dyn, crest, er_val, er_pct, max_r, rm)


def _profile_single_tensor_py(raw_tensor: Any, *, pure_python_rank_cap: int = 48) -> dict[str, Any]:
    shape, flat = _infer_shape_and_flatten_py(raw_tensor); ndim, numel = len(shape), len(flat)
    if numel == 0: return _build_tensor_profile(shape, ndim, 0)
    mean = sum(flat) / float(numel); m2 = m4 = sq = 0.0
    for x in flat: sq += x * x; d = x - mean; d2 = d * d; m2 += d2; m4 += d2 * d2
    var = m2 / float(numel); std, rms = math.sqrt(max(var, 0.0)), math.sqrt(max(sq / float(numel), 0.0))
    kurt = (m4 / float(numel)) / (var * var) - 3.0 if var > 1e-24 else 0.0
    if numel > 250_000:
        step = numel / 120_000.0; abs_s = sorted(abs(flat[int(i * step)]) for i in range(120_000)); max_abs = max(abs(x) for x in flat)
    else:
        abs_s = sorted(abs(x) for x in flat); max_abs = abs_s[-1]
    p50, p999 = _percentile_sorted(abs_s, 50.0), _percentile_sorted(abs_s, 99.9); nz = [v for v in abs_s if v > 1e-12]
    p01, outlier, dyn = ((_percentile_sorted(nz, 1.0), p999 / max(p50 if p50 > 1e-12 else _percentile_sorted(nz, 50.0), 1e-12),
                          20.0 * math.log10(max(max_abs / max(_percentile_sorted(nz, 1.0), 1e-12), 1.0))) if nz else (0.0, 1.0, 0.0))
    crest = 20.0 * math.log10(max(max_abs / max(rms, 1e-12), 1.0)) if rms > 1e-12 else 0.0
    er_pct = er_val = max_r = None; rm = "na_1d"
    if ndim >= 2:
        rows, cols = shape[0], numel // max(shape[0], 1)
        if min(rows, cols) >= 2:
            m2d, sub = _reshape_to_2d_py(flat, shape, max_dim=pure_python_rank_cap); er_pct, er_val, max_r = roy_vetterli_effective_rank(m2d)
            rm = "subsampled_pure_python" if sub else "exact"
        else: er_pct, er_val, max_r, rm = 100.0, float(min(rows, cols)), int(min(rows, cols)), "exact"
    return _build_tensor_profile(shape, ndim, numel, mean, std, rms, kurt, p50, p999, max_abs, p01, outlier, dyn, crest, er_val, er_pct, max_r, rm)


def weight_outlier_and_kurtosis_profile(weights: Mapping[str, Any], *, pure_python_rank_cap: int = 48) -> dict[str, Any]:
    np = _try_import_numpy()
    layers = {str(n): (_profile_single_tensor_np(np, t) if np is not None else _profile_single_tensor_py(t, pure_python_rank_cap=pure_python_rank_cap)) for n, t in weights.items()}
    if not layers:
        return {"layer_count": 0, "matrix_layer_count": 0, "int8_theoretical_ceiling_db": INT8_THEORETICAL_DYNAMIC_RANGE_DB,
                "summary": {"mean_excess_kurtosis": 0.0, "median_excess_kurtosis": 0.0, "max_excess_kurtosis": 0.0, "mean_outlier_ratio": 0.0, "max_outlier_ratio": 0.0,
                            "mean_dynamic_range_db": 0.0, "max_dynamic_range_db": 0.0, "mean_effective_rank_pct": None, "min_effective_rank_pct": None, "max_effective_rank_pct": None,
                            "layers_exceeding_int8_ceiling": 0, "sensitivity_counts": {"fp32_recommended": 0, "int8_sensitive": 0, "int8_safe": 0}, "top_outlier_layers": []}, "layers": {}}
    kurts, ratios, dyns = [v["excess_kurtosis"] for v in layers.values()], [v["outlier_ratio_p999_to_median"] for v in layers.values()], [v["dynamic_range_db"] for v in layers.values()]
    rps = [v["effective_rank_pct"] for v in layers.values() if v["effective_rank_pct"] is not None]
    sc = {"fp32_recommended": 0, "int8_sensitive": 0, "int8_safe": 0}
    for v in layers.values(): sc[v["quantization_sensitivity"]] = sc.get(v["quantization_sensitivity"], 0) + 1
    ro = sorted(layers.items(), key=lambda kv: (kv[1]["outlier_ratio_p999_to_median"], kv[1]["excess_kurtosis"], kv[1]["dynamic_range_db"]), reverse=True)
    top_o = [{"layer": n, **{k: inf[k] for k in ("shape", "excess_kurtosis", "outlier_ratio_p999_to_median", "dynamic_range_db", "effective_rank_pct", "quantization_sensitivity")}} for n, inf in ro[:5]]
    return {
        "layer_count": len(layers), "matrix_layer_count": len(rps), "int8_theoretical_ceiling_db": INT8_THEORETICAL_DYNAMIC_RANGE_DB,
        "summary": {"mean_excess_kurtosis": round(sum(kurts) / len(kurts), 4), "median_excess_kurtosis": round(_percentile_sorted(sorted(kurts), 50.0), 4),
                    "max_excess_kurtosis": round(max(kurts), 4), "mean_outlier_ratio": round(sum(ratios) / len(ratios), 4), "max_outlier_ratio": round(max(ratios), 4),
                    "mean_dynamic_range_db": round(sum(dyns) / len(dyns), 2), "max_dynamic_range_db": round(max(dyns), 2),
                    "mean_effective_rank_pct": round(sum(rps) / len(rps), 2) if rps else None, "min_effective_rank_pct": round(min(rps), 2) if rps else None,
                    "max_effective_rank_pct": round(max(rps), 2) if rps else None, "layers_exceeding_int8_ceiling": sum(1 for v in layers.values() if v["exceeds_int8_dynamic_range"]),
                    "sensitivity_counts": sc, "top_outlier_layers": top_o},
        "layers": layers,
    }


def _pb_read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    res = sh = 0
    while True:
        b = buf[pos]; pos += 1; res |= (b & 0x7F) << sh
        if not (b & 0x80): return res, pos
        sh += 7


def _pb_iter_fields(buf: memoryview, start: int, end: int):
    pos = start
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos); fn, wt = tag >> 3, tag & 0x07
        if wt == 0: val, pos = _pb_read_varint(buf, pos); yield fn, wt, val
        elif wt in (1, 5): sz = 8 if wt == 1 else 4; yield fn, wt, (pos, pos + sz); pos += sz
        elif wt == 2: ln, pos = _pb_read_varint(buf, pos); yield fn, wt, (pos, pos + ln); pos += ln
        else: raise ValueError(f"Unsupported protobuf wire type {wt} at byte offset {pos}")


def _pb_parse_tensor_header(buf: memoryview, start: int, end: int, *, extract_values: bool = False) -> dict[str, Any]:
    dims, dt, name, rs, fv, i3v, i6v, dv = [], 0, "", None, [], [], [], []
    fc = i3c = i6c = dc = 0
    for fn, wt, val in _pb_iter_fields(buf, start, end):
        if fn == 1:
            if wt == 0: dims.append(int(val))
            elif wt == 2:
                p, e = val
                while p < e: d, p = _pb_read_varint(buf, p); dims.append(int(d))
        elif fn == 2 and wt == 0: dt = int(val)
        elif fn == 4:
            if wt == 2:
                p, e = val; cnt = (e - p) // 4; fc += cnt
                if extract_values and cnt: fv.extend(struct.unpack(f"<{cnt}f", buf[p:e]))
            elif wt == 5:
                fc += 1
                if extract_values: fv.append(struct.unpack("<f", buf[val[0] : val[1]])[0])
        elif fn in (5, 7):
            tgt, is_32 = (i3v, True) if fn == 5 else (i6v, False)
            if wt == 2:
                p, e = val
                while p < e:
                    v, p = _pb_read_varint(buf, p)
                    if is_32: i3c += 1
                    else: i6c += 1
                    if extract_values: tgt.append(int(v))
            elif wt == 0:
                if is_32: i3c += 1
                else: i6c += 1
                if extract_values: tgt.append(int(val))
        elif fn == 8 and wt == 2: name = bytes(buf[val[0] : val[1]]).decode("utf-8", "replace")
        elif fn == 9 and wt == 2: rs = val
        elif fn == 10:
            if wt == 2:
                p, e = val; cnt = (e - p) // 8; dc += cnt
                if extract_values and cnt: dv.extend(struct.unpack(f"<{cnt}d", buf[p:e]))
            elif wt == 1:
                dc += 1
                if extract_values: dv.append(struct.unpack("<d", buf[val[0] : val[1]])[0])
    numel = 1
    for d in dims: numel *= d
    rl = (rs[1] - rs[0]) if rs is not None else 0
    if not dims and not (rl or fc or i3c or i6c or dc): numel = 0
    rec: dict[str, Any] = {"name": name, "data_type": dt, "dims": dims, "numel": numel, "payload_bytes": rl if rl > 0 else numel * _ONNX_DTYPE_INFO.get(dt, ("OTHER", 4))[1]}
    if extract_values: rec.update({"raw_slice": rs, "float_vals": fv, "int32_vals": i3v, "int64_vals": i6v, "double_vals": dv})
    return rec


def _nest_flat_list(flat: Sequence[float], dims: Sequence[int]) -> Any:
    if not dims: return float(flat[0]) if flat else 0.0
    if len(dims) == 1: return list(flat)
    stride = 1
    for d in dims[1:]: stride *= int(d)
    return [_nest_flat_list(flat[i * stride : (i + 1) * stride], dims[1:]) for i in range(int(dims[0]))]


def _decode_pb_tensor_values(buf: memoryview, rec: dict[str, Any], np: Any | None = None) -> Any | None:
    dt, dims, numel, rs = rec["data_type"], rec["dims"], rec["numel"], rec.get("raw_slice")
    if numel == 0: return None
    if np is not None:
        m = {1: np.float32, 2: np.uint8, 3: np.int8, 4: np.uint16, 5: np.int16, 6: np.int32, 7: np.int64, 10: np.float16, 11: np.float64}
        arr = None
        if rs is not None and dt in m: arr = np.frombuffer(buf[rs[0] : rs[1]], dtype=m[dt]).astype(np.float64)
        elif rec.get("float_vals"): arr = np.asarray(rec["float_vals"], dtype=np.float64)
        elif rec.get("int32_vals"): arr = np.asarray([v - 256 if (dt == 3 and v >= 128) else v for v in rec["int32_vals"]], dtype=np.float64)
        elif rec.get("double_vals"): arr = np.asarray(rec["double_vals"], dtype=np.float64)
        return None if arr is None else (arr.reshape(dims) if dims else arr.reshape(()))
    vals: list[float] | None = None
    if rs is not None:
        rb = buf[rs[0] : rs[1]]
        if dt in (1, 3, 11): a = std_array({1: "f", 3: "b", 11: "d"}[dt]); a.frombytes(rb); vals = [float(x) for x in a]
        elif dt == 2: vals = [float(b) for b in rb]
    elif rec.get("float_vals"): vals = [float(x) for x in rec["float_vals"]]
    elif rec.get("int32_vals"): vals = [float(v - 256 if (dt == 3 and v >= 128) else v) for v in rec["int32_vals"]]
    elif rec.get("double_vals"): vals = [float(x) for x in rec["double_vals"]]
    return _nest_flat_list(vals, dims) if (vals is not None and len(vals) == numel) else None


def _onnx_tensor_rec(t: Any, default_name: str = "") -> dict[str, Any]:
    dims = [int(d) for d in t.dims]; numel = 1
    for d in dims: numel *= d
    rl = len(t.raw_data)
    if not dims and not (rl or len(t.float_data) or len(t.int32_data) or len(t.int64_data) or len(t.double_data)): numel = 0
    dt = int(t.data_type)
    return {"name": str(t.name or default_name), "data_type": dt, "dims": dims, "numel": numel, "payload_bytes": rl if rl > 0 else numel * _ONNX_DTYPE_INFO.get(dt, ("OTHER", 4))[1]}


def _parse_onnx_via_library(path: Path) -> dict[str, Any]:
    import onnx
    model = onnx.load(str(path)); nodes, consts = [], []
    for node in model.graph.node:
        nodes.append((str(node.name), str(node.op_type)))
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.HasField("t"): consts.append(_onnx_tensor_rec(attr.t, node.name or "Constant"))
    inits = [_onnx_tensor_rec(t) for t in model.graph.initializer]; init_names = {x["name"] for x in inits}
    return {"parser_backend": "onnx", "ir_version": int(getattr(model, "ir_version", 0)), "opsets": {str(o.domain): int(o.version) for o in model.opset_import},
            "nodes": nodes, "initializers": inits, "constant_tensors": consts,
            "inputs": [str(i.name) for i in model.graph.input if str(i.name) not in init_names], "outputs": [str(o.name) for o in model.graph.output]}


def _parse_onnx_via_protobuf_py(path: Path) -> dict[str, Any]:
    buf = memoryview(path.read_bytes()); ir_ver, opsets, nodes, inits, consts, gi, go = 0, {}, [], [], [], [], []
    for fn, wt, val in _pb_iter_fields(buf, 0, len(buf)):
        if fn == 1 and wt == 0: ir_ver = int(val)
        elif fn == 8 and wt == 2:
            dom, ver = "", 0
            for ofn, owt, ov in _pb_iter_fields(buf, val[0], val[1]):
                if ofn == 1 and owt == 2: dom = bytes(buf[ov[0] : ov[1]]).decode("utf-8", "replace")
                elif ofn == 2 and owt == 0: ver = int(ov)
            opsets[dom] = ver
        elif fn == 7 and wt == 2:
            for gfn, gwt, gv in _pb_iter_fields(buf, val[0], val[1]):
                if gfn == 1 and gwt == 2:
                    nn, ot, spans = "", "", []
                    for nfn, nwt, nv in _pb_iter_fields(buf, gv[0], gv[1]):
                        if nfn == 3 and nwt == 2: nn = bytes(buf[nv[0] : nv[1]]).decode("utf-8", "replace")
                        elif nfn == 4 and nwt == 2: ot = bytes(buf[nv[0] : nv[1]]).decode("utf-8", "replace")
                        elif nfn == 5 and nwt == 2: spans.append(nv)
                    nodes.append((nn, ot))
                    if ot == "Constant":
                        for as_, ae in spans:
                            for afn, awt, av in _pb_iter_fields(buf, as_, ae):
                                if afn == 5 and awt == 2:
                                    tr = _pb_parse_tensor_header(buf, av[0], av[1], extract_values=False)
                                    if not tr["name"]: tr["name"] = nn or "Constant"
                                    consts.append(tr)
                elif gfn == 5 and gwt == 2: inits.append(_pb_parse_tensor_header(buf, gv[0], gv[1], extract_values=False))
                elif gfn in (11, 12) and gwt == 2:
                    tgt = gi if gfn == 11 else go
                    for vfn, vwt, vv in _pb_iter_fields(buf, gv[0], gv[1]):
                        if vfn == 1 and vwt == 2: tgt.append(bytes(buf[vv[0] : vv[1]]).decode("utf-8", "replace"))
    init_names = {x["name"] for x in inits}
    return {"parser_backend": "pure_python_protobuf", "ir_version": ir_ver, "opsets": opsets, "nodes": nodes, "initializers": inits,
            "constant_tensors": consts, "inputs": [n for n in gi if n not in init_names], "outputs": go}


def _build_onnx_anatomy_report(path: Path, parsed: dict[str, Any], *, max_edge_bytes: int) -> dict[str, Any]:
    sb = int(path.stat().st_size); u30 = sb < int(max_edge_bytes); nodes = parsed["nodes"]
    opc = Counter(o for _, o in nodes); oh = dict(sorted(opc.items(), key=lambda kv: (-kv[1], kv[0])))
    pt, pp, pb, pc, pbytes = Counter(), Counter(), Counter(), 0, 0
    for ini in parsed["initializers"]:
        lbl = _ONNX_DTYPE_INFO.get(int(ini["data_type"]), (f"TYPE_{ini['data_type']}", 4))[0]
        n, b = int(ini["numel"]), int(ini["payload_bytes"]); pt[lbl] += 1; pp[lbl] += n; pb[lbl] += b; pc += n; pbytes += b
    ctb = sum(int(t["payload_bytes"]) for t in parsed["constant_tensors"]); ttb = pbytes + ctb; goh = max(0, sb - ttb)
    precs = {lbl: {"tensors": int(pt.get(lbl, 0)), "params": int(pp.get(lbl, 0)), "bytes": int(pb.get(lbl, 0)),
                   "pct_params": round(100.0 * pp.get(lbl, 0) / max(pc, 1), 2), "pct_bytes": round(100.0 * pb.get(lbl, 0) / max(pbytes, 1), 2)}
             for lbl in list(_CANONICAL_PRECISION_KEYS) + sorted(k for k in pt if k not in _CANONICAL_PRECISION_KEYS)}
    ci = int(opc.get("ConvInteger", 0)); qlb = {op: int(c) for op, c in oh.items() if op.startswith("QLinear")}; qlo = sum(qlb.values())
    dql, mmi, ql, dl, mnb = int(opc.get("DynamicQuantizeLinear", 0)), int(opc.get("MatMulInteger", 0)), int(opc.get("QuantizeLinear", 0)), int(opc.get("DequantizeLinear", 0)), int(opc.get("MatMulNBits", 0))
    dsp = sorted({nm for nm, _ in nodes if nm and any(kw in nm.lower() for kw in _DSP_KEYWORDS)})
    return {
        "file": path.name, "path": str(path), "parser_backend": parsed["parser_backend"], "size_bytes": sb, "size_mb": round(sb / 1e6, 2),
        "max_edge_bytes": int(max_edge_bytes), "under_30mb": u30, "edge_compliant_30mb": u30, "headroom_mb": round((max_edge_bytes - sb) / 1e6, 2),
        "ir_version": parsed["ir_version"], "opsets": parsed["opsets"], "node_count": len(nodes), "op_count": len(nodes),
        "unique_op_types": len(oh), "op_histogram": oh, "initializer_count": len(parsed["initializers"]), "parameter_count": pc, "parameter_bytes": pbytes,
        "parameter_bytes_pct": round(100.0 * pbytes / max(sb, 1), 2), "constant_tensor_count": len(parsed["constant_tensors"]),
        "constant_tensor_params": sum(int(t["numel"]) for t in parsed["constant_tensors"]), "constant_tensor_bytes": ctb,
        "constant_tensor_bytes_pct": round(100.0 * ctb / max(sb, 1), 2), "total_tensor_bytes": ttb, "graph_overhead_bytes": goh,
        "graph_overhead_pct": round(100.0 * goh / max(sb, 1), 2), "precision_breakdown": precs, "conv_integer_count": ci, "zero_conv_integer": ci == 0,
        "quant_op_counts": {"qlinear_ops": qlo, "qlinear_breakdown": qlb, "dynamic_quantize_linear": dql, "matmul_integer": mmi,
                            "quantize_linear": ql, "dequantize_linear": dl, "conv_integer": ci, "matmul_nbits": mnb, "total_quant_ops": qlo + dql + mmi + ql + dl + ci + mnb},
        "dsp_fp32_node_count": len(dsp), "dsp_fp32_nodes_sample": dsp[:12], "inputs": parsed["inputs"], "outputs": parsed["outputs"],
    }


def audit_onnx_graph_anatomy(onnx_path: str | Path, *, max_edge_bytes: int = MAX_EDGE_FILE_BYTES) -> dict[str, Any]:
    path = Path(onnx_path)
    if not path.is_file(): raise FileNotFoundError(f"ONNX model not found: {path}")
    try: parsed = _parse_onnx_via_library(path)
    except ImportError: parsed = _parse_onnx_via_protobuf_py(path)
    return _build_onnx_anatomy_report(path, parsed, max_edge_bytes=max_edge_bytes)


def _dequantize_np(np: Any, w_q: Any, scale: Any, zp: Any | None) -> Any:
    w, sc = w_q.astype(np.float64), np.asarray(scale, dtype=np.float64)
    def _bcast(v):
        if v.ndim == 0 or v.size == 1: return float(v.reshape(-1)[0])
        if v.ndim == 1 and w.ndim >= 2:
            if v.size == w.shape[-1]: return v.reshape((1,) * (w.ndim - 1) + (-1,))
            if v.size == w.shape[0]: return v.reshape((-1,) + (1,) * (w.ndim - 1))
        return None
    if zp is not None and (bz := _bcast(np.asarray(zp, dtype=np.float64))) is not None: w = w - bz
    return w * bs if (bs := _bcast(sc)) is not None else w


def _dequantize_py(w_nested: Any, dims: Sequence[int], scale: Any, zp: Any | None) -> Any:
    _, fw = _infer_shape_and_flatten_py(w_nested); _, fsc = _infer_shape_and_flatten_py(scale)
    fzp = _infer_shape_and_flatten_py(zp)[1] if zp is not None else [0.0]
    if not fsc: return w_nested
    zp0 = fzp[0] if fzp else 0.0
    if len(fsc) == 1: return _nest_flat_list([(x - zp0) * fsc[0] for x in fw], dims)
    if len(dims) >= 2 and len(fsc) == dims[-1]:
        c = dims[-1]; hz = len(fzp) == c; return _nest_flat_list([(fw[i] - (fzp[i % c] if hz else zp0)) * fsc[i % c] for i in range(len(fw))], dims)
    if len(dims) >= 2 and len(fsc) == dims[0]:
        st, hz = max(len(fw) // max(dims[0], 1), 1), len(fzp) == dims[0]
        return _nest_flat_list([(fw[i] - (fzp[i // st] if hz else zp0)) * fsc[i // st] for i in range(len(fw))], dims)
    return w_nested


def extract_onnx_weight_tensors(onnx_path: str | Path, *, dequantize: bool = True, include_1d: bool = False,
                                include_constant_tensors: bool = False, min_numel: int = 16, max_tensors: int | None = None,
                                max_elements_pure_python: int = 250_000) -> dict[str, Any]:
    path = Path(onnx_path)
    if not path.is_file(): raise FileNotFoundError(f"ONNX model not found: {path}")
    np, out = _try_import_numpy(), {}
    try:
        import onnx; from onnx import numpy_helper
        model = onnx.load(str(path)); imap = {str(t.name): t for t in model.graph.initializer}
        for name, t in imap.items():
            dt, dims = int(t.data_type), [int(d) for d in t.dims]
            if name.endswith(("_scale", "_zero_point")) or dt not in (1, 2, 3, 10, 11) or (not include_1d and len(dims) < 2): continue
            numel = 1
            for d in dims: numel *= d
            if numel < min_numel: continue
            arr = numpy_helper.to_array(t)
            if dequantize and name.endswith("_quantized") and dt in (2, 3) and np is not None:
                base = name[: -len("_quantized")]; sc_t, zp_t = imap.get(f"{base}_scale"), imap.get(f"{base}_zero_point")
                if sc_t is not None: arr = _dequantize_np(np, arr, numpy_helper.to_array(sc_t), numpy_helper.to_array(zp_t) if zp_t is not None else None)
            out[name] = arr
            if max_tensors is not None and len(out) >= max_tensors: return out
        if include_constant_tensors:
            for idx, nd in enumerate(model.graph.node):
                if nd.op_type == "Constant":
                    for attr in nd.attribute:
                        if attr.type == onnx.AttributeProto.TENSOR and attr.HasField("t") and int(attr.t.data_type) in (1, 10, 11) and len(attr.t.dims) >= 2:
                            numel = 1
                            for d in attr.t.dims: numel *= int(d)
                            if numel >= max(min_numel, 256):
                                out[f"const::{nd.name or idx}"] = numpy_helper.to_array(attr.t)
                                if max_tensors is not None and len(out) >= max_tensors: return out
        return out
    except ImportError: pass
    buf = memoryview(path.read_bytes()); irecs, crecs = {}, []
    for fn, wt, val in _pb_iter_fields(buf, 0, len(buf)):
        if fn == 7 and wt == 2:
            c_idx = 0
            for gfn, gwt, gv in _pb_iter_fields(buf, val[0], val[1]):
                if gfn == 5 and gwt == 2: rec = _pb_parse_tensor_header(buf, gv[0], gv[1], extract_values=True); irecs[rec["name"]] = rec
                elif include_constant_tensors and gfn == 1 and gwt == 2:
                    nn, ot, spans = "", "", []
                    for nfn, nwt, nv in _pb_iter_fields(buf, gv[0], gv[1]):
                        if nfn == 3 and nwt == 2: nn = bytes(buf[nv[0] : nv[1]]).decode("utf-8", "replace")
                        elif nfn == 4 and nwt == 2: ot = bytes(buf[nv[0] : nv[1]]).decode("utf-8", "replace")
                        elif nfn == 5 and nwt == 2: spans.append(nv)
                    if ot == "Constant":
                        for as_, ae in spans:
                            for afn, awt, av in _pb_iter_fields(buf, as_, ae):
                                if afn == 5 and awt == 2: crecs.append((f"const::{nn or c_idx}", _pb_parse_tensor_header(buf, av[0], av[1], extract_values=True))); c_idx += 1
    for name, rec in irecs.items():
        dt, dims = rec["data_type"], rec["dims"]
        if name.endswith(("_scale", "_zero_point")) or dt not in (1, 2, 3, 11) or (not include_1d and len(dims) < 2) or rec["numel"] < min_numel or (np is None and rec["numel"] > max_elements_pure_python): continue
        if (val := _decode_pb_tensor_values(buf, rec, np=np)) is None: continue
        if dequantize and name.endswith("_quantized") and dt in (2, 3):
            base = name[: -len("_quantized")]; sr, zr = irecs.get(f"{base}_scale"), irecs.get(f"{base}_zero_point")
            if sr is not None and (sv := _decode_pb_tensor_values(buf, sr, np=np)) is not None:
                zv = _decode_pb_tensor_values(buf, zr, np=np) if zr is not None else None
                val = _dequantize_np(np, val, sv, zv) if np is not None else _dequantize_py(val, dims, sv, zv)
        out[name] = val
        if max_tensors is not None and len(out) >= max_tensors: return out
    if include_constant_tensors:
        for cn, rec in crecs:
            if rec["data_type"] not in (1, 11) or len(rec["dims"]) < 2 or rec["numel"] < max(min_numel, 256) or (np is None and rec["numel"] > max_elements_pure_python): continue
            if (val := _decode_pb_tensor_values(buf, rec, np=np)) is not None:
                out[cn] = val
                if max_tensors is not None and len(out) >= max_tensors: return out
    return out


def compute_cross_layer_cka_matrix(layer_reps: Sequence[Any], *, layer_names: Sequence[str] | None = None) -> dict[str, Any]:
    nl = len(layer_reps)
    if nl == 0:
        return {"num_layers": 0, "num_samples": 0, "layer_names": [], "layer_dims": [], "cka_matrix": [], "adjacent_cka": [],
                "first_to_last_cka": None, "mean_off_diagonal_cka": None, "min_adjacent_transition": None,
                "participation_ratios": [], "normalized_participation_ratios_pct": [], "mean_participation_ratio": 0.0, "effective_depth_ratio": 0.0}
    names = list(layer_names) if layer_names is not None else [f"layer_{i}" for i in range(nl)]
    if len(names) != nl: raise ValueError(f"layer_names length ({len(names)}) must match layer_reps length ({nl})")
    np, dims, ns = _try_import_numpy(), [], None
    if np is not None:
        cmats = []
        for idx, rep in enumerate(layer_reps):
            if hasattr(rep, "detach") and callable(rep.detach): rep = rep.detach().cpu().numpy()
            arr = np.asarray(rep, dtype=np.float64); arr = arr[:, None] if arr.ndim == 1 else (arr.reshape(arr.shape[0], -1) if arr.ndim > 2 else arr)
            if arr.shape[0] == 0 or arr.shape[1] == 0: raise ValueError(f"Layer {idx} representation must be nonempty 2D (N, D)")
            if ns is None: ns = int(arr.shape[0])
            elif int(arr.shape[0]) != ns: raise ValueError(f"Equal sample count N required; got {arr.shape[0]} vs {ns}")
            dims.append(int(arr.shape[1])); cmats.append(arr - np.mean(arr, axis=0, keepdims=True))
        shsic, prs, prnp = [], [], []
        for idx, xc in enumerate(cmats):
            gram = (xc @ xc.T) if ns <= xc.shape[1] else (xc.T @ xc); hsic = float(np.sum(gram * gram)); frob = float(np.sum(xc * xc))
            pr = (frob * frob) / hsic if hsic > 1e-24 else 0.0; shsic.append(hsic); prs.append(round(pr, 4))
            prnp.append(round(100.0 * pr / max(min(ns - 1, dims[idx]), 1), 2))
        cross_fn = lambda i, j: float(np.sum((t := cmats[i].T @ cmats[j]) * t))
    else:
        cpy = []
        for idx, rep in enumerate(layer_reps):
            rows = [list(map(float, r)) for r in rep]
            if not rows or not rows[0]: raise ValueError(f"Layer {idx} representation must be nonempty 2D (N, D)")
            if ns is None: ns = len(rows)
            elif len(rows) != ns: raise ValueError(f"Equal sample count N required; got {len(rows)} vs {ns}")
            d = len(rows[0]); dims.append(d); ms = [sum(rows[r][c] for r in range(ns)) / float(ns) for c in range(d)]
            cpy.append([[rows[r][c] - ms[c] for c in range(d)] for r in range(ns)])
        def _fsq(a, b, da, db): return sum((s := sum(a[k][ci] * b[k][cj] for k in range(ns))) * s for ci in range(da) for cj in range(db))
        shsic, prs, prnp = [], [], []
        for idx, xc in enumerate(cpy):
            hsic = _fsq(xc, xc, dims[idx], dims[idx]); frob = sum(v * v for r in xc for v in r)
            pr = (frob * frob) / hsic if hsic > 1e-24 else 0.0; shsic.append(hsic); prs.append(round(pr, 4))
            prnp.append(round(100.0 * pr / max(min(ns - 1, dims[idx]), 1), 2))
        cross_fn = lambda i, j: _fsq(cpy[i], cpy[j], dims[i], dims[j])
    cka = [[1.0 if i == j else 0.0 for j in range(nl)] for i in range(nl)]
    for i in range(nl):
        for j in range(i + 1, nl):
            rv = 0.0 if (shsic[i] <= 1e-24 or shsic[j] <= 1e-24) else round(max(0.0, min(1.0, cross_fn(i, j) / math.sqrt(max(shsic[i] * shsic[j], 1e-24)))), 6)
            cka[i][j] = cka[j][i] = rv
    adj = [{"from_layer": i, "to_layer": i + 1, "from_name": names[i], "to_name": names[i + 1], "linear_cka": cka[i][i + 1]} for i in range(nl - 1)]
    off = [cka[i][j] for i in range(nl) for j in range(i + 1, nl)]; ftl = cka[0][-1]
    return {"num_layers": nl, "num_samples": ns, "layer_names": names, "layer_dims": dims, "cka_matrix": cka, "adjacent_cka": adj,
            "first_to_last_cka": ftl, "mean_off_diagonal_cka": round(sum(off) / len(off), 6) if off else 1.0,
            "min_adjacent_transition": min(adj, key=lambda x: x["linear_cka"]) if adj else None, "participation_ratios": prs,
            "normalized_participation_ratios_pct": prnp, "mean_participation_ratio": round(sum(prs) / len(prs), 4), "effective_depth_ratio": round(1.0 - ftl, 6)}


def compute_thread_scaling_efficiency(latencies_by_threads: Mapping[int | str, float]) -> dict[str, Any]:
    if not latencies_by_threads: raise ValueError("latencies_by_threads must be non-empty")
    cleaned = {}
    for k, v in latencies_by_threads.items():
        if (t := int(k)) < 1 or not math.isfinite(lat := float(v)) or lat <= 0.0: raise ValueError(f"Invalid thread/latency: {k}={v!r}")
        cleaned[t] = lat
    ot = sorted(cleaned); bt = 1 if 1 in cleaned else ot[0]; bl = cleaned[bt]; pt, xs, ys = {}, [], []
    for t in ot:
        sp = bl / cleaned[t]; eff = sp / (float(t) / float(bt)); ip = None
        if t > bt and bt == 1: x, y = 1.0 - 1.0 / float(t), 1.0 - 1.0 / max(sp, 1e-12); ip = round(y / x, 4); xs.append(x); ys.append(y)
        pt[str(t)] = {"threads": t, "latency_ms": round(cleaned[t], 4), "speedup": round(sp, 4), "parallel_efficiency": round(eff, 4),
                      "parallel_efficiency_pct": round(100.0 * eff, 2), "implied_amdahl_parallel_fraction": ip}
    rp = (sum(x * y for x, y in zip(xs, ys)) / max(sum(x * x for x in xs), 1e-12)) if xs else 0.0
    ap = max(0.0, min(1.0, rp)); aser = 1.0 - ap; max_sp = (round(1.0 / aser, 2) if aser > 1e-3 else 1000.0) if xs else 1.0
    rec_t, rec_sp = bt, pt[str(bt)]["speedup"]
    for t in ot:
        if t > bt and pt[str(t)]["speedup"] >= 1.15 * rec_sp and pt[str(t)]["parallel_efficiency"] >= 0.50:
            rec_t, rec_sp = t, pt[str(t)]["speedup"]
    ft, re_ = min(ot, key=lambda t: cleaned[t]), pt[str(rec_t)]
    if rec_t == bt:
        fe = pt[str(ft)]
        reason = f"{rec_t}-thread sweet spot: multi-threading adds synchronization overhead with no latency reduction over {bt} thread(s)." if ft == bt else f"{rec_t}-thread sweet spot: {ft} threads yields only {fe['speedup']:.2f}x speedup ({fe['parallel_efficiency_pct']:.1f}% efficiency), below the 50% edge efficiency threshold."
    else: reason = f"{rec_t}-thread sweet spot: achieves {re_['speedup']:.2f}x speedup at {re_['parallel_efficiency_pct']:.1f}% parallel efficiency."
    return {"baseline_threads": bt, "baseline_latency_ms": round(bl, 4), "threads_tested": ot, "per_thread": pt,
            "amdahl_parallel_fraction_raw": round(rp, 4), "amdahl_parallel_fraction": round(ap, 4), "amdahl_serial_fraction": round(aser, 4),
            "amdahl_max_theoretical_speedup": max_sp, "fastest_threads": ft, "fastest_speedup": pt[str(ft)]["speedup"],
            "recommended_edge_threads": rec_t, "recommended_speedup": re_["speedup"], "recommended_efficiency": re_["parallel_efficiency"],
            "throughput_gain_vs_1t_pct": round(100.0 * (re_["speedup"] - 1.0), 2), "recommendation_reason": reason}


def summarize_pareto_dominance(models: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not models:
        return {"total_models": 0, "pareto_frontier": [], "dominated_models": [], "frontier_names": [], "dominated_names": [], "best_by_axis": {},
                "shobdo_summary": {"shobdo_total": 0, "shobdo_on_frontier": 0, "shobdo_frontier_rate_pct": 0.0, "baseline_total": 0,
                                   "baseline_on_frontier": 0, "baselines_dominated_by_shobdo": [], "baselines_dominated_by_shobdo_pct": 0.0, "shobdo_dominated_by_baseline": []}}
    norm = []
    for i, e in enumerate(models):
        nm = str(e.get("name", f"model_{i}"))
        if "size_mb" not in e or "error_pct" not in e: raise ValueError(f"Model {nm!r} missing required fields")
        lat = float(e["latency_or_rtf"] if "latency_or_rtf" in e else (e["latency_ms"] if "latency_ms" in e else e.get("rtf", float("nan"))))
        sm, ep = float(e["size_mb"]), float(e["error_pct"])
        if any(not math.isfinite(v) for v in (sm, lat, ep)): raise ValueError(f"Model {nm!r} has non-finite metrics")
        rec = {"name": nm, "size_mb": round(sm, 4), "latency_or_rtf": round(lat, 6), "error_pct": round(ep, 4), "is_shobdo": bool(e["is_shobdo"]) if "is_shobdo" in e else ("shobdo" in nm.lower())}
        if "family" in e or "modality" in e: rec["family"] = str(e.get("family", e.get("modality")))
        if "metric_note" in e: rec["metric_note"] = str(e["metric_note"])
        norm.append(rec)
    n, dmap, dbmap, dbs, dbb = len(norm), [[] for _ in norm], [[] for _ in norm], [False] * len(norm), [False] * len(norm)
    for i in range(n):
        va = (norm[i]["size_mb"], norm[i]["latency_or_rtf"], norm[i]["error_pct"])
        for j in range(n):
            if i != j:
                vb = (norm[j]["size_mb"], norm[j]["latency_or_rtf"], norm[j]["error_pct"])
                if all(x <= y for x, y in zip(va, vb)) and any(x < y for x, y in zip(va, vb)):
                    dmap[i].append(norm[j]["name"]); dbmap[j].append(norm[i]["name"])
                    if norm[i]["is_shobdo"]: dbs[j] = True
                    else: dbb[j] = True
    fr, dom = [], []
    for i, r in enumerate(norm):
        io = not dbmap[i]; en = {**r, "pareto_optimal": io, "dominates": dmap[i], "dominates_count": len(dmap[i]), "dominated_by": dbmap[i]}
        (fr if io else dom).append(en)
    for lst in (fr, dom): lst.sort(key=lambda r: (r["error_pct"], r["size_mb"], r["latency_or_rtf"], r["name"]))
    sm_l, bm_l = [r for r in norm if r["is_shobdo"]], [r for r in norm if not r["is_shobdo"]]
    sf_l, bf_l = [r for r in fr if r["is_shobdo"]], [r for r in fr if not r["is_shobdo"]]
    bds, sdb = [norm[i]["name"] for i in range(n) if (not norm[i]["is_shobdo"]) and dbs[i]], [norm[i]["name"] for i in range(n) if norm[i]["is_shobdo"] and dbb[i]]
    bs, bl, be = min(norm, key=lambda r: (r["size_mb"], r["error_pct"])), min(norm, key=lambda r: (r["latency_or_rtf"], r["error_pct"])), min(norm, key=lambda r: (r["error_pct"], r["size_mb"]))
    return {"total_models": n, "pareto_frontier": fr, "dominated_models": dom, "frontier_names": [r["name"] for r in fr], "dominated_names": [r["name"] for r in dom],
            "best_by_axis": {"min_size_mb": {"name": bs["name"], "size_mb": bs["size_mb"]}, "min_latency_or_rtf": {"name": bl["name"], "latency_or_rtf": bl["latency_or_rtf"]}, "min_error_pct": {"name": be["name"], "error_pct": be["error_pct"]}},
            "shobdo_summary": {"shobdo_total": len(sm_l), "shobdo_on_frontier": len(sf_l), "shobdo_frontier_rate_pct": round(100.0 * len(sf_l) / max(len(sm_l), 1), 2) if sm_l else 0.0,
                               "baseline_total": len(bm_l), "baseline_on_frontier": len(bf_l), "baselines_dominated_by_shobdo": bds,
                               "baselines_dominated_by_shobdo_pct": round(100.0 * len(bds) / max(len(bm_l), 1), 2) if bm_l else 0.0, "shobdo_dominated_by_baseline": sdb}}


def shannon_entropy_bits(probs: Sequence[float]) -> float:
    return max(0.0, sum(-fp * math.log2(fp) for p in probs if (fp := float(p)) > 1e-15))


def log_probs_entropy_and_margin(log_probs: Sequence[float]) -> dict[str, float]:
    vals = [float(x) for x in log_probs]
    if not vals: return {"entropy_bits": 0.0, "top1_prob": 0.0, "top2_prob": 0.0, "prob_margin": 0.0, "top1_id": -1}
    mx = max(vals); exps = [math.exp(v - mx) for v in vals]; den = sum(exps); probs = [e / den for e in exps]
    t1 = max(range(len(probs)), key=probs.__getitem__); p1, p2 = probs[t1], max((probs[i] for i in range(len(probs)) if i != t1), default=0.0)
    return {"entropy_bits": round(shannon_entropy_bits(probs), 6), "top1_prob": round(p1, 6), "top2_prob": round(p2, 6), "prob_margin": round(p1 - p2, 6), "top1_id": int(t1)}


__all__ = [
    "INT8_THEORETICAL_DYNAMIC_RANGE_DB", "MAX_EDGE_FILE_BYTES", "audit_onnx_graph_anatomy", "compute_cross_layer_cka_matrix",
    "compute_thread_scaling_efficiency", "extract_onnx_weight_tensors", "log_probs_entropy_and_margin", "shannon_entropy_bits",
    "summarize_pareto_dominance", "weight_outlier_and_kurtosis_profile",
]
