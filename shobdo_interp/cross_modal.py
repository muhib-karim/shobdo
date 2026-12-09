"""Cross-family mechanistic interpretability and edge quantization scaling laws for Shobdo.

Provides zero-GPU, pure-Python-compatible primitives (with optional NumPy/ONNX/ORT fast-paths)
covering all four Shobdo ONNX families (Voice v2.0, Sense v2.0, Ear v1.2, Read v2.0):
  - Per-layer weight outlier, excess kurtosis, dynamic range (dB), and Roy-Vetterli effective rank.
  - ONNX graph anatomy audit (op histogram, precision breakdown, parameter vs graph overhead, <30 MB gate).
  - Full L x L symmetric Linear CKA matrix and Participation Ratio effective dimensionality.
  - Multi-thread CPU Amdahl scaling speedup, parallel efficiency, and edge sweet-spot selection.
  - Exact 3-objective Pareto frontier dominance over (size_mb, latency_or_rtf, error_pct).
"""

from __future__ import annotations

from array import array as std_array
from collections import Counter
from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import struct
from typing import Any

from .common import roy_vetterli_effective_rank

MAX_EDGE_FILE_BYTES = 30_000_000
INT8_THEORETICAL_DYNAMIC_RANGE_DB = round(20.0 * math.log10(256.0), 2)

_DSP_KEYWORDS: tuple[str, ...] = (
    "vocoder",
    "stft",
    "istft",
    "cepstrum",
    "dirichlet",
    "pulse",
    "treble",
    "polish",
    "analysis",
    "synthesis",
    "harmonic",
    "noise",
    "flap_gate",
)

# ONNX TensorProto.DataType enum mapping (frozen since ONNX 1.0)
_ONNX_DTYPE_INFO: dict[int, tuple[str, int]] = {
    1: ("FP32", 4),
    2: ("UINT8", 1),
    3: ("INT8", 1),
    4: ("UINT16", 2),
    5: ("INT16", 2),
    6: ("INT32", 4),
    7: ("INT64", 8),
    8: ("STRING", 0),
    9: ("BOOL", 1),
    10: ("FP16", 2),
    11: ("FP64", 8),
    12: ("UINT32", 4),
    13: ("UINT64", 8),
    16: ("BF16", 2),
}

_CANONICAL_PRECISION_KEYS: tuple[str, ...] = ("FP32", "INT8", "UINT8", "INT64")


def _try_import_numpy() -> Any | None:
    try:
        import numpy as np

        return np
    except ImportError:
        return None


def _percentile_sorted(sorted_vals: Sequence[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    idx = (n - 1) * (float(pct) / 100.0)
    lo = int(idx)
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _infer_shape_and_flatten_py(obj: Any) -> tuple[list[int], list[float]]:
    """Convert nested Python sequences or array-likes into (shape, flat float list) without NumPy."""
    if hasattr(obj, "detach") and callable(obj.detach):
        obj = obj.detach().cpu()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        if hasattr(obj, "shape"):
            shape = [int(d) for d in obj.shape]
            raw = obj.tolist()
            flat: list[float] = []
            _flatten_into(raw, flat)
            return shape, flat
        obj = obj.tolist()
    if isinstance(obj, std_array):
        return [len(obj)], [float(x) for x in obj]
    if isinstance(obj, (int, float)):
        return [], [float(obj)]

    shape: list[int] = []
    cur = obj
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        if not cur:
            break
        cur = cur[0]
    flat_vals: list[float] = []
    _flatten_into(obj, flat_vals)
    return shape, flat_vals


def _flatten_into(obj: Any, out: list[float]) -> None:
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _flatten_into(item, out)
    elif isinstance(obj, std_array):
        out.extend(float(x) for x in obj)
    else:
        out.append(float(obj))


def _reshape_to_2d_py(flat: Sequence[float], shape: Sequence[int], max_dim: int | None = None) -> tuple[list[list[float]], bool]:
    """Reshape a flat sequence with ndim >= 2 into a 2D row-major matrix, optionally strided-subsampled."""
    rows = int(shape[0])
    cols = 1
    for d in shape[1:]:
        cols *= int(d)
    if rows <= 0 or cols <= 0 or len(flat) < rows * cols:
        return [], False

    subsampled = False
    r_idx = list(range(rows))
    c_idx = list(range(cols))
    if max_dim is not None and max_dim >= 2:
        if rows > max_dim:
            step_r = (rows - 1) / float(max_dim - 1)
            r_idx = [int(round(i * step_r)) for i in range(max_dim)]
            subsampled = True
        if cols > max_dim:
            step_c = (cols - 1) / float(max_dim - 1)
            c_idx = [int(round(j * step_c)) for j in range(max_dim)]
            subsampled = True

    mat = [[float(flat[r * cols + c]) for c in c_idx] for r in r_idx]
    return mat, subsampled


def _classify_quantization_sensitivity(
    excess_kurtosis: float,
    outlier_ratio: float,
    dynamic_range_db: float,
) -> str:
    if excess_kurtosis >= 10.0 or outlier_ratio >= 12.0 or dynamic_range_db >= 65.0:
        return "fp32_recommended"
    if excess_kurtosis >= 3.0 or outlier_ratio >= 6.0 or dynamic_range_db > INT8_THEORETICAL_DYNAMIC_RANGE_DB:
        return "int8_sensitive"
    return "int8_safe"


def _profile_single_tensor_np(np: Any, raw_tensor: Any) -> dict[str, Any]:
    if hasattr(raw_tensor, "detach") and callable(raw_tensor.detach):
        raw_tensor = raw_tensor.detach().cpu().numpy()
    arr = np.asarray(raw_tensor, dtype=np.float64)
    shape = [int(d) for d in arr.shape]
    ndim = int(arr.ndim)
    flat = arr.reshape(-1)
    numel = int(flat.size)
    if numel == 0:
        return {
            "shape": shape,
            "ndim": ndim,
            "numel": 0,
            "mean": 0.0,
            "std": 0.0,
            "rms": 0.0,
            "excess_kurtosis": 0.0,
            "p50_abs": 0.0,
            "p999_abs": 0.0,
            "max_abs": 0.0,
            "p01_nonzero_abs": 0.0,
            "outlier_ratio_p999_to_median": 1.0,
            "dynamic_range_db": 0.0,
            "crest_factor_db": 0.0,
            "exceeds_int8_dynamic_range": False,
            "effective_rank": None,
            "effective_rank_pct": None,
            "max_rank": None,
            "effective_rank_method": "empty",
            "quantization_sensitivity": "int8_safe",
        }

    mean = float(np.mean(flat))
    centered = flat - mean
    var = float(np.mean(centered * centered))
    std = math.sqrt(max(var, 0.0))
    rms = math.sqrt(max(float(np.mean(flat * flat)), 0.0))
    if var > 1e-24:
        m4 = float(np.mean((centered * centered) ** 2))
        excess_kurtosis = m4 / (var * var) - 3.0
    else:
        excess_kurtosis = 0.0

    abs_vals = np.abs(flat)
    max_abs = float(np.max(abs_vals))
    p50_abs = float(np.percentile(abs_vals, 50.0))
    p999_abs = float(np.percentile(abs_vals, 99.9))

    nonzero = abs_vals[abs_vals > 1e-12]
    if nonzero.size > 0:
        p01_nonzero = float(np.percentile(nonzero, 1.0))
        denom_med = p50_abs if p50_abs > 1e-12 else float(np.percentile(nonzero, 50.0))
        outlier_ratio = p999_abs / max(denom_med, 1e-12)
        dyn_db = 20.0 * math.log10(max(max_abs / max(p01_nonzero, 1e-12), 1.0))
    else:
        p01_nonzero = 0.0
        outlier_ratio = 1.0
        dyn_db = 0.0

    crest_db = 20.0 * math.log10(max(max_abs / max(rms, 1e-12), 1.0)) if rms > 1e-12 else 0.0

    er_pct: float | None = None
    er_val: float | None = None
    max_r: int | None = None
    rank_method = "na_1d"
    if ndim >= 2 and min(shape[0], numel // max(shape[0], 1)) >= 1:
        mat2d = arr.reshape(shape[0], -1)
        if min(mat2d.shape) >= 2:
            er_pct, er_val, max_r = roy_vetterli_effective_rank(mat2d)
            rank_method = "exact"
        else:
            er_pct, er_val, max_r = 100.0, float(min(mat2d.shape)), int(min(mat2d.shape))
            rank_method = "exact"

    sensitivity = _classify_quantization_sensitivity(excess_kurtosis, outlier_ratio, dyn_db)
    return {
        "shape": shape,
        "ndim": ndim,
        "numel": numel,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "rms": round(rms, 6),
        "excess_kurtosis": round(excess_kurtosis, 4),
        "p50_abs": round(p50_abs, 6),
        "p999_abs": round(p999_abs, 6),
        "max_abs": round(max_abs, 6),
        "p01_nonzero_abs": round(p01_nonzero, 6),
        "outlier_ratio_p999_to_median": round(outlier_ratio, 4),
        "dynamic_range_db": round(dyn_db, 2),
        "crest_factor_db": round(crest_db, 2),
        "exceeds_int8_dynamic_range": bool(dyn_db > INT8_THEORETICAL_DYNAMIC_RANGE_DB),
        "effective_rank": er_val,
        "effective_rank_pct": er_pct,
        "max_rank": max_r,
        "effective_rank_method": rank_method,
        "quantization_sensitivity": sensitivity,
    }


def _profile_single_tensor_py(raw_tensor: Any, *, pure_python_rank_cap: int = 48) -> dict[str, Any]:
    shape, flat = _infer_shape_and_flatten_py(raw_tensor)
    ndim = len(shape)
    numel = len(flat)
    if numel == 0:
        return {
            "shape": shape,
            "ndim": ndim,
            "numel": 0,
            "mean": 0.0,
            "std": 0.0,
            "rms": 0.0,
            "excess_kurtosis": 0.0,
            "p50_abs": 0.0,
            "p999_abs": 0.0,
            "max_abs": 0.0,
            "p01_nonzero_abs": 0.0,
            "outlier_ratio_p999_to_median": 1.0,
            "dynamic_range_db": 0.0,
            "crest_factor_db": 0.0,
            "exceeds_int8_dynamic_range": False,
            "effective_rank": None,
            "effective_rank_pct": None,
            "max_rank": None,
            "effective_rank_method": "empty",
            "quantization_sensitivity": "int8_safe",
        }

    mean = sum(flat) / float(numel)
    m2_acc = 0.0
    m4_acc = 0.0
    sq_acc = 0.0
    for x in flat:
        sq_acc += x * x
        d = x - mean
        d2 = d * d
        m2_acc += d2
        m4_acc += d2 * d2
    var = m2_acc / float(numel)
    std = math.sqrt(max(var, 0.0))
    rms = math.sqrt(max(sq_acc / float(numel), 0.0))
    excess_kurtosis = (m4_acc / float(numel)) / (var * var) - 3.0 if var > 1e-24 else 0.0

    # Deterministic strided quantile sample only for huge tensors (>250k) in pure-Python fallback
    if numel > 250_000:
        step = numel / 120_000.0
        abs_sample = sorted(abs(flat[int(i * step)]) for i in range(120_000))
        max_abs = max(abs(x) for x in flat)
    else:
        abs_sample = sorted(abs(x) for x in flat)
        max_abs = abs_sample[-1]

    p50_abs = _percentile_sorted(abs_sample, 50.0)
    p999_abs = _percentile_sorted(abs_sample, 99.9)
    nonzero_sorted = [v for v in abs_sample if v > 1e-12]
    if nonzero_sorted:
        p01_nonzero = _percentile_sorted(nonzero_sorted, 1.0)
        denom_med = p50_abs if p50_abs > 1e-12 else _percentile_sorted(nonzero_sorted, 50.0)
        outlier_ratio = p999_abs / max(denom_med, 1e-12)
        dyn_db = 20.0 * math.log10(max(max_abs / max(p01_nonzero, 1e-12), 1.0))
    else:
        p01_nonzero = 0.0
        outlier_ratio = 1.0
        dyn_db = 0.0

    crest_db = 20.0 * math.log10(max(max_abs / max(rms, 1e-12), 1.0)) if rms > 1e-12 else 0.0

    er_pct: float | None = None
    er_val: float | None = None
    max_r: int | None = None
    rank_method = "na_1d"
    if ndim >= 2:
        rows = shape[0]
        cols = numel // max(rows, 1)
        if min(rows, cols) >= 2:
            mat2d, subsampled = _reshape_to_2d_py(flat, shape, max_dim=pure_python_rank_cap)
            er_pct, er_val, max_r = roy_vetterli_effective_rank(mat2d)
            rank_method = "subsampled_pure_python" if subsampled else "exact"
        else:
            er_pct, er_val, max_r = 100.0, float(min(rows, cols)), int(min(rows, cols))
            rank_method = "exact"

    sensitivity = _classify_quantization_sensitivity(excess_kurtosis, outlier_ratio, dyn_db)
    return {
        "shape": shape,
        "ndim": ndim,
        "numel": numel,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "rms": round(rms, 6),
        "excess_kurtosis": round(excess_kurtosis, 4),
        "p50_abs": round(p50_abs, 6),
        "p999_abs": round(p999_abs, 6),
        "max_abs": round(max_abs, 6),
        "p01_nonzero_abs": round(p01_nonzero, 6),
        "outlier_ratio_p999_to_median": round(outlier_ratio, 4),
        "dynamic_range_db": round(dyn_db, 2),
        "crest_factor_db": round(crest_db, 2),
        "exceeds_int8_dynamic_range": bool(dyn_db > INT8_THEORETICAL_DYNAMIC_RANGE_DB),
        "effective_rank": er_val,
        "effective_rank_pct": er_pct,
        "max_rank": max_r,
        "effective_rank_method": rank_method,
        "quantization_sensitivity": sensitivity,
    }


def weight_outlier_and_kurtosis_profile(
    weights: Mapping[str, Any],
    *,
    pure_python_rank_cap: int = 48,
) -> dict[str, Any]:
    """Compute per-layer excess kurtosis, 99.9th/median outlier ratio, dynamic range (dB), and effective rank.

    Mathematically diagnoses quantization sensitivity across architectures:
      - High excess kurtosis / outlier ratio / >48.16 dB dynamic range -> FP32 Safe-INT8 required (Voice DSP).
      - Low kurtosis / compact dynamic range / high effective rank -> 0.00% INT8 drift (Read SVTR-LCNet, Sense emb).
    """
    np = _try_import_numpy()
    layers: dict[str, dict[str, Any]] = {}
    for name, tensor in weights.items():
        if np is not None:
            layers[str(name)] = _profile_single_tensor_np(np, tensor)
        else:
            layers[str(name)] = _profile_single_tensor_py(tensor, pure_python_rank_cap=pure_python_rank_cap)

    if not layers:
        return {
            "layer_count": 0,
            "matrix_layer_count": 0,
            "int8_theoretical_ceiling_db": INT8_THEORETICAL_DYNAMIC_RANGE_DB,
            "summary": {
                "mean_excess_kurtosis": 0.0,
                "median_excess_kurtosis": 0.0,
                "max_excess_kurtosis": 0.0,
                "mean_outlier_ratio": 0.0,
                "max_outlier_ratio": 0.0,
                "mean_dynamic_range_db": 0.0,
                "max_dynamic_range_db": 0.0,
                "mean_effective_rank_pct": None,
                "min_effective_rank_pct": None,
                "max_effective_rank_pct": None,
                "layers_exceeding_int8_ceiling": 0,
                "sensitivity_counts": {"fp32_recommended": 0, "int8_sensitive": 0, "int8_safe": 0},
                "top_outlier_layers": [],
            },
            "layers": {},
        }

    kurts = [v["excess_kurtosis"] for v in layers.values()]
    ratios = [v["outlier_ratio_p999_to_median"] for v in layers.values()]
    dyns = [v["dynamic_range_db"] for v in layers.values()]
    rank_pcts = [v["effective_rank_pct"] for v in layers.values() if v["effective_rank_pct"] is not None]

    sens_counts = {"fp32_recommended": 0, "int8_sensitive": 0, "int8_safe": 0}
    for v in layers.values():
        sens_counts[v["quantization_sensitivity"]] = sens_counts.get(v["quantization_sensitivity"], 0) + 1

    ranked_outliers = sorted(
        layers.items(),
        key=lambda kv: (kv[1]["outlier_ratio_p999_to_median"], kv[1]["excess_kurtosis"], kv[1]["dynamic_range_db"]),
        reverse=True,
    )
    top_outliers = [
        {
            "layer": name,
            "shape": info["shape"],
            "excess_kurtosis": info["excess_kurtosis"],
            "outlier_ratio_p999_to_median": info["outlier_ratio_p999_to_median"],
            "dynamic_range_db": info["dynamic_range_db"],
            "effective_rank_pct": info["effective_rank_pct"],
            "quantization_sensitivity": info["quantization_sensitivity"],
        }
        for name, info in ranked_outliers[:5]
    ]

    kurts_sorted = sorted(kurts)
    return {
        "layer_count": len(layers),
        "matrix_layer_count": len(rank_pcts),
        "int8_theoretical_ceiling_db": INT8_THEORETICAL_DYNAMIC_RANGE_DB,
        "summary": {
            "mean_excess_kurtosis": round(sum(kurts) / len(kurts), 4),
            "median_excess_kurtosis": round(_percentile_sorted(kurts_sorted, 50.0), 4),
            "max_excess_kurtosis": round(max(kurts), 4),
            "mean_outlier_ratio": round(sum(ratios) / len(ratios), 4),
            "max_outlier_ratio": round(max(ratios), 4),
            "mean_dynamic_range_db": round(sum(dyns) / len(dyns), 2),
            "max_dynamic_range_db": round(max(dyns), 2),
            "mean_effective_rank_pct": round(sum(rank_pcts) / len(rank_pcts), 2) if rank_pcts else None,
            "min_effective_rank_pct": round(min(rank_pcts), 2) if rank_pcts else None,
            "max_effective_rank_pct": round(max(rank_pcts), 2) if rank_pcts else None,
            "layers_exceeding_int8_ceiling": sum(1 for v in layers.values() if v["exceeds_int8_dynamic_range"]),
            "sensitivity_counts": sens_counts,
            "top_outlier_layers": top_outliers,
        },
        "layers": layers,
    }


# ---------------------------------------------------------------------------
# Pure-Python ONNX protobuf wire decoder (fallback when `onnx` is not installed)
# ---------------------------------------------------------------------------


def _pb_read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _pb_iter_fields(buf: memoryview, start: int, end: int):
    pos = start
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _pb_read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            yield field_num, wire_type, (pos, pos + 8)
            pos += 8
        elif wire_type == 2:
            length, pos = _pb_read_varint(buf, pos)
            yield field_num, wire_type, (pos, pos + length)
            pos += length
        elif wire_type == 5:
            yield field_num, wire_type, (pos, pos + 4)
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type} at byte offset {pos}")


def _pb_parse_tensor_header(
    buf: memoryview,
    start: int,
    end: int,
    *,
    extract_values: bool = False,
) -> dict[str, Any]:
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_slice: tuple[int, int] | None = None
    float_vals: list[float] = []
    int32_vals: list[int] = []
    int64_vals: list[int] = []
    double_vals: list[float] = []
    float_count = 0
    int32_count = 0
    int64_count = 0
    double_count = 0

    for fn, wt, val in _pb_iter_fields(buf, start, end):
        if fn == 1:  # dims
            if wt == 0:
                dims.append(int(val))
            elif wt == 2:
                p, e = val
                while p < e:
                    d, p = _pb_read_varint(buf, p)
                    dims.append(int(d))
        elif fn == 2 and wt == 0:  # data_type
            data_type = int(val)
        elif fn == 4:  # float_data
            if wt == 2:
                p, e = val
                cnt = (e - p) // 4
                float_count += cnt
                if extract_values and cnt:
                    float_vals.extend(struct.unpack(f"<{cnt}f", buf[p:e]))
            elif wt == 5:
                float_count += 1
                if extract_values:
                    float_vals.append(struct.unpack("<f", buf[val[0] : val[1]])[0])
        elif fn == 5:  # int32_data
            if wt == 2:
                p, e = val
                while p < e:
                    v, p = _pb_read_varint(buf, p)
                    int32_count += 1
                    if extract_values:
                        int32_vals.append(int(v))
            elif wt == 0:
                int32_count += 1
                if extract_values:
                    int32_vals.append(int(val))
        elif fn == 7:  # int64_data
            if wt == 2:
                p, e = val
                while p < e:
                    v, p = _pb_read_varint(buf, p)
                    int64_count += 1
                    if extract_values:
                        int64_vals.append(int(v))
            elif wt == 0:
                int64_count += 1
                if extract_values:
                    int64_vals.append(int(val))
        elif fn == 8 and wt == 2:  # name
            name = bytes(buf[val[0] : val[1]]).decode("utf-8", "replace")
        elif fn == 9 and wt == 2:  # raw_data
            raw_slice = val
        elif fn == 10:  # double_data
            if wt == 2:
                p, e = val
                cnt = (e - p) // 8
                double_count += cnt
                if extract_values and cnt:
                    double_vals.extend(struct.unpack(f"<{cnt}d", buf[p:e]))
            elif wt == 1:
                double_count += 1
                if extract_values:
                    double_vals.append(struct.unpack("<d", buf[val[0] : val[1]])[0])

    numel = 1
    for d in dims:
        numel *= d
    raw_len = (raw_slice[1] - raw_slice[0]) if raw_slice is not None else 0
    if not dims and not (raw_len or float_count or int32_count or int64_count or double_count):
        numel = 0
    _, itemsize = _ONNX_DTYPE_INFO.get(data_type, ("OTHER", 4))
    payload_bytes = raw_len if raw_len > 0 else numel * itemsize

    rec: dict[str, Any] = {
        "name": name,
        "data_type": data_type,
        "dims": dims,
        "numel": numel,
        "payload_bytes": payload_bytes,
    }
    if extract_values:
        rec["raw_slice"] = raw_slice
        rec["float_vals"] = float_vals
        rec["int32_vals"] = int32_vals
        rec["int64_vals"] = int64_vals
        rec["double_vals"] = double_vals
    return rec


def _decode_pb_tensor_values(buf: memoryview, rec: dict[str, Any], np: Any | None = None) -> Any | None:
    dt = rec["data_type"]
    dims = rec["dims"]
    numel = rec["numel"]
    raw_slice = rec.get("raw_slice")
    if numel == 0:
        return None

    if np is not None:
        np_dt_map = {
            1: np.float32,
            2: np.uint8,
            3: np.int8,
            4: np.uint16,
            5: np.int16,
            6: np.int32,
            7: np.int64,
            10: np.float16,
            11: np.float64,
        }
        if raw_slice is not None and dt in np_dt_map:
            arr = np.frombuffer(buf[raw_slice[0] : raw_slice[1]], dtype=np_dt_map[dt]).astype(np.float64)
            return arr.reshape(dims) if dims else arr.reshape(())
        if rec.get("float_vals"):
            arr = np.asarray(rec["float_vals"], dtype=np.float64)
            return arr.reshape(dims) if dims else arr.reshape(())
        if rec.get("int32_vals"):
            vals = rec["int32_vals"]
            if dt == 3:
                vals = [v - 256 if v >= 128 else v for v in vals]
            arr = np.asarray(vals, dtype=np.float64)
            return arr.reshape(dims) if dims else arr.reshape(())
        if rec.get("double_vals"):
            arr = np.asarray(rec["double_vals"], dtype=np.float64)
            return arr.reshape(dims) if dims else arr.reshape(())
        return None

    # Pure-Python decoding into flat float list + shape
    vals_py: list[float] | None = None
    if raw_slice is not None:
        raw_bytes = buf[raw_slice[0] : raw_slice[1]]
        if dt == 1:
            a = std_array("f")
            a.frombytes(raw_bytes)
            vals_py = [float(x) for x in a]
        elif dt == 2:
            vals_py = [float(b) for b in raw_bytes]
        elif dt == 3:
            a = std_array("b")
            a.frombytes(raw_bytes)
            vals_py = [float(x) for x in a]
        elif dt == 11:
            a = std_array("d")
            a.frombytes(raw_bytes)
            vals_py = [float(x) for x in a]
    elif rec.get("float_vals"):
        vals_py = [float(x) for x in rec["float_vals"]]
    elif rec.get("int32_vals"):
        vals_py = [float(v - 256 if (dt == 3 and v >= 128) else v) for v in rec["int32_vals"]]
    elif rec.get("double_vals"):
        vals_py = [float(x) for x in rec["double_vals"]]

    if vals_py is None or len(vals_py) != numel:
        return None
    return _nest_flat_list(vals_py, dims)


def _nest_flat_list(flat: Sequence[float], dims: Sequence[int]) -> Any:
    if not dims:
        return float(flat[0]) if flat else 0.0
    if len(dims) == 1:
        return list(flat)
    stride = 1
    for d in dims[1:]:
        stride *= int(d)
    return [_nest_flat_list(flat[i * stride : (i + 1) * stride], dims[1:]) for i in range(int(dims[0]))]


def _parse_onnx_via_library(path: Path) -> dict[str, Any]:
    import onnx

    model = onnx.load(str(path))
    ir_version = int(getattr(model, "ir_version", 0))
    opsets = {str(op.domain): int(op.version) for op in model.opset_import}

    nodes: list[tuple[str, str]] = []
    constant_tensors: list[dict[str, Any]] = []
    for node in model.graph.node:
        nodes.append((str(node.name), str(node.op_type)))
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.HasField("t"):
                    t = attr.t
                    dims = [int(d) for d in t.dims]
                    numel = 1
                    for d in dims:
                        numel *= d
                    raw_len = len(t.raw_data)
                    if not dims and not (raw_len or len(t.float_data) or len(t.int32_data) or len(t.int64_data) or len(t.double_data)):
                        numel = 0
                    _, itemsize = _ONNX_DTYPE_INFO.get(int(t.data_type), ("OTHER", 4))
                    constant_tensors.append(
                        {
                            "name": str(t.name or node.name or "Constant"),
                            "data_type": int(t.data_type),
                            "dims": dims,
                            "numel": numel,
                            "payload_bytes": raw_len if raw_len > 0 else numel * itemsize,
                        }
                    )

    initializers: list[dict[str, Any]] = []
    for t in model.graph.initializer:
        dims = [int(d) for d in t.dims]
        numel = 1
        for d in dims:
            numel *= d
        raw_len = len(t.raw_data)
        if not dims and not (raw_len or len(t.float_data) or len(t.int32_data) or len(t.int64_data) or len(t.double_data)):
            numel = 0
        _, itemsize = _ONNX_DTYPE_INFO.get(int(t.data_type), ("OTHER", 4))
        initializers.append(
            {
                "name": str(t.name),
                "data_type": int(t.data_type),
                "dims": dims,
                "numel": numel,
                "payload_bytes": raw_len if raw_len > 0 else numel * itemsize,
            }
        )

    init_names = {x["name"] for x in initializers}
    inputs = [str(inp.name) for inp in model.graph.input if str(inp.name) not in init_names]
    outputs = [str(out.name) for out in model.graph.output]

    return {
        "parser_backend": "onnx",
        "ir_version": ir_version,
        "opsets": opsets,
        "nodes": nodes,
        "initializers": initializers,
        "constant_tensors": constant_tensors,
        "inputs": inputs,
        "outputs": outputs,
    }


def _parse_onnx_via_protobuf_py(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    buf = memoryview(raw)
    ir_version = 0
    opsets: dict[str, int] = {}
    nodes: list[tuple[str, str]] = []
    initializers: list[dict[str, Any]] = []
    constant_tensors: list[dict[str, Any]] = []
    graph_inputs: list[str] = []
    graph_outputs: list[str] = []

    for fn, wt, val in _pb_iter_fields(buf, 0, len(buf)):
        if fn == 1 and wt == 0:
            ir_version = int(val)
        elif fn == 8 and wt == 2:
            domain = ""
            ver = 0
            for ofn, owt, oval in _pb_iter_fields(buf, val[0], val[1]):
                if ofn == 1 and owt == 2:
                    domain = bytes(buf[oval[0] : oval[1]]).decode("utf-8", "replace")
                elif ofn == 2 and owt == 0:
                    ver = int(oval)
            opsets[domain] = ver
        elif fn == 7 and wt == 2:
            for gfn, gwt, gval in _pb_iter_fields(buf, val[0], val[1]):
                if gfn == 1 and gwt == 2:
                    n_name = ""
                    op_type = ""
                    attr_spans: list[tuple[int, int]] = []
                    for nfn, nwt, nval in _pb_iter_fields(buf, gval[0], gval[1]):
                        if nfn == 3 and nwt == 2:
                            n_name = bytes(buf[nval[0] : nval[1]]).decode("utf-8", "replace")
                        elif nfn == 4 and nwt == 2:
                            op_type = bytes(buf[nval[0] : nval[1]]).decode("utf-8", "replace")
                        elif nfn == 5 and nwt == 2:
                            attr_spans.append(nval)
                    nodes.append((n_name, op_type))
                    if op_type == "Constant":
                        for as_, ae in attr_spans:
                            for afn, awt, aval in _pb_iter_fields(buf, as_, ae):
                                if afn == 5 and awt == 2:  # AttributeProto.t
                                    t_rec = _pb_parse_tensor_header(buf, aval[0], aval[1], extract_values=False)
                                    if not t_rec["name"]:
                                        t_rec["name"] = n_name or "Constant"
                                    constant_tensors.append(t_rec)
                elif gfn == 5 and gwt == 2:
                    initializers.append(_pb_parse_tensor_header(buf, gval[0], gval[1], extract_values=False))
                elif gfn == 11 and gwt == 2:
                    for vfn, vwt, vval in _pb_iter_fields(buf, gval[0], gval[1]):
                        if vfn == 1 and vwt == 2:
                            graph_inputs.append(bytes(buf[vval[0] : vval[1]]).decode("utf-8", "replace"))
                elif gfn == 12 and gwt == 2:
                    for vfn, vwt, vval in _pb_iter_fields(buf, gval[0], gval[1]):
                        if vfn == 1 and vwt == 2:
                            graph_outputs.append(bytes(buf[vval[0] : vval[1]]).decode("utf-8", "replace"))

    init_names = {x["name"] for x in initializers}
    inputs = [n for n in graph_inputs if n not in init_names]
    return {
        "parser_backend": "pure_python_protobuf",
        "ir_version": ir_version,
        "opsets": opsets,
        "nodes": nodes,
        "initializers": initializers,
        "constant_tensors": constant_tensors,
        "inputs": inputs,
        "outputs": graph_outputs,
    }


def _build_onnx_anatomy_report(path: Path, parsed: dict[str, Any], *, max_edge_bytes: int) -> dict[str, Any]:
    size_bytes = int(path.stat().st_size)
    size_mb = round(size_bytes / 1e6, 2)
    headroom_mb = round((max_edge_bytes - size_bytes) / 1e6, 2)
    under_30mb = size_bytes < int(max_edge_bytes)

    nodes: list[tuple[str, str]] = parsed["nodes"]
    op_counter = Counter(op for _, op in nodes)
    op_histogram = dict(sorted(op_counter.items(), key=lambda kv: (-kv[1], kv[0])))

    prec_tensors: Counter[str] = Counter()
    prec_params: Counter[str] = Counter()
    prec_bytes: Counter[str] = Counter()

    parameter_count = 0
    parameter_bytes = 0
    for init in parsed["initializers"]:
        label, _ = _ONNX_DTYPE_INFO.get(int(init["data_type"]), (f"TYPE_{init['data_type']}", 4))
        n = int(init["numel"])
        b = int(init["payload_bytes"])
        prec_tensors[label] += 1
        prec_params[label] += n
        prec_bytes[label] += b
        parameter_count += n
        parameter_bytes += b

    constant_tensor_count = len(parsed["constant_tensors"])
    constant_tensor_params = sum(int(t["numel"]) for t in parsed["constant_tensors"])
    constant_tensor_bytes = sum(int(t["payload_bytes"]) for t in parsed["constant_tensors"])
    total_tensor_bytes = parameter_bytes + constant_tensor_bytes
    graph_overhead_bytes = max(0, size_bytes - total_tensor_bytes)

    all_prec_labels = list(_CANONICAL_PRECISION_KEYS) + sorted(
        k for k in prec_tensors.keys() if k not in _CANONICAL_PRECISION_KEYS
    )
    precision_breakdown: dict[str, dict[str, Any]] = {}
    for lbl in all_prec_labels:
        t_cnt = int(prec_tensors.get(lbl, 0))
        p_cnt = int(prec_params.get(lbl, 0))
        b_cnt = int(prec_bytes.get(lbl, 0))
        precision_breakdown[lbl] = {
            "tensors": t_cnt,
            "params": p_cnt,
            "bytes": b_cnt,
            "pct_params": round(100.0 * p_cnt / max(parameter_count, 1), 2),
            "pct_bytes": round(100.0 * b_cnt / max(parameter_bytes, 1), 2),
        }

    conv_integer_count = int(op_counter.get("ConvInteger", 0))
    qlinear_breakdown = {op: int(cnt) for op, cnt in op_histogram.items() if op.startswith("QLinear")}
    qlinear_ops = sum(qlinear_breakdown.values())
    dynamic_quantize_linear = int(op_counter.get("DynamicQuantizeLinear", 0))
    matmul_integer = int(op_counter.get("MatMulInteger", 0))
    quantize_linear = int(op_counter.get("QuantizeLinear", 0))
    dequantize_linear = int(op_counter.get("DequantizeLinear", 0))
    matmul_nbits = int(op_counter.get("MatMulNBits", 0))
    total_quant_ops = (
        qlinear_ops
        + dynamic_quantize_linear
        + matmul_integer
        + quantize_linear
        + dequantize_linear
        + conv_integer_count
        + matmul_nbits
    )

    dsp_nodes = sorted({nm for nm, _ in nodes if nm and any(kw in nm.lower() for kw in _DSP_KEYWORDS)})

    return {
        "file": path.name,
        "path": str(path),
        "parser_backend": parsed["parser_backend"],
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "max_edge_bytes": int(max_edge_bytes),
        "under_30mb": under_30mb,
        "edge_compliant_30mb": under_30mb,
        "headroom_mb": headroom_mb,
        "ir_version": parsed["ir_version"],
        "opsets": parsed["opsets"],
        "node_count": len(nodes),
        "op_count": len(nodes),
        "unique_op_types": len(op_histogram),
        "op_histogram": op_histogram,
        "initializer_count": len(parsed["initializers"]),
        "parameter_count": parameter_count,
        "parameter_bytes": parameter_bytes,
        "parameter_bytes_pct": round(100.0 * parameter_bytes / max(size_bytes, 1), 2),
        "constant_tensor_count": constant_tensor_count,
        "constant_tensor_params": constant_tensor_params,
        "constant_tensor_bytes": constant_tensor_bytes,
        "constant_tensor_bytes_pct": round(100.0 * constant_tensor_bytes / max(size_bytes, 1), 2),
        "total_tensor_bytes": total_tensor_bytes,
        "graph_overhead_bytes": graph_overhead_bytes,
        "graph_overhead_pct": round(100.0 * graph_overhead_bytes / max(size_bytes, 1), 2),
        "precision_breakdown": precision_breakdown,
        "conv_integer_count": conv_integer_count,
        "zero_conv_integer": conv_integer_count == 0,
        "quant_op_counts": {
            "qlinear_ops": qlinear_ops,
            "qlinear_breakdown": qlinear_breakdown,
            "dynamic_quantize_linear": dynamic_quantize_linear,
            "matmul_integer": matmul_integer,
            "quantize_linear": quantize_linear,
            "dequantize_linear": dequantize_linear,
            "conv_integer": conv_integer_count,
            "matmul_nbits": matmul_nbits,
            "total_quant_ops": total_quant_ops,
        },
        "dsp_fp32_node_count": len(dsp_nodes),
        "dsp_fp32_nodes_sample": dsp_nodes[:12],
        "inputs": parsed["inputs"],
        "outputs": parsed["outputs"],
    }


def audit_onnx_graph_anatomy(
    onnx_path: str | Path,
    *,
    max_edge_bytes: int = MAX_EDGE_FILE_BYTES,
) -> dict[str, Any]:
    """Inspect any exported .onnx model (lazy `import onnx`, pure-Python protobuf fallback).

    Returns exact operator histogram, initializer precision breakdown (FP32/INT8/UINT8/INT64),
    parameter count, parameter-bytes vs graph-overhead bytes, ConvInteger count,
    QLinear*/DynamicQuantizeLinear/MatMulInteger counts, and <30 MB edge compliance.
    """
    path = Path(onnx_path)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {path}")

    try:
        parsed = _parse_onnx_via_library(path)
    except ImportError:
        parsed = _parse_onnx_via_protobuf_py(path)

    return _build_onnx_anatomy_report(path, parsed, max_edge_bytes=max_edge_bytes)


def _dequantize_np(np: Any, w_q: Any, scale: Any, zp: Any | None) -> Any:
    w = w_q.astype(np.float64)
    sc = np.asarray(scale, dtype=np.float64)
    if zp is not None:
        z = np.asarray(zp, dtype=np.float64)
        if z.ndim == 0 or z.size == 1:
            w = w - float(z.reshape(-1)[0])
        elif z.ndim == 1 and w.ndim >= 2:
            if z.size == w.shape[-1]:
                w = w - z.reshape((1,) * (w.ndim - 1) + (-1,))
            elif z.size == w.shape[0]:
                w = w - z.reshape((-1,) + (1,) * (w.ndim - 1))
    if sc.ndim == 0 or sc.size == 1:
        return w * float(sc.reshape(-1)[0])
    if sc.ndim == 1 and w.ndim >= 2:
        if sc.size == w.shape[-1]:
            return w * sc.reshape((1,) * (w.ndim - 1) + (-1,))
        if sc.size == w.shape[0]:
            return w * sc.reshape((-1,) + (1,) * (w.ndim - 1))
    return w


def _dequantize_py(w_nested: Any, dims: Sequence[int], scale: Any, zp: Any | None) -> Any:
    _, flat_w = _infer_shape_and_flatten_py(w_nested)
    _, flat_sc = _infer_shape_and_flatten_py(scale)
    flat_zp = _infer_shape_and_flatten_py(zp)[1] if zp is not None else [0.0]
    if not flat_sc:
        return w_nested

    if len(flat_sc) == 1:
        sc0 = flat_sc[0]
        zp0 = flat_zp[0] if flat_zp else 0.0
        out = [(x - zp0) * sc0 for x in flat_w]
        return _nest_flat_list(out, dims)

    if len(dims) >= 2 and len(flat_sc) == dims[-1]:
        cols = dims[-1]
        has_zp = len(flat_zp) == cols
        zp0 = flat_zp[0] if flat_zp else 0.0
        out = [
            (flat_w[idx] - (flat_zp[idx % cols] if has_zp else zp0)) * flat_sc[idx % cols]
            for idx in range(len(flat_w))
        ]
        return _nest_flat_list(out, dims)

    if len(dims) >= 2 and len(flat_sc) == dims[0]:
        stride = max(len(flat_w) // max(dims[0], 1), 1)
        has_zp = len(flat_zp) == dims[0]
        zp0 = flat_zp[0] if flat_zp else 0.0
        out = [
            (flat_w[idx] - (flat_zp[idx // stride] if has_zp else zp0)) * flat_sc[idx // stride]
            for idx in range(len(flat_w))
        ]
        return _nest_flat_list(out, dims)

    return w_nested


def extract_onnx_weight_tensors(
    onnx_path: str | Path,
    *,
    dequantize: bool = True,
    include_1d: bool = False,
    include_constant_tensors: bool = False,
    min_numel: int = 16,
    max_tensors: int | None = None,
    max_elements_pure_python: int = 250_000,
) -> dict[str, Any]:
    """Extract linear/conv/embedding weight tensors from an ONNX model for kurtosis & rank profiling.

    Automatically dequantizes dynamic-quantized `*_quantized` initializers using their paired
    `*_scale` and `*_zero_point` tensors (per-tensor or per-channel) when `dequantize=True`.
    """
    path = Path(onnx_path)
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {path}")

    np = _try_import_numpy()
    tensors_out: dict[str, Any] = {}

    try:
        import onnx
        from onnx import numpy_helper

        model = onnx.load(str(path))
        init_map = {str(t.name): t for t in model.graph.initializer}
        for name, t in init_map.items():
            if name.endswith(("_scale", "_zero_point")):
                continue
            dt = int(t.data_type)
            if dt not in (1, 2, 3, 10, 11):
                continue
            dims = [int(d) for d in t.dims]
            if not include_1d and len(dims) < 2:
                continue
            numel = 1
            for d in dims:
                numel *= d
            if numel < min_numel:
                continue
            arr = numpy_helper.to_array(t)
            if dequantize and name.endswith("_quantized") and dt in (2, 3):
                base = name[: -len("_quantized")]
                sc_t = init_map.get(f"{base}_scale")
                zp_t = init_map.get(f"{base}_zero_point")
                if sc_t is not None and np is not None:
                    arr = _dequantize_np(
                        np,
                        arr,
                        numpy_helper.to_array(sc_t),
                        numpy_helper.to_array(zp_t) if zp_t is not None else None,
                    )
            tensors_out[name] = arr
            if max_tensors is not None and len(tensors_out) >= max_tensors:
                return tensors_out

        if include_constant_tensors:
            for idx, node in enumerate(model.graph.node):
                if node.op_type != "Constant":
                    continue
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.TENSOR and attr.HasField("t"):
                        t = attr.t
                        if int(t.data_type) not in (1, 10, 11):
                            continue
                        dims = [int(d) for d in t.dims]
                        if len(dims) < 2:
                            continue
                        numel = 1
                        for d in dims:
                            numel *= d
                        if numel < max(min_numel, 256):
                            continue
                        cname = f"const::{node.name or idx}"
                        tensors_out[cname] = numpy_helper.to_array(t)
                        if max_tensors is not None and len(tensors_out) >= max_tensors:
                            return tensors_out
        return tensors_out
    except ImportError:
        pass

    # Pure-Python protobuf extraction fallback
    raw = path.read_bytes()
    buf = memoryview(raw)
    init_recs: dict[str, dict[str, Any]] = {}
    const_recs: list[tuple[str, dict[str, Any]]] = []

    for fn, wt, val in _pb_iter_fields(buf, 0, len(buf)):
        if fn == 7 and wt == 2:
            c_idx = 0
            for gfn, gwt, gval in _pb_iter_fields(buf, val[0], val[1]):
                if gfn == 5 and gwt == 2:
                    rec = _pb_parse_tensor_header(buf, gval[0], gval[1], extract_values=True)
                    init_recs[rec["name"]] = rec
                elif include_constant_tensors and gfn == 1 and gwt == 2:
                    n_name = ""
                    op_type = ""
                    attr_spans: list[tuple[int, int]] = []
                    for nfn, nwt, nval in _pb_iter_fields(buf, gval[0], gval[1]):
                        if nfn == 3 and nwt == 2:
                            n_name = bytes(buf[nval[0] : nval[1]]).decode("utf-8", "replace")
                        elif nfn == 4 and nwt == 2:
                            op_type = bytes(buf[nval[0] : nval[1]]).decode("utf-8", "replace")
                        elif nfn == 5 and nwt == 2:
                            attr_spans.append(nval)
                    if op_type == "Constant":
                        for as_, ae in attr_spans:
                            for afn, awt, aval in _pb_iter_fields(buf, as_, ae):
                                if afn == 5 and awt == 2:
                                    t_rec = _pb_parse_tensor_header(buf, aval[0], aval[1], extract_values=True)
                                    const_recs.append((f"const::{n_name or c_idx}", t_rec))
                                    c_idx += 1

    for name, rec in init_recs.items():
        if name.endswith(("_scale", "_zero_point")):
            continue
        dt = rec["data_type"]
        if dt not in (1, 2, 3, 11):
            continue
        dims = rec["dims"]
        if not include_1d and len(dims) < 2:
            continue
        if rec["numel"] < min_numel:
            continue
        if np is None and rec["numel"] > max_elements_pure_python:
            continue
        val = _decode_pb_tensor_values(buf, rec, np=np)
        if val is None:
            continue
        if dequantize and name.endswith("_quantized") and dt in (2, 3):
            base = name[: -len("_quantized")]
            sc_rec = init_recs.get(f"{base}_scale")
            zp_rec = init_recs.get(f"{base}_zero_point")
            if sc_rec is not None:
                sc_val = _decode_pb_tensor_values(buf, sc_rec, np=np)
                zp_val = _decode_pb_tensor_values(buf, zp_rec, np=np) if zp_rec is not None else None
                if sc_val is not None:
                    val = _dequantize_np(np, val, sc_val, zp_val) if np is not None else _dequantize_py(val, dims, sc_val, zp_val)
        tensors_out[name] = val
        if max_tensors is not None and len(tensors_out) >= max_tensors:
            return tensors_out

    if include_constant_tensors:
        for cname, rec in const_recs:
            if rec["data_type"] not in (1, 11) or len(rec["dims"]) < 2 or rec["numel"] < max(min_numel, 256):
                continue
            if np is None and rec["numel"] > max_elements_pure_python:
                continue
            val = _decode_pb_tensor_values(buf, rec, np=np)
            if val is not None:
                tensors_out[cname] = val
                if max_tensors is not None and len(tensors_out) >= max_tensors:
                    return tensors_out

    return tensors_out


# ---------------------------------------------------------------------------
# Cross-layer Linear CKA matrix + Participation Ratio dimensionality
# ---------------------------------------------------------------------------


def compute_cross_layer_cka_matrix(
    layer_reps: Sequence[Any],
    *,
    layer_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute full L x L symmetric Linear CKA similarity matrix and Participation Ratio per layer.

    Extends 1D adjacent-step CKA to full depth-wise representational geometry.
    Participation Ratio: PR(X) = (tr(X_c^T X_c))^2 / ||X_c^T X_c||_F^2 (exact, rotation & scale invariant).
    """
    n_layers = len(layer_reps)
    if n_layers == 0:
        return {
            "num_layers": 0,
            "num_samples": 0,
            "layer_names": [],
            "layer_dims": [],
            "cka_matrix": [],
            "adjacent_cka": [],
            "first_to_last_cka": None,
            "mean_off_diagonal_cka": None,
            "min_adjacent_transition": None,
            "participation_ratios": [],
            "normalized_participation_ratios_pct": [],
            "mean_participation_ratio": 0.0,
            "effective_depth_ratio": 0.0,
        }

    names = list(layer_names) if layer_names is not None else [f"layer_{i}" for i in range(n_layers)]
    if len(names) != n_layers:
        raise ValueError(f"layer_names length ({len(names)}) must match layer_reps length ({n_layers})")

    np = _try_import_numpy()
    if np is not None:
        centered_mats = []
        dims: list[int] = []
        n_samples: int | None = None
        for idx, rep in enumerate(layer_reps):
            if hasattr(rep, "detach") and callable(rep.detach):
                rep = rep.detach().cpu().numpy()
            arr = np.asarray(rep, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            elif arr.ndim > 2:
                arr = arr.reshape(arr.shape[0], -1)
            if arr.shape[0] == 0 or arr.shape[1] == 0:
                raise ValueError(f"Layer {idx} representation must be nonempty 2D (N, D)")
            if n_samples is None:
                n_samples = int(arr.shape[0])
            elif int(arr.shape[0]) != n_samples:
                raise ValueError(f"All layers must share equal sample count N; got {arr.shape[0]} vs {n_samples}")
            dims.append(int(arr.shape[1]))
            centered_mats.append(arr - np.mean(arr, axis=0, keepdims=True))

        assert n_samples is not None
        # Compute self HSIC ||X^T X||_F^2 and Participation Ratio (||X||_F^2)^2 / ||X^T X||_F^2
        self_hsic: list[float] = []
        pr_list: list[float] = []
        pr_norm_pct: list[float] = []
        for idx, xc in enumerate(centered_mats):
            if n_samples <= xc.shape[1]:
                gram = xc @ xc.T
                hsic_xx = float(np.sum(gram * gram))
            else:
                cov = xc.T @ xc
                hsic_xx = float(np.sum(cov * cov))
            frob_sq = float(np.sum(xc * xc))
            self_hsic.append(hsic_xx)
            pr = (frob_sq * frob_sq) / hsic_xx if hsic_xx > 1e-24 else 0.0
            pr_list.append(round(pr, 4))
            max_dim = max(min(n_samples - 1, dims[idx]), 1)
            pr_norm_pct.append(round(100.0 * pr / max_dim, 2))

        cka_matrix = [[0.0] * n_layers for _ in range(n_layers)]
        for i in range(n_layers):
            cka_matrix[i][i] = 1.0
            for j in range(i + 1, n_layers):
                den = math.sqrt(max(self_hsic[i] * self_hsic[j], 1e-24))
                if self_hsic[i] <= 1e-24 or self_hsic[j] <= 1e-24:
                    val = 0.0
                else:
                    cross = centered_mats[i].T @ centered_mats[j]
                    num = float(np.sum(cross * cross))
                    val = max(0.0, min(1.0, num / den))
                r_val = round(val, 6)
                cka_matrix[i][j] = r_val
                cka_matrix[j][i] = r_val
    else:
        centered_py: list[list[list[float]]] = []
        dims = []
        n_samples = None
        for idx, rep in enumerate(layer_reps):
            rows = [list(map(float, r)) for r in rep]
            if not rows or not rows[0]:
                raise ValueError(f"Layer {idx} representation must be nonempty 2D (N, D)")
            if n_samples is None:
                n_samples = len(rows)
            elif len(rows) != n_samples:
                raise ValueError(f"All layers must share equal sample count N; got {len(rows)} vs {n_samples}")
            d = len(rows[0])
            dims.append(d)
            means = [sum(rows[r][c] for r in range(n_samples)) / float(n_samples) for c in range(d)]
            xc = [[rows[r][c] - means[c] for c in range(d)] for r in range(n_samples)]
            centered_py.append(xc)

        assert n_samples is not None

        def _frob_sq_xt_y(a: list[list[float]], b: list[list[float]], da: int, db: int) -> float:
            tot = 0.0
            for ci in range(da):
                for cj in range(db):
                    s = sum(a[k][ci] * b[k][cj] for k in range(n_samples))
                    tot += s * s
            return tot

        self_hsic = []
        pr_list = []
        pr_norm_pct = []
        for idx, xc in enumerate(centered_py):
            d = dims[idx]
            hsic_xx = _frob_sq_xt_y(xc, xc, d, d)
            frob_sq = sum(v * v for row in xc for v in row)
            self_hsic.append(hsic_xx)
            pr = (frob_sq * frob_sq) / hsic_xx if hsic_xx > 1e-24 else 0.0
            pr_list.append(round(pr, 4))
            max_dim = max(min(n_samples - 1, d), 1)
            pr_norm_pct.append(round(100.0 * pr / max_dim, 2))

        cka_matrix = [[0.0] * n_layers for _ in range(n_layers)]
        for i in range(n_layers):
            cka_matrix[i][i] = 1.0
            for j in range(i + 1, n_layers):
                if self_hsic[i] <= 1e-24 or self_hsic[j] <= 1e-24:
                    val = 0.0
                else:
                    num = _frob_sq_xt_y(centered_py[i], centered_py[j], dims[i], dims[j])
                    den = math.sqrt(max(self_hsic[i] * self_hsic[j], 1e-24))
                    val = max(0.0, min(1.0, num / den))
                r_val = round(val, 6)
                cka_matrix[i][j] = r_val
                cka_matrix[j][i] = r_val

    adjacent_cka = [
        {
            "from_layer": i,
            "to_layer": i + 1,
            "from_name": names[i],
            "to_name": names[i + 1],
            "linear_cka": cka_matrix[i][i + 1],
        }
        for i in range(n_layers - 1)
    ]
    off_diag = [cka_matrix[i][j] for i in range(n_layers) for j in range(i + 1, n_layers)]
    min_adj = min(adjacent_cka, key=lambda x: x["linear_cka"]) if adjacent_cka else None
    first_to_last = cka_matrix[0][-1]

    return {
        "num_layers": n_layers,
        "num_samples": n_samples,
        "layer_names": names,
        "layer_dims": dims,
        "cka_matrix": cka_matrix,
        "adjacent_cka": adjacent_cka,
        "first_to_last_cka": first_to_last,
        "mean_off_diagonal_cka": round(sum(off_diag) / len(off_diag), 6) if off_diag else 1.0,
        "min_adjacent_transition": min_adj,
        "participation_ratios": pr_list,
        "normalized_participation_ratios_pct": pr_norm_pct,
        "mean_participation_ratio": round(sum(pr_list) / len(pr_list), 4),
        "effective_depth_ratio": round(1.0 - first_to_last, 6),
    }


# ---------------------------------------------------------------------------
# Multi-thread CPU Amdahl scaling efficiency & edge sweet-spot recommender
# ---------------------------------------------------------------------------


def compute_thread_scaling_efficiency(latencies_by_threads: Mapping[int | str, float]) -> dict[str, Any]:
    """Compute Amdahl speedup S(t), parallel efficiency E(t)=S(t)/t, and edge sweet-spot thread count."""
    if not latencies_by_threads:
        raise ValueError("latencies_by_threads must be non-empty")

    cleaned: dict[int, float] = {}
    for k, v in latencies_by_threads.items():
        t = int(k)
        lat = float(v)
        if t < 1:
            raise ValueError(f"Thread count must be >= 1, got {t}")
        if not math.isfinite(lat) or lat <= 0.0:
            raise ValueError(f"Latency for {t} threads must be finite and > 0, got {lat!r}")
        cleaned[t] = lat

    ordered_threads = sorted(cleaned.keys())
    base_t = 1 if 1 in cleaned else ordered_threads[0]
    base_lat = cleaned[base_t]

    per_thread: dict[str, dict[str, Any]] = {}
    xs: list[float] = []
    ys: list[float] = []

    for t in ordered_threads:
        lat = cleaned[t]
        speedup = base_lat / lat
        scale_ratio = float(t) / float(base_t)
        efficiency = speedup / scale_ratio
        implied_p: float | None = None
        if t > base_t and base_t == 1:
            x = 1.0 - 1.0 / float(t)
            y = 1.0 - 1.0 / max(speedup, 1e-12)
            implied_p = round(y / x, 4)
            xs.append(x)
            ys.append(y)
        per_thread[str(t)] = {
            "threads": t,
            "latency_ms": round(lat, 4),
            "speedup": round(speedup, 4),
            "parallel_efficiency": round(efficiency, 4),
            "parallel_efficiency_pct": round(100.0 * efficiency, 2),
            "implied_amdahl_parallel_fraction": implied_p,
        }

    # Global Amdahl least-squares fit: 1 - 1/S(t) = p * (1 - 1/t)
    if xs:
        raw_p = sum(x * y for x, y in zip(xs, ys)) / max(sum(x * x for x in xs), 1e-12)
        amdahl_p = max(0.0, min(1.0, raw_p))
        amdahl_s = 1.0 - amdahl_p
        max_theoretical_speedup = round(1.0 / amdahl_s, 2) if amdahl_s > 1e-3 else 1000.0
    else:
        raw_p = 0.0
        amdahl_p = 0.0
        amdahl_s = 1.0
        max_theoretical_speedup = 1.0

    # Edge deployment sweet-spot rule: require >=15% incremental speedup AND >=50% parallel efficiency
    rec_t = base_t
    rec_speedup = per_thread[str(base_t)]["speedup"]
    for t in ordered_threads:
        if t <= base_t:
            continue
        entry = per_thread[str(t)]
        if entry["speedup"] >= 1.15 * rec_speedup and entry["parallel_efficiency"] >= 0.50:
            rec_t = t
            rec_speedup = entry["speedup"]

    fastest_t = min(ordered_threads, key=lambda t: cleaned[t])
    rec_entry = per_thread[str(rec_t)]

    if rec_t == base_t:
        if fastest_t == base_t:
            reason = (
                f"{rec_t}-thread sweet spot: multi-threading adds synchronization overhead "
                f"with no latency reduction over {base_t} thread(s)."
            )
        else:
            f_ent = per_thread[str(fastest_t)]
            reason = (
                f"{rec_t}-thread sweet spot: {fastest_t} threads yields only {f_ent['speedup']:.2f}x speedup "
                f"({f_ent['parallel_efficiency_pct']:.1f}% efficiency), below the 50% edge efficiency threshold."
            )
    else:
        reason = (
            f"{rec_t}-thread sweet spot: achieves {rec_entry['speedup']:.2f}x speedup at "
            f"{rec_entry['parallel_efficiency_pct']:.1f}% parallel efficiency."
        )

    return {
        "baseline_threads": base_t,
        "baseline_latency_ms": round(base_lat, 4),
        "threads_tested": ordered_threads,
        "per_thread": per_thread,
        "amdahl_parallel_fraction_raw": round(raw_p, 4),
        "amdahl_parallel_fraction": round(amdahl_p, 4),
        "amdahl_serial_fraction": round(amdahl_s, 4),
        "amdahl_max_theoretical_speedup": max_theoretical_speedup,
        "fastest_threads": fastest_t,
        "fastest_speedup": per_thread[str(fastest_t)]["speedup"],
        "recommended_edge_threads": rec_t,
        "recommended_speedup": rec_entry["speedup"],
        "recommended_efficiency": rec_entry["parallel_efficiency"],
        "throughput_gain_vs_1t_pct": round(100.0 * (rec_entry["speedup"] - 1.0), 2),
        "recommendation_reason": reason,
    }


# ---------------------------------------------------------------------------
# Exact 3-objective Pareto dominance over (size_mb, latency_or_rtf, error_pct)
# ---------------------------------------------------------------------------


def _extract_pareto_tuple(entry: Mapping[str, Any], idx: int) -> dict[str, Any]:
    name = str(entry.get("name", f"model_{idx}"))
    if "size_mb" not in entry:
        raise ValueError(f"Model {name!r} is missing required field 'size_mb'")
    if "latency_or_rtf" in entry:
        lat = float(entry["latency_or_rtf"])
    elif "latency_ms" in entry:
        lat = float(entry["latency_ms"])
    elif "rtf" in entry:
        lat = float(entry["rtf"])
    else:
        raise ValueError(f"Model {name!r} is missing 'latency_or_rtf' (or 'latency_ms'/'rtf')")
    if "error_pct" not in entry:
        raise ValueError(f"Model {name!r} is missing required field 'error_pct'")

    size_mb = float(entry["size_mb"])
    err_pct = float(entry["error_pct"])
    for fld, val in (("size_mb", size_mb), ("latency_or_rtf", lat), ("error_pct", err_pct)):
        if not math.isfinite(val):
            raise ValueError(f"Model {name!r} has non-finite {fld}: {val!r}")

    is_shobdo = bool(entry["is_shobdo"]) if "is_shobdo" in entry else ("shobdo" in name.lower())
    out = {
        "name": name,
        "size_mb": round(size_mb, 4),
        "latency_or_rtf": round(lat, 6),
        "error_pct": round(err_pct, 4),
        "is_shobdo": is_shobdo,
    }
    if "family" in entry:
        out["family"] = str(entry["family"])
    elif "modality" in entry:
        out["family"] = str(entry["modality"])
    if "metric_note" in entry:
        out["metric_note"] = str(entry["metric_note"])
    return out


def _strictly_dominates(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    va = (a["size_mb"], a["latency_or_rtf"], a["error_pct"])
    vb = (b["size_mb"], b["latency_or_rtf"], b["error_pct"])
    return all(x <= y for x, y in zip(va, vb)) and any(x < y for x, y in zip(va, vb))


def summarize_pareto_dominance(models: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact Pareto-optimal frontier over (size_mb, latency_or_rtf, error_pct) (all minimized)."""
    if not models:
        return {
            "total_models": 0,
            "pareto_frontier": [],
            "dominated_models": [],
            "frontier_names": [],
            "dominated_names": [],
            "best_by_axis": {},
            "shobdo_summary": {
                "shobdo_total": 0,
                "shobdo_on_frontier": 0,
                "shobdo_frontier_rate_pct": 0.0,
                "baseline_total": 0,
                "baseline_on_frontier": 0,
                "baselines_dominated_by_shobdo": [],
                "baselines_dominated_by_shobdo_pct": 0.0,
                "shobdo_dominated_by_baseline": [],
            },
        }

    normalized = [_extract_pareto_tuple(m, i) for i, m in enumerate(models)]
    n = len(normalized)
    dominates_map: list[list[str]] = [[] for _ in range(n)]
    dominated_by_map: list[list[str]] = [[] for _ in range(n)]
    dominated_by_shobdo: list[bool] = [False] * n
    dominated_by_baseline: list[bool] = [False] * n

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _strictly_dominates(normalized[i], normalized[j]):
                dominates_map[i].append(normalized[j]["name"])
                dominated_by_map[j].append(normalized[i]["name"])
                if normalized[i]["is_shobdo"]:
                    dominated_by_shobdo[j] = True
                else:
                    dominated_by_baseline[j] = True

    frontier: list[dict[str, Any]] = []
    dominated: list[dict[str, Any]] = []
    for i, rec in enumerate(normalized):
        is_opt = len(dominated_by_map[i]) == 0
        enriched = {
            **rec,
            "pareto_optimal": is_opt,
            "dominates": dominates_map[i],
            "dominates_count": len(dominates_map[i]),
            "dominated_by": dominated_by_map[i],
        }
        if is_opt:
            frontier.append(enriched)
        else:
            dominated.append(enriched)

    frontier.sort(key=lambda r: (r["error_pct"], r["size_mb"], r["latency_or_rtf"], r["name"]))
    dominated.sort(key=lambda r: (r["error_pct"], r["size_mb"], r["latency_or_rtf"], r["name"]))

    shobdo_models = [r for r in normalized if r["is_shobdo"]]
    baseline_models = [r for r in normalized if not r["is_shobdo"]]
    shobdo_frontier = [r for r in frontier if r["is_shobdo"]]
    baseline_frontier = [r for r in frontier if not r["is_shobdo"]]
    baselines_dom_by_shobdo = [normalized[i]["name"] for i in range(n) if (not normalized[i]["is_shobdo"]) and dominated_by_shobdo[i]]
    shobdo_dom_by_baseline = [normalized[i]["name"] for i in range(n) if normalized[i]["is_shobdo"] and dominated_by_baseline[i]]

    best_size = min(normalized, key=lambda r: (r["size_mb"], r["error_pct"]))
    best_lat = min(normalized, key=lambda r: (r["latency_or_rtf"], r["error_pct"]))
    best_err = min(normalized, key=lambda r: (r["error_pct"], r["size_mb"]))

    return {
        "total_models": n,
        "pareto_frontier": frontier,
        "dominated_models": dominated,
        "frontier_names": [r["name"] for r in frontier],
        "dominated_names": [r["name"] for r in dominated],
        "best_by_axis": {
            "min_size_mb": {"name": best_size["name"], "size_mb": best_size["size_mb"]},
            "min_latency_or_rtf": {"name": best_lat["name"], "latency_or_rtf": best_lat["latency_or_rtf"]},
            "min_error_pct": {"name": best_err["name"], "error_pct": best_err["error_pct"]},
        },
        "shobdo_summary": {
            "shobdo_total": len(shobdo_models),
            "shobdo_on_frontier": len(shobdo_frontier),
            "shobdo_frontier_rate_pct": round(100.0 * len(shobdo_frontier) / max(len(shobdo_models), 1), 2) if shobdo_models else 0.0,
            "baseline_total": len(baseline_models),
            "baseline_on_frontier": len(baseline_frontier),
            "baselines_dominated_by_shobdo": baselines_dom_by_shobdo,
            "baselines_dominated_by_shobdo_pct": (
                round(100.0 * len(baselines_dom_by_shobdo) / max(len(baseline_models), 1), 2) if baseline_models else 0.0
            ),
            "shobdo_dominated_by_baseline": shobdo_dom_by_baseline,
        },
    }


# ---------------------------------------------------------------------------
# Emission / logit entropy helpers (shared across Ear CTC, Read SVTR, Sense)
# ---------------------------------------------------------------------------


def shannon_entropy_bits(probs: Sequence[float]) -> float:
    """Compute discrete Shannon entropy in bits H(p) = -sum_i p_i log2(p_i)."""
    h = 0.0
    for p in probs:
        fp = float(p)
        if fp > 1e-15:
            h -= fp * math.log2(fp)
    return max(0.0, h)


def log_probs_entropy_and_margin(log_probs: Sequence[float]) -> dict[str, float]:
    """Compute Shannon entropy (bits), top-1 confidence, and top-1 vs top-2 prob margin from log-probs/logits."""
    vals = [float(x) for x in log_probs]
    if not vals:
        return {"entropy_bits": 0.0, "top1_prob": 0.0, "top2_prob": 0.0, "prob_margin": 0.0, "top1_id": -1}
    mx = max(vals)
    exps = [math.exp(v - mx) for v in vals]
    denom = sum(exps)
    probs = [e / denom for e in exps]
    ent = shannon_entropy_bits(probs)
    top1_id = max(range(len(probs)), key=probs.__getitem__)
    top1_p = probs[top1_id]
    top2_p = max((probs[i] for i in range(len(probs)) if i != top1_id), default=0.0)
    return {
        "entropy_bits": round(ent, 6),
        "top1_prob": round(top1_p, 6),
        "top2_prob": round(top2_p, 6),
        "prob_margin": round(top1_p - top2_p, 6),
        "top1_id": int(top1_id),
    }


__all__ = [
    "INT8_THEORETICAL_DYNAMIC_RANGE_DB",
    "MAX_EDGE_FILE_BYTES",
    "audit_onnx_graph_anatomy",
    "compute_cross_layer_cka_matrix",
    "compute_thread_scaling_efficiency",
    "extract_onnx_weight_tensors",
    "log_probs_entropy_and_margin",
    "shannon_entropy_bits",
    "summarize_pareto_dominance",
    "weight_outlier_and_kurtosis_profile",
]
