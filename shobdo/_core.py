"""Shared zero-bloat core runtime primitives for Shobdo (`shobdo._core`).

Provides tuned ONNX Runtime session construction, finite strict-JSON serialization,
ONNX op validation/canonicalization, and vectorized NumPy fast paths with automatic
pure-Python fallback when optional binary extensions are absent.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from typing import Any

_OPT_MAP = {
    "all": "ORT_ENABLE_ALL",
    "extended": "ORT_ENABLE_EXTENDED",
    "basic": "ORT_ENABLE_BASIC",
    "disable": "ORT_DISABLE_ALL",
}

_POPCOUNT_LUT: Any = None
_MEL_MATRIX_CACHE: dict[tuple[int, int, int, float, float, int], tuple[Any, Any]] = {}
_FIR_POLYPHASE_CACHE: dict[tuple[int, int, int], tuple[int, int, Any]] = {}


def _try_numpy() -> Any | None:
    try:
        import numpy as np

        return np
    except ImportError:
        return None


def create_ort_session(
    path: str | Path,
    threads: int = 1,
    *,
    opt_level: str = "all",
    providers: Sequence[str] | None = None,
) -> Any:
    """Create a tuned CPU ONNX Runtime session (`ORT_ENABLE_ALL` + mem reuse + SEQUENTIAL)."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    n_threads = max(1, int(threads))
    opts.intra_op_num_threads = n_threads
    opts.inter_op_num_threads = 1

    opt_enum = getattr(ort, "GraphOptimizationLevel", None)
    attr = _OPT_MAP.get(str(opt_level).lower(), "ORT_ENABLE_ALL")
    if opt_enum is not None and hasattr(opt_enum, attr):
        opts.graph_optimization_level = getattr(opt_enum, attr)

    for field, value in (
        ("enable_mem_pattern", True),
        ("enable_cpu_mem_arena", True),
        ("enable_mem_reuse", True),
    ):
        try:
            setattr(opts, field, value)
        except Exception:
            pass

    exec_mode = getattr(ort, "ExecutionMode", None)
    if exec_mode is not None and hasattr(exec_mode, "ORT_SEQUENTIAL"):
        try:
            opts.execution_mode = exec_mode.ORT_SEQUENTIAL
        except Exception:
            pass

    if hasattr(opts, "add_session_config_entry"):
        try:
            opts.add_session_config_entry("session.set_denormal_as_zero", "1")
        except Exception:
            pass

    return ort.InferenceSession(
        str(path),
        opts,
        providers=list(providers or ["CPUExecutionProvider"]),
    )


def sanitize_finite_json(obj: Any) -> Any:
    """Validate finite floats recursively and normalize tuples/Paths for strict JSON."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in JSON payload: {obj!r}")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite_json(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        return sanitize_finite_json(obj.item())
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return sanitize_finite_json(obj.tolist())
    raise TypeError(f"Unsupported type for strict JSON serialization: {type(obj).__name__}")


def write_strict_json(
    path: str | Path,
    payload: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
) -> Path:
    """Atomically write strict UTF-8 JSON (`allow_nan=False`) via temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cleaned = sanitize_finite_json(payload)
    separators = (",", ":") if indent is None else None
    text = json.dumps(
        cleaned,
        ensure_ascii=False,
        indent=indent,
        separators=separators,
        sort_keys=sort_keys,
        allow_nan=False,
    ) + "\n"
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)
    return target


def count_onnx_ops(node_ops_or_model: Any) -> dict[str, Any]:
    """Count total operators, `ConvInteger`, and `MatMulNBits` from a model or op sequence."""
    if hasattr(node_ops_or_model, "graph") and hasattr(node_ops_or_model.graph, "node"):
        ops_iter: Iterable[str] = (str(n.op_type) for n in node_ops_or_model.graph.node)
    elif hasattr(node_ops_or_model, "node"):
        ops_iter = (str(n.op_type) for n in node_ops_or_model.node)
    else:
        ops_iter = (
            str(item.op_type) if hasattr(item, "op_type") else str(item)
            for item in node_ops_or_model
        )

    counts: Counter[str] = Counter(ops_iter)
    total_nodes = int(sum(counts.values()))
    conv_int = int(counts.get("ConvInteger", 0))
    matmul_nbits = int(counts.get("MatMulNBits", 0))
    return {
        "total_nodes": total_nodes,
        "conv_integer_nodes": conv_int,
        "matmul_nbits_nodes": matmul_nbits,
        "op_counts": dict(sorted(counts.items())),
    }


def validate_onnx_ops(
    node_ops_or_model: Any,
    *,
    size_bytes: int | None = None,
    max_bytes: int | None = None,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Enforce `ConvInteger == 0`, `MatMulNBits == 0`, and optional shard size cap."""
    stats = count_onnx_ops(node_ops_or_model)
    eff_size = int(size_bytes) if size_bytes is not None else 0
    size_ok = True if (max_bytes is None or size_bytes is None) else (eff_size <= int(max_bytes))
    ops_ok = stats["conv_integer_nodes"] == 0 and stats["matmul_nbits_nodes"] == 0
    report = {
        **stats,
        "size_bytes": eff_size if size_bytes is not None else None,
        "size_mb": round(eff_size / (1024.0 * 1024.0), 4) if size_bytes is not None else None,
        "max_bytes": int(max_bytes) if max_bytes is not None else None,
        "ops_ok": ops_ok,
        "size_ok": size_ok,
        "ok": bool(ops_ok and size_ok),
    }
    if raise_on_fail and not report["ok"]:
        raise ValueError(
            f"ONNX export gate failed: ConvInteger={stats['conv_integer_nodes']}, "
            f"MatMulNBits={stats['matmul_nbits_nodes']}, size={eff_size}B (max={max_bytes})"
        )
    return report


def canonicalize_onnx(model_or_path: Any, out_path: str | Path | None = None) -> dict[str, Any]:
    """Run ONNX shape inference & op check on a ModelProto or `.onnx` file path."""
    import onnx

    src_path = Path(model_or_path) if isinstance(model_or_path, (str, Path)) else None
    model = onnx.load(str(src_path)) if src_path is not None else model_or_path
    before = count_onnx_ops(model)
    shape_inferred = False
    try:
        model = onnx.shape_inference.infer_shapes(model)
        shape_inferred = True
    except Exception:
        pass

    # Prune pass-through Identity nodes when safely internal (never touch graph outputs directly).
    out_names = {o.name for o in model.graph.output}
    in_names = {i.name for i in model.graph.input}
    producer_count: Counter[str] = Counter()
    for node in model.graph.node:
        for inp in node.input:
            if inp:
                producer_count[inp] += 1

    remap: dict[str, str] = {}
    kept_nodes = []
    removed_identities = 0
    for node in model.graph.node:
        cur_inputs = [remap.get(x, x) for x in node.input]
        del node.input[:]
        node.input.extend(cur_inputs)
        if (
            node.op_type == "Identity"
            and len(node.input) == 1
            and len(node.output) == 1
            and node.input[0] not in in_names
            and node.output[0] not in out_names
        ):
            remap[node.output[0]] = node.input[0]
            removed_identities += 1
            continue
        kept_nodes.append(node)

    if removed_identities > 0:
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)

    target = Path(out_path) if out_path is not None else src_path
    if target is not None:
        onnx.save(model, str(target))
    after = count_onnx_ops(model)
    return {
        "shape_inferred": shape_inferred,
        "removed_identities": removed_identities,
        "nodes_before": before["total_nodes"],
        "nodes_after": after["total_nodes"],
        "size_bytes": target.stat().st_size if target is not None and target.is_file() else None,
        **after,
    }


def _get_popcount_lut(np: Any) -> Any:
    global _POPCOUNT_LUT
    if _POPCOUNT_LUT is None:
        _POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return _POPCOUNT_LUT


@lru_cache(maxsize=8)
def _build_htk_mel_dense_py(
    sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float, win_len: int
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    n_bins = n_fft // 2 + 1
    win = tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * i / win_len) for i in range(win_len))
    m_lo = 2595.0 * math.log10(1.0 + fmin / 700.0)
    m_hi = 2595.0 * math.log10(1.0 + fmax / 700.0)
    m_pts = [m_lo + (m_hi - m_lo) * i / (n_mels + 1) for i in range(n_mels + 2)]
    hz_pts = [700.0 * (10.0 ** (m / 2595.0) - 1.0) for m in m_pts]
    freqs = [sr * k / n_fft for k in range(n_bins)]
    mat: list[tuple[float, ...]] = []
    for k, f in enumerate(freqs):
        row: list[float] = []
        for m in range(n_mels):
            left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
            if left < f < center:
                w = (f - left) / max(center - left, 1e-12)
            elif center <= f < right:
                w = (right - f) / max(right - center, 1e-12)
            else:
                w = 0.0
            row.append(w)
        mat.append(tuple(row))
    return win, tuple(mat)


def _get_np_mel_tables(
    np: Any, sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float, win_len: int
) -> tuple[Any, Any]:
    key = (int(sr), int(n_fft), int(n_mels), float(fmin), float(fmax), int(win_len))
    cached = _MEL_MATRIX_CACHE.get(key)
    if cached is not None:
        return cached
    win_t, mat_t = _build_htk_mel_dense_py(*key)
    win_np = np.asarray(win_t, dtype=np.float64)
    mat_np = np.asarray(mat_t, dtype=np.float64)
    _MEL_MATRIX_CACHE[key] = (win_np, mat_np)
    return win_np, mat_np


def _get_fir_polyphase_table(np: Any, src_sr: int, dst_sr: int, half_taps: int) -> tuple[int, int, Any] | None:
    key = (int(src_sr), int(dst_sr), int(half_taps))
    cached = _FIR_POLYPHASE_CACHE.get(key)
    if cached is not None:
        return cached
    g = math.gcd(key[0], key[1])
    l_per, m_step = key[1] // g, key[0] // g
    if l_per > 4096:
        return None
    ratio = float(dst_sr) / float(src_sr)
    cutoff = min(1.0, ratio) * 0.95
    taps = np.arange(-half_taps + 1, half_taps + 1, dtype=np.float64)
    frac = ((np.arange(l_per, dtype=np.float64) * m_step) / float(l_per)) % 1.0
    d = frac[:, None] - taps[None, :]
    x = cutoff * d
    ax = np.abs(x)
    sinc = np.where(ax < 1e-8, 1.0, np.sin(np.pi * x) / np.where(ax < 1e-8, 1.0, np.pi * x))
    u = (d + half_taps) / float(2.0 * half_taps)
    win = np.where((u >= 0.0) & (u <= 1.0), 0.5 - 0.5 * np.cos(2.0 * np.pi * u), 0.0)
    raw = sinc * win * cutoff
    wsum = raw.sum(axis=1, keepdims=True)
    w_norm = np.where(np.abs(wsum) > 1e-12, raw / np.where(np.abs(wsum) > 1e-12, wsum, 1.0), 0.0)
    res = (l_per, m_step, w_norm)
    _FIR_POLYPHASE_CACHE[key] = res
    return res


def _resample_fir_exact_slice(
    np: Any, arr: Any, o: Any, ratio: float, cutoff: float, half_taps: int
) -> Any:
    n_in = int(arr.size)
    taps = np.arange(-half_taps + 1, half_taps + 1, dtype=np.int64)
    pos = o / ratio
    c = np.floor(pos).astype(np.int64)
    idx = c[:, None] + taps[None, :]
    valid = (idx >= 0) & (idx < n_in)
    idx_clip = np.clip(idx, 0, n_in - 1)
    d = pos[:, None] - idx
    x = cutoff * d
    ax = np.abs(x)
    sinc = np.where(ax < 1e-8, 1.0, np.sin(np.pi * x) / np.where(ax < 1e-8, 1.0, np.pi * x))
    u = (d + half_taps) / float(2.0 * half_taps)
    win = np.where((u >= 0.0) & (u <= 1.0), 0.5 - 0.5 * np.cos(2.0 * np.pi * u), 0.0)
    w = np.where(valid, sinc * win * cutoff, 0.0)
    acc = np.sum(arr[idx_clip] * w, axis=1)
    wsum = np.sum(w, axis=1)
    nz = np.abs(wsum) > 1e-12
    return np.where(nz, acc / np.where(nz, wsum, 1.0), 0.0)


def fast_resample_fir(
    pcm: Sequence[float] | Any,
    src_sr: int,
    dst_sr: int = 16000,
    half_taps: int = 8,
    *,
    return_numpy: bool = False,
) -> list[float] | Any | None:
    """Vectorized periodic polyphase Hann-windowed sinc FIR resampler matching `resample_fir`."""
    np = _try_numpy()
    if np is None:
        return None
    arr = np.asarray(pcm, dtype=np.float64).reshape(-1)
    n_in = int(arr.size)
    if int(src_sr) == int(dst_sr) or n_in == 0:
        return arr if return_numpy else arr.tolist()

    ratio = float(dst_sr) / float(src_sr)
    cutoff = min(1.0, ratio) * 0.95
    n_out = max(1, int(math.floor(n_in * ratio)))
    poly = _get_fir_polyphase_table(np, int(src_sr), int(dst_sr), int(half_taps))

    if poly is not None and n_in > 2 * half_taps + 2:
        l_per, m_step, w_norm = poly
        o_start = min(n_out, int(math.ceil(((half_taps - 1) * l_per) / float(m_step))))
        o_end = max(o_start, min(n_out, int(math.floor(((n_in - half_taps) * l_per) / float(m_step)))))
        out = np.empty((n_out,), dtype=np.float64)
        if o_start > 0:
            out[:o_start] = _resample_fir_exact_slice(
                np, arr, np.arange(0, o_start, dtype=np.float64), ratio, cutoff, half_taps
            )
        if o_end > o_start:
            o_mid = np.arange(o_start, o_end, dtype=np.int64)
            c_mid = (o_mid * m_step) // l_per
            w_rows = w_norm[o_mid % l_per]
            acc = np.zeros((o_mid.size,), dtype=np.float64)
            for k, tap in enumerate(range(-half_taps + 1, half_taps + 1)):
                acc += arr[c_mid + tap] * w_rows[:, k]
            out[o_start:o_end] = acc
        if o_end < n_out:
            out[o_end:] = _resample_fir_exact_slice(
                np, arr, np.arange(o_end, n_out, dtype=np.float64), ratio, cutoff, half_taps
            )
        return out if return_numpy else out.tolist()

    out = np.empty((n_out,), dtype=np.float64)
    chunk_sz = 65536
    for start in range(0, n_out, chunk_sz):
        end = min(n_out, start + chunk_sz)
        out[start:end] = _resample_fir_exact_slice(
            np, arr, np.arange(start, end, dtype=np.float64), ratio, cutoff, half_taps
        )
    return out if return_numpy else out.tolist()


def fast_log_mel_80(
    pcm: Sequence[float] | Any,
    *,
    prev_sample: float = 0.0,
    sr: int = 16000,
    n_fft: int = 512,
    hop: int = 160,
    win_len: int = 400,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float = 8000.0,
    preemph: float = 0.97,
    log_floor: float = 1e-6,
    mean: Sequence[float] | None = None,
    inv_std: Sequence[float] | None = None,
) -> tuple[Any, float] | None:
    """Vectorized 16 kHz log-mel extractor matching `shobdo_ear.frontend.extract_log_mel`."""
    np = _try_numpy()
    if np is None:
        return None
    arr = np.asarray(pcm, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return np.empty((0, n_mels), dtype=np.float64), float(prev_sample)

    last_sample = float(arr[-1])
    n_frames = max(0, (n - win_len) // hop + 1)
    if n_frames == 0:
        return np.empty((0, n_mels), dtype=np.float64), last_sample

    pre = arr.copy()
    pre[0] -= preemph * float(prev_sample)
    if n > 1:
        pre[1:] -= preemph * arr[:-1]

    frames = np.lib.stride_tricks.sliding_window_view(pre, win_len)[::hop]
    if frames.shape[0] > n_frames:
        frames = frames[:n_frames]

    win_np, mel_mat = _get_np_mel_tables(np, sr, n_fft, n_mels, fmin, fmax, win_len)
    spec = np.fft.rfft(frames * win_np, n=n_fft, axis=1)
    pwr = spec.real * spec.real + spec.imag * spec.imag
    energies = pwr @ mel_mat
    log_mel = np.log(np.maximum(energies, log_floor))
    if mean is not None and inv_std is not None:
        m_arr = np.asarray(mean, dtype=np.float64).reshape(1, n_mels)
        s_arr = np.asarray(inv_std, dtype=np.float64).reshape(1, n_mels)
        log_mel = (log_mel - m_arr) * s_arr
    return log_mel, last_sample


def fast_log_mel_40_centered(
    pcm: Sequence[float] | Any,
    *,
    sr: int = 16000,
    n_fft: int = 512,
    hop: int = 160,
    win_len: int = 400,
    n_mels_80: int = 80,
) -> Any | None:
    """Vectorized temporal-mean-centered 40-bin log-mel features `(T, 40)` float32."""
    np = _try_numpy()
    if np is None:
        return None
    res = fast_log_mel_80(pcm, sr=sr, n_fft=n_fft, hop=hop, win_len=win_len, n_mels=n_mels_80)
    if res is None:
        return None
    m80, _ = res
    if m80.shape[0] == 0:
        return np.empty((0, n_mels_80 // 2), dtype=np.float32)
    m40 = 0.5 * (m80[:, 0::2] + m80[:, 1::2])
    m40 = m40 - m40.mean(axis=0, keepdims=True)
    return m40.astype(np.float32)


def pack_binary_matrix(vectors: Any, dim: int | None = None) -> Any | None:
    """Pack `[N, D]` float vectors into MSB-first uint8 `[N, ceil(eff_dim / 8)]` bitmasks."""
    np = _try_numpy()
    if np is None:
        return None
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty vector matrix, got shape {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Non-finite float in pack_binary_matrix")
    width = arr.shape[1]
    eff_dim = width if dim is None else int(dim)
    if eff_dim <= 0 or eff_dim > width:
        raise ValueError(f"Requested dim={eff_dim} out of range [1, {width}]")
    if arr.shape[0] == 0:
        return np.empty((0, (eff_dim + 7) // 8), dtype=np.uint8)
    bits = (arr[:, :eff_dim] > 0.0).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="big")


def hamming_topk_fast(
    query_vec_or_bits: Any,
    corpus_bytes_or_rows: Any,
    *,
    n_bits: int | None = None,
    top_k: int | None = None,
) -> Any | None:
    """Exact bitwise Hamming similarity `(N,)` or `(indices, scores)` using a 256-entry LUT."""
    np = _try_numpy()
    if np is None:
        return None
    if isinstance(query_vec_or_bits, (bytes, bytearray, memoryview)):
        q_bytes = np.frombuffer(bytes(query_vec_or_bits), dtype=np.uint8)
        eff_bits = int(q_bytes.size * 8 if n_bits is None else n_bits)
    else:
        q_tmp = np.asarray(query_vec_or_bits)
        if q_tmp.dtype == np.uint8:
            q_bytes = q_tmp.reshape(-1)
            eff_bits = int(q_bytes.size * 8 if n_bits is None else n_bits)
        else:
            q_bytes = pack_binary_matrix(q_tmp.astype(np.float32), dim=n_bits)[0]
            eff_bits = int(n_bits if n_bits is not None else q_tmp.shape[-1])

    if isinstance(corpus_bytes_or_rows, np.ndarray) and corpus_bytes_or_rows.dtype == np.uint8:
        mat = corpus_bytes_or_rows
    else:
        rows = list(corpus_bytes_or_rows)
        if not rows:
            empty = np.empty((0,), dtype=np.float64)
            return (np.empty((0,), dtype=np.int64), empty) if top_k is not None else empty
        mat = np.asarray([np.frombuffer(bytes(r), dtype=np.uint8) for r in rows], dtype=np.uint8)

    n_bytes = q_bytes.size
    if mat.shape[0] == 0:
        empty = np.empty((0,), dtype=np.float64)
        return (np.empty((0,), dtype=np.int64), empty) if top_k is not None else empty
    if mat.shape[1] < n_bytes:
        raise ValueError(f"Corpus byte width {mat.shape[1]} < query byte width {n_bytes}")
    mat_sub = np.ascontiguousarray(mat[:, :n_bytes])
    rem = eff_bits & 7
    has_bwc = hasattr(np, "bitwise_count")
    if rem == 0 and has_bwc and (n_bytes & 7) == 0 and mat_sub.flags["C_CONTIGUOUS"]:
        q64 = np.ascontiguousarray(q_bytes).view(np.uint64)
        dists = np.bitwise_count(np.bitwise_xor(mat_sub.view(np.uint64), q64)).sum(axis=1, dtype=np.int64)
    elif has_bwc and rem == 0:
        dists = np.bitwise_count(np.bitwise_xor(mat_sub, q_bytes[None, :])).sum(axis=1, dtype=np.int64)
    else:
        xor_arr = np.bitwise_xor(mat_sub, q_bytes[None, :])
        if rem:
            xor_arr[:, -1] &= (0xFF << (8 - rem)) & 0xFF
        if has_bwc:
            dists = np.bitwise_count(xor_arr).sum(axis=1, dtype=np.int64)
        else:
            dists = _get_popcount_lut(np)[xor_arr].sum(axis=1, dtype=np.int64)
    sims = np.clip(1.0 - dists.astype(np.float64) / float(eff_bits), 0.0, 1.0)
    if top_k is None:
        return sims
    k = max(1, min(int(top_k), sims.shape[0]))
    order = np.argsort(-sims, kind="stable")[:k]
    return order, sims[order]


def cosine_topk_fast(
    query_vec: Any,
    corpus_mat: Any,
    *,
    dim: int | None = None,
    top_k: int | None = None,
    already_normalized: bool = False,
) -> Any | None:
    """Vectorized Matryoshka cosine similarity `(N,)` or `(indices, scores)`."""
    np = _try_numpy()
    if np is None:
        return None
    mat = np.asarray(corpus_mat, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D corpus matrix, got shape {mat.shape}")
    if mat.shape[0] == 0:
        empty = np.empty((0,), dtype=np.float64)
        return (np.empty((0,), dtype=np.int64), empty) if top_k is not None else empty
    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    width = min(int(mat.shape[1]), int(q.size))
    eff_dim = width if dim is None else int(dim)
    if eff_dim <= 0 or eff_dim > width:
        raise ValueError(f"Requested dim={eff_dim} out of range [1, {width}]")
    sub_m = mat[:, :eff_dim]
    sub_q = q[:eff_dim]
    if not already_normalized:
        m_norms = np.linalg.norm(sub_m, axis=1, keepdims=True)
        sub_m = np.where(m_norms > 1e-12, sub_m / np.maximum(m_norms, np.float32(1e-12)), np.float32(0.0))
        q_norm = float(np.linalg.norm(sub_q))
        sub_q = (sub_q / np.float32(q_norm)) if q_norm > 1e-12 else np.zeros((eff_dim,), dtype=np.float32)
    scores = np.clip((sub_m @ sub_q).astype(np.float64), -1.0, 1.0)
    if top_k is None:
        return scores
    k = max(1, min(int(top_k), scores.shape[0]))
    order = np.argsort(-scores, kind="stable")[:k]
    return order, scores[order]


__all__ = [
    "canonicalize_onnx",
    "cosine_topk_fast",
    "count_onnx_ops",
    "create_ort_session",
    "dedup_canonicalize_onnx",
    "fast_log_mel_40_centered",
    "fast_log_mel_80",
    "fast_resample_fir",
    "hamming_topk_fast",
    "pack_binary_matrix",
    "quantize_selective_matmul_int8",
    "sanitize_finite_json",
    "validate_edge_onnx_ops",
    "validate_onnx_ops",
    "write_strict_json",
]


def dedup_canonicalize_onnx(onnx_path: str | Path) -> None:
    """Strip internal Identity chains and SHA-256-deduplicate ONNX initializers in-place."""
    import hashlib
    import onnx
    from onnx import numpy_helper

    p = Path(onnx_path)
    m = onnx.load(str(p))
    id_map = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity"}

    def _res(name: str) -> str:
        seen: set[str] = set()
        while name in id_map and name not in seen:
            seen.add(name)
            name = id_map[name]
        return name

    for n in m.graph.node:
        for i, inp in enumerate(n.input):
            n.input[i] = _res(inp)
    g_outs = {o.name for o in m.graph.output}
    kept = [n for n in m.graph.node if not (n.op_type == "Identity" and n.output[0] not in g_outs)]
    used = {inp for n in kept for inp in n.input} | g_outs
    seen_h: dict[tuple[str, tuple[int, ...], str], str] = {}
    dedup: dict[str, str] = {}
    final_inits = []
    for t in m.graph.initializer:
        if t.name not in used:
            continue
        arr = numpy_helper.to_array(t)
        key = (str(arr.dtype), arr.shape, hashlib.sha256(arr.tobytes()).hexdigest())
        if key in seen_h:
            dedup[t.name] = seen_h[key]
        else:
            seen_h[key] = t.name
            final_inits.append(t)
    for n in kept:
        for i, inp in enumerate(n.input):
            if inp in dedup:
                n.input[i] = dedup[inp]
    del m.graph.node[:]
    m.graph.node.extend(kept)
    del m.graph.initializer[:]
    m.graph.initializer.extend(final_inits)
    onnx.save(m, str(p))


def validate_edge_onnx_ops(
    label: str,
    op_types: Iterable[str],
    *,
    size_bytes: int,
    max_bytes: int,
    strict_lt: bool = True,
    allow_matmul_nbits: bool = False,
    include_conv_and_hist: bool = True,
) -> dict[str, Any]:
    """Fail-closed edge ONNX gate checking ConvInteger/MatMulNBits and strict size cap."""
    stats = validate_onnx_ops(op_types, size_bytes=int(size_bytes), max_bytes=(int(max_bytes) - 1 if strict_lt else int(max_bytes)), raise_on_fail=False)
    hist, conv_int, mm_nb = stats["op_counts"], stats["conv_integer_nodes"], stats["matmul_nbits_nodes"]
    if conv_int > 0:
        raise ValueError(f"{label} ONNX must NOT contain ConvInteger (found {conv_int})")
    if not allow_matmul_nbits and mm_nb > 0:
        raise ValueError(f"{label} ONNX must NOT contain MatMulNBits (found {mm_nb})")
    sz, cap = int(size_bytes), int(max_bytes)
    if sz <= 0 or not stats["size_ok"]:
        raise ValueError(f"{label} ONNX must be in (0, {cap:,}) bytes, got {sz:,}")
    res: dict[str, Any] = {
        "ok": True,
        "size_bytes": sz,
        "size_mb": round(sz / 1e6, 4),
        "conv_integer_nodes": conv_int,
        "matmul_nbits_nodes": mm_nb,
        "matmul_integer_nodes": int(hist.get("MatMulInteger", 0)),
        "dynamic_quantize_nodes": int(hist.get("DynamicQuantizeLinear", 0)),
        "total_nodes": stats["total_nodes"],
    }
    if include_conv_and_hist:
        res.update({"size_kb": round(sz / 1024.0, 2), "conv_nodes": int(hist.get("Conv", 0)), "op_histogram": hist})
    return res


def quantize_selective_matmul_int8(
    fp32_path: str | Path,
    int8_path: str | Path,
    *,
    exclude_keywords: Sequence[str] = (),
    exact_exclude_nodes: Sequence[str] = (),
    matmul_only_excl: bool = True,
    per_channel: bool = False,
) -> list[str]:
    """Canonicalize FP32 ONNX, selectively quantize unprotected MatMuls to INT8, and re-canonicalize."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32_p, int8_p = Path(fp32_path), Path(int8_path)
    dedup_canonicalize_onnx(fp32_p)
    fp32_g = onnx.load(str(fp32_p))
    exact_set = set(exact_exclude_nodes)
    excl = [
        n.name for n in fp32_g.graph.node
        if n.name and (
            n.name in exact_set
            or ((not matmul_only_excl or n.op_type == "MatMul") and any(kw in n.name for kw in exclude_keywords))
        )
    ]
    kw = {"per_channel": True} if per_channel else {}
    quantize_dynamic(str(fp32_p), str(int8_p), op_types_to_quantize=["MatMul"], weight_type=QuantType.QUInt8, nodes_to_exclude=excl, **kw)
    dedup_canonicalize_onnx(int8_p)
    return excl
