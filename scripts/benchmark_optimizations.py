"""Micro-benchmark suite proving runtime speedups for `shobdo._core` fast paths."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _time_ms(fn, *, repeats: int = 5) -> float:
    fn()  # warmup
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times))


def _scalar_resample_fir(pcm: list[float], src_sr: int, dst_sr: int = 16000, half_taps: int = 8) -> list[float]:
    n_in = len(pcm)
    ratio = dst_sr / float(src_sr)
    cutoff = min(1.0, ratio) * 0.95
    n_out = max(1, int(math.floor(n_in * ratio)))
    out = [0.0] * n_out
    for o in range(n_out):
        pos = o / ratio
        c = int(math.floor(pos))
        acc = wsum = 0.0
        for tap in range(-half_taps + 1, half_taps + 1):
            idx = c + tap
            if 0 <= idx < n_in:
                d = pos - idx
                x = cutoff * d
                sinc = 1.0 if abs(x) < 1e-8 else math.sin(math.pi * x) / (math.pi * x)
                u = (d + half_taps) / (2.0 * half_taps)
                win = 0.5 - 0.5 * math.cos(2.0 * math.pi * u) if 0.0 <= u <= 1.0 else 0.0
                w = sinc * win * cutoff
                acc += float(pcm[idx]) * w
                wsum += w
        out[o] = acc / wsum if abs(wsum) > 1e-12 else 0.0
    return out


def _scalar_log_mel_80(pcm: list[float]) -> list[list[float]]:
    from shobdo_ear.frontend import HOP, LOG_FLOOR, N_MELS, PREEMPH, SR, WIN, N_FFT, _radix2_power_spectrum, build_hann_window, build_htk_mel_bank

    n = len(pcm)
    pre = [0.0] * n
    prev = 0.0
    for i, s in enumerate(pcm):
        pre[i] = s - PREEMPH * prev
        prev = s
    n_frames = max(0, (n - WIN) // HOP + 1)
    win = build_hann_window(WIN)
    bank = build_htk_mel_bank(SR, N_FFT, N_MELS)
    frames = []
    for f in range(n_frames):
        st = f * HOP
        pwr = _radix2_power_spectrum([pre[st + i] * win[i] for i in range(WIN)])
        frames.append([math.log(max(sum(pwr[k] * w for k, w in sparse), LOG_FLOOR)) for sparse in bank])
    return frames


def main() -> int:
    import numpy as np
    from shobdo._core import (
        cosine_topk_fast,
        fast_log_mel_80,
        fast_resample_fir,
        hamming_topk_fast,
        pack_binary_matrix,
        write_strict_json,
    )
    from shobdo_embed.model import cosine_similarity, hamming_similarity, pack_binary_embedding, truncate_and_normalize

    rng = random.Random(42)

    # 1. FIR Resampler (2s @ 44.1 kHz -> 16 kHz)
    pcm_44k = [math.sin(2.0 * math.pi * 220.0 * i / 44100.0) * 0.5 for i in range(44100 * 2)]
    pcm_44k_np = np.asarray(pcm_44k, dtype=np.float64)
    t_res_py = _time_ms(lambda: _scalar_resample_fir(pcm_44k, 44100, 16000), repeats=3)
    t_res_fast = _time_ms(lambda: fast_resample_fir(pcm_44k_np, 44100, 16000, return_numpy=True), repeats=15)
    res_py = _scalar_resample_fir(pcm_44k[:4410], 44100, 16000)
    res_fast = fast_resample_fir(pcm_44k[:4410], 44100, 16000)
    res_diff = max(abs(a - b) for a, b in zip(res_py, res_fast))

    # 2. 16 kHz 80-bin Log-Mel (2s @ 16 kHz)
    pcm_16k = [math.sin(2.0 * math.pi * 300.0 * i / 16000.0) + 0.05 * rng.uniform(-1, 1) for i in range(16000 * 2)]
    pcm_16k_np = np.asarray(pcm_16k, dtype=np.float64)
    t_mel_py = _time_ms(lambda: _scalar_log_mel_80(pcm_16k), repeats=3)
    t_mel_fast = _time_ms(lambda: fast_log_mel_80(pcm_16k_np), repeats=20)
    mel_py = _scalar_log_mel_80(pcm_16k[:8000])
    mel_fast_mat, _ = fast_log_mel_80(pcm_16k[:8000])
    mel_diff = float(np.max(np.abs(np.asarray(mel_py) - mel_fast_mat)))

    # 3. 1-bit Binary Hamming Search (N=10,000 x 384d)
    np_rng = np.random.default_rng(7)
    n_docs, dim = 10000, 384
    vecs = np_rng.standard_normal((n_docs, dim), dtype=np.float32)
    q_vec = np_rng.standard_normal((dim,), dtype=np.float32)
    q_bits = pack_binary_embedding(q_vec, dim=dim)
    rows_bytes = [pack_binary_embedding(row, dim=dim) for row in vecs[:500]]
    rows_all = (rows_bytes * 20)[:n_docs]
    t_ham_py = _time_ms(lambda: [hamming_similarity(q_bits, rb, n_bits=dim) for rb in rows_all], repeats=3)
    bin_mat = np.ascontiguousarray(pack_binary_matrix(vecs, dim=dim))
    t_ham_fast = _time_ms(lambda: hamming_topk_fast(q_bits, bin_mat, n_bits=dim, top_k=10), repeats=30)

    # 4. Dense MRL Cosine Search (N=10,000 x 384d)
    vecs_norm = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    vecs_py = vecs_norm[:500].tolist() * 20
    q_py = truncate_and_normalize(q_vec.tolist(), dim)
    t_cos_py = _time_ms(lambda: [cosine_similarity(q_py, row) for row in vecs_py], repeats=3)
    t_cos_fast = _time_ms(lambda: cosine_topk_fast(q_py, vecs_norm, dim=dim, top_k=10, already_normalized=True), repeats=15)

    report: dict[str, Any] = {
        "schema_version": 1,
        "benchmarks": {
            "resample_fir_2s_44k_to_16k": {
                "scalar_ms": round(t_res_py, 3),
                "vectorized_ms": round(t_res_fast, 3),
                "speedup_x": round(t_res_py / max(t_res_fast, 1e-4), 1),
                "max_abs_diff": float(f"{res_diff:.3e}"),
            },
            "log_mel_80_2s_16k": {
                "scalar_ms": round(t_mel_py, 3),
                "vectorized_ms": round(t_mel_fast, 3),
                "speedup_x": round(t_mel_py / max(t_mel_fast, 1e-4), 1),
                "max_abs_diff": float(f"{mel_diff:.3e}"),
            },
            "hamming_binary_search_10k_384d": {
                "scalar_ms": round(t_ham_py, 3),
                "vectorized_ms": round(t_ham_fast, 3),
                "speedup_x": round(t_ham_py / max(t_ham_fast, 1e-4), 1),
            },
            "dense_cosine_search_10k_384d": {
                "scalar_ms": round(t_cos_py, 3),
                "vectorized_ms": round(t_cos_fast, 3),
                "speedup_x": round(t_cos_py / max(t_cos_fast, 1e-4), 1),
            },
        },
    }
    speedups = [v["speedup_x"] for v in report["benchmarks"].values()]
    report["max_speedup_x"] = max(speedups)
    report["min_speedup_x"] = min(speedups)
    report["geomean_speedup_x"] = round(math.exp(sum(math.log(s) for s in speedups) / len(speedups)), 1)

    out_path = REPO_ROOT / "results" / "telemetry" / "optimization_bench_v2.json"
    write_strict_json(out_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
