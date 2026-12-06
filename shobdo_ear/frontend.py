"""16 kHz causal log-mel frontend + windowed-sinc FIR resampler + CTC decoder (1:1 JS mirror)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import math
import unicodedata

SR = 16000
WIN = 400
HOP = 160
N_FFT = 512
N_BINS = N_FFT // 2 + 1
N_MELS = 80
PREEMPH = 0.97
LOG_FLOOR = 1e-6


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@lru_cache(maxsize=4)
def build_hann_window(win_len: int = WIN) -> tuple[float, ...]:
    return tuple(0.5 - 0.5 * math.cos(2.0 * math.pi * i / win_len) for i in range(win_len))


@lru_cache(maxsize=4)
def build_htk_mel_bank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 0.0, fmax: float = 8000.0) -> tuple[tuple[tuple[int, float], ...], ...]:
    n_bins = n_fft // 2 + 1
    m_lo, m_hi = _hz_to_mel(fmin), _hz_to_mel(fmax)
    m_pts = [m_lo + (m_hi - m_lo) * i / (n_mels + 1) for i in range(n_mels + 2)]
    hz_pts = [_mel_to_hz(m) for m in m_pts]
    freqs = [sr * k / n_fft for k in range(n_bins)]
    bank = []
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        sparse = []
        for k, f in enumerate(freqs):
            if left < f < center:
                w = (f - left) / max(center - left, 1e-12)
            elif center <= f < right:
                w = (right - f) / max(right - center, 1e-12)
            else:
                w = 0.0
            if w > 0.0:
                sparse.append((k, w))
        bank.append(tuple(sparse))
    return tuple(bank)


def _radix2_power_spectrum(frame: list[float]) -> list[float]:
    n = N_FFT
    re = list(frame) + [0.0] * (n - len(frame))
    im = [0.0] * n
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
    length = 2
    while length <= n:
        half = length >> 1
        ang = -2.0 * math.pi / length
        wlen_r, wlen_i = math.cos(ang), math.sin(ang)
        for i in range(0, n, length):
            wr, wi = 1.0, 0.0
            for k in range(half):
                u_r, u_i = re[i + k], im[i + k]
                v_r = re[i + k + half] * wr - im[i + k + half] * wi
                v_i = re[i + k + half] * wi + im[i + k + half] * wr
                re[i + k], im[i + k] = u_r + v_r, u_i + v_i
                re[i + k + half], im[i + k + half] = u_r - v_r, u_i - v_i
                wr, wi = wr * wlen_r - wi * wlen_i, wr * wlen_i + wi * wlen_r
        length <<= 1
    return [re[k] * re[k] + im[k] * im[k] for k in range(N_BINS)]


def resample_fir(pcm: Sequence[float], src_sr: int, dst_sr: int = SR, half_taps: int = 8) -> list[float]:
    """Deterministic Hann-windowed sinc FIR resampler matching web/src/ear_frontend.js."""
    n_in = len(pcm)
    if src_sr == dst_sr or n_in == 0:
        return [float(x) for x in pcm]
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


def extract_log_mel(
    pcm: Sequence[float],
    *,
    prev_sample: float = 0.0,
    mean: Sequence[float] | None = None,
    inv_std: Sequence[float] | None = None,
) -> tuple[list[list[float]], float]:
    """Causal 16 kHz 80-bin log-mel extractor (win=400, hop=160, n_fft=512, preemph=0.97)."""
    n = len(pcm)
    if n == 0:
        return [], prev_sample
    pre = [0.0] * n
    prev = float(prev_sample)
    for i, s in enumerate(pcm):
        sf = float(s)
        pre[i] = sf - PREEMPH * prev
        prev = sf
    n_frames = max(0, (n - WIN) // HOP + 1)
    win = build_hann_window(WIN)
    bank = build_htk_mel_bank(SR, N_FFT, N_MELS)
    frames: list[list[float]] = []
    for f in range(n_frames):
        st = f * HOP
        win_frame = [pre[st + i] * win[i] for i in range(WIN)]
        pwr = _radix2_power_spectrum(win_frame)
        row = []
        for m, sparse in enumerate(bank):
            e = sum(pwr[k] * w for k, w in sparse)
            lv = math.log(max(e, LOG_FLOOR))
            if mean is not None and inv_std is not None:
                lv = (lv - float(mean[m])) * float(inv_std[m])
            row.append(lv)
        frames.append(row)
    return frames, prev


def ctc_greedy_decode(token_ids: Sequence[int], pieces: Sequence[str], blank_id: int = 0) -> str:
    """Collapse CTC repeats/blanks and normalize SentencePiece output to NFC composed Bangla."""
    out_ids: list[int] = []
    prev = blank_id
    for tid in token_ids:
        t = int(tid)
        if t != blank_id and t != prev and 0 <= t < len(pieces):
            out_ids.append(t)
        prev = t
    raw = "".join(pieces[i] for i in out_ids).replace("\u2581", " ").strip()
    norm = unicodedata.normalize("NFC", raw)
    if "\u09bc" in norm:
        norm = norm.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
    return " ".join(norm.split())
