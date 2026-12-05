"""Objective acoustic quality evaluator for Shobdo Voice:
Computes DTW-aligned Mel-Cepstral Distortion (MCD, dB), Multi-Resolution STFT distance,
duration length MAE/ratio, and voiced F0 distribution error against held-out studio recordings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from shobdo_voice.infer import load_model, speak
from shobdo_voice.losses import SpectralLoss
from shobdo_voice.model import Polish


def _log_mel_cepstra(wave: np.ndarray, sr: int = 24000, n_fft: int = 1024, hop: int = 256, n_mels: int = 80, n_cep: int = 24) -> np.ndarray:
    """Compute DCT-II cepstra [T, n_cep] (excluding c0) from 80-band log-mel spectrogram."""
    t = torch.from_numpy(wave.astype(np.float32))
    win = torch.hann_window(n_fft)
    spec = torch.stft(t, n_fft, hop, window=win, center=True, return_complex=True).abs()  # [F, T]
    # Simple triangular mel filterbank in pure PyTorch (zero librosa dependency)
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_min = 2595.0 * np.log10(1.0 + 40.0 / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + (sr / 2) / 700.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    fb = torch.zeros(n_mels, len(freqs))
    for m in range(n_mels):
        lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        left = (freqs - lo) / max(mid - lo, 1e-6)
        right = (hi - freqs) / max(hi - mid, 1e-6)
        fb[m] = torch.clamp(torch.minimum(left, right), min=0.0)
    mel = torch.log(torch.clamp(fb @ spec, min=1e-5))  # [M, T]
    # Orthonormal DCT-II on mel axis -> [T, n_cep]
    k = torch.arange(1, n_cep + 1, dtype=torch.float32)[:, None]
    n = torch.arange(n_mels, dtype=torch.float32)[None, :]
    dct = np.sqrt(2.0 / n_mels) * torch.cos(np.pi / n_mels * (n + 0.5) * k)  # [n_cep, M]
    cep = (dct @ mel).T.numpy()
    return cep


def dtw_mcd_db(ref_cep: np.ndarray, hyp_cep: np.ndarray) -> float:
    """Standard DTW-aligned Mel-Cepstral Distortion in dB (K = 10*sqrt(2)/ln(10))."""
    n, m = len(ref_cep), len(hyp_cep)
    if n == 0 or m == 0:
        return 0.0
    # Vectorized pairwise Euclidean distance [n, m]
    diff = ref_cep[:, None, :] - hyp_cep[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    # Sakoe-Chiba band DTW for speed
    band = max(abs(n - m) + 25, int(0.30 * max(n, m)))
    inf = 1e12
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    steps = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, int(i * m / n) - band)
        j_hi = min(m, int(i * m / n) + band)
        for j in range(j_lo, j_hi + 1):
            c = dist[i - 1, j - 1]
            a, b, d = dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
            if a <= b and a <= d:
                dp[i, j] = a + c
                steps[i, j] = steps[i - 1, j - 1] + 1
            elif b <= d:
                dp[i, j] = b + c
                steps[i, j] = steps[i - 1, j] + 1
            else:
                dp[i, j] = d + c
                steps[i, j] = steps[i, j - 1] + 1
    mean_d = dp[n, m] / max(int(steps[n, m]), 1)
    return float((10.0 * np.sqrt(2.0) / np.log(10.0)) * mean_d)


def evaluate_acoustics(
    checkpoint: Path,
    test_manifest: Path,
    acoustic_root: Path,
    polish: bool = True,
    mode: str = "phonological",
    limit: int = 80,
    device: str = "cuda",
) -> dict:
    rows = [json.loads(l) for l in test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_sp: dict[str, list[dict]] = {}
    for r in rows:
        by_sp.setdefault(r["speaker"], []).append(r)
    per_sp = max(1, limit // max(len(by_sp), 1))
    chosen = [r for sp in sorted(by_sp) for r in by_sp[sp][:per_sp]]

    model = load_model(checkpoint, device=device)
    p_cfg = Polish() if polish else None
    spec_loss = SpectralLoss(24000).to(device)

    mcds, dur_errs, dur_ratios, stfts, mels, f0_mean_errs = [], [], [], [], [], []
    t0 = time.time()
    for r in chosen:
        sample = torch.load(acoustic_root / r["path"], map_location="cpu", weights_only=True)
        ref_w = sample["wave"].numpy()
        ref_f0 = sample["prosody"][:, 0].numpy()
        ref_v = sample["prosody"][:, 1].numpy() > 0.5
        hyp_t, _, info = speak(model, r["text"], r["speaker"], polish=p_cfg, mode=mode)
        hyp_w = hyp_t.numpy()

        # 1. DTW-aligned MCD (dB)
        ref_cep = _log_mel_cepstra(ref_w)
        hyp_cep = _log_mel_cepstra(hyp_w)
        mcds.append(dtw_mcd_db(ref_cep, hyp_cep))

        # 2. Duration length ratio & relative MAE
        rl, hl = max(len(ref_w), 1), len(hyp_w)
        dur_ratios.append(hl / rl)
        dur_errs.append(abs(hl - rl) / rl)

        # 3. Aligned-length MR-STFT + Mel L1 (linear-resampled to ref length for comparable spectral shape)
        w_h = torch.from_numpy(hyp_w).float()[None, None].to(device)
        w_h_al = F.interpolate(w_h, size=len(ref_w), mode="linear", align_corners=False)[:, 0]
        w_r = torch.from_numpy(ref_w).float()[None].to(device)
        with torch.no_grad():
            stft_v, mel_v = spec_loss(w_h_al, w_r, torch.tensor([len(ref_w)], device=device))
        stfts.append(float(stft_v))
        mels.append(float(mel_v))

        # 4. Utterance mean voiced log-F0 error (in semitones)
        pros = info["prosody"][0].cpu().numpy()
        hyp_v = pros[:, 1] > 0.0
        if ref_v.sum() >= 5 and hyp_v.sum() >= 5:
            err_st = abs(float(pros[hyp_v, 0].mean()) - float(ref_f0[ref_v].mean())) * (12.0 / np.log(2.0))
            f0_mean_errs.append(err_st)

    return {
        "n_sentences": len(chosen),
        "mcd_db": round(float(np.mean(mcds)), 3),
        "mr_stft_loss": round(float(np.mean(stfts)), 3),
        "mel_l1": round(float(np.mean(mels)), 3),
        "duration_ratio": round(float(np.mean(dur_ratios)), 3),
        "duration_mae_pct": round(100.0 * float(np.mean(dur_errs)), 2),
        "f0_mean_err_semitones": round(float(np.mean(f0_mean_errs)), 3) if f0_mean_errs else None,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--acoustic-root", type=Path, required=True)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--mode", choices=("phonological", "naive"), default="phonological")
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    res = evaluate_acoustics(args.checkpoint, args.test_manifest, args.acoustic_root, not args.plain, args.mode, args.limit, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
