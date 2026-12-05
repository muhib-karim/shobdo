"""Objective acoustic quality evaluator for Shobdo Voice (DTW MCD, MR-STFT, duration MAE, voiced F0 error)."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

from shobdo_voice.infer import load_model, speak
from shobdo_voice.losses import SpectralLoss
from shobdo_voice.model import Polish


@lru_cache(maxsize=8)
def _cepstra_basis(sr: int, n_fft: int, n_mels: int, n_cep: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    win, freqs = torch.hann_window(n_fft), torch.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_pts = np.linspace(2595.0 * np.log10(1.0 + 40.0 / 700.0), 2595.0 * np.log10(1.0 + (sr / 2) / 700.0), n_mels + 2)
    hz = torch.from_numpy((700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)).astype(np.float32))
    lo, mid, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    fb = torch.clamp(torch.minimum((freqs[None] - lo) / torch.clamp(mid - lo, min=1e-6), (hi - freqs[None]) / torch.clamp(hi - mid, min=1e-6)), min=0.0)
    dct = float(np.sqrt(2.0 / n_mels)) * torch.cos(np.pi / n_mels * (torch.arange(n_mels, dtype=torch.float32)[None] + 0.5) * torch.arange(1, n_cep + 1, dtype=torch.float32)[:, None])
    return win, fb, dct


def _log_mel_cepstra(wave: np.ndarray, sr: int = 24000, n_fft: int = 1024, hop: int = 256, n_mels: int = 80, n_cep: int = 24) -> np.ndarray:
    win, fb, dct = _cepstra_basis(sr, n_fft, n_mels, n_cep)
    spec = torch.stft(torch.from_numpy(wave.astype(np.float32)), n_fft, hop, window=win, center=True, return_complex=True).abs()
    return (dct @ torch.log(torch.clamp(fb @ spec, min=1e-5))).T.numpy()


def dtw_mcd_db(ref_cep: np.ndarray, hyp_cep: np.ndarray) -> float:
    """Standard DTW-aligned Mel-Cepstral Distortion in dB (K = 10*sqrt(2)/ln(10))."""
    n, m = len(ref_cep), len(hyp_cep)
    if not n or not m:
        return 0.0
    dist, band = np.linalg.norm(ref_cep[:, None, :] - hyp_cep[None, :, :], axis=-1), max(abs(n - m) + 25, int(0.30 * max(n, m)))
    dp, steps = np.full((n + 1, m + 1), 1e12, dtype=np.float64), np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        c_j = int(i * m / n)
        for j in range(max(1, c_j - band), min(m, c_j + band) + 1):
            c, a, b, d = dist[i - 1, j - 1], dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
            if a <= b and a <= d:
                dp[i, j], steps[i, j] = a + c, steps[i - 1, j - 1] + 1
            elif b <= d:
                dp[i, j], steps[i, j] = b + c, steps[i - 1, j] + 1
            else:
                dp[i, j], steps[i, j] = d + c, steps[i, j - 1] + 1
    return float((10.0 * np.sqrt(2.0) / np.log(10.0)) * (dp[n, m] / max(int(steps[n, m]), 1)))


def evaluate_acoustics(checkpoint: Path, test_manifest: Path, acoustic_root: Path, polish: bool = True,
                       mode: str = "phonological", limit: int = 80, device: str = "cuda") -> dict:
    by_sp: dict[str, list[dict]] = {}
    for l in test_manifest.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            by_sp.setdefault(r["speaker"], []).append(r)
    chosen = [r for sp in sorted(by_sp) for r in by_sp[sp][:max(1, limit // max(len(by_sp), 1))]]
    model, p_cfg, spec_loss = load_model(checkpoint, device=device), (Polish() if polish else None), SpectralLoss(24000).to(device)
    mcds, dur_errs, dur_ratios, stfts, mels, f0_errs, t0 = [], [], [], [], [], [], time.time()
    for r in chosen:
        sample = torch.load(acoustic_root / r["path"], map_location="cpu", weights_only=True)
        ref_w, ref_f0, ref_v = sample["wave"].numpy(), sample["prosody"][:, 0].numpy(), sample["prosody"][:, 1].numpy() > 0.5
        hyp_t, _, info = speak(model, r["text"], r["speaker"], polish=p_cfg, mode=mode)
        hyp_w = hyp_t.numpy()
        mcds.append(dtw_mcd_db(_log_mel_cepstra(ref_w), _log_mel_cepstra(hyp_w)))
        rl, hl = max(len(ref_w), 1), len(hyp_w)
        dur_ratios.append(hl / rl)
        dur_errs.append(abs(hl - rl) / rl)
        w_h_al = F.interpolate(torch.from_numpy(hyp_w).float()[None, None].to(device), size=len(ref_w), mode="linear", align_corners=False)[:, 0]
        with torch.no_grad():
            stft_v, mel_v = spec_loss(w_h_al, torch.from_numpy(ref_w).float()[None].to(device), torch.tensor([len(ref_w)], device=device))
        stfts.append(float(stft_v))
        mels.append(float(mel_v))
        pros = info["prosody"][0].cpu().numpy()
        if ref_v.sum() >= 5 and (hyp_v := pros[:, 1] > 0.0).sum() >= 5:
            f0_errs.append(abs(float(pros[hyp_v, 0].mean()) - float(ref_f0[ref_v].mean())) * (12.0 / np.log(2.0)))
    return {
        "n_sentences": len(chosen), "mcd_db": round(float(np.mean(mcds)), 3), "mr_stft_loss": round(float(np.mean(stfts)), 3),
        "mel_l1": round(float(np.mean(mels)), 3), "duration_ratio": round(float(np.mean(dur_ratios)), 3),
        "duration_mae_pct": round(100.0 * float(np.mean(dur_errs)), 2),
        "f0_mean_err_semitones": round(float(np.mean(f0_errs)), 3) if f0_errs else None, "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flg, kw in (("--checkpoint", {"type": Path, "required": True}), ("--test-manifest", {"type": Path, "required": True}),
                    ("--acoustic-root", {"type": Path, "required": True}), ("--plain", {"action": "store_true"}),
                    ("--mode", {"choices": ("phonological", "naive"), "default": "phonological"}),
                    ("--limit", {"type": int, "default": 80}), ("--device", {"default": "cuda"}), ("--output", {"type": Path, "required": True})):
        p.add_argument(flg, **kw)
    args = p.parse_args()
    res = evaluate_acoustics(args.checkpoint, args.test_manifest, args.acoustic_root, not args.plain, args.mode, args.limit, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
