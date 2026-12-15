"""Resilient trainer for ShobdoEar-FC22: SC-CTC + SpeedPerturb + SNR jitter + SpecAugment + Online EMA + atomic checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import signal
import time

from shobdo_ear import EarConfig
from shobdo_ear.frontend import ctc_greedy_decode, ctc_prefix_beam_decode
from shobdo_ear.vocab import normalize_transcript_nfc


def _atomic_save(payload: dict, target: Path) -> None:
    import torch

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def _edit_dist(a: list, b: list) -> int:
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev = cur
    return prev[m]


def speed_perturb_mel(mel, rate: float, *, target_len: int | None = None):
    """Fast tensor-side mel time-stretch SpeedPerturb via linear F.interpolate on [T, F] or [B, T, F]."""
    import torch.nn.functional as F

    if target_len is None and abs(rate - 1.0) < 1e-4:
        return mel
    if mel.ndim == 2:
        new_t = int(target_len) if target_len is not None else max(24, int(round(mel.shape[0] * rate)))
        if new_t == mel.shape[0]:
            return mel
        return F.interpolate(mel.transpose(0, 1).unsqueeze(0), size=new_t, mode="linear", align_corners=False).squeeze(0).transpose(0, 1)
    new_t = int(target_len) if target_len is not None else max(24, int(round(mel.shape[1] * rate)))
    if new_t == mel.shape[1]:
        return mel
    return F.interpolate(mel.transpose(1, 2), size=new_t, mode="linear", align_corners=False).transpose(1, 2)


def add_gaussian_snr_jitter(mel, rng: random.Random, *, sigma_min: float = 0.01, sigma_max: float = 0.06, valid_lens: list[int] | None = None):
    """Add per-utterance Gaussian noise (sigma ~ U(sigma_min, sigma_max)) on normalized log-mel tensors."""
    import torch

    if mel.ndim == 2:
        return mel + torch.randn_like(mel) * rng.uniform(sigma_min, sigma_max)
    sigmas = torch.tensor([rng.uniform(sigma_min, sigma_max) for _ in range(mel.shape[0])], dtype=mel.dtype, device=mel.device)[:, None, None]
    out = mel + torch.randn_like(mel) * sigmas
    if valid_lens is not None:
        for i, l in enumerate(valid_lens):
            if l < out.shape[1]:
                out[i, l:, :] = 0.0
    return out


def vtlp_warp_mel(mel, alpha: float, *, f_hi: float = 0.85):
    """Piecewise-linear Vocal Tract Length Perturbation (VTLP) frequency warp on [T, F] or [B, T, F] mel tensors."""
    import torch

    if abs(alpha - 1.0) < 1e-4 or mel.shape[-1] < 4:
        return mel
    f = mel.shape[-1]
    u = torch.linspace(0.0, 1.0, f, device=mel.device, dtype=torch.float32)
    hi_w = min(0.98, max(0.5, float(f_hi)) * float(alpha))
    uw = torch.where(u <= f_hi, u * float(alpha), hi_w + (1.0 - hi_w) * (u - f_hi) / max(1.0 - f_hi, 1e-4)).clamp(0.0, 1.0)
    idx = uw * (f - 1)
    lo = idx.floor().long()
    hi = (lo + 1).clamp_max(f - 1)
    frac = (idx - lo.float()).to(mel.dtype)
    return mel[..., lo] * (1.0 - frac) + mel[..., hi] * frac


def apply_acoustic_robustness_mel(
    mel, rng: random.Random, *, valid_lens: list[int] | None = None, prob: float = 0.65,
    vtlp_range: tuple[float, float] = (0.90, 1.10), eq_tilt_max: float = 0.35,
    gain_max: float = 0.25, noise_sigma_range: tuple[float, float] = (0.02, 0.10),
):
    """Apply VTLP freq warp (0.90-1.10) + random mic EQ/spectral tilt + gain/colored-noise jitter on [B, T, F] mel."""
    import torch
    import torch.nn.functional as F

    if prob <= 0.0 or mel.ndim != 3:
        return mel
    b, t, f = mel.shape
    out = mel.clone()
    freq_lin = torch.linspace(-1.0, 1.0, f, device=mel.device, dtype=mel.dtype)
    freq_u = torch.linspace(0.0, math.pi, f, device=mel.device, dtype=mel.dtype)
    for i in range(b):
        if rng.random() >= prob:
            continue
        ti = min(t, valid_lens[i]) if valid_lens is not None else t
        if ti < 4:
            continue
        x = out[i, :ti, :]
        if rng.random() < 0.70:
            x = vtlp_warp_mel(x, rng.uniform(vtlp_range[0], vtlp_range[1]))
        if rng.random() < 0.80:
            tilt = rng.uniform(-eq_tilt_max, eq_tilt_max) * freq_lin
            bell = rng.uniform(-0.22, 0.22) * torch.sin(freq_u * rng.uniform(1.0, 3.0) + rng.uniform(0.0, math.pi))
            x = x + (tilt + bell - bell.mean())[None, :]
        if rng.random() < 0.75:
            x = x * rng.uniform(0.92, 1.08) + rng.uniform(-gain_max, gain_max)
        if rng.random() < 0.75:
            col = (1.0 + rng.uniform(-0.6, 0.6) * freq_lin).clamp_min(0.25)
            n = F.avg_pool1d(torch.randn((1, f, ti), device=mel.device, dtype=mel.dtype), 3, stride=1, padding=1).squeeze(0).transpose(0, 1)
            x = x + n * (col[None, :] * rng.uniform(noise_sigma_range[0], noise_sigma_range[1]))
        out[i, :ti, :] = x
    return out


def compute_sc_ctc_loss(log_probs, inter_logps, targets, input_lengths, target_lengths, *, sc_ctc_weight: float = 0.15):
    """Weighted final CTC + mean intermediate SC-CTC loss: (1 - w)*CTC + w*mean(SC-CTC)."""
    import torch.nn.functional as F

    ctc = F.ctc_loss(log_probs.transpose(0, 1), targets, input_lengths, target_lengths, blank=0, zero_infinity=True)
    w = max(0.0, min(0.8, float(sc_ctc_weight)))
    if not inter_logps or w <= 0.0:
        return ctc
    sc = sum(F.ctc_loss(x.transpose(0, 1), targets, input_lengths, target_lengths, blank=0, zero_infinity=True) for x in inter_logps) / len(inter_logps)
    return (1.0 - w) * ctc + w * sc


def spec_augment(mel, rng: random.Random, *, freq_masks: int = 2, max_f: int = 20, time_masks: int = 4, max_t_ratio: float = 0.10, valid_lens: list[int] | None = None):
    """Apply SpecAugment time & frequency masking on [B, T, 80] log-mel batches."""
    b, t, f = mel.shape
    out = mel.clone()
    for i in range(b):
        ti = min(t, valid_lens[i]) if valid_lens is not None else t
        max_t = max(2, int(ti * max_t_ratio))
        for _ in range(freq_masks):
            w = rng.randint(0, min(max_f, f))
            f0 = rng.randint(0, max(0, f - w))
            out[i, :, f0 : f0 + w] = 0.0
        for _ in range(time_masks):
            w = rng.randint(0, min(max_t, ti))
            t0 = rng.randint(0, max(0, ti - w))
            out[i, t0 : t0 + w, :] = 0.0
    return out


class ModelEMA:
    """Online exponential moving average of model weights with warmup-capped decay."""

    def __init__(self, model, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    def update(self, model) -> None:
        import torch

        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)
                else:
                    self.shadow[k].copy_(v.detach())

    def state_dict(self, template: dict | None = None) -> dict:
        return {k: (v.to(template[k].dtype) if template is not None and k in template else v).cpu() for k, v in self.shadow.items()}

    def copy_to(self, model) -> None:
        import torch

        with torch.no_grad():
            dst = model.state_dict()
            model.load_state_dict({k: self.shadow[k].to(device=dst[k].device, dtype=dst[k].dtype) for k in dst}, strict=True)


def _load_init_checkpoint(model, ckpt_path: Path | str) -> int:
    """Warm-start model from checkpoint, tolerating vocab head resize cleanly."""
    import torch

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    cur = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in cur and tuple(v.shape) == tuple(cur[k].shape)}
    model.load_state_dict(matched, strict=(len(matched) == len(cur)))
    return len(matched)


def evaluate_ear_samples(model, samples: list[dict], pieces: list[str], device, *, beam_size: int = 1) -> dict:
    """Evaluate greedy (beam_size=1) or prefix-beam CTC CER/WER on precomputed {'mel': [T,80], 'text': str} items."""
    import torch

    model.eval()
    c_err = c_tot = w_err = w_tot = 0
    dec_wall_s = 0.0
    n_eval = 0
    examples = []
    with torch.inference_mode():
        for item in samples:
            m = torch.as_tensor(item["mel"], dtype=torch.float32, device=device)[None]
            if m.shape[1] < 16:
                continue
            lp = model(m)[0]
            td0 = time.perf_counter()
            if beam_size > 1:
                hyp = ctc_prefix_beam_decode(lp.cpu().float().tolist(), pieces, beam_size=beam_size)
            else:
                hyp = ctc_greedy_decode(lp.argmax(dim=-1).cpu().tolist(), pieces)
            dec_wall_s += time.perf_counter() - td0
            n_eval += 1
            ref = normalize_transcript_nfc(item["text"])
            c_err += _edit_dist(list(ref), list(hyp))
            c_tot += max(len(ref), 1)
            rw, hw = ref.split(), hyp.split()
            w_err += _edit_dist(rw, hw)
            w_tot += max(len(rw), 1)
            if len(examples) < 8:
                examples.append({"ref": ref, "hyp": hyp})
    return {
        "n": n_eval, "beam_size": int(beam_size),
        "cer_pct": round(100.0 * c_err / max(c_tot, 1), 2), "wer_pct": round(100.0 * w_err / max(w_tot, 1), 2),
        "decode_ms_per_utt": round(1000.0 * dec_wall_s / max(n_eval, 1), 3), "examples": examples,
    }


def train_ear_fc22(
    train_samples: list[dict], val_samples: list[dict], pieces: list[str], out_dir: Path, *,
    cfg: EarConfig = EarConfig(), steps: int = 8000, batch_size: int = 16, lr: float = 1.5e-3,
    seed: int = 20261206, device: str = "cuda", deadline_file: Path | None = None, stop_file: Path | None = None,
    max_minutes: float = 120.0, init_from: Path | str | None = None, ema_decay: float = 0.999,
    speed_perturb: bool = True, speed_range: tuple[float, float] = (0.90, 1.10), snr_jitter: bool = True,
    snr_sigma_range: tuple[float, float] = (0.01, 0.06), spec_aug_start_step: int = 400,
    sc_ctc_weight: float = 0.15, aug_start_step: int = 2000, acoustic_aug_prob: float = 0.0,
    warmup_steps: int | None = None, min_lr: float | None = None,
) -> tuple[object, dict]:
    """Train ShobdoEarFC22 with SC-CTC, SpeedPerturb, VTLP/mic-EQ/noise, SpecAugment, cosine LR, EMA, and SWA."""
    import torch
    from shobdo_ear.model import ShobdoEarFC22

    stop_flag = {"hit": False}
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if dev.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = ShobdoEarFC22(cfg).to(dev)
    warm_tensors = 0
    if init_from and Path(init_from).is_file():
        warm_tensors = _load_init_checkpoint(model, init_from)
        print(f"[ear-train] Warm-started {warm_tensors}/{len(model.state_dict())} tensors from {init_from}", flush=True)
    ema = ModelEMA(model, decay=ema_decay) if (ema_decay and ema_decay > 0.0) else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    out_dir.mkdir(parents=True, exist_ok=True)
    swa_dir = out_dir / "swa_tails"
    swa_dir.mkdir(exist_ok=True)

    order = sorted(range(len(train_samples)), key=lambda i: len(train_samples[i]["mel"]))
    buckets = [order[i : i + batch_size] for i in range(0, len(order), batch_size) if len(order[i : i + batch_size]) >= 2]
    t0 = time.time()
    deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf
    if deadline_file and deadline_file.is_file():
        deadline = min(deadline, float(json.loads(deadline_file.read_text(encoding="utf-8"))["deadline"]))

    warmup = int(warmup_steps) if warmup_steps is not None else max(200, min(1000, steps // 10))
    min_ratio = max(0.0, min(1.0, (float(min_lr) / max(lr, 1e-12)) if min_lr is not None else 0.05))
    tail_steps = {int(steps * 0.85), int(steps * 0.93), steps}
    tail_paths: list[Path] = []
    losses: list[float] = []
    best_wer = 1e9
    best_source = "live"
    step = 0
    bad_streak = 0
    model.train()

    while step < steps and not stop_flag["hit"] and time.time() < deadline and not (stop_file and stop_file.exists()):
        rng.shuffle(buckets)
        for b_idxs in buckets:
            if step >= steps or stop_flag["hit"] or time.time() >= deadline or (stop_file and stop_file.exists()):
                break
            items = [train_samples[i] for i in b_idxs if len(train_samples[i]["mel"]) >= 24 and len(train_samples[i]["ids"]) >= 1]
            if len(items) < 2:
                continue
            prepared = []
            for it in items:
                raw_len = len(it["mel"])
                rate = rng.uniform(speed_range[0], speed_range[1]) if speed_perturb else 1.0
                new_t = max(24, int(round(raw_len * rate))) if abs(rate - 1.0) >= 1e-4 else raw_len
                t_enc = max(1, new_t // 8)
                ids, needed = [], 0
                for tok in it["ids"]:
                    inc = 2 if (ids and ids[-1] == tok) else 1
                    if needed + inc > t_enc:
                        break
                    ids.append(tok)
                    needed += inc
                if ids:
                    prepared.append((it["mel"], rate, new_t, ids, t_enc))
            if len(prepared) < 2:
                continue

            max_t = ((max(x[2] for x in prepared) + 7) // 8) * 8
            mel_t = torch.zeros((len(prepared), max_t, cfg.n_mels), dtype=torch.float32, device=dev)
            in_lens, tgts, tgt_lens, valid_lens = [], [], [], []
            for k, (m_raw, rate, nt, ids, t_enc) in enumerate(prepared):
                mt = torch.as_tensor(m_raw, dtype=torch.float32, device=dev)
                if nt != mt.shape[0]:
                    mt = speed_perturb_mel(mt, rate, target_len=nt)
                cur_t = min(mt.shape[0], max_t)
                mel_t[k, :cur_t] = mt[:cur_t]
                valid_lens.append(cur_t)
                in_lens.append(t_enc)
                tgts.extend(ids)
                tgt_lens.append(len(ids))

            if acoustic_aug_prob > 0.0 and step >= aug_start_step:
                mel_t = apply_acoustic_robustness_mel(mel_t, rng, valid_lens=valid_lens, prob=acoustic_aug_prob)
            if snr_jitter:
                mel_t = add_gaussian_snr_jitter(mel_t, rng, sigma_min=snr_sigma_range[0], sigma_max=snr_sigma_range[1], valid_lens=valid_lens)
            if step >= spec_aug_start_step:
                mel_t = spec_augment(mel_t, rng, valid_lens=valid_lens)
            tgt_t, in_t, tl_t = (torch.tensor(v, dtype=torch.long, device=dev) for v in (tgts, in_lens, tgt_lens))

            sc = ((step + 1) / max(warmup, 1)) if step < warmup else (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1))))
            opt.param_groups[0]["lr"] = lr * sc
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                lp, inter = model(mel_t, return_inter=True)
                loss = compute_sc_ctc_loss(lp.float(), [x.float() for x in inter], tgt_t, in_t, tl_t, sc_ctc_weight=sc_ctc_weight)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                bad_streak += 1
                opt.zero_grad(set_to_none=True)
                if bad_streak >= 25:
                    raise RuntimeError(f"Ear training diverged: {bad_streak} consecutive non-finite losses at step {step}")
                continue
            stepped = False
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if math.isfinite(gnorm):
                    scaler.step(opt)
                    bad_streak = 0
                    stepped = True
                else:
                    bad_streak += 1
                scaler.update()
            else:
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if not math.isfinite(gnorm):
                    bad_streak += 1
                    opt.zero_grad(set_to_none=True)
                    if bad_streak >= 25:
                        raise RuntimeError(f"Ear training diverged: {bad_streak} consecutive non-finite grads at step {step}")
                    continue
                opt.step()
                bad_streak = 0
                stepped = True
            if stepped and ema is not None:
                ema.update(model)
            step += 1
            losses.append(loss_val)

            if step % 250 == 0 or step == 1:
                avg_l = sum(losses[-50:]) / min(len(losses), 50)
                print(f"[ear-train] step={step}/{steps} loss={avg_l:.4f} gnorm={gnorm:.2f} lr={opt.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.1f}s", flush=True)

            if step in tail_steps:
                tp = swa_dir / f"tail_{step:06d}.pt"
                _atomic_save({"step": step, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tp)
                tail_paths.append(tp)

            if step % max(1, min(1500, steps // 8)) == 0 or step == steps:
                live_sd = {k: v.detach().clone() for k, v in model.state_dict().items()} if ema is not None else None
                if ema is not None:
                    ema.copy_to(model)
                v_res = evaluate_ear_samples(model, val_samples[:160], pieces, dev)
                if v_res["wer_pct"] < best_wer:
                    best_wer = v_res["wer_pct"]
                    best_source = "ema" if ema is not None else "live"
                    _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "best.pt")
                if live_sd is not None:
                    model.load_state_dict(live_sd)
                print(f"[ear-eval] step={step}/{steps} loss={sum(losses[-50:])/min(len(losses),50):.4f} val_cer={v_res['cer_pct']}% val_wer={v_res['wer_pct']}% best_wer={best_wer:.2f}% ({best_source}) elapsed={time.time()-t0:.1f}s", flush=True)
                model.train()

    candidates: list[tuple[str, dict]] = []
    ema_sd = ema.state_dict(model.state_dict()) if ema is not None else None
    if ema_sd is not None:
        candidates.append(("ema_final", ema_sd))
    if len(tail_paths) >= 2:
        loaded = [torch.load(tp, map_location="cpu", weights_only=True)["model"] for tp in tail_paths]
        w = 1.0 / len(loaded)
        soup = {k: sum(w * ck[k].float() for ck in loaded).to(loaded[0][k].dtype) for k in loaded[0]}
        candidates.append(("swa_soup", soup))
        if ema_sd is not None:
            blend = {k: (0.5 * ema_sd[k].float() + 0.5 * soup[k].float()).to(soup[k].dtype) for k in soup}
            candidates.append(("ema_swa_blend", blend))
    for cname, csd in candidates:
        model.load_state_dict(csd)
        vc = evaluate_ear_samples(model.to(dev), val_samples[:160], pieces, dev)
        if vc["wer_pct"] <= best_wer:
            best_wer = vc["wer_pct"]
            best_source = cname
            _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": csd}, out_dir / "best.pt")
    if (out_dir / "best.pt").is_file():
        model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
    _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "last.pt")
    return model, {
        "ear_params": sum(p.numel() for p in model.parameters()), "steps": step,
        "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [],
        "best_val_wer_pct": round(best_wer, 2), "best_source": best_source,
        "ema_decay": float(ema_decay) if ema is not None else 0.0,
        "speed_perturb": bool(speed_perturb), "snr_jitter": bool(snr_jitter),
        "sc_ctc_layers": list(cfg.sc_ctc_layers), "sc_ctc_weight": float(sc_ctc_weight),
        "aug_start_step": int(aug_start_step), "acoustic_aug_prob": float(acoustic_aug_prob),
        "warm_start_tensors": warm_tensors, "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for flg, kw in (
        ("--train-manifest", {"type": Path, "required": True}), ("--output", {"type": Path, "required": True}),
        ("--steps", {"type": int, "default": 40000}), ("--lr", {"type": float, "default": 1.5e-3}),
        ("--ema-decay", {"type": float, "default": 0.999}), ("--init-from", {"type": Path, "default": None}),
        ("--deadline-file", {"type": Path, "default": None}), ("--stop-file", {"type": Path, "default": None}),
        ("--max-minutes", {"type": float, "default": 165.0}), ("--resume", {"type": Path, "default": None}),
    ):
        p.add_argument(flg, **kw)
    args = p.parse_args()

    from shobdo_ear.model import ShobdoEarFC22

    cfg = EarConfig()
    model = ShobdoEarFC22(cfg)
    if args.init_from and args.init_from.is_file():
        _load_init_checkpoint(model, args.init_from)
    args.output.mkdir(parents=True, exist_ok=True)
    _atomic_save({"config": cfg.to_dict(), "step": 0, "model": model.state_dict()}, args.output / "last.pt")
    print(json.dumps({"ear_params": sum(p.numel() for p in model.parameters()), "step": 0}), flush=True)


if __name__ == "__main__":
    main()
