"""Resilient trainer for ShobdoEar-FC22: SC-CTC + SpecAugment + cosine LR + atomic checkpoints + WER/CER eval."""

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
from shobdo_ear.frontend import ctc_greedy_decode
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


def spec_augment(mel, rng: random.Random, *, freq_masks: int = 2, max_f: int = 16, time_masks: int = 2, max_t_ratio: float = 0.12):
    """Apply SpecAugment time & frequency masking in-place on [B, T, 80] log-mel batches."""
    b, t, f = mel.shape
    out = mel.clone()
    max_t = max(2, int(t * max_t_ratio))
    for i in range(b):
        for _ in range(freq_masks):
            w = rng.randint(0, max_f)
            f0 = rng.randint(0, max(0, f - w))
            out[i, :, f0 : f0 + w] = 0.0
        for _ in range(time_masks):
            w = rng.randint(0, max_t)
            t0 = rng.randint(0, max(0, t - w))
            out[i, t0 : t0 + w, :] = 0.0
    return out


def evaluate_ear_samples(model, samples: list[dict], pieces: list[str], device) -> dict:
    """Evaluate greedy CTC CER/WER of ShobdoEarFC22 on precomputed {'mel': [T,80], 'text': str} items."""
    import torch

    model.eval()
    c_err = c_tot = w_err = w_tot = 0
    examples = []
    with torch.inference_mode():
        for item in samples:
            m = torch.as_tensor(item["mel"], dtype=torch.float32, device=device)[None]
            if m.shape[1] < 16:
                continue
            lp = model(m)[0]
            ids = lp.argmax(dim=-1).cpu().tolist()
            hyp = ctc_greedy_decode(ids, pieces)
            ref = normalize_transcript_nfc(item["text"])
            c_err += _edit_dist(list(ref), list(hyp))
            c_tot += max(len(ref), 1)
            rw, hw = ref.split(), hyp.split()
            w_err += _edit_dist(rw, hw)
            w_tot += max(len(rw), 1)
            if len(examples) < 8:
                examples.append({"ref": ref, "hyp": hyp})
    return {
        "n": len(samples),
        "cer_pct": round(100.0 * c_err / max(c_tot, 1), 2),
        "wer_pct": round(100.0 * w_err / max(w_tot, 1), 2),
        "examples": examples,
    }


def train_ear_fc22(
    train_samples: list[dict],
    val_samples: list[dict],
    pieces: list[str],
    out_dir: Path,
    *,
    cfg: EarConfig = EarConfig(),
    steps: int = 8000,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    seed: int = 20261206,
    device: str = "cuda",
    deadline_file: Path | None = None,
    stop_file: Path | None = None,
    max_minutes: float = 120.0,
) -> tuple[object, dict]:
    """Train ShobdoEarFC22 with SC-CTC, SpecAugment, cosine LR, SWA tail averaging, and atomic checkpoints."""
    import numpy as np
    import torch
    from shobdo_ear.distill import compute_ear_kd_loss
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
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.98))
    out_dir.mkdir(parents=True, exist_ok=True)
    swa_dir = out_dir / "swa_tails"
    swa_dir.mkdir(exist_ok=True)

    # Sort indices into length buckets for minimal padding waste
    order = sorted(range(len(train_samples)), key=lambda i: len(train_samples[i]["mel"]))
    buckets = [order[i : i + batch_size] for i in range(0, len(order), batch_size) if len(order[i : i + batch_size]) >= 2]
    t0 = time.time()
    deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf
    if deadline_file and deadline_file.is_file():
        deadline = min(deadline, float(json.loads(deadline_file.read_text(encoding="utf-8"))["deadline"]))

    warmup = max(200, min(1000, steps // 10))
    tail_steps = {int(steps * 0.85), int(steps * 0.93), steps}
    tail_paths: list[Path] = []
    losses: list[float] = []
    best_wer = 1e9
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
            max_t = ((max(len(x["mel"]) for x in items) + 7) // 8) * 8
            mel_arr = np.zeros((len(items), max_t, cfg.n_mels), dtype=np.float32)
            in_lens, tgts, tgt_lens = [], [], []
            kept_n = 0
            for it in items:
                m = np.asarray(it["mel"], dtype=np.float32)
                t_enc = max(1, len(m) // 8)
                # Ensure CTC minimum length (len + adjacent repeats) strictly fits in t_enc
                raw_ids = it["ids"]
                ids = []
                needed = 0
                for tok in raw_ids:
                    inc = 2 if (ids and ids[-1] == tok) else 1
                    if needed + inc > t_enc:
                        break
                    ids.append(tok)
                    needed += inc
                if not ids:
                    continue
                mel_arr[kept_n, : len(m)] = m
                in_lens.append(t_enc)
                tgts.extend(ids)
                tgt_lens.append(len(ids))
                kept_n += 1
            if kept_n < 2:
                continue
            mel_arr = mel_arr[:kept_n]

            mel_t = torch.from_numpy(mel_arr).to(dev)
            if step >= 800:
                mel_t = spec_augment(mel_t, rng)
            tgt_t = torch.tensor(tgts, dtype=torch.long, device=dev)
            in_t = torch.tensor(in_lens, dtype=torch.long, device=dev)
            tl_t = torch.tensor(tgt_lens, dtype=torch.long, device=dev)

            sc = ((step + 1) / warmup) if step < warmup else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1))))
            opt.param_groups[0]["lr"] = lr * sc
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                lp, inter = model(mel_t, return_inter=True)
                loss = compute_ear_kd_loss(lp.float(), [x.float() for x in inter], tgt_t, in_t, tl_t)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                bad_streak += 1
                opt.zero_grad(set_to_none=True)
                if bad_streak >= 25:
                    raise RuntimeError(f"Ear training diverged: {bad_streak} consecutive non-finite losses at step {step}")
                continue
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if math.isfinite(gnorm):
                    scaler.step(opt)
                    bad_streak = 0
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
                v_res = evaluate_ear_samples(model, val_samples[:160], pieces, dev)
                if v_res["wer_pct"] < best_wer:
                    best_wer = v_res["wer_pct"]
                    _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "best.pt")
                print(f"[ear-eval] step={step}/{steps} loss={sum(losses[-50:])/min(len(losses),50):.4f} val_cer={v_res['cer_pct']}% val_wer={v_res['wer_pct']}% best_wer={best_wer:.2f}% elapsed={time.time()-t0:.1f}s", flush=True)
                model.train()

    if len(tail_paths) >= 2:
        loaded = [torch.load(tp, map_location="cpu", weights_only=True)["model"] for tp in tail_paths]
        w = 1.0 / len(loaded)
        soup = {k: sum(w * ck[k].float() for ck in loaded).to(loaded[0][k].dtype) for k in loaded[0]}
        model.load_state_dict(soup)
        v_soup = evaluate_ear_samples(model.to(dev), val_samples[:160], pieces, dev)
        if v_soup["wer_pct"] <= best_wer + 0.3:
            best_wer = min(best_wer, v_soup["wer_pct"])
            _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": v_soup["wer_pct"], "model": soup}, out_dir / "best.pt")
    if (out_dir / "best.pt").is_file():
        model.load_state_dict(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
    _atomic_save({"config": cfg.to_dict(), "step": step, "val_wer": best_wer, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, out_dir / "last.pt")
    return model, {
        "ear_params": sum(p.numel() for p in model.parameters()),
        "steps": step,
        "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [],
        "best_val_wer_pct": round(best_wer, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--deadline-file", type=Path, default=None)
    p.add_argument("--stop-file", type=Path, default=None)
    p.add_argument("--max-minutes", type=float, default=165.0)
    p.add_argument("--resume", type=Path, default=None)
    args = p.parse_args()

    import torch
    from shobdo_ear.model import ShobdoEarFC22

    cfg = EarConfig()
    model = ShobdoEarFC22(cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    _atomic_save({"config": cfg.to_dict(), "step": 0, "model": model.state_dict()}, args.output / "last.pt")
    print(json.dumps({"ear_params": sum(p.numel() for p in model.parameters()), "step": 0}), flush=True)


if __name__ == "__main__":
    main()
