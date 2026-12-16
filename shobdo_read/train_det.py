"""Resilient DBNet-Lite detector trainer with Dice+BCE loss, atomic checkpointing, SIGTERM, and deadline/stop-file."""

from __future__ import annotations

import argparse, json, math, os, random, signal, time
from pathlib import Path

def _atomic_save(payload: dict, target: Path) -> None:
    import torch
    target.parent.mkdir(parents=True, exist_ok=True); tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp); os.replace(tmp, target)

def dice_bce_loss(pred, target):
    import torch.nn.functional as F
    p = pred.clamp(1e-5, 1.0 - 1e-5)
    inter = (p * target).sum(dim=(1, 2, 3))
    return F.binary_cross_entropy(p, target) + (1.0 - (2.0 * inter + 1.0) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0)).mean()

def train_dbnet_on_synth(
    texts: list[str], fonts: list[Path], out_dir: Path, *, steps: int = 1200, batch_size: int = 8,
    size: int = 512, lr: float = 1.5e-3, seed: int = 20261206, device: str = "cuda",
    deadline_file: Path | None = None, stop_file: Path | None = None, max_minutes: float = 45.0,
) -> tuple[object, dict]:
    """Train DBNetLite on live HarfBuzz multi-line Bengali pages with Dice+BCE and box IoU evaluation."""
    import numpy as np, torch
    from shobdo_read.det_model import DBNetLite
    from shobdo_read.synth import render_bangla_page_pil
    stop_flag = {"hit": False}; signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if dev.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))
    torch.manual_seed(seed); rng = random.Random(seed); model = DBNetLite().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf
    if deadline_file and deadline_file.is_file(): deadline = min(deadline, float(json.loads(deadline_file.read_text(encoding="utf-8"))["deadline"]))

    def _sample_batch(b_rng: random.Random, bsz: int):
        xs, ys = [], []
        for _ in range(bsz):
            img, mask, _ = render_bangla_page_pil([texts[b_rng.randrange(len(texts))] for _ in range(b_rng.randint(5, 11))], fonts, b_rng, size=size)
            xs.append(np.transpose((np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))); ys.append(mask[None, :, :])
        return torch.from_numpy(np.stack(xs)).to(dev), torch.from_numpy(np.stack(ys)).to(dev)

    val_batches = [_sample_batch(random.Random(seed + 999), 4) for _ in range(8)]
    losses, best_iou = [], -1.0; model.train()
    for step in range(1, steps + 1):
        opt.param_groups[0]["lr"] = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1))))
        xb, yb = _sample_batch(rng, batch_size); opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None): pred = model(xb)
        loss = dice_bce_loss(pred.float(), yb.float())
        if scaler.is_enabled(): scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); scaler.step(opt); scaler.update()
        else: loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        losses.append(float(loss.item()))
        if step % max(1, steps // 6) == 0 or step == steps:
            model.eval()
            with torch.inference_mode():
                ious = [(vp * vy).sum().item() / max(((vp + vy) > 0.5).float().sum().item(), 1.0) for vx, vy in val_batches for vp in ((model(vx) > 0.45).float(),)]
            if (mean_iou := sum(ious) / max(len(ious), 1)) > best_iou:
                best_iou = mean_iou; _atomic_save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "val_iou": mean_iou}, out_dir / "det_best.pt")
            print(f"[read-det] step={step}/{steps} loss={sum(losses[-20:])/min(len(losses),20):.4f} val_mask_iou={mean_iou:.4f} elapsed={time.time()-t0:.1f}s", flush=True)
            model.train()
        if stop_flag["hit"] or time.time() >= deadline or (stop_file and stop_file.exists()): break
    if (out_dir / "det_best.pt").is_file(): model.load_state_dict(torch.load(out_dir / "det_best.pt", map_location="cpu", weights_only=True)["model"])
    _atomic_save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": len(losses), "val_iou": best_iou}, out_dir / "det_last.pt")
    return model, {"det_params": sum(p.numel() for p in model.parameters()), "steps": len(losses), "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [], "val_mask_iou": round(best_iou, 4), "elapsed_s": round(time.time() - t0, 1)}

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for f, kw in (("--output", dict(type=Path, required=True)), ("--steps", dict(type=int, default=800)), ("--deadline-file", dict(type=Path, default=None)), ("--stop-file", dict(type=Path, default=None)), ("--max-minutes", dict(type=float, default=60.0))):
        p.add_argument(f, **kw)
    args = p.parse_args()
    from shobdo_read.synth import fetch_ofl_bengali_fonts
    _, info = train_dbnet_on_synth(["বাংলা ভাষা আমাদের অহংকার।", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন সহজ।"], fetch_ofl_bengali_fonts(args.output / "fonts"), args.output, steps=args.steps, deadline_file=args.deadline_file, stop_file=args.stop_file, max_minutes=args.max_minutes)
    print(json.dumps(info, ensure_ascii=False), flush=True)

if __name__ == "__main__": main()
