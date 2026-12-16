"""Resilient SVTR-LCNet+SGM recognizer trainer with CTC+SGM loss, cosine LR, atomic checkpointing, and CER eval."""

from __future__ import annotations

import argparse, json, math, os, random, signal, time
from pathlib import Path

from shobdo_read.config import ReadConfig
from shobdo_read.vocab import READ_CHAR_TO_ID, ctc_decode_with_conf, normalize_ocr_nfc

def _atomic_save(payload: dict, target: Path) -> None:
    import torch
    target.parent.mkdir(parents=True, exist_ok=True); tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp); os.replace(tmp, target)

def encode_ocr_target(text: str) -> list[int]:
    return [READ_CHAR_TO_ID[ch] for ch in normalize_ocr_nfc(text) if ch in READ_CHAR_TO_ID and READ_CHAR_TO_ID[ch] > 0]

def cer_edit_distance(ref: str, hyp: str) -> tuple[int, int]:
    a, b = normalize_ocr_nfc(ref), normalize_ocr_nfc(hyp)
    n, m = len(a), len(b)
    if n == 0: return m, 0
    prev = list(range(m + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * m
        for j, cb in enumerate(b, 1): cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[m], n

def evaluate_rec_samples(model, samples: list[tuple], device, *, max_w: int = 512) -> dict:
    """Evaluate SVTRLCNetRec CER and exact-match accuracy on (PIL.Image, text) pairs."""
    import numpy as np, torch
    model.eval(); tot_err = tot_chars = exact = 0; preds_sample = []
    with torch.inference_mode():
        for img, ref in samples:
            im = img.convert("RGB")
            w = ((max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1)))))) + 3) // 4) * 4
            arr = (np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5
            probs, ids = model(torch.from_numpy(np.transpose(arr, (2, 0, 1))[None]).to(device))[0].exp().max(dim=-1)
            hyp, conf = ctc_decode_with_conf(list(zip(ids.cpu().tolist(), probs.cpu().tolist())))
            e, n = cer_edit_distance(ref, hyp); tot_err += e; tot_chars += max(n, 1)
            if normalize_ocr_nfc(ref) == normalize_ocr_nfc(hyp): exact += 1
            if len(preds_sample) < 8: preds_sample.append({"ref": normalize_ocr_nfc(ref), "hyp": hyp, "conf": conf})
    return {"n": len(samples), "cer_pct": round(100.0 * tot_err / max(tot_chars, 1), 2), "exact_pct": round(100.0 * exact / max(len(samples), 1), 2), "examples": preds_sample}

def train_svtr_recognizer(
    train_items: list[tuple], val_items: list[tuple], out_dir: Path, *, synth_texts: list[str] | None = None,
    fonts: list[Path] | None = None, steps: int = 4000, batch_size: int = 32, lr: float = 1.5e-3, max_w: int = 480,
    seed: int = 20261206, device: str = "cuda", deadline_file: Path | None = None, stop_file: Path | None = None, max_minutes: float = 90.0,
) -> tuple[object, dict]:
    """Train SVTRLCNetRec + training-only SGM head on real + live HarfBuzz synth Bangla lines."""
    import numpy as np, torch, torch.nn.functional as F
    from shobdo_read.rec_model import SVTRLCNetRec
    from shobdo_read.synth import render_bangla_line_pil
    stop_flag = {"hit": False}; signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if dev.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dtype == torch.float16))
    torch.manual_seed(seed); rng = random.Random(seed); cfg = ReadConfig(); model = SVTRLCNetRec(cfg, with_sgm=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); deadline = t0 + max_minutes * 60.0 if max_minutes > 0 else math.inf
    if deadline_file and deadline_file.is_file(): deadline = min(deadline, float(json.loads(deadline_file.read_text(encoding="utf-8"))["deadline"]))
    has_synth, losses, best_cer, warmup = bool(synth_texts and fonts), [], 1e9, max(100, steps // 15)

    def _aug_real(im):
        from PIL import Image, ImageEnhance, ImageFilter
        out = im.convert("RGB")
        if rng.random() < 0.45:
            out = out.rotate(rng.uniform(-3.0, 3.0), resample=Image.BILINEAR, expand=False, fillcolor=tuple(int(c) for c in np.median(np.asarray(out)[0], axis=0)))
        if rng.random() < 0.5:
            out = ImageEnhance.Brightness(ImageEnhance.Contrast(out).enhance(rng.uniform(0.75, 1.35))).enhance(rng.uniform(0.80, 1.20))
        return out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9))) if rng.random() < 0.25 else out

    def _collate(pairs: list[tuple]):
        arrs, pads, tgts, tlens, max_bw = [], [], [], [], 32
        for img, txt in pairs:
            if not (ids := encode_ocr_target(txt)): continue
            im = img.convert("RGB")
            w = min(max_w, ((max(max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1)))))), (len(ids) + 2) * 4) + 3) // 4) * 4)
            if w // 4 <= len(ids): ids = ids[: max(1, w // 4 - 1)]
            chw = np.transpose((np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5, (2, 0, 1))
            pads.append(np.median(chw[:, :, -2:], axis=(1, 2))); arrs.append(chw); tgts.append(ids); tlens.append(len(ids)); max_bw = max(max_bw, w)
        x = np.empty((len(arrs), 3, 48, max_bw), dtype=np.float32)
        for i, (a, pcol) in enumerate(zip(arrs, pads)): x[i] = pcol[:, None, None]; x[i, :, :, : a.shape[2]] = a
        return torch.from_numpy(x).to(dev), torch.tensor([tid for seq in tgts for tid in seq], dtype=torch.long, device=dev), torch.tensor(tlens, dtype=torch.long, device=dev), tgts

    model.train()
    for step in range(1, steps + 1):
        opt.param_groups[0]["lr"] = lr * ((step / warmup) if step <= warmup else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1)))))
        batch_pairs = [render_bangla_line_pil(synth_texts[rng.randrange(len(synth_texts))], rng.choice(fonts), rng, target_h=48, max_w=max_w, augment=True) if (has_synth and (not train_items or rng.random() < 0.50)) else (lambda p: (_aug_real(p[0]), p[1]))(train_items[rng.randrange(len(train_items))]) for _ in range(batch_size)]
        xb, flat_t, tlens, tgts = _collate(batch_pairs); opt.zero_grad(set_to_none=True)
        max_tgt = max((len(s) for s in tgts), default=1)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            lp, sgm = model(xb, return_sgm=True, sgm_len=max_tgt)
            in_lens = torch.full((xb.shape[0],), lp.shape[1], dtype=torch.long, device=dev)
            loss_ctc = F.ctc_loss(lp.float().transpose(0, 1), flat_t, in_lens, tlens, blank=0, zero_infinity=True)
            sgm_losses = [F.cross_entropy(sgm[bi, :k].float(), torch.tensor(seq[:k], dtype=torch.long, device=dev)) for bi, seq in enumerate(tgts) if (k := min(len(seq), sgm.shape[1])) > 0]
            loss = loss_ctc + 0.20 * (sum(sgm_losses) / max(len(sgm_losses), 1) if sgm_losses else loss_ctc * 0.0)
        if not math.isfinite(float(loss.item())): continue
        if scaler.is_enabled(): scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); scaler.step(opt); scaler.update()
        else: loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        losses.append(float(loss.item()))
        if step % max(1, steps // 10) == 0 or step == steps:
            v_res = evaluate_rec_samples(model, val_items[:200], dev, max_w=max_w)
            if v_res["cer_pct"] < best_cer:
                best_cer = v_res["cer_pct"]; _atomic_save({"config": cfg.to_dict(), "model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "val_cer": best_cer}, out_dir / "rec_best.pt")
            print(f"[read-rec] step={step}/{steps} loss={sum(losses[-50:])/min(len(losses),50):.4f} val_cer={v_res['cer_pct']}% exact={v_res['exact_pct']}% elapsed={time.time()-t0:.1f}s", flush=True)
            model.train()
        if stop_flag["hit"] or time.time() >= deadline or (stop_file and stop_file.exists()): break
    if (out_dir / "rec_best.pt").is_file(): model.load_state_dict(torch.load(out_dir / "rec_best.pt", map_location="cpu", weights_only=True)["model"])
    _atomic_save({"config": cfg.to_dict(), "model": {k: v.cpu() for k, v in model.state_dict().items()}, "step": len(losses), "val_cer": best_cer}, out_dir / "rec_last.pt")
    return model, {"rec_params": sum(p.numel() for p in model.parameters()), "steps": len(losses), "loss_start_end": [round(losses[0], 4), round(losses[-1], 4)] if losses else [], "best_val_cer_pct": round(best_cer, 2), "elapsed_s": round(time.time() - t0, 1)}

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for f, kw in (("--output", dict(type=Path, required=True)), ("--steps", dict(type=int, default=2000)), ("--deadline-file", dict(type=Path, default=None)), ("--stop-file", dict(type=Path, default=None)), ("--max-minutes", dict(type=float, default=90.0))):
        p.add_argument(f, **kw)
    args = p.parse_args()
    from shobdo_read.synth import fetch_ofl_bengali_fonts, render_bangla_line_pil
    fonts, rng, texts = fetch_ofl_bengali_fonts(args.output / "fonts"), random.Random(42), ["বাংলা ভাষা আমাদের অহংকার।", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন সহজ।"]
    _, info = train_svtr_recognizer([], [render_bangla_line_pil(t, fonts[0], rng, augment=False) for t in texts], args.output, synth_texts=texts, fonts=fonts, steps=args.steps, deadline_file=args.deadline_file, stop_file=args.stop_file, max_minutes=args.max_minutes)
    print(json.dumps(info, ensure_ascii=False), flush=True)

if __name__ == "__main__": main()
