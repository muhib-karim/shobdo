"""Resilient trainer entrypoint for Shobdo Sense (atomic full-state checkpoints, SIGTERM/deadline stop, on-disk SWA)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time

from shobdo_sense.dataset import (
    LengthBucketBatchSampler,
    RollingTailBuffer,
    SenseDataset,
    StreamingJsonlSenseDataset,
    _DIALECT_BN_W,
    _DIALECT_GLOSS_W,
    _DIALECT_REG_SYMS,
    _DIALECT_REG_W,
    apply_src_char_drop,
    collate_sense,
    eval_vashantor_val,
    export_tokenizer_json,
    train_tokenizer,
)
from shobdo_sense.eval import (
    _eval_dialect_rows,
    _load_test_buckets,
    _mix_logit_bias,
    _score_pair_list,
    edit_distance,
    eval_val_loss,
    evaluate_all_benchmarks,
    predict_one,
    run_advanced_sense_ablations,
)
from shobdo_sense.export import (
    _canonicalize_onnx_weights,
    _tie_decoder_embedding_int8,
    export_int8_onnx,
    make_onnx_decoder,
)

try:
    import numpy as np
except ImportError:
    np = None
try:
    import sentencepiece as spm
except ImportError:
    spm = None
try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    from shobdo_sense.model import SenseConfig, ShobdoSenseModel
except ImportError:
    torch = F = DataLoader = Subset = SenseConfig = ShobdoSenseModel = None


def _atomic_save(payload: dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def _deadline_ts(deadline_file: Path | None, t0: float, max_minutes: float | None) -> float:
    caps = []
    if max_minutes is not None and max_minutes > 0:
        caps.append(t0 + max_minutes * 60.0)
    if deadline_file is not None and deadline_file.is_file():
        raw = deadline_file.read_text(encoding="utf-8").strip()
        try:
            obj = json.loads(raw)
            caps.append(float(obj["deadline"] if isinstance(obj, dict) else obj))
        except Exception:
            pass
    return min(caps) if caps else float("inf")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--data-dir", dict(type=Path, required=True)), ("--output", dict(type=Path, required=True)),
        ("--steps", dict(type=int, default=20000)), ("--batch-size", dict(type=int, default=32)),
        ("--grad-accum", dict(type=int, default=2)), ("--lr", dict(type=float, default=6e-4)),
        ("--warmup", dict(type=int, default=800)), ("--enc-layers", dict(type=int, default=3)),
        ("--enc-loops", dict(type=int, default=4)), ("--enc-d-ff", dict(type=int, default=1536)),
        ("--rdrop-alpha", dict(type=float, default=0.0, help="R-Drop KL consistency weight (e.g. 0.4)")),
        ("--label-smoothing", dict(type=float, default=0.05, help="Token cross-entropy label smoothing")),
        ("--src-char-drop", dict(type=float, default=0.0, help="Character dropout on <dialect>/<bn> source tokens")),
        ("--swa-points", dict(type=int, default=3, choices=(3, 4, 5, 6))),
        ("--eval-scale", dict(type=int, default=1, help="Multiplier for test evaluation sample sizes")),
        ("--run-ablations", dict(action="store_true", help="Also run Beam-4, Loop-Depth, and INT8 vs FP32 audit")),
        ("--resume-from", dict(type=Path, default=None, help="Warm-start or full-resume checkpoint .pt")),
        ("--tokenizer", dict(type=Path, default=None, help="Reuse an existing SentencePiece .model file")),
        ("--streaming", dict(action="store_true", help="Use zero-RAM-preload streaming JSONL/Parquet dataset")),
        ("--save-every-seconds", dict(type=int, default=900, help="Wall-clock atomic checkpoint interval (<=900s)")),
        ("--deadline-file", dict(type=Path, default=None, help="JSON file holding epoch deadline timestamp")),
        ("--stop-file", dict(type=Path, default=None, help="Presence triggers clean atomic save and exit")),
        ("--max-minutes", dict(type=float, default=0.0, help="Hard wall-clock cap in minutes (0 = disabled)")),
        ("--v2-preset", dict(choices=("none", "pure_int8", "q4", "pure_int8_v23"), default="none", help="Sense v2.0/v2.3 10-mode Loop-2 preset")),
        ("--region-loss-weight", dict(type=float, default=0.35, help="Class-balanced Focal Loss weight on Loop-2 region_head")),
        ("--skip-final-eval", dict(action="store_true", help="Skip end-of-stage test benchmark & ONNX export (saves ~15 min in Stage 1)")),
        ("--seed", dict(type=int, default=20261205)),
    ):
        p.add_argument(flag, **kw)
    args = p.parse_args()
    if torch is None or np is None or spm is None:
        raise ImportError("Training requires torch, numpy, and sentencepiece (pip install shobdo[train]).")

    stop_requested = {"flag": False}

    def _on_sigterm(_sig, _frame):
        stop_requested["flag"] = True

    signal.signal(signal.SIGTERM, _on_sigterm)
    t0 = last_save_t = time.time()
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    args.output.mkdir(parents=True, exist_ok=True)
    swa_dir = args.output / "swa_tails"
    swa_dir.mkdir(exist_ok=True)
    if args.tokenizer is not None:
        tok_dst = args.output / "tok" / "shobdo_sense_sp.model"
        tok_dst.parent.mkdir(parents=True, exist_ok=True)
        if args.tokenizer.resolve() != tok_dst.resolve():
            shutil.copy2(args.tokenizer, tok_dst)
        sp_path = tok_dst
    else:
        sp_path = train_tokenizer(args.data_dir / "train.jsonl", args.output / "tok", vocab_size=8192, exclude_g2p_from_spm=(args.v2_preset == "pure_int8_v23"))
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    resumed_ckpt = None
    if args.resume_from is not None:
        resumed_ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        cfg = SenseConfig.from_dict(resumed_ckpt["config"])
        model = ShobdoSenseModel(cfg)
        model.load_state_dict(resumed_ckpt["model"], strict=True)
        warm_info = {"resumed_from": str(args.resume_from), "resumed_step": int(resumed_ckpt.get("step", 0))}
    else:
        cfg = (
            SenseConfig.v2_preset(args.v2_preset)
            if args.v2_preset != "none"
            else SenseConfig(tgt_vocab_size=sp.get_piece_size(), enc_layers=args.enc_layers, enc_loops=args.enc_loops, enc_d_ff=args.enc_d_ff)
        )
        cfg.tgt_vocab_size = sp.get_piece_size()
        model = ShobdoSenseModel(cfg)
        warm_info = model.warm_start_from_flan_t5_small(sp)
    n_params = sum(p.numel() for p in model.parameters())
    model.to(device)

    schema_ver = 2 if cfg.src_vocab_size >= 197 else 1
    val_ds = SenseDataset(args.data_dir / "validation.jsonl", sp, cfg.max_src_len, cfg.max_tgt_len, schema=schema_ver)
    val_loader = DataLoader(val_ds, batch_sampler=LengthBucketBatchSampler(val_ds.rows, args.batch_size, args.seed, False), num_workers=0, pin_memory=True, collate_fn=collate_sense)
    vash_idx = [i for i, r in enumerate(val_ds.rows) if r.get("mode") == "<dialect>" and r.get("source") == "vashantor_bn"] or [i for i, r in enumerate(val_ds.rows) if r.get("mode") == "<dialect>"]
    vash_val_loader = DataLoader(Subset(val_ds, vash_idx), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_sense) if vash_idx else None
    if args.streaming:
        train_ds = StreamingJsonlSenseDataset(args.data_dir / "train.jsonl", sp, cfg.max_src_len, cfg.max_tgt_len, schema=schema_ver)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=0, pin_memory=True, collate_fn=collate_sense)
    else:
        train_ds = SenseDataset(args.data_dir / "train.jsonl", sp, cfg.max_src_len, cfg.max_tgt_len, schema=schema_ver)
        train_loader = DataLoader(train_ds, batch_sampler=LengthBucketBatchSampler(train_ds.rows, args.batch_size, args.seed, True), num_workers=0, pin_memory=True, collate_fn=collate_sense)

    enc_params = list(model.encoder.parameters()); enc_ids = {id(p) for p in enc_params}
    optimizer = torch.optim.AdamW([{"params": enc_params, "lr": args.lr}, {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": args.lr * 0.65}], weight_decay=0.01, betas=(0.9, 0.98))
    step, best_val, best_vash_val, best_vash_reg_acc = 0, float("inf"), float("inf"), None
    if resumed_ckpt is not None and "optimizer" in resumed_ckpt and int(resumed_ckpt.get("step", 0)) < args.steps:
        optimizer.load_state_dict(resumed_ckpt["optimizer"])
        if "scaler" in resumed_ckpt and scaler.is_enabled():
            scaler.load_state_dict(resumed_ckpt["scaler"])
        step = int(resumed_ckpt.get("step", 0))
        best_val = float(resumed_ckpt.get("best_val", best_val))
        best_vash_val = float(resumed_ckpt.get("best_vash_val", best_vash_val))

    lr_scale = lambda st: (st + 1) / max(args.warmup, 1) if st < args.warmup else 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - args.warmup) / max(args.steps - args.warmup, 1))))
    tail_buf, train_curve = RollingTailBuffer(swa_dir, max_keep=args.swa_points, total_steps=args.steps), []
    micro = 0; running_loss = 0.0; use_amp = device.type == "cuda" and amp_dtype is not None
    model.train(); optimizer.zero_grad(set_to_none=True)

    def _save_state(tag: str = "last.pt") -> None:
        _atomic_save({
            "config": cfg.to_dict(), "step": step, "best_val": best_val, "best_vash_val": best_vash_val,
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "rng_torch": torch.get_rng_state(),
        }, args.output / tag)

    def _run_eval() -> None:
        nonlocal best_val, best_vash_val, best_vash_reg_acc
        vl = eval_val_loss(model, val_loader, device, amp_dtype)
        if train_curve and train_curve[-1]["step"] == step:
            entry = train_curve[-1]
        else:
            entry = {"step": step, "elapsed_s": round(time.time() - t0, 1)}; train_curve.append(entry)
        entry["val_nll"] = round(vl, 4)
        if math.isfinite(vl) and vl < best_val:
            best_val = vl
            _atomic_save({"config": cfg.to_dict(), "step": step, "val_nll": vl, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, args.output / "best.pt")
        if vash_val_loader is not None:
            vn, vr = eval_vashantor_val(model, vash_val_loader, device, amp_dtype)
            entry["vashantor_val_nll"] = round(vn, 4)
            if vr is not None:
                entry["vashantor_val_reg_acc"] = round(vr, 2)
            if math.isfinite(vn) and vn < best_vash_val:
                best_vash_val, best_vash_reg_acc = vn, vr
                _atomic_save({"config": cfg.to_dict(), "step": step, "val_nll": vl, "vashantor_val_nll": vn, "vashantor_val_reg_acc": vr, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, args.output / "best_vashantor.pt")
            print(f"[eval step {step}] val_nll={vl:.4f} vash_nll={vn:.4f} vash_reg_acc={vr if vr is not None else -1:.2f}%", flush=True)

    reg_cls_w = torch.tensor([1.0, 1.2, 1.0, 1.6, 2.4], device=device)
    bad_steps = 0
    while step < args.steps and not stop_requested["flag"]:
        for batch in train_loader:
            micro += 1
            s_ids, s_feats, s_mask, d_in, labels, tok_w = (batch[k].to(device, non_blocking=True) for k in ("src_ids", "src_feats", "src_mask", "dec_in", "labels", "tok_w"))
            if args.src_char_drop > 0.0:
                s_ids, s_feats = apply_src_char_drop(s_ids, s_feats, s_mask, args.src_char_drop)
            reg_y = batch["region_id"].to(device, non_blocking=True)
            valid_n, tok_w_f = (labels != -100).sum().clamp_min(1), tok_w.reshape(-1)
            ce = lambda lg: (F.cross_entropy(lg.reshape(-1, lg.size(-1)), labels.reshape(-1), ignore_index=-100, label_smoothing=args.label_smoothing, reduction="none") * tok_w_f).sum() / valid_n
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                reg_loss = 0.0
                if args.rdrop_alpha > 0.0 and step >= args.warmup:
                    l2_all, reg_all, _ = model(*(torch.cat((t, t), dim=0) for t in (s_ids, s_feats, s_mask, d_in)), return_aux=True)
                    bsz = s_ids.shape[0]; l1, l2 = l2_all[:bsz].float(), l2_all[bsz:].float()
                    valid = (labels != -100).reshape(-1)
                    lp1, lp2 = F.log_softmax(l1.reshape(-1, l1.size(-1))[valid], dim=-1), F.log_softmax(l2.reshape(-1, l2.size(-1))[valid], dim=-1)
                    kl = 0.5 * (F.kl_div(lp1, lp2, log_target=True, reduction="batchmean") + F.kl_div(lp2, lp1, log_target=True, reduction="batchmean"))
                    base_loss = 0.5 * (ce(l1) + ce(l2)) + args.rdrop_alpha * min(1.0, (step - args.warmup + 1) / max(args.warmup, 1)) * kl
                    reg_lg = reg_all[:bsz].float() if reg_all is not None else None
                else:
                    lg, reg_lg, _ = model(s_ids, s_feats, s_mask, d_in, return_aux=True)
                    base_loss = ce(lg.float())
                if args.region_loss_weight > 0.0 and reg_lg is not None and (reg_y >= 0).any():
                    rm = reg_y >= 0
                    rce = F.cross_entropy(reg_lg[rm].float(), reg_y[rm], weight=reg_cls_w, reduction="none")
                    reg_loss = args.region_loss_weight * (((1.0 - torch.exp(-rce)) ** 1.5) * rce).mean()
                loss = (base_loss + reg_loss) / args.grad_accum
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                bad_steps += 1
                optimizer.zero_grad(set_to_none=True)
                micro -= 1
                if bad_steps >= 25:
                    raise RuntimeError(f"Non-finite training loss ({bad_steps} consecutive) at step {step}: {loss_val}")
                continue
            (scaler.scale(loss) if scaler.is_enabled() else loss).backward(); running_loss += loss_val
            if micro % args.grad_accum != 0:
                continue
            step += 1; sc = lr_scale(step)
            optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = args.lr * sc, args.lr * 0.65 * sc
            if scaler.is_enabled():
                scaler.unscale_(optimizer); gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)); scaler.step(optimizer); scaler.update()
                bad_steps = 0 if math.isfinite(gnorm) else bad_steps + 1
                if bad_steps >= 25 and scaler.get_scale() <= 1.0:
                    raise RuntimeError(f"Non-finite fp16 grad_norm ({bad_steps} consecutive) at step {step}")
            else:
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if math.isfinite(gnorm):
                    optimizer.step(); bad_steps = 0
                else:
                    bad_steps += 1
                    if bad_steps >= 25:
                        raise RuntimeError(f"Non-finite grad_norm ({bad_steps} consecutive) at step {step}")
            optimizer.zero_grad(set_to_none=True)

            now = time.time()
            if step % 200 == 0 or step == 1 or step == args.steps:
                avg_tr = running_loss / (1.0 if step == 1 else (200.0 if step % 200 == 0 else max(step % 200, 1))); running_loss = 0.0
                if step % 1000 == 0 or step == 1 or step == args.steps:
                    train_curve.append({"step": step, "train_loss": round(avg_tr, 4), "lr": round(optimizer.param_groups[0]["lr"], 7), "elapsed_s": round(now - t0, 1)})
                print(f"[step {step}/{args.steps}] train_loss={avg_tr:.4f} lr={optimizer.param_groups[0]['lr']:.2e} elapsed={now - t0:.0f}s", flush=True)
            if step % 1000 == 0 or step == args.steps:
                _run_eval()
            if tail_buf.should_save(step, args.steps):
                tail_buf.record(step, lambda tp: _atomic_save({"step": step, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tp))
            hit_deadline = now >= _deadline_ts(args.deadline_file, t0, args.max_minutes or None)
            hit_stop = args.stop_file is not None and args.stop_file.exists()
            if (now - last_save_t >= args.save_every_seconds) or stop_requested["flag"] or hit_deadline or hit_stop:
                _save_state("last.pt"); last_save_t = now
                if stop_requested["flag"] or hit_stop:
                    print(f"Graceful checkpoint exit at step {step}", flush=True); return
                if hit_deadline:
                    if tail_buf.should_save(step, args.steps, force=True):
                        tail_buf.record(step, lambda tp: _atomic_save({"step": step, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tp))
                    if not (train_curve and train_curve[-1]["step"] == step and "val_nll" in train_curve[-1]):
                        _run_eval()
                    print(f"Reached max_minutes/deadline at step {step}; proceeding to eval & ONNX export", flush=True)
                    stop_requested["flag"] = True
                    break
            if step >= args.steps:
                break

    if not (args.output / "best.pt").is_file():
        _atomic_save({"config": cfg.to_dict(), "step": step, "val_nll": best_val, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, args.output / "best.pt")

    soup_val = None
    if len(tail_buf.paths) >= 2:
        swa_w = RollingTailBuffer.swa_weights(len(tail_buf.paths))
        loaded = [torch.load(tp, map_location="cpu", weights_only=True)["model"] for tp in tail_buf.paths]
        soup = {k: sum(w * ck[k].float() for w, ck in zip(swa_w, loaded)).to(loaded[0][k].dtype) for k in loaded[0]}
        model.load_state_dict(soup); soup_val = eval_val_loss(model, val_loader, device, amp_dtype)
        if soup_val <= best_val + 0.01:
            _atomic_save({"config": cfg.to_dict(), "step": step, "val_nll": soup_val, "model": soup}, args.output / "final_soup.pt")
    if (soup_val is None or soup_val > best_val + 0.01) and (args.output / "best.pt").is_file():
        model.load_state_dict(torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)["model"])

    model.to(device).eval()
    if args.skip_final_eval:
        eval_res, export_meta, adv = {}, {}, {}
    else:
        eval_res = evaluate_all_benchmarks(model, sp, args.data_dir / "test.jsonl", device, eval_scale=args.eval_scale)
        export_meta = export_int8_onnx(model, sp, args.output / "export")
        model.to(device).eval()
        adv = run_advanced_sense_ablations(model, sp, args.data_dir / "test.jsonl", args.output / "export", device) if args.run_ablations else {}
    summary = {
        "params": n_params, "steps": args.steps, "batch_size": args.batch_size, "rdrop_alpha": args.rdrop_alpha,
        "label_smoothing": args.label_smoothing, "src_char_drop": args.src_char_drop,
        "swa_points": args.swa_points, "tail_checkpoints_saved": len(tail_buf.paths),
        "config": cfg.to_dict(), "warm_start": warm_info,
        "best_val_nll": round(best_val, 4) if math.isfinite(best_val) else None,
        "best_vashantor_val_nll": round(best_vash_val, 4) if math.isfinite(best_vash_val) else None,
        "best_vashantor_val_reg_acc": round(best_vash_reg_acc, 2) if best_vash_reg_acc is not None else None,
        "soup_val_nll": round(soup_val, 4) if (soup_val is not None and math.isfinite(soup_val)) else None,
        "elapsed_s": round(time.time() - t0, 1),
        "training_curve": train_curve, "benchmarks": eval_res, "onnx_export": export_meta, **adv,
    }
    (args.output / "sense_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
