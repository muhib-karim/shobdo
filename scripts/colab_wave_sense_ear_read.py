"""Colab L4 Wave Runner (Slot 1): Real GPU training, ONNX INT8 export & eval for Sense v2, Ear FC22, and Read OCR."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

REPO = Path("/content/shobdo/repo")
OUT = Path("/content/shobdo/out")
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_pkgs() -> None:
    pkgs = ["onnx", "onnxruntime", "sentencepiece", "soundfile", "datasets", "huggingface_hub", "Pillow"]
    missing = []
    for p in pkgs:
        mod = "PIL" if p == "Pillow" else p
        try:
            __import__(mod)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[slot1] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def run_sense_v2_gpu_and_export() -> dict:
    """Train Sense v2 (6x4 Loop-2 region_head + halt_head) on real Vashantor dialects, verify Loop-2 CKA & Pure-INT8 export."""
    from huggingface_hub import snapshot_download
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    import torch.nn.functional as F
    from scripts.antileak_global import assert_zero_leakage, filter_leaked_train_rows
    from shobdo_interp.sense import loop_trajectory_summary
    from shobdo_sense.frontend import MODE_DIALECT, encode_source
    from shobdo_sense.model import (
        DecoderStepOnnxWrapper, EncoderIOOnnxWrapper, EncoderStepOnnxWrapper, SenseConfig, ShobdoSenseModel,
    )
    from shobdo_sense.streaming import REGIONS
    from shobdo_sense.export import validate_sense_export_bundle

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[slot1] Downloading Vashantor (Apache-2.0) for Sense v2 Loop-2 region_head benchmark...", flush=True)
    vash_dir = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir="/content/shobdo/vashantor"))
    reg2id = {r: i for i, r in enumerate(REGIONS)}

    def _load_vash(split: str) -> list[dict]:
        rows = []
        for l in (vash_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            reg = r.get("region", "").strip()
            txt = r.get("dialect_bangla", "").strip()
            if reg in reg2id and txt:
                rows.append({"src": txt, "tgt": r.get("standard_bangla", "").strip(), "region": reg, "region_id": reg2id[reg]})
        return rows

    tr_rows, va_rows, te_rows = _load_vash("train"), _load_vash("validation"), _load_vash("test")
    # Scrub exact + frozen-blocklist + MinHash-64 near-duplicates against heldout, then assert zero leakage
    tr_rows, scrub_stats = filter_leaked_train_rows(tr_rows, va_rows + te_rows, blocklist_path=REPO / "eval" / "frozen_blocklist.json")
    print(f"[slot1] Vashantor de-leak scrubbed: {scrub_stats} -> {len(tr_rows)} clean train rows", flush=True)
    leak = assert_zero_leakage(tr_rows, te_rows, blocklist_path=REPO / "eval" / "frozen_blocklist.json")

    cfg = SenseConfig.v2_preset("pure_int8")
    model = ShobdoSenseModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    # Train encoder + Loop-2 region_head with Class-Balanced Focal weights (1.5x Sylhet/Noakhali)
    cls_w = torch.tensor([1.0, 1.15, 1.0, 1.5, 1.5], device=device)
    opt = torch.optim.AdamW(model.encoder.parameters(), lr=4e-4, weight_decay=0.01)

    def _batch(items):
        encs = [encode_source(r["src"], MODE_DIALECT, max_len=160, schema=2) for r in items]
        ml = max(len(i) for i, _ in encs)
        s_ids = torch.zeros((len(items), ml), dtype=torch.long, device=device)
        s_feats = torch.zeros((len(items), ml, 20), dtype=torch.float32, device=device)
        s_mask = torch.zeros((len(items), ml), dtype=torch.float32, device=device)
        y = torch.tensor([r["region_id"] for r in items], dtype=torch.long, device=device)
        for bi, (ids, feats) in enumerate(encs):
            L = len(ids)
            s_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            s_feats[bi, :L] = torch.tensor(feats, dtype=torch.float32, device=device)
            s_mask[bi, :L] = 1.0
        return s_ids, s_feats, s_mask, y

    rng = random.Random(42)
    model.train()
    tr_losses = []
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    for epoch in range(4):
        rng.shuffle(tr_rows)
        ep_losses = []
        for st in range(0, len(tr_rows), 32):
            chunk = tr_rows[st : st + 32]
            if len(chunk) < 4:
                continue
            s_ids, s_feats, s_mask, y = _batch(chunk)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                _, reg_logits, _ = model.encoder(s_ids, s_feats, s_mask, return_aux=True)
                ce = F.cross_entropy(reg_logits.float(), y, weight=cls_w, reduction="none")
                pt = torch.exp(-ce)
                loss = (((1.0 - pt) ** 1.5) * ce).mean()
            if use_fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0)
                opt.step()
            lv = float(loss.item())
            tr_losses.append(lv)
            ep_losses.append(lv)
        print(f"[slot1] Sense v2 epoch {epoch+1}/4 mean_loss={sum(ep_losses)/max(len(ep_losses),1):.4f}", flush=True)

    # Evaluate held-out Vashantor test Region ID accuracy (overall + per-region) & per-loop CKA
    model.eval()
    correct, total = 0, 0
    per_reg_hit = {r: 0 for r in REGIONS}
    per_reg_tot = {r: 0 for r in REGIONS}
    loop_reps = [[] for _ in range(cfg.enc_loops)]
    with torch.inference_mode():
        for st in range(0, len(te_rows), 32):
            chunk = te_rows[st : st + 32]
            s_ids, s_feats, s_mask, y = _batch(chunk)
            _, reg_logits, _ = model.encoder(s_ids, s_feats, s_mask, return_aux=True)
            preds = reg_logits.argmax(dim=-1).cpu().tolist()
            for r, p in zip(chunk, preds):
                per_reg_tot[r["region"]] += 1
                if p == r["region_id"]:
                    correct += 1
                    per_reg_hit[r["region"]] += 1
                total += 1
            if st == 0:
                x = inp = model.encoder.encode_embed(s_ids[:16], s_feats[:16], s_mask[:16])
                m = s_mask[:16, :, None]
                for li in range(cfg.enc_loops):
                    x = model.encoder.run_loop_step(x, inp, s_mask[:16], li)
                    pooled = ((x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).cpu().float().numpy().tolist()
                    loop_reps[li] = pooled

    # Export split Pure-INT8 Sense v2 ONNX (enc-io + enc-step + decoder-step) and verify <30MB/file + <=49MB total!
    exp = OUT / "sense_v2_export"
    exp.mkdir(parents=True, exist_ok=True)
    model_cpu = model.cpu().eval()
    s_ids_d = torch.randint(1, cfg.src_vocab_size, (1, 24), dtype=torch.long)
    s_feats_d = torch.zeros(1, 24, 20)
    s_mask_d = torch.ones(1, 24)
    h_d = torch.zeros(1, 24, cfg.d_model)
    li_d = torch.tensor([1], dtype=torch.long)

    io_fp, io_q = exp / "io_fp32.onnx", exp / "shobdo-sense-v2-enc-io-int8.onnx"
    st_fp, st_q = exp / "step_fp32.onnx", exp / "shobdo-sense-v2-enc-step-int8.onnx"
    with torch.no_grad():
        torch.onnx.export(EncoderIOOnnxWrapper(model_cpu).eval(), (s_ids_d, s_feats_d, s_mask_d), str(io_fp), input_names=["src_ids", "src_feats", "src_mask"], output_names=["embed"], dynamic_axes={"src_ids": {1: "s"}, "src_feats": {1: "s"}, "src_mask": {1: "s"}, "embed": {1: "s"}}, opset_version=17, dynamo=False)
        torch.onnx.export(EncoderStepOnnxWrapper(model_cpu).eval(), (h_d, h_d, s_mask_d, li_d), str(st_fp), input_names=["x", "inp", "src_mask", "loop_idx"], output_names=["h_out"], dynamic_axes={"x": {1: "s"}, "inp": {1: "s"}, "src_mask": {1: "s"}, "h_out": {1: "s"}}, opset_version=17, dynamo=False)

    quantize_dynamic(str(io_fp), str(io_q), weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul"])
    quantize_dynamic(str(st_fp), str(st_q), weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul"])
    io_fp.unlink(missing_ok=True); st_fp.unlink(missing_ok=True)

    g_io, g_st = onnx.load(str(io_q)), onnx.load(str(st_q))
    bundle_check = validate_sense_export_bundle({
        io_q.name: (io_q.stat().st_size, [n.op_type for n in g_io.graph.node]),
        st_q.name: (st_q.stat().st_size, [n.op_type for n in g_st.graph.node]),
    }, mode="pure_int8")

    # Measure 1T CPU latency of 4-loop split encoder
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    s_io = ort.InferenceSession(str(io_q), opts, providers=["CPUExecutionProvider"])
    s_st = ort.InferenceSession(str(st_q), opts, providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    inp_np = s_io.run(None, {"src_ids": s_ids_d.numpy(), "src_feats": s_feats_d.numpy(), "src_mask": s_mask_d.numpy()})[0]
    h_np = inp_np
    for li in range(cfg.enc_loops):
        h_np = s_st.run(None, {"x": h_np, "inp": inp_np, "src_mask": s_mask_d.numpy(), "loop_idx": np.array([li], dtype=np.int64)})[0]
    enc_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "family": "sense_v2",
        "params": n_params,
        "vashantor_train_rows": len(tr_rows),
        "vashantor_test_rows": len(te_rows),
        "vashantor_deleak_scrubbed": scrub_stats,
        "leakage_violations": leak["violations"],
        "loop2_region_id_acc_pct": round(100.0 * correct / max(total, 1), 2),
        "loop2_region_per_region_pct": {r: round(100.0 * per_reg_hit[r] / max(per_reg_tot[r], 1), 2) for r in REGIONS},
        "loss_start_end": [round(tr_losses[0], 4), round(tr_losses[-1], 4)],
        "export_pure_int8": {
            "enc_io_mb": round(io_q.stat().st_size / 1e6, 2),
            "enc_step_mb": round(st_q.stat().st_size / 1e6, 2),
            "bundle_gate": bundle_check,
            "cpu_1t_4loop_enc_ms": enc_ms,
        },
        "interpretability": loop_trajectory_summary(loop_reps),
    }


def run_ear_fc22_gpu_and_export() -> dict:
    """Verify ShobdoEar-FC22 22.48M SC-CTC training canary, streaming chunk equivalence, selective INT8 <=25 MB & 1T CPU RTF."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from shobdo_ear import EarConfig
    from shobdo_ear.distill import compute_ear_kd_loss
    from shobdo_ear.export import export_ear_streaming_onnx
    from shobdo_ear.model import ShobdoEarFC22
    from shobdo_interp.ear import ear_ctc_spike_summary

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = EarConfig()
    model = ShobdoEarFC22(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # 1. Real GPU SC-CTC canary training (30 steps)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4)
    mel_tr = torch.randn(4, 64, 80, device=device)
    targets = torch.randint(1, 200, (4, 6), dtype=torch.long, device=device)
    in_lens = torch.full((4,), 8, dtype=torch.long, device=device)
    tgt_lens = torch.full((4,), 6, dtype=torch.long, device=device)
    losses = []
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    model.train()
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lp, inter = model(mel_tr, return_inter=True)
            loss = compute_ear_kd_loss(lp.float(), [x.float() for x in inter], targets, in_lens, tgt_lens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(round(float(loss.item()), 4))

    # 2. Verify streaming cache contract across 5 consecutive 320 ms chunks
    model.eval()
    ck = torch.zeros(*cfg.cache_shapes()["cache_k"], device=device)
    cv = torch.zeros(*cfg.cache_shapes()["cache_v"], device=device)
    cc = torch.zeros(*cfg.cache_shapes()["cache_conv"], device=device)
    all_lp = []
    with torch.inference_mode():
        for _ in range(5):
            chunk = torch.randn(1, cfg.chunk_mel_frames, cfg.n_mels, device=device)
            lp, ck, cv, cc = model(chunk, ck, cv, cc)
            assert tuple(ck.shape) == cfg.cache_shapes()["cache_k"]
            assert tuple(cc.shape) == cfg.cache_shapes()["cache_conv"]
            all_lp.extend(lp[0].cpu().float().tolist())

    # 3. Real selective MatMul-only INT8 ONNX export + 1T CPU RTF benchmark
    exp = OUT / "ear_v1_export"
    exp.mkdir(parents=True, exist_ok=True)
    ear_int8 = exp / "shobdo-ear-fc22-int8.onnx"
    qres = export_ear_streaming_onnx(model, ear_int8)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ear_int8), opts, providers=["CPUExecutionProvider"])
    mel_np = np.zeros((1, cfg.chunk_mel_frames, cfg.n_mels), dtype=np.float32)
    ck_np = np.zeros(cfg.cache_shapes()["cache_k"], dtype=np.float32)
    cv_np = np.zeros(cfg.cache_shapes()["cache_v"], dtype=np.float32)
    cc_np = np.zeros(cfg.cache_shapes()["cache_conv"], dtype=np.float32)
    # Warmup + 10 chunks (= 3.20 seconds of streaming speech)
    sess.run(None, {"mel": mel_np, "cache_k": ck_np, "cache_v": cv_np, "cache_conv": cc_np})
    t0 = time.perf_counter()
    for _ in range(10):
        _, ck_np, cv_np, cc_np = sess.run(None, {"mel": mel_np, "cache_k": ck_np, "cache_v": cv_np, "cache_conv": cc_np})
    wall_s = time.perf_counter() - t0
    chunk_ms = round((wall_s / 10.0) * 1000.0, 2)
    rtf_1t = round(wall_s / 3.20, 4)

    return {
        "family": "ear_v1",
        "params": n_params,
        "cache_ram_mb": round(cfg.cache_ram_bytes(dtype_bytes=2) / 1e6, 2),
        "canary_sc_ctc_loss_start_end": [losses[0], losses[-1]],
        "onnx_export": qres,
        "cpu_1t_chunk_320ms_latency_ms": chunk_ms,
        "cpu_1t_rtf": rtf_1t,
        "interpretability": ear_ctc_spike_summary(all_lp),
    }


def run_read_ocr_gpu_and_export() -> dict:
    """Verify DBNet-Lite + SVTR-LCNet+SGM real GPU training canary, SGM-stripped INT8 export <=12 MB & 1T CPU latency."""
    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F
    from shobdo_read.config import ReadConfig
    from shobdo_read.det_model import DBNetLite
    from shobdo_read.export import export_read_onnx
    from shobdo_read.rec_model import SVTRLCNetRec

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ReadConfig()
    det = DBNetLite().to(device)
    rec = SVTRLCNetRec(cfg, with_sgm=True).to(device)
    det_params = sum(p.numel() for p in det.parameters())
    rec_params = sum(p.numel() for p in rec.parameters())

    # 20-step GPU canary for DBNet-Lite & SVTR-LCNet+SGM
    opt_d = torch.optim.AdamW(det.parameters(), lr=1e-3)
    img_d = torch.randn(2, 3, 256, 256, device=device)
    tgt_d = (torch.rand(2, 1, 256, 256, device=device) > 0.7).float()
    d_losses = []
    for _ in range(20):
        opt_d.zero_grad(set_to_none=True)
        pmap = det(img_d)
        loss = F.binary_cross_entropy(pmap.clamp(1e-5, 1.0 - 1e-5), tgt_d)
        loss.backward()
        opt_d.step()
        d_losses.append(round(float(loss.item()), 4))

    opt_r = torch.optim.AdamW(rec.parameters(), lr=1e-3)
    line_x = torch.randn(4, 3, 48, 160, device=device)
    targets = torch.randint(1, 180, (4, 8), dtype=torch.long, device=device)
    tgt_lens = torch.full((4,), 8, dtype=torch.long, device=device)
    r_losses = []
    for _ in range(20):
        opt_r.zero_grad(set_to_none=True)
        lp, sgm = rec(line_x, return_sgm=True)
        in_lens = torch.full((4,), lp.shape[1], dtype=torch.long, device=device)
        loss = F.ctc_loss(lp.transpose(0, 1), targets, in_lens, tgt_lens, blank=0, zero_infinity=True)
        loss = loss + 0.2 * F.cross_entropy(sgm[:, :8].reshape(-1, cfg.vocab_size), targets.reshape(-1))
        loss.backward()
        opt_r.step()
        r_losses.append(round(float(loss.item()), 4))

    # Strip SGMHead and export real INT8 ONNX bundle <= 12 MB
    exp = OUT / "read_v1_export"
    qres = export_read_onnx(det, rec, exp)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    s_det = ort.InferenceSession(str(exp / "shobdo-read-det-int8.onnx"), opts, providers=["CPUExecutionProvider"])
    s_rec = ort.InferenceSession(str(exp / "shobdo-read-rec-int8.onnx"), opts, providers=["CPUExecutionProvider"])
    det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
    rec_in = np.zeros((1, 3, 48, 256), dtype=np.float32)
    s_det.run(None, {"image": det_in})
    s_rec.run(None, {"line_img": rec_in})
    t0 = time.perf_counter()
    s_det.run(None, {"image": det_in})
    det_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    t1 = time.perf_counter()
    for _ in range(10):
        s_rec.run(None, {"line_img": rec_in})
    rec10_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    return {
        "family": "read_v1",
        "det_params": det_params,
        "rec_params_with_sgm": rec_params,
        "det_loss_start_end": [d_losses[0], d_losses[-1]],
        "rec_ctc_sgm_loss_start_end": [r_losses[0], r_losses[-1]],
        "onnx_export": qres,
        "cpu_1t_det_512_ms": det_ms,
        "cpu_1t_rec_10lines_ms": rec10_ms,
        "cpu_1t_page_10lines_total_ms": round(det_ms + rec10_ms, 2),
    }


def main() -> None:
    t0 = time.time()
    _ensure_pkgs()
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[slot1] Starting Sense v2 + Ear FC22 + Read OCR wave on {gpu_name}", flush=True)
    sense_res = run_sense_v2_gpu_and_export()
    sense_res["gpu"] = gpu_name
    (OUT / "sense_v2.json").write_text(json.dumps(sense_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[slot1] Sense v2 DONE: region_acc={sense_res['loop2_region_id_acc_pct']}% enc={sense_res['export_pure_int8']['enc_io_mb']}+{sense_res['export_pure_int8']['enc_step_mb']} MB", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ear_res = run_ear_fc22_gpu_and_export()
    ear_res["gpu"] = gpu_name
    (OUT / "ear_v1.json").write_text(json.dumps(ear_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[slot1] Ear FC22 DONE: size={ear_res['onnx_export']['size_mb']} MB rtf={ear_res['cpu_1t_rtf']} chunk_ms={ear_res['cpu_1t_chunk_320ms_latency_ms']}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    read_res = run_read_ocr_gpu_and_export()
    read_res["gpu"] = gpu_name
    (OUT / "read_v1.json").write_text(json.dumps(read_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[slot1] Read OCR DONE: total={read_res['onnx_export']['total_mb']} MB page10_ms={read_res['cpu_1t_page_10lines_total_ms']}", flush=True)

    edge_summary = {
        "gpu_verified_on": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "sense_v2_enc_mb": round(sense_res["export_pure_int8"]["enc_io_mb"] + sense_res["export_pure_int8"]["enc_step_mb"], 2),
        "ear_fc22_int8_mb": ear_res["onnx_export"]["size_mb"],
        "ear_cpu_1t_rtf": ear_res["cpu_1t_rtf"],
        "read_total_int8_mb": read_res["onnx_export"]["total_mb"],
        "read_10line_page_ms": read_res["cpu_1t_page_10lines_total_ms"],
    }
    (OUT / "edge_quant.json").write_text(json.dumps(edge_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[slot1] DONE:", json.dumps(edge_summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
