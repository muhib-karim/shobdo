"""Colab Wave A (Slot 1): Real HarfBuzz/OFL + BN-HTRd + Synthetic Shobdo Read (DBNet-Lite + SVTR-LCNet+SGM) OCR Training & Tesseract Benchmark."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time

REPO = Path("/content/shobdo/repo")
WORK = Path("/content/shobdo/read_v1_work")
OUT = Path("/content/shobdo/out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_env() -> bool:
    print("[wave-a-read] Installing HarfBuzz/RAQM, Bengali fonts, Tesseract ben, and Python deps...", flush=True)
    subprocess.run(
        ["apt-get", "update", "-qq"],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["apt-get", "install", "-y", "-qq", "libraqm-dev", "libharfbuzz-dev", "fonts-noto-core", "fonts-lohit-beng-bengali", "tesseract-ocr", "tesseract-ocr-ben"],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    pkgs = ["onnx", "onnxruntime", "huggingface_hub", "Pillow", "pyarrow"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])
    has_tess = subprocess.run(["which", "tesseract"], capture_output=True).returncode == 0
    return has_tess


def _load_clean_bangla_sentences() -> tuple[list[str], list[str]]:
    """Load clean train/test Bangla text pools from registered BanglaTLit + Vashantor (zero overlap)."""
    from huggingface_hub import snapshot_download
    from shobdo_read.vocab import normalize_ocr_nfc

    tlit_dir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(WORK / "tlit")))
    vash_dir = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(WORK / "vash")))

    tr_s, te_s = [], []
    with (tlit_dir / "BanglaTLit_train.csv").open(encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            t = normalize_ocr_nfc(row.get("text_bengali", ""))
            if 6 <= len(t) <= 68:
                tr_s.append(t)
    with (tlit_dir / "BanglaTLiT_test.csv").open(encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            t = normalize_ocr_nfc(row.get("text_bengali", ""))
            if 6 <= len(t) <= 68:
                te_s.append(t)
    for sp, dst in (("train", tr_s), ("test", te_s)):
        for l in (vash_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            t = normalize_ocr_nfc(r.get("standard_bangla", ""))
            if 6 <= len(t) <= 68:
                dst.append(t)

    te_set = set(te_s)
    tr_clean = list(dict.fromkeys(s for s in tr_s if s not in te_set))
    te_clean = list(dict.fromkeys(te_s))
    return tr_clean[:60000], te_clean[:2000]


def _load_real_ocr_datasets() -> dict:
    """Load CC-BY-4.0 bengali-ocr-synthetic + Reza2kn BN-HTRd handwritten + Bongabdo splits."""
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    import pyarrow.parquet as pq
    from shobdo_read.vocab import normalize_ocr_nfc

    def _decode_img(cell):
        if isinstance(cell, dict) and cell.get("bytes"):
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if isinstance(cell, (bytes, bytearray)):
            return Image.open(io.BytesIO(cell)).convert("RGB")
        return None

    # 1. rifathridoy/bengali-ocr-synthetic (CC-BY-4.0: 27,007 train / 2,993 test)
    print("[wave-a-read] Downloading rifathridoy/bengali-ocr-synthetic (CC-BY-4.0)...", flush=True)
    syn_tr_p = Path(hf_hub_download("rifathridoy/bengali-ocr-synthetic", "data/train-00000-of-00001.parquet", repo_type="dataset"))
    syn_te_p = Path(hf_hub_download("rifathridoy/bengali-ocr-synthetic", "data/test-00000-of-00001.parquet", repo_type="dataset"))

    def _read_syn(p: Path, limit: int) -> list[tuple]:
        out = []
        tbl = pq.read_table(p, columns=["image", "text"])
        for img_c, txt in zip(tbl.column("image").to_pylist(), tbl.column("text").to_pylist()):
            t = normalize_ocr_nfc(str(txt or ""))
            if not (2 <= len(t) <= 80):
                continue
            im = _decode_img(img_c)
            if im is not None and im.width >= 16 and im.height >= 12:
                out.append((im, t))
            if len(out) >= limit:
                break
        return out

    syn_train = _read_syn(syn_tr_p, 16000)
    syn_test = _read_syn(syn_te_p, 600)
    print(f"[wave-a-read] bengali-ocr-synthetic loaded: train={len(syn_train)} test={len(syn_test)}", flush=True)

    # 2. Reza2kn/bangla-ocr-double-benchmark (CC-BY-4.0: full multi-line handwritten BN-HTRd + Bongabdo pages)
    # Segment crisp single-line crops via horizontal ink projection when line count matches ground-truth lines!
    import numpy as np
    print("[wave-a-read] Streaming Reza2kn/bangla-ocr-double-benchmark (extracting real BN-HTRd handwritten + Bongabdo lines)...", flush=True)
    api = HfApi()
    repo_files = sorted(f for f in api.list_repo_files("Reza2kn/bangla-ocr-double-benchmark", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    htrd_files = [f for f in repo_files if "bn_htrd-" in f][:12]
    bong_files = [f for f in repo_files if "bongabdo-" in f][:6]

    def _segment_page_lines(img, raw_label: str, raw_tf: str = "") -> list[tuple]:
        from PIL import Image
        lines_txt = [normalize_ocr_nfc(ln) for ln in str(raw_label or "").splitlines() if normalize_ocr_nfc(ln)]
        if not (2 <= len(lines_txt) <= 32):
            return []
        work = img.convert("RGB")
        # Undo documented benchmark page rotation + dark border crop before projection!
        try:
            tf = json.loads(raw_tf) if isinstance(raw_tf, str) and raw_tf.startswith("{") else (raw_tf if isinstance(raw_tf, dict) else {})
            ang = float(tf.get("angle_degrees", 0.0))
            bpx = max(0, int(tf.get("border_px", 0)))
            if abs(ang) > 0.05:
                bg = tuple(int(v) for v in np.median(np.asarray(work)[0], axis=0))
                work = work.rotate(-ang, resample=Image.BILINEAR, expand=False, fillcolor=bg)
            if bpx > 0 and work.width > 2 * bpx + 40 and work.height > 2 * bpx + 40:
                work = work.crop((bpx, bpx, work.width - bpx, work.height - bpx))
        except Exception:
            pass
        gray = np.asarray(work.convert("L"), dtype=np.float32)
        bg_med = float(np.percentile(gray, 88))
        ink_thr = bg_med - max(18.0, (bg_med - float(np.percentile(gray, 5))) * 0.35)
        ink = (gray < ink_thr).mean(axis=1)
        # Smooth horizontal projection with a 7-px box filter to suppress noise while preserving inter-line valleys
        kern = np.ones(7, dtype=np.float32) / 7.0
        smooth = np.convolve(ink, kern, mode="same")
        nz = np.where(smooth > 0.006)[0]
        if len(nz) < 20:
            return []
        top_y, bot_y = max(0, int(nz[0]) - 6), min(work.height, int(nz[-1]) + 6)
        n_lines = len(lines_txt)
        # Try exact projection spans first; fall back to valley-guided N-line slicing around uniform cuts
        spans = []
        for thr_frac in (0.008, 0.012, 0.018, 0.025):
            active = smooth > thr_frac
            cand, in_s, y0 = [], False, 0
            for y, flag in enumerate(active):
                if flag and not in_s:
                    in_s, y0 = True, y
                elif not flag and in_s:
                    if y - y0 >= 12:
                        cand.append((max(0, y0 - 5), min(work.height, y + 5)))
                    in_s = False
            if in_s and work.height - y0 >= 12:
                cand.append((max(0, y0 - 5), work.height))
            if len(cand) == n_lines:
                spans = cand
                break
        if not spans:
            step = (bot_y - top_y) / float(n_lines)
            if step < 18.0:
                return []
            cuts = [top_y]
            for i in range(1, n_lines):
                est = int(round(top_y + i * step))
                lo = max(cuts[-1] + 10, int(est - 0.32 * step))
                hi = min(bot_y - 10, int(est + 0.32 * step))
                cut = lo + int(np.argmin(smooth[lo : hi + 1])) if hi > lo else est
                cuts.append(cut)
            cuts.append(bot_y)
            spans = [(max(0, cuts[i] - 4), min(work.height, cuts[i + 1] + 4)) for i in range(n_lines)]
        out = []
        for (sy0, sy1), txt in zip(spans, lines_txt):
            if 3 <= len(txt) <= 95 and (sy1 - sy0) >= 14:
                # Tight horizontal trim on ink so line width matches natural aspect ratio
                sub_ink = (gray[sy0:sy1] < ink_thr).mean(axis=0)
                xnz = np.where(sub_ink > 0.01)[0]
                x0 = max(0, int(xnz[0]) - 10) if len(xnz) else 0
                x1 = min(work.width, int(xnz[-1]) + 10) if len(xnz) else work.width
                crop = work.crop((x0, sy0, x1, sy1))
                if crop.width >= 24 and crop.height >= 14:
                    out.append((crop, txt))
        return out

    def _read_double(files: list[str], cap: int) -> tuple[list[tuple], list[tuple], list[tuple]]:
        import pyarrow as pa
        tr, va, te = [], [], []
        tot = 0
        for rel in files:
            if tot >= cap:
                break
            lp = Path(hf_hub_download("Reza2kn/bangla-ocr-double-benchmark", rel, repo_type="dataset"))
            tbl = pq.read_table(lp, columns=["image", "label", "source_id", "transform"])
            for img_c, lbl, sid, tf_raw in zip(
                tbl.column("image").to_pylist(),
                tbl.column("label").to_pylist(),
                tbl.column("source_id").to_pylist(),
                tbl.column("transform").to_pylist(),
            ):
                im = _decode_img(img_c)
                if im is None or im.width < 32 or im.height < 24:
                    continue
                pairs = _segment_page_lines(im, lbl, tf_raw)
                if not pairs:
                    continue
                b = int(hashlib.sha256(str(sid or lbl[:32]).encode()).hexdigest()[:8], 16) % 100
                dst = te if b < 15 else (va if b < 25 else tr)
                dst.extend(pairs)
                tot += len(pairs)
                if tot >= cap:
                    break
            del tbl
            pa.default_memory_pool().release_unused()
        return tr, va, te

    htrd_tr, htrd_va, htrd_te = _read_double(htrd_files, 3200)
    bong_tr, bong_va, bong_te = _read_double(bong_files, 2400)
    print(f"[wave-a-read] BN-HTRd lines: tr={len(htrd_tr)} va={len(htrd_va)} te={len(htrd_te)} | Bongabdo lines: tr={len(bong_tr)} te={len(bong_te)}", flush=True)
    return {
        "syn_train": syn_train, "syn_test": syn_test,
        "htrd_train": htrd_tr, "htrd_val": htrd_va, "htrd_test": htrd_te,
        "bong_train": bong_tr, "bong_val": bong_va, "bong_test": bong_te,
    }


def _eval_onnx_rec(onnx_path: Path, samples: list[tuple], max_w: int = 512) -> dict:
    """Evaluate exported INT8 ONNX recognizer with 1-thread CPU ORT."""
    import numpy as np
    import onnxruntime as ort
    from shobdo_read.train_rec import cer_edit_distance
    from shobdo_read.vocab import ctc_decode_with_conf, normalize_ocr_nfc

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    tot_err = tot_chars = exact = 0
    wall_s = 0.0
    examples = []
    for img, ref in samples:
        im = img.convert("RGB")
        w = max(16, min(max_w, int(round(im.width * (48.0 / max(im.height, 1))))))
        w = ((w + 3) // 4) * 4
        arr = (np.asarray(im.resize((w, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5
        x = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)
        t0 = time.perf_counter()
        lp = sess.run(None, {"line_img": x})[0][0]
        wall_s += time.perf_counter() - t0
        ids = lp.argmax(axis=-1).tolist()
        probs = np.exp(lp.max(axis=-1)).tolist()
        hyp, conf = ctc_decode_with_conf(list(zip(ids, probs)))
        e, n = cer_edit_distance(ref, hyp)
        tot_err += e
        tot_chars += max(n, 1)
        if normalize_ocr_nfc(ref) == normalize_ocr_nfc(hyp):
            exact += 1
        if len(examples) < 6:
            examples.append({"ref": normalize_ocr_nfc(ref), "hyp": hyp, "conf": conf})
    return {
        "n": len(samples),
        "cer_pct": round(100.0 * tot_err / max(tot_chars, 1), 2),
        "exact_pct": round(100.0 * exact / max(len(samples), 1), 2),
        "ms_per_line_1t": round(1000.0 * wall_s / max(len(samples), 1), 2),
        "examples": examples,
    }


def _eval_tesseract_baseline(samples: list[tuple]) -> dict:
    """Run Tesseract 5 Bengali (--psm 7) baseline on the exact same held-out lines (Dumb-90% gate)."""
    from shobdo_read.train_rec import cer_edit_distance
    from shobdo_read.vocab import normalize_ocr_nfc

    tot_err = tot_chars = exact = 0
    wall_s = 0.0
    tmp_p = WORK / "_tess_line.png"
    for img, ref in samples:
        img.convert("RGB").save(tmp_p)
        t0 = time.perf_counter()
        res = subprocess.run(["tesseract", str(tmp_p), "stdout", "-l", "ben", "--psm", "7"], capture_output=True, text=True)
        wall_s += time.perf_counter() - t0
        hyp = normalize_ocr_nfc(res.stdout.strip().replace("\n", " "))
        e, n = cer_edit_distance(ref, hyp)
        tot_err += e
        tot_chars += max(n, 1)
        if normalize_ocr_nfc(ref) == hyp:
            exact += 1
    tmp_p.unlink(missing_ok=True)
    return {
        "n": len(samples),
        "cer_pct": round(100.0 * tot_err / max(tot_chars, 1), 2),
        "exact_pct": round(100.0 * exact / max(len(samples), 1), 2),
        "ms_per_line": round(1000.0 * wall_s / max(len(samples), 1), 2),
    }


def main() -> None:
    t0 = time.time()
    has_tess = _ensure_env()
    import numpy as np
    import onnxruntime as ort
    import torch
    from shobdo_read.export import export_read_onnx
    from shobdo_read.synth import assert_raqm_available, fetch_ofl_bengali_fonts, render_bangla_line_pil
    from shobdo_read.train_det import train_dbnet_on_synth
    from shobdo_read.train_rec import evaluate_rec_samples, train_svtr_recognizer
    from shobdo_read.vocab import READ_SYMBOLS

    assert_raqm_available()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[wave-a-read] Starting REAL Shobdo Read OCR campaign on {gpu_name} (RAQM=OK, tesseract={has_tess})", flush=True)

    fonts = fetch_ofl_bengali_fonts(WORK / "ofl_fonts")
    if not fonts:
        raise RuntimeError("No SIL OFL Bengali fonts available after download/system search")
    print(f"[wave-a-read] Loaded {len(fonts)} verified Bengali fonts: {[f.name for f in fonts[:8]]}", flush=True)

    tr_texts, te_texts = _load_clean_bangla_sentences()
    ds = _load_real_ocr_datasets()

    # Build held-out UI screenshot (clean, augment=False) & degraded Printed (augment=True) evaluation splits
    eval_rng = random.Random(20261206)
    ui_test = [render_bangla_line_pil(te_texts[i], fonts[i % len(fonts)], eval_rng, target_h=48, max_w=480, augment=False) for i in range(400)]
    print_test = [render_bangla_line_pil(te_texts[400 + i], fonts[i % len(fonts)], eval_rng, target_h=48, max_w=480, augment=True) for i in range(400)]

    # 1. Train DBNet-Lite multi-line Bengali detector
    is_fast = ("A100" in gpu_name) or ("L4" in gpu_name)
    det_steps = 1500 if is_fast else 900
    det_model, det_info = train_dbnet_on_synth(tr_texts, fonts, WORK / "det_run", steps=det_steps, batch_size=8, size=512, lr=1.5e-3, max_minutes=35.0)

    # 2. Train SVTR-LCNet + SGM recognizer on live 10-font HarfBuzz + bengali-ocr-synthetic + BN-HTRd + Bongabdo
    rec_train_pool = ds["syn_train"] + ds["htrd_train"] * 3 + ds["bong_train"] * 2
    rec_val_pool = ui_test[:80] + print_test[:80] + ds["htrd_val"][:80]
    rec_steps = 10000 if is_fast else 6500
    rec_model, rec_info = train_svtr_recognizer(
        rec_train_pool, rec_val_pool, WORK / "rec_run",
        synth_texts=tr_texts, fonts=fonts, steps=rec_steps, batch_size=32, lr=1.5e-3, max_w=480, max_minutes=95.0,
    )

    # 3. Export SGM-stripped universal INT8 ONNX bundle (<= 12 MB, 0 ConvInteger, 0 SGM)
    exp_dir = OUT / "read_v1_models"
    qres = export_read_onnx(det_model, rec_model, exp_dir)
    det_onnx = exp_dir / "shobdo-read-det-int8.onnx"
    rec_onnx = exp_dir / "shobdo-read-rec-int8.onnx"

    # Measure 1T CPU detector + 10-line page latency
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    s_det = ort.InferenceSession(str(det_onnx), opts, providers=["CPUExecutionProvider"])
    det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
    s_det.run(None, {"image": det_in})
    t_d0 = time.perf_counter()
    s_det.run(None, {"image": det_in})
    det_ms = round((time.perf_counter() - t_d0) * 1000.0, 2)

    # 4. Evaluate FP32 PyTorch AND Exported INT8 ONNX on all 4 held-out benchmarks + Tesseract baseline!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec_model_gpu = rec_model.to(dev).eval()
    eval_sets = {
        "ui_screenshots": ui_test[:300],
        "printed_multifont": print_test[:300],
        "bengali_ocr_synthetic_test": ds["syn_test"][:400],
        "bn_htrd_handwritten": ds["htrd_test"][:400],
        "bongabdo_heldout": ds["bong_test"][:300],
    }
    bench_fp32, bench_int8, bench_tess = {}, {}, {}
    for name, items in eval_sets.items():
        if not items:
            continue
        bench_fp32[name] = evaluate_rec_samples(rec_model_gpu, items, dev, max_w=480)
        bench_int8[name] = _eval_onnx_rec(rec_onnx, items, max_w=480)
        if has_tess and name in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten"):
            bench_tess[name] = _eval_tesseract_baseline(items[:150])
        print(f"[wave-a-read] EVAL {name}: FP32={bench_fp32[name]['cer_pct']}% INT8={bench_int8[name]['cer_pct']}% tess={bench_tess.get(name, {}).get('cer_pct', 'n/a')}%", flush=True)

    rec10_ms = round(10.0 * bench_int8["printed_multifont"]["ms_per_line_1t"], 2)
    meta = {
        "model": "shobdo-read",
        "version": "1.0",
        "det_file": det_onnx.name,
        "rec_file": rec_onnx.name,
        "vocab_size": len(READ_SYMBOLS),
        "symbols": list(READ_SYMBOLS),
        "det_bytes": qres["det_bytes"],
        "rec_bytes": qres["rec_bytes"],
        "total_mb": qres["total_mb"],
    }
    (exp_dir / "shobdo-read-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    bundle_p = OUT / "read_v1_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for p in sorted(exp_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(exp_dir)))

    payload = {
        "family": "read_v1",
        "training_mode": "full_harfbuzz_and_real_ocr",
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "fonts_used": [f.name for f in fonts],
        "det_params": det_info["det_params"],
        "rec_params_with_sgm": rec_info["rec_params"],
        "det_training": det_info,
        "rec_training": rec_info,
        "det_loss_start_end": det_info["loss_start_end"],
        "rec_ctc_sgm_loss_start_end": rec_info["loss_start_end"],
        "onnx_export": qres,
        "cpu_1t_det_512_ms": det_ms,
        "cpu_1t_rec_10lines_ms": rec10_ms,
        "cpu_1t_page_10lines_total_ms": round(det_ms + rec10_ms, 2),
        "benchmarks_fp32": bench_fp32,
        "benchmarks_int8": bench_int8,
        "tesseract_ben_baseline": bench_tess,
        "delta_cer_int8_vs_fp32_printed": round(bench_int8["printed_multifont"]["cer_pct"] - bench_fp32["printed_multifont"]["cer_pct"], 2),
    }
    (OUT / "read_v1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    htrd_cer = bench_int8.get("bn_htrd_handwritten", {}).get("cer_pct", "n/a")
    syn_cer = bench_int8.get("bengali_ocr_synthetic_test", {}).get("cer_pct", "n/a")
    print(f"[wave-a-read] DONE in {payload['elapsed_s']}s | total={qres['total_mb']} MB | UI CER={bench_int8['ui_screenshots']['cer_pct']}% | Printed CER={bench_int8['printed_multifont']['cer_pct']}% | SynTest CER={syn_cer}% | BN-HTRd CER={htrd_cer}%", flush=True)


if __name__ == "__main__":
    main()
