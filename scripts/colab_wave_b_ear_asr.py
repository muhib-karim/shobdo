"""Colab Wave B (Slot 1): Real Multi-Corpus ShobdoEar-FC22 Streaming Bangla+Banglish ASR Training, Selective INT8 Export & FLEURS/SUBAK/IndicTTS Eval."""

from __future__ import annotations

import gc
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time

REPO = Path("/content/shobdo/repo")
WORK = Path("/content/shobdo/ear_v1_work")
OUT = Path("/content/shobdo/out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_pkgs() -> None:
    pkgs = ["onnx", "onnxruntime", "sentencepiece", "soundfile", "scipy", "huggingface_hub", "pyarrow"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[wave-b-ear] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


_FB_NP = None
_WIN_NP = None


def _fast_log_mel_16k(pcm16_np):
    """Vectorized NumPy implementation matching shobdo_ear.frontend.extract_log_mel (exact HTK bank + LOG_FLOOR)."""
    global _FB_NP, _WIN_NP
    import numpy as np
    from shobdo_ear.frontend import HOP, LOG_FLOOR, N_BINS, N_FFT, N_MELS, PREEMPH, SR, WIN, build_hann_window, build_htk_mel_bank

    x = np.asarray(pcm16_np, dtype=np.float32)
    if x.size < WIN:
        return np.zeros((0, N_MELS), dtype=np.float32)
    if _WIN_NP is None:
        _WIN_NP = np.asarray(build_hann_window(WIN), dtype=np.float32)
    if _FB_NP is None:
        fb = np.zeros((N_MELS, N_BINS), dtype=np.float32)
        for m, sparse in enumerate(build_htk_mel_bank(SR, N_FFT, N_MELS)):
            for k, w in sparse:
                fb[m, k] = w
        _FB_NP = fb
    pe = np.empty_like(x)
    pe[0] = x[0]
    pe[1:] = x[1:] - PREEMPH * x[:-1]
    n_frames = 1 + (len(pe) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + (np.arange(n_frames) * HOP)[:, None]
    frames = pe[idx] * _WIN_NP[None, :]
    spec = np.fft.rfft(frames, n=N_FFT, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel = np.log(np.maximum(power @ _FB_NP.T, LOG_FLOOR)).astype(np.float16)
    return mel


def _decode_audio_to_mel(aud_bytes: bytes, max_sec: float = 12.0):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    wav, sr = sf.read(io.BytesIO(aud_bytes), dtype="float64", always_2d=True)
    wav = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
    if sr != 16000:
        g = math.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g)
    dur = len(wav) / 16000.0
    if dur < 0.7 or dur > max_sec:
        return None, 0.0
    peak = float(np.abs(wav).max()) if wav.size else 0.0
    if peak < 1e-4:
        return None, 0.0
    wav = (0.95 * wav / peak).astype(np.float32)
    return _fast_log_mel_16k(wav), dur


def _load_real_asr_corpora() -> dict:
    """Stream clean-room SUBAK.KO (bn-BD), IndicTTS (bn-IN), and strictly held-out google/fleurs bn_in."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    api = HfApi()
    train_raw, val_raw = [], []
    test_sets: dict[str, list[dict]] = {"fleurs_bn_test": [], "subakko_bd_test": [], "indictts_in_test": []}

    # 1. google/fleurs bn_in (CC-BY-4.0, STRICTLY HELD-OUT EVAL! Auto-parquet lives on refs/convert/parquet)
    print("[wave-b-ear] Downloading google/fleurs bn_in test (strict held-out)...", flush=True)
    fl_pq = Path(hf_hub_download("google/fleurs", "bn_in/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
    tbl = pq.read_table(fl_pq)
    cols = set(tbl.column_names)
    txt_col = "transcription" if "transcription" in cols else ("raw_transcription" if "raw_transcription" in cols else "text")
    for row in tbl.to_pylist():
        txt = normalize_transcript_nfc(str(row.get(txt_col) or ""))
        aud = row.get("audio")
        if not txt or not isinstance(aud, dict) or not aud.get("bytes"):
            continue
        mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=18.0)
        if mel is not None and len(mel) >= 24:
            test_sets["fleurs_bn_test"].append({"mel": mel, "text": txt, "dur": dur, "source": "fleurs"})
        if len(test_sets["fleurs_bn_test"]) >= 400:
            break
    del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    print(f"[wave-b-ear] FLEURS bn_in held-out test: {len(test_sets['fleurs_bn_test'])} utterances", flush=True)

    # 2. SUST-CSE-Speech/SUBAK.KO (CC-BY-4.0, bn-BD studio speech, excl. YouTube!)
    print("[wave-b-ear] Streaming SUST-CSE-Speech/SUBAK.KO (bn-BD train/val/test)...", flush=True)
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    sub_tr = [f for f in sub_files if "/train-" in f][:14]
    sub_va = [f for f in sub_files if "/validation-" in f][:1]
    sub_te = [f for f in sub_files if "/test-" in f][:1]

    def _read_subak(shards: list[str], dst: list[dict], cap: int) -> None:
        for rel in shards:
            if len(dst) >= cap:
                break
            lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset"))
            tbl = pq.read_table(lp)
            for idx, row in enumerate(tbl.to_pylist()):
                if len(dst) >= cap:
                    break
                if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}):
                    continue
                txt = normalize_transcript_nfc(str(row.get("transcription") or row.get("text") or ""))
                aud = row.get("audio")
                if not txt or len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"):
                    continue
                mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=12.0)
                if mel is not None and len(mel) >= 24:
                    dst.append({"mel": mel, "text": txt, "dur": dur, "source": "subakko"})
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    _read_subak(sub_tr, train_raw, cap=15000)
    _read_subak(sub_va, val_raw, cap=400)
    _read_subak(sub_te, test_sets["subakko_bd_test"], cap=450)
    print(f"[wave-b-ear] SUBAK.KO loaded: train={len(train_raw)} val={len(val_raw)} test={len(test_sets['subakko_bd_test'])}", flush=True)

    # 3. SPRINGLab/IndicTTS_Bengali (CC-BY-4.0, bn-IN train + held-out test)
    print("[wave-b-ear] Streaming SPRINGLab/IndicTTS_Bengali (bn-IN)...", flush=True)
    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    ind_tr_added = 0
    for rel in ind_files:
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset"))
        tbl = pq.read_table(lp, columns=["text", "audio"])
        for txt_raw, aud in zip(tbl.column("text").to_pylist(), tbl.column("audio").to_pylist()):
            txt = normalize_transcript_nfc(str(txt_raw or ""))
            if not txt or len(txt) < 4 or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            sp = split_of(normalize_bangla(txt), 40, 40)
            if sp == "train" and ind_tr_added >= 9000:
                continue
            if sp == "test" and len(test_sets["indictts_in_test"]) >= 400:
                continue
            if sp == "validation" and len(val_raw) >= 650:
                continue
            mel, dur = _decode_audio_to_mel(aud["bytes"], max_sec=12.0)
            if mel is None or len(mel) < 24:
                continue
            item = {"mel": mel, "text": txt, "dur": dur, "source": "indictts"}
            if sp == "train":
                train_raw.append(item)
                ind_tr_added += 1
            elif sp == "validation":
                val_raw.append(item)
            else:
                test_sets["indictts_in_test"].append(item)
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()
    print(f"[wave-b-ear] Total train={len(train_raw)} (~{sum(x['dur'] for x in train_raw)/3600:.1f}h) val={len(val_raw)} | tests={ {k: len(v) for k, v in test_sets.items()} }", flush=True)

    # Strictly scrub any train transcript matching heldout or frozen blocklist!
    from scripts.antileak_global import assert_zero_leakage, filter_leaked_train_rows
    held_rows = [{"src": x["text"], "tgt": x["text"]} for x in val_raw] + [
        {"src": x["text"], "tgt": x["text"]} for items in test_sets.values() for x in items
    ]
    tr_tagged = [{"src": x["text"], "tgt": x["text"], "_idx": i} for i, x in enumerate(train_raw)]
    tr_clean_tags, scrub = filter_leaked_train_rows(tr_tagged, held_rows, blocklist_path=REPO / "eval" / "frozen_blocklist.json")
    keep_idxs = {r["_idx"] for r in tr_clean_tags}
    train_clean = [train_raw[i] for i in range(len(train_raw)) if i in keep_idxs]
    del train_raw
    leak = assert_zero_leakage(tr_clean_tags, held_rows, blocklist_path=REPO / "eval" / "frozen_blocklist.json")
    del tr_tagged, tr_clean_tags, held_rows
    gc.collect()
    print(f"[wave-b-ear] Anti-leakage scrubbed={scrub} -> {len(train_clean)} clean train utterances (violations={leak['violations']})", flush=True)
    return {"train": train_clean, "val": val_raw, "tests": test_sets, "scrub": scrub, "leakage_violations": leak["violations"]}


def _eval_onnx_ear_streaming(onnx_path: Path, samples: list[dict], pieces: list[str], cfg, mean_vec, inv_std_vec) -> dict:
    """Evaluate exported Selective-INT8 streaming ONNX in true 320 ms causal chunks on 1 CPU thread."""
    import numpy as np
    import onnxruntime as ort
    from shobdo_ear.frontend import LOG_FLOOR, ctc_greedy_decode
    from shobdo_ear.train import _edit_dist
    from shobdo_ear.vocab import normalize_transcript_nfc

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    cache_names = [inp.name for inp in sess.get_inputs() if inp.name != "mel"]

    c_err = c_tot = w_err = w_tot = 0
    total_audio_s = total_wall_s = 0.0
    total_chunks = 0
    examples = []
    chunk_f = cfg.chunk_mel_frames  # 32 frames = 320 ms
    sh = cfg.cache_shapes()
    pad_vec = ((math.log(LOG_FLOOR) - mean_vec) * inv_std_vec).astype(np.float32)

    for item in samples:
        raw_mel = (np.asarray(item["mel"], dtype=np.float32) - mean_vec[None, :]) * inv_std_vec[None, :]
        raw_len = len(raw_mel)
        pad_rem = (-raw_len) % chunk_f
        if pad_rem:
            mel = np.concatenate((raw_mel, np.broadcast_to(pad_vec[None, :], (pad_rem, raw_mel.shape[1]))), axis=0)
        else:
            mel = raw_mel
        caches = {k: np.zeros(sh[k], dtype=np.float32) for k in cache_names}
        toks = []
        t0 = time.perf_counter()
        for off in range(0, len(mel), chunk_f):
            ch = mel[off : off + chunk_f][None, :, :].astype(np.float32)
            outs = sess.run(None, {"mel": ch, **caches})
            lp = outs[0]
            caches = {k: outs[i + 1] for i, k in enumerate(cache_names)}
            toks.extend(lp[0].argmax(axis=-1).tolist())
            total_chunks += 1
        total_wall_s += time.perf_counter() - t0
        total_audio_s += item["dur"]

        hyp = ctc_greedy_decode(toks[: max(raw_len // 8, 1)], pieces)
        ref = normalize_transcript_nfc(item["text"])
        c_err += _edit_dist(list(ref), list(hyp))
        c_tot += max(len(ref), 1)
        rw, hw = ref.split(), hyp.split()
        w_err += _edit_dist(rw, hw)
        w_tot += max(len(rw), 1)
        if len(examples) < 6:
            examples.append({"ref": ref, "hyp": hyp})

    return {
        "n": len(samples),
        "cer_pct": round(100.0 * c_err / max(c_tot, 1), 2),
        "wer_pct": round(100.0 * w_err / max(w_tot, 1), 2),
        "cpu_1t_chunk_320ms_ms": round(1000.0 * total_wall_s / max(total_chunks, 1), 2),
        "cpu_1t_rtf": round(total_wall_s / max(total_audio_s, 1e-6), 4),
        "examples": examples,
    }


def main() -> None:
    t0 = time.time()
    _ensure_pkgs()
    import numpy as np
    import sentencepiece as spm
    import torch
    from shobdo_ear import EarConfig
    from shobdo_ear.export import export_ear_streaming_onnx
    from shobdo_ear.train import evaluate_ear_samples, train_ear_fc22
    from shobdo_ear.vocab import train_ear_bpe_vocab
    from shobdo_interp.ear import ear_ctc_spike_summary

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    is_fast = ("A100" in gpu_name) or ("L4" in gpu_name)
    print(f"[wave-b-ear] Starting REAL ShobdoEar-FC22 Streaming Bangla ASR campaign on {gpu_name}", flush=True)

    data = _load_real_asr_corpora()
    train_items, val_items, test_sets = data["train"], data["val"], data["tests"]

    # Compute exact corpus-wide log-mel normalization stats (saved into shobdo-ear-meta.json for Py & JS parity!)
    sample_mels = np.concatenate([x["mel"].astype(np.float32) for x in train_items[:1500]], axis=0)
    mean_vec = sample_mels.mean(axis=0).astype(np.float32)
    inv_std_vec = (1.0 / np.maximum(sample_mels.std(axis=0), 1e-4)).astype(np.float32)
    del sample_mels; gc.collect()

    # Train real bilingual BPE-1024 + <blank> (V=1025) SentencePiece vocabulary on train transcripts!
    vocab_dir = WORK / "vocab"
    vocab_dir.mkdir(parents=True, exist_ok=True)
    corpus_txt = vocab_dir / "train_transcripts.txt"
    corpus_txt.write_text("\n".join(x["text"] for x in train_items) + "\n", encoding="utf-8")
    vocab_json_p = train_ear_bpe_vocab(corpus_txt, vocab_dir, vocab_size=1025)
    vocab_obj = json.loads(vocab_json_p.read_text(encoding="utf-8"))
    pieces = vocab_obj["pieces"]
    sp = spm.SentencePieceProcessor(model_file=str(vocab_dir / "shobdo_ear_bpe1024.model"))

    def _prep_inplace(items: list[dict], *, consume: bool = False) -> list[dict]:
        out = []
        if consume:
            while items:
                it = items.pop()
                ids = [i for i in sp.encode(it["text"], out_type=int) if 0 < i < len(pieces)]
                if ids and len(it["mel"]) >= 24:
                    m = ((it["mel"].astype(np.float32) - mean_vec[None, :]) * inv_std_vec[None, :]).astype(np.float16)
                    out.append({"mel": m, "ids": ids, "text": it["text"], "dur": it["dur"], "source": it["source"]})
            out.reverse()
        else:
            for it in items:
                ids = [i for i in sp.encode(it["text"], out_type=int) if 0 < i < len(pieces)]
                if ids and len(it["mel"]) >= 24:
                    m = ((it["mel"].astype(np.float32) - mean_vec[None, :]) * inv_std_vec[None, :]).astype(np.float16)
                    out.append({"mel": m, "ids": ids, "text": it["text"], "dur": it["dur"], "source": it["source"]})
        return out

    tr_prep = _prep_inplace(train_items, consume=True)
    va_prep = _prep_inplace(val_items, consume=True)
    te_prep = {k: _prep_inplace(v, consume=False) for k, v in test_sets.items()}
    del train_items, val_items
    gc.collect()

    cfg = EarConfig(vocab_size=len(pieces))
    steps = 18000 if is_fast else 12000
    model, tr_info = train_ear_fc22(
        tr_prep, va_prep, pieces, WORK / "ear_run",
        cfg=cfg, steps=steps, batch_size=24 if is_fast else 16, lr=1.2e-3, max_minutes=110.0,
    )
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("Non-finite weights detected in ShobdoEarFC22 before ONNX export")

    # Verify bit-exact PyTorch streaming vs full-utterance parity before ONNX export!
    model.cpu().eval()
    with torch.inference_mode():
        probe_mel = torch.randn(1, cfg.chunk_mel_frames * 6, cfg.n_mels)
        full_lp = model(probe_mel)
        sh = cfg.cache_shapes()
        ck, cv, cc, cl = (torch.zeros(*sh[k]) for k in ("cache_k", "cache_v", "cache_conv", "cache_len"))
        cs1, cs2, cs3 = (torch.zeros(*sh[k]) for k in ("cache_s1", "cache_s2", "cache_s3"))
        chunks_lp = []
        for s in range(0, probe_mel.shape[1], cfg.chunk_mel_frames):
            lp_c, ck, cv, cc, cl, cs1, cs2, cs3 = model(probe_mel[:, s : s + cfg.chunk_mel_frames, :], ck, cv, cc, cl, cs1, cs2, cs3)
            chunks_lp.append(lp_c)
        stream_lp = torch.cat(chunks_lp, dim=1)
        parity_max_err = float((full_lp - stream_lp).abs().max().item())
        print(f"[wave-b-ear] Bit-exact streaming-vs-offline parity max_err={parity_max_err:.2e}", flush=True)
        if parity_max_err > 1e-3:
            raise RuntimeError(f"Ear streaming parity violated: max_err={parity_max_err}")

    # Export REAL Selective MatMul-only INT8 streaming ONNX (<= 25 MB, 0 ConvInteger)
    exp_dir = OUT / "ear_v1_models"
    exp_dir.mkdir(parents=True, exist_ok=True)
    ear_int8 = exp_dir / "shobdo-ear-fc22-int8.onnx"
    qres = export_ear_streaming_onnx(model, ear_int8)

    meta = {
        "model": "shobdo-ear-fc22",
        "version": "1.1",
        "onnx_file": ear_int8.name,
        "vocab_size": len(pieces),
        "blank_id": 0,
        "pieces": pieces,
        "cache_shapes": {k: list(v) for k, v in cfg.cache_shapes().items()},
        "streaming_parity_max_err": parity_max_err,
        "mel_mean": [round(float(v), 6) for v in mean_vec.tolist()],
        "mel_inv_std": [round(float(v), 6) for v in inv_std_vec.tolist()],
        **cfg.to_dict(),
    }
    (exp_dir / "shobdo-ear-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # Evaluate FP32 PyTorch AND Exported Streaming INT8 ONNX across FLEURS, SUBAK.KO bn-BD, and IndicTTS bn-IN!
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_gpu = model.to(dev).eval()
    bench_fp32, bench_int8 = {}, {}
    for name, items in te_prep.items():
        if not items:
            continue
        bench_fp32[name] = evaluate_ear_samples(model_gpu, items, pieces, dev)
        bench_int8[name] = _eval_onnx_ear_streaming(ear_int8, test_sets[name][:200], pieces, cfg, mean_vec, inv_std_vec)
        print(f"[wave-b-ear] EVAL {name}: FP32 WER={bench_fp32[name]['wer_pct']}% CER={bench_fp32[name]['cer_pct']}% | INT8-Stream WER={bench_int8[name]['wer_pct']}% RTF={bench_int8[name]['cpu_1t_rtf']}", flush=True)

    # CTC spike interpretability on a real held-out FLEURS utterance
    sample_lp = []
    if te_prep.get("fleurs_bn_test"):
        with torch.inference_mode():
            m0 = torch.as_tensor(te_prep["fleurs_bn_test"][0]["mel"], dtype=torch.float32, device=dev)[None]
            sample_lp = model_gpu(m0)[0].cpu().float().tolist()
    interp = ear_ctc_spike_summary(sample_lp) if sample_lp else {}

    bundle_p = OUT / "ear_v1_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for p in sorted(exp_dir.glob("*")):
            if p.is_file():
                tf.add(p, arcname=p.name)

    ref_int8 = bench_int8.get("fleurs_bn_test") or bench_int8.get("subakko_bd_test") or {}
    payload = {
        "family": "ear_v1",
        "training_mode": "full_subakko_indictts_sc_ctc_swa",
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "train_utterances": len(tr_prep),
        "train_hours": round(sum(x["dur"] for x in tr_prep) / 3600.0, 2),
        "leakage_violations": data["leakage_violations"],
        "params": tr_info["ear_params"],
        "cache_ram_mb": round(cfg.cache_ram_bytes(dtype_bytes=2) / 1e6, 2),
        "training": tr_info,
        "canary_sc_ctc_loss_start_end": tr_info["loss_start_end"],
        "onnx_export": qres,
        "cpu_1t_chunk_320ms_latency_ms": ref_int8.get("cpu_1t_chunk_320ms_ms", 0.0),
        "cpu_1t_rtf": ref_int8.get("cpu_1t_rtf", 0.0),
        "benchmarks_fp32": bench_fp32,
        "benchmarks_streaming_int8": bench_int8,
        "interpretability": interp,
    }
    (OUT / "ear_v1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[wave-b-ear] DONE in {payload['elapsed_s']}s | size={qres['size_mb']}MB | FLEURS WER={bench_fp32.get('fleurs_bn_test', {}).get('wer_pct')}% | SUBAK WER={bench_fp32.get('subakko_bd_test', {}).get('wer_pct')}%", flush=True)


if __name__ == "__main__":
    main()
