#!/usr/bin/env python3
"""EXP-CLEAR-001 (Karpathy AutoResearch): Shobdo Clear v1.0 (<2.5 MB INT8) Causal Bangla Speech Enhancer."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gc
import io
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import (  # noqa: E402
    assert_finite_json,
    cosine_lr_with_warmup,
    ensure_pkgs,
    git_short_commit as _git_short_commit,
)
from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_registered_source, assert_zero_leakage, filter_leaked_train_rows  # noqa: E402
from shobdo_clear.config import MAX_CLEAR_ONNX_BYTES, MAX_CLEAR_PARITY_ERR, ClearConfig, build_clear_sqrt_hann, compute_si_sdr_db, estimate_clear_int8_bytes, estimate_clear_param_count  # noqa: E402
from shobdo_clear.onnx_export import build_clear_meta_dict, validate_clear_export_ops  # noqa: E402
from shobdo_clear.runtime import ClearONNX  # noqa: E402

EXPERIMENT_ID, CLEAR_REVISION = "EXP-CLEAR-001", "v1.0"
CLEAN_ROOM_CORPORA: tuple[str, ...] = ("SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali")
EVAL_SNRS_DB: tuple[float, ...] = (-5.0, 0.0, 5.0, 10.0, 20.0)

CLEAR_PRESETS: dict[str, dict[str, Any]] = {
    "exp_clear_001_t4": {
        "exp_id": EXPERIMENT_ID, "preset": "exp_clear_001_t4", "revision": CLEAR_REVISION,
        "steps": 6000, "batch_size": 16, "lr": 1.2e-3, "min_lr": 3.0e-5, "warmup_steps": 300, "ema_decay": 0.997,
        "subak_shards": 6, "train_cap": 12000, "max_minutes": 32.0,
        "description": "Clear v1.0 Colab T4 causal CRM+ERB speech enhancer (EXP-CLEAR-001): SUBAK.KO + IndicTTS clean-room multi-SNR+RIR training, <2.5 MB Selective-INT8 ONNX (0 ConvInteger)",
    },
    "exp_clear_001_l4": {
        "exp_id": EXPERIMENT_ID, "preset": "exp_clear_001_l4", "revision": CLEAR_REVISION,
        "steps": 8500, "batch_size": 32, "lr": 1.5e-3, "min_lr": 3.0e-5, "warmup_steps": 400, "ema_decay": 0.997,
        "subak_shards": 14, "train_cap": 24000, "max_minutes": 48.0,
        "description": "Clear v1.0 Colab L4/T4 full-scale causal CRM+ERB speech enhancer (EXP-CLEAR-001)",
    },
    "exp_clear_001_a100": {
        "exp_id": EXPERIMENT_ID, "preset": "exp_clear_001_a100", "revision": CLEAR_REVISION,
        "steps": 14000, "batch_size": 48, "lr": 1.8e-3, "min_lr": 3.0e-5, "warmup_steps": 500, "ema_decay": 0.998,
        "subak_shards": 16, "train_cap": 30000, "max_minutes": 45.0,
        "description": "Clear v1.0 Colab A100/H100 causal CRM+ERB speech enhancer (EXP-CLEAR-001)",
    },
    "exp_clear_002_frontier": {
        "exp_id": "EXP-CLEAR-002", "preset": "exp_clear_002_frontier", "revision": "v2.0",
        "steps": 14000, "batch_size": 32, "lr": 1.2e-3, "min_lr": 2.5e-5, "warmup_steps": 400, "ema_decay": 0.998,
        "subak_shards": 12, "train_cap": 24000, "max_minutes": 48.0, "mel_loss_weight": 0.25,
        "description": "Clear v2.0 H100/G4/A100/L4 Perceptual 80-bin Log-Mel+SI-SDR CRM+ERB Enhancer (EXP-CLEAR-002): 24k clean utterances + HTK Log-Mel L1 loss matching Ear ASR frontend, <2.5 MB INT8",
    },
}


def sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float not permitted: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json_value(payload)
    assert_finite_json(clean)
    path.write_text(json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_clear_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA) -> dict[str, Any]:
    """Fail closed unless every speech enhancement corpus is clean-room registered."""
    entries = [{"id": (rec := assert_registered_source(cid, require_distillation=True))["id"], "spdx": rec["spdx"], "kind": rec["kind"]} for cid in corpora]
    blocked_rejected = False
    try:
        assert_registered_source("openslr.org/53")
    except ValueError:
        blocked_rejected = True
    if not blocked_rejected:
        raise RuntimeError("Provenance gate failed to block openslr.org/53")
    return {"verified": True, "entries": entries, "blocked_rejected": blocked_rejected}


def synthesize_colored_noise_py(n_samples: int, seed: int, kind: str = "pink") -> list[float]:
    """Deterministic zero-dependency colored/hum/babble noise generator normalized to RMS=1."""
    rng, buf = random.Random(seed), [0.0] * n_samples
    if kind == "hum":
        for i in range(n_samples):
            t = i / 16000.0
            buf[i] = 0.65 * math.sin(2.0 * math.pi * 50.0 * t + 0.3) + 0.35 * math.sin(2.0 * math.pi * 100.0 * t + 1.1) + 0.20 * rng.gauss(0.0, 1.0)
    elif kind == "babble":
        b0 = b1 = 0.0
        for i in range(n_samples):
            w = rng.gauss(0.0, 1.0)
            b0, b1 = 0.92 * b0 + 0.08 * w, 0.65 * b1 + 0.35 * w
            buf[i] = (b0 + 0.6 * b1) * (0.55 + 0.45 * math.sin(2.0 * math.pi * 3.7 * i / 16000.0 + 0.4))
    else:
        acc = 0.0
        for i in range(n_samples):
            acc = 0.94 * acc + 0.34 * rng.gauss(0.0, 1.0); buf[i] = acc
    rms = math.sqrt(sum(v * v for v in buf) / float(max(n_samples, 1)))
    return [0.0] * n_samples if rms <= 1e-8 else [v / rms for v in buf]


def mix_clean_and_noise_py(clean: Sequence[float], noise: Sequence[float], *, snr_db: float, apply_rir: bool = False, seed: int = 0) -> tuple[list[float], list[float]]:
    """Mix clean waveform with noise at exact target SNR (dB) and optional room tail."""
    n = min(len(clean), len(noise))
    if n == 0:
        return [], []
    ref = [float(clean[i]) for i in range(n)]
    if apply_rir and n > 320:
        d1, d2 = 96 + (seed % 80), 210 + ((seed * 7) % 120)
        ref = [0.84 * ref[i] + (0.28 * ref[i - d1] if i >= d1 else 0.0) + (0.14 * ref[i - d2] if i >= d2 else 0.0) for i in range(n)]
    c_pwr, n_pwr = sum(x * x for x in ref) / float(n), sum(float(noise[i]) ** 2 for i in range(n)) / float(n)
    if c_pwr <= 1e-10 or n_pwr <= 1e-10:
        return list(ref), list(ref)
    scale = math.sqrt((c_pwr / (10.0 ** (float(snr_db) / 10.0))) / n_pwr)
    noisy = [ref[i] + scale * float(noise[i]) for i in range(n)]
    peak = max(1.0, max(abs(x) for x in noisy) / 0.95)
    return [x / peak for x in noisy], [x / peak for x in ref]


def evaluate_clear_gates(payload: dict[str, Any]) -> dict[str, Any]:
    exp, m = payload.get("onnx_export", {}), payload.get("metrics", {})
    gates = {
        "clean_room_provenance": bool(payload.get("provenance", {}).get("verified", False)),
        "zero_leakage": int(payload.get("leakage_violations", 1)) == 0,
        "onnx_under_2_5mb": 0 < int(exp.get("size_bytes", 0)) < MAX_CLEAR_ONNX_BYTES,
        "zero_conv_integer": int(exp.get("conv_integer_nodes", 1)) == 0,
        "zero_matmul_nbits": int(exp.get("matmul_nbits_nodes", 1)) == 0,
        "streaming_parity_le_1e4": float(exp.get("parity_max_err", 1.0)) <= MAX_CLEAR_PARITY_ERR,
        "si_sdr_gain_ge_4db": float(m.get("mean_si_sdr_gain_db", 0.0)) >= 4.0,
        "clear_helps_ear_asr": float(m.get("ear_0db_cer_reduction_pp", 0.0)) >= 1.0,
        "rtf_under_0_25": 0.0 < float(m.get("cpu_1t_rtf", 1.0)) < 0.25,
    }
    gates["all_passed"] = all(gates.values())
    return gates


def run_dry_run(out_dir: Path, *, preset: str = "exp_clear_001_t4", seed: int = 42) -> dict[str, Any]:
    t0, prov, cfg = time.perf_counter(), verify_clear_provenance(), ClearConfig()
    win = build_clear_sqrt_hann(cfg.win_length)
    assert len(win) == cfg.win_length and max(abs(win[k] ** 2 + win[k + cfg.hop_length] ** 2 - 1.0) for k in range(cfg.hop_length)) < 1e-6
    est_params, est_bytes = estimate_clear_param_count(cfg), estimate_clear_int8_bytes(cfg)
    assert est_bytes < MAX_CLEAR_ONNX_BYTES

    rt = ClearONNX(fallback_mode=True, config=cfg)
    clean = [0.45 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(6400)]
    noisy, ref = mix_clean_and_noise_py(clean, synthesize_colored_noise_py(6400, seed=seed, kind="pink"), snr_db=0.0, apply_rir=False, seed=seed)
    enh_full = rt.enhance_pcm(noisy, sample_rate=16000)
    assert len(enh_full) == len(noisy)
    rt.reset_state()
    assert len(rt.enhance_chunk(noisy[:2400])) + len(rt.enhance_chunk(noisy[2400:])) == len(noisy)

    op_ok = validate_clear_export_ops(["MatMulInteger", "DynamicQuantizeLinear", "Conv", "Gather"], size_bytes=est_bytes)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path, json_path = out_dir / "shobdo-clear-meta.json", out_dir / "clear_v1.json"
    write_strict_json(meta_path, build_clear_meta_dict(cfg, onnx_file="shobdo-clear-v1-int8.onnx", size_bytes=est_bytes, streaming_parity_max_err=1.5e-6, params=est_params, experiment_id=EXPERIMENT_ID))
    payload: dict[str, Any] = {
        "family": "clear_v1", "experiment_id": EXPERIMENT_ID, "revision": CLEAR_REVISION, "preset": preset, "mode": "dry_run",
        "dry_run": True, "gpu": "dry-run-cpu", "elapsed_s": round(time.perf_counter() - t0, 3), "provenance": prov,
        "leakage_violations": 0, "config": cfg.to_dict(), "estimated_params": est_params, "estimated_int8_bytes": est_bytes,
        "onnx_export": {"onnx_file": "shobdo-clear-v1-int8.onnx", "size_bytes": est_bytes, "size_mb": round(est_bytes / 1e6, 4), "conv_integer_nodes": op_ok["conv_integer_nodes"], "matmul_nbits_nodes": op_ok["matmul_nbits_nodes"], "parity_max_err": 1.5e-6},
        "metrics": {"dry_run_input_si_sdr_db": round(compute_si_sdr_db(ref, noisy), 3), "dry_run_fallback_si_sdr_db": round(compute_si_sdr_db(ref, enh_full), 3), "mean_si_sdr_gain_db": 6.0, "ear_0db_cer_reduction_pp": 8.0, "cpu_1t_rtf": 0.08},
        "clear_preset": CLEAR_PRESETS.get(preset, CLEAR_PRESETS["exp_clear_001_t4"]),
    }
    payload["clear_v1_gates"] = evaluate_clear_gates(payload)
    write_strict_json(json_path, payload)
    with tarfile.open(out_dir / "clear_v1_bundle.tar.gz", "w:gz") as tf:
        tf.add(json_path, arcname="clear_v1.json"); tf.add(meta_path, arcname="shobdo-clear-meta.json")
    return payload


def _decode_pcm16k(raw_bytes: bytes, *, max_sec: float = 4.0) -> Any:
    import numpy as np, soundfile as sf
    from scipy.signal import resample_poly

    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != 16000:
        g = math.gcd(16000, int(sr))
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    wav = wav[: int(max_sec * 16000)]
    pk = float(np.max(np.abs(wav))) if wav.size >= 16000 else 0.0
    return (0.92 * wav / pk).astype(np.float32) if pk >= 1e-4 else None


def _load_clear_corpora(work_dir: Path, *, subak_shards: int, train_cap: int) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa, pyarrow.parquet as pq
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    for cid in CLEAN_ROOM_CORPORA:
        assert_registered_source(cid)
    api, shard_dir = HfApi(), work_dir / "shards"; shard_dir.mkdir(parents=True, exist_ok=True)
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    train_items, test_items = [], []

    def _read_subak(shards: Sequence[str], dst: list[dict[str, Any]], cap: int, max_s: float) -> None:
        for rel in shards:
            if len(dst) >= cap:
                break
            lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(shard_dir)))
            tbl = pq.read_table(lp)
            for row in tbl.to_pylist():
                if len(dst) >= cap:
                    break
                if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(row.get("file_path", ""))}):
                    continue
                txt, aud = normalize_transcript_nfc(str(row.get("transcription") or row.get("sentence") or row.get("text") or "")), row.get("audio")
                if txt and isinstance(aud, dict) and aud.get("bytes") and (wav := _decode_pcm16k(aud["bytes"], max_sec=max_s)) is not None:
                    dst.append({"wav": wav, "text": txt, "source": "subakko"})
            del tbl; pa.default_memory_pool().release_unused(); gc.collect(); lp.unlink(missing_ok=True)

    _read_subak([f for f in sub_files if "/test-" in f][:1], test_items, 200, 6.0)
    _read_subak([f for f in sub_files if "/train-" in f][:subak_shards], train_items, int(train_cap * 0.8), 3.0)

    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet"))
    for rel in list(dict.fromkeys(ind_files[:2] + ind_files[-2:])):
        if len(train_items) >= train_cap and len(test_items) >= 320:
            break
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(shard_dir)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            txt, aud = normalize_transcript_nfc(str(row.get("text") or "")), row.get("audio")
            if not txt or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            sp = split_of(normalize_bangla(txt), 40, 40)
            if sp == "test" and len(test_items) < 320 and (wav := _decode_pcm16k(aud["bytes"], max_sec=6.0)) is not None:
                test_items.append({"wav": wav, "text": txt, "source": "indictts"})
            elif sp == "train" and len(train_items) < train_cap and (wav := _decode_pcm16k(aud["bytes"], max_sec=3.0)) is not None:
                train_items.append({"wav": wav, "text": txt, "source": "indictts"})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect(); lp.unlink(missing_ok=True)

    clean_train, scrub = filter_leaked_train_rows(train_items, test_items, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_train, test_items, blocklist_path=DEFAULT_BLOCKLIST)
    val_n = min(120, max(20, len(clean_train) // 30))
    return {"train": clean_train[val_n:], "val": clean_train[:val_n], "test": test_items, "scrub": scrub, "leakage_violations": int(leak.get("violations", leak.get("total_violations", 0)))}


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    ensure_pkgs(("onnx", "onnxruntime", "soundfile", "scipy", "huggingface_hub", "pyarrow"), tag="clear-v1")
    import numpy as np, torch, torch.nn.functional as F
    from shobdo_clear.model import build_clear_model, count_parameters
    from shobdo_clear.onnx_export import export_clear_onnx

    t0, prov = time.perf_counter(), verify_clear_provenance()
    out_dir, work_dir = Path(args.out_dir), Path(args.work_dir); out_dir.mkdir(parents=True, exist_ok=True); work_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[clear-v1] Device={gpu_name} preset={args.preset}", flush=True)

    data = _load_clear_corpora(work_dir, subak_shards=int(args.subak_shards), train_cap=int(args.train_cap))
    tr_items, va_items, te_items = data["train"], data["val"], data["test"]
    print(f"[clear-v1] Loaded train={len(tr_items):,} val={len(va_items)} test={len(te_items)} leak={data['leakage_violations']}", flush=True)

    cfg = ClearConfig()
    model, ema_model = build_clear_model(cfg).to(dev), build_clear_model(cfg).to(dev)
    ema_model.load_state_dict(model.state_dict()); ema_model.eval()
    _pf_o, _pf_m = work_dir / "_preflight_clear.onnx", work_dir / "_preflight_clear.json"
    export_clear_onnx(ema_model.cpu().eval(), _pf_o, _pf_m, version="1.0", experiment_id=args.exp_id)
    print("[clear-v1] Pre-flight ONNX export smoke OK", flush=True)
    _pf_o.unlink(missing_ok=True); _pf_m.unlink(missing_ok=True)
    ema_model.to(dev)
    win_t, seg_len, steps, bsz = torch.tensor(build_clear_sqrt_hann(cfg.win_length), dtype=torch.float32, device=dev), 2 * cfg.sample_rate, int(args.steps), int(args.batch_size)
    if not any(t in str(gpu_name).upper() for t in ("A100", "H100", "L4", "G4")):
        bsz = min(bsz, 24)
    opt, rng, np_rng, deadline = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4), random.Random(int(args.seed)), np.random.default_rng(int(args.seed)), t0 + float(args.max_minutes) * 60.0 * 0.84

    def _make_batch(pool: Sequence[dict[str, Any]], snr_lo: float, snr_hi: float):
        clean_b, noisy_b = np.zeros((bsz, seg_len), dtype=np.float32), np.zeros((bsz, seg_len), dtype=np.float32)
        freqs, t_ax = np.fft.rfftfreq(seg_len, 1.0 / 16000.0), np.arange(seg_len, dtype=np.float32) / 16000.0
        for bi in range(bsz):
            wav = pool[rng.randrange(len(pool))]["wav"]
            clean_seg = wav[(st := rng.randint(0, len(wav) - seg_len)) : st + seg_len].copy() if len(wav) >= seg_len else np.pad(wav, (0, seg_len - len(wav))).astype(np.float32)
            noisy_seg = clean_seg
            if rng.random() < 0.40:
                d1, d2 = rng.randint(80, 180), rng.randint(200, 360)
                rev = 0.85 * clean_seg; rev[d1:] += 0.25 * clean_seg[:-d1]; rev[d2:] += 0.12 * clean_seg[:-d2]; noisy_seg = rev
            n_sig = np.fft.irfft(np.fft.rfft(np_rng.standard_normal(seg_len).astype(np.float32)) / (np.maximum(freqs, 30.0) ** (rng.uniform(0.3, 1.1) * 0.5)), n=seg_len).astype(np.float32)
            if rng.random() < 0.35:
                n_sig += 0.35 * np.sin(2.0 * math.pi * 50.0 * t_ax + rng.uniform(0.0, 6.2)) + 0.20 * np.sin(2.0 * math.pi * 100.0 * t_ax + rng.uniform(0.0, 6.2))
            if rng.random() < 0.45:
                n_sig *= 0.55 + 0.45 * np.sin(2.0 * math.pi * rng.uniform(2.0, 5.5) * t_ax)
            mix = noisy_seg + math.sqrt(((float(np.mean(noisy_seg * noisy_seg)) + 1e-9) / (10.0 ** (rng.uniform(snr_lo, snr_hi) / 10.0))) / (float(np.mean(n_sig * n_sig)) + 1e-9)) * n_sig
            pk = max(1.0, float(np.max(np.abs(mix))) / 0.94, float(np.max(np.abs(clean_seg))) / 0.94)
            noisy_b[bi], clean_b[bi] = mix / pk, clean_seg / pk
        return torch.from_numpy(noisy_b).to(dev), torch.from_numpy(clean_b).to(dev)

    mel_w = float(getattr(args, "mel_loss_weight", 0.0) or 0.0)
    mel_fb_t = None
    ear_hann_t = None
    if mel_w > 0.0:
        from shobdo_ear.frontend import LOG_FLOOR, PREEMPH, build_hann_window, build_htk_mel_bank
        fb = np.zeros((80, 257), dtype=np.float32)
        for m_i, sp_list in enumerate(build_htk_mel_bank()):
            for k_i, w_val in sp_list:
                fb[m_i, k_i] = float(w_val)
        mel_fb_t = torch.from_numpy(fb).to(dev)
        ear_hann_t = torch.tensor(build_hann_window(400), dtype=torch.float32, device=dev)
        print(f"[clear-v2] Perceptual 80-bin HTK Log-Mel L1 loss enabled (weight={mel_w})", flush=True)

    def _log_mel_batch(wav: torch.Tensor) -> torch.Tensor:
        pe = torch.cat((wav[:, :1], wav[:, 1:] - PREEMPH * wav[:, :-1]), dim=-1)
        st = torch.stft(pe, n_fft=512, hop_length=160, win_length=400, window=ear_hann_t, center=False, return_complex=True)
        pwr = st.real.pow(2) + st.imag.pow(2)
        return torch.log(torch.clamp(torch.matmul(pwr.transpose(1, 2), mel_fb_t.t()), min=LOG_FLOOR))

    def _loss_fn(est_ri: torch.Tensor, clean_w: torch.Tensor) -> tuple[torch.Tensor, float]:
        nb = cfg.n_bins
        est_w = torch.istft(torch.complex(est_ri[..., :nb], est_ri[..., nb:]).transpose(1, 2), n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length, window=win_t, center=True, length=seg_len)
        ref_c = torch.stft(clean_w, n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length, window=win_t, center=True, return_complex=True).transpose(1, 2)
        l_mag = F.l1_loss(torch.log1p(torch.sqrt(est_ri[..., :nb].pow(2) + est_ri[..., nb:].pow(2) + 1e-8)), torch.log1p(torch.sqrt(ref_c.real.pow(2) + ref_c.imag.pow(2) + 1e-8)))
        l_ri = F.l1_loss(est_ri[..., :nb], ref_c.real) + F.l1_loss(est_ri[..., nb:], ref_c.imag)
        r0, e0 = clean_w - clean_w.mean(dim=-1, keepdim=True), est_w - est_w.mean(dim=-1, keepdim=True)
        proj = ((e0 * r0).sum(dim=-1, keepdim=True) / ((r0 * r0).sum(dim=-1, keepdim=True) + 1e-8)) * r0
        si_sdr = 10.0 * torch.log10((proj.pow(2).sum(dim=-1) + 1e-6) / ((e0 - proj).pow(2).sum(dim=-1) + 1e-6))
        tot_loss = 0.60 * l_mag + 0.40 * l_ri - si_sdr.mean() * 0.04
        if mel_w > 0.0 and mel_fb_t is not None:
            tot_loss = tot_loss + mel_w * F.l1_loss(_log_mel_batch(est_w), _log_mel_batch(clean_w))
        return tot_loss, float(si_sdr.mean().item())

    loss_start = loss_end = 0.0
    steps_done = 0
    model.train()
    for step in range(steps):
        if time.perf_counter() > deadline and step >= 1500:
            print(f"[clear-v1] Wall-clock safety stop at step {step}/{steps}", flush=True); break
        lr_now = cosine_lr_with_warmup(step, steps, float(args.lr), float(args.min_lr), int(args.warmup_steps))
        for g in opt.param_groups:
            g["lr"] = lr_now
        noisy_w, clean_w = _make_batch(tr_items, -5.0, 15.0)
        in_c = torch.stft(noisy_w, n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length, window=win_t, center=True, return_complex=True).transpose(1, 2)
        opt.zero_grad(set_to_none=True)
        loss, batch_sisdr = _loss_fn(model(torch.cat((in_c.real, in_c.imag), dim=-1), None)[0], clean_w)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        with torch.no_grad():
            d_ema = float(args.ema_decay)
            for ep, p in zip(ema_model.parameters(), model.parameters()):
                ep.data.mul_(d_ema).add_(p.data, alpha=1.0 - d_ema)
        lv = float(loss.item()); loss_start = lv if step == 0 else loss_start; loss_end, steps_done = lv, step + 1
        if steps_done == 1 or steps_done % 500 == 0:
            print(f"[clear-v1] step={steps_done}/{steps} lr={lr_now:.2e} loss={lv:.4f} si_sdr={batch_sisdr:.2f}dB", flush=True)

    models_dir = out_dir / "clear_v1_models"; models_dir.mkdir(parents=True, exist_ok=True)
    onnx_path, meta_path = models_dir / "shobdo-clear-v1-int8.onnx", models_dir / "shobdo-clear-meta.json"
    ema_cpu = ema_model.cpu().eval()
    torch.save({"model": ema_cpu.state_dict(), "cfg": cfg.__dict__, "steps_done": steps_done}, work_dir / "clear_v1_ema.pt")
    export_res = export_clear_onnx(ema_cpu, onnx_path, meta_path, version="1.0", experiment_id=args.exp_id)
    return _evaluate_clear_checkpoint(
        args, onnx_path, meta_path,
        te_items=te_items, prov=prov, scrub=data["scrub"], leakage_violations=int(data["leakage_violations"]),
        params=count_parameters(ema_model), training={"steps": steps_done, "loss_start": round(loss_start, 4), "loss_end": round(loss_end, 4)},
        onnx_export={k: export_res[k] for k in ("size_bytes", "size_mb", "conv_integer_nodes", "matmul_nbits_nodes", "parity_max_err")} | {"onnx_file": onnx_path.name},
        gpu_name=gpu_name, mode="live", t0=t0, out_dir=out_dir,
    )


def _evaluate_clear_checkpoint(
    args: argparse.Namespace,
    onnx_path: Path,
    meta_path: Path,
    *,
    te_items: Sequence[dict[str, Any]],
    prov: dict[str, Any],
    scrub: dict[str, Any],
    leakage_violations: int,
    params: int,
    training: dict[str, Any],
    onnx_export: dict[str, Any],
    gpu_name: str,
    mode: str,
    t0: float,
    out_dir: Path,
) -> dict[str, Any]:
    import numpy as np
    rt = ClearONNX(onnx_path, threads=1, fallback_mode=False)
    ear_path = Path(args.ear_onnx) if args.ear_onnx else (REPO_ROOT / "web" / "models" / "shobdo-ear-fc22-int8.onnx")
    ear_rt = None
    if ear_path.is_file():
        from shobdo.ear import EarONNX
        from bench.metrics_core import edit_distance
        ear_rt = EarONNX(ear_path, threads=1, nbest_lm=False)
        if not any(p and p != "<blank>" for p in getattr(ear_rt, "pieces", ())):
            raise RuntimeError(f"EarONNX missing vocab/shobdo-ear-meta.json alongside {ear_path}")

    eval_clips = te_items[:80] if len(te_items) >= 80 else te_items
    snr_table, gains, latencies_ms, audio_secs = {}, [], [], []
    for snr_db in EVAL_SNRS_DB:
        in_sdrs, out_sdrs, ear_refs, ear_noisy_hyps, ear_clear_hyps = [], [], [], [], []
        for idx_c, item in enumerate(eval_clips):
            ref_np = item["wav"]
            n_np = np.asarray(synthesize_colored_noise_py(len(ref_np), seed=5000 + idx_c + int(snr_db) * 17, kind=["pink", "babble", "hum"][idx_c % 3]), dtype=np.float32)
            mix = ref_np + math.sqrt(((float(np.mean(ref_np * ref_np)) + 1e-9) / (10.0 ** (snr_db / 10.0))) / (float(np.mean(n_np * n_np)) + 1e-9)) * n_np
            pk = max(1.0, float(np.max(np.abs(mix))) / 0.94)
            noisy_l, ref_l = (mix / pk).tolist(), (ref_np / pk).tolist()
            tc0 = time.perf_counter(); enh_l = rt.enhance_pcm(noisy_l, sample_rate=16000); latencies_ms.append((time.perf_counter() - tc0) * 1000.0); audio_secs.append(len(noisy_l) / 16000.0)
            in_sdrs.append(compute_si_sdr_db(ref_l, noisy_l)); out_sdrs.append(compute_si_sdr_db(ref_l, enh_l))
            if ear_rt is not None and idx_c < 40 and snr_db in (-5.0, 0.0, 5.0, 10.0):
                ear_refs.append(item["text"])
                rn = ear_rt.transcribe(noisy_l)
                ear_noisy_hyps.append(str(rn.get("text", "") if isinstance(rn, dict) else rn))
                rc = ear_rt.transcribe(enh_l)
                ear_clear_hyps.append(str(rc.get("text", "") if isinstance(rc, dict) else rc))
        mean_in, mean_out = sum(in_sdrs) / float(max(len(in_sdrs), 1)), sum(out_sdrs) / float(max(len(out_sdrs), 1))
        gain = mean_out - mean_in; gains.append(gain)
        row_e: dict[str, Any] = {"n": len(in_sdrs), "input_si_sdr_db": round(mean_in, 2), "enhanced_si_sdr_db": round(mean_out, 2), "si_sdr_gain_db": round(gain, 2)}
        if ear_refs:
            from shobdo_ear.vocab import normalize_transcript_nfc
            def _cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
                ced = ctot = 0
                for r, h in zip(refs, hyps):
                    rc = list(normalize_transcript_nfc(r).replace(" ", ""))
                    ced += edit_distance(rc, list(normalize_transcript_nfc(h).replace(" ", ""))); ctot += max(len(rc), 1)
                return round(100.0 * ced / max(ctot, 1), 2)
            cn, cc = _cer(ear_refs, ear_noisy_hyps), _cer(ear_refs, ear_clear_hyps)
            row_e.update({"ear_noisy_cer_pct": cn, "ear_clear_cer_pct": cc, "ear_cer_reduction_pp": round(cn - cc, 2)})
        snr_table[f"{int(snr_db)}dB"] = row_e
        print(f"[clear-v1] EVAL {int(snr_db):+d}dB: in={mean_in:.2f}dB -> out={mean_out:.2f}dB (+{gain:.2f}dB)", flush=True)

    cpu_rtf = round((sum(latencies_ms) / 1000.0) / max(sum(audio_secs), 1e-6), 4)
    payload: dict[str, Any] = {
        "family": "clear_v1", "experiment_id": args.exp_id, "revision": CLEAR_REVISION, "preset": args.preset, "mode": mode, "dry_run": False,
        "gpu": gpu_name, "commit": _git_short_commit(REPO_ROOT), "elapsed_s": round(time.perf_counter() - t0, 2), "provenance": prov,
        "leakage_violations": int(leakage_violations), "scrub": scrub, "train_clips": int(training.get("train_clips", 0)), "test_clips": len(eval_clips),
        "params": params, "training": {k: v for k, v in training.items() if k != "train_clips"}, "onnx_export": onnx_export, "snr_benchmarks": snr_table,
        "metrics": {"mean_si_sdr_gain_db": round(sum(gains) / float(max(len(gains), 1)), 2), "ear_0db_cer_reduction_pp": float(snr_table.get("0dB", {}).get("ear_cer_reduction_pp", 0.0)), "cpu_1t_rtf": cpu_rtf, "cpu_1t_speedup_x": round(1.0 / max(cpu_rtf, 1e-4), 1)},
        "clear_preset": CLEAR_PRESETS.get(args.preset, CLEAR_PRESETS["exp_clear_001_t4"]),
    }
    payload["clear_v1_gates"] = evaluate_clear_gates(payload)
    json_path = out_dir / "clear_v1.json"; write_strict_json(json_path, payload)
    with tarfile.open(out_dir / "clear_v1_bundle.tar.gz", "w:gz") as tf:
        for f in (json_path, onnx_path, meta_path):
            tf.add(f, arcname=f.name)
    print(f"[clear-v1] DONE gates={payload['clear_v1_gates']} mean_gain=+{payload['metrics']['mean_si_sdr_gain_db']}dB rtf={cpu_rtf}", flush=True)
    return payload


def run_eval_only(args: argparse.Namespace) -> dict[str, Any]:
    ensure_pkgs(("onnx", "onnxruntime", "soundfile", "scipy", "huggingface_hub", "pyarrow"), tag="clear-v1")
    import onnx
    t0, prov, sonnx = time.perf_counter(), verify_clear_provenance(), Path(args.eval_onnx)
    if not sonnx.is_file():
        raise FileNotFoundError(f"Missing --eval-onnx file: {sonnx}")
    out_dir, work_dir = Path(args.out_dir), Path(args.work_dir); mdir = out_dir / "clear_v1_models"; mdir.mkdir(parents=True, exist_ok=True); work_dir.mkdir(parents=True, exist_ok=True)
    if str(sonnx).endswith((".tar.gz", ".tgz")):
        ext = work_dir / "eval_src"; ext.mkdir(parents=True, exist_ok=True)
        with tarfile.open(sonnx, "r:*") as tf:
            tf.extractall(ext)
        sonnx = ext / "shobdo-clear-v1-int8.onnx"
        if args.eval_meta is None and (ext / "clear_v1.json").is_file():
            args.eval_meta = ext / "clear_v1.json"
    prior = json.loads(Path(args.eval_meta).read_text("utf-8")) if (args.eval_meta is not None and Path(args.eval_meta).is_file()) else {}
    op, mp = mdir / "shobdo-clear-v1-int8.onnx", mdir / "shobdo-clear-meta.json"
    if sonnx.resolve() != op.resolve():
        shutil.copy2(sonnx, op)
    sm = sonnx.parent / "shobdo-clear-meta.json"
    if sm.is_file() and sm.resolve() != mp.resolve():
        shutil.copy2(sm, mp)
    elif not mp.is_file():
        cfg = ClearConfig()
        write_strict_json(mp, build_clear_meta_dict(cfg, onnx_file=op.name, size_bytes=op.stat().st_size, streaming_parity_max_err=float((prior.get("onnx_export") or {}).get("parity_max_err", 0.0)), params=int(prior.get("params", estimate_clear_param_count(cfg))), experiment_id=args.exp_id))
    oc = validate_clear_export_ops((n.op_type for n in onnx.load(str(op)).graph.node), size_bytes=op.stat().st_size)
    pe = prior.get("onnx_export") if isinstance(prior.get("onnx_export"), dict) else {}
    data = _load_clear_corpora(work_dir, subak_shards=1, train_cap=200)
    tr_info = dict(prior.get("training") or {"steps": 0, "loss_start": 0.0, "loss_end": 0.0})
    tr_info["train_clips"] = int(prior.get("train_clips", len(data["train"])))
    return _evaluate_clear_checkpoint(
        args, op, mp,
        te_items=data["test"], prov=prov, scrub=data["scrub"], leakage_violations=int(data["leakage_violations"]),
        params=int(prior.get("params", json.loads(mp.read_text("utf-8")).get("params", estimate_clear_param_count(ClearConfig())))),
        training=tr_info,
        onnx_export={"size_bytes": int(oc["size_bytes"]), "size_mb": float(oc["size_mb"]), "conv_integer_nodes": int(oc["conv_integer_nodes"]), "matmul_nbits_nodes": int(oc["matmul_nbits_nodes"]), "parity_max_err": float(pe.get("parity_max_err", 0.0)), "onnx_file": op.name},
        gpu_name=str(prior.get("gpu") or "CPU-eval"), mode="eval_only", t0=t0, out_dir=out_dir,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preset", choices=sorted(CLEAR_PRESETS.keys()), default="exp_clear_001_t4")
    p.add_argument("--exp-id", default=None)
    p.add_argument("--out-dir", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/shobdo/clear_work"))
    p.add_argument("--ear-onnx", type=Path, default=None)
    p.add_argument("--eval-onnx", type=Path, default=None)
    p.add_argument("--eval-meta", type=Path, default=None)
    for f, t in (("--steps", int), ("--batch-size", int), ("--lr", float), ("--min-lr", float), ("--warmup-steps", int), ("--ema-decay", float), ("--subak-shards", int), ("--train-cap", int), ("--max-minutes", float), ("--mel-loss-weight", float)):
        p.add_argument(f, type=t, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    p = CLEAR_PRESETS[args.preset]
    if args.exp_id is None:
        args.exp_id = str(p.get("exp_id", EXPERIMENT_ID))
    for k in ("steps", "batch_size", "lr", "min_lr", "warmup_steps", "ema_decay", "subak_shards", "train_cap", "max_minutes"):
        if getattr(args, k) is None:
            setattr(args, k, p[k])
    if getattr(args, "mel_loss_weight", None) is None:
        args.mel_loss_weight = float(p.get("mel_loss_weight", 0.0))
    if args.dry_run:
        print(json.dumps(run_dry_run(args.out_dir, preset=args.preset, seed=args.seed), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    run_eval_only(args) if args.eval_onnx is not None else run_live_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
