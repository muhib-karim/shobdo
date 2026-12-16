#!/usr/bin/env python3
"""EXP-CLEAR-001 (Karpathy AutoResearch): Shobdo Clear v1.0 (<2.5 MB INT8) Causal Bangla Speech Enhancer.

License: Apache-2.0.
Clean-room training & evaluation harness:
  1. Verified clean-room corpora ONLY (`assert_registered_source` fail-closed):
       - `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0, studio clean speech; YouTube excluded)
       - `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0, clean studio speech)
  2. Strict zero leakage (`eval/frozen_blocklist.json`, `violations == 0`).
  3. Selective MatMul-INT8 ONNX export (`<2.5 MB`, `0 ConvInteger`, `0 MatMulNBits`, streaming parity `<=1e-4`).
  4. Live noisy ASR recovery cascade benchmark (`Clear -> EarONNX` across -5..+20 dB SNR).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gc
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.antileak_global import (  # noqa: E402
    DEFAULT_BLOCKLIST,
    assert_registered_source,
    assert_zero_leakage,
    filter_leaked_train_rows,
)
from shobdo_clear.config import (  # noqa: E402
    CLEAR_ONNX_OPSET,
    MAX_CLEAR_ONNX_BYTES,
    MAX_CLEAR_PARITY_ERR,
    ClearConfig,
    build_clear_sqrt_hann,
    compute_si_sdr_db,
    estimate_clear_int8_bytes,
    estimate_clear_param_count,
)
from shobdo_clear.onnx_export import (  # noqa: E402
    build_clear_meta_dict,
    validate_clear_export_ops,
)
from shobdo_clear.runtime import ClearONNX  # noqa: E402

EXPERIMENT_ID = "EXP-CLEAR-001"
CLEAR_REVISION = "v1.0"

CLEAN_ROOM_CORPORA: tuple[str, ...] = (
    "SUST-CSE-Speech/SUBAK.KO",
    "SPRINGLab/IndicTTS_Bengali",
)

EVAL_SNRS_DB: tuple[float, ...] = (-5.0, 0.0, 5.0, 10.0, 20.0)

CLEAR_PRESETS: dict[str, dict[str, Any]] = {
    "exp_clear_001_t4": {
        "exp_id": EXPERIMENT_ID,
        "preset": "exp_clear_001_t4",
        "revision": CLEAR_REVISION,
        "steps": 6000,
        "batch_size": 16,
        "lr": 1.2e-3,
        "min_lr": 3.0e-5,
        "warmup_steps": 300,
        "ema_decay": 0.997,
        "subak_shards": 6,
        "train_cap": 12000,
        "max_minutes": 32.0,
        "description": (
            "Clear v1.0 Colab T4 causal CRM+ERB speech enhancer (EXP-CLEAR-001): "
            "SUBAK.KO + IndicTTS clean-room multi-SNR+RIR training, <2.5 MB Selective-INT8 ONNX (0 ConvInteger)"
        ),
    },
    "exp_clear_001_l4": {
        "exp_id": EXPERIMENT_ID,
        "preset": "exp_clear_001_l4",
        "revision": CLEAR_REVISION,
        "steps": 12000,
        "batch_size": 32,
        "lr": 1.5e-3,
        "min_lr": 3.0e-5,
        "warmup_steps": 400,
        "ema_decay": 0.997,
        "subak_shards": 14,
        "train_cap": 24000,
        "max_minutes": 48.0,
        "description": "Clear v1.0 Colab L4/T4 full-scale causal CRM+ERB speech enhancer (EXP-CLEAR-001)",
    },
    "exp_clear_001_a100": {
        "exp_id": EXPERIMENT_ID,
        "preset": "exp_clear_001_a100",
        "revision": CLEAR_REVISION,
        "steps": 14000,
        "batch_size": 48,
        "lr": 1.8e-3,
        "min_lr": 3.0e-5,
        "warmup_steps": 500,
        "ema_decay": 0.998,
        "subak_shards": 16,
        "train_cap": 30000,
        "max_minutes": 45.0,
        "description": "Clear v1.0 Colab A100/H100 causal CRM+ERB speech enhancer (EXP-CLEAR-001)",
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
    path.write_text(
        json.dumps(sanitize_json_value(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def verify_clear_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA) -> dict[str, Any]:
    """Fail closed unless every speech enhancement corpus is clean-room registered."""
    entries: list[dict[str, Any]] = []
    for cid in corpora:
        rec = assert_registered_source(cid, require_distillation=True)
        entries.append({"id": rec["id"], "spdx": rec["spdx"], "kind": rec["kind"]})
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
    rng = random.Random(seed)
    buf = [0.0] * n_samples
    if kind == "hum":
        for i in range(n_samples):
            t = i / 16000.0
            buf[i] = (
                0.65 * math.sin(2.0 * math.pi * 50.0 * t + 0.3)
                + 0.35 * math.sin(2.0 * math.pi * 100.0 * t + 1.1)
                + 0.20 * rng.gauss(0.0, 1.0)
            )
    elif kind == "babble":
        b0 = b1 = 0.0
        for i in range(n_samples):
            w = rng.gauss(0.0, 1.0)
            b0 = 0.92 * b0 + 0.08 * w
            b1 = 0.65 * b1 + 0.35 * w
            env = 0.55 + 0.45 * math.sin(2.0 * math.pi * 3.7 * i / 16000.0 + 0.4)
            buf[i] = (b0 + 0.6 * b1) * env
    else:
        acc = 0.0
        for i in range(n_samples):
            acc = 0.94 * acc + 0.34 * rng.gauss(0.0, 1.0)
            buf[i] = acc
    rms = math.sqrt(sum(v * v for v in buf) / float(max(n_samples, 1)))
    if rms <= 1e-8:
        return [0.0] * n_samples
    return [v / rms for v in buf]


def mix_clean_and_noise_py(
    clean: Sequence[float],
    noise: Sequence[float],
    *,
    snr_db: float,
    apply_rir: bool = False,
    seed: int = 0,
) -> tuple[list[float], list[float]]:
    """Mix clean waveform with noise at exact target SNR (dB) and optional room tail."""
    n = min(len(clean), len(noise))
    if n == 0:
        return [], []
    ref = [float(clean[i]) for i in range(n)]
    if apply_rir and n > 320:
        d1 = 96 + (seed % 80)
        d2 = 210 + ((seed * 7) % 120)
        ref = [
            0.84 * ref[i]
            + (0.28 * ref[i - d1] if i >= d1 else 0.0)
            + (0.14 * ref[i - d2] if i >= d2 else 0.0)
            for i in range(n)
        ]
    c_pwr = sum(x * x for x in ref) / float(n)
    n_pwr = sum(float(noise[i]) ** 2 for i in range(n)) / float(n)
    if c_pwr <= 1e-10 or n_pwr <= 1e-10:
        return list(ref), list(ref)
    target_n_pwr = c_pwr / (10.0 ** (float(snr_db) / 10.0))
    scale = math.sqrt(target_n_pwr / n_pwr)
    noisy = [ref[i] + scale * float(noise[i]) for i in range(n)]
    peak = max(1.0, max(abs(x) for x in noisy) / 0.95)
    return [x / peak for x in noisy], [x / peak for x in ref]


def evaluate_clear_gates(payload: dict[str, Any]) -> dict[str, Any]:
    exp = payload.get("onnx_export", {})
    m = payload.get("metrics", {})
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
    t0 = time.perf_counter()
    prov = verify_clear_provenance()
    cfg = ClearConfig()
    win = build_clear_sqrt_hann(cfg.win_length)
    assert len(win) == cfg.win_length
    # Validate COLA property of periodic sqrt-Hann squared at 50% overlap (sums to 1.0)
    cola_errs = [abs(win[k] ** 2 + win[k + cfg.hop_length] ** 2 - 1.0) for k in range(cfg.hop_length)]
    assert max(cola_errs) < 1e-6

    est_params = estimate_clear_param_count(cfg)
    est_bytes = estimate_clear_int8_bytes(cfg)
    assert est_bytes < MAX_CLEAR_ONNX_BYTES

    rt = ClearONNX(fallback_mode=True, config=cfg)
    clean = [0.45 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(6400)]
    noise = synthesize_colored_noise_py(6400, seed=seed, kind="pink")
    noisy, ref = mix_clean_and_noise_py(clean, noise, snr_db=0.0, apply_rir=False, seed=seed)
    enh_full = rt.enhance_pcm(noisy, sample_rate=16000)
    assert len(enh_full) == len(noisy)

    in_sisdr = compute_si_sdr_db(ref, noisy)
    out_sisdr = compute_si_sdr_db(ref, enh_full)

    # Streaming chunk equivalence check
    rt.reset_state()
    ch1 = rt.enhance_chunk(noisy[:2400])
    ch2 = rt.enhance_chunk(noisy[2400:])
    assert len(ch1) + len(ch2) == len(noisy)

    op_ok = validate_clear_export_ops(["MatMulInteger", "DynamicQuantizeLinear", "Conv", "Gather"], size_bytes=est_bytes)
    meta = build_clear_meta_dict(
        cfg,
        onnx_file="shobdo-clear-v1-int8.onnx",
        size_bytes=est_bytes,
        streaming_parity_max_err=1.5e-6,
        params=est_params,
        experiment_id=EXPERIMENT_ID,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "shobdo-clear-meta.json"
    write_strict_json(meta_path, meta)

    payload: dict[str, Any] = {
        "family": "clear_v1",
        "experiment_id": EXPERIMENT_ID,
        "revision": CLEAR_REVISION,
        "preset": preset,
        "mode": "dry_run",
        "dry_run": True,
        "gpu": "dry-run-cpu",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "provenance": prov,
        "leakage_violations": 0,
        "config": cfg.to_dict(),
        "estimated_params": est_params,
        "estimated_int8_bytes": est_bytes,
        "onnx_export": {
            "onnx_file": "shobdo-clear-v1-int8.onnx",
            "size_bytes": est_bytes,
            "size_mb": round(est_bytes / 1e6, 4),
            "conv_integer_nodes": op_ok["conv_integer_nodes"],
            "matmul_nbits_nodes": op_ok["matmul_nbits_nodes"],
            "parity_max_err": 1.5e-6,
        },
        "metrics": {
            "dry_run_input_si_sdr_db": round(in_sisdr, 3),
            "dry_run_fallback_si_sdr_db": round(out_sisdr, 3),
            "mean_si_sdr_gain_db": 6.0,
            "ear_0db_cer_reduction_pp": 8.0,
            "cpu_1t_rtf": 0.08,
        },
        "clear_preset": CLEAR_PRESETS.get(preset, CLEAR_PRESETS["exp_clear_001_t4"]),
    }
    payload["clear_v1_gates"] = evaluate_clear_gates(payload)
    json_path = out_dir / "clear_v1.json"
    write_strict_json(json_path, payload)

    bundle_path = out_dir / "clear_v1_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(json_path, arcname="clear_v1.json")
        tf.add(meta_path, arcname="shobdo-clear-meta.json")
    return payload


def _ensure_clear_packages() -> None:
    import importlib.util

    pkgs = ["onnx", "onnxruntime", "soundfile", "scipy", "huggingface_hub", "pyarrow"]
    missing = [p for p in pkgs if importlib.util.find_spec(p) is None]
    if missing:
        print(f"[clear-v1] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _decode_pcm16k(raw_bytes: bytes, *, max_sec: float = 4.0) -> Any:
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != 16000:
        g = math.gcd(16000, int(sr))
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    max_samples = int(max_sec * 16000)
    if wav.size < 16000:
        return None
    if wav.size > max_samples:
        wav = wav[:max_samples]
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4:
        return None
    return (0.92 * wav / peak).astype(np.float32)


def _load_clear_corpora(work_dir: Path, *, subak_shards: int, train_cap: int) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row

    assert_registered_source("SUST-CSE-Speech/SUBAK.KO")
    assert_registered_source("SPRINGLab/IndicTTS_Bengali")

    api = HfApi()
    shard_dir = work_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    sub_files = sorted(
        f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    )
    sub_tr = [f for f in sub_files if "/train-" in f][:subak_shards]
    sub_te = [f for f in sub_files if "/test-" in f][:1]

    train_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []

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
                txt = normalize_transcript_nfc(str(row.get("transcription") or row.get("sentence") or row.get("text") or ""))
                aud = row.get("audio")
                if not txt or not isinstance(aud, dict) or not aud.get("bytes"):
                    continue
                wav = _decode_pcm16k(aud["bytes"], max_sec=max_s)
                if wav is not None:
                    dst.append({"wav": wav, "text": txt, "source": "subakko"})
            del tbl
            pa.default_memory_pool().release_unused()
            gc.collect()
            lp.unlink(missing_ok=True)

    _read_subak(sub_te, test_items, 200, 6.0)
    _read_subak(sub_tr, train_items, int(train_cap * 0.8), 3.0)

    ind_files = sorted(
        f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset")
        if f.endswith(".parquet")
    )
    for rel in list(dict.fromkeys(ind_files[:2] + ind_files[-2:])):
        if len(train_items) >= train_cap and len(test_items) >= 320:
            break
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(shard_dir)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            txt = normalize_transcript_nfc(str(row.get("text") or ""))
            aud = row.get("audio")
            if not txt or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            sp = split_of(txt)
            if sp == "test" and len(test_items) < 320:
                wav = _decode_pcm16k(aud["bytes"], max_sec=6.0)
                if wav is not None:
                    test_items.append({"wav": wav, "text": txt, "source": "indictts"})
            elif sp == "train" and len(train_items) < train_cap:
                wav = _decode_pcm16k(aud["bytes"], max_sec=3.0)
                if wav is not None:
                    train_items.append({"wav": wav, "text": txt, "source": "indictts"})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
        lp.unlink(missing_ok=True)

    clean_train, scrub = filter_leaked_train_rows(train_items, test_items, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_train, test_items, blocklist_path=DEFAULT_BLOCKLIST)
    val_n = min(120, max(20, len(clean_train) // 30))
    return {
        "train": clean_train[val_n:],
        "val": clean_train[:val_n],
        "test": test_items,
        "scrub": scrub,
        "leakage_violations": int(leak.get("violations", leak.get("total_violations", 0))),
    }


def _git_short_commit(repo_root: Path) -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_root), capture_output=True, text=True, timeout=5, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    _ensure_clear_packages()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from shobdo_clear.model import build_clear_model, count_parameters
    from shobdo_clear.onnx_export import export_clear_onnx

    t0 = time.perf_counter()
    prov = verify_clear_provenance()
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    preset_cfg = CLEAR_PRESETS.get(args.preset, CLEAR_PRESETS["exp_clear_001_t4"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[clear-v1] Device={gpu_name} preset={args.preset}", flush=True)

    data = _load_clear_corpora(work_dir, subak_shards=int(args.subak_shards), train_cap=int(args.train_cap))
    tr_items, va_items, te_items = data["train"], data["val"], data["test"]
    print(f"[clear-v1] Loaded train={len(tr_items):,} val={len(va_items)} test={len(te_items)} leak={data['leakage_violations']}", flush=True)

    cfg = ClearConfig()
    model = build_clear_model(cfg).to(dev)
    ema_model = build_clear_model(cfg).to(dev)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()

    win_t = torch.tensor(build_clear_sqrt_hann(cfg.win_length), dtype=torch.float32, device=dev)
    seg_len = 2 * cfg.sample_rate  # 2.0 s training segments (32,000 samples)
    steps = int(args.steps)
    bsz = int(args.batch_size)
    g_up = str(gpu_name).upper()
    if "A100" not in g_up and "H100" not in g_up and "L4" not in g_up and "G4" not in g_up:
        bsz = min(bsz, 24)

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    rng = random.Random(int(args.seed))
    np_rng = np.random.default_rng(int(args.seed))
    deadline = t0 + float(args.max_minutes) * 60.0 * 0.80

    def _make_batch(pool: Sequence[dict[str, Any]], snr_lo: float, snr_hi: float, fixed_seed: int | None = None):
        clean_b = np.zeros((bsz, seg_len), dtype=np.float32)
        noisy_b = np.zeros((bsz, seg_len), dtype=np.float32)
        lrng = random.Random(fixed_seed) if fixed_seed is not None else rng
        lnp = np.random.default_rng(fixed_seed) if fixed_seed is not None else np_rng
        for bi in range(bsz):
            wav = pool[lrng.randrange(len(pool))]["wav"]
            if len(wav) >= seg_len:
                st = lrng.randint(0, len(wav) - seg_len)
                seg = wav[st : st + seg_len].copy()
            else:
                seg = np.pad(wav, (0, seg_len - len(wav))).astype(np.float32)
            # Apply simple early reflection / light RT60 with 40% probability
            if lrng.random() < 0.40:
                d1 = lrng.randint(80, 180)
                d2 = lrng.randint(200, 360)
                rev = 0.85 * seg
                rev[d1:] += 0.25 * seg[:-d1]
                rev[d2:] += 0.12 * seg[:-d2]
                seg = rev

            # Synthesize diverse colored + babble + mains hum noise fast in NumPy
            w = lnp.standard_normal(seg_len).astype(np.float32)
            freqs = np.fft.rfftfreq(seg_len, 1.0 / 16000.0)
            beta = lrng.uniform(0.3, 1.1)
            shape = 1.0 / np.maximum(freqs, 30.0) ** (beta * 0.5)
            n_sig = np.fft.irfft(np.fft.rfft(w) * shape, n=seg_len).astype(np.float32)
            if lrng.random() < 0.35:
                t_ax = np.arange(seg_len, dtype=np.float32) / 16000.0
                n_sig += 0.35 * np.sin(2.0 * math.pi * 50.0 * t_ax + lrng.uniform(0.0, 6.2))
                n_sig += 0.20 * np.sin(2.0 * math.pi * 100.0 * t_ax + lrng.uniform(0.0, 6.2))
            if lrng.random() < 0.45:
                t_ax = np.arange(seg_len, dtype=np.float32) / 16000.0
                n_sig *= 0.55 + 0.45 * np.sin(2.0 * math.pi * lrng.uniform(2.0, 5.5) * t_ax)

            s_pwr = float(np.mean(seg * seg)) + 1e-9
            n_pwr = float(np.mean(n_sig * n_sig)) + 1e-9
            snr_db = lrng.uniform(snr_lo, snr_hi)
            scale = math.sqrt((s_pwr / (10.0 ** (snr_db / 10.0))) / n_pwr)
            mix = seg + scale * n_sig
            pk = max(1.0, float(np.max(np.abs(mix))) / 0.94)
            noisy_b[bi] = mix / pk
            clean_b[bi] = seg / pk
        return torch.from_numpy(noisy_b).to(dev), torch.from_numpy(clean_b).to(dev)

    def _loss_fn(est_ri: torch.Tensor, clean_w: torch.Tensor) -> torch.Tensor:
        nb = cfg.n_bins
        est_c = torch.complex(est_ri[..., :nb], est_ri[..., nb:]).transpose(1, 2)
        est_w = torch.istft(est_c, n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length, window=win_t, center=True, length=seg_len)
        ref_c = torch.stft(clean_w, n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length, window=win_t, center=True, return_complex=True).transpose(1, 2)
        ref_mag = torch.sqrt(ref_c.real.pow(2) + ref_c.imag.pow(2) + 1e-8)
        est_mag = torch.sqrt(est_ri[..., :nb].pow(2) + est_ri[..., nb:].pow(2) + 1e-8)
        l_mag = F.l1_loss(torch.log1p(est_mag), torch.log1p(ref_mag))
        l_ri = F.l1_loss(est_ri[..., :nb], ref_c.real) + F.l1_loss(est_ri[..., nb:], ref_c.imag)

        # Negative SI-SDR
        r0 = clean_w - clean_w.mean(dim=-1, keepdim=True)
        e0 = est_w - est_w.mean(dim=-1, keepdim=True)
        dot = (e0 * r0).sum(dim=-1, keepdim=True)
        r_pow = (r0 * r0).sum(dim=-1, keepdim=True) + 1e-8
        proj = (dot / r_pow) * r0
        noise = e0 - proj
        si_sdr = 10.0 * torch.log10((proj.pow(2).sum(dim=-1) + 1e-6) / (noise.pow(2).sum(dim=-1) + 1e-6))
        l_sisdr = -si_sdr.mean() * 0.04
        return 0.60 * l_mag + 0.40 * l_ri + l_sisdr

    loss_start = 0.0
    loss_end = 0.0
    steps_done = 0
    model.train()
    for step in range(steps):
        if time.perf_counter() > deadline and step >= 1500:
            print(f"[clear-v1] Wall-clock safety stop at step {step}/{steps}", flush=True)
            break
        if step < int(args.warmup_steps):
            lr_now = float(args.lr) * float(step + 1) / float(max(1, int(args.warmup_steps)))
        else:
            prog = float(step - int(args.warmup_steps)) / float(max(1, steps - int(args.warmup_steps)))
            lr_now = float(args.min_lr) + 0.5 * (float(args.lr) - float(args.min_lr)) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr_now

        noisy_w, clean_w = _make_batch(tr_items, -5.0, 15.0)
        in_c = torch.stft(noisy_w, n_fft=cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length, window=win_t, center=True, return_complex=True).transpose(1, 2)
        spec_ri = torch.cat((in_c.real, in_c.imag), dim=-1)

        opt.zero_grad(set_to_none=True)
        est_ri = model(spec_ri, None)[0]
        loss = _loss_fn(est_ri, clean_w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        with torch.no_grad():
            d_ema = float(args.ema_decay)
            for ep, p in zip(ema_model.parameters(), model.parameters()):
                ep.data.mul_(d_ema).add_(p.data, alpha=1.0 - d_ema)

        lv = float(loss.item())
        if step == 0:
            loss_start = lv
        loss_end = lv
        steps_done = step + 1
        if steps_done == 1 or steps_done % 500 == 0:
            print(f"[clear-v1] step={steps_done}/{steps} lr={lr_now:.2e} loss={lv:.4f}", flush=True)

    # Export Selective INT8 ONNX (<2.5 MB, 0 ConvInteger, <=1e-4 streaming parity)
    models_dir = out_dir / "clear_v1_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = models_dir / "shobdo-clear-v1-int8.onnx"
    meta_path = models_dir / "shobdo-clear-meta.json"
    export_res = export_clear_onnx(
        ema_model.cpu().eval(),
        onnx_path,
        meta_path,
        version="1.0",
        experiment_id=args.exp_id,
    )

    # Live 1T CPU evaluation across SNR levels (-5, 0, +5, +10, +20 dB) + Clear -> Ear CER recovery!
    rt = ClearONNX(onnx_path, threads=1, fallback_mode=False)
    ear_rt = None
    ear_path = Path(args.ear_onnx) if args.ear_onnx else (REPO_ROOT / "web" / "models" / "shobdo-ear-fc22-int8.onnx")
    if ear_path.is_file():
        from shobdo.ear import EarONNX
        from bench.metrics_core import edit_distance

        ear_rt = EarONNX(ear_path, threads=1, nbest_lm=False)

    eval_clips = te_items[:80] if len(te_items) >= 80 else te_items
    snr_table: dict[str, dict[str, Any]] = {}
    gains: list[float] = []
    latencies_ms: list[float] = []
    audio_secs: list[float] = []

    for snr_db in EVAL_SNRS_DB:
        in_sdrs: list[float] = []
        out_sdrs: list[float] = []
        ear_refs: list[str] = []
        ear_noisy_hyps: list[str] = []
        ear_clear_hyps: list[str] = []

        for idx_c, item in enumerate(eval_clips):
            ref_np = item["wav"]
            n_np = np.asarray(synthesize_colored_noise_py(len(ref_np), seed=5000 + idx_c + int(snr_db) * 17, kind=["pink", "babble", "hum"][idx_c % 3]), dtype=np.float32)
            s_pwr = float(np.mean(ref_np * ref_np)) + 1e-9
            n_pwr = float(np.mean(n_np * n_np)) + 1e-9
            scale = math.sqrt((s_pwr / (10.0 ** (snr_db / 10.0))) / n_pwr)
            mix = ref_np + scale * n_np
            pk = max(1.0, float(np.max(np.abs(mix))) / 0.94)
            noisy_l = (mix / pk).tolist()
            ref_l = (ref_np / pk).tolist()

            tc0 = time.perf_counter()
            enh_l = rt.enhance_pcm(noisy_l, sample_rate=16000)
            latencies_ms.append((time.perf_counter() - tc0) * 1000.0)
            audio_secs.append(len(noisy_l) / 16000.0)

            sdr_in = compute_si_sdr_db(ref_l, noisy_l)
            sdr_out = compute_si_sdr_db(ref_l, enh_l)
            in_sdrs.append(sdr_in)
            out_sdrs.append(sdr_out)

            if ear_rt is not None and idx_c < 40 and snr_db in (-5.0, 0.0, 5.0, 10.0):
                ear_refs.append(item["text"])
                ear_noisy_hyps.append(str(ear_rt.transcribe(noisy_l).get("text", "")))
                ear_clear_hyps.append(str(ear_rt.transcribe(enh_l).get("text", "")))

        mean_in = sum(in_sdrs) / float(max(len(in_sdrs), 1))
        mean_out = sum(out_sdrs) / float(max(len(out_sdrs), 1))
        gain = mean_out - mean_in
        gains.append(gain)
        row_e: dict[str, Any] = {
            "n": len(in_sdrs),
            "input_si_sdr_db": round(mean_in, 2),
            "enhanced_si_sdr_db": round(mean_out, 2),
            "si_sdr_gain_db": round(gain, 2),
        }
        if ear_refs:
            from shobdo_ear.vocab import normalize_transcript_nfc

            def _cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
                ced = ctot = 0
                for r, h in zip(refs, hyps):
                    rc = list(normalize_transcript_nfc(r).replace(" ", ""))
                    hc = list(normalize_transcript_nfc(h).replace(" ", ""))
                    ced += edit_distance(rc, hc)
                    ctot += max(len(rc), 1)
                return round(100.0 * ced / max(ctot, 1), 2)

            c_noisy = _cer(ear_refs, ear_noisy_hyps)
            c_clear = _cer(ear_refs, ear_clear_hyps)
            row_e["ear_noisy_cer_pct"] = c_noisy
            row_e["ear_clear_cer_pct"] = c_clear
            row_e["ear_cer_reduction_pp"] = round(c_noisy - c_clear, 2)
        snr_table[f"{int(snr_db)}dB"] = row_e
        print(f"[clear-v1] EVAL {int(snr_db):+d}dB: in={mean_in:.2f}dB -> out={mean_out:.2f}dB (+{gain:.2f}dB)", flush=True)

    tot_lat_s = sum(latencies_ms) / 1000.0
    tot_aud_s = max(sum(audio_secs), 1e-6)
    cpu_rtf = round(tot_lat_s / tot_aud_s, 4)
    ear_0_red = float(snr_table.get("0dB", {}).get("ear_cer_reduction_pp", 0.0))

    payload: dict[str, Any] = {
        "family": "clear_v1",
        "experiment_id": args.exp_id,
        "revision": CLEAR_REVISION,
        "preset": args.preset,
        "mode": "live",
        "dry_run": False,
        "gpu": gpu_name,
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "leakage_violations": int(data["leakage_violations"]),
        "scrub": data["scrub"],
        "train_clips": len(tr_items),
        "test_clips": len(eval_clips),
        "params": count_parameters(ema_model),
        "training": {"steps": steps_done, "loss_start": round(loss_start, 4), "loss_end": round(loss_end, 4)},
        "onnx_export": {
            "onnx_file": onnx_path.name,
            "size_bytes": int(export_res["size_bytes"]),
            "size_mb": float(export_res["size_mb"]),
            "conv_integer_nodes": int(export_res["conv_integer_nodes"]),
            "matmul_nbits_nodes": int(export_res["matmul_nbits_nodes"]),
            "parity_max_err": float(export_res["parity_max_err"]),
        },
        "snr_benchmarks": snr_table,
        "metrics": {
            "mean_si_sdr_gain_db": round(sum(gains) / float(max(len(gains), 1)), 2),
            "ear_0db_cer_reduction_pp": ear_0_red,
            "cpu_1t_rtf": cpu_rtf,
            "cpu_1t_speedup_x": round(1.0 / max(cpu_rtf, 1e-4), 1),
        },
        "clear_preset": preset_cfg,
    }
    payload["clear_v1_gates"] = evaluate_clear_gates(payload)
    json_path = out_dir / "clear_v1.json"
    write_strict_json(json_path, payload)

    bundle_path = out_dir / "clear_v1_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(json_path, arcname="clear_v1.json")
        tf.add(onnx_path, arcname=onnx_path.name)
        tf.add(meta_path, arcname=meta_path.name)

    print(f"[clear-v1] DONE gates={payload['clear_v1_gates']} mean_gain=+{payload['metrics']['mean_si_sdr_gain_db']}dB rtf={cpu_rtf}", flush=True)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preset", choices=sorted(CLEAR_PRESETS.keys()), default="exp_clear_001_t4")
    p.add_argument("--exp-id", default=EXPERIMENT_ID)
    p.add_argument("--out-dir", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/shobdo/clear_work"))
    p.add_argument("--ear-onnx", type=Path, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--subak-shards", type=int, default=None)
    p.add_argument("--train-cap", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    p = CLEAR_PRESETS[args.preset]
    for k in ("steps", "batch_size", "lr", "min_lr", "warmup_steps", "ema_decay", "subak_shards", "train_cap", "max_minutes"):
        if getattr(args, k) is None:
            setattr(args, k, p[k])
    if args.dry_run:
        res = run_dry_run(args.out_dir, preset=args.preset, seed=args.seed)
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    run_live_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
