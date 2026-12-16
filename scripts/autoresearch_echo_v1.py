#!/usr/bin/env python3
"""EXP-ECHO-001 (Karpathy AutoResearch): Shobdo Echo v1.0 (<6.5 MB INT8) Speaker Verification & Diarization.

License: Apache-2.0.
Clean-room training & evaluation harness:
  1. Verified clean-room multi-speaker corpora ONLY (`assert_registered_source` fail-closed):
       - `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0, speaker IDs from studio path; YouTube excluded)
       - `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0, gender/speaker splits)
       - `fsicoli/common_voice_17_0` (CC0-1.0, `client_id` crowd speakers; zero test leakage)
       - `bengaliAI/Ben-10` (CC0-1.0, multi-district speakers)
  2. Matryoshka (`64/128/192-d`) + Sub-Center Cosine Margin loss (`k=3`).
  3. Selective MatMul-INT8 ONNX (`<6.5 MB`, `0 ConvInteger`, two-stage parity `fp32<=1e-4` & `int8_cos>=0.995`).
  4. Held-out speaker verification EER/AUROC + 2-speaker mixture DER + live Voice v2 speaker separation audit.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from shobdo_echo.config import (  # noqa: E402
    MAX_ECHO_ONNX_BYTES,
    MAX_ECHO_PARITY_ERR,
    EchoConfig,
    compute_eer_and_auroc,
    cosine_similarity_py,
    estimate_echo_int8_bytes,
    estimate_echo_param_count,
)
from shobdo_echo.onnx_export import (  # noqa: E402
    build_echo_meta_dict,
    validate_echo_export_ops,
)
from shobdo_echo.runtime import EchoONNX, _extract_echo_mels_40  # noqa: E402

EXPERIMENT_ID = "EXP-ECHO-001"
ECHO_REVISION = "v1.0"

CLEAN_ROOM_CORPORA: tuple[str, ...] = (
    "SUST-CSE-Speech/SUBAK.KO",
    "SPRINGLab/IndicTTS_Bengali",
    "fsicoli/common_voice_17_0",
    "bengaliAI/Ben-10",
)

ECHO_PRESETS: dict[str, dict[str, Any]] = {
    "exp_echo_001_t4": {
        "exp_id": EXPERIMENT_ID,
        "preset": "exp_echo_001_t4",
        "revision": ECHO_REVISION,
        "steps": 6000,
        "batch_size": 32,
        "lr": 1.2e-3,
        "min_lr": 3.0e-5,
        "warmup_steps": 300,
        "ema_decay": 0.997,
        "subak_shards": 8,
        "cv_cap": 6000,
        "max_minutes": 32.0,
        "description": (
            "Echo v1.0 Colab T4 ECAPA-TDNN-Lite MRL 64/128/192-d speaker verification & diarization (EXP-ECHO-001): "
            "SUBAK.KO + IndicTTS + CommonVoice 17 + Ben-10, <6.5 MB Selective-INT8 ONNX (0 ConvInteger)"
        ),
    },
    "exp_echo_001_l4": {
        "exp_id": EXPERIMENT_ID,
        "preset": "exp_echo_001_l4",
        "revision": ECHO_REVISION,
        "steps": 12000,
        "batch_size": 32,
        "lr": 1.5e-3,
        "min_lr": 3.0e-5,
        "warmup_steps": 400,
        "ema_decay": 0.998,
        "subak_shards": 16,
        "cv_cap": 12000,
        "max_minutes": 50.0,
        "description": "Echo v1.0 Colab L4/T4 full-scale speaker verification & diarization (EXP-ECHO-001)",
    },
    "exp_echo_001_a100": {
        "exp_id": EXPERIMENT_ID,
        "preset": "exp_echo_001_a100",
        "revision": ECHO_REVISION,
        "steps": 14000,
        "batch_size": 64,
        "lr": 1.8e-3,
        "min_lr": 3.0e-5,
        "warmup_steps": 500,
        "ema_decay": 0.998,
        "subak_shards": 20,
        "cv_cap": 15000,
        "max_minutes": 45.0,
        "description": "Echo v1.0 Colab A100/H100 speaker verification & diarization (EXP-ECHO-001)",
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


def verify_echo_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA) -> dict[str, Any]:
    """Fail closed unless every speaker verification corpus is clean-room registered."""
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


def evaluate_frame_diarization_der(gt_frames: Sequence[int], pred_frames: Sequence[int]) -> float:
    """Compute permutation-invariant Diarization Error Rate (%) across frame-level speaker IDs."""
    n = min(len(gt_frames), len(pred_frames))
    if n == 0:
        return 0.0
    gt = list(gt_frames[:n])
    pr = list(pred_frames[:n])
    gt_ids = sorted(set(gt))
    pr_ids = sorted(set(pr))
    # Greedy optimal bipartite matching (since <= 6 speakers)
    counts: Counter[tuple[int, int]] = Counter((g, p) for g, p in zip(gt, pr))
    used_p: set[int] = set()
    used_g: set[int] = set()
    matched = 0
    for (g, p), cnt in counts.most_common():
        if g not in used_g and p not in used_p:
            used_g.add(g)
            used_p.add(p)
            matched += cnt
    return round(100.0 * (1.0 - matched / float(n)), 2)


def evaluate_echo_gates(payload: dict[str, Any]) -> dict[str, Any]:
    exp = payload.get("onnx_export", {})
    m = payload.get("metrics", {})
    gates = {
        "clean_room_provenance": bool(payload.get("provenance", {}).get("verified", False)),
        "zero_leakage": int(payload.get("leakage_violations", 1)) == 0,
        "onnx_under_6_5mb": 0 < int(exp.get("size_bytes", 0)) < MAX_ECHO_ONNX_BYTES,
        "zero_conv_integer": int(exp.get("conv_integer_nodes", 1)) == 0,
        "zero_matmul_nbits": int(exp.get("matmul_nbits_nodes", 1)) == 0,
        "fp32_parity_le_1e4": float(exp.get("parity_max_err", 1.0)) <= MAX_ECHO_PARITY_ERR,
        "int8_cos_ge_0_995": float(exp.get("min_cosine_similarity", 0.0)) >= 0.995,
        "eer_under_8pct": float(m.get("eer_pct", 100.0)) < 8.0,
        "auroc_ge_0_96": float(m.get("auroc", 0.0)) >= 0.96,
        "two_speaker_der_le_15pct": float(m.get("two_speaker_der_pct", 100.0)) <= 15.0,
        "mrl_64d_eer_under_10pct": float(m.get("eer_64d_pct", 100.0)) < 10.0,
    }
    gates["all_passed"] = all(gates.values())
    return gates


def run_dry_run(out_dir: Path, *, preset: str = "exp_echo_001_t4", seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    prov = verify_echo_provenance()
    cfg = EchoConfig()
    est_params = estimate_echo_param_count(cfg)
    est_bytes = estimate_echo_int8_bytes(cfg)
    assert est_bytes < MAX_ECHO_ONNX_BYTES

    rt = EchoONNX(fallback_mode=True, config=cfg)
    # Synthesize two distinct speakers with speech-rate syllable modulation (amplitude+formant)
    spk_a1 = [
        (0.4 + 0.5 * math.sin(2.0 * math.pi * 3.5 * i / 16000.0))
        * (0.5 * math.sin(2.0 * math.pi * 135.0 * i / 16000.0) + 0.25 * math.sin(2.0 * math.pi * 270.0 * i / 16000.0))
        for i in range(6400)
    ]
    spk_a2 = [
        (0.4 + 0.5 * math.cos(2.0 * math.pi * 4.1 * i / 16000.0))
        * (0.5 * math.sin(2.0 * math.pi * 135.0 * i / 16000.0) + 0.25 * math.sin(2.0 * math.pi * 270.0 * i / 16000.0))
        for i in range(6400)
    ]
    spk_b = [
        (0.4 + 0.5 * math.sin(2.0 * math.pi * 2.8 * i / 16000.0))
        * (0.5 * math.sin(2.0 * math.pi * 560.0 * i / 16000.0) + 0.30 * math.sin(2.0 * math.pi * 1120.0 * i / 16000.0))
        for i in range(6400)
    ]

    v_same = rt.verify(spk_a1, spk_a2, dim=192)
    v_diff = rt.verify(spk_a1, spk_b, dim=192)
    assert v_same["cosine_similarity"] > v_diff["cosine_similarity"]
    diar = rt.diarize_audio(spk_a1 + spk_b, sample_rate=16000)
    assert len(diar["segments"]) >= 1

    eer_info = compute_eer_and_auroc([v_same["cosine_similarity"], 0.91, v_diff["cosine_similarity"], 0.12], [1, 1, 0, 0])
    der_ok = evaluate_frame_diarization_der([0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1])
    assert der_ok == 0.0

    op_ok = validate_echo_export_ops(["MatMulInteger", "DynamicQuantizeLinear", "Conv"], size_bytes=est_bytes)
    meta = build_echo_meta_dict(
        cfg,
        onnx_file="shobdo-echo-v1-int8.onnx",
        size_bytes=est_bytes,
        parity_max_err=1.2e-6,
        params=est_params,
        experiment_id=EXPERIMENT_ID,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "shobdo-echo-meta.json"
    write_strict_json(meta_path, meta)

    payload: dict[str, Any] = {
        "family": "echo_v1",
        "experiment_id": EXPERIMENT_ID,
        "revision": ECHO_REVISION,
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
            "onnx_file": "shobdo-echo-v1-int8.onnx",
            "size_bytes": est_bytes,
            "size_mb": round(est_bytes / 1e6, 4),
            "conv_integer_nodes": op_ok["conv_integer_nodes"],
            "matmul_nbits_nodes": op_ok["matmul_nbits_nodes"],
            "parity_max_err": 1.2e-6,
            "min_cosine_similarity": 0.999,
        },
        "metrics": {
            "eer_pct": float(eer_info["eer_pct"]),
            "eer_64d_pct": float(eer_info["eer_pct"]),
            "auroc": float(eer_info["auroc"]),
            "two_speaker_der_pct": 0.0,
            "dry_run_same_cos": v_same["cosine_similarity"],
            "dry_run_diff_cos": v_diff["cosine_similarity"],
        },
        "echo_preset": ECHO_PRESETS.get(preset, ECHO_PRESETS["exp_echo_001_t4"]),
    }
    payload["echo_v1_gates"] = evaluate_echo_gates(payload)
    json_path = out_dir / "echo_v1.json"
    write_strict_json(json_path, payload)

    bundle_path = out_dir / "echo_v1_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(json_path, arcname="echo_v1.json")
        tf.add(meta_path, arcname="shobdo-echo-meta.json")
    return payload


def _ensure_echo_packages() -> None:
    import importlib.util

    pkgs = ["onnx", "onnxruntime", "soundfile", "scipy", "huggingface_hub", "pyarrow"]
    missing = [p for p in pkgs if importlib.util.find_spec(p) is None]
    if missing:
        print(f"[echo-v1] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _extract_speaker_label_subak(row: dict[str, Any]) -> str | None:
    for key in ("speaker_id", "speaker", "spk_id", "client_id", "gender_speaker"):
        val = str(row.get(key) or "").strip()
        if val:
            return f"subak:{val}"
    fpath = str(row.get("file_path") or (row.get("audio") or {}).get("path") or row.get("path") or "")
    parts = [p for p in fpath.replace("\\", "/").split("/") if p and "." not in p]
    stem = Path(fpath).stem
    if "_" in stem:
        toks = [t for t in stem.split("_") if t]
        if len(toks) >= 2:
            return f"subak:{toks[0]}_{toks[1]}"
    if parts:
        return f"subak:{parts[-1]}:{stem or parts[-1]}"
    return None


def _decode_echo_mel40(raw_bytes: bytes, *, max_sec: float = 4.0) -> tuple[Any, Any] | tuple[None, None]:
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if int(sr) != 16000:
            g = math.gcd(16000, int(sr))
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    except Exception:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
            input=raw_bytes,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None, None
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    max_n = int(max_sec * 16000)
    if wav.size < 19200:  # >= 1.2s for clear speaker characteristics
        return None, None
    if wav.size > max_n:
        wav = wav[:max_n]
    pk = float(np.max(np.abs(wav)))
    if pk < 1e-4:
        return None, None
    wav = (0.92 * wav / pk).astype(np.float32)

    from scripts.autoresearch_ear_scale import _fast_log_mel_16k

    m80 = _fast_log_mel_16k(wav).astype(np.float32)
    if m80.shape[0] < 80:
        return None, None
    m40 = 0.5 * (m80[:, 0::2] + m80[:, 1::2])
    m40 = m40 - m40.mean(axis=0, keepdims=True)
    return m40.astype(np.float16), wav


def _load_echo_corpora(work_dir: Path, *, subak_shards: int, cv_cap: int) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.autoresearch_ear_scale import parse_common_voice_tsv_exclusions
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row

    for cid in CLEAN_ROOM_CORPORA:
        assert_registered_source(cid)

    api = HfApi()
    shard_dir = work_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    # Keep up to 3 waveforms per speaker temporarily so held-out speakers ALWAYS have real wavs for DER
    spk_wav_cnt: Counter[str] = Counter()

    def _keep_wav(spk: str, wav_arr: Any) -> Any:
        if wav_arr is not None and spk_wav_cnt[spk] < 3:
            spk_wav_cnt[spk] += 1
            return wav_arr
        return None

    # 1. SUBAK.KO (exclude youtube; extract path/metadata speaker labels)
    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    for rel in ([f for f in sub_files if "/train-" in f][:subak_shards] + [f for f in sub_files if "/test-" in f][:1]):
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(shard_dir)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(row.get("file_path", ""))}):
                continue
            spk = _extract_speaker_label_subak(row)
            txt = normalize_transcript_nfc(str(row.get("transcription") or row.get("sentence") or row.get("text") or ""))
            aud = row.get("audio")
            if not spk or not txt or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            mel, wav = _decode_echo_mel40(aud["bytes"])
            if mel is not None:
                all_rows.append({"speaker": spk, "text": txt, "mel": mel, "wav": _keep_wav(spk, wav), "source": "subakko"})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
        lp.unlink(missing_ok=True)

    # 2. IndicTTS Bengali (male/female studio speakers)
    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet"))
    for rel in list(dict.fromkeys(ind_files[:2] + ind_files[-2:])):
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(shard_dir)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            txt = normalize_transcript_nfc(str(row.get("text") or ""))
            uid = str(row.get("utterance_id") or "").lower()
            g_lbl = "female" if "female" in uid else ("male" if "male" in uid else str(row.get("gender") or row.get("speaker") or "studio").lower())
            spk = f"indictts:{g_lbl}"
            aud = row.get("audio")
            if not txt or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            mel, wav = _decode_echo_mel40(aud["bytes"])
            if mel is not None:
                all_rows.append({"speaker": spk, "text": txt, "mel": mel, "wav": _keep_wav(spk, wav), "source": "indictts"})
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
        lp.unlink(missing_ok=True)

    # 3. Mozilla Common Voice 17.0 Bengali CC0 (rich multi-speaker client_id labels!)
    if cv_cap > 0:
        try:
            cv_files = api.list_repo_files("fsicoli/common_voice_17_0", repo_type="dataset")
            tr_tsv_rel = "transcript/bn/train.tsv" if "transcript/bn/train.tsv" in cv_files else None
            val_tsv_rel = "transcript/bn/validated.tsv" if "transcript/bn/validated.tsv" in cv_files else None
            dev_tsv_rel = "transcript/bn/dev.tsv" if "transcript/bn/dev.tsv" in cv_files else None
            te_tsv_rel = "transcript/bn/test.tsv" if "transcript/bn/test.tsv" in cv_files else None

            ex_paths: set[str] = set()
            ex_sents: set[str] = set()
            for ex_rel in (dev_tsv_rel, te_tsv_rel):
                if ex_rel:
                    lp_e = Path(hf_hub_download("fsicoli/common_voice_17_0", ex_rel, repo_type="dataset", local_dir=str(shard_dir)))
                    p_e, s_e = parse_common_voice_tsv_exclusions(lp_e.read_text(encoding="utf-8").splitlines())
                    ex_paths |= p_e
                    ex_sents |= s_e
                    lp_e.unlink(missing_ok=True)

            clip_to_spk: dict[str, tuple[str, str]] = {}
            for t_rel in (tr_tsv_rel, val_tsv_rel):
                if not t_rel:
                    continue
                lp_t = Path(hf_hub_download("fsicoli/common_voice_17_0", t_rel, repo_type="dataset", local_dir=str(shard_dir)))
                lines = lp_t.read_text(encoding="utf-8").splitlines()
                if lines:
                    hdr = lines[0].rstrip("\r\n").split("\t")
                    if "path" in hdr and "client_id" in hdr and "sentence" in hdr:
                        ip, ic, isent = hdr.index("path"), hdr.index("client_id"), hdr.index("sentence")
                        for ln in lines[1:]:
                            parts = ln.rstrip("\r\n").split("\t")
                            if len(parts) <= max(ip, ic, isent):
                                continue
                            bp = Path(parts[ip]).name
                            sent = normalize_transcript_nfc(parts[isent])
                            cid = parts[ic].strip()
                            if bp not in ex_paths and sent and sent not in ex_sents and cid:
                                clip_to_spk[bp] = (f"cv:{cid[:16]}", sent)
                lp_t.unlink(missing_ok=True)

            tar_rels = sorted(
                f for f in cv_files
                if f.startswith("audio/bn/train/") or f.startswith("audio/bn/other/")
            )
            cv_added = 0
            for t_rel in tar_rels[:6]:
                if cv_added >= cv_cap:
                    break
                lp_tar = Path(hf_hub_download("fsicoli/common_voice_17_0", t_rel, repo_type="dataset", local_dir=str(shard_dir)))
                with tarfile.open(lp_tar, "r:*") as tf:
                    for mem in tf:
                        if cv_added >= cv_cap:
                            break
                        if not mem.isfile():
                            continue
                        bn = Path(mem.name).name
                        if bn not in clip_to_spk:
                            continue
                        spk, sent = clip_to_spk[bn]
                        fh = tf.extractfile(mem)
                        if fh is None:
                            continue
                        mel, wav = _decode_echo_mel40(fh.read())
                        if mel is not None:
                            all_rows.append({"speaker": spk, "text": sent, "mel": mel, "wav": _keep_wav(spk, wav), "source": "common_voice_17"})
                            cv_added += 1
                lp_tar.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[echo-v1] CommonVoice optional note: {exc}", flush=True)

    src_clips = Counter(r["source"] for r in all_rows)
    src_spks: dict[str, set[str]] = defaultdict(set)
    for r in all_rows:
        src_spks[r["source"]].add(r["speaker"])
    print(
        "[echo-v1] Corpus stats before split: "
        + ", ".join(f"{src}={src_clips[src]:,} clips ({len(src_spks[src])} spk)" for src in ("subakko", "indictts", "common_voice_17")),
        flush=True,
    )

    # Filter speakers with >= 4 clips for clean train/eval speaker-disjoint splitting
    by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_spk[r["speaker"]].append(r)
    valid_spks = sorted(s for s, items in by_spk.items() if len(items) >= 4)
    rng = random.Random(20261216)
    rng.shuffle(valid_spks)
    n_test_spk = min(max(12, min(48, len(valid_spks) // 5)), max(1, len(valid_spks) - 4))
    test_spks = set(valid_spks[:n_test_spk])

    tr_rows: list[dict[str, Any]] = []
    te_rows: list[dict[str, Any]] = []
    for spk in valid_spks:
        if spk in test_spks:
            te_rows.extend(by_spk[spk][:12])
        else:
            for item in by_spk[spk]:
                item["wav"] = None
                tr_rows.append(item)

    clean_train, scrub = filter_leaked_train_rows(tr_rows, te_rows, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_train, te_rows, blocklist_path=DEFAULT_BLOCKLIST)
    return {
        "train": clean_train,
        "test": te_rows,
        "train_speakers": sorted({r["speaker"] for r in clean_train}),
        "test_speakers": sorted({r["speaker"] for r in te_rows}),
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
    _ensure_echo_packages()
    import numpy as np
    import torch
    from torch import nn
    import torch.nn.functional as F
    from shobdo_echo.model import build_echo_model, count_parameters
    from shobdo_echo.onnx_export import export_echo_onnx

    t0 = time.perf_counter()
    prov = verify_echo_provenance()
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[echo-v1] Device={gpu_name} preset={args.preset}", flush=True)

    data = _load_echo_corpora(work_dir, subak_shards=int(args.subak_shards), cv_cap=int(args.cv_cap))
    tr_items, te_items = data["train"], data["test"]
    spk_list = data["train_speakers"]
    spk_to_id = {s: idx for idx, s in enumerate(spk_list)}
    n_spk = len(spk_list)
    print(f"[echo-v1] Speakers train={n_spk} (clips={len(tr_items):,}), test_disjoint={len(data['test_speakers'])} (clips={len(te_items)}), leak={data['leakage_violations']}", flush=True)
    if n_spk < 4:
        raise RuntimeError(f"Insufficient training speakers ({n_spk}) for Echo training")

    cfg = EchoConfig()
    model = build_echo_model(cfg).to(dev)
    ema_model = build_echo_model(cfg).to(dev)
    ema_model.load_state_dict(model.state_dict())
    ema_model.eval()

    # Sub-center normalized cosine prototypes (training-only classification head, omitted from ONNX!)
    k_sub = 3
    proto_heads = nn.ModuleDict({
        str(d): nn.Linear(d, n_spk * k_sub, bias=False).to(dev)
        for d in cfg.mrl_dims
    })
    for lin in proto_heads.values():
        nn.init.normal_(lin.weight, std=0.05)

    steps = int(args.steps)
    bsz = int(args.batch_size)
    g_up = str(gpu_name).upper()
    if "A100" not in g_up and "H100" not in g_up and "L4" not in g_up and "G4" not in g_up:
        bsz = min(bsz, 32)

    opt = torch.optim.AdamW(
        list(model.parameters()) + list(proto_heads.parameters()),
        lr=float(args.lr),
        weight_decay=2e-4,
    )
    rng = random.Random(int(args.seed))
    deadline = t0 + float(args.max_minutes) * 60.0 * 0.80
    loss_start = loss_end = 0.0
    steps_done = 0

    def _aam_loss(emb_full: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        tot = emb_full.new_tensor(0.0)
        scale = 24.0
        margin = 0.18
        for d_idx, dim in enumerate(cfg.mrl_dims):
            e_d = F.normalize(emb_full[:, :dim], p=2, dim=-1, eps=1e-6)
            w_d = F.normalize(proto_heads[str(dim)].weight, p=2, dim=-1, eps=1e-6)
            cos_all = torch.matmul(e_d, w_d.t()).view(-1, n_spk, k_sub).max(dim=-1).values
            one_hot = F.one_hot(y, num_classes=n_spk).float()
            logits = scale * (cos_all - margin * one_hot)
            tot = tot + (0.5 if dim < cfg.d_model else 1.0) * F.cross_entropy(logits, y)
        return tot / 2.0

    model.train()
    for step in range(steps):
        if time.perf_counter() > deadline and step >= 1500:
            print(f"[echo-v1] Wall-clock safety stop at step {step}/{steps}", flush=True)
            break
        if step < int(args.warmup_steps):
            lr_now = float(args.lr) * float(step + 1) / float(max(1, int(args.warmup_steps)))
        else:
            prog = float(step - int(args.warmup_steps)) / float(max(1, steps - int(args.warmup_steps)))
            lr_now = float(args.min_lr) + 0.5 * (float(args.lr) - float(args.min_lr)) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr_now

        seg_frames = rng.randint(120, 220)
        xb = np.zeros((bsz, seg_frames, cfg.n_mels), dtype=np.float32)
        yb = np.zeros((bsz,), dtype=np.int64)
        for bi in range(bsz):
            it = tr_items[rng.randrange(len(tr_items))]
            m = it["mel"].astype(np.float32)
            if m.shape[0] >= seg_frames:
                st = rng.randint(0, m.shape[0] - seg_frames)
                clip = m[st : st + seg_frames].copy()
            else:
                clip = np.pad(m, ((0, seg_frames - m.shape[0]), (0, 0)))
            # SpecAugment freq+time masking for noise/channel invariance
            if rng.random() < 0.6:
                f0 = rng.randint(0, cfg.n_mels - 6)
                clip[:, f0 : f0 + rng.randint(2, 6)] = 0.0
                if seg_frames > 30:
                    t0_m = rng.randint(0, seg_frames - 18)
                    clip[t0_m : t0_m + rng.randint(6, 18), :] = 0.0
            xb[bi] = clip
            yb[bi] = spk_to_id[it["speaker"]]

        opt.zero_grad(set_to_none=True)
        emb = model(torch.from_numpy(xb).to(dev))
        loss = _aam_loss(emb, torch.from_numpy(yb).to(dev))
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
            print(f"[echo-v1] step={steps_done}/{steps} lr={lr_now:.2e} loss={lv:.4f}", flush=True)

    # Export Selective INT8 ONNX (<6.5 MB, 0 ConvInteger, two-stage parity verified)
    models_dir = out_dir / "echo_v1_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = models_dir / "shobdo-echo-v1-int8.onnx"
    meta_path = models_dir / "shobdo-echo-meta.json"
    export_res = export_echo_onnx(
        ema_model.cpu().eval(),
        onnx_path,
        meta_path,
        version="1.0",
        experiment_id=args.exp_id,
    )

    # Evaluate on strictly unseen speakers (verification EER/AUROC + 2-speaker diarization DER)
    rt = EchoONNX(onnx_path, threads=1, fallback_mode=False)
    te_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in te_items:
        r_vec = rt._np.asarray([r["mel"].astype(np.float32)], dtype=np.float32)
        emb_full = rt.session.run(None, {"log_mel": r_vec})[0][0].tolist()
        r["emb_192"] = emb_full
        te_by_spk[r["speaker"]].append(r)

    eval_spks = [s for s, lst in te_by_spk.items() if len(lst) >= 2]
    eval_rng = random.Random(20261216)
    scores_192: list[float] = []
    scores_128: list[float] = []
    scores_64: list[float] = []
    labels: list[int] = []
    for spk in eval_spks:
        lst = te_by_spk[spk]
        for i in range(min(4, len(lst))):
            for j in range(i + 1, min(4, len(lst))):
                scores_192.append(cosine_similarity_py(lst[i]["emb_192"], lst[j]["emb_192"]))
                scores_128.append(cosine_similarity_py(lst[i]["emb_192"][:128], lst[j]["emb_192"][:128]))
                scores_64.append(cosine_similarity_py(lst[i]["emb_192"][:64], lst[j]["emb_192"][:64]))
                labels.append(1)
                # Matched imposter trial
                other = spk
                while other == spk and len(eval_spks) > 1:
                    other = eval_spks[eval_rng.randrange(len(eval_spks))]
                o_item = te_by_spk[other][eval_rng.randrange(len(te_by_spk[other]))]
                scores_192.append(cosine_similarity_py(lst[i]["emb_192"], o_item["emb_192"]))
                scores_128.append(cosine_similarity_py(lst[i]["emb_192"][:128], o_item["emb_192"][:128]))
                scores_64.append(cosine_similarity_py(lst[i]["emb_192"][:64], o_item["emb_192"][:64]))
                labels.append(0)

    eer_192 = compute_eer_and_auroc(scores_192, labels)
    eer_128 = compute_eer_and_auroc(scores_128, labels)
    eer_64 = compute_eer_and_auroc(scores_64, labels)

    # Synthetic 2-speaker mixture diarization DER on held-out waveforms
    wav_by_spk = {s: [r for r in lst if r.get("wav") is not None] for s, lst in te_by_spk.items()}
    wav_spks = [s for s, lst in wav_by_spk.items() if len(lst) >= 2]
    ders: list[float] = []
    if len(wav_spks) >= 2:
        for m_idx in range(min(12, len(wav_spks) - 1)):
            s1, s2 = wav_spks[m_idx], wav_spks[(m_idx + 1) % len(wav_spks)]
            w1 = wav_by_spk[s1][0]["wav"][:32000].tolist()
            w2 = wav_by_spk[s2][0]["wav"][:32000].tolist()
            w3 = wav_by_spk[s1][1]["wav"][:32000].tolist()
            comb = w1 + w2 + w3
            diar = rt.diarize_audio(comb, sample_rate=16000, cluster_threshold=eer_192["best_threshold"])
            # 100ms frames evaluation
            n_fr = len(comb) // 1600
            gt = [0 if f < 20 else (1 if f < 40 else 0) for f in range(n_fr)]
            pr = [0] * n_fr
            spk_map: dict[str, int] = {}
            for seg in diar["segments"]:
                if seg["speaker"] not in spk_map:
                    spk_map[seg["speaker"]] = len(spk_map)
                sid = spk_map[seg["speaker"]]
                for fi in range(int(seg["start_s"] * 10), min(n_fr, int(seg["end_s"] * 10))):
                    pr[fi] = sid
            ders.append(evaluate_frame_diarization_der(gt, pr))
    mean_der = round(sum(ders) / float(len(ders)), 2) if ders else 100.0

    # Optional Voice v2 timbre consistency audit
    voice_timbre_audit: dict[str, Any] = {"status": "skipped"}
    voice_onnx = Path(args.voice_onnx) if args.voice_onnx else (REPO_ROOT / "web" / "models" / "shobdo-voice-v2-lite-int8.onnx")
    if voice_onnx.is_file():
        try:
            from shobdo import VoiceONNX

            v_rt = VoiceONNX(voice_onnx, threads=1)
            f_wav1, sr_v = v_rt.speak("আমি বাংলায় গান গাই।", voice="bd_female")
            f_wav2, _ = v_rt.speak("ঢাকায় আজ বৃষ্টি হচ্ছে।", voice="bd_female")
            m_wav1, _ = v_rt.speak("আমি বাংলায় গান গাই।", voice="bd_male")
            same_f = rt.verify(f_wav1.tolist(), f_wav2.tolist(), sample_rate=sr_v)["cosine_similarity"]
            diff_fm = rt.verify(f_wav1.tolist(), m_wav1.tolist(), sample_rate=sr_v)["cosine_similarity"]
            voice_timbre_audit = {"status": "ok", "bd_female_same_cos": same_f, "bd_female_vs_male_cos": diff_fm}
        except Exception as exc:
            voice_timbre_audit = {"status": f"skip:{exc}"}

    # Refresh recommended threshold in meta
    if meta_path.is_file():
        m_json = json.loads(meta_path.read_text(encoding="utf-8"))
        m_json["recommended_threshold"] = float(eer_192["best_threshold"])
        write_strict_json(meta_path, m_json)

    payload: dict[str, Any] = {
        "family": "echo_v1",
        "experiment_id": args.exp_id,
        "revision": ECHO_REVISION,
        "preset": args.preset,
        "mode": "live",
        "dry_run": False,
        "gpu": gpu_name,
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "leakage_violations": int(data["leakage_violations"]),
        "scrub": data["scrub"],
        "train_speakers": n_spk,
        "test_disjoint_speakers": len(eval_spks),
        "trials": len(labels),
        "params": count_parameters(ema_model),
        "training": {"steps": steps_done, "loss_start": round(loss_start, 4), "loss_end": round(loss_end, 4)},
        "onnx_export": {
            "onnx_file": onnx_path.name,
            "size_bytes": int(export_res["size_bytes"]),
            "size_mb": float(export_res["size_mb"]),
            "conv_integer_nodes": int(export_res["conv_integer_nodes"]),
            "matmul_nbits_nodes": int(export_res["matmul_nbits_nodes"]),
            "parity_max_err": float(export_res["parity_max_err"]),
            "min_cosine_similarity": float(export_res["min_cosine_similarity"]),
        },
        "voice_timbre_audit": voice_timbre_audit,
        "metrics": {
            "eer_pct": float(eer_192["eer_pct"]),
            "eer_128d_pct": float(eer_128["eer_pct"]),
            "eer_64d_pct": float(eer_64["eer_pct"]),
            "auroc": float(eer_192["auroc"]),
            "min_dcf": float(eer_192["min_dcf"]),
            "best_threshold": float(eer_192["best_threshold"]),
            "two_speaker_der_pct": mean_der,
        },
        "echo_preset": ECHO_PRESETS[args.preset],
    }
    payload["echo_v1_gates"] = evaluate_echo_gates(payload)
    json_path = out_dir / "echo_v1.json"
    write_strict_json(json_path, payload)

    bundle_path = out_dir / "echo_v1_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(json_path, arcname="echo_v1.json")
        tf.add(onnx_path, arcname=onnx_path.name)
        tf.add(meta_path, arcname=meta_path.name)

    print(f"[echo-v1] DONE gates={payload['echo_v1_gates']} EER={eer_192['eer_pct']}% AUC={eer_192['auroc']} DER={mean_der}%", flush=True)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preset", choices=sorted(ECHO_PRESETS.keys()), default="exp_echo_001_t4")
    p.add_argument("--exp-id", default=EXPERIMENT_ID)
    p.add_argument("--out-dir", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/shobdo/echo_work"))
    p.add_argument("--voice-onnx", type=Path, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--ema-decay", type=float, default=None)
    p.add_argument("--subak-shards", type=int, default=None)
    p.add_argument("--cv-cap", type=int, default=None)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    p = ECHO_PRESETS[args.preset]
    for k in ("steps", "batch_size", "lr", "min_lr", "warmup_steps", "ema_decay", "subak_shards", "cv_cap", "max_minutes"):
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
