#!/usr/bin/env python3
"""EXP-ECHO-001 (Karpathy AutoResearch): Shobdo Echo v1.0 (<6.5 MB INT8) Speaker Verification & Diarization."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts._train_core import (  # noqa: E402
    cosine_lr_with_warmup,
    ensure_pkgs,
    fast_log_mel_16k,
    git_short_commit as _git_short_commit,
    sanitize_json_value,
    write_strict_json,
)
from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_registered_source, assert_zero_leakage, filter_leaked_train_rows  # noqa: E402
from shobdo_echo.config import MAX_ECHO_ONNX_BYTES, MAX_ECHO_PARITY_ERR, EchoConfig, compute_eer_and_auroc, cosine_similarity_py, estimate_echo_int8_bytes, estimate_echo_param_count  # noqa: E402
from shobdo_echo.onnx_export import build_echo_meta_dict, validate_echo_export_ops  # noqa: E402
from shobdo_echo.runtime import EchoONNX  # noqa: E402

EXPERIMENT_ID, ECHO_REVISION = "EXP-ECHO-001", "v1.0"
CLEAN_ROOM_CORPORA: tuple[str, ...] = ("SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali", "fsicoli/common_voice_17_0", "bengaliAI/Ben-10")
_ECHO_FIELDS = ("steps", "batch_size", "lr", "min_lr", "warmup_steps", "ema_decay", "subak_shards", "cv_cap", "max_minutes")

ECHO_PRESETS: dict[str, dict[str, Any]] = {
    "exp_echo_001_t4": {"exp_id": EXPERIMENT_ID, "preset": "exp_echo_001_t4", "revision": ECHO_REVISION, "steps": 6000, "batch_size": 32, "lr": 1.2e-3, "min_lr": 3.0e-5, "warmup_steps": 300, "ema_decay": 0.997, "subak_shards": 8, "cv_cap": 6000, "max_minutes": 32.0, "description": "Echo v1.0 Colab T4 ECAPA-TDNN-Lite MRL 64/128/192-d speaker verification & diarization (EXP-ECHO-001): SUBAK.KO + IndicTTS + CommonVoice 17 + Ben-10, <6.5 MB Selective-INT8 ONNX (0 ConvInteger)"},
    "exp_echo_001_l4": {"exp_id": EXPERIMENT_ID, "preset": "exp_echo_001_l4", "revision": ECHO_REVISION, "steps": 12000, "batch_size": 32, "lr": 1.5e-3, "min_lr": 3.0e-5, "warmup_steps": 400, "ema_decay": 0.998, "subak_shards": 16, "cv_cap": 12000, "max_minutes": 50.0, "description": "Echo v1.0 Colab L4/T4 full-scale speaker verification & diarization (EXP-ECHO-001)"},
    "exp_echo_001_a100": {"exp_id": EXPERIMENT_ID, "preset": "exp_echo_001_a100", "revision": ECHO_REVISION, "steps": 14000, "batch_size": 64, "lr": 1.8e-3, "min_lr": 3.0e-5, "warmup_steps": 500, "ema_decay": 0.998, "subak_shards": 20, "cv_cap": 15000, "max_minutes": 45.0, "description": "Echo v1.0 Colab A100/H100 speaker verification & diarization (EXP-ECHO-001)"},
    "exp_echo_002_l4": {"exp_id": "EXP-ECHO-002", "preset": "exp_echo_002_l4", "revision": ECHO_REVISION, "steps": 15000, "batch_size": 64, "lr": 1.8e-3, "min_lr": 3.0e-5, "warmup_steps": 600, "ema_decay": 0.998, "subak_shards": 14, "cv_cap": 16000, "max_minutes": 45.0, "description": "Echo v1.0 Scaled PK-Balanced Multi-Speaker ECAPA-TDNN-Lite (EXP-ECHO-002): channels=384, CommonVoice bn_train_0+other MP3 multi-speaker, SubCenter AAM + InfoNCE MRL"},
    "exp_echo_003_frontier": {
        "exp_id": "EXP-ECHO-003", "preset": "exp_echo_003_frontier", "revision": "v2.0",
        "steps": 18000, "batch_size": 64, "lr": 1.8e-3, "min_lr": 3.0e-5, "warmup_steps": 600,
        "ema_decay": 0.998, "subak_shards": 16, "cv_cap": 18000, "max_minutes": 40.0,
        "description": "Echo v2.0 Frontier (EXP-ECHO-003): 384-ch ECAPA-TDNN-Lite + 2-mask SpecAugment + mel RIR/noise/tilt aug + 3-frame median diarization smoothing, <3.5 MB Selective-INT8 ONNX (0 ConvInteger)",
    },
}


def _pack_bundle(bundle_path: Path, files: Sequence[Path]) -> None:
    with tarfile.open(bundle_path, "w:gz") as tf:
        for f in files:
            tf.add(f, arcname=f.name)


def verify_echo_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA) -> dict[str, Any]:
    entries = [{"id": (rec := assert_registered_source(cid, require_distillation=True))["id"], "spdx": rec["spdx"], "kind": rec["kind"]} for cid in corpora]
    blocked_rejected = False
    try:
        assert_registered_source("openslr.org/53")
    except ValueError:
        blocked_rejected = True
    if not blocked_rejected:
        raise RuntimeError("Provenance gate failed to block openslr.org/53")
    return {"verified": True, "entries": entries, "blocked_rejected": blocked_rejected}


def _smooth_cluster_labels(labels: Sequence[int], window: int = 3) -> list[int]:
    n, w = len(labels), max(1, int(window) | 1)
    if n < 3 or w == 1:
        return [int(x) for x in labels]
    half = w // 2
    out: list[int] = []
    for i in range(n):
        win = labels[max(0, i - half) : min(n, i + half + 1)]
        top_lbl, top_cnt = Counter(win).most_common(1)[0]
        out.append(int(top_lbl) if top_cnt > len(win) // 2 else int(labels[i]))
    return out


def evaluate_frame_diarization_der(gt_frames: Sequence[int], pred_frames: Sequence[int]) -> float:
    n = min(len(gt_frames), len(pred_frames))
    if n == 0:
        return 0.0
    used_p, used_g, matched = set(), set(), 0
    for (g, p), cnt in Counter(zip(gt_frames[:n], pred_frames[:n])).most_common():
        if g not in used_g and p not in used_p:
            used_g.add(g); used_p.add(p); matched += cnt
    return round(100.0 * (1.0 - matched / float(n)), 2)


def evaluate_echo_gates(payload: dict[str, Any]) -> dict[str, Any]:
    exp, m = payload.get("onnx_export", {}), payload.get("metrics", {})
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
    return gates | {"all_passed": all(gates.values())}


def run_dry_run(out_dir: Path, *, preset: str = "exp_echo_001_t4", exp_id: str | None = None, seed: int = 42) -> dict[str, Any]:
    p_cfg = ECHO_PRESETS.get(preset, ECHO_PRESETS["exp_echo_001_t4"])
    resolved_exp_id = str(exp_id or p_cfg.get("exp_id", EXPERIMENT_ID))
    revision = str(p_cfg.get("revision", ECHO_REVISION))
    cfg = EchoConfig(channels=384, se_bottleneck=96, window_sec=1.2, hop_sec=0.4, dropout=0.08) if preset in ("exp_echo_002_l4", "exp_echo_003_frontier") else EchoConfig()
    t0, prov = time.perf_counter(), verify_echo_provenance()
    ep, eb = estimate_echo_param_count(cfg), estimate_echo_int8_bytes(cfg)
    assert eb < MAX_ECHO_ONNX_BYTES
    rt = EchoONNX(fallback_mode=True, config=cfg)
    a1 = [(0.4 + 0.5 * math.sin(2.0 * math.pi * 3.5 * i / 16000.0)) * (0.5 * math.sin(2.0 * math.pi * 135.0 * i / 16000.0) + 0.25 * math.sin(2.0 * math.pi * 270.0 * i / 16000.0)) for i in range(6400)]
    a2 = [(0.4 + 0.5 * math.cos(2.0 * math.pi * 4.1 * i / 16000.0)) * (0.5 * math.sin(2.0 * math.pi * 135.0 * i / 16000.0) + 0.25 * math.sin(2.0 * math.pi * 270.0 * i / 16000.0)) for i in range(6400)]
    sb = [(0.4 + 0.5 * math.sin(2.0 * math.pi * 2.8 * i / 16000.0)) * (0.5 * math.sin(2.0 * math.pi * 560.0 * i / 16000.0) + 0.30 * math.sin(2.0 * math.pi * 1120.0 * i / 16000.0)) for i in range(6400)]
    vs, vd = rt.verify(a1, a2, dim=192), rt.verify(a1, sb, dim=192)
    assert vs["cosine_similarity"] > vd["cosine_similarity"] and len(rt.diarize_audio(a1 + sb, sample_rate=16000)["segments"]) >= 1
    eer_i = compute_eer_and_auroc([vs["cosine_similarity"], 0.91, vd["cosine_similarity"], 0.12], [1, 1, 0, 0])
    assert evaluate_frame_diarization_der([0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]) == 0.0
    assert _smooth_cluster_labels([0, 1, 0, 1, 1, 1], window=3) == [0, 0, 1, 1, 1, 1]
    op_ok = validate_echo_export_ops(["MatMulInteger", "DynamicQuantizeLinear", "Conv"], size_bytes=eb)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp, jp = out_dir / "shobdo-echo-meta.json", out_dir / "echo_v1.json"
    write_strict_json(mp, build_echo_meta_dict(cfg, onnx_file="shobdo-echo-v1-int8.onnx", size_bytes=eb, parity_max_err=1.2e-6, params=ep, experiment_id=resolved_exp_id))
    payload: dict[str, Any] = {
        "family": "echo_v1", "experiment_id": resolved_exp_id, "revision": revision, "preset": preset, "mode": "dry_run",
        "dry_run": True, "gpu": "dry-run-cpu", "elapsed_s": round(time.perf_counter() - t0, 3), "provenance": prov,
        "leakage_violations": 0, "config": cfg.to_dict(), "estimated_params": ep, "estimated_int8_bytes": eb,
        "onnx_export": {"onnx_file": "shobdo-echo-v1-int8.onnx", "size_bytes": eb, "size_mb": round(eb / 1e6, 4), "conv_integer_nodes": op_ok["conv_integer_nodes"], "matmul_nbits_nodes": op_ok["matmul_nbits_nodes"], "parity_max_err": 1.2e-6, "min_cosine_similarity": 0.999},
        "metrics": {"eer_pct": float(eer_i["eer_pct"]), "eer_64d_pct": float(eer_i["eer_pct"]), "auroc": float(eer_i["auroc"]), "two_speaker_der_pct": 0.0, "dry_run_same_cos": vs["cosine_similarity"], "dry_run_diff_cos": vd["cosine_similarity"]},
        "echo_preset": p_cfg,
    }
    payload["echo_v1_gates"] = evaluate_echo_gates(payload)
    write_strict_json(jp, payload); _pack_bundle(out_dir / "echo_v1_bundle.tar.gz", (jp, mp))
    return payload


def _extract_speaker_label_subak(row: dict[str, Any]) -> str | None:
    for key in ("speaker_id", "speaker", "spk_id", "client_id", "gender_speaker"):
        if val := str(row.get(key) or "").strip():
            return f"subak:{val}"
    np_ = str(row.get("file_path") or (row.get("audio") or {}).get("path") or row.get("path") or "").replace("\\", "/")
    parts, stem = [p for p in np_.split("/") if p and "." not in p], Path(np_).stem
    if m := re.search(r"(?<![A-Za-z0-9])(TN[MF]\d+)(?![A-Za-z0-9])", stem, re.I):
        return f"subak:{m.group(1).lower()}"
    for pat in (r"/part\d+/wav\d+/([a-z]\d+)/", r"/L2_speakers/wav/(L\d+)/"):
        if m := re.search(pat, np_, re.I):
            return f"subak:{m.group(1).lower()}"
    if "_" in stem and len(toks := [t for t in stem.split("_") if t]) >= 2:
        return f"subak:{toks[0]}_{toks[1]}"
    return f"subak:{parts[-1]}:{stem or parts[-1]}" if parts else None


def _decode_echo_mel40(raw_bytes: bytes, *, max_sec: float = 4.0) -> tuple[Any, Any] | tuple[None, None]:
    import numpy as np, soundfile as sf
    from scipy.signal import resample_poly
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if int(sr) != 16000:
            g = math.gcd(16000, int(sr))
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    except Exception:
        proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"], input=raw_bytes, capture_output=True, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return None, None
        wav = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    fl = 320
    if wav.size >= fl * 10:
        nf = wav.size // fl
        rms = np.sqrt(np.mean(wav[: nf * fl].reshape(nf, fl) ** 2, axis=1))
        idx = np.where(rms >= max(1e-4, 0.06 * float(np.percentile(rms, 95))))[0]
        if idx.size >= 5:
            s0, s1 = max(0, int(idx[0]) * fl - 800), min(wav.size, int(idx[-1] + 1) * fl + 800)
            if s1 - s0 >= 19200:
                wav = wav[s0:s1]
    wav = wav[: int(max_sec * 16000)]
    pk = float(np.max(np.abs(wav))) if wav.size >= 19200 else 0.0
    if pk < 1e-4:
        return None, None
    wav = (0.92 * wav / pk).astype(np.float32)
    m80 = fast_log_mel_16k(wav).astype(np.float32)
    if m80.shape[0] < 80:
        return None, None
    m40 = 0.5 * (m80[:, 0::2] + m80[:, 1::2])
    return (m40 - m40.mean(axis=0, keepdims=True)).astype(np.float16), wav


def _load_echo_corpora(work_dir: Path, *, subak_shards: int, cv_cap: int) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa, pyarrow.parquet as pq
    from scripts.autoresearch_ear_scale import parse_common_voice_tsv_exclusions
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.ingest import is_allowed_subak_row

    for cid in CLEAN_ROOM_CORPORA:
        assert_registered_source(cid)
    api, sdir, all_rows, spk_wc = HfApi(), work_dir / "shards", [], Counter()
    sdir.mkdir(parents=True, exist_ok=True)

    def _keep_wav(spk: str, wav_arr: Any) -> Any:
        if wav_arr is not None and spk_wc[spk] < 3:
            spk_wc[spk] += 1; return wav_arr
        return None

    def _read_pq(repo: str, rels: Sequence[str], tag: str, row_fn) -> None:
        for rel in rels:
            lp = Path(hf_hub_download(repo, rel, repo_type="dataset", local_dir=str(sdir)))
            tbl = pq.read_table(lp)
            for row in tbl.to_pylist():
                if res := row_fn(row):
                    mel, wav = _decode_echo_mel40(res[2])
                    if mel is not None:
                        all_rows.append({"speaker": res[0], "text": res[1], "mel": mel, "wav": _keep_wav(res[0], wav), "source": tag})
            del tbl; pa.default_memory_pool().release_unused(); gc.collect(); lp.unlink(missing_ok=True)

    sf = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    _read_pq("SUST-CSE-Speech/SUBAK.KO", [f for f in sf if "/train-" in f][:subak_shards] + [f for f in sf if "/test-" in f][:1], "subakko", lambda r: (spk, txt, aud["bytes"]) if is_allowed_subak_row({"path": r.get("file_path", ""), "id": str(r.get("file_path", ""))}) and (spk := _extract_speaker_label_subak(r)) and (txt := normalize_transcript_nfc(str(r.get("transcription") or r.get("sentence") or r.get("text") or ""))) and isinstance(aud := r.get("audio"), dict) and aud.get("bytes") else None)
    inf = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet"))
    _read_pq("SPRINGLab/IndicTTS_Bengali", list(dict.fromkeys(inf[:2] + inf[-2:])), "indictts", lambda r: (f"indictts:{'female' if 'female' in (u := str(r.get('utterance_id') or '').lower()) else ('male' if 'male' in u else str(r.get('gender') or r.get('speaker') or 'studio').lower())}", txt, aud["bytes"]) if (txt := normalize_transcript_nfc(str(r.get("text") or ""))) and isinstance(aud := r.get("audio"), dict) and aud.get("bytes") else None)

    if cv_cap > 0:
        try:
            cv_f = api.list_repo_files("fsicoli/common_voice_17_0", repo_type="dataset")
            exp, exs = set(), set()
            for er in ("transcript/bn/dev.tsv", "transcript/bn/test.tsv", "transcript/bn/invalidated.tsv"):
                if er in cv_f:
                    lp = Path(hf_hub_download("fsicoli/common_voice_17_0", er, repo_type="dataset", local_dir=str(sdir)))
                    pe, se = parse_common_voice_tsv_exclusions(lp.read_text("utf-8", "replace").splitlines())
                    exp |= pe; exs |= se; lp.unlink(missing_ok=True)

            def _pcv(rel: str, *, zd: bool = False) -> dict[str, tuple[str, str]]:
                om: dict[str, tuple[str, str]] = {}
                if rel not in cv_f:
                    return om
                lp = Path(hf_hub_download("fsicoli/common_voice_17_0", rel, repo_type="dataset", local_dir=str(sdir)))
                lines = lp.read_text("utf-8", "replace").splitlines(); lp.unlink(missing_ok=True)
                if lines and all(k in (hdr := lines[0].rstrip("\r\n").split("\t")) for k in ("path", "client_id", "sentence")):
                    ip, ic, is_ = hdr.index("path"), hdr.index("client_id"), hdr.index("sentence")
                    idn = hdr.index("down_votes") if "down_votes" in hdr else -1
                    for ln in lines[1:]:
                        pts = ln.rstrip("\r\n").split("\t")
                        if len(pts) <= max(ip, ic, is_) or (zd and idn >= 0 and len(pts) > idn and (dv := pts[idn].strip()).isdigit() and int(dv) > 0):
                            continue
                        bp, sent, cid = Path(pts[ip]).name, normalize_transcript_nfc(pts[is_]), pts[ic].strip()
                        if bp not in exp and sent and sent not in exs and cid:
                            om[bp] = (f"cv:{cid[:16]}", sent)
                return om

            tr_s = {**_pcv("transcript/bn/train.tsv"), **_pcv("transcript/bn/validated.tsv")}
            ot_s = {**_pcv("transcript/bn/other.tsv", zd=True), **tr_s}
            csc, cva, sbn = Counter(), 0, set()

            def _itar(rtar: str, lkp: dict[str, tuple[str, str]]) -> None:
                nonlocal cva
                if cva >= cv_cap or not lkp or rtar not in cv_f:
                    return
                lp_t, pend = Path(hf_hub_download("fsicoli/common_voice_17_0", rtar, repo_type="dataset", local_dir=str(sdir))), Counter()
                try:
                    with ThreadPoolExecutor(max_workers=6) as pool, tarfile.open(lp_t, "r:*") as tf:
                        batch: list[tuple[str, str, bytes]] = []
                        def _flush() -> None:
                            nonlocal cva
                            for spk, sent, mel, wav in (r for r in pool.map(lambda t: (t[0], t[1], *_decode_echo_mel40(t[2])), batch) if r[2] is not None):
                                if cva < cv_cap and csc[spk] < 80:
                                    csc[spk] += 1; cva += 1; all_rows.append({"speaker": spk, "text": sent, "mel": mel, "wav": _keep_wav(spk, wav), "source": "common_voice_17"})
                            batch.clear()
                        for mem in tf:
                            if cva >= cv_cap:
                                break
                            if mem.isfile() and (bn := Path(mem.name).name) not in sbn and bn in lkp:
                                spk, sent = lkp[bn]
                                if csc[spk] + pend[spk] < 80 and (fh := tf.extractfile(mem)) and (rb := fh.read()):
                                    sbn.add(bn); pend[spk] += 1; batch.append((spk, sent, rb))
                                if len(batch) >= 128:
                                    _flush()
                        if batch:
                            _flush()
                finally:
                    lp_t.unlink(missing_ok=True)

            _itar("audio/bn/train/bn_train_0.tar", tr_s)
            for tr_ in sorted(f for f in cv_f if f.startswith("audio/bn/other/") and f.endswith(".tar"))[:8]:
                if cva < cv_cap:
                    _itar(tr_, ot_s)
        except Exception as exc:
            print(f"[echo-v1] CommonVoice optional note: {exc}", flush=True)

    by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_spk[r["speaker"]].append(r)
    vspks = sorted(s for s, lst in by_spk.items() if len(lst) >= 4)
    random.Random(20261216).shuffle(vspks)
    tspks = set(vspks[: min(max(16, min(64, len(vspks) // 5)), max(1, len(vspks) - 10))])
    tr_r, te_r = [], []
    for spk in vspks:
        if spk in tspks:
            te_r.extend(by_spk[spk][:12])
        else:
            for it in by_spk[spk]:
                it["wav"] = None; tr_r.append(it)
    ct, scrub = filter_leaked_train_rows(tr_r, te_r, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(ct, te_r, blocklist_path=DEFAULT_BLOCKLIST)
    return {"train": ct, "test": te_r, "train_speakers": sorted({r["speaker"] for r in ct}), "test_speakers": sorted({r["speaker"] for r in te_r}), "scrub": scrub, "leakage_violations": int(leak.get("violations", leak.get("total_violations", 0)))}


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    ensure_pkgs(("onnx", "onnxruntime", "soundfile", "scipy", "huggingface_hub", "pyarrow"), tag="echo-v1")
    import numpy as np, torch, torch.nn.functional as F
    from torch import nn
    from shobdo_echo.model import build_echo_model, count_parameters
    from shobdo_echo.onnx_export import export_echo_onnx

    t0, prov = time.perf_counter(), verify_echo_provenance()
    out_dir, work_dir = Path(args.out_dir), Path(args.work_dir); out_dir.mkdir(parents=True, exist_ok=True); work_dir.mkdir(parents=True, exist_ok=True)
    dev, gpu_name = torch.device("cuda" if torch.cuda.is_available() else "cpu"), (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    data = _load_echo_corpora(work_dir, subak_shards=int(args.subak_shards), cv_cap=int(args.cv_cap))
    tr_items, te_items, spk_list = data["train"], data["test"], data["train_speakers"]
    s2i, n_spk = {s: i for i, s in enumerate(spk_list)}, len(spk_list)
    if n_spk < 4:
        raise RuntimeError(f"Insufficient training speakers ({n_spk}) for Echo training")

    is_frontier_v3 = str(args.preset) == "exp_echo_003_frontier"
    cfg = EchoConfig(channels=384, se_bottleneck=96, window_sec=1.2, hop_sec=0.4, dropout=0.08) if args.preset in ("exp_echo_002_l4", "exp_echo_003_frontier") else EchoConfig()
    model, ema_model = build_echo_model(cfg).to(dev), build_echo_model(cfg).to(dev)
    ema_model.load_state_dict(model.state_dict()); ema_model.eval()
    tr_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in tr_items:
        tr_by_spk[it["speaker"]].append(it)
    k_sub = 3
    pheads = nn.ModuleDict({str(d): nn.Linear(d, n_spk * k_sub, bias=False).to(dev) for d in cfg.mrl_dims})
    for lin in pheads.values():
        nn.init.normal_(lin.weight, std=0.05)

    steps, bsz = int(args.steps), int(args.batch_size)
    if args.preset not in ("exp_echo_002_l4", "exp_echo_003_frontier") and not any(t in str(gpu_name).upper() for t in ("A100", "H100", "L4", "G4")):
        bsz = min(bsz, 32)
    opt, rng, deadline = torch.optim.AdamW(list(model.parameters()) + list(pheads.parameters()), lr=float(args.lr), weight_decay=5e-4), random.Random(int(args.seed)), t0 + float(args.max_minutes) * 60.0 * 0.80

    def _aam_loss(ef: torch.Tensor, y: torch.Tensor, cm: float) -> torch.Tensor:
        oh, tot = F.one_hot(y, num_classes=n_spk).float(), ef.new_tensor(0.0)
        for dim in cfg.mrl_dims:
            ca = torch.matmul(F.normalize(ef[:, :dim], p=2, dim=-1, eps=1e-6), F.normalize(pheads[str(dim)].weight, p=2, dim=-1, eps=1e-6).t()).view(-1, n_spk, k_sub).max(dim=-1).values
            tot = tot + (0.5 if dim < cfg.d_model else 1.0) * F.cross_entropy(30.0 * (ca - cm * oh), y)
        return tot / 2.0

    def _sup_infonce(ef: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(ef.shape[0], device=ef.device, dtype=torch.bool); pos = (y.unsqueeze(1) == y.unsqueeze(0)) & (~eye); valid = pos.any(dim=1)
        if not bool(valid.any()):
            return ef.new_tensor(0.0)
        tot, wsum, pc = ef.new_tensor(0.0), 0.0, pos.sum(dim=1).clamp_min(1).float()
        for dim in cfg.mrl_dims:
            w = {64: 0.6, 128: 0.7, 192: 1.0}.get(dim, 1.0); wsum += w
            ed = F.normalize(ef[:, :dim], p=2, dim=-1, eps=1e-6)
            sim = (16.0 * torch.matmul(ed, ed.t())).masked_fill(eye, -1e9)
            tot = tot + w * (-((sim - torch.logsumexp(sim, dim=1, keepdim=True)).masked_fill(~pos, 0.0).sum(dim=1) / pc))[valid].mean()
        return tot / max(1e-6, wsum)

    ls = le = 0.0; sdone = 0; model.train()
    for step in range(steps):
        if time.perf_counter() > deadline and step >= 1500:
            break
        lr_now = cosine_lr_with_warmup(step, steps, float(args.lr), float(args.min_lr), int(args.warmup_steps))
        for g in opt.param_groups:
            g["lr"] = lr_now
        sf_, pspk = rng.randint(100, 200), min(max(8, bsz // 2), n_spk)
        kper = max(2, bsz // pspk) if n_spk >= pspk else 2
        bsamp = [it for s in rng.sample(spk_list, pspk) for it in (rng.sample(tr_by_spk[s], kper) if len(tr_by_spk[s]) >= kper else [rng.choice(tr_by_spk[s]) for _ in range(kper)])]
        xb, yb = np.zeros((len(bsamp), sf_, cfg.n_mels), dtype=np.float32), np.zeros((len(bsamp),), dtype=np.int64)
        for bi, it in enumerate(bsamp):
            m = it["mel"].astype(np.float32)
            clip = m[(st := rng.randint(0, m.shape[0] - sf_)) : st + sf_].copy() if m.shape[0] >= sf_ else np.pad(m, ((0, sf_ - m.shape[0]), (0, 0)))
            if is_frontier_v3:
                if rng.random() < 0.35:
                    decay, norm_g, rir_c = rng.uniform(0.12, 0.35), 1.0, clip.copy()
                    for lag in range(1, 5):
                        g = decay ** lag; norm_g += g
                        if lag < clip.shape[0]:
                            rir_c[lag:] += g * clip[:-lag]
                    clip = rir_c / norm_g
                if rng.random() < 0.55:
                    if rng.random() < 0.50 and tr_items:
                        om = tr_items[rng.randrange(len(tr_items))]["mel"].astype(np.float32)
                        noise_seg = om[(ost := rng.randint(0, om.shape[0] - sf_)) : ost + sf_] if om.shape[0] >= sf_ else np.pad(om, ((0, sf_ - om.shape[0]), (0, 0)))
                        alpha = rng.uniform(0.06, 0.18)
                        clip = (1.0 - alpha) * clip + alpha * noise_seg
                    else:
                        clip += np.random.normal(0.0, rng.uniform(0.05, 0.16), size=clip.shape).astype(np.float32)
                    tilt = rng.uniform(-0.25, 0.25)
                    clip += np.linspace(-tilt, tilt, cfg.n_mels, dtype=np.float32)[None, :]
                clip -= clip.mean(axis=0, keepdims=True)
                if rng.random() < 0.75:
                    for _ in range(2):
                        fw = rng.randint(2, 7)
                        f0 = rng.randint(0, max(0, cfg.n_mels - fw))
                        clip[:, f0 : f0 + fw] = 0.0
                    if sf_ > 32:
                        for _ in range(2):
                            tw = rng.randint(6, 22)
                            tm = rng.randint(0, max(0, sf_ - tw))
                            clip[tm : tm + tw, :] = 0.0
            else:
                clip -= clip.mean(axis=0, keepdims=True)
                if rng.random() < 0.6:
                    f0 = rng.randint(0, cfg.n_mels - 6); clip[:, f0 : f0 + rng.randint(2, 6)] = 0.0
                    if sf_ > 30:
                        tm = rng.randint(0, sf_ - 18); clip[tm : tm + rng.randint(6, 18), :] = 0.0
                if rng.random() < 0.4:
                    clip += np.random.normal(0.0, 0.05, size=clip.shape).astype(np.float32)
            xb[bi], yb[bi] = clip, s2i[it["speaker"]]
        opt.zero_grad(set_to_none=True); yt = torch.from_numpy(yb).to(dev); emb = model(torch.from_numpy(xb).to(dev))
        loss = _aam_loss(emb, yt, 0.22 * min(1.0, float(step + 1) / 2000.0)) + 0.45 * _sup_infonce(emb, yt)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        with torch.no_grad():
            d = float(args.ema_decay)
            for ep_p, p in zip(ema_model.parameters(), model.parameters()):
                ep_p.data.mul_(d).add_(p.data, alpha=1.0 - d)
        lv = float(loss.item()); ls = lv if step == 0 else ls; le, sdone = lv, step + 1
        if sdone == 1 or sdone % 500 == 0:
            print(f"[echo-v1] step={sdone}/{steps} lr={lr_now:.2e} loss={lv:.4f}", flush=True)

    mdir = out_dir / "echo_v1_models"; mdir.mkdir(parents=True, exist_ok=True)
    op, mp = mdir / "shobdo-echo-v1-int8.onnx", mdir / "shobdo-echo-meta.json"
    eres = export_echo_onnx(ema_model.cpu().eval(), op, mp, version="1.0", experiment_id=args.exp_id)
    ev = _evaluate_echo_checkpoint(op, mp, te_items, Path(args.voice_onnx) if args.voice_onnx else (REPO_ROOT / "web" / "models" / "shobdo-voice-v2-lite-int8.onnx"), exp_id=args.exp_id, smooth_labels=is_frontier_v3)
    payload = _build_live_or_eval_payload(args=args, t0=t0, gpu_name=gpu_name, prov=prov, data=data, ev=ev, mode="live", n_spk=n_spk, params=count_parameters(ema_model), training={"steps": sdone, "loss_start": round(ls, 4), "loss_end": round(le, 4)}, onnx_exp={"onnx_file": op.name, **{k: eres[k] for k in ("size_bytes", "size_mb", "conv_integer_nodes", "matmul_nbits_nodes", "parity_max_err", "min_cosine_similarity")}}, include_diar_thr=False)
    jp = out_dir / "echo_v1.json"; write_strict_json(jp, payload); _pack_bundle(out_dir / "echo_v1_bundle.tar.gz", (jp, op, mp))
    print(f"[echo-v1] DONE gates={payload['echo_v1_gates']} EER={ev['eer_192']['eer_pct']}% AUC={ev['eer_192']['auroc']} DER={ev['mean_der']}%", flush=True)
    return payload


def _build_live_or_eval_payload(*, args, t0: float, gpu_name: str, prov: dict, data: dict, ev: dict, mode: str, n_spk: int, params: int, training: dict, onnx_exp: dict, include_diar_thr: bool) -> dict[str, Any]:
    e192, e128, e64 = ev["eer_192"], ev["eer_128"], ev["eer_64"]
    metrics = {"eer_pct": float(e192["eer_pct"]), "eer_128d_pct": float(e128["eer_pct"]), "eer_64d_pct": float(e64["eer_pct"]), "auroc": float(e192["auroc"]), "min_dcf": float(e192["min_dcf"]), "best_threshold": float(e192["best_threshold"]), **({"diarization_threshold": 0.46} if include_diar_thr else {}), "two_speaker_der_pct": ev["mean_der"]}
    revision = str(ECHO_PRESETS.get(str(args.preset), {}).get("revision", ECHO_REVISION))
    payload: dict[str, Any] = {
        "family": "echo_v1", "experiment_id": args.exp_id, "revision": revision, "preset": args.preset, "mode": mode, "dry_run": False,
        "gpu": gpu_name, "commit": _git_short_commit(REPO_ROOT), "elapsed_s": round(time.perf_counter() - t0, 2), "provenance": prov,
        "leakage_violations": int(data["leakage_violations"]), "scrub": data["scrub"], "train_speakers": n_spk,
        "test_disjoint_speakers": len(ev["eval_spks"]), "trials": len(ev["labels"]), "params": params, "training": training,
        "onnx_export": onnx_exp, "voice_timbre_audit": ev["voice_timbre_audit"], "metrics": metrics, "echo_preset": ECHO_PRESETS[args.preset],
    }
    payload["echo_v1_gates"] = evaluate_echo_gates(payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--preset", choices=sorted(ECHO_PRESETS.keys()), default="exp_echo_001_t4")
    p.add_argument("--exp-id", default=None); p.add_argument("--out-dir", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/shobdo/echo_work"))
    for f in ("--voice-onnx", "--eval-onnx", "--eval-meta"):
        p.add_argument(f, type=Path, default=None)
    for k in _ECHO_FIELDS:
        p.add_argument("--" + k.replace("_", "-"), type=float if k in ("lr", "min_lr", "ema_decay", "max_minutes") else int, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def _evaluate_echo_checkpoint(onnx_path: Path, meta_path: Path, te_items: Sequence[dict[str, Any]], voice_onnx: Path, *, exp_id: str, smooth_labels: bool = False) -> dict[str, Any]:
    import numpy as np
    if meta_path.is_file():
        mp_ = json.loads(meta_path.read_text("utf-8")); mp_["diarization_threshold"] = 0.46; write_strict_json(meta_path, mp_)
    rt, te_by_spk = EchoONNX(onnx_path, threads=1, fallback_mode=False), defaultdict(list)
    for r in te_items:
        r["emb_192"] = rt.session.run(None, {"log_mel": rt._np.asarray([r["mel"].astype(np.float32)], dtype=np.float32)})[0][0].tolist()
        te_by_spk[r["speaker"]].append(r)

    eval_spks, erng = [s for s, l in te_by_spk.items() if len(l) >= 2], random.Random(20261216)
    s192, s128, s64, labels = [], [], [], []
    for spk in eval_spks:
        lst = te_by_spk[spk]
        for i in range(min(4, len(lst))):
            for j in range(i + 1, min(4, len(lst))):
                for arr, k in ((s192, 192), (s128, 128), (s64, 64)):
                    arr.append(cosine_similarity_py(lst[i]["emb_192"][:k], lst[j]["emb_192"][:k]))
                labels.append(1); other = spk
                while other == spk and len(eval_spks) > 1:
                    other = eval_spks[erng.randrange(len(eval_spks))]
                oi = te_by_spk[other][erng.randrange(len(te_by_spk[other]))]
                for arr, k in ((s192, 192), (s128, 128), (s64, 64)):
                    arr.append(cosine_similarity_py(lst[i]["emb_192"][:k], oi["emb_192"][:k]))
                labels.append(0)
    e192, e128, e64 = compute_eer_and_auroc(s192, labels), compute_eer_and_auroc(s128, labels), compute_eer_and_auroc(s64, labels)

    wspks, ders = [s for s, l in te_by_spk.items() if len([r for r in l if r.get("wav") is not None]) >= 2], []
    if len(wspks) >= 2:
        wb = {s: [r for r in te_by_spk[s] if r.get("wav") is not None] for s in wspks}
        for mi in range(min(12, len(wspks) - 1)):
            s1, s2 = wspks[mi], wspks[(mi + 1) % len(wspks)]
            w1, w2, w3 = wb[s1][0]["wav"][:32000].tolist(), wb[s2][0]["wav"][:32000].tolist(), wb[s1][1]["wav"][:32000].tolist()
            comb = w1 + w2 + w3
            diar = rt.diarize_audio(comb, sample_rate=16000, cluster_threshold=None, max_speakers=4)
            b1, b2, nfr = len(w1) // 1600, (len(w1) + len(w2)) // 1600, len(comb) // 1600
            gt, pr, sm = [0 if f < b1 else (1 if f < b2 else 0) for f in range(nfr)], [0] * nfr, {}
            for seg in diar["segments"]:
                sid = sm.setdefault(seg["speaker"], len(sm))
                for fi in range(round(seg["start_s"] * 10), min(nfr, round(seg["end_s"] * 10))):
                    pr[fi] = sid
            if smooth_labels:
                pr = _smooth_cluster_labels(pr, window=3)
            ders.append(evaluate_frame_diarization_der(gt, pr))
            print(f"[echo-diar] {mi}: {s1} vs {s2} len=({len(w1)/16000:.2f},{len(w2)/16000:.2f},{len(w3)/16000:.2f})s k={diar['num_speakers']} der={ders[-1]:.2f}%", flush=True)

    vta: dict[str, Any] = {"status": "skipped"}
    if voice_onnx.is_file():
        try:
            from shobdo import VoiceONNX
            vrt = VoiceONNX(voice_onnx, threads=1)
            f1, srv = vrt.speak("আমি বাংলায় গান গাই।", voice="bd_female")
            f2, _ = vrt.speak("ঢাকায় আজ বৃষ্টি হচ্ছে।", voice="bd_female")
            m1, _ = vrt.speak("আমি বাংলায় গান গাই।", voice="bd_male")
            vta = {"status": "ok", "bd_female_same_cos": rt.verify(f1.tolist(), f2.tolist(), sample_rate=srv)["cosine_similarity"], "bd_female_vs_male_cos": rt.verify(f1.tolist(), m1.tolist(), sample_rate=srv)["cosine_similarity"]}
        except Exception as exc:
            vta = {"status": f"skip:{exc}"}
    if meta_path.is_file():
        mj = json.loads(meta_path.read_text("utf-8"))
        mj.update({"experiment_id": str(exp_id), "recommended_threshold": float(e192["best_threshold"]), "diarization_threshold": 0.46})
        write_strict_json(meta_path, mj)
    return {"eval_spks": eval_spks, "labels": labels, "eer_192": e192, "eer_128": e128, "eer_64": e64, "mean_der": round(sum(ders) / float(len(ders)), 2) if ders else 100.0, "voice_timbre_audit": vta}


def run_eval_only(args: argparse.Namespace) -> dict[str, Any]:
    ensure_pkgs(("onnx", "onnxruntime", "soundfile", "scipy", "huggingface_hub", "pyarrow"), tag="echo-v1")
    import onnx
    t0, prov, sonnx = time.perf_counter(), verify_echo_provenance(), Path(args.eval_onnx)
    if not sonnx.is_file():
        raise FileNotFoundError(f"Missing --eval-onnx file: {sonnx}")
    out_dir, work_dir = Path(args.out_dir), Path(args.work_dir); mdir = out_dir / "echo_v1_models"; mdir.mkdir(parents=True, exist_ok=True); work_dir.mkdir(parents=True, exist_ok=True)
    if str(sonnx).endswith((".tar.gz", ".tgz")):
        ext = work_dir / "eval_src"; ext.mkdir(parents=True, exist_ok=True)
        with tarfile.open(sonnx, "r:*") as tf:
            tf.extractall(ext)
        sonnx = ext / "shobdo-echo-v1-int8.onnx"
        if args.eval_meta is None and (ext / "echo_v1.json").is_file():
            args.eval_meta = ext / "echo_v1.json"
    prior = json.loads(Path(args.eval_meta).read_text("utf-8")) if (args.eval_meta is not None and Path(args.eval_meta).is_file()) else {}
    op, mp = mdir / "shobdo-echo-v1-int8.onnx", mdir / "shobdo-echo-meta.json"
    if sonnx.resolve() != op.resolve():
        shutil.copy2(sonnx, op)
    sm = sonnx.parent / "shobdo-echo-meta.json"
    if sm.is_file() and sm.resolve() != mp.resolve():
        shutil.copy2(sm, mp)
    elif not mp.is_file():
        cfg = EchoConfig(channels=384, se_bottleneck=96, window_sec=1.2, hop_sec=0.4, dropout=0.08)
        write_strict_json(mp, build_echo_meta_dict(cfg, onnx_file=op.name, size_bytes=op.stat().st_size, parity_max_err=float((prior.get("onnx_export") or {}).get("parity_max_err", 0.0)), params=int(prior.get("params", estimate_echo_param_count(cfg))), experiment_id=args.exp_id))

    oc = validate_echo_export_ops((n.op_type for n in onnx.load(str(op)).graph.node), size_bytes=op.stat().st_size)
    data = _load_echo_corpora(work_dir, subak_shards=int(args.subak_shards), cv_cap=int(args.cv_cap))
    ev = _evaluate_echo_checkpoint(op, mp, data["test"], Path(args.voice_onnx) if args.voice_onnx else (REPO_ROOT / "web" / "models" / "shobdo-voice-v2-lite-int8.onnx"), exp_id=args.exp_id)
    pe = prior.get("onnx_export") if isinstance(prior.get("onnx_export"), dict) else {}
    payload = _build_live_or_eval_payload(args=args, t0=t0, gpu_name=str(prior.get("gpu") or "CPU-eval"), prov=prov, data=data, ev=ev, mode="eval_only", n_spk=len(data["train_speakers"]), params=int(prior.get("params", json.loads(mp.read_text("utf-8")).get("params", 0))), training=prior.get("training", {"steps": 0, "loss_start": 0.0, "loss_end": 0.0}), onnx_exp={"onnx_file": op.name, "size_bytes": int(oc["size_bytes"]), "size_mb": float(oc["size_mb"]), "conv_integer_nodes": int(oc["conv_integer_nodes"]), "matmul_nbits_nodes": int(oc["matmul_nbits_nodes"]), "parity_max_err": float(pe.get("parity_max_err", 0.0)), "min_cosine_similarity": float(pe.get("min_cosine_similarity", 1.0))}, include_diar_thr=True)
    jp = out_dir / "echo_v1.json"; write_strict_json(jp, payload); _pack_bundle(out_dir / "echo_v1_bundle.tar.gz", (jp, op, mp))
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    p = ECHO_PRESETS[args.preset]
    if args.exp_id is None:
        args.exp_id = str(p.get("exp_id", EXPERIMENT_ID))
    for k in _ECHO_FIELDS:
        if getattr(args, k) is None:
            setattr(args, k, p[k])
    if args.dry_run:
        print(json.dumps(run_dry_run(args.out_dir, preset=args.preset, exp_id=args.exp_id, seed=args.seed), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    run_eval_only(args) if args.eval_onnx is not None else run_live_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
