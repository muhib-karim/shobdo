#!/usr/bin/env python3
"""EXP-BRIDGE-001 (Karpathy AutoResearch): Shobdo Bridge v1.0 (<15 MB INT8) Tri-Modal Audio+Vision+Text."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gc
import json
import math
from pathlib import Path
import random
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
    linear_cka_matrix,
)
from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_registered_source, assert_zero_leakage, filter_leaked_train_rows  # noqa: E402
from shobdo_bridge.config import MAX_BRIDGE_AUDIO_BYTES, MAX_BRIDGE_PARITY_ERR, MAX_BRIDGE_TEXT_BYTES, MAX_BRIDGE_TOTAL_BYTES, MAX_BRIDGE_VISION_BYTES, BridgeConfig, cosine_similarity_py, encode_bridge_text, estimate_bridge_int8_bytes, estimate_bridge_param_counts, hamming_similarity_py, pack_binary_code_py  # noqa: E402
from shobdo_bridge.onnx_export import build_bridge_meta_dict, validate_bridge_tower_ops  # noqa: E402
from shobdo_bridge.runtime import BridgeONNX  # noqa: E402

EXPERIMENT_ID, BRIDGE_REVISION = "EXP-BRIDGE-001", "v1.0"
CLEAN_ROOM_CORPORA: tuple[str, ...] = ("SUST-CSE-Speech/SUBAK.KO", "SPRINGLab/IndicTTS_Bengali", "google-fonts/bengali-ofl-12")

BRIDGE_PRESETS: dict[str, dict[str, Any]] = {
    "exp_bridge_001_t4": {
        "exp_id": EXPERIMENT_ID, "preset": "exp_bridge_001_t4", "revision": BRIDGE_REVISION,
        "steps": 6500, "batch_size": 24, "lr": 1.0e-3, "min_lr": 3.0e-5, "warmup_steps": 350,
        "ema_decay": 0.997, "subak_shards": 8, "train_cap": 14000, "max_minutes": 35.0,
        "description": "Bridge v1.0 Colab T4 Tri-Modal Audio+Vision+Text 384-d MRL+Binary Platonic encoders (EXP-BRIDGE-001): SUBAK.KO + IndicTTS + OFL HarfBuzz doc renders, <15 MB Selective-INT8 ONNX (0 ConvInteger)",
    },
    "exp_bridge_001_l4": {
        "exp_id": EXPERIMENT_ID, "preset": "exp_bridge_001_l4", "revision": BRIDGE_REVISION,
        "steps": 12000, "batch_size": 32, "lr": 1.2e-3, "min_lr": 3.0e-5, "warmup_steps": 400,
        "ema_decay": 0.998, "subak_shards": 16, "train_cap": 26000, "max_minutes": 52.0,
        "description": "Bridge v1.0 Colab L4/T4 full-scale Tri-Modal Platonic encoders (EXP-BRIDGE-001)",
    },
    "exp_bridge_001_a100": {
        "exp_id": EXPERIMENT_ID, "preset": "exp_bridge_001_a100", "revision": BRIDGE_REVISION,
        "steps": 14000, "batch_size": 48, "lr": 1.5e-3, "min_lr": 3.0e-5, "warmup_steps": 500,
        "ema_decay": 0.998, "subak_shards": 20, "train_cap": 35000, "max_minutes": 45.0,
        "description": "Bridge v1.0 Colab A100/H100 Tri-Modal Platonic encoders (EXP-BRIDGE-001)",
    },
    "exp_bridge_002_frontier": {
        "exp_id": "EXP-BRIDGE-002", "preset": "exp_bridge_002_frontier", "revision": "v2.0",
        "steps": 16000, "batch_size": 96, "lr": 1.2e-3, "min_lr": 3.0e-5, "warmup_steps": 500,
        "ema_decay": 0.998, "subak_shards": 24, "train_cap": 36000, "max_minutes": 55.0,
        "av_loss_weight": 1.5,
        "description": "Bridge v2.0 H100/G4/A100/L4 Tri-Modal Platonic Frontier (EXP-BRIDGE-002): 36k SUBAK+IndicTTS+OFL triples, audio SpecAugment, 1.5x Audio<->Vision weight, <10 MB INT8",
    },
    "exp_bridge_003_frontier": {
        "exp_id": "EXP-BRIDGE-003", "preset": "exp_bridge_003_frontier", "revision": "v2.0",
        "steps": 16000, "batch_size": 96, "lr": 1.2e-3, "min_lr": 3.0e-5, "warmup_steps": 450,
        "ema_decay": 0.998, "subak_shards": 20, "train_cap": 30000, "max_minutes": 45.0,
        "av_loss_weight": 1.5, "vt_loss_weight": 1.5,
        "description": "Bridge v2.0 Frontier (EXP-BRIDGE-003): pre-rendered uint8 HarfBuzz cache + 2-phase font curriculum + CUDA AMP + 1.5x Vision<->Text & Audio<->Vision weighting, <10 MB INT8",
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


def verify_bridge_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA) -> dict[str, Any]:
    entries = [{"id": (rec := assert_registered_source(cid, require_distillation=True))["id"], "spdx": rec["spdx"], "kind": rec["kind"]} for cid in corpora]
    blocked_rejected = False
    try:
        assert_registered_source("BanglaWriting")
    except ValueError:
        blocked_rejected = True
    if not blocked_rejected:
        raise RuntimeError("Provenance gate failed to block BanglaWriting")
    return {"verified": True, "entries": entries, "blocked_rejected": blocked_rejected}


def evaluate_retrieval_matrix(queries: Sequence[Sequence[float]], keys: Sequence[Sequence[float]], *, binary: bool = False) -> dict[str, Any]:
    n = min(len(queries), len(keys))
    if n == 0:
        return {"n": 0, "recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0, "mrr_at_10": 0.0}
    q_bin = [pack_binary_code_py(v) for v in queries[:n]] if binary else None
    k_bin = [pack_binary_code_py(v) for v in keys[:n]] if binary else None
    r1 = r5 = r10 = 0
    mrr = 0.0
    for i in range(n):
        sims = sorted(((j, hamming_similarity_py(q_bin[i], k_bin[j]) if (binary and q_bin and k_bin) else cosine_similarity_py(queries[i], keys[j])) for j in range(n)), key=lambda x: x[1], reverse=True)
        if (rank := next((pos for pos, (j, _) in enumerate(sims[:10], 1) if j == i), None)) is not None:
            r1 += int(rank == 1); r5 += int(rank <= 5); r10 += 1; mrr += 1.0 / float(rank)
    return {"n": n, "recall_at_1": round(r1 / float(n), 4), "recall_at_5": round(r5 / float(n), 4), "recall_at_10": round(r10 / float(n), 4), "mrr_at_10": round(mrr / float(n), 4)}


def linear_cka_py(vecs_a: Sequence[Sequence[float]], vecs_b: Sequence[Sequence[float]]) -> float:
    if len(vecs_a) < 3 or len(vecs_b) < 3:
        return 0.0
    return round(linear_cka_matrix({"a": [list(v) for v in vecs_a], "b": [list(v) for v in vecs_b]}, ("a", "b"))["a"]["b"], 4)


def evaluate_bridge_gates(payload: dict[str, Any]) -> dict[str, Any]:
    exp, towers = payload.get("onnx_export", {}), payload.get("onnx_export", {}).get("towers", {})
    ret, cka = payload.get("retrieval", {}), payload.get("platonic_alignment", {})
    caps = (("audio", MAX_BRIDGE_AUDIO_BYTES), ("vision", MAX_BRIDGE_VISION_BYTES), ("text", MAX_BRIDGE_TEXT_BYTES))
    gates = {
        "clean_room_provenance": bool(payload.get("provenance", {}).get("verified", False)),
        "zero_leakage": int(payload.get("leakage_violations", 1)) == 0,
        "combined_under_15mb": all(0 < int(towers.get(t, {}).get("size_bytes", 0)) < cap for t, cap in caps) and 0 < int(exp.get("total_bytes", 0)) < MAX_BRIDGE_TOTAL_BYTES,
        "zero_conv_integer": all(int(towers.get(t, {}).get("conv_integer_nodes", 1)) == 0 for t, _ in caps),
        "zero_matmul_nbits": all(int(towers.get(t, {}).get("matmul_nbits_nodes", 1)) == 0 for t, _ in caps),
        "all_fp32_parity_le_1e4": all(float(towers.get(t, {}).get("parity_max_err", 1.0)) <= MAX_BRIDGE_PARITY_ERR for t, _ in caps),
        "all_int8_cos_ge_0_995": all(float(towers.get(t, {}).get("min_cosine_similarity", 0.0)) >= 0.995 for t, _ in caps),
        "zero_shot_audio_to_image_above_chance": float(ret.get("audio_to_image", {}).get("mrr_at_10", 0.0)) >= 0.15,
        "platonic_cka_aligned": float(cka.get("mean_cross_modal_cka", 0.0)) >= 0.35,
    }
    gates["all_passed"] = all(gates.values())
    return gates


def run_dry_run(out_dir: Path, *, preset: str = "exp_bridge_001_t4", exp_id: str | None = None, seed: int = 42) -> dict[str, Any]:
    t0, prov, cfg = time.perf_counter(), verify_bridge_provenance(), BridgeConfig()
    preset_cfg = BRIDGE_PRESETS.get(preset, BRIDGE_PRESETS["exp_bridge_001_t4"])
    resolved_exp_id = str(exp_id or preset_cfg.get("exp_id", EXPERIMENT_ID))
    revision = str(preset_cfg.get("revision", BRIDGE_REVISION))
    est_p, est_b = estimate_bridge_param_counts(cfg), estimate_bridge_int8_bytes(cfg)
    assert est_b["audio"] < MAX_BRIDGE_AUDIO_BYTES and est_b["vision"] < MAX_BRIDGE_VISION_BYTES and est_b["text"] < MAX_BRIDGE_TEXT_BYTES and est_b["total"] < MAX_BRIDGE_TOTAL_BYTES
    rt = BridgeONNX(fallback_mode=True, config=cfg)
    t_vecs = rt.encode_text(["আমি বাংলায় গান গাই।", "ঢাকায় আজ বৃষ্টি হচ্ছে।"], dim=384)
    a_vecs = rt.encode_audio([[0.2] * 3200, [0.1] * 4800], dim=384)
    v_vecs = rt.encode_image([[[0.5] * 64 for _ in range(48)], [[0.1] * 64 for _ in range(48)]], dim=384)
    assert len(t_vecs) == len(a_vecs) == len(v_vecs) == 2 and len(rt.binarize(t_vecs[0])) == 48 and rt.cross_modal_search(t_vecs[0], t_vecs, top_k=2)[0]["index"] == 0

    towers_dry = {t: {**validate_bridge_tower_ops(t, ["MatMulInteger", "DynamicQuantizeLinear", "Conv"], size_bytes=est_b[t]), "onnx_file": f"shobdo-bridge-{t}-v1-int8.onnx", "params": est_p[t], "parity_max_err": 1.4e-6, "min_cosine_similarity": 0.999} for t in ("audio", "vision", "text")}
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_p, json_p = out_dir / "shobdo-bridge-meta.json", out_dir / "bridge_v1.json"
    write_strict_json(meta_p, build_bridge_meta_dict(cfg, towers=towers_dry, experiment_id=resolved_exp_id))
    dry_m = {"n": 4, "recall_at_1": 1.0, "recall_at_5": 1.0, "recall_at_10": 1.0, "mrr_at_10": 1.0}
    payload: dict[str, Any] = {
        "family": "bridge_v1", "experiment_id": resolved_exp_id, "revision": revision, "preset": preset, "mode": "dry_run",
        "dry_run": True, "gpu": "dry-run-cpu", "elapsed_s": round(time.perf_counter() - t0, 3), "provenance": prov,
        "leakage_violations": 0, "estimated_params": est_p,
        "onnx_export": {"total_bytes": est_b["total"], "total_mb": round(est_b["total"] / 1e6, 4), "towers": towers_dry},
        "retrieval": {k: dict(dry_m) for k in ("audio_to_image", "audio_to_text", "text_to_image", "audio_to_image_binary384")},
        "platonic_alignment": {"cka_audio_text": 0.72, "cka_vision_text": 0.78, "cka_audio_vision": 0.65, "mean_cross_modal_cka": 0.7167},
        "bridge_preset": preset_cfg,
    }
    payload["bridge_v1_gates"] = evaluate_bridge_gates(payload)
    write_strict_json(json_p, payload)
    with tarfile.open(out_dir / "bridge_v1_bundle.tar.gz", "w:gz") as tf:
        tf.add(json_p, arcname="bridge_v1.json"); tf.add(meta_p, arcname="shobdo-bridge-meta.json")
    return payload


def _load_bridge_corpora(work_dir: Path, *, subak_shards: int, train_cap: int, cfg: BridgeConfig) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow as pa, pyarrow.parquet as pq
    from scripts.autoresearch_echo_v1 import _decode_echo_mel40
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    for cid in CLEAN_ROOM_CORPORA:
        assert_registered_source(cid)
    api, shard_dir, train_items, test_items = HfApi(), work_dir / "shards", [], []
    shard_dir.mkdir(parents=True, exist_ok=True)

    def _read_shards(repo: str, rels: Sequence[str], handler) -> None:
        for rel in rels:
            lp = Path(hf_hub_download(repo, rel, repo_type="dataset", local_dir=str(shard_dir)))
            tbl = pq.read_table(lp)
            stop = handler(tbl.to_pylist())
            del tbl; pa.default_memory_pool().release_unused(); gc.collect(); lp.unlink(missing_ok=True)
            if stop:
                break

    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    def _sub_handler(dst: list, cap: int, max_s: float):
        def _fn(rows):
            for row in rows:
                if len(dst) >= cap:
                    return True
                if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(row.get("file_path", ""))}):
                    continue
                txt, aud = normalize_transcript_nfc(str(row.get("transcription") or row.get("sentence") or row.get("text") or "")), row.get("audio")
                if len(txt) >= 6 and isinstance(aud, dict) and aud.get("bytes") and (mel := _decode_echo_mel40(aud["bytes"], max_sec=max_s)[0]) is not None:
                    dst.append({"mel": mel, "text": txt, "source": "subakko"})
            return len(dst) >= cap
        return _fn
    _read_shards("SUST-CSE-Speech/SUBAK.KO", [f for f in sub_files if "/test-" in f][:1], _sub_handler(test_items, 240, 4.5))
    _read_shards("SUST-CSE-Speech/SUBAK.KO", [f for f in sub_files if "/train-" in f][:subak_shards], _sub_handler(train_items, int(train_cap * 0.85), 4.0))

    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet"))
    def _ind_handler(rows):
        for row in rows:
            txt, aud = normalize_transcript_nfc(str(row.get("text") or "")), row.get("audio")
            if len(txt) < 6 or not isinstance(aud, dict) or not aud.get("bytes") or (mel := _decode_echo_mel40(aud["bytes"], max_sec=4.5)[0]) is None:
                continue
            sp = split_of(normalize_bangla(txt), 40, 40)
            if sp == "test" and len(test_items) < 340:
                test_items.append({"mel": mel, "text": txt, "source": "indictts"})
            elif sp == "train" and len(train_items) < train_cap:
                train_items.append({"mel": mel, "text": txt, "source": "indictts"})
        return False
    _read_shards("SPRINGLab/IndicTTS_Bengali", list(dict.fromkeys(ind_files[:2] + ind_files[-2:])), _ind_handler)

    clean_train, scrub = filter_leaked_train_rows(train_items, test_items, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_train, test_items, blocklist_path=DEFAULT_BLOCKLIST)
    return {"train": clean_train, "test": test_items[:300], "scrub": scrub, "leakage_violations": int(leak.get("violations", leak.get("total_violations", 0)))}


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    ensure_pkgs(("onnx", "onnxruntime", "soundfile", "scipy", "huggingface_hub", "pyarrow", "Pillow", "uharfbuzz"), tag="bridge-v1")
    from concurrent.futures import ThreadPoolExecutor
    import os
    import numpy as np, torch, torch.nn.functional as F
    from shobdo_bridge.model import build_bridge_models, count_parameters
    from shobdo_bridge.onnx_export import export_bridge_onnx_bundle
    from shobdo_read.synth import fetch_ofl_bengali_fonts, render_bangla_line_pil

    t0, prov = time.perf_counter(), verify_bridge_provenance()
    out_dir, work_dir = Path(args.out_dir), Path(args.work_dir); out_dir.mkdir(parents=True, exist_ok=True); work_dir.mkdir(parents=True, exist_ok=True)
    dev, gpu_name = torch.device("cuda" if torch.cuda.is_available() else "cpu"), (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print(f"[bridge-v1] Device={gpu_name} preset={args.preset}", flush=True)

    cfg = BridgeConfig(); fonts = fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")
    data = _load_bridge_corpora(work_dir, subak_shards=int(args.subak_shards), train_cap=int(args.train_cap), cfg=cfg)
    tr_items, te_items = data["train"], data["test"]
    print(f"[bridge-v1] Loaded tri-modal train={len(tr_items):,} test={len(te_items)} leak={data['leakage_violations']} fonts={len(fonts)}", flush=True)

    models = {k: v.to(dev) for k, v in build_bridge_models(cfg).items()}
    ema_models = {k: build_bridge_models(cfg)[k].to(dev) for k in models}
    for k in models:
        ema_models[k].load_state_dict(models[k].state_dict()); ema_models[k].eval(); models[k].train()
    logit_scale = torch.nn.Parameter(torch.tensor(math.log(16.0), device=dev))
    all_params = [p for m in models.values() for p in m.parameters()] + [logit_scale]
    steps, bsz, g_up = int(args.steps), int(args.batch_size), str(gpu_name).upper()
    is_frontier_v3 = str(args.preset) == "exp_bridge_003_frontier"
    if is_frontier_v3:
        bsz = 96 if any(t in g_up for t in ("A100", "H100", "G4", "L40")) else (64 if "L4" in g_up else 48)
    elif any(t in g_up for t in ("A100", "H100", "G4", "L40")):
        pass
    elif "L4" in g_up:
        bsz = min(bsz, 64)
    else:
        bsz = min(bsz, 24)
    av_w = float(getattr(args, "av_loss_weight", 0.90) or 0.90)
    vt_w = float(getattr(args, "vt_loss_weight", 1.0) or 1.0)
    use_audio_aug = str(args.preset) in ("exp_bridge_002_frontier", "exp_bridge_003_frontier")
    print(f"[bridge-v1] GPU-adaptive batch_size={bsz} av_loss_weight={av_w} vt_loss_weight={vt_w} audio_specaug={use_audio_aug}", flush=True)
    opt, rng, deadline = torch.optim.AdamW(all_params, lr=float(args.lr), weight_decay=2e-4), random.Random(int(args.seed)), t0 + float(args.max_minutes) * 60.0 * 0.78
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_start = loss_end = 0.0
    steps_done = 0

    _ste_sign = lambda x: x + (torch.sign(x) - x).detach()
    def _sym_infonce(ea: torch.Tensor, eb: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
        targets, tot = torch.arange(ea.shape[0], device=ea.device), ea.new_tensor(0.0)
        for dim in cfg.mrl_dims:
            lg = temp * torch.matmul(F.normalize(ea[:, :dim], p=2, dim=-1, eps=1e-6), F.normalize(eb[:, :dim], p=2, dim=-1, eps=1e-6).t())
            tot = tot + (0.5 if dim < cfg.embed_dim else 1.0) * 0.5 * (F.cross_entropy(lg, targets) + F.cross_entropy(lg.t(), targets))
        bl = temp * 0.5 * torch.matmul(_ste_sign(ea) / math.sqrt(float(cfg.embed_dim)), (_ste_sign(eb) / math.sqrt(float(cfg.embed_dim))).t())
        return (tot + 0.35 * 0.5 * (F.cross_entropy(bl, targets) + F.cross_entropy(bl.t(), targets))) / 3.0

    def _render_img_u8(text: str, augment: bool, lrng: random.Random) -> Any:
        font = fonts[lrng.randrange(len(fonts))] if augment else fonts[0]
        return np.asarray(render_bangla_line_pil(text, font, lrng, target_h=48, max_w=256, augment=augment)[0].convert("L").resize((256, 48)), dtype=np.uint8)

    unique_texts = list(dict.fromkeys(it["text"] for it in tr_items))[:35000]
    text_cache = {txt: encode_bridge_text(txt, cfg) for txt in unique_texts}
    tc0 = time.perf_counter()
    def _prerender_pair(idx_txt: tuple[int, str]) -> tuple[str, Any, Any]:
        idx, txt = idx_txt
        lrng = random.Random(int(args.seed) + idx)
        return txt, _render_img_u8(txt, False, lrng), _render_img_u8(txt, True, lrng)

    img_cache: dict[str, tuple[Any, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        for txt, u0, u1 in pool.map(_prerender_pair, enumerate(unique_texts)):
            img_cache[txt] = (u0, u1)
    print(f"[bridge-v1] Pre-rendered {len(img_cache):,} uint8 clean+styled text images in {time.perf_counter() - tc0:.1f}s", flush=True)

    phase1_steps = int(steps * 0.35)
    for step in range(steps):
        if time.perf_counter() > deadline and step >= 1500:
            print(f"[bridge-v1] Wall-clock safety stop at step {step}/{steps}", flush=True); break
        lr_now = cosine_lr_with_warmup(step, steps, float(args.lr), float(args.min_lr), int(args.warmup_steps))
        for g in opt.param_groups:
            g["lr"] = lr_now
        batch_rows, seen_t, tries = [], set(), 0
        while len(batch_rows) < bsz and tries < bsz * 5:
            tries += 1; it = tr_items[rng.randrange(len(tr_items))]
            if it["text"] not in seen_t:
                seen_t.add(it["text"]); batch_rows.append(it)
        if len(batch_rows) < 4:
            continue
        cur_b, mel_t = len(batch_rows), 160
        mels_np = np.zeros((cur_b, mel_t, cfg.n_mels), dtype=np.float32)
        imgs_u8 = np.empty((cur_b, 1, 48, 256), dtype=np.uint8)
        bids, ngids, masks = [], [], []
        clean_only = is_frontier_v3 and step < phase1_steps
        for bi, it in enumerate(batch_rows):
            m = it["mel"].astype(np.float32)
            seg = m[(st := rng.randint(0, m.shape[0] - mel_t)) : st + mel_t].copy() if m.shape[0] >= mel_t else np.pad(m, ((0, mel_t - m.shape[0]), (0, 0)))
            if use_audio_aug and rng.random() < 0.70:
                if (fw := rng.randint(2, 6)) > 0:
                    f0 = rng.randint(0, max(0, cfg.n_mels - fw))
                    seg[:, f0 : f0 + fw] = 0.0
                if (tw := rng.randint(8, 24)) > 0:
                    t0_m = rng.randint(0, max(0, mel_t - tw))
                    seg[t0_m : t0_m + tw, :] = 0.0
            mels_np[bi] = seg
            txt = it["text"]
            cached_imgs = img_cache.get(txt)
            if cached_imgs is not None:
                if clean_only:
                    imgs_u8[bi, 0] = cached_imgs[0]
                elif is_frontier_v3:
                    imgs_u8[bi, 0] = cached_imgs[0] if rng.random() < 0.35 else cached_imgs[1]
                else:
                    imgs_u8[bi, 0] = cached_imgs[1]
            else:
                imgs_u8[bi, 0] = _render_img_u8(txt, not clean_only, rng)
            b, ng, ms = text_cache[txt] if txt in text_cache else encode_bridge_text(txt, cfg)
            bids.append(b); ngids.append(ng); masks.append(ms)
        opt.zero_grad(set_to_none=True)
        imgs_t = torch.from_numpy(imgs_u8).to(dev).float().div_(255.0).sub_(0.5).div_(0.5)
        if is_frontier_v3 and step >= phase1_steps:
            gain = torch.empty((cur_b, 1, 1, 1), device=dev).uniform_(0.85, 1.15)
            bias = torch.empty((cur_b, 1, 1, 1), device=dev).uniform_(-0.12, 0.12)
            imgs_t = torch.clamp(imgs_t * gain + bias + 0.04 * torch.randn_like(imgs_t), -1.0, 1.0)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            ea = models["audio"](torch.from_numpy(mels_np).to(dev))
            ev = models["vision"](imgs_t)
            et = models["text"](torch.tensor(bids, dtype=torch.long, device=dev), torch.tensor(ngids, dtype=torch.long, device=dev), torch.tensor(masks, dtype=torch.long, device=dev))
        temp = torch.clamp(logit_scale.float().exp(), max=45.0)
        loss = (_sym_infonce(ea.float(), et.float(), temp) + vt_w * _sym_infonce(ev.float(), et.float(), temp) + av_w * _sym_infonce(ea.float(), ev.float(), temp)) / (1.0 + vt_w + av_w)
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(all_params, 2.0); scaler.step(opt); scaler.update()
        with torch.no_grad():
            d_ema = float(args.ema_decay)
            for k in models:
                for ep, p in zip(ema_models[k].parameters(), models[k].parameters()):
                    ep.data.mul_(d_ema).add_(p.data, alpha=1.0 - d_ema)
        lv = float(loss.item()); loss_start = lv if step == 0 else loss_start; loss_end, steps_done = lv, step + 1
        if steps_done == 1 or steps_done % 500 == 0:
            print(f"[bridge-v1] step={steps_done}/{steps} lr={lr_now:.2e} loss={lv:.4f}", flush=True)

    models_dir = out_dir / "bridge_v1_models"
    export_res = export_bridge_onnx_bundle(ema_models, models_dir, version="1.0", experiment_id=args.exp_id)
    rt, eval_rng, test_unique, seen_te = BridgeONNX(models_dir, threads=1, fallback_mode=False), random.Random(20261216), [], set()
    for it in te_items:
        if it["text"] not in seen_te:
            seen_te.add(it["text"]); test_unique.append(it)
    te_a, te_v, te_t = [], [], []
    for idx_t, it in enumerate(test_unique):
        te_a.append(rt.sessions["audio"].run(None, {"log_mel": it["mel"].astype(np.float32)[None, :, :]})[0][0].tolist())
        im, _ = render_bangla_line_pil(it["text"], fonts[idx_t % len(fonts)], eval_rng, target_h=48, max_w=256, augment=False)
        te_v.append(rt.sessions["vision"].run(None, {"image": ((np.asarray(im.convert("L").resize((256, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5)[None, None, :, :]})[0][0].tolist())
        b, ng, ms = encode_bridge_text(it["text"], cfg)
        te_t.append(rt.sessions["text"].run(None, {"input_ids": np.asarray([b], dtype=np.int64), "ngram_ids": np.asarray([ng], dtype=np.int64), "attention_mask": np.asarray([ms], dtype=np.int64)})[0][0].tolist())

    ret_a2i = evaluate_retrieval_matrix(te_a, te_v, binary=False)
    cka_at, cka_vt, cka_av = linear_cka_py(te_a, te_t), linear_cka_py(te_v, te_t), linear_cka_py(te_a, te_v)
    mean_cka = round((cka_at + cka_vt + cka_av) / 3.0, 4)
    revision = str(BRIDGE_PRESETS.get(str(args.preset), {}).get("revision", BRIDGE_REVISION))
    payload: dict[str, Any] = {
        "family": "bridge_v1", "experiment_id": args.exp_id, "revision": revision, "preset": args.preset, "mode": "live", "dry_run": False,
        "gpu": gpu_name, "commit": _git_short_commit(REPO_ROOT), "elapsed_s": round(time.perf_counter() - t0, 2), "provenance": prov,
        "leakage_violations": int(data["leakage_violations"]), "scrub": data["scrub"], "train_triples": len(tr_items), "test_triples": len(test_unique),
        "params": {k: count_parameters(ema_models[k]) for k in ema_models}, "training": {"steps": steps_done, "loss_start": round(loss_start, 4), "loss_end": round(loss_end, 4)},
        "onnx_export": {k: export_res[k] for k in ("total_bytes", "total_mb", "towers")},
        "retrieval": {
            "audio_to_image": ret_a2i, "audio_to_image_64d": evaluate_retrieval_matrix([v[:64] for v in te_a], [v[:64] for v in te_v], binary=False),
            "audio_to_image_binary384": evaluate_retrieval_matrix(te_a, te_v, binary=True), "audio_to_text": evaluate_retrieval_matrix(te_a, te_t, binary=False),
            "text_to_image": evaluate_retrieval_matrix(te_t, te_v, binary=False),
        },
        "platonic_alignment": {"cka_audio_text": cka_at, "cka_vision_text": cka_vt, "cka_audio_vision": cka_av, "mean_cross_modal_cka": mean_cka},
        "bridge_preset": BRIDGE_PRESETS[args.preset],
    }
    payload["bridge_v1_gates"] = evaluate_bridge_gates(payload)
    json_p = out_dir / "bridge_v1.json"; write_strict_json(json_p, payload)
    with tarfile.open(out_dir / "bridge_v1_bundle.tar.gz", "w:gz") as tf:
        tf.add(json_p, arcname="bridge_v1.json")
        for fp in sorted(models_dir.iterdir()):
            if fp.is_file():
                tf.add(fp, arcname=fp.name)
    print(f"[bridge-v1] DONE gates={payload['bridge_v1_gates']} total_mb={export_res['total_mb']} a2i_mrr={ret_a2i['mrr_at_10']} cka={mean_cka}", flush=True)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preset", choices=sorted(BRIDGE_PRESETS.keys()), default="exp_bridge_001_t4")
    p.add_argument("--exp-id", default=None)
    p.add_argument("--out-dir", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/shobdo/bridge_work"))
    for f, t in (("--steps", int), ("--batch-size", int), ("--lr", float), ("--min-lr", float), ("--warmup-steps", int), ("--ema-decay", float), ("--subak-shards", int), ("--train-cap", int), ("--max-minutes", float), ("--av-loss-weight", float), ("--vt-loss-weight", float)):
        p.add_argument(f, type=t, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    p = BRIDGE_PRESETS[args.preset]
    if args.exp_id is None:
        args.exp_id = str(p.get("exp_id", EXPERIMENT_ID))
    for k in ("steps", "batch_size", "lr", "min_lr", "warmup_steps", "ema_decay", "subak_shards", "train_cap", "max_minutes"):
        if getattr(args, k) is None:
            setattr(args, k, p[k])
    if getattr(args, "av_loss_weight", None) is None:
        args.av_loss_weight = float(p.get("av_loss_weight", 0.90))
    if getattr(args, "vt_loss_weight", None) is None:
        args.vt_loss_weight = float(p.get("vt_loss_weight", 1.0))
    if args.dry_run:
        print(json.dumps(run_dry_run(args.out_dir, preset=args.preset, exp_id=args.exp_id, seed=args.seed), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    run_live_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
