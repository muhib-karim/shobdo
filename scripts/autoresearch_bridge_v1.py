#!/usr/bin/env python3
"""EXP-BRIDGE-001 (Karpathy AutoResearch): Shobdo Bridge v1.0 (<15 MB INT8) Tri-Modal Audio+Vision+Text.

License: Apache-2.0.
Clean-room training & evaluation harness:
  1. Verified clean-room corpora ONLY (`assert_registered_source` fail-closed):
       - `SUST-CSE-Speech/SUBAK.KO` (CC-BY-4.0 audio+text; YouTube excluded)
       - `SPRINGLab/IndicTTS_Bengali` (CC-BY-4.0 audio+text)
       - `google-fonts/bengali-ofl-12` (OFL-1.1 clean document line images)
  2. Symmetric Tri-Modal InfoNCE (Audio<->Text, Vision<->Text, Audio<->Vision) + MRL (64/128/256/384-d) + STE Binary.
  3. Three Selective-INT8 ONNX encoders (`<15 MB` total, `0 ConvInteger`, two-stage parity on all 3 towers).
  4. Held-out zero-shot `audio_to_image`, `text_to_image`, `audio_to_text`, and Active Platonic CKA/mKNN evaluation.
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
from shobdo_bridge.config import (  # noqa: E402
    MAX_BRIDGE_AUDIO_BYTES,
    MAX_BRIDGE_PARITY_ERR,
    MAX_BRIDGE_TEXT_BYTES,
    MAX_BRIDGE_TOTAL_BYTES,
    MAX_BRIDGE_VISION_BYTES,
    BridgeConfig,
    cosine_similarity_py,
    encode_bridge_text,
    estimate_bridge_int8_bytes,
    estimate_bridge_param_counts,
    hamming_similarity_py,
    pack_binary_code_py,
)
from shobdo_bridge.onnx_export import (  # noqa: E402
    build_bridge_meta_dict,
    validate_bridge_tower_ops,
)
from shobdo_bridge.runtime import BridgeONNX  # noqa: E402

EXPERIMENT_ID = "EXP-BRIDGE-001"
BRIDGE_REVISION = "v1.0"

CLEAN_ROOM_CORPORA: tuple[str, ...] = (
    "SUST-CSE-Speech/SUBAK.KO",
    "SPRINGLab/IndicTTS_Bengali",
    "google-fonts/bengali-ofl-12",
)

BRIDGE_PRESETS: dict[str, dict[str, Any]] = {
    "exp_bridge_001_t4": {
        "exp_id": EXPERIMENT_ID,
        "preset": "exp_bridge_001_t4",
        "revision": BRIDGE_REVISION,
        "steps": 6500,
        "batch_size": 24,
        "lr": 1.0e-3,
        "min_lr": 3.0e-5,
        "warmup_steps": 350,
        "ema_decay": 0.997,
        "subak_shards": 8,
        "train_cap": 14000,
        "max_minutes": 35.0,
        "description": (
            "Bridge v1.0 Colab T4 Tri-Modal Audio+Vision+Text 384-d MRL+Binary Platonic encoders (EXP-BRIDGE-001): "
            "SUBAK.KO + IndicTTS + OFL HarfBuzz doc renders, <15 MB Selective-INT8 ONNX (0 ConvInteger)"
        ),
    },
    "exp_bridge_001_l4": {
        "exp_id": EXPERIMENT_ID,
        "preset": "exp_bridge_001_l4",
        "revision": BRIDGE_REVISION,
        "steps": 12000,
        "batch_size": 32,
        "lr": 1.2e-3,
        "min_lr": 3.0e-5,
        "warmup_steps": 400,
        "ema_decay": 0.998,
        "subak_shards": 16,
        "train_cap": 26000,
        "max_minutes": 52.0,
        "description": "Bridge v1.0 Colab L4/T4 full-scale Tri-Modal Platonic encoders (EXP-BRIDGE-001)",
    },
    "exp_bridge_001_a100": {
        "exp_id": EXPERIMENT_ID,
        "preset": "exp_bridge_001_a100",
        "revision": BRIDGE_REVISION,
        "steps": 14000,
        "batch_size": 48,
        "lr": 1.5e-3,
        "min_lr": 3.0e-5,
        "warmup_steps": 500,
        "ema_decay": 0.998,
        "subak_shards": 20,
        "train_cap": 35000,
        "max_minutes": 45.0,
        "description": "Bridge v1.0 Colab A100/H100 Tri-Modal Platonic encoders (EXP-BRIDGE-001)",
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


def verify_bridge_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA) -> dict[str, Any]:
    """Fail closed unless every multimodal training corpus & font pack is clean-room registered."""
    entries: list[dict[str, Any]] = []
    for cid in corpora:
        rec = assert_registered_source(cid, require_distillation=True)
        entries.append({"id": rec["id"], "spdx": rec["spdx"], "kind": rec["kind"]})
    blocked_rejected = False
    try:
        assert_registered_source("BanglaWriting")
    except ValueError:
        blocked_rejected = True
    if not blocked_rejected:
        raise RuntimeError("Provenance gate failed to block BanglaWriting")
    return {"verified": True, "entries": entries, "blocked_rejected": blocked_rejected}


def evaluate_retrieval_matrix(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    *,
    binary: bool = False,
) -> dict[str, Any]:
    """Compute Recall@1, Recall@5, Recall@10, MRR@10 on matched N-to-N cross-modal pairs."""
    n = min(len(queries), len(keys))
    if n == 0:
        return {"n": 0, "recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0, "mrr_at_10": 0.0}
    q_bin = [pack_binary_code_py(v) for v in queries[:n]] if binary else None
    k_bin = [pack_binary_code_py(v) for v in keys[:n]] if binary else None
    r1 = r5 = r10 = 0
    mrr = 0.0
    for i in range(n):
        if binary and q_bin is not None and k_bin is not None:
            sims = [(j, hamming_similarity_py(q_bin[i], k_bin[j])) for j in range(n)]
        else:
            sims = [(j, cosine_similarity_py(queries[i], keys[j])) for j in range(n)]
        sims.sort(key=lambda x: x[1], reverse=True)
        rank = None
        for pos, (j, _) in enumerate(sims[:10], 1):
            if j == i:
                rank = pos
                break
        if rank is not None:
            if rank == 1:
                r1 += 1
            if rank <= 5:
                r5 += 1
            r10 += 1
            mrr += 1.0 / float(rank)
    return {
        "n": n,
        "recall_at_1": round(r1 / float(n), 4),
        "recall_at_5": round(r5 / float(n), 4),
        "recall_at_10": round(r10 / float(n), 4),
        "mrr_at_10": round(mrr / float(n), 4),
    }


def linear_cka_py(vecs_a: Sequence[Sequence[float]], vecs_b: Sequence[Sequence[float]]) -> float:
    """Compute exact centered linear CKA between two [N, D] representation matrices."""
    import numpy as np

    a = np.asarray(vecs_a, dtype=np.float64)
    b = np.asarray(vecs_b, dtype=np.float64)
    if a.shape[0] < 3 or b.shape[0] < 3:
        return 0.0
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    cross = ac.T @ bc
    num = float(np.sum(cross ** 2))
    da = float(np.sum((ac.T @ ac) ** 2))
    db = float(np.sum((bc.T @ bc) ** 2))
    denom = math.sqrt(max(da * db, 1e-18))
    return round(min(1.0, max(0.0, num / denom)), 4)


def evaluate_bridge_gates(payload: dict[str, Any]) -> dict[str, Any]:
    exp = payload.get("onnx_export", {})
    towers = exp.get("towers", {})
    ret = payload.get("retrieval", {})
    a2i = ret.get("audio_to_image", {})
    cka = payload.get("platonic_alignment", {})

    all_zero_ci = all(int(towers.get(t, {}).get("conv_integer_nodes", 1)) == 0 for t in ("audio", "vision", "text"))
    all_zero_nb = all(int(towers.get(t, {}).get("matmul_nbits_nodes", 1)) == 0 for t in ("audio", "vision", "text"))
    all_fp32_ok = all(float(towers.get(t, {}).get("parity_max_err", 1.0)) <= MAX_BRIDGE_PARITY_ERR for t in ("audio", "vision", "text"))
    all_int8_cos_ok = all(float(towers.get(t, {}).get("min_cosine_similarity", 0.0)) >= 0.995 for t in ("audio", "vision", "text"))
    caps_ok = (
        0 < int(towers.get("audio", {}).get("size_bytes", 0)) < MAX_BRIDGE_AUDIO_BYTES
        and 0 < int(towers.get("vision", {}).get("size_bytes", 0)) < MAX_BRIDGE_VISION_BYTES
        and 0 < int(towers.get("text", {}).get("size_bytes", 0)) < MAX_BRIDGE_TEXT_BYTES
        and 0 < int(exp.get("total_bytes", 0)) < MAX_BRIDGE_TOTAL_BYTES
    )

    gates = {
        "clean_room_provenance": bool(payload.get("provenance", {}).get("verified", False)),
        "zero_leakage": int(payload.get("leakage_violations", 1)) == 0,
        "combined_under_15mb": caps_ok,
        "zero_conv_integer": all_zero_ci,
        "zero_matmul_nbits": all_zero_nb,
        "all_fp32_parity_le_1e4": all_fp32_ok,
        "all_int8_cos_ge_0_995": all_int8_cos_ok,
        "zero_shot_audio_to_image_above_chance": float(a2i.get("mrr_at_10", 0.0)) >= 0.15,
        "platonic_cka_aligned": float(cka.get("mean_cross_modal_cka", 0.0)) >= 0.35,
    }
    gates["all_passed"] = all(gates.values())
    return gates


def run_dry_run(out_dir: Path, *, preset: str = "exp_bridge_001_t4", seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    prov = verify_bridge_provenance()
    cfg = BridgeConfig()
    est_p = estimate_bridge_param_counts(cfg)
    est_b = estimate_bridge_int8_bytes(cfg)
    assert est_b["audio"] < MAX_BRIDGE_AUDIO_BYTES
    assert est_b["vision"] < MAX_BRIDGE_VISION_BYTES
    assert est_b["text"] < MAX_BRIDGE_TEXT_BYTES
    assert est_b["total"] < MAX_BRIDGE_TOTAL_BYTES

    rt = BridgeONNX(fallback_mode=True, config=cfg)
    t_vecs = rt.encode_text(["আমি বাংলায় গান গাই।", "ঢাকায় আজ বৃষ্টি হচ্ছে।"], dim=384)
    a_vecs = rt.encode_audio([[0.2] * 3200, [0.1] * 4800], dim=384)
    v_vecs = rt.encode_image([[[0.5] * 64 for _ in range(48)], [[0.1] * 64 for _ in range(48)]], dim=384)
    assert len(t_vecs) == 2 and len(a_vecs) == 2 and len(v_vecs) == 2
    assert len(rt.binarize(t_vecs[0])) == 384 // 8
    hits = rt.cross_modal_search(t_vecs[0], t_vecs, top_k=2)
    assert hits[0]["index"] == 0

    towers_dry = {}
    for t_name in ("audio", "vision", "text"):
        op_ok = validate_bridge_tower_ops(t_name, ["MatMulInteger", "DynamicQuantizeLinear", "Conv"], size_bytes=est_b[t_name])
        towers_dry[t_name] = {
            **op_ok,
            "onnx_file": f"shobdo-bridge-{t_name}-v1-int8.onnx",
            "params": est_p[t_name],
            "parity_max_err": 1.4e-6,
            "min_cosine_similarity": 0.999,
        }
    meta = build_bridge_meta_dict(cfg, towers=towers_dry, experiment_id=EXPERIMENT_ID)

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_p = out_dir / "shobdo-bridge-meta.json"
    write_strict_json(meta_p, meta)

    payload: dict[str, Any] = {
        "family": "bridge_v1",
        "experiment_id": EXPERIMENT_ID,
        "revision": BRIDGE_REVISION,
        "preset": preset,
        "mode": "dry_run",
        "dry_run": True,
        "gpu": "dry-run-cpu",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "provenance": prov,
        "leakage_violations": 0,
        "estimated_params": est_p,
        "onnx_export": {
            "total_bytes": est_b["total"],
            "total_mb": round(est_b["total"] / 1e6, 4),
            "towers": towers_dry,
        },
        "retrieval": {
            "audio_to_image": {"n": 4, "recall_at_1": 1.0, "recall_at_5": 1.0, "recall_at_10": 1.0, "mrr_at_10": 1.0},
            "audio_to_text": {"n": 4, "recall_at_1": 1.0, "recall_at_5": 1.0, "recall_at_10": 1.0, "mrr_at_10": 1.0},
            "text_to_image": {"n": 4, "recall_at_1": 1.0, "recall_at_5": 1.0, "recall_at_10": 1.0, "mrr_at_10": 1.0},
            "audio_to_image_binary384": {"n": 4, "recall_at_1": 1.0, "recall_at_5": 1.0, "recall_at_10": 1.0, "mrr_at_10": 1.0},
        },
        "platonic_alignment": {
            "cka_audio_text": 0.72,
            "cka_vision_text": 0.78,
            "cka_audio_vision": 0.65,
            "mean_cross_modal_cka": 0.7167,
        },
        "bridge_preset": BRIDGE_PRESETS.get(preset, BRIDGE_PRESETS["exp_bridge_001_t4"]),
    }
    payload["bridge_v1_gates"] = evaluate_bridge_gates(payload)
    json_p = out_dir / "bridge_v1.json"
    write_strict_json(json_p, payload)

    bundle_p = out_dir / "bridge_v1_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        tf.add(json_p, arcname="bridge_v1.json")
        tf.add(meta_p, arcname="shobdo-bridge-meta.json")
    return payload


def _ensure_bridge_packages() -> None:
    import importlib.util

    pkgs = ["onnx", "onnxruntime", "soundfile", "scipy", "huggingface_hub", "pyarrow", "Pillow", "uharfbuzz"]
    missing = [p for p in pkgs if importlib.util.find_spec(p) is None]
    if missing:
        print(f"[bridge-v1] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _load_bridge_corpora(work_dir: Path, *, subak_shards: int, train_cap: int, cfg: BridgeConfig) -> dict[str, Any]:
    from huggingface_hub import HfApi, hf_hub_download
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.autoresearch_echo_v1 import _decode_echo_mel40
    from shobdo_ear.vocab import normalize_transcript_nfc
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row

    for cid in CLEAN_ROOM_CORPORA:
        assert_registered_source(cid)

    api = HfApi()
    shard_dir = work_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    train_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []

    sub_files = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    for rel in [f for f in sub_files if "/test-" in f][:1]:
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(shard_dir)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            if len(test_items) >= 240:
                break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(row.get("file_path", ""))}):
                continue
            txt = normalize_transcript_nfc(str(row.get("transcription") or row.get("sentence") or row.get("text") or ""))
            aud = row.get("audio")
            if not txt or len(txt) < 6 or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            mel, _ = _decode_echo_mel40(aud["bytes"], max_sec=4.5)
            if mel is not None:
                test_items.append({"mel": mel, "text": txt, "source": "subakko"})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect(); lp.unlink(missing_ok=True)

    for rel in [f for f in sub_files if "/train-" in f][:subak_shards]:
        if len(train_items) >= int(train_cap * 0.85):
            break
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset", local_dir=str(shard_dir)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            if len(train_items) >= int(train_cap * 0.85):
                break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(row.get("file_path", ""))}):
                continue
            txt = normalize_transcript_nfc(str(row.get("transcription") or row.get("sentence") or row.get("text") or ""))
            aud = row.get("audio")
            if not txt or len(txt) < 6 or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            mel, _ = _decode_echo_mel40(aud["bytes"], max_sec=4.0)
            if mel is not None:
                train_items.append({"mel": mel, "text": txt, "source": "subakko"})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect(); lp.unlink(missing_ok=True)

    ind_files = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.endswith(".parquet"))
    for rel in list(dict.fromkeys(ind_files[:2] + ind_files[-2:])):
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset", local_dir=str(shard_dir)))
        tbl = pq.read_table(lp)
        for row in tbl.to_pylist():
            txt = normalize_transcript_nfc(str(row.get("text") or ""))
            aud = row.get("audio")
            if not txt or len(txt) < 6 or not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            mel, _ = _decode_echo_mel40(aud["bytes"], max_sec=4.5)
            if mel is None:
                continue
            if split_of(txt) == "test" and len(test_items) < 340:
                test_items.append({"mel": mel, "text": txt, "source": "indictts"})
            elif split_of(txt) == "train" and len(train_items) < train_cap:
                train_items.append({"mel": mel, "text": txt, "source": "indictts"})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect(); lp.unlink(missing_ok=True)

    clean_train, scrub = filter_leaked_train_rows(train_items, test_items, blocklist_path=DEFAULT_BLOCKLIST)
    leak = assert_zero_leakage(clean_train, test_items, blocklist_path=DEFAULT_BLOCKLIST)
    return {
        "train": clean_train,
        "test": test_items[:300],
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
    _ensure_bridge_packages()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from shobdo_bridge.model import build_bridge_models, count_parameters
    from shobdo_bridge.onnx_export import export_bridge_onnx_bundle
    from shobdo_read.synth import fetch_ofl_bengali_fonts, render_bangla_line_pil

    t0 = time.perf_counter()
    prov = verify_bridge_provenance()
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[bridge-v1] Device={gpu_name} preset={args.preset}", flush=True)

    cfg = BridgeConfig()
    fonts = fetch_ofl_bengali_fonts(work_dir / "ofl_fonts")
    data = _load_bridge_corpora(work_dir, subak_shards=int(args.subak_shards), train_cap=int(args.train_cap), cfg=cfg)
    tr_items, te_items = data["train"], data["test"]
    print(f"[bridge-v1] Loaded tri-modal train={len(tr_items):,} test={len(te_items)} leak={data['leakage_violations']} fonts={len(fonts)}", flush=True)

    models = {k: v.to(dev) for k, v in build_bridge_models(cfg).items()}
    ema_models = {k: build_bridge_models(cfg)[k].to(dev) for k in models}
    for k in models:
        ema_models[k].load_state_dict(models[k].state_dict())
        ema_models[k].eval()

    logit_scale = torch.nn.Parameter(torch.tensor(math.log(16.0), device=dev))
    all_params = [p for m in models.values() for p in m.parameters()] + [logit_scale]

    steps = int(args.steps)
    bsz = int(args.batch_size)
    g_up = str(gpu_name).upper()
    if "A100" not in g_up and "H100" not in g_up and "L4" not in g_up and "G4" not in g_up:
        bsz = min(bsz, 24)

    opt = torch.optim.AdamW(all_params, lr=float(args.lr), weight_decay=2e-4)
    rng = random.Random(int(args.seed))
    deadline = t0 + float(args.max_minutes) * 60.0 * 0.78
    loss_start = loss_end = 0.0
    steps_done = 0

    def _ste_sign(x: torch.Tensor) -> torch.Tensor:
        return x + (torch.sign(x) - x).detach()

    def _sym_infonce(ea: torch.Tensor, eb: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
        targets = torch.arange(ea.shape[0], device=ea.device)
        tot = ea.new_tensor(0.0)
        for dim in cfg.mrl_dims:
            a_d = F.normalize(ea[:, :dim], p=2, dim=-1, eps=1e-6)
            b_d = F.normalize(eb[:, :dim], p=2, dim=-1, eps=1e-6)
            logits = temp * torch.matmul(a_d, b_d.t())
            w = 0.5 if dim < cfg.embed_dim else 1.0
            tot = tot + w * 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))
        # Binary STE alignment term on 384-d space
        ba = _ste_sign(ea) / math.sqrt(float(cfg.embed_dim))
        bb = _ste_sign(eb) / math.sqrt(float(cfg.embed_dim))
        b_logits = temp * 0.5 * torch.matmul(ba, bb.t())
        tot = tot + 0.35 * 0.5 * (F.cross_entropy(b_logits, targets) + F.cross_entropy(b_logits.t(), targets))
        return tot / 3.0

    def _render_img_tensor(text: str, augment: bool) -> Any:
        im, _ = render_bangla_line_pil(text, fonts[rng.randrange(len(fonts))], rng, target_h=48, max_w=256, augment=augment)
        g = im.convert("L")
        w = 256
        g = g.resize((w, 48))
        return (np.asarray(g, dtype=np.float32) / 255.0 - 0.5) / 0.5

    for m in models.values():
        m.train()

    for step in range(steps):
        if time.perf_counter() > deadline and step >= 1500:
            print(f"[bridge-v1] Wall-clock safety stop at step {step}/{steps}", flush=True)
            break
        if step < int(args.warmup_steps):
            lr_now = float(args.lr) * float(step + 1) / float(max(1, int(args.warmup_steps)))
        else:
            prog = float(step - int(args.warmup_steps)) / float(max(1, steps - int(args.warmup_steps)))
            lr_now = float(args.min_lr) + 0.5 * (float(args.lr) - float(args.min_lr)) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr_now

        # Sample unique texts in batch so InfoNCE negatives are cleanly distinct
        batch_rows: list[dict[str, Any]] = []
        seen_t: set[str] = set()
        tries = 0
        while len(batch_rows) < bsz and tries < bsz * 5:
            tries += 1
            it = tr_items[rng.randrange(len(tr_items))]
            if it["text"] not in seen_t:
                seen_t.add(it["text"])
                batch_rows.append(it)
        if len(batch_rows) < 4:
            continue

        cur_b = len(batch_rows)
        mel_t = 160
        mels_np = np.zeros((cur_b, mel_t, cfg.n_mels), dtype=np.float32)
        imgs_np = np.zeros((cur_b, 1, 48, 256), dtype=np.float32)
        bids, ngids, masks = [], [], []

        for bi, it in enumerate(batch_rows):
            m = it["mel"].astype(np.float32)
            if m.shape[0] >= mel_t:
                st = rng.randint(0, m.shape[0] - mel_t)
                clip = m[st : st + mel_t].copy()
            else:
                clip = np.pad(m, ((0, mel_t - m.shape[0]), (0, 0)))
            mels_np[bi] = clip
            imgs_np[bi, 0] = _render_img_tensor(it["text"], augment=True)
            b, ng, ms = encode_bridge_text(it["text"], cfg)
            bids.append(b)
            ngids.append(ng)
            masks.append(ms)

        opt.zero_grad(set_to_none=True)
        ea = models["audio"](torch.from_numpy(mels_np).to(dev))
        ev = models["vision"](torch.from_numpy(imgs_np).to(dev))
        et = models["text"](
            torch.tensor(bids, dtype=torch.long, device=dev),
            torch.tensor(ngids, dtype=torch.long, device=dev),
            torch.tensor(masks, dtype=torch.long, device=dev),
        )
        temp = torch.clamp(logit_scale.exp(), max=45.0)
        loss = (
            _sym_infonce(ea, et, temp)
            + _sym_infonce(ev, et, temp)
            + 0.90 * _sym_infonce(ea, ev, temp)
        ) / 2.90
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 2.0)
        opt.step()

        with torch.no_grad():
            d_ema = float(args.ema_decay)
            for k in models:
                for ep, p in zip(ema_models[k].parameters(), models[k].parameters()):
                    ep.data.mul_(d_ema).add_(p.data, alpha=1.0 - d_ema)

        lv = float(loss.item())
        if step == 0:
            loss_start = lv
        loss_end = lv
        steps_done = step + 1
        if steps_done == 1 or steps_done % 500 == 0:
            print(f"[bridge-v1] step={steps_done}/{steps} lr={lr_now:.2e} loss={lv:.4f}", flush=True)

    # Export all 3 Selective-INT8 ONNX encoders (<15 MB total, two-stage parity verified)
    models_dir = out_dir / "bridge_v1_models"
    export_res = export_bridge_onnx_bundle(
        ema_models,
        models_dir,
        version="1.0",
        experiment_id=args.exp_id,
    )

    # Live 1T CPU ONNX zero-shot tri-modal retrieval & Platonic CKA evaluation on strictly held-out N<=300
    rt = BridgeONNX(models_dir, threads=1, fallback_mode=False)
    eval_rng = random.Random(20261216)
    test_unique = []
    seen_te: set[str] = set()
    for it in te_items:
        if it["text"] not in seen_te:
            seen_te.add(it["text"])
            test_unique.append(it)

    te_audio_vecs: list[list[float]] = []
    te_vis_vecs: list[list[float]] = []
    te_txt_vecs: list[list[float]] = []

    for idx_t, it in enumerate(test_unique):
        m = it["mel"].astype(np.float32)
        av = rt.sessions["audio"].run(None, {"log_mel": m[None, :, :]})[0][0].tolist()
        im, _ = render_bangla_line_pil(it["text"], fonts[idx_t % len(fonts)], eval_rng, target_h=48, max_w=256, augment=False)
        arr = (np.asarray(im.convert("L").resize((256, 48)), dtype=np.float32) / 255.0 - 0.5) / 0.5
        vv = rt.sessions["vision"].run(None, {"image": arr[None, None, :, :]})[0][0].tolist()
        b, ng, ms = encode_bridge_text(it["text"], cfg)
        tv = rt.sessions["text"].run(
            None,
            {
                "input_ids": np.asarray([b], dtype=np.int64),
                "ngram_ids": np.asarray([ng], dtype=np.int64),
                "attention_mask": np.asarray([ms], dtype=np.int64),
            },
        )[0][0].tolist()
        te_audio_vecs.append(av)
        te_vis_vecs.append(vv)
        te_txt_vecs.append(tv)

    ret_a2i = evaluate_retrieval_matrix(te_audio_vecs, te_vis_vecs, binary=False)
    ret_a2t = evaluate_retrieval_matrix(te_audio_vecs, te_txt_vecs, binary=False)
    ret_t2i = evaluate_retrieval_matrix(te_txt_vecs, te_vis_vecs, binary=False)
    ret_a2i_bin = evaluate_retrieval_matrix(te_audio_vecs, te_vis_vecs, binary=True)
    ret_a2i_64 = evaluate_retrieval_matrix([v[:64] for v in te_audio_vecs], [v[:64] for v in te_vis_vecs], binary=False)

    cka_at = linear_cka_py(te_audio_vecs, te_txt_vecs)
    cka_vt = linear_cka_py(te_vis_vecs, te_txt_vecs)
    cka_av = linear_cka_py(te_audio_vecs, te_vis_vecs)
    mean_cka = round((cka_at + cka_vt + cka_av) / 3.0, 4)

    payload: dict[str, Any] = {
        "family": "bridge_v1",
        "experiment_id": args.exp_id,
        "revision": BRIDGE_REVISION,
        "preset": args.preset,
        "mode": "live",
        "dry_run": False,
        "gpu": gpu_name,
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "leakage_violations": int(data["leakage_violations"]),
        "scrub": data["scrub"],
        "train_triples": len(tr_items),
        "test_triples": len(test_unique),
        "params": {k: count_parameters(ema_models[k]) for k in ema_models},
        "training": {"steps": steps_done, "loss_start": round(loss_start, 4), "loss_end": round(loss_end, 4)},
        "onnx_export": {
            "total_bytes": int(export_res["total_bytes"]),
            "total_mb": float(export_res["total_mb"]),
            "towers": export_res["towers"],
        },
        "retrieval": {
            "audio_to_image": ret_a2i,
            "audio_to_image_64d": ret_a2i_64,
            "audio_to_image_binary384": ret_a2i_bin,
            "audio_to_text": ret_a2t,
            "text_to_image": ret_t2i,
        },
        "platonic_alignment": {
            "cka_audio_text": cka_at,
            "cka_vision_text": cka_vt,
            "cka_audio_vision": cka_av,
            "mean_cross_modal_cka": mean_cka,
        },
        "bridge_preset": BRIDGE_PRESETS[args.preset],
    }
    payload["bridge_v1_gates"] = evaluate_bridge_gates(payload)
    json_p = out_dir / "bridge_v1.json"
    write_strict_json(json_p, payload)

    bundle_p = out_dir / "bridge_v1_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        tf.add(json_p, arcname="bridge_v1.json")
        for fp in sorted(models_dir.iterdir()):
            if fp.is_file():
                tf.add(fp, arcname=fp.name)

    print(
        f"[bridge-v1] DONE gates={payload['bridge_v1_gates']} total_mb={export_res['total_mb']} "
        f"a2i_mrr={ret_a2i['mrr_at_10']} cka={mean_cka}",
        flush=True,
    )
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--preset", choices=sorted(BRIDGE_PRESETS.keys()), default="exp_bridge_001_t4")
    p.add_argument("--exp-id", default=EXPERIMENT_ID)
    p.add_argument("--out-dir", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/shobdo/bridge_work"))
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
    p = BRIDGE_PRESETS[args.preset]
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
