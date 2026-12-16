"""Axis 13: Cross-Lingual Bangla Embeddings (Embed v1/v2) & Tri-Modal Platonic Retrieval (Bridge v1.0)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from shobdo_bridge import BridgeConfig, BridgeONNX, estimate_bridge_int8_bytes
from shobdo_embed import EmbedConfig, EmbedONNX, cosine_similarity

REPO_ROOT = Path(__file__).resolve().parents[1]

AXIS_ID = 13
AXIS_NAME = "embed_and_bridge_multimodal"
AXIS_TITLE = "Bangla Matryoshka Embeddings & Tri-Modal Audio-Vision-Text Bridge"

EMBED_TELEMETRY_FILE = "embed_v1.json"
BRIDGE_TELEMETRY_FILE = "bridge_v1.json"


def _all_finite(obj: Any) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return True
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _all_finite(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return False


def _load_json(override_path: Path | None, default_name: str) -> dict[str, Any] | None:
    if override_path is not None:
        return json.loads(override_path.read_text(encoding="utf-8")) if override_path.is_file() else None
    p = REPO_ROOT / "results" / "telemetry" / default_name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _run_pure_probes() -> dict[str, Any]:
    emb_rt = EmbedONNX(fallback_mode=True, config=EmbedConfig())
    v_bn, v_bng, v_unrel = emb_rt.encode(
        ["ঢাকায় আজ হালকা বৃষ্টি হচ্ছে", "dhakay aj halka brishti hochhe", "ব্যাংক পাসওয়ার্ড রিসেট"],
        dim=384,
    )
    sim_bn_bng = cosine_similarity(v_bn, v_bng)
    sim_bn_unrel = cosine_similarity(v_bn, v_unrel)
    b_codes = emb_rt.encode(["বাংলা সার্চ", "bangla search"], dim=384, binary=True)

    br_cfg = BridgeConfig()
    br_rt = BridgeONNX(fallback_mode=True, config=br_cfg)
    t_vecs = br_rt.encode_text(["আমি বাংলায় গান গাই।", "রেলস্টেশনে ট্রেন দাঁড়িয়ে আছে।"], dim=384)
    a_vecs = br_rt.encode_audio([[0.25 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(3200)]], dim=384)
    i_vecs = br_rt.encode_image([[[0.5] * 32 for _ in range(32)]], dim=384)
    hits = br_rt.cross_modal_search(t_vecs[0], t_vecs, top_k=2)

    est_bridge = estimate_bridge_int8_bytes(br_cfg)
    ok = (
        len(v_bn) == 384
        and sim_bn_bng > sim_bn_unrel
        and isinstance(b_codes[0], (bytes, bytearray))
        and len(b_codes[0]) == 48
        and len(t_vecs) == 2
        and len(a_vecs[0]) == 384
        and len(i_vecs[0]) == 384
        and hits[0]["index"] == 0
        and len(br_rt.binarize(t_vecs[0])) == 48
        and est_bridge["total"] < 15_000_000
    )
    return {
        "ok": ok,
        "embed_bn_banglish_sim": round(sim_bn_bng, 4),
        "embed_unrelated_sim": round(sim_bn_unrel, 4),
        "bridge_est_total_bytes": int(est_bridge["total"]),
    }


def run(
    *,
    embed_path: Path | None = None,
    bridge_path: Path | None = None,
) -> dict[str, Any]:
    probe = _run_pure_probes()
    emb_tel = _load_json(embed_path, EMBED_TELEMETRY_FILE)
    br_tel = _load_json(bridge_path, BRIDGE_TELEMETRY_FILE)

    if emb_tel is None:
        out = {
            "axis": AXIS_ID,
            "name": AXIS_NAME,
            "title": AXIS_TITLE,
            "status": "pending_colab_telemetry",
            "metrics": {"probe": probe, "embed_live": False, "bridge_live": False},
            "gates": {
                "unit_probes_ok": bool(probe["ok"]),
                "embed_telemetry_present": False,
                "strict_json_finite": True,
            },
        }
        assert _all_finite(out)
        return out

    overall = emb_tel.get("heldout_overall", {})
    d384 = overall.get("384d", {})
    d64 = overall.get("64d", {})
    emb_exp = emb_tel.get("onnx_export", {})
    emb_gates = emb_tel.get("embed_v1_gates", {})

    emb_live_ok = (
        not bool(emb_tel.get("dry_run", True))
        and int(emb_tel.get("leakage_violations", 1)) == 0
        and int(emb_exp.get("conv_integer_nodes", 1)) == 0
        and int(emb_exp.get("matmul_nbits_nodes", 1)) == 0
        and bool(emb_gates.get("all_passed", False))
    )

    br_live = bool(br_tel is not None and not br_tel.get("dry_run", True))
    br_gates = (br_tel or {}).get("bridge_v1_gates", {})
    br_ok = True if br_tel is None else (
        not bool(br_tel.get("dry_run", True))
        and int(br_tel.get("leakage_violations", 1)) == 0
        and bool(br_gates.get("all_passed", False))
    )

    metrics: dict[str, Any] = {
        "embed_live": not bool(emb_tel.get("dry_run", True)),
        "embed_experiment_id": str(emb_tel.get("experiment_id", "EXP-EMBED-001")),
        "embed_size_mb": float(emb_exp.get("size_mb", 0.0)),
        "embed_384d_mrr10": float(d384.get("mrr_at_10", 0.0)),
        "embed_384d_r10": float(d384.get("recall_at_10", 0.0)),
        "embed_64d_mrr10": float(d64.get("mrr_at_10", 0.0)),
        "embed_binary384_mrr10": float(overall.get("binary_384b", {}).get("mrr_at_10", 0.0)),
        "bridge_live": br_live,
        "bridge_size_mb": float((br_tel or {}).get("onnx_export", {}).get("total_mb", 0.0)),
        "bridge_audio_to_image_mrr10": float((br_tel or {}).get("retrieval", {}).get("audio_to_image", {}).get("mrr_at_10", 0.0)),
        "bridge_mean_cross_modal_cka": float((br_tel or {}).get("platonic_alignment", {}).get("mean_cross_modal_cka", 0.0)),
        "probe": probe,
    }
    gates: dict[str, bool] = {
        "unit_probes_ok": bool(probe["ok"]),
        "embed_telemetry_present": True,
        "embed_all_gates_passed": bool(emb_live_ok),
        "bridge_if_present_passed": bool(br_ok),
        "strict_json_finite": _all_finite({"metrics": metrics}),
    }
    status = "ok" if all(gates.values()) else "failed"
    return {
        "axis": AXIS_ID,
        "name": AXIS_NAME,
        "title": AXIS_TITLE,
        "status": status,
        "metrics": metrics,
        "gates": gates,
    }
