"""Axis 17: Bangla/Banglish Sentiment, 7-Emotion, 4-Register & Urgency Affect Analysis (Vibe v1.0)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from shobdo_vibe import (
    EMOTION_LABELS,
    MAX_VIBE_ONNX_BYTES,
    REGISTER_LABELS,
    SENTIMENT_LABELS,
    URGENCY_LABELS,
    VibeConfig,
    VibeONNX,
    estimate_vibe_int8_bytes,
)
from .axes._common import all_finite as _all_finite, load_json_or_telemetry, strict_json_finite

REPO_ROOT = Path(__file__).resolve().parents[1]
AXIS_ID = 17
AXIS_NAME = "vibe_affect"
AXIS_TITLE = "Bangla/Banglish Sentiment, 7-Emotion, 4-Register & Urgency Affect Analysis (Vibe v1.0)"
VIBE_TELEMETRY_FILE = "vibe_v1.json"


def _run_pure_probes() -> dict[str, Any]:
    cfg = VibeConfig()
    vibe = VibeONNX(config=cfg, fallback_mode=True)
    probes = (
        ("pos_cholit", "আজকের অনুষ্ঠানটা দারুণ সুন্দর এবং খুব ভালো লেগেছে!"),
        ("neg_urgent", "জরুরি সাহায্য দরকার! আমার খুব বিপদ ও ভয় লাগছে, এখনই অ্যাম্বুলেন্স পাঠান!"),
        ("sadhu", "তাহারা প্রভাতে বিদ্যালয়ে গমন করিয়া থাকেন।"),
        ("banglish", "vai ajke khub bhalo lagche, dhonnobad!"),
    )
    results: dict[str, dict[str, Any]] = {}
    latencies: list[float] = []
    schema_ok = True
    for key, text in probes:
        res = vibe.analyze(text)
        res2 = vibe.analyze(text)
        latencies.append(float(res.get("latency_ms", 0.0)))
        s_sum = sum(float(v) for v in res["sentiment_probs"].values())
        e_sum = sum(float(v) for v in res["emotion_probs"].values())
        r_sum = sum(float(v) for v in res["register_probs"].values())
        det_ok = (
            res["sentiment"] == res2["sentiment"]
            and res["emotion"] == res2["emotion"]
            and res["register"] == res2["register"]
            and abs(float(res["urgency"]) - float(res2["urgency"])) <= 1e-9
        )
        valid = (
            res["sentiment"] in SENTIMENT_LABELS
            and res["emotion"] in EMOTION_LABELS
            and res["register"] in REGISTER_LABELS
            and res["urgency_label"] in URGENCY_LABELS
            and math.isfinite(float(res["urgency"]))
            and 0.0 <= float(res["urgency"]) <= 1.0
            and abs(s_sum - 1.0) < 1e-3
            and abs(e_sum - 1.0) < 1e-3
            and abs(r_sum - 1.0) < 1e-3
            and int(res["pooled_dim"]) == cfg.d_model
            and res["fallback_mode"] is True
            and det_ok
        )
        if not valid:
            schema_ok = False
        results[key] = res

    est_bytes = int(estimate_vibe_int8_bytes(cfg))
    ok = (
        schema_ok
        and est_bytes < MAX_VIBE_ONNX_BYTES
        and results["pos_cholit"]["sentiment"] == "positive"
        and results["neg_urgent"]["sentiment"] == "negative"
        and float(results["neg_urgent"]["urgency"]) > float(results["pos_cholit"]["urgency"])
        and results["sadhu"]["register"] == "sadhu"
        and results["banglish"]["register"] == "banglish"
    )
    mean_ms = sum(latencies) / float(max(1, len(latencies)))
    return {
        "ok": bool(ok),
        "n_probes": len(probes),
        "est_int8_bytes": est_bytes,
        "mean_fallback_ms": round(mean_ms, 4),
        "pooled_dim": int(cfg.d_model),
    }


def run(*, vibe_path: Path | None = None) -> dict[str, Any]:
    probe = _run_pure_probes()
    tel = load_json_or_telemetry(vibe_path, VIBE_TELEMETRY_FILE, repo_root=REPO_ROOT)
    if tel is None:
        out = {
            "axis": AXIS_ID,
            "name": AXIS_NAME,
            "title": AXIS_TITLE,
            "status": "pending_colab_telemetry",
            "metrics": {
                "probe": probe,
                "vibe_present": False,
                "vibe_live": False,
            },
            "gates": {
                "unit_probes_ok": bool(probe["ok"]),
                "vibe_telemetry_present": False,
                "strict_json_finite": True,
            },
        }
        assert _all_finite(out)
        return out

    m = tel.get("metrics") or {}
    bm = tel.get("bnsentmix_heldout_metrics") or {}
    ox = tel.get("onnx_export") or {}
    vg = tel.get("vibe_v1_gates") or {}
    boot = m.get("paired_bootstrap") or {}
    metrics = {
        "vibe_live": not bool(tel.get("dry_run", True)),
        "size_mb": float(ox.get("size_mb", 0.0)),
        "sentiment_macro_f1": float(m.get("sentiment_macro_f1", 0.0)),
        "bnsentmix_sentiment_f1": float(bm.get("sentiment_macro_f1", m.get("sentiment_macro_f1", 0.0))),
        "emotion_macro_f1": float(m.get("emotion_macro_f1", 0.0)),
        "register_accuracy": float(m.get("register_accuracy", 0.0)),
        "urgency_auroc": float(m.get("urgency_auroc", 0.0)),
        "parity_max_err": float(tel.get("parity_max_err", ox.get("parity_max_err", 0.0))),
        "cpu_1t_ms": float(m.get("cpu_1t_ms", m.get("cpu_1t_ms_per_sample", 0.0))),
        "bootstrap_p_value": float(boot.get("p_value", 1.0)),
        "probe": probe,
    }
    gates = {
        "unit_probes_ok": bool(probe["ok"]),
        "vibe_not_dry_run": not bool(tel.get("dry_run", True)),
        "vibe_all_gates_passed": bool(vg.get("all_passed", False)),
        "strict_json_finite": strict_json_finite({"metrics": metrics}),
    }
    return {
        "axis": AXIS_ID,
        "name": AXIS_NAME,
        "title": AXIS_TITLE,
        "status": "ok" if all(gates.values()) else "failed",
        "metrics": metrics,
        "gates": gates,
    }
