"""Axis 15: Causal Speech Enhancement (Clear v1.0) & Speaker Verification / Diarization (Echo v1.0)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from shobdo_clear import ClearConfig, ClearONNX, compute_si_sdr_db, estimate_clear_int8_bytes
from shobdo_echo import EchoConfig, EchoONNX, estimate_echo_int8_bytes

REPO_ROOT = Path(__file__).resolve().parents[1]

AXIS_ID = 15
AXIS_NAME = "clear_enhance_and_echo_speaker"
AXIS_TITLE = "Causal Speech Enhancement (Clear v1.0) & Speaker Verification/Diarization (Echo v1.0)"

CLEAR_TELEMETRY_FILE = "clear_v1.json"
ECHO_TELEMETRY_FILE = "echo_v1.json"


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
    clr_cfg = ClearConfig()
    clr = ClearONNX(fallback_mode=True, config=clr_cfg)
    sig = [0.40 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(4800)]
    noisy = [sig[i] + (0.15 if (i % 7 == 0) else -0.05) for i in range(4800)]
    enh = clr.enhance_pcm(noisy, sample_rate=16000)
    clr.reset_state()
    ch = clr.enhance_chunk(noisy[:2400]) + clr.enhance_chunk(noisy[2400:])
    chunk_err = max(abs(a - b) for a, b in zip(enh, ch))
    in_sdr = compute_si_sdr_db(sig, noisy)
    out_sdr = compute_si_sdr_db(sig, enh)

    ech_cfg = EchoConfig()
    ech = EchoONNX(fallback_mode=True, config=ech_cfg)
    spk_a = [(0.5 + 0.3 * math.sin(2.0 * math.pi * 3.0 * i / 16000.0)) * math.sin(2.0 * math.pi * 140.0 * i / 16000.0) for i in range(6400)]
    spk_b = [(0.5 + 0.3 * math.sin(2.0 * math.pi * 4.0 * i / 16000.0)) * math.sin(2.0 * math.pi * 520.0 * i / 16000.0) for i in range(6400)]
    v_same = ech.verify(spk_a, spk_a, dim=192)
    v_diff = ech.verify(spk_a, spk_b, dim=192)
    diar = ech.diarize_audio(spk_a + spk_b, sample_rate=16000)

    ok = (
        len(enh) == len(noisy)
        and chunk_err < 1e-6
        and math.isfinite(in_sdr)
        and math.isfinite(out_sdr)
        and v_same["cosine_similarity"] > v_diff["cosine_similarity"]
        and len(diar["segments"]) >= 1
        and estimate_clear_int8_bytes(clr_cfg) < 2_500_000
        and estimate_echo_int8_bytes(ech_cfg) < 6_500_000
    )
    return {
        "ok": ok,
        "clear_chunk_equiv_err": float(chunk_err),
        "echo_same_vs_diff_cos": round(v_same["cosine_similarity"] - v_diff["cosine_similarity"], 4),
    }


def run(
    *,
    clear_path: Path | None = None,
    echo_path: Path | None = None,
) -> dict[str, Any]:
    probe = _run_pure_probes()
    clr_tel = _load_json(clear_path, CLEAR_TELEMETRY_FILE)
    ech_tel = _load_json(echo_path, ECHO_TELEMETRY_FILE)

    if clr_tel is None or ech_tel is None:
        out = {
            "axis": AXIS_ID,
            "name": AXIS_NAME,
            "title": AXIS_TITLE,
            "status": "pending_colab_telemetry",
            "metrics": {
                "probe": probe,
                "clear_present": clr_tel is not None,
                "echo_present": ech_tel is not None,
            },
            "gates": {
                "unit_probes_ok": bool(probe["ok"]),
                "clear_telemetry_present": clr_tel is not None,
                "echo_telemetry_present": ech_tel is not None,
                "strict_json_finite": True,
            },
        }
        assert _all_finite(out)
        return out

    cm = clr_tel.get("metrics", {})
    ce = clr_tel.get("onnx_export", {})
    cg = clr_tel.get("clear_v1_gates", {})
    em = ech_tel.get("metrics", {})
    ee = ech_tel.get("onnx_export", {})
    eg = ech_tel.get("echo_v1_gates", {})

    metrics: dict[str, Any] = {
        "clear_live": not bool(clr_tel.get("dry_run", True)),
        "clear_size_mb": float(ce.get("size_mb", 0.0)),
        "clear_mean_si_sdr_gain_db": float(cm.get("mean_si_sdr_gain_db", 0.0)),
        "clear_ear_0db_cer_reduction_pp": float(cm.get("ear_0db_cer_reduction_pp", 0.0)),
        "clear_cpu_1t_rtf": float(cm.get("cpu_1t_rtf", 0.0)),
        "echo_live": not bool(ech_tel.get("dry_run", True)),
        "echo_size_mb": float(ee.get("size_mb", 0.0)),
        "echo_eer_pct": float(em.get("eer_pct", 100.0)),
        "echo_eer_64d_pct": float(em.get("eer_64d_pct", 100.0)),
        "echo_auroc": float(em.get("auroc", 0.0)),
        "echo_two_speaker_der_pct": float(em.get("two_speaker_der_pct", 100.0)),
        "probe": probe,
    }
    gates: dict[str, bool] = {
        "unit_probes_ok": bool(probe["ok"]),
        "clear_not_dry_run": not bool(clr_tel.get("dry_run", True)),
        "echo_not_dry_run": not bool(ech_tel.get("dry_run", True)),
        "clear_all_gates_passed": bool(cg.get("all_passed", False)),
        "echo_all_gates_passed": bool(eg.get("all_passed", False)),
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
