"""Axis 15: Causal Speech Enhancement (Clear v1.0) & Speaker Verification / Diarization (Echo v1.0)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from shobdo_clear import ClearConfig, ClearONNX, compute_si_sdr_db, estimate_clear_int8_bytes
from shobdo_echo import EchoConfig, EchoONNX, estimate_echo_int8_bytes
from .axes._common import all_finite as _all_finite, load_json_or_telemetry, strict_json_finite

REPO_ROOT = Path(__file__).resolve().parents[1]
AXIS_ID, AXIS_NAME, AXIS_TITLE = 15, "clear_enhance_and_echo_speaker", "Causal Speech Enhancement (Clear v1.0) & Speaker Verification/Diarization (Echo v1.0)"
CLEAR_TELEMETRY_FILE, ECHO_TELEMETRY_FILE = "clear_v1.json", "echo_v1.json"


def _run_pure_probes() -> dict[str, Any]:
    clr_cfg, ech_cfg = ClearConfig(), EchoConfig()
    clr, ech = ClearONNX(fallback_mode=True, config=clr_cfg), EchoONNX(fallback_mode=True, config=ech_cfg)
    sig = [0.40 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(4800)]
    noisy = [sig[i] + (0.15 if (i % 7 == 0) else -0.05) for i in range(4800)]
    enh = clr.enhance_pcm(noisy, sample_rate=16000)
    clr.reset_state()
    ch = clr.enhance_chunk(noisy[:2400]) + clr.enhance_chunk(noisy[2400:])
    chunk_err = max(abs(a - b) for a, b in zip(enh, ch))
    spk_a = [(0.5 + 0.3 * math.sin(2.0 * math.pi * 3.0 * i / 16000.0)) * math.sin(2.0 * math.pi * 140.0 * i / 16000.0) for i in range(6400)]
    spk_b = [(0.5 + 0.3 * math.sin(2.0 * math.pi * 4.0 * i / 16000.0)) * math.sin(2.0 * math.pi * 520.0 * i / 16000.0) for i in range(6400)]
    v_same, v_diff, diar = ech.verify(spk_a, spk_a, dim=192), ech.verify(spk_a, spk_b, dim=192), ech.diarize_audio(spk_a + spk_b, sample_rate=16000)
    ok = (len(enh) == len(noisy) and chunk_err < 1e-6 and math.isfinite(compute_si_sdr_db(sig, noisy)) and math.isfinite(compute_si_sdr_db(sig, enh))
          and v_same["cosine_similarity"] > v_diff["cosine_similarity"] and len(diar["segments"]) >= 1
          and estimate_clear_int8_bytes(clr_cfg) < 2_500_000 and estimate_echo_int8_bytes(ech_cfg) < 6_500_000)
    return {"ok": ok, "clear_chunk_equiv_err": float(chunk_err), "echo_same_vs_diff_cos": round(v_same["cosine_similarity"] - v_diff["cosine_similarity"], 4)}


def run(*, clear_path: Path | None = None, echo_path: Path | None = None) -> dict[str, Any]:
    probe = _run_pure_probes()
    clr_tel, ech_tel = load_json_or_telemetry(clear_path, CLEAR_TELEMETRY_FILE, repo_root=REPO_ROOT), load_json_or_telemetry(echo_path, ECHO_TELEMETRY_FILE, repo_root=REPO_ROOT)
    if clr_tel is None or ech_tel is None:
        out = {"axis": AXIS_ID, "name": AXIS_NAME, "title": AXIS_TITLE, "status": "pending_colab_telemetry",
               "metrics": {"probe": probe, "clear_present": clr_tel is not None, "echo_present": ech_tel is not None},
               "gates": {"unit_probes_ok": bool(probe["ok"]), "clear_telemetry_present": clr_tel is not None, "echo_telemetry_present": ech_tel is not None, "strict_json_finite": True}}
        assert _all_finite(out)
        return out
    cm, ce, cg = clr_tel.get("metrics", {}), clr_tel.get("onnx_export", {}), clr_tel.get("clear_v1_gates", {})
    em, ee, eg = ech_tel.get("metrics", {}), ech_tel.get("onnx_export", {}), ech_tel.get("echo_v1_gates", {})
    metrics = {"clear_live": not bool(clr_tel.get("dry_run", True)), "clear_size_mb": float(ce.get("size_mb", 0.0)),
               "clear_mean_si_sdr_gain_db": float(cm.get("mean_si_sdr_gain_db", 0.0)), "clear_ear_0db_cer_reduction_pp": float(cm.get("ear_0db_cer_reduction_pp", 0.0)),
               "clear_cpu_1t_rtf": float(cm.get("cpu_1t_rtf", 0.0)), "echo_live": not bool(ech_tel.get("dry_run", True)), "echo_size_mb": float(ee.get("size_mb", 0.0)),
               "echo_eer_pct": float(em.get("eer_pct", 100.0)), "echo_eer_64d_pct": float(em.get("eer_64d_pct", 100.0)),
               "echo_auroc": float(em.get("auroc", 0.0)), "echo_two_speaker_der_pct": float(em.get("two_speaker_der_pct", 100.0)), "probe": probe}
    gates = {"unit_probes_ok": bool(probe["ok"]), "clear_not_dry_run": not bool(clr_tel.get("dry_run", True)), "echo_not_dry_run": not bool(ech_tel.get("dry_run", True)),
             "clear_all_gates_passed": bool(cg.get("all_passed", False)), "echo_all_gates_passed": bool(eg.get("all_passed", False)), "strict_json_finite": strict_json_finite({"metrics": metrics})}
    return {"axis": AXIS_ID, "name": AXIS_NAME, "title": AXIS_TITLE, "status": "ok" if all(gates.values()) else "failed", "metrics": metrics, "gates": gates}
