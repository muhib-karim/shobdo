"""Load and merge committed metrics.json, inside_data.json, and live results/telemetry/*.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import TelemetryBundle


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def load_unified_telemetry(repo_root: Path) -> dict[str, Any]:
    metrics = _read_json(repo_root / "web" / "assets" / "metrics.json")
    inside = _read_json(repo_root / "web" / "assets" / "inside_data.json")
    tdir = repo_root / "results" / "telemetry"
    wc = _read_json(tdir / "wave_c_release_eval.json") or (metrics.get("wave_c") or {})
    ram_override = (
        _read_json(tdir / "rambler_eval.json")
        or (wc.get("rambler_zero_shot_beam4") or {})
        or (wc.get("rambler_zero_shot_greedy") or {})
        or _read_json(repo_root / "results" / "rambler_eval.json")
    )
    v2_data = _read_json(tdir / "voice_v2.json") or (metrics.get("voice_v2") or {})
    v2_reeval = _read_json(tdir / "voice_v2_reeval.json")
    if v2_reeval and isinstance(v2_data, dict):
        v2_data = {**v2_data, "untruncated_reeval": v2_reeval}
    bundle = TelemetryBundle(
        voice=metrics.get("voice") or {},
        sense=metrics.get("sense") or {},
        rambler_eval=ram_override or (metrics.get("rambler_eval") or {}),
        voice_v2=v2_data,
        sense_v2=_read_json(tdir / "sense_v2.json") or (metrics.get("sense_v2") or {}),
        ear_v1=_read_json(tdir / "ear_v1.json") or (metrics.get("ear_v1") or {}),
        read_v1=_read_json(tdir / "read_v1.json") or (metrics.get("read_v1") or {}),
        edge_quant=_read_json(tdir / "edge_quant.json") or (metrics.get("edge_quant") or {}),
        inside=inside,
    )
    out = bundle.as_dict()
    if wc:
        out["wave_c"] = wc
    for key, fname in (
        ("chain_calibration", "chain_calibration_v1.json"),
        ("interp_deep", "interp_deep_v1.json"),
        ("statistical_audit", "statistical_audit_v1.json"),
        ("redteam_audit", "redteam_audit_v1.json"),
        ("live_showcase", "live_showcase_v1.json"),
        ("bench_v2", "bench_v2.json"),
        ("sae_interp_v1", "sae_interp_v1.json"),
        ("multimodal_robustness_v1", "multimodal_robustness_v1.json"),
        ("pulse_v1", "pulse_v1.json"),
        ("embed_v1", "embed_v1.json"),
        ("guard_v1", "guard_v1.json"),
        ("clear_v1", "clear_v1.json"),
        ("echo_v1", "echo_v1.json"),
        ("bridge_v1", "bridge_v1.json"),
        ("distill_v1", "distill_v1.json"),
        ("platonic_alignment_v1", "platonic_alignment_v1.json"),
        ("sota_baselines", "sota_baselines_v1.json"),
        ("vibe_v1", "vibe_v1.json"),
        ("rank_v1", "rank_v1.json"),
    ):
        extra = _read_json(tdir / fname)
        if extra:
            out[key] = extra
    out["generated_utc"] = metrics.get("generated_utc", "")
    return out
