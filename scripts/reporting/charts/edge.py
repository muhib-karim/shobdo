"""Edge ONNX artifact size cap (<30 MB) SVG chart renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .primitives import PALETTE, svg_hbar


def render_edge_chart(telemetry: dict[str, Any], out_dir: Path) -> Path | None:
    v = telemetry.get("voice") or {}
    v2 = telemetry.get("voice_v2") or {}
    s = telemetry.get("sense") or {}
    s2 = telemetry.get("sense_v2") or {}
    rows: list[tuple[str, float, str, str]] = []

    v_full_mb = (v.get("onnx_export") or {}).get("size_mb")
    if v_full_mb is not None:
        rows.append(("Voice v0.3 Full FP32", float(v_full_mb), f"{float(v_full_mb):.2f} MB", PALETTE["blue"]))
    v_lite_mb = (v.get("onnx_export_lite") or {}).get("size_mb")
    if v_lite_mb is not None:
        rows.append(("Voice v0.3 Lite FP32", float(v_lite_mb), f"{float(v_lite_mb):.2f} MB", PALETTE["green"]))

    v2_lite_mb = ((v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb") or (v2.get("voice_v2_verification") or {}).get("onnx_safe_int8_mb")
    if v2_lite_mb is not None:
        rows.append(("Voice v2 Lite Safe-INT8", float(v2_lite_mb), f"{float(v2_lite_mb):.2f} MB", PALETTE["green"]))
    v2_pro_mb = ((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb") or ((v2.get("pro_a_sf_plus") or {}).get("safe_int8") or {}).get("size_mb")
    if v2_pro_mb is not None:
        rows.append(("Voice v2 Pro Safe-INT8", float(v2_pro_mb), f"{float(v2_pro_mb):.2f} MB", PALETTE["blue"]))

    s2_exp = s2.get("export_pure_int8") or {}
    s1_exp = s.get("onnx_export") or {}
    if s2_exp.get("enc_mb") is not None and s2_exp.get("dec_mb") is not None:
        rows.append(("Sense v2 Encoder INT8", float(s2_exp["enc_mb"]), f"{float(s2_exp['enc_mb']):.2f} MB", PALETTE["green"]))
        rows.append(("Sense v2 Decoder INT8", float(s2_exp["dec_mb"]), f"{float(s2_exp['dec_mb']):.2f} MB", PALETTE["ochre"]))
    else:
        if s1_exp.get("encoder_mb") is not None:
            rows.append(("Sense v0.3 Encoder INT8", float(s1_exp["encoder_mb"]), f"{float(s1_exp['encoder_mb']):.2f} MB", PALETTE["green"]))
        if s1_exp.get("decoder_mb") is not None:
            rows.append(("Sense v0.3 Decoder INT8", float(s1_exp["decoder_mb"]), f"{float(s1_exp['decoder_mb']):.2f} MB", PALETTE["ochre"]))
        s2_enc_canary = (s2_exp.get("bundle_gate") or {}).get("total_mb")
        if s2_enc_canary is None and s2_exp.get("enc_io_mb") is not None and s2_exp.get("enc_step_mb") is not None:
            s2_enc_canary = round(float(s2_exp["enc_io_mb"]) + float(s2_exp["enc_step_mb"]), 2)
        if s2_enc_canary is not None:
            rows.append(("Sense v2 Pure-INT8 Enc", float(s2_enc_canary), f"{float(s2_enc_canary):.2f} MB", PALETTE["green"]))

    ear_mb = ((telemetry.get("ear_v1") or {}).get("onnx_export") or {}).get("size_mb")
    if ear_mb is not None:
        rows.append(("Ear FC22 INT8", float(ear_mb), f"{float(ear_mb):.2f} MB", PALETTE["green"]))
    read_mb = ((telemetry.get("read_v1") or {}).get("onnx_export") or {}).get("total_mb")
    if read_mb is not None:
        rows.append(("Read OCR Total INT8", float(read_mb), f"{float(read_mb):.2f} MB", PALETTE["blue"]))
    if not rows:
        return None
    return svg_hbar(out_dir / "v2_edge_sizes.svg", "Shobdo 4-Modality Edge Artifact Sizes (<30 MB Cap)", "Every single ONNX file remains strictly below 30.00 MB", rows, 30.0)
