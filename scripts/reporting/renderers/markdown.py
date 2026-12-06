"""Markdown summary renderer for v1.0 multi-modality telemetry (zero fabricated numbers)."""

from __future__ import annotations

from typing import Any


def render_v2_telemetry_markdown(telemetry: dict[str, Any]) -> str:
    lines = ["## Shobdo v1.0 Multi-Modality Telemetry Summary", ""]
    v2 = telemetry.get("voice_v2") or {}
    s2 = telemetry.get("sense_v2") or {}
    ear = telemetry.get("ear_v1") or {}
    read = telemetry.get("read_v1") or {}
    if not any((v2, s2, ear, read)):
        lines.append("_Pending live Colab GPU wave telemetry (`results/telemetry/*.json`)._")
        return "\n".join(lines) + "\n"
    lines += [
        "| Family | Key Measured Artifact / Metric | GPU Verified On |",
        "| :--- | :--- | :--- |",
    ]
    if v2:
        vv = v2.get("voice_v2_verification") or {}
        al = v2.get("phonology_v2_alignment_lift") or {}
        lines.append(f"| Voice v2 | Safe-INT8 `{vv.get('onnx_safe_int8_mb', 'n/a')} MB`, `1T RTF {vv.get('cpu_1t_rtf', 'n/a')}x`, align `{al.get('v1_accept_pct', 'n/a')}% -> {al.get('v2_accept_pct', 'n/a')}%` | `{v2.get('gpu', 'n/a')}` |")
    if s2:
        ex = s2.get("export_pure_int8") or {}
        lines.append(f"| Sense v2 | Loop-2 Region ID `{s2.get('loop2_region_id_acc_pct', 'n/a')}%`, enc `{ex.get('enc_io_mb', 'n/a')} + {ex.get('enc_step_mb', 'n/a')} MB` | `{s2.get('gpu', 'n/a')}` |")
    if ear:
        ex = ear.get("onnx_export") or {}
        lines.append(f"| Ear FC22 | Selective INT8 `{ex.get('size_mb', 'n/a')} MB`, `1T RTF {ear.get('cpu_1t_rtf', 'n/a')}` (`{ear.get('cpu_1t_chunk_320ms_latency_ms', 'n/a')} ms`/chunk) | `{ear.get('gpu', 'n/a')}` |")
    if read:
        ex = read.get("onnx_export") or {}
        lines.append(f"| Read OCR | Total INT8 `{ex.get('total_mb', 'n/a')} MB`, 10-line page `{read.get('cpu_1t_page_10lines_total_ms', 'n/a')} ms` | `{read.get('gpu', 'n/a')}` |")
    return "\n".join(lines) + "\n"
