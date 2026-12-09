"""Markdown summary renderer for v1.0 multi-modality telemetry (zero fabricated numbers)."""

from __future__ import annotations

from typing import Any


def _format_sense_pure_int8(ex: dict[str, Any]) -> str:
    tot = ex.get("total_mb")
    if tot is None:
        tot = (ex.get("bundle_gate") or {}).get("total_mb")
    if ex.get("enc_mb") is not None and ex.get("dec_mb") is not None:
        tot_s = f" (`{tot} MB` total)" if tot is not None else ""
        return f"Pure-INT8 `{ex['enc_mb']} + {ex['dec_mb']} MB`{tot_s}"
    if ex.get("enc_io_mb") is not None and ex.get("enc_step_mb") is not None:
        tot_s = f" (`{tot} MB` total)" if tot is not None else ""
        return f"enc `{ex['enc_io_mb']} + {ex['enc_step_mb']} MB`{tot_s}"
    if tot is not None:
        return f"Pure-INT8 `{tot} MB`"
    return "Pure-INT8 `pending`"


def render_v2_telemetry_markdown(telemetry: dict[str, Any]) -> str:
    lines = ["## Shobdo v1.0 Multi-Modality Telemetry Summary", ""]
    v2 = telemetry.get("voice_v2") or {}
    s2 = telemetry.get("sense_v2") or {}
    ear = telemetry.get("ear_v1") or {}
    read = telemetry.get("read_v1") or {}
    wc = telemetry.get("wave_c") or {}
    if not any((v2, s2, ear, read, wc)):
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
        lines.append(f"| Sense v2 | Loop-2 Region ID `{s2.get('loop2_region_id_acc_pct', 'n/a')}%`, {_format_sense_pure_int8(ex)} | `{s2.get('gpu', 'n/a')}` |")
    if ear:
        ex = ear.get("onnx_export") or {}
        lines.append(f"| Ear FC22 | Selective INT8 `{ex.get('size_mb', 'n/a')} MB`, `1T RTF {ear.get('cpu_1t_rtf', 'n/a')}` (`{ear.get('cpu_1t_chunk_320ms_latency_ms', 'n/a')} ms`/chunk) | `{ear.get('gpu', 'n/a')}` |")
    if read:
        ex = read.get("onnx_export") or {}
        lines.append(f"| Read OCR | Total INT8 `{ex.get('total_mb', 'n/a')} MB`, 10-line page `{read.get('cpu_1t_page_10lines_total_ms', 'n/a')} ms` | `{read.get('gpu', 'n/a')}` |")
    if wc:
        ram_b4 = wc.get("rambler_zero_shot_beam4") or wc.get("rambler_zero_shot_greedy") or {}
        if ram_b4:
            lines.append(f"| Wave C Eval | Rambler zero-shot WER `{ram_b4.get('before_wer_pct', 'n/a')}% -> {ram_b4.get('after_wer_pct', 'n/a')}%` | `CPU / T4` |")
    return "\n".join(lines) + "\n"
