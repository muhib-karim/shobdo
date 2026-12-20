"""Artistic, data-driven editorial SVG generators for Shobdo v1.0 / v2.0 / v3.0."""

from __future__ import annotations

from functools import partial
import math
from pathlib import Path
from typing import Any

from .primitives import (
    DARK_THEME, _arrow_h as _p_arrow_h, _circle, _dark_svg_canvas, _diamond, _f0 as _f,
    _glass_panel as _p_glass_panel, _glow_dot as _p_glow_dot, _grad_lin, _grad_rad, _i, _line,
    _log_map, _pill as _p_pill, _polyline_d, _read_json, _read_tsv as _read_autoresearch_tsv,
    _rect, _txt as _p_txt, _x_marker as _p_x_marker, check_chart_outputs, render_chart_bundle,
)

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[3]
ARTISTIC_CHART_NAMES: tuple[str, ...] = (
    "shobdo_v3_bangla_hero.svg", "bangla_alpona_divider.svg", "shobdo_hero_banner.svg",
    "v2_pareto_frontier.svg", "v2_autoresearch_trajectory.svg", "v2_multimodal_pipeline.svg",
    "v2_dialect_map_and_modes.svg", "v2_mechanistic_xray.svg",
)
THEME: dict[str, str] = {**DARK_THEME, "bg1": "#0F172A", "bg2": "#132238", "card": "#0D1629", "surface": "#111C33", "border": "#23324D", "border_hi": "#33476B", "grid": "#1E2D47", "violet": "#A78BFA", "violet_deep": "#8B5CF6", "cyan": "#22D3EE", "slate": "#94A3B8"}
FONT_SANS = "'Plus Jakarta Sans', 'Inter', 'Noto Sans Bengali', 'Kohinoor Bangla', 'Nirmala UI', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_BENGALI = "'Noto Serif Bengali', 'Noto Sans Bengali', 'Hind Siliguri', 'Kohinoor Bangla', 'Bangla Sangam MN', 'Nirmala UI', Georgia, serif"
FONT_BENGALI_UI = "'Noto Sans Bengali', 'Plus Jakarta Sans', 'Inter', 'Kohinoor Bangla', 'Nirmala UI', sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace"
_PUBLISHED_BANGLAT5_VASHANTOR_CER = {"Chittagong": 20.4, "Noakhali": 18.6, "Sylhet": 17.2, "Barishal": 15.0, "Mymensingh": 8.2}

_txt = partial(_p_txt, size=12.0, fill=THEME["ink"], family=FONT_SANS)
_glass_panel = partial(_p_glass_panel, fill=THEME["card"], border=THEME["border"], fill_opacity=0.90)
_glow_dot = partial(_p_glow_dot, ring_fill=THEME["bg0"])
_x_marker = partial(_p_x_marker, card_fill=THEME["card"])


def _pill(x: float, y: float, w: float, h: float, text: str, *, fg: str, bg: str, border: str, size: float = 10.5, weight: int = 700, mono: bool = True, bg_opacity: float = 0.22, solid_bg: str | None = None) -> list[str]:
    return _p_pill(x, y, w, h, text, fg=fg, bg=bg, border=border, size=size, weight=weight, mono=mono, family=FONT_MONO if mono else FONT_SANS, bg_opacity=bg_opacity, solid_bg=solid_bg)


def _load_v3_banner_stats(repo_root: Path) -> dict[str, Any]:
    v3_rows = _read_autoresearch_tsv(repo_root / "autoresearch" / "v3_results.tsv")

    def _opt_float(raw: Any) -> float | None:
        if raw is None or isinstance(raw, bool):
            return None
        try:
            fv = float(str(raw).strip())
            return fv if math.isfinite(fv) else None
        except (TypeError, ValueError):
            return None

    def _parse_sec(row: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for part in str(row.get("secondary_summary") or "").split(";"):
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            fv = _opt_float(v)
            if fv is not None:
                out[k.strip()] = fv
        return out

    def _row_score(row: dict[str, Any]) -> float | None:
        return _opt_float(row.get("primary_val"))

    def _step_int(row: dict[str, Any], default: int) -> int:
        raw = str(row.get("step_or_epoch") or "").strip()
        if raw.startswith("step_") and raw[5:].isdigit():
            return int(raw[5:])
        return default

    def _w4_wer(metrics: dict[str, Any]) -> float | None:
        if not isinstance(metrics, dict):
            return None
        w_sum = 0.0
        v_sum = 0.0
        for sk, wt in (
            ("fleurs_bn_test", 0.35),
            ("subakko_bd_test", 0.35),
            ("subakko_noisy_5db", 0.15),
            ("ben10_dialect_test", 0.15),
        ):
            ent = metrics.get(sk)
            wv = _opt_float(ent.get("wer_pct") if isinstance(ent, dict) else None)
            if wv is not None:
                w_sum += wt
                v_sum += wt * wv
        return round(v_sum / w_sum, 2) if w_sum > 0.0 else None

    def _w5_wer(metrics: dict[str, Any]) -> float | None:
        if not isinstance(metrics, dict):
            return None
        w_sum = 0.0
        v_sum = 0.0
        for sk, wt in (
            ("subakko_bd_test", 0.35),
            ("fleurs_bn_test", 0.25),
            ("subakko_noisy_5db", 0.15),
            ("commonvoice_bn_test", 0.15),
            ("ben10_dialect_test", 0.10),
        ):
            ent = metrics.get(sk)
            wv = _opt_float(ent.get("wer_pct") if isinstance(ent, dict) else None)
            if wv is not None:
                w_sum += wt
                v_sum += wt * wv
        return round(v_sum / w_sum, 2) if w_sum > 0.0 else None

    def _pick_snap_step(payload: dict[str, Any], target_step: int) -> dict[str, Any]:
        for item in payload.get("history") or []:
            if isinstance(item, dict) and int(_opt_float(item.get("step")) or -1) == target_step:
                m = item.get("metrics")
                if isinstance(m, dict):
                    return m
        latest = payload.get("latest")
        return latest["metrics"] if isinstance(latest, dict) and isinstance(latest.get("metrics"), dict) else {}

    def _pick_best_snap_entry(payload: dict[str, Any], default_step: int) -> tuple[int, dict[str, Any]]:
        candidates: list[dict[str, Any]] = [c for c in (payload.get("history") or []) if isinstance(c, dict)]
        latest = payload.get("latest")
        if isinstance(latest, dict):
            candidates.append(latest)
        positive: list[dict[str, Any]] = []
        fallback: list[dict[str, Any]] = []
        for cand in candidates:
            step_val = _opt_float(cand.get("step"))
            if step_val is not None and step_val <= 0:
                fallback.append(cand)
            else:
                positive.append(cand)
        pool = positive if positive else fallback
        best_sc: float | None = None
        best_step = default_step
        best_metrics: dict[str, Any] = {}
        for cand in pool:
            m = cand.get("metrics")
            if not isinstance(m, dict):
                continue
            sc = _w4_wer(m)
            if sc is None:
                continue
            if best_sc is None or sc < best_sc:
                best_sc = sc
                step_val = _opt_float(cand.get("step"))
                best_step = int(step_val) if step_val is not None else default_step
                best_metrics = m
        if best_metrics:
            return best_step, best_metrics
        lat_obj = latest if isinstance(latest, dict) else {}
        lat_step = _opt_float(lat_obj.get("step"))
        lat_m = lat_obj.get("metrics") if isinstance(lat_obj.get("metrics"), dict) else {}
        return (int(lat_step) if lat_step is not None else default_step), lat_m

    def _split_num(metrics: dict[str, Any], split_key: str, field: str, fallback: float) -> float:
        ent = metrics.get(split_key)
        val = _opt_float(ent.get(field) if isinstance(ent, dict) else None)
        return float(val) if val is not None else fallback

    snap = _read_json(repo_root / "results" / "telemetry" / "v35_snapshot.json")
    snap_files = snap.get("files") if isinstance(snap.get("files"), dict) else {}

    def _snap_file(rel: str) -> dict[str, Any]:
        obj = snap_files.get(rel)
        return obj if isinstance(obj, dict) else {}

    # Strictly filter by primary_metric to exclude export_artifacts rows (primary_val = 5)
    asr_tracks = {
        "asr_flagship",
        "asr_dialects",
        "asr_full",
        "asr_largev3",
        "asr_medium",
        "asr_w2vbert",
        "asr_qwen3",
        "asr_soup",
        "asr_ensemble",
    }
    asr_keeps = [
        r for r in v3_rows
        if r.get("track") in asr_tracks
        and r.get("status") == "KEEP"
        and r.get("primary_metric") == "asr_composite_wer_pct"
        and _row_score(r) is not None
    ]
    best_asr = min(asr_keeps, key=lambda r: float(_row_score(r))) if asr_keeps else {}
    base_asr = next(
        (r for r in v3_rows if r.get("track") == "asr_flagship" and r.get("status") == "BASELINE" and r.get("primary_metric") == "asr_composite_wer_pct"),
        {},
    )
    m_asr = _parse_sec(best_asr)
    m_asr_base = _parse_sec(base_asr)

    flag_snap = _snap_file("v3-asr-root-v6-m1-m2-m1/eval_metrics.json")
    flag_step, flag_m = _pick_best_snap_entry(flag_snap, 2400) if flag_snap else (2400, {})
    fleurs_keeps = [kv["fleurs"] for r in asr_keeps for kv in (_parse_sec(r),) if "fleurs" in kv]
    asr_subak_wer = _split_num(flag_m, "subakko_bd_test", "wer_pct", float(m_asr.get("subak", 21.76)))
    asr_subak_cer = _split_num(flag_m, "subakko_bd_test", "cer_pct", float(m_asr.get("subak_cer", 6.18)))
    asr_subak_base = float(m_asr_base.get("subak", 95.45))
    asr_fleurs_wer = _split_num(flag_m, "fleurs_bn_test", "wer_pct", float(m_asr.get("fleurs", 24.54)))
    asr_fleurs_cer = _split_num(flag_m, "fleurs_bn_test", "cer_pct", 7.63)
    asr_best_fleurs = min([*fleurs_keeps, asr_fleurs_wer]) if fleurs_keeps else asr_fleurs_wer
    asr_noisy_wer = _split_num(flag_m, "subakko_noisy_5db", "wer_pct", float(m_asr.get("noisy", 37.23)))
    asr_cv_wer = _split_num(flag_m, "commonvoice_bn_test", "wer_pct", float(m_asr.get("cv", 31.84)))
    asr_ben10_wer = _split_num(flag_m, "ben10_dialect_test", "wer_pct", float(m_asr.get("ben10", 73.31)))
    asr_ben10_cer = _split_num(flag_m, "ben10_dialect_test", "cer_pct", 43.78)
    asr_w4_wer = _w4_wer(flag_m) if flag_m else float(_row_score(best_asr) or 32.79)
    asr_w5_wer = _w5_wer(flag_m) if flag_m else 31.44

    mob_keeps = [
        r for r in v3_rows
        if r.get("track") == "asr_mobile"
        and r.get("status") == "KEEP"
        and r.get("primary_metric") == "mobile_composite_wer_pct"
        and _row_score(r) is not None
    ]
    best_mob = min(mob_keeps, key=lambda r: float(_row_score(r))) if mob_keeps else {}
    base_mob = next(
        (r for r in v3_rows if r.get("track") == "asr_mobile" and r.get("status") == "BASELINE" and r.get("primary_metric") == "mobile_composite_wer_pct"),
        {},
    )
    m_mob = _parse_sec(best_mob)

    mob_snap = _snap_file("asr_mobile/eval_metrics.json")
    mob_step, mob_m = _pick_best_snap_entry(mob_snap, _step_int(best_mob, 7750)) if mob_snap else (_step_int(best_mob, 7750), {})
    mob_subak_wer = _split_num(mob_m, "subakko_bd_test", "wer_pct", float(m_mob.get("subak", 16.66)))
    mob_subak_cer = _split_num(mob_m, "subakko_bd_test", "cer_pct", float(m_mob.get("subak_cer", 5.14)))
    mob_fleurs_wer = _split_num(mob_m, "fleurs_bn_test", "wer_pct", float(m_mob.get("fleurs", 21.19)))
    mob_fleurs_cer = _split_num(mob_m, "fleurs_bn_test", "cer_pct", 6.54)
    mob_noisy_wer = _split_num(mob_m, "subakko_noisy_5db", "wer_pct", float(m_mob.get("noisy", 33.50)))
    mob_cv_wer = _split_num(mob_m, "commonvoice_bn_test", "wer_pct", float(m_mob.get("cv", 28.60)))
    mob_ben10_wer = _split_num(mob_m, "ben10_dialect_test", "wer_pct", float(m_mob.get("ben10", 72.77)))
    mob_w4_wer = _w4_wer(mob_m) if mob_m else 29.19
    mob_w5_wer = _w5_wer(mob_m) if mob_m else 27.72
    mob_best_sc = _row_score(best_mob)
    mob_base_sc = _row_score(base_mob)
    mob_comp_wer = mob_best_sc if mob_best_sc is not None else round((mob_fleurs_wer + mob_subak_wer) / 2.0, 2)
    mob_comp_base = mob_base_sc if mob_base_sc is not None else 122.00

    # Additional architectures and SOTA deltas strictly from v35_snapshot.json
    w2v_snap = _snap_file("v3-w2vbert-01-m3/eval_metrics.json")
    w2v_step, w2v_m = _pick_best_snap_entry(w2v_snap, 1174) if w2v_snap else (1174, {})

    qwen_snap = _snap_file("asr_qwen17b/eval_metrics.json")
    qwen_step, qwen_m = _pick_best_snap_entry(qwen_snap, 250) if qwen_snap else (250, {})

    ens_snap = _snap_file("asr_ensemble/eval_metrics.json")
    _ens_step, ens_m = _pick_best_snap_entry(ens_snap, 1) if ens_snap else (1, {})

    sota_asr = (_snap_file("v3-sota-bench-02/eval_metrics.json").get("asr")) or {}
    tug_m = ((sota_asr.get("bengaliAI/tugstugi_bengaliai-asr_whisper-medium") or {}).get("metrics")) or {}
    ban_m = ((sota_asr.get("bangla-speech-processing/BanglaASR") or {}).get("metrics")) or {}
    wlv3_m = ((sota_asr.get("openai/whisper-large-v3") or {}).get("metrics")) or {}
    tug_w4 = _w4_wer(tug_m) if tug_m else 29.28
    tug_w5 = _w5_wer(tug_m) if tug_m else 25.17
    ban_w4 = _w4_wer(ban_m) if ban_m else 50.45
    ban_w5 = _w5_wer(ban_m) if ban_m else 42.88
    wlv3_w4 = _w4_wer(wlv3_m) if wlv3_m else 89.88
    wlv3_w5 = _w5_wer(wlv3_m) if wlv3_m else 95.92

    kenlm_snap = _snap_file("asr_kenlm/eval_metrics.json")
    kenlm_lines = int(_opt_float(kenlm_snap.get("lines_used")) or 6000000)
    kenlm_vocab = int(_opt_float(kenlm_snap.get("vocab_size")) or 180000)
    kenlm_mb = float(_opt_float(kenlm_snap.get("klm_mb")) or 153.95)
    corpus_snap = _snap_file("asr_corpus/eval_metrics.json")
    corpus_hours = float(_opt_float(corpus_snap.get("total_hours")) or 575.01)
    corpus_utts = int(_opt_float(corpus_snap.get("total_utts")) or 259351)

    tts_keeps = [
        r for r in v3_rows
        if r.get("track") == "tts"
        and r.get("status") == "KEEP"
        and r.get("primary_metric") == "tts_mean_cer_pct"
        and _row_score(r) is not None
    ]
    best_tts = min(tts_keeps, key=lambda r: float(_row_score(r))) if tts_keeps else {}
    base_tts = next(
        (r for r in v3_rows if r.get("track") == "tts" and r.get("status") == "BASELINE" and r.get("primary_metric") == "tts_mean_cer_pct"),
        {},
    )
    m_tts = _parse_sec(best_tts)
    m_tts_base = _parse_sec(base_tts)
    tts_snap = _snap_file("tts/eval_metrics.json")
    tts_best_hist = next(
        (h for h in (tts_snap.get("history") or []) if isinstance(h, dict) and h.get("sample_tag")),
        {},
    )
    tts_hm = tts_best_hist.get("metrics") if isinstance(tts_best_hist.get("metrics"), dict) else {}
    tts_shobdo_cer = float(_opt_float(tts_snap.get("best_shobdo_asr_cer_pct")) or _opt_float(tts_hm.get("shobdo_asr_cer_pct")) or m_tts.get("shobdo_cer", 18.14))
    tts_shobdo_wer = float(m_tts.get("shobdo_wer", 34.12))
    tts_whisper_cer = float(_opt_float(tts_hm.get("roundtrip_cer_pct")) or m_tts.get("whisper_cer", 35.67))
    tts_base_cer = float(m_tts_base.get("shobdo_cer", 39.59))
    tts_base_wer = float(m_tts_base.get("shobdo_wer", 71.76))
    tts_tag = str(tts_best_hist.get("sample_tag") or best_tts.get("step_or_epoch") or "e2_s750")

    doc_keeps = [
        r for r in v3_rows
        if r.get("track") == "doc_v3"
        and r.get("status") == "KEEP"
        and r.get("primary_metric") == "doc_composite_score"
        and _row_score(r) is not None
    ]
    best_doc = max(doc_keeps, key=lambda r: float(_row_score(r))) if doc_keeps else {}
    m_doc = _parse_sec(best_doc)
    doc_snap = _snap_file("doc_v4_htrd/eval_metrics.json") or _snap_file("doc/eval_metrics.json")
    doc_lat = doc_snap.get("latest") if isinstance(doc_snap.get("latest"), dict) else {}
    doc_lm = doc_lat.get("metrics") if isinstance(doc_lat.get("metrics"), dict) else {}
    doc_rx_m = doc_lm.get("bd_prescription_test") if isinstance(doc_lm.get("bd_prescription_test"), dict) else {}
    doc_po_m = doc_lm.get("porcha_table_test") if isinstance(doc_lm.get("porcha_table_test"), dict) else {}
    doc_ht_m = doc_lm.get("bn_htrd_real_test") if isinstance(doc_lm.get("bn_htrd_real_test"), dict) else {}
    doc_rx_json = float(_opt_float(doc_rx_m.get("json_valid_pct")) or m_doc.get("rx_json", 100.0))
    doc_rx_brand = float(_opt_float(doc_rx_m.get("brand_f1")) or m_doc.get("rx_brand", 0.9889))
    doc_rx_dos = float(_opt_float(doc_rx_m.get("dosage_f1")) or m_doc.get("rx_dos", 1.0))
    doc_porcha_cer = float(_opt_float(doc_po_m.get("cer_pct")) or m_doc.get("porcha_cer", 0.25))
    doc_porcha_f1 = float(_opt_float(doc_po_m.get("cell_f1")) or m_doc.get("porcha_f1", 0.9453))
    doc_htrd_cer = float(_opt_float(doc_ht_m.get("cer_pct")) or m_doc.get("htrd_cer", 69.02))
    doc_step = int(_opt_float(doc_lat.get("step")) or _step_int(best_doc, 300))

    prov = _read_json(repo_root / "data" / "provenance_registry.json")
    clean_sources = len(prov.get("entries") or []) or 54
    try:
        from shobdo_v3.pharma_bd import BD_MEDICINES
        dgda_meds = len(BD_MEDICINES) or 334
    except Exception:
        dgda_meds = 334

    return {
        "asr_step": flag_step,
        "asr_subak_wer": asr_subak_wer,
        "asr_subak_cer": asr_subak_cer,
        "asr_subak_base": asr_subak_base,
        "asr_subak_delta": asr_subak_wer - asr_subak_base,
        "asr_fleurs_wer": asr_fleurs_wer,
        "asr_fleurs_cer": asr_fleurs_cer,
        "asr_best_fleurs": asr_best_fleurs,
        "asr_noisy_wer": asr_noisy_wer,
        "asr_cv_wer": asr_cv_wer,
        "asr_ben10_wer": asr_ben10_wer,
        "asr_ben10_cer": asr_ben10_cer,
        "asr_w4_wer": float(asr_w4_wer if asr_w4_wer is not None else 32.79),
        "asr_w5_wer": float(asr_w5_wer if asr_w5_wer is not None else 31.44),
        "mob_step": mob_step,
        "mob_comp_wer": mob_comp_wer,
        "mob_comp_base": mob_comp_base,
        "mob_comp_delta": mob_comp_wer - mob_comp_base,
        "mob_subak_wer": mob_subak_wer,
        "mob_subak_cer": mob_subak_cer,
        "mob_fleurs_wer": mob_fleurs_wer,
        "mob_fleurs_cer": mob_fleurs_cer,
        "mob_noisy_wer": mob_noisy_wer,
        "mob_cv_wer": mob_cv_wer,
        "mob_ben10_wer": mob_ben10_wer,
        "mob_w4_wer": float(mob_w4_wer if mob_w4_wer is not None else 29.19),
        "mob_w5_wer": float(mob_w5_wer if mob_w5_wer is not None else 27.72),
        "w2v_step": w2v_step,
        "w2v_fleurs_wer": _split_num(w2v_m, "fleurs_bn_test", "wer_pct", 30.06),
        "w2v_subak_wer": _split_num(w2v_m, "subakko_bd_test", "wer_pct", 34.32),
        "w2v_noisy_wer": _split_num(w2v_m, "subakko_noisy_5db", "wer_pct", 45.56),
        "w2v_cv_wer": _split_num(w2v_m, "commonvoice_bn_test", "wer_pct", 33.92),
        "w2v_ben10_wer": _split_num(w2v_m, "ben10_dialect_test", "wer_pct", 83.40),
        "w2v_ben10_cer": _split_num(w2v_m, "ben10_dialect_test", "cer_pct", 41.25),
        "w2v_w4_wer": float(_w4_wer(w2v_m) or 41.88),
        "w2v_w5_wer": float(_w5_wer(w2v_m) or 39.17),
        "qwen_step": qwen_step,
        "qwen_fleurs_wer": _split_num(qwen_m, "fleurs_bn_test", "wer_pct", 31.70),
        "qwen_subak_wer": _split_num(qwen_m, "subakko_bd_test", "wer_pct", 35.55),
        "qwen_noisy_wer": _split_num(qwen_m, "subakko_noisy_5db", "wer_pct", 59.58),
        "qwen_cv_wer": _split_num(qwen_m, "commonvoice_bn_test", "wer_pct", 35.59),
        "qwen_ben10_wer": _split_num(qwen_m, "ben10_dialect_test", "wer_pct", 92.26),
        "qwen_w4_wer": float(_w4_wer(qwen_m) or 46.31),
        "qwen_w5_wer": float(_w5_wer(qwen_m) or 43.87),
        "ens_fleurs_wer": _split_num(ens_m, "fleurs_bn_test", "wer_pct", 28.31),
        "ens_subak_wer": _split_num(ens_m, "subakko_bd_test", "wer_pct", 26.85),
        "ens_noisy_wer": _split_num(ens_m, "subakko_noisy_5db", "wer_pct", 42.19),
        "ens_cv_wer": _split_num(ens_m, "commonvoice_bn_test", "wer_pct", 35.28),
        "ens_ben10_wer": _split_num(ens_m, "ben10_dialect_test", "wer_pct", 73.08),
        "ens_w4_wer": float(_w4_wer(ens_m) or 36.60),
        "ens_w5_wer": float(_w5_wer(ens_m) or 35.40),
        "sota_tug_subak": _split_num(tug_m, "subakko_bd_test", "wer_pct", 20.94),
        "sota_tug_fleurs": _split_num(tug_m, "fleurs_bn_test", "wer_pct", 16.04),
        "sota_tug_noisy": _split_num(tug_m, "subakko_noisy_5db", "wer_pct", 28.77),
        "sota_tug_cv": _split_num(tug_m, "commonvoice_bn_test", "wer_pct", 10.02),
        "sota_tug_ben10": _split_num(tug_m, "ben10_dialect_test", "wer_pct", 80.13),
        "sota_tug_w4": float(tug_w4 if tug_w4 is not None else 29.28),
        "sota_tug_w5": float(tug_w5 if tug_w5 is not None else 25.17),
        "sota_ban_subak": _split_num(ban_m, "subakko_bd_test", "wer_pct", 44.15),
        "sota_ban_fleurs": _split_num(ban_m, "fleurs_bn_test", "wer_pct", 31.70),
        "sota_ban_noisy": _split_num(ban_m, "subakko_noisy_5db", "wer_pct", 65.36),
        "sota_ban_cv": _split_num(ban_m, "commonvoice_bn_test", "wer_pct", 1.98),
        "sota_ban_ben10": _split_num(ban_m, "ben10_dialect_test", "wer_pct", 94.00),
        "sota_ban_w4": float(ban_w4 if ban_w4 is not None else 50.45),
        "sota_ban_w5": float(ban_w5 if ban_w5 is not None else 42.88),
        "sota_wlv3_subak": _split_num(wlv3_m, "subakko_bd_test", "wer_pct", 85.21),
        "sota_wlv3_fleurs": _split_num(wlv3_m, "fleurs_bn_test", "wer_pct", 82.26),
        "sota_wlv3_noisy": _split_num(wlv3_m, "subakko_noisy_5db", "wer_pct", 102.69),
        "sota_wlv3_cv": _split_num(wlv3_m, "commonvoice_bn_test", "wer_pct", 130.38),
        "sota_wlv3_ben10": _split_num(wlv3_m, "ben10_dialect_test", "wer_pct", 105.75),
        "sota_wlv3_w4": float(wlv3_w4 if wlv3_w4 is not None else 89.88),
        "sota_wlv3_w5": float(wlv3_w5 if wlv3_w5 is not None else 95.92),
        "kenlm_lines": kenlm_lines,
        "kenlm_vocab": kenlm_vocab,
        "kenlm_mb": kenlm_mb,
        "corpus_hours": corpus_hours,
        "corpus_utts": corpus_utts,
        "tts_tag": tts_tag,
        "tts_shobdo_cer": tts_shobdo_cer,
        "tts_shobdo_wer": tts_shobdo_wer,
        "tts_whisper_cer": tts_whisper_cer,
        "tts_base_cer": tts_base_cer,
        "tts_base_wer": tts_base_wer,
        "tts_delta_cer": tts_shobdo_cer - tts_base_cer,
        "doc_step": doc_step,
        "doc_rx_json": doc_rx_json,
        "doc_rx_brand": doc_rx_brand,
        "doc_rx_dos": doc_rx_dos,
        "doc_porcha_cer": doc_porcha_cer,
        "doc_porcha_f1": doc_porcha_f1,
        "doc_htrd_cer": doc_htrd_cer,
        "dgda_meds": dgda_meds,
        "clean_sources": clean_sources,
        "v3_ar_runs": len(v3_rows),
    }


def _load_context(telemetry: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    tdir, metrics = repo_root / "results" / "telemetry", _read_json(repo_root / "web" / "assets" / "metrics.json")
    ctx: dict[str, Any] = {k: telemetry.get(k) or _read_json(tdir / fn) or (metrics.get(k) if has_m else None) or {} for k, fn, has_m in (("voice_v2", "voice_v2.json", True), ("sense_v2", "sense_v2.json", True), ("ear_v1", "ear_v1.json", True), ("read_v1", "read_v1.json", True), ("wave_c", "wave_c_release_eval.json", True), ("edge_quant", "edge_quant.json", True), ("pulse_v1", "pulse_v1.json", False), ("embed_v1", "embed_v1.json", False), ("guard_v1", "guard_v1.json", False), ("clear_v1", "clear_v1.json", False), ("echo_v1", "echo_v1.json", False), ("bridge_v1", "bridge_v1.json", False), ("distill_v1", "distill_v1.json", False), ("vibe_v1", "vibe_v1.json", False), ("rank_v1", "rank_v1.json", False))}
    vv2 = ctx["voice_v2"]
    ctx.update({
        "voice_v2_reeval": vv2.get("untruncated_reeval") or _read_json(tdir / "voice_v2_reeval.json") or (metrics.get("voice_v2") or {}).get("untruncated_reeval") or {},
        "voice": telemetry.get("voice") or metrics.get("voice") or {}, "sense": telemetry.get("sense") or metrics.get("sense") or {},
        "inside_v2": _read_json(repo_root / "web" / "assets" / "inside_data.v2.json") or {"voice": telemetry.get("inside") or _read_json(repo_root / "web" / "assets" / "inside_data.json"), "voice_v2_interp": (vv2.get("voice_v2_verification") or {}).get("interpretability") or {}, "sense_v2_interp": ctx["sense_v2"].get("interpretability") or {}, "ear_v1_interp": ctx["ear_v1"].get("interpretability") or {}},
        "ar_rows": _read_autoresearch_tsv(repo_root / "autoresearch" / "results.tsv"),
        "v3_stats": _load_v3_banner_stats(repo_root),
    })
    return ctx


def _lotus_petal_d(cx: float, cy: float, r_in: float, r_out: float, angle_deg: float, spread_deg: float) -> str:
    a, sp = math.radians(angle_deg), math.radians(spread_deg)
    pt = lambda r, ang: (cx + r * math.cos(ang), cy + r * math.sin(ang))
    p0, tip = pt(r_in, a), pt(r_out, a)
    c1r, c2r = pt(r_in + 0.48 * (r_out - r_in), a + sp), pt(r_in + 0.80 * (r_out - r_in), a + sp * 0.40)
    c2l, c1l = pt(r_in + 0.80 * (r_out - r_in), a - sp * 0.40), pt(r_in + 0.48 * (r_out - r_in), a - sp)
    return f"M{p0[0]:.1f},{p0[1]:.1f} C{c1r[0]:.1f},{c1r[1]:.1f} {c2r[0]:.1f},{c2r[1]:.1f} {tip[0]:.1f},{tip[1]:.1f} C{c2l[0]:.1f},{c2l[1]:.1f} {c1l[0]:.1f},{c1l[1]:.1f} {p0[0]:.1f},{p0[1]:.1f} Z"


def _jamdani_diamond_el(cx: float, cy: float, rx: float, ry: float, *, fill: str = "none", fill_op: float = 0.0, stroke: str = "#E2BE74", sw: float = 1.0, op: float = 0.75) -> str:
    pts = f"{cx:.1f},{cy - ry:.1f} {cx + rx:.1f},{cy:.1f} {cx:.1f},{cy + ry:.1f} {cx - rx:.1f},{cy:.1f}"
    fo = f' fill-opacity="{fill_op:.2f}"' if fill != "none" else ""
    return f'  <polygon points="{pts}" fill="{fill}"{fo} stroke="{stroke}" stroke-width="{sw:g}" opacity="{op:.2f}"/>'


def _corner_alpona_filigree(cx: float, cy: float, base_deg: float) -> list[str]:
    out = [_circle(cx, cy, 4.2, "#E0484D", stroke="#E2BE74", sw=0.9, opacity=0.82)]
    for off, col, ro in ((-28.0, "#E2BE74", 16.5), (0.0, "#E0484D", 19.5), (28.0, "#E2BE74", 16.5)):
        out.append(f'  <path d="{_lotus_petal_d(cx, cy, 5.2, ro, base_deg + off, 12.5)}" fill="{col}" fill-opacity="0.18" stroke="{col}" stroke-width="0.9" opacity="0.72"/>')
    for off in (-38.0, -14.0, 14.0, 38.0):
        ang = math.radians(base_deg + off)
        out.append(_circle(cx + 21.5 * math.cos(ang), cy + 21.5 * math.sin(ang), 1.3, "#E8C680", opacity=0.68))
    return out


def render_v3_bangla_hero_svg(ctx: dict[str, Any]) -> str:
    st = ctx.get("v3_stats") or _load_v3_banner_stats(REPO_ROOT_DEFAULT)
    gold, gold_hi, forest, border_g, alta, alta_hi, padma, padma_hi = "#E2BE74", "#F5DFAA", "#1D3B32", "#1D3B32", "#B8292F", "#E0484D", "#0E6B50", "#10B981"
    ink_warm, silver_g, muted_g, card_bg = "#F8F5EC", "#D8E2DD", "#A8C4B9", "#091614"

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 410" role="img" aria-label="Shobdo v3.5 Sovereign Bangla Voice OS and Offline Zero-WER ASR Flagship Hero">',
        "  <defs>",
        _grad_lin("v3hBg", [("0%", "#081412", None), ("50%", "#0E211C", None), ("100%", "#0B1822", None)], y2="100%"),
        _grad_lin("v3hCardFill", [("0%", "#0C1D1A", None), ("100%", "#081316", None)], y2="100%"),
        _grad_lin("v3hBanglaGrad", [("0%", "#F7DF9C", None), ("50%", "#E89B4C", None), ("100%", "#E0484D", None)], y2="100%"),
        _grad_lin("v3hMatraBar", [("0%", "#E0484D", None), ("38%", "#E2BE74", None), ("72%", "#10B981", None), ("100%", "#22D3EE", None)]),
        _grad_lin("v3hWaveFade", [("0%", "#FFFFFF", 0.05), ("28%", "#FFFFFF", 0.25), ("72%", "#FFFFFF", 0.90), ("100%", "#FFFFFF", 0.25)]),
        _grad_rad("v3hOrbGold", gold, 0.15),
        _grad_rad("v3hOrbCrimson", alta_hi, 0.16),
        _grad_rad("v3hOrbEmerald", padma_hi, 0.15),
        _grad_rad("v3hOrbIndigo", "#2563EB", 0.14),
        '    <pattern id="v3hJamdani" width="48" height="48" patternUnits="userSpaceOnUse">'
        f'<polygon points="24,4 44,24 24,44 4,24" fill="none" stroke="{border_g}" stroke-width="0.7" opacity="0.45"/>'
        f'<polygon points="24,14 34,24 24,34 14,24" fill="none" stroke="{gold}" stroke-width="0.55" opacity="0.16"/>'
        f'<circle cx="24" cy="24" r="1.2" fill="{gold}" opacity="0.22"/><circle cx="0" cy="0" r="1.0" fill="{border_g}" opacity="0.5"/></pattern>',
        '    <mask id="v3hWaveMask"><rect x="0" y="0" width="1200" height="175" fill="url(#v3hWaveFade)"/></mask>',
        "  </defs>",
        '  <rect width="1200" height="410" rx="16" fill="url(#v3hBg)"/>',
        '  <rect width="1200" height="410" rx="16" fill="url(#v3hJamdani)"/>',
        '  <circle cx="170" cy="88" r="220" fill="url(#v3hOrbCrimson)"/>',
        '  <circle cx="580" cy="260" r="250" fill="url(#v3hOrbEmerald)"/>',
        '  <circle cx="1020" cy="96" r="230" fill="url(#v3hOrbGold)"/>',
        '  <circle cx="1060" cy="310" r="200" fill="url(#v3hOrbIndigo)"/>',
        f'  <rect x="1.5" y="1.5" width="1197" height="407" rx="15" fill="none" stroke="{forest}" stroke-width="1.6"/>',
        f'  <rect x="9.5" y="9.5" width="1181" height="391" rx="11" fill="none" stroke="{gold}" stroke-width="0.95" opacity="0.52"/>',
    ]

    for cx, cy, bdeg in ((18.0, 18.0, 45.0), (1182.0, 18.0, 135.0), (18.0, 392.0, -45.0), (1182.0, 392.0, -135.0)):
        lines.extend(_corner_alpona_filigree(cx, cy, bdeg))

    # Top-center Alpona crown emblem bridging inner parchment gold border
    lines.extend([
        _jamdani_diamond_el(600.0, 12.0, 18.0, 7.5, fill="#081412", fill_op=0.95, stroke=gold, sw=1.1, op=0.88),
        _jamdani_diamond_el(566.0, 10.5, 9.0, 4.2, fill=padma, fill_op=0.35, stroke=gold, sw=0.85, op=0.72),
        _jamdani_diamond_el(634.0, 10.5, 9.0, 4.2, fill=padma, fill_op=0.35, stroke=gold, sw=0.85, op=0.72),
        _circle(600.0, 12.0, 2.8, alta_hi, stroke=gold_hi, sw=0.8, opacity=0.92),
    ])

    # Padma River acoustic speech waveforms across upper-right backdrop
    lines.append('  <g mask="url(#v3hWaveMask)">')
    for col, y_mid, amp, freq, phase, h2_a, h2_f, sw in (
        ("#E8C680", 62.0, 16.0, 2.1, 0.3, 6.2, 4.8, 1.8),
        (alta_hi, 82.0, 14.5, 2.7, 1.4, 5.8, 5.9, 1.6),
        (padma_hi, 102.0, 13.0, 3.2, 2.6, 5.2, 6.9, 1.5),
    ):
        d = _wave_path(240.0, 1184.0, y_mid, amp, freq, phase, h2_a, h2_f)
        lines.extend([
            f'    <path d="{d}" fill="none" stroke="{col}" stroke-width="{sw * 3.1:.1f}" opacity="0.13" stroke-linecap="round"/>',
            f'    <path d="{d}" fill="none" stroke="{col}" stroke-width="{sw:.1f}" opacity="0.74" stroke-linecap="round"/>',
        ])
    lines.append("  </g>")

    # Right-side Alpona lotus medallion
    mcx, mcy = 1036.0, 99.0
    lines.append(f'  <circle cx="{mcx:.1f}" cy="{mcy:.1f}" r="79.0" fill="none" stroke="{gold}" stroke-width="0.9" stroke-dasharray="3,4" opacity="0.34"/>')
    for k in range(8):
        ang = -90.0 + k * 45.0
        lines.append(f'  <path d="{_lotus_petal_d(mcx, mcy, 44.0, 75.0, ang, 18.0)}" fill="{alta_hi}" fill-opacity="0.15" stroke="{gold}" stroke-width="1.0" opacity="0.72"/>')
        lines.append(f'  <path d="{_lotus_petal_d(mcx, mcy, 44.0, 67.0, ang + 22.5, 13.5)}" fill="{padma_hi}" fill-opacity="0.16" stroke="#34D399" stroke-width="0.9" opacity="0.58"/>')
    for k in range(16):
        rad = math.radians(k * 22.5)
        lines.append(_circle(mcx + 83.0 * math.cos(rad), mcy + 83.0 * math.sin(rad), 1.6 if k % 2 == 0 else 1.2, gold_hi if k % 2 == 0 else alta_hi, opacity=0.72))
    lines.extend([
        _circle(mcx, mcy, 50.0, "#071310", stroke=gold, sw=1.4, opacity=0.95),
        _circle(mcx, mcy, 45.0, "none", stroke=forest, sw=0.9, opacity=0.90),
        _txt(mcx, mcy - 20.0, "BANGLA AI", size=8.0, fill=gold_hi, weight=700, anchor="middle", family=FONT_MONO, letter_spacing=1.1),
        _txt(mcx, mcy + 1.5, "0% WER", size=15.5, fill=ink_warm, weight=800, anchor="middle", family=FONT_MONO),
        _txt(mcx, mcy + 16.5, "TARGET", size=8.4, fill="#FCA5A5", weight=700, anchor="middle", family=FONT_MONO, letter_spacing=1.3),
        _txt(mcx, mcy + 31.0, "270M+ SPEAKERS", size=7.6, fill=silver_g, weight=600, anchor="middle", family=FONT_MONO, letter_spacing=0.4),
    ])

    # Hero Bengali typography & cultural subtitle
    lines.extend([
        _p_txt(44.0, 42.0, "মোদের গরব, মোদের আশা · OPEN BANGLA VOICE OS & ZERO-WER ASR", size=10.8, fill="#E8C680", weight=700, family=FONT_BENGALI_UI, letter_spacing=0.4),
        _p_txt(46.0, 117.0, "শব্দ", size=68.0, fill="#040A09", weight=700, family=FONT_BENGALI, opacity=0.82),
        _p_txt(44.0, 114.0, "শব্দ", size=68.0, fill="url(#v3hBanglaGrad)", weight=700, family=FONT_BENGALI),
        _p_txt(218.0, 111.0, "SHOBDO", size=48.0, fill=ink_warm, weight=800, family=FONT_SANS, letter_spacing=-0.8),
        *_p_pill(442.0, 81.0, 66.0, 26.0, "v3.5", fg=gold_hi, bg="#C89B42", border=gold, size=12.0, weight=800, family=FONT_MONO, solid_bg="#0B1916"),
        *_p_pill(518.0, 81.0, 152.0, 26.0, "FLAGSHIP + MOBILE", fg="#FEE2E2", bg=alta, border=alta_hi, size=9.4, weight=800, family=FONT_MONO, solid_bg="#0B1916"),
        _p_txt(44.0, 143.0, "Sovereign Apache-2.0 Bangla Voice OS, Offline Mobile Dictation & Prescription/Porcha VLM", size=12.8, fill=silver_g, weight=500, family=FONT_SANS),
        _rect(44.0, 155.0, 686.0, 5.2, "url(#v3hMatraBar)", rx=2.6, opacity=0.18),
        _rect(44.0, 156.4, 686.0, 2.3, "url(#v3hMatraBar)", rx=1.2, opacity=0.95),
        _diamond(44.0, 157.5, 4.2, gold_hi, stroke="#081412", sw=0.8),
        _diamond(730.0, 157.5, 4.2, padma_hi, stroke="#081412", sw=0.8),
    ])

    # 4 crisp dark-glass data cards
    cards = (
        ("FLAGSHIP ASR", f"STEP {st['asr_step']}", "whisper-large-v3-turbo", f"{st['asr_subak_wer']:.2f}%", "SUBAK WER",
         f"FLEURS {st['asr_fleurs_wer']:.2f}% · {st['asr_subak_cer']:.2f}% CER",
         f"W5 {st['asr_w5_wer']:.2f}% · Ben-10 {st['asr_ben10_wer']:.2f}%", alta_hi, "#FCA5A5", alta),
        ("MOBILE DICTATION", f"STEP {st['mob_step']}", "whisper-small 244M", f"{st['mob_subak_wer']:.2f}%", "SUBAK #1",
         f"FLEURS {st['mob_fleurs_wer']:.2f}% · Ben-10 {st['mob_ben10_wer']:.2f}%",
         f"4-split {st['mob_w4_wer']:.2f}% #1 (tug {st['sota_tug_w4']:.2f}%)", gold, gold_hi, "#9A6012"),
        ("BANGLA VOICE TTS", "24 KHZ CLONE", "Qwen3-TTS 24kHz", f"{st['tts_shobdo_cer']:.2f}%", "RT-CER",
         f"Zero-Shot BD Voice · {st['tts_delta_cer']:+.2f} pp vs Base",
         f"Base {st['tts_base_cer']:.2f}% -> {st['tts_shobdo_cer']:.2f}% · RT-WER {st['tts_shobdo_wer']:.2f}%", padma_hi, "#6EE7B7", padma),
        ("DOC & RX VLM", f"STEP {st['doc_step']}", "Qwen3-VL-4B 4-bit", f"{st['doc_rx_json']:.0f}%", "Rx JSON",
         f"{st['doc_porcha_cer']:.2f}% Porcha CER · {st['dgda_meds']} DGDA Brands",
         f"Dosage F1 {st['doc_rx_dos']:.4f} · Brand F1 {st['doc_rx_brand']:.4f}", "#38BDF8", "#BAE6FD", "#0369A1"),
    )
    for idx, (ttl, rbadge, model_lbl, kpi, unit, sub1, sub2, acc, acc_hi, pill_bg) in enumerate(cards):
        cx, cy, cw, ch = 38.0 + idx * 285.0, 176.0, 269.0, 168.0
        rb_w = max(68.0, len(rbadge) * 5.6 + 18.0)
        mod_w = max(144.0, len(model_lbl) * 5.8 + 26.0)
        lines.extend([
            _rect(cx, cy, cw, ch, "url(#v3hCardFill)", rx=12.0, stroke=forest, sw=1.15, opacity=0.95),
            _line(cx + 12.0, cy + 1.0, cx + cw - 12.0, cy + 1.0, gold, w=0.7, opacity=0.22),
            _rect(cx + 16.0, cy, 88.0, 3.2, acc, rx=1.6, opacity=0.96),
            *_p_glow_dot(cx + 18.0, cy + 23.0, 3.6, acc_hi, ring_fill=card_bg),
            _p_txt(cx + 28.0, cy + 27.0, ttl, size=10.3, fill=acc_hi, weight=800, family=FONT_MONO, letter_spacing=0.3),
            *_p_pill(cx + cw - rb_w - 13.0, cy + 13.5, rb_w, 18.5, rbadge, fg=acc_hi, bg=pill_bg, border=acc, size=8.0, weight=700, family=FONT_MONO, bg_opacity=0.20, solid_bg=card_bg),
            *_p_pill(cx + 15.0, cy + 40.0, mod_w, 20.0, model_lbl, fg=ink_warm, bg=pill_bg, border=forest, size=8.8, weight=600, family=FONT_MONO, bg_opacity=0.24, solid_bg="#071310"),
            _p_txt(cx + 15.0, cy + 98.0, kpi, size=26.0, fill=ink_warm, weight=800, family=FONT_MONO),
            _p_txt(cx + 23.0 + len(kpi) * 15.8, cy + 96.0, unit, size=11.0, fill=acc_hi, weight=700, family=FONT_SANS),
            _line(cx + 15.0, cy + 112.0, cx + cw - 15.0, cy + 112.0, forest, w=1.0),
            _p_txt(cx + 15.0, cy + 131.0, sub1, size=9.6, fill=silver_g, weight=600, family=FONT_SANS),
            _p_txt(cx + 15.0, cy + 149.5, sub2, size=8.8, fill=muted_g, family=FONT_MONO),
        ])

    # Bottom aligned cultural badge strip
    bottom_tags = (
        ("APACHE-2.0 CLEAN-ROOM", padma_hi, padma, gold),
        ("OFFLINE GGUF / CT2 / ONNX", "#6EE7B7", "#0E6B50", padma_hi),
        ("KARPATHY 24/7 AUTORESEARCH", "#FCA5A5", alta, alta_hi),
        (f"{st['clean_sources']} CLEAN-ROOM SOURCES", gold_hi, "#9A6012", gold),
    )
    for idx, (lbl, fg, bg, bd) in enumerate(bottom_tags):
        bx = 38.0 + idx * 285.0
        lines.extend(_p_pill(bx, 358.0, 269.0, 26.0, lbl, fg=fg, bg=bg, border=bd, size=9.4, weight=700, family=FONT_MONO, bg_opacity=0.20, solid_bg="#071310", dot_color=bd, halo_dot=True))

    lines.append("</svg>\n")
    return "\n".join(lines)


def render_bangla_alpona_divider_svg() -> str:
    crimson, emerald, gold, gold_hi = "#B8292F", "#0E6B50", "#C69032", "#E2BE74"
    cx, cy = 600.0, 22.0
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 44" role="img" aria-label="Bengali Alpona lotus and Jamdani diamond divider">',
        "  <defs>",
        f'    <linearGradient id="aldLineL" gradientUnits="userSpaceOnUse" x1="36" y1="22" x2="500" y2="22"><stop offset="0%" stop-color="{gold}" stop-opacity="0"/><stop offset="40%" stop-color="{gold}" stop-opacity="0.55"/><stop offset="100%" stop-color="{gold}" stop-opacity="0.95"/></linearGradient>',
        f'    <linearGradient id="aldLineR" gradientUnits="userSpaceOnUse" x1="700" y1="22" x2="1164" y2="22"><stop offset="0%" stop-color="{gold}" stop-opacity="0.95"/><stop offset="60%" stop-color="{gold}" stop-opacity="0.55"/><stop offset="100%" stop-color="{gold}" stop-opacity="0"/></linearGradient>',
        f'    <linearGradient id="aldSubL" gradientUnits="userSpaceOnUse" x1="180" y1="16" x2="508" y2="16"><stop offset="0%" stop-color="{emerald}" stop-opacity="0"/><stop offset="45%" stop-color="{emerald}" stop-opacity="0.45"/><stop offset="100%" stop-color="{crimson}" stop-opacity="0.82"/></linearGradient>',
        f'    <linearGradient id="aldSubR" gradientUnits="userSpaceOnUse" x1="692" y1="16" x2="1020" y2="16"><stop offset="0%" stop-color="{crimson}" stop-opacity="0.82"/><stop offset="55%" stop-color="{emerald}" stop-opacity="0.45"/><stop offset="100%" stop-color="{emerald}" stop-opacity="0"/></linearGradient>',
        "  </defs>",
        '  <polygon points="36,22.0 500,20.9 500,23.1" fill="url(#aldLineL)"/>',
        '  <polygon points="1164,22.0 700,20.9 700,23.1" fill="url(#aldLineR)"/>',
        '  <polygon points="180,16.5 508,15.8 508,17.2" fill="url(#aldSubL)"/>',
        '  <polygon points="180,27.5 508,26.8 508,28.2" fill="url(#aldSubL)"/>',
        '  <polygon points="1020,16.5 692,15.8 692,17.2" fill="url(#aldSubR)"/>',
        '  <polygon points="1020,27.5 692,26.8 692,28.2" fill="url(#aldSubR)"/>',
    ]
    for dx in (514.0, 542.0, 566.0, 634.0, 658.0, 686.0):
        is_big = 36.0 < abs(dx - cx) < 62.0
        rx, ry = (9.5, 6.5) if is_big else ((6.5, 4.5) if abs(dx - cx) < 40.0 else (5.0, 3.6))
        col = emerald if is_big else gold
        lines.extend([
            _jamdani_diamond_el(dx, cy, rx, ry, fill=col, fill_op=0.18, stroke=col, sw=1.1, op=0.88),
            _circle(dx, cy, 1.8 if is_big else 1.4, crimson, opacity=0.85),
        ])
    for side in (-1.0, 1.0):
        for dist, rad, c in ((130.0, 1.8, emerald), (175.0, 1.5, crimson), (225.0, 1.3, gold)):
            lines.append(_circle(cx + side * dist, cy, rad, c, opacity=0.78))
    # Centered 8-petal Bengali Alpona lotus flower
    for k in range(4):
        ang = k * 90.0
        lines.append(f'  <path d="{_lotus_petal_d(cx, cy, 4.5, 19.5, ang, 20.0)}" fill="{crimson}" fill-opacity="0.24" stroke="{crimson}" stroke-width="1.3"/>')
        lines.append(f'  <path d="{_lotus_petal_d(cx, cy, 4.5, 16.5, ang + 45.0, 18.0)}" fill="{emerald}" fill-opacity="0.22" stroke="{emerald}" stroke-width="1.15"/>')
    lines.extend([
        _circle(cx, cy, 5.8, gold, stroke=crimson, sw=1.1, opacity=0.95),
        _circle(cx, cy, 2.6, crimson, stroke=gold_hi, sw=0.8, opacity=0.96),
        "</svg>\n",
    ])
    return "\n".join(lines)


def _canvas_open(w: int, h: int, aria: str, *, orbs: list[tuple[int, int, int, str]], defs_extra: list[str] | None = None, grid_step: int = 40) -> list[str]:
    base_defs = [_grad_rad("orbCrimson", "#EF4444", 0.22), _grad_rad("orbEmerald", "#10B981", 0.20), _grad_rad("orbAmber", "#F59E0B", 0.18), _grad_rad("orbSapphire", "#3B82F6", 0.22), _grad_lin("matraGrad", [("0%", "#EF4444", None), ("36%", "#F59E0B", None), ("70%", "#10B981", None), ("100%", "#3B82F6", None)]), *(defs_extra or ())]
    return _dark_svg_canvas(w, h, aria, prefix="art", theme=THEME, defs_extra=base_defs, grid_step=grid_step, frame_sky_emerald=False, size_attrs=False, rx=16, frame_sw=1.5, grid_dots=True, orbs=orbs)


def _wave_path(x0: float, x1: float, y_mid: float, amp: float, freq: float, phase: float, h2_a: float, h2_f: float, steps: int = 180) -> str:
    span = max(1.0, x1 - x0)
    return " ".join(f'{"M" if i == 0 else "L"}{x0 + (i / steps) * span:.1f},{y_mid + (0.28 + 0.72 * math.sin(math.pi * (0.18 + 0.78 * (i / steps))) ** 1.4) * (amp * math.sin(2.0 * math.pi * freq * (i / steps) + phase) + h2_a * math.sin(2.0 * math.pi * h2_f * (i / steps) + phase * 1.7)):.1f}' for i in range(steps + 1))


def _polar_xy(cx: float, cy: float, r: float, idx: int, total: int = 5, start_deg: float = -90.0) -> tuple[float, float]:
    a = math.radians(start_deg + (360.0 * idx / total))
    return cx + r * math.cos(a), cy + r * math.sin(a)


def _xray_header(lines: list[str], px: float, py: float, pw: float, ph: float, accent: str, title: str, pw_pill: float, pill_txt: str, fg: str, bg: str, bd: str) -> None:
    lines.extend([*_glass_panel(px, py, pw, ph, accent=accent, fill_opacity=0.92), _txt(px + 16.0, py + 23.0, title, size=11.5, weight=800, family=FONT_MONO), *_pill(px + pw - pw_pill - 14.0, py + 10.0, pw_pill, 20.0, pill_txt, fg=fg, bg=bg, border=bd, size=8.8 if pw_pill != 120.0 else 9.0)])


def render_hero_banner_svg(ctx: dict[str, Any]) -> str:
    v2, reeval, s2, e1, r1 = ctx["voice_v2"], ctx["voice_v2_reeval"], ctx["sense_v2"], ctx["ear_v1"], ctx["read_v1"]
    bn_reeval = reeval.get("bangla_asr_untruncated") or {}
    v_pro_per, v_lite_per, v_hum_per = _f(((bn_reeval.get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct"), 5.00), _f(((bn_reeval.get("lite_v2_safe_int8") or {}).get("overall") or {}).get("per_pct"), 6.02), _f(((bn_reeval.get("human_studio_ref") or {}).get("overall") or {}).get("per_pct"), 10.54)
    v_lite_mb, v_pro_mb, v_lite_rtf = _f(((v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 8.82), _f(((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.48), _f((reeval.get("cpu_1t_rtf") or {}).get("lite_v2_safe_int8") or ((v2.get("lite_v2") or {}).get("eval") or {}).get("cpu_1t_rtf"), 42.01)
    v_rev = "v2.1" if str(v2.get("experiment_id") or "") == "EXP-VOICE-006" else "v2.0"
    s_exp, s_rev = s2.get("onnx_export") or {}, f"v{str(s2.get('version') or '2.3')}"
    s_tot_mb, s_enc_mb, s_dec_mb = _f(s_exp.get("total_mb") or (s2.get("export_pure_int8") or {}).get("total_mb"), 48.15), _f(s_exp.get("encoder_mb") or (s2.get("export_pure_int8") or {}).get("enc_mb"), 21.18), _f(s_exp.get("decoder_mb") or (s2.get("export_pure_int8") or {}).get("dec_mb"), 26.97)
    s_toks, s_reg_acc, s_punct_cer, s_fix_cer = _f(s_exp.get("cpu_1t_tokens_per_sec"), 92.4), _f(((s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"), 86.10), _f(((s2.get("new_modes_v2_benchmarks") or {}).get("<punct>") or {}).get("cer_pct"), 2.06), _f(((s2.get("benchmarks") or {}).get("asr_fix") or {}).get("cer_pct"), 5.44)
    ear_rev, e_mb, e_ms, e_cache, e_rtf = str(e1.get("revision") or "v1.4"), _f((e1.get("onnx_export") or {}).get("size_mb"), 23.31), _f(e1.get("cpu_1t_chunk_320ms_latency_ms"), 8.66), _f(e1.get("cache_ram_mb"), 1.01), _f(e1.get("cpu_1t_rtf"), 0.0274)
    e_b8 = e1.get("benchmarks_streaming_int8_beam8") or e1.get("benchmarks_streaming_int8") or {}
    e_in_cer, e_bd_cer = _f((e_b8.get("indictts_in_test") or {}).get("cer_pct") or (e_b8.get("indictts_in_test") or {}).get("beam8_cer_pct"), 7.76), _f((e_b8.get("subakko_bd_test") or {}).get("cer_pct") or (e_b8.get("subakko_bd_test") or {}).get("beam8_cer_pct"), 7.71)
    read_rev, r_int8, r_mb, r_pg_ms = str(r1.get("revision") or "v2.3"), r1.get("benchmarks_int8") or {}, _f((r1.get("onnx_export") or {}).get("total_mb"), 7.01), _f(r1.get("cpu_1t_page_10lines_total_ms"), 162.77)
    r_print_cer, r_ui_cer, r_hand_cer = _f((r_int8.get("printed_multifont") or {}).get("cer_pct"), 1.81), _f((r_int8.get("ui_screenshots") or {}).get("cer_pct"), 1.58), _f((r_int8.get("bn_htrd_handwritten") or {}).get("cer_pct"), 6.86)
    r_hand_gain = r_hand_cer - _f(((r1.get("tesseract_ben_baseline") or {}).get("bn_htrd_handwritten") or {}).get("cer_pct"), 60.48)

    p1, em1, g1, cl1, ec1, br1 = (ctx.get(k) or {} for k in ("pulse_v1", "embed_v1", "guard_v1", "clear_v1", "echo_v1", "bridge_v1"))
    p_mb, p_auroc, p_auroc10 = _f((p1.get("onnx_export") or {}).get("size_mb"), 0.26), _f((p1.get("heldout_overall") or {}).get("auroc"), 0.9542), _f(((p1.get("heldout_snr_metrics") or {}).get("snr_10db") or {}).get("auroc"), 0.9769)
    p_ms, p_rtf, p_ram_kb = _f(p1.get("cpu_1t_ms_per_frame"), 0.5286), _f(p1.get("cpu_1t_rtf"), 0.026428), _f(p1.get("cache_ram_bytes"), 2816) / 1024.0
    p_rt = 1.0 / max(1e-6, p_rtf)
    em_mb = _f((em1.get("onnx_export") or {}).get("size_mb"), 10.81)
    em_ov = em1.get("heldout_overall") or {}
    em_mrr, em_64, em_bin = _f((em_ov.get("384d") or {}).get("mrr_at_10"), 0.7971), _f((em_ov.get("64d") or {}).get("mrr_at_10"), 0.7973), _f((em_ov.get("binary_384b") or {}).get("mrr_at_10"), 0.7825)
    em_bn, em_r10 = _f((((em1.get("heldout_tracks") or {}).get("banglish_to_bangla") or {}).get("384d") or {}).get("mrr_at_10"), 0.9615), _f((em_ov.get("384d") or {}).get("recall_at_10"), 0.9233) * 100.0
    g_mb, g_m, g_adv = _f((g1.get("onnx_export") or {}).get("size_mb"), 6.21), g1.get("metrics") or {}, g1.get("adversarial_stress_metrics") or {}
    g_pii, g_inj, g_int, g_ms = _f(g_m.get("pii_span_f1"), 1.0), _f(g_m.get("prompt_injection_auroc"), 1.0), _f(g_m.get("intent_accuracy"), 0.853333) * 100.0, _f(g_m.get("cpu_1t_ms_per_sample"), 10.6883)
    g_adv_txt = f"{int(g_adv.get('blocked', 240))}/{int(g_adv.get('n', 240))}"
    cl_mb, cl_m = _f((cl1.get("onnx_export") or {}).get("size_mb"), 1.39), cl1.get("metrics") or {}
    cl_sdr, cl_cut, cl_rt = _f(cl_m.get("mean_si_sdr_gain_db"), 7.89), _f(cl_m.get("ear_0db_cer_reduction_pp"), 16.86), _f(cl_m.get("cpu_1t_speedup_x"), 13.3)
    ec_mb, ec_m = _f((ec1.get("onnx_export") or {}).get("size_mb"), 2.70), ec1.get("metrics") or {}
    ec_eer, ec_64, ec_auc, ec_der = _f(ec_m.get("eer_pct"), 1.04), _f(ec_m.get("eer_64d_pct"), 0.78), _f(ec_m.get("auroc"), 0.9991), _f(ec_m.get("two_speaker_der_pct"), 14.09)
    br_mb, br_ret, br_pl = _f((br1.get("onnx_export") or {}).get("total_mb"), 6.28), br1.get("retrieval") or {}, br1.get("platonic_alignment") or {}
    br_t2i, br_a2t, br_a2i, br_cka = _f((br_ret.get("text_to_image") or {}).get("mrr_at_10"), 0.9059), _f((br_ret.get("audio_to_text") or {}).get("mrr_at_10"), 0.6221), _f((br_ret.get("audio_to_image") or {}).get("mrr_at_10"), 0.2213), _f(br_pl.get("mean_cross_modal_cka"), 0.4803)

    vb1, rk1 = ctx.get("vibe_v1") or {}, ctx.get("rank_v1") or {}
    vb_m, vb_e = vb1.get("metrics") or {}, vb1.get("onnx_export") or {}
    vb_mb = _f(vb_e.get("size_mb"))
    vb_sz = f"{vb_mb:.2f} MB" if vb_mb is not None else "<4.0 MB"
    vb_sf1 = _f(vb_m.get("sentiment_macro_f1"))
    vb_reg = _f(vb_m.get("register_accuracy"))
    vb_urg = _f(vb_m.get("urgency_auroc"))
    vb_kpi = f"{vb_sf1:.3f}" if vb_sf1 is not None else "4-Head"
    vb_unit = "Sent F1" if vb_sf1 is not None else "Affect"
    vb_s1 = f"Reg {vb_reg * 100:.1f}% · Urg {vb_urg:.2f}" if (vb_reg is not None and vb_urg is not None) else "7-Emo · 4-Reg · Urg"
    vb_s2 = f"192-d · {float(vb_m.get('cpu_1t_ms', 1.9)):.1f}ms 1T" if vb_m else "192-d · BnSentMix"

    rk_ov, rk_e = rk1.get("heldout_overall") or {}, rk1.get("onnx_export") or {}
    rk_mb = _f(rk_e.get("size_mb"))
    rk_sz = f"{rk_mb:.2f} MB" if rk_mb is not None else "<6.0 MB"
    rk_mrr = _f(rk_ov.get("stage2_rank_mrr10"))
    rk_lift = _f(rk_ov.get("mrr10_lift"))
    rk_ms = _f(rk_ov.get("ms_per_pair_1t"))
    rk_kpi = f"{rk_mrr:.3f}" if rk_mrr is not None else "2-Stage"
    rk_unit = "MRR@10" if rk_mrr is not None else "Rerank"
    rk_s1 = f"Lift {rk_lift:+.3f} vs S1" if rk_lift is not None else "Embed->Rank Lift"
    rk_s2 = f"256-d · {rk_ms:.1f}ms/pair" if rk_ms is not None else "256-d · 3 Tracks"

    defs_extra = [_grad_lin("bnTitleGrad", [("0%", "#FB7185", None), ("52%", "#EF4444", None), ("100%", "#F59E0B", None)], y2="100%"), _grad_lin("waveFade", [("0%", "#FFFFFF", 0.10), ("35%", "#FFFFFF", 0.22), ("75%", "#FFFFFF", 0.85), ("100%", "#FFFFFF", 0.30)]), '    <mask id="waveMask"><rect x="0" y="0" width="1200" height="160" fill="url(#waveFade)"/></mask>']
    lines = _canvas_open(1200, 380, "Shobdo v2.0: Sovereign 12-Modality Bangla Edge-AI OS Hero Banner", orbs=[(160, 85, 200, "url(#orbCrimson)"), (580, 300, 230, "url(#orbEmerald)"), (960, 85, 210, "url(#orbAmber)"), (1100, 290, 210, "url(#orbSapphire)")], defs_extra=defs_extra)
    lines.append('  <g mask="url(#waveMask)">')
    for col, y_mid, amp, freq, phase, h2_a, h2_f, sw in ((THEME["voice"], 66.0, 16.0, 2.3, 0.2, 6.5, 5.1, 1.9), (THEME["sense"], 78.0, 14.0, 2.8, 1.3, 6.0, 6.2, 1.7), (THEME["ear"], 90.0, 13.0, 3.2, 2.4, 5.5, 7.1, 1.6), (THEME["read"], 102.0, 12.0, 3.7, 3.6, 5.0, 8.3, 1.5)):
        d = _wave_path(12.0, 1188.0, y_mid, amp, freq, phase, h2_a, h2_f)
        lines.extend([f'    <path d="{d}" fill="none" stroke="{col}" stroke-width="{sw * 3.2:.1f}" opacity="0.12" stroke-linecap="round"/>', f'    <path d="{d}" fill="none" stroke="{col}" stroke-width="{sw:.1f}" opacity="0.82" stroke-linecap="round"/>'])
    lines.append("  </g>")

    hub_x, hub_y, rx_o, ry_o = 964.0, 94.0, 166.0, 36.0
    lines.append(f'  <ellipse cx="{hub_x:.1f}" cy="{hub_y:.1f}" rx="{rx_o:.1f}" ry="{ry_o:.1f}" fill="none" stroke="{THEME["border_hi"]}" stroke-width="0.9" stroke-dasharray="3,4" opacity="0.55"/>')
    ring_specs = (
        ("VOICE", THEME["voice"]), ("SENSE", THEME["sense"]), ("EAR", THEME["ear"]), ("READ", THEME["read"]), ("PULSE", THEME["cyan"]),
        ("EMBED", THEME["sense_hi"]), ("GUARD", THEME["voice_hi"]), ("CLEAR", THEME["read_hi"]), ("ECHO", THEME["ear_hi"]),
        ("BRIDGE", THEME["violet"]), ("VIBE", THEME["rose_hi"]), ("RANK", THEME["sky"]),
    )
    cnodes: list[tuple[float, float, float, str, str, float, float, str]] = []
    for idx, (lbl, col) in enumerate(ring_specs):
        ang = math.radians(-90.0 + 30.0 * idx)
        nx, ny = hub_x + rx_o * math.cos(ang), hub_y + ry_o * math.sin(ang)
        if idx in (2, 3, 4):
            dx, dy, anc = 9.0, 3.5, "start"
        elif idx in (8, 9, 10):
            dx, dy, anc = -9.0, 3.5, "end"
        elif idx in (0, 1, 11):
            dx, dy, anc = 0.0, -8.0, "middle"
        else:
            dx, dy, anc = 0.0, 13.5, "middle"
        cnodes.append((nx, ny, 3.7 if idx < 4 else 3.2, col, lbl, dx, dy, anc))
    for i in range(12):
        j = (i + 1) % 12
        lines.append(_line(cnodes[i][0], cnodes[i][1], cnodes[j][0], cnodes[j][1], cnodes[i][3], w=0.90, opacity=0.25))
        lines.append(_line(cnodes[i][0], cnodes[i][1], hub_x, hub_y, cnodes[i][3], w=0.90, opacity=0.32))
    for nx, ny, nr, col, lbl, dx, dy, anc in cnodes:
        lines.extend([*_glow_dot(nx, ny, nr, col), _txt(nx + dx, ny + dy, lbl, size=7.2, fill=col, weight=700, anchor=anc, family=FONT_MONO, letter_spacing=0.6)])
    lines.extend([*_glow_dot(hub_x, hub_y, 5.4, THEME["ink"]), _txt(hub_x, hub_y + 15.0, "PLATONIC", size=7.8, fill=THEME["ink"], weight=700, anchor="middle", family=FONT_MONO, letter_spacing=0.9)])

    for px_b, pw_b, lbl, fg, bg in ((846.0, 92.0, "APACHE-2.0", THEME["sense_hi"], THEME["sense"]), (946.0, 114.0, "0 CONVINTEGER", THEME["read_hi"], THEME["read"]), (1068.0, 96.0, "0 CLOUD", THEME["ear_hi"], THEME["ear"])):
        lines.extend(_pill(px_b, 14.0, pw_b, 20.0, lbl, fg=fg, bg=bg, border=bg, size=8.8))
    lines.extend([
        _txt(36.0, 32.0, "SOVEREIGN BANGLA EDGE-AI OS · 12 ONNX MODALITIES", size=10.2, fill=THEME["cyan"], weight=700, family=FONT_MONO, letter_spacing=1.8),
        _txt(38.0, 102.0, "শব্দ", size=64.0, fill="#020617", weight=700, family=FONT_BENGALI, opacity=0.75),
        _txt(36.0, 99.0, "শব্দ", size=64.0, fill="url(#bnTitleGrad)", weight=700, family=FONT_BENGALI),
        _txt(212.0, 96.0, "SHOBDO", size=46.0, weight=800, letter_spacing=-1.0),
        *_pill(430.0, 66.0, 62.0, 24.0, "v2.0", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=12.0, weight=800, solid_bg=THEME["bg0"]),
        *_pill(500.0, 66.0, 106.0, 24.0, "12/12 ONNX", fg=THEME["cyan_hi"], bg=THEME["cyan"], border=THEME["cyan_hi"], size=10.2, weight=800, solid_bg=THEME["bg0"]),
        _txt(36.0, 128.0, "Clean-Room Apache-2.0 · 100% Offline CPU & WASM · <30 MB/Shard · 0 ConvInteger · 0 Leakage", size=12.8, fill=THEME["silver"], weight=500),
        _rect(36.0, 141.0, 676.0, 5.0, "url(#matraGrad)", rx=2.5, opacity=0.18),
        _rect(36.0, 142.5, 676.0, 2.2, "url(#matraGrad)", rx=1.1, opacity=0.96),
    ])

    for idx, (name, sz_txt, kpi, unit, sub1, sub2, col, col_hi) in enumerate((
        (f"VOICE {v_rev}", f"{v_lite_mb:.2f} MB", f"{v_pro_per:.2f}%", "Pro PER", f"Lite {v_lite_per:.2f}% vs {v_hum_per:.2f}% Human", f"{v_lite_rtf:.1f}x 1T RT · Safe-INT8 ({v_pro_mb:.2f} MB Pro)", THEME["voice"], THEME["voice_hi"]),
        (f"SENSE {s_rev}", f"{s_tot_mb:.2f} MB", f"{s_reg_acc:.2f}%", "Dialect ID", f"10 Modes · {s_punct_cer:.2f}% <punct> · {s_fix_cer:.2f}% <fix>", f"{s_toks:.1f} tok/s · {s_enc_mb:.2f}+{s_dec_mb:.2f} MB Split", THEME["sense"], THEME["sense_hi"]),
        (f"EAR {ear_rev}", f"{e_mb:.2f} MB", f"{e_in_cer:.2f}%", "Indic CER", f"{e_bd_cer:.2f}% SUBAK · {e_ms:.2f} ms/320ms", f"{e_rtf:.4f} 1T RTF · {e_cache:.2f} MB Cache RAM", THEME["ear"], THEME["ear_hi"]),
        (f"READ {read_rev}", f"{r_mb:.2f} MB", f"{r_print_cer:.2f}%", "Print CER", f"{r_ui_cer:.2f}% UI · {r_hand_cer:.2f}% Hand ({r_hand_gain:.1f} pp)", f"{r_pg_ms:.1f} ms/10-line pg · 0 SGM", THEME["read"], THEME["read_hi"]),
    )):
        cx = 36.0 + idx * 286.0
        lines.extend([
            *_glass_panel(cx, 158.0, 270.0, 106.0, accent=col, fill_opacity=0.92),
            *_p_glow_dot(cx + 16.0, 178.0, 3.8, col_hi, ring_fill=THEME["card"]),
            _txt(cx + 27.0, 182.0, name, size=11.5, fill=col_hi, weight=800, family=FONT_MONO, letter_spacing=0.6),
            *_pill(cx + 184.0, 168.0, 74.0, 20.0, sz_txt, fg=THEME["ink"], bg=col, border=col_hi, size=9.6),
            _txt(cx + 14.0, 218.0, kpi, size=24.0, weight=800, family=FONT_MONO),
            _txt(cx + 24.0 + len(kpi) * 14.6, 216.0, unit, size=11.0, fill=col_hi, weight=700),
            _line(cx + 14.0, 228.0, cx + 256.0, 228.0, THEME["border"], w=0.9),
            _txt(cx + 14.0, 242.0, sub1, size=9.2, fill=THEME["silver"], weight=600),
            _txt(cx + 14.0, 256.0, sub2, size=9.0, fill=THEME["muted"], family=FONT_MONO),
        ])

    row2_specs = (
        ("PULSE v1", f"{p_mb:.2f}MB", f"{p_auroc:.4f}", "AUROC", f"10dB {p_auroc10:.3f} · {p_ms:.2f}ms", f"{p_rt:.1f}x RT · {p_ram_kb:.1f}KB RAM", THEME["cyan"], THEME["cyan"]),
        ("EMBED v1", f"{em_mb:.2f}MB", f"{em_mrr:.4f}", "MRR@10", f"BL {em_bn:.3f} · 64d {em_64:.3f}", f"48B {em_bin:.3f} · {em_r10:.1f}% R@10", THEME["sense"], THEME["sense_hi"]),
        ("GUARD v2", f"{g_mb:.2f}MB", f"{g_pii:.4f}", "PII F1", f"Inj {g_inj:.2f} · {g_adv_txt}", f"Int {g_int:.1f}% · {g_ms:.1f}ms", THEME["voice"], THEME["voice_hi"]),
        ("CLEAR v2", f"{cl_mb:.2f}MB", f"+{cl_sdr:.2f}dB", "SI-SDR", f"0dB Ear -{cl_cut:.2f}pp", f"{cl_rt:.1f}x RT · ERB+CRM", THEME["read"], THEME["read_hi"]),
        ("ECHO v1", f"{ec_mb:.2f}MB", f"{ec_eer:.2f}%", "EER", f"64d {ec_64:.2f}% · {ec_auc:.4f}", f"DER {ec_der:.2f}% · MRL", THEME["ear"], THEME["ear_hi"]),
        ("BRIDGE v1", f"{br_mb:.2f}MB", f"{br_t2i:.4f}", "T->I", f"A->T {br_a2t:.2f} · A->I {br_a2i:.2f}", f"3T · CKA {br_cka:.3f}", THEME["violet_deep"], THEME["violet"]),
        ("VIBE v1", vb_sz, vb_kpi, vb_unit, vb_s1, vb_s2, THEME["crimson"], THEME["rose_hi"]),
        ("RANK v1", rk_sz, rk_kpi, rk_unit, rk_s1, rk_s2, THEME["read"], THEME["sky"]),
    )
    for idx, (mname, msz, mkpi, munit, ms1, ms2, mcol, mcol_hi) in enumerate(row2_specs):
        mx = 36.0 + idx * 142.0
        lines.extend([
            *_glass_panel(mx, 276.0, 134.0, 88.0, accent=mcol, rx=9.0, fill_opacity=0.92),
            *_p_glow_dot(mx + 11.0, 293.0, 2.8, mcol_hi, ring_fill=THEME["card"]),
            _txt(mx + 19.0, 296.0, mname, size=8.4, fill=mcol_hi, weight=800, family=FONT_MONO, letter_spacing=0.2),
            *_pill(mx + 80.0, 284.5, 48.0, 16.5, msz, fg=THEME["ink"], bg=mcol, border=mcol_hi, size=7.2),
            _txt(mx + 10.0, 323.0, mkpi, size=14.5, weight=800, family=FONT_MONO),
            _txt(mx + 125.0, 322.0, munit, size=7.8, fill=mcol_hi, weight=700, anchor="end"),
            _line(mx + 10.0, 332.5, mx + 124.0, 332.5, THEME["border"], w=0.8),
            _txt(mx + 10.0, 344.5, ms1, size=7.2, fill=THEME["silver"], weight=600),
            _txt(mx + 10.0, 356.5, ms2, size=7.0, fill=THEME["muted"], family=FONT_MONO),
        ])
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_pareto_frontier_svg(ctx: dict[str, Any]) -> str:
    v2, reeval, s2, e1, r1 = ctx["voice_v2"], ctx["voice_v2_reeval"], ctx["sense_v2"], ctx["ear_v1"], ctx["read_v1"]
    bn_re, wh_re = reeval.get("bangla_asr_untruncated") or {}, reeval.get("whisper_turbo_untruncated") or {}
    read_rev, read_mb, read_pr, read_hd, read_pg = str(r1.get("revision") or "v2.1"), _f((r1.get("onnx_export") or {}).get("total_mb"), 6.19), _f(((r1.get("benchmarks_int8") or {}).get("printed_multifont") or {}).get("cer_pct"), 2.14), _f(((r1.get("benchmarks_int8") or {}).get("bn_htrd_handwritten") or {}).get("cer_pct"), 19.27), _f(r1.get("cpu_1t_page_10lines_total_ms"), 164.41)
    v_l_mb, v_l_per, v_l_rtf = _f(((v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.13), _f(((bn_re.get("lite_v2_safe_int8") or {}).get("overall") or {}).get("per_pct"), 6.02), _f((reeval.get("cpu_1t_rtf") or {}).get("lite_v2_safe_int8"), 42.01)
    v_p_mb, v_p_per, v_p_rtf = _f(((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.95), _f(((bn_re.get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct"), 5.00), _f((reeval.get("cpu_1t_rtf") or {}).get("pro_a_safe_int8"), 28.37)
    ear_rev, ear_mb, ear_b8 = str(e1.get("revision") or "v1.3"), _f((e1.get("onnx_export") or {}).get("size_mb"), 23.31), e1.get("benchmarks_streaming_int8_beam8") or e1.get("benchmarks_streaming_int8") or {}
    ear_in, ear_bd, ear_ms = _f((ear_b8.get("indictts_in_test") or {}).get("cer_pct"), 12.44), _f((ear_b8.get("subakko_bd_test") or {}).get("cer_pct"), 16.59), _f(e1.get("cpu_1t_chunk_320ms_latency_ms"), 8.44)
    s_exp = s2.get("onnx_export") or {}
    s_mb, s_enc, s_dec, s_toks, s_acc = _f(s_exp.get("total_mb"), 48.13), _f(s_exp.get("encoder_mb"), 21.16), _f(s_exp.get("decoder_mb"), 26.97), _f(s_exp.get("cpu_1t_tokens_per_sec"), 90.2), _f(((s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"), 86.00)
    tess = r1.get("tesseract_ben_baseline") or {}
    t_cers = [_f((tess.get(k) or {}).get("cer_pct")) for k in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten") if (tess.get(k) or {}).get("cer_pct") is not None]
    t_mean, t_pr, t_hd = (sum(t_cers) / len(t_cers)) if t_cers else 38.27, _f((tess.get("printed_multifont") or {}).get("cer_pct"), 13.45), _f((tess.get("bn_htrd_handwritten") or {}).get("cer_pct"), 73.15)
    bt5_cer, whisp_cer, srv_cer = sum(_PUBLISHED_BANGLAT5_VASHANTOR_CER.values()) / len(_PUBLISHED_BANGLAT5_VASHANTOR_CER), _f(((wh_re.get("human_studio_ref") or {}).get("overall") or {}).get("cer_pct"), 54.41), _f(((bn_re.get("human_studio_ref") or {}).get("overall") or {}).get("cer_pct"), 13.77)

    lines = _canvas_open(1100, 520, "Shobdo v1.0 Edge Pareto Frontier comparing ONNX size against benchmark accuracy", orbs=[(200, 150, 220, "url(#orbEmerald)"), (940, 360, 200, "url(#orbSapphire)")], defs_extra=[_grad_lin("edgeZoneGrad", [("0%", "#10B981", 0.16), ("100%", "#10B981", 0.03)], y2="100%"), _grad_lin("paretoStroke", [("0%", "#60A5FA", None), ("45%", "#34D399", None), ("100%", "#FBBF24", None)])])
    lines.extend([_txt(32.0, 36.0, "Shobdo v1.0 Edge Pareto Frontier - Accuracy vs. ONNX Footprint", size=19.0, weight=800), _txt(32.0, 58.0, "Log-scale model size (4 MB - 3,500 MB) vs. held-out Bangla task fidelity (100% − Error %) · Every Shobdo shard <30 MB", size=12.0, fill=THEME["muted"]), *_pill(846.0, 22.0, 222.0, 26.0, "20x-250x SMALLER THAN SERVER", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense"], size=10.0)])
    x0, x1, y0, y1 = 86.0, 1054.0, 96.0, 436.0
    px, py = (lambda mb: _log_map(mb, 4.0, 3500.0, x0, x1)), (lambda acc: y1 - (max(35.0, min(102.0, acc)) - 35.0) / 67.0 * (y1 - y0))
    x_30 = px(30.0)
    lines.extend([_rect(x0, y0, x1 - x0, y1 - y0, THEME["card"], rx=10.0, stroke=THEME["border"], sw=1.1, opacity=0.78), _rect(x0 + 1.0, y0 + 1.0, x_30 - x0 - 1.0, y1 - y0 - 2.0, "url(#edgeZoneGrad)", rx=8.0), _line(x_30, y0, x_30, y1, THEME["sense_hi"], w=1.8, dash="6,4", opacity=0.85)])
    for ty_v in (40, 50, 60, 70, 80, 90, 100):
        gy = py(float(ty_v))
        lines.extend([_line(x0, gy, x1, gy, THEME["grid"], w=0.9, opacity=0.75), _txt(x0 - 12.0, gy + 4.0, f"{ty_v}%", size=10.5, fill=THEME["muted"], anchor="end", family=FONT_MONO)])
    lines.extend(_pill(98.0, 373.0, 232.0, 25.0, "<30 MB EDGE BROWSER / MOBILE ZONE", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.6, solid_bg=THEME["bg0"]))
    for t_mb, t_lbl in ((5.0, "5 MB"), (10.0, "10 MB"), (30.0, "30 MB Cap"), (100.0, "100 MB"), (500.0, "500 MB"), (1000.0, "1,000 MB"), (3000.0, "3,000 MB")):
        gx, is_cap = px(t_mb), t_mb == 30.0
        if not is_cap:
            lines.append(_line(gx, y0, gx, y1, THEME["grid"], w=0.9, opacity=0.65))
        lines.append(_txt(gx, y1 + 19.0, t_lbl, size=10.5, fill=THEME["sense_hi"] if is_cap else THEME["muted"], weight=700 if is_cap else None, anchor="middle", family=FONT_MONO))
    lines.extend([_txt((x0 + x1) / 2.0, y1 + 38.0, "On-Disk Artifact Footprint (MB, Log Scale - Lower Left Is More Edge-Efficient)", size=11.0, fill=THEME["silver"], weight=600, anchor="middle"), _txt(26.0, (y0 + y1) / 2.0, "Benchmark Accuracy (100% − Error %)", size=11.5, fill=THEME["silver"], weight=600, anchor="middle", rotate=-90)])

    r_acc, vl_acc, vp_acc, ear_acc = 100.0 - read_pr, 100.0 - v_l_per, 100.0 - v_p_per, 100.0 - ear_in
    p_read, p_vlite, p_vpro, p_ear, p_sense = (px(read_mb), py(r_acc)), (px(v_l_mb), py(vl_acc)), (px(v_p_mb), py(vp_acc)), (px(ear_mb), py(ear_acc)), (px(s_mb), py(s_acc))
    fd = _polyline_d([p_read, p_vpro, p_ear, p_sense])
    lines.extend([f'  <path d="{fd}" fill="none" stroke="url(#paretoStroke)" stroke-width="6.5" opacity="0.18" stroke-linecap="round" stroke-linejoin="round"/>', f'  <path d="{fd}" fill="none" stroke="url(#paretoStroke)" stroke-width="2.4" stroke-dasharray="7,4" stroke-linecap="round" stroke-linejoin="round"/>'])
    p_tess, p_bt5, p_whisp, p_srv = (px(18.0), py(100.0 - t_mean)), (px(990.0), py(100.0 - bt5_cer)), (px(1600.0), py(100.0 - whisp_cer)), (px(2400.0), py(100.0 - srv_cer))
    callouts = [
        (p_read, 94.0, 242.0, 178.0, 50.0, THEME["read_hi"], f"Read {read_rev} · {read_mb:.2f} MB", f"Print {read_pr:.2f}% CER ({r_acc:.1f}%)", f"Hand {read_hd:.2f}% · {read_pg:.0f} ms/pg", (148.5, 242.0)),
        (p_vlite, 166.0, 178.0, 166.0, 48.0, THEME["voice"], f"Voice Lite · {v_l_mb:.2f} MB", f"{v_l_per:.2f}% PER ({vl_acc:.1f}%)", f"{v_l_rtf:.1f}x 1T RT · INT8", (203.9, 178.0)),
        (p_vpro, 392.0, 102.0, 192.0, 48.0, THEME["voice_hi"], f"Voice v2 Pro-A · {v_p_mb:.2f} MB", f"{v_p_per:.2f}% PER ({vp_acc:.1f}%)", f"Beats Human · {v_p_rtf:.1f}x 1T RT", (392.0, 126.0)),
        (p_sense, 536.0, 158.0, 224.0, 50.0, THEME["sense_hi"], f"Sense v2.0 · {s_mb:.2f} MB Split", f"{s_acc:.2f}% Dialect ID · 10 Modes", f"{s_enc:.1f}+{s_dec:.1f} MB (<30) · {s_toks:.1f} t/s", (536.0, 180.0)),
        (p_ear, 386.0, 232.0, 214.0, 50.0, THEME["ear_hi"], f"Ear {ear_rev} FC22 · {ear_mb:.2f} MB", f"Indic {ear_in:.2f}% ({ear_acc:.1f}%)", f"SUBAK {ear_bd:.2f}% · {ear_ms:.2f} ms/chunk", (386.0, 248.0)),
        (p_tess, 344.0, 312.0, 212.0, 48.0, THEME["slate"], "Tesseract 5 ben · ~18 MB", f"4-Split {t_mean:.1f}% CER ({100.0 - t_mean:.1f}%)", f"Print {t_pr:.2f}% · Hand {t_hd:.2f}%", (344.0, 330.0)),
        (p_bt5, 676.0, 240.0, 198.0, 48.0, THEME["slate"], "BanglaT5 247M · ~990 MB", f"Vashantor {bt5_cer:.1f}% ({100.0 - bt5_cer:.1f}%)", "Single-task · CC-BY-NC", (874.0, 254.0)),
        (p_srv, 818.0, 102.0, 218.0, 48.0, THEME["slate"], "Server ASR / IndicConf · ~2.4 GB", f"Studio Ref {srv_cer:.2f}% ({100.0 - srv_cer:.1f}%)", "Cloud GPU · >100x Ear size", (998.0, 150.0)),
        (p_whisp, 708.0, 366.0, 208.0, 48.0, THEME["discard"], "Whisper-v3-turbo · ~1,600 MB", f"Bangla {whisp_cer:.2f}% CER ({100.0 - whisp_cer:.1f}%)", "809M FP16 · Devanagari bleed", (916.0, 384.0)),
    ]
    for (dx, dy), *_m, (lx, ly) in callouts:
        lines.append(_line(dx, dy, lx, ly, _m[3], w=1.2, dash="3,3", opacity=0.72))
    for (dx, dy), col, r in ((p_read, THEME["read_hi"], 6.8), (p_vlite, THEME["voice"], 6.0), (p_vpro, THEME["voice_hi"], 6.8), (p_ear, THEME["ear_hi"], 6.8), (p_sense, THEME["sense_hi"], 6.8)):
        lines.extend(_glow_dot(dx, dy, r, col))
    for (dx, dy), col in ((p_tess, THEME["slate"]), (p_bt5, THEME["slate"]), (p_srv, THEME["slate"]), (p_whisp, THEME["discard"])):
        lines.extend([_circle(dx, dy, 10.5, col, opacity=0.14), _diamond(dx, dy, 6.2, THEME["card"], stroke=col, sw=2.0)])
    for _dot, bx, by, bw, bh, col, ttl, l1, l2, _anc in callouts:
        lines.extend([_rect(bx, by, bw, bh, THEME["card_hi"], rx=8.0, stroke=col, sw=1.1, opacity=0.96), _rect(bx + 4.5, by + 7.0, 2.8, bh - 14.0, col, rx=1.4), _txt(bx + 13.0, by + 16.0, ttl, size=10.3, fill=col, weight=800), _txt(bx + 13.0, by + 30.5, l1, size=9.6, family=FONT_MONO, weight=600), _txt(bx + 13.0, by + 43.0, l2, size=9.0, fill=THEME["muted"], family=FONT_MONO)])
    for cx, col, lbl in ((42.0, THEME["read_hi"], f"Read {read_rev}"), (132.0, THEME["voice_hi"], "Voice v2.0 (Lite/Pro)"), (286.0, THEME["ear_hi"], f"Ear {ear_rev}"), (368.0, THEME["sense_hi"], "Sense v2.0 (2x <30 MB)")):
        lines.extend([_circle(cx, 494.0, 4.5, col), _txt(cx + 12.0, 498.0, lbl, size=10.5, fill=THEME["silver"])])
    lines.extend([_line(538.0, 494.0, 568.0, 494.0, THEME["sense_hi"], w=2.6, dash="6,3"), _txt(576.0, 498.0, "Edge Pareto Frontier", size=10.5, fill=THEME["sense_hi"], weight=700), _diamond(724.0, 494.0, 4.8, THEME["card"], stroke=THEME["slate"], sw=1.8), _txt(736.0, 498.0, "Server / Legacy Baselines (Published & Measured)", size=10.5, fill=THEME["muted"]), "</svg>\n"])
    return "\n".join(lines)


def _seg_hits_box(sx1: float, sy1: float, sx2: float, sy2: float, bx0: float, by0: float, bx1: float, by1: float) -> bool:
    dx, dy, t0, t1 = sx2 - sx1, sy2 - sy1, 0.0, 1.0
    for p, q in ((-dx, sx1 - bx0), (dx, bx1 - sx1), (-dy, sy1 - by0), (dy, by1 - sy1)):
        if abs(p) < 1e-9:
            if q < 0.0:
                return False
        else:
            r = q / p
            t0, t1 = (max(t0, r), t1) if p < 0.0 else (t0, min(t1, r))
            if t0 > t1:
                return False
    return True


def _label_box(lx: float, ly: float, anc: str, fsz: float, txt: str) -> tuple[float, float, float, float]:
    tw, by0, by1 = len(txt) * (fsz * 0.62), ly - fsz * 0.90, ly + 2.8
    return (lx - 3.5, by0, lx + tw + 3.5, by1) if anc == "start" else ((lx - tw - 3.5, by0, lx + 3.5, by1) if anc == "end" else (lx - tw / 2.0 - 3.5, by0, lx + tw / 2.0 + 3.5, by1))


def _short_id(exp_id: str) -> str:
    parts = exp_id.split("-")
    return f"{parts[1][0]}-{parts[2]}" if len(parts) >= 3 else exp_id


def render_autoresearch_trajectory_svg(ctx: dict[str, Any]) -> str:
    rows, reeval, s2, e1, r1 = ctx["ar_rows"], ctx["voice_v2_reeval"], ctx["sense_v2"], ctx["ear_v1"], ctx["read_v1"]
    n_total, n_base, n_keep, n_disc = len(rows), sum(1 for r in rows if r.get("status") == "BASELINE"), sum(1 for r in rows if r.get("status") == "KEEP"), sum(1 for r in rows if r.get("status") == "DISCARD")
    by_track: dict[str, list[dict[str, str]]] = {"voice": [], "ear": [], "read": [], "sense": []}
    for r in rows:
        if (tr := (r.get("track") or "").strip().lower()) in by_track:
            by_track[tr].append(r)
    v_human_per = _f((((reeval.get("bangla_asr_untruncated") or {}).get("human_studio_ref") or {}).get("overall") or {}).get("per_pct"), 10.54)
    v_best = min((_f(r["primary_val"], 99.0) for r in by_track["voice"] if r.get("status") == "KEEP"), default=5.00)
    e_keeps = [_f(r["primary_val"]) for r in by_track["ear"] if r.get("status") == "KEEP"]
    e_delta, e_keep_rows = (e_keeps[-1] - e_keeps[0]) if len(e_keeps) >= 2 else -24.28, [r for r in by_track["ear"] if r.get("status") == "KEEP"]
    best_ear = min(e_keep_rows, key=lambda r: _f(r.get("primary_val"), 999.0)) if e_keep_rows else None
    ear_hours, e_b8 = _f(e1.get("train_hours"), 93.54), e1.get("benchmarks_streaming_int8_beam8") or e1.get("benchmarks_streaming_int8") or {}
    e_sub_cer = _f((e_b8.get("subakko_bd_test") or {}).get("cer_pct") or (e_b8.get("subakko_bd_test") or {}).get("beam8_cer_pct"), _f(best_ear["primary_val"], 10.90) if best_ear else 10.90)
    e_ind_cer = _f((e_b8.get("indictts_in_test") or {}).get("cer_pct") or (e_b8.get("indictts_in_test") or {}).get("beam8_cer_pct"), 9.49)
    r_hand, r_tess_hd, s_reg_acc = _f(((r1.get("benchmarks_int8") or {}).get("bn_htrd_handwritten") or {}).get("cer_pct"), 19.27), _f(((r1.get("tesseract_ben_baseline") or {}).get("bn_htrd_handwritten") or {}).get("cer_pct"), 73.15), _f(((s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"), 86.00)

    lines = _canvas_open(1100, 560, "Shobdo Karpathy AutoResearch Chronicle across Voice, Ear, Read, and Sense tracks", orbs=[(180, 180, 220, "url(#orbCrimson)"), (920, 180, 220, "url(#orbAmber)"), (180, 400, 220, "url(#orbSapphire)"), (920, 400, 220, "url(#orbEmerald)")])
    lines.extend([_txt(28.0, 35.0, "Karpathy AutoResearch - Live 4-Track Frontier", size=18.5, weight=800), _txt(28.0, 56.0, f"Live autoresearch/results.tsv: {n_total} experiments ({n_base} BASELINE · {n_keep} KEEP · {n_disc} DISCARD) · Strict fail-closed promotion", size=12.0, fill=THEME["muted"]), _diamond(722.0, 34.0, 5.2, THEME["card"], stroke=THEME["slate"], sw=1.8), _txt(734.0, 38.0, "BASELINE", size=10.5, fill=THEME["silver"], family=FONT_MONO, weight=700), _circle(818.0, 34.0, 5.0, THEME["sense_hi"]), _txt(830.0, 38.0, "KEEP", size=10.5, fill=THEME["sense_hi"], family=FONT_MONO, weight=700), *_x_marker(886.0, 34.0, 4.2, THEME["discard"], sw=1.8), _txt(898.0, 38.0, "DISCARD", size=10.5, fill=THEME["discard"], family=FONT_MONO, weight=700), _line(972.0, 34.0, 1002.0, 34.0, THEME["sense_hi"], w=2.2, dash="5,3"), _txt(1010.0, 38.0, "Frontier", size=10.5, fill=THEME["silver"], family=FONT_MONO)])

    def _draw_track_card(cx: float, cy: float, *, title: str, subtitle: str, accent: str, badge_text: str, track_rows: list[dict[str, str]], y_lo: float, y_hi: float, y_ticks: tuple[float, ...], ref_line: tuple[float, str] | None = None, extra_note: str = "", extra_per_node: dict[str, str] | None = None) -> None:
        cw, ch = 518.0, 178.0
        bw = max(124.0, len(badge_text) * 6.5 + 18.0)
        lines.extend([*_glass_panel(cx, cy, cw, ch, accent=accent, fill_opacity=0.92), _txt(cx + 16.0, cy + 24.0, title, size=12.5, weight=800), _txt(cx + 16.0, cy + 43.0, subtitle, size=9.8, fill=THEME["muted"]), *_pill(cx + cw - bw - 14.0, cy + 10.0, bw, 20.0, badge_text, fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.4, solid_bg=THEME["card"])])
        px0, px1, py0, py1 = cx + 52.0, cx + cw - 24.0, cy + 59.0, cy + ch - 41.0
        map_y = lambda v: py1 - (max(y_lo, min(y_hi, v)) - y_lo) / max(1e-6, y_hi - y_lo) * (py1 - py0)
        for tv in y_ticks:
            gy = map_y(tv)
            lines.extend([_line(px0, gy, px1, gy, THEME["grid"], w=0.8, opacity=0.75), _txt(px0 - 7.0, gy + 3.5, f"{tv:.1f}%" if (y_hi - y_lo) < 5.0 else f"{tv:.0f}%", size=9.5, fill=THEME["dim"], anchor="end", family=FONT_MONO)])
        if ref_line is not None:
            ry = map_y(ref_line[0])
            lines.extend([_line(px0, ry, px1, ry, THEME["slate"], w=1.2, dash="4,4", opacity=0.8), _txt(px1 - 2.0, ry - 4.0, ref_line[1], size=9.0, fill=THEME["silver"], anchor="end", family=FONT_MONO)])
        if not (n := len(track_rows)):
            return
        xs = [px0 + 34.0 + (i / max(1, n - 1)) * max(1.0, (px1 - px0 - 68.0)) for i in range(n)] if n > 1 else [(px0 + px1) / 2.0]
        acc_pts, last_pt, node_info = [], None, []
        segs = [(px0, map_y(ref_line[0]), px1, map_y(ref_line[0]))] if ref_line is not None else []
        for idx, row in enumerate(track_rows):
            nx, ny, st = xs[idx], map_y(_f(row.get("primary_val"))), row.get("status", "")
            node_info.append((nx, ny, row))
            if st in ("BASELINE", "KEEP"):
                acc_pts.append((nx, ny))
                last_pt = (nx, ny)
            elif st == "DISCARD" and last_pt is not None:
                lines.append(_line(last_pt[0], last_pt[1], nx, ny, THEME["discard"], w=1.4, dash="4,3", opacity=0.78))
                segs.append((last_pt[0], last_pt[1], nx, ny))
        if len(acc_pts) >= 2:
            s_pts = [acc_pts[0]] + [p for i in range(1, len(acc_pts)) for p in ((acc_pts[i][0], acc_pts[i - 1][1]), acc_pts[i])]
            segs.extend((*s_pts[i], *s_pts[i + 1]) for i in range(len(s_pts) - 1))
            sd = _polyline_d(s_pts)
            lines.extend([f'  <path d="{sd}" fill="none" stroke="{accent}" stroke-width="5.0" opacity="0.16" stroke-linejoin="round"/>', f'  <path d="{sd}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="2.2" stroke-linejoin="round"/>'])
        elif len(acc_pts) == 1 and len(node_info) >= 2:
            lines.append(_line(node_info[0][0], node_info[0][1], acc_pts[0][0], acc_pts[0][1], THEME["discard"], w=1.2, dash="4,3", opacity=0.6))
            segs.append((node_info[0][0], node_info[0][1], acc_pts[0][0], acc_pts[0][1]))
        drop_info, prev_y = {}, None
        for _, ny, row in node_info:
            if row.get("status") in ("BASELINE", "KEEP"):
                if prev_y is not None and ny > prev_y + 4.0:
                    drop_info[row.get("exp_id", "")] = (prev_y, ny - prev_y)
                prev_y = ny
        n_cols: list[str] = []
        for nx, ny, row in node_info:
            st = row.get("status", "")
            if st == "KEEP":
                lines.extend(_p_glow_dot(nx, ny, 5.2, THEME["sense_hi"], ring_fill=THEME["card"]))
                n_cols.append(THEME["sense_hi"])
            elif st == "BASELINE":
                lines.append(_diamond(nx, ny, 5.6, THEME["card"], stroke=THEME["slate"], sw=2.0))
                n_cols.append(THEME["silver"])
            else:
                lines.extend(_x_marker(nx, ny, 4.6, THEME["discard"], sw=2.0))
                n_cols.append(THEME["discard"])
            lines.append(_txt(nx, py1 + 14.0, _short_id(row.get("exp_id", "")), size=9.5, fill=THEME["silver"], weight=600, anchor="middle", family=FONT_MONO))
        placed: list[tuple[float, float, float, float]] = []
        mboxes = [(ox - 5.8, oy - 5.8, ox + 5.8, oy + 5.8) for ox, oy, _ in node_info]
        for idx, (nx, ny, row) in enumerate(node_info):
            val, eid, vcol = _f(row.get("primary_val")), row.get("exp_id", ""), n_cols[idx]
            has_ex = bool(extra_per_node and eid in extra_per_node)
            vtxt, fsz = (f"{val:.2f}% · {extra_per_node[eid]}" if has_ex else f"{val:.2f}%"), (9.4 if has_ex else 9.8)
            bx, banc = (max(px0 + 4.0, nx - 12.0), "start") if (has_ex and idx == 0) else ((min(px1 - 2.0, nx + 12.0), "end") if (has_ex and idx == n - 1) else (nx, "middle"))
            if eid in drop_info:
                py_p, dp = drop_info[eid]
                cands = [(nx - 14.0, ny + 3.5, "end"), (bx, py_p - 11.5, banc), (bx, ny + 15.0, banc)] if dp >= 14.0 else [(bx, py_p - 11.5, banc), (bx, ny + 15.0, banc), (nx - 14.0, ny + 3.5, "end")]
            elif ny > py0 + 18.0:
                cands = [(bx, ny - 11.5, banc), (bx, ny + 15.0, banc), (bx, ny - 19.5, banc), (bx, ny + 25.5, banc), (nx - 14.0, ny + 3.5, "end"), (nx + 14.0, ny + 3.5, "start")]
            else:
                cands = [(bx, ny + 17.5, banc), (bx, ny + 27.5, banc), (nx + 12.0, ny + 3.5, "start"), (bx, ny - 10.5, banc), (nx - 12.0, ny + 3.5, "end")]
            best = None
            for cx_c, cy_c, canc in cands:
                box = _label_box(cx_c, cy_c, canc, fsz, vtxt)
                dx_s = ((px0 + 1.0) - box[0]) if box[0] < px0 + 1.0 else (((px1 - 1.0) - box[2]) if box[2] > px1 - 1.0 else 0.0)
                if dx_s:
                    cx_c, box = cx_c + dx_s, (box[0] + dx_s, box[1], box[2] + dx_s, box[3])
                pbox = (box[0] - 1.5, box[1] - 1.5, box[2] + 1.5, box[3] + 1.5)
                pen = (150 if box[3] > py1 + 4.0 else 0) + (150 if box[1] < py0 - 11.0 else 0) + sum(100 for seg in segs if _seg_hits_box(*seg, *pbox)) + sum(80 for mb in mboxes if not (box[2] < mb[0] or mb[2] < box[0] or box[3] < mb[1] or mb[3] < box[1])) + sum(100 for pb in placed if not (pbox[2] < pb[0] or pb[2] < pbox[0] or pbox[3] < pb[1] or pb[3] < pbox[1]))
                if best is None or pen < best[0]:
                    best = (pen, cx_c, cy_c, canc, box)
                    if pen == 0:
                        break
            assert best is not None
            _, lx, ly_t, lanc, lbox = best
            placed.append(lbox)
            lines.extend([_rect(lbox[0], lbox[1], lbox[2] - lbox[0], lbox[3] - lbox[1], "#0D1629", rx=3.0, opacity=0.92), _txt(lx, ly_t, vtxt, size=fsz, fill=vcol, weight=700, anchor=lanc, family=FONT_MONO)])
        if extra_note:
            lines.append(_txt(cx + cw - 16.0, cy + ch - 10.0, extra_note, size=8.9, fill=THEME["muted"], anchor="end", family=FONT_MONO))

    _draw_track_card(24.0, 82.0, title="Voice Track · BanglaASR PER (↓)", subtitle="Multi-locale bn-IN + bn-BD Safe-INT8 (440-tok untruncated)", accent=THEME["voice"], badge_text=f"{v_best:.2f}% Voice vs {v_human_per:.2f}% Human", track_rows=by_track["voice"], y_lo=3.5, y_hi=11.5, y_ticks=(4.0, 6.0, 8.0, 10.0), ref_line=(v_human_per, f"Human Studio Ref {v_human_per:.2f}%"), extra_note="Pro 5.00% · Lite 6.02% · 9.13/9.95 MB")
    b_ear_id = _short_id(best_ear["exp_id"]) if best_ear else _short_id(str(e1.get("experiment_id") or "EXP-EAR-007"))
    _draw_track_card(558.0, 82.0, title="Ear Track · Streaming INT8 CER (↓)", subtitle=f"SUBAK.KO bn-BD streaming CER (Pre-Norm ALiBi + {ear_hours:.1f}h + Beam-8)", accent=THEME["ear"], badge_text=f"{e_delta:.2f} pp Ear", track_rows=by_track["ear"], y_lo=0.0, y_hi=108.0, y_ticks=(0.0, 25.0, 50.0, 75.0, 100.0), extra_note=f"E-001 collapse -> {b_ear_id} {e_sub_cer:.2f}% BD / {e_ind_cer:.2f}% IN")
    _draw_track_card(24.0, 274.0, title="Read Track · Print & Hand CER (↓)", subtitle="DBNet-Lite + SVTR-LCNet (6.19 MB · 0 SGM · 0 ConvInteger)", accent=THEME["read"], badge_text=f"{r_hand - r_tess_hd:.2f} pp vs Tesseract", track_rows=by_track["read"], y_lo=1.8, y_hi=3.2, y_ticks=(2.0, 2.4, 2.8, 3.2), extra_note=f"Handwritten BN-HTRd: {r_hand:.2f}% vs Tesseract {r_tess_hd:.2f}%")
    _draw_track_card(558.0, 274.0, title="Sense Track · 10-Mode & Dialect Mastery", subtitle="Expanded 4-mode v0.3 -> 10-mode v2.0 (612k rows, 0 leakage)", accent=THEME["sense"], badge_text=f"{s_reg_acc:.2f}% Dialect ID", track_rows=by_track["sense"], y_lo=8.0, y_hi=25.0, y_ticks=(10.0, 15.0, 20.0, 25.0), extra_per_node={"EXP-SENSE-000": "84.2% ID", "EXP-SENSE-001": "86.0% ID", "EXP-SENSE-003": "85.2% ID"}, extra_note="S-001 promoted: 10 modes + 86.0% ID record + 2.32% <punct>")

    sy, tcols = 466.0, {"voice": THEME["voice_hi"], "sense": THEME["sense_hi"], "ear": THEME["ear_hi"], "read": THEME["read_hi"]}
    lines.extend([*_glass_panel(24.0, sy, 1052.0, 78.0, accent=THEME["cyan"], fill_opacity=0.92), _txt(40.0, sy + 19.0, "CHRONOLOGICAL AUTORESEARCH LEDGER (autoresearch/results.tsv)", size=10.0, fill=THEME["cyan"], weight=800, family=FONT_MONO, letter_spacing=1.0), _txt(1060.0, sy + 19.0, f"{n_total} RUNS LOGGED", size=9.5, fill=THEME["muted"], anchor="end", family=FONT_MONO), _line(64.0, sy + 48.0, 1036.0, sy + 48.0, THEME["border_hi"], w=1.6)])
    for i, row in enumerate(rows):
        tx, st = (64.0 + (i / max(1, n_total - 1)) * 972.0 if n_total > 1 else 550.0), row.get("status", "")
        if st == "KEEP":
            lines.extend([_circle(tx, sy + 48.0, 7.5, THEME["sense"], opacity=0.22), _circle(tx, sy + 48.0, 4.4, THEME["sense_hi"], stroke=THEME["card"], sw=1.2)])
        elif st == "BASELINE":
            lines.append(_diamond(tx, sy + 48.0, 5.2, THEME["card"], stroke=THEME["slate"], sw=1.8))
        else:
            lines.extend(_x_marker(tx, sy + 48.0, 3.6, THEME["discard"], sw=1.7))
        lines.extend([_txt(tx, sy + 36.0, _short_id(row.get("exp_id", "")), size=8.8, fill=tcols.get((row.get("track") or "").strip().lower(), THEME["silver"]), weight=700, anchor="middle", family=FONT_MONO), _txt(tx, sy + 67.0, f"{_f(row.get('primary_val')):.1f}%", size=8.5, fill=THEME["muted"], anchor="middle", family=FONT_MONO)])
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_multimodal_pipeline_svg(ctx: dict[str, Any]) -> str:
    v2, reeval, s2, e1, r1, wc = ctx["voice_v2"], ctx["voice_v2_reeval"], ctx["sense_v2"], ctx["ear_v1"], ctx["read_v1"], ctx["wave_c"]
    ear_rev, ear_mb, ear_ms, ear_cache = str(e1.get("revision") or "v1.3"), _f((e1.get("onnx_export") or {}).get("size_mb"), 23.31), _f(e1.get("cpu_1t_chunk_320ms_latency_ms"), 8.44), _f(e1.get("cache_ram_mb"), 1.01)
    e_b8 = e1.get("benchmarks_streaming_int8_beam8") or e1.get("benchmarks_streaming_int8") or {}
    ear_in, ear_bd = _f((e_b8.get("indictts_in_test") or {}).get("cer_pct"), 12.44), _f((e_b8.get("subakko_bd_test") or {}).get("cer_pct"), 16.59)
    s_exp = s2.get("onnx_export") or {}
    s_toks, s_enc, s_dec, s_tot = _f(s_exp.get("cpu_1t_tokens_per_sec"), 90.2), _f(s_exp.get("encoder_mb"), 21.16), _f(s_exp.get("decoder_mb"), 26.97), _f(s_exp.get("total_mb"), 48.13)
    s_reg_acc, s_fix_cer = _f(((s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"), 86.00), _f(((s2.get("benchmarks") or {}).get("asr_fix") or {}).get("cer_pct"), 5.52)
    v_l_mb, v_p_mb, v_rtf, v_p_per = _f(((v2.get("lite_v2") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.13), _f(((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("onnx_safe_int8_mb"), 9.95), _f((reeval.get("cpu_1t_rtf") or {}).get("lite_v2_safe_int8"), 42.01), _f((((reeval.get("bangla_asr_untruncated") or {}).get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct"), 5.00)
    r_exp, r_int8 = r1.get("onnx_export") or {}, r1.get("benchmarks_int8") or {}
    r_det_mb, r_rec_mb, r_det_ms, r_iou, r_sgm = _f(r_exp.get("det_bytes"), 1505779) / 1e6, _f(r_exp.get("rec_bytes"), 4688970) / 1e6, _f(r1.get("cpu_1t_det_512_ms"), 33.41), _f((r1.get("det_training") or {}).get("val_mask_iou"), 0.9126), int(r_exp.get("sgm_nodes", 0))
    r_pr, r_hd, r_ui, r_pg_ms = _f((r_int8.get("printed_multifont") or {}).get("cer_pct"), 2.14), _f((r_int8.get("bn_htrd_handwritten") or {}).get("cer_pct"), 19.27), _f((r_int8.get("ui_screenshots") or {}).get("cer_pct"), 1.70), _f(r1.get("cpu_1t_page_10lines_total_ms"), 164.41)
    wc_ear_rtf, wc_read = _f(((wc.get("cross_modal_ear_to_sense") or {}).get("subakko_bd_test") or {}).get("combined_rtf"), 0.1209), (wc.get("cross_modal_read_to_sense") or {}).get("printed_multifont") or {}
    wc_bp, wc_thr, wc_conf, wc_lms = _f(wc_read.get("bypass_rate_pct"), 90.0), _f(wc_read.get("conf_threshold"), 0.92), _f(wc_read.get("mean_conf"), 0.9503), _f(wc_read.get("total_ms_per_line"), 57.07)
    audit = (wc.get("four_modality_smoke_latency") or {}).get("onnx_audit") or {}
    n_shards, max_shard, n_ci = int(audit.get("file_count", 7)), _f(audit.get("max_file_mb"), 26.97), int(audit.get("total_conv_integer", 0))

    lines = _canvas_open(1100, 500, "Shobdo v1.0 end-to-end local offline multimodal Speech-to-Speech and Document-to-Speech pipelines", orbs=[(240, 140, 200, "url(#orbAmber)"), (880, 140, 200, "url(#orbCrimson)"), (280, 390, 210, "url(#orbSapphire)"), (760, 390, 200, "url(#orbEmerald)")])
    lines.extend([_txt(28.0, 34.0, "Shobdo v1.0 End-to-End Local Multimodal Architecture", size=19.0, weight=800), _txt(28.0, 55.0, "Both offline Bangla chains verified via Wave C cross-modal telemetry · Zero cloud APIs · Every ONNX shard strictly <30 MB", size=12.0, fill=THEME["muted"])])

    def _draw_lane(ly: float, lh: float, accent: str, title: str, px: float, pw: float, ptxt: str, pcol: str, stages: list[tuple[float, float, str, str, list[tuple[str, str]], bool, float | None, str | None, str | None]]) -> float:
        col_bg = THEME["sense"] if pcol == THEME["sense_hi"] else THEME["read"]
        lines.extend([*_glass_panel(24.0, ly, 1052.0, lh, accent=accent, rx=13.0, fill_opacity=0.88), _txt(42.0, ly + 23.0, title, size=11.0, fill=pcol if pcol != THEME["sense_hi"] else THEME["ear_hi"], weight=800, family=FONT_MONO, letter_spacing=0.9), *_pill(px, ly + 9.0, pw, 21.0, ptxt, fg=pcol, bg=col_bg, border=col_bg, size=9.2)])
        sy, sh = ly + 38.0, 86.0
        for sx, sw, s_acc, s_ttl, s_rows, dashed, ax2, acol, albl in stages:
            lines.extend([_rect(sx, sy, sw, sh, THEME["card_hi"], rx=9.0, stroke=s_acc, sw=1.25, dash="5,3" if dashed else None, opacity=0.96), _rect(sx + 10.0, sy, min(60.0, sw * 0.45), 3.0, s_acc, rx=1.5), _txt(sx + 11.0, sy + 21.0, s_ttl, size=11.0, fill=s_acc, weight=800), *(_txt(sx + 11.0, sy + 39.0 + ri * 15.0, rt, size=9.4, fill=rcol, family=FONT_MONO if ri == 0 else FONT_SANS) for ri, (rt, rcol) in enumerate(s_rows))])
            if ax2 is not None and acol is not None:
                lines.extend(_p_arrow_h(sx + sw, ax2, sy + 43.0, acol, head=7.5))
                if albl:
                    lines.append(_txt((sx + sw + ax2) / 2.0, sy + 36.0, albl, size=8.8, fill=acol, weight=700, anchor="middle", family=FONT_MONO))
        return sy + sh

    _draw_lane(74.0, 138.0, THEME["ear"], "LANE 1 · SPEECH-TO-DIALECT / REPAIR-TO-SPEECH", 842.0, 218.0, f"EAR+SENSE {wc_ear_rtf:.2f}x RTF · 0 LEAKAGE", THEME["sense_hi"], [
        (40.0, 116.0, THEME["ear_soft"], "16 kHz Mic", [("PCM 320 ms", THEME["ink"]), ("80-bin HTK Mel", THEME["muted"]), ("Windowed FIR", THEME["muted"])], False, 180.0, THEME["ear_hi"], None),
        (180.0, 180.0, THEME["ear_hi"], f"Shobdo Ear {ear_rev}", [(f"{ear_mb:.2f} MB · {ear_ms:.2f} ms/320ms", THEME["ink"]), (f"{ear_cache:.2f} MB cache · Beam-8", THEME["silver"]), (f"IN {ear_in:.2f}% / BD {ear_bd:.2f}% CER", THEME["muted"])], False, 384.0, THEME["violet"], None),
        (384.0, 134.0, THEME["violet"], "Script Router", [("<fix> <dialect>", THEME["ink"]), ("<mix> <punct>", THEME["silver"]), ("Auto Script Gate", THEME["muted"])], False, 542.0, THEME["sense_hi"], None),
        (542.0, 178.0, THEME["sense_hi"], "Shobdo Sense v2.0", [(f"10 Modes · {s_toks:.1f} tok/s", THEME["ink"]), (f"{s_tot:.2f} MB ({s_enc:.1f}+{s_dec:.1f})", THEME["silver"]), (f"{s_reg_acc:.2f}% Dialect ID", THEME["muted"])], False, 744.0, THEME["voice_hi"], None),
        (744.0, 172.0, THEME["voice_hi"], "Shobdo Voice v2.0", [(f"{v_l_mb:.2f} MB · {v_rtf:.0f}x 1T RT", THEME["ink"]), (f"{v_p_per:.2f}% Pro PER ({v_p_mb:.2f} MB)", THEME["silver"]), ("bn-BD + bn-IN FiLM", THEME["muted"])], False, 940.0, THEME["voice_hi"], None),
        (940.0, 120.0, THEME["voice_soft"], "24 kHz Audio", [("Source-Filter", THEME["ink"]), ("DSP Polish", THEME["silver"]), ("0 Neural Voc", THEME["muted"])], False, None, None, None),
    ])
    for bx in (350.0, 550.0, 750.0):
        lines.extend([_line(bx, 212.0, bx, 228.0, THEME["border_hi"], w=1.5, dash="3,3", opacity=0.85), _line(bx, 270.0, bx, 286.0, THEME["border_hi"], w=1.5, dash="3,3", opacity=0.85), _diamond(bx, 212.0, 3.2, THEME["cyan"]), _diamond(bx, 286.0, 3.2, THEME["cyan"])])
    lines.extend([*_pill(24.0, 234.0, 156.0, 30.0, f"{n_shards} SHARDS · MAX {max_shard:.2f} MB", fg=THEME["read_hi"], bg=THEME["read"], border=THEME["read_hi"], size=9.2), *_pill(192.0, 228.0, 716.0, 42.0, f"100% On-Device · Browser WASM · Python · Node · Android · {n_ci} ConvInteger", fg=THEME["ink"], bg=THEME["sense"], border=THEME["sense_hi"], size=12.5, weight=800, mono=False, bg_opacity=0.25), *_pill(920.0, 234.0, 156.0, 30.0, f"{r_sgm} SGM · 0 CLOUD CALLS", fg=THEME["ear_hi"], bg=THEME["ear"], border=THEME["ear_hi"], size=9.2)])
    sy2_bot = _draw_lane(286.0, 194.0, THEME["read"], "LANE 2 · DOCUMENT / PHOTO-TO-SPEECH (CONFIDENCE-GATED OCR)", 772.0, 288.0, f"{wc_bp:.0f}% BYPASS · {wc_lms:.1f} ms/LINE · {r_pg_ms:.1f} ms/PG", THEME["read_hi"], [
        (40.0, 112.0, THEME["read_soft"], "Image / Canvas", [("16 MP Guard", THEME["ink"]), ("10 MB Cap", THEME["silver"]), ("Py/JS Parity", THEME["muted"])], False, 174.0, THEME["read_hi"], None),
        (174.0, 148.0, THEME["read_hi"], "DBNet-Lite", [(f"{r_det_mb:.2f} MB · {r_det_ms:.1f} ms", THEME["ink"]), (f"Mask IoU {r_iou:.3f}", THEME["silver"]), ("y=1.9 Kar Unclip", THEME["muted"])], False, 346.0, THEME["cyan"], None),
        (346.0, 196.0, THEME["cyan"], "SVTR-LCNet", [(f"{r_rec_mb:.2f} MB · {r_sgm} SGM", THEME["ink"]), (f"{r_pr:.2f}% Print / {r_hd:.2f}% Hand", THEME["silver"]), (f"{r_ui:.2f}% UI · 188 NFC CTC", THEME["muted"])], False, 564.0, THEME["sense_hi"], None),
        (564.0, 156.0, THEME["sense_hi"], f"{wc_thr:.2f} NFC/Conf Gate", [(f"{wc_bp:.0f}% Fast Bypass", THEME["ink"]), (f"Mean Conf {wc_conf:.3f}", THEME["silver"]), (f"<{wc_thr:.2f} -> <fix>", THEME["muted"])], False, 744.0, THEME["ear_hi"], f"{100.0 - wc_bp:.0f}%"),
        (744.0, 146.0, THEME["sense"], "Sense <fix>", [(f"{100.0 - wc_bp:.0f}% Routed Lines", THEME["ink"]), (f"{s_fix_cer:.2f}% Repair CER", THEME["silver"]), ("Pure-INT8 Fix", THEME["muted"])], True, 914.0, THEME["voice_hi"], None),
        (914.0, 146.0, THEME["voice_hi"], "Voice v2.0", [(f"{v_l_mb:.2f} MB · {v_rtf:.0f}x RT", THEME["ink"]), ("24 kHz Speech", THEME["silver"]), ("Offline Read-Aloud", THEME["muted"])], False, None, None, None),
    ])
    arc_y = sy2_bot + 38.0
    bypass_d = f"M642.0,{sy2_bot:.1f} Q642.0,{arc_y:.1f} 814.5,{arc_y:.1f} Q987.0,{arc_y:.1f} 987.0,{sy2_bot + 5.0:.1f}"
    lines.extend([f'  <path d="{bypass_d}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="5.5" opacity="0.16"/>', f'  <path d="{bypass_d}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="2.1" stroke-dasharray="6,3"/>', f'  <polygon points="987.0,{sy2_bot + 1.0:.1f} 982.5,{sy2_bot + 8.5:.1f} 991.5,{sy2_bot + 8.5:.1f}" fill="{THEME["sense_hi"]}"/>', *_pill(694.0, arc_y - 11.0, 242.0, 21.0, f"{wc_bp:.0f}% HIGH-CONF BYPASS (conf >= {wc_thr:.2f})", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.2, bg_opacity=0.28, solid_bg=THEME["card"]), "</svg>\n"])
    return "\n".join(lines)


def render_dialect_map_and_modes_svg(ctx: dict[str, Any]) -> str:
    s2, wc_sense = ctx["sense_v2"], (ctx["wave_c"].get("four_modality_smoke_latency") or {}).get("sense") or {}
    s_exp, s_pm, benches, nb = s2.get("onnx_export") or {}, _f(s2.get("params"), 45257734) / 1e6, s2.get("benchmarks") or {}, s2.get("new_modes_v2_benchmarks") or {}
    s_tot, s_enc, s_dec, s_toks, s_tr_n = _f(s_exp.get("total_mb"), 48.13), _f(s_exp.get("encoder_mb"), 21.16), _f(s_exp.get("decoder_mb"), 26.97), _f(s_exp.get("cpu_1t_tokens_per_sec"), 90.2), int(((s2.get("dataset") or {}).get("totals") or {}).get("train", 612000))
    vash = benches.get("vashantor_dialect_bn") or {}
    by_reg, e2e_ov, l2_ov, l2_reg, pm_ms = vash.get("by_region") or {}, _f(vash.get("region_acc_pct"), 86.00), _f(s2.get("loop2_region_id_acc_pct"), 85.73), s2.get("loop2_region_per_region_pct") or {}, wc_sense.get("per_mode_mean_ms") or {}
    lines = _canvas_open(1100, 480, "Shobdo Sense v2.0 5-region Bangladesh dialect polar radar and 10-mode capability matrix", orbs=[(260, 260, 220, "url(#orbEmerald)"), (840, 220, 240, "url(#orbSapphire)")])
    lines.extend([_txt(28.0, 34.0, "Shobdo Sense v2.0 - Bangladesh Dialect Mastery & 10-Mode Matrix", size=19.0, weight=800), _txt(28.0, 54.0, f"{s_pm:.2f}M params · {s_tot:.2f} MB Pure-INT8 ({s_enc:.2f}+{s_dec:.2f} MB) · {s_toks:.1f} tok/s · {s_tr_n:,} de-leaked rows", size=12.0, fill=THEME["muted"]), *_glass_panel(24.0, 72.0, 494.0, 386.0, accent=THEME["sense_hi"], rx=13.0, fill_opacity=0.92), _txt(42.0, 97.0, "5-REGION DIALECT POLAR RADAR", size=11.5, weight=800, family=FONT_MONO, letter_spacing=0.8), *_pill(352.0, 83.0, 150.0, 21.0, f"E2E {e2e_ov:.1f}% · L2 {l2_ov:.1f}%", fg=THEME["sense_hi"], bg=THEME["sense"], border=THEME["sense_hi"], size=9.2)])

    rcx, rcy, rad = 271.0, 266.0, (lambda pct: ((max(30.0, min(100.0, pct)) - 30.0) / 70.0) * 108.0)
    for rp in (40.0, 60.0, 80.0, 100.0):
        rr, ey = rad(rp), rcy + rad(rp) * math.cos(math.radians(36.0))
        lines.extend([f'  <polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in (_polar_xy(rcx, rcy, rr, i, 5) for i in range(5)))}" fill="none" stroke="{THEME["grid"]}" stroke-width="1.0" opacity="0.9"/>', _txt(rcx, ey - 3.0 if rp <= 60.0 else ey + 10.0, f"{int(rp)}%", size=8.2, fill=THEME["dim"], anchor="middle", family=FONT_MONO)])
    for i in range(5):
        lines.append(_line(rcx, rcy, *_polar_xy(rcx, rcy, 108.0, i, 5), THEME["grid"], w=1.0, opacity=0.85))
    e2e_pts, l2_pts, reg_m = [], [], []
    for i, reg in enumerate(("Barishal", "Mymensingh", "Noakhali", "Sylhet", "Chittagong")):
        ev, cv = _f((by_reg.get(reg) or {}).get("region_acc_pct"), 80.0), _f((by_reg.get(reg) or {}).get("cer_pct"), 18.0)
        lv = _f(l2_reg.get(reg), ev)
        e2e_pts.append(_polar_xy(rcx, rcy, rad(ev), i, 5))
        l2_pts.append(_polar_xy(rcx, rcy, rad(lv), i, 5))
        reg_m.append((reg, ev, lv, cv))
    lines.extend([f'  <polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in e2e_pts)}" fill="{THEME["sense"]}" fill-opacity="0.24" stroke="{THEME["sense_hi"]}" stroke-width="2.4"/>', f'  <polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in l2_pts)}" fill="{THEME["ear"]}" fill-opacity="0.10" stroke="{THEME["ear_hi"]}" stroke-width="1.9" stroke-dasharray="5,3"/>'])
    for ex, ey in e2e_pts:
        lines.extend(_p_glow_dot(ex, ey, 4.2, THEME["sense_hi"], ring_fill=THEME["card"]))
    for lxp, lyp in l2_pts:
        lines.append(_diamond(lxp, lyp, 4.0, THEME["ear_hi"], stroke=THEME["card"], sw=1.0))
    for (reg, ev, lv, cv), (tx, ty, anc) in zip(reg_m, ((rcx, 126.0, "middle"), (392.0, 220.0, "start"), (344.0, 366.0, "start"), (198.0, 366.0, "end"), (150.0, 220.0, "end"))):
        lines.extend([_txt(tx, ty, reg, size=11.5, weight=800, anchor=anc), _txt(tx, ty + 14.0, f"ID {ev:.1f}% · L2 {lv:.1f}%", size=9.2, fill=THEME["sense_hi"], family=FONT_MONO, weight=600, anchor=anc), _txt(tx, ty + 27.0, f"CER {cv:.2f}%", size=9.0, fill=THEME["silver"], family=FONT_MONO, anchor=anc)])
    lines.extend([_circle(48.0, 436.5, 4.2, THEME["sense_hi"]), _txt(58.0, 440.0, f"E2E Region ID ({e2e_ov:.2f}%)", size=9.8, fill=THEME["silver"], family=FONT_MONO), _diamond(248.0, 436.5, 4.2, THEME["ear_hi"]), _txt(258.0, 440.0, f"Loop-2 Aux Head ({l2_ov:.2f}%)", size=9.8, fill=THEME["ear_hi"], family=FONT_MONO)])

    rx, ry, rw = 532.0, 72.0, 544.0
    lines.extend([*_glass_panel(rx, ry, rw, 386.0, accent=THEME["read_hi"], rx=13.0, fill_opacity=0.92), _txt(rx + 18.0, ry + 25.0, "10-MODE UNIFIED CAPABILITY MATRIX", size=11.5, weight=800, family=FONT_MONO, letter_spacing=0.8), *_pill(rx + rw - 174.0, ry + 11.0, 158.0, 21.0, "LIVE CHRF2 & CER TELEMETRY", fg=THEME["read_hi"], bg=THEME["read"], border=THEME["read_hi"], size=9.0), *(_txt(rx + ho, 117.0, ht, size=8.8, fill=THEME["dim"], weight=700, family=FONT_MONO) for ho, ht in ((18.0, "MODE"), (102.0, "TASK & EXAMPLE"), (302.0, "CHRF2 (0-100)"), (408.0, "LIVE METRIC"))), _line(rx + 14.0, 123.0, rx + rw - 14.0, 123.0, THEME["border"], w=0.9)])
    bn_m, mix_m, fix_m = benches.get("banglatlit_bn") or {}, benches.get("code_mix") or {}, benches.get("asr_fix") or {}
    rom_m, nrm_m, g2p_m, en_m, reg_m, pnc_m = nb.get("<roman>") or {}, nb.get("<norm>") or {}, nb.get("<g2p>") or {}, nb.get("<en>") or {}, nb.get("<register>") or {}, nb.get("<punct>") or {}
    for idx, (tag, col, desc, chrf2, stxt) in enumerate((
        ("<bn>", THEME["sense_hi"], "Banglish → আমি বাংলায়", _f(bn_m.get("chrf2"), 68.26), f"CER {_f(bn_m.get('cer_pct'), 16.41):.2f}% · {_f(bn_m.get('chrf2'), 68.26):.1f}"),
        ("<mix>", THEME["cyan"], "Code-Mix → office-এ কাজ", _f(mix_m.get("chrf2"), 69.96), f"CER {_f(mix_m.get('cer_pct'), 17.09):.2f}% · {_f(mix_m.get('chrf2'), 69.96):.1f}"),
        ("<dialect>", THEME["sense"], "5-Region → [Sylhet] Std+EN", _f(vash.get("chrf2"), 70.00), f"ID {e2e_ov:.1f}% · {_f(vash.get('chrf2'), 70.00):.1f}"),
        ("<fix>", THEME["read_hi"], "Repair → সকালে বাড়ি যাব", _f(fix_m.get("chrf2"), 89.47), f"CER {_f(fix_m.get('cer_pct'), 5.52):.2f}% · {_f(fix_m.get('chrf2'), 89.47):.1f}"),
        ("<roman>", THEME["violet"], "Romanize → ami banglay", _f(rom_m.get("chrf2"), 15.21), f"chrF2 {_f(rom_m.get('chrf2'), 15.21):.1f} · {_f(pm_ms.get('<roman>'), 138.1):.0f}ms"),
        ("<norm>", THEME["ear_hi"], "Verbalize → আট হাজার টাকা", _f(nrm_m.get("chrf2"), 61.45), f"CER {_f(nrm_m.get('cer_pct'), 27.52):.2f}% · {_f(nrm_m.get('chrf2'), 61.45):.1f}"),
        ("<g2p>", THEME["voice_hi"], "Bangla G2P → b a N l a", _f(g2p_m.get("chrf2"), 34.29), f"chrF2 {_f(g2p_m.get('chrf2'), 34.29):.1f} · {_f(pm_ms.get('<g2p>'), 325.8):.0f}ms"),
        ("<en>", THEME["read_soft"], "Translate → Bangla to EN", _f(en_m.get("chrf2"), 18.99), f"chrF2 {_f(en_m.get('chrf2'), 18.99):.1f} · {_f(pm_ms.get('<en>'), 98.1):.0f}ms"),
        ("<register>", THEME["ear_soft"], "Register → সাধু ↔ চলিত", _f(reg_m.get("chrf2"), 25.16), f"chrF2 {_f(reg_m.get('chrf2'), 25.16):.1f} · {_f(pm_ms.get('<register>'), 130.8):.0f}ms"),
        ("<punct>", THEME["sense_soft"], "Punctuate → তুমি যাবে?", _f(pnc_m.get("chrf2"), 92.61), f"CER {_f(pnc_m.get('cer_pct'), 2.32):.2f}% · {_f(pnc_m.get('chrf2'), 92.61):.1f}"),
    )):
        rr = 130.0 + idx * 31.8
        if idx % 2 == 0:
            lines.append(_rect(rx + 12.0, rr - 2.0, rw - 24.0, 27.0, THEME["card_hi"], rx=6.0, opacity=0.55))
        lines.extend([*_pill(rx + 16.0, rr + 2.0, 78.0, 19.0, tag, fg=col, bg=col, border=col, size=9.2, bg_opacity=0.16), _txt(rx + 102.0, rr + 15.0, desc, size=9.8, fill=THEME["silver"]), _rect(rx + 302.0, rr + 7.0, 96.0, 9.0, THEME["grid"], rx=4.5), _rect(rx + 302.0, rr + 7.0, max(4.0, min(96.0, (chrf2 / 100.0) * 96.0)), 9.0, col, rx=4.5, opacity=0.92), _txt(rx + 408.0, rr + 15.0, stxt, size=9.0, family=FONT_MONO)])
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_mechanistic_xray_svg(ctx: dict[str, Any]) -> str:
    iv2, v2, s2, e1 = ctx["inside_v2"], ctx["voice_v2"], ctx["sense_v2"], ctx["ear_v1"]
    vi = iv2.get("voice") or {}
    sweep, paradox, v2_ls = vi.get("layer_lesion_sweep") or [], vi.get("lesion_paradox") or {}, v2.get("lesion_sweep") or {}
    base_p = _f((paradox.get("full_v02") or {}).get("per_pct"), 10.99)
    attn_d, ffn_d = _f((paradox.get("mute_all_5_acoustic_attentions") or {}).get("per_pct"), 12.27) - base_p, _f((paradox.get("mute_acoustic_1_to_3_conv_ffn") or {}).get("per_pct"), 20.22) - base_p
    ret_d = _f((((v2_ls.get("ablations") or {}).get("mute_encoder_attentions") or {}).get("contrast_accuracy_pct") or {}).get("retroflex_d"), 52.94) - _f(((v2_ls.get("baseline") or {}).get("contrast_accuracy_pct") or {}).get("retroflex_d"), 88.24)
    cka_steps = (iv2.get("sense_v2_interp") or {}).get("loop_cka_steps") or (s2.get("interpretability") or {}).get("loop_cka_steps") or []
    l2_acc, loop_ab = _f(s2.get("loop2_region_id_acc_pct"), 85.73), ((s2.get("advanced_ablations") or {}).get("loop_depth_ablation")) or []
    ei = iv2.get("ear_v1_interp") or e1.get("interpretability") or {}
    e_fr, e_bl, e_sp, e_par = int(ei.get("frames", 203)), _f(ei.get("blank_ratio"), 0.9064) * 100.0, ei.get("spike_frames") or [], _f(e1.get("streaming_parity_max_err"), 1.7166e-05)
    ranks = (iv2.get("voice_v2_interp") or {}).get("weight_effective_ranks") or ((v2.get("voice_v2_verification") or {}).get("interpretability") or {}).get("weight_effective_ranks") or {}

    lines = _canvas_open(1100, 520, "Shobdo 4-family mechanistic interpretability X-ray covering Voice lesions, Sense CKA, Ear CTC spikes, and Voice SVD ranks", orbs=[(190, 170, 210, "url(#orbCrimson)"), (880, 170, 210, "url(#orbEmerald)"), (210, 420, 200, "url(#orbAmber)"), (880, 420, 210, "url(#orbSapphire)")], defs_extra=[_grad_lin("ckaFill", [("0%", "#10B981", 0.34), ("100%", "#10B981", 0.02)], y2="100%"), _grad_lin("pivotBand", [("0%", "#A78BFA", 0.24), ("100%", "#10B981", 0.06)], y2="100%")])
    lines.extend([_txt(28.0, 34.0, "Shobdo 4-Family Mechanistic Interpretability X-Ray", size=19.0, weight=800), _txt(28.0, 54.0, "Causal sublayer lesions, looped-encoder linear CKA geometry, CTC spike sparsity & Roy-Vetterli SVD effective rank spectrum", size=12.0, fill=THEME["muted"])])

    pw, ph_t, ph_b = 518.0, 212.0, 204.0
    p1x, p1y = 24.0, 74.0
    _xray_header(lines, p1x, p1y, pw, ph_t, THEME["voice"], "1. VOICE ACOUSTIC ATTENTION PARADOX", 130.0, "22-POINT LESION SWEEP", THEME["voice_hi"], THEME["voice"], THEME["voice_hi"])
    for px_o, bw_p, lbl, pcol in ((16.0, 148.0, f"Acous Attn: {attn_d:+.2f} pp", THEME["sense_hi"]), (170.0, 152.0, f"Conv+FFN: {ffn_d:+.2f} pp", THEME["voice_hi"]), (328.0, 174.0, f"retroflex_d: {ret_d:+.2f} pp", THEME["violet"])):
        lines.extend(_pill(p1x + px_o, p1y + 36.0, bw_p, 20.0, lbl, fg=pcol, bg=THEME["sense"] if pcol == THEME["sense_hi"] else (THEME["voice"] if pcol == THEME["voice_hi"] else THEME["violet"]), border=pcol, size=9.0))
    gx0, gx1, gy0, gy1 = p1x + 48.0, p1x + pw - 18.0, p1y + 68.0, p1y + ph_t - 40.0
    m1_y, step_x, ac_i = (lambda v: gy1 - (max(-1.6, min(1.6, v)) + 1.6) / 3.2 * (gy1 - gy0)), (gx1 - gx0) / max(1, len(sweep)), next((i for i, r in enumerate(sweep) if r.get("stack") == "Acoustic"), 6)
    lines.extend([_rect(gx0 + ac_i * step_x - 2.0, gy0, gx1 - (gx0 + ac_i * step_x) + 2.0, gy1 - gy0, THEME["voice"], rx=4.0, opacity=0.09), _txt(gx1 - 8.0, gy0 + 14.0, "Acoustic Stack (A0-A4)", size=8.3, fill=THEME["voice_soft"], anchor="end", family=FONT_MONO)])
    for tv in (-1.5, 0.0, 1.5):
        ty = m1_y(tv)
        lines.extend([_line(gx0, ty, gx1, ty, THEME["silver"] if tv == 0.0 else THEME["grid"], w=1.1 if tv == 0.0 else 0.8, opacity=0.75), _txt(gx0 - 6.0, ty + 3.0, f"{tv:+.1f}", size=8.5, fill=THEME["dim"], anchor="end", family=FONT_MONO)])
    y_zero = m1_y(0.0)
    for i, row in enumerate(sweep):
        bx, bw_r, ay, fy, stk = gx0 + i * step_x + step_x * 0.16, max(4.0, step_x * 0.30), m1_y(_f(row.get("attn_delta_per"))), m1_y(_f(row.get("ffn_delta_per"))), str(row.get("stack", ""))[:1]
        lines.extend([_rect(bx, min(ay, y_zero), bw_r, max(1.5, abs(ay - y_zero)), THEME["voice_hi"], rx=1.5, opacity=0.90), _rect(bx + bw_r + 2.0, min(fy, y_zero), bw_r, max(1.5, abs(fy - y_zero)), THEME["cyan"], rx=1.5, opacity=0.90), _txt(bx + bw_r, gy1 + 12.0, f"{stk}{row.get('block', i)}", size=8.4, fill=THEME["voice_soft"] if stk == "A" else THEME["muted"], anchor="middle", family=FONT_MONO)])
    lines.extend([_rect(p1x + 18.0, p1y + ph_t - 18.0, 9.0, 9.0, THEME["voice_hi"], rx=2.0), _txt(p1x + 31.0, p1y + ph_t - 10.0, "Self-Attn Mute (ΔPER pp)", size=9.0, fill=THEME["silver"]), _rect(p1x + 190.0, p1y + ph_t - 18.0, 9.0, 9.0, THEME["cyan"], rx=2.0), _txt(p1x + 203.0, p1y + ph_t - 10.0, "Conv+FFN Mute (ΔPER pp)", size=9.0, fill=THEME["silver"])])

    p2x, p2y = 558.0, 74.0
    _xray_header(lines, p2x, p2y, pw, ph_t, THEME["sense_hi"], "2. SENSE LOOPED ENCODER LINEAR CKA V-DIP", 120.0, f"L2 ID {l2_acc:.2f}%", THEME["sense_hi"], THEME["sense"], THEME["sense_hi"])
    c2x0, c2x1, c2y0, c2y1 = p2x + 56.0, p2x + pw - 26.0, p2y + 52.0, p2y + ph_t - 46.0
    m2_y = lambda v: c2y1 - (max(0.925, min(1.000, v)) - 0.925) / 0.075 * (c2y1 - c2y0)
    for tv in (0.93, 0.95, 0.97, 0.99):
        ty = m2_y(tv)
        lines.extend([_line(c2x0, ty, c2x1, ty, THEME["grid"], w=0.8, opacity=0.75), _txt(c2x0 - 8.0, ty + 3.0, f"{tv:.2f}", size=8.8, fill=THEME["dim"], anchor="end", family=FONT_MONO)])
    cka_xs, cka_vals, cka_lbls = [c2x0 + 54.0, (c2x0 + c2x1) / 2.0, c2x1 - 54.0], [_f(s.get("linear_cka")) for s in cka_steps[:3]] or [0.979389, 0.944422, 0.973318], [f"Loop {s.get('from_loop')} → {s.get('to_loop')}" for s in cka_steps[:3]] or ["Loop 1 → 2", "Loop 2 → 3", "Loop 3 → 4"]
    cka_pts = [(cka_xs[i], m2_y(cka_vals[i])) for i in range(len(cka_vals))]
    lines.extend([_rect(cka_xs[1] - 58.0, c2y0, 116.0, c2y1 - c2y0, "url(#pivotBand)", rx=6.0), _txt(cka_xs[1], c2y0 + 13.0, "SEMANTIC PIVOT", size=8.8, fill=THEME["violet"], weight=800, anchor="middle", family=FONT_MONO, letter_spacing=0.8), f'  <path d="{_polyline_d([(cka_pts[0][0], c2y1), *cka_pts, (cka_pts[-1][0], c2y1)])} Z" fill="url(#ckaFill)"/>', f'  <path d="{_polyline_d(cka_pts)}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="6.0" opacity="0.16" stroke-linejoin="round"/>', f'  <path d="{_polyline_d(cka_pts)}" fill="none" stroke="{THEME["sense_hi"]}" stroke-width="2.6" stroke-linejoin="round"/>'])
    for i, ((px_c, py_c), val, lbl) in enumerate(zip(cka_pts, cka_vals, cka_lbls)):
        is_dip, col = i == 1, THEME["violet"] if i == 1 else THEME["sense_hi"]
        lines.extend([*_p_glow_dot(px_c, py_c, 6.2 if is_dip else 4.8, col, ring_fill=THEME["card"]), _txt(px_c, py_c + 20.0 if is_dip else py_c - 11.0, f"{val:.4f}", size=11.0 if is_dip else 10.2, fill=col, weight=800, anchor="middle", family=FONT_MONO), _txt(px_c, c2y1 + 15.0, lbl, size=9.6, fill=THEME["ink"] if is_dip else THEME["silver"], weight=700 if is_dip else 500, anchor="middle", family=FONT_MONO)])
    ab_items = [f"{r.get('loops')}L {float(r.get('vashantor_cer_pct', 0)):.1f}%" for r in loop_ab[:4]]
    lines.append(_txt(p2x + 18.0, p2y + ph_t - 10.0, f"Dialect CER by loop depth: {' -> '.join(ab_items)}" if len(ab_items) >= 4 else "Loop-2 pivots dialect acoustics into standard Bangla semantics", size=9.0, fill=THEME["muted"], family=FONT_MONO))

    p3x, p3y = 24.0, 300.0
    _xray_header(lines, p3x, p3y, pw, ph_b, THEME["ear_hi"], "3. EAR FC22 CTC SPIKE SPARSITY", 138.0, f"PARITY {e_par:.2e}", THEME["sense_hi"], THEME["sense"], THEME["sense_hi"])
    smap, max_tok = {int(s.get("frame", -1)): int(s.get("token_id", 0)) for s in e_sp}, max((int(s.get("token_id", 1)) for s in e_sp), default=300)
    e3x0, e3x1, e3y0, e3y1 = p3x + 36.0, p3x + pw - 22.0, p3y + 60.0, p3y + ph_b - 42.0
    base_y = e3y1 - 8.0
    lines.extend([*_pill(p3x + 16.0, p3y + 34.0, 186.0, 19.0, f"{e_bl:.2f}% BLANK ({len(smap)}/{e_fr} SPIKES)", fg=THEME["ear_hi"], bg=THEME["ear"], border=THEME["ear_hi"], size=8.6, bg_opacity=0.18, solid_bg=THEME["card"]), _rect(e3x0, e3y0, e3x1 - e3x0, e3y1 - e3y0, THEME["bg0"], rx=7.0, stroke=THEME["grid"], sw=0.9, opacity=0.82), _line(e3x0 + 6.0, base_y, e3x1 - 6.0, base_y, THEME["dim"], w=1.4, opacity=0.65)])
    for fr in range(0, e_fr, 3):
        fx = e3x0 + 8.0 + (fr / max(1, e_fr - 1)) * (e3x1 - e3x0 - 16.0)
        lines.append(_line(fx, base_y, fx, base_y - 4.0, THEME["border_hi"], w=1.0, opacity=0.55))
    for sp in e_sp:
        fx, top_y = e3x0 + 8.0 + (int(sp.get("frame", 0)) / max(1, e_fr - 1)) * (e3x1 - e3x0 - 16.0), base_y - (0.52 + 0.38 * (int(sp.get("token_id", 0)) / max(1, max_tok))) * (base_y - e3y0 - 8.0)
        lines.extend([_line(fx, base_y, fx, top_y, THEME["ear"], w=4.4, opacity=0.22, linecap="round"), _line(fx, base_y, fx, top_y, THEME["ear_hi"], w=1.9, linecap="round"), _circle(fx, top_y, 2.8, THEME["ear_soft"], stroke=THEME["bg0"], sw=0.8)])
    for ft in (0, 50, 100, 150, e_fr):
        lines.append(_txt(e3x0 + 8.0 + (min(ft, e_fr - 1) / max(1, e_fr - 1)) * (e3x1 - e3x0 - 16.0), e3y1 + 14.0, str(ft), size=8.8, fill=THEME["muted"], anchor="middle", family=FONT_MONO))
    lines.append(_txt(p3x + 18.0, p3y + ph_b - 10.0, f"Acoustic-to-BPE impulse strip (80 ms frames · {e_par:.2e} chunk-vs-offline max err)", size=9.0, fill=THEME["muted"], family=FONT_MONO))

    p4x, p4y = 558.0, 300.0
    _xray_header(lines, p4x, p4y, pw, ph_b, THEME["read_hi"], "4. VOICE v2 SVD EFFECTIVE RANK SPECTRUM", 128.0, "ROY-VETTERLI RANK %", THEME["read_hi"], THEME["read"], THEME["read_hi"])
    r4x0, r4x1, r4y0, r4y1 = p4x + 48.0, p4x + pw - 18.0, p4y + 46.0, p4y + ph_b - 44.0
    m4_y = lambda v: r4y1 - (max(60.0, min(100.0, v)) - 60.0) / 40.0 * (r4y1 - r4y0)
    for tv in (60.0, 70.0, 80.0, 90.0, 100.0):
        ty = m4_y(tv)
        lines.extend([_line(r4x0, ty, r4x1, ty, THEME["grid"], w=0.8, opacity=0.75), _txt(r4x0 - 6.0, ty + 3.0, f"{tv:.0f}%", size=8.5, fill=THEME["dim"], anchor="end", family=FONT_MONO)])
    okeys = list(ranks.keys())
    r_step, s_pts, peak_v, peak_xy, voc_v, voc_xy = (r4x1 - r4x0) / max(1, len(okeys)), [], -1.0, (0.0, 0.0), 0.0, (0.0, 0.0)
    for i, k in enumerate(okeys):
        rp, bx, bw_r = _f((ranks.get(k) or {}).get("rank_pct"), 80.0), r4x0 + i * r_step + 3.0, max(6.0, r_step - 6.0)
        by, col = m4_y(rp), next((c for pf, c in (("tokens", THEME["violet"]), ("encoder", THEME["read_hi"]), ("prosody", THEME["sense_hi"]), ("acoustic", THEME["voice_hi"])) if k.startswith(pf)), THEME["ear_hi"])
        lines.append(_rect(bx, by, bw_r, max(2.0, r4y1 - by), col, rx=2.5, opacity=0.86))
        s_pts.append((bx + bw_r / 2.0, by))
        if rp > peak_v:
            peak_v, peak_xy = rp, (bx + bw_r / 2.0, by)
        if k.startswith("vocoder"):
            voc_v, voc_xy = rp, (bx + bw_r / 2.0, by)
    if len(s_pts) >= 2:
        lines.append(f'  <path d="{_polyline_d(s_pts)}" fill="none" stroke="{THEME["ink"]}" stroke-width="1.3" opacity="0.55" stroke-linejoin="round"/>')
    if peak_v > 0:
        lines.append(_txt(peak_xy[0], peak_xy[1] - 5.0, f"Peak {peak_v:.1f}%", size=8.5, fill=THEME["read_soft"], weight=700, anchor="middle", family=FONT_MONO))
    if voc_v > 0:
        lines.extend([_rect(r4x1 - 31.0, voc_xy[1] - 18.0, 32.0, 13.0, THEME["card"], rx=3.5, stroke=THEME["ear_hi"], sw=0.8, opacity=0.96), _txt(r4x1 - 15.0, voc_xy[1] - 8.5, f"{voc_v:.1f}%", size=8.2, fill=THEME["ear_hi"], weight=700, anchor="middle", family=FONT_MONO)])
    for ml, mc, pf in (("Tok", THEME["violet"], "tokens"), ("Encoder (E0-E3)", THEME["read_hi"], "encoder"), ("Prosody", THEME["sense_hi"], "prosody"), ("Acoustic (A0-A4)", THEME["voice_hi"], "acoustic"), ("Voc", THEME["ear_hi"], "vocoder")):
        if idxs := [i for i, k in enumerate(okeys) if k.startswith(pf)]:
            mx0, mx1 = r4x0 + min(idxs) * r_step + 3.0, r4x0 + (max(idxs) + 1) * r_step - 3.0
            lines.extend([_line(mx0, r4y1 + 6.0, mx1, r4y1 + 6.0, mc, w=2.0), _txt((mx0 + mx1) / 2.0, r4y1 + 19.0, ml, size=8.5, fill=mc, weight=700, anchor="middle", family=FONT_MONO)])
    lines.extend([_txt(p4x + 18.0, p4y + ph_b - 10.0, f"High utilization ({peak_v:.1f}% max) in neural stacks vs compact harmonic vocoder ({voc_v:.1f}%)", size=8.9, fill=THEME["muted"], family=FONT_MONO), "</svg>\n"])
    return "\n".join(lines)


def build_artistic_charts(telemetry: dict[str, Any], repo_root: Path | None = None) -> dict[str, str]:
    ctx = _load_context(telemetry, repo_root if repo_root is not None else REPO_ROOT_DEFAULT)
    return {
        "shobdo_v3_bangla_hero.svg": render_v3_bangla_hero_svg(ctx),
        "bangla_alpona_divider.svg": render_bangla_alpona_divider_svg(),
        "shobdo_hero_banner.svg": render_hero_banner_svg(ctx),
        "v2_pareto_frontier.svg": render_pareto_frontier_svg(ctx),
        "v2_autoresearch_trajectory.svg": render_autoresearch_trajectory_svg(ctx),
        "v2_multimodal_pipeline.svg": render_multimodal_pipeline_svg(ctx),
        "v2_dialect_map_and_modes.svg": render_dialect_map_and_modes_svg(ctx),
        "v2_mechanistic_xray.svg": render_mechanistic_xray_svg(ctx),
    }


def render_all_artistic_charts(telemetry: dict[str, Any], out_dir: Path, *, repo_root: Path | None = None) -> list[Path]:
    return render_chart_bundle(build_artistic_charts(telemetry, repo_root=repo_root), out_dir)


render_artistic_charts = render_all_artistic_charts


def check_artistic_charts(telemetry: dict[str, Any], out_dir: Path, *, repo_root: Path | None = None) -> list[str]:
    return check_chart_outputs(out_dir, build_artistic_charts(telemetry, repo_root=repo_root), label="artistic SVG")


__all__ = [
    "ARTISTIC_CHART_NAMES", "build_artistic_charts", "check_artistic_charts",
    "render_all_artistic_charts", "render_artistic_charts",
    "render_v3_bangla_hero_svg", "render_bangla_alpona_divider_svg",
    "render_hero_banner_svg", "render_pareto_frontier_svg", "render_autoresearch_trajectory_svg",
    "render_multimodal_pipeline_svg", "render_dialect_map_and_modes_svg", "render_mechanistic_xray_svg",
]
