"""Formal Pareto frontier, hypervolume, cross-modal edge efficiency, and quantization sensitivity engine."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import re
from typing import Any

from .statistics import analyze_autoresearch_ledger

_BANGLAT5_REGIONS = {
    "Chittagong": {"cer_pct": 20.4, "wer_pct": 33.9, "bleu": 44.0}, "Noakhali": {"cer_pct": 18.6, "wer_pct": 32.1, "bleu": 47.4},
    "Sylhet": {"cer_pct": 17.2, "wer_pct": 28.0, "bleu": 51.1}, "Barishal": {"cer_pct": 15.0, "wer_pct": 24.6, "bleu": 53.5},
    "Mymensingh": {"cer_pct": 8.2, "wer_pct": 15.5, "bleu": 69.1},
}
PUBLISHED_BANGLAT5_REF: dict[str, Any] = {
    "id": "banglat5_247m_published", "label": "Published BanglaT5 (247M)", "params": 247_000_000, "size_mb": 1000.0,
    "size_mb_note": "~1 GB weights on disk as documented in docs/MODEL_CARD_SENSE.md L171", "num_modes": 1, "per_region": _BANGLAT5_REGIONS,
    **{f"mean_{k}": round(sum(r[k] for r in _BANGLAT5_REGIONS.values()) / 5.0, 4) for k in ("cer_pct", "wer_pct", "bleu")},
    "source": "docs/MODEL_CARD_SENSE.md#L171-L179; docs/TECHNICAL_REPORT.md#L160-L166; bench/axes/axis_04_sense.py#L8-L14",
}


def _finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def error_reduction_per_mb(baseline_err_pct: float, model_err_pct: float, size_mb: float) -> float:
    b, m, s = _finite("baseline_err_pct", baseline_err_pct), _finite("model_err_pct", model_err_pct), _finite("size_mb", size_mb)
    if s <= 0.0:
        raise ValueError(f"size_mb must be > 0, got {s}")
    return round((b - m) / s, 6)


def compression_ratio_vs_ref(ref_size_mb: float, model_size_mb: float) -> float:
    r, m = _finite("ref_size_mb", ref_size_mb), _finite("model_size_mb", model_size_mb)
    if r <= 0.0 or m <= 0.0:
        raise ValueError(f"Sizes must be > 0, got ref={r}, model={m}")
    return round(r / m, 6)


def rtf_per_mb(speed_x_realtime: float, size_mb: float) -> float:
    spd, s = _finite("speed_x_realtime", speed_x_realtime), _finite("size_mb", size_mb)
    if spd < 0.0 or s <= 0.0:
        raise ValueError(f"Expected speed_x_realtime >= 0 and size_mb > 0, got {spd}, {s}")
    return round(spd / s, 6)


def _dominates_min(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> bool:
    better = False
    for a, b in zip(vec_a, vec_b):
        if a > b:
            return False
        if a < b:
            better = True
    return better


def compute_hypervolume_min(vectors: Sequence[tuple[float, ...]], ref_point: tuple[float, ...]) -> float:
    d = len(ref_point)
    valid = [v for v in vectors if all(v[j] < ref_point[j] for j in range(d))] if d else []
    uniq = sorted(set(valid))
    front = [vi for i, vi in enumerate(uniq) if not any(_dominates_min(vj, vi) for j, vj in enumerate(uniq) if i != j)]
    if not front:
        return 0.0
    if d == 1:
        return max(0.0, ref_point[0] - min(v[0] for v in front))
    if d == 2:
        front.sort(key=lambda v: (v[0], v[1]))
        return max(0.0, sum(((front[i + 1][0] if i + 1 < len(front) else ref_point[0]) - x) * (ref_point[1] - y) for i, (x, y) in enumerate(front)))
    front.sort(key=lambda v: v[-1])
    hv, active, sub_ref = 0.0, [], ref_point[:-1]
    for i, v in enumerate(front):
        active.append(v[:-1])
        dz = (front[i + 1][-1] if i + 1 < len(front) else ref_point[-1]) - v[-1]
        if dz > 0.0:
            hv += dz * compute_hypervolume_min(active, sub_ref)
    return max(0.0, hv)


def compute_pareto_frontier(
    points: Sequence[dict[str, Any]], minimize_keys: Sequence[str] = (), maximize_keys: Sequence[str] = (),
    *, id_key: str = "id", reference_point: dict[str, float] | None = None,
) -> dict[str, Any]:
    min_keys, max_keys = tuple(minimize_keys), tuple(maximize_keys)
    if not min_keys and not max_keys:
        raise ValueError("At least one key in minimize_keys or maximize_keys is required")
    if (overlap := set(min_keys) & set(max_keys)):
        raise ValueError(f"Keys cannot be in both minimize_keys and maximize_keys: {sorted(overlap)}")
    all_keys = min_keys + max_keys
    if not points:
        return {"minimize_keys": list(min_keys), "maximize_keys": list(max_keys), "point_count": 0, "frontier_count": 0,
                "frontier_ids": [], "dominated_ids": [], "hypervolume_raw": 0.0, "hypervolume_normalized": 0.0, "reference_point_raw": {}, "points": []}
    ids = [str(pt.get(id_key, f"point_{idx}")) for idx, pt in enumerate(points)]
    min_vecs: list[tuple[float, ...]] = []
    for pid, pt in zip(ids, points):
        coords = []
        for sign, keys in ((1.0, min_keys), (-1.0, max_keys)):
            for k in keys:
                if k not in pt:
                    raise KeyError(f"Point {pid!r} missing {'minimize' if sign > 0 else 'maximize'} key {k!r}")
                coords.append(sign * _finite(f"{pid}.{k}", pt[k]))
        min_vecs.append(tuple(coords))
    n = len(points)
    dom_by, doms = [[] for _ in range(n)], [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and _dominates_min(min_vecs[i], min_vecs[j]):
                doms[i].append(ids[j])
                dom_by[j].append(ids[i])
    ranks, rem, rk = [0] * n, set(range(n)), 1
    while rem:
        f_idx = [i for i in rem if not any(_dominates_min(min_vecs[j], min_vecs[i]) for j in rem if j != i)]
        for i in f_idx:
            ranks[i] = rk
            rem.remove(i)
        rk += 1
    dim = len(all_keys)
    cmin, cmax = [min(v[j] for v in min_vecs) for j in range(dim)], [max(v[j] for v in min_vecs) for j in range(dim)]
    raw_ref_min, ref_rep = [], {}
    if reference_point is not None:
        for sign, keys in ((1.0, min_keys), (-1.0, max_keys)):
            for k in keys:
                rv = _finite(f"reference_point.{k}", reference_point[k])
                raw_ref_min.append(sign * rv)
                ref_rep[k] = round(rv, 6)
    else:
        for j, k in enumerate(all_keys):
            sp = cmax[j] - cmin[j]
            rm = cmax[j] + (0.1 * sp if sp > 0.0 else max(abs(cmax[j]) * 0.1, 1.0))
            raw_ref_min.append(rm)
            ref_rep[k] = round(-rm if k in max_keys else rm, 6)
    f_vecs = [min_vecs[i] for i in range(n) if ranks[i] == 1]
    hv_raw = compute_hypervolume_min(f_vecs, tuple(raw_ref_min))
    norm_vecs = [tuple((v[j] - cmin[j]) / (cmax[j] - cmin[j]) if cmax[j] > cmin[j] else 0.0 for j in range(dim)) for v in f_vecs]
    hv_norm = compute_hypervolume_min(norm_vecs, (1.0,) * dim)
    enriched, f_ids, d_ids = [], [], []
    for i, pt in enumerate(points):
        is_opt = ranks[i] == 1
        (f_ids if is_opt else d_ids).append(ids[i])
        enriched.append({**pt, "pareto_optimal": is_opt, "pareto_rank": ranks[i], "dominated_by": sorted(dom_by[i]), "dominates": sorted(doms[i])})
    return {"minimize_keys": list(min_keys), "maximize_keys": list(max_keys), "point_count": n, "frontier_count": len(f_ids),
            "frontier_ids": f_ids, "dominated_ids": d_ids, "hypervolume_raw": round(hv_raw, 6), "hypervolume_normalized": round(hv_norm, 6),
            "reference_point_raw": ref_rep, "points": enriched}


def _manifest_file_bytes(manifest: dict[str, Any]) -> dict[str, int]:
    return {str(e["filename"]): int(e["bytes"]) for fam in (manifest.get("families") or {}).values() if isinstance(fam, dict)
            for var in fam.values() if isinstance(var, dict) for e in (var.get("files") or []) if e.get("filename") and e.get("bytes") is not None}


def _inspect_onnx_files(repo_root: Path, filenames: Sequence[str], manifest_bytes: dict[str, int]) -> dict[str, Any]:
    models_dir, files_info, td, tm, mx, on_disk, match = repo_root / "web" / "models", [], 0, 0, 0, True, True
    for name in filenames:
        p, mb = models_dir / name, manifest_bytes.get(name)
        db = p.stat().st_size if p.is_file() else None
        on_disk &= db is not None
        eff = db if db is not None else (mb or 0)
        td += db or 0
        tm += mb or 0
        mx = max(mx, eff)
        if db is not None and mb is not None and db != mb:
            match = False
        files_info.append({"filename": name, "disk_bytes": db, "manifest_bytes": mb, "size_mb": round(eff / 1e6, 2), "under_30mb": eff < 30_000_000})
    et = td if on_disk and td > 0 else tm
    return {"files": files_info, "total_bytes": et, "total_mb": round(et / 1e6, 2), "total_mib": round(et / (1024.0 * 1024.0), 2),
            "max_shard_bytes": mx, "max_shard_mb": round(mx / 1e6, 2), "all_shards_under_30mb": mx < 30_000_000,
            "all_files_on_disk": on_disk, "disk_matches_manifest": match}


def build_cross_modal_edge_profile(repo_root: Path | str) -> dict[str, Any]:
    root = Path(repo_root)
    tdir = root / "results" / "telemetry"
    mbytes = _manifest_file_bytes(_read_json(root / "web" / "models" / "manifest.v2.json"))
    v2, vr, vleg = _read_json(tdir / "voice_v2.json"), _read_json(tdir / "voice_v2_reeval.json"), _read_json(root / "results" / "voice_summary.json")
    s2, s03 = _read_json(tdir / "sense_v2.json"), _read_json(root / "results" / "sense_summary.json")
    e1, r1_tel, wc = _read_json(tdir / "ear_v1.json"), _read_json(tdir / "read_v1.json"), _read_json(tdir / "wave_c_release_eval.json")
    ledger = analyze_autoresearch_ledger(root / "autoresearch" / "results.tsv")
    tsv_rows = {p[0].strip(): p for line in (root / "autoresearch" / "results.tsv").read_text(encoding="utf-8").splitlines()[1:] if (p := line.split("\t")) and len(p) >= 9}
    _tsv_m = lambda row, pat, d=None: float(m.group(1)) if row and (m := re.search(pat, row[7])) else d
    r2_row, s3_row, r1_row = tsv_rows.get("EXP-READ-002"), tsv_rows.get("EXP-SENSE-003"), tsv_rows.get("EXP-READ-001")
    er2_mb, er2_cer, er2_ms = (float(r2_row[8]), float(r2_row[6]), _tsv_m(r2_row, r"page_ms=([0-9]+(?:\.[0-9]+)?)", 161.54)) if r2_row else (7.01, 2.80, 161.54)
    es3_cer, es3_reg = (float(s3_row[6]), _tsv_m(s3_row, r"reg_acc=([0-9]+(?:\.[0-9]+)?)%", 85.2)) if s3_row else (21.67, 85.2)

    oa = (wc.get("four_modality_smoke_latency") or {}).get("onnx_audit") or {}
    of_a = oa.get("files") or {}
    _cs = lambda *fns: sum(int((of_a.get(fn) or {}).get("conv_integer_count", 0)) for fn in fns)
    vl_fs = _inspect_onnx_files(root, ("shobdo-voice-v2-lite-int8.onnx",), mbytes)
    vp_fs = _inspect_onnx_files(root, ("shobdo-voice-v2-pro-int8.onnx",), mbytes)
    s2_fs = _inspect_onnx_files(root, ("shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx"), mbytes)
    ea_fs = _inspect_onnx_files(root, ("shobdo-ear-fc22-int8.onnx",), mbytes)
    rd_fs = _inspect_onnx_files(root, ("shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx"), mbytes)

    v_asr = vr.get("bangla_asr_untruncated") or {}
    h_per, l_per, p_per = (float(((v_asr.get(k) or {}).get("overall") or {}).get("per_pct")) for k in ("human_studio_ref", "lite_v2_safe_int8", "pro_a_safe_int8"))
    l_rtf, p_rtf = float(((v2.get("lite_v2") or {}).get("eval") or {}).get("cpu_1t_rtf")), float(((v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("cpu_1t_rtf"))
    l_par, p_par = int((v2.get("lite_v2") or {}).get("params")), int((v2.get("pro_a_sf_plus") or {}).get("params"))
    v03_f_mb, v03_l_mb = mbytes.get("shobdo-voice-v0.1.onnx", 22549382) / 1e6, mbytes.get("shobdo-voice-lite-v0.1.onnx", 20070891) / 1e6
    s_par, s_tok = int(s2.get("params")), float((s2.get("onnx_export") or {}).get("cpu_1t_tokens_per_sec"))
    sv = (s2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}
    s_gr, s_reg, s_l2 = float(sv.get("cer_pct")), float(sv.get("region_acc_pct")), float(s2.get("loop2_region_id_acc_pct"))
    s_b4 = float((((s2.get("advanced_ablations") or {}).get("beam_search_eval") or {}).get("vashantor_dialect_bn_beam4") or {}).get("cer_pct"))
    e_par, e_rtf = int(e1.get("params")), float(e1.get("cpu_1t_rtf"))
    e_spd = round(1.0 / e_rtf, 4)
    ei8 = e1.get("benchmarks_streaming_int8") or {}
    e_sb, e_in = float((ei8.get("subakko_bd_test") or {}).get("beam8_cer_pct")), float((ei8.get("indictts_in_test") or {}).get("beam8_cer_pct"))
    e_v10_c = float(ledger["tracks"]["ear"]["first_valid_val"])
    e_002_mb = next((t["onnx_mb"] for t in ledger["tracks"]["ear"]["trajectory"] if t["exp_id"] == "EXP-EAR-002"), ea_fs["total_mb"])
    rd_dp, rd_rp, rd_pms = int(r1_tel.get("det_params")), int(r1_tel.get("rec_params_with_sgm")), float(r1_tel.get("cpu_1t_page_10lines_total_ms"))
    ri8, tess = r1_tel.get("benchmarks_int8") or {}, r1_tel.get("tesseract_ben_baseline") or {}
    r_pri, r_ui, r_syn, r_ht = (ri8.get(k) or {} for k in ("printed_multifont", "ui_screenshots", "bengali_ocr_synthetic_test", "bn_htrd_handwritten"))

    shipped = {
        "voice_v2_lite": {"modality": "voice", "variant": "v2-lite-safe-int8", "params": l_par, "onnx_storage": vl_fs, "bytes_per_param": round(vl_fs["total_bytes"] / l_par, 4),
                          "conv_integer_nodes": _cs("shobdo-voice-v2-lite-int8.onnx"), "cpu_1t_speed_x_realtime": l_rtf, "cpu_1t_inv_rtf": round(1.0 / l_rtf, 6),
                          "primary_metric": {"name": "bangla_asr_untruncated_per_pct", "value": l_per, "n_sentences": 160},
                          "efficiency_ratios": {"rtf_per_mb": rtf_per_mb(l_rtf, vl_fs["total_mb"]), "error_reduction_per_mb_vs_human_ref": error_reduction_per_mb(h_per, l_per, vl_fs["total_mb"]),
                                                "compression_ratio_vs_v03_lite_fp32": compression_ratio_vs_ref(v03_l_mb, vl_fs["total_mb"]), "compression_ratio_vs_v03_full_fp32": compression_ratio_vs_ref(v03_f_mb, vl_fs["total_mb"])},
                          "sources": ["web/models/manifest.v2.json", "results/telemetry/voice_v2.json", "results/telemetry/voice_v2_reeval.json", "results/telemetry/wave_c_release_eval.json"]},
        "voice_v2_pro": {"modality": "voice", "variant": "v2-pro-a-sf-plus-safe-int8", "params": p_par, "onnx_storage": vp_fs, "bytes_per_param": round(vp_fs["total_bytes"] / p_par, 4),
                         "conv_integer_nodes": _cs("shobdo-voice-v2-pro-int8.onnx"), "cpu_1t_speed_x_realtime": p_rtf, "cpu_1t_inv_rtf": round(1.0 / p_rtf, 6),
                         "primary_metric": {"name": "bangla_asr_untruncated_per_pct", "value": p_per, "n_sentences": 160},
                         "efficiency_ratios": {"rtf_per_mb": rtf_per_mb(p_rtf, vp_fs["total_mb"]), "error_reduction_per_mb_vs_human_ref": error_reduction_per_mb(h_per, p_per, vp_fs["total_mb"]),
                                               "compression_ratio_vs_v03_full_fp32": compression_ratio_vs_ref(v03_f_mb, vp_fs["total_mb"])},
                         "sources": ["web/models/manifest.v2.json", "results/telemetry/voice_v2.json", "results/telemetry/voice_v2_reeval.json", "results/telemetry/wave_c_release_eval.json"]},
        "sense_v2": {"modality": "sense", "variant": "v2-10mode-pure-int8-split", "params": s_par, "onnx_storage": s2_fs, "bytes_per_param": round(s2_fs["total_bytes"] / s_par, 4),
                     "conv_integer_nodes": _cs("shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx"), "cpu_1t_tokens_per_sec": s_tok,
                     "tokens_per_sec_per_mb": round(s_tok / s2_fs["total_mb"], 6),
                     "primary_metric": {"name": "vashantor_dialect_bn_beam4_cer_pct", "value": s_b4, "greedy_cer_pct": s_gr, "region_id_acc_pct": s_reg, "loop2_region_id_acc_pct": s_l2, "num_modes": 10},
                     "efficiency_ratios": {"compression_ratio_vs_banglat5_247m_disk": compression_ratio_vs_ref(PUBLISHED_BANGLAT5_REF["size_mb"], s2_fs["total_mb"]),
                                           "param_compression_ratio_vs_banglat5_247m": round(PUBLISHED_BANGLAT5_REF["params"] / s_par, 4), "region_id_acc_pct_per_mb": round(s_reg / s2_fs["total_mb"], 6)},
                     "sources": ["web/models/manifest.v2.json", "results/telemetry/sense_v2.json", "results/telemetry/wave_c_release_eval.json", "docs/MODEL_CARD_SENSE.md"]},
        "ear_v1_2": {"modality": "ear", "variant": "fc22-selective-int8-streaming", "params": e_par, "onnx_storage": ea_fs, "bytes_per_param": round(ea_fs["total_bytes"] / e_par, 4),
                     "conv_integer_nodes": _cs("shobdo-ear-fc22-int8.onnx"), "cache_ram_mb": float(e1.get("cache_ram_mb")),
                     "cpu_1t_chunk_320ms_ms": float(e1.get("cpu_1t_chunk_320ms_latency_ms")), "cpu_1t_inv_rtf": e_rtf, "cpu_1t_speed_x_realtime": e_spd,
                     "primary_metric": {"name": "subakko_stream_int8_beam8_cer_pct", "value": e_sb, "indictts_beam8_cer_pct": e_in, "train_hours": float(e1.get("train_hours"))},
                     "efficiency_ratios": {"rtf_per_mb": rtf_per_mb(e_spd, ea_fs["total_mb"]), "error_reduction_per_mb_vs_ear_v1_0": error_reduction_per_mb(e_v10_c, e_sb, ea_fs["total_mb"]),
                                           "compression_ratio_vs_ear_v1_0": compression_ratio_vs_ref(e_002_mb, ea_fs["total_mb"])},
                     "sources": ["web/models/manifest.v2.json", "results/telemetry/ear_v1.json", "autoresearch/results.tsv", "results/telemetry/wave_c_release_eval.json"]},
        "read_v2_0": {"modality": "read", "variant": "dbnet-lite-svtr-lcnet-int8", "params": rd_dp + rd_rp, "det_params": rd_dp, "rec_params_with_sgm_training": rd_rp,
                      "onnx_storage": rd_fs, "bytes_per_param": round(rd_fs["total_bytes"] / (rd_dp + rd_rp), 4),
                      "conv_integer_nodes": _cs("shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx"), "sgm_nodes_exported": int((r1_tel.get("onnx_export") or {}).get("sgm_nodes", 0)),
                      "cpu_1t_page_10lines_ms": rd_pms, "pages_per_sec_1t": round(1000.0 / rd_pms, 4),
                      "primary_metric": {"name": "printed_multifont_int8_cer_pct", "value": float(r_pri["cer_pct"]), "ui_cer_pct": float(r_ui["cer_pct"]), "synth_cer_pct": float(r_syn["cer_pct"]), "bn_htrd_cer_pct": float(r_ht["cer_pct"])},
                      "efficiency_ratios": {
                          **{f"error_reduction_per_mb_vs_tesseract_{k}": error_reduction_per_mb(float(tess[sp]["cer_pct"]), float(ri8[sp]["cer_pct"]), rd_fs["total_mb"])
                             for k, sp in (("printed", "printed_multifont"), ("ui", "ui_screenshots"), ("synth", "bengali_ocr_synthetic_test"), ("htrd", "bn_htrd_handwritten"))},
                          "speedup_vs_tesseract_printed": round(float(tess["printed_multifont"]["ms_per_line"]) / float(r_pri["ms_per_line_1t"]), 4),
                          "speedup_vs_tesseract_htrd": round(float(tess["bn_htrd_handwritten"]["ms_per_line"]) / float(r_ht["ms_per_line_1t"]), 4),
                          "compression_ratio_vs_exp_read_002": compression_ratio_vs_ref(er2_mb, rd_fs["total_mb"]),
                      },
                      "sources": ["web/models/manifest.v2.json", "results/telemetry/read_v1.json", "autoresearch/results.tsv", "results/telemetry/wave_c_release_eval.json"]},
    }

    b3 = s2_fs["total_bytes"] + ea_fs["total_bytes"] + rd_fs["total_bytes"]
    f_l, f_p, all7 = vl_fs["total_bytes"] + b3, vp_fs["total_bytes"] + b3, vl_fs["total_bytes"] + vp_fs["total_bytes"] + b3
    mxs = max(fs["max_shard_bytes"] for fs in (vl_fs, vp_fs, s2_fs, ea_fs, rd_fs))
    fp = {"four_modality_default_lite_bytes": f_l, "four_modality_default_lite_mb": round(f_l / 1e6, 2), "four_modality_default_lite_mib": round(f_l / (1024.0 * 1024.0), 2),
          "four_modality_with_pro_voice_bytes": f_p, "four_modality_with_pro_voice_mb": round(f_p / 1e6, 2),
          "all_seven_v2_onnx_shards_bytes": all7, "all_seven_v2_onnx_shards_mb": round(all7 / 1e6, 2),
          "s2s_3model_chain_mb": round((vl_fs["total_bytes"] + s2_fs["total_bytes"] + ea_fs["total_bytes"]) / 1e6, 2),
          "i2s_2model_chain_mb": round((vl_fs["total_bytes"] + rd_fs["total_bytes"]) / 1e6, 2),
          "max_shipped_shard_bytes": mxs, "max_shipped_shard_mb": round(mxs / 1e6, 2), "all_shards_under_30mb": mxs < 30_000_000,
          "total_conv_integer_nodes": int(oa.get("total_conv_integer", 0)),
          "compression_ratio_4modality_vs_banglat5_alone": compression_ratio_vs_ref(PUBLISHED_BANGLAT5_REF["size_mb"], round(f_l / 1e6, 2))}

    lbl_m = {str(x.get("label")): x for x in (vleg.get("onnx_export_int8") or []) if isinstance(x, dict)}
    v_pts = [{"id": vid, "label": vl, "size_mb": float(lbl_m[vk]["size_mb"]), "cpu_1t_speed_x": float(lbl_m[vk]["cpu_1t_realtime_factor"]),
              "per_pct": float(lbl_m[vk]["per_pct"]), "source": "results/voice_summary.json (onnx_export_int8)"}
             for vk, vid, vl in (("shobdo-voice-full-fp32", "voice_v03_full_fp32", "Voice v0.3 Full (FP32)"), ("shobdo-voice-full-int8", "voice_v03_full_int8", "Voice v0.3 Full (Safe-INT8)"),
                                 ("shobdo-voice-lite-fp32", "voice_v03_lite_fp32", "Voice v0.3 Lite (FP32)"), ("shobdo-voice-lite-int8", "voice_v03_lite_int8", "Voice v0.3 Lite (Safe-INT8)"))]
    v_pts += [{"id": "voice_v2_lite_safe_int8", "label": "Voice v2.0 Lite (Safe-INT8, 4-voice)", "size_mb": vl_fs["total_mb"], "cpu_1t_speed_x": l_rtf, "per_pct": l_per, "source": "results/telemetry/voice_v2.json + voice_v2_reeval.json"},
              {"id": "voice_v2_pro_safe_int8", "label": "Voice v2.0 Pro-A SF+ (Safe-INT8, 4-voice)", "size_mb": vp_fs["total_mb"], "cpu_1t_speed_x": p_rtf, "per_pct": p_per, "source": "results/telemetry/voice_v2.json + voice_v2_reeval.json"}]
    s03b = (s03.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}
    s_pts = [
        {"id": "sense_v03_beam4_int8", "label": "Shobdo Sense v0.3 (4-mode, Beam-4 INT8)", "size_mb": float((s03.get("onnx_export") or {}).get("total_mb")), "vashantor_cer_pct": float(s03b.get("cer_pct")), "region_acc_pct": float(s03b.get("region_acc_pct")), "num_modes": 4, "source": "results/sense_summary.json"},
        {"id": "sense_v2_greedy_int8", "label": "Shobdo Sense v2.0 (10-mode, Greedy INT8)", "size_mb": s2_fs["total_mb"], "vashantor_cer_pct": s_gr, "region_acc_pct": s_reg, "num_modes": 10, "source": "results/telemetry/sense_v2.json"},
        {"id": "sense_v2_beam4_int8", "label": "Shobdo Sense v2.0 (10-mode, Beam-4 INT8)", "size_mb": s2_fs["total_mb"], "vashantor_cer_pct": s_b4, "region_acc_pct": s_reg, "num_modes": 10, "source": "results/telemetry/sense_v2.json"},
        {"id": "exp_sense_003_coldstart", "label": "EXP-SENSE-003 (10-mode Cold-Start, DISCARD)", "size_mb": s2_fs["total_mb"], "vashantor_cer_pct": es3_cer, "region_acc_pct": es3_reg, "num_modes": 10, "source": "autoresearch/results.tsv (EXP-SENSE-003)"},
        {"id": PUBLISHED_BANGLAT5_REF["id"], "label": PUBLISHED_BANGLAT5_REF["label"], "size_mb": PUBLISHED_BANGLAT5_REF["size_mb"], "vashantor_cer_pct": PUBLISHED_BANGLAT5_REF["mean_cer_pct"], "region_acc_pct": 0.0, "num_modes": 1, "source": PUBLISHED_BANGLAT5_REF["source"]},
    ]
    r1_ms = _tsv_m(r1_row, r"page_ms=([0-9]+(?:\.[0-9]+)?)")
    r_ar_pts = ([{"id": "EXP-READ-001", "status": "KEEP", "size_mb": float(r1_row[8]), "printed_int8_cer_pct": float(r1_row[6]), "page_10lines_ms": r1_ms, "source": "autoresearch/results.tsv (EXP-READ-001)"}] if r1_row and r1_ms is not None else []) + [
        {"id": "EXP-READ-002", "status": "DISCARD", "size_mb": er2_mb, "printed_int8_cer_pct": er2_cer, "page_10lines_ms": er2_ms, "source": "autoresearch/results.tsv (EXP-READ-002)"},
        {"id": "EXP-READ-003", "status": "KEEP", "size_mb": float(tsv_rows["EXP-READ-003"][8]) if "EXP-READ-003" in tsv_rows else 6.19, "printed_int8_cer_pct": float(tsv_rows["EXP-READ-003"][6]) if "EXP-READ-003" in tsv_rows else 2.14, "page_10lines_ms": 164.41, "source": "autoresearch/results.tsv (EXP-READ-003)"},
        {"id": "EXP-READ-004", "status": "KEEP", "size_mb": float(tsv_rows["EXP-READ-004"][8]) if "EXP-READ-004" in tsv_rows else 6.19, "printed_int8_cer_pct": float(tsv_rows["EXP-READ-004"][6]) if "EXP-READ-004" in tsv_rows else 2.02, "page_10lines_ms": 154.59, "source": "autoresearch/results.tsv (EXP-READ-004)"},
        {"id": str(r1_tel.get("experiment_id") or "EXP-READ-005"), "status": "KEEP", "size_mb": rd_fs["total_mb"], "printed_int8_cer_pct": float(r_pri["cer_pct"]), "page_10lines_ms": rd_pms, "source": "results/telemetry/read_v1.json"},
    ]
    return {
        "shipped_modalities": shipped, "combined_platform_footprint": fp,
        "published_references": {"banglat5_247m": PUBLISHED_BANGLAT5_REF, "tesseract_5_ben": {"splits": tess, "note": "Measured directly on identical test splits in results/telemetry/read_v1.json; disk size not recorded in telemetry and intentionally not fabricated.", "source": "results/telemetry/read_v1.json#tesseract_ben_baseline"},
                                 "human_studio_speech_ref": {"n_sentences": 160, "bangla_asr_overall": (v_asr.get("human_studio_ref") or {}).get("overall"), "bangla_asr_by_locale": (v_asr.get("human_studio_ref") or {}).get("by_locale"), "source": "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.human_studio_ref"}},
        "pareto_frontiers": {"voice_size_speed_per": compute_pareto_frontier(v_pts, minimize_keys=("size_mb", "per_pct"), maximize_keys=("cpu_1t_speed_x",)),
                             "sense_vashantor_size_cer_2d": compute_pareto_frontier(s_pts, minimize_keys=("size_mb", "vashantor_cer_pct")),
                             "sense_vashantor_size_cer_modes_3d": compute_pareto_frontier(s_pts, minimize_keys=("size_mb", "vashantor_cer_pct"), maximize_keys=("num_modes",)),
                             "ear_autoresearch_size_cer": compute_pareto_frontier([{"id": r["exp_id"], "status": r["status"], "size_mb": r["onnx_mb"], "subakko_stream_int8_cer_pct": r["primary_val"], "source": "autoresearch/results.tsv"} for r in ledger["tracks"]["ear"]["trajectory"]], minimize_keys=("size_mb", "subakko_stream_int8_cer_pct")),
                             "read_autoresearch_size_cer_latency": compute_pareto_frontier(r_ar_pts, minimize_keys=("size_mb", "printed_int8_cer_pct", "page_10lines_ms")),
                             "read_vs_tesseract_by_split": {sp: compute_pareto_frontier([{"id": "shobdo_read_v2_int8", "cer_pct": float(ri8[sp]["cer_pct"]), "ms_per_line": float(ri8[sp]["ms_per_line_1t"]), "exact_pct": float(ri8[sp]["exact_pct"]), "source": "results/telemetry/read_v1.json (benchmarks_int8)"}, {"id": "tesseract_5_ben", "cer_pct": float(tess[sp]["cer_pct"]), "ms_per_line": float(tess[sp]["ms_per_line"]), "exact_pct": float(tess[sp]["exact_pct"]), "source": "results/telemetry/read_v1.json (tesseract_ben_baseline)"}], minimize_keys=("cer_pct", "ms_per_line"), maximize_keys=("exact_pct",)) for sp in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten")}},
    }


def build_quantization_sensitivity_summary(repo_root: Path | str) -> dict[str, Any]:
    root = Path(repo_root)
    tdir = root / "results" / "telemetry"
    v2, vleg = _read_json(tdir / "voice_v2.json"), _read_json(root / "results" / "voice_summary.json")
    s2, s03 = _read_json(tdir / "sense_v2.json"), _read_json(root / "results" / "sense_summary.json")
    e1, r1_tel, wc = _read_json(tdir / "ear_v1.json"), _read_json(tdir / "read_v1.json"), _read_json(tdir / "wave_c_release_eval.json")
    entries: list[dict[str, Any]] = []
    for key, label in (("lite_v2", "Voice v2.0 Lite (Safe-INT8)"), ("pro_a_sf_plus", "Voice v2.0 Pro-A SF+ (Safe-INT8)")):
        ev = (v2.get(key) or {}).get("eval") or {}
        fp, i8 = ev.get("bangla_asr_fp32_matched80") or {}, ev.get("bangla_asr_safe_int8") or {}
        if fp and i8:
            entries.append({"id": f"voice_v2_wave_a_{key}", "modality": "voice", "model": label, "task": "bangla_asr_matched80", "metric": "per_pct", "matched_split": True,
                            "n_fp32": int(fp["n_sentences"]), "n_int8": int(i8["n_sentences"]), "fp32_val": float(fp["per_pct"]), "int8_val": float(i8["per_pct"]),
                            "delta_pp": round(float(i8["per_pct"]) - float(fp["per_pct"]), 4), "quant_strategy": "safe_int8_6_dsp_nodes_fp32", "source": "results/telemetry/voice_v2.json"})
    li8 = {str(x["label"]): x for x in (vleg.get("onnx_export_int8") or []) if isinstance(x, dict)}
    v_comp = [{"fp32_variant": b, "int8_variant": q, "fp32_mb": float(li8[b]["size_mb"]), "int8_mb": float(li8[q]["size_mb"]), "size_reduction_pct": float(li8[q]["size_reduction_pct"]),
               "compression_ratio": compression_ratio_vs_ref(float(li8[b]["size_mb"]), float(li8[q]["size_mb"])), "delta_per_pp": float(li8[q]["delta_per_pct"]), "source": "results/voice_summary.json"}
              for b, q in (("shobdo-voice-full-fp32", "shobdo-voice-full-int8"), ("shobdo-voice-lite-fp32", "shobdo-voice-lite-int8")) if b in li8 and q in li8]
    for blob, id_pre, mod, model, src, chrf in ((s2, "sense_v2", "sense", "Shobdo Sense v2.0 (Pure-INT8)", "results/telemetry/sense_v2.json", True),
                                                (s03, "sense_v03", "sense_v03", "Shobdo Sense v0.3 (Pure-INT8)", "results/sense_summary.json", False)):
        qa = ((blob.get("advanced_ablations") or {}).get("int8_quantization_audit")) or {}
        for tk in sorted(qa):
            row = qa[tk]
            fp_c, i8_c = float(row["fp32_cer_pct"]), float(row["int8_cer_pct"])
            extra = {"fp32_chrf2": float(row["fp32_chrf2"]), "int8_chrf2": float(row["int8_chrf2"]), "delta_chrf2": round(float(row["int8_chrf2"]) - float(row["fp32_chrf2"]), 4)} if chrf else {}
            entries.append({"id": f"{id_pre}_{tk}", "modality": mod, "model": model, "task": tk, "metric": "cer_pct", "matched_split": True, "n_fp32": int(row["n"]), "n_int8": int(row["n"]),
                            "fp32_val": fp_c, "int8_val": i8_c, "delta_pp": round(i8_c - fp_c, 4), **extra, "quant_strategy": "pure_int8_per_channel_tied_gather", "source": src})
    rfp, ri8 = r1_tel.get("benchmarks_fp32") or {}, r1_tel.get("benchmarks_int8") or {}
    for sk in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten"):
        if sk in rfp and sk in ri8:
            entries.append({"id": f"read_v2_{sk}", "modality": "read", "model": "Shobdo Read v2.0 (Universal-INT8)", "task": sk, "metric": "cer_pct", "matched_split": True,
                            "n_fp32": int(rfp[sk]["n"]), "n_int8": int(ri8[sk]["n"]), "fp32_val": float(rfp[sk]["cer_pct"]), "int8_val": float(ri8[sk]["cer_pct"]),
                            "delta_pp": round(float(ri8[sk]["cer_pct"]) - float(rfp[sk]["cer_pct"]), 4), "fp32_exact_pct": float(rfp[sk]["exact_pct"]), "int8_exact_pct": float(ri8[sk]["exact_pct"]),
                            "delta_exact_pp": round(float(ri8[sk]["exact_pct"]) - float(rfp[sk]["exact_pct"]), 4), "quant_strategy": "universal_matmul_int8_0_convinteger_0_sgm", "source": "results/telemetry/read_v1.json"})
    efp, ei8 = e1.get("benchmarks_fp32") or {}, e1.get("benchmarks_streaming_int8") or {}
    for sk in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
        if sk in efp and sk in ei8:
            entries.append({"id": f"ear_v12_{sk}_beam8", "modality": "ear", "model": "Shobdo Ear FC22 v1.2 (Selective-INT8 Streaming 320ms)", "task": f"{sk}_beam8",
                            "metric": "cer_pct", "matched_split": False, "note": "FP32 evaluated full-utterance on n=400..450; INT8 evaluated 320ms streaming on n=200 subset.",
                            "n_fp32": int(efp[sk]["n"]), "n_int8": int(ei8[sk]["n"]), "fp32_val": float(efp[sk]["beam8_cer_pct"]), "int8_val": float(ei8[sk]["beam8_cer_pct"]),
                            "delta_pp": round(float(ei8[sk]["beam8_cer_pct"]) - float(efp[sk]["beam8_cer_pct"]), 4), "streaming_parity_max_err": float(e1.get("streaming_parity_max_err", 0.0)),
                            "quant_strategy": "selective_matmul_int8_0_convinteger_fp32_ctc_heads", "source": "results/telemetry/ear_v1.json"})
    matched = [e for e in entries if e["matched_split"] and e["modality"] in ("voice", "sense", "read") and not e["id"].startswith("voice_v21_ar003")]
    deltas = [float(e["delta_pp"]) for e in matched]
    sd = sorted(deltas)
    mid = len(sd) // 2
    oa = (wc.get("four_modality_smoke_latency") or {}).get("onnx_audit") or {}
    return {"shipped_v1_matched_task_count": len(matched), "shipped_v1_mean_delta_pp": round(sum(deltas) / len(deltas), 4) if deltas else 0.0,
            "shipped_v1_median_delta_pp": round((sd[mid] if len(sd) % 2 else 0.5 * (sd[mid - 1] + sd[mid])) if sd else 0.0, 4),
            "shipped_v1_max_abs_drift_pp": round(max(abs(d) for d in deltas), 4) if deltas else 0.0, "shipped_v1_max_degradation_pp": round(max(deltas), 4) if deltas else 0.0,
            "shipped_v1_all_within_0_5pp": bool(all(d <= 0.5 for d in deltas)), "shipped_onnx_zero_conv_integer": bool(oa.get("zero_conv_integer", False)),
            "shipped_onnx_all_under_30mb": bool(oa.get("all_files_under_30mb", False)), "voice_v03_size_compression": v_comp, "entries": entries}


__all__ = ["PUBLISHED_BANGLAT5_REF", "build_cross_modal_edge_profile", "build_quantization_sensitivity_summary",
           "compression_ratio_vs_ref", "compute_hypervolume_min", "compute_pareto_frontier", "error_reduction_per_mb", "rtf_per_mb"]
