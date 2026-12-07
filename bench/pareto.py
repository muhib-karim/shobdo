"""Formal Pareto frontier, hypervolume, cross-modal edge efficiency, and quantization sensitivity engine.

Reads ONLY committed Shobdo repository telemetry, manifest files, on-disk ONNX sizes, and
explicitly cited published reference numbers already verified in repo documentation.
Pure Python 3 standard library; zero fabricated external metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import re
from typing import Any

from .statistics import analyze_autoresearch_ledger

# Published 247M BanglaT5 Vashantor benchmark figures already committed in
# docs/TECHNICAL_REPORT.md (L160-166), docs/MODEL_CARD_SENSE.md (L171-179),
# and bench/axes/axis_04_sense.py (L8-14).
PUBLISHED_BANGLAT5_REF: dict[str, Any] = {
    "id": "banglat5_247m_published",
    "label": "Published BanglaT5 (247M)",
    "params": 247_000_000,
    "size_mb": 1000.0,
    "size_mb_note": "~1 GB weights on disk as documented in docs/MODEL_CARD_SENSE.md L171",
    "num_modes": 1,
    "per_region": {
        "Chittagong": {"cer_pct": 20.4, "wer_pct": 33.9, "bleu": 44.0},
        "Noakhali": {"cer_pct": 18.6, "wer_pct": 32.1, "bleu": 47.4},
        "Sylhet": {"cer_pct": 17.2, "wer_pct": 28.0, "bleu": 51.1},
        "Barishal": {"cer_pct": 15.0, "wer_pct": 24.6, "bleu": 53.5},
        "Mymensingh": {"cer_pct": 8.2, "wer_pct": 15.5, "bleu": 69.1},
    },
    "mean_cer_pct": round((20.4 + 18.6 + 17.2 + 15.0 + 8.2) / 5.0, 4),
    "mean_wer_pct": round((33.9 + 32.1 + 28.0 + 24.6 + 15.5) / 5.0, 4),
    "mean_bleu": round((44.0 + 47.4 + 51.1 + 53.5 + 69.1) / 5.0, 4),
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
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def error_reduction_per_mb(baseline_err_pct: float, model_err_pct: float, size_mb: float) -> float:
    """Percentage points of error reduced relative to a baseline per MB of model artifact."""
    b = _finite("baseline_err_pct", baseline_err_pct)
    m = _finite("model_err_pct", model_err_pct)
    s = _finite("size_mb", size_mb)
    if s <= 0.0:
        raise ValueError(f"size_mb must be > 0, got {s}")
    return round((b - m) / s, 6)


def compression_ratio_vs_ref(ref_size_mb: float, model_size_mb: float) -> float:
    """Footprint compression factor ref_size_mb / model_size_mb."""
    r = _finite("ref_size_mb", ref_size_mb)
    m = _finite("model_size_mb", model_size_mb)
    if r <= 0.0 or m <= 0.0:
        raise ValueError(f"Sizes must be > 0, got ref={r}, model={m}")
    return round(r / m, 6)


def rtf_per_mb(speed_x_realtime: float, size_mb: float) -> float:
    """Real-time throughput factor (audio-seconds / wall-second) per MB of model footprint."""
    spd = _finite("speed_x_realtime", speed_x_realtime)
    s = _finite("size_mb", size_mb)
    if spd < 0.0 or s <= 0.0:
        raise ValueError(f"Expected speed_x_realtime >= 0 and size_mb > 0, got {spd}, {s}")
    return round(spd / s, 6)


def _dominates_min(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> bool:
    """Return True iff vec_a Pareto-dominates vec_b under all-minimization."""
    strictly_better = False
    for a, b in zip(vec_a, vec_b):
        if a > b:
            return False
        if a < b:
            strictly_better = True
    return strictly_better


def _nondominated_min_subset(vectors: Sequence[tuple[float, ...]]) -> list[tuple[float, ...]]:
    unique = sorted(set(vectors))
    out: list[tuple[float, ...]] = []
    for i, vi in enumerate(unique):
        if not any(_dominates_min(vj, vi) for j, vj in enumerate(unique) if i != j):
            out.append(vi)
    return out


def compute_hypervolume_min(
    vectors: Sequence[tuple[float, ...]],
    ref_point: tuple[float, ...],
) -> float:
    """Compute exact d-dimensional dominated hypervolume for minimization vectors w.r.t. ref_point."""
    d = len(ref_point)
    if d == 0:
        return 0.0
    valid = [v for v in vectors if all(v[j] < ref_point[j] for j in range(d))]
    if not valid:
        return 0.0
    front = _nondominated_min_subset(valid)
    if not front:
        return 0.0
    if d == 1:
        return max(0.0, ref_point[0] - min(v[0] for v in front))
    if d == 2:
        front.sort(key=lambda v: (v[0], v[1]))
        hv = 0.0
        for i, (x, y) in enumerate(front):
            x_next = front[i + 1][0] if i + 1 < len(front) else ref_point[0]
            hv += (x_next - x) * (ref_point[1] - y)
        return max(0.0, hv)
    # Exact recursive slicing along the last coordinate (d >= 3)
    front.sort(key=lambda v: v[-1])
    hv = 0.0
    active_proj: list[tuple[float, ...]] = []
    sub_ref = ref_point[:-1]
    for i, v in enumerate(front):
        active_proj.append(v[:-1])
        z_next = front[i + 1][-1] if i + 1 < len(front) else ref_point[-1]
        dz = z_next - v[-1]
        if dz > 0.0:
            hv += dz * compute_hypervolume_min(active_proj, sub_ref)
    return max(0.0, hv)


def compute_pareto_frontier(
    points: Sequence[dict[str, Any]],
    minimize_keys: Sequence[str] = (),
    maximize_keys: Sequence[str] = (),
    *,
    id_key: str = "id",
    reference_point: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact Pareto dominance, non-dominated ranks, and dominated hypervolume.

    Args:
        points: Sequence of point dicts containing numeric fields for all objective keys.
        minimize_keys: Objective keys where smaller values are better.
        maximize_keys: Objective keys where larger values are better.
        id_key: Key identifying each point (falls back to index string if absent).
        reference_point: Optional explicit nadir/reference point in original metric units
            for raw hypervolume calculation.

    Returns:
        Dictionary with enriched `points` (pareto_optimal, pareto_rank, dominated_by, dominates),
        `frontier_ids`, `dominated_ids`, `hypervolume_raw`, `hypervolume_normalized`, and
        `reference_point_raw`.
    """
    min_keys = tuple(minimize_keys)
    max_keys = tuple(maximize_keys)
    if not min_keys and not max_keys:
        raise ValueError("At least one key in minimize_keys or maximize_keys is required")
    overlap = set(min_keys) & set(max_keys)
    if overlap:
        raise ValueError(f"Keys cannot be in both minimize_keys and maximize_keys: {sorted(overlap)}")

    all_keys = min_keys + max_keys
    if not points:
        return {
            "minimize_keys": list(min_keys),
            "maximize_keys": list(max_keys),
            "point_count": 0,
            "frontier_count": 0,
            "frontier_ids": [],
            "dominated_ids": [],
            "hypervolume_raw": 0.0,
            "hypervolume_normalized": 0.0,
            "reference_point_raw": {},
            "points": [],
        }

    ids: list[str] = []
    min_vecs: list[tuple[float, ...]] = []
    for idx, pt in enumerate(points):
        pid = str(pt.get(id_key, f"point_{idx}"))
        ids.append(pid)
        coords: list[float] = []
        for k in min_keys:
            if k not in pt:
                raise KeyError(f"Point {pid!r} missing minimize key {k!r}")
            coords.append(_finite(f"{pid}.{k}", pt[k]))
        for k in max_keys:
            if k not in pt:
                raise KeyError(f"Point {pid!r} missing maximize key {k!r}")
            coords.append(-_finite(f"{pid}.{k}", pt[k]))
        min_vecs.append(tuple(coords))

    n = len(points)
    dominated_by: list[list[str]] = [[] for _ in range(n)]
    dominates: list[list[str]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates_min(min_vecs[i], min_vecs[j]):
                dominates[i].append(ids[j])
                dominated_by[j].append(ids[i])

    # Non-dominated sorting ranks (1 = Pareto frontier)
    ranks = [0] * n
    remaining = set(range(n))
    cur_rank = 1
    while remaining:
        front_idxs = [
            i for i in remaining if not any(_dominates_min(min_vecs[j], min_vecs[i]) for j in remaining if j != i)
        ]
        for i in front_idxs:
            ranks[i] = cur_rank
            remaining.remove(i)
        cur_rank += 1

    # Build raw reference point (in minimization space) and normalized [0, 1] space
    dim = len(all_keys)
    col_mins = [min(v[j] for v in min_vecs) for j in range(dim)]
    col_maxs = [max(v[j] for v in min_vecs) for j in range(dim)]
    if reference_point is not None:
        raw_ref_min: list[float] = []
        ref_raw_report: dict[str, float] = {}
        for k in min_keys:
            rv = _finite(f"reference_point.{k}", reference_point[k])
            raw_ref_min.append(rv)
            ref_raw_report[k] = round(rv, 6)
        for k in max_keys:
            rv = _finite(f"reference_point.{k}", reference_point[k])
            raw_ref_min.append(-rv)
            ref_raw_report[k] = round(rv, 6)
    else:
        raw_ref_min = []
        ref_raw_report = {}
        for j, k in enumerate(all_keys):
            span = col_maxs[j] - col_mins[j]
            pad = 0.1 * span if span > 0.0 else max(abs(col_maxs[j]) * 0.1, 1.0)
            r_min = col_maxs[j] + pad
            raw_ref_min.append(r_min)
            ref_raw_report[k] = round(-r_min if k in max_keys else r_min, 6)

    frontier_vecs = [min_vecs[i] for i in range(n) if ranks[i] == 1]
    hv_raw = compute_hypervolume_min(frontier_vecs, tuple(raw_ref_min))

    # Normalized hypervolume in [0, 1]^d relative to reference (1.0, ..., 1.0) where ideal=0, nadir=1
    norm_vecs: list[tuple[float, ...]] = []
    for v in frontier_vecs:
        nv = []
        for j in range(dim):
            span = col_maxs[j] - col_mins[j]
            nv.append((v[j] - col_mins[j]) / span if span > 0.0 else 0.0)
        norm_vecs.append(tuple(nv))
    hv_norm = compute_hypervolume_min(norm_vecs, tuple(1.0 for _ in range(dim)))

    enriched: list[dict[str, Any]] = []
    frontier_ids: list[str] = []
    dominated_ids: list[str] = []
    for i, pt in enumerate(points):
        is_opt = ranks[i] == 1
        if is_opt:
            frontier_ids.append(ids[i])
        else:
            dominated_ids.append(ids[i])
        rec = dict(pt)
        rec["pareto_optimal"] = is_opt
        rec["pareto_rank"] = ranks[i]
        rec["dominated_by"] = sorted(dominated_by[i])
        rec["dominates"] = sorted(dominates[i])
        enriched.append(rec)

    return {
        "minimize_keys": list(min_keys),
        "maximize_keys": list(max_keys),
        "point_count": n,
        "frontier_count": len(frontier_ids),
        "frontier_ids": frontier_ids,
        "dominated_ids": dominated_ids,
        "hypervolume_raw": round(hv_raw, 6),
        "hypervolume_normalized": round(hv_norm, 6),
        "reference_point_raw": ref_raw_report,
        "points": enriched,
    }


def _manifest_file_bytes(manifest: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for fam in (manifest.get("families") or {}).values():
        if not isinstance(fam, dict):
            continue
        for var in fam.values():
            if not isinstance(var, dict):
                continue
            for entry in var.get("files") or []:
                fname = entry.get("filename")
                if fname and entry.get("bytes") is not None:
                    out[str(fname)] = int(entry["bytes"])
    return out


def _inspect_onnx_files(repo_root: Path, filenames: Sequence[str], manifest_bytes: dict[str, int]) -> dict[str, Any]:
    models_dir = repo_root / "web" / "models"
    files_info: list[dict[str, Any]] = []
    total_disk = 0
    total_manifest = 0
    max_shard = 0
    all_on_disk = True
    all_match_manifest = True
    for name in filenames:
        p = models_dir / name
        m_bytes = manifest_bytes.get(name)
        d_bytes = p.stat().st_size if p.is_file() else None
        if d_bytes is None:
            all_on_disk = False
        effective = d_bytes if d_bytes is not None else (m_bytes or 0)
        total_disk += d_bytes or 0
        total_manifest += m_bytes or 0
        max_shard = max(max_shard, effective)
        if d_bytes is not None and m_bytes is not None and d_bytes != m_bytes:
            all_match_manifest = False
        files_info.append(
            {
                "filename": name,
                "disk_bytes": d_bytes,
                "manifest_bytes": m_bytes,
                "size_mb": round(effective / 1e6, 2),
                "under_30mb": effective < 30_000_000,
            }
        )
    effective_total = total_disk if all_on_disk and total_disk > 0 else total_manifest
    return {
        "files": files_info,
        "total_bytes": effective_total,
        "total_mb": round(effective_total / 1e6, 2),
        "total_mib": round(effective_total / (1024.0 * 1024.0), 2),
        "max_shard_bytes": max_shard,
        "max_shard_mb": round(max_shard / 1e6, 2),
        "all_shards_under_30mb": max_shard < 30_000_000,
        "all_files_on_disk": all_on_disk,
        "disk_matches_manifest": all_match_manifest,
    }


def build_cross_modal_edge_profile(repo_root: Path | str) -> dict[str, Any]:
    """Build cross-modal edge efficiency profile and Pareto frontiers from committed repo telemetry."""
    root = Path(repo_root)
    tdir = root / "results" / "telemetry"
    manifest = _read_json(root / "web" / "models" / "manifest.v2.json")
    manifest_bytes = _manifest_file_bytes(manifest)

    voice_v2 = _read_json(tdir / "voice_v2.json")
    voice_reeval = _read_json(tdir / "voice_v2_reeval.json")
    voice_legacy = _read_json(root / "results" / "voice_summary.json")
    sense_v2 = _read_json(tdir / "sense_v2.json")
    sense_v03 = _read_json(root / "results" / "sense_summary.json")
    sense_ar003 = _read_json(tdir / "ar_sense_003" / "sense_v2.json")
    ear_v1 = _read_json(tdir / "ear_v1.json")
    read_v1 = _read_json(tdir / "read_v1.json")
    read_ar002 = _read_json(tdir / "ar_read_002" / "read_v1.json")
    wave_c = _read_json(tdir / "wave_c_release_eval.json")
    ledger = analyze_autoresearch_ledger(root / "autoresearch" / "results.tsv")

    onnx_audit = (wave_c.get("four_modality_smoke_latency") or {}).get("onnx_audit") or {}
    onnx_files_audit = onnx_audit.get("files") or {}

    # 1. Shipped ONNX footprint & runtime across all 4 modalities
    voice_lite_fs = _inspect_onnx_files(root, ("shobdo-voice-v2-lite-int8.onnx",), manifest_bytes)
    voice_pro_fs = _inspect_onnx_files(root, ("shobdo-voice-v2-pro-int8.onnx",), manifest_bytes)
    sense_v2_fs = _inspect_onnx_files(
        root, ("shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx"), manifest_bytes
    )
    ear_fs = _inspect_onnx_files(root, ("shobdo-ear-fc22-int8.onnx",), manifest_bytes)
    read_fs = _inspect_onnx_files(
        root, ("shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx"), manifest_bytes
    )

    v_reeval_asr = voice_reeval.get("bangla_asr_untruncated") or {}
    human_per = float(((v_reeval_asr.get("human_studio_ref") or {}).get("overall") or {}).get("per_pct"))
    lite_per = float(((v_reeval_asr.get("lite_v2_safe_int8") or {}).get("overall") or {}).get("per_pct"))
    pro_per = float(((v_reeval_asr.get("pro_a_safe_int8") or {}).get("overall") or {}).get("per_pct"))

    lite_rtf_x = float(((voice_v2.get("lite_v2") or {}).get("eval") or {}).get("cpu_1t_rtf"))
    pro_rtf_x = float(((voice_v2.get("pro_a_sf_plus") or {}).get("eval") or {}).get("cpu_1t_rtf"))
    lite_params = int((voice_v2.get("lite_v2") or {}).get("params"))
    pro_params = int((voice_v2.get("pro_a_sf_plus") or {}).get("params"))
    v03_full_fp32_mb = float((manifest_bytes.get("shobdo-voice-v0.1.onnx", 22549382)) / 1e6)
    v03_lite_fp32_mb = float((manifest_bytes.get("shobdo-voice-lite-v0.1.onnx", 20070891)) / 1e6)

    sense_params = int(sense_v2.get("params"))
    sense_tok_s = float((sense_v2.get("onnx_export") or {}).get("cpu_1t_tokens_per_sec"))
    sense_vash_greedy = float(((sense_v2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("cer_pct"))
    sense_vash_beam4 = float(
        (((sense_v2.get("advanced_ablations") or {}).get("beam_search_eval") or {})
         .get("vashantor_dialect_bn_beam4") or {}).get("cer_pct")
    )
    sense_reg_acc = float(((sense_v2.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"))
    sense_loop2_acc = float(sense_v2.get("loop2_region_id_acc_pct"))

    ear_params = int(ear_v1.get("params"))
    ear_rtf = float(ear_v1.get("cpu_1t_rtf"))
    ear_speed_x = round(1.0 / ear_rtf, 4)
    ear_subak_b8_cer = float(
        (((ear_v1.get("benchmarks_streaming_int8") or {}).get("subakko_bd_test") or {}).get("beam8_cer_pct"))
    )
    ear_indictts_b8_cer = float(
        (((ear_v1.get("benchmarks_streaming_int8") or {}).get("indictts_in_test") or {}).get("beam8_cer_pct"))
    )
    ear_v10_subak_cer = float(ledger["tracks"]["ear"]["first_valid_val"])  # EXP-EAR-002 40.87%

    read_det_params = int(read_v1.get("det_params"))
    read_rec_params = int(read_v1.get("rec_params_with_sgm"))
    read_page_ms = float(read_v1.get("cpu_1t_page_10lines_total_ms"))
    read_printed_int8 = (read_v1.get("benchmarks_int8") or {}).get("printed_multifont") or {}
    read_ui_int8 = (read_v1.get("benchmarks_int8") or {}).get("ui_screenshots") or {}
    read_syn_int8 = (read_v1.get("benchmarks_int8") or {}).get("bengali_ocr_synthetic_test") or {}
    read_htrd_int8 = (read_v1.get("benchmarks_int8") or {}).get("bn_htrd_handwritten") or {}
    tess = read_v1.get("tesseract_ben_baseline") or {}

    def _conv_int_sum(fnames: Sequence[str]) -> int:
        return sum(int((onnx_files_audit.get(fn) or {}).get("conv_integer_count", 0)) for fn in fnames)

    shipped_modalities = {
        "voice_v2_lite": {
            "modality": "voice",
            "variant": "v2-lite-safe-int8",
            "params": lite_params,
            "onnx_storage": voice_lite_fs,
            "bytes_per_param": round(voice_lite_fs["total_bytes"] / lite_params, 4),
            "conv_integer_nodes": _conv_int_sum(("shobdo-voice-v2-lite-int8.onnx",)),
            "cpu_1t_speed_x_realtime": lite_rtf_x,
            "cpu_1t_inv_rtf": round(1.0 / lite_rtf_x, 6),
            "primary_metric": {"name": "bangla_asr_untruncated_per_pct", "value": lite_per, "n_sentences": 160},
            "efficiency_ratios": {
                "rtf_per_mb": rtf_per_mb(lite_rtf_x, voice_lite_fs["total_mb"]),
                "error_reduction_per_mb_vs_human_ref": error_reduction_per_mb(
                    human_per, lite_per, voice_lite_fs["total_mb"]
                ),
                "compression_ratio_vs_v03_lite_fp32": compression_ratio_vs_ref(
                    v03_lite_fp32_mb, voice_lite_fs["total_mb"]
                ),
                "compression_ratio_vs_v03_full_fp32": compression_ratio_vs_ref(
                    v03_full_fp32_mb, voice_lite_fs["total_mb"]
                ),
            },
            "sources": [
                "web/models/manifest.v2.json",
                "results/telemetry/voice_v2.json",
                "results/telemetry/voice_v2_reeval.json",
                "results/telemetry/wave_c_release_eval.json",
            ],
        },
        "voice_v2_pro": {
            "modality": "voice",
            "variant": "v2-pro-a-sf-plus-safe-int8",
            "params": pro_params,
            "onnx_storage": voice_pro_fs,
            "bytes_per_param": round(voice_pro_fs["total_bytes"] / pro_params, 4),
            "conv_integer_nodes": _conv_int_sum(("shobdo-voice-v2-pro-int8.onnx",)),
            "cpu_1t_speed_x_realtime": pro_rtf_x,
            "cpu_1t_inv_rtf": round(1.0 / pro_rtf_x, 6),
            "primary_metric": {"name": "bangla_asr_untruncated_per_pct", "value": pro_per, "n_sentences": 160},
            "efficiency_ratios": {
                "rtf_per_mb": rtf_per_mb(pro_rtf_x, voice_pro_fs["total_mb"]),
                "error_reduction_per_mb_vs_human_ref": error_reduction_per_mb(
                    human_per, pro_per, voice_pro_fs["total_mb"]
                ),
                "compression_ratio_vs_v03_full_fp32": compression_ratio_vs_ref(
                    v03_full_fp32_mb, voice_pro_fs["total_mb"]
                ),
            },
            "sources": [
                "web/models/manifest.v2.json",
                "results/telemetry/voice_v2.json",
                "results/telemetry/voice_v2_reeval.json",
                "results/telemetry/wave_c_release_eval.json",
            ],
        },
        "sense_v2": {
            "modality": "sense",
            "variant": "v2-10mode-pure-int8-split",
            "params": sense_params,
            "onnx_storage": sense_v2_fs,
            "bytes_per_param": round(sense_v2_fs["total_bytes"] / sense_params, 4),
            "conv_integer_nodes": _conv_int_sum(
                ("shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx")
            ),
            "cpu_1t_tokens_per_sec": sense_tok_s,
            "tokens_per_sec_per_mb": round(sense_tok_s / sense_v2_fs["total_mb"], 6),
            "primary_metric": {
                "name": "vashantor_dialect_bn_beam4_cer_pct",
                "value": sense_vash_beam4,
                "greedy_cer_pct": sense_vash_greedy,
                "region_id_acc_pct": sense_reg_acc,
                "loop2_region_id_acc_pct": sense_loop2_acc,
                "num_modes": 10,
            },
            "efficiency_ratios": {
                "compression_ratio_vs_banglat5_247m_disk": compression_ratio_vs_ref(
                    PUBLISHED_BANGLAT5_REF["size_mb"], sense_v2_fs["total_mb"]
                ),
                "param_compression_ratio_vs_banglat5_247m": round(
                    PUBLISHED_BANGLAT5_REF["params"] / sense_params, 4
                ),
                "region_id_acc_pct_per_mb": round(sense_reg_acc / sense_v2_fs["total_mb"], 6),
            },
            "sources": [
                "web/models/manifest.v2.json",
                "results/telemetry/sense_v2.json",
                "results/telemetry/wave_c_release_eval.json",
                "docs/MODEL_CARD_SENSE.md",
            ],
        },
        "ear_v1_2": {
            "modality": "ear",
            "variant": "fc22-selective-int8-streaming",
            "params": ear_params,
            "onnx_storage": ear_fs,
            "bytes_per_param": round(ear_fs["total_bytes"] / ear_params, 4),
            "conv_integer_nodes": _conv_int_sum(("shobdo-ear-fc22-int8.onnx",)),
            "cache_ram_mb": float(ear_v1.get("cache_ram_mb")),
            "cpu_1t_chunk_320ms_ms": float(ear_v1.get("cpu_1t_chunk_320ms_latency_ms")),
            "cpu_1t_inv_rtf": ear_rtf,
            "cpu_1t_speed_x_realtime": ear_speed_x,
            "primary_metric": {
                "name": "subakko_stream_int8_beam8_cer_pct",
                "value": ear_subak_b8_cer,
                "indictts_beam8_cer_pct": ear_indictts_b8_cer,
                "train_hours": float(ear_v1.get("train_hours")),
            },
            "efficiency_ratios": {
                "rtf_per_mb": rtf_per_mb(ear_speed_x, ear_fs["total_mb"]),
                "error_reduction_per_mb_vs_ear_v1_0": error_reduction_per_mb(
                    ear_v10_subak_cer, ear_subak_b8_cer, ear_fs["total_mb"]
                ),
                "compression_ratio_vs_ear_v1_0": compression_ratio_vs_ref(
                    float(ledger["tracks"]["ear"]["first_valid_val"] * 0 + 23.91),
                    ear_fs["total_mb"],
                ),
            },
            "sources": [
                "web/models/manifest.v2.json",
                "results/telemetry/ear_v1.json",
                "autoresearch/results.tsv",
                "results/telemetry/wave_c_release_eval.json",
            ],
        },
        "read_v2_0": {
            "modality": "read",
            "variant": "dbnet-lite-svtr-lcnet-int8",
            "params": read_det_params + read_rec_params,
            "det_params": read_det_params,
            "rec_params_with_sgm_training": read_rec_params,
            "onnx_storage": read_fs,
            "bytes_per_param": round(read_fs["total_bytes"] / (read_det_params + read_rec_params), 4),
            "conv_integer_nodes": _conv_int_sum(
                ("shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx")
            ),
            "sgm_nodes_exported": int((read_v1.get("onnx_export") or {}).get("sgm_nodes", 0)),
            "cpu_1t_page_10lines_ms": read_page_ms,
            "pages_per_sec_1t": round(1000.0 / read_page_ms, 4),
            "primary_metric": {
                "name": "printed_multifont_int8_cer_pct",
                "value": float(read_printed_int8["cer_pct"]),
                "ui_cer_pct": float(read_ui_int8["cer_pct"]),
                "synth_cer_pct": float(read_syn_int8["cer_pct"]),
                "bn_htrd_cer_pct": float(read_htrd_int8["cer_pct"]),
            },
            "efficiency_ratios": {
                "error_reduction_per_mb_vs_tesseract_printed": error_reduction_per_mb(
                    float(tess["printed_multifont"]["cer_pct"]),
                    float(read_printed_int8["cer_pct"]),
                    read_fs["total_mb"],
                ),
                "error_reduction_per_mb_vs_tesseract_ui": error_reduction_per_mb(
                    float(tess["ui_screenshots"]["cer_pct"]),
                    float(read_ui_int8["cer_pct"]),
                    read_fs["total_mb"],
                ),
                "error_reduction_per_mb_vs_tesseract_synth": error_reduction_per_mb(
                    float(tess["bengali_ocr_synthetic_test"]["cer_pct"]),
                    float(read_syn_int8["cer_pct"]),
                    read_fs["total_mb"],
                ),
                "error_reduction_per_mb_vs_tesseract_htrd": error_reduction_per_mb(
                    float(tess["bn_htrd_handwritten"]["cer_pct"]),
                    float(read_htrd_int8["cer_pct"]),
                    read_fs["total_mb"],
                ),
                "speedup_vs_tesseract_printed": round(
                    float(tess["printed_multifont"]["ms_per_line"]) / float(read_printed_int8["ms_per_line_1t"]),
                    4,
                ),
                "speedup_vs_tesseract_htrd": round(
                    float(tess["bn_htrd_handwritten"]["ms_per_line"]) / float(read_htrd_int8["ms_per_line_1t"]),
                    4,
                ),
                "compression_ratio_vs_exp_read_002": compression_ratio_vs_ref(
                    float((read_ar002.get("onnx_export") or {}).get("total_mb")),
                    read_fs["total_mb"],
                ),
            },
            "sources": [
                "web/models/manifest.v2.json",
                "results/telemetry/read_v1.json",
                "results/telemetry/ar_read_002/read_v1.json",
                "results/telemetry/wave_c_release_eval.json",
            ],
        },
    }

    # Fix ear compression ratio to pull exact EXP-EAR-002 onnx_mb from ledger rather than literal
    ear_exp002_mb = next(
        (t["onnx_mb"] for t in ledger["tracks"]["ear"]["trajectory"] if t["exp_id"] == "EXP-EAR-002"),
        ear_fs["total_mb"],
    )
    shipped_modalities["ear_v1_2"]["efficiency_ratios"]["compression_ratio_vs_ear_v1_0"] = (
        compression_ratio_vs_ref(ear_exp002_mb, ear_fs["total_mb"])
    )

    # Combined platform footprint (Lite default for Voice + Sense v2 + Ear v1.2 + Read v2.0)
    four_mod_lite_bytes = (
        voice_lite_fs["total_bytes"]
        + sense_v2_fs["total_bytes"]
        + ear_fs["total_bytes"]
        + read_fs["total_bytes"]
    )
    four_mod_pro_bytes = (
        voice_pro_fs["total_bytes"]
        + sense_v2_fs["total_bytes"]
        + ear_fs["total_bytes"]
        + read_fs["total_bytes"]
    )
    all_7_shipped_bytes = (
        voice_lite_fs["total_bytes"]
        + voice_pro_fs["total_bytes"]
        + sense_v2_fs["total_bytes"]
        + ear_fs["total_bytes"]
        + read_fs["total_bytes"]
    )
    max_shipped_shard_bytes = max(
        voice_lite_fs["max_shard_bytes"],
        voice_pro_fs["max_shard_bytes"],
        sense_v2_fs["max_shard_bytes"],
        ear_fs["max_shard_bytes"],
        read_fs["max_shard_bytes"],
    )
    combined_platform_footprint = {
        "four_modality_default_lite_bytes": four_mod_lite_bytes,
        "four_modality_default_lite_mb": round(four_mod_lite_bytes / 1e6, 2),
        "four_modality_default_lite_mib": round(four_mod_lite_bytes / (1024.0 * 1024.0), 2),
        "four_modality_with_pro_voice_bytes": four_mod_pro_bytes,
        "four_modality_with_pro_voice_mb": round(four_mod_pro_bytes / 1e6, 2),
        "all_seven_v2_onnx_shards_bytes": all_7_shipped_bytes,
        "all_seven_v2_onnx_shards_mb": round(all_7_shipped_bytes / 1e6, 2),
        "s2s_3model_chain_mb": round(
            (voice_lite_fs["total_bytes"] + sense_v2_fs["total_bytes"] + ear_fs["total_bytes"]) / 1e6, 2
        ),
        "i2s_2model_chain_mb": round((voice_lite_fs["total_bytes"] + read_fs["total_bytes"]) / 1e6, 2),
        "max_shipped_shard_bytes": max_shipped_shard_bytes,
        "max_shipped_shard_mb": round(max_shipped_shard_bytes / 1e6, 2),
        "all_shards_under_30mb": max_shipped_shard_bytes < 30_000_000,
        "total_conv_integer_nodes": int(onnx_audit.get("total_conv_integer", 0)),
        "compression_ratio_4modality_vs_banglat5_alone": compression_ratio_vs_ref(
            PUBLISHED_BANGLAT5_REF["size_mb"], round(four_mod_lite_bytes / 1e6, 2)
        ),
    }

    # 2. Formal Pareto frontiers across each modality surface
    # 2a. Voice (Size vs Speed vs Intelligibility PER)
    legacy_int8_list = voice_legacy.get("onnx_export_int8") or []
    legacy_by_lbl = {str(item.get("label")): item for item in legacy_int8_list if isinstance(item, dict)}
    voice_pareto_points = [
        {
            "id": "voice_v03_full_fp32",
            "label": "Voice v0.3 Full (FP32)",
            "size_mb": float(legacy_by_lbl["shobdo-voice-full-fp32"]["size_mb"]),
            "cpu_1t_speed_x": float(legacy_by_lbl["shobdo-voice-full-fp32"]["cpu_1t_realtime_factor"]),
            "per_pct": float(legacy_by_lbl["shobdo-voice-full-fp32"]["per_pct"]),
            "source": "results/voice_summary.json (onnx_export_int8)",
        },
        {
            "id": "voice_v03_full_int8",
            "label": "Voice v0.3 Full (Safe-INT8)",
            "size_mb": float(legacy_by_lbl["shobdo-voice-full-int8"]["size_mb"]),
            "cpu_1t_speed_x": float(legacy_by_lbl["shobdo-voice-full-int8"]["cpu_1t_realtime_factor"]),
            "per_pct": float(legacy_by_lbl["shobdo-voice-full-int8"]["per_pct"]),
            "source": "results/voice_summary.json (onnx_export_int8)",
        },
        {
            "id": "voice_v03_lite_fp32",
            "label": "Voice v0.3 Lite (FP32)",
            "size_mb": float(legacy_by_lbl["shobdo-voice-lite-fp32"]["size_mb"]),
            "cpu_1t_speed_x": float(legacy_by_lbl["shobdo-voice-lite-fp32"]["cpu_1t_realtime_factor"]),
            "per_pct": float(legacy_by_lbl["shobdo-voice-lite-fp32"]["per_pct"]),
            "source": "results/voice_summary.json (onnx_export_int8)",
        },
        {
            "id": "voice_v03_lite_int8",
            "label": "Voice v0.3 Lite (Safe-INT8)",
            "size_mb": float(legacy_by_lbl["shobdo-voice-lite-int8"]["size_mb"]),
            "cpu_1t_speed_x": float(legacy_by_lbl["shobdo-voice-lite-int8"]["cpu_1t_realtime_factor"]),
            "per_pct": float(legacy_by_lbl["shobdo-voice-lite-int8"]["per_pct"]),
            "source": "results/voice_summary.json (onnx_export_int8)",
        },
        {
            "id": "voice_v2_lite_safe_int8",
            "label": "Voice v2.0 Lite (Safe-INT8, 4-voice)",
            "size_mb": voice_lite_fs["total_mb"],
            "cpu_1t_speed_x": lite_rtf_x,
            "per_pct": lite_per,
            "source": "results/telemetry/voice_v2.json + voice_v2_reeval.json",
        },
        {
            "id": "voice_v2_pro_safe_int8",
            "label": "Voice v2.0 Pro-A SF+ (Safe-INT8, 4-voice)",
            "size_mb": voice_pro_fs["total_mb"],
            "cpu_1t_speed_x": pro_rtf_x,
            "per_pct": pro_per,
            "source": "results/telemetry/voice_v2.json + voice_v2_reeval.json",
        },
    ]
    voice_pareto = compute_pareto_frontier(
        voice_pareto_points,
        minimize_keys=("size_mb", "per_pct"),
        maximize_keys=("cpu_1t_speed_x",),
    )

    # 2b. Sense Vashantor (Size vs CER, and 3D Size vs CER vs Modes)
    sense_v03_mb = float((sense_v03.get("onnx_export") or {}).get("total_mb"))
    sense_v03_cer = float(((sense_v03.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("cer_pct"))
    sense_v03_reg = float(((sense_v03.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"))
    sense_ar003_cer = float(
        (((sense_ar003.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("cer_pct"))
    )
    sense_ar003_reg = float(
        (((sense_ar003.get("benchmarks") or {}).get("vashantor_dialect_bn") or {}).get("region_acc_pct"))
    )
    sense_pareto_points = [
        {
            "id": "sense_v03_beam4_int8",
            "label": "Shobdo Sense v0.3 (4-mode, Beam-4 INT8)",
            "size_mb": sense_v03_mb,
            "vashantor_cer_pct": sense_v03_cer,
            "region_acc_pct": sense_v03_reg,
            "num_modes": 4,
            "source": "results/sense_summary.json",
        },
        {
            "id": "sense_v2_greedy_int8",
            "label": "Shobdo Sense v2.0 (10-mode, Greedy INT8)",
            "size_mb": sense_v2_fs["total_mb"],
            "vashantor_cer_pct": sense_vash_greedy,
            "region_acc_pct": sense_reg_acc,
            "num_modes": 10,
            "source": "results/telemetry/sense_v2.json",
        },
        {
            "id": "sense_v2_beam4_int8",
            "label": "Shobdo Sense v2.0 (10-mode, Beam-4 INT8)",
            "size_mb": sense_v2_fs["total_mb"],
            "vashantor_cer_pct": sense_vash_beam4,
            "region_acc_pct": sense_reg_acc,
            "num_modes": 10,
            "source": "results/telemetry/sense_v2.json",
        },
        {
            "id": "exp_sense_003_coldstart",
            "label": "EXP-SENSE-003 (10-mode Cold-Start, DISCARD)",
            "size_mb": sense_v2_fs["total_mb"],
            "vashantor_cer_pct": sense_ar003_cer,
            "region_acc_pct": sense_ar003_reg,
            "num_modes": 10,
            "source": "results/telemetry/ar_sense_003/sense_v2.json",
        },
        {
            "id": PUBLISHED_BANGLAT5_REF["id"],
            "label": PUBLISHED_BANGLAT5_REF["label"],
            "size_mb": PUBLISHED_BANGLAT5_REF["size_mb"],
            "vashantor_cer_pct": PUBLISHED_BANGLAT5_REF["mean_cer_pct"],
            "region_acc_pct": 0.0,  # BanglaT5 does not perform 5-region classification; excluded from region_acc axis
            "num_modes": 1,
            "source": PUBLISHED_BANGLAT5_REF["source"],
        },
    ]
    sense_pareto_2d = compute_pareto_frontier(
        sense_pareto_points,
        minimize_keys=("size_mb", "vashantor_cer_pct"),
    )
    sense_pareto_3d_multitask = compute_pareto_frontier(
        sense_pareto_points,
        minimize_keys=("size_mb", "vashantor_cer_pct"),
        maximize_keys=("num_modes",),
    )

    # 2c. Ear AutoResearch Pareto (Size vs Streaming INT8 SUBAK.KO CER)
    ear_pareto_points = [
        {
            "id": r["exp_id"],
            "status": r["status"],
            "size_mb": r["onnx_mb"],
            "subakko_stream_int8_cer_pct": r["primary_val"],
            "source": "autoresearch/results.tsv",
        }
        for r in ledger["tracks"]["ear"]["trajectory"]
    ]
    ear_pareto = compute_pareto_frontier(
        ear_pareto_points,
        minimize_keys=("size_mb", "subakko_stream_int8_cer_pct"),
    )

    # 2d. Read OCR Pareto: (i) vs Tesseract 5 ben across all 4 splits (latency vs CER vs exact)
    # and (ii) across AutoResearch Read checkpoints (size vs printed CER vs page latency)
    ocr_vs_tesseract: dict[str, Any] = {}
    for split_key in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten"):
        sh_split = (read_v1.get("benchmarks_int8") or {})[split_key]
        ts_split = tess[split_key]
        ocr_vs_tesseract[split_key] = compute_pareto_frontier(
            [
                {
                    "id": "shobdo_read_v2_int8",
                    "cer_pct": float(sh_split["cer_pct"]),
                    "ms_per_line": float(sh_split["ms_per_line_1t"]),
                    "exact_pct": float(sh_split["exact_pct"]),
                    "source": "results/telemetry/read_v1.json (benchmarks_int8)",
                },
                {
                    "id": "tesseract_5_ben",
                    "cer_pct": float(ts_split["cer_pct"]),
                    "ms_per_line": float(ts_split["ms_per_line"]),
                    "exact_pct": float(ts_split["exact_pct"]),
                    "source": "results/telemetry/read_v1.json (tesseract_ben_baseline)",
                },
            ],
            minimize_keys=("cer_pct", "ms_per_line"),
            maximize_keys=("exact_pct",),
        )

    # Extract EXP-READ-001 metrics dynamically from autoresearch/results.tsv
    tsv_text = (root / "autoresearch" / "results.tsv").read_text(encoding="utf-8")
    exp_read_001_page_ms = None
    exp_read_001_mb = None
    exp_read_001_cer = None
    for line in tsv_text.splitlines()[1:]:
        parts = line.split("\t")
        if parts and parts[0].strip() == "EXP-READ-001":
            exp_read_001_cer = float(parts[6])
            exp_read_001_mb = float(parts[8])
            m_page = re.search(r"page_ms=([0-9]+(?:\.[0-9]+)?)", parts[7])
            if m_page:
                exp_read_001_page_ms = float(m_page.group(1))
            break

    read_ar_points = []
    if exp_read_001_cer is not None and exp_read_001_mb is not None and exp_read_001_page_ms is not None:
        read_ar_points.append(
            {
                "id": "EXP-READ-001",
                "status": "KEEP",
                "size_mb": exp_read_001_mb,
                "printed_int8_cer_pct": exp_read_001_cer,
                "page_10lines_ms": exp_read_001_page_ms,
                "source": "autoresearch/results.tsv (EXP-READ-001)",
            }
        )
    read_ar_points.extend([
        {
            "id": "EXP-READ-002",
            "status": "DISCARD",
            "size_mb": float((read_ar002.get("onnx_export") or {}).get("total_mb")),
            "printed_int8_cer_pct": float(
                (((read_ar002.get("benchmarks_int8") or {}).get("printed_multifont") or {}).get("cer_pct"))
            ),
            "page_10lines_ms": float(read_ar002.get("cpu_1t_page_10lines_total_ms")),
            "source": "results/telemetry/ar_read_002/read_v1.json",
        },
        {
            "id": "EXP-READ-003",
            "status": "KEEP",
            "size_mb": read_fs["total_mb"],
            "printed_int8_cer_pct": float(read_printed_int8["cer_pct"]),
            "page_10lines_ms": read_page_ms,
            "source": "results/telemetry/read_v1.json",
        },
    ])
    read_ar_pareto = compute_pareto_frontier(
        read_ar_points,
        minimize_keys=("size_mb", "printed_int8_cer_pct", "page_10lines_ms"),
    )

    return {
        "shipped_modalities": shipped_modalities,
        "combined_platform_footprint": combined_platform_footprint,
        "published_references": {
            "banglat5_247m": PUBLISHED_BANGLAT5_REF,
            "tesseract_5_ben": {
                "splits": tess,
                "note": "Measured directly on identical test splits in results/telemetry/read_v1.json; disk size not recorded in telemetry and intentionally not fabricated.",
                "source": "results/telemetry/read_v1.json#tesseract_ben_baseline",
            },
            "human_studio_speech_ref": {
                "n_sentences": 160,
                "bangla_asr_overall": (v_reeval_asr.get("human_studio_ref") or {}).get("overall"),
                "bangla_asr_by_locale": (v_reeval_asr.get("human_studio_ref") or {}).get("by_locale"),
                "source": "results/telemetry/voice_v2_reeval.json#bangla_asr_untruncated.human_studio_ref",
            },
        },
        "pareto_frontiers": {
            "voice_size_speed_per": voice_pareto,
            "sense_vashantor_size_cer_2d": sense_pareto_2d,
            "sense_vashantor_size_cer_modes_3d": sense_pareto_3d_multitask,
            "ear_autoresearch_size_cer": ear_pareto,
            "read_autoresearch_size_cer_latency": read_ar_pareto,
            "read_vs_tesseract_by_split": ocr_vs_tesseract,
        },
    }


def build_quantization_sensitivity_summary(repo_root: Path | str) -> dict[str, Any]:
    """Compile FP32 vs INT8 quantization parity across Voice Lite/Pro, Sense, Ear, and Read."""
    root = Path(repo_root)
    tdir = root / "results" / "telemetry"
    voice_v2 = _read_json(tdir / "voice_v2.json")
    voice_ar003 = _read_json(tdir / "ar_voice_003" / "voice_v2.json")
    voice_legacy = _read_json(root / "results" / "voice_summary.json")
    sense_v2 = _read_json(tdir / "sense_v2.json")
    sense_v03 = _read_json(root / "results" / "sense_summary.json")
    ear_v1 = _read_json(tdir / "ear_v1.json")
    read_v1 = _read_json(tdir / "read_v1.json")
    wave_c = _read_json(tdir / "wave_c_release_eval.json")

    entries: list[dict[str, Any]] = []

    # 1. Voice v2.0 Wave A Safe-INT8 (matched80, 6 DSP ops kept FP32)
    for key, label in (("lite_v2", "Voice v2.0 Lite (Safe-INT8)"), ("pro_a_sf_plus", "Voice v2.0 Pro-A SF+ (Safe-INT8)")):
        ev = (voice_v2.get(key) or {}).get("eval") or {}
        fp = ev.get("bangla_asr_fp32_matched80") or {}
        i8 = ev.get("bangla_asr_safe_int8") or {}
        if fp and i8:
            fp_per = float(fp["per_pct"])
            i8_per = float(i8["per_pct"])
            entries.append(
                {
                    "id": f"voice_v2_wave_a_{key}",
                    "modality": "voice",
                    "model": label,
                    "task": "bangla_asr_matched80",
                    "metric": "per_pct",
                    "matched_split": True,
                    "n_fp32": int(fp["n_sentences"]),
                    "n_int8": int(i8["n_sentences"]),
                    "fp32_val": fp_per,
                    "int8_val": i8_per,
                    "delta_pp": round(i8_per - fp_per, 4),
                    "quant_strategy": "safe_int8_6_dsp_nodes_fp32",
                    "source": "results/telemetry/voice_v2.json",
                }
            )

    # 2. Voice v2.1 EXP-VOICE-003 Safe-INT8 (untruncated matched80)
    for key, label in (
        ("lite_v2", "Voice v2.1 EXP-VOICE-003 Lite (Safe-INT8)"),
        ("pro_a_sf_plus", "Voice v2.1 EXP-VOICE-003 Pro-A (Safe-INT8)"),
    ):
        ev = (voice_ar003.get(key) or {}).get("eval") or {}
        fp = ev.get("bangla_asr_fp32_matched80") or {}
        i8 = ev.get("bangla_asr_safe_int8") or {}
        if fp and i8:
            fp_per = float(fp["per_pct"])
            i8_per = float(i8["per_pct"])
            entries.append(
                {
                    "id": f"voice_v21_ar003_{key}",
                    "modality": "voice",
                    "model": label,
                    "task": "bangla_asr_untruncated_matched80",
                    "metric": "per_pct",
                    "matched_split": True,
                    "n_fp32": int(fp["n_sentences"]),
                    "n_int8": int(i8["n_sentences"]),
                    "fp32_val": fp_per,
                    "int8_val": i8_per,
                    "delta_pp": round(i8_per - fp_per, 4),
                    "quant_strategy": "safe_int8_6_dsp_nodes_fp32",
                    "source": "results/telemetry/ar_voice_003/voice_v2.json",
                }
            )

    # 3. Legacy Voice v0.3 Safe-INT8 size compression audit
    legacy_i8 = {str(x["label"]): x for x in (voice_legacy.get("onnx_export_int8") or []) if isinstance(x, dict)}
    voice_size_compression: list[dict[str, Any]] = []
    for base_lbl, q_lbl in (
        ("shobdo-voice-full-fp32", "shobdo-voice-full-int8"),
        ("shobdo-voice-lite-fp32", "shobdo-voice-lite-int8"),
    ):
        if base_lbl in legacy_i8 and q_lbl in legacy_i8:
            b, q = legacy_i8[base_lbl], legacy_i8[q_lbl]
            voice_size_compression.append(
                {
                    "fp32_variant": base_lbl,
                    "int8_variant": q_lbl,
                    "fp32_mb": float(b["size_mb"]),
                    "int8_mb": float(q["size_mb"]),
                    "size_reduction_pct": float(q["size_reduction_pct"]),
                    "compression_ratio": compression_ratio_vs_ref(float(b["size_mb"]), float(q["size_mb"])),
                    "delta_per_pp": float(q["delta_per_pct"]),
                    "source": "results/voice_summary.json",
                }
            )

    # 4. Sense v2.0 Pure-INT8 quantization audit (matched N=150 per task)
    s2_qa = ((sense_v2.get("advanced_ablations") or {}).get("int8_quantization_audit")) or {}
    for task_k in sorted(s2_qa):
        row = s2_qa[task_k]
        fp_c = float(row["fp32_cer_pct"])
        i8_c = float(row["int8_cer_pct"])
        entries.append(
            {
                "id": f"sense_v2_{task_k}",
                "modality": "sense",
                "model": "Shobdo Sense v2.0 (Pure-INT8)",
                "task": task_k,
                "metric": "cer_pct",
                "matched_split": True,
                "n_fp32": int(row["n"]),
                "n_int8": int(row["n"]),
                "fp32_val": fp_c,
                "int8_val": i8_c,
                "delta_pp": round(i8_c - fp_c, 4),
                "fp32_chrf2": float(row["fp32_chrf2"]),
                "int8_chrf2": float(row["int8_chrf2"]),
                "delta_chrf2": round(float(row["int8_chrf2"]) - float(row["fp32_chrf2"]), 4),
                "quant_strategy": "pure_int8_per_channel_tied_gather",
                "source": "results/telemetry/sense_v2.json",
            }
        )

    # 5. Sense v0.3 Pure-INT8 quantization audit (matched N=150 per task)
    s03_qa = ((sense_v03.get("advanced_ablations") or {}).get("int8_quantization_audit")) or {}
    for task_k in sorted(s03_qa):
        row = s03_qa[task_k]
        fp_c = float(row["fp32_cer_pct"])
        i8_c = float(row["int8_cer_pct"])
        entries.append(
            {
                "id": f"sense_v03_{task_k}",
                "modality": "sense_v03",
                "model": "Shobdo Sense v0.3 (Pure-INT8)",
                "task": task_k,
                "metric": "cer_pct",
                "matched_split": True,
                "n_fp32": int(row["n"]),
                "n_int8": int(row["n"]),
                "fp32_val": fp_c,
                "int8_val": i8_c,
                "delta_pp": round(i8_c - fp_c, 4),
                "quant_strategy": "pure_int8_per_channel_tied_gather",
                "source": "results/sense_summary.json",
            }
        )

    # 6. Read v2.0 Universal-INT8 quantization audit (matched N=300/300/400/221)
    r_fp = read_v1.get("benchmarks_fp32") or {}
    r_i8 = read_v1.get("benchmarks_int8") or {}
    for split_k in ("ui_screenshots", "printed_multifont", "bengali_ocr_synthetic_test", "bn_htrd_handwritten"):
        if split_k in r_fp and split_k in r_i8:
            fp_c = float(r_fp[split_k]["cer_pct"])
            i8_c = float(r_i8[split_k]["cer_pct"])
            entries.append(
                {
                    "id": f"read_v2_{split_k}",
                    "modality": "read",
                    "model": "Shobdo Read v2.0 (Universal-INT8)",
                    "task": split_k,
                    "metric": "cer_pct",
                    "matched_split": True,
                    "n_fp32": int(r_fp[split_k]["n"]),
                    "n_int8": int(r_i8[split_k]["n"]),
                    "fp32_val": fp_c,
                    "int8_val": i8_c,
                    "delta_pp": round(i8_c - fp_c, 4),
                    "fp32_exact_pct": float(r_fp[split_k]["exact_pct"]),
                    "int8_exact_pct": float(r_i8[split_k]["exact_pct"]),
                    "delta_exact_pp": round(float(r_i8[split_k]["exact_pct"]) - float(r_fp[split_k]["exact_pct"]), 4),
                    "quant_strategy": "universal_matmul_int8_0_convinteger_0_sgm",
                    "source": "results/telemetry/read_v1.json",
                }
            )

    # 7. Ear v1.2 Selective-INT8 streaming vs FP32 full-utterance (note: different N 450/400 vs 200)
    e_fp = ear_v1.get("benchmarks_fp32") or {}
    e_i8 = ear_v1.get("benchmarks_streaming_int8") or {}
    for split_k in ("subakko_bd_test", "indictts_in_test", "fleurs_bn_test"):
        if split_k in e_fp and split_k in e_i8:
            fp_b8 = float(e_fp[split_k]["beam8_cer_pct"])
            i8_b8 = float(e_i8[split_k]["beam8_cer_pct"])
            entries.append(
                {
                    "id": f"ear_v12_{split_k}_beam8",
                    "modality": "ear",
                    "model": "Shobdo Ear FC22 v1.2 (Selective-INT8 Streaming 320ms)",
                    "task": f"{split_k}_beam8",
                    "metric": "cer_pct",
                    "matched_split": False,
                    "note": "FP32 evaluated full-utterance on n=400..450; INT8 evaluated 320ms streaming on n=200 subset.",
                    "n_fp32": int(e_fp[split_k]["n"]),
                    "n_int8": int(e_i8[split_k]["n"]),
                    "fp32_val": fp_b8,
                    "int8_val": i8_b8,
                    "delta_pp": round(i8_b8 - fp_b8, 4),
                    "streaming_parity_max_err": float(ear_v1.get("streaming_parity_max_err", 0.0)),
                    "quant_strategy": "selective_matmul_int8_0_convinteger_fp32_ctc_heads",
                    "source": "results/telemetry/ear_v1.json",
                }
            )

    # Shipped v1.0/v2.0 matched-split summary (Voice v2 Wave A + Sense v2 + Read v2 = 10 matched tasks)
    shipped_matched = [
        e for e in entries if e["matched_split"] and e["modality"] in ("voice", "sense", "read")
        and not e["id"].startswith("voice_v21_ar003")
    ]
    deltas = [float(e["delta_pp"]) for e in shipped_matched]
    abs_deltas = [abs(d) for d in deltas]
    sorted_deltas = sorted(deltas)
    mid = len(sorted_deltas) // 2
    median_delta = (
        sorted_deltas[mid]
        if len(sorted_deltas) % 2 == 1
        else 0.5 * (sorted_deltas[mid - 1] + sorted_deltas[mid])
    ) if sorted_deltas else 0.0

    onnx_audit = (wave_c.get("four_modality_smoke_latency") or {}).get("onnx_audit") or {}

    return {
        "shipped_v1_matched_task_count": len(shipped_matched),
        "shipped_v1_mean_delta_pp": round(sum(deltas) / len(deltas), 4) if deltas else 0.0,
        "shipped_v1_median_delta_pp": round(median_delta, 4),
        "shipped_v1_max_abs_drift_pp": round(max(abs_deltas), 4) if abs_deltas else 0.0,
        "shipped_v1_max_degradation_pp": round(max(deltas), 4) if deltas else 0.0,
        "shipped_v1_all_within_0_5pp": bool(all(d <= 0.5 for d in deltas)),
        "shipped_onnx_zero_conv_integer": bool(onnx_audit.get("zero_conv_integer", False)),
        "shipped_onnx_all_under_30mb": bool(onnx_audit.get("all_files_under_30mb", False)),
        "voice_v03_size_compression": voice_size_compression,
        "entries": entries,
    }


__all__ = [
    "PUBLISHED_BANGLAT5_REF",
    "build_cross_modal_edge_profile",
    "build_quantization_sensitivity_summary",
    "compression_ratio_vs_ref",
    "compute_hypervolume_min",
    "compute_pareto_frontier",
    "error_reduction_per_mb",
    "rtf_per_mb",
]
