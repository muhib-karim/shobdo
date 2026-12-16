"""Pure-stdlib statistical significance, scaling-law, and AutoResearch ledger engine for Shobdo-Bench."""

from __future__ import annotations

from collections.abc import Sequence
import csv
import math
from pathlib import Path
import random
from typing import Any

Z_95, Z_99 = 1.959963984540054, 2.5758293035489004
REQUIRED_LEDGER_COLUMNS = ("exp_id", "track", "commit", "gpu", "budget_s", "primary_metric", "primary_val", "secondary_summary", "onnx_mb", "status", "description")
VALID_LEDGER_STATUSES = frozenset(("BASELINE", "KEEP", "DISCARD", "CRASH"))


def _validate_int_count(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def sanitize_finite(obj: Any, *, path: str = "$") -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {str(k): sanitize_finite(v, path=f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(v, path=f"{path}[{i}]") for i, v in enumerate(obj)]
    raise TypeError(f"Unsupported JSON type at {path}: {type(obj).__name__}")


def normal_cdf(z: float) -> float:
    return 0.5 * math.erfc(-_validate_finite_float("z", z) / math.sqrt(2.0))


def two_sided_p_from_z(z: float) -> float:
    return math.erfc(abs(_validate_finite_float("z", z)) / math.sqrt(2.0))


def log10_two_sided_p_from_z(z: float) -> float:
    az = abs(_validate_finite_float("z", z))
    if az == 0.0:
        return 0.0
    if (p := math.erfc(az / math.sqrt(2.0))) > 1e-300:
        return math.log10(p)
    iz2 = 1.0 / (az * az)
    return (-0.5 * az * az - math.log(az * math.sqrt(math.pi / 2.0)) + math.log(max(1e-12, 1.0 - iz2 + 3.0 * iz2 * iz2))) / math.log(10.0)


def _format_p_value(p: float) -> float:
    return 0.0 if p == 0.0 else (float(f"{p:.6e}") if p < 1e-4 else round(p, 6))


def pct_to_count(pct: float, n: int) -> int:
    if (ni := _validate_int_count("n", n)) <= 0:
        raise ValueError(f"n must be positive, got {ni}")
    if not (0.0 <= (pf := _validate_finite_float("pct", pct)) <= 100.0):
        raise ValueError(f"pct must lie in [0, 100], got {pf}")
    return max(0, min(ni, int(round((pf / 100.0) * ni))))


def _wilson_bounds_raw(k: int, n: int, z: float) -> tuple[float, float, float, float]:
    ki, ni, zf = _validate_int_count("k", k), _validate_int_count("n", n), _validate_finite_float("z", z)
    if ni <= 0 or ki < 0 or ki > ni or zf <= 0.0:
        raise ValueError(f"Invalid Wilson args k={ki}, n={ni}, z={zf}")
    p, z2 = ki / ni, zf * zf
    denom = 1.0 + z2 / ni
    center, margin = (p + z2 / (2.0 * ni)) / denom, (zf * math.sqrt((p * (1.0 - p)) / ni + z2 / (4.0 * ni * ni))) / denom
    return p, max(0.0, center - margin), min(1.0, center + margin), center


def wilson_ci(k: int, n: int, z: float = Z_95) -> dict[str, float | int]:
    p, low, high, center = _wilson_bounds_raw(k, n, z)
    return {"k": int(k), "n": int(n), "z": round(float(z), 6), "proportion": round(p, 6), "lower": round(low, 6), "upper": round(high, 6),
            "center": round(center, 6), "half_width": round((high - low) / 2.0, 6), "pct": round(p * 100.0, 4), "ci_low_pct": round(low * 100.0, 4), "ci_high_pct": round(high * 100.0, 4)}


def cohens_h(p1: float, p2: float) -> float:
    f1, f2 = _validate_finite_float("p1", p1), _validate_finite_float("p2", p2)
    if not (0.0 <= f1 <= 1.0 and 0.0 <= f2 <= 1.0):
        raise ValueError(f"Proportions must lie in [0, 1], got p1={f1}, p2={f2}")
    return 2.0 * math.asin(math.sqrt(f1)) - 2.0 * math.asin(math.sqrt(f2))


def cohens_h_interpretation(h: float) -> str:
    ah = abs(_validate_finite_float("h", h))
    return "negligible" if ah < 0.20 else ("small" if ah < 0.50 else ("medium" if ah < 0.80 else "large"))


def newcombe_wilson_diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = Z_95) -> dict[str, float | int | bool]:
    p1, l1, u1, _ = _wilson_bounds_raw(k1, n1, z)
    p2, l2, u2, _ = _wilson_bounds_raw(k2, n2, z)
    diff = p1 - p2
    cl, ch = max(-1.0, diff - math.hypot(p1 - l1, u2 - p2)), min(1.0, diff + math.hypot(u1 - p1, p2 - l2))
    return {"k1": int(k1), "n1": int(n1), "k2": int(k2), "n2": int(n2), "z": round(float(z), 6), "p1": round(p1, 6), "p2": round(p2, 6),
            "diff": round(diff, 6), "ci_low": round(cl, 6), "ci_high": round(ch, 6), "diff_pct": round(diff * 100.0, 4),
            "ci_low_pct": round(cl * 100.0, 4), "ci_high_pct": round(ch * 100.0, 4), "excludes_zero": bool(cl > 0.0 or ch < 0.0)}


def two_proportion_z_test(k1: int, n1: int, k2: int, n2: int, z: float = Z_95) -> dict[str, Any]:
    c1, c2, nw = wilson_ci(k1, n1, z=z), wilson_ci(k2, n2, z=z), newcombe_wilson_diff_ci(k1, n1, k2, n2, z=z)
    p1, p2, pp = k1 / n1, k2 / n2, (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(0.0, pp * (1.0 - pp) * (1.0 / n1 + 1.0 / n2)))
    zs, pv, l10 = (0.0, 1.0, 0.0) if se == 0.0 else ((p1 - p2) / se, two_sided_p_from_z((p1 - p2) / se), log10_two_sided_p_from_z((p1 - p2) / se))
    h = cohens_h(p1, p2)
    return {"k1": int(k1), "n1": int(n1), "k2": int(k2), "n2": int(n2), "p1_pct": round(p1 * 100.0, 4), "p2_pct": round(p2 * 100.0, 4),
            "diff_pct": round((p1 - p2) * 100.0, 4), "pooled_proportion": round(pp, 6), "pooled_se": round(se, 6), "z_stat": round(zs, 6),
            "p_value": _format_p_value(pv), "log10_p_value": round(l10, 4), "significant_05": bool(pv < 0.05), "significant_01": bool(pv < 0.01),
            "significant_001": bool(pv < 0.001), "cohens_h": round(h, 6), "effect_size_label": cohens_h_interpretation(h),
            "relative_ratio": round(p1 / p2, 6) if p2 > 0.0 else None, "wilson_1": c1, "wilson_2": c2, "newcombe_wilson_ci": nw}


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if not m:
        return []
    clean = [_validate_finite_float(f"p_values[{i}]", p) for i, p in enumerate(p_values)]
    for i, p in enumerate(clean):
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p_values[{i}] must lie in [0, 1], got {p}")
    adj, rmax = [0.0] * m, 0.0
    for rank, idx in enumerate(sorted(range(m), key=lambda i: clean[i])):
        rmax = max(rmax, min(1.0, clean[idx] * (m - rank)))
        adj[idx] = _format_p_value(rmax)
    return adj


def paired_bootstrap_ci(scores_a: Sequence[float], scores_b: Sequence[float], *, n_resamples: int = 2000, alpha: float = 0.05, seed: int = 20261206) -> dict[str, Any]:
    if len(scores_a) != len(scores_b) or not scores_a or isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 10:
        raise ValueError("Invalid paired_bootstrap_ci arguments")
    af = _validate_finite_float("alpha", alpha)
    if not (0.0 < af < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {af}")
    av, bv = [_validate_finite_float(f"scores_a[{i}]", v) for i, v in enumerate(scores_a)], [_validate_finite_float(f"scores_b[{i}]", v) for i, v in enumerate(scores_b)]
    n = len(av)
    diffs = [a - b for a, b in zip(av, bv)]
    ma, mb, obs = sum(av) / n, sum(bv) / n, sum(diffs) / n
    std_d = math.sqrt(max(0.0, sum((d - obs) ** 2 for d in diffs) / (n - 1))) if n >= 2 else 0.0
    rng = random.Random(seed)
    boot = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    bmean = sum(boot) / n_resamples
    bse = math.sqrt(sum((x - bmean) ** 2 for x in boot) / max(n_resamples - 1, 1))
    cl, ch = boot[max(0, int(round((af / 2.0) * (n_resamples - 1))))], boot[min(n_resamples - 1, int(round((1.0 - af / 2.0) * (n_resamples - 1))))]
    if all(d == 0.0 for d in diffs):
        pv, pmode = 1.0, "degenerate_zero"
    elif n <= 12:
        tot = 1 << n
        pv, pmode = sum(1 for m in range(tot) if abs(sum(diffs[b] if ((m >> b) & 1) else -diffs[b] for b in range(n)) / n) >= abs(obs) - 1e-12) / tot, f"exact_2^{n}"
    else:
        pv, pmode = (sum(1 for _ in range(n_resamples) if abs(sum(d if rng.random() < 0.5 else -d for d in diffs) / n) >= abs(obs) - 1e-12) + 1.0) / (n_resamples + 1.0), "monte_carlo"
    return {"n": n, "seed": int(seed), "n_resamples": n_resamples, "alpha": af, "mean_a": round(ma, 6), "mean_b": round(mb, 6),
            "diff_mean": round(obs, 6), "diff_std": round(std_d, 6), "bootstrap_se": round(bse, 6), "ci_low": round(cl, 6),
            "ci_high": round(ch, 6), "excludes_zero": bool(cl > 0.0 or ch < 0.0), "cohens_dz": round((obs / std_d) if std_d > 0.0 else 0.0, 6),
            "p_value": _format_p_value(pv), "permutation_mode": pmode}


def fit_power_law_scaling(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("xs and ys must have equal length >= 2")
    xv, yv = [_validate_finite_float(f"xs[{i}]", x) for i, x in enumerate(xs)], [_validate_finite_float(f"ys[{i}]", y) for i, y in enumerate(ys)]
    if any(x <= 0.0 for x in xv) or any(y <= 0.0 for y in yv):
        raise ValueError("All xs and ys must be strictly positive for log-log power-law fit")
    lx, ly, n = [math.log(x) for x in xv], [math.log(y) for y in yv], len(xv)
    mx, my = sum(lx) / n, sum(ly) / n
    if (sxx := sum((u - mx) ** 2 for u in lx)) <= 0.0:
        raise ValueError("xs must contain at least two distinct values")
    slope = sum((u - mx) * (v - my) for u, v in zip(lx, ly)) / sxx
    intercept = my - slope * mx
    alpha, scale_c = -slope, math.exp(intercept)
    ss_res, ss_tot = sum((v - (intercept + slope * u)) ** 2 for u, v in zip(lx, ly)), sum((v - my) ** 2 for v in ly)
    preds = [scale_c * (x ** slope) for x in xv]
    return {"n": n, "exponent_alpha": round(alpha, 6), "log_slope": round(slope, 6), "log_intercept": round(intercept, 6), "scale_c": round(scale_c, 6),
            "r_squared_loglog": round(1.0 if ss_tot == 0.0 else max(0.0, 1.0 - ss_res / ss_tot), 6),
            "max_abs_rel_err": round(max(abs(yh - y) / y for yh, y in zip(preds, yv)), 6),
            "xs": [round(x, 6) for x in xv], "ys": [round(y, 6) for y in yv], "fitted_ys": [round(yh, 6) for yh in preds]}


def analyze_autoresearch_ledger(tsv_path: Path | str) -> dict[str, Any]:
    path = Path(tsv_path)
    if not path.is_file():
        raise FileNotFoundError(f"AutoResearch ledger not found: {path}")
    rows, seen = [], set()
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if tuple(reader.fieldnames or ()) != REQUIRED_LEDGER_COLUMNS:
            raise ValueError(f"Invalid TSV header {reader.fieldnames!r}; expected {REQUIRED_LEDGER_COLUMNS!r}")
        for raw in reader:
            eid, st = (raw["exp_id"] or "").strip(), (raw["status"] or "").strip()
            if not eid or eid in seen or st not in VALID_LEDGER_STATUSES:
                raise ValueError(f"Invalid row exp_id={eid!r} status={st!r}")
            seen.add(eid)
            bs, pv, mb = (_validate_finite_float(f"{eid}.{k}", float(raw[k])) for k in ("budget_s", "primary_val", "onnx_mb"))
            if bs < 0.0 or mb < 0.0:
                raise ValueError(f"Negative budget_s or onnx_mb in {eid}")
            rows.append({**{k: (raw[k] or "").strip() for k in ("track", "commit", "gpu", "primary_metric", "secondary_summary", "description")},
                         "exp_id": eid, "budget_s": bs, "primary_val": pv, "onnx_mb": mb, "status": st})
    if not rows:
        raise ValueError(f"AutoResearch ledger is empty: {path}")

    statuses = ("BASELINE", "KEEP", "DISCARD", "CRASH")
    sc = {st: sum(1 for r in rows if r["status"] == st) for st in statuses}
    dec, tot_s, base_s = sc["KEEP"] + sc["DISCARD"] + sc["CRASH"], sum(r["budget_s"] for r in rows), sum(r["budget_s"] for r in rows if r["status"] == "BASELINE")
    kept_s, disc_s, nb_s = sum(r["budget_s"] for r in rows if r["status"] == "KEEP"), sum(r["budget_s"] for r in rows if r["status"] in ("DISCARD", "CRASH")), tot_s - base_s
    gpu_bd = {g: {"experiments": len(gr := [r for r in rows if r["gpu"] == g]), "budget_s": round(gs := sum(r["budget_s"] for r in gr), 1),
                  "budget_hours": round(gs / 3600.0, 4), "keep_count": sum(1 for r in gr if r["status"] == "KEEP"), "discard_count": sum(1 for r in gr if r["status"] == "DISCARD")}
              for g in sorted({r["gpu"] for r in rows})}

    tracks = {}
    for tr in sorted({r["track"] for r in rows}):
        tr_r = [r for r in rows if r["track"] == tr]
        tc = {st: sum(1 for r in tr_r if r["status"] == st) for st in statuses}
        t_dec, ts, tnb = tc["KEEP"] + tc["DISCARD"] + tc["CRASH"], sum(r["budget_s"] for r in tr_r), sum(r["budget_s"] for r in tr_r if r["status"] != "BASELINE")
        th, tnbh = ts / 3600.0, tnb / 3600.0
        ex_b = [r for r in tr_r if r["status"] == "BASELINE"]
        br, bkind = (ex_b[0], "explicit_baseline") if ex_b else (tr_r[0], "first_logged")
        val = [r for r in tr_r if r["status"] in ("BASELINE", "KEEP")]
        fr = val[0] if val else br
        best = min(val, key=lambda r: (r["primary_val"], 0 if r["status"] == "KEEP" else 1)) if val else br
        erb, erf = br["primary_val"] - best["primary_val"], fr["primary_val"] - best["primary_val"]
        cs, rb, traj = 0.0, None, []
        for r in tr_r:
            cs += r["budget_s"]
            isf = r["status"] in ("BASELINE", "KEEP") and (rb is None or r["primary_val"] < rb)
            if isf:
                rb = r["primary_val"]
            traj.append({"exp_id": r["exp_id"], "status": r["status"], "gpu": r["gpu"], "budget_s": round(r["budget_s"], 1),
                         "cumulative_gpu_hours": round(cs / 3600.0, 4), "primary_metric": r["primary_metric"], "primary_val": round(r["primary_val"], 4), "onnx_mb": round(r["onnx_mb"], 4), "is_new_frontier": isf})
        tracks[tr] = {
            "track": tr, "total_experiments": len(tr_r), "status_counts": tc, "decisioned_candidates": t_dec,
            "keep_rate_pct": round(100.0 * tc["KEEP"] / t_dec, 4) if t_dec else 0.0, "discard_rate_pct": round(100.0 * tc["DISCARD"] / t_dec, 4) if t_dec else 0.0,
            "keep_rate_ci_95": wilson_ci(tc["KEEP"], t_dec) if t_dec else None, "total_gpu_budget_s": round(ts, 1), "total_gpu_budget_hours": round(th, 4),
            "non_baseline_gpu_budget_s": round(tnb, 1), "non_baseline_gpu_budget_hours": round(tnbh, 4), "baseline_kind": bkind,
            "baseline_exp_id": br["exp_id"], "baseline_metric": br["primary_metric"], "baseline_val": round(br["primary_val"], 4), "baseline_onnx_mb": round(br["onnx_mb"], 4),
            "first_valid_exp_id": fr["exp_id"], "first_valid_val": round(fr["primary_val"], 4), "best_frontier_exp_id": best["exp_id"],
            "best_frontier_status": best["status"], "best_frontier_metric": best["primary_metric"], "best_frontier_val": round(best["primary_val"], 4),
            "best_frontier_onnx_mb": round(best["onnx_mb"], 4), "frontier_delta_vs_baseline": round(best["primary_val"] - br["primary_val"], 4),
            "error_reduction_vs_baseline": round(erb, 4), "relative_error_reduction_pct": round(100.0 * erb / br["primary_val"], 4) if br["primary_val"] > 0.0 else None,
            "error_reduction_vs_first_valid": round(erf, 4), "relative_error_reduction_vs_first_valid_pct": round(100.0 * erf / fr["primary_val"], 4) if fr["primary_val"] > 0.0 else None,
            "onnx_mb_delta_vs_baseline": round(best["onnx_mb"] - br["onnx_mb"], 4), "progress_per_gpu_hour": round(erb / th, 4) if th > 0.0 else 0.0,
            "progress_per_non_baseline_gpu_hour": round(erb / tnbh, 4) if tnbh > 0.0 else 0.0, "progress_vs_first_valid_per_gpu_hour": round(erf / th, 4) if th > 0.0 else 0.0, "trajectory": traj,
        }
    return {"source": str(path.name), "total_experiments": len(rows), "tracks_count": len(tracks), "status_counts": sc, "decisioned_candidates": dec,
            "overall_keep_rate_pct": round(100.0 * sc["KEEP"] / dec, 4) if dec else 0.0, "overall_discard_rate_pct": round(100.0 * sc["DISCARD"] / dec, 4) if dec else 0.0,
            "overall_keep_rate_ci_95": wilson_ci(sc["KEEP"], dec) if dec else None, "total_gpu_budget_s": round(tot_s, 1),
            "total_gpu_budget_hours": round(tot_s / 3600.0, 4), "baseline_gpu_budget_s": round(base_s, 1), "kept_gpu_budget_s": round(kept_s, 1),
            "discarded_gpu_budget_s": round(disc_s, 1), "non_baseline_gpu_budget_s": round(nb_s, 1),
            "kept_share_of_non_baseline_budget_pct": round(100.0 * kept_s / nb_s, 4) if nb_s > 0.0 else 0.0, "gpu_breakdown": gpu_bd, "tracks": tracks}


__all__ = ["REQUIRED_LEDGER_COLUMNS", "VALID_LEDGER_STATUSES", "Z_95", "Z_99", "analyze_autoresearch_ledger", "cohens_h",
           "cohens_h_interpretation", "fit_power_law_scaling", "holm_bonferroni_adjust", "log10_two_sided_p_from_z",
           "newcombe_wilson_diff_ci", "normal_cdf", "paired_bootstrap_ci", "pct_to_count", "sanitize_finite",
           "two_proportion_z_test", "two_sided_p_from_z", "wilson_ci"]
