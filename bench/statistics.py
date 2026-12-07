"""Pure-stdlib statistical significance, scaling-law, and AutoResearch ledger engine for Shobdo-Bench.

Implements exact binomial Wilson score confidence intervals, two-proportion z-tests with exact
IEEE-754 two-sided p-values (plus asymptotic log10 p-values for extreme tails), Newcombe-Wilson
Method-10 difference confidence intervals, Cohen's h effect sizes, Holm-Bonferroni FWER
adjustment, deterministic seeded paired bootstrap CIs & permutation tests, log-log power-law
scaling fits, and AutoResearch ledger trajectory analysis.

All routines run with pure Python 3 standard library and zero required third-party dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
import math
from pathlib import Path
import random
from typing import Any

Z_95: float = 1.959963984540054
Z_99: float = 2.5758293035489004

REQUIRED_LEDGER_COLUMNS = (
    "exp_id",
    "track",
    "commit",
    "gpu",
    "budget_s",
    "primary_metric",
    "primary_val",
    "secondary_summary",
    "onnx_mb",
    "status",
    "description",
)
VALID_LEDGER_STATUSES = frozenset(("BASELINE", "KEEP", "DISCARD", "CRASH"))


def _validate_int_count(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def sanitize_finite(obj: Any, *, path: str = "$") -> Any:
    """Recursively validate that all floating-point values are finite (JSON allow_nan=False safe)."""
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
    """Standard normal cumulative distribution function Phi(z)."""
    zf = _validate_finite_float("z", z)
    return 0.5 * math.erfc(-zf / math.sqrt(2.0))


def two_sided_p_from_z(z: float) -> float:
    """Exact IEEE-754 two-sided standard normal p-value 2 * (1 - Phi(|z|)) via math.erfc."""
    zf = _validate_finite_float("z", z)
    return math.erfc(abs(zf) / math.sqrt(2.0))


def log10_two_sided_p_from_z(z: float) -> float:
    """Base-10 logarithm of the two-sided normal p-value, accurate even when erfc underflows."""
    az = abs(_validate_finite_float("z", z))
    if az == 0.0:
        return 0.0
    p = math.erfc(az / math.sqrt(2.0))
    if p > 1e-300:
        return math.log10(p)
    # Asymptotic Mills-ratio expansion for extreme tails: 2*Phi(-z) ~ sqrt(2/pi) * exp(-z^2/2) / z * (1 - 1/z^2 + 3/z^4)
    inv_z2 = 1.0 / (az * az)
    corr = max(1e-12, 1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2)
    ln_p = -0.5 * az * az - math.log(az * math.sqrt(math.pi / 2.0)) + math.log(corr)
    return ln_p / math.log(10.0)


def _format_p_value(p: float) -> float:
    if p == 0.0:
        return 0.0
    if p < 1e-4:
        return float(f"{p:.6e}")
    return round(p, 6)


def pct_to_count(pct: float, n: int) -> int:
    """Recover integer success count k from a percentage in [0, 100] and denominator n > 0."""
    ni = _validate_int_count("n", n)
    if ni <= 0:
        raise ValueError(f"n must be positive, got {ni}")
    pf = _validate_finite_float("pct", pct)
    if pf < 0.0 or pf > 100.0:
        raise ValueError(f"pct must lie in [0, 100], got {pf}")
    k = int(round((pf / 100.0) * ni))
    return max(0, min(ni, k))


def _wilson_bounds_raw(k: int, n: int, z: float) -> tuple[float, float, float, float]:
    ki = _validate_int_count("k", k)
    ni = _validate_int_count("n", n)
    zf = _validate_finite_float("z", z)
    if ni <= 0:
        raise ValueError(f"n must be > 0, got {ni}")
    if ki < 0 or ki > ni:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={ki}, n={ni}")
    if zf <= 0.0:
        raise ValueError(f"z must be > 0, got {zf}")
    p = ki / ni
    z2 = zf * zf
    denom = 1.0 + z2 / ni
    center = (p + z2 / (2.0 * ni)) / denom
    margin = (zf * math.sqrt((p * (1.0 - p)) / ni + z2 / (4.0 * ni * ni))) / denom
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return p, low, high, center


def wilson_ci(k: int, n: int, z: float = Z_95) -> dict[str, float | int]:
    """Compute exact Wilson score confidence interval for a binomial proportion k / n."""
    p, low, high, center = _wilson_bounds_raw(k, n, z)
    return {
        "k": int(k),
        "n": int(n),
        "z": round(float(z), 6),
        "proportion": round(p, 6),
        "lower": round(low, 6),
        "upper": round(high, 6),
        "center": round(center, 6),
        "half_width": round((high - low) / 2.0, 6),
        "pct": round(p * 100.0, 4),
        "ci_low_pct": round(low * 100.0, 4),
        "ci_high_pct": round(high * 100.0, 4),
    }


def cohens_h(p1: float, p2: float) -> float:
    """Compute Cohen's h effect size for two proportions: 2*arcsin(sqrt(p1)) - 2*arcsin(sqrt(p2))."""
    f1 = _validate_finite_float("p1", p1)
    f2 = _validate_finite_float("p2", p2)
    if not (0.0 <= f1 <= 1.0 and 0.0 <= f2 <= 1.0):
        raise ValueError(f"Proportions must lie in [0, 1], got p1={f1}, p2={f2}")
    return 2.0 * math.asin(math.sqrt(f1)) - 2.0 * math.asin(math.sqrt(f2))


def cohens_h_interpretation(h: float) -> str:
    """Standard Cohen (1988) qualitative magnitude threshold for |h|."""
    ah = abs(_validate_finite_float("h", h))
    if ah < 0.20:
        return "negligible"
    if ah < 0.50:
        return "small"
    if ah < 0.80:
        return "medium"
    return "large"


def newcombe_wilson_diff_ci(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    z: float = Z_95,
) -> dict[str, float | int | bool]:
    """Newcombe-Wilson (Method 10, 1998) hybrid score CI for difference of independent proportions p1 - p2."""
    p1, l1, u1, _ = _wilson_bounds_raw(k1, n1, z)
    p2, l2, u2, _ = _wilson_bounds_raw(k2, n2, z)
    diff = p1 - p2
    delta_low = math.hypot(p1 - l1, u2 - p2)
    delta_high = math.hypot(u1 - p1, p2 - l2)
    ci_low = max(-1.0, diff - delta_low)
    ci_high = min(1.0, diff + delta_high)
    return {
        "k1": int(k1),
        "n1": int(n1),
        "k2": int(k2),
        "n2": int(n2),
        "z": round(float(z), 6),
        "p1": round(p1, 6),
        "p2": round(p2, 6),
        "diff": round(diff, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "diff_pct": round(diff * 100.0, 4),
        "ci_low_pct": round(ci_low * 100.0, 4),
        "ci_high_pct": round(ci_high * 100.0, 4),
        "excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
    }


def two_proportion_z_test(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    z: float = Z_95,
) -> dict[str, Any]:
    """Pooled two-proportion z-test with exact two-sided p-value, Newcombe-Wilson CI, and Cohen's h."""
    ci_1 = wilson_ci(k1, n1, z=z)
    ci_2 = wilson_ci(k2, n2, z=z)
    nw = newcombe_wilson_diff_ci(k1, n1, k2, n2, z=z)
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se_pool = math.sqrt(max(0.0, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    if se_pool == 0.0:
        z_stat = 0.0
        p_val = 1.0
        log10_p = 0.0
    else:
        z_stat = (p1 - p2) / se_pool
        p_val = two_sided_p_from_z(z_stat)
        log10_p = log10_two_sided_p_from_z(z_stat)
    h = cohens_h(p1, p2)
    rel_ratio = round(p1 / p2, 6) if p2 > 0.0 else None
    return {
        "k1": int(k1),
        "n1": int(n1),
        "k2": int(k2),
        "n2": int(n2),
        "p1_pct": round(p1 * 100.0, 4),
        "p2_pct": round(p2 * 100.0, 4),
        "diff_pct": round((p1 - p2) * 100.0, 4),
        "pooled_proportion": round(p_pool, 6),
        "pooled_se": round(se_pool, 6),
        "z_stat": round(z_stat, 6),
        "p_value": _format_p_value(p_val),
        "log10_p_value": round(log10_p, 4),
        "significant_05": bool(p_val < 0.05),
        "significant_01": bool(p_val < 0.01),
        "significant_001": bool(p_val < 0.001),
        "cohens_h": round(h, 6),
        "effect_size_label": cohens_h_interpretation(h),
        "relative_ratio": rel_ratio,
        "wilson_1": ci_1,
        "wilson_2": ci_2,
        "newcombe_wilson_ci": nw,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment for a family of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    clean = [_validate_finite_float(f"p_values[{i}]", p) for i, p in enumerate(p_values)]
    for i, p in enumerate(clean):
        if p < 0.0 or p > 1.0:
            raise ValueError(f"p_values[{i}] must lie in [0, 1], got {p}")
    order = sorted(range(m), key=lambda idx: clean[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, clean[orig_idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = _format_p_value(running_max)
    return adjusted


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Deterministic seeded paired bootstrap CI (A - B) and two-sided paired sign-flip permutation p-value.

    For small paired samples (n <= 12), evaluates the exact complete 2^n sign-flip permutation
    distribution; for n > 12, uses deterministic seeded Monte Carlo sign flips.
    """
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores_a and scores_b must be non-empty and equal length")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 10:
        raise ValueError(f"n_resamples must be an int >= 10, got {n_resamples!r}")
    af = _validate_finite_float("alpha", alpha)
    if not (0.0 < af < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {af}")

    a_vals = [_validate_finite_float(f"scores_a[{i}]", v) for i, v in enumerate(scores_a)]
    b_vals = [_validate_finite_float(f"scores_b[{i}]", v) for i, v in enumerate(scores_b)]
    n = len(a_vals)
    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    mean_a = sum(a_vals) / n
    mean_b = sum(b_vals) / n
    obs = sum(diffs) / n

    if n >= 2:
        var_d = sum((d - obs) ** 2 for d in diffs) / (n - 1)
        std_d = math.sqrt(max(0.0, var_d))
        cohens_dz = (obs / std_d) if std_d > 0.0 else 0.0
    else:
        std_d = 0.0
        cohens_dz = 0.0

    rng = random.Random(seed)
    boot = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples)]
    boot.sort()
    lo_idx = max(0, int(round((af / 2.0) * (n_resamples - 1))))
    hi_idx = min(n_resamples - 1, int(round((1.0 - af / 2.0) * (n_resamples - 1))))
    boot_mean = sum(boot) / n_resamples
    boot_se = math.sqrt(sum((x - boot_mean) ** 2 for x in boot) / max(n_resamples - 1, 1))

    if all(d == 0.0 for d in diffs):
        p_val = 1.0
        perm_mode = "degenerate_zero"
    elif n <= 12:
        total_perms = 1 << n
        extreme = 0
        for mask in range(total_perms):
            s = 0.0
            for bit in range(n):
                s += diffs[bit] if ((mask >> bit) & 1) else -diffs[bit]
            if abs(s / n) >= abs(obs) - 1e-12:
                extreme += 1
        p_val = extreme / total_perms
        perm_mode = f"exact_2^{n}"
    else:
        extreme = 0
        for _ in range(n_resamples):
            perm = sum(d if rng.random() < 0.5 else -d for d in diffs) / n
            if abs(perm) >= abs(obs) - 1e-12:
                extreme += 1
        p_val = (extreme + 1.0) / (n_resamples + 1.0)
        perm_mode = "monte_carlo"

    ci_low = boot[lo_idx]
    ci_high = boot[hi_idx]
    return {
        "n": n,
        "seed": int(seed),
        "n_resamples": n_resamples,
        "alpha": af,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "diff_mean": round(obs, 6),
        "diff_std": round(std_d, 6),
        "bootstrap_se": round(boot_se, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        "cohens_dz": round(cohens_dz, 6),
        "p_value": _format_p_value(p_val),
        "permutation_mode": perm_mode,
    }


def fit_power_law_scaling(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """Fit a scaling power law y = c * x^(-alpha) via OLS in log-log space (pure stdlib).

    Positive exponent_alpha indicates error decreases as scale x grows.
    """
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("xs and ys must have equal length >= 2")
    x_vals = [_validate_finite_float(f"xs[{i}]", x) for i, x in enumerate(xs)]
    y_vals = [_validate_finite_float(f"ys[{i}]", y) for i, y in enumerate(ys)]
    if any(x <= 0.0 for x in x_vals) or any(y <= 0.0 for y in y_vals):
        raise ValueError("All xs and ys must be strictly positive for log-log power-law fit")

    lx = [math.log(x) for x in x_vals]
    ly = [math.log(y) for y in y_vals]
    n = len(lx)
    mx = sum(lx) / n
    my = sum(ly) / n
    sxx = sum((u - mx) ** 2 for u in lx)
    if sxx <= 0.0:
        raise ValueError("xs must contain at least two distinct values")
    sxy = sum((u - mx) * (v - my) for u, v in zip(lx, ly))
    slope = sxy / sxx
    intercept = my - slope * mx
    alpha = -slope
    scale_c = math.exp(intercept)

    ly_hat = [intercept + slope * u for u in lx]
    ss_res = sum((v - vh) ** 2 for v, vh in zip(ly, ly_hat))
    ss_tot = sum((v - my) ** 2 for v in ly)
    r_squared = 1.0 if ss_tot == 0.0 else max(0.0, 1.0 - ss_res / ss_tot)
    preds = [scale_c * (x ** slope) for x in x_vals]
    max_rel_err = max(abs(yh - y) / y for yh, y in zip(preds, y_vals))
    return {
        "n": n,
        "exponent_alpha": round(alpha, 6),
        "log_slope": round(slope, 6),
        "log_intercept": round(intercept, 6),
        "scale_c": round(scale_c, 6),
        "r_squared_loglog": round(r_squared, 6),
        "max_abs_rel_err": round(max_rel_err, 6),
        "xs": [round(x, 6) for x in x_vals],
        "ys": [round(y, 6) for y in y_vals],
        "fitted_ys": [round(yh, 6) for yh in preds],
    }


def analyze_autoresearch_ledger(tsv_path: Path | str) -> dict[str, Any]:
    """Analyze a Karpathy-style AutoResearch results.tsv ledger across all modality tracks.

    Computes per-track KEEP/DISCARD rates, total GPU budget seconds/hours, frontier deltas vs
    baseline (and vs first working KEEP when no explicit BASELINE row exists), ONNX footprint
    deltas, and error-reduction progress per GPU-hour.
    """
    path = Path(tsv_path)
    if not path.is_file():
        raise FileNotFoundError(f"AutoResearch ledger not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if tuple(reader.fieldnames or ()) != REQUIRED_LEDGER_COLUMNS:
            raise ValueError(
                f"Invalid TSV header {reader.fieldnames!r}; expected {REQUIRED_LEDGER_COLUMNS!r}"
            )
        seen: set[str] = set()
        for raw in reader:
            eid = (raw["exp_id"] or "").strip()
            if not eid or eid in seen:
                raise ValueError(f"Empty or duplicate exp_id: {eid!r}")
            seen.add(eid)
            status = (raw["status"] or "").strip()
            if status not in VALID_LEDGER_STATUSES:
                raise ValueError(f"Invalid status {status!r} for {eid}")
            budget_s = _validate_finite_float(f"{eid}.budget_s", float(raw["budget_s"]))
            primary_val = _validate_finite_float(f"{eid}.primary_val", float(raw["primary_val"]))
            onnx_mb = _validate_finite_float(f"{eid}.onnx_mb", float(raw["onnx_mb"]))
            if budget_s < 0.0 or onnx_mb < 0.0:
                raise ValueError(f"Negative budget_s or onnx_mb in {eid}")
            rows.append(
                {
                    "exp_id": eid,
                    "track": (raw["track"] or "").strip(),
                    "commit": (raw["commit"] or "").strip(),
                    "gpu": (raw["gpu"] or "").strip(),
                    "budget_s": budget_s,
                    "primary_metric": (raw["primary_metric"] or "").strip(),
                    "primary_val": primary_val,
                    "secondary_summary": (raw["secondary_summary"] or "").strip(),
                    "onnx_mb": onnx_mb,
                    "status": status,
                    "description": (raw["description"] or "").strip(),
                }
            )

    if not rows:
        raise ValueError(f"AutoResearch ledger is empty: {path}")

    status_counts = {st: sum(1 for r in rows if r["status"] == st) for st in ("BASELINE", "KEEP", "DISCARD", "CRASH")}
    decisioned = status_counts["KEEP"] + status_counts["DISCARD"] + status_counts["CRASH"]
    total_budget_s = sum(r["budget_s"] for r in rows)
    total_budget_h = total_budget_s / 3600.0
    kept_budget_s = sum(r["budget_s"] for r in rows if r["status"] == "KEEP")
    discarded_budget_s = sum(r["budget_s"] for r in rows if r["status"] in ("DISCARD", "CRASH"))
    baseline_budget_s = sum(r["budget_s"] for r in rows if r["status"] == "BASELINE")
    non_baseline_budget_s = total_budget_s - baseline_budget_s

    gpu_breakdown: dict[str, dict[str, Any]] = {}
    for gpu_name in sorted({r["gpu"] for r in rows}):
        g_rows = [r for r in rows if r["gpu"] == gpu_name]
        g_sec = sum(r["budget_s"] for r in g_rows)
        gpu_breakdown[gpu_name] = {
            "experiments": len(g_rows),
            "budget_s": round(g_sec, 1),
            "budget_hours": round(g_sec / 3600.0, 4),
            "keep_count": sum(1 for r in g_rows if r["status"] == "KEEP"),
            "discard_count": sum(1 for r in g_rows if r["status"] == "DISCARD"),
        }

    tracks: dict[str, dict[str, Any]] = {}
    for track in sorted({r["track"] for r in rows}):
        t_rows = [r for r in rows if r["track"] == track]
        t_counts = {
            st: sum(1 for r in t_rows if r["status"] == st)
            for st in ("BASELINE", "KEEP", "DISCARD", "CRASH")
        }
        t_decisioned = t_counts["KEEP"] + t_counts["DISCARD"] + t_counts["CRASH"]
        t_budget_s = sum(r["budget_s"] for r in t_rows)
        t_budget_h = t_budget_s / 3600.0
        t_non_base_s = sum(r["budget_s"] for r in t_rows if r["status"] != "BASELINE")
        t_non_base_h = t_non_base_s / 3600.0

        explicit_baselines = [r for r in t_rows if r["status"] == "BASELINE"]
        if explicit_baselines:
            baseline_row = explicit_baselines[0]
            baseline_kind = "explicit_baseline"
        else:
            baseline_row = t_rows[0]
            baseline_kind = "first_logged"

        valid_rows = [r for r in t_rows if r["status"] in ("BASELINE", "KEEP")]
        first_keep_row = valid_rows[0] if valid_rows else baseline_row

        best_row: dict[str, Any] | None = None
        for r in valid_rows:
            if (
                best_row is None
                or r["primary_val"] < best_row["primary_val"]
                or (
                    r["primary_val"] == best_row["primary_val"]
                    and r["status"] == "KEEP"
                    and best_row["status"] == "BASELINE"
                )
            ):
                best_row = r
        if best_row is None:
            best_row = baseline_row

        delta_vs_base = best_row["primary_val"] - baseline_row["primary_val"]
        err_red_vs_base = baseline_row["primary_val"] - best_row["primary_val"]
        rel_red_vs_base_pct = (
            round(100.0 * err_red_vs_base / baseline_row["primary_val"], 4)
            if baseline_row["primary_val"] > 0.0
            else None
        )

        err_red_vs_first_keep = first_keep_row["primary_val"] - best_row["primary_val"]
        rel_red_vs_first_keep_pct = (
            round(100.0 * err_red_vs_first_keep / first_keep_row["primary_val"], 4)
            if first_keep_row["primary_val"] > 0.0
            else None
        )

        cum_s = 0.0
        running_best: float | None = None
        trajectory: list[dict[str, Any]] = []
        for r in t_rows:
            cum_s += r["budget_s"]
            is_frontier = False
            if r["status"] in ("BASELINE", "KEEP"):
                if running_best is None or r["primary_val"] < running_best:
                    running_best = r["primary_val"]
                    is_frontier = True
            trajectory.append(
                {
                    "exp_id": r["exp_id"],
                    "status": r["status"],
                    "gpu": r["gpu"],
                    "budget_s": round(r["budget_s"], 1),
                    "cumulative_gpu_hours": round(cum_s / 3600.0, 4),
                    "primary_metric": r["primary_metric"],
                    "primary_val": round(r["primary_val"], 4),
                    "onnx_mb": round(r["onnx_mb"], 4),
                    "is_new_frontier": is_frontier,
                }
            )

        tracks[track] = {
            "track": track,
            "total_experiments": len(t_rows),
            "status_counts": t_counts,
            "decisioned_candidates": t_decisioned,
            "keep_rate_pct": round(100.0 * t_counts["KEEP"] / t_decisioned, 4) if t_decisioned > 0 else 0.0,
            "discard_rate_pct": round(100.0 * t_counts["DISCARD"] / t_decisioned, 4) if t_decisioned > 0 else 0.0,
            "keep_rate_ci_95": wilson_ci(t_counts["KEEP"], t_decisioned) if t_decisioned > 0 else None,
            "total_gpu_budget_s": round(t_budget_s, 1),
            "total_gpu_budget_hours": round(t_budget_h, 4),
            "non_baseline_gpu_budget_s": round(t_non_base_s, 1),
            "non_baseline_gpu_budget_hours": round(t_non_base_h, 4),
            "baseline_kind": baseline_kind,
            "baseline_exp_id": baseline_row["exp_id"],
            "baseline_metric": baseline_row["primary_metric"],
            "baseline_val": round(baseline_row["primary_val"], 4),
            "baseline_onnx_mb": round(baseline_row["onnx_mb"], 4),
            "first_valid_exp_id": first_keep_row["exp_id"],
            "first_valid_val": round(first_keep_row["primary_val"], 4),
            "best_frontier_exp_id": best_row["exp_id"],
            "best_frontier_status": best_row["status"],
            "best_frontier_metric": best_row["primary_metric"],
            "best_frontier_val": round(best_row["primary_val"], 4),
            "best_frontier_onnx_mb": round(best_row["onnx_mb"], 4),
            "frontier_delta_vs_baseline": round(delta_vs_base, 4),
            "error_reduction_vs_baseline": round(err_red_vs_base, 4),
            "relative_error_reduction_pct": rel_red_vs_base_pct,
            "error_reduction_vs_first_valid": round(err_red_vs_first_keep, 4),
            "relative_error_reduction_vs_first_valid_pct": rel_red_vs_first_keep_pct,
            "onnx_mb_delta_vs_baseline": round(best_row["onnx_mb"] - baseline_row["onnx_mb"], 4),
            "progress_per_gpu_hour": round(err_red_vs_base / t_budget_h, 4) if t_budget_h > 0.0 else 0.0,
            "progress_per_non_baseline_gpu_hour": (
                round(err_red_vs_base / t_non_base_h, 4) if t_non_base_h > 0.0 else 0.0
            ),
            "progress_vs_first_valid_per_gpu_hour": (
                round(err_red_vs_first_keep / t_budget_h, 4) if t_budget_h > 0.0 else 0.0
            ),
            "trajectory": trajectory,
        }

    return {
        "source": str(path.name),
        "total_experiments": len(rows),
        "tracks_count": len(tracks),
        "status_counts": status_counts,
        "decisioned_candidates": decisioned,
        "overall_keep_rate_pct": round(100.0 * status_counts["KEEP"] / decisioned, 4) if decisioned > 0 else 0.0,
        "overall_discard_rate_pct": (
            round(100.0 * status_counts["DISCARD"] / decisioned, 4) if decisioned > 0 else 0.0
        ),
        "overall_keep_rate_ci_95": wilson_ci(status_counts["KEEP"], decisioned) if decisioned > 0 else None,
        "total_gpu_budget_s": round(total_budget_s, 1),
        "total_gpu_budget_hours": round(total_budget_h, 4),
        "baseline_gpu_budget_s": round(baseline_budget_s, 1),
        "kept_gpu_budget_s": round(kept_budget_s, 1),
        "discarded_gpu_budget_s": round(discarded_budget_s, 1),
        "non_baseline_gpu_budget_s": round(non_baseline_budget_s, 1),
        "kept_share_of_non_baseline_budget_pct": (
            round(100.0 * kept_budget_s / non_baseline_budget_s, 4) if non_baseline_budget_s > 0.0 else 0.0
        ),
        "gpu_breakdown": gpu_breakdown,
        "tracks": tracks,
    }


__all__ = [
    "REQUIRED_LEDGER_COLUMNS",
    "VALID_LEDGER_STATUSES",
    "Z_95",
    "Z_99",
    "analyze_autoresearch_ledger",
    "cohens_h",
    "cohens_h_interpretation",
    "fit_power_law_scaling",
    "holm_bonferroni_adjust",
    "log10_two_sided_p_from_z",
    "newcombe_wilson_diff_ci",
    "normal_cdf",
    "paired_bootstrap_ci",
    "pct_to_count",
    "sanitize_finite",
    "two_proportion_z_test",
    "two_sided_p_from_z",
    "wilson_ci",
]
