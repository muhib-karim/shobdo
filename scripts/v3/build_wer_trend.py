#!/usr/bin/env python3
"""Build the Shobdo WER Trend Board from the live Karpathy ledger.

Outputs:
  docs/WER_TREND.md
  results/telemetry/wer_trend.json

The board tracks the best composite WER per ASR track, split-level bests across
all tracks, and the chronological list of improving KEEP milestones. It is
deterministic from autoresearch/v3_results.tsv so CI can run --check without
network access or live fleet state.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TSV = REPO_ROOT / "autoresearch" / "v3_results.tsv"
DEFAULT_MD = REPO_ROOT / "docs" / "WER_TREND.md"
DEFAULT_JSON = REPO_ROOT / "results" / "telemetry" / "wer_trend.json"
NORTH_STAR_WER_PCT = 5.0

TRACK_SPECS: list[tuple[str, str, str]] = [
    ("asr_mobile", "Mobile dictation (Whisper-small full FT)", "mobile_composite_wer_pct"),
    ("asr_flagship", "Flagship (Whisper-large-v3-turbo)", "asr_composite_wer_pct"),
    ("asr_ensemble", "ROVER ensemble + KenLM + GER", "asr_composite_wer_pct"),
    ("asr_rescore", "N-best KenLM rescoring", "asr_composite_wer_pct"),
    ("asr_qwen3", "Qwen3-ASR family", "asr_composite_wer_pct"),
    ("asr_w2vbert", "W2V-BERT CTC", "asr_composite_wer_pct"),
    ("asr_dialects", "Flagship dialect branch", "asr_composite_wer_pct"),
    ("asr_full", "Whisper full-FT ablations", "asr_composite_wer_pct"),
    ("asr_largev3", "Whisper-large-v3", "asr_composite_wer_pct"),
    ("asr_medium", "Whisper-medium", "asr_composite_wer_pct"),
    ("asr_ger", "Generative error correction", "ger_composite_wer_pct"),
]

SPLIT_KEYS: list[tuple[str, str]] = [
    ("fleurs", "FLEURS bn"),
    ("subak", "SUBAK.KO"),
    ("noisy", "Noisy 5 dB"),
    ("ben10", "Ben-10 dialect"),
    ("cv", "CommonVoice 17"),
]

ASR_TRACKS = {spec[0] for spec in TRACK_SPECS if spec[0] != "asr_ger"} | {"asr_ger"}
METRIC_TRACKS = {spec[0]: spec for spec in TRACK_SPECS}


def _parse_float(raw: Any) -> float | None:
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if val != val or val in (float("inf"), float("-inf")):
        return None
    return val


def _parse_secondary(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in str(raw or "").split(";"):
        if "=" not in part:
            continue
        key, val_s = part.split("=", 1)
        key = key.strip()
        val = _parse_float(val_s)
        if key and val is not None:
            out[key] = val
    return out


def load_rows(tsv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        for idx, raw in enumerate(csv.DictReader(fh, delimiter="\t")):
            if not raw.get("exp_id"):
                continue
            row: dict[str, Any] = dict(raw)
            row["_order"] = idx
            row["_value"] = _parse_float(raw.get("primary_val"))
            row["_splits"] = _parse_secondary(raw.get("secondary_summary") or "")
            rows.append(row)
    return rows


def _split_metric(row: dict[str, Any]) -> float | None:
    metric = str(row.get("primary_metric") or "")
    track = str(row.get("track") or "")
    spec = METRIC_TRACKS.get(track)
    if spec and metric == spec[2]:
        return row["_value"]
    if track in ASR_TRACKS and metric in ("asr_composite_wer_pct", "mobile_composite_wer_pct", "ger_composite_wer_pct"):
        return row["_value"]
    return None


def collect(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tracks: dict[str, dict[str, Any]] = {}
    running_best: dict[str, float] = {}
    improvements: list[dict[str, Any]] = []

    for track_id, label, metric in TRACK_SPECS:
        track_rows = [r for r in rows if str(r.get("track") or "") == track_id]
        metric_rows = [
            r
            for r in track_rows
            if str(r.get("primary_metric") or "") == metric and r["_value"] is not None
        ]
        baselines = [r for r in metric_rows if str(r.get("status") or "") == "BASELINE"]
        baseline_row = baselines[0] if baselines else (metric_rows[0] if metric_rows else None)
        keep_rows = [r for r in metric_rows if str(r.get("status") or "") == "KEEP"]
        best_row = min(keep_rows, key=lambda r: r["_value"]) if keep_rows else None
        latest_keep = keep_rows[-1] if keep_rows else None
        baseline_val = baseline_row["_value"] if baseline_row else None
        best_val = best_row["_value"] if best_row else None
        delta = round(best_val - baseline_val, 2) if best_val is not None and baseline_val is not None else None
        rel = (
            round(100.0 * (baseline_val - best_val) / baseline_val, 1)
            if best_val is not None and baseline_val not in (None, 0.0)
            else None
        )
        tracks[track_id] = {
            "label": label,
            "metric": metric,
            "rows": len(metric_rows),
            "keeps": len(keep_rows),
            "baseline": baseline_val,
            "baseline_exp": baseline_row.get("exp_id") if baseline_row else None,
            "baseline_status": str(baseline_row.get("status") or "") if baseline_row else None,
            "best": best_val,
            "delta_pp": delta,
            "relative_reduction_pct": rel,
            "gap_to_5pp": round(best_val - NORTH_STAR_WER_PCT, 2) if best_val is not None else None,
            "best_exp": best_row.get("exp_id") if best_row else None,
            "best_step": best_row.get("step_or_epoch") if best_row else None,
            "best_gpu": best_row.get("gpu") if best_row else None,
            "best_secondary": best_row.get("secondary_summary") if best_row else None,
            "latest_keep_exp": latest_keep.get("exp_id") if latest_keep else None,
            "latest_keep": latest_keep["_value"] if latest_keep else None,
        }

    # Chronological improvement milestones per track (file order is append order).
    for row in rows:
        track_id = str(row.get("track") or "")
        if track_id not in METRIC_TRACKS:
            continue
        val = _split_metric(row)
        if val is None:
            continue
        status = str(row.get("status") or "")
        if status not in ("KEEP", "BASELINE"):
            continue
        prev = running_best.get(track_id)
        if status == "KEEP" and (prev is None or val < prev - 1e-9):
            improvements.append(
                {
                    "exp_id": row.get("exp_id"),
                    "track": track_id,
                    "metric": row.get("primary_metric"),
                    "prev_best": prev,
                    "new_best": val,
                    "delta_pp": round(val - prev, 2) if prev is not None else None,
                    "step_or_epoch": row.get("step_or_epoch"),
                    "gpu": row.get("gpu"),
                }
            )
        if prev is None or val < prev:
            running_best[track_id] = val

    # Split-level bests across all ASR rows (KEEP or BASELINE).
    splits: dict[str, dict[str, Any]] = {}
    for key, label in SPLIT_KEYS:
        best_ent: dict[str, Any] | None = None
        for row in rows:
            if str(row.get("track") or "") not in ASR_TRACKS:
                continue
            if str(row.get("status") or "") not in ("KEEP", "BASELINE"):
                continue
            val = row["_splits"].get(key)
            if val is None:
                continue
            if best_ent is None or val < best_ent["wer_pct"]:
                best_ent = {
                    "wer_pct": val,
                    "exp_id": row.get("exp_id"),
                    "track": row.get("track"),
                    "step_or_epoch": row.get("step_or_epoch"),
                }
        splits[key] = {"label": label, **({"wer_pct": None, "exp_id": None, "track": None, "step_or_epoch": None} if best_ent is None else best_ent)}

    # Holistic equal-weight 4-split WER to keep clean-only specialists honest.
    best_4split: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("track") or "") not in ASR_TRACKS:
            continue
        if str(row.get("status") or "") not in ("KEEP", "BASELINE"):
            continue
        sp = row["_splits"]
        vals = [sp.get(k) for k in ("fleurs", "subak", "noisy", "ben10")]
        if any(v is None for v in vals):
            continue
        mean4 = round(sum(float(v) for v in vals) / 4.0, 2)
        best_4split.append(
            {
                "exp_id": row.get("exp_id"),
                "track": row.get("track"),
                "mean4_wer_pct": mean4,
                "fleurs": sp.get("fleurs"),
                "subak": sp.get("subak"),
                "noisy": sp.get("noisy"),
                "ben10": sp.get("ben10"),
                "primary_metric": row.get("primary_metric"),
                "primary_val": row["_value"],
                "step_or_epoch": row.get("step_or_epoch"),
            }
        )
    best_4split.sort(key=lambda e: (e["mean4_wer_pct"], str(e["exp_id"])))

    return {
        "schema": "shobdo-v3-wer-trend-v1",
        "source": "autoresearch/v3_results.tsv",
        "north_star_target_wer_pct": NORTH_STAR_WER_PCT,
        "total_rows": len(rows),
        "tracks": tracks,
        "splits": splits,
        "best_4split": best_4split[:12],
        "improvements": improvements,
    }


def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def render_markdown(data: dict[str, Any]) -> str:
    tracks = data["tracks"]
    lines: list[str] = []
    lines.append("# Shobdo WER Trend Board")
    lines.append("")
    lines.append("Generated from `autoresearch/v3_results.tsv` by `scripts/v3/build_wer_trend.py`. Do not edit by hand.")
    lines.append("")
    lines.append("**North-star target: < 5.0% WER** on the shared locked benchmark. The gap column is the remaining WER reduction needed.")
    lines.append("")
    lines.append("Lower is better. Composite columns follow the training harness: flagship and ensemble use")
    lines.append("`0.35*FLEURS + 0.35*SUBAK + 0.15*Noisy5dB + 0.15*Ben10`; mobile uses `0.50*FLEURS + 0.50*SUBAK`.")
    lines.append("The 4-split mean below is an equal-weight sanity check across all four hard splits.")
    lines.append("")
    lines.append("## Frontier by track")
    lines.append("")
    lines.append("| Track | First logged | Best | Gap to <5% (pp) | Delta vs first (pp) | Relative reduction | KEEPs | Best experiment | Step |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
    for track_id, _, _ in TRACK_SPECS:
        ent = tracks[track_id]
        if ent["best"] is None:
            continue
        first_status = "baseline" if ent.get("baseline_status") == "BASELINE" else "first row"
        delta = ent["delta_pp"]
        delta_s = f"{delta:+.2f}" if delta is not None else "n/a"
        rel_s = f"{ent['relative_reduction_pct']:.1f}%" if ent["relative_reduction_pct"] is not None else "n/a"
        gap_s = f"{ent['gap_to_5pp']:+.2f}" if ent["gap_to_5pp"] is not None else "n/a"
        lines.append(
            f"| {ent['label']} | {_fmt(ent['baseline'])}, {first_status} | **{_fmt(ent['best'])}** | "
            f"{gap_s} | {delta_s} | {rel_s} | {ent['keeps']} | `{ent['best_exp']}` | {ent['best_step']} |"
        )
    lines.append("")
    lines.append("## Best observed WER by held-out split")
    lines.append("")
    lines.append("| Split | Best WER | Experiment | Track | Step |")
    lines.append("| :--- | ---: | :--- | :--- | :--- |")
    for key, _ in SPLIT_KEYS:
        ent = data["splits"].get(key) or {}
        lines.append(
            f"| {ent.get('label', key)} | **{_fmt(ent.get('wer_pct'))}%** | `{ent.get('exp_id')}` | "
            f"{ent.get('track')} | {ent.get('step_or_epoch')} |"
        )
    lines.append("")
    lines.append("## Holistic 4-split leaderboard (equal weight, top 12)")
    lines.append("")
    lines.append("| Rank | 4-split mean | FLEURS / SUBAK / Noisy / Ben10 | Track | Experiment | Step |")
    lines.append("| ---: | ---: | :--- | :--- | :--- | :--- |")
    for idx, ent in enumerate(data["best_4split"], 1):
        splits_s = " / ".join(_fmt(ent.get(k)) for k in ("fleurs", "subak", "noisy", "ben10"))
        lines.append(
            f"| {idx} | **{ent['mean4_wer_pct']:.2f}%** | {splits_s} | {ent['track']} | `{ent['exp_id']}` | {ent['step_or_epoch']} |"
        )
    lines.append("")
    lines.append("## Recent improving KEEP milestones")
    lines.append("")
    lines.append("| # | Experiment | Track | New best | Previous | Delta (pp) | Step |")
    lines.append("| ---: | :--- | :--- | ---: | ---: | ---: | :--- |")
    recent = list(reversed(data["improvements"]))[:20]
    for idx, ent in enumerate(recent, 1):
        prev_s = _fmt(ent["prev_best"]) if ent["prev_best"] is not None else "n/a"
        delta_s = f"{ent['delta_pp']:+.2f}" if ent["delta_pp"] is not None else "new"
        lines.append(
            f"| {idx} | `{ent['exp_id']}` | {ent['track']} | **{_fmt(ent['new_best'])}** | {prev_s} | "
            f"{delta_s} | {ent['step_or_epoch']} |"
        )
    lines.append("")
    lines.append("## How to read this board")
    lines.append("")
    lines.append("- Every row comes from the append-only Karpathy ledger; CRASH rows are excluded from WER bests.")
    lines.append("- Split-level bests may come from specialists, so compare them with the composite and 4-split frontier.")
    lines.append("- The daemon regenerates this board after each KEEP and commits it with the ledger.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tsv", type=Path, default=DEFAULT_TSV)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_MD)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--check", action="store_true", help="Fail if the generated artifacts differ from disk.")
    args = ap.parse_args(argv)

    rows = load_rows(args.tsv)
    data = collect(rows)
    md = render_markdown(data)
    js = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"

    if args.check:
        problems: list[str] = []
        for path, expected in ((args.out_md, md), (args.out_json, js)):
            if not path.is_file():
                problems.append(f"missing {path}")
            elif path.read_text(encoding="utf-8") != expected:
                problems.append(f"stale {path}")
        if problems:
            print("[wer-trend] CHECK FAILED: " + "; ".join(problems))
            return 1
        print(f"[wer-trend] CHECK PASSED ({data['total_rows']} ledger rows)")
        return 0

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    args.out_json.write_text(js, encoding="utf-8")
    print(f"[wer-trend] wrote {args.out_md} and {args.out_json} ({data['total_rows']} ledger rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
