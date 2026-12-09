"""Quickstart CLI for inspecting Shobdo's Karpathy-style AutoResearch ledger (`autoresearch/results.tsv`).

Loads committed experiment rows via `scripts.autoresearch_ledger`, prints each modality track's
active frontier and best `KEEP` experiment alongside keep/discard counts and honest negative
results, and supports `--json` for automation and CI checks.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.autoresearch_ledger import (  # noqa: E402
    DEFAULT_TSV,
    ExperimentRow,
    best_by_track,
    decide_keep_or_discard,
    load_results,
)


def summarize_ledger(rows: list[ExperimentRow], *, track_filter: str | None = None) -> dict[str, Any]:
    filtered = [r for r in rows if track_filter is None or r.track == track_filter]
    frontier = best_by_track(filtered)
    status_counts = Counter(r.status for r in filtered)

    tracks_summary: dict[str, Any] = {}
    all_tracks = sorted({r.track for r in filtered})
    for track in all_tracks:
        t_rows = [r for r in filtered if r.track == track]
        t_counts = Counter(r.status for r in t_rows)
        keep_rows = [r for r in t_rows if r.status == "KEEP"]
        best_keep = min(keep_rows, key=lambda r: r.primary_val) if keep_rows else None
        tracks_summary[track] = {
            "total": len(t_rows),
            "keep": t_counts.get("KEEP", 0),
            "discard": t_counts.get("DISCARD", 0),
            "baseline": t_counts.get("BASELINE", 0),
            "crash": t_counts.get("CRASH", 0),
            "best_frontier": asdict(frontier[track]) if track in frontier else None,
            "best_keep": asdict(best_keep) if best_keep is not None else None,
            "discarded_exp_ids": [r.exp_id for r in t_rows if r.status == "DISCARD"],
        }

    return {
        "total_experiments": len(filtered),
        "status_counts": {
            "KEEP": status_counts.get("KEEP", 0),
            "DISCARD": status_counts.get("DISCARD", 0),
            "BASELINE": status_counts.get("BASELINE", 0),
            "CRASH": status_counts.get("CRASH", 0),
        },
        "tracks": tracks_summary,
        "discarded_experiments": [asdict(r) for r in filtered if r.status == "DISCARD"],
    }


def _format_human(summary: dict[str, Any], tsv_path: Path, simulation: dict[str, Any] | None) -> str:
    sc = summary["status_counts"]
    lines = [
        f"Shobdo AutoResearch Ledger Summary ({tsv_path})",
        f"  Total: {summary['total_experiments']} | KEEP: {sc['KEEP']} | DISCARD: {sc['DISCARD']} | BASELINE: {sc['BASELINE']} | CRASH: {sc['CRASH']}",
        "",
        "Per-Track Frontier & Best KEEP:",
    ]
    for track, info in summary["tracks"].items():
        best_keep = info["best_keep"]
        front = info["best_frontier"]
        active = best_keep or front
        if active is None:
            lines.append(f"  - {track:6s}: no KEEP/BASELINE rows")
            continue
        tag = "BEST KEEP" if best_keep is not None else "BASELINE (no KEEP yet)"
        lines.append(
            f"  - {track:6s} [{tag}]: {active['exp_id']} ({active['commit']}) | "
            f"{active['primary_metric']}={active['primary_val']:.2f} | {active['onnx_mb']:.2f} MB | "
            f"keep={info['keep']} discard={info['discard']}"
        )
    if summary["discarded_experiments"]:
        lines.append("")
        lines.append("Honest Negative Results (DISCARD):")
        for row in summary["discarded_experiments"]:
            lines.append(f"  - {row['exp_id']} [{row['track']} @ {row['commit']}]: {row['description']}")
    if simulation is not None:
        lines.append("")
        lines.append(
            f"Simulated Decision: track={simulation['track']} candidate={simulation['candidate_val']:.2f} "
            f"gates_passed={simulation['gates_passed']} -> {simulation['decision']}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inspect Shobdo's AutoResearch results.tsv ledger.")
    p.add_argument("--tsv", type=Path, default=DEFAULT_TSV, help="Path to autoresearch results.tsv")
    p.add_argument("--track", default=None, help="Optional track filter (ear, read, sense, voice)")
    p.add_argument("--simulate", nargs=2, metavar=("TRACK", "VALUE"), default=None, help="Simulate keep/discard rule")
    p.add_argument("--gates-failed", action="store_true", help="Used with --simulate to test gate failure")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = load_results(args.tsv)
    summary = summarize_ledger(rows, track_filter=args.track)
    simulation: dict[str, Any] | None = None
    if args.simulate is not None:
        sim_track, sim_val_s = args.simulate
        sim_val = float(sim_val_s)
        gates_ok = not args.gates_failed
        decision = decide_keep_or_discard(rows, sim_track, sim_val, gates_passed=gates_ok)
        simulation = {
            "track": sim_track,
            "candidate_val": sim_val,
            "gates_passed": gates_ok,
            "decision": decision,
        }
    if args.json:
        payload = {"tsv": str(args.tsv), **summary}
        if simulation is not None:
            payload["simulation"] = simulation
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(_format_human(summary, args.tsv, simulation))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
