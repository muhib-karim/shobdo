"""Quickstart CLI for inspecting Shobdo's Karpathy-style AutoResearch ledger (`autoresearch/results.tsv`)."""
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

from scripts.autoresearch_ledger import DEFAULT_TSV, ExperimentRow, best_by_track, decide_keep_or_discard, load_results  # noqa: E402


def summarize_ledger(rows: list[ExperimentRow], *, track_filter: str | None = None) -> dict[str, Any]:
    fil = [r for r in rows if track_filter is None or r.track == track_filter]
    front, sc, tracks = best_by_track(fil), Counter(r.status for r in fil), {}
    for tr in sorted({r.track for r in fil}):
        tr_rows = [r for r in fil if r.track == tr]
        tc, keeps = Counter(r.status for r in tr_rows), [r for r in tr_rows if r.status == "KEEP"]
        bk = min(keeps, key=lambda r: r.primary_val) if keeps else None
        tracks[tr] = {"total": len(tr_rows), "keep": tc.get("KEEP", 0), "discard": tc.get("DISCARD", 0), "baseline": tc.get("BASELINE", 0), "crash": tc.get("CRASH", 0), "best_frontier": asdict(front[tr]) if tr in front else None, "best_keep": asdict(bk) if bk is not None else None, "discarded_exp_ids": [r.exp_id for r in tr_rows if r.status == "DISCARD"]}
    return {"total_experiments": len(fil), "status_counts": {k: sc.get(k, 0) for k in ("KEEP", "DISCARD", "BASELINE", "CRASH")}, "tracks": tracks, "discarded_experiments": [asdict(r) for r in fil if r.status == "DISCARD"]}


def _format_human(s: dict[str, Any], tsv: Path, sim: dict[str, Any] | None) -> str:
    sc = s["status_counts"]
    lines = [f"Shobdo AutoResearch Ledger Summary ({tsv})", f"  Total: {s['total_experiments']} | KEEP: {sc['KEEP']} | DISCARD: {sc['DISCARD']} | BASELINE: {sc['BASELINE']} | CRASH: {sc['CRASH']}", "", "Per-Track Frontier & Best KEEP:"]
    for tr, info in s["tracks"].items():
        bk, act = info["best_keep"], info["best_keep"] or info["best_frontier"]
        if act is None:
            lines.append(f"  - {tr:6s}: no KEEP/BASELINE rows")
        else:
            lines.append(f"  - {tr:6s} [{'BEST KEEP' if bk is not None else 'BASELINE (no KEEP yet)'}]: {act['exp_id']} ({act['commit']}) | {act['primary_metric']}={act['primary_val']:.2f} | {act['onnx_mb']:.2f} MB | keep={info['keep']} discard={info['discard']}")
    if s["discarded_experiments"]:
        lines.extend(["", "Honest Negative Results (DISCARD):"] + [f"  - {r['exp_id']} [{r['track']} @ {r['commit']}]: {r['description']}" for r in s["discarded_experiments"]])
    if sim is not None:
        lines.extend(["", f"Simulated Decision: track={sim['track']} candidate={sim['candidate_val']:.2f} gates_passed={sim['gates_passed']} -> {sim['decision']}"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inspect Shobdo's AutoResearch results.tsv ledger.")
    p.add_argument("--tsv", type=Path, default=DEFAULT_TSV); p.add_argument("--track", default=None); p.add_argument("--simulate", nargs=2, metavar=("TRACK", "VALUE"), default=None)
    p.add_argument("--gates-failed", action="store_true"); p.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = load_results(args.tsv); summary = summarize_ledger(rows, track_filter=args.track); sim = None
    if args.simulate is not None:
        tr, vs = args.simulate; val, gok = float(vs), not args.gates_failed
        sim = {"track": tr, "candidate_val": val, "gates_passed": gok, "decision": decide_keep_or_discard(rows, tr, val, gates_passed=gok)}
    if args.json:
        print(json.dumps({"tsv": str(args.tsv), **summary, **({"simulation": sim} if sim is not None else {})}, ensure_ascii=False, indent=2))
    else:
        print(_format_human(summary, args.tsv, sim))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
