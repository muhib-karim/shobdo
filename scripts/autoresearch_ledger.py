"""Karpathy-style AutoResearch ledger validator, experiment recorder, and Markdown/JSON report generator."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TSV = REPO_ROOT / "autoresearch" / "results.tsv"
DEFAULT_DOC = REPO_ROOT / "docs" / "AUTORESEARCH_LOG.md"
DEFAULT_JSON = REPO_ROOT / "web" / "assets" / "autoresearch_ledger.json"
STATUS_ORDER = ("KEEP", "BASELINE", "DISCARD", "CRASH")
VALID_STATUSES = frozenset(STATUS_ORDER)
REQUIRED_COLUMNS = (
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


@dataclass(frozen=True)
class ExperimentRow:
    exp_id: str
    track: str
    commit: str
    gpu: str
    budget_s: float
    primary_metric: str
    primary_val: float
    secondary_summary: str
    onnx_mb: float
    status: str
    description: str


def load_results(tsv_path: Path = DEFAULT_TSV) -> list[ExperimentRow]:
    if not tsv_path.is_file():
        raise FileNotFoundError(f"AutoResearch ledger missing: {tsv_path}")
    rows: list[ExperimentRow] = []
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if tuple(reader.fieldnames or ()) != REQUIRED_COLUMNS:
            raise ValueError(f"Invalid results.tsv header: {reader.fieldnames!r}; expected {REQUIRED_COLUMNS!r}")
        seen: set[str] = set()
        for raw in reader:
            eid = (raw["exp_id"] or "").strip()
            if not eid or eid in seen:
                raise ValueError(f"Duplicate or empty exp_id: {eid!r}")
            seen.add(eid)
            st = (raw["status"] or "").strip()
            if st not in VALID_STATUSES:
                raise ValueError(f"Invalid status {st!r} for {eid}")
            rows.append(
                ExperimentRow(
                    exp_id=eid,
                    track=(raw["track"] or "").strip(),
                    commit=(raw["commit"] or "").strip(),
                    gpu=(raw["gpu"] or "").strip(),
                    budget_s=float(raw["budget_s"]),
                    primary_metric=(raw["primary_metric"] or "").strip(),
                    primary_val=float(raw["primary_val"]),
                    secondary_summary=(raw["secondary_summary"] or "").strip(),
                    onnx_mb=float(raw["onnx_mb"]),
                    status=st,
                    description=(raw["description"] or "").strip(),
                )
            )
    return rows


def best_by_track(rows: list[ExperimentRow]) -> dict[str, ExperimentRow]:
    best: dict[str, ExperimentRow] = {}
    for r in rows:
        if r.status not in ("BASELINE", "KEEP"):
            continue
        cur = best.get(r.track)
        if cur is None or r.primary_val < cur.primary_val or (r.primary_val == cur.primary_val and r.status == "KEEP" and cur.status == "BASELINE"):
            best[r.track] = r
    return best


def decide_keep_or_discard(
    rows: list[ExperimentRow],
    track: str,
    candidate_val: float,
    *,
    gates_passed: bool = True,
    lower_is_better: bool = True,
) -> str:
    """Strict Karpathy autoresearch keep/discard decision rule."""
    if not gates_passed:
        return "DISCARD"
    cur = best_by_track(rows).get(track)
    if cur is None:
        return "KEEP"
    improved = (candidate_val < cur.primary_val) if lower_is_better else (candidate_val > cur.primary_val)
    return "KEEP" if improved else "DISCARD"


def append_experiment(row: ExperimentRow, tsv_path: Path = DEFAULT_TSV) -> list[ExperimentRow]:
    rows = load_results(tsv_path)
    if any(r.exp_id == row.exp_id for r in rows):
        raise ValueError(f"Experiment {row.exp_id} already recorded in {tsv_path}")
    with tsv_path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow([
            row.exp_id,
            row.track,
            row.commit,
            row.gpu,
            f"{row.budget_s:.1f}",
            row.primary_metric,
            f"{row.primary_val:.2f}",
            row.secondary_summary,
            f"{row.onnx_mb:.2f}",
            row.status,
            row.description,
        ])
    return load_results(tsv_path)


def render_markdown(rows: list[ExperimentRow]) -> str:
    best = best_by_track(rows)
    lines = [
        "# Shobdo 1000x AutoResearch Experiment Log",
        "",
        "Generated deterministically from [`autoresearch/results.tsv`](../autoresearch/results.tsv) following the fixed-budget keep/discard protocol in [`autoresearch/program.md`](../autoresearch/program.md).",
        "",
        "## Best Active Frontier by Modality Track",
        "",
        "| Track | Best Exp | Commit | Primary Metric | Value | ONNX MB | Secondary Summary |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | :--- |",
    ]
    for track in sorted(best):
        r = best[track]
        lines.append(
            f"| `{track}` | `{r.exp_id}` | `{r.commit}` | `{r.primary_metric}` | **{r.primary_val:.2f}** | {r.onnx_mb:.2f} | {r.secondary_summary} |"
        )
    lines += [
        "",
        "## Complete Chronological Ledger (Including Negative Results)",
        "",
        "| Exp ID | Track | Commit | GPU | Time (s) | Primary Metric | Value | ONNX MB | Decision | Hypothesis / Finding |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | :---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| `{r.exp_id}` | `{r.track}` | `{r.commit}` | {r.gpu} | {r.budget_s:.1f} | `{r.primary_metric}` | {r.primary_val:.2f} | {r.onnx_mb:.2f} | **{r.status}** | {r.description} |"
        )
    lines.append("")
    return "\n".join(lines)


def row_to_dict(row: ExperimentRow) -> dict[str, object]:
    return {
        "exp_id": row.exp_id,
        "track": row.track,
        "commit": row.commit,
        "gpu": row.gpu,
        "budget_s": row.budget_s,
        "primary_metric": row.primary_metric,
        "primary_val": row.primary_val,
        "secondary_summary": row.secondary_summary,
        "onnx_mb": row.onnx_mb,
        "status": row.status,
        "description": row.description,
    }


def build_json_payload(rows: list[ExperimentRow]) -> dict[str, object]:
    best = best_by_track(rows)
    status_counts = {st: sum(1 for r in rows if r.status == st) for st in STATUS_ORDER}
    tracks_summary: dict[str, dict[str, object]] = {}
    for track in sorted({r.track for r in rows}):
        t_rows = [r for r in rows if r.track == track]
        t_counts = {st: sum(1 for r in t_rows if r.status == st) for st in STATUS_ORDER}
        best_row = best.get(track)
        tracks_summary[track] = {
            "track": track,
            "total": len(t_rows),
            "counts": t_counts,
            "best": row_to_dict(best_row) if best_row is not None else None,
        }
    return {
        "schema_version": 1,
        "source": "autoresearch/results.tsv",
        "total_experiments": len(rows),
        "status_counts": status_counts,
        "tracks": tracks_summary,
        "experiments": [row_to_dict(r) for r in rows],
    }


def render_json(rows: list[ExperimentRow]) -> str:
    return json.dumps(build_json_payload(rows), ensure_ascii=False, indent=2) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tsv", type=Path, default=DEFAULT_TSV)
    p.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    p.add_argument("--json", dest="json_out", type=Path, default=DEFAULT_JSON)
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify docs/AUTORESEARCH_LOG.md and web/assets/autoresearch_ledger.json match autoresearch/results.tsv",
    )
    args = p.parse_args()
    rows = load_results(args.tsv)
    expected_md = render_markdown(rows)
    expected_json = render_json(rows)
    if args.check:
        actual_md = args.doc.read_text(encoding="utf-8") if args.doc.is_file() else ""
        if actual_md != expected_md:
            raise SystemExit(f"Drift detected in {args.doc}; run python3 scripts/autoresearch_ledger.py")
        actual_json = args.json_out.read_text(encoding="utf-8") if args.json_out.is_file() else ""
        if actual_json != expected_json:
            raise SystemExit(f"Drift detected in {args.json_out}; run python3 scripts/autoresearch_ledger.py")
        print(f"[PASS] autoresearch ledger verified ({len(rows)} experiments across {len(best_by_track(rows))} tracks)")
        return
    if not args.doc.is_file() or args.doc.read_text(encoding="utf-8") != expected_md:
        args.doc.parent.mkdir(parents=True, exist_ok=True)
        args.doc.write_text(expected_md, encoding="utf-8")
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(expected_json, encoding="utf-8")
    print(f"Wrote {args.doc} and {args.json_out} ({len(rows)} experiments)")


if __name__ == "__main__":
    main()
