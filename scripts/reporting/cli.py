"""Unified CLI for Shobdo v1.0 modular reporting (`python3 -m scripts.reporting.cli --target all|charts|paper|web [--check]`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.reporting.charts import render_all_v2_charts  # noqa: E402
from scripts.reporting.charts.advanced_viz import check_advanced_charts, render_all_advanced_charts  # noqa: E402
from scripts.reporting.charts.artistic import check_artistic_charts, render_all_artistic_charts  # noqa: E402
from scripts.reporting.charts.causal_interp import render_causal_patching_and_act_svg  # noqa: E402
from scripts.reporting.charts.frontier_v3_charts import check_v5_frontier_charts, render_all_v5_frontier_charts  # noqa: E402
from scripts.reporting.charts.frontier_v4_charts import check_v6_frontier_charts, render_all_v6_frontier_charts  # noqa: E402
from scripts.reporting.charts.frontier_v5_charts import check_v7_frontier_charts, render_all_v7_frontier_charts  # noqa: E402
from scripts.reporting.charts.graph_roofline import check_graph_roofline_charts, render_all_graph_roofline_charts  # noqa: E402
from scripts.reporting.charts.linguistic_anatomy import check_linguistic_anatomy_charts, render_all_linguistic_anatomy_charts  # noqa: E402
from scripts.reporting.charts.pareto_atlas import check_pareto_atlas_charts, render_all_pareto_atlas_charts  # noqa: E402
from scripts.reporting.charts.redteam_anatomy import check_redteam_anatomy_charts, render_all_redteam_anatomy_charts  # noqa: E402
from scripts.reporting.charts.sae_and_duplex import SVG_DUPLEX_NAME, SVG_SAE_NAME, build_duplex_and_robustness_svg, build_sae_circuit_svg, render_all_v4_charts  # noqa: E402
from scripts.reporting.charts.sota_pareto import render_sota_pareto_head_to_head_svg  # noqa: E402
from scripts.reporting.ingest import load_unified_telemetry  # noqa: E402
from scripts.reporting.renderers.latex import generate_paper_artifacts  # noqa: E402
from scripts.reporting.renderers.web_assets import sync_web_metrics_v2  # noqa: E402

CAUSAL_INTERP_SVG_NAME = "v2_causal_patching_and_act_frontier.svg"
SOTA_PARETO_SVG_NAME = "v2_sota_pareto_head_to_head.svg"


def _render_single_json_svg(charts_dir: Path, repo_root: Path, json_name: str, svg_name: str, fn: Any) -> list[Path]:
    src = repo_root / "results" / "telemetry" / json_name
    if not src.is_file():
        return []
    charts_dir.mkdir(parents=True, exist_ok=True)
    out = charts_dir / svg_name
    out.write_text(fn(json.loads(src.read_text(encoding="utf-8"))), encoding="utf-8")
    return [out]


def _check_single_json_svg(charts_dir: Path, repo_root: Path, json_name: str, svg_name: str, fn: Any, missing_lbl: str) -> list[str]:
    src = repo_root / "results" / "telemetry" / json_name
    if not src.is_file():
        return []
    expected = fn(json.loads(src.read_text(encoding="utf-8")))
    out = charts_dir / svg_name
    if not out.is_file():
        return [f"Missing {missing_lbl} SVG: {out}"]
    if out.read_text(encoding="utf-8") != expected:
        return [f"Drift detected in {out}; run python3 -m scripts.reporting.cli --target charts"]
    return []


def _render_causal_interp_charts(charts_dir: Path, *, repo_root: Path) -> list[Path]:
    return _render_single_json_svg(charts_dir, repo_root, "causal_interp_v2.json", CAUSAL_INTERP_SVG_NAME, render_causal_patching_and_act_svg)


def _check_causal_interp_charts(charts_dir: Path, *, repo_root: Path) -> list[str]:
    return _check_single_json_svg(charts_dir, repo_root, "causal_interp_v2.json", CAUSAL_INTERP_SVG_NAME, render_causal_patching_and_act_svg, "causal interp")


def _render_sota_pareto_charts(charts_dir: Path, *, repo_root: Path) -> list[Path]:
    return _render_single_json_svg(charts_dir, repo_root, "sota_baselines_v1.json", SOTA_PARETO_SVG_NAME, render_sota_pareto_head_to_head_svg)


def _check_sota_pareto_charts(charts_dir: Path, *, repo_root: Path) -> list[str]:
    return _check_single_json_svg(charts_dir, repo_root, "sota_baselines_v1.json", SOTA_PARETO_SVG_NAME, render_sota_pareto_head_to_head_svg, "SOTA pareto")


def _check_v4_charts(telemetry: dict, charts_dir: Path, *, repo_root: Path) -> list[str]:
    drifts: list[str] = []
    for name, content in ((SVG_SAE_NAME, build_sae_circuit_svg(telemetry, repo_root=repo_root)), (SVG_DUPLEX_NAME, build_duplex_and_robustness_svg(telemetry, repo_root=repo_root))):
        out = charts_dir / name
        if not out.is_file():
            drifts.append(f"Missing v4 SVG: {out}")
        elif out.read_text(encoding="utf-8") != content:
            drifts.append(f"Drift detected in {out}; run python3 -m scripts.reporting.cli --target charts")
    return drifts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=("all", "charts", "paper", "web"), default="all")
    p.add_argument("--check", action="store_true", help="Fail closed on drift or hardcoded paper percentages")
    p.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = p.parse_args(argv)
    telemetry = load_unified_telemetry(args.repo_root)
    drifts: list[str] = []
    if args.target in ("all", "web"):
        drifts.extend(sync_web_metrics_v2(telemetry, args.repo_root, check_only=args.check))
    if args.target in ("all", "charts"):
        cdir, root = args.repo_root / "docs" / "charts", args.repo_root
        if args.check:
            for fn in (check_artistic_charts, check_advanced_charts, check_redteam_anatomy_charts, check_linguistic_anatomy_charts, check_pareto_atlas_charts, check_graph_roofline_charts):
                drifts.extend(fn(telemetry, cdir, repo_root=root))
            drifts.extend(_check_causal_interp_charts(cdir, repo_root=root))
            drifts.extend(_check_sota_pareto_charts(cdir, repo_root=root))
            for fn in (_check_v4_charts, check_v5_frontier_charts, check_v6_frontier_charts, check_v7_frontier_charts):
                drifts.extend(fn(telemetry, cdir, repo_root=root))
        else:
            counts = [
                len(render_all_v2_charts(telemetry, cdir)),
                *[len(fn(telemetry, cdir, repo_root=root)) for fn in (render_all_artistic_charts, render_all_advanced_charts, render_all_redteam_anatomy_charts, render_all_linguistic_anatomy_charts, render_all_pareto_atlas_charts, render_all_graph_roofline_charts)],
                len(_render_causal_interp_charts(cdir, repo_root=root)),
                len(_render_sota_pareto_charts(cdir, repo_root=root)),
                *[len(fn(telemetry, cdir, repo_root=root)) for fn in (render_all_v4_charts, render_all_v5_frontier_charts, render_all_v6_frontier_charts, render_all_v7_frontier_charts)],
            ]
            labels = ("v2 SVG charts", "artistic SVG charts", "advanced SVG charts", "red-team anatomy SVG chart", "linguistic anatomy SVG chart", "pareto frontier SVG chart", "ONNX graph roofline SVG chart", "causal interp SVG chart", "SOTA pareto SVG chart", "v4 SAE/duplex SVG charts", "v5 frontier SVG charts", "v6 ten-modality frontier SVG charts", "v7 vibe/rank frontier SVG charts")
            parts = [f"{n} {lbl}" for n, lbl in zip(counts, labels)]
            print(f"[reporting] Rendered {', '.join(parts[:-1])}, and {parts[-1]}.")
    if args.target in ("all", "paper"):
        drifts.extend(generate_paper_artifacts(telemetry, args.repo_root / "paper", check_only=args.check))
    if drifts:
        for d in drifts:
            print(f"[FAIL] {d}", file=sys.stderr)
        return 1
    print(f"[PASS] reporting --target {args.target} (check={args.check})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
