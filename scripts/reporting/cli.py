"""Unified CLI for Shobdo v1.0 modular reporting (`python3 -m scripts.reporting.cli --target all|charts|paper|web [--check]`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.reporting.charts import render_all_v2_charts  # noqa: E402
from scripts.reporting.charts.advanced_viz import (  # noqa: E402
    check_advanced_charts,
    render_all_advanced_charts,
)
from scripts.reporting.charts.artistic import (  # noqa: E402
    check_artistic_charts,
    render_all_artistic_charts,
)
from scripts.reporting.charts.graph_roofline import (  # noqa: E402
    check_graph_roofline_charts,
    render_all_graph_roofline_charts,
)
from scripts.reporting.charts.linguistic_anatomy import (  # noqa: E402
    check_linguistic_anatomy_charts,
    render_all_linguistic_anatomy_charts,
)
from scripts.reporting.charts.pareto_atlas import (  # noqa: E402
    check_pareto_atlas_charts,
    render_all_pareto_atlas_charts,
)
from scripts.reporting.charts.redteam_anatomy import (  # noqa: E402
    check_redteam_anatomy_charts,
    render_all_redteam_anatomy_charts,
)
from scripts.reporting.ingest import load_unified_telemetry  # noqa: E402
from scripts.reporting.renderers.latex import generate_paper_artifacts  # noqa: E402
from scripts.reporting.renderers.web_assets import sync_web_metrics_v2  # noqa: E402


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
        charts_dir = args.repo_root / "docs" / "charts"
        if args.check:
            drifts.extend(check_artistic_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_advanced_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_redteam_anatomy_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_linguistic_anatomy_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_pareto_atlas_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_graph_roofline_charts(telemetry, charts_dir, repo_root=args.repo_root))
        else:
            written = render_all_v2_charts(telemetry, charts_dir)
            artistic = render_all_artistic_charts(telemetry, charts_dir, repo_root=args.repo_root)
            advanced = render_all_advanced_charts(telemetry, charts_dir, repo_root=args.repo_root)
            redteam = render_all_redteam_anatomy_charts(telemetry, charts_dir, repo_root=args.repo_root)
            ling = render_all_linguistic_anatomy_charts(telemetry, charts_dir, repo_root=args.repo_root)
            pareto = render_all_pareto_atlas_charts(telemetry, charts_dir, repo_root=args.repo_root)
            roof = render_all_graph_roofline_charts(telemetry, charts_dir, repo_root=args.repo_root)
            print(
                f"[reporting] Rendered {len(written)} v2 SVG charts, "
                f"{len(artistic)} artistic SVG charts, "
                f"{len(advanced)} advanced SVG charts, "
                f"{len(redteam)} red-team anatomy SVG chart, "
                f"{len(ling)} linguistic anatomy SVG chart, "
                f"{len(pareto)} pareto frontier SVG chart, and "
                f"{len(roof)} ONNX graph roofline SVG chart."
            )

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
