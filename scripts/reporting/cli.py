"""Unified CLI for Shobdo v1.0 modular reporting (`python3 -m scripts.reporting.cli --target all|charts|paper|web [--check]`)."""

from __future__ import annotations

import argparse
import json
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
from scripts.reporting.charts.causal_interp import (  # noqa: E402
    render_causal_patching_and_act_svg,
)
from scripts.reporting.charts.sota_pareto import (  # noqa: E402
    render_sota_pareto_head_to_head_svg,
)
from scripts.reporting.charts.sae_and_duplex import (  # noqa: E402
    SVG_DUPLEX_NAME,
    SVG_SAE_NAME,
    build_duplex_and_robustness_svg,
    build_sae_circuit_svg,
    render_all_v4_charts,
)
from scripts.reporting.charts.frontier_v3_charts import (  # noqa: E402
    check_v5_frontier_charts,
    render_all_v5_frontier_charts,
)
from scripts.reporting.charts.frontier_v4_charts import (  # noqa: E402
    check_v6_frontier_charts,
    render_all_v6_frontier_charts,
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

CAUSAL_INTERP_SVG_NAME = "v2_causal_patching_and_act_frontier.svg"
SOTA_PARETO_SVG_NAME = "v2_sota_pareto_head_to_head.svg"


def _render_causal_interp_charts(charts_dir: Path, *, repo_root: Path) -> list[Path]:
    src = repo_root / "results" / "telemetry" / "causal_interp_v2.json"
    if not src.is_file():
        return []
    payload = json.loads(src.read_text(encoding="utf-8"))
    svg = render_causal_patching_and_act_svg(payload)
    charts_dir.mkdir(parents=True, exist_ok=True)
    out = charts_dir / CAUSAL_INTERP_SVG_NAME
    out.write_text(svg, encoding="utf-8")
    return [out]


def _check_causal_interp_charts(charts_dir: Path, *, repo_root: Path) -> list[str]:
    src = repo_root / "results" / "telemetry" / "causal_interp_v2.json"
    if not src.is_file():
        return []
    payload = json.loads(src.read_text(encoding="utf-8"))
    expected = render_causal_patching_and_act_svg(payload)
    out = charts_dir / CAUSAL_INTERP_SVG_NAME
    if not out.is_file():
        return [f"Missing causal interp SVG: {out}"]
    if out.read_text(encoding="utf-8") != expected:
        return [f"Drift detected in {out}; run python3 -m scripts.reporting.cli --target charts"]
    return []


def _render_sota_pareto_charts(charts_dir: Path, *, repo_root: Path) -> list[Path]:
    src = repo_root / "results" / "telemetry" / "sota_baselines_v1.json"
    if not src.is_file():
        return []
    payload = json.loads(src.read_text(encoding="utf-8"))
    svg = render_sota_pareto_head_to_head_svg(payload)
    charts_dir.mkdir(parents=True, exist_ok=True)
    out = charts_dir / SOTA_PARETO_SVG_NAME
    out.write_text(svg, encoding="utf-8")
    return [out]


def _check_sota_pareto_charts(charts_dir: Path, *, repo_root: Path) -> list[str]:
    src = repo_root / "results" / "telemetry" / "sota_baselines_v1.json"
    if not src.is_file():
        return []
    payload = json.loads(src.read_text(encoding="utf-8"))
    expected = render_sota_pareto_head_to_head_svg(payload)
    out = charts_dir / SOTA_PARETO_SVG_NAME
    if not out.is_file():
        return [f"Missing SOTA pareto SVG: {out}"]
    if out.read_text(encoding="utf-8") != expected:
        return [f"Drift detected in {out}; run python3 -m scripts.reporting.cli --target charts"]
    return []


def _check_v4_charts(telemetry: dict, charts_dir: Path, *, repo_root: Path) -> list[str]:
    drifts: list[str] = []
    expected = {
        SVG_SAE_NAME: build_sae_circuit_svg(telemetry, repo_root=repo_root),
        SVG_DUPLEX_NAME: build_duplex_and_robustness_svg(telemetry, repo_root=repo_root),
    }
    for name, content in expected.items():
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
        charts_dir = args.repo_root / "docs" / "charts"
        if args.check:
            drifts.extend(check_artistic_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_advanced_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_redteam_anatomy_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_linguistic_anatomy_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_pareto_atlas_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_graph_roofline_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(_check_causal_interp_charts(charts_dir, repo_root=args.repo_root))
            drifts.extend(_check_sota_pareto_charts(charts_dir, repo_root=args.repo_root))
            drifts.extend(_check_v4_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_v5_frontier_charts(telemetry, charts_dir, repo_root=args.repo_root))
            drifts.extend(check_v6_frontier_charts(telemetry, charts_dir, repo_root=args.repo_root))
        else:
            written = render_all_v2_charts(telemetry, charts_dir)
            artistic = render_all_artistic_charts(telemetry, charts_dir, repo_root=args.repo_root)
            advanced = render_all_advanced_charts(telemetry, charts_dir, repo_root=args.repo_root)
            redteam = render_all_redteam_anatomy_charts(telemetry, charts_dir, repo_root=args.repo_root)
            ling = render_all_linguistic_anatomy_charts(telemetry, charts_dir, repo_root=args.repo_root)
            pareto = render_all_pareto_atlas_charts(telemetry, charts_dir, repo_root=args.repo_root)
            roof = render_all_graph_roofline_charts(telemetry, charts_dir, repo_root=args.repo_root)
            causal = _render_causal_interp_charts(charts_dir, repo_root=args.repo_root)
            sota = _render_sota_pareto_charts(charts_dir, repo_root=args.repo_root)
            v4 = render_all_v4_charts(telemetry, charts_dir, repo_root=args.repo_root)
            v5 = render_all_v5_frontier_charts(telemetry, charts_dir, repo_root=args.repo_root)
            v6 = render_all_v6_frontier_charts(telemetry, charts_dir, repo_root=args.repo_root)
            print(
                f"[reporting] Rendered {len(written)} v2 SVG charts, "
                f"{len(artistic)} artistic SVG charts, "
                f"{len(advanced)} advanced SVG charts, "
                f"{len(redteam)} red-team anatomy SVG chart, "
                f"{len(ling)} linguistic anatomy SVG chart, "
                f"{len(pareto)} pareto frontier SVG chart, "
                f"{len(roof)} ONNX graph roofline SVG chart, "
                f"{len(causal)} causal interp SVG chart, "
                f"{len(sota)} SOTA pareto SVG chart, "
                f"{len(v4)} v4 SAE/duplex SVG charts, "
                f"{len(v5)} v5 frontier SVG charts, and "
                f"{len(v6)} v6 ten-modality frontier SVG charts."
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
