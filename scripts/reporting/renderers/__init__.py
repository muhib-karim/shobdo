"""Renderers for Markdown reports, Web assets, and zero-manual-numbers LaTeX papers."""

from __future__ import annotations

from .latex import generate_paper_artifacts, lint_paper_sections
from .markdown import render_v2_telemetry_markdown
from .web_assets import sync_web_metrics_v2

__all__ = ["generate_paper_artifacts", "lint_paper_sections", "render_v2_telemetry_markdown", "sync_web_metrics_v2"]
