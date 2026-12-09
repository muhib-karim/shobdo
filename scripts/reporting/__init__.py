"""Modular Shobdo v1.0 telemetry ingestion, SVG charting, Markdown, Web, and LaTeX paper reporting package."""

from __future__ import annotations

from .ingest import load_unified_telemetry
from .schema import TelemetryBundle

__all__ = ["TelemetryBundle", "load_unified_telemetry"]
