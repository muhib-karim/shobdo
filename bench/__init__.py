"""Shobdo-Bench v1.0: 8-axis clean-room Bangla Edge-AI benchmark suite with 95% bootstrap CIs."""

from .metrics_core import cer, paired_bootstrap_ci, wer
from .runner import list_axes, run_axis
from .schema import verify_lockfile

__all__ = ["cer", "list_axes", "paired_bootstrap_ci", "run_axis", "verify_lockfile", "wer"]
