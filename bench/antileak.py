"""Bench-side wrapper around scripts.antileak_global enforcing zero eval contamination."""

from scripts.antileak_global import LeakageError, assert_zero_leakage

__all__ = ["LeakageError", "assert_zero_leakage"]
