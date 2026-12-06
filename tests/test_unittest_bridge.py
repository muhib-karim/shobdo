"""Expose function-style test modules to `python3 -m unittest discover -s tests -v` (ignored by pytest)."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import unittest


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None) -> unittest.TestSuite:
    suite = unittest.TestSuite()
    tests_dir = Path(__file__).resolve().parent
    for path in sorted(tests_dir.glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        mod = importlib.import_module(f"tests.{path.stem}")
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if name.startswith("test_"):
                suite.addTest(unittest.FunctionTestCase(fn, description=f"{path.stem}.{name}"))
    return suite
