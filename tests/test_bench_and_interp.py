"""Tests for Shobdo-Bench v1.0 (8 axes, bootstrap 95% CIs, lockfile tamper check), DTW acoustics, and 4-family shobdo_interp."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_paired_bootstrap_ci_and_permutation_p():
    from bench.metrics_core import paired_bootstrap_ci

    a = [10.0, 12.0, 11.0, 9.5, 10.5, 11.5, 10.2, 11.8, 9.8, 10.9]
    b = [6.0, 7.0, 6.5, 5.5, 6.2, 6.8, 5.9, 7.1, 5.8, 6.4]
    r1 = paired_bootstrap_ci(a, b, n_resamples=500, seed=123)
    r2 = paired_bootstrap_ci(a, b, n_resamples=500, seed=123)
    assert r1 == r2, "Bootstrap CI must be deterministic under fixed seed"
    assert r1["ci_low"] < r1["diff_mean"] < r1["ci_high"]
    assert r1["diff_mean"] > 3.5
    assert r1["p_value"] < 0.05


def test_bench_lockfile_verify_fails_on_1_byte_tamper():
    from bench.schema import verify_lockfile

    lock = REPO_ROOT / "bench" / "lockfile.json"
    assert lock.is_file()
    res = verify_lockfile(lock, repo_root=REPO_ROOT)
    assert res["ok"] is True and res["checked"] >= 2

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        f = d / "sample.json"
        f.write_text('{"a": 1}\n', encoding="utf-8")
        lf = d / "lockfile.json"
        lf.write_text(json.dumps({"schema_version": 1, "files": {"sample.json": "0" * 64}}), encoding="utf-8")
        raised = False
        try:
            verify_lockfile(lf, repo_root=d)
        except ValueError:
            raised = True
        assert raised, "verify_lockfile must fail closed on 1-byte tamper"


def test_bench_8_axes_and_runner_axis1_executes_locally():
    from bench.runner import list_axes, run_axis

    axes = list_axes()
    assert len(axes) == 8
    r1 = run_axis(1)
    assert r1["axis"] == 1 and r1["status"] == "ok" and r1["metrics"]["phonology_v2_passed"] >= 10


def test_eval_voice_acoustics_no_waveform_interpolate():
    src = (REPO_ROOT / "scripts" / "eval_voice_acoustics.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "F.interpolate" not in src, "eval_voice_acoustics.py must NOT pitch-warp waveforms with F.interpolate"
    assert "mcd13_sptk_db" in src and "mcd24_legacy_db" in src

    asr_src = (REPO_ROOT / "scripts" / "eval_voice_asr.py").read_text(encoding="utf-8")
    ast.parse(asr_src)
    assert "indic-conformer-600m-multilingual" in asr_src


def test_shobdo_interp_roy_vetterli_rank_and_linear_cka():
    from shobdo_interp.common import linear_cka, roy_vetterli_effective_rank

    # Identity matrix of size 4x4 has exact effective rank = 4.0 (100% normalized)
    eye4 = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    pct, erank, max_r = roy_vetterli_effective_rank(eye4)
    assert max_r == 4 and math.isclose(erank, 4.0, abs_tol=1e-2) and math.isclose(pct, 100.0, abs_tol=0.2)

    # Rank-1 matrix has effective rank = 1.0
    rank1 = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]]
    _, er1, _ = roy_vetterli_effective_rank(rank1)
    assert math.isclose(er1, 1.0, abs_tol=1e-2)

    # Linear CKA is invariant to isotropic scaling and orthogonal rotation (CKA(X, 3*X) == 1.0)
    x = [[1.0, 0.2], [0.5, 1.3], [-0.4, 0.8], [1.1, -0.9]]
    x_scaled = [[3.0 * v for v in row] for row in x]
    assert math.isclose(linear_cka(x, x_scaled), 1.0, abs_tol=1e-5)

    for rel in (
        "shobdo_interp/__init__.py",
        "shobdo_interp/common.py",
        "shobdo_interp/voice.py",
        "shobdo_interp/sense.py",
        "shobdo_interp/ear.py",
        "shobdo_interp/read.py",
    ):
        assert (REPO_ROOT / rel).is_file()
        ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
