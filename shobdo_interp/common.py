"""Shared mechanistic interpretability primitives: Roy-Vetterli effective rank, linear CKA, and PCA."""

from __future__ import annotations

from collections.abc import Sequence
import math


def _jacobi_symmetric_eigenvalues(sym: list[list[float]], max_iter: int = 80) -> list[float]:
    n = len(sym)
    a = [list(row) for row in sym]
    for _ in range(max_iter * n):
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                v = abs(a[i][j])
                if v > max_off:
                    max_off, p, q = v, i, j
        if max_off < 1e-12:
            break
        diff = a[q][q] - a[p][p]
        tau = diff / (2.0 * a[p][q])
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = a[q][p] = 0.0
        for k in range(n):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq
    return sorted((max(0.0, a[i][i]) for i in range(n)), reverse=True)


def roy_vetterli_effective_rank(mat: Sequence[Sequence[float]]) -> tuple[float, float, int]:
    """Roy-Vetterli spectral entropy effective rank (NumPy fast-path + exact stdlib Jacobi fallback)."""
    try:
        import numpy as np

        m = np.asarray(mat, dtype=np.float64)
        m = m.reshape(m.shape[0], -1)
        max_r = int(min(m.shape))
        if max_r < 2:
            return 100.0, float(max_r), max_r
        s = np.linalg.svd(m, compute_uv=False)
        s = s[s > 1e-12]
        if not len(s):
            return 0.0, 0.0, max_r
        p = s / s.sum()
        erank = float(math.exp(-float(np.sum(p * np.log(p)))))
        return round(100.0 * erank / max_r, 1), round(erank, 3), max_r
    except ImportError:
        rows = [list(map(float, r)) for r in mat]
        m_r, n_c = len(rows), len(rows[0]) if rows else 0
        max_r = min(m_r, n_c)
        if max_r < 2:
            return 100.0, float(max_r), max_r
        # Form smaller Gram matrix (G = A A^T if m <= n else A^T A)
        if m_r <= n_c:
            gram = [[sum(rows[i][k] * rows[j][k] for k in range(n_c)) for j in range(m_r)] for i in range(m_r)]
        else:
            gram = [[sum(rows[k][i] * rows[k][j] for k in range(m_r)) for j in range(n_c)] for i in range(n_c)]
        eigs = _jacobi_symmetric_eigenvalues(gram)
        sv = [math.sqrt(ev) for ev in eigs if ev > 1e-18]
        if not sv:
            return 0.0, 0.0, max_r
        s_sum = sum(sv)
        erank = math.exp(-sum((v / s_sum) * math.log(v / s_sum) for v in sv))
        return round(100.0 * erank / max_r, 1), round(erank, 3), max_r


def linear_cka(x: Sequence[Sequence[float]], y: Sequence[Sequence[float]]) -> float:
    """Centered Linear Centered Kernel Alignment (Kornblith et al., 2019), scale & rotation invariant."""
    xr = [list(map(float, r)) for r in x]
    yr = [list(map(float, r)) for r in y]
    n = len(xr)
    if n == 0 or n != len(yr):
        raise ValueError("linear_cka requires equal nonempty row counts")
    dx, dy = len(xr[0]), len(yr[0])
    mx = [sum(xr[i][j] for i in range(n)) / n for j in range(dx)]
    my = [sum(yr[i][j] for i in range(n)) / n for j in range(dy)]
    xc = [[xr[i][j] - mx[j] for j in range(dx)] for i in range(n)]
    yc = [[yr[i][j] - my[j] for j in range(dy)] for i in range(n)]

    def _frob_sq_xt_y(a, b, da, db):
        tot = 0.0
        for i in range(da):
            for j in range(db):
                s = sum(a[k][i] * b[k][j] for k in range(n))
                tot += s * s
        return tot

    num = _frob_sq_xt_y(xc, yc, dx, dy)
    den = math.sqrt(max(_frob_sq_xt_y(xc, xc, dx, dx) * _frob_sq_xt_y(yc, yc, dy, dy), 1e-24))
    return round(num / den, 6)
