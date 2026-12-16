"""Shared trainer, evaluation, ONNX audit, strict JSON, and HF/tar helpers for Shobdo scripts.

Top-level imports are strictly Python stdlib so importing this module never triggers heavy deps.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
MAX_EDGE_FILE_BYTES = 30_000_000


def sanitize_json_value(value: Any) -> Any:
    """Recursively coerce scalars/Paths and replace non-finite floats with None."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return sanitize_json_value(value.item())
        except Exception:
            pass
    return str(value)


def assert_finite_json(obj: Any, path: str = "root") -> None:
    """Raise ValueError if any nested float is NaN or +/-Infinity."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} detected at {path}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite_json(v, f"{path}[{i}]")


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via PID-scoped temp file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]], *, sanitize: bool = True) -> None:
    """Write rows as UTF-8 JSONL atomically with allow_nan=False."""
    lines = [
        json.dumps(sanitize_json_value(r) if sanitize else r, ensure_ascii=False, allow_nan=False)
        for r in rows
    ]
    atomic_write_text(Path(path), ("\n".join(lines) + "\n") if lines else "")


def write_strict_json(path: Path, payload: Mapping[str, Any], *, sanitize: bool = True, indent: int = 2) -> dict[str, Any]:
    """Write strict finite JSON atomically and return the serialized dict."""
    clean = sanitize_json_value(dict(payload)) if sanitize else dict(payload)
    if not sanitize:
        assert_finite_json(clean)
    atomic_write_text(Path(path), json.dumps(clean, ensure_ascii=False, indent=indent, allow_nan=False) + "\n")
    return clean


def load_strict_json(path: Path) -> Any:
    """Load JSON while failing closed on NaN/Infinity constants."""
    def _reject(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant in {path}: {tok!r}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_short_commit(repo_dir: Path = REPO_ROOT) -> str:
    """Return short git HEAD sha or 'HEAD' when git metadata is unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.stdout.strip() or "HEAD" if res.returncode == 0 else "HEAD"
    except Exception:
        return "HEAD"


def verify_clean_provenance(
    repo_root: Path = REPO_ROOT,
    *,
    required_sources: Sequence[str] = (),
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Run AST + registry provenance verification and optionally verify required IDs."""
    from scripts.verify_provenance import verify_registry_and_ast

    reg_p = registry_path or (Path(repo_root) / "data" / "provenance_registry.json")
    ast_res = verify_registry_and_ast(Path(repo_root))
    violations = list(ast_res.get("violations") or [])
    if violations:
        raise ValueError(f"Provenance violations: {violations}")
    if required_sources:
        reg = load_strict_json(reg_p)
        by_id = {e["id"]: e for e in reg.get("entries", [])}
        allowed = set(reg.get("allowed_spdx", []))
        for src_id in required_sources:
            ent = by_id.get(src_id)
            if ent is None:
                raise ValueError(f"Missing required provenance entry: {src_id!r}")
            if ent.get("kind") == "eval_only":
                if ent.get("distillation_ok"):
                    raise ValueError(f"eval_only entry {src_id!r} illegally sets distillation_ok=True")
            elif ent.get("spdx") not in allowed:
                raise ValueError(f"Entry {src_id!r} has disallowed SPDX {ent.get('spdx')!r}")
    return {"ok": True, "entries": ast_res["entries"], "blocked_count": ast_res["blocked_count"], "verified_count": len(required_sources), "violations": []}


def ensure_pkgs(pkgs: Sequence[str], *, tag: str = "shobdo") -> None:
    """Pip-install any missing packages quietly when running on Colab."""
    missing = [p for p in pkgs if importlib.util.find_spec(p) is None]
    if missing:
        print(f"[{tag}] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def detect_runtime_packages(pkgs: Sequence[str] = ("numpy", "onnx", "onnxruntime", "torch", "huggingface_hub")) -> dict[str, bool]:
    """Return availability map for optional runtime packages without importing them."""
    return {p: importlib.util.find_spec(p) is not None for p in pkgs}


def run_py_cmd(cmd: Sequence[str], repo_root: Path = REPO_ROOT, *, tag: str = "shobdo", extra_env: Mapping[str, str] | None = None) -> None:
    """Execute a Python subprocess with repo PYTHONPATH and unbuffered logs."""
    env = {**os.environ, "PYTHONPATH": str(repo_root), "PYTHONUNBUFFERED": "1", **(extra_env or {})}
    print(f"[{tag}] EXEC: {' '.join(cmd)}", flush=True)
    subprocess.check_call(list(cmd), cwd=str(repo_root), env=env)


def cosine_lr_with_warmup(step: int, total_steps: int, peak_lr: float, min_lr: float = 0.0, warmup_steps: int = 0) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    s, tot, warm = max(0, int(step)), max(1, int(total_steps)), max(0, int(warmup_steps))
    if warm > 0 and s < warm:
        return float(peak_lr) * float(s + 1) / float(warm)
    denom = max(1, tot - warm)
    prog = min(1.0, max(0.0, float(s - warm) / float(denom)))
    return float(min_lr) + 0.5 * (float(peak_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * prog))


def update_ema_state_dict(ema_state: dict[str, Any] | None, model: Any, decay: float) -> dict[str, Any]:
    """Update CPU floating-point EMA shadow dictionary from a torch.nn.Module."""
    import torch

    d = float(decay)
    sd = model.state_dict()
    if ema_state is None:
        return {k: v.detach().cpu().clone() for k, v in sd.items()}
    with torch.no_grad():
        for k, v in sd.items():
            vc = v.detach().cpu()
            if torch.is_floating_point(vc):
                ema_state[k].mul_(d).add_(vc, alpha=1.0 - d)
            else:
                ema_state[k] = vc.clone()
    return ema_state


def atomic_save_checkpoint(path: Path, payload: Any) -> None:
    """Save a PyTorch checkpoint atomically via temp file + os.replace."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def percentile(values: Sequence[float], pct: float) -> float:
    """Pure-Python linear-interpolated percentile."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = (len(ordered) - 1) * (float(pct) / 100.0)
    lo, hi = int(idx), min(int(idx) + 1, len(ordered) - 1)
    return ordered[lo] * (1.0 - (idx - lo)) + ordered[hi] * (idx - lo)


def ort_cpu_session(onnx_path: Path, *, num_threads: int = 1) -> Any:
    """Create a thread-bounded CPUExecutionProvider ONNX Runtime InferenceSession."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = max(1, int(num_threads))
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def _pb_varint(buf: bytes | bytearray | memoryview, pos: int, end: int | None = None) -> tuple[int, int]:
    limit = len(buf) if end is None else end
    val = shift = 0
    while pos < limit:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed protobuf varint (>70 bits)")
    raise ValueError("Truncated protobuf varint")


def _pb_skip(buf: bytes | bytearray | memoryview, pos: int, wt: int, end: int | None = None) -> int:
    if wt == 0:
        return _pb_varint(buf, pos, end)[1]
    if wt == 1:
        return pos + 8
    if wt == 2:
        ln, pos = _pb_varint(buf, pos, end)
        return pos + ln
    if wt == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wt}")


def _pb_iter(buf: bytes | bytearray, start: int = 0, end: int | None = None) -> Iterator[tuple[int, int, Any]]:
    pos, limit = start, len(buf) if end is None else end
    while pos < limit:
        tag, pos = _pb_varint(buf, pos)
        fn, wt = tag >> 3, tag & 0x7
        if wt == 0:
            v, pos = _pb_varint(buf, pos)
            yield fn, wt, v
        elif wt == 2:
            ln, pos = _pb_varint(buf, pos)
            yield fn, wt, buf[pos : pos + ln]
            pos += ln
        else:
            pos = _pb_skip(buf, pos, wt)


def inspect_onnx_protobuf(data_or_path: bytes | Path) -> dict[str, Any]:
    """Pure-Python ONNX ModelProto wire parser (no third-party protobuf/onnx dependency)."""
    raw = Path(data_or_path).read_bytes() if isinstance(data_or_path, (str, Path)) else bytes(data_or_path)
    ir_version: int | None = None
    opsets: dict[str, int] = {}
    op_counts: Counter[str] = Counter()
    node_names: list[str] = []
    graph_found = False
    for fn, wt, val in _pb_iter(raw):
        if fn == 1 and wt == 0:
            ir_version = int(val)
        elif fn == 8 and wt == 2:
            dom, ver = "", 0
            for sfn, swt, sval in _pb_iter(val):
                if sfn == 1 and swt == 2:
                    dom = sval.decode("utf-8", errors="replace")
                elif sfn == 2 and swt == 0:
                    ver = int(sval)
            opsets[dom] = ver
        elif fn == 7 and wt == 2:
            graph_found = True
            for gfn, gwt, gval in _pb_iter(val):
                if gfn == 1 and gwt == 2:
                    nname, op_type = "", ""
                    for nfn, nwt, nval in _pb_iter(gval):
                        if nfn == 3 and nwt == 2:
                            nname = nval.decode("utf-8", errors="replace")
                        elif nfn == 4 and nwt == 2:
                            op_type = nval.decode("utf-8", errors="replace")
                    if op_type:
                        op_counts[op_type] += 1
                    if nname:
                        node_names.append(nname)
    conv_int = int(op_counts.get("ConvInteger", 0))
    mm_nbits = int(op_counts.get("MatMulNBits", 0))
    sgm_cnt = sum(1 for n in node_names if "sgm" in n.lower())
    return {
        "graph_found": graph_found,
        "ir_version": ir_version,
        "opsets": opsets,
        "op_count": int(sum(op_counts.values())),
        "op_counts": dict(sorted(op_counts.items())),
        "conv_integer_count": conv_int,
        "matmul_nbits_count": mm_nbits,
        "sgm_node_count": sgm_cnt,
        "zero_conv_integer": conv_int == 0,
    }


def validate_onnx_bundle_gate(
    onnx_paths: Sequence[Path],
    *,
    max_file_bytes: int = MAX_EDGE_FILE_BYTES,
    max_total_bytes: int | None = None,
    forbidden_ops: Sequence[str] = ("ConvInteger",),
) -> dict[str, Any]:
    """Fail-closed ONNX size and operator gate across one or more ONNX files."""
    files: dict[str, Any] = {}
    total_bytes, ok = 0, True
    for p in onnx_paths:
        p = Path(p)
        if not p.is_file():
            files[p.name] = {"exists": False}
            ok = False
            continue
        sz = p.stat().st_size
        total_bytes += sz
        info = inspect_onnx_protobuf(p)
        bad_ops = {op: info["op_counts"].get(op, 0) for op in forbidden_ops if info["op_counts"].get(op, 0) > 0}
        f_ok = sz <= max_file_bytes and not bad_ops and info["graph_found"]
        ok = ok and f_ok
        files[p.name] = {"size_bytes": sz, "size_mb": round(sz / 1e6, 3), "under_cap": sz <= max_file_bytes, "bad_ops": bad_ops, "op_count": info["op_count"]}
    if max_total_bytes is not None and total_bytes > max_total_bytes:
        ok = False
    return {"ok": ok, "total_bytes": total_bytes, "total_mb": round(total_bytes / 1e6, 3), "files": files}


def iter_hf_parquet_rows(
    repo_id: str,
    rel_paths: Sequence[str],
    columns: Sequence[str],
    *,
    revision: str | None = None,
    batch_size: int = 64,
    max_rows: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream rows from HuggingFace parquet files while releasing pyarrow pools between files."""
    import gc
    from huggingface_hub import hf_hub_download
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.antileak_global import assert_registered_source

    assert_registered_source(repo_id)
    yielded = 0
    for rel in rel_paths:
        if max_rows is not None and yielded >= max_rows:
            break
        kw = {"repo_type": "dataset"}
        if revision:
            kw["revision"] = revision
        lp = Path(hf_hub_download(repo_id, rel, **kw))
        pf = pq.ParquetFile(lp)
        cols = [c for c in columns if c in set(pf.schema_arrow.names)]
        for rb in pf.iter_batches(batch_size=batch_size, columns=cols):
            d = rb.to_pydict()
            for i in range(rb.num_rows):
                if max_rows is not None and yielded >= max_rows:
                    break
                yield {c: d[c][i] for c in cols}
                yielded += 1
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()


def write_tar_gz_from_dir(out_tar: Path, src_dir: Path, *, pattern: str = "*") -> Path:
    """Package regular files in src_dir atomically into out_tar."""
    out_tar, src_dir = Path(out_tar), Path(src_dir)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tar.parent / f".{out_tar.name}.tmp.{os.getpid()}"
    with tarfile.open(tmp, "w:gz") as tf:
        for p in sorted(src_dir.glob(pattern)):
            if p.is_file():
                tf.add(p, arcname=p.name)
    os.replace(tmp, out_tar)
    return out_tar


def extract_tar_gz_safe(tar_path: Path, dest_dir: Path) -> list[str]:
    """Safely extract regular files from a .tar.gz archive blocking path traversal."""
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            target = (dest / Path(m.name).name).resolve()
            if target.parent != dest:
                raise ValueError(f"Unsafe tar member path: {m.name}")
            src = tf.extractfile(m)
            if src is not None:
                target.write_bytes(src.read())
                extracted.append(target.name)
    return extracted


_FB_NP: Any = None
_WIN_NP: Any = None


def get_process_rss_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using Linux /proc/self/status and resource."""
    peak_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_mb = peak_kb / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
    cur_mb = peak_mb
    sp = Path("/proc/self/status")
    if sp.is_file():
        try:
            for ln in sp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("VmRSS:") and len(ps := ln.split()) >= 2:
                    cur_mb = float(ps[1]) / 1024.0
                    break
        except OSError:
            pass
    return round(cur_mb, 2), round(peak_mb, 2)


def try_import_numpy() -> Any | None:
    try:
        import numpy as np
        return np
    except ImportError:
        return None


_MATH_SUMPROD = getattr(math, "sumprod", None)


def dot_py(a: Sequence[float], b: Sequence[float]) -> float:
    return float(_MATH_SUMPROD(a, b)) if _MATH_SUMPROD is not None else sum(x * y for x, y in zip(a, b))


def linear_cka_matrix(reps: Mapping[str, list[list[float]]], modalities: Sequence[str]) -> dict[str, dict[str, float]]:
    """Compute pairwise Centered Linear CKA matrix across modalities (NumPy fast path + pure-Python fallback)."""
    np = try_import_numpy()
    mods = list(modalities)
    if np is not None:
        grams, norms = {}, {}
        for m in mods:
            x = np.asarray(reps[m], dtype=np.float64)
            xc = x - x.mean(axis=0, keepdims=True)
            k = xc @ xc.T
            grams[m], norms[m] = k, math.sqrt(max(float(np.sum(k * k)), 1e-24))
        out: dict[str, dict[str, float]] = {m: {} for m in mods}
        for i, ma in enumerate(mods):
            out[ma][ma] = 1.0
            for j in range(i + 1, len(mods)):
                mb = mods[j]
                out[ma][mb] = out[mb][ma] = round(max(0.0, min(1.0, float(np.sum(grams[ma] * grams[mb])) / max(norms[ma] * norms[mb], 1e-24))), 6)
        return out
    grams_p, norms_p = {}, {}
    for m in mods:
        rows, n, d = reps[m], len(reps[m]), len(reps[m][0])
        mc = [sum(rows[i][j] for i in range(n)) / n for j in range(d)]
        xc = [[rows[i][j] - mc[j] for j in range(d)] for i in range(n)]
        km, sq = [[0.0] * n for _ in range(n)], 0.0
        for a in range(n):
            for b in range(a, n):
                dt = dot_py(xc[a], xc[b])
                km[a][b] = km[b][a] = dt
                sq += dt * dt * (1.0 if a == b else 2.0)
        grams_p[m], norms_p[m] = km, math.sqrt(max(sq, 1e-24))
    out_p: dict[str, dict[str, float]] = {m: {} for m in mods}
    for i, ma in enumerate(mods):
        out_p[ma][ma], ka, n = 1.0, grams_p[ma], len(grams_p[ma])
        for j in range(i + 1, len(mods)):
            mb, kb = mods[j], grams_p[mods[j]]
            num = sum(dot_py(ka[a], kb[a]) for a in range(n))
            out_p[ma][mb] = out_p[mb][ma] = round(max(0.0, min(1.0, num / max(norms_p[ma] * norms_p[mb], 1e-24))), 6)
    return out_p


def solve_linear_system_py(a: list[list[float]], b_cols: list[list[float]]) -> list[list[float]]:
    """Solve A X = B via Gauss-Jordan elimination with partial pivoting."""
    n, m = len(a), len(b_cols[0])
    aug = [a[r][:] + b_cols[r][:] for r in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12 if diag >= 0.0 else -1e-12
        inv_d, prow = 1.0 / diag, aug[col]
        for j in range(col, n + m):
            prow[j] *= inv_d
        for r in range(n):
            if r != col and (factor := aug[r][col]) != 0.0:
                rrow = aug[r]
                for j in range(col, n + m):
                    rrow[j] -= factor * prow[j]
    return [row[n:] for row in aug]


def jacobi_top_k_basis_py(sym: list[list[float]], k: int) -> list[list[float]]:
    """Compute top-k eigenvectors of a small symmetric matrix in pure Python."""
    n = len(sym)
    a, v = [r[:] for r in sym], [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(40 * n):
        p, q, mo = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if (val := abs(a[i][j])) > mo:
                    mo, p, q = val, i, j
        if mo < 1e-10:
            break
        tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p], a[q][q], a[p][q], a[q][p] = app - t * apq, aqq + t * apq, 0.0, 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
        for r in range(n):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p], v[r][q] = c * vrp - s * vrq, s * vrp + c * vrq
    order = sorted(range(n), key=lambda idx: a[idx][idx], reverse=True)[:k]
    return [[v[r][col] for col in order] for r in range(n)]


def find_bengali_font_path() -> str | None:
    """Locate a Noto Sans Bengali / Lohit / FreeSans TTF font path on the host."""
    for cmd, args, matcher in (
        ("fc-list", [":lang=bn", "file"], lambda out: next((c for c in [ln.split(":", 1)[0].strip() for ln in out.splitlines() if ln.strip()] if "notosansbengali-regular" in c.lower() and Path(c).is_file()), None) or next((c for c in [ln.split(":", 1)[0].strip() for ln in out.splitlines() if ln.strip()] if "bengali" in c.lower() and Path(c).is_file()), None)),
        ("fc-match", ["-f", "%{file}", ":lang=bn"], lambda out: out.strip() if out.strip() and Path(out.strip()).is_file() else None),
    ):
        if (exe := shutil.which(cmd)):
            try:
                if (hit := matcher(subprocess.run([exe, *args], capture_output=True, text=True, check=False).stdout)):
                    return hit
            except Exception:
                pass
    for p in (Path.home() / ".local/share/fonts/NotoSansBengali-Regular.ttf", Path("/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"), Path("/usr/share/fonts/truetype/lohit-bengali/Lohit-Bengali.ttf"), Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf")):
        if p.is_file():
            return str(p)
    return None


def build_probe_onnx_and_session(src_onnx: Path, dst_onnx: Path, extra_tensors: Sequence[str], threads: int = 1) -> tuple[Any, dict[str, int]]:
    """Promote intermediate ONNX tensors to graph outputs and open a CPU ORT session."""
    import onnx
    from onnx import TensorProto, helper
    import onnxruntime as ort
    model = onnx.load(str(src_onnx))
    existing, nout = {o.name for o in model.graph.output}, {o for n in model.graph.node for o in n.output}
    added = []
    for tn in extra_tensors:
        if tn in nout and tn not in existing:
            model.graph.output.append(helper.make_tensor_value_info(tn, TensorProto.FLOAT, None))
            existing.add(tn)
            added.append(tn)
    if added:
        kept = [vi for vi in model.graph.value_info if vi.name not in set(added)]
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = max(1, int(threads)), 1
    sess = ort.InferenceSession(str(dst_onnx), opts, providers=["CPUExecutionProvider"])
    return sess, {o.name: i for i, o in enumerate(sess.get_outputs())}


def decode_audio_16k(audio_obj: Any, *, max_seconds: float | None = None) -> Any:
    """Decode HF audio dict/bytes/path to mono 16kHz float32 numpy array."""
    import numpy as np
    import soundfile as sf

    if isinstance(audio_obj, dict) and audio_obj.get("bytes"):
        wav, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=True)
    elif isinstance(audio_obj, dict) and audio_obj.get("path"):
        wav, sr = sf.read(audio_obj["path"], dtype="float32", always_2d=True)
    elif isinstance(audio_obj, (bytes, bytearray)):
        wav, sr = sf.read(io.BytesIO(audio_obj), dtype="float32", always_2d=True)
    elif isinstance(audio_obj, (str, Path)):
        wav, sr = sf.read(str(audio_obj), dtype="float32", always_2d=True)
    else:
        return None
    wav = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
    if int(sr) != 16000:
        try:
            from scipy.signal import resample_poly
            g = math.gcd(int(sr), 16000)
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
        except ImportError:
            from shobdo_ear.frontend import resample_fir
            wav = np.asarray(resample_fir(wav.tolist(), int(sr), 16000), dtype=np.float32)
    if max_seconds is not None and len(wav) > int(16000 * max_seconds):
        wav = wav[: int(16000 * max_seconds)]
    return wav.astype(np.float32, copy=False)


def fast_log_mel_16k(wav: Any, n_mels: int = 80, *, n_fft: int = 512, hop: int = 160) -> Any:
    """Compute vectorized log-Mel spectrogram (T, n_mels) matching shobdo_ear.frontend."""
    global _FB_NP, _WIN_NP
    import numpy as np
    from shobdo_ear.frontend import HOP, LOG_FLOOR, N_BINS, N_FFT, N_MELS, PREEMPH, SR, WIN, build_hann_window, build_htk_mel_bank

    x = np.asarray(wav, dtype=np.float32)
    eff_fft = N_FFT if (n_mels == N_MELS and n_fft == WIN and hop == HOP) else int(n_fft)
    win_len = min(WIN, eff_fft)
    if x.size < win_len:
        return np.zeros((0, int(n_mels)), dtype=np.float32)
    pe = np.empty_like(x)
    pe[0], pe[1:] = x[0], x[1:] - PREEMPH * x[:-1]
    idx = np.arange(win_len)[None, :] + (np.arange(1 + (len(pe) - win_len) // int(hop)) * int(hop))[:, None]
    if n_mels == N_MELS and eff_fft == N_FFT and hop == HOP:
        if _WIN_NP is None:
            _WIN_NP = np.asarray(build_hann_window(WIN), dtype=np.float32)
        if _FB_NP is None:
            fb = np.zeros((N_MELS, N_BINS), dtype=np.float32)
            for m, sp in enumerate(build_htk_mel_bank(SR, N_FFT, N_MELS)):
                for k, w in sp:
                    fb[m, k] = w
            _FB_NP = fb
        w_np, fb_np = _WIN_NP, _FB_NP
    else:
        w_np = np.asarray(build_hann_window(win_len), dtype=np.float32)
        fb_np = np.zeros((int(n_mels), eff_fft // 2 + 1), dtype=np.float32)
        for m, sp in enumerate(build_htk_mel_bank(SR, eff_fft, int(n_mels))):
            for k, w in sp:
                fb_np[m, k] = w
    spec = np.fft.rfft(pe[idx] * w_np[None, :], n=eff_fft, axis=-1)
    return np.log(np.maximum((spec.real * spec.real + spec.imag * spec.imag).astype(np.float32) @ fb_np.T, LOG_FLOOR)).astype(np.float32)


def stream_ear_log_probs(ear_engine: Any, pcm16_np: Any) -> tuple[list[list[float]], float, int]:
    """Run EarONNX in streaming 320 ms chunks and return (active_log_probs, total_ms, n_chunks)."""
    import numpy as np
    from shobdo_ear.frontend import LOG_FLOOR

    t0, mel = time.perf_counter(), fast_log_mel_16k(pcm16_np)
    if len(mel) == 0:
        return [], 0.0, 0
    log_floor = math.log(LOG_FLOOR)
    if (mm := ear_engine.meta.get("mel_mean")) and (mi := ear_engine.meta.get("mel_inv_std")):
        mv, iv = np.asarray(mm, dtype=np.float32), np.asarray(mi, dtype=np.float32)
        mel, pad_v = (mel - mv[None, :]) * iv[None, :], ((log_floor - mv) * iv).astype(np.float32)
    else:
        pad_v = np.full((mel.shape[1],), log_floor, dtype=np.float32)
    cf, caches, lp_rows, raw_len = int(ear_engine.meta.get("chunk_mel_frames", 32)), ear_engine.reset_caches(), [], len(mel)
    oidx = {nm: idx for idx, nm in enumerate(getattr(ear_engine, "_output_names", ()))}
    lp_idx, n_chunks = oidx.get("log_probs", 0), 0
    for st in range(0, raw_len, cf):
        ch = mel[st : st + cf]
        if len(ch) < cf:
            ch = np.concatenate((ch, np.broadcast_to(pad_v[None, :], (cf - len(ch), mel.shape[1]))), axis=0)
        outs = ear_engine.session.run(None, {"mel": ch[None, :, :], **caches})
        caches = {k: outs[oidx.get(f"next_{k}", i + 1)] for i, k in enumerate(ear_engine._cache_names)}
        lp_rows.extend(outs[lp_idx][0].tolist())
        n_chunks += 1
    return lp_rows[: max(raw_len // 8, 1)], (time.perf_counter() - t0) * 1000.0, n_chunks


def edit_distance_seq(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Levenshtein edit distance over any indexable sequence."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]


def _biquad_bp_pure(samples: list[float], sample_rate: int = 16000, f0_hz: float = 1200.0, q: float = 0.85) -> list[float]:
    if not samples:
        return []
    w0 = 2.0 * math.pi * f0_hz / float(sample_rate)
    alpha = math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    nb0, nb2, na1, na2 = alpha / a0, -alpha / a0, (-2.0 * math.cos(w0)) / a0, (1.0 - alpha) / a0
    out, x1, x2, y1, y2 = [0.0] * len(samples), 0.0, 0.0, 0.0, 0.0
    for i, x0 in enumerate(samples):
        y0 = nb0 * x0 + nb2 * x2 - na1 * y1 - na2 * y2
        out[i], x2, x1, y2, y1 = y0, x1, x0, y1, y0
    return out


def add_noise_at_snr_db(wav: Any, noise_type: str | None, *, snr_db: float = 10.0, seed: int = 0, sample_rate: int = 16000) -> Any:
    """Exact-SNR noise injector supporting white, pink, and 4-talker speech-band babble (NumPy or pure-Python)."""
    is_clean = noise_type is None or str(noise_type).strip().lower() == "clean"
    kind = "clean" if is_clean else str(noise_type).strip().lower()
    if kind not in ("clean", "white", "pink", "babble"):
        raise ValueError(f"Unsupported noise_type: {noise_type!r}")
    if not is_clean and not math.isfinite(float(snr_db)):
        raise ValueError(f"snr_db must be finite, got {snr_db!r}")
    if hasattr(wav, "__array__") and not isinstance(wav, (list, tuple)):
        import numpy as np
        x = np.asarray(wav, dtype=np.float64).reshape(-1)
        if is_clean or x.size == 0 or (sp := float(np.mean(x * x))) <= 1e-18:
            return np.asarray(x, dtype=np.float32).copy()
        nr = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
        if kind == "white":
            noise = nr.standard_normal(x.size)
        elif kind == "babble":
            t, freqs = np.arange(x.size, dtype=np.float64) / float(sample_rate), np.fft.rfftfreq(x.size, d=1.0 / float(sample_rate))
            bm = np.zeros_like(freqs)
            ib = (freqs >= 300.0) & (freqs <= 3400.0)
            bm[ib] = 1.0 / np.sqrt(np.maximum(freqs[ib] / 800.0, 1.0))
            noise = sum((0.55 + 0.45 * np.sin(2.0 * math.pi * mh * t + ph)) * np.fft.irfft(np.fft.rfft(nr.standard_normal(x.size)) * bm, n=x.size) for mh, ph in ((2.7, 0.0), (3.5, 1.4), (4.3, 2.5), (5.2, 3.8)))
        else:
            noise = np.asarray(add_noise_at_snr_db(x.tolist(), "pink", snr_db=snr_db, seed=seed, sample_rate=sample_rate), dtype=np.float64) - x
        noise = noise - float(np.mean(noise))
        if (npow := float(np.mean(noise * noise))) <= 1e-18:
            return np.asarray(x, dtype=np.float32).copy()
        return (x + math.sqrt((sp / (10.0 ** (float(snr_db) / 10.0))) / npow) * noise).astype(np.float32)
    samples = [float(x) for x in wav]
    if is_clean or not samples or (sig_pow := sum(x * x for x in samples) / len(samples)) <= 1e-18:
        return list(samples)
    rng = random.Random(int(seed))
    if kind == "white":
        noise = [rng.gauss(0.0, 1.0) for _ in samples]
    elif kind == "babble":
        noise = [0.0] * len(samples)
        for mhz, ph, f0 in ((2.7, 0.0, 850.0), (3.5, 1.4, 1300.0), (4.3, 2.5, 1850.0), (5.2, 3.8, 1100.0)):
            band, wm = _biquad_bp_pure([rng.gauss(0.0, 1.0) for _ in samples], sample_rate, f0, 0.85), 2.0 * math.pi * mhz / float(sample_rate)
            for i in range(len(samples)):
                noise[i] += (0.55 + 0.45 * math.sin(wm * i + ph)) * band[i]
    else:
        b = [0.0] * 7
        noise = []
        for _ in samples:
            w = rng.gauss(0.0, 1.0)
            b[0], b[1], b[2] = 0.99886 * b[0] + w * 0.0555179, 0.99332 * b[1] + w * 0.0750759, 0.96900 * b[2] + w * 0.1538520
            b[3], b[4], b[5] = 0.86650 * b[3] + w * 0.3104856, 0.55000 * b[4] + w * 0.5329522, -0.7616 * b[5] - w * 0.0168980
            noise.append(sum(b) + w * 0.5362)
            b[6] = w * 0.115926
    mn = sum(noise) / len(noise)
    noise = [v - mn for v in noise]
    if (n_pow := sum(x * x for x in noise) / len(noise)) <= 1e-18:
        return list(samples)
    scale = math.sqrt((sig_pow / (10.0 ** (float(snr_db) / 10.0))) / n_pow)
    return [x + scale * n for x, n in zip(samples, noise)]


def measure_snr_db(clean: Any, noisy: Any) -> float:
    """Measure exact empirical SNR (dB) between clean and noisy signals (NumPy or pure-Python)."""
    if hasattr(clean, "__array__") and not isinstance(clean, (list, tuple)):
        import numpy as np
        c, y = np.asarray(clean, dtype=np.float64).reshape(-1), np.asarray(noisy, dtype=np.float64).reshape(-1)
        if c.size != y.size or c.size == 0:
            raise ValueError("clean and noisy must have identical non-zero length")
        p_sig, p_noise = float(np.mean(c * c)), float(np.mean((y - c) ** 2))
        return 120.0 if p_noise <= 1e-18 else (-120.0 if p_sig <= 1e-18 else 10.0 * math.log10(p_sig / p_noise))
    if len(clean) != len(noisy) or not clean:
        raise ValueError("clean and noisy must have identical non-zero length")
    sig_pow = sum(float(c) ** 2 for c in clean)
    err_pow = sum((float(n) - float(c)) ** 2 for c, n in zip(clean, noisy))
    return 120.0 if err_pow <= 1e-18 else (-120.0 if sig_pow <= 1e-18 else 10.0 * math.log10(sig_pow / err_pow))


def normalize_bn_nfc(text: str) -> str:
    """Canonical NFC Bengali normalization collapsing decomposed nukta sequences and whitespace."""
    if not text:
        return ""
    s = str(text).strip()
    if not s:
        return ""
    if not s.isascii():
        import unicodedata

        s = unicodedata.normalize("NFC", s)
        if "\u09bc" in s:
            s = s.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
    return " ".join(s.split())


_PB_DTYPE_NAMES = {0: "UNDEFINED", 1: "FLOAT32", 2: "UINT8", 3: "INT8", 4: "UINT16", 5: "INT16", 6: "INT32", 7: "INT64", 8: "STRING", 9: "BOOL", 10: "FLOAT16", 11: "DOUBLE", 12: "UINT32", 13: "UINT64", 16: "BFLOAT16"}
_PB_DTYPE_BYTES = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2, 11: 8, 12: 4, 13: 8, 16: 2}


def _pb_tensor(buf: memoryview, start: int, end: int, *, extract_raw: bool = False) -> dict[str, Any]:
    import struct

    pos, dims, dtype, name, raw_slice, fvals, ivals, dvals, tbytes = start, [], 0, "", None, [], [], [], 0
    while pos < end:
        tag, pos = _pb_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1 and wt in (0, 2):
            if wt == 0:
                d, pos = _pb_varint(buf, pos, end)
                dims.append(int(d))
            else:
                ln, pos = _pb_varint(buf, pos, end)
                sub_end = pos + ln
                while pos < sub_end:
                    d, pos = _pb_varint(buf, pos, sub_end)
                    dims.append(int(d))
        elif fn == 2 and wt == 0:
            dtype, pos = _pb_varint(buf, pos, end)
        elif fn == 8 and wt == 2:
            ln, pos = _pb_varint(buf, pos, end)
            name, pos = bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace"), pos + ln
        elif fn == 9 and wt == 2:
            ln, pos = _pb_varint(buf, pos, end)
            raw_slice, pos = (pos, pos + ln), pos + ln
        elif fn in (4, 10):
            sz, fmt = (4, "f") if fn == 4 else (8, "d")
            arr = fvals if fn == 4 else dvals
            if wt == 2:
                ln, pos = _pb_varint(buf, pos, end)
                tbytes += ln
                if extract_raw and ln >= sz:
                    arr.extend(struct.unpack(f"<{ln // sz}{fmt}", buf[pos : pos + ln]))
                pos += ln
            elif (fn == 4 and wt == 5) or (fn == 10 and wt == 1):
                tbytes += sz
                if extract_raw:
                    arr.append(struct.unpack(f"<{fmt}", buf[pos : pos + sz])[0])
                pos += sz
            else:
                pos = _pb_skip(buf, pos, wt, end)
        elif fn == 5 and wt in (0, 2):
            if wt == 0:
                v, pos = _pb_varint(buf, pos, end)
                tbytes += 4
                if extract_raw:
                    ivals.append(int(v))
            else:
                ln, pos = _pb_varint(buf, pos, end)
                sub_end = pos + ln
                while pos < sub_end:
                    v, pos = _pb_varint(buf, pos, sub_end)
                    tbytes += 4
                    if extract_raw:
                        ivals.append(int(v))
        else:
            pos = _pb_skip(buf, pos, wt, end)
    numel = math.prod(max(1, d) for d in dims) if dims else (1 if (raw_slice or tbytes > 0) else 0)
    rbytes = (raw_slice[1] - raw_slice[0]) if raw_slice is not None else 0
    out: dict[str, Any] = {
        "name": name, "dims": dims, "numel": int(numel), "data_type": int(dtype),
        "dtype": _PB_DTYPE_NAMES.get(dtype, f"TYPE_{dtype}"),
        "bytes": int(rbytes or tbytes or numel * _PB_DTYPE_BYTES.get(dtype, 4)),
    }
    if extract_raw:
        out.update({"raw_slice": raw_slice, "float_vals": fvals, "int32_vals": ivals, "double_vals": dvals})
    return out


def pb_parse_onnx_graph(onnx_path: Path, *, extract_raw: bool = False) -> dict[str, Any]:
    """Parse ONNX graph nodes, initializers, and IO strictly in pure Python."""
    raw = Path(onnx_path).read_bytes()
    mv, pos, end = memoryview(raw), 0, len(raw)
    nodes, inits, gins, gouts = [], [], [], []
    while pos < end:
        tag, pos = _pb_varint(mv, pos, end)
        if (tag >> 3) == 7 and (tag & 7) == 2:
            ln, pos = _pb_varint(mv, pos, end)
            gp, ge = pos, pos + ln
            pos = ge
            while gp < ge:
                gt, gp = _pb_varint(mv, gp, ge)
                gf, gw = gt >> 3, gt & 7
                if gf == 1 and gw == 2:
                    nlen, gp = _pb_varint(mv, gp, ge)
                    np_, ne = gp, gp + nlen
                    gp = ne
                    ins, outs, name, op = [], [], "", ""
                    while np_ < ne:
                        nt, np_ = _pb_varint(mv, np_, ne)
                        nf, nw = nt >> 3, nt & 7
                        if nw == 2 and nf in (1, 2, 3, 4):
                            sl, np_ = _pb_varint(mv, np_, ne)
                            s, np_ = bytes(mv[np_ : np_ + sl]).decode("utf-8", errors="replace"), np_ + sl
                            if nf == 1: ins.append(s)
                            elif nf == 2: outs.append(s)
                            elif nf == 3: name = s
                            else: op = s
                        else:
                            np_ = _pb_skip(mv, np_, nw, ne)
                    nodes.append({"idx": len(nodes), "op": op, "name": name, "inputs": ins, "outputs": outs})
                elif gf == 5 and gw == 2:
                    tlen, gp = _pb_varint(mv, gp, ge)
                    inits.append(_pb_tensor(mv, gp, gp + tlen, extract_raw=extract_raw))
                    gp += tlen
                elif gf in (11, 12) and gw == 2:
                    vlen, gp = _pb_varint(mv, gp, ge)
                    vp, ve = gp, gp + vlen
                    gp = ve
                    vname = ""
                    while vp < ve:
                        vt, vp = _pb_varint(mv, vp, ve)
                        if (vt >> 3) == 1 and (vt & 7) == 2:
                            sl, vp = _pb_varint(mv, vp, ve)
                            vname, vp = bytes(mv[vp : vp + sl]).decode("utf-8", errors="replace"), vp + sl
                        else:
                            vp = _pb_skip(mv, vp, vt & 7, ve)
                    (gins if gf == 11 else gouts).append(vname)
                else:
                    gp = _pb_skip(mv, gp, gw, ge)
        else:
            pos = _pb_skip(mv, pos, tag & 7, end)
    init_names = {t["name"] for t in inits}
    out: dict[str, Any] = {
        "file": Path(onnx_path).name, "file_bytes": len(raw), "nodes": nodes,
        "initializers": inits, "inputs": [n for n in gins if n not in init_names], "outputs": gouts,
    }
    if extract_raw:
        out["_raw_bytes"] = raw
    return out
