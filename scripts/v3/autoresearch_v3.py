#!/usr/bin/env python3
"""Karpathy-style continuous autonomous research scheduler for Shobdo v3 on Colab GPUs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v3.research_graph import (
    load_or_init_graph,
    prune_stalled_branches,
    propose_next_experiments,
    record_outcome,
    register_node,
    render_graph_svg,
    save_graph,
)

STATE_DIR = Path("/tmp/shobdo-fleet/v3")
STATE_PATH = STATE_DIR / "autoresearch_v3_state.json"
PID_PATH = STATE_DIR / "autoresearch_v3.pid"
LOW_CU_ALERT_PATH = STATE_DIR / "LOW_CU_ALERT.json"
TSV_PATH = REPO_ROOT / "autoresearch" / "v3_results.tsv"
HF_TOKEN_PATH = Path("/home/ubuntu/.cache/huggingface/token")

MAX_CONCURRENT_VMS = 8
MAX_PER_ACCOUNT = 4
MIN_CU_RESERVE = 1000.0
DEFAULT_POLL_INTERVAL = 90
ALLOC_BACKOFF_S = 90.0
WARM_IDLE_TTL_S = 180.0
DEAD_TIER_TTL_S = 600.0

_INFRA_TRACKS = {"asr_corpus", "asr_kenlm", "asr_pseudo", "asr_sota_bench"}
_NON_ASR_TRACKS = {"doc_v3", "tts"}

TSV_HEADER = "\t".join([
    "exp_id",
    "track",
    "hf_repo",
    "hf_subdir",
    "commit",
    "gpu",
    "step_or_epoch",
    "primary_metric",
    "primary_val",
    "secondary_summary",
    "status",
    "hypothesis",
])


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    try:
        val = float(raw)
    except ValueError:
        return float(default)
    return val if math.isfinite(val) else float(default)


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_utc_after(delta_s: float) -> str:
    return datetime.fromtimestamp(time.time() + max(0.0, float(delta_s)), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _short_git_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        sha = (res.stdout or "").strip()
        return sha or "unknown"
    except Exception:
        return "unknown"


def _hf_token() -> str:
    for fp in (os.environ.get("SHOBDO_HF_TOKEN_FILE", ""), str(HF_TOKEN_PATH)):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    tok_env = (os.environ.get("HF_TOKEN") or "").strip()
    if tok_env:
        return tok_env
    raise SystemExit(f"Missing HF token file: {HF_TOKEN_PATH}")


def _acquire_pid_lock() -> None:
    """Prevent duplicate autoresearch_v3 daemons while cleaning up stale PID locks."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if PID_PATH.is_file():
        raw = PID_PATH.read_text(encoding="utf-8").strip()
        if raw.isdigit():
            old_pid = int(raw)
            if old_pid != os.getpid():
                try:
                    os.kill(old_pid, 0)
                    cmdline_p = Path(f"/proc/{old_pid}/cmdline")
                    cmd = (
                        cmdline_p.read_text(encoding="utf-8", errors="replace").replace("\x00", " ")
                        if cmdline_p.is_file()
                        else ""
                    )
                    if "autoresearch_v3.py" in cmd:
                        raise SystemExit(f"Another autoresearch_v3.py is already running (pid={old_pid})")
                except ProcessLookupError:
                    pass
                except PermissionError:
                    raise SystemExit(f"Another autoresearch_v3.py is already running (pid={old_pid})")
    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")


def _release_pid_lock() -> None:
    try:
        if PID_PATH.is_file() and PID_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def _save_state(state: dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _maybe_write_low_cu_alert(
    total_cu: float,
    alert_path: Path = LOW_CU_ALERT_PATH,
    *,
    threshold: float = 1050.0,
    reserve_cu: float = MIN_CU_RESERVE,
) -> bool:
    """Write LOW_CU_ALERT.json atomically when combined CU drops to or below threshold."""
    if float(total_cu) > float(threshold):
        return False
    alert_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": _now_utc(),
        "total_cu": round(float(total_cu), 2),
        "threshold_cu": round(float(reserve_cu), 2),
        "status": "low_cu_alert",
    }
    tmp_p = alert_path.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp_p, alert_path)
    return True


def _ensure_tsv_header(tsv_path: Path = TSV_PATH) -> None:
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    if not tsv_path.is_file() or tsv_path.stat().st_size == 0:
        tsv_path.write_text(TSV_HEADER + "\n", encoding="utf-8")


def append_tsv_row(row: dict[str, Any], tsv_path: Path = TSV_PATH) -> None:
    """Append one real, sanitized experiment row to autoresearch/v3_results.tsv."""
    _ensure_tsv_header(tsv_path)
    cols = [
        "exp_id",
        "track",
        "hf_repo",
        "hf_subdir",
        "commit",
        "gpu",
        "step_or_epoch",
        "primary_metric",
        "primary_val",
        "secondary_summary",
        "status",
        "hypothesis",
    ]
    vals = []
    for c in cols:
        v = str(row.get(c, "")).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
        vals.append(v if v else "-")
    with tsv_path.open("a", encoding="utf-8") as fh:
        fh.write("\t".join(vals) + "\n")


_TRACK_PRIMARY_METRIC: dict[str, str] = {
    "asr_flagship": "asr_composite_wer_pct",
    "asr_dialects": "asr_composite_wer_pct",
    "asr_full": "asr_composite_wer_pct",
    "asr_largev3": "asr_composite_wer_pct",
    "asr_medium": "asr_composite_wer_pct",
    "asr_w2vbert": "asr_composite_wer_pct",
    "asr_qwen3": "asr_composite_wer_pct",
    "asr_soup": "asr_composite_wer_pct",
    "asr_ensemble": "asr_composite_wer_pct",
    "asr_rescore": "asr_composite_wer_pct",
    "asr_mobile": "mobile_composite_wer_pct",
    "doc_v3": "doc_composite_score",
    "tts": "tts_mean_cer_pct",
    "asr_corpus": "total_utts",
    "asr_kenlm": "perplexity",
    "asr_pseudo": "kept_clips",
    "asr_sota_bench": "sota_models_ok",
}


def _load_track_bests_from_tsv(
    defaults: dict[str, float],
    tsv_path: Path = TSV_PATH,
) -> dict[str, float]:
    """Seed track best scores from KEEP rows with matching primary metrics in v3_results.tsv."""
    bests = dict(defaults)
    if not tsv_path.is_file():
        return bests
    try:
        lines = tsv_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return bests
    if len(lines) < 2:
        return bests

    header = [col.strip() for col in lines[0].split("\t")]
    col_idx = {name: idx for idx, name in enumerate(header)}
    required = ("track", "primary_metric", "primary_val", "status")
    if not all(name in col_idx for name in required):
        return bests

    i_track = col_idx["track"]
    i_metric = col_idx["primary_metric"]
    i_val = col_idx["primary_val"]
    i_status = col_idx["status"]
    min_len = max(i_track, i_metric, i_val, i_status) + 1

    for raw_line in lines[1:]:
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t")
        if len(parts) < min_len:
            continue
        if parts[i_status].strip() != "KEEP":
            continue
        track = parts[i_track].strip()
        if track in _INFRA_TRACKS:
            continue
        expected_metric = _TRACK_PRIMARY_METRIC.get(track)
        if not expected_metric or parts[i_metric].strip() != expected_metric:
            continue
        try:
            val = float(parts[i_val].strip())
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        if track == "doc_v3":
            bests[track] = max(bests[track], val) if track in bests else val
        else:
            bests[track] = min(bests[track], val) if track in bests else val
    return bests


def _carry_forward_state(
    *,
    adopt_active: bool,
    state_path: Path = STATE_PATH,
    tsv_path: Path = TSV_PATH,
) -> tuple[int, dict[str, float], dict[str, dict[str, Any]], dict[str, str]]:
    """Load baseline bests from TSV and carry forward prior daemon state on --adopt-active."""
    prev_completed = 0
    track_bests = _load_track_bests_from_tsv(
        {"asr_flagship": 40.21, "asr_mobile": 42.68, "doc_v3": 0.8989, "tts": 27.12},
        tsv_path=tsv_path,
    )
    export_state: dict[str, dict[str, Any]] = {
        "mobile": {"last_wer": None, "done": False},
        "flagship": {"last_wer": None, "done": False},
    }
    prev_active_by_sess: dict[str, str] = {}

    if adopt_active and state_path.is_file():
        try:
            prev_state = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(prev_state, dict):
                prev_comp = prev_state.get("experiments_completed")
                if isinstance(prev_comp, int) and not isinstance(prev_comp, bool) and prev_comp > 0:
                    prev_completed = prev_comp
                prev_tb = prev_state.get("track_bests")
                if isinstance(prev_tb, dict):
                    for tk, tv in prev_tb.items():
                        if isinstance(tv, (int, float)) and not isinstance(tv, bool):
                            fv = float(tv)
                            if not math.isfinite(fv):
                                continue
                            if tk == "doc_v3":
                                track_bests[tk] = max(track_bests[tk], fv) if tk in track_bests else fv
                            else:
                                track_bests[tk] = min(track_bests[tk], fv) if tk in track_bests else fv
                prev_ex = prev_state.get("exports")
                if isinstance(prev_ex, dict):
                    for ek in ("mobile", "flagship"):
                        ev = prev_ex.get(ek)
                        if isinstance(ev, dict):
                            export_state[ek]["done"] = bool(ev.get("done", False))
                            lw = ev.get("last_wer")
                            if isinstance(lw, (int, float)) and not isinstance(lw, bool):
                                flw = float(lw)
                                if math.isfinite(flw):
                                    export_state[ek]["last_wer"] = flw
                prev_active_pid_by_sess: dict[str, int] = {}
                for p_eid, p_info in (prev_state.get("active") or {}).items():
                    if isinstance(p_info, dict) and p_info.get("session"):
                        sess_k = str(p_info["session"])
                        raw_pid = p_info.get("pid")
                        cand_pid = int(raw_pid) if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else -1
                        if sess_k not in prev_active_pid_by_sess or cand_pid >= prev_active_pid_by_sess[sess_k]:
                            prev_active_by_sess[sess_k] = str(p_eid)
                            prev_active_pid_by_sess[sess_k] = cand_pid
        except Exception as exc:
            print(f"[autoresearch-v3] Prior state carry-forward warning: {exc}", flush=True)

    return prev_completed, track_bests, export_state, prev_active_by_sess


def _get_account_status() -> tuple[float, dict[str, int]]:
    """Query Colab balance and active VM counts per account."""
    res = subprocess.run(["colab", "accounts"], capture_output=True, text=True, timeout=30, check=False)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    m_tot = re.search(r"TOTAL:\s*([0-9]+(?:\.[0-9]+)?)\s*CU", out)
    total_cu = float(m_tot.group(1)) if m_tot else 0.0
    counts: dict[str, int] = {"muhib": 0, "karim": 0}
    for acct in ("muhib", "karim"):
        m_a = re.search(rf"^{acct}\b.*?\|\s*(\d+)\s+active", out, flags=re.M)
        if m_a:
            counts[acct] = int(m_a.group(1))
    return total_cu, counts


def _find_active_shobdo_sessions() -> dict[tuple[str, str], str]:
    """Return {(account, session_name): gpu_label} strictly for shobdo-* VMs."""
    from scripts.v3.launch_v3_job import _colab_env, _load_fleet_endpoint_map, _parse_owned_sessions

    ep_map = _load_fleet_endpoint_map(STATE_DIR)
    active: dict[tuple[str, str], str] = {}
    for acct in ("muhib", "karim"):
        sr = subprocess.run(
            ["colab", "--account", acct, "sessions"],
            env=_colab_env(acct),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        txt = (sr.stdout or "") + "\n" + (sr.stderr or "")
        for sess in _parse_owned_sessions(txt, ep_map):
            if sess.startswith("shobdo-"):
                gpu = "Colab"
                for ln in txt.splitlines():
                    if sess in ln or any(ep in ln and ep_map.get(ep) == sess for ep in ep_map):
                        m_hw = re.search(r"Hardware:\s*([A-Za-z0-9_-]+)", ln)
                        if m_hw:
                            gpu = m_hw.group(1)
                        break
                active[(acct, sess)] = gpu
    return active


def _stop_session_safe(account: str, session: str) -> None:
    """Stop a single owned shobdo-* Colab VM safely (never touches foreign VMs)."""
    if not session.startswith("shobdo-"):
        return
    from scripts.v3.launch_v3_job import _colab_env

    cfg_p = STATE_DIR / f"{account}_{session}.json"
    cmd = ["timeout", "35", "colab", "--account", account]
    if cfg_p.is_file():
        cmd.extend(["--config", str(cfg_p)])
    cmd.extend(["stop", "-s", session])
    subprocess.run(cmd, env=_colab_env(account), capture_output=True, text=True, check=False)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _fetch_hf_json(
    repo_id: str,
    rel_path: str,
    local_dst: Path | None = None,
    *,
    repo_type: str = "model",
) -> dict[str, Any] | None:
    from huggingface_hub import hf_hub_download

    try:
        fp = Path(hf_hub_download(repo_id, rel_path, repo_type=repo_type, force_download=True, token=_hf_token()))
        data = json.loads(fp.read_text(encoding="utf-8"))
        if local_dst is not None:
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            local_dst.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        return data if isinstance(data, dict) else None
    except Exception:
        return _read_json_dict(local_dst) if local_dst is not None else None


def _promote_hf_subdir(repo_id: str, subdir: str, extra_meta: dict[str, Any], commit_msg: str) -> str | None:
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi

    api = HfApi(token=_hf_token())
    sub = subdir.strip("/")
    prefix = f"{sub}/"
    files = sorted(f for f in api.list_repo_files(repo_id) if f.startswith(prefix) and "/samples/" not in f and not f.endswith("README.md"))
    if not files:
        return None
    ops: list[Any] = []
    for src in files:
        rel = src[len(prefix):]
        if not rel or rel == "eval_metrics.json":
            continue
        ops.append(CommitOperationCopy(src_path_in_repo=src, path_in_repo=rel))
    if "shobdo-v3-tts" in repo_id:
        samp_files = sorted(f for f in api.list_repo_files(repo_id) if f.startswith(f"{prefix}samples/"))
        for src in samp_files:
            rel = src[len(prefix):]
            ops.append(CommitOperationCopy(src_path_in_repo=src, path_in_repo=rel))

    src_metrics = _fetch_hf_json(repo_id, f"{prefix}eval_metrics.json")
    if src_metrics is not None:
        patched = dict(src_metrics)
        patched["hf_subdir"] = ""
        patched["promoted_from"] = sub
        patched.update(extra_meta)
        ops.append(
            CommitOperationAdd(
                path_in_repo="eval_metrics.json",
                path_or_fileobj=json.dumps(patched, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            )
        )
    if not ops:
        return None
    ci = api.create_commit(repo_id=repo_id, operations=ops, commit_message=commit_msg)
    return str(getattr(ci, "commit_url", "") or getattr(ci, "oid", ""))


def _doc_composite_score(metrics: dict[str, Any]) -> float:
    ht = float((metrics.get("bn_htrd_real_test") or {}).get("cer_pct", 100.0))
    pt = float((metrics.get("porcha_table_test") or {}).get("cell_f1", 0.0))
    rx = metrics.get("bd_prescription_test") or {}
    rx_b = float(rx.get("brand_f1", 0.0))
    rx_d = float(rx.get("dosage_f1", 0.0))
    rx_j = float(rx.get("json_valid_pct", 0.0)) / 100.0
    ht_acc = max(0.0, min(1.0, (100.0 - ht) / 100.0))
    return round(0.25 * ht_acc + 0.30 * pt + 0.20 * rx_b + 0.15 * rx_d + 0.10 * rx_j, 4)


def score_asr_composite(metrics_data: dict[str, Any] | None, *, mobile: bool = False) -> tuple[float | None, dict[str, Any] | None]:
    """Compute weighted ASR composite WER (lower is better) across step > 0 evaluations."""
    if not isinstance(metrics_data, dict):
        return None, None
    best_score: float | None = None
    best_ent: dict[str, Any] | None = None
    entries = list(metrics_data.get("history") or [])
    if not entries and isinstance(metrics_data.get("latest"), dict):
        entries = [metrics_data["latest"]]
    for ent in entries:
        if not isinstance(ent, dict) or int(ent.get("step") or 0) <= 0:
            continue
        m = ent.get("metrics") or {}
        fl = (m.get("fleurs_bn_test") or {}).get("wer_pct")
        sb = (m.get("subakko_bd_test") or {}).get("wer_pct")
        ns = (m.get("subakko_noisy_5db") or {}).get("wer_pct")
        b10 = (m.get("ben10_dialect_test") or {}).get("wer_pct")
        if not isinstance(fl, (int, float)) or not isinstance(sb, (int, float)):
            continue
        if mobile:
            sc = 0.50 * float(fl) + 0.50 * float(sb)
        elif isinstance(ns, (int, float)) and isinstance(b10, (int, float)):
            sc = 0.35 * float(fl) + 0.35 * float(sb) + 0.15 * float(ns) + 0.15 * float(b10)
        else:
            sc = 0.50 * float(fl) + 0.50 * float(sb)
        if best_score is None or sc < best_score:
            best_score = round(sc, 3)
            best_ent = ent
    return best_score, best_ent


def score_doc_composite(metrics_data: dict[str, Any] | None) -> tuple[float | None, dict[str, Any] | None, bool]:
    """Compute Doc composite score (higher is better) and guardrail pass status."""
    if not isinstance(metrics_data, dict):
        return None, None, False
    best_score: float | None = None
    best_ent: dict[str, Any] | None = None
    best_guard = False
    entries = list(metrics_data.get("history") or [])
    if not entries and isinstance(metrics_data.get("latest"), dict):
        entries = [metrics_data["latest"]]
    for ent in entries:
        if not isinstance(ent, dict) or int(ent.get("step") or 0) <= 0:
            continue
        m = ent.get("metrics") or {}
        sc = _doc_composite_score(m)
        rx_b = float((m.get("bd_prescription_test") or {}).get("brand_f1", 0.0))
        po_cer = float((m.get("porcha_table_test") or {}).get("cer_pct", 100.0))
        guard = (rx_b >= 0.90) and (po_cer <= 5.0)
        if best_score is None or (guard and not best_guard) or (guard == best_guard and sc > best_score):
            best_score = sc
            best_ent = ent
            best_guard = guard
    return best_score, best_ent, best_guard


def score_tts_composite(metrics_data: dict[str, Any] | None) -> tuple[float | None, dict[str, Any] | None]:
    """Compute TTS mean round-trip CER (lower is better) across trained epochs."""
    if not isinstance(metrics_data, dict):
        return None, None
    best_score: float | None = None
    best_ent: dict[str, Any] | None = None
    entries = list(metrics_data.get("history") or [])
    if not entries and isinstance(metrics_data.get("latest"), dict):
        entries = [metrics_data["latest"]]
    for ent in entries:
        if not isinstance(ent, dict):
            continue
        ep = ent.get("epoch")
        if isinstance(ep, (int, float)) and float(ep) <= 0.0 and not ent.get("sample_tag"):
            continue
        m = ent.get("metrics") or {}
        w_cer = m.get("roundtrip_cer_pct")
        s_cer = m.get("shobdo_asr_cer_pct")
        if not isinstance(w_cer, (int, float)):
            continue
        sc = (0.50 * float(w_cer) + 0.50 * float(s_cer)) if isinstance(s_cer, (int, float)) else float(w_cer)
        if best_score is None or sc < best_score:
            best_score = round(sc, 3)
            best_ent = ent
    return best_score, best_ent


def _crash_outcome(
    primary_metric: str,
    rc: int,
    *,
    primary_val: str = "n/a",
    step_or_epoch: str | None = None,
    secondary_summary: str | None = None,
) -> dict[str, Any]:
    return {
        "status": "CRASH",
        "primary_metric": primary_metric,
        "primary_val": primary_val,
        "step_or_epoch": step_or_epoch if step_or_epoch is not None else f"rc={rc}",
        "secondary_summary": secondary_summary if secondary_summary is not None else f"rc={rc}",
        "score": None,
        "promote": False,
        "fleurs_wer": None,
    }


def _is_export_spec(spec: dict[str, Any]) -> bool:
    return bool(
        spec.get("is_export")
        or str(spec.get("exp_id") or "").startswith("V3-EXP-")
        or str(spec.get("script") or "").endswith("export_asr_mobile.py")
    )


def evaluate_experiment_outcome(
    exp: dict[str, Any],
    exp_data: dict[str, Any] | None,
    root_data: dict[str, Any] | None,
    prev_track_best: float | None,
    *,
    rc: int,
) -> dict[str, Any]:
    """Decide KEEP / DISCARD / CRASH and return TSV fields + promote/export hints."""
    track = str(exp["track"])
    subdir = str(exp.get("hf_subdir") or "").strip("/")
    is_challenger = bool(subdir)

    if _is_export_spec(exp):
        if rc == 0 and isinstance(exp_data, dict):
            art_n = len(exp_data.get("artifacts") or exp_data.get("exports") or [])
            return {
                "status": "KEEP",
                "primary_metric": "export_artifacts",
                "primary_val": str(art_n),
                "step_or_epoch": "export",
                "secondary_summary": f"verified_bn={exp_data.get('verified_bangla', True)};repo={exp['hf_repo']}",
                "score": float(art_n),
                "promote": False,
                "fleurs_wer": None,
            }
        return _crash_outcome("export_artifacts", rc, primary_val="0", step_or_epoch="export")

    if track == "asr_corpus":
        utts = int(exp_data.get("total_utts") or 0) if isinstance(exp_data, dict) else 0
        if rc == 0 and isinstance(exp_data, dict) and utts > 0:
            return {
                "status": "KEEP",
                "primary_metric": "total_utts",
                "primary_val": str(utts),
                "step_or_epoch": "pack",
                "secondary_summary": f"hours={exp_data.get('total_hours')};shards={exp_data.get('shard_count')}",
                "score": float(utts),
                "promote": False,
                "fleurs_wer": None,
            }
        return _crash_outcome("total_utts", rc, primary_val="0")

    if track == "asr_kenlm":
        if rc == 0 and isinstance(exp_data, dict):
            ppl = float(exp_data.get("perplexity") or 0.0)
            return {
                "status": "KEEP",
                "primary_metric": "perplexity",
                "primary_val": f"{ppl:.2f}",
                "step_or_epoch": "kenlm",
                "secondary_summary": f"lines={exp_data.get('lines_used')};order={exp_data.get('order', 5)}",
                "score": ppl,
                "promote": False,
                "fleurs_wer": None,
            }
        return _crash_outcome("perplexity", rc)

    if track == "asr_pseudo":
        kept = int(exp_data.get("kept_clips") or 0) if isinstance(exp_data, dict) else 0
        if rc == 0 and isinstance(exp_data, dict) and kept > 0:
            return {
                "status": "KEEP",
                "primary_metric": "kept_clips",
                "primary_val": str(kept),
                "step_or_epoch": "pseudo",
                "secondary_summary": f"seen={exp_data.get('seen_clips')};agree_pct={exp_data.get('agreement_rate_pct')}",
                "score": float(kept),
                "promote": False,
                "fleurs_wer": None,
            }
        return _crash_outcome("kept_clips", rc, primary_val="0")

    if track == "asr_sota_bench":
        if rc == 0 and isinstance(exp_data, dict):
            asr_map = exp_data.get("asr") or {}
            ok_n = sum(1 for v in asr_map.values() if isinstance(v, dict) and v.get("status") != "error")
            details = []
            for model_name, m_val in asr_map.items():
                if not isinstance(m_val, dict) or m_val.get("status") == "error":
                    continue
                mob = m_val.get("mobile_composite_wer_pct")
                flag = m_val.get("flagship_composite_wer_pct")
                m4 = m_val.get("mean4_wer_pct")
                if mob is not None or flag is not None:
                    details.append(f"{model_name}:mobile={mob},flagship={flag},mean4={m4}")
            sec = f"asr_ok={ok_n};total={len(asr_map)}" + (";" + ";".join(details) if details else "")
            return {
                "status": "KEEP",
                "primary_metric": "sota_models_ok",
                "primary_val": str(ok_n),
                "step_or_epoch": "bench",
                "secondary_summary": sec,
                "score": float(ok_n),
                "promote": False,
                "fleurs_wer": None,
            }
        return _crash_outcome("sota_models_ok", rc, primary_val="0")

    if track == "asr_rescore":
        if rc == 0 and isinstance(exp_data, dict):
            raw_comp = exp_data.get("composite_wer_pct")
            if not (isinstance(raw_comp, (int, float)) and not isinstance(raw_comp, bool) and math.isfinite(float(raw_comp))):
                raw_comp = exp_data.get("best_composite_wer_pct")
            sc: float | None = None
            if isinstance(raw_comp, (int, float)) and not isinstance(raw_comp, bool) and math.isfinite(float(raw_comp)):
                sc = round(float(raw_comp), 3)
            ent_metrics: dict[str, Any] = {}
            if isinstance(exp_data.get("splits"), dict):
                ent_metrics = exp_data["splits"]
            elif isinstance(exp_data.get("latest"), dict):
                ent_metrics = exp_data["latest"].get("metrics") or {}
            if sc is None:
                sc_fb, ent_fb = score_asr_composite(exp_data, mobile=False)
                sc = sc_fb
                if isinstance(ent_fb, dict):
                    ent_metrics = ent_fb.get("metrics") or ent_metrics
            if sc is not None and math.isfinite(sc):
                fl = (ent_metrics.get("fleurs_bn_test") or {}).get("wer_pct")
                sb = (ent_metrics.get("subakko_bd_test") or {}).get("wer_pct")
                ns = (ent_metrics.get("subakko_noisy_5db") or {}).get("wer_pct")
                b10 = (ent_metrics.get("ben10_dialect_test") or {}).get("wer_pct")
                return {
                    "status": "KEEP",
                    "primary_metric": "asr_composite_wer_pct",
                    "primary_val": f"{sc:.2f}",
                    "step_or_epoch": "rescore",
                    "secondary_summary": (
                        f"fleurs={fl};subak={sb};noisy={ns};ben10={b10};"
                        f"kenlm={exp_data.get('kenlm_active')};beam={exp_data.get('beam_size')}"
                    ),
                    "score": sc,
                    "promote": False,
                    "fleurs_wer": float(fl) if isinstance(fl, (int, float)) and not isinstance(fl, bool) else None,
                }
        return _crash_outcome("asr_composite_wer_pct", rc, secondary_summary="no_rescore_metrics")

    if track == "asr_ger":
        if rc == 0 and isinstance(exp_data, dict):
            ger_wer = exp_data.get("ger_composite_wer_pct")
            if not (isinstance(ger_wer, (int, float)) and not isinstance(ger_wer, bool) and math.isfinite(float(ger_wer))):
                ger_wer = exp_data.get("ger_wer_pct")
            red_pp = exp_data.get("ger_wer_reduction_pp")
            if isinstance(ger_wer, (int, float)) and not isinstance(ger_wer, bool) and math.isfinite(float(ger_wer)):
                sc_ger = round(float(ger_wer), 2)
                red_f = float(red_pp) if isinstance(red_pp, (int, float)) and not isinstance(red_pp, bool) and math.isfinite(float(red_pp)) else 0.0
                keep = (red_f > 0.0) or (prev_track_best is None) or (sc_ger < float(prev_track_best))
                return {
                    "status": "KEEP" if keep else "DISCARD",
                    "primary_metric": "ger_composite_wer_pct",
                    "primary_val": f"{sc_ger:.2f}",
                    "step_or_epoch": f"step_{exp_data.get('step', 0)}",
                    "secondary_summary": (
                        f"raw={exp_data.get('raw_wer_pct')};red_pp={red_f:.2f};"
                        f"accept={exp_data.get('guard_accept_rate')}"
                    ),
                    "score": sc_ger,
                    "promote": False,
                    "fleurs_wer": None,
                }
        return _crash_outcome("ger_composite_wer_pct", rc, secondary_summary="no_ger_metrics")

    if track in (
        "asr_flagship",
        "asr_dialects",
        "asr_medium",
        "asr_full",
        "asr_largev3",
        "asr_w2vbert",
        "asr_qwen3",
        "asr_soup",
        "asr_ensemble",
    ):
        sc, ent = score_asr_composite(exp_data, mobile=False)
        use_root_cmp = bool(
            is_challenger and track in ("asr_flagship", "asr_dialects", "asr_full", "asr_largev3", "asr_medium", "asr_soup")
        )
        root_sc, _ = score_asr_composite(root_data, mobile=False) if use_root_cmp else (prev_track_best, None)
        if sc is None or ent is None:
            return _crash_outcome("asr_composite_wer_pct", rc, secondary_summary="no_step_metrics")
        m = ent.get("metrics") or {}
        fl = (m.get("fleurs_bn_test") or {}).get("wer_pct")
        sb = (m.get("subakko_bd_test") or {}).get("wer_pct")
        ns = (m.get("subakko_noisy_5db") or {}).get("wer_pct")
        b10 = (m.get("ben10_dialect_test") or {}).get("wer_pct")
        cv = (m.get("commonvoice_bn_test") or {}).get("wer_pct")
        sec = f"fleurs={fl};subak={sb};noisy={ns};ben10={b10};cv={cv}"
        margin = 0.15 if is_challenger else 0.01
        improved = (root_sc is None) or (sc + margin < root_sc)
        if rc != 0 and not improved:
            return _crash_outcome(
                "asr_composite_wer_pct",
                rc,
                primary_val=f"{sc:.2f}",
                secondary_summary=sec,
            )
        return {
            "status": "KEEP" if improved else "DISCARD",
            "primary_metric": "asr_composite_wer_pct",
            "primary_val": f"{sc:.2f}",
            "step_or_epoch": f"step_{ent.get('step')}",
            "secondary_summary": sec,
            "score": sc,
            "promote": bool(improved and is_challenger and track in ("asr_flagship", "asr_dialects")),
            "fleurs_wer": float(fl) if isinstance(fl, (int, float)) else None,
        }

    if track == "asr_mobile":
        sc, ent = score_asr_composite(exp_data, mobile=True)
        if sc is None or ent is None:
            return _crash_outcome("mobile_composite_wer_pct", rc, secondary_summary="no_step_metrics")
        m = ent.get("metrics") or {}
        fl = (m.get("fleurs_bn_test") or {}).get("wer_pct")
        sb = (m.get("subakko_bd_test") or {}).get("wer_pct")
        ns = (m.get("subakko_noisy_5db") or {}).get("wer_pct")
        b10 = (m.get("ben10_dialect_test") or {}).get("wer_pct")
        sec = f"fleurs={fl};subak={sb};noisy={ns};ben10={b10}"
        improved = (prev_track_best is None) or (sc + 0.01 < prev_track_best)
        if rc != 0 and not improved:
            return _crash_outcome(
                "mobile_composite_wer_pct",
                rc,
                primary_val=f"{sc:.2f}",
                secondary_summary=sec,
            )
        return {
            "status": "KEEP" if improved else "DISCARD",
            "primary_metric": "mobile_composite_wer_pct",
            "primary_val": f"{sc:.2f}",
            "step_or_epoch": f"step_{ent.get('step')}",
            "secondary_summary": sec,
            "score": sc,
            "promote": bool(improved and is_challenger),
            "fleurs_wer": float(fl) if isinstance(fl, (int, float)) else None,
        }

    if track == "doc_v3":
        sc, ent, guard = score_doc_composite(exp_data)
        root_sc, _, _ = score_doc_composite(root_data) if is_challenger else (prev_track_best, None, True)
        if sc is None or ent is None:
            return {
                "status": "CRASH",
                "primary_metric": "doc_composite_score",
                "primary_val": "n/a",
                "step_or_epoch": f"rc={rc}",
                "secondary_summary": "no_step_metrics",
                "score": None,
                "promote": False,
                "fleurs_wer": None,
            }
        m = ent.get("metrics") or {}
        ht = (m.get("bn_htrd_real_test") or {}).get("cer_pct")
        po = m.get("porcha_table_test") or {}
        rx = m.get("bd_prescription_test") or {}
        sec = f"htrd_cer={ht};porcha_cer={po.get('cer_pct')};porcha_f1={po.get('cell_f1')};rx_brand={rx.get('brand_f1')};rx_dos={rx.get('dosage_f1')}"
        improved = guard and ((root_sc is None) or (sc > root_sc + 0.0001))
        if rc != 0 and not improved:
            return _crash_outcome(
                "doc_composite_score",
                rc,
                primary_val=f"{sc:.4f}",
                secondary_summary=sec,
            )
        return {
            "status": "KEEP" if improved else "DISCARD",
            "primary_metric": "doc_composite_score",
            "primary_val": f"{sc:.4f}",
            "step_or_epoch": f"step_{ent.get('step')}",
            "secondary_summary": sec,
            "score": sc,
            "promote": bool(improved and is_challenger),
            "fleurs_wer": None,
        }

    if track == "tts":
        sc, ent = score_tts_composite(exp_data)
        root_sc, root_ent = score_tts_composite(root_data) if is_challenger else (prev_track_best, None)
        if sc is None or ent is None:
            return {
                "status": "CRASH",
                "primary_metric": "tts_mean_cer_pct",
                "primary_val": "n/a",
                "step_or_epoch": f"rc={rc}",
                "secondary_summary": "no_epoch_metrics",
                "score": None,
                "promote": False,
                "fleurs_wer": None,
            }
        m = ent.get("metrics") or {}
        wc = m.get("roundtrip_cer_pct")
        scer = m.get("shobdo_asr_cer_pct")
        rwc = ((root_ent or {}).get("metrics") or {}).get("roundtrip_cer_pct") if root_ent else None
        improved = (root_sc is None) or (sc + 0.15 < root_sc) or (isinstance(rwc, (int, float)) and isinstance(wc, (int, float)) and float(wc) + 0.5 < float(rwc))
        if rc != 0 and not improved:
            return _crash_outcome(
                "tts_mean_cer_pct",
                rc,
                primary_val=f"{sc:.2f}",
                secondary_summary=f"whisper_cer={wc};whisper_wer={m.get('roundtrip_wer_pct')};shobdo_cer={scer};shobdo_wer={m.get('shobdo_asr_wer_pct')}",
            )
        tag = str(ent.get("sample_tag") or f"ep_{ent.get('epoch')}")
        return {
            "status": "KEEP" if improved else "DISCARD",
            "primary_metric": "tts_mean_cer_pct",
            "primary_val": f"{sc:.2f}",
            "step_or_epoch": tag,
            "secondary_summary": f"whisper_cer={wc};whisper_wer={m.get('roundtrip_wer_pct')};shobdo_cer={scer};shobdo_wer={m.get('shobdo_asr_wer_pct')}",
            "score": sc,
            "promote": bool(improved and is_challenger),
            "fleurs_wer": None,
        }

    return {
        "status": "DISCARD",
        "primary_metric": "unknown",
        "primary_val": "0",
        "step_or_epoch": "-",
        "secondary_summary": f"rc={rc}",
        "score": None,
        "promote": False,
        "fleurs_wer": None,
    }


def _build_research_queue() -> list[dict[str, Any]]:
    """100% WER-focused Bangla ASR tournament queue across full FT, Large-v3, Medium, Mobile, Dialect, and Root."""
    return [
        {
            "exp_id": "V3-ASR-FULL-01",
            "track": "asr_full",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-asr-full",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_turbo_full",
            "local_dir": "results/v3/asr_v5_turbo_full",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.5,
            "hypothesis": "Full FT Whisper-large-v3-turbo with telecom+Banglish+CV25k, speed perturb, beam=2, and outlier filter",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v5_turbo_full",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--full-finetune",
                "--max-steps", "4000",
                "--max-minutes", "190",
                "--eval-every", "200",
                "--lr", "2.0e-5",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "25000",
                "--max-telecom", "12000",
                "--max-banglish", "5500",
                "--speed-perturb-prob", "0.25",
                "--label-smoothing", "0.05",
                "--eval-beams", "2",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.25",
            ],
        },
        {
            "exp_id": "V3-ASR-LV3-01",
            "track": "asr_largev3",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-asr-lv3",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_largev3_emb",
            "local_dir": "results/v3/asr_v5_largev3_emb",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.5,
            "hypothesis": "Whisper-large-v3 (1.55B) LoRA r=64 + trainable embed_tokens/proj_out on expanded Bangla+telecom+Banglish corpus",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v5_largev3_emb",
                "--base-model", "openai/whisper-large-v3",
                "--lora-r", "64",
                "--lora-train-embeddings",
                "--max-steps", "3000",
                "--max-minutes", "190",
                "--eval-every", "200",
                "--lr", "1.0e-4",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "25000",
                "--max-telecom", "12000",
                "--max-banglish", "5500",
                "--speed-perturb-prob", "0.25",
                "--label-smoothing", "0.05",
                "--eval-beams", "2",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.25",
            ],
        },
        {
            "exp_id": "V3-ASR-MED-01",
            "track": "asr_medium",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-asr-med",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_medium_full",
            "local_dir": "results/v3/asr_v5_medium_full",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.5,
            "hypothesis": "Whisper-medium (769M) full FT to step 5000 with expanded corpus, speed perturb, and beam=2",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v5_medium_full",
                "--base-model", "openai/whisper-medium",
                "--full-finetune",
                "--max-steps", "5000",
                "--max-minutes", "190",
                "--eval-every", "250",
                "--lr", "2.5e-5",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "25000",
                "--max-telecom", "12000",
                "--max-banglish", "5500",
                "--speed-perturb-prob", "0.25",
                "--label-smoothing", "0.04",
                "--eval-beams", "2",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.25",
            ],
        },
        {
            "exp_id": "V3-MOB-V5-01",
            "track": "asr_mobile",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-asr-mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_mobile",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.5,
            "hypothesis": "Whisper-small full FT push to step 8000 with telecom+Banglish+CV25k, speed perturb, and beam=2",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--max-steps", "8000",
                "--max-minutes", "190",
                "--eval-every", "250",
                "--lr", "2.0e-5",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "25000",
                "--max-telecom", "12000",
                "--max-banglish", "5500",
                "--speed-perturb-prob", "0.25",
                "--specaug-prob", "0.55",
                "--label-smoothing", "0.03",
                "--eval-beams", "2",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.22",
                "--skip-initial-eval",
            ],
        },
        {
            "exp_id": "V3-ASR-DIAL-V5",
            "track": "asr_dialects",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-asr-dial",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_dialect_telecom",
            "local_dir": "results/v3/asr_v5_dialect_telecom",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.5,
            "hypothesis": "Dialect+telecom warm-start challenger (ben10=0.32, telecom=0.18, banglish=0.10, speed=0.30, beam=2)",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v5_dialect_telecom",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--warm-start-root",
                "--lora-train-embeddings",
                "--source-weights", "ben10=0.32,subakko=0.25,telecom=0.18,banglish=0.10,common_voice=0.10,fleurs_train=0.05",
                "--specaug-prob", "0.65",
                "--noise-prob", "0.30",
                "--speed-perturb-prob", "0.30",
                "--label-smoothing", "0.05",
                "--eval-beams", "2",
                "--max-steps", "4000",
                "--max-minutes", "190",
                "--eval-every", "200",
                "--lr", "8.0e-5",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "25000",
                "--max-telecom", "12000",
                "--max-banglish", "5500",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
            ],
        },
        {
            "exp_id": "V3-ASR-ROOT-V5",
            "track": "asr_flagship",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-asr",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.5,
            "hypothesis": "Continue Whisper-large-v3-turbo flagship LoRA root to step 7000 on expanded corpus with beam=2",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--max-steps", "7000",
                "--max-minutes", "190",
                "--eval-every", "200",
                "--lr", "5.0e-5",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "25000",
                "--max-telecom", "12000",
                "--max-banglish", "5500",
                "--speed-perturb-prob", "0.25",
                "--label-smoothing", "0.03",
                "--eval-beams", "2",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.20",
                "--skip-initial-eval",
            ],
        },
    ]


def _set_cli_arg(args: list[str], flag: str, val: str) -> list[str]:
    out = list(args)
    for idx, tok in enumerate(out):
        if tok == flag and idx + 1 < len(out):
            out[idx + 1] = val
            return out
    out.extend([flag, val])
    return out


def _build_continuous_asr_round(cont_round: int, *, corpus_ready: bool = True) -> list[dict[str, Any]]:
    """Build dynamically scaled continuous ASR convergence round with gentle LR decay."""
    r = max(1, int(cont_round))
    by_id = {spec["exp_id"]: spec for spec in _build_research_queue()}
    plan = (
        ("V3-ASR-ROOT-V5", f"V3-ASR-C{r}", 7000 + r * 3000, 5.0e-5, "flagship root"),
        ("V3-MOB-V5-01", f"V3-MOB-C{r}", 8000 + r * 3000, 2.0e-5, "mobile"),
        ("V3-ASR-FULL-01", f"V3-ASR-FULL-C{r}", 4000 + r * 2500, 2.0e-5, "turbo full FT"),
        ("V3-ASR-MED-01", f"V3-ASR-MED-C{r}", 5000 + r * 2500, 2.5e-5, "medium full FT"),
        ("V3-ASR-LV3-01", f"V3-ASR-LV3-C{r}", 3000 + r * 2000, 1.0e-4, "large-v3 LoRA+emb"),
    )
    jobs: list[dict[str, Any]] = []
    for base_id, new_id, steps, base_lr, desc in plan:
        base_spec = dict(by_id[base_id])
        lr = max(5e-6, base_lr * (0.75 ** r))
        args = _set_cli_arg(list(base_spec["args"]), "--max-steps", str(steps))
        args = _set_cli_arg(args, "--lr", f"{lr:.2e}")
        if corpus_ready:
            args = _set_cli_arg(args, "--corpus-repo", "muhib-karim/shobdo-v3-asr-corpus")
            args = _set_cli_arg(args, "--ema-decay", "0.999")
            args = _set_cli_arg(args, "--chunk-eval-sec", "29.0")
        base_spec["exp_id"] = new_id
        base_spec["args"] = args
        base_spec["hypothesis"] = f"Continuous ASR {desc} convergence round {r} (steps={steps}, lr={lr:.2e})"
        jobs.append(base_spec)
    return jobs


def _make_export_job(kind: str) -> dict[str, Any]:
    if kind == "mobile":
        return {
            "exp_id": "V3-EXP-MOB",
            "track": "asr_mobile",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-exp-mob",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_export_mobile",
            "script": "scripts/v3/export_asr_mobile.py",
            "tiers": "CPU-HM,CPU",
            "keep_warm": False,
            "max_hours": 1.5,
            "is_export": True,
            "hypothesis": "Export Whisper-small full FT to verified GGUF (q4_k/q5_0/q8_0), CTranslate2 INT8, and ONNX INT8",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--base-model", "openai/whisper-small",
                "--mode", "full",
                "--quant-types", "q4_k,q5_0,q8_0",
            ],
        }
    return {
        "exp_id": "V3-EXP-FLAG",
        "track": "asr_flagship",
        "preferred_account": "muhib",
        "session_prefix": "shobdo-v3-exp-flag",
        "hf_repo": "muhib-karim/shobdo-v3-asr",
        "hf_subdir": "",
        "local_dir": "results/v3/asr_export_flagship",
        "script": "scripts/v3/export_asr_mobile.py",
        "tiers": "CPU-HM,CPU",
        "keep_warm": False,
        "max_hours": 1.5,
        "is_export": True,
        "hypothesis": "Merge LoRA and export Whisper-large-v3-turbo to verified GGUF (q4_k/q5_0/q8_0) + CT2 INT8",
        "args": [
            "--hf-repo", "muhib-karim/shobdo-v3-asr",
            "--base-model", "openai/whisper-large-v3-turbo",
            "--mode", "lora",
            "--quant-types", "q4_k,q5_0,q8_0",
            "--upload-merged",
        ],
    }


def _adopt_mapping() -> dict[tuple[str, str], dict[str, Any]]:
    return {
        ("muhib", "shobdo-v3-asr"): {
            "exp_id": "V3-ASR-001B",
            "track": "asr_flagship",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr",
            "script": "scripts/v3/train_asr_v3.py",
            "hypothesis": "Adopted Whisper-large-v3-turbo flagship LoRA root run",
        },
        ("karim", "shobdo-v3-asr-mobile"): {
            "exp_id": "V3-MOB-002",
            "track": "asr_mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_mobile",
            "script": "scripts/v3/train_asr_v3.py",
            "hypothesis": "Adopted Whisper-small full FT offline mobile dictation run",
        },
        ("muhib", "shobdo-v3-doc"): {
            "exp_id": "V3-DOC-003",
            "track": "doc_v3",
            "hf_repo": "muhib-karim/shobdo-v3-doc",
            "hf_subdir": "",
            "local_dir": "results/v3/doc",
            "script": "scripts/v3/train_doc_v3.py",
            "hypothesis": "Adopted active Qwen3-VL-4B Doc-VLM root run",
        },
        ("karim", "shobdo-v3-doc-htrd"): {
            "exp_id": "V3-DOC-002",
            "track": "doc_v3",
            "hf_repo": "muhib-karim/shobdo-v3-doc",
            "hf_subdir": "challengers/doc_v4_htrd_hires",
            "local_dir": "results/v3/doc_v4_htrd",
            "script": "scripts/v3/train_doc_v3.py",
            "hypothesis": "Adopted active Doc-VLM HTRd high-res challenger",
        },
        ("karim", "shobdo-v3-tts"): {
            "exp_id": "V3-TTS-002",
            "track": "tts",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v4_polish",
            "local_dir": "results/v3/tts_v4_polish",
            "script": "scripts/v3/train_tts_v3.py",
            "hypothesis": "Adopted TTS low-LR polish challenger",
        },
        ("muhib", "shobdo-v3-tts-scale"): {
            "exp_id": "V3-TTS-002B",
            "track": "tts",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v4_scale",
            "local_dir": "results/v3/tts_v4_scale",
            "script": "scripts/v3/train_tts_v3.py",
            "hypothesis": "Adopted TTS 10.5k-utterance scale challenger",
        },
        ("karim", "shobdo-v3-tts-17b"): {
            "exp_id": "V3-TTS-003",
            "track": "tts",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v4_17b",
            "local_dir": "results/v3/tts_v4_17b",
            "script": "scripts/v3/train_tts_v3.py",
            "hypothesis": "Adopted active Qwen3-TTS-12Hz-1.7B-Base challenger",
        },
        ("muhib", "shobdo-v3-asr-dial"): {
            "exp_id": "V3-ASR-003",
            "track": "asr_dialects",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v4_dialect",
            "local_dir": "results/v3/asr_v4_dialect",
            "script": "scripts/v3/train_asr_v3.py",
            "hypothesis": "Adopted active ASR dialect+noise challenger",
        },
        ("muhib", "shobdo-v3-asr-r64"): {
            "exp_id": "V3-ASR-004",
            "track": "asr_dialects",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v4_r64",
            "local_dir": "results/v3/asr_v4_r64",
            "script": "scripts/v3/train_asr_v3.py",
            "hypothesis": "Adopted active ASR LoRA r=64 challenger",
        },
        ("muhib", "shobdo-v3-asr-full"): {
            "exp_id": "V3-ASR-FULL-01",
            "track": "asr_full",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_turbo_full",
            "local_dir": "results/v3/asr_v5_turbo_full",
            "script": "scripts/v3/train_asr_v3.py",
            "hypothesis": "Adopted active Whisper-large-v3-turbo full FT challenger",
        },
        ("karim", "shobdo-v3-asr-lv3"): {
            "exp_id": "V3-ASR-LV3-01",
            "track": "asr_largev3",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_largev3_emb",
            "local_dir": "results/v3/asr_v5_largev3_emb",
            "script": "scripts/v3/train_asr_v3.py",
            "hypothesis": "Adopted active Whisper-large-v3 LoRA+embeddings challenger",
        },
        ("muhib", "shobdo-v3-asr-med"): {
            "exp_id": "V3-ASR-MED-01",
            "track": "asr_medium",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v5_medium_full",
            "local_dir": "results/v3/asr_v5_medium_full",
            "script": "scripts/v3/train_asr_v3.py",
            "hypothesis": "Adopted active Whisper-medium full FT challenger",
        },
        ("karim", "shobdo-v3-exp-mob"): {
            "exp_id": "V3-EXP-MOB",
            "track": "asr_mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_export_mobile",
            "script": "scripts/v3/export_asr_mobile.py",
            "is_export": True,
            "hypothesis": "Adopted active mobile GGUF/CT2/ONNX export job",
        },
        ("muhib", "shobdo-v3-exp-flag"): {
            "exp_id": "V3-EXP-FLAG",
            "track": "asr_flagship",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_export_flagship",
            "script": "scripts/v3/export_asr_mobile.py",
            "is_export": True,
            "hypothesis": "Adopted active flagship GGUF/CT2 export job",
        },
        ("muhib", "shobdo-v3-pack"): {
            "exp_id": "V3-CORPUS-PACK",
            "track": "asr_corpus",
            "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_corpus",
            "script": "scripts/v3/pack_asr_corpus_v3.py",
            "hypothesis": "Adopted active clean-room Parquet corpus pack job",
        },
        ("karim", "shobdo-v3-kenlm"): {
            "exp_id": "V3-KENLM-5G",
            "track": "asr_kenlm",
            "hf_repo": "muhib-karim/shobdo-v3-rescorer",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_kenlm",
            "script": "scripts/v3/build_bangla_kenlm_v3.py",
            "hypothesis": "Adopted active 5-gram Bengali KenLM build job",
        },
        ("karim", "shobdo-v3-w2vbert"): {
            "exp_id": "V3-W2VBERT-01",
            "track": "asr_w2vbert",
            "hf_repo": "muhib-karim/shobdo-v3-asr-ctc",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_w2vbert",
            "script": "scripts/v3/train_w2vbert_ctc_v3.py",
            "hypothesis": "Adopted active W2V-BERT 2.0 CTC + KenLM job",
        },
        ("muhib", "shobdo-v3-qwen06b"): {
            "exp_id": "V3-QWEN3-ASR-06B-01",
            "track": "asr_qwen3",
            "hf_repo": "muhib-karim/shobdo-v3-asr-qwen",
            "hf_subdir": "challengers/qwen3_06b",
            "local_dir": "results/v3/asr_qwen06b",
            "script": "scripts/v3/train_qwen3_asr_v3.py",
            "hypothesis": "Adopted active Qwen3-ASR-0.6B LoRA job",
        },
        ("karim", "shobdo-v3-qwen17b"): {
            "exp_id": "V3-QWEN3-ASR-17B-01",
            "track": "asr_qwen3",
            "hf_repo": "muhib-karim/shobdo-v3-asr-qwen",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_qwen17b",
            "script": "scripts/v3/train_qwen3_asr_v3.py",
            "hypothesis": "Adopted active Qwen3-ASR-1.7B LoRA job",
        },
        ("muhib", "shobdo-v3-soup"): {
            "exp_id": "V3-SOUP-01",
            "track": "asr_soup",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v6_soup",
            "local_dir": "results/v3/asr_v6_soup",
            "script": "scripts/v3/model_soup_v3.py",
            "hypothesis": "Adopted active Greedy Model Soup job",
        },
        ("karim", "shobdo-v3-pseudo"): {
            "exp_id": "V3-PSEUDO-01",
            "track": "asr_pseudo",
            "hf_repo": "muhib-karim/shobdo-v3-asr-corpus",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_pseudo",
            "script": "scripts/v3/model_soup_v3.py",
            "hypothesis": "Adopted active consensus pseudo-labeling job",
        },
        ("muhib", "shobdo-v3-ens"): {
            "exp_id": "V3-ENS-EVAL-01",
            "track": "asr_ensemble",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_ensemble",
            "script": "scripts/v3/model_soup_v3.py",
            "hypothesis": "Adopted active multi-arch ROVER ensemble eval job",
        },
        ("karim", "shobdo-v3-sota"): {
            "exp_id": "V3-SOTA-BENCH-01",
            "track": "asr_sota_bench",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/sota_baselines",
            "script": "scripts/v3/bench_v3_baselines.py",
            "hypothesis": "Adopted active external SOTA head-to-head benchmark job",
        },
    }


_DEDICATED_ARTIFACT_TRACKS = frozenset({"asr_rescore", "asr_ensemble", "asr_sota_bench", "asr_ger"})


def _repo_target_key(job: dict[str, Any]) -> tuple[str, str]:
    track = str(job.get("track") or "")
    subdir = str(job.get("hf_subdir") or "").strip("/")
    if track in _DEDICATED_ARTIFACT_TRACKS and not subdir:
        return (str(job["hf_repo"]), f"__track__:{track}")
    return (str(job["hf_repo"]), subdir)


def _is_alloc_failure(rc: int, log_tail: str, exp_data: dict[str, Any] | None = None) -> bool:
    """Return True when a launcher exited before starting remote work due to Colab capacity/quota limits."""
    if rc == 0 or exp_data is not None or "DETACHED_STARTED" in log_tail:
        return False
    markers = (
        "Allocation refused",
        "All requested tiers failed",
        "precondition failed",
        "TooManySessions",
        "Refusing launch:",
        "TimeoutExpired",
        "timed out after",
    )
    return any(m in log_tail for m in markers)


def _is_transient_hf_crash(rc: int, log_tail: str) -> bool:
    """Return True when a remote script exited non-zero due to transient HF Hub rate-limits or network errors."""
    if rc in (0, 124, 137) or not log_tail:
        return False
    markers = (
        "429 Client Error",
        "Too Many Requests",
        "LocalEntryNotFoundError",
        "ReadTimeoutError",
        "ConnectionResetError",
    )
    return any(m in log_tail for m in markers)


def _is_high_tier_gpu(gpu_label: str) -> bool:
    u = str(gpu_label or "").strip().upper().replace("-", "").replace("_", "")
    if not u:
        return False
    if any(bad in u for bad in ("T4", "CPU", "TPU", "V5E1", "V6E1", "PROVISIONING", "WARM", "COLAB")):
        return False
    return any(tok in u for tok in ("H100", "A100", "G4", "L4"))


def _is_tpu_label(hw_label: str) -> bool:
    u = str(hw_label or "").strip().upper().replace("-", "").replace("_", "")
    return any(tok in u for tok in ("TPU", "V5E1", "V6E1"))


def _detect_hw_from_log(log_path: Path) -> str | None:
    """Detect GPU/CPU/TPU label from both header and tail of a launcher log."""
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            head = fh.read(8192)
            tail = b""
            if size > 8192:
                fh.seek(max(0, size - 8192))
                tail = fh.read(8192)
        snippet = (head + b"\n" + tail).decode("utf-8", errors="replace")
    except Exception:
        return None
    m_gpu = re.findall(r"\[v3-launch\]\s*GPU:\s*([^,\n]+)", snippet)
    if m_gpu:
        return m_gpu[-1].strip()
    if re.search(r"\[v3-launch\]\s*CPU:", snippet):
        return "CPU"
    m_tpu = re.search(r"\[v3-launch\]\s*TPU:\s*([^|\n]+)", snippet)
    if m_tpu:
        t_low = m_tpu.group(1).strip().lower()
        if "v6e" in t_low:
            return "V6E1"
        if "v5e" in t_low:
            return "V5E1"
        return "TPU"
    return None


def _prefers_cpu_tier(spec: dict[str, Any]) -> bool:
    if str(spec.get("track") or "") in ("asr_corpus", "asr_kenlm", "asr_rescore"):
        return True
    tiers = [t.strip().upper() for t in str(spec.get("tiers") or "").split(",") if t.strip()]
    return "CPU" in tiers or "CPU-HM" in tiers


def _prefers_tpu_tier(spec: dict[str, Any]) -> bool:
    if _prefers_cpu_tier(spec):
        return False
    if os.environ.get("SHOBDO_DISABLE_TPU", "").strip().lower() in ("1", "true", "yes"):
        return False
    tiers = [t.strip().upper() for t in str(spec.get("tiers") or "").split(",") if t.strip()]
    return any(t in ("V5E1", "V6E1", "TPU") for t in tiers)


def _is_tpu_capable_spec(spec: dict[str, Any]) -> bool:
    if _prefers_cpu_tier(spec):
        return False
    if os.environ.get("SHOBDO_DISABLE_TPU", "").strip().lower() in ("1", "true", "yes"):
        return False
    # TPU full-FT collapses on Whisper-large/medium (XLA bf16 eval); keep full-FT on CUDA/bf16 GPUs.
    if _is_full_finetune_spec(spec):
        return False
    script = str(spec.get("script") or "")
    return script.endswith(("train_asr_v3.py", "train_w2vbert_ctc_v3.py"))


def _choose_dispatch_lane(
    spec: dict[str, Any],
    acct: str,
    *,
    warm_sessions: dict[str, list[dict[str, Any]]],
    warm_tpu_sessions: dict[str, list[dict[str, Any]]],
    fresh_gpu_ok: bool,
    fresh_tpu_ok: bool,
) -> str:
    if _prefers_cpu_tier(spec):
        return "cpu"
    if _prefers_tpu_tier(spec):
        return "tpu"
    if _is_tpu_capable_spec(spec):
        if warm_tpu_sessions.get(acct):
            return "tpu"
        if not warm_sessions.get(acct) and not fresh_gpu_ok and fresh_tpu_ok:
            return "tpu"
    return "gpu"


def _needs_infra_requeue(
    *,
    corpus_ready: bool,
    kenlm_ready: bool,
    active_ids: set[str],
    queued_ids: set[str],
    infra_crash_retries: dict[str, int],
    max_retries: int = 3,
) -> bool:
    """Return True if a missing infra prerequisite is neither active nor queued and under its crash retry budget."""
    in_flight = active_ids | queued_ids
    if not corpus_ready and "V3-CORPUS-PACK" not in in_flight and infra_crash_retries.get("V3-CORPUS-PACK", 0) < max_retries:
        return True
    if not kenlm_ready and "V3-KENLM-5G" not in in_flight and infra_crash_retries.get("V3-KENLM-5G", 0) < max_retries:
        return True
    return False


def _is_full_finetune_spec(spec: dict[str, Any]) -> bool:
    return "--full-finetune" in [str(a).strip() for a in (spec.get("args") or ())]


def _is_small_full_finetune_spec(spec: dict[str, Any]) -> bool:
    """Whisper-small full-FT fits T4 fp32 (proven by the 16.98% mobile incumbent); larger full-FT needs bf16."""
    if not _is_full_finetune_spec(spec):
        return False
    args = [str(a).strip() for a in (spec.get("args") or ())]
    base = ""
    for i, tok in enumerate(args):
        if tok == "--base-model" and i + 1 < len(args):
            base = args[i + 1].lower()
            break
        if tok.startswith("--base-model="):
            base = tok.split("=", 1)[1].lower()
            break
    return "small" in base


def _effective_tiers(
    spec: dict[str, Any],
    account: str,
    dead_high_tiers_until: dict[str, float],
    now_mono: float,
) -> str:
    """Filter temporarily dead H100/A100/G4 tiers on 503 cooldown and block non-bf16 T4 for full-FT."""
    raw = str(spec.get("tiers") or "H100,G4,A100,L4,T4-HM,T4")
    tiers = [t.strip() for t in raw.split(",") if t.strip()]
    if now_mono < dead_high_tiers_until.get(account, 0.0):
        tiers = [t for t in tiers if t not in {"H100", "H100-HM", "A100", "A100-HM", "G4", "G4-HM"}]
    if _is_full_finetune_spec(spec) and not _is_small_full_finetune_spec(spec):
        tiers = [t for t in tiers if t.upper() not in {"T4", "T4-HM"}]
        return ",".join(tiers) if tiers else "L4"
    return ",".join(tiers) if tiers else "L4,T4-HM,T4"


def _handle_alloc_failure(
    spec: dict[str, Any],
    account: str,
    queue: list[dict[str, Any]],
    backoff_until: dict[str, float],
    dead_high_tiers_until: dict[str, float],
    log_tail: str,
    now_mono: float,
    *,
    max_retries: int | None = 6,
    has_active_gpu: bool = False,
) -> bool:
    """Re-queue an allocation-refused job on the sibling account without writing a bogus CRASH row."""
    retries = int(spec.get("_alloc_retries", 0)) + 1
    is_503 = any(
        tok in log_tail
        for tok in ("503", "502", "504", "Service Unavailable", "Internal Server Error")
    )
    backoff_mult = min(10, retries + 1) if (has_active_gpu and not is_503) else min(3, retries)
    backoff_until[account] = now_mono + ALLOC_BACKOFF_S * backoff_mult
    if is_503:
        dead_high_tiers_until[account] = now_mono + DEAD_TIER_TTL_S
    if max_retries is None or retries <= max_retries:
        retry_spec = dict(spec)
        retry_spec["_alloc_retries"] = retries
        retry_spec["preferred_account"] = "karim" if account == "muhib" else "muhib"
        queue.append(retry_spec)
        return True
    return False


def _pop_warm_session(warm_sessions: dict[str, list[dict[str, Any]]], account: str) -> dict[str, Any] | None:
    entries = warm_sessions.get(account)
    if not entries:
        return None
    return entries.pop()


def _cleanup_warm_sessions(
    warm_sessions: dict[str, list[dict[str, Any]]],
    *,
    now_mono: float,
    max_idle_s: float = WARM_IDLE_TTL_S,
    force_all: bool = False,
) -> list[tuple[str, str]]:
    """Stop expired or forced warm Colab sessions cleanly and return stopped (account, session) pairs."""
    stopped: list[tuple[str, str]] = []
    for acct, entries in list(warm_sessions.items()):
        keep: list[dict[str, Any]] = []
        for entry in entries:
            sess = str(entry.get("session") or "")
            idle_s = now_mono - float(entry.get("freed_mono", now_mono))
            if force_all or idle_s > max_idle_s:
                if sess:
                    _stop_session_safe(acct, sess)
                    stopped.append((acct, sess))
            else:
                keep.append(entry)
        warm_sessions[acct] = keep
    return stopped


def _select_next_experiment(
    queue: list[dict[str, Any]],
    active_jobs: dict[str, dict[str, Any]],
    *,
    account_counts: dict[str, int],
    backoff_until: dict[str, float],
    now_mono: float,
    warm_sessions: dict[str, list[dict[str, Any]]] | None = None,
    cpu_backoff_until: dict[str, float] | None = None,
    tpu_backoff_until: dict[str, float] | None = None,
    warm_tpu_sessions: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[int, str] | None:
    """Pick the highest-priority non-conflicting experiment and target account (reusing warm VMs first)."""
    if len(active_jobs) >= MAX_CONCURRENT_VMS:
        return None

    active_targets = {_repo_target_key(j["spec"]) for j in active_jobs.values()}
    active_non_asr = sum(1 for j in active_jobs.values() if str(j["spec"].get("track") or "") in _NON_ASR_TRACKS)
    total_active = sum(account_counts.values())
    cpu_backoff = cpu_backoff_until if cpu_backoff_until is not None else backoff_until
    provisioning_gpu_accts = {
        str(j.get("account") or "")
        for j in active_jobs.values()
        if str(j.get("gpu") or "") == "provisioning"
        and not _prefers_cpu_tier(j.get("spec") or {})
        and str(j.get("lane") or "") != "tpu"
    }
    provisioning_tpu_accts = {
        str(j.get("account") or "")
        for j in active_jobs.values()
        if str(j.get("gpu") or "") == "provisioning"
        and str(j.get("lane") or "") == "tpu"
    }

    warm_accts = [a for a in ("muhib", "karim") if (warm_sessions or {}).get(a)]
    fresh_accts = [
        a for a in ("muhib", "karim")
        if a not in warm_accts
        and a not in provisioning_gpu_accts
        and total_active < MAX_CONCURRENT_VMS
        and account_counts.get(a, 0) < MAX_PER_ACCOUNT
        and now_mono >= backoff_until.get(a, 0.0)
    ]
    cpu_accts = [
        a for a in ("muhib", "karim")
        if total_active < MAX_CONCURRENT_VMS
        and account_counts.get(a, 0) < MAX_PER_ACCOUNT
        and now_mono >= cpu_backoff.get(a, 0.0)
    ]
    warm_tpu_accts: list[str] = []
    fresh_tpu_accts: list[str] = []
    if tpu_backoff_until is not None:
        warm_tpu_accts = [a for a in ("muhib", "karim") if (warm_tpu_sessions or {}).get(a)]
        fresh_tpu_accts = [
            a for a in ("muhib", "karim")
            if a not in warm_tpu_accts
            and a not in provisioning_tpu_accts
            and total_active < MAX_CONCURRENT_VMS
            and account_counts.get(a, 0) < MAX_PER_ACCOUNT
            and now_mono >= tpu_backoff_until.get(a, 0.0)
        ]

    if not warm_accts and not fresh_accts and not cpu_accts and not warm_tpu_accts and not fresh_tpu_accts:
        return None

    for idx, spec in enumerate(queue):
        if _repo_target_key(spec) in active_targets:
            continue
        if str(spec.get("track") or "") in _NON_ASR_TRACKS and active_non_asr >= 1:
            continue
        pref = str(spec.get("preferred_account") or "muhib")
        cpu_pref = _prefers_cpu_tier(spec)
        tpu_pref = _prefers_tpu_tier(spec)
        tpu_cap = _is_tpu_capable_spec(spec)
        if cpu_pref:
            # Never consume a warm GPU/TPU VM on a CPU-only infra job
            if fresh_accts:
                acct = pref if pref in fresh_accts else fresh_accts[0]
            elif cpu_accts:
                acct = pref if pref in cpu_accts else cpu_accts[0]
            else:
                continue
        elif tpu_pref:
            if warm_tpu_accts:
                acct = pref if pref in warm_tpu_accts else warm_tpu_accts[0]
            elif fresh_tpu_accts:
                acct = pref if pref in fresh_tpu_accts else fresh_tpu_accts[0]
            else:
                continue
        elif warm_tpu_accts and tpu_cap:
            acct = pref if pref in warm_tpu_accts else warm_tpu_accts[0]
        elif warm_accts:
            acct = pref if pref in warm_accts else warm_accts[0]
        elif fresh_accts:
            acct = pref if pref in fresh_accts else fresh_accts[0]
        elif tpu_cap and fresh_tpu_accts:
            acct = pref if pref in fresh_tpu_accts else fresh_tpu_accts[0]
        else:
            continue
        return idx, acct
    return None


def _sync_cards_best_effort() -> None:
    try:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "publish_v3_cards.py"), "--refresh-hf", "--tracks", "all", "--push"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        print(f"[autoresearch-v3] publish_v3_cards rc={res.returncode}", flush=True)
    except Exception as exc:
        print(f"[autoresearch-v3] publish_v3_cards warning: {exc}", flush=True)


def _sync_space_best_effort() -> None:
    try:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "deploy_static_space.py"), "--push"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        print(f"[autoresearch-v3] deploy_static_space rc={res.returncode}", flush=True)
    except Exception as exc:
        print(f"[autoresearch-v3] deploy_static_space warning: {exc}", flush=True)


def _refresh_report_best_effort() -> None:
    try:
        res_trend = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "build_wer_trend.py")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "build_report.py")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        res2 = subprocess.run(
            [sys.executable, "-m", "scripts.reporting.cli", "--target", "charts"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        print(
            f"[autoresearch-v3] wer_trend rc={res_trend.returncode} "
            f"build_report rc={res.returncode} charts rc={res2.returncode}",
            flush=True,
        )
    except Exception as exc:
        print(f"[autoresearch-v3] build_report warning: {exc}", flush=True)


def _refresh_v35_artifacts_best_effort() -> None:
    try:
        res1 = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "build_paper_v35_tables.py"), "--refresh-snapshot"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        res2 = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "build_command_center.py")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        print(f"[autoresearch-v3] v35_tables rc={res1.returncode} command_center rc={res2.returncode}", flush=True)
    except Exception as exc:
        print(f"[autoresearch-v3] v35_artifacts warning: {exc}", flush=True)


def _sync_git_best_effort(exp_id: str) -> None:
    """Best-effort commit and push of TSV/roadmap metrics when GITHUB_TOKEN is set."""
    gh_tok = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if not gh_tok:
        return
    try:
        cached = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "diff", "--cached", "--quiet"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if cached.returncode != 0:
            print("[autoresearch-v3] Skipping git sync: staged index is non-empty", flush=True)
            return

        targets = [
            "autoresearch/v3_results.tsv",
            "docs/SHOBDO_V3_ROADMAP.md",
            "docs/WER_TREND.md",
            "results/telemetry/wer_trend.json",
        ]
        for extra_p in (
            "README.md",
            "docs/TECHNICAL_REPORT.md",
            "docs/charts/shobdo_v3_bangla_hero.svg",
            "autoresearch/v3_graph.json",
            "autoresearch/v3_graph.svg",
            "results/telemetry/v35_snapshot.json",
            "paper/generated/tables/tab_v35_sota.tex",
            "paper/generated/tables/tab_v35_tracks.tex",
            "paper/generated/tables/tab_v35_ablations.tex",
            "paper/generated/tables/v35_macros.tex",
            "docs/shobdo_v35_command_center.html",
        ):
            if (REPO_ROOT / extra_p).is_file():
                targets.append(extra_p)
        status = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *targets],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if status.returncode != 0 or not (status.stdout or "").strip():
            return

        add_res = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "add", "--", *targets],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if add_res.returncode != 0:
            print(f"[autoresearch-v3] git add skipped rc={add_res.returncode}", flush=True)
            return

        commit_res = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "commit", "-m", f"chore(v3): sync autoresearch metrics ({exp_id})", "--", *targets],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if commit_res.returncode != 0:
            print(f"[autoresearch-v3] git commit skipped rc={commit_res.returncode}", flush=True)
            return

        push_env = dict(os.environ)
        push_env["GIT_TERMINAL_PROMPT"] = "0"
        helper = '!f() { printf "username=x-access-token\\npassword=%s\\n" "$GITHUB_TOKEN"; }; f'
        push_res = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "-c", f"credential.helper={helper}", "push"],
            env=push_env,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        print(f"[autoresearch-v3] git push rc={push_res.returncode}", flush=True)
    except Exception as exc:
        print(f"[autoresearch-v3] git sync warning: {type(exc).__name__}", flush=True)


def _spawn_launcher(
    *,
    account: str,
    session: str,
    spec: dict[str, Any],
    poll_interval: int,
    attach_existing: bool = False,
    reuse_existing: bool = False,
    keep_warm: bool = False,
    tiers_override: str | None = None,
) -> tuple[subprocess.Popen[str], Path, Any]:
    log_path = STATE_DIR / f"ar_{spec['exp_id'].lower()}_{account}.log"
    tiers = tiers_override or str(spec.get("tiers") or "H100,A100,G4,L4,T4-HM,T4")
    cmd = [
        "nice", "-n", "19",
        sys.executable, "-u", str(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py"),
        "--account", account,
        "--session", session,
        "--script", str(spec["script"]),
        "--tiers", tiers,
        "--out-dir", str(spec["local_dir"]),
        "--max-hours", str(spec.get("max_hours", 3.4)),
        "--poll-interval", str(poll_interval),
        "--max-vms", str(MAX_CONCURRENT_VMS),
        *(["--attach-existing"] if attach_existing else []),
        *(["--reuse-existing"] if reuse_existing else []),
        *(["--keep-warm"] if keep_warm else []),
        "--",
        *list(spec.get("args") or []),
    ]
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT, text=True)
    return proc, log_path, lf


def _probe_infra_ready() -> tuple[bool, bool]:
    """Check HF Hub once whether pre-packed ASR corpus and 5-gram KenLM already exist."""
    manifest = _fetch_hf_json("muhib-karim/shobdo-v3-asr-corpus", "corpus_manifest.json", repo_type="dataset")
    corpus_ok = bool(isinstance(manifest, dict) and int(manifest.get("total_utts") or 0) >= 50000)
    kenlm_meta = _fetch_hf_json("muhib-karim/shobdo-v3-rescorer", "eval_metrics.json")
    kenlm_ok = False
    if isinstance(kenlm_meta, dict) and int(kenlm_meta.get("lines_used") or 0) > 0:
        kenlm_ok = True
    else:
        try:
            from huggingface_hub import HfApi

            rfiles = set(HfApi(token=_hf_token()).list_repo_files("muhib-karim/shobdo-v3-rescorer"))
            kenlm_ok = "kenlm/bangla_5gram.klm" in rfiles
        except Exception:
            kenlm_ok = False
    return corpus_ok, kenlm_ok


def _reset_stale_running_nodes(graph: dict[str, Any], active_ids: set[str]) -> list[str]:
    """Reset DAG nodes stuck in 'running' state that have no live adopted process back to 'pending'."""
    reset_ids: list[str] = []
    for eid, node in (graph.get("nodes") or {}).items():
        if isinstance(node, dict) and str(node.get("status") or "") == "running" and str(eid) not in active_ids:
            node["status"] = "pending"
            reset_ids.append(str(eid))
    return sorted(reset_ids)


def _print_status() -> int:
    if STATE_PATH.is_file():
        print("=== AUTORESEARCH V3 STATE ===")
        print(STATE_PATH.read_text(encoding="utf-8"))
    else:
        print("No autoresearch_v3_state.json found yet.")
    if TSV_PATH.is_file():
        print("=== LATEST V3 RESULTS (LAST 12 ROWS) ===")
        lines = TSV_PATH.read_text(encoding="utf-8").splitlines()
        for ln in lines[-12:]:
            print(ln)
    return 0


def _is_export_stale_against_graph(
    graph: dict[str, Any],
    *,
    exp_id: str,
    tracks: tuple[str, ...],
    hub_exp: dict[str, Any] | None,
) -> bool:
    """Return True when HF offline_exports.json predates a CRASH/pending export or a newer track KEEP."""
    if not isinstance(hub_exp, dict):
        return False
    hub_gen = str(hub_exp.get("generated_at_utc") or "").strip()
    if not hub_gen:
        return False
    nodes = graph.get("nodes") if isinstance(graph.get("nodes"), dict) else {}
    g_exp = nodes.get(exp_id)
    if (
        isinstance(g_exp, dict)
        and str(g_exp.get("status") or "") in ("CRASH", "pending")
        and str(g_exp.get("updated_at_utc") or "") > hub_gen
    ):
        return True
    track_set = set(tracks)
    for node in nodes.values():
        if not isinstance(node, dict):
            continue
        if _is_export_spec(node):
            continue
        if str(node.get("track") or "") not in track_set:
            continue
        if str(node.get("status") or "") != "KEEP":
            continue
        if str(node.get("updated_at_utc") or "") > hub_gen:
            return True
    return False


def _should_repropose_dag(
    *,
    queue: list[dict[str, Any]],
    finished_any: bool,
    corpus_ready: bool,
    kenlm_ready: bool,
    active_ids: set[str],
    infra_crash_retries: dict[str, int],
) -> bool:
    if len(queue) < 8 or finished_any:
        return True
    if not any(_prefers_cpu_tier(q) for q in queue):
        return True
    existing_q_ids = {str(q.get("exp_id")) for q in queue}
    return _needs_infra_requeue(
        corpus_ready=corpus_ready,
        kenlm_ready=kenlm_ready,
        active_ids=active_ids,
        queued_ids=existing_q_ids,
        infra_crash_retries=infra_crash_retries,
    )


def _allocate_unique_session_name(
    base_sess: str,
    account: str,
    active_jobs: dict[str, dict[str, Any]],
    warm_sessions: dict[str, list[dict[str, Any]]],
    warm_tpu_sessions: dict[str, list[dict[str, Any]]],
) -> str:
    """Return a Colab session name unique among active and warm sessions on account."""
    in_use: set[str] = {
        str(j.get("session") or "")
        for j in active_jobs.values()
        if str(j.get("account") or "") == account and j.get("session")
    }
    for pool in (warm_sessions, warm_tpu_sessions):
        for entry in pool.get(account) or ():
            sess_v = str(entry.get("session") or "")
            if sess_v:
                in_use.add(sess_v)
    if base_sess not in in_use:
        return base_sess
    n = 2
    while f"{base_sess}-{n}" in in_use:
        n += 1
    return f"{base_sess}-{n}"


def _queue_priority_key(spec: dict[str, Any]) -> int:
    """Prioritize exports/infra, then Wave-5/4 WER crushers, then remaining V4/soup, then legacy V3."""
    eid = str(spec.get("exp_id") or "")
    if eid.startswith("V8-RAMBLER-ZIPFORMER-"):
        # Tiny CPU-only baseline jobs: run them first so the WER target exists
        # before any longer fine-tune finishes.
        return -1
    if eid.startswith((
        "V3-EXP-",
        "V4-CORPUS-",
        "V4-KENLM-",
        "V5-ENS-",
        "V6-CORPUS-",
        "V6-TURBO-FULL-",
        "V6-QWEN3-06B-FULL-",
        "V6-ENS-SUPER-",
        "V6-GER-HARVEST-",
        "V6-GER-REAL-",
        "V7-",
        "V8-",
        "V9-",
    )):
        return 0
    if eid.startswith((
        "V5-",
        "V4-MOB-SUB10-",
        "V4-ASR-MED-FULL-",
        "V4-ASR-LV3-R128-",
        "V4-ASR-TURBO-FULL-",
        "V3-QWEN3-ASR-17B-",
    )):
        return 1
    if eid.startswith(("V4-", "V3-SOUP-03", "V3-W2VBERT-")):
        return 2
    return 3


def main(argv: list[str] | None = None) -> int:
    from scripts.v3.research_graph import _seed_v6_catalog

    global MAX_CONCURRENT_VMS, MAX_PER_ACCOUNT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adopt-active", action="store_true", help="Attach non-disruptively to live shobdo-* VMs first.")
    p.add_argument("--max-experiments", type=int, default=24)
    p.add_argument("--poll-interval", type=int, default=DEFAULT_POLL_INTERVAL)
    p.add_argument("--dry-run", action="store_true", help="Print research queue and exit without launching GPUs.")
    p.add_argument("--status", action="store_true", help="Show current autoresearch_v3 state and TSV ledger.")
    p.add_argument(
        "--min-cu-reserve",
        type=float,
        default=_env_float("SHOBDO_MIN_CU_RESERVE", MIN_CU_RESERVE),
        help="Stop dispatching new VMs when total CU falls below this reserve (env SHOBDO_MIN_CU_RESERVE).",
    )
    p.add_argument(
        "--low-cu-alert",
        type=float,
        default=_env_float("SHOBDO_LOW_CU_ALERT", 1050.0),
        help="Write LOW_CU_ALERT.json when total CU falls to or below this threshold (env SHOBDO_LOW_CU_ALERT).",
    )
    args = p.parse_args(argv)
    MAX_CONCURRENT_VMS = max(1, min(16, int(_env_float("SHOBDO_MAX_CONCURRENT_VMS", MAX_CONCURRENT_VMS))))
    MAX_PER_ACCOUNT = max(1, min(8, int(_env_float("SHOBDO_MAX_PER_ACCOUNT", MAX_PER_ACCOUNT))))
    min_cu_reserve = max(0.0, float(args.min_cu_reserve))
    low_cu_alert_thresh = max(0.0, float(args.low_cu_alert))

    if args.status:
        return _print_status()

    queue = _build_research_queue()
    if args.dry_run:
        graph_preview = load_or_init_graph()
        dag_preview = propose_next_experiments(graph_preview, active_ids=set(), pending_ids=set())
        print(
            json.dumps(
                {
                    "queue_len": len(queue),
                    "exp_ids": [q["exp_id"] for q in queue],
                    "dag_exp_ids": [d["exp_id"] for d in dag_preview],
                },
                indent=2,
            )
        )
        return 0

    poll_interval = max(60, int(args.poll_interval))
    _acquire_pid_lock()
    _ensure_tsv_header()

    prev_completed, track_bests, export_state, prev_active_by_sess = _carry_forward_state(
        adopt_active=bool(args.adopt_active),
        state_path=STATE_PATH,
        tsv_path=TSV_PATH,
    )
    graph = load_or_init_graph()
    active_jobs: dict[str, dict[str, Any]] = {}
    warm_sessions: dict[str, list[dict[str, Any]]] = {"muhib": [], "karim": []}
    warm_tpu_sessions: dict[str, list[dict[str, Any]]] = {"muhib": [], "karim": []}
    backoff_until: dict[str, float] = {"muhib": 0.0, "karim": 0.0}
    cpu_backoff_until: dict[str, float] = {"muhib": 0.0, "karim": 0.0}
    tpu_backoff_until: dict[str, float] = {"muhib": 0.0, "karim": 0.0}
    dead_high_tiers_until: dict[str, float] = {"muhib": 0.0, "karim": 0.0}
    dead_v6e1_until: dict[str, float] = {"muhib": 0.0, "karim": 0.0}
    state: dict[str, Any] = {
        "started_at": _now_utc(),
        "pid": os.getpid(),
        "max_experiments": int(args.max_experiments),
        "experiments_completed": prev_completed,
        "experiments_launched": 0,
        "active": {},
        "track_bests": dict(track_bests),
        "exports": {k: dict(v) for k, v in export_state.items()},
        "backoff_until_utc": {},
        "warm_sessions": {},
        "warm_tpu_sessions": {},
        "status": "running",
    }
    _save_state(state)
    cont_round = 0
    corpus_ready = False
    kenlm_ready = False
    infra_crash_retries: dict[str, int] = {}

    try:
        # Step 1: Adopt live shobdo-* Colab VMs without interrupting training
        if args.adopt_active:
            live = _find_active_shobdo_sessions()
            adopt_map = _adopt_mapping()
            adopt_by_session = {sess_k: meta_v for (_acct_k, sess_k), meta_v in adopt_map.items()}
            queue_by_id = {
                q_spec["exp_id"]: q_spec
                for q_spec in [
                    *_seed_v6_catalog(),
                    *queue,
                    _make_export_job("mobile"),
                    _make_export_job("flagship"),
                ]
            }
            print(f"[autoresearch-v3] Found {len(live)} live shobdo-* sessions: {sorted(live.keys())}", flush=True)
            for (acct, sess), gpu in sorted(live.items()):
                prev_eid = prev_active_by_sess.get(sess)
                meta = queue_by_id.get(prev_eid) if prev_eid else None
                if not meta and prev_eid and prev_eid in graph.get("nodes", {}):
                    g_node = graph["nodes"][prev_eid]
                    if g_node.get("hf_repo") and g_node.get("script"):
                        is_exp_node = _is_export_spec(g_node)
                        g_track = str(g_node.get("track") or "asr_flagship")
                        local_dir_fallback = f"results/v3/{str(g_node['exp_id']).lower()}"
                        if g_track == "asr_rescore":
                            local_dir_fallback = "results/v3/asr_rescore"
                        elif g_track == "asr_ensemble":
                            local_dir_fallback = "results/v3/asr_ensemble"
                        elif g_track == "asr_full":
                            local_dir_fallback = "results/v3/v6-turbo-full-01"
                        elif g_track == "asr_corpus":
                            local_dir_fallback = "results/v3/asr_corpus"
                        elif is_exp_node:
                            local_dir_fallback = (
                                "results/v3/asr_export_mobile"
                                if "mobile" in str(g_node.get("hf_repo") or "")
                                else "results/v3/asr_export_flagship"
                            )
                        t_meta: dict[str, Any] = {}
                        if g_node.get("tiers"):
                            t_meta["tiers"] = str(g_node["tiers"])
                        if g_node.get("max_hours"):
                            t_meta["max_hours"] = float(g_node["max_hours"])
                        if "keep_warm" in g_node:
                            t_meta["keep_warm"] = bool(g_node["keep_warm"])
                        if is_exp_node:
                            t_meta.update({"is_export": True, "tiers": "CPU-HM,CPU", "keep_warm": False})
                        elif g_track == "asr_rescore":
                            t_meta.update({"tiers": "CPU-HM,CPU", "keep_warm": False})
                        meta = {
                            "exp_id": str(g_node["exp_id"]),
                            "track": g_track,
                            "hf_repo": str(g_node["hf_repo"]),
                            "hf_subdir": str(g_node.get("hf_subdir") or ""),
                            "local_dir": str(g_node.get("local_dir") or local_dir_fallback),
                            "script": str(g_node["script"]),
                            "hypothesis": str(g_node.get("hypothesis") or f"Adopted live {g_node['exp_id']}"),
                            "args": list(g_node.get("args") or []),
                            **t_meta,
                        }
                if not meta:
                    meta = adopt_map.get((acct, sess)) or adopt_by_session.get(sess)
                if not meta:
                    continue
                spec = {
                    **meta,
                    "max_hours": float(meta.get("max_hours") or 3.6),
                    "args": list(meta.get("args") or []),
                }
                is_cpu_adopted = _prefers_cpu_tier(spec) or str(gpu).strip().upper() in ("CPU", "CPU-HM")
                keep_warm_flag = (
                    bool(spec.get("keep_warm", True))
                    and not is_cpu_adopted
                    and (_is_high_tier_gpu(gpu) or _is_tpu_label(gpu))
                )
                adopted_lane = "cpu" if is_cpu_adopted else ("tpu" if _is_tpu_label(gpu) else "gpu")
                register_node(graph, spec, status="running")
                proc, log_p, lf = _spawn_launcher(
                    account=acct,
                    session=sess,
                    spec=spec,
                    poll_interval=poll_interval,
                    attach_existing=True,
                    keep_warm=keep_warm_flag,
                    tiers_override=("V6E1,V5E1" if adopted_lane == "tpu" else None),
                )
                active_jobs[spec["exp_id"]] = {
                    "spec": spec,
                    "account": acct,
                    "session": sess,
                    "gpu": gpu,
                    "lane": adopted_lane,
                    "proc": proc,
                    "log_path": log_p,
                    "lf": lf,
                    "started_at": _now_utc(),
                    "started_mono": time.monotonic(),
                    "keep_warm": keep_warm_flag,
                    "attached": True,
                }
                state["active"][spec["exp_id"]] = {"account": acct, "session": sess, "gpu": gpu, "lane": adopted_lane, "pid": proc.pid}
                state["experiments_launched"] += 1
                _save_state(state)
                print(f"[autoresearch-v3] Adopted {spec['exp_id']} ({acct}/{sess}, gpu={gpu}) pid={proc.pid}", flush=True)
                time.sleep(5.0)

        stale_reset = _reset_stale_running_nodes(graph, set(active_jobs.keys()))
        if stale_reset:
            print(f"[autoresearch-v3] Reset stale running DAG nodes -> pending: {stale_reset}", flush=True)
        corpus_ready, kenlm_ready = _probe_infra_ready()
        print(f"[autoresearch-v3] Infra status | corpus_ready={corpus_ready} | kenlm_ready={kenlm_ready}", flush=True)
        queue = propose_next_experiments(
            graph,
            active_ids=set(active_jobs.keys()),
            pending_ids=set(),
            corpus_ready=corpus_ready,
            kenlm_ready=kenlm_ready,
        )
        for exp_kind, exp_repo, exp_id_chk, exp_tracks in (
            ("mobile", "muhib-karim/shobdo-v3-asr-mobile", "V3-EXP-MOB", ("asr_mobile",)),
            ("flagship", "muhib-karim/shobdo-v3-asr", "V3-EXP-FLAG", ("asr_flagship", "asr_dialects")),
        ):
            hub_exp = _fetch_hf_json(exp_repo, "offline_exports.json")
            stale_after_crash = _is_export_stale_against_graph(
                graph,
                exp_id=exp_id_chk,
                tracks=exp_tracks,
                hub_exp=hub_exp,
            )
            if stale_after_crash:
                export_state[exp_kind]["done"] = False
                state["exports"] = {k: dict(v) for k, v in export_state.items()}
                if not any(q.get("exp_id") == exp_id_chk for q in queue) and exp_id_chk not in active_jobs:
                    queue.insert(0, _make_export_job(exp_kind))
            elif not export_state[exp_kind]["done"]:
                if isinstance(hub_exp, dict) and (hub_exp.get("artifacts") or hub_exp.get("exports")):
                    export_state[exp_kind]["done"] = True
                elif not any(q.get("exp_id") == exp_id_chk for q in queue) and exp_id_chk not in active_jobs:
                    queue.insert(0, _make_export_job(exp_kind))
        queue.sort(key=_queue_priority_key)

        save_graph(graph)
        render_graph_svg(graph)

        last_hb = time.monotonic()
        last_infra_probe = time.monotonic()
        while True:
            # Step 2: Harvest any finished jobs immediately
            finished_ids: list[tuple[str, int]] = []
            for eid, info in list(active_jobs.items()):
                rc = info["proc"].poll()
                if rc is not None:
                    finished_ids.append((eid, int(rc)))

            for eid, rc in finished_ids:
                info = active_jobs.pop(eid)
                info["lf"].close()
                state["active"].pop(eid, None)
                spec = info["spec"]
                acct = info["account"]
                sess = info["session"]
                gpu_used = info.get("gpu") or "Colab"
                elapsed_s = max(0.0, time.monotonic() - float(info.get("started_mono") or time.monotonic()))

                log_tail = ""
                try:
                    log_tail = info["log_path"].read_text(encoding="utf-8", errors="replace")[-4000:]
                except Exception:
                    pass
                detected_hw = _detect_hw_from_log(info["log_path"])
                if detected_hw is not None and not (detected_hw == "TPU" and _is_tpu_label(str(gpu_used))):
                    gpu_used = detected_hw

                now_mono = time.monotonic()
                is_cpu_job = _prefers_cpu_tier(spec) or str(info.get("lane") or "") == "cpu"
                is_tpu_job = str(info.get("lane") or "") == "tpu" or _is_tpu_label(str(gpu_used))
                if is_tpu_job:
                    log_head = ""
                    try:
                        with info["log_path"].open("rb") as lfh:
                            log_head = lfh.read(8192).decode("utf-8", errors="replace")
                    except Exception:
                        pass
                    log_ht = log_head + "\n" + log_tail
                    if (
                        "V6E1=503" in log_ht
                        or re.search(
                            r"Tier\s+V6E1\s+unavailable[^\n]*(?:503|502|504|Service Unavailable|Internal Server Error)",
                            log_ht,
                            flags=re.I,
                        )
                        or re.search(r"HTTP\s+(?:502|503|504)\s+while\s+allocating\s+v6e1", log_ht, flags=re.I)
                    ):
                        dead_v6e1_until[acct] = now_mono + DEAD_TIER_TTL_S
                if _is_alloc_failure(rc, log_tail, None):
                    target_backoff = cpu_backoff_until if is_cpu_job else (tpu_backoff_until if is_tpu_job else backoff_until)
                    acct_has_active_gpu = (not is_cpu_job and not is_tpu_job) and any(
                        j.get("account") == acct
                        and str(j.get("lane") or "gpu") == "gpu"
                        and str(j.get("gpu") or "") not in ("provisioning", "CPU", "CPU-HM")
                        and not _is_tpu_label(str(j.get("gpu") or ""))
                        for j in active_jobs.values()
                    )
                    acct_has_active_tpu = is_tpu_job and any(
                        j.get("account") == acct
                        and (str(j.get("lane") or "") == "tpu" or _is_tpu_label(str(j.get("gpu") or "")))
                        and str(j.get("gpu") or "") not in ("provisioning", "CPU", "CPU-HM")
                        for j in active_jobs.values()
                    )
                    has_any_active = any(str(j.get("gpu") or "") != "provisioning" for j in active_jobs.values())
                    requeued = _handle_alloc_failure(
                        spec,
                        acct,
                        queue,
                        target_backoff,
                        dead_high_tiers_until,
                        log_tail,
                        now_mono,
                        max_retries=None if has_any_active else 48,
                        has_active_gpu=(acct_has_active_gpu or acct_has_active_tpu),
                    )
                    delta_s = max(0.0, target_backoff.get(acct, now_mono) - now_mono)
                    bo_key = f"{acct}:cpu" if is_cpu_job else (f"{acct}:tpu" if is_tpu_job else acct)
                    state["backoff_until_utc"][bo_key] = _fmt_utc_after(delta_s)
                    is_503_tail = any(
                        tok in log_tail
                        for tok in ("503", "502", "504", "Service Unavailable", "Internal Server Error")
                    )
                    is_412_cap = (not is_503_tail) and any(
                        tok in log_tail
                        for tok in ("412", "Allocation refused", "precondition")
                    )
                    acct_active_live = sum(
                        1
                        for j in active_jobs.values()
                        if j.get("account") == acct and str(j.get("gpu") or "") != "provisioning"
                    )
                    if is_412_cap and not is_cpu_job and acct_active_live >= 2:
                        cap_until = max(
                            target_backoff.get(acct, now_mono),
                            backoff_until.get(acct, 0.0),
                            tpu_backoff_until.get(acct, 0.0),
                        )
                        backoff_until[acct] = cap_until
                        tpu_backoff_until[acct] = cap_until
                        cap_utc = _fmt_utc_after(max(0.0, cap_until - now_mono))
                        state["backoff_until_utc"][acct] = cap_utc
                        state["backoff_until_utc"][f"{acct}:tpu"] = cap_utc
                    _stop_session_safe(acct, sess)
                    if requeued:
                        state["experiments_launched"] = max(0, int(state["experiments_launched"]) - 1)
                        if eid in graph.get("nodes", {}):
                            graph["nodes"][eid]["status"] = "pending"
                            save_graph(graph)
                        _save_state(state)
                        print(
                            f"[autoresearch-v3] Alloc cap for {eid} ({bo_key}); re-queued for {queue[-1]['preferred_account']} "
                            f"(retry={queue[-1]['_alloc_retries']})",
                            flush=True,
                        )
                        continue
                elif rc != 0 and ("Allocation refused" in log_tail or "All requested tiers failed" in log_tail):
                    target_backoff = cpu_backoff_until if is_cpu_job else (tpu_backoff_until if is_tpu_job else backoff_until)
                    target_backoff[acct] = now_mono + ALLOC_BACKOFF_S
                    if not is_tpu_job and any(tok in log_tail for tok in ("503", "502", "504", "Service Unavailable", "Internal Server Error")):
                        dead_high_tiers_until[acct] = now_mono + DEAD_TIER_TTL_S
                    bo_key = f"{acct}:cpu" if is_cpu_job else (f"{acct}:tpu" if is_tpu_job else acct)
                    state["backoff_until_utc"][bo_key] = _fmt_utc_after(ALLOC_BACKOFF_S)
                    print(f"[autoresearch-v3] Account {bo_key} hit allocation cap; cooldown set", flush=True)
                else:
                    # A live remote run completed or freed its slot on acct; clear stale cooldowns across lanes immediately.
                    backoff_until[acct] = 0.0
                    tpu_backoff_until[acct] = 0.0
                    cpu_backoff_until[acct] = 0.0
                    dead_high_tiers_until[acct] = 0.0
                    state["backoff_until_utc"].pop(acct, None)
                    state["backoff_until_utc"].pop(f"{acct}:tpu", None)
                    state["backoff_until_utc"].pop(f"{acct}:cpu", None)

                total_warm = sum(len(v) for v in warm_sessions.values()) + sum(len(v) for v in warm_tpu_sessions.values())
                can_warm_base = (
                    ((rc == 0) or ("[v3-launch] Keeping " in log_tail))
                    and ("[v3-launch] Stopping " not in log_tail)
                    and not is_cpu_job
                    and str(gpu_used).upper() not in ("CPU", "CPU-HM")
                    and float(state.get("total_cu", min_cu_reserve) or min_cu_reserve) >= min_cu_reserve
                    and (len(active_jobs) + total_warm) < MAX_CONCURRENT_VMS
                    and bool(info.get("keep_warm", True))
                )
                if can_warm_base and _is_tpu_label(str(gpu_used)):
                    if "V6E" in str(gpu_used).upper() or now_mono < dead_v6e1_until.get(acct, 0.0):
                        warm_tpu_sessions.setdefault(acct, []).append({
                            "session": sess,
                            "gpu": gpu_used,
                            "freed_mono": now_mono,
                        })
                        print(f"[autoresearch-v3] Parked warm TPU VM {acct}/{sess} (hw={gpu_used})", flush=True)
                    else:
                        _stop_session_safe(acct, sess)
                        print(
                            f"[autoresearch-v3] Released older TPU VM {acct}/{sess} (hw={gpu_used}) to upgrade to V6E1",
                            flush=True,
                        )
                elif can_warm_base and _is_high_tier_gpu(str(gpu_used)):
                    warm_sessions.setdefault(acct, []).append({
                        "session": sess,
                        "gpu": gpu_used,
                        "freed_mono": now_mono,
                    })
                    print(f"[autoresearch-v3] Parked warm VM {acct}/{sess} (gpu={gpu_used})", flush=True)
                else:
                    _stop_session_safe(acct, sess)
                    if not is_cpu_job and not _is_tpu_label(str(gpu_used)) and not _is_high_tier_gpu(str(gpu_used)):
                        print(
                            f"[autoresearch-v3] Released non-high-tier VM {acct}/{sess} (gpu={gpu_used}) to re-probe H100/A100/G4/L4",
                            flush=True,
                        )

                hf_retries = int(spec.get("_hf_retries", 0))
                if _is_transient_hf_crash(rc, log_tail) and hf_retries < 3:
                    retry_spec = dict(spec)
                    retry_spec["_hf_retries"] = hf_retries + 1
                    queue.append(retry_spec)
                    if eid in graph.get("nodes", {}):
                        graph["nodes"][eid]["status"] = "pending"
                        save_graph(graph)
                    state["warm_sessions"] = {k: [e["session"] for e in v] for k, v in warm_sessions.items() if v}
                    state["warm_tpu_sessions"] = {k: [e["session"] for e in v] for k, v in warm_tpu_sessions.items() if v}
                    _save_state(state)
                    print(
                        f"[autoresearch-v3] Transient HF error for {eid} on {acct}; "
                        f"re-queued (hf_retry={retry_spec['_hf_retries']})",
                        flush=True,
                    )
                    continue

                # Skip stale HF metrics when a fresh launch crashed before any eval/save output
                startup_crash = (
                    rc != 0
                    and not info.get("attached", False)
                    and "EVAL" not in log_tail
                    and "Pushed metrics" not in log_tail
                    and "Saved" not in log_tail
                )
                local_metrics_p = REPO_ROOT / spec["local_dir"] / "eval_metrics.json"
                subdir = str(spec.get("hf_subdir") or "").strip("/")
                track = str(spec["track"])
                if startup_crash:
                    exp_data = None
                    root_data = None
                elif _is_export_spec(spec):
                    exp_data = _fetch_hf_json(spec["hf_repo"], "offline_exports.json", REPO_ROOT / spec["local_dir"] / "offline_exports.json")
                    root_data = None
                elif track == "asr_corpus":
                    exp_data = _fetch_hf_json(spec["hf_repo"], "corpus_manifest.json", local_metrics_p, repo_type="dataset")
                    root_data = None
                elif track == "asr_pseudo":
                    exp_data = _read_json_dict(local_metrics_p) or _fetch_hf_json(spec["hf_repo"], "pseudo/eval_metrics.json", local_metrics_p, repo_type="dataset")
                    root_data = None
                elif track == "asr_ensemble":
                    exp_data = _fetch_hf_json(spec["hf_repo"], "ensemble_eval_metrics.json", local_metrics_p)
                    root_data = _fetch_hf_json(spec["hf_repo"], "eval_metrics.json")
                elif track == "asr_rescore":
                    exp_data = _fetch_hf_json(spec["hf_repo"], "nbest_rescore_metrics.json", local_metrics_p) or _read_json_dict(local_metrics_p)
                    root_data = None
                elif track == "asr_sota_bench":
                    exp_data = _read_json_dict(local_metrics_p) or _fetch_hf_json(spec["hf_repo"], "baselines_v3.json", local_metrics_p)
                    root_data = None
                else:
                    rel = f"{subdir}/eval_metrics.json" if subdir else "eval_metrics.json"
                    exp_data = _fetch_hf_json(spec["hf_repo"], rel, local_metrics_p)
                    root_data = _fetch_hf_json(spec["hf_repo"], "eval_metrics.json") if subdir else exp_data

                outcome = evaluate_experiment_outcome(
                    spec, exp_data, root_data, track_bests.get(track), rc=rc
                )
                print(
                    f"[autoresearch-v3] FINISHED {eid} ({acct}/{sess}) rc={rc} -> {outcome['status']} "
                    f"{outcome['primary_metric']}={outcome['primary_val']}",
                    flush=True,
                )

                if track == "asr_corpus" and outcome["status"] == "KEEP":
                    corpus_ready = True
                elif track == "asr_kenlm" and outcome["status"] == "KEEP":
                    kenlm_ready = True
                elif track in ("asr_corpus", "asr_kenlm") and outcome["status"] == "CRASH":
                    infra_crash_retries[eid] = infra_crash_retries.get(eid, 0) + 1

                if outcome["status"] == "KEEP" and outcome["score"] is not None and track not in _INFRA_TRACKS and not _is_export_spec(spec):
                    if track == "doc_v3":
                        if track_bests.get(track) is None or outcome["score"] > track_bests[track]:
                            track_bests[track] = outcome["score"]
                    elif track != "asr_medium":
                        if track_bests.get(track) is None or outcome["score"] < track_bests[track]:
                            track_bests[track] = outcome["score"]

                if outcome.get("promote") and subdir:
                    try:
                        url = _promote_hf_subdir(
                            spec["hf_repo"],
                            subdir,
                            {"autoresearch_promoted_exp": eid, "autoresearch_score": outcome["score"]},
                            f"Autoresearch KEEP {eid}: promote {subdir} -> root ({outcome['primary_metric']}={outcome['primary_val']})",
                        )
                        print(f"[autoresearch-v3] PROMOTED {spec['hf_repo']}/{subdir} -> root: {url}", flush=True)
                    except Exception as pexc:
                        print(f"[autoresearch-v3] Promotion warning for {eid}: {pexc}", flush=True)

                append_tsv_row({
                    "exp_id": eid,
                    "track": track,
                    "hf_repo": spec["hf_repo"],
                    "hf_subdir": subdir or "root",
                    "commit": _short_git_sha(),
                    "gpu": gpu_used,
                    "step_or_epoch": outcome["step_or_epoch"],
                    "primary_metric": outcome["primary_metric"],
                    "primary_val": outcome["primary_val"],
                    "secondary_summary": outcome["secondary_summary"],
                    "status": outcome["status"],
                    "hypothesis": spec["hypothesis"],
                })
                state["experiments_completed"] += 1

                record_outcome(graph, eid, outcome, exp_data, gpu=gpu_used, elapsed_s=elapsed_s)
                pruned = prune_stalled_branches(graph)
                if pruned:
                    print(f"[autoresearch-v3] Pruned stalled DAG branches: {pruned}", flush=True)
                save_graph(graph)
                render_graph_svg(graph)

                # Auto-export checks
                fl_wer = outcome.get("fleurs_wer")
                if _is_export_spec(spec) and outcome["status"] == "KEEP":
                    kind_k = "mobile" if "mobile" in spec["hf_repo"] else "flagship"
                    export_state[kind_k]["done"] = True
                elif track == "asr_mobile" and outcome["status"] == "KEEP":
                    # Every genuine new mobile track best refreshes the
                    # shipped offline artifacts for practical use.
                    if not any(q.get("exp_id") == "V3-EXP-MOB" for q in queue) and "V3-EXP-MOB" not in active_jobs:
                        if fl_wer is not None:
                            export_state["mobile"]["last_wer"] = fl_wer
                        queue.insert(0, _make_export_job("mobile"))
                elif track in ("asr_flagship", "asr_dialects") and outcome["status"] == "KEEP":
                    if not any(q.get("exp_id") == "V3-EXP-FLAG" for q in queue) and "V3-EXP-FLAG" not in active_jobs:
                        if fl_wer is not None:
                            export_state["flagship"]["last_wer"] = fl_wer
                        queue.insert(0, _make_export_job("flagship"))

                if outcome["status"] == "KEEP":
                    _sync_cards_best_effort()
                    _refresh_v35_artifacts_best_effort()
                    _refresh_report_best_effort()
                    if track.startswith("asr") or _is_export_spec(spec):
                        _sync_space_best_effort()
                    _sync_git_best_effort(eid)

                state["track_bests"] = dict(track_bests)
                state["exports"] = dict(export_state)
                state["warm_sessions"] = {k: [e["session"] for e in v] for k, v in warm_sessions.items() if v}
                state["warm_tpu_sessions"] = {k: [e["session"] for e in v] for k, v in warm_tpu_sessions.items() if v}
                _save_state(state)

            # Refresh hardware labels for active jobs (header+tail so logs >4KB keep exact GPU)
            state_hw_dirty = False
            for eid_p, info_p in active_jobs.items():
                cur_gpu = str(info_p.get("gpu") or "")
                detected_hw = _detect_hw_from_log(info_p["log_path"])
                new_hw: str | None = None
                if detected_hw is not None and not (detected_hw == "TPU" and _is_tpu_label(cur_gpu)):
                    new_hw = detected_hw
                elif cur_gpu == "provisioning":
                    try:
                        txt_p = info_p["log_path"].read_text(encoding="utf-8", errors="replace")[-4000:]
                        if "[v3-launch] DETACHED_STARTED" in txt_p:
                            new_hw = "Colab"
                    except Exception:
                        pass
                if new_hw and new_hw != "provisioning" and new_hw != cur_gpu:
                    info_p["gpu"] = new_hw
                    if eid_p in state["active"]:
                        state["active"][eid_p]["gpu"] = new_hw
                        state_hw_dirty = True
            if state_hw_dirty:
                _save_state(state)

            if not (corpus_ready and kenlm_ready) and (time.monotonic() - last_infra_probe) >= 1800.0:
                last_infra_probe = time.monotonic()
                new_corpus, new_kenlm = _probe_infra_ready()
                if (new_corpus, new_kenlm) != (corpus_ready, kenlm_ready):
                    print(
                        f"[autoresearch-v3] Infra transition | corpus_ready={corpus_ready}->{new_corpus} | kenlm_ready={kenlm_ready}->{new_kenlm}",
                        flush=True,
                    )
                corpus_ready = corpus_ready or new_corpus
                kenlm_ready = kenlm_ready or new_kenlm

            # Step 3: Fill open GPU slots asynchronously while CU >= min_cu_reserve
            total_cu, acct_counts = _get_account_status()
            state["total_cu"] = total_cu
            _maybe_write_low_cu_alert(total_cu, threshold=low_cu_alert_thresh, reserve_cu=min_cu_reserve)
            if (
                total_cu >= min_cu_reserve
                and state["experiments_launched"] < int(args.max_experiments)
            ):
                existing_q_ids = {str(q.get("exp_id")) for q in queue}
                if _should_repropose_dag(
                    queue=queue,
                    finished_any=bool(finished_ids),
                    corpus_ready=corpus_ready,
                    kenlm_ready=kenlm_ready,
                    active_ids=set(active_jobs.keys()),
                    infra_crash_retries=infra_crash_retries,
                ) and len(active_jobs) < MAX_CONCURRENT_VMS:
                    dag_props = propose_next_experiments(
                        graph,
                        active_ids=set(active_jobs.keys()),
                        pending_ids=existing_q_ids,
                        corpus_ready=corpus_ready,
                        kenlm_ready=kenlm_ready,
                    )
                    for dp in dag_props:
                        dp_id = str(dp.get("exp_id"))
                        if dp_id not in existing_q_ids and dp_id not in active_jobs:
                            if str(dp.get("track") or "") in ("asr_corpus", "asr_kenlm") and infra_crash_retries.get(dp_id, 0) >= 3:
                                continue
                            if _prefers_cpu_tier(dp) or str(dp.get("exp_id") or "").startswith(("V4-", "V5-")):
                                queue.insert(0, dp)
                            else:
                                queue.append(dp)
                            existing_q_ids.add(dp_id)
                    queue.sort(key=_queue_priority_key)
                    if not queue:
                        if not export_state["mobile"]["done"] and "V3-EXP-MOB" not in active_jobs:
                            queue.append(_make_export_job("mobile"))
                        elif not export_state["flagship"]["done"] and "V3-EXP-FLAG" not in active_jobs:
                            queue.append(_make_export_job("flagship"))
                        else:
                            cont_round += 1
                            queue.extend(_build_continuous_asr_round(cont_round, corpus_ready=corpus_ready))

                while state["experiments_launched"] < int(args.max_experiments):
                    now_disp = time.monotonic()
                    choice = _select_next_experiment(
                        queue,
                        active_jobs,
                        account_counts=acct_counts,
                        backoff_until=backoff_until,
                        now_mono=now_disp,
                        warm_sessions=warm_sessions,
                        cpu_backoff_until=cpu_backoff_until,
                        tpu_backoff_until=tpu_backoff_until,
                        warm_tpu_sessions=warm_tpu_sessions,
                    )
                    if choice is None:
                        break
                    q_idx, acct = choice
                    spec = queue.pop(q_idx)
                    cpu_pref = _prefers_cpu_tier(spec)
                    total_active_now = sum(acct_counts.values())
                    prov_gpu_now = {
                        str(j.get("account") or "")
                        for j in active_jobs.values()
                        if str(j.get("gpu") or "") == "provisioning"
                        and not _prefers_cpu_tier(j.get("spec") or {})
                        and str(j.get("lane") or "") != "tpu"
                    }
                    prov_tpu_now = {
                        str(j.get("account") or "")
                        for j in active_jobs.values()
                        if str(j.get("gpu") or "") == "provisioning"
                        and str(j.get("lane") or "") == "tpu"
                    }
                    fresh_gpu_ok = (
                        acct not in prov_gpu_now
                        and total_active_now < MAX_CONCURRENT_VMS
                        and acct_counts.get(acct, 0) < MAX_PER_ACCOUNT
                        and now_disp >= backoff_until.get(acct, 0.0)
                    )
                    fresh_tpu_ok = (
                        acct not in prov_tpu_now
                        and total_active_now < MAX_CONCURRENT_VMS
                        and acct_counts.get(acct, 0) < MAX_PER_ACCOUNT
                        and now_disp >= tpu_backoff_until.get(acct, 0.0)
                    )
                    lane = _choose_dispatch_lane(
                        spec,
                        acct,
                        warm_sessions=warm_sessions,
                        warm_tpu_sessions=warm_tpu_sessions,
                        fresh_gpu_ok=fresh_gpu_ok,
                        fresh_tpu_ok=fresh_tpu_ok,
                    )
                    if lane == "tpu":
                        warm = _pop_warm_session(warm_tpu_sessions, acct)
                        reuse_existing = warm is not None
                        base_sess = str(spec["session_prefix"])
                        tpu_sess = base_sess if base_sess.endswith("-tpu") else f"{base_sess}-tpu"
                        sess = (
                            str(warm["session"])
                            if warm
                            else _allocate_unique_session_name(tpu_sess, acct, active_jobs, warm_sessions, warm_tpu_sessions)
                        )
                        tiers_ov = "V5E1" if now_disp < dead_v6e1_until.get(acct, 0.0) else "V6E1,V5E1"
                        keep_warm_flag = bool(spec.get("keep_warm", True))
                    elif lane == "cpu":
                        warm = None
                        reuse_existing = False
                        sess = _allocate_unique_session_name(str(spec["session_prefix"]), acct, active_jobs, warm_sessions, warm_tpu_sessions)
                        tiers_ov = _effective_tiers(spec, acct, dead_high_tiers_until, now_disp)
                        keep_warm_flag = False
                    else:
                        warm = _pop_warm_session(warm_sessions, acct)
                        reuse_existing = warm is not None
                        sess = (
                            str(warm["session"])
                            if warm
                            else _allocate_unique_session_name(str(spec["session_prefix"]), acct, active_jobs, warm_sessions, warm_tpu_sessions)
                        )
                        tiers_ov = _effective_tiers(spec, acct, dead_high_tiers_until, now_disp)
                        keep_warm_flag = bool(spec.get("keep_warm", True))
                    (REPO_ROOT / spec["local_dir"] / "eval_metrics.json").unlink(missing_ok=True)
                    register_node(graph, spec, status="running")
                    save_graph(graph)
                    render_graph_svg(graph)
                    proc, log_p, lf = _spawn_launcher(
                        account=acct,
                        session=sess,
                        spec=spec,
                        poll_interval=poll_interval,
                        attach_existing=False,
                        reuse_existing=reuse_existing,
                        keep_warm=keep_warm_flag,
                        tiers_override=tiers_ov,
                    )
                    active_jobs[spec["exp_id"]] = {
                        "spec": spec,
                        "account": acct,
                        "session": sess,
                        "gpu": str(warm.get("gpu") or "warm") if warm else "provisioning",
                        "lane": lane,
                        "proc": proc,
                        "log_path": log_p,
                        "lf": lf,
                        "started_at": _now_utc(),
                        "started_mono": now_disp,
                        "keep_warm": keep_warm_flag,
                        "attached": False,
                    }
                    if not reuse_existing:
                        acct_counts[acct] = acct_counts.get(acct, 0) + 1
                    state["active"][spec["exp_id"]] = {
                        "account": acct,
                        "session": sess,
                        "gpu": active_jobs[spec["exp_id"]]["gpu"],
                        "lane": lane,
                        "pid": proc.pid,
                    }
                    state["warm_sessions"] = {k: [e["session"] for e in v] for k, v in warm_sessions.items() if v}
                    state["warm_tpu_sessions"] = {k: [e["session"] for e in v] for k, v in warm_tpu_sessions.items() if v}
                    state["experiments_launched"] += 1
                    _save_state(state)
                    print(
                        f"[autoresearch-v3] DISPATCHED {spec['exp_id']} -> {acct}/{sess} "
                        f"({lane}:{'warm-reuse' if reuse_existing else tiers_ov}, CU={total_cu:.2f}) pid={proc.pid}",
                        flush=True,
                    )
                    time.sleep(10.0)

            stopped_warm = _cleanup_warm_sessions(
                warm_sessions,
                now_mono=time.monotonic(),
                max_idle_s=WARM_IDLE_TTL_S,
                force_all=(total_cu < min_cu_reserve),
            )
            stopped_warm_tpu = _cleanup_warm_sessions(
                warm_tpu_sessions,
                now_mono=time.monotonic(),
                max_idle_s=WARM_IDLE_TTL_S,
                force_all=(total_cu < min_cu_reserve),
            )
            if stopped_warm or stopped_warm_tpu:
                state["warm_sessions"] = {k: [e["session"] for e in v] for k, v in warm_sessions.items() if v}
                state["warm_tpu_sessions"] = {k: [e["session"] for e in v] for k, v in warm_tpu_sessions.items() if v}
                _save_state(state)
                print(f"[autoresearch-v3] Cleaned warm idle VMs: gpu={stopped_warm} tpu={stopped_warm_tpu}", flush=True)

            if not active_jobs and (
                total_cu < min_cu_reserve
                or state["experiments_launched"] >= int(args.max_experiments)
                or not queue
            ):
                print(f"[autoresearch-v3] Stopping loop (CU={total_cu:.2f}, launched={state['experiments_launched']})", flush=True)
                break

            if time.monotonic() - last_hb >= 300.0:
                last_hb = time.monotonic()
                state["last_heartbeat_utc"] = _now_utc()
                state["total_cu"] = total_cu
                _save_state(state)
                print(
                    f"[autoresearch-v3] Heartbeat {state['last_heartbeat_utc']} | CU={total_cu:.2f} | "
                    f"active={list(active_jobs.keys())} | done={state['experiments_completed']}",
                    flush=True,
                )
            time.sleep(15.0)

        _sync_cards_best_effort()
        state["status"] = "completed"
        state["finished_at"] = _now_utc()
        _save_state(state)
        return 0
    except Exception as exc:
        state["status"] = f"error: {exc}"
        state["finished_at"] = _now_utc()
        _save_state(state)
        raise
    finally:
        _cleanup_warm_sessions(warm_sessions, now_mono=time.monotonic(), force_all=True)
        _cleanup_warm_sessions(warm_tpu_sessions, now_mono=time.monotonic(), force_all=True)
        _release_pid_lock()


if __name__ == "__main__":
    raise SystemExit(main())
