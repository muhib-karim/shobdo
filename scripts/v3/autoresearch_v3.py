#!/usr/bin/env python3
"""Karpathy-style continuous autonomous research scheduler for Shobdo v3 on Colab GPUs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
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

STATE_DIR = Path("/tmp/shobdo-fleet/v3")
STATE_PATH = STATE_DIR / "autoresearch_v3_state.json"
PID_PATH = STATE_DIR / "autoresearch_v3.pid"
TSV_PATH = REPO_ROOT / "autoresearch" / "v3_results.tsv"
HF_TOKEN_PATH = Path("/home/ubuntu/.cache/huggingface/token")

MAX_CONCURRENT_VMS = 6
MAX_PER_ACCOUNT = 3
MIN_CU_RESERVE = 1800.0
DEFAULT_POLL_INTERVAL = 90
ALLOC_BACKOFF_S = 900.0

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


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _fetch_hf_json(repo_id: str, rel_path: str, local_dst: Path | None = None) -> dict[str, Any] | None:
    from huggingface_hub import hf_hub_download

    try:
        fp = Path(hf_hub_download(repo_id, rel_path, force_download=True, token=_hf_token()))
        data = json.loads(fp.read_text(encoding="utf-8"))
        if local_dst is not None:
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            local_dst.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        return data if isinstance(data, dict) else None
    except Exception:
        return None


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

    if exp.get("is_export"):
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
        return {
            "status": "CRASH",
            "primary_metric": "export_artifacts",
            "primary_val": "0",
            "step_or_epoch": "export",
            "secondary_summary": f"rc={rc}",
            "score": None,
            "promote": False,
            "fleurs_wer": None,
        }

    if track in ("asr_flagship", "asr_dialects", "asr_medium"):
        sc, ent = score_asr_composite(exp_data, mobile=False)
        root_sc, _ = score_asr_composite(root_data, mobile=False) if is_challenger else (prev_track_best, None)
        if sc is None or ent is None:
            return {
                "status": "CRASH",
                "primary_metric": "asr_composite_wer_pct",
                "primary_val": "n/a",
                "step_or_epoch": f"rc={rc}",
                "secondary_summary": "no_step_metrics",
                "score": None,
                "promote": False,
                "fleurs_wer": None,
            }
        m = ent.get("metrics") or {}
        fl = (m.get("fleurs_bn_test") or {}).get("wer_pct")
        sb = (m.get("subakko_bd_test") or {}).get("wer_pct")
        ns = (m.get("subakko_noisy_5db") or {}).get("wer_pct")
        b10 = (m.get("ben10_dialect_test") or {}).get("wer_pct")
        cv = (m.get("commonvoice_bn_test") or {}).get("wer_pct")
        sec = f"fleurs={fl};subak={sb};noisy={ns};ben10={b10};cv={cv}"
        margin = 0.15 if is_challenger else 0.01
        improved = (root_sc is None) or (sc + margin < root_sc)
        return {
            "status": "KEEP" if improved else "DISCARD",
            "primary_metric": "asr_composite_wer_pct",
            "primary_val": f"{sc:.2f}",
            "step_or_epoch": f"step_{ent.get('step')}",
            "secondary_summary": sec,
            "score": sc,
            "promote": bool(improved and is_challenger and track != "asr_medium"),
            "fleurs_wer": float(fl) if isinstance(fl, (int, float)) else None,
        }

    if track == "asr_mobile":
        sc, ent = score_asr_composite(exp_data, mobile=True)
        if sc is None or ent is None:
            return {
                "status": "CRASH",
                "primary_metric": "mobile_composite_wer_pct",
                "primary_val": "n/a",
                "step_or_epoch": f"rc={rc}",
                "secondary_summary": "no_step_metrics",
                "score": None,
                "promote": False,
                "fleurs_wer": None,
            }
        m = ent.get("metrics") or {}
        fl = (m.get("fleurs_bn_test") or {}).get("wer_pct")
        sb = (m.get("subakko_bd_test") or {}).get("wer_pct")
        ns = (m.get("subakko_noisy_5db") or {}).get("wer_pct")
        b10 = (m.get("ben10_dialect_test") or {}).get("wer_pct")
        sec = f"fleurs={fl};subak={sb};noisy={ns};ben10={b10}"
        improved = (prev_track_best is None) or (sc + 0.01 < prev_track_best)
        return {
            "status": "KEEP" if improved else "DISCARD",
            "primary_metric": "mobile_composite_wer_pct",
            "primary_val": f"{sc:.2f}",
            "step_or_epoch": f"step_{ent.get('step')}",
            "secondary_summary": sec,
            "score": sc,
            "promote": False,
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
    """Prioritized Karpathy hypothesis queue across ASR, Mobile Dictation, Doc-VLM, TTS, and Mobile Exports."""
    return [
        {
            "exp_id": "V3-ASR-002",
            "track": "asr_flagship",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-asr",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "hypothesis": "Continue Whisper-large-v3-turbo flagship LoRA to step 3500 with lr=1.2e-4 cosine decay",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--max-steps", "3500",
                "--max-minutes", "185",
                "--eval-every", "150",
                "--lr", "1.2e-4",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "15000",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.20",
                "--skip-initial-eval",
            ],
        },
        {
            "exp_id": "V3-MOB-002",
            "track": "asr_mobile",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-asr-mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_mobile",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "hypothesis": "Continue Whisper-small full FT to step 4000 at lr=3.5e-5 for offline mobile dictation",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--max-steps", "4000",
                "--max-minutes", "185",
                "--eval-every", "250",
                "--lr", "3.5e-5",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "15000",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.20",
                "--skip-initial-eval",
            ],
        },
        {
            "exp_id": "V3-TTS-003",
            "track": "tts",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-tts-17b",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v4_17b",
            "local_dir": "results/v3/tts_v4_17b",
            "script": "scripts/v3/train_tts_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.2,
            "hypothesis": "Train Qwen3-TTS-12Hz-1.7B-Base (auto-fallback 0.6B on T4) on 6k SUBAK + IndicTTS",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-tts",
                "--hf-subdir", "challengers/tts_v4_17b",
                "--base-model", "auto",
                "--lr", "3.0e-6",
                "--num-epochs", "2",
                "--max-minutes", "175",
                "--max-subak", "6000",
                "--max-subak-shards", "36",
                "--max-indictts", "2000",
                "--eval-every-opt-steps", "250",
            ],
        },
        {
            "exp_id": "V3-DOC-002",
            "track": "doc_v3",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-doc-htrd",
            "hf_repo": "muhib-karim/shobdo-v3-doc",
            "hf_subdir": "challengers/doc_v4_htrd_hires",
            "local_dir": "results/v3/doc_v4_htrd",
            "script": "scripts/v3/train_doc_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "hypothesis": "Warm-start Doc challenger from root with 75% handwriting weight + 602k px + 50 HTRd shards",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-doc",
                "--hf-subdir", "challengers/doc_v4_htrd_hires",
                "--base-model", "Qwen/Qwen3-VL-4B-Instruct",
                "--warm-start-root",
                "--htrd-weight", "0.75",
                "--max-pixels", "602112",
                "--max-htrd-shards", "50",
                "--max-bong-shards", "14",
                "--max-chaos-shards", "14",
                "--max-printed", "400",
                "--n-rx", "300",
                "--n-porcha", "300",
                "--n-doc", "150",
                "--max-steps", "1200",
                "--max-minutes", "185",
                "--eval-every", "150",
                "--eval-n", "15",
                "--eval-max-tokens", "1200",
                "--lr", "8.0e-5",
                "--task-balanced",
                "--skip-step0-eval",
            ],
        },
        {
            "exp_id": "V3-ASR-003",
            "track": "asr_dialects",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-asr-dial",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v4_dialect",
            "local_dir": "results/v3/asr_v4_dialect",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "hypothesis": "Dialect+noise challenger branching from root: ben10=0.40, specaug=0.65, noise=0.30, label_smooth=0.05",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v4_dialect",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--warm-start-root",
                "--source-weights", "ben10=0.40,subakko=0.30,common_voice=0.15,indictts=0.08,fleurs_train=0.07",
                "--specaug-prob", "0.65",
                "--noise-prob", "0.30",
                "--label-smoothing", "0.05",
                "--max-steps", "2000",
                "--max-minutes", "185",
                "--eval-every", "150",
                "--lr", "1.0e-4",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "15000",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
            ],
        },
        {
            "exp_id": "V3-ASR-004",
            "track": "asr_dialects",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-asr-r64",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v4_r64",
            "local_dir": "results/v3/asr_v4_r64",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "hypothesis": "High-capacity LoRA r=64 challenger with label_smoothing=0.05 on full ASR corpus",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v4_r64",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--lora-r", "64",
                "--lr", "1.2e-4",
                "--label-smoothing", "0.05",
                "--max-steps", "2500",
                "--max-minutes", "185",
                "--eval-every", "150",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "15000",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.20",
            ],
        },
        {
            "exp_id": "V3-MOB-003",
            "track": "asr_mobile",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-asr-mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_mobile",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "hypothesis": "Deep low-LR Whisper-small full FT polish (step 4000->6500, lr=1.5e-5, specaug=0.55)",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--max-steps", "6500",
                "--max-minutes", "185",
                "--eval-every", "250",
                "--lr", "1.5e-5",
                "--specaug-prob", "0.55",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "15000",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.20",
                "--skip-initial-eval",
            ],
        },
        {
            "exp_id": "V3-ASR-005",
            "track": "asr_flagship",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-asr",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "hypothesis": "Flagship Whisper-large-v3-turbo low-LR polish (to step 5500, lr=6.0e-5, label_smoothing=0.03)",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--max-steps", "5500",
                "--max-minutes", "185",
                "--eval-every", "150",
                "--lr", "6.0e-5",
                "--label-smoothing", "0.03",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "15000",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.20",
                "--skip-initial-eval",
            ],
        },
        {
            "exp_id": "V3-DOC-003",
            "track": "doc_v3",
            "preferred_account": "muhib",
            "session_prefix": "shobdo-v3-doc",
            "hf_repo": "muhib-karim/shobdo-v3-doc",
            "hf_subdir": "",
            "local_dir": "results/v3/doc",
            "script": "scripts/v3/train_doc_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "hypothesis": "Continue Doc-VLM root to step 1500 with htrd_weight=0.65 and lr=6.0e-5",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-doc",
                "--base-model", "Qwen/Qwen3-VL-4B-Instruct",
                "--max-steps", "1500",
                "--max-minutes", "185",
                "--eval-every", "150",
                "--htrd-weight", "0.65",
                "--max-htrd-shards", "45",
                "--max-bong-shards", "12",
                "--max-chaos-shards", "12",
                "--max-printed", "600",
                "--n-rx", "450",
                "--n-porcha", "450",
                "--n-doc", "200",
                "--eval-n", "15",
                "--eval-max-tokens", "1200",
                "--max-pixels", "451584",
                "--lr", "6.0e-5",
                "--task-balanced",
                "--skip-step0-eval",
            ],
        },
        {
            "exp_id": "V3-TTS-004",
            "track": "tts",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-tts-p2",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v4_polish2",
            "local_dir": "results/v3/tts_v4_polish2",
            "script": "scripts/v3/train_tts_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.2,
            "hypothesis": "Ultra-low-LR TTS polish (1.5e-6, eval every 200 opt steps) from best polish checkpoint",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-tts",
                "--hf-subdir", "challengers/tts_v4_polish2",
                "--base-model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                "--resume-hf",
                "--resume-subdir", "challengers/tts_v4_polish",
                "--lr", "1.5e-6",
                "--num-epochs", "2",
                "--max-minutes", "175",
                "--max-subak", "6000",
                "--max-subak-shards", "36",
                "--max-indictts", "2000",
                "--eval-every-opt-steps", "200",
            ],
        },
        {
            "exp_id": "V3-ASR-006",
            "track": "asr_medium",
            "preferred_account": "karim",
            "session_prefix": "shobdo-v3-asr-med",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v4_medium",
            "local_dir": "results/v3/asr_v4_medium",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_hours": 3.4,
            "hypothesis": "Explore Whisper-medium full fine-tune (769M) as balanced desktop/edge challenger",
            "args": [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v4_medium",
                "--base-model", "openai/whisper-medium",
                "--full-finetune",
                "--max-steps", "4000",
                "--max-minutes", "185",
                "--eval-every", "250",
                "--lr", "3.0e-5",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "15000",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.25",
            ],
        },
    ]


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
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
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
        "tiers": "H100,A100,G4,L4,T4-HM,T4",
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
            "hypothesis": "Adopted Wave-4 Whisper-large-v3-turbo flagship LoRA (440-tok BPE fix, source-balanced)",
        },
        ("karim", "shobdo-v3-asr-mobile"): {
            "exp_id": "V3-MOB-001",
            "track": "asr_mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_mobile",
            "script": "scripts/v3/train_asr_v3.py",
            "hypothesis": "Adopted Wave-4 Whisper-small full FT (conv1 dtype fix, 102k clean-room clips)",
        },
        ("muhib", "shobdo-v3-doc"): {
            "exp_id": "V3-DOC-001B",
            "track": "doc_v3",
            "hf_repo": "muhib-karim/shobdo-v3-doc",
            "hf_subdir": "",
            "local_dir": "results/v3/doc",
            "script": "scripts/v3/train_doc_v3.py",
            "hypothesis": "Adopted Wave-4 Qwen3-VL-4B Doc-VLM (55% handwriting balanced, 64 real shards)",
        },
        ("karim", "shobdo-v3-tts"): {
            "exp_id": "V3-TTS-002",
            "track": "tts",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v4_polish",
            "local_dir": "results/v3/tts_v4_polish",
            "script": "scripts/v3/train_tts_v3.py",
            "hypothesis": "Adopted Wave-4 TTS low-LR polish challenger (e1_s250 19.18% Shobdo RT-CER)",
        },
        ("muhib", "shobdo-v3-tts-scale"): {
            "exp_id": "V3-TTS-002B",
            "track": "tts",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v4_scale",
            "local_dir": "results/v3/tts_v4_scale",
            "script": "scripts/v3/train_tts_v3.py",
            "hypothesis": "Adopted Wave-4 TTS 10.5k-utterance scale challenger",
        },
    }


def _repo_target_key(job: dict[str, Any]) -> tuple[str, str]:
    return (str(job["hf_repo"]), str(job.get("hf_subdir") or "").strip("/"))


def _select_next_experiment(
    queue: list[dict[str, Any]],
    active_jobs: dict[str, dict[str, Any]],
    *,
    account_counts: dict[str, int],
    backoff_until: dict[str, float],
    now_mono: float,
) -> tuple[int, str] | None:
    """Pick the highest-priority non-conflicting experiment and target account."""
    active_targets = {_repo_target_key(j["spec"]) for j in active_jobs.values()}
    total_active = sum(account_counts.values())
    if total_active >= MAX_CONCURRENT_VMS or len(active_jobs) >= MAX_CONCURRENT_VMS:
        return None

    avail_accts = [
        a for a in ("muhib", "karim")
        if account_counts.get(a, 0) < MAX_PER_ACCOUNT and now_mono >= backoff_until.get(a, 0.0)
    ]
    if not avail_accts:
        return None

    for idx, spec in enumerate(queue):
        if _repo_target_key(spec) in active_targets:
            continue
        pref = str(spec.get("preferred_account") or "muhib")
        acct = pref if pref in avail_accts else avail_accts[0]
        return idx, acct
    return None


def _sync_cards_best_effort() -> None:
    try:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "publish_v3_cards.py"), "--fetch-hf", "--push"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        print(f"[autoresearch-v3] publish_v3_cards rc={res.returncode}", flush=True)
    except Exception as exc:
        print(f"[autoresearch-v3] publish_v3_cards warning: {exc}", flush=True)


def _spawn_launcher(
    *,
    account: str,
    session: str,
    spec: dict[str, Any],
    poll_interval: int,
    attach_existing: bool = False,
) -> tuple[subprocess.Popen[str], Path, Any]:
    log_path = STATE_DIR / f"ar_{spec['exp_id'].lower()}_{account}.log"
    cmd = [
        "nice", "-n", "19",
        sys.executable, "-u", str(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py"),
        "--account", account,
        "--session", session,
        "--script", str(spec["script"]),
        "--tiers", str(spec.get("tiers") or "H100,A100,G4,L4,T4-HM,T4"),
        "--out-dir", str(spec["local_dir"]),
        "--max-hours", str(spec.get("max_hours", 3.4)),
        "--poll-interval", str(poll_interval),
        "--max-vms", str(MAX_CONCURRENT_VMS + 1),
        *(["--attach-existing"] if attach_existing else []),
        "--",
        *list(spec.get("args") or []),
    ]
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT, text=True)
    return proc, log_path, lf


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


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adopt-active", action="store_true", help="Attach non-disruptively to live shobdo-* VMs first.")
    p.add_argument("--max-experiments", type=int, default=24)
    p.add_argument("--poll-interval", type=int, default=DEFAULT_POLL_INTERVAL)
    p.add_argument("--dry-run", action="store_true", help="Print research queue and exit without launching GPUs.")
    p.add_argument("--status", action="store_true", help="Show current autoresearch_v3 state and TSV ledger.")
    args = p.parse_args(argv)

    if args.status:
        return _print_status()

    queue = _build_research_queue()
    if args.dry_run:
        print(json.dumps({"queue_len": len(queue), "exp_ids": [q["exp_id"] for q in queue]}, indent=2))
        return 0

    poll_interval = max(60, int(args.poll_interval))
    _acquire_pid_lock()
    _ensure_tsv_header()

    state: dict[str, Any] = {
        "started_at": _now_utc(),
        "pid": os.getpid(),
        "max_experiments": int(args.max_experiments),
        "experiments_completed": 0,
        "experiments_launched": 0,
        "active": {},
        "track_bests": {},
        "exports": {"mobile": {}, "flagship": {}},
        "backoff_until_utc": {},
        "status": "running",
    }
    _save_state(state)

    active_jobs: dict[str, dict[str, Any]] = {}
    backoff_until: dict[str, float] = {"muhib": 0.0, "karim": 0.0}
    track_bests: dict[str, float] = {"asr_flagship": 40.21, "asr_mobile": 42.68, "doc_v3": 0.8989, "tts": 27.12}
    export_state: dict[str, dict[str, Any]] = {
        "mobile": {"last_wer": None, "done": False},
        "flagship": {"last_wer": None, "done": False},
    }
    cont_round = 0

    try:
        # Step 1: Adopt live shobdo-* Colab VMs without interrupting training
        if args.adopt_active:
            live = _find_active_shobdo_sessions()
            adopt_map = _adopt_mapping()
            print(f"[autoresearch-v3] Found {len(live)} live shobdo-* sessions: {sorted(live.keys())}", flush=True)
            for (acct, sess), gpu in sorted(live.items()):
                meta = adopt_map.get((acct, sess))
                if not meta:
                    continue
                spec = {
                    **meta,
                    "max_hours": 2.8,
                    "args": [],
                }
                proc, log_p, lf = _spawn_launcher(
                    account=acct,
                    session=sess,
                    spec=spec,
                    poll_interval=poll_interval,
                    attach_existing=True,
                )
                active_jobs[spec["exp_id"]] = {
                    "spec": spec,
                    "account": acct,
                    "session": sess,
                    "gpu": gpu,
                    "proc": proc,
                    "log_path": log_p,
                    "lf": lf,
                    "started_at": _now_utc(),
                }
                state["active"][spec["exp_id"]] = {"account": acct, "session": sess, "gpu": gpu, "pid": proc.pid}
                state["experiments_launched"] += 1
                _save_state(state)
                print(f"[autoresearch-v3] Adopted {spec['exp_id']} ({acct}/{sess}, gpu={gpu}) pid={proc.pid}", flush=True)
                time.sleep(5.0)

        last_hb = time.monotonic()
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

                log_tail = ""
                try:
                    log_tail = info["log_path"].read_text(encoding="utf-8", errors="replace")[-4000:]
                except Exception:
                    pass
                m_gpu = re.findall(r"\[v3-launch\]\s*GPU:\s*([^,\n]+)", log_tail)
                if m_gpu:
                    gpu_used = m_gpu[-1].strip()
                if rc != 0 and ("Allocation refused" in log_tail or "All requested tiers failed" in log_tail):
                    backoff_until[acct] = time.monotonic() + ALLOC_BACKOFF_S
                    state["backoff_until_utc"][acct] = _now_utc()
                    print(f"[autoresearch-v3] Account {acct} hit allocation cap; 15-min cooldown set", flush=True)

                _stop_session_safe(acct, sess)

                # Fetch fresh metrics from Hugging Face Hub
                subdir = str(spec.get("hf_subdir") or "").strip("/")
                if spec.get("is_export"):
                    exp_data = _fetch_hf_json(spec["hf_repo"], "offline_exports.json", REPO_ROOT / spec["local_dir"] / "offline_exports.json")
                    root_data = None
                else:
                    rel = f"{subdir}/eval_metrics.json" if subdir else "eval_metrics.json"
                    exp_data = _fetch_hf_json(spec["hf_repo"], rel, REPO_ROOT / spec["local_dir"] / "eval_metrics.json")
                    root_data = _fetch_hf_json(spec["hf_repo"], "eval_metrics.json") if subdir else exp_data

                track = str(spec["track"])
                outcome = evaluate_experiment_outcome(
                    spec, exp_data, root_data, track_bests.get(track), rc=rc
                )
                print(
                    f"[autoresearch-v3] FINISHED {eid} ({acct}/{sess}) rc={rc} -> {outcome['status']} "
                    f"{outcome['primary_metric']}={outcome['primary_val']}",
                    flush=True,
                )

                if outcome["status"] == "KEEP" and outcome["score"] is not None:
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

                # Auto-export checks
                fl_wer = outcome.get("fleurs_wer")
                if spec.get("is_export") and outcome["status"] == "KEEP":
                    kind_k = "mobile" if "mobile" in spec["hf_repo"] else "flagship"
                    export_state[kind_k]["done"] = True
                elif track == "asr_mobile" and fl_wer is not None and outcome["status"] == "KEEP":
                    prev_w = export_state["mobile"]["last_wer"]
                    if fl_wer <= 32.0 or prev_w is None or (prev_w - fl_wer) >= 2.0:
                        if not any(q.get("exp_id") == "V3-EXP-MOB" for q in queue):
                            export_state["mobile"]["last_wer"] = fl_wer
                            queue.insert(0, _make_export_job("mobile"))
                elif track in ("asr_flagship", "asr_dialects") and fl_wer is not None and outcome["status"] == "KEEP":
                    prev_w = export_state["flagship"]["last_wer"]
                    if fl_wer <= 25.0 or prev_w is None or (prev_w - fl_wer) >= 2.0:
                        if not any(q.get("exp_id") == "V3-EXP-FLAG" for q in queue):
                            export_state["flagship"]["last_wer"] = fl_wer
                            queue.insert(0, _make_export_job("flagship"))

                if outcome["status"] == "KEEP":
                    _sync_cards_best_effort()

                state["track_bests"] = dict(track_bests)
                state["exports"] = dict(export_state)
                _save_state(state)

            # Step 3: Fill open GPU slots asynchronously while CU >= MIN_CU_RESERVE
            total_cu, acct_counts = _get_account_status()
            state["total_cu"] = total_cu
            if (
                total_cu >= MIN_CU_RESERVE
                and state["experiments_launched"] < int(args.max_experiments)
            ):
                if not queue and len(active_jobs) < MAX_CONCURRENT_VMS:
                    # Enqueue guaranteed final mobile exports or continuous polish rounds
                    if not export_state["mobile"]["done"]:
                        queue.append(_make_export_job("mobile"))
                    elif not export_state["flagship"]["done"]:
                        queue.append(_make_export_job("flagship"))
                    else:
                        cont_round += 1
                        queue.extend([
                            {
                                **_build_research_queue()[0],
                                "exp_id": f"V3-ASR-C{cont_round}",
                                "hypothesis": f"Continuous ASR flagship convergence round {cont_round}",
                            },
                            {
                                **_build_research_queue()[1],
                                "exp_id": f"V3-MOB-C{cont_round}",
                                "hypothesis": f"Continuous ASR mobile convergence round {cont_round}",
                            },
                        ])

                while state["experiments_launched"] < int(args.max_experiments):
                    choice = _select_next_experiment(
                        queue,
                        active_jobs,
                        account_counts=acct_counts,
                        backoff_until=backoff_until,
                        now_mono=time.monotonic(),
                    )
                    if choice is None:
                        break
                    q_idx, acct = choice
                    spec = queue.pop(q_idx)
                    sess = str(spec["session_prefix"])
                    proc, log_p, lf = _spawn_launcher(
                        account=acct,
                        session=sess,
                        spec=spec,
                        poll_interval=poll_interval,
                        attach_existing=False,
                    )
                    active_jobs[spec["exp_id"]] = {
                        "spec": spec,
                        "account": acct,
                        "session": sess,
                        "gpu": "provisioning",
                        "proc": proc,
                        "log_path": log_p,
                        "lf": lf,
                        "started_at": _now_utc(),
                    }
                    acct_counts[acct] = acct_counts.get(acct, 0) + 1
                    state["active"][spec["exp_id"]] = {"account": acct, "session": sess, "gpu": "provisioning", "pid": proc.pid}
                    state["experiments_launched"] += 1
                    _save_state(state)
                    print(
                        f"[autoresearch-v3] DISPATCHED {spec['exp_id']} -> {acct}/{sess} (CU={total_cu:.2f}) pid={proc.pid}",
                        flush=True,
                    )
                    time.sleep(10.0)

            if not active_jobs and (
                total_cu < MIN_CU_RESERVE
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
        _release_pid_lock()


if __name__ == "__main__":
    raise SystemExit(main())
