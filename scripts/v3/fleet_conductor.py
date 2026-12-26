#!/usr/bin/env python3
"""Autonomous multi-wave Colab GPU fleet conductor for Shobdo v3 training, promotion, and mobile exports."""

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
HF_TOKEN_PATH = Path("/home/ubuntu/.cache/huggingface/token")
STATE_DIR = Path("/tmp/shobdo-fleet/v3")
STATE_PATH = STATE_DIR / "conductor_state.json"
PID_PATH = STATE_DIR / "conductor.pid"

MAX_CONCURRENT_VMS = 6
MIN_CU_TO_CHAIN = 1800.0
DEFAULT_POLL_INTERVAL = 90


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hf_token() -> str:
    if not HF_TOKEN_PATH.is_file():
        raise SystemExit(f"Missing HF token file: {HF_TOKEN_PATH}")
    tok = HF_TOKEN_PATH.read_text(encoding="utf-8").strip()
    if not tok:
        raise SystemExit("Empty HF token file")
    return tok


def _get_total_cu() -> float:
    res = subprocess.run(["colab", "accounts"], capture_output=True, text=True, timeout=30)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    m = re.search(r"TOTAL:\s*([0-9]+(?:\.[0-9]+)?)\s*CU", out)
    return float(m.group(1)) if m else 0.0


def _stop_owned_shobdo_vms() -> None:
    """Stop only shobdo-* VMs if any remain orphaned; never touch foreign VMs."""
    from scripts.v3.launch_v3_job import _load_fleet_endpoint_map, _parse_owned_sessions, _colab_env

    ep_map = _load_fleet_endpoint_map(STATE_DIR)
    for acct in ("muhib", "karim"):
        sr = subprocess.run(["colab", "--account", acct, "sessions"], env=_colab_env(acct), capture_output=True, text=True, timeout=30)
        owned = _parse_owned_sessions((sr.stdout or "") + "\n" + (sr.stderr or ""), ep_map)
        for sess in owned:
            cfg_p = STATE_DIR / f"{acct}_{sess}.json"
            cmd = ["timeout", "35", "colab", "--account", acct]
            if cfg_p.is_file():
                cmd.extend(["--config", str(cfg_p)])
            cmd.extend(["stop", "-s", sess])
            subprocess.run(cmd, env=_colab_env(acct), capture_output=True, text=True, check=False)


def _acquire_pid_lock() -> None:
    """Prevent duplicate local conductor daemons while cleaning up stale PID files."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if PID_PATH.is_file():
        raw = PID_PATH.read_text(encoding="utf-8").strip()
        if raw.isdigit():
            old_pid = int(raw)
            if old_pid != os.getpid():
                try:
                    os.kill(old_pid, 0)
                    cmdline_p = Path(f"/proc/{old_pid}/cmdline")
                    cmdline = cmdline_p.read_text(encoding="utf-8", errors="replace").replace("\x00", " ") if cmdline_p.is_file() else ""
                    if "fleet_conductor.py" in cmdline:
                        raise SystemExit(f"Another fleet_conductor.py is already running (pid={old_pid})")
                except ProcessLookupError:
                    pass
                except PermissionError:
                    raise SystemExit(f"Another fleet_conductor.py is already running (pid={old_pid})")
    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")


def _release_pid_lock() -> None:
    """Remove PID lock file if owned by the current process."""
    try:
        if PID_PATH.is_file() and PID_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_PATH.unlink(missing_ok=True)
    except Exception:
        pass


def _find_active_shobdo_sessions() -> set[tuple[str, str]]:
    """Return active (account, session_name) pairs strictly for shobdo-* VMs."""
    from scripts.v3.launch_v3_job import _colab_env, _load_fleet_endpoint_map, _parse_owned_sessions

    ep_map = _load_fleet_endpoint_map(STATE_DIR)
    active: set[tuple[str, str]] = set()
    for acct in ("muhib", "karim"):
        sr = subprocess.run(["colab", "--account", acct, "sessions"], env=_colab_env(acct), capture_output=True, text=True, timeout=30)
        for sess in _parse_owned_sessions((sr.stdout or "") + "\n" + (sr.stderr or ""), ep_map):
            if sess.startswith("shobdo-"):
                active.add((acct, sess))
    return active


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


def _best_asr_wer(metrics_data: dict[str, Any] | None, split: str = "fleurs_bn_test") -> float | None:
    if not isinstance(metrics_data, dict):
        return None
    vals: list[float] = []
    for ent in metrics_data.get("history") or []:
        if not isinstance(ent, dict):
            continue
        m = (ent.get("metrics") or {}).get(split) or {}
        if isinstance(m.get("wer_pct"), (int, float)):
            vals.append(float(m["wer_pct"]))
    if not vals:
        m_lat = ((metrics_data.get("latest") or {}).get("metrics") or {}).get(split) or {}
        if isinstance(m_lat.get("wer_pct"), (int, float)):
            vals.append(float(m_lat["wer_pct"]))
    return min(vals) if vals else None


def _best_asr_mean_wer(metrics_data: dict[str, Any] | None) -> tuple[float | None, dict[str, Any] | None]:
    if not isinstance(metrics_data, dict):
        return None, None
    splits = ("fleurs_bn_test", "subakko_bd_test", "ben10_dialect_test")
    best_score: float | None = None
    best_ent: dict[str, Any] | None = None
    for ent in metrics_data.get("history") or []:
        if not isinstance(ent, dict) or int(ent.get("step") or 0) <= 0:
            continue
        m = ent.get("metrics") or {}
        wers = [float((m.get(s) or {}).get("wer_pct")) for s in splits if isinstance((m.get(s) or {}).get("wer_pct"), (int, float))]
        if len(wers) == len(splits):
            mean_w = sum(wers) / len(wers)
            if best_score is None or mean_w < best_score:
                best_score = mean_w
                best_ent = ent
    return best_score, best_ent


def _best_doc_metrics(metrics_data: dict[str, Any] | None) -> tuple[float | None, float | None, int]:
    if not isinstance(metrics_data, dict):
        return None, None, 0
    step = int(metrics_data.get("step") or 0)
    best_htrd: float | None = None
    best_brand: float | None = None
    for ent in metrics_data.get("history") or []:
        if not isinstance(ent, dict):
            continue
        m = ent.get("metrics") or {}
        ht = (m.get("bn_htrd_real_test") or {}).get("cer_pct")
        br = (m.get("bd_prescription_test") or {}).get("brand_f1")
        if isinstance(ht, (int, float)):
            best_htrd = float(ht) if best_htrd is None else min(best_htrd, float(ht))
        if isinstance(br, (int, float)):
            best_brand = float(br) if best_brand is None else max(best_brand, float(br))
    return best_htrd, best_brand, step


def _best_tts_entry(metrics_data: dict[str, Any] | None) -> tuple[float | None, float | None, dict[str, Any] | None]:
    if not isinstance(metrics_data, dict):
        return None, None, None
    best_cer: float | None = None
    best_shobdo: float | None = None
    best_ent: dict[str, Any] | None = None
    for ent in metrics_data.get("history") or []:
        if not isinstance(ent, dict):
            continue
        ep = ent.get("epoch")
        if isinstance(ep, (int, float)) and float(ep) <= 0.0:
            continue
        m = ent.get("metrics") or {}
        cer = m.get("roundtrip_cer_pct")
        scer = m.get("shobdo_asr_cer_pct")
        if isinstance(cer, (int, float)):
            c_val = float(cer)
            s_val = float(scer) if isinstance(scer, (int, float)) else 999.0
            if best_cer is None or (c_val < best_cer) or (c_val == best_cer and s_val < (best_shobdo or 999.0)):
                best_cer = c_val
                best_shobdo = float(scer) if isinstance(scer, (int, float)) else None
                best_ent = ent
    return best_cer, best_shobdo, best_ent


def _track_converged(track_id: str, data: dict[str, Any] | None) -> tuple[bool, str]:
    if not data:
        return False, "no_metrics"
    if track_id == "asr_flagship":
        step = int(data.get("step") or 0)
        fl = _best_asr_wer(data, "fleurs_bn_test")
        sb = _best_asr_wer(data, "subakko_bd_test")
        if step >= 3500:
            return True, f"step={step}>=3500"
        if fl is not None and sb is not None and fl <= 18.0 and sb <= 16.0:
            return True, f"converged fleurs={fl:.2f} subak={sb:.2f}"
        return False, f"step={step} fleurs={fl} subak={sb}"
    if track_id == "asr_mobile":
        step = int(data.get("step") or 0)
        fl = _best_asr_wer(data, "fleurs_bn_test")
        sb = _best_asr_wer(data, "subakko_bd_test")
        if step >= 4000:
            return True, f"step={step}>=4000"
        if fl is not None and sb is not None and fl <= 22.0 and sb <= 20.0:
            return True, f"converged fleurs={fl:.2f} subak={sb:.2f}"
        return False, f"step={step} fleurs={fl} subak={sb}"
    if track_id == "asr_dialects":
        step = int(data.get("step") or 0)
        fl = _best_asr_wer(data, "fleurs_bn_test")
        b10 = _best_asr_wer(data, "ben10_dialect_test")
        if step >= 2500:
            return True, f"step={step}>=2500"
        if fl is not None and b10 is not None and fl <= 18.0 and b10 <= 45.0:
            return True, f"converged fleurs={fl:.2f} ben10={b10:.2f}"
        return False, f"step={step} fleurs={fl} ben10={b10}"
    if track_id == "doc_v3":
        ht, br, step = _best_doc_metrics(data)
        if step >= 1500:
            return True, f"step={step}>=1500"
        if ht is not None and br is not None and ht <= 35.0 and br >= 0.98:
            return True, f"converged htrd_cer={ht:.2f} brand_f1={br:.4f}"
        return False, f"step={step} htrd_cer={ht} brand_f1={br}"
    if track_id in ("tts_polish", "tts_scale"):
        c_cer, _c_scer, _ent = _best_tts_entry(data)
        lat_ep = (data.get("latest") or {}).get("epoch")
        if isinstance(lat_ep, (int, float)) and float(lat_ep) >= 2.0:
            return True, f"finished epoch={lat_ep} best_cer={c_cer}"
        if c_cer is not None and c_cer <= 28.0:
            return True, f"converged best_cer={c_cer:.2f}"
        return False, f"epoch={lat_ep} best_cer={c_cer}"
    return False, "continue"


def _build_track_specs() -> list[dict[str, Any]]:
    return [
        {
            "id": "asr_flagship",
            "account": "muhib",
            "session": "shobdo-v3-asr",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "",
            "local_dir": "results/v3/asr",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_waves": 3,
            "max_hours": 3.4,
            "args_fn": lambda w, _d: [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--max-steps", "3500",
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
                *(["--skip-initial-eval"] if w >= 2 else []),
            ],
        },
        {
            "id": "asr_mobile",
            "account": "karim",
            "session": "shobdo-v3-asr-mobile",
            "hf_repo": "muhib-karim/shobdo-v3-asr-mobile",
            "hf_subdir": "",
            "local_dir": "results/v3/asr_mobile",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_waves": 3,
            "max_hours": 3.4,
            "args_fn": lambda w, _d: [
                "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                "--base-model", "openai/whisper-small",
                "--full-finetune",
                "--max-steps", "4000",
                "--max-minutes", "185",
                "--eval-every", "250",
                "--max-subak-shards", "47",
                "--max-indictts", "10000",
                "--max-ben10", "10000",
                "--max-cv", "15000",
                "--eval-n", "100",
                "--include-fleurs-train",
                "--source-balanced",
                "--noise-prob", "0.20",
                *(["--skip-initial-eval"] if w >= 2 else []),
            ],
        },
        {
            "id": "doc_v3",
            "account": "muhib",
            "session": "shobdo-v3-doc",
            "hf_repo": "muhib-karim/shobdo-v3-doc",
            "hf_subdir": "",
            "local_dir": "results/v3/doc",
            "script": "scripts/v3/train_doc_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_waves": 3,
            "max_hours": 3.4,
            "args_fn": lambda _w, _d: [
                "--hf-repo", "muhib-karim/shobdo-v3-doc",
                "--base-model", "Qwen/Qwen3-VL-4B-Instruct",
                "--max-steps", "1500",
                "--max-minutes", "185",
                "--eval-every", "150",
                "--max-htrd-shards", "40",
                "--max-bong-shards", "12",
                "--max-chaos-shards", "12",
                "--max-printed", "600",
                "--n-rx", "450",
                "--n-porcha", "450",
                "--n-doc", "200",
                "--eval-n", "15",
                "--eval-max-tokens", "1200",
                "--max-pixels", "451584",
                "--task-balanced",
                "--skip-step0-eval",
            ],
        },
        {
            "id": "tts_polish",
            "account": "karim",
            "session": "shobdo-v3-tts",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v4_polish",
            "local_dir": "results/v3/tts_v4_polish",
            "script": "scripts/v3/train_tts_v3.py",
            "tiers": "H100,A100,G4,L4,T4-HM,T4",
            "max_waves": 2,
            "max_hours": 3.4,
            "args_fn": lambda w, _d: [
                "--hf-repo", "muhib-karim/shobdo-v3-tts",
                "--hf-subdir", "challengers/tts_v4_polish",
                "--base-model", "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                "--resume-hf",
                *(["--resume-subdir", "challengers/tts_v4_polish", "--lr", "2.0e-6"] if w >= 2 else ["--lr", "3.0e-6"]),
                "--num-epochs", "2",
                "--max-minutes", "185",
                "--max-subak", "5500",
                "--max-subak-shards", "30",
                "--max-indictts", "1500",
                "--eval-every-opt-steps", "250",
            ],
        },
        {
            "id": "tts_scale",
            "account": "muhib",
            "session": "shobdo-v3-tts-scale",
            "hf_repo": "muhib-karim/shobdo-v3-tts",
            "hf_subdir": "challengers/tts_v4_scale",
            "local_dir": "results/v3/tts_v4_scale",
            "script": "scripts/v3/train_tts_v3.py",
            "tiers": "H100,A100,G4,L4,T4,T4-HM",
            "max_waves": 2,
            "max_hours": 3.4,
            "args_fn": lambda w, d: [
                "--hf-repo", "muhib-karim/shobdo-v3-tts",
                "--hf-subdir", "challengers/tts_v4_scale",
                "--base-model", str((d or {}).get("base_model") or "auto") if w >= 2 else "auto",
                *(["--resume-hf", "--resume-subdir", "challengers/tts_v4_scale", "--lr", "2.5e-6"] if w >= 2 else ["--lr", "4.5e-6"]),
                "--num-epochs", "2",
                "--max-minutes", "185",
                "--max-subak", "8000",
                "--max-subak-shards", "47",
                "--max-indictts", "2500",
                "--eval-every-opt-steps", "300",
            ],
        },
        {
            "id": "asr_dialects",
            "account": "karim",
            "session": "shobdo-v3-asr-dialects",
            "hf_repo": "muhib-karim/shobdo-v3-asr",
            "hf_subdir": "challengers/asr_v4_r64",
            "local_dir": "results/v3/asr_v4_r64",
            "script": "scripts/v3/train_asr_v3.py",
            "tiers": "H100,A100,G4,L4,T4,T4-HM",
            "max_waves": 2,
            "max_hours": 3.4,
            "args_fn": lambda w, _d: [
                "--hf-repo", "muhib-karim/shobdo-v3-asr",
                "--hf-subdir", "challengers/asr_v4_r64",
                "--base-model", "openai/whisper-large-v3-turbo",
                "--lora-r", "64",
                "--lr", "1.0e-4",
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
                *(["--skip-initial-eval"] if w >= 2 else []),
            ],
        },
    ]


def _save_state(state: dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _run_job_batch(jobs: list[dict[str, Any]], *, poll_interval: int, state: dict[str, Any], phase_label: str) -> dict[str, int]:
    """Launch up to 6 jobs staggered cleanly under nice -n 19 and wait for all to finish."""
    if not jobs:
        return {}
    procs: list[tuple[dict[str, Any], subprocess.Popen[str], Path, Any]] = []
    # Alternate accounts so muhib and karim calls stay evenly spaced
    by_acct = {"muhib": [j for j in jobs if j["account"] == "muhib"], "karim": [j for j in jobs if j["account"] == "karim"]}
    ordered: list[dict[str, Any]] = []
    for idx in range(max(len(by_acct["muhib"]), len(by_acct["karim"]))):
        if idx < len(by_acct["muhib"]):
            ordered.append(by_acct["muhib"][idx])
        if idx < len(by_acct["karim"]):
            ordered.append(by_acct["karim"][idx])

    for i, job in enumerate(ordered):
        log_path = STATE_DIR / f"{phase_label}_{job['id']}.log"
        cmd = [
            "nice", "-n", "19",
            sys.executable, "-u", str(REPO_ROOT / "scripts" / "v3" / "launch_v3_job.py"),
            "--account", job["account"],
            "--session", job["session"],
            "--script", job["script"],
            "--tiers", job["tiers"],
            "--out-dir", job["local_dir"],
            "--max-hours", str(job["max_hours"]),
            "--poll-interval", str(poll_interval),
            "--max-vms", "7",
            *(["--attach-existing"] if job.get("attach_existing") else []),
            "--", *job["extra_args"],
        ]
        lf = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT, text=True)
        procs.append((job, proc, log_path, lf))
        print(f"[conductor] Launched {phase_label}/{job['id']} ({job['account']}/{job['session']}) pid={proc.pid} log={log_path}", flush=True)
        state["active_jobs"][job["id"]] = {"account": job["account"], "session": job["session"], "pid": proc.pid, "log": str(log_path), "started_at": _now_utc()}
        _save_state(state)
        if i + 1 < len(ordered):
            time.sleep(15.0)

    rcs: dict[str, int] = {}
    remaining = list(procs)
    last_hb = time.monotonic()
    while remaining:
        next_rem = []
        for job, proc, log_path, lf in remaining:
            rc = proc.poll()
            if rc is not None:
                lf.close()
                rcs[job["id"]] = int(rc)
                state["active_jobs"].pop(job["id"], None)
                state["last_rcs"][job["id"]] = int(rc)
                _save_state(state)
                print(f"[conductor] Finished {phase_label}/{job['id']} rc={rc}", flush=True)
            else:
                next_rem.append((job, proc, log_path, lf))
        remaining = next_rem
        if remaining:
            if time.monotonic() - last_hb >= 300.0:
                last_hb = time.monotonic()
                cu = _get_total_cu()
                state["last_heartbeat_utc"] = _now_utc()
                state["total_cu"] = cu
                _save_state(state)
                print(f"[conductor] Heartbeat {_now_utc()} | CU={cu:.2f} | running={[j['id'] for j, _, _, _ in remaining]}", flush=True)
            time.sleep(15.0)
    return rcs


def _promote_hf_subdir(repo_id: str, subdir: str, extra_meta: dict[str, Any], commit_msg: str) -> str | None:
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi

    tok = _hf_token()
    api = HfApi(token=tok)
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
        ops.append(CommitOperationAdd(path_in_repo="eval_metrics.json", path_or_fileobj=json.dumps(patched, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")))
    if not ops:
        return None
    ci = api.create_commit(repo_id=repo_id, operations=ops, commit_message=commit_msg)
    return str(getattr(ci, "commit_url", "") or getattr(ci, "oid", ""))


def _maybe_promote_asr() -> None:
    root_m = _fetch_hf_json("muhib-karim/shobdo-v3-asr", "eval_metrics.json", REPO_ROOT / "results/v3/asr/eval_metrics.json")
    chal_m = _fetch_hf_json("muhib-karim/shobdo-v3-asr", "challengers/asr_v4_r64/eval_metrics.json", REPO_ROOT / "results/v3/asr_v4_r64/eval_metrics.json")
    r_score, _ = _best_asr_mean_wer(root_m)
    c_score, c_ent = _best_asr_mean_wer(chal_m)
    print(f"[conductor] ASR tournament: root_mean_wer={r_score} vs asr_v4_r64_mean_wer={c_score}", flush=True)
    if c_score is not None and (r_score is None or c_score + 0.05 < r_score):
        url = _promote_hf_subdir(
            "muhib-karim/shobdo-v3-asr",
            "challengers/asr_v4_r64",
            {"tournament_mean_wer_pct": round(c_score, 3), "promoted_step": (c_ent or {}).get("step")},
            f"Promote challengers/asr_v4_r64 (mean WER {c_score:.2f}% vs root {r_score})",
        )
        print(f"[conductor] Promoted challengers/asr_v4_r64 -> muhib-karim/shobdo-v3-asr root: {url}", flush=True)
        _fetch_hf_json("muhib-karim/shobdo-v3-asr", "eval_metrics.json", REPO_ROOT / "results/v3/asr/eval_metrics.json")


def _maybe_promote_tts() -> None:
    root_m = _fetch_hf_json("muhib-karim/shobdo-v3-tts", "eval_metrics.json", REPO_ROOT / "results/v3/tts/eval_metrics.json")
    r_cer, r_scer, _ = _best_tts_entry(root_m)
    best_cand: tuple[float, float, str] | None = None
    for sub, ldir in (("challengers/tts_v4_polish", "results/v3/tts_v4_polish"), ("challengers/tts_v4_scale", "results/v3/tts_v4_scale")):
        cm = _fetch_hf_json("muhib-karim/shobdo-v3-tts", f"{sub}/eval_metrics.json", REPO_ROOT / ldir / "eval_metrics.json")
        c_cer, c_scer, _ = _best_tts_entry(cm)
        print(f"[conductor] TTS candidate {sub}: whisper_cer={c_cer} shobdo_cer={c_scer}", flush=True)
        if c_cer is None:
            continue
        if r_scer is not None and c_scer is not None and c_scer > r_scer + 5.0:
            continue
        cand = (c_cer, c_scer or 999.0, sub)
        if best_cand is None or cand < best_cand:
            best_cand = cand
    if best_cand is not None and (r_cer is None or best_cand[0] + 0.05 < r_cer):
        url = _promote_hf_subdir(
            "muhib-karim/shobdo-v3-tts",
            best_cand[2],
            {"tournament_whisper_cer_pct": round(best_cand[0], 2)},
            f"Promote {best_cand[2]} -> root (Whisper RT-CER {best_cand[0]:.2f}% vs {r_cer}%)",
        )
        print(f"[conductor] Promoted {best_cand[2]} -> muhib-karim/shobdo-v3-tts root: {url}", flush=True)
        _fetch_hf_json("muhib-karim/shobdo-v3-tts", "eval_metrics.json", REPO_ROOT / "results/v3/tts/eval_metrics.json")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-waves", type=int, default=3)
    p.add_argument("--poll-interval", type=int, default=DEFAULT_POLL_INTERVAL)
    p.add_argument("--skip-exports", action="store_true")
    p.add_argument("--adopt-active", action="store_true", help="Adopt currently running shobdo-* Wave-1 VMs via --attach-existing before chaining remaining waves.")
    args = p.parse_args(argv)

    poll_interval = max(60, int(args.poll_interval))
    specs = _build_track_specs()
    state: dict[str, Any] = {
        "started_at": _now_utc(),
        "max_waves": args.max_waves,
        "poll_interval": poll_interval,
        "wave": 0,
        "tracks": {s["id"]: {"waves_done": 0, "converged": False, "note": "pending"} for s in specs},
        "active_jobs": {},
        "last_rcs": {},
        "exports": {},
        "status": "running",
    }
    _acquire_pid_lock()
    _save_state(state)

    try:
        start_wave = 1
        if args.adopt_active:
            live_pairs = _find_active_shobdo_sessions()
            adopt_batch = [
                {
                    **s,
                    "attach_existing": True,
                    "max_hours": 2.6,
                    "extra_args": s["args_fn"](1, None),
                }
                for s in specs
                if (s["account"], s["session"]) in live_pairs
            ]
            if adopt_batch:
                cu_adopt = _get_total_cu()
                state["wave"] = 1
                state["total_cu"] = cu_adopt
                _save_state(state)
                print(
                    f"[conductor] === ADOPTING WAVE 1 | CU={cu_adopt:.2f} | Attaching to {len(adopt_batch)} live shobdo-* GPUs ===",
                    flush=True,
                )
                rcs = _run_job_batch(adopt_batch, poll_interval=poll_interval, state=state, phase_label="wave1_adopted")
                for job in adopt_batch:
                    tid = job["id"]
                    tstate = state["tracks"][tid]
                    if rcs.get(tid, 1) == 0:
                        tstate["waves_done"] += 1
                    hf_rel = f"{job['hf_subdir']}/eval_metrics.json" if job["hf_subdir"] else "eval_metrics.json"
                    hf_data = _fetch_hf_json(job["hf_repo"], hf_rel, REPO_ROOT / job["local_dir"] / "eval_metrics.json")
                    conv, note = _track_converged(tid, hf_data)
                    tstate["converged"] = conv
                    tstate["note"] = note
                _save_state(state)
                _stop_owned_shobdo_vms()
                start_wave = 2

        for wave in range(start_wave, max(1, args.max_waves) + 1):
            cu = _get_total_cu()
            state["wave"] = wave
            state["total_cu"] = cu
            _save_state(state)
            if cu < MIN_CU_TO_CHAIN:
                print(f"[conductor] Stopping wave chaining: CU={cu:.2f} < {MIN_CU_TO_CHAIN}", flush=True)
                break

            batch: list[dict[str, Any]] = []
            for s in specs:
                tid = s["id"]
                tstate = state["tracks"][tid]
                if tstate["converged"] or tstate["waves_done"] >= s["max_waves"]:
                    continue
                hf_data = _fetch_hf_json(s["hf_repo"], f"{s['hf_subdir']}/eval_metrics.json" if s["hf_subdir"] else "eval_metrics.json")
                if wave >= 2:
                    conv, note = _track_converged(tid, hf_data)
                    tstate["note"] = note
                    if conv:
                        tstate["converged"] = True
                        print(f"[conductor] Skipping {tid}: {note}", flush=True)
                        continue
                batch.append({
                    **s,
                    "extra_args": s["args_fn"](wave, hf_data),
                })

            if not batch:
                print("[conductor] All training tracks converged or hit max waves!", flush=True)
                break

            batch = batch[:MAX_CONCURRENT_VMS]
            print(f"[conductor] === WAVE {wave}/{args.max_waves} | CU={cu:.2f} | Launching {len(batch)} GPUs ===", flush=True)
            rcs = _run_job_batch(batch, poll_interval=poll_interval, state=state, phase_label=f"wave{wave}")
            for job in batch:
                tid = job["id"]
                tstate = state["tracks"][tid]
                if rcs.get(tid, 1) == 0:
                    tstate["waves_done"] += 1
                hf_rel = f"{job['hf_subdir']}/eval_metrics.json" if job["hf_subdir"] else "eval_metrics.json"
                hf_data = _fetch_hf_json(job["hf_repo"], hf_rel, REPO_ROOT / job["local_dir"] / "eval_metrics.json")
                conv, note = _track_converged(tid, hf_data)
                tstate["converged"] = conv
                tstate["note"] = note
            _save_state(state)
            _stop_owned_shobdo_vms()

        # Phase 2: ASR & TTS Server-Side Tournament Promotions
        _maybe_promote_asr()
        _maybe_promote_tts()
        _fetch_hf_json("muhib-karim/shobdo-v3-doc", "eval_metrics.json", REPO_ROOT / "results/v3/doc/eval_metrics.json")
        _fetch_hf_json("muhib-karim/shobdo-v3-asr-mobile", "eval_metrics.json", REPO_ROOT / "results/v3/asr_mobile/eval_metrics.json")

        # Phase 3: Colab-Side Offline Mobile & Desktop Exports
        cu_exp = _get_total_cu()
        export_script = REPO_ROOT / "scripts" / "v3" / "export_asr_mobile.py"
        if not args.skip_exports and export_script.is_file() and cu_exp >= MIN_CU_TO_CHAIN:
            print(f"[conductor] === PHASE 3 EXPORTS | CU={cu_exp:.2f} ===", flush=True)
            export_jobs = [
                {
                    "id": "export_flagship",
                    "account": "muhib",
                    "session": "shobdo-v3-export-flagship",
                    "local_dir": "results/v3/asr_export_flagship",
                    "script": "scripts/v3/export_asr_mobile.py",
                    "tiers": "H100,A100,G4,L4,T4-HM,T4",
                    "max_hours": 1.5,
                    "extra_args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr",
                        "--base-model", "openai/whisper-large-v3-turbo",
                        "--mode", "lora",
                        "--quant-types", "q4_k,q5_0,q8_0",
                        "--upload-merged",
                    ],
                },
                {
                    "id": "export_mobile",
                    "account": "karim",
                    "session": "shobdo-v3-export-mobile",
                    "local_dir": "results/v3/asr_export_mobile",
                    "script": "scripts/v3/export_asr_mobile.py",
                    "tiers": "H100,A100,G4,L4,T4-HM,T4",
                    "max_hours": 1.5,
                    "extra_args": [
                        "--hf-repo", "muhib-karim/shobdo-v3-asr-mobile",
                        "--base-model", "openai/whisper-small",
                        "--mode", "full",
                        "--quant-types", "q4_k,q5_0,q8_0",
                    ],
                },
            ]
            exp_rcs = _run_job_batch(export_jobs, poll_interval=poll_interval, state=state, phase_label="exports")
            state["exports"] = exp_rcs
            _fetch_hf_json("muhib-karim/shobdo-v3-asr", "offline_exports.json", REPO_ROOT / "results/v3/asr/offline_exports.json")
            _fetch_hf_json("muhib-karim/shobdo-v3-asr-mobile", "offline_exports.json", REPO_ROOT / "results/v3/asr_mobile/offline_exports.json")
        else:
            print(f"[conductor] Skipping exports (skip={args.skip_exports}, exists={export_script.is_file()}, cu={cu_exp:.2f})", flush=True)

        _stop_owned_shobdo_vms()

        # Phase 4: Best-effort model card sync across all HF repos
        try:
            pub_res = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "v3" / "publish_v3_cards.py"), "--fetch-hf", "--push"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            print(f"[conductor] Phase 4 publish_v3_cards rc={pub_res.returncode}", flush=True)
            if pub_res.returncode != 0:
                print((pub_res.stderr or pub_res.stdout or "")[-500:], flush=True)
        except Exception as pub_exc:
            print(f"[conductor] Phase 4 publish_v3_cards skipped: {pub_exc}", flush=True)

        state["finished_at"] = _now_utc()
        state["total_cu"] = _get_total_cu()
        state["status"] = "completed"
        _save_state(state)
        print(f"[conductor] ALL DONE | CU={state['total_cu']:.2f}", flush=True)
        return 0
    except Exception as exc:
        _stop_owned_shobdo_vms()
        state["finished_at"] = _now_utc()
        state["status"] = f"error: {exc}"
        _save_state(state)
        raise
    finally:
        _release_pid_lock()


if __name__ == "__main__":
    raise SystemExit(main())
