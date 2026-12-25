#!/usr/bin/env python3
"""Safe, resilient Colab GPU launcher for Shobdo v3 with strict slot & CU guardrails."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_TOKEN_PATH = Path("/home/ubuntu/.cache/huggingface/token")
MAX_TOTAL_SHOBDO_VMS = 8
MIN_RESERVE_FLOOR_CU = 1000.0
DEFAULT_POLL_INTERVAL_S = 60


def _colab_env(account: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "55"
    if account:
        env["COLAB_ACCOUNT"] = account
    return env


def _load_fleet_endpoint_map(cfg_dir: Path) -> dict[str, str]:
    """Map active Colab endpoint IDs from local /tmp/shobdo-fleet/v3/*.json to shobdo-* session names."""
    mapping: dict[str, str] = {}
    if not cfg_dir.is_dir():
        return mapping
    for jp in sorted(cfg_dir.glob("*.json")):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for sess_name, entry in data.items():
            if not isinstance(entry, dict) or not str(sess_name).startswith("shobdo-"):
                continue
            ep = str(entry.get("endpoint") or "").strip()
            if ep:
                mapping[ep] = str(sess_name)
    return mapping


def _parse_owned_sessions(stdout: str, endpoint_map: dict[str, str] | None = None, prefix: str = "shobdo-") -> list[str]:
    owned: list[str] = []
    seen: set[str] = set()
    ep_map = endpoint_map or {}
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("[colab]") or line.startswith("Run ") or line.startswith("To silence"):
            continue
        if line.upper().startswith("NAME ") or set(line) <= set("-=+ "):
            continue
        parts = line.split()
        tok = parts[0]
        if tok.startswith("[") and tok.endswith("]"):
            tok = tok[1:-1]
        matched: str | None = None
        if tok.startswith(prefix):
            matched = tok
        elif tok == "?" and len(parts) >= 2 and parts[1] in ep_map:
            matched = ep_map[parts[1]]
        if matched and matched not in seen:
            seen.add(matched)
            owned.append(matched)
    return owned


def _run_colab_preflight(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout: int = 45,
    attempts: int = 3,
) -> subprocess.CompletedProcess[str]:
    """Run a pre-flight Colab CLI probe with bounded retries on transient timeouts or errors."""
    last_res: subprocess.CompletedProcess[str] | None = None
    total = max(1, int(attempts))
    for attempt in range(1, total + 1):
        try:
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
            if res.returncode == 0:
                return res
            last_res = res
        except subprocess.TimeoutExpired:
            if attempt >= total:
                raise
        if attempt < total:
            time.sleep(min(10.0, 4.0 * attempt))
    assert last_res is not None
    return last_res


def _effective_max_vms(requested: int) -> int:
    """Honor SHOBDO_MAX_CONCURRENT_VMS (default 8) while clamping the requested VM cap."""
    env_raw = os.environ.get("SHOBDO_MAX_CONCURRENT_VMS", "").strip()
    limit = 8
    if env_raw:
        try:
            limit = max(1, min(16, int(float(env_raw))))
        except ValueError:
            limit = 8
    return max(1, min(limit, int(requested)))


def check_fleet_safety(
    config_path: Path | None = None,
    cfg_dir: Path | None = None,
    max_vms: int = MAX_TOTAL_SHOBDO_VMS,
) -> tuple[float, list[str]]:
    """Enforce >= 1000 CU reserve floor and <= max_vms (default 7) active shobdo-* sessions across both accounts."""
    cap = _effective_max_vms(max_vms)
    acc_res = _run_colab_preflight(["colab", "accounts"], env=_colab_env())
    acc_out = acc_res.stdout + "\n" + acc_res.stderr
    m = re.search(r"TOTAL:\s*([0-9]+(?:\.[0-9]+)?)\s*CU", acc_out)
    total_cu = float(m.group(1)) if m else 0.0
    reserve_floor = float(os.environ.get("SHOBDO_MIN_CU_RESERVE", str(MIN_RESERVE_FLOOR_CU)))
    if total_cu < reserve_floor:
        raise RuntimeError(f"CU safety check failed: total={total_cu:.2f} < {reserve_floor}")

    fleet_dir = cfg_dir or Path("/tmp/shobdo-fleet/v3")
    ep_map = _load_fleet_endpoint_map(fleet_dir)
    owned_all: list[str] = []
    seen: set[str] = set()
    for acct in ("muhib", "karim"):
        cmd = ["colab", "--account", acct, "sessions"]
        sr = _run_colab_preflight(cmd, env=_colab_env(acct))
        for name in _parse_owned_sessions(sr.stdout + "\n" + sr.stderr, ep_map):
            if name not in seen:
                seen.add(name)
                owned_all.append(name)
    if len(owned_all) > cap:
        raise RuntimeError(f"VM cap safety check failed: {len(owned_all)} > {cap} shobdo-* VMs active: {owned_all}")
    return total_cu, owned_all


def build_source_bundle(out_tar: Path) -> Path:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    include_dirs = ("shobdo_v3", "shobdo_norm", "scripts/v3")
    extra_files = ("docs/samples/audio/voice_bd_female.wav",)
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in include_dirs:
            src = REPO_ROOT / rel
            if not src.exists():
                continue
            for p in sorted(src.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))
        for rel in extra_files:
            fp = REPO_ROOT / rel
            if fp.is_file():
                tf.add(fp, arcname=rel)
    return out_tar


def _tier_flags(tier: str) -> tuple[list[str], int]:
    t = tier.strip().upper()
    if t == "CPU-HM":
        return ["--high-mem"], 45
    if t == "CPU":
        return [], 45
    if t == "T4-HM":
        return ["--gpu", "T4", "--high-mem"], 75
    if t in ("G4-HM", "A100-HM", "H100-HM"):
        return ["--gpu", t[:-3], "--high-mem"], 150
    if t == "T4":
        return ["--gpu", "T4"], 45
    if t in ("L4", "G4", "A100", "H100"):
        return ["--gpu", t], 150
    if t == "V5E1":
        return ["--tpu", "v5e1"], 300
    if t == "V6E1":
        return ["--tpu", "v6e1"], 240
    raise ValueError(f"Unsupported tier: {tier!r}")


def _expand_tier_list(tiers_csv: str) -> list[str]:
    """Expand A100 to probe standard and --high-mem shapes while omitting invalid H100-HM/G4-HM."""
    raw = [t.strip() for t in str(tiers_csv or "").split(",") if t.strip()]
    present = {t.upper() for t in raw}
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        u = item.upper()
        candidates = [u, f"{u}-HM"] if (u == "A100" and "A100-HM" not in present) else [item]
        for cand in candidates:
            cu = cand.upper()
            if cu not in seen:
                seen.add(cu)
                out.append(cand)
    return out


def _tier_variant(tier: str) -> str:
    t = tier.strip().upper()
    if t in ("V5E1", "V6E1", "TPU"):
        return "TPU"
    if t in ("CPU", "CPU-HM"):
        return "DEFAULT"
    return "GPU"


def _tier_alloc_env(env: dict[str, str], tier: str, timeout_s: int) -> dict[str, str]:
    """Configure per-tier Colab CLI request timeouts and POST reconciliation retries."""
    tier_env = dict(env)
    t = tier.strip().upper()
    if _tier_variant(tier) == "TPU":
        tier_env["COLAB_CLI_REQUEST_TIMEOUT"] = "105"
        tier_env["COLAB_CLI_ASSIGN_RETRIES"] = "2"
        tier_env["COLAB_CLI_RETRY_BACKOFF"] = "15"
    elif t in ("H100", "G4", "A100", "A100-HM", "L4") and int(timeout_s) >= 90:
        tier_env["COLAB_CLI_REQUEST_TIMEOUT"] = "65"
        tier_env["COLAB_CLI_ASSIGN_RETRIES"] = "1"
        tier_env["COLAB_CLI_RETRY_BACKOFF"] = "10"
    else:
        tier_env["COLAB_CLI_REQUEST_TIMEOUT"] = str(max(55, int(timeout_s) - 15))
        tier_env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    return tier_env


def _list_account_endpoints(account: str, env: dict[str, str], variant: str | None = None) -> set[str]:
    """List active Colab endpoint IDs on an account, optionally filtered by runtime variant."""
    eps: set[str] = set()
    try:
        res = subprocess.run(
            ["timeout", "25", "colab", "--account", account, "sessions"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return eps
    if res.returncode != 0:
        return eps
    want_var = f"variant: {variant.strip().lower()}" if variant else None
    for raw in ((res.stdout or "") + "\n" + (res.stderr or "")).splitlines():
        line = raw.strip()
        if not line.startswith("[") or line.startswith("[colab]"):
            continue
        if want_var and want_var not in line.lower():
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1]:
            eps.add(parts[1].strip())
    return eps


def _cleanup_timed_out_orphans(
    account: str,
    tier: str,
    before_eps: set[str],
    cfg_dir: Path,
    env: dict[str, str],
    settle_s: float = 30.0,
) -> list[str]:
    """Stop any newly appeared endpoint left orphaned after a timed-out `colab new`."""
    if settle_s > 0:
        time.sleep(settle_s)
    variant = _tier_variant(tier)
    after_eps = _list_account_endpoints(account, env, variant=None)
    known_eps = set(_load_fleet_endpoint_map(cfg_dir).keys())
    want_prefix = "tpu-" if variant == "TPU" else ("gpu-" if variant == "GPU" else "m-s-")
    orphans = sorted(
        ep for ep in (after_eps - set(before_eps) - known_eps)
        if ep.startswith(want_prefix)
    )
    cleaned: list[str] = []
    for ep in orphans:
        subprocess.run(
            ["timeout", "30", "colab", "--account", account, "stop", "-s", ep],
            env=env,
            capture_output=True,
            check=False,
        )
        print(f"[v3-launch] Cleaned up orphaned timed-out endpoint {account}/{ep}", flush=True)
        cleaned.append(ep)
    return cleaned


def _probe_remote_attach(base: list[str], session: str, env: dict[str, str]) -> dict[str, Any] | None:
    """Read-only probe of an already-running remote /content/v3_run.pid without disturbing it."""
    probe_py = (
        "import json, os\n"
        "from pathlib import Path\n"
        "pidp = Path('/content/v3_run.pid')\n"
        "rcp = Path('/content/v3_run.rc')\n"
        "logp = Path('/content/v3_run.log')\n"
        "pid_s = pidp.read_text().strip() if pidp.is_file() else ''\n"
        "alive = False\n"
        "if pid_s.isdigit():\n"
        "    try:\n"
        "        os.kill(int(pid_s), 0)\n"
        "        alive = True\n"
        "    except Exception:\n"
        "        alive = False\n"
        "rc = None\n"
        "if rcp.is_file():\n"
        "    try:\n"
        "        rc = int(rcp.read_text().strip())\n"
        "    except Exception:\n"
        "        rc = None\n"
        "size = logp.stat().st_size if logp.is_file() else 0\n"
        "print('ATTACH_JSON:' + json.dumps({'alive': alive, 'pid': pid_s, 'rc': rc, 'size': size}))\n"
    )
    for attempt in range(3):
        res = subprocess.run(
            ["timeout", "45", *base, "exec", "-s", session, "--timeout", "35"],
            env=env, input=probe_py, capture_output=True, text=True, check=False,
        )
        if res.returncode == 0:
            for ln in (res.stdout or "").splitlines():
                if ln.startswith("ATTACH_JSON:"):
                    try:
                        data = json.loads(ln[len("ATTACH_JSON:"):])
                        if isinstance(data, dict):
                            return data
                    except Exception:
                        pass
        else:
            lines = [ln.strip() for ln in ((res.stderr or "") + "\n" + (res.stdout or "")).splitlines() if ln.strip()]
            err_snippet = (lines[-1] if lines else "")[:160]
            print(f"[v3-launch] Attach probe attempt {attempt + 1}/3 rc={res.returncode}: {err_snippet}", flush=True)
        if attempt < 2:
            time.sleep(4)
    return None


def _probe_remote_reuse(
    base: list[str],
    session: str,
    env: dict[str, str],
    *,
    attempts: int = 3,
) -> bool:
    """Probe an existing warm Colab VM for reuse with retries against transient rc=124 timeouts."""
    max_tries = max(1, int(attempts))
    for attempt in range(max_tries):
        res = subprocess.run(
            ["timeout", "35", *base, "exec", "-s", session, "--timeout", "28"],
            env=env,
            input="print('REUSE_OK')\n",
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and "REUSE_OK" in (res.stdout or ""):
            return True
        combined = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()
        lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
        err_snippet = (lines[-1] if lines else "")[:160]
        print(
            f"[v3-launch] Reuse probe attempt {attempt + 1}/{max_tries} rc={res.returncode}: {err_snippet}",
            flush=True,
        )
        low = combined.lower()
        if "not found" in low or "no active session" in low:
            break
        if attempt < max_tries - 1:
            time.sleep(4)
    return False


def _effective_max_hours(
    requested_hours: float,
    extra_args: list[str],
    *,
    eval_headroom_minutes: float = 45.0,
) -> float:
    """Ensure wall-clock budget leaves headroom after --max-minutes for final eval and HF upload."""
    base_hours = float(requested_hours)
    max_minutes: float | None = None
    tokens = [str(tok) for tok in extra_args]
    for idx, tok in enumerate(tokens):
        raw_val: str | None = None
        if tok == "--max-minutes" and idx + 1 < len(tokens):
            raw_val = tokens[idx + 1]
        elif tok.startswith("--max-minutes="):
            raw_val = tok.split("=", 1)[1]
        if raw_val is not None:
            try:
                parsed = float(raw_val)
                if math.isfinite(parsed) and parsed > 0.0:
                    max_minutes = parsed
            except ValueError:
                pass
    if max_minutes is None:
        return base_hours
    min_hours = round((max_minutes + float(eval_headroom_minutes)) / 60.0, 2)
    return max(base_hours, min_hours)


def _is_tpu_tier_spec(tiers_csv: str, session_name: str = "") -> bool:
    if any(
        t.strip().upper().startswith(("V5", "V6", "TPU"))
        for t in str(tiers_csv or "").split(",")
        if t.strip()
    ):
        return True
    tokens = [tok for tok in re.split(r"[-_]+", str(session_name or "").lower()) if tok]
    return "tpu" in tokens


def _should_grant_eval_grace(
    now_mono: float,
    deadline_mono: float,
    grace_deadline_mono: float,
    last_progress_mono: float,
    *,
    active_window_s: float = 600.0,
) -> bool:
    """Allow bounded grace past max_hours when the remote job is actively emitting final eval/upload logs."""
    return (
        now_mono >= deadline_mono
        and now_mono < grace_deadline_mono
        and (now_mono - last_progress_mono) <= active_window_s
    )


def _eval_grace_minutes(is_tpu: bool) -> float:
    """Return bounded active-progress eval/upload grace past max_hours (120m on TPU CPU eval, 45m otherwise)."""
    return 120.0 if bool(is_tpu) else 45.0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--account", required=True, choices=("muhib", "karim"))
    p.add_argument("--session", required=True)
    p.add_argument("--script", required=True, help="Repo-relative path to remote training script.")
    p.add_argument("--tiers", default="H100,G4,A100,L4,T4-HM,T4")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--max-hours", type=float, default=6.0)
    p.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_S, help="Seconds between remote log polls (default: 60, minimum: 30)")
    p.add_argument("--max-vms", type=int, default=MAX_TOTAL_SHOBDO_VMS, help="Max active shobdo-* VMs across both accounts (capped by SHOBDO_MAX_CONCURRENT_VMS, default 8).")
    p.add_argument("--reuse-existing", action="store_true", help="Reuse live existing session from cfg if responsive.")
    p.add_argument("--attach-existing", action="store_true", help="Attach cleanly to an already-running remote /content/v3_run.pid without interrupting or overwriting it.")
    p.add_argument("--keep-warm", action="store_true", help="Keep Colab VM running on clean exit (rc=0) for immediate warm reuse by the next job.")
    p.add_argument("--stall-minutes", type=float, default=45.0, help="Stop and fail if remote log emits zero new bytes for this many minutes (0 disables).")
    p.add_argument("extra_args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    max_vms = _effective_max_vms(args.max_vms)

    extra = list(args.extra_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    is_tpu = _is_tpu_tier_spec(args.tiers, args.session)
    headroom_min = 75.0 if is_tpu else 45.0
    effective_max_hours = _effective_max_hours(args.max_hours, extra, eval_headroom_minutes=headroom_min)

    if not args.session.startswith("shobdo-"):
        raise SystemExit(f"Refusing non-shobdo session name: {args.session!r}")
    if not HF_TOKEN_PATH.is_file():
        raise SystemExit(f"Missing HF token file: {HF_TOKEN_PATH}")
    hf_tok = HF_TOKEN_PATH.read_text(encoding="utf-8").strip()
    if not hf_tok:
        raise SystemExit("Empty HF token file")

    cfg_dir = Path("/tmp/shobdo-fleet/v3")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / f"{args.account}_{args.session}.json"
    out_dir = REPO_ROOT / args.out_dir if not args.out_dir.is_absolute() else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    total_cu, owned = check_fleet_safety(cfg_path, cfg_dir=cfg_dir, max_vms=max_vms)
    print(f"[v3-launch] Pre-flight OK | total_cu={total_cu:.2f} | active_shobdo={len(owned)}/{max_vms} ({owned})", flush=True)

    base = ["colab", "--account", args.account, "--config", str(cfg_path)]
    env = _colab_env(args.account)
    allocated_tier = None
    stop_requested = False
    keep_vm_warm = False
    attached_mode = False
    attached_offset = 0
    attached_rc: int | None = None

    if args.attach_existing and cfg_path.is_file():
        print(f"[v3-launch] Probing existing session {args.account}/{args.session} for non-disruptive attach...", flush=True)
        info = _probe_remote_attach(base, args.session, env)
        if isinstance(info, dict) and info.get("rc") is not None:
            allocated_tier = "ATTACHED"
            attached_mode = True
            attached_rc = int(info["rc"])
            print(f"[v3-launch] Attached to finished remote job (rc={attached_rc}).", flush=True)
        elif isinstance(info, dict) and info.get("alive") is True:
            allocated_tier = "ATTACHED"
            attached_mode = True
            attached_offset = max(0, int(info.get("size", 0)) - 4096)
            print(f"[v3-launch] Attached cleanly to live remote pid={info.get('pid')} (offset={attached_offset}).", flush=True)
        elif args.session in owned:
            allocated_tier = "ATTACHED"
            attached_mode = True
            attached_offset = 0
            print("[v3-launch] Session is live on Colab (probe transient); attaching directly to poll loop.", flush=True)
        else:
            print("[v3-launch] No active remote job to attach; falling back to fresh launch.", flush=True)

    if allocated_tier is None and args.reuse_existing and cfg_path.is_file():
        print(f"[v3-launch] Probing existing session {args.account}/{args.session} for reuse...", flush=True)
        if _probe_remote_reuse(base, args.session, env):
            allocated_tier = "REUSED"
            print(f"[v3-launch] Reusing active {args.account}/{args.session} immediately!", flush=True)
        else:
            print("[v3-launch] Reuse probe failed after retries; resetting session...", flush=True)

    if allocated_tier is None:
        if args.session in owned or cfg_path.is_file():
            subprocess.run(["timeout", "30", *base, "stop", "-s", args.session], env=env, capture_output=True, check=False)
            _, owned = check_fleet_safety(cfg_path, cfg_dir=cfg_dir, max_vms=max_vms)
        if len(owned) >= max_vms:
            raise SystemExit(f"Refusing launch: {len(owned)} >= {max_vms} shobdo-* VMs active: {owned}")

    tar_path = build_source_bundle(Path(f"/tmp/shobdo_v3_bundle_{args.session}.tar.gz"))
    print(f"[v3-launch] Built bundle {tar_path} ({tar_path.stat().st_size:,} B)", flush=True)

    def _stop_session() -> None:
        nonlocal stop_requested
        if stop_requested:
            return
        stop_requested = True
        print(f"[v3-launch] Stopping {args.account}/{args.session}...", flush=True)
        subprocess.run(["timeout", "40", *base, "stop", "-s", args.session], env=env, check=False)

    def _on_sig(signum, _frame):
        print(f"[v3-launch] Caught signal {signum}; cleaning up VM...", flush=True)
        _stop_session()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    try:
        if allocated_tier is None:
            alloc_summary: list[str] = []
            for tier in _expand_tier_list(args.tiers):
                flags, tmo = _tier_flags(tier)
                before_eps = _list_account_endpoints(args.account, env, variant=None)
                tier_env = _tier_alloc_env(env, tier, tmo)
                print(f"[v3-launch] Trying {args.account}/{args.session} tier={tier} (timeout={tmo}s)...", flush=True)
                res = subprocess.run(
                    ["timeout", str(tmo), *base, "new", "-s", args.session, *flags],
                    env=tier_env, capture_output=True, text=True, check=False,
                )
                if res.returncode == 0:
                    allocated_tier = tier
                    print(f"[v3-launch] Provisioned {args.session} on tier={tier}", flush=True)
                    break
                err_raw = (res.stdout or "") + "\n" + (res.stderr or "")
                err_tail = err_raw.strip().splitlines()
                print(f"[v3-launch] Tier {tier} unavailable (rc={res.returncode}): {err_tail[-1] if err_tail else ''}", flush=True)
                low_err = err_raw.lower()
                is_timeout = (res.returncode == 124) or ("timed out" in low_err)
                if is_timeout:
                    alloc_summary.append(f"{tier}=timeout")
                    # Ensure a late-arriving assignment isn't left behind (named or orphaned)
                    subprocess.run(["timeout", "20", *base, "stop", "-s", args.session], env=env, capture_output=True, check=False)
                    _cleanup_timed_out_orphans(args.account, tier, before_eps, cfg_dir, env)
                elif "503" in low_err or "502" in low_err or "504" in low_err or "service unavailable" in low_err:
                    alloc_summary.append(f"{tier}=503")
                elif "precondition" in low_err or "allocation refused" in low_err or "412" in low_err:
                    alloc_summary.append(f"{tier}=412")
                else:
                    alloc_summary.append(f"{tier}=rc{res.returncode}")

        if not allocated_tier:
            print(f"[v3-launch] Allocation summary for {args.account}/{args.session}: {', '.join(alloc_summary)}", flush=True)
            raise RuntimeError(f"All requested tiers failed for {args.session}: {args.tiers}")

        if not attached_mode:
            # Verify hardware (retry briefly for fresh High-RAM kernel warmup) + upload bundle + inject HF token securely
            tier_u = str(allocated_tier).upper()
            first_req_tier = next((t.strip().upper() for t in args.tiers.split(",") if t.strip()), "")
            is_cpu_tier = tier_u in ("CPU-HM", "CPU") or (tier_u == "REUSED" and first_req_tier in ("CPU-HM", "CPU"))
            is_tpu_tier = tier_u in ("V5E1", "V6E1") or (tier_u == "REUSED" and first_req_tier in ("V5E1", "V6E1"))
            if is_cpu_tier:
                probe_input = (
                    "import os; "
                    "print('CPU:', os.cpu_count(), 'cores | RAM_GB:', "
                    "round(os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/1e9, 1))\n"
                )
            elif is_tpu_tier:
                probe_input = (
                    "import importlib.util, os; "
                    "has_tt = importlib.util.find_spec('torch_tpu') is not None; "
                    "t_name = os.environ.get('TPU_ACCELERATOR_TYPE') or os.environ.get('TPU_NAME') or "
                    + repr(tier_u)
                    + "; "
                    "print('TPU:', t_name, '| torch_tpu=' + str(has_tt), '| PJRT_DEVICE=' + str(os.environ.get('PJRT_DEVICE', '')), '| CPU:', os.cpu_count(), '| RAM_GB:', "
                    "round(os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/1e9, 1))\n"
                )
            else:
                probe_input = (
                    "import os, subprocess; "
                    "print('GPU:', subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip(), "
                    "'| RAM_GB:', round(os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/1e9, 1))\n"
                )
            gpu_probe = None
            for attempt in range(1, 3):
                gpu_probe = subprocess.run(
                    ["timeout", "65", *base, "exec", "-s", args.session, "--timeout", "45"],
                    env=env,
                    input=probe_input,
                    capture_output=True, text=True, check=False,
                )
                if gpu_probe.returncode == 0:
                    break
                print(f"[v3-launch] Kernel warmup probe {attempt}/2 rc={gpu_probe.returncode}; retrying...", flush=True)
                time.sleep(4)
            if gpu_probe is None or gpu_probe.returncode != 0:
                kind_lbl = "CPU" if is_cpu_tier else ("TPU" if is_tpu_tier else "GPU")
                raise RuntimeError(f"{kind_lbl} kernel probe failed rc={gpu_probe.returncode if gpu_probe else -1}: {(gpu_probe.stderr if gpu_probe else '')[:300]}")
            print(f"[v3-launch] {gpu_probe.stdout.strip()}", flush=True)

            subprocess.run(["timeout", "60", *base, "upload", "-s", args.session, str(tar_path), "/content/v3_src.tar.gz"], env=env, check=True)

            extra_json = json.dumps(extra)
            tok_repr = repr(hf_tok)
            script_repr = repr(args.script)
            def _build_launch_py(*, fresh: bool) -> str:
                pre = (
                    "import json, os, shlex, subprocess, tarfile, time\n"
                    "from pathlib import Path\n"
                    "_already = False\n"
                )
                if fresh:
                    pre += (
                        "for p in ('/content/v3_run.log', '/content/v3_run.rc', '/content/v3_run.pid', '/content/v3_out/eval_metrics.json'):\n"
                        "    Path(p).unlink(missing_ok=True)\n"
                    )
                else:
                    pre += (
                        "_pid_p = Path('/content/v3_run.pid')\n"
                        "if _pid_p.exists() and not Path('/content/v3_run.rc').exists():\n"
                        "    try:\n"
                        "        _cand = int(_pid_p.read_text().strip())\n"
                        "        os.kill(_cand, 0)\n"
                        "        _already = True\n"
                        "        print(f'DETACHED_ALREADY_RUNNING pid={_cand}')\n"
                        "    except Exception:\n"
                        "        _already = False\n"
                    )
                return pre + (
                    "if not _already:\n"
                    "    for _stale_p in ('/content/v3_run.log', '/content/v3_run.rc', '/content/v3_run.pid', '/content/v3_out/eval_metrics.json'):\n"
                    "        Path(_stale_p).unlink(missing_ok=True)\n"
                    "    (Path.home() / '.cache' / 'huggingface' / 'token').unlink(missing_ok=True)\n"
                    "    tok_p = Path('/content/.shobdo_hf_token')\n"
                    f"    tok_p.write_text({tok_repr}, encoding='utf-8')\n"
                    "    os.chmod(tok_p, 0o600)\n"
                    "    repo = Path('/content/shobdo')\n"
                    "    repo.mkdir(parents=True, exist_ok=True)\n"
                    "    with tarfile.open('/content/v3_src.tar.gz', 'r:gz') as tf:\n"
                    "        tf.extractall(repo)\n"
                    f"    extra = json.loads({extra_json!r})\n"
                    "    cmd_args = ' '.join(shlex.quote(str(x)) for x in extra)\n"
                    "    wrapper = Path('/content/launch_v3.sh')\n"
                    f"    script_path = '/content/shobdo/' + {script_repr}\n"
                    "    tpu_env_lines = ''\n"
                    f"    if {is_tpu_tier!r}:\n"
                    "        _tpu_keys = ('PJRT_DEVICE', 'XRT_TPU_CONFIG', 'TPU_ACCELERATOR_TYPE', 'TPU_CHIPS_PER_HOST_BOUNDS', 'TPU_NAME', 'COLAB_TPU_ADDR', 'LIBTPU_INIT_ARGS')\n"
                    "        _exports = []\n"
                    "        for _k in _tpu_keys:\n"
                    "            _v = os.environ.get(_k)\n"
                    "            if _k == 'PJRT_DEVICE' and not _v:\n"
                    "                _v = 'TPU'\n"
                    "            if _v:\n"
                    "                _exports.append(f'export {_k}={shlex.quote(_v)}')\n"
                    "        if _exports:\n"
                    "            tpu_env_lines = '\\n'.join(_exports) + '\\n'\n"
                    "    wrapper.write_text(\n"
                    "        '#!/usr/bin/env bash\\n'\n"
                    "        'export PYTHONPATH=/content/shobdo\\n'\n"
                    "        'export PYTHONUNBUFFERED=1\\n'\n"
                    "        'export HF_HUB_DISABLE_PROGRESS_BARS=1\\n'\n"
                    "        'export HF_HUB_DISABLE_XET=1\\n'\n"
                    "        'export USE_TF=0\\n'\n"
                    "        'export TRANSFORMERS_NO_TF=1\\n'\n"
                    "        'export USE_FLAX=0\\n'\n"
                    "        'export USE_JAX=0\\n'\n"
                    "        'export TRANSFORMERS_NO_FLAX=1\\n'\n"
                    "        'export TRANSFORMERS_NO_JAX=1\\n'\n"
                    "        'export USE_TORCH=1\\n'\n"
                    "        'export TF_CPP_MIN_LOG_LEVEL=3\\n'\n"
                    "        + tpu_env_lines +\n"
                    "        'export SHOBDO_HF_TOKEN_FILE=/content/.shobdo_hf_token\\n'\n"
                    "        'export HF_TOKEN=\"$(cat /content/.shobdo_hf_token)\"\\n'\n"
                    "        'export HUGGINGFACE_HUB_TOKEN=\"$HF_TOKEN\"\\n'\n"
                    "        'python3 -c \"import ml_dtypes; assert tuple(int(x) for x in ml_dtypes.__version__.split(chr(46))[:2]) >= (0, 5)\" 2>/dev/null || pip install -q --upgrade \"ml_dtypes>=0.5\" || true\\n'\n"
                    "        f'python3 -u {script_path} {cmd_args}\\n'\n"
                    "        'rc=$?\\n'\n"
                    "        'echo $rc > /content/v3_run.rc\\n'\n"
                    "        'exit $rc\\n',\n"
                    "        encoding='utf-8',\n"
                    "    )\n"
                    "    os.chmod(wrapper, 0o755)\n"
                    "    subprocess.Popen('nohup /content/launch_v3.sh > /content/v3_run.log 2>&1 < /dev/null & echo $! > /content/v3_run.pid', shell=True)\n"
                    "    time.sleep(1)\n"
                    "    print('DETACHED_STARTED pid=' + (Path('/content/v3_run.pid').read_text().strip() if Path('/content/v3_run.pid').exists() else '?'))\n"
                )

            launch_cmd = ["timeout", "60", *base, "exec", "-s", args.session, "--timeout", "45"]
            lp: subprocess.CompletedProcess[str] | None = None
            for attempt in range(3):
                lp = subprocess.run(
                    launch_cmd,
                    env=env,
                    input=_build_launch_py(fresh=(attempt == 0)),
                    capture_output=True,
                    text=True,
                )
                if lp.returncode == 0:
                    break
                print(f"[v3-launch] Detached launch attempt {attempt + 1}/3 failed rc={lp.returncode}; retrying...", flush=True)
                if attempt < 2:
                    time.sleep(5)
            if lp is None or lp.returncode != 0:
                raise subprocess.CalledProcessError(
                    lp.returncode if lp is not None else 1,
                    launch_cmd,
                    output=lp.stdout if lp is not None else "",
                    stderr=lp.stderr if lp is not None else "",
                )
            print(f"[v3-launch] {lp.stdout.strip()}", flush=True)

        # Poll remote log incrementally until /content/v3_run.rc, unexpected process death, stall, or max_hours
        poll_interval = max(30.0, float(args.poll_interval))
        offset = attached_offset
        consecutive_errs = 0
        dead_pid_polls = 0
        last_progress_mono = time.monotonic()
        deadline = time.monotonic() + effective_max_hours * 3600.0
        grace_min = _eval_grace_minutes(is_tpu)
        grace_deadline = deadline + grace_min * 60.0
        grace_logged = False
        remote_rc: int | None = attached_rc
        while remote_rc is None:
            now_m = time.monotonic()
            if now_m >= deadline:
                if _should_grant_eval_grace(now_m, deadline, grace_deadline, last_progress_mono):
                    if not grace_logged:
                        print(
                            f"[v3-launch] Reached max_hours={effective_max_hours} while remote job is actively progressing; "
                            f"granting up to {int(grace_min)}m grace for final eval/upload.",
                            flush=True,
                        )
                        grace_logged = True
                else:
                    break
            time.sleep(poll_interval)
            poll_py = (
                "import json, os\n"
                "from pathlib import Path\n"
                "logp = Path('/content/v3_run.log')\n"
                "rcp = Path('/content/v3_run.rc')\n"
                "pidp = Path('/content/v3_run.pid')\n"
                "size = logp.stat().st_size if logp.is_file() else 0\n"
                f"off = min({offset}, size)\n"
                "chunk = ''\n"
                "if logp.is_file() and size > off:\n"
                "    with logp.open('rb') as f:\n"
                "        f.seek(off)\n"
                "        chunk = f.read(65536).decode('utf-8', errors='replace')\n"
                "        off = f.tell()\n"
                "rc = rcp.read_text().strip() if rcp.is_file() else None\n"
                "pid_exists = pidp.is_file()\n"
                "alive = None\n"
                "if pid_exists:\n"
                "    pid_s = pidp.read_text().strip()\n"
                "    if pid_s.isdigit():\n"
                "        try:\n"
                "            os.kill(int(pid_s), 0)\n"
                "            alive = True\n"
                "        except ProcessLookupError:\n"
                "            alive = False\n"
                "        except PermissionError:\n"
                "            alive = True\n"
                "        except Exception:\n"
                "            alive = False\n"
                "    else:\n"
                "        alive = False\n"
                "print('POLL_JSON:' + json.dumps({'off': off, 'rc': rc, 'chunk': chunk, 'pid_exists': pid_exists, 'pid_alive': alive}, ensure_ascii=False))\n"
            )
            pr = subprocess.run(
                ["timeout", "35", *base, "exec", "-s", args.session, "--timeout", "25"],
                env=env, input=poll_py, capture_output=True, text=True, check=False,
            )
            if pr.returncode != 0:
                consecutive_errs += 1
                print(f"[v3-launch] Poll warning ({consecutive_errs}/12) rc={pr.returncode}", flush=True)
                if consecutive_errs >= 12:
                    raise RuntimeError("Lost contact with Colab VM across 12 consecutive polls")
                continue
            consecutive_errs = 0
            for ln in pr.stdout.splitlines():
                if ln.startswith("POLL_JSON:"):
                    info = json.loads(ln[len("POLL_JSON:"):])
                    prev_off = offset
                    offset = int(info["off"])
                    if info["chunk"] or offset > prev_off:
                        last_progress_mono = time.monotonic()
                    if info["chunk"]:
                        print(info["chunk"], end="" if info["chunk"].endswith("\n") else "\n", flush=True)
                    if info["rc"] is not None:
                        remote_rc = int(info["rc"])
                        break
                    if info.get("pid_exists") and info.get("pid_alive") is False:
                        dead_pid_polls += 1
                        if dead_pid_polls >= 2:
                            print("[v3-launch] Remote process died unexpectedly without writing /content/v3_run.rc; stopping session.", flush=True)
                            remote_rc = 137
                            break
                    else:
                        dead_pid_polls = 0
                    if float(args.stall_minutes) > 0:
                        idle_s = time.monotonic() - last_progress_mono
                        if idle_s >= float(args.stall_minutes) * 60.0:
                            print(
                                f"[v3-launch] STALL DETECTED: no new remote output for {idle_s / 60.0:.1f}m; stopping hung session.",
                                flush=True,
                            )
                            remote_rc = 124
                            break
            if remote_rc is not None:
                break

        # Download eval_metrics.json and full log before stopping
        dl = subprocess.run(
            ["timeout", "40", *base, "download", "-s", args.session, "/content/v3_out/eval_metrics.json", str(out_dir / "eval_metrics.json")],
            env=env, capture_output=True, text=True, check=False,
        )
        if dl.returncode == 0:
            print(f"[v3-launch] Downloaded {out_dir / 'eval_metrics.json'}", flush=True)
        subprocess.run(
            ["timeout", "40", *base, "download", "-s", args.session, "/content/v3_run.log", str(out_dir / "remote_run.log")],
            env=env, capture_output=True, text=True, check=False,
        )
        if remote_rc is None:
            keep_vm_warm = False
            print(f"[v3-launch] Reached max_hours={effective_max_hours}; stopping cleanly.", flush=True)
            return 0
        # Keep healthy VMs warm on rc=0 and transient remote script failures (e.g. HF 429);
        # terminate VMs on stall (124), unexpected dead PID (137), lost contact, or signal.
        keep_vm_warm = remote_rc not in (124, 137)
        print(f"[v3-launch] Remote script exited rc={remote_rc}", flush=True)
        return remote_rc
    finally:
        if args.keep_warm and keep_vm_warm and not stop_requested:
            print(f"[v3-launch] Keeping {args.account}/{args.session} warm for immediate reuse.", flush=True)
        else:
            _stop_session()


if __name__ == "__main__":
    raise SystemExit(main())
