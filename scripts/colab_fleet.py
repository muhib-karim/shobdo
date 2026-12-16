"""Zero-idle 2-slot Google Colab Supercomputer Fleet orchestrator with CU kill-switches."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ALLOWED_GPU_TIERS = frozenset(("T4", "L4", "G4", "A100", "H100", "CPU"))
DEFAULT_CU_RATES = {"CPU": 0.08, "T4": 1.15, "L4": 1.94, "G4": 9.50, "A100": 6.80, "H100": 18.05}
REPO_ROOT = Path(__file__).resolve().parents[1]


def validate_gpu_tier(tier: str) -> str:
    """Block invalid GPU names before colab new (prevents silent A100 fallback)."""
    if not isinstance(tier, str) or tier not in ALLOWED_GPU_TIERS:
        raise ValueError(f"Unsupported GPU tier {tier!r}; allowed: {sorted(ALLOWED_GPU_TIERS)}")
    return tier


@dataclass(frozen=True)
class SessionInventory:
    owned: list[str]
    foreign: list[str]

    def available_slots(self, max_gpus: int = 2) -> int:
        return max(0, int(max_gpus) - len(self.foreign) - len(self.owned))

    def owned_stop_targets(self) -> list[str]:
        return list(self.owned)


def parse_colab_sessions(stdout: str, owned_prefix: str = "shobdo-") -> SessionInventory:
    """Parse `colab sessions` output, strictly separating owned vs foreign sessions."""
    owned: list[str] = []
    foreign: list[str] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("[colab]") or line.startswith("Run ") or line.startswith("To silence"):
            continue
        if line.upper().startswith("NAME ") or set(line) <= set("-=+ "):
            continue
        tok = line.split()[0]
        if tok in ("No", "Active", "Current", "Usage"):
            continue
        if tok.startswith(owned_prefix):
            owned.append(tok)
        else:
            foreign.append(tok)
    return SessionInventory(owned=owned, foreign=foreign)


@dataclass(frozen=True)
class BudgetStatus:
    can_dispatch: bool
    abort_running: bool
    reason: str
    wave_cu: float
    total_cu: float
    last_balance_cu: float | None


class CULedger:
    """Append-only shadow CU ledger hedging Colab's ~50-minute billing lag."""

    def __init__(self, path: Path, global_cap_cu: float = 750.0, reserve_floor_cu: float = 1500.0):
        self.path = Path(path)
        self.global_cap_cu = float(global_cap_cu)
        self.reserve_floor_cu = float(reserve_floor_cu)

    def entries(self) -> list[dict]:
        if not self.path.is_file():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def record(self, *, wave: str, job: str, gpu: str, cu: float, balance_cu: float | None = None, status: str = "done") -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": round(time.time(), 2),
            "wave": wave,
            "job": job,
            "gpu": validate_gpu_tier(gpu),
            "cu": round(float(cu), 3),
            "balance_cu": round(float(balance_cu), 2) if balance_cu is not None else None,
            "status": status,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
        return row

    def check_budget(self, *, wave: str, wave_cap_cu: float) -> BudgetStatus:
        rows = self.entries()
        total_cu = sum(float(r.get("cu", 0.0)) for r in rows)
        wave_cu = sum(float(r.get("cu", 0.0)) for r in rows if r.get("wave") == wave)
        balances = [float(r["balance_cu"]) for r in rows if r.get("balance_cu") is not None]
        last_bal = balances[-1] if balances else None

        if last_bal is not None and last_bal < self.reserve_floor_cu:
            return BudgetStatus(False, True, "reserve_floor_breached", wave_cu, total_cu, last_bal)
        if total_cu >= self.global_cap_cu:
            return BudgetStatus(False, True, "global_hard_cap_100pct", wave_cu, total_cu, last_bal)
        if wave_cu >= wave_cap_cu:
            return BudgetStatus(False, True, "wave_hard_cap_100pct", wave_cu, total_cu, last_bal)
        if total_cu >= 0.85 * self.global_cap_cu:
            return BudgetStatus(False, False, "global_soft_cap_85pct", wave_cu, total_cu, last_bal)
        if wave_cu >= 0.85 * wave_cap_cu:
            return BudgetStatus(False, False, "wave_soft_cap_85pct", wave_cu, total_cu, last_bal)
        return BudgetStatus(True, False, "ok", wave_cu, total_cu, last_bal)


@dataclass
class WaveReport:
    wave_id: str
    dry_run: bool
    allocated_cu: float
    planned_jobs: list[dict] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)


def _colab_env() -> dict[str, str]:
    env = dict(os.environ)
    cur_home = Path(env.get("HOME", "/home/ubuntu"))
    if not (cur_home / ".local" / "share" / "python_keyring" / "keyring_pass.cfg").exists():
        if (Path("/home/ubuntu/.config/colab-cli")).is_dir():
            env["HOME"] = "/home/ubuntu"
    return env


def query_colab_balance() -> float | None:
    try:
        res = subprocess.run(["colab", "usage"], env=_colab_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", res.stdout + "\n" + res.stderr)
        return float(m.group(1)) if m else None
    except Exception:
        return None


def query_colab_sessions(owned_prefix: str = "shobdo-") -> SessionInventory:
    res = subprocess.run(["colab", "sessions"], env=_colab_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    return parse_colab_sessions(res.stdout + "\n" + res.stderr, owned_prefix=owned_prefix)


def query_all_accounts(accounts: tuple[str, ...] = ("muhib", "karim"), owned_prefix: str = "shobdo-") -> dict[str, dict]:
    """Query live session inventory and CU balance across configured Colab Ultra accounts."""
    out: dict[str, dict] = {}
    for acc in accounts:
        env = _colab_env()
        env["COLAB_ACCOUNT"] = acc
        sres = subprocess.run(["colab", "sessions"], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        ures = subprocess.run(["colab", "usage"], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
        inv = parse_colab_sessions(sres.stdout + "\n" + sres.stderr, owned_prefix=owned_prefix)
        m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", ures.stdout + "\n" + ures.stderr)
        bal = float(m.group(1)) if m else None
        out[acc] = {
            "balance_cu": bal,
            "owned": inv.owned,
            "foreign": inv.foreign,
            "available_slots_5": inv.available_slots(5),
        }
    return out


class ColabFleet:
    """2-slot Colab Supercomputer Fleet scheduler with foreign-session non-interference."""

    def __init__(
        self,
        waves_yaml: Path = REPO_ROOT / "ops" / "colab_templates" / "waves.yaml",
        *,
        global_cap_cu: float = 750.0,
        reserve_floor_cu: float = 1500.0,
        ledger_path: Path = REPO_ROOT / "ops" / "cu_ledger.jsonl",
        owned_prefix: str = "shobdo-",
    ):
        self.waves_yaml = Path(waves_yaml)
        self.spec = json.loads(self.waves_yaml.read_text(encoding="utf-8"))
        self.global_cap_cu = min(float(global_cap_cu), float(self.spec.get("global_cap_cu", 750.0)))
        self.reserve_floor_cu = max(float(reserve_floor_cu), float(self.spec.get("reserve_floor_cu", 1500.0)))
        self.max_gpus = int(self.spec.get("max_concurrent_gpus", 2))
        self.cu_rates = {**DEFAULT_CU_RATES, **self.spec.get("gpu_cu_per_hour", {})}
        self.ledger = CULedger(ledger_path, global_cap_cu=self.global_cap_cu, reserve_floor_cu=self.reserve_floor_cu)
        self.owned_prefix = owned_prefix
        self.slot_dir = Path.home() / ".cache" / "shobdo-fleet"
        self.bootstrap = REPO_ROOT / "ops" / "colab_templates" / "bootstrap.sh"

    def _run_job_slot(self, wave_id: str, job: dict, slot_idx: int) -> dict:
        gpu = validate_gpu_tier(job["gpu"])
        script = REPO_ROOT / job["script"]
        if not script.is_file():
            raise FileNotFoundError(f"Wave job script missing: {script}")
        session_name = f"{self.owned_prefix}{wave_id.lower()}-{job['id']}-s{slot_idx}"[:42]
        slot_cfg = self.slot_dir / f"slot_{slot_idx}.json"
        self.slot_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        rc = 1
        for attempt in range(3):
            proc = subprocess.run(
                ["bash", str(self.bootstrap), session_name, gpu, str(slot_cfg), str(script)],
                env=_colab_env(),
                stdin=subprocess.DEVNULL,
            )
            rc = proc.returncode
            if rc == 0:
                break
            time.sleep(5 * (attempt + 1))
        elapsed_hr = max(time.time() - t0, 1.0) / 3600.0
        est_cu = elapsed_hr * float(self.cu_rates[gpu])
        bal = query_colab_balance()
        rec = self.ledger.record(wave=wave_id, job=job["id"], gpu=gpu, cu=est_cu, balance_cu=bal, status="ok" if rc == 0 else f"exit_{rc}")
        return {"job": job["id"], "session": session_name, "returncode": rc, **rec}

    def run_wave(self, wave_id: str, *, dry_run: bool = False) -> WaveReport:
        waves = self.spec["waves"]
        if wave_id not in waves:
            raise KeyError(f"Unknown wave {wave_id!r}; expected one of {sorted(waves)}")
        wave = waves[wave_id]
        wave_cap = float(wave["kill_switch_cu"])
        jobs = list(wave["jobs"])
        for j in jobs:
            validate_gpu_tier(j["gpu"])

        if dry_run:
            return WaveReport(wave_id=wave_id, dry_run=True, allocated_cu=0.0, planned_jobs=jobs)

        budget = self.ledger.check_budget(wave=wave_id, wave_cap_cu=wave_cap)
        if not budget.can_dispatch:
            raise RuntimeError(f"CU kill-switch blocked {wave_id}: {budget.reason} (wave={budget.wave_cu:.2f}, total={budget.total_cu:.2f})")

        inv = query_colab_sessions(self.owned_prefix)
        avail = inv.available_slots(self.max_gpus)
        if avail <= 0:
            raise RuntimeError(f"No free Colab GPU slots (owned={inv.owned}, foreign={inv.foreign})")

        results: list[dict] = []
        allocated = 0.0
        with ThreadPoolExecutor(max_workers=avail) as ex:
            futs = {}
            for idx, job in enumerate(jobs):
                b = self.ledger.check_budget(wave=wave_id, wave_cap_cu=wave_cap)
                if not b.can_dispatch:
                    break
                futs[ex.submit(self._run_job_slot, wave_id, job, idx % avail)] = job["id"]
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                allocated += float(r["cu"])
        return WaveReport(wave_id=wave_id, dry_run=False, allocated_cu=round(allocated, 3), planned_jobs=jobs, results=results)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--waves", type=Path, default=REPO_ROOT / "ops" / "colab_templates" / "waves.yaml")
    p.add_argument("--wave", default="W1")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--status", action="store_true")
    args = p.parse_args()

    fleet = ColabFleet(args.waves)
    if args.status:
        inv = query_colab_sessions()
        bal = query_colab_balance()
        print(json.dumps({"balance_cu": bal, "owned": inv.owned, "foreign": inv.foreign, "available_slots": inv.available_slots()}, indent=2))
        return 0

    rep = fleet.run_wave(args.wave, dry_run=args.dry_run)
    print(json.dumps({"wave": rep.wave_id, "dry_run": rep.dry_run, "allocated_cu": rep.allocated_cu, "jobs": rep.planned_jobs, "results": rep.results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
