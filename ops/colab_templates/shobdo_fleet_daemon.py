#!/usr/bin/env python3
"""24-Hour Autonomous Auto-Claiming Multi-Slot Colab Ultra GPU Fleet Orchestrator.

Coordinates Shobdo v2.0 Colab GPU experiments via `ops/colab_templates/run_wave_slot.sh`
while enforcing four non-negotiable operational safety invariants:

  1. Strict foreign-session isolation: NEVER stop, exec into, or touch any Colab
     session/endpoint not explicitly owned by Shobdo (session name starting with
     `shobdo-` AND registered inside Shobdo's own `slot*.json` config dir).
     All active account assignments (foreign + Shobdo) are counted against
     `--max-account-slots`, claiming only genuinely free slots.
  2. Zero idle burn: Every new job executes through `ops/colab_templates/run_wave_slot.sh`
     (which traps EXIT/INT/TERM to tear down its own VM unconditionally), and the
     daemon reaps orphaned Shobdo-owned `slot*.json` sessions whose runner PID died.
  3. Live CU budget kill-switch: Parses live `colab usage` balance before every new
     launch and halts new launches cleanly if balance drops below `--min-cu-reserve`.
  4. Auto-claiming priority frontier queue: Adopts already-running Shobdo wave
     sessions (e.g. `EXP-READ-006` on `slot0.json`), packages minimal lean source
     tarballs per job, applies exponential retry backoff on transient allocation
     failures (`max_retries=3`), and persists atomic JSON state.

Pure Python standard library only. Zero Unicode em-dashes.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fnmatch
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Safety Boundaries
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
WAVE_RUNNER_REL = Path("ops") / "colab_templates" / "run_wave_slot.sh"

ALLOWED_GPU_TIERS: frozenset[str] = frozenset(("T4", "L4", "G4", "A100", "H100", "CPU"))
VALID_JOB_STATUSES: frozenset[str] = frozenset(
    (
        "pending",
        "adopted_running",
        "running",
        "completed",
        "failed",
        "skipped_missing_script",
    )
)

DEFAULT_OWNED_PREFIX = "shobdo-"
DEFAULT_SLOT_DIR = Path("/home/ubuntu/.cache/shobdo-fleet")
DEFAULT_STATE_FILE = Path("/tmp/shobdo_fleet_state.json")
DEFAULT_TAR_DIR = Path("/tmp/shobdo_fleet_tars")
DEFAULT_MAX_ACCOUNT_SLOTS = 5
DEFAULT_MIN_CU_RESERVE = 250.0
DEFAULT_POLL_INTERVAL_SEC = 45.0
DEFAULT_MAX_HOURS = 24.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SEC = 120.0
DEFAULT_RETRY_BACKOFF_MAX_SEC = 1800.0
DEFAULT_COLAB_TIMEOUT_SEC = 14400
MAX_CU_HISTORY = 200

_SLOT_FILE_RE = re.compile(r"^slot(\d+)\.json$")
_SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$")
_BRACKET_SESSION_RE = re.compile(r"^\[([^\]]+)\]\s+(\S+)(?:\s*\|\s*(.*))?$")
_USAGE_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_USAGE_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_USAGE_ACTIVE_RE = re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)

_TRANSIENT_FAILURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"HTTP\s*503", re.IGNORECASE),
    re.compile(r"HTTP\s*429", re.IGNORECASE),
    re.compile(r"Too Many Requests", re.IGNORECASE),
    re.compile(r"Allocation refused", re.IGNORECASE),
    re.compile(r"precondition failed", re.IGNORECASE),
    re.compile(r"All requested tiers.*unavailable", re.IGNORECASE),
    re.compile(r"Tier\s+\S+\s+unavailable", re.IGNORECASE),
    re.compile(r"Quota unavailable", re.IGNORECASE),
    re.compile(r"temporarily unavailable", re.IGNORECASE),
    re.compile(r"capacity.*unavailable", re.IGNORECASE),
    re.compile(r"Connection was lost", re.IGNORECASE),
    re.compile(r"Upload attempt \d+/\d+ failed", re.IGNORECASE),
    re.compile(r"Download failed for", re.IGNORECASE),
    re.compile(r"timed out|TimeoutExpired", re.IGNORECASE),
)

_SCRIPT_FAILURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"Remote script exited non-zero", re.IGNORECASE),
    re.compile(r"\[shobdo-wave-remote\]\s+FAILED\s+rc=", re.IGNORECASE),
    re.compile(r"Remote output .* missing \(script failed\)", re.IGNORECASE),
)

# Lean top-level paths packaged into every job's source tarball (if present).
LEAN_TAR_BASE_ROOTS: tuple[str, ...] = (
    "shobdo",
    "shobdo_ear",
    "shobdo_norm",
    "shobdo_read",
    "shobdo_sense",
    "shobdo_voice",
    "shobdo_interp",
    "shobdo_pulse",
    "bench",
    "eval",
    "scripts",
    "autoresearch",
    "data",
    "schemas",
    "pyproject.toml",
)

TAR_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    (
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        ".ipynb_checkpoints",
    )
)

TAR_EXCLUDED_FILE_SUFFIXES: frozenset[str] = frozenset(
    (
        ".pyc",
        ".pyo",
        ".pyd",
        ".tmp",
        ".lock",
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".bin",
        ".tar",
        ".gz",
        ".tgz",
        ".zip",
        ".wav",
        ".flac",
        ".mp3",
        ".mp4",
        ".png",
        ".jpg",
        ".jpeg",
        ".pdf",
        ".whl",
    )
)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JobSpec:
    """Declarative specification for one queued Colab experiment."""

    job_id: str
    session_name: str
    script: str
    tiers: tuple[str, ...]
    out_dir: str
    downloads: tuple[str, ...]
    script_args: str = ""
    extra_paths: tuple[str, ...] = ()
    high_mem: bool = False
    colab_timeout: int = DEFAULT_COLAB_TIMEOUT_SEC
    max_retries: int = DEFAULT_MAX_RETRIES
    preferred_slot: int | None = None
    adopt_sessions: tuple[str, ...] = ()

    def effective_adopt_sessions(self) -> tuple[str, ...]:
        if self.adopt_sessions:
            return self.adopt_sessions
        return (self.session_name,)


@dataclass(frozen=True)
class ActiveAssignment:
    """One active server-side Colab runtime row parsed from `colab sessions`."""

    label: str
    endpoint: str
    hardware: str = ""
    shape: str = ""
    variant: str = ""
    raw_line: str = ""


@dataclass(frozen=True)
class SlotSessionEntry:
    """One verified Shobdo-owned session entry stored inside `slot_dir/slotN.json`."""

    slot_index: int
    slot_cfg: Path
    session_name: str
    endpoint: str
    accelerator: str = ""
    variant: str = ""
    running: str = ""


@dataclass(frozen=True)
class OwnedActiveSession:
    """An active server assignment proven to belong to Shobdo via `slot_dir/slotN.json`."""

    assignment: ActiveAssignment
    slot_entry: SlotSessionEntry


@dataclass(frozen=True)
class FleetInventory:
    """Reconciled view of all Colab account sessions separated into owned vs foreign."""

    all_assignments: tuple[ActiveAssignment, ...]
    owned_active: tuple[OwnedActiveSession, ...]
    foreign_active: tuple[ActiveAssignment, ...]
    stale_local_entries: tuple[SlotSessionEntry, ...]
    query_ok: bool = True
    error: str | None = None

    @property
    def total_active(self) -> int:
        return len(self.all_assignments)

    def available_slots(self, max_account_slots: int = DEFAULT_MAX_ACCOUNT_SLOTS) -> int:
        if not self.query_ok:
            return 0
        return max(0, int(max_account_slots) - self.total_active)

    def occupied_slot_indices(self) -> set[int]:
        return {entry.slot_entry.slot_index for entry in self.owned_active}


@dataclass(frozen=True)
class UsageSnapshot:
    """Parsed live `colab usage` telemetry."""

    balance_cu: float | None
    usage_rate_per_hr: float | None
    active_assignments: int | None
    raw_ok: bool
    checked_at_utc: str
    error: str | None = None


@dataclass(frozen=True)
class RunnerProcess:
    """A live local `run_wave_slot.sh` or `harvest_wave_slot.sh` process."""

    pid: int
    session_name: str
    slot_cfg: Path
    slot_index: int | None
    kind: str
    cmdline: tuple[str, ...]


@dataclass
class JobRuntimeState:
    """Mutable live status for one queued experiment persisted to `--state-file`."""

    job_id: str
    session_name: str
    script: str
    script_args: str
    tiers: list[str]
    out_dir: str
    downloads: list[str]
    status: str = "pending"
    slot_index: int | None = None
    slot_cfg: str | None = None
    endpoint: str | None = None
    pid: int | None = None
    tarball_path: str | None = None
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    adopted_at_utc: str | None = None
    retries: int = 0
    max_retries: int = DEFAULT_MAX_RETRIES
    next_retry_at_utc: str | None = None
    next_retry_at_ts: float | None = None
    last_error: str | None = None
    last_failure_kind: str | None = None
    note: str | None = None
    wave_log_offset: int = 0
    downloaded_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Pure Utility & Validation Helpers
# ---------------------------------------------------------------------------


def utc_now_iso(now_ts: float | None = None) -> str:
    """Return an ISO-8601 UTC timestamp string (seconds precision, trailing Z)."""
    ts = time.time() if now_ts is None else float(now_ts)
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_gpu_tiers(tiers: Sequence[str] | str) -> tuple[str, ...]:
    """Validate GPU tier list against run_wave_slot.sh allowed set."""
    if isinstance(tiers, str):
        raw = [part.strip() for part in tiers.split(",") if part.strip()]
    else:
        raw = [str(part).strip() for part in tiers if str(part).strip()]
    if not raw:
        raise ValueError("Job tiers must not be empty")
    for tier in raw:
        if tier not in ALLOWED_GPU_TIERS:
            raise ValueError(
                f"Disallowed GPU tier {tier!r}; allowed: {sorted(ALLOWED_GPU_TIERS)}"
            )
    return tuple(raw)


def validate_owned_session_name(
    session_name: str,
    owned_prefix: str = DEFAULT_OWNED_PREFIX,
) -> str:
    """Ensure a session name is syntactically safe and carries Shobdo's ownership prefix."""
    if not owned_prefix or not owned_prefix.strip():
        raise ValueError("owned_prefix must be a non-empty string")
    name = str(session_name or "").strip()
    if not name.startswith(owned_prefix):
        raise ValueError(
            f"Refusing non-owned session name {name!r}; must start with {owned_prefix!r}"
        )
    if not _SESSION_NAME_RE.fullmatch(name):
        raise ValueError(f"Unsafe session name {name!r}")
    return name


def parse_slot_index(path: Path) -> int | None:
    """Extract numeric slot index N from `slotN.json`, or None if non-matching."""
    m = _SLOT_FILE_RE.fullmatch(path.name)
    if not m:
        return None
    return int(m.group(1))


def assert_owned_stop_target(
    session_name: str,
    slot_cfg: Path,
    slot_dir: Path,
    *,
    owned_prefix: str = DEFAULT_OWNED_PREFIX,
    require_present_in_slot: bool = True,
) -> Path:
    """Hard safety gate guarding every `colab stop` call against foreign-session touch.

    Raises PermissionError or ValueError if ANY ownership invariant fails:
      1. `session_name` must start with `owned_prefix` (`shobdo-`) and match safe charset.
      2. `slot_cfg` must be a regular `slotN.json` file directly inside `slot_dir`
         (resolved paths checked to block symlink/path-traversal escapes).
      3. When `require_present_in_slot` is True, `slot_cfg` must exist and explicitly
         contain `session_name` as a JSON key.
    """
    try:
        validate_owned_session_name(session_name, owned_prefix=owned_prefix)
    except ValueError as exc:
        raise PermissionError(str(exc)) from exc

    resolved_dir = Path(slot_dir).resolve()
    cfg_path = Path(slot_cfg)
    if cfg_path.is_symlink():
        raise PermissionError(f"Refusing symlink slot config: {cfg_path}")
    resolved_cfg = cfg_path.resolve()
    if resolved_cfg.parent != resolved_dir:
        raise PermissionError(
            f"Refusing slot config outside {resolved_dir}: {resolved_cfg}"
        )
    if parse_slot_index(resolved_cfg) is None:
        raise PermissionError(
            f"Refusing non-slot config filename {resolved_cfg.name!r}; expected slotN.json"
        )

    if require_present_in_slot:
        if not resolved_cfg.is_file():
            raise PermissionError(f"Slot config does not exist: {resolved_cfg}")
        try:
            payload = json.loads(resolved_cfg.read_text(encoding="utf-8"))
        except Exception as exc:
            raise PermissionError(f"Unreadable slot config {resolved_cfg}: {exc}") from exc
        if not isinstance(payload, dict) or session_name not in payload:
            raise PermissionError(
                f"Session {session_name!r} is not registered in {resolved_cfg}"
            )
        entry = payload.get(session_name)
        if not isinstance(entry, dict):
            raise PermissionError(
                f"Malformed slot entry for {session_name!r} in {resolved_cfg}"
            )
        entry_name = str(entry.get("name") or session_name)
        if entry_name != session_name or not entry_name.startswith(owned_prefix):
            raise PermissionError(
                f"Slot entry name mismatch for {session_name!r} in {resolved_cfg}"
            )

    return resolved_cfg


# ---------------------------------------------------------------------------
# Built-in Shobdo v2.0 24h Aggressive Frontier Queue & Queue File Loader
# ---------------------------------------------------------------------------


def default_frontier_queue(
    *,
    default_max_retries: int = DEFAULT_MAX_RETRIES,
    default_colab_timeout: int = DEFAULT_COLAB_TIMEOUT_SEC,
    default_high_mem: bool = False,
) -> list[JobSpec]:
    """Return the built-in Shobdo v2.0 24h Aggressive Frontier Priority Queue."""
    sota_v2_models: tuple[str, ...] = (
        "web/models/manifest.v2.json",
        "web/models/shobdo-ear-fc22-int8.onnx",
        "web/models/shobdo-ear-kn3-lm.json.gz",
        "web/models/shobdo-ear-meta.json",
        "web/models/shobdo-read-det-int8.onnx",
        "web/models/shobdo-read-rec-int8.onnx",
        "web/models/shobdo-read-meta.json",
        "web/models/shobdo-voice-v2-pro-int8.onnx",
        "web/models/shobdo-voice-v2-pro-int8.json",
        "web/models/shobdo-voice-v2-lite-int8.onnx",
        "web/models/shobdo-voice-v2-lite-int8.json",
        "web/models/shobdo-sense-encoder-int8.onnx",
        "web/models/shobdo-sense-decoder-int8.onnx",
        "web/models/shobdo-sense-meta.json",
        "web/models/shobdo-sense-tokenizer.json",
    )

    return [
        JobSpec(
            job_id="EXP-READ-006",
            session_name="shobdo-ar-read-006",
            script="scripts/autoresearch_read_v21.py",
            script_args="--preset exp_read_006_h100",
            tiers=("L4", "T4"),
            out_dir="results/telemetry/ar_read_006",
            downloads=("read_v1.json", "read_v1_bundle.tar.gz"),
            extra_paths=(
                "web/models/shobdo-read-det-int8.onnx",
                "web/models/shobdo-read-meta.json",
            ),
            high_mem=default_high_mem,
            colab_timeout=default_colab_timeout,
            max_retries=default_max_retries,
            preferred_slot=0,
            adopt_sessions=("shobdo-ar-read-006",),
        ),
        JobSpec(
            job_id="EXP-EAR-010",
            session_name="shobdo-ar-ear-010",
            script="scripts/autoresearch_ear_v13.py",
            script_args="--preset exp_ear_010_h100",
            tiers=("H100", "A100", "G4", "L4"),
            out_dir="results/telemetry/ar_ear_010",
            downloads=("ear_v1.json", "ear_v1_bundle.tar.gz"),
            extra_paths=(
                "web/models/shobdo-voice-v2-lite-int8.onnx",
                "web/models/shobdo-voice-v2-lite-int8.json",
            ),
            high_mem=default_high_mem,
            colab_timeout=max(16200, int(default_colab_timeout)),
            max_retries=default_max_retries,
        ),
        JobSpec(
            job_id="EXP-SENSE-008",
            session_name="shobdo-ar-sense-008",
            script="scripts/autoresearch_sense_v21.py",
            script_args="--preset exp_sense_008_h100",
            tiers=("H100", "A100", "G4", "L4", "T4"),
            out_dir="results/telemetry/ar_sense_008",
            downloads=("sense_v2.json", "sense_v2_bundle.tar.gz"),
            extra_paths=(
                "web/models/shobdo-ear-fc22-int8.onnx",
                "web/models/shobdo-ear-meta.json",
            ),
            high_mem=default_high_mem,
            colab_timeout=max(16200, int(default_colab_timeout)),
            max_retries=default_max_retries,
        ),
        JobSpec(
            job_id="EXP-VOICE-006",
            session_name="shobdo-ar-voice-006",
            script="scripts/autoresearch_voice_v21.py",
            script_args="--preset exp_voice_006_h100",
            tiers=("H100", "A100", "G4", "L4", "T4"),
            out_dir="results/telemetry/ar_voice_006",
            downloads=("voice_v2.json", "voice_v2_bundle.tar.gz"),
            extra_paths=(),
            high_mem=default_high_mem,
            colab_timeout=max(18000, int(default_colab_timeout)),
            max_retries=default_max_retries,
        ),
        JobSpec(
            job_id="EXP-VAD-001",
            session_name="shobdo-ar-vad-001",
            script="scripts/autoresearch_pulse_vad.py",
            script_args="--preset exp_vad_001_t4 --out-dir /content/shobdo/out",
            tiers=("L4", "T4", "A100"),
            out_dir="results/telemetry/ar_pulse_001",
            downloads=("pulse_v1.json", "pulse_v1_bundle.tar.gz"),
            extra_paths=(),
            high_mem=default_high_mem,
            colab_timeout=default_colab_timeout,
            max_retries=default_max_retries,
        ),
        JobSpec(
            job_id="EXP-INTERP-003",
            session_name="shobdo-ar-interp-003",
            script="scripts/colab_exp_sae_interp.py",
            script_args="--out-dir /content/shobdo/out",
            tiers=("L4", "T4", "A100"),
            out_dir="results/telemetry/ar_sae_003",
            downloads=("sae_interp_v1.json",),
            extra_paths=(
                "web/models/shobdo-sense-encoder-int8.onnx",
                "web/models/shobdo-sense-decoder-int8.onnx",
                "web/models/shobdo-sense-meta.json",
                "web/models/shobdo-sense-tokenizer.json",
            ),
            high_mem=default_high_mem,
            colab_timeout=default_colab_timeout,
            max_retries=default_max_retries,
        ),
        JobSpec(
            job_id="EXP-STRESS-001",
            session_name="shobdo-ar-stress-001",
            script="scripts/colab_exp_multimodal_stress.py",
            script_args="--out-dir /content/shobdo/out",
            tiers=("L4", "T4", "CPU"),
            out_dir="results/telemetry/ar_stress_001",
            downloads=("multimodal_robustness_v1.json",),
            extra_paths=sota_v2_models,
            high_mem=default_high_mem,
            colab_timeout=default_colab_timeout,
            max_retries=default_max_retries,
        ),
        JobSpec(
            job_id="EXP-SOTA-002",
            session_name="shobdo-ar-sota-002",
            script="scripts/colab_exp_sota_baselines.py",
            script_args="--include-sense-banglat5 --out-dir /content/shobdo/out",
            tiers=("L4", "A100", "T4"),
            out_dir="results/telemetry/ar_sota_002",
            downloads=("sota_baselines_v1.json",),
            extra_paths=sota_v2_models,
            high_mem=default_high_mem,
            colab_timeout=default_colab_timeout,
            max_retries=default_max_retries,
        ),
    ]


def _normalize_str_list(val: Any) -> tuple[str, ...]:
    if val is None:
        return ()
    if isinstance(val, str):
        return tuple(part.strip() for part in val.split(",") if part.strip())
    if isinstance(val, Sequence):
        return tuple(str(x).strip() for x in val if str(x).strip())
    raise ValueError(f"Expected list or CSV string, got {type(val).__name__}")


def load_queue_file(
    queue_path: Path,
    *,
    owned_prefix: str = DEFAULT_OWNED_PREFIX,
    default_max_retries: int = DEFAULT_MAX_RETRIES,
    default_colab_timeout: int = DEFAULT_COLAB_TIMEOUT_SEC,
    default_high_mem: bool = False,
) -> list[JobSpec]:
    """Load and validate a custom JSON queue specification."""
    raw = json.loads(Path(queue_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("jobs")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Queue file must contain a JSON array or an object with a 'jobs' array")
    if not isinstance(items, list) or not items:
        raise ValueError("Queue file contains no jobs")

    specs: list[JobSpec] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(f"Queue item #{idx} must be a JSON object")
        job_id = str(entry.get("job_id") or entry.get("id") or "").strip()
        if not job_id:
            raise ValueError(f"Queue item #{idx} missing 'job_id'")
        if job_id in seen_ids:
            raise ValueError(f"Duplicate job_id {job_id!r} in queue file")
        seen_ids.add(job_id)

        default_sess = f"{owned_prefix}ar-{re.sub(r'[^a-z0-9]+', '-', job_id.lower()).strip('-')}"[:48]
        session_name = validate_owned_session_name(
            str(entry.get("session_name") or default_sess),
            owned_prefix=owned_prefix,
        )
        script = str(entry.get("script") or "").strip()
        if not script:
            raise ValueError(f"Job {job_id!r} missing 'script'")
        tiers = validate_gpu_tiers(entry.get("tiers", ()))
        out_dir = str(entry.get("out_dir") or "").strip()
        if not out_dir:
            raise ValueError(f"Job {job_id!r} missing 'out_dir'")
        downloads = _normalize_str_list(entry.get("downloads"))
        if not downloads:
            raise ValueError(f"Job {job_id!r} missing 'downloads'")

        raw_args = entry.get("script_args", "")
        if isinstance(raw_args, list):
            script_args = shlex.join([str(a) for a in raw_args])
        else:
            script_args = str(raw_args or "").strip()

        extra_paths = _normalize_str_list(entry.get("extra_paths"))
        adopt_raw = _normalize_str_list(entry.get("adopt_sessions"))
        adopt_sessions = tuple(
            validate_owned_session_name(s, owned_prefix=owned_prefix) for s in adopt_raw
        )

        pref_slot_raw = entry.get("preferred_slot")
        pref_slot = int(pref_slot_raw) if pref_slot_raw is not None else None
        if pref_slot is not None and pref_slot < 0:
            raise ValueError(f"Job {job_id!r} preferred_slot must be >= 0")

        specs.append(
            JobSpec(
                job_id=job_id,
                session_name=session_name,
                script=script,
                script_args=script_args,
                tiers=tiers,
                out_dir=out_dir,
                downloads=downloads,
                extra_paths=extra_paths,
                high_mem=bool(entry.get("high_mem", default_high_mem)),
                colab_timeout=int(entry.get("colab_timeout", default_colab_timeout)),
                max_retries=int(entry.get("max_retries", default_max_retries)),
                preferred_slot=pref_slot,
                adopt_sessions=adopt_sessions,
            )
        )
    return specs


# ---------------------------------------------------------------------------
# Colab CLI Output Parsers & Slot Ownership Reconciliation
# ---------------------------------------------------------------------------


def parse_colab_sessions_output(stdout: str) -> list[ActiveAssignment]:
    """Parse `colab sessions` output across current bracketed and legacy formats."""
    assignments: list[ActiveAssignment] = []
    seen_endpoints: set[str] = set()

    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if (
            line.startswith("[colab]")
            or line.startswith("Run ")
            or line.startswith("To silence")
            or line.startswith("Warning:")
            or line.startswith("No active")
            or line.startswith("No sessions")
        ):
            continue
        if line.upper().startswith(("NAME ", "SESSION ")) or set(line) <= set("-=+ |"):
            continue

        m = _BRACKET_SESSION_RE.match(line)
        if m:
            label = m.group(1).strip()
            endpoint = m.group(2).strip()
            meta = m.group(3) or ""
            hw = _extract_pipe_kv(meta, "Hardware")
            shape = _extract_pipe_kv(meta, "Shape")
            variant = _extract_pipe_kv(meta, "Variant")
            if endpoint not in seen_endpoints:
                seen_endpoints.add(endpoint)
                assignments.append(
                    ActiveAssignment(
                        label=label,
                        endpoint=endpoint,
                        hardware=hw,
                        shape=shape,
                        variant=variant,
                        raw_line=line,
                    )
                )
            continue

        # Fallback for plain whitespace-separated tables
        tokens = line.split()
        if not tokens:
            continue
        first = tokens[0]
        if first in ("No", "Active", "Current", "Usage", "Error:", "Traceback"):
            continue
        if first.startswith(("╭", "╰", "│", "─")):
            continue
        endpoint = tokens[1] if len(tokens) > 1 and _looks_like_endpoint(tokens[1]) else first
        if endpoint not in seen_endpoints:
            seen_endpoints.add(endpoint)
            assignments.append(
                ActiveAssignment(
                    label=first,
                    endpoint=endpoint,
                    raw_line=line,
                )
            )
    return assignments


def _extract_pipe_kv(meta: str, key: str) -> str:
    m = re.search(rf"{re.escape(key)}:\s*([^|]+)", meta, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _looks_like_endpoint(tok: str) -> bool:
    return tok.startswith(("gpu-", "tpu-", "m-")) and "-" in tok


def parse_colab_usage_output(stdout: str, *, now_ts: float | None = None) -> UsageSnapshot:
    """Parse `colab usage` output for live CU balance, burn rate, and assignment count."""
    ts_iso = utc_now_iso(now_ts)
    m_bal = _USAGE_BALANCE_RE.search(stdout)
    m_rate = _USAGE_RATE_RE.search(stdout)
    m_act = _USAGE_ACTIVE_RE.search(stdout)
    balance = float(m_bal.group(1)) if m_bal else None
    rate = float(m_rate.group(1)) if m_rate else None
    active = int(m_act.group(1)) if m_act else None
    return UsageSnapshot(
        balance_cu=balance,
        usage_rate_per_hr=rate,
        active_assignments=active,
        raw_ok=balance is not None,
        checked_at_utc=ts_iso,
        error=None if balance is not None else "could_not_parse_balance_cu",
    )


def load_owned_slot_entries(
    slot_dir: Path,
    owned_prefix: str = DEFAULT_OWNED_PREFIX,
) -> list[SlotSessionEntry]:
    """Read Shobdo-owned session entries from `slot_dir/slotN.json` files only."""
    resolved_dir = Path(slot_dir)
    if not resolved_dir.is_dir():
        return []
    entries: list[SlotSessionEntry] = []
    for child in sorted(resolved_dir.iterdir(), key=lambda p: p.name):
        if child.is_symlink() or not child.is_file():
            continue
        slot_idx = parse_slot_index(child)
        if slot_idx is None:
            continue
        try:
            data = json.loads(child.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for key, val in data.items():
            if not isinstance(key, str) or not key.startswith(owned_prefix):
                continue
            if not isinstance(val, dict):
                continue
            name = str(val.get("name") or key).strip()
            if name != key or not name.startswith(owned_prefix):
                continue
            endpoint = str(val.get("endpoint") or "").strip()
            entries.append(
                SlotSessionEntry(
                    slot_index=slot_idx,
                    slot_cfg=child.resolve(),
                    session_name=name,
                    endpoint=endpoint,
                    accelerator=str(val.get("accelerator") or ""),
                    variant=str(val.get("variant") or ""),
                    running=str(val.get("running") or ""),
                )
            )
    return entries


def reconcile_fleet_inventory(
    assignments: Sequence[ActiveAssignment],
    slot_entries: Sequence[SlotSessionEntry],
    *,
    query_ok: bool = True,
    error: str | None = None,
) -> FleetInventory:
    """Separate active Colab server assignments into Shobdo-owned vs foreign.

    An active assignment is classified as Shobdo-owned ONLY when it matches an
    explicit `shobdo-*` entry inside Shobdo's own `slot_dir/slotN.json` (by exact
    endpoint ID or exact session name). Every other active assignment is strictly
    classified as foreign and will never be touched, stopped, or exec'd into.
    """
    by_endpoint: dict[str, SlotSessionEntry] = {}
    by_name: dict[str, SlotSessionEntry] = {}
    for entry in slot_entries:
        if entry.endpoint:
            by_endpoint[entry.endpoint] = entry
        by_name[entry.session_name] = entry

    owned_active: list[OwnedActiveSession] = []
    foreign_active: list[ActiveAssignment] = []
    matched_keys: set[tuple[Path, str]] = set()

    for asgn in assignments:
        matched: SlotSessionEntry | None = None
        if asgn.endpoint and asgn.endpoint in by_endpoint:
            matched = by_endpoint[asgn.endpoint]
        elif asgn.label and asgn.label != "?" and asgn.label in by_name:
            matched = by_name[asgn.label]

        if matched is not None:
            owned_active.append(OwnedActiveSession(assignment=asgn, slot_entry=matched))
            matched_keys.add((matched.slot_cfg, matched.session_name))
        else:
            foreign_active.append(asgn)

    stale_local = [
        entry
        for entry in slot_entries
        if (entry.slot_cfg, entry.session_name) not in matched_keys
    ]
    return FleetInventory(
        all_assignments=tuple(assignments),
        owned_active=tuple(owned_active),
        foreign_active=tuple(foreign_active),
        stale_local_entries=tuple(stale_local),
        query_ok=query_ok,
        error=error,
    )


# ---------------------------------------------------------------------------
# Process Inspection, Output Verification, Failure Classification & Packaging
# ---------------------------------------------------------------------------


def is_pid_alive(pid: int) -> bool:
    """Return True iff `pid` exists and is not a Linux zombie/dead task."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            raw = stat_path.read_text(encoding="utf-8", errors="replace")
            parts = raw.rsplit(")", 1)
            if len(parts) == 2:
                state_tok = parts[1].strip().split()[0]
                if state_tok in ("Z", "X", "x"):
                    return False
        except OSError:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def scan_wave_runner_processes(
    slot_dir: Path,
    owned_prefix: str = DEFAULT_OWNED_PREFIX,
) -> list[RunnerProcess]:
    """Inspect `/proc/*/cmdline` for live Shobdo `run_wave_slot.sh` / `harvest_wave_slot.sh` runners."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []

    resolved_slot_dir = Path(slot_dir).resolve()
    found: list[RunnerProcess] = []
    my_pid = os.getpid()

    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        if not is_pid_alive(pid):
            continue
        try:
            raw_cmd = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw_cmd:
            continue
        argv = [tok for tok in raw_cmd.decode("utf-8", errors="replace").split("\x00") if tok]
        if not argv:
            continue

        # Locate `run_wave_slot.sh` or `harvest_wave_slot.sh` as a script argv element
        kind = ""
        script_idx = -1
        for i, arg in enumerate(argv):
            base = os.path.basename(arg)
            if base == "run_wave_slot.sh":
                kind = "run_wave_slot"
                script_idx = i
                break
            if base == "harvest_wave_slot.sh":
                kind = "harvest_wave_slot"
                script_idx = i
                break
        if not kind or script_idx < 0:
            continue

        # `run_wave_slot.sh <session> <tiers> <slot_cfg> ...`
        # `harvest_wave_slot.sh <session> <slot_cfg> ...`
        if kind == "run_wave_slot":
            if len(argv) <= script_idx + 3:
                continue
            session_name = argv[script_idx + 1].strip()
            slot_cfg_raw = argv[script_idx + 3].strip()
        else:
            if len(argv) <= script_idx + 2:
                continue
            session_name = argv[script_idx + 1].strip()
            slot_cfg_raw = argv[script_idx + 2].strip()

        if not session_name.startswith(owned_prefix):
            continue
        try:
            slot_cfg = Path(slot_cfg_raw).resolve()
        except OSError:
            continue
        if slot_cfg.parent != resolved_slot_dir:
            continue
        slot_idx = parse_slot_index(slot_cfg)
        if slot_idx is None:
            continue

        found.append(
            RunnerProcess(
                pid=pid,
                session_name=session_name,
                slot_cfg=slot_cfg,
                slot_index=slot_idx,
                kind=kind,
                cmdline=tuple(argv),
            )
        )

    # Prefer run_wave_slot over harvest_wave_slot, then lowest PID for determinism
    found.sort(key=lambda p: (0 if p.kind == "run_wave_slot" else 1, p.pid))
    return found


def outputs_already_harvested(
    out_dir: Path,
    downloads: Sequence[str],
) -> tuple[bool, list[str]]:
    """Return (all_valid, existing_files) verifying every expected artifact exists and is non-empty.

    JSON files are additionally parsed to ensure truncated writes are never treated as complete.
    """
    if not downloads:
        return False, []
    found: list[str] = []
    for rel_name in downloads:
        target = Path(out_dir) / rel_name
        if not target.is_file():
            return False, found
        try:
            if target.stat().st_size <= 0:
                return False, found
            if target.suffix.lower() == ".json":
                json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return False, found
        found.append(str(target))
    return True, found


def classify_wave_failure(log_text: str) -> str:
    """Classify a failed `run_wave_slot.sh` log into transient_alloc, script_error, or unknown_error."""
    text = str(log_text or "")
    for pat in _SCRIPT_FAILURE_PATTERNS:
        if pat.search(text):
            return "script_error"
    for pat in _TRANSIENT_FAILURE_PATTERNS:
        if pat.search(text):
            return "transient_alloc"
    return "unknown_error"


def extract_latest_wave_log_block(log_text: str) -> str:
    """Isolate the most recent `run_wave_slot.sh` attempt from an append-only wave runner log."""
    blocks: list[list[str]] = []
    cur: list[str] = []
    for line in str(log_text or "").splitlines():
        cur.append(line)
        if "[shobdo-wave] Stopped " in line:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    for blk in reversed(blocks):
        joined = "\n".join(blk).strip()
        if joined:
            return joined
    return ""


def _read_job_failure_logs(
    out_dir: Path,
    session_name: str,
    *,
    wave_log_offset: int = 0,
    max_bytes: int = 16384,
) -> str:
    """Read only the latest attempt tail of wave runner and daemon launch logs."""
    chunks: list[str] = []
    wave_log = Path(out_dir) / f"wave_runner_{session_name}.log"
    if wave_log.is_file():
        try:
            raw = wave_log.read_bytes()
            if wave_log_offset > 0 and wave_log_offset < len(raw):
                raw = raw[wave_log_offset:]
            elif len(raw) > max_bytes:
                raw = raw[-max_bytes:]
            text = raw.decode("utf-8", errors="replace")
            latest = extract_latest_wave_log_block(text)
            if latest:
                chunks.append(latest)
        except OSError:
            pass

    for path in (
        Path(out_dir) / f"daemon_launch_{session_name}.log",
        Path(out_dir) / f"wave_exec_{session_name}.log",
    ):
        if not path.is_file():
            continue
        try:
            raw = path.read_bytes()
            if len(raw) > max_bytes:
                raw = raw[-max_bytes:]
            text = raw.decode("utf-8", errors="replace").strip()
            if text:
                chunks.append(text)
        except OSError:
            continue
    return "\n".join(chunks)


def _should_exclude_tar_relpath(rel_posix: str, is_dir: bool) -> bool:
    parts = [p for p in rel_posix.split("/") if p]
    if not parts:
        return True
    for part in parts:
        if part in TAR_EXCLUDED_DIR_NAMES or part == ".DS_Store":
            return True
    # Exclude results/telemetry/ar_* wave output directories
    if len(parts) >= 3 and parts[0] == "results" and parts[1] == "telemetry" and parts[2].startswith("ar_"):
        return True
    if not is_dir:
        name = parts[-1]
        if fnmatch.fnmatch(name, "*.pyc") or fnmatch.fnmatch(name, "*.pyo"):
            return True
        suffix = Path(name).suffix.lower()
        if suffix in TAR_EXCLUDED_FILE_SUFFIXES:
            return True
    return False


def package_job_tarball(
    repo_root: Path,
    job: JobSpec,
    tar_dir: Path,
) -> Path:
    """Build a minimal lean source tarball for `job` atomically.

    Includes core Python packages, scripts, provenance registry, baseline JSON telemetry
    (excluding `results/telemetry/ar_*`, `.git`, `__pycache__`, and large binary blobs),
    plus any paths explicitly listed in `job.extra_paths`.
    """
    repo = Path(repo_root).resolve()
    out_dir = Path(tar_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", job.job_id.lower())
    final_tar = out_dir / f"shobdo_{safe_id}_src.tar.gz"
    tmp_tar = out_dir / f".shobdo_{safe_id}_src.tar.gz.tmp.{os.getpid()}"

    added_arcnames: set[str] = set()

    def _add_file(tf: tarfile.TarFile, abs_path: Path, rel_posix: str) -> None:
        if rel_posix in added_arcnames:
            return
        tf.add(abs_path, arcname=rel_posix, recursive=False)
        added_arcnames.add(rel_posix)

    try:
        with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
            # 1. Lean base source roots
            for root_rel in LEAN_TAR_BASE_ROOTS:
                src = repo / root_rel
                if not src.exists():
                    continue
                if src.is_file():
                    rel_posix = src.relative_to(repo).as_posix()
                    if not _should_exclude_tar_relpath(rel_posix, is_dir=False):
                        _add_file(tf, src, rel_posix)
                    continue
                for dirpath, dirnames, filenames in os.walk(src):
                    cur = Path(dirpath)
                    rel_dir = cur.relative_to(repo).as_posix()
                    # Prune excluded directories in-place
                    dirnames[:] = sorted(
                        d
                        for d in dirnames
                        if not _should_exclude_tar_relpath(f"{rel_dir}/{d}", is_dir=True)
                    )
                    for fname in sorted(filenames):
                        fpath = cur / fname
                        if not fpath.is_file() or fpath.is_symlink():
                            continue
                        rel_file = fpath.relative_to(repo).as_posix()
                        if _should_exclude_tar_relpath(rel_file, is_dir=False):
                            continue
                        _add_file(tf, fpath, rel_file)

            # 2. Top-level baseline telemetry JSONs only (never ar_* subdirs or tarballs)
            telemetry_dir = repo / "results" / "telemetry"
            if telemetry_dir.is_dir():
                for item in sorted(telemetry_dir.iterdir(), key=lambda p: p.name):
                    if item.is_file() and not item.is_symlink() and item.suffix.lower() == ".json":
                        _add_file(tf, item, item.relative_to(repo).as_posix())

            # 3. Explicit per-job extra_paths (e.g. Ear ONNX + meta for EXP-SENSE-008)
            for extra in job.extra_paths:
                extra_path = (repo / extra).resolve()
                try:
                    rel = extra_path.relative_to(repo)
                except ValueError as exc:
                    raise ValueError(
                        f"extra_path {extra!r} escapes repo root {repo}"
                    ) from exc
                if not extra_path.exists():
                    continue
                if extra_path.is_file():
                    _add_file(tf, extra_path, rel.as_posix())
                elif extra_path.is_dir():
                    for dirpath, dirnames, filenames in os.walk(extra_path):
                        cur = Path(dirpath)
                        dirnames[:] = sorted(
                            d for d in dirnames if d not in TAR_EXCLUDED_DIR_NAMES
                        )
                        for fname in sorted(filenames):
                            fpath = cur / fname
                            if fpath.is_file() and not fpath.is_symlink():
                                _add_file(tf, fpath, fpath.relative_to(repo).as_posix())

        os.replace(tmp_tar, final_tar)
        return final_tar
    except Exception:
        if tmp_tar.exists():
            try:
                tmp_tar.unlink()
            except OSError:
                pass
        raise


def build_wave_command(
    repo_root: Path,
    job: JobSpec,
    slot_cfg: Path,
    tar_path: Path,
) -> list[str]:
    """Build exact 7-argument CLI invocation for `ops/colab_templates/run_wave_slot.sh`."""
    wave_script = Path(repo_root) / WAVE_RUNNER_REL
    out_dir = Path(job.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path(repo_root) / out_dir).resolve()
    return [
        "bash",
        str(wave_script),
        job.session_name,
        ",".join(job.tiers),
        str(Path(slot_cfg)),
        str(Path(tar_path)),
        job.script,
        str(out_dir),
        ",".join(job.downloads),
    ]


def build_wave_env(
    job: JobSpec,
    base_env: Mapping[str, str] | None = None,
    *,
    colab_account: str | None = None,
) -> dict[str, str]:
    """Build subprocess environment faithfully wiring both `run_wave_slot.sh` vars and `SHOBDO_*` aliases."""
    env = dict(os.environ if base_env is None else base_env)
    path_val = env.get("PATH", "")
    local_bin = "/home/ubuntu/.local/bin"
    if local_bin not in path_val.split(":"):
        env["PATH"] = f"{path_val}:{local_bin}" if path_val else local_bin

    high_mem_str = "1" if job.high_mem else "0"
    timeout_str = str(int(job.colab_timeout))

    # Native `ops/colab_templates/run_wave_slot.sh` env vars:
    env["SCRIPT_ARGS"] = job.script_args
    env["COLAB_HIGH_MEM"] = high_mem_str
    env["EXEC_TIMEOUT"] = timeout_str
    if colab_account:
        env["COLAB_ACCOUNT"] = str(colab_account)

    # Explicit `SHOBDO_*` aliases for contract compatibility:
    env["SHOBDO_SCRIPT_ARGS"] = job.script_args
    env["SHOBDO_HIGH_MEM"] = high_mem_str
    env["SHOBDO_COLAB_TIMEOUT"] = timeout_str
    return env


def _default_colab_env(*, colab_account: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    path_val = env.get("PATH", "")
    local_bin = "/home/ubuntu/.local/bin"
    if local_bin not in path_val.split(":"):
        env["PATH"] = f"{path_val}:{local_bin}" if path_val else local_bin
    if colab_account:
        env["COLAB_ACCOUNT"] = str(colab_account)
    return env


def _default_colab_runner(
    args: Sequence[str],
    timeout_sec: float = 45.0,
    *,
    colab_account: str | None = None,
) -> tuple[int, str, str]:
    """Execute a `colab` CLI command non-interactively with stdin detached."""
    try:
        proc = subprocess.run(
            ["colab", *args],
            env=_default_colab_env(colab_account=colab_account),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        return 124, str(exc.stdout or ""), f"colab command timed out: {exc}"
    except FileNotFoundError as exc:
        return 127, "", f"colab binary not found: {exc}"


# ---------------------------------------------------------------------------
# Autonomous Fleet Orchestrator Daemon
# ---------------------------------------------------------------------------


ColabRunnerFn = Callable[[Sequence[str], float], tuple[int, str, str]]
ProcessScannerFn = Callable[[Path, str], list[RunnerProcess]]
PidAliveFn = Callable[[int], bool]
SpawnWaveFn = Callable[[list[str], dict[str, str], Path], Any]


class ShobdoFleetDaemon:
    """24-Hour autonomous multi-slot Colab Ultra fleet scheduler."""

    def __init__(
        self,
        jobs: Sequence[JobSpec],
        *,
        repo_root: Path = REPO_ROOT,
        slot_dir: Path = DEFAULT_SLOT_DIR,
        state_file: Path = DEFAULT_STATE_FILE,
        tar_dir: Path = DEFAULT_TAR_DIR,
        max_account_slots: int = DEFAULT_MAX_ACCOUNT_SLOTS,
        min_cu_reserve: float = DEFAULT_MIN_CU_RESERVE,
        poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
        max_hours: float = DEFAULT_MAX_HOURS,
        retry_backoff_sec: float = DEFAULT_RETRY_BACKOFF_SEC,
        owned_prefix: str = DEFAULT_OWNED_PREFIX,
        dry_run: bool = False,
        reset_state: bool = False,
        force_rerun: bool = False,
        colab_account: str | None = None,
        colab_runner: ColabRunnerFn | None = None,
        process_scanner: ProcessScannerFn | None = None,
        pid_alive_fn: PidAliveFn | None = None,
        spawn_wave_fn: SpawnWaveFn | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if max_account_slots < 1:
            raise ValueError("max_account_slots must be >= 1")
        if min_cu_reserve < 0.0:
            raise ValueError("min_cu_reserve must be >= 0")
        if poll_interval_sec < 0.0:
            raise ValueError("poll_interval_sec must be >= 0")
        if max_hours <= 0.0:
            raise ValueError("max_hours must be > 0")
        if not owned_prefix or not owned_prefix.strip():
            raise ValueError("owned_prefix must be non-empty")

        self.repo_root = Path(repo_root).resolve()
        self.slot_dir = Path(slot_dir).resolve()
        self.state_file = Path(state_file)
        self.tar_dir = Path(tar_dir)
        self.max_account_slots = int(max_account_slots)
        self.min_cu_reserve = float(min_cu_reserve)
        self.poll_interval_sec = float(poll_interval_sec)
        self.max_hours = float(max_hours)
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.owned_prefix = str(owned_prefix)
        self.dry_run = bool(dry_run)
        self.force_rerun = bool(force_rerun)
        clean_acc = str(colab_account).strip() if colab_account is not None else ""
        self.colab_account: str | None = clean_acc or None

        self._colab_runner: ColabRunnerFn = colab_runner or (
            lambda cmd_args, timeout_sec=45.0: _default_colab_runner(
                cmd_args, timeout_sec=timeout_sec, colab_account=self.colab_account
            )
        )
        self._process_scanner: ProcessScannerFn = process_scanner or scan_wave_runner_processes
        self._pid_alive: PidAliveFn = pid_alive_fn or is_pid_alive
        self._spawn_wave: SpawnWaveFn = spawn_wave_fn or self._default_spawn_wave
        self._clock: Callable[[], float] = clock_fn or time.time
        self._sleep: Callable[[float], None] = sleep_fn or time.sleep

        # Validate every job session_name and GPU tier upfront
        self.jobs: list[JobSpec] = []
        self._job_by_id: dict[str, JobSpec] = {}
        for job in jobs:
            validate_owned_session_name(job.session_name, owned_prefix=self.owned_prefix)
            validate_gpu_tiers(job.tiers)
            for adopt_name in job.effective_adopt_sessions():
                validate_owned_session_name(adopt_name, owned_prefix=self.owned_prefix)
            if job.job_id in self._job_by_id:
                raise ValueError(f"Duplicate job_id {job.job_id!r}")
            self.jobs.append(job)
            self._job_by_id[job.job_id] = job

        self.started_at_ts: float = self._clock()
        self.started_at_utc: str = utc_now_iso(self.started_at_ts)
        self.sweep_count: int = 0
        self.cu_kill_switch_triggered: bool = False
        self.cu_kill_switch_reason: str | None = None
        self.cu_snapshots: list[dict[str, Any]] = []
        self.orphans_reaped: list[dict[str, Any]] = []
        self.last_inventory_summary: dict[str, Any] = {}
        self.last_usage: dict[str, Any] | None = None
        self.stop_requested: bool = False

        # Live Popen handles for jobs spawned directly by this daemon instance
        self._child_procs: dict[str, Any] = {}

        # Runtime state keyed by job_id (preserving queue order)
        self.job_states: dict[str, JobRuntimeState] = {
            job.job_id: self._fresh_job_state(job) for job in self.jobs
        }
        if not reset_state:
            self._load_persisted_state()

    def _fresh_job_state(self, job: JobSpec) -> JobRuntimeState:
        return JobRuntimeState(
            job_id=job.job_id,
            session_name=job.session_name,
            script=job.script,
            script_args=job.script_args,
            tiers=list(job.tiers),
            out_dir=str(self._resolve_out_dir(job)),
            downloads=list(job.downloads),
            status="pending",
            max_retries=job.max_retries,
        )

    def _resolve_out_dir(self, job: JobSpec) -> Path:
        p = Path(job.out_dir)
        return p if p.is_absolute() else (self.repo_root / p).resolve()

    def _load_persisted_state(self) -> None:
        if not self.state_file.is_file():
            return
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        saved_jobs = raw.get("jobs")
        if isinstance(saved_jobs, dict):
            for job_id, st_dict in saved_jobs.items():
                if job_id not in self.job_states or not isinstance(st_dict, dict):
                    continue
                cur = self.job_states[job_id]
                saved_status = str(st_dict.get("status") or "pending")
                if saved_status in VALID_JOB_STATUSES:
                    cur.status = saved_status
                cur.slot_index = st_dict.get("slot_index")
                cur.slot_cfg = st_dict.get("slot_cfg")
                cur.endpoint = st_dict.get("endpoint")
                cur.pid = st_dict.get("pid")
                cur.tarball_path = st_dict.get("tarball_path")
                cur.started_at_utc = st_dict.get("started_at_utc")
                cur.finished_at_utc = st_dict.get("finished_at_utc")
                cur.adopted_at_utc = st_dict.get("adopted_at_utc")
                cur.retries = int(st_dict.get("retries") or 0)
                cur.next_retry_at_utc = st_dict.get("next_retry_at_utc")
                cur.next_retry_at_ts = st_dict.get("next_retry_at_ts")
                cur.last_error = st_dict.get("last_error")
                cur.last_failure_kind = st_dict.get("last_failure_kind")
                cur.note = st_dict.get("note")
                cur.wave_log_offset = int(st_dict.get("wave_log_offset") or 0)
                if isinstance(st_dict.get("downloaded_files"), list):
                    cur.downloaded_files = [str(x) for x in st_dict["downloaded_files"]]
        saved_cu = raw.get("cu_snapshots")
        if isinstance(saved_cu, list):
            self.cu_snapshots = [x for x in saved_cu if isinstance(x, dict)][-MAX_CU_HISTORY:]
        saved_orphans = raw.get("orphans_reaped")
        if isinstance(saved_orphans, list):
            self.orphans_reaped = [x for x in saved_orphans if isinstance(x, dict)][-MAX_CU_HISTORY:]

    # ------------------------------------------------------------------
    # Colab CLI Operations (Strictly Guarded)
    # ------------------------------------------------------------------

    def query_sessions(self) -> FleetInventory:
        """Query live `colab sessions` and reconcile against Shobdo's own `slot*.json` dir."""
        slot_entries = load_owned_slot_entries(self.slot_dir, owned_prefix=self.owned_prefix)
        rc, out, err = self._colab_runner(["sessions"], 45.0)
        combined = f"{out}\n{err}".strip()
        if rc != 0:
            return reconcile_fleet_inventory(
                (),
                slot_entries,
                query_ok=False,
                error=f"colab sessions exited rc={rc}: {combined[:300]}",
            )
        assignments = parse_colab_sessions_output(combined)
        return reconcile_fleet_inventory(assignments, slot_entries, query_ok=True, error=None)

    def query_usage(self, *, now_ts: float | None = None) -> UsageSnapshot:
        """Query live `colab usage` and record snapshot."""
        ts = self._clock() if now_ts is None else float(now_ts)
        rc, out, err = self._colab_runner(["usage"], 45.0)
        combined = f"{out}\n{err}".strip()
        if rc != 0:
            snap = UsageSnapshot(
                balance_cu=None,
                usage_rate_per_hr=None,
                active_assignments=None,
                raw_ok=False,
                checked_at_utc=utc_now_iso(ts),
                error=f"colab usage exited rc={rc}: {combined[:300]}",
            )
        else:
            snap = parse_colab_usage_output(combined, now_ts=ts)

        snap_dict = asdict(snap)
        self.last_usage = snap_dict
        self.cu_snapshots.append(snap_dict)
        if len(self.cu_snapshots) > MAX_CU_HISTORY:
            self.cu_snapshots = self.cu_snapshots[-MAX_CU_HISTORY:]
        return snap

    def stop_owned_session(self, session_name: str, slot_cfg: Path) -> bool:
        """Stop ONLY a verified Shobdo-owned session inside `self.slot_dir/slotN.json`.

        Enforces `assert_owned_stop_target` before executing `colab --config <slot_cfg> stop -s <session>`.
        Foreign sessions, non-`shobdo-` names, symlinks, and configs outside `self.slot_dir`
        raise PermissionError and NEVER invoke `colab stop`.
        """
        verified_cfg = assert_owned_stop_target(
            session_name,
            slot_cfg,
            self.slot_dir,
            owned_prefix=self.owned_prefix,
            require_present_in_slot=True,
        )
        rc, _out, _err = self._colab_runner(
            ["--config", str(verified_cfg), "stop", "-s", session_name],
            60.0,
        )
        return rc == 0

    def _prune_stale_slot_entry(
        self,
        slot_cfg: Path,
        session_name: str,
        inventory: FleetInventory,
    ) -> None:
        """Remove a confirmed-dead local key from a Shobdo `slotN.json` before reusing the slot."""
        if not inventory.query_ok or not slot_cfg.is_file() or slot_cfg.is_symlink():
            return
        active_owned = {item.slot_entry.session_name for item in inventory.owned_active}
        if session_name in active_owned:
            return
        verified_cfg = assert_owned_stop_target(
            session_name,
            slot_cfg,
            self.slot_dir,
            owned_prefix=self.owned_prefix,
            require_present_in_slot=False,
        )
        try:
            payload = json.loads(verified_cfg.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(payload, dict) or session_name not in payload:
            return
        payload.pop(session_name, None)
        tmp_cfg = verified_cfg.parent / f".{verified_cfg.name}.tmp.{os.getpid()}"
        tmp_cfg.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_cfg, verified_cfg)

    def _default_spawn_wave(
        self,
        cmd: list[str],
        env: dict[str, str],
        launch_log: Path,
    ) -> subprocess.Popen[bytes]:
        launch_log.parent.mkdir(parents=True, exist_ok=True)
        fh = launch_log.open("wb")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            fh.close()
        return proc

    # ------------------------------------------------------------------
    # Orchestration Sweep Helpers
    # ------------------------------------------------------------------

    def _check_cu_budget_for_launch(self, usage: UsageSnapshot) -> tuple[bool, str | None]:
        if not usage.raw_ok or usage.balance_cu is None:
            return False, f"cu_usage_unavailable: {usage.error}"
        if usage.balance_cu < self.min_cu_reserve:
            reason = (
                f"balance_cu ({usage.balance_cu:.2f}) < min_cu_reserve ({self.min_cu_reserve:.2f})"
            )
            self.cu_kill_switch_triggered = True
            self.cu_kill_switch_reason = reason
            return False, reason
        return True, None

    def _reconcile_running_jobs(self, now_ts: float) -> None:
        """Check status of all currently `running` or `adopted_running` jobs."""
        now_iso = utc_now_iso(now_ts)
        for job in self.jobs:
            st = self.job_states[job.job_id]
            if st.status not in ("running", "adopted_running"):
                continue

            out_dir = self._resolve_out_dir(job)
            child = self._child_procs.get(job.job_id)
            child_rc: int | None = None
            still_alive = False

            if child is not None:
                child_rc = child.poll()
                still_alive = child_rc is None
                if not still_alive:
                    self._child_procs.pop(job.job_id, None)
            elif st.pid is not None:
                still_alive = self._pid_alive(int(st.pid))

            if still_alive:
                continue

            # Process has exited: check if expected outputs landed cleanly
            harvested_ok, files = outputs_already_harvested(out_dir, job.downloads)
            if harvested_ok and (child_rc is None or child_rc == 0):
                st.status = "completed"
                st.finished_at_utc = now_iso
                st.downloaded_files = files
                st.pid = None
                st.last_error = None
                st.last_failure_kind = None
                st.next_retry_at_utc = None
                st.next_retry_at_ts = None
                st.note = "harvested_cleanly"
                continue

            # Non-zero exit or missing artifacts: classify failure and schedule backoff retry
            log_tail = _read_job_failure_logs(
                out_dir,
                st.session_name,
                wave_log_offset=st.wave_log_offset,
            )
            failure_kind = classify_wave_failure(log_tail)
            rc_desc = f"rc={child_rc}" if child_rc is not None else "adopted_runner_exited_without_outputs"
            summary_tail = _extract_last_nonempty_line(log_tail)
            st.last_error = f"{rc_desc}: {summary_tail}" if summary_tail else rc_desc
            st.last_failure_kind = failure_kind
            st.pid = None

            if failure_kind == "script_error":
                st.status = "failed"
                st.finished_at_utc = now_iso
                st.note = "remote_script_failed_no_retry"
                continue

            # Transient allocation/network failure or unknown error: retry up to max_retries
            st.retries += 1
            if st.retries <= st.max_retries:
                delay = min(
                    self.retry_backoff_sec * (2 ** (st.retries - 1)),
                    DEFAULT_RETRY_BACKOFF_MAX_SEC,
                )
                retry_ts = now_ts + delay
                st.status = "pending"
                st.next_retry_at_ts = retry_ts
                st.next_retry_at_utc = utc_now_iso(retry_ts)
                st.slot_index = None
                st.slot_cfg = None
                st.endpoint = None
                st.note = f"retry_{st.retries}_of_{st.max_retries}_after_{int(delay)}s"
            else:
                st.status = "failed"
                st.finished_at_utc = now_iso
                st.last_failure_kind = f"{failure_kind}_exhausted"
                st.note = f"exhausted_{st.max_retries}_retries"

    def _adopt_running_sessions(
        self,
        inventory: FleetInventory,
        runners: Sequence[RunnerProcess],
        now_ts: float,
    ) -> list[dict[str, Any]]:
        """Adopt any live Shobdo runner processes matching jobs in the queue (e.g. EXP-READ-006)."""
        adopted: list[dict[str, Any]] = []
        now_iso = utc_now_iso(now_ts)

        runner_by_session: dict[str, RunnerProcess] = {}
        for proc in runners:
            runner_by_session.setdefault(proc.session_name, proc)

        owned_by_session: dict[str, OwnedActiveSession] = {
            item.slot_entry.session_name: item for item in inventory.owned_active
        }

        for job in self.jobs:
            st = self.job_states[job.job_id]
            if st.status in ("completed", "running"):
                continue
            if st.status == "adopted_running":
                # Keep endpoint metadata refreshed while adopted job runs
                owned_item = owned_by_session.get(st.session_name)
                if owned_item is not None:
                    st.endpoint = owned_item.assignment.endpoint
                continue

            matched_runner: RunnerProcess | None = None
            matched_session_name: str | None = None
            for cand_name in job.effective_adopt_sessions():
                if cand_name in runner_by_session:
                    matched_runner = runner_by_session[cand_name]
                    matched_session_name = cand_name
                    break

            if matched_runner is None or matched_session_name is None:
                continue

            owned_item = owned_by_session.get(matched_session_name)
            st.status = "adopted_running"
            st.session_name = matched_session_name
            st.pid = matched_runner.pid
            st.slot_index = matched_runner.slot_index
            st.slot_cfg = str(matched_runner.slot_cfg)
            st.endpoint = owned_item.assignment.endpoint if owned_item else st.endpoint
            st.adopted_at_utc = now_iso
            if not st.started_at_utc:
                st.started_at_utc = now_iso
            st.note = f"adopted_{matched_runner.kind}_pid_{matched_runner.pid}"
            adopted.append(
                {
                    "job_id": job.job_id,
                    "session_name": matched_session_name,
                    "pid": matched_runner.pid,
                    "slot_index": matched_runner.slot_index,
                    "slot_cfg": str(matched_runner.slot_cfg),
                    "endpoint": st.endpoint,
                }
            )
        return adopted

    def _reap_owned_orphans(
        self,
        inventory: FleetInventory,
        runners: Sequence[RunnerProcess],
        now_ts: float,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Stop ONLY Shobdo-owned active sessions in `slot_dir/slotN.json` whose runner PID died.

        Returns `(reaped, would_reap)` where `would_reap` is populated in `--dry-run`.
        Foreign active sessions are NEVER inspected as stop candidates.
        """
        live_runner_sessions = {p.session_name for p in runners}
        managed_live_sessions = {
            st.session_name
            for st in self.job_states.values()
            if st.status in ("running", "adopted_running")
            and (
                (st.job_id in self._child_procs and self._child_procs[st.job_id].poll() is None)
                or (st.pid is not None and self._pid_alive(int(st.pid)))
            )
        }
        protected_sessions = live_runner_sessions | managed_live_sessions

        reaped: list[dict[str, Any]] = []
        would_reap: list[dict[str, Any]] = []
        now_iso = utc_now_iso(now_ts)

        for owned_item in inventory.owned_active:
            entry = owned_item.slot_entry
            if entry.session_name in protected_sessions:
                continue
            record = {
                "ts_utc": now_iso,
                "session_name": entry.session_name,
                "slot_index": entry.slot_index,
                "slot_cfg": str(entry.slot_cfg),
                "endpoint": owned_item.assignment.endpoint,
            }
            if self.dry_run:
                would_reap.append(record)
                continue
            stopped = self.stop_owned_session(entry.session_name, entry.slot_cfg)
            record["stopped"] = stopped
            reaped.append(record)
            self.orphans_reaped.append(record)
            if len(self.orphans_reaped) > MAX_CU_HISTORY:
                self.orphans_reaped = self.orphans_reaped[-MAX_CU_HISTORY:]

        return reaped, would_reap

    def _refresh_queue_readiness(self, now_ts: float) -> None:
        """Detect pre-harvested outputs and missing/newly-created experiment scripts."""
        now_iso = utc_now_iso(now_ts)
        for job in self.jobs:
            st = self.job_states[job.job_id]
            if st.status in ("running", "adopted_running", "completed", "failed"):
                continue

            out_dir = self._resolve_out_dir(job)
            if not self.force_rerun:
                harvested_ok, files = outputs_already_harvested(out_dir, job.downloads)
                if harvested_ok:
                    st.status = "completed"
                    st.finished_at_utc = st.finished_at_utc or now_iso
                    st.downloaded_files = files
                    st.note = "already_harvested"
                    continue

            script_path = self.repo_root / job.script
            if not script_path.is_file():
                st.status = "skipped_missing_script"
                st.note = f"missing_script:{job.script}"
            elif st.status == "skipped_missing_script":
                st.status = "pending"
                st.note = "script_discovered"

    def _select_free_slot_index(
        self,
        job: JobSpec,
        occupied_slots: set[int],
    ) -> int:
        if job.preferred_slot is not None and job.preferred_slot not in occupied_slots:
            return job.preferred_slot
        idx = 0
        while idx in occupied_slots:
            idx += 1
        return idx

    def _occupied_slot_indices(
        self,
        inventory: FleetInventory,
        runners: Sequence[RunnerProcess],
    ) -> set[int]:
        occupied = set(inventory.occupied_slot_indices())
        for proc in runners:
            if proc.slot_index is not None:
                occupied.add(proc.slot_index)
        for st in self.job_states.values():
            if st.status in ("running", "adopted_running") and st.slot_index is not None:
                occupied.add(int(st.slot_index))
        return occupied

    def _unregistered_running_count(self, inventory: FleetInventory) -> int:
        """Count managed running jobs still mid-provisioning before appearing in `colab sessions`."""
        active_owned_names = {item.slot_entry.session_name for item in inventory.owned_active}
        count = 0
        for st in self.job_states.values():
            if st.status in ("running", "adopted_running") and st.session_name not in active_owned_names:
                count += 1
        return count

    def _eligible_pending_jobs(self, now_ts: float) -> list[JobSpec]:
        eligible: list[JobSpec] = []
        for job in self.jobs:
            st = self.job_states[job.job_id]
            if st.status != "pending":
                continue
            if st.next_retry_at_ts is not None and now_ts < float(st.next_retry_at_ts):
                continue
            eligible.append(job)
        return eligible

    # ------------------------------------------------------------------
    # State Persistence & Public Sweep/Run API
    # ------------------------------------------------------------------

    def build_state_payload(
        self,
        *,
        now_ts: float | None = None,
        sweep_events: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = self._clock() if now_ts is None else float(now_ts)
        status_counts: dict[str, int] = {k: 0 for k in sorted(VALID_JOB_STATUSES)}
        for st in self.job_states.values():
            status_counts[st.status] = status_counts.get(st.status, 0) + 1

        payload: dict[str, Any] = {
            "schema_version": 1,
            "daemon": "shobdo_fleet_daemon",
            "dry_run": self.dry_run,
            "updated_at_utc": utc_now_iso(ts),
            "started_at_utc": self.started_at_utc,
            "elapsed_sec": round(max(0.0, ts - self.started_at_ts), 2),
            "sweep_count": self.sweep_count,
            "config": {
                "repo_root": str(self.repo_root),
                "slot_dir": str(self.slot_dir),
                "state_file": str(self.state_file),
                "tar_dir": str(self.tar_dir),
                "max_account_slots": self.max_account_slots,
                "min_cu_reserve": self.min_cu_reserve,
                "poll_interval_sec": self.poll_interval_sec,
                "max_hours": self.max_hours,
                "retry_backoff_sec": self.retry_backoff_sec,
                "owned_prefix": self.owned_prefix,
                "colab_account": self.colab_account,
            },
            "cu_kill_switch_triggered": self.cu_kill_switch_triggered,
            "cu_kill_switch_reason": self.cu_kill_switch_reason,
            "last_usage": self.last_usage,
            "inventory": self.last_inventory_summary,
            "status_counts": status_counts,
            "queue_order": [job.job_id for job in self.jobs],
            "jobs": {job.job_id: self.job_states[job.job_id].to_dict() for job in self.jobs},
            "cu_snapshots": list(self.cu_snapshots),
            "orphans_reaped": list(self.orphans_reaped),
        }
        if sweep_events is not None:
            payload["last_sweep"] = dict(sweep_events)
        return payload

    def save_state(
        self,
        *,
        now_ts: float | None = None,
        sweep_events: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = self.build_state_payload(now_ts=now_ts, sweep_events=sweep_events)
        if self.dry_run:
            return payload
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_file.parent / f".{self.state_file.name}.tmp.{os.getpid()}"
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self.state_file)
        return payload

    def sweep(self, now_ts: float | None = None) -> dict[str, Any]:
        """Run one complete orchestration sweep: reconcile, adopt, reap orphans, claim free slots."""
        ts = self._clock() if now_ts is None else float(now_ts)
        self.sweep_count += 1

        # 1. Reconcile running/adopted jobs whose runner processes finished
        self._reconcile_running_jobs(ts)

        # 2. Query live account sessions + local wave runner processes
        inventory = self.query_sessions()
        runners = self._process_scanner(self.slot_dir, self.owned_prefix)

        # 3. Adopt already-running Shobdo sessions matching queued jobs
        adopted = self._adopt_running_sessions(inventory, runners, ts)

        # 4. Reap orphaned Shobdo-owned sessions whose runner PID died (NEVER touch foreign)
        reaped_orphans, would_reap_orphans = self._reap_owned_orphans(inventory, runners, ts)
        if reaped_orphans:
            inventory = self.query_sessions()

        # 5. Refresh queue readiness (already harvested / missing scripts)
        self._refresh_queue_readiness(ts)

        # 6. Query live CU usage & check reserve kill-switch
        usage = self.query_usage(now_ts=ts)
        cu_ok, cu_block_reason = self._check_cu_budget_for_launch(usage)

        # 7. Calculate genuinely free account slots (respecting foreign + owned + mid-provisioning)
        raw_free = inventory.available_slots(self.max_account_slots)
        unreg = self._unregistered_running_count(inventory)
        effective_free = max(0, raw_free - unreg)
        occupied_slots = self._occupied_slot_indices(inventory, runners)

        self.last_inventory_summary = {
            "query_ok": inventory.query_ok,
            "error": inventory.error,
            "total_active": inventory.total_active,
            "owned_active_count": len(inventory.owned_active),
            "foreign_active_count": len(inventory.foreign_active),
            "unregistered_running_count": unreg,
            "free_slots": effective_free,
            "owned_active": [
                {
                    "session_name": item.slot_entry.session_name,
                    "slot_index": item.slot_entry.slot_index,
                    "slot_cfg": str(item.slot_entry.slot_cfg),
                    "endpoint": item.assignment.endpoint,
                    "hardware": item.assignment.hardware or item.slot_entry.accelerator,
                }
                for item in inventory.owned_active
            ],
            "foreign_active": [
                {
                    "label": item.label,
                    "endpoint": item.endpoint,
                    "hardware": item.hardware,
                    "shape": item.shape,
                    "variant": item.variant,
                }
                for item in inventory.foreign_active
            ],
        }

        launched: list[dict[str, Any]] = []
        planned_launches: list[dict[str, Any]] = []
        launch_halted_reason: str | None = cu_block_reason

        # 8. Auto-claim free slots in strict priority order
        if effective_free > 0 and cu_ok and not self.cu_kill_switch_triggered:
            candidates = self._eligible_pending_jobs(ts)
            for idx, job in enumerate(candidates):
                if effective_free <= 0:
                    break
                # Re-verify live CU balance before every subsequent live launch
                if not self.dry_run and idx > 0:
                    usage = self.query_usage(now_ts=self._clock())
                    cu_ok, cu_block_reason = self._check_cu_budget_for_launch(usage)
                    if not cu_ok:
                        launch_halted_reason = cu_block_reason
                        break

                slot_idx = self._select_free_slot_index(job, occupied_slots)
                slot_cfg = self.slot_dir / f"slot{slot_idx}.json"
                occupied_slots.add(slot_idx)
                effective_free -= 1

                if self.dry_run:
                    tar_preview = self.tar_dir / f"shobdo_{re.sub(r'[^A-Za-z0-9._-]+', '_', job.job_id.lower())}_src.tar.gz"
                    planned_launches.append(
                        {
                            "job_id": job.job_id,
                            "session_name": job.session_name,
                            "slot_index": slot_idx,
                            "slot_cfg": str(slot_cfg),
                            "tiers": list(job.tiers),
                            "script": job.script,
                            "script_args": job.script_args,
                            "extra_paths": list(job.extra_paths),
                            "command": build_wave_command(self.repo_root, job, slot_cfg, tar_preview),
                        }
                    )
                    continue

                self.slot_dir.mkdir(parents=True, exist_ok=True)
                self._prune_stale_slot_entry(slot_cfg, job.session_name, inventory)
                tar_path = package_job_tarball(self.repo_root, job, self.tar_dir)
                cmd = build_wave_command(self.repo_root, job, slot_cfg, tar_path)
                env = build_wave_env(job, colab_account=self.colab_account)
                out_dir = self._resolve_out_dir(job)
                wave_log = out_dir / f"wave_runner_{job.session_name}.log"
                wave_log_offset = wave_log.stat().st_size if wave_log.is_file() else 0
                launch_log = out_dir / f"daemon_launch_{job.session_name}.log"
                proc = self._spawn_wave(cmd, env, launch_log)
                self._child_procs[job.job_id] = proc

                now_launch_iso = utc_now_iso(self._clock())
                st = self.job_states[job.job_id]
                st.status = "running"
                st.slot_index = slot_idx
                st.slot_cfg = str(slot_cfg)
                st.pid = int(proc.pid)
                st.tarball_path = str(tar_path)
                st.started_at_utc = now_launch_iso
                st.finished_at_utc = None
                st.next_retry_at_utc = None
                st.next_retry_at_ts = None
                st.wave_log_offset = wave_log_offset
                st.note = f"launched_slot_{slot_idx}"

                launched.append(
                    {
                        "job_id": job.job_id,
                        "session_name": job.session_name,
                        "slot_index": slot_idx,
                        "slot_cfg": str(slot_cfg),
                        "pid": int(proc.pid),
                        "tarball_path": str(tar_path),
                    }
                )
                # Persist immediately after each launch so a crash never loses PID tracking
                self.save_state(now_ts=ts)

        sweep_events = {
            "sweep_index": self.sweep_count,
            "ts_utc": utc_now_iso(ts),
            "adopted": adopted,
            "reaped_orphans": reaped_orphans,
            "would_reap_orphans": would_reap_orphans,
            "launched": launched,
            "planned_launches": planned_launches,
            "launch_halted_reason": launch_halted_reason,
        }
        return self.save_state(now_ts=ts, sweep_events=sweep_events)

    def has_active_or_pending_work(self) -> bool:
        """Return True while any job is running, adopted, or pending (and not killed by CU reserve)."""
        any_running = any(
            st.status in ("running", "adopted_running") for st in self.job_states.values()
        )
        if any_running:
            return True
        if self.cu_kill_switch_triggered:
            return False
        return any(st.status == "pending" for st in self.job_states.values())

    def run(self, *, once: bool = False) -> dict[str, Any]:
        """Run one sweep (`--once` / `--dry-run`) or loop up to `--max-hours`."""
        deadline_ts = self.started_at_ts + (self.max_hours * 3600.0)
        last_payload = self.sweep()
        if once or self.dry_run:
            return last_payload

        while not self.stop_requested and self.has_active_or_pending_work():
            now_ts = self._clock()
            if now_ts >= deadline_ts:
                break
            sleep_for = min(self.poll_interval_sec, max(0.0, deadline_ts - now_ts))
            if sleep_for > 0.0:
                self._sleep(sleep_for)
            if self.stop_requested:
                break
            last_payload = self.sweep()

        return self.save_state()


def _extract_last_nonempty_line(text: str) -> str:
    for raw in reversed(text.splitlines()):
        stripped = raw.strip()
        if stripped:
            return stripped[:240]
    return ""


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Shobdo 24-Hour Autonomous Auto-Claiming Multi-Slot Colab Ultra GPU Fleet Orchestrator."
    )
    p.add_argument(
        "--queue-file",
        type=Path,
        default=None,
        help="Optional JSON queue specification file (defaults to built-in Shobdo v2.0 24h Aggressive Frontier Queue).",
    )
    p.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_FILE,
        help=f"Structured live state JSON path (default: {DEFAULT_STATE_FILE}).",
    )
    p.add_argument(
        "--slot-dir",
        type=Path,
        default=DEFAULT_SLOT_DIR,
        help=f"Shobdo-owned Colab slot config directory (default: {DEFAULT_SLOT_DIR}).",
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Path to shobdo-v2 repository root.",
    )
    p.add_argument(
        "--tar-dir",
        type=Path,
        default=DEFAULT_TAR_DIR,
        help=f"Directory for auto-packaged lean source tarballs (default: {DEFAULT_TAR_DIR}).",
    )
    p.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL_SEC,
        help=f"Seconds between orchestration sweeps (default: {DEFAULT_POLL_INTERVAL_SEC}).",
    )
    p.add_argument(
        "--max-hours",
        type=float,
        default=DEFAULT_MAX_HOURS,
        help=f"Maximum daemon runtime in hours (default: {DEFAULT_MAX_HOURS}).",
    )
    p.add_argument(
        "--max-account-slots",
        type=int,
        default=DEFAULT_MAX_ACCOUNT_SLOTS,
        help=f"Total Colab account session cap including foreign sessions (default: {DEFAULT_MAX_ACCOUNT_SLOTS}).",
    )
    p.add_argument(
        "--min-cu-reserve",
        type=float,
        default=DEFAULT_MIN_CU_RESERVE,
        help=f"Halt new launches if live CU balance drops below this floor (default: {DEFAULT_MIN_CU_RESERVE}).",
    )
    p.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Max retries per job on transient allocation failures (default: {DEFAULT_MAX_RETRIES}).",
    )
    p.add_argument(
        "--retry-backoff-sec",
        type=float,
        default=DEFAULT_RETRY_BACKOFF_SEC,
        help=f"Base exponential retry backoff in seconds (default: {DEFAULT_RETRY_BACKOFF_SEC}).",
    )
    p.add_argument(
        "--colab-timeout",
        type=int,
        default=DEFAULT_COLAB_TIMEOUT_SEC,
        help=f"Per-job remote exec timeout seconds passed to run_wave_slot.sh (default: {DEFAULT_COLAB_TIMEOUT_SEC}).",
    )
    p.add_argument(
        "--high-mem",
        action="store_true",
        help="Default COLAB_HIGH_MEM / SHOBDO_HIGH_MEM=1 for jobs without explicit override.",
    )
    p.add_argument(
        "--owned-prefix",
        type=str,
        default=DEFAULT_OWNED_PREFIX,
        help=f"Mandatory session-name ownership prefix (default: {DEFAULT_OWNED_PREFIX}).",
    )
    p.add_argument(
        "--colab-account",
        type=str,
        default=None,
        help="Optional Colab account alias passed via COLAB_ACCOUNT (e.g. karim).",
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Execute a single orchestration sweep and exit.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect live sessions, usage, and queue readiness without launching, stopping, or mutating state.",
    )
    p.add_argument(
        "--reset-state",
        action="store_true",
        help="Ignore existing --state-file history on startup.",
    )
    p.add_argument(
        "--force-rerun",
        action="store_true",
        help="Do not skip pending jobs whose output files already exist on disk.",
    )
    return p


def _install_signal_handlers(daemon: ShobdoFleetDaemon) -> None:
    def _handle_stop(signum: int, _frame: Any) -> None:
        daemon.stop_requested = True

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _handle_stop)
    for ign_name in ("SIGPIPE", "SIGHUP"):
        sig = getattr(signal, ign_name, None)
        if sig is not None:
            signal.signal(sig, signal.SIG_IGN)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.queue_file is not None:
        jobs = load_queue_file(
            args.queue_file,
            owned_prefix=args.owned_prefix,
            default_max_retries=args.max_retries,
            default_colab_timeout=args.colab_timeout,
            default_high_mem=args.high_mem,
        )
    else:
        jobs = default_frontier_queue(
            default_max_retries=args.max_retries,
            default_colab_timeout=args.colab_timeout,
            default_high_mem=args.high_mem,
        )

    daemon = ShobdoFleetDaemon(
        jobs,
        repo_root=args.repo_root,
        slot_dir=args.slot_dir,
        state_file=args.state_file,
        tar_dir=args.tar_dir,
        max_account_slots=args.max_account_slots,
        min_cu_reserve=args.min_cu_reserve,
        poll_interval_sec=args.poll_interval,
        max_hours=args.max_hours,
        retry_backoff_sec=args.retry_backoff_sec,
        owned_prefix=args.owned_prefix,
        dry_run=args.dry_run,
        reset_state=args.reset_state,
        force_rerun=args.force_rerun,
        colab_account=args.colab_account,
    )
    _install_signal_handlers(daemon)
    payload = daemon.run(once=args.once)
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
