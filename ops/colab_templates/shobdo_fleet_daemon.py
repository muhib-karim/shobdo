#!/usr/bin/env python3
"""24-Hour Autonomous Auto-Claiming Multi-Slot Colab Ultra GPU Fleet Orchestrator (pure stdlib)."""
from __future__ import annotations
import argparse, fnmatch, json, os, re, shlex, signal, subprocess, tarfile, time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, make_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT, WAVE_RUNNER_REL = Path(__file__).resolve().parents[2], Path("ops") / "colab_templates" / "run_wave_slot.sh"
ALLOWED_GPU_TIERS, VALID_JOB_STATUSES = frozenset(("T4", "L4", "G4", "A100", "H100", "CPU")), frozenset(("pending", "adopted_running", "running", "completed", "failed", "skipped_missing_script"))
DEFAULT_OWNED_PREFIX, DEFAULT_MAX_ACCOUNT_SLOTS, DEFAULT_MIN_CU_RESERVE = "shobdo-", 5, 250.0
DEFAULT_SLOT_DIR, DEFAULT_STATE_FILE, DEFAULT_TAR_DIR = Path("/home/ubuntu/.cache/shobdo-fleet"), Path("/tmp/shobdo_fleet_state.json"), Path("/tmp/shobdo_fleet_tars")
DEFAULT_POLL_INTERVAL_SEC, DEFAULT_MAX_HOURS, DEFAULT_MAX_RETRIES, DEFAULT_RETRY_BACKOFF_SEC, DEFAULT_RETRY_BACKOFF_MAX_SEC, DEFAULT_COLAB_TIMEOUT_SEC, MAX_CU_HISTORY = 45.0, 24.0, 3, 120.0, 1800.0, 14400, 200
_SLOT_RE, _SESS_RE, _BRACKET_RE = re.compile(r"^slot(\d+)\.json$"), re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$"), re.compile(r"^\[([^\]]+)\]\s+(\S+)(?:\s*\|\s*(.*))?$")
_USAGE_RE = {k: re.compile(p, re.I) for k, p in (("bal", r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)"), ("rate", r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)"), ("act", r"Active assignments:\s*(\d+)"))}
_TRANSIENT_PATS = tuple(re.compile(p, re.I) for p in (r"HTTP\s*(?:503|429)", r"Too Many Requests", r"Allocation refused", r"precondition failed", r"(?:All requested tiers|Tier\s+\S+|Quota|temporarily|capacity).*unavailable", r"Connection was lost", r"Upload attempt \d+/\d+ failed", r"Download failed for", r"timed out|TimeoutExpired"))
_SCRIPT_FAIL_PATS = tuple(re.compile(p, re.I) for p in (r"Remote script exited non-zero", r"\[shobdo-wave-remote\]\s+FAILED\s+rc=", r"Remote output .* missing \(script failed\)"))
LEAN_TAR_BASE_ROOTS = ("shobdo", "shobdo_ear", "shobdo_norm", "shobdo_read", "shobdo_sense", "shobdo_voice", "shobdo_interp", "shobdo_pulse", "bench", "eval", "scripts", "autoresearch", "data", "schemas", "pyproject.toml")
TAR_EXCLUDED_DIR_NAMES = frozenset((".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv", "venv", "node_modules", ".ipynb_checkpoints"))
TAR_EXCLUDED_FILE_SUFFIXES = frozenset((".pyc", ".pyo", ".pyd", ".tmp", ".lock", ".pt", ".pth", ".ckpt", ".onnx", ".bin", ".tar", ".gz", ".tgz", ".zip", ".wav", ".flac", ".mp3", ".mp4", ".png", ".jpg", ".jpeg", ".pdf", ".whl"))
_SOTA_V2_MODELS = tuple(f"web/models/{n}" for n in ("manifest.v2.json", "shobdo-ear-fc22-int8.onnx", "shobdo-ear-kn3-lm.json.gz", "shobdo-ear-meta.json", "shobdo-read-det-int8.onnx", "shobdo-read-rec-int8.onnx", "shobdo-read-meta.json", "shobdo-voice-v2-pro-int8.onnx", "shobdo-voice-v2-pro-int8.json", "shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-lite-int8.json", "shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx", "shobdo-sense-meta.json", "shobdo-sense-tokenizer.json"))
_FRONTIER_SPECS: tuple[tuple[Any, ...], ...] = (
    ("EXP-READ-006", "shobdo-ar-read-006", "scripts/autoresearch_read_v21.py", "--preset exp_read_006_h100", ("L4", "T4"), "results/telemetry/ar_read_006", ("read_v1.json", "read_v1_bundle.tar.gz"), ("web/models/shobdo-read-det-int8.onnx", "web/models/shobdo-read-meta.json"), 0, 0, ("shobdo-ar-read-006",)),
    ("EXP-EAR-010", "shobdo-ar-ear-010", "scripts/autoresearch_ear_v13.py", "--preset exp_ear_010_h100", ("H100", "A100", "G4", "L4"), "results/telemetry/ar_ear_010", ("ear_v1.json", "ear_v1_bundle.tar.gz"), ("web/models/shobdo-voice-v2-lite-int8.onnx", "web/models/shobdo-voice-v2-lite-int8.json"), 16200, None, ()),
    ("EXP-SENSE-008", "shobdo-ar-sense-008", "scripts/autoresearch_sense_v21.py", "--preset exp_sense_008_h100", ("H100", "A100", "G4", "L4", "T4"), "results/telemetry/ar_sense_008", ("sense_v2.json", "sense_v2_bundle.tar.gz"), ("web/models/shobdo-ear-fc22-int8.onnx", "web/models/shobdo-ear-meta.json"), 16200, None, ()),
    ("EXP-VOICE-006", "shobdo-ar-voice-006", "scripts/autoresearch_voice_v21.py", "--preset exp_voice_006_h100", ("H100", "A100", "G4", "L4", "T4"), "results/telemetry/ar_voice_006", ("voice_v2.json", "voice_v2_bundle.tar.gz"), (), 18000, None, ()),
    ("EXP-VAD-001", "shobdo-ar-vad-001", "scripts/autoresearch_pulse_vad.py", "--preset exp_vad_001_t4 --out-dir /content/shobdo/out", ("L4", "T4", "A100"), "results/telemetry/ar_pulse_001", ("pulse_v1.json", "pulse_v1_bundle.tar.gz"), (), 0, None, ()),
    ("EXP-INTERP-003", "shobdo-ar-interp-003", "scripts/colab_exp_sae_interp.py", "--out-dir /content/shobdo/out", ("L4", "T4", "A100"), "results/telemetry/ar_sae_003", ("sae_interp_v1.json",), ("web/models/shobdo-sense-encoder-int8.onnx", "web/models/shobdo-sense-decoder-int8.onnx", "web/models/shobdo-sense-meta.json", "web/models/shobdo-sense-tokenizer.json"), 0, None, ()),
    ("EXP-STRESS-001", "shobdo-ar-stress-001", "scripts/colab_exp_multimodal_stress.py", "--out-dir /content/shobdo/out", ("L4", "T4", "CPU"), "results/telemetry/ar_stress_001", ("multimodal_robustness_v1.json",), _SOTA_V2_MODELS, 0, None, ()),
    ("EXP-SOTA-002", "shobdo-ar-sota-002", "scripts/colab_exp_sota_baselines.py", "--include-sense-banglat5 --out-dir /content/shobdo/out", ("L4", "A100", "T4"), "results/telemetry/ar_sota_002", ("sota_baselines_v1.json",), _SOTA_V2_MODELS, 0, None, ()),
)
@dataclass(frozen=True)
class JobSpec:
    job_id: str; session_name: str; script: str; tiers: tuple[str, ...]; out_dir: str; downloads: tuple[str, ...]; script_args: str = ""; extra_paths: tuple[str, ...] = (); high_mem: bool = False; colab_timeout: int = DEFAULT_COLAB_TIMEOUT_SEC; max_retries: int = DEFAULT_MAX_RETRIES; preferred_slot: int | None = None; adopt_sessions: tuple[str, ...] = ()
    def effective_adopt_sessions(self) -> tuple[str, ...]: return self.adopt_sessions or (self.session_name,)
ActiveAssignment, SlotSessionEntry, OwnedActiveSession, UsageSnapshot, RunnerProcess = (
    make_dataclass("ActiveAssignment", [("label", str), ("endpoint", str), ("hardware", str, ""), ("shape", str, ""), ("variant", str, ""), ("raw_line", str, "")], frozen=True),
    make_dataclass("SlotSessionEntry", [("slot_index", int), ("slot_cfg", Path), ("session_name", str), ("endpoint", str), ("accelerator", str, ""), ("variant", str, ""), ("running", str, "")], frozen=True),
    make_dataclass("OwnedActiveSession", [("assignment", Any), ("slot_entry", Any)], frozen=True),
    make_dataclass("UsageSnapshot", [("balance_cu", Any), ("usage_rate_per_hr", Any), ("active_assignments", Any), ("raw_ok", bool), ("checked_at_utc", str), ("error", Any, None)], frozen=True),
    make_dataclass("RunnerProcess", [("pid", int), ("session_name", str), ("slot_cfg", Path), ("slot_index", Any), ("kind", str), ("cmdline", tuple)], frozen=True),
)
@dataclass(frozen=True)
class FleetInventory:
    all_assignments: tuple[ActiveAssignment, ...]; owned_active: tuple[OwnedActiveSession, ...]; foreign_active: tuple[ActiveAssignment, ...]; stale_local_entries: tuple[SlotSessionEntry, ...]; query_ok: bool = True; error: str | None = None
    total_active = property(lambda s: len(s.all_assignments))
    def available_slots(self, max_account_slots: int = DEFAULT_MAX_ACCOUNT_SLOTS) -> int: return 0 if not self.query_ok else max(0, int(max_account_slots) - self.total_active)
    def occupied_slot_indices(self) -> set[int]: return {e.slot_entry.slot_index for e in self.owned_active}
@dataclass
class JobRuntimeState:
    job_id: str; session_name: str; script: str; script_args: str; tiers: list[str]; out_dir: str; downloads: list[str]; status: str = "pending"; slot_index: int | None = None; slot_cfg: str | None = None; endpoint: str | None = None; pid: int | None = None; tarball_path: str | None = None; started_at_utc: str | None = None; finished_at_utc: str | None = None; adopted_at_utc: str | None = None; retries: int = 0; max_retries: int = DEFAULT_MAX_RETRIES; next_retry_at_utc: str | None = None; next_retry_at_ts: float | None = None; last_error: str | None = None; last_failure_kind: str | None = None; note: str | None = None; wave_log_offset: int = 0; downloaded_files: list[str] = field(default_factory=list)
    def to_dict(self) -> dict[str, Any]: return asdict(self)

def utc_now_iso(now_ts: float | None = None) -> str: return datetime.fromtimestamp(time.time() if now_ts is None else float(now_ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def parse_slot_index(path: Path) -> int | None: return int(m.group(1)) if (m := _SLOT_RE.fullmatch(path.name)) else None
def _norm_strs(val: Any) -> tuple[str, ...]: return () if val is None else tuple(str(x).strip() for x in (val.split(",") if isinstance(val, str) else val) if str(x).strip())
def validate_gpu_tiers(tiers: Sequence[str] | str) -> tuple[str, ...]:
    raw = _norm_strs(tiers)
    if not raw or any(t not in ALLOWED_GPU_TIERS for t in raw): raise ValueError(f"Invalid GPU tiers {tiers!r}")
    return raw
def validate_owned_session_name(session_name: str, owned_prefix: str = DEFAULT_OWNED_PREFIX) -> str:
    if not str(owned_prefix or "").strip(): raise ValueError("owned_prefix must be non-empty")
    name = str(session_name or "").strip()
    if not name.startswith(owned_prefix) or not _SESS_RE.fullmatch(name): raise ValueError(f"Unsafe/non-owned session {name!r}")
    return name
def assert_owned_stop_target(session_name: str, slot_cfg: Path, slot_dir: Path, *, owned_prefix: str = DEFAULT_OWNED_PREFIX, require_present_in_slot: bool = True) -> Path:
    try: validate_owned_session_name(session_name, owned_prefix=owned_prefix)
    except ValueError as exc: raise PermissionError(str(exc)) from exc
    rdir, cfg = Path(slot_dir).resolve(), Path(slot_cfg)
    if cfg.is_symlink() or (rcfg := cfg.resolve()).parent != rdir or parse_slot_index(rcfg) is None: raise PermissionError(f"Invalid slot config: {cfg}")
    if require_present_in_slot:
        if not rcfg.is_file(): raise PermissionError(f"Missing slot config: {rcfg}")
        try: payload = json.loads(rcfg.read_text(encoding="utf-8"))
        except Exception as exc: raise PermissionError(f"Unreadable slot config {rcfg}: {exc}") from exc
        if not isinstance(entry := payload.get(session_name) if isinstance(payload, dict) else None, dict) or str(entry.get("name") or session_name) != session_name: raise PermissionError(f"Session {session_name!r} not in {rcfg}")
    return rcfg
def default_frontier_queue(*, default_max_retries: int = DEFAULT_MAX_RETRIES, default_colab_timeout: int = DEFAULT_COLAB_TIMEOUT_SEC, default_high_mem: bool = False) -> list[JobSpec]:
    return [JobSpec(r[0], r[1], r[2], r[4], r[5], r[6], r[3], r[7], default_high_mem, max(int(r[8]), int(default_colab_timeout)), default_max_retries, r[9], r[10]) for r in _FRONTIER_SPECS]
def load_queue_file(queue_path: Path, *, owned_prefix: str = DEFAULT_OWNED_PREFIX, default_max_retries: int = DEFAULT_MAX_RETRIES, default_colab_timeout: int = DEFAULT_COLAB_TIMEOUT_SEC, default_high_mem: bool = False) -> list[JobSpec]:
    raw = json.loads(Path(queue_path).read_text(encoding="utf-8")); items = raw.get("jobs") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items: raise ValueError("Queue file must contain non-empty jobs")
    specs, seen = [], set()
    for idx, e in enumerate(items):
        if not isinstance(e, dict) or not (jid := str(e.get("job_id") or e.get("id") or "").strip()) or jid in seen: raise ValueError(f"Invalid/duplicate job #{idx}")
        seen.add(jid); sname = validate_owned_session_name(str(e.get("session_name") or f"{owned_prefix}ar-{re.sub(r'[^a-z0-9]+', '-', jid.lower()).strip('-')}"[:48]), owned_prefix)
        script, out_dir, downloads = str(e.get("script") or "").strip(), str(e.get("out_dir") or "").strip(), _norm_strs(e.get("downloads"))
        if not script or not out_dir or not downloads: raise ValueError(f"Job {jid!r} missing script/out_dir/downloads")
        rargs = e.get("script_args", ""); sargs = shlex.join([str(a) for a in rargs]) if isinstance(rargs, list) else str(rargs or "").strip()
        if (pslot := int(e["preferred_slot"]) if e.get("preferred_slot") is not None else None) is not None and pslot < 0: raise ValueError(f"Job {jid!r} preferred_slot < 0")
        specs.append(JobSpec(jid, sname, script, validate_gpu_tiers(e.get("tiers", ())), out_dir, downloads, sargs, _norm_strs(e.get("extra_paths")), bool(e.get("high_mem", default_high_mem)), int(e.get("colab_timeout", default_colab_timeout)), int(e.get("max_retries", default_max_retries)), pslot, tuple(validate_owned_session_name(s, owned_prefix) for s in _norm_strs(e.get("adopt_sessions")))))
    return specs
def parse_colab_sessions_output(stdout: str) -> list[ActiveAssignment]:
    out, seen = [], set()
    for raw in stdout.splitlines():
        if not (ln := raw.strip()) or ln.startswith(("[colab]", "Run ", "To silence", "Warning:", "No active", "No sessions")) or ln.upper().startswith(("NAME ", "SESSION ")) or set(ln) <= set("-=+ |"): continue
        if (m := _BRACKET_RE.match(ln)):
            lbl, ep, meta = m.group(1).strip(), m.group(2).strip(), m.group(3) or ""; kv = lambda k: (m2.group(1).strip() if (m2 := re.search(rf"{k}:\s*([^|]+)", meta, re.I)) else "")
            if ep not in seen: seen.add(ep); out.append(ActiveAssignment(lbl, ep, kv("Hardware"), kv("Shape"), kv("Variant"), ln))
        elif (toks := ln.split()) and toks[0] not in ("No", "Active", "Current", "Usage", "Error:", "Traceback") and not toks[0].startswith(("╭", "╰", "│", "─")):
            ep = toks[1] if len(toks) > 1 and toks[1].startswith(("gpu-", "tpu-", "m-")) and "-" in toks[1] else toks[0]
            if ep not in seen: seen.add(ep); out.append(ActiveAssignment(toks[0], ep, raw_line=ln))
    return out
def parse_colab_usage_output(stdout: str, *, now_ts: float | None = None) -> UsageSnapshot:
    mb, mr, ma = (_USAGE_RE[k].search(stdout) for k in ("bal", "rate", "act")); bal = float(mb.group(1)) if mb else None
    return UsageSnapshot(bal, float(mr.group(1)) if mr else None, int(ma.group(1)) if ma else None, bal is not None, utc_now_iso(now_ts), None if bal is not None else "could_not_parse_balance_cu")
def load_owned_slot_entries(slot_dir: Path, owned_prefix: str = DEFAULT_OWNED_PREFIX) -> list[SlotSessionEntry]:
    if not (rdir := Path(slot_dir)).is_dir(): return []
    out = []
    for ch in sorted(rdir.iterdir(), key=lambda p: p.name):
        if ch.is_symlink() or not ch.is_file() or (idx := parse_slot_index(ch)) is None: continue
        try: data = json.loads(ch.read_text(encoding="utf-8"))
        except Exception: continue
        if isinstance(data, dict): out.extend(SlotSessionEntry(idx, ch.resolve(), k, str(v.get("endpoint") or "").strip(), str(v.get("accelerator") or ""), str(v.get("variant") or ""), str(v.get("running") or "")) for k, v in data.items() if isinstance(k, str) and k.startswith(owned_prefix) and isinstance(v, dict) and str(v.get("name") or k).strip() == k)
    return out
def reconcile_fleet_inventory(assignments: Sequence[ActiveAssignment], slot_entries: Sequence[SlotSessionEntry], *, query_ok: bool = True, error: str | None = None) -> FleetInventory:
    by_ep, by_nm, owned, foreign, matched = {e.endpoint: e for e in slot_entries if e.endpoint}, {e.session_name: e for e in slot_entries}, [], [], set()
    for a in assignments: (owned.append(OwnedActiveSession(a, m)), matched.add((m.slot_cfg, m.session_name))) if (m := by_ep.get(a.endpoint) or (by_nm.get(a.label) if a.label and a.label != "?" else None)) is not None else foreign.append(a)
    return FleetInventory(tuple(assignments), tuple(owned), tuple(foreign), tuple(e for e in slot_entries if (e.slot_cfg, e.session_name) not in matched), query_ok, error)
def is_pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0: return False
    if (sp := Path(f"/proc/{pid}/stat")).is_file():
        try:
            if len(parts := sp.read_text(encoding="utf-8", errors="replace").rsplit(")", 1)) == 2 and parts[1].strip().split()[0] in ("Z", "X", "x"): return False
        except OSError: return False
    try: os.kill(pid, 0); return True
    except PermissionError: return True
    except OSError: return False
def scan_wave_runner_processes(slot_dir: Path, owned_prefix: str = DEFAULT_OWNED_PREFIX) -> list[RunnerProcess]:
    if not (proot := Path("/proc")).is_dir(): return []
    rdir, found, my_pid = Path(slot_dir).resolve(), [], os.getpid()
    for ent in proot.iterdir():
        if not ent.name.isdigit() or (pid := int(ent.name)) == my_pid or not is_pid_alive(pid): continue
        try: argv = [t for t in (ent / "cmdline").read_bytes().decode("utf-8", errors="replace").split("\x00") if t]
        except OSError: continue
        if not (hit := next(((i, os.path.basename(a)[:-3]) for i, a in enumerate(argv) if os.path.basename(a) in ("run_wave_slot.sh", "harvest_wave_slot.sh")), None)): continue
        si, kind = hit; off = 3 if kind == "run_wave_slot" else 2
        if len(argv) <= si + off or not (sn := argv[si + 1].strip()).startswith(owned_prefix): continue
        try:
            if (scfg := Path(argv[si + off].strip()).resolve()).parent == rdir and (sidx := parse_slot_index(scfg)) is not None: found.append(RunnerProcess(pid, sn, scfg, sidx, kind, tuple(argv)))
        except OSError: continue
    return sorted(found, key=lambda p: (0 if p.kind == "run_wave_slot" else 1, p.pid))
def outputs_already_harvested(out_dir: Path, downloads: Sequence[str]) -> tuple[bool, list[str]]:
    if not downloads: return False, []
    found = []
    for rel in downloads:
        t = Path(out_dir) / rel
        try:
            if not t.is_file() or t.stat().st_size <= 0 or (t.suffix.lower() == ".json" and json.loads(t.read_text(encoding="utf-8")) is None): return False, found
            found.append(str(t))
        except Exception: return False, found
    return True, found
def classify_wave_failure(log_text: str) -> str:
    txt = str(log_text or ""); return "script_error" if any(p.search(txt) for p in _SCRIPT_FAIL_PATS) else ("transient_alloc" if any(p.search(txt) for p in _TRANSIENT_PATS) else "unknown_error")
def extract_latest_wave_log_block(log_text: str) -> str:
    blocks, cur = [], []
    for ln in str(log_text or "").splitlines():
        cur.append(ln)
        if "[shobdo-wave] Stopped " in ln: blocks.append("\n".join(cur).strip()); cur = []
    if cur: blocks.append("\n".join(cur).strip())
    return next((b for b in reversed(blocks) if b), "")
def _should_exclude_tar(rel_posix: str, is_dir: bool) -> bool:
    parts = [p for p in rel_posix.split("/") if p]
    return not parts or any(p in TAR_EXCLUDED_DIR_NAMES or p == ".DS_Store" for p in parts) or (len(parts) >= 3 and parts[:2] == ["results", "telemetry"] and parts[2].startswith("ar_")) or (not is_dir and (fnmatch.fnmatch(parts[-1], "*.pyc") or fnmatch.fnmatch(parts[-1], "*.pyo") or Path(parts[-1]).suffix.lower() in TAR_EXCLUDED_FILE_SUFFIXES))
def package_job_tarball(repo_root: Path, job: JobSpec, tar_dir: Path) -> Path:
    repo, out_dir = Path(repo_root).resolve(), Path(tar_dir); out_dir.mkdir(parents=True, exist_ok=True)
    sid = re.sub(r"[^A-Za-z0-9._-]+", "_", job.job_id.lower()); final_tar, tmp_tar, added = out_dir / f"shobdo_{sid}_src.tar.gz", out_dir / f".shobdo_{sid}_src.tar.gz.tmp.{os.getpid()}", set()
    try:
        with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
            def _walk_add(src: Path, *, use_excl: bool) -> None:
                for p in ([src] if src.is_file() else (Path(dp) / fn for dp, dns, fns in os.walk(src) if not dns.__setitem__(slice(None), sorted(d for d in dns if not (_should_exclude_tar(f"{Path(dp).relative_to(repo).as_posix()}/{d}", True) if use_excl else d in TAR_EXCLUDED_DIR_NAMES))) for fn in sorted(fns))):
                    rp = p.relative_to(repo).as_posix()
                    if p.is_file() and not p.is_symlink() and rp not in added and (not use_excl or not _should_exclude_tar(rp, False)): tf.add(p, arcname=rp, recursive=False); added.add(rp)
            for r in LEAN_TAR_BASE_ROOTS:
                if (repo / r).exists(): _walk_add(repo / r, use_excl=True)
            if (tel := repo / "results" / "telemetry").is_dir():
                for it in sorted(tel.iterdir(), key=lambda p: p.name):
                    if it.is_file() and not it.is_symlink() and it.suffix.lower() == ".json": _walk_add(it, use_excl=False)
            for extra in job.extra_paths:
                (ep := (repo / extra).resolve()).relative_to(repo)
                if ep.exists(): _walk_add(ep, use_excl=False)
        os.replace(tmp_tar, final_tar); return final_tar
    except Exception: tmp_tar.unlink(missing_ok=True); raise
def build_wave_command(repo_root: Path, job: JobSpec, slot_cfg: Path, tar_path: Path) -> list[str]:
    od = Path(job.out_dir) if Path(job.out_dir).is_absolute() else (Path(repo_root) / job.out_dir).resolve()
    return ["bash", str(Path(repo_root) / WAVE_RUNNER_REL), job.session_name, ",".join(job.tiers), str(Path(slot_cfg)), str(Path(tar_path)), job.script, str(od), ",".join(job.downloads)]
def _env_with_account(base_env: Mapping[str, str] | None, colab_account: str | None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env); pv = env.get("PATH", "")
    if "/home/ubuntu/.local/bin" not in pv.split(":"): env["PATH"] = f"{pv}:/home/ubuntu/.local/bin" if pv else "/home/ubuntu/.local/bin"
    if colab_account: env["COLAB_ACCOUNT"] = str(colab_account)
    return env
def build_wave_env(job: JobSpec, base_env: Mapping[str, str] | None = None, *, colab_account: str | None = None) -> dict[str, str]:
    env, hm, to = _env_with_account(base_env, colab_account), ("1" if job.high_mem else "0"), str(int(job.colab_timeout))
    return {**env, "SCRIPT_ARGS": job.script_args, "COLAB_HIGH_MEM": hm, "EXEC_TIMEOUT": to, "SHOBDO_SCRIPT_ARGS": job.script_args, "SHOBDO_HIGH_MEM": hm, "SHOBDO_COLAB_TIMEOUT": to}
def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"); os.replace(tmp, path)

class ShobdoFleetDaemon:
    """24-Hour autonomous multi-slot Colab Ultra fleet scheduler."""
    def __init__(self, jobs: Sequence[JobSpec], *, repo_root: Path = REPO_ROOT, slot_dir: Path = DEFAULT_SLOT_DIR, state_file: Path = DEFAULT_STATE_FILE, tar_dir: Path = DEFAULT_TAR_DIR, max_account_slots: int = DEFAULT_MAX_ACCOUNT_SLOTS, min_cu_reserve: float = DEFAULT_MIN_CU_RESERVE, poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC, max_hours: float = DEFAULT_MAX_HOURS, retry_backoff_sec: float = DEFAULT_RETRY_BACKOFF_SEC, owned_prefix: str = DEFAULT_OWNED_PREFIX, dry_run: bool = False, reset_state: bool = False, force_rerun: bool = False, colab_account: str | None = None, colab_runner: Callable[[Sequence[str], float], tuple[int, str, str]] | None = None, process_scanner: Callable[[Path, str], list[RunnerProcess]] | None = None, pid_alive_fn: Callable[[int], bool] | None = None, spawn_wave_fn: Callable[[list[str], dict[str, str], Path], Any] | None = None, clock_fn: Callable[[], float] | None = None, sleep_fn: Callable[[float], None] | None = None) -> None:
        if max_account_slots < 1 or min_cu_reserve < 0.0 or poll_interval_sec < 0.0 or max_hours <= 0.0 or not owned_prefix.strip(): raise ValueError("Invalid configuration")
        self.repo_root, self.slot_dir, self.state_file, self.tar_dir = Path(repo_root).resolve(), Path(slot_dir).resolve(), Path(state_file), Path(tar_dir)
        self.max_account_slots, self.min_cu_reserve, self.poll_interval_sec, self.max_hours, self.retry_backoff_sec, self.owned_prefix = int(max_account_slots), float(min_cu_reserve), float(poll_interval_sec), float(max_hours), float(retry_backoff_sec), str(owned_prefix)
        self.dry_run, self.force_rerun, self.colab_account = bool(dry_run), bool(force_rerun), ((str(colab_account).strip() or None) if colab_account is not None else None)
        self._colab_runner, self._process_scanner, self._pid_alive, self._spawn_wave = colab_runner or self._default_colab_runner, process_scanner or scan_wave_runner_processes, pid_alive_fn or is_pid_alive, spawn_wave_fn or self._default_spawn_wave
        self._clock, self._sleep = clock_fn or time.time, sleep_fn or time.sleep
        self.jobs, seen = [], set()
        for j in jobs:
            validate_owned_session_name(j.session_name, self.owned_prefix); validate_gpu_tiers(j.tiers)
            for s in j.effective_adopt_sessions(): validate_owned_session_name(s, self.owned_prefix)
            if j.job_id in seen: raise ValueError(f"Duplicate job_id {j.job_id!r}")
            seen.add(j.job_id); self.jobs.append(j)
        self.started_at_ts = self._clock(); self.started_at_utc = utc_now_iso(self.started_at_ts)
        self.sweep_count, self.cu_kill_switch_triggered, self.cu_kill_switch_reason, self.last_usage, self.stop_requested = 0, False, None, None, False
        self.cu_snapshots, self.orphans_reaped, self.last_inventory_summary, self._child_procs = [], [], {}, {}
        self.job_states = {j.job_id: JobRuntimeState(j.job_id, j.session_name, j.script, j.script_args, list(j.tiers), str(self._out_dir(j)), list(j.downloads), max_retries=j.max_retries) for j in self.jobs}
        if not reset_state and self.state_file.is_file(): self._load_persisted_state()
    def _out_dir(self, job: JobSpec) -> Path: return Path(job.out_dir) if Path(job.out_dir).is_absolute() else (self.repo_root / job.out_dir).resolve()
    def _default_colab_runner(self, args: Sequence[str], timeout_sec: float = 45.0) -> tuple[int, str, str]:
        try: p = subprocess.run(["colab", *args], env=_env_with_account(None, self.colab_account), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_sec, check=False); return p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as exc: return 124, str(exc.stdout or ""), f"colab timed out: {exc}"
        except FileNotFoundError as exc: return 127, "", f"colab not found: {exc}"
    def _default_spawn_wave(self, cmd: list[str], env: dict[str, str], launch_log: Path) -> subprocess.Popen[bytes]:
        launch_log.parent.mkdir(parents=True, exist_ok=True)
        with launch_log.open("wb") as fh: return subprocess.Popen(cmd, cwd=str(self.repo_root), env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    def _load_persisted_state(self) -> None:
        try: raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception: return
        if not isinstance(raw, dict): return
        for jid, d in (raw.get("jobs") or {}).items() if isinstance(raw.get("jobs"), dict) else ():
            if jid in self.job_states and isinstance(d, dict):
                cur = self.job_states[jid]
                if str(d.get("status") or "") in VALID_JOB_STATUSES: cur.status = str(d["status"])
                for k in ("slot_index", "slot_cfg", "endpoint", "pid", "tarball_path", "started_at_utc", "finished_at_utc", "adopted_at_utc", "next_retry_at_utc", "next_retry_at_ts", "last_error", "last_failure_kind", "note"): setattr(cur, k, d.get(k))
                cur.retries, cur.wave_log_offset = int(d.get("retries") or 0), int(d.get("wave_log_offset") or 0)
                if isinstance(d.get("downloaded_files"), list): cur.downloaded_files = [str(x) for x in d["downloaded_files"]]
        for attr in ("cu_snapshots", "orphans_reaped"):
            if isinstance(raw.get(attr), list): setattr(self, attr, [x for x in raw[attr] if isinstance(x, dict)][-MAX_CU_HISTORY:])
    def query_sessions(self) -> FleetInventory:
        se = load_owned_slot_entries(self.slot_dir, self.owned_prefix); rc, out, err = self._colab_runner(["sessions"], 45.0); comb = f"{out}\n{err}".strip()
        return reconcile_fleet_inventory((), se, query_ok=False, error=f"colab sessions exited rc={rc}: {comb[:300]}") if rc != 0 else reconcile_fleet_inventory(parse_colab_sessions_output(comb), se)
    def query_usage(self, *, now_ts: float | None = None) -> UsageSnapshot:
        ts = self._clock() if now_ts is None else float(now_ts); rc, out, err = self._colab_runner(["usage"], 45.0); comb = f"{out}\n{err}".strip()
        snap = UsageSnapshot(None, None, None, False, utc_now_iso(ts), f"colab usage exited rc={rc}: {comb[:300]}") if rc != 0 else parse_colab_usage_output(comb, now_ts=ts)
        self.last_usage = asdict(snap); self.cu_snapshots = [*self.cu_snapshots, self.last_usage][-MAX_CU_HISTORY:]; return snap
    def stop_owned_session(self, session_name: str, slot_cfg: Path) -> bool: return self._colab_runner(["--config", str(assert_owned_stop_target(session_name, slot_cfg, self.slot_dir, owned_prefix=self.owned_prefix, require_present_in_slot=True)), "stop", "-s", session_name], 60.0)[0] == 0
    def _check_cu(self, u: UsageSnapshot) -> tuple[bool, str | None]:
        if not u.raw_ok or u.balance_cu is None: return False, f"cu_usage_unavailable: {u.error}"
        if u.balance_cu < self.min_cu_reserve: self.cu_kill_switch_triggered, self.cu_kill_switch_reason = True, f"balance_cu ({u.balance_cu:.2f}) < min_cu_reserve ({self.min_cu_reserve:.2f})"; return False, self.cu_kill_switch_reason
        return True, None
    def _reconcile_running(self, now_ts: float) -> None:
        now_iso = utc_now_iso(now_ts)
    def _reconcile_running(self, now_ts: float) -> None:
        now_iso = utc_now_iso(now_ts)
        for job in self.jobs:
            st = self.job_states[job.job_id]
            if st.status not in ("running", "adopted_running"): continue
            ch, crc = self._child_procs.get(job.job_id), None
            if (crc := ch.poll()) is None if ch is not None else (st.pid is not None and self._pid_alive(int(st.pid))): continue
            if ch is not None: self._child_procs.pop(job.job_id, None)
            od = self._out_dir(job); ok, files = outputs_already_harvested(od, job.downloads)
            if ok and crc in (None, 0): st.status, st.finished_at_utc, st.downloaded_files, st.pid, st.last_error, st.last_failure_kind, st.next_retry_at_utc, st.next_retry_at_ts, st.note = "completed", now_iso, files, None, None, None, None, None, "harvested_cleanly"; continue
            chunks = []
            for p, off in ((od / f"wave_runner_{st.session_name}.log", st.wave_log_offset), (od / f"daemon_launch_{st.session_name}.log", 0), (od / f"wave_exec_{st.session_name}.log", 0)):
                if p.is_file():
                    try:
                        raw = p.read_bytes(); txt = (raw[off:] if 0 < off < len(raw) else raw[-16384:]).decode("utf-8", errors="replace")
                        if (txt := extract_latest_wave_log_block(txt) if "wave_runner_" in p.name else txt.strip()): chunks.append(txt)
                    except OSError: pass
            ltail = "\n".join(chunks); fk = classify_wave_failure(ltail); tail = next((ln.strip()[:240] for ln in reversed(ltail.splitlines()) if ln.strip()), "")
            st.last_error, st.last_failure_kind, st.pid = (f"{(p := f'rc={crc}' if crc is not None else 'adopted_runner_exited_without_outputs')}: {tail}" if tail else p), fk, None
            if fk == "script_error": st.status, st.finished_at_utc, st.note = "failed", now_iso, "remote_script_failed_no_retry"; continue
            st.retries += 1
            if st.retries <= st.max_retries: delay = min(self.retry_backoff_sec * (2 ** (st.retries - 1)), DEFAULT_RETRY_BACKOFF_MAX_SEC); st.status, st.next_retry_at_ts, st.next_retry_at_utc, st.slot_index, st.slot_cfg, st.endpoint, st.note = "pending", now_ts + delay, utc_now_iso(now_ts + delay), None, None, None, f"retry_{st.retries}_of_{st.max_retries}_after_{int(delay)}s"
            else: st.status, st.finished_at_utc, st.last_failure_kind, st.note = "failed", now_iso, f"{fk}_exhausted", f"exhausted_{st.max_retries}_retries"
    def build_state_payload(self, *, now_ts: float | None = None, sweep_events: Mapping[str, Any] | None = None) -> dict[str, Any]:
        ts = self._clock() if now_ts is None else float(now_ts); cnt = {k: 0 for k in sorted(VALID_JOB_STATUSES)}
        for st in self.job_states.values(): cnt[st.status] = cnt.get(st.status, 0) + 1
        out: dict[str, Any] = {"schema_version": 1, "daemon": "shobdo_fleet_daemon", "dry_run": self.dry_run, "updated_at_utc": utc_now_iso(ts), "started_at_utc": self.started_at_utc, "elapsed_sec": round(max(0.0, ts - self.started_at_ts), 2), "sweep_count": self.sweep_count, "config": {k: (str(getattr(self, k)) if isinstance(getattr(self, k), Path) else getattr(self, k)) for k in ("repo_root", "slot_dir", "state_file", "tar_dir", "max_account_slots", "min_cu_reserve", "poll_interval_sec", "max_hours", "retry_backoff_sec", "owned_prefix", "colab_account")}, "cu_kill_switch_triggered": self.cu_kill_switch_triggered, "cu_kill_switch_reason": self.cu_kill_switch_reason, "last_usage": self.last_usage, "inventory": self.last_inventory_summary, "status_counts": cnt, "queue_order": [j.job_id for j in self.jobs], "jobs": {j.job_id: self.job_states[j.job_id].to_dict() for j in self.jobs}, "cu_snapshots": list(self.cu_snapshots), "orphans_reaped": list(self.orphans_reaped)}
        if sweep_events is not None: out["last_sweep"] = dict(sweep_events)
        return out
    def save_state(self, *, now_ts: float | None = None, sweep_events: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = self.build_state_payload(now_ts=now_ts, sweep_events=sweep_events); (None if self.dry_run else _write_json_atomic(self.state_file, payload)); return payload
    def sweep(self, now_ts: float | None = None) -> dict[str, Any]:
        ts = self._clock() if now_ts is None else float(now_ts); now_iso = utc_now_iso(ts); self.sweep_count += 1; self._reconcile_running(ts)
        inv, runners = self.query_sessions(), self._process_scanner(self.slot_dir, self.owned_prefix); r_by_s, o_by_s = {p.session_name: p for p in reversed(runners)}, {i.slot_entry.session_name: i for i in inv.owned_active}; adopted, reaped, would_reap = [], [], []
        for job in self.jobs:
            st = self.job_states[job.job_id]
            if st.status == "adopted_running" and st.session_name in o_by_s: st.endpoint = o_by_s[st.session_name].assignment.endpoint
            elif st.status not in ("completed", "running", "adopted_running") and (hit := next(((c, r_by_s[c]) for c in job.effective_adopt_sessions() if c in r_by_s), None)):
                sn, mr = hit; oi = o_by_s.get(sn); st.status, st.session_name, st.pid, st.slot_index, st.slot_cfg = "adopted_running", sn, mr.pid, mr.slot_index, str(mr.slot_cfg); st.endpoint, st.adopted_at_utc, st.started_at_utc, st.note = (oi.assignment.endpoint if oi else st.endpoint), now_iso, (st.started_at_utc or now_iso), f"adopted_{mr.kind}_pid_{mr.pid}"; adopted.append({"job_id": job.job_id, "session_name": sn, "pid": mr.pid, "slot_index": mr.slot_index, "slot_cfg": str(mr.slot_cfg), "endpoint": st.endpoint})
        prot = {p.session_name for p in runners} | {st.session_name for st in self.job_states.values() if st.status in ("running", "adopted_running") and ((st.job_id in self._child_procs and self._child_procs[st.job_id].poll() is None) or (st.pid is not None and self._pid_alive(int(st.pid))))}
        for oi in inv.owned_active:
            if (e := oi.slot_entry).session_name not in prot:
                rec = {"ts_utc": now_iso, "session_name": e.session_name, "slot_index": e.slot_index, "slot_cfg": str(e.slot_cfg), "endpoint": oi.assignment.endpoint}
                (would_reap.append(rec) if self.dry_run else (rec.__setitem__("stopped", self.stop_owned_session(e.session_name, e.slot_cfg)), reaped.append(rec), setattr(self, "orphans_reaped", [*self.orphans_reaped, rec][-MAX_CU_HISTORY:])))
        if reaped: inv = self.query_sessions()
        for job in self.jobs:
            st = self.job_states[job.job_id]
            if st.status in ("running", "adopted_running", "completed", "failed"): continue
            if not self.force_rerun and (res := outputs_already_harvested(self._out_dir(job), job.downloads))[0]: st.status, st.finished_at_utc, st.downloaded_files, st.note = "completed", (st.finished_at_utc or now_iso), res[1], "already_harvested"
            elif not (self.repo_root / job.script).is_file(): st.status, st.note = "skipped_missing_script", f"missing_script:{job.script}"
            elif st.status == "skipped_missing_script": st.status, st.note = "pending", "script_discovered"
        cu_ok, cu_reason = self._check_cu(self.query_usage(now_ts=ts)); act_owned = {i.slot_entry.session_name for i in inv.owned_active}; unreg = sum(1 for st in self.job_states.values() if st.status in ("running", "adopted_running") and st.session_name not in act_owned); eff_free = max(0, inv.available_slots(self.max_account_slots) - unreg)
        occ = set(inv.occupied_slot_indices()) | {p.slot_index for p in runners if p.slot_index is not None} | {int(st.slot_index) for st in self.job_states.values() if st.status in ("running", "adopted_running") and st.slot_index is not None}
        self.last_inventory_summary = {"query_ok": inv.query_ok, "error": inv.error, "total_active": inv.total_active, "owned_active_count": len(inv.owned_active), "foreign_active_count": len(inv.foreign_active), "unregistered_running_count": unreg, "free_slots": eff_free, "owned_active": [{"session_name": i.slot_entry.session_name, "slot_index": i.slot_entry.slot_index, "slot_cfg": str(i.slot_entry.slot_cfg), "endpoint": i.assignment.endpoint, "hardware": i.assignment.hardware or i.slot_entry.accelerator} for i in inv.owned_active], "foreign_active": [{"label": i.label, "endpoint": i.endpoint, "hardware": i.hardware, "shape": i.shape, "variant": i.variant} for i in inv.foreign_active]}
        launched, planned, halt_reason = [], [], cu_reason
        if eff_free > 0 and cu_ok and not self.cu_kill_switch_triggered:
            for idx, job in enumerate(j for j in self.jobs if self.job_states[j.job_id].status == "pending" and (self.job_states[j.job_id].next_retry_at_ts is None or ts >= float(self.job_states[j.job_id].next_retry_at_ts))):
                if eff_free <= 0: break
                if not self.dry_run and idx > 0 and not (cu := self._check_cu(self.query_usage(now_ts=self._clock())))[0]: halt_reason = cu[1]; break
                sidx = job.preferred_slot if (job.preferred_slot is not None and job.preferred_slot not in occ) else next(i for i in range(9999) if i not in occ); scfg = self.slot_dir / f"slot{sidx}.json"; occ.add(sidx); eff_free -= 1
                if self.dry_run: planned.append({"job_id": job.job_id, "session_name": job.session_name, "slot_index": sidx, "slot_cfg": str(scfg), "tiers": list(job.tiers), "script": job.script, "script_args": job.script_args, "extra_paths": list(job.extra_paths), "command": build_wave_command(self.repo_root, job, scfg, self.tar_dir / f"shobdo_{re.sub(r'[^A-Za-z0-9._-]+', '_', job.job_id.lower())}_src.tar.gz")}); continue
                self.slot_dir.mkdir(parents=True, exist_ok=True)
                if inv.query_ok and scfg.is_file() and not scfg.is_symlink() and job.session_name not in act_owned and isinstance(pl := json.loads((rcfg := assert_owned_stop_target(job.session_name, scfg, self.slot_dir, owned_prefix=self.owned_prefix, require_present_in_slot=False)).read_text(encoding="utf-8")), dict) and job.session_name in pl: pl.pop(job.session_name, None); _write_json_atomic(rcfg, pl)
                tpath, od = package_job_tarball(self.repo_root, job, self.tar_dir), self._out_dir(job); wlog = od / f"wave_runner_{job.session_name}.log"; woff = wlog.stat().st_size if wlog.is_file() else 0
                proc = self._spawn_wave(build_wave_command(self.repo_root, job, scfg, tpath), build_wave_env(job, colab_account=self.colab_account), od / f"daemon_launch_{job.session_name}.log"); self._child_procs[job.job_id] = proc; st = self.job_states[job.job_id]
                st.status, st.slot_index, st.slot_cfg, st.pid, st.tarball_path, st.started_at_utc, st.finished_at_utc, st.next_retry_at_utc, st.next_retry_at_ts, st.wave_log_offset, st.note = "running", sidx, str(scfg), int(proc.pid), str(tpath), utc_now_iso(self._clock()), None, None, None, woff, f"launched_slot_{sidx}"
                launched.append({"job_id": job.job_id, "session_name": job.session_name, "slot_index": sidx, "slot_cfg": str(scfg), "pid": int(proc.pid), "tarball_path": str(tpath)}); self.save_state(now_ts=ts)
        return self.save_state(now_ts=ts, sweep_events={"sweep_index": self.sweep_count, "ts_utc": now_iso, "adopted": adopted, "reaped_orphans": reaped, "would_reap_orphans": would_reap, "launched": launched, "planned_launches": planned, "launch_halted_reason": halt_reason})
    def has_active_or_pending_work(self) -> bool: return any(s.status in ("running", "adopted_running") for s in self.job_states.values()) or (not self.cu_kill_switch_triggered and any(s.status == "pending" for s in self.job_states.values()))
    def run(self, *, once: bool = False) -> dict[str, Any]:
        deadline = self.started_at_ts + self.max_hours * 3600.0; self.sweep()
        while not (once or self.dry_run or self.stop_requested) and self.has_active_or_pending_work() and (now_ts := self._clock()) < deadline:
            if (sf := min(self.poll_interval_sec, max(0.0, deadline - now_ts))) > 0.0: self._sleep(sf)
            if not self.stop_requested: self.sweep()
        return self.save_state()
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Shobdo 24-Hour Autonomous Colab Fleet Orchestrator.")
    for flag, tp, df in (("--queue-file", Path, None), ("--state-file", Path, DEFAULT_STATE_FILE), ("--slot-dir", Path, DEFAULT_SLOT_DIR), ("--repo-root", Path, REPO_ROOT), ("--tar-dir", Path, DEFAULT_TAR_DIR), ("--poll-interval", float, DEFAULT_POLL_INTERVAL_SEC), ("--max-hours", float, DEFAULT_MAX_HOURS), ("--max-account-slots", int, DEFAULT_MAX_ACCOUNT_SLOTS), ("--min-cu-reserve", float, DEFAULT_MIN_CU_RESERVE), ("--max-retries", int, DEFAULT_MAX_RETRIES), ("--retry-backoff-sec", float, DEFAULT_RETRY_BACKOFF_SEC), ("--colab-timeout", int, DEFAULT_COLAB_TIMEOUT_SEC), ("--owned-prefix", str, DEFAULT_OWNED_PREFIX), ("--colab-account", str, None)): p.add_argument(flag, type=tp, default=df)
    for bflag in ("--high-mem", "--once", "--dry-run", "--reset-state", "--force-rerun"): p.add_argument(bflag, action="store_true")
    return p
def main(argv: Sequence[str] | None = None) -> int:
    a = build_arg_parser().parse_args(argv); jobs = load_queue_file(a.queue_file, owned_prefix=a.owned_prefix, default_max_retries=a.max_retries, default_colab_timeout=a.colab_timeout, default_high_mem=a.high_mem) if a.queue_file is not None else default_frontier_queue(default_max_retries=a.max_retries, default_colab_timeout=a.colab_timeout, default_high_mem=a.high_mem)
    daemon = ShobdoFleetDaemon(jobs, repo_root=a.repo_root, slot_dir=a.slot_dir, state_file=a.state_file, tar_dir=a.tar_dir, max_account_slots=a.max_account_slots, min_cu_reserve=a.min_cu_reserve, poll_interval_sec=a.poll_interval, max_hours=a.max_hours, retry_backoff_sec=a.retry_backoff_sec, owned_prefix=a.owned_prefix, dry_run=a.dry_run, reset_state=a.reset_state, force_rerun=a.force_rerun, colab_account=a.colab_account)
    for s, fn in (("SIGINT", lambda _s, _f: setattr(daemon, "stop_requested", True)), ("SIGTERM", lambda _s, _f: setattr(daemon, "stop_requested", True)), ("SIGPIPE", signal.SIG_IGN), ("SIGHUP", signal.SIG_IGN)):
        if (sig := getattr(signal, s, None)) is not None: signal.signal(sig, fn)
    print(json.dumps(daemon.run(once=a.once), indent=2, ensure_ascii=False, allow_nan=False), flush=True); return 0
if __name__ == "__main__": raise SystemExit(main())
