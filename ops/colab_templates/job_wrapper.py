"""Colab VM-side job runner: 45s IOPub heartbeat, deadline watchdog, and 15-min checkpoint banking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from ops.colab_templates.hf_sync import bank_checkpoint


def _heartbeat_loop(job_id: str, stop_ev: threading.Event, interval_s: float = 45.0) -> None:
    t0 = time.time()
    while not stop_ev.wait(interval_s):
        print(json.dumps({"event": "heartbeat", "job_id": job_id, "elapsed_s": round(time.time() - t0, 1)}), flush=True)


def _bank_loop(job_id: str, ckpt_dir: Path, stop_ev: threading.Event, interval_s: float = 900.0, hf_repo: str | None = None) -> None:
    last_mtime = 0.0
    step_idx = 0
    while not stop_ev.wait(interval_s):
        cand = ckpt_dir / "last.pt"
        if not cand.is_file():
            pts = sorted(ckpt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime)
            cand = pts[-1] if pts else None
        if cand is not None and cand.is_file():
            mt = cand.stat().st_mtime
            if mt > last_mtime:
                last_mtime = mt
                step_idx += 1
                try:
                    info = bank_checkpoint(cand, job_id, step_idx, hf_repo=hf_repo)
                    print(json.dumps({"event": "checkpoint_banked", **info}), flush=True)
                except Exception as exc:
                    print(json.dumps({"event": "checkpoint_bank_warn", "error": str(exc)}), flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-id", required=True)
    p.add_argument("--wall-minutes", type=float, default=165.0)
    p.add_argument("--margin-seconds", type=float, default=300.0)
    p.add_argument("--work-dir", type=Path, default=Path("/content/shobdo/work"))
    p.add_argument("--hf-repo", default=None)
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    args = p.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        p.error("Provide command after '--'")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    deadline_file = args.work_dir / "deadline.json"
    stop_file = args.work_dir / "stop.flag"
    deadline_ts = time.time() + max(60.0, args.wall_minutes * 60.0 - args.margin_seconds)
    deadline_file.write_text(json.dumps({"deadline": deadline_ts, "job_id": args.job_id}) + "\n", encoding="utf-8")

    stop_ev = threading.Event()
    hb = threading.Thread(target=_heartbeat_loop, args=(args.job_id, stop_ev, 45.0), daemon=True)
    bk = threading.Thread(target=_bank_loop, args=(args.job_id, args.work_dir, stop_ev, 900.0, args.hf_repo), daemon=True)
    hb.start()
    bk.start()

    proc = subprocess.Popen(cmd)

    def _forward_term(_sig, _frame):
        stop_file.write_text("sigterm\n", encoding="utf-8")
        proc.terminate()

    signal.signal(signal.SIGTERM, _forward_term)
    try:
        rc = proc.wait()
    finally:
        stop_ev.set()
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
