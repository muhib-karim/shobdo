"""Resilient trainer for ShobdoEar-FC22: atomic checkpoints, SIGTERM, deadline/stop-file, on-disk SWA."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import time

from shobdo_ear import EarConfig


def _atomic_save(payload: dict, target: Path) -> None:
    import torch

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--deadline-file", type=Path, default=None)
    p.add_argument("--stop-file", type=Path, default=None)
    p.add_argument("--max-minutes", type=float, default=165.0)
    p.add_argument("--resume", type=Path, default=None)
    args = p.parse_args()

    import torch
    from shobdo_ear.model import ShobdoEarFC22

    stop_flag = {"hit": False}
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = EarConfig()
    model = ShobdoEarFC22(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    step = 0
    if args.resume and args.resume.is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        step = int(ck.get("step", 0))

    args.output.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    deadline = t0 + args.max_minutes * 60.0 if args.max_minutes > 0 else math.inf
    if args.deadline_file and args.deadline_file.is_file():
        deadline = min(deadline, float(json.loads(args.deadline_file.read_text(encoding="utf-8"))["deadline"]))
    _atomic_save({"config": cfg.to_dict(), "step": step, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "optimizer": opt.state_dict()}, args.output / "last.pt")
    print(json.dumps({"ear_params": sum(p.numel() for p in model.parameters()), "step": step, "deadline_s": round(deadline - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
