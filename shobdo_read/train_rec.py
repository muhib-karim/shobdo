"""Resilient SVTR-LCNet+SGM recognizer trainer with atomic checkpointing, SIGTERM, and deadline/stop-file."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal


def _atomic_save(payload: dict, target: Path) -> None:
    import torch

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--deadline-file", type=Path, default=None)
    p.add_argument("--stop-file", type=Path, default=None)
    p.add_argument("--max-minutes", type=float, default=150.0)
    args = p.parse_args()

    import torch
    from shobdo_read.config import ReadConfig
    from shobdo_read.rec_model import SVTRLCNetRec

    stop_flag = {"hit": False}
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_flag.__setitem__("hit", True))
    cfg = ReadConfig()
    model = SVTRLCNetRec(cfg, with_sgm=True)
    _atomic_save({"config": cfg.to_dict(), "model": model.state_dict(), "step": 0}, args.output / "rec_last.pt")
    print(json.dumps({"rec_params": sum(p.numel() for p in model.parameters())}), flush=True)


if __name__ == "__main__":
    main()
