"""Resilience & safety tests for Colab Supercomputer Fleet, VRAM probe, and Voice/Sense trainers."""
from __future__ import annotations

import ast
from pathlib import Path
import tempfile

from tests._helpers import REPO_ROOT


def test_gpu_allowlist_blocks_invalid_tier():
    from scripts.colab_fleet import validate_gpu_tier
    for v in ("T4", "L4", "A100", "CPU"):
        assert validate_gpu_tier(v) == v
    for inv in ("H200", "A100-80G", "RTX4090", "v100", ""):
        try:
            validate_gpu_tier(inv)
            assert False
        except ValueError:
            pass


def test_foreign_session_non_interference():
    from scripts.colab_fleet import parse_colab_sessions
    inv = parse_colab_sessions("NAME              RUNTIME    STATUS\nrambler-v3723     GPU (L4)   BUSY\nshobdo-w1-asr-s0  GPU (L4)   BUSY\n", owned_prefix="shobdo-")
    assert (inv.foreign, inv.owned, inv.available_slots(max_gpus=2)) == (["rambler-v3723"], ["shobdo-w1-asr-s0"], 0)
    assert inv.owned_stop_targets() == ["shobdo-w1-asr-s0"]


def test_cu_killswitch_halts_at_85_and_100_pct():
    from scripts.colab_fleet import CULedger
    with tempfile.TemporaryDirectory() as tmp:
        ledger = CULedger(Path(tmp) / "cu_ledger.jsonl", global_cap_cu=750.0, reserve_floor_cu=1500.0)
        ledger.record(wave="W1", job="j1", gpu="L4", cu=94.0, balance_cu=2251.08)
        st85 = ledger.check_budget(wave="W1", wave_cap_cu=110.0)
        assert (st85.can_dispatch, st85.abort_running, st85.reason) == (False, False, "wave_soft_cap_85pct")
        ledger.record(wave="W1", job="j2", gpu="L4", cu=17.0, balance_cu=2234.08)
        st100 = ledger.check_budget(wave="W1", wave_cap_cu=110.0)
        assert (st100.can_dispatch, st100.abort_running) == (False, True)
        l2 = CULedger(Path(tmp) / "cu_ledger2.jsonl", global_cap_cu=750.0, reserve_floor_cu=1500.0)
        l2.record(wave="W4", job="big", gpu="A100", cu=755.0, balance_cu=1590.0)
        stg = l2.check_budget(wave="W4", wave_cap_cu=205.0)
        assert (stg.can_dispatch, stg.abort_running) == (False, True)


def test_trainer_resilience_atomic_sigterm_and_cu_killswitch():
    for rel in ("shobdo_voice/train.py", "shobdo_sense/train.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src)
        assert all(t in src for t in ("os.replace", "SIGTERM", "--deadline-file", "--stop-file")) and ("--max-minutes" in src or "--max-seconds" in src) and "tail_ckpts" not in src
    for rel in ("scripts/run_voice_extreme.py", "scripts/run_voice_v02_gan_and_interp.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert all(f in src for f in ("--deadline-file", "--stop-file", "--resume", "--no-preload"))
    boot = (REPO_ROOT / "ops" / "colab_templates" / "bootstrap.sh").read_text(encoding="utf-8")
    assert "trap " in boot and "cleanup_session" in boot and boot.index("trap ") < boot.index("colab ")


def test_vram_probe_t4_disables_bf16_and_enables_mmap():
    from ops.colab_templates.vram_probe import select_precision_and_batch
    t4 = select_precision_and_batch(vram_gb=14.56, ram_gb=12.7, eff_bs=64, sm_major=7)
    l4 = select_precision_and_batch(vram_gb=24.0, ram_gb=53.0, eff_bs=64, sm_major=8)
    assert (t4.use_bf16, t4.amp_dtype, t4.mmap_dataset, t4.micro_batch * t4.grad_accum) == (False, "fp16", True, 64)
    assert (l4.use_bf16, l4.amp_dtype, l4.mmap_dataset) == (True, "bf16", False)
    backed = l4.backoff_oom()
    assert backed.micro_batch == max(1, l4.micro_batch // 2) and backed.micro_batch * backed.grad_accum >= l4.micro_batch * l4.grad_accum


def test_colab_fleet_dry_run_wave_w1_zero_cu():
    from scripts.colab_fleet import ColabFleet
    rep = ColabFleet(REPO_ROOT / "ops" / "colab_templates" / "waves.yaml", global_cap_cu=750.0, reserve_floor_cu=1500.0).run_wave("W1", dry_run=True)
    assert (rep.wave_id, rep.dry_run, rep.allocated_cu) == ("W1", True, 0.0) and len(rep.planned_jobs) >= 3 and all(j["gpu"] in ("T4", "L4", "A100", "CPU") for j in rep.planned_jobs)
