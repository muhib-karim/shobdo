"""Resilience & safety tests for Colab Supercomputer Fleet, VRAM probe, and Voice/Sense trainers."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_gpu_allowlist_blocks_invalid_tier():
    from scripts.colab_fleet import validate_gpu_tier

    for valid in ("T4", "L4", "A100", "CPU"):
        assert validate_gpu_tier(valid) == valid

    for invalid in ("H200", "A100-80G", "RTX4090", "v100", ""):
        raised = False
        try:
            validate_gpu_tier(invalid)
        except ValueError:
            raised = True
        assert raised, f"Invalid GPU tier {invalid!r} must raise ValueError before colab new"


def test_foreign_session_non_interference():
    from scripts.colab_fleet import SessionInventory, parse_colab_sessions

    sample = (
        "NAME              RUNTIME    STATUS\n"
        "rambler-v3723     GPU (L4)   BUSY\n"
        "shobdo-w1-asr-s0  GPU (L4)   BUSY\n"
    )
    inv: SessionInventory = parse_colab_sessions(sample, owned_prefix="shobdo-")
    assert inv.foreign == ["rambler-v3723"]
    assert inv.owned == ["shobdo-w1-asr-s0"]
    assert inv.available_slots(max_gpus=2) == 0

    # Foreign session must NEVER be eligible for stop commands
    stop_targets = inv.owned_stop_targets()
    assert "rambler-v3723" not in stop_targets
    assert stop_targets == ["shobdo-w1-asr-s0"]


def test_cu_killswitch_halts_at_85_and_100_pct():
    from scripts.colab_fleet import CULedger

    with tempfile.TemporaryDirectory() as tmp:
        ledger = CULedger(Path(tmp) / "cu_ledger.jsonl", global_cap_cu=750.0, reserve_floor_cu=1500.0)
        ledger.record(wave="W1", job="j1", gpu="L4", cu=94.0, balance_cu=2251.08)
        # W1 wave cap = 110 CU -> 94/110 = 85.45% -> dispatch blocked!
        st_85 = ledger.check_budget(wave="W1", wave_cap_cu=110.0)
        assert st_85.can_dispatch is False
        assert st_85.abort_running is False
        assert st_85.reason == "wave_soft_cap_85pct"

        # Exceeding 100% triggers abort_running + stop-file semantics
        ledger.record(wave="W1", job="j2", gpu="L4", cu=17.0, balance_cu=2234.08)
        st_100 = ledger.check_budget(wave="W1", wave_cap_cu=110.0)
        assert st_100.can_dispatch is False
        assert st_100.abort_running is True

        # Global cap 750 CU also halts
        ledger2 = CULedger(Path(tmp) / "cu_ledger2.jsonl", global_cap_cu=750.0, reserve_floor_cu=1500.0)
        ledger2.record(wave="W4", job="big", gpu="A100", cu=755.0, balance_cu=1590.0)
        st_g = ledger2.check_budget(wave="W4", wave_cap_cu=205.0)
        assert st_g.can_dispatch is False and st_g.abort_running is True


def test_trainer_resilience_atomic_sigterm_and_cu_killswitch():
    for rel in ("shobdo_voice/train.py", "shobdo_sense/train.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert tree is not None
        assert "os.replace" in src, f"{rel} must use atomic os.replace for checkpoints"
        assert "SIGTERM" in src, f"{rel} must register a SIGTERM handler"
        assert "--deadline-file" in src, f"{rel} missing --deadline-file"
        assert "--stop-file" in src, f"{rel} missing --stop-file"
        assert "--max-minutes" in src or "--max-seconds" in src, f"{rel} missing wall-clock cap"
        assert "tail_ckpts" not in src, f"{rel} must not hold RAM-only tail_ckpts snapshots"

    # Pipeline runners must wire deadline-file, stop-file, resume, no-preload
    for rel in ("scripts/run_voice_extreme.py", "scripts/run_voice_v02_gan_and_interp.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for flag in ("--deadline-file", "--stop-file", "--resume", "--no-preload"):
            assert flag in src, f"{rel} missing {flag}"

    # Bootstrap script must set trap BEFORE colab new
    boot = (REPO_ROOT / "ops" / "colab_templates" / "bootstrap.sh").read_text(encoding="utf-8")
    assert "trap " in boot and "cleanup_session" in boot
    assert boot.index("trap ") < boot.index("colab ")


def test_vram_probe_t4_disables_bf16_and_enables_mmap():
    from ops.colab_templates.vram_probe import BatchPlan, select_precision_and_batch

    t4_plan: BatchPlan = select_precision_and_batch(vram_gb=14.56, ram_gb=12.7, eff_bs=64, sm_major=7)
    assert t4_plan.use_bf16 is False
    assert t4_plan.amp_dtype == "fp16"
    assert t4_plan.mmap_dataset is True
    assert t4_plan.micro_batch * t4_plan.grad_accum == 64

    l4_plan: BatchPlan = select_precision_and_batch(vram_gb=24.0, ram_gb=53.0, eff_bs=64, sm_major=8)
    assert l4_plan.use_bf16 is True
    assert l4_plan.amp_dtype == "bf16"
    assert l4_plan.mmap_dataset is False

    # OOM backoff halves micro-batch and doubles grad_accum cleanly up to 3x
    backed = l4_plan.backoff_oom()
    assert backed.micro_batch == max(1, l4_plan.micro_batch // 2)
    assert backed.micro_batch * backed.grad_accum >= l4_plan.micro_batch * l4_plan.grad_accum


def test_colab_fleet_dry_run_wave_w1_zero_cu():
    from scripts.colab_fleet import ColabFleet

    fleet = ColabFleet(REPO_ROOT / "ops" / "colab_templates" / "waves.yaml", global_cap_cu=750.0, reserve_floor_cu=1500.0)
    rep = fleet.run_wave("W1", dry_run=True)
    assert rep.wave_id == "W1"
    assert rep.dry_run is True
    assert rep.allocated_cu == 0.0
    assert len(rep.planned_jobs) >= 3
    assert all(j["gpu"] in ("T4", "L4", "A100", "CPU") for j in rep.planned_jobs)
