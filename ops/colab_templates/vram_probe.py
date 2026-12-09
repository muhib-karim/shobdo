"""GPU VRAM & host RAM prober with bf16 capability guard and OOM backoff."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path


@dataclass(frozen=True)
class BatchPlan:
    vram_gb: float
    ram_gb: float
    sm_major: int
    use_bf16: bool
    amp_dtype: str
    micro_batch: int
    grad_accum: int
    mmap_dataset: bool
    oom_retries: int = 0
    max_oom_retries: int = 3

    def backoff_oom(self) -> "BatchPlan":
        if self.oom_retries >= self.max_oom_retries:
            raise RuntimeError(f"Exceeded max OOM retries ({self.max_oom_retries}) at micro_batch={self.micro_batch}")
        new_mb = max(1, self.micro_batch // 2)
        new_ga = max(1, (self.micro_batch * self.grad_accum + new_mb - 1) // new_mb)
        return replace(self, micro_batch=new_mb, grad_accum=new_ga, oom_retries=self.oom_retries + 1)


def select_precision_and_batch(vram_gb: float, ram_gb: float, eff_bs: int, sm_major: int) -> BatchPlan:
    """Select safe AMP precision, micro-batch, grad-accum, and dataset mmap mode."""
    eff_bs = max(1, int(eff_bs))
    use_bf16 = int(sm_major) >= 8
    amp_dtype = "bf16" if use_bf16 else ("fp16" if vram_gb > 0 else "fp32")
    if vram_gb >= 38.0:
        cap_mb = 64
    elif vram_gb >= 20.0:
        cap_mb = 32
    elif vram_gb >= 12.0:
        cap_mb = 16
    else:
        cap_mb = 8
    micro = min(eff_bs, cap_mb)
    while micro > 1 and eff_bs % micro != 0:
        micro -= 1
    grad_accum = max(1, eff_bs // micro)
    mmap_dataset = float(ram_gb) < 20.0
    return BatchPlan(
        vram_gb=round(float(vram_gb), 2),
        ram_gb=round(float(ram_gb), 2),
        sm_major=int(sm_major),
        use_bf16=use_bf16,
        amp_dtype=amp_dtype,
        micro_batch=micro,
        grad_accum=grad_accum,
        mmap_dataset=mmap_dataset,
    )


def probe_local_hardware(eff_bs: int = 64) -> BatchPlan:
    """Inspect current VM GPU/RAM and configure expandable CUDA allocator segments."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ram_gb = 16.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                break
    vram_gb, sm_major = 0.0, 0
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024.0 ** 3)
            sm_major = int(props.major)
    except ImportError:
        pass
    return select_precision_and_batch(vram_gb=vram_gb, ram_gb=ram_gb, eff_bs=eff_bs, sm_major=sm_major)
