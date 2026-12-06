"""Configuration constants and image guardrails for Shobdo Read."""

from __future__ import annotations

from dataclasses import asdict, dataclass

MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_BYTES = 10_000_000


@dataclass(frozen=True)
class ReadConfig:
    det_max_side: int = 736
    det_thresh: float = 0.30
    det_box_thresh: float = 0.55
    unclip_x: float = 1.4
    unclip_y: float = 1.9
    rec_height: int = 48
    rec_max_width: int = 640
    vocab_size: int = 188
    d_model: int = 256
    num_heads: int = 4
    sense_conf_threshold: float = 0.92

    def to_dict(self) -> dict:
        return asdict(self)
