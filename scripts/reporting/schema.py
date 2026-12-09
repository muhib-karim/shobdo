"""Typed schemas for unified Shobdo v1.0 multi-modality telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TelemetryBundle:
    voice: dict[str, Any] = field(default_factory=dict)
    sense: dict[str, Any] = field(default_factory=dict)
    rambler_eval: dict[str, Any] = field(default_factory=dict)
    voice_v2: dict[str, Any] = field(default_factory=dict)
    sense_v2: dict[str, Any] = field(default_factory=dict)
    ear_v1: dict[str, Any] = field(default_factory=dict)
    read_v1: dict[str, Any] = field(default_factory=dict)
    edge_quant: dict[str, Any] = field(default_factory=dict)
    inside: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "voice": self.voice,
            "sense": self.sense,
            "rambler_eval": self.rambler_eval,
            "voice_v2": self.voice_v2,
            "sense_v2": self.sense_v2,
            "ear_v1": self.ear_v1,
            "read_v1": self.read_v1,
            "edge_quant": self.edge_quant,
            "inside": self.inside,
        }
