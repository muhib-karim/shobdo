# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0) for Shobdo Voice (v1 46-sym + v2 67-sym bilingual).
from dataclasses import asdict, dataclass, fields
import hashlib
import json
from pathlib import Path

CHECKPOINT_FORMAT = ANNOTATION_VERSION = 1


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    sample_rate: int = 24000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 80
    f0_min: float = 50.0
    f0_max: float = 600.0
    speakers: tuple[str, ...] = ("female", "male")
    vocab_size: int = 46
    channels: int = 192
    heads: int = 4
    feedforward: int = 640
    kernel: int = 7
    encoder_layers: int = 4
    prosody_layers: int = 2
    acoustic_layers: int = 5
    acoustic_attention: bool = True
    dropout: float = 0.1
    predictor_channels: int = 128
    synth_fft: int = 512
    synth_hop: int = 128
    noise_fft: int = 256
    noise_hop: int = 64
    cep_causal: int = 80
    cep_anti: int = 16
    noise_cep: int = 32
    harmonic_limit: float = 0.47
    max_tokens: int = 512
    max_frames: int = 3000
    mel_mean: float = -5.0
    mel_scale: float = 5.0
    energy_mean: float = -4.0
    energy_scale: float = 2.0
    pitch_reference_hz: float = 200.0
    # Schema v2.0 bilingual / multi-speaker / Pro extensions (backward-compatible defaults)
    schema_version: int = 1
    locales: tuple[str, ...] = ("bn-IN",)
    speaker_locales: tuple[int, ...] = ()
    speaker_f0_hz: tuple[float, ...] = ()
    speaker_film_dim: int = 0
    num_languages: int = 1
    pro_mode: str = "none"

    def __post_init__(self):
        from .text import SYMBOLS_V1, SYMBOLS_V2

        expected_vocab = len(SYMBOLS_V1) if self.schema_version == 1 else len(SYMBOLS_V2)
        if self.schema_version not in (1, 2):
            raise ValueError(f"schema_version must be 1 or 2, got {self.schema_version!r}")
        if self.vocab_size != expected_vocab:
            raise ValueError(f"vocab_size ({self.vocab_size}) must equal SYMBOLS_V{self.schema_version} ({expected_vocab})")
        if self.channels % self.heads or (self.channels // self.heads) % 2:
            raise ValueError("channels must be divisible by heads with an even head width")
        if not self.speakers or len(set(self.speakers)) != len(self.speakers):
            raise ValueError("speaker names must be unique and nonempty")
        if self.pro_mode not in ("none", "sf_plus", "matcha_lite"):
            raise ValueError(f"pro_mode must be none|sf_plus|matcha_lite, got {self.pro_mode!r}")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        valid = {f.name for f in fields(cls)}
        data = {k: v for k, v in value.items() if k in valid}
        for tup_k in ("speakers", "locales", "speaker_locales", "speaker_f0_hz"):
            if tup_k in data and isinstance(data[tup_k], list):
                data[tup_k] = tuple(data[tup_k])
        return cls(**data)

    @classmethod
    def load(cls, path=None, **overrides):
        return cls.from_dict({**json.loads(Path(path).read_text()), **overrides}) if path else cls(**overrides)

    @property
    def fingerprint(self):
        return _digest(self.to_dict())

    @property
    def acoustic_config(self):
        ref = 200 if self.pitch_reference_hz == 200.0 else float(self.pitch_reference_hz)
        return {
            **{k: getattr(self, k) for k in ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max")},
            "feature_version": 1,
            "pitch_reference_hz": ref,
            "log_floor": 1e-5,
        }

    @property
    def acoustic_fingerprint(self):
        return _digest(self.acoustic_config)
