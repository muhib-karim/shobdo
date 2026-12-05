# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0) for Shobdo Voice (46-symbol Bengali).
from dataclasses import asdict, dataclass
import hashlib, json
from pathlib import Path

CHECKPOINT_FORMAT = ANNOTATION_VERSION = 1

def _digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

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

    def __post_init__(self):
        from .text import SYMBOLS
        if self.vocab_size != len(SYMBOLS): raise ValueError(f"vocab_size ({self.vocab_size}) must equal SYMBOLS ({len(SYMBOLS)})")
        if self.channels % self.heads or (self.channels // self.heads) % 2: raise ValueError("channels must be divisible by heads with an even head width")
        if not self.speakers or len(set(self.speakers)) != len(self.speakers): raise ValueError("speaker names must be unique and nonempty")

    def to_dict(self): return asdict(self)
    @classmethod
    def from_dict(cls, value): return cls(**{**value, "speakers": tuple(value["speakers"])})
    @classmethod
    def load(cls, path=None, **overrides): return cls.from_dict({**json.loads(Path(path).read_text()), **overrides}) if path else cls(**overrides)
    @property
    def fingerprint(self): return _digest(self.to_dict())
    @property
    def acoustic_config(self): return {**{k: getattr(self, k) for k in ("sample_rate", "hop", "n_fft", "n_mels", "f0_min", "f0_max")}, "feature_version": 1, "pitch_reference_hz": 200, "log_floor": 1e-5}
    @property
    def acoustic_fingerprint(self): return _digest(self.acoustic_config)
