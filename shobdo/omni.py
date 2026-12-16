"""Unified 10-modality Omni entrypoint for Shobdo (`shobdo.omni`).

Provides lazy, zero-bloat access to all 10 Shobdo modalities through one facade:
  1. Voice   (Bangla TTS -- ONNX)
  2. Sense   (10-mode Bangla repair / MT / translit / QA -- Looped Transformer ONNX)
  3. Ear     (Streaming Bangla ASR -- FastConformer-CTC INT8 ONNX + KN3 LM)
  4. Read    (Bangla Scene/Doc OCR -- DBNet + CRNN INT8 ONNX)
  5. Pulse   (Streaming Bangla VAD -- DFSMN INT8 ONNX / DSP fallback)
  6. Embed   (Matryoshka Bangla-English Retrieval -- 384d + 1-bit binary)
  7. Guard   (Safety + PII + Prompt-Injection + Intent Firewall)
  8. Clear   (Causal Streaming Speech Denoiser -- ERB GRU INT8 ONNX)
  9. Echo    (Speaker Embedding & UPGMA Diarizer -- ECAPA-TDNN INT8 ONNX)
  10. Bridge (Unified Speech-Image-Text Embedding & Cross-Modal Search)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from shobdo_norm import normalize_text

ALL_MODALITIES: tuple[str, ...] = (
    "voice",
    "sense",
    "ear",
    "read",
    "pulse",
    "embed",
    "guard",
    "clear",
    "echo",
    "bridge",
)

_VOICE_CANDIDATES = (
    "shobdo-voice-v2-lite-int8.onnx",
    "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-voice-v0.1.onnx",
    "shobdo-voice-lite-v0.1.onnx",
)


class ShobdoOmni:
    """Unified lazy facade over all 10 Shobdo Edge-AI modalities."""

    def __init__(
        self,
        models_dir: str | Path = "web/models",
        *,
        threads: int = 1,
        eager: bool = False,
        modalities: Sequence[str] | None = None,
        fallback_mode: bool | None = None,
        nbest_lm: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.threads = max(1, int(threads))
        self.fallback_mode = fallback_mode
        self.nbest_lm = bool(nbest_lm)
        self._engines: dict[str, Any] = {}
        self._rag_index: Any = None

        if eager:
            self.load_all(modalities)

    def _resolve_voice_path(self) -> Path | None:
        for fn in _VOICE_CANDIDATES:
            cand = self.models_dir / fn
            if cand.is_file():
                return cand
        return None

    def _build_engine(self, name: str) -> Any:
        from shobdo import (
            BridgeONNX,
            ClearONNX,
            EarONNX,
            EchoONNX,
            EmbedONNX,
            GuardONNX,
            ReadONNX,
            SenseONNX,
            VoiceONNX,
        )
        from shobdo_pulse import PulseONNX

        if name == "voice":
            vp = self._resolve_voice_path()
            if vp is None:
                raise FileNotFoundError(f"No Shobdo Voice ONNX found in {self.models_dir}")
            return VoiceONNX(vp, threads=self.threads)
        if name == "sense":
            return SenseONNX(self.models_dir, threads=self.threads)
        if name == "ear":
            return EarONNX(self.models_dir, threads=self.threads, nbest_lm=self.nbest_lm)
        if name == "read":
            return ReadONNX(self.models_dir, threads=self.threads)
        if name == "pulse":
            onnx_p = self.models_dir / "shobdo-pulse-v1-int8.onnx"
            use_fb = True if self.fallback_mode is True else (self.fallback_mode if onnx_p.is_file() else True)
            return PulseONNX(onnx_p if not use_fb else None, threads=self.threads, fallback_mode=use_fb)
        if name == "embed":
            return EmbedONNX(self.models_dir, threads=self.threads, fallback_mode=self.fallback_mode)
        if name == "guard":
            return GuardONNX(self.models_dir, threads=self.threads, fallback_mode=self.fallback_mode)
        if name == "clear":
            return ClearONNX(self.models_dir, threads=self.threads, fallback_mode=self.fallback_mode)
        if name == "echo":
            return EchoONNX(self.models_dir, threads=self.threads, fallback_mode=self.fallback_mode)
        if name == "bridge":
            return BridgeONNX(self.models_dir, threads=self.threads, fallback_mode=self.fallback_mode)
        raise KeyError(f"Unknown Shobdo modality: {name!r}")

    def get(self, modality: str) -> Any:
        key = str(modality).strip().lower()
        if key not in ALL_MODALITIES:
            raise KeyError(f"Unknown Shobdo modality {modality!r}; expected one of {ALL_MODALITIES}")
        if key not in self._engines:
            self._engines[key] = self._build_engine(key)
        return self._engines[key]

    @property
    def voice(self):
        return self.get("voice")

    @property
    def sense(self):
        return self.get("sense")

    @property
    def ear(self):
        return self.get("ear")

    @property
    def read(self):
        return self.get("read")

    @property
    def pulse(self):
        return self.get("pulse")

    @property
    def embed_engine(self):
        return self.get("embed")

    @property
    def guard_engine(self):
        return self.get("guard")

    @property
    def clear(self):
        return self.get("clear")

    @property
    def echo(self):
        return self.get("echo")

    @property
    def bridge(self):
        return self.get("bridge")

    def available_modalities(self) -> dict[str, str]:
        """Report whether ONNX weights or fallback mode back each of the 10 modalities."""
        status: dict[str, str] = {}
        onnx_checks = {
            "voice": self._resolve_voice_path() is not None,
            "sense": (self.models_dir / "shobdo-sense-meta.json").is_file(),
            "ear": (self.models_dir / "shobdo-ear-fc22-int8.onnx").is_file(),
            "read": (self.models_dir / "shobdo-read-det-int8.onnx").is_file()
            and (self.models_dir / "shobdo-read-rec-int8.onnx").is_file(),
            "pulse": (self.models_dir / "shobdo-pulse-v1-int8.onnx").is_file(),
            "embed": (self.models_dir / "shobdo-embed-v1-int8.onnx").is_file(),
            "guard": (self.models_dir / "shobdo-guard-v1-int8.onnx").is_file(),
            "clear": (self.models_dir / "shobdo-clear-v1-int8.onnx").is_file(),
            "echo": (self.models_dir / "shobdo-echo-v1-int8.onnx").is_file(),
            "bridge": all(
                (self.models_dir / f"shobdo-bridge-{t}-v1-int8.onnx").is_file()
                for t in ("audio", "vision", "text")
            ),
        }
        for mod in ALL_MODALITIES:
            if onnx_checks[mod]:
                status[mod] = "onnx"
            elif mod in ("pulse", "embed", "guard", "clear", "echo", "bridge"):
                status[mod] = "fallback"
            else:
                status[mod] = "missing"
        return status

    def load_all(self, modalities: Sequence[str] | None = None) -> dict[str, str]:
        """Eagerly load requested modalities (or all available ones) and return modes."""
        targets = tuple(str(m).strip().lower() for m in modalities) if modalities is not None else ALL_MODALITIES
        avail = self.available_modalities()
        loaded: dict[str, str] = {}
        for mod in targets:
            if avail.get(mod) == "missing":
                continue
            eng = self.get(mod)
            loaded[mod] = "fallback" if getattr(eng, "fallback_mode", False) else "onnx"
        return loaded

    def norm(self, text: str) -> str:
        return normalize_text(text)

    def phonemize(self, text: str) -> dict[str, Any]:
        from shobdo import Phonology

        return Phonology.trace(text)

    def speak(self, text: str, speaker: str = "female", **kwargs: Any):
        return self.voice.synthesize(text, speaker=speaker, **kwargs)

    def repair(self, text: str, mode: str = "<fix>", **kwargs: Any) -> str:
        return self.sense.run(text, mode=mode, **kwargs)

    def translate(self, text: str, mode: str = "<bn2en>", **kwargs: Any) -> str:
        return self.sense.run(text, mode=mode, **kwargs)

    def transcribe(self, audio_or_pcm: Any, **kwargs: Any):
        return self.ear.transcribe(audio_or_pcm, **kwargs)

    def read_image(self, image_or_bytes: Any, **kwargs: Any):
        return self.read.read_image(image_or_bytes, **kwargs)

    def vad(self, pcm: Sequence[float], sample_rate: int = 16000) -> dict[str, Any]:
        return self.pulse.detect(pcm, sample_rate=sample_rate)

    def embed(self, texts: Sequence[str], dim: int = 384) -> list[list[float]]:
        return self.embed_engine.encode(texts, dim=dim)

    def guard(self, text: str) -> dict[str, Any]:
        return self.guard_engine.scan(text)

    def enhance(self, pcm: Sequence[float], sample_rate: int = 16000) -> list[float]:
        return self.clear.enhance(pcm, sample_rate=sample_rate)

    def speaker_embed(self, pcm: Sequence[float], sample_rate: int = 16000, dim: int = 192) -> list[float]:
        return self.echo.embed_audio(pcm, sample_rate=sample_rate, dim=dim)

    def diarize(self, pcm: Sequence[float], sample_rate: int = 16000) -> dict[str, Any]:
        return self.echo.diarize_audio(pcm, sample_rate=sample_rate)

    def bridge_search(self, query_vec: Sequence[float], corpus_vecs: Sequence[Sequence[float]], top_k: int = 5):
        return self.bridge.cross_modal_search(query_vec, corpus_vecs, top_k=top_k)

    def rag(self, documents: Sequence[str | dict[str, Any]] | None = None):
        from shobdo.rag import ShobdoRAGIndex

        if self._rag_index is None:
            self._rag_index = ShobdoRAGIndex(embedder=self.embed_engine)
        if documents:
            self._rag_index.add_documents(list(documents))
        return self._rag_index

    def health(self) -> dict[str, Any]:
        avail = self.available_modalities()
        return {
            "models_dir": str(self.models_dir),
            "threads": self.threads,
            "loaded": sorted(self._engines.keys()),
            "modalities": avail,
            "modality_count": len(ALL_MODALITIES),
        }


def load_omni(
    models_dir: str | Path = "web/models",
    *,
    threads: int = 1,
    eager: bool = False,
    modalities: Sequence[str] | None = None,
    fallback_mode: bool | None = None,
) -> ShobdoOmni:
    """Construct a `ShobdoOmni` unified 10-modality client."""
    return ShobdoOmni(
        models_dir=models_dir,
        threads=threads,
        eager=eager,
        modalities=modalities,
        fallback_mode=fallback_mode,
    )


__all__ = ["ALL_MODALITIES", "ShobdoOmni", "load_omni"]
