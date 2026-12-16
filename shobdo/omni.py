"""Unified 12-modality Omni entrypoint for Shobdo (`shobdo.omni`).

Provides lazy, zero-bloat access to all 12 Shobdo modalities through one facade:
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
  11. Vibe   (Bangla/Banglish Sentiment, Emotion, Register & Urgency Analyzer)
  12. Rank   (Cross-Encoder Reranker for Bangla/Banglish/English RAG)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import time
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
    "vibe",
    "rank",
)

_VOICE_CANDIDATES = (
    "shobdo-voice-v2-lite-int8.onnx",
    "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-voice-v0.1.onnx",
    "shobdo-voice-lite-v0.1.onnx",
)


class ShobdoOmni:
    """Unified lazy facade over all 12 Shobdo Edge-AI modalities."""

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
            RankONNX,
            ReadONNX,
            SenseONNX,
            VibeONNX,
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
        if name == "vibe":
            return VibeONNX(self.models_dir, threads=self.threads, fallback_mode=self.fallback_mode)
        if name == "rank":
            return RankONNX(self.models_dir, threads=self.threads, fallback_mode=self.fallback_mode)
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

    @property
    def vibe_engine(self):
        return self.get("vibe")

    @property
    def rank_engine(self):
        return self.get("rank")

    def available_modalities(self) -> dict[str, str]:
        """Report whether ONNX weights or fallback mode back each of the 12 modalities."""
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
            "vibe": (self.models_dir / "shobdo-vibe-v1-int8.onnx").is_file(),
            "rank": (self.models_dir / "shobdo-rank-v1-int8.onnx").is_file(),
        }
        for mod in ALL_MODALITIES:
            if onnx_checks[mod]:
                status[mod] = "onnx"
            elif mod in ("pulse", "embed", "guard", "clear", "echo", "bridge", "vibe", "rank"):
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

    def vibe(self, text: str) -> dict[str, Any]:
        return self.vibe_engine.analyze(text)

    def rank(self, query: str, docs: Sequence[str], top_k: int = 10) -> list[dict[str, Any]]:
        return self.rank_engine.rerank(query, docs, top_k=top_k)

    def rag(self, documents: Sequence[str | dict[str, Any]] | None = None):
        from shobdo.rag import ShobdoRAGIndex

        if self._rag_index is None:
            self._rag_index = ShobdoRAGIndex(embedder=self.embed_engine, reranker=self.rank_engine)
        if documents:
            self._rag_index.add_documents(list(documents))
        return self._rag_index

    def _try_engine(self, modality: str) -> Any | None:
        if modality in self._engines:
            return self._engines[modality]
        if self.fallback_mode is True and modality in ("voice", "sense", "ear", "read"):
            return None
        try:
            return self.get(modality)
        except (FileNotFoundError, ImportError, RuntimeError):
            return None

    @staticmethod
    def _stage_mode(engine: Any | None) -> str:
        if engine is None:
            return "fallback"
        return "fallback" if bool(getattr(engine, "fallback_mode", False)) else "onnx"

    @staticmethod
    def _decode_pcm(audio: Any, sample_rate: int = 16000) -> tuple[list[float], int]:
        if isinstance(audio, (bytes, bytearray, Path)):
            from shobdo.ear import _decode_audio_input
            samples, sr = _decode_audio_input(audio)
            return [float(x) for x in samples], int(sr or sample_rate)
        if isinstance(audio, str):
            p = Path(audio)
            if p.is_file():
                from shobdo.ear import _decode_audio_input
                samples, sr = _decode_audio_input(p)
                return [float(x) for x in samples], int(sr or sample_rate)
            return [], int(sample_rate)
        if hasattr(audio, "tolist"):
            return [float(x) for x in audio.tolist()], int(sample_rate)
        return [float(x) for x in audio], int(sample_rate)

    def voice_agent(
        self,
        audio: Any,
        *,
        sample_rate: int = 16000,
        mode: str = "<bn>",
        voice: str = "bd_female",
        synthesize: bool = False,
    ) -> dict[str, Any]:
        """Compound Pipeline #1: Pulse -> Clear -> Ear -> Vibe -> Guard -> Sense -> optional Voice."""
        t0 = time.perf_counter()
        stages: dict[str, str] = {}
        fallback_text = audio if isinstance(audio, str) and not Path(audio).is_file() else ""
        pcm, sr = self._decode_pcm(audio, sample_rate)

        pulse_eng = self.pulse
        if callable(getattr(pulse_eng, "detect_speech_segments", None)):
            vad_segments = pulse_eng.detect_speech_segments(pcm, sample_rate=sr) if pcm else []
        else:
            vad_res = pulse_eng.detect(pcm, sample_rate=sr) if pcm else []
            vad_segments = vad_res if isinstance(vad_res, list) else list(vad_res.get("segments", []))
        stages["pulse"] = self._stage_mode(pulse_eng)

        clear_eng = self.clear
        if pcm:
            if callable(getattr(clear_eng, "enhance_pcm", None)):
                enhanced_pcm = clear_eng.enhance_pcm(pcm, sample_rate=sr)
            else:
                enhanced_pcm = clear_eng.enhance(pcm, sample_rate=sr)
        else:
            enhanced_pcm = []
        stages["clear"] = self._stage_mode(clear_eng)

        ear_eng = self._try_engine("ear")
        transcript = fallback_text
        if ear_eng is not None and enhanced_pcm:
            ear_out = ear_eng.transcribe(enhanced_pcm, sample_rate=sr)
            transcript = str(ear_out.get("text", "") if isinstance(ear_out, dict) else ear_out)
            stages["ear"] = self._stage_mode(ear_eng)
        else:
            stages["ear"] = "fallback"

        vibe_eng = self.vibe_engine
        vibe_res = vibe_eng.analyze(transcript)
        stages["vibe"] = self._stage_mode(vibe_eng)

        guard_eng = self.guard_engine
        guard_res = guard_eng.scan(transcript)
        stages["guard"] = self._stage_mode(guard_eng)

        sense_eng = self._try_engine("sense")
        if transcript.strip() and sense_eng is not None:
            response_text = str(sense_eng.run(transcript, mode=mode))
            stages["sense"] = self._stage_mode(sense_eng)
        else:
            response_text = normalize_text(transcript) if transcript.strip() else ""
            stages["sense"] = "fallback"

        audio_out: list[float] = []
        audio_sr = 24000
        if synthesize and response_text.strip():
            voice_eng = self._try_engine("voice")
            if voice_eng is not None:
                if callable(getattr(voice_eng, "speak", None)):
                    pcm_out, out_sr = voice_eng.speak(response_text, voice=voice)
                else:
                    pcm_out, out_sr = voice_eng.synthesize(response_text, speaker=voice)
                audio_out = [float(x) for x in (pcm_out.tolist() if hasattr(pcm_out, "tolist") else pcm_out)]
                audio_sr = int(out_sr)
                stages["voice"] = self._stage_mode(voice_eng)
            else:
                stages["voice"] = "fallback"
        else:
            stages["voice"] = "skipped"

        return {
            "pipeline": "voice_agent",
            "sample_rate": sr,
            "num_samples": len(pcm),
            "vad_segments": vad_segments,
            "speech_detected": bool(vad_segments),
            "transcript": transcript,
            "vibe": vibe_res,
            "guard": guard_res,
            "sense_mode": mode,
            "response_text": response_text,
            "synthesized": bool(synthesize and audio_out),
            "voice": voice,
            "audio": audio_out,
            "audio_sample_rate": audio_sr,
            "stages": stages,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def rag_answer(
        self,
        query: str,
        docs: Sequence[str],
        *,
        top_k: int = 5,
        mode: str = "<fix>",
    ) -> dict[str, Any]:
        """Compound Pipeline #2: Guard -> Embed -> Rank -> Sense."""
        from shobdo.rag import ShobdoRAGIndex

        t0 = time.perf_counter()
        q_str = "" if query is None else str(query)
        stages: dict[str, str] = {}

        guard_eng = self.guard_engine
        guard_res = guard_eng.scan(q_str)
        stages["guard"] = self._stage_mode(guard_eng)
        blocked = bool(guard_res.get("is_prompt_injection")) or (not bool(guard_res.get("safe", True)))
        if blocked:
            stages.update({"embed": "skipped", "rank": "skipped", "sense": "skipped"})
            return {
                "pipeline": "rag_answer",
                "query": q_str,
                "blocked": True,
                "guard": guard_res,
                "results": [],
                "top_k": int(top_k),
                "sense_mode": mode,
                "answer": "",
                "stages": stages,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        embed_eng = self.embed_engine
        rank_eng = self.rank_engine
        stages["embed"] = self._stage_mode(embed_eng)
        stages["rank"] = self._stage_mode(rank_eng)

        doc_list = [str(d) for d in docs]
        if doc_list and int(top_k) > 0:
            idx = ShobdoRAGIndex(embedder=embed_eng, reranker=rank_eng)
            idx.add_documents(doc_list)
            results = idx.search(
                q_str,
                top_k=int(top_k),
                rerank=True,
                rerank_candidates=max(int(top_k) * 3, 20),
            )
        else:
            results = []

        context = str(results[0]["text"]) if results else ""
        sense_eng = self._try_engine("sense")
        if context and sense_eng is not None:
            answer = str(sense_eng.run(context, mode=mode))
            stages["sense"] = self._stage_mode(sense_eng)
        else:
            answer = normalize_text(context) if context else ""
            stages["sense"] = "fallback"

        return {
            "pipeline": "rag_answer",
            "query": q_str,
            "blocked": False,
            "guard": guard_res,
            "results": results,
            "top_k": int(top_k),
            "sense_mode": mode,
            "answer": answer,
            "stages": stages,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def document_intelligence(self, image: Any, *, mode: str = "<fix>") -> dict[str, Any]:
        """Compound Pipeline #3: Read -> Sense -> Vibe -> Guard -> Embed."""
        t0 = time.perf_counter()
        stages: dict[str, str] = {}
        img_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")

        raw_lines: list[Any]
        if isinstance(image, str) and not (Path(image).suffix.lower() in img_exts and Path(image).is_file()):
            raw_lines = [{"text": ln, "conf": 0.95, "box": []} for ln in image.splitlines() if ln.strip()]
            stages["read"] = "fallback"
        elif isinstance(image, (list, tuple)):
            raw_lines = list(image)
            stages["read"] = "fallback"
        else:
            read_eng = self._try_engine("read")
            if read_eng is not None:
                raw_lines = list(read_eng.read_image(image) or [])
                stages["read"] = self._stage_mode(read_eng)
            else:
                raw_lines = []
                stages["read"] = "fallback"

        lines: list[dict[str, Any]] = []
        for item in raw_lines:
            if isinstance(item, dict):
                txt = str(item.get("text", "")).strip()
                if txt:
                    lines.append({
                        "text": txt,
                        "conf": float(item.get("conf", 0.95)),
                        "box": list(item.get("box", [])),
                    })
            else:
                txt = str(item).strip()
                if txt:
                    lines.append({"text": txt, "conf": 0.95, "box": []})

        raw_text = "\n".join(ln["text"] for ln in lines)
        sense_eng = self._try_engine("sense")
        if raw_text and sense_eng is not None:
            clean_text = str(sense_eng.run(raw_text, mode=mode))
            stages["sense"] = self._stage_mode(sense_eng)
        else:
            clean_text = normalize_text(raw_text) if raw_text else ""
            stages["sense"] = "fallback"

        vibe_eng = self.vibe_engine
        vibe_res = vibe_eng.analyze(clean_text)
        stages["vibe"] = self._stage_mode(vibe_eng)

        guard_eng = self.guard_engine
        guard_res = guard_eng.scan(clean_text)
        redacted_text = str(guard_eng.redact(clean_text).get("redacted_text", clean_text))
        stages["guard"] = self._stage_mode(guard_eng)

        embed_eng = self.embed_engine
        emb_raw = embed_eng.encode(clean_text, dim=384)
        embedding = [float(x) for x in emb_raw]
        stages["embed"] = self._stage_mode(embed_eng)

        return {
            "pipeline": "document_intelligence",
            "lines": lines,
            "raw_text": raw_text,
            "text": clean_text,
            "sense_mode": mode,
            "vibe": vibe_res,
            "guard": guard_res,
            "redacted_text": redacted_text,
            "embedding_dim": len(embedding),
            "embedding": embedding,
            "stages": stages,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def call_center_audit(
        self,
        audio: Any,
        *,
        sample_rate: int = 16000,
        max_speakers: int = 6,
    ) -> dict[str, Any]:
        """Compound Pipeline #4: Clear -> Echo -> Ear -> Vibe -> Guard."""
        t0 = time.perf_counter()
        stages: dict[str, str] = {}
        pcm, sr = self._decode_pcm(audio, sample_rate)

        clear_eng = self.clear
        if pcm:
            if callable(getattr(clear_eng, "enhance_pcm", None)):
                enhanced_pcm = clear_eng.enhance_pcm(pcm, sample_rate=sr)
            else:
                enhanced_pcm = clear_eng.enhance(pcm, sample_rate=sr)
        else:
            enhanced_pcm = []
        stages["clear"] = self._stage_mode(clear_eng)

        echo_eng = self.echo
        diar = echo_eng.diarize_audio(enhanced_pcm, sample_rate=sr, max_speakers=max_speakers) if enhanced_pcm else {
            "duration_s": 0.0,
            "num_speakers": 0,
            "speakers": [],
            "segments": [],
        }
        stages["echo"] = self._stage_mode(echo_eng)

        ear_eng = self._try_engine("ear")
        stages["ear"] = self._stage_mode(ear_eng)
        vibe_eng = self.vibe_engine
        stages["vibe"] = self._stage_mode(vibe_eng)
        guard_eng = self.guard_engine
        stages["guard"] = self._stage_mode(guard_eng)

        turns: list[dict[str, Any]] = []
        for seg in diar.get("segments", []):
            s_idx = max(0, int(round(float(seg.get("start_s", 0.0)) * sr)))
            e_idx = min(len(enhanced_pcm), int(round(float(seg.get("end_s", 0.0)) * sr)))
            seg_pcm = enhanced_pcm[s_idx:e_idx]
            seg_text = ""
            if ear_eng is not None and seg_pcm:
                ear_out = ear_eng.transcribe(seg_pcm, sample_rate=sr)
                seg_text = str(ear_out.get("text", "") if isinstance(ear_out, dict) else ear_out)
            t_vibe = vibe_eng.analyze(seg_text)
            t_guard = guard_eng.scan(seg_text)
            turns.append({**seg, "text": seg_text, "vibe": t_vibe, "guard": t_guard})

        transcript = " ".join(t["text"] for t in turns if t["text"]).strip()
        overall_vibe = vibe_eng.analyze(transcript)
        overall_guard = guard_eng.scan(transcript)
        redacted_transcript = str(guard_eng.redact(transcript).get("redacted_text", transcript))
        max_urgency = max([float(overall_vibe["urgency"]), *(float(t["vibe"]["urgency"]) for t in turns)], default=0.0)
        pii_count = len(overall_guard.get("pii_spans", []))
        escalation_recommended = bool(max_urgency >= 0.7 or not overall_guard.get("safe", True))

        return {
            "pipeline": "call_center_audit",
            "sample_rate": sr,
            "duration_s": float(diar.get("duration_s", round(len(pcm) / float(max(1, sr)), 3))),
            "num_speakers": int(diar.get("num_speakers", 0)),
            "speakers": list(diar.get("speakers", [])),
            "turns": turns,
            "transcript": transcript,
            "redacted_transcript": redacted_transcript,
            "vibe": overall_vibe,
            "guard": overall_guard,
            "pii_count": pii_count,
            "max_urgency": round(max_urgency, 6),
            "escalation_recommended": escalation_recommended,
            "stages": stages,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def health(self) -> dict[str, Any]:
        avail = self.available_modalities()
        return {
            "models_dir": str(self.models_dir),
            "threads": self.threads,
            "loaded": sorted(self._engines.keys()),
            "modalities": avail,
            "modality_count": len(ALL_MODALITIES),
        }

    def status(self) -> dict[str, Any]:
        return self.health()


def load_omni(
    models_dir: str | Path = "web/models",
    *,
    threads: int = 1,
    eager: bool = False,
    modalities: Sequence[str] | None = None,
    fallback_mode: bool | None = None,
) -> ShobdoOmni:
    """Construct a `ShobdoOmni` unified 12-modality client."""
    return ShobdoOmni(
        models_dir=models_dir,
        threads=threads,
        eager=eager,
        modalities=modalities,
        fallback_mode=fallback_mode,
    )


__all__ = ["ALL_MODALITIES", "ShobdoOmni", "load_omni"]
