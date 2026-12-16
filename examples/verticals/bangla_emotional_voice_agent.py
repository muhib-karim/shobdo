#!/usr/bin/env python3
# Copyright 2026 Muhib Karim and Shobdo Contributors
# Licensed under the Apache License, Version 2.0
"""Vertical Demo 6: Bangla Emotional Voice Agent (Pulse -> Clear -> Ear -> Vibe -> Guard -> Sense -> Voice)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any
import wave

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import CompactBigramLM, Phonology  # noqa: E402
from shobdo.pipeline import CalibratedRepairGuard  # noqa: E402
from shobdo.streaming_api import split_bangla_sentences  # noqa: E402
from shobdo.voice import encode_pcm16_wav_bytes  # noqa: E402
from shobdo_clear import ClearONNX  # noqa: E402
from shobdo_ear import route_to_sense_mode  # noqa: E402
from shobdo_ear.frontend import resample_fir  # noqa: E402
from shobdo_ear.lm_rescore import rescore_ctc_beam_hypotheses  # noqa: E402
from shobdo_guard import GuardONNX  # noqa: E402
from shobdo_norm import NormOptions, normalize_text  # noqa: E402
from shobdo_pulse import PulseONNX  # noqa: E402
from shobdo_pulse.model import PulseConfig, StreamingEndpointer  # noqa: E402
from shobdo_sense.frontend import encode_source  # noqa: E402
from shobdo_sense.streaming import REGIONS, RegionEMA  # noqa: E402
from shobdo_vibe import VibeONNX  # noqa: E402

_AGENT_LM_CORPUS = (
    "জরুরি সাহায্য লাগবে আমার বিকাশ পেমেন্ট হোল্ড হয়ে আছে",
    "আমার এনআইডি ও মোবাইল নম্বর যাচাই করুন",
    "খুব রাগ লাগছে এখনই সমাধান দিন",
)


def _ms(t0: float) -> float:
    elapsed = (time.perf_counter() - t0) * 1000.0
    if not math.isfinite(elapsed):
        raise ValueError(f"Non-finite latency: {elapsed!r}")
    return round(elapsed, 3)


def _load_or_synth_agent_audio(wav_path: Path | None) -> tuple[list[float], str]:
    if wav_path is not None and wav_path.is_file():
        with wave.open(str(wav_path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2 and n_ch >= 1:
            vals = [v[0] / 32768.0 for v in struct.iter_unpack("<" + "h" * n_ch, raw)]
            pcm_16k = resample_fir(vals[: sr * 4], sr, 16000) if sr != 16000 else vals[: 16000 * 4]
            return pcm_16k, f"wav:{wav_path.name}"
    speech = [0.28 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(16000)]
    tail = [0.0] * 6400
    noisy = [
        max(-1.0, min(1.0, x + 0.03 * math.sin(2.0 * math.pi * 1100.0 * i / 16000.0)))
        for i, x in enumerate(speech + tail)
    ]
    return noisy, "synthetic_16k_burst"


def _adapt_prosody_from_vibe(vibe_out: dict[str, Any]) -> dict[str, Any]:
    emo = str(vibe_out["emotion"])
    urg = str(vibe_out["urgency_label"])
    sent = str(vibe_out["sentiment"])
    if urg == "high" or emo in ("anger", "fear"):
        return {"policy": "calm_empathetic_deescalation", "speed": 0.94, "pitch_shift": -0.5}
    if emo == "sadness" or sent == "negative":
        return {"policy": "warm_reassuring", "speed": 0.96, "pitch_shift": -0.25}
    if emo == "joy" or sent == "positive":
        return {"policy": "upbeat_helpful", "speed": 1.03, "pitch_shift": 0.25}
    return {"policy": "balanced_neutral", "speed": 1.0, "pitch_shift": 0.0}


def run_emotional_voice_agent(
    *,
    dry_run: bool = True,
    models_dir: Path | None = None,
    wav_path: Path | None = None,
) -> dict[str, Any]:
    """Run 7-stage voice agent: Pulse -> Clear -> Ear -> Vibe -> Guard -> Sense -> Voice."""
    t0 = time.perf_counter()
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    mdir = models_dir if models_dir is not None else (REPO_ROOT / "web" / "models")
    use_fb = bool(dry_run or not has_ort)

    pcm_in, audio_src = _load_or_synth_agent_audio(wav_path)

    # 1. Pulse VAD + Barge-In
    t_p = time.perf_counter()
    pcfg = PulseConfig()
    pulse = PulseONNX(None if use_fb else (mdir / "shobdo-pulse-v1-int8.onnx"), threads=1, fallback_mode=use_fb)
    segments = pulse.detect_speech_segments(pcm_in, sample_rate=16000)
    ep = StreamingEndpointer(frame_ms=pcfg.frame_ms, min_speech_ms=80, hangover_ms=200)
    vad_events = [
        ep.step(sp, ep_p, tts_active=False)
        for sp, ep_p in (
            (0.10, 0.02), (0.75, 0.05), (0.84, 0.05), (0.91, 0.05), (0.88, 0.06), (0.80, 0.10),
            (0.20, 0.72), (0.12, 0.85), (0.10, 0.90), (0.10, 0.92), (0.10, 0.94), (0.10, 0.95),
            (0.10, 0.96), (0.10, 0.97),
        )
    ]
    barge_ep = StreamingEndpointer(frame_ms=pcfg.frame_ms, barge_in_ms=60)
    barge_events = [barge_ep.step(0.88, 0.04, tts_active=True) for _ in range(4)]
    p_ms = _ms(t_p)

    # 2. Clear Speech Enhancement
    t_c = time.perf_counter()
    clear = ClearONNX(None if use_fb else mdir, threads=1, fallback_mode=use_fb)
    clean_pcm = clear.enhance_pcm(pcm_in, sample_rate=16000)
    c_ms = _ms(t_c)

    # 3. Ear Streaming ASR
    t_e = time.perf_counter()
    ear_live = (not use_fb) and (mdir / "shobdo-ear-fc22-int8.onnx").is_file()
    if ear_live:
        from shobdo import EarONNX

        ear = EarONNX(mdir, threads=1)
        raw_transcript = str(ear.transcribe(clean_pcm, sample_rate=16000, beam_size=8))
        ear_backend = "EarONNX"
    else:
        lm = CompactBigramLM.from_texts(_AGENT_LM_CORPUS, add_k=0.5)
        resc = rescore_ctc_beam_hypotheses(
            [
                ("জরুরি সাহায্য দরকার! আমার বিকাশ 01712345678 হোল্ড হয়ে আছে, খুব রাগ লাগছে!", -1.02),
                ("জরুরি সাহায্য দরকার! আমার বিকাশ 01712345678 হল্ড হয়ে আছে, খুব রাগ লাগছে!", -1.25),
            ],
            lm,
            lm_weight=0.25,
            word_bonus=0.15,
        )
        raw_transcript = resc[0]["text"]
        ear_backend = "CompactBigramLM_rescore"
    e_ms = _ms(t_e)

    # 4. Vibe Emotion, Sentiment, Register & Urgency -> Prosody Policy
    t_vb = time.perf_counter()
    vibe = VibeONNX(None if use_fb else mdir, threads=1, fallback_mode=use_fb)
    vibe_out = vibe.analyze(raw_transcript)
    prosody = _adapt_prosody_from_vibe(vibe_out)
    vb_ms = _ms(t_vb)

    # 5. Guard PII Redaction & Injection Check
    t_g = time.perf_counter()
    guard = GuardONNX(None if use_fb else mdir, threads=1, fallback_mode=use_fb)
    scan_in = guard.scan(raw_transcript)
    red_in = guard.redact(raw_transcript)
    g_ms = _ms(t_g)

    # 6. Sense Normalization & Empathetic Reply Drafting
    t_s = time.perf_counter()
    routed_mode = route_to_sense_mode(raw_transcript, dialect_hint=(vibe_out["register"] == "regional_dialect"))
    ema = RegionEMA(decay=0.65, regions=REGIONS)
    ema.update([0.8, 0.2, 0.1, 0.1, 0.2])
    src_ids, _ = encode_source(red_in["redacted_text"], routed_mode, max_len=256, schema=2)
    repair_dec = CalibratedRepairGuard.for_asr().repair(
        "আমার পেমেন্ট হল্ড হয়ে আছে, খুব রাগ লাগছে",
        lambda _: "আমার পেমেন্ট হোল্ড হয়ে আছে, খুব রাগ লাগছে",
        confidence=0.68,
    )
    draft_reply = "দুঃখিত আপনার অসুবিধার জন্য। আপনার পেমেন্ট সমস্যাটি সর্বোচ্চ অগ্রাধিকার দিয়ে এখনই যাচাই করা হচ্ছে।"
    if (not use_fb) and (mdir / "shobdo-sense-meta.json").is_file() and (mdir / "shobdo-sense-encoder-int8.onnx").is_file():
        from shobdo import SenseONNX

        sense = SenseONNX(mdir, threads=1)
        _ = sense.run(repair_dec.text, mode=routed_mode)
    reply_norm = normalize_text(draft_reply, NormOptions())
    reply_scan = guard.scan(reply_norm)
    s_ms = _ms(t_s)

    # 7. Voice 24 kHz TTS Synthesis
    t_vo = time.perf_counter()
    chunks = split_bangla_sentences(reply_norm, max_chars=80)
    phoneme_counts = [len(Phonology.phonemize(ch, schema=2).ids) for ch in chunks]
    voice_live = (not use_fb) and (mdir / "shobdo-voice-v2-lite-int8.onnx").is_file()
    if voice_live:
        from shobdo import VoiceONNX

        voice = VoiceONNX(mdir / "shobdo-voice-v2-lite-int8.onnx", threads=1)
        pcm_out, out_sr = voice.speak(
            reply_norm,
            voice="bd_female",
            speed=float(prosody["speed"]),
            pitch_shift=float(prosody["pitch_shift"]),
        )
        wav_bytes = encode_pcm16_wav_bytes(pcm_out.tolist() if hasattr(pcm_out, "tolist") else pcm_out, sample_rate=out_sr)
        voice_backend = "VoiceONNX"
    else:
        out_sr = 24000
        synth = [0.12 * math.sin(2.0 * math.pi * 210.0 * i / 24000.0) for i in range(4800)]
        wav_bytes = encode_pcm16_wav_bytes(synth, sample_rate=out_sr)
        voice_backend = "Phonology_plus_PCM16_WAV_fallback"
    vo_ms = _ms(t_vo)

    passed = bool(
        len(segments) >= 1
        and "onset" in vad_events
        and "endpoint" in vad_events
        and "barge_in" in barge_events
        and len(clean_pcm) == len(pcm_in)
        and len(raw_transcript) > 0
        and vibe_out["urgency_label"] == "high"
        and prosody["policy"] == "calm_empathetic_deescalation"
        and not scan_in["is_prompt_injection"]
        and red_in["pii_count"] >= 1
        and reply_scan["safe"]
        and len(src_ids) > 4
        and repair_dec.accepted
        and all(cnt > 0 for cnt in phoneme_counts)
        and wav_bytes[:4] == b"RIFF"
        and len(wav_bytes) > 44
    )

    return {
        "schema_version": 1,
        "pipeline": "bangla_emotional_voice_agent",
        "super_pipeline": "voice_agent",
        "stages": ["Pulse", "Clear", "Ear", "Vibe", "Guard", "Sense", "Voice"],
        "dry_run": bool(dry_run),
        "fallback_mode": bool(use_fb),
        "audio_source": audio_src,
        "passed": passed,
        "pulse": {"segments": len(segments), "vad_events": vad_events, "barge_in_verified": "barge_in" in barge_events},
        "clear": {"input_samples": len(pcm_in), "output_samples": len(clean_pcm), "fallback_mode": clear.fallback_mode},
        "ear": {"backend": ear_backend, "raw_transcript": raw_transcript},
        "vibe": {
            "sentiment": vibe_out["sentiment"],
            "emotion": vibe_out["emotion"],
            "register": vibe_out["register"],
            "urgency": vibe_out["urgency"],
            "urgency_label": vibe_out["urgency_label"],
            "prosody_adaptation": prosody,
        },
        "guard": {
            "intent": scan_in["intent"],
            "pii_redacted": red_in["pii_count"],
            "pii_types": red_in["pii_types"],
            "redacted_input": red_in["redacted_text"],
            "reply_safe": reply_scan["safe"],
        },
        "sense": {
            "routed_mode": routed_mode,
            "encoded_len": len(src_ids),
            "repair_accepted": repair_dec.accepted,
            "reply_normalized": reply_norm,
        },
        "voice": {
            "backend": voice_backend,
            "sentence_chunks": len(chunks),
            "phoneme_counts": phoneme_counts,
            "sample_rate_hz": out_sr,
            "wav_bytes": len(wav_bytes),
        },
        "latency_ms": {
            "pulse": p_ms,
            "clear": c_ms,
            "ear": e_ms,
            "vibe": vb_ms,
            "guard": g_ms,
            "sense": s_ms,
            "voice": vo_ms,
            "total": _ms(t0),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bangla Emotional Voice Agent Demo (Pulse -> Clear -> Ear -> Vibe -> Guard -> Sense -> Voice)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Force deterministic stdlib fallback execution.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output (default).")
    parser.add_argument("--models-dir", type=Path, default=None, help="Directory with ONNX shards (default: web/models).")
    parser.add_argument("--wav", type=Path, default=None, help="Optional 16-bit PCM WAV input file.")
    args = parser.parse_args(argv)
    use_dry = bool(args.dry_run or args.models_dir is None)
    res = run_emotional_voice_agent(dry_run=use_dry, models_dir=args.models_dir, wav_path=args.wav)
    print(json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
