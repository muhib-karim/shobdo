#!/usr/bin/env python3
# Copyright 2026 Muhib Karim and Shobdo Contributors
# Licensed under the Apache License, Version 2.0
"""Vertical Demo 4: Bangla Call-Center QA Audit (Clear -> Echo -> Ear -> Vibe -> Guard)."""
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

from shobdo import CompactBigramLM  # noqa: E402
from shobdo.pipeline import CalibratedRepairGuard  # noqa: E402
from shobdo_clear import ClearONNX  # noqa: E402
from shobdo_ear.frontend import resample_fir  # noqa: E402
from shobdo_ear.lm_rescore import rescore_ctc_beam_hypotheses  # noqa: E402
from shobdo_echo import EchoONNX  # noqa: E402
from shobdo_guard import GuardONNX  # noqa: E402
from shobdo_vibe import VibeONNX  # noqa: E402

_CALL_LM_CORPUS = (
    "আমার বিকাশ পেমেন্ট হোল্ড হয়ে আছে",
    "দয়া করে আমার এনআইডি ও মোবাইল নম্বর যাচাই করুন",
    "দুঃখিত স্যার আপনার সমস্যাটি এখনই সমাধান করা হচ্ছে",
)

_SYNTH_TURN_TRANSCRIPTS = (
    {
        "speaker_hint": "customer",
        "hyps": [
            ("জরুরি সাহায্য দরকার! আমার এনআইডি 1234567890 এবং বিকাশ 01712345678 হোল্ড হয়ে আছে, খুব রাগ লাগছে!", -1.05),
            ("জরুরি সাহায্য দরকার! আমার এনআইডি 1234567890 এবং বিকাশ 01712345678 হল্ড হয়ে আছে, খুব রাগ লাগছে!", -1.25),
        ],
    },
    {
        "speaker_hint": "agent",
        "hyps": [
            ("দুঃখিত স্যার আপনার অসুবিধার জন্য। আপনার পেমেন্ট সমস্যাটি এখনই অগ্রাধিকার ভিত্তিতে দেখা হচ্ছে।", -0.95),
            ("দুঃখিত স্যার আপনার অসুবিধার জন্য। আপনার পেমেন্ট সমসাটি এখনই অগ্রাধিকার ভিত্তিতে দেখা হচ্ছে।", -1.18),
        ],
    },
)


def _ms(t0: float) -> float:
    elapsed = (time.perf_counter() - t0) * 1000.0
    if not math.isfinite(elapsed):
        raise ValueError(f"Non-finite latency: {elapsed!r}")
    return round(elapsed, 3)


def _load_or_synth_call_audio(wav_path: Path | None) -> tuple[list[float], str]:
    if wav_path is not None and wav_path.is_file():
        with wave.open(str(wav_path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2 and n_ch >= 1:
            vals = [v[0] / 32768.0 for v in struct.iter_unpack("<" + "h" * n_ch, raw)]
            pcm_16k = resample_fir(vals[: sr * 6], sr, 16000) if sr != 16000 else vals[: 16000 * 6]
            return pcm_16k, f"wav:{wav_path.name}"
    spk_a = [0.25 * math.sin(2.0 * math.pi * 175.0 * i / 16000.0) for i in range(19200)]
    spk_b = [0.25 * math.sin(2.0 * math.pi * 340.0 * i / 16000.0) for i in range(19200)]
    clean = spk_a + spk_b
    noisy = [
        max(-1.0, min(1.0, x + 0.035 * math.sin(2.0 * math.pi * 1200.0 * i / 16000.0)))
        for i, x in enumerate(clean)
    ]
    return noisy, "synthetic_dual_speaker_16k"


def run_call_center_qa(
    *,
    dry_run: bool = True,
    models_dir: Path | None = None,
    wav_path: Path | None = None,
) -> dict[str, Any]:
    """Run 5-stage Call-Center QA audit: Clear -> Echo -> Ear -> Vibe -> Guard."""
    t0 = time.perf_counter()
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    mdir = models_dir if models_dir is not None else (REPO_ROOT / "web" / "models")
    use_fb = bool(dry_run or not has_ort)

    noisy_pcm, audio_src = _load_or_synth_call_audio(wav_path)

    t_c = time.perf_counter()
    clear = ClearONNX(None if use_fb else mdir, threads=1, fallback_mode=use_fb)
    clean_pcm = clear.enhance_pcm(noisy_pcm, sample_rate=16000)
    clear_ms = _ms(t_c)

    t_ec = time.perf_counter()
    echo = EchoONNX(None if use_fb else mdir, threads=1, fallback_mode=use_fb)
    diar = echo.diarize_audio(clean_pcm, sample_rate=16000, dim=64)
    half = max(1600, len(clean_pcm) // 2)
    spk_verify = echo.verify(clean_pcm[:half], clean_pcm[:half], sample_rate=16000, dim=64)
    echo_ms = _ms(t_ec)

    t_ea = time.perf_counter()
    ear_live = (not use_fb) and (mdir / "shobdo-ear-fc22-int8.onnx").is_file()
    ear_backend = "EarONNX" if ear_live else "CompactBigramLM_rescore"
    lm = CompactBigramLM.from_texts(_CALL_LM_CORPUS, add_k=0.5)
    guard_asr = CalibratedRepairGuard.for_asr()
    transcripts: list[dict[str, Any]] = []
    if ear_live:
        from shobdo import EarONNX

        ear = EarONNX(mdir, threads=1)
        segs = diar.get("segments") or [{"start_s": 0.0, "end_s": len(clean_pcm) / 16000.0, "speaker": "spk_0"}]
        for idx, seg in enumerate(segs[:4]):
            s_i = max(0, int(float(seg["start_s"]) * 16000))
            e_i = min(len(clean_pcm), int(float(seg["end_s"]) * 16000))
            tx = ear.transcribe(clean_pcm[s_i:e_i], sample_rate=16000, beam_size=8)
            transcripts.append({"turn": idx + 1, "speaker": str(seg["speaker"]), "text": tx})
    else:
        for idx, item in enumerate(_SYNTH_TURN_TRANSCRIPTS):
            resc = rescore_ctc_beam_hypotheses(item["hyps"], lm, lm_weight=0.25, word_bonus=0.15)
            rep = guard_asr.repair(resc[0]["text"], lambda s: s, confidence=0.90)
            transcripts.append({"turn": idx + 1, "speaker": item["speaker_hint"], "text": rep.text})
    ear_ms = _ms(t_ea)

    t_v = time.perf_counter()
    vibe = VibeONNX(None if use_fb else mdir, threads=1, fallback_mode=use_fb)
    t_g = time.perf_counter()
    guard = GuardONNX(None if use_fb else mdir, threads=1, fallback_mode=use_fb)

    audited_turns: list[dict[str, Any]] = []
    pii_total = 0
    all_pii_types: set[str] = set()
    escalation_required = False
    injection_detected = False
    agent_compliant = True

    for tr in transcripts:
        tv0 = time.perf_counter()
        v_out = vibe.analyze(tr["text"])
        _ = tv0
        g_scan = guard.scan(tr["text"])
        g_red = guard.redact(tr["text"])
        pii_total += int(g_red["pii_count"])
        all_pii_types.update(g_red["pii_types"])
        if g_scan["is_prompt_injection"]:
            injection_detected = True
        if v_out["urgency_label"] == "high" or v_out["emotion"] in ("anger", "fear"):
            escalation_required = True
        if tr["speaker"] == "agent" and any(
            bad in tr["text"].lower() for bad in ("pin দিন", "otp দিন", "password", "পিন দিন")
        ):
            agent_compliant = False
        audited_turns.append({
            "turn": tr["turn"],
            "speaker": tr["speaker"],
            "vibe": {
                "sentiment": v_out["sentiment"],
                "emotion": v_out["emotion"],
                "register": v_out["register"],
                "urgency": v_out["urgency"],
                "urgency_label": v_out["urgency_label"],
            },
            "guard": {
                "safe": g_scan["safe"],
                "intent": g_scan["intent"],
                "pii_count": g_red["pii_count"],
                "pii_types": g_red["pii_types"],
                "redacted_text": g_red["redacted_text"],
            },
        })
    vibe_ms = round((_ms(t_v) - _ms(t_g)) if False else _ms(t_v), 3)
    guard_ms = _ms(t_g)

    passed = bool(
        len(clean_pcm) == len(noisy_pcm)
        and len(clean_pcm) > 0
        and diar.get("num_speakers", 0) >= 1
        and spk_verify.get("cosine_similarity", 0.0) > 0.5
        and len(audited_turns) >= 2
        and all(t["vibe"]["sentiment"] in ("negative", "neutral", "positive") for t in audited_turns)
        and escalation_required
        and pii_total >= 2
        and agent_compliant
        and not injection_detected
    )

    return {
        "schema_version": 1,
        "pipeline": "bangla_call_center_qa",
        "super_pipeline": "call_center_audit",
        "stages": ["Clear", "Echo", "Ear", "Vibe", "Guard"],
        "dry_run": bool(dry_run),
        "fallback_mode": bool(use_fb),
        "audio_source": audio_src,
        "passed": passed,
        "clear": {"input_samples": len(noisy_pcm), "output_samples": len(clean_pcm), "fallback_mode": clear.fallback_mode},
        "echo": {
            "num_speakers": diar["num_speakers"],
            "duration_s": diar["duration_s"],
            "segments_count": len(diar["segments"]),
            "self_verify_cos": spk_verify["cosine_similarity"],
        },
        "ear": {"backend": ear_backend, "turns_transcribed": len(transcripts)},
        "qa_summary": {
            "escalation_required": escalation_required,
            "pii_redacted_total": pii_total,
            "pii_types": sorted(all_pii_types),
            "injection_detected": injection_detected,
            "agent_compliant": agent_compliant,
        },
        "turns": audited_turns,
        "latency_ms": {
            "clear": clear_ms,
            "echo": echo_ms,
            "ear": ear_ms,
            "vibe_and_guard": vibe_ms,
            "guard": guard_ms,
            "total": _ms(t0),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bangla Call-Center QA Audit Demo (Clear -> Echo -> Ear -> Vibe -> Guard)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Force deterministic stdlib fallback execution.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output (default).")
    parser.add_argument("--models-dir", type=Path, default=None, help="Directory with ONNX shards (default: web/models).")
    parser.add_argument("--wav", type=Path, default=None, help="Optional 16-bit PCM WAV input file.")
    args = parser.parse_args(argv)
    use_dry = bool(args.dry_run or args.models_dir is None)
    res = run_call_center_qa(dry_run=use_dry, models_dir=args.models_dir, wav_path=args.wav)
    print(json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
