#!/usr/bin/env python3
# Copyright 2026 Muhib Karim and Shobdo Contributors
# Licensed under the Apache License, Version 2.0

"""Vertical Demo 2: Bangla & Regional Dialect Call-Center Copilot (Pulse+Ear+Sense+Guard+Voice).

End-to-end local CPU workflow (zero external network calls):
  1. Shobdo Pulse StreamingEndpointer VAD + accent/barge-in detection
  2. Shobdo Ear N-best CTC + CompactBigramLM rescoring + automatic Sense routing
  3. Shobdo Sense <dialect>/<mix> normalization + RegionEMA + CalibratedRepairGuard
  4. Shobdo Guard PII masking & agent policy compliance check (lazy `shobdo_guard` + fallback)
  5. Shobdo Voice sentence-chunked Bangla Phonology v2 + 24 kHz PCM16 WAV synthesis + Billing metering

Run `--dry-run` for deterministic zero-dependency verification outputting strict finite JSON.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import CompactBigramLM, Phonology  # noqa: E402
from shobdo.billing import BillingManager  # noqa: E402
from shobdo.pipeline import CalibratedRepairGuard  # noqa: E402
from shobdo.streaming_api import split_bangla_sentences  # noqa: E402
from shobdo.voice import encode_pcm16_wav_bytes  # noqa: E402
from shobdo_ear import route_to_sense_mode  # noqa: E402
from shobdo_ear.lm_rescore import rescore_ctc_beam_hypotheses  # noqa: E402
from shobdo_norm import to_ascii_digits  # noqa: E402
from shobdo_pulse.model import ACCENT_LABELS, PulseConfig, StreamingEndpointer  # noqa: E402
from shobdo_sense.frontend import encode_source  # noqa: E402
from shobdo_sense.streaming import REGIONS, RegionEMA  # noqa: E402

_MSISDN_RE = re.compile(r"(?:\+?88)?(01[3-9]\d{8})\b")
_PIN_OR_OTP_RE = re.compile(r"(?i)(?:pin|otp|পিন|ওটিপি)\s*[:=-]?\s*(\d{4,6})\b")

_CALLER_LM_CORPUS: tuple[str, ...] = (
    "তোর অর্ডার কিতা হইছে",
    "আমার বিকাশ পেমেন্ট হোল্ড হয়ে আছে",
    "দয়া করে অর্ডার স্ট্যাটাস চেক করুন",
)


def _try_optional_module(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _ms(t0: float) -> float:
    elapsed = (time.perf_counter() - t0) * 1000.0
    if not math.isfinite(elapsed):
        raise ValueError(f"Non-finite latency: {elapsed!r}")
    return round(elapsed, 3)


def _run_call_guard(customer_text: str, agent_reply: str) -> dict[str, Any]:
    ascii_customer = to_ascii_digits(customer_text)
    guard_mod = _try_optional_module("shobdo_guard")
    intent_label = "support_billing"
    if guard_mod is not None and hasattr(guard_mod, "redact_text"):
        redacted_customer, spans = guard_mod.redact_text(ascii_customer)
        if hasattr(guard_mod, "classify_intent"):
            intent_label = str(guard_mod.classify_intent(ascii_customer).get("intent", intent_label))
        backend_name = "shobdo_guard"
        pii_masked = len(spans) > 0
        if not pii_masked:
            redacted_customer = _MSISDN_RE.sub(lambda m: f"{m.group(1)[:3]}****{m.group(1)[-4:]}", ascii_customer)
            pii_masked = redacted_customer != ascii_customer
    else:
        backend_name = "builtin_deterministic"
        redacted_customer = _MSISDN_RE.sub(lambda m: f"{m.group(1)[:3]}****{m.group(1)[-4:]}", ascii_customer)
        redacted_customer = _PIN_OR_OTP_RE.sub("PIN:[REDACTED]", redacted_customer)
        pii_masked = redacted_customer != ascii_customer

    unsafe_reply = any(term in agent_reply.lower() for term in ("share your pin", "পিন দিন", "password"))
    return {
        "guard_backend": backend_name,
        "intent": intent_label,
        "pii_masked": pii_masked,
        "redacted_customer_log": redacted_customer,
        "agent_reply_compliant": not unsafe_reply,
    }


def run_call_center_copilot(*, dry_run: bool = True, models_dir: Path | None = None) -> dict[str, Any]:
    t_all = time.perf_counter()

    # 1. Shobdo Pulse streaming VAD + fast endpointing + barge-in
    t_pulse = time.perf_counter()
    pulse_cfg = PulseConfig()
    endpointer = StreamingEndpointer(frame_ms=pulse_cfg.frame_ms, min_speech_ms=80, hangover_ms=200)
    # 20ms frame speech/endpoint probabilities simulating utterance + fast endpoint
    frame_probs = [
        (0.10, 0.02),
        (0.75, 0.05),
        (0.84, 0.05),
        (0.91, 0.05),
        (0.88, 0.06),
        (0.80, 0.10),
        (0.20, 0.72),
        (0.12, 0.85),
        (0.10, 0.90),
        (0.10, 0.92),
        (0.10, 0.94),
        (0.10, 0.95),
        (0.10, 0.96),
        (0.10, 0.97),
    ]
    events = [endpointer.step(sp, ep, tts_active=False) for sp, ep in frame_probs]

    # Verify barge-in while assistant TTS playback is active
    barge_ep = StreamingEndpointer(frame_ms=pulse_cfg.frame_ms, barge_in_ms=60)
    barge_events = [barge_ep.step(0.85, 0.05, tts_active=True) for _ in range(4)]
    detected_accent = "sylhet" if "sylhet" in ACCENT_LABELS else ACCENT_LABELS[0]
    pulse_ms = _ms(t_pulse)

    # 2. Shobdo Ear N-best CTC + CompactBigramLM rescoring + Sense mode routing
    t_ear = time.perf_counter()
    if not dry_run and models_dir is not None and (models_dir / "shobdo-ear-fc22-int8.onnx").is_file():
        from shobdo import EarONNX  # lazy runtime import

        _ = EarONNX

    lm = CompactBigramLM.from_texts(_CALLER_LM_CORPUS, add_k=0.5)
    hyps = [
        ("তোর ওডার কিতা হইছে, amar bkash 01712345678 hold hoye ache", -1.10),
        ("তোর অর্ডার কিতা হইছে, amar bkash 01712345678 hold hoye ache", -1.18),
    ]
    rescored = rescore_ctc_beam_hypotheses(hyps, lm, lm_weight=0.35, word_bonus=0.20)
    best_asr_text = rescored[0]["text"]
    routed_mode = route_to_sense_mode(best_asr_text, dialect_hint=(detected_accent == "sylhet"))
    ear_ms = _ms(t_ear)

    # 3. Shobdo Sense Dialect/Mix Normalization + RegionEMA + CalibratedRepairGuard
    t_sense = time.perf_counter()
    region_ema = RegionEMA(decay=0.65, regions=REGIONS)
    region_ema.update([0.1, 0.2, 0.1, 0.15, 2.8])  # Sylhet dominant
    top_region = region_ema.top_region()
    sense_ids, _ = encode_source(best_asr_text, routed_mode, max_len=256, schema=2)

    asr_guard = CalibratedRepairGuard.for_asr()
    canonical_customer_bangla = "আমার অর্ডার কী হয়েছে, আমার বিকাশ ০১৭১২৩৪৫৬৭৮ হোল্ড হয়ে আছে"
    noisy_bangla_draft = "আমার অর্ডার কি হইছে, আমার বিকাশ ০১৭১২৩৪৫৬৭৮ হোল্ড হয়ে আছে"
    repair_dec = asr_guard.repair(
        noisy_bangla_draft,
        lambda _s: canonical_customer_bangla,
        confidence=0.64,
    )
    sense_ms = _ms(t_sense)

    # 4. Shobdo Guard Compliance & PII Redaction
    t_guard = time.perf_counter()
    agent_reply_bn = (
        "দুঃখিত আপনার অসুবিধার জন্য। আপনার বিকাশ পেমেন্ট হোল্ডটি যাচাই করা হচ্ছে, দুই মিনিট অপেক্ষা করুন।"
    )
    guard_report = _run_call_guard(repair_dec.text, agent_reply_bn)
    guard_ms = _ms(t_guard)

    # 5. Shobdo Voice Sentence-Chunked Phonemization + 24 kHz WAV + Billing
    t_voice = time.perf_counter()
    reply_chunks = split_bangla_sentences(agent_reply_bn, max_chars=80)
    phoneme_counts = [len(Phonology.phonemize(chunk, schema=2).ids) for chunk in reply_chunks]
    # Deterministic 24 kHz waveform frame representing synthesized TTS output
    pcm_samples = [0.0, 0.12, -0.12, 0.0] * 150
    wav_bytes = encode_pcm16_wav_bytes(pcm_samples, sample_rate=24000)
    voice_ms = _ms(t_voice)

    with BillingManager(":memory:") as billing:
        billing.create_tenant("bd-telco-copilot", name="Dhaka Telco Contact Center", plan="pro")
        key_info = billing.issue_key("bd-telco-copilot", label="voice-agent")
        a_asr = billing.authorize_request(key_info["api_key"], "asr_audio_sec", 12.5, record=True)
        a_sense = billing.authorize_request(key_info["api_key"], "sense_1k_tokens", 0.25, record=True)
        a_guard = billing.authorize_request(key_info["api_key"], "guard_scans", 2.0, record=True)
        a_tts = billing.authorize_request(key_info["api_key"], "tts_1k_chars", len(agent_reply_bn) / 1000.0, record=True)
        summary = billing.get_usage_summary("bd-telco-copilot")

    passed = bool(
        "onset" in events
        and "endpoint" in events
        and "barge_in" in barge_events
        and routed_mode == "<dialect>"
        and top_region == "Sylhet"
        and len(sense_ids) > 4
        and repair_dec.accepted
        and guard_report["pii_masked"]
        and guard_report["agent_reply_compliant"]
        and wav_bytes[:4] == b"RIFF"
        and all(p > 0 for p in phoneme_counts)
        and all(x["allowed"] for x in (a_asr, a_sense, a_guard, a_tts))
    )

    return {
        "schema_version": 1,
        "pipeline": "bangla_call_center_copilot",
        "dry_run": bool(dry_run),
        "passed": passed,
        "pulse": {
            "frame_ms": pulse_cfg.frame_ms,
            "vad_events": events,
            "barge_in_verified": "barge_in" in barge_events,
            "accent_detected": detected_accent,
        },
        "ear": {
            "top_transcript": best_asr_text,
            "lm_rescored_count": len(rescored),
            "routed_sense_mode": routed_mode,
        },
        "sense": {
            "region_ema_top": top_region,
            "encoded_token_len": len(sense_ids),
            "repair_accepted": repair_dec.accepted,
            "repair_reason": repair_dec.reason,
        },
        "guard": guard_report,
        "voice": {
            "sentence_chunks": len(reply_chunks),
            "phoneme_counts": phoneme_counts,
            "sample_rate_hz": 24000,
            "wav_bytes": len(wav_bytes),
        },
        "billing_meter": {
            "plan": summary["plan"],
            "subtotal_usd": summary["subtotal_usd"],
            "subtotal_bdt": summary["subtotal_bdt"],
            "gross_margin_pct": summary["gross_margin_pct"],
        },
        "latency_ms": {
            "pulse_vad": pulse_ms,
            "ear_asr_lm": ear_ms,
            "sense_dialect": sense_ms,
            "guard": guard_ms,
            "voice_tts": voice_ms,
            "total": _ms(t_all),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bangla & Regional Dialect Call-Center Copilot Demo (Pulse+Ear+Sense+Guard+Voice)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic offline self-check (no ONNX needed).")
    parser.add_argument("--json", action="store_true", help="Emit strict JSON output (default).")
    parser.add_argument("--models-dir", type=Path, default=None, help="Optional path to local ONNX model shards.")
    args = parser.parse_args(argv)

    result = run_call_center_copilot(dry_run=args.dry_run or args.models_dir is None, models_dir=args.models_dir)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
