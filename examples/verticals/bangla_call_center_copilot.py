#!/usr/bin/env python3
# Copyright 2026 Muhib Karim and Shobdo Contributors
# Licensed under the Apache License, Version 2.0
"""Vertical Demo 2: Bangla & Regional Dialect Call-Center Copilot (Pulse+Ear+Sense+Guard+Voice)."""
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
_PIN_RE = re.compile(r"(?i)(?:pin|otp|পিন|ওটিপি)\s*[:=-]?\s*(\d{4,6})\b")
_CORPUS = ("তোর অর্ডার কিতা হইছে", "আমার বিকাশ পেমেন্ট হোল্ড হয়ে আছে", "দয়া করে অর্ডার স্ট্যাটাস চেক করুন")


def _try_mod(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def _ms(t0: float) -> float:
    e = (time.perf_counter() - t0) * 1000.0
    if not math.isfinite(e):
        raise ValueError(f"Non-finite latency: {e!r}")
    return round(e, 3)


def _run_call_guard(customer_text: str, agent_reply: str) -> dict[str, Any]:
    ac, gm, intent = to_ascii_digits(customer_text), _try_mod("shobdo_guard"), "support_billing"
    mask_ms = lambda s: _MSISDN_RE.sub(lambda m: f"{m.group(1)[:3]}****{m.group(1)[-4:]}", s)
    if gm is not None and hasattr(gm, "redact_text"):
        red, spans = gm.redact_text(ac)
        if hasattr(gm, "classify_intent"):
            intent = str(gm.classify_intent(ac).get("intent", intent))
        bk, masked = "shobdo_guard", len(spans) > 0
        if not masked:
            red = mask_ms(ac); masked = red != ac
    else:
        bk, red = "builtin_deterministic", _PIN_RE.sub("PIN:[REDACTED]", mask_ms(ac)); masked = red != ac
    return {"guard_backend": bk, "intent": intent, "pii_masked": masked, "redacted_customer_log": red, "agent_reply_compliant": not any(t in agent_reply.lower() for t in ("share your pin", "পিন দিন", "password"))}


def run_call_center_copilot(*, dry_run: bool = True, models_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    t_p = time.perf_counter()
    pcfg = PulseConfig()
    ep = StreamingEndpointer(frame_ms=pcfg.frame_ms, min_speech_ms=80, hangover_ms=200)
    events = [ep.step(sp, ep_p, tts_active=False) for sp, ep_p in ((0.10, 0.02), (0.75, 0.05), (0.84, 0.05), (0.91, 0.05), (0.88, 0.06), (0.80, 0.10), (0.20, 0.72), (0.12, 0.85), (0.10, 0.90), (0.10, 0.92), (0.10, 0.94), (0.10, 0.95), (0.10, 0.96), (0.10, 0.97))]
    barge_ep = StreamingEndpointer(frame_ms=pcfg.frame_ms, barge_in_ms=60)
    barge = [barge_ep.step(0.85, 0.05, tts_active=True) for _ in range(4)]
    acc = "sylhet" if "sylhet" in ACCENT_LABELS else ACCENT_LABELS[0]
    p_ms = _ms(t_p)

    t_e = time.perf_counter()
    if not dry_run and models_dir is not None and (models_dir / "shobdo-ear-fc22-int8.onnx").is_file():
        from shobdo import EarONNX; _ = EarONNX
    lm = CompactBigramLM.from_texts(_CORPUS, add_k=0.5)
    resc = rescore_ctc_beam_hypotheses([("তোর ওডার কিতা হইছে, amar bkash 01712345678 hold hoye ache", -1.10), ("তোর অর্ডার কিতা হইছে, amar bkash 01712345678 hold hoye ache", -1.18)], lm, lm_weight=0.35, word_bonus=0.20)
    best_tx = resc[0]["text"]
    routed = route_to_sense_mode(best_tx, dialect_hint=(acc == "sylhet"))
    e_ms = _ms(t_e)

    t_s = time.perf_counter()
    ema = RegionEMA(decay=0.65, regions=REGIONS); ema.update([0.1, 0.2, 0.1, 0.15, 2.8]); top_reg = ema.top_region()
    s_ids, _ = encode_source(best_tx, routed, max_len=256, schema=2)
    rdec = CalibratedRepairGuard.for_asr().repair("আমার অর্ডার কি হইছে, আমার বিকাশ ০১৭১২৩৪৫৬৭৮ হোল্ড হয়ে আছে", lambda _: "আমার অর্ডার কী হয়েছে, আমার বিকাশ ০১৭১২৩৪৫৬৭৮ হোল্ড হয়ে আছে", confidence=0.64)
    s_ms = _ms(t_s)

    t_g = time.perf_counter()
    reply_bn = "দুঃখিত আপনার অসুবিধার জন্য। আপনার বিকাশ পেমেন্ট হোল্ডটি যাচাই করা হচ্ছে, দুই মিনিট অপেক্ষা করুন।"
    grd = _run_call_guard(rdec.text, reply_bn); g_ms = _ms(t_g)

    t_v = time.perf_counter()
    chunks = split_bangla_sentences(reply_bn, max_chars=80)
    p_cnts = [len(Phonology.phonemize(c, schema=2).ids) for c in chunks]
    wav = encode_pcm16_wav_bytes([0.0, 0.12, -0.12, 0.0] * 150, sample_rate=24000)
    v_ms = _ms(t_v)

    with BillingManager(":memory:") as bm:
        bm.create_tenant("bd-telco-copilot", name="Dhaka Telco Contact Center", plan="pro")
        k = bm.issue_key("bd-telco-copilot", label="voice-agent")["api_key"]
        auths = [bm.authorize_request(k, m, q, record=True) for m, q in (("asr_audio_sec", 12.5), ("sense_1k_tokens", 0.25), ("guard_scans", 2.0), ("tts_1k_chars", len(reply_bn) / 1000.0))]
        summary = bm.get_usage_summary("bd-telco-copilot")

    ok = bool("onset" in events and "endpoint" in events and "barge_in" in barge and routed == "<dialect>" and top_reg == "Sylhet" and len(s_ids) > 4 and rdec.accepted and grd["pii_masked"] and grd["agent_reply_compliant"] and wav[:4] == b"RIFF" and all(p > 0 for p in p_cnts) and all(a["allowed"] for a in auths))
    return {
        "schema_version": 1, "pipeline": "bangla_call_center_copilot", "dry_run": bool(dry_run), "passed": ok,
        "pulse": {"frame_ms": pcfg.frame_ms, "vad_events": events, "barge_in_verified": "barge_in" in barge, "accent_detected": acc},
        "ear": {"top_transcript": best_tx, "lm_rescored_count": len(resc), "routed_sense_mode": routed},
        "sense": {"region_ema_top": top_reg, "encoded_token_len": len(s_ids), "repair_accepted": rdec.accepted, "repair_reason": rdec.reason},
        "guard": grd, "voice": {"sentence_chunks": len(chunks), "phoneme_counts": p_cnts, "sample_rate_hz": 24000, "wav_bytes": len(wav)},
        "billing_meter": {"plan": summary["plan"], "subtotal_usd": summary["subtotal_usd"], "subtotal_bdt": summary["subtotal_bdt"], "gross_margin_pct": summary["gross_margin_pct"]},
        "latency_ms": {"pulse_vad": p_ms, "ear_asr_lm": e_ms, "sense_dialect": s_ms, "guard": g_ms, "voice_tts": v_ms, "total": _ms(t0)},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Bangla & Regional Dialect Call-Center Copilot Demo (Pulse+Ear+Sense+Guard+Voice).")
    p.add_argument("--dry-run", action="store_true"); p.add_argument("--json", action="store_true"); p.add_argument("--models-dir", type=Path, default=None)
    args = p.parse_args(argv)
    res = run_call_center_copilot(dry_run=args.dry_run or args.models_dir is None, models_dir=args.models_dir)
    print(json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
