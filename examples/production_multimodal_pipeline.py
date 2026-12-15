#!/usr/bin/env python3
"""Flagship 4-modality offline Bangla production pipeline for Shobdo v1.0.

Demonstrates the complete local CPU edge stack end-to-end across all four stages:
  1. 10-stage shobdo_norm.normalize_text + Bengali Phonology v2.0 derivation trace
  2. Read v2.1 Bangla OCR -> CalibratedRepairGuard.for_ocr() -> Sense v2.0 <fix>
  3. Sense v2.0 5-dialect / 10-mode translation -> Voice v2.0 24 kHz Safe-INT8 WAV
  4. Ear v1.3 16 kHz streaming ASR (+ 259 KB shobdo-ear-lm-v1.json N-best rescoring)
     -> CalibratedRepairGuard.for_asr()

Use `--dry-run` for zero-dependency verification (pure Python stdlib, <200 ms) or
`--models-dir web/models` for live local ONNX Runtime execution.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import (  # noqa: E402
    CompactBigramLM,
    EarONNX,
    ModifiedKneserNeyLM,
    Phonology,
    ReadONNX,
    SenseONNX,
    ShobdoPipeline,
    VoiceONNX,
    __version__,
    load_ear_lm,
    resolve_ear_lm_path,
    write_pcm16_wav,
)
from shobdo.ear import DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS  # noqa: E402
from shobdo.pipeline import CalibratedRepairGuard  # noqa: E402
from shobdo_ear import route_to_sense_mode  # noqa: E402
from shobdo_ear.lm_rescore import rescore_ctc_beam_hypotheses  # noqa: E402
from shobdo_norm import NormOptions, normalize_text  # noqa: E402
from shobdo_read.postprocess import sort_reading_order, validate_image_limits  # noqa: E402
from shobdo_sense.frontend import MODES_V2, encode_source  # noqa: E402
from shobdo_sense.streaming import REGIONS, RegionEMA  # noqa: E402
from shobdo_voice.ssml import parse_ssml  # noqa: E402
from shobdo_voice.text import validate_schema_ids  # noqa: E402

DEFAULT_NORM_TEXT = (
    "ডা. করিম ১৬ই ডিসেম্বর ১৯৭১ সালে ৳১,২৫,০০০.৫০ এবং ৩২°C তাপমাত্রায় বিজ্ঞান নিয়ে কথা বললেন।"
)
DEFAULT_DIALECT_TEXT = "তোর নাম কিতা?"

_VOICE_CANDIDATES: tuple[str, ...] = (
    "shobdo-voice-v2-lite-int8.onnx",
    "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-voice-lite-v0.1.onnx",
    "shobdo-voice-v0.1.onnx",
)

_DIALECT_PROBES: dict[str, str] = {
    "Barishal": "মুই আইজ বাজারে যামু।",
    "Chittagong": "আঁই ভাত হাইয়ুম।",
    "Mymensingh": "তুমি কই যাইতাছো?",
    "Noakhali": "আঁই বাইত যাইতাম।",
    "Sylhet": "তোর নাম কিতা?",
}

_MODE_PROBES: dict[str, str] = {
    "<bn>": "ami banglay gan gai",
    "<mix>": "kal amar office e meeting ache",
    "<dialect>": "তোর নাম কিতা?",
    "<fix>": "আমি আজ সকালে বারি যাব।",
    "<roman>": "আমি বাংলায় গান গাই।",
    "<norm>": "ডা. করিম সকাল ১০:৩০ AM এ এলেন।",
    "<g2p>": "বিজ্ঞান ও স্বাধীন বাংলাদেশ",
    "<en>": "আমি বাংলায় গান গাই।",
    "<register>": "তুই কালকে আয়।",
    "<punct>": "আমি বাংলায় গান গাই তুমি কেমন আছ",
}

_ROUTING_PROBES: tuple[tuple[str, bool, str], ...] = (
    ("আমি বাংলায় গান গাই", False, "<fix>"),
    ("ami kal office e jabo", False, "<bn>"),
    ("আমার office-এ আজকে meeting আছে", False, "<mix>"),
    ("তোর নাম কিতা?", True, "<dialect>"),
)

_FALLBACK_LM_CORPUS: tuple[str, ...] = (
    "আমি বাংলায় গান গাই",
    "আমি বাংলার গান গাই",
    "বাংলাদেশ একটি সুন্দর দেশ",
    "আজ আকাশ অনেক পরিষ্কার",
    "বিজ্ঞান ও প্রযুক্তির উন্নতি",
)


def _ms(t0: float) -> float:
    val = (time.perf_counter() - t0) * 1000.0
    if not math.isfinite(val):
        raise ValueError(f"Non-finite elapsed latency: {val!r}")
    return round(val, 3)


def _resolve_voice_onnx(models_dir: Path) -> Path:
    for name in _VOICE_CANDIDATES:
        cand = models_dir / name
        if cand.is_file() and cand.with_suffix(".json").is_file():
            return cand
    expected = ", ".join(_VOICE_CANDIDATES)
    raise FileNotFoundError(
        f"No Shobdo Voice ONNX + JSON sidecar found in {models_dir} (checked: {expected})"
    )


def _load_ear_lm(
    models_dir: Path,
    lm_path: Path | None,
    *,
    allow_fallback: bool,
) -> tuple[CompactBigramLM | ModifiedKneserNeyLM, str, float, str | None]:
    try:
        resolved = resolve_ear_lm_path(lm_path, models_dir=models_dir)
        lm = load_ear_lm(resolved)
        size_kb = round(resolved.stat().st_size / 1024.0, 2)
        return lm, "artifact", size_kb, str(resolved)
    except FileNotFoundError:
        if not allow_fallback:
            raise
        lm = CompactBigramLM.from_texts(_FALLBACK_LM_CORPUS)
        size_kb = round(len(lm.to_json_bytes()) / 1024.0, 2)
        return lm, "inline_fallback", size_kb, None


class _DryRunRead:
    def __init__(self, lines: list[dict[str, Any]]) -> None:
        self._lines = lines

    def read_image(self, payload: Any) -> list[dict[str, Any]]:
        if not payload:
            raise ValueError("Dry-run Read requires non-empty image payload")
        return sort_reading_order(self._lines)


class _DryRunSenseFix:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, text: str, mode: str = "<fix>", **kwargs: Any) -> str:
        self.calls += 1
        if mode == "<dialect>":
            return "তোমার নাম কী?"
        if mode == "<mix>":
            return "আমার office-এ আজকে meeting আছে।"
        if mode == "<bn>":
            return "আমি বাংলায় গান গাই।"
        if text.startswith("\u09bf"):
            return text[1:]
        if not text.endswith(("।", "?", "!")):
            return f"{text}।"
        return text


class _DryRunVoice:
    def __init__(self) -> None:
        self.last_phoneme_count = 0

    def speak(self, text: str, voice: str = "bd_female", speed: float = 1.0, **kwargs: Any) -> tuple[list[float], int]:
        ph = Phonology.phonemize(text, mode="phonological", rules="v2", schema=2, normalize=True)
        validate_schema_ids(ph.ids, expected_schema=2)
        self.last_phoneme_count = len(ph.ids)
        # 20 ms deterministic 24 kHz frame buffer (zero numpy/onnxruntime deps)
        return [0.0] * 480, 24000


class _DryRunEar:
    def __init__(self, transcript: str, confidence: float = 0.74) -> None:
        self.transcript = transcript
        self.last_confidence = confidence

    def transcribe(self, pcm: Any, sample_rate: int = 16000) -> str:
        if not pcm or sample_rate <= 0:
            raise ValueError("Dry-run Ear requires non-empty PCM input and positive sample_rate")
        return self.transcript


def _run_stage_1_norm_phonology(text: str) -> dict[str, Any]:
    """Stage 1: 10-stage shobdo_norm.normalize_text + Phonology v2.0 trace."""
    t0 = time.perf_counter()
    norm_trace: list[dict[str, Any]] = []
    normalized = normalize_text(text, opts=NormOptions(), trace=norm_trace)
    ph = Phonology.phonemize(normalized, mode="phonological", rules="v2", schema=2, normalize=False)
    validate_schema_ids(ph.ids, expected_schema=2)
    ph_trace = Phonology.trace(normalized, rules="v2", schema=2, normalize=False)
    changed_words = [w for w in ph_trace["words"] if w["changed"]]
    rule_events = sum(len(w["rules"]) for w in ph_trace["words"])
    latency_ms = _ms(t0)

    passed = bool(normalized) and len(ph.ids) > 2 and len(ph_trace["words"]) > 0
    return {
        "stage": 1,
        "id": "norm_phonology_v2",
        "name": "10-stage shobdo_norm + Phonology v2.0",
        "status": "ok" if passed else "error",
        "passed": passed,
        "latency_ms": latency_ms,
        "input_text": text,
        "normalized_text": normalized,
        "norm_rewrites": len(norm_trace),
        "norm_stages_triggered": sorted({str(item["stage"]) for item in norm_trace}),
        "phoneme_schema": 2,
        "phoneme_token_count": len(ph.ids),
        "word_count": len(ph_trace["words"]),
        "phonology_changed_words": len(changed_words),
        "phonology_rule_events": rule_events,
        "sample_rules": [
            {
                "word": w["word"],
                "naive": " ".join(w["naive"]),
                "phonological": " ".join(w["phonological"]),
                "rules": [r.get("detail", r.get("rule", "")) for r in w["rules"]],
            }
            for w in changed_words[:4]
        ],
    }


def _run_stage_2_read_ocr(
    args: argparse.Namespace,
    *,
    dry_run: bool,
    read_engine: Any = None,
    sense_engine: Any = None,
    voice_engine: Any = None,
) -> dict[str, Any]:
    """Stage 2: Read v2.1 Bangla OCR -> CalibratedRepairGuard.for_ocr() -> Sense v2.0 <fix>."""
    t0 = time.perf_counter()
    ocr_guard = CalibratedRepairGuard.for_ocr(
        conf_threshold=args.ocr_conf_threshold,
        max_edit_ratio=args.ocr_max_edit_ratio,
    )

    cap_rejected = False
    try:
        validate_image_limits(5000, 4000, 1_000_000)
    except ValueError:
        cap_rejected = True

    loop_probe = ocr_guard.evaluate_rewrite(
        "বাংলা সাহিত্য পাঠ।",
        "বাংলা সাহিত্য সাহিত্য সাহিত্য সাহিত্য পাঠ।",
        confidence=0.72,
    )
    loop_rejected = (not loop_probe.accepted) and loop_probe.reason == "degenerate_repetition"

    if not dry_run and args.image is not None:
        if not args.image.is_file():
            raise FileNotFoundError(f"Input OCR image not found: {args.image}")
        raw_bytes = args.image.read_bytes()
        pipe = ShobdoPipeline(
            voice=voice_engine,
            sense=sense_engine,
            read=read_engine,
            repair_guard=ocr_guard,
        )
        res = pipe.image_to_speech(
            raw_bytes,
            sense_mode="<fix>",
            conf_threshold=args.ocr_conf_threshold,
            voice=args.voice,
            speed=args.speed,
        )
        decisions = res.get("repair_decisions", [])
        latency_ms = _ms(t0)
        passed = cap_rejected and loop_rejected and isinstance(res.get("lines"), list)
        return {
            "stage": 2,
            "id": "read_v21_ocr_guard",
            "name": "Read v2.1 OCR -> CalibratedRepairGuard.for_ocr -> Sense <fix>",
            "status": "ok" if passed else "error",
            "passed": passed,
            "latency_ms": latency_ms,
            "execution_mode": "live_image",
            "image": str(args.image),
            "lines_detected": len(res["lines"]),
            "raw_text": res["raw_text"],
            "repaired_text": res["text"],
            "guard_config": {
                "conf_threshold": ocr_guard.conf_threshold,
                "max_edit_ratio": ocr_guard.max_edit_ratio,
            },
            "security_16mp_cap_verified": cap_rejected,
            "loop_attack_rejected": loop_rejected,
            "repair_decisions": decisions,
        }

    # Dry-run or live mode without --image: exercise full sorted multi-line OCR + guard + Sense <fix>
    ocr_lines = [
        {"text": "\u09bfবাংলা পাঠ্য।", "conf": 0.78, "box": [12, 76, 320, 108]},
        {"text": "বাংলা ডিজিটাল বই।", "conf": 0.97, "box": [12, 20, 310, 52]},
    ]
    sense_for_ocr = _DryRunSenseFix() if dry_run else sense_engine
    voice_for_ocr = _DryRunVoice() if dry_run else voice_engine
    pipe = ShobdoPipeline(
        voice=voice_for_ocr,
        sense=sense_for_ocr,
        read=_DryRunRead(ocr_lines),
        repair_guard=ocr_guard,
    )
    res = pipe.image_to_speech(
        b"shobdo-ocr-probe",
        sense_mode="<fix>",
        conf_threshold=args.ocr_conf_threshold,
        voice=args.voice,
        speed=args.speed,
    )
    decisions = res.get("repair_decisions", [])
    bypass_ok = len(decisions) >= 1 and bool(decisions[0]["bypassed"])
    repair_ok = len(decisions) >= 2 and (not bool(decisions[1]["bypassed"]))
    if dry_run:
        repair_ok = repair_ok and bool(decisions[1]["accepted"]) and decisions[1]["text"] == "বাংলা পাঠ্য।"

    latency_ms = _ms(t0)
    passed = cap_rejected and loop_rejected and bypass_ok and repair_ok
    return {
        "stage": 2,
        "id": "read_v21_ocr_guard",
        "name": "Read v2.1 OCR -> RepairGuard -> Sense <fix>",
        "status": "ok" if passed else "error",
        "passed": passed,
        "latency_ms": latency_ms,
        "execution_mode": "dry_run_probe" if dry_run else "live_sense_guard_probe",
        "lines_detected": len(res["lines"]),
        "raw_text": res["raw_text"],
        "repaired_text": res["text"],
        "guard_config": {
            "conf_threshold": ocr_guard.conf_threshold,
            "max_edit_ratio": ocr_guard.max_edit_ratio,
        },
        "security_16mp_cap_verified": cap_rejected,
        "high_conf_bypass_verified": bypass_ok,
        "low_conf_nfc_repair_verified": repair_ok,
        "loop_attack_rejected": loop_rejected,
        "loop_probe_decision": asdict(loop_probe),
        "repair_decisions": decisions,
    }


def _run_stage_3_sense_voice(
    args: argparse.Namespace,
    *,
    dry_run: bool,
    sense_engine: Any = None,
    voice_engine: Any = None,
) -> tuple[dict[str, Any], list[float] | Any, int, Path | None]:
    """Stage 3: Sense v2.0 5-dialect / 10-mode translation -> Voice v2.0 24 kHz Safe-INT8 WAV."""
    t0 = time.perf_counter()

    # Encode all 10 Sense v2.0 modes and all 5 regional dialects via real 20-D articulatory frontend
    mode_token_lengths: dict[str, int] = {}
    for mode in MODES_V2:
        ids, feats = encode_source(_MODE_PROBES[mode], mode, max_len=384, schema=2)
        if len(ids) != len(feats) or len(ids) < 3:
            raise RuntimeError(f"Sense v2 frontend encoding invariant failed for mode {mode}")
        mode_token_lengths[mode] = len(ids)

    dialect_token_lengths: dict[str, int] = {}
    for region in REGIONS:
        ids, _ = encode_source(_DIALECT_PROBES[region], "<dialect>", max_len=384, schema=2)
        dialect_token_lengths[region] = len(ids)

    ema = RegionEMA(decay=0.65, regions=REGIONS)
    ema.update([0.1, 0.2, 0.1, 0.2, 2.4])
    ema.update([0.05, 0.15, 0.1, 0.1, 2.8])
    dominant_region = ema.top_region()

    if dry_run:
        sense_stub = _DryRunSenseFix()
        voice_stub = _DryRunVoice()
        translated = sense_stub.run(args.dialect_text, mode=args.sense_mode)
        ssml_segs = parse_ssml(f'<prosody rate="1.0">{translated}</prosody><break time="120ms"/>')
        pcm, sr = voice_stub.speak(translated, voice=args.voice, speed=args.speed)
        wav_written: Path | None = None
        if args.output_wav is not None:
            wav_written = write_pcm16_wav(args.output_wav, pcm, sr)
        phoneme_count = voice_stub.last_phoneme_count
        voice_model_label = "dry-run-phonology-v2-schema2"
    else:
        translated = sense_engine.run(args.dialect_text, mode=args.sense_mode, beam_size=args.sense_beam_size)
        ssml_segs = parse_ssml(f'<prosody rate="1.0">{translated}</prosody><break time="120ms"/>')
        pcm, sr = voice_engine.speak(translated, voice=args.voice, speed=args.speed)
        out_target = args.output_wav if args.output_wav is not None else Path("production_pipeline_out.wav")
        wav_written = write_pcm16_wav(out_target, pcm, sr)
        ph = Phonology.phonemize(translated, mode="phonological", rules="v2", schema=2, normalize=True)
        phoneme_count = len(ph.ids)
        voice_model_label = voice_engine.model_path.name

    audio_samples = len(pcm)
    duration_s = round(audio_samples / float(max(sr, 1)), 4)
    latency_ms = _ms(t0)
    passed = (
        len(mode_token_lengths) == 10
        and len(dialect_token_lengths) == 5
        and dominant_region == "Sylhet"
        and bool(translated)
        and len(ssml_segs) == 2
        and sr == 24000
        and audio_samples > 0
    )
    stage_report = {
        "stage": 3,
        "id": "sense_v2_voice_v2",
        "name": "Sense v2.0 (5-dialect/10-mode) -> Voice v2.0",
        "status": "ok" if passed else "error",
        "passed": passed,
        "latency_ms": latency_ms,
        "sense_mode": args.sense_mode,
        "modes_verified": len(mode_token_lengths),
        "dialects_verified": len(dialect_token_lengths),
        "dialect_regions": list(REGIONS),
        "region_ema_top": dominant_region,
        "input_text": args.dialect_text,
        "translated_text": translated,
        "ssml_segments": len(ssml_segs),
        "voice_model": voice_model_label,
        "voice_id": args.voice,
        "phoneme_token_count": phoneme_count,
        "sample_rate": sr,
        "audio_samples": audio_samples,
        "audio_duration_s": duration_s,
        "output_wav": str(wav_written) if wav_written is not None else None,
    }
    return stage_report, pcm, sr, wav_written


def _run_stage_4_ear_asr(
    args: argparse.Namespace,
    *,
    dry_run: bool,
    synthesized_wav: Path | None = None,
    ear_engine: Any = None,
    sense_engine: Any = None,
) -> dict[str, Any]:
    """Stage 4: Ear v1.3 16 kHz streaming ASR (+ 259 KB LM rescoring) -> CalibratedRepairGuard.for_asr()."""
    t0 = time.perf_counter()
    asr_guard = CalibratedRepairGuard.for_asr(
        conf_threshold=args.asr_conf_threshold,
        max_edit_ratio=args.asr_max_edit_ratio,
    )

    routing_checks = [
        {
            "text": txt,
            "dialect_hint": hint,
            "expected": exp,
            "actual": route_to_sense_mode(txt, dialect_hint=hint),
        }
        for txt, hint, exp in _ROUTING_PROBES
    ]
    routing_ok = all(item["actual"] == item["expected"] for item in routing_checks)

    script_attack = asr_guard.evaluate_rewrite(
        "বাংলাদেশ সুন্দর",
        "Bangladesh sundor",
        confidence=0.74,
    )
    script_attack_rejected = (not script_attack.accepted) and script_attack.reason == "spurious_script_switch"

    lm_info: dict[str, Any] = {
        "enabled": bool(args.nbest_lm),
        "source": "disabled",
        "path": None,
        "size_kb": 0.0,
        "vocab_size": 0,
        "bigram_count": 0,
        "lm_weight": args.lm_weight,
        "word_bonus": args.word_bonus,
    }

    if dry_run:
        lm_obj: CompactBigramLM | ModifiedKneserNeyLM | None = None
        if args.nbest_lm:
            lm_obj, lm_source, lm_size_kb, lm_resolved = _load_ear_lm(
                args.models_dir,
                args.lm_path,
                allow_fallback=True,
            )
            lm_info.update(
                {
                    "source": lm_source,
                    "path": lm_resolved,
                    "size_kb": lm_size_kb,
                    "vocab_size": lm_obj.vocab_size,
                    "bigram_count": lm_obj.bigram_count,
                }
            )

        nbest_candidates = [
            ("বাংলাদেস একটি সুন্দর দেশ", -4.10),
            ("বাংলাদেশ একটি সুন্দর দেশ", -4.35),
            ("বাংলাদেস একট সুন্দর দেস", -4.70),
        ]
        rescored = rescore_ctc_beam_hypotheses(
            nbest_candidates,
            lm_obj,
            lm_weight=args.lm_weight if lm_obj is not None else 0.0,
            word_bonus=args.word_bonus if lm_obj is not None else 0.0,
        )
        top_hyp = rescored[0]["text"] if rescored else "বাংলাদেশ একটি সুন্দর দেশ"
        lm_promoted = bool(lm_obj is not None and top_hyp == "বাংলাদেশ একটি সুন্দর দেশ")

        stub_sense = _DryRunSenseFix()
        stub_voice = _DryRunVoice()
        pipe = ShobdoPipeline(
            voice=stub_voice,
            sense=stub_sense,
            ear=_DryRunEar(top_hyp, confidence=0.74),
            repair_guard=asr_guard,
        )
        s2s = pipe.speech_to_speech(
            [0.0] * 3200,
            sample_rate=16000,
            sense_mode="<fix>",
            voice=args.voice,
            speed=args.speed,
        )
        asr_decision = s2s.get("repair_decision") or {}
        latency_ms = _ms(t0)
        passed = (
            routing_ok
            and script_attack_rejected
            and bool(top_hyp)
            and bool(asr_decision.get("accepted"))
            and (lm_promoted if args.nbest_lm else True)
            and len(rescored) == len(nbest_candidates)
        )
        return {
            "stage": 4,
            "id": "ear_v13_asr_lm_guard",
            "name": "Ear v1.3 ASR (+ N-best LM) -> RepairGuard",
            "status": "ok" if passed else "error",
            "passed": passed,
            "latency_ms": latency_ms,
            "execution_mode": "dry_run_lm_rescore",
            "sample_rate_hz": 16000,
            "lm": lm_info,
            "lm_promoted_rank1": lm_promoted,
            "nbest_top3": rescored[:3],
            "ear_transcript": s2s["ear_text"],
            "repaired_transcript": s2s["sense_text"],
            "guard_config": {
                "conf_threshold": asr_guard.conf_threshold,
                "max_edit_ratio": asr_guard.max_edit_ratio,
            },
            "repair_decision": asr_decision,
            "script_attack_rejected": script_attack_rejected,
            "routing_passed": sum(1 for c in routing_checks if c["actual"] == c["expected"]),
            "routing_total": len(routing_checks),
        }

    # Live ONNX mode: transcribe --audio or Stage 3 synthesized WAV (auto-resampled to 16 kHz)
    audio_source = args.audio if args.audio is not None else synthesized_wav
    if audio_source is None or not audio_source.is_file():
        raise FileNotFoundError(f"Input audio WAV not found for Ear v1.3: {audio_source}")

    details = ear_engine.transcribe(
        audio_source.read_bytes(),
        beam_size=args.ear_beam_size,
        nbest_lm=args.nbest_lm,
        lm_path=args.lm_path,
        lm_weight=args.lm_weight,
        word_bonus=args.word_bonus,
        return_details=True,
    )
    if ear_engine.lm is not None and details.get("lm_path"):
        lp = Path(details["lm_path"])
        lm_info.update(
            {
                "source": "artifact",
                "path": str(lp),
                "size_kb": round(lp.stat().st_size / 1024.0, 2) if lp.is_file() else 0.0,
                "vocab_size": ear_engine.lm.vocab_size,
                "bigram_count": ear_engine.lm.bigram_count,
            }
        )

    raw_transcript = str(details.get("text", ""))
    decision = asr_guard.repair(
        raw_transcript,
        lambda txt: sense_engine.run(txt, mode="<fix>"),
        confidence=None,
    )
    latency_ms = _ms(t0)
    passed = routing_ok and script_attack_rejected and isinstance(details, dict)
    return {
        "stage": 4,
        "id": "ear_v13_asr_lm_guard",
        "name": "Ear v1.3 ASR (+ N-best LM) -> RepairGuard",
        "status": "ok" if passed else "error",
        "passed": passed,
        "latency_ms": latency_ms,
        "execution_mode": "live_onnx",
        "audio_source": str(audio_source),
        "sample_rate_hz": 16000,
        "lm": lm_info,
        "lm_rescored": bool(details.get("lm_rescored", False)),
        "nbest_top3": list(details.get("nbest", []))[:3],
        "ear_transcript": raw_transcript,
        "repaired_transcript": decision.text,
        "guard_config": {
            "conf_threshold": asr_guard.conf_threshold,
            "max_edit_ratio": asr_guard.max_edit_ratio,
        },
        "repair_decision": asdict(decision),
        "script_attack_rejected": script_attack_rejected,
        "routing_passed": sum(1 for c in routing_checks if c["actual"] == c["expected"]),
        "routing_total": len(routing_checks),
    }


def _build_scorecard(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for st in stages:
        sid = st["id"]
        if sid == "norm_phonology_v2":
            summary = (
                f"{st['norm_rewrites']} norm rewrites, "
                f"{st['phoneme_token_count']} schema-v2 tokens, "
                f"{st['phonology_rule_events']} rule events"
            )
        elif sid == "read_v21_ocr_guard":
            summary = (
                f"{st['lines_detected']} lines, "
                f"16MP cap={'OK' if st['security_16mp_cap_verified'] else 'FAIL'}, "
                f"loop guard={'OK' if st['loop_attack_rejected'] else 'FAIL'}"
            )
        elif sid == "sense_v2_voice_v2":
            summary = (
                f"{st['dialects_verified']} dialects / {st['modes_verified']} modes, "
                f"{st['sample_rate']} Hz ({st['audio_samples']} samples)"
            )
        else:
            lm = st.get("lm") or {}
            lm_lbl = f"LM {lm.get('size_kb', 0.0)} KB ({lm.get('source', 'off')})" if lm.get("enabled") else "LM off"
            summary = (
                f"{lm_lbl}, routing {st['routing_passed']}/{st['routing_total']}, "
                f"guard={st.get('repair_decision', {}).get('reason', 'n/a')}"
            )
        rows.append(
            {
                "stage": st["stage"],
                "id": sid,
                "name": st["name"],
                "status": "PASS" if st["passed"] else "FAIL",
                "latency_ms": st["latency_ms"],
                "summary": summary,
            }
        )
    return rows


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute all 4 stages in pure Python stdlib with zero external runtime dependencies."""
    t_total = time.perf_counter()
    s1 = _run_stage_1_norm_phonology(args.text)
    s2 = _run_stage_2_read_ocr(args, dry_run=True)
    s3, _, _, _ = _run_stage_3_sense_voice(args, dry_run=True)
    s4 = _run_stage_4_ear_asr(args, dry_run=True)
    stages = [s1, s2, s3, s4]
    all_passed = all(bool(s["passed"]) for s in stages)
    return {
        "schema_version": 1,
        "shobdo_version": __version__,
        "mode": "dry_run",
        "dry_run": True,
        "models_dir": str(args.models_dir),
        "all_passed": all_passed,
        "stages_passed": sum(1 for s in stages if s["passed"]),
        "stages_total": len(stages),
        "total_latency_ms": _ms(t_total),
        "scorecard": _build_scorecard(stages),
        "stages": {
            "stage_1_norm_phonology": s1,
            "stage_2_read_ocr_guard": s2,
            "stage_3_sense_dialect_voice": s3,
            "stage_4_ear_asr_lm_guard": s4,
        },
    }


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    """Execute all 4 stages against live local CPU ONNX shards in --models-dir."""
    t_total = time.perf_counter()
    mdir = Path(args.models_dir)
    if not mdir.is_dir():
        raise FileNotFoundError(f"Models directory does not exist: {mdir}")

    voice_path = _resolve_voice_onnx(mdir)
    ear_path = mdir / "shobdo-ear-fc22-int8.onnx"
    if not ear_path.is_file():
        raise FileNotFoundError(f"Shobdo Ear ONNX model not found: {ear_path}")

    sense_engine = SenseONNX(mdir, threads=args.threads)
    voice_engine = VoiceONNX(voice_path, threads=args.threads)
    read_engine = ReadONNX(mdir, threads=args.threads) if args.image is not None else None
    ear_engine = EarONNX(
        ear_path,
        threads=args.threads,
        nbest_lm=args.nbest_lm,
        lm_path=args.lm_path,
        lm_weight=args.lm_weight,
        word_bonus=args.word_bonus,
    )

    s1 = _run_stage_1_norm_phonology(args.text)
    s2 = _run_stage_2_read_ocr(
        args,
        dry_run=False,
        read_engine=read_engine,
        sense_engine=sense_engine,
        voice_engine=voice_engine,
    )
    s3, _, _, wav_written = _run_stage_3_sense_voice(
        args,
        dry_run=False,
        sense_engine=sense_engine,
        voice_engine=voice_engine,
    )
    s4 = _run_stage_4_ear_asr(
        args,
        dry_run=False,
        synthesized_wav=wav_written,
        ear_engine=ear_engine,
        sense_engine=sense_engine,
    )
    stages = [s1, s2, s3, s4]
    all_passed = all(bool(s["passed"]) for s in stages)
    return {
        "schema_version": 1,
        "shobdo_version": __version__,
        "mode": "live_onnx",
        "dry_run": False,
        "models_dir": str(mdir),
        "all_passed": all_passed,
        "stages_passed": sum(1 for s in stages if s["passed"]),
        "stages_total": len(stages),
        "total_latency_ms": _ms(t_total),
        "scorecard": _build_scorecard(stages),
        "stages": {
            "stage_1_norm_phonology": s1,
            "stage_2_read_ocr_guard": s2,
            "stage_3_sense_dialect_voice": s3,
            "stage_4_ear_asr_lm_guard": s4,
        },
    }


def format_scorecard(report: dict[str, Any]) -> str:
    """Format a compact ASCII latency and stage scorecard for terminal inspection."""
    header = (
        f"Shobdo v{report['shobdo_version']} Production 4-Modality Pipeline "
        f"[{report['mode']}] | Status: {'PASS' if report['all_passed'] else 'FAIL'} "
        f"({report['stages_passed']}/{report['stages_total']}) | Total: {report['total_latency_ms']:.2f} ms"
    )
    sep = "-" * 104
    lines = [
        header,
        sep,
        f"{'Stage':<6} {'Status':<7} {'Latency':>10}  {'Pipeline Stage':<46} {'Highlights'}",
        sep,
    ]
    for row in report["scorecard"]:
        lines.append(
            f"{row['stage']:<6} {row['status']:<7} {row['latency_ms']:>7.2f} ms  "
            f"{row['name'][:46]:<46} {row['summary']}"
        )
    lines.append(sep)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="End-to-end 4-modality offline Bangla pipeline (Norm+Phonology, Read, Sense+Voice, Ear+LM)."
    )
    p.add_argument("--models-dir", type=Path, default=Path("web/models"), help="Directory containing local Shobdo ONNX shards")
    p.add_argument("--text", default=DEFAULT_NORM_TEXT, help="Input Bangla text for Stage 1 normalization + Phonology v2.0 trace")
    p.add_argument("--dialect-text", default=DEFAULT_DIALECT_TEXT, help="Input regional dialect/Banglish text for Stage 3 Sense -> Voice")
    p.add_argument("--sense-mode", choices=MODES_V2, default="<dialect>", help="Sense v2.0 task mode tag for Stage 3")
    p.add_argument("--sense-beam-size", type=int, default=1, help="Beam width for live Sense v2.0 decoding")
    p.add_argument("--voice", default="bd_female", help="Voice v2.0 speaker ID (in_female, in_male, bd_female, bd_male, female, male)")
    p.add_argument("--speed", type=float, default=1.0, help="Voice speaking-rate multiplier")
    p.add_argument("--image", type=Path, default=None, help="Optional PNG/JPEG/WebP page image for live Stage 2 Read v2.1 OCR")
    p.add_argument("--audio", type=Path, default=None, help="Optional 16 kHz WAV input for live Stage 4 Ear v1.3 ASR")
    p.add_argument("--output-wav", type=Path, default=None, help="Optional output 24 kHz WAV path for Stage 3 Voice synthesis")
    p.add_argument(
        "--nbest-lm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable 259 KB shobdo-ear-lm-v1.json N-best bigram LM rescoring (use --no-nbest-lm to disable)",
    )
    p.add_argument("--lm-path", type=Path, default=None, help="Override path to shobdo-ear-lm-v1.json")
    p.add_argument("--lm-weight", type=float, default=DEFAULT_LM_WEIGHT, help=f"Ear N-best LM weight (default: {DEFAULT_LM_WEIGHT:.2f})")
    p.add_argument("--word-bonus", type=float, default=DEFAULT_WORD_BONUS, help=f"Ear N-best word insertion bonus (default: {DEFAULT_WORD_BONUS:.2f})")
    p.add_argument("--ear-beam-size", type=int, default=8, help="CTC prefix beam size for live Ear v1.3 decoding")
    p.add_argument("--ocr-conf-threshold", type=float, default=0.92, help="CalibratedRepairGuard.for_ocr() confidence threshold")
    p.add_argument("--ocr-max-edit-ratio", type=float, default=0.18, help="CalibratedRepairGuard.for_ocr() max Levenshtein edit ratio")
    p.add_argument("--asr-conf-threshold", type=float, default=0.85, help="CalibratedRepairGuard.for_asr() confidence threshold")
    p.add_argument("--asr-max-edit-ratio", type=float, default=0.22, help="CalibratedRepairGuard.for_asr() max Levenshtein edit ratio")
    p.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op CPU threads")
    p.add_argument("--dry-run", action="store_true", help="Run zero-dependency pure-Python 4-modality pipeline without ONNX Runtime")
    p.add_argument("--json", action="store_true", help="Emit strict machine-readable JSON scorecard and telemetry")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_dry_run(args) if args.dry_run else run_live(args)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(format_scorecard(report))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
