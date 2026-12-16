#!/usr/bin/env python3
"""Flagship 4-modality offline Bangla production pipeline for Shobdo v1.0.
Use `--dry-run` for pure-Python stdlib verification or `--models-dir web/models` for live ONNX.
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

from shobdo import CompactBigramLM, EarONNX, ModifiedKneserNeyLM, Phonology, ReadONNX, SenseONNX, ShobdoPipeline, VoiceONNX, __version__, load_ear_lm, resolve_ear_lm_path, write_pcm16_wav  # noqa: E402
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

DEFAULT_NORM_TEXT = "ডা. করিম ১৬ই ডিসেম্বর ১৯৭১ সালে ৳১,২৫,০০০.৫০ এবং ৩২°C তাপমাত্রায় বিজ্ঞান নিয়ে কথা বললেন।"
DEFAULT_DIALECT_TEXT = "তোর নাম কিতা?"
_VOICE_CANDIDATES = ("shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-pro-int8.onnx", "shobdo-voice-lite-v0.1.onnx", "shobdo-voice-v0.1.onnx")
_DIALECT_PROBES = {"Barishal": "মুই আইজ বাজারে যামু।", "Chittagong": "আঁই ভাত হাইয়ুম।", "Mymensingh": "তুমি কই যাইতাছো?", "Noakhali": "আঁই বাইত যাইতাম।", "Sylhet": "তোর নাম কিতা?"}
_MODE_PROBES = {"<bn>": "ami banglay gan gai", "<mix>": "kal amar office e meeting ache", "<dialect>": "তোর নাম কিতা?", "<fix>": "আমি আজ সকালে বারি যাব।", "<roman>": "আমি বাংলায় গান গাই।", "<norm>": "ডা. করিম সকাল ১০:৩০ AM এ এলেন।", "<g2p>": "বিজ্ঞান ও স্বাধীন বাংলাদেশ", "<en>": "আমি বাংলায় গান গাই।", "<register>": "তুই কালকে আয়।", "<punct>": "আমি বাংলায় গান গাই তুমি কেমন আছ"}
_ROUTING_PROBES = (("আমি বাংলায় গান গাই", False, "<fix>"), ("ami kal office e jabo", False, "<bn>"), ("আমার office-এ আজকে meeting আছে", False, "<mix>"), ("তোর নাম কিতা?", True, "<dialect>"))
_FALLBACK_LM_CORPUS = ("আমি বাংলায় গান গাই", "আমি বাংলার গান গাই", "বাংলাদেশ একটি সুন্দর দেশ", "আজ আকাশ অনেক পরিষ্কার", "বিজ্ঞান ও প্রযুক্তির উন্নতি")


def _ms(t0: float) -> float:
    v = (time.perf_counter() - t0) * 1000.0
    if not math.isfinite(v):
        raise ValueError(f"Non-finite elapsed latency: {v!r}")
    return round(v, 3)


def _resolve_voice_onnx(mdir: Path) -> Path:
    for n in _VOICE_CANDIDATES:
        if (mdir / n).is_file() and (mdir / n).with_suffix(".json").is_file():
            return mdir / n
    raise FileNotFoundError(f"No Shobdo Voice ONNX + JSON sidecar found in {mdir} (checked: {', '.join(_VOICE_CANDIDATES)})")


def _load_ear_lm(mdir: Path, lm_path: Path | None, *, allow_fallback: bool) -> tuple[CompactBigramLM | ModifiedKneserNeyLM, str, float, str | None]:
    try:
        res = resolve_ear_lm_path(lm_path, models_dir=mdir)
        return load_ear_lm(res), "artifact", round(res.stat().st_size / 1024.0, 2), str(res)
    except FileNotFoundError:
        if not allow_fallback:
            raise
        lm = CompactBigramLM.from_texts(_FALLBACK_LM_CORPUS)
        return lm, "inline_fallback", round(len(lm.to_json_bytes()) / 1024.0, 2), None


class _DryRunRead:
    def __init__(self, lines: list[dict[str, Any]]) -> None: self._lines = lines
    def read_image(self, payload: Any) -> list[dict[str, Any]]:
        if not payload: raise ValueError("Dry-run Read requires non-empty image payload")
        return sort_reading_order(self._lines)


class _DryRunSenseFix:
    def __init__(self) -> None: self.calls = 0
    def run(self, text: str, mode: str = "<fix>", **kwargs: Any) -> str:
        self.calls += 1
        return {"<dialect>": "তোমার নাম কী?", "<mix>": "আমার office-এ আজকে meeting আছে।", "<bn>": "আমি বাংলায় গান গাই।"}.get(mode, text[1:] if text.startswith("\u09bf") else (f"{text}।" if not text.endswith(("।", "?", "!")) else text))


class _DryRunVoice:
    def __init__(self) -> None: self.last_phoneme_count = 0
    def speak(self, text: str, voice: str = "bd_female", speed: float = 1.0, **kwargs: Any) -> tuple[list[float], int]:
        ph = Phonology.phonemize(text, mode="phonological", rules="v2", schema=2, normalize=True); validate_schema_ids(ph.ids, expected_schema=2)
        self.last_phoneme_count = len(ph.ids); return [0.0] * 480, 24000


class _DryRunEar:
    def __init__(self, transcript: str, confidence: float = 0.74) -> None: self.transcript, self.last_confidence = transcript, confidence
    def transcribe(self, pcm: Any, sample_rate: int = 16000) -> str:
        if not pcm or sample_rate <= 0: raise ValueError("Dry-run Ear requires non-empty PCM input and positive sample_rate")
        return self.transcript


def _run_stage_1(text: str) -> dict[str, Any]:
    t0, ntr = time.perf_counter(), []
    norm = normalize_text(text, opts=NormOptions(), trace=ntr)
    ph = Phonology.phonemize(norm, mode="phonological", rules="v2", schema=2, normalize=False); validate_schema_ids(ph.ids, expected_schema=2)
    pt = Phonology.trace(norm, rules="v2", schema=2, normalize=False); ch = [w for w in pt["words"] if w["changed"]]
    ok = bool(norm) and len(ph.ids) > 2 and len(pt["words"]) > 0
    return {"stage": 1, "id": "norm_phonology_v2", "name": "10-stage shobdo_norm + Phonology v2.0", "status": "ok" if ok else "error", "passed": ok, "latency_ms": _ms(t0), "input_text": text, "normalized_text": norm, "norm_rewrites": len(ntr), "norm_stages_triggered": sorted({str(x["stage"]) for x in ntr}), "phoneme_schema": 2, "phoneme_token_count": len(ph.ids), "word_count": len(pt["words"]), "phonology_changed_words": len(ch), "phonology_rule_events": sum(len(w["rules"]) for w in pt["words"]), "sample_rules": [{"word": w["word"], "naive": " ".join(w["naive"]), "phonological": " ".join(w["phonological"]), "rules": [r.get("detail", r.get("rule", "")) for r in w["rules"]]} for w in ch[:4]]}


def _run_stage_2(args: argparse.Namespace, *, dry_run: bool, read_engine: Any = None, sense_engine: Any = None, voice_engine: Any = None) -> dict[str, Any]:
    t0, guard = time.perf_counter(), CalibratedRepairGuard.for_ocr(conf_threshold=args.ocr_conf_threshold, max_edit_ratio=args.ocr_max_edit_ratio)
    cap_ok = False
    try: validate_image_limits(5000, 4000, 1_000_000)
    except ValueError: cap_ok = True
    loop = guard.evaluate_rewrite("বাংলা সাহিত্য পাঠ।", "বাংলা সাহিত্য সাহিত্য সাহিত্য সাহিত্য পাঠ।", confidence=0.72)
    loop_ok, g_cfg = (not loop.accepted) and loop.reason == "degenerate_repetition", {"conf_threshold": guard.conf_threshold, "max_edit_ratio": guard.max_edit_ratio}
    if not dry_run and args.image is not None:
        if not args.image.is_file(): raise FileNotFoundError(f"Input OCR image not found: {args.image}")
        res = ShobdoPipeline(voice=voice_engine, sense=sense_engine, read=read_engine, repair_guard=guard).image_to_speech(args.image.read_bytes(), sense_mode="<fix>", conf_threshold=args.ocr_conf_threshold, voice=args.voice, speed=args.speed)
        ok = cap_ok and loop_ok and isinstance(res.get("lines"), list)
        return {"stage": 2, "id": "read_v21_ocr_guard", "name": "Read v2.1 OCR -> CalibratedRepairGuard.for_ocr -> Sense <fix>", "status": "ok" if ok else "error", "passed": ok, "latency_ms": _ms(t0), "execution_mode": "live_image", "image": str(args.image), "lines_detected": len(res["lines"]), "raw_text": res["raw_text"], "repaired_text": res["text"], "guard_config": g_cfg, "security_16mp_cap_verified": cap_ok, "loop_attack_rejected": loop_ok, "repair_decisions": res.get("repair_decisions", [])}
    lines = [{"text": "\u09bfবাংলা পাঠ্য।", "conf": 0.78, "box": [12, 76, 320, 108]}, {"text": "বাংলা ডিজিটাল বই।", "conf": 0.97, "box": [12, 20, 310, 52]}]
    res = ShobdoPipeline(voice=_DryRunVoice() if dry_run else voice_engine, sense=_DryRunSenseFix() if dry_run else sense_engine, read=_DryRunRead(lines), repair_guard=guard).image_to_speech(b"shobdo-ocr-probe", sense_mode="<fix>", conf_threshold=args.ocr_conf_threshold, voice=args.voice, speed=args.speed)
    decs = res.get("repair_decisions", []); byp_ok = len(decs) >= 1 and bool(decs[0]["bypassed"])
    rep_ok = len(decs) >= 2 and (not bool(decs[1]["bypassed"])) and ((bool(decs[1]["accepted"]) and decs[1]["text"] == "বাংলা পাঠ্য।") if dry_run else True)
    ok = cap_ok and loop_ok and byp_ok and rep_ok
    return {"stage": 2, "id": "read_v21_ocr_guard", "name": "Read v2.1 OCR -> RepairGuard -> Sense <fix>", "status": "ok" if ok else "error", "passed": ok, "latency_ms": _ms(t0), "execution_mode": "dry_run_probe" if dry_run else "live_sense_guard_probe", "lines_detected": len(res["lines"]), "raw_text": res["raw_text"], "repaired_text": res["text"], "guard_config": g_cfg, "security_16mp_cap_verified": cap_ok, "high_conf_bypass_verified": byp_ok, "low_conf_nfc_repair_verified": rep_ok, "loop_attack_rejected": loop_ok, "loop_probe_decision": asdict(loop), "repair_decisions": decs}


def _run_stage_3(args: argparse.Namespace, *, dry_run: bool, sense_engine: Any = None, voice_engine: Any = None) -> tuple[dict[str, Any], Any, int, Path | None]:
    t0, m_lens, d_lens = time.perf_counter(), {}, {}
    for m in MODES_V2:
        ids, fts = encode_source(_MODE_PROBES[m], m, max_len=384, schema=2)
        if len(ids) != len(fts) or len(ids) < 3: raise RuntimeError(f"Sense v2 frontend encoding invariant failed for mode {m}")
        m_lens[m] = len(ids)
    for r in REGIONS: d_lens[r] = len(encode_source(_DIALECT_PROBES[r], "<dialect>", max_len=384, schema=2)[0])
    ema = RegionEMA(decay=0.65, regions=REGIONS); ema.update([0.1, 0.2, 0.1, 0.2, 2.4]); ema.update([0.05, 0.15, 0.1, 0.1, 2.8]); dom = ema.top_region()
    if dry_run:
        tr = _DryRunSenseFix().run(args.dialect_text, mode=args.sense_mode); ssml = parse_ssml(f'<prosody rate="1.0">{tr}</prosody><break time="120ms"/>')
        vs = _DryRunVoice(); pcm, sr = vs.speak(tr, voice=args.voice, speed=args.speed); wav = write_pcm16_wav(args.output_wav, pcm, sr) if args.output_wav is not None else None; p_cnt, v_lbl = vs.last_phoneme_count, "dry-run-phonology-v2-schema2"
    else:
        tr = sense_engine.run(args.dialect_text, mode=args.sense_mode, beam_size=args.sense_beam_size); ssml = parse_ssml(f'<prosody rate="1.0">{tr}</prosody><break time="120ms"/>')
        pcm, sr = voice_engine.speak(tr, voice=args.voice, speed=args.speed); wav = write_pcm16_wav(args.output_wav or Path("production_pipeline_out.wav"), pcm, sr)
        p_cnt, v_lbl = len(Phonology.phonemize(tr, mode="phonological", rules="v2", schema=2, normalize=True).ids), voice_engine.model_path.name
    ok = len(m_lens) == 10 and len(d_lens) == 5 and dom == "Sylhet" and bool(tr) and len(ssml) == 2 and sr == 24000 and len(pcm) > 0
    return {"stage": 3, "id": "sense_v2_voice_v2", "name": "Sense v2.0 (5-dialect/10-mode) -> Voice v2.0", "status": "ok" if ok else "error", "passed": ok, "latency_ms": _ms(t0), "sense_mode": args.sense_mode, "modes_verified": len(m_lens), "dialects_verified": len(d_lens), "dialect_regions": list(REGIONS), "region_ema_top": dom, "input_text": args.dialect_text, "translated_text": tr, "ssml_segments": len(ssml), "voice_model": v_lbl, "voice_id": args.voice, "phoneme_token_count": p_cnt, "sample_rate": sr, "audio_samples": len(pcm), "audio_duration_s": round(len(pcm) / float(max(sr, 1)), 4), "output_wav": str(wav) if wav is not None else None}, pcm, sr, wav


def _run_stage_4(args: argparse.Namespace, *, dry_run: bool, synthesized_wav: Path | None = None, ear_engine: Any = None, sense_engine: Any = None) -> dict[str, Any]:
    t0, guard = time.perf_counter(), CalibratedRepairGuard.for_asr(conf_threshold=args.asr_conf_threshold, max_edit_ratio=args.asr_max_edit_ratio)
    r_chks = [{"actual": route_to_sense_mode(t, dialect_hint=h), "expected": e} for t, h, e in _ROUTING_PROBES]; r_ok = all(c["actual"] == c["expected"] for c in r_chks)
    atk = guard.evaluate_rewrite("বাংলাদেশ সুন্দর", "Bangladesh sundor", confidence=0.74); atk_ok = (not atk.accepted) and atk.reason == "spurious_script_switch"
    g_cfg = {"conf_threshold": guard.conf_threshold, "max_edit_ratio": guard.max_edit_ratio}
    lm_info: dict[str, Any] = {"enabled": bool(args.nbest_lm), "source": "disabled", "path": None, "size_kb": 0.0, "vocab_size": 0, "bigram_count": 0, "lm_weight": args.lm_weight, "word_bonus": args.word_bonus}
    if dry_run:
        lm = None
        if args.nbest_lm:
            lm, src, skb, lp = _load_ear_lm(args.models_dir, args.lm_path, allow_fallback=True)
            lm_info.update({"source": src, "path": lp, "size_kb": skb, "vocab_size": lm.vocab_size, "bigram_count": lm.bigram_count})
        cands = [("বাংলাদেস একটি সুন্দর দেশ", -4.10), ("বাংলাদেশ একটি সুন্দর দেশ", -4.35), ("বাংলাদেস একট সুন্দর দেস", -4.70)]
        resc = rescore_ctc_beam_hypotheses(cands, lm, lm_weight=args.lm_weight if lm else 0.0, word_bonus=args.word_bonus if lm else 0.0)
        top = resc[0]["text"] if resc else "বাংলাদেশ একটি সুন্দর দেশ"; prom = bool(lm is not None and top == "বাংলাদেশ একটি সুন্দর দেশ")
        s2s = ShobdoPipeline(voice=_DryRunVoice(), sense=_DryRunSenseFix(), ear=_DryRunEar(top, confidence=0.74), repair_guard=guard).speech_to_speech([0.0] * 3200, sample_rate=16000, sense_mode="<fix>", voice=args.voice, speed=args.speed)
        dec = s2s.get("repair_decision") or {}; ok = r_ok and atk_ok and bool(top) and bool(dec.get("accepted")) and (prom if args.nbest_lm else True) and len(resc) == len(cands)
        return {"stage": 4, "id": "ear_v13_asr_lm_guard", "name": "Ear v1.3 ASR (+ N-best LM) -> RepairGuard", "status": "ok" if ok else "error", "passed": ok, "latency_ms": _ms(t0), "execution_mode": "dry_run_lm_rescore", "sample_rate_hz": 16000, "lm": lm_info, "lm_promoted_rank1": prom, "nbest_top3": resc[:3], "ear_transcript": s2s["ear_text"], "repaired_transcript": s2s["sense_text"], "guard_config": g_cfg, "repair_decision": dec, "script_attack_rejected": atk_ok, "routing_passed": sum(c["actual"] == c["expected"] for c in r_chks), "routing_total": len(r_chks)}
    src_wav = args.audio if args.audio is not None else synthesized_wav
    if src_wav is None or not src_wav.is_file(): raise FileNotFoundError(f"Input audio WAV not found for Ear v1.3: {src_wav}")
    det = ear_engine.transcribe(src_wav.read_bytes(), beam_size=args.ear_beam_size, nbest_lm=args.nbest_lm, lm_path=args.lm_path, lm_weight=args.lm_weight, word_bonus=args.word_bonus, return_details=True)
    if ear_engine.lm is not None and det.get("lm_path"): lp = Path(det["lm_path"]); lm_info.update({"source": "artifact", "path": str(lp), "size_kb": round(lp.stat().st_size / 1024.0, 2) if lp.is_file() else 0.0, "vocab_size": ear_engine.lm.vocab_size, "bigram_count": ear_engine.lm.bigram_count})
    raw_tx = str(det.get("text", "")); dec = guard.repair(raw_tx, lambda t: sense_engine.run(t, mode="<fix>"), confidence=None); ok = r_ok and atk_ok and isinstance(det, dict)
    return {"stage": 4, "id": "ear_v13_asr_lm_guard", "name": "Ear v1.3 ASR (+ N-best LM) -> RepairGuard", "status": "ok" if ok else "error", "passed": ok, "latency_ms": _ms(t0), "execution_mode": "live_onnx", "audio_source": str(src_wav), "sample_rate_hz": 16000, "lm": lm_info, "lm_rescored": bool(det.get("lm_rescored", False)), "nbest_top3": list(det.get("nbest", []))[:3], "ear_transcript": raw_tx, "repaired_transcript": dec.text, "guard_config": g_cfg, "repair_decision": asdict(dec), "script_attack_rejected": atk_ok, "routing_passed": sum(c["actual"] == c["expected"] for c in r_chks), "routing_total": len(r_chks)}


def _build_scorecard(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for st in stages:
        sid = st["id"]
        if sid == "norm_phonology_v2": sm = f"{st['norm_rewrites']} norm rewrites, {st['phoneme_token_count']} schema-v2 tokens, {st['phonology_rule_events']} rule events"
        elif sid == "read_v21_ocr_guard": sm = f"{st['lines_detected']} lines, 16MP cap={'OK' if st['security_16mp_cap_verified'] else 'FAIL'}, loop guard={'OK' if st['loop_attack_rejected'] else 'FAIL'}"
        elif sid == "sense_v2_voice_v2": sm = f"{st['dialects_verified']} dialects / {st['modes_verified']} modes, {st['sample_rate']} Hz ({st['audio_samples']} samples)"
        else: lm = st.get("lm") or {}; sm = f"{'LM ' + str(lm.get('size_kb', 0.0)) + ' KB (' + str(lm.get('source', 'off')) + ')' if lm.get('enabled') else 'LM off'}, routing {st['routing_passed']}/{st['routing_total']}, guard={st.get('repair_decision', {}).get('reason', 'n/a')}"
        rows.append({"stage": st["stage"], "id": sid, "name": st["name"], "status": "PASS" if st["passed"] else "FAIL", "latency_ms": st["latency_ms"], "summary": sm})
    return rows


def _assemble(mode: str, dry_run: bool, mdir: Path, t0: float, s1: dict[str, Any], s2: dict[str, Any], s3: dict[str, Any], s4: dict[str, Any]) -> dict[str, Any]:
    stages = [s1, s2, s3, s4]
    return {"schema_version": 1, "shobdo_version": __version__, "mode": mode, "dry_run": dry_run, "models_dir": str(mdir), "all_passed": all(bool(s["passed"]) for s in stages), "stages_passed": sum(bool(s["passed"]) for s in stages), "stages_total": len(stages), "total_latency_ms": _ms(t0), "scorecard": _build_scorecard(stages), "stages": {"stage_1_norm_phonology": s1, "stage_2_read_ocr_guard": s2, "stage_3_sense_dialect_voice": s3, "stage_4_ear_asr_lm_guard": s4}}


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    return _assemble("dry_run", True, args.models_dir, t0, _run_stage_1(args.text), _run_stage_2(args, dry_run=True), _run_stage_3(args, dry_run=True)[0], _run_stage_4(args, dry_run=True))


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    t0, mdir = time.perf_counter(), Path(args.models_dir)
    if not mdir.is_dir(): raise FileNotFoundError(f"Models directory does not exist: {mdir}")
    vp, ep = _resolve_voice_onnx(mdir), mdir / "shobdo-ear-fc22-int8.onnx"
    if not ep.is_file(): raise FileNotFoundError(f"Shobdo Ear ONNX model not found: {ep}")
    se, ve, re_ = SenseONNX(mdir, threads=args.threads), VoiceONNX(vp, threads=args.threads), (ReadONNX(mdir, threads=args.threads) if args.image is not None else None)
    ee = EarONNX(ep, threads=args.threads, nbest_lm=args.nbest_lm, lm_path=args.lm_path, lm_weight=args.lm_weight, word_bonus=args.word_bonus)
    s1, s2 = _run_stage_1(args.text), _run_stage_2(args, dry_run=False, read_engine=re_, sense_engine=se, voice_engine=ve)
    s3, _, _, wav = _run_stage_3(args, dry_run=False, sense_engine=se, voice_engine=ve)
    return _assemble("live_onnx", False, mdir, t0, s1, s2, s3, _run_stage_4(args, dry_run=False, synthesized_wav=wav, ear_engine=ee, sense_engine=se))


def format_scorecard(report: dict[str, Any]) -> str:
    sep = "-" * 104
    return "\n".join([f"Shobdo v{report['shobdo_version']} Production 4-Modality Pipeline [{report['mode']}] | Status: {'PASS' if report['all_passed'] else 'FAIL'} ({report['stages_passed']}/{report['stages_total']}) | Total: {report['total_latency_ms']:.2f} ms", sep, f"{'Stage':<6} {'Status':<7} {'Latency':>10}  {'Pipeline Stage':<46} {'Highlights'}", sep] + [f"{r['stage']:<6} {r['status']:<7} {r['latency_ms']:>7.2f} ms  {r['name'][:46]:<46} {r['summary']}" for r in report["scorecard"]] + [sep])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="End-to-end 4-modality offline Bangla pipeline (Norm+Phonology, Read, Sense+Voice, Ear+LM).")
    p.add_argument("--models-dir", type=Path, default=Path("web/models")); p.add_argument("--text", default=DEFAULT_NORM_TEXT); p.add_argument("--dialect-text", default=DEFAULT_DIALECT_TEXT)
    p.add_argument("--sense-mode", choices=MODES_V2, default="<dialect>"); p.add_argument("--sense-beam-size", type=int, default=1); p.add_argument("--voice", default="bd_female")
    p.add_argument("--speed", type=float, default=1.0); p.add_argument("--image", type=Path, default=None); p.add_argument("--audio", type=Path, default=None); p.add_argument("--output-wav", type=Path, default=None)
    p.add_argument("--nbest-lm", action=argparse.BooleanOptionalAction, default=True); p.add_argument("--lm-path", type=Path, default=None)
    p.add_argument("--lm-weight", type=float, default=DEFAULT_LM_WEIGHT); p.add_argument("--word-bonus", type=float, default=DEFAULT_WORD_BONUS); p.add_argument("--ear-beam-size", type=int, default=8)
    p.add_argument("--ocr-conf-threshold", type=float, default=0.92); p.add_argument("--ocr-max-edit-ratio", type=float, default=0.18)
    p.add_argument("--asr-conf-threshold", type=float, default=0.85); p.add_argument("--asr-max-edit-ratio", type=float, default=0.22)
    p.add_argument("--threads", type=int, default=1); p.add_argument("--dry-run", action="store_true"); p.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rep = run_dry_run(args) if args.dry_run else run_live(args)
    print(json.dumps(rep, ensure_ascii=False, indent=2, allow_nan=False) if args.json else format_scorecard(rep))
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
