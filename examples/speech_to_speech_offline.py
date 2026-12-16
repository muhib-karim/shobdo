"""Offline Bangla Speech-to-Speech CLI Demo: Shobdo Ear -> Shobdo Sense -> Shobdo Voice."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import EarONNX, Phonology, SenseONNX, ShobdoPipeline, VoiceONNX, write_pcm16_wav  # noqa: E402
from shobdo_ear import route_to_sense_mode  # noqa: E402

SENSE_MODES = ("auto", "<fix>", "<mix>", "<bn>", "<dialect>", "<punct>", "<norm>", "<register>", "<roman>", "<en>", "<g2p>")
_VOICE_CANDIDATES = ("shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-pro-int8.onnx", "shobdo-voice-lite-v0.1.onnx", "shobdo-voice-v0.1.onnx")
_PROBES = (("আমি আজ সকালে বাড়ি যাব", False, "<fix>"), ("kal amar office e meeting ache", False, "<bn>"), ("আমার office-এ আজকে meeting আছে", False, "<mix>"), ("তোর নাম কিতা?", True, "<dialect>"))


class _AutoRoutingSense:
    def __init__(self, inner: Any, *, dialect_hint: bool = False):
        self.inner, self.dialect_hint, self.last_mode = inner, dialect_hint, None

    def run(self, text: str, mode: str = "auto", **kw: Any) -> str:
        self.last_mode = route_to_sense_mode(text, dialect_hint=self.dialect_hint) if mode == "auto" else mode
        return self.inner.run(text, mode=self.last_mode, **kw)


class _DryRunEar:
    def __init__(self, sample_transcript: str):
        self.sample_transcript = sample_transcript

    def transcribe(self, pcm: Any, sample_rate: int = 16000) -> str:
        if not pcm or sample_rate <= 0:
            raise ValueError("Dry-run Ear requires non-empty PCM buffer and positive sample_rate")
        return self.sample_transcript


class _DryRunSense:
    def run(self, text: str, mode: str = "<fix>", **kw: Any) -> str:
        return {"<dialect>": "তোমার নাম কী?", "<bn>": "কাল আমার অফিসে মিটিং আছে।", "<mix>": "আমার office-এ আজকে meeting আছে।"}.get(mode, "আমি আজ সকালে বাড়ি যাব।")


class _DryRunVoice:
    def __init__(self) -> None:
        self.last_phoneme_count = 0

    def speak(self, text: str, voice: str = "female", speed: float = 1.0, **kw: Any) -> tuple[list[float], int]:
        self.last_phoneme_count = len(Phonology.phonemize(text, mode="phonological", rules="v2", schema=2, normalize=True).ids)
        return [0.0] * 240, 24000


def _resolve_voice_onnx(models_dir: Path) -> Path:
    for n in _VOICE_CANDIDATES:
        if (models_dir / n).is_file():
            return models_dir / n
    raise FileNotFoundError(f"No Shobdo Voice ONNX model found in {models_dir} (checked: {', '.join(_VOICE_CANDIDATES)})")


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    chks = [{"actual": route_to_sense_mode(t, dialect_hint=h), "expected": e} for t, h, e in _PROBES]
    if not all(c["actual"] == c["expected"] for c in chks):
        raise RuntimeError(f"Auto-routing verification failed: {chks}")
    s_in = "তোর নাম কিতা?" if args.dialect_hint or args.mode == "<dialect>" else "আমার office-এ আজকে meeting আছে"
    sv, rt = _DryRunVoice(), _AutoRoutingSense(_DryRunSense(), dialect_hint=args.dialect_hint)
    res = ShobdoPipeline(voice=sv, sense=rt, ear=_DryRunEar(s_in)).speech_to_speech([0.0] * 5120, sample_rate=16000, sense_mode=args.mode, voice=args.voice, speed=args.speed)
    return {"dry_run": True, "models_dir": str(args.models_dir), "requested_mode": args.mode, "resolved_mode": rt.last_mode, "voice": args.voice, "ear_text": res["ear_text"], "sense_text": res["sense_text"], "phoneme_count": sv.last_phoneme_count, "sample_rate": res["sample_rate"], "audio_samples": len(res["audio"]), "output_wav_planned": str(args.output_wav), "routing_passed": sum(c["actual"] == c["expected"] for c in chks), "routing_total": len(chks)}


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_wav is None:
        raise SystemExit("error: --input-wav is required unless --dry-run is set")
    if not args.input_wav.is_file():
        raise FileNotFoundError(f"Input WAV not found: {args.input_wav}")
    rt = _AutoRoutingSense(SenseONNX(args.models_dir, threads=args.threads), dialect_hint=args.dialect_hint)
    res = ShobdoPipeline(voice=VoiceONNX(_resolve_voice_onnx(args.models_dir), threads=args.threads), sense=rt, ear=EarONNX(args.models_dir / "shobdo-ear-fc22-int8.onnx", threads=args.threads)).speech_to_speech(args.input_wav.read_bytes(), sample_rate=16000, sense_mode=args.mode, voice=args.voice, speed=args.speed)
    out = write_pcm16_wav(args.output_wav, res["audio"], res["sample_rate"])
    return {"dry_run": False, "input_wav": str(args.input_wav), "output_wav": str(out), "requested_mode": args.mode, "resolved_mode": rt.last_mode, "voice": args.voice, "ear_text": res["ear_text"], "sense_text": res["sense_text"], "sample_rate": res["sample_rate"], "audio_samples": len(res["audio"])}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline Bangla Speech-to-Speech (Ear -> Sense -> Voice) CLI.")
    p.add_argument("--models-dir", type=Path, default=Path("web/models")); p.add_argument("--input-wav", type=Path, default=None); p.add_argument("--output-wav", type=Path, default=Path("speech_to_speech_out.wav"))
    p.add_argument("--mode", choices=SENSE_MODES, default="auto"); p.add_argument("--voice", default="female"); p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--dialect-hint", action="store_true"); p.add_argument("--threads", type=int, default=1); p.add_argument("--dry-run", action="store_true"); p.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    res = run_dry_run(args) if args.dry_run else run_live(args)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif res["dry_run"]:
        print(f"[DRY-RUN OK] Ear -> Sense ({res['resolved_mode']}) -> Voice ({res['voice']}, {res['sample_rate']} Hz)\n  Routing probes : {res['routing_passed']}/{res['routing_total']} passed\n  Ear transcript : {res['ear_text']}\n  Sense output   : {res['sense_text']}\n  Phonology v2   : {res['phoneme_count']} phoneme tokens | {res['audio_samples']} samples")
    else:
        print(f"[OK] Ear -> Sense ({res['resolved_mode']}) -> Voice ({res['voice']})\n  Ear   : {res['ear_text']}\n  Sense : {res['sense_text']}\n  WAV   : {res['output_wav']} ({res['sample_rate']} Hz, {res['audio_samples']} samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
