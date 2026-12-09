"""Offline Bangla Speech-to-Speech CLI Demo: Shobdo Ear -> Shobdo Sense -> Shobdo Voice.

Demonstrates the complete local Speech -> Text -> Normalization/Repair/Dialect -> Speech
loop using `ShobdoPipeline`, `EarONNX`, `SenseONNX`, and `VoiceONNX`.

Use `--dry-run` to verify pipeline wiring, automatic `route_to_sense_mode()` dispatch,
and zero-dependency Bengali Phonology v2.0 without requiring ONNX Runtime or weights.
"""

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

SENSE_MODES = (
    "auto",
    "<fix>",
    "<mix>",
    "<bn>",
    "<dialect>",
    "<punct>",
    "<norm>",
    "<register>",
    "<roman>",
    "<en>",
    "<g2p>",
)

_VOICE_CANDIDATES = (
    "shobdo-voice-v2-lite-int8.onnx",
    "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-voice-lite-v0.1.onnx",
    "shobdo-voice-v0.1.onnx",
)

_DRY_RUN_ROUTING_PROBES = (
    ("আমি আজ সকালে বাড়ি যাব", False, "<fix>"),
    ("kal amar office e meeting ache", False, "<bn>"),
    ("আমার office-এ আজকে meeting আছে", False, "<mix>"),
    ("তোর নাম কিতা?", True, "<dialect>"),
)


class _AutoRoutingSense:
    """Sense adapter that resolves `mode='auto'` via `shobdo_ear.route_to_sense_mode`."""

    def __init__(self, inner: Any, *, dialect_hint: bool = False):
        self.inner = inner
        self.dialect_hint = dialect_hint
        self.last_mode: str | None = None

    def run(self, text: str, mode: str = "auto", **kwargs: Any) -> str:
        resolved = route_to_sense_mode(text, dialect_hint=self.dialect_hint) if mode == "auto" else mode
        self.last_mode = resolved
        return self.inner.run(text, mode=resolved, **kwargs)


class _DryRunEar:
    """Deterministic stub Ear engine for dependency-free `--dry-run` verification."""

    def __init__(self, sample_transcript: str):
        self.sample_transcript = sample_transcript

    def transcribe(self, pcm: Any, sample_rate: int = 16000) -> str:
        if not pcm or sample_rate <= 0:
            raise ValueError("Dry-run Ear requires non-empty PCM buffer and positive sample_rate")
        return self.sample_transcript


class _DryRunSense:
    """Deterministic stub Sense engine for dependency-free `--dry-run` verification."""

    def run(self, text: str, mode: str = "<fix>", **kwargs: Any) -> str:
        if mode == "<dialect>":
            return "তোমার নাম কী?"
        if mode == "<bn>":
            return "কাল আমার অফিসে মিটিং আছে।"
        if mode == "<mix>":
            return "আমার office-এ আজকে meeting আছে।"
        return "আমি আজ সকালে বাড়ি যাব।"


class _DryRunVoice:
    """Deterministic stub Voice engine validating zero-dep Phonology v2.0 during `--dry-run`."""

    def __init__(self) -> None:
        self.last_phoneme_count = 0

    def speak(self, text: str, voice: str = "female", speed: float = 1.0, **kwargs: Any) -> tuple[list[float], int]:
        ph = Phonology.phonemize(text, mode="phonological", rules="v2", schema=2, normalize=True)
        self.last_phoneme_count = len(ph.ids)
        # 10 ms deterministic silent 24 kHz frame buffer (zero numpy/ort required)
        return [0.0] * 240, 24000


def _resolve_voice_onnx(models_dir: Path) -> Path:
    for name in _VOICE_CANDIDATES:
        cand = models_dir / name
        if cand.is_file():
            return cand
    expected = ", ".join(_VOICE_CANDIDATES)
    raise FileNotFoundError(f"No Shobdo Voice ONNX model found in {models_dir} (checked: {expected})")


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    routing_checks = []
    for text, hint, expected in _DRY_RUN_ROUTING_PROBES:
        actual = route_to_sense_mode(text, dialect_hint=hint)
        routing_checks.append(
            {
                "text": text,
                "dialect_hint": hint,
                "expected": expected,
                "actual": actual,
                "ok": actual == expected,
            }
        )
    if not all(item["ok"] for item in routing_checks):
        raise RuntimeError(f"Auto-routing verification failed: {routing_checks}")

    sample_in = "তোর নাম কিতা?" if args.dialect_hint or args.mode == "<dialect>" else "আমার office-এ আজকে meeting আছে"
    stub_voice = _DryRunVoice()
    router = _AutoRoutingSense(_DryRunSense(), dialect_hint=args.dialect_hint)
    pipe = ShobdoPipeline(voice=stub_voice, sense=router, ear=_DryRunEar(sample_in))
    res = pipe.speech_to_speech(
        [0.0] * 5120,
        sample_rate=16000,
        sense_mode=args.mode,
        voice=args.voice,
        speed=args.speed,
    )
    return {
        "dry_run": True,
        "models_dir": str(args.models_dir),
        "requested_mode": args.mode,
        "resolved_mode": router.last_mode,
        "voice": args.voice,
        "ear_text": res["ear_text"],
        "sense_text": res["sense_text"],
        "phoneme_count": stub_voice.last_phoneme_count,
        "sample_rate": res["sample_rate"],
        "audio_samples": len(res["audio"]),
        "output_wav_planned": str(args.output_wav),
        "routing_passed": sum(1 for item in routing_checks if item["ok"]),
        "routing_total": len(routing_checks),
    }


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    if args.input_wav is None:
        raise SystemExit("error: --input-wav is required unless --dry-run is set")
    if not args.input_wav.is_file():
        raise FileNotFoundError(f"Input WAV not found: {args.input_wav}")

    ear_path = args.models_dir / "shobdo-ear-fc22-int8.onnx"
    voice_path = _resolve_voice_onnx(args.models_dir)
    ear = EarONNX(ear_path, threads=args.threads)
    sense_core = SenseONNX(args.models_dir, threads=args.threads)
    router = _AutoRoutingSense(sense_core, dialect_hint=args.dialect_hint)
    voice = VoiceONNX(voice_path, threads=args.threads)

    pipe = ShobdoPipeline(voice=voice, sense=router, ear=ear)
    res = pipe.speech_to_speech(
        args.input_wav.read_bytes(),
        sample_rate=16000,
        sense_mode=args.mode,
        voice=args.voice,
        speed=args.speed,
    )
    out_path = write_pcm16_wav(args.output_wav, res["audio"], res["sample_rate"])
    return {
        "dry_run": False,
        "input_wav": str(args.input_wav),
        "output_wav": str(out_path),
        "requested_mode": args.mode,
        "resolved_mode": router.last_mode,
        "voice": args.voice,
        "ear_text": res["ear_text"],
        "sense_text": res["sense_text"],
        "sample_rate": res["sample_rate"],
        "audio_samples": len(res["audio"]),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline Bangla Speech-to-Speech (Ear -> Sense -> Voice) CLI.")
    p.add_argument("--models-dir", type=Path, default=Path("web/models"), help="Directory with local ONNX bundles")
    p.add_argument("--input-wav", type=Path, default=None, help="Input 16 kHz WAV file (optional with --dry-run)")
    p.add_argument("--output-wav", type=Path, default=Path("speech_to_speech_out.wav"), help="Output 24 kHz WAV path")
    p.add_argument("--mode", choices=SENSE_MODES, default="auto", help="Sense mode tag or 'auto' script routing")
    p.add_argument("--voice", default="female", help="Voice ID (e.g. female, male, in_female, in_male, bd_female, bd_male)")
    p.add_argument("--speed", type=float, default=1.0, help="Synthesis speaking rate multiplier")
    p.add_argument("--dialect-hint", action="store_true", help="Hint regional dialect when --mode auto is active")
    p.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op CPU threads")
    p.add_argument("--dry-run", action="store_true", help="Verify pipeline wiring, routing, and phonology without ONNXRuntime")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_dry_run(args) if args.dry_run else run_live(args)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif result["dry_run"]:
        print(
            f"[DRY-RUN OK] Ear -> Sense ({result['resolved_mode']}) -> Voice ({result['voice']}, {result['sample_rate']} Hz)\n"
            f"  Routing probes : {result['routing_passed']}/{result['routing_total']} passed\n"
            f"  Ear transcript : {result['ear_text']}\n"
            f"  Sense output   : {result['sense_text']}\n"
            f"  Phonology v2   : {result['phoneme_count']} phoneme tokens | {result['audio_samples']} samples"
        )
    else:
        print(
            f"[OK] Ear -> Sense ({result['resolved_mode']}) -> Voice ({result['voice']})\n"
            f"  Ear   : {result['ear_text']}\n"
            f"  Sense : {result['sense_text']}\n"
            f"  WAV   : {result['output_wav']} ({result['sample_rate']} Hz, {result['audio_samples']} samples)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
