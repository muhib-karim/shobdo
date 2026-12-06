"""Offline Bangla Document/Image-to-Speech CLI Demo: Shobdo Read -> Sense <fix> -> Voice.

Demonstrates confidence-gated and NFC-validated offline Bangla OCR narration using
`ShobdoPipeline`, `ReadONNX`, `SenseONNX`, and `VoiceONNX`. High-confidence valid NFC
lines (>= 0.92) bypass `Sense <fix>` at zero overhead; uncertain or malformed-NFC lines
automatically route through neural repair prior to 24 kHz speech synthesis.

Use `--dry-run` to verify confidence gating, reading-order sorting, 16 MP safety caps,
`ShobdoPipeline` wiring, and Phonology v2.0 without requiring ONNX Runtime or Pillow.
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

from shobdo import Phonology, ReadONNX, SenseONNX, ShobdoPipeline, VoiceONNX, write_pcm16_wav  # noqa: E402
from shobdo_read.postprocess import (  # noqa: E402
    should_route_to_sense_fix,
    sort_reading_order,
    validate_image_limits,
)

_VOICE_CANDIDATES = (
    "shobdo-voice-v2-lite-int8.onnx",
    "shobdo-voice-v2-pro-int8.onnx",
    "shobdo-voice-lite-v0.1.onnx",
    "shobdo-voice-v0.1.onnx",
)


class _DryRunRead:
    """Deterministic stub OCR engine returning sorted line dicts for `--dry-run`."""

    def __init__(self, lines: list[dict[str, Any]]):
        self._lines = lines

    def read_image(self, image_bytes: Any) -> list[dict[str, Any]]:
        if not image_bytes:
            raise ValueError("Dry-run Read requires non-empty image payload")
        return sort_reading_order(self._lines)


class _DryRunSense:
    """Deterministic stub Sense <fix> engine tracking invocations during `--dry-run`."""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, text: str, mode: str = "<fix>", **kwargs: Any) -> str:
        self.calls += 1
        # Simulate canonical NFC repair of leading visual-left kar or noisy OCR text
        repaired = text.replace("\u09bfবাংলা", "বিজ্ঞান ও বাংলা")
        return repaired if repaired != text else f"{text}"


class _DryRunVoice:
    """Deterministic stub Voice engine validating zero-dep Phonology v2.0 during `--dry-run`."""

    def __init__(self) -> None:
        self.last_phoneme_count = 0

    def speak(self, text: str, voice: str = "female", speed: float = 1.0, **kwargs: Any) -> tuple[list[float], int]:
        ph = Phonology.phonemize(text, mode="phonological", rules="v2", schema=2, normalize=True)
        self.last_phoneme_count = len(ph.ids)
        return [0.0] * 240, 24000


def _resolve_voice_onnx(models_dir: Path) -> Path:
    for name in _VOICE_CANDIDATES:
        cand = models_dir / name
        if cand.is_file():
            return cand
    expected = ", ".join(_VOICE_CANDIDATES)
    raise FileNotFoundError(f"No Shobdo Voice ONNX model found in {models_dir} (checked: {expected})")


def _needs_sense_repair(lines: list[dict[str, Any]], threshold: float) -> bool:
    return any(
        should_route_to_sense_fix(str(item.get("text", "")), float(item.get("conf", 1.0)), threshold=threshold)
        for item in lines
        if item.get("text")
    )


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    # 1. Verify fail-closed 16 MP image limit guard
    cap_rejected = False
    try:
        validate_image_limits(5000, 4000, 1_000_000)
    except ValueError:
        cap_rejected = True
    if not cap_rejected:
        raise RuntimeError("16 MP image safety cap did not reject oversized dimensions")

    # 2. High-confidence valid NFC page -> Sense <fix> must be bypassed
    high_conf_lines = [
        {"text": "শিক্ষা সবার অধিকার।", "conf": 0.96, "box": [12, 80, 320, 112]},
        {"text": "বাংলা ডিজিটাল বই।", "conf": 0.98, "box": [12, 20, 310, 52]},
    ]
    sense_hi = _DryRunSense()
    voice_hi = _DryRunVoice()
    pipe_hi = ShobdoPipeline(voice=voice_hi, sense=sense_hi, read=_DryRunRead(high_conf_lines))
    hi_needs_fix = _needs_sense_repair(high_conf_lines, args.conf_threshold)
    res_hi = pipe_hi.image_to_speech(
        b"dry-run-clean-page",
        sense_mode="<fix>",
        conf_threshold=args.conf_threshold,
        voice=args.voice,
        speed=args.speed,
        force_sense=args.force_sense or hi_needs_fix,
    )

    # 3. Low-confidence / malformed-NFC line -> Sense <fix> must engage
    noisy_lines = [
        {"text": "\u09bfবাংলা পাঠ্য", "conf": 0.99, "box": [10, 20, 240, 50]},
        {"text": "ডিজিটাল রিডার", "conf": 0.81, "box": [10, 72, 260, 102]},
    ]
    sense_lo = _DryRunSense()
    voice_lo = _DryRunVoice()
    pipe_lo = ShobdoPipeline(voice=voice_lo, sense=sense_lo, read=_DryRunRead(noisy_lines))
    lo_needs_fix = _needs_sense_repair(noisy_lines, args.conf_threshold)
    res_lo = pipe_lo.image_to_speech(
        b"dry-run-noisy-page",
        sense_mode="<fix>",
        conf_threshold=args.conf_threshold,
        voice=args.voice,
        speed=args.speed,
        force_sense=args.force_sense or lo_needs_fix,
    )

    bypass_ok = (not hi_needs_fix) and (sense_hi.calls == 0 or args.force_sense)
    repair_ok = lo_needs_fix and sense_lo.calls == 1
    if not (bypass_ok and repair_ok):
        raise RuntimeError(f"Confidence gate verification failed (bypass_ok={bypass_ok}, repair_ok={repair_ok})")

    return {
        "dry_run": True,
        "models_dir": str(args.models_dir),
        "conf_threshold": args.conf_threshold,
        "voice": args.voice,
        "security_16mp_cap_verified": cap_rejected,
        "high_conf_bypass_verified": bypass_ok,
        "low_conf_and_nfc_repair_verified": repair_ok,
        "clean_page_text": res_hi["text"],
        "repaired_page_text": res_lo["text"],
        "phoneme_count": voice_lo.last_phoneme_count,
        "sample_rate": res_lo["sample_rate"],
        "audio_samples": len(res_lo["audio"]),
        "output_wav_planned": str(args.output_wav),
    }


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    if args.image is None:
        raise SystemExit("error: --image is required unless --dry-run is set")
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    voice_path = _resolve_voice_onnx(args.models_dir)
    read_engine = ReadONNX(args.models_dir, threads=args.threads)
    sense_engine = SenseONNX(args.models_dir, threads=args.threads)
    voice_engine = VoiceONNX(voice_path, threads=args.threads)

    image_bytes = args.image.read_bytes()
    detected_lines = read_engine.read_image(image_bytes)
    needs_fix = _needs_sense_repair(detected_lines, args.conf_threshold)

    class _CachedRead:
        def read_image(self, _payload: Any) -> list[dict[str, Any]]:
            return detected_lines

    pipe = ShobdoPipeline(voice=voice_engine, sense=sense_engine, read=_CachedRead())
    res = pipe.image_to_speech(
        image_bytes,
        sense_mode="<fix>",
        conf_threshold=args.conf_threshold,
        voice=args.voice,
        speed=args.speed,
        force_sense=args.force_sense or needs_fix,
    )
    out_path = write_pcm16_wav(args.output_wav, res["audio"], res["sample_rate"])
    return {
        "dry_run": False,
        "image": str(args.image),
        "output_wav": str(out_path),
        "lines_detected": len(res["lines"]),
        "sense_fix_triggered": bool(args.force_sense or needs_fix),
        "raw_text": res["raw_text"],
        "final_text": res["text"],
        "voice": args.voice,
        "sample_rate": res["sample_rate"],
        "audio_samples": len(res["audio"]),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline Bangla OCR-to-Speech (Read -> Confidence-Gated Sense -> Voice) CLI.")
    p.add_argument("--models-dir", type=Path, default=Path("web/models"), help="Directory with local ONNX bundles")
    p.add_argument("--image", type=Path, default=None, help="Input PNG/JPG/WebP page image (optional with --dry-run)")
    p.add_argument("--output-wav", type=Path, default=Path("ocr_to_speech_out.wav"), help="Output 24 kHz WAV path")
    p.add_argument("--voice", default="female", help="Voice ID (e.g. female, male, in_female, in_male, bd_female, bd_male)")
    p.add_argument("--conf-threshold", type=float, default=0.92, help="Mean CTC confidence bypass threshold for Sense <fix>")
    p.add_argument("--force-sense", action="store_true", help="Always run Sense <fix> regardless of OCR confidence")
    p.add_argument("--speed", type=float, default=1.0, help="Synthesis speaking rate multiplier")
    p.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op CPU threads")
    p.add_argument("--dry-run", action="store_true", help="Verify confidence gating and pipeline wiring without ONNXRuntime")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_dry_run(args) if args.dry_run else run_live(args)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif result["dry_run"]:
        print(
            f"[DRY-RUN OK] Read -> Confidence-Gated Sense (<fix> @ {result['conf_threshold']:.2f}) -> Voice ({result['voice']}, {result['sample_rate']} Hz)\n"
            f"  16 MP safety cap    : {'PASS' if result['security_16mp_cap_verified'] else 'FAIL'}\n"
            f"  High-conf bypass    : {'PASS' if result['high_conf_bypass_verified'] else 'FAIL'} ({result['clean_page_text']})\n"
            f"  Low-conf/NFC repair : {'PASS' if result['low_conf_and_nfc_repair_verified'] else 'FAIL'} ({result['repaired_page_text']})\n"
            f"  Phonology v2        : {result['phoneme_count']} phoneme tokens | {result['audio_samples']} samples"
        )
    else:
        print(
            f"[OK] Read ({result['lines_detected']} lines, sense_fix={result['sense_fix_triggered']}) -> Voice ({result['voice']})\n"
            f"  OCR   : {result['raw_text']}\n"
            f"  Final : {result['final_text']}\n"
            f"  WAV   : {result['output_wav']} ({result['sample_rate']} Hz, {result['audio_samples']} samples)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
