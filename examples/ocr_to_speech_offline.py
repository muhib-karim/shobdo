"""Offline Bangla Document/Image-to-Speech CLI Demo: Shobdo Read -> Sense <fix> -> Voice."""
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
from shobdo_read.postprocess import should_route_to_sense_fix, sort_reading_order, validate_image_limits  # noqa: E402

_VOICE_CANDIDATES = ("shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-pro-int8.onnx", "shobdo-voice-lite-v0.1.onnx", "shobdo-voice-v0.1.onnx")


class _DryRunRead:
    def __init__(self, lines: list[dict[str, Any]]):
        self._lines = lines

    def read_image(self, image_bytes: Any) -> list[dict[str, Any]]:
        if not image_bytes:
            raise ValueError("Dry-run Read requires non-empty image payload")
        return sort_reading_order(self._lines)


class _DryRunSense:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, text: str, mode: str = "<fix>", **kwargs: Any) -> str:
        self.calls += 1
        r = text.replace("\u09bfবাংলা", "বিজ্ঞান ও বাংলা")
        return r if r != text else f"{text}"


class _DryRunVoice:
    def __init__(self) -> None:
        self.last_phoneme_count = 0

    def speak(self, text: str, voice: str = "female", speed: float = 1.0, **kwargs: Any) -> tuple[list[float], int]:
        self.last_phoneme_count = len(Phonology.phonemize(text, mode="phonological", rules="v2", schema=2, normalize=True).ids)
        return [0.0] * 240, 24000


def _resolve_voice_onnx(models_dir: Path) -> Path:
    for n in _VOICE_CANDIDATES:
        if (models_dir / n).is_file():
            return models_dir / n
    raise FileNotFoundError(f"No Shobdo Voice ONNX model found in {models_dir} (checked: {', '.join(_VOICE_CANDIDATES)})")


def _needs_repair(lines: list[dict[str, Any]], threshold: float) -> bool:
    return any(should_route_to_sense_fix(str(x.get("text", "")), float(x.get("conf", 1.0)), threshold=threshold) for x in lines if x.get("text"))


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    cap_ok = False
    try:
        validate_image_limits(5000, 4000, 1_000_000)
    except ValueError:
        cap_ok = True
    if not cap_ok:
        raise RuntimeError("16 MP image safety cap did not reject oversized dimensions")

    hi_l = [{"text": "শিক্ষা সবার অধিকার।", "conf": 0.96, "box": [12, 80, 320, 112]}, {"text": "বাংলা ডিজিটাল বই।", "conf": 0.98, "box": [12, 20, 310, 52]}]
    sh, vh, hnf = _DryRunSense(), _DryRunVoice(), _needs_repair(hi_l, args.conf_threshold)
    r_hi = ShobdoPipeline(voice=vh, sense=sh, read=_DryRunRead(hi_l)).image_to_speech(b"dry-run-clean-page", sense_mode="<fix>", conf_threshold=args.conf_threshold, voice=args.voice, speed=args.speed, force_sense=args.force_sense or hnf)

    lo_l = [{"text": "\u09bfবাংলা পাঠ্য", "conf": 0.99, "box": [10, 20, 240, 50]}, {"text": "ডিজিটাল রিডার", "conf": 0.81, "box": [10, 72, 260, 102]}]
    sl, vl, lnf = _DryRunSense(), _DryRunVoice(), _needs_repair(lo_l, args.conf_threshold)
    r_lo = ShobdoPipeline(voice=vl, sense=sl, read=_DryRunRead(lo_l)).image_to_speech(b"dry-run-noisy-page", sense_mode="<fix>", conf_threshold=args.conf_threshold, voice=args.voice, speed=args.speed, force_sense=args.force_sense or lnf)

    byp_ok, rep_ok = (not hnf) and (sh.calls == 0 or args.force_sense), lnf and sl.calls == 1
    if not (byp_ok and rep_ok):
        raise RuntimeError(f"Confidence gate verification failed (bypass_ok={byp_ok}, repair_ok={rep_ok})")
    return {"dry_run": True, "models_dir": str(args.models_dir), "conf_threshold": args.conf_threshold, "voice": args.voice, "security_16mp_cap_verified": cap_ok, "high_conf_bypass_verified": byp_ok, "low_conf_and_nfc_repair_verified": rep_ok, "clean_page_text": r_hi["text"], "repaired_page_text": r_lo["text"], "phoneme_count": vl.last_phoneme_count, "sample_rate": r_lo["sample_rate"], "audio_samples": len(r_lo["audio"]), "output_wav_planned": str(args.output_wav)}


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    if args.image is None:
        raise SystemExit("error: --image is required unless --dry-run is set")
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")
    ib = args.image.read_bytes()
    lines = ReadONNX(args.models_dir, threads=args.threads).read_image(ib)
    nf = _needs_repair(lines, args.conf_threshold)
    res = ShobdoPipeline(voice=VoiceONNX(_resolve_voice_onnx(args.models_dir), threads=args.threads), sense=SenseONNX(args.models_dir, threads=args.threads), read=type("_CR", (), {"read_image": staticmethod(lambda _: lines)})()).image_to_speech(ib, sense_mode="<fix>", conf_threshold=args.conf_threshold, voice=args.voice, speed=args.speed, force_sense=args.force_sense or nf)
    out = write_pcm16_wav(args.output_wav, res["audio"], res["sample_rate"])
    return {"dry_run": False, "image": str(args.image), "output_wav": str(out), "lines_detected": len(res["lines"]), "sense_fix_triggered": bool(args.force_sense or nf), "raw_text": res["raw_text"], "final_text": res["text"], "voice": args.voice, "sample_rate": res["sample_rate"], "audio_samples": len(res["audio"])}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline Bangla OCR-to-Speech (Read -> Confidence-Gated Sense -> Voice) CLI.")
    p.add_argument("--models-dir", type=Path, default=Path("web/models")); p.add_argument("--image", type=Path, default=None); p.add_argument("--output-wav", type=Path, default=Path("ocr_to_speech_out.wav"))
    p.add_argument("--voice", default="female"); p.add_argument("--conf-threshold", type=float, default=0.92); p.add_argument("--force-sense", action="store_true")
    p.add_argument("--speed", type=float, default=1.0); p.add_argument("--threads", type=int, default=1); p.add_argument("--dry-run", action="store_true"); p.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    res = run_dry_run(args) if args.dry_run else run_live(args)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif res["dry_run"]:
        print(f"[DRY-RUN OK] Read -> Confidence-Gated Sense (<fix> @ {res['conf_threshold']:.2f}) -> Voice ({res['voice']}, {res['sample_rate']} Hz)\n  16 MP safety cap    : {'PASS' if res['security_16mp_cap_verified'] else 'FAIL'}\n  High-conf bypass    : {'PASS' if res['high_conf_bypass_verified'] else 'FAIL'} ({res['clean_page_text']})\n  Low-conf/NFC repair : {'PASS' if res['low_conf_and_nfc_repair_verified'] else 'FAIL'} ({res['repaired_page_text']})\n  Phonology v2        : {res['phoneme_count']} phoneme tokens | {res['audio_samples']} samples")
    else:
        print(f"[OK] Read ({res['lines_detected']} lines, sense_fix={res['sense_fix_triggered']}) -> Voice ({res['voice']})\n  OCR   : {res['raw_text']}\n  Final : {res['final_text']}\n  WAV   : {res['output_wav']} ({res['sample_rate']} Hz, {res['audio_samples']} samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
