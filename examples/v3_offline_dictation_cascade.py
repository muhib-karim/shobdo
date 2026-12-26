"""Offline Shobdo v3.5 dictation and confidence-gated CascadeRouter example.

Demonstrates:
1. One-line transcription via shobdo_v3.transcribe(...)
2. OfflineDictationPipeline (mobile-q5_0 tier) with Bangla post-processing
3. CascadeRouter automatic mobile-to-flagship escalation on low-confidence output
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import shobdo_v3  # noqa: E402
from shobdo_v3.dictation import DICTATION_TIERS, OfflineDictationPipeline  # noqa: E402


def _write_demo_wav(path: Path, *, sample_rate: int = 16000, duration_s: float = 0.5) -> Path:
    n_samples = max(1, int(sample_rate * duration_s))
    frames = b"".join(
        struct.pack("<h", int(3500.0 * math.sin(2.0 * math.pi * 240.0 * i / float(sample_rate))))
        for i in range(n_samples)
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(frames)
    path.write_bytes(buf.getvalue())
    return path


def run_demo(
    audio_path: Path,
    *,
    tier: str,
    threshold: float,
    dry_run: bool,
) -> dict[str, object]:
    one_line_text = shobdo_v3.transcribe(audio_path, dry_run=dry_run)

    pipe = OfflineDictationPipeline(repo_id=DICTATION_TIERS[tier]["repo"], tier=tier)
    dictation = pipe.transcribe_audio(audio_path, spoken_punctuation=True, dedup=True, dry_run=dry_run)

    router = shobdo_v3.CascadeRouter(threshold=threshold)
    cascade_mobile = router.transcribe(audio_path, dry_run=dry_run)
    cascade_escalated = (
        router.transcribe(
            audio_path,
            dry_run=True,
            draft_override="আমি আমি আমি আমি আমি বাংলা",
            flagship_override="আমি বাংলায় কথা বলছি।",
        )
        if dry_run
        else None
    )

    return {
        "status": "ok",
        "dry_run": dry_run,
        "tier": tier,
        "threshold": threshold,
        "one_line_transcribe": one_line_text,
        "offline_dictation": dictation,
        "cascade_primary": cascade_mobile,
        "cascade_escalation_demo": cascade_escalated,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Shobdo v3.5 offline dictation and CascadeRouter demo.")
    p.add_argument("--audio-path", type=Path, default=None)
    p.add_argument("--tier", choices=tuple(DICTATION_TIERS), default="mobile-q5_0")
    p.add_argument("--threshold", type=float, default=0.72)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.audio_path is not None:
        result = run_demo(args.audio_path, tier=args.tier, threshold=args.threshold, dry_run=args.dry_run)
    elif args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            demo_wav = _write_demo_wav(Path(tmp) / "demo_bn.wav")
            result = run_demo(demo_wav, tier=args.tier, threshold=args.threshold, dry_run=True)
    else:
        raise SystemExit("--audio-path is required unless --dry-run is set")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        tag = "DRY-RUN OK" if result["dry_run"] else "OK"
        one = result["one_line_transcribe"]
        dct = result["offline_dictation"]
        cas = result["cascade_primary"]
        esc = result["cascade_escalation_demo"]
        print(
            f"[{tag}] Shobdo v3.5 offline dictation + CascadeRouter\n"
            f"  One-line : {one}\n"
            f"  Dictate  : {dct['text']} (tier={dct['tier']}, backend={dct['backend']})\n"
            f"  Cascade  : {cas['text']} (tier_used={cas['tier_used']}, confidence={cas['confidence']})"
        )
        if esc is not None:
            print(
                f"  Escalate : {esc['text']} (tier_used={esc['tier_used']}, escalated={esc['escalated']}, confidence={esc['confidence']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
