"""Command-line entrypoints for Shobdo (`shobdo`, `shobdo-phonology`, `shobdo-voice`, `shobdo-sense`)."""

from __future__ import annotations
import argparse, json
from pathlib import Path
from . import EarONNX, ModelHub, Phonology, ReadONNX, SenseONNX, VoiceONNX
from .server import ShobdoBackend, create_server

def _parse(desc: str, text_help: str, *opts: tuple, argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("text", help=text_help)
    for flags, kw in opts:
        p.add_argument(*(flags if isinstance(flags, tuple) else (flags,)), **kw)
    return p.parse_args(argv)

def main_phonology(argv: list[str] | None = None) -> None:
    a = _parse("Inspect deterministic Bengali phonological rules.", "Bangla text to analyze",
               ("--json", {"action": "store_true", "help": "Output structured JSON trace"}), argv=argv)
    tr = Phonology.trace(a.text)
    if a.json:
        print(json.dumps(tr, ensure_ascii=False, indent=2)); return
    print("Symbols:", " ".join(tr["symbols"]))
    for w in tr["words"]:
        rules = "; ".join(r["detail"] for r in w["rules"]) if w["rules"] else "direct"
        print(f"{'*' if w['changed'] else ' '} {w['word']:<14} naive={' '.join(w['naive']):<18} phon={' '.join(w['phonological']):<18} [{rules}]")

def main_voice(argv: list[str] | None = None) -> None:
    a = _parse("Synthesize 24 kHz Bangla WAV locally via Shobdo Voice ONNX.", "Bangla text to speak",
               ("--model", {"type": Path, "default": Path("web/models/shobdo-voice-v0.1.onnx"), "help": "Path to voice ONNX model"}),
               ("--voice", {"default": "female", "help": "Speaker voice name from model sidecar metadata"}), ("--speed", {"type": float, "default": 1.0}),
               ("--threads", {"type": int, "default": 1}), (("--output", "-o"), {"type": Path, "default": Path("shobdo_out.wav")}), argv=argv)
    print(f"Wrote 24 kHz WAV -> {VoiceONNX(a.model, threads=a.threads).speak_to_wav(a.text, a.output, voice=a.voice, speed=a.speed)}")

def main_sense(argv: list[str] | None = None) -> None:
    a = _parse("Run Shobdo Sense split INT8 ONNX locally on CPU.", "Input text (Banglish, code-mix, regional dialect, or noisy Bangla)",
               ("--mode", {"choices": ("<bn>", "<mix>", "<dialect>", "<fix>"), "default": "<bn>"}),
               ("--models-dir", {"type": Path, "default": Path("web/models")}), ("--max-tokens", {"type": int, "default": 128}),
               ("--beam-size", {"type": int, "default": 1}), ("--threads", {"type": int, "default": 1}), argv=argv)
    print(SenseONNX(a.models_dir, threads=a.threads).run(a.text, mode=a.mode, max_new_tokens=a.max_tokens, beam_size=a.beam_size))


def main(argv: list[str] | None = None) -> None:
    """Unified Shobdo v1.0 CLI (`shobdo speak|sense|ear|read|phonology|serve|models`)."""
    parser = argparse.ArgumentParser(prog="shobdo", description="Shobdo 4-modality offline Bangla Edge-AI CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ph = sub.add_parser("phonology", help="Inspect Bengali phonological rules")
    p_ph.add_argument("text")
    p_ph.add_argument("--json", action="store_true")

    p_sp = sub.add_parser("speak", help="Synthesize 24 kHz Bangla WAV")
    p_sp.add_argument("text")
    p_sp.add_argument("--model", type=Path, default=Path("web/models/shobdo-voice-v0.1.onnx"))
    p_sp.add_argument("--voice", default="female")
    p_sp.add_argument("--speed", type=float, default=1.0)
    p_sp.add_argument("--threads", type=int, default=1)
    p_sp.add_argument("--output", "-o", type=Path, default=Path("shobdo_out.wav"))

    p_se = sub.add_parser("sense", help="Run Shobdo Sense neural text engine")
    p_se.add_argument("text")
    p_se.add_argument("--mode", default="<bn>")
    p_se.add_argument("--models-dir", type=Path, default=Path("web/models"))
    p_se.add_argument("--beam-size", type=int, default=1)
    p_se.add_argument("--threads", type=int, default=1)

    p_ea = sub.add_parser("ear", help="Transcribe Bangla WAV via Shobdo Ear")
    p_ea.add_argument("audio", type=Path)
    p_ea.add_argument("--model", type=Path, default=Path("web/models/shobdo-ear-fc22-int8.onnx"))
    p_ea.add_argument("--threads", type=int, default=1)

    p_rd = sub.add_parser("read", help="Extract Bangla text from image via Shobdo Read")
    p_rd.add_argument("image", type=Path)
    p_rd.add_argument("--models-dir", type=Path, default=Path("web/models"))
    p_rd.add_argument("--threads", type=int, default=1)

    p_sv = sub.add_parser("serve", help="Start local OpenAI-compatible HTTP server (127.0.0.1)")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8080)

    p_md = sub.add_parser("models", help="List or fetch registered Shobdo ONNX models")
    p_md.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "phonology":
        tr = Phonology.trace(args.text)
        print(json.dumps(tr, ensure_ascii=False, indent=2) if args.json else " ".join(tr["symbols"]))
    elif args.cmd == "speak":
        out = VoiceONNX(args.model, threads=args.threads).speak_to_wav(args.text, args.output, voice=args.voice, speed=args.speed)
        print(f"Wrote 24 kHz WAV -> {out}")
    elif args.cmd == "sense":
        print(SenseONNX(args.models_dir, threads=args.threads).run(args.text, mode=args.mode, beam_size=args.beam_size))
    elif args.cmd == "ear":
        print(EarONNX(args.model, threads=args.threads).transcribe(args.audio.read_bytes()))
    elif args.cmd == "read":
        print(json.dumps(ReadONNX(args.models_dir, threads=args.threads).read_image(args.image), ensure_ascii=False, indent=2))
    elif args.cmd == "serve":
        srv = create_server(args.host, args.port, backend=ShobdoBackend())
        print(f"Shobdo local server listening on http://{args.host}:{args.port}")
        srv.serve_forever()
    elif args.cmd == "models":
        hub = ModelHub()
        print(json.dumps(hub.list_models(), ensure_ascii=False, indent=2))
