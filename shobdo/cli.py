"""Command-line entrypoints for Shobdo (`shobdo`, `shobdo-phonology`, `shobdo-voice`, `shobdo-sense`, `shobdo-ear`, `shobdo-read`, `shobdo-bench`)."""

from __future__ import annotations
import argparse, importlib, importlib.util, json, sys
from pathlib import Path
from . import EarONNX, ModelHub, Phonology, ReadONNX, SenseONNX, VoiceONNX
from .ear import DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS
from .doctor import (
    DEFAULT_DEMO_TEXT,
    format_benchmark_report,
    format_demo_report,
    format_doctor_report,
    run_benchmark,
    run_demo,
    run_doctor,
)
from .server import ShobdoBackend, create_server

SENSE_MODES: tuple[str, ...] = (
    "<bn>", "<mix>", "<dialect>", "<fix>",
    "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>",
)


def _load_backend_from_dir(models_dir: Path | None, threads: int = 1) -> ShobdoBackend:
    """Auto-load available VoiceONNX, SenseONNX, EarONNX, and ReadONNX engines from models_dir."""
    if models_dir is None:
        return ShobdoBackend()
    mdir = Path(models_dir)
    if not mdir.is_dir():
        raise FileNotFoundError(f"Models directory does not exist: {mdir}")
    backend = ShobdoBackend(models_dir=mdir.resolve())

    voice_candidates = [
        mdir / "shobdo-voice-v2-lite-int8.onnx",
        mdir / "shobdo-voice-v2-pro-int8.onnx",
        mdir / "shobdo-voice-v0.1.onnx",
        mdir / "shobdo-voice-lite-v0.1.onnx",
        *sorted(mdir.glob("shobdo-voice*.onnx")),
    ]
    voice_path = next((p for p in voice_candidates if p.is_file() and p.with_suffix(".json").is_file()), None)
    if voice_path is not None:
        try:
            backend.voice = VoiceONNX(voice_path, threads=threads)
        except Exception as exc:
            print(f"[shobdo serve] warning: failed to load VoiceONNX from {voice_path}: {exc}", file=sys.stderr)

    sense_meta = mdir / "shobdo-sense-meta.json"
    if sense_meta.is_file() and (mdir / "shobdo-sense-tokenizer.json").is_file():
        try:
            meta = json.loads(sense_meta.read_text(encoding="utf-8"))
            enc_f = mdir / str(meta.get("encoder_file", ""))
            dec_f = mdir / str(meta.get("decoder_file", ""))
            if enc_f.is_file() and dec_f.is_file():
                backend.sense = SenseONNX(mdir, threads=threads)
        except Exception as exc:
            print(f"[shobdo serve] warning: failed to load SenseONNX from {mdir}: {exc}", file=sys.stderr)

    ear_candidates = [
        mdir / "shobdo-ear-fc22-int8.onnx",
        *sorted(mdir.glob("shobdo-ear*.onnx")),
    ]
    ear_path = next((p for p in ear_candidates if p.is_file()), None)
    if ear_path is not None:
        try:
            backend.ear = EarONNX(ear_path, threads=threads)
        except Exception as exc:
            print(f"[shobdo serve] warning: failed to load EarONNX from {ear_path}: {exc}", file=sys.stderr)

    try:
        read_meta_path = mdir / "shobdo-read-meta.json"
        read_meta = json.loads(read_meta_path.read_text(encoding="utf-8")) if read_meta_path.is_file() else {}
        det_path = mdir / str(read_meta.get("det_file", "shobdo-read-det-int8.onnx"))
        rec_path = mdir / str(read_meta.get("rec_file", "shobdo-read-rec-int8.onnx"))
        if det_path.is_file() and rec_path.is_file():
            backend.read = ReadONNX(mdir, threads=threads)
    except Exception as exc:
        print(f"[shobdo serve] warning: failed to load ReadONNX from {mdir}: {exc}", file=sys.stderr)

    return backend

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
               ("--ssml", {"action": "store_true", "help": "Force SSML-Lite parsing for <prosody>/<break>/<emphasis>/<phoneme> tags"}),
               ("--threads", {"type": int, "default": 1}), (("--output", "-o"), {"type": Path, "default": Path("shobdo_out.wav")}), argv=argv)
    print(f"Wrote 24 kHz WAV -> {VoiceONNX(a.model, threads=a.threads).speak_to_wav(a.text, a.output, voice=a.voice, speed=a.speed, ssml=True if a.ssml else None)}")

def main_sense(argv: list[str] | None = None) -> None:
    a = _parse("Run Shobdo Sense split INT8 ONNX locally on CPU.", "Input text (Banglish, code-mix, regional dialect, or noisy Bangla)",
               ("--mode", {"choices": SENSE_MODES, "default": "<bn>"}),
               ("--models-dir", {"type": Path, "default": Path("web/models")}), ("--max-tokens", {"type": int, "default": 128}),
               ("--beam-size", {"type": int, "default": 1}), ("--stream", {"action": "store_true", "help": "Use unbounded chunked streaming inference"}),
               ("--threads", {"type": int, "default": 1}), argv=argv)
    eng = SenseONNX(a.models_dir, threads=a.threads)
    if a.stream:
        print(eng.run_stream(a.text, mode=a.mode, max_new_tokens=a.max_tokens, beam_size=a.beam_size).text)
    else:
        print(eng.run(a.text, mode=a.mode, max_new_tokens=a.max_tokens, beam_size=a.beam_size))


def _add_ear_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("audio", type=Path, help="Path to input WAV audio")
    p.add_argument("--model", type=Path, default=Path("web/models/shobdo-ear-fc22-int8.onnx"))
    p.add_argument("--beam-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument(
        "--nbest-lm",
        action="store_true",
        help="Enable opt-in N-best bigram LM rescoring (EXP-EAR-006)",
    )
    p.add_argument(
        "--lm-path",
        type=Path,
        default=None,
        help="Path to shobdo-ear-lm-v1.json (auto-discovered if omitted)",
    )
    p.add_argument(
        "--lm-weight",
        type=float,
        default=DEFAULT_LM_WEIGHT,
        help=f"N-best LM score weight (default: {DEFAULT_LM_WEIGHT:.2f})",
    )
    p.add_argument(
        "--word-bonus",
        type=float,
        default=DEFAULT_WORD_BONUS,
        help=f"N-best word insertion bonus (default: {DEFAULT_WORD_BONUS:.2f})",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON transcription details",
    )


def _build_ear_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Transcribe Bangla WAV audio locally via Shobdo Ear ONNX.")
    _add_ear_arguments(p)
    return p


def _run_ear_command(a: argparse.Namespace) -> None:
    eng = EarONNX(
        a.model,
        threads=a.threads,
        nbest_lm=a.nbest_lm,
        lm_path=a.lm_path,
        lm_weight=a.lm_weight,
        word_bonus=a.word_bonus,
    )
    audio_bytes = a.audio.read_bytes()
    if getattr(a, "json", False):
        out = eng.transcribe(audio_bytes, beam_size=a.beam_size, return_details=True)
        print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(eng.transcribe(audio_bytes, beam_size=a.beam_size))


def main_ear(argv: list[str] | None = None) -> None:
    a = _build_ear_parser().parse_args(argv)
    _run_ear_command(a)


def main_read(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Extract Bangla text from an image locally via Shobdo Read ONNX.")
    p.add_argument("image", type=Path, help="Path to input image (PNG/JPEG/WebP)")
    p.add_argument("--models-dir", type=Path, default=Path("web/models"))
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args(argv)
    print(json.dumps(ReadONNX(a.models_dir, threads=a.threads).read_image(a.image), ensure_ascii=False, indent=2))


def main_bench(argv: list[str] | None = None) -> int:
    """Delegate to the Shobdo-Bench 8-axis runner (`shobdo-bench`)."""
    from bench.runner import main as _bench_main

    if argv is None:
        return _bench_main()
    old_argv = sys.argv
    sys.argv = ["shobdo-bench", *argv]
    try:
        return _bench_main()
    finally:
        sys.argv = old_argv


def _build_main_parser() -> argparse.ArgumentParser:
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
    p_sp.add_argument("--ssml", action="store_true")
    p_sp.add_argument("--threads", type=int, default=1)
    p_sp.add_argument("--output", "-o", type=Path, default=Path("shobdo_out.wav"))

    p_se = sub.add_parser("sense", help="Run Shobdo Sense neural text engine")
    p_se.add_argument("text")
    p_se.add_argument("--mode", choices=SENSE_MODES, default="<bn>")
    p_se.add_argument("--models-dir", type=Path, default=Path("web/models"))
    p_se.add_argument("--max-tokens", type=int, default=128)
    p_se.add_argument("--beam-size", type=int, default=1)
    p_se.add_argument("--stream", action="store_true")
    p_se.add_argument("--threads", type=int, default=1)

    p_ea = sub.add_parser("ear", help="Transcribe Bangla WAV via Shobdo Ear")
    _add_ear_arguments(p_ea)

    p_rd = sub.add_parser("read", help="Extract Bangla text from image via Shobdo Read")
    p_rd.add_argument("image", type=Path)
    p_rd.add_argument("--models-dir", type=Path, default=Path("web/models"))
    p_rd.add_argument("--threads", type=int, default=1)

    p_sv = sub.add_parser("serve", help="Start local OpenAI-compatible HTTP server (127.0.0.1)")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8080)
    p_sv.add_argument("--models-dir", type=Path, default=None, help="Directory of ONNX models to auto-load into ShobdoBackend")
    p_sv.add_argument("--threads", type=int, default=1, help="CPU threads per ONNX Runtime session")

    p_md = sub.add_parser("models", help="List or fetch registered Shobdo ONNX models")
    p_md.add_argument("--json", action="store_true")
    p_md.add_argument("--fetch", metavar="FAMILY:VARIANT", default=None, help="Download and SHA-256 verify a model bundle (e.g. voice:v2-lite-int8)")
    p_md.add_argument("--cache-dir", type=Path, default=None, help="Override local ModelHub cache directory")

    p_dr = sub.add_parser("doctor", help="Verify environment, SHA-256 model integrity, ONNX ops, and zero-dep probes")
    p_dr.add_argument("--models-dir", type=Path, default=None, help="Directory of local Shobdo ONNX models")
    p_dr.add_argument("--no-sha256", action="store_true", help="Skip SHA-256 verification for faster inspection")
    p_dr.add_argument("--no-onnx-ops", action="store_true", help="Skip pure-Python ONNX graph anatomy audit")
    p_dr.add_argument("--json", action="store_true", help="Output strict JSON diagnostic report")

    p_bn = sub.add_parser("bench", help="Run standardized local benchmarks (or forward verify/run to shobdo-bench)")
    p_bn.add_argument("--models-dir", type=Path, default=None, help="Directory of local Shobdo ONNX models")
    p_bn.add_argument("--threads", type=int, default=1, help="CPU threads per ONNX Runtime session")
    p_bn.add_argument("--repeats", type=int, default=3, help="Timed repeats per benchmark")
    p_bn.add_argument("--modalities", default="voice,sense,ear,read", help="Comma-separated modalities (voice,sense,ear,read)")
    p_bn.add_argument("--json", action="store_true", help="Output strict JSON benchmark report")
    p_bn.add_argument("bench_args", nargs=argparse.REMAINDER, help="Optional shobdo-bench args to forward (e.g. verify, run --axis 1)")

    p_dm = sub.add_parser("demo", help="Run an end-to-end deterministic Shobdo demonstration")
    p_dm.add_argument("--models-dir", type=Path, default=None, help="Directory of local Shobdo ONNX models")
    p_dm.add_argument("--text", default=DEFAULT_DEMO_TEXT, help="Bangla/mixed input text for the live demo")
    p_dm.add_argument("--json", action="store_true", help="Output strict JSON demo output")

    p_pr = sub.add_parser("profile", help="Audit ONNX invariants and run 1T/2T/4T CPU latency or manifest profile")
    p_pr.add_argument("--models-dir", type=Path, default=None, help="Directory of local Shobdo ONNX models")
    p_pr.add_argument("--threads", default="1,2,4", help="Comma-separated CPU thread counts (default: 1,2,4)")
    p_pr.add_argument("--repeats", type=int, default=3, help="Timed repeats per live ONNX benchmark")
    p_pr.add_argument(
        "--mode",
        choices=("auto", "live", "manifest"),
        default="auto",
        help="Execution mode: auto (live ORT if available else manifest), live, or manifest",
    )
    p_pr.add_argument("--no-sha256", action="store_true", help="Skip SHA-256 verification")
    p_pr.add_argument("--no-onnx-ops", action="store_true", help="Skip ONNX graph anatomy verification")
    p_pr.add_argument("--json", action="store_true", help="Output strict finite JSON profile report")
    p_pr.add_argument("--output", "-o", type=Path, default=None, help="Optional output file path")

    return parser


def _load_profile_suite_module():
    try:
        return importlib.import_module("benchmarks.profile_onnx_suite")
    except ImportError:
        script_path = Path(__file__).resolve().parents[1] / "benchmarks" / "profile_onnx_suite.py"
        if not script_path.is_file():
            raise FileNotFoundError(f"Profiling harness not found: {script_path}")
        spec = importlib.util.spec_from_file_location("shobdo_profile_onnx_suite", script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load profiling harness from {script_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def main(argv: list[str] | None = None) -> None:
    """Unified Shobdo v1.0 CLI (`shobdo speak|sense|ear|read|phonology|serve|models|doctor|bench|demo|profile`)."""
    args = _build_main_parser().parse_args(argv)
    if args.cmd == "phonology":
        tr = Phonology.trace(args.text)
        print(json.dumps(tr, ensure_ascii=False, indent=2) if args.json else " ".join(tr["symbols"]))
    elif args.cmd == "speak":
        out = VoiceONNX(args.model, threads=args.threads).speak_to_wav(
            args.text, args.output, voice=args.voice, speed=args.speed, ssml=True if args.ssml else None
        )
        print(f"Wrote 24 kHz WAV -> {out}")
    elif args.cmd == "sense":
        eng = SenseONNX(args.models_dir, threads=args.threads)
        if args.stream:
            print(eng.run_stream(args.text, mode=args.mode, max_new_tokens=args.max_tokens, beam_size=args.beam_size).text)
        else:
            print(eng.run(args.text, mode=args.mode, max_new_tokens=args.max_tokens, beam_size=args.beam_size))
    elif args.cmd == "ear":
        _run_ear_command(args)
    elif args.cmd == "read":
        print(json.dumps(ReadONNX(args.models_dir, threads=args.threads).read_image(args.image), ensure_ascii=False, indent=2))
    elif args.cmd == "serve":
        backend = _load_backend_from_dir(args.models_dir, threads=args.threads)
        srv = create_server(args.host, args.port, backend=backend, models_dir=args.models_dir)
        loaded = [name for name, eng in (("voice", backend.voice), ("sense", backend.sense), ("ear", backend.ear), ("read", backend.read)) if eng is not None]
        print(f"Shobdo local server listening on http://{args.host}:{args.port} (loaded: {', '.join(loaded) or 'none'})")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
    elif args.cmd == "models":
        hub = ModelHub(cache_dir=args.cache_dir)
        if args.fetch:
            if ":" not in args.fetch:
                raise SystemExit("error: --fetch expects FAMILY:VARIANT (e.g. voice:v2-lite-int8)")
            fam, var = args.fetch.split(":", 1)
            paths = [str(p) for p in hub.ensure_bundle(fam, var)]
            print(json.dumps({"family": fam, "variant": var, "files": paths}, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(hub.list_models(), ensure_ascii=False, indent=2))
    elif args.cmd == "doctor":
        report = run_doctor(
            args.models_dir,
            verify_sha256=not args.no_sha256,
            check_onnx_ops=not args.no_onnx_ops,
            json_output=args.json,
        )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(format_doctor_report(report))
        if report["status"] == "error":
            raise SystemExit(1)
    elif args.cmd == "bench":
        if args.bench_args:
            rc = main_bench(args.bench_args)
            if rc:
                raise SystemExit(rc)
        else:
            report = run_benchmark(
                args.models_dir,
                threads=args.threads,
                repeats=args.repeats,
                modalities=args.modalities,
                json_output=args.json,
            )
            if args.json:
                print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                print(format_benchmark_report(report))
    elif args.cmd == "demo":
        report = run_demo(args.models_dir, text=args.text, json_output=args.json)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(format_demo_report(report))
    elif args.cmd == "profile":
        prof_mod = _load_profile_suite_module()
        try:
            report = prof_mod.run_onnx_suite_profile(
                args.models_dir,
                threads=args.threads,
                repeats=args.repeats,
                mode=args.mode,
                verify_sha256=not args.no_sha256,
                check_onnx_ops=not args.no_onnx_ops,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        if args.json:
            rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        else:
            rendered = prof_mod.format_profile_markdown(report)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered if rendered.endswith("\n") else rendered + "\n", encoding="utf-8")
        print(rendered, end="" if rendered.endswith("\n") else "\n")
        if report["status"] == "error":
            raise SystemExit(1)
