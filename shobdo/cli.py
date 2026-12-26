"""Command-line entrypoints for Shobdo (`shobdo`, `shobdo-phonology`, `shobdo-voice`, `shobdo-sense`, `shobdo-ear`, `shobdo-read`, `shobdo-bench`)."""

from __future__ import annotations

import argparse, importlib, importlib.util, json, sys
from pathlib import Path
from typing import Any
from . import EarONNX, ModelHub, Phonology, ReadONNX, SenseONNX, VoiceONNX
from .doctor import DEFAULT_DEMO_TEXT, format_benchmark_report, format_demo_report, format_doctor_report, run_benchmark, run_demo, run_doctor
from .ear import DEFAULT_LM_WEIGHT, DEFAULT_WORD_BONUS
from .server import ShobdoBackend, create_server

SENSE_MODES: tuple[str, ...] = ("<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>")
_J = lambda obj: json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)

def _load_backend_from_dir(models_dir: Path | None, threads: int = 1) -> ShobdoBackend:
    """Auto-load available VoiceONNX, SenseONNX, EarONNX, and ReadONNX engines from models_dir."""
    if models_dir is None: return ShobdoBackend()
    if not (mdir := Path(models_dir)).is_dir(): raise FileNotFoundError(f"Models directory does not exist: {mdir}")
    backend = ShobdoBackend(models_dir=mdir.resolve())
    def _try(name: str, fn):
        try: return fn()
        except Exception as exc: print(f"[shobdo serve] warning: failed to load {name} from {mdir}: {exc}", file=sys.stderr); return None
    vc = [mdir / f for f in ("shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-pro-int8.onnx", "shobdo-voice-v0.1.onnx", "shobdo-voice-lite-v0.1.onnx")] + sorted(mdir.glob("shobdo-voice*.onnx"))
    if (vp := next((p for p in vc if p.is_file() and p.with_suffix(".json").is_file()), None)) is not None: backend.voice = _try("VoiceONNX", lambda: VoiceONNX(vp, threads=threads))
    if (sm := mdir / "shobdo-sense-meta.json").is_file() and (mdir / "shobdo-sense-tokenizer.json").is_file():
        backend.sense = _try("SenseONNX", lambda: SenseONNX(mdir, threads=threads) if ((m := json.loads(sm.read_text(encoding="utf-8"))) and (mdir / str(m.get("encoder_file", ""))).is_file() and (mdir / str(m.get("decoder_file", ""))).is_file()) else None)
    if (ep := next((p for p in [mdir / "shobdo-ear-fc22-int8.onnx", *sorted(mdir.glob("shobdo-ear*.onnx"))] if p.is_file()), None)) is not None: backend.ear = _try("EarONNX", lambda: EarONNX(ep, threads=threads))
    def _load_read():
        rm = json.loads(rp.read_text(encoding="utf-8")) if (rp := mdir / "shobdo-read-meta.json").is_file() else {}
        return ReadONNX(mdir, threads=threads) if ((mdir / str(rm.get("det_file", "shobdo-read-det-int8.onnx"))).is_file() and (mdir / str(rm.get("rec_file", "shobdo-read-rec-int8.onnx"))).is_file()) else None
    backend.read = _try("ReadONNX", _load_read)
    return backend

def _add_opts(p: argparse.ArgumentParser, opts: tuple[tuple, ...]) -> argparse.ArgumentParser:
    for flags, kw in opts: p.add_argument(*(flags if isinstance(flags, tuple) else (flags,)), **kw)
    return p

def _parse(desc: str, text_help: str, *opts: tuple, argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=desc); p.add_argument("text", help=text_help)
    return _add_opts(p, opts).parse_args(argv)

_EAR_OPTS = (
    ("audio", {"type": Path, "help": "Path to input WAV audio"}), ("--model", {"type": Path, "default": Path("web/models/shobdo-ear-fc22-int8.onnx")}),
    ("--beam-size", {"type": int, "default": 8}), ("--threads", {"type": int, "default": 1}),
    ("--nbest-lm", {"action": "store_true", "help": "Enable opt-in N-best bigram LM rescoring (EXP-EAR-006)"}),
    ("--lm-path", {"type": Path, "default": None, "help": "Path to shobdo-ear-lm-v1.json (auto-discovered if omitted)"}),
    ("--lm-weight", {"type": float, "default": DEFAULT_LM_WEIGHT, "help": f"N-best LM score weight (default: {DEFAULT_LM_WEIGHT:.2f})"}),
    ("--word-bonus", {"type": float, "default": DEFAULT_WORD_BONUS, "help": f"N-best word insertion bonus (default: {DEFAULT_WORD_BONUS:.2f})"}),
    ("--json", {"action": "store_true", "help": "Output structured JSON transcription details"}),
)
_CLEAR_OPTS = (
    ("audio", {"nargs": "?", "type": Path, "default": None, "help": "Optional noisy 16 kHz input WAV path"}),
    (("-o", "--output"), {"type": Path, "default": None, "help": "Optional enhanced WAV output path"}),
    ("--model", {"type": Path, "default": None, "help": "Optional Clear ONNX file or directory"}), ("--threads", {"type": int, "default": 1}),
    ("--fallback", {"action": "store_true", "help": "Force zero-dep pure-Python fallback mode"}), ("--json", {"action": "store_true", "help": "Output strict JSON report"}),
)
_ECHO_OPTS = (
    ("audio", {"nargs": "?", "type": Path, "default": None, "help": "Optional input WAV path"}),
    ("--compare", {"type": Path, "default": None, "help": "Optional second WAV path for speaker verification"}),
    ("--diarize", {"action": "store_true", "help": "Run speaker turn diarization"}), ("--dim", {"type": int, "default": 192, "choices": (64, 128, 192)}),
    ("--model", {"type": Path, "default": None, "help": "Optional Echo ONNX file or directory"}), ("--threads", {"type": int, "default": 1}),
    ("--fallback", {"action": "store_true", "help": "Force zero-dep pure-Python fallback mode"}), ("--json", {"action": "store_true", "help": "Output strict JSON report"}),
)
_BRIDGE_OPTS = (
    ("text", {"nargs": "?", "default": None, "help": "Optional input text to encode into Platonic space"}),
    ("--audio", {"type": Path, "default": None, "help": "Optional WAV file to encode"}), ("--image", {"type": Path, "default": None, "help": "Optional image file to encode"}),
    ("--models-dir", {"type": Path, "default": None, "help": "Optional Bridge models directory"}), ("--dim", {"type": int, "default": 384, "choices": (64, 128, 256, 384)}),
    ("--binary", {"action": "store_true"}), ("--threads", {"type": int, "default": 1}), ("--fallback", {"action": "store_true", "help": "Force zero-dep pure-Python fallback mode"}),
)
_OMNI_OPTS = (
    ("--models-dir", {"type": Path, "default": Path("web/models"), "help": "Directory containing Shobdo ONNX models"}),
    ("--threads", {"type": int, "default": 1}),
    ("--verify", {"action": "store_true", "help": "Eagerly load and verify live ONNX engines via ShobdoOmni"}),
    ("--modalities", {"default": None, "help": "Optional comma-separated subset of modalities to inspect or verify"}),
    ("--fallback", {"action": "store_true", "help": "Allow fallback mode for optional modalities when ONNX weights are absent"}),
    ("--json", {"action": "store_true", "help": "Output structured JSON report"}),
)
_VIBE_OPTS = (
    ("text", {"nargs": "?", "default": None, "help": "Optional Bangla/Banglish/English text to analyze"}),
    ("--models-dir", {"type": Path, "default": None, "help": "Optional Vibe models directory or ONNX path"}),
    ("--threads", {"type": int, "default": 1}),
    ("--fallback", {"action": "store_true", "help": "Force zero-dep pure-Python lexical fallback mode"}),
    ("--json", {"action": "store_true", "help": "Output strict JSON report"}),
)
_RANK_OPTS = (
    ("query", {"nargs": "?", "default": None, "help": "Optional search query to rerank against --docs"}),
    ("--docs", {"nargs": "+", "default": None, "help": "Candidate document strings to rerank"}),
    ("--top-k", {"type": int, "default": 10, "help": "Number of top-ranked documents to return"}),
    ("--models-dir", {"type": Path, "default": None, "help": "Optional Rank models directory or ONNX path"}),
    ("--threads", {"type": int, "default": 1}),
    ("--fallback", {"action": "store_true", "help": "Force zero-dep pure-Python fallback mode"}),
    ("--json", {"action": "store_true", "help": "Output strict JSON report"}),
)
_PIPELINE_OPTS = (
    ("pipeline", {"choices": ("voice-agent", "rag", "doc-intel", "call-audit"), "help": "Compound super-pipeline to run"}),
    ("--audio", {"type": Path, "default": None, "help": "Optional WAV file for voice-agent / call-audit"}),
    ("--image", {"type": Path, "default": None, "help": "Optional image file for doc-intel"}),
    ("--text", {"default": None, "help": "Optional input text for doc-intel or rag"}),
    ("--query", {"default": None, "help": "Query string for rag pipeline"}),
    ("--docs", {"nargs": "+", "default": None, "help": "Candidate documents for rag pipeline"}),
    ("--top-k", {"type": int, "default": 5}),
    ("--mode", {"default": None, "help": "Optional Sense mode override"}),
    ("--voice", {"default": "bd_female", "help": "Voice speaker for voice-agent"}),
    ("--synthesize", {"action": "store_true", "help": "Synthesize response audio in voice-agent"}),
    ("--max-speakers", {"type": int, "default": 6, "help": "Max speakers for call-audit"}),
    ("--models-dir", {"type": Path, "default": Path("web/models")}),
    ("--threads", {"type": int, "default": 1}),
    ("--fallback", {"action": "store_true", "help": "Prefer fallback mode for optional modalities"}),
    ("--json", {"action": "store_true", "help": "Output strict JSON report"}),
)

_add_ear_arguments, _add_clear_arguments, _add_echo_arguments, _add_bridge_arguments, _add_vibe_arguments, _add_rank_arguments = (
    lambda p, o=o: _add_opts(p, o)
    for o in (_EAR_OPTS, _CLEAR_OPTS, _ECHO_OPTS, _BRIDGE_OPTS, _VIBE_OPTS, _RANK_OPTS)
)
def _build_ear_parser(): return _add_opts(argparse.ArgumentParser(description="Transcribe Bangla WAV audio locally via Shobdo Ear ONNX."), _EAR_OPTS)

def _run_ear_command(a: argparse.Namespace) -> None:
    eng = EarONNX(a.model, threads=a.threads, nbest_lm=a.nbest_lm, lm_path=a.lm_path, lm_weight=a.lm_weight, word_bonus=a.word_bonus)
    raw = a.audio.read_bytes()
    print(_J(eng.transcribe(raw, beam_size=a.beam_size, return_details=True)) if getattr(a, "json", False) else eng.transcribe(raw, beam_size=a.beam_size))

def main_phonology(argv: list[str] | None = None) -> None:
    a = _parse("Inspect deterministic Bengali phonological rules.", "Bangla text to analyze", ("--json", {"action": "store_true", "help": "Output structured JSON trace"}), argv=argv)
    tr = Phonology.trace(a.text)
    if a.json: print(json.dumps(tr, ensure_ascii=False, indent=2)); return
    print("Symbols:", " ".join(tr["symbols"]))
    for w in tr["words"]: print(f"{'*' if w['changed'] else ' '} {w['word']:<14} naive={' '.join(w['naive']):<18} phon={' '.join(w['phonological']):<18} [{'; '.join(r['detail'] for r in w['rules']) or 'direct'}]")

def main_voice(argv: list[str] | None = None) -> None:
    a = _parse("Synthesize 24 kHz Bangla WAV locally via Shobdo Voice ONNX.", "Bangla text to speak", ("--model", {"type": Path, "default": Path("web/models/shobdo-voice-v0.1.onnx")}), ("--voice", {"default": "female"}), ("--speed", {"type": float, "default": 1.0}), ("--ssml", {"action": "store_true"}), ("--threads", {"type": int, "default": 1}), (("--output", "-o"), {"type": Path, "default": Path("shobdo_out.wav")}), argv=argv)
    print(f"Wrote 24 kHz WAV -> {VoiceONNX(a.model, threads=a.threads).speak_to_wav(a.text, a.output, voice=a.voice, speed=a.speed, ssml=True if a.ssml else None)}")

def main_sense(argv: list[str] | None = None) -> None:
    a = _parse("Run Shobdo Sense split INT8 ONNX locally on CPU.", "Input text", ("--mode", {"choices": SENSE_MODES, "default": "<bn>"}), ("--models-dir", {"type": Path, "default": Path("web/models")}), ("--max-tokens", {"type": int, "default": 128}), ("--beam-size", {"type": int, "default": 1}), ("--stream", {"action": "store_true"}), ("--threads", {"type": int, "default": 1}), argv=argv)
    eng = SenseONNX(a.models_dir, threads=a.threads)
    print(eng.run_stream(a.text, mode=a.mode, max_new_tokens=a.max_tokens, beam_size=a.beam_size).text if a.stream else eng.run(a.text, mode=a.mode, max_new_tokens=a.max_tokens, beam_size=a.beam_size))

def main_ear(argv: list[str] | None = None) -> None: _run_ear_command(_build_ear_parser().parse_args(argv))

def main_read(argv: list[str] | None = None) -> None:
    a = _add_opts(argparse.ArgumentParser(description="Extract Bangla text from an image locally via Shobdo Read ONNX."), (("image", {"type": Path}), ("--models-dir", {"type": Path, "default": Path("web/models")}), ("--threads", {"type": int, "default": 1}))).parse_args(argv)
    print(json.dumps(ReadONNX(a.models_dir, threads=a.threads).read_image(a.image), ensure_ascii=False, indent=2))

def main_bench(argv: list[str] | None = None) -> int:
    """Delegate to the Shobdo-Bench runner (`shobdo-bench`)."""
    from bench.runner import main as _bench_main
    if argv is None: return _bench_main()
    old_argv = sys.argv; sys.argv = ["shobdo-bench", *argv]
    try: return _bench_main()
    finally: sys.argv = old_argv

def _run_clear_command(args: argparse.Namespace) -> dict:
    from . import write_pcm16_wav; from .clear import ClearONNX; from .ear import _decode_audio_input
    from shobdo_clear.config import ClearConfig, estimate_clear_int8_bytes, estimate_clear_param_count
    if args.audio is not None:
        samples, sr = _decode_audio_input(args.audio); eng = ClearONNX(model_path=args.model, threads=args.threads, fallback_mode=True if (args.fallback or args.model is None) else None)
        out_samples = eng.enhance_pcm(samples, sample_rate=sr)
        return {"status": "ok", "mode": "fallback" if eng.fallback_mode else "onnx", "audio": str(args.audio), "output_wav": str(write_pcm16_wav(args.output, out_samples, sample_rate=sr)) if args.output is not None else None, "sample_rate": sr, "num_samples": len(out_samples)}
    cfg = ClearConfig()
    return {"status": "ok", "mode": "inspect", "config": cfg.to_dict() if hasattr(cfg, "to_dict") else {"sample_rate": cfg.sample_rate, "n_fft": cfg.n_fft}, "estimated_params": estimate_clear_param_count(cfg), "estimated_int8_bytes": estimate_clear_int8_bytes(cfg)}

def _run_echo_command(args: argparse.Namespace) -> dict:
    from .echo import EchoONNX; from .ear import _decode_audio_input
    from shobdo_echo.config import EchoConfig, estimate_echo_int8_bytes, estimate_echo_param_count
    if args.audio is not None:
        samples, sr = _decode_audio_input(args.audio); eng = EchoONNX(model_path=args.model, threads=args.threads, fallback_mode=True if (args.fallback or args.model is None) else None)
        mode = "fallback" if eng.fallback_mode else "onnx"
        if args.compare is not None: return {"status": "ok", "mode": mode, "verify": eng.verify(samples, _decode_audio_input(args.compare)[0], sample_rate=sr, dim=args.dim)}
        if args.diarize: return {"status": "ok", "mode": mode, "turns": eng.diarize_audio(samples, sample_rate=sr, dim=args.dim)}
        return {"status": "ok", "mode": mode, "dim": args.dim, "embedding": eng.embed_audio(samples, sample_rate=sr, dim=args.dim)}
    cfg = EchoConfig()
    return {"status": "ok", "mode": "inspect", "config": cfg.to_dict() if hasattr(cfg, "to_dict") else {"sample_rate": cfg.sample_rate, "d_model": cfg.d_model}, "estimated_params": estimate_echo_param_count(cfg), "estimated_int8_bytes": estimate_echo_int8_bytes(cfg)}

def _bridge_encode_image_bytes(eng: Any, raw_bytes: bytes, *, dim: int) -> list[float]:
    import io as _io
    try:
        from PIL import Image as _PILImage
        with _PILImage.open(_io.BytesIO(raw_bytes)) as im: return eng.encode_image([im], dim=dim)[0]
    except Exception: return eng.encode_image([[[float(b) / 255.0 for b in raw_bytes[:24]] or [0.0] * 24] * 24], dim=dim)[0]

def _run_bridge_command(args: argparse.Namespace) -> dict:
    from .bridge import BridgeONNX; from .ear import _decode_audio_input
    from shobdo_bridge.config import BridgeConfig, estimate_bridge_int8_bytes, estimate_bridge_param_counts
    eng = BridgeONNX(models_dir=args.models_dir, threads=args.threads, fallback_mode=True if (args.fallback or args.models_dir is None) else None)
    for mod, src, fn in (
        ("audio", args.audio, lambda: eng.encode_audio([_decode_audio_input(args.audio)[0]], sample_rate=_decode_audio_input(args.audio)[1], dim=args.dim)[0]),
        ("image", args.image, lambda: _bridge_encode_image_bytes(eng, args.image.read_bytes(), dim=args.dim)),
        ("text", args.text, lambda: eng.encode_text([args.text], dim=args.dim)[0]),
    ):
        if src is not None: vec = fn(); return {"status": "ok", "modality": mod, "dim": args.dim, "binary": bool(args.binary), "fallback_mode": eng.fallback_mode, "embedding": eng.binarize(vec).hex() if args.binary else vec}
    cfg = BridgeConfig()
    return {"status": "ok", "mode": "inspect", "config": cfg.to_dict() if hasattr(cfg, "to_dict") else {"d_model": cfg.d_model}, "estimated_params": estimate_bridge_param_counts(cfg), "estimated_int8_bytes": estimate_bridge_int8_bytes(cfg)}

def main_clear(argv: list[str] | None = None) -> None: print(_J(_run_clear_command(_add_clear_arguments(argparse.ArgumentParser(description="Denoise Bangla speech WAV locally via Shobdo Clear v1.0.")).parse_args(argv))))
def main_echo(argv: list[str] | None = None) -> None: print(_J(_run_echo_command(_add_echo_arguments(argparse.ArgumentParser(description="Speaker verification & diarization via Shobdo Echo v1.0.")).parse_args(argv))))
def main_bridge(argv: list[str] | None = None) -> None: print(_J(_run_bridge_command(_add_bridge_arguments(argparse.ArgumentParser(description="Tri-modal Audio-Vision-Text Platonic encoder via Shobdo Bridge v1.0.")).parse_args(argv))))

def _run_vibe_command(args: argparse.Namespace) -> dict:
    from shobdo_vibe import VibeConfig, VibeONNX, estimate_vibe_int8_bytes, estimate_vibe_param_count
    if args.text is not None:
        eng = VibeONNX(model_or_dir=args.models_dir, threads=args.threads, fallback_mode=True if (args.fallback or args.models_dir is None) else None)
        return {"status": "ok", "mode": "fallback" if eng.fallback_mode else "onnx", "text": args.text, **eng.analyze(args.text)}
    cfg = VibeConfig()
    return {"status": "ok", "mode": "inspect", "config": cfg.to_dict(), "estimated_params": estimate_vibe_param_count(cfg), "estimated_int8_bytes": estimate_vibe_int8_bytes(cfg)}

def _run_rank_command(args: argparse.Namespace) -> dict:
    from shobdo_rank import RankConfig, RankONNX, estimate_rank_int8_bytes, estimate_rank_param_count
    if args.query is not None:
        eng = RankONNX(model_or_dir=args.models_dir, threads=args.threads, fallback_mode=True if (args.fallback or args.models_dir is None) else None)
        docs = list(args.docs or [])
        return {"status": "ok", "mode": "fallback" if eng.fallback_mode else "onnx", "query": args.query, "top_k": int(args.top_k), "results": eng.rerank(args.query, docs, top_k=args.top_k)}
    cfg = RankConfig()
    return {"status": "ok", "mode": "inspect", "config": cfg.to_dict(), "estimated_params": estimate_rank_param_count(cfg), "estimated_int8_bytes": estimate_rank_int8_bytes(cfg)}

def _run_pipeline_command(args: argparse.Namespace) -> dict:
    from .omni import ShobdoOmni
    omni = ShobdoOmni(args.models_dir, threads=args.threads, fallback_mode=True if args.fallback else None)
    kind = args.pipeline
    if kind == "voice-agent":
        audio_in: Any = args.audio if args.audio is not None else (args.text if args.text is not None else [0.0] * 1600)
        res = omni.voice_agent(audio_in, mode=args.mode or "<bn>", voice=args.voice, synthesize=bool(args.synthesize))
        return {"status": "ok", **res}
    if kind == "rag":
        res = omni.rag_answer(args.query or args.text or "", list(args.docs or []), top_k=args.top_k, mode=args.mode or "<fix>")
        return {"status": "ok", **res}
    if kind == "doc-intel":
        src: Any = args.image if args.image is not None else (args.text or "")
        res = omni.document_intelligence(src, mode=args.mode or "<fix>")
        return {"status": "ok", **res}
    if kind == "call-audit":
        audio_in = args.audio if args.audio is not None else [0.0] * 8000
        res = omni.call_center_audit(audio_in, max_speakers=args.max_speakers)
        return {"status": "ok", **res}
    raise SystemExit(f"error: unknown pipeline {kind!r}")

def main_vibe(argv: list[str] | None = None) -> None: print(_J(_run_vibe_command(_add_vibe_arguments(argparse.ArgumentParser(description="Analyze Bangla/Banglish sentiment, emotion, register & urgency via Shobdo Vibe v1.0.")).parse_args(argv))))
def main_rank(argv: list[str] | None = None) -> None: print(_J(_run_rank_command(_add_rank_arguments(argparse.ArgumentParser(description="Rerank Bangla/Banglish/English documents via Shobdo Rank v1.0.")).parse_args(argv))))

def _load_profile_suite_module():
    try: return importlib.import_module("benchmarks.profile_onnx_suite")
    except ImportError:
        if not (p := Path(__file__).resolve().parents[1] / "benchmarks" / "profile_onnx_suite.py").is_file(): raise FileNotFoundError(f"Profiling harness not found: {p}")
        spec = importlib.util.spec_from_file_location("shobdo_profile_onnx_suite", p)
        if spec is None or spec.loader is None: raise ImportError(f"Unable to load profiling harness from {p}")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def _run_pulse_command(args: argparse.Namespace) -> dict:
    from shobdo_pulse import PulseConfig, PulseONNX, estimate_pulse_int8_bytes, estimate_pulse_param_count
    if args.audio is not None:
        from .ear import _decode_audio_input
        samples, sr = _decode_audio_input(args.audio); eng = PulseONNX(model_path=args.model, threads=args.threads, fallback_mode=bool(args.fallback or args.model is None))
        return {"status": "ok", "mode": "fallback" if eng.fallback_mode else "onnx", "audio": str(args.audio), "sample_rate": sr, "num_samples": len(samples), "segments": eng.detect_speech_segments(samples, sample_rate=sr)}
    cfg = PulseConfig()
    return {"status": "ok", "config": {k: getattr(cfg, k) for k in ("sample_rate", "frame_ms", "n_fft", "n_mels", "d_model", "n_blocks", "gru_hidden", "n_accent_classes")}, "estimated_params": estimate_pulse_param_count(cfg), "estimated_int8_bytes": estimate_pulse_int8_bytes(cfg)}

def _run_duplex_command(args: argparse.Namespace) -> dict:
    import math as _math
    from .duplex import DuplexConfig, ShobdoDuplexEngine
    cfg = DuplexConfig(voice=args.voice, speed=args.speed, sense_mode=None if str(args.sense_mode).strip().lower() == "none" else str(args.sense_mode))
    if args.barge_in_test:
        eng = ShobdoDuplexEngine(config=cfg, asr_fn=lambda _p, _sr: "আমি বাংলায় গান গাই", sense_fn=lambda t, _m: t, tts_fn=lambda _t, _v, _sp: ([0.02 * _math.sin(2.0 * _math.pi * 220.0 * i / 24000.0) for i in range(4800)], 24000), barge_in_probe_fn=lambda ci: [0.25 * _math.sin(2.0 * _math.pi * 260.0 * i / 16000.0) for i in range(3200)] if ci == 0 else None)
        turns = eng.stream_session([[0.25 * _math.sin(2.0 * _math.pi * 220.0 * i / 16000.0) for i in range(4800)], [0.0] * 9600], sample_rate=16000, flush_tail=True)
        return {"status": "ok", "mode": "barge_in_test", "config": cfg.to_dict(), "turns": [t.to_dict(include_audio=False) for t in turns], "barge_in_events": list(eng.barge_in_events)}
    if args.audio is not None:
        from .ear import _decode_audio_input
        samples, sr = _decode_audio_input(args.audio); be = _load_backend_from_dir(args.models_dir, threads=args.threads) if args.models_dir else ShobdoBackend()
        eng = ShobdoDuplexEngine(config=cfg, ear=be.ear, sense=be.sense, voice=be.voice, asr_fn=None if be.ear else (lambda _p, _sr: ""), tts_fn=None if be.voice else (lambda _t, _v, _sp: ((), cfg.output_sample_rate)))
        turns = eng.stream_session([samples, [0.0] * int(cfg.input_sample_rate * 0.6)], sample_rate=sr, flush_tail=True)
        return {"status": "ok", "mode": "audio", "audio": str(args.audio), "sample_rate": sr, "num_samples": len(samples), "turns": [t.to_dict(include_audio=False) for t in turns]}
    return {"status": "ok", "mode": "inspect", "config": cfg.to_dict()}

def _run_omni_command(args: argparse.Namespace) -> dict:
    from .omni import ALL_MODALITIES, ShobdoOmni
    fb = True if args.fallback else False
    omni = ShobdoOmni(args.models_dir, threads=args.threads, fallback_mode=fb)
    health = omni.health()
    onnx_available = sum(1 for m in health["modalities"].values() if m == "onnx")
    if args.modalities:
        requested = tuple(dict.fromkeys(m.strip().lower() for m in str(args.modalities).split(",") if m.strip()))
        for mod in requested:
            if mod not in ALL_MODALITIES:
                raise SystemExit(f"error: unknown modality {mod!r}; expected subset of {ALL_MODALITIES}")
    else:
        requested = ALL_MODALITIES
    if args.verify:
        verified: dict[str, dict[str, Any]] = {}
        all_ok = True
        for mod in requested:
            try:
                eng = omni.get(mod)
                verified[mod] = {"ok": True, "mode": "fallback" if getattr(eng, "fallback_mode", False) else "onnx"}
            except Exception as exc:
                all_ok = False
                verified[mod] = {"ok": False, "mode": "error", "error": str(exc)}
        return {"status": "ok" if all_ok else "error", "mode": "verify", **omni.health(), "onnx_available": onnx_available, "verified": verified}
    return {"status": "ok", "mode": "inspect", **health, "onnx_available": onnx_available, "requested_modalities": list(requested)}

_SUBCMDS: dict[str, tuple[str, dict[str, Any], tuple[tuple, ...]]] = {
    "phonology": ("Inspect Bengali phonological rules", {}, (("text", {}), ("--json", {"action": "store_true"}))),
    "speak": ("Synthesize 24 kHz Bangla WAV", {}, (("text", {}), ("--model", {"type": Path, "default": Path("web/models/shobdo-voice-v0.1.onnx")}), ("--voice", {"default": "female"}), ("--speed", {"type": float, "default": 1.0}), ("--ssml", {"action": "store_true"}), ("--threads", {"type": int, "default": 1}), (("--output", "-o"), {"type": Path, "default": Path("shobdo_out.wav")}))),
    "sense": ("Run Shobdo Sense neural text engine", {}, (("text", {}), ("--mode", {"choices": SENSE_MODES, "default": "<bn>"}), ("--models-dir", {"type": Path, "default": Path("web/models")}), ("--max-tokens", {"type": int, "default": 128}), ("--beam-size", {"type": int, "default": 1}), ("--stream", {"action": "store_true"}), ("--threads", {"type": int, "default": 1}))),
    "ear": ("Transcribe Bangla WAV via Shobdo Ear", {}, _EAR_OPTS),
    "transcribe": ("Transcribe Bangla audio offline via Shobdo v3 (mobile/flagship CT2 INT8)", {}, (("audio", {"nargs": "?", "type": Path, "default": None, "help": "Path to audio file (.wav, .mp3, .ogg, .m4a, .webm)"}), ("--model", {"choices": ("mobile", "flagship"), "default": "mobile", "help": "Model tier (default: mobile 244M)"}), ("--beam-size", {"type": int, "default": 4}), ("--no-vad", {"action": "store_true", "help": "Disable Silero VAD filtering"}), ("--srt", {"action": "store_true", "help": "Output SRT subtitles instead of plain text"}), ("--dry-run", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
    "read": ("Extract Bangla text from image via Shobdo Read", {}, (("image", {"type": Path}), ("--models-dir", {"type": Path, "default": Path("web/models")}), ("--threads", {"type": int, "default": 1}))),
    "serve": ("Start local OpenAI-compatible HTTP server (127.0.0.1)", {}, (("--host", {"default": "127.0.0.1"}), ("--port", {"type": int, "default": 8080}), ("--models-dir", {"type": Path, "default": None}), ("--threads", {"type": int, "default": 1}))),
    "models": ("List or fetch registered Shobdo ONNX models", {}, (("--json", {"action": "store_true"}), ("--fetch", {"metavar": "FAMILY:VARIANT", "default": None}), ("--cache-dir", {"type": Path, "default": None}))),
    "doctor": ("Verify environment, SHA-256 model integrity, ONNX ops, and zero-dep probes", {}, (("--models-dir", {"type": Path, "default": None}), ("--no-sha256", {"action": "store_true"}), ("--no-onnx-ops", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
    "bench": ("Run standardized local benchmarks (or forward verify/run to shobdo-bench)", {}, (("--models-dir", {"type": Path, "default": None}), ("--threads", {"type": int, "default": 1}), ("--repeats", {"type": int, "default": 3}), ("--modalities", {"default": "voice,sense,ear,read"}), ("--json", {"action": "store_true"}), ("bench_args", {"nargs": argparse.REMAINDER}))),
    "demo": ("Run an end-to-end deterministic Shobdo demonstration", {}, (("--models-dir", {"type": Path, "default": None}), ("--text", {"default": DEFAULT_DEMO_TEXT}), ("--json", {"action": "store_true"}))),
    "profile": ("Audit ONNX invariants and run 1T/2T/4T CPU latency or manifest profile", {}, (("--models-dir", {"type": Path, "default": None}), ("--threads", {"default": "1,2,4"}), ("--repeats", {"type": int, "default": 3}), ("--mode", {"choices": ("auto", "live", "manifest"), "default": "auto"}), ("--no-sha256", {"action": "store_true"}), ("--no-onnx-ops", {"action": "store_true"}), ("--json", {"action": "store_true"}), (("--output", "-o"), {"type": Path, "default": None}))),
    "mcp": ("Run zero-dep offline Bangla AI MCP server (stdio JSON-RPC)", {"add_help": False}, (("mcp_args", {"nargs": argparse.REMAINDER}),)),
    "batch": ("Run resumable offline folder/JSONL batch engine", {"add_help": False}, (("batch_args", {"nargs": argparse.REMAINDER}),)),
    "pulse": ("Run or inspect Shobdo Pulse v1.0 (<500 KB) streaming VAD & accent estimator", {}, (("audio", {"nargs": "?", "type": Path, "default": None}), ("--model", {"type": Path, "default": None}), ("--threads", {"type": int, "default": 1}), ("--fallback", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
    "duplex": ("Run or inspect Shobdo full-duplex Bangla Voice-to-Voice pipeline", {}, (("audio", {"nargs": "?", "type": Path, "default": None}), ("--models-dir", {"type": Path, "default": None}), ("--voice", {"default": "bd_female"}), ("--speed", {"type": float, "default": 1.0}), ("--sense-mode", {"default": "auto"}), ("--threads", {"type": int, "default": 1}), ("--barge-in-test", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
    "embed": ("Encode Bangla/Banglish text via Shobdo Embed Matryoshka ONNX", {}, (("text", {}), ("--models-dir", {"type": Path, "default": Path("web/models")}), ("--dim", {"type": int, "default": 384, "choices": (64, 128, 256, 384)}), ("--binary", {"action": "store_true"}), ("--threads", {"type": int, "default": 1}))),
    "rag": ("Query a saved Shobdo Hybrid BM25+Dense RAG index", {}, (("query", {}), ("--index", {"type": Path, "required": True}), ("--top-k", {"type": int, "default": 5}), ("--dim", {"type": int, "default": 384, "choices": (64, 128, 256, 384)}), ("--mode", {"choices": ("hybrid", "dense", "bm25", "binary"), "default": "hybrid"}))),
    "guard": ("Scan or PII-redact Bangla/Banglish text via Shobdo Guard", {}, (("text", {}), ("--models-dir", {"type": Path, "default": Path("web/models")}), ("--redact", {"action": "store_true"}), ("--threads", {"type": int, "default": 1}))),
    "doc-extract": ("Extract structured BD/IN NID, KYC, or Invoice JSON from text/lines", {}, (("text_or_path", {}), ("--redact-pii", {"action": "store_true"}))),
    "billing": ("Inspect commercial USD/BDT tiers, rate card, or Stripe billing preview", {}, (("--db", {"type": Path, "default": None}), ("--tenant", {"default": None}))),
    "clear": ("Denoise speech WAV or inspect Shobdo Clear v1.0", {}, _CLEAR_OPTS),
    "echo": ("Extract speaker embedding, verify or diarize audio via Shobdo Echo v1.0", {}, _ECHO_OPTS),
    "bridge": ("Encode text/audio/image via Shobdo Bridge v1.0 tri-modal encoder", {}, _BRIDGE_OPTS),
    "vibe": ("Analyze sentiment, emotion, register & urgency via Shobdo Vibe v1.0", {}, _VIBE_OPTS),
    "rank": ("Cross-encoder rerank candidate documents via Shobdo Rank v1.0", {}, _RANK_OPTS),
    "pipeline": ("Run Shobdo 12-modality compound super-pipelines", {}, _PIPELINE_OPTS),
    "omni": ("Inspect or verify all 12 live ONNX engines via ShobdoOmni", {}, _OMNI_OPTS),
}

_V3_SUBCMDS: dict[str, tuple[str, tuple[tuple, ...]]] = {
    "status": ("Report Shobdo v3 version, HF repos, optional backends, and DGDA catalog count", (("--dry-run", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
    "ground-med": ("Fuzzy-match a medicine brand against the DGDA/MedEx Bangladesh catalog", (("brand", {"help": "Medicine brand or strength query"}), ("--json", {"action": "store_true"}))),
    "explain-rx": ("Ground prescription JSON (inline or path) and output spoken Bangla", (("json_or_path", {"help": "Prescription JSON string or path to a JSON file"}), ("--json", {"action": "store_true"}))),
    "transcribe": ("Transcribe Bangla WAV audio via Shobdo v3 Whisper-large-v3-turbo LoRA", (("wav_path", {"type": Path, "help": "Path to input WAV audio"}), ("--dry-run", {"action": "store_true"}), ("--hf-repo", {"default": None, "help": "Optional HF repo override"}), ("--json", {"action": "store_true"}))),
    "read-doc": ("Read Bangla document, Porcha table, or prescription via Qwen3-VL-4B QLoRA", (("img_path", {"type": Path, "help": "Path to document image"}), ("--mode", {"choices": ("auto", "handwriting", "porcha", "prescription"), "default": "auto"}), ("--dry-run", {"action": "store_true"}), ("--hf-repo", {"default": None, "help": "Optional HF repo override"}), ("--json", {"action": "store_true"}))),
    "read-prescription": ("Run end-to-end Prescription VLM -> DGDA Grounding -> Plain Bangla -> Cloned WAV", (("img_path", {"type": Path, "help": "Path to prescription image"}), ("--ref-audio", {"type": Path, "default": None, "help": "Optional 3-sec reference speaker WAV"}), ("--out-wav", {"type": Path, "default": None, "help": "Optional output 24 kHz WAV path"}), ("--dry-run", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
    "speak-clone": ("Synthesize 24 kHz Bangla speech with zero-shot 3-sec voice cloning", (("text", {"help": "Bangla text to synthesize"}), ("--ref-audio", {"type": Path, "default": None, "help": "Optional 3-sec reference speaker WAV"}), ("--out-wav", {"type": Path, "default": None, "help": "Optional output 24 kHz WAV path"}), ("--dry-run", {"action": "store_true"}), ("--hf-repo", {"default": None, "help": "Optional HF repo override"}), ("--json", {"action": "store_true"}))),
    "dictate": ("Dictate Bangla speech via Shobdo v3 flagship or mobile ASR (faster-whisper or transformers)", (("audio", {"type": Path, "help": "Path to input audio file"}), ("--model", {"choices": ("flagship", "mobile"), "default": "flagship", "help": "ASR model tier"}), ("--backend", {"choices": ("auto", "faster-whisper", "transformers"), "default": "auto", "help": "Inference backend"}), ("--dry-run", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
    "listen": ("Run offline Shobdo v3 VAD dictation pipeline (GGUF whisper-cli, CT2 faster-whisper, or ONNX CTC) with Bangla post-processing", (("audio", {"type": Path, "help": "Path to input WAV audio file"}), ("--tier", {"choices": ("mobile-q4_k", "mobile-q5_0", "flagship-q4_k", "flagship-q5_0", "flagship-ct2-int8", "ct2-int8", "w2vbert-onnx"), "default": "mobile-q5_0", "help": "Offline dictation export tier"}), ("--backend", {"choices": ("auto", "whisper-cli", "faster-whisper", "onnx-ctc"), "default": "auto", "help": "Offline backend engine"}), ("--model-path", {"type": Path, "default": None, "help": "Optional local GGML/GGUF file, CTranslate2 directory, or ONNX directory"}), ("--kenlm-model", {"type": Path, "default": None, "help": "Optional KenLM .klm/.arpa language model path for CTC rescoring"}), ("--no-spoken-punctuation", {"action": "store_true", "help": "Disable spoken Bangla punctuation replacement"}), ("--no-dedup", {"action": "store_true", "help": "Disable repetition-loop collapsing"}), ("--dry-run", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
    "eval": ("Evaluate any Bangla ASR model on the 5 locked held-out splits with 95%% bootstrap CIs and 9-class error anatomy", (("--model", {"required": True, "help": "HF repo ID or local model/ONNX/CT2 path"}), ("--backend", {"choices": ("auto", "faster-whisper", "transformers", "onnx-ctc", "dry-run"), "default": "auto", "help": "Inference backend"}), ("--corpus-repo", {"default": "muhib-karim/shobdo-v3-asr-corpus", "help": "HF dataset repo containing eval/*.parquet"}), ("--local-eval-dir", {"type": Path, "default": None, "help": "Optional local dir with eval/*.parquet or *.jsonl"}), ("--splits", {"default": "fleurs_bn_test,subakko_bd_test,subakko_noisy_5db,ben10_dialect_test,commonvoice_bn_test", "help": "Comma-separated eval split names"}), ("--limit", {"type": int, "default": None, "help": "Optional per-split row limit"}), ("--device", {"default": "auto", "help": "Device ('auto', 'cuda', 'cpu')"}), ("--beam-size", {"type": int, "default": 1, "help": "Beam size for Whisper decoders"}), ("--save-preds", {"type": Path, "default": None, "help": "Output JSONL path for per-utterance predictions"}), ("--compare-to", {"type": Path, "default": None, "help": "Optional baseline JSONL for paired McNemar/MAPSSWE tests"}), ("--bootstrap", {"type": int, "default": 2000, "help": "Bootstrap resamples for 95%% CIs"}), ("--seed", {"type": int, "default": 20261219, "help": "Deterministic bootstrap RNG seed"}), ("--latex", {"action": "store_true", "help": "Emit pure-ASCII booktabs LaTeX table"}), ("--json", {"action": "store_true"}))),
    "score": ("Score any ASR JSONL predictions with ratio-of-sums 95%% bootstrap CIs, optional paired significance, and 9-class Bangla anatomy", (("--preds", {"type": Path, "required": True, "help": "JSONL file with {'ref', 'hyp'} (and optional 'id', 'split') rows"}), ("--baseline", {"type": Path, "default": None, "help": "Optional baseline JSONL for paired bootstrap, McNemar, and MAPSSWE tests"}), ("--bootstrap", {"type": int, "default": 2000, "help": "Bootstrap resamples for 95%% CIs"}), ("--seed", {"type": int, "default": 20261219, "help": "Deterministic bootstrap RNG seed"}), ("--latex", {"action": "store_true", "help": "Emit pure-ASCII booktabs LaTeX table"}), ("--json", {"action": "store_true"}))),
    "autoresearch-status": ("Inspect Karpathy-style Shobdo v3 autoresearch state and results TSV ledger", (("--tsv-path", {"type": Path, "default": None, "help": "Optional path to autoresearch/v3_results.tsv"}), ("--state-path", {"type": Path, "default": None, "help": "Optional path to autoresearch_v3_state.json"}), ("--limit", {"type": int, "default": 12, "help": "Maximum recent TSV rows to show"}), ("--json", {"action": "store_true"}))),
    "leaderboard": ("Show verified Shobdo v3.5 track bests, Pareto frontier, and 6/6 SOTA comparison", (("--json", {"action": "store_true"}),)),
    "error-anatomy": ("Analyze Bangla ASR WER/CER, Unicode noise delta, nukta/chandrabindu/juktakkhor errors, and Banglish F1", (("--ref", {"default": None, "help": "Single reference transcript"}), ("--hyp", {"default": None, "help": "Single hypothesis transcript"}), ("--file", {"type": Path, "default": None, "help": "JSONL file with {'ref', 'hyp'} records"}), ("--split-name", {"default": "custom", "help": "Eval split label"}), ("--json", {"action": "store_true"}))),
    "cascade": ("Run confidence-gated mobile-to-flagship Bangla ASR cascade router", (("audio", {"nargs": "?", "type": Path, "default": None, "help": "Optional path to input WAV audio"}), ("--threshold", {"type": float, "default": 0.72, "help": "Escalation confidence threshold in [0, 1]"}), ("--dry-run", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
    "stream-sim": ("Simulate streaming PCM16 dictation with LocalAgreement prefix stabilization and DGDA grounding", (("audio", {"nargs": "?", "type": Path, "default": None, "help": "Optional path to input PCM16 WAV audio"}), ("--chunk-ms", {"type": int, "default": 500, "help": "Chunk duration in milliseconds"}), ("--dry-run", {"action": "store_true"}), ("--json", {"action": "store_true"}))),
}

def _run_v3_command(args: argparse.Namespace) -> None:
    from shobdo_v3 import ShobdoV3Engine

    eng = ShobdoV3Engine()
    subcmd = args.v3_cmd
    if subcmd == "status":
        res = eng.status(dry_run=bool(args.dry_run))
        if args.json:
            print(_J(res))
        else:
            btxt = ", ".join(f"{k}={'ok' if v else 'missing'}" for k, v in res["backends"].items())
            print(f"Shobdo v3 ({res['version']}) | dgda_catalog={res['dgda_catalog_count']} | backends: {btxt}")
            for k, repo in res["hf_repos"].items():
                print(f"  - {k}: {repo}")
        return
    if subcmd == "ground-med":
        res = eng.ground_medicine(args.brand)
        if args.json:
            print(_J(res))
        else:
            ent = res.get("entry")
            tag = "MATCH" if res["matched"] else "NO_MATCH"
            desc = f"{ent['brand']} ({ent['generic']}, {ent['strength']}, {ent['form']})" if ent else "none"
            print(f"[{tag}] {res['query']} -> {desc} (confidence={res['confidence']:.4f})")
        return
    if subcmd == "explain-rx":
        raw_arg = str(args.json_or_path)
        cand_p = Path(raw_arg)
        if cand_p.is_file():
            try:
                rx_obj = json.loads(cand_p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"error: invalid JSON in {cand_p}: {exc}") from exc
        else:
            try:
                rx_obj = json.loads(raw_arg)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"error: expected valid JSON string or existing file path: {exc}") from exc
        res = eng.explain_prescription(rx_obj)
        print(_J(res) if args.json else res["spoken_bangla"])
        return
    if subcmd == "transcribe":
        res = eng.transcribe(args.wav_path, dry_run=bool(args.dry_run), hf_repo=args.hf_repo)
        print(_J(res) if args.json else res["text"])
        return
    if subcmd == "read-doc":
        res = eng.read_document(args.img_path, mode=args.mode, dry_run=bool(args.dry_run), hf_repo=args.hf_repo)
        if args.json:
            print(_J(res))
        else:
            print(res["spoken_bangla"] if "spoken_bangla" in res else res["text"])
        return
    if subcmd == "read-prescription":
        res = eng.read_prescription_aloud(args.img_path, ref_audio=args.ref_audio, out_wav=args.out_wav, dry_run=bool(args.dry_run))
        if args.json:
            print(_J(res))
        else:
            print(res["spoken_bangla"])
            if res.get("out_wav"):
                print(f"Wrote {res['sample_rate']} Hz WAV -> {res['out_wav']}")
        return
    if subcmd == "speak-clone":
        res = eng.speak_clone(args.text, ref_audio=args.ref_audio, out_wav=args.out_wav, dry_run=bool(args.dry_run), hf_repo=args.hf_repo)
        if args.json:
            print(_J(res))
        elif res.get("out_wav"):
            print(f"Wrote {res['sample_rate']} Hz WAV -> {res['out_wav']} ({res['wav_bytes']} bytes)")
        else:
            print(f"Synthesized {res['sample_rate']} Hz WAV ({res['wav_bytes']} bytes, dry_run={res['dry_run']})")
        return
    if subcmd == "dictate":
        res = eng.dictate(args.audio, model_tier=args.model, backend=args.backend, dry_run=bool(args.dry_run))
        print(_J(res) if args.json else res["text"])
        return
    if subcmd == "listen":
        from shobdo_v3.dictation import DICTATION_TIERS, OfflineDictationPipeline

        repo_id = DICTATION_TIERS[args.tier]["repo"]
        pipe = OfflineDictationPipeline(repo_id=repo_id, tier=args.tier)
        listen_kw: dict[str, Any] = {
            "backend": args.backend,
            "spoken_punctuation": (not bool(args.no_spoken_punctuation)),
            "dedup": (not bool(args.no_dedup)),
            "dry_run": bool(args.dry_run),
            "model_path": args.model_path,
        }
        if args.kenlm_model is not None:
            listen_kw["kenlm_path"] = args.kenlm_model
        res = pipe.transcribe_audio(args.audio, **listen_kw)
        print(_J(res) if args.json else res["text"])
        return
    if subcmd == "eval":
        from shobdo_v3.error_anatomy import format_score_latex
        from shobdo_v3.eval_harness import evaluate_locked_5splits

        splits = tuple(s.strip() for s in str(args.splits).split(",") if s.strip())
        rep = evaluate_locked_5splits(
            args.model,
            backend=args.backend,
            corpus_repo=args.corpus_repo,
            local_eval_dir=args.local_eval_dir,
            splits=splits,
            limit=args.limit,
            device=args.device,
            beam_size=args.beam_size,
            save_preds=args.save_preds,
            compare_to=args.compare_to,
            bootstrap=args.bootstrap,
            seed=args.seed,
        )
        if args.json:
            print(_J(rep))
        elif args.latex:
            print(format_score_latex(rep["score"], label=str(args.model)), end="")
        else:
            sc = rep["score"]
            print(
                f"Eval [{rep['model']}] backend={rep['backend']} n={rep['n_utterances']} | "
                f"WER={sc['wer_pct']:.2f}% CER={sc['cer_pct']:.2f}% elapsed={rep['elapsed_s']:.2f}s"
            )
        return
    if subcmd == "score":
        from shobdo_v3.error_anatomy import format_score_latex, score_jsonl_predictions

        rep = score_jsonl_predictions(
            args.preds,
            baseline_path=args.baseline,
            bootstrap=args.bootstrap,
            seed=args.seed,
        )
        if args.json:
            print(_J(rep))
        elif args.latex:
            print(format_score_latex(rep), end="")
        else:
            wci = rep["wer_ci_95"]
            cci = rep["cer_ci_95"]
            print(
                f"Score [{rep['preds_path']}] n={rep['n_clips']} | "
                f"WER={rep['wer_pct']:.2f}% [{wci['ci_low_pct']:.2f}, {wci['ci_high_pct']:.2f}] | "
                f"CER={rep['cer_pct']:.2f}% [{cci['ci_low_pct']:.2f}, {cci['ci_high_pct']:.2f}]"
            )
            if isinstance(rep.get("paired"), dict):
                wp = rep["paired"]["wer_bootstrap"]
                mc = rep["paired"]["mcnemar_exact"]
                mp = rep["paired"]["mapsswe"]
                print(
                    f"  Paired dWER={wp['diff_pct']:+.2f}pp (p={wp['p_value']:.4g}) | "
                    f"MAPSSWE z={mp['z_score']:+.3f} (p={mp['p_value']:.4g}) | "
                    f"McNemar b/c={mc['b']}/{mc['c']} (p={mc['p_value']:.4g})"
                )
        return
    if subcmd == "autoresearch-status":
        tsv_p = args.tsv_path or (Path(__file__).resolve().parents[1] / "autoresearch" / "v3_results.tsv")
        st_p = args.state_path or Path("/tmp/shobdo-fleet/v3/autoresearch_v3_state.json")
        st_obj = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {}
        rows: list[dict[str, str]] = []
        if tsv_p.is_file():
            lines = [ln for ln in tsv_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                headers = lines[0].split("\t")
                for ln in lines[1:]:
                    vals = ln.split("\t")
                    rows.append({h: (vals[i] if i < len(vals) else "") for i, h in enumerate(headers)})
        lim = max(1, int(args.limit))
        recent = rows[-lim:]
        payload = {"status": "ok", "state": st_obj, "count": len(rows), "experiments": recent}
        if args.json:
            print(_J(payload))
        else:
            print(
                f"Autoresearch v3 | status={st_obj.get('status', 'idle')} | "
                f"active={len(st_obj.get('active', {}))} | total_rows={len(rows)}"
            )
            for r in recent:
                print(
                    f"  {r.get('exp_id')} [{r.get('status')}] {r.get('track')} "
                    f"{r.get('primary_metric')}={r.get('primary_val')} ({r.get('step_or_epoch')})"
                )
        return
    if subcmd == "leaderboard":
        from .server import build_v3_leaderboard_payload

        payload = build_v3_leaderboard_payload()
        if args.json:
            print(_J(payload))
        else:
            sota = payload.get("sota_comparison", {})
            print(
                f"Shobdo v3.5 Leaderboard | experiments={payload['total_experiments']} | "
                f"sota={sota.get('models_ok', 0)}/{sota.get('total_models', 0)}"
            )
            print("Track Bests:")
            for trk in sorted(payload.get("track_bests", {})):
                row = payload["track_bests"][trk]
                print(
                    f"  {trk:<16} {row['exp_id']:<24} {row['primary_metric']}={row['primary_val']} "
                    f"[{row['status']}] ({row['step_or_epoch']})"
                )
            frontier = payload.get("pareto_frontier", [])
            if frontier:
                f_str = ", ".join(
                    f"{n.get('exp_id')}({n.get('model_size_mb')}MB,WER={n.get('composite_wer')})"
                    for n in frontier
                )
                print(f"Pareto Frontier: {f_str}")
            models = sota.get("models", [])
            if models:
                print("SOTA Benchmark (mean across reported splits):")
                for m in models:
                    print(f"  {m['model_id']:<52} status={m['status']:<6} mean_wer={m['composite_wer_pct']}")
        return
    if subcmd == "error-anatomy":
        from shobdo_v3.error_anatomy import analyze_asr_errors

        pairs: list[tuple[str, str]] = []
        if args.file is not None:
            if not args.file.is_file():
                raise SystemExit(f"error: file not found: {args.file}")
            for line_no, line in enumerate(args.file.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SystemExit(f"error: invalid JSONL on line {line_no} of {args.file}: {exc}") from exc
                if not isinstance(rec, dict) or not isinstance(rec.get("ref"), str) or not isinstance(rec.get("hyp"), str):
                    raise SystemExit(f"error: line {line_no} must be a JSON object with string 'ref' and 'hyp'")
                pairs.append((rec["ref"], rec["hyp"]))
        elif args.ref is not None and args.hyp is not None:
            pairs.append((str(args.ref), str(args.hyp)))
        else:
            raise SystemExit("error: provide --file JSONL or both --ref and --hyp")
        rep = analyze_asr_errors(pairs, split_name=str(args.split_name))
        if args.json:
            print(_J(rep))
        else:
            juk = f"{rep['juktakkhor_accuracy_pct']}%" if rep["juktakkhor_accuracy_pct"] is not None else "n/a"
            bf1 = f"{rep['banglish_token_f1']:.4f}" if rep["banglish_token_f1"] is not None else "n/a"
            print(
                f"Error Anatomy [{rep['split_name']}] n={rep['n_clips']} | "
                f"raw_wer={rep['raw_wer_pct']}% canon_wer={rep['canonical_wer_pct']}% "
                f"unicode_delta={rep['unicode_noise_delta_pp']}pp cer={rep['cer_pct']}%"
            )
            print(
                f"  S/D/I={rep['sub_rate_pct']}/{rep['del_rate_pct']}/{rep['ins_rate_pct']}% | "
                f"nukta={rep['nukta_confusion_count']} chandrabindu={rep['chandrabindu_drop_count']} "
                f"juktakkhor_acc={juk} banglish_f1={bf1} rep_clips={rep['repetition_burst_clips']} empty={rep['empty_hyp_clips']}"
            )
        return
    if subcmd == "cascade":
        from shobdo_v3.cascade import CascadeRouter

        if args.audio is None and not args.dry_run:
            raise SystemExit("error: provide an audio path or pass --dry-run")
        audio_target = args.audio if args.audio is not None else Path("dry_run.wav")
        router = CascadeRouter(threshold=float(args.threshold))
        res = router.transcribe(audio_target, dry_run=bool(args.dry_run))
        if args.json:
            print(_J(res))
        else:
            print(
                f"Cascade [{res['tier_used']}] escalated={res['escalated']} "
                f"conf={res['confidence']} thr={res['threshold']} speedup_est={res['estimated_speedup_x']}x"
            )
            print(f"  {res['final_text']}")
        return
    if subcmd == "stream-sim":
        import math as _math
        import struct as _struct
        import wave as _wave
        from shobdo_v3.dictation import _downmix_pcm16_to_mono
        from shobdo_v3.streaming import StreamingBanglaDictator

        chunk_ms = max(20, int(args.chunk_ms))
        if args.audio is None and not args.dry_run:
            raise SystemExit("error: provide an audio WAV path or pass --dry-run")
        sr = 16000
        chunks: list[bytes] = []
        if args.audio is not None and args.audio.is_file():
            with _wave.open(str(args.audio), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                if sw != 2:
                    raise SystemExit(f"error: expected 16-bit PCM WAV (sampwidth=2), got {sw}")
                raw_pcm = wf.readframes(wf.getnframes())
            mono_pcm = _downmix_pcm16_to_mono(raw_pcm, ch)
            step_bytes = max(2, int(sr * (chunk_ms / 1000.0)) * 2)
            step_bytes -= step_bytes % 2
            chunks = [mono_pcm[i : i + step_bytes] for i in range(0, len(mono_pcm), step_bytes) if mono_pcm[i : i + step_bytes]]
        elif args.dry_run:
            n_chunks = max(6, int(round(4000.0 / float(chunk_ms))))
            n_samples = max(1, int(sr * (chunk_ms / 1000.0)))
            for ci in range(n_chunks):
                if ci == 0:
                    chunks.append(b"\x00\x00" * n_samples)
                else:
                    vals = [int(0.20 * 32767.0 * _math.sin(2.0 * _math.pi * 220.0 * i / float(sr))) for i in range(n_samples)]
                    chunks.append(_struct.pack(f"<{n_samples}h", *vals))
        else:
            raise SystemExit(f"error: audio file not found: {args.audio}")

        dictator = StreamingBanglaDictator(dry_run=bool(args.dry_run))
        events: list[dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            ev = dictator.feed_pcm16(chunk, sr=sr)
            events.append({"chunk_index": idx, **ev})
        final_ev = dictator.flush()
        payload = {
            "status": "ok",
            "sample_rate": sr,
            "chunk_ms": chunk_ms,
            "num_chunks": len(chunks),
            "dry_run": bool(args.dry_run),
            "events": events,
            "final": final_ev,
        }
        if args.json:
            print(_J(payload))
        else:
            for ev in events:
                tag = "SPEECH" if ev["speech_active"] else "SILENCE"
                brands = ",".join(b["brand"] for b in ev["matched_brands"]) or "-"
                print(
                    f"  chunk {ev['chunk_index']:>2} [{tag:<7}] rms={ev['rms']:.4f} "
                    f"committed={ev['committed_text']!r} tentative={ev['tentative_text']!r} brands={brands}"
                )
            print(f"Final: {final_ev['display_text']}")
        return
    raise SystemExit(f"error: unknown v3 subcommand {subcmd!r}")

def _build_main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shobdo", description="Shobdo 12-modality offline Bangla Edge-AI CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, (h, kw, opts) in _SUBCMDS.items(): _add_opts(sub.add_parser(name, help=h, **kw), opts)
    v3_p = sub.add_parser("v3", help="Run Shobdo v3 GPU Bangla ASR, Document/Prescription VLM, DGDA Grounding & Voice Clone")
    v3_sub = v3_p.add_subparsers(dest="v3_cmd", required=True)
    for v3_name, (v3_h, v3_opts) in _V3_SUBCMDS.items(): _add_opts(v3_sub.add_parser(v3_name, help=v3_h), v3_opts)
    return parser

def main(argv: list[str] | None = None) -> None:
    """Unified Shobdo CLI."""
    a = _build_main_parser().parse_args(argv)
    if a.cmd == "phonology": tr = Phonology.trace(a.text); print(json.dumps(tr, ensure_ascii=False, indent=2) if a.json else " ".join(tr["symbols"]))
    elif a.cmd == "speak": print(f"Wrote 24 kHz WAV -> {VoiceONNX(a.model, threads=a.threads).speak_to_wav(a.text, a.output, voice=a.voice, speed=a.speed, ssml=True if a.ssml else None)}")
    elif a.cmd == "sense": eng = SenseONNX(a.models_dir, threads=a.threads); print(eng.run_stream(a.text, mode=a.mode, max_new_tokens=a.max_tokens, beam_size=a.beam_size).text if a.stream else eng.run(a.text, mode=a.mode, max_new_tokens=a.max_tokens, beam_size=a.beam_size))
    elif a.cmd == "ear": _run_ear_command(a)
    elif a.cmd == "transcribe":
        from shobdo_v3.transcribe import transcribe_file
        if a.audio is None and not a.dry_run:
            raise SystemExit("error: provide an audio path or pass --dry-run")
        rep = transcribe_file(a.audio if a.audio is not None else Path("dry_run.wav"), model=a.model, beam_size=a.beam_size, vad_filter=(not bool(a.no_vad)), dry_run=bool(a.dry_run))
        print(_J(rep) if a.json else (rep["srt"] if a.srt else rep["text"]))
    elif a.cmd == "read": print(json.dumps(ReadONNX(a.models_dir, threads=a.threads).read_image(a.image), ensure_ascii=False, indent=2))
    elif a.cmd == "serve":
        be = _load_backend_from_dir(a.models_dir, threads=a.threads); srv = create_server(a.host, a.port, backend=be, models_dir=a.models_dir)
        print(f"Shobdo local server listening on http://{a.host}:{a.port} (loaded: {', '.join(n for n in ('voice', 'sense', 'ear', 'read') if getattr(be, n) is not None) or 'none'})")
        try: srv.serve_forever()
        except KeyboardInterrupt: pass
        finally: srv.server_close()
    elif a.cmd == "models":
        hub = ModelHub(cache_dir=a.cache_dir)
        if a.fetch:
            if ":" not in a.fetch: raise SystemExit("error: --fetch expects FAMILY:VARIANT (e.g. voice:v2-lite-int8)")
            fam, var = a.fetch.split(":", 1); print(json.dumps({"family": fam, "variant": var, "files": [str(p) for p in hub.ensure_bundle(fam, var)]}, ensure_ascii=False, indent=2))
        else: print(json.dumps(hub.list_models(), ensure_ascii=False, indent=2))
    elif a.cmd == "doctor":
        rep = run_doctor(a.models_dir, verify_sha256=not a.no_sha256, check_onnx_ops=not a.no_onnx_ops, json_output=a.json)
        print(_J(rep) if a.json else format_doctor_report(rep))
        if rep["status"] == "error": raise SystemExit(1)
    elif a.cmd == "bench":
        if a.bench_args:
            if rc := main_bench(a.bench_args): raise SystemExit(rc)
        else: rep = run_benchmark(a.models_dir, threads=a.threads, repeats=a.repeats, modalities=a.modalities, json_output=a.json); print(_J(rep) if a.json else format_benchmark_report(rep))
    elif a.cmd == "demo": rep = run_demo(a.models_dir, text=a.text, json_output=a.json); print(_J(rep) if a.json else format_demo_report(rep))
    elif a.cmd == "profile":
        pm = _load_profile_suite_module()
        try: rep = pm.run_onnx_suite_profile(a.models_dir, threads=a.threads, repeats=a.repeats, mode=a.mode, verify_sha256=not a.no_sha256, check_onnx_ops=not a.no_onnx_ops)
        except ValueError as exc: print(f"error: {exc}", file=sys.stderr); raise SystemExit(2) from exc
        rendered = _J(rep) if a.json else pm.format_profile_markdown(rep); rendered += "" if rendered.endswith("\n") else "\n"
        if a.output is not None: a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(rendered, encoding="utf-8")
        print(rendered, end="")
        if rep["status"] == "error": raise SystemExit(1)
    elif a.cmd in ("mcp", "batch"):
        mod = importlib.import_module(f"shobdo.{a.cmd}" if a.cmd == "batch" else "shobdo.mcp_server")
        if rc := mod.main(getattr(a, f"{a.cmd}_args")): raise SystemExit(rc)
    elif a.cmd in ("pulse", "duplex", "clear", "echo", "bridge", "vibe", "rank", "pipeline"):
        print(_J(globals()[f"_run_{a.cmd}_command"](a)))
    elif a.cmd == "embed":
        from shobdo_embed import EmbedONNX
        eng = EmbedONNX(models_dir=a.models_dir, threads=a.threads)
        print(_J({"dim": a.dim, "binary": bool(a.binary), "fallback_mode": bool(eng.fallback_mode), "embedding": eng.encode([a.text], dim=a.dim, binary=a.binary)[0]}))
    elif a.cmd == "rag":
        from .rag import ShobdoRAGIndex
        idx = ShobdoRAGIndex.load(a.index); print(_J({"query": a.query, "count": idx.count(), "results": idx.search(a.query, top_k=a.top_k, dim=a.dim, mode=a.mode)}))
    elif a.cmd == "guard":
        from shobdo_guard import GuardONNX
        eng = GuardONNX(models_dir=a.models_dir, threads=a.threads); print(_J(eng.redact(a.text) if a.redact else eng.scan(a.text)))
    elif a.cmd == "doc-extract":
        from .doc_intel import ShobdoDocumentIntelligence
        p = Path(a.text_or_path); print(_J(ShobdoDocumentIntelligence().extract(p.read_text(encoding="utf-8") if p.is_file() else a.text_or_path, redact=a.redact_pii)))
    elif a.cmd == "billing":
        from .billing import PLAN_TIERS, BillingManager
        bm = BillingManager(a.db); print(_J(bm.get_usage_summary(a.tenant) if a.tenant else {"plan_tiers": PLAN_TIERS}))
    elif a.cmd == "omni":
        rep = _run_omni_command(a)
        if a.json:
            print(_J(rep))
        else:
            lines = [f"Shobdo Omni ({rep['mode']}): status={rep['status'].upper()} | onnx={rep['onnx_available']}/{rep['modality_count']} | dir={rep['models_dir']}"]
            for mod, mstate in rep["modalities"].items():
                vinfo = (rep.get("verified") or {}).get(mod)
                vtxt = f" -> verify={'PASS' if vinfo['ok'] else 'FAIL'} ({vinfo.get('error') or vinfo['mode']})" if vinfo is not None else ""
                lines.append(f"  - {mod:<8} {mstate}{vtxt}")
            print("\n".join(lines))
        if rep["status"] == "error":
            raise SystemExit(1)
    elif a.cmd == "v3":
        _run_v3_command(a)

if __name__ == "__main__": main()
