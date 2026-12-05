#!/usr/bin/env python3
"""Reproducible CPU ONNX benchmark CLI for Shobdo Voice and Shobdo Sense."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VOICE_CANDIDATES = ("shobdo-voice-v0.1.onnx", "shobdo-voice-lite-v0.1.onnx")
VOICE_PROBES = (
    "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
    "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
)
SENSE_PROBES = (("<bn>", "ami banglay gan gai"), ("<mix>", "kal amar office e meeting ache"), ("<dialect>", "তোর নাম কিতা?"), ("<fix>", "আমি আজ সকালে বারি যাব।"))


def check_runtime_dependencies() -> list[str]:
    return [p for p in ("onnxruntime", "numpy") if importlib.util.find_spec(p) is None]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo, hi = int(idx), min(int(idx) + 1, len(ordered) - 1)
    return ordered[lo] * (1.0 - (idx - lo)) + ordered[hi] * (idx - lo)


class _CountingDecoderProxy:
    def __init__(self, session: Any, eos_id: int) -> None:
        self._session, self._eos_id = session, eos_id
        self.generated_tokens = self.decoder_steps = 0

    def reset(self) -> None:
        self.generated_tokens = self.decoder_steps = 0

    def run(self, output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        import numpy as np
        outs = self._session.run(output_names, input_feed, *args, **kwargs)
        self.decoder_steps += 1
        self.generated_tokens += int(np.argmax(outs[0][0])) != self._eos_id
        return outs


def discover_voice_models(models_dir: Path, explicit: str | None) -> list[Path]:
    if explicit:
        p = Path(explicit)
        p = p if p.is_absolute() or p.exists() else models_dir / explicit
        return [p] if p.is_file() else []
    found = [models_dir / n for n in VOICE_CANDIDATES if (models_dir / n).is_file()]
    return found or sorted(p for p in models_dir.glob("*voice*.onnx") if p.with_suffix(".json").is_file())


def benchmark_voice(model_path: Path, threads: int, repeats: int, speaker: str) -> dict[str, Any]:
    from shobdo import VoiceONNX
    engine = VoiceONNX(model_path, threads=threads)
    engine.speak(VOICE_PROBES[0], voice=speaker)
    lats, audio_s, wall_s = [], 0.0, 0.0
    for _ in range(repeats):
        for text in VOICE_PROBES:
            t0 = time.perf_counter()
            pcm, sr = engine.speak(text, voice=speaker)
            dt = time.perf_counter() - t0
            lats.append(dt * 1000.0)
            wall_s, audio_s = wall_s + dt, audio_s + len(pcm) / float(sr)
    return {
        "file": model_path.name, "size_mb": round(model_path.stat().st_size / 1e6, 2), "threads": threads,
        "speaker": speaker, "repeats": repeats, "utterances": len(lats), "mean_latency_ms": round(statistics.mean(lats), 2),
        "p50_latency_ms": round(_percentile(lats, 50.0), 2), "p95_latency_ms": round(_percentile(lats, 95.0), 2),
        "total_audio_s": round(audio_s, 2), "total_wall_s": round(wall_s, 3),
        "realtime_factor_x": round(audio_s / max(wall_s, 1e-9), 2), "rtf": round(wall_s / max(audio_s, 1e-9), 4),
    }


def benchmark_sense(models_dir: Path, threads: int, repeats: int, max_new_tokens: int) -> dict[str, Any]:
    from shobdo import SenseONNX
    engine = SenseONNX(models_dir, threads=threads)
    proxy = _CountingDecoderProxy(engine.dec, eos_id=int(engine.meta["config"]["eos_id"]))
    engine.dec = proxy
    engine.run(SENSE_PROBES[0][1], mode=SENSE_PROBES[0][0], max_new_tokens=max_new_tokens)
    per_mode, outputs, lats, tokens, wall_s = {m: [] for m, _ in SENSE_PROBES}, {}, [], 0, 0.0
    for _ in range(repeats):
        for mode, text in SENSE_PROBES:
            proxy.reset()
            t0 = time.perf_counter()
            outputs[mode] = engine.run(text, mode=mode, max_new_tokens=max_new_tokens)
            dt = time.perf_counter() - t0
            per_mode[mode].append(dt * 1000.0)
            lats.append(dt * 1000.0)
            wall_s, tokens = wall_s + dt, tokens + max(proxy.generated_tokens, 1)
    enc_p, dec_p = models_dir / engine.meta["encoder_file"], models_dir / engine.meta["decoder_file"]
    return {
        "encoder_file": enc_p.name, "decoder_file": dec_p.name, "total_mb": round((enc_p.stat().st_size + dec_p.stat().st_size) / 1e6, 2),
        "threads": threads, "repeats": repeats, "runs": len(lats), "total_generated_tokens": tokens,
        "total_wall_s": round(wall_s, 3), "tokens_per_sec": round(tokens / max(wall_s, 1e-9), 1),
        "mean_latency_ms": round(statistics.mean(lats), 2), "p50_latency_ms": round(_percentile(lats, 50.0), 2),
        "p95_latency_ms": round(_percentile(lats, 95.0), 2),
        "per_mode_mean_ms": {m: round(statistics.mean(v), 2) for m, v in per_mode.items()}, "sample_outputs": outputs,
    }


def format_report(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines = [f"Shobdo Local ONNX CPU Benchmark (models: {report['models_dir']})",
             f"Host: {env['platform']} | CPU cores: {env['cpu_count']} | Python: {env['python']} | ORT: {env['onnxruntime']}", ""]
    if report["voice"]:
        lines += ["Shobdo Voice (24 kHz TTS):", f"{'Model':<30} {'Threads':>7} {'Size MB':>8} {'Mean ms':>9} {'P95 ms':>9} {'Speedup':>9} {'RTF':>8}", "-" * 86,
                  *(f"{r['file']:<30} {r['threads']:>7} {r['size_mb']:>8.2f} {r['mean_latency_ms']:>9.2f} {r['p95_latency_ms']:>9.2f} {r['realtime_factor_x']:>8.1f}x {r['rtf']:>8.4f}" for r in report["voice"]), ""]
    if report["sense"]:
        lines += ["Shobdo Sense (Split INT8, 4-mode probes):", f"{'Threads':>7} {'Bundle MB':>10} {'Tok/s':>8} {'Mean ms':>9} {'<bn> ms':>9} {'<mix> ms':>9} {'<dialect> ms':>12} {'<fix> ms':>9}", "-" * 80,
                  *(f"{r['threads']:>7} {r['total_mb']:>10.2f} {r['tokens_per_sec']:>8.1f} {r['mean_latency_ms']:>9.2f} {r['per_mode_mean_ms']['<bn>']:>9.2f} {r['per_mode_mean_ms']['<mix>']:>9.2f} {r['per_mode_mean_ms']['<dialect>']:>12.2f} {r['per_mode_mean_ms']['<fix>']:>9.2f}" for r in report["sense"])]
    return "\n".join(lines).rstrip()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark local CPU 1-thread and multi-thread ONNX latency, RTF, and tok/s for Shobdo Voice & Sense.")
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models", help="Directory containing exported ONNX models")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4], help="CPU intra-op thread counts to benchmark (default: 1 4)")
    p.add_argument("--repeats", type=int, default=3, help="Timed repeats per probe after 1 warmup pass (default: 3)")
    p.add_argument("--only", choices=("all", "voice", "sense"), default="all", help="Benchmark Voice, Sense, or both")
    p.add_argument("--voice-model", type=str, default=None, help="Optional specific Voice ONNX filename or path")
    p.add_argument("--voice-speaker", choices=("female", "male"), default="female", help="Voice speaker ID (default: female)")
    p.add_argument("--max-new-tokens", type=int, default=96, help="Max Sense decode tokens per probe (default: 96)")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON benchmark telemetry")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if missing := check_runtime_dependencies():
        print(f"Missing optional runtime package(s) required for local ONNX benchmarking: {', '.join(missing)}.\n"
              'Install the Shobdo ONNX extra and retry:\n  pip install -e ".[onnx]"\nor directly:\n  pip install "onnxruntime>=1.19" "numpy>=1.24"', file=sys.stderr)
        return 2
    if not args.models_dir.is_dir() or args.repeats < 1 or any(t < 1 for t in args.threads):
        print(f"Invalid arguments: models-dir={args.models_dir}, repeats={args.repeats}, threads={args.threads}", file=sys.stderr)
        return 2
    import onnxruntime as ort
    vpaths = discover_voice_models(args.models_dir, args.voice_model) if args.only in ("all", "voice") else []
    voice_res = [benchmark_voice(vp, threads=t, repeats=args.repeats, speaker=args.voice_speaker) for vp in vpaths for t in args.threads]
    sense_meta = args.models_dir / "shobdo-sense-meta.json"
    sense_res = [benchmark_sense(args.models_dir, threads=t, repeats=args.repeats, max_new_tokens=args.max_new_tokens) for t in args.threads] if args.only in ("all", "sense") and sense_meta.is_file() else []
    if (args.only == "voice" and not voice_res) or (args.only == "sense" and not sense_res) or (not voice_res and not sense_res):
        print(f"Required Shobdo ONNX model files not found in {args.models_dir}", file=sys.stderr)
        return 2
    report = {
        "models_dir": str(args.models_dir),
        "environment": {"platform": f"{platform.system()} {platform.release()} ({platform.machine()})", "cpu_count": os.cpu_count(),
                        "python": platform.python_version(), "onnxruntime": getattr(ort, "__version__", "unknown")},
        "voice": voice_res, "sense": sense_res,
    }
    print(format_report(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
