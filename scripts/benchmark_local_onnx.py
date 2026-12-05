#!/usr/bin/env python3
"""Standalone reproducible CPU ONNX benchmark CLI for Shobdo Voice and Shobdo Sense.

Benchmarks 1-thread and 4-thread (configurable) CPU latency, real-time factor (RTF),
and tokens/sec on any local ``web/models/`` directory using ``shobdo.VoiceONNX`` and
``shobdo.SenseONNX``. Exits gracefully with installation instructions if ``onnxruntime``
or ``numpy`` is not installed.

Examples:
    python3 scripts/benchmark_local_onnx.py
    python3 scripts/benchmark_local_onnx.py --models-dir web/models --threads 1 4 --repeats 3
    python3 scripts/benchmark_local_onnx.py --only sense --json-out bench_local.json
"""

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

VOICE_CANDIDATES = (
    "shobdo-voice-v0.1.onnx",
    "shobdo-voice-lite-v0.1.onnx",
)

VOICE_PROBES = (
    "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।",
    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
    "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।",
    "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
)

SENSE_PROBES = (
    ("<bn>", "ami banglay gan gai"),
    ("<mix>", "kal amar office e meeting ache"),
    ("<dialect>", "তোর নাম কিতা?"),
    ("<fix>", "আমি আজ সকালে বারি যাব।"),
)


def check_runtime_dependencies() -> list[str]:
    """Return missing optional packages required for local ONNX benchmarking."""
    missing = []
    for pkg in ("onnxruntime", "numpy"):
        if importlib.util.find_spec(pkg) is None:
            missing.append(pkg)
    return missing


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


class _CountingDecoderProxy:
    """Thin proxy around SenseONNX.dec to record exact generated tokens without altering SenseONNX.run."""

    def __init__(self, session: Any, eos_id: int) -> None:
        self._session = session
        self._eos_id = eos_id
        self.generated_tokens = 0
        self.decoder_steps = 0

    def reset(self) -> None:
        self.generated_tokens = 0
        self.decoder_steps = 0

    def run(self, output_names: Any, input_feed: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        import numpy as np

        outs = self._session.run(output_names, input_feed, *args, **kwargs)
        self.decoder_steps += 1
        nxt = int(np.argmax(outs[0][0]))
        if nxt != self._eos_id:
            self.generated_tokens += 1
        return outs


def discover_voice_models(models_dir: Path, explicit: str | None) -> list[Path]:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute() and not p.exists():
            p = models_dir / explicit
        return [p] if p.is_file() else []
    found = [models_dir / name for name in VOICE_CANDIDATES if (models_dir / name).is_file()]
    if found:
        return found
    return sorted(p for p in models_dir.glob("*voice*.onnx") if p.with_suffix(".json").is_file())


def benchmark_voice(model_path: Path, threads: int, repeats: int, speaker: str) -> dict[str, Any]:
    from shobdo import VoiceONNX

    engine = VoiceONNX(model_path, threads=threads)
    # Warmup pass excluded from timing
    engine.speak(VOICE_PROBES[0], voice=speaker)

    latencies_ms: list[float] = []
    total_audio_s = 0.0
    total_wall_s = 0.0
    for _ in range(repeats):
        for text in VOICE_PROBES:
            t0 = time.perf_counter()
            pcm, sr = engine.speak(text, voice=speaker)
            dt = time.perf_counter() - t0
            latencies_ms.append(dt * 1000.0)
            total_wall_s += dt
            total_audio_s += len(pcm) / float(sr)

    speedup = total_audio_s / max(total_wall_s, 1e-9)
    rtf = total_wall_s / max(total_audio_s, 1e-9)
    return {
        "file": model_path.name,
        "size_mb": round(model_path.stat().st_size / 1e6, 2),
        "threads": threads,
        "speaker": speaker,
        "repeats": repeats,
        "utterances": len(latencies_ms),
        "mean_latency_ms": round(statistics.mean(latencies_ms), 2),
        "p50_latency_ms": round(_percentile(latencies_ms, 50.0), 2),
        "p95_latency_ms": round(_percentile(latencies_ms, 95.0), 2),
        "total_audio_s": round(total_audio_s, 2),
        "total_wall_s": round(total_wall_s, 3),
        "realtime_factor_x": round(speedup, 2),
        "rtf": round(rtf, 4),
    }


def benchmark_sense(models_dir: Path, threads: int, repeats: int, max_new_tokens: int) -> dict[str, Any]:
    from shobdo import SenseONNX

    engine = SenseONNX(models_dir, threads=threads)
    eos_id = int(engine.meta["config"]["eos_id"])
    proxy = _CountingDecoderProxy(engine.dec, eos_id=eos_id)
    engine.dec = proxy

    # Warmup pass excluded from timing
    engine.run(SENSE_PROBES[0][1], mode=SENSE_PROBES[0][0], max_new_tokens=max_new_tokens)

    per_mode: dict[str, list[float]] = {m: [] for m, _ in SENSE_PROBES}
    outputs: dict[str, str] = {}
    all_latencies_ms: list[float] = []
    total_tokens = 0
    total_wall_s = 0.0

    for _ in range(repeats):
        for mode, text in SENSE_PROBES:
            proxy.reset()
            t0 = time.perf_counter()
            out = engine.run(text, mode=mode, max_new_tokens=max_new_tokens)
            dt = time.perf_counter() - t0
            ms = dt * 1000.0
            per_mode[mode].append(ms)
            all_latencies_ms.append(ms)
            outputs[mode] = out
            total_wall_s += dt
            total_tokens += max(proxy.generated_tokens, 1)

    enc_path = models_dir / engine.meta["encoder_file"]
    dec_path = models_dir / engine.meta["decoder_file"]
    total_mb = round((enc_path.stat().st_size + dec_path.stat().st_size) / 1e6, 2)
    return {
        "encoder_file": enc_path.name,
        "decoder_file": dec_path.name,
        "total_mb": total_mb,
        "threads": threads,
        "repeats": repeats,
        "runs": len(all_latencies_ms),
        "total_generated_tokens": total_tokens,
        "total_wall_s": round(total_wall_s, 3),
        "tokens_per_sec": round(total_tokens / max(total_wall_s, 1e-9), 1),
        "mean_latency_ms": round(statistics.mean(all_latencies_ms), 2),
        "p50_latency_ms": round(_percentile(all_latencies_ms, 50.0), 2),
        "p95_latency_ms": round(_percentile(all_latencies_ms, 95.0), 2),
        "per_mode_mean_ms": {m: round(statistics.mean(vals), 2) for m, vals in per_mode.items()},
        "sample_outputs": outputs,
    }


def format_report(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        f"Shobdo Local ONNX CPU Benchmark (models: {report['models_dir']})",
        f"Host: {env['platform']} | CPU cores: {env['cpu_count']} | Python: {env['python']} | ORT: {env['onnxruntime']}",
        "",
    ]
    if report["voice"]:
        lines += [
            "Shobdo Voice (24 kHz TTS):",
            f"{'Model':<30} {'Threads':>7} {'Size MB':>8} {'Mean ms':>9} {'P95 ms':>9} {'Speedup':>9} {'RTF':>8}",
            "-" * 86,
        ]
        for r in report["voice"]:
            lines.append(
                f"{r['file']:<30} {r['threads']:>7} {r['size_mb']:>8.2f} "
                f"{r['mean_latency_ms']:>9.2f} {r['p95_latency_ms']:>9.2f} "
                f"{r['realtime_factor_x']:>8.1f}x {r['rtf']:>8.4f}"
            )
        lines.append("")
    if report["sense"]:
        lines += [
            "Shobdo Sense (Split INT8, 4-mode probes):",
            f"{'Threads':>7} {'Bundle MB':>10} {'Tok/s':>8} {'Mean ms':>9} {'<bn> ms':>9} {'<mix> ms':>9} {'<dialect> ms':>12} {'<fix> ms':>9}",
            "-" * 80,
        ]
        for r in report["sense"]:
            pm = r["per_mode_mean_ms"]
            lines.append(
                f"{r['threads']:>7} {r['total_mb']:>10.2f} {r['tokens_per_sec']:>8.1f} "
                f"{r['mean_latency_ms']:>9.2f} {pm['<bn>']:>9.2f} {pm['<mix>']:>9.2f} "
                f"{pm['<dialect>']:>12.2f} {pm['<fix>']:>9.2f}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark local CPU 1-thread and multi-thread ONNX latency, RTF, and tok/s for Shobdo Voice & Sense."
    )
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models", help="Directory containing exported ONNX models")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4], help="CPU intra-op thread counts to benchmark (default: 1 4)")
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats per probe after 1 warmup pass (default: 3)")
    parser.add_argument("--only", choices=("all", "voice", "sense"), default="all", help="Benchmark Voice, Sense, or both")
    parser.add_argument("--voice-model", type=str, default=None, help="Optional specific Voice ONNX filename or path")
    parser.add_argument("--voice-speaker", choices=("female", "male"), default="female", help="Voice speaker ID (default: female)")
    parser.add_argument("--max-new-tokens", type=int, default=96, help="Max Sense decode tokens per probe (default: 96)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON benchmark telemetry")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    missing = check_runtime_dependencies()
    if missing:
        print(
            f"Missing optional runtime package(s) required for local ONNX benchmarking: {', '.join(missing)}.\n"
            "Install the Shobdo ONNX extra and retry:\n"
            '  pip install -e ".[onnx]"\n'
            "or directly:\n"
            '  pip install "onnxruntime>=1.19" "numpy>=1.24"',
            file=sys.stderr,
        )
        return 2

    if not args.models_dir.is_dir():
        print(f"Models directory not found: {args.models_dir}", file=sys.stderr)
        return 2
    if args.repeats < 1:
        print("--repeats must be >= 1", file=sys.stderr)
        return 2
    if any(t < 1 for t in args.threads):
        print("--threads values must all be >= 1", file=sys.stderr)
        return 2

    import onnxruntime as ort

    voice_results: list[dict[str, Any]] = []
    sense_results: list[dict[str, Any]] = []

    if args.only in ("all", "voice"):
        voice_paths = discover_voice_models(args.models_dir, args.voice_model)
        if not voice_paths and args.only == "voice":
            print(f"No Shobdo Voice ONNX model (+ .json sidecar) found in {args.models_dir}", file=sys.stderr)
            return 2
        for vp in voice_paths:
            for t in args.threads:
                voice_results.append(benchmark_voice(vp, threads=t, repeats=args.repeats, speaker=args.voice_speaker))

    if args.only in ("all", "sense"):
        sense_meta = args.models_dir / "shobdo-sense-meta.json"
        if not sense_meta.is_file():
            if args.only == "sense":
                print(f"Missing Shobdo Sense metadata file: {sense_meta}", file=sys.stderr)
                return 2
        else:
            for t in args.threads:
                sense_results.append(
                    benchmark_sense(args.models_dir, threads=t, repeats=args.repeats, max_new_tokens=args.max_new_tokens)
                )

    if not voice_results and not sense_results:
        print(f"No Shobdo Voice or Sense ONNX models found in {args.models_dir}", file=sys.stderr)
        return 2

    report = {
        "models_dir": str(args.models_dir),
        "environment": {
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "onnxruntime": getattr(ort, "__version__", "unknown"),
        },
        "voice": voice_results,
        "sense": sense_results,
    }
    print(format_report(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report -> {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
