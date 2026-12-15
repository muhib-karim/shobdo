"""Resumable zero-dependency offline batch inference engine for Shobdo.

Supports five modes (`phonemize`, `sense`, `voice`, `ear`, `read`) over JSONL
manifests with deterministic SHA-256 input fingerprinting, crash-safe `--resume`
idempotency, per-item latency telemetry (p50/p95 ms), `--continue-on-error`
isolation, and injectable runner hooks for ONNX-free unit testing.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import wave

BATCH_MODES: tuple[str, ...] = ("phonemize", "sense", "voice", "ear", "read")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _strict_json_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_non_finite)


def _strict_json_dumps(payload: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=indent)


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _percentile_sorted(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 3)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(float(sorted_vals[lo]), 3)
    frac = rank - lo
    val = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    return round(float(val), 3)


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if _callable_accepts_kwarg(fn, k)}


def _sanitize_id_stem(item_id: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", item_id.strip()).strip("._")
    if not cleaned:
        cleaned = hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:16]
    return cleaned[:96]


def _probe_wav_file(path: Path) -> dict[str, Any]:
    size = path.stat().st_size if path.is_file() else 0
    info: dict[str, Any] = {"bytes": int(size), "sample_rate": 0, "duration_s": 0.0}
    if size < 44:
        return info
    try:
        with wave.open(str(path), "rb") as wf:
            sr = int(wf.getframerate())
            frames = int(wf.getnframes())
            info["sample_rate"] = sr
            info["duration_s"] = round(frames / float(sr), 4) if sr > 0 else 0.0
    except (wave.Error, OSError):
        pass
    return info


def build_input_manifest(
    input_path: Path,
    *,
    mode: str,
    total_records: int,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic SHA-256 manifest for a batch input JSONL file."""
    input_sha256, input_bytes = _sha256_file(input_path)
    norm_opts = dict(options or {})
    canonical_seed = {
        "schema_version": 1,
        "mode": mode,
        "input_sha256": input_sha256,
        "input_bytes": input_bytes,
        "total_records": int(total_records),
        "options": norm_opts,
    }
    manifest_sha256 = hashlib.sha256(
        json.dumps(canonical_seed, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        **canonical_seed,
        "manifest_sha256": manifest_sha256,
    }


def _scan_completed_ids(output_path: Path) -> tuple[set[str], bool]:
    """Scan existing output JSONL for completed (`status == 'ok'`) item IDs.

    Returns `(completed_ids, needs_leading_newline)`. Gracefully ignores empty
    lines and any truncated trailing line left by an interrupted prior run.
    """
    completed: set[str] = set()
    if not output_path.is_file():
        return completed, False
    raw_bytes = output_path.read_bytes()
    if not raw_bytes:
        return completed, False
    needs_nl = not raw_bytes.endswith(b"\n")
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = _strict_json_loads(stripped)
        except (ValueError, json.JSONDecodeError):
            # Ignore truncated trailing line on resume; skip corrupted lines safely
            if idx == len(lines) - 1:
                break
            continue
        if isinstance(rec, dict) and rec.get("status") == "ok" and "id" in rec and rec["id"] is not None:
            completed.add(str(rec["id"]))
    return completed, needs_nl


def _load_input_lines(input_path: Path) -> list[tuple[int, str]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Batch input JSONL not found: {input_path}")
    items: list[tuple[int, str]] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            stripped = raw_line.strip()
            if stripped:
                items.append((line_no, stripped))
    return items


def _resolve_item_input_path(
    raw_path: Any,
    *,
    allowed_root: Path | None,
    allowed_extensions: tuple[str, ...],
    max_bytes: int,
) -> Path:
    if allowed_root is not None:
        from shobdo.mcp_server import resolve_sandbox_input_path

        return resolve_sandbox_input_path(
            raw_path,
            allowed_root,
            field="path",
            allowed_extensions=allowed_extensions,
            max_bytes=max_bytes,
        )
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Item requires non-empty string 'path'")
    if "\x00" in raw_path:
        raise ValueError("Null byte forbidden in item 'path'")
    p = Path(raw_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")
    return p


def _build_default_runner(
    mode: str,
    *,
    models_dir: Path | str | None,
    output_dir: Path,
    allowed_root: Path | None,
    threads: int,
    sense_mode: str,
    voice_name: str,
    voice_speed: float,
    beam_size: int | None,
    nbest_lm: bool | None,
    conf_threshold: float,
    phonology_rules: str,
    phonology_schema: int,
    phonology_normalize: bool,
    engines: dict[str, Any] | None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    eng_map = dict(engines or {})

    if mode == "phonemize":
        from shobdo.mcp_server import _symbols_to_ipa
        from shobdo_voice.text import phonemize

        def _run_phonemize(item: dict[str, Any]) -> dict[str, Any]:
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Phonemize item requires non-empty string 'text'")
            rules = str(item.get("rules", phonology_rules))
            schema = int(item.get("schema", phonology_schema))
            norm = bool(item.get("normalize", phonology_normalize))
            ph_mode = str(item.get("phonology_mode", "phonological"))
            ph = phonemize(text, mode=ph_mode, rules=rules, schema=schema, normalize=norm)
            symbols = list(ph.symbols)
            ipa_tokens, ipa_str = _symbols_to_ipa(symbols)
            return {
                "text": text,
                "rules": rules,
                "schema": schema,
                "symbols": symbols,
                "phonemes": [s for s in symbols if s not in ("<pad>", "<bos>", "<eos>")],
                "ipa": ipa_str,
                "ipa_tokens": ipa_tokens,
                "token_ids": list(ph.ids),
                "weights": list(ph.weight),
                "unknown": list(ph.unknown),
            }

        return _run_phonemize

    from shobdo.mcp_server import (
        ALLOWED_AUDIO_EXTENSIONS,
        ALLOWED_IMAGE_EXTENSIONS,
        MAX_AUDIO_FILE_BYTES,
        MAX_IMAGE_FILE_BYTES,
        EngineRegistry,
        resolve_sandbox_output_path,
    )

    registry = EngineRegistry(
        voice=eng_map.get("voice"),
        sense=eng_map.get("sense"),
        ear=eng_map.get("ear"),
        read=eng_map.get("read"),
        models_dir=Path(models_dir).expanduser().resolve() if models_dir is not None else None,
        threads=max(1, int(threads)),
        auto_load=True,
    )

    if mode == "sense":

        def _run_sense(item: dict[str, Any]) -> dict[str, Any]:
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Sense item requires non-empty string 'text'")
            eff_mode = str(item.get("mode", sense_mode))
            sense = registry.get_sense()
            kw: dict[str, Any] = {
                "mode": eff_mode,
                "max_new_tokens": int(item.get("max_new_tokens", 128)),
                "beam_size": int(item.get("beam_size", beam_size or 1)),
            }
            if callable(getattr(sense, "run_with_details", None)):
                fn = sense.run_with_details
                res = fn(text, **_filter_kwargs(fn, kw))
                if isinstance(res, dict):
                    return {
                        "output": str(res.get("text", res.get("output", ""))),
                        "mode": eff_mode,
                        "act_telemetry": res,
                    }
                return {"output": str(res), "mode": eff_mode}
            fn = sense.run
            out = str(fn(text, **_filter_kwargs(fn, kw)))
            tel = getattr(sense, "last_telemetry", None)
            payload: dict[str, Any] = {"output": out, "mode": eff_mode}
            if isinstance(tel, dict):
                payload["act_telemetry"] = tel
            return payload

        return _run_sense

    if mode == "voice":
        out_root = Path(os.path.realpath(str(output_dir.expanduser())))

        def _run_voice(item: dict[str, Any]) -> dict[str, Any]:
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Voice item requires non-empty string 'text'")
            item_id = str(item.get("id", "item"))
            raw_out = item.get("output_path") or item.get("filename") or f"{_sanitize_id_stem(item_id)}.wav"
            target = resolve_sandbox_output_path(
                raw_out,
                out_root,
                field="output_path",
                required_suffix=".wav",
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            voice = registry.get_voice()
            kw: dict[str, Any] = {
                "voice": str(item.get("voice", voice_name)),
                "speed": float(item.get("speed", voice_speed)),
            }
            if "pitch_shift" in item:
                kw["pitch_shift"] = float(item["pitch_shift"])
            if "pitch_range" in item:
                kw["pitch_range"] = float(item["pitch_range"])
            if "ssml" in item:
                kw["ssml"] = bool(item["ssml"])

            if callable(getattr(voice, "speak_to_wav", None)):
                fn = voice.speak_to_wav
                ret = fn(text, target, **_filter_kwargs(fn, kw))
                written = Path(ret) if ret is not None else target
            else:
                fn = voice.speak
                pcm, sr = fn(text, **_filter_kwargs(fn, kw))
                from shobdo import write_pcm16_wav

                written = Path(write_pcm16_wav(target, pcm, sample_rate=int(sr)))
            wav_info = _probe_wav_file(written)
            return {
                "output_path": str(written),
                "voice": kw["voice"],
                "speed": kw["speed"],
                "sample_rate": wav_info["sample_rate"] or 24000,
                "duration_s": wav_info["duration_s"],
                "bytes": wav_info["bytes"],
            }

        return _run_voice

    if mode == "ear":

        def _run_ear(item: dict[str, Any]) -> dict[str, Any]:
            raw_path = item.get("path") if "path" in item else item.get("audio_path")
            audio_path = _resolve_item_input_path(
                raw_path,
                allowed_root=allowed_root,
                allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
                max_bytes=MAX_AUDIO_FILE_BYTES,
            )
            ear = registry.get_ear()
            kw: dict[str, Any] = {}
            eff_beam = item.get("beam_size", beam_size)
            if eff_beam is not None:
                kw["beam_size"] = int(eff_beam)
            eff_lm = item.get("nbest_lm", nbest_lm)
            if eff_lm is not None:
                kw["nbest_lm"] = bool(eff_lm)
            if "lm_weight" in item:
                kw["lm_weight"] = float(item["lm_weight"])
            if "word_bonus" in item:
                kw["word_bonus"] = float(item["word_bonus"])

            if callable(getattr(ear, "transcribe_with_details", None)):
                fn = ear.transcribe_with_details
                res = fn(audio_path, **_filter_kwargs(fn, kw))
                if isinstance(res, dict):
                    return {
                        "path": str(audio_path),
                        "text": str(res.get("text", "")),
                        "telemetry": res,
                    }
                return {"path": str(audio_path), "text": str(res)}

            fn = ear.transcribe
            if _callable_accepts_kwarg(fn, "return_details"):
                kw["return_details"] = True
            res = fn(audio_path, **_filter_kwargs(fn, kw))
            if isinstance(res, dict):
                return {
                    "path": str(audio_path),
                    "text": str(res.get("text", "")),
                    "telemetry": res,
                }
            return {"path": str(audio_path), "text": str(res)}

        return _run_ear

    if mode == "read":

        def _run_read(item: dict[str, Any]) -> dict[str, Any]:
            raw_path = item.get("path") if "path" in item else item.get("image_path")
            image_path = _resolve_item_input_path(
                raw_path,
                allowed_root=allowed_root,
                allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
                max_bytes=MAX_IMAGE_FILE_BYTES,
            )
            read_eng = registry.get_read()
            fn = read_eng.read_image
            eff_thresh = float(item.get("conf_threshold", conf_threshold))
            kw = _filter_kwargs(fn, {"conf_threshold": eff_thresh})
            raw_lines = fn(image_path, **kw)
            lines = [
                {
                    "text": str(x.get("text", "")),
                    "conf": round(float(x.get("conf", 0.0)), 4),
                    "box": list(x.get("box", [])),
                }
                if isinstance(x, dict)
                else {"text": str(x), "conf": 0.0, "box": []}
                for x in (raw_lines or [])
            ]
            return {
                "path": str(image_path),
                "text": "\n".join(line["text"] for line in lines),
                "lines": lines,
                "line_count": len(lines),
            }

        return _run_read

    raise ValueError(f"Unsupported batch mode {mode!r}; expected one of {list(BATCH_MODES)}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.write_text(_strict_json_dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def run_batch_job(
    *,
    mode: str,
    input_path: Path | str,
    output_path: Path | str,
    models_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    allowed_root: Path | str | None = None,
    report_path: Path | str | None = None,
    resume: bool = False,
    continue_on_error: bool = False,
    threads: int = 1,
    sense_mode: str = "<bn>",
    voice_name: str = "female",
    voice_speed: float = 1.0,
    beam_size: int | None = None,
    nbest_lm: bool | None = None,
    conf_threshold: float = 0.92,
    phonology_rules: str = "v2",
    phonology_schema: int = 2,
    phonology_normalize: bool = True,
    runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    runners: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
    engines: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a resumable offline JSONL batch job and return a strict summary report."""
    if mode not in BATCH_MODES:
        raise ValueError(f"Unsupported batch mode {mode!r}; expected one of {list(BATCH_MODES)}")

    in_path = Path(input_path).expanduser().resolve()
    out_path = Path(output_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eff_output_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (out_path.parent / f"{out_path.stem}_wav").resolve()
    )
    eff_allowed_root = Path(allowed_root).expanduser().resolve() if allowed_root is not None else None

    raw_lines = _load_input_lines(in_path)
    manifest_options: dict[str, Any] = {
        "sense_mode": sense_mode,
        "voice_name": voice_name,
        "voice_speed": voice_speed,
        "beam_size": beam_size,
        "nbest_lm": nbest_lm,
        "conf_threshold": conf_threshold,
        "phonology_rules": phonology_rules,
        "phonology_schema": phonology_schema,
        "phonology_normalize": phonology_normalize,
    }
    manifest = build_input_manifest(
        in_path,
        mode=mode,
        total_records=len(raw_lines),
        options=manifest_options,
    )

    if runner is not None:
        item_runner = runner
    elif runners is not None and mode in runners:
        item_runner = runners[mode]
    else:
        item_runner = _build_default_runner(
            mode,
            models_dir=models_dir,
            output_dir=eff_output_dir,
            allowed_root=eff_allowed_root,
            threads=threads,
            sense_mode=sense_mode,
            voice_name=voice_name,
            voice_speed=voice_speed,
            beam_size=beam_size,
            nbest_lm=nbest_lm,
            conf_threshold=conf_threshold,
            phonology_rules=phonology_rules,
            phonology_schema=phonology_schema,
            phonology_normalize=phonology_normalize,
            engines=engines,
        )

    completed_ids: set[str] = set()
    needs_leading_nl = False
    if resume and out_path.is_file():
        completed_ids, needs_leading_nl = _scan_completed_ids(out_path)
        file_mode = "a"
    else:
        file_mode = "w"

    processed = 0
    skipped_resumed = 0
    failed = 0
    latencies_ms: list[float] = []
    t_job0 = time.perf_counter()

    with out_path.open(file_mode, encoding="utf-8") as out_fh:
        if file_mode == "a" and needs_leading_nl:
            out_fh.write("\n")
            out_fh.flush()

        for line_no, raw_line in raw_lines:
            fallback_id = f"line-{line_no}"
            t_item0 = time.perf_counter()
            item_id = fallback_id
            try:
                parsed = _strict_json_loads(raw_line)
                if not isinstance(parsed, dict):
                    raise ValueError(f"Line {line_no}: JSONL entry must be a JSON object")
                raw_id = parsed.get("id")
                if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
                    item_id = fallback_id
                elif isinstance(raw_id, bool):
                    raise ValueError(f"Line {line_no}: field 'id' must be string or int, not bool")
                else:
                    item_id = str(raw_id)

                if resume and item_id in completed_ids:
                    skipped_resumed += 1
                    continue

                item_payload = dict(parsed)
                item_payload["id"] = item_id
                result_obj = item_runner(item_payload)
                if not isinstance(result_obj, dict):
                    result_obj = {"output": result_obj}

                latency_ms = round((time.perf_counter() - t_item0) * 1000.0, 3)
                latencies_ms.append(latency_ms)
                record = {
                    "id": item_id,
                    "mode": mode,
                    "status": "ok",
                    "latency_ms": latency_ms,
                    "result": result_obj,
                }
                out_fh.write(_strict_json_dumps(record) + "\n")
                out_fh.flush()
                completed_ids.add(item_id)
                processed += 1
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t_item0) * 1000.0, 3)
                if not continue_on_error:
                    raise
                failed += 1
                err_record = {
                    "id": item_id,
                    "mode": mode,
                    "status": "error",
                    "latency_ms": latency_ms,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
                out_fh.write(_strict_json_dumps(err_record) + "\n")
                out_fh.flush()

    elapsed_s = max(time.perf_counter() - t_job0, 1e-9)
    sorted_lat = sorted(latencies_ms)
    mean_ms = round(sum(sorted_lat) / len(sorted_lat), 3) if sorted_lat else 0.0
    items_per_sec = round(processed / elapsed_s, 3) if processed > 0 else 0.0

    summary: dict[str, Any] = {
        "schema_version": 1,
        "mode": mode,
        "input_path": str(in_path),
        "output_path": str(out_path),
        "input_sha256": manifest["input_sha256"],
        "manifest": manifest,
        "total": len(raw_lines),
        "processed": processed,
        "skipped_resumed": skipped_resumed,
        "failed": failed,
        "elapsed_s": round(elapsed_s, 4),
        "items_per_sec": items_per_sec,
        "p50_ms": _percentile_sorted(sorted_lat, 50.0),
        "p95_ms": _percentile_sorted(sorted_lat, 95.0),
        "mean_ms": mean_ms,
        "min_ms": round(sorted_lat[0], 3) if sorted_lat else 0.0,
        "max_ms": round(sorted_lat[-1], 3) if sorted_lat else 0.0,
        "resume": bool(resume),
        "continue_on_error": bool(continue_on_error),
    }
    if report_path is not None:
        rep_path = Path(report_path).expanduser().resolve()
        _write_json_atomic(rep_path, summary)
        summary["report_path"] = str(rep_path)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m shobdo.batch",
        description="Production resumable offline JSONL batch runner for Shobdo.",
    )
    p.add_argument(
        "--mode",
        required=True,
        choices=BATCH_MODES,
        help="Batch execution mode: phonemize, sense, voice, ear, or read.",
    )
    p.add_argument("--input", "-i", type=Path, required=True, help="Input JSONL file path.")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output JSONL file path.")
    p.add_argument("--models-dir", type=Path, default=None, help="Directory with local ONNX shards.")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Sandboxed WAV directory for voice mode (default: <output_stem>_wav).",
    )
    p.add_argument(
        "--allowed-root",
        type=Path,
        default=None,
        help="Optional sandbox root restricting input file paths in ear/read modes.",
    )
    p.add_argument("--report", type=Path, default=None, help="Optional summary JSON report output path.")
    p.add_argument("--resume", action="store_true", help="Skip IDs already completed in output JSONL.")
    p.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Isolate per-item failures into error JSONL records instead of aborting.",
    )
    p.add_argument("--threads", type=int, default=1, help="CPU intra-op threads per ONNX session.")
    p.add_argument("--sense-mode", default="<bn>", help="Default Sense mode token (default: <bn>).")
    p.add_argument("--voice", default="female", help="Default speaker name for voice mode.")
    p.add_argument("--speed", type=float, default=1.0, help="Default speaking rate for voice mode.")
    p.add_argument("--beam-size", type=int, default=None, help="Optional beam size for sense/ear modes.")
    p.add_argument("--nbest-lm", action="store_true", help="Enable N-best LM rescoring in ear mode.")
    p.add_argument("--conf-threshold", type=float, default=0.92, help="OCR confidence threshold for read mode.")
    p.add_argument("--rules", choices=("v1", "v2"), default="v2", help="Phonology rule version.")
    p.add_argument("--schema", type=int, choices=(1, 2), default=2, help="Phonology symbol schema.")
    p.add_argument("--no-normalize", action="store_true", help="Disable Bangla normalization in phonemize mode.")
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python3 -m shobdo.batch`."""
    args = _build_parser().parse_args(argv)
    summary = run_batch_job(
        mode=args.mode,
        input_path=args.input,
        output_path=args.output,
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        allowed_root=args.allowed_root,
        report_path=args.report,
        resume=args.resume,
        continue_on_error=args.continue_on_error,
        threads=args.threads,
        sense_mode=args.sense_mode,
        voice_name=args.voice,
        voice_speed=args.speed,
        beam_size=args.beam_size,
        nbest_lm=True if args.nbest_lm else None,
        conf_threshold=args.conf_threshold,
        phonology_rules=args.rules,
        phonology_schema=args.schema,
        phonology_normalize=not args.no_normalize,
    )
    print(_strict_json_dumps(summary, indent=2))
    return 1 if summary["failed"] > 0 and not args.continue_on_error else 0


__all__ = [
    "BATCH_MODES",
    "build_input_manifest",
    "main",
    "run_batch_job",
]

if __name__ == "__main__":
    raise SystemExit(main())
