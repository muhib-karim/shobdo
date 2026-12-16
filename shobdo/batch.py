"""Resumable zero-dependency offline batch inference engine for Shobdo (`phonemize`, `sense`, `voice`, `ear`, `read`)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

BATCH_MODES: tuple[str, ...] = ("phonemize", "sense", "voice", "ear", "read")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _strict_json_dumps(payload: Any, *, indent: int | None = None) -> str:
    kw = {"indent": indent} if indent is not None else {"separators": (",", ":")}
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, **kw)


def _sha256_file(path: Path) -> tuple[str, int]:
    h, total = hashlib.sha256(), 0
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
    lo, hi = int(math.floor(rank)), int(math.ceil(rank))
    val = sorted_vals[lo] if lo == hi else sorted_vals[lo] + (rank - lo) * (sorted_vals[hi] - sorted_vals[lo])
    return round(float(val), 3)


def _sanitize_id_stem(item_id: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", item_id.strip()).strip("._")
    return (cleaned or hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:16])[:96]


def build_input_manifest(
    input_path: Path, *, mode: str, total_records: int, options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic SHA-256 manifest for a batch input JSONL file."""
    input_sha256, input_bytes = _sha256_file(input_path)
    seed = {"schema_version": 1, "mode": mode, "input_sha256": input_sha256, "input_bytes": input_bytes, "total_records": int(total_records), "options": dict(options or {})}
    return {**seed, "manifest_sha256": hashlib.sha256(json.dumps(seed, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()}


def _scan_completed_ids(output_path: Path) -> tuple[set[str], bool]:
    from shobdo.mcp_server import strict_json_loads
    completed: set[str] = set()
    if not output_path.is_file() or not (raw := output_path.read_bytes()):
        return completed, False
    lines = raw.decode("utf-8", errors="replace").splitlines()
    for idx, line in enumerate(lines):
        if not (s := line.strip()):
            continue
        try:
            rec = strict_json_loads(s)
        except (ValueError, json.JSONDecodeError):
            if idx == len(lines) - 1:
                break
            continue
        if isinstance(rec, dict) and rec.get("status") == "ok" and rec.get("id") is not None:
            completed.add(str(rec["id"]))
    return completed, not raw.endswith(b"\n")


def _resolve_item_input_path(raw_path: Any, *, allowed_root: Path | None, allowed_extensions: tuple[str, ...], max_bytes: int) -> Path:
    if allowed_root is not None:
        from shobdo.mcp_server import resolve_sandbox_input_path
        return resolve_sandbox_input_path(raw_path, allowed_root, field="path", allowed_extensions=allowed_extensions, max_bytes=max_bytes)
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Item requires non-empty string 'path'")
    if "\x00" in raw_path:
        raise ValueError("Null byte forbidden in item 'path'")
    p = Path(raw_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")
    return p


def _build_default_runner(
    mode: str, *, models_dir: Path | str | None, output_dir: Path, allowed_root: Path | None, threads: int,
    sense_mode: str, voice_name: str, voice_speed: float, beam_size: int | None, nbest_lm: bool | None,
    conf_threshold: float, phonology_rules: str, phonology_schema: int, phonology_normalize: bool, engines: dict[str, Any] | None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    from shobdo.mcp_server import (
        ALLOWED_AUDIO_EXTENSIONS, ALLOWED_IMAGE_EXTENSIONS, MAX_AUDIO_FILE_BYTES, MAX_IMAGE_FILE_BYTES,
        EngineRegistry, _callable_accepts_kwarg, _filter_kwargs, _probe_wav_file, _symbols_to_ipa, resolve_sandbox_output_path,
    )
    if mode == "phonemize":
        from shobdo_voice.text import phonemize
        def _run_phonemize(item: dict[str, Any]) -> dict[str, Any]:
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Phonemize item requires non-empty string 'text'")
            rules, schema = str(item.get("rules", phonology_rules)), int(item.get("schema", phonology_schema))
            ph = phonemize(text, mode=str(item.get("phonology_mode", "phonological")), rules=rules, schema=schema, normalize=bool(item.get("normalize", phonology_normalize)))
            symbols = list(ph.symbols)
            ipa_tokens, ipa_str = _symbols_to_ipa(symbols)
            return {
                "text": text, "rules": rules, "schema": schema, "symbols": symbols,
                "phonemes": [s for s in symbols if s not in ("<pad>", "<bos>", "<eos>")],
                "ipa": ipa_str, "ipa_tokens": ipa_tokens, "token_ids": list(ph.ids), "weights": list(ph.weight), "unknown": list(ph.unknown),
            }
        return _run_phonemize

    eng_map = dict(engines or {})
    reg = EngineRegistry(
        voice=eng_map.get("voice"), sense=eng_map.get("sense"), ear=eng_map.get("ear"), read=eng_map.get("read"),
        models_dir=Path(models_dir).expanduser().resolve() if models_dir is not None else None,
        threads=max(1, int(threads)), auto_load=True,
    )
    if mode == "sense":
        def _run_sense(item: dict[str, Any]) -> dict[str, Any]:
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Sense item requires non-empty string 'text'")
            eff_mode, sense = str(item.get("mode", sense_mode)), reg.get_sense()
            kw = {"mode": eff_mode, "max_new_tokens": int(item.get("max_new_tokens", 128)), "beam_size": int(item.get("beam_size", beam_size or 1))}
            if callable(getattr(sense, "run_with_details", None)):
                res = sense.run_with_details(text, **_filter_kwargs(sense.run_with_details, kw))
                return {"output": str(res.get("text", res.get("output", ""))), "mode": eff_mode, "act_telemetry": res} if isinstance(res, dict) else {"output": str(res), "mode": eff_mode}
            out = str(sense.run(text, **_filter_kwargs(sense.run, kw)))
            tel = getattr(sense, "last_telemetry", None)
            return {"output": out, "mode": eff_mode, **({"act_telemetry": tel} if isinstance(tel, dict) else {})}
        return _run_sense

    if mode == "voice":
        out_root = Path(os.path.realpath(str(output_dir.expanduser())))
        def _run_voice(item: dict[str, Any]) -> dict[str, Any]:
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Voice item requires non-empty string 'text'")
            raw_out = item.get("output_path") or item.get("filename") or f"{_sanitize_id_stem(str(item.get('id', 'item')))}.wav"
            target = resolve_sandbox_output_path(raw_out, out_root, field="output_path", required_suffix=".wav")
            target.parent.mkdir(parents=True, exist_ok=True)
            voice = reg.get_voice()
            kw: dict[str, Any] = {"voice": str(item.get("voice", voice_name)), "speed": float(item.get("speed", voice_speed))}
            for k, cast in (("pitch_shift", float), ("pitch_range", float), ("ssml", bool)):
                if k in item:
                    kw[k] = cast(item[k])
            if callable(getattr(voice, "speak_to_wav", None)):
                ret = voice.speak_to_wav(text, target, **_filter_kwargs(voice.speak_to_wav, kw))
                written = Path(ret) if ret is not None else target
            else:
                pcm, sr = voice.speak(text, **_filter_kwargs(voice.speak, kw))
                from shobdo import write_pcm16_wav
                written = Path(write_pcm16_wav(target, pcm, sample_rate=int(sr)))
            wi = _probe_wav_file(written)
            return {"output_path": str(written), "voice": kw["voice"], "speed": kw["speed"], "sample_rate": wi["sample_rate"] or 24000, "duration_s": wi["duration_s"], "bytes": wi["bytes"]}
        return _run_voice

    if mode == "ear":
        def _run_ear(item: dict[str, Any]) -> dict[str, Any]:
            ap = _resolve_item_input_path(item.get("path") if "path" in item else item.get("audio_path"), allowed_root=allowed_root, allowed_extensions=ALLOWED_AUDIO_EXTENSIONS, max_bytes=MAX_AUDIO_FILE_BYTES)
            ear, kw = reg.get_ear(), {}
            if (eb := item.get("beam_size", beam_size)) is not None:
                kw["beam_size"] = int(eb)
            if (el := item.get("nbest_lm", nbest_lm)) is not None:
                kw["nbest_lm"] = bool(el)
            for k in ("lm_weight", "word_bonus"):
                if k in item:
                    kw[k] = float(item[k])
            if callable(getattr(ear, "transcribe_with_details", None)):
                res = ear.transcribe_with_details(ap, **_filter_kwargs(ear.transcribe_with_details, kw))
            else:
                if _callable_accepts_kwarg(ear.transcribe, "return_details"):
                    kw["return_details"] = True
                res = ear.transcribe(ap, **_filter_kwargs(ear.transcribe, kw))
            return {"path": str(ap), "text": str(res.get("text", "")), "telemetry": res} if isinstance(res, dict) else {"path": str(ap), "text": str(res)}
        return _run_ear

    if mode == "read":
        def _run_read(item: dict[str, Any]) -> dict[str, Any]:
            ip = _resolve_item_input_path(item.get("path") if "path" in item else item.get("image_path"), allowed_root=allowed_root, allowed_extensions=ALLOWED_IMAGE_EXTENSIONS, max_bytes=MAX_IMAGE_FILE_BYTES)
            fn = reg.get_read().read_image
            raw_lines = fn(ip, **_filter_kwargs(fn, {"conf_threshold": float(item.get("conf_threshold", conf_threshold))}))
            lines = [{"text": str(x.get("text", "")), "conf": round(float(x.get("conf", 0.0)), 4), "box": list(x.get("box", []))} if isinstance(x, dict) else {"text": str(x), "conf": 0.0, "box": []} for x in (raw_lines or [])]
            return {"path": str(ip), "text": "\n".join(ln["text"] for ln in lines), "lines": lines, "line_count": len(lines)}
        return _run_read

    raise ValueError(f"Unsupported batch mode {mode!r}; expected one of {list(BATCH_MODES)}")


def run_batch_job(
    *, mode: str, input_path: Path | str, output_path: Path | str, models_dir: Path | str | None = None,
    output_dir: Path | str | None = None, allowed_root: Path | str | None = None, report_path: Path | str | None = None,
    resume: bool = False, continue_on_error: bool = False, threads: int = 1, sense_mode: str = "<bn>",
    voice_name: str = "female", voice_speed: float = 1.0, beam_size: int | None = None, nbest_lm: bool | None = None,
    conf_threshold: float = 0.92, phonology_rules: str = "v2", phonology_schema: int = 2, phonology_normalize: bool = True,
    runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None, runners: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
    engines: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a resumable offline JSONL batch job and return a strict summary report."""
    from shobdo.mcp_server import strict_json_loads
    if mode not in BATCH_MODES:
        raise ValueError(f"Unsupported batch mode {mode!r}; expected one of {list(BATCH_MODES)}")
    in_path, out_path = Path(input_path).expanduser().resolve(), Path(output_path).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Batch input JSONL not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eff_out = Path(output_dir).expanduser().resolve() if output_dir is not None else (out_path.parent / f"{out_path.stem}_wav").resolve()
    eff_root = Path(allowed_root).expanduser().resolve() if allowed_root is not None else None
    with in_path.open("r", encoding="utf-8") as fh:
        raw_lines = [(no, s) for no, ln in enumerate(fh, 1) if (s := ln.strip())]
    manifest = build_input_manifest(in_path, mode=mode, total_records=len(raw_lines), options={
        "sense_mode": sense_mode, "voice_name": voice_name, "voice_speed": voice_speed, "beam_size": beam_size,
        "nbest_lm": nbest_lm, "conf_threshold": conf_threshold, "phonology_rules": phonology_rules,
        "phonology_schema": phonology_schema, "phonology_normalize": phonology_normalize,
    })
    item_runner = runner or (runners[mode] if runners and mode in runners else _build_default_runner(
        mode, models_dir=models_dir, output_dir=eff_out, allowed_root=eff_root, threads=threads, sense_mode=sense_mode,
        voice_name=voice_name, voice_speed=voice_speed, beam_size=beam_size, nbest_lm=nbest_lm, conf_threshold=conf_threshold,
        phonology_rules=phonology_rules, phonology_schema=phonology_schema, phonology_normalize=phonology_normalize, engines=engines,
    ))
    completed_ids, needs_nl = _scan_completed_ids(out_path) if (resume and out_path.is_file()) else (set(), False)
    fmode = "a" if (resume and out_path.is_file()) else "w"
    processed = skipped_resumed = failed = 0
    latencies_ms: list[float] = []
    t_job0 = time.perf_counter()
    with out_path.open(fmode, encoding="utf-8") as out_fh:
        if fmode == "a" and needs_nl:
            out_fh.write("\n"); out_fh.flush()
        for line_no, raw_line in raw_lines:
            t0, item_id = time.perf_counter(), f"line-{line_no}"
            try:
                parsed = strict_json_loads(raw_line)
                if not isinstance(parsed, dict):
                    raise ValueError(f"Line {line_no}: JSONL entry must be a JSON object")
                raw_id = parsed.get("id")
                if isinstance(raw_id, bool):
                    raise ValueError(f"Line {line_no}: field 'id' must be string or int, not bool")
                item_id = str(raw_id) if (raw_id is not None and not (isinstance(raw_id, str) and not raw_id.strip())) else item_id
                if resume and item_id in completed_ids:
                    skipped_resumed += 1
                    continue
                res = item_runner({**parsed, "id": item_id})
                lat = round((time.perf_counter() - t0) * 1000.0, 3)
                latencies_ms.append(lat)
                out_fh.write(_strict_json_dumps({"id": item_id, "mode": mode, "status": "ok", "latency_ms": lat, "result": res if isinstance(res, dict) else {"output": res}}) + "\n")
                out_fh.flush()
                completed_ids.add(item_id)
                processed += 1
            except Exception as exc:
                if not continue_on_error:
                    raise
                failed += 1
                out_fh.write(_strict_json_dumps({"id": item_id, "mode": mode, "status": "error", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3), "error": str(exc), "error_type": type(exc).__name__}) + "\n")
                out_fh.flush()
    elapsed_s = max(time.perf_counter() - t_job0, 1e-9)
    slat = sorted(latencies_ms)
    summary: dict[str, Any] = {
        "schema_version": 1, "mode": mode, "input_path": str(in_path), "output_path": str(out_path),
        "input_sha256": manifest["input_sha256"], "manifest": manifest, "total": len(raw_lines),
        "processed": processed, "skipped_resumed": skipped_resumed, "failed": failed,
        "elapsed_s": round(elapsed_s, 4), "items_per_sec": round(processed / elapsed_s, 3) if processed > 0 else 0.0,
        "p50_ms": _percentile_sorted(slat, 50.0), "p95_ms": _percentile_sorted(slat, 95.0),
        "mean_ms": round(sum(slat) / len(slat), 3) if slat else 0.0,
        "min_ms": round(slat[0], 3) if slat else 0.0, "max_ms": round(slat[-1], 3) if slat else 0.0,
        "resume": bool(resume), "continue_on_error": bool(continue_on_error),
    }
    if report_path is not None:
        rep_path = Path(report_path).expanduser().resolve()
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = rep_path.with_name(f"{rep_path.name}.{os.getpid()}.part")
        tmp.write_text(_strict_json_dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, rep_path)
        summary["report_path"] = str(rep_path)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m shobdo.batch", description="Production resumable offline JSONL batch runner for Shobdo.")
    p.add_argument("--mode", required=True, choices=BATCH_MODES, help="Batch execution mode: phonemize, sense, voice, ear, or read.")
    p.add_argument("--input", "-i", type=Path, required=True, help="Input JSONL file path.")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output JSONL file path.")
    p.add_argument("--models-dir", type=Path, default=None, help="Directory with local ONNX shards.")
    p.add_argument("--output-dir", type=Path, default=None, help="Sandboxed WAV directory for voice mode.")
    p.add_argument("--allowed-root", type=Path, default=None, help="Optional sandbox root restricting input file paths.")
    p.add_argument("--report", type=Path, default=None, help="Optional summary JSON report output path.")
    p.add_argument("--resume", action="store_true", help="Skip IDs already completed in output JSONL.")
    p.add_argument("--continue-on-error", action="store_true", help="Isolate per-item failures into error JSONL records.")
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
    a = _build_parser().parse_args(argv)
    summary = run_batch_job(
        mode=a.mode, input_path=a.input, output_path=a.output, models_dir=a.models_dir, output_dir=a.output_dir,
        allowed_root=a.allowed_root, report_path=a.report, resume=a.resume, continue_on_error=a.continue_on_error,
        threads=a.threads, sense_mode=a.sense_mode, voice_name=a.voice, voice_speed=a.speed, beam_size=a.beam_size,
        nbest_lm=True if a.nbest_lm else None, conf_threshold=a.conf_threshold, phonology_rules=a.rules,
        phonology_schema=a.schema, phonology_normalize=not a.no_normalize,
    )
    print(_strict_json_dumps(summary, indent=2))
    return 1 if summary["failed"] > 0 and not a.continue_on_error else 0


__all__ = ["BATCH_MODES", "build_input_manifest", "main", "run_batch_job"]

if __name__ == "__main__":
    raise SystemExit(main())
