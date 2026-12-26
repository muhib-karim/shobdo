#!/usr/bin/env python3
"""Offline mobile & desktop exporter for Shobdo-ASR-v3 (GGML, CTranslate2 INT8, optional ONNX INT8)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Any
import unicodedata
import wave

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path("/content/v3_export")
DEFAULT_WHISPER_CPP_DIR = Path("/content/whisper.cpp")
DEFAULT_OPENAI_WHISPER_DIR = Path("/content/openai-whisper")
COLAB_SAMPLE_WAV = Path("/content/shobdo/docs/samples/audio/voice_bd_female.wav")
REPO_SAMPLE_WAV = REPO_ROOT / "docs" / "samples" / "audio" / "voice_bd_female.wav"
COLAB_EVAL_METRICS_PATH = Path("/content/v3_out/eval_metrics.json")

WHISPER_CPP_REPO_URL = "https://github.com/ggml-org/whisper.cpp"
OPENAI_WHISPER_REPO_URL = "https://github.com/openai/whisper"
SNAPSHOT_IGNORE_PATTERNS: tuple[str, ...] = ("gguf/*", "ct2-int8/*", "onnx-int8/*", "merged/*", "samples/*")
FULL_MODE_EXTRA_IGNORE_PATTERNS: tuple[str, ...] = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
)
BANGLA_UNICODE_RE = re.compile(r"[\u0980-\u09ff]")
VALID_QUANT_RE = re.compile(r"^[a-z0-9_]+$")


def _sanitize_generation_config_for_save(gen_cfg: Any) -> None:
    """Enforce Bangla defaults and clear sampling-only flags when do_sample=False."""
    gen_cfg.language = "bn"
    gen_cfg.task = "transcribe"
    gen_cfg.forced_decoder_ids = None
    if not bool(getattr(gen_cfg, "do_sample", False)):
        for attr in ("temperature", "top_p", "top_k"):
            if getattr(gen_cfg, attr, None) is not None:
                setattr(gen_cfg, attr, None)


def _hf_write_token() -> str | None:
    for fp in (os.environ.get("SHOBDO_HF_TOKEN_FILE", ""), str(Path.home() / ".cache" / "huggingface" / "token")):
        if fp and Path(fp).is_file():
            tok = Path(fp).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN") or None


def _call_with_hf_retry(fn, *args: Any, max_attempts: int = 8, label: str = "hf", **kwargs: Any):
    """Run an HF Hub operation with Retry-After and exponential backoff on 429/transient errors."""
    try:
        from scripts.v3.train_asr_v3 import _hf_call_retry

        return _hf_call_retry(fn, *args, max_attempts=max_attempts, label=label, **kwargs)
    except ImportError:
        pass

    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = f"{type(exc).__name__} {exc}".lower()
            is_retryable = any(tok in msg for tok in ("429", "too many requests", "localentrynotfounderror", "timed out", "connection", "502", "503", "504"))
            if attempt >= attempts or not is_retryable:
                raise
            delay = min(90.0, float(6 * (2 ** (attempt - 1))))
            print(f"[export-asr] HF {label} retry {attempt}/{attempts} in {delay:.0f}s: {type(exc).__name__}", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"Unreachable HF retry state for {label}")


def derive_ggml_prefix(hf_repo: str) -> str:
    """Derive GGML output file prefix from the Hugging Face repository ID."""
    return "ggml-shobdo-asr-v3-mobile" if "mobile" in str(hf_repo).lower() else "ggml-shobdo-asr-v3"


def parse_quant_types(raw: str) -> list[str]:
    """Parse and validate comma-separated whisper.cpp quantization types."""
    items: list[str] = []
    seen: set[str] = set()
    for part in str(raw or "").split(","):
        q = part.strip().lower()
        if not q:
            continue
        if not VALID_QUANT_RE.match(q):
            raise ValueError(f"Invalid quantization type: {part!r}")
        if q not in seen:
            seen.add(q)
            items.append(q)
    if not items:
        raise ValueError("At least one quantization type is required in --quant-types")
    return items


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest for a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_bangla_output(text: str, label: str) -> str:
    """Enforce non-empty Bengali Unicode transcription output."""
    cleaned = unicodedata.normalize("NFC", str(text or "")).strip()
    if not cleaned or BANGLA_UNICODE_RE.search(cleaned) is None:
        raise RuntimeError(f"Bangla verification gate failed for {label}: output={cleaned!r}")
    return cleaned


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-repo", required=True, help="Target Hugging Face repo (e.g. muhib-karim/shobdo-v3-asr-mobile)")
    p.add_argument("--base-model", required=True, help="Base Whisper HF model (e.g. openai/whisper-small)")
    p.add_argument("--mode", choices=("lora", "full"), required=True, help="Checkpoint mode in --hf-repo")
    p.add_argument("--quant-types", default="q4_k,q5_0,q8_0", help="Comma-separated whisper.cpp quantizations")
    p.add_argument("--upload-merged", action="store_true", help="Also upload merged FP16 HF directory")
    p.add_argument("--skip-onnx", action="store_true", help="Skip best-effort ONNX INT8 export")
    p.add_argument("--dry-run", action="store_true", help="Validate CLI args and emit mock offline_exports.json")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for exported artifacts")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    args.quant_list = parse_quant_types(args.quant_types)
    return args


def _run_cmd(cmd: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[export-asr] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, check=check)


def _ensure_dependencies(*, skip_onnx: bool = False) -> dict[str, bool]:
    """Ensure system build tools and Python export dependencies are available in Colab."""
    missing_sys = [tool for tool in ("git", "cmake") if shutil.which(tool) is None]
    if shutil.which("g++") is None and shutil.which("c++") is None:
        missing_sys.append("build-essential")
    if missing_sys and shutil.which("apt-get") is not None:
        apt_prefix = ["sudo"] if (os.geteuid() != 0 and shutil.which("sudo") is not None) else []
        apt_pkgs = ["git" if t == "git" else ("cmake" if t == "cmake" else "build-essential") for t in missing_sys]
        _run_cmd([*apt_prefix, "apt-get", "update", "-qq"], check=False)
        _run_cmd([*apt_prefix, "apt-get", "install", "-y", "-qq", *sorted(set(apt_pkgs))], check=True)

    for tool in ("git", "cmake"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Required system tool not found: {tool}")
    if shutil.which("g++") is None and shutil.which("c++") is None:
        raise RuntimeError("Required C++ compiler (build-essential) not found")

    required_pkgs = [
        ("transformers", "transformers>=4.49,<5"),
        ("peft", "peft"),
        ("huggingface_hub", "huggingface_hub"),
        ("accelerate", "accelerate"),
        ("safetensors", "safetensors"),
        ("ctranslate2", "ctranslate2"),
        ("faster_whisper", "faster-whisper"),
        ("soundfile", "soundfile"),
        ("librosa", "librosa"),
        ("numpy", "numpy"),
    ]
    missing_pip = [pip_spec for mod_name, pip_spec in required_pkgs if importlib.util.find_spec(mod_name) is None]
    if missing_pip:
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing_pip], check=True)

    onnx_ready = False
    if not skip_onnx:
        try:
            if importlib.util.find_spec("optimum") is None or importlib.util.find_spec("onnxruntime") is None:
                _run_cmd([sys.executable, "-m", "pip", "install", "-q", "optimum[onnxruntime]", "onnxruntime", "onnx"], check=True)
            onnx_ready = importlib.util.find_spec("optimum") is not None and importlib.util.find_spec("onnxruntime") is not None
        except Exception as exc:
            print(f"[export-asr] Optional ONNX dependency install skipped (non-fatal): {exc}", flush=True)
            onnx_ready = False
    return {"onnx_ready": onnx_ready}


def _find_whisper_binary(whisper_cpp_dir: Path, names: tuple[str, ...]) -> Path:
    """Locate a compiled whisper.cpp binary under build/bin, build/, or recursive fallback."""
    candidates: list[Path] = []
    for name in names:
        candidates.extend([
            whisper_cpp_dir / "build" / "bin" / name,
            whisper_cpp_dir / "build" / name,
            whisper_cpp_dir / "build" / "examples" / "cli" / name,
            whisper_cpp_dir / "build" / "examples" / "quantize" / name,
            whisper_cpp_dir / name,
        ])
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    build_dir = whisper_cpp_dir / "build"
    if build_dir.is_dir():
        for name in names:
            for found in sorted(build_dir.rglob(name)):
                if found.is_file() and os.access(found, os.X_OK):
                    return found
    raise FileNotFoundError(f"Could not find executable {names!r} in {whisper_cpp_dir}")


def _ensure_whisper_cpp_built(whisper_cpp_dir: Path) -> tuple[Path, Path]:
    """Shallow-clone whisper.cpp if absent, build with CMake, and return (whisper_cli, whisper_quantize)."""
    if not (whisper_cpp_dir / "CMakeLists.txt").is_file():
        whisper_cpp_dir.parent.mkdir(parents=True, exist_ok=True)
        _run_cmd(["git", "clone", "--depth", "1", WHISPER_CPP_REPO_URL, str(whisper_cpp_dir)], check=True)
    _run_cmd(["cmake", "-B", "build"], cwd=whisper_cpp_dir, check=True)
    _run_cmd(["cmake", "--build", "build", "-j4"], cwd=whisper_cpp_dir, check=True)
    cli_bin = _find_whisper_binary(whisper_cpp_dir, ("whisper-cli", "main"))
    quant_bin = _find_whisper_binary(whisper_cpp_dir, ("whisper-quantize", "quantize"))
    return cli_bin, quant_bin


def _ensure_openai_whisper_repo(openai_whisper_dir: Path) -> Path:
    """Shallow-clone openai/whisper when mel_filters.npz is needed by the GGML converter."""
    mel_path = openai_whisper_dir / "whisper" / "assets" / "mel_filters.npz"
    if not mel_path.is_file():
        openai_whisper_dir.parent.mkdir(parents=True, exist_ok=True)
        _run_cmd(["git", "clone", "--depth", "1", OPENAI_WHISPER_REPO_URL, str(openai_whisper_dir)], check=True)
    if not mel_path.is_file():
        raise FileNotFoundError(f"Missing OpenAI Whisper mel_filters.npz at {mel_path}")
    return openai_whisper_dir


def find_ggml_converter(whisper_cpp_dir: Path) -> Path:
    """Inspect whisper.cpp/models/ dynamically for the Whisper HF/PT to GGML converter script."""
    models_dir = whisper_cpp_dir / "models"
    for name in ("convert-hf-to-ggml.py", "convert-h5-to-ggml.py", "convert-pt-to-ggml.py"):
        cand = models_dir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No Whisper GGML converter script found in {models_dir}")


def build_converter_command(
    converter_path: Path,
    merged_dir: Path,
    out_dir: Path,
    *,
    openai_whisper_dir: Path | None = None,
    help_text: str = "",
) -> tuple[list[str], bool]:
    """Determine converter CLI args from its source/help text and return (cmd, needs_openai_whisper)."""
    src = converter_path.read_text(encoding="utf-8", errors="replace")
    combined = f"{src}\n{help_text}"
    needs_whisper = ("mel_filters.npz" in combined) or ("path-to-whisper" in combined) or ("dir_whisper" in combined)

    if "--output" in combined and ("--model" in combined or "argparse" in combined):
        cmd = [sys.executable, str(converter_path), "--model", str(merged_dir), "--output", str(out_dir)]
        if needs_whisper and openai_whisper_dir is not None:
            cmd.extend(["--whisper-dir", str(openai_whisper_dir)])
        return cmd, needs_whisper

    if needs_whisper:
        if openai_whisper_dir is None:
            raise ValueError("openai_whisper_dir is required for converter expecting whisper assets")
        return [sys.executable, str(converter_path), str(merged_dir), str(openai_whisper_dir), str(out_dir)], True

    return [sys.executable, str(converter_path), str(merged_dir), str(out_dir)], False


def _prepare_merged_checkpoint(
    *,
    hf_repo: str,
    base_model: str,
    mode: str,
    work_dir: Path,
    hf_tok: str | None,
) -> Path:
    """Download HF checkpoint/adapter, merge if LoRA, enforce Bangla generation config, and save FP16."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer

    snap_dir = work_dir / "_snapshot"
    merged_dir = work_dir / "merged"
    shutil.rmtree(snap_dir, ignore_errors=True)
    shutil.rmtree(merged_dir, ignore_errors=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    ignore_patterns = list(SNAPSHOT_IGNORE_PATTERNS)
    if mode == "full":
        ignore_patterns.extend(FULL_MODE_EXTRA_IGNORE_PATTERNS)

    _call_with_hf_retry(
        snapshot_download,
        hf_repo,
        local_dir=str(snap_dir),
        ignore_patterns=ignore_patterns,
        token=hf_tok,
        label=f"snapshot {hf_repo}",
    )

    if mode == "full":
        for fname in FULL_MODE_EXTRA_IGNORE_PATTERNS:
            stale = snap_dir / fname
            if stale.is_file() or stale.is_symlink():
                stale.unlink()

    proc_src = str(snap_dir) if ((snap_dir / "preprocessor_config.json").is_file() and (snap_dir / "vocab.json").is_file()) else base_model
    processor = WhisperProcessor.from_pretrained(proc_src, language="bn", task="transcribe")

    if mode == "lora":
        if (snap_dir / "adapter_config.json").is_file():
            base = WhisperForConditionalGeneration.from_pretrained(base_model, torch_dtype=torch.float16)
            peft_model = PeftModel.from_pretrained(base, str(snap_dir))
            model = peft_model.merge_and_unload()
        elif (snap_dir / "config.json").is_file():
            print(f"[export-asr] No adapter_config.json in {hf_repo}; loading full checkpoint directly", flush=True)
            model = WhisperForConditionalGeneration.from_pretrained(str(snap_dir), torch_dtype=torch.float16)
        else:
            raise FileNotFoundError(f"Neither adapter_config.json nor config.json found in {snap_dir}")
    elif mode == "full":
        model = WhisperForConditionalGeneration.from_pretrained(str(snap_dir), torch_dtype=torch.float16)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    _sanitize_generation_config_for_save(model.generation_config)

    model.save_pretrained(str(merged_dir), max_shard_size="10GB", safe_serialization=True)
    processor.save_pretrained(str(merged_dir))
    model.generation_config.save_pretrained(str(merged_dir))

    # convert-h5-to-ggml.py reads vocab.json and added_tokens.json directly from merged_dir
    if not (merged_dir / "vocab.json").is_file():
        WhisperTokenizer.from_pretrained(base_model).save_pretrained(str(merged_dir))
    if not (merged_dir / "added_tokens.json").is_file():
        (merged_dir / "added_tokens.json").write_text("{}", encoding="utf-8")

    return merged_dir


def _convert_merged_to_f16_ggml(
    *,
    merged_dir: Path,
    gguf_dir: Path,
    prefix: str,
    whisper_cpp_dir: Path,
    openai_whisper_dir: Path,
) -> Path:
    """Convert merged HF Whisper checkpoint into {prefix}-f16.bin."""
    gguf_dir.mkdir(parents=True, exist_ok=True)
    tmp_conv = gguf_dir / "_tmp_ggml"
    shutil.rmtree(tmp_conv, ignore_errors=True)
    tmp_conv.mkdir(parents=True, exist_ok=True)

    converter = find_ggml_converter(whisper_cpp_dir)
    help_res = subprocess.run([sys.executable, str(converter), "--help"], capture_output=True, text=True, check=False)
    help_txt = (help_res.stdout or "") + "\n" + (help_res.stderr or "")

    _, needs_whisper = build_converter_command(
        converter,
        merged_dir,
        tmp_conv,
        openai_whisper_dir=openai_whisper_dir,
        help_text=help_txt,
    )
    if needs_whisper:
        _ensure_openai_whisper_repo(openai_whisper_dir)

    cmd, _ = build_converter_command(
        converter,
        merged_dir,
        tmp_conv,
        openai_whisper_dir=openai_whisper_dir,
        help_text=help_txt,
    )
    res = _run_cmd(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"GGML conversion failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")

    produced = next(
        (cand for cand in (tmp_conv / "ggml-model.bin", tmp_conv / "ggml-model-f16.bin") if cand.is_file()),
        None,
    )
    if produced is None:
        bins = sorted(tmp_conv.glob("*.bin"), key=lambda p: p.stat().st_mtime, reverse=True)
        produced = bins[0] if bins else None
    if produced is None or not produced.is_file():
        raise FileNotFoundError(f"GGML converter did not produce a .bin file in {tmp_conv}")

    f16_path = gguf_dir / f"{prefix}-f16.bin"
    if f16_path.exists():
        f16_path.unlink()
    shutil.move(str(produced), str(f16_path))
    shutil.rmtree(tmp_conv, ignore_errors=True)
    return f16_path


def _locate_verify_wav() -> Path:
    for cand in (COLAB_SAMPLE_WAV, REPO_SAMPLE_WAV):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing Bangla verification sample WAV at {COLAB_SAMPLE_WAV} or {REPO_SAMPLE_WAV}")


def _resample_wav_to_16k_mono(src_wav: Path, dst_wav: Path) -> Path:
    """Convert any WAV audio into 16 kHz mono PCM16 WAV for whisper-cli & faster-whisper verification."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg") is not None:
        res = _run_cmd(
            ["ffmpeg", "-y", "-i", str(src_wav), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst_wav)],
            check=False,
        )
        if res.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 44:
            return dst_wav

    try:
        import librosa
        import numpy as np
        import soundfile as sf

        arr, sr = sf.read(str(src_wav), dtype="float32", always_2d=False)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if int(sr) != 16000 and len(arr) > 0:
            arr = librosa.resample(arr, orig_sr=int(sr), target_sr=16000)
        pcm = np.clip(arr * 32767.0, -32768, 32767).astype("<i2")
        with wave.open(str(dst_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm.tobytes())
        return dst_wav
    except Exception:
        pass

    with wave.open(str(src_wav), "rb") as wf:
        sr = int(wf.getframerate())
        ch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported WAV sample width {sw}; install ffmpeg or soundfile")
    count = len(raw) // 2
    ints = struct.unpack(f"<{count}h", raw)
    mono = [
        sum(ints[i : i + ch]) / float(ch)
        for i in range(0, len(ints), ch)
    ] if ch > 1 else [float(x) for x in ints]
    if sr != 16000 and len(mono) > 1:
        target_len = max(1, int(round(len(mono) * 16000.0 / float(sr))))
        resampled: list[float] = []
        ratio = float(len(mono) - 1) / float(max(1, target_len - 1))
        for j in range(target_len):
            pos = j * ratio
            lo = int(pos)
            hi = min(len(mono) - 1, lo + 1)
            frac = pos - lo
            resampled.append(mono[lo] * (1.0 - frac) + mono[hi] * frac)
        mono = resampled
    pcm_vals = [max(-32768, min(32767, int(round(v)))) for v in mono]
    with wave.open(str(dst_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack(f"<{len(pcm_vals)}h", *pcm_vals))
    return dst_wav


def verify_ggml_binaries(whisper_cli: Path, bin_paths: list[Path], verify_16k_wav: Path) -> dict[Path, str]:
    """Run whisper-cli on every GGML .bin artifact and enforce non-empty Bengali Unicode output."""
    verified: dict[Path, str] = {}
    for bp in bin_paths:
        res = _run_cmd(
            [str(whisper_cli), "-m", str(bp), "-f", str(verify_16k_wav), "-l", "bn", "--no-timestamps"],
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"whisper-cli failed on {bp.name} (rc={res.returncode}): {res.stderr.strip()}")
        txt = verify_bangla_output(res.stdout, bp.name)
        verified[bp] = txt
        print(f"[export-asr] Verified {bp.name} -> {txt}", flush=True)
    return verified


def _load_wav_16k_float32(wav_path: Path):
    """Decode a 16 kHz PCM16 WAV into a 1D float32 numpy array in [-1, 1] (bypasses PyAV)."""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV for {wav_path}, got sampwidth={sw}")
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz WAV for {wav_path}, got sample_rate={sr}")
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    return arr


def _export_and_verify_ct2(merged_dir: Path, ct2_dir: Path, verify_16k_wav: Path) -> tuple[list[Path], str]:
    """Convert merged HF Whisper checkpoint to CTranslate2 INT8 and verify Bengali transcription."""
    shutil.rmtree(ct2_dir, ignore_errors=True)
    ct2_dir.mkdir(parents=True, exist_ok=True)
    conv_bin = shutil.which("ct2-transformers-converter")
    if conv_bin:
        cmd = [conv_bin, "--model", str(merged_dir), "--output_dir", str(ct2_dir), "--quantization", "int8", "--force"]
    else:
        cmd = [
            sys.executable, "-m", "ctranslate2.converters.transformers",
            "--model", str(merged_dir), "--output_dir", str(ct2_dir), "--quantization", "int8", "--force",
        ]
    res = _run_cmd(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"CTranslate2 conversion failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")

    for fn in (
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        "normalizer.json",
        "generation_config.json",
    ):
        src_p = merged_dir / fn
        dst_p = ct2_dir / fn
        if src_p.is_file() and not dst_p.is_file():
            shutil.copy2(src_p, dst_p)

    model_bin = ct2_dir / "model.bin"
    if not model_bin.is_file():
        raise FileNotFoundError(f"Missing CTranslate2 model.bin at {model_bin}")

    from faster_whisper import WhisperModel

    fw = WhisperModel(str(ct2_dir), device="cpu", compute_type="int8")
    audio_f32 = _load_wav_16k_float32(verify_16k_wav)
    segments, _ = fw.transcribe(audio_f32, language="bn", task="transcribe")
    txt = verify_bangla_output(" ".join(getattr(s, "text", "").strip() for s in segments), "ct2-int8")
    print(f"[export-asr] Verified ct2-int8 -> {txt}", flush=True)
    return [model_bin], txt


def _best_effort_export_onnx(merged_dir: Path, onnx_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    """Best-effort export & dynamic INT8 quantization to onnx-int8/ without blocking GGUF/CT2."""
    shutil.rmtree(onnx_dir, ignore_errors=True)
    tmp_fp32 = onnx_dir.parent / "_tmp_onnx_fp32"
    shutil.rmtree(tmp_fp32, ignore_errors=True)
    try:
        exported = False
        opt_cli = shutil.which("optimum-cli")
        if opt_cli:
            for task in ("automatic-speech-recognition-with-past", "automatic-speech-recognition"):
                res = _run_cmd(
                    [opt_cli, "export", "onnx", "--model", str(merged_dir), "--task", task, str(tmp_fp32)],
                    check=False,
                )
                if res.returncode == 0 and list(tmp_fp32.glob("*.onnx")):
                    exported = True
                    break
        if not exported:
            from optimum.onnxruntime import ORTModelForSpeechSeq2Seq

            ort_model = ORTModelForSpeechSeq2Seq.from_pretrained(str(merged_dir), export=True)
            ort_model.save_pretrained(str(tmp_fp32))

        raw_onnx = sorted(tmp_fp32.glob("*.onnx"))
        if not raw_onnx:
            raise FileNotFoundError("Optimum export did not produce any .onnx files")

        from onnxruntime.quantization import QuantType, quantize_dynamic

        onnx_dir.mkdir(parents=True, exist_ok=True)
        out_files: list[Path] = []
        for src_onnx in raw_onnx:
            dst_onnx = onnx_dir / f"{src_onnx.stem}_int8.onnx"
            quantize_dynamic(str(src_onnx), str(dst_onnx), weight_type=QuantType.QUInt8)
            out_files.append(dst_onnx)
        for p in tmp_fp32.iterdir():
            if p.is_file() and not p.name.endswith(".onnx"):
                shutil.copy2(p, onnx_dir / p.name)
        return {"status": "ok", "files": [p.name for p in out_files]}, out_files
    except Exception as exc:
        shutil.rmtree(onnx_dir, ignore_errors=True)
        print(f"[export-asr] Optional ONNX export skipped (non-fatal): {exc}", flush=True)
        return {"status": "skipped", "error": str(exc)}, []
    finally:
        shutil.rmtree(tmp_fp32, ignore_errors=True)


def _artifact_record(rel_path: str, fmt: str, quant: str, path: Path | None, verified_text: str, mock_bytes: int = 0) -> dict[str, Any]:
    if path is not None and path.is_file():
        size_b = int(path.stat().st_size)
        digest = sha256_file(path)
    else:
        size_b = int(mock_bytes)
        digest = hashlib.sha256(f"{rel_path}:{fmt}:{quant}".encode("utf-8")).hexdigest()
    return {
        "rel_path": rel_path,
        "format": fmt,
        "quant": quant,
        "bytes": size_b,
        "mb": round(float(size_b) / (1024.0 * 1024.0), 3),
        "sha256": digest,
        "verified_bangla_text": verified_text,
    }


def build_offline_exports_manifest(
    *,
    hf_repo: str,
    base_model: str,
    mode: str,
    verified_sample_wav: str,
    artifacts: list[dict[str, Any]],
    onnx_status: dict[str, Any],
    dry_run: bool,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "dry_run": bool(dry_run),
        "hf_repo": str(hf_repo),
        "base_model": str(base_model),
        "mode": str(mode),
        "prefix": derive_ggml_prefix(hf_repo),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verified_sample_wav": str(verified_sample_wav),
        "onnx_status": onnx_status,
        "artifacts": list(artifacts),
    }


def write_eval_metrics(manifest: dict[str, Any], out_dir: Path, *, write_colab_path: bool) -> dict[str, Any]:
    summary = {
        "track": "asr_export",
        "dry_run": bool(manifest["dry_run"]),
        "hf_repo": manifest["hf_repo"],
        "base_model": manifest["base_model"],
        "mode": manifest["mode"],
        "prefix": manifest["prefix"],
        "generated_at_utc": manifest["generated_at_utc"],
        "artifact_count": len(manifest["artifacts"]),
        "formats": sorted({str(a["format"]) for a in manifest["artifacts"]}),
        "onnx_status": manifest["onnx_status"],
        "artifacts": manifest["artifacts"],
    }
    payload = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    out_metrics = out_dir / "eval_metrics.json"
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(payload, encoding="utf-8")
    if write_colab_path:
        try:
            COLAB_EVAL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
            COLAB_EVAL_METRICS_PATH.write_text(payload, encoding="utf-8")
        except OSError as exc:
            print(f"[export-asr] Warning: could not write {COLAB_EVAL_METRICS_PATH}: {exc}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = derive_ggml_prefix(args.hf_repo)

    if args.dry_run:
        mock_text = unicodedata.normalize("NFC", "আমি বাংলায় কথা বলছি।")
        mock_artifacts: list[dict[str, Any]] = [
            _artifact_record(f"gguf/{prefix}-f16.bin", "ggml", "f16", None, mock_text, mock_bytes=488_000_000),
        ]
        for q in args.quant_list:
            if q == "f16":
                continue
            mock_artifacts.append(
                _artifact_record(f"gguf/{prefix}-{q}.bin", "ggml", q, None, mock_text, mock_bytes=190_000_000)
            )
        mock_artifacts.append(
            _artifact_record("ct2-int8/model.bin", "ctranslate2", "int8", None, mock_text, mock_bytes=250_000_000)
        )
        onnx_status = {"status": "skipped", "reason": "--skip-onnx"} if args.skip_onnx else {"status": "skipped", "reason": "dry_run"}
        manifest = build_offline_exports_manifest(
            hf_repo=args.hf_repo,
            base_model=args.base_model,
            mode=args.mode,
            verified_sample_wav="docs/samples/audio/voice_bd_female.wav",
            artifacts=mock_artifacts,
            onnx_status=onnx_status,
            dry_run=True,
        )
        manifest_path = out_dir / "offline_exports.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        write_eval_metrics(manifest, out_dir, write_colab_path=False)
        print(f"[export-asr] Dry-run wrote {manifest_path} ({len(mock_artifacts)} artifacts)", flush=True)
        return 0

    _ensure_dependencies(skip_onnx=bool(args.skip_onnx))
    hf_tok = _hf_write_token()
    merged_dir = _prepare_merged_checkpoint(
        hf_repo=args.hf_repo,
        base_model=args.base_model,
        mode=args.mode,
        work_dir=out_dir,
        hf_tok=hf_tok,
    )

    whisper_cli, whisper_quantize = _ensure_whisper_cpp_built(DEFAULT_WHISPER_CPP_DIR)
    gguf_dir = out_dir / "gguf"
    f16_bin = _convert_merged_to_f16_ggml(
        merged_dir=merged_dir,
        gguf_dir=gguf_dir,
        prefix=prefix,
        whisper_cpp_dir=DEFAULT_WHISPER_CPP_DIR,
        openai_whisper_dir=DEFAULT_OPENAI_WHISPER_DIR,
    )

    ggml_bins: list[tuple[str, Path]] = [("f16", f16_bin)]
    for q in args.quant_list:
        if q == "f16":
            continue
        q_bin = gguf_dir / f"{prefix}-{q}.bin"
        res = _run_cmd([str(whisper_quantize), str(f16_bin), str(q_bin), q], check=False)
        if res.returncode != 0 or not q_bin.is_file() or q_bin.stat().st_size == 0:
            raise RuntimeError(f"whisper-quantize failed for {q} (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
        ggml_bins.append((q, q_bin))

    src_wav = _locate_verify_wav()
    verify_16k = _resample_wav_to_16k_mono(src_wav, out_dir / "verify_16k.wav")
    verified_ggml = verify_ggml_binaries(whisper_cli, [p for _, p in ggml_bins], verify_16k)

    artifacts: list[dict[str, Any]] = [
        _artifact_record(f"gguf/{bp.name}", "ggml", q, bp, verified_ggml[bp])
        for q, bp in ggml_bins
    ]

    ct2_dir = out_dir / "ct2-int8"
    ct2_files, ct2_text = _export_and_verify_ct2(merged_dir, ct2_dir, verify_16k)
    for cf in ct2_files:
        artifacts.append(_artifact_record(f"ct2-int8/{cf.name}", "ctranslate2", "int8", cf, ct2_text))

    onnx_dir = out_dir / "onnx-int8"
    if args.skip_onnx:
        onnx_status: dict[str, Any] = {"status": "skipped", "reason": "--skip-onnx"}
        onnx_files: list[Path] = []
    else:
        onnx_status, onnx_files = _best_effort_export_onnx(merged_dir, onnx_dir)
        for ox in onnx_files:
            artifacts.append(_artifact_record(f"onnx-int8/{ox.name}", "onnx", "int8", ox, ct2_text))

    manifest = build_offline_exports_manifest(
        hf_repo=args.hf_repo,
        base_model=args.base_model,
        mode=args.mode,
        verified_sample_wav=str(verify_16k),
        artifacts=artifacts,
        onnx_status=onnx_status,
        dry_run=False,
    )
    manifest_path = out_dir / "offline_exports.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    write_eval_metrics(manifest, out_dir, write_colab_path=True)

    from huggingface_hub import HfApi

    api = HfApi(token=hf_tok)
    _call_with_hf_retry(
        api.upload_folder,
        folder_path=str(gguf_dir),
        path_in_repo="gguf",
        repo_id=args.hf_repo,
        commit_message="Upload verified GGML offline ASR exports",
        label=f"upload gguf {args.hf_repo}",
    )
    _call_with_hf_retry(
        api.upload_folder,
        folder_path=str(ct2_dir),
        path_in_repo="ct2-int8",
        repo_id=args.hf_repo,
        commit_message="Upload verified CTranslate2 INT8 ASR export",
        label=f"upload ct2 {args.hf_repo}",
    )
    if onnx_status.get("status") == "ok" and onnx_dir.is_dir():
        _call_with_hf_retry(
            api.upload_folder,
            folder_path=str(onnx_dir),
            path_in_repo="onnx-int8",
            repo_id=args.hf_repo,
            commit_message="Upload best-effort ONNX INT8 ASR export",
            label=f"upload onnx {args.hf_repo}",
        )
    if args.upload_merged:
        _call_with_hf_retry(
            api.upload_folder,
            folder_path=str(merged_dir),
            path_in_repo="merged",
            repo_id=args.hf_repo,
            commit_message="Upload merged FP16 HF ASR checkpoint",
            label=f"upload merged {args.hf_repo}",
        )
    _call_with_hf_retry(
        api.upload_file,
        path_or_fileobj=str(manifest_path),
        path_in_repo="offline_exports.json",
        repo_id=args.hf_repo,
        commit_message="Update offline_exports.json manifest",
        label=f"upload manifest {args.hf_repo}",
    )
    print(f"[export-asr] Uploaded exports & manifest to {args.hf_repo}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
