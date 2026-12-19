"""Offline Bangla dictation pipeline with pure-Python PCM16 VAD and lazy backends."""

from __future__ import annotations

from array import array
import hashlib
import hmac
import inspect
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any
import unicodedata
import wave

_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_BACKENDS: tuple[str, ...] = ("auto", "whisper-cli", "faster-whisper", "onnx-ctc")
_DRY_RUN_BANGLA_TEXT = unicodedata.normalize("NFC", "আমি বাংলায় কথা বলছি দাঁড়ি")

DICTATION_TIERS: dict[str, dict[str, str]] = {
    "mobile-q4_k": {
        "repo": "muhib-karim/shobdo-v3-asr-mobile",
        "format": "gguf",
        "quant": "q4_k",
        "filename_pattern": "gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin",
    },
    "mobile-q5_0": {
        "repo": "muhib-karim/shobdo-v3-asr-mobile",
        "format": "gguf",
        "quant": "q5_0",
        "filename_pattern": "gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin",
    },
    "flagship-q4_k": {
        "repo": "muhib-karim/shobdo-v3-asr",
        "format": "gguf",
        "quant": "q4_k",
        "filename_pattern": "gguf/ggml-shobdo-asr-v3-q4_k.bin",
    },
    "flagship-q5_0": {
        "repo": "muhib-karim/shobdo-v3-asr",
        "format": "gguf",
        "quant": "q5_0",
        "filename_pattern": "gguf/ggml-shobdo-asr-v3-q5_0.bin",
    },
    "ct2-int8": {
        "repo": "muhib-karim/shobdo-v3-asr-mobile",
        "format": "ct2",
        "quant": "int8",
        "filename_pattern": "ct2-int8/model.bin",
    },
    "flagship-ct2-int8": {
        "repo": "muhib-karim/shobdo-v3-asr",
        "format": "ct2",
        "quant": "int8",
        "filename_pattern": "ct2-int8/model.bin",
        "backend": "faster-whisper",
        "subdir": "ct2-int8",
    },
    "w2vbert-onnx": {
        "repo": "muhib-karim/shobdo-v3-asr-ctc",
        "format": "onnx",
        "quant": "int8",
        "filename_pattern": "onnx-int8/model_int8.onnx",
    },
}

_CACHE_LOCK = threading.RLock()
_ct2_cache: dict[tuple[str, str, str], Any] = {}
_ort_cache: dict[tuple[str, tuple[str, ...]], Any] = {}
_fe_cache: dict[str, Any] = {}


def _pcm16_to_int16_array(raw_pcm: bytes) -> array:
    from shobdo_v3._audio import pcm16_to_int16_array

    return pcm16_to_int16_array(raw_pcm)


def _downmix_pcm16_to_mono(raw_pcm: bytes, channels: int) -> bytes:
    from shobdo_v3._audio import downmix_pcm16_to_mono

    return downmix_pcm16_to_mono(raw_pcm, channels)


def _bridge_short_silence_gaps(active: list[bool], max_gap_frames: int) -> list[bool]:
    if max_gap_frames <= 0 or not active:
        return active
    bridged = list(active)
    last_true: int | None = None
    for idx, flag in enumerate(active):
        if flag:
            if last_true is not None and 1 < (idx - last_true) <= (max_gap_frames + 1):
                for fill_idx in range(last_true + 1, idx):
                    bridged[fill_idx] = True
            last_true = idx
    return bridged


def segment_speech_pcm16(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    *,
    frame_ms: int = 30,
    energy_threshold: float = 0.012,
    min_speech_ms: int = 240,
    max_chunk_s: float = 28.0,
    overlap_ms: int = 250,
) -> list[dict[str, Any]]:
    """Chunk mono PCM16 audio into speech segments using pure-Python RMS energy and ZCR."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if frame_ms <= 0:
        raise ValueError(f"frame_ms must be positive, got {frame_ms}")
    if max_chunk_s <= 0.0 or not math.isfinite(max_chunk_s):
        raise ValueError(f"max_chunk_s must be finite and positive, got {max_chunk_s}")
    if overlap_ms < 0:
        raise ValueError(f"overlap_ms must be non-negative, got {overlap_ms}")
    if not pcm_bytes or len(pcm_bytes) < 2:
        return []

    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    raw_pcm = pcm_bytes[:usable_len]
    samples = _pcm16_to_int16_array(raw_pcm)
    n_samples = len(samples)
    if n_samples == 0:
        return []

    frame_samples = max(1, int(round(float(sample_rate) * float(frame_ms) / 1000.0)))
    active_frames: list[bool] = []
    inv_full_scale = 1.0 / 32768.0

    for start_idx in range(0, n_samples, frame_samples):
        end_idx = min(n_samples, start_idx + frame_samples)
        frame_len = end_idx - start_idx
        sum_sq = 0
        crossings = 0
        prev_pos = samples[start_idx] >= 0
        for s_idx in range(start_idx, end_idx):
            val = samples[s_idx]
            sum_sq += val * val
            if s_idx > start_idx:
                curr_pos = val >= 0
                if curr_pos != prev_pos:
                    crossings += 1
                prev_pos = curr_pos
        rms = math.sqrt(float(sum_sq) / float(frame_len)) * inv_full_scale
        zcr = float(crossings) / float(max(1, frame_len - 1)) if frame_len > 1 else 0.0
        is_speech = (rms >= energy_threshold) and (0.002 <= zcr <= 0.75)
        active_frames.append(is_speech)

    max_gap_ms = min(150.0, max(0.0, float(min_speech_ms) * 0.5))
    max_gap_frames = min(4, max(0, int(round(max_gap_ms / float(frame_ms)))))
    smoothed = _bridge_short_silence_gaps(active_frames, max_gap_frames)

    min_speech_samples = max(0, int(round(float(min_speech_ms) * float(sample_rate) / 1000.0)))
    max_chunk_samples = max(1, int(round(float(max_chunk_s) * float(sample_rate))))
    overlap_samples = min(
        max_chunk_samples // 2,
        max(0, int(round(float(overlap_ms) * float(sample_rate) / 1000.0))),
    )

    chunks: list[dict[str, Any]] = []
    run_start: int | None = None
    for frame_idx, is_active in enumerate(smoothed + [False]):
        if is_active and run_start is None:
            run_start = frame_idx
        elif not is_active and run_start is not None:
            seg_start = run_start * frame_samples
            seg_end = min(n_samples, frame_idx * frame_samples)
            run_start = None
            if (seg_end - seg_start) < min_speech_samples:
                continue
            pos = seg_start
            while pos < seg_end:
                chunk_end = min(seg_end, pos + max_chunk_samples)
                chunks.append(
                    {
                        "start_ms": int(round(float(pos) * 1000.0 / float(sample_rate))),
                        "end_ms": int(round(float(chunk_end) * 1000.0 / float(sample_rate))),
                        "pcm_bytes": raw_pcm[pos * 2 : chunk_end * 2],
                        "duration_s": round(float(chunk_end - pos) / float(sample_rate), 4),
                    }
                )
                if chunk_end >= seg_end:
                    break
                pos = chunk_end - overlap_samples

    return chunks


def verify_file_sha256(path: Path, expected_sha256: str) -> bool:
    """Verify file SHA-256 fail-closed; returns True only on exact lowercase hex match."""
    if not isinstance(expected_sha256, str) or not _LOWER_SHA256_RE.fullmatch(expected_sha256):
        return False
    file_path = Path(path)
    if not file_path.is_file():
        return False
    hasher = hashlib.sha256()
    try:
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                hasher.update(chunk)
    except OSError:
        return False
    return hmac.compare_digest(hasher.hexdigest(), expected_sha256)


def fetch_offline_export_catalog(
    repo_id: str,
    *,
    local_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Load offline_exports.json from a local path or lazily from Hugging Face Hub."""
    if local_manifest_path is not None:
        manifest_path = Path(local_manifest_path)
        if not manifest_path.is_file():
            raise RuntimeError(f"Offline export catalog not found at {manifest_path}")
    else:
        clean_repo = str(repo_id or "").strip()
        if not clean_repo:
            raise RuntimeError("Repository ID must be non-empty to fetch offline_exports.json")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                f"huggingface_hub is required to fetch offline_exports.json from {clean_repo!r}"
            ) from exc
        try:
            downloaded = hf_hub_download(repo_id=clean_repo, filename="offline_exports.json")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to fetch offline_exports.json from {clean_repo!r}: {exc}"
            ) from exc
        manifest_path = Path(downloaded)
        if not manifest_path.is_file():
            raise RuntimeError(f"Downloaded offline_exports.json missing at {manifest_path}")

    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Invalid offline_exports.json at {manifest_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"offline_exports.json at {manifest_path} must be a JSON object")
    return payload


def _normalize_format_family(fmt: str, rel_path: str) -> str:
    probe = f"{fmt} {rel_path}".lower()
    if "ctranslate2" in probe or "ct2" in probe:
        return "ct2"
    if "onnx" in probe:
        return "onnx"
    if "ggml" in probe or "gguf" in probe or rel_path.lower().endswith(".bin"):
        return "gguf"
    return fmt.lower().strip()


def select_export_artifact(
    catalog: dict[str, Any],
    tier: str = "mobile-q5_0",
) -> dict[str, Any] | None:
    """Select the matching artifact entry from an offline_exports.json catalog for a tier."""
    if not isinstance(catalog, dict):
        return None
    tier_key = str(tier or "").strip().lower()
    tier_meta = DICTATION_TIERS.get(tier_key)
    if tier_meta is None:
        return None

    items: list[dict[str, Any]] = []
    for key in ("artifacts", "exports", "files"):
        raw = catalog.get(key)
        if isinstance(raw, list):
            items.extend(entry for entry in raw if isinstance(entry, dict))

    target_rel = tier_meta["filename_pattern"]
    target_name = Path(target_rel).name
    catalog_repo = str(catalog.get("hf_repo") or "").strip().lower()

    for item in items:
        if str(item.get("status") or "").strip().lower() in ("failed", "error", "skipped"):
            continue
        rel = str(
            item.get("rel_path")
            or item.get("path_in_repo")
            or item.get("path")
            or item.get("filename")
            or ""
        ).strip().lstrip("./")
        if rel == target_rel or (rel and Path(rel).name == target_name and tier_key not in ("ct2-int8", "flagship-ct2-int8")):
            if tier_key.startswith("flagship-") and "mobile" in f"{rel.lower()} {catalog_repo}":
                continue
            if tier_key.startswith("mobile-") and catalog_repo and "mobile" not in f"{rel.lower()} {catalog_repo}":
                continue
            return dict(item)
        if tier_key in ("ct2-int8", "flagship-ct2-int8") and rel == "ct2-int8/model.bin":
            if tier_key == "flagship-ct2-int8" and "mobile" in f"{rel.lower()} {catalog_repo}":
                continue
            return dict(item)

    for item in items:
        if str(item.get("status") or "").strip().lower() in ("failed", "error", "skipped"):
            continue
        rel = str(
            item.get("rel_path")
            or item.get("path_in_repo")
            or item.get("path")
            or item.get("filename")
            or ""
        ).strip().lstrip("./")
        fmt_family = _normalize_format_family(str(item.get("format") or ""), rel)
        quant = str(item.get("quant") or "").strip().lower()
        if fmt_family != tier_meta["format"] or quant != tier_meta["quant"]:
            continue
        if tier_key.startswith("mobile-") and "mobile" not in f"{rel.lower()} {catalog_repo}":
            continue
        if tier_key.startswith("flagship-") and "mobile" in f"{rel.lower()} {catalog_repo}":
            continue
        return dict(item)

    return None


def _inspect_wav_and_segment(audio_path: Path) -> tuple[float, int, list[dict[str, Any]]]:
    if audio_path.suffix.lower() != ".wav":
        from shobdo_v3._audio import TARGET_SAMPLE_RATE, load_audio_pcm16_mono

        mono_pcm16, sample_rate, duration_s = load_audio_pcm16_mono(audio_path, target_sr=TARGET_SAMPLE_RATE)
        segments = segment_speech_pcm16(mono_pcm16, sample_rate=sample_rate) if mono_pcm16 else []
        return duration_s, sample_rate, segments

    try:
        with wave.open(str(audio_path), "rb") as wf:
            channels = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            sample_rate = int(wf.getframerate())
            n_frames = int(wf.getnframes())
            comptype = str(wf.getcomptype())
            if channels < 1 or sampwidth not in (1, 2, 3, 4) or sample_rate <= 0 or n_frames < 0:
                raise ValueError(
                    f"Invalid WAV metadata in {audio_path}: "
                    f"channels={channels}, sampwidth={sampwidth}, sample_rate={sample_rate}, n_frames={n_frames}"
                )
            if comptype != "NONE":
                raise ValueError(f"Unsupported compressed WAV type {comptype!r} in {audio_path}")
            duration_s = round(float(n_frames) / float(sample_rate), 4)
            raw_frames = wf.readframes(n_frames) if sampwidth == 2 and n_frames > 0 else b""
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"Invalid WAV audio file {audio_path}: {exc}") from exc

    if sampwidth != 2 or not raw_frames:
        return duration_s, sample_rate, []

    mono_pcm16 = _downmix_pcm16_to_mono(raw_frames, channels)
    segments = segment_speech_pcm16(mono_pcm16, sample_rate=sample_rate)
    return duration_s, sample_rate, segments


def _enforce_expected_sha256(target_path: Path, expected_sha256: str | None) -> bool:
    if expected_sha256 is None:
        return False
    if not verify_file_sha256(target_path, expected_sha256):
        raise ValueError(f"Fail-closed SHA-256 verification failed for {target_path}")
    return True


def _resolve_ct2_device_and_compute_type(
    device: str | None = None,
    compute_type: str | None = None,
) -> tuple[str, str]:
    dev = str(device or "auto").strip().lower()
    if dev in ("", "auto"):
        has_cuda = False
        try:
            import ctranslate2

            has_cuda = int(ctranslate2.get_cuda_device_count()) > 0
        except Exception:
            has_cuda = False
        dev = "cuda" if has_cuda else "cpu"
    elif dev.startswith("cuda"):
        dev = "cuda"
    else:
        dev = "cpu"

    ctype = str(compute_type or "auto").strip().lower()
    if ctype in ("", "auto"):
        ctype = "float16" if dev == "cuda" else "int8"
    return dev, ctype


def _stitch_chunk_texts(chunks: list[str], max_overlap_words: int = 12) -> str:
    merged: list[str] = []
    for raw in chunks:
        words = str(raw or "").split()
        if not words:
            continue
        limit = min(int(max_overlap_words), len(merged), len(words))
        overlap = 0
        for k in range(limit, 0, -1):
            if merged[-k:] == words[:k]:
                overlap = k
                break
        merged.extend(words[overlap:])
    return " ".join(merged).strip()


class OfflineDictationPipeline:
    """Offline Bangla dictation pipeline supporting whisper-cli, faster-whisper, onnx-ctc, and dry-run."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        repo_id: str | None = None,
        tier: str = "mobile-q5_0",
        *,
        device: str | None = None,
        compute_type: str | None = None,
    ) -> None:
        norm_tier = str(tier or "").strip().lower()
        if norm_tier not in DICTATION_TIERS:
            raise ValueError(f"Unsupported tier {tier!r}; expected one of {tuple(DICTATION_TIERS)}")
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else None
        self.repo_id = str(repo_id or DICTATION_TIERS[norm_tier]["repo"]).strip()
        self.tier = norm_tier
        self.device = device
        self.compute_type = compute_type
        self._ct2_cache = _ct2_cache
        self._ort_cache = _ort_cache
        self._fe_cache = _fe_cache

    def _resolve_ggml_model(self, model_path: str | Path | None) -> Path:
        if model_path is not None:
            cand = Path(model_path)
            if not cand.is_file():
                raise FileNotFoundError(f"GGML model file not found: {cand}")
            return cand

        rel_pattern = DICTATION_TIERS[self.tier]["filename_pattern"]
        if self.cache_dir is not None:
            for cand in (self.cache_dir / rel_pattern, self.cache_dir / Path(rel_pattern).name):
                if cand.is_file():
                    return cand

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to download GGML model when model_path is omitted"
            ) from exc

        downloaded = hf_hub_download(
            repo_id=self.repo_id,
            filename=rel_pattern,
            cache_dir=str(self.cache_dir) if self.cache_dir else None,
        )
        return Path(downloaded)

    def _resolve_ct2_dir(self, model_path: str | Path | None) -> tuple[Path, Path]:
        if model_path is not None:
            mp = Path(model_path)
            if mp.is_dir():
                target_bin = mp / "model.bin"
                if not target_bin.is_file():
                    raise FileNotFoundError(f"CTranslate2 model.bin not found in {mp}")
                return mp, target_bin
            if mp.is_file():
                return mp.parent, mp
            raise FileNotFoundError(f"CTranslate2 model path not found: {mp}")

        if self.cache_dir is not None:
            cached_ct2 = self.cache_dir / "ct2-int8"
            if (cached_ct2 / "model.bin").is_file():
                return cached_ct2, cached_ct2 / "model.bin"

        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to download ct2-int8 when model_path is omitted"
            ) from exc

        snap_dir = snapshot_download(
            self.repo_id,
            allow_patterns=["ct2-int8/*"],
            cache_dir=str(self.cache_dir) if self.cache_dir else None,
        )
        ct2_dir = Path(snap_dir) / "ct2-int8"
        target_bin = ct2_dir / "model.bin"
        if not target_bin.is_file():
            raise FileNotFoundError(f"CTranslate2 model.bin not found at {target_bin}")
        return ct2_dir, target_bin

    def _resolve_onnx_ctc_dir(self, model_path: str | Path | None) -> tuple[Path, Path]:
        if model_path is not None:
            mp = Path(model_path)
            if mp.is_dir():
                target_onnx = mp / "model_int8.onnx"
                if not target_onnx.is_file():
                    cand = next(iter(sorted(mp.glob("*.onnx"))), None)
                    if cand is None:
                        raise FileNotFoundError(f"ONNX CTC model not found in {mp}")
                    target_onnx = cand
                return mp, target_onnx
            if mp.is_file():
                return mp.parent, mp
            raise FileNotFoundError(f"ONNX CTC model path not found: {mp}")

        if self.cache_dir is not None:
            cached_onnx = self.cache_dir / "onnx-int8"
            if (cached_onnx / "model_int8.onnx").is_file():
                return cached_onnx, cached_onnx / "model_int8.onnx"

        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to download onnx-int8 when model_path is omitted"
            ) from exc

        snap_dir = snapshot_download(
            self.repo_id,
            allow_patterns=["onnx-int8/*"],
            cache_dir=str(self.cache_dir) if self.cache_dir else None,
        )
        onnx_dir = Path(snap_dir) / "onnx-int8"
        target_onnx = onnx_dir / "model_int8.onnx"
        if not target_onnx.is_file():
            raise FileNotFoundError(f"ONNX CTC model not found at {target_onnx}")
        return onnx_dir, target_onnx

    def _run_onnx_ctc(
        self,
        audio_path: Path,
        *,
        model_path: str | Path | None,
        expected_sha256: str | None,
        kenlm_model_path: str | Path | None = None,
    ) -> tuple[str, bool]:
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime and numpy are required for onnx-ctc inference"
            ) from exc

        onnx_dir, onnx_file = self._resolve_onnx_ctc_dir(model_path)
        sha256_verified = _enforce_expected_sha256(onnx_file, expected_sha256)

        vocab_path = onnx_dir / "vocab.json"
        if vocab_path.is_file():
            vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        else:
            vocab = {"[PAD]": 0, "[UNK]": 1, "|": 2, "'": 3}

        from shobdo_v3._audio import load_audio_float32

        wav_arr, _ = load_audio_float32(audio_path, target_sr=16000)

        try:
            from transformers import SeamlessM4TFeatureExtractor
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for onnx-ctc feature extraction (SeamlessM4TFeatureExtractor); "
                "install transformers to run w2vbert-onnx inference"
            ) from exc

        fe_src = str(onnx_dir) if (onnx_dir / "preprocessor_config.json").is_file() else "facebook/w2v-bert-2.0"
        with _CACHE_LOCK:
            fe = _fe_cache.get(fe_src)
        if fe is None or (isinstance(SeamlessM4TFeatureExtractor, type) and type(fe) is not SeamlessM4TFeatureExtractor):
            try:
                fe = SeamlessM4TFeatureExtractor.from_pretrained(fe_src)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load SeamlessM4TFeatureExtractor from {fe_src!r} via transformers: {exc}"
                ) from exc
            with _CACHE_LOCK:
                _fe_cache[fe_src] = fe
        try:
            inp = fe([wav_arr], sampling_rate=16000, padding=True, return_tensors="np")
            feats_np = np.asarray(inp["input_features"], dtype=np.float32)
            mask_np = np.asarray(inp["attention_mask"], dtype=np.int64)
        except Exception as exc:
            raise RuntimeError(
                f"SeamlessM4TFeatureExtractor (transformers) failed extracting features for {audio_path}: {exc}"
            ) from exc

        providers = ("CPUExecutionProvider",)
        ort_key = (str(onnx_file.resolve()), providers)
        with _CACHE_LOCK:
            sess = _ort_cache.get(ort_key)
        if sess is None or (isinstance(ort.InferenceSession, type) and not isinstance(sess, ort.InferenceSession)):
            sess = ort.InferenceSession(str(onnx_file), providers=list(providers))
            with _CACHE_LOCK:
                _ort_cache[ort_key] = sess
        logits = sess.run(None, {"input_features": feats_np, "attention_mask": mask_np})[0]

        raw_text = ""
        if kenlm_model_path is not None and Path(kenlm_model_path).is_file():
            try:
                from pyctcdecode import build_ctcdecoder

                inv = {int(idx): tok for tok, idx in vocab.items()}
                labels = [
                    "" if inv.get(i) == "[PAD]" else ("?" if inv.get(i) == "[UNK]" else (" " if inv.get(i) == "|" else inv.get(i, "")))
                    for i in range(len(inv))
                ]
                dec = build_ctcdecoder(labels=labels, kenlm_model_path=str(kenlm_model_path), alpha=0.55, beta=1.5)
                raw_text = str(dec.decode(np.asarray(logits[0], dtype=np.float32), beam_width=64))
            except Exception:
                raw_text = ""

        if not raw_text:
            inv = {int(idx): tok for tok, idx in vocab.items()}
            pad_id = int(vocab.get("[PAD]", 0))
            unk_id = int(vocab.get("[UNK]", 1))
            pred_ids = np.argmax(logits[0], axis=-1).tolist()
            chars: list[str] = []
            prev_id: int | None = None
            for tid in pred_ids:
                if tid != prev_id and tid not in (pad_id, unk_id):
                    tok = inv.get(int(tid), "")
                    chars.append(" " if tok == "|" else tok)
                prev_id = int(tid)
            raw_text = "".join(chars).strip()

        return raw_text, sha256_verified

    def _run_whisper_cli(
        self,
        cli_bin: str,
        audio_path: Path,
        *,
        model_path: str | Path | None,
        expected_sha256: str | None,
    ) -> tuple[str, bool]:
        model_file = self._resolve_ggml_model(model_path)
        sha256_verified = _enforce_expected_sha256(model_file, expected_sha256)
        proc = subprocess.run(
            [cli_bin, "-m", str(model_file), "-f", str(audio_path), "-l", "bn", "--no-timestamps"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"whisper-cli failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return proc.stdout.strip(), sha256_verified

    def _run_faster_whisper(
        self,
        audio_path: Path,
        *,
        model_path: str | Path | None,
        expected_sha256: str | None,
    ) -> tuple[str, bool]:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed; install faster-whisper or use whisper-cli"
            ) from exc

        ct2_dir, target_bin = self._resolve_ct2_dir(model_path)
        sha256_verified = _enforce_expected_sha256(target_bin, expected_sha256)
        fw_device, fw_compute_type = _resolve_ct2_device_and_compute_type(self.device, self.compute_type)
        ct2_key = (str(ct2_dir.resolve()), fw_device, fw_compute_type)
        with _CACHE_LOCK:
            fw_model = _ct2_cache.get(ct2_key)
        if fw_model is None or (isinstance(WhisperModel, type) and type(fw_model) is not WhisperModel):
            fw_model = WhisperModel(str(ct2_dir), device=fw_device, compute_type=fw_compute_type)
            with _CACHE_LOCK:
                _ct2_cache[ct2_key] = fw_model

        fw_kwargs: dict[str, Any] = {"language": "bn", "task": "transcribe"}
        try:
            params = inspect.signature(fw_model.transcribe).parameters
            if "vad_filter" in params:
                fw_kwargs["vad_filter"] = True
            if "condition_on_previous_text" in params:
                fw_kwargs["condition_on_previous_text"] = False
        except (TypeError, ValueError):
            pass

        from shobdo_v3._audio import load_audio_for_faster_whisper

        segments, _ = fw_model.transcribe(load_audio_for_faster_whisper(audio_path), **fw_kwargs)
        raw_text = " ".join(
            str(getattr(seg, "text", "")).strip()
            for seg in segments
            if str(getattr(seg, "text", "")).strip()
        ).strip()
        return raw_text, sha256_verified

    def transcribe_audio(
        self,
        audio_path: str | Path,
        *,
        backend: str = "auto",
        spoken_punctuation: bool = True,
        dedup: bool = True,
        dry_run: bool = False,
        model_path: str | Path | None = None,
        expected_sha256: str | None = None,
        kenlm_model_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Validate WAV metadata, segment PCM16 speech, run backend, and post-process text."""
        from shobdo_v3.postprocess import postprocess_dictation_text

        norm_backend = str(backend or "auto").strip().lower().replace("_", "-")
        if norm_backend not in _VALID_BACKENDS:
            raise ValueError(f"Unsupported backend {backend!r}; expected one of {_VALID_BACKENDS}")

        audio_p = Path(audio_path)
        sample_rate = 16000
        if audio_p.is_file():
            duration_s, sample_rate, vad_segments = _inspect_wav_and_segment(audio_p)
        elif dry_run:
            duration_s, vad_segments = 0.0, []
        else:
            raise FileNotFoundError(f"Audio file not found: {audio_p}")

        def _dispatch_one(target_path: Path, sha_to_check: str | None) -> tuple[str, bool, str]:
            if norm_backend == "whisper-cli":
                cli_bin = shutil.which("whisper-cli")
                if not cli_bin:
                    raise RuntimeError(
                        "whisper-cli binary not found in PATH; install whisper.cpp or pass backend='faster-whisper'"
                    )
                txt, verified = self._run_whisper_cli(
                    cli_bin,
                    target_path,
                    model_path=model_path,
                    expected_sha256=sha_to_check,
                )
                return txt, verified, "whisper-cli"
            if norm_backend == "faster-whisper":
                txt, verified = self._run_faster_whisper(
                    target_path,
                    model_path=model_path,
                    expected_sha256=sha_to_check,
                )
                return txt, verified, "faster-whisper"
            if norm_backend == "onnx-ctc":
                txt, verified = self._run_onnx_ctc(
                    target_path,
                    model_path=model_path,
                    expected_sha256=sha_to_check,
                    kenlm_model_path=kenlm_model_path,
                )
                return txt, verified, "onnx-ctc"

            cli_bin = shutil.which("whisper-cli")
            mp_str = str(model_path) if model_path is not None else ""
            is_onnx_target = (
                self.tier == "w2vbert-onnx"
                or (
                    model_path is not None
                    and (
                        Path(mp_str).suffix.lower() == ".onnx"
                        or (Path(model_path).is_dir() and (Path(model_path) / "model_int8.onnx").is_file())
                    )
                )
            )
            is_ct2_target = (
                self.tier in ("ct2-int8", "flagship-ct2-int8")
                or (model_path is not None and (Path(model_path).is_dir() or Path(mp_str).name == "model.bin"))
            )
            if is_onnx_target:
                txt, verified = self._run_onnx_ctc(
                    target_path,
                    model_path=model_path,
                    expected_sha256=sha_to_check,
                    kenlm_model_path=kenlm_model_path,
                )
                return txt, verified, "onnx-ctc"
            if not is_ct2_target and cli_bin:
                txt, verified = self._run_whisper_cli(
                    cli_bin,
                    target_path,
                    model_path=model_path,
                    expected_sha256=sha_to_check,
                )
                return txt, verified, "whisper-cli"
            if model_path is not None and not is_ct2_target and not cli_bin:
                raise RuntimeError(
                    f"whisper-cli binary not found in PATH for GGML model {model_path}"
                )
            txt, verified = self._run_faster_whisper(
                target_path,
                model_path=model_path,
                expected_sha256=sha_to_check,
            )
            return txt, verified, "faster-whisper"

        sha256_verified = False
        if dry_run:
            raw_text = _DRY_RUN_BANGLA_TEXT
            used_backend = norm_backend
        elif duration_s > 28.0 and len(vad_segments) > 1:
            from shobdo_v3._audio import write_pcm16_wav

            chunk_texts: list[str] = []
            used_backend = norm_backend
            with tempfile.TemporaryDirectory(prefix="shobdo_vad_chunks_") as tmpdir:
                tmp_root = Path(tmpdir)
                for seg_idx, seg in enumerate(vad_segments):
                    chunk_wav = write_pcm16_wav(
                        tmp_root / f"seg_{seg_idx:04d}.wav",
                        seg["pcm_bytes"],
                        sample_rate=sample_rate,
                        channels=1,
                    )
                    seg_text, seg_verified, seg_backend = _dispatch_one(
                        chunk_wav,
                        expected_sha256 if seg_idx == 0 else None,
                    )
                    sha256_verified = sha256_verified or seg_verified
                    used_backend = seg_backend
                    if seg_text.strip():
                        chunk_texts.append(seg_text.strip())
            raw_text = _stitch_chunk_texts(chunk_texts)
        else:
            raw_text, sha256_verified, used_backend = _dispatch_one(audio_p, expected_sha256)

        raw_nfc = unicodedata.normalize("NFC", str(raw_text or "")).strip()
        final_text = postprocess_dictation_text(
            raw_nfc,
            spoken_punctuation=spoken_punctuation,
            dedup=dedup,
        )
        json_segments = [
            {
                "start_ms": int(seg["start_ms"]),
                "end_ms": int(seg["end_ms"]),
                "duration_s": float(seg["duration_s"]),
                "bytes": len(seg["pcm_bytes"]),
            }
            for seg in vad_segments
        ]
        return {
            "status": "ok",
            "dry_run": bool(dry_run),
            "text": final_text,
            "raw_text": raw_nfc,
            "segments": json_segments,
            "backend": used_backend,
            "tier": self.tier,
            "duration_s": float(duration_s) if math.isfinite(float(duration_s)) else 0.0,
            "sha256_verified": bool(sha256_verified),
        }

    def transcribe_ensemble(
        self,
        audio_path: str | Path,
        *,
        backends: tuple[str, ...] = ("whisper-cli", "faster-whisper"),
        weights: list[float] | None = None,
        spoken_punctuation: bool = True,
        dedup: bool = True,
        dry_run: bool = False,
        model_paths: dict[str, str | Path] | None = None,
        kenlm_model_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run multiple offline ASR backends and combine their outputs via weighted ROVER word voting."""
        from shobdo_v3.ensemble import rover_vote
        from shobdo_v3.postprocess import postprocess_dictation_text

        bk_list = [str(b).strip().lower().replace("_", "-") for b in backends if str(b).strip()]
        if not bk_list:
            raise ValueError("backends must contain at least one valid backend")
        mp_map = dict(model_paths or {})
        votes: list[dict[str, Any]] = []
        hyps: list[str] = []
        used_backends: list[str] = []
        duration_s = 0.0

        for bk in bk_list:
            res = self.transcribe_audio(
                audio_path,
                backend=bk,
                spoken_punctuation=False,
                dedup=False,
                dry_run=dry_run,
                model_path=mp_map.get(bk),
                kenlm_model_path=kenlm_model_path,
            )
            duration_s = float(res.get("duration_s") or duration_s)
            raw_h = str(res.get("raw_text") or "")
            hyps.append(raw_h)
            used_backends.append(str(res.get("backend") or bk))
            votes.append({
                "backend": str(res.get("backend") or bk),
                "raw_text": raw_h,
                "sha256_verified": bool(res.get("sha256_verified")),
            })

        voted_raw = rover_vote(hyps, weights=weights)
        final_text = postprocess_dictation_text(
            voted_raw,
            spoken_punctuation=spoken_punctuation,
            dedup=dedup,
        )
        return {
            "status": "ok",
            "dry_run": bool(dry_run),
            "text": final_text,
            "raw_text": voted_raw,
            "votes": votes,
            "backends": used_backends,
            "duration_s": float(duration_s) if math.isfinite(float(duration_s)) else 0.0,
        }


__all__ = [
    "DICTATION_TIERS",
    "OfflineDictationPipeline",
    "fetch_offline_export_catalog",
    "segment_speech_pcm16",
    "select_export_artifact",
    "verify_file_sha256",
]
