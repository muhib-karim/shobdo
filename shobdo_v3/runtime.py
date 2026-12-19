"""Shobdo v3.5.0 runtime engine with lazy HF model loaders and pure-Python DGDA grounding."""

from __future__ import annotations

from array import array
import importlib.util
import inspect
import io
import json
import logging
import math
from pathlib import Path
import re
import shutil
import sys
import threading
from typing import Any
import unicodedata
import wave

from shobdo_v3.pharma_bd import BD_MEDICINES, schedule_to_spoken_bangla, verify_and_ground_medicine

_logger = logging.getLogger(__name__)

V3_VERSION = "3.5.0"

HF_REPOS: dict[str, str] = {
    "asr": "muhib-karim/shobdo-v3-asr",
    "asr_mobile": "muhib-karim/shobdo-v3-asr-mobile",
    "doc": "muhib-karim/shobdo-v3-doc",
    "tts": "muhib-karim/shobdo-v3-tts",
    "asr_ctc": "muhib-karim/shobdo-v3-asr-ctc",
    "asr_qwen": "muhib-karim/shobdo-v3-asr-qwen",
    "rescorer": "muhib-karim/shobdo-v3-rescorer",
}

ASR_BASE_MODEL = "openai/whisper-large-v3-turbo"
ASR_MOBILE_BASE_MODEL = "openai/whisper-small"
DOC_BASE_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
TTS_BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

DOC_MODES: tuple[str, ...] = ("auto", "handwriting", "porcha", "prescription")

_DOC_PROMPTS: dict[str, str] = {
    "auto": (
        "Read this Bangladeshi document image accurately in Unicode. "
        "Output JSON if it is a medical prescription, Markdown with an HTML <table> if it is a Porcha/Khatian, "
        "or clean Unicode Bangla text otherwise."
    ),
    "handwriting": "Transcribe the complete handwritten Bangla text in this document image accurately in Unicode.",
    "porcha": (
        "Extract this Bangladeshi Khatian/Porcha document accurately into Markdown with an exact HTML <table> "
        "containing all columns and rows."
    ),
    "prescription": (
        "Read this Bangladeshi medical prescription photo accurately. "
        "Output valid JSON with keys 'doc_type', 'medicines' (each with brand, generic, strength, form, dosage, timing, duration), "
        "and 'spoken_bangla'."
    ),
}

_BACKEND_PACKAGES: tuple[str, ...] = ("torch", "transformers", "peft", "qwen_tts", "PIL")
_DICTATION_BACKEND_PACKAGES: tuple[str, ...] = (
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "huggingface_hub",
    "soundfile",
    "pyctcdecode",
)


def _probe_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ValueError:
        return name in sys.modules and sys.modules[name] is not None


def probe_v3_backends() -> dict[str, bool]:
    """Probe optional v3 GPU/VLM/TTS and dictation backends without importing any of them."""
    status = {pkg: _probe_module(pkg) for pkg in (*_BACKEND_PACKAGES, *_DICTATION_BACKEND_PACKAGES)}
    status["whisper_cli"] = shutil.which("whisper-cli") is not None
    return status


def _encode_pcm16_wav_bytes(samples: list[float], sample_rate: int = 24000) -> bytes:
    """Encode mono [-1, 1] float samples into a 16-bit PCM WAV byte buffer using stdlib only."""
    buf = array(
        "h",
        [
            max(-32768, min(32767, round(float(x) * 32767.0)))
            for x in samples
        ],
    )
    if sys.byteorder != "little":
        buf.byteswap()
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(buf.tobytes())
    return bio.getvalue()


def _probe_wav_metadata(path: Path) -> tuple[float, int]:
    """Return (duration_s, sample_rate) for a WAV file via stdlib wave, or (0.0, 16000)."""
    from shobdo_v3._audio import probe_wav_metadata

    return probe_wav_metadata(path)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from model output, tolerating markdown fences."""
    cleaned = str(raw_text or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _synthesize_dry_run_wave(sample_rate: int = 24000, duration_s: float = 0.25) -> list[float]:
    """Generate a smooth low-amplitude 24 kHz sine wave for dry-run WAV verification."""
    n_samples = max(1, int(round(sample_rate * duration_s)))
    fade = min(400, n_samples // 4)
    out: list[float] = []
    for i in range(n_samples):
        env = 1.0
        if fade > 0:
            if i < fade:
                env = float(i) / float(fade)
            elif i >= n_samples - fade:
                env = float(n_samples - 1 - i) / float(fade)
        out.append(0.15 * env * math.sin(2.0 * math.pi * 220.0 * float(i) / float(sample_rate)))
    return out


def _dry_run_prescription_payload() -> dict[str, Any]:
    meds = [
        {
            "brand": "Napa",
            "generic": "Paracetamol",
            "strength": "500mg",
            "form": "Tab",
            "dosage": "1+0+1",
            "timing": "খাওয়ার পর",
            "duration": "৫ দিন",
        },
        {
            "brand": "Sergel",
            "generic": "Esomeprazole",
            "strength": "20mg",
            "form": "Cap",
            "dosage": "1+0+0",
            "timing": "খাওয়ার আগে",
            "duration": "১৪ দিন",
        },
    ]
    return {
        "doc_type": "prescription",
        "medicines": meds,
        "spoken_bangla": schedule_to_spoken_bangla(meds),
    }


def _dry_run_porcha_text() -> str:
    return (
        "# খতিয়ান / পর্চা বিবরণী\n"
        "জেলা: ঢাকা   উপজেলা: সাভার   মৌজা: বিরুলিয়া   জে.এল. নং: ৪৫   খতিয়ান নং: ১০২৪\n"
        "<table>\n"
        "<tr><th>দাগ নং</th><th>জমির শ্রেণি</th><th>অংশ</th><th>পরিমাণ (শতাংশ)</th><th>মালিক বা দখলদারের নাম ও ঠিকানা</th></tr>\n"
        "<tr><td>১০৫</td><td>নাল</td><td>১.০০০</td><td>২৫.৫০</td><td>মোঃ আব্দুল হামিদ (পিতা: মৃত জব্বার আলী)</td></tr>\n"
        "</table>"
    )


class ShobdoV3Engine:
    """Unified Shobdo v3 runtime with lazy HF loaders and pure-Python DGDA grounding."""

    def __init__(
        self,
        *,
        hf_repos: dict[str, str] | None = None,
        asr_repo: str | None = None,
        doc_repo: str | None = None,
        tts_repo: str | None = None,
        device: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        repos = dict(HF_REPOS)
        if hf_repos:
            for k, v in hf_repos.items():
                if k in repos and isinstance(v, str) and v.strip():
                    repos[k] = v.strip()
        if asr_repo:
            repos["asr"] = str(asr_repo).strip()
        if doc_repo:
            repos["doc"] = str(doc_repo).strip()
        if tts_repo:
            repos["tts"] = str(tts_repo).strip()
        self.hf_repos: dict[str, str] = repos
        self.device = device
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else None
        self._lock = threading.RLock()
        self._asr_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._ct2_cache: dict[tuple[str, str], Any] = {}
        self._doc_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._tts_cache: dict[str, Any] = {}

    def _resolve_device_and_dtype(self, torch_mod: Any) -> tuple[str, Any]:
        dev = self.device or ("cuda" if torch_mod.cuda.is_available() else "cpu")
        if dev.startswith("cuda") and torch_mod.cuda.is_available():
            dtype = torch_mod.bfloat16 if torch_mod.cuda.is_bf16_supported() else torch_mod.float16
        else:
            dtype = torch_mod.float32
        return dev, dtype

    def _load_asr(self, hf_repo: str | None = None, *, base_model: str | None = None) -> dict[str, Any]:
        repo = str(hf_repo or self.hf_repos["asr"])
        resolved_base = str(
            base_model
            or (ASR_MOBILE_BASE_MODEL if repo == self.hf_repos.get("asr_mobile") else ASR_BASE_MODEL)
        )
        key = (repo, resolved_base)
        with self._lock:
            if key in self._asr_cache:
                return self._asr_cache[key]
        import torch
        from huggingface_hub import HfApi, snapshot_download
        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        device, dtype = self._resolve_device_and_dtype(torch)
        local_dir = snapshot_download(repo, cache_dir=str(self.cache_dir) if self.cache_dir else None)
        local_p = Path(local_dir)
        proc_src = local_dir if (local_p / "preprocessor_config.json").is_file() else resolved_base
        processor = WhisperProcessor.from_pretrained(proc_src, language="bn", task="transcribe")

        has_adapter = (local_p / "adapter_config.json").is_file()
        has_full_weights = (local_p / "config.json").is_file() and (
            (local_p / "model.safetensors").is_file() or (local_p / "pytorch_model.bin").is_file()
        )
        if not has_adapter and not has_full_weights:
            try:
                has_adapter = "adapter_config.json" in set(HfApi().list_repo_files(repo))
            except Exception as exc:
                _logger.warning("shobdo_v3._load_asr HfApi.list_repo_files failed for repo=%s (%s: %s); assuming no adapter", repo, type(exc).__name__, exc)
                has_adapter = False

        if has_full_weights and not has_adapter:
            model = WhisperForConditionalGeneration.from_pretrained(local_dir, torch_dtype=dtype)
        else:
            base = WhisperForConditionalGeneration.from_pretrained(resolved_base, torch_dtype=dtype)
            model = PeftModel.from_pretrained(base, local_dir, is_trainable=False) if has_adapter else base
        model.generation_config.language = "bn"
        model.generation_config.task = "transcribe"
        model.generation_config.forced_decoder_ids = None
        model.to(device)
        model.eval()
        bundle = {"model": model, "processor": processor, "device": device, "dtype": dtype, "repo": repo, "base_model": resolved_base}
        with self._lock:
            self._asr_cache[key] = bundle
        return bundle

    def _load_doc(self, hf_repo: str | None = None, *, base_model: str = DOC_BASE_MODEL) -> dict[str, Any]:
        repo = str(hf_repo or self.hf_repos["doc"])
        key = (repo, base_model)
        with self._lock:
            if key in self._doc_cache:
                return self._doc_cache[key]
        import torch
        from huggingface_hub import HfApi, snapshot_download
        from peft import PeftModel
        from transformers import AutoProcessor

        try:
            from transformers import Qwen3VLForConditionalGeneration as VLMCls
        except ImportError:
            from transformers import AutoModelForImageTextToText as VLMCls

        device, dtype = self._resolve_device_and_dtype(torch)
        local_dir = snapshot_download(repo, cache_dir=str(self.cache_dir) if self.cache_dir else None)
        proc_src = local_dir if (Path(local_dir) / "preprocessor_config.json").is_file() else base_model
        processor = AutoProcessor.from_pretrained(proc_src, min_pixels=256 * 256, max_pixels=1024 * 1024)

        load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
        if device.startswith("cuda") and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
                load_kwargs["device_map"] = "auto"
                load_kwargs["attn_implementation"] = "sdpa"
            except ImportError:
                load_kwargs["torch_dtype"] = dtype
        else:
            load_kwargs["torch_dtype"] = dtype

        base = VLMCls.from_pretrained(base_model, **load_kwargs)
        has_adapter = (Path(local_dir) / "adapter_config.json").is_file()
        if not has_adapter:
            try:
                has_adapter = "adapter_config.json" in set(HfApi().list_repo_files(repo))
            except Exception as exc:
                _logger.warning("shobdo_v3._load_doc HfApi.list_repo_files failed for repo=%s (%s: %s); assuming no adapter", repo, type(exc).__name__, exc)
                has_adapter = False
        model = PeftModel.from_pretrained(base, local_dir, is_trainable=False) if has_adapter else base
        if "device_map" not in load_kwargs:
            model.to(device)
        model.eval()
        bundle = {"model": model, "processor": processor, "device": device, "dtype": dtype, "repo": repo}
        with self._lock:
            self._doc_cache[key] = bundle
        return bundle

    def _load_tts(self, hf_repo: str | None = None) -> Any:
        repo = str(hf_repo or self.hf_repos["tts"])
        with self._lock:
            if repo in self._tts_cache:
                return self._tts_cache[repo]
        import torch
        from huggingface_hub import snapshot_download
        from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

        device, dtype = self._resolve_device_and_dtype(torch)
        local_dir = snapshot_download(repo, cache_dir=str(self.cache_dir) if self.cache_dir else None)
        qwen3tts = Qwen3TTSModel.from_pretrained(local_dir, torch_dtype=dtype, attn_implementation="sdpa")
        qwen3tts.model.to(device)
        if hasattr(qwen3tts, "device"):
            qwen3tts.device = torch.device(device)
        qwen3tts.model.eval()
        with self._lock:
            self._tts_cache[repo] = qwen3tts
        return qwen3tts

    def status(self, dry_run: bool = False) -> dict[str, Any]:
        """Return v3 version, HF repos, installed optional backends, cache counts, and DGDA catalog count."""
        probed = probe_v3_backends()
        with self._lock:
            ct2_cache_count = len(self._ct2_cache)
            asr_loaded = bool(self._asr_cache)
            doc_loaded = bool(self._doc_cache)
            tts_loaded = bool(self._tts_cache)
        return {
            "status": "ok",
            "version": V3_VERSION,
            "hf_repos": dict(self.hf_repos),
            "backends": {k: v for k, v in probed.items() if k in _BACKEND_PACKAGES},
            "dictation_backends": {k: v for k, v in probed.items() if k not in _BACKEND_PACKAGES},
            "dgda_catalog_count": len(BD_MEDICINES),
            "loaded_models": {
                "asr": asr_loaded,
                "doc": doc_loaded,
                "tts": tts_loaded,
            },
            "ct2_cache_count": ct2_cache_count,
            "dry_run": bool(dry_run),
        }

    def ground_medicine(self, name: str) -> dict[str, Any]:
        """Fuzzy-match a medicine name against the DGDA/MedEx Bangladesh catalog."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Medicine 'name' must be a non-empty string")
        res = verify_and_ground_medicine(name)
        return {**res, "catalog_count": len(BD_MEDICINES)}

    def explain_prescription(self, rx_json: dict[str, Any]) -> dict[str, Any]:
        """Ground prescription medicines against DGDA catalog and produce spoken Bangla guidance."""
        raw_obj: Any = rx_json
        if isinstance(raw_obj, str):
            raw_obj = json.loads(raw_obj)
        if isinstance(raw_obj, list):
            doc_type = "prescription"
            meds_raw = raw_obj
        elif isinstance(raw_obj, dict):
            doc_type = str(raw_obj.get("doc_type") or "prescription")
            if "medicines" in raw_obj:
                if not isinstance(raw_obj["medicines"], list):
                    raise ValueError("Field 'medicines' must be a list")
                meds_raw = raw_obj["medicines"]
            elif "brand" in raw_obj or "name" in raw_obj:
                meds_raw = [raw_obj]
            else:
                raise ValueError("Prescription JSON must contain a 'medicines' list")
        else:
            raise ValueError("Prescription payload must be a JSON object")

        grounded_items: list[dict[str, Any]] = []
        matched_count = 0
        for item in meds_raw:
            if not isinstance(item, dict):
                raise ValueError("Each medicine entry in 'medicines' must be an object")
            raw_name = str(item.get("brand") or item.get("name") or "").strip()
            grounding = verify_and_ground_medicine(raw_name)
            entry = grounding.get("entry") if grounding.get("matched") else None
            if entry is not None:
                matched_count += 1
            brand = entry["brand"] if entry is not None else raw_name
            generic = str(item.get("generic") or (entry["generic"] if entry is not None else "")).strip()
            strength = str(item.get("strength") or (entry["strength"] if entry is not None else "")).strip()
            form = str(item.get("form") or (entry["form"] if entry is not None else "")).strip()
            dosage = str(item.get("dosage") or "").strip()
            timing = str(item.get("timing") or "").strip()
            duration = str(item.get("duration") or "").strip()
            grounded_items.append({
                "raw_name": raw_name,
                "brand": brand,
                "generic": generic,
                "strength": strength,
                "form": form,
                "dosage": dosage,
                "timing": timing,
                "duration": duration,
                "matched": bool(grounding["matched"]),
                "confidence": float(grounding["confidence"]),
                "grounding": grounding,
            })

        spoken = unicodedata.normalize("NFC", schedule_to_spoken_bangla(grounded_items))
        return {
            "status": "ok",
            "doc_type": doc_type,
            "medicine_count": len(grounded_items),
            "matched_count": matched_count,
            "medicines": grounded_items,
            "spoken_bangla": spoken,
        }

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        dry_run: bool = False,
        hf_repo: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe Bangla audio via Shobdo-ASR-v3 (or dry-run fallback)."""
        repo = str(hf_repo or self.hf_repos["asr"])
        resolved_base = ASR_MOBILE_BASE_MODEL if repo == self.hf_repos.get("asr_mobile") else ASR_BASE_MODEL
        p = Path(audio_path)
        dur_s, sr = _probe_wav_metadata(p)
        if dry_run:
            return {
                "status": "ok",
                "dry_run": True,
                "task": "asr",
                "hf_repo": repo,
                "base_model": resolved_base,
                "audio_path": str(p),
                "file_exists": p.is_file(),
                "sample_rate": sr,
                "duration_s": round(dur_s, 3),
                "language": "bn",
                "text": unicodedata.normalize("NFC", "আমি বাংলায় কথা বলছি।"),
                "version": V3_VERSION,
            }
        if not p.is_file():
            raise FileNotFoundError(f"Audio file not found: {p}")

        import torch
        from shobdo_v3._audio import load_audio_float32

        arr, _ = load_audio_float32(p, target_sr=16000)
        dur_s = float(len(arr)) / 16000.0
        bundle = self._load_asr(hf_repo=repo)
        feats = bundle["processor"].feature_extractor(arr, sampling_rate=16000, return_tensors="pt").input_features.to(
            device=bundle["device"],
            dtype=bundle["dtype"],
        )
        with torch.inference_mode():
            gen = bundle["model"].generate(input_features=feats, language="bn", task="transcribe", max_new_tokens=440)
        text = unicodedata.normalize("NFC", bundle["processor"].batch_decode(gen, skip_special_tokens=True)[0].strip())
        return {
            "status": "ok",
            "dry_run": False,
            "task": "asr",
            "hf_repo": repo,
            "base_model": str(bundle.get("base_model") or resolved_base),
            "audio_path": str(p),
            "file_exists": True,
            "sample_rate": 16000,
            "duration_s": round(dur_s, 3),
            "language": "bn",
            "text": text,
            "version": V3_VERSION,
        }

    def dictate(
        self,
        audio_path: str | Path,
        *,
        model_tier: str = "flagship",
        backend: str = "auto",
        dry_run: bool = False,
        hf_repo: str | None = None,
    ) -> dict[str, Any]:
        """Dictate Bangla speech via flagship or mobile ASR (faster-whisper ct2-int8 preferred, HF fallback)."""
        tier = str(model_tier or "flagship").strip().lower()
        if tier not in ("flagship", "mobile"):
            raise ValueError(f"Unsupported model_tier {model_tier!r}; expected 'flagship' or 'mobile'")
        norm_backend = str(backend or "auto").strip().lower().replace("_", "-")
        if norm_backend not in ("auto", "faster-whisper", "transformers"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'faster-whisper', or 'transformers'")

        repo = str(hf_repo or (self.hf_repos["asr_mobile"] if tier == "mobile" else self.hf_repos["asr"]))
        resolved_base = ASR_MOBILE_BASE_MODEL if (tier == "mobile" or repo == self.hf_repos.get("asr_mobile")) else ASR_BASE_MODEL
        p = Path(audio_path)
        dur_s, sr = _probe_wav_metadata(p)

        if dry_run:
            return {
                "status": "ok",
                "dry_run": True,
                "task": "asr",
                "model_tier": tier,
                "backend": norm_backend,
                "hf_repo": repo,
                "base_model": resolved_base,
                "audio_path": str(p),
                "file_exists": p.is_file(),
                "sample_rate": sr,
                "duration_s": round(dur_s, 3),
                "language": "bn",
                "text": unicodedata.normalize("NFC", "আমি বাংলায় কথা বলছি।"),
                "version": V3_VERSION,
            }

        if not p.is_file():
            raise FileNotFoundError(f"Audio file not found: {p}")

        if norm_backend in ("auto", "faster-whisper"):
            fw_device = "cpu"
            try:
                from faster_whisper import WhisperModel
                from huggingface_hub import snapshot_download
                from shobdo_v3._audio import load_audio_for_faster_whisper

                if self.device:
                    fw_device = "cuda" if self.device.startswith("cuda") else "cpu"
                else:
                    try:
                        import ctranslate2

                        fw_device = "cuda" if int(ctranslate2.get_cuda_device_count()) > 0 else "cpu"
                    except Exception:
                        fw_device = "cpu"
                fw_compute_type = "float16" if fw_device == "cuda" else "int8"
                cache_key = (repo, fw_device)
                with self._lock:
                    fw_model = self._ct2_cache.get(cache_key)
                if fw_model is None:
                    local_dir = snapshot_download(
                        repo,
                        allow_patterns=["ct2-int8/*"],
                        cache_dir=str(self.cache_dir) if self.cache_dir else None,
                    )
                    ct2_dir = Path(local_dir) / "ct2-int8"
                    if not (ct2_dir / "model.bin").is_file():
                        raise FileNotFoundError(f"CTranslate2 INT8 bundle 'ct2-int8/model.bin' not found in {repo}")
                    fw_model = WhisperModel(str(ct2_dir), device=fw_device, compute_type=fw_compute_type)
                    with self._lock:
                        self._ct2_cache[cache_key] = fw_model

                fw_kwargs: dict[str, Any] = {"language": "bn", "task": "transcribe"}
                try:
                    sig = inspect.signature(fw_model.transcribe)
                    if "max_new_tokens" in sig.parameters:
                        fw_kwargs["max_new_tokens"] = 440
                except (TypeError, ValueError):
                    pass
                segments, _ = fw_model.transcribe(load_audio_for_faster_whisper(p), **fw_kwargs)
                text = unicodedata.normalize(
                    "NFC",
                    " ".join(
                        str(getattr(seg, "text", "")).strip()
                        for seg in segments
                        if str(getattr(seg, "text", "")).strip()
                    ).strip(),
                )
                return {
                    "status": "ok",
                    "dry_run": False,
                    "task": "asr",
                    "model_tier": tier,
                    "backend": "faster-whisper",
                    "hf_repo": repo,
                    "base_model": resolved_base,
                    "audio_path": str(p),
                    "file_exists": True,
                    "sample_rate": sr,
                    "duration_s": round(dur_s, 3),
                    "language": "bn",
                    "text": text,
                    "version": V3_VERSION,
                }
            except Exception as exc:
                if norm_backend == "faster-whisper":
                    raise
                _logger.warning(
                    "shobdo_v3.dictate faster-whisper failed for repo=%s tier=%s device=%s (%s: %s); falling back to transformers",
                    repo,
                    tier,
                    fw_device,
                    type(exc).__name__,
                    exc,
                )

        res = self.transcribe(p, dry_run=False, hf_repo=repo)
        return {**res, "model_tier": tier, "backend": "transformers"}

    def read_document(
        self,
        image_path: str | Path,
        *,
        mode: str = "auto",
        dry_run: bool = False,
        hf_repo: str | None = None,
    ) -> dict[str, Any]:
        """Read a Bangla document/porcha/prescription image via Qwen3-VL-4B + QLoRA (or dry-run fallback)."""
        norm_mode = str(mode or "auto").strip().lower()
        if norm_mode not in DOC_MODES:
            raise ValueError(f"Unsupported doc mode {mode!r}; expected one of {DOC_MODES}")
        repo = str(hf_repo or self.hf_repos["doc"])
        p = Path(image_path)
        prompt = _DOC_PROMPTS[norm_mode]

        if dry_run:
            if norm_mode == "prescription":
                raw_text = json.dumps(_dry_run_prescription_payload(), ensure_ascii=False)
            elif norm_mode == "porcha":
                raw_text = _dry_run_porcha_text()
            else:
                raw_text = "বাংলাদেশের ডিজিটাল সেবা এখন গ্রাম পর্যায়ে পৌঁছে যাচ্ছে।"
        else:
            if not p.is_file():
                raise FileNotFoundError(f"Image file not found: {p}")
            import torch
            from PIL import Image

            bundle = self._load_doc(hf_repo=repo)
            im = Image.open(p).convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
            txt = bundle["processor"].apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = bundle["processor"](text=[txt], images=[im], return_tensors="pt", padding=True).to(bundle["device"])
            with torch.inference_mode():
                out = bundle["model"].generate(**inputs, max_new_tokens=1200, do_sample=False)
            gen = out[0, inputs["input_ids"].shape[1] :]
            raw_text = bundle["processor"].decode(gen, skip_special_tokens=True).strip()

        raw_text = unicodedata.normalize("NFC", raw_text)
        result: dict[str, Any] = {
            "status": "ok",
            "dry_run": bool(dry_run),
            "task": "doc",
            "mode": norm_mode,
            "hf_repo": repo,
            "base_model": DOC_BASE_MODEL,
            "image_path": str(p),
            "file_exists": p.is_file(),
            "text": raw_text,
            "version": V3_VERSION,
        }

        parsed = _extract_json_object(raw_text)
        if norm_mode == "prescription" or (norm_mode == "auto" and isinstance(parsed, dict) and isinstance(parsed.get("medicines"), list)):
            if isinstance(parsed, dict) and isinstance(parsed.get("medicines"), list):
                rx_explained = self.explain_prescription(parsed)
                result["json_valid"] = True
                result["prescription"] = rx_explained
                result["medicines"] = rx_explained["medicines"]
                result["spoken_bangla"] = rx_explained["spoken_bangla"]
            else:
                result["json_valid"] = False
                result["prescription"] = None
                result["medicines"] = []
                result["spoken_bangla"] = unicodedata.normalize("NFC", schedule_to_spoken_bangla([]))

        return result

    def speak_clone(
        self,
        text: str,
        *,
        ref_audio: str | Path | None = None,
        out_wav: str | Path | None = None,
        dry_run: bool = False,
        hf_repo: str | None = None,
    ) -> dict[str, Any]:
        """Synthesize Bangla speech via zero-shot 3-sec voice cloning (or 24 kHz dry-run WAV)."""
        clean_text = unicodedata.normalize("NFC", str(text or "")).strip()
        if not clean_text:
            raise ValueError("Input 'text' must be a non-empty string")
        repo = str(hf_repo or self.hf_repos["tts"])
        out_path = Path(out_wav) if out_wav is not None else None

        if dry_run:
            sr = 24000
            samples = _synthesize_dry_run_wave(sample_rate=sr, duration_s=0.25)
            wav_bytes = _encode_pcm16_wav_bytes(samples, sample_rate=sr)
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(wav_bytes)
            return {
                "status": "ok",
                "dry_run": True,
                "task": "tts",
                "hf_repo": repo,
                "base_model": TTS_BASE_MODEL,
                "text": clean_text,
                "ref_audio": str(ref_audio) if ref_audio is not None else None,
                "out_wav": str(out_path) if out_path is not None else None,
                "sample_rate": sr,
                "num_samples": len(samples),
                "duration_s": round(len(samples) / float(sr), 4),
                "wav_bytes": len(wav_bytes),
                "version": V3_VERSION,
            }

        if ref_audio is None:
            raise ValueError("Reference audio ('ref_audio') is required for live Qwen3-TTS voice cloning")
        ref_p = Path(ref_audio)
        if not ref_p.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {ref_p}")

        qwen3tts = self._load_tts(hf_repo=repo)
        wavs, sr_out = qwen3tts.generate_voice_clone(
            text=clean_text,
            language="Auto",
            ref_audio=str(ref_p),
            x_vector_only_mode=True,
            non_streaming_mode=True,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.08,
        )
        sr = int(sr_out)
        samples_list = [float(x) for x in wavs[0]]
        wav_bytes = _encode_pcm16_wav_bytes(samples_list, sample_rate=sr)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_bytes)
        return {
            "status": "ok",
            "dry_run": False,
            "task": "tts",
            "hf_repo": repo,
            "base_model": TTS_BASE_MODEL,
            "text": clean_text,
            "ref_audio": str(ref_p),
            "out_wav": str(out_path) if out_path is not None else None,
            "sample_rate": sr,
            "num_samples": len(samples_list),
            "duration_s": round(len(samples_list) / float(max(1, sr)), 4),
            "wav_bytes": len(wav_bytes),
            "version": V3_VERSION,
        }

    def read_prescription_aloud(
        self,
        image_path: str | Path,
        *,
        ref_audio: str | Path | None = None,
        out_wav: str | Path | None = None,
        dry_run: bool = False,
        doc_repo: str | None = None,
        tts_repo: str | None = None,
    ) -> dict[str, Any]:
        """End-to-end Option A+B workflow: Prescription VLM -> DGDA Grounding -> Plain Bangla -> Cloned WAV."""
        doc_res = self.read_document(image_path, mode="prescription", dry_run=dry_run, hf_repo=doc_repo)
        prescription = doc_res.get("prescription")
        if not isinstance(prescription, dict):
            prescription = self.explain_prescription({"medicines": doc_res.get("medicines", [])})
        spoken_bangla = str(doc_res.get("spoken_bangla") or prescription.get("spoken_bangla") or "").strip()
        if not spoken_bangla:
            spoken_bangla = unicodedata.normalize("NFC", schedule_to_spoken_bangla([]))
        audio_res = self.speak_clone(
            spoken_bangla,
            ref_audio=ref_audio,
            out_wav=out_wav,
            dry_run=dry_run,
            hf_repo=tts_repo,
        )
        return {
            "status": "ok",
            "workflow": "prescription_to_cloned_bangla_speech",
            "dry_run": bool(dry_run),
            "image_path": str(image_path),
            "doc": doc_res,
            "prescription": prescription,
            "spoken_bangla": spoken_bangla,
            "audio": audio_res,
            "out_wav": audio_res.get("out_wav"),
            "sample_rate": int(audio_res.get("sample_rate", 24000)),
            "wav_bytes": int(audio_res.get("wav_bytes", 0)),
            "version": V3_VERSION,
        }


__all__ = [
    "ASR_BASE_MODEL",
    "ASR_MOBILE_BASE_MODEL",
    "DOC_BASE_MODEL",
    "DOC_MODES",
    "HF_REPOS",
    "ShobdoV3Engine",
    "TTS_BASE_MODEL",
    "V3_VERSION",
    "probe_v3_backends",
]
