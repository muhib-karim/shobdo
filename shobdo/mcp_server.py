"""Zero-dependency local offline Bangla AI MCP Server (JSON-RPC 2.0 over stdio).

Implements Model Context Protocol (MCP) versions `2024-11-05` and `2025-03-26`
using strictly Python standard-library imports at top level with lazy Shobdo
engine loading, explicit filesystem sandboxing, and injectable engine registry.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, TextIO
import unicodedata
import wave

SERVER_NAME = "shobdo-mcp"
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2024-11-05", "2025-03-26")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"

ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603

MAX_RPC_LINE_BYTES = 10 * 1024 * 1024
MAX_PATH_LENGTH = 4096
MAX_AUDIO_FILE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_FILE_BYTES = 10 * 1024 * 1024

ALLOWED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav",)
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

SENSE_MODES: tuple[str, ...] = (
    "<bn>",
    "<mix>",
    "<dialect>",
    "<fix>",
    "<roman>",
    "<norm>",
    "<g2p>",
    "<en>",
    "<register>",
    "<punct>",
)

SENSE_MODE_DESCRIPTIONS: dict[str, str] = {
    "<bn>": "Banglish (romanized Latin) to standard Bengali script transliteration",
    "<mix>": "Code-mixed Bangla-English preservation with natural Bengali orthography",
    "<dialect>": "Regional Bengali dialect (Sylheti, Chittagonian, Noakhali, Barishal, Mymensingh) to standard Bangla",
    "<fix>": "Noisy ASR/OCR/typing error correction in Bengali",
    "<roman>": "Bengali script to Latin romanization",
    "<norm>": "Spoken-form Bengali text normalization (numbers, dates, currency, units)",
    "<g2p>": "Neural grapheme-to-phoneme pronunciation disambiguation",
    "<en>": "Bengali-to-English concise translation",
    "<register>": "Register transfer between formal (Shadhu/formal) and colloquial (Cholit) Bangla",
    "<punct>": "Punctuation and sentence boundary restoration for unpunctuated Bengali text",
}

DEFAULT_SENSE_ACT_EXIT_LOOP: dict[str, int] = {
    "<g2p>": 2,
    "<roman>": 2,
    "<norm>": 3,
    "<fix>": 3,
    "<register>": 3,
    "<en>": 3,
    "<dialect>": 4,
    "<bn>": 4,
    "<mix>": 4,
    "<punct>": 4,
}

_NUKTA_PAIRS: tuple[tuple[str, str], ...] = (
    ("\u09a1\u09bc", "\u09dc"),
    ("\u09a2\u09bc", "\u09dd"),
    ("\u09af\u09bc", "\u09df"),
)
_INVISIBLE_CONTROL_RE = re.compile(r"[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'.-]*")
_ROMANIZATION_STAGES = frozenset({"latin", "latin_acronym", "latin_bn_suffix", "alphanumeric"})

_ASPIRATABLE_STOPS = frozenset({"k", "g", "c", "j", "w", "q", "R", "t", "d", "p", "b"})
_SYMBOL_TO_IPA: dict[str, str] = {
    # Oral vowels
    "O": "\u0254",
    "o": "o",
    "a": "a",
    "i": "i",
    "u": "u",
    "e": "e",
    "E": "\u00e6",
    "oi": "oi\u032f",
    "ou": "ou\u032f",
    # Nasal vowels
    "O~": "\u0254\u0303",
    "o~": "o\u0303",
    "a~": "a\u0303",
    "i~": "i\u0303",
    "u~": "u\u0303",
    "e~": "e\u0303",
    "E~": "\u00e6\u0303",
    "oi~": "oi\u0303\u032f",
    "ou~": "ou\u0303\u032f",
    # Bengali consonants
    "k": "k",
    "g": "\u0261",
    "N": "\u014b",
    "c": "t\u0283",
    "j": "d\u0292",
    "w": "\u0288",
    "q": "\u0256",
    "R": "\u027d",
    "t": "t\u032a",
    "d": "d\u032a",
    "n": "n",
    "p": "p",
    "b": "b",
    "m": "m",
    "y": "j",
    "r": "r",
    "l": "l",
    "S": "\u0283",
    "s": "s",
    "h": "\u0266",
    # Bilingual English v2 vowels & consonants
    "I": "\u026a",
    "U": "\u028a",
    "@": "\u0259",
    "3": "\u025c",
    "V": "\u028c",
    "A": "\u0251",
    "ai": "a\u026a",
    "au": "a\u028a",
    "ei": "e\u026a",
    "f": "f",
    "v": "v",
    "T": "\u03b8",
    "D": "\u00f0",
    "z": "z",
    "Z": "\u0292",
    "r\\": "\u0279",
    "W": "w",
    "L": "\u026b",
    # Prosodic & punctuation symbols
    "<sp>": " ",
    "<br>": " | ",
    ",": ",",
    "?": "?",
    "!": "!",
    "|": ".",
    "||": "\u2016",
    "<unk>": "?",
}

_RESOURCE_URIS: tuple[dict[str, str], ...] = (
    {
        "uri": "shobdo://registry/v2",
        "name": "Shobdo Model Registry v2",
        "description": "Shipped Shobdo v1.0/v2.0 ONNX model catalog with byte caps and SHA-256 digests.",
        "mimeType": "application/json",
    },
    {
        "uri": "shobdo://phonology/rules-v2",
        "name": "Shobdo Phonology v2 Rule Tables",
        "description": "Deterministic Bengali G2P v2 phonology tables (tatsama prefixes, compounds, homographs).",
        "mimeType": "application/json",
    },
    {
        "uri": "shobdo://sense/modes",
        "name": "Shobdo Sense 10-Mode Catalog",
        "description": "All 10 Sense seq2seq modes with EXP-INTERP-002 ACT early-exit loop depths.",
        "mimeType": "application/json",
    },
    {
        "uri": "shobdo://server/status",
        "name": "Shobdo MCP Server Status",
        "description": "Current offline MCP server configuration, sandbox boundaries, and loaded engines.",
        "mimeType": "application/json",
    },
)


class MCPError(Exception):
    """Structured JSON-RPC 2.0 protocol error."""

    def __init__(self, code: int, message: str, data: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.data = data


class InvalidParamsError(MCPError):
    """JSON-RPC -32602 Invalid Params error."""

    def __init__(self, message: str, data: dict[str, Any] | None = None):
        super().__init__(ERR_INVALID_PARAMS, message, data=data)


class SandboxViolationError(InvalidParamsError):
    """Filesystem sandbox violation mapped cleanly to JSON-RPC -32602."""


class EngineUnavailableError(RuntimeError):
    """Raised when an optional local ONNX engine or model shard is unavailable."""


def _shobdo_version() -> str:
    try:
        from shobdo._version import __version__

        return str(__version__)
    except Exception:
        return "1.0.0"


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def strict_json_loads(raw: str) -> Any:
    """Parse JSON while strictly rejecting NaN, Infinity, and -Infinity."""
    return json.loads(raw, parse_constant=_reject_non_finite)


def strict_json_dumps(payload: Any) -> str:
    """Serialize compact single-line UTF-8 JSON with allow_nan=False."""
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _parse_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise InvalidParamsError(f"Parameter '{name}' must be a boolean")
    return value


def _parse_str(name: str, value: Any, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise InvalidParamsError(f"Parameter '{name}' must be a string")
    if not allow_empty and not value.strip():
        raise InvalidParamsError(f"Parameter '{name}' must be a non-empty string")
    return value


def _parse_int(
    name: str,
    value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidParamsError(f"Parameter '{name}' must be an integer")
    if min_value is not None and value < min_value:
        raise InvalidParamsError(f"Parameter '{name}' must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise InvalidParamsError(f"Parameter '{name}' must be <= {max_value}, got {value}")
    return value


def _parse_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_gt: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidParamsError(f"Parameter '{name}' must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise InvalidParamsError(f"Parameter '{name}' must be finite, got {value!r}")
    if strict_gt is not None and not (out > strict_gt):
        raise InvalidParamsError(f"Parameter '{name}' must be > {strict_gt}, got {out}")
    if min_value is not None and out < min_value:
        raise InvalidParamsError(f"Parameter '{name}' must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise InvalidParamsError(f"Parameter '{name}' must be <= {max_value}, got {out}")
    return out


def validate_raw_path(raw: Any, *, field: str = "path") -> str:
    """Validate raw path string against null bytes, control chars, and '..' traversal."""
    if not isinstance(raw, str):
        raise InvalidParamsError(f"Parameter '{field}' must be a string path")
    if "\x00" in raw:
        raise SandboxViolationError(f"Null byte forbidden in parameter '{field}'")
    if any(ord(ch) < 32 for ch in raw):
        raise SandboxViolationError(f"Control character forbidden in parameter '{field}'")
    cleaned = raw.strip()
    if not cleaned:
        raise InvalidParamsError(f"Parameter '{field}' must be a non-empty path")
    if len(cleaned) > MAX_PATH_LENGTH:
        raise SandboxViolationError(f"Parameter '{field}' exceeds max path length ({MAX_PATH_LENGTH})")
    segments = [seg for seg in re.split(r"[/\\]+", cleaned) if seg]
    if any(seg == ".." for seg in segments):
        raise SandboxViolationError(f"Path traversal ('..') forbidden in parameter '{field}'")
    return cleaned


def _check_sandbox_containment(
    candidate: Path,
    root_real: Path,
    *,
    field: str,
    forbid_final_symlink: bool,
) -> Path:
    """Ensure candidate and every symlinked ancestor remain strictly inside root_real."""
    # Check candidate itself if final symlinks are forbidden (write sandbox)
    if forbid_final_symlink and candidate.is_symlink():
        raise SandboxViolationError(
            f"Symlink target forbidden in output sandbox for parameter '{field}'"
        )

    # Check every existing ancestor component for symlink escapes outside root_real
    cur = candidate
    visited: set[str] = set()
    while True:
        cur_str = str(cur)
        if cur_str in visited:
            break
        visited.add(cur_str)
        if cur.is_symlink():
            target_real = Path(os.path.realpath(cur_str))
            if not target_real.is_relative_to(root_real):
                raise SandboxViolationError(
                    f"Symlink escape outside sandbox rejected for parameter '{field}'"
                )
        if cur == root_real or cur.parent == cur:
            break
        cur = cur.parent

    cand_real = Path(os.path.realpath(str(candidate)))
    if not cand_real.is_relative_to(root_real):
        raise SandboxViolationError(
            f"Resolved path for '{field}' escapes sandbox root '{root_real}'"
        )
    if cand_real == root_real:
        raise SandboxViolationError(
            f"Parameter '{field}' must point to a file inside sandbox, not the root directory"
        )
    return cand_real


def resolve_sandbox_input_path(
    raw: Any,
    allowed_root: Path,
    *,
    field: str = "path",
    allowed_extensions: tuple[str, ...] | None = None,
    max_bytes: int | None = None,
    extra_roots: tuple[Path, ...] = (),
) -> Path:
    """Resolve an input file strictly inside allowed_root (or explicit extra_roots)."""
    cleaned = validate_raw_path(raw, field=field)
    roots = [Path(os.path.realpath(str(allowed_root.expanduser())))]
    for extra in extra_roots:
        er = Path(os.path.realpath(str(extra.expanduser())))
        if er not in roots:
            roots.append(er)

    p = Path(cleaned)
    last_err: Exception | None = None
    cand_real: Path | None = None
    for root_real in roots:
        candidate = p if p.is_absolute() else (root_real / p)
        try:
            checked = _check_sandbox_containment(
                candidate,
                root_real,
                field=field,
                forbid_final_symlink=False,
            )
            if checked.is_file():
                cand_real = checked
                break
            # Remember first in-sandbox missing path in case another extra root has it
            if cand_real is None:
                cand_real = checked
        except SandboxViolationError as exc:
            last_err = exc

    if cand_real is None:
        if last_err is not None:
            raise last_err
        raise SandboxViolationError(f"Path '{field}' escapes sandbox")

    if not cand_real.is_file():
        raise InvalidParamsError(f"Input file not found inside sandbox for '{field}': {cleaned}")

    if allowed_extensions is not None:
        ext = cand_real.suffix.lower()
        if ext not in allowed_extensions:
            raise InvalidParamsError(
                f"Unsupported file extension {ext!r} for '{field}'; allowed: {list(allowed_extensions)}"
            )

    if max_bytes is not None:
        size = cand_real.stat().st_size
        if size > max_bytes:
            raise InvalidParamsError(
                f"File for '{field}' exceeds safety limit ({size:,} > {max_bytes:,} bytes)"
            )

    return cand_real


def resolve_sandbox_output_path(
    raw: Any,
    output_dir: Path,
    *,
    field: str = "output_path",
    default_prefix: str = "shobdo_voice",
    required_suffix: str = ".wav",
    counter: int = 0,
) -> Path:
    """Resolve an output file strictly inside output_dir, rejecting traversal and symlinks."""
    out_root = Path(os.path.realpath(str(output_dir.expanduser())))
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        stamp = int(time.time() * 1000)
        name = f"{default_prefix}_{stamp}_{os.getpid()}_{counter}{required_suffix}"
        candidate = out_root / name
    else:
        cleaned = validate_raw_path(raw, field=field)
        p = Path(cleaned)
        candidate = p if p.is_absolute() else (out_root / p)
        if required_suffix:
            if candidate.suffix == "":
                candidate = candidate.with_suffix(required_suffix)
            elif candidate.suffix.lower() != required_suffix.lower():
                raise InvalidParamsError(
                    f"Parameter '{field}' must use '{required_suffix}' extension, got {candidate.suffix!r}"
                )

    return _check_sandbox_containment(
        candidate,
        out_root,
        field=field,
        forbid_final_symlink=True,
    )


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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_wav_file(path: Path) -> dict[str, Any]:
    size = path.stat().st_size if path.is_file() else 0
    info: dict[str, Any] = {
        "bytes": int(size),
        "sample_rate": 0,
        "channels": 0,
        "duration_s": 0.0,
    }
    if size < 44:
        return info
    try:
        with wave.open(str(path), "rb") as wf:
            sr = int(wf.getframerate())
            ch = int(wf.getnchannels())
            frames = int(wf.getnframes())
            info["sample_rate"] = sr
            info["channels"] = ch
            info["duration_s"] = round(frames / float(sr), 4) if sr > 0 else 0.0
    except (wave.Error, OSError):
        pass
    return info


def _symbols_to_ipa(symbols: list[str] | tuple[str, ...]) -> tuple[list[str], str]:
    """Convert Shobdo phoneme symbols into IPA tokens and slash-delimited transcription."""
    tokens: list[str] = []
    skip = {"<pad>", "<bos>", "<eos>"}
    prev_raw: str | None = None
    for sym in symbols:
        if sym in skip:
            prev_raw = None
            continue
        if sym == "h" and prev_raw in _ASPIRATABLE_STOPS and tokens:
            tokens[-1] = tokens[-1] + "\u02b0"
            prev_raw = None
            continue
        ipa = _SYMBOL_TO_IPA.get(sym, sym)
        tokens.append(ipa)
        prev_raw = sym
    joined = "".join(tokens).strip()
    joined = " ".join(joined.split())
    return tokens, f"/{joined}/"


def _stage1_nfc_nukta(text: str) -> str:
    s = _INVISIBLE_CONTROL_RE.sub("", text)
    s = unicodedata.normalize("NFC", s)
    for src, dst in _NUKTA_PAIRS:
        if src in s:
            s = s.replace(src, dst)
    return s


def _audit_script(text: str) -> dict[str, Any]:
    total = len(text)
    bangla = 0
    latin = 0
    bn_digits = 0
    ascii_digits = 0
    ws = 0
    punct = 0
    other = 0
    for ch in text:
        cp = ord(ch)
        if 0x09E6 <= cp <= 0x09EF:
            bn_digits += 1
            bangla += 1
        elif 0x0980 <= cp <= 0x09FF:
            bangla += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin += 1
        elif "0" <= ch <= "9":
            ascii_digits += 1
        elif ch.isspace():
            ws += 1
        elif unicodedata.category(ch).startswith("P"):
            punct += 1
        else:
            other += 1

    alpha_total = max(1, (bangla - bn_digits) + latin)
    bn_alpha = bangla - bn_digits
    bangla_ratio = round(bn_alpha / float(alpha_total), 4) if (bn_alpha + latin) > 0 else 0.0
    latin_ratio = round(latin / float(alpha_total), 4) if (bn_alpha + latin) > 0 else 0.0
    if total == 0:
        dominant = "empty"
    elif bn_alpha > 0 and latin > 0:
        dominant = "mixed"
    elif bn_alpha > 0 or bn_digits > 0:
        dominant = "bangla"
    elif latin > 0:
        dominant = "latin"
    else:
        dominant = "other"

    decomposed_nukta = sum(text.count(src) for src, _ in _NUKTA_PAIRS)
    invisible_controls = len(_INVISIBLE_CONTROL_RE.findall(text))

    from shobdo_read.vocab import is_valid_bengali_nfc

    return {
        "total_chars": total,
        "bangla_chars": bangla,
        "latin_chars": latin,
        "bengali_digits": bn_digits,
        "ascii_digits": ascii_digits,
        "whitespace_chars": ws,
        "punctuation_chars": punct,
        "other_chars": other,
        "bangla_ratio": bangla_ratio,
        "latin_ratio": latin_ratio,
        "dominant_script": dominant,
        "is_nfc": unicodedata.is_normalized("NFC", text),
        "is_valid_bengali_nfc": bool(is_valid_bengali_nfc(text)) if text.strip() else False,
        "decomposed_nukta_count": decomposed_nukta,
        "invisible_control_count": invisible_controls,
        "has_zwj": "\u200d" in text,
        "has_zwnj": "\u200c" in text,
    }


def _resolve_default_models_dir(models_dir: Path | str | None = None) -> Path:
    if models_dir is not None:
        return Path(models_dir).expanduser().resolve()
    cwd_web = Path.cwd() / "web" / "models"
    if cwd_web.is_dir():
        return cwd_web.resolve()
    repo_web = Path(__file__).resolve().parents[1] / "web" / "models"
    if repo_web.is_dir():
        return repo_web.resolve()
    return (Path.home() / ".cache" / "shobdo" / "models").resolve()


def _registry_path() -> Path:
    return Path(__file__).resolve().parent / "registry.v2.json"


def _phonology_rules_path() -> Path:
    return Path(__file__).resolve().parent / "rules" / "phonology_v2.json"


@dataclass
class EngineRegistry:
    """Dependency-injectable lazy loader for local Shobdo ONNX engines."""

    voice: Any = None
    sense: Any = None
    ear: Any = None
    read: Any = None
    models_dir: Path | None = None
    threads: int = 1
    auto_load: bool = True
    doctor_fn: Callable[..., dict[str, Any]] | None = None
    clear: Any = None
    echo: Any = None
    bridge: Any = None
    _load_errors: dict[str, str] = field(default_factory=dict)

    def loaded_modalities(self) -> list[str]:
        return [
            name
            for name, eng in (
                ("voice", self.voice),
                ("sense", self.sense),
                ("ear", self.ear),
                ("read", self.read),
                ("clear", self.clear),
                ("echo", self.echo),
                ("bridge", self.bridge),
            )
            if eng is not None
        ]

    def _effective_models_dir(self) -> Path:
        return _resolve_default_models_dir(self.models_dir)

    def get_voice(self) -> Any:
        if self.voice is not None:
            return self.voice
        if not self.auto_load:
            raise EngineUnavailableError("Voice engine is not loaded (auto_load=False)")
        mdir = self._effective_models_dir()
        candidates = [
            mdir / "shobdo-voice-v2-lite-int8.onnx",
            mdir / "shobdo-voice-v2-pro-int8.onnx",
            mdir / "shobdo-voice-v0.1.onnx",
            mdir / "shobdo-voice-lite-v0.1.onnx",
            *sorted(mdir.glob("shobdo-voice*.onnx")),
        ]
        voice_path = next((p for p in candidates if p.is_file() and p.with_suffix(".json").is_file()), None)
        if voice_path is None:
            raise EngineUnavailableError(f"No Voice ONNX model + JSON sidecar found in {mdir}")
        try:
            from shobdo import VoiceONNX

            self.voice = VoiceONNX(voice_path, threads=self.threads)
            return self.voice
        except Exception as exc:
            self._load_errors["voice"] = str(exc)
            raise EngineUnavailableError(f"Failed to load VoiceONNX from {voice_path}: {exc}") from exc

    def get_sense(self) -> Any:
        if self.sense is not None:
            return self.sense
        if not self.auto_load:
            raise EngineUnavailableError("Sense engine is not loaded (auto_load=False)")
        mdir = self._effective_models_dir()
        if not (mdir / "shobdo-sense-meta.json").is_file() or not (mdir / "shobdo-sense-tokenizer.json").is_file():
            raise EngineUnavailableError(f"Sense metadata/tokenizer missing in {mdir}")
        try:
            from shobdo import SenseONNX

            self.sense = SenseONNX(mdir, threads=self.threads)
            return self.sense
        except Exception as exc:
            self._load_errors["sense"] = str(exc)
            raise EngineUnavailableError(f"Failed to load SenseONNX from {mdir}: {exc}") from exc

    def get_ear(self) -> Any:
        if self.ear is not None:
            return self.ear
        if not self.auto_load:
            raise EngineUnavailableError("Ear engine is not loaded (auto_load=False)")
        mdir = self._effective_models_dir()
        candidates = [
            mdir / "shobdo-ear-fc22-int8.onnx",
            *sorted(mdir.glob("shobdo-ear*.onnx")),
        ]
        ear_path = next((p for p in candidates if p.is_file()), None)
        if ear_path is None:
            raise EngineUnavailableError(f"No Ear ONNX model found in {mdir}")
        try:
            from shobdo import EarONNX

            self.ear = EarONNX(ear_path, threads=self.threads)
            return self.ear
        except Exception as exc:
            self._load_errors["ear"] = str(exc)
            raise EngineUnavailableError(f"Failed to load EarONNX from {ear_path}: {exc}") from exc

    def get_read(self) -> Any:
        if self.read is not None:
            return self.read
        if not self.auto_load:
            raise EngineUnavailableError("Read OCR engine is not loaded (auto_load=False)")
        mdir = self._effective_models_dir()
        meta_path = mdir / "shobdo-read-meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        det_path = mdir / str(meta.get("det_file", "shobdo-read-det-int8.onnx"))
        rec_path = mdir / str(meta.get("rec_file", "shobdo-read-rec-int8.onnx"))
        if not det_path.is_file() or not rec_path.is_file():
            raise EngineUnavailableError(f"Read OCR detector/recognizer ONNX files missing in {mdir}")
        try:
            from shobdo import ReadONNX

            self.read = ReadONNX(mdir, threads=self.threads)
            return self.read
        except Exception as exc:
            self._load_errors["read"] = str(exc)
            raise EngineUnavailableError(f"Failed to load ReadONNX from {mdir}: {exc}") from exc

    def get_clear(self) -> Any:
        if self.clear is not None:
            return self.clear
        if not self.auto_load:
            raise EngineUnavailableError("Clear speech enhancer engine is not loaded (auto_load=False)")
        from shobdo.clear import ClearONNX

        mdir = self._effective_models_dir()
        self.clear = ClearONNX(model_path=mdir, threads=self.threads)
        return self.clear

    def get_echo(self) -> Any:
        if self.echo is not None:
            return self.echo
        if not self.auto_load:
            raise EngineUnavailableError("Echo speaker engine is not loaded (auto_load=False)")
        from shobdo.echo import EchoONNX

        mdir = self._effective_models_dir()
        self.echo = EchoONNX(model_path=mdir, threads=self.threads)
        return self.echo

    def get_bridge(self) -> Any:
        if self.bridge is not None:
            return self.bridge
        if not self.auto_load:
            raise EngineUnavailableError("Bridge tri-modal engine is not loaded (auto_load=False)")
        from shobdo.bridge import BridgeONNX

        mdir = self._effective_models_dir()
        self.bridge = BridgeONNX(models_dir=mdir, threads=self.threads)
        return self.bridge


def build_tool_definitions() -> list[dict[str, Any]]:
    """Return the 8 strictly-typed MCP JSON Schema tool definitions."""
    return [
        {
            "name": "shobdo_phonemize",
            "description": (
                "Zero-dependency deterministic Bengali G2P (Phonology v2) converting Bangla or "
                "normalized mixed text into IPA, Shobdo phoneme symbols, prosodic weights, and token IDs."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text"],
                "properties": {
                    "text": {"type": "string", "minLength": 1, "description": "Bangla text to phonemize."},
                    "rules": {
                        "type": "string",
                        "enum": ["v2", "v1"],
                        "default": "v2",
                        "description": "Phonology rule set version.",
                    },
                    "schema": {
                        "type": "integer",
                        "enum": [1, 2],
                        "default": 2,
                        "description": "Symbol inventory schema (1=46 symbols, 2=67 bilingual symbols).",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["phonological", "naive"],
                        "default": "phonological",
                        "description": "Derivation mode.",
                    },
                    "normalize": {
                        "type": "boolean",
                        "default": True,
                        "description": "Run 10-stage Shobdo Bangla text normalizer before G2P.",
                    },
                    "include_trace": {
                        "type": "boolean",
                        "default": False,
                        "description": "Include per-word phonological rule trace.",
                    },
                },
            },
        },
        {
            "name": "shobdo_normalize",
            "description": (
                "Zero-dependency Bangla NFC + nukta canonicalization, Unicode script audit, "
                "Romanization/Latin expansion audit, and 10-stage Shobdo text normalization."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text"],
                "properties": {
                    "text": {"type": "string", "description": "Input Bangla, Banglish, or mixed text."},
                    "expand_latin": {
                        "type": "boolean",
                        "default": True,
                        "description": "Expand Latin acronyms, alphanumerics, and words to spoken Bangla.",
                    },
                    "year_century_style": {
                        "type": "boolean",
                        "default": True,
                        "description": "Verbalize 4-digit years in Bengali century style.",
                    },
                    "preserve_sentence_punct": {
                        "type": "boolean",
                        "default": True,
                        "description": "Preserve sentence-final punctuation.",
                    },
                    "include_trace": {
                        "type": "boolean",
                        "default": True,
                        "description": "Include stage-by-stage normalization rewrite trace.",
                    },
                },
            },
        },
        {
            "name": "shobdo_sense",
            "description": (
                "Run local offline SenseONNX seq2seq in any of the 10 Bangla modes "
                "(<bn>, <mix>, <dialect>, <fix>, <roman>, <norm>, <g2p>, <en>, <register>, <punct>) "
                "with ACT early-exit loop telemetry."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text"],
                "properties": {
                    "text": {"type": "string", "minLength": 1, "description": "Source text for Sense inference."},
                    "mode": {
                        "type": "string",
                        "enum": list(SENSE_MODES),
                        "default": "<bn>",
                        "description": "Sense task mode token.",
                    },
                    "max_new_tokens": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 512,
                        "default": 128,
                        "description": "Maximum decoder tokens to generate.",
                    },
                    "beam_size": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 16,
                        "default": 1,
                        "description": "Beam search width (1 = greedy).",
                    },
                    "mix_bias": {
                        "type": "number",
                        "default": 1.5,
                        "description": "Latin token preservation logit bias in <mix> mode.",
                    },
                    "length_penalty": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1.0,
                        "description": "Beam search length normalization exponent.",
                    },
                    "act_early_exit": {
                        "type": "boolean",
                        "description": "Override ACT early-exit sliced encoder routing.",
                    },
                    "exit_loop": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "description": "Explicit encoder loop depth override.",
                    },
                },
            },
        },
        {
            "name": "shobdo_speak_wav",
            "description": (
                "Synthesize 24 kHz mono PCM16 Bangla WAV audio locally via VoiceONNX into the "
                "sandboxed --output-dir directory (rejects '..' traversal and symlink escapes)."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text"],
                "properties": {
                    "text": {"type": "string", "minLength": 1, "description": "Bangla text or SSML-Lite markup."},
                    "output_path": {
                        "type": "string",
                        "description": "Relative .wav path inside --output-dir sandbox (auto-named if omitted).",
                    },
                    "voice": {
                        "type": "string",
                        "default": "female",
                        "description": "Voice speaker name or alias (e.g. female, male, bd_female, in_male).",
                    },
                    "speed": {
                        "type": "number",
                        "minimum": 0.25,
                        "maximum": 4.0,
                        "default": 1.0,
                        "description": "Speaking rate multiplier.",
                    },
                    "pitch_shift": {
                        "type": "number",
                        "minimum": -12.0,
                        "maximum": 12.0,
                        "default": 0.0,
                        "description": "Pitch shift in semitones.",
                    },
                    "pitch_range": {
                        "type": "number",
                        "minimum": 0.25,
                        "maximum": 3.0,
                        "default": 1.0,
                        "description": "Intonation pitch range multiplier.",
                    },
                    "ssml": {
                        "type": "boolean",
                        "description": "Force SSML-Lite parsing on or off (auto-detected if omitted).",
                    },
                },
            },
        },
        {
            "name": "shobdo_transcribe_wav",
            "description": (
                "Transcribe a sandboxed WAV audio file locally via EarONNX with optional "
                "KN3-LM v2 / bigram N-best rescoring and beam/LM telemetry."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["audio_path"],
                "properties": {
                    "audio_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Path to .wav file inside --allowed-root sandbox.",
                    },
                    "beam_size": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 64,
                        "default": 8,
                        "description": "CTC prefix beam search width.",
                    },
                    "nbest_lm": {
                        "type": "boolean",
                        "description": "Enable/disable KN3-LM v2 N-best rescoring (auto-discovers LM if omitted).",
                    },
                    "lm_path": {
                        "type": "string",
                        "description": "Optional sandboxed LM file path inside --allowed-root or --models-dir.",
                    },
                    "lm_weight": {
                        "type": "number",
                        "description": "Language model interpolation weight.",
                    },
                    "word_bonus": {
                        "type": "number",
                        "description": "Per-word insertion bonus during N-best rescoring.",
                    },
                    "sample_rate": {
                        "type": "integer",
                        "minimum": 8000,
                        "maximum": 96000,
                        "default": 16000,
                        "description": "Fallback sample rate for raw PCM inputs.",
                    },
                },
            },
        },
        {
            "name": "shobdo_read_image",
            "description": (
                "Run local offline ReadONNX Bangla OCR on a sandboxed PNG/JPEG image inside "
                "--allowed-root, returning reading-order lines, bounding boxes, and confidence scores."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["image_path"],
                "properties": {
                    "image_path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Path to PNG/JPEG image inside --allowed-root sandbox.",
                    },
                    "conf_threshold": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.92,
                        "description": "Confidence threshold below which optional Sense <fix> routing triggers.",
                    },
                    "use_sense_fix": {
                        "type": "boolean",
                        "default": False,
                        "description": "Route low-confidence OCR lines through loaded SenseONNX <fix> mode.",
                    },
                },
            },
        },
        {
            "name": "shobdo_models_info",
            "description": (
                "Inspect shobdo/registry.v2.json model catalog, local --models-dir shard availability, "
                "byte-cap compliance, loaded engine status, and SHA-256 verification status."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "verify_sha256": {
                        "type": "boolean",
                        "default": True,
                        "description": "Compute and verify SHA-256 digests of present model files.",
                    },
                    "family": {
                        "type": "string",
                        "enum": ["voice", "sense", "ear", "read"],
                        "description": "Optional filter to a single model family.",
                    },
                },
            },
        },
        {
            "name": "shobdo_doctor",
            "description": (
                "Run Shobdo local environment, SHA-256 integrity, ONNX op-anatomy, and zero-dependency "
                "linguistic sanity diagnostics and return a structured JSON health report."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "verify_sha256": {
                        "type": "boolean",
                        "default": True,
                        "description": "Verify SHA-256 digests for all shipped ONNX and metadata files.",
                    },
                    "check_onnx_ops": {
                        "type": "boolean",
                        "default": True,
                        "description": "Audit ONNX graph anatomy for zero ConvInteger and < 30 MB caps.",
                    },
                },
            },
        },
        {
            "name": "shobdo_enhance_wav",
            "description": "Denoise a sandboxed 16 kHz WAV file via Shobdo Clear v1.0 and write an enhanced WAV.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["audio_path"],
                "properties": {
                    "audio_path": {"type": "string", "minLength": 1},
                    "output_path": {"type": "string", "minLength": 1},
                    "sample_rate": {"type": "integer", "minimum": 8000, "maximum": 96000, "default": 16000},
                },
            },
        },
        {
            "name": "shobdo_diarize_wav",
            "description": "Segment a sandboxed WAV file into speaker turns via Shobdo Echo v1.0.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["audio_path"],
                "properties": {
                    "audio_path": {"type": "string", "minLength": 1},
                    "dim": {"type": "integer", "enum": [64, 128, 192], "default": 192},
                    "max_speakers": {"type": "integer", "minimum": 1, "maximum": 12, "default": 6},
                    "transcribe": {"type": "boolean", "default": False},
                },
            },
        },
        {
            "name": "shobdo_verify_speaker",
            "description": "Compare two sandboxed WAV files via Shobdo Echo v1.0 speaker verification.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["audio_a_path", "audio_b_path"],
                "properties": {
                    "audio_a_path": {"type": "string", "minLength": 1},
                    "audio_b_path": {"type": "string", "minLength": 1},
                    "dim": {"type": "integer", "enum": [64, 128, 192], "default": 192},
                    "threshold": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                },
            },
        },
        {
            "name": "shobdo_bridge_embed",
            "description": "Encode text, sandboxed WAV audio, or sandboxed image into Shobdo Bridge v1.0 Platonic space.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["modality"],
                "properties": {
                    "modality": {"type": "string", "enum": ["text", "audio", "image"]},
                    "text": {"type": "string", "minLength": 1},
                    "audio_path": {"type": "string", "minLength": 1},
                    "image_path": {"type": "string", "minLength": 1},
                    "dim": {"type": "integer", "enum": [64, 128, 256, 384], "default": 384},
                    "binary": {"type": "boolean", "default": False},
                },
            },
        },
        {
            "name": "shobdo_bridge_search",
            "description": "Cross-modal retrieval against text candidates using Shobdo Bridge v1.0 Platonic embeddings.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["query_modality", "candidates"],
                "properties": {
                    "query_modality": {"type": "string", "enum": ["text", "audio", "image"]},
                    "query_text": {"type": "string", "minLength": 1},
                    "query_audio_path": {"type": "string", "minLength": 1},
                    "query_image_path": {"type": "string", "minLength": 1},
                    "candidates": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
                    "dim": {"type": "integer", "enum": [64, 128, 256, 384], "default": 384},
                },
            },
        },
    ]


class ShobdoMCPServer:
    """Pure-Python stdlib MCP JSON-RPC 2.0 server for offline Shobdo Bangla AI."""

    def __init__(
        self,
        *,
        models_dir: Path | str | None = None,
        output_dir: Path | str = "/tmp/shobdo-mcp-out",
        allowed_root: Path | str = ".",
        registry: EngineRegistry | None = None,
        threads: int = 1,
        auto_load: bool = True,
    ) -> None:
        self.models_dir = _resolve_default_models_dir(models_dir)
        self.output_dir = Path(os.path.realpath(str(Path(output_dir).expanduser())))
        self.allowed_root = Path(os.path.realpath(str(Path(allowed_root).expanduser())))
        if registry is not None:
            self.registry = registry
            if self.registry.models_dir is None:
                self.registry.models_dir = self.models_dir
        else:
            self.registry = EngineRegistry(
                models_dir=self.models_dir,
                threads=max(1, int(threads)),
                auto_load=bool(auto_load),
            )
        self.initialized = False
        self.protocol_version = DEFAULT_PROTOCOL_VERSION
        self._output_counter = 0
        self._tools = build_tool_definitions()
        self._tool_map: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "shobdo_phonemize": self._tool_phonemize,
            "shobdo_normalize": self._tool_normalize,
            "shobdo_sense": self._tool_sense,
            "shobdo_speak_wav": self._tool_speak_wav,
            "shobdo_transcribe_wav": self._tool_transcribe_wav,
            "shobdo_read_image": self._tool_read_image,
            "shobdo_models_info": self._tool_models_info,
            "shobdo_doctor": self._tool_doctor,
            "shobdo_enhance_wav": self._tool_enhance_wav,
            "shobdo_diarize_wav": self._tool_diarize_wav,
            "shobdo_verify_speaker": self._tool_verify_speaker,
            "shobdo_bridge_embed": self._tool_bridge_embed,
            "shobdo_bridge_search": self._tool_bridge_search,
        }

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def _validate_allowed_keys(self, args: dict[str, Any], allowed: set[str], tool_name: str) -> None:
        unknown = sorted(set(args.keys()) - allowed)
        if unknown:
            raise InvalidParamsError(f"Unknown parameter(s) for {tool_name}: {', '.join(unknown)}")

    def _tool_phonemize(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(
            args,
            {"text", "rules", "schema", "mode", "normalize", "include_trace"},
            "shobdo_phonemize",
        )
        text = _parse_str("text", args.get("text"))
        rules = _parse_str("rules", args.get("rules", "v2"))
        if rules not in ("v1", "v2"):
            raise InvalidParamsError(f"Parameter 'rules' must be 'v1' or 'v2', got {rules!r}")
        schema = _parse_int("schema", args.get("schema", 2), min_value=1, max_value=2)
        mode = _parse_str("mode", args.get("mode", "phonological"))
        if mode not in ("phonological", "naive"):
            raise InvalidParamsError(f"Parameter 'mode' must be 'phonological' or 'naive', got {mode!r}")
        normalize = _parse_bool("normalize", args.get("normalize", True))
        include_trace = _parse_bool("include_trace", args.get("include_trace", False))

        from shobdo_voice.text import phonemize, trace_text

        try:
            ph = phonemize(text, mode=mode, rules=rules, schema=schema, normalize=normalize)
        except ValueError as exc:
            raise InvalidParamsError(f"Unable to phonemize input text: {exc}") from exc

        symbols = list(ph.symbols)
        phonemes = [s for s in symbols if s not in ("<pad>", "<bos>", "<eos>")]
        ipa_tokens, ipa_str = _symbols_to_ipa(symbols)
        out: dict[str, Any] = {
            "text": text,
            "rules": rules,
            "schema": schema,
            "mode": mode,
            "normalized": normalize,
            "symbols": symbols,
            "phonemes": phonemes,
            "ipa": ipa_str,
            "ipa_tokens": ipa_tokens,
            "token_ids": list(ph.ids),
            "weights": list(ph.weight),
            "unknown": list(ph.unknown),
            "token_count": len(ph.ids),
        }
        if include_trace:
            out["trace"] = trace_text(text, rules=rules, schema=schema, normalize=normalize)
        return out

    def _tool_normalize(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(
            args,
            {"text", "expand_latin", "year_century_style", "preserve_sentence_punct", "include_trace"},
            "shobdo_normalize",
        )
        text = _parse_str("text", args.get("text"), allow_empty=True)
        expand_latin = _parse_bool("expand_latin", args.get("expand_latin", True))
        year_century_style = _parse_bool("year_century_style", args.get("year_century_style", True))
        preserve_sentence_punct = _parse_bool(
            "preserve_sentence_punct", args.get("preserve_sentence_punct", True)
        )
        include_trace = _parse_bool("include_trace", args.get("include_trace", True))

        from shobdo_ear import route_to_sense_mode
        from shobdo_norm import NormOptions, normalize_text

        nfc_nukta = _stage1_nfc_nukta(text)
        opts = NormOptions(
            expand_latin=expand_latin,
            year_century_style=year_century_style,
            preserve_sentence_punct=preserve_sentence_punct,
        )
        trace_events: list[dict[str, Any]] = []
        normalized = normalize_text(text, opts=opts, trace=trace_events)

        latin_tokens = _LATIN_WORD_RE.findall(text)
        romanization_events = [ev for ev in trace_events if ev.get("stage") in _ROMANIZATION_STAGES]

        payload: dict[str, Any] = {
            "input_text": text,
            "nfc_nukta_text": nfc_nukta,
            "normalized_text": normalized,
            "changed": normalized != text,
            "script_audit": {
                "input": _audit_script(text),
                "output": _audit_script(normalized),
            },
            "romanization_audit": {
                "expand_latin": expand_latin,
                "latin_tokens": latin_tokens,
                "expanded_latin_events": romanization_events,
                "recommended_sense_mode": route_to_sense_mode(text) if text.strip() else "<bn>",
            },
        }
        if include_trace:
            payload["trace"] = trace_events
        return payload

    def _build_sense_telemetry(
        self,
        sense: Any,
        mode: str,
        output_text: str,
        raw_details: dict[str, Any] | None,
        elapsed_ms: float,
    ) -> dict[str, Any]:
        tel: dict[str, Any] = {}
        if isinstance(raw_details, dict):
            tel.update(raw_details)
        else:
            last = getattr(sense, "last_telemetry", None)
            if isinstance(last, dict):
                tel.update(last)

        meta = getattr(sense, "meta", None)
        cfg = meta.get("config") if isinstance(meta, dict) else None
        default_loops = int(cfg.get("enc_loops", 4)) if isinstance(cfg, dict) else 4
        enc_loops = max(1, int(tel.get("enc_loops", default_loops)))
        rec_loop = min(
            enc_loops,
            int(tel.get("recommended_exit_loop", DEFAULT_SENSE_ACT_EXIT_LOOP.get(mode, enc_loops))),
        )
        est_saved = float(
            tel.get(
                "estimated_flops_saved_pct",
                round(max(0.0, (enc_loops - rec_loop) / float(enc_loops)) * 100.0, 1),
            )
        )
        act_exit = min(enc_loops, max(1, int(tel.get("act_exit_loop", enc_loops))))
        act_sliced = bool(tel.get("act_sliced_used", False))
        realized_saved = float(
            tel.get(
                "act_realized_flops_saved_pct",
                round(max(0.0, (enc_loops - act_exit) / float(enc_loops)) * 100.0, 1) if act_sliced else 0.0,
            )
        )
        default_enc = str((meta or {}).get("encoder_file") or "shobdo-sense-encoder-int8.onnx")
        return {
            "mode": mode,
            "enc_loops": enc_loops,
            "recommended_exit_loop": rec_loop,
            "estimated_flops_saved_pct": est_saved,
            "act_exit_loop": act_exit,
            "act_sliced_used": act_sliced,
            "act_realized_flops_saved_pct": realized_saved,
            "act_encoder_file": str(tel.get("act_encoder_file") or default_enc),
            "encode_ms": round(float(tel.get("encode_ms", 0.0)), 3),
            "decode_ms": round(float(tel.get("decode_ms", elapsed_ms)), 3),
            "output_chars": len(output_text),
        }

    def _tool_sense(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(
            args,
            {"text", "mode", "max_new_tokens", "beam_size", "mix_bias", "length_penalty", "act_early_exit", "exit_loop"},
            "shobdo_sense",
        )
        text = _parse_str("text", args.get("text"))
        mode = _parse_str("mode", args.get("mode", "<bn>"))
        if mode not in SENSE_MODES:
            raise InvalidParamsError(f"Unsupported Sense mode {mode!r}; expected one of {list(SENSE_MODES)}")
        max_new_tokens = _parse_int("max_new_tokens", args.get("max_new_tokens", 128), min_value=1, max_value=512)
        beam_size = _parse_int("beam_size", args.get("beam_size", 1), min_value=1, max_value=16)
        mix_bias = _parse_finite_float("mix_bias", args.get("mix_bias", 1.5))
        length_penalty = _parse_finite_float("length_penalty", args.get("length_penalty", 1.0), strict_gt=0.0)
        act_early_exit = (
            _parse_bool("act_early_exit", args["act_early_exit"])
            if "act_early_exit" in args and args["act_early_exit"] is not None
            else None
        )
        exit_loop = (
            _parse_int("exit_loop", args["exit_loop"], min_value=1, max_value=8)
            if "exit_loop" in args and args["exit_loop"] is not None
            else None
        )

        sense = self.registry.get_sense()
        raw_kw: dict[str, Any] = {
            "mode": mode,
            "max_new_tokens": max_new_tokens,
            "beam_size": beam_size,
            "mix_bias": mix_bias,
            "length_penalty": length_penalty,
        }
        if act_early_exit is not None:
            raw_kw["act_early_exit"] = act_early_exit
        if exit_loop is not None:
            raw_kw["exit_loop"] = exit_loop

        t0 = time.perf_counter()
        raw_details: dict[str, Any] | None = None
        if callable(getattr(sense, "run_with_details", None)):
            fn = sense.run_with_details
            res = fn(text, **_filter_kwargs(fn, raw_kw))
            if isinstance(res, dict):
                raw_details = res
                output_text = str(res.get("text", res.get("output", "")))
            else:
                output_text = str(res)
        else:
            fn = sense.run
            output_text = str(fn(text, **_filter_kwargs(fn, raw_kw)))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        telemetry = self._build_sense_telemetry(sense, mode, output_text, raw_details, elapsed_ms)
        return {
            "output": output_text,
            "text": output_text,
            "mode": mode,
            "latency_ms": elapsed_ms,
            "act_telemetry": telemetry,
        }

    def _tool_speak_wav(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(
            args,
            {"text", "output_path", "voice", "speed", "pitch_shift", "pitch_range", "ssml"},
            "shobdo_speak_wav",
        )
        text = _parse_str("text", args.get("text"))
        voice_name = _parse_str("voice", args.get("voice", "female"))
        speed = _parse_finite_float("speed", args.get("speed", 1.0), min_value=0.25, max_value=4.0)
        pitch_shift = _parse_finite_float("pitch_shift", args.get("pitch_shift", 0.0), min_value=-12.0, max_value=12.0)
        pitch_range = _parse_finite_float("pitch_range", args.get("pitch_range", 1.0), min_value=0.25, max_value=3.0)
        ssml = _parse_bool("ssml", args["ssml"]) if "ssml" in args and args["ssml"] is not None else None

        # Enforce output sandbox BEFORE touching filesystem or engine
        self._output_counter += 1
        target_path = resolve_sandbox_output_path(
            args.get("output_path"),
            self.output_dir,
            field="output_path",
            default_prefix="shobdo_voice",
            required_suffix=".wav",
            counter=self._output_counter,
        )

        voice = self.registry.get_voice()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        # Re-verify containment after directory creation
        target_path = _check_sandbox_containment(
            target_path,
            self.output_dir,
            field="output_path",
            forbid_final_symlink=True,
        )

        voice_kw: dict[str, Any] = {
            "voice": voice_name,
            "speed": speed,
            "pitch_shift": pitch_shift,
            "pitch_range": pitch_range,
        }
        if ssml is not None:
            voice_kw["ssml"] = ssml

        t0 = time.perf_counter()
        if callable(getattr(voice, "speak_to_wav", None)):
            fn = voice.speak_to_wav
            ret = fn(text, target_path, **_filter_kwargs(fn, voice_kw))
            written = Path(ret) if ret is not None else target_path
        else:
            fn = voice.speak
            pcm, sr = fn(text, **_filter_kwargs(fn, voice_kw))
            from shobdo import write_pcm16_wav

            written = Path(write_pcm16_wav(target_path, pcm, sample_rate=int(sr)))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        written_real = Path(os.path.realpath(str(written)))
        wav_info = _probe_wav_file(written_real)
        rel = (
            str(written_real.relative_to(self.output_dir))
            if written_real.is_relative_to(self.output_dir)
            else written_real.name
        )
        return {
            "output_path": str(written_real),
            "relative_path": rel,
            "voice": voice_name,
            "speed": speed,
            "sample_rate": wav_info["sample_rate"] or 24000,
            "channels": wav_info["channels"] or 1,
            "duration_s": wav_info["duration_s"],
            "bytes": wav_info["bytes"],
            "latency_ms": elapsed_ms,
        }

    def _discover_default_lm_path(self) -> Path | None:
        for fname in ("shobdo-ear-kn3-lm.json.gz", "shobdo-ear-lm-v1.json"):
            cand = self.models_dir / fname
            if cand.is_file():
                return cand
        return None

    def _tool_transcribe_wav(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(
            args,
            {"audio_path", "beam_size", "nbest_lm", "lm_path", "lm_weight", "word_bonus", "sample_rate"},
            "shobdo_transcribe_wav",
        )
        audio_path = resolve_sandbox_input_path(
            args.get("audio_path"),
            self.allowed_root,
            field="audio_path",
            allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
            max_bytes=MAX_AUDIO_FILE_BYTES,
        )
        beam_size = _parse_int("beam_size", args.get("beam_size", 8), min_value=1, max_value=64)
        sample_rate = _parse_int("sample_rate", args.get("sample_rate", 16000), min_value=8000, max_value=96000)
        nbest_lm = (
            _parse_bool("nbest_lm", args["nbest_lm"])
            if "nbest_lm" in args and args["nbest_lm"] is not None
            else None
        )
        lm_weight = (
            _parse_finite_float("lm_weight", args["lm_weight"])
            if "lm_weight" in args and args["lm_weight"] is not None
            else None
        )
        word_bonus = (
            _parse_finite_float("word_bonus", args["word_bonus"])
            if "word_bonus" in args and args["word_bonus"] is not None
            else None
        )

        resolved_lm_path: Path | None = None
        if "lm_path" in args and args["lm_path"] is not None:
            resolved_lm_path = resolve_sandbox_input_path(
                args["lm_path"],
                self.allowed_root,
                field="lm_path",
                allowed_extensions=(".json", ".gz"),
                max_bytes=MAX_AUDIO_FILE_BYTES,
                extra_roots=(self.models_dir,),
            )
        elif nbest_lm is not False:
            resolved_lm_path = self._discover_default_lm_path()

        ear = self.registry.get_ear()
        ear_kw: dict[str, Any] = {
            "sample_rate": sample_rate,
            "beam_size": beam_size,
        }
        if nbest_lm is not None:
            ear_kw["nbest_lm"] = nbest_lm
        elif resolved_lm_path is not None:
            ear_kw["nbest_lm"] = True
        if resolved_lm_path is not None:
            ear_kw["lm_path"] = resolved_lm_path
        if lm_weight is not None:
            ear_kw["lm_weight"] = lm_weight
        if word_bonus is not None:
            ear_kw["word_bonus"] = word_bonus

        t0 = time.perf_counter()
        details: dict[str, Any] | None = None
        if callable(getattr(ear, "transcribe_with_details", None)):
            fn = ear.transcribe_with_details
            res = fn(audio_path, **_filter_kwargs(fn, ear_kw))
            if isinstance(res, dict):
                details = res
                text = str(res.get("text", ""))
            else:
                text = str(res)
        else:
            fn = ear.transcribe
            call_kw = dict(ear_kw)
            if _callable_accepts_kwarg(fn, "return_details"):
                call_kw["return_details"] = True
            res = fn(audio_path, **_filter_kwargs(fn, call_kw))
            if isinstance(res, dict):
                details = res
                text = str(res.get("text", ""))
            else:
                text = str(res)
                last = getattr(ear, "last_result", None)
                if isinstance(last, dict):
                    details = last
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        wav_info = _probe_wav_file(audio_path)
        tel: dict[str, Any] = {
            "beam_size": int(details.get("beam_size", beam_size)) if isinstance(details, dict) else beam_size,
            "lm_rescored": bool(details.get("lm_rescored", False)) if isinstance(details, dict) else False,
            "lm_type": str(details.get("lm_type", "none")) if isinstance(details, dict) else "none",
            "lm_weight": float(details.get("lm_weight", lm_weight or 0.0)) if isinstance(details, dict) else float(lm_weight or 0.0),
            "word_bonus": float(details.get("word_bonus", word_bonus or 0.0)) if isinstance(details, dict) else float(word_bonus or 0.0),
            "lm_path": (
                details.get("lm_path")
                if isinstance(details, dict) and "lm_path" in details
                else (str(resolved_lm_path) if resolved_lm_path is not None else None)
            ),
            "nbest": list(details.get("nbest", [])) if isinstance(details, dict) and isinstance(details.get("nbest"), list) else [],
        }
        return {
            "text": text,
            "audio_path": str(audio_path),
            "audio_bytes": wav_info["bytes"],
            "sample_rate": wav_info["sample_rate"],
            "duration_s": wav_info["duration_s"],
            "latency_ms": elapsed_ms,
            "telemetry": tel,
        }

    def _tool_read_image(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(
            args,
            {"image_path", "conf_threshold", "use_sense_fix"},
            "shobdo_read_image",
        )
        image_path = resolve_sandbox_input_path(
            args.get("image_path"),
            self.allowed_root,
            field="image_path",
            allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
            max_bytes=MAX_IMAGE_FILE_BYTES,
        )
        conf_threshold = _parse_finite_float(
            "conf_threshold", args.get("conf_threshold", 0.92), min_value=0.0, max_value=1.0
        )
        use_sense_fix = _parse_bool("use_sense_fix", args.get("use_sense_fix", False))

        read_eng = self.registry.get_read()
        sense_eng = self.registry.get_sense() if use_sense_fix else None

        fn = read_eng.read_image
        call_kw = _filter_kwargs(
            fn,
            {"sense": sense_eng, "conf_threshold": conf_threshold},
        )
        t0 = time.perf_counter()
        raw_lines = fn(image_path, **call_kw)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        lines: list[dict[str, Any]] = []
        confs: list[float] = []
        for item in raw_lines or []:
            if isinstance(item, dict):
                txt = str(item.get("text", ""))
                conf = float(item.get("conf", 0.0))
                if not math.isfinite(conf):
                    conf = 0.0
                box = list(item.get("box", []))
                lines.append({"text": txt, "conf": round(conf, 4), "box": box})
                confs.append(conf)
            else:
                lines.append({"text": str(item), "conf": 0.0, "box": []})

        mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
        return {
            "text": "\n".join(line["text"] for line in lines),
            "lines": lines,
            "line_count": len(lines),
            "mean_confidence": mean_conf,
            "image_path": str(image_path),
            "image_bytes": int(image_path.stat().st_size),
            "sense_fix_enabled": use_sense_fix,
            "latency_ms": elapsed_ms,
        }

    def _tool_models_info(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(args, {"verify_sha256", "family"}, "shobdo_models_info")
        verify_sha256 = _parse_bool("verify_sha256", args.get("verify_sha256", True))
        family_filter = args.get("family")
        if family_filter is not None:
            family_filter = _parse_str("family", family_filter)
            if family_filter not in ("voice", "sense", "ear", "read"):
                raise InvalidParamsError(
                    f"Parameter 'family' must be one of voice, sense, ear, read; got {family_filter!r}"
                )

        reg_path = _registry_path()
        registry = json.loads(reg_path.read_text(encoding="utf-8"))
        max_file_bytes = int(registry.get("max_file_bytes", 30_000_000))
        families_raw = registry.get("families", {})
        loaded_set = set(self.registry.loaded_modalities())

        families_out: dict[str, dict[str, Any]] = {}
        total_files = 0
        present_files = 0
        sha_verified = 0
        sha_mismatches = 0

        for fam_name, variants in families_raw.items():
            if family_filter is not None and fam_name != family_filter:
                continue
            fam_variants: dict[str, Any] = {}
            for var_name, spec in variants.items():
                files_out: list[dict[str, Any]] = []
                all_on_disk = True
                all_sha_ok = True
                for fobj in spec.get("files", []):
                    fname = str(fobj.get("file", ""))
                    expected_bytes = int(fobj.get("bytes", 0))
                    expected_sha = str(fobj.get("sha256", "")).strip().lower()
                    fpath = self.models_dir / fname
                    on_disk = fpath.is_file()
                    actual_bytes = int(fpath.stat().st_size) if on_disk else None
                    total_files += 1
                    if on_disk:
                        present_files += 1
                    else:
                        all_on_disk = False

                    actual_sha: str | None = None
                    if not on_disk:
                        sha_status = "missing"
                        all_sha_ok = False
                    elif verify_sha256:
                        actual_sha = _sha256_file(fpath)
                        if actual_sha == expected_sha:
                            sha_status = "match"
                            sha_verified += 1
                        else:
                            sha_status = "mismatch"
                            sha_mismatches += 1
                            all_sha_ok = False
                    else:
                        sha_status = "skipped"

                    eff_bytes = actual_bytes if actual_bytes is not None else expected_bytes
                    files_out.append(
                        {
                            "file": fname,
                            "on_disk": on_disk,
                            "expected_bytes": expected_bytes,
                            "actual_bytes": actual_bytes,
                            "under_30mb": 0 < eff_bytes < max_file_bytes,
                            "expected_sha256": expected_sha,
                            "actual_sha256": actual_sha,
                            "sha256_status": sha_status,
                        }
                    )
                fam_variants[var_name] = {
                    "status": str(spec.get("status", "cataloged")),
                    "loaded": fam_name in loaded_set,
                    "all_on_disk": all_on_disk and bool(files_out),
                    "all_sha256_match": all_sha_ok if verify_sha256 else None,
                    "files": files_out,
                }
            families_out[fam_name] = fam_variants

        aux_assets = {
            name: {
                "on_disk": (self.models_dir / name).is_file(),
                "bytes": int((self.models_dir / name).stat().st_size) if (self.models_dir / name).is_file() else None,
            }
            for name in ("manifest.v2.json", "shobdo-ear-kn3-lm.json.gz", "shobdo-ear-lm-v1.json")
        }

        return {
            "schema_version": int(registry.get("schema_version", 2)),
            "release_tag": str(registry.get("release_tag", "v1.0.0")),
            "license": str(registry.get("license", "Apache-2.0")),
            "max_file_bytes": max_file_bytes,
            "registry_path": str(reg_path),
            "models_dir": str(self.models_dir),
            "verify_sha256": verify_sha256,
            "loaded_modalities": sorted(loaded_set),
            "summary": {
                "total_files": total_files,
                "present_files": present_files,
                "sha256_verified": sha_verified,
                "sha256_mismatches": sha_mismatches,
            },
            "auxiliary_assets": aux_assets,
            "families": families_out,
        }

    def _tool_doctor(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(args, {"verify_sha256", "check_onnx_ops"}, "shobdo_doctor")
        verify_sha256 = _parse_bool("verify_sha256", args.get("verify_sha256", True))
        check_onnx_ops = _parse_bool("check_onnx_ops", args.get("check_onnx_ops", True))

        if self.registry.doctor_fn is not None:
            return self.registry.doctor_fn(
                models_dir=self.models_dir,
                verify_sha256=verify_sha256,
                check_onnx_ops=check_onnx_ops,
                json_output=True,
            )

        from shobdo.doctor import run_doctor

        return run_doctor(
            self.models_dir,
            verify_sha256=verify_sha256,
            check_onnx_ops=check_onnx_ops,
            json_output=True,
        )

    def _tool_enhance_wav(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(args, {"audio_path", "output_path", "sample_rate"}, "shobdo_enhance_wav")
        audio_path = resolve_sandbox_input_path(
            args.get("audio_path"),
            self.allowed_root,
            field="audio_path",
            allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
            max_bytes=MAX_AUDIO_FILE_BYTES,
        )
        out_path = resolve_sandbox_output_path(
            args.get("output_path"),
            self.output_dir,
            field="output_path",
            default_prefix="shobdo_clear",
            required_suffix=".wav",
            counter=self._output_counter,
        )
        self._output_counter += 1
        from shobdo import write_pcm16_wav
        from shobdo.ear import _decode_audio_input

        samples, sr = _decode_audio_input(audio_path)
        clr = self.registry.get_clear()
        enhanced = clr.enhance_pcm(samples, sample_rate=int(args.get("sample_rate", sr)))
        written = Path(write_pcm16_wav(out_path, enhanced, sample_rate=int(args.get("sample_rate", sr))))
        wav_info = _probe_wav_file(written)
        return {
            "output_path": str(written),
            "sample_rate": wav_info["sample_rate"] or int(sr),
            "bytes": wav_info["bytes"],
            "fallback_mode": bool(clr.fallback_mode),
        }

    def _tool_diarize_wav(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(args, {"audio_path", "dim", "max_speakers", "transcribe"}, "shobdo_diarize_wav")
        audio_path = resolve_sandbox_input_path(
            args.get("audio_path"),
            self.allowed_root,
            field="audio_path",
            allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
            max_bytes=MAX_AUDIO_FILE_BYTES,
        )
        dim = _parse_int("dim", args.get("dim", 192), min_value=64, max_value=192)
        if dim not in (64, 128, 192):
            raise InvalidParamsError("Parameter 'dim' must be 64, 128, or 192")
        max_speakers = _parse_int("max_speakers", args.get("max_speakers", 6), min_value=1, max_value=12)
        transcribe = _parse_bool("transcribe", args.get("transcribe", False))
        from shobdo.ear import _decode_audio_input

        samples, sr = _decode_audio_input(audio_path)
        ech = self.registry.get_echo()
        if transcribe and self.registry.ear is not None:
            return ech.diarize_and_transcribe(samples, ear_runtime=self.registry.ear, sample_rate=sr)
        return ech.diarize_audio(samples, sample_rate=sr, dim=dim, max_speakers=max_speakers)

    def _tool_verify_speaker(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(args, {"audio_a_path", "audio_b_path", "dim", "threshold"}, "shobdo_verify_speaker")
        p_a = resolve_sandbox_input_path(
            args.get("audio_a_path"),
            self.allowed_root,
            field="audio_a_path",
            allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
            max_bytes=MAX_AUDIO_FILE_BYTES,
        )
        p_b = resolve_sandbox_input_path(
            args.get("audio_b_path"),
            self.allowed_root,
            field="audio_b_path",
            allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
            max_bytes=MAX_AUDIO_FILE_BYTES,
        )
        dim = _parse_int("dim", args.get("dim", 192), min_value=64, max_value=192)
        if dim not in (64, 128, 192):
            raise InvalidParamsError("Parameter 'dim' must be 64, 128, or 192")
        threshold = (
            _parse_finite_float("threshold", args["threshold"], min_value=-1.0, max_value=1.0)
            if args.get("threshold") is not None
            else None
        )
        from shobdo.ear import _decode_audio_input

        pcm_a, sr_a = _decode_audio_input(p_a)
        pcm_b, _ = _decode_audio_input(p_b)
        return self.registry.get_echo().verify(pcm_a, pcm_b, sample_rate=sr_a, dim=dim, threshold=threshold)

    def _encode_bridge_vector(self, args: dict[str, Any], modality: str, *, dim: int) -> list[float]:
        br = self.registry.get_bridge()
        if modality == "text":
            txt = _parse_str("text", args.get("text", args.get("query_text")))
            return br.encode_text([txt], dim=dim)[0]
        if modality == "audio":
            key = "audio_path" if "audio_path" in args else "query_audio_path"
            ap = resolve_sandbox_input_path(
                args.get(key),
                self.allowed_root,
                field=key,
                allowed_extensions=ALLOWED_AUDIO_EXTENSIONS,
                max_bytes=MAX_AUDIO_FILE_BYTES,
            )
            from shobdo.ear import _decode_audio_input

            pcm, sr = _decode_audio_input(ap)
            return br.encode_audio([pcm], sample_rate=sr, dim=dim)[0]
        if modality == "image":
            key = "image_path" if "image_path" in args else "query_image_path"
            ip = resolve_sandbox_input_path(
                args.get(key),
                self.allowed_root,
                field=key,
                allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
                max_bytes=MAX_IMAGE_FILE_BYTES,
            )
            raw = ip.read_bytes()
            grid = [[float(b) / 255.0 for b in raw[:24]] or [0.0] * 24] * 24
            return br.encode_image([grid], dim=dim)[0]
        raise InvalidParamsError(f"Unsupported modality: {modality!r}")

    def _tool_bridge_embed(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(args, {"modality", "text", "audio_path", "image_path", "dim", "binary"}, "shobdo_bridge_embed")
        mod = _parse_str("modality", args.get("modality"))
        if mod not in ("text", "audio", "image"):
            raise InvalidParamsError("Parameter 'modality' must be 'text', 'audio', or 'image'")
        dim = _parse_int("dim", args.get("dim", 384), min_value=64, max_value=384)
        if dim not in (64, 128, 256, 384):
            raise InvalidParamsError("Parameter 'dim' must be 64, 128, 256, or 384")
        binary = _parse_bool("binary", args.get("binary", False))
        vec = self._encode_bridge_vector(args, mod, dim=dim)
        br = self.registry.get_bridge()
        return {
            "modality": mod,
            "dim": dim,
            "binary": binary,
            "fallback_mode": bool(br.fallback_mode),
            "embedding": br.binarize(vec).hex() if binary else vec,
        }

    def _tool_bridge_search(self, args: dict[str, Any]) -> dict[str, Any]:
        self._validate_allowed_keys(
            args,
            {"query_modality", "query_text", "query_audio_path", "query_image_path", "candidates", "top_k", "dim"},
            "shobdo_bridge_search",
        )
        q_mod = _parse_str("query_modality", args.get("query_modality"))
        if q_mod not in ("text", "audio", "image"):
            raise InvalidParamsError("Parameter 'query_modality' must be 'text', 'audio', or 'image'")
        raw_cands = args.get("candidates")
        if not isinstance(raw_cands, list) or not raw_cands or not all(isinstance(c, str) and c.strip() for c in raw_cands):
            raise InvalidParamsError("Parameter 'candidates' must be a non-empty array of strings")
        dim = _parse_int("dim", args.get("dim", 384), min_value=64, max_value=384)
        if dim not in (64, 128, 256, 384):
            raise InvalidParamsError("Parameter 'dim' must be 64, 128, 256, or 384")
        top_k = _parse_int("top_k", args.get("top_k", 5), min_value=1, max_value=50)
        q_vec = self._encode_bridge_vector(args, q_mod, dim=dim)
        br = self.registry.get_bridge()
        c_vecs = br.encode_text(raw_cands, dim=dim)
        return {
            "query_modality": q_mod,
            "dim": dim,
            "fallback_mode": bool(br.fallback_mode),
            "results": br.cross_modal_search(q_vec, c_vecs, top_k=top_k),
        }

    # ------------------------------------------------------------------
    # Resources
    # ------------------------------------------------------------------

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "shobdo://registry/v2":
            text = _registry_path().read_text(encoding="utf-8")
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
        if uri == "shobdo://phonology/rules-v2":
            text = _phonology_rules_path().read_text(encoding="utf-8")
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
        if uri == "shobdo://sense/modes":
            doc = {
                "modes": [
                    {
                        "mode": m,
                        "description": SENSE_MODE_DESCRIPTIONS[m],
                        "recommended_act_exit_loop": DEFAULT_SENSE_ACT_EXIT_LOOP[m],
                    }
                    for m in SENSE_MODES
                ]
            }
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": strict_json_dumps(doc),
                    }
                ]
            }
        if uri == "shobdo://server/status":
            doc = {
                "server": SERVER_NAME,
                "version": _shobdo_version(),
                "protocol_version": self.protocol_version,
                "supported_protocol_versions": list(SUPPORTED_PROTOCOL_VERSIONS),
                "models_dir": str(self.models_dir),
                "output_dir": str(self.output_dir),
                "allowed_root": str(self.allowed_root),
                "loaded_modalities": self.registry.loaded_modalities(),
                "tool_count": len(self._tools),
            }
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": strict_json_dumps(doc),
                    }
                ]
            }
        raise InvalidParamsError(f"Unknown resource URI: {uri!r}")

    # ------------------------------------------------------------------
    # JSON-RPC 2.0 dispatch
    # ------------------------------------------------------------------

    def _error_response(
        self,
        req_id: Any,
        code: int,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        err: dict[str, Any] = {"code": int(code), "message": str(message)}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def _success_response(self, req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        """Dispatch a single decoded JSON-RPC 2.0 message and return a response dict (or None for notifications)."""
        if not isinstance(msg, dict):
            return self._error_response(None, ERR_INVALID_REQUEST, "JSON-RPC message must be a JSON object")

        has_id = "id" in msg
        req_id = msg.get("id")
        if has_id and req_id is not None and not isinstance(req_id, (str, int)):
            return self._error_response(None, ERR_INVALID_REQUEST, "JSON-RPC 'id' must be a string, integer, or null")
        if has_id and isinstance(req_id, bool):
            return self._error_response(None, ERR_INVALID_REQUEST, "JSON-RPC 'id' must not be boolean")

        if msg.get("jsonrpc") != "2.0":
            return self._error_response(req_id if has_id else None, ERR_INVALID_REQUEST, "Field 'jsonrpc' must be '2.0'")

        method = msg.get("method")
        if not isinstance(method, str) or not method:
            return self._error_response(req_id if has_id else None, ERR_INVALID_REQUEST, "Field 'method' must be a non-empty string")

        params = msg.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            if not has_id:
                return None
            return self._error_response(req_id, ERR_INVALID_PARAMS, "Field 'params' must be a JSON object")

        # Notifications do not receive a response
        if method in ("notifications/initialized", "initialized"):
            self.initialized = True
            return self._success_response(req_id, {}) if has_id else None
        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                req_ver = params.get("protocolVersion")
                if req_ver is not None and not isinstance(req_ver, str):
                    raise InvalidParamsError("Field 'protocolVersion' must be a string")
                if req_ver in SUPPORTED_PROTOCOL_VERSIONS:
                    negotiated = req_ver
                else:
                    negotiated = DEFAULT_PROTOCOL_VERSION
                self.protocol_version = negotiated
                self.initialized = True
                result = {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": _shobdo_version(),
                    },
                    "instructions": (
                        "Local offline Shobdo Bangla AI MCP server exposing deterministic phonology, "
                        "normalizer, Sense (10 modes), Voice TTS, Ear ASR, Read OCR, registry info, and doctor."
                    ),
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self._tools}
            elif method == "tools/call":
                tool_name = params.get("name")
                if not isinstance(tool_name, str) or not tool_name:
                    raise InvalidParamsError("Parameter 'name' must be a non-empty string")
                tool_fn = self._tool_map.get(tool_name)
                if tool_fn is None:
                    raise InvalidParamsError(f"Unknown tool: {tool_name!r}")
                tool_args = params.get("arguments", {})
                if tool_args is None:
                    tool_args = {}
                if not isinstance(tool_args, dict):
                    raise InvalidParamsError("Parameter 'arguments' must be a JSON object")
                try:
                    payload = tool_fn(tool_args)
                    encoded = strict_json_dumps(payload)
                    result = {
                        "content": [{"type": "text", "text": encoded}],
                        "structuredContent": payload,
                        "isError": False,
                    }
                except MCPError:
                    raise
                except EngineUnavailableError as exc:
                    err_payload = {"error": str(exc), "code": "engine_unavailable", "tool": tool_name}
                    result = {
                        "content": [{"type": "text", "text": strict_json_dumps(err_payload)}],
                        "structuredContent": err_payload,
                        "isError": True,
                    }
                except Exception as exc:
                    err_payload = {
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                        "tool": tool_name,
                    }
                    result = {
                        "content": [{"type": "text", "text": strict_json_dumps(err_payload)}],
                        "structuredContent": err_payload,
                        "isError": True,
                    }
            elif method == "resources/list":
                result = {"resources": list(_RESOURCE_URIS)}
            elif method == "resources/read":
                uri = _parse_str("uri", params.get("uri"))
                result = self._read_resource(uri)
            else:
                if not has_id:
                    return None
                return self._error_response(req_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method!r}")

            return self._success_response(req_id, result) if has_id else None
        except MCPError as exc:
            if not has_id:
                return None
            return self._error_response(req_id, exc.code, exc.message, data=exc.data)
        except Exception as exc:
            if not has_id:
                return None
            return self._error_response(req_id, ERR_INTERNAL, f"Internal server error: {exc}")

    def handle_line(self, raw_line: str) -> str | None:
        """Parse one JSON-RPC line and return serialized JSON response line (or None)."""
        if not raw_line or not raw_line.strip():
            return None
        if len(raw_line.encode("utf-8")) > MAX_RPC_LINE_BYTES:
            resp = self._error_response(
                None,
                ERR_INVALID_REQUEST,
                f"JSON-RPC message exceeds {MAX_RPC_LINE_BYTES} byte limit",
            )
            return strict_json_dumps(resp)
        try:
            msg = strict_json_loads(raw_line)
        except (ValueError, json.JSONDecodeError) as exc:
            resp = self._error_response(None, ERR_PARSE, f"Parse error: {exc}")
            return strict_json_dumps(resp)

        resp = self.handle_message(msg)
        if resp is None:
            return None
        return strict_json_dumps(resp)

    def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> int:
        """Run the blocking stdio JSON-RPC 2.0 loop until EOF."""
        in_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout
        try:
            for line in in_stream:
                out = self.handle_line(line)
                if out is not None:
                    out_stream.write(out + "\n")
                    out_stream.flush()
        except (KeyboardInterrupt, BrokenPipeError):
            pass
        return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python3 -m shobdo.mcp_server",
        description="Zero-dependency local offline Shobdo Bangla AI MCP JSON-RPC 2.0 stdio server.",
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directory containing local Shobdo ONNX shards and metadata (default: auto-discover web/models).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/shobdo-mcp-out"),
        help="Sandboxed directory where shobdo_speak_wav writes synthesized WAV files.",
    )
    p.add_argument(
        "--allowed-root",
        type=Path,
        default=Path("."),
        help="Sandboxed root directory for shobdo_transcribe_wav and shobdo_read_image input files.",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=1,
        help="CPU intra-op threads per ONNX Runtime session (default: 1).",
    )
    p.add_argument(
        "--no-autoload",
        action="store_true",
        help="Disable lazy ONNX model loading (serve zero-dep phonology/normalize/models_info/doctor only).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python3 -m shobdo.mcp_server`."""
    args = _build_parser().parse_args(argv)
    server = ShobdoMCPServer(
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        allowed_root=args.allowed_root,
        threads=args.threads,
        auto_load=not args.no_autoload,
    )
    return server.serve_stdio()


__all__ = [
    "ALLOWED_AUDIO_EXTENSIONS",
    "ALLOWED_IMAGE_EXTENSIONS",
    "DEFAULT_PROTOCOL_VERSION",
    "ERR_INTERNAL",
    "ERR_INVALID_PARAMS",
    "ERR_INVALID_REQUEST",
    "ERR_METHOD_NOT_FOUND",
    "ERR_PARSE",
    "EngineRegistry",
    "EngineUnavailableError",
    "InvalidParamsError",
    "MCPError",
    "SENSE_MODES",
    "SERVER_NAME",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "SandboxViolationError",
    "ShobdoMCPServer",
    "build_tool_definitions",
    "main",
    "resolve_sandbox_input_path",
    "resolve_sandbox_output_path",
    "strict_json_dumps",
    "strict_json_loads",
    "validate_raw_path",
]

if __name__ == "__main__":
    raise SystemExit(main())
