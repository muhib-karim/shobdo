"""Zero-dependency local offline Bangla AI MCP Server (JSON-RPC 2.0 over stdio)."""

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
ERR_PARSE, ERR_INVALID_REQUEST, ERR_METHOD_NOT_FOUND, ERR_INVALID_PARAMS, ERR_INTERNAL = -32700, -32600, -32601, -32602, -32603
MAX_RPC_LINE_BYTES, MAX_PATH_LENGTH = 10 * 1024 * 1024, 4096
MAX_AUDIO_FILE_BYTES, MAX_IMAGE_FILE_BYTES = 25 * 1024 * 1024, 10 * 1024 * 1024
ALLOWED_AUDIO_EXTENSIONS: tuple[str, ...] = (".wav",)
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

SENSE_MODES: tuple[str, ...] = ("<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>")
SENSE_MODE_DESCRIPTIONS: dict[str, str] = {
    "<bn>": "Banglish (romanized Latin) to standard Bengali script transliteration",
    "<mix>": "Code-mixed Bangla-English preservation with natural Bengali orthography",
    "<dialect>": "Regional Bengali dialect (Sylheti, Chittagonian, Noakhali, Barishal, Mymensingh) to standard Bangla",
    "<fix>": "Noisy ASR/OCR/typing error correction in Bengali", "<roman>": "Bengali script to Latin romanization",
    "<norm>": "Spoken-form Bengali text normalization (numbers, dates, currency, units)",
    "<g2p>": "Neural grapheme-to-phoneme pronunciation disambiguation", "<en>": "Bengali-to-English concise translation",
    "<register>": "Register transfer between formal (Shadhu/formal) and colloquial (Cholit) Bangla",
    "<punct>": "Punctuation and sentence boundary restoration for unpunctuated Bengali text",
}
DEFAULT_SENSE_ACT_EXIT_LOOP: dict[str, int] = {"<g2p>": 2, "<roman>": 2, "<norm>": 3, "<fix>": 3, "<register>": 3, "<en>": 3, "<dialect>": 4, "<bn>": 4, "<mix>": 4, "<punct>": 4}
_NUKTA_PAIRS: tuple[tuple[str, str], ...] = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"))
_INVISIBLE_CONTROL_RE = re.compile(r"[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'.-]*")
_ROMANIZATION_STAGES = frozenset({"latin", "latin_acronym", "latin_bn_suffix", "alphanumeric"})
_ASPIRATABLE_STOPS = frozenset({"k", "g", "c", "j", "w", "q", "R", "t", "d", "p", "b"})
_SYMBOL_TO_IPA: dict[str, str] = {
    "O": "\u0254", "o": "o", "a": "a", "i": "i", "u": "u", "e": "e", "E": "\u00e6", "oi": "oi\u032f", "ou": "ou\u032f",
    "O~": "\u0254\u0303", "o~": "o\u0303", "a~": "a\u0303", "i~": "i\u0303", "u~": "u\u0303", "e~": "e\u0303", "E~": "\u00e6\u0303",
    "oi~": "oi\u0303\u032f", "ou~": "ou\u0303\u032f",
    "k": "k", "g": "\u0261", "N": "\u014b", "c": "t\u0283", "j": "d\u0292", "w": "\u0288", "q": "\u0256", "R": "\u027d",
    "t": "t\u032a", "d": "d\u032a", "n": "n", "p": "p", "b": "b", "m": "m", "y": "j", "r": "r", "l": "l", "S": "\u0283",
    "s": "s", "h": "\u0266",
    "I": "\u026a", "U": "\u028a", "@": "\u0259", "3": "\u025c", "V": "\u028c", "A": "\u0251", "ai": "a\u026a", "au": "a\u028a",
    "ei": "e\u026a", "f": "f", "v": "v", "T": "\u03b8", "D": "\u00f0", "z": "z", "Z": "\u0292", "r\\": "\u0279", "W": "w", "L": "\u026b",
    "<sp>": " ", "<br>": " | ", ",": ",", "?": "?", "!": "!", "|": ".", "||": "\u2016", "<unk>": "?",
}
_RESOURCE_URIS: tuple[dict[str, str], ...] = (
    {"uri": "shobdo://registry/v2", "name": "Shobdo Model Registry v2", "mimeType": "application/json",
     "description": "Shipped Shobdo v1.0/v2.0 ONNX model catalog with byte caps and SHA-256 digests."},
    {"uri": "shobdo://phonology/rules-v2", "name": "Shobdo Phonology v2 Rule Tables", "mimeType": "application/json",
     "description": "Deterministic Bengali G2P v2 phonology tables (tatsama prefixes, compounds, homographs)."},
    {"uri": "shobdo://sense/modes", "name": "Shobdo Sense 10-Mode Catalog", "mimeType": "application/json",
     "description": "All 10 Sense seq2seq modes with EXP-INTERP-002 ACT early-exit loop depths."},
    {"uri": "shobdo://server/status", "name": "Shobdo MCP Server Status", "mimeType": "application/json",
     "description": "Current offline MCP server configuration, sandbox boundaries, and loaded engines."},
)


class MCPError(Exception):
    def __init__(self, code: int, message: str, data: dict[str, Any] | None = None):
        super().__init__(message)
        self.code, self.message, self.data = int(code), str(message), data


class InvalidParamsError(MCPError):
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
        return "2.0.0"


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def strict_json_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_non_finite)


def strict_json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _parse_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise InvalidParamsError(f"Parameter '{name}' must be a boolean")
    return value


def _parse_str(name: str, value: Any, *, allow_empty: bool = False, choices: tuple[str, ...] | None = None) -> str:
    if not isinstance(value, str):
        raise InvalidParamsError(f"Parameter '{name}' must be a string")
    if not allow_empty and not value.strip():
        raise InvalidParamsError(f"Parameter '{name}' must be a non-empty string")
    if choices is not None and value not in choices:
        raise InvalidParamsError(f"Parameter '{name}' must be one of {list(choices)}, got {value!r}")
    return value


def _parse_int(name: str, value: Any, *, min_value: int | None = None, max_value: int | None = None, choices: tuple[int, ...] | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidParamsError(f"Parameter '{name}' must be an integer")
    if min_value is not None and value < min_value:
        raise InvalidParamsError(f"Parameter '{name}' must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise InvalidParamsError(f"Parameter '{name}' must be <= {max_value}, got {value}")
    if choices is not None and value not in choices:
        raise InvalidParamsError(f"Parameter '{name}' must be one of {list(choices)}, got {value!r}")
    return value


def _parse_finite_float(name: str, value: Any, *, min_value: float | None = None, max_value: float | None = None, strict_gt: float | None = None) -> float:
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
    if any(seg == ".." for seg in re.split(r"[/\\]+", cleaned) if seg):
        raise SandboxViolationError(f"Path traversal ('..') forbidden in parameter '{field}'")
    return cleaned


def _check_sandbox_containment(candidate: Path, root_real: Path, *, field: str, forbid_final_symlink: bool) -> Path:
    if forbid_final_symlink and candidate.is_symlink():
        raise SandboxViolationError(f"Symlink target forbidden in output sandbox for parameter '{field}'")
    cur, visited = candidate, set()
    while str(cur) not in visited:
        visited.add(str(cur))
        if cur.is_symlink() and not Path(os.path.realpath(str(cur))).is_relative_to(root_real):
            raise SandboxViolationError(f"Symlink escape outside sandbox rejected for parameter '{field}'")
        if cur == root_real or cur.parent == cur:
            break
        cur = cur.parent
    cand_real = Path(os.path.realpath(str(candidate)))
    if not cand_real.is_relative_to(root_real):
        raise SandboxViolationError(f"Resolved path for '{field}' escapes sandbox root '{root_real}'")
    if cand_real == root_real:
        raise SandboxViolationError(f"Parameter '{field}' must point to a file inside sandbox, not the root directory")
    return cand_real


def resolve_sandbox_input_path(
    raw: Any, allowed_root: Path, *, field: str = "path",
    allowed_extensions: tuple[str, ...] | None = None, max_bytes: int | None = None, extra_roots: tuple[Path, ...] = (),
) -> Path:
    cleaned = validate_raw_path(raw, field=field)
    roots = list(dict.fromkeys(Path(os.path.realpath(str(r.expanduser()))) for r in (allowed_root, *extra_roots)))
    p, last_err, cand_real = Path(cleaned), None, None
    for root_real in roots:
        try:
            checked = _check_sandbox_containment(p if p.is_absolute() else (root_real / p), root_real, field=field, forbid_final_symlink=False)
            if checked.is_file():
                cand_real = checked
                break
            cand_real = cand_real or checked
        except SandboxViolationError as exc:
            last_err = exc
    if cand_real is None:
        raise (last_err or SandboxViolationError(f"Path '{field}' escapes sandbox"))
    if not cand_real.is_file():
        raise InvalidParamsError(f"Input file not found inside sandbox for '{field}': {cleaned}")
    if allowed_extensions is not None and cand_real.suffix.lower() not in allowed_extensions:
        raise InvalidParamsError(f"Unsupported file extension {cand_real.suffix.lower()!r} for '{field}'; allowed: {list(allowed_extensions)}")
    if max_bytes is not None and cand_real.stat().st_size > max_bytes:
        raise InvalidParamsError(f"File for '{field}' exceeds safety limit ({cand_real.stat().st_size:,} > {max_bytes:,} bytes)")
    return cand_real


def resolve_sandbox_output_path(
    raw: Any, output_dir: Path, *, field: str = "output_path",
    default_prefix: str = "shobdo_voice", required_suffix: str = ".wav", counter: int = 0,
) -> Path:
    out_root = Path(os.path.realpath(str(output_dir.expanduser())))
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        candidate = out_root / f"{default_prefix}_{int(time.time() * 1000)}_{os.getpid()}_{counter}{required_suffix}"
    else:
        p = Path(validate_raw_path(raw, field=field))
        candidate = p if p.is_absolute() else (out_root / p)
        if required_suffix:
            if not candidate.suffix:
                candidate = candidate.with_suffix(required_suffix)
            elif candidate.suffix.lower() != required_suffix.lower():
                raise InvalidParamsError(f"Parameter '{field}' must use '{required_suffix}' extension, got {candidate.suffix!r}")
    return _check_sandbox_containment(candidate, out_root, field=field, forbid_final_symlink=True)


def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD or (p.name == name and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY))
        for p in sig.parameters.values()
    )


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
    info: dict[str, Any] = {"bytes": int(size), "sample_rate": 0, "channels": 0, "duration_s": 0.0}
    if size < 44:
        return info
    try:
        with wave.open(str(path), "rb") as wf:
            sr, ch, frames = int(wf.getframerate()), int(wf.getnchannels()), int(wf.getnframes())
            info.update({"sample_rate": sr, "channels": ch, "duration_s": round(frames / float(sr), 4) if sr > 0 else 0.0})
    except (wave.Error, OSError):
        pass
    return info


def _symbols_to_ipa(symbols: list[str] | tuple[str, ...]) -> tuple[list[str], str]:
    tokens: list[str] = []
    prev_raw: str | None = None
    for sym in symbols:
        if sym in ("<pad>", "<bos>", "<eos>"):
            prev_raw = None
            continue
        if sym == "h" and prev_raw in _ASPIRATABLE_STOPS and tokens:
            tokens[-1] += "\u02b0"
            prev_raw = None
            continue
        tokens.append(_SYMBOL_TO_IPA.get(sym, sym))
        prev_raw = sym
    joined = " ".join("".join(tokens).strip().split())
    return tokens, f"/{joined}/"


def _stage1_nfc_nukta(text: str) -> str:
    s = unicodedata.normalize("NFC", _INVISIBLE_CONTROL_RE.sub("", text))
    for src, dst in _NUKTA_PAIRS:
        s = s.replace(src, dst)
    return s


def _audit_script(text: str) -> dict[str, Any]:
    bangla = latin = bn_digits = ascii_digits = ws = punct = other = 0
    for ch in text:
        cp = ord(ch)
        if 0x09E6 <= cp <= 0x09EF: bn_digits += 1; bangla += 1
        elif 0x0980 <= cp <= 0x09FF: bangla += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"): latin += 1
        elif "0" <= ch <= "9": ascii_digits += 1
        elif ch.isspace(): ws += 1
        elif unicodedata.category(ch).startswith("P"): punct += 1
        else: other += 1
    bn_alpha = bangla - bn_digits
    alpha_tot = max(1, bn_alpha + latin)
    has_a = (bn_alpha + latin) > 0
    dom = "empty" if not text else ("mixed" if bn_alpha and latin else ("bangla" if (bn_alpha or bn_digits) else ("latin" if latin else "other")))
    from shobdo_read.vocab import is_valid_bengali_nfc
    return {
        "total_chars": len(text), "bangla_chars": bangla, "latin_chars": latin,
        "bengali_digits": bn_digits, "ascii_digits": ascii_digits,
        "whitespace_chars": ws, "punctuation_chars": punct, "other_chars": other,
        "bangla_ratio": round(bn_alpha / float(alpha_tot), 4) if has_a else 0.0,
        "latin_ratio": round(latin / float(alpha_tot), 4) if has_a else 0.0,
        "dominant_script": dom, "is_nfc": unicodedata.is_normalized("NFC", text),
        "is_valid_bengali_nfc": bool(is_valid_bengali_nfc(text)) if text.strip() else False,
        "decomposed_nukta_count": sum(text.count(src) for src, _ in _NUKTA_PAIRS),
        "invisible_control_count": len(_INVISIBLE_CONTROL_RE.findall(text)),
        "has_zwj": "\u200d" in text, "has_zwnj": "\u200c" in text,
    }


def _resolve_default_models_dir(models_dir: Path | str | None = None) -> Path:
    if models_dir is not None:
        return Path(models_dir).expanduser().resolve()
    for cand in (Path.cwd() / "web" / "models", Path(__file__).resolve().parents[1] / "web" / "models"):
        if cand.is_dir():
            return cand.resolve()
    return (Path.home() / ".cache" / "shobdo" / "models").resolve()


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
    vibe: Any = None
    rank: Any = None
    guard: Any = None
    _load_errors: dict[str, str] = field(default_factory=dict)

    def loaded_modalities(self) -> list[str]:
        return [n for n in ("voice", "sense", "ear", "read", "clear", "echo", "bridge", "vibe", "rank") if getattr(self, n) is not None]

    def _effective_models_dir(self) -> Path:
        return _resolve_default_models_dir(self.models_dir)

    def _load_or_raise(self, attr: str, label: str, loader: Callable[[Path], Any]) -> Any:
        existing = getattr(self, attr)
        if existing is not None:
            return existing
        if not self.auto_load:
            raise EngineUnavailableError(f"{label} engine is not loaded (auto_load=False)")
        mdir = self._effective_models_dir()
        try:
            eng = loader(mdir)
            setattr(self, attr, eng)
            return eng
        except EngineUnavailableError:
            raise
        except Exception as exc:
            self._load_errors[attr] = str(exc)
            raise EngineUnavailableError(f"Failed to load {label} from {mdir}: {exc}") from exc

    def get_voice(self) -> Any:
        def _load(mdir: Path) -> Any:
            cands = [mdir / f for f in ("shobdo-voice-v2-lite-int8.onnx", "shobdo-voice-v2-pro-int8.onnx", "shobdo-voice-v0.1.onnx", "shobdo-voice-lite-v0.1.onnx")] + sorted(mdir.glob("shobdo-voice*.onnx"))
            vp = next((p for p in cands if p.is_file() and p.with_suffix(".json").is_file()), None)
            if vp is None:
                raise EngineUnavailableError(f"No Voice ONNX model + JSON sidecar found in {mdir}")
            from shobdo import VoiceONNX
            return VoiceONNX(vp, threads=self.threads)
        return self._load_or_raise("voice", "VoiceONNX", _load)

    def get_sense(self) -> Any:
        def _load(mdir: Path) -> Any:
            if not (mdir / "shobdo-sense-meta.json").is_file() or not (mdir / "shobdo-sense-tokenizer.json").is_file():
                raise EngineUnavailableError(f"Sense metadata/tokenizer missing in {mdir}")
            from shobdo import SenseONNX
            return SenseONNX(mdir, threads=self.threads)
        return self._load_or_raise("sense", "SenseONNX", _load)

    def get_ear(self) -> Any:
        def _load(mdir: Path) -> Any:
            ep = next((p for p in [mdir / "shobdo-ear-fc22-int8.onnx", *sorted(mdir.glob("shobdo-ear*.onnx"))] if p.is_file()), None)
            if ep is None:
                raise EngineUnavailableError(f"No Ear ONNX model found in {mdir}")
            from shobdo import EarONNX
            return EarONNX(ep, threads=self.threads)
        return self._load_or_raise("ear", "EarONNX", _load)

    def get_read(self) -> Any:
        def _load(mdir: Path) -> Any:
            mp = mdir / "shobdo-read-meta.json"
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
            if not (mdir / str(meta.get("det_file", "shobdo-read-det-int8.onnx"))).is_file() or not (mdir / str(meta.get("rec_file", "shobdo-read-rec-int8.onnx"))).is_file():
                raise EngineUnavailableError(f"Read OCR detector/recognizer ONNX files missing in {mdir}")
            from shobdo import ReadONNX
            return ReadONNX(mdir, threads=self.threads)
        return self._load_or_raise("read", "ReadONNX", _load)

    def get_clear(self) -> Any:
        return self._load_or_raise("clear", "Clear speech enhancer", lambda m: __import__("shobdo.clear", fromlist=["ClearONNX"]).ClearONNX(model_path=m, threads=self.threads))

    def get_echo(self) -> Any:
        return self._load_or_raise("echo", "Echo speaker", lambda m: __import__("shobdo.echo", fromlist=["EchoONNX"]).EchoONNX(model_path=m, threads=self.threads))

    def get_bridge(self) -> Any:
        return self._load_or_raise("bridge", "Bridge tri-modal", lambda m: __import__("shobdo.bridge", fromlist=["BridgeONNX"]).BridgeONNX(models_dir=m, threads=self.threads))

    def get_vibe(self) -> Any:
        return self._load_or_raise("vibe", "Vibe affect analyzer", lambda m: __import__("shobdo_vibe", fromlist=["VibeONNX"]).VibeONNX(m, threads=self.threads))

    def get_rank(self) -> Any:
        return self._load_or_raise("rank", "Rank cross-encoder reranker", lambda m: __import__("shobdo_rank", fromlist=["RankONNX"]).RankONNX(m, threads=self.threads))

    def get_guard(self) -> Any:
        return self._load_or_raise("guard", "Guard safety firewall", lambda m: __import__("shobdo_guard", fromlist=["GuardONNX"]).GuardONNX(models_dir=m, threads=self.threads))


def build_tool_definitions() -> list[dict[str, Any]]:
    """Return the 20 strictly-typed MCP JSON Schema tool definitions."""
    _P = lambda t, desc=None, **kw: {"type": t, **({"description": desc} if desc else {}), **kw}
    specs: tuple[tuple[str, str, list[str], dict[str, Any]], ...] = (
        ("shobdo_phonemize", "Deterministic Bengali G2P (Phonology v2) to IPA, phoneme symbols, weights, and token IDs.", ["text"], {
            "text": _P("string", "Bangla text to phonemize.", minLength=1),
            "rules": _P("string", enum=["v2", "v1"], default="v2"), "schema": _P("integer", enum=[1, 2], default=2),
            "mode": _P("string", enum=["phonological", "naive"], default="phonological"),
            "normalize": _P("boolean", default=True), "include_trace": _P("boolean", default=False),
        }),
        ("shobdo_normalize", "Bangla NFC + nukta canonicalization, script/Latin audits, and 10-stage text normalization.", ["text"], {
            "text": _P("string"), "expand_latin": _P("boolean", default=True),
            "year_century_style": _P("boolean", default=True), "preserve_sentence_punct": _P("boolean", default=True),
            "include_trace": _P("boolean", default=True),
        }),
        ("shobdo_sense", "Run local offline SenseONNX seq2seq in all 10 Bangla modes with ACT early-exit loop telemetry.", ["text"], {
            "text": _P("string", minLength=1), "mode": _P("string", enum=list(SENSE_MODES), default="<bn>"),
            "max_new_tokens": _P("integer", minimum=1, maximum=512, default=128), "beam_size": _P("integer", minimum=1, maximum=16, default=1),
            "mix_bias": _P("number", default=1.5), "length_penalty": _P("number", exclusiveMinimum=0.0, default=1.0),
            "act_early_exit": _P("boolean"), "exit_loop": _P("integer", minimum=1, maximum=8),
        }),
        ("shobdo_speak_wav", "Synthesize 24 kHz mono PCM16 Bangla WAV audio via VoiceONNX into --output-dir sandbox.", ["text"], {
            "text": _P("string", minLength=1), "output_path": _P("string"), "voice": _P("string", default="female"),
            "speed": _P("number", minimum=0.25, maximum=4.0, default=1.0),
            "pitch_shift": _P("number", minimum=-12.0, maximum=12.0, default=0.0),
            "pitch_range": _P("number", minimum=0.25, maximum=3.0, default=1.0), "ssml": _P("boolean"),
        }),
        ("shobdo_transcribe_wav", "Transcribe sandboxed WAV audio via EarONNX with KN3-LM v2 / bigram N-best rescoring.", ["audio_path"], {
            "audio_path": _P("string", minLength=1), "beam_size": _P("integer", minimum=1, maximum=64, default=8),
            "nbest_lm": _P("boolean"), "lm_path": _P("string"), "lm_weight": _P("number"), "word_bonus": _P("number"),
            "sample_rate": _P("integer", minimum=8000, maximum=96000, default=16000),
        }),
        ("shobdo_read_image", "Run offline ReadONNX Bangla OCR on a sandboxed image inside --allowed-root.", ["image_path"], {
            "image_path": _P("string", minLength=1),
            "conf_threshold": _P("number", minimum=0.0, maximum=1.0, default=0.92), "use_sense_fix": _P("boolean", default=False),
        }),
        ("shobdo_models_info", "Inspect registry.v2.json catalog, local shards, byte-cap compliance, and SHA-256 status.", [], {
            "verify_sha256": _P("boolean", default=True), "family": _P("string", enum=["voice", "sense", "ear", "read"]),
        }),
        ("shobdo_doctor", "Run environment, SHA-256 integrity, ONNX op-anatomy, and deterministic sanity probes.", [], {
            "verify_sha256": _P("boolean", default=True), "check_onnx_ops": _P("boolean", default=True),
        }),
        ("shobdo_enhance_wav", "Denoise a sandboxed 16 kHz WAV file via Shobdo Clear v1.0.", ["audio_path"], {
            "audio_path": _P("string", minLength=1), "output_path": _P("string", minLength=1),
            "sample_rate": _P("integer", minimum=8000, maximum=96000, default=16000),
        }),
        ("shobdo_diarize_wav", "Segment a sandboxed WAV file into speaker turns via Shobdo Echo v1.0.", ["audio_path"], {
            "audio_path": _P("string", minLength=1), "dim": _P("integer", enum=[64, 128, 192], default=192),
            "max_speakers": _P("integer", minimum=1, maximum=12, default=6), "transcribe": _P("boolean", default=False),
        }),
        ("shobdo_verify_speaker", "Compare two sandboxed WAV files via Shobdo Echo v1.0 speaker verification.", ["audio_a_path", "audio_b_path"], {
            "audio_a_path": _P("string", minLength=1), "audio_b_path": _P("string", minLength=1),
            "dim": _P("integer", enum=[64, 128, 192], default=192), "threshold": _P("number", minimum=-1.0, maximum=1.0),
        }),
        ("shobdo_bridge_embed", "Encode text, sandboxed WAV audio, or sandboxed image into Shobdo Bridge v1.0 Platonic space.", ["modality"], {
            "modality": _P("string", enum=["text", "audio", "image"]), "text": _P("string", minLength=1),
            "audio_path": _P("string", minLength=1), "image_path": _P("string", minLength=1),
            "dim": _P("integer", enum=[64, 128, 256, 384], default=384), "binary": _P("boolean", default=False),
        }),
        ("shobdo_bridge_search", "Cross-modal retrieval against text candidates using Shobdo Bridge v1.0.", ["query_modality", "candidates"], {
            "query_modality": _P("string", enum=["text", "audio", "image"]),
            "query_text": _P("string", minLength=1), "query_audio_path": _P("string", minLength=1), "query_image_path": _P("string", minLength=1),
            "candidates": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "top_k": _P("integer", minimum=1, maximum=50, default=5), "dim": _P("integer", enum=[64, 128, 256, 384], default=384),
        }),
        ("shobdo_vibe_analyze", "Analyze sentiment, emotion, register, and urgency for Bangla/Banglish/English text via Shobdo Vibe v1.0.", ["text"], {
            "text": _P("string", "Input text to analyze.", minLength=1),
        }),
        ("shobdo_rank_rerank", "Rerank candidate documents for a query using Shobdo Rank v1.0 cross-encoder.", ["query", "docs"], {
            "query": _P("string", "Search query.", minLength=1),
            "docs": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "top_k": _P("integer", minimum=1, maximum=100, default=10),
        }),
        ("shobdo_call_center_audit", "Run Clear -> Echo -> Ear -> Vibe -> Guard call-center audit on a sandboxed WAV file.", ["audio_path"], {
            "audio_path": _P("string", "Sandboxed 16 kHz WAV audio path inside --allowed-root.", minLength=1),
            "max_speakers": _P("integer", minimum=1, maximum=12, default=6),
        }),
        ("shobdo_v3_dictate", "Transcribe a sandboxed WAV file via Shobdo v3 OfflineDictationPipeline or CascadeRouter (supports dry_run).", [], {
            "audio_path": _P("string", "Sandboxed WAV audio path inside --allowed-root (optional when dry_run=true).", minLength=1),
            "tier": _P("string", enum=["mobile-q4_k", "mobile-q5_0", "flagship-q4_k", "flagship-q5_0", "ct2-int8", "flagship-ct2-int8", "w2vbert-onnx"], default="mobile-q5_0"),
            "backend": _P("string", enum=["auto", "whisper-cli", "faster-whisper", "onnx-ctc"], default="auto"),
            "cascade": _P("boolean", default=False),
            "threshold": _P("number", minimum=0.0, maximum=1.0, default=0.72),
            "spoken_punctuation": _P("boolean", default=True),
            "dedup": _P("boolean", default=True),
            "dry_run": _P("boolean", default=False),
        }),
        ("shobdo_v3_ground_medicine", "Fuzzy-ground a medicine brand/strength query against the Bangladesh DGDA/MedEx catalog via Shobdo v3.", ["name"], {
            "name": _P("string", "Medicine brand or strength query.", minLength=1),
        }),
        ("shobdo_v3_explain_prescription", "Ground prescription medicines against DGDA catalog and generate spoken Bangladeshi Bangla guidance via Shobdo v3.", ["medicines"], {
            "doc_type": _P("string", default="prescription"),
            "medicines": {"type": "array", "items": {"type": "object"}, "minItems": 1},
        }),
        ("shobdo_v3_error_anatomy", "Analyze Bangla ASR WER/CER, Unicode noise delta, and linguistic diagnostics via Shobdo v3.", [], {
            "pairs": {"type": "array", "items": {"type": "object", "required": ["ref", "hyp"], "properties": {"ref": _P("string"), "hyp": _P("string")}, "additionalProperties": False}, "minItems": 1},
            "ref": _P("string", "Reference transcript for single-pair analysis."),
            "hyp": _P("string", "Hypothesis transcript for single-pair analysis."),
            "split_name": _P("string", default="custom"),
        }),
    )
    return [
        {"name": n, "description": desc, "inputSchema": {"type": "object", "additionalProperties": False, **({"required": req} if req else {}), "properties": props}}
        for n, desc, req, props in specs
    ]


class ShobdoMCPServer:
    """Pure-Python stdlib MCP JSON-RPC 2.0 server for offline Shobdo Bangla AI."""

    def __init__(
        self, *, models_dir: Path | str | None = None, output_dir: Path | str = "/tmp/shobdo-mcp-out",
        allowed_root: Path | str = ".", registry: EngineRegistry | None = None, threads: int = 1, auto_load: bool = True,
    ) -> None:
        self.models_dir = _resolve_default_models_dir(models_dir)
        self.output_dir = Path(os.path.realpath(str(Path(output_dir).expanduser())))
        self.allowed_root = Path(os.path.realpath(str(Path(allowed_root).expanduser())))
        if registry is not None:
            self.registry = registry
            if self.registry.models_dir is None:
                self.registry.models_dir = self.models_dir
        else:
            self.registry = EngineRegistry(models_dir=self.models_dir, threads=max(1, int(threads)), auto_load=bool(auto_load))
        self.initialized, self.protocol_version, self._output_counter = False, DEFAULT_PROTOCOL_VERSION, 0
        self._tools = build_tool_definitions()
        self._tool_props = {t["name"]: set(t["inputSchema"]["properties"]) for t in self._tools}
        self._tool_map: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "shobdo_phonemize": self._tool_phonemize, "shobdo_normalize": self._tool_normalize,
            "shobdo_sense": self._tool_sense, "shobdo_speak_wav": self._tool_speak_wav,
            "shobdo_transcribe_wav": self._tool_transcribe_wav, "shobdo_read_image": self._tool_read_image,
            "shobdo_models_info": self._tool_models_info, "shobdo_doctor": self._tool_doctor,
            "shobdo_enhance_wav": self._tool_enhance_wav, "shobdo_diarize_wav": self._tool_diarize_wav,
            "shobdo_verify_speaker": self._tool_verify_speaker, "shobdo_bridge_embed": self._tool_bridge_embed,
            "shobdo_bridge_search": self._tool_bridge_search,
            "shobdo_vibe_analyze": self._tool_vibe_analyze, "shobdo_rank_rerank": self._tool_rank_rerank,
            "shobdo_call_center_audit": self._tool_call_center_audit,
            "shobdo_v3_dictate": self._tool_v3_dictate,
            "shobdo_v3_ground_medicine": self._tool_v3_ground_medicine,
            "shobdo_v3_explain_prescription": self._tool_v3_explain_prescription,
            "shobdo_v3_error_anatomy": self._tool_v3_error_anatomy,
        }

    def _in_wav(self, args: dict[str, Any], field: str = "audio_path") -> Path:
        return resolve_sandbox_input_path(args.get(field), self.allowed_root, field=field, allowed_extensions=ALLOWED_AUDIO_EXTENSIONS, max_bytes=MAX_AUDIO_FILE_BYTES)

    def _out_wav(self, raw: Any, prefix: str) -> Path:
        self._output_counter += 1
        return resolve_sandbox_output_path(raw, self.output_dir, field="output_path", default_prefix=prefix, required_suffix=".wav", counter=self._output_counter)

    def _tool_phonemize(self, args: dict[str, Any]) -> dict[str, Any]:
        text = _parse_str("text", args.get("text"))
        rules = _parse_str("rules", args.get("rules", "v2"), choices=("v1", "v2"))
        schema = _parse_int("schema", args.get("schema", 2), min_value=1, max_value=2)
        mode = _parse_str("mode", args.get("mode", "phonological"), choices=("phonological", "naive"))
        normalize = _parse_bool("normalize", args.get("normalize", True))
        include_trace = _parse_bool("include_trace", args.get("include_trace", False))
        from shobdo_voice.text import phonemize, trace_text
        try:
            ph = phonemize(text, mode=mode, rules=rules, schema=schema, normalize=normalize)
        except ValueError as exc:
            raise InvalidParamsError(f"Unable to phonemize input text: {exc}") from exc
        symbols = list(ph.symbols)
        ipa_tokens, ipa_str = _symbols_to_ipa(symbols)
        out: dict[str, Any] = {
            "text": text, "rules": rules, "schema": schema, "mode": mode, "normalized": normalize,
            "symbols": symbols, "phonemes": [s for s in symbols if s not in ("<pad>", "<bos>", "<eos>")],
            "ipa": ipa_str, "ipa_tokens": ipa_tokens, "token_ids": list(ph.ids),
            "weights": list(ph.weight), "unknown": list(ph.unknown), "token_count": len(ph.ids),
        }
        if include_trace:
            out["trace"] = trace_text(text, rules=rules, schema=schema, normalize=normalize)
        return out

    def _tool_normalize(self, args: dict[str, Any]) -> dict[str, Any]:
        text = _parse_str("text", args.get("text"), allow_empty=True)
        expand_latin = _parse_bool("expand_latin", args.get("expand_latin", True))
        opts_kw = {"expand_latin": expand_latin, "year_century_style": _parse_bool("year_century_style", args.get("year_century_style", True)), "preserve_sentence_punct": _parse_bool("preserve_sentence_punct", args.get("preserve_sentence_punct", True))}
        include_trace = _parse_bool("include_trace", args.get("include_trace", True))
        from shobdo_ear import route_to_sense_mode
        from shobdo_norm import NormOptions, normalize_text
        trace_events: list[dict[str, Any]] = []
        normalized = normalize_text(text, opts=NormOptions(**opts_kw), trace=trace_events)
        payload: dict[str, Any] = {
            "input_text": text, "nfc_nukta_text": _stage1_nfc_nukta(text), "normalized_text": normalized, "changed": normalized != text,
            "script_audit": {"input": _audit_script(text), "output": _audit_script(normalized)},
            "romanization_audit": {
                "expand_latin": expand_latin, "latin_tokens": _LATIN_WORD_RE.findall(text),
                "expanded_latin_events": [ev for ev in trace_events if ev.get("stage") in _ROMANIZATION_STAGES],
                "recommended_sense_mode": route_to_sense_mode(text) if text.strip() else "<bn>",
            },
        }
        return {**payload, "trace": trace_events} if include_trace else payload

    def _build_sense_telemetry(self, sense: Any, mode: str, output_text: str, raw_details: dict[str, Any] | None, elapsed_ms: float) -> dict[str, Any]:
        tel: dict[str, Any] = dict(raw_details) if isinstance(raw_details, dict) else (dict(last) if isinstance(last := getattr(sense, "last_telemetry", None), dict) else {})
        meta = getattr(sense, "meta", None)
        cfg = meta.get("config") if isinstance(meta, dict) else None
        enc_loops = max(1, int(tel.get("enc_loops", int(cfg.get("enc_loops", 4)) if isinstance(cfg, dict) else 4)))
        rec_loop = min(enc_loops, int(tel.get("recommended_exit_loop", DEFAULT_SENSE_ACT_EXIT_LOOP.get(mode, enc_loops))))
        act_exit = min(enc_loops, max(1, int(tel.get("act_exit_loop", enc_loops))))
        act_sliced = bool(tel.get("act_sliced_used", False))
        return {
            "mode": mode, "enc_loops": enc_loops, "recommended_exit_loop": rec_loop,
            "estimated_flops_saved_pct": float(tel.get("estimated_flops_saved_pct", round(max(0.0, (enc_loops - rec_loop) / float(enc_loops)) * 100.0, 1))),
            "act_exit_loop": act_exit, "act_sliced_used": act_sliced,
            "act_realized_flops_saved_pct": float(tel.get("act_realized_flops_saved_pct", round(max(0.0, (enc_loops - act_exit) / float(enc_loops)) * 100.0, 1) if act_sliced else 0.0)),
            "act_encoder_file": str(tel.get("act_encoder_file") or (meta or {}).get("encoder_file") or "shobdo-sense-encoder-int8.onnx"),
            "encode_ms": round(float(tel.get("encode_ms", 0.0)), 3), "decode_ms": round(float(tel.get("decode_ms", elapsed_ms)), 3), "output_chars": len(output_text),
        }

    def _tool_sense(self, args: dict[str, Any]) -> dict[str, Any]:
        text, mode = _parse_str("text", args.get("text")), _parse_str("mode", args.get("mode", "<bn>"), choices=SENSE_MODES)
        raw_kw: dict[str, Any] = {
            "mode": mode, "max_new_tokens": _parse_int("max_new_tokens", args.get("max_new_tokens", 128), min_value=1, max_value=512),
            "beam_size": _parse_int("beam_size", args.get("beam_size", 1), min_value=1, max_value=16),
            "mix_bias": _parse_finite_float("mix_bias", args.get("mix_bias", 1.5)),
            "length_penalty": _parse_finite_float("length_penalty", args.get("length_penalty", 1.0), strict_gt=0.0),
        }
        if args.get("act_early_exit") is not None: raw_kw["act_early_exit"] = _parse_bool("act_early_exit", args["act_early_exit"])
        if args.get("exit_loop") is not None: raw_kw["exit_loop"] = _parse_int("exit_loop", args["exit_loop"], min_value=1, max_value=8)
        sense, t0, raw_details = self.registry.get_sense(), time.perf_counter(), None
        if callable(getattr(sense, "run_with_details", None)):
            res = sense.run_with_details(text, **_filter_kwargs(sense.run_with_details, raw_kw))
            raw_details, output_text = (res, str(res.get("text", res.get("output", "")))) if isinstance(res, dict) else (None, str(res))
        else:
            output_text = str(sense.run(text, **_filter_kwargs(sense.run, raw_kw)))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {"output": output_text, "text": output_text, "mode": mode, "latency_ms": elapsed_ms, "act_telemetry": self._build_sense_telemetry(sense, mode, output_text, raw_details, elapsed_ms)}

    def _tool_speak_wav(self, args: dict[str, Any]) -> dict[str, Any]:
        text, voice_name = _parse_str("text", args.get("text")), _parse_str("voice", args.get("voice", "female"))
        speed = _parse_finite_float("speed", args.get("speed", 1.0), min_value=0.25, max_value=4.0)
        voice_kw: dict[str, Any] = {
            "voice": voice_name, "speed": speed,
            "pitch_shift": _parse_finite_float("pitch_shift", args.get("pitch_shift", 0.0), min_value=-12.0, max_value=12.0),
            "pitch_range": _parse_finite_float("pitch_range", args.get("pitch_range", 1.0), min_value=0.25, max_value=3.0),
            **({"ssml": _parse_bool("ssml", args["ssml"])} if args.get("ssml") is not None else {}),
        }
        target_path = self._out_wav(args.get("output_path"), "shobdo_voice")
        voice = self.registry.get_voice()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path = _check_sandbox_containment(target_path, self.output_dir, field="output_path", forbid_final_symlink=True)
        t0 = time.perf_counter()
        if callable(getattr(voice, "speak_to_wav", None)):
            ret = voice.speak_to_wav(text, target_path, **_filter_kwargs(voice.speak_to_wav, voice_kw))
            written = Path(ret) if ret is not None else target_path
        else:
            pcm, sr = voice.speak(text, **_filter_kwargs(voice.speak, voice_kw))
            from shobdo import write_pcm16_wav
            written = Path(write_pcm16_wav(target_path, pcm, sample_rate=int(sr)))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        written_real = Path(os.path.realpath(str(written)))
        wi = _probe_wav_file(written_real)
        rel = str(written_real.relative_to(self.output_dir)) if written_real.is_relative_to(self.output_dir) else written_real.name
        return {"output_path": str(written_real), "relative_path": rel, "voice": voice_name, "speed": speed,
                "sample_rate": wi["sample_rate"] or 24000, "channels": wi["channels"] or 1, "duration_s": wi["duration_s"], "bytes": wi["bytes"], "latency_ms": elapsed_ms}

    def _tool_transcribe_wav(self, args: dict[str, Any]) -> dict[str, Any]:
        audio_path = self._in_wav(args, "audio_path")
        beam_size = _parse_int("beam_size", args.get("beam_size", 8), min_value=1, max_value=64)
        sample_rate = _parse_int("sample_rate", args.get("sample_rate", 16000), min_value=8000, max_value=96000)
        nbest_lm = _parse_bool("nbest_lm", args["nbest_lm"]) if args.get("nbest_lm") is not None else None
        lm_weight = _parse_finite_float("lm_weight", args["lm_weight"]) if args.get("lm_weight") is not None else None
        word_bonus = _parse_finite_float("word_bonus", args["word_bonus"]) if args.get("word_bonus") is not None else None
        resolved_lm = (
            resolve_sandbox_input_path(args["lm_path"], self.allowed_root, field="lm_path", allowed_extensions=(".json", ".gz"), max_bytes=MAX_AUDIO_FILE_BYTES, extra_roots=(self.models_dir,))
            if args.get("lm_path") is not None
            else (next((self.models_dir / f for f in ("shobdo-ear-kn3-lm.json.gz", "shobdo-ear-lm-v1.json") if (self.models_dir / f).is_file()), None) if nbest_lm is not False else None)
        )
        ear = self.registry.get_ear()
        ear_kw: dict[str, Any] = {"sample_rate": sample_rate, "beam_size": beam_size}
        if nbest_lm is not None or resolved_lm is not None: ear_kw["nbest_lm"] = nbest_lm if nbest_lm is not None else True
        if resolved_lm is not None: ear_kw["lm_path"] = resolved_lm
        if lm_weight is not None: ear_kw["lm_weight"] = lm_weight
        if word_bonus is not None: ear_kw["word_bonus"] = word_bonus
        t0 = time.perf_counter()
        if callable(getattr(ear, "transcribe_with_details", None)):
            res = ear.transcribe_with_details(audio_path, **_filter_kwargs(ear.transcribe_with_details, ear_kw))
        else:
            kw = {**ear_kw, **({"return_details": True} if _callable_accepts_kwarg(ear.transcribe, "return_details") else {})}
            res = ear.transcribe(audio_path, **_filter_kwargs(ear.transcribe, kw))
        details = res if isinstance(res, dict) else (getattr(ear, "last_result", None) if isinstance(getattr(ear, "last_result", None), dict) else None)
        text, elapsed_ms, wi, d = (str(res.get("text", "")) if isinstance(res, dict) else str(res)), round((time.perf_counter() - t0) * 1000.0, 3), _probe_wav_file(audio_path), (details or {})
        return {
            "text": text, "audio_path": str(audio_path), "audio_bytes": wi["bytes"], "sample_rate": wi["sample_rate"], "duration_s": wi["duration_s"], "latency_ms": elapsed_ms,
            "telemetry": {
                "beam_size": int(d.get("beam_size", beam_size)), "lm_rescored": bool(d.get("lm_rescored", False)), "lm_type": str(d.get("lm_type", "none")),
                "lm_weight": float(d.get("lm_weight", lm_weight or 0.0)), "word_bonus": float(d.get("word_bonus", word_bonus or 0.0)),
                "lm_path": d["lm_path"] if "lm_path" in d else (str(resolved_lm) if resolved_lm else None),
                "nbest": list(d["nbest"]) if isinstance(d.get("nbest"), list) else [],
            },
        }

    def _tool_read_image(self, args: dict[str, Any]) -> dict[str, Any]:
        image_path = resolve_sandbox_input_path(args.get("image_path"), self.allowed_root, field="image_path", allowed_extensions=ALLOWED_IMAGE_EXTENSIONS, max_bytes=MAX_IMAGE_FILE_BYTES)
        conf_threshold = _parse_finite_float("conf_threshold", args.get("conf_threshold", 0.92), min_value=0.0, max_value=1.0)
        use_sense_fix = _parse_bool("use_sense_fix", args.get("use_sense_fix", False))
        fn = self.registry.get_read().read_image
        t0 = time.perf_counter()
        raw_lines = fn(image_path, **_filter_kwargs(fn, {"sense": self.registry.get_sense() if use_sense_fix else None, "conf_threshold": conf_threshold}))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        lines, confs = [], []
        for item in raw_lines or []:
            c = float(item.get("conf", 0.0)) if isinstance(item, dict) else 0.0
            c = c if math.isfinite(c) else 0.0
            lines.append({"text": str(item.get("text", "")) if isinstance(item, dict) else str(item), "conf": round(c, 4), "box": list(item.get("box", [])) if isinstance(item, dict) else []})
            if isinstance(item, dict):
                confs.append(c)
        return {
            "text": "\n".join(ln["text"] for ln in lines), "lines": lines, "line_count": len(lines),
            "mean_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
            "image_path": str(image_path), "image_bytes": int(image_path.stat().st_size), "sense_fix_enabled": use_sense_fix, "latency_ms": elapsed_ms,
        }

    def _tool_models_info(self, args: dict[str, Any]) -> dict[str, Any]:
        verify_sha256 = _parse_bool("verify_sha256", args.get("verify_sha256", True))
        fam_filter = _parse_str("family", args["family"], choices=("voice", "sense", "ear", "read")) if args.get("family") is not None else None
        reg_path = Path(__file__).resolve().parent / "registry.v2.json"
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        max_b, loaded = int(reg.get("max_file_bytes", 30_000_000)), set(self.registry.loaded_modalities())
        fams_out: dict[str, dict[str, Any]] = {}
        tot = pres = sha_ok = sha_bad = 0
        for fam, variants in reg.get("families", {}).items():
            if fam_filter is not None and fam != fam_filter:
                continue
            fams_out[fam] = {}
            for var, spec in variants.items():
                files_out, all_disk, all_sha = [], True, True
                for fobj in spec.get("files", []):
                    fname, exp_b, exp_sha = str(fobj.get("file", "")), int(fobj.get("bytes", 0)), str(fobj.get("sha256", "")).strip().lower()
                    fp = self.models_dir / fname
                    on_disk = fp.is_file()
                    act_b = int(fp.stat().st_size) if on_disk else None
                    tot += 1; pres += int(on_disk); all_disk &= on_disk
                    act_sha = _sha256_file(fp) if (on_disk and verify_sha256) else None
                    st = "missing" if not on_disk else ("skipped" if not verify_sha256 else ("match" if act_sha == exp_sha else "mismatch"))
                    sha_ok += int(st == "match"); sha_bad += int(st == "mismatch"); all_sha &= st in ("match", "skipped")
                    files_out.append({
                        "file": fname, "on_disk": on_disk, "expected_bytes": exp_b, "actual_bytes": act_b,
                        "under_30mb": 0 < (act_b if act_b is not None else exp_b) < max_b,
                        "expected_sha256": exp_sha, "actual_sha256": act_sha, "sha256_status": st,
                    })
                fams_out[fam][var] = {
                    "status": str(spec.get("status", "cataloged")), "loaded": fam in loaded,
                    "all_on_disk": all_disk and bool(files_out), "all_sha256_match": all_sha if verify_sha256 else None, "files": files_out,
                }
        aux = {n: {"on_disk": (self.models_dir / n).is_file(), "bytes": int((self.models_dir / n).stat().st_size) if (self.models_dir / n).is_file() else None}
               for n in ("manifest.v2.json", "shobdo-ear-kn3-lm.json.gz", "shobdo-ear-lm-v1.json")}
        return {
            "schema_version": int(reg.get("schema_version", 2)), "release_tag": str(reg.get("release_tag", "v2.0.0")),
            "license": str(reg.get("license", "Apache-2.0")), "max_file_bytes": max_b, "registry_path": str(reg_path),
            "models_dir": str(self.models_dir), "verify_sha256": verify_sha256, "loaded_modalities": sorted(loaded),
            "summary": {"total_files": tot, "present_files": pres, "sha256_verified": sha_ok, "sha256_mismatches": sha_bad},
            "auxiliary_assets": aux, "families": fams_out,
        }

    def _tool_doctor(self, args: dict[str, Any]) -> dict[str, Any]:
        v_sha, c_ops = _parse_bool("verify_sha256", args.get("verify_sha256", True)), _parse_bool("check_onnx_ops", args.get("check_onnx_ops", True))
        if self.registry.doctor_fn is not None:
            return self.registry.doctor_fn(models_dir=self.models_dir, verify_sha256=v_sha, check_onnx_ops=c_ops, json_output=True)
        from shobdo.doctor import run_doctor
        return run_doctor(self.models_dir, verify_sha256=v_sha, check_onnx_ops=c_ops, json_output=True)

    def _tool_enhance_wav(self, args: dict[str, Any]) -> dict[str, Any]:
        ap, out_p = self._in_wav(args, "audio_path"), self._out_wav(args.get("output_path"), "shobdo_clear")
        from shobdo import write_pcm16_wav
        from shobdo.ear import _decode_audio_input
        samples, sr = _decode_audio_input(ap)
        target_sr, clr = int(args.get("sample_rate", sr)), self.registry.get_clear()
        written = Path(write_pcm16_wav(out_p, clr.enhance_pcm(samples, sample_rate=target_sr), sample_rate=target_sr))
        wi = _probe_wav_file(written)
        return {"output_path": str(written), "sample_rate": wi["sample_rate"] or int(sr), "bytes": wi["bytes"], "fallback_mode": bool(clr.fallback_mode)}

    def _tool_diarize_wav(self, args: dict[str, Any]) -> dict[str, Any]:
        ap = self._in_wav(args, "audio_path")
        dim, max_spk = _parse_int("dim", args.get("dim", 192), choices=(64, 128, 192)), _parse_int("max_speakers", args.get("max_speakers", 6), min_value=1, max_value=12)
        transcribe = _parse_bool("transcribe", args.get("transcribe", False))
        from shobdo.ear import _decode_audio_input
        samples, sr = _decode_audio_input(ap)
        ech = self.registry.get_echo()
        return ech.diarize_and_transcribe(samples, ear_runtime=self.registry.ear, sample_rate=sr) if (transcribe and self.registry.ear is not None) else ech.diarize_audio(samples, sample_rate=sr, dim=dim, max_speakers=max_spk)

    def _tool_verify_speaker(self, args: dict[str, Any]) -> dict[str, Any]:
        p_a, p_b = self._in_wav(args, "audio_a_path"), self._in_wav(args, "audio_b_path")
        dim = _parse_int("dim", args.get("dim", 192), choices=(64, 128, 192))
        thresh = _parse_finite_float("threshold", args["threshold"], min_value=-1.0, max_value=1.0) if args.get("threshold") is not None else None
        from shobdo.ear import _decode_audio_input
        pcm_a, sr_a = _decode_audio_input(p_a)
        return self.registry.get_echo().verify(pcm_a, _decode_audio_input(p_b)[0], sample_rate=sr_a, dim=dim, threshold=thresh)

    def _encode_bridge_vector(self, args: dict[str, Any], modality: str, *, dim: int) -> list[float]:
        br = self.registry.get_bridge()
        if modality == "text":
            return br.encode_text([_parse_str("text", args.get("text", args.get("query_text")))], dim=dim)[0]
        if modality == "audio":
            from shobdo.ear import _decode_audio_input
            pcm, sr = _decode_audio_input(self._in_wav(args, "audio_path" if "audio_path" in args else "query_audio_path"))
            return br.encode_audio([pcm], sample_rate=sr, dim=dim)[0]
        if modality == "image":
            key = "image_path" if "image_path" in args else "query_image_path"
            img_path = resolve_sandbox_input_path(args.get(key), self.allowed_root, field=key, allowed_extensions=ALLOWED_IMAGE_EXTENSIONS, max_bytes=MAX_IMAGE_FILE_BYTES)
            try:
                from PIL import Image
                with Image.open(img_path) as im:
                    return br.encode_image([im.convert("L")], dim=dim)[0]
            except (ImportError, OSError):
                raw = img_path.read_bytes()
                vh = int(getattr(br.config, "vision_height", 48))
                row = [float(raw[i % len(raw)]) / 255.0 for i in range(vh)] if raw else [0.0] * vh
                return br.encode_image([[row[:] for _ in range(vh)]], dim=dim)[0]
        raise InvalidParamsError(f"Unsupported modality: {modality!r}")

    def _tool_bridge_embed(self, args: dict[str, Any]) -> dict[str, Any]:
        mod, dim, binary = _parse_str("modality", args.get("modality"), choices=("text", "audio", "image")), _parse_int("dim", args.get("dim", 384), choices=(64, 128, 256, 384)), _parse_bool("binary", args.get("binary", False))
        vec, br = self._encode_bridge_vector(args, mod, dim=dim), self.registry.get_bridge()
        return {"modality": mod, "dim": dim, "binary": binary, "fallback_mode": bool(br.fallback_mode), "embedding": br.binarize(vec).hex() if binary else vec}

    def _tool_bridge_search(self, args: dict[str, Any]) -> dict[str, Any]:
        q_mod, cands = _parse_str("query_modality", args.get("query_modality"), choices=("text", "audio", "image")), args.get("candidates")
        if not isinstance(cands, list) or not cands or not all(isinstance(c, str) and c.strip() for c in cands):
            raise InvalidParamsError("Parameter 'candidates' must be a non-empty array of strings")
        dim, top_k = _parse_int("dim", args.get("dim", 384), choices=(64, 128, 256, 384)), _parse_int("top_k", args.get("top_k", 5), min_value=1, max_value=50)
        q_vec, br = self._encode_bridge_vector(args, q_mod, dim=dim), self.registry.get_bridge()
        return {"query_modality": q_mod, "dim": dim, "fallback_mode": bool(br.fallback_mode), "results": br.cross_modal_search(q_vec, br.encode_text(cands, dim=dim), top_k=top_k)}

    def _tool_vibe_analyze(self, args: dict[str, Any]) -> dict[str, Any]:
        text = _parse_str("text", args.get("text"))
        return self.registry.get_vibe().analyze(text)

    def _tool_rank_rerank(self, args: dict[str, Any]) -> dict[str, Any]:
        query = _parse_str("query", args.get("query"))
        docs = args.get("docs")
        if not isinstance(docs, list) or not docs or not all(isinstance(d, str) for d in docs):
            raise InvalidParamsError("Parameter 'docs' must be a non-empty array of strings")
        top_k = _parse_int("top_k", args.get("top_k", 10), min_value=1, max_value=100)
        rk = self.registry.get_rank()
        return {"query": query, "top_k": min(top_k, len(docs)), "fallback_mode": bool(rk.fallback_mode), "results": rk.rerank(query, docs, top_k=top_k)}

    def _tool_call_center_audit(self, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        ap = self._in_wav(args, "audio_path")
        max_spk = _parse_int("max_speakers", args.get("max_speakers", 6), min_value=1, max_value=12)
        from shobdo.ear import _decode_audio_input
        samples, sr = _decode_audio_input(ap)
        clr, ech, vb, gd = self.registry.get_clear(), self.registry.get_echo(), self.registry.get_vibe(), self.registry.get_guard()
        enhanced = clr.enhance_pcm(samples, sample_rate=sr)
        diar = ech.diarize_audio(enhanced, sample_rate=sr, max_speakers=max_spk)
        turns: list[dict[str, Any]] = []
        for seg in diar.get("segments", []):
            s_idx = max(0, int(round(float(seg.get("start_s", 0.0)) * sr)))
            e_idx = min(len(enhanced), int(round(float(seg.get("end_s", 0.0)) * sr)))
            seg_pcm = enhanced[s_idx:e_idx]
            seg_text = ""
            if self.registry.ear is not None and seg_pcm:
                ear_out = self.registry.ear.transcribe(seg_pcm, sample_rate=sr)
                seg_text = str(ear_out.get("text", "") if isinstance(ear_out, dict) else ear_out)
            turns.append({**seg, "text": seg_text, "vibe": vb.analyze(seg_text), "guard": gd.scan(seg_text)})
        transcript = " ".join(t["text"] for t in turns if t["text"]).strip()
        ov_vibe, ov_guard = vb.analyze(transcript), gd.scan(transcript)
        redacted = str(gd.redact(transcript).get("redacted_text", transcript))
        max_urg = max([float(ov_vibe["urgency"]), *(float(t["vibe"]["urgency"]) for t in turns)], default=0.0)
        return {
            "pipeline": "call_center_audit", "audio_path": str(ap), "sample_rate": sr,
            "duration_s": float(diar.get("duration_s", round(len(samples) / float(max(1, sr)), 3))),
            "num_speakers": int(diar.get("num_speakers", 0)), "speakers": list(diar.get("speakers", [])),
            "turns": turns, "transcript": transcript, "redacted_transcript": redacted,
            "vibe": ov_vibe, "guard": ov_guard, "pii_count": len(ov_guard.get("pii_spans", [])),
            "max_urgency": round(max_urg, 6),
            "escalation_recommended": bool(max_urg >= 0.7 or not ov_guard.get("safe", True)),
            "ear_loaded": self.registry.ear is not None, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def _tool_v3_dictate(self, args: dict[str, Any]) -> dict[str, Any]:
        dry_run = _parse_bool("dry_run", args.get("dry_run", False))
        cascade = _parse_bool("cascade", args.get("cascade", False))
        tier = _parse_str("tier", args.get("tier", "mobile-q5_0"), choices=("mobile-q4_k", "mobile-q5_0", "flagship-q4_k", "flagship-q5_0", "ct2-int8", "flagship-ct2-int8", "w2vbert-onnx"))
        backend = _parse_str("backend", args.get("backend", "auto"), choices=("auto", "whisper-cli", "faster-whisper", "onnx-ctc"))
        threshold = _parse_finite_float("threshold", args.get("threshold", 0.72), min_value=0.0, max_value=1.0)
        spoken_punctuation = _parse_bool("spoken_punctuation", args.get("spoken_punctuation", True))
        dedup = _parse_bool("dedup", args.get("dedup", True))
        if args.get("audio_path") is not None:
            ap = self._in_wav(args, "audio_path")
        elif dry_run:
            ap = Path("dry_run.wav")
        else:
            raise InvalidParamsError("Parameter 'audio_path' is required when dry_run is false")
        try:
            if cascade:
                from shobdo_v3.cascade import CascadeRouter
                return CascadeRouter(threshold=threshold).transcribe(ap, dry_run=dry_run)
            from shobdo_v3.dictation import DICTATION_TIERS, OfflineDictationPipeline
            return OfflineDictationPipeline(repo_id=DICTATION_TIERS[tier]["repo"], tier=tier).transcribe_audio(
                ap, backend=backend, spoken_punctuation=spoken_punctuation, dedup=dedup, dry_run=dry_run,
            )
        except (ImportError, RuntimeError, FileNotFoundError) as exc:
            raise EngineUnavailableError(f"Shobdo v3 dictation unavailable: {exc}") from exc

    def _tool_v3_ground_medicine(self, args: dict[str, Any]) -> dict[str, Any]:
        name = _parse_str("name", args.get("name"))
        try:
            from shobdo_v3 import ShobdoV3Engine
        except ImportError as exc:
            raise EngineUnavailableError(f"Shobdo v3 runtime unavailable: {exc}") from exc
        return ShobdoV3Engine().ground_medicine(name)

    def _tool_v3_explain_prescription(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_type = _parse_str("doc_type", args.get("doc_type", "prescription"))
        meds = args.get("medicines")
        if not isinstance(meds, list) or not meds or not all(isinstance(m, dict) for m in meds):
            raise InvalidParamsError("Parameter 'medicines' must be a non-empty array of medicine objects")
        try:
            from shobdo_v3 import ShobdoV3Engine
        except ImportError as exc:
            raise EngineUnavailableError(f"Shobdo v3 runtime unavailable: {exc}") from exc
        return ShobdoV3Engine().explain_prescription({"doc_type": doc_type, "medicines": meds})

    def _tool_v3_error_anatomy(self, args: dict[str, Any]) -> dict[str, Any]:
        split_name = _parse_str("split_name", args.get("split_name", "custom"))
        pairs: list[tuple[str, str]] = []
        if args.get("pairs") is not None:
            raw_pairs = args["pairs"]
            if not isinstance(raw_pairs, list) or not raw_pairs:
                raise InvalidParamsError("Parameter 'pairs' must be a non-empty list of {'ref', 'hyp'} objects")
            for idx, item in enumerate(raw_pairs):
                if not isinstance(item, dict) or not isinstance(item.get("ref"), str) or not isinstance(item.get("hyp"), str):
                    raise InvalidParamsError(f"Invalid pair at index {idx}: expected string 'ref' and 'hyp' fields")
                pairs.append((item["ref"], item["hyp"]))
        elif "ref" in args or "hyp" in args:
            if not isinstance(args.get("ref"), str) or not isinstance(args.get("hyp"), str):
                raise InvalidParamsError("Parameters 'ref' and 'hyp' must both be strings")
            pairs.append((args["ref"], args["hyp"]))
        else:
            raise InvalidParamsError("Provide non-empty 'pairs' array or both 'ref' and 'hyp' strings")
        try:
            from shobdo_v3.error_anatomy import analyze_asr_errors
        except ImportError as exc:
            raise EngineUnavailableError(f"Shobdo v3 error anatomy unavailable: {exc}") from exc
        return analyze_asr_errors(pairs, split_name=split_name)

    def _read_resource(self, uri: str) -> dict[str, Any]:
        base = Path(__file__).resolve().parent
        if uri == "shobdo://registry/v2":
            txt = (base / "registry.v2.json").read_text(encoding="utf-8")
        elif uri == "shobdo://phonology/rules-v2":
            txt = (base / "rules" / "phonology_v2.json").read_text(encoding="utf-8")
        elif uri == "shobdo://sense/modes":
            txt = strict_json_dumps({"modes": [{"mode": m, "description": SENSE_MODE_DESCRIPTIONS[m], "recommended_act_exit_loop": DEFAULT_SENSE_ACT_EXIT_LOOP[m]} for m in SENSE_MODES]})
        elif uri == "shobdo://server/status":
            txt = strict_json_dumps({
                "server": SERVER_NAME, "version": _shobdo_version(), "protocol_version": self.protocol_version,
                "supported_protocol_versions": list(SUPPORTED_PROTOCOL_VERSIONS), "models_dir": str(self.models_dir),
                "output_dir": str(self.output_dir), "allowed_root": str(self.allowed_root),
                "loaded_modalities": self.registry.loaded_modalities(), "tool_count": len(self._tools),
            })
        else:
            raise InvalidParamsError(f"Unknown resource URI: {uri!r}")
        return {"contents": [{"uri": uri, "mimeType": "application/json", "text": txt}]}

    def _error_response(self, req_id: Any, code: int, message: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        err: dict[str, Any] = {"code": int(code), "message": str(message)}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": req_id, "error": err}

    def _success_response(self, req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        if not isinstance(msg, dict): return self._error_response(None, ERR_INVALID_REQUEST, "JSON-RPC message must be a JSON object")
        has_id, req_id = "id" in msg, msg.get("id")
        if has_id and (isinstance(req_id, bool) or (req_id is not None and not isinstance(req_id, (str, int)))):
            return self._error_response(None, ERR_INVALID_REQUEST, "JSON-RPC 'id' must be a non-boolean string, integer, or null")
        if msg.get("jsonrpc") != "2.0": return self._error_response(req_id if has_id else None, ERR_INVALID_REQUEST, "Field 'jsonrpc' must be '2.0'")
        method = msg.get("method")
        if not isinstance(method, str) or not method: return self._error_response(req_id if has_id else None, ERR_INVALID_REQUEST, "Field 'method' must be a non-empty string")
        params = {} if msg.get("params") is None else msg.get("params")
        if not isinstance(params, dict): return self._error_response(req_id, ERR_INVALID_PARAMS, "Field 'params' must be a JSON object") if has_id else None
        if method in ("notifications/initialized", "initialized"):
            self.initialized = True; return self._success_response(req_id, {}) if has_id else None
        if method.startswith("notifications/"): return None
        try:
            if method == "initialize":
                req_ver = params.get("protocolVersion")
                if req_ver is not None and not isinstance(req_ver, str): raise InvalidParamsError("Field 'protocolVersion' must be a string")
                self.protocol_version = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
                self.initialized = True
                result: dict[str, Any] = {
                    "protocolVersion": self.protocol_version, "serverInfo": {"name": SERVER_NAME, "version": _shobdo_version()},
                    "capabilities": {"tools": {"listChanged": False}, "resources": {"subscribe": False, "listChanged": False}},
                    "instructions": "Local offline Shobdo Bangla AI MCP server.",
                }
            elif method == "ping": result = {}
            elif method == "tools/list": result = {"tools": self._tools}
            elif method == "tools/call":
                tool_name = params.get("name")
                if not isinstance(tool_name, str) or not tool_name: raise InvalidParamsError("Parameter 'name' must be a non-empty string")
                if (tool_fn := self._tool_map.get(tool_name)) is None: raise InvalidParamsError(f"Unknown tool: {tool_name!r}")
                tool_args = {} if params.get("arguments") is None else params.get("arguments")
                if not isinstance(tool_args, dict): raise InvalidParamsError("Parameter 'arguments' must be a JSON object")
                if unknown := sorted(set(tool_args.keys()) - self._tool_props[tool_name]):
                    raise InvalidParamsError(f"Unknown parameter(s) for {tool_name}: {', '.join(unknown)}")
                try:
                    payload = tool_fn(tool_args)
                    result = {"content": [{"type": "text", "text": strict_json_dumps(payload)}], "structuredContent": payload, "isError": False}
                except MCPError: raise
                except EngineUnavailableError as exc:
                    err_p = {"error": str(exc), "code": "engine_unavailable", "tool": tool_name}
                    result = {"content": [{"type": "text", "text": strict_json_dumps(err_p)}], "structuredContent": err_p, "isError": True}
                except Exception as exc:
                    err_p = {"error": str(exc), "error_type": type(exc).__name__, "tool": tool_name}
                    result = {"content": [{"type": "text", "text": strict_json_dumps(err_p)}], "structuredContent": err_p, "isError": True}
            elif method == "resources/list": result = {"resources": list(_RESOURCE_URIS)}
            elif method == "resources/read": result = self._read_resource(_parse_str("uri", params.get("uri")))
            else: return self._error_response(req_id, ERR_METHOD_NOT_FOUND, f"Method not found: {method!r}") if has_id else None
            return self._success_response(req_id, result) if has_id else None
        except MCPError as exc: return self._error_response(req_id, exc.code, exc.message, data=exc.data) if has_id else None
        except Exception as exc: return self._error_response(req_id, ERR_INTERNAL, f"Internal server error: {exc}") if has_id else None

    def handle_line(self, raw_line: str) -> str | None:
        if not raw_line or not raw_line.strip():
            return None
        if len(raw_line.encode("utf-8")) > MAX_RPC_LINE_BYTES:
            return strict_json_dumps(self._error_response(None, ERR_INVALID_REQUEST, f"JSON-RPC message exceeds {MAX_RPC_LINE_BYTES} byte limit"))
        try:
            msg = strict_json_loads(raw_line)
        except (ValueError, json.JSONDecodeError) as exc:
            return strict_json_dumps(self._error_response(None, ERR_PARSE, f"Parse error: {exc}"))
        resp = self.handle_message(msg)
        return strict_json_dumps(resp) if resp is not None else None

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
        in_s, out_s = sys.stdin if stdin is None else stdin, sys.stdout if stdout is None else stdout
        try:
            for line in in_s:
                if (out := self.handle_line(line)) is not None:
                    out_s.write(out + "\n")
                    out_s.flush()
        except (KeyboardInterrupt, BrokenPipeError):
            pass
        return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m shobdo.mcp_server", description="Local offline Shobdo Bangla AI MCP stdio server.")
    p.add_argument("--models-dir", type=Path, default=None, help="Directory with Shobdo ONNX shards (default: auto-discover web/models).")
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/shobdo-mcp-out"), help="Sandboxed WAV output directory.")
    p.add_argument("--allowed-root", type=Path, default=Path("."), help="Sandboxed root directory for audio/image inputs.")
    p.add_argument("--threads", type=int, default=1, help="CPU intra-op threads per ONNX Runtime session (default: 1).")
    p.add_argument("--no-autoload", action="store_true", help="Disable lazy ONNX model loading.")
    return p


def main(argv: list[str] | None = None) -> int:
    a = _build_parser().parse_args(argv)
    return ShobdoMCPServer(models_dir=a.models_dir, output_dir=a.output_dir, allowed_root=a.allowed_root, threads=a.threads, auto_load=not a.no_autoload).serve_stdio()


__all__ = [
    "ALLOWED_AUDIO_EXTENSIONS", "ALLOWED_IMAGE_EXTENSIONS", "DEFAULT_PROTOCOL_VERSION",
    "ERR_INTERNAL", "ERR_INVALID_PARAMS", "ERR_INVALID_REQUEST", "ERR_METHOD_NOT_FOUND", "ERR_PARSE",
    "EngineRegistry", "EngineUnavailableError", "InvalidParamsError", "MCPError", "SENSE_MODES",
    "SERVER_NAME", "SUPPORTED_PROTOCOL_VERSIONS", "SandboxViolationError", "ShobdoMCPServer",
    "build_tool_definitions", "main", "resolve_sandbox_input_path", "resolve_sandbox_output_path",
    "strict_json_dumps", "strict_json_loads", "validate_raw_path",
]

if __name__ == "__main__":
    raise SystemExit(main())
