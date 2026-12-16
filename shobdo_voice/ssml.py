"""SSML-Lite parser for Shobdo Voice v2.0 (1:1 zero-dep mirror in web/src/ssml.js)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

_TAG_RE = re.compile(r"<(/?)(prosody|break|emphasis|lang|phoneme)([^>]*?)(/?)>", re.IGNORECASE)
_ATTR_RE = re.compile(r"([a-zA-Z0-9:_-]+)\s*=\s*(?:'([^']*)'|\"([^\"]*)\")")
_NUM_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
RATE_MIN, RATE_MAX, PITCH_ST_MIN, PITCH_ST_MAX, BREAK_MS_MIN, BREAK_MS_MAX = 0.25, 2.5, -12.0, 12.0, 0, 5000

@dataclass(frozen=True)
class SSMLSegment:
    text: str = ""
    break_ms: int = 0
    rate: float = 1.0
    pitch_st: float = 0.0
    emphasis: bool = False
    lang: str = "bn"
    phonemes: tuple[str, ...] | None = None
    def to_dict(self) -> dict:
        return {"text": self.text, "break_ms": self.break_ms, "rate": self.rate, "pitch_st": self.pitch_st, "emphasis": self.emphasis, "lang": self.lang, "phonemes": list(self.phonemes) if self.phonemes is not None else None}

def _parse_attrs(raw: str) -> dict[str, str]:
    return {m.group(1).lower(): (m.group(2) if m.group(2) is not None else m.group(3)) for m in _ATTR_RE.finditer(raw)}

def _parse_finite_float(raw: str, field: str) -> float:
    s = raw.strip()
    if not s or _NUM_RE.fullmatch(s) is None or not math.isfinite(val := float(s)): raise ValueError(f"Invalid or non-finite SSML {field}: {raw!r}")
    return val

def _clamp(val: float, lo: float, hi: float) -> float:
    out = max(lo, min(hi, val)); return 0.0 if out == 0.0 else out

def _parse_rate(val: str) -> float: return _clamp(_parse_finite_float(val, "rate"), RATE_MIN, RATE_MAX)

def _parse_time_ms(val: str) -> int:
    s = val.strip().lower()
    ms = _parse_finite_float(s[:-2], "break time") if s.endswith("ms") else (_parse_finite_float(s[:-1], "break time") * 1000.0 if s.endswith("s") else _parse_finite_float(s, "break time"))
    if not math.isfinite(ms): raise ValueError(f"Non-finite SSML break time: {val!r}")
    return int(math.floor(_clamp(ms, float(BREAK_MS_MIN), float(BREAK_MS_MAX)) + 0.5))

def _parse_pitch_st(val: str) -> float:
    s = val.strip().lower()
    return _clamp(_parse_finite_float(s[:-2] if s.endswith("st") else s, "pitch"), PITCH_ST_MIN, PITCH_ST_MAX)

def parse_ssml(text: str) -> list[SSMLSegment]:
    """Parse SSML-Lite tags (<prosody>, <break>, <emphasis>, <lang>, <phoneme>) into flat segments."""
    segments: list[SSMLSegment] = []
    stack: list[dict] = [{"rate": 1.0, "pitch_st": 0.0, "emphasis": False, "lang": "bn", "phonemes": None}]; pos = 0

    def _emit_text(chunk: str) -> None:
        if not (cleaned := " ".join(chunk.split())): return
        cur = stack[-1]
        segments.append(SSMLSegment(text=cleaned, break_ms=0, rate=cur["rate"], pitch_st=cur["pitch_st"], emphasis=cur["emphasis"], lang=cur["lang"], phonemes=tuple(cur["phonemes"]) if cur["phonemes"] is not None else None))

    for m in _TAG_RE.finditer(text):
        _emit_text(text[pos : m.start()]); pos = m.end()
        is_close, tag, attrs, is_self = m.group(1) == "/", m.group(2).lower(), _parse_attrs(m.group(3)), m.group(4) == "/"
        if tag == "break":
            cur = stack[-1]
            segments.append(SSMLSegment(text="", break_ms=_parse_time_ms(attrs.get("time", "250ms")), rate=cur["rate"], pitch_st=cur["pitch_st"], emphasis=cur["emphasis"], lang=cur["lang"], phonemes=None))
            continue
        if is_close:
            if len(stack) > 1: stack.pop()
            continue
        nxt = dict(stack[-1])
        if tag == "emphasis": nxt["emphasis"] = True
        elif tag == "prosody":
            if "rate" in attrs: nxt["rate"] = _parse_rate(attrs["rate"])
            if "pitch" in attrs: nxt["pitch_st"] = _parse_pitch_st(attrs["pitch"])
        elif tag == "lang": nxt["lang"] = (attrs.get("xml:lang") or attrs.get("lang") or "bn").split("-")[0].lower()
        elif tag == "phoneme": ph_v = attrs.get("ph", "").strip(); nxt["phonemes"] = tuple(ph_v.split()) if ph_v else None
        if not is_self: stack.append(nxt)
    _emit_text(text[pos:])
    return segments
