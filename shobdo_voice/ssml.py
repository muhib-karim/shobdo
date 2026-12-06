"""SSML-Lite parser for Shobdo Voice v2.0 (1:1 zero-dep mirror in web/src/ssml.js)."""

from __future__ import annotations

from dataclasses import dataclass
import re

_TAG_RE = re.compile(r"<(/?)(prosody|break|emphasis|lang|phoneme)([^>]*?)(/?)>", re.IGNORECASE)
_ATTR_RE = re.compile(r"([a-zA-Z0-9:_-]+)\s*=\s*(?:'([^']*)'|\"([^\"]*)\")")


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
        return {
            "text": self.text,
            "break_ms": self.break_ms,
            "rate": self.rate,
            "pitch_st": self.pitch_st,
            "emphasis": self.emphasis,
            "lang": self.lang,
            "phonemes": list(self.phonemes) if self.phonemes is not None else None,
        }


def _parse_attrs(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in _ATTR_RE.finditer(raw):
        out[m.group(1).lower()] = m.group(2) if m.group(2) is not None else m.group(3)
    return out


def _parse_time_ms(val: str) -> int:
    s = val.strip().lower()
    if s.endswith("ms"):
        return max(0, int(round(float(s[:-2]))))
    if s.endswith("s"):
        return max(0, int(round(float(s[:-1]) * 1000.0)))
    return max(0, int(round(float(s))))


def _parse_pitch_st(val: str) -> float:
    s = val.strip().lower()
    if s.endswith("st"):
        s = s[:-2]
    return float(s)


def parse_ssml(text: str) -> list[SSMLSegment]:
    """Parse SSML-Lite tags (<prosody>, <break>, <emphasis>, <lang>, <phoneme>) into flat segments."""
    segments: list[SSMLSegment] = []
    stack: list[dict] = [{"rate": 1.0, "pitch_st": 0.0, "emphasis": False, "lang": "bn", "phonemes": None}]
    pos = 0

    def _emit_text(chunk: str) -> None:
        cleaned = " ".join(chunk.split())
        if not cleaned:
            return
        cur = stack[-1]
        segments.append(SSMLSegment(
            text=cleaned,
            break_ms=0,
            rate=cur["rate"],
            pitch_st=cur["pitch_st"],
            emphasis=cur["emphasis"],
            lang=cur["lang"],
            phonemes=tuple(cur["phonemes"]) if cur["phonemes"] is not None else None,
        ))

    for m in _TAG_RE.finditer(text):
        _emit_text(text[pos : m.start()])
        pos = m.end()
        is_close = m.group(1) == "/"
        tag = m.group(2).lower()
        attrs = _parse_attrs(m.group(3))
        is_self = m.group(4) == "/"

        if tag == "break":
            ms = _parse_time_ms(attrs.get("time", "250ms"))
            cur = stack[-1]
            segments.append(SSMLSegment(
                text="", break_ms=ms, rate=cur["rate"], pitch_st=cur["pitch_st"],
                emphasis=cur["emphasis"], lang=cur["lang"], phonemes=None,
            ))
            continue

        if is_close:
            if len(stack) > 1:
                stack.pop()
            continue

        nxt = dict(stack[-1])
        if tag == "emphasis":
            nxt["emphasis"] = True
        elif tag == "prosody":
            if "rate" in attrs:
                nxt["rate"] = float(attrs["rate"])
            if "pitch" in attrs:
                nxt["pitch_st"] = _parse_pitch_st(attrs["pitch"])
        elif tag == "lang":
            lang_v = attrs.get("xml:lang") or attrs.get("lang") or "bn"
            nxt["lang"] = lang_v.split("-")[0].lower()
        elif tag == "phoneme":
            ph_v = attrs.get("ph", "").strip()
            nxt["phonemes"] = tuple(ph_v.split()) if ph_v else None
        if not is_self:
            stack.append(nxt)

    _emit_text(text[pos:])
    return segments
