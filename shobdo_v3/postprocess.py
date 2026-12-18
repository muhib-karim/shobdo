"""Pure-Python Bangla dictation post-processing (NFC, spoken punctuation, loop collapse)."""

from __future__ import annotations

import re
import unicodedata

_SPOKEN_PUNCT_MAP: dict[str, str] = {
    unicodedata.normalize("NFC", "দাঁড়ি"): "।",
    unicodedata.normalize("NFC", "দাড়ি"): "।",
    unicodedata.normalize("NFC", "পূর্ণচ্ছেদ"): "।",
    unicodedata.normalize("NFC", "প্রশ্নবোধক"): "?",
    unicodedata.normalize("NFC", "বিস্ময়সূচক"): "!",
    unicodedata.normalize("NFC", "কমা"): ",",
    unicodedata.normalize("NFC", "নতুন লাইন"): "\n",
}

_SPOKEN_PUNCT_RE = re.compile(
    r"(?<![\w\u0980-\u09ff\u200c\u200d])"
    r"(নতুন[ \t]+লাইন|পূর্ণচ্ছেদ|প্রশ্নবোধক|বিস্ময়সূচক|দাঁড়ি|দাড়ি|কমা)"
    r"(?![\w\u0980-\u09ff\u200c\u200d])"
)

_TOKEN_SPLIT_RE = re.compile(r"(\s+)")
_WORD_EDGE_PUNCT_RE = re.compile(
    r"^([^\w\u0980-\u09ff\u200c\u200d]*)(.*?)([^\w\u0980-\u09ff\u200c\u200d]*)$",
    re.DOTALL,
)


def _clean_punctuation_spacing(text: str) -> str:
    """Remove stray spaces before sentence/clause punctuation and around newlines."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+([।,?!])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]*\n[ \t]*", "\n", cleaned)
    # Ensure a space after terminal/clause punctuation when followed by a word character
    # without breaking grouped digits such as "১,০০০" or "1,000".
    cleaned = re.sub(r"([।?!])(?=[A-Za-z0-9\u0980-\u09ff])", r"\1 ", cleaned)
    cleaned = re.sub(r"(?<=[0-9\u09e6-\u09ef]),(?=[A-Za-z\u0980-\u09e5\u09f0-\u09ff])", ", ", cleaned)
    cleaned = re.sub(r"(?<![0-9\u09e6-\u09ef]),(?=[A-Za-z0-9\u0980-\u09ff])", ", ", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


_INVISIBLE_CTRL_RE = re.compile(r"[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_SPLIT_KAR_MAP: tuple[tuple[str, str], ...] = (
    ("\u09c7\u09be", "\u09cb"),  # ে + া -> ো
    ("\u09be\u09c7", "\u09cb"),  # া + ে -> ো
    ("\u09c7\u09d7", "\u09cc"),  # ে + ৗ -> ৌ
    ("\u09d7\u09c7", "\u09cc"),  # ৗ + ে -> ৌ
)
_NUKTA_COMPOSE_MAP: tuple[tuple[str, str], ...] = (
    ("\u09a1\u09bc", "\u09dc"),  # ড + ় -> ড়
    ("\u09a2\u09bc", "\u09dd"),  # ঢ + ় -> ঢ়
    ("\u09af\u09bc", "\u09df"),  # য + ় -> য়
)
_RY_SEQ = "র\u200d\u09cdয"


def _canonicalize_bangla_chars(text: str) -> str:
    """Apply Bengali NFC, split vowel-sign repair, nukta composition, and stray ZWJ cleanup."""
    if not text:
        return ""
    out = _INVISIBLE_CTRL_RE.sub("", str(text))
    out = unicodedata.normalize("NFC", out)
    for src, dst in _SPLIT_KAR_MAP:
        if src in out:
            out = out.replace(src, dst)
    if "\u09bc" in out:
        for src, dst in _NUKTA_COMPOSE_MAP:
            if src in out:
                out = out.replace(src, dst)
    if "\u200d" in out or "\u200c" in out:
        out = out.replace(_RY_SEQ, "\ue000").replace("\u200d", "").replace("\u200c", "").replace("\ue000", _RY_SEQ)
    return unicodedata.normalize("NFC", out)


def canonicalize_bangla_unicode(text: str) -> str:
    """Canonicalize Bengali Unicode: NFC, split vowel-sign repair, nukta composition, ZWJ cleanup."""
    if not text:
        return ""
    return " ".join(_canonicalize_bangla_chars(text).split()).strip()


def normalize_bangla_dictation(text: str) -> str:
    """Apply Bengali Unicode canonicalization, NFC normalization, and collapse redundant whitespace."""
    if not text:
        return ""
    norm = str(text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [_canonicalize_bangla_chars(ln) for ln in norm.split("\n")]
    nfc = "\n".join(lines)
    nfc = re.sub(r"[^\S\n]+", " ", nfc)
    nfc = re.sub(r" *\n *", "\n", nfc)
    nfc = re.sub(r"\n{2,}", "\n", nfc)
    return nfc.strip()


def apply_spoken_punctuation(text: str) -> str:
    """Replace standalone spoken Bangla punctuation commands and clean spacing."""
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", str(text)).replace("\r\n", "\n").replace("\r", "\n")

    def _replace(match: re.Match[str]) -> str:
        token = re.sub(r"[ \t]+", " ", match.group(1)).strip()
        return _SPOKEN_PUNCT_MAP.get(token, match.group(0))

    replaced = _SPOKEN_PUNCT_RE.sub(_replace, nfc)
    return _clean_punctuation_spacing(replaced)


def _split_word_edges(word: str) -> tuple[str, str, str]:
    match = _WORD_EDGE_PUNCT_RE.match(word)
    if not match:
        return "", word, ""
    return match.group(1), match.group(2), match.group(3)


def _word_match_key(word: str) -> str:
    _, core, _ = _split_word_edges(word)
    return core.lower() if core else ""


def _merge_kept_ngram(
    words: list[str],
    seps: list[str],
    start: int,
    ngram_len: int,
    count: int,
) -> tuple[list[str], list[str]]:
    kept_words = list(words[start : start + ngram_len])
    kept_seps = list(seps[start : start + ngram_len - 1])
    _, _, last_trail = _split_word_edges(words[start + count * ngram_len - 1])
    if last_trail:
        lead_first, core_first, _ = _split_word_edges(kept_words[-1])
        kept_words[-1] = f"{lead_first}{core_first}{last_trail}"
    return kept_words, kept_seps


def _collapse_ngram_once(words: list[str], seps: list[str], ngram_len: int) -> tuple[list[str], list[str], bool]:
    if len(words) < ngram_len * 3:
        return words, seps, False
    keys = [_word_match_key(w) for w in words]
    out_words: list[str] = []
    out_seps: list[str] = []
    changed = False
    idx = 0
    total = len(words)

    while idx < total:
        if idx + ngram_len * 3 <= total:
            pat = keys[idx : idx + ngram_len]
            if all(pat):
                count = 1
                while idx + (count + 1) * ngram_len <= total:
                    nxt = keys[idx + count * ngram_len : idx + (count + 1) * ngram_len]
                    if nxt != pat:
                        break
                    count += 1
                if count >= 3:
                    kept_w, kept_s = _merge_kept_ngram(words, seps, idx, ngram_len, count)
                    if out_words:
                        out_seps.append(seps[idx - 1])
                    out_words.extend(kept_w)
                    out_seps.extend(kept_s)
                    idx += count * ngram_len
                    changed = True
                    continue
        if out_words:
            out_seps.append(seps[idx - 1])
        out_words.append(words[idx])
        idx += 1

    return out_words, out_seps, changed


def collapse_repetitions(text: str, max_ngram: int = 4) -> str:
    """Collapse consecutive >=3x Whisper n-gram loops (1..max_ngram) to 1 occurrence."""
    if not text or max_ngram < 1:
        return text or ""
    parts = _TOKEN_SPLIT_RE.split(str(text))
    lead_ws = ""
    trail_ws = ""
    if parts and parts[0] == "":
        if len(parts) > 1:
            lead_ws = parts[1]
            parts = parts[2:]
        else:
            return str(text)
    if parts and parts[-1] == "":
        if len(parts) > 1:
            trail_ws = parts[-2]
            parts = parts[:-2]
        else:
            return lead_ws

    words = parts[0::2]
    seps = parts[1::2]
    if not words:
        return str(text)

    limit = max(1, int(max_ngram))
    while True:
        any_changed = False
        for ngram_len in range(1, limit + 1):
            words, seps, changed = _collapse_ngram_once(words, seps, ngram_len)
            if changed:
                any_changed = True
                break
        if not any_changed:
            break

    rebuilt: list[str] = [lead_ws] if lead_ws else []
    for pos, word in enumerate(words):
        rebuilt.append(word)
        if pos < len(seps):
            rebuilt.append(seps[pos])
    if trail_ws:
        rebuilt.append(trail_ws)
    return "".join(rebuilt)


def postprocess_dictation_text(
    text: str,
    *,
    spoken_punctuation: bool = True,
    dedup: bool = True,
) -> str:
    """Normalize, convert spoken punctuation, collapse Whisper loops, and clean spacing."""
    out = normalize_bangla_dictation(text)
    if not out:
        return ""
    if spoken_punctuation:
        out = apply_spoken_punctuation(out)
    if dedup:
        out = collapse_repetitions(out)
    return _clean_punctuation_spacing(out)


__all__ = [
    "apply_spoken_punctuation",
    "canonicalize_bangla_unicode",
    "collapse_repetitions",
    "normalize_bangla_dictation",
    "postprocess_dictation_text",
]
