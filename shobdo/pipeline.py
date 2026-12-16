"""Cross-modality offline ShobdoPipeline chaining Ear -> Sense -> Voice and Read -> Sense -> Voice."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
import re, unicodedata
from typing import Any

from shobdo_ear import route_to_sense_mode
from shobdo_read.postprocess import should_route_to_sense_fix
from shobdo_read.vocab import is_valid_bengali_nfc

_DEPENDENT_MARKS = frozenset("\u09bc\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09cd\u09d7")
_SPECIAL_TAG_RE = re.compile(r"<[a-z][a-z0-9_]{0,15}>|\[[A-Za-z][A-Za-z0-9_-]{1,20}\]")
_AUTHENTIC_LATIN_TOKEN_RE = re.compile(r"(?<![A-Za-z\u0980-\u09ff])[A-Za-z]{2,}(?![A-Za-z\u0980-\u09ff])")

def _normalize_nfc_bangla(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    if "\u09bc" in s: s = s.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
    return " ".join(s.split())

def _levenshtein(a: str, b: str) -> int:
    if a == b: return 0
    if len(a) < len(b): a, b = b, a
    if not b: return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1): dp[j], prev = (prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])), dp[j]
    return dp[-1]

def _max_consecutive_ngram_run(words: list[str], n: int) -> dict[tuple[str, ...], int]:
    if len(words) < n: return {}
    best: dict[tuple[str, ...], int] = {}; limit = len(words) - n + 1
    for offset in range(n):
        idx = offset
        while idx < limit:
            ng, run, nxt = tuple(words[idx : idx + n]), 1, idx + n
            while nxt < limit and tuple(words[nxt : nxt + n]) == ng: run += 1; nxt += n
            if run > best.get(ng, 0): best[ng] = run
            idx = nxt
    return best

def _has_char_or_subword_loop(raw_norm: str, fixed_norm: str, max_repeats: int) -> bool:
    for idx in range(len(fixed_norm) - 1):
        if (ch := fixed_norm[idx]) in _DEPENDENT_MARKS and fixed_norm[idx + 1] == ch and (ch + ch) not in raw_norm: return True
    run = 1
    for idx in range(1, len(fixed_norm)):
        run = (run + 1) if fixed_norm[idx] == fixed_norm[idx - 1] else 1
        if run >= 4 and (fixed_norm[idx] * 4) not in raw_norm: return True
    min_rep = max(3, max_repeats)
    for tok in fixed_norm.split():
        for k in range(2, min(12, len(tok) // min_rep) + 1):
            for start in range(0, len(tok) - k * min_rep + 1):
                if tok.startswith(rep := tok[start : start + k] * min_rep, start) and rep not in raw_norm: return True
    return False

def _has_degenerate_repetition(raw_norm: str, fixed_norm: str, max_ngram_repeats: int = 3) -> bool:
    if _has_char_or_subword_loop(raw_norm, fixed_norm, max_ngram_repeats): return True
    fw, rw = fixed_norm.split(), raw_norm.split()
    if len(fw) < 3: return False
    for n in (1, 2, 3, 4):
        if len(fw) >= n * 2 and any(cnt >= (max_ngram_repeats if n <= 2 else 2) and cnt > _max_consecutive_ngram_run(rw, n).get(ng, 0) for ng, cnt in _max_consecutive_ngram_run(fw, n).items()):
            return True
    return any(len(fw) >= n * max_ngram_repeats and any(cnt >= max_ngram_repeats and cnt > Counter(tuple(rw[i : i + n]) for i in range(len(rw) - n + 1)).get(ng, 0) for ng, cnt in Counter(tuple(fw[i : i + n]) for i in range(len(fw) - n + 1)).items()) for n in (2, 3, 4))

def _script_counts(text: str) -> tuple[int, int, int]:
    bn = lat = oth = 0
    for ch in text:
        if "\u0980" <= ch <= "\u09ff": bn += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"): lat += 1
        elif ch.isalpha(): oth += 1
    return bn, lat, oth

def _has_spurious_script_switch(raw_norm: str, fixed_norm: str, max_spurious_latin_ratio: float = 0.0) -> bool:
    raw_tags = set(_SPECIAL_TAG_RE.findall(raw_norm))
    if any(t not in raw_tags for t in _SPECIAL_TAG_RE.findall(fixed_norm)): return True
    r_bn, r_lat, r_oth = _script_counts(raw_norm); f_bn, f_lat, f_oth = _script_counts(fixed_norm)
    if f_oth > r_oth: return True
    return r_bn > 0 and r_lat == 0 and (f_bn == 0 or (f_lat > 0 and (f_lat / float(max(f_bn + f_lat, 1))) > max_spurious_latin_ratio))

def _extract_latin_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in _AUTHENTIC_LATIN_TOKEN_RE.findall(_SPECIAL_TAG_RE.sub(" ", text))]

def _has_deleted_latin_token(raw_norm: str, fixed_norm: str) -> bool:
    if not (raw_toks := _extract_latin_tokens(raw_norm)): return False
    if not (fixed_toks := _extract_latin_tokens(fixed_norm)): return True
    fc, un_r = Counter(fixed_toks), []
    for tok in raw_toks:
        if fc.get(tok, 0) > 0: fc[tok] -= 1
        else: un_r.append(tok)
    if not un_r: return False
    if not (un_f := [t for t in fixed_toks if fc.get(t, 0) > 0 and not fc.__setitem__(t, fc[t] - 1)]): return True
    if "".join(un_r) == "".join(un_f): return False
    used = [False] * len(un_f)
    for rt in un_r:
        if not (cands := [(d, j) for j, ft in enumerate(un_f) if not used[j] and (d := _levenshtein(rt, ft)) <= 2 and d * 5 <= max(len(rt), len(ft)) * 2]): return True
        used[min(cands)[1]] = True
    return False

@dataclass(frozen=True)
class RepairDecision:
    text: str
    accepted: bool
    bypassed: bool
    reason: str
    edit_ratio: float
    length_ratio: float
    confidence: float | None = None

@dataclass(frozen=True)
class CalibratedRepairGuard:
    """Pure-Python selective edit-guarded calibration layer for Ear->Sense and Read->Sense chains."""
    conf_threshold: float = 0.90
    max_edit_ratio: float = 0.20
    min_length_ratio: float = 0.75
    max_length_ratio: float = 1.30
    max_ngram_repeats: int = 3
    max_spurious_latin_ratio: float = 0.0
    require_valid_nfc: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.conf_threshold) <= 1.0): raise ValueError(f"conf_threshold must be in [0, 1], got {self.conf_threshold!r}")
        if float(self.max_edit_ratio) < 0.0: raise ValueError(f"max_edit_ratio must be >= 0, got {self.max_edit_ratio!r}")
        if not (0.0 < float(self.min_length_ratio) <= float(self.max_length_ratio)): raise ValueError(f"length ratio bounds must satisfy 0 < min <= max, got [{self.min_length_ratio}, {self.max_length_ratio}]")
        if int(self.max_ngram_repeats) < 2: raise ValueError(f"max_ngram_repeats must be >= 2, got {self.max_ngram_repeats!r}")

    @classmethod
    def for_ocr(cls, conf_threshold: float = 0.92, max_edit_ratio: float = 0.18, **kwargs: Any) -> CalibratedRepairGuard: return cls(conf_threshold=conf_threshold, max_edit_ratio=max_edit_ratio, **kwargs)
    @classmethod
    def for_asr(cls, conf_threshold: float = 0.85, max_edit_ratio: float = 0.22, **kwargs: Any) -> CalibratedRepairGuard: return cls(conf_threshold=conf_threshold, max_edit_ratio=max_edit_ratio, **kwargs)

    def should_route(self, raw_text: str, confidence: float | None = None) -> bool:
        if not str(raw_text or "").strip(): return False
        if self.require_valid_nfc and not is_valid_bengali_nfc(raw_text): return True
        return True if confidence is None else float(confidence) < float(self.conf_threshold)

    def evaluate_rewrite(self, raw_text: str, candidate_text: str, confidence: float | None = None) -> RepairDecision:
        raw_norm, fixed_norm = _normalize_nfc_bangla(raw_text), _normalize_nfc_bangla(candidate_text)
        if not raw_norm: return RepairDecision("", False, True, "empty_input", 0.0, 1.0, confidence)
        if not fixed_norm: return RepairDecision(raw_text, False, False, "empty_rewrite", 1.0, 0.0, confidence)
        denom = float(max(len(raw_norm), 1)); lr, er = len(fixed_norm) / denom, _levenshtein(raw_norm, fixed_norm) / denom
        if fixed_norm == raw_norm: return RepairDecision(fixed_norm, True, False, "identity", 0.0, 1.0, confidence)
        rej = lambda reason: RepairDecision(raw_text, False, False, reason, round(er, 6), round(lr, 6), confidence)
        if _has_degenerate_repetition(raw_norm, fixed_norm, max_ngram_repeats=self.max_ngram_repeats): return rej("degenerate_repetition")
        if _has_spurious_script_switch(raw_norm, fixed_norm, max_spurious_latin_ratio=self.max_spurious_latin_ratio): return rej("spurious_script_switch")
        if _has_deleted_latin_token(raw_norm, fixed_norm): return rej("latin_token_deleted")
        if self.require_valid_nfc and is_valid_bengali_nfc(raw_norm) and not is_valid_bengali_nfc(fixed_norm): return rej("invalid_bengali_nfc")
        if lr < self.min_length_ratio or lr > self.max_length_ratio: return rej("length_ratio_out_of_bounds")
        if er > self.max_edit_ratio: return rej("edit_ratio_exceeded")
        return RepairDecision(candidate_text, True, False, "accepted", round(er, 6), round(lr, 6), confidence)

    def repair(self, raw_text: str, repair_fn: Callable[[str], str], confidence: float | None = None, *, force_sense: bool = False) -> RepairDecision:
        if not str(raw_text or "").strip(): return RepairDecision("", False, True, "empty_input", 0.0, 1.0, confidence)
        if not force_sense and not self.should_route(raw_text, confidence=confidence): return RepairDecision(raw_text, False, True, "high_confidence_bypass", 0.0, 1.0, confidence)
        return self.evaluate_rewrite(raw_text, repair_fn(raw_text), confidence=confidence)

class ShobdoPipeline:
    """Composable offline 4-modality pipeline (zero top-level heavy deps)."""
    def __init__(self, voice: Any = None, sense: Any = None, ear: Any = None, read: Any = None, repair_guard: CalibratedRepairGuard | None = None):
        self.voice, self.sense, self.ear, self.read, self.repair_guard = voice, sense, ear, read, repair_guard

    def _default_sample_rate(self) -> int:
        return int(m["sample_rate"]) if isinstance(m := getattr(self.voice, "meta", None), dict) and "sample_rate" in m else 24000

    def speech_to_speech(self, pcm, sample_rate: int = 16000, sense_mode: str | None = "<mix>", voice: str = "female", speed: float = 1.0, repair_guard: CalibratedRepairGuard | None = None, ear_confidence: float | None = None) -> dict[str, Any]:
        if self.ear is None or self.voice is None: raise ValueError("speech_to_speech requires ear and voice engines")
        ear_text = self.ear.transcribe(pcm, sample_rate=sample_rate)
        if not str(ear_text or "").strip(): return {"ear_text": "", "sense_text": "", "audio": [], "sample_rate": self._default_sample_rate()}
        guard, decision = (repair_guard if repair_guard is not None else self.repair_guard), None
        if self.sense is not None and sense_mode:
            eff_mode = route_to_sense_mode(ear_text) if (sense_mode == "auto" and not hasattr(self.sense, "dialect_hint")) else sense_mode
            if guard is not None:
                decision = guard.repair(ear_text, lambda txt: self.sense.run(txt, mode=eff_mode), confidence=ear_confidence if ear_confidence is not None else getattr(self.ear, "last_confidence", None))
                sense_text = decision.text
            else: sense_text = self.sense.run(ear_text, mode=eff_mode)
        else: sense_text = ear_text
        extra = {"repair_decision": asdict(decision)} if decision else {}
        if not str(sense_text or "").strip(): return {"ear_text": ear_text, "sense_text": "", "audio": [], "sample_rate": self._default_sample_rate(), **extra}
        audio, sr = self.voice.speak(sense_text, voice=voice, speed=speed)
        return {"ear_text": ear_text, "sense_text": sense_text, "audio": audio, "sample_rate": sr, **extra}

    def image_to_speech(self, image_bytes, sense_mode: str | None = "<fix>", conf_threshold: float = 0.92, voice: str = "female", speed: float = 1.0, force_sense: bool = False, repair_guard: CalibratedRepairGuard | None = None) -> dict[str, Any]:
        if self.read is None or self.voice is None: raise ValueError("image_to_speech requires read and voice engines")
        lines = self.read.read_image(image_bytes); non_empty = [item for item in lines if item.get("text")]; joined = " ".join(item["text"] for item in non_empty)
        guard, decisions = (repair_guard if repair_guard is not None else self.repair_guard), None
        if guard is not None:
            if self.sense is not None and bool(sense_mode) and non_empty:
                decisions, parts = [], []
                for it in non_empty:
                    dec = guard.repair(str(it["text"]), lambda txt: self.sense.run(txt, mode=sense_mode), confidence=float(it["conf"]) if it.get("conf") is not None else None, force_sense=force_sense)
                    decisions.append(dec)
                    if str(dec.text or "").strip(): parts.append(dec.text)
                final_text = " ".join(parts)
            else: final_text = joined
        else:
            needs_fix = any(should_route_to_sense_fix(str(it.get("text", "")), float(it.get("conf", 1.0)), threshold=conf_threshold) for it in non_empty)
            final_text = self.sense.run(joined, mode=sense_mode) if (self.sense is not None and bool(sense_mode) and bool(joined) and (needs_fix or force_sense)) else joined
        extra = ({} if decisions is None else {"repair_decisions": [asdict(d) for d in decisions], **({"repair_decision": asdict(decisions[0])} if len(decisions) == 1 else {})})
        if not str(final_text or "").strip(): return {"lines": lines, "raw_text": joined, "text": "", "audio": [], "sample_rate": self._default_sample_rate(), **extra}
        audio, sr = self.voice.speak(final_text, voice=voice, speed=speed)
        return {"lines": lines, "raw_text": joined, "text": final_text, "audio": audio, "sample_rate": sr, **extra}

    def text_to_speech(self, text: str, sense_mode: str | None = None, voice: str = "female", speed: float = 1.0) -> dict[str, Any]:
        if self.voice is None: raise ValueError("text_to_speech requires a voice engine")
        out_text = self.sense.run(text, mode=sense_mode) if (self.sense is not None and sense_mode) else text
        audio, sr = self.voice.speak(out_text, voice=voice, speed=speed)
        return {"text": out_text, "audio": audio, "sample_rate": sr}

__all__ = ["CalibratedRepairGuard", "RepairDecision", "ShobdoPipeline"]
