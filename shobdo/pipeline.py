"""Cross-modality offline ShobdoPipeline chaining Ear -> Sense -> Voice and Read -> Sense -> Voice."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
import re
from typing import Any
import unicodedata

from shobdo_ear import route_to_sense_mode
from shobdo_read.postprocess import should_route_to_sense_fix
from shobdo_read.vocab import is_valid_bengali_nfc

_DEPENDENT_MARKS = frozenset("\u09bc\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09cd\u09d7")
_SPECIAL_TAG_RE = re.compile(r"<[a-z][a-z0-9_]{0,15}>|\[[A-Za-z][A-Za-z0-9_-]{1,20}\]")
_AUTHENTIC_LATIN_TOKEN_RE = re.compile(r"(?<![A-Za-z\u0980-\u09ff])[A-Za-z]{2,}(?![A-Za-z\u0980-\u09ff])")


def _normalize_nfc_bangla(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    if "\u09bc" in s:
        s = s.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
    return " ".join(s.split())


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            dp[j], prev = (prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])), dp[j]
    return dp[-1]


def _max_consecutive_ngram_run(words: list[str], n: int) -> dict[tuple[str, ...], int]:
    if len(words) < n:
        return {}
    best: dict[tuple[str, ...], int] = {}
    limit = len(words) - n + 1
    for offset in range(n):
        idx = offset
        while idx < limit:
            ng = tuple(words[idx : idx + n])
            run = 1
            nxt = idx + n
            while nxt < limit and tuple(words[nxt : nxt + n]) == ng:
                run += 1
                nxt += n
            if run > best.get(ng, 0):
                best[ng] = run
            idx = nxt
    return best


def _has_char_or_subword_loop(raw_norm: str, fixed_norm: str, max_repeats: int) -> bool:
    # 1. Newly introduced consecutive Bengali dependent marks (e.g., double kar/hasanta like "ূূ" or "্্")
    for idx in range(len(fixed_norm) - 1):
        ch = fixed_norm[idx]
        if ch in _DEPENDENT_MARKS and fixed_norm[idx + 1] == ch:
            pair = ch + ch
            if pair not in raw_norm:
                return True

    # 2. Same character repeated >= 4 times back-to-back (e.g., "<<<<", "আআআআ") when not in raw
    run = 1
    for idx in range(1, len(fixed_norm)):
        if fixed_norm[idx] == fixed_norm[idx - 1]:
            run += 1
            if run >= 4:
                chunk = fixed_norm[idx] * 4
                if chunk not in raw_norm:
                    return True
        else:
            run = 1

    # 3. No-space subword period loop inside a single token (e.g., "কাকাকাকা" / "বাংলাবাংলাবাংলা")
    min_rep = max(3, max_repeats)
    for tok in fixed_norm.split():
        t_len = len(tok)
        max_k = min(12, t_len // min_rep)
        for k in range(2, max_k + 1):
            for start in range(0, t_len - k * min_rep + 1):
                unit = tok[start : start + k]
                rep_block = unit * min_rep
                if tok.startswith(rep_block, start) and rep_block not in raw_norm:
                    return True
    return False


def _has_degenerate_repetition(raw_norm: str, fixed_norm: str, max_ngram_repeats: int = 3) -> bool:
    if _has_char_or_subword_loop(raw_norm, fixed_norm, max_ngram_repeats):
        return True
    f_words = fixed_norm.split()
    r_words = raw_norm.split()
    if len(f_words) < 3:
        return False

    # Consecutive word n-gram runs: allow natural 2x Bengali reduplication (n=1), reject >=3x (n=1,2) or >=2x (n=3,4)
    for n in (1, 2, 3, 4):
        if len(f_words) < n * 2:
            continue
        req_run = max_ngram_repeats if n <= 2 else 2
        f_runs = _max_consecutive_ngram_run(f_words, n)
        r_runs = _max_consecutive_ngram_run(r_words, n)
        for ng, cnt in f_runs.items():
            if cnt >= req_run and cnt > r_runs.get(ng, 0):
                return True

    # Non-consecutive n-gram explosion (n >= 2) introduced by decoder looping
    for n in (2, 3, 4):
        if len(f_words) < n * max_ngram_repeats:
            continue
        f_counts = Counter(tuple(f_words[i : i + n]) for i in range(len(f_words) - n + 1))
        r_counts = Counter(tuple(r_words[i : i + n]) for i in range(len(r_words) - n + 1))
        for ng, cnt in f_counts.items():
            if cnt >= max_ngram_repeats and cnt > r_counts.get(ng, 0):
                return True
    return False


def _script_counts(text: str) -> tuple[int, int, int]:
    bn = latin = other = 0
    for ch in text:
        if "\u0980" <= ch <= "\u09ff":
            bn += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin += 1
        elif ch.isalpha():
            other += 1
    return bn, latin, other


def _has_spurious_script_switch(raw_norm: str, fixed_norm: str, max_spurious_latin_ratio: float = 0.0) -> bool:
    raw_tags = set(_SPECIAL_TAG_RE.findall(raw_norm))
    for tag in _SPECIAL_TAG_RE.findall(fixed_norm):
        if tag not in raw_tags:
            return True

    r_bn, r_lat, r_oth = _script_counts(raw_norm)
    f_bn, f_lat, f_oth = _script_counts(fixed_norm)
    if f_oth > r_oth:
        return True
    if r_bn > 0 and r_lat == 0:
        if f_bn == 0:
            return True
        if f_lat > 0:
            lat_ratio = f_lat / float(max(f_bn + f_lat, 1))
            if lat_ratio > max_spurious_latin_ratio:
                return True
    return False


def _extract_latin_tokens(text: str) -> list[str]:
    stripped = _SPECIAL_TAG_RE.sub(" ", text)
    return [tok.lower() for tok in _AUTHENTIC_LATIN_TOKEN_RE.findall(stripped)]


def _has_deleted_latin_token(raw_norm: str, fixed_norm: str) -> bool:
    raw_tokens = _extract_latin_tokens(raw_norm)
    if not raw_tokens:
        return False
    fixed_tokens = _extract_latin_tokens(fixed_norm)
    if not fixed_tokens:
        return True

    fixed_counts = Counter(fixed_tokens)
    unmatched_raw: list[str] = []
    for tok in raw_tokens:
        if fixed_counts.get(tok, 0) > 0:
            fixed_counts[tok] -= 1
        else:
            unmatched_raw.append(tok)
    if not unmatched_raw:
        return False

    unmatched_fixed: list[str] = []
    for tok in fixed_tokens:
        if fixed_counts.get(tok, 0) > 0:
            unmatched_fixed.append(tok)
            fixed_counts[tok] -= 1
    if not unmatched_fixed:
        return True

    # Allow hyphen/space merge or split of identical Latin letter streams (e.g. Wi-Fi <-> WiFi)
    if "".join(unmatched_raw) == "".join(unmatched_fixed):
        return False

    # Allow close spelling repairs on an existing Latin token (<=2 edits and <=40% of token length)
    used_fixed = [False] * len(unmatched_fixed)
    for r_tok in unmatched_raw:
        best_idx = -1
        best_dist = 10**9
        for j, f_tok in enumerate(unmatched_fixed):
            if used_fixed[j]:
                continue
            d = _levenshtein(r_tok, f_tok)
            max_len = max(len(r_tok), len(f_tok))
            if d <= 2 and d * 5 <= max_len * 2 and d < best_dist:
                best_dist = d
                best_idx = j
        if best_idx < 0:
            return True
        used_fixed[best_idx] = True
    return False


@dataclass(frozen=True)
class RepairDecision:
    """Outcome of CalibratedRepairGuard evaluation for a single transcript/line."""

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
        if not (0.0 <= float(self.conf_threshold) <= 1.0):
            raise ValueError(f"conf_threshold must be in [0, 1], got {self.conf_threshold!r}")
        if float(self.max_edit_ratio) < 0.0:
            raise ValueError(f"max_edit_ratio must be >= 0, got {self.max_edit_ratio!r}")
        if not (0.0 < float(self.min_length_ratio) <= float(self.max_length_ratio)):
            raise ValueError(
                f"length ratio bounds must satisfy 0 < min <= max, got [{self.min_length_ratio}, {self.max_length_ratio}]"
            )
        if int(self.max_ngram_repeats) < 2:
            raise ValueError(f"max_ngram_repeats must be >= 2, got {self.max_ngram_repeats!r}")

    @classmethod
    def for_ocr(cls, conf_threshold: float = 0.92, max_edit_ratio: float = 0.18, **kwargs: Any) -> CalibratedRepairGuard:
        """Recommended calibrated guard preset for Read -> Sense <fix>."""
        return cls(conf_threshold=conf_threshold, max_edit_ratio=max_edit_ratio, **kwargs)

    @classmethod
    def for_asr(cls, conf_threshold: float = 0.85, max_edit_ratio: float = 0.22, **kwargs: Any) -> CalibratedRepairGuard:
        """Recommended calibrated guard preset for Ear -> Sense <fix>."""
        return cls(conf_threshold=conf_threshold, max_edit_ratio=max_edit_ratio, **kwargs)

    def should_route(self, raw_text: str, confidence: float | None = None) -> bool:
        """Return False to bypass Sense at 0 ms overhead when confidence is high and NFC is valid."""
        if not str(raw_text or "").strip():
            return False
        if self.require_valid_nfc and not is_valid_bengali_nfc(raw_text):
            return True
        if confidence is None:
            return True
        return float(confidence) < float(self.conf_threshold)

    def evaluate_rewrite(
        self,
        raw_text: str,
        candidate_text: str,
        confidence: float | None = None,
    ) -> RepairDecision:
        """Accept or reject a Sense rewrite using repetition, script, length-ratio, and Levenshtein guardrails."""
        raw_norm = _normalize_nfc_bangla(raw_text)
        fixed_norm = _normalize_nfc_bangla(candidate_text)
        if not raw_norm:
            return RepairDecision("", False, True, "empty_input", 0.0, 1.0, confidence)
        if not fixed_norm:
            return RepairDecision(raw_text, False, False, "empty_rewrite", 1.0, 0.0, confidence)

        denom = float(max(len(raw_norm), 1))
        length_ratio = len(fixed_norm) / denom
        edit_ratio = _levenshtein(raw_norm, fixed_norm) / denom

        if fixed_norm == raw_norm:
            return RepairDecision(fixed_norm, True, False, "identity", 0.0, 1.0, confidence)
        if _has_degenerate_repetition(raw_norm, fixed_norm, max_ngram_repeats=self.max_ngram_repeats):
            return RepairDecision(raw_text, False, False, "degenerate_repetition", round(edit_ratio, 6), round(length_ratio, 6), confidence)
        if _has_spurious_script_switch(raw_norm, fixed_norm, max_spurious_latin_ratio=self.max_spurious_latin_ratio):
            return RepairDecision(raw_text, False, False, "spurious_script_switch", round(edit_ratio, 6), round(length_ratio, 6), confidence)
        if _has_deleted_latin_token(raw_norm, fixed_norm):
            return RepairDecision(raw_text, False, False, "latin_token_deleted", round(edit_ratio, 6), round(length_ratio, 6), confidence)
        if self.require_valid_nfc and is_valid_bengali_nfc(raw_norm) and not is_valid_bengali_nfc(fixed_norm):
            return RepairDecision(raw_text, False, False, "invalid_bengali_nfc", round(edit_ratio, 6), round(length_ratio, 6), confidence)
        if length_ratio < self.min_length_ratio or length_ratio > self.max_length_ratio:
            return RepairDecision(raw_text, False, False, "length_ratio_out_of_bounds", round(edit_ratio, 6), round(length_ratio, 6), confidence)
        if edit_ratio > self.max_edit_ratio:
            return RepairDecision(raw_text, False, False, "edit_ratio_exceeded", round(edit_ratio, 6), round(length_ratio, 6), confidence)

        return RepairDecision(candidate_text, True, False, "accepted", round(edit_ratio, 6), round(length_ratio, 6), confidence)

    def repair(
        self,
        raw_text: str,
        repair_fn: Callable[[str], str],
        confidence: float | None = None,
        *,
        force_sense: bool = False,
    ) -> RepairDecision:
        """End-to-end gated repair: bypass high-confidence valid NFC at 0 ms, else run and guard Sense."""
        if not str(raw_text or "").strip():
            return RepairDecision("", False, True, "empty_input", 0.0, 1.0, confidence)
        if not force_sense and not self.should_route(raw_text, confidence=confidence):
            return RepairDecision(raw_text, False, True, "high_confidence_bypass", 0.0, 1.0, confidence)
        candidate = repair_fn(raw_text)
        return self.evaluate_rewrite(raw_text, candidate, confidence=confidence)


class ShobdoPipeline:
    """Composable offline 4-modality pipeline (zero top-level heavy deps)."""

    def __init__(
        self,
        voice: Any = None,
        sense: Any = None,
        ear: Any = None,
        read: Any = None,
        repair_guard: CalibratedRepairGuard | None = None,
    ):
        self.voice = voice
        self.sense = sense
        self.ear = ear
        self.read = read
        self.repair_guard = repair_guard

    def _default_sample_rate(self) -> int:
        meta = getattr(self.voice, "meta", None)
        if isinstance(meta, dict) and "sample_rate" in meta:
            return int(meta["sample_rate"])
        return 24000

    def speech_to_speech(
        self,
        pcm,
        sample_rate: int = 16000,
        sense_mode: str | None = "<mix>",
        voice: str = "female",
        speed: float = 1.0,
        repair_guard: CalibratedRepairGuard | None = None,
        ear_confidence: float | None = None,
    ) -> dict[str, Any]:
        if self.ear is None or self.voice is None:
            raise ValueError("speech_to_speech requires ear and voice engines")
        ear_text = self.ear.transcribe(pcm, sample_rate=sample_rate)
        if not str(ear_text or "").strip():
            return {
                "ear_text": "",
                "sense_text": "",
                "audio": [],
                "sample_rate": self._default_sample_rate(),
            }
        guard = repair_guard if repair_guard is not None else self.repair_guard
        decision: RepairDecision | None = None
        if self.sense is not None and sense_mode:
            eff_mode = (
                route_to_sense_mode(ear_text)
                if sense_mode == "auto" and not hasattr(self.sense, "dialect_hint")
                else sense_mode
            )
            if guard is not None:
                conf = ear_confidence if ear_confidence is not None else getattr(self.ear, "last_confidence", None)
                decision = guard.repair(ear_text, lambda txt: self.sense.run(txt, mode=eff_mode), confidence=conf)
                sense_text = decision.text
            else:
                sense_text = self.sense.run(ear_text, mode=eff_mode)
        else:
            sense_text = ear_text
        if not str(sense_text or "").strip():
            out_empty: dict[str, Any] = {
                "ear_text": ear_text,
                "sense_text": "",
                "audio": [],
                "sample_rate": self._default_sample_rate(),
            }
            if decision is not None:
                out_empty["repair_decision"] = asdict(decision)
            return out_empty
        audio, sr = self.voice.speak(sense_text, voice=voice, speed=speed)
        result: dict[str, Any] = {
            "ear_text": ear_text,
            "sense_text": sense_text,
            "audio": audio,
            "sample_rate": sr,
        }
        if decision is not None:
            result["repair_decision"] = asdict(decision)
        return result

    def image_to_speech(
        self,
        image_bytes,
        sense_mode: str | None = "<fix>",
        conf_threshold: float = 0.92,
        voice: str = "female",
        speed: float = 1.0,
        force_sense: bool = False,
        repair_guard: CalibratedRepairGuard | None = None,
    ) -> dict[str, Any]:
        if self.read is None or self.voice is None:
            raise ValueError("image_to_speech requires read and voice engines")
        lines = self.read.read_image(image_bytes)
        non_empty_lines = [item for item in lines if item.get("text")]
        joined = " ".join(item["text"] for item in non_empty_lines)
        guard = repair_guard if repair_guard is not None else self.repair_guard
        decisions: list[RepairDecision] | None = None

        if guard is not None:
            if self.sense is not None and bool(sense_mode) and non_empty_lines:
                decisions = []
                repaired_parts: list[str] = []
                for item in non_empty_lines:
                    line_txt = str(item["text"])
                    line_conf = float(item["conf"]) if "conf" in item and item["conf"] is not None else None
                    dec = guard.repair(
                        line_txt,
                        lambda txt: self.sense.run(txt, mode=sense_mode),
                        confidence=line_conf,
                        force_sense=force_sense,
                    )
                    decisions.append(dec)
                    if str(dec.text or "").strip():
                        repaired_parts.append(dec.text)
                final_text = " ".join(repaired_parts)
            else:
                final_text = joined
        else:
            needs_fix = any(
                should_route_to_sense_fix(str(item.get("text", "")), float(item.get("conf", 1.0)), threshold=conf_threshold)
                for item in non_empty_lines
            )
            use_sense = self.sense is not None and bool(sense_mode) and bool(joined) and (needs_fix or force_sense)
            final_text = self.sense.run(joined, mode=sense_mode) if use_sense else joined

        if not str(final_text or "").strip():
            out_empty: dict[str, Any] = {
                "lines": lines,
                "raw_text": joined,
                "text": "",
                "audio": [],
                "sample_rate": self._default_sample_rate(),
            }
            if decisions is not None:
                out_empty["repair_decisions"] = [asdict(d) for d in decisions]
            return out_empty
        audio, sr = self.voice.speak(final_text, voice=voice, speed=speed)
        result: dict[str, Any] = {
            "lines": lines,
            "raw_text": joined,
            "text": final_text,
            "audio": audio,
            "sample_rate": sr,
        }
        if decisions is not None:
            result["repair_decisions"] = [asdict(d) for d in decisions]
            if len(decisions) == 1:
                result["repair_decision"] = asdict(decisions[0])
        return result

    def text_to_speech(
        self,
        text: str,
        sense_mode: str | None = None,
        voice: str = "female",
        speed: float = 1.0,
    ) -> dict[str, Any]:
        if self.voice is None:
            raise ValueError("text_to_speech requires a voice engine")
        out_text = self.sense.run(text, mode=sense_mode) if (self.sense is not None and sense_mode) else text
        audio, sr = self.voice.speak(out_text, voice=voice, speed=speed)
        return {"text": out_text, "audio": audio, "sample_rate": sr}


__all__ = ["CalibratedRepairGuard", "RepairDecision", "ShobdoPipeline"]
