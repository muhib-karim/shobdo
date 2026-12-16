"""ONNX Runtime + zero-dep pure-Python lexical/Unicode runtime for Shobdo Vibe v1.0.

License: Apache-2.0.
Zero top-level heavy dependencies (`numpy`/`onnxruntime` imported lazily only when ONNX weights exist).
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import re
import time
from typing import Any
import unicodedata

from shobdo_vibe.config import (
    EMOTION_LABELS,
    REGISTER_LABELS,
    SENTIMENT_LABELS,
    VibeConfig,
    encode_vibe_text,
    sigmoid_py,
    softmax_py,
    urgency_to_label,
)

_NEGATION_TOKENS = frozenset({
    "না", "নাই", "নেই", "নয়", "নহে", "নয়", "নি",
    "na", "nai", "nei", "noy", "not", "no", "never", "dont", "don't", "didnt", "didn't",
    "isnt", "isn't", "cant", "can't", "wont", "won't", "nothing", "neither", "hardly",
})

_POS_CUES: tuple[tuple[str, float], ...] = (
    ("অসাধারণ", 1.8), ("দারুণ", 1.6), ("চমৎকার", 1.7), ("ভালো", 1.3), ("ভাল", 1.2),
    ("সুন্দর", 1.4), ("খুশি", 1.5), ("আনন্দ", 1.5), ("ধন্যবাদ", 1.4), ("প্রশংসা", 1.3),
    ("সফল", 1.4), ("উন্নতি", 1.2), ("ভালোবাসি", 1.7), ("পছন্দ", 1.2), ("মজাদার", 1.3),
    ("স্বস্তি", 1.3), ("উত্তম", 1.4), ("সেরা", 1.5), ("শান্তি", 1.2), ("আশীর্বাদ", 1.3),
    ("ভালা", 1.2),
    ("bhalo", 1.3), ("valo", 1.3), ("sundor", 1.4), ("darun", 1.6), ("osadharon", 1.8),
    ("khushi", 1.5), ("dhonnobad", 1.4), ("bhalobashi", 1.7), ("valobashi", 1.7),
    ("moza", 1.2), ("moja", 1.2), ("pochondo", 1.2), ("shera", 1.4), ("super", 1.3),
    ("good", 1.2), ("great", 1.5), ("awesome", 1.6), ("excellent", 1.7), ("love", 1.6),
    ("happy", 1.5), ("nice", 1.2), ("best", 1.5), ("wonderful", 1.6), ("amazing", 1.6),
    ("thank", 1.2), ("thanks", 1.3), ("helpful", 1.3), ("clean", 1.0), ("success", 1.3),
)

_NEG_CUES: tuple[tuple[str, float], ...] = (
    ("খারাপ", 1.6), ("বাজে", 1.6), ("ভয়ানক", 1.8), ("ভয়ানক", 1.8), ("বিরক্ত", 1.5),
    ("রাগ", 1.4), ("দুঃখ", 1.5), ("কষ্ট", 1.5), ("হতাশ", 1.6), ("ব্যর্থ", 1.6),
    ("সমস্যা", 1.2), ("বিপদ", 1.6), ("ভুল", 1.1), ("নষ্ট", 1.5), ("ঘৃণা", 1.8),
    ("অসহ্য", 1.7), ("বমি", 1.6), ("জঘন্য", 1.9), ("কান্না", 1.4), ("অপমান", 1.5),
    ("ভয়", 1.4), ("ভয়", 1.4), ("দুর্নীতি", 1.6), ("মিথ্যা", 1.4), ("ক্ষতি", 1.4),
    ("আগুন", 1.4), ("আতঙ্ক", 1.5), ("দুর্ঘটনা", 1.6), ("অ্যাম্বুলেন্স", 1.1),
    ("kharap", 1.6), ("baje", 1.6), ("kosto", 1.5), ("dukkho", 1.5), ("rag", 1.4),
    ("birokto", 1.5), ("hotash", 1.6), ("noshto", 1.5), ("ghrina", 1.8), ("jhogonno", 1.8),
    ("bad", 1.4), ("terrible", 1.8), ("awful", 1.8), ("horrible", 1.8), ("worst", 1.7),
    ("hate", 1.7), ("angry", 1.5), ("sad", 1.5), ("disgusting", 1.8), ("broken", 1.4),
    ("fail", 1.5), ("failed", 1.5), ("useless", 1.6), ("scam", 1.7), ("fraud", 1.7),
    ("problem", 1.1), ("pain", 1.3), ("afraid", 1.4), ("fear", 1.4),
)

_EMOTION_CUES: dict[str, tuple[tuple[str, float], ...]] = {
    "joy": (
        ("খুশি", 2.0), ("আনন্দ", 2.0), ("দারুণ", 1.5), ("হাসি", 1.5), ("উৎসব", 1.5),
        ("ভালোবাসি", 1.6), ("সফল", 1.4), ("অভিনন্দন", 1.8), ("শুকরিয়া", 1.6),
        ("khushi", 2.0), ("anondo", 2.0), ("happy", 1.9), ("joy", 2.0), ("excited", 1.7),
        ("delighted", 1.8), ("cheerful", 1.6), ("congrats", 1.6), ("yay", 1.6), ("haha", 1.3),
    ),
    "anger": (
        ("রাগ", 2.1), ("ক্ষোভ", 2.0), ("বিরক্ত", 1.7), ("থাপ্পড়", 1.8), ("বাজে", 1.2),
        ("অপমান", 1.7), ("ধিক্কার", 1.9), ("শালা", 1.7), ("ফালতু", 1.6), ("অসহ্য", 1.6),
        ("rag", 2.0), ("furious", 2.1), ("angry", 2.1), ("mad", 1.6), ("annoyed", 1.6),
        ("rage", 2.0), ("outrage", 1.9), ("hate", 1.5), ("birokto", 1.6),
    ),
    "sadness": (
        ("দুঃখ", 2.1), ("কষ্ট", 2.0), ("কান্না", 2.0), ("হতাশ", 1.9), ("একাকী", 1.8),
        ("মন খারাপ", 2.2), ("ভালা না", 1.9), ("শোক", 2.0), ("মৃত্যু", 1.5), ("বেদনা", 1.9), ("অশ্রু", 1.8),
        ("dukkho", 2.0), ("kosto", 2.0), ("kanna", 1.9), ("mon kharap", 2.2),
        ("sad", 2.0), ("cry", 1.9), ("crying", 1.9), ("depressed", 2.0), ("lonely", 1.8),
        ("grief", 2.0), ("heartbroken", 2.1), ("sorrow", 2.0),
    ),
    "fear": (
        ("ভয়", 2.1), ("ভয়", 2.1), ("আতঙ্ক", 2.2), ("বিপদ", 1.8), ("ভীত", 2.0),
        ("সাহায্য", 1.3), ("বাঁচাও", 1.8), ("হুমকি", 1.8), ("শঙ্কা", 1.8), ("ঘাবড়ে", 1.7),
        ("bhoy", 2.0), ("voy", 2.0), ("atongo", 2.1), ("afraid", 2.0), ("scared", 2.0),
        ("fear", 2.0), ("terrified", 2.1), ("panic", 2.0), ("danger", 1.7), ("nervous", 1.6),
    ),
    "surprise": (
        ("অবাক", 2.2), ("বিস্ময়", 2.1), ("বিস্ময়", 2.1), ("আশ্চর্য", 2.1), ("চমকে", 2.0),
        ("সত্যি", 1.3), ("কিভাবে", 1.0), ("হঠাৎ", 1.5), ("অবিশ্বাস্য", 2.0),
        ("obak", 2.1), ("ashchorjo", 2.0), ("wow", 2.0), ("omg", 2.0), ("surprised", 2.1),
        ("shocked", 2.0), ("unbelievable", 1.9), ("unexpected", 1.8), ("whoa", 1.9),
    ),
    "disgust": (
        ("ঘৃণা", 2.2), ("জঘন্য", 2.2), ("বমি", 2.1), ("নোংরা", 2.0), ("পচা", 1.9),
        ("বিকট", 1.8), ("অরুচি", 2.0), ("কলুষিত", 1.8), ("ছিঃ", 2.1),
        ("ghrina", 2.1), ("nongra", 2.0), ("pocha", 1.9), ("disgusting", 2.2),
        ("gross", 2.0), ("revolting", 2.1), ("nasty", 1.9), ("yuck", 2.0), ("filthy", 2.0),
    ),
}

_SADHU_SUFFIX_RE = re.compile(
    r"(?:ইয়াছি|ইয়াছে|ইয়াছেন|ইয়াছিলাম|ইয়াছিল|ইতেছি|ইতেছে|ইতেছেন|ইতেছিলাম|ইতেছিল|"
    r"ইয়া|ইতে|ইলাম|ইলেন|ইবেন|ইল|ইয়াছি|ইয়াছে|ইয়াছেন|ইয়াছিল|ইয়া|ইতেছি|ইতেছে|ইতেছিল)\b"
)

_SADHU_WORDS = frozenset({
    "তাহা", "তাহার", "তাহাকে", "তাহারা", "তাহাদিগকে", "যাহা", "যাহার", "ইহা", "ইহার",
    "উহা", "উহার", "মস্তক", "গৃহ", "গৃহে", "বৎসর", "দুগ্ধ", "চক্ষু", "হস্ত", "অতঃপর",
    "তথাপি", "কিন্তু", "কদাচ", "শয়ন", "শয়ন", "ভ্রাতা", "ভগিনী", "তৎক্ষণাৎ", "সকল",
    "করিয়া", "যাইয়া", "হইয়া", "বলিয়া", "আসিয়া", "খাইয়া", "দেখিয়া", "লইয়া", "থাকিয়া",
    "হইতে", "করিয়া", "যাইয়া", "হইয়া", "বলিয়া", "আসিয়া", "খাইয়া", "দেখিয়া", "লইয়া",
    "থাকিয়া", "হইতে", "চলিল", "গেলেন", "কহিলেন", "বলিলেন", "করিলেন", "হইলেন",
})

_REGIONAL_WORDS = frozenset({
    "আইজ", "কাইল", "হুনো", "হুনছি", "হুনি", "কইতাছি", "যাইতাছি", "খাইতাছি", "করতাছি",
    "গেসি", "করসি", "খাইসি", "হইসে", "কইসে", "অইছে", "অইবো", "হইবো", "যাইবো", "খাইবো",
    "কইরাম", "যাইরাম", "খাইরাম", "যাইয়ুম", "খাইয়ুম", "কইরুম", "আঁই", "তুঁই", "হেইডা",
    "এইডা", "ওইডা", "হগল", "হগলতে", "মোর", "মোরে", "তোর", "তোরে", "কিতা", "ভালা",
    "আছইন", "গেছইন", "আমাগো", "তোমাগো", "মোগো", "তোগো", "কিল্লাই", "বদ্দা", "ওবা",
    "কইলাম", "হুনলাম", "গ্যাছে", "আছে", "পইড়া", "বইয়া", "হইয়া", "ক্যা", "ক্যান",
    "বাপু", "মামু", "দ্যাশ", "খাবার", "রইছে", "দিছে", "নিসে", "আইছে", "গেছেগা",
})

_BANGLISH_WORDS = frozenset({
    "ami", "tumi", "apni", "amra", "tomra", "kemon", "bhalo", "valo", "kharap", "baje",
    "korbo", "korchi", "korse", "hoyeche", "hoise", "hobe", "jabo", "jachi", "aschi",
    "bhai", "vai", "apu", "ekhon", "ajke", "kalke", "kivabe", "keno", "kothay", "ki",
    "khabo", "khaisi", "dekho", "dekhao", "bolo", "bolchi", "tomake", "amake", "amar",
    "tomar", "apnar", "sob", "shob", "kichu", "onek", "khub", "ektu", "ar", "r",
    "taka", "tk", "desh", "bangla", "shobdo", "mon", "kosto", "dukkho", "khushi",
    "joruri", "ekhoni", "taratari", "bachao", "dorkar", "lagbe", "parbo", "nai", "na",
})

_URGENCY_CUES: tuple[tuple[str, float], ...] = (
    ("জরুরি", 2.4), ("জরুরী", 2.4), ("এখনই", 2.1), ("এক্ষুনি", 2.2), ("তাড়াতাড়ি", 1.9),
    ("তাড়াতাড়ি", 1.9), ("দ্রুত", 1.7), ("সাহায্য", 1.8), ("বাঁচাও", 2.5), ("বাঁচান", 2.5),
    ("বিপদ", 2.0), ("ইমার্জেন্সি", 2.5), ("অ্যাম্বুলেন্স", 2.4), ("হাসপাতাল", 1.8),
    ("আগুন", 2.2), ("পুলিশ", 1.9), ("দুর্ঘটনা", 2.3), ("অবিলম্বে", 2.1), ("রক্ত", 1.9),
    ("urgent", 2.4), ("urgently", 2.4), ("emergency", 2.6), ("asap", 2.1),
    ("immediately", 2.2), ("help", 1.7), ("sos", 2.5), ("999", 2.4), ("911", 2.4),
    ("critical", 2.1), ("ambulance", 2.4), ("fire", 1.9), ("police", 1.8),
    ("accident", 2.2), ("bleeding", 2.3), ("deadline", 1.5), ("hurry", 1.8),
    ("joruri", 2.4), ("ekhoni", 2.1), ("taratari", 1.9), ("bachao", 2.5),
)

_TOKEN_RE = re.compile(r"[\w\u0980-\u09FF']+", re.UNICODE)


def _tokenize_norm(text: str) -> tuple[str, list[str]]:
    norm = unicodedata.normalize("NFC", "" if text is None else str(text)).strip()
    low = norm.lower()
    tokens = _TOKEN_RE.findall(low)
    return low, tokens


def analyze_vibe_lexical(text: str, cfg: VibeConfig | None = None) -> dict[str, Any]:
    """Pure-Python deterministic sentiment, emotion, register, and urgency analyzer."""
    t0 = time.perf_counter()
    c = cfg or VibeConfig()
    src = "" if text is None else str(text)
    low, tokens = _tokenize_norm(src)
    token_set = set(tokens)

    # 1. Sentiment scoring with simple local negation window
    pos_score = 0.0
    neg_score = 0.0
    for phrase, w in _POS_CUES:
        if " " in phrase:
            if phrase in low:
                pos_score += w
        elif phrase in token_set:
            pos_score += w
    for phrase, w in _NEG_CUES:
        if " " in phrase:
            if phrase in low:
                neg_score += w
        elif phrase in token_set:
            neg_score += w

    # Check token-level negation adjacent to sentiment cues
    pos_words = {p for p, _ in _POS_CUES if " " not in p}
    neg_words = {p for p, _ in _NEG_CUES if " " not in p}
    for i, tok in enumerate(tokens):
        window = tokens[max(0, i - 2) : min(len(tokens), i + 3)]
        has_neg = any(w in _NEGATION_TOKENS for w in window)
        if has_neg:
            if tok in pos_words:
                pos_score -= 1.2
                neg_score += 1.3
            elif tok in neg_words:
                neg_score -= 0.8
                pos_score += 0.6

    if "!" in src and (pos_score > 0.0 or neg_score > 0.0):
        if pos_score >= neg_score:
            pos_score += 0.25
        else:
            neg_score += 0.25

    neu_score = 0.9 if (pos_score < 0.8 and neg_score < 0.8) else 0.15
    if abs(pos_score - neg_score) < 0.35 and (pos_score > 0.0 and neg_score > 0.0):
        neu_score += 1.1
    sent_raw = [neg_score, neu_score, pos_score]
    sent_probs_tup = softmax_py(sent_raw)
    sentiment_probs = {lbl: round(float(sent_probs_tup[i]), 6) for i, lbl in enumerate(SENTIMENT_LABELS)}
    sentiment = max(SENTIMENT_LABELS, key=lambda lbl: sentiment_probs[lbl])

    # 2. Emotion scoring (7 classes)
    emo_scores: dict[str, float] = {lbl: 0.0 for lbl in EMOTION_LABELS}
    emo_scores["neutral"] = 0.85
    for emo, cues in _EMOTION_CUES.items():
        for phrase, w in cues:
            if " " in phrase:
                if phrase in low:
                    emo_scores[emo] += w
            elif phrase in token_set:
                emo_scores[emo] += w
    if max(emo_scores[e] for e in EMOTION_LABELS if e != "neutral") >= 1.2:
        emo_scores["neutral"] = 0.1
    emo_probs_tup = softmax_py([emo_scores[lbl] for lbl in EMOTION_LABELS])
    emotion_probs = {lbl: round(float(emo_probs_tup[i]), 6) for i, lbl in enumerate(EMOTION_LABELS)}
    emotion = max(EMOTION_LABELS, key=lambda lbl: emotion_probs[lbl])

    # 3. Register scoring (cholit / sadhu / banglish / regional_dialect)
    sadhu_hits = len(_SADHU_SUFFIX_RE.findall(low)) + sum(1 for t in tokens if t in _SADHU_WORDS)
    regional_hits = sum(1 for t in tokens if t in _REGIONAL_WORDS)
    banglish_hits = sum(1 for t in tokens if t in _BANGLISH_WORDS)

    bn_chars = sum(1 for ch in low if "\u0980" <= ch <= "\u09FF")
    latin_chars = sum(1 for ch in low if "a" <= ch <= "z")
    total_alpha = max(1, bn_chars + latin_chars)
    latin_ratio = latin_chars / float(total_alpha)

    reg_scores: dict[str, float] = {
        "cholit": 0.9,
        "sadhu": 0.0,
        "banglish": 0.0,
        "regional_dialect": 0.0,
    }
    if sadhu_hits > 0:
        reg_scores["sadhu"] = 1.4 + 0.9 * float(sadhu_hits)
    if regional_hits > 0:
        reg_scores["regional_dialect"] = 1.35 + 0.95 * float(regional_hits)
    if banglish_hits > 0 or (latin_ratio >= 0.65 and bn_chars == 0):
        reg_scores["banglish"] = 1.2 + 1.4 * latin_ratio + 0.8 * float(banglish_hits)
    if bn_chars > 0 and latin_chars > 0 and banglish_hits >= 1:
        reg_scores["banglish"] = max(reg_scores["banglish"], 1.5 + 0.7 * float(banglish_hits))
    if sadhu_hits == 0 and regional_hits == 0 and banglish_hits == 0 and bn_chars > 0:
        reg_scores["cholit"] += 1.2

    reg_probs_tup = softmax_py([reg_scores[lbl] for lbl in REGISTER_LABELS])
    register_probs = {lbl: round(float(reg_probs_tup[i]), 6) for i, lbl in enumerate(REGISTER_LABELS)}
    register = max(REGISTER_LABELS, key=lambda lbl: register_probs[lbl])

    # 4. Urgency scoring (continuous [0, 1] + label)
    urg_logit = -2.1
    for phrase, w in _URGENCY_CUES:
        if " " in phrase:
            if phrase in low:
                urg_logit += w
        elif phrase in token_set:
            urg_logit += w
    exclam_count = min(4, src.count("!"))
    if exclam_count > 0:
        urg_logit += 0.45 * float(exclam_count)
    alpha_chars = [ch for ch in src if "A" <= ch <= "Z" or "a" <= ch <= "z"]
    if len(alpha_chars) >= 6:
        upper_ratio = sum(1 for ch in alpha_chars if "A" <= ch <= "Z") / float(len(alpha_chars))
        if upper_ratio >= 0.7:
            urg_logit += 0.9
    if emotion in ("fear", "anger") and urg_logit > -1.5:
        urg_logit += 0.4

    urgency = round(float(sigmoid_py(urg_logit)), 6)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sentiment": sentiment,
        "sentiment_probs": sentiment_probs,
        "emotion": emotion,
        "emotion_probs": emotion_probs,
        "register": register,
        "register_probs": register_probs,
        "urgency": urgency,
        "urgency_label": urgency_to_label(urgency),
        "pooled_dim": int(c.d_model),
        "latency_ms": round(float(elapsed_ms), 4),
        "fallback_mode": True,
    }


def _resolve_model_and_meta(model_or_dir: str | Path | None) -> tuple[Path | None, Path | None]:
    if model_or_dir is None:
        return None, None
    raw = Path(model_or_dir)
    if raw.suffix.lower() == ".onnx":
        cand_meta = [raw.parent / "shobdo-vibe-meta.json", raw.with_suffix(".json")]
        meta_p = next((p for p in cand_meta if p.is_file()), None)
        return raw, meta_p
    onnx_p = raw / "shobdo-vibe-v1-int8.onnx"
    meta_p = raw / "shobdo-vibe-meta.json"
    return onnx_p, (meta_p if meta_p.is_file() else None)


class VibeONNX:
    """Unified Shobdo Vibe v1.0 runtime (ONNX Runtime INT8 + zero-dep lexical fallback)."""

    def __init__(
        self,
        model_or_dir: str | Path | None = None,
        *,
        threads: int = 1,
        config: VibeConfig | None = None,
        fallback_mode: bool | None = None,
    ) -> None:
        self.threads = max(1, int(threads))
        self.meta: dict[str, Any] = {}
        self.session: Any = None
        self._np: Any = None
        self.model_path: Path | None = None
        self._input_dtypes: dict[str, str] = {}

        resolved_onnx, meta_p = _resolve_model_and_meta(model_or_dir)
        if fallback_mode is True or model_or_dir is None:
            self.fallback_mode = True
        elif fallback_mode is False:
            if resolved_onnx is None or not resolved_onnx.is_file():
                raise FileNotFoundError(
                    f"Shobdo Vibe ONNX model not found: {resolved_onnx}. "
                    "Omit fallback_mode=False or pass fallback_mode=True for lexical fallback."
                )
            self.fallback_mode = False
        else:
            self.fallback_mode = not (resolved_onnx is not None and resolved_onnx.is_file())

        if meta_p is not None and meta_p.is_file():
            self.meta = json.loads(meta_p.read_text(encoding="utf-8"))

        if config is not None:
            self.config = config
        else:
            cfg_meta = self.meta.get("config") if isinstance(self.meta.get("config"), dict) else {}
            valid_keys = (
                "max_len",
                "byte_vocab",
                "ngram_buckets",
                "ngram_dim",
                "d_model",
                "n_heads",
                "num_layers",
                "d_ff",
                "dropout",
                "n_sentiment",
                "n_emotion",
                "n_register",
            )
            filtered = {k: cfg_meta[k] for k in valid_keys if k in cfg_meta}
            self.config = VibeConfig(**filtered) if filtered else VibeConfig()

        if not self.fallback_mode and resolved_onnx is not None:
            self.model_path = resolved_onnx
            try:
                import numpy as np
                from shobdo._core import create_ort_session

                self._np = np
                self.session = create_ort_session(self.model_path, self.threads)
                try:
                    self._input_dtypes = {inp.name: str(inp.type) for inp in self.session.get_inputs()}
                except Exception:
                    self._input_dtypes = {}
            except ImportError:
                if fallback_mode is False:
                    raise
                self.fallback_mode = True
                self.session = None
                self._np = None
                self.model_path = None

    def _to_input_array(self, name: str, values: list[int]) -> Any:
        np = self._np
        ort_t = self._input_dtypes.get(name, "tensor(int64)")
        dtype = np.float32 if "float" in ort_t else np.int64
        return np.asarray([values], dtype=dtype)

    def analyze(self, text: str) -> dict[str, Any]:
        """Analyze sentiment, emotion, register, and urgency for a single text."""
        if self.fallback_mode or self.session is None:
            return analyze_vibe_lexical(text, cfg=self.config)

        t0 = time.perf_counter()
        b_ids, ng_ids, mask = encode_vibe_text(text, cfg=self.config)
        feed = {
            "byte_ids": self._to_input_array("byte_ids", b_ids),
            "ngram_ids": self._to_input_array("ngram_ids", ng_ids),
            "attention_mask": self._to_input_array("attention_mask", mask),
        }
        s_log, e_log, r_log, u_log, pooled = self.session.run(None, feed)

        s_probs_tup = softmax_py(s_log[0].tolist())
        e_probs_tup = softmax_py(e_log[0].tolist())
        r_probs_tup = softmax_py(r_log[0].tolist())
        u_raw = float(u_log.reshape(-1)[0])
        urgency = round(float(sigmoid_py(u_raw)), 6)

        sentiment_probs = {lbl: round(float(s_probs_tup[i]), 6) for i, lbl in enumerate(SENTIMENT_LABELS)}
        emotion_probs = {lbl: round(float(e_probs_tup[i]), 6) for i, lbl in enumerate(EMOTION_LABELS)}
        register_probs = {lbl: round(float(r_probs_tup[i]), 6) for i, lbl in enumerate(REGISTER_LABELS)}
        sentiment = max(SENTIMENT_LABELS, key=lambda lbl: sentiment_probs[lbl])
        emotion = max(EMOTION_LABELS, key=lambda lbl: emotion_probs[lbl])
        register = max(REGISTER_LABELS, key=lambda lbl: register_probs[lbl])

        pooled_dim = int(pooled.shape[-1]) if hasattr(pooled, "shape") and len(pooled.shape) >= 2 else int(self.config.d_model)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sentiment": sentiment,
            "sentiment_probs": sentiment_probs,
            "emotion": emotion,
            "emotion_probs": emotion_probs,
            "register": register,
            "register_probs": register_probs,
            "urgency": urgency,
            "urgency_label": urgency_to_label(urgency),
            "pooled_dim": pooled_dim,
            "latency_ms": round(float(elapsed_ms), 4),
            "fallback_mode": False,
        }

    def analyze_batch(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        """Analyze a sequence of texts deterministically."""
        return [self.analyze(t) for t in texts]


__all__ = ["VibeONNX", "analyze_vibe_lexical"]
