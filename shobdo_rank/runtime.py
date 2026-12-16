"""Lightweight ONNX Runtime + deterministic pure-Python fallback wrapper for Shobdo Rank v1.0.

License: Apache-2.0
Zero top-level heavy dependencies (torch, onnx, onnxruntime, numpy are never imported at import time).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

from shobdo_rank.config import RankConfig, encode_rank_batch
from shobdo_rank.model import sigmoid

DEFAULT_RANK_ONNX_NAME = "shobdo-rank-v1-int8.onnx"
DEFAULT_RANK_META_NAME = "shobdo-rank-meta.json"

_WORD_RE = re.compile(r"[A-Za-z0-9\u0980-\u09ff]+")
_NUKTA_COMPOSE: tuple[tuple[str, str], ...] = (
    ("\u09a1\u09bc", "\u09dc"),
    ("\u09a2\u09bc", "\u09dd"),
    ("\u09af\u09bc", "\u09df"),
    ("\u09c7\u09be", "\u09cb"),
    ("\u09c7\u09d7", "\u09cc"),
)

_BN_PHONETIC: dict[str, str] = {
    "অ": "a", "আ": "a", "া": "a",
    "ই": "i", "ঈ": "i", "ি": "i", "ী": "i",
    "উ": "u", "ঊ": "u", "ু": "u", "ূ": "u",
    "ঋ": "ri", "ৃ": "ri",
    "এ": "e", "ঐ": "oi", "ে": "e", "ৈ": "oi",
    "ও": "o", "ঔ": "ou", "ো": "o", "ৌ": "ou",
    "ক": "k", "খ": "k", "গ": "g", "ঘ": "g", "ঙ": "n", "ং": "n",
    "চ": "c", "ছ": "c", "জ": "j", "ঝ": "j", "ঞ": "n",
    "ট": "t", "ঠ": "t", "ড": "d", "ঢ": "d", "ণ": "n",
    "ত": "t", "থ": "t", "দ": "d", "ধ": "d", "ন": "n",
    "প": "p", "ফ": "p", "ব": "b", "ভ": "b", "ম": "m",
    "য": "j", "র": "r", "ল": "l", "শ": "s", "ষ": "s", "স": "s",
    "হ": "h", "ড়": "r", "ঢ়": "r", "য়": "y", "ৎ": "t",
    "ঁ": "", "ঃ": "h", "্": "", "ড়্": "r", "়": "",
}

_LATIN_DIGRAPH_PHONETIC: tuple[tuple[str, str], ...] = (
    ("tion", "sn"), ("sion", "sn"), ("sh", "s"), ("ch", "c"), ("kh", "k"),
    ("gh", "g"), ("bh", "b"), ("ph", "p"), ("th", "t"), ("dh", "d"),
    ("jh", "j"), ("ng", "n"), ("ck", "k"), ("oo", "u"), ("ee", "i"),
    ("aa", "a"), ("ou", "ou"), ("oi", "oi"), ("oy", "oi"), ("ai", "oi"),
)

_LATIN_CHAR_PHONETIC: dict[str, str] = {
    "a": "a", "b": "b", "c": "c", "d": "d", "e": "e", "f": "p",
    "g": "g", "h": "h", "i": "i", "j": "j", "k": "k", "l": "l",
    "m": "m", "n": "n", "o": "o", "p": "p", "q": "k", "r": "r",
    "s": "s", "t": "t", "u": "u", "v": "b", "w": "b", "x": "ks",
    "y": "y", "z": "j",
}

_DIALECT_BRIDGE: dict[str, str] = {
    "আফনে": "আপনি", "অফনে": "আপনি", "আঁই": "আমি", "মুই": "আমি", "হাম": "আমি",
    "কিতা": "কি", "কিয়া": "কি", "কিল্লাই": "কেন", "ক্যা": "কেন", "কেনে": "কেন",
    "কই": "কোথায়", "কোনঠে": "কোথায়", "কুন্ঠে": "কোথায়",
    "অইছে": "হয়েছে", "হইছে": "হয়েছে", "অয়": "হয়", "হয়ছে": "হয়েছে",
    "বালা": "ভালো", "ভালা": "ভালো", "গই": "গেছি", "গেছিলা": "গেছিলে",
    "আছইন": "আছেন", "আছোইন": "আছেন", "আছস": "আছো", "আছোত": "আছো",
    "কররা": "করছেন", "কইররা": "করছেন", "যাইরাম": "যাচ্ছি", "যাইতাছি": "যাচ্ছি",
    "খাইরাম": "খাচ্ছি", "খাইতাছি": "খাচ্ছি", "হুন": "শুন", "হুনছি": "শুনেছি",
    "তুঁই": "তুমি", "তুই": "তুমি", "হেতে": "সে", "হেতেন": "তিনি",
    "মোর": "আমার", "আঙ্গো": "আমাদের", "তোঙ্গো": "তোমাদের", "ন": "না",
    "পানি": "জল", "জল": "পানি",
}

_BILINGUAL_CONCEPTS: dict[str, str] = {
    "water": "c_water", "পানি": "c_water", "জল": "c_water", "pani": "c_water",
    "river": "c_river", "নদী": "c_river", "nodi": "c_river", "rivers": "c_river", "নদীগুলো": "c_river",
    "country": "c_country", "দেশ": "c_country", "desh": "c_country",
    "bangladesh": "c_bd", "বাংলাদেশ": "c_bd", "বাংলাদেশের": "c_bd",
    "dhaka": "c_dhaka", "ঢাকা": "c_dhaka", "ঢাকায়": "c_dhaka", "ঢাকার": "c_dhaka",
    "sylhet": "c_sylhet", "সিলেট": "c_sylhet", "সিলেটে": "c_sylhet", "সিলেটের": "c_sylhet", "সিলট": "c_sylhet",
    "chattogram": "c_ctg", "chittagong": "c_ctg", "চট্টগ্রাম": "c_ctg",
    "weather": "c_weather", "আবহাওয়া": "c_weather", "আবহাওয়ায়": "c_weather", "abohawa": "c_weather",
    "rain": "c_rain", "বৃষ্টি": "c_rain", "brishti": "c_rain", "bristi": "c_rain",
    "morning": "c_morning", "সকাল": "c_morning", "সকালে": "c_morning", "sokal": "c_morning",
    "school": "c_school", "স্কুল": "c_school", "স্কুলে": "c_school", "বিদ্যালয়": "c_school",
    "university": "c_univ", "বিশ্ববিদ্যালয়": "c_univ", "বিশ্ববিদ্যালয়ে": "c_univ",
    "book": "c_book", "বই": "c_book", "boi": "c_book", "reading": "c_read", "পড়া": "c_read",
    "food": "c_food", "খাবার": "c_food", "khabar": "c_food",
    "rice": "c_rice", "ভাত": "c_rice", "bhat": "c_rice", "vat": "c_rice",
    "home": "c_home", "বাড়ি": "c_home", "বাড়িতে": "c_home", "ঘর": "c_home", "bari": "c_home",
    "friend": "c_friend", "বন্ধু": "c_friend", "বন্ধুর": "c_friend", "bondhu": "c_friend",
    "good": "c_good", "ভালো": "c_good", "ভাল": "c_good", "বালা": "c_good", "bhalo": "c_good", "valo": "c_good",
    "beautiful": "c_beauty", "সুন্দর": "c_beauty", "sundor": "c_beauty",
    "office": "c_office", "অফিস": "c_office", "অফিসে": "c_office",
    "hospital": "c_hospital", "হাসপাতাল": "c_hospital",
    "market": "c_market", "বাজার": "c_market", "বাজারে": "c_market", "bazar": "c_market",
    "train": "c_train", "ট্রেন": "c_train",
    "today": "c_today", "আজ": "c_today", "আজকে": "c_today", "aj": "c_today", "ajke": "c_today",
    "tomorrow": "c_tomorrow", "আগামীকাল": "c_tomorrow", "কাল": "c_tomorrow",
    "how": "c_how", "কেমন": "c_how", "kemon": "c_how", "kemne": "c_how",
    "who": "c_who", "কে": "c_who", "ke": "c_who",
    "where": "c_where", "কোথায়": "c_where", "কই": "c_where", "kothay": "c_where", "koi": "c_where",
    "what": "c_what", "কি": "c_what", "কী": "c_what", "কিতা": "c_what", "ki": "c_what", "kita": "c_what",
    "name": "c_name", "নাম": "c_name", "nam": "c_name",
    "language": "c_lang", "ভাষা": "c_lang", "bhasha": "c_lang", "vasa": "c_lang",
    "bangla": "c_bn", "bengali": "c_bn", "বাংলা": "c_bn",
    "go": "c_go", "going": "c_go", "যাওয়া": "c_go", "যাই": "c_go", "যাব": "c_go", "jai": "c_go",
    "eat": "c_eat", "খাওয়া": "c_eat", "খাই": "c_eat", "খাব": "c_eat", "khai": "c_eat",
    "love": "c_love", "ভালোবাসা": "c_love", "ভালোবাসি": "c_love", "bhalobashi": "c_love",
    "mother": "c_mother", "মা": "c_mother", "ma": "c_mother",
    "sky": "c_sky", "আকাশ": "c_sky", "akash": "c_sky",
    "tea": "c_tea", "চা": "c_tea", "cha": "c_tea",
    "work": "c_work", "কাজ": "c_work", "kaj": "c_work",
    "time": "c_time", "সময়": "c_time", "somoy": "c_time",
    "city": "c_city", "শহর": "c_city", "শহরের": "c_city", "শহরে": "c_city",
    "i": "c_me", "me": "c_me", "my": "c_me", "আমি": "c_me", "আমার": "c_me", "ami": "c_me", "amar": "c_me",
    "you": "c_you", "your": "c_you", "তুমি": "c_you", "আপনি": "c_you", "tumi": "c_you", "apni": "c_you",
}


def _normalize_fallback_text(text: str) -> str:
    raw = "" if text is None else str(text)
    if not raw:
        return ""
    norm = unicodedata.normalize("NFKC", raw).replace("\u200b", "").replace("\ufeff", "").replace("\u00ad", "")
    if not norm.isascii():
        norm = unicodedata.normalize("NFC", norm)
        if "\u09bc" in norm or "\u09c7" in norm:
            for src, dst in _NUKTA_COMPOSE:
                if src in norm:
                    norm = norm.replace(src, dst)
    return " ".join(norm.lower().split())


@lru_cache(maxsize=1)
def _load_en_bn_lexicon() -> dict[str, str]:
    lex_path = Path(__file__).resolve().parents[1] / "shobdo_norm" / "en_bn_lexicon.json"
    if not lex_path.is_file():
        return {}
    try:
        data = json.loads(lex_path.read_text(encoding="utf-8"))
        words = data.get("words") if isinstance(data, dict) else None
        if isinstance(words, dict):
            return {str(k).lower(): str(v) for k, v in words.items()}
    except Exception:
        return {}
    return {}


@lru_cache(maxsize=16384)
def _phonetic_skeleton(word: str) -> tuple[str, str]:
    if not word:
        return "", ""
    if any("\u0980" <= ch <= "\u09ff" for ch in word):
        cv = "".join(_BN_PHONETIC.get(ch, "") for ch in word)
    else:
        w = word.lower()
        out: list[str] = []
        i, n = 0, len(w)
        while i < n:
            matched = False
            for dg, rep in _LATIN_DIGRAPH_PHONETIC:
                if w.startswith(dg, i):
                    out.append(rep)
                    i += len(dg)
                    matched = True
                    break
            if matched:
                continue
            out.append(_LATIN_CHAR_PHONETIC.get(w[i], ""))
            i += 1
        cv = "".join(out)

    dedup: list[str] = []
    for ch in cv:
        if not dedup or dedup[-1] != ch:
            dedup.append(ch)
    cv_clean = "".join(dedup)
    cons = "".join(ch for ch in cv_clean if ch not in "aeiou")
    return cv_clean, cons


def _extract_fallback_features(text: str) -> tuple[Counter[str], Counter[str], set[str], set[str], bool, bool]:
    norm = _normalize_fallback_text(text)
    if not norm:
        return Counter(), Counter(), set(), set(), False, False
    lexicon = _load_en_bn_lexicon()
    words = _WORD_RE.findall(norm)
    tok_counts: Counter[str] = Counter()
    phon_set: set[str] = set()
    concept_set: set[str] = set()
    has_bn = any("\u0980" <= ch <= "\u09ff" for ch in norm)
    has_lat = any(("a" <= ch <= "z") for ch in norm)

    for raw_w in words:
        w = _DIALECT_BRIDGE.get(raw_w, raw_w)
        tok_counts[w] += 1
        if len(w) >= 5:
            tok_counts[f"s4:{w[:4]}"] += 1
        cv, cons = _phonetic_skeleton(w)
        if cv:
            phon_set.add(f"cv:{cv}")
        if len(cons) >= 2:
            phon_set.add(f"cs:{cons}")
        con = _BILINGUAL_CONCEPTS.get(w) or _BILINGUAL_CONCEPTS.get(raw_w)
        if con is not None:
            concept_set.add(con)
        if w in lexicon:
            bn_eq = _normalize_fallback_text(lexicon[w])
            tok_counts[bn_eq] += 1
            eq_cv, eq_cons = _phonetic_skeleton(bn_eq)
            if eq_cv:
                phon_set.add(f"cv:{eq_cv}")
            if len(eq_cons) >= 2:
                phon_set.add(f"cs:{eq_cons}")

    compact = norm.replace(" ", "")
    padded = f"<{compact}>"
    grams = Counter(padded[i : i + 3] for i in range(max(0, len(padded) - 2)))
    return tok_counts, grams, phon_set, concept_set, has_bn, has_lat


def _score_pair_fallback(query: str, doc: str) -> float:
    """Pure-Python BM25 + char-3gram + phonetic/concept cross-script relevance logit."""
    q_toks, q_g3, q_ph, q_con, q_bn, q_lat = _extract_fallback_features(query)
    d_toks, d_g3, d_ph, d_con, d_bn, d_lat = _extract_fallback_features(doc)
    if (not q_toks and not q_g3) or (not d_toks and not d_g3):
        return -4.0

    # 1. BM25-style saturated word overlap
    k1, b, avgdl = 1.5, 0.75, 12.0
    dl = max(1.0, float(sum(d_toks.values())))
    bm25_raw = 0.0
    shared_terms = set(q_toks) & set(d_toks)
    for term in shared_terms:
        tf = float(d_toks[term])
        q_w = 1.0 + 0.15 * min(4, len(term))
        bm25_raw += q_w * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl))))
    bm25_norm = bm25_raw / max(1.0, float(len(q_toks)) * 2.2)

    # 2. Character 3-gram Dice overlap
    g_inter = sum(min(q_g3[g], d_g3[g]) for g in (set(q_g3) & set(d_g3)))
    g_tot = sum(q_g3.values()) + sum(d_g3.values())
    g3_f1 = (2.0 * g_inter / float(g_tot)) if g_tot > 0 else 0.0

    # 3. Cross-script phonetic skeleton overlap (Banglish <-> Bangla / Dialect)
    ph_inter = len(q_ph & d_ph)
    ph_union = len(q_ph | d_ph)
    ph_jacc = (ph_inter / float(ph_union)) if ph_union > 0 else 0.0
    ph_rec = (ph_inter / float(max(1, len(q_ph)))) if q_ph else 0.0

    # 4. Bilingual EN <-> BN concept overlap
    con_inter = len(q_con & d_con)
    con_rec = (con_inter / float(max(1, len(q_con)))) if q_con else 0.0
    con_f1 = (2.0 * con_inter / float(len(q_con) + len(d_con))) if (q_con and d_con) else 0.0

    # 5. Same-script boost when scripts align, cross-script bridge otherwise
    same_script = 0.25 if ((q_bn and d_bn) or (q_lat and d_lat)) else 0.0
    raw = (
        2.8 * bm25_norm
        + 2.2 * g3_f1
        + 3.0 * (0.5 * ph_jacc + 0.5 * ph_rec)
        + 4.2 * (0.5 * con_f1 + 0.5 * con_rec)
        + same_script
        - 1.65
    )
    return float(max(-10.0, min(10.0, raw)))


def _resolve_rank_paths(model_or_dir: str | Path | None) -> tuple[Path | None, Path | None]:
    if model_or_dir is None:
        raw = Path("web/models")
        is_default = True
    else:
        raw = Path(model_or_dir)
        is_default = str(model_or_dir) == "web/models"

    candidates: list[Path] = []
    if raw.suffix.lower() == ".onnx":
        candidates.append(raw)
    else:
        candidates.append(raw / DEFAULT_RANK_ONNX_NAME)
    if is_default and not raw.is_absolute():
        candidates.append(Path(__file__).resolve().parents[1] / "web" / "models" / DEFAULT_RANK_ONNX_NAME)

    for onnx_p in candidates:
        if onnx_p.is_file():
            meta_cands = [onnx_p.parent / DEFAULT_RANK_META_NAME, onnx_p.with_suffix(".json")]
            meta_p = next((m for m in meta_cands if m.is_file()), None)
            return onnx_p, meta_p

    if raw.is_dir():
        mp = raw / DEFAULT_RANK_META_NAME
        return raw / DEFAULT_RANK_ONNX_NAME, (mp if mp.is_file() else None)
    if raw.suffix.lower() == ".onnx":
        mp = raw.parent / DEFAULT_RANK_META_NAME
        return raw, (mp if mp.is_file() else None)
    return raw / DEFAULT_RANK_ONNX_NAME, None


class RankONNX:
    """Lightweight ONNX Runtime + pure-Python fallback wrapper for Shobdo Rank v1.0.

    Supports both:
    - Live dynamic INT8 ONNX Cross-Encoder inference (`shobdo-rank-v1-int8.onnx`, `threads=1`)
    - Pure-Python deterministic BM25 + 3-gram + script-overlap fallback when ONNX weights or ORT are absent.
    """

    def __init__(
        self,
        model_or_dir: str | Path | None = None,
        *,
        threads: int = 1,
        config: RankConfig | None = None,
        fallback_mode: bool | None = None,
    ) -> None:
        self.threads = max(1, int(threads))
        self.meta: dict[str, Any] = {}
        self.session: Any = None
        self._np: Any = None
        self.model_path: Path | None = None

        onnx_cand, meta_cand = _resolve_rank_paths(model_or_dir)
        if meta_cand is not None and meta_cand.is_file():
            try:
                self.meta = json.loads(meta_cand.read_text(encoding="utf-8"))
            except Exception:
                self.meta = {}

        if config is not None:
            self.config = config
        elif isinstance(self.meta.get("config"), dict):
            self.config = RankConfig.from_dict(self.meta["config"])
        else:
            self.config = RankConfig()

        if fallback_mode is True:
            self.fallback_mode = True
            return

        onnx_exists = onnx_cand is not None and onnx_cand.is_file()
        if fallback_mode is False:
            if not onnx_exists:
                raise FileNotFoundError(
                    f"Shobdo Rank ONNX model not found: {onnx_cand}. "
                    "Pass fallback_mode=True to use pure-Python deterministic fallback."
                )
            import numpy as np
            import onnxruntime as ort  # noqa: F401

            self._init_ort_session(onnx_cand, np)
            self.fallback_mode = False
            return

        if onnx_exists:
            try:
                import numpy as np
                import onnxruntime as ort  # noqa: F401

                self._init_ort_session(onnx_cand, np)
                self.fallback_mode = False
                return
            except Exception:
                pass
        self.fallback_mode = True

    def _init_ort_session(self, onnx_path: Path, np: Any) -> None:
        from shobdo._core import create_ort_session

        self._np = np
        self.model_path = onnx_path
        self.session = create_ort_session(onnx_path, self.threads)
        self._input_names = [i.name for i in self.session.get_inputs()]
        self._output_names = [o.name for o in self.session.get_outputs()]

    def score_pairs_with_repr(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int = 32,
    ) -> tuple[list[float], list[list[float]]]:
        """Score `(query, doc)` pairs and return `(raw_logits, cls_reprs)`."""
        if not pairs:
            return [], []
        bs = max(1, int(batch_size))
        pair_list = [("" if q is None else str(q), "" if d is None else str(d)) for q, d in pairs]
        if self.fallback_mode or self.session is None or self._np is None:
            scores = [_score_pair_fallback(q, d) for q, d in pair_list]
            reprs = [[0.0] * self.config.d_model for _ in pair_list]
            return scores, reprs

        np = self._np
        all_scores: list[float] = []
        all_reprs: list[list[float]] = []
        for start in range(0, len(pair_list), bs):
            chunk = pair_list[start : start + bs]
            b_l, g_l, s_l, m_l = encode_rank_batch(chunk, self.config, pad_to_max=False)
            feed = {
                "byte_ids": np.asarray(b_l, dtype=np.int64),
                "ngram_ids": np.asarray(g_l, dtype=np.int64),
                "segment_ids": np.asarray(s_l, dtype=np.int64),
                "attention_mask": np.asarray(m_l, dtype=np.int64),
            }
            outs = self.session.run(None, feed)
            sc_arr = np.asarray(outs[0], dtype=np.float32).reshape(-1)
            if not bool(np.all(np.isfinite(sc_arr))):
                raise RuntimeError("Non-finite score produced by Shobdo Rank ONNX session")
            all_scores.extend(float(v) for v in sc_arr.tolist())
            if len(outs) > 1:
                cls_arr = np.asarray(outs[1], dtype=np.float32)
                if not bool(np.all(np.isfinite(cls_arr))):
                    raise RuntimeError("Non-finite cls_repr produced by Shobdo Rank ONNX session")
                all_reprs.extend([float(x) for x in row] for row in cls_arr.tolist())
            else:
                all_reprs.extend([0.0] * self.config.d_model for _ in chunk)
        return all_scores, all_reprs

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        batch_size: int = 32,
    ) -> list[float]:
        """Return raw logit relevance scores for each `(query, doc)` pair."""
        scores, _ = self.score_pairs_with_repr(pairs, batch_size=batch_size)
        return scores

    def rerank(
        self,
        query: str,
        docs: Sequence[str],
        top_k: int = 10,
        *,
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        """Rerank `docs` for `query`, descending by `score`, returning `{index, doc, score, prob}`."""
        doc_list = ["" if d is None else str(d) for d in docs]
        if not doc_list:
            return []
        k = max(1, min(int(top_k), len(doc_list)))
        q_str = "" if query is None else str(query)
        scores = self.score_pairs([(q_str, d) for d in doc_list], batch_size=batch_size)
        ranked = [
            {"index": idx, "doc": doc_list[idx], "score": float(sc), "prob": sigmoid(float(sc))}
            for idx, sc in enumerate(scores)
        ]
        ranked.sort(key=lambda r: (-r["score"], r["index"]))
        return ranked[:k]


__all__ = [
    "DEFAULT_RANK_META_NAME",
    "DEFAULT_RANK_ONNX_NAME",
    "RankONNX",
]
