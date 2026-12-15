"""Lightweight ONNX Runtime + deterministic pure-Python fallback wrapper for Shobdo Embed v1.0.

License: Apache-2.0
Zero top-level heavy dependencies (torch, onnx, onnxruntime, numpy are never imported at module import time).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from shobdo_embed.config import EmbedConfig
from shobdo_embed.model import (
    encode_batch_ids,
    encode_text_ids,
    normalize_embed_text,
    pack_binary_embedding,
    truncate_and_normalize,
)

DEFAULT_EMBED_ONNX_NAME = "shobdo-embed-v1-int8.onnx"
DEFAULT_EMBED_META_NAME = "shobdo-embed-meta.json"

_WORD_RE = re.compile(r"[A-Za-z0-9\u0980-\u09ff]+")

# Compact Bangla <-> Latin phonetic equivalence table for zero-dep cross-script fallback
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

# Common dialect/colloquial -> standard Bangla stem bridge for pure-Python fallback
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

# Core bilingual EN <-> BN semantic concept tags for pure-Python cross-lingual fallback
_BILINGUAL_CONCEPTS: dict[str, str] = {
    "water": "c_water", "পানি": "c_water", "জল": "c_water", "pani": "c_water",
    "river": "c_river", "নদী": "c_river", "nodi": "c_river", "rivers": "c_river",
    "country": "c_country", "দেশ": "c_country", "desh": "c_country",
    "bangladesh": "c_bd", "বাংলাদেশ": "c_bd", "বাংলাদেশের": "c_bd",
    "dhaka": "c_dhaka", "ঢাকা": "c_dhaka", "ঢাকায়": "c_dhaka", "ঢাকার": "c_dhaka",
    "sylhet": "c_sylhet", "সিলেট": "c_sylhet", "সিলেটে": "c_sylhet", "সিলট": "c_sylhet",
    "chattogram": "c_ctg", "chittagong": "c_ctg", "চট্টগ্রাম": "c_ctg",
    "weather": "c_weather", "আবহাওয়া": "c_weather", "abohawa": "c_weather",
    "rain": "c_rain", "বৃষ্টি": "c_rain", "brishti": "c_rain", "bristi": "c_rain",
    "morning": "c_morning", "সকাল": "c_morning", "সকালে": "c_morning", "sokal": "c_morning",
    "school": "c_school", "স্কুল": "c_school", "বিদ্যালয়": "c_school",
    "university": "c_univ", "বিশ্ববিদ্যালয়": "c_univ", "বিশ্ববিদ্যালয়ে": "c_univ",
    "book": "c_book", "বই": "c_book", "boi": "c_book",
    "food": "c_food", "খাবার": "c_food", "khabar": "c_food",
    "rice": "c_rice", "ভাত": "c_rice", "bhat": "c_rice", "vat": "c_rice",
    "home": "c_home", "বাড়ি": "c_home", "ঘর": "c_home", "bari": "c_home",
    "friend": "c_friend", "বন্ধু": "c_friend", "bondhu": "c_friend",
    "good": "c_good", "ভালো": "c_good", "ভাল": "c_good", "বালা": "c_good", "bhalo": "c_good", "valo": "c_good",
    "beautiful": "c_beauty", "সুন্দর": "c_beauty", "sundor": "c_beauty",
    "office": "c_office", "অফিস": "c_office", "অফিসে": "c_office",
    "hospital": "c_hospital", "হাসপাতাল": "c_hospital",
    "market": "c_market", "বাজার": "c_market", "bazar": "c_market",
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
    "go": "c_go", "যাওয়া": "c_go", "যাই": "c_go", "যাব": "c_go", "jai": "c_go", "jabo": "c_go",
    "eat": "c_eat", "খাওয়া": "c_eat", "খাই": "c_eat", "খাব": "c_eat", "khai": "c_eat",
    "love": "c_love", "ভালোবাসা": "c_love", "ভালোবাসি": "c_love", "bhalobashi": "c_love",
    "mother": "c_mother", "মা": "c_mother", "ma": "c_mother",
    "sky": "c_sky", "আকাশ": "c_sky", "akash": "c_sky",
    "tea": "c_tea", "চা": "c_tea", "cha": "c_tea",
    "work": "c_work", "কাজ": "c_work", "kaj": "c_work",
    "time": "c_time", "সময়": "c_time", "somoy": "c_time",
    "hello": "c_hello", "নমস্কার": "c_hello", "সালাম": "c_hello", "হ্যালো": "c_hello",
    "i": "c_me", "me": "c_me", "my": "c_me", "আমি": "c_me", "আমার": "c_me", "ami": "c_me", "amar": "c_me",
    "you": "c_you", "your": "c_you", "তুমি": "c_you", "আপনি": "c_you", "tumi": "c_you", "apni": "c_you", "afne": "c_you",
}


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
        pass
    return {}


@lru_cache(maxsize=16384)
def _phonetic_skeleton(word: str) -> tuple[str, str]:
    """Return `(cv_skeleton, consonant_skeleton)` aligning Bangla and Banglish orthographies."""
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

    # Collapse consecutive duplicate phonetic symbols
    dedup: list[str] = []
    for ch in cv:
        if not dedup or dedup[-1] != ch:
            dedup.append(ch)
    cv_clean = "".join(dedup)
    cons = "".join(ch for ch in cv_clean if ch not in "aeiou")
    return cv_clean, cons


@lru_cache(maxsize=32768)
def _project_feature_indices(feature: str, d_model: int) -> tuple[tuple[int, float], ...]:
    """Deterministically project a feature into hierarchical Matryoshka bands `(64, 128, 256, 384)`."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=32).digest()
    pairs: list[tuple[int, float]] = []
    if d_model >= 384:
        # 2 hits in [0..64), 2 in [64..128), 4 in [128..256), 4 in [256..d_model)
        bands = (
            (0, 64, 2, 1.0),
            (64, 128, 2, 0.95),
            (128, 256, 4, 0.90),
            (256, d_model, 4, 0.85),
        )
    else:
        bands = ((0, d_model, 8, 1.0),)

    byte_idx = 0
    for lo, hi, count, scale in bands:
        span = max(1, hi - lo)
        for _ in range(count):
            raw = int.from_bytes(digest[byte_idx : byte_idx + 2], "little")
            byte_idx = (byte_idx + 2) % 30
            dim_idx = lo + (raw & 0x7FFF) % span
            sign = scale if ((raw >> 15) & 1) == 0 else -scale
            pairs.append((dim_idx, sign))
    return tuple(pairs)


def _add_weighted_feature(vec: list[float], feature: str, weight: float, d_model: int) -> None:
    for idx, sgn in _project_feature_indices(feature, d_model):
        vec[idx] += weight * sgn


def _resolve_embed_paths(models_dir: str | Path | None) -> tuple[Path | None, Path | None]:
    if models_dir is None:
        return None, None
    raw = Path(models_dir)
    candidates: list[Path] = []
    if raw.suffix.lower() == ".onnx":
        candidates.append(raw)
    else:
        candidates.append(raw / DEFAULT_EMBED_ONNX_NAME)
    if str(models_dir) == "web/models" and not raw.is_absolute():
        repo_web = Path(__file__).resolve().parents[1] / "web" / "models" / DEFAULT_EMBED_ONNX_NAME
        candidates.append(repo_web)

    for onnx_p in candidates:
        if onnx_p.is_file():
            meta_candidates = [
                onnx_p.parent / DEFAULT_EMBED_META_NAME,
                onnx_p.with_suffix(".json"),
            ]
            meta_p = next((m for m in meta_candidates if m.is_file()), None)
            return onnx_p, meta_p

    if raw.is_dir():
        meta_p = raw / DEFAULT_EMBED_META_NAME
        return raw / DEFAULT_EMBED_ONNX_NAME, (meta_p if meta_p.is_file() else None)
    return raw / DEFAULT_EMBED_ONNX_NAME, None


class EmbedONNX:
    """Lightweight ONNX Runtime + pure-Python fallback wrapper for Shobdo Embed v1.0.

    Supports both:
    - Live dynamic INT8 ONNX inference (`shobdo-embed-v1-int8.onnx`, `threads=1`)
    - Pure-Python deterministic Bangla/Banglish/EN semantic fallback (`fallback_mode=True`
      when ONNX weights or `onnxruntime`/`numpy` are absent).
    """

    def __init__(
        self,
        models_dir: str | Path | None = "web/models",
        threads: int = 1,
        *,
        config: EmbedConfig | None = None,
        fallback_mode: bool | None = None,
    ) -> None:
        self.threads = max(1, int(threads))
        self.meta: dict[str, Any] = {}
        self.session: Any = None
        self._np: Any = None
        self.model_path: Path | None = None

        onnx_cand, meta_cand = _resolve_embed_paths(models_dir)
        if meta_cand is not None and meta_cand.is_file():
            try:
                self.meta = json.loads(meta_cand.read_text(encoding="utf-8"))
            except Exception:
                self.meta = {}

        if config is not None:
            self.config = config
        elif isinstance(self.meta.get("config"), dict):
            self.config = EmbedConfig.from_dict(self.meta["config"])
        else:
            self.config = EmbedConfig()

        if fallback_mode is True:
            self.fallback_mode = True
            return

        onnx_exists = onnx_cand is not None and onnx_cand.is_file()
        if fallback_mode is False:
            if not onnx_exists:
                raise FileNotFoundError(
                    f"Shobdo Embed ONNX model not found: {onnx_cand}. "
                    "Pass fallback_mode=True to use pure-Python deterministic fallback."
                )
            import numpy as np
            import onnxruntime as ort

            self._init_ort_session(onnx_cand, np, ort)
            self.fallback_mode = False
            return

        # Auto-discover mode: use ONNX if file + numpy + onnxruntime are all available
        if onnx_exists:
            try:
                import numpy as np
                import onnxruntime as ort

                self._init_ort_session(onnx_cand, np, ort)
                self.fallback_mode = False
                return
            except Exception:
                pass
        self.fallback_mode = True

    def _init_ort_session(self, onnx_path: Path, np: Any, ort: Any) -> None:
        self._np = np
        self.model_path = onnx_path
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path), opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = [i.name for i in self.session.get_inputs()]
        self._output_names = [o.name for o in self.session.get_outputs()]

    def _validate_dim(self, dim: int) -> int:
        d = int(dim)
        if d not in self.config.mrl_dims:
            raise ValueError(
                f"Unsupported Matryoshka dim {d!r}; expected one of {self.config.mrl_dims}"
            )
        return d

    def _encode_one_fallback(self, text: str) -> list[float]:
        """Pure-Python deterministic cross-script/dialect/bilingual embedding vector."""
        cfg = self.config
        d = cfg.d_model
        vec = [0.0] * d
        norm = normalize_embed_text(text)
        if not norm:
            return vec

        # 1. Exact tokenizer subword/char IDs from encode_text_ids
        ids, _ = encode_text_ids(norm, cfg, pad_to_max=False)
        for tid in ids[1:-1]:
            _add_weighted_feature(vec, f"tid:{tid}", 0.45, d)

        # 2. Word, dialect bridge, phonetic skeleton, and bilingual concept features
        lexicon = _load_en_bn_lexicon()
        words = _WORD_RE.findall(norm)
        for idx, raw_w in enumerate(words):
            w = _DIALECT_BRIDGE.get(raw_w, raw_w)
            _add_weighted_feature(vec, f"w:{w}", 1.15, d)
            if w != raw_w:
                _add_weighted_feature(vec, f"w:{raw_w}", 0.45, d)
            if len(w) >= 5:
                _add_weighted_feature(vec, f"stem4:{w[:4]}", 0.55, d)

            cv, cons = _phonetic_skeleton(w)
            if cv:
                _add_weighted_feature(vec, f"pcv:{cv}", 1.10, d)
            if len(cons) >= 2:
                _add_weighted_feature(vec, f"pcons:{cons}", 0.95, d)

            concept = _BILINGUAL_CONCEPTS.get(w) or _BILINGUAL_CONCEPTS.get(raw_w)
            if concept is not None:
                _add_weighted_feature(vec, f"con:{concept}", 1.60, d)

            if w in lexicon:
                bn_eq = normalize_embed_text(lexicon[w])
                _add_weighted_feature(vec, f"w:{bn_eq}", 0.90, d)
                eq_cv, eq_cons = _phonetic_skeleton(bn_eq)
                if eq_cv:
                    _add_weighted_feature(vec, f"pcv:{eq_cv}", 0.70, d)
                if len(eq_cons) >= 2:
                    _add_weighted_feature(vec, f"pcons:{eq_cons}", 0.55, d)

            if idx + 1 < len(words):
                w_next = _DIALECT_BRIDGE.get(words[idx + 1], words[idx + 1])
                _add_weighted_feature(vec, f"bg:{w}_{w_next}", 0.65, d)
                c1 = _BILINGUAL_CONCEPTS.get(w) or w
                c2 = _BILINGUAL_CONCEPTS.get(w_next) or w_next
                if c1 != w or c2 != w_next:
                    _add_weighted_feature(vec, f"cbg:{c1}_{c2}", 0.85, d)

        return truncate_and_normalize(vec, d)

    def _encode_batch_full(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        bs = max(1, int(batch_size))
        if self.fallback_mode or self.session is None or self._np is None:
            return [self._encode_one_fallback(t) for t in texts]

        np = self._np
        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), bs):
            chunk = texts[start : start + bs]
            ids_l, mask_l = encode_batch_ids(chunk, self.config, pad_to_max=False)
            ids_np = np.asarray(ids_l, dtype=np.int64)
            mask_np = np.asarray(mask_l, dtype=np.int64)
            feed = {"input_ids": ids_np, "attention_mask": mask_np}
            raw_out = self.session.run(None, feed)[0]
            norm_out = truncate_and_normalize(np.asarray(raw_out, dtype=np.float32), self.config.d_model)
            all_vecs.extend(norm_out.tolist())
        return all_vecs

    def encode_batch(
        self,
        texts: Sequence[str],
        dim: int = 384,
        binary: bool = False,
        *,
        batch_size: int = 32,
    ) -> list[list[float]] | list[bytes]:
        """Encode a sequence of texts into Matryoshka L2-normalized floats or 1-bit packed bytes."""
        eff_dim = self._validate_dim(dim)
        text_list = ["" if t is None else str(t) for t in texts]
        if not text_list:
            return []
        full_vecs = self._encode_batch_full(text_list, batch_size=batch_size)
        mrl_vecs = [truncate_and_normalize(v, eff_dim) for v in full_vecs]
        if binary:
            return [pack_binary_embedding(v, dim=eff_dim) for v in mrl_vecs]
        return mrl_vecs

    def encode(
        self,
        texts: str | Sequence[str],
        dim: int = 384,
        binary: bool = False,
        *,
        batch_size: int = 32,
    ) -> list[float] | bytes | list[list[float]] | list[bytes]:
        """Encode a single string or sequence of strings at Matryoshka `dim` (64, 128, 256, 384)."""
        if isinstance(texts, str):
            res = self.encode_batch([texts], dim=dim, binary=binary, batch_size=1)
            return res[0]
        return self.encode_batch(texts, dim=dim, binary=binary, batch_size=batch_size)

    def encode_mrl(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> dict[int, list[list[float]]]:
        """Encode texts once and return normalized embeddings across every configured Matryoshka dim."""
        text_list = ["" if t is None else str(t) for t in texts]
        full_vecs = self._encode_batch_full(text_list, batch_size=batch_size)
        return {
            dim: [truncate_and_normalize(v, dim) for v in full_vecs]
            for dim in self.config.mrl_dims
        }


__all__ = [
    "DEFAULT_EMBED_META_NAME",
    "DEFAULT_EMBED_ONNX_NAME",
    "EmbedONNX",
]
