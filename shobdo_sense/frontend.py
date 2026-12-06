"""Character + 20-dimensional Bangla-Latin articulatory front-end for Shobdo Sense."""

from __future__ import annotations
from functools import lru_cache
import hashlib, json, re, unicodedata

FRONTEND_VERSION, FEATURE_DIM = 1, 20
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
MODE_BN, MODE_MIX, MODE_DIALECT, MODE_FIX = "<bn>", "<mix>", "<dialect>", "<fix>"
MODES = (MODE_BN, MODE_MIX, MODE_DIALECT, MODE_FIX)
SPECIALS = (PAD, BOS, EOS, UNK) + MODES
_BN_RANGES = ((0x0981, 0x0983), (0x0985, 0x098C), (0x098F, 0x0990), (0x0993, 0x09A8), (0x09AA, 0x09B0), (0x09B2, 0x09B2),
              (0x09B6, 0x09B9), (0x09BC, 0x09C4), (0x09C7, 0x09C8), (0x09CB, 0x09CE), (0x09D7, 0x09D7), (0x09DC, 0x09DD), (0x09DF, 0x09E3), (0x09E6, 0x09EF))
SYMBOLS = SPECIALS + tuple(chr(c) for c in range(32, 127)) + tuple(chr(cp) for lo, hi in _BN_RANGES for cp in range(lo, hi + 1)) + ("\u0964", "\u0965", "\u200c", "\u200d")
CHAR_TO_ID = _CHAR_TO_ID = {ch: idx for idx, ch in enumerate(SYMBOLS)}
VOCAB_SIZE = len(SYMBOLS)
_UNK_ID, _EOS_ID, _SPACE_ID = CHAR_TO_ID[UNK], CHAR_TO_ID[EOS], CHAR_TO_ID[" "]
_MODE_IDS = {m: CHAR_TO_ID[m] for m in MODES}
_NUKTA_COMPOSE = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"))
_INDEP, _VSIGN, _CONS, _LV, _PUNC, _DIG = map(frozenset, (
    "অআইঈউঊঋএঐওঔ", "\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09d7",
    "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ\u09dc\u09dd\u09df\u09ce", "aeiouAEIOU", ".,!?;:'\"()-\u2013\u2014/\\|।॥", "০১২৩৪৫৬৭৮৯",
))
_ARTIC = tuple(map(frozenset, (
    "কখগঘঙ\u0982kKgGcCqQxX", "চছজঝঞশষসয\u09dfjJyYsSzZ", "টঠডঢণ\u09dc\u09ddrR", "তথদধনলর\u09cetTdDnNlL", "পফবভমpPbBfFvVmMwW",
    "খঘছঝঠঢথধফভ\u09ddহ\u0983hH", "গঘঙজঝঞডঢণদধনবভমযরলহ\u09dc\u09dd\u09dfঙঞণনম\u0981\u0982শষসচছgGjJdDbBvVzZmMnNlLrRyYwWsS",
)))
_QUADS: dict[tuple[float, ...], tuple[tuple[float, ...], ...]] = {}

def _build_quad(ch: str) -> tuple[tuple[float, ...], ...]:
    cp, is_lat = (ord(ch) if len(ch) == 1 else 0), ("a" <= ch <= "z") or ("A" <= ch <= "Z")
    b = (
        float(0x0980 <= cp <= 0x09FF or ch in "\u0964\u0965"), float(is_lat), float("A" <= ch <= "Z"),
        float(("0" <= ch <= "9") or ch in _DIG), float(ch == " "), float(ch in _PUNC), 0.0, 0.0,
        float(ch in _INDEP or ch in _VSIGN or ch in _LV), float(ch in _VSIGN), float(ch in _CONS or (is_lat and ch not in _LV)),
        float(ch == "\u09cd"), float(ch in "\u0981\u0982\u0983"), *(float(ch in s) for s in _ARTIC),
    )
    return _QUADS.setdefault(b, (b, b[:6] + (1.0, 0.0) + b[8:], b[:6] + (0.0, 1.0) + b[8:], b[:6] + (1.0, 1.0) + b[8:]))

_CHAR_FEATS = tuple(_build_quad(chr(cp)) for cp in range(0x0A00))
_ZERO_FEAT, _DEFAULT_ENTRY = _CHAR_FEATS[0][0], (_UNK_ID, _CHAR_FEATS[0])
_FAST_LUT = {
    **{chr(cp): (CHAR_TO_ID.get(chr(cp), _UNK_ID), _CHAR_FEATS[cp]) for cp in (*range(32, 127), 0x0964, 0x0965, *range(0x0980, 0x0A00))},
    "\u200c": (CHAR_TO_ID["\u200c"], _CHAR_FEATS[0]), "\u200d": (CHAR_TO_ID["\u200d"], _CHAR_FEATS[0]),
    "\u2013": (_UNK_ID, _build_quad("\u2013")), "\u2014": (_UNK_ID, _build_quad("\u2014")),
}
_SPACE_FEAT = _FAST_LUT[" "][1][0]

def normalize_input(text: str) -> str:
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
        if "\u09bc" in text:
            for src, dst in _NUKTA_COMPOSE:
                if src in text: text = text.replace(src, dst)
    return " ".join(text.split())

def char_features(ch: str, is_word_start: bool, is_word_end: bool) -> list[float]:
    return list(_FAST_LUT.get(ch, _DEFAULT_ENTRY)[1][is_word_start | (is_word_end << 1)])

@lru_cache(maxsize=32768)
def _encode_word(word: str) -> tuple[tuple[int, ...], tuple[tuple[float, ...], ...]]:
    g, d = _FAST_LUT.get, _DEFAULT_ENTRY
    if len(word) == 1:
        cid, q = g(word, d); return (cid,), (q[3],)
    entries = [g(ch, d) for ch in word]
    return tuple(c for c, _ in entries), (entries[0][1][1], *(q[0] for _, q in entries[1:-1]), entries[-1][1][2])

def encode_source(text: str, mode: str, max_len: int = 256, *, on_overflow: str = "truncate") -> tuple[list[int], list[tuple[float, ...]]]:
    """Encode ``(mode, text)`` into ``(ids, features[L, 20])``.

    ``on_overflow`` may be ``"truncate"`` (legacy default) or ``"raise"`` to fail loudly on inputs exceeding ``max_len - 2``.
    """
    if (mode_id := _MODE_IDS.get(mode)) is None: raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if on_overflow not in ("truncate", "raise"):
        raise ValueError(f"on_overflow must be 'truncate' or 'raise', got {on_overflow!r}")
    norm = normalize_input(text)
    limit = max_len - 2
    if len(norm) > limit and on_overflow == "raise":
        raise ValueError(f"Sense input length {len(norm)} exceeds max_len-2 ({limit}); use encode_source_chunks() or SenseONNX.run_stream()")
    s, ids, feats = norm[:limit], [mode_id], [_ZERO_FEAT]
    if s:
        words, ew, sp_id, sp_f = s.split(" "), _encode_word, _SPACE_ID, _SPACE_FEAT
        if words[0]: wi, wf = ew(words[0]); ids.extend(wi); feats.extend(wf)
        for w in words[1:]:
            ids.append(sp_id); feats.append(sp_f)
            if w: wi, wf = ew(w); ids.extend(wi); feats.extend(wf)
    ids.append(_EOS_ID); feats.append(_ZERO_FEAT)
    return ids, feats


def encode_source_chunks(text: str, mode: str, max_len: int = 256, overlap: int = 36) -> list[tuple[list[int], list[tuple[float, ...]], str]]:
    """Split arbitrarily long text into word-boundary overlapping windows <= max_len-2 chars."""
    limit = max(16, max_len - 2)
    norm = normalize_input(text)
    if len(norm) <= limit:
        ids, feats = encode_source(norm, mode, max_len)
        return [(ids, feats, norm)]
    words = norm.split(" ")
    out: list[tuple[list[int], list[tuple[float, ...]], str]] = []
    i, n = 0, len(words)
    while i < n:
        cur: list[str] = []
        cur_len = 0
        j = i
        while j < n:
            add = len(words[j]) + (1 if cur else 0)
            if cur and cur_len + add > limit:
                break
            cur.append(words[j][:limit] if not cur and len(words[j]) > limit else words[j])
            cur_len += add
            j += 1
        chunk_txt = " ".join(cur)
        c_ids, c_feats = encode_source(chunk_txt, mode, max_len)
        out.append((c_ids, c_feats, chunk_txt))
        if j >= n:
            break
        # Step back by overlap characters on word boundaries while guaranteeing forward progress
        back_len, next_i = 0, j
        while next_i > i + 1 and back_len + len(words[next_i - 1]) + 1 <= overlap:
            next_i -= 1
            back_len += len(words[next_i]) + 1
        i = next_i if next_i > i else j
    return out

_META_ID = {"frontend": "shobdo-sense", "version": FRONTEND_VERSION, "symbols": list(SYMBOLS), "feature_dim": FEATURE_DIM}
_META_FP = hashlib.sha256(json.dumps(_META_ID, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_P2I_CACHE: dict[tuple, dict[str, int]] = {}

def _pieces_cache_key(pieces: list[str] | tuple[str, ...]) -> tuple:
    n = len(pieces)
    if n == 0: return (0,)
    # Content-derived key eliminates GC id() address-reuse aliasing
    stride = max(1, n // 16)
    return (n, tuple(pieces[i] for i in range(0, n, stride)), pieces[-1])

def mix_latin_bias_ids(text: str, pieces: list[str] | tuple[str, ...]) -> list[int]:
    """Return sorted SentencePiece IDs (>2) anchoring source Latin words during <mix> decoding."""
    words = _LATIN_WORD_RE.findall(text)
    if not words: return []
    ck = _pieces_cache_key(pieces)
    if (p2i := _P2I_CACHE.get(ck)) is None:
        p2i = {p: i for i, p in enumerate(pieces) if i > 2}
        if len(_P2I_CACHE) > 8: _P2I_CACHE.clear()
        _P2I_CACHE[ck] = p2i
    ids: set[int] = set()
    for w in words:
        for v in (w, w.lower(), w.capitalize()):
            hit = False
            for key in ("\u2581" + v, v):
                if (tid := p2i.get(key)) is not None:
                    ids.add(tid); hit = True
            if not hit:
                for cand in ("\u2581" + v, v):
                    pos, seg = 0, []
                    while pos < len(cand):
                        best = None
                        for end in range(len(cand), pos + 1, -1):
                            if (tid := p2i.get(cand[pos:end])) is not None:
                                best = (end, tid); break
                        if best is None: seg = []; break
                        pos, tid = best; seg.append(tid)
                    if seg: ids.update(seg); break
    return sorted(ids)

def frontend_meta() -> dict: return {**_META_ID, "symbols": list(SYMBOLS), "fingerprint": _META_FP}
