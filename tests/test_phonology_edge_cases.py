"""Expanded edge-case unit tests for Shobdo's Bengali phonological front-end:
conjuncts/phalas, Bengali & ASCII numerals, mixed Bangla/English punctuation,
nukta canonicalization, minimal pairs, and Hayes-Lahiri prosodic weights.
"""

from __future__ import annotations

from shobdo_voice.text import (
    BOS,
    DANDA,
    DOUBLE_DANDA,
    EOS,
    SP,
    UNK,
    WEIGHT_HEAVY,
    WEIGHT_LIGHT,
    WEIGHT_NONE,
    expand_numbers,
    normalize_bangla,
    number_to_bangla,
    phonemize,
    trace_text,
    word_to_phonemes,
)


def _ph(word: str, mode: str = "phonological") -> str:
    phones, _, unk = word_to_phonemes(word, mode=mode)
    assert not unk, f"unexpected unknown chars {unk} in {word!r}"
    return " ".join(phones)


def test_conjuncts_phalas_and_zwj_edge_cases():
    # Special র‍্য (র + ZWJ + ্ + য) preserves /r y æ/ instead of ref assimilation
    assert _ph("র\u200d্যাব") == "r y E b"
    # Medial ব-ফলা keeps audible /b/ after গ/ম/ব and উদ- prefix
    assert _ph("উদ্বেগ") == "u d b e g"
    assert _ph("দিগ্বিজয়") == "d i g b i j O y"
    # Initial ব-ফলা is silent
    assert _ph("স্বপ্ন") == "S O p n o"
    assert _ph("দ্বার") == "d a r"
    # Medial ম-ফলা keeps /m/ after ল (বাল্মীকি), geminates + nasalizes elsewhere (আত্মা, লক্ষ্মী)
    assert _ph("বাল্মীকি") == "b a l m i k i"
    assert _ph("আত্মা") == "a t t a~"
    assert _ph("লক্ষ্মী") == "l o k k h i~"
    # Initial ম-ফলা silent + nasalizes vowel
    assert _ph("শ্মশান") == "S O~ S a n"
    # Initial র-ফলা raises inherent অ -> /o/
    assert _ph("প্রথম") == "p r o t h O m"
    assert _ph("প্রকাশ") == "p r o k a S"
    # অ raises before ক্ষ
    assert _ph("অক্ষর") == "o k k h O r"
    # Medial য-ফলা geminates (পুণ্য)
    assert _ph("পুণ্য") == "p u n n o"


def test_nukta_decomposed_and_composed_equivalence():
    pairs = [
        ("বা\u09a1\u09bcি", "বা\u09dcি"),      # বাড়ি
        ("গা\u09a2\u09bc", "গা\u09dd"),        # গাঢ়
        ("সম\u09af\u09bc", "সম\u09df"),        # সময়
    ]
    for decomposed, composed in pairs:
        p1 = phonemize(decomposed)
        p2 = phonemize(composed)
        assert p1.ids == p2.ids, f"nukta mismatch for {decomposed!r} vs {composed!r}"
        assert p1.weight == p2.weight
        assert not p1.unknown


def test_bangla_and_ascii_numerals():
    assert number_to_bangla(0) == "শূন্য"
    assert number_to_bangla(-42) == "মাইনাস বিয়াল্লিশ"
    assert number_to_bangla(100) == "একশো"
    assert number_to_bangla(105) == "একশো পাঁচ"
    assert number_to_bangla(1000) == "এক হাজার"
    assert number_to_bangla(100_000) == "এক লক্ষ"
    assert number_to_bangla(10_000_000) == "এক কোটি"
    assert number_to_bangla(2026) == "দুই হাজার ছাব্বিশ"

    # Bengali digits and ASCII digits produce identical normalized text & phoneme IDs
    bn_text = "২০২৬ সালে ১০৫ জন মানুষ"
    ascii_text = "2026 সালে 105 জন মানুষ"
    assert normalize_bangla(bn_text) == normalize_bangla(ascii_text)
    assert phonemize(bn_text).ids == phonemize(ascii_text).ids

    # >9-digit sequences (e.g., phone numbers) expand digit-by-digit
    phone = expand_numbers("০১৭১২৩৪৫৬৭৮")
    assert phone == "শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট"
    assert not phonemize(phone).unknown


def test_mixed_bangla_english_punctuation_and_quotes():
    # Quotes/brackets stripped, doubled danda -> ||, ASCII '.' -> |, dashes/semicolon/colon -> ','
    p_danda = phonemize("“আমি”, বাংলা; গান: গাই।।")
    assert p_danda.symbols[0] == BOS
    assert p_danda.symbols[-1] == EOS
    assert DOUBLE_DANDA in p_danda.symbols
    assert "," in p_danda.symbols
    assert not p_danda.unknown

    # No <sp> directly before punctuation, and duplicate punctuation collapses cleanly
    p_dup = phonemize("  কেন   এখন   ???   ভালো!!!  ")
    for idx, sym in enumerate(p_dup.symbols):
        if sym in (",", "?", "!", DANDA, DOUBLE_DANDA):
            assert p_dup.symbols[idx - 1] != SP, f"unexpected <sp> before {sym} in {p_dup.symbols}"
    assert p_dup.symbols.count("?") == 1
    assert p_dup.symbols.count("!") == 1

    # Mixed ASCII punctuation and Latin tokens degrade cleanly into <unk> + unknown list
    p_mix = phonemize('আমি (১০০%) - hello.')
    assert DANDA in p_mix.symbols or "," in p_mix.symbols
    assert UNK in p_mix.symbols
    assert "%" in p_mix.unknown
    assert "h" in p_mix.unknown

    # Pure whitespace or punctuation without pronounceable characters raises ValueError
    for empty_case in ("", "   \t\n  ", "।?!...", "()\"\""):
        raised = False
        try:
            phonemize(empty_case)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {empty_case!r}"


def test_minimal_pairs_and_prosodic_weights():
    # Retroflex flap vs alveolar tap minimal pairs
    for flap_w, tap_w in (("বাড়ি", "বারি"), ("পড়া", "পরা"), ("শাড়ি", "সারি")):
        pf, pt = _ph(flap_w), _ph(tap_w)
        assert "R" in pf.split() and "r" in pt.split()
        assert pf != pt

    # Nasalized vs oral vowel minimal pairs
    for nasal_w, oral_w in (("কাঁটা", "কাটা"), ("চাঁদ", "চাদ"), ("হাঁস", "হাস"), ("বাঁশ", "বাশ")):
        pn, po = _ph(nasal_w), _ph(oral_w)
        assert "a~" in pn.split() and "a" in po.split()
        assert pn != po

    # Retroflex vs dental stop minimal pairs
    assert _ph("টাকা") == "w a k a"
    assert _ph("তাকা") == "t a k a"
    assert _ph("ডাল") == "q a l"
    assert _ph("দাল") == "d a l"

    # Vowel harmony & front-low lowering minimal pairs
    assert _ph("অতি") == "o t i"
    assert _ph("অসৎ") == "O S O t"
    assert _ph("দেখা") == "d E k h a"
    assert _ph("দেখি") == "d e k h i"

    # Hayes-Lahiri prosodic weight invariants: word-initial vowel heavy (2),
    # medial open vowel light (1), closed/coda syllable heavy (2), consonants 0.
    phones, weights, _ = word_to_phonemes("বাল্মীকি")
    assert phones == ["b", "a", "l", "m", "i", "k", "i"]
    assert weights == [WEIGHT_NONE, WEIGHT_HEAVY, WEIGHT_NONE, WEIGHT_NONE, WEIGHT_LIGHT, WEIGHT_NONE, WEIGHT_LIGHT]

    phones2, weights2, _ = word_to_phonemes("অসৎ")
    assert phones2 == ["O", "S", "O", "t"]
    assert weights2 == [WEIGHT_HEAVY, WEIGHT_NONE, WEIGHT_HEAVY, WEIGHT_NONE]

    # Trace output exposes structured rule metadata for minimal-pair sentences
    tr = trace_text("অতি সুন্দর বাড়ি ও বারি, হঠাৎ দুঃখ এলো।")
    by_word = {w["word"]: w for w in tr["words"]}
    assert by_word["অতি"]["changed"] is True
    assert any(r["rule"] == "vowel_harmony" for r in by_word["অতি"]["rules"])
    assert any(r["rule"] == "khanda_ta" for r in by_word["হঠাৎ"]["rules"])
    assert any(r["rule"] == "visarga_gemination" for r in by_word["দুঃখ"]["rules"])


def test_phonology_v02_general_rules():
    # Ref+phala, initial হ্য, হ্ন/হ্ল, 3-cons phala & ক্ষ্য
    assert _ph("সূর্য") == "S u r j o"
    assert _ph("ধর্ম") == "d h O r m o"
    assert _ph("হ্যাঁ") == "h E~"
    assert _ph("চিহ্ন") == "c i n n h o"
    assert _ph("আহ্লাদ") == "a l l h a d"
    assert _ph("স্বাস্থ্য") == "S a s t h o"
    assert _ph("লক্ষ্য") == "l o k k h o"
    # Enclitic -ও/-ই schwa deletion
    assert _ph("তখনও") == "t O k h O n o"
    assert _ph("এখনই") == "E k h O n i"
    # Intervocalic য় hiatus vs preserved coda য়
    assert _ph("হয়েছে") == "h O e c h e"
    assert _ph("দেয়") == "d e y"
    assert _ph("সময়") == "S O m O y"
    # Sibilant cluster assimilation
    assert _ph("শ্রম") == "s r o m"
    assert _ph("স্কুল") == "s k u l"
    # Coda deaspiration preserving Cr/Cl onsets
    assert _ph("মুখ") == "m u k"
    assert _ph("লাভ") == "l a b"
    assert _ph("ফুটপাথ") == "p h u w p a t"
    assert _ph("খ্রিস্টান") == "k h r i s w a n"
    # General idx>=2 medial schwa deletion & ৈ/ৌ/ৃ trigger
    assert _ph("চ্যানেলটি") == "c E n e l w i"
    assert _ph("রাজনৈতিক") == "r a j n oi t i k"


def test_js_phonology_hna_trace_has_hasanta():
    from pathlib import Path
    import subprocess

    res = subprocess.run(
        ["node", "--input-type=module", "-e", "import { traceText } from './web/src/phonology.js'; console.log(JSON.stringify(traceText('চিহ্ন').words[0].rules));"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "হ্ন -> /nnʰ/" in res.stdout, res.stdout
