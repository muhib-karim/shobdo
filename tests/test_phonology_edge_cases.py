"""Expanded edge-case unit tests for Shobdo's Bengali phonological front-end."""
from __future__ import annotations

import subprocess

from shobdo_voice.text import DANDA, DOUBLE_DANDA, BOS, EOS, SP, UNK, WEIGHT_HEAVY, WEIGHT_LIGHT, WEIGHT_NONE, expand_numbers, normalize_bangla, number_to_bangla, phonemize, trace_text, word_to_phonemes
from tests._helpers import REPO_ROOT


def _ph(word: str, mode: str = "phonological") -> str:
    phones, _, unk = word_to_phonemes(word, mode=mode)
    assert not unk, f"unexpected unknown chars {unk} in {word!r}"
    return " ".join(phones)


def test_conjuncts_phalas_and_zwj_edge_cases():
    for w, exp in (("র\u200d্যাব", "r y E b"), ("উদ্বেগ", "u d b e g"), ("দিগ্বিজয়", "d i g b i j O y"), ("স্বপ্ন", "S O p n o"), ("দ্বার", "d a r"),
                   ("বাল্মীকি", "b a l m i k i"), ("আত্মা", "a t t a~"), ("লক্ষ্মী", "l o k k h i~"), ("শ্মশান", "S O~ S a n"),
                   ("প্রথম", "p r o t h O m"), ("প্রকাশ", "p r o k a S"), ("অক্ষর", "o k k h O r"), ("পুণ্য", "p u n n o")):
        assert _ph(w) == exp


def test_nukta_decomposed_and_composed_equivalence():
    for decomp, comp in (("বা\u09a1\u09bcি", "বা\u09dcি"), ("গা\u09a2\u09bc", "গা\u09dd"), ("সম\u09af\u09bc", "সম\u09df")):
        p1, p2 = phonemize(decomp), phonemize(comp)
        assert p1.ids == p2.ids and p1.weight == p2.weight and not p1.unknown


def test_bangla_and_ascii_numerals():
    for n, exp in ((0, "শূন্য"), (-42, "মাইনাস বিয়াল্লিশ"), (100, "একশো"), (105, "একশো পাঁচ"), (1000, "এক হাজার"), (100_000, "এক লক্ষ"), (10_000_000, "এক কোটি"), (2026, "দুই হাজার ছাব্বিশ")):
        assert number_to_bangla(n) == exp
    bn_t, as_t = "২০২৬ সালে ১০৫ জন মানুষ", "2026 সালে 105 জন মানুষ"
    assert normalize_bangla(bn_t) == normalize_bangla(as_t) and phonemize(bn_t).ids == phonemize(as_t).ids
    phone = expand_numbers("০১৭১২৩৪৫৬৭৮")
    assert phone == "শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট" and not phonemize(phone).unknown


def test_mixed_bangla_english_punctuation_and_quotes():
    p_d = phonemize("“আমি”, বাংলা; গান: গাই।।")
    assert (p_d.symbols[0], p_d.symbols[-1]) == (BOS, EOS) and DOUBLE_DANDA in p_d.symbols and "," in p_d.symbols and not p_d.unknown
    p_dup = phonemize("  কেন   এখন   ???   ভালো!!!  ")
    for idx, sym in enumerate(p_dup.symbols):
        if sym in (",", "?", "!", DANDA, DOUBLE_DANDA):
            assert p_dup.symbols[idx - 1] != SP
    assert p_dup.symbols.count("?") == 1 and p_dup.symbols.count("!") == 1
    p_mix = phonemize("আমি (১০০%) - hello.")
    assert (DANDA in p_mix.symbols or "," in p_mix.symbols) and UNK in p_mix.symbols and "%" in p_mix.unknown and "h" in p_mix.unknown
    for empty_case in ("", "   \t\n  ", "।?!...", "()\"\""):
        try:
            phonemize(empty_case)
            assert False
        except ValueError:
            pass


def test_minimal_pairs_and_prosodic_weights():
    for fw, tw in (("বাড়ি", "বারি"), ("পড়া", "পরা"), ("শাড়ি", "সারি")):
        pf, pt = _ph(fw), _ph(tw)
        assert "R" in pf.split() and "r" in pt.split() and pf != pt
    for nw, ow in (("কাঁটা", "কাটা"), ("চাঁদ", "চাদ"), ("হাঁস", "হাস"), ("বাঁশ", "বাশ")):
        pn, po = _ph(nw), _ph(ow)
        assert "a~" in pn.split() and "a" in po.split() and pn != po
    for w, exp in (("টাকা", "w a k a"), ("তাকা", "t a k a"), ("ডাল", "q a l"), ("দাল", "d a l"), ("অতি", "o t i"), ("অসৎ", "O S O t"), ("দেখা", "d E k h a"), ("দেখি", "d e k h i")):
        assert _ph(w) == exp
    ph1, w1, _ = word_to_phonemes("বাল্মীকি")
    ph2, w2, _ = word_to_phonemes("অসৎ")
    assert ph1 == ["b", "a", "l", "m", "i", "k", "i"] and w1 == [WEIGHT_NONE, WEIGHT_HEAVY, WEIGHT_NONE, WEIGHT_NONE, WEIGHT_LIGHT, WEIGHT_NONE, WEIGHT_LIGHT]
    assert ph2 == ["O", "S", "O", "t"] and w2 == [WEIGHT_HEAVY, WEIGHT_NONE, WEIGHT_HEAVY, WEIGHT_NONE]
    by_word = {w["word"]: w for w in trace_text("অতি সুন্দর বাড়ি ও বারি, হঠাৎ দুঃখ এলো।")["words"]}
    assert by_word["অতি"]["changed"] is True
    for wd, rl in (("অতি", "vowel_harmony"), ("হঠাৎ", "khanda_ta"), ("দুঃখ", "visarga_gemination")):
        assert any(r["rule"] == rl for r in by_word[wd]["rules"])


def test_phonology_v02_general_rules():
    for w, exp in (("সূর্য", "S u r j o"), ("ধর্ম", "d h O r m o"), ("হ্যাঁ", "h E~"), ("চিহ্ন", "c i n n h o"), ("আহ্লাদ", "a l l h a d"),
                   ("স্বাস্থ্য", "S a s t h o"), ("লক্ষ্য", "l o k k h o"), ("তখনও", "t O k h O n o"), ("এখনই", "E k h O n i"),
                   ("হয়েছে", "h O e c h e"), ("দেয়", "d e y"), ("সময়", "S O m O y"), ("শ্রম", "s r o m"), ("স্কুল", "s k u l"),
                   ("মুখ", "m u k"), ("লাভ", "l a b"), ("ফুটপাথ", "p h u w p a t"), ("খ্রিস্টান", "k h r i s w a n"),
                   ("চ্যানেলটি", "c E n e l w i"), ("রাজনৈতিক", "r a j n oi t i k")):
        assert _ph(w) == exp


def test_js_phonology_hna_trace_has_hasanta():
    res = subprocess.run(["node", "--input-type=module", "-e", "import { traceText } from './web/src/phonology.js'; console.log(JSON.stringify(traceText('চিহ্ন').words[0].rules));"],
                         cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert "হ্ন -> /nnʰ/" in res.stdout
