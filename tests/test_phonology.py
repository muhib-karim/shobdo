"""Unit tests for Shobdo's Bengali phonological front-end."""
from __future__ import annotations

from shobdo_voice.text import BOS, DANDA, EOS, SYMBOLS, SYMBOL_TO_ID, normalize_bangla, number_to_bangla, phonemize, trace_text, word_to_phonemes


def ph(word: str, mode: str = "phonological") -> str:
    phones, _, unk = word_to_phonemes(word, mode=mode)
    assert not unk, f"unexpected unknown chars {unk} in {word}"
    return " ".join(phones)


def test_inventory_invariants():
    assert len(SYMBOLS) == len(set(SYMBOLS)) == 46 and SYMBOL_TO_ID["<pad>"] == 0


def test_schwa_deletion_final():
    assert ph("কলম") in ("k O l O m", "k O l o m") and not ph("কলম").endswith("O") and not ph("দেশ").endswith("O")
    for w, exp in (("দেশ", "d e S"), ("মানুষ", "m a n u S"), ("বাংলাদেশ", "b a N l a d e S")):
        assert ph(w) == exp


def test_schwa_preserved_after_conjunct_and_lexical_exceptions():
    for w, exp in (("শব্দ", "S O b d o"), ("রক্ত", "r O k t o"), ("গল্প", "g O l p o"), ("ছোট", "c h o w o"), ("বড়", "b o R o"), ("কত", "k o t o")):
        assert ph(w) == exp


def test_schwa_deletion_medial():
    assert ph("পাগলা") == "p a g l a" and ph("জানালা") in ("j a n a l a", "j a n l a") and ph("আমড়া") == "a m R a"


def test_vowel_harmony_o_raising():
    for w, exp in (("অতি", "o t i"), ("নদী", "n o d i"), ("মধু", "m o d h u"), ("কবি", "k o b i"), ("ছবি", "c h o b i"), ("মন", "m o n")):
        assert ph(w) == exp


def test_ae_lowering():
    for w, exp in (("এক", "E k"), ("এখন", "E k h O n"), ("কেন", "k E n o"), ("দেখা", "d E k h a")):
        assert ph(w) == exp


def test_special_conjuncts_and_phalas():
    for w, exp in (("ক্ষমা", "k h O m a"), ("শিক্ষা", "S i k k h a"), ("জ্ঞান", "g E~ n"), ("বিজ্ঞান", "b i g g a~ n"),
                   ("ব্যথা", "b E t h a"), ("ব্যক্তি", "b e k t i"), ("সত্য", "S O t t o"), ("স্বাধীন", "S a d h i n"),
                   ("বিশ্ব", "b i S S o"), ("স্মরণ", "S O~ r O n"), ("জন্ম", "j O n m o"), ("পদ্মা", "p O d d a~"),
                   ("ব্রাহ্মণ", "b r a m m h O n"), ("সহ্য", "S O j j h o")):
        assert ph(w) == exp


def test_retroflex_flap_and_nasal_minimal_pairs():
    assert (ph("বাড়ি"), ph("বারি"), ph("কাঁটা"), ph("কাটা"), ph("চাঁদ")) == ("b a R i", "b a r i", "k a~ w a", "k a w a", "c a~ d")
    assert ph("বাড়ি") != ph("বারি") and ph("কাঁটা") != ph("কাটা")


def test_sibilant_dental_context():
    for w, exp in (("রাস্তা", "r a s t a"), ("স্থান", "s t h a n"), ("শান্তি", "S a n t i")):
        assert ph(w) == exp


def test_khanda_ta_and_visarga_and_numbers():
    assert ph("হঠাৎ") == "h O w h a t" and ph("দুঃখ") == "d u k k h o" and number_to_bangla(2026) == "দুই হাজার ছাব্বিশ"
    assert "দুই হাজার ছাব্বিশ" in normalize_bangla("২০২৬ সাল")


def test_phonological_differs_from_naive_baseline():
    changed = [w["word"] for w in trace_text("আমি বাংলায় গান গাই। বিজ্ঞান ও স্বাধীন দেশ।")["words"] if w["changed"]]
    assert all(w in changed for w in ("বিজ্ঞান", "স্বাধীন", "দেশ"))
    p = phonemize("আমি বাংলায় গান গাই।")
    assert p.symbols[0] == BOS and p.symbols[-1] == EOS and DANDA in p.symbols and not p.unknown
