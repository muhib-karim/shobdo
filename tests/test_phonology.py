"""Unit tests for Shobdo's Bengali phonological front-end."""

from shobdo_voice.text import (
    BOS,
    DANDA,
    EOS,
    SYMBOLS,
    SYMBOL_TO_ID,
    normalize_bangla,
    number_to_bangla,
    phonemize,
    trace_text,
    word_to_phonemes,
)


def ph(word: str, mode: str = "phonological") -> str:
    phones, _, unk = word_to_phonemes(word, mode=mode)
    assert not unk, f"unexpected unknown chars {unk} in {word}"
    return " ".join(phones)


def test_inventory_invariants():
    assert len(SYMBOLS) == len(set(SYMBOLS))
    assert len(SYMBOLS) == 46
    assert SYMBOL_TO_ID["<pad>"] == 0


def test_schwa_deletion_final():
    # Word-final inherent schwa deleted on simple consonants
    assert ph("কলম") == "k O l O m" or ph("কলম") in ("k O l O m", "k O l o m")
    assert not ph("কলম").endswith("O")
    assert not ph("দেশ").endswith("O")
    assert ph("দেশ") == "d e S"
    assert ph("মানুষ") == "m a n u S"
    assert ph("বাংলাদেশ") == "b a N l a d e S"


def test_schwa_preserved_after_conjunct_and_lexical_exceptions():
    # Final inherent schwa preserved as /o/ after clusters and common exceptions
    assert ph("শব্দ") == "S O b d o"
    assert ph("রক্ত") == "r O k t o"
    assert ph("গল্প") == "g O l p o"
    assert ph("ছোট") == "c h o w o"
    assert ph("বড়") == "b o R o"
    assert ph("কত") == "k o t o"


def test_schwa_deletion_medial():
    # Medial schwa deleted in open 3-syllable words
    assert ph("পাগলা") == "p a g l a"
    assert ph("জানালা") == "j a n a l a" or ph("জানালা") == "j a n l a"
    assert ph("আমড়া") == "a m R a"


def test_vowel_harmony_o_raising():
    # অ raises to /o/ before high vowels ই/ঈ/উ/ঊ
    assert ph("অতি") == "o t i"
    assert ph("নদী") == "n o d i"
    assert ph("মধু") == "m o d h u"
    assert ph("কবি") == "k o b i"
    assert ph("ছবি") == "c h o b i"
    assert ph("মন") == "m o n"


def test_ae_lowering():
    assert ph("এক") == "E k"
    assert ph("এখন") == "E k h O n"
    assert ph("কেন") == "k E n o"
    assert ph("দেখা") == "d E k h a"


def test_special_conjuncts_and_phalas():
    # ক্ষ initial vs medial
    assert ph("ক্ষমা") == "k h O m a"
    assert ph("শিক্ষা") == "S i k k h a"
    # জ্ঞ initial vs medial
    assert ph("জ্ঞান") == "g E~ n"
    assert ph("বিজ্ঞান") == "b i g g a~ n"
    # য-ফলা initial vs medial
    assert ph("ব্যথা") == "b E t h a"
    assert ph("ব্যক্তি") == "b e k t i"
    assert ph("সত্য") == "S O t t o"
    # ব-ফলা initial vs medial
    assert ph("স্বাধীন") == "S a d h i n"
    assert ph("বিশ্ব") == "b i S S o"
    # ম-ফলা initial vs medial
    assert ph("স্মরণ") == "S O~ r O n"
    assert ph("জন্ম") == "j O n m o"
    assert ph("পদ্মা") == "p O d d a~"
    # হ্ম & হ্য
    assert ph("ব্রাহ্মণ") == "b r a m m h O n"
    assert ph("সহ্য") == "S O j j h o"


def test_retroflex_flap_and_nasal_minimal_pairs():
    assert ph("বাড়ি") == "b a R i"
    assert ph("বারি") == "b a r i"
    assert ph("বাড়ি") != ph("বারি")
    assert ph("কাঁটা") == "k a~ w a"
    assert ph("কাটা") == "k a w a"
    assert ph("কাঁটা") != ph("কাটা")
    assert ph("চাঁদ") == "c a~ d"


def test_sibilant_dental_context():
    assert ph("রাস্তা") == "r a s t a"
    assert ph("স্থান") == "s t h a n"
    assert ph("শান্তি") == "S a n t i"


def test_khanda_ta_and_visarga_and_numbers():
    assert ph("হঠাৎ") == "h O w h a t"
    assert ph("দুঃখ") == "d u k k h o"
    assert number_to_bangla(2026) == "দুই হাজার ছাব্বিশ"
    assert "দুই হাজার ছাব্বিশ" in normalize_bangla("২০২৬ সাল")


def test_phonological_differs_from_naive_baseline():
    tr = trace_text("আমি বাংলায় গান গাই। বিজ্ঞান ও স্বাধীন দেশ।")
    changed_words = [w["word"] for w in tr["words"] if w["changed"]]
    assert "বিজ্ঞান" in changed_words
    assert "স্বাধীন" in changed_words
    assert "দেশ" in changed_words
    p = phonemize("আমি বাংলায় গান গাই।")
    assert p.symbols[0] == BOS
    assert p.symbols[-1] == EOS
    assert DANDA in p.symbols
    assert not p.unknown
