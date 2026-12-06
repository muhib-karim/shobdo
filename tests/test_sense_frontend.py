"""Unit tests for Shobdo Sense character + 20-dim articulatory front-end."""

from shobdo_sense.frontend import (
    CHAR_TO_ID,
    EOS,
    FEATURE_DIM,
    MODE_BN,
    MODE_DIALECT,
    MODE_FIX,
    MODE_MIX,
    SYMBOLS,
    VOCAB_SIZE,
    encode_source,
)


def test_vocab_and_modes():
    assert VOCAB_SIZE == len(SYMBOLS) == len(set(SYMBOLS))
    for m in (MODE_BN, MODE_MIX, MODE_DIALECT, MODE_FIX):
        assert m in CHAR_TO_ID


def test_encode_bilingual_articulatory_features():
    ids, feats = encode_source("ami office e যাব", MODE_MIX)
    assert ids[0] == CHAR_TO_ID[MODE_MIX]
    assert ids[-1] == CHAR_TO_ID[EOS]
    assert len(ids) == len(feats)
    assert all(len(f) == FEATURE_DIM for f in feats)
    # 'a' is Latin (feat[1]=1), word-start (feat[6]=1), vowel (feat[8]=1)
    assert feats[1][1] == 1.0 and feats[1][6] == 1.0 and feats[1][8] == 1.0
    # 'য' in 'যাব' is Bengali (feat[0]=1), consonant (feat[10]=1)
    bn_feats = [f for f in feats if f[0] == 1.0]
    assert len(bn_feats) == 3  # য, া, ব


def test_nukta_canonicalization_in_sense():
    ids1, _ = encode_source("বা\u09a1\u09bcি", MODE_FIX)
    ids2, _ = encode_source("বা\u09dcি", MODE_FIX)
    assert ids1 == ids2


def test_mix_latin_bias_ids_exact_and_subword():
    from shobdo_sense.frontend import mix_latin_bias_ids

    pieces = ["<pad>", "</s>", "<unk>", "\u2581office", "office", "\u2581meet", "ing", "\u2581কাল", "a"]
    ids = mix_latin_bias_ids("kal amar office e meeting ache", pieces)
    assert 3 in ids and 4 in ids
    assert 5 in ids and 6 in ids
    assert all(bad not in ids for bad in (0, 1, 2, 7, 8))
    assert mix_latin_bias_ids("আমি বাংলায় গান গাই", pieces) == []


def test_sense_decode_nfc_normalization():
    from shobdo import SenseONNX

    pieces = ["<pad>", "</s>", "<unk>", "[Barishal]", "\u2581বা\u09a1\u09bcি", "\u2581খে\u09af\u09bcেছ"]
    out = SenseONNX._decode_sp([3, 4, 5], pieces)
    assert out == "[Barishal] বা\u09dcি খে\u09dfেছ"
    assert "\u09bc" not in out


def test_data_builder_zero_overlap_assertion_catches_leakage():
    from shobdo_sense.data_builder import assert_no_split_overlap

    assert_no_split_overlap("ok", {"train": {"a", "b"}, "validation": {"c"}, "test": {"d"}})
    try:
        assert_no_split_overlap("leak", {"train": {"a", "b"}, "validation": {"b"}, "test": {"d"}})
    except ValueError as exc:
        assert "leak" in str(exc) and "train" in str(exc) and "validation" in str(exc)
    else:
        raise AssertionError("Expected ValueError on split overlap")


def test_indictts_zero_overlap_assertion_catches_leakage():
    from shobdo_voice.indictts import assert_no_split_overlap

    assert_no_split_overlap({"train": [{"text": "আমার বাংলা"}], "validation": [{"text": "অন্য বাক্য"}], "test": [{"text": "তৃতীয় বাক্য"}]})
    try:
        assert_no_split_overlap({"train": [{"text": "আমার বাংলা"}], "validation": [], "test": [{"text": "আমার বাংলা"}]})
    except ValueError as exc:
        assert "train" in str(exc) and "test" in str(exc)
    else:
        raise AssertionError("Expected ValueError on IndicTTS split overlap")
