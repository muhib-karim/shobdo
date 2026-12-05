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
