"""15 production-incident regression tests for shobdo_norm and Phonology v2.0 (Py<->JS parity)."""
from __future__ import annotations

import json
import subprocess

from tests._helpers import REPO_ROOT


def _ph(word: str, *, rules: str = "v2", schema: int = 1) -> str:
    from shobdo_voice.text import word_to_phonemes
    phones, _, unk = word_to_phonemes(word, mode="phonological", rules=rules, schema=schema)
    assert not unk, f"unexpected unknown chars {unk} in {word!r}"
    return " ".join(phones)


def test_01_tatsama_prefix_medial_schwa():
    for w, exp in (("বিপরীত", "b i p o r i t"), ("অপরাধী", "O p o r a d h i")):
        assert _ph(w) == exp


def test_02_tatsama_final_o_suffixes():
    for w, exp in (("আশাহত", "a S a h O t o"), ("প্রসারিত", "p r o S a r i t o"), ("সংসদীয়", "S O N S o d i o"), ("জলীয়", "j o l i o")):
        assert _ph(w) == exp


def test_03_verb_harmony_across_deleted_schwa():
    for w, exp in (("করছি", "k o r c h i"), ("বলছি", "b o l c h i"), ("করেছি", "k o r e c h i"), ("নজরুল", "n o j r u l")):
        assert _ph(w) == exp


def test_04_high_vowel_ae_cancellation():
    assert _ph("দেখেছি") == "d e k h e c h i" and _ph("দেখা") == "d E k h a"


def test_05_loanword_final_cluster_schwa_drop():
    for w, exp in (("কালভার্ট", "k a l b h a r w"), ("ব্যাঙ্ক", "b E N k"), ("শব্দ", "S O b d o")):
        assert _ph(w) == exp


def test_06_jophola_cya_vs_cy_before_high_vowel():
    assert _ph("ব্যাঙ্কিং") == "b E N k i N" and _ph("ব্যক্তি") == "b e k t i"


def test_07_coda_pha_non_deaspiration_and_v2_f():
    assert _ph("আফশোস", schema=1) == "a p h S o s" and _ph("আফশোস", schema=2) == "a f S o s"
    assert _ph("মুখ", schema=1) == "m u k" and _ph("লাভ", schema=1) == "l a b"


def test_08_closed_compound_split_and_secondary_heavy_weight():
    from shobdo_voice.text import WEIGHT_HEAVY, word_to_phonemes
    phones, weights, unk = word_to_phonemes("ভারতসচিব", mode="phonological", rules="v2", schema=1)
    assert not unk and " ".join(phones) == "b h a r o t S o c i b"
    assert weights[2] == WEIGHT_HEAVY and weights[7] == WEIGHT_HEAVY


def test_09_hyphen_compound_vs_range_vs_negative():
    from shobdo_norm import normalize_text
    from shobdo_voice.text import SP, phonemize
    p = phonemize("মা-বাবা", rules="v2", normalize=True)
    assert SP in p.symbols and "," not in p.symbols
    for src, exp in (("১০-১৫", "দশ থেকে পনেরো"), ("-৪২", "মাইনাস বিয়াল্লিশ"), ("-12.5%", "মাইনাস বারো দশমিক পাঁচ শতাংশ"),
                     ("-42.5", "মাইনাস বিয়াল্লিশ দশমিক পাঁচ"), ("-৳50", "মাইনাস পঞ্চাশ টাকা"), ("২য়", "দ্বিতীয়"), ("৩য়", "তৃতীয়")):
        assert normalize_text(src) == exp


def test_10_taka_indian_grouping_and_paisa():
    from shobdo_norm import normalize_text
    from shobdo_voice.text import DANDA, phonemize
    norm = normalize_text("৳১,২৫,০০০.৫০")
    assert norm == "এক লক্ষ পঁচিশ হাজার টাকা পঞ্চাশ পয়সা" and normalize_text(norm) == norm
    t50 = normalize_text("৳50.75")
    assert t50 == "পঞ্চাশ টাকা পঁচাত্তর পয়সা" and normalize_text(t50) == t50
    p = phonemize("৳১,২৫,০০০.৫০", rules="v2", normalize=True)
    assert "," not in p.symbols and DANDA not in p.symbols and not p.unknown


def test_11_abbreviation_decimal_unit_and_trailing_danda():
    from shobdo_norm import normalize_text
    from shobdo_voice.text import DANDA, phonemize
    src = "ড. মো. করিমের জ্বর ৯৮.৬°F।"
    assert normalize_text(src) == "ডক্টর মোহাম্মদ করিমের জ্বর আটানব্বই দশমিক ছয় ডিগ্রি ফারেনহাইট।"
    p = phonemize(src, rules="v2", normalize=True)
    assert p.symbols.count(DANDA) == 1 and p.symbols[-2] == DANDA and not p.unknown


def test_12_colloquial_visarga_abbreviation():
    from shobdo_norm import normalize_text
    from shobdo_voice.text import phonemize
    assert normalize_text("মোঃ কামাল") == "মোহাম্মদ কামাল"
    assert "k k" not in " ".join(phonemize("মোঃ কামাল", rules="v2", normalize=True).symbols)


def test_13_dates_and_century_vs_2000s_years():
    from shobdo_norm import normalize_text
    assert normalize_text("১৬ই ডিসেম্বর ১৯৭১ ও ২৬/০৩/২০২৬") == "ষোলোই ডিসেম্বর উনিশশো একাত্তর ও ছাব্বিশে মার্চ দুই হাজার ছাব্বিশ"


def test_14_phone_vs_koti_bilingual_and_legacy_normalize_false():
    from shobdo_norm import normalize_text
    from shobdo_voice.text import UNK, phonemize
    assert normalize_text("+৮৮০১৭১২-৩৪৫৬৭৮") == "প্লাস আট আট শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট"
    assert normalize_text("১,০০,০০,০০,০০০") == "একশো কোটি"
    bi = normalize_text("BBC ও AI-এর COVID-19 meeting")
    for tok in ("বি বি সি", "এ আই", "কোভিড", "উনিশ", "মিটিং"):
        assert tok in bi
    p_bi = phonemize("BBC ও AI-এর COVID-19 meeting", rules="v2", normalize=True)
    assert UNK not in p_bi.symbols and not p_bi.unknown
    p_leg = phonemize("আমি (১০০%) - hello.", normalize=False)
    assert UNK in p_leg.symbols and "%" in p_leg.unknown and "h" in p_leg.unknown


def test_15_append_only_schema_projection_split_and_py_js_parity():
    from shobdo_norm import normalize_text
    from shobdo_voice.align import ALIGNER_LABELS, AlignmentSettings
    from shobdo_voice.text import SYMBOLS_V1, SYMBOLS_V2, frontend_fingerprint, phonemize, project_v2_to_v1, split_utterances, validate_schema_ids

    schema = json.loads((REPO_ROOT / "schemas" / "symbols.json").read_text(encoding="utf-8"))
    assert tuple(schema["voice"]["v1"]) == SYMBOLS_V1 and tuple(schema["voice"]["v2"]) == SYMBOLS_V2
    assert SYMBOLS_V2[:46] == SYMBOLS_V1 and len(SYMBOLS_V1) == 46 and len(SYMBOLS_V2) == 67
    assert frontend_fingerprint(1) == "c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d"
    assert frontend_fingerprint(2) != frontend_fingerprint(1)

    p_v2 = phonemize("আফশোস", rules="v2", schema=2)
    raised = False
    try:
        validate_schema_ids(p_v2.ids, expected_schema=1)
    except ValueError:
        raised = True
    assert raised, "schema=2 IDs into schema=1 must raise ValueError"
    projected = project_v2_to_v1(p_v2.ids)
    assert all(0 <= i < 46 for i in projected)
    validate_schema_ids(projected, expected_schema=1)

    chunks = split_utterances("। ".join(["আমি বাংলায় গান গাই এবং বাংলাদেশের নদীগুলো খুব সুন্দর"] * 20) + "।", max_tokens=80)
    assert len(chunks) >= 3 and all(len(phonemize(c, rules="v2", normalize=True).ids) <= 96 for c in chunks)
    assert AlignmentSettings().min_pause_frames == 5 and "f" in ALIGNER_LABELS and "oi~" in ALIGNER_LABELS

    norm_cases = [
        "১০-১৫", "-৪২", "-12.5%", "-42.5", "-৳50", "৳50.75", "২য়", "৩য়", "৳১,২৫,০০০.৫০",
        "ড. মো. করিমের জ্বর ৯৮.৬°F।", "মোঃ কামাল", "১৬ই ডিসেম্বর ১৯৭১ ও ২৬/০৩/২০২৬", "+৮৮০১৭১২-৩৪৫৬৭৮",
        "১,০০,০০,০০,০০০", "BBC ও AI-এর COVID-19 meeting",
        "\u202eবাংলাদেশ\u202c \u2066ঢাকা\u2069 \u200eকলকাতা\u200f", "\ufeffবাংলা\u200bদেশ\u00a0সুন্দর", "\u202a\u202b\u202dর\u200d\u09cdযাব\u202c \u2067\u2068আ\u200cমি\u2069",
    ]
    assert normalize_text("\u202eবাংলাদেশ\u202c \u2066ঢাকা\u2069 \u200eকলকাতা\u200f") == "বাংলাদেশ ঢাকা কলকাতা"
    assert normalize_text("\ufeffবাংলা\u200bদেশ\u00a0সুন্দর") == "বাংলাদেশ সুন্দর"
    assert normalize_text("\u202a\u202b\u202dর\u200d\u09cdযাব\u202c \u2067\u2068আ\u200cমি\u2069") == "র\u200d\u09cdযাব আমি"
    assert not phonemize("\u202eবাংলাদেশ\u202c \u2066ঢাকা\u2069 \u200eকলকাতা\u200f", rules="v2", schema=2, normalize=True).unknown

    v2_cases = [
        "বিপরীত অপরাধী আশাহত প্রসারিত সংসদীয়।", "করছি বলছি করেছি দেখেছি দেখা নজরুল।",
        "কালভার্ট ব্যাঙ্ক শব্দ ব্যাঙ্কিং ব্যক্তি।", "আফশোস মুখ লাভ ভারতসচিব মা-বাবা।",
        "ড. মো. করিমের জ্বর ৯৮.৬°F।", "BBC ও AI-এর COVID-19 meeting।", "\u202eবাংলাদেশ\u202c \u2066র\u200d\u09cdযাব\u2069।",
    ]
    py_norm = {s: normalize_text(s) for s in norm_cases}
    py_v2 = {s: {
        "s1": {"ids": list(phonemize(s, rules="v2", schema=1, normalize=True).ids), "weights": list(phonemize(s, rules="v2", schema=1, normalize=True).weight)},
        "s2": {"ids": list(phonemize(s, rules="v2", schema=2, normalize=True).ids), "weights": list(phonemize(s, rules="v2", schema=2, normalize=True).weight)},
    } for s in v2_cases}
    js = f"""
import {{ normalizeText }} from './web/src/normalizer.js';
import {{ phonemize }} from './web/src/phonology.js';
import {{ normalizeText as normalizeTextTs }} from './packages/phonology/src/index.ts';
for (const [src, exp] of Object.entries({json.dumps(py_norm, ensure_ascii=False)})) {{
  const got = normalizeText(src), gotTs = normalizeTextTs(src);
  if (got !== exp || gotTs !== exp) {{ console.error('NORM MISMATCH:', src, exp, got, gotTs); process.exit(1); }}
  if (normalizeText(got) !== got || normalizeTextTs(gotTs) !== gotTs) {{ console.error('NORM NOT IDEMPOTENT:', src); process.exit(1); }}
}}
for (const [src, exp] of Object.entries({json.dumps(py_v2, ensure_ascii=False)})) {{
  const g1 = phonemize(src, 'phonological', {{ rules: 'v2', schema: 1, normalize: true }});
  const g2 = phonemize(src, 'phonological', {{ rules: 'v2', schema: 2, normalize: true }});
  if (JSON.stringify(g1.ids) !== JSON.stringify(exp.s1.ids) || JSON.stringify(g1.weights) !== JSON.stringify(exp.s1.weights)) process.exit(1);
  if (JSON.stringify(g2.ids) !== JSON.stringify(exp.s2.ids) || JSON.stringify(g2.weights) !== JSON.stringify(exp.s2.weights)) process.exit(1);
}}"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"JS parity failed:\n{res.stdout}\n{res.stderr}"

    sync_js = """
import fs from 'node:fs';
import { PHONOLOGY_V2_DATA } from './web/src/phonology_v2_data.js';
import { EN_BN_LEXICON } from './web/src/en_bn_lexicon.js';
if (JSON.stringify(PHONOLOGY_V2_DATA) !== JSON.stringify(JSON.parse(fs.readFileSync('./shobdo/rules/phonology_v2.json', 'utf8')))) process.exit(1);
if (JSON.stringify(EN_BN_LEXICON) !== JSON.stringify(JSON.parse(fs.readFileSync('./shobdo_norm/en_bn_lexicon.json', 'utf8')))) process.exit(1);"""
    sync_res = subprocess.run(["node", "--input-type=module", "-e", sync_js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert sync_res.returncode == 0, f"JS data drift:\n{sync_res.stdout}\n{sync_res.stderr}"
