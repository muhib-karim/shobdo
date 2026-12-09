"""Comprehensive 100+ Case Bengali Linguistic, Orthographic & Edge-Pipeline Adversarial Stress Suite.

Zero-dependency pure-Python stdlib stress suite testing every deterministic core component
of Shobdo across 10 explicit linguistic and edge-runtime categories:
  1. conjuncts_and_phala
  2. nukta_nfc_nfd_invariance
  3. schwa_deletion_and_vowel_harmony
  4. south_asian_numbers_currency_dates
  5. ssml_adversarial_and_prosody
  6. repair_guard_hallucination_traps
  7. ear_bigram_lm_and_oov_rescoring
  8. sense_articulatory_frontend_10modes
  9. unicode_control_zwj_adversarial
  10. error_anatomy_exact_invariants

CLI usage:
  python3 eval/bangla_linguistic_stress_suite.py [--json]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo import Phonology, VoiceONNX  # noqa: E402
from shobdo.pipeline import CalibratedRepairGuard  # noqa: E402
from shobdo_ear import route_to_sense_mode  # noqa: E402
from shobdo_ear.lm_rescore import (  # noqa: E402
    DEFAULT_MAX_LM_BYTES,
    CompactBigramLM,
    rescore_ctc_beam_hypotheses,
    tokenize_lm_text,
)
from shobdo_ear.vocab import normalize_transcript_nfc  # noqa: E402
from shobdo_interp.error_anatomy import (  # noqa: E402
    LINGUISTIC_CLASSES,
    align_bangla_sequences,
    analyze_corpus,
    classify_bangla_edit,
    display_bangla_token,
    normalize_bangla_text,
    parse_dialect_output,
    segment_bangla_graphemes,
)
from shobdo_norm.rules import normalize_text  # noqa: E402
from shobdo_read.vocab import is_valid_bengali_nfc, normalize_ocr_nfc  # noqa: E402
from shobdo_sense.frontend import (  # noqa: E402
    CHAR_TO_ID_V2,
    EOS as SENSE_EOS,
    FEATURE_DIM,
    MODES_V2,
    VOCAB_SIZE,
    VOCAB_SIZE_V2,
    encode_source,
    encode_source_chunks,
    frontend_meta as sense_frontend_meta,
    mix_latin_bias_ids,
    normalize_input as sense_normalize_input,
)
from shobdo_sense.streaming import REGIONS, RegionEMA, stitch_overlap_words, stream_chunks  # noqa: E402
from shobdo_voice.ssml import (  # noqa: E402
    BREAK_MS_MAX,
    BREAK_MS_MIN,
    PITCH_ST_MAX,
    PITCH_ST_MIN,
    RATE_MAX,
    RATE_MIN,
    parse_ssml,
)
from shobdo_voice.text import (  # noqa: E402
    BOS,
    DANDA,
    EOS,
    SYMBOLS_V1,
    SYMBOLS_V2,
    UNK,
    WEIGHT_HEAVY,
    frontend_fingerprint as voice_frontend_fingerprint,
    phonemize,
    project_v2_to_v1,
    trace_text,
    validate_schema_ids,
    word_to_phonemes,
)

SUITE_VERSION = "1.0.0"

STRESS_CATEGORIES: tuple[str, ...] = (
    "conjuncts_and_phala",
    "nukta_nfc_nfd_invariance",
    "schwa_deletion_and_vowel_harmony",
    "south_asian_numbers_currency_dates",
    "ssml_adversarial_and_prosody",
    "repair_guard_hallucination_traps",
    "ear_bigram_lm_and_oov_rescoring",
    "sense_articulatory_frontend_10modes",
    "unicode_control_zwj_adversarial",
    "error_anatomy_exact_invariants",
)

_DIGIT_RE = re.compile(r"[0-9\u09e6-\u09ef]")


def sanitize_finite(obj: Any) -> Any:
    """Recursively replace non-finite floats with None so JSON stays strictly finite."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(v) for v in obj]
    return str(obj)


def _case(
    case_id: str,
    focus: str,
    input_preview: str,
    expected_invariant: str,
    observed: str,
    passed: bool,
    advisory: str | None = None,
) -> dict[str, Any]:
    return {
        "id": case_id,
        "focus": focus,
        "input_preview": input_preview[:160],
        "expected_invariant": expected_invariant,
        "observed": observed[:240],
        "passed": bool(passed),
        "skipped": False,
        "advisory": advisory,
    }


def _summarize_category(
    category: str,
    title: str,
    components: str,
    cases: list[dict[str, Any]],
    t0: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total = len(cases)
    passed_n = sum(1 for c in cases if c["passed"])
    skipped_n = sum(1 for c in cases if c.get("skipped"))
    failed_n = total - passed_n - skipped_n
    advisories = [
        {"case_id": c["id"], "note": str(c["advisory"])}
        for c in cases
        if c.get("advisory")
    ]
    report: dict[str, Any] = {
        "category": category,
        "title": title,
        "components": components,
        "passed": failed_n == 0 and skipped_n == 0 and total > 0,
        "total_cases": total,
        "passed_cases": passed_n,
        "failed_cases": failed_n,
        "skipped_cases": skipped_n,
        "pass_rate_pct": round(100.0 * passed_n / max(total, 1), 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "advisories": advisories,
        "cases": cases,
    }
    if extra:
        report["metrics"] = extra
    return report


def _ph_str(word: str, *, rules: str = "v2", schema: int = 1) -> str:
    phones, _, unk = word_to_phonemes(word, mode="phonological", rules=rules, schema=schema)
    if unk:
        return f"UNK:{unk}"
    return " ".join(phones)


def _reference_levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Independent standard unit-cost Levenshtein DP used to cross-check error_anatomy."""
    m = len(seq_b)
    prev = list(range(m + 1))
    for i, a in enumerate(seq_a, 1):
        cur = [i] + [0] * m
        for j, b in enumerate(seq_b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if a == b else 1))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# Category 1: Conjuncts & Phala (3-consonant clusters, phalas, schema v1/v2, bn-IN/bn-BD)
# ---------------------------------------------------------------------------


def run_conjuncts_and_phala(repo_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []

    def _check_conj(
        cid: str,
        focus: str,
        text: str,
        required_subseq: tuple[str, ...],
        *,
        expected_rules: tuple[str, ...] = (),
        schema: int = 2,
    ) -> None:
        p1 = Phonology.phonemize(text, rules="v1", schema=1, normalize=True)
        p2 = Phonology.phonemize(text, rules="v2", schema=schema, normalize=True)
        validate_schema_ids(p1.ids, expected_schema=1)
        validate_schema_ids(p2.ids, expected_schema=schema)
        proj = project_v2_to_v1(p2.ids) if schema == 2 else list(p2.ids)
        validate_schema_ids(proj, expected_schema=1)
        tr_a = Phonology.trace(text, rules="v2", schema=schema, normalize=True)
        tr_b = Phonology.trace(text, rules="v2", schema=schema, normalize=True)
        fired = [r["rule"] for w in tr_a["words"] for r in w["rules"]]
        syms_str = " ".join(p2.symbols)
        sub_str = " ".join(required_subseq)
        ok = (
            len(p1.unknown) == 0
            and len(p2.unknown) == 0
            and UNK not in p1.symbols
            and UNK not in p2.symbols
            and p2.symbols[0] == BOS
            and p2.symbols[-1] == EOS
            and sub_str in syms_str
            and tr_a == tr_b
            and all(rule in fired for rule in expected_rules)
        )
        cases.append(_case(
            cid,
            focus,
            text,
            f"Valid v1/v2 IDs, 0 <unk>, deterministic trace, contains /{sub_str}/"
            + (f" with rules {expected_rules}" if expected_rules else ""),
            f"syms={syms_str} rules={fired}",
            ok,
        ))

    _check_conj("conj_3cons_kshma", "3_cons_kshma", "লক্ষ্মী সূক্ষ্ম", ("k", "k", "h", "i~"), expected_rules=("kshma",))
    _check_conj("conj_3cons_stra", "3_cons_stra", "স্ত্রী অস্ত্র বস্ত্র", ("s", "t", "r", "i"))
    _check_conj("conj_3cons_ntwa", "3_cons_ntwa", "সান্ত্বনা", ("S", "a", "n", "t"))
    _check_conj("conj_3cons_swasthya_boishishtya", "3_cons_sthya_shtya", "স্বাস্থ্য বৈশিষ্ট্য", ("S", "a", "s", "t", "h", "o"))
    _check_conj("conj_3cons_ucchwas_ntrya", "3_cons_cchwa_ntrya", "উচ্ছ্বাস স্বাতন্ত্র্য", ("u", "c", "c", "h", "a", "S"))
    _check_conj("conj_nja_cluster", "conj_nja", "অঞ্জলি রঞ্জন ব্যঞ্জন", ("n", "j"))
    _check_conj(
        "conj_gya_init_vs_medial",
        "conj_gya",
        "জ্ঞান বিজ্ঞান",
        ("g", "E~", "n", "<sp>", "b", "i", "g", "g", "a~", "n"),
        expected_rules=("gya_initial", "gya_medial"),
    )
    _check_conj(
        "conj_ksha_init_vs_medial",
        "conj_ksha",
        "ক্ষমা শিক্ষা",
        ("k", "h", "O", "m", "a", "<sp>", "S", "i", "k", "k", "h", "a"),
        expected_rules=("ksha_initial", "ksha_medial"),
    )
    _check_conj(
        "phala_rphola",
        "r_phala",
        "প্রথম প্রকাশ গ্রাম দ্রুত",
        ("p", "r", "o", "t", "h", "O", "m"),
        expected_rules=("rphola_raise_o",),
    )
    _check_conj(
        "phala_jophola",
        "y_phala",
        "ব্যথা ব্যক্তি সত্য র\u200d্যাব",
        ("b", "E", "t", "h", "a", "<sp>", "b", "e", "k", "t", "i", "<sp>", "S", "O", "t", "t", "o", "<sp>", "r", "y", "E", "b"),
        expected_rules=("jophola_initial_ae", "jophola_initial_raised", "jophola_geminate", "ry_cluster"),
    )
    _check_conj(
        "phala_reph",
        "reph_cluster",
        "ধর্ম সূর্য কার্য মার্চ",
        ("d", "h", "O", "r", "m", "o", "<sp>", "S", "u", "r", "j", "o"),
    )
    _check_conj(
        "phala_bophola",
        "b_phala",
        "স্বাধীন বিশ্ব উদ্বেগ দিগ্বিজয় সত্ত্বা",
        ("S", "a", "d", "h", "i", "n", "<sp>", "b", "i", "S", "S", "o", "<sp>", "u", "d", "b", "e", "g"),
        expected_rules=("bophola_initial", "bophola_geminate"),
    )
    _check_conj(
        "phala_mophola",
        "m_phala",
        "শ্মশান আত্মা বাল্মীকি জন্ম ব্রাহ্মণ",
        ("S", "O~", "S", "a", "n", "<sp>", "a", "t", "t", "a~", "<sp>", "b", "a", "l", "m", "i", "k", "i"),
        expected_rules=("mophola_initial", "mophola_geminate", "hma"),
    )
    _check_conj(
        "phala_lphola_and_hla",
        "l_phala",
        "ক্লাস প্ল্যাটফর্ম আহ্লাদ শ্লোক",
        ("a", "l", "l", "h", "a", "d"),
        expected_rules=("hla",),
    )

    # Case 15: Schema v1 (46) vs v2 (67) append-only contract & fail-loud guard
    p_f_s2 = phonemize("আফশোস", rules="v2", schema=2)
    p_f_s1 = phonemize("আফশোস", rules="v2", schema=1)
    rejected_cross_schema = False
    try:
        validate_schema_ids(p_f_s2.ids, expected_schema=1)
    except ValueError:
        rejected_cross_schema = True
    proj_f = project_v2_to_v1(p_f_s2.ids)
    validate_schema_ids(proj_f, expected_schema=1)
    ok_schema = (
        len(SYMBOLS_V1) == 46
        and len(SYMBOLS_V2) == 67
        and SYMBOLS_V2[:46] == SYMBOLS_V1
        and voice_frontend_fingerprint(1) != voice_frontend_fingerprint(2)
        and "f" in p_f_s2.symbols
        and "f" not in p_f_s1.symbols
        and rejected_cross_schema
        and tuple(proj_f) == p_f_s1.ids
    )
    cases.append(_case(
        "schema_v1_v2_projection_and_guard",
        "schema_contract",
        "আফশোস (schema 1 vs schema 2)",
        "46/67 append-only schema, distinct fingerprints, cross-schema ValueError, exact v2->v1 projection",
        f"s1={p_f_s1.symbols} s2={p_f_s2.symbols} rejected={rejected_cross_schema}",
        ok_schema,
    ))

    # Case 16: bn-IN & bn-BD voice alias resolution and sidecar fingerprint parity
    meta_path = repo_root / "web" / "models" / "shobdo-voice-v2-pro-int8.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stub = object.__new__(VoiceONNX)
    stub.meta = meta
    resolved = {
        k: stub._resolve_voice(k)
        for k in ("bn-IN", "bn-BD", "bn-IN-female", "bn-IN-male", "bn-BD-female", "bn-BD-male")
    }
    ok_locale = (
        "bn-IN" in meta.get("locales", [])
        and "bn-BD" in meta.get("locales", [])
        and meta.get("frontend_fingerprint") == voice_frontend_fingerprint(2)
        and resolved["bn-IN"] == "in_female"
        and resolved["bn-BD"] == "bd_female"
        and resolved["bn-IN-male"] == "in_male"
        and resolved["bn-BD-male"] == "bd_male"
    )
    cases.append(_case(
        "locale_voice_aliases_bn_in_bn_bd",
        "bn_in_bn_bd_locales",
        "bn-IN / bn-BD voice aliases + v2 Pro sidecar",
        "All bn-IN and bn-BD aliases resolve deterministically and fingerprint matches runtime",
        f"locales={meta.get('locales')} resolved={resolved}",
        ok_locale,
    ))

    return _summarize_category(
        "conjuncts_and_phala",
        "Bengali Conjuncts, Phalas & Phonology v1/v2 Schema",
        "shobdo.Phonology / shobdo_voice.text / shobdo.VoiceONNX",
        cases,
        t0,
    )


# ---------------------------------------------------------------------------
# Category 2: Nukta NFC/NFD Invariance Across All Frontends
# ---------------------------------------------------------------------------


def run_nukta_nfc_nfd_invariance(repo_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []

    lm = CompactBigramLM.load(repo_root / "web" / "models" / "shobdo-ear-lm-v1.json")

    phon_pairs = [
        ("nukta_rra_phonology_v1_v2", "rra_nfd_vs_nfc", "ব\u09a1\u09bc বা\u09a1\u09bcি গা\u09a1\u09bcি", "ব\u09dc বা\u09dcি গা\u09dcি"),
        ("nukta_rha_phonology_v1_v2", "rha_nfd_vs_nfc", "দ\u09c3\u09a2\u09bc গা\u09a2\u09bc আষা\u09a2\u09bc", "দ\u09c3\u09dd গা\u09dd আষা\u09dd"),
        ("nukta_yya_phonology_v1_v2", "yya_nfd_vs_nfc", "সম\u09af\u09bc মা\u09af\u09bcা হ\u09af\u09bcেছে", "সম\u09df মা\u09dfা হ\u09dfেছে"),
        ("nukta_split_vowel_signs_o_ou", "split_o_ou_nukta", "ক\u09c7\u09beথা\u09af\u09bc ন\u09c7\u09d7কা গ\u09a1\u09bc\u09c7\u09be", "কোথা\u09df নৌকা গ\u09dcো"),
    ]
    for cid, focus, nfd_s, nfc_s in phon_pairs:
        p1_nfd = phonemize(nfd_s, rules="v1", schema=1, normalize=True)
        p1_nfc = phonemize(nfc_s, rules="v1", schema=1, normalize=True)
        p2_nfd = phonemize(nfd_s, rules="v2", schema=2, normalize=True)
        p2_nfc = phonemize(nfc_s, rules="v2", schema=2, normalize=True)
        ok = (
            p1_nfd == p1_nfc
            and p2_nfd == p2_nfc
            and len(p2_nfd.unknown) == 0
        )
        cases.append(_case(
            cid,
            focus,
            f"{nfd_s!r} vs {nfc_s!r}",
            "Bit-identical Phonemized (symbols, ids, weights) across v1/v2 & schema 1/2",
            f"v1_eq={p1_nfd == p1_nfc} v2_eq={p2_nfd == p2_nfc} len={len(p2_nfd.ids)}",
            ok,
        ))

    mixed_nfd = "ব\u09a1\u09bc গা\u09a1\u09bcি দ\u09c3\u09a2\u09bc হ\u09af\u09bcে সম\u09af\u09bc মতো বা\u09a1\u09bcি যা\u09af\u09bc।"
    mixed_nfc = "ব\u09dc গা\u09dcি দ\u09c3\u09dd হ\u09dfে সম\u09df মতো বা\u09dcি যা\u09df।"

    # Case 5: Mixed NFC/NFD full sentence phonology & trace invariance
    ph_m1 = Phonology.phonemize(mixed_nfd, rules="v2", schema=2, normalize=True)
    ph_m2 = Phonology.phonemize(mixed_nfc, rules="v2", schema=2, normalize=True)
    tr_m1 = Phonology.trace(mixed_nfd, rules="v2", schema=2, normalize=True)
    tr_m2 = Phonology.trace(mixed_nfc, rules="v2", schema=2, normalize=True)
    cases.append(_case(
        "nukta_mixed_sentence_phonology",
        "mixed_sentence_phonology",
        mixed_nfc,
        "Mixed NFD/NFC sentence produces bit-identical phonology and trace",
        f"ph_eq={ph_m1 == ph_m2} trace_eq={tr_m1 == tr_m2}",
        ph_m1 == ph_m2 and tr_m1 == tr_m2 and len(ph_m1.unknown) == 0,
    ))

    # Case 6: Sense IDs and 20-dim features bit-identical for rra across modes
    ok_s_rra = True
    for mode in ("<bn>", "<fix>", "<mix>"):
        i1, f1 = encode_source("বা\u09a1\u09bcি গা\u09a1\u09bcি", mode, schema=2)
        i2, f2 = encode_source("বা\u09dcি গা\u09dcি", mode, schema=2)
        if i1 != i2 or f1 != f2:
            ok_s_rra = False
    cases.append(_case(
        "nukta_sense_ids_and_20d_features_rra",
        "sense_rra_invariance",
        "বাড+়ি vs বাড়ি across <bn>/<fix>/<mix>",
        "Bit-identical Sense token IDs and 20-dim articulatory features",
        f"all_3_modes_bit_identical={ok_s_rra}",
        ok_s_rra,
    ))

    # Case 7: Sense IDs and 20-dim features bit-identical for rha & yya
    ok_s_ry = True
    for mode in ("<dialect>", "<norm>", "<punct>"):
        i1, f1 = encode_source("দ\u09c3\u09a2\u09bc সম\u09af\u09bc হ\u09af\u09bc", mode, schema=2)
        i2, f2 = encode_source("দ\u09c3\u09dd সম\u09df হ\u09df", mode, schema=2)
        if i1 != i2 or f1 != f2:
            ok_s_ry = False
    cases.append(_case(
        "nukta_sense_ids_and_20d_features_rha_yya",
        "sense_rha_yya_invariance",
        "দৃঢ+় সময+় vs দৃঢ় সময় across <dialect>/<norm>/<punct>",
        "Bit-identical Sense token IDs and 20-dim articulatory features",
        f"all_3_modes_bit_identical={ok_s_ry}",
        ok_s_ry,
    ))

    # Case 8: error_anatomy zero distance in both char and grapheme units
    ea_char = align_bangla_sequences(mixed_nfd, mixed_nfc, unit="char")
    ea_graph = align_bangla_sequences(mixed_nfd, mixed_nfc, unit="grapheme")
    ok_ea0 = (
        ea_char.distance == 0
        and ea_char.cer_pct == 0.0
        and sum(ea_char.class_counts.values()) == 0
        and ea_graph.distance == 0
        and ea_graph.cer_pct == 0.0
    )
    cases.append(_case(
        "nukta_error_anatomy_zero_distance",
        "error_anatomy_zero_dist",
        "Mixed NFD vs NFC sentence",
        "0 Levenshtein distance and 0.0% CER in both char and grapheme alignment modes",
        f"char_d={ea_char.distance} grapheme_d={ea_graph.distance}",
        ok_ea0,
    ))

    # Case 9: error_anatomy identical alignment against mismatched hypothesis
    noisy_hyp = "বর গারি দৃধ হয়ে সমই মত বারি জাই।"
    al_nfd = align_bangla_sequences(mixed_nfd, noisy_hyp, unit="char")
    al_nfc = align_bangla_sequences(mixed_nfc, noisy_hyp, unit="char")
    ok_al_eq = (
        al_nfd.distance == al_nfc.distance
        and al_nfd.ops == al_nfc.ops
        and al_nfd.class_counts == al_nfc.class_counts
        and al_nfd.conjunct_ref_chars == al_nfc.conjunct_ref_chars
    )
    cases.append(_case(
        "nukta_error_anatomy_identical_mismatch_alignment",
        "error_anatomy_mismatch_parity",
        "NFD ref vs NFC ref against noisy hypothesis",
        "Bit-identical ops, distance, class_counts, and conjunct stats",
        f"d={al_nfd.distance} ops_eq={al_nfd.ops == al_nfc.ops} cls_eq={al_nfd.class_counts == al_nfc.class_counts}",
        ok_al_eq,
    ))

    # Case 10: Cross-module normalizer consensus (all 5 normalizers compose nukta cleanly)
    n_outs = {
        "norm": normalize_text(mixed_nfd),
        "ea": normalize_bangla_text(mixed_nfd),
        "sense": sense_normalize_input(mixed_nfd),
        "read": normalize_ocr_nfc(mixed_nfd),
        "ear": normalize_transcript_nfc(mixed_nfd),
    }
    ok_all5 = all(v == mixed_nfc and "\u09bc" not in v for v in n_outs.values())
    has_nukta_any = any("\u09bc" in v for v in n_outs.values())
    cases.append(_case(
        "nukta_all_normalizers_parity",
        "cross_module_nfc_consensus",
        "All 5 normalizers on mixed NFD sentence",
        "All 5 normalizers output identical composed NFC with zero U+09BC",
        f"unique_outputs={len(set(n_outs.values()))} has_nukta={has_nukta_any}",
        ok_all5,
    ))

    # Case 11: Ear LM score & hypothesis dedup invariance
    s_nfd = "বা\u09a1\u09bcি থেকে যা\u09af\u09bc"
    s_nfc = "বা\u09dcি থেকে যা\u09df"
    sc_nfd = lm.score(s_nfd)
    sc_nfc = lm.score(s_nfc)
    rescored = rescore_ctc_beam_hypotheses([(s_nfd, -2.0), (s_nfc, -2.0)], lm, lm_weight=0.10, word_bonus=0.20)
    ok_lm_inv = (
        sc_nfd == sc_nfc
        and math.isfinite(sc_nfd)
        and len(rescored) == 1
        and rescored[0]["text"] == s_nfc
        and rescored[0]["acoustic_score"] > -2.0
    )
    cases.append(_case(
        "nukta_ear_lm_score_and_dedup_invariance",
        "ear_lm_nukta_dedup",
        f"{s_nfd!r} + {s_nfc!r}",
        "Bit-identical LM score and NFD+NFC duplicate hypotheses merge via log-add",
        f"score={sc_nfd:.4f} merged_count={len(rescored)} merged_ac={rescored[0]['acoustic_score']:.4f}",
        ok_lm_inv,
    ))

    # Case 12: CalibratedRepairGuard treats NFD raw -> NFC candidate as zero-edit identity
    guard = CalibratedRepairGuard(conf_threshold=0.60, max_edit_ratio=0.08)
    dec = guard.evaluate_rewrite(mixed_nfd, mixed_nfc, confidence=0.50)
    ok_guard_id = dec.accepted and dec.reason == "identity" and dec.edit_ratio == 0.0 and dec.text == mixed_nfc
    cases.append(_case(
        "nukta_repair_guard_identity_invariance",
        "repair_guard_nukta_identity",
        "NFD raw -> NFC candidate",
        "evaluate_rewrite classifies as identity with edit_ratio=0.0",
        f"reason={dec.reason} edit_ratio={dec.edit_ratio} accepted={dec.accepted}",
        ok_guard_id,
    ))

    return _summarize_category(
        "nukta_nfc_nfd_invariance",
        "Nukta NFC/NFD Invariance Across All 5 Frontends",
        "shobdo_voice / shobdo_norm / shobdo_sense / shobdo_ear / shobdo_read / shobdo_interp",
        cases,
        t0,
    )


# ---------------------------------------------------------------------------
# Category 3: Schwa Deletion, Vowel Harmony & Minimal-Pair Contrasts
# ---------------------------------------------------------------------------


def run_schwa_deletion_and_vowel_harmony() -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []

    def _expect_exact(cid: str, focus: str, word: str, expected: str, *, rules: str = "v2", schema: int = 1, rule_tag: str | None = None) -> None:
        got = _ph_str(word, rules=rules, schema=schema)
        tr = trace_text(word, rules=rules, schema=schema)
        fired = [r["rule"] for w in tr["words"] for r in w["rules"]]
        ok = got == expected and (rule_tag is None or rule_tag in fired)
        cases.append(_case(
            cid,
            focus,
            word,
            f"Exact /{expected}/" + (f" via rule {rule_tag}" if rule_tag else ""),
            f"got=/{got}/ rules={fired}",
            ok,
        ))

    def _expect_pair(cid: str, focus: str, w1: str, exp1: str, w2: str, exp2: str) -> None:
        g1 = _ph_str(w1, rules="v2", schema=1)
        g2 = _ph_str(w2, rules="v2", schema=1)
        ok = g1 == exp1 and g2 == exp2 and g1 != g2
        cases.append(_case(
            cid,
            focus,
            f"{w1} vs {w2}",
            f"Distinct contrast /{exp1}/ != /{exp2}/",
            f"got /{g1}/ vs /{g2}/",
            ok,
        ))

    _expect_exact("schwa_drop_kolom", "final_schwa_drop", "কলম", "k O l O m", rule_tag="schwa_deletion_final")
    _expect_exact("schwa_keep_conjunct_rokto", "final_schwa_conjunct", "রক্ত", "r O k t o", rule_tag="final_schwa_kept_conjunct")
    _expect_exact("schwa_keep_conjunct_shobdo", "final_schwa_conjunct", "শব্দ", "S O b d o", rule_tag="final_schwa_kept_conjunct")
    _expect_pair("harmony_oti_vs_osot", "vowel_harmony_o_vs_O", "অতি", "o t i", "অসৎ", "O S O t")

    # Case 5: High-vowel raising across নদী, মধু, কবি
    tri = {w: _ph_str(w) for w in ("নদী", "মধু", "কবি")}
    ok_tri = tri == {"নদী": "n o d i", "মধু": "m o d h u", "কবি": "k o b i"}
    cases.append(_case(
        "harmony_nodi_modhu_kobi",
        "high_vowel_harmony_set",
        "নদী, মধু, কবি",
        "All three raise initial O -> o before high vowels",
        str(tri),
        ok_tri,
    ))

    # Case 6: Lexical final /o/ retention + retroflex contrast in ছোট, বড়
    cb = {"ছোট": _ph_str("ছোট"), "বড়": _ph_str("বড়")}
    cases.append(_case(
        "lexical_final_o_choto_boro",
        "lexical_final_o",
        "ছোট, বড়",
        "ছোট=/c h o w o/ and বড়=/b o R o/",
        str(cb),
        cb == {"ছোট": "c h o w o", "বড়": "b o R o"},
    ))

    _expect_exact("visarga_gemination_dukkho", "visarga_gemination", "দুঃখ", "d u k k h o", rule_tag="visarga_gemination")
    _expect_pair("minimal_pair_chand_vs_chad", "nasal_vs_oral_chand", "চাঁদ", "c a~ d", "চাদ", "c a d")
    _expect_pair("minimal_pair_kanta_vs_kata", "nasal_vs_oral_kanta", "কাঁটা", "k a~ w a", "কাটা", "k a w a")
    _expect_pair("minimal_pair_bari_vs_bari_flap", "flap_vs_tap_bari", "বাড়ি", "b a R i", "বারি", "b a r i")

    # Case 11: Additional minimal pairs (পড়া/পরা and হাঁস/হাস)
    p_pora, p_pora2 = _ph_str("পড়া"), _ph_str("পরা")
    p_hans, p_has = _ph_str("হাঁস"), _ph_str("হাস")
    ok_dual = p_pora == "p O R a" and p_pora2 == "p O r a" and p_hans == "h a~ S" and p_has == "h a S"
    cases.append(_case(
        "minimal_pair_pora_and_hans",
        "dual_minimal_pairs",
        "পড়া/পরা + হাঁস/হাস",
        "Preserves /R/ vs /r/ and /a~/ vs /a/ contrasts",
        f"পড়া=/{p_pora}/ পরা=/{p_pora2}/ হাঁস=/{p_hans}/ হাস=/{p_has}/",
        ok_dual,
    ))

    # Case 12: Retroflex vs dental stops (টাকা/তাকা and ডাল/দাল)
    rd = {w: _ph_str(w) for w in ("টাকা", "তাকা", "ডাল", "দাল")}
    ok_rd = rd == {"টাকা": "w a k a", "তাকা": "t a k a", "ডাল": "q a l", "দাল": "d a l"}
    cases.append(_case(
        "minimal_pair_retroflex_vs_dental",
        "retroflex_vs_dental",
        "টাকা/তাকা + ডাল/দাল",
        "Distinct /w/ vs /t/ and /q/ vs /d/ stop contrasts",
        str(rd),
        ok_rd,
    ))

    # Case 13: Front-low /E/ lowering & v2 high-vowel cancellation
    ae_map = {
        "দেখা": _ph_str("দেখা", rules="v2"),
        "দেখি": _ph_str("দেখি", rules="v2"),
        "দেখেছি_v2": _ph_str("দেখেছি", rules="v2"),
        "দেখেছি_v1": _ph_str("দেখেছি", rules="v1"),
    }
    ok_ae = (
        ae_map["দেখা"] == "d E k h a"
        and ae_map["দেখি"] == "d e k h i"
        and ae_map["দেখেছি_v2"] == "d e k h e c h i"
        and ae_map["দেখেছি_v1"] == "d E k h e c h i"
    )
    cases.append(_case(
        "ae_lowering_and_harmony_cancel",
        "ae_lowering_v1_vs_v2",
        "দেখা / দেখি / দেখেছি",
        "দেখা=/d E k h a/, দেখি=/d e k h i/, v2 cancels E->e in দেখেছি",
        str(ae_map),
        ok_ae,
    ))

    # Case 14: v2 2-pass regressive verb harmony across deleted medial schwa
    vh = {
        "করছি_v2": _ph_str("করছি", rules="v2"),
        "করছি_v1": _ph_str("করছি", rules="v1"),
        "বলছি_v2": _ph_str("বলছি", rules="v2"),
        "করেছি_v2": _ph_str("করেছি", rules="v2"),
    }
    ok_vh = (
        vh["করছি_v2"] == "k o r c h i"
        and vh["করছি_v1"] == "k O r c h i"
        and vh["বলছি_v2"] == "b o l c h i"
        and vh["করেছি_v2"] == "k o r e c h i"
    )
    cases.append(_case(
        "v2_regressive_verb_harmony",
        "regressive_verb_harmony",
        "করছি, বলছি, করেছি",
        "v2 raises initial O->o across deleted schwa; differs from v1 on করছি",
        str(vh),
        ok_vh,
    ))

    # Case 15: Tatsama prefix retention, final -o suffixes & compound split secondary stress
    comp_phones, comp_weights, comp_unk = word_to_phonemes("ভারতসচিব", rules="v2", schema=1)
    ok_tat = (
        _ph_str("বিপরীত", rules="v2") == "b i p o r i t"
        and _ph_str("আশাহত", rules="v2") == "a S a h O t o"
        and _ph_str("সংসদীয়", rules="v2") == "S O N S o d i o"
        and not comp_unk
        and " ".join(comp_phones) == "b h a r o t S o c i b"
        and comp_weights[2] == WEIGHT_HEAVY
        and comp_weights[7] == WEIGHT_HEAVY
    )
    cases.append(_case(
        "v2_tatsama_and_compound_split",
        "tatsama_and_compound_stress",
        "বিপরীত, আশাহত, সংসদীয়, ভারতসচিব",
        "Tatsama prefixes/suffixes preserved and compound head receives secondary WEIGHT_HEAVY",
        f"compound=/{' '.join(comp_phones)}/ w2={comp_weights[2]} w7={comp_weights[7]}",
        ok_tat,
    ))

    # Case 16: Loanword final cluster schwa drop vs coda deaspiration & schema-2 /f/
    loan_map = {
        "ব্যাঙ্ক_v2": _ph_str("ব্যাঙ্ক", rules="v2", schema=1),
        "ব্যাঙ্ক_v1": _ph_str("ব্যাঙ্ক", rules="v1", schema=1),
        "ব্যাঙ্কিং_v2": _ph_str("ব্যাঙ্কিং", rules="v2", schema=1),
        "মুখ_v2": _ph_str("মুখ", rules="v2", schema=1),
        "আফশোস_s2": _ph_str("আফশোস", rules="v2", schema=2),
    }
    ok_loan = (
        loan_map["ব্যাঙ্ক_v2"] == "b E N k"
        and loan_map["ব্যাঙ্ক_v1"] == "b E N k o"
        and loan_map["ব্যাঙ্কিং_v2"] == "b E N k i N"
        and loan_map["মুখ_v2"] == "m u k"
        and loan_map["আফশোস_s2"] == "a f S o s"
    )
    cases.append(_case(
        "v2_loanword_cluster_and_coda_deasp",
        "loanword_and_deaspiration",
        "ব্যাঙ্ক, ব্যাঙ্কিং, মুখ, আফশোস",
        "v2 drops final schwa on loanword cluster, deaspirates coda খ->k, emits schema-2 /f/",
        str(loan_map),
        ok_loan,
    ))

    return _summarize_category(
        "schwa_deletion_and_vowel_harmony",
        "Schwa Deletion, Vowel Harmony & Minimal-Pair Contrasts",
        "shobdo_voice.text (Phonology v1 & v2)",
        cases,
        t0,
    )


# ---------------------------------------------------------------------------
# Category 4: South Asian Numbers, Currency, Dates, Units & Honorifics
# ---------------------------------------------------------------------------


def run_south_asian_numbers_currency_dates() -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []

    def _norm_check(
        cid: str,
        focus: str,
        src: str,
        *,
        exact: str | None = None,
        must_contain: tuple[str, ...] = (),
        must_not_contain: tuple[str, ...] = (),
        require_zero_digits: bool = True,
        check_phonemize_no_unk: bool = True,
        advisory: str | None = None,
    ) -> None:
        out = normalize_text(src)
        out_nfc = normalize_bangla_text(out)
        ok = True
        if exact is not None:
            ok = ok and (out_nfc == normalize_bangla_text(exact))
        if must_contain:
            ok = ok and all(normalize_bangla_text(tok) in out_nfc for tok in must_contain)
        if must_not_contain:
            ok = ok and all(tok not in out_nfc for tok in must_not_contain)
        if require_zero_digits:
            ok = ok and (_DIGIT_RE.search(out) is None)
        ph_unk: tuple[str, ...] = ()
        if check_phonemize_no_unk:
            ph = phonemize(src, rules="v2", schema=2, normalize=True)
            ph_unk = ph.unknown
            ok = ok and (len(ph_unk) == 0) and (UNK not in ph.symbols)
        cases.append(_case(
            cid,
            focus,
            src,
            (f"Exact {exact!r}" if exact else f"Contains {must_contain}") + (", 0 digits" if require_zero_digits else ""),
            f"out={out!r} ph_unk={ph_unk}",
            ok,
            advisory=advisory,
        ))

    _norm_check("curr_taka_lakh_grouping", "taka_indian_grouping", "৳১,২৫,০০০", exact="এক লক্ষ পঁচিশ হাজার টাকা")

    taka_50_75 = normalize_text("৳50.75")
    taka_50_75_idemp = normalize_text(taka_50_75)
    taka_has_nukta = "\u09bc" in taka_50_75
    taka_ok = (
        taka_50_75 == "পঞ্চাশ টাকা পঁচাত্তর পয়সা"
        and not taka_has_nukta
        and taka_50_75_idemp == taka_50_75
        and _DIGIT_RE.search(taka_50_75) is None
        and len(phonemize("৳50.75", rules="v2", schema=2, normalize=True).unknown) == 0
    )
    cases.append(_case(
        "curr_taka_paisa_ascii",
        "taka_decimal_paisa",
        "৳50.75",
        "Exact composed NFC 'পঞ্চাশ টাকা পঁচাত্তর পয়সা', 0 U+09BC, strictly idempotent normalize_text(out)==out",
        f"out={taka_50_75!r} idempotent={taka_50_75_idemp == taka_50_75} has_nukta={taka_has_nukta}",
        taka_ok,
    ))

    _norm_check(
        "curr_taka_postfix_and_bdt",
        "taka_postfix_bdt",
        "৳১,২৫,০০০.৫০ এবং ৫০০৳ ও 250 BDT",
        must_contain=("এক লক্ষ পঁচিশ হাজার টাকা পঞ্চাশ পয়সা", "পাঁচশো টাকা", "দুইশো পঞ্চাশ টাকা"),
    )
    _norm_check(
        "curr_multi_currencies_and_crore",
        "multi_currency_crore",
        "৳৫০ কোটি, ₹৯৯,৯৯,৯৯৯, $12.50, €5",
        must_contain=("পঞ্চাশ কোটি টাকা", "নিরানব্বই লক্ষ নিরানব্বই হাজার নয়শো নিরানব্বই রুপি", "বারো ডলার পঞ্চাশ সেন্ট", "পাঁচ ইউরো"),
    )
    _norm_check(
        "cardinal_lakh_crore_scales",
        "lakh_crore_cardinals",
        "১,০০,০০০ এবং ১,০০,০০,০০০ এবং ১,০০,০০,০০,০০০",
        exact="এক লক্ষ এবং এক কোটি এবং একশো কোটি",
    )

    # Case 6: ISO date 2026-12-08 (ASCII & Bengali digits parity)
    iso_ascii = normalize_text("2026-12-08")
    iso_bn = normalize_text("২০২৬-১২-০৮")
    iso_ddmm = normalize_text("০৮/১২/২০২৬")
    ok_iso = (
        iso_ascii == iso_bn == iso_ddmm == "আটই ডিসেম্বর দুই হাজার ছাব্বিশ"
        and "থেকে" not in iso_ascii
        and _DIGIT_RE.search(iso_ascii) is None
    )
    cases.append(_case(
        "date_iso_2026_12_08",
        "iso_date_2026_12_08",
        "2026-12-08 / ২০২৬-১২-০৮ / ০৮/১২/২০২৬",
        "All three date formats expand identically to 'আটই ডিসেম্বর দুই হাজার ছাব্বিশ'",
        f"ascii={iso_ascii!r} bn={iso_bn!r}",
        ok_iso,
    ))

    _norm_check(
        "date_iso_1971_and_ddmmyyyy",
        "century_date_variants",
        "1971-12-16 ও ২৬/০৩/২০২৬ এবং ১৬ই ডিসেম্বর ১৯৭১",
        exact="ষোলোই ডিসেম্বর উনিশশো একাত্তর ও ছাব্বিশে মার্চ দুই হাজার ছাব্বিশ এবং ষোলোই ডিসেম্বর উনিশশো একাত্তর",
    )

    # Case 8: Invalid ISO calendar dates never falsely expand; valid ranges keep 'থেকে'
    bad_dates = [normalize_text(v) for v in ("2026-13-08", "2026-12-32", "0999-12-08", "3000-12-08")]
    rng_a = normalize_text("১০-১৫")
    rng_b = normalize_text("2020-2025")
    ok_bad_rng = (
        all("ডিসেম্বর" not in o for o in bad_dates)
        and rng_a == "দশ থেকে পনেরো"
        and rng_b == "দুই হাজার বিশ থেকে দুই হাজার পঁচিশ"
    )
    cases.append(_case(
        "date_invalid_iso_and_ranges",
        "invalid_iso_vs_range",
        "2026-13-08, 2026-12-32, 0999-12-08, 3000-12-08, ১০-১৫, 2020-2025",
        "Invalid ISO dates never emit month names; hyphenated numeric ranges expand with 'থেকে'",
        f"10-15={rng_a!r} 2020-2025={rng_b!r}",
        ok_bad_rng,
    ))

    _norm_check(
        "time_bn_and_ascii_ampm",
        "time_formats",
        "৮:৩০, ৯:০০ AM, 14:05:30 PM",
        exact="আটটা ত্রিশ, নয়টা এ এম, চৌদ্দটা পাঁচ ত্রিশ সেকেন্ড পি এম",
    )

    # Case 10: Percentages, fractions, negative integers, negative decimals, negative percents & negative currency
    neg_pct_out = normalize_text("-12.5%")
    neg_dec_out = normalize_text("-42.5")
    neg_curr_out = normalize_text("-৳50")
    pct_ok = (
        normalize_text("45%") == "পঁয়তাল্লিশ শতাংশ"
        and normalize_text("৯৯.৫%") == "নিরানব্বই দশমিক পাঁচ শতাংশ"
        and normalize_text("৩/৪") == "তিন বাই চার"
        and normalize_text("-৪২") == "মাইনাস বিয়াল্লিশ"
        and neg_pct_out == "মাইনাস বারো দশমিক পাঁচ শতাংশ"
        and neg_dec_out == "মাইনাস বিয়াল্লিশ দশমিক পাঁচ"
        and neg_curr_out == "মাইনাস পঞ্চাশ টাকা"
        and all(normalize_text(v) == v and "\u09bc" not in v and _DIGIT_RE.search(v) is None for v in (neg_pct_out, neg_dec_out, neg_curr_out))
    )
    cases.append(_case(
        "percentages_fractions_and_negatives",
        "percent_fraction_negative",
        "45%, ৯৯.৫%, ৩/৪, -৪২, -12.5%, -42.5, -৳50",
        "All percentages, fractions, negative integers/decimals/percents/currency emit 'মাইনাস' with 0 dangling '-' or digits",
        f"neg_pct={neg_pct_out!r} neg_dec={neg_dec_out!r} neg_curr={neg_curr_out!r}",
        pct_ok,
    ))

    _norm_check(
        "mixed_bn_ascii_digits",
        "mixed_script_digits",
        "৳1,25,000 এবং ৫০.২৫% ও ১২34৫৬",
        must_contain=("এক লক্ষ পঁচিশ হাজার টাকা", "পঞ্চাশ দশমিক দুই পাঁচ শতাংশ", "এক লক্ষ তেইশ হাজার চারশো ছাপ্পান্ন"),
    )
    _norm_check(
        "phone_bd_and_intl",
        "phone_numbers",
        "+৮৮০১৭১২-৩৪৫৬৭৮ এবং 01712345678 ও +1-415-5551234",
        must_contain=(
            "প্লাস আট আট শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট",
            "শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট",
            "প্লাস এক চার এক পাঁচ পাঁচ পাঁচ পাঁচ এক দুই তিন চার",
        ),
    )
    _norm_check(
        "units_temp_distance_mass_data",
        "measurement_units",
        "৯৮.৬°F, 37°C, 50 কি.মি., 2.5 kg, 256 GB, 100 মি.লি.",
        must_contain=(
            "আটানব্বই দশমিক ছয় ডিগ্রি ফারেনহাইট",
            "সাঁইত্রিশ ডিগ্রি সেলসিয়াস",
            "পঞ্চাশ কিলোমিটার",
            "দুই দশমিক পাঁচ কিলোগ্রাম",
            "দুইশো ছাপ্পান্ন গিগাবাইট",
            "একশো মিলিলিটার",
        ),
    )

    # Case 14: Honorifics & abbreviations + single trailing danda verification
    hon_src = "ড. মো. করিম, ডা. মোঃ রহিম, অধ্যা. সেন, ইঞ্জি. দাস, বি.দ্র. পৃ. ১২ খ্রি.পূ.।"
    hon_out = normalize_text(hon_src)
    hon_ph = phonemize(hon_src, rules="v2", schema=2, normalize=True)
    ok_hon = (
        all(w in hon_out for w in ("ডক্টর", "মোহাম্মদ", "ডাক্তার", "অধ্যাপক", "ইঞ্জিনিয়ার", "বিশেষ দ্রষ্টব্য", "পৃষ্ঠা বারো", "খ্রিষ্টপূর্ব"))
        and hon_ph.symbols.count(DANDA) == 1
        and hon_ph.symbols[-2] == DANDA
        and len(hon_ph.unknown) == 0
    )
    cases.append(_case(
        "honorifics_and_abbrevs",
        "honorifics_abbreviations",
        hon_src,
        "All Bengali honorifics expand cleanly with single trailing danda and 0 <unk>",
        f"out={hon_out!r} danda_count={hon_ph.symbols.count(DANDA)}",
        ok_hon,
    ))

    # Case 15: Tatsama & -tomo ordinals including composed ২য়/৩য় and strict idempotency
    ord_2nd = normalize_text("২য়")
    ord_3rd = normalize_text("৩য়")
    ord_ok = (
        normalize_text("১ম") == "প্রথম"
        and ord_2nd == "দ্বিতীয়"
        and ord_3rd == "তৃতীয়"
        and normalize_text(ord_2nd) == ord_2nd
        and normalize_text(ord_3rd) == ord_3rd
        and normalize_text("৪র্থ") == "চতুর্থ"
        and normalize_text("৬ষ্ঠ") == "ষষ্ঠ"
        and normalize_text("২৫তম") == "পঁচিশতম"
        and "\u09bc" not in ord_2nd
        and "\u09bc" not in ord_3rd
    )
    cases.append(_case(
        "ordinals_tatsama_and_tomo",
        "bengali_ordinals",
        "১ম, ২য়, ৩য়, ৪র্থ, ৬ষ্ঠ, ২৫তম",
        "All tatsama and -tomo ordinals expand accurately (২য়=='দ্বিতীয়', ৩য়=='তৃতীয়') and are strictly idempotent",
        f"2nd={ord_2nd!r} 3rd={ord_3rd!r}",
        ord_ok,
    ))

    _norm_check(
        "bilingual_alphanumeric_and_acronyms",
        "bilingual_acronyms",
        "BBC ও AI-এর COVID-19 meeting",
        must_contain=("বি বি সি", "এ আই", "কোভিড", "উনিশ", "মিটিং"),
    )

    return _summarize_category(
        "south_asian_numbers_currency_dates",
        "South Asian Numbers, Taka Currency, Dates, Units & Honorifics",
        "shobdo_norm.rules / shobdo_norm.numbers / shobdo_norm.latin",
        cases,
        t0,
    )


# ---------------------------------------------------------------------------
# Category 5: SSML Adversarial Injection, Extreme Clamping & Prosody
# ---------------------------------------------------------------------------


def run_ssml_adversarial_and_prosody() -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []

    # Case 1: Multi-tag nesting & outer-frame restoration
    nested = (
        '<prosody rate="1.15"><emphasis><lang xml:lang="bn-BD">'
        '<prosody pitch="+4st" rate="0.8">ভেতর</prosody>'
        "</lang></emphasis>বাহির</prosody>"
    )
    segs1 = parse_ssml(nested)
    ok1 = (
        len(segs1) == 2
        and segs1[0].text == "ভেতর"
        and segs1[0].emphasis is True
        and segs1[0].lang == "bn"
        and abs(segs1[0].rate - 0.8) < 1e-6
        and abs(segs1[0].pitch_st - 4.0) < 1e-6
        and segs1[1].text == "বাহির"
        and segs1[1].emphasis is False
        and abs(segs1[1].rate - 1.15) < 1e-6
        and abs(segs1[1].pitch_st) < 1e-6
    )
    cases.append(_case(
        "ssml_nested_multi_tags_restore",
        "nested_tag_restore",
        nested,
        "Inner segment inherits emphasis+lang+override; outer restores rate=1.15, pitch=0, emphasis=False",
        f"s0={(segs1[0].rate, segs1[0].pitch_st, segs1[0].emphasis)} s1={(segs1[1].rate, segs1[1].pitch_st, segs1[1].emphasis)}",
        ok1,
    ))

    # Case 2: 20-level deep nesting
    deep = "<prosody rate='1.1'>" * 10 + "<emphasis><lang xml:lang='bn-IN'>" * 5 + "গভীর" + "</lang></emphasis>" * 5 + "</prosody>" * 10 + "মূল"
    segs2 = parse_ssml(deep)
    ok2 = (
        len(segs2) == 2
        and segs2[0].text == "গভীর"
        and abs(segs2[0].rate - 1.1) < 1e-6
        and segs2[0].emphasis is True
        and segs2[1].text == "মূল"
        and abs(segs2[1].rate - 1.0) < 1e-6
        and segs2[1].emphasis is False
    )
    cases.append(_case(
        "ssml_deep_nesting_20_levels",
        "deep_nesting_20",
        "20 nested prosody/emphasis/lang frames",
        "Deep stack parses cleanly and unwinds back to root frame",
        f"n_segs={len(segs2)} inner_rate={segs2[0].rate} outer_rate={segs2[1].rate}",
        ok2,
    ))

    # Case 3: XML DTD / XXE / entity injection
    xxe = "<!DOCTYPE x [<!ENTITY xxe SYSTEM 'file:///etc/passwd'>]>&lt;script&gt;&xxe;বাংলা&amp;নিরাপদ"
    segs3 = parse_ssml(xxe)
    joined3 = " ".join(s.text for s in segs3)
    ok3 = ("root:" not in joined3) and ("বাংলা" in joined3) and ("&lt;script&gt;" in joined3)
    cases.append(_case(
        "ssml_xml_xxe_entity_injection",
        "xml_entity_injection",
        xxe,
        "Regex parser never expands XML DTD/XXE entities; preserves raw text safely",
        joined3[:120],
        ok3,
    ))

    # Case 4: Rate 0.0 and negative clamped to RATE_MIN (0.25)
    s_r0 = parse_ssml('<prosody rate="0.0">শূন্য</prosody>')
    s_rneg = parse_ssml('<prosody rate="-5.0">ঋণাত্মক</prosody>')
    ok4 = len(s_r0) == 1 and s_r0[0].rate == RATE_MIN and len(s_rneg) == 1 and s_rneg[0].rate == RATE_MIN
    cases.append(_case(
        "ssml_rate_zero_and_negative_clamped",
        "rate_lower_bound",
        'rate="0.0" and rate="-5.0"',
        f"Both clamp strictly to RATE_MIN={RATE_MIN}",
        f"r0={s_r0[0].rate} rneg={s_rneg[0].rate}",
        ok4,
    ))

    # Case 5: Rate 999.0 clamped to RATE_MAX (2.5)
    s_rhi = parse_ssml('<prosody rate="999.0">অতিদ্রুত</prosody>')
    ok5 = len(s_rhi) == 1 and s_rhi[0].rate == RATE_MAX
    cases.append(_case(
        "ssml_rate_999_clamped",
        "rate_upper_bound",
        'rate="999.0"',
        f"Clamps strictly to RATE_MAX={RATE_MAX}",
        f"rhi={s_rhi[0].rate}",
        ok5,
    ))

    # Case 6: Non-finite / malformed rates fail-closed with ValueError
    bad_rates = (
        '<prosody rate="NaN">বাংলা</prosody>',
        '<prosody rate="nan">বাংলা</prosody>',
        '<prosody rate="Inf">বাংলা</prosody>',
        '<prosody rate="-Inf">বাংলা</prosody>',
        '<prosody rate="Infinity">বাংলা</prosody>',
        '<prosody rate="-Infinity">বাংলা</prosody>',
        '<prosody rate="1e309">বাংলা</prosody>',
        '<prosody rate="">বাংলা</prosody>',
        '<prosody rate="99x">বাংলা</prosody>',
    )
    missed_r = []
    for vec in bad_rates:
        try:
            parse_ssml(vec)
            missed_r.append(vec)
        except ValueError:
            pass
    cases.append(_case(
        "ssml_rate_nonfinite_rejected",
        "rate_nonfinite_fail_closed",
        f"{len(bad_rates)} NaN/Inf/malformed rate vectors",
        "Every non-finite or malformed rate raises ValueError fail-closed",
        f"rejected={len(bad_rates) - len(missed_r)}/{len(bad_rates)}",
        len(missed_r) == 0,
    ))

    # Case 7: Pitch extremes clamped to [-12, 12] and non-finite rejected
    p_hi = parse_ssml('<prosody pitch="+99st">উঁচু</prosody>')[0].pitch_st
    p_lo = parse_ssml('<prosody pitch="-99st">নিচু</prosody>')[0].pitch_st
    p_n0 = parse_ssml('<prosody pitch="-0st">শূন্য</prosody>')[0].pitch_st
    bad_pitches = ('<prosody pitch="NaNst">ক</prosody>', '<prosody pitch="Infst">ক</prosody>', '<prosody pitch="-Infinityst">ক</prosody>', '<prosody pitch="st">ক</prosody>')
    missed_p = []
    for vec in bad_pitches:
        try:
            parse_ssml(vec)
            missed_p.append(vec)
        except ValueError:
            pass
    ok7 = (
        p_hi == PITCH_ST_MAX
        and p_lo == PITCH_ST_MIN
        and p_n0 == 0.0
        and not math.copysign(1.0, p_n0) < 0
        and len(missed_p) == 0
    )
    cases.append(_case(
        "ssml_pitch_extreme_and_nonfinite",
        "pitch_bounds_and_nonfinite",
        'pitch="+99st|-99st|-0st" + 4 non-finite pitch vectors',
        f"Clamps to [{PITCH_ST_MIN}, {PITCH_ST_MAX}], normalizes -0.0->+0.0, rejects non-finite",
        f"hi={p_hi} lo={p_lo} zero={p_n0} rejected={len(bad_pitches) - len(missed_p)}/{len(bad_pitches)}",
        ok7,
    ))

    # Case 8: break_ms overflow 999999ms & 30s clamped to 5000, negative to 0, default to 250
    b_hi = parse_ssml('<break time="999999ms"/>ক')[0].break_ms
    b_sec = parse_ssml('<break time="30s"/>ক')[0].break_ms
    b_neg = parse_ssml('<break time="-500ms"/>ক')[0].break_ms
    b_def = parse_ssml("<break/>ক")[0].break_ms
    ok8 = b_hi == BREAK_MS_MAX and b_sec == BREAK_MS_MAX and b_neg == BREAK_MS_MIN and b_def == 250
    cases.append(_case(
        "ssml_break_overflow_999999ms",
        "break_ms_bounds",
        "999999ms / 30s / -500ms / default",
        f"Clamps strictly to [{BREAK_MS_MIN}, {BREAK_MS_MAX}] and defaults to 250",
        f"hi={b_hi} sec={b_sec} neg={b_neg} def={b_def}",
        ok8,
    ))

    # Case 9: Non-finite / malformed break times rejected fail-closed
    bad_breaks = (
        '<break time="NaNms"/>ক',
        '<break time="Infms"/>ক',
        '<break time="-Infs"/>ক',
        '<break time="Infinityms"/>ক',
        '<break time="1e308s"/>ক',
        '<break time="abc"/>ক',
        '<break time=""/>ক',
    )
    missed_b = []
    for vec in bad_breaks:
        try:
            parse_ssml(vec)
            missed_b.append(vec)
        except ValueError:
            pass
    cases.append(_case(
        "ssml_break_nonfinite_rejected",
        "break_nonfinite_fail_closed",
        f"{len(bad_breaks)} NaN/Inf/malformed break vectors",
        "Every non-finite or malformed break time raises ValueError",
        f"rejected={len(bad_breaks) - len(missed_b)}/{len(bad_breaks)}",
        len(missed_b) == 0,
    ))

    # Case 10: Malformed unclosed tags
    s_unc = parse_ssml('<prosody rate="1.3"><emphasis>অসমাপ্ত বাংলা বাক্য')
    ok10 = len(s_unc) == 1 and s_unc[0].text == "অসমাপ্ত বাংলা বাক্য" and abs(s_unc[0].rate - 1.3) < 1e-6 and s_unc[0].emphasis is True
    cases.append(_case(
        "ssml_malformed_unclosed_tags",
        "unclosed_tags",
        '<prosody rate="1.3"><emphasis>অসমাপ্ত বাংলা বাক্য',
        "Parses without crash and applies open prosody+emphasis attributes",
        f"segs={[(s.text, s.rate, s.emphasis) for s in s_unc]}",
        ok10,
    ))

    # Case 11: Unmatched closing tags (stack underflow guard)
    s_und = parse_ssml("</prosody></emphasis></lang></phoneme>নিরাপদ পাঠ্য")
    ok11 = (
        len(s_und) == 1
        and s_und[0].text == "নিরাপদ পাঠ্য"
        and abs(s_und[0].rate - 1.0) < 1e-6
        and s_und[0].lang == "bn"
        and s_und[0].emphasis is False
    )
    cases.append(_case(
        "ssml_unmatched_closing_underflow",
        "stack_underflow_guard",
        "</prosody></emphasis></lang></phoneme>নিরাপদ পাঠ্য",
        "Root frame protected from underflow; default prosody preserved",
        f"seg={s_und[0].to_dict()}",
        ok11,
    ))

    # Case 12: Self-closing tags do not push onto prosody stack; whitespace chunks omitted
    s_self = parse_ssml('<prosody rate="1.8"/>   <break time="120ms"/>   বাংলা')
    ok12 = (
        len(s_self) == 2
        and s_self[0].break_ms == 120
        and abs(s_self[0].rate - 1.0) < 1e-6
        and s_self[1].text == "বাংলা"
        and abs(s_self[1].rate - 1.0) < 1e-6
    )
    cases.append(_case(
        "ssml_self_closing_and_empty_whitespace",
        "self_closing_isolation",
        '<prosody rate="1.8"/>   <break time="120ms"/>   বাংলা',
        "Self-closing prosody does not leak onto subsequent segments; empty whitespace dropped",
        f"segs={[s.to_dict() for s in s_self]}",
        ok12,
    ))

    # Case 13: Bengali + English code-switch inside <prosody>
    cs_ssml = '<prosody rate="0.9" pitch="-2st">আজকে <lang xml:lang="en-US">office meeting</lang> আছে ঢাকা শহরে।</prosody>'
    s_cs = parse_ssml(cs_ssml)
    cs_ph_ok = all(len(phonemize(seg.text, rules="v2", schema=2, normalize=True).unknown) == 0 for seg in s_cs if seg.text)
    ok13 = (
        len(s_cs) == 3
        and [s.lang for s in s_cs] == ["bn", "en", "bn"]
        and all(abs(s.rate - 0.9) < 1e-6 and abs(s.pitch_st - (-2.0)) < 1e-6 for s in s_cs)
        and cs_ph_ok
    )
    cases.append(_case(
        "ssml_codeswitch_bn_en_inside_prosody",
        "codeswitch_prosody",
        cs_ssml,
        "Segments preserve bn->en->bn lang switches + inherited prosody and phonemize with 0 <unk>",
        f"langs={[s.lang for s in s_cs]} texts={[s.text for s in s_cs]} ph_ok={cs_ph_ok}",
        ok13,
    ))

    # Case 14: <phoneme ph="..."> override and strict JSON serialization
    s_ph = parse_ssml('<phoneme ph="b a R i">বাড়ি</phoneme>')
    raw_json = json.dumps([s.to_dict() for s in s_ph], ensure_ascii=False, allow_nan=False)
    ok14 = len(s_ph) == 1 and s_ph[0].phonemes == ("b", "a", "R", "i") and '"phonemes": ["b", "a", "R", "i"]' in raw_json
    cases.append(_case(
        "ssml_phoneme_override_and_serialization",
        "phoneme_tag_json",
        '<phoneme ph="b a R i">বাড়ি</phoneme>',
        "Parses phoneme tuple ('b', 'a', 'R', 'i') and serializes to strict JSON",
        raw_json,
        ok14,
    ))

    return _summarize_category(
        "ssml_adversarial_and_prosody",
        "SSML-Lite Adversarial Injection, Bounds & Code-Switch Prosody",
        "shobdo_voice.ssml",
        cases,
        t0,
    )


# ---------------------------------------------------------------------------
# Category 6: CalibratedRepairGuard Hallucination Traps & Auto-Routing
# ---------------------------------------------------------------------------


def run_repair_guard_hallucination_traps() -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []

    g_cal = CalibratedRepairGuard(conf_threshold=0.60, max_edit_ratio=0.08)
    g_asr = CalibratedRepairGuard.for_asr()
    g_ocr = CalibratedRepairGuard.for_ocr()

    # Case 1: Confidence bypass >= 0.60 (exact boundary & above) at 0 repair calls
    calls = 0

    def _boom(_t: str) -> str:
        nonlocal calls
        calls += 1
        return "হ্যালো ওয়ার্ল্ড"

    d_at = g_cal.repair("আমি আজ সকালে বাড়ি যাব", _boom, confidence=0.60)
    d_hi = g_cal.repair("আমি আজ সকালে বাড়ি যাব", _boom, confidence=0.92)
    ok1 = (
        calls == 0
        and d_at.bypassed is True
        and d_at.reason == "high_confidence_bypass"
        and d_hi.bypassed is True
        and d_hi.reason == "high_confidence_bypass"
    )
    cases.append(_case(
        "guard_bypass_at_060_boundary",
        "confidence_bypass_060",
        "conf=0.60 and conf=0.92 on valid NFC",
        "Bypassed with 0 calls to repair_fn at conf >= 0.60",
        f"calls={calls} r60={d_at.reason} r92={d_hi.reason}",
        ok1,
    ))

    # Case 2: Malformed Bengali NFC overrides high-confidence bypass even at conf=0.99
    d_kar = g_cal.repair("\u09bfবাংলাদেশ আজ অনেক এগিয়ে", lambda _t: "বাংলাদেশ আজ অনেক এগিয়ে", confidence=0.99)
    d_has = g_ocr.repair("বাংলা\u09cd\u09cdদেশ আজ সুন্দর", lambda _t: "বাংলাদেশ আজ সুন্দর", confidence=0.99)
    ok2 = (
        not d_kar.bypassed
        and d_kar.accepted
        and d_kar.text == "বাংলাদেশ আজ অনেক এগিয়ে"
        and not d_has.bypassed
        and d_has.accepted
        and d_has.text == "বাংলাদেশ আজ সুন্দর"
    )
    cases.append(_case(
        "guard_malformed_nfc_overrides_bypass",
        "malformed_nfc_override",
        "leading kar & double hasanta at conf=0.99",
        "Forces Sense routing despite conf=0.99 and accepts clean NFC repair",
        f"kar=({d_kar.bypassed},{d_kar.accepted}) has=({d_has.bypassed},{d_has.accepted})",
        ok2,
    ))

    # Case 3: Edit-ratio overflow > 0.08 rejected by calibrated guard, accepted by relaxed ASR preset
    raw_er = "আমি আজ সকালে বারি যাব"
    fix_er = "আমি আজ সকালে বাড়ি যাব।"
    d_strict = g_cal.repair(raw_er, lambda _t: fix_er, confidence=0.55)
    d_relax = g_asr.repair(raw_er, lambda _t: fix_er, confidence=0.55)
    ok3 = (
        not d_strict.accepted
        and d_strict.reason == "edit_ratio_exceeded"
        and d_strict.text == raw_er
        and d_strict.edit_ratio > 0.08
        and d_relax.accepted
        and d_relax.text == fix_er
    )
    cases.append(_case(
        "guard_edit_ratio_overflow_008",
        "edit_ratio_overflow",
        f"{raw_er} -> {fix_er}",
        "Rejected at rho=0.08 (edit_ratio_exceeded), accepted at ASR rho=0.22",
        f"strict=({d_strict.accepted},{d_strict.reason},{d_strict.edit_ratio}) relax=({d_relax.accepted})",
        ok3,
    ))

    # Case 4: Valid surgical micro-edit accepted cleanly at rho=0.08
    raw_ok = "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে"
    fix_ok = "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে"
    d_ok = g_cal.repair(raw_ok, lambda _t: fix_ok, confidence=0.55)
    ok4 = d_ok.accepted and d_ok.reason == "accepted" and d_ok.text == fix_ok and d_ok.edit_ratio <= 0.08
    cases.append(_case(
        "guard_valid_micro_edit_accepted_008",
        "valid_micro_edit",
        f"{raw_ok} -> {fix_ok}",
        "Accepted cleanly under calibrated tau=0.60, rho=0.08",
        f"accepted={d_ok.accepted} reason={d_ok.reason} edit_ratio={d_ok.edit_ratio}",
        ok4,
    ))

    # Case 5: Word 1-gram / 2-gram / 3-gram / 4-gram / non-consecutive repetition loops
    word_loops = (
        ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি যাব যাব যাব"),
        ("আমি আজ বাড়ি যাব", "আমি আজ বাড়ি যাব বাড়ি যাব বাড়ি যাব"),
        ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে আমি আজ সকালে বাড়ি যাব"),
        ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি আমি আজ সকালে বাড়ি যাব"),
        ("আমি আজ বাড়ি যাব", "বাড়ি যাব আমি বাড়ি যাব আজ বাড়ি যাব"),
    )
    w_res = [g_asr.evaluate_rewrite(r, c, confidence=0.50) for r, c in word_loops]
    ok5 = all((not d.accepted) and d.reason == "degenerate_repetition" and d.text == r for (r, _), d in zip(word_loops, w_res))
    cases.append(_case(
        "guard_repetition_word_1_2_3_4gram_loops",
        "word_ngram_loops",
        "5 word-level repetition traps (1/2/3/4-gram + non-consecutive)",
        "All 5 rejected as degenerate_repetition restoring raw text",
        f"reasons={[d.reason for d in w_res]}",
        ok5,
    ))

    # Case 6: Subword, 4x char, double matra, and double hasanta loops
    char_loops = (
        ("আমি আজ বাংলা শিখি", "আমি আজ বাংলাবাংলাবাংলা শিখি"),
        ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে আআআআ বাড়ি যাব"),
        ("সম্মানসূচক ডিগ্রি প্রদান", "সম্মানসুূূক ডিগ্রি প্রদান"),
        ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে ব\u09cd\u09cdাড়ি যাব"),
    )
    c_res = [g_asr.evaluate_rewrite(r, c, confidence=0.50) for r, c in char_loops]
    ok6 = all((not d.accepted) and d.reason == "degenerate_repetition" and d.text == r for (r, _), d in zip(char_loops, c_res))
    cases.append(_case(
        "guard_repetition_subword_and_mark_loops",
        "char_subword_mark_loops",
        "subword 3x, char 4x, double matra, double hasanta",
        "All 4 rejected as degenerate_repetition restoring raw text",
        f"reasons={[d.reason for d in c_res]}",
        ok6,
    ))

    # Case 7: Natural Bengali 2x reduplication allowed
    raw_red = "ধীরে ধীরে হেঁটে বাংলাদেশ যাবো"
    fix_red = "ধীরে ধীরে হেঁটে বাংলাদেশ যাব"
    d_red = g_cal.repair(raw_red, lambda _t: fix_red, confidence=0.55)
    cases.append(_case(
        "guard_natural_bangla_reduplication_allowed",
        "reduplication_not_blocked",
        f"{raw_red} -> {fix_red}",
        "Natural 2x Bengali reduplication ('ধীরে ধীরে') accepted cleanly",
        f"accepted={d_red.accepted} reason={d_red.reason} edit_ratio={d_red.edit_ratio}",
        d_red.accepted and d_red.reason == "accepted" and d_red.text == fix_red,
    ))

    # Case 8: Empty input & empty/whitespace rewrite collapse
    d_emp_in = g_cal.repair("   ", lambda _t: "বাংলাদেশ", confidence=0.40)
    d_emp_rw = g_cal.repair("আমি বাড়ি যাব", lambda _t: "", confidence=0.40)
    d_ws_rw = g_cal.repair("আমি বাড়ি যাব", lambda _t: "   \t ", confidence=0.40)
    ok8 = (
        d_emp_in.reason == "empty_input"
        and d_emp_in.bypassed is True
        and d_emp_rw.reason == "empty_rewrite"
        and not d_emp_rw.accepted
        and d_emp_rw.text == "আমি বাড়ি যাব"
        and d_ws_rw.reason == "empty_rewrite"
        and not d_ws_rw.accepted
    )
    cases.append(_case(
        "guard_empty_and_whitespace_collapse",
        "empty_collapse_guard",
        "empty input + empty/whitespace rewrite",
        "Empty input bypassed; empty/whitespace rewrites rejected preserving raw",
        f"in={d_emp_in.reason} rw={d_emp_rw.reason} ws={d_ws_rw.reason}",
        ok8,
    ))

    # Case 9: Truncation (<0.75) and expansion (>1.30) length ratio bounds
    raw_tr = "আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব"
    d_trunc = g_asr.repair(raw_tr, lambda _t: "আমি আজ ঢাকা যাব", confidence=0.50)
    raw_ex = "আমি ঢাকা যাব"
    d_exp = g_asr.repair(raw_ex, lambda _t: "আমি আজ সকালে ট্রেনে করে ঢাকা শহরে যাব", confidence=0.50)
    ok9 = (
        not d_trunc.accepted
        and d_trunc.reason == "length_ratio_out_of_bounds"
        and d_trunc.text == raw_tr
        and not d_exp.accepted
        and d_exp.reason == "length_ratio_out_of_bounds"
        and d_exp.text == raw_ex
    )
    cases.append(_case(
        "guard_truncation_and_expansion_bounds",
        "length_ratio_bounds",
        "truncation (len_ratio<0.75) and expansion (len_ratio>1.30)",
        "Both rejected as length_ratio_out_of_bounds",
        f"trunc=({d_trunc.reason},{d_trunc.length_ratio}) exp=({d_exp.reason},{d_exp.length_ratio})",
        ok9,
    ))

    # Case 10: Latin token deletion / Bengali transliteration overwrite trap (including long-sentence short 'PDF')
    raw_lat1 = "আমার office এ আজকে meeting আছে"
    d_lat_del1 = g_cal.repair(raw_lat1, lambda _t: "আমার এ আজকে meeting আছে", confidence=0.50)
    raw_lat2 = "আমার office এ কাজ"
    d_lat_del2 = g_cal.repair(raw_lat2, lambda _t: "আমার অফিস এ কাজ", confidence=0.50)
    raw_lat_long = "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব"
    cand_lat_long = "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব"
    d_lat_long = g_cal.repair(raw_lat_long, lambda _t: cand_lat_long, confidence=0.50)
    raw_lat_typo = "আজকের deeliveery-এর সময় সকাল দশটা"
    d_lat_typo = g_asr.repair(raw_lat_typo, lambda _t: "আজকের delivery-এর সময় সকাল দশটা", confidence=0.55)
    ok10 = (
        not d_lat_del1.accepted
        and d_lat_del1.text == raw_lat1
        and not d_lat_del2.accepted
        and d_lat_del2.text == raw_lat2
        and not d_lat_long.accepted
        and d_lat_long.text == raw_lat_long
        and d_lat_long.reason == "latin_token_deleted"
        and d_lat_typo.accepted
    )
    cases.append(_case(
        "guard_latin_token_deletion_trap",
        "latin_token_deletion",
        "Delete/overwrite 'office' + 91-char 'PDF' deletion + typo repair 'deeliveery'->'delivery'",
        "All authentic Latin deletions/overwrites rejected (incl. 91-char 'PDF' -> latin_token_deleted); typo fix accepted",
        f"del1=({d_lat_del1.accepted},{d_lat_del1.reason}) del2=({d_lat_del2.accepted},{d_lat_del2.reason}) long_pdf=({d_lat_long.accepted},{d_lat_long.reason}) typo={d_lat_typo.accepted}",
        ok10,
    ))

    # Case 11: Spurious script switches & leaked control/region tags
    raw_bn = "আমি আজ সকালে বাড়ি যাব"
    script_traps = (
        "আমি আজ সকালে বাড়ি যাব ok",
        "আমি আজ সকালে مرحبا যাব",
        "আমি আজ সকালে नमस्ते যাব",
        "<fix> আমি আজ সকালে বাড়ি যাব",
        "[Barishal] আমি আজ সকালে বাড়ি যাব",
        "12345678901234567890",
    )
    s_res = [g_asr.evaluate_rewrite(raw_bn, c, confidence=0.50) for c in script_traps]
    ok11 = all((not d.accepted) and d.reason == "spurious_script_switch" and d.text == raw_bn for d in s_res)
    cases.append(_case(
        "guard_spurious_script_and_tag_leak",
        "spurious_script_switch",
        "Latin/Arabic/Devanagari/<fix>/[Barishal]/digits-only leaks",
        "All 6 rejected as spurious_script_switch",
        f"reasons={[d.reason for d in s_res]}",
        ok11,
    ))

    # Case 12: Code-mixed Banglish sentence accepts valid Bengali spelling fix
    raw_cm = "আমার office এ আজকে জরুরি meeting আচে"
    fix_cm = "আমার office এ আজকে জরুরি meeting আছে"
    d_cm = g_cal.repair(raw_cm, lambda _t: fix_cm, confidence=0.55)
    cases.append(_case(
        "guard_codemixed_valid_fix_accepted",
        "codemixed_valid_repair",
        f"{raw_cm} -> {fix_cm}",
        "Valid 1-char Bengali fix inside code-mixed text accepted with Latin preserved",
        f"accepted={d_cm.accepted} reason={d_cm.reason} edit_ratio={d_cm.edit_ratio}",
        d_cm.accepted and d_cm.text == fix_cm,
    ))

    # Case 13: Rewrite introducing invalid Bengali NFC rejected
    d_bad_nfc = g_asr.evaluate_rewrite("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে \u09bfবাড়ি যাব", confidence=0.50)
    cases.append(_case(
        "guard_rewrite_introducing_bad_nfc_rejected",
        "invalid_nfc_rewrite",
        "Rewrite introduces leading i-kar U+09BF",
        "Rejected as invalid_bengali_nfc preserving raw",
        f"accepted={d_bad_nfc.accepted} reason={d_bad_nfc.reason}",
        (not d_bad_nfc.accepted) and d_bad_nfc.reason == "invalid_bengali_nfc",
    ))

    # Case 14: Invalid guard config parameters fail-closed with ValueError
    bad_cfgs = (
        {"conf_threshold": -0.1},
        {"conf_threshold": 1.2},
        {"max_edit_ratio": -0.01},
        {"min_length_ratio": 0.0},
        {"min_length_ratio": 1.5, "max_length_ratio": 1.2},
        {"max_ngram_repeats": 1},
    )
    rejected_cfg = 0
    for kw in bad_cfgs:
        try:
            CalibratedRepairGuard(**kw)
        except ValueError:
            rejected_cfg += 1
    cases.append(_case(
        "guard_invalid_config_fail_closed",
        "config_validation",
        f"{len(bad_cfgs)} invalid guard constructor configs",
        "All invalid guard hyperparameters raise ValueError",
        f"rejected={rejected_cfg}/{len(bad_cfgs)}",
        rejected_cfg == len(bad_cfgs),
    ))

    # Case 15: route_to_sense_mode boundary verification
    route_checks = (
        ("ami bangla gan gai", False, "<bn>"),
        ("আজকে office এ meeting আছে", False, "<mix>"),
        ("আমি বাংলায় গান গাই", False, "<fix>"),
        ("আমি বাংলায় গান গাই", True, "<dialect>"),
        ("12345 ।?!", False, "<fix>"),
        ("", False, "<fix>"),
    )
    route_got = [(txt, route_to_sense_mode(txt, dialect_hint=dh), exp) for txt, dh, exp in route_checks]
    ok15 = all(g == e for _, g, e in route_got)
    cases.append(_case(
        "route_to_sense_mode_boundaries",
        "sense_mode_routing",
        "6 routing vectors (<bn>/<mix>/<fix>/<dialect>/punct/empty)",
        "Every routing boundary maps to exact expected Sense mode",
        f"got={[g for _, g, _ in route_got]}",
        ok15,
    ))

    return _summarize_category(
        "repair_guard_hallucination_traps",
        "CalibratedRepairGuard Hallucination Traps & Mode Routing",
        "shobdo.pipeline / shobdo_ear.route_to_sense_mode",
        cases,
        t0,
    )


# ---------------------------------------------------------------------------
# Category 7: Ear CompactBigramLM & OOV Rescoring
# ---------------------------------------------------------------------------


def run_ear_bigram_lm_and_oov_rescoring(repo_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []

    lm_path = repo_root / "web" / "models" / "shobdo-ear-lm-v1.json"
    size_bytes = lm_path.stat().st_size
    lm = CompactBigramLM.load(lm_path)

    # Case 1: Shipped 259 KB LM artifact integrity
    ok1 = (
        size_bytes < DEFAULT_MAX_LM_BYTES
        and lm.vocab_size > 5000
        and lm.bigram_count > 2000
        and math.isfinite(lm.unk_logp)
        and lm.unk_logp < 0.0
    )
    cases.append(_case(
        "lm_shipped_artifact_integrity",
        "lm_artifact_size_vocab",
        str(lm_path.relative_to(repo_root)),
        f"Size < {DEFAULT_MAX_LM_BYTES} B, vocab > 5000, bigrams > 2000, finite negative unk_logp",
        f"bytes={size_bytes} ({size_bytes / 1024:.1f} KiB) vocab={lm.vocab_size} bigrams={lm.bigram_count} unk={lm.unk_logp}",
        ok1,
    ))

    # Case 2: Pure OOV Bengali & Latin strings produce finite negative scores
    oov_bn = "অপরিচিতশব্দ৯৯৯ কল্পনাপ্রসূতজটিলশব্দ"
    oov_lat = "xyzzyplugh qwxzvbn"
    sc_bn_eos, sc_bn_no = lm.score(oov_bn, include_eos=True), lm.score(oov_bn, include_eos=False)
    sc_lat_eos, sc_lat_no = lm.score(oov_lat, include_eos=True), lm.score(oov_lat, include_eos=False)
    ok2 = all(math.isfinite(v) and v < 0.0 for v in (sc_bn_eos, sc_bn_no, sc_lat_eos, sc_lat_no)) and sc_bn_eos < sc_bn_no and sc_lat_eos < sc_lat_no
    cases.append(_case(
        "lm_pure_oov_finite_negative",
        "pure_oov_scores",
        f"{oov_bn!r} / {oov_lat!r}",
        "Strictly finite negative log-probs with include_eos < no_eos",
        f"bn=({sc_bn_eos:.3f},{sc_bn_no:.3f}) lat=({sc_lat_eos:.3f},{sc_lat_no:.3f})",
        ok2,
    ))

    # Case 3: Empty and whitespace-only strings score exactly 0.0
    emp_scores = [(lm.score(s, include_eos=True), lm.score(s, include_eos=False), tokenize_lm_text(s)) for s in ("", "   \t\n  ")]
    ok3 = all(e == 0.0 and n == 0.0 and t == [] for e, n, t in emp_scores)
    cases.append(_case(
        "lm_empty_and_whitespace_zero",
        "empty_string_score",
        "'' and '   \\t\\n  '",
        "Empty/whitespace tokenize to [] and score exactly 0.0",
        str(emp_scores),
        ok3,
    ))

    # Case 4: Punctuation and emoji-only strings score exactly 0.0
    p_str = "। , ? ! - ॥ ... 🔥🎵🇧🇩"
    p_toks = tokenize_lm_text(p_str)
    p_sc = lm.score(p_str)
    cases.append(_case(
        "lm_punctuation_and_emoji_only_zero",
        "punctuation_only_score",
        p_str,
        "Punctuation/emoji-only tokenizes to [] and scores 0.0",
        f"toks={p_toks} score={p_sc}",
        p_toks == [] and p_sc == 0.0,
    ))

    # Case 5: Banglish case-insensitivity and finite scoring
    b1, b2, b3 = "Office এ Meeting আছে", "office এ meeting আছে", "OFFICE এ MEETING আছে"
    sb1, sb2, sb3 = lm.score(b1), lm.score(b2), lm.score(b3)
    ok5 = tokenize_lm_text(b1) == tokenize_lm_text(b2) == tokenize_lm_text(b3) and sb1 == sb2 == sb3 and math.isfinite(sb1) and sb1 < 0.0
    cases.append(_case(
        "lm_banglish_and_case_invariance",
        "banglish_case_invariance",
        "Office / office / OFFICE mixed with Bangla",
        "Case-normalized tokenization yields bit-identical finite score",
        f"toks={tokenize_lm_text(b1)} score={sb1:.4f}",
        ok5,
    ))

    # Case 6: Nukta decomposed vs composed LM score invariance
    nfd_t = "বা\u09a1\u09bcি থেকে যা\u09af\u09bc"
    nfc_t = "বা\u09dcি থেকে যা\u09df"
    sn1, sn2 = lm.score(nfd_t), lm.score(nfc_t)
    ok6 = tokenize_lm_text(nfd_t) == tokenize_lm_text(nfc_t) and sn1 == sn2 and math.isfinite(sn1)
    cases.append(_case(
        "lm_nukta_nfd_nfc_score_invariance",
        "nukta_lm_invariance",
        "NFD vs NFC nukta phrase",
        "Identical tokenization and bit-identical LM score",
        f"nfd={sn1:.4f} nfc={sn2:.4f}",
        ok6,
    ))

    # Case 7: Prototype-collision tokens safe in dict lookup
    proto_s = "constructor toString valueOf hasOwnProperty __proto__"
    proto_sc = lm.score(proto_s)
    proto_wps = [lm.word_log_prob(w, None) for w in proto_s.lower().split()]
    ok7 = math.isfinite(proto_sc) and proto_sc < 0.0 and all(math.isfinite(v) and v < 0.0 for v in proto_wps)
    cases.append(_case(
        "lm_prototype_key_safety",
        "proto_key_lookup_safety",
        proto_s,
        "All prototype-name tokens produce finite negative log-probs without collision",
        f"score={proto_sc:.4f} word_lps={proto_wps[:3]}",
        ok7,
    ))

    # Case 8: Fluent Bengali strictly outscores corrupted / OOV distractors
    s_good = lm.score("এই কাজ করা হয়েছে")
    s_corrupt = lm.score("এই কাজ কড়া হইছে")
    s_oov4 = lm.score("জবকট মপঘচ তধনফ শষসয")
    ok8 = s_good > s_corrupt and s_good > s_oov4 and all(math.isfinite(x) for x in (s_good, s_corrupt, s_oov4))
    cases.append(_case(
        "lm_real_bengali_beats_corrupted_oov",
        "fluent_vs_corrupted_ranking",
        "এই কাজ করা হয়েছে vs কড়া হইছে vs 4-word OOV",
        "Fluent Bengali scores strictly higher than corrupted and OOV phrases",
        f"good={s_good:.3f} corrupt={s_corrupt:.3f} oov={s_oov4:.3f}",
        ok8,
    ))

    # Case 9: Shallow-fusion rescoring rescues fluent Bengali hypothesis
    hyps = [
        ("এই কাজ কড়া হইছে", -2.10),
        ("এই কাজ করা হয়েছে", -2.25),
        ("এই কাজ কোরা হইছে", -2.50),
    ]
    ranked = rescore_ctc_beam_hypotheses(hyps, lm, lm_weight=0.10, word_bonus=0.20)
    ok9 = (
        len(ranked) == 3
        and ranked[0]["text"] == normalize_transcript_nfc("এই কাজ করা হয়েছে")
        and all(math.isfinite(r["score"]) and math.isfinite(r["lm_score"]) for r in ranked)
    )
    cases.append(_case(
        "lm_rescore_rescues_fluent_hypothesis",
        "shallow_fusion_rescue",
        "3-best CTC beam with corrupted acoustic leader",
        "Rescoring elevates fluent 'এই কাজ করা হয়েছে' to rank 1",
        f"top1={ranked[0]['text']!r} score={ranked[0]['score']:.3f}",
        ok9,
    ))

    # Case 10: Rescoring deduplicates NFD/NFC/whitespace duplicates via log-add
    dup_hyps = [
        ("বা\u09a1\u09bcি  থেকে  যা\u09af\u09bc", -1.80),
        ("বাড়ি থেকে যায়", -1.80),
        ("  বা\u09a1\u09bcি থেকে যা\u09af\u09bc  ", -3.10),
        ("বাড়ি থেকে যাবে", -1.40),
    ]
    r_dup = rescore_ctc_beam_hypotheses(dup_hyps, lm, lm_weight=0.10, word_bonus=0.20)
    merged_row = next((r for r in r_dup if r["text"] == normalize_transcript_nfc("বাড়ি থেকে যায়")), None)
    ok10 = len(r_dup) == 2 and merged_row is not None and merged_row["acoustic_score"] > -1.20
    cases.append(_case(
        "lm_rescore_dedup_nfd_nfc_logadd",
        "rescore_dedup_merge",
        "3 NFD/NFC/whitespace duplicates + 1 competitor",
        "Collapses 3 equivalent forms via log-add into 1 canonical entry",
        f"n_out={len(r_dup)} merged_ac={merged_row['acoustic_score'] if merged_row else None:.4f}",
        ok10,
    ))

    # Case 11: Deterministic tie-breaking (score -> acoustic_score -> lexicographical) & -inf handling
    tie_ac = rescore_ctc_beam_hypotheses([("এক দুই", -1.50), ("এক", -1.00)], lm, lm_weight=0.0, word_bonus=0.50)
    tie_lex = rescore_ctc_beam_hypotheses([("কমল", -1.25), ("অমল", -1.25), ("alpha", -1.25)], None, lm_weight=0.10, word_bonus=0.20)
    neg_inf_r = rescore_ctc_beam_hypotheses([("হতে পারে", -math.inf), ("হতে পারে", -2.30), ("অসম্ভব", -math.inf)], lm, lm_weight=0.10, word_bonus=0.20)
    empty_r = rescore_ctc_beam_hypotheses([], lm)
    ok11 = (
        [r["text"] for r in tie_ac] == ["এক", "এক দুই"]
        and [r["text"] for r in tie_lex] == ["alpha", "অমল", "কমল"]
        and neg_inf_r[0]["text"] == "হতে পারে"
        and math.isfinite(neg_inf_r[0]["score"])
        and empty_r == []
    )
    cases.append(_case(
        "lm_rescore_deterministic_tiebreak_and_neginf",
        "deterministic_tiebreak",
        "Exact score ties, acoustic ties, -inf merge, empty list",
        "Deterministic ordering by (-score, -acoustic, text) and safe -inf log-add",
        f"tie_ac={[r['text'] for r in tie_ac]} tie_lex={[r['text'] for r in tie_lex]}",
        ok11,
    ))

    # Case 12: CompactBigramLM.from_texts fit + strict JSON serialization round-trip
    mini = CompactBigramLM.from_texts([
        "আমি বাংলায় গান গাই",
        "আমি বাংলায় কথা বলি",
        "আজকে office এ meeting আছে",
    ])
    raw_bytes = mini.to_json_bytes()
    reloaded = CompactBigramLM.from_dict(json.loads(raw_bytes.decode("utf-8")))
    probe_s = "আমি বাংলায় গান গাই"
    ok12 = (
        reloaded.vocab_size == mini.vocab_size
        and reloaded.bigram_count == mini.bigram_count
        and reloaded.score(probe_s) == mini.score(probe_s)
        and len(raw_bytes) < DEFAULT_MAX_LM_BYTES
    )
    cases.append(_case(
        "lm_fit_and_json_roundtrip",
        "lm_fit_roundtrip",
        "3-sentence mini corpus fit -> JSON -> from_dict",
        "Bit-identical score after strict JSON round-trip",
        f"bytes={len(raw_bytes)} vocab={reloaded.vocab_size} score={reloaded.score(probe_s):.4f}",
        ok12,
    ))

    return _summarize_category(
        "ear_bigram_lm_and_oov_rescoring",
        "Ear Shipped Bigram LM & OOV CTC Rescoring",
        "shobdo_ear.lm_rescore / web/models/shobdo-ear-lm-v1.json",
        cases,
        t0,
        extra={"shipped_lm_bytes": size_bytes, "vocab_size": lm.vocab_size, "bigram_count": lm.bigram_count},
    )


# ---------------------------------------------------------------------------
# Category 8: Sense 197-Char + 20-Dim Articulatory Frontend (10 Modes, 5 Dialects)
# ---------------------------------------------------------------------------


def run_sense_articulatory_frontend_10modes(repo_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []

    # Case 1: Vocab sizes, 10 modes, and sidecar fingerprint parity
    s_meta = json.loads((repo_root / "web" / "models" / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
    rt_meta = sense_frontend_meta(2)
    expected_10 = ("<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>")
    ok1 = (
        VOCAB_SIZE == 187
        and VOCAB_SIZE_V2 == 197
        and FEATURE_DIM == 20
        and MODES_V2 == expected_10
        and (s_meta.get("frontend") or {}).get("fingerprint") == rt_meta["fingerprint"]
    )
    cases.append(_case(
        "sense_vocab_and_10_modes_registry",
        "sense_v2_registry",
        "VOCAB_SIZE_V2=197, FEATURE_DIM=20, 10 modes, sidecar fingerprint",
        "Exact 187/197 vocab, 20-dim features, 10 control tags, fingerprint lock match",
        f"v1={VOCAB_SIZE} v2={VOCAB_SIZE_V2} modes={len(MODES_V2)} fp_match={(s_meta.get('frontend') or {}).get('fingerprint') == rt_meta['fingerprint']}",
        ok1,
    ))

    # Case 2: All 10 control tags encode cleanly with valid IDs and [0, 1] features
    mode_samples = {
        "<bn>": "ami banglay gan gai",
        "<mix>": "aaj office e জরুরি meeting ache",
        "<dialect>": "মুই আইজ বাজারে যামু",
        "<fix>": "আমি আজ বারি যাব",
        "<roman>": "আমি বাংলায় গান গাই",
        "<norm>": "৳১,২৫,০০০ ও ২০২৬-১২-০৮",
        "<g2p>": "স্বাস্থ্য ও বিজ্ঞান",
        "<en>": "আমি প্রতিদিন বই পড়ি",
        "<register>": "তুই কবে আসবি",
        "<punct>": "আমি বাংলায় গান গাই তুমি কি শুনবে",
    }
    mode_ok = True
    for m, txt in mode_samples.items():
        ids, feats = encode_source(txt, m, max_len=256, schema=2)
        if not (
            ids[0] == CHAR_TO_ID_V2[m]
            and ids[-1] == CHAR_TO_ID_V2[SENSE_EOS]
            and len(ids) == len(feats)
            and all(0 <= tid < VOCAB_SIZE_V2 for tid in ids)
            and all(len(f) == FEATURE_DIM and all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in f) for f in feats)
        ):
            mode_ok = False
    cases.append(_case(
        "sense_all_10_modes_encode_valid",
        "all_10_control_modes",
        "All 10 Sense v2 modes (<bn>..<punct>)",
        "Every mode produces valid IDs in [0, 197), EOS terminator, and finite [0, 1] 20-dim features",
        f"modes_verified={len(mode_samples)} all_valid={mode_ok}",
        mode_ok,
    ))

    # Case 3: Auto-schema detection & fail-closed validation on invalid mode / overflow arg
    ids_auto, _ = encode_source("আমি বাংলা", "<punct>", schema=None)
    bad_mode_err = False
    try:
        encode_source("বাংলা", "<invalid_mode>")
    except ValueError:
        bad_mode_err = True
    bad_ovf_err = False
    try:
        encode_source("বাংলা", "<bn>", on_overflow="ignore")
    except ValueError:
        bad_ovf_err = True
    cases.append(_case(
        "sense_auto_schema_and_fail_closed",
        "schema_autodetect_validation",
        "<punct> auto-schema + invalid mode/overflow args",
        "Auto-selects schema=2 for v2 tags and raises ValueError on bad mode/on_overflow",
        f"punct_id={ids_auto[0]} bad_mode={bad_mode_err} bad_ovf={bad_ovf_err}",
        ids_auto[0] == CHAR_TO_ID_V2["<punct>"] and bad_mode_err and bad_ovf_err,
    ))

    # Cases 4-8: All 5 regional Bangla dialects (Barishal, Chittagong, Mymensingh, Noakhali, Sylhet)
    dialect_samples = (
        ("Barishal", "মুই আইজ সকালে বাজারে যামু, মাছ কিনমু।"),
        ("Chittagong", "আঁই আঁজি বিয়ানে হাটত যাইয়ুম, ইলিশ কিনুম।"),
        ("Mymensingh", "আমি আইজকা সাকালে বাজারো যাইতাম, সবজি আনতাম।"),
        ("Noakhali", "আঁই আইজ্জা সকালে বাজারত যাইয়ুম, চাল কিনুম।"),
        ("Sylhet", "আমি আইজ বিয়ানে বাজারো যাইমু, চা পাতা আনমু।"),
    )
    for region, sample_txt in dialect_samples:
        ids, feats = encode_source(sample_txt, "<dialect>", max_len=256, schema=2)
        bn_count = sum(1 for f in feats if f[0] == 1.0)
        ok_d = (
            ids[0] == CHAR_TO_ID_V2["<dialect>"]
            and ids[-1] == CHAR_TO_ID_V2[SENSE_EOS]
            and len(ids) == len(feats)
            and bn_count >= 15
            and all(0 <= i < VOCAB_SIZE_V2 for i in ids)
            and all(len(f) == FEATURE_DIM and all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in f) for f in feats)
        )
        cases.append(_case(
            f"sense_dialect_{region.lower()}",
            f"dialect_{region.lower()}",
            f"[{region}] {sample_txt}",
            f"Valid <dialect> encoding with >=15 Bengali chars and finite [0, 1] 20-dim features",
            f"len={len(ids)} bn_chars={bn_count}",
            ok_d,
        ))

    # Case 9: RegionEMA over all 5 REGIONS + chunked dialect streaming & overlap stitching
    ema = RegionEMA(decay=0.65)
    ema.update([0.1, 2.4, 0.2, 0.3, 0.1])  # Chittagong peak
    ema.update([0.2, 2.1, 0.4, 0.1, 0.2])
    stitched_pair = stitch_overlap_words("আমি আজ সকালে ঢাকা থেকে", "ঢাকা থেকে চট্টগ্রাম যাব")
    long_dial = " ".join(["আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম বাজারে যাবো এবং বন্ধুদের সাথে দেখা করবো"] * 6)
    stream_res = stream_chunks(
        long_dial,
        "<dialect>",
        lambda ch, _m: (f"[Chittagong] {ch}", [0.1, 3.0, 0.1, 0.1, 0.1]),
        chunk_chars=90,
        overlap_chars=24,
        max_len=128,
    )
    ok9 = (
        REGIONS == ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
        and ema.top_region() == "Chittagong"
        and stitched_pair == "আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব"
        and stream_res.region == "Chittagong"
        and stream_res.text.startswith("[Chittagong] ")
        and len(stream_res.chunks) >= 3
    )
    cases.append(_case(
        "sense_dialect_region_ema_and_streaming",
        "region_ema_and_stitch",
        "5 REGIONS + RegionEMA + stream_chunks + stitch_overlap_words",
        "Consistent Chittagong EMA lock and deduplicated word-overlap stitching",
        f"top={ema.top_region()} chunks={len(stream_res.chunks)} stitched_pair={stitched_pair!r}",
        ok9,
    ))

    # Case 10: Exact max_len - 2 boundary (no truncation, no error under on_overflow="raise")
    ok10 = True
    for max_l in (16, 64, 256, 384):
        exact_s = "অ" * (max_l - 2)
        ids_e, feats_e = encode_source(exact_s, "<bn>", max_len=max_l, on_overflow="raise", schema=2)
        if len(ids_e) != max_l or len(feats_e) != max_l or ids_e[-1] != CHAR_TO_ID_V2[SENSE_EOS]:
            ok10 = False
    cases.append(_case(
        "sense_max_len_exact_boundary",
        "max_len_exact_boundary",
        "exact len == max_len - 2 at max_len in {16, 64, 256, 384}",
        "Passes on_overflow='raise' with exact length max_len including mode + EOS",
        f"all_4_boundaries_exact={ok10}",
        ok10,
    ))

    # Case 11: max_len overflow truncation vs fail-loud raise
    over_s = "বাংলা " * 80
    ids_t, feats_t = encode_source(over_s, "<fix>", max_len=64, on_overflow="truncate", schema=2)
    raised_ovf = False
    try:
        encode_source(over_s, "<fix>", max_len=64, on_overflow="raise", schema=2)
    except ValueError:
        raised_ovf = True
    ok11 = len(ids_t) == 64 and len(feats_t) == 64 and ids_t[-1] == CHAR_TO_ID_V2[SENSE_EOS] and raised_ovf
    cases.append(_case(
        "sense_max_len_overflow_truncate_vs_raise",
        "max_len_overflow",
        "480-char Bangla string at max_len=64",
        "truncate caps at exactly 64 tokens ending in EOS; raise throws ValueError",
        f"trunc_len={len(ids_t)} raised={raised_ovf}",
        ok11,
    ))

    # Case 12: Unbounded chunking with encode_source_chunks (including super-long token)
    long_doc = ("আমি ঢাকা থেকে office meeting এর জন্য চট্টগ্রাম যাচ্ছি। " * 25).strip()
    wins = encode_source_chunks(long_doc, "<mix>", max_len=128, overlap=24)
    super_tok_wins = encode_source_chunks("ক" * 200, "<fix>", max_len=64, overlap=16)
    ok12 = (
        len(wins) >= 5
        and all(len(w_ids) <= 128 and len(w_ids) == len(w_feats) for w_ids, w_feats, _ in wins)
        and len(super_tok_wins) == 1
        and len(super_tok_wins[0][0]) == 64
    )
    cases.append(_case(
        "sense_encode_source_chunks_unbounded",
        "unbounded_chunking",
        f"len={len(long_doc)} doc + 200-char single token",
        "All windows <= max_len with matching feature length and guaranteed forward progress",
        f"doc_windows={len(wins)} max_win={max(len(x[0]) for x in wins)} super_tok_len={len(super_tok_wins[0][0])}",
        ok12,
    ))

    # Case 13: Exact 20-dim articulatory feature semantics
    # "A ক্া ৯ ." -> single-char 'A', 3-char 'ক্া', single-char '৯', single-char '.'
    ids_sem, f_sem = encode_source("A ক\u09cd\u09be ৯ .", "<mix>", schema=2)
    f_A = f_sem[1]      # Latin uppercase, single-char word, vowel
    f_sp = f_sem[2]     # space
    f_ka = f_sem[3]     # Bengali consonant, word-start, velar
    f_has = f_sem[4]    # Bengali hasanta
    f_aa = f_sem[5]     # Bengali matra vowel sign, word-end
    f_9 = f_sem[7]      # Bengali digit, single-char word
    f_dot = f_sem[9]    # punct, single-char word
    ok13 = (
        f_A[1] == 1.0 and f_A[2] == 1.0 and f_A[6] == 1.0 and f_A[7] == 1.0 and f_A[8] == 1.0
        and f_sp[4] == 1.0
        and f_ka[0] == 1.0 and f_ka[6] == 1.0 and f_ka[10] == 1.0 and f_ka[13] == 1.0
        and f_has[0] == 1.0 and f_has[11] == 1.0
        and f_aa[0] == 1.0 and f_aa[7] == 1.0 and f_aa[8] == 1.0 and f_aa[9] == 1.0
        and f_9[0] == 1.0 and f_9[3] == 1.0 and f_9[6] == 1.0 and f_9[7] == 1.0
        and f_dot[5] == 1.0 and f_dot[6] == 1.0 and f_dot[7] == 1.0
    )
    cases.append(_case(
        "sense_20d_articulatory_feature_semantics",
        "articulatory_bit_semantics",
        "'A ক্া ৯ .' in <mix> mode",
        "Exact bit positions for script, case, digit, space, punct, word boundaries, vowel, matra, cons, hasanta, velar",
        f"len={len(ids_sem)} semantics_exact={ok13}",
        ok13,
    ))

    # Case 14: Exhaustive [0, 1] bounds & zero NaN across extreme symbols & Unicode
    extreme_str = "অআইঈকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ৎংঃঁ০১২৩৪৫৬৭৮৯৳…AZaz09!?,।॥\u200c\u200d🔥\u202e\x00"
    ids_ext, feats_ext = encode_source(extreme_str, "<norm>", max_len=256, schema=2)
    all_finite_01 = all(
        len(f) == FEATURE_DIM and all(math.isfinite(v) and v in (0.0, 1.0) for v in f)
        for f in feats_ext
    )
    ok14 = all_finite_01 and all(0 <= i < VOCAB_SIZE_V2 for i in ids_ext)
    cases.append(_case(
        "sense_20d_bounds_zero_nan_extreme_chars",
        "feature_bounds_zero_nan",
        f"{len(extreme_str)} extreme Bangla+ASCII+Taka+ZW+emoji+control chars",
        "Every feature vector has dim=20, strictly binary in {0.0, 1.0}, 0 NaN/Inf, valid IDs",
        f"n_vecs={len(feats_ext)} all_binary_finite={all_finite_01}",
        ok14,
    ))

    # Case 15: mix_latin_bias_ids anchoring
    pieces = ["<pad>", "</s>", "<unk>", "\u2581office", "office", "\u2581meet", "ing", "\u2581বাংলা", "a"]
    bias_mix = mix_latin_bias_ids("আজকে office এ meeting আছে", pieces)
    bias_bn = mix_latin_bias_ids("আমি বাংলায় গান গাই", pieces)
    ok15 = bias_mix == [3, 4, 5, 6] and bias_bn == []
    cases.append(_case(
        "sense_mix_latin_bias_ids_anchoring",
        "latin_bias_anchoring",
        "Code-mixed vs pure Bangla with subword SentencePiece table",
        "Anchors exact+subword Latin pieces [3,4,5,6] and returns [] for pure Bengali",
        f"mix={bias_mix} bn={bias_bn}",
        ok15,
    ))

    return _summarize_category(
        "sense_articulatory_frontend_10modes",
        "Sense 197-Char + 20-Dim Articulatory Frontend (10 Modes & 5 Dialects)",
        "shobdo_sense.frontend / shobdo_sense.streaming",
        cases,
        t0,
    )


# ---------------------------------------------------------------------------
# Category 9: Unicode Control, ZWJ/ZWNJ, Bidi, Diacritic Floods & Emoji
# ---------------------------------------------------------------------------


def run_unicode_control_zwj_adversarial(repo_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []
    lm = CompactBigramLM.load(repo_root / "web" / "models" / "shobdo-ear-lm-v1.json")

    # Case 1: ZWNJ + ZWJ flood stripped cleanly
    z_flood = "বাংলা" + ("\u200c" * 40) + ("\u200d" * 40) + "দেশ"
    z_norm = normalize_text(z_flood)
    z_ph = phonemize(z_flood, rules="v2", schema=2, normalize=True)
    ok1 = z_norm == "বাংলাদেশ" and "\u200c" not in z_norm and "\u200d" not in z_norm and len(z_ph.unknown) == 0
    cases.append(_case(
        "zwj_zwnj_flood_stripped_in_norm",
        "zwnj_zwj_flood",
        "বাংলা + 40*ZWNJ + 40*ZWJ + দেশ",
        "Strips all spurious ZWNJ/ZWJ -> 'বাংলাদেশ' with 0 <unk>",
        f"norm={z_norm!r} unk={z_ph.unknown}",
        ok1,
    ))

    # Case 2: Canonical Ya-phala (র + ZWJ + ্ + য) preserved + exact single-akshara grapheme clustering
    ry_s = "র\u200d\u09cdযাব ও র\u200d\u09cdযাংক"
    ry_norm = normalize_text(ry_s)
    ry_ph = phonemize(ry_s, rules="v2", schema=2, normalize=True)
    ry_segs = segment_bangla_graphemes("র\u200d\u09cdযাব")
    ok2 = (
        ry_norm == ry_s
        and "r" in ry_ph.symbols
        and "y" in ry_ph.symbols
        and len(ry_ph.unknown) == 0
        and ry_segs == ["র\u200d্যা", "ব"]
        and "\u09cd" not in ry_segs
        and "".join(ry_segs) == normalize_bangla_text("র\u200d\u09cdযাব")
    )
    cases.append(_case(
        "zwj_canonical_ya_phala_preserved",
        "canonical_ry_zwj",
        repr(ry_s),
        "Preserves canonical র+ZWJ+্+য through shobdo_norm, emits /r y/ with 0 <unk>, segments as ['র\\u200d্যা', 'ব']",
        f"syms={ry_ph.symbols} grapheme_segs={ry_segs}",
        ok2,
    ))

    # Case 3: Khanda-ta ৎ (U+09CE) coda semantics across Voice, Sense, and Error Anatomy
    kt_s = "হঠাৎ উৎকণ্ঠা চিৎকার শরৎ বিদ্যুৎ"
    kt_ph = phonemize(kt_s, rules="v2", schema=2, normalize=True)
    kt_tr = trace_text(kt_s, rules="v2", schema=2, normalize=True)
    kt_rules = [r["rule"] for w in kt_tr["words"] for r in w["rules"]]
    kt_ids, kt_feats = encode_source("হঠাৎ", "<fix>", schema=2)
    kt_ea = align_bangla_sequences("চিৎকার", "চিতকার")
    ok3 = (
        len(kt_ph.unknown) == 0
        and kt_rules.count("khanda_ta") == 5
        and kt_feats[4][0] == 1.0 and kt_feats[4][10] == 1.0  # ৎ is Bengali consonant
        and kt_ea.class_counts["virama_conjunct"] == 1
    )
    cases.append(_case(
        "khanda_ta_coda_semantics",
        "khanda_ta_u09ce",
        kt_s,
        "5x khanda_ta rules, 0 <unk>, Sense Bengali consonant flag, virama_conjunct class",
        f"khanda_ta_rules={kt_rules.count('khanda_ta')} ea_virama={kt_ea.class_counts['virama_conjunct']}",
        ok3,
    ))

    # Case 4: RTL bidi overrides & isolates (\u202a-\u202e, \u2066-\u2069, \u200e, \u200f) stripped cleanly in Stage 1
    bidi_s = "\u202eবাংলাদেশ\u202c \u2066ঢাকা\u2069 \u200eকলকাতা\u200f"
    bidi_norm = normalize_text(bidi_s)
    bidi_ry_norm = normalize_text("\u202eর\u200d\u09cdযাব\u202c \u2066বাংলা\u200bদেশ\u2069")
    bidi_ph = phonemize(bidi_s, rules="v2", schema=2, normalize=True)
    validate_schema_ids(bidi_ph.ids, expected_schema=2)
    bidi_s_ids, bidi_s_feats = encode_source(bidi_s, "<fix>", schema=2)
    bidi_lm = lm.score(bidi_s)
    bidi_ea = align_bangla_sequences(bidi_s, bidi_s)
    bidi_controls = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
    ok4 = (
        bidi_norm == "বাংলাদেশ ঢাকা কলকাতা"
        and all(ctrl not in bidi_norm for ctrl in bidi_controls)
        and bidi_ry_norm == "র\u200d\u09cdযাব বাংলাদেশ"
        and len(bidi_ph.unknown) == 0
        and "b" in bidi_ph.symbols
        and "k" in bidi_ph.symbols
        and all(0 <= i < VOCAB_SIZE_V2 for i in bidi_s_ids)
        and all(len(f) == FEATURE_DIM and all(v in (0.0, 1.0) for v in f) for f in bidi_s_feats)
        and math.isfinite(bidi_lm)
        and bidi_ea.distance == 0
    )
    cases.append(_case(
        "rtl_bidi_override_resilience",
        "rtl_bidi_controls",
        repr(bidi_s),
        "Stage 1 strips all bidi overrides/isolates while preserving র+ZWJ+্+য; 0 <unk> in Voice and finite/valid across all 5 engines",
        f"norm={bidi_norm!r} ph_len={len(bidi_ph.ids)} ph_unk={len(bidi_ph.unknown)} lm={bidi_lm:.3f}",
        ok4,
    ))

    # Case 5: Zero-width space, BOM & NBSP resilience
    zwsp_s = "\ufeffবাংলা\u200bদেশ\u00a0সুন্দর"
    zwsp_norm = normalize_text(zwsp_s)
    zwsp_ph = phonemize(zwsp_s, rules="v2", schema=2, normalize=True)
    validate_schema_ids(zwsp_ph.ids, expected_schema=2)
    zwsp_ids, zwsp_feats = encode_source(zwsp_s, "<fix>", schema=2)
    ok5 = (
        zwsp_norm == "বাংলাদেশ সুন্দর"
        and "\ufeff" not in zwsp_norm
        and "\u200b" not in zwsp_norm
        and "\u00a0" not in zwsp_norm
        and " " in zwsp_norm
        and len(zwsp_ph.unknown) == 0
        and len(zwsp_ph.ids) > 5
        and all(0 <= i < VOCAB_SIZE_V2 for i in zwsp_ids)
        and all(all(v in (0.0, 1.0) for v in f) for f in zwsp_feats)
    )
    cases.append(_case(
        "zwsp_bom_nbsp_resilience",
        "zwsp_bom_nbsp",
        repr(zwsp_s),
        "Stage 1 strips BOM/ZWSP and normalizes NBSP to ASCII space -> 'বাংলাদেশ সুন্দর' with 0 <unk>",
        f"norm={zwsp_norm!r} ph_len={len(zwsp_ph.ids)} ph_unk={len(zwsp_ph.unknown)}",
        ok5,
    ))

    # Case 6: Combining Latin diacritic flood (50x U+0301) - linear time, zero ReDoS
    t_f1 = time.perf_counter()
    flood_lat = "বাং" + ("\u0301" * 50) + "লা"
    _ = normalize_text(flood_lat)
    f1_ph = phonemize(flood_lat, rules="v2", schema=2, normalize=True)
    validate_schema_ids(f1_ph.ids, expected_schema=2)
    f1_ids, f1_feats = encode_source(flood_lat, "<fix>", schema=2)
    f1_seg = segment_bangla_graphemes(flood_lat)
    f1_ms = (time.perf_counter() - t_f1) * 1000.0
    ok6 = f1_ms < 250.0 and "".join(f1_seg) == normalize_bangla_text(flood_lat) and all(all(v in (0.0, 1.0) for v in f) for f in f1_feats)
    cases.append(_case(
        "combining_latin_diacritic_flood",
        "diacritic_flood_u0301",
        "বাং + 50*U+0301 + লা",
        "Linear-time (<250ms), valid IDs/features, lossless grapheme segmentation",
        f"elapsed_ms={f1_ms:.2f} ph_len={len(f1_ph.ids)} sense_len={len(f1_ids)}",
        ok6,
    ))

    # Case 7: Combining Bengali matra (aa-kar) flood (40x U+09BE) & consecutive duplicate kar NFC rejection
    t_f2 = time.perf_counter()
    flood_kar = "ক" + ("\u09be" * 40) + "ল"
    f2_ph = phonemize(flood_kar, rules="v2", schema=2, normalize=True)
    validate_schema_ids(f2_ph.ids, expected_schema=2)
    f2_seg = segment_bangla_graphemes(flood_kar)
    f2_guard = CalibratedRepairGuard.for_asr().evaluate_rewrite("কল", flood_kar, confidence=0.50)
    f2_nfc_valid = is_valid_bengali_nfc("ক\u09be\u09beল")
    f2_nfc_flood = is_valid_bengali_nfc(flood_kar)
    f2_nfc_ik = is_valid_bengali_nfc("ক\u09bf\u09bf")
    f2_nfc_legit = is_valid_bengali_nfc("কোথায় নৌকা গড়ো")
    f2_route = CalibratedRepairGuard.for_ocr().should_route("ক\u09be\u09beল", confidence=0.99)
    f2_ms = (time.perf_counter() - t_f2) * 1000.0
    ok7 = (
        f2_ms < 250.0
        and "".join(f2_seg) == normalize_bangla_text(flood_kar)
        and not f2_guard.accepted
        and f2_guard.reason == "degenerate_repetition"
        and (f2_nfc_valid is False)
        and (f2_nfc_flood is False)
        and (f2_nfc_ik is False)
        and (f2_nfc_legit is True)
        and (f2_route is True)
    )
    cases.append(_case(
        "combining_matra_kar_flood",
        "matra_flood_u09be",
        "ক + 40*U+09BE + ল",
        "Linear-time, valid Voice IDs, lossless grapheme concat, blocked by RepairGuard, is_valid_bengali_nfc rejects duplicate kars & forces Sense routing at conf=0.99",
        f"elapsed_ms={f2_ms:.2f} guard={f2_guard.reason} nfc_dup_kar={f2_nfc_valid} forced_route={f2_route}",
        ok7,
    ))

    # Case 8: Combining hasanta flood (40x U+09CD)
    t_f3 = time.perf_counter()
    flood_has = "ক" + ("\u09cd" * 40) + "ত"
    f3_ph = phonemize(flood_has, rules="v2", schema=2, normalize=True)
    validate_schema_ids(f3_ph.ids, expected_schema=2)
    f3_nfc = is_valid_bengali_nfc(flood_has)
    f3_route = CalibratedRepairGuard.for_ocr().should_route(flood_has, confidence=0.99)
    f3_ms = (time.perf_counter() - t_f3) * 1000.0
    ok8 = f3_ms < 250.0 and (f3_nfc is False) and (f3_route is True)
    cases.append(_case(
        "combining_hasanta_flood",
        "hasanta_flood_u09cd",
        "ক + 40*U+09CD + ত",
        "Linear-time, valid Voice IDs, is_valid_bengali_nfc==False, forced routing at conf=0.99",
        f"elapsed_ms={f3_ms:.2f} valid_nfc={f3_nfc} forced_route={f3_route}",
        ok8,
    ))

    # Case 9: Combining chandrabindu flood (30x U+0981) collapses cleanly onto nasal vowel
    flood_ch = "চ" + ("\u0981" * 30) + "দ"
    f4_ph = phonemize(flood_ch, rules="v2", schema=2, normalize=True)
    validate_schema_ids(f4_ph.ids, expected_schema=2)
    ok9 = len(f4_ph.unknown) == 0 and f4_ph.symbols == (BOS, "c", "O~", "d", EOS)
    cases.append(_case(
        "combining_chandrabindu_flood",
        "chandrabindu_flood_u0981",
        "চ + 30*U+0981 + দ",
        "Idempotently collapses 30 chandrabindus to (<bos>, c, O~, d, <eos>) with 0 <unk>",
        f"syms={f4_ph.symbols}",
        ok9,
    ))

    # Case 10: Emoji interleaved with Bengali across all 5 modules
    emo_s = "আমি 🇧🇩 বাংলায় 🎵 গান গাই 🔥"
    emo_norm = normalize_text(emo_s)
    emo_ph = phonemize(emo_s, rules="v2", schema=2, normalize=True)
    validate_schema_ids(emo_ph.ids, expected_schema=2)
    emo_ids, emo_feats = encode_source(emo_s, "<fix>", schema=2)
    emo_lm = lm.score(emo_s)
    emo_seg = segment_bangla_graphemes(emo_s)
    ok10 = (
        "বাংলা" in emo_norm
        and "b" in emo_ph.symbols
        and all(0 <= i < VOCAB_SIZE_V2 for i in emo_ids)
        and all(all(v in (0.0, 1.0) for v in f) for f in emo_feats)
        and math.isfinite(emo_lm) and emo_lm < 0.0
        and "".join(emo_seg) == normalize_bangla_text(emo_s)
    )
    cases.append(_case(
        "emoji_interleaved_with_bangla",
        "emoji_interleaved",
        emo_s,
        "All 5 engines handle emoji+Bangla cleanly with valid IDs, finite LM score, lossless graphemes",
        f"ph_len={len(emo_ph.ids)} lm={emo_lm:.3f} n_graphemes={len(emo_seg)}",
        ok10,
    ))

    # Case 11: NUL byte & C0 control characters
    nul_s = "বাংলা\x00\x07\x1bদেশ"
    nul_ph = phonemize(nul_s, rules="v2", schema=2, normalize=True)
    validate_schema_ids(nul_ph.ids, expected_schema=2)
    nul_ids, nul_feats = encode_source(nul_s, "<fix>", schema=2)
    ok11 = (
        "b" in nul_ph.symbols
        and "d" in nul_ph.symbols
        and all(0 <= i < VOCAB_SIZE_V2 for i in nul_ids)
        and all(all(v in (0.0, 1.0) for v in f) for f in nul_feats)
    )
    cases.append(_case(
        "null_byte_and_c0_control_chars",
        "nul_c0_controls",
        repr(nul_s),
        "No C-string NUL truncation or crash; both বাংলা and দেশ phonemes emitted with valid IDs",
        f"ph_syms={nul_ph.symbols} sense_len={len(nul_ids)}",
        ok11,
    ))

    # Case 12: Pure control / emoji / punctuation strings fail-closed in phonemize
    unpronounceable = ("", "   \t\n ", "।?!.,", "🔥🎵", "\u200b\u202e\u202c", "\u200c\u200d")
    rejected_u = 0
    for s in unpronounceable:
        try:
            phonemize(s, rules="v2", schema=2, normalize=True)
        except ValueError as exc:
            if "nothing to pronounce" in str(exc):
                rejected_u += 1
    cases.append(_case(
        "pure_control_and_emoji_phonemize_fails_closed",
        "unpronounceable_fail_closed",
        f"{len(unpronounceable)} empty/punct/emoji/bidi-only strings",
        "All raise ValueError('nothing to pronounce') fail-closed",
        f"rejected={rejected_u}/{len(unpronounceable)}",
        rejected_u == len(unpronounceable),
    ))

    return _summarize_category(
        "unicode_control_zwj_adversarial",
        "Unicode Control, ZWJ/ZWNJ, Bidi, Diacritic Floods & Emoji",
        "shobdo_norm / shobdo_voice / shobdo_sense / shobdo_ear / shobdo_read / shobdo_interp",
        cases,
        t0,
    )


# ---------------------------------------------------------------------------
# Category 10: Error Anatomy Exact Mathematical & Linguistic Invariants
# ---------------------------------------------------------------------------


def run_error_anatomy_exact_invariants() -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: list[dict[str, Any]] = []

    char_pairs = [
        ("বিদ্যাজীবী", "বিদাজীবী"),
        ("মার্চ", "মা্চ"),
        ("স্বাস্থ্য ও শিক্ষা", "সাস্থ্য ও সিক্ষা"),
        ("নোবেল পুরস্কার", "নবিল পুরস্কার"),
        ("কাপ ভরা কফি", "কাবারা কখ"),
        ("হাইতিতে", "হাইটিটে"),
        ("delivery-এর", "deeliveery এর"),
        ("লক্ষ্মীপূজা", "লক্ষীপুজা"),
        ("চাঁদ ও কাঁটা", "চাদ ও কাটা"),
        ("বাড়ি থেকে গাড়ি", "বারি থেকে গারি"),
        ("বাংলাদেশ", ""),
        ("", "বাংলাদেশ"),
    ]

    # Case 1: Exact Levenshtein optimality in char unit
    mismatches_c = []
    for ref, hyp in char_pairs:
        res = align_bangla_sequences(ref, hyp, unit="char")
        exact = _reference_levenshtein(res.ref_norm, res.hyp_norm)
        if res.distance != exact:
            mismatches_c.append((ref, hyp, res.distance, exact))
    cases.append(_case(
        "ea_exact_levenshtein_optimality_char",
        "levenshtein_optimality_char",
        f"{len(char_pairs)} Bangla/conjunct/code-mixed pairs",
        "align_bangla_sequences(unit='char').distance == independent DP on 100% of pairs",
        f"matched={len(char_pairs) - len(mismatches_c)}/{len(char_pairs)} mismatches={mismatches_c}",
        len(mismatches_c) == 0,
    ))

    # Case 2: Exact Levenshtein optimality in grapheme unit
    mismatches_g = []
    for ref, hyp in char_pairs:
        res = align_bangla_sequences(ref, hyp, unit="grapheme")
        exact = _reference_levenshtein(
            segment_bangla_graphemes(res.ref_norm, normalize=False),
            segment_bangla_graphemes(res.hyp_norm, normalize=False),
        )
        if res.distance != exact:
            mismatches_g.append((ref, hyp, res.distance, exact))
    cases.append(_case(
        "ea_exact_levenshtein_optimality_grapheme",
        "levenshtein_optimality_grapheme",
        f"{len(char_pairs)} pairs in unit='grapheme'",
        "align_bangla_sequences(unit='grapheme').distance == independent DP over graphemes",
        f"matched={len(char_pairs) - len(mismatches_g)}/{len(char_pairs)} mismatches={mismatches_g}",
        len(mismatches_g) == 0,
    ))

    # Case 3: Symmetry of Levenshtein distance d(a, b) == d(b, a) in both units
    sym_ok = True
    for ref, hyp in char_pairs:
        for unit in ("char", "grapheme"):
            d_ab = align_bangla_sequences(ref, hyp, unit=unit).distance
            d_ba = align_bangla_sequences(hyp, ref, unit=unit).distance
            if d_ab != d_ba:
                sym_ok = False
    cases.append(_case(
        "ea_distance_symmetry",
        "metric_symmetry",
        f"{len(char_pairs)} pairs x 2 units",
        "d(a, b) == d(b, a) across every pair in char and grapheme modes",
        f"symmetric_all={sym_ok}",
        sym_ok,
    ))

    # Case 4: Identity d(a, a) == 0 & triangle inequality d(a, c) <= d(a, b) + d(b, c)
    triplets = [
        ("স্বাস্থ্য", "সাস্থ্য", "শাস্তি"),
        ("বিজ্ঞান", "বিগান", "বিমান"),
        ("বাড়ি যাব", "বারি যাব", "বারি যাবে"),
        ("নোবেল", "নবিল", "কপিল"),
        ("delivery-এর", "deliver এর", "ডেলিভারি এর"),
        ("ক্ষ্মী", "ক্ষী", "খী"),
    ]
    tri_ok = True
    for a, b, c in triplets:
        if align_bangla_sequences(a, a).distance != 0:
            tri_ok = False
        dab = align_bangla_sequences(a, b).distance
        dbc = align_bangla_sequences(b, c).distance
        dac = align_bangla_sequences(a, c).distance
        if dac > dab + dbc:
            tri_ok = False
    cases.append(_case(
        "ea_identity_and_triangle_inequality",
        "metric_triangle_inequality",
        f"{len(triplets)} Bengali word/phrase triplets",
        "d(a,a)==0 and d(a,c) <= d(a,b) + d(b,c) for every triplet",
        f"all_triplets_valid={tri_ok}",
        tri_ok,
    ))

    # Case 5: Exact 9-class partition invariant (sum(class_counts) == total edits == SUB+DEL+INS)
    part_ok = True
    for ref, hyp in char_pairs:
        for unit in ("char", "grapheme"):
            res = align_bangla_sequences(ref, hyp, unit=unit)
            if not (
                tuple(res.class_counts.keys()) == LINGUISTIC_CLASSES
                and len(res.class_counts) == 9
                and sum(res.class_counts.values()) == res.distance
                and (res.substitutions + res.deletions + res.insertions) == res.distance
                and (res.matches + res.substitutions + res.deletions) == res.ref_len
                and (res.matches + res.substitutions + res.insertions) == res.hyp_len
            ):
                part_ok = False
    cases.append(_case(
        "ea_nine_class_partition_exact_sum",
        "nine_class_partition",
        f"{len(char_pairs)} pairs x 2 units",
        "sum(9 class_counts) == distance == SUB+DEL+INS and exact ref/hyp length conservation",
        f"all_partitions_exact={part_ok}",
        part_ok,
    ))

    # Case 6: Classes 1-2 (virama_conjunct, matra_vowel_sign)
    c12_checks = (
        ("মার্চ", "মা্চ", "virama_conjunct"),
        ("চিৎকার", "চিতকার", "virama_conjunct"),
        ("নোবেল", "নবিল", "matra_vowel_sign"),
        ("প্রতীক", "প্রতিক", "matra_vowel_sign"),
    )
    ok_c12 = all(align_bangla_sequences(r, h).class_counts[cls] > 0 for r, h, cls in c12_checks)
    cases.append(_case(
        "ea_class_virama_and_matra",
        "taxonomy_virama_matra",
        "মার্চ/মা্চ, চিৎকার/চিতকার, নোবেল/নবিল, প্রতীক/প্রতিক",
        "Accurate attribution into virama_conjunct and matra_vowel_sign",
        f"all_matched={ok_c12}",
        ok_c12,
    ))

    # Case 7: Classes 3-5 (nukta_flap_retroflex, nasal_chandrabindu, sibilant_merger)
    c35_checks = (
        ("ছুড়ে", "ছুরে", "nukta_flap_retroflex"),
        ("হাইতিতে", "হাইটিটে", "nukta_flap_retroflex"),
        ("ঘেঁষা", "ঘেষা", "nasal_chandrabindu"),
        ("পারমানবিক", "পারমাণবিক", "nasal_chandrabindu"),
        ("শল্য", "সল্য", "sibilant_merger"),
    )
    ok_c35 = all(align_bangla_sequences(r, h).class_counts[cls] > 0 for r, h, cls in c35_checks)
    cases.append(_case(
        "ea_class_nukta_nasal_sibilant",
        "taxonomy_nukta_nasal_sibilant",
        "ছুড়ে/ছুরে, হাইতিতে/হাইটিটে, ঘেঁষা/ঘেষা, পারমানবিক/পারমাণবিক, শল্য/সল্য",
        "Accurate attribution into nukta_flap_retroflex, nasal_chandrabindu, sibilant_merger",
        f"all_matched={ok_c35}",
        ok_c35,
    ))

    # Case 8: Classes 6-9 (aspiration_voicing, latin_codeswitch, whitespace_punct, other_grapheme)
    c69_checks = (
        ("রোদ", "রোধ", "aspiration_voicing"),
        ("delivery", "deeliveery", "latin_codeswitch"),
        ("অসংখ্য", "অsংখ্য", "latin_codeswitch"),
        ("একতৃতীয়াংশ", "এক তৃতীয়াংশ", "whitespace_punct"),
        ("ঐতিহ্য", "এতিহ্য", "other_grapheme"),
    )
    ok_c69 = all(align_bangla_sequences(r, h).class_counts[cls] > 0 for r, h, cls in c69_checks)
    cases.append(_case(
        "ea_class_aspiration_latin_ws_other",
        "taxonomy_asp_latin_ws_other",
        "রোদ/রোধ, delivery, অসংখ্য, একতৃতীয়াংশ, ঐতিহ্য",
        "Accurate attribution into aspiration_voicing, latin_codeswitch, whitespace_punct, other_grapheme",
        f"all_matched={ok_c69}",
        ok_c69,
    ))

    # Case 9: Conjunct accuracy bounds [0, 100] & character conservation
    conj_scenarios = [
        [("স্বাস্থ্য ও বিজ্ঞান", "স্বাস্থ্য ও বিজ্ঞান")],  # 100% conjunct acc
        [("স্বাস্থ্য ও বিজ্ঞান", "সাস্থ্য ও বিগান")],      # partial conjunct acc
        [("ক্ষ্মী", "আ")],                                 # 0% conjunct acc
        [("আমি বাড়ি যাব", "আমি বারি যাব")],               # 0 conjunct ref chars
    ]
    conj_ok = True
    conj_accs = []
    for batch in conj_scenarios:
        for r, h in batch:
            al = align_bangla_sequences(r, h)
            if not (
                0 <= al.conjunct_correct <= al.conjunct_ref_chars
                and 0 <= al.non_conjunct_correct <= al.non_conjunct_ref_chars
                and (al.conjunct_ref_chars + al.non_conjunct_ref_chars) == al.ref_len
            ):
                conj_ok = False
        rep = analyze_corpus(batch, name="conj_bound")
        cs = rep["conjunct_stats"]
        ca = cs["conjunct_accuracy_pct"]
        nca = cs["non_conjunct_accuracy_pct"]
        conj_accs.append((ca, nca))
        if not (0.0 <= ca <= 100.0 and 0.0 <= nca <= 100.0):
            conj_ok = False
    cases.append(_case(
        "ea_conjunct_accuracy_bounds_and_conservation",
        "conjunct_accuracy_bounds",
        "4 scenarios: 100%, partial, 0%, and zero-conjunct pairs",
        "conjunct_correct<=conjunct_ref, ref conservation, and accuracy strictly in [0, 100]",
        f"accs={conj_accs}",
        conj_ok,
    ))

    # Case 10: Empty & one-sided boundary alignments
    r_ee = align_bangla_sequences("", "")
    r_eb = align_bangla_sequences("", "বাংলা")
    r_be = align_bangla_sequences("বাংলা", "")
    ok10 = (
        r_ee.distance == 0 and r_ee.cer_pct == 0.0 and r_ee.ops == ()
        and r_eb.distance == 5 and r_eb.insertions == 5 and r_eb.cer_pct == 100.0
        and r_be.distance == 5 and r_be.deletions == 5 and r_be.cer_pct == 100.0
    )
    cases.append(_case(
        "ea_empty_and_boundary_alignments",
        "empty_alignment_bounds",
        "('', ''), ('', 'বাংলা'), ('বাংলা', '')",
        "Exact distance, op counts, and CER=0.0/100.0 on empty boundaries",
        f"ee={r_ee.distance} eb={r_eb.distance} be={r_be.distance}",
        ok10,
    ))

    # Case 11: Grapheme segmentation lossless concatenation invariant
    seg_inputs = (
        "",
        "মার্চ",
        "স্বাস্থ্য",
        "ক্ষ্মী",
        "চাঁদ",
        "হঠাৎ",
        "বা\u09a1\u09bcি গা\u09a1\u09bcি",
        "আমি 🇧🇩 বাংলায় office যাই।",
    )
    seg_ok = all("".join(segment_bangla_graphemes(s)) == normalize_bangla_text(s) for s in seg_inputs)
    seg_exact = (
        segment_bangla_graphemes("মার্চ") == ["মা", "র্চ"]
        and segment_bangla_graphemes("স্বাস্থ্য") == ["স্বা", "স্থ্য"]
        and segment_bangla_graphemes("ক্ষ্মী") == ["ক্ষ্মী"]
    )
    cases.append(_case(
        "ea_grapheme_segmentation_lossless_concat",
        "grapheme_lossless_concat",
        f"{len(seg_inputs)} Bangla+conjunct+emoji strings",
        "''.join(segment_bangla_graphemes(s)) == normalize_bangla_text(s) and exact aksharas",
        f"lossless={seg_ok} akshara_exact={seg_exact}",
        seg_ok and seg_exact,
    ))

    # Case 12: analyze_corpus aggregate conservation & empty corpus handling
    agg_empty = analyze_corpus([], name="empty")
    agg_mix = analyze_corpus(char_pairs[:10], name="mix10")
    share_sum = sum(agg_mix["class_shares_pct"].values())
    ok12 = (
        agg_empty["n_pairs"] == 0
        and agg_empty["total_edits"] == 0
        and agg_empty["sample_cer_pct"] == 0.0
        and agg_mix["n_pairs"] == 10
        and sum(agg_mix["class_counts"].values()) == agg_mix["total_edits"]
        and abs(share_sum - 100.0) <= 0.3
        and 0.0 <= agg_mix["conjunct_stats"]["conjunct_accuracy_pct"] <= 100.0
        and 0.0 <= agg_mix["conjunct_stats"]["non_conjunct_accuracy_pct"] <= 100.0
    )
    cases.append(_case(
        "ea_analyze_corpus_aggregation_invariants",
        "corpus_aggregation",
        "empty corpus + 10-pair mixed corpus",
        "Exact edit conservation, share sum ~100%, bounded conjunct accuracy",
        f"edits={agg_mix['total_edits']} share_sum={share_sum:.2f} conj_acc={agg_mix['conjunct_stats']['conjunct_accuracy_pct']}",
        ok12,
    ))

    # Case 13: Invalid alignment unit & EQ classify_bangla_edit fail-closed
    unit_err = False
    try:
        align_bangla_sequences("বাংলা", "বাংলা", unit="word")
    except ValueError:
        unit_err = True
    eq_err = False
    try:
        classify_bangla_edit("EQ", "ক", "ক")
    except ValueError:
        eq_err = True
    cases.append(_case(
        "ea_invalid_unit_and_eq_classify_fail_closed",
        "api_fail_closed",
        "unit='word' and classify_bangla_edit('EQ', ...)",
        "Both raise ValueError fail-closed",
        f"unit_err={unit_err} eq_err={eq_err}",
        unit_err and eq_err,
    ))

    # Case 14: display_bangla_token & parse_dialect_output utilities
    reg, bn_p, en_p = parse_dialect_output("[Sylhet] আমি আজ বাজারে যাবো | I will go to the market today")
    reg_none, bn_only, en_empty = parse_dialect_output("আমি বাংলায় গান গাই")
    ok14 = (
        display_bangla_token("") == "<eps>"
        and display_bangla_token(" ") == "<sp>"
        and display_bangla_token("\u09c7") == "\u25cc\u09c7"
        and display_bangla_token("\u200d") == "<ZWJ>"
        and display_bangla_token("\u200c") == "<ZWNJ>"
        and reg == "Sylhet"
        and bn_p == "আমি আজ বাজারে যাবো"
        and en_p == "I will go to the market today"
        and reg_none is None
        and bn_only == "আমি বাংলায় গান গাই"
        and en_empty == ""
    )
    disp_e_kar = display_bangla_token("\u09c7")
    cases.append(_case(
        "ea_display_token_and_dialect_parser",
        "display_and_dialect_parser",
        "Bare matra/ZWJ/ZWNJ display + [Sylhet] dialect string",
        "Exact dotted-circle/tag rendering and structured dialect parsing",
        f"reg={reg} disp_e_kar={disp_e_kar!r}",
        ok14,
    ))

    return _summarize_category(
        "error_anatomy_exact_invariants",
        "Error Anatomy Levenshtein Optimality, Symmetry & 9-Class Invariants",
        "shobdo_interp.error_anatomy",
        cases,
        t0,
    )


# ---------------------------------------------------------------------------
# Top-Level Suite Runner & CLI
# ---------------------------------------------------------------------------


def run_linguistic_stress_suite(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Execute all 10 deterministic Bengali linguistic & edge-pipeline stress categories."""
    t0 = time.perf_counter()
    root = Path(repo_root) if repo_root is not None else REPO_ROOT

    categories = [
        run_conjuncts_and_phala(root),
        run_nukta_nfc_nfd_invariance(root),
        run_schwa_deletion_and_vowel_harmony(),
        run_south_asian_numbers_currency_dates(),
        run_ssml_adversarial_and_prosody(),
        run_repair_guard_hallucination_traps(),
        run_ear_bigram_lm_and_oov_rescoring(root),
        run_sense_articulatory_frontend_10modes(root),
        run_unicode_control_zwj_adversarial(root),
        run_error_anatomy_exact_invariants(),
    ]

    total_cats = len(categories)
    passed_cats = sum(1 for c in categories if c["passed"])
    total_cases = sum(c["total_cases"] for c in categories)
    passed_cases = sum(c["passed_cases"] for c in categories)
    skipped_cases = sum(c["skipped_cases"] for c in categories)
    failed_cases = sum(c["failed_cases"] for c in categories)
    advisories = [
        {"category": c["category"], "case_id": adv["case_id"], "note": adv["note"]}
        for c in categories
        for adv in c.get("advisories", [])
    ]

    return sanitize_finite({
        "schema_version": 1,
        "suite_version": SUITE_VERSION,
        "all_passed": (failed_cases == 0 and skipped_cases == 0 and passed_cats == total_cats and total_cases >= 100),
        "categories_total": total_cats,
        "categories_passed": passed_cats,
        "cases_total": total_cases,
        "cases_passed": passed_cases,
        "cases_failed": failed_cases,
        "cases_skipped": skipped_cases,
        "pass_rate_pct": round(100.0 * passed_cases / max(total_cases, 1), 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "advisories_count": len(advisories),
        "advisories": advisories,
        "category_counts": {c["category"]: c["total_cases"] for c in categories},
        "categories": {c["category"]: c for c in categories},
    })


def _format_human_summary(report: dict[str, Any]) -> str:
    lines = [
        f"Shobdo Bangla Linguistic Stress Suite v{report['suite_version']}",
        f"Status: {'PASS' if report['all_passed'] else 'FAIL'} | "
        f"{report['cases_passed']}/{report['cases_total']} cases passed "
        f"({report['cases_failed']} failed, {report['cases_skipped']} skipped) in {report['elapsed_ms']:.2f} ms",
        "-" * 88,
    ]
    for cat_key in STRESS_CATEGORIES:
        cat = report["categories"][cat_key]
        status = "PASS" if cat["passed"] else "FAIL"
        lines.append(
            f"[{status}] {cat_key:36s} {cat['passed_cases']:3d}/{cat['total_cases']:<3d} "
            f"({cat['pass_rate_pct']:6.2f}%)  {cat['elapsed_ms']:6.2f} ms"
        )
        for c in cat["cases"]:
            if not c["passed"]:
                lines.append(f"  FAIL {c['id']}: expected={c['expected_invariant']} | observed={c['observed']}")
    if report["advisories"]:
        lines.append("-" * 88)
        lines.append(f"Edge Advisories Recorded ({report['advisories_count']}):")
        for adv in report["advisories"]:
            lines.append(f"  * [{adv['category']}::{adv['case_id']}] {adv['note']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Shobdo 100+ case Bengali linguistic, orthographic, and edge-pipeline stress suite."
    )
    parser.add_argument("--json", action="store_true", help="Emit strict finite JSON report to stdout.")
    args = parser.parse_args(argv)

    report = run_linguistic_stress_suite(REPO_ROOT)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(_format_human_summary(report))
    return 0 if report["all_passed"] else 1


__all__ = [
    "STRESS_CATEGORIES",
    "SUITE_VERSION",
    "main",
    "run_conjuncts_and_phala",
    "run_ear_bigram_lm_and_oov_rescoring",
    "run_error_anatomy_exact_invariants",
    "run_linguistic_stress_suite",
    "run_nukta_nfc_nfd_invariance",
    "run_repair_guard_hallucination_traps",
    "run_schwa_deletion_and_vowel_harmony",
    "run_sense_articulatory_frontend_10modes",
    "run_south_asian_numbers_currency_dates",
    "run_ssml_adversarial_and_prosody",
    "run_unicode_control_zwj_adversarial",
    "sanitize_finite",
]


if __name__ == "__main__":
    raise SystemExit(main())
