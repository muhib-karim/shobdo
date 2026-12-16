"""Comprehensive 100+ Case Bengali Linguistic, Orthographic & Edge-Pipeline Adversarial Stress Suite."""

from __future__ import annotations
import argparse, json, math, re, sys, time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path: sys.path.insert(0, str(REPO_ROOT))

from shobdo import Phonology, VoiceONNX
from shobdo.pipeline import CalibratedRepairGuard
from shobdo_ear import route_to_sense_mode
from shobdo_ear.lm_rescore import DEFAULT_MAX_LM_BYTES, CompactBigramLM, rescore_ctc_beam_hypotheses, tokenize_lm_text
from shobdo_ear.vocab import normalize_transcript_nfc
from shobdo_interp.error_anatomy import (
    LINGUISTIC_CLASSES, align_bangla_sequences, analyze_corpus, classify_bangla_edit,
    display_bangla_token, normalize_bangla_text, parse_dialect_output, segment_bangla_graphemes,
)
from shobdo_norm.rules import normalize_text
from shobdo_read.vocab import is_valid_bengali_nfc, normalize_ocr_nfc
from shobdo_sense.frontend import (
    CHAR_TO_ID_V2, EOS as SENSE_EOS, FEATURE_DIM, MODES_V2, VOCAB_SIZE, VOCAB_SIZE_V2,
    encode_source, encode_source_chunks, frontend_meta as sense_frontend_meta, mix_latin_bias_ids, normalize_input as sense_normalize_input,
)
from shobdo_sense.streaming import REGIONS, RegionEMA, stitch_overlap_words, stream_chunks
from shobdo_voice.ssml import BREAK_MS_MAX, BREAK_MS_MIN, PITCH_ST_MAX, PITCH_ST_MIN, RATE_MAX, RATE_MIN, parse_ssml
from shobdo_voice.text import (
    BOS, DANDA, EOS, SYMBOLS_V1, SYMBOLS_V2, UNK, WEIGHT_HEAVY,
    frontend_fingerprint as voice_frontend_fingerprint, phonemize, project_v2_to_v1, trace_text, validate_schema_ids, word_to_phonemes,
)

SUITE_VERSION = "1.0.0"
STRESS_CATEGORIES: tuple[str, ...] = (
    "conjuncts_and_phala", "nukta_nfc_nfd_invariance", "schwa_deletion_and_vowel_harmony",
    "south_asian_numbers_currency_dates", "ssml_adversarial_and_prosody", "repair_guard_hallucination_traps",
    "ear_bigram_lm_and_oov_rescoring", "sense_articulatory_frontend_10modes",
    "unicode_control_zwj_adversarial", "error_anatomy_exact_invariants",
)
_DIGIT_RE = re.compile(r"[0-9\u09e6-\u09ef]")


def sanitize_finite(obj: Any) -> Any:
    """Recursively replace non-finite floats with None so JSON stays strictly finite."""
    if obj is None or isinstance(obj, (bool, str, int)): return obj
    if isinstance(obj, float): return obj if math.isfinite(obj) else None
    if isinstance(obj, dict): return {str(k): sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [sanitize_finite(v) for v in obj]
    return str(obj)


def _case(cid: str, focus: str, inp: str, exp: str, obs: str, ok: bool, adv: str | None = None) -> dict[str, Any]:
    return {"id": cid, "focus": focus, "input_preview": inp[:160], "expected_invariant": exp,
            "observed": obs[:240], "passed": bool(ok), "skipped": False, "advisory": adv}


def _summarize(cat: str, title: str, comp: str, cases: list[dict[str, Any]], t0: float, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    tot = len(cases); pn = sum(1 for c in cases if c["passed"]); sn = sum(1 for c in cases if c.get("skipped")); fn = tot - pn - sn
    advs = [{"case_id": c["id"], "note": str(c["advisory"])} for c in cases if c.get("advisory")]
    rep = {"category": cat, "title": title, "components": comp, "passed": fn == 0 and sn == 0 and tot > 0,
           "total_cases": tot, "passed_cases": pn, "failed_cases": fn, "skipped_cases": sn,
           "pass_rate_pct": round(100.0 * pn / max(tot, 1), 2), "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
           "advisories": advs, "cases": cases}
    if extra: rep["metrics"] = extra
    return rep


def _ph_str(word: str, *, rules: str = "v2", schema: int = 1) -> str:
    phones, _, unk = word_to_phonemes(word, mode="phonological", rules=rules, schema=schema)
    return f"UNK:{unk}" if unk else " ".join(phones)


def _ref_lev(a: list[str] | str, b: list[str] | str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1): cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def _raises_val(fn, *a, msg_substr: str = "", **kw) -> bool:
    try: fn(*a, **kw); return False
    except ValueError as exc: return (msg_substr in str(exc)) if msg_substr else True


def run_conjuncts_and_phala(repo_root: Path) -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    _CONJ_TABLE = (
        ("conj_3cons_kshma", "3_cons_kshma", "লক্ষ্মী সূক্ষ্ম", ("k", "k", "h", "i~"), ("kshma",)),
        ("conj_3cons_stra", "3_cons_stra", "স্ত্রী অস্ত্র বস্ত্র", ("s", "t", "r", "i"), ()),
        ("conj_3cons_ntwa", "3_cons_ntwa", "সান্ত্বনা", ("S", "a", "n", "t"), ()),
        ("conj_3cons_swasthya_boishishtya", "3_cons_sthya_shtya", "স্বাস্থ্য বৈশিষ্ট্য", ("S", "a", "s", "t", "h", "o"), ()),
        ("conj_3cons_ucchwas_ntrya", "3_cons_cchwa_ntrya", "উচ্ছ্বাস স্বাতন্ত্র্য", ("u", "c", "c", "h", "a", "S"), ()),
        ("conj_nja_cluster", "conj_nja", "অঞ্জলি রঞ্জন ব্যঞ্জন", ("n", "j"), ()),
        ("conj_gya_init_vs_medial", "conj_gya", "জ্ঞান বিজ্ঞান", ("g", "E~", "n", "<sp>", "b", "i", "g", "g", "a~", "n"), ("gya_initial", "gya_medial")),
        ("conj_ksha_init_vs_medial", "conj_ksha", "ক্ষমা শিক্ষা", ("k", "h", "O", "m", "a", "<sp>", "S", "i", "k", "k", "h", "a"), ("ksha_initial", "ksha_medial")),
        ("phala_rphola", "r_phala", "প্রথম প্রকাশ গ্রাম দ্রুত", ("p", "r", "o", "t", "h", "O", "m"), ("rphola_raise_o",)),
        ("phala_jophola", "y_phala", "ব্যথা ব্যক্তি সত্য র\u200d্যাব", ("b", "E", "t", "h", "a", "<sp>", "b", "e", "k", "t", "i", "<sp>", "S", "O", "t", "t", "o", "<sp>", "r", "y", "E", "b"), ("jophola_initial_ae", "jophola_initial_raised", "jophola_geminate", "ry_cluster")),
        ("phala_reph", "reph_cluster", "ধর্ম সূর্য কার্য মার্চ", ("d", "h", "O", "r", "m", "o", "<sp>", "S", "u", "r", "j", "o"), ()),
        ("phala_bophola", "b_phala", "স্বাধীন বিশ্ব উদ্বেগ দিগ্বিজয় সত্ত্বা", ("S", "a", "d", "h", "i", "n", "<sp>", "b", "i", "S", "S", "o", "<sp>", "u", "d", "b", "e", "g"), ("bophola_initial", "bophola_geminate")),
        ("phala_mophola", "m_phala", "শ্মশান আত্মা বাল্মীকি জন্ম ব্রাহ্মণ", ("S", "O~", "S", "a", "n", "<sp>", "a", "t", "t", "a~", "<sp>", "b", "a", "l", "m", "i", "k", "i"), ("mophola_initial", "mophola_geminate", "hma")),
        ("phala_lphola_and_hla", "l_phala", "ক্লাস প্ল্যাটফর্ম আহ্লাদ শ্লোক", ("a", "l", "l", "h", "a", "d"), ("hla",)),
    )
    for cid, focus, text, subseq, exp_rules in _CONJ_TABLE:
        p1, p2 = Phonology.phonemize(text, rules="v1", schema=1, normalize=True), Phonology.phonemize(text, rules="v2", schema=2, normalize=True)
        validate_schema_ids(p1.ids, expected_schema=1); validate_schema_ids(p2.ids, expected_schema=2)
        proj = project_v2_to_v1(p2.ids); validate_schema_ids(proj, expected_schema=1)
        ta, tb = Phonology.trace(text, rules="v2", schema=2, normalize=True), Phonology.trace(text, rules="v2", schema=2, normalize=True)
        fired = [r["rule"] for w in ta["words"] for r in w["rules"]]
        ss, subs = " ".join(p2.symbols), " ".join(subseq)
        ok = not p1.unknown and not p2.unknown and UNK not in p1.symbols and UNK not in p2.symbols and p2.symbols[0] == BOS and p2.symbols[-1] == EOS and subs in ss and ta == tb and all(r in fired for r in exp_rules)
        cases.append(_case(cid, focus, text, f"Valid v1/v2 IDs, 0 <unk>, contains /{subs}/", f"syms={ss} rules={fired}", ok))

    p_f2, p_f1 = phonemize("আফশোস", rules="v2", schema=2), phonemize("আফশোস", rules="v2", schema=1)
    rej = _raises_val(validate_schema_ids, p_f2.ids, expected_schema=1)
    proj_f = project_v2_to_v1(p_f2.ids); validate_schema_ids(proj_f, expected_schema=1)
    cases.append(_case("schema_v1_v2_projection_and_guard", "schema_contract", "আফশোস (schema 1 vs schema 2)",
                       "46/67 append-only schema, distinct fingerprints, cross-schema ValueError, exact v2->v1 projection",
                       f"s1={p_f1.symbols} s2={p_f2.symbols} rejected={rej}",
                       len(SYMBOLS_V1) == 46 and len(SYMBOLS_V2) == 67 and SYMBOLS_V2[:46] == SYMBOLS_V1 and voice_frontend_fingerprint(1) != voice_frontend_fingerprint(2) and "f" in p_f2.symbols and "f" not in p_f1.symbols and rej and tuple(proj_f) == p_f1.ids))

    meta = json.loads((repo_root / "web" / "models" / "shobdo-voice-v2-pro-int8.json").read_text(encoding="utf-8"))
    stub = object.__new__(VoiceONNX); stub.meta = meta
    res = {k: stub._resolve_voice(k) for k in ("bn-IN", "bn-BD", "bn-IN-female", "bn-IN-male", "bn-BD-female", "bn-BD-male")}
    cases.append(_case("locale_voice_aliases_bn_in_bn_bd", "bn_in_bn_bd_locales", "bn-IN / bn-BD voice aliases + v2 Pro sidecar",
                       "All bn-IN and bn-BD aliases resolve deterministically and fingerprint matches runtime",
                       f"locales={meta.get('locales')} resolved={res}",
                       "bn-IN" in meta.get("locales", []) and "bn-BD" in meta.get("locales", []) and meta.get("frontend_fingerprint") == voice_frontend_fingerprint(2) and res["bn-IN"] == "in_female" and res["bn-BD"] == "bd_female" and res["bn-IN-male"] == "in_male" and res["bn-BD-male"] == "bd_male"))
    return _summarize("conjuncts_and_phala", "Bengali Conjuncts, Phalas & Phonology v1/v2 Schema", "shobdo.Phonology / shobdo_voice.text / shobdo.VoiceONNX", cases, t0)


def run_nukta_nfc_nfd_invariance(repo_root: Path) -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    lm = CompactBigramLM.load(repo_root / "web" / "models" / "shobdo-ear-lm-v1.json")
    for cid, focus, nfd, nfc in (
        ("nukta_rra_phonology_v1_v2", "rra_nfd_vs_nfc", "ব\u09a1\u09bc বা\u09a1\u09bcি গা\u09a1\u09bcি", "ব\u09dc বা\u09dcি গা\u09dcি"),
        ("nukta_rha_phonology_v1_v2", "rha_nfd_vs_nfc", "দ\u09c3\u09a2\u09bc গা\u09a2\u09bc আষা\u09a2\u09bc", "দ\u09c3\u09dd গা\u09dd আষা\u09dd"),
        ("nukta_yya_phonology_v1_v2", "yya_nfd_vs_nfc", "সম\u09af\u09bc মা\u09af\u09bcা হ\u09af\u09bcেছে", "সম\u09df মা\u09dfা হ\u09dfেছে"),
        ("nukta_split_vowel_signs_o_ou", "split_o_ou_nukta", "ক\u09c7\u09beথা\u09af\u09bc ন\u09c7\u09d7কা গ\u09a1\u09bc\u09c7\u09be", "কোথা\u09df নৌকা গ\u09dcো"),
    ):
        p1a, p1b = phonemize(nfd, rules="v1", schema=1, normalize=True), phonemize(nfc, rules="v1", schema=1, normalize=True)
        p2a, p2b = phonemize(nfd, rules="v2", schema=2, normalize=True), phonemize(nfc, rules="v2", schema=2, normalize=True)
        cases.append(_case(cid, focus, f"{nfd!r} vs {nfc!r}", "Bit-identical Phonemized across v1/v2", f"v1={p1a==p1b} v2={p2a==p2b}", p1a == p1b and p2a == p2b and not p2a.unknown))

    mnfd = "ব\u09a1\u09bc গা\u09a1\u09bcি দ\u09c3\u09a2\u09bc হ\u09af\u09bcে সম\u09af\u09bc মতো বা\u09a1\u09bcি যা\u09af\u09bc।"
    mnfc = "ব\u09dc গা\u09dcি দ\u09c3\u09dd হ\u09dfে সম\u09df মতো বা\u09dcি যা\u09df।"
    pm1, pm2 = Phonology.phonemize(mnfd, rules="v2", schema=2, normalize=True), Phonology.phonemize(mnfc, rules="v2", schema=2, normalize=True)
    tm1, tm2 = Phonology.trace(mnfd, rules="v2", schema=2, normalize=True), Phonology.trace(mnfc, rules="v2", schema=2, normalize=True)
    cases.append(_case("nukta_mixed_sentence_phonology", "mixed_sentence_phonology", mnfc, "Bit-identical phonology and trace", f"ph={pm1==pm2} tr={tm1==tm2}", pm1 == pm2 and tm1 == tm2 and not pm1.unknown))

    sr = all(encode_source("বা\u09a1\u09bcি গা\u09a1\u09bcি", m, schema=2) == encode_source("বা\u09dcি গা\u09dcি", m, schema=2) for m in ("<bn>", "<fix>", "<mix>"))
    cases.append(_case("nukta_sense_ids_and_20d_features_rra", "sense_rra_invariance", "বাড+়ি vs বাড়ি", "Bit-identical Sense IDs and 20-dim features", f"ok={sr}", sr))
    sy = all(encode_source("দ\u09c3\u09a2\u09bc সম\u09af\u09bc হ\u09af\u09bc", m, schema=2) == encode_source("দ\u09c3\u09dd সম\u09df হ\u09df", m, schema=2) for m in ("<dialect>", "<norm>", "<punct>"))
    cases.append(_case("nukta_sense_ids_and_20d_features_rha_yya", "sense_rha_yya_invariance", "দৃঢ+় সময+়", "Bit-identical Sense IDs and 20-dim features", f"ok={sy}", sy))

    ec, eg = align_bangla_sequences(mnfd, mnfc, unit="char"), align_bangla_sequences(mnfd, mnfc, unit="grapheme")
    cases.append(_case("nukta_error_anatomy_zero_distance", "error_anatomy_zero_dist", "Mixed NFD vs NFC", "0 distance in char & grapheme", f"c={ec.distance} g={eg.distance}", ec.distance == 0 and ec.cer_pct == 0.0 and sum(ec.class_counts.values()) == 0 and eg.distance == 0 and eg.cer_pct == 0.0))

    nhyp = "বর গারি দৃধ হয়ে সমই মত বারি জাই।"
    a1, a2 = align_bangla_sequences(mnfd, nhyp, unit="char"), align_bangla_sequences(mnfc, nhyp, unit="char")
    cases.append(_case("nukta_error_anatomy_identical_mismatch_alignment", "error_anatomy_mismatch_parity", "NFD vs NFC against noisy hyp", "Bit-identical ops and counts", f"d={a1.distance}", a1.distance == a2.distance and a1.ops == a2.ops and a1.class_counts == a2.class_counts and a1.conjunct_ref_chars == a2.conjunct_ref_chars))

    n5 = [f(mnfd) for f in (normalize_text, normalize_bangla_text, sense_normalize_input, normalize_ocr_nfc, normalize_transcript_nfc)]
    cases.append(_case("nukta_all_normalizers_parity", "cross_module_nfc_consensus", "All 5 normalizers", "All output composed NFC with 0 U+09BC", f"uniq={len(set(n5))}", all(v == mnfc and "\u09bc" not in v for v in n5)))

    snfd, snfc = "বা\u09a1\u09bcি থেকে যা\u09af\u09bc", "বা\u09dcি থেকে যা\u09df"
    l1, l2 = lm.score(snfd), lm.score(snfc)
    res_l = rescore_ctc_beam_hypotheses([(snfd, -2.0), (snfc, -2.0)], lm, lm_weight=0.10, word_bonus=0.20)
    cases.append(_case("nukta_ear_lm_score_and_dedup_invariance", "ear_lm_nukta_dedup", f"{snfd!r} + {snfc!r}", "Identical LM score and merged dedup", f"sc={l1:.3f} n={len(res_l)}", l1 == l2 and math.isfinite(l1) and len(res_l) == 1 and res_l[0]["text"] == snfc and res_l[0]["acoustic_score"] > -2.0))

    dec = CalibratedRepairGuard(conf_threshold=0.60, max_edit_ratio=0.08).evaluate_rewrite(mnfd, mnfc, confidence=0.50)
    cases.append(_case("nukta_repair_guard_identity_invariance", "repair_guard_nukta_identity", "NFD -> NFC", "identity with edit_ratio=0.0", f"reason={dec.reason}", dec.accepted and dec.reason == "identity" and dec.edit_ratio == 0.0 and dec.text == mnfc))
    return _summarize("nukta_nfc_nfd_invariance", "Nukta NFC/NFD Invariance Across All 5 Frontends", "shobdo_voice / shobdo_norm / shobdo_sense / shobdo_ear / shobdo_read / shobdo_interp", cases, t0)


def run_schwa_deletion_and_vowel_harmony() -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    for cid, focus, w, exp, tag in (
        ("schwa_drop_kolom", "final_schwa_drop", "কলম", "k O l O m", "schwa_deletion_final"),
        ("schwa_keep_conjunct_rokto", "final_schwa_conjunct", "রক্ত", "r O k t o", "final_schwa_kept_conjunct"),
        ("schwa_keep_conjunct_shobdo", "final_schwa_conjunct", "শব্দ", "S O b d o", "final_schwa_kept_conjunct"),
        ("visarga_gemination_dukkho", "visarga_gemination", "দুঃখ", "d u k k h o", "visarga_gemination"),
    ):
        got = _ph_str(w); fired = [r["rule"] for x in trace_text(w, rules="v2", schema=1)["words"] for r in x["rules"]]
        cases.append(_case(cid, focus, w, f"/{exp}/ via {tag}", f"/{got}/ {fired}", got == exp and tag in fired))

    for cid, focus, w1, e1, w2, e2 in (
        ("harmony_oti_vs_osot", "vowel_harmony_o_vs_O", "অতি", "o t i", "অসৎ", "O S O t"),
        ("minimal_pair_chand_vs_chad", "nasal_vs_oral_chand", "চাঁদ", "c a~ d", "চাদ", "c a d"),
        ("minimal_pair_kanta_vs_kata", "nasal_vs_oral_kanta", "কাঁটা", "k a~ w a", "কাটা", "k a w a"),
        ("minimal_pair_bari_vs_bari_flap", "flap_vs_tap_bari", "বাড়ি", "b a R i", "বারি", "b a r i"),
    ):
        g1, g2 = _ph_str(w1), _ph_str(w2)
        cases.append(_case(cid, focus, f"{w1} vs {w2}", f"/{e1}/ != /{e2}/", f"/{g1}/ vs /{g2}/", g1 == e1 and g2 == e2 and g1 != g2))

    for cid, focus, mapping in (
        ("harmony_nodi_modhu_kobi", "high_vowel_harmony_set", (("নদী", "n o d i", "v2", 1), ("মধু", "m o d h u", "v2", 1), ("কবি", "k o b i", "v2", 1))),
        ("lexical_final_o_choto_boro", "lexical_final_o", (("ছোট", "c h o w o", "v2", 1), ("বড়", "b o R o", "v2", 1))),
        ("minimal_pair_pora_and_hans", "dual_minimal_pairs", (("পড়া", "p O R a", "v2", 1), ("পরা", "p O r a", "v2", 1), ("হাঁস", "h a~ S", "v2", 1), ("হাস", "h a S", "v2", 1))),
        ("minimal_pair_retroflex_vs_dental", "retroflex_vs_dental", (("টাকা", "w a k a", "v2", 1), ("তাকা", "t a k a", "v2", 1), ("ডাল", "q a l", "v2", 1), ("দাল", "d a l", "v2", 1))),
        ("ae_lowering_and_harmony_cancel", "ae_lowering_v1_vs_v2", (("দেখা", "d E k h a", "v2", 1), ("দেখি", "d e k h i", "v2", 1), ("দেখেছি", "d e k h e c h i", "v2", 1), ("দেখেছি", "d E k h e c h i", "v1", 1))),
        ("v2_regressive_verb_harmony", "regressive_verb_harmony", (("করছি", "k o r c h i", "v2", 1), ("করছি", "k O r c h i", "v1", 1), ("বলছি", "b o l c h i", "v2", 1), ("করেছি", "k o r e c h i", "v2", 1))),
        ("v2_loanword_cluster_and_coda_deasp", "loanword_and_deaspiration", (("ব্যাঙ্ক", "b E N k", "v2", 1), ("ব্যাঙ্ক", "b E N k o", "v1", 1), ("ব্যাঙ্কিং", "b E N k i N", "v2", 1), ("মুখ", "m u k", "v2", 1), ("আফশোস", "a f S o s", "v2", 2))),
    ):
        res = [(w, _ph_str(w, rules=r, schema=s), exp) for w, exp, r, s in mapping]
        cases.append(_case(cid, focus, ", ".join(x[0] for x in mapping), "Exact phonetic expectations", str([(x[0], x[1]) for x in res]), all(g == e for _, g, e in res)))

    cp, cw, cu = word_to_phonemes("ভারতসচিব", rules="v2", schema=1)
    ok_t = _ph_str("বিপরীত") == "b i p o r i t" and _ph_str("আশাহত") == "a S a h O t o" and _ph_str("সংসদীয়") == "S O N S o d i o" and not cu and " ".join(cp) == "b h a r o t S o c i b" and cw[2] == WEIGHT_HEAVY and cw[7] == WEIGHT_HEAVY
    cases.append(_case("v2_tatsama_and_compound_split", "tatsama_and_compound_stress", "বিপরীত, আশাহত, সংসদীয়, ভারতসচিব", "Tatsama prefixes + WEIGHT_HEAVY compound", f"/{' '.join(cp)}/", ok_t))
    return _summarize("schwa_deletion_and_vowel_harmony", "Schwa Deletion, Vowel Harmony & Minimal-Pair Contrasts", "shobdo_voice.text (Phonology v1 & v2)", cases, t0)


def run_south_asian_numbers_currency_dates() -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    def _chk(cid: str, focus: str, src: str, *, exact: str | None = None, has: tuple[str, ...] = ()):
        out = normalize_text(src); nfc = normalize_bangla_text(out); ph = phonemize(src, rules="v2", schema=2, normalize=True)
        ok = (exact is None or nfc == normalize_bangla_text(exact)) and all(normalize_bangla_text(t) in nfc for t in has) and _DIGIT_RE.search(out) is None and not ph.unknown and UNK not in ph.symbols
        cases.append(_case(cid, focus, src, f"Exact {exact!r}" if exact else f"Contains {has}", f"out={out!r}", ok))

    _chk("curr_taka_lakh_grouping", "taka_indian_grouping", "৳১,২৫,০০০", exact="এক লক্ষ পঁচিশ হাজার টাকা")
    t50 = normalize_text("৳50.75")
    cases.append(_case("curr_taka_paisa_ascii", "taka_decimal_paisa", "৳50.75", "Composed NFC, 0 nukta, idempotent", f"out={t50!r}",
                       t50 == "পঞ্চাশ টাকা পঁচাত্তর পয়সা" and "\u09bc" not in t50 and normalize_text(t50) == t50 and _DIGIT_RE.search(t50) is None and not phonemize("৳50.75", rules="v2", schema=2, normalize=True).unknown))
    _chk("curr_taka_postfix_and_bdt", "taka_postfix_bdt", "৳১,২৫,০০০.৫০ এবং ৫০০৳ ও 250 BDT", has=("এক লক্ষ পঁচিশ হাজার টাকা পঞ্চাশ পয়সা", "পাঁচশো টাকা", "দুইশো পঞ্চাশ টাকা"))
    _chk("curr_multi_currencies_and_crore", "multi_currency_crore", "৳৫০ কোটি, ₹৯৯,৯৯,৯৯৯, $12.50, €5", has=("পঞ্চাশ কোটি টাকা", "নিরানব্বই লক্ষ নিরানব্বই হাজার নয়শো নিরানব্বই রুপি", "বারো ডলার পঞ্চাশ সেন্ট", "পাঁচ ইউরো"))
    _chk("cardinal_lakh_crore_scales", "lakh_crore_cardinals", "১,০০,০০০ এবং ১,০০,০০,০০০ এবং ১,০০,০০,০০,০০০", exact="এক লক্ষ এবং এক কোটি এবং একশো কোটি")
    ia, ib, ic = normalize_text("2026-12-08"), normalize_text("২০২৬-১২-০৮"), normalize_text("০৮/১২/২০২৬")
    cases.append(_case("date_iso_2026_12_08", "iso_date_2026_12_08", "2026-12-08 / ২০২৬-১২-০৮ / ০৮/১২/২০২৬", "Identical date expansion", f"{ia!r}", ia == ib == ic == "আটই ডিসেম্বর দুই হাজার ছাব্বিশ" and "থেকে" not in ia and _DIGIT_RE.search(ia) is None))
    _chk("date_iso_1971_and_ddmmyyyy", "century_date_variants", "1971-12-16 ও ২৬/০৩/২০২৬ এবং ১৬ই ডিসেম্বর ১৯৭১", exact="ষোলোই ডিসেম্বর উনিশশো একাত্তর ও ছাব্বিশে মার্চ দুই হাজার ছাব্বিশ এবং ষোলোই ডিসেম্বর উনিশশো একাত্তর")
    bad_d = [normalize_text(v) for v in ("2026-13-08", "2026-12-32", "0999-12-08", "3000-12-08")]
    ra, rb = normalize_text("১০-১৫"), normalize_text("2020-2025")
    cases.append(_case("date_invalid_iso_and_ranges", "invalid_iso_vs_range", "invalid ISO + ranges", "Invalid dates omit month; ranges use থেকে", f"{ra!r}|{rb!r}", all("ডিসেম্বর" not in o for o in bad_d) and ra == "দশ থেকে পনেরো" and rb == "দুই হাজার বিশ থেকে দুই হাজার পঁচিশ"))
    _chk("time_bn_and_ascii_ampm", "time_formats", "৮:৩০, ৯:০০ AM, 14:05:30 PM", exact="আটটা ত্রিশ, নয়টা এ এম, চৌদ্দটা পাঁচ ত্রিশ সেকেন্ড পি এম")
    npct, ndec, ncur = normalize_text("-12.5%"), normalize_text("-42.5"), normalize_text("-৳50")
    ok_neg = normalize_text("45%") == "পঁয়তাল্লিশ শতাংশ" and normalize_text("৯৯.৫%") == "নিরানব্বই দশমিক পাঁচ শতাংশ" and normalize_text("৩/৪") == "তিন বাই চার" and normalize_text("-৪২") == "মাইনাস বিয়াল্লিশ" and npct == "মাইনাস বারো দশমিক পাঁচ শতাংশ" and ndec == "মাইনাস বিয়াল্লিশ দশমিক পাঁচ" and ncur == "মাইনাস পঞ্চাশ টাকা" and all(normalize_text(v) == v and "\u09bc" not in v and _DIGIT_RE.search(v) is None for v in (npct, ndec, ncur))
    cases.append(_case("percentages_fractions_and_negatives", "percent_fraction_negative", "percents/fractions/negatives", "No dangling signs/digits", f"{npct!r}|{ndec!r}|{ncur!r}", ok_neg))
    _chk("mixed_bn_ascii_digits", "mixed_script_digits", "৳1,25,000 এবং ৫০.২৫% ও ১২34৫৬", has=("এক লক্ষ পঁচিশ হাজার টাকা", "পঞ্চাশ দশমিক দুই পাঁচ শতাংশ", "এক লক্ষ তেইশ হাজার চারশো ছাপ্পান্ন"))
    _chk("phone_bd_and_intl", "phone_numbers", "+৮৮০১৭১২-৩৪৫৬৭৮ এবং 01712345678 ও +1-415-5551234", has=("প্লাস আট আট শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট", "শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট", "প্লাস এক চার এক পাঁচ পাঁচ পাঁচ পাঁচ এক দুই তিন চার"))
    _chk("units_temp_distance_mass_data", "measurement_units", "৯৮.৬°F, 37°C, 50 কি.মি., 2.5 kg, 256 GB, 100 মি.লি.", has=("আটানব্বই দশমিক ছয় ডিগ্রি ফারেনহাইট", "সাঁইত্রিশ ডিগ্রি সেলসিয়াস", "পঞ্চাশ কিলোমিটার", "দুই দশমিক পাঁচ কিলোগ্রাম", "দুইশো ছাপ্পান্ন গিগাবাইট", "একশো মিলিলিটার"))

    hsrc = "ড. মো. করিম, ডা. মোঃ রহিম, অধ্যা. সেন, ইঞ্জি. দাস, বি.দ্র. পৃ. ১২ খ্রি.পূ.।"
    hout, hph = normalize_text(hsrc), phonemize(hsrc, rules="v2", schema=2, normalize=True)
    cases.append(_case("honorifics_and_abbrevs", "honorifics_abbreviations", hsrc, "Honorifics expand + 1 trailing danda", f"danda={hph.symbols.count(DANDA)}", all(w in hout for w in ("ডক্টর", "মোহাম্মদ", "ডাক্তার", "অধ্যাপক", "ইঞ্জিনিয়ার", "বিশেষ দ্রষ্টব্য", "পৃষ্ঠা বারো", "খ্রিষ্টপূর্ব")) and hph.symbols.count(DANDA) == 1 and hph.symbols[-2] == DANDA and not hph.unknown))

    o2, o3 = normalize_text("২য়"), normalize_text("৩য়")
    cases.append(_case("ordinals_tatsama_and_tomo", "bengali_ordinals", "১ম, ২য়, ৩য়, ৪র্থ, ৬ষ্ঠ, ২৫তম", "Tatsama ordinals + idempotent NFC", f"2={o2!r} 3={o3!r}",
                       normalize_text("১ম") == "প্রথম" and o2 == "দ্বিতীয়" and o3 == "তৃতীয়" and normalize_text(o2) == o2 and normalize_text(o3) == o3 and normalize_text("৪র্থ") == "চতুর্থ" and normalize_text("৬ষ্ঠ") == "ষষ্ঠ" and normalize_text("২৫তম") == "পঁচিশতম" and "\u09bc" not in o2 and "\u09bc" not in o3))
    _chk("bilingual_alphanumeric_and_acronyms", "bilingual_acronyms", "BBC ও AI-এর COVID-19 meeting", has=("বি বি সি", "এ আই", "কোভিড", "উনিশ", "মিটিং"))
    return _summarize("south_asian_numbers_currency_dates", "South Asian Numbers, Taka Currency, Dates, Units & Honorifics", "shobdo_norm.rules / shobdo_norm.numbers / shobdo_norm.latin", cases, t0)


def run_ssml_adversarial_and_prosody() -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    s1 = parse_ssml('<prosody rate="1.15"><emphasis><lang xml:lang="bn-BD"><prosody pitch="+4st" rate="0.8">ভেতর</prosody></lang></emphasis>বাহির</prosody>')
    cases.append(_case("ssml_nested_multi_tags_restore", "nested_tag_restore", "nested prosody/emphasis/lang", "Outer frame restores rate=1.15, pitch=0", f"n={len(s1)}",
                       len(s1) == 2 and s1[0].text == "ভেতর" and s1[0].emphasis and s1[0].lang == "bn" and abs(s1[0].rate - 0.8) < 1e-6 and abs(s1[0].pitch_st - 4.0) < 1e-6 and s1[1].text == "বাহির" and not s1[1].emphasis and abs(s1[1].rate - 1.15) < 1e-6 and abs(s1[1].pitch_st) < 1e-6))

    s2 = parse_ssml("<prosody rate='1.1'>" * 10 + "<emphasis><lang xml:lang='bn-IN'>" * 5 + "গভীর" + "</lang></emphasis>" * 5 + "</prosody>" * 10 + "মূল")
    cases.append(_case("ssml_deep_nesting_20_levels", "deep_nesting_20", "20 nested frames", "Unwinds cleanly", f"n={len(s2)}",
                       len(s2) == 2 and s2[0].text == "গভীর" and abs(s2[0].rate - 1.1) < 1e-6 and s2[0].emphasis and s2[1].text == "মূল" and abs(s2[1].rate - 1.0) < 1e-6 and not s2[1].emphasis))

    xxe = "<!DOCTYPE x [<!ENTITY xxe SYSTEM 'file:///etc/passwd'>]>&lt;script&gt;&xxe;বাংলা&amp;নিরাপদ"
    j3 = " ".join(s.text for s in parse_ssml(xxe))
    cases.append(_case("ssml_xml_xxe_entity_injection", "xml_entity_injection", xxe, "Ignores XML DTD/XXE", j3[:120], "root:" not in j3 and "বাংলা" in j3 and "&lt;script&gt;" in j3))

    sr0, srn = parse_ssml('<prosody rate="0.0">শূন্য</prosody>'), parse_ssml('<prosody rate="-5.0">ঋণাত্মক</prosody>')
    cases.append(_case("ssml_rate_zero_and_negative_clamped", "rate_lower_bound", "0.0 / -5.0", f"Clamps to {RATE_MIN}", f"{sr0[0].rate}|{srn[0].rate}", sr0[0].rate == RATE_MIN and srn[0].rate == RATE_MIN))
    srh = parse_ssml('<prosody rate="999.0">অতিদ্রুত</prosody>')
    cases.append(_case("ssml_rate_999_clamped", "rate_upper_bound", "999.0", f"Clamps to {RATE_MAX}", str(srh[0].rate), srh[0].rate == RATE_MAX))

    bad_r = ('<prosody rate="NaN">বাংলা</prosody>', '<prosody rate="nan">বাংলা</prosody>', '<prosody rate="Inf">বাংলা</prosody>', '<prosody rate="-Inf">বাংলা</prosody>', '<prosody rate="Infinity">বাংলা</prosody>', '<prosody rate="-Infinity">বাংলা</prosody>', '<prosody rate="1e309">বাংলা</prosody>', '<prosody rate="">বাংলা</prosody>', '<prosody rate="99x">বাংলা</prosody>')
    ok_r = all(_raises_val(parse_ssml, v) for v in bad_r)
    cases.append(_case("ssml_rate_nonfinite_rejected", "rate_nonfinite_fail_closed", f"{len(bad_r)} vectors", "All raise ValueError", str(ok_r), ok_r))

    phi, plo, pn0 = parse_ssml('<prosody pitch="+99st">উঁচু</prosody>')[0].pitch_st, parse_ssml('<prosody pitch="-99st">নিচু</prosody>')[0].pitch_st, parse_ssml('<prosody pitch="-0st">শূন্য</prosody>')[0].pitch_st
    bad_p = ('<prosody pitch="NaNst">ক</prosody>', '<prosody pitch="Infst">ক</prosody>', '<prosody pitch="-Infinityst">ক</prosody>', '<prosody pitch="st">ক</prosody>')
    ok_p = phi == PITCH_ST_MAX and plo == PITCH_ST_MIN and pn0 == 0.0 and not (math.copysign(1.0, pn0) < 0) and all(_raises_val(parse_ssml, v) for v in bad_p)
    cases.append(_case("ssml_pitch_extreme_and_nonfinite", "pitch_bounds_and_nonfinite", "+99st/-99st/-0st + 4 bad", "Clamps pitch and rejects non-finite", f"{phi}|{plo}|{pn0}", ok_p))

    bhi, bsec, bneg, bdef = parse_ssml('<break time="999999ms"/>ক')[0].break_ms, parse_ssml('<break time="30s"/>ক')[0].break_ms, parse_ssml('<break time="-500ms"/>ক')[0].break_ms, parse_ssml("<break/>ক")[0].break_ms
    cases.append(_case("ssml_break_overflow_999999ms", "break_ms_bounds", "999999ms/30s/-500ms/def", f"Clamps [{BREAK_MS_MIN}, {BREAK_MS_MAX}]", f"{bhi}|{bsec}|{bneg}|{bdef}", bhi == BREAK_MS_MAX and bsec == BREAK_MS_MAX and bneg == BREAK_MS_MIN and bdef == 250))

    bad_b = ('<break time="NaNms"/>ক', '<break time="Infms"/>ক', '<break time="-Infs"/>ক', '<break time="Infinityms"/>ক', '<break time="1e308s"/>ক', '<break time="abc"/>ক', '<break time=""/>ক')
    ok_b = all(_raises_val(parse_ssml, v) for v in bad_b)
    cases.append(_case("ssml_break_nonfinite_rejected", "break_nonfinite_fail_closed", f"{len(bad_b)} vectors", "All raise ValueError", str(ok_b), ok_b))

    s10 = parse_ssml('<prosody rate="1.3"><emphasis>অসমাপ্ত বাংলা বাক্য')
    cases.append(_case("ssml_malformed_unclosed_tags", "unclosed_tags", "unclosed tags", "Applies open attributes", str(len(s10)), len(s10) == 1 and s10[0].text == "অসমাপ্ত বাংলা বাক্য" and abs(s10[0].rate - 1.3) < 1e-6 and s10[0].emphasis))
    s11 = parse_ssml("</prosody></emphasis></lang></phoneme>নিরাপদ পাঠ্য")
    cases.append(_case("ssml_unmatched_closing_underflow", "stack_underflow_guard", "closing tags only", "Root protected", str(len(s11)), len(s11) == 1 and s11[0].text == "নিরাপদ পাঠ্য" and abs(s11[0].rate - 1.0) < 1e-6 and s11[0].lang == "bn" and not s11[0].emphasis))
    s12 = parse_ssml('<prosody rate="1.8"/>   <break time="120ms"/>   বাংলা')
    cases.append(_case("ssml_self_closing_and_empty_whitespace", "self_closing_isolation", "self-closing prosody + break", "Self-closing does not push", str(len(s12)), len(s12) == 2 and s12[0].break_ms == 120 and abs(s12[0].rate - 1.0) < 1e-6 and s12[1].text == "বাংলা" and abs(s12[1].rate - 1.0) < 1e-6))

    scs = parse_ssml('<prosody rate="0.9" pitch="-2st">আজকে <lang xml:lang="en-US">office meeting</lang> আছে ঢাকা শহরে।</prosody>')
    cs_ok = len(scs) == 3 and [s.lang for s in scs] == ["bn", "en", "bn"] and all(abs(s.rate - 0.9) < 1e-6 and abs(s.pitch_st + 2.0) < 1e-6 and (not s.text or not phonemize(s.text, rules="v2", schema=2, normalize=True).unknown) for s in scs)
    cases.append(_case("ssml_codeswitch_bn_en_inside_prosody", "codeswitch_prosody", "bn->en->bn prosody", "Preserves lang switches & 0 unk", str([s.lang for s in scs]), cs_ok))
    sph = parse_ssml('<phoneme ph="b a R i">বাড়ি</phoneme>'); rj = json.dumps([s.to_dict() for s in sph], ensure_ascii=False, allow_nan=False)
    cases.append(_case("ssml_phoneme_override_and_serialization", "phoneme_tag_json", "<phoneme ph='b a R i'>", "Strict JSON & tuple", rj, len(sph) == 1 and sph[0].phonemes == ("b", "a", "R", "i") and '"phonemes": ["b", "a", "R", "i"]' in rj))
    return _summarize("ssml_adversarial_and_prosody", "SSML-Lite Adversarial Injection, Bounds & Code-Switch Prosody", "shobdo_voice.ssml", cases, t0)


def run_repair_guard_hallucination_traps() -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    gc, ga, go = CalibratedRepairGuard(conf_threshold=0.60, max_edit_ratio=0.08), CalibratedRepairGuard.for_asr(), CalibratedRepairGuard.for_ocr()
    calls = 0
    def _boom(_t: str) -> str: nonlocal calls; calls += 1; return "হ্যালো ওয়ার্ল্ড"
    dat, dhi = gc.repair("আমি আজ সকালে বাড়ি যাব", _boom, confidence=0.60), gc.repair("আমি আজ সকালে বাড়ি যাব", _boom, confidence=0.92)
    cases.append(_case("guard_bypass_at_060_boundary", "confidence_bypass_060", "conf=0.60, 0.92", "Bypassed at 0 calls", f"calls={calls}", calls == 0 and dat.bypassed and dat.reason == "high_confidence_bypass" and dhi.bypassed and dhi.reason == "high_confidence_bypass"))

    dk, dh = gc.repair("\u09bfবাংলাদেশ আজ অনেক এগিয়ে", lambda _: "বাংলাদেশ আজ অনেক এগিয়ে", confidence=0.99), go.repair("বাংলা\u09cd\u09cdদেশ আজ সুন্দর", lambda _: "বাংলাদেশ আজ সুন্দর", confidence=0.99)
    cases.append(_case("guard_malformed_nfc_overrides_bypass", "malformed_nfc_override", "bad NFC at conf=0.99", "Forces repair & accepts NFC", f"{dk.accepted}|{dh.accepted}", not dk.bypassed and dk.accepted and not dh.bypassed and dh.accepted))

    raw_er, fix_er = "আমি আজ সকালে বারি যাব", "আমি আজ সকালে বাড়ি যাব।"
    ds, dr = gc.repair(raw_er, lambda _: fix_er, confidence=0.55), ga.repair(raw_er, lambda _: fix_er, confidence=0.55)
    cases.append(_case("guard_edit_ratio_overflow_008", "edit_ratio_overflow", f"{raw_er} -> {fix_er}", "Calibrated rejects; ASR accepts", f"{ds.reason}|{dr.accepted}", not ds.accepted and ds.reason == "edit_ratio_exceeded" and ds.text == raw_er and ds.edit_ratio > 0.08 and dr.accepted and dr.text == fix_er))

    dok = gc.repair("আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে", lambda _: "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে", confidence=0.55)
    cases.append(_case("guard_valid_micro_edit_accepted_008", "valid_micro_edit", "1-char micro edit", "Accepted under tau=0.60, rho=0.08", f"ok={dok.accepted} r={dok.edit_ratio}", dok.accepted and dok.reason == "accepted" and dok.edit_ratio <= 0.08))

    wloops = (("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি যাব যাব যাব"), ("আমি আজ বাড়ি যাব", "আমি আজ বাড়ি যাব বাড়ি যাব বাড়ি যাব"),
              ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে আমি আজ সকালে বাড়ি যাব"), ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি আমি আজ সকালে বাড়ি যাব"), ("আমি আজ বাড়ি যাব", "বাড়ি যাব আমি বাড়ি যাব আজ বাড়ি যাব"))
    wres = [ga.evaluate_rewrite(r, c, confidence=0.50) for r, c in wloops]
    cases.append(_case("guard_repetition_word_1_2_3_4gram_loops", "word_ngram_loops", "5 word loops", "All degenerate_repetition", str([d.reason for d in wres]), all((not d.accepted) and d.reason == "degenerate_repetition" and d.text == r for (r, _), d in zip(wloops, wres))))

    cloops = (("আমি আজ বাংলা শিখি", "আমি আজ বাংলাবাংলাবাংলা শিখি"), ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে আআআআ বাড়ি যাব"),
              ("সম্মানসূচক ডিগ্রি প্রদান", "সম্মানসুূূক ডিগ্রি প্রদান"), ("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে ব\u09cd\u09cdাড়ি যাব"))
    cres = [ga.evaluate_rewrite(r, c, confidence=0.50) for r, c in cloops]
    cases.append(_case("guard_repetition_subword_and_mark_loops", "char_subword_mark_loops", "4 subword/mark loops", "All degenerate_repetition", str([d.reason for d in cres]), all((not d.accepted) and d.reason == "degenerate_repetition" and d.text == r for (r, _), d in zip(cloops, cres))))

    dred = gc.repair("ধীরে ধীরে হেঁটে বাংলাদেশ যাবো", lambda _: "ধীরে ধীরে হেঁটে বাংলাদেশ যাব", confidence=0.55)
    cases.append(_case("guard_natural_bangla_reduplication_allowed", "reduplication_not_blocked", "ধীরে ধীরে", "Allowed", f"{dred.accepted}|{dred.reason}", dred.accepted and dred.reason == "accepted"))

    d1, d2, d3 = gc.repair("   ", lambda _: "বাংলাদেশ", confidence=0.40), gc.repair("আমি বাড়ি যাব", lambda _: "", confidence=0.40), gc.repair("আমি বাড়ি যাব", lambda _: "   \t ", confidence=0.40)
    cases.append(_case("guard_empty_and_whitespace_collapse", "empty_collapse_guard", "empty input/rewrite", "Blocks empty rewrites", f"{d1.reason}|{d2.reason}|{d3.reason}", d1.reason == "empty_input" and d1.bypassed and d2.reason == "empty_rewrite" and not d2.accepted and d2.text == "আমি বাড়ি যাব" and d3.reason == "empty_rewrite" and not d3.accepted))

    dtr, dex = ga.repair("আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব", lambda _: "আমি আজ ঢাকা যাব", confidence=0.50), ga.repair("আমি ঢাকা যাব", lambda _: "আমি আজ সকালে ট্রেনে করে ঢাকা শহরে যাব", confidence=0.50)
    cases.append(_case("guard_truncation_and_expansion_bounds", "length_ratio_bounds", "len_ratio <0.75 / >1.30", "Rejected length_ratio_out_of_bounds", f"{dtr.reason}|{dex.reason}", not dtr.accepted and dtr.reason == "length_ratio_out_of_bounds" and not dex.accepted and dex.reason == "length_ratio_out_of_bounds"))

    rlong = "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব"
    clong = "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব"
    dl1, dl2, dln, dty = gc.repair("আমার office এ আজকে meeting আছে", lambda _: "আমার এ আজকে meeting আছে", confidence=0.50), gc.repair("আমার office এ কাজ", lambda _: "আমার অফিস এ কাজ", confidence=0.50), gc.repair(rlong, lambda _: clong, confidence=0.50), ga.repair("আজকের deeliveery-এর সময় সকাল দশটা", lambda _: "আজকের delivery-এর সময় সকাল দশটা", confidence=0.55)
    cases.append(_case("guard_latin_token_deletion_trap", "latin_token_deletion", "Latin deletion/overwrite + typo", "Blocks deletions; accepts typo fix", f"{dln.reason}|{dty.accepted}", not dl1.accepted and not dl2.accepted and not dln.accepted and dln.reason == "latin_token_deleted" and dty.accepted))

    rbn = "আমি আজ সকালে বাড়ি যাব"
    sres = [ga.evaluate_rewrite(rbn, c, confidence=0.50) for c in ("আমি আজ সকালে বাড়ি যাব ok", "আমি আজ সকালে مرحبا যাব", "আমি আজ সকালে नमस्ते যাব", "<fix> আমি আজ সকালে বাড়ি যাব", "[Barishal] আমি আজ সকালে বাড়ি যাব", "12345678901234567890")]
    cases.append(_case("guard_spurious_script_and_tag_leak", "spurious_script_switch", "6 script/tag leaks", "All spurious_script_switch", str([d.reason for d in sres]), all((not d.accepted) and d.reason == "spurious_script_switch" and d.text == rbn for d in sres)))

    dcm = gc.repair("আমার office এ আজকে জরুরি meeting আচে", lambda _: "আমার office এ আজকে জরুরি meeting আছে", confidence=0.55)
    cases.append(_case("guard_codemixed_valid_fix_accepted", "codemixed_valid_repair", "code-mix fix", "Accepted with Latin preserved", f"{dcm.accepted}|{dcm.reason}", dcm.accepted and dcm.text == "আমার office এ আজকে জরুরি meeting আছে"))

    dbn = ga.evaluate_rewrite("আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে \u09bfবাড়ি যাব", confidence=0.50)
    cases.append(_case("guard_rewrite_introducing_bad_nfc_rejected", "invalid_nfc_rewrite", "leading i-kar rewrite", "Rejected invalid_bengali_nfc", dbn.reason, not dbn.accepted and dbn.reason == "invalid_bengali_nfc"))

    bcfg = ({"conf_threshold": -0.1}, {"conf_threshold": 1.2}, {"max_edit_ratio": -0.01}, {"min_length_ratio": 0.0}, {"min_length_ratio": 1.5, "max_length_ratio": 1.2}, {"max_ngram_repeats": 1})
    rcfg = sum(_raises_val(CalibratedRepairGuard, **kw) for kw in bcfg)
    cases.append(_case("guard_invalid_config_fail_closed", "config_validation", f"{len(bcfg)} bad configs", "Raise ValueError", f"{rcfg}/{len(bcfg)}", rcfg == len(bcfg)))

    rchk = (("ami bangla gan gai", False, "<bn>"), ("আজকে office এ meeting আছে", False, "<mix>"), ("আমি বাংলায় গান গাই", False, "<fix>"), ("আমি বাংলায় গান গাই", True, "<dialect>"), ("12345 ।?!", False, "<fix>"), ("", False, "<fix>"))
    rgot = [route_to_sense_mode(t, dialect_hint=d) for t, d, _ in rchk]
    cases.append(_case("route_to_sense_mode_boundaries", "sense_mode_routing", "6 routing vectors", "Exact Sense mode tags", str(rgot), rgot == [e for _, _, e in rchk]))
    return _summarize("repair_guard_hallucination_traps", "CalibratedRepairGuard Hallucination Traps & Mode Routing", "shobdo.pipeline / shobdo_ear.route_to_sense_mode", cases, t0)


def run_ear_bigram_lm_and_oov_rescoring(repo_root: Path) -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    lmp = repo_root / "web" / "models" / "shobdo-ear-lm-v1.json"; sz = lmp.stat().st_size; lm = CompactBigramLM.load(lmp)
    cases.append(_case("lm_shipped_artifact_integrity", "lm_artifact_size_vocab", str(lmp.relative_to(repo_root)), f"<{DEFAULT_MAX_LM_BYTES} B", f"bytes={sz} v={lm.vocab_size}", sz < DEFAULT_MAX_LM_BYTES and lm.vocab_size > 5000 and lm.bigram_count > 2000 and math.isfinite(lm.unk_logp) and lm.unk_logp < 0.0))

    obn, olat = "অপরিচিতশব্দ৯৯৯ কল্পনাপ্রসূতজটিলশব্দ", "xyzzyplugh qwxzvbn"
    s1, s2, s3, s4 = lm.score(obn, include_eos=True), lm.score(obn, include_eos=False), lm.score(olat, include_eos=True), lm.score(olat, include_eos=False)
    cases.append(_case("lm_pure_oov_finite_negative", "pure_oov_scores", "OOV bn/lat", "Finite negative, eos < no_eos", f"{s1:.2f}|{s3:.2f}", all(math.isfinite(v) and v < 0.0 for v in (s1, s2, s3, s4)) and s1 < s2 and s3 < s4))

    emps = [(lm.score(s, include_eos=True), lm.score(s, include_eos=False), tokenize_lm_text(s)) for s in ("", "   \t\n  ")]
    cases.append(_case("lm_empty_and_whitespace_zero", "empty_string_score", "empty/ws", "0.0 and []", str(emps), all(e == 0.0 and n == 0.0 and not t for e, n, t in emps)))

    ps = "। , ? ! - ॥ ... 🔥🎵🇧🇩"
    cases.append(_case("lm_punctuation_and_emoji_only_zero", "punctuation_only_score", ps, "0.0 and []", str(lm.score(ps)), not tokenize_lm_text(ps) and lm.score(ps) == 0.0))

    b1, b2, b3 = "Office এ Meeting আছে", "office এ meeting আছে", "OFFICE এ MEETING আছে"
    cases.append(_case("lm_banglish_and_case_invariance", "banglish_case_invariance", "Case-mixed Banglish", "Bit-identical scores", f"{lm.score(b1):.3f}", tokenize_lm_text(b1) == tokenize_lm_text(b2) == tokenize_lm_text(b3) and lm.score(b1) == lm.score(b2) == lm.score(b3) < 0.0))

    nt1, nt2 = "বা\u09a1\u09bcি থেকে যা\u09af\u09bc", "বা\u09dcি থেকে যা\u09df"
    cases.append(_case("lm_nukta_nfd_nfc_score_invariance", "nukta_lm_invariance", "NFD vs NFC", "Identical LM score", f"{lm.score(nt1):.3f}", tokenize_lm_text(nt1) == tokenize_lm_text(nt2) and lm.score(nt1) == lm.score(nt2) and math.isfinite(lm.score(nt1))))

    pros = "constructor toString valueOf hasOwnProperty __proto__"
    pwps = [lm.word_log_prob(w, None) for w in pros.lower().split()]
    cases.append(_case("lm_prototype_key_safety", "proto_key_lookup_safety", pros, "Finite negative lookups", str(pwps[:2]), math.isfinite(lm.score(pros)) and lm.score(pros) < 0.0 and all(math.isfinite(v) and v < 0.0 for v in pwps)))

    sg, sc, so = lm.score("এই কাজ করা হয়েছে"), lm.score("এই কাজ কড়া হইছে"), lm.score("জবকট মপঘচ তধনফ শষসয")
    cases.append(_case("lm_real_bengali_beats_corrupted_oov", "fluent_vs_corrupted_ranking", "fluent vs corrupted vs OOV", "fluent > corrupt & oov", f"{sg:.2f}>{sc:.2f},{so:.2f}", sg > sc and sg > so))

    rnk = rescore_ctc_beam_hypotheses([("এই কাজ কড়া হইছে", -2.10), ("এই কাজ করা হয়েছে", -2.25), ("এই কাজ কোরা হইছে", -2.50)], lm, lm_weight=0.10, word_bonus=0.20)
    cases.append(_case("lm_rescore_rescues_fluent_hypothesis", "shallow_fusion_rescue", "3-best beam", "Elevates fluent hyp to rank 1", str(rnk[0]["text"]), len(rnk) == 3 and rnk[0]["text"] == normalize_transcript_nfc("এই কাজ করা হয়েছে") and all(math.isfinite(r["score"]) and math.isfinite(r["lm_score"]) for r in rnk)))

    rdup = rescore_ctc_beam_hypotheses([("বা\u09a1\u09bcি  থেকে  যা\u09af\u09bc", -1.80), ("বাড়ি থেকে যায়", -1.80), ("  বা\u09a1\u09bcি থেকে যা\u09af\u09bc  ", -3.10), ("বাড়ি থেকে যাবে", -1.40)], lm, lm_weight=0.10, word_bonus=0.20)
    mr = next((r for r in rdup if r["text"] == normalize_transcript_nfc("বাড়ি থেকে যায়")), None)
    cases.append(_case("lm_rescore_dedup_nfd_nfc_logadd", "rescore_dedup_merge", "3 duplicates + 1", "Collapses via log-add", f"n={len(rdup)}", len(rdup) == 2 and mr is not None and mr["acoustic_score"] > -1.20))

    tac = rescore_ctc_beam_hypotheses([("এক দুই", -1.50), ("এক", -1.00)], lm, lm_weight=0.0, word_bonus=0.50)
    tlx = rescore_ctc_beam_hypotheses([("কমল", -1.25), ("অমল", -1.25), ("alpha", -1.25)], None, lm_weight=0.10, word_bonus=0.20)
    ninf = rescore_ctc_beam_hypotheses([("হতে পারে", -math.inf), ("হতে পারে", -2.30), ("অসম্ভব", -math.inf)], lm, lm_weight=0.10, word_bonus=0.20)
    cases.append(_case("lm_rescore_deterministic_tiebreak_and_neginf", "deterministic_tiebreak", "ties + -inf + []", "Deterministic tie-break", str([r["text"] for r in tlx]), [r["text"] for r in tac] == ["এক", "এক দুই"] and [r["text"] for r in tlx] == ["alpha", "অমল", "কমল"] and ninf[0]["text"] == "হতে পারে" and math.isfinite(ninf[0]["score"]) and rescore_ctc_beam_hypotheses([], lm) == []))

    mini = CompactBigramLM.from_texts(["আমি বাংলায় গান গাই", "আমি বাংলায় কথা বলি", "আজকে office এ meeting আছে"])
    rb = mini.to_json_bytes(); rel = CompactBigramLM.from_dict(json.loads(rb.decode("utf-8"))); ps2 = "আমি বাংলায় গান গাই"
    cases.append(_case("lm_fit_and_json_roundtrip", "lm_fit_roundtrip", "3-sent mini fit", "Bit-identical JSON roundtrip", f"bytes={len(rb)}", rel.vocab_size == mini.vocab_size and rel.bigram_count == mini.bigram_count and rel.score(ps2) == mini.score(ps2) and len(rb) < DEFAULT_MAX_LM_BYTES))
    return _summarize("ear_bigram_lm_and_oov_rescoring", "Ear Shipped Bigram LM & OOV CTC Rescoring", "shobdo_ear.lm_rescore / web/models/shobdo-ear-lm-v1.json", cases, t0, extra={"shipped_lm_bytes": sz, "vocab_size": lm.vocab_size, "bigram_count": lm.bigram_count})


def run_sense_articulatory_frontend_10modes(repo_root: Path) -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    smeta = json.loads((repo_root / "web" / "models" / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
    exp10 = ("<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>")
    ok1 = VOCAB_SIZE == 187 and VOCAB_SIZE_V2 == 197 and FEATURE_DIM == 20 and MODES_V2 == exp10 and (smeta.get("frontend") or {}).get("fingerprint") == sense_frontend_meta(2)["fingerprint"]
    cases.append(_case("sense_vocab_and_10_modes_registry", "sense_v2_registry", "197 vocab, 20D, 10 modes", "Registry + fingerprint lock", str(ok1), ok1))

    ms = {"<bn>": "ami banglay gan gai", "<mix>": "aaj office e জরুরি meeting ache", "<dialect>": "মুই আইজ বাজারে যামু", "<fix>": "আমি আজ বারি যাব", "<roman>": "আমি বাংলায় গান গাই", "<norm>": "৳১,২৫,০০০ ও ২০২৬-১২-০৮", "<g2p>": "স্বাস্থ্য ও বিজ্ঞান", "<en>": "আমি প্রতিদিন বই পড়ি", "<register>": "তুই কবে আসবি", "<punct>": "আমি বাংলায় গান গাই তুমি কি শুনবে"}
    def _valid_ids_feats(ids, feats, first_id):
        return ids[0] == first_id and ids[-1] == CHAR_TO_ID_V2[SENSE_EOS] and len(ids) == len(feats) and all(0 <= i < VOCAB_SIZE_V2 for i in ids) and all(len(f) == FEATURE_DIM and all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in f) for f in feats)
    mok = all(_valid_ids_feats(*encode_source(t, m, max_len=256, schema=2), CHAR_TO_ID_V2[m]) for m, t in ms.items())
    cases.append(_case("sense_all_10_modes_encode_valid", "all_10_control_modes", "10 Sense modes", "Valid IDs & finite 20-dim features", str(mok), mok))

    ia, _ = encode_source("আমি বাংলা", "<punct>", schema=None)
    bm, bo = _raises_val(encode_source, "বাংলা", "<invalid_mode>"), _raises_val(encode_source, "বাংলা", "<bn>", on_overflow="ignore")
    cases.append(_case("sense_auto_schema_and_fail_closed", "schema_autodetect_validation", "auto-schema + bad args", "Raises ValueError fail-closed", f"{ia[0]}|{bm}|{bo}", ia[0] == CHAR_TO_ID_V2["<punct>"] and bm and bo))

    for reg, txt in (("Barishal", "মুই আইজ সকালে বাজারে যামু, মাছ কিনমু।"), ("Chittagong", "আঁই আঁজি বিয়ানে হাটত যাইয়ুম, ইলিশ কিনুম।"),
                     ("Mymensingh", "আমি আইজকা সাকালে বাজারো যাইতাম, সবজি আনতাম।"), ("Noakhali", "আঁই আইজ্জা সকালে বাজারত যাইয়ুম, চাল কিনুম।"), ("Sylhet", "আমি আইজ বিয়ানে বাজারো যাইমু, চা পাতা আনমু।")):
        ids, feats = encode_source(txt, "<dialect>", max_len=256, schema=2)
        bn_c = sum(1 for f in feats if f[0] == 1.0)
        cases.append(_case(f"sense_dialect_{reg.lower()}", f"dialect_{reg.lower()}", f"[{reg}] {txt}", ">=15 BN chars & valid 20D feats", f"len={len(ids)} bn={bn_c}", _valid_ids_feats(ids, feats, CHAR_TO_ID_V2["<dialect>"]) and bn_c >= 15))

    ema = RegionEMA(decay=0.65); ema.update([0.1, 2.4, 0.2, 0.3, 0.1]); ema.update([0.2, 2.1, 0.4, 0.1, 0.2])
    spair = stitch_overlap_words("আমি আজ সকালে ঢাকা থেকে", "ঢাকা থেকে চট্টগ্রাম যাব")
    sres = stream_chunks(" ".join(["আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম বাজারে যাবো এবং বন্ধুদের সাথে দেখা করবো"] * 6), "<dialect>", lambda ch, _: (f"[Chittagong] {ch}", [0.1, 3.0, 0.1, 0.1, 0.1]), chunk_chars=90, overlap_chars=24, max_len=128)
    cases.append(_case("sense_dialect_region_ema_and_streaming", "region_ema_and_stitch", "5 REGIONS + RegionEMA", "Chittagong lock + stitch", f"{ema.top_region()}|{len(sres.chunks)}",
                       REGIONS == ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet") and ema.top_region() == "Chittagong" and spair == "আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব" and sres.region == "Chittagong" and sres.text.startswith("[Chittagong] ") and len(sres.chunks) >= 3))

    ok10 = all(len((ie := encode_source("অ" * (ml - 2), "<bn>", max_len=ml, on_overflow="raise", schema=2))[0]) == ml and len(ie[1]) == ml and ie[0][-1] == CHAR_TO_ID_V2[SENSE_EOS] for ml in (16, 64, 256, 384))
    cases.append(_case("sense_max_len_exact_boundary", "max_len_exact_boundary", "max_len - 2", "Exact length on_overflow=raise", str(ok10), ok10))

    overs = "বাংলা " * 80; it, ft = encode_source(overs, "<fix>", max_len=64, on_overflow="truncate", schema=2)
    cases.append(_case("sense_max_len_overflow_truncate_vs_raise", "max_len_overflow", "480 chars at max_len=64", "Truncates to 64; raise ValueError", str(len(it)), len(it) == 64 and len(ft) == 64 and it[-1] == CHAR_TO_ID_V2[SENSE_EOS] and _raises_val(encode_source, overs, "<fix>", max_len=64, on_overflow="raise", schema=2)))

    wins = encode_source_chunks(("আমি ঢাকা থেকে office meeting এর জন্য চট্টগ্রাম যাচ্ছি। " * 25).strip(), "<mix>", max_len=128, overlap=24)
    stw = encode_source_chunks("ক" * 200, "<fix>", max_len=64, overlap=16)
    cases.append(_case("sense_encode_source_chunks_unbounded", "unbounded_chunking", "long doc + 200-char token", "Bounded windows & progress", f"w={len(wins)}", len(wins) >= 5 and all(len(wi) <= 128 and len(wi) == len(wf) for wi, wf, _ in wins) and len(stw) == 1 and len(stw[0][0]) == 64))

    _, fs = encode_source("A ক\u09cd\u09be ৯ .", "<mix>", schema=2)
    ok13 = fs[1][1] == fs[1][2] == fs[1][6] == fs[1][7] == fs[1][8] == 1.0 and fs[2][4] == 1.0 and fs[3][0] == fs[3][6] == fs[3][10] == fs[3][13] == 1.0 and fs[4][0] == fs[4][11] == 1.0 and fs[5][0] == fs[5][7] == fs[5][8] == fs[5][9] == 1.0 and fs[7][0] == fs[7][3] == fs[7][6] == fs[7][7] == 1.0 and fs[9][5] == fs[9][6] == fs[9][7] == 1.0
    cases.append(_case("sense_20d_articulatory_feature_semantics", "articulatory_bit_semantics", "A ক্া ৯ .", "Exact bit positions", str(ok13), ok13))

    ie, fe = encode_source("অআইঈকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ৎংঃঁ০১২৩৪৫৬৭৮৯৳…AZaz09!?,।॥\u200c\u200d🔥\u202e\x00", "<norm>", max_len=256, schema=2)
    ab = all(len(f) == FEATURE_DIM and all(math.isfinite(v) and v in (0.0, 1.0) for v in f) for f in fe)
    cases.append(_case("sense_20d_bounds_zero_nan_extreme_chars", "feature_bounds_zero_nan", "extreme chars", "Binary 20D, 0 NaN", str(ab), ab and all(0 <= i < VOCAB_SIZE_V2 for i in ie)))

    pcs = ["<pad>", "</s>", "<unk>", "\u2581office", "office", "\u2581meet", "ing", "\u2581বাংলা", "a"]
    bmix, bbn = mix_latin_bias_ids("আজকে office এ meeting আছে", pcs), mix_latin_bias_ids("আমি বাংলায় গান গাই", pcs)
    cases.append(_case("sense_mix_latin_bias_ids_anchoring", "latin_bias_anchoring", "code-mix vs pure BN", "[3,4,5,6] vs []", str(bmix), bmix == [3, 4, 5, 6] and not bbn))
    return _summarize("sense_articulatory_frontend_10modes", "Sense 197-Char + 20-Dim Articulatory Frontend (10 Modes & 5 Dialects)", "shobdo_sense.frontend / shobdo_sense.streaming", cases, t0)


def run_unicode_control_zwj_adversarial(repo_root: Path) -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    lm = CompactBigramLM.load(repo_root / "web" / "models" / "shobdo-ear-lm-v1.json")
    zf = "বাংলা" + ("\u200c" * 40) + ("\u200d" * 40) + "দেশ"; zn, zp = normalize_text(zf), phonemize(zf, rules="v2", schema=2, normalize=True)
    cases.append(_case("zwj_zwnj_flood_stripped_in_norm", "zwnj_zwj_flood", "40*ZWNJ+40*ZWJ", "Stripped -> বাংলাদেশ", zn, zn == "বাংলাদেশ" and "\u200c" not in zn and "\u200d" not in zn and not zp.unknown))

    ry = "র\u200d\u09cdযাব ও র\u200d\u09cdযাংক"; ryn, ryp, rys = normalize_text(ry), phonemize(ry, rules="v2", schema=2, normalize=True), segment_bangla_graphemes("র\u200d\u09cdযাব")
    cases.append(_case("zwj_canonical_ya_phala_preserved", "canonical_ry_zwj", repr(ry), "Preserves র+ZWJ+্+য", str(rys), ryn == ry and "r" in ryp.symbols and "y" in ryp.symbols and not ryp.unknown and rys == ["র\u200d্যা", "ব"] and "\u09cd" not in rys and "".join(rys) == normalize_bangla_text("র\u200d\u09cdযাব")))

    kts = "হঠাৎ উৎকণ্ঠা চিৎকার শরৎ বিদ্যুৎ"; ktph = phonemize(kts, rules="v2", schema=2, normalize=True)
    ktr = [r["rule"] for w in trace_text(kts, rules="v2", schema=2, normalize=True)["words"] for r in w["rules"]]
    _, ktf = encode_source("হঠাৎ", "<fix>", schema=2); ktea = align_bangla_sequences("চিৎকার", "চিতকার")
    cases.append(_case("khanda_ta_coda_semantics", "khanda_ta_u09ce", kts, "5x khanda_ta & virama_conjunct", str(ktr.count("khanda_ta")), not ktph.unknown and ktr.count("khanda_ta") == 5 and ktf[4][0] == 1.0 and ktf[4][10] == 1.0 and ktea.class_counts["virama_conjunct"] == 1))

    bs = "\u202eবাংলাদেশ\u202c \u2066ঢাকা\u2069 \u200eকলকাতা\u200f"; bn, bry = normalize_text(bs), normalize_text("\u202eর\u200d\u09cdযাব\u202c \u2066বাংলা\u200bদেশ\u2069")
    bph = phonemize(bs, rules="v2", schema=2, normalize=True); validate_schema_ids(bph.ids, expected_schema=2); bids, bfeats = encode_source(bs, "<fix>", schema=2)
    bctrls = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
    cases.append(_case("rtl_bidi_override_resilience", "rtl_bidi_controls", repr(bs), "Strips bidi overrides safely", bn, bn == "বাংলাদেশ ঢাকা কলকাতা" and all(c not in bn for c in bctrls) and bry == "র\u200d\u09cdযাব বাংলাদেশ" and not bph.unknown and "b" in bph.symbols and "k" in bph.symbols and all(0 <= i < VOCAB_SIZE_V2 for i in bids) and all(len(f) == FEATURE_DIM and all(v in (0.0, 1.0) for v in f) for f in bfeats) and math.isfinite(lm.score(bs)) and align_bangla_sequences(bs, bs).distance == 0))

    zs = "\ufeffবাংলা\u200bদেশ\u00a0সুন্দর"; znorm, zph = normalize_text(zs), phonemize(zs, rules="v2", schema=2, normalize=True); validate_schema_ids(zph.ids, expected_schema=2); zids, zfts = encode_source(zs, "<fix>", schema=2)
    cases.append(_case("zwsp_bom_nbsp_resilience", "zwsp_bom_nbsp", repr(zs), "বাংলাদেশ সুন্দর", znorm, znorm == "বাংলাদেশ সুন্দর" and all(c not in znorm for c in "\ufeff\u200b\u00a0") and " " in znorm and not zph.unknown and len(zph.ids) > 5 and all(0 <= i < VOCAB_SIZE_V2 for i in zids) and all(all(v in (0.0, 1.0) for v in f) for f in zfts)))

    t1 = time.perf_counter(); flat = "বাং" + ("\u0301" * 50) + "লা"; _ = normalize_text(flat); f1ph = phonemize(flat, rules="v2", schema=2, normalize=True); validate_schema_ids(f1ph.ids, expected_schema=2)
    _, f1f = encode_source(flat, "<fix>", schema=2); f1s = segment_bangla_graphemes(flat); ms1 = (time.perf_counter() - t1) * 1000.0
    cases.append(_case("combining_latin_diacritic_flood", "diacritic_flood_u0301", "50*U+0301", "<250ms & lossless graphemes", f"{ms1:.1f}ms", ms1 < 250.0 and "".join(f1s) == normalize_bangla_text(flat) and all(all(v in (0.0, 1.0) for v in f) for f in f1f)))

    t2 = time.perf_counter(); fkar = "ক" + ("\u09be" * 40) + "ল"; f2ph = phonemize(fkar, rules="v2", schema=2, normalize=True); validate_schema_ids(f2ph.ids, expected_schema=2)
    f2s, f2g = segment_bangla_graphemes(fkar), CalibratedRepairGuard.for_asr().evaluate_rewrite("কল", fkar, confidence=0.50); ms2 = (time.perf_counter() - t2) * 1000.0
    cases.append(_case("combining_matra_kar_flood", "matra_flood_u09be", "40*U+09BE", "Lossless & NFC rejects", f"{ms2:.1f}ms", ms2 < 250.0 and "".join(f2s) == normalize_bangla_text(fkar) and not f2g.accepted and f2g.reason == "degenerate_repetition" and not is_valid_bengali_nfc("ক\u09be\u09beল") and not is_valid_bengali_nfc(fkar) and not is_valid_bengali_nfc("ক\u09bf\u09bf") and is_valid_bengali_nfc("কোথায় নৌকা গড়ো") and CalibratedRepairGuard.for_ocr().should_route("ক\u09be\u09beল", confidence=0.99)))

    t3 = time.perf_counter(); fhas = "ক" + ("\u09cd" * 40) + "ত"; validate_schema_ids(phonemize(fhas, rules="v2", schema=2, normalize=True).ids, expected_schema=2); ms3 = (time.perf_counter() - t3) * 1000.0
    cases.append(_case("combining_hasanta_flood", "hasanta_flood_u09cd", "40*U+09CD", "NFC False & forced route", f"{ms3:.1f}ms", ms3 < 250.0 and not is_valid_bengali_nfc(fhas) and CalibratedRepairGuard.for_ocr().should_route(fhas, confidence=0.99)))

    f4ph = phonemize("চ" + ("\u0981" * 30) + "দ", rules="v2", schema=2, normalize=True); validate_schema_ids(f4ph.ids, expected_schema=2)
    cases.append(_case("combining_chandrabindu_flood", "chandrabindu_flood_u0981", "30*U+0981", "(<bos>, c, O~, d, <eos>)", str(f4ph.symbols), not f4ph.unknown and f4ph.symbols == (BOS, "c", "O~", "d", EOS)))

    ems = "আমি 🇧🇩 বাংলায় 🎵 গান গাই 🔥"; eph = phonemize(ems, rules="v2", schema=2, normalize=True); validate_schema_ids(eph.ids, expected_schema=2); eids, efts = encode_source(ems, "<fix>", schema=2); elm = lm.score(ems); eseg = segment_bangla_graphemes(ems)
    cases.append(_case("emoji_interleaved_with_bangla", "emoji_interleaved", ems, "Valid across all 5 engines", f"lm={elm:.2f}", "বাংলা" in normalize_text(ems) and "b" in eph.symbols and all(0 <= i < VOCAB_SIZE_V2 for i in eids) and all(all(v in (0.0, 1.0) for v in f) for f in efts) and math.isfinite(elm) and elm < 0.0 and "".join(eseg) == normalize_bangla_text(ems)))

    nuls = "বাংলা\x00\x07\x1bদেশ"; nph = phonemize(nuls, rules="v2", schema=2, normalize=True); validate_schema_ids(nph.ids, expected_schema=2); nids, nfts = encode_source(nuls, "<fix>", schema=2)
    cases.append(_case("null_byte_and_c0_control_chars", "nul_c0_controls", repr(nuls), "No NUL truncation", str(nph.symbols), "b" in nph.symbols and "d" in nph.symbols and all(0 <= i < VOCAB_SIZE_V2 for i in nids) and all(all(v in (0.0, 1.0) for v in f) for f in nfts)))

    unp = ("", "   \t\n ", "।?!.,", "🔥🎵", "\u200b\u202e\u202c", "\u200c\u200d")
    ru = sum(_raises_val(phonemize, s, rules="v2", schema=2, normalize=True, msg_substr="nothing to pronounce") for s in unp)
    cases.append(_case("pure_control_and_emoji_phonemize_fails_closed", "unpronounceable_fail_closed", f"{len(unp)} unpronounceables", "Raises ValueError", f"{ru}/{len(unp)}", ru == len(unp)))
    return _summarize("unicode_control_zwj_adversarial", "Unicode Control, ZWJ/ZWNJ, Bidi, Diacritic Floods & Emoji", "shobdo_norm / shobdo_voice / shobdo_sense / shobdo_ear / shobdo_read / shobdo_interp", cases, t0)


def run_error_anatomy_exact_invariants() -> dict[str, Any]:
    t0, cases = time.perf_counter(), []
    cp = [("বিদ্যাজীবী", "বিদাজীবী"), ("মার্চ", "মা্চ"), ("স্বাস্থ্য ও শিক্ষা", "সাস্থ্য ও সিক্ষা"), ("নোবেল পুরস্কার", "নবিল পুরস্কার"), ("কাপ ভরা কফি", "কাবারা কখ"), ("হাইতিতে", "হাইটিটে"), ("delivery-এর", "deeliveery এর"), ("লক্ষ্মীপূজা", "লক্ষীপুজা"), ("চাঁদ ও কাঁটা", "চাদ ও কাটা"), ("বাড়ি থেকে গাড়ি", "বারি থেকে গারি"), ("বাংলাদেশ", ""), ("", "বাংলাদেশ")]
    mc = [(r, h) for r, h in cp if (al := align_bangla_sequences(r, h, unit="char")).distance != _ref_lev(al.ref_norm, al.hyp_norm)]
    cases.append(_case("ea_exact_levenshtein_optimality_char", "levenshtein_optimality_char", f"{len(cp)} pairs", "Exact char Levenshtein", f"mis={mc}", not mc))
    mg = [(r, h) for r, h in cp if (al := align_bangla_sequences(r, h, unit="grapheme")).distance != _ref_lev(segment_bangla_graphemes(al.ref_norm, normalize=False), segment_bangla_graphemes(al.hyp_norm, normalize=False))]
    cases.append(_case("ea_exact_levenshtein_optimality_grapheme", "levenshtein_optimality_grapheme", f"{len(cp)} pairs", "Exact grapheme Levenshtein", f"mis={mg}", not mg))

    sym = all(align_bangla_sequences(r, h, unit=u).distance == align_bangla_sequences(h, r, unit=u).distance for r, h in cp for u in ("char", "grapheme"))
    cases.append(_case("ea_distance_symmetry", "metric_symmetry", "char & grapheme", "d(a,b)==d(b,a)", str(sym), sym))

    tri = [("স্বাস্থ্য", "সাস্থ্য", "শাস্তি"), ("বিজ্ঞান", "বিগান", "বিমান"), ("বাড়ি যাব", "বারি যাব", "বারি যাবে"), ("নোবেল", "নবিল", "কপিল"), ("delivery-এর", "deliver এর", "ডেলিভারি এর"), ("ক্ষ্মী", "ক্ষী", "খী")]
    tri_ok = all(align_bangla_sequences(a, a).distance == 0 and align_bangla_sequences(a, c).distance <= align_bangla_sequences(a, b).distance + align_bangla_sequences(b, c).distance for a, b, c in tri)
    cases.append(_case("ea_identity_and_triangle_inequality", "metric_triangle_inequality", f"{len(tri)} triplets", "Triangle inequality", str(tri_ok), tri_ok))

    part = all(tuple((res := align_bangla_sequences(r, h, unit=u)).class_counts.keys()) == LINGUISTIC_CLASSES and len(res.class_counts) == 9 and sum(res.class_counts.values()) == res.distance == (res.substitutions + res.deletions + res.insertions) and (res.matches + res.substitutions + res.deletions) == res.ref_len and (res.matches + res.substitutions + res.insertions) == res.hyp_len for r, h in cp for u in ("char", "grapheme"))
    cases.append(_case("ea_nine_class_partition_exact_sum", "nine_class_partition", "9-class sum", "Exact sum conservation", str(part), part))

    for cid, focus, chks in (
        ("ea_class_virama_and_matra", "taxonomy_virama_matra", (("মার্চ", "মা্চ", "virama_conjunct"), ("চিৎকার", "চিতকার", "virama_conjunct"), ("নোবেল", "নবিল", "matra_vowel_sign"), ("প্রতীক", "প্রতিক", "matra_vowel_sign"))),
        ("ea_class_nukta_nasal_sibilant", "taxonomy_nukta_nasal_sibilant", (("ছুড়ে", "ছুরে", "nukta_flap_retroflex"), ("হাইতিতে", "হাইটিটে", "nukta_flap_retroflex"), ("ঘেঁষা", "ঘেষা", "nasal_chandrabindu"), ("পারমানবিক", "পারমাণবিক", "nasal_chandrabindu"), ("শল্য", "সল্য", "sibilant_merger"))),
        ("ea_class_aspiration_latin_ws_other", "taxonomy_asp_latin_ws_other", (("রোদ", "রোধ", "aspiration_voicing"), ("delivery", "deeliveery", "latin_codeswitch"), ("অসংখ্য", "অsংখ্য", "latin_codeswitch"), ("একতৃতীয়াংশ", "এক তৃতীয়াংশ", "whitespace_punct"), ("ঐতিহ্য", "এতিহ্য", "other_grapheme"))),
    ):
        ok_c = all(align_bangla_sequences(r, h).class_counts[c] > 0 for r, h, c in chks)
        cases.append(_case(cid, focus, f"{len(chks)} class probes", "Nonzero target classes", str(ok_c), ok_c))

    csn = [[("স্বাস্থ্য ও বিজ্ঞান", "স্বাস্থ্য ও বিজ্ঞান")], [("স্বাস্থ্য ও বিজ্ঞান", "সাস্থ্য ও বিগান")], [("ক্ষ্মী", "আ")], [("আমি বাড়ি যাব", "আমি বারি যাব")]]
    cok = all(0 <= (al := align_bangla_sequences(r, h)).conjunct_correct <= al.conjunct_ref_chars and 0 <= al.non_conjunct_correct <= al.non_conjunct_ref_chars and al.conjunct_ref_chars + al.non_conjunct_ref_chars == al.ref_len for b in csn for r, h in b) and all(0.0 <= (cs := analyze_corpus(b, name="conj_bound")["conjunct_stats"])["conjunct_accuracy_pct"] <= 100.0 and 0.0 <= cs["non_conjunct_accuracy_pct"] <= 100.0 for b in csn)
    cases.append(_case("ea_conjunct_accuracy_bounds_and_conservation", "conjunct_accuracy_bounds", "4 scenarios", "Bounds in [0, 100]", str(cok), cok))

    ee, eb, be = align_bangla_sequences("", ""), align_bangla_sequences("", "বাংলা"), align_bangla_sequences("বাংলা", "")
    cases.append(_case("ea_empty_and_boundary_alignments", "empty_alignment_bounds", "empty pairs", "Exact 0 / 5 / 5 bounds", f"{ee.distance}|{eb.distance}|{be.distance}", ee.distance == 0 and ee.cer_pct == 0.0 and ee.ops == () and eb.distance == 5 and eb.insertions == 5 and eb.cer_pct == 100.0 and be.distance == 5 and be.deletions == 5 and be.cer_pct == 100.0))

    si = ("", "মার্চ", "স্বাস্থ্য", "ক্ষ্মী", "চাঁদ", "হঠাৎ", "বা\u09a1\u09bcি গা\u09a1\u09bcি", "আমি 🇧🇩 বাংলায় office যাই।")
    sok = all("".join(segment_bangla_graphemes(s)) == normalize_bangla_text(s) for s in si) and segment_bangla_graphemes("মার্চ") == ["মা", "র্চ"] and segment_bangla_graphemes("স্বাস্থ্য") == ["স্বা", "স্থ্য"] and segment_bangla_graphemes("ক্ষ্মী") == ["ক্ষ্মী"]
    cases.append(_case("ea_grapheme_segmentation_lossless_concat", "grapheme_lossless_concat", f"{len(si)} inputs", "Lossless concat + exact aksharas", str(sok), sok))

    ae, am = analyze_corpus([], name="empty"), analyze_corpus(cp[:10], name="mix10")
    ok12 = ae["n_pairs"] == 0 and ae["total_edits"] == 0 and ae["sample_cer_pct"] == 0.0 and am["n_pairs"] == 10 and sum(am["class_counts"].values()) == am["total_edits"] and abs(sum(am["class_shares_pct"].values()) - 100.0) <= 0.3 and 0.0 <= am["conjunct_stats"]["conjunct_accuracy_pct"] <= 100.0 and 0.0 <= am["conjunct_stats"]["non_conjunct_accuracy_pct"] <= 100.0
    cases.append(_case("ea_analyze_corpus_aggregation_invariants", "corpus_aggregation", "empty + 10-pair", "Conservation + 100% shares", str(ok12), ok12))

    ue, qe = _raises_val(align_bangla_sequences, "বাংলা", "বাংলা", unit="word"), _raises_val(classify_bangla_edit, "EQ", "ক", "ক")
    cases.append(_case("ea_invalid_unit_and_eq_classify_fail_closed", "api_fail_closed", "unit='word' / EQ", "Both raise ValueError", f"{ue}|{qe}", ue and qe))

    reg, bnp, enp = parse_dialect_output("[Sylhet] আমি আজ বাজারে যাবো | I will go to the market today")
    rn, bno, ene = parse_dialect_output("আমি বাংলায় গান গাই")
    ok14 = display_bangla_token("") == "<eps>" and display_bangla_token(" ") == "<sp>" and display_bangla_token("\u09c7") == "\u25cc\u09c7" and display_bangla_token("\u200d") == "<ZWJ>" and display_bangla_token("\u200c") == "<ZWNJ>" and reg == "Sylhet" and bnp == "আমি আজ বাজারে যাবো" and enp == "I will go to the market today" and rn is None and bno == "আমি বাংলায় গান গাই" and ene == ""
    cases.append(_case("ea_display_token_and_dialect_parser", "display_and_dialect_parser", "display + dialect", "Exact token display & parsing", f"reg={reg}", ok14))
    return _summarize("error_anatomy_exact_invariants", "Error Anatomy Levenshtein Optimality, Symmetry & 9-Class Invariants", "shobdo_interp.error_anatomy", cases, t0)


def run_linguistic_stress_suite(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Execute all 10 deterministic Bengali linguistic & edge-pipeline stress categories."""
    t0, root = time.perf_counter(), Path(repo_root) if repo_root is not None else REPO_ROOT
    cats = [
        run_conjuncts_and_phala(root), run_nukta_nfc_nfd_invariance(root), run_schwa_deletion_and_vowel_harmony(),
        run_south_asian_numbers_currency_dates(), run_ssml_adversarial_and_prosody(), run_repair_guard_hallucination_traps(),
        run_ear_bigram_lm_and_oov_rescoring(root), run_sense_articulatory_frontend_10modes(root),
        run_unicode_control_zwj_adversarial(root), run_error_anatomy_exact_invariants(),
    ]
    tc, pc, sc, fc = sum(c["total_cases"] for c in cats), sum(c["passed_cases"] for c in cats), sum(c["skipped_cases"] for c in cats), sum(c["failed_cases"] for c in cats)
    advs = [{"category": c["category"], "case_id": a["case_id"], "note": a["note"]} for c in cats for a in c.get("advisories", [])]
    return sanitize_finite({
        "schema_version": 1, "suite_version": SUITE_VERSION,
        "all_passed": fc == 0 and sc == 0 and sum(1 for c in cats if c["passed"]) == len(cats) and tc >= 100,
        "categories_total": len(cats), "categories_passed": sum(1 for c in cats if c["passed"]),
        "cases_total": tc, "cases_passed": pc, "cases_failed": fc, "cases_skipped": sc,
        "pass_rate_pct": round(100.0 * pc / max(tc, 1), 2), "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "advisories_count": len(advs), "advisories": advs,
        "category_counts": {c["category"]: c["total_cases"] for c in cats}, "categories": {c["category"]: c for c in cats},
    })


def _format_human_summary(report: dict[str, Any]) -> str:
    lines = [f"Shobdo Bangla Linguistic Stress Suite v{report['suite_version']}",
             f"Status: {'PASS' if report['all_passed'] else 'FAIL'} | {report['cases_passed']}/{report['cases_total']} cases passed ({report['cases_failed']} failed, {report['cases_skipped']} skipped) in {report['elapsed_ms']:.2f} ms", "-" * 88]
    for ck in STRESS_CATEGORIES:
        cat = report["categories"][ck]
        lines.append(f"[{'PASS' if cat['passed'] else 'FAIL'}] {ck:36s} {cat['passed_cases']:3d}/{cat['total_cases']:<3d} ({cat['pass_rate_pct']:6.2f}%)  {cat['elapsed_ms']:6.2f} ms")
        lines.extend(f"  FAIL {c['id']}: expected={c['expected_invariant']} | observed={c['observed']}" for c in cat["cases"] if not c["passed"])
    if report["advisories"]:
        lines += ["-" * 88, f"Edge Advisories Recorded ({report['advisories_count']}):"] + [f"  * [{a['category']}::{a['case_id']}] {a['note']}" for a in report["advisories"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Shobdo 100+ case Bengali linguistic, orthographic, and edge-pipeline stress suite.")
    p.add_argument("--json", action="store_true", help="Emit strict finite JSON report to stdout.")
    rep = run_linguistic_stress_suite(REPO_ROOT)
    print(json.dumps(rep, ensure_ascii=False, indent=2, allow_nan=False) if p.parse_args(argv).json else _format_human_summary(rep))
    return 0 if rep["all_passed"] else 1


__all__ = [
    "STRESS_CATEGORIES", "SUITE_VERSION", "main", "run_conjuncts_and_phala", "run_ear_bigram_lm_and_oov_rescoring",
    "run_error_anatomy_exact_invariants", "run_linguistic_stress_suite", "run_nukta_nfc_nfd_invariance",
    "run_repair_guard_hallucination_traps", "run_schwa_deletion_and_vowel_harmony", "run_sense_articulatory_frontend_10modes",
    "run_south_asian_numbers_currency_dates", "run_ssml_adversarial_and_prosody", "run_unicode_control_zwj_adversarial", "sanitize_finite",
]

if __name__ == "__main__":
    raise SystemExit(main())
