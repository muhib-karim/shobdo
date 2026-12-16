#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""EXP-INTERP-004: Empirical Test of the Platonic Representation Hypothesis Across Shobdo's Multimodal Fleet.

Tests Huh et al.'s Platonic Representation Hypothesis across Shobdo's clean-room Bangla
multimodal architectures (Voice, Pulse, Ear, Read, Sense Loops 0..4, plus optional Embed/Guard):
  1. Provenance Gate: Fail-closed verification of every corpus/font source via
     ``scripts.antileak_global.assert_registered_source`` against ``data/provenance_registry.json``.
  2. Aligned Representation Extraction: Paired Bangla semantic concepts evaluated across:
       - Acoustic Speech & Prosody: Voice v2 (prosody/acoustic hidden), Ear FC22 (Conformer final norm),
         Pulse v1 (streaming VAD/prosody head norm) on synthesized 24kHz->16kHz waveforms.
       - Visual Glyph Raster: Read v2 (SVTR-LCNet final LayerNorm) on rendered printed Bangla strips.
       - Text/Phonology Universal Transformer: Sense v2 Loops 0..4 (Loop 0 embed through Loop 4).
       - Optional Embed / Guard ONNX models if present in ``--models-dir``.
  3. Cross-Modal Geometric Alignment Metrics:
       - Pairwise Centered Linear CKA matrix across all active modalities.
       - Pairwise Mutual k-NN overlap (mKNN@10) vs random baseline k/(N-1) with deterministic
         permutation p-values (p_perm).
       - Out-of-fold 5-fold cross-validated Dual Ridge R^2 and Orthogonal Procrustes subspace
         predictability across Acoustic <-> Visual <-> Semantic Text manifolds.
       - Depth-wise Sense Loop 0 -> 1 -> 2 -> 3 -> 4 Convergence Curve toward Read, Ear, Pulse, Voice,
         measuring Phase 2 Canonicalization into a shared modality-invariant semantic hub.

Top-level imports are strictly Python standard library only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import unicodedata

REPO_ROOT = (
    Path("/content/shobdo/repo")
    if Path("/content/shobdo/repo").is_dir()
    else Path(__file__).resolve().parents[1]
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPERIMENT_ID = "EXP-INTERP-004"
SCHEMA_VERSION = 1
LICENSE_ID = "Apache-2.0"
OUTPUT_FILENAME = "platonic_alignment_v1.json"

CORE_MODALITIES: tuple[str, ...] = (
    "Ear",
    "Voice",
    "Sense_Loop0",
    "Sense_Loop2",
    "Sense_Loop4",
    "Read",
    "Pulse",
)

CONVERGENCE_TARGETS: tuple[str, ...] = ("Read", "Ear", "Pulse", "Voice")

PROVENANCE_SOURCES: tuple[str, ...] = (
    "zmsali/bangla-dialect-normalization",
    "aplycaebous/BanglaTLit",
    "aplycaebous/BnSentMix",
    "SUST-CSE-Speech/SUBAK.KO",
    "google-fonts/bengali-ofl-12",
)

# Clean-room curated paired semantic concepts (standard_bn, sense_prompt, sense_mode, category, domain).
# Supplements BUILTIN_SENSE_MODE_PROBES & BUILTIN_DIALECT_PARALLEL_GROUPS to yield >=120 aligned concepts.
CURATED_PAIRED_CONCEPTS: tuple[tuple[str, str, str, str, str], ...] = (
    ("আজ সকালে আকাশ খুব পরিষ্কার।", "aj sokale akash khub porishkar.", "<bn>", "banglish", "weather"),
    ("বৃষ্টি থামার পর বাতাস ঠান্ডা হয়েছে।", "brishti thamar por batas thanda hoyeche.", "<bn>", "banglish", "weather"),
    ("রাতের আকাশে অনেক তারা দেখা যাচ্ছে।", "rater akashe onek tara dekha jacche.", "<bn>", "banglish", "weather"),
    ("শীতকালে কুয়াশার কারণে রাস্তা ঝাপসা থাকে।", "shitkale kuyashar karone rasta jhapsa thake.", "<bn>", "banglish", "weather"),
    ("গ্রীষ্মকালে দুপুরে রোদের তাপ অনেক বেশি হয়।", "grishmokale dupure roder tap onek beshi hoy.", "<bn>", "banglish", "weather"),
    ("বর্ষাকালে নদীর পানি অনেক বেড়ে যায়।", "borshakale nodir pani onek bere jay.", "<bn>", "banglish", "nature"),
    ("সবুজ মাঠের পাশে একটি ছোট গ্রাম আছে।", "sobuj mather pashe ekti choto gram ache.", "<bn>", "banglish", "nature"),
    ("পাহাড়ের ওপর থেকে সূর্যোদয় দেখতে খুব সুন্দর লাগে।", "paharer opor theke surjodoy dekhte khub sundor lage.", "<bn>", "banglish", "nature"),
    ("গাছের ডালে পাখিরা মিষ্টি সুরে গান গাইছে।", "gacher dale pakhira mishti sure gan gaiche.", "<bn>", "banglish", "nature"),
    ("বাগানে লাল গোলাপ ও সাদা বেলি ফুল ফুটেছে।", "bagane lal golap o sada beli ful futeche.", "<bn>", "banglish", "nature"),
    ("আমি প্রতিদিন সকালে এক গ্লাস পানি পান করি।", "ami protidin sokale ek glass pani pan kori.", "<bn>", "banglish", "health"),
    ("নিয়মিত হাঁটলে শরীর ও মন দুটোই সুস্থ থাকে।", "niyomito hatle shorir o mon dutoi sustho thake.", "<bn>", "banglish", "health"),
    ("পর্যাপ্ত ঘুম না হলে কাজে মনোযোগ কমে যায়।", "porjapto ghum na hole kaje monojog kome jay.", "<bn>", "banglish", "health"),
    ("সবুজ শাকসবজি ও ফলমূল খাওয়া স্বাস্থ্যের জন্য ভালো।", "sobuj shaksobji o folmul khawa swasther jonno bhalo.", "<bn>", "banglish", "health"),
    ("চিকিৎসকের পরামর্শ ছাড়া ওষুধ খাওয়া উচিত নয়।", "chikitsoker poramorsho chara osudh khawa uchit noy.", "<bn>", "banglish", "health"),
    ("ছাত্রছাত্রীরা লাইব্রেরিতে বসে মনোযোগ দিয়ে পড়ছে।", "chatrochatrira library te bose monojog diye porche.", "<mix>", "codemix", "education"),
    ("বিজ্ঞান মেলায় শিক্ষার্থীরা নতুন রোবট প্রদর্শন করেছে।", "biggan melay shikkharthira notun robot prodorshon koreche.", "<bn>", "banglish", "education"),
    ("গণিত ও প্রোগ্রামিং চর্চা করলে যুক্তিবোধ বাড়ে।", "gonit o programming chorcha korle juktibodh bare.", "<mix>", "codemix", "education"),
    ("শিক্ষক শ্রেণিকক্ষে সহজভাবে জটিল বিষয়টি বুঝিয়ে দিলেন।", "shikkhok shrenikokkhe sohojbhabe jotil bishoyti bujhiye dilen.", "<bn>", "banglish", "education"),
    ("বই মানুষের সবচেয়ে বিশ্বস্ত বন্ধু।", "boi manusher sobcheye bishwosto bondhu.", "<bn>", "banglish", "education"),
    ("কম্পিউটার প্রোগ্রামিং শিখতে নিয়মিত অনুশীলন প্রয়োজন।", "computer programming shikhte niyomito onushilon proyojon.", "<mix>", "codemix", "tech"),
    ("কৃত্রিম বুদ্ধিমত্তা এখন চিকিৎসা ও শিক্ষায় ব্যবহৃত হচ্ছে।", "kritrim buddhimotta ekhon chikitsha o shikkhay byabohrito hocche.", "<bn>", "banglish", "tech"),
    ("ইন্টারনেটের মাধ্যমে দূরবর্তী অঞ্চলেও তথ্য পৌঁছে যাচ্ছে।", "internet er madhyome durborti oncholeo tothyo pouche jacche.", "<mix>", "codemix", "tech"),
    ("মোবাইল ফোনে বাংলা টাইপ করা এখন অনেক সহজ।", "mobile phone e bangla type kora ekhon onek sohoj.", "<mix>", "codemix", "tech"),
    ("সফটওয়্যার আপডেট দিলে নিরাপত্তা ত্রুটি দূর হয়।", "software update dile nirapotta truti dur hoy.", "<mix>", "codemix", "tech"),
    ("সকালের ট্রেনে করে আমরা চট্টগ্রামে রওনা হব।", "sokaler train e kore amra chattograme rowona hobo.", "<mix>", "codemix", "travel"),
    ("রাস্তায় যানজট কম থাকায় সময়মতো পৌঁছানো গেছে।", "rastay janjot kom thakay somoymoto pouchano geche.", "<bn>", "banglish", "travel"),
    ("নৌকায় করে নদী পার হতে দারুণ লাগে।", "noukay kore nodi par hote darun lage.", "<bn>", "banglish", "travel"),
    ("বিমানবন্দরে যাত্রীদের নিরাপত্তা পরীক্ষা চলছে।", "bimanbondore jatrider nirapotta porikkha cholche.", "<bn>", "banglish", "travel"),
    ("নতুন সেতু চালু হওয়ায় যোগাযোগ ব্যবস্থা উন্নত হয়েছে।", "notun setu chalu howay jogajog byabostha unnoto hoyeche.", "<bn>", "banglish", "travel"),
    ("দুপুরের খাবারে গরম ভাত আর মাছের ঝোল ছিল।", "dupurer khabare gorom bhat ar macher jhol chilo.", "<bn>", "banglish", "food"),
    ("বিকালে চায়ের সাথে মুড়ি মাখা খেতে ভালো লাগে।", "bikale chayer sathe muri makha khete bhalo lage.", "<bn>", "banglish", "food"),
    ("বাজার থেকে তাজা আম ও লিচু কিনে এনেছি।", "bajar theke taja am o lichu kine enechi.", "<bn>", "banglish", "food"),
    ("মিষ্টির দোকানে রসগোল্লা আর দই পাওয়া যায়।", "mishtir dokane rosgolla ar doi pawa jay.", "<bn>", "banglish", "food"),
    ("রান্নায় পরিমিত লবণ ও মশলা ব্যবহার করা ভালো।", "rannay porimito lobon o moshla byabohar kora bhalo.", "<bn>", "banglish", "food"),
    ("মা ও বাবা বিকেলে বাগানে বসে গল্প করছেন।", "মা ও বাবা বিকেলে বাগানে বসে গল্প করছেন", "<punct>", "punctuation", "family"),
    ("ছোট ভাইটি নতুন সাইকেল পেয়ে খুব খুশি হয়েছে।", "ছোট ভাইটি নতুন সাইকেল পেয়ে খুব খুশি হয়েছে", "<punct>", "punctuation", "family"),
    ("দাওয়াত পেয়ে সবাই একসাথে বাড়িতে এসেছে।", "দাওয়াত পেয়ে সবাই একসাথে বাড়িতে এসেছে", "<punct>", "punctuation", "family"),
    ("শিশুরা মাঠে ফুটবল খেলে আনন্দ করছে।", "শিশুরা মাঠে ফুটবল খেলে আনন্দ করছে", "<punct>", "punctuation", "family"),
    ("বড়দের সম্মান করা আমাদের সামাজিক মূল্যবোধ।", "বড়দের সম্মান করা আমাদের সামাজিক মূল্যবোধ", "<punct>", "punctuation", "family"),
    ("কৃষকেরা ভোরবেলা মাঠে ধান কাটতে যায়।", "কৃষকেরা ভোরবেলা মাঠে ধান কাটতে যাই।", "<fix>", "orthography", "daily"),
    ("দোকানদার সঠিক ওজনে চাল মেপে দিচ্ছেন।", "দোকানদার সটিক ওজনে চাল মেপে দিচ্ছেন।", "<fix>", "orthography", "daily"),
    ("পোস্টঅফিস থেকে চিঠি ও পার্সেল পাঠানো হয়।", "পোস্টঅফিস থেকে চিটি ও পার্সেল পাটানো হয়।", "<fix>", "orthography", "daily"),
    ("নিরাপদ সড়কের জন্য ট্রাফিক নিয়ম মানা জরুরি।", "নিরাপদ সরকের জন্য ট্রাফিক নিয়ম মানা জরুরি।", "<fix>", "orthography", "daily"),
    ("পরিবেশ রক্ষায় আমাদের বেশি করে গাছ লাগানো দরকার।", "পরিবেস রক্ষায় আমাদের বেসি করে গাছ লাগানো দরকার।", "<fix>", "orthography", "daily"),
    ("আজকে তাপমাত্রা পঁচিশ ডিগ্রি সেলসিয়াস।", "আজকে তাপমাত্রা ২৫ ডিগ্রি সেলসিয়াস।", "<norm>", "norm", "weather"),
    ("আমাদের অফিসে বারো জন প্রকৌশলী কাজ করেন।", "আমাদের অফিসে ১২ জন প্রকৌশলী কাজ করেন।", "<norm>", "norm", "tech"),
    ("দুপুর দুইটা পনেরো মিনিটে সভা শুরু হবে।", "দুপুর ২:১৫ মিনিটে সভা শুরু হবে।", "<norm>", "norm", "daily"),
    ("বইটির মোট পৃষ্ঠা সংখ্যা তিনশো বিশ।", "বইটির মোট পৃষ্ঠা সংখ্যা ৩২০।", "<norm>", "norm", "education"),
    ("এই পথের দূরত্ব প্রায় পনেরো কিলোমিটার।", "এই পথের দূরত্ব প্রায় ১৫ কিলোমিটার।", "<norm>", "norm", "travel"),
    ("তাহারা প্রভাতে নদী তীরে ভ্রমণ করিয়া থাকেন।", "তাহারা প্রভাতে নদী তীরে ভ্রমণ করিয়া থাকেন।", "<register>", "register", "nature"),
    ("বালকটি দ্রুতগতিতে বিদ্যালয়ে গমন করিল।", "বালকটি দ্রুতগতিতে বিদ্যালয়ে গমন করিল।", "<register>", "register", "education"),
    ("তিনি দরিদ্রদিগকে অন্ন ও বস্ত্র দান করিলেন।", "তিনি দরিদ্রদিগকে অন্ন ও বস্ত্র দান করিলেন।", "<register>", "register", "daily"),
    ("শীতল সমীরণ বহিতেছে এবং পুষ্প বিকশিত হইতেছে।", "শীতল সমীরণ বহিতেছে এবং পুষ্প বিকশিত হইতেছে।", "<register>", "register", "nature"),
    ("জ্ঞানী ব্যক্তিরা সর্বদা সত্যের অনুসন্ধান করেন।", "জ্ঞানী ব্যক্তিরা সর্বদা সত্যের অনুসন্ধান করেন।", "<register>", "register", "education"),
    ("প্রতিদিন ব্যায়াম করলে শরীরের শক্তি বাড়ে।", "প্রতিদিন ব্যায়াম করলে শরীরের শক্তি বাড়ে।", "<bn>", "standard", "health"),
    ("বাংলা ভাষার ইতিহাস অনেক সমৃদ্ধ ও গৌরবময়।", "বাংলা ভাষার ইতিহাস অনেক সমৃদ্ধ ও গৌরবময়।", "<bn>", "standard", "education"),
    ("বৈজ্ঞানিক গবেষণায় ধৈর্য ও সততা অপরিহার্য।", "বৈজ্ঞানিক গবেষণায় ধৈর্য ও সততা অপরিহার্য।", "<bn>", "standard", "tech"),
    ("সুন্দরবনের ম্যানগ্রোভ বন বাংলাদেশের গর্ব।", "সুন্দরবনের ম্যানগ্রোভ বন বাংলাদেশের গর্ব।", "<bn>", "standard", "nature"),
    ("সকালের স্নিগ্ধ আলোয় চারদিক ভরে উঠেছে।", "সকালের স্নিগ্ধ আলোয় চারদিক ভরে উঠেছে।", "<bn>", "standard", "weather"),
    ("কঠোর পরিশ্রম করলে সাফল্য অবশ্যই আসে।", "kothor porishrom korle safollo obosshoi ashe.", "<bn>", "banglish", "daily"),
    ("সততা ও নিষ্ঠার সাথে দায়িত্ব পালন করা উচিত।", "sotota o nishthar sathe dayitto palon kora uchit.", "<bn>", "banglish", "daily"),
    ("গ্রীষ্মের ছুটিতে আমরা গ্রামের বাড়িতে বেড়াতে যাব।", "grishmer chutite amra gramer barite berate jabo.", "<bn>", "banglish", "travel"),
    ("বৈশাখ মাসে কালবৈশাখী ঝড় হতে পারে।", "boishakh mashe kalboishakhi jhor hote pare.", "<bn>", "banglish", "weather"),
    ("কৃষি বাংলাদেশের অর্থনীতির অন্যতম প্রধান ভিত্তি।", "krishi bangladesher orthonitir onyotomo prodhan bhitti.", "<bn>", "banglish", "daily"),
)


# ---------------------------------------------------------------------------
# Strict JSON Finite Audit & Zero-Em-Dash Hygiene
# ---------------------------------------------------------------------------


def assert_finite_structure(obj: Any, path: str = "root") -> None:
    """Recursively verify every float is finite and zero U+2014 em-dashes exist."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, str):
        if "\u2014" in obj:
            raise ValueError(f"Forbidden Unicode em-dash (U+2014) at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and "\u2014" in k:
                raise ValueError(f"Forbidden Unicode em-dash in key at {path}.{k}")
            assert_finite_structure(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite_structure(v, f"{path}[{i}]")


def _detect_runtime_packages() -> dict[str, bool]:
    pkgs = ("numpy", "onnx", "onnxruntime", "PIL", "scipy", "huggingface_hub")
    return {p: importlib.util.find_spec(p) is not None for p in pkgs}


def verify_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Fail-closed provenance check against data/provenance_registry.json."""
    from scripts.antileak_global import assert_registered_source

    reg_path = repo_root / "data" / "provenance_registry.json"
    if not reg_path.is_file():
        raise FileNotFoundError(f"Missing provenance registry: {reg_path}")

    entries: list[dict[str, Any]] = []
    for src_id in PROVENANCE_SOURCES:
        rec = assert_registered_source(src_id, registry_path=reg_path)
        entries.append(
            {
                "id": rec["id"],
                "kind": rec["kind"],
                "spdx": rec["spdx"],
                "distillation_ok": bool(rec.get("distillation_ok", False)),
            }
        )
    return {
        "verified": True,
        "registry_path": str(reg_path.relative_to(repo_root)) if reg_path.is_relative_to(repo_root) else str(reg_path),
        "sources": list(PROVENANCE_SOURCES),
        "entries": entries,
    }


def _normalize_nfc(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text or "")).replace("\u2014", " - ").strip()
    return " ".join(t.split())


def _has_bengali_chars(text: str) -> bool:
    return any("\u0980" <= ch <= "\u09ff" for ch in text)


# ---------------------------------------------------------------------------
# Clean-Room Paired Bangla Concept Corpus Assembly
# ---------------------------------------------------------------------------


def assemble_paired_concepts(
    work_dir: Path,
    max_examples: int,
    seed: int,
) -> dict[str, Any]:
    """Build balanced clean-room paired Bangla semantic concepts across scripts, dialects & registers."""
    from scripts.colab_exp_causal_interp import (
        BUILTIN_DIALECT_PARALLEL_GROUPS,
        BUILTIN_SENSE_MODE_PROBES,
    )

    pool: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    sources_used: list[str] = ["builtin_curated"]

    def _add_item(std_bn: str, prompt: str, mode: str, category: str, domain: str, source: str) -> None:
        s_bn = _normalize_nfc(std_bn)
        p_txt = _normalize_nfc(prompt)
        if not s_bn or not p_txt or not _has_bengali_chars(s_bn):
            return
        if len(s_bn) > 140 or len(p_txt) > 140:
            return
        key = (s_bn, p_txt, mode)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        pool.append(
            {
                "standard_bn": s_bn,
                "sense_text": p_txt,
                "sense_mode": mode,
                "category": category,
                "domain": domain,
                "source": source,
            }
        )

    # 1. Optional locally cached held-out test splits (never touches training splits)
    cache_roots = (work_dir, Path("/tmp/shobdo_sae_work"))
    for root in cache_roots:
        tlit_csv = root / "banglatlit_cache" / "BanglaTLiT_test.csv"
        if tlit_csv.is_file():
            try:
                added_tlit = 0
                with tlit_csv.open(encoding="utf-8", errors="replace") as fh:
                    rows = list(csv.DictReader(fh))
                rng_t = random.Random(seed + 11)
                rng_t.shuffle(rows)
                for row in rows:
                    rom = _normalize_nfc(row.get("text_transliterated", ""))
                    bn = _normalize_nfc(row.get("text_bengali", ""))
                    if rom and bn and 10 <= len(rom) <= 90 and 8 <= len(bn) <= 95:
                        _add_item(bn, rom, "<bn>", "banglish", "tlit_test", "banglatlit_test")
                        added_tlit += 1
                        if added_tlit >= 24:
                            break
                if added_tlit > 0 and "banglatlit_test" not in sources_used:
                    sources_used.append("banglatlit_test")
            except Exception:
                pass
            break

    for root in cache_roots:
        vash_jsonl = root / "vashantor_cache" / "test.jsonl"
        if vash_jsonl.is_file():
            try:
                added_vash = 0
                lines = vash_jsonl.read_text(encoding="utf-8", errors="replace").splitlines()
                rng_v = random.Random(seed + 17)
                rng_v.shuffle(lines)
                for line in lines:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    dia = _normalize_nfc(row.get("dialect_bangla", ""))
                    std = _normalize_nfc(row.get("standard_bangla", ""))
                    reg = str(row.get("region", "")).strip().lower() or "dialect"
                    if dia and std and 6 <= len(std) <= 90:
                        _add_item(std, dia, "<dialect>", f"dialect_{reg}", "vashantor_test", "vashantor_test")
                        added_vash += 1
                        if added_vash >= 25:
                            break
                if added_vash > 0 and "vashantor_test" not in sources_used:
                    sources_used.append("vashantor_test")
            except Exception:
                pass
            break

    # 2. Built-in curated mode probes from EXP-INTERP-002
    for src, tgt in BUILTIN_SENSE_MODE_PROBES["<bn>"]:
        _add_item(tgt, src, "<bn>", "banglish", "core", "builtin_curated")
    for src, tgt in BUILTIN_SENSE_MODE_PROBES["<fix>"]:
        _add_item(tgt, src, "<fix>", "orthography", "core", "builtin_curated")
    for src, tgt in BUILTIN_SENSE_MODE_PROBES["<punct>"]:
        _add_item(tgt, src, "<punct>", "punctuation", "core", "builtin_curated")
    for src, tgt in BUILTIN_SENSE_MODE_PROBES["<register>"]:
        _add_item(tgt, src, "<register>", "register", "core", "builtin_curated")
    for src, tgt in BUILTIN_SENSE_MODE_PROBES["<norm>"]:
        _add_item(tgt, src, "<norm>", "norm", "core", "builtin_curated")
    for src, _ in BUILTIN_SENSE_MODE_PROBES["<roman>"]:
        _add_item(src, src, "<bn>", "standard", "core", "builtin_curated")
    for src, _ in BUILTIN_SENSE_MODE_PROBES["<en>"]:
        _add_item(src, src, "<bn>", "standard", "core", "builtin_curated")

    # 3. Built-in 5-region parallel dialect probes
    for grp in BUILTIN_DIALECT_PARALLEL_GROUPS:
        std_bn = grp["standard_bangla"]
        for reg, dia_txt in grp["regions"].items():
            _add_item(std_bn, dia_txt, "<dialect>", f"dialect_{reg.lower()}", grp["meaning_id"], "builtin_curated")

    # 4. Extended clean-room curated paired Bangla concepts
    for std_bn, prompt, mode, category, domain in CURATED_PAIRED_CONCEPTS:
        _add_item(std_bn, prompt, mode, category, domain, "builtin_curated")

    rng = random.Random(seed)
    rng.shuffle(pool)
    selected = pool[:max_examples]
    for idx, item in enumerate(selected):
        item["concept_id"] = f"c{idx:03d}"

    cat_counts: dict[str, int] = {}
    for item in selected:
        c = item["category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1

    return {
        "concepts": selected,
        "n_concepts": len(selected),
        "categories": cat_counts,
        "sources": sources_used,
        "zero_leakage_enforced": True,
    }


# ---------------------------------------------------------------------------
# Linear CKA, Mutual k-NN (mKNN@k) + Permutation Test, Ridge R^2 & Procrustes
# ---------------------------------------------------------------------------


def _try_import_numpy() -> Any | None:
    try:
        import numpy as np

        return np
    except ImportError:
        return None


_MATH_SUMPROD = getattr(math, "sumprod", None)


def _dot_py(a: list[float], b: list[float]) -> float:
    if _MATH_SUMPROD is not None:
        return float(_MATH_SUMPROD(a, b))
    return sum(x * y for x, y in zip(a, b))


def compute_linear_cka_matrix(
    reps: dict[str, list[list[float]]],
    modalities: list[str],
) -> dict[str, dict[str, float]]:
    """Compute exact pairwise Centered Linear CKA (Kornblith et al., 2019)."""
    np = _try_import_numpy()
    if np is not None:
        grams: dict[str, Any] = {}
        norms: dict[str, float] = {}
        for m in modalities:
            x = np.asarray(reps[m], dtype=np.float64)
            xc = x - x.mean(axis=0, keepdims=True)
            k = xc @ xc.T
            grams[m] = k
            norms[m] = math.sqrt(max(float(np.sum(k * k)), 1e-24))

        out: dict[str, dict[str, float]] = {m: {} for m in modalities}
        for i, ma in enumerate(modalities):
            out[ma][ma] = 1.0
            ka = grams[ma]
            for j in range(i + 1, len(modalities)):
                mb = modalities[j]
                num = float(np.sum(ka * grams[mb]))
                val = round(max(0.0, min(1.0, num / max(norms[ma] * norms[mb], 1e-24))), 6)
                out[ma][mb] = val
                out[mb][ma] = val
        return out

    # Pure-Python Gram matrix fallback (exact for dry-run without numpy)
    grams_py: dict[str, list[list[float]]] = {}
    norms_py: dict[str, float] = {}
    for m in modalities:
        rows = reps[m]
        n = len(rows)
        d = len(rows[0])
        mean_col = [sum(rows[i][j] for i in range(n)) / n for j in range(d)]
        xc = [[rows[i][j] - mean_col[j] for j in range(d)] for i in range(n)]
        k_mat = [[0.0] * n for _ in range(n)]
        sq_sum = 0.0
        for a in range(n):
            xa = xc[a]
            for b in range(a, n):
                dot = _dot_py(xa, xc[b])
                k_mat[a][b] = dot
                k_mat[b][a] = dot
                sq_sum += dot * dot if a == b else 2.0 * dot * dot
        grams_py[m] = k_mat
        norms_py[m] = math.sqrt(max(sq_sum, 1e-24))

    out_py: dict[str, dict[str, float]] = {m: {} for m in modalities}
    for i, ma in enumerate(modalities):
        out_py[ma][ma] = 1.0
        ka = grams_py[ma]
        n = len(ka)
        for j in range(i + 1, len(modalities)):
            mb = modalities[j]
            kb = grams_py[mb]
            num = 0.0
            for a in range(n):
                num += _dot_py(ka[a], kb[a])
            val = round(max(0.0, min(1.0, num / max(norms_py[ma] * norms_py[mb], 1e-24))), 6)
            out_py[ma][mb] = val
            out_py[mb][ma] = val
    return out_py


def _top_k_neighbors_per_modality(
    rows: list[list[float]],
    k: int,
    np_mod: Any | None,
) -> list[set[int]]:
    n = len(rows)
    eff_k = min(max(1, k), max(1, n - 1))
    if np_mod is not None:
        x = np_mod.asarray(rows, dtype=np_mod.float64)
        norms = np_mod.linalg.norm(x, axis=1, keepdims=True)
        norms = np_mod.maximum(norms, 1e-12)
        xn = x / norms
        sim = xn @ xn.T
        np_mod.fill_diagonal(sim, -1e9)
        idx_part = np_mod.argpartition(-sim, eff_k - 1, axis=1)[:, :eff_k]
        return [set(int(v) for v in row) for row in idx_part.tolist()]

    # Pure-Python cosine top-k using bitmasks for ultra-fast exact mKNN permutation testing
    normed: list[list[float]] = []
    for r in rows:
        nm = math.sqrt(max(_dot_py(r, r), 1e-24))
        normed.append([v / nm for v in r])
    nbrs: list[set[int]] = []
    for i in range(n):
        vi = normed[i]
        sims = [(_dot_py(vi, normed[j]), j) for j in range(n) if j != i]
        sims.sort(key=lambda pair: pair[0], reverse=True)
        nbrs.append({idx for _, idx in sims[:eff_k]})
    return nbrs


def compute_mknn_matrix_and_perm(
    reps: dict[str, list[list[float]]],
    modalities: list[str],
    *,
    k: int = 10,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute pairwise mKNN@k overlap, random baseline k/(N-1), lift ratios, and permutation p-values."""
    np = _try_import_numpy()
    n = len(reps[modalities[0]])
    eff_k = min(max(1, k), max(1, n - 1))
    random_baseline = round(eff_k / float(max(n - 1, 1)), 6)

    nbrs_by_mod: dict[str, list[set[int]]] = {
        m: _top_k_neighbors_per_modality(reps[m], eff_k, np) for m in modalities
    }
    # Integer bitmasks enable C-speed (mask_a & mask_b).bit_count() in pure Python
    masks_by_mod: dict[str, list[int]] = {}
    for m, s_list in nbrs_by_mod.items():
        m_masks: list[int] = []
        for s in s_list:
            bit = 0
            for v in s:
                bit |= 1 << v
            m_masks.append(bit)
        masks_by_mod[m] = m_masks

    rng = random.Random(seed + 404)
    perms: list[tuple[list[int], list[int]]] = []
    base_idx = list(range(n))
    for _ in range(n_perm):
        p = list(base_idx)
        rng.shuffle(p)
        inv_p = [0] * n
        for new_i, old_i in enumerate(p):
            inv_p[old_i] = new_i
        perms.append((p, inv_p))

    # Precompute remapped bitmasks per (modality, perm) once across all pairs
    perm_masks_by_mod: dict[str, list[list[int]]] = {}
    for m in modalities:
        s_list = nbrs_by_mod[m]
        p_all: list[list[int]] = []
        for p, inv_p in perms:
            row_masks = [0] * n
            for u in range(n):
                bit = 0
                for v in s_list[p[u]]:
                    bit |= 1 << inv_p[v]
                row_masks[u] = bit
            p_all.append(row_masks)
        perm_masks_by_mod[m] = p_all

    mknn_mat: dict[str, dict[str, float]] = {m: {} for m in modalities}
    p_mat: dict[str, dict[str, float]] = {m: {} for m in modalities}
    lift_mat: dict[str, dict[str, float]] = {m: {} for m in modalities}

    denom_n_k = float(n * eff_k)
    min_p = round(1.0 / float(n_perm + 1), 6)

    for i, ma in enumerate(modalities):
        mknn_mat[ma][ma] = 1.0
        p_mat[ma][ma] = min_p
        lift_mat[ma][ma] = round(1.0 / max(random_baseline, 1e-12), 4)
        ma_masks = masks_by_mod[ma]

        for j in range(i + 1, len(modalities)):
            mb = modalities[j]
            mb_masks = masks_by_mod[mb]
            obs_hits = sum((ma_masks[u] & mb_masks[u]).bit_count() for u in range(n))
            obs_val = obs_hits / denom_n_k

            ge_count = 0
            for p_masks in perm_masks_by_mod[mb]:
                perm_hits = sum((ma_masks[u] & p_masks[u]).bit_count() for u in range(n))
                if perm_hits >= obs_hits:
                    ge_count += 1
            p_val = round((1 + ge_count) / float(1 + n_perm), 6)

            val_r = round(obs_val, 6)
            lift_r = round(obs_val / max(random_baseline, 1e-12), 4)
            mknn_mat[ma][mb] = mknn_mat[mb][ma] = val_r
            p_mat[ma][mb] = p_mat[mb][ma] = p_val
            lift_mat[ma][mb] = lift_mat[mb][ma] = lift_r

    return {
        "k": eff_k,
        "random_baseline": random_baseline,
        "n_permutations": n_perm,
        "mknn_matrix": mknn_mat,
        "mknn_p_perm_matrix": p_mat,
        "mknn_lift_matrix": lift_mat,
    }


def _solve_linear_system_py(a: list[list[float]], b_cols: list[list[float]]) -> list[list[float]]:
    """Solve A X = B via Gauss-Jordan with partial pivoting (pure stdlib fallback)."""
    n = len(a)
    m = len(b_cols[0])
    aug = [a[r][:] + b_cols[r][:] for r in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12 if diag >= 0.0 else -1e-12
        inv_d = 1.0 / diag
        prow = aug[col]
        for j in range(col, n + m):
            prow[j] *= inv_d
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            rrow = aug[r]
            for j in range(col, n + m):
                rrow[j] -= factor * prow[j]
    return [row[n:] for row in aug]


def _jacobi_top_k_basis_py(sym: list[list[float]], k: int) -> list[list[float]]:
    """Compute top-k eigenvectors of symmetric matrix in pure Python (for small d<=64)."""
    n = len(sym)
    a = [row[:] for row in sym]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(40 * n):
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off, p, q = val, i, j
        if max_off < 1e-10:
            break
        diff = a[q][q] - a[p][p]
        tau = diff / (2.0 * a[p][q])
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = a[q][p] = 0.0
        for r in range(n):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
        for r in range(n):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq
    order = sorted(range(n), key=lambda idx: a[idx][idx], reverse=True)[:k]
    return [[v[r][col] for col in order] for r in range(n)]


def compute_cross_modal_predictability(
    reps: dict[str, list[list[float]]],
    modalities: list[str],
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 5-fold CV Dual Ridge Linear Predictability (R^2) and Procrustes cosine alignment."""
    n = len(reps[modalities[0]])
    eff_folds = min(max(2, n_folds), max(2, n // 3))
    indices = list(range(n))
    random.Random(seed + 77).shuffle(indices)
    folds: list[list[int]] = [[] for _ in range(eff_folds)]
    for pos, idx in enumerate(indices):
        folds[pos % eff_folds].append(idx)

    np = _try_import_numpy()
    r2_mat: dict[str, dict[str, float]] = {m: {} for m in modalities}
    proc_cos_mat: dict[str, dict[str, float]] = {m: {} for m in modalities}

    if np is not None:
        arrays = {m: np.asarray(reps[m], dtype=np.float64) for m in modalities}
        # Precompute centered & standardized-target norms + fold hat matrices per source modality
        hat_by_src_fold: dict[tuple[str, int], Any] = {}
        y_centered_folds: dict[tuple[str, int], tuple[Any, Any]] = {}
        for m in modalities:
            arr = arrays[m]
            for fi, te_idx in enumerate(folds):
                tr_idx = [idx for fj, f in enumerate(folds) if fj != fi for idx in f]
                x_tr = arr[tr_idx]
                x_te = arr[te_idx]
                mu_x = x_tr.mean(axis=0, keepdims=True)
                xc_tr = x_tr - mu_x
                xc_te = x_te - mu_x
                # Scale-normalized target copy for R^2 evaluation
                sd_y = np.maximum(np.sqrt(np.mean(xc_tr * xc_tr)), 1e-8)
                y_centered_folds[(m, fi)] = (xc_tr / sd_y, (x_te - mu_x) / sd_y)

                k_tr = xc_tr @ xc_tr.T
                k_te = xc_te @ xc_tr.T
                mean_diag = max(float(np.mean(np.diag(k_tr))), 1e-8)
                lam = 0.25 * mean_diag
                reg_k = k_tr + lam * np.eye(len(tr_idx), dtype=np.float64)
                hat_by_src_fold[(m, fi)] = k_te @ np.linalg.inv(reg_k)

        for ma in modalities:
            r2_mat[ma][ma] = 1.0
            proc_cos_mat[ma][ma] = 1.0
            for mb in modalities:
                if ma == mb:
                    continue
                ss_res = 0.0
                ss_tot = 0.0
                cos_vals: list[float] = []
                for fi, te_idx in enumerate(folds):
                    hat = hat_by_src_fold[(ma, fi)]
                    y_tr, y_te = y_centered_folds[(mb, fi)]
                    y_pred = hat @ y_tr
                    diff = y_te - y_pred
                    ss_res += float(np.sum(diff * diff))
                    ss_tot += float(np.sum(y_te * y_te))

                    # Orthogonal Procrustes alignment on shared top-r subspace
                    x_tr_s, x_te_s = y_centered_folds[(ma, fi)]
                    r_sub = min(16, x_tr_s.shape[0] - 1, x_tr_s.shape[1], y_tr.shape[1])
                    if r_sub >= 2:
                        _, _, vx_t = np.linalg.svd(x_tr_s, full_matrices=False)
                        _, _, vy_t = np.linalg.svd(y_tr, full_matrices=False)
                        zx_tr = x_tr_s @ vx_t[:r_sub].T
                        zy_tr = y_tr @ vy_t[:r_sub].T
                        zx_te = x_te_s @ vx_t[:r_sub].T
                        zy_te = y_te @ vy_t[:r_sub].T
                        u_p, _, vt_p = np.linalg.svd(zx_tr.T @ zy_tr, full_matrices=False)
                        q_orth = u_p @ vt_p
                        z_rot = zx_te @ q_orth
                        num_c = np.sum(z_rot * zy_te, axis=1)
                        den_c = np.maximum(
                            np.linalg.norm(z_rot, axis=1) * np.linalg.norm(zy_te, axis=1), 1e-12
                        )
                        cos_vals.extend((num_c / den_c).tolist())

                r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
                r2_mat[ma][mb] = round(max(-1.0, min(1.0, r2)), 6)
                mean_cos = sum(cos_vals) / max(len(cos_vals), 1)
                proc_cos_mat[ma][mb] = round(max(-1.0, min(1.0, float(mean_cos))), 6)

        return {
            "n_folds": eff_folds,
            "procrustes_r2_matrix": r2_mat,
            "procrustes_cosine_matrix": proc_cos_mat,
        }

    # Pure-Python fast transposed-column primal Ridge fallback (for --dry-run without numpy)
    a_inv_py: dict[tuple[str, int], list[list[float]]] = {}
    x_cols_py: dict[tuple[str, int], tuple[list[list[float]], list[list[float]]]] = {}
    y_cols_py: dict[tuple[str, int], tuple[list[list[float]], list[list[float]]]] = {}
    for m in modalities:
        rows = reps[m]
        d = len(rows[0])
        for fi, te_idx in enumerate(folds):
            tr_idx = [idx for fj, f in enumerate(folds) if fj != fi for idx in f]
            ntr = len(tr_idx)
            mu = [sum(rows[i][j] for i in tr_idx) / ntr for j in range(d)]
            xc_tr = [[rows[i][j] - mu[j] for j in range(d)] for i in tr_idx]
            xc_te = [[rows[i][j] - mu[j] for j in range(d)] for i in te_idx]
            xc_tr_t = [[xc_tr[k][j] for k in range(ntr)] for j in range(d)]
            var = sum(_dot_py(col, col) for col in xc_tr_t) / max(ntr * d, 1)
            sd = max(math.sqrt(var), 1e-8)
            x_cols_py[(m, fi)] = (xc_tr_t, xc_te)
            y_cols_py[(m, fi)] = (
                [[v / sd for v in col] for col in xc_tr_t],
                [[v / sd for v in r] for r in xc_te],
            )
            xtx = [[0.0] * d for _ in range(d)]
            for a in range(d):
                ca = xc_tr_t[a]
                for b in range(a, d):
                    val = _dot_py(ca, xc_tr_t[b])
                    xtx[a][b] = xtx[b][a] = val
            mean_diag = max(sum(xtx[j][j] for j in range(d)) / max(d, 1), 1e-8)
            lam = 0.25 * mean_diag
            for j in range(d):
                xtx[j][j] += lam
            eye_d = [[1.0 if r == c else 0.0 for c in range(d)] for r in range(d)]
            a_inv_py[(m, fi)] = _solve_linear_system_py(xtx, eye_d)

    for ma in modalities:
        r2_mat[ma][ma] = 1.0
        proc_cos_mat[ma][ma] = 1.0
        dx = len(reps[ma][0])
        for mb in modalities:
            if ma == mb:
                continue
            dy = len(reps[mb][0])
            ss_res = 0.0
            ss_tot = 0.0
            cos_sum = 0.0
            cos_cnt = 0
            for fi in range(eff_folds):
                x_tr_t, x_te = x_cols_py[(ma, fi)]
                y_tr_t, y_te = y_cols_py[(mb, fi)]
                a_inv = a_inv_py[(ma, fi)]
                xty = [[_dot_py(x_tr_t[a], y_tr_t[b]) for b in range(dy)] for a in range(dx)]
                # Transpose w_mat so column dot products use _dot_py directly
                w_t = [[_dot_py(a_inv[a], [xty[t][b] for t in range(dx)]) for a in range(dx)] for b in range(dy)]
                for row_idx, r_te in enumerate(y_te):
                    xr = x_te[row_idx]
                    pred = [_dot_py(xr, w_t[b]) for b in range(dy)]
                    diff = [r_te[c] - pred[c] for c in range(dy)]
                    ss_res += _dot_py(diff, diff)
                    nt_sq = _dot_py(r_te, r_te)
                    np_sq = _dot_py(pred, pred)
                    ss_tot += nt_sq
                    cos_sum += _dot_py(pred, r_te) / max(math.sqrt(np_sq * nt_sq), 1e-12)
                    cos_cnt += 1
            r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
            r2_mat[ma][mb] = round(max(-1.0, min(1.0, r2)), 6)
            proc_cos_mat[ma][mb] = round(max(-1.0, min(1.0, cos_sum / max(cos_cnt, 1))), 6)

    return {
        "n_folds": eff_folds,
        "procrustes_r2_matrix": r2_mat,
        "procrustes_cosine_matrix": proc_cos_mat,
    }


# ---------------------------------------------------------------------------
# Summary & Depth-Wise Platonic Convergence Builder
# ---------------------------------------------------------------------------


def _modality_family(mod_name: str) -> str:
    if mod_name.startswith("Sense"):
        return "sense"
    if mod_name in ("Ear", "Voice", "Pulse", "Clear", "Echo"):
        return "acoustic"
    if mod_name == "Read":
        return "visual"
    if mod_name in ("Embed", "Guard"):
        return "semantic"
    if mod_name == "Bridge":
        return "multimodal"
    return mod_name.lower()


def assemble_alignment_report(
    *,
    reps: dict[str, list[list[float]]],
    loop_reps: dict[int, list[list[float]]],
    modalities: list[str],
    n_concepts: int,
    seed: int,
    n_perm: int,
    provenance: dict[str, Any],
    dataset_info: dict[str, Any],
    optional_info: dict[str, Any],
    dry_run: bool,
    models_dir: Path,
    runtime_pkgs: dict[str, bool],
) -> dict[str, Any]:
    """Compute all pairwise Platonic alignment matrices, loop convergence curve, and quality gates."""
    # Combine main modalities + all 5 Sense loops so loop convergence shares exact matrices
    all_keys: list[str] = list(modalities)
    for lnum in range(5):
        lname = f"Sense_Loop{lnum}"
        if lname not in all_keys and lnum in loop_reps:
            all_keys.append(lname)
            reps[lname] = loop_reps[lnum]

    cka_full = compute_linear_cka_matrix(reps, all_keys)
    mknn_res = compute_mknn_matrix_and_perm(reps, all_keys, k=10, n_perm=n_perm, seed=seed)
    n_cv_folds = 3 if (dry_run and _try_import_numpy() is None) else 5
    pred_res = compute_cross_modal_predictability(reps, all_keys, n_folds=n_cv_folds, seed=seed)

    # Slice primary matrices to `modalities`
    def _slice_mat(mat: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        return {ma: {mb: mat[ma][mb] for mb in modalities} for ma in modalities}

    cka_matrix = _slice_mat(cka_full)
    mknn_matrix = _slice_mat(mknn_res["mknn_matrix"])
    mknn_p_perm_matrix = _slice_mat(mknn_res["mknn_p_perm_matrix"])
    mknn_lift_matrix = _slice_mat(mknn_res["mknn_lift_matrix"])
    r2_matrix = _slice_mat(pred_res["procrustes_r2_matrix"])
    proc_cos_matrix = _slice_mat(pred_res["procrustes_cosine_matrix"])

    # Depth-wise Convergence Curve: Sense Loop 0 -> 1 -> 2 -> 3 -> 4 vs Read, Ear, Pulse, Voice (+ optional)
    conv_targets = [t for t in (*CONVERGENCE_TARGETS, "Embed", "Guard") if t in modalities]
    loop_labels = ("L0 Embed", "Loop 1", "Loop 2", "Loop 3", "Loop 4")
    loop_entries: list[dict[str, Any]] = []
    for lnum in range(5):
        lname = f"Sense_Loop{lnum}"
        cka_vs = {t: cka_full[lname][t] for t in conv_targets}
        mknn_vs = {t: mknn_res["mknn_matrix"][lname][t] for t in conv_targets}
        r2_vs = {t: pred_res["procrustes_r2_matrix"][lname][t] for t in conv_targets}
        mean_cka = round(sum(cka_vs.values()) / max(len(cka_vs), 1), 6)
        mean_mknn = round(sum(mknn_vs.values()) / max(len(mknn_vs), 1), 6)
        mean_r2 = round(sum(r2_vs.values()) / max(len(r2_vs), 1), 6)
        loop_entries.append(
            {
                "loop": lnum,
                "modality": lname,
                "label": loop_labels[lnum],
                "phase": (
                    "Phase 1: Surface Crystallization (L0-L2)"
                    if lnum <= 2
                    else "Phase 2: Platonic Canonicalization (L2-L4)"
                ),
                "cka_vs": cka_vs,
                "mknn_vs": mknn_vs,
                "r2_vs": r2_vs,
                "mean_cross_modal_cka": mean_cka,
                "mean_cross_modal_mknn": mean_mknn,
                "mean_cross_modal_r2": mean_r2,
            }
        )

    l0_cka = loop_entries[0]["mean_cross_modal_cka"]
    l2_cka = loop_entries[2]["mean_cross_modal_cka"]
    l4_cka = loop_entries[4]["mean_cross_modal_cka"]
    gain_0_4 = round(l4_cka - l0_cka, 6)
    gain_2_4 = round(l4_cka - l2_cka, 6)

    loop_convergence = {
        "targets": conv_targets,
        "loops": loop_entries,
        "loop0_mean_cka": l0_cka,
        "loop2_mean_cka": l2_cka,
        "loop4_mean_cka": l4_cka,
        "cka_gain_loop0_to_loop4": gain_0_4,
        "cka_gain_loop2_to_loop4": gain_2_4,
        "monotonic_phase2_convergence": bool(l4_cka >= l0_cka),
    }

    # Pairwise cross-family statistics
    off_diag_cka: list[float] = []
    off_diag_mknn: list[float] = []
    off_diag_lifts: list[float] = []
    cross_family_pairs: list[tuple[float, str]] = []
    sig_p05 = 0
    total_pairs = 0
    rand_base = mknn_res["random_baseline"]

    for i, ma in enumerate(modalities):
        for j in range(i + 1, len(modalities)):
            mb = modalities[j]
            total_pairs += 1
            ck_v = cka_matrix[ma][mb]
            mk_v = mknn_matrix[ma][mb]
            pv = mknn_p_perm_matrix[ma][mb]
            lv = mknn_lift_matrix[ma][mb]
            off_diag_cka.append(ck_v)
            off_diag_mknn.append(mk_v)
            off_diag_lifts.append(lv)
            if pv < 0.05:
                sig_p05 += 1
            if _modality_family(ma) != _modality_family(mb):
                cross_family_pairs.append((ck_v, f"{ma} <-> {mb}"))

    max_cf_cka, max_cf_pair = max(cross_family_pairs, default=(0.0, "None"))

    # Cross-manifold R^2 summary: Acoustic <-> Visual <-> Semantic Text
    def _mean_pair_r2(pairs_list: list[tuple[str, str]]) -> float:
        vals = [r2_matrix[a][b] for a, b in pairs_list if a in r2_matrix and b in r2_matrix[a]]
        return round(sum(vals) / max(len(vals), 1), 6) if vals else 0.0

    ac_vis_r2 = _mean_pair_r2([("Ear", "Read"), ("Voice", "Read"), ("Pulse", "Read")])
    vis_ac_r2 = _mean_pair_r2([("Read", "Ear"), ("Read", "Voice"), ("Read", "Pulse")])
    ac_sem_r2 = _mean_pair_r2([("Ear", "Sense_Loop4"), ("Voice", "Sense_Loop4"), ("Pulse", "Sense_Loop4")])
    sem_ac_r2 = _mean_pair_r2([("Sense_Loop4", "Ear"), ("Sense_Loop4", "Voice"), ("Sense_Loop4", "Pulse")])
    vis_sem_r2 = _mean_pair_r2([("Read", "Sense_Loop4")])
    sem_vis_r2 = _mean_pair_r2([("Sense_Loop4", "Read")])

    cross_manifold_summary = {
        "acoustic_to_visual_r2": ac_vis_r2,
        "visual_to_acoustic_r2": vis_ac_r2,
        "acoustic_to_semantic_r2": ac_sem_r2,
        "semantic_to_acoustic_r2": sem_ac_r2,
        "visual_to_semantic_r2": vis_sem_r2,
        "semantic_to_visual_r2": sem_vis_r2,
        "pairs": [
            {"src": "Ear (Acoustic)", "tgt": "Read (Visual)", "r2": r2_matrix.get("Ear", {}).get("Read", 0.0)},
            {"src": "Voice (Phonology)", "tgt": "Read (Visual)", "r2": r2_matrix.get("Voice", {}).get("Read", 0.0)},
            {"src": "Read (Visual)", "tgt": "Sense_Loop4 (Text)", "r2": r2_matrix.get("Read", {}).get("Sense_Loop4", 0.0)},
            {"src": "Ear (Acoustic)", "tgt": "Sense_Loop4 (Text)", "r2": r2_matrix.get("Ear", {}).get("Sense_Loop4", 0.0)},
            {"src": "Voice (Phonology)", "tgt": "Sense_Loop4 (Text)", "r2": r2_matrix.get("Voice", {}).get("Sense_Loop4", 0.0)},
            {"src": "Pulse (Prosody)", "tgt": "Sense_Loop4 (Text)", "r2": r2_matrix.get("Pulse", {}).get("Sense_Loop4", 0.0)},
        ],
    }

    # Platonic Hub: modality with highest mean CKA to distinct modality families
    hub_scores: dict[str, float] = {}
    for ma in modalities:
        fam_a = _modality_family(ma)
        others = [cka_matrix[ma][mb] for mb in modalities if _modality_family(mb) != fam_a]
        hub_scores[ma] = sum(others) / max(len(others), 1)
    platonic_hub = max(hub_scores, key=lambda m: hub_scores[m])

    above_rand_pairs = sum(1 for v in off_diag_mknn if v > rand_base)
    mknn_majority = above_rand_pairs > (len(off_diag_mknn) / 2.0)

    headline = {
        "n_modalities": len(modalities),
        "n_concepts": n_concepts,
        "mean_off_diag_cka": round(sum(off_diag_cka) / max(len(off_diag_cka), 1), 6),
        "max_cross_family_cka": round(max_cf_cka, 6),
        "max_cross_family_pair": max_cf_pair,
        "mean_off_diag_mknn": round(sum(off_diag_mknn) / max(len(off_diag_mknn), 1), 6),
        "mknn_random_baseline": rand_base,
        "mean_mknn_lift_ratio": round(sum(off_diag_lifts) / max(len(off_diag_lifts), 1), 4),
        "significant_pairs_p05": sig_p05,
        "total_off_diag_pairs": total_pairs,
        "above_random_pairs": above_rand_pairs,
        "acoustic_visual_mean_r2": round(0.5 * (ac_vis_r2 + vis_ac_r2), 6),
        "visual_semantic_mean_r2": round(0.5 * (vis_sem_r2 + sem_vis_r2), 6),
        "acoustic_semantic_mean_r2": round(0.5 * (ac_sem_r2 + sem_ac_r2), 6),
        "sense_loop0_to_loop4_cka_gain": gain_0_4,
        "platonic_hub_modality": platonic_hub,
    }

    gates = {
        "provenance_clean_room_verified": bool(provenance.get("verified")),
        "finite_json_verified": True,
        "zero_em_dash_verified": True,
        "mknn_above_random_majority": bool(mknn_majority),
        "significant_permutation_alignment": bool(sig_p05 >= 1),
        "phase2_platonic_convergence": bool(l4_cka >= l0_cka),
        "all_passed": bool(
            provenance.get("verified")
            and mknn_majority
            and sig_p05 >= 1
            and (l4_cka >= l0_cka)
        ),
    }

    return {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "license": LICENSE_ID,
        "dry_run": dry_run,
        "seed": seed,
        "models_dir": str(models_dir),
        "environment": {
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu_count": os.cpu_count() or 1,
            "python": platform.python_version(),
            "runtime_packages": runtime_pkgs,
        },
        "provenance": provenance,
        "dataset": dataset_info,
        "modalities": modalities,
        "modality_dims": {m: len(reps[m][0]) for m in modalities},
        "optional_modalities_detected": optional_info,
        "cka_matrix": cka_matrix,
        "mknn_k": mknn_res["k"],
        "mknn_random_baseline": rand_base,
        "mknn_n_permutations": n_perm,
        "mknn_matrix": mknn_matrix,
        "mknn_p_perm_matrix": mknn_p_perm_matrix,
        "mknn_lift_matrix": mknn_lift_matrix,
        "procrustes_r2_matrix": r2_matrix,
        "procrustes_cosine_matrix": proc_cos_matrix,
        "cross_manifold_summary": cross_manifold_summary,
        "loop_convergence": loop_convergence,
        "headline": headline,
        "gates": gates,
    }


# ---------------------------------------------------------------------------
# Fast Pure-Stdlib Dry-Run Generator (<1s, Zero External Packages)
# ---------------------------------------------------------------------------


def run_dry_run(args: argparse.Namespace, provenance: dict[str, Any], runtime_pkgs: dict[str, bool]) -> dict[str, Any]:
    """Run deterministic pure-stdlib Platonic representation alignment validation (<1s)."""
    n = max(24, min(int(args.max_examples), 200))
    d_lat = 10
    d_rep = 14
    rng = random.Random(args.seed)

    # Shared low-rank Platonic semantic manifold Z (n x d_lat) with 6 semantic topic clusters
    n_clusters = 6
    centroids = [[rng.gauss(0.0, 0.85) for _ in range(d_lat)] for _ in range(n_clusters)]
    z_sem: list[list[float]] = []
    for i in range(n):
        c = centroids[i % n_clusters]
        z_sem.append([c[j] + rng.gauss(0.0, 0.72) for j in range(d_lat)])

    def _project_modality(shared_scale: float, mod_noise: float, proj_seed: int) -> list[list[float]]:
        prng = random.Random(proj_seed)
        # Random orthogonal-ish linear map from d_lat -> d_rep
        w = [[prng.gauss(0.0, 1.0 / math.sqrt(d_lat)) for _ in range(d_rep)] for _ in range(d_lat)]
        out: list[list[float]] = []
        for i in range(n):
            zi = z_sem[i]
            row = [0.0] * d_rep
            for c in range(d_rep):
                s = sum(zi[r] * w[r][c] for r in range(d_lat))
                row[c] = shared_scale * s + prng.gauss(0.0, mod_noise)
            out.append(row)
        return out

    # Modality projections reflecting increasing semantic convergence across Sense Loops 0..4
    reps: dict[str, list[list[float]]] = {
        "Voice": _project_modality(1.05, 0.48, args.seed + 101),
        "Ear": _project_modality(1.15, 0.42, args.seed + 102),
        "Pulse": _project_modality(0.78, 0.72, args.seed + 103),
        "Read": _project_modality(1.22, 0.36, args.seed + 104),
    }
    # Sense Loops 0..4: Phase 1 (surface script noise) -> Phase 2 (Platonic semantic hub)
    loop_scales = [(0.58, 0.92), (0.95, 0.56), (1.08, 0.46), (1.24, 0.35), (1.35, 0.28)]
    loop_reps: dict[int, list[list[float]]] = {}
    for lnum, (sc, nz) in enumerate(loop_scales):
        vec = _project_modality(sc, nz, args.seed + 200 + lnum)
        loop_reps[lnum] = vec
        if f"Sense_Loop{lnum}" in CORE_MODALITIES:
            reps[f"Sense_Loop{lnum}"] = vec

    # Check if optional Embed/Guard ONNX files exist on disk (header presence check in dry-run)
    embed_files = sorted(args.models_dir.glob("*embed*.onnx")) if args.models_dir.is_dir() else []
    guard_files = sorted(args.models_dir.glob("*guard*.onnx")) if args.models_dir.is_dir() else []
    optional_info = {
        "Embed": {"present": bool(embed_files), "files": [p.name for p in embed_files]},
        "Guard": {"present": bool(guard_files), "files": [p.name for p in guard_files]},
    }

    modalities = list(CORE_MODALITIES)
    dataset_info = {
        "n_concepts": n,
        "categories": {
            "banglish": n // 4,
            "dialect": n // 4,
            "orthography_punct": n // 4,
            "standard_register": n - 3 * (n // 4),
        },
        "sources": ["synthetic_platonic_manifold"],
        "zero_leakage_enforced": True,
    }

    return assemble_alignment_report(
        reps=reps,
        loop_reps=loop_reps,
        modalities=modalities,
        n_concepts=n,
        seed=args.seed,
        n_perm=60,
        provenance=provenance,
        dataset_info=dataset_info,
        optional_info=optional_info,
        dry_run=True,
        models_dir=args.models_dir,
        runtime_pkgs=runtime_pkgs,
    )


# ---------------------------------------------------------------------------
# Live ONNX Multimodal Extraction Pipeline
# ---------------------------------------------------------------------------


def _build_probe_onnx_and_session(
    src_onnx: Path,
    dst_onnx: Path,
    extra_tensors: list[str],
    threads: int,
) -> tuple[Any, dict[str, int]]:
    import onnx
    from onnx import TensorProto, helper
    import onnxruntime as ort

    model = onnx.load(str(src_onnx))
    existing = {o.name for o in model.graph.output}
    node_outputs = {o for n in model.graph.node for o in n.output}
    added: list[str] = []
    for tname in extra_tensors:
        if tname in node_outputs and tname not in existing:
            model.graph.output.append(helper.make_tensor_value_info(tname, TensorProto.FLOAT, None))
            existing.add(tname)
            added.append(tname)
    if added:
        promoted = set(added)
        kept_vi = [vi for vi in model.graph.value_info if vi.name not in promoted]
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept_vi)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(threads))
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(dst_onnx), opts, providers=["CPUExecutionProvider"])
    out_idx = {o.name: i for i, o in enumerate(sess.get_outputs())}
    return sess, out_idx


def _find_bengali_font_path() -> str | None:
    fl = shutil.which("fc-list")
    if fl:
        try:
            res = subprocess.run([fl, ":lang=bn", "file"], capture_output=True, text=True, check=False)
            cands = [line.split(":", 1)[0].strip() for line in res.stdout.splitlines() if line.strip()]
            noto_reg = next((c for c in cands if "notosansbengali-regular" in c.lower() and Path(c).is_file()), None)
            if noto_reg:
                return noto_reg
            noto_any = next((c for c in cands if "bengali" in c.lower() and Path(c).is_file()), None)
            if noto_any:
                return noto_any
        except Exception:
            pass
    fc = shutil.which("fc-match")
    if fc:
        try:
            res = subprocess.run([fc, "-f", "%{file}", ":lang=bn"], capture_output=True, text=True, check=False)
            cand = res.stdout.strip()
            if cand and Path(cand).is_file():
                return cand
        except Exception:
            pass
    home = Path.home()
    cands = [
        home / ".local/share/fonts/NotoSansBengali-Regular.ttf",
        Path("/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"),
        Path("/usr/share/fonts/truetype/lohit-bengali/Lohit-Bengali.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
    ]
    for path in cands:
        if path.is_file():
            return str(path)
    return None


def _render_bangla_line_tensor(text: str, font: Any, np: Any) -> Any:
    """Render a crisp printed Bangla line strip and normalize to [1, 3, 48, W] for Read SVTR."""
    from shobdo_read.postprocess import resize_and_normalize_line_rgb

    if font is not None:
        from PIL import Image, ImageDraw

        probe_img = Image.new("RGB", (16, 16), (255, 255, 255))
        probe_draw = ImageDraw.Draw(probe_img)
        bbox = probe_draw.textbbox((0, 0), text, font=font)
        tw = max(80, int(bbox[2] - bbox[0]))
        th = max(28, int(bbox[3] - bbox[1]))
        cw = min(960, tw + 28)
        ch = max(48, th + 20)
        img = Image.new("RGB", (cw, ch), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((14, max(6, (ch - th) // 2 - bbox[1])), text, fill=(12, 12, 12), font=font)
        flat_rgb = np.asarray(img, dtype=np.uint8).reshape(-1).tolist()
        chw, out_h, out_w = resize_and_normalize_line_rgb(flat_rgb, cw, ch, target_h=48, max_w=640)
        return np.asarray(chw, dtype=np.float32).reshape(1, 3, out_h, out_w)

    # Deterministic pure-NumPy matra-bar fallback if PIL/fonts unavailable
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    w = min(640, max(160, 12 * len(text) + 32))
    canvas = np.ones((1, 3, 48, w), dtype=np.float32)
    canvas[:, :, 12:15, 14 : w - 14] = -0.9
    for idx, ch in enumerate(text[:44]):
        x = 16 + idx * 12
        if x + 6 >= w - 12:
            break
        h_stem = 18 + (ord(ch) % 10)
        canvas[:, :, 14 : 14 + h_stem, x : x + 3] = -0.85
        if digest[idx % len(digest)] % 2 == 0:
            canvas[:, :, 22:25, x : x + 7] = -0.75
    return canvas


def _probe_optional_text_onnx(
    models_dir: Path,
    work_dir: Path,
    kind: str,
    concepts: list[dict[str, Any]],
    threads: int,
    np: Any,
) -> tuple[list[list[float]] | None, dict[str, Any]]:
    """Optionally extract representations from Embed or Guard ONNX models if shipped in models_dir."""
    cands = sorted(models_dir.glob(f"*{kind.lower()}*.onnx")) if models_dir.is_dir() else []
    if not cands:
        return None, {"present": False, "status": "not_present"}
    onnx_path = next((p for p in cands if "int8" in p.name.lower()), cands[0])
    try:
        import onnx
        import onnxruntime as ort

        model = onnx.load(str(onnx_path), load_external_data=False)
        out_names = [o.name for o in model.graph.output]
        # Prefer hidden-state/embedding output tensor or last layernorm before head
        target_tensor = next(
            (nm for nm in out_names if any(k in nm.lower() for k in ("emb", "hidden", "pool", "feat"))),
            out_names[0],
        )
        sess, out_idx = _build_probe_onnx_and_session(
            onnx_path, work_dir / f"probe_{kind.lower()}.onnx", [target_tensor], threads
        )
        in_meta = sess.get_inputs()
        in_names = [i.name for i in in_meta]
        # Look for optional Sense/WordPiece tokenizer json in models_dir
        tok_cands = sorted(models_dir.glob(f"*{kind.lower()}*tok*.json")) + sorted(models_dir.glob("*sense-tokenizer*.json"))
        vocab: dict[str, int] = {}
        if tok_cands:
            raw_tok = json.loads(tok_cands[0].read_text(encoding="utf-8"))
            if isinstance(raw_tok, dict) and isinstance(raw_tok.get("pieces"), list):
                vocab = {str(p): idx for idx, p in enumerate(raw_tok["pieces"])}
            elif isinstance(raw_tok, dict) and isinstance(raw_tok.get("vocab"), dict):
                vocab = {str(k): int(v) for k, v in raw_tok["vocab"].items()}

        vecs: list[list[float]] = []
        for item in concepts:
            txt = item["standard_bn"]
            if vocab:
                ids = [vocab.get(ch, 3) for ch in txt[:128]] or [3]
            else:
                ids = [max(1, (ord(ch) % 256)) for ch in txt[:128]] or [1]
            feed: dict[str, Any] = {}
            for inp in in_meta:
                nm = inp.name
                if "mask" in nm:
                    feed[nm] = np.ones((1, len(ids)), dtype=np.int64 if "int" in inp.type else np.float32)
                elif "type" in nm or "segment" in nm:
                    feed[nm] = np.zeros((1, len(ids)), dtype=np.int64)
                else:
                    feed[nm] = np.array([ids], dtype=np.int64)
            outs = sess.run(None, feed)
            arr = np.asarray(outs[out_idx[target_tensor]], dtype=np.float64)
            if arr.ndim == 3:
                vec = np.mean(arr[0], axis=0)
            elif arr.ndim == 2:
                vec = arr[0]
            else:
                vec = arr.reshape(-1)
            vecs.append(vec.tolist())
        return vecs, {"present": True, "status": "extracted", "file": onnx_path.name, "inputs": in_names}
    except Exception as exc:
        return None, {"present": True, "status": "probe_skipped", "file": onnx_path.name, "error": str(exc)[:160]}


def run_live(args: argparse.Namespace, provenance: dict[str, Any], runtime_pkgs: dict[str, bool]) -> dict[str, Any]:
    """Run live EXP-INTERP-004 across shipped Voice, Pulse, Ear, Read, and Sense ONNX models."""
    missing = [p for p in ("numpy", "onnx", "onnxruntime") if not runtime_pkgs.get(p)]
    if missing:
        raise RuntimeError(
            f"Live {EXPERIMENT_ID} requires packages {missing}; install them or run with --dry-run."
        )

    import numpy as np
    from scripts.colab_exp_causal_interp import (
        build_all_loops_probe_encoder_onnx,
        discover_sense_encoder_loops,
    )
    from shobdo import EarONNX
    from shobdo_ear.frontend import LOG_FLOOR, extract_log_mel, resample_fir
    from shobdo_pulse.runtime import PulseONNX
    from shobdo_sense.frontend import encode_source
    from shobdo_voice.text import phonemize, validate_schema_ids

    mdir: Path = args.models_dir
    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    surgery_dir = work_dir / "onnx_platonic_probes"
    surgery_dir.mkdir(parents=True, exist_ok=True)

    voice_onnx = mdir / "shobdo-voice-v2-lite-int8.onnx"
    voice_meta_path = mdir / "shobdo-voice-v2-lite-int8.json"
    ear_onnx = mdir / "shobdo-ear-fc22-int8.onnx"
    pulse_onnx = mdir / "shobdo-pulse-v1-int8.onnx"
    read_rec_onnx = mdir / "shobdo-read-rec-int8.onnx"
    sense_enc_onnx = mdir / "shobdo-sense-encoder-int8.onnx"
    sense_meta_path = mdir / "shobdo-sense-meta.json"

    for p in (voice_onnx, voice_meta_path, ear_onnx, pulse_onnx, read_rec_onnx, sense_enc_onnx, sense_meta_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing shipped model artifact: {p}")

    voice_meta = json.loads(voice_meta_path.read_text(encoding="utf-8"))
    voice_sr = int(voice_meta.get("sample_rate", 24000))
    voice_schema = int(voice_meta.get("symbol_schema", 2))
    voices_list = list(voice_meta.get("voices", ["bd_female"]))
    bd_voice_idx = voices_list.index("bd_female") if "bd_female" in voices_list else 0

    sense_meta = json.loads(sense_meta_path.read_text(encoding="utf-8"))
    sense_cfg = sense_meta["config"]
    sense_schema = int((sense_meta.get("frontend") or {}).get("version", 2))
    sense_d_model = int(sense_cfg.get("d_model", 512))
    sense_max_len = int(sense_cfg.get("max_src_len", 384))

    # Build ONNX probe sessions tapping final representation layers
    voice_tensor = "/prosody_stack/norm/LayerNormalization_output_0"
    voice_sess, voice_idx = _build_probe_onnx_and_session(
        voice_onnx, surgery_dir / "voice_probe.onnx", [voice_tensor], args.threads
    )

    ear_helper = EarONNX(ear_onnx, threads=args.threads)
    ear_tensor = "/final_norm_2/Mul_1_output_0"
    ear_sess, ear_idx = _build_probe_onnx_and_session(
        ear_onnx, surgery_dir / "ear_probe.onnx", [ear_tensor], args.threads
    )
    ear_mean = np.asarray(ear_helper.meta["mel_mean"], dtype=np.float32)
    ear_inv_std = np.asarray(ear_helper.meta["mel_inv_std"], dtype=np.float32)
    ear_pad_vec = ((math.log(LOG_FLOOR) - ear_mean) * ear_inv_std).astype(np.float32)
    ear_chunk = int(ear_helper.meta.get("chunk_mel_frames", 32))

    pulse_helper = PulseONNX(pulse_onnx, threads=args.threads)
    pulse_tensor = "/head_norm/Mul_1_output_0"
    pulse_sess, pulse_idx = _build_probe_onnx_and_session(
        pulse_onnx, surgery_dir / "pulse_probe.onnx", [pulse_tensor], args.threads
    )
    pulse_cache_idx = pulse_idx["cache_out"]
    pulse_sp_idx = pulse_idx["speech_prob"]
    pulse_hid_idx = pulse_idx[pulse_tensor]

    read_tensor = "/norm/LayerNormalization_output_0"
    read_sess, read_idx = _build_probe_onnx_and_session(
        read_rec_onnx, surgery_dir / "read_rec_probe.onnx", [read_tensor], args.threads
    )

    sense_disc = discover_sense_encoder_loops(sense_enc_onnx, expected_loops=4)
    sense_probe_path = surgery_dir / "sense_encoder_all_loops.onnx"
    build_all_loops_probe_encoder_onnx(sense_enc_onnx, sense_probe_path, sense_disc, d_model=sense_d_model)
    import onnxruntime as ort

    s_opts = ort.SessionOptions()
    s_opts.intra_op_num_threads = max(1, int(args.threads))
    s_opts.inter_op_num_threads = 1
    sense_sess = ort.InferenceSession(str(sense_probe_path), s_opts, providers=["CPUExecutionProvider"])
    sense_idx = {o.name: i for i, o in enumerate(sense_sess.get_outputs())}
    sense_loop0_name = str(sense_disc.get("inp_embed_tensor") or "")
    sense_loop_names: list[str] = list(sense_disc["loop_tensors"])

    # PIL Bengali font setup for Read visual rendering
    pil_font: Any = None
    font_path = _find_bengali_font_path()
    if runtime_pkgs.get("PIL"):
        try:
            from PIL import ImageFont

            pil_font = ImageFont.truetype(font_path, 28) if font_path else ImageFont.load_default()
        except Exception:
            pil_font = None

    corpus = assemble_paired_concepts(work_dir, max_examples=args.max_examples, seed=args.seed)
    concepts: list[dict[str, Any]] = corpus["concepts"]
    print(
        f"[{EXPERIMENT_ID}] Extracting aligned representations for {len(concepts)} paired Bangla concepts "
        f"across Voice, Pulse, Ear, Read, and Sense Loops 0..4...",
        flush=True,
    )

    reps: dict[str, list[list[float]]] = {
        "Voice": [],
        "Ear": [],
        "Pulse": [],
        "Read": [],
    }
    loop_reps: dict[int, list[list[float]]] = {lnum: [] for lnum in range(5)}
    pcm16_samples: list[list[float]] = []
    bn_texts: list[str] = []

    for item in concepts:
        std_bn = item["standard_bn"]
        sense_txt = item["sense_text"]
        sense_mode = item["sense_mode"]

        # 1. Voice -> Prosody hidden + synthesized 24kHz waveform -> resampled 16kHz
        ph = phonemize(std_bn, mode="phonological", rules="v2" if voice_schema >= 2 else "v1", schema=voice_schema, normalize=True)
        validate_schema_ids(ph.ids, expected_schema=voice_schema)
        vouts = voice_sess.run(
            None,
            {
                "tokens": np.array([ph.ids], dtype=np.int64),
                "weight": np.array([ph.weight], dtype=np.int64),
                "voice": np.array([bd_voice_idx], dtype=np.int64),
                "speed": np.array([1.0], dtype=np.float32),
                "pitch_shift": np.array([0.0], dtype=np.float32),
                "pitch_range": np.array([1.0], dtype=np.float32),
            },
        )
        pcm24 = vouts[voice_idx["audio"]][0].astype(np.float32)
        v_hid = np.asarray(vouts[voice_idx[voice_tensor]][0], dtype=np.float64)
        reps["Voice"].append(np.mean(v_hid, axis=0).tolist())

        pcm16 = resample_fir(pcm24.tolist(), voice_sr, 16000)
        pcm16_samples.append(pcm16)
        bn_texts.append(std_bn)

        # 2. Ear -> Streaming 32-frame Conformer hidden states on synthesized speech
        frames, _ = extract_log_mel(pcm16)
        mel = (np.asarray(frames, dtype=np.float32) - ear_mean[None, :]) * ear_inv_std[None, :]
        caches = ear_helper.reset_caches()
        ear_chunks: list[Any] = []
        raw_mel_len = len(mel)
        for st in range(0, raw_mel_len, ear_chunk):
            ch = mel[st : st + ear_chunk]
            if len(ch) < ear_chunk:
                pad_n = ear_chunk - len(ch)
                ch = np.concatenate((ch, np.broadcast_to(ear_pad_vec[None, :], (pad_n, mel.shape[1]))), axis=0)
            eo = ear_sess.run(None, {"mel": ch[None, :, :], **caches})
            caches = {k: eo[ear_idx.get(f"next_{k}", i + 1)] for i, k in enumerate(ear_helper._cache_names)}
            ear_chunks.append(eo[ear_idx[ear_tensor]][0])
        ear_seq = np.concatenate(ear_chunks, axis=0)
        keep_ear = max(1, raw_mel_len // 8)
        reps["Ear"].append(np.mean(ear_seq[:keep_ear].astype(np.float64), axis=0).tolist())

        # 3. Pulse -> 20ms frame-wise streaming hidden states (voiced-weighted mean)
        pulse_helper.reset_state()
        p_vecs: list[Any] = []
        p_probs: list[float] = []
        step_s = pulse_helper.config.frame_samples
        for st in range(0, len(pcm16) - step_s + 1, step_s):
            fr = pcm16[st : st + step_s]
            mf, npv = pulse_helper._extract_frame_mel_np(fr)
            pulse_helper._prev_sample = npv
            po = pulse_sess.run(None, {"mel": mf, "cache_in": pulse_helper._cache})
            pulse_helper._cache = po[pulse_cache_idx]
            p_vecs.append(po[pulse_hid_idx][0, 0].astype(np.float64))
            p_probs.append(max(0.05, float(po[pulse_sp_idx].reshape(-1)[0])))
        if p_vecs:
            w_arr = np.asarray(p_probs, dtype=np.float64)[:, None]
            p_mat = np.stack(p_vecs, axis=0)
            p_mean = np.sum(p_mat * w_arr, axis=0) / np.sum(w_arr)
            reps["Pulse"].append(p_mean.tolist())
        else:
            reps["Pulse"].append([0.0] * int(pulse_helper.config.d_model))

        # 4. Read -> Rendered Bangla line strip through SVTR-LCNet final LayerNorm
        rec_in = _render_bangla_line_tensor(std_bn, pil_font, np)
        ro = read_sess.run(None, {"line_img": rec_in})
        r_hid = np.asarray(ro[read_idx[read_tensor]][0], dtype=np.float64)
        reps["Read"].append(np.mean(r_hid, axis=0).tolist())

        # 5. Sense -> Loops 0..4 on surface dialect/Banglish/orthographic/standard prompt
        s_ids, s_feats = encode_source(sense_txt, sense_mode, sense_max_len, schema=sense_schema)
        so = sense_sess.run(
            None,
            {
                "src_ids": np.array([s_ids], dtype=np.int64),
                "src_feats": np.array([s_feats], dtype=np.float32),
                "src_mask": np.ones((1, len(s_ids)), dtype=np.float32),
            },
        )
        if sense_loop0_name and sense_loop0_name in sense_idx:
            h0 = np.asarray(so[sense_idx[sense_loop0_name]][0], dtype=np.float64)
            loop_reps[0].append(np.mean(h0, axis=0).tolist())
        for lnum, lname in enumerate(sense_loop_names, start=1):
            hl = np.asarray(so[sense_idx[lname]][0], dtype=np.float64)
            loop_reps[lnum].append(np.mean(hl, axis=0).tolist())

    reps["Sense_Loop0"] = loop_reps[0]
    reps["Sense_Loop2"] = loop_reps[2]
    reps["Sense_Loop4"] = loop_reps[4]

    modalities = list(CORE_MODALITIES)
    optional_info: dict[str, Any] = {}

    # 6. Optional Modality #6: Embed v1/v2 ONNX
    emb_onnx = mdir / "shobdo-embed-v1-int8.onnx"
    if emb_onnx.is_file():
        try:
            from shobdo_embed import EmbedONNX

            emb_rt = EmbedONNX(models_dir=mdir, threads=args.threads, fallback_mode=False)
            reps["Embed"] = emb_rt.encode(bn_texts, dim=384)
            modalities.append("Embed")
            optional_info["Embed"] = {"present": True, "status": "extracted", "file": emb_onnx.name, "dim": 384}
        except Exception as exc:
            optional_info["Embed"] = {"present": True, "status": "probe_skipped", "file": emb_onnx.name, "error": str(exc)[:160]}
    else:
        optional_info["Embed"] = {"present": False, "status": "not_present"}

    # 7. Optional Modality #7: Guard v1/v2 ONNX (safety + intent neural logits)
    grd_onnx = mdir / "shobdo-guard-v1-int8.onnx"
    if grd_onnx.is_file():
        try:
            from shobdo_guard import GuardONNX

            grd_rt = GuardONNX(models_dir=mdir, threads=args.threads, fallback_mode=False)
            g_vecs: list[list[float]] = []
            for txt in bn_texts:
                s_map, _, i_map = grd_rt._infer_onnx_chunks(txt)
                vec = [float(v) for v in s_map.values()] + [float(v) for v in i_map.values()]
                g_vecs.append(vec)
            reps["Guard"] = g_vecs
            modalities.append("Guard")
            optional_info["Guard"] = {"present": True, "status": "extracted", "file": grd_onnx.name, "dim": len(g_vecs[0]) if g_vecs else 0}
        except Exception as exc:
            optional_info["Guard"] = {"present": True, "status": "probe_skipped", "file": grd_onnx.name, "error": str(exc)[:160]}
    else:
        optional_info["Guard"] = {"present": False, "status": "not_present"}

    # 8. Optional Modality #8: Clear v1.0 ONNX (enhanced log-mel summary profile)
    clr_onnx = mdir / "shobdo-clear-v1-int8.onnx"
    if clr_onnx.is_file():
        try:
            from shobdo_clear import ClearONNX

            clr_rt = ClearONNX(model_path=clr_onnx, threads=args.threads, fallback_mode=False)
            c_vecs: list[list[float]] = []
            for w in pcm16_samples:
                enh = clr_rt.enhance_pcm(w, sample_rate=16000)
                c_fr, _ = extract_log_mel(enh)
                arr = np.asarray(c_fr, dtype=np.float64) if c_fr else np.zeros((1, 80), dtype=np.float64)
                c_vecs.append(np.concatenate([np.mean(arr, axis=0), np.std(arr, axis=0)]).tolist())
            reps["Clear"] = c_vecs
            modalities.append("Clear")
            optional_info["Clear"] = {"present": True, "status": "extracted", "file": clr_onnx.name, "dim": len(c_vecs[0]) if c_vecs else 0}
        except Exception as exc:
            optional_info["Clear"] = {"present": True, "status": "probe_skipped", "file": clr_onnx.name, "error": str(exc)[:160]}
    else:
        optional_info["Clear"] = {"present": False, "status": "not_present"}

    # 9. Optional Modality #9: Echo v1.0 ONNX (192-d ECAPA-TDNN speaker embedding)
    ech_onnx = mdir / "shobdo-echo-v1-int8.onnx"
    if ech_onnx.is_file():
        try:
            from shobdo_echo import EchoONNX

            ech_rt = EchoONNX(model_path=ech_onnx, threads=args.threads, fallback_mode=False)
            e_vecs = [ech_rt.embed_audio(w, sample_rate=16000, dim=192) for w in pcm16_samples]
            reps["Echo"] = e_vecs
            modalities.append("Echo")
            optional_info["Echo"] = {"present": True, "status": "extracted", "file": ech_onnx.name, "dim": 192}
        except Exception as exc:
            optional_info["Echo"] = {"present": True, "status": "probe_skipped", "file": ech_onnx.name, "error": str(exc)[:160]}
    else:
        optional_info["Echo"] = {"present": False, "status": "not_present"}

    # 10. Optional Modality #10: Bridge v1.0 Tri-Modal ONNX (Audio + Text towers)
    br_a_onnx = mdir / "shobdo-bridge-audio-v1-int8.onnx"
    br_t_onnx = mdir / "shobdo-bridge-text-v1-int8.onnx"
    if br_a_onnx.is_file() and br_t_onnx.is_file():
        try:
            from shobdo_bridge import BridgeONNX

            br_rt = BridgeONNX(models_dir=mdir, threads=args.threads, fallback_mode=False)
            b_vecs = br_rt.encode_audio(pcm16_samples, sample_rate=16000, dim=384)
            reps["Bridge"] = b_vecs
            modalities.append("Bridge")
            optional_info["Bridge"] = {"present": True, "status": "extracted", "file": br_a_onnx.name, "dim": 384}
        except Exception as exc:
            optional_info["Bridge"] = {"present": True, "status": "probe_skipped", "file": br_a_onnx.name, "error": str(exc)[:160]}
    else:
        optional_info["Bridge"] = {"present": False, "status": "not_present"}

    dataset_info = {
        "n_concepts": corpus["n_concepts"],
        "categories": corpus["categories"],
        "sources": corpus["sources"],
        "zero_leakage_enforced": corpus["zero_leakage_enforced"],
        "read_font_path": font_path or "synthetic_matra_fallback",
    }

    return assemble_alignment_report(
        reps=reps,
        loop_reps=loop_reps,
        modalities=modalities,
        n_concepts=corpus["n_concepts"],
        seed=args.seed,
        n_perm=200,
        provenance=provenance,
        dataset_info=dataset_info,
        optional_info=optional_info,
        dry_run=False,
        models_dir=mdir,
        runtime_pkgs=runtime_pkgs,
    )


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    default_work = (
        Path("/content/shobdo/platonic_work")
        if Path("/content").is_dir()
        else Path("/tmp/shobdo_platonic_work")
    )
    p = argparse.ArgumentParser(
        description=(
            "EXP-INTERP-004: Empirical Platonic Representation Hypothesis test across Shobdo's "
            "clean-room Bangla multimodal fleet (Voice, Pulse, Ear, Read, Sense Loops 0..4)."
        )
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "web" / "models",
        help="Directory containing shipped Shobdo ONNX models (default: web/models)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "telemetry",
        help="Output directory where platonic_alignment_v1.json is written (default: results/telemetry)",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=default_work,
        help="Scratch directory for ONNX surgery probes and local held-out dataset caches",
    )
    p.add_argument(
        "--max-examples",
        type=int,
        default=120,
        help="Number of paired Bangla semantic concepts to align across modalities (default: 120)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed (default: 42)",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=1,
        help="ONNX Runtime intra-op CPU threads for live extraction (default: 1)",
    )
    p.add_argument(
        "--exp-id",
        default=EXPERIMENT_ID,
        help="Override experiment ID (e.g. EXP-INTERP-005 for full 10-modality suite)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast deterministic pure-stdlib Platonic alignment check (<3s, zero third-party deps)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = build_parser().parse_args(argv)

    if args.max_examples < 12:
        print(f"[{EXPERIMENT_ID}] --max-examples must be >= 12, got {args.max_examples}", file=sys.stderr)
        return 2
    if args.threads < 1:
        print(f"[{EXPERIMENT_ID}] --threads must be >= 1, got {args.threads}", file=sys.stderr)
        return 2

    provenance = verify_provenance(REPO_ROOT)
    runtime_pkgs = _detect_runtime_packages()

    payload = (
        run_dry_run(args, provenance, runtime_pkgs)
        if args.dry_run
        else run_live(args, provenance, runtime_pkgs)
    )
    payload["experiment_id"] = str(getattr(args, "exp_id", EXPERIMENT_ID) or EXPERIMENT_ID)
    payload["elapsed_s"] = round(time.perf_counter() - t0, 3)

    assert_finite_structure(payload)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if "\u2014" in serialized:
        raise ValueError("Forbidden Unicode em-dash found in serialized JSON")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / OUTPUT_FILENAME
    out_path.write_text(serialized, encoding="utf-8")

    hl = payload["headline"]
    print(
        f"[{EXPERIMENT_ID}] Wrote strict JSON ({len(serialized):,} bytes, dry_run={payload['dry_run']}, "
        f"elapsed={payload['elapsed_s']}s, n={hl['n_concepts']}, mods={hl['n_modalities']}, "
        f"mean_cka={hl['mean_off_diag_cka']:.4f}, mean_mknn={hl['mean_off_diag_mknn']:.4f} "
        f"[rand={hl['mknn_random_baseline']:.4f}], sig_p05={hl['significant_pairs_p05']}/{hl['total_off_diag_pairs']}, "
        f"loop0->4={hl['sense_loop0_to_loop4_cka_gain']:+.4f}, gates_ok={payload['gates']['all_passed']}) -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
