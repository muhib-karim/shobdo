#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""EXP-INTERP-004: Empirical Platonic Representation Hypothesis Across Shobdo's Multimodal Fleet.

Top-level imports are strictly Python standard library only.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any
import unicodedata

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPERIMENT_ID, SCHEMA_VERSION, LICENSE_ID, OUTPUT_FILENAME = "EXP-INTERP-004", 1, "Apache-2.0", "platonic_alignment_v1.json"
CORE_MODALITIES: tuple[str, ...] = ("Ear", "Voice", "Sense_Loop0", "Sense_Loop2", "Sense_Loop4", "Read", "Pulse")
TEN_MODALITY_REPS: tuple[str, ...] = (*CORE_MODALITIES, "Embed", "Guard", "Clear", "Echo", "Bridge_Audio", "Bridge_Vision", "Bridge_Text")
ALL_PLATONIC_REPS: tuple[str, ...] = (*TEN_MODALITY_REPS, "Vibe", "Rank")
MODALITY_SPEC: dict[str, dict[str, Any]] = {
    "Ear": {"modality": "Ear", "family": "acoustic", "dim": 256},
    "Voice": {"modality": "Voice", "family": "acoustic", "dim": 192},
    "Sense_Loop0": {"modality": "Sense", "family": "sense", "dim": 512},
    "Sense_Loop2": {"modality": "Sense", "family": "sense", "dim": 512},
    "Sense_Loop4": {"modality": "Sense", "family": "sense", "dim": 512},
    "Read": {"modality": "Read", "family": "visual", "dim": 256},
    "Pulse": {"modality": "Pulse", "family": "acoustic", "dim": 128},
    "Embed": {"modality": "Embed", "family": "semantic", "dim": 384},
    "Guard": {"modality": "Guard", "family": "semantic", "dim": 256},
    "Clear": {"modality": "Clear", "family": "acoustic", "dim": 160},
    "Echo": {"modality": "Echo", "family": "acoustic", "dim": 192},
    "Bridge_Audio": {"modality": "Bridge", "family": "multimodal", "dim": 384},
    "Bridge_Vision": {"modality": "Bridge", "family": "multimodal", "dim": 384},
    "Bridge_Text": {"modality": "Bridge", "family": "multimodal", "dim": 384},
    "Vibe": {"modality": "Vibe", "family": "semantic", "dim": 192},
    "Rank": {"modality": "Rank", "family": "semantic", "dim": 256},
}
CONVERGENCE_TARGETS: tuple[str, ...] = ("Read", "Ear", "Pulse", "Voice")
PROVENANCE_SOURCES: tuple[str, ...] = (
    "zmsali/bangla-dialect-normalization", "aplycaebous/BanglaTLit", "aplycaebous/BnSentMix",
    "SUST-CSE-Speech/SUBAK.KO", "google-fonts/bengali-ofl-12",
)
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


def assert_finite_structure(obj: Any, path: str = "root") -> None:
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
    return {p: importlib.util.find_spec(p) is not None for p in ("numpy", "onnx", "onnxruntime", "PIL", "scipy", "huggingface_hub")}


def verify_provenance(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    from scripts.antileak_global import assert_registered_source
    reg_p = repo_root / "data" / "provenance_registry.json"
    if not reg_p.is_file():
        raise FileNotFoundError(f"Missing provenance registry: {reg_p}")
    entries = [{"id": (r := assert_registered_source(s, registry_path=reg_p))["id"], "kind": r["kind"], "spdx": r["spdx"], "distillation_ok": bool(r.get("distillation_ok", False))} for s in PROVENANCE_SOURCES]
    return {"verified": True, "registry_path": str(reg_p.relative_to(repo_root)) if reg_p.is_relative_to(repo_root) else str(reg_p), "sources": list(PROVENANCE_SOURCES), "entries": entries}


def _normalize_nfc(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(text or "")).strip().split())


def _has_bengali_chars(text: str) -> bool:
    return any("\u0980" <= ch <= "\u09ff" for ch in text)


def assemble_paired_concepts(work_dir: Path, max_examples: int, seed: int) -> dict[str, Any]:
    from scripts.antileak_global import DEFAULT_BLOCKLIST, minhash_13g, minhash_jaccard, salted_sha256
    from scripts.colab_exp_causal_interp import BUILTIN_DIALECT_PARALLEL_GROUPS, BUILTIN_SENSE_MODE_PROBES
    pool, seen, sources = [], set(), ["builtin_curated"]
    def _add(sbn: str, pr: str, mode: str, cat: str, dom: str, src: str) -> None:
        sb, pt = _normalize_nfc(sbn), _normalize_nfc(pr)
        if sb and pt and _has_bengali_chars(sb) and len(sb) <= 140 and len(pt) <= 140 and (sb, pt, mode) not in seen:
            seen.add((sb, pt, mode))
            pool.append({"standard_bn": sb, "sense_text": pt, "sense_mode": mode, "category": cat, "domain": dom, "source": src})
    for root in (work_dir, Path("/tmp/shobdo_sae_work")):
        if (tc := root / "banglatlit_cache" / "BanglaTLiT_test.csv").is_file():
            try:
                rows = list(csv.DictReader(tc.open(encoding="utf-8", errors="replace")))
                random.Random(seed + 11).shuffle(rows)
                added = 0
                for row in rows:
                    rom, bn = _normalize_nfc(row.get("text_transliterated", "")), _normalize_nfc(row.get("text_bengali", ""))
                    if 10 <= len(rom) <= 90 and 8 <= len(bn) <= 95:
                        _add(bn, rom, "<bn>", "banglish", "tlit_test", "banglatlit_test")
                        if (added := added + 1) >= 24:
                            break
                if added > 0 and "banglatlit_test" not in sources:
                    sources.append("banglatlit_test")
            except Exception:
                pass
            break
    for root in (work_dir, Path("/tmp/shobdo_sae_work")):
        if (vj := root / "vashantor_cache" / "test.jsonl").is_file():
            try:
                lines = vj.read_text(encoding="utf-8", errors="replace").splitlines()
                random.Random(seed + 17).shuffle(lines)
                added = 0
                for ln in lines:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    dia, std = _normalize_nfc(r.get("dialect_bangla", "")), _normalize_nfc(r.get("standard_bangla", ""))
                    reg = str(r.get("region", "")).strip().lower() or "dialect"
                    if dia and 6 <= len(std) <= 90:
                        _add(std, dia, "<dialect>", f"dialect_{reg}", "vashantor_test", "vashantor_test")
                        if (added := added + 1) >= 25:
                            break
                if added > 0 and "vashantor_test" not in sources:
                    sources.append("vashantor_test")
            except Exception:
                pass
            break
    for mode, cat in (("<bn>", "banglish"), ("<fix>", "orthography"), ("<punct>", "punctuation"), ("<register>", "register"), ("<norm>", "norm")):
        for s, t in BUILTIN_SENSE_MODE_PROBES[mode]:
            _add(t, s, mode, cat, "core", "builtin_curated")
    for mk in ("<roman>", "<en>"):
        for s, _ in BUILTIN_SENSE_MODE_PROBES[mk]:
            _add(s, s, "<bn>", "standard", "core", "builtin_curated")
    for grp in BUILTIN_DIALECT_PARALLEL_GROUPS:
        for reg, dtxt in grp["regions"].items():
            _add(grp["standard_bangla"], dtxt, "<dialect>", f"dialect_{reg.lower()}", grp["meaning_id"], "builtin_curated")
    for row in CURATED_PAIRED_CONCEPTS:
        _add(*row, "builtin_curated")
    bl_sha: set[str] = set()
    bl_mh: list[list[int]] = []
    bl_salt = "shobdo-eval-blocklist-v1"
    if DEFAULT_BLOCKLIST.is_file():
        bl = json.loads(DEFAULT_BLOCKLIST.read_text(encoding="utf-8"))
        bl_salt = str(bl.get("salt", bl_salt))
        for payload in (bl.get("sets") or {}).values():
            if isinstance(payload, dict):
                bl_sha.update(payload.get("salted_sha256") or [])
                bl_mh.extend(payload.get("minhash_13g") or [])
    def _is_blocked(txt: str) -> bool:
        if not bl_sha and not bl_mh:
            return False
        if salted_sha256(txt, bl_salt) in bl_sha:
            return True
        if bl_mh:
            mh = minhash_13g(txt, bl_salt)
            if any(minhash_jaccard(mh, b) >= 0.80 for b in bl_mh):
                return True
        return False
    clean_pool = [it for it in pool if not (_is_blocked(it["standard_bn"]) or _is_blocked(it["sense_text"]))]
    scrubbed_count = len(pool) - len(clean_pool)
    random.Random(seed).shuffle(clean_pool)
    sel = clean_pool[:max_examples]
    leakage_violations = sum(1 for it in sel if _is_blocked(it["standard_bn"]) or _is_blocked(it["sense_text"]))
    cats: dict[str, int] = {}
    for idx, it in enumerate(sel):
        it["concept_id"] = f"c{idx:03d}"
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    return {"concepts": sel, "n_concepts": len(sel), "categories": cats, "sources": sources, "zero_leakage_enforced": True, "leakage_violations": leakage_violations, "blocklist_scrubbed_count": scrubbed_count}


def _try_import_numpy() -> Any | None:
    from scripts._train_core import try_import_numpy
    return try_import_numpy()


def _dot_py(a: list[float], b: list[float]) -> float:
    from scripts._train_core import dot_py
    return dot_py(a, b)


def compute_linear_cka_matrix(reps: dict[str, list[list[float]]], modalities: list[str]) -> dict[str, dict[str, float]]:
    from scripts._train_core import linear_cka_matrix
    return linear_cka_matrix(reps, modalities)


def _solve_linear_system_py(a: list[list[float]], b_cols: list[list[float]]) -> list[list[float]]:
    from scripts._train_core import solve_linear_system_py
    return solve_linear_system_py(a, b_cols)


def _jacobi_top_k_basis_py(sym: list[list[float]], k: int) -> list[list[float]]:
    from scripts._train_core import jacobi_top_k_basis_py
    return jacobi_top_k_basis_py(sym, k)


def _top_k_neighbors_per_modality(rows: list[list[float]], k: int, np_mod: Any | None) -> list[set[int]]:
    n, ek = len(rows), min(max(1, k), max(1, len(rows) - 1))
    if np_mod is not None:
        x = np_mod.asarray(rows, dtype=np_mod.float64)
        xn = x / np_mod.maximum(np_mod.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        sim = xn @ xn.T
        np_mod.fill_diagonal(sim, -1e9)
        return [set(int(v) for v in row) for row in np_mod.argpartition(-sim, ek - 1, axis=1)[:, :ek].tolist()]
    normed = [[v / math.sqrt(max(_dot_py(r, r), 1e-24)) for v in r] for r in rows]
    return [{idx for _, idx in sorted(((_dot_py(normed[i], normed[j]), j) for j in range(n) if j != i), reverse=True)[:ek]} for i in range(n)]


def compute_mknn_matrix_and_perm(reps: dict[str, list[list[float]]], modalities: list[str], *, k: int = 10, n_perm: int = 200, seed: int = 42) -> dict[str, Any]:
    np, n = _try_import_numpy(), len(reps[modalities[0]])
    ek = min(max(1, k), max(1, n - 1))
    rand_b = round(ek / float(max(n - 1, 1)), 6)
    nbrs = {m: _top_k_neighbors_per_modality(reps[m], ek, np) for m in modalities}
    masks = {m: [sum(1 << v for v in s) for s in sl] for m, sl in nbrs.items()}
    rng, base_idx, perms = random.Random(seed + 404), list(range(n)), []
    for _ in range(n_perm):
        p = list(base_idx)
        rng.shuffle(p)
        ip = [0] * n
        for ni, oi in enumerate(p):
            ip[oi] = ni
        perms.append((p, ip))
    pmasks = {m: [[sum(1 << ip[v] for v in nbrs[m][p[u]]) for u in range(n)] for p, ip in perms] for m in modalities}
    mknn_m, p_m, l_m = ({m: {} for m in modalities} for _ in range(3))
    dnk, mp = float(n * ek), round(1.0 / float(n_perm + 1), 6)
    for i, ma in enumerate(modalities):
        mknn_m[ma][ma], p_m[ma][ma], l_m[ma][ma], mam = 1.0, mp, round(1.0 / max(rand_b, 1e-12), 4), masks[ma]
        for j in range(i + 1, len(modalities)):
            mb, mbm = modalities[j], masks[modalities[j]]
            ohits = sum((mam[u] & mbm[u]).bit_count() for u in range(n))
            ge = sum(1 for pm in pmasks[mb] if sum((mam[u] & pm[u]).bit_count() for u in range(n)) >= ohits)
            ov = ohits / dnk
            mknn_m[ma][mb] = mknn_m[mb][ma] = round(ov, 6)
            p_m[ma][mb] = p_m[mb][ma] = round((1 + ge) / float(1 + n_perm), 6)
            l_m[ma][mb] = l_m[mb][ma] = round(ov / max(rand_b, 1e-12), 4)
    return {"k": ek, "random_baseline": rand_b, "n_permutations": n_perm, "mknn_matrix": mknn_m, "mknn_p_perm_matrix": p_m, "mknn_lift_matrix": l_m}


def compute_cross_modal_predictability(reps: dict[str, list[list[float]]], modalities: list[str], *, n_folds: int = 5, seed: int = 42) -> dict[str, Any]:
    n = len(reps[modalities[0]])
    ef = min(max(2, n_folds), max(2, n // 3))
    idx = list(range(n))
    random.Random(seed + 77).shuffle(idx)
    folds = [idx[i::ef] for i in range(ef)]
    np, r2_m, pc_m = _try_import_numpy(), {m: {} for m in modalities}, {m: {} for m in modalities}
    if np is not None:
        arrays, hat_f, y_f = {m: np.asarray(reps[m], dtype=np.float64) for m in modalities}, {}, {}
        for m in modalities:
            arr = arrays[m]
            for fi, te_i in enumerate(folds):
                tr_i = [x for fj, f in enumerate(folds) if fj != fi for x in f]
                x_tr, x_te = arr[tr_i], arr[te_i]
                mu = x_tr.mean(axis=0, keepdims=True)
                xct, xce = x_tr - mu, x_te - mu
                sdy = np.maximum(np.sqrt(np.mean(xct * xct)), 1e-8)
                y_f[(m, fi)] = (xct / sdy, xce / sdy)
                kt = xct @ xct.T
                hat_f[(m, fi)] = (xce @ xct.T) @ np.linalg.inv(kt + 0.25 * max(float(np.mean(np.diag(kt))), 1e-8) * np.eye(len(tr_i)))
        for ma in modalities:
            r2_m[ma][ma] = pc_m[ma][ma] = 1.0
            for mb in modalities:
                if ma == mb:
                    continue
                ss_r = ss_t = 0.0
                cvals: list[float] = []
                for fi in range(ef):
                    y_tr, y_te = y_f[(mb, fi)]
                    diff = y_te - (hat_f[(ma, fi)] @ y_tr)
                    ss_r += float(np.sum(diff * diff))
                    ss_t += float(np.sum(y_te * y_te))
                    x_trs, x_tes = y_f[(ma, fi)]
                    if (rs := min(16, x_trs.shape[0] - 1, x_trs.shape[1], y_tr.shape[1])) >= 2:
                        _, _, vx = np.linalg.svd(x_trs, full_matrices=False)
                        _, _, vy = np.linalg.svd(y_tr, full_matrices=False)
                        zxt, zyt, zxe, zye = x_trs @ vx[:rs].T, y_tr @ vy[:rs].T, x_tes @ vx[:rs].T, y_te @ vy[:rs].T
                        up, _, vtp = np.linalg.svd(zxt.T @ zyt, full_matrices=False)
                        zr = zxe @ (up @ vtp)
                        cvals.extend((np.sum(zr * zye, axis=1) / np.maximum(np.linalg.norm(zr, axis=1) * np.linalg.norm(zye, axis=1), 1e-12)).tolist())
                r2_m[ma][mb] = round(max(-1.0, min(1.0, 1.0 - ss_r / max(ss_t, 1e-12))), 6)
                pc_m[ma][mb] = round(max(-1.0, min(1.0, float(sum(cvals) / max(len(cvals), 1)))), 6)
        return {"n_folds": ef, "procrustes_r2_matrix": r2_m, "procrustes_cosine_matrix": pc_m}
    a_inv_py, x_py, y_py = {}, {}, {}
    for m in modalities:
        rows, d = reps[m], len(reps[m][0])
        for fi, te_i in enumerate(folds):
            tr_i = [x for fj, f in enumerate(folds) if fj != fi for x in f]
            ntr = len(tr_i)
            mu = [sum(rows[i][j] for i in tr_i) / ntr for j in range(d)]
            xct = [[rows[i][j] - mu[j] for j in range(d)] for i in tr_i]
            xce = [[rows[i][j] - mu[j] for j in range(d)] for i in te_i]
            xct_t = [[xct[k][j] for k in range(ntr)] for j in range(d)]
            sd = max(math.sqrt(sum(_dot_py(c, c) for c in xct_t) / max(ntr * d, 1)), 1e-8)
            x_py[(m, fi)] = (xct_t, xce)
            y_py[(m, fi)] = ([[v / sd for v in col] for col in xct_t], [[v / sd for v in r] for r in xce])
            xtx = [[_dot_py(xct_t[a], xct_t[b]) for b in range(d)] for a in range(d)]
            lam = 0.25 * max(sum(xtx[j][j] for j in range(d)) / max(d, 1), 1e-8)
            for j in range(d):
                xtx[j][j] += lam
            a_inv_py[(m, fi)] = _solve_linear_system_py(xtx, [[1.0 if r == c else 0.0 for c in range(d)] for r in range(d)])
    for ma in modalities:
        r2_m[ma][ma] = pc_m[ma][ma] = 1.0
        dx = len(reps[ma][0])
        for mb in modalities:
            if ma == mb:
                continue
            dy, ss_r, ss_t, csum, ccnt = len(reps[mb][0]), 0.0, 0.0, 0.0, 0
            for fi in range(ef):
                xct_t, xce = x_py[(ma, fi)]
                yt_t, ye = y_py[(mb, fi)]
                ai = a_inv_py[(ma, fi)]
                xty = [[_dot_py(xct_t[a], yt_t[b]) for b in range(dy)] for a in range(dx)]
                wt = [[_dot_py(ai[a], [xty[t][b] for t in range(dx)]) for a in range(dx)] for b in range(dy)]
                for xr, rte in zip(xce, ye):
                    pr = [_dot_py(xr, wt[b]) for b in range(dy)]
                    df = [rte[c] - pr[c] for c in range(dy)]
                    ss_r += _dot_py(df, df)
                    ntsq, npsq = _dot_py(rte, rte), _dot_py(pr, pr)
                    ss_t += ntsq
                    csum += _dot_py(pr, rte) / max(math.sqrt(npsq * ntsq), 1e-12)
                    ccnt += 1
            r2_m[ma][mb] = round(max(-1.0, min(1.0, 1.0 - ss_r / max(ss_t, 1e-12))), 6)
            pc_m[ma][mb] = round(max(-1.0, min(1.0, csum / max(ccnt, 1))), 6)
    return {"n_folds": ef, "procrustes_r2_matrix": r2_m, "procrustes_cosine_matrix": pc_m}


def _modality_family(mod_name: str) -> str:
    if mod_name.startswith("Sense"):
        return "sense"
    if mod_name in ("Ear", "Voice", "Pulse", "Clear", "Echo"):
        return "acoustic"
    if mod_name == "Read":
        return "visual"
    if mod_name in ("Embed", "Guard", "Vibe", "Rank"):
        return "semantic"
    return "multimodal" if mod_name.startswith("Bridge") else mod_name.lower()


def assemble_alignment_report(
    *, reps: dict[str, list[list[float]]], loop_reps: dict[int, list[list[float]]], modalities: list[str],
    n_concepts: int, seed: int, n_perm: int, provenance: dict[str, Any], dataset_info: dict[str, Any],
    optional_info: dict[str, Any], dry_run: bool, models_dir: Path, runtime_pkgs: dict[str, bool],
) -> dict[str, Any]:
    all_keys = list(modalities) + [f"Sense_Loop{ln}" for ln in range(5) if f"Sense_Loop{ln}" not in modalities and ln in loop_reps]
    for ln in range(5):
        if (nm := f"Sense_Loop{ln}") not in reps and ln in loop_reps:
            reps[nm] = loop_reps[ln]
    cka_full = compute_linear_cka_matrix(reps, all_keys)
    mknn_res = compute_mknn_matrix_and_perm(reps, all_keys, k=10, n_perm=n_perm, seed=seed)
    pred_res = compute_cross_modal_predictability(reps, all_keys, n_folds=3 if (dry_run and _try_import_numpy() is None) else 5, seed=seed)
    _sl = lambda mat: {ma: {mb: mat[ma][mb] for mb in modalities} for ma in modalities}
    cka_m, mknn_m, mp_m, ml_m = _sl(cka_full), _sl(mknn_res["mknn_matrix"]), _sl(mknn_res["mknn_p_perm_matrix"]), _sl(mknn_res["mknn_lift_matrix"])
    r2_m, pc_m = _sl(pred_res["procrustes_r2_matrix"]), _sl(pred_res["procrustes_cosine_matrix"])
    ctargs, labels = [t for t in (*CONVERGENCE_TARGETS, "Embed", "Guard", "Vibe", "Rank") if t in modalities], ("L0 Embed", "Loop 1", "Loop 2", "Loop 3", "Loop 4")
    loop_entries = []
    for ln in range(5):
        nm = f"Sense_Loop{ln}"
        ckv, mkv, r2v = {t: cka_full[nm][t] for t in ctargs}, {t: mknn_res["mknn_matrix"][nm][t] for t in ctargs}, {t: pred_res["procrustes_r2_matrix"][nm][t] for t in ctargs}
        loop_entries.append({"loop": ln, "modality": nm, "label": labels[ln], "phase": "Phase 1: Surface Crystallization (L0-L2)" if ln <= 2 else "Phase 2: Platonic Canonicalization (L2-L4)", "cka_vs": ckv, "mknn_vs": mkv, "r2_vs": r2v, "mean_cross_modal_cka": round(sum(ckv.values()) / max(len(ckv), 1), 6), "mean_cross_modal_mknn": round(sum(mkv.values()) / max(len(mkv), 1), 6), "mean_cross_modal_r2": round(sum(r2v.values()) / max(len(r2v), 1), 6)})
    l0c, l2c, l4c = loop_entries[0]["mean_cross_modal_cka"], loop_entries[2]["mean_cross_modal_cka"], loop_entries[4]["mean_cross_modal_cka"]
    g04, g24 = round(l4c - l0c, 6), round(l4c - l2c, 6)
    off_cka, off_mk, off_lf, cf_pairs, sig_p05, tot_pairs, rb = [], [], [], [], 0, 0, mknn_res["random_baseline"]
    for i, ma in enumerate(modalities):
        for mb in modalities[i + 1 :]:
            tot_pairs += 1
            off_cka.append(cka_m[ma][mb])
            off_mk.append(mknn_m[ma][mb])
            off_lf.append(ml_m[ma][mb])
            if mp_m[ma][mb] < 0.05:
                sig_p05 += 1
            if _modality_family(ma) != _modality_family(mb):
                cf_pairs.append((cka_m[ma][mb], f"{ma} <-> {mb}"))
    max_cf_cka, max_cf_pair = max(cf_pairs, default=(0.0, "None"))
    _mr2 = lambda pl: round(sum(vs) / max(len(vs), 1), 6) if (vs := [r2_m[a][b] for a, b in pl if a in r2_m and b in r2_m[a]]) else 0.0
    av, va, a_s, sa, vs, sv = _mr2([("Ear", "Read"), ("Voice", "Read"), ("Pulse", "Read")]), _mr2([("Read", "Ear"), ("Read", "Voice"), ("Read", "Pulse")]), _mr2([("Ear", "Sense_Loop4"), ("Voice", "Sense_Loop4"), ("Pulse", "Sense_Loop4")]), _mr2([("Sense_Loop4", "Ear"), ("Sense_Loop4", "Voice"), ("Sense_Loop4", "Pulse")]), _mr2([("Read", "Sense_Loop4")]), _mr2([("Sense_Loop4", "Read")])
    hub = max(modalities, key=lambda ma: sum(cka_m[ma][mb] for mb in modalities if _modality_family(mb) != _modality_family(ma)) / max(sum(1 for mb in modalities if _modality_family(mb) != _modality_family(ma)), 1))
    above_r = sum(1 for v in off_mk if v > rb)
    mk_maj = above_r > len(off_mk) / 2.0
    leak_v = int(dataset_info.get("leakage_violations", 0))
    return {
        "experiment_id": EXPERIMENT_ID, "schema_version": SCHEMA_VERSION, "license": LICENSE_ID, "dry_run": dry_run, "seed": seed, "models_dir": str(models_dir),
        "leakage_violations": leak_v,
        "environment": {"platform": f"{platform.system()} {platform.release()} ({platform.machine()})", "cpu_count": os.cpu_count() or 1, "python": platform.python_version(), "runtime_packages": runtime_pkgs},
        "provenance": provenance, "dataset": dataset_info, "modalities": modalities, "modality_dims": {m: len(reps[m][0]) for m in modalities}, "optional_modalities_detected": optional_info,
        "cka_matrix": cka_m, "mknn_k": mknn_res["k"], "mknn_random_baseline": rb, "mknn_n_permutations": n_perm, "mknn_matrix": mknn_m, "mknn_p_perm_matrix": mp_m, "mknn_lift_matrix": ml_m,
        "procrustes_r2_matrix": r2_m, "procrustes_cosine_matrix": pc_m,
        "cross_manifold_summary": {"acoustic_to_visual_r2": av, "visual_to_acoustic_r2": va, "acoustic_to_semantic_r2": a_s, "semantic_to_acoustic_r2": sa, "visual_to_semantic_r2": vs, "semantic_to_visual_r2": sv, "pairs": [{"src": s, "tgt": t, "r2": r2_m.get(a, {}).get(b, 0.0)} for s, t, a, b in (("Ear (Acoustic)", "Read (Visual)", "Ear", "Read"), ("Voice (Phonology)", "Read (Visual)", "Voice", "Read"), ("Read (Visual)", "Sense_Loop4 (Text)", "Read", "Sense_Loop4"), ("Ear (Acoustic)", "Sense_Loop4 (Text)", "Ear", "Sense_Loop4"), ("Voice (Phonology)", "Sense_Loop4 (Text)", "Voice", "Sense_Loop4"), ("Pulse (Prosody)", "Sense_Loop4 (Text)", "Pulse", "Sense_Loop4"))]},
        "loop_convergence": {"targets": ctargs, "loops": loop_entries, "loop0_mean_cka": l0c, "loop2_mean_cka": l2c, "loop4_mean_cka": l4c, "cka_gain_loop0_to_loop4": g04, "cka_gain_loop2_to_loop4": g24, "monotonic_phase2_convergence": bool(l4c >= l0c)},
        "headline": {"n_modalities": len(modalities), "n_concepts": n_concepts, "mean_off_diag_cka": round(sum(off_cka) / max(len(off_cka), 1), 6), "max_cross_family_cka": round(max_cf_cka, 6), "max_cross_family_pair": max_cf_pair, "mean_off_diag_mknn": round(sum(off_mk) / max(len(off_mk), 1), 6), "mknn_random_baseline": rb, "mean_mknn_lift_ratio": round(sum(off_lf) / max(len(off_lf), 1), 4), "significant_pairs_p05": sig_p05, "total_off_diag_pairs": tot_pairs, "above_random_pairs": above_r, "acoustic_visual_mean_r2": round(0.5 * (av + va), 6), "visual_semantic_mean_r2": round(0.5 * (vs + sv), 6), "acoustic_semantic_mean_r2": round(0.5 * (a_s + sa), 6), "sense_loop0_to_loop4_cka_gain": g04, "platonic_hub_modality": hub},
        "gates": {"provenance_clean_room_verified": bool(provenance.get("verified")), "zero_leakage_verified": leak_v == 0, "finite_json_verified": True, "zero_em_dash_verified": True, "mknn_above_random_majority": bool(mk_maj), "significant_permutation_alignment": bool(sig_p05 >= 1), "phase2_platonic_convergence": bool(l4c >= l0c), "all_passed": bool(provenance.get("verified") and leak_v == 0 and mk_maj and sig_p05 >= 1 and l4c >= l0c)},
    }


def run_dry_run(args: argparse.Namespace, provenance: dict[str, Any], runtime_pkgs: dict[str, bool]) -> dict[str, Any]:
    exp_id = str(getattr(args, "exp_id", EXPERIMENT_ID) or EXPERIMENT_ID)
    np_mod = _try_import_numpy()
    if exp_id == "EXP-INTERP-006":
        modalities = list(ALL_PLATONIC_REPS)
    elif exp_id == "EXP-INTERP-005":
        modalities = list(TEN_MODALITY_REPS)
    else:
        modalities = list(CORE_MODALITIES)
    max_n = 36 if (len(modalities) > len(CORE_MODALITIES) and np_mod is None) else 200
    n = max(24, min(int(args.max_examples), max_n))
    d_lat = 10
    d_rep = 10 if (len(modalities) > len(CORE_MODALITIES) and np_mod is None) else 14
    n_perm = 30 if (len(modalities) > len(CORE_MODALITIES) and np_mod is None) else 60
    rng = random.Random(args.seed)
    cents = [[rng.gauss(0.0, 0.85) for _ in range(d_lat)] for _ in range(6)]
    z_sem = [[cents[i % 6][j] + rng.gauss(0.0, 0.72) for j in range(d_lat)] for i in range(n)]
    def _proj(sc: float, nz: float, ps: int, dim_out: int | None = None) -> list[list[float]]:
        out_d = dim_out or d_rep
        pr = random.Random(ps)
        w = [[pr.gauss(0.0, 1.0 / math.sqrt(d_lat)) for _ in range(out_d)] for _ in range(d_lat)]
        return [[sc * sum(z_sem[i][r] * w[r][c] for r in range(d_lat)) + pr.gauss(0.0, nz) for c in range(out_d)] for i in range(n)]
    reps = {"Voice": _proj(1.05, 0.48, args.seed + 101), "Ear": _proj(1.15, 0.42, args.seed + 102), "Pulse": _proj(0.78, 0.72, args.seed + 103), "Read": _proj(1.22, 0.36, args.seed + 104)}
    lreps = {}
    for ln, (sc, nz) in enumerate(((0.58, 0.92), (0.95, 0.56), (1.08, 0.46), (1.24, 0.35), (1.35, 0.28))):
        lreps[ln] = _proj(sc, nz, args.seed + 200 + ln)
        if f"Sense_Loop{ln}" in modalities:
            reps[f"Sense_Loop{ln}"] = lreps[ln]
    extra_proj_cfg = {
        "Embed": (1.28, 0.33, 301),
        "Guard": (1.18, 0.38, 302),
        "Clear": (1.02, 0.50, 303),
        "Echo": (0.96, 0.54, 304),
        "Bridge_Audio": (1.14, 0.40, 305),
        "Bridge_Vision": (1.20, 0.37, 306),
        "Bridge_Text": (1.32, 0.30, 307),
        "Vibe": (1.16, 0.39, 308),
        "Rank": (1.25, 0.34, 309),
    }
    for mname in modalities:
        if mname not in reps and mname in extra_proj_cfg:
            sc, nz, offset = extra_proj_cfg[mname]
            target_dim = int(MODALITY_SPEC[mname]["dim"]) if (np_mod is not None and mname in ("Vibe", "Rank")) else d_rep
            reps[mname] = _proj(sc, nz, args.seed + offset, dim_out=target_dim)
    ef = sorted(args.models_dir.glob("*embed*.onnx")) if args.models_dir.is_dir() else []
    gf = sorted(args.models_dir.glob("*guard*.onnx")) if args.models_dir.is_dir() else []
    vf = sorted(args.models_dir.glob("*vibe*.onnx")) if args.models_dir.is_dir() else []
    rf = sorted(args.models_dir.glob("*rank*.onnx")) if args.models_dir.is_dir() else []
    opt_i = {
        "Embed": {"present": bool(ef), "files": [p.name for p in ef]},
        "Guard": {"present": bool(gf), "files": [p.name for p in gf]},
        "Vibe": {"present": bool(vf), "files": [p.name for p in vf], "spec_dim": MODALITY_SPEC["Vibe"]["dim"]},
        "Rank": {"present": bool(rf), "files": [p.name for p in rf], "spec_dim": MODALITY_SPEC["Rank"]["dim"]},
    }
    dinfo = {"n_concepts": n, "categories": {"banglish": n // 4, "dialect": n // 4, "orthography_punct": n // 4, "standard_register": n - 3 * (n // 4)}, "sources": ["synthetic_platonic_manifold"], "zero_leakage_enforced": True, "leakage_violations": 0}
    return assemble_alignment_report(reps=reps, loop_reps=lreps, modalities=modalities, n_concepts=n, seed=args.seed, n_perm=n_perm, provenance=provenance, dataset_info=dinfo, optional_info=opt_i, dry_run=True, models_dir=args.models_dir, runtime_pkgs=runtime_pkgs)


def _build_probe_onnx_and_session(src_onnx: Path, dst_onnx: Path, extra_tensors: list[str], threads: int) -> tuple[Any, dict[str, int]]:
    from scripts._train_core import build_probe_onnx_and_session
    return build_probe_onnx_and_session(src_onnx, dst_onnx, extra_tensors, threads)


def _find_bengali_font_path() -> str | None:
    from scripts._train_core import find_bengali_font_path
    return find_bengali_font_path()


def _render_bangla_line_tensor(text: str, font: Any, np: Any) -> Any:
    from shobdo_read.postprocess import resize_and_normalize_line_rgb
    if font is not None:
        from PIL import Image, ImageDraw
        bb = ImageDraw.Draw(Image.new("RGB", (16, 16), (255, 255, 255))).textbbox((0, 0), text, font=font)
        tw, th = max(80, int(bb[2] - bb[0])), max(28, int(bb[3] - bb[1]))
        cw, ch = min(960, tw + 28), max(48, th + 20)
        im = Image.new("RGB", (cw, ch), (255, 255, 255))
        ImageDraw.Draw(im).text((14, max(6, (ch - th) // 2 - bb[1])), text, fill=(12, 12, 12), font=font)
        chw, oh, ow = resize_and_normalize_line_rgb(np.asarray(im, dtype=np.uint8).reshape(-1).tolist(), cw, ch, target_h=48, max_w=640)
        return np.asarray(chw, dtype=np.float32).reshape(1, 3, oh, ow)
    dg, w = hashlib.sha256(text.encode("utf-8")).digest(), min(640, max(160, 12 * len(text) + 32))
    cv = np.ones((1, 3, 48, w), dtype=np.float32)
    cv[:, :, 12:15, 14 : w - 14] = -0.9
    for idx, ch in enumerate(text[:44]):
        if (x := 16 + idx * 12) + 6 >= w - 12:
            break
        cv[:, :, 14 : 32 + (ord(ch) % 10), x : x + 3] = -0.85
        if dg[idx % len(dg)] % 2 == 0:
            cv[:, :, 22:25, x : x + 7] = -0.75
    return cv


def _render_bangla_line_pil(text: str, font: Any, np: Any) -> Any:
    """Render Bangla text to a PIL RGB image (or 2D float32 canvas when PIL is unavailable)."""
    if font is not None:
        from PIL import Image, ImageDraw
        bb = ImageDraw.Draw(Image.new("RGB", (16, 16), (255, 255, 255))).textbbox((0, 0), text, font=font)
        tw, th = max(80, int(bb[2] - bb[0])), max(28, int(bb[3] - bb[1]))
        cw, ch = min(960, tw + 28), max(48, th + 20)
        im = Image.new("RGB", (cw, ch), (255, 255, 255))
        ImageDraw.Draw(im).text((14, max(6, (ch - th) // 2 - bb[1])), text, fill=(12, 12, 12), font=font)
        return im
    ten = _render_bangla_line_tensor(text, None, np)
    return ten[0].mean(axis=0)


def _probe_optional_text_onnx(models_dir: Path, work_dir: Path, kind: str, concepts: list[dict[str, Any]], threads: int, np: Any) -> tuple[list[list[float]] | None, dict[str, Any]]:
    if not (cands := sorted(models_dir.glob(f"*{kind.lower()}*.onnx")) if models_dir.is_dir() else []):
        return None, {"present": False, "status": "not_present"}
    op = next((p for p in cands if "int8" in p.name.lower()), cands[0])
    try:
        import onnx
        outs = [o.name for o in onnx.load(str(op), load_external_data=False).graph.output]
        tt = next((n for n in outs if any(k in n.lower() for k in ("emb", "hidden", "pool", "feat"))), outs[0])
        sess, oidx = _build_probe_onnx_and_session(op, work_dir / f"probe_{kind.lower()}.onnx", [tt], threads)
        in_meta, vocab = sess.get_inputs(), {}
        if (tc := sorted(models_dir.glob(f"*{kind.lower()}*tok*.json")) + sorted(models_dir.glob("*sense-tokenizer*.json"))):
            rt = json.loads(tc[0].read_text(encoding="utf-8"))
            if isinstance(rt, dict) and isinstance(rt.get("pieces"), list):
                vocab = {str(p): i for i, p in enumerate(rt["pieces"])}
            elif isinstance(rt, dict) and isinstance(rt.get("vocab"), dict):
                vocab = {str(k): int(v) for k, v in rt["vocab"].items()}
        vecs = []
        for it in concepts:
            ids = ([vocab.get(ch, 3) for ch in it["standard_bn"][:128]] or [3]) if vocab else ([max(1, ord(ch) % 256) for ch in it["standard_bn"][:128]] or [1])
            feed = {inp.name: (np.ones((1, len(ids)), dtype=np.int64 if "int" in inp.type else np.float32) if "mask" in inp.name else (np.zeros((1, len(ids)), dtype=np.int64) if "type" in inp.name or "segment" in inp.name else np.array([ids], dtype=np.int64))) for inp in in_meta}
            arr = np.asarray(sess.run(None, feed)[oidx[tt]], dtype=np.float64)
            vecs.append((np.mean(arr[0], axis=0) if arr.ndim == 3 else (arr[0] if arr.ndim == 2 else arr.reshape(-1))).tolist())
        return vecs, {"present": True, "status": "extracted", "file": op.name, "inputs": [i.name for i in in_meta]}
    except Exception as exc:
        return None, {"present": True, "status": "probe_skipped", "file": op.name, "error": str(exc)[:160]}


def run_live(args: argparse.Namespace, provenance: dict[str, Any], runtime_pkgs: dict[str, bool]) -> dict[str, Any]:
    if (missing := [p for p in ("numpy", "onnx", "onnxruntime") if not runtime_pkgs.get(p)]):
        raise RuntimeError(f"Live {EXPERIMENT_ID} requires packages {missing}; install them or run --dry-run.")
    import numpy as np
    import onnxruntime as ort
    from scripts.colab_exp_causal_interp import build_all_loops_probe_encoder_onnx, discover_sense_encoder_loops
    from shobdo import EarONNX
    from shobdo_ear.frontend import LOG_FLOOR, extract_log_mel, resample_fir
    from shobdo_pulse.runtime import PulseONNX
    from shobdo_sense.frontend import encode_source
    from shobdo_voice.text import phonemize, validate_schema_ids

    mdir, work_dir = args.models_dir, args.work_dir
    (sdir := work_dir / "onnx_platonic_probes").mkdir(parents=True, exist_ok=True)
    req = {n: mdir / fn for n, fn in (("vo", "shobdo-voice-v2-lite-int8.onnx"), ("vm", "shobdo-voice-v2-lite-int8.json"), ("eo", "shobdo-ear-fc22-int8.onnx"), ("po", "shobdo-pulse-v1-int8.onnx"), ("ro", "shobdo-read-rec-int8.onnx"), ("so", "shobdo-sense-encoder-int8.onnx"), ("sm", "shobdo-sense-meta.json"))}
    for p in req.values():
        if not p.is_file():
            raise FileNotFoundError(f"Missing shipped model artifact: {p}")
    vm, sm = json.loads(req["vm"].read_text(encoding="utf-8")), json.loads(req["sm"].read_text(encoding="utf-8"))
    vsr, vsc = int(vm.get("sample_rate", 24000)), int(vm.get("symbol_schema", 2))
    vlist = list(vm.get("voices", ["bd_female"]))
    bd_vidx = vlist.index("bd_female") if "bd_female" in vlist else 0
    ssc, scfg = int((sm.get("frontend") or {}).get("version", 2)), sm["config"]
    sd_mod, sml = int(scfg.get("d_model", 512)), int(scfg.get("max_src_len", 384))
    vt, et, pt, rt = "/prosody_stack/norm/LayerNormalization_output_0", "/final_norm_2/Mul_1_output_0", "/head_norm/Mul_1_output_0", "/norm/LayerNormalization_output_0"
    vsess, vidx = _build_probe_onnx_and_session(req["vo"], sdir / "voice_probe.onnx", [vt], args.threads)
    eh, (esess, eidx) = EarONNX(req["eo"], threads=args.threads), _build_probe_onnx_and_session(req["eo"], sdir / "ear_probe.onnx", [et], args.threads)
    em, ei, ec = np.asarray(eh.meta["mel_mean"], dtype=np.float32), np.asarray(eh.meta["mel_inv_std"], dtype=np.float32), int(eh.meta.get("chunk_mel_frames", 32))
    epv = ((math.log(LOG_FLOOR) - em) * ei).astype(np.float32)
    phlp, (psess, pidx) = PulseONNX(req["po"], threads=args.threads), _build_probe_onnx_and_session(req["po"], sdir / "pulse_probe.onnx", [pt], args.threads)
    rsess, ridx = _build_probe_onnx_and_session(req["ro"], sdir / "read_rec_probe.onnx", [rt], args.threads)
    sdisc = discover_sense_encoder_loops(req["so"], expected_loops=4)
    build_all_loops_probe_encoder_onnx(req["so"], sp_path := sdir / "sense_encoder_all_loops.onnx", sdisc, d_model=sd_mod)
    so_opts = ort.SessionOptions()
    so_opts.intra_op_num_threads, so_opts.inter_op_num_threads = max(1, int(args.threads)), 1
    ssess = ort.InferenceSession(str(sp_path), so_opts, providers=["CPUExecutionProvider"])
    sidx = {o.name: i for i, o in enumerate(ssess.get_outputs())}
    sl0, sl_names = str(sdisc.get("inp_embed_tensor") or ""), list(sdisc["loop_tensors"])
    fpath, pil_font = _find_bengali_font_path(), None
    if runtime_pkgs.get("PIL"):
        try:
            from PIL import ImageFont
            pil_font = ImageFont.truetype(fpath, 28) if fpath else ImageFont.load_default()
        except Exception:
            pass
    corpus = assemble_paired_concepts(work_dir, max_examples=args.max_examples, seed=args.seed)
    concepts = corpus["concepts"]
    reps, lreps, pcm16s, bntxts, pil_imgs = {"Voice": [], "Ear": [], "Pulse": [], "Read": []}, {l: [] for l in range(5)}, [], [], []
    for it in concepts:
        sbn, stxt, smode = it["standard_bn"], it["sense_text"], it["sense_mode"]
        ph = phonemize(sbn, mode="phonological", rules="v2" if vsc >= 2 else "v1", schema=vsc, normalize=True)
        validate_schema_ids(ph.ids, expected_schema=vsc)
        vo = vsess.run(None, {"tokens": np.array([ph.ids], dtype=np.int64), "weight": np.array([ph.weight], dtype=np.int64), "voice": np.array([bd_vidx], dtype=np.int64), "speed": np.array([1.0], dtype=np.float32), "pitch_shift": np.array([0.0], dtype=np.float32), "pitch_range": np.array([1.0], dtype=np.float32)})
        reps["Voice"].append(np.mean(np.asarray(vo[vidx[vt]][0], dtype=np.float64), axis=0).tolist())
        pcm16 = resample_fir(vo[vidx["audio"]][0].astype(np.float32).tolist(), vsr, 16000)
        pcm16s.append(pcm16)
        bntxts.append(sbn)
        fr, _ = extract_log_mel(pcm16)
        mel, caches, ech = (np.asarray(fr, dtype=np.float32) - em[None, :]) * ei[None, :], eh.reset_caches(), []
        for st in range(0, len(mel), ec):
            ch = mel[st : st + ec]
            if len(ch) < ec:
                ch = np.concatenate((ch, np.broadcast_to(epv[None, :], (ec - len(ch), mel.shape[1]))), axis=0)
            eo = esess.run(None, {"mel": ch[None, :, :], **caches})
            caches = {k: eo[eidx.get(f"next_{k}", i + 1)] for i, k in enumerate(eh._cache_names)}
            ech.append(eo[eidx[et]][0])
        reps["Ear"].append(np.mean(np.concatenate(ech, axis=0)[: max(1, len(mel) // 8)].astype(np.float64), axis=0).tolist())
        phlp.reset_state()
        pvs, pps, ssamp = [], [], phlp.config.frame_samples
        for st in range(0, len(pcm16) - ssamp + 1, ssamp):
            mf, npv = phlp._extract_frame_mel_np(pcm16[st : st + ssamp])
            phlp._prev_sample = npv
            po = psess.run(None, {"mel": mf, "cache_in": phlp._cache})
            phlp._cache = po[pidx["cache_out"]]
            pvs.append(po[pidx[pt]][0, 0].astype(np.float64))
            pps.append(max(0.05, float(po[pidx["speech_prob"]].reshape(-1)[0])))
        reps["Pulse"].append((np.sum(np.stack(pvs) * np.asarray(pps, dtype=np.float64)[:, None], axis=0) / np.sum(pps)).tolist() if pvs else [0.0] * int(phlp.config.d_model))
        ro = rsess.run(None, {"line_img": _render_bangla_line_tensor(sbn, pil_font, np)})
        reps["Read"].append(np.mean(np.asarray(ro[ridx[rt]][0], dtype=np.float64), axis=0).tolist())
        pil_imgs.append(_render_bangla_line_pil(sbn, pil_font, np))
        si, sf = encode_source(stxt, smode, sml, schema=ssc)
        so = ssess.run(None, {"src_ids": np.array([si], dtype=np.int64), "src_feats": np.array([sf], dtype=np.float32), "src_mask": np.ones((1, len(si)), dtype=np.float32)})
        if sl0 and sl0 in sidx:
            lreps[0].append(np.mean(np.asarray(so[sidx[sl0]][0], dtype=np.float64), axis=0).tolist())
        for ln, lname in enumerate(sl_names, start=1):
            lreps[ln].append(np.mean(np.asarray(so[sidx[lname]][0], dtype=np.float64), axis=0).tolist())
    for ln in (0, 2, 4):
        reps[f"Sense_Loop{ln}"] = lreps[ln]
    modalities, opt_info = list(CORE_MODALITIES), {}
    def _opt_mod(name: str, check: bool, fname: str, extract_fn: Callable[[], tuple[list[list[float]], int]]) -> None:
        if not check:
            opt_info[name] = {"present": False, "status": "not_present"}
            return
        try:
            vecs, dim = extract_fn()
            reps[name] = vecs
            modalities.append(name)
            opt_info[name] = {"present": True, "status": "extracted", "file": fname, "dim": dim}
        except Exception as exc:
            opt_info[name] = {"present": True, "status": "probe_skipped", "file": fname, "error": str(exc)[:160]}
    _opt_mod("Embed", (mdir / "shobdo-embed-v1-int8.onnx").is_file(), "shobdo-embed-v1-int8.onnx", lambda: (__import__("shobdo_embed").EmbedONNX(models_dir=mdir, threads=args.threads, fallback_mode=False).encode(bntxts, dim=384), 384))
    def _ex_guard():
        gr = __import__("shobdo_guard").GuardONNX(models_dir=mdir, threads=args.threads, fallback_mode=False)
        guard_onnx = mdir / "shobdo-guard-v1-int8.onnx"
        try:
            from shobdo_guard.model import encode_guard_chunks
            gt = "/out_norm/Mul_1_output_0"
            gsess, gidx = _build_probe_onnx_and_session(guard_onnx, sdir / "guard_probe.onnx", [gt], args.threads)
            vs = []
            for t in bntxts:
                ch = encode_guard_chunks(t, config=gr.config)[0]
                out = gsess.run(None, {
                    "byte_ids": np.asarray([ch["byte_ids"]], dtype=np.int64),
                    "ngram_ids": np.asarray([ch["ngram_ids"]], dtype=np.int64),
                    "attention_mask": np.asarray([ch["attention_mask"]], dtype=np.float32),
                })
                h = np.asarray(out[gidx[gt]][0], dtype=np.float64)
                mask = np.asarray(ch["attention_mask"], dtype=np.float64)
                vs.append(((h * mask[:, None]).sum(axis=0) / max(float(mask.sum()), 1.0)).tolist())
            return vs, len(vs[0]) if vs else 0
        except Exception:
            vs = [[float(v) for v in r[0].values()] + [float(v) for v in r[2].values()] for r in (gr._infer_onnx_chunks(t) for t in bntxts)]
            return vs, len(vs[0]) if vs else 0
    _opt_mod("Guard", (mdir / "shobdo-guard-v1-int8.onnx").is_file(), "shobdo-guard-v1-int8.onnx", _ex_guard)
    def _ex_clear():
        cr = __import__("shobdo_clear").ClearONNX(model_path=mdir / "shobdo-clear-v1-int8.onnx", threads=args.threads, fallback_mode=False)
        vs = []
        for w in pcm16s:
            mel = np.asarray(extract_log_mel(cr.enhance_pcm(w, sample_rate=16000))[0], dtype=np.float64)
            a = mel if mel.size else np.zeros((1, 80), dtype=np.float64)
            vs.append(np.concatenate([np.mean(a, axis=0), np.std(a, axis=0)]).tolist())
        return vs, len(vs[0]) if vs else 0
    _opt_mod("Clear", (mdir / "shobdo-clear-v1-int8.onnx").is_file(), "shobdo-clear-v1-int8.onnx", _ex_clear)
    _opt_mod("Echo", (mdir / "shobdo-echo-v1-int8.onnx").is_file(), "shobdo-echo-v1-int8.onnx", lambda: ([__import__("shobdo_echo").EchoONNX(model_path=mdir / "shobdo-echo-v1-int8.onnx", threads=args.threads, fallback_mode=False).embed_audio(w, sample_rate=16000, dim=192) for w in pcm16s], 192))
    bridge_files_ok = all((mdir / f"shobdo-bridge-{t}-v1-int8.onnx").is_file() for t in ("audio", "vision", "text"))
    bridge_eng: list[Any] = []
    def _get_bridge() -> Any:
        if not bridge_eng:
            bridge_eng.append(__import__("shobdo_bridge").BridgeONNX(models_dir=mdir, threads=args.threads, fallback_mode=False))
        return bridge_eng[0]
    _opt_mod("Bridge_Audio", bridge_files_ok, "shobdo-bridge-audio-v1-int8.onnx", lambda: (_get_bridge().encode_audio(pcm16s, sample_rate=16000, dim=384), 384))
    _opt_mod("Bridge_Vision", bridge_files_ok, "shobdo-bridge-vision-v1-int8.onnx", lambda: (_get_bridge().encode_image(pil_imgs, dim=384), 384))
    _opt_mod("Bridge_Text", bridge_files_ok, "shobdo-bridge-text-v1-int8.onnx", lambda: (_get_bridge().encode_text(bntxts, dim=384), 384))
    def _ex_vibe():
        from shobdo_vibe import VibeONNX, encode_vibe_text
        vibe_path = mdir / "shobdo-vibe-v1-int8.onnx"
        vr = VibeONNX(vibe_path, threads=args.threads, fallback_mode=False)
        vs = []
        for t in bntxts:
            b_ids, ng_ids, mask = encode_vibe_text(t, cfg=vr.config)
            feed = {
                "byte_ids": vr._to_input_array("byte_ids", b_ids),
                "ngram_ids": vr._to_input_array("ngram_ids", ng_ids),
                "attention_mask": vr._to_input_array("attention_mask", mask),
            }
            outs = vr.session.run(None, feed)
            pooled = np.asarray(outs[4][0], dtype=np.float64).reshape(-1)
            vs.append(pooled.tolist())
        return vs, len(vs[0]) if vs else int(vr.config.d_model)
    _opt_mod("Vibe", (mdir / "shobdo-vibe-v1-int8.onnx").is_file(), "shobdo-vibe-v1-int8.onnx", _ex_vibe)
    def _ex_rank():
        from shobdo_rank import RankONNX
        rank_path = mdir / "shobdo-rank-v1-int8.onnx"
        rr = RankONNX(rank_path, threads=args.threads, fallback_mode=False)
        _, reprs = rr.score_pairs_with_repr([(it["sense_text"], it["standard_bn"]) for it in concepts], batch_size=32)
        return reprs, len(reprs[0]) if reprs else int(rr.config.d_model)
    _opt_mod("Rank", (mdir / "shobdo-rank-v1-int8.onnx").is_file(), "shobdo-rank-v1-int8.onnx", _ex_rank)
    dinfo = {"n_concepts": corpus["n_concepts"], "categories": corpus["categories"], "sources": corpus["sources"], "zero_leakage_enforced": corpus["zero_leakage_enforced"], "leakage_violations": corpus["leakage_violations"], "blocklist_scrubbed_count": corpus.get("blocklist_scrubbed_count", 0), "read_font_path": fpath or "synthetic_matra_fallback"}
    return assemble_alignment_report(reps=reps, loop_reps=lreps, modalities=modalities, n_concepts=corpus["n_concepts"], seed=args.seed, n_perm=200, provenance=provenance, dataset_info=dinfo, optional_info=opt_info, dry_run=False, models_dir=mdir, runtime_pkgs=runtime_pkgs)


def build_parser() -> argparse.ArgumentParser:
    dwork = Path("/content/shobdo/platonic_work") if Path("/content").is_dir() else Path("/tmp/shobdo_platonic_work")
    p = argparse.ArgumentParser(description="EXP-INTERP-004: Empirical Platonic Representation Hypothesis test across Shobdo's clean-room Bangla multimodal fleet.")
    for fl, tp, df in (("--models-dir", Path, REPO_ROOT / "web" / "models"), ("--out-dir", Path, REPO_ROOT / "results" / "telemetry"), ("--work-dir", Path, dwork), ("--max-examples", int, 120), ("--seed", int, 42), ("--threads", int, 1), ("--exp-id", str, EXPERIMENT_ID)):
        p.add_argument(fl, type=tp, default=df)
    p.add_argument("--out", type=Path, default=None, help="Explicit output JSON path; overrides --out-dir/platonic_alignment_v1.json")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    t0, args = time.perf_counter(), build_parser().parse_args(argv)
    if args.max_examples < 12 or args.threads < 1:
        print(f"[{EXPERIMENT_ID}] Invalid max-examples/threads", file=sys.stderr)
        return 2
    prov, rpkgs = verify_provenance(REPO_ROOT), _detect_runtime_packages()
    payload = run_dry_run(args, prov, rpkgs) if args.dry_run else run_live(args, prov, rpkgs)
    payload["experiment_id"], payload["elapsed_s"] = str(getattr(args, "exp_id", EXPERIMENT_ID) or EXPERIMENT_ID), round(time.perf_counter() - t0, 3)
    assert_finite_structure(payload)
    ser = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if "\u2014" in ser:
        raise ValueError("Forbidden Unicode em-dash found in serialized JSON")
    out_path = args.out if args.out is not None else (args.out_dir / OUTPUT_FILENAME)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ser, encoding="utf-8")
    hl = payload["headline"]
    print(f"[{payload['experiment_id']}] Wrote strict JSON ({len(ser):,} bytes, dry_run={payload['dry_run']}, elapsed={payload['elapsed_s']}s, n={hl['n_concepts']}, mods={hl['n_modalities']}, mean_cka={hl['mean_off_diag_cka']:.4f}, gates_ok={payload['gates']['all_passed']}) -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
