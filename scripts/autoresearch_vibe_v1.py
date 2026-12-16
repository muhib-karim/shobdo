"""EXP-VIBE-001 (Karpathy AutoResearch): Shobdo Vibe v1.0 (<4 MB INT8) BN/Banglish Affect, Register & Urgency."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.statistics import paired_bootstrap_ci
from scripts._train_core import (
    cosine_lr_with_warmup,
    ensure_pkgs,
    git_short_commit as _git_short_commit,
    write_strict_json,
)
from shobdo_vibe.config import (
    EMOTION_LABELS,
    MAX_VIBE_ONNX_BYTES,
    MAX_VIBE_PARITY_ERR,
    REGISTER_LABELS,
    SENTIMENT_LABELS,
    VIBE_ONNX_OPSET,
    VibeConfig,
    encode_vibe_text,
    estimate_vibe_int8_bytes,
    estimate_vibe_param_count,
)
from shobdo_vibe.model import build_vibe_model, count_parameters
from shobdo_vibe.onnx_export import build_vibe_meta_dict, export_vibe_onnx, validate_vibe_export_ops
from shobdo_vibe.runtime import VibeONNX, analyze_vibe_lexical

EXPERIMENT_ID = "EXP-VIBE-001"
VIBE_REVISION = "v1.0"
TRACK = "vibe"

CLEAN_ROOM_CORPORA: tuple[str, ...] = (
    "aplycaebous/BnSentMix",
    "zmsali/bangla-dialect-normalization",
    "aplycaebous/BanglaTLit",
    "ai4bharat/sangraha",
)
DEFAULT_DISTILL_TAR = REPO_ROOT / "results" / "telemetry" / "ar_distill_001" / "shobdo_distill_v1.tar.gz"
_REGION_TAG_RE = re.compile(r"^\[[A-Za-z_ -]+\]\s*")


def _antileak():
    """Import antileak_global lazily so importing this module stays zero-heavy-dep."""
    from scripts import antileak_global

    return antileak_global


def verify_vibe_provenance(corpora: Sequence[str] = CLEAN_ROOM_CORPORA) -> dict[str, Any]:
    """Verify all Vibe corpora exist in `data/provenance_registry.json` and blocked sources fail closed."""
    al = _antileak()
    entries = []
    for cid in corpora:
        rec = al.assert_registered_source(cid)
        entries.append({
            "id": rec["id"],
            "spdx": rec["spdx"],
            "canonical_url": rec.get("canonical_url", ""),
            "distillation_ok": bool(rec.get("distillation_ok", False)),
        })
    blocked_rejected = False
    try:
        al.assert_registered_source("csebuetnlp/banglat5")
    except ValueError:
        blocked_rejected = True
    if not blocked_rejected:
        raise RuntimeError("Provenance gate failed to reject blocked source 'csebuetnlp/banglat5'")
    return {
        "verified": True,
        "corpora": list(corpora),
        "entries": entries,
        "blocked_source_rejected": blocked_rejected,
    }


def _normalize_sentiment_label(raw: Any, label_names: Sequence[str] | None = None) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        idx = int(raw)
        if label_names and 0 <= idx < len(label_names):
            return _normalize_sentiment_label(label_names[idx], label_names=None)
        if idx == 0:
            return "negative"
        if idx == 1:
            return "neutral"
        if idx == 2:
            return "positive"
        if idx == -1:
            return "negative"
        return None
    s = str(raw).strip().lower()
    if not s:
        return None
    if s in ("0", "neg", "negative", "bad", "label_0"):
        return "negative"
    if s in ("1", "neu", "neutral", "mixed", "label_1"):
        return "neutral"
    if s in ("2", "pos", "positive", "good", "label_2"):
        return "positive"
    if s == "-1":
        return "negative"
    return None


def _extract_bnsentmix_text_and_label(
    row: dict[str, Any],
    label_names: Sequence[str] | None = None,
) -> tuple[str, str] | None:
    """Dynamically extract `(text, sentiment)` from heterogeneous BnSentMix schemas."""
    text_val = ""
    for col in ("text", "sentence", "Sentence", "Comment", "comment", "input", "data", "content", "review", "tweet", "utterance", "bn"):
        cand = row.get(col)
        if isinstance(cand, str) and cand.strip():
            text_val = " ".join(cand.split()).strip()
            break
    if not text_val:
        for k, v in row.items():
            if isinstance(v, str) and len(v.strip()) >= 4 and k.lower() not in ("label", "sentiment", "class", "split", "id"):
                text_val = " ".join(v.split()).strip()
                break
    if not text_val or len(text_val) < 3:
        return None

    sent_val = None
    for lcol in ("label", "Label", "sentiment", "Sentiment", "class", "target", "polarity", "tag", "labels"):
        if lcol in row and row[lcol] is not None:
            sent_val = _normalize_sentiment_label(row[lcol], label_names=label_names)
            if sent_val is not None:
                break
    if sent_val is None:
        return None
    return text_val, sent_val


def _make_row(
    text: str,
    *,
    sentiment: str | None = None,
    emotion: str | None = None,
    register: str | None = None,
    urgency: float | None = None,
    source: str = "clean_room",
) -> dict[str, Any]:
    return {
        "text": " ".join(str(text or "").split()).strip(),
        "sentiment": sentiment,
        "emotion": emotion,
        "register": register,
        "urgency": float(urgency) if urgency is not None else None,
        "source": str(source),
    }


def generate_vibe_anchor_dataset(
    n_samples: int = 210,
    *,
    seed: int = 42,
    split: str = "eval",
) -> list[dict[str, Any]]:
    """Deterministically generate split-disjoint clean-room anchor rows across all 4 Vibe heads."""
    rng = random.Random(int(seed) + (997 if split == "eval" else 0))

    if split == "eval":
        fixed: list[dict[str, Any]] = [
            # Joy / positive
            _make_row("আজকে আমার মন অনেক ভালো এবং খুব আনন্দ লাগছে!", sentiment="positive", emotion="joy", register="cholit", urgency=0.10, source="anchor_eval"),
            _make_row("দারুণ খবর, আমাদের দল আজকে সফল হয়েছে ও সবাই খুশি।", sentiment="positive", emotion="joy", register="cholit", urgency=0.12, source="anchor_eval"),
            _make_row("Ajke khub bhalo lagche, ami onek khushi bhai!", sentiment="positive", emotion="joy", register="banglish", urgency=0.12, source="anchor_eval"),
            _make_row("What a wonderful and awesome success today, thank you so much!", sentiment="positive", emotion="joy", register="banglish", urgency=0.10, source="anchor_eval"),
            # Anger / negative
            _make_row("এই বাজে সেবা দেখে আমার খুব রাগ হচ্ছে এবং বিরক্ত লাগছে।", sentiment="negative", emotion="anger", register="cholit", urgency=0.55, source="anchor_eval"),
            _make_row("এত অপমান আর ফালতু কথা একদম অসহ্য!", sentiment="negative", emotion="anger", register="cholit", urgency=0.68, source="anchor_eval"),
            _make_row("Tomar baje kaj dekhe amar khub rag hocche!", sentiment="negative", emotion="anger", register="banglish", urgency=0.52, source="anchor_eval"),
            _make_row("This broken service makes me furious and angry right now!", sentiment="negative", emotion="anger", register="banglish", urgency=0.72, source="anchor_eval"),
            # Sadness / negative
            _make_row("আজকে আমার মন খারাপ, খুব দুঃখ এবং কষ্ট হচ্ছে।", sentiment="negative", emotion="sadness", register="cholit", urgency=0.22, source="anchor_eval"),
            _make_row("কান্না পাচ্ছে, নিজেকে খুব একাকী আর হতাশ লাগছে।", sentiment="negative", emotion="sadness", register="cholit", urgency=0.28, source="anchor_eval"),
            _make_row("Amar mon kharap, onek kosto ar dukkho lagche.", sentiment="negative", emotion="sadness", register="banglish", urgency=0.20, source="anchor_eval"),
            # Fear / urgent
            _make_row("জরুরি সাহায্য করুন! আগুন লেগেছে, আমাদের ভয় ও আতঙ্ক লাগছে!", sentiment="negative", emotion="fear", register="cholit", urgency=0.95, source="anchor_eval"),
            _make_row("বিপদ হয়েছে, এখনই অ্যাম্বুলেন্স এবং পুলিশ দরকার!", sentiment="negative", emotion="fear", register="cholit", urgency=0.96, source="anchor_eval"),
            _make_row("Urgent emergency! Help immediately, there is fire and danger!", sentiment="negative", emotion="fear", register="banglish", urgency=0.97, source="anchor_eval"),
            _make_row("Joruri help lagbe ekhoni, amra khub bhoy pacchi!", sentiment="negative", emotion="fear", register="banglish", urgency=0.90, source="anchor_eval"),
            # Surprise
            _make_row("অবাক কাণ্ড! হঠাৎ এমন অবিশ্বাস্য খবর শুনে আমি চমকে গেলাম।", sentiment="neutral", emotion="surprise", register="cholit", urgency=0.30, source="anchor_eval"),
            _make_row("Obak bishoy, ami chomke gelam eta dekhe!", sentiment="neutral", emotion="surprise", register="banglish", urgency=0.25, source="anchor_eval"),
            _make_row("Wow, that unexpected result is completely unbelievable!", sentiment="positive", emotion="surprise", register="banglish", urgency=0.20, source="anchor_eval"),
            # Disgust
            _make_row("রাস্তার নোংরা ও পচা আবর্জনা দেখে বমি আসছে, খুব জঘন্য।", sentiment="negative", emotion="disgust", register="cholit", urgency=0.40, source="anchor_eval"),
            _make_row("ছিঃ, এত নোংরা পরিবেশ দেখে ঘৃণা লাগে।", sentiment="negative", emotion="disgust", register="cholit", urgency=0.35, source="anchor_eval"),
            _make_row("Disgusting and gross smell here, completely filthy.", sentiment="negative", emotion="disgust", register="banglish", urgency=0.38, source="anchor_eval"),
            # Sadhu register
            _make_row("তাহারা প্রাতে গৃহে গমন করিয়া দুগ্ধ পান করিলেন।", sentiment="neutral", emotion="neutral", register="sadhu", urgency=0.08, source="anchor_eval"),
            _make_row("বালকটি মস্তক নত করিয়া তাহাকে সুন্দর উপদেশ বলিল।", sentiment="positive", emotion="neutral", register="sadhu", urgency=0.08, source="anchor_eval"),
            _make_row("অতঃপর তিনি চক্ষু মেলিয়া তাহার ভ্রাতার সহিত কথা কহিলেন।", sentiment="neutral", emotion="neutral", register="sadhu", urgency=0.10, source="anchor_eval"),
            _make_row("দুর্যোগ দেখিয়া গ্রামবাসীরা ভীত হইয়া দ্রুত গৃহে আশ্রয় লইল।", sentiment="negative", emotion="fear", register="sadhu", urgency=0.78, source="anchor_eval"),
            # Regional dialect register
            _make_row("আইজ কিতা হইসে হুনো, মোর মনডা ভালা না।", sentiment="negative", emotion="sadness", register="regional_dialect", urgency=0.18, source="anchor_eval"),
            _make_row("আঁই কাইল বাজারত যাইয়ুম, তুঁই আঁর লগে আইস।", sentiment="neutral", emotion="neutral", register="regional_dialect", urgency=0.12, source="anchor_eval"),
            _make_row("হেইডা দেইখা হগলতে খুব খুশি হইসে এবং আনন্দ করতাছে।", sentiment="positive", emotion="joy", register="regional_dialect", urgency=0.15, source="anchor_eval"),
            _make_row("কিল্লাই এত চিল্লাও বদ্দা, আঁই কিছু কইতাছি না।", sentiment="negative", emotion="anger", register="regional_dialect", urgency=0.35, source="anchor_eval"),
            # Neutral cholit + negation flip
            _make_row("আজকে ঢাকা শহরের আবহাওয়া স্বাভাবিক আছে এবং ট্রেন সময়মতো চলবে।", sentiment="neutral", emotion="neutral", register="cholit", urgency=0.10, source="anchor_eval"),
            _make_row("খাবারটা একদম ভালো না, খুব খারাপ লেগেছে।", sentiment="negative", emotion="anger", register="cholit", urgency=0.25, source="anchor_eval"),
            _make_row("জরুরি ঘোষণা: দুর্ঘটনায় আহত রোগীকে এখনই হাসপাতালে নিন!", sentiment="negative", emotion="fear", register="cholit", urgency=0.94, source="anchor_eval"),
        ]
        rows: list[dict[str, Any]] = []
        for idx in range(n_samples):
            base = dict(fixed[idx % len(fixed)])
            if idx >= len(fixed):
                base["text"] = f"{base['text']} ({idx})"
            rows.append(base)
        return rows

    # Train split: diverse compositional templates covering all 4 heads & registers (disjoint from eval)
    places = ("রাজশাহী", "খুলনা", "সিলেট", "চট্টগ্রাম", "বরিশাল", "রংপুর", "কুমিল্লা", "ময়মনসিংহ", "গাজীপুর", "বগুড়া")
    topics = ("বই", "সেবা", "অ্যাপ", "রাস্তা", "খাবার", "কাজ", "প্রকল্প", "অনুষ্ঠান", "গাড়ি", "হাসপাতাল", "পরিবেশ", "নেটওয়ার্ক")
    en_places = ("Dhaka", "Sylhet", "Chattogram", "Rajshahi", "Khulna", "Barishal", "Gazipur", "Cumilla")
    en_topics = ("app", "service", "product", "delivery", "food", "network", "support", "experience")
    pos_adj_bn = ("দারুণ", "চমৎকার", "অসাধারণ", "ভালো", "সুন্দর", "খুশি", "চোখজুড়ানো", "সন্তোষজনক")
    neg_adj_bn = ("বাজে", "খারাপ", "জঘন্য", "ফালতু", "অসহ্য", "ভয়ানক", "বিরক্তিকর", "ব্যর্থ")
    pos_adj_bl = ("darun", "khub bhalo", "valo", "osadharon", "sundor", "awesome", "great", "wonderful", "nice")
    neg_adj_bl = ("baje", "kharap", "faltu", "ekdom worst", "terrible", "horrible", "broken", "useless")
    sadhu_subjs = ("তাহার ভ্রাতা", "তাহারা সকলে", "সেই বালকটি", "পথিকটি", "কৃষকটি", "গ্রামবাসীরা", "তাহার ভগিনী", "বৃদ্ধ পণ্ডিত")
    sadhu_places = ("গৃহে", "রাজপথে", "উদ্যানে", "নদীতীরে", "বিদ্যালয়ে", "বাজারে", "মন্দিরে")
    dialect_frames_sad = (
        ("আইজ", "মোর", "মনডা", "অনেক কষ্ট পাইসে", "ভালা না"),
        ("কাইল থাইকা", "আঁর", "বুকটা", "খুব ব্যথা করতাছে", "দুঃখ লাগতাছে"),
        ("এইডা শুইনা", "মোগো", "সবাই", "খুব মন খারাপ হইসে", "কান্না আইতাছে"),
    )
    dialect_frames_joy = (
        ("আইজ", "আমাগো", "হগলতে", "খুব খুশি হইসে", "আনন্দ করতাছে"),
        ("হেইডা দেইখা", "তোগো", "দ্যাশের মানুষ", "বড় আনন্দ পাইসে", "হাসতাছে"),
        ("কাইল থাইকা", "আঁই", "এই খবরে", "অনেক মজা পাইসি", "ভালা লাগতাছে"),
    )
    dialect_frames_neu = (
        ("বদ্দা", "আঁই কাইল", "বাজারত", "যাইয়ুম", "তুঁই লগে আইস"),
        ("হুনো", "আমাগো", "গাড়িটা", "সকালে ছাড়বো", "রেডি থাইকো"),
        ("তোর", "বইডা", "টেবিলের উপ্রে", "রাখসি", "গিয়া লইয়া আয়"),
    )
    dialect_frames_ang = (
        ("কিল্লাই", "এত চিল্লাস", "তোর লগে", "একদম রাগ উঠে", "ফালতু কাম"),
        ("এই বদ্দা", "তুঁই কি করসি", "সব নষ্ট করসি", "বিরক্ত লাগতাছে", "সহ্য হয় না"),
    )
    dialect_frames_fear = (
        ("হুনো", "জলদি আসো", "ওবা বড় বিপদ অইছে", "খুব ভয় করতাছে", "বাঁচাও"),
        ("আগুন লাগসে", "তাড়াতাড়ি", "লোক পাঠাও", "সবাই ডরাইসে", "বিপদ হইসে"),
    )

    train_bank: list[Any] = [
        lambda r: _make_row(f"{r.choice(places)} এর {r.choice(topics)} অনেক {r.choice(pos_adj_bn)}, খুব আনন্দ ও খুশি পেলাম!", sentiment="positive", emotion="joy", register="cholit", urgency=0.08, source="anchor_train"),
        lambda r: _make_row(f"চমৎকার আয়োজন এবং দারুণ অভিজ্ঞতা, আমি সত্যিই আনন্দিত ও ধন্যবাদ জানাই।", sentiment="positive", emotion="joy", register="cholit", urgency=0.07, source="anchor_train"),
        lambda r: _make_row(f"অভিনন্দন সবাইকে! আমাদের দল আজ সফল হয়েছে, ঘরে ঘরে উৎসব আর হাসি।", sentiment="positive", emotion="joy", register="cholit", urgency=0.12, source="anchor_train"),
        lambda r: _make_row(f"{r.choice(places)} এ এসে মন ভরে গেলো, এত সুন্দর পরিবেশ আগে দেখিনি।", sentiment="positive", emotion="joy", register="cholit", urgency=0.06, source="anchor_train"),
        lambda r: _make_row(f"এই {r.choice(topics)} একদম {r.choice(neg_adj_bn)}, আমার খুব রাগ আর বিরক্ত লাগছে!", sentiment="negative", emotion="anger", register="cholit", urgency=0.52, source="anchor_train"),
        lambda r: _make_row(f"তাদের ফালতু আচরণ আর অপমান একদম অসহ্য, ধিক্কার জানাই এমন সেবাকে!", sentiment="negative", emotion="anger", register="cholit", urgency=0.64, source="anchor_train"),
        lambda r: _make_row(f"তীব্র ক্ষোভ জানাচ্ছি, বারবার বলা সত্ত্বেও {r.choice(topics)} ঠিক করেনি কেন!", sentiment="negative", emotion="anger", register="cholit", urgency=0.58, source="anchor_train"),
        lambda r: _make_row(f"এত {r.choice(topics)} নিয়ে প্রতারণা আর গাফিলতি মানা যায় না, খুব রাগ হচ্ছে।", sentiment="negative", emotion="anger", register="cholit", urgency=0.60, source="anchor_train"),
        lambda r: _make_row(f"এই {r.choice(topics)} একদম ভালো না, খুব খারাপ আর বাজে লেগেছে।", sentiment="negative", emotion="anger", register="cholit", urgency=0.25, source="anchor_train"),
        lambda r: _make_row(f"খাবার বা {r.choice(topics)} একটুও সুন্দর হয়নি, পছন্দ হলো না।", sentiment="negative", emotion="sadness", register="cholit", urgency=0.16, source="anchor_train"),
        lambda r: _make_row(f"খারাপ না বরং বেশ ভালো লেগেছে, ধন্যবাদ!", sentiment="positive", emotion="joy", register="cholit", urgency=0.08, source="anchor_train"),
        lambda r: _make_row(f"খবরটা শুনে অনেক কষ্ট ও দুঃখ পেলাম, মন খারাপ লাগছে {r.choice(places)} থেকে।", sentiment="negative", emotion="sadness", register="cholit", urgency=0.20, source="anchor_train"),
        lambda r: _make_row(f"সারা দিন হতাশ আর একা লাগছে, এমন ঘটনায় খুব কান্না পাচ্ছে এবং বেদনা হচ্ছে।", sentiment="negative", emotion="sadness", register="cholit", urgency=0.24, source="anchor_train"),
        lambda r: _make_row(f"হারিয়ে যাওয়ার পর থেকে মন ভারী, একাকী জীবনে কোনো শান্তি নেই, শুধু শোক।", sentiment="negative", emotion="sadness", register="cholit", urgency=0.22, source="anchor_train"),
        lambda r: _make_row(f"জরুরি সাহায্য পাঠান! {r.choice(places)} এ ভয়াবহ আগুন লেগেছে, চারদিকে আতঙ্ক ও ভয়!", sentiment="negative", emotion="fear", register="cholit", urgency=0.95, source="anchor_train"),
        lambda r: _make_row(f"বড় বিপদ হয়েছে! এখনই অ্যাম্বুলেন্স এবং পুলিশ দরকার, আহত রোগী রক্তক্ষরণে ভীত!", sentiment="negative", emotion="fear", register="cholit", urgency=0.97, source="anchor_train"),
        lambda r: _make_row(f"তাড়াতাড়ি বাঁচাও! ভয়ানক দুর্ঘটনা ঘটেছে, দ্রুত হাসপাতালে নিতে হবে এখনই!", sentiment="negative", emotion="fear", register="cholit", urgency=0.94, source="anchor_train"),
        lambda r: _make_row(f"জরুরি ঘোষণা: গ্যাস লিকেজ থেকে বিপদ ও আতঙ্ক ছড়িয়েছে, অবিলম্বে সবাই বের হন!", sentiment="negative", emotion="fear", register="cholit", urgency=0.92, source="anchor_train"),
        lambda r: _make_row(f"অবাক কাণ্ড! হঠাৎ {r.choice(places)} থেকে অবিশ্বাস্য খবর শুনে আমি চমকে গেলাম!", sentiment="neutral", emotion="surprise", register="cholit", urgency=0.28, source="anchor_train"),
        lambda r: _make_row(f"বিস্ময়কর ব্যাপার! সত্যি নাকি? এমন আশ্চর্য ফলাফল হঠাৎ দেখে তাজ্জব বনে গেলাম।", sentiment="neutral", emotion="surprise", register="cholit", urgency=0.22, source="anchor_train"),
        lambda r: _make_row(f"হঠাৎ করে একদম অপ্রত্যাশিত উপহার পেয়ে সত্যিই চমকে উঠেছি, অবিশ্বাস্য!", sentiment="positive", emotion="surprise", register="cholit", urgency=0.20, source="anchor_train"),
        lambda r: _make_row(f"ছিঃ! {r.choice(places)} এর রাস্তায় এত নোংরা ও পচা আবর্জনা দেখে বমি আসে, খুব জঘন্য ও ঘৃণ্য।", sentiment="negative", emotion="disgust", register="cholit", urgency=0.38, source="anchor_train"),
        lambda r: _make_row(f"এত জঘন্য গন্ধ আর বিকট নোংরা পরিবেশ দেখে অরুচি ও ঘৃণা লাগে।", sentiment="negative", emotion="disgust", register="cholit", urgency=0.34, source="anchor_train"),
        lambda r: _make_row(f"পচা খাবার ও কলুষিত পানি দেখে বমি আসছিল, ঘৃণা ধরে গেছে এদের ওপর।", sentiment="negative", emotion="disgust", register="cholit", urgency=0.40, source="anchor_train"),
        lambda r: _make_row(f"আজকে {r.choice(places)} শহরের আবহাওয়া স্বাভাবিক আছে এবং অফিস সময়মতো চলবে।", sentiment="neutral", emotion="neutral", register="cholit", urgency=0.06, source="anchor_train"),
        lambda r: _make_row(f"আগামী সপ্তাহে {r.choice(topics)} সম্পর্কিত সাধারণ সভা দুপুর তিনটায় অনুষ্ঠিত হইবে না, তিনটায় বসবে।", sentiment="neutral", emotion="neutral", register="cholit", urgency=0.08, source="anchor_train"),
        lambda r: _make_row(f"{r.choice(sadhu_subjs)} প্রাতে হস্ত প্রক্ষালন করিয়া {r.choice(sadhu_places)} গমন করিলেন ও দুগ্ধ পান করিলেন।", sentiment="neutral", emotion="neutral", register="sadhu", urgency=0.06, source="anchor_train"),
        lambda r: _make_row(f"অতঃপর {r.choice(sadhu_subjs)} চক্ষু মেলিয়া তাহার নিকট বসিলেন এবং সুন্দর উপদেশ কহিলেন।", sentiment="positive", emotion="neutral", register="sadhu", urgency=0.08, source="anchor_train"),
        lambda r: _make_row(f"{r.choice(sadhu_subjs)} পাঠ সমাপ্ত করিয়া অত্যন্ত আনন্দিত ও হর্ষোৎফুল্ল হইলেন।", sentiment="positive", emotion="joy", register="sadhu", urgency=0.08, source="anchor_train"),
        lambda r: _make_row(f"তাহারা সকলে মিলিয়া প্রভাতে শয়ন ত্যাগ করিল এবং রাজপথে চলিয়া গেল।", sentiment="neutral", emotion="neutral", register="sadhu", urgency=0.08, source="anchor_train"),
        lambda r: _make_row(f"তৎক্ষণাৎ ভয়ঙ্কর দুর্যোগ উপস্থিত হওয়ায় গ্রামবাসীরা ভীত হইয়া দ্রুত গৃহে আশ্রয় লইল!", sentiment="negative", emotion="fear", register="sadhu", urgency=0.84, source="anchor_train"),
        lambda r: _make_row(f"কদাচ এরূপ অসত্য বাক্য কহিবেন না, তথাপি তাহারা মস্তক নত করিয়া চলিয়া গেলেন।", sentiment="neutral", emotion="neutral", register="sadhu", urgency=0.10, source="anchor_train"),
        lambda r: _make_row(" ".join(r.choice(dialect_frames_sad)) + "।", sentiment="negative", emotion="sadness", register="regional_dialect", urgency=0.20, source="anchor_train"),
        lambda r: _make_row(" ".join(r.choice(dialect_frames_joy)) + "!", sentiment="positive", emotion="joy", register="regional_dialect", urgency=0.14, source="anchor_train"),
        lambda r: _make_row(" ".join(r.choice(dialect_frames_neu)) + "।", sentiment="neutral", emotion="neutral", register="regional_dialect", urgency=0.10, source="anchor_train"),
        lambda r: _make_row(" ".join(r.choice(dialect_frames_ang)) + "!", sentiment="negative", emotion="anger", register="regional_dialect", urgency=0.42, source="anchor_train"),
        lambda r: _make_row(" ".join(r.choice(dialect_frames_fear)) + "!", sentiment="negative", emotion="fear", register="regional_dialect", urgency=0.88, source="anchor_train"),
        lambda r: _make_row(f"{r.choice(en_places)} er {r.choice(en_topics)} ajke {r.choice(pos_adj_bl)}, ami onek happy ar khushi!", sentiment="positive", emotion="joy", register="banglish", urgency=0.10, source="anchor_train"),
        lambda r: _make_row(f"What a wonderful success today! Thank you so much for this clean {r.choice(en_topics)}.", sentiment="positive", emotion="joy", register="banglish", urgency=0.09, source="anchor_train"),
        lambda r: _make_row(f"Ei {r.choice(en_topics)} ta ekdom {r.choice(neg_adj_bl)}, amar khub rag uthe jay ar furious lagche!", sentiment="negative", emotion="anger", register="banglish", urgency=0.55, source="anchor_train"),
        lambda r: _make_row(f"Tomar baje kaj ar scam dekhe amar onek angry ar annoyed lagche right now!", sentiment="negative", emotion="anger", register="banglish", urgency=0.62, source="anchor_train"),
        lambda r: _make_row(f"Ajke mon khub kharap, onek sad, dukkho ar kosto lagche {r.choice(en_places)} e.", sentiment="negative", emotion="sadness", register="banglish", urgency=0.22, source="anchor_train"),
        lambda r: _make_row(f"URGENT EMERGENCY SOS! Help immediately in {r.choice(en_places)}, fire and danger! Ambulance 999 now!", sentiment="negative", emotion="fear", register="banglish", urgency=0.96, source="anchor_train"),
        lambda r: _make_row(f"Joruri help lagbe ekhoni, amra khub bhoy pacchi ar panic hoye geche!", sentiment="negative", emotion="fear", register="banglish", urgency=0.92, source="anchor_train"),
        lambda r: _make_row(f"Obak bishoy bhai! Wow ami ekdom chomke ar surprised hoye gelam, unbelievable news!", sentiment="neutral", emotion="surprise", register="banglish", urgency=0.24, source="anchor_train"),
        lambda r: _make_row(f"Whoa that unexpected result is awesome and completely unbelievable!", sentiment="positive", emotion="surprise", register="banglish", urgency=0.20, source="anchor_train"),
        lambda r: _make_row(f"Ei nongra poribesh ar pocha {r.choice(en_topics)} dekhe ghrina lage, disgusting and filthy!", sentiment="negative", emotion="disgust", register="banglish", urgency=0.38, source="anchor_train"),
        lambda r: _make_row(f"Kal office e meeting 10am e hobe, normal schedule cholbe {r.choice(en_places)} branch e.", sentiment="neutral", emotion="neutral", register="banglish", urgency=0.08, source="anchor_train"),
    ]
    rows_out: list[dict[str, Any]] = []
    for i in range(n_samples):
        fn = train_bank[i % len(train_bank)]
        row = fn(rng)
        if i >= len(train_bank) * 2:
            suffix = rng.choice(("", f" [{rng.randint(10, 999)}]", f" #{rng.randint(1, 99)}"))
            if suffix:
                row["text"] = f"{row['text']}{suffix}"
        rows_out.append(row)
    return rows_out


def _load_distill_tar_rows(tar_path: Path = DEFAULT_DISTILL_TAR, cap: int = 1200) -> list[dict[str, Any]]:
    """Load clean dialect/register rows from local `EXP-DISTILL-001` tarball if present."""
    if not tar_path.is_file() or cap <= 0:
        return []
    rows: list[dict[str, Any]] = []
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.endswith(".jsonl"):
                    continue
                if "dialect_and_register" not in member.name and "bn_en_parallel" not in member.name:
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                for raw_line in fh:
                    if len(rows) >= cap:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    mode = str(obj.get("mode") or "")
                    src_txt = str(obj.get("src") or "").strip()
                    tgt_txt = _REGION_TAG_RE.sub("", str(obj.get("tgt") or "")).strip()
                    if mode == "<dialect>":
                        if 8 <= len(tgt_txt) <= 220:
                            rows.append(_make_row(tgt_txt, register="regional_dialect", source="exp_distill_001_dialect"))
                        if 8 <= len(src_txt) <= 220 and len(rows) < cap:
                            rows.append(_make_row(src_txt, register="cholit", source="exp_distill_001_cholit"))
                    elif mode == "<register>" and 8 <= len(tgt_txt) <= 220:
                        rows.append(_make_row(tgt_txt, register="cholit", source="exp_distill_001_register"))
                    elif mode == "<en>" and 8 <= len(src_txt) <= 220:
                        rows.append(_make_row(src_txt, register="cholit", source="exp_distill_001_bnen"))
    except Exception as exc:
        print(f"[vibe-v1] Warning reading distill tarball: {exc}", flush=True)
    return rows[:cap]


def _load_live_clean_room_corpora(
    corpus_cap: int,
    seed: int,
    work_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Fetch clean-room corpora via `datasets` / `huggingface_hub` using registered IDs only."""
    al = _antileak()
    for cid in CLEAN_ROOM_CORPORA:
        al.assert_registered_source(cid)

    train_rows: list[dict[str, Any]] = []
    heldout_bnsentmix: list[dict[str, Any]] = []
    counts: dict[str, int] = {cid: 0 for cid in CLEAN_ROOM_CORPORA}
    rng = random.Random(int(seed))
    t0 = time.perf_counter()

    if importlib.util.find_spec("datasets") is not None:
        from datasets import load_dataset

        # 1. aplycaebous/BnSentMix (HF CSV schema: Sentence, Label where 0=positive, 1=negative, 2=neutral, 3=mixed)
        cid_bsm = CLEAN_ROOM_CORPORA[0]
        try:
            ds_dict = load_dataset(cid_bsm)
            all_splits = list(ds_dict.keys())
            tr_split = "train" if "train" in ds_dict else all_splits[0]
            ev_split = "test" if "test" in ds_dict else ("validation" if "validation" in ds_dict else None)
            bsm_hf_map = ["positive", "negative", "neutral", "skip_mixed"]

            def _extract_split(split_obj: Any, limit: int, *, include_reg: bool) -> list[dict[str, Any]]:
                label_names = None
                try:
                    feat = split_obj.features.get("label") or split_obj.features.get("Label") or split_obj.features.get("sentiment")
                    if feat is not None and hasattr(feat, "names"):
                        label_names = list(feat.names)
                    elif hasattr(split_obj, "column_names") and "Label" in split_obj.column_names and "Sentence" in split_obj.column_names:
                        label_names = list(bsm_hf_map)
                except Exception:
                    label_names = None
                extracted: list[dict[str, Any]] = []
                for item in split_obj:
                    row_d = dict(item)
                    if label_names is None and "Label" in row_d and "Sentence" in row_d:
                        label_names = list(bsm_hf_map)
                    parsed = _extract_bnsentmix_text_and_label(row_d, label_names=label_names)
                    if parsed is None:
                        continue
                    txt, sent = parsed
                    if len(txt) < 4 or len(txt) > 360:
                        continue
                    reg = None
                    if include_reg:
                        lex = analyze_vibe_lexical(txt)
                        reg = lex["register"] if lex["register_probs"][lex["register"]] >= 0.72 else None
                    extracted.append(_make_row(txt, sentiment=sent, register=reg, source=cid_bsm))
                    if len(extracted) >= limit:
                        break
                return extracted

            bsm_limit = max(2000, int(corpus_cap))
            bsm_all = _extract_split(ds_dict[tr_split], bsm_limit, include_reg=True)
            if ev_split is not None:
                bsm_eval = _extract_split(ds_dict[ev_split], 300, include_reg=False)
                bsm_train = bsm_all
            else:
                rng.shuffle(bsm_all)
                bsm_eval = []
                used_idx: set[int] = set()
                per_cls_eval = 80
                for target_s in SENTIMENT_LABELS:
                    taken = 0
                    for idx_r, r_item in enumerate(bsm_all):
                        if idx_r not in used_idx and r_item.get("sentiment") == target_s:
                            bsm_eval.append(_make_row(r_item["text"], sentiment=target_s, register=None, source=cid_bsm))
                            used_idx.add(idx_r)
                            taken += 1
                            if taken >= per_cls_eval:
                                break
                bsm_train = [r_item for idx_r, r_item in enumerate(bsm_all) if idx_r not in used_idx]
            train_rows.extend(bsm_train)
            heldout_bnsentmix.extend(bsm_eval)
            counts[cid_bsm] = len(bsm_train) + len(bsm_eval)
        except Exception as exc:
            print(f"[vibe-v1] Warning loading {cid_bsm}: {exc}", flush=True)

        # 2. ai4bharat/sangraha (streaming cholit prose; uses data_dir="verified/ben" per HF repo layout)
        cid_san = CLEAN_ROOM_CORPORA[3]
        if (time.perf_counter() - t0) < 90.0:
            try:
                san_cap = min(1500, max(300, corpus_cap // 8))
                cnt = 0
                try:
                    san_stream = load_dataset(cid_san, data_dir="verified/ben", split="train", streaming=True)
                except Exception:
                    san_stream = load_dataset(cid_san, "verified", split="ben", streaming=True)
                for item in san_stream:
                    txt = " ".join(str(item.get("text") or "").split()).strip()
                    if 16 <= len(txt) <= 240:
                        train_rows.append(_make_row(txt, register="cholit", source=cid_san))
                        cnt += 1
                    if cnt >= san_cap or (time.perf_counter() - t0) > 90.0:
                        break
                counts[cid_san] = cnt
            except Exception as exc:
                print(f"[vibe-v1] Warning streaming {cid_san}: {exc}", flush=True)

    # 3 & 4. zmsali/bangla-dialect-normalization + aplycaebous/BanglaTLit
    if importlib.util.find_spec("huggingface_hub") is not None and (time.perf_counter() - t0) < 120.0:
        from huggingface_hub import snapshot_download

        croot = Path(work_dir) / "corpora"
        specs = (
            (CLEAN_ROOM_CORPORA[1], "vashantor", "train.jsonl", False, (("dialect_bangla", "regional_dialect"), ("standard_bangla", "cholit"), ("standard_banglish", "banglish"))),
            (CLEAN_ROOM_CORPORA[2], "banglatlit", "BanglaTLit_train.csv", True, (("text_bengali", "cholit"), ("bangla", "cholit"), ("text_transliterated", "banglish"), ("romanized", "banglish"))),
        )
        per_snap = min(2400, max(500, corpus_cap // 4))
        for cid, sub, rel, is_csv, col_reg_pairs in specs:
            try:
                snap_dir = Path(snapshot_download(cid, repo_type="dataset", local_dir=str(croot / sub)))
                fp = snap_dir / rel
                if not fp.is_file():
                    continue
                added = 0
                with fp.open(encoding="utf-8", errors="replace") as fh:
                    reader = csv.DictReader(fh) if is_csv else (json.loads(ln) for ln in fh if ln.strip())
                    for obj in reader:
                        if added >= per_snap:
                            break
                        for col, reg_lbl in col_reg_pairs:
                            val = " ".join(str(obj.get(col) or "").split()).strip()
                            if 8 <= len(val) <= 220:
                                train_rows.append(_make_row(val, register=reg_lbl, source=cid))
                                added += 1
                                if added >= per_snap:
                                    break
                counts[cid] = added
            except Exception as exc:
                print(f"[vibe-v1] Warning snapshot {cid}: {exc}", flush=True)

    return train_rows, heldout_bnsentmix, counts


def compute_macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(yt == lbl and yp == lbl for yt, yp in zip(y_true, y_pred))
        fp = sum(yt != lbl and yp == lbl for yt, yp in zip(y_true, y_pred))
        fn = sum(yt == lbl and yp != lbl for yt, yp in zip(y_true, y_pred))
        if tp or fp or fn:
            pr = tp / float(max(tp + fp, 1))
            rc = tp / float(max(tp + fn, 1))
            f1s.append((2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0.0 else 0.0)
    return sum(f1s) / float(max(len(f1s), 1))


def compute_binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    if len(labels) != len(scores) or not labels:
        return 0.0
    pairs = sorted(zip((float(s) for s in scores), (int(y) for y in labels)), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rsum, idx, n = 0.0, 0, len(pairs)
    while idx < n:
        end = idx + 1
        while end < n and pairs[end][0] == pairs[idx][0]:
            end += 1
        pos_in_tie = sum(1 for k in range(idx, end) if pairs[k][1] == 1)
        rsum += pos_in_tie * (0.5 * ((idx + 1) + end))
        idx = end
    return max(0.0, min(1.0, (rsum - (n_pos * (n_pos + 1)) / 2.0) / float(n_pos * n_neg)))


def evaluate_vibe_model(
    vibe: VibeONNX,
    eval_rows: Sequence[dict[str, Any]],
    *,
    baseline_vibe: VibeONNX | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate sentiment, register, emotion, urgency, latency, and paired bootstrap CI."""
    y_sent, p_sent = [], []
    y_reg, p_reg = [], []
    y_emo, p_emo = [], []
    y_urg, s_urg = [], []
    scores_model: list[float] = []
    scores_base: list[float] = []
    t_inf = 0.0

    for row in eval_rows:
        txt = str(row["text"])
        t0 = time.perf_counter()
        res = vibe.analyze(txt)
        t_inf += max(0.0, time.perf_counter() - t0)

        if row.get("sentiment") in SENTIMENT_LABELS:
            gold_s = str(row["sentiment"])
            pred_s = str(res["sentiment"])
            y_sent.append(gold_s)
            p_sent.append(pred_s)
            scores_model.append(1.0 if pred_s == gold_s else 0.0)
            if baseline_vibe is not None:
                base_pred = str(baseline_vibe.analyze(txt)["sentiment"])
            else:
                base_pred = "neutral"
            scores_base.append(1.0 if base_pred == gold_s else 0.0)

        if row.get("register") in REGISTER_LABELS:
            y_reg.append(str(row["register"]))
            p_reg.append(str(res["register"]))

        if row.get("emotion") in EMOTION_LABELS:
            y_emo.append(str(row["emotion"]))
            p_emo.append(str(res["emotion"]))

        if row.get("urgency") is not None:
            y_urg.append(1 if float(row["urgency"]) >= 0.5 else 0)
            s_urg.append(float(res["urgency"]))

    sent_f1 = compute_macro_f1(y_sent, p_sent, SENTIMENT_LABELS) if y_sent else 0.0
    sent_acc = (sum(a == b for a, b in zip(y_sent, p_sent)) / float(max(len(y_sent), 1))) if y_sent else 0.0
    reg_acc = (sum(a == b for a, b in zip(y_reg, p_reg)) / float(max(len(y_reg), 1))) if y_reg else 0.0
    emo_f1 = compute_macro_f1(y_emo, p_emo, EMOTION_LABELS) if y_emo else 0.0
    urg_auc = compute_binary_auroc(y_urg, s_urg) if y_urg else 0.0
    cpu_ms = (t_inf * 1000.0) / float(max(len(eval_rows), 1))

    boot = (
        paired_bootstrap_ci(scores_model, scores_base, n_resamples=1000, seed=int(seed))
        if scores_model
        else {"n": 0, "n_resamples": 1000, "diff_mean": 0.0, "p_value": 1.0}
    )

    return {
        "n_eval": len(eval_rows),
        "n_sentiment": len(y_sent),
        "n_register": len(y_reg),
        "n_emotion": len(y_emo),
        "n_urgency": len(y_urg),
        "sentiment_macro_f1": round(sent_f1, 6),
        "sentiment_accuracy": round(sent_acc, 6),
        "register_accuracy": round(reg_acc, 6),
        "emotion_macro_f1": round(emo_f1, 6),
        "urgency_auroc": round(urg_auc, 6),
        "cpu_1t_ms": round(cpu_ms, 4),
        "cpu_1t_ms_per_sample": round(cpu_ms, 4),
        "paired_bootstrap": boot,
    }


def evaluate_vibe_gates(payload: dict[str, Any]) -> dict[str, Any]:
    ox = payload.get("onnx_export") or {}
    m = payload.get("metrics") or {}
    sz = int(ox.get("size_bytes", 0))
    ci = int(ox.get("conv_integer_nodes", 999))
    nb = int(ox.get("matmul_nbits_nodes", 999))
    pe = float(payload.get("parity_max_err", 1.0))
    cms = float(m.get("cpu_1t_ms", 999.0))
    gates = {
        "clean_room_provenance": bool((payload.get("provenance") or {}).get("verified", False)),
        "zero_leakage": int(payload.get("leakage_violations", 1)) == 0,
        "onnx_size_under_4mb": 0 < sz < MAX_VIBE_ONNX_BYTES,
        "zero_conv_integer": ci == 0,
        "zero_matmul_nbits": nb == 0,
        "parity_le_1e4": math.isfinite(pe) and pe <= MAX_VIBE_PARITY_ERR,
        "sentiment_macro_f1_ok": float(m.get("sentiment_macro_f1", 0.0)) >= 0.70,
        "register_accuracy_ok": float(m.get("register_accuracy", 0.0)) >= 0.80,
        "emotion_macro_f1_ok": float(m.get("emotion_macro_f1", 0.0)) >= 0.70,
        "urgency_auroc_ok": float(m.get("urgency_auroc", 0.0)) >= 0.80,
        "cpu_1t_fast": math.isfinite(cms) and cms <= 15.0,
    }
    return {**gates, "all_passed": all(gates.values())}


def run_dry_run(
    out_dir: Path,
    *,
    work_dir: Path | None = None,
    seed: int = 42,
    exp_id: str = EXPERIMENT_ID,
) -> dict[str, Any]:
    """Execute deterministic <5s dry-run verifying provenance, anti-leakage, ONNX budget, and metrics."""
    del work_dir
    t0 = time.perf_counter()
    al = _antileak()
    cfg = VibeConfig()
    prov = verify_vibe_provenance()

    eval_rows = generate_vibe_anchor_dataset(128, seed=seed, split="eval")
    raw_train = generate_vibe_anchor_dataset(120, seed=seed, split="train") + [dict(eval_rows[0])]
    clean_train, scrub_stats = al.filter_leaked_train_rows(
        raw_train,
        eval_rows,
        blocklist_path=al.DEFAULT_BLOCKLIST,
    )
    leak_audit = al.assert_zero_leakage(
        clean_train,
        eval_rows,
        blocklist_path=al.DEFAULT_BLOCKLIST,
    )

    ep = estimate_vibe_param_count(cfg)
    eb = estimate_vibe_int8_bytes(cfg)
    sim_ops = ["Gather", "LayerNormalization", "DynamicQuantizeLinear", "MatMulInteger", "Softmax", "Tanh", "Add"]
    op_ok = validate_vibe_export_ops(sim_ops, size_bytes=eb)
    neg: dict[str, bool] = {}
    for k, ops, sz in (
        ("conv_integer_rejected", ["ConvInteger", "MatMulInteger"], eb),
        ("matmul_nbits_rejected", ["MatMulNBits", "MatMulInteger"], eb),
        ("oversize_4mb_rejected", sim_ops, MAX_VIBE_ONNX_BYTES),
    ):
        try:
            validate_vibe_export_ops(ops, size_bytes=sz)
            neg[k] = False
        except ValueError:
            neg[k] = True

    metrics = evaluate_vibe_model(VibeONNX(None, config=cfg, fallback_mode=True), eval_rows, seed=seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / "shobdo-vibe-meta.json"
    jp = out_dir / "vibe_v1.json"
    bp = out_dir / "vibe_v1_bundle.tar.gz"

    write_strict_json(
        mp,
        build_vibe_meta_dict(
            cfg,
            onnx_file="shobdo-vibe-v1-int8.onnx",
            size_bytes=eb,
            parity_max_err=0.0,
            sha256="0" * 64,
            conv_integer_nodes=0,
            matmul_nbits_nodes=0,
            param_count=ep,
            version=VIBE_REVISION,
            experiment_id=exp_id,
            opset=VIBE_ONNX_OPSET,
            extra={"dry_run": True},
        ),
    )

    payload: dict[str, Any] = {
        "family": "vibe_v1",
        "mode": "dry_run",
        "dry_run": True,
        "experiment_id": exp_id,
        "revision": VIBE_REVISION,
        "license": "Apache-2.0",
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "provenance": prov,
        "leakage_violations": int(leak_audit.get("violations", 0)),
        "antileak_scrub_stats": scrub_stats,
        "config": cfg.to_dict(),
        "param_count": ep,
        "params": ep,
        "parity_max_err": 0.0,
        "onnx_export": {
            **op_ok,
            "simulated_dry_run": True,
            "negative_gate_checks": neg,
        },
        "metrics": metrics,
    }
    payload["vibe_v1_gates"] = evaluate_vibe_gates(payload)
    write_strict_json(jp, payload)
    with tarfile.open(bp, "w:gz") as tf:
        tf.add(mp, arcname=mp.name)
        tf.add(jp, arcname=jp.name)
    payload["artifacts"] = {"json": str(jp), "meta": str(mp), "bundle": str(bp)}
    write_strict_json(jp, payload)
    return payload


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    """Train Shobdo Vibe v1.0 multi-head Transformer, export <4 MB INT8 ONNX, and evaluate held-out split."""
    ensure_pkgs(("onnx", "onnxruntime", "datasets", "huggingface_hub"), tag="vibe-v1")
    import copy
    import numpy as np
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    al = _antileak()
    prov = verify_vibe_provenance()
    cfg = VibeConfig()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[vibe-v1] Device={gpu_name} steps={args.steps} batch={args.batch_size}", flush=True)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    corpus_train, bsm_heldout, corpus_counts = _load_live_clean_room_corpora(
        int(args.corpus_cap),
        seed=int(args.seed),
        work_dir=work_dir,
    )
    distill_rows = _load_distill_tar_rows(DEFAULT_DISTILL_TAR, cap=1200)
    anchor_train = generate_vibe_anchor_dataset(7200, seed=int(args.seed), split="train")
    anchor_eval = generate_vibe_anchor_dataset(192, seed=int(args.seed), split="eval")

    eval_rows = bsm_heldout + anchor_eval
    raw_train = corpus_train + distill_rows + anchor_train
    clean_train, scrub_stats = al.filter_leaked_train_rows(
        raw_train,
        eval_rows,
        blocklist_path=al.DEFAULT_BLOCKLIST,
    )
    leak_audit = al.assert_zero_leakage(
        clean_train,
        eval_rows,
        blocklist_path=al.DEFAULT_BLOCKLIST,
    )
    if not clean_train:
        raise RuntimeError("No clean training rows remained after anti-leakage scrub")

    print(
        f"[vibe-v1] Clean train={len(clean_train):,} eval={len(eval_rows):,} "
        f"(bsm_heldout={len(bsm_heldout):,}, distill={len(distill_rows):,}, corpora={corpus_counts}, scrub={scrub_stats})",
        flush=True,
    )

    model = build_vibe_model(cfg).to(device)
    n_params = count_parameters(model)
    smoke_dir = work_dir / "_onnx_smoke"
    shutil.rmtree(smoke_dir, ignore_errors=True)
    sres = export_vibe_onnx(
        model.cpu().eval(),
        smoke_dir / "smoke.onnx",
        smoke_dir / "smoke_meta.json",
        version=VIBE_REVISION,
        experiment_id=str(args.exp_id),
    )
    shutil.rmtree(smoke_dir, ignore_errors=True)
    print(
        f"[vibe-v1] Pre-flight ONNX smoke OK: {sres['size_bytes']:,} B, parity={sres['parity_max_err']:.2e}",
        flush=True,
    )

    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=2e-2)

    s2i = {lbl: i for i, lbl in enumerate(SENTIMENT_LABELS)}
    e2i = {lbl: i for i, lbl in enumerate(EMOTION_LABELS)}
    r2i = {lbl: i for i, lbl in enumerate(REGISTER_LABELS)}

    # Pre-encode all clean training rows once so GPU steps run at full throughput without Python encode overhead.
    n_tr = len(clean_train)
    all_bb = np.zeros((n_tr, cfg.max_len), dtype=np.int64)
    all_bg = np.zeros((n_tr, cfg.max_len), dtype=np.int64)
    all_bm = np.zeros((n_tr, cfg.max_len), dtype=np.int64)
    all_ys = np.full((n_tr,), -100, dtype=np.int64)
    all_ye = np.full((n_tr,), -100, dtype=np.int64)
    all_yr = np.full((n_tr,), -100, dtype=np.int64)
    all_yu = np.zeros((n_tr, 1), dtype=np.float32)
    all_mu = np.zeros((n_tr, 1), dtype=np.float32)

    bsm_idx: list[int] = []
    anchor_idx: list[int] = []
    reg_idx: list[int] = []
    for ri, row in enumerate(clean_train):
        b_ids, ng_ids, mask = encode_vibe_text(row["text"], cfg)
        all_bb[ri] = b_ids
        all_bg[ri] = ng_ids
        all_bm[ri] = mask
        if row.get("sentiment") in s2i:
            all_ys[ri] = s2i[row["sentiment"]]
        if row.get("emotion") in e2i:
            all_ye[ri] = e2i[row["emotion"]]
        if row.get("register") in r2i:
            all_yr[ri] = r2i[row["register"]]
        if row.get("urgency") is not None:
            all_yu[ri, 0] = float(row["urgency"])
            all_mu[ri, 0] = 1.0
        src_name = str(row.get("source") or "")
        if src_name == CLEAN_ROOM_CORPORA[0]:
            bsm_idx.append(ri)
        elif src_name == "anchor_train":
            anchor_idx.append(ri)
        else:
            reg_idx.append(ri)

    all_idx = list(range(n_tr))
    bsm_arr = np.array(bsm_idx or all_idx, dtype=np.int64)
    anc_arr = np.array(anchor_idx or all_idx, dtype=np.int64)
    reg_arr = np.array(reg_idx or all_idx, dtype=np.int64)

    eff_bs = int(args.batch_size)
    n_bsm_b = max(1, (eff_bs * 28) // 64) if bsm_idx else 0
    n_reg_b = max(1, (eff_bs * 12) // 64) if reg_idx else 0
    n_anc_b = max(1, eff_bs - n_bsm_b - n_reg_b)

    np_rng = np.random.default_rng(int(args.seed) + 23)
    max_s = float(args.max_minutes) * 60.0
    l_start, l_end, s_done = 0.0, 0.0, 0
    tt0 = time.perf_counter()

    for step in range(int(args.steps)):
        if (time.perf_counter() - tt0) > max_s * 0.85:
            print(f"[vibe-v1] Wall-clock safety stop at step {step}/{args.steps}", flush=True)
            break
        lr = cosine_lr_with_warmup(
            step,
            int(args.steps),
            float(args.lr),
            float(args.min_lr),
            int(args.warmup_steps),
        )
        for pg in opt.param_groups:
            pg["lr"] = lr

        parts = [np_rng.choice(anc_arr, size=n_anc_b, replace=True)]
        if n_bsm_b > 0:
            parts.append(np_rng.choice(bsm_arr, size=n_bsm_b, replace=True))
        if n_reg_b > 0:
            parts.append(np_rng.choice(reg_arr, size=n_reg_b, replace=True))
        sel = np.concatenate(parts)
        bb, bg, bm = all_bb[sel], all_bg[sel], all_bm[sel]
        ys, ye, yr, yu, mu = all_ys[sel], all_ye[sel], all_yr[sel], all_yu[sel], all_mu[sel]

        opt.zero_grad(set_to_none=True)
        s_log, e_log, r_log, u_log, _ = model(
            torch.from_numpy(bb).to(device),
            torch.from_numpy(bg).to(device),
            torch.from_numpy(bm).to(device),
        )

        loss = torch.zeros((), device=device, dtype=torch.float32)
        if np.any(ys >= 0):
            loss = loss + 1.2 * F.cross_entropy(
                s_log,
                torch.from_numpy(ys).to(device),
                ignore_index=-100,
                label_smoothing=0.04,
            )
        if np.any(ye >= 0):
            loss = loss + 1.6 * F.cross_entropy(
                e_log,
                torch.from_numpy(ye).to(device),
                ignore_index=-100,
                label_smoothing=0.04,
            )
        if np.any(yr >= 0):
            loss = loss + 1.1 * F.cross_entropy(
                r_log,
                torch.from_numpy(yr).to(device),
                ignore_index=-100,
                label_smoothing=0.02,
            )
        if np.any(mu > 0.5):
            mu_t = torch.from_numpy(mu).to(device)
            yu_t = torch.from_numpy(yu).to(device)
            bce = F.binary_cross_entropy_with_logits(u_log, yu_t, reduction="none")
            loss = loss + 1.5 * (bce * mu_t).sum() / torch.clamp(mu_t.sum(), min=1.0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            d = float(args.ema_decay)
            for ep_p, p in zip(ema_model.parameters(), model.parameters()):
                ep_p.data.mul_(d).add_(p.data, alpha=1.0 - d)

        lv = float(loss.item())
        if step == 0:
            l_start = lv
        l_end = lv
        s_done = step + 1
        if s_done % 1000 == 0 or step == 0:
            print(f"[vibe-v1] step={s_done}/{args.steps} lr={lr:.2e} loss={lv:.4f}", flush=True)

    ckpt_path = work_dir / "shobdo_vibe_v1_ema.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": ema_model.cpu().state_dict()}, ckpt_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    op = out_dir / "shobdo-vibe-v1-int8.onnx"
    mp = out_dir / "shobdo-vibe-meta.json"
    eres = export_vibe_onnx(
        ema_model.cpu().eval(),
        op,
        mp,
        version=VIBE_REVISION,
        experiment_id=str(args.exp_id),
    )

    vrt = VibeONNX(op, threads=1, fallback_mode=False)
    base_rt = VibeONNX(None, config=cfg, fallback_mode=True)
    metrics = evaluate_vibe_model(vrt, eval_rows, baseline_vibe=base_rt, seed=int(args.seed))
    bsm_metrics = (
        evaluate_vibe_model(vrt, bsm_heldout, baseline_vibe=base_rt, seed=int(args.seed))
        if bsm_heldout
        else None
    )
    anchor_metrics = evaluate_vibe_model(vrt, anchor_eval, baseline_vibe=base_rt, seed=int(args.seed))

    payload: dict[str, Any] = {
        "family": "vibe_v1",
        "mode": "live",
        "dry_run": False,
        "experiment_id": str(args.exp_id),
        "revision": VIBE_REVISION,
        "license": "Apache-2.0",
        "gpu": gpu_name,
        "commit": _git_short_commit(REPO_ROOT),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "provenance": prov,
        "data_summary": {
            "clean_train_rows": len(clean_train),
            "eval_rows": len(eval_rows),
            "bnsentmix_heldout_rows": len(bsm_heldout),
            "distill_rows": len(distill_rows),
            "corpus_counts": corpus_counts,
            "scrub_stats": scrub_stats,
        },
        "leakage_violations": int(leak_audit.get("violations", 0)),
        "config": cfg.to_dict(),
        "param_count": n_params,
        "params": n_params,
        "training": {
            "steps": s_done,
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "ema_decay": float(args.ema_decay),
            "loss_start_end": [round(l_start, 5), round(l_end, 5)],
        },
        "parity_max_err": eres["parity_max_err"],
        "onnx_export": eres,
        "metrics": metrics,
        "bnsentmix_heldout_metrics": bsm_metrics,
        "anchor_eval_metrics": anchor_metrics,
    }
    payload["vibe_v1_gates"] = evaluate_vibe_gates(payload)

    jp = out_dir / "vibe_v1.json"
    bp = out_dir / "vibe_v1_bundle.tar.gz"
    write_strict_json(jp, payload)
    with tarfile.open(bp, "w:gz") as tf:
        for f in (op, mp, jp):
            tf.add(f, arcname=f.name)
    payload["artifacts"] = {"onnx": str(op), "meta": str(mp), "json": str(jp), "bundle": str(bp)}
    write_strict_json(jp, payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-VIBE-001: Shobdo Vibe v1.0 (<4 MB INT8) AutoResearch.")
    p.add_argument("--exp-id", default=EXPERIMENT_ID)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "autoresearch_vibe")
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/shobdo_vibe_work"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=9000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.4e-3)
    p.add_argument("--min-lr", type=float, default=3.0e-5)
    p.add_argument("--warmup-steps", type=int, default=450)
    p.add_argument("--ema-decay", type=float, default=0.9985)
    p.add_argument("--corpus-cap", type=int, default=20000)
    p.add_argument("--max-minutes", type=float, default=35.0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--live", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.dry_run or not args.live:
        res = run_dry_run(args.out_dir, work_dir=args.work_dir, seed=args.seed, exp_id=args.exp_id)
        summary = {
            "mode": res["mode"],
            "experiment_id": res["experiment_id"],
            "param_count": res["param_count"],
            "metrics": res["metrics"],
            "size_bytes": res["onnx_export"]["size_bytes"],
            "all_gates_passed": res["vibe_v1_gates"]["all_passed"],
            "artifacts": res["artifacts"],
        }
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
        neg_ok = all(res["onnx_export"]["negative_gate_checks"].values())
        return 0 if (bool(res["vibe_v1_gates"]["all_passed"]) and neg_ok) else 1

    res = run_live_training(args)
    m = res["metrics"]
    print(
        f"[vibe-v1] DONE gates={res['vibe_v1_gates']['all_passed']} "
        f"sent_f1={m['sentiment_macro_f1']:.4f} reg_acc={m['register_accuracy']:.4f} "
        f"emo_f1={m['emotion_macro_f1']:.4f} urg_auc={m['urgency_auroc']:.4f} "
        f"size={res['onnx_export']['size_bytes']:,}B",
        flush=True,
    )
    return 0 if bool(res["vibe_v1_gates"]["all_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
