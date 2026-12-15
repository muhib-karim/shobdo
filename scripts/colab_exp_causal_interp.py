#!/usr/bin/env python3
"""EXP-INTERP-002: Causal Mechanistic Interpretability, Universal Transformer ACT, and Multi-Thread Roofline.

Publication-grade mechanistic interpretability and production systems benchmark suite for Shobdo v1.0.0:
  1. act      -- Universal Transformer Adaptive Compute (ACT) Loop 1..4 Early-Exit Pareto Frontier across
                 all 10 Sense v2.0 modes via ONNX graph surgery on the real shipped encoder + decoder.
  2. patching -- Causal Activation Patching at Loop boundaries l in {1, 2, 3, 4} over matched 5-region
                 Bangladeshi dialect minimal pairs, plus Layerwise Representation Probing (Fisher ratio,
                 Silhouette score, grouped-CV Ridge linear probe, and cross-loop Linear CKA).
  3. roofline -- Multi-thread CPU production roofline (1T/2T/4T/8T) with P50/P95/P99 tail latency,
                 Amdahl parallel efficiency, throughput (QPS), and peak RSS across all 5 ONNX engines.
  4. ptq      -- Layerwise PTQ sensitivity, per-module Weight SQNR (dB), dynamic range, kurtosis, and
                 INT8 vs FP32 architectural anatomy across all 7 shipped ONNX shards.

Top-level imports are strictly Python standard library only. Heavy runtime libraries (numpy, onnx,
onnxruntime, huggingface_hub) are lazily imported inside live runners. Supports --dry-run (zero
network/GPU/torch/ort/onnx) and emits strict finite JSON (allow_nan=False) to causal_interp_v2.json.
"""

from __future__ import annotations

import argparse
from array import array as std_array
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import resource
import statistics
import struct
import sys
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

EXPERIMENT_ID = "EXP-INTERP-002"
SCHEMA_VERSION = 2
OUTPUT_FILENAME = "causal_interp_v2.json"

ALL_EXPERIMENTS: tuple[str, ...] = ("act", "patching", "roofline", "ptq")

SENSE_10_MODES: tuple[str, ...] = (
    "<punct>",
    "<norm>",
    "<g2p>",
    "<roman>",
    "<fix>",
    "<bn>",
    "<mix>",
    "<dialect>",
    "<register>",
    "<en>",
)

BANGLA_REGIONS: tuple[str, ...] = (
    "Barishal",
    "Chittagong",
    "Mymensingh",
    "Noakhali",
    "Sylhet",
)

PTQ_MODULES: tuple[str, ...] = (
    "attention",
    "ffn",
    "conv",
    "dsp_vocoder",
    "embedding",
    "output_head",
    "norm",
)

SHIPPED_SHARDS: tuple[dict[str, str], ...] = (
    {
        "id": "voice_v2_lite",
        "family": "voice",
        "label": "Voice v2 Lite",
        "filename": "shobdo-voice-v2-lite-int8.onnx",
        "quant_strategy": "safe_int8_fp32_dsp",
    },
    {
        "id": "voice_v2_pro",
        "family": "voice",
        "label": "Voice v2 Pro-A",
        "filename": "shobdo-voice-v2-pro-int8.onnx",
        "quant_strategy": "safe_int8_fp32_dsp",
    },
    {
        "id": "sense_v2_encoder",
        "family": "sense",
        "label": "Sense v2 Enc",
        "filename": "shobdo-sense-encoder-int8.onnx",
        "quant_strategy": "pure_int8_looped",
    },
    {
        "id": "sense_v2_decoder",
        "family": "sense",
        "label": "Sense v2 Dec",
        "filename": "shobdo-sense-decoder-int8.onnx",
        "quant_strategy": "pure_int8_tied_emb",
    },
    {
        "id": "ear_v14_fc22",
        "family": "ear",
        "label": "Ear v1.4 FC22",
        "filename": "shobdo-ear-fc22-int8.onnx",
        "quant_strategy": "selective_int8_causal",
    },
    {
        "id": "read_v21_det",
        "family": "read",
        "label": "Read v2.1 Det",
        "filename": "shobdo-read-det-int8.onnx",
        "quant_strategy": "fp32_dbnet_lite",
    },
    {
        "id": "read_v21_rec",
        "family": "read",
        "label": "Read v2.1 Rec",
        "filename": "shobdo-read-rec-int8.onnx",
        "quant_strategy": "selective_int8_svtr_lcnet",
    },
)

ROOFLINE_ENGINES: tuple[str, ...] = (
    "voice_v2_lite",
    "voice_v2_pro",
    "sense_v2_10mode",
    "ear_v14_320ms",
    "read_v21_page",
)

VOICE_ROOFLINE_PROBES: tuple[str, ...] = (
    "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।",
    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
    "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।",
    "ড. মো. করিমের জ্বর ৯৮.৬°F।",
)

# Curated multi-sentence probes covering all 10 Sense v2.0 modes (8 probes per mode = 80 probes).
BUILTIN_SENSE_MODE_PROBES: dict[str, tuple[tuple[str, str], ...]] = {
    "<punct>": (
        ("আমি কাল ঢাকা যাব তুমি কি যাবে", "আমি কাল ঢাকা যাব। তুমি কি যাবে?"),
        ("আজ আকাশে অনেক মেঘ জমেছে বৃষ্টি হতে পারে", "আজ আকাশে অনেক মেঘ জমেছে, বৃষ্টি হতে পারে।"),
        ("রবীন্দ্রনাথ ঠাকুর বাংলা সাহিত্যের অন্যতম শ্রেষ্ঠ কবি", "রবীন্দ্রনাথ ঠাকুর বাংলা সাহিত্যের অন্যতম শ্রেষ্ঠ কবি।"),
        ("তুমি কখন বাড়ি ফিরবে আমাকে জানিও", "তুমি কখন বাড়ি ফিরবে, আমাকে জানিও।"),
        ("বাংলাদেশের রাজধানী ঢাকা এবং এটি বুড়িগঙ্গা নদীর তীরে অবস্থিত", "বাংলাদেশের রাজধানী ঢাকা এবং এটি বুড়িগঙ্গা নদীর তীরে অবস্থিত।"),
        ("সকালে ঘুম থেকে উঠে আমি চা খাই তারপর অফিসে যাই", "সকালে ঘুম থেকে উঠে আমি চা খাই, তারপর অফিসে যাই।"),
        ("কী সুন্দর দৃশ্য দেখে মন ভরে গেল", "কী সুন্দর দৃশ্য! দেখে মন ভরে গেল।"),
        ("আমরা সবাই মিলে বইমেলায় ঘুরতে গিয়েছিলাম", "আমরা সবাই মিলে বইমেলায় ঘুরতে গিয়েছিলাম।"),
    ),
    "<norm>": (
        ("আজকে খরচ হয়েছে ৳১,২৫০ টাকা।", "আজকে খরচ হয়েছে এক হাজার দুইশো পঞ্চাশ টাকা।"),
        ("তার জন্ম ১৯৯৫ সালে ঢাকায়।", "তার জন্ম উনিশশো পঁচানব্বই সালে ঢাকায়।"),
        ("ড. করিমের জ্বর ৯৮.৬ ডিগ্রি।", "ডক্টর করিমের জ্বর আটানব্বই দশমিক ছয় ডিগ্রি।"),
        ("সকাল ৮:৩০ টায় মিটিং শুরু হবে।", "সকাল আটটা ত্রিশ টায় মিটিং শুরু হবে।"),
        ("বইটির দাম ৩৫০ টাকা মাত্র।", "বইটির দাম তিনশো পঞ্চাশ টাকা মাত্র।"),
        ("পরীক্ষায় সে ৯৫% নম্বর পেয়েছে।", "পরীক্ষায় সে পঁচানব্বই শতাংশ নম্বর পেয়েছে।"),
        ("আমাদের স্কুলে ৫০০ জন ছাত্রছাত্রী আছে।", "আমাদের স্কুলে পাঁচশো জন ছাত্রছাত্রী আছে।"),
        ("ট্রেনটি বিকাল ৪:১৫ টায় ছাড়বে।", "ট্রেনটি বিকাল চারটা পনেরো টায় ছাড়বে।"),
    ),
    "<g2p>": (
        ("বিজ্ঞান ও শিক্ষা", "biggan o Sikkha"),
        ("আমি বাংলায় গান গাই", "ami baNlay gan gai"),
        ("আকাশে চাঁদ উঠেছে", "akaSe ca~d uqhece"),
        ("বাংলাদেশের রাজধানী ঢাকা", "baNladeSer rajdhani qhaka"),
        ("সকালে বৃষ্টি হচ্ছে", "SOkale briSqi hocce"),
        ("পদ্মা নদীর তীরে", "pOdda nodir tire"),
        ("কবিতা আর গল্প", "kobita ar gOlpo"),
        ("নতুন বছরের শুভেচ্ছা", "notun bOcorer Subhecca"),
    ),
    "<roman>": (
        ("আমি বাংলায় গান গাই।", "ami banglay gan gai."),
        ("তুমি কেমন আছো?", "tumi kemon acho?"),
        ("বাংলাদেশ আমার প্রিয় দেশ।", "bangladesh amar priyo desh."),
        ("আজকে অনেক গরম পড়েছে।", "ajke onek gorom poreche."),
        ("আমরা কাল স্কুলে যাব।", "amra kal skule jabo."),
        ("বই পড়া আমার খুব ভালো লাগে।", "boi pora amar khub bhalo lage."),
        ("সকালে সূর্য পূর্ব দিকে ওঠে।", "sokale surjo purbo dike othe."),
        ("আমার বন্ধুর নাম রাহুল।", "amar bondhur nam rahul."),
    ),
    "<fix>": (
        ("আমি আজ সকালে বারি যাব।", "আমি আজ সকালে বাড়ি যাব।"),
        ("আকাস অনেক পরিস্কার আজকে।", "আকাশ অনেক পরিষ্কার আজকে।"),
        ("আমি পরিক্ষা দিয়ে বাসায় ফিরেছি।", "আমি পরীক্ষা দিয়ে বাসায় ফিরেছি।"),
        ("ব্রিস্টি পরলে রাস্তা ভিজা হয়ে যায়।", "বৃষ্টি পড়লে রাস্তা ভেজা হয়ে যায়।"),
        ("ধন্নবাদ আপনাকে অনেক সাহায্য করার জন্য।", "ধন্যবাদ আপনাকে অনেক সাহায্য করার জন্য।"),
        ("নদির পানি আজ খুব বর হয়ে গেছে।", "নদীর পানি আজ খুব বড় হয়ে গেছে।"),
        ("কাটা ফুটে আমার পায়ে ব্যথা করছে।", "কাঁটা ফুটে আমার পায়ে ব্যথা করছে।"),
        ("আমাদের সরির সুস্থ রাখা খুব জরুরি।", "আমাদের শরীর সুস্থ রাখা খুব জরুরি।"),
    ),
    "<bn>": (
        ("ami banglay gan gai", "আমি বাংলায় গান গাই"),
        ("tumi kemon acho ajke?", "তুমি কেমন আছো আজকে?"),
        ("amader desher nam bangladesh", "আমাদের দেশের নাম বাংলাদেশ"),
        ("kal sokale ami dhaka jabo", "কাল সকালে আমি ঢাকা যাব"),
        ("bairer abohawa aj khub sundor", "বাইরের আবহাওয়া আজ খুব সুন্দর"),
        ("amar khub khida legeche ekhon", "আমার খুব খিদা লেগেছে এখন"),
        ("boi pora khub bhalo obhyas", "বই পড়া খুব ভালো অভ্যাস"),
        ("ratre chad onek alo dey", "রাতে চাঁদ অনেক আলো দেয়"),
    ),
    "<mix>": (
        ("kal amar office e meeting ache", "কাল আমার office-এ meeting আছে।"),
        ("tumi email ta check kore confirm koro", "তুমি email-টা check করে confirm করো।"),
        ("amar laptop er battery charge shesh hoye geche", "আমার laptop-এর battery charge শেষ হয়ে গেছে।"),
        ("amader project er deadline kal sokale", "আমাদের project-এর deadline কাল সকালে।"),
        ("please file ta drive e upload kore link share koro", "Please file-টা drive-এ upload করে link share করো।"),
        ("aj traffic onek beshi tai train miss hoyeche", "আজ traffic অনেক বেশি তাই train miss হয়েছে।"),
        ("doctor hospital e patient er report check korchen", "Doctor hospital-এ patient-এর report check করছেন।"),
        ("notun app update download kore install koro", "নতুন app update download করে install করো।"),
    ),
    "<dialect>": (
        ("তোর নাম কিতা?", "[Sylhet] তোমার নাম কী? | What is your name?"),
        ("আঁই ভাত খাইয়ুম।", "[Chittagong] আমি ভাত খাব। | I will eat rice."),
        ("আঁই বাজারত যাইতাম।", "[Noakhali] আমি বাজারে যাব। | I will go to the market."),
        ("মুই এহন বাড়ি যামু।", "[Barishal] আমি এখন বাড়ি যাব। | I will go home now."),
        ("তুই কই যাইতাছস?", "[Mymensingh] তুমি কোথায় যাচ্ছ? | Where are you going?"),
        ("আঁর বাড়ি সিলেটত।", "[Sylhet] আমার বাড়ি সিলেটে। | My home is in Sylhet."),
        ("তুঁই কেন আছো?", "[Chittagong] তুমি কেমন আছো? | How are you?"),
        ("মোগো বাড়ি বরিশালে।", "[Barishal] আমাদের বাড়ি বরিশালে। | Our home is in Barishal."),
    ),
    "<register>": (
        ("তাহারা বিদ্যালয়ে যাইতেছে।", "তারা বিদ্যালয়ে যাচ্ছে।"),
        ("আমি তাহাকে একটি পুস্তক দিয়াছিলাম।", "আমি তাকে একটি বই দিয়েছিলাম।"),
        ("সে প্রতিদিন প্রভাতে নদী তীরে ভ্রমণ করিত।", "সে প্রতিদিন সকালে নদীর তীরে ঘুরত।"),
        ("আমরা সকলেই দেশের উন্নতির জন্য কার্য করিব।", "আমরা সবাই দেশের উন্নতির জন্য কাজ করব।"),
        ("তাহার মাতা তাহাকে আহার করিতে ডাকিলেন।", "তার মা তাকে খেতে ডাকলেন।"),
        ("বালকটি দ্রুতগতিতে গৃহের দিকে দৌড়াইয়া গেল।", "ছেলেটি দ্রুত ঘরের দিকে দৌড়ে গেল।"),
        ("তিনি আমাদিগকে উত্তম উপদেশ প্রদান করিলেন।", "তিনি আমাদের ভালো উপদেশ দিলেন।"),
        ("আকাশে মেঘ দেখিয়া কৃষকেরা আনন্দিত হইল।", "আকাশে মেঘ দেখে কৃষকেরা খুশি হলো।"),
    ),
    "<en>": (
        ("আমি বাংলায় গান গাই।", "I sing songs in Bengali."),
        ("বাংলাদেশের রাজধানী ঢাকা।", "Dhaka is the capital of Bangladesh."),
        ("আজকে আকাশে অনেক মেঘ জমেছে।", "Many clouds have gathered in the sky today."),
        ("সে প্রতিদিন সকালে বই পড়ে।", "He reads books every morning."),
        ("আমরা কাল বাজারে যাব।", "We will go to the market tomorrow."),
        ("নদীর পানি খুব পরিষ্কার।", "The water of the river is very clean."),
        ("তুমি কখন বাড়ি ফিরবে?", "When will you return home?"),
        ("শিক্ষা জাতির মেরুদণ্ড।", "Education is the backbone of a nation."),
    ),
}

# 6 complete 5-way parallel Bangladeshi dialect meaning groups (30 utterances -> up to 120 minimal pairs).
# Each meaning_id shares an identical Standard Bangla meaning expressed in all 5 Vashantor regions.
BUILTIN_DIALECT_PARALLEL_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "meaning_id": "m0_name_question",
        "standard_bangla": "তোমার নাম কী?",
        "english": "What is your name?",
        "regions": {
            "Barishal": "তোমার নাম কি?",
            "Chittagong": "তুঁয়ার নাম কিয়া?",
            "Mymensingh": "তোর নাম কিবা?",
            "Noakhali": "তোর নাম কিতা রে?",
            "Sylhet": "তোর নাম কিতা?",
        },
    },
    {
        "meaning_id": "m1_go_home",
        "standard_bangla": "আমি এখন বাড়ি যাব।",
        "english": "I will go home now.",
        "regions": {
            "Barishal": "মুই এহন বাড়ি যামু।",
            "Chittagong": "আঁই এহন বাড়িত যাইয়ুম।",
            "Mymensingh": "আমি এহন বাড়ি যাইবাম।",
            "Noakhali": "আঁই এহন বাড়িত যাইতাম।",
            "Sylhet": "আমি অখন বাড়িত যাইমু।",
        },
    },
    {
        "meaning_id": "m2_eat_rice",
        "standard_bangla": "আমি ভাত খেয়েছি।",
        "english": "I have eaten rice.",
        "regions": {
            "Barishal": "মুই ভাত খাইছি।",
            "Chittagong": "আঁই ভাত খাইয়ি।",
            "Mymensingh": "আমি ভাত খাইছি গো।",
            "Noakhali": "আঁই ভাত খাইছি।",
            "Sylhet": "আমি ভাত খাইলাইছি।",
        },
    },
    {
        "meaning_id": "m3_how_are_you",
        "standard_bangla": "তুমি কেমন আছো?",
        "english": "How are you?",
        "regions": {
            "Barishal": "তুই কেমুন আছোস?",
            "Chittagong": "তুঁই কেন আছো?",
            "Mymensingh": "তুমি কিবা আছো?",
            "Noakhali": "তুই কেনে আছো?",
            "Sylhet": "তুমি কিরকম আছো?",
        },
    },
    {
        "meaning_id": "m4_where_going",
        "standard_bangla": "তুমি কোথায় যাচ্ছ?",
        "english": "Where are you going?",
        "regions": {
            "Barishal": "তুই কোম্মে যাও?",
            "Chittagong": "তুঁই হন্ডে যার?",
            "Mymensingh": "তুই কই যাইতাছস?",
            "Noakhali": "তুই কোন্ডে যাইতাছো?",
            "Sylhet": "তুমি কই যাইরায়?",
        },
    },
    {
        "meaning_id": "m5_very_good",
        "standard_bangla": "এই খাবারটা খুব ভালো।",
        "english": "This food is very good.",
        "regions": {
            "Barishal": "হেই খাবারডা মেলা ভালো।",
            "Chittagong": "এই খানাডা বেজায় গম।",
            "Mymensingh": "এই খাওনটা খুব ভালা।",
            "Noakhali": "এই খানাডা বহুত ভালা।",
            "Sylhet": "ই খাওয়াটা খুব বালা।",
        },
    },
)

_REG_PREFIX_RE = re.compile(r"^\[([A-Za-z]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$")
_NUKTA_PAIRS = (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"))

_ONNX_DTYPE_NAMES: dict[int, str] = {
    0: "UNDEFINED",
    1: "FLOAT32",
    2: "UINT8",
    3: "INT8",
    4: "UINT16",
    5: "INT16",
    6: "INT32",
    7: "INT64",
    8: "STRING",
    9: "BOOL",
    10: "FLOAT16",
    11: "DOUBLE",
    12: "UINT32",
    13: "UINT64",
    16: "BFLOAT16",
}

_ONNX_DTYPE_BYTES: dict[int, int] = {
    1: 4,
    2: 1,
    3: 1,
    4: 2,
    5: 2,
    6: 4,
    7: 8,
    9: 1,
    10: 2,
    11: 8,
    12: 4,
    13: 8,
    16: 2,
}


# ---------------------------------------------------------------------------
# General pure-Python numerical, text, and safety utilities
# ---------------------------------------------------------------------------


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = (len(ordered) - 1) * (float(pct) / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _assert_finite_structure(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} detected at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_structure(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite_structure(v, f"{path}[{i}]")


def _detect_runtime_packages() -> dict[str, bool]:
    return {
        pkg: importlib.util.find_spec(pkg) is not None
        for pkg in ("numpy", "onnx", "onnxruntime", "torch", "huggingface_hub")
    }


def _get_process_rss_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using Linux /proc/self/status with getrusage fallback."""
    cur_mb = 0.0
    peak_mb = 0.0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        cur_mb = float(parts[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        peak_mb = float(parts[1]) / 1024.0
        except OSError:
            pass
    if peak_mb <= 0.0:
        ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB; macOS reports bytes.
        peak_mb = ru / (1024.0 * 1024.0) if platform.system() == "Darwin" else ru / 1024.0
    if cur_mb <= 0.0:
        cur_mb = peak_mb
    return round(cur_mb, 2), round(peak_mb, 2)


def normalize_bn_text(text: str) -> str:
    """NFC normalize, compose Bengali nukta codepoints, and collapse whitespace."""
    if not text:
        return ""
    if not text.isascii():
        text = unicodedata.normalize("NFC", text)
        if "\u09bc" in text:
            for src, dst in _NUKTA_PAIRS:
                if src in text:
                    text = text.replace(src, dst)
    return " ".join(text.split())


def edit_distance(a: str | list[str], b: str | list[str]) -> int:
    """Exact Levenshtein distance via prefix/suffix trimming + Myers bit-parallel DP."""
    if a == b:
        return 0
    na, nb = len(a), len(b)
    lo, lim = 0, na if na < nb else nb
    while lo < lim and a[lo] == b[lo]:
        lo += 1
    while na > lo and nb > lo and a[na - 1] == b[nb - 1]:
        na -= 1
        nb -= 1
    if lo == na:
        return nb - lo
    if lo == nb:
        return na - lo
    a, b = a[lo:na], b[lo:nb]
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 1:
        return len(a) - (1 if b[0] in a else 0)
    peq: dict[Any, int] = {}
    bit = 1
    for ch in a:
        peq[ch] = peq.get(ch, 0) | bit
        bit <<= 1
    mask, high, score, pv, mv = bit - 1, bit >> 1, len(a), bit - 1, 0
    for ch in b:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        score += 1 if (ph & high) else (-1 if (mh & high) else 0)
        ph = (ph << 1) | 1
        pv = ((mh << 1) | ~(xv | ph)) & mask
        mv = ph & xv
    return score


def compute_cer_and_exact(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    """Compute corpus CER (%) and exact match (%) matching shobdo_sense/eval.py conventions."""
    if len(refs) != len(hyps):
        raise ValueError(f"Mismatched ref/hyp lengths: {len(refs)} vs {len(hyps)}")
    if not refs:
        return {"n": 0, "cer_pct": 0.0, "exact_pct": 0.0}
    ced = 0
    ctot = 0
    exact = 0
    for r, h in zip(refs, hyps):
        nr = normalize_bn_text(r)
        nh = normalize_bn_text(h)
        if nr == nh:
            exact += 1
        rc = nr.replace(" ", "")
        hc = nh.replace(" ", "")
        ced += edit_distance(rc, hc)
        ctot += max(len(rc), 1)
    return {
        "n": len(refs),
        "cer_pct": round(100.0 * ced / max(ctot, 1), 2),
        "exact_pct": round(100.0 * exact / max(len(refs), 1), 2),
    }


def extract_region_tag(text: str) -> str:
    """Extract leading [Region] tag from Sense <dialect> output if present."""
    m = _REG_PREFIX_RE.match(normalize_bn_text(text))
    return m.group(1) if m else ""


# ---------------------------------------------------------------------------
# Pure-Python ONNX Protobuf Topology Inspector & Sense Loop Discovery
# ---------------------------------------------------------------------------


def _pb_read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed protobuf varint (>70 bits)")
    raise ValueError("Truncated protobuf varint")


def _pb_skip_field(buf: memoryview, pos: int, end: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _pb_read_varint(buf, pos, end)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _pb_read_varint(buf, pos, end)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _pb_parse_tensor(buf: memoryview, start: int, end: int, *, extract_raw: bool = False) -> dict[str, Any]:
    pos = start
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_slice: tuple[int, int] | None = None
    float_vals: list[float] = []
    int32_vals: list[int] = []
    double_vals: list[float] = []
    typed_bytes = 0

    while pos < end:
        tag, pos = _pb_read_varint(buf, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 1:  # dims
            if wt == 0:
                d, pos = _pb_read_varint(buf, pos, end)
                dims.append(int(d))
            elif wt == 2:
                ln, pos = _pb_read_varint(buf, pos, end)
                sub_end = pos + ln
                while pos < sub_end:
                    d, pos = _pb_read_varint(buf, pos, sub_end)
                    dims.append(int(d))
            else:
                pos = _pb_skip_field(buf, pos, end, wt)
        elif fn == 2 and wt == 0:
            data_type, pos = _pb_read_varint(buf, pos, end)
        elif fn == 8 and wt == 2:
            ln, pos = _pb_read_varint(buf, pos, end)
            name = bytes(buf[pos : pos + ln]).decode("utf-8", errors="replace")
            pos += ln
        elif fn == 9 and wt == 2:
            ln, pos = _pb_read_varint(buf, pos, end)
            raw_slice = (pos, pos + ln)
            pos += ln
        elif fn == 4:  # float_data
            if wt == 2:
                ln, pos = _pb_read_varint(buf, pos, end)
                typed_bytes += ln
                if extract_raw and ln >= 4:
                    float_vals.extend(struct.unpack(f"<{ln // 4}f", buf[pos : pos + ln]))
                pos += ln
            elif wt == 5:
                typed_bytes += 4
                if extract_raw:
                    float_vals.append(struct.unpack("<f", buf[pos : pos + 4])[0])
                pos += 4
            else:
                pos = _pb_skip_field(buf, pos, end, wt)
        elif fn == 5:  # int32_data
            if wt == 2:
                ln, pos = _pb_read_varint(buf, pos, end)
                sub_end = pos + ln
                while pos < sub_end:
                    v, pos = _pb_read_varint(buf, pos, sub_end)
                    typed_bytes += 4
                    if extract_raw:
                        int32_vals.append(int(v))
            elif wt == 0:
                v, pos = _pb_read_varint(buf, pos, end)
                typed_bytes += 4
                if extract_raw:
                    int32_vals.append(int(v))
            else:
                pos = _pb_skip_field(buf, pos, end, wt)
        elif fn == 10:  # double_data
            if wt == 2:
                ln, pos = _pb_read_varint(buf, pos, end)
                typed_bytes += ln
                if extract_raw and ln >= 8:
                    double_vals.extend(struct.unpack(f"<{ln // 8}d", buf[pos : pos + ln]))
                pos += ln
            elif wt == 1:
                typed_bytes += 8
                if extract_raw:
                    double_vals.append(struct.unpack("<d", buf[pos : pos + 8])[0])
                pos += 8
            else:
                pos = _pb_skip_field(buf, pos, end, wt)
        else:
            pos = _pb_skip_field(buf, pos, end, wt)

    numel = 1
    for d in dims:
        numel *= max(1, int(d))
    raw_bytes = (raw_slice[1] - raw_slice[0]) if raw_slice is not None else 0
    if not dims:
        numel = 1 if (raw_bytes > 0 or typed_bytes > 0) else 0
    elem_sz = _ONNX_DTYPE_BYTES.get(data_type, 4)
    byte_size = raw_bytes if raw_bytes > 0 else (typed_bytes if typed_bytes > 0 else numel * elem_sz)
    out: dict[str, Any] = {
        "name": name,
        "dims": dims,
        "numel": int(numel),
        "data_type": int(data_type),
        "dtype": _ONNX_DTYPE_NAMES.get(data_type, f"TYPE_{data_type}"),
        "bytes": int(byte_size),
    }
    if extract_raw:
        out["raw_slice"] = raw_slice
        out["float_vals"] = float_vals
        out["int32_vals"] = int32_vals
        out["double_vals"] = double_vals
    return out


def parse_onnx_graph_topology_py(onnx_path: Path, *, extract_raw: bool = False) -> dict[str, Any]:
    """Parse ONNX graph nodes (with inputs/outputs), initializers, and IO strictly in pure Python."""
    raw = onnx_path.read_bytes()
    mv = memoryview(raw)
    pos, end = 0, len(mv)
    nodes: list[dict[str, Any]] = []
    initializers: list[dict[str, Any]] = []
    graph_inputs: list[str] = []
    graph_outputs: list[str] = []

    while pos < end:
        tag, pos = _pb_read_varint(mv, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 7 and wt == 2:
            ln, pos = _pb_read_varint(mv, pos, end)
            gp, ge = pos, pos + ln
            pos = ge
            while gp < ge:
                gt, gp = _pb_read_varint(mv, gp, ge)
                gf, gw = gt >> 3, gt & 7
                if gf == 1 and gw == 2:
                    nlen, gp = _pb_read_varint(mv, gp, ge)
                    np_, ne = gp, gp + nlen
                    gp = ne
                    ins: list[str] = []
                    outs: list[str] = []
                    name = ""
                    op = ""
                    while np_ < ne:
                        nt, np_ = _pb_read_varint(mv, np_, ne)
                        nf, nw = nt >> 3, nt & 7
                        if nw == 2 and nf in (1, 2, 3, 4):
                            sl, np_ = _pb_read_varint(mv, np_, ne)
                            s = bytes(mv[np_ : np_ + sl]).decode("utf-8", errors="replace")
                            np_ += sl
                            if nf == 1:
                                ins.append(s)
                            elif nf == 2:
                                outs.append(s)
                            elif nf == 3:
                                name = s
                            elif nf == 4:
                                op = s
                        else:
                            np_ = _pb_skip_field(mv, np_, ne, nw)
                    nodes.append({"idx": len(nodes), "op": op, "name": name, "inputs": ins, "outputs": outs})
                elif gf == 5 and gw == 2:
                    tlen, gp = _pb_read_varint(mv, gp, ge)
                    initializers.append(_pb_parse_tensor(mv, gp, gp + tlen, extract_raw=extract_raw))
                    gp += tlen
                elif gf in (11, 12) and gw == 2:
                    vlen, gp = _pb_read_varint(mv, gp, ge)
                    vp, ve = gp, gp + vlen
                    gp = ve
                    vname = ""
                    while vp < ve:
                        vt, vp = _pb_read_varint(mv, vp, ve)
                        vf, vw = vt >> 3, vt & 7
                        if vf == 1 and vw == 2:
                            sl, vp = _pb_read_varint(mv, vp, ve)
                            vname = bytes(mv[vp : vp + sl]).decode("utf-8", errors="replace")
                            vp += sl
                        else:
                            vp = _pb_skip_field(mv, vp, ve, vw)
                    if gf == 11:
                        graph_inputs.append(vname)
                    else:
                        graph_outputs.append(vname)
                else:
                    gp = _pb_skip_field(mv, gp, ge, gw)
        else:
            pos = _pb_skip_field(mv, pos, end, wt)

    init_names = {t["name"] for t in initializers}
    real_inputs = [n for n in graph_inputs if n not in init_names]
    out: dict[str, Any] = {
        "file": onnx_path.name,
        "file_bytes": len(raw),
        "nodes": nodes,
        "initializers": initializers,
        "inputs": real_inputs,
        "outputs": graph_outputs,
    }
    if extract_raw:
        out["_raw_bytes"] = raw
    return out


def _backward_reachable_nodes(
    nodes: list[dict[str, Any]],
    init_names: set[str],
    graph_inputs: set[str],
    target_outputs: list[str],
    *,
    stop_tensors: set[str] | None = None,
    rewire_from_idx: int | None = None,
    rewire_map: dict[str, str] | None = None,
) -> tuple[set[int], set[str]]:
    """Compute exact backward-reachable node indices and required external boundary inputs."""
    stops = stop_tensors or set()
    rmap = rewire_map or {}
    out_to_node: dict[str, dict[str, Any]] = {}
    for n in nodes:
        for o in n["outputs"]:
            out_to_node[o] = n

    visited: set[int] = set()
    boundary: set[str] = set()
    stack = list(target_outputs)
    while stack:
        t = stack.pop()
        if not t or t in init_names:
            continue
        if t in stops or t in graph_inputs:
            boundary.add(t)
            continue
        n = out_to_node.get(t)
        if n is None:
            boundary.add(t)
            continue
        nidx = n["idx"]
        if nidx in visited:
            continue
        visited.add(nidx)
        for inp in n["inputs"]:
            eff_inp = rmap.get(inp, inp) if (rewire_from_idx is not None and nidx >= rewire_from_idx) else inp
            stack.append(eff_inp)
    return visited, boundary


def discover_sense_encoder_loops(encoder_onnx_path: Path, expected_loops: int = 4) -> dict[str, Any]:
    """Robustly discover exact Loop 1..L hidden-state tensor names & graph surgery anchors in Sense encoder ONNX.

    Uses a multi-strategy structural discovery protocol:
      1. Final-norm entry trace (locates h_last feeding final_norm Pow/Mul and enc_out after mask multiply).
      2. Last-encoder-block exit matching across unrolled loop suffixes (/blocks.<max_blk>[_<k>]/Mul_*).
      3. Fallback residual loop-injection chain trace (0.5 * h_l + 0.5 * inp -> Add(loop_emb)) or loop_0..3 patterns.
    Also simulates exact early-exit and suffix-patching subgraph reachability for verification.
    """
    topo = parse_onnx_graph_topology_py(encoder_onnx_path, extract_raw=False)
    nodes = topo["nodes"]
    init_names = {t["name"] for t in topo["initializers"]}
    graph_inputs = set(topo["inputs"])
    graph_outputs = list(topo["outputs"])
    out_to_node = {o: n for n in nodes for o in n["outputs"]}

    # 1. Locate final_norm entry node and h_last
    final_norm_nodes = [
        n
        for n in nodes
        if n["op"] != "Constant"
        and (
            "final_norm" in n["name"]
            or any("final_norm" in inp for inp in n["inputs"])
        )
    ]
    final_norm_pow = next((n for n in final_norm_nodes if n["op"] == "Pow"), None)
    if final_norm_pow is None and final_norm_nodes:
        final_norm_pow = final_norm_nodes[0]
    h_last = final_norm_pow["inputs"][0] if final_norm_pow and final_norm_pow["inputs"] else ""
    final_norm_start_idx = final_norm_pow["idx"] if final_norm_pow else len(nodes)

    # Locate enc_out (masked final_norm output feeding DynamicQuantizeLinear -> cross_kv)
    final_norm_scale_node = next(
        (n for n in final_norm_nodes if n["op"] == "Mul" and any("final_norm.weight" in i for i in n["inputs"])),
        None,
    )
    enc_out_tensor = ""
    mask_unsqueeze_tensor = ""
    post_fn_add_out = ""
    reg_bias_tensor = ""
    if final_norm_scale_node is not None and final_norm_scale_node["outputs"]:
        fn_out = final_norm_scale_node["outputs"][0]
        mask_mul = next((n for n in nodes if n["op"] == "Mul" and fn_out in n["inputs"]), None)
        if mask_mul is not None and mask_mul["outputs"]:
            enc_out_tensor = mask_mul["outputs"][0]
            other = [i for i in mask_mul["inputs"] if i != fn_out]
            if other:
                mask_unsqueeze_tensor = other[0]
            post_fn_add = next(
                (
                    n
                    for n in nodes
                    if n["idx"] >= final_norm_start_idx
                    and n["op"] == "Add"
                    and enc_out_tensor in n["inputs"]
                    and n["outputs"]
                ),
                None,
            )
            if post_fn_add is not None:
                post_fn_add_out = post_fn_add["outputs"][0]
                rb_other = [i for i in post_fn_add["inputs"] if i != enc_out_tensor]
                if rb_other:
                    reg_bias_tensor = rb_other[0]

    # Locate input embedding tensor & half_inp / residual_boundary tensor
    inp_embed_tensor = ""
    half_inp_tensor = ""
    residual_boundary_tensor = ""
    char_gather = next((n for n in nodes if n["op"] == "Gather" and "char_emb" in " ".join(n["inputs"])), None)
    if char_gather is not None and char_gather["outputs"]:
        cg_out = char_gather["outputs"][0]
        emb_add = next((n for n in nodes if n["op"] == "Add" and cg_out in n["inputs"]), None)
        if emb_add is not None and emb_add["outputs"]:
            emb_mul = next((n for n in nodes if n["op"] == "Mul" and emb_add["outputs"][0] in n["inputs"]), None)
            if emb_mul is not None and emb_mul["outputs"]:
                inp_embed_tensor = emb_mul["outputs"][0]
                residual_muls = [
                    n
                    for n in nodes
                    if n["op"] == "Mul"
                    and inp_embed_tensor in n["inputs"]
                    and n["idx"] > emb_mul["idx"]
                ]
                half_mul = residual_muls[0] if residual_muls else None
                if half_mul is not None and half_mul["outputs"]:
                    half_inp_tensor = half_mul["outputs"][0]
                if len(residual_muls) > 1:
                    residual_boundary_tensor = inp_embed_tensor
                elif half_inp_tensor:
                    residual_boundary_tensor = half_inp_tensor

    # 2. Primary strategy: trace unrolled last-block exits matching h_last's structural pattern
    loop_tensors: list[str] = []
    discovery_method = "uninitialized"

    # Strategy A: exact residual-injection consumers of half_inp_tensor + h_last
    # In Universal Transformer loops 2..L: Add(Mul(h_{l-1}, 0.5), half_inp) -> Add(..., loop_emb[l-1])
    if half_inp_tensor and h_last:
        chained: list[tuple[int, str]] = []
        for n in nodes:
            if n["op"] == "Add" and half_inp_tensor in n["inputs"]:
                other = [x for x in n["inputs"] if x != half_inp_tensor]
                if not other:
                    continue
                prod = out_to_node.get(other[0])
                if prod is not None and prod["op"] == "Mul":
                    for cand_in in prod["inputs"]:
                        p2 = out_to_node.get(cand_in)
                        if p2 is not None and p2["op"] != "Constant":
                            chained.append((p2["idx"], cand_in))
                            break
        chained.sort(key=lambda pair: pair[0])
        cand_list = [t for _, t in chained]
        if h_last not in cand_list:
            cand_list.append(h_last)
        if len(cand_list) == expected_loops:
            loop_tensors = cand_list
            discovery_method = "residual_injection_chain_plus_final_norm"

    # Strategy B: block-suffix pattern match (/encoder/blocks.<max_blk>[_<loop>]/Mul_*)
    if len(loop_tensors) != expected_loops:
        blk_pat = re.compile(r"/blocks\.(\d+)(?:_(\d+))?/Mul_\d+$")
        by_blk: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
        for n in nodes:
            m = blk_pat.search(n["name"])
            if m and n["outputs"]:
                if mask_unsqueeze_tensor and mask_unsqueeze_tensor not in n["inputs"]:
                    continue
                b_idx = int(m.group(1))
                l_idx = int(m.group(2)) if m.group(2) is not None else 0
                by_blk[b_idx].append((l_idx, n["idx"], n["outputs"][0]))
        if by_blk:
            max_blk = max(by_blk)
            # Pick last matching Mul per loop index
            per_loop: dict[int, tuple[int, str]] = {}
            for l_idx, nidx, out_t in by_blk[max_blk]:
                if l_idx not in per_loop or nidx > per_loop[l_idx][0]:
                    per_loop[l_idx] = (nidx, out_t)
            ordered = [per_loop[k][1] for k in sorted(per_loop)]
            if len(ordered) == expected_loops:
                loop_tensors = ordered
                discovery_method = "last_block_mask_mul_pattern"

    # Strategy C: generic loop_0..loop_{L-1} name pattern fallback
    if len(loop_tensors) != expected_loops:
        generic: list[str] = []
        for k in range(expected_loops):
            pat = re.compile(rf"(?:^|[/_.-])loop[_.-]?{k}(?:$|[/_.-])", re.IGNORECASE)
            hits = [n["outputs"][0] for n in nodes if n["outputs"] and (pat.search(n["name"]) or pat.search(n["outputs"][0]))]
            if hits:
                generic.append(hits[-1])
        if len(generic) == expected_loops:
            loop_tensors = generic
            discovery_method = "generic_loop_name_pattern"

    if len(loop_tensors) != expected_loops:
        raise RuntimeError(
            f"Failed to discover {expected_loops} loop boundary tensors in {encoder_onnx_path.name}; "
            f"found {loop_tensors!r} (h_last={h_last!r}, half_inp={half_inp_tensor!r})"
        )

    # Check whether auxiliary heads (loop2_region_logits / halt_logits) exist in the ONNX graph
    output_tensors = [o for n in nodes for o in n["outputs"]] + graph_outputs
    _aux_exclude = ("_quantized", "_scale", "scales", "_zero_point")
    region_head_tensor = next(
        (
            nm
            for nm in reversed(output_tensors)
            if ("region_head" in nm.lower() or "region_logits" in nm.lower())
            and not any(s in nm for s in _aux_exclude)
        ),
        None,
    )
    halt_head_tensor = next(
        (
            nm
            for nm in reversed(output_tensors)
            if ("halt_head" in nm.lower() or "halt_logits" in nm.lower())
            and not any(s in nm for s in _aux_exclude)
        ),
        None,
    )

    # Verify exact subgraph reachability for both Early-Exit (Loops 1..L) and Suffix Patching (l -> L)
    early_exit_plan: dict[str, dict[str, Any]] = {}
    suffix_patching_plan: dict[str, dict[str, Any]] = {}
    full_matmul_cnt = sum(1 for n in nodes if n["op"] == "MatMulInteger")
    for loop_num, h_tensor in enumerate(loop_tensors, start=1):
        rewire = {loop_tensors[-1]: h_tensor} if loop_num < expected_loops else {}
        if loop_num == 1 and post_fn_add_out and enc_out_tensor:
            rewire[post_fn_add_out] = enc_out_tensor
        ee_vis, ee_bound = _backward_reachable_nodes(
            nodes,
            init_names,
            graph_inputs,
            graph_outputs,
            rewire_from_idx=final_norm_start_idx,
            rewire_map=rewire,
        )
        ee_mm = sum(1 for i in ee_vis if nodes[i]["op"] == "MatMulInteger")
        ee_cv = sum(1 for i in ee_vis if nodes[i]["op"] == "Conv")
        early_exit_plan[f"loop_{loop_num}"] = {
            "loop": loop_num,
            "tensor_name": h_tensor,
            "producer_node_idx": out_to_node[h_tensor]["idx"] if h_tensor in out_to_node else -1,
            "kept_nodes": len(ee_vis),
            "matmul_integer_ops": ee_mm,
            "conv_ops": ee_cv,
            "actual_matmul_ratio": round(ee_mm / max(full_matmul_cnt, 1), 4),
            "relative_encoder_flops": round(loop_num / float(expected_loops), 4),
            "boundary_inputs": sorted(ee_bound),
        }

        stops = {h_tensor, residual_boundary_tensor} if (loop_num < expected_loops and residual_boundary_tensor) else {h_tensor}
        if reg_bias_tensor and loop_num >= 3:
            stops.add(reg_bias_tensor)
        sf_vis, sf_bound = _backward_reachable_nodes(
            nodes,
            init_names,
            graph_inputs,
            graph_outputs,
            stop_tensors=stops,
        )
        sf_mm = sum(1 for i in sf_vis if nodes[i]["op"] == "MatMulInteger")
        sf_cv = sum(1 for i in sf_vis if nodes[i]["op"] == "Conv")
        suffix_patching_plan[f"from_loop_{loop_num}"] = {
            "patch_loop": loop_num,
            "patched_tensor": h_tensor,
            "kept_nodes": len(sf_vis),
            "matmul_integer_ops": sf_mm,
            "conv_ops": sf_cv,
            "boundary_inputs": sorted(sf_bound),
        }

    return {
        "encoder_file": encoder_onnx_path.name,
        "total_nodes": len(nodes),
        "total_initializers": len(topo["initializers"]),
        "discovery_method": discovery_method,
        "num_loops": len(loop_tensors),
        "loop_tensors": loop_tensors,
        "loop_tensor_map": {f"loop_{i}": t for i, t in enumerate(loop_tensors, start=1)},
        "inp_embed_tensor": inp_embed_tensor,
        "half_inp_tensor": half_inp_tensor,
        "residual_boundary_tensor": residual_boundary_tensor,
        "reg_bias_tensor": reg_bias_tensor,
        "mask_unsqueeze_tensor": mask_unsqueeze_tensor,
        "enc_out_tensor": enc_out_tensor,
        "final_norm_start_node_idx": final_norm_start_idx,
        "graph_inputs": topo["inputs"],
        "cross_kv_outputs": graph_outputs,
        "aux_heads": {
            "loop2_region_logits_present": region_head_tensor is not None,
            "loop2_region_logits_tensor": region_head_tensor,
            "halt_logits_present": halt_head_tensor is not None,
            "halt_logits_tensor": halt_head_tensor,
            "decoder_step0_region_tokens_available": True,
        },
        "early_exit_plan": early_exit_plan,
        "suffix_patching_plan": suffix_patching_plan,
    }


# ---------------------------------------------------------------------------
# Live ONNX Graph Surgery Builders (lazy import onnx)
# ---------------------------------------------------------------------------


def _prune_onnx_model_to_kept_nodes(
    model: Any,
    kept_node_indices: set[int],
    new_inputs: list[Any] | None = None,
    new_outputs: list[Any] | None = None,
) -> dict[str, int]:
    """Prune ONNX ModelProto in place to kept nodes + referenced initializers, clearing stale value_info."""
    kept_nodes = [n for idx, n in enumerate(model.graph.node) if idx in kept_node_indices]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)

    if new_inputs is not None:
        del model.graph.input[:]
        model.graph.input.extend(new_inputs)
    if new_outputs is not None:
        del model.graph.output[:]
        model.graph.output.extend(new_outputs)

    # Clear stale value_info entries to avoid symbolic dim conflicts after rewiring
    del model.graph.value_info[:]

    used_names = {inp for n in model.graph.node for inp in n.input} | {o.name for o in model.graph.output}
    kept_inits = [t for t in model.graph.initializer if t.name in used_names]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)

    # Keep only graph inputs referenced by kept nodes when new_inputs wasn't explicitly fixed
    if new_inputs is None:
        kept_ins = [vi for vi in model.graph.input if vi.name in used_names]
        if kept_ins:
            del model.graph.input[:]
            model.graph.input.extend(kept_ins)

    return {
        "kept_nodes": len(model.graph.node),
        "kept_initializers": len(model.graph.initializer),
        "matmul_integer_ops": sum(1 for n in model.graph.node if n.op_type == "MatMulInteger"),
        "conv_ops": sum(1 for n in model.graph.node if n.op_type == "Conv"),
    }


def build_early_exit_encoder_onnx(
    src_onnx: Path,
    dst_onnx: Path,
    discovery: dict[str, Any],
    exit_loop: int,
) -> dict[str, Any]:
    """Perform exact ONNX graph surgery to build a standalone Loop-l Early-Exit Sense encoder."""
    import onnx

    loop_tensors: list[str] = discovery["loop_tensors"]
    if not (1 <= exit_loop <= len(loop_tensors)):
        raise ValueError(f"exit_loop must be in 1..{len(loop_tensors)}, got {exit_loop}")

    model = onnx.load(str(src_onnx))
    h_target = loop_tensors[exit_loop - 1]
    h_last = loop_tensors[-1]
    tail_start = int(discovery["final_norm_start_node_idx"])

    if exit_loop < len(loop_tensors):
        for idx in range(tail_start, len(model.graph.node)):
            node = model.graph.node[idx]
            for j, inp in enumerate(node.input):
                if inp == h_last:
                    node.input[j] = h_target

    # Reverse-BFS reachability from graph outputs
    nodes_meta = [
        {"idx": i, "op": n.op_type, "name": n.name, "inputs": list(n.input), "outputs": list(n.output)}
        for i, n in enumerate(model.graph.node)
    ]
    init_names = {t.name for t in model.graph.initializer}
    g_ins = {vi.name for vi in model.graph.input if vi.name not in init_names}
    g_outs = [o.name for o in model.graph.output]

    kept_indices, boundary = _backward_reachable_nodes(nodes_meta, init_names, g_ins, g_outs)
    stats = _prune_onnx_model_to_kept_nodes(model, kept_indices)

    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))
    return {
        "exit_loop": exit_loop,
        "h_tensor": h_target,
        "path": str(dst_onnx),
        "inputs": sorted(boundary),
        **stats,
    }


def build_all_loops_probe_encoder_onnx(
    src_onnx: Path,
    dst_onnx: Path,
    discovery: dict[str, Any],
    d_model: int = 512,
) -> dict[str, Any]:
    """Expose Loop 1..4 hidden states, half_inp, and enc_out alongside cross-KV outputs in one ONNX graph."""
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(src_onnx))
    existing_outs = {o.name for o in model.graph.output}
    extra_names: list[str] = list(discovery["loop_tensors"])
    for key in ("inp_embed_tensor", "half_inp_tensor", "enc_out_tensor"):
        tname = discovery.get(key) or ""
        if tname and tname not in extra_names:
            extra_names.append(tname)
    reg_bias_t = discovery.get("reg_bias_tensor") or ""
    added: list[str] = []
    if reg_bias_t and reg_bias_t not in existing_outs and reg_bias_t not in extra_names:
        model.graph.output.append(
            helper.make_tensor_value_info(reg_bias_t, TensorProto.FLOAT, [1, 1, int(d_model)])
        )
        existing_outs.add(reg_bias_t)
        added.append(reg_bias_t)

    valid_tensors = {o for n in model.graph.node for o in n.output} | existing_outs
    aux_heads = discovery.get("aux_heads") or {}
    aux_names: list[str] = []
    for akey in ("loop2_region_logits_tensor", "halt_logits_tensor"):
        aname = aux_heads.get(akey) or ""
        if aname and aname in valid_tensors and aname not in existing_outs and aname not in extra_names:
            aux_names.append(aname)

    for name in extra_names:
        if name and name not in existing_outs:
            model.graph.output.append(
                helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, "src_len", int(d_model)])
            )
            existing_outs.add(name)
            added.append(name)
    for name in aux_names:
        if name and name not in existing_outs:
            model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
            existing_outs.add(name)
            added.append(name)

    # Remove promoted output names from graph.value_info to satisfy strict ONNX checker
    promoted = set(added)
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in promoted]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)

    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))
    return {
        "path": str(dst_onnx),
        "added_outputs": added,
        "total_outputs": len(model.graph.output),
    }


def build_patching_suffix_encoder_onnx(
    src_onnx: Path,
    dst_onnx: Path,
    discovery: dict[str, Any],
    patch_loop: int,
    d_model: int = 512,
) -> dict[str, Any]:
    """Extract suffix ONNX subgraph from Loop boundary l -> Loop 4 -> final_norm -> cross_kv."""
    import onnx
    from onnx import TensorProto, helper

    loop_tensors: list[str] = discovery["loop_tensors"]
    if not (1 <= patch_loop <= len(loop_tensors)):
        raise ValueError(f"patch_loop must be in 1..{len(loop_tensors)}, got {patch_loop}")

    model = onnx.load(str(src_onnx))
    h_l = loop_tensors[patch_loop - 1]
    res_bnd = discovery.get("residual_boundary_tensor") or discovery.get("half_inp_tensor") or ""
    reg_bias_t = discovery.get("reg_bias_tensor") or ""
    stops = {h_l, res_bnd} if (patch_loop < len(loop_tensors) and res_bnd) else {h_l}
    if reg_bias_t and patch_loop >= 3:
        stops.add(reg_bias_t)

    nodes_meta = [
        {"idx": i, "op": n.op_type, "name": n.name, "inputs": list(n.input), "outputs": list(n.output)}
        for i, n in enumerate(model.graph.node)
    ]
    init_names = {t.name for t in model.graph.initializer}
    orig_inputs = {vi.name: vi for vi in model.graph.input if vi.name not in init_names}
    g_outs = [o.name for o in model.graph.output]

    kept_indices, boundary = _backward_reachable_nodes(
        nodes_meta,
        init_names,
        set(orig_inputs.keys()),
        g_outs,
        stop_tensors=stops,
    )

    new_inputs: list[Any] = []
    for bname in sorted(boundary):
        if bname in orig_inputs:
            new_inputs.append(orig_inputs[bname])
        else:
            bshape = [1, 1, int(d_model)] if bname == reg_bias_t else [1, "src_len", int(d_model)]
            new_inputs.append(
                helper.make_tensor_value_info(bname, TensorProto.FLOAT, bshape)
            )

    stats = _prune_onnx_model_to_kept_nodes(model, kept_indices, new_inputs=new_inputs)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_onnx))
    return {
        "patch_loop": patch_loop,
        "patched_tensor": h_l,
        "path": str(dst_onnx),
        "inputs": sorted(boundary),
        **stats,
    }


# ---------------------------------------------------------------------------
# Pure-Python Analytical Primitives for ACT, Causal Patching, Roofline & PTQ
# ---------------------------------------------------------------------------


def compute_act_pareto_summary(
    per_mode_loops: dict[str, dict[str, dict[str, Any]]],
    *,
    cer_tolerance_pp: float = 1.0,
) -> dict[str, Any]:
    """Select optimal early-exit loop per mode within <cer_tolerance_pp CER of Loop 4 and compute ACT FLOPs savings."""
    per_mode_summary: dict[str, dict[str, Any]] = {}
    early_modes: list[str] = []
    deep_modes: list[str] = []
    opt_loops: list[int] = []
    opt_flops: list[float] = []
    opt_speedups: list[float] = []

    for mode, loop_map in per_mode_loops.items():
        # Normalize keys "1".."4" or "loop_1".."loop_4"
        entries: list[tuple[int, dict[str, Any]]] = []
        for k, v in loop_map.items():
            lnum = int(v.get("loop", str(k).replace("loop_", "")))
            entries.append((lnum, v))
        entries.sort(key=lambda pair: pair[0])
        if not entries:
            continue
        max_loop, full_m = entries[-1]
        full_cer = float(full_m["cer_pct"])
        full_ms = max(float(full_m.get("encoder_ms", 1.0)), 1e-6)

        opt_loop = max_loop
        opt_entry = full_m
        for lnum, rec in entries:
            delta_cer = float(rec["cer_pct"]) - full_cer
            if delta_cer < cer_tolerance_pp:
                opt_loop = lnum
                opt_entry = rec
                break

        rel_flops = float(opt_entry.get("relative_encoder_flops", opt_loop / float(max_loop)))
        enc_ms = max(float(opt_entry.get("encoder_ms", full_ms)), 1e-6)
        enc_speedup = full_ms / enc_ms

        opt_loops.append(opt_loop)
        opt_flops.append(rel_flops)
        opt_speedups.append(enc_speedup)
        if opt_loop <= 2:
            early_modes.append(mode)
        else:
            deep_modes.append(mode)

        per_mode_summary[mode] = {
            "optimal_exit_loop": opt_loop,
            "optimal_cer_pct": round(float(opt_entry["cer_pct"]), 2),
            "loop4_cer_pct": round(full_cer, 2),
            "delta_cer_vs_loop4_pp": round(float(opt_entry["cer_pct"]) - full_cer, 2),
            "agreement_with_loop4_pct": round(float(opt_entry.get("agreement_with_loop4_pct", 100.0)), 2),
            "relative_encoder_flops": round(rel_flops, 4),
            "encoder_flops_saved_pct": round(100.0 * (1.0 - rel_flops), 2),
            "encoder_speedup_vs_loop4": round(enc_speedup, 3),
            "regime": "early_converging" if opt_loop <= 2 else "deep_reasoning",
        }

    n_modes = max(len(opt_loops), 1)
    mean_flops = sum(opt_flops) / n_modes if opt_flops else 1.0
    return {
        "cer_tolerance_pp": round(float(cer_tolerance_pp), 3),
        "modes_evaluated": len(opt_loops),
        "mean_optimal_exit_loop": round(sum(opt_loops) / n_modes, 2) if opt_loops else 4.0,
        "mean_relative_encoder_flops": round(mean_flops, 4),
        "mean_encoder_flops_saved_pct": round(100.0 * (1.0 - mean_flops), 2),
        "mean_encoder_speedup_vs_loop4": round(sum(opt_speedups) / n_modes, 3) if opt_speedups else 1.0,
        "early_converging_modes": early_modes,
        "deep_reasoning_modes": deep_modes,
        "per_mode_optimal": per_mode_summary,
    }


def align_and_patch_sequence_py(
    h_clean: list[list[float]],
    h_source: list[list[float]],
    *,
    mode: str = "sequence_aligned",
) -> list[list[float]]:
    """Patch hidden sequence h_source (S_B, D) into h_clean (S_A, D) in pure Python.

    - sequence_aligned: preserves position 0 (<dialect> token) and position -1 (<eos>) from source,
      and linearly interpolates interior content tokens onto h_clean's length S_A.
    - mean_pooled_shift: shifts every token of h_clean by (mean(h_source) - mean(h_clean)).
    """
    sa = len(h_clean)
    sb = len(h_source)
    if sa == 0 or sb == 0:
        raise ValueError("Hidden sequences must be non-empty")
    d = len(h_clean[0])
    if len(h_source[0]) != d:
        raise ValueError(f"Hidden dim mismatch: {d} vs {len(h_source[0])}")

    if mode == "mean_pooled_shift":
        mean_a = [sum(h_clean[i][j] for i in range(sa)) / sa for j in range(d)]
        mean_b = [sum(h_source[i][j] for i in range(sb)) / sb for j in range(d)]
        delta = [mean_b[j] - mean_a[j] for j in range(d)]
        return [[h_clean[i][j] + delta[j] for j in range(d)] for i in range(sa)]

    if mode != "sequence_aligned":
        raise ValueError(f"Unknown patch mode {mode!r}; expected 'sequence_aligned' or 'mean_pooled_shift'")

    if sa == sb:
        return [list(row) for row in h_source]
    if sa == 1:
        return [[sum(h_source[i][j] for i in range(sb)) / sb for j in range(d)]]
    if sb == 1:
        return [list(h_source[0]) for _ in range(sa)]

    out: list[list[float]] = []
    for i in range(sa):
        if i == 0:
            out.append(list(h_source[0]))
        elif i == sa - 1:
            out.append(list(h_source[sb - 1]))
        elif sa <= 2 or sb <= 2:
            pos = i * (sb - 1) / float(sa - 1)
            lo = int(math.floor(pos))
            hi = min(lo + 1, sb - 1)
            w = pos - lo
            out.append([(1.0 - w) * h_source[lo][j] + w * h_source[hi][j] for j in range(d)])
        else:
            # Map interior [1..sa-2] linearly onto interior [1..sb-2]
            frac = (i - 1) / float(max(sa - 3, 1)) if sa > 3 else 0.5
            pos = 1.0 + frac * (sb - 3) if sb > 3 else 1.0
            lo = max(1, min(sb - 2, int(math.floor(pos))))
            hi = max(1, min(sb - 2, lo + 1))
            w = pos - lo
            out.append([(1.0 - w) * h_source[lo][j] + w * h_source[hi][j] for j in range(d)])
    return out


def align_and_patch_sequence_np(h_clean: Any, h_source: Any, *, mode: str = "sequence_aligned") -> Any:
    """Vectorized NumPy equivalent of align_and_patch_sequence_py for shape (1, S, D) tensors."""
    import numpy as np

    a = np.asarray(h_clean, dtype=np.float32)
    b = np.asarray(h_source, dtype=np.float32)
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != 1 or b.shape[0] != 1:
        raise ValueError(f"Expected (1, S, D) tensors, got {a.shape} and {b.shape}")
    sa, d = int(a.shape[1]), int(a.shape[2])
    sb = int(b.shape[1])

    if mode == "mean_pooled_shift":
        delta = b[0].mean(axis=0, keepdims=True) - a[0].mean(axis=0, keepdims=True)
        return (a + delta[None, :, :]).astype(np.float32)

    if mode != "sequence_aligned":
        raise ValueError(f"Unknown patch mode {mode!r}")

    if sa == sb:
        return b.copy()
    if sa == 1:
        return b.mean(axis=1, keepdims=True).astype(np.float32)
    if sb == 1:
        return np.broadcast_to(b, (1, sa, d)).copy()

    out = np.empty((1, sa, d), dtype=np.float32)
    out[0, 0] = b[0, 0]
    out[0, -1] = b[0, -1]
    if sa > 2:
        if sb <= 2:
            pos = np.linspace(0.0, float(sb - 1), sa, dtype=np.float32)[1:-1]
            lo = np.floor(pos).astype(np.int64)
            hi = np.minimum(lo + 1, sb - 1)
            w = (pos - lo)[:, None]
            out[0, 1:-1] = (1.0 - w) * b[0, lo] + w * b[0, hi]
        else:
            frac = np.linspace(0.0, 1.0, sa - 2, dtype=np.float32) if sa > 3 else np.array([0.5], dtype=np.float32)
            pos = 1.0 + frac * float(sb - 3) if sb > 3 else np.full_like(frac, 1.0)
            lo = np.clip(np.floor(pos).astype(np.int64), 1, sb - 2)
            hi = np.clip(lo + 1, 1, sb - 2)
            w = (pos - lo)[:, None]
            out[0, 1:-1] = (1.0 - w) * b[0, lo] + w * b[0, hi]
    return out


def compute_logit_diff_recovery(
    ld_clean: float,
    ld_source: float,
    ld_patched: float,
    *,
    min_delta: float = 0.25,
) -> float | None:
    """Compute normalized causal logit diff recovery: (LD_patched - LD_clean) / (LD_source - LD_clean)."""
    denom = float(ld_source) - float(ld_clean)
    if abs(denom) < min_delta or not (math.isfinite(ld_clean) and math.isfinite(ld_source) and math.isfinite(ld_patched)):
        return None
    rec = (float(ld_patched) - float(ld_clean)) / denom
    return round(rec, 6) if math.isfinite(rec) else None


def compute_fisher_discriminant_ratio(vectors: list[list[float]], labels: list[int | str]) -> float:
    """Compute multi-class Fisher Discriminant Ratio tr(S_B) / (tr(S_W) + eps), exact in pure Python."""
    n = len(vectors)
    if n < 2 or n != len(labels):
        return 0.0
    d = len(vectors[0])
    by_cls: dict[Any, list[list[float]]] = defaultdict(list)
    for v, lbl in zip(vectors, labels):
        by_cls[lbl].append(v)
    if len(by_cls) < 2:
        return 0.0

    global_mean = [sum(v[j] for v in vectors) / n for j in range(d)]
    tr_sb = 0.0
    tr_sw = 0.0
    for grp in by_cls.values():
        nc = len(grp)
        cmean = [sum(v[j] for v in grp) / nc for j in range(d)]
        tr_sb += nc * sum((cmean[j] - global_mean[j]) ** 2 for j in range(d))
        for v in grp:
            tr_sw += sum((v[j] - cmean[j]) ** 2 for j in range(d))
    tr_sb /= float(n)
    tr_sw /= float(n)
    return round(tr_sb / max(tr_sw, 1e-12), 6)


def compute_silhouette_score(
    vectors: list[list[float]],
    labels: list[int | str],
    *,
    metric: str = "cosine",
) -> float:
    """Compute exact mean Silhouette score in [-1, 1] over cluster labels."""
    n = len(vectors)
    if n < 3 or n != len(labels):
        return 0.0
    unique_lbls = sorted(set(labels), key=str)
    if len(unique_lbls) < 2:
        return 0.0

    # Precompute norms for cosine distance
    norms = [math.sqrt(max(sum(x * x for x in v), 1e-24)) for v in vectors]

    def _dist(i: int, j: int) -> float:
        if i == j:
            return 0.0
        vi, vj = vectors[i], vectors[j]
        if metric == "euclidean":
            return math.sqrt(sum((a - b) * (a - b) for a, b in zip(vi, vj)))
        dot = sum(a * b for a, b in zip(vi, vj))
        cos = max(-1.0, min(1.0, dot / (norms[i] * norms[j])))
        return 1.0 - cos

    dmat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            dij = _dist(i, j)
            dmat[i][j] = dmat[j][i] = dij

    by_cls: dict[Any, list[int]] = defaultdict(list)
    for i, lbl in enumerate(labels):
        by_cls[lbl].append(i)

    s_vals: list[float] = []
    for i in range(n):
        ci = labels[i]
        same = [j for j in by_cls[ci] if j != i]
        a_i = sum(dmat[i][j] for j in same) / len(same) if same else 0.0
        b_i = min(
            sum(dmat[i][j] for j in idxs) / len(idxs)
            for lbl, idxs in by_cls.items()
            if lbl != ci and idxs
        )
        denom = max(a_i, b_i)
        s_vals.append((b_i - a_i) / denom if denom > 1e-12 else 0.0)
    return round(sum(s_vals) / len(s_vals), 6)


def _solve_linear_system_py(a: list[list[float]], b_cols: list[list[float]]) -> list[list[float]]:
    """Exact Gaussian elimination with partial pivoting for A X = B in pure Python."""
    n = len(a)
    k = len(b_cols[0])
    aug = [list(a[i]) + list(b_cols[i]) for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-15:
            aug[piv][col] = 1e-15
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, n + k):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            row_c = aug[col]
            for j in range(col, n + k):
                row_r[j] -= factor * row_c[j]
    return [row[n:] for row in aug]


def compute_grouped_ridge_probe_accuracy(
    vectors: list[list[float]],
    labels: list[int | str],
    group_ids: list[str] | None = None,
    *,
    ridge_lambda: float = 1.0,
) -> dict[str, Any]:
    """Dual-kernel L2 Ridge linear probe with grouped cross-validation (holds out unseen meanings)."""
    n = len(vectors)
    if n < 4 or n != len(labels):
        return {"accuracy_pct": 0.0, "n_samples": n, "n_folds": 0, "grouped_by_meaning": bool(group_ids)}

    classes = sorted(set(labels), key=str)
    if len(classes) < 2:
        return {"accuracy_pct": 0.0, "n_samples": n, "n_folds": 0, "grouped_by_meaning": bool(group_ids)}
    cls_to_idx = {c: idx for idx, c in enumerate(classes)}
    k_cls = len(classes)

    # Build folds grouped by meaning_id if supplied (prevents topic memorization!), else 5-fold stratified
    if group_ids is not None and len(set(group_ids)) >= 2:
        unique_groups = sorted(set(group_ids))
        n_folds = min(len(unique_groups), 6)
        group_to_fold = {g: i % n_folds for i, g in enumerate(unique_groups)}
        folds = [group_to_fold[g] for g in group_ids]
        grouped = True
    else:
        n_folds = min(5, n)
        folds = [i % n_folds for i in range(n)]
        grouped = False

    # Use NumPy fast-path if available, else exact pure-Python dual solver
    try:
        import numpy as np

        x_all = np.asarray(vectors, dtype=np.float64)
        y_idx = np.array([cls_to_idx[c] for c in labels], dtype=np.int64)
        correct = 0
        total = 0
        for f in range(n_folds):
            te_mask = np.array([fi == f for fi in folds], dtype=bool)
            tr_mask = ~te_mask
            if not tr_mask.any() or not te_mask.any():
                continue
            x_tr, x_te = x_all[tr_mask], x_all[te_mask]
            mu = x_tr.mean(axis=0, keepdims=True)
            sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
            x_tr_n = (x_tr - mu) / sd
            x_te_n = (x_te - mu) / sd
            y_oh = np.zeros((x_tr_n.shape[0], k_cls), dtype=np.float64)
            y_oh[np.arange(x_tr_n.shape[0]), y_idx[tr_mask]] = 1.0
            gram = x_tr_n @ x_tr_n.T + float(ridge_lambda) * np.eye(x_tr_n.shape[0], dtype=np.float64)
            alpha = np.linalg.solve(gram, y_oh)
            preds = np.argmax((x_te_n @ x_tr_n.T) @ alpha, axis=1)
            correct += int(np.sum(preds == y_idx[te_mask]))
            total += int(te_mask.sum())
        return {
            "accuracy_pct": round(100.0 * correct / max(total, 1), 2),
            "n_samples": total,
            "n_folds": n_folds,
            "grouped_by_meaning": grouped,
        }
    except ImportError:
        pass

    d = len(vectors[0])
    correct = 0
    total = 0
    for f in range(n_folds):
        tr_idx = [i for i in range(n) if folds[i] != f]
        te_idx = [i for i in range(n) if folds[i] == f]
        if not tr_idx or not te_idx:
            continue
        ntr = len(tr_idx)
        mu = [sum(vectors[i][j] for i in tr_idx) / ntr for j in range(d)]
        sd = [
            max(math.sqrt(sum((vectors[i][j] - mu[j]) ** 2 for i in tr_idx) / ntr), 1e-6)
            for j in range(d)
        ]
        x_tr_n = [[(vectors[i][j] - mu[j]) / sd[j] for j in range(d)] for i in tr_idx]
        x_te_n = [[(vectors[i][j] - mu[j]) / sd[j] for j in range(d)] for i in te_idx]

        gram = [[0.0] * ntr for _ in range(ntr)]
        for a_i in range(ntr):
            va = x_tr_n[a_i]
            for b_i in range(a_i, ntr):
                dot = sum(va[j] * x_tr_n[b_i][j] for j in range(d))
                gram[a_i][b_i] = gram[b_i][a_i] = dot + (ridge_lambda if a_i == b_i else 0.0)
        y_oh = [[1.0 if cls_to_idx[labels[i]] == c else 0.0 for c in range(k_cls)] for i in tr_idx]
        alpha = _solve_linear_system_py(gram, y_oh)

        for local_t, orig_i in enumerate(te_idx):
            vt = x_te_n[local_t]
            k_vec = [sum(vt[j] * x_tr_n[a_i][j] for j in range(d)) for a_i in range(ntr)]
            scores = [sum(k_vec[a_i] * alpha[a_i][c] for a_i in range(ntr)) for c in range(k_cls)]
            pred = max(range(k_cls), key=lambda c: scores[c])
            if pred == cls_to_idx[labels[orig_i]]:
                correct += 1
            total += 1
    return {
        "accuracy_pct": round(100.0 * correct / max(total, 1), 2),
        "n_samples": total,
        "n_folds": n_folds,
        "grouped_by_meaning": grouped,
    }


def compute_linear_cka(x: list[list[float]], y: list[list[float]]) -> float:
    """Centered Linear CKA (Kornblith et al., 2019), NumPy fast-path with pure-Python fallback."""
    n = len(x)
    if n < 2 or n != len(y):
        return 0.0
    try:
        import numpy as np

        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        xc = xa - xa.mean(axis=0, keepdims=True)
        yc = ya - ya.mean(axis=0, keepdims=True)
        kx = xc @ xc.T
        ky = yc @ yc.T
        num = float(np.sum(kx * ky))
        den = math.sqrt(max(float(np.sum(kx * kx)) * float(np.sum(ky * ky)), 1e-24))
        return round(max(0.0, min(1.0, num / den)), 6)
    except ImportError:
        from shobdo_interp.common import linear_cka

        return float(linear_cka(x, y))


def summarize_roofline_measurements(
    latencies_by_thread: dict[int, list[float]],
    rss_by_thread: dict[int, float] | None = None,
    extra_by_thread: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute P50/P95/P99 tail latency, QPS, speedup vs 1T, Amdahl efficiency, and recommended thread count."""
    if not latencies_by_thread:
        raise ValueError("latencies_by_thread must be non-empty")

    ordered_threads = sorted(int(t) for t in latencies_by_thread)
    if any(t < 1 for t in ordered_threads):
        raise ValueError(f"Thread counts must be >= 1, got {ordered_threads}")

    base_t = 1 if 1 in latencies_by_thread else ordered_threads[0]
    base_lats = [float(v) for v in latencies_by_thread[base_t]]
    if not base_lats or any(v <= 0.0 or not math.isfinite(v) for v in base_lats):
        raise ValueError(f"Invalid latency samples at {base_t}T")
    base_mean = statistics.mean(base_lats)

    per_thread: dict[str, dict[str, Any]] = {}
    amdahl_p_estimates: list[float] = []

    for t in ordered_threads:
        lats = [float(v) for v in latencies_by_thread[t]]
        if not lats or any(v <= 0.0 or not math.isfinite(v) for v in lats):
            raise ValueError(f"Invalid latency samples at {t}T")
        mean_ms = statistics.mean(lats)
        std_ms = statistics.pstdev(lats) if len(lats) > 1 else 0.0
        p50_ms = _percentile(lats, 50.0)
        p95_ms = _percentile(lats, 95.0)
        p99_ms = _percentile(lats, 99.0)
        qps = 1000.0 / max(mean_ms, 1e-9)
        speedup = base_mean / max(mean_ms, 1e-9)
        eff_pct = 100.0 * speedup / float(t)
        if t > 1 and speedup > 1.0:
            # S(t) = 1 / ((1 - p) + p / t) => p = (1 - 1/S(t)) / (1 - 1/t)
            p_est = (1.0 - 1.0 / speedup) / (1.0 - 1.0 / float(t))
            amdahl_p_estimates.append(max(0.0, min(1.0, p_est)))

        rec: dict[str, Any] = {
            "threads": t,
            "n_samples": len(lats),
            "p50_ms": round(p50_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "p99_ms": round(p99_ms, 3),
            "mean_ms": round(mean_ms, 3),
            "std_ms": round(std_ms, 3),
            "min_ms": round(min(lats), 3),
            "max_ms": round(max(lats), 3),
            "throughput_qps": round(qps, 3),
            "speedup_vs_1t": round(speedup, 4),
            "amdahl_efficiency_pct": round(eff_pct, 2),
            "rss_mb": round(float((rss_by_thread or {}).get(t, 0.0)), 2),
        }
        if extra_by_thread and t in extra_by_thread:
            rec.update(extra_by_thread[t])
        per_thread[str(t)] = rec

    # Recommended thread count: highest speedup tier retaining >=50% parallel efficiency AND >=10% gain over smaller tier
    recommended = base_t
    best_eff_mean = per_thread[str(base_t)]["mean_ms"]
    for t in ordered_threads:
        if t == base_t:
            continue
        info = per_thread[str(t)]
        if info["amdahl_efficiency_pct"] >= 50.0 and info["mean_ms"] <= best_eff_mean * 0.90:
            recommended = t
            best_eff_mean = info["mean_ms"]

    p_frac = statistics.mean(amdahl_p_estimates) if amdahl_p_estimates else 0.0
    s_frac = 1.0 - p_frac
    max_theo = (1.0 / s_frac) if s_frac > 1e-6 else float(max(ordered_threads))
    rec_info = per_thread[str(recommended)]
    tail_amp = rec_info["p99_ms"] / max(rec_info["p50_ms"], 1e-9)

    return {
        "recommended_threads": recommended,
        "best_throughput_qps": round(max(v["throughput_qps"] for v in per_thread.values()), 3),
        "recommended_p50_ms": rec_info["p50_ms"],
        "recommended_p95_ms": rec_info["p95_ms"],
        "recommended_p99_ms": rec_info["p99_ms"],
        "tail_amplification_p99_to_p50": round(tail_amp, 3),
        "amdahl_parallel_fraction": round(p_frac, 4),
        "amdahl_serial_fraction": round(s_frac, 4),
        "amdahl_max_theoretical_speedup": round(min(max_theo, 64.0), 2),
        "per_thread": per_thread,
    }


def classify_tensor_module(
    init_name: str,
    consumer_ops_and_names: list[tuple[str, str]],
    *,
    model_family: str = "",
) -> str:
    """Classify an ONNX weight tensor into one of the 7 architectural modules using name + consumer nodes."""
    in_low = init_name.lower()
    ops = {op for op, _ in consumer_ops_and_names}
    c_low = " ".join(nm.lower() for _, nm in consumer_ops_and_names)
    combined = f"{in_low} {c_low}"

    # 1. DSP Vocoder (Voice harmonic/noise/flap_gate/STFT/cepstrum/polish)
    dsp_kws = (
        "vocoder",
        "harmonic",
        "flap_gate",
        "/noise/",
        "vocoder.noise",
        "stft",
        "istft",
        "cepstrum",
        "dirichlet",
        "pulse",
        "treble",
        "polish",
    )
    if any(kw in combined for kw in dsp_kws):
        return "dsp_vocoder"

    # 2. Output heads (LM head, CTC head, DBNet prob head, Voice prosody/duration out head)
    head_kws = ("lm_head", "ctc_head", "prob_head", "sc_head", "prosody_head", "duration/out", "duration.out")
    if any(kw in combined for kw in head_kws):
        return "output_head"

    # 3. Embeddings (token/char/speaker/voice lookup tables)
    emb_kws = ("char_emb", "tgt_emb", "tokens.weight", "voices.weight", "frame_voices", "syllable_weight", "speaker_film.0")
    if "Gather" in ops or any(kw in combined for kw in emb_kws):
        return "embedding"

    # 4. Normalization layers (RMSNorm / LayerNorm / BatchNorm)
    norm_kws = ("norm", "running_mean", "running_var", ".n1.", ".n2.", "/n1/", "/n2/", "ff1_n", "attn_n", "conv_n", "conv_dw_n")
    if "LayerNormalization" in ops or "BatchNormalization" in ops or any(kw in combined for kw in norm_kws):
        return "norm"

    # 5. Convolutions (depthwise/pointwise/stem/FPN/CNN/subsampling)
    conv_kws = ("dw_conv", "depthwise", "conv_dw", "conv_pw", "/cnn/", "/stem/", "/s2/", "/s3/", "/s4/", "/s5/", "/l2/", "/l3/", "/l4/", "/l5/", "duration.conv")
    if "Conv" in ops or "ConvTranspose" in ops or any(kw in combined for kw in conv_kws):
        return "conv"

    # 6. Attention projections (QKV, self/cross attention, output projection)
    attn_kws = (
        "attention",
        "attn",
        "qkv",
        "self_q",
        "self_k",
        "self_v",
        "self_o",
        "cross_q",
        "cross_k",
        "cross_v",
        "cross_o",
        "/o/matmul",
    )
    if any(kw in combined for kw in attn_kws):
        return "attention"

    # 7. FFN / MLP / projection layers (default for remaining linear/MatMul layers)
    ffn_kws = (
        "ff_in",
        "ff_out",
        "ff1",
        "ff2",
        "wi_0",
        "wi_1",
        "/wo/",
        "expand",
        "project",
        "feat_proj",
        "out_proj",
        "sc_backproj",
        "prosody_projection",
        "frame_position",
        "speaker_film",
        "/se/",
        ".se.",
    )
    if any(kw in combined for kw in ffn_kws) or ("MatMulInteger" in ops) or ("MatMul" in ops) or ("Gemm" in ops):
        return "ffn"

    return "conv" if model_family == "read" else "ffn"


def compute_fp32_simulated_ptq_sqnr_db(flat_vals: list[float], dims: list[int]) -> dict[str, float]:
    """Simulate per-channel asymmetric 8-bit uniform PTQ on FP32 weights and compute SQNR (dB) + dynamic range."""
    n = len(flat_vals)
    if n == 0:
        return {"sqnr_db": 48.16, "dynamic_range_db": 0.0, "excess_kurtosis": 0.0, "outlier_ratio": 1.0}

    # Determine channel grouping (per last-dim column for 2D MatMul weights, per dim[0] for Conv/other)
    if len(dims) >= 2 and dims[0] > 1 and dims[-1] > 1:
        n_ch = dims[0] if len(dims) >= 3 else dims[-1]
        per_col = len(dims) == 2
    else:
        n_ch = 1
        per_col = False

    sig_pow = 0.0
    err_pow = 0.0
    if n_ch == 1:
        lo = min(flat_vals)
        hi = max(flat_vals)
        scale = (hi - lo) / 255.0
        for x in flat_vals:
            sig_pow += x * x
            if scale > 1e-18:
                q = round((x - lo) / scale)
                q = 0 if q < 0 else (255 if q > 255 else q)
                xq = lo + q * scale
                d = x - xq
                err_pow += d * d
    elif per_col:
        cols = dims[-1]
        rows = n // max(cols, 1)
        c_lo = [float("inf")] * cols
        c_hi = [float("-inf")] * cols
        for idx, x in enumerate(flat_vals):
            c = idx % cols
            if x < c_lo[c]:
                c_lo[c] = x
            if x > c_hi[c]:
                c_hi[c] = x
        scales = [(c_hi[c] - c_lo[c]) / 255.0 for c in range(cols)]
        for idx, x in enumerate(flat_vals):
            c = idx % cols
            sig_pow += x * x
            sc = scales[c]
            if sc > 1e-18:
                q = round((x - c_lo[c]) / sc)
                q = 0 if q < 0 else (255 if q > 255 else q)
                d = x - (c_lo[c] + q * sc)
                err_pow += d * d
        _ = rows
    else:
        stride = max(n // max(n_ch, 1), 1)
        for ch in range(n_ch):
            seg = flat_vals[ch * stride : (ch + 1) * stride]
            if not seg:
                continue
            lo = min(seg)
            hi = max(seg)
            sc = (hi - lo) / 255.0
            for x in seg:
                sig_pow += x * x
                if sc > 1e-18:
                    q = round((x - lo) / sc)
                    q = 0 if q < 0 else (255 if q > 255 else q)
                    d = x - (lo + q * sc)
                    err_pow += d * d

    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-24) / max(err_pow, 1e-24)) if sig_pow > 1e-24 else 48.16
    sqnr_db = max(0.0, min(60.0, sqnr_db))
    return {"sqnr_db": round(sqnr_db, 2), **_distribution_stats_py(flat_vals)}


def compute_int8_quantized_sqnr_db(
    q_vals: list[float],
    dims: list[int],
    scales: list[float],
    zero_points: list[float] | None = None,
) -> dict[str, float]:
    """Compute analytical per-channel Bennett SQNR (dB) and distribution stats on quantized UINT8/INT8 weights."""
    n = len(q_vals)
    if n == 0:
        return {"sqnr_db": 48.16, "dynamic_range_db": 0.0, "excess_kurtosis": 0.0, "outlier_ratio": 1.0}
    zps = zero_points if zero_points else [0.0]
    n_sc = len(scales)
    n_zp = len(zps)

    deq: list[float] = []
    sig_pow = 0.0
    noise_pow = 0.0
    cols = dims[-1] if len(dims) >= 2 else 1
    stride = max(n // max(dims[0], 1), 1) if len(dims) >= 2 else 1
    per_col = len(dims) >= 2 and n_sc == cols
    per_row = len(dims) >= 2 and not per_col and n_sc == dims[0]

    for idx, qv in enumerate(q_vals):
        if per_col:
            c = idx % cols
            sc = scales[c]
            zp = zps[c] if n_zp == cols else zps[0]
        elif per_row:
            r = min(idx // stride, dims[0] - 1)
            sc = scales[r]
            zp = zps[r] if n_zp == dims[0] else zps[0]
        else:
            sc = scales[0] if n_sc else 1.0
            zp = zps[0]
        w = (qv - zp) * sc
        deq.append(w)
        sig_pow += w * w
        noise_pow += (sc * sc) / 12.0

    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-24) / max(noise_pow, 1e-24)) if sig_pow > 1e-24 else 48.16
    sqnr_db = max(0.0, min(60.0, sqnr_db))
    return {"sqnr_db": round(sqnr_db, 2), **_distribution_stats_py(deq)}


def _distribution_stats_py(flat_vals: list[float]) -> dict[str, float]:
    n = len(flat_vals)
    if n == 0:
        return {"dynamic_range_db": 0.0, "excess_kurtosis": 0.0, "outlier_ratio": 1.0}
    mean = sum(flat_vals) / float(n)
    m2 = 0.0
    m4 = 0.0
    for x in flat_vals:
        d = x - mean
        d2 = d * d
        m2 += d2
        m4 += d2 * d2
    var = m2 / float(n)
    kurt = ((m4 / float(n)) / (var * var) - 3.0) if var > 1e-24 else 0.0
    abs_s = sorted(abs(x) for x in flat_vals)
    max_abs = abs_s[-1]
    p50 = _percentile(abs_s, 50.0)
    p999 = _percentile(abs_s, 99.9)
    nz = [v for v in abs_s if v > 1e-12]
    if nz:
        p01_nz = _percentile(nz, 1.0)
        denom_med = p50 if p50 > 1e-12 else _percentile(nz, 50.0)
        outlier = p999 / max(denom_med, 1e-12)
        dyn_db = 20.0 * math.log10(max(max_abs / max(p01_nz, 1e-12), 1.0))
    else:
        outlier = 1.0
        dyn_db = 0.0
    return {
        "dynamic_range_db": round(min(dyn_db, 140.0), 2),
        "excess_kurtosis": round(max(-3.0, min(kurt, 5000.0)), 4),
        "outlier_ratio": round(min(outlier, 10000.0), 4),
    }


def _compute_sqnr_and_stats_np(
    np: Any,
    arr: Any,
    *,
    is_quantized: bool,
    scale: Any | None = None,
    zp: Any | None = None,
) -> dict[str, float]:
    """Vectorized NumPy PTQ SQNR (dB), dynamic range (dB), kurtosis, and outlier ratio."""
    dims = [int(d) for d in arr.shape]
    if arr.size == 0:
        return {"sqnr_db": 48.16, "dynamic_range_db": 0.0, "excess_kurtosis": 0.0, "outlier_ratio": 1.0}

    if is_quantized and scale is not None:
        w_q = arr.astype(np.float64)
        sc = np.asarray(scale, dtype=np.float64)
        if zp is not None:
            z = np.asarray(zp, dtype=np.float64)
            if z.ndim == 0 or z.size == 1:
                w_q = w_q - float(z.reshape(-1)[0])
            elif z.ndim == 1 and w_q.ndim >= 2:
                if z.size == w_q.shape[-1]:
                    w_q = w_q - z.reshape((1,) * (w_q.ndim - 1) + (-1,))
                elif z.size == w_q.shape[0]:
                    w_q = w_q - z.reshape((-1,) + (1,) * (w_q.ndim - 1))
        if sc.ndim == 0 or sc.size == 1:
            sc_b = np.broadcast_to(np.asarray(float(sc.reshape(-1)[0]), dtype=np.float64), w_q.shape)
        elif sc.ndim == 1 and w_q.ndim >= 2:
            if sc.size == w_q.shape[-1]:
                sc_b = np.broadcast_to(sc.reshape((1,) * (w_q.ndim - 1) + (-1,)), w_q.shape)
            elif sc.size == w_q.shape[0]:
                sc_b = np.broadcast_to(sc.reshape((-1,) + (1,) * (w_q.ndim - 1)), w_q.shape)
            else:
                sc_b = np.full(w_q.shape, float(np.mean(sc)), dtype=np.float64)
        else:
            sc_b = np.full(w_q.shape, float(np.mean(sc)), dtype=np.float64)
        w = w_q * sc_b
        sig_pow = float(np.mean(w * w))
        noise_pow = float(np.mean((sc_b * sc_b) / 12.0))
    else:
        w = arr.astype(np.float64)
        if w.ndim == 2 and min(dims) > 1:
            lo = w.min(axis=0, keepdims=True)
            hi = w.max(axis=0, keepdims=True)
        elif w.ndim >= 3 and dims[0] > 1:
            axes = tuple(range(1, w.ndim))
            lo = w.min(axis=axes, keepdims=True)
            hi = w.max(axis=axes, keepdims=True)
        else:
            lo = np.min(w)
            hi = np.max(w)
        sc = (hi - lo) / 255.0
        safe_sc = np.where(sc > 1e-18, sc, 1.0)
        q = np.clip(np.rint((w - lo) / safe_sc), 0.0, 255.0)
        wq = np.where(sc > 1e-18, lo + q * sc, w)
        diff = w - wq
        sig_pow = float(np.mean(w * w))
        noise_pow = float(np.mean(diff * diff))

    sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-24) / max(noise_pow, 1e-24)) if sig_pow > 1e-24 else 48.16
    sqnr_db = max(0.0, min(60.0, sqnr_db))

    flat = w.reshape(-1)
    mean = float(np.mean(flat))
    c = flat - mean
    var = float(np.mean(c * c))
    kurt = (float(np.mean((c * c) ** 2)) / (var * var) - 3.0) if var > 1e-24 else 0.0
    abs_v = np.abs(flat)
    max_abs = float(np.max(abs_v))
    p50 = float(np.percentile(abs_v, 50.0))
    p999 = float(np.percentile(abs_v, 99.9))
    nz = abs_v[abs_v > 1e-12]
    if nz.size > 0:
        p01_nz = float(np.percentile(nz, 1.0))
        denom_med = p50 if p50 > 1e-12 else float(np.percentile(nz, 50.0))
        outlier = p999 / max(denom_med, 1e-12)
        dyn_db = 20.0 * math.log10(max(max_abs / max(p01_nz, 1e-12), 1.0))
    else:
        outlier = 1.0
        dyn_db = 0.0

    return {
        "sqnr_db": round(sqnr_db, 2),
        "dynamic_range_db": round(min(dyn_db, 140.0), 2),
        "excess_kurtosis": round(max(-3.0, min(kurt, 5000.0)), 4),
        "outlier_ratio": round(min(outlier, 10000.0), 4),
    }


def rank_module_ptq_sensitivity(module_stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Assign quantization_sensitivity_score and rank (1 = most PTQ-sensitive) across non-empty modules."""
    scored: list[tuple[float, str]] = []
    out: dict[str, dict[str, Any]] = {}
    for mod, info in module_stats.items():
        rec = dict(info)
        if int(rec.get("total_params", 0)) <= 0:
            rec["quantization_sensitivity_score"] = 0.0
            rec["quantization_sensitivity_rank"] = None
            out[mod] = rec
            continue
        sqnr = float(rec.get("weight_sqnr_db", 48.16))
        dyn = float(rec.get("dynamic_range_db", 0.0))
        kurt = max(0.0, float(rec.get("excess_kurtosis", 0.0)))
        # Higher score => more sensitive to 8-bit PTQ (lower SQNR, wider dynamic range, heavier tails)
        score = max(0.0, 48.16 - sqnr) * 2.0 + max(0.0, dyn - 48.16) * 0.5 + math.log1p(kurt) * 3.0
        rec["quantization_sensitivity_score"] = round(score, 3)
        scored.append((score, mod))
        out[mod] = rec

    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    for rank, (_, mod) in enumerate(scored, start=1):
        out[mod]["quantization_sensitivity_rank"] = rank
    return out


# ---------------------------------------------------------------------------
# Held-out dataset loaders (strictly clean-room registered sources)
# ---------------------------------------------------------------------------


def _try_load_vashantor_test_groups(work_dir: Path, seed: int) -> tuple[list[dict[str, Any]], str]:
    """Load real Vashantor 5-region test set (zmsali/bangla-dialect-normalization) when available."""
    vash_dir = work_dir / "vashantor_cache"
    test_jsonl = vash_dir / "test.jsonl"
    if not test_jsonl.is_file():
        if importlib.util.find_spec("huggingface_hub") is not None:
            try:
                from huggingface_hub import snapshot_download

                snapshot_download(
                    "zmsali/bangla-dialect-normalization",
                    repo_type="dataset",
                    local_dir=str(vash_dir),
                    allow_patterns=["test.jsonl"],
                )
            except Exception:
                return [], "builtin_curated"

    if not test_jsonl.is_file():
        return [], "builtin_curated"

    by_std: dict[str, dict[str, Any]] = {}
    for line in test_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        reg = str(row.get("region", "")).strip()
        std_bn = normalize_bn_text(str(row.get("standard_bangla", "")))
        dia_bn = normalize_bn_text(str(row.get("dialect_bangla", "")))
        en = normalize_bn_text(str(row.get("english", "")))
        if reg not in BANGLA_REGIONS or not std_bn or not dia_bn or len(dia_bn) > 160:
            continue
        grp = by_std.setdefault(
            std_bn,
            {
                "meaning_id": f"vash_{hashlib.sha1(std_bn.encode('utf-8')).hexdigest()[:8]}",
                "standard_bangla": std_bn,
                "english": en,
                "regions": {},
            },
        )
        if reg not in grp["regions"]:
            grp["regions"][reg] = dia_bn

    # Prioritize groups covering >= 3 distinct regions for clean multi-region pairs
    groups = [g for g in by_std.values() if len(g["regions"]) >= 3]
    rng = random.Random(seed)
    groups.sort(key=lambda g: (-len(g["regions"]), g["meaning_id"]))
    full5 = [g for g in groups if len(g["regions"]) == 5]
    if len(full5) >= 8:
        rng.shuffle(full5)
        return full5[:24], "vashantor_test"
    if len(groups) >= 6:
        rng.shuffle(groups)
        return groups[:24], "vashantor_test"
    return [], "builtin_curated"


def _try_load_banglatlit_test_probes(work_dir: Path, seed: int, limit: int = 32) -> tuple[list[tuple[str, str]], str]:
    """Load real BanglaTLit test split (aplycaebous/BanglaTLit) when available."""
    tlit_dir = work_dir / "banglatlit_cache"
    test_csv = tlit_dir / "BanglaTLiT_test.csv"
    if not test_csv.is_file():
        if importlib.util.find_spec("huggingface_hub") is not None:
            try:
                from huggingface_hub import snapshot_download

                snapshot_download(
                    "aplycaebous/BanglaTLit",
                    repo_type="dataset",
                    local_dir=str(tlit_dir),
                    allow_patterns=["BanglaTLiT_test.csv"],
                )
            except Exception:
                return [], "builtin_curated"

    if not test_csv.is_file():
        return [], "builtin_curated"

    rows: list[tuple[str, str]] = []
    with test_csv.open(encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            src = normalize_bn_text(row.get("text_transliterated", ""))
            tgt = normalize_bn_text(row.get("text_bengali", ""))
            if src and tgt and 8 <= len(src) <= 140 and len(tgt) <= 160:
                rows.append((src, tgt))
    if not rows:
        return [], "builtin_curated"
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:limit], "banglatlit_test"


def build_matched_dialect_pairs(
    groups: list[dict[str, Any]],
    *,
    max_pairs_per_direction: int = 2,
    seed: int = 20261209,
) -> list[dict[str, Any]]:
    """Build balanced directed minimal pairs (region_A -> region_B) sharing identical Standard Bangla meaning."""
    by_dir: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for grp in groups:
        regs = grp["regions"]
        std_bn = grp["standard_bangla"]
        mid = grp["meaning_id"]
        for ra in BANGLA_REGIONS:
            if ra not in regs:
                continue
            for rb in BANGLA_REGIONS:
                if rb == ra or rb not in regs:
                    continue
                if regs[ra] == regs[rb]:
                    continue
                by_dir[(ra, rb)].append(
                    {
                        "meaning_id": mid,
                        "standard_bangla": std_bn,
                        "region_a": ra,
                        "region_b": rb,
                        "text_a": regs[ra],
                        "text_b": regs[rb],
                    }
                )
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    for ra in BANGLA_REGIONS:
        for rb in BANGLA_REGIONS:
            if ra == rb:
                continue
            cands = list(by_dir.get((ra, rb), []))
            rng.shuffle(cands)
            pairs.extend(cands[:max_pairs_per_direction])
    return pairs


# ---------------------------------------------------------------------------
# Sense Decoder Helpers for Live ONNX Experiments (Experiments 1 & 2)
# ---------------------------------------------------------------------------


def _decode_from_cross_kv(
    dec_sess: Any,
    cross_outputs: list[Any],
    src_mask: Any,
    cfg: dict[str, Any],
    pieces: list[str],
    *,
    mode: str,
    src_text: str,
    max_new_tokens: int = 96,
    mix_bias: float = 1.5,
) -> tuple[str, list[int], Any]:
    """Run shipped Sense INT8 decoder greedily from precomputed cross-KV tensors; returns (text, ids, step0_logits)."""
    import numpy as np
    from shobdo import SenseONNX
    from shobdo_sense.frontend import MODE_MIX, mix_latin_bias_ids

    n_layers = int(cfg["dec_layers"])
    pad_id = int(cfg.get("pad_id", 0))
    eos_id = int(cfg["eos_id"])
    bos_id = int(cfg["bos_id"])
    bias_ids = mix_latin_bias_ids(src_text, pieces) if (mode == MODE_MIX and mix_bias != 0.0) else []

    base = {
        "src_mask": src_mask,
        **{f"cross_{'kv'[o]}_{i}": cross_outputs[2 * i + o] for i in range(n_layers) for o in (0, 1)},
    }
    past = [
        np.zeros((1, int(cfg["dec_n_heads"]), 0, int(cfg["dec_d_kv"])), dtype=np.float32)
        for _ in range(2 * n_layers)
    ]
    cur_tok = bos_id
    gen: list[int] = []
    tok_buf = np.empty((1, 1), dtype=np.int64)
    step_buf = np.empty((1,), dtype=np.int64)
    step0_logits = None
    max_steps = min(max_new_tokens, int(cfg["max_tgt_len"]) - 1)

    for step in range(max_steps):
        tok_buf[0, 0] = cur_tok
        step_buf[0] = step
        outs = dec_sess.run(
            None,
            {
                **base,
                "token_id": tok_buf,
                "step_pos": step_buf,
                **{f"past_{'kv'[o]}_{i}": past[2 * i + o] for i in range(n_layers) for o in (0, 1)},
            },
        )
        logits = outs[0][0].astype(np.float32, copy=True)
        if step == 0:
            step0_logits = logits.copy()
        if pad_id >= 0:
            logits[pad_id] = -1e9
        if step == 0:
            logits[eos_id] = -1e9
        if bias_ids:
            logits[bias_ids] += mix_bias
        nxt = int(np.argmax(logits))
        if nxt == eos_id:
            break
        gen.append(nxt)
        cur_tok = nxt
        past = outs[1:]

    return SenseONNX._decode_sp(gen, pieces), gen, step0_logits


def _decoder_step0_logits(
    dec_sess: Any,
    cross_outputs: list[Any],
    src_mask: Any,
    cfg: dict[str, Any],
) -> Any:
    """Single-step Sense decoder forward pass (step 0) returning raw [vocab_size] logits."""
    import numpy as np

    n_layers = int(cfg["dec_layers"])
    bos_id = int(cfg["bos_id"])
    feed = {
        "src_mask": src_mask,
        "token_id": np.array([[bos_id]], dtype=np.int64),
        "step_pos": np.array([0], dtype=np.int64),
        **{f"cross_{'kv'[o]}_{i}": cross_outputs[2 * i + o] for i in range(n_layers) for o in (0, 1)},
        **{
            f"past_{'kv'[o]}_{i}": np.zeros((1, int(cfg["dec_n_heads"]), 0, int(cfg["dec_d_kv"])), dtype=np.float32)
            for i in range(n_layers)
            for o in (0, 1)
        },
    }
    return dec_sess.run(None, feed)[0][0].astype(np.float64)


# ---------------------------------------------------------------------------
# Live Experiment 1: Universal Transformer ACT Loop 1..4 Early-Exit Frontier
# ---------------------------------------------------------------------------


def run_experiment_act(
    models_dir: Path,
    work_dir: Path,
    discovery: dict[str, Any],
    *,
    seed: int = 20261209,
    threads: int = 1,
) -> dict[str, Any]:
    """Run Loop 1..4 Early-Exit ONNX graph surgery across all 10 Sense v2.0 modes."""
    import numpy as np
    import onnxruntime as ort
    from shobdo_sense.frontend import encode_source

    enc_path = models_dir / "shobdo-sense-encoder-int8.onnx"
    dec_path = models_dir / "shobdo-sense-decoder-int8.onnx"
    meta_path = models_dir / "shobdo-sense-meta.json"
    tok_path = models_dir / "shobdo-sense-tokenizer.json"
    for p in (enc_path, dec_path, meta_path, tok_path):
        if not p.is_file():
            return {"status": "missing_model", "missing_file": str(p)}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    cfg = meta["config"]
    pieces: list[str] = tok["pieces"]
    schema = int((meta.get("frontend") or {}).get("version", 2))
    num_loops = int(discovery["num_loops"])

    # Build real early-exit encoder ONNX graphs for Loops 1..4
    surgery_dir = work_dir / "onnx_act_early_exit"
    surgery_reports: dict[str, Any] = {}
    enc_sessions: dict[int, Any] = {}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    for lnum in range(1, num_loops + 1):
        dst = surgery_dir / f"sense_encoder_exit_loop{lnum}.onnx"
        surgery_reports[f"loop_{lnum}"] = build_early_exit_encoder_onnx(enc_path, dst, discovery, exit_loop=lnum)
        enc_sessions[lnum] = ort.InferenceSession(str(dst), opts, providers=["CPUExecutionProvider"])

    dec_sess = ort.InferenceSession(str(dec_path), opts, providers=["CPUExecutionProvider"])

    # Prepare probes per mode (augment <dialect> with Vashantor test & <bn> with BanglaTLit test when available)
    probes_by_mode: dict[str, list[tuple[str, str]]] = {
        m: list(BUILTIN_SENSE_MODE_PROBES[m]) for m in SENSE_10_MODES
    }
    sources_used: list[str] = ["builtin_curated"]

    vash_groups, vash_src = _try_load_vashantor_test_groups(work_dir, seed)
    if vash_groups:
        vash_probes: list[tuple[str, str]] = []
        for grp in vash_groups[:10]:
            for reg in BANGLA_REGIONS:
                if reg in grp["regions"]:
                    std_bn = grp["standard_bangla"]
                    en = grp.get("english", "")
                    ref = f"[{reg}] {std_bn} | {en}" if en else f"[{reg}] {std_bn}"
                    vash_probes.append((grp["regions"][reg], ref))
        if vash_probes:
            probes_by_mode["<dialect>"] = vash_probes[:25]
            sources_used.append(vash_src)

    tlit_probes, tlit_src = _try_load_banglatlit_test_probes(work_dir, seed, limit=24)
    if tlit_probes:
        probes_by_mode["<bn>"] = tlit_probes
        sources_used.append(tlit_src)

    # Warmup every early-exit encoder + decoder
    w_ids, w_feats = encode_source("ami banglay gan gai", "<bn>", int(cfg["max_src_len"]), schema=schema)
    w_feed = {
        "src_ids": np.array([w_ids], dtype=np.int64),
        "src_feats": np.array([w_feats], dtype=np.float32),
        "src_mask": np.ones((1, len(w_ids)), dtype=np.float32),
    }
    for lnum in range(1, num_loops + 1):
        w_cross = enc_sessions[lnum].run(None, w_feed)
        _decoder_step0_logits(dec_sess, w_cross, w_feed["src_mask"], cfg)

    # Evaluate every (mode, loop in 1..4)
    per_mode_results: dict[str, dict[str, dict[str, Any]]] = {}
    sample_trajectories: dict[str, list[dict[str, Any]]] = {}

    for mode in SENSE_10_MODES:
        mode_probes = probes_by_mode[mode]
        refs = [r for _, r in mode_probes]
        # Pre-encode all probes once
        encoded = []
        for src, _ in mode_probes:
            ids, feats = encode_source(src, mode, int(cfg["max_src_len"]), schema=schema)
            encoded.append(
                {
                    "src": src,
                    "src_ids": np.array([ids], dtype=np.int64),
                    "src_feats": np.array([feats], dtype=np.float32),
                    "src_mask": np.ones((1, len(ids)), dtype=np.float32),
                }
            )

        hyps_by_loop: dict[int, list[str]] = {}
        enc_ms_by_loop: dict[int, list[float]] = {}
        tot_ms_by_loop: dict[int, list[float]] = {}

        for lnum in range(1, num_loops + 1):
            hyps: list[str] = []
            enc_times: list[float] = []
            tot_times: list[float] = []
            sess = enc_sessions[lnum]
            for item in encoded:
                t0 = time.perf_counter()
                cross = sess.run(
                    None,
                    {
                        "src_ids": item["src_ids"],
                        "src_feats": item["src_feats"],
                        "src_mask": item["src_mask"],
                    },
                )
                t_enc = time.perf_counter()
                hyp, _, _ = _decode_from_cross_kv(
                    dec_sess,
                    cross,
                    item["src_mask"],
                    cfg,
                    pieces,
                    mode=mode,
                    src_text=item["src"],
                    max_new_tokens=80,
                )
                t_end = time.perf_counter()
                hyps.append(hyp)
                enc_times.append((t_enc - t0) * 1000.0)
                tot_times.append((t_end - t0) * 1000.0)
            hyps_by_loop[lnum] = hyps
            enc_ms_by_loop[lnum] = enc_times
            tot_ms_by_loop[lnum] = tot_times

        loop4_hyps = hyps_by_loop[num_loops]
        loop4_enc_mean = max(statistics.mean(enc_ms_by_loop[num_loops]), 1e-6)
        mode_loop_dict: dict[str, dict[str, Any]] = {}
        for lnum in range(1, num_loops + 1):
            hyps = hyps_by_loop[lnum]
            # For <dialect>, score standard Bangla content + region tag accuracy separately & jointly
            if mode == "<dialect>":
                std_refs = []
                std_hyps = []
                reg_hits = 0
                for r, h in zip(refs, hyps):
                    mr = _REG_PREFIX_RE.match(normalize_bn_text(r))
                    mh = _REG_PREFIX_RE.match(normalize_bn_text(h))
                    rr = mr.group(1) if mr else ""
                    rs = mr.group(2).strip() if mr else normalize_bn_text(r)
                    hr = mh.group(1) if mh else ""
                    hs = mh.group(2).strip() if mh else normalize_bn_text(h)
                    std_refs.append(rs)
                    std_hyps.append(hs)
                    if rr and hr.lower() == rr.lower():
                        reg_hits += 1
                scores = compute_cer_and_exact(std_refs, std_hyps)
                extra_dialect = {"region_acc_pct": round(100.0 * reg_hits / max(len(refs), 1), 2)}
            else:
                scores = compute_cer_and_exact(refs, hyps)
                extra_dialect = {}

            agree_scores = compute_cer_and_exact(loop4_hyps, hyps)
            enc_mean = statistics.mean(enc_ms_by_loop[lnum])
            tot_mean = statistics.mean(tot_ms_by_loop[lnum])
            mode_loop_dict[f"loop_{lnum}"] = {
                "loop": lnum,
                "n_probes": len(refs),
                "cer_pct": scores["cer_pct"],
                "exact_pct": scores["exact_pct"],
                "agreement_with_loop4_pct": agree_scores["exact_pct"],
                "cer_vs_loop4_pct": agree_scores["cer_pct"],
                "encoder_ms": round(enc_mean, 3),
                "encoder_p50_ms": round(_percentile(enc_ms_by_loop[lnum], 50.0), 3),
                "total_ms": round(tot_mean, 3),
                "relative_encoder_flops": round(lnum / float(num_loops), 4),
                "actual_matmul_ratio": discovery["early_exit_plan"][f"loop_{lnum}"]["actual_matmul_ratio"],
                "encoder_speedup_vs_loop4": round(loop4_enc_mean / max(enc_mean, 1e-6), 3),
                **extra_dialect,
            }

        per_mode_results[mode] = mode_loop_dict
        sample_trajectories[mode] = [
            {
                "src": mode_probes[i][0],
                "ref": mode_probes[i][1],
                **{f"loop_{l}": hyps_by_loop[l][i] for l in range(1, num_loops + 1)},
            }
            for i in range(min(2, len(mode_probes)))
        ]

    pareto_summary = compute_act_pareto_summary(per_mode_results, cer_tolerance_pp=1.0)
    return {
        "status": "ok",
        "dataset_source": "+".join(sources_used),
        "threads": threads,
        "loop_boundary_tensors": discovery["loop_tensor_map"],
        "aux_heads": discovery["aux_heads"],
        "surgery_graphs": surgery_reports,
        "per_mode": per_mode_results,
        "pareto_summary": pareto_summary,
        "sample_trajectories": sample_trajectories,
    }


# ---------------------------------------------------------------------------
# Live Experiment 2: Causal Activation Patching & Loop-wise Dialect Probing
# ---------------------------------------------------------------------------


def run_experiment_patching(
    models_dir: Path,
    work_dir: Path,
    discovery: dict[str, Any],
    *,
    seed: int = 20261209,
    threads: int = 1,
) -> dict[str, Any]:
    """Run causal activation patching at Loops 1..4 and layerwise dialect representation probing."""
    import numpy as np
    import onnxruntime as ort
    from shobdo_sense.frontend import encode_source

    enc_path = models_dir / "shobdo-sense-encoder-int8.onnx"
    dec_path = models_dir / "shobdo-sense-decoder-int8.onnx"
    meta_path = models_dir / "shobdo-sense-meta.json"
    tok_path = models_dir / "shobdo-sense-tokenizer.json"
    for p in (enc_path, dec_path, meta_path, tok_path):
        if not p.is_file():
            return {"status": "missing_model", "missing_file": str(p)}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    cfg = meta["config"]
    pieces: list[str] = tok["pieces"]
    schema = int((meta.get("frontend") or {}).get("version", 2))
    d_model = int(cfg.get("d_model", 512))
    num_loops = int(discovery["num_loops"])

    # Discover exact token IDs for the 5 Bangladeshi dialect region tags
    region_tok_ids: dict[str, int] = {}
    for reg in BANGLA_REGIONS:
        tag = f"[{reg}]"
        idx = pieces.index(tag) if tag in pieces else -1
        if idx < 0:
            return {"status": "missing_region_tokens", "missing_tag": tag}
        region_tok_ids[reg] = idx

    # Build probe encoder (exposing h_1..h_4 + inp_embed + half_inp + enc_out) + suffix encoders (l -> 4)
    surgery_dir = work_dir / "onnx_causal_patching"
    probe_onnx = surgery_dir / "sense_encoder_all_loops.onnx"
    probe_meta = build_all_loops_probe_encoder_onnx(enc_path, probe_onnx, discovery, d_model=d_model)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    probe_sess = ort.InferenceSession(str(probe_onnx), opts, providers=["CPUExecutionProvider"])
    probe_out_names = [o.name for o in probe_sess.get_outputs()]
    probe_out_idx = {nm: i for i, nm in enumerate(probe_out_names)}

    suffix_reports: dict[str, Any] = {}
    suffix_sessions: dict[int, Any] = {}
    suffix_input_names: dict[int, list[str]] = {}
    for lnum in range(1, num_loops + 1):
        dst = surgery_dir / f"sense_encoder_suffix_from_loop{lnum}.onnx"
        suffix_reports[f"from_loop_{lnum}"] = build_patching_suffix_encoder_onnx(
            enc_path, dst, discovery, patch_loop=lnum, d_model=d_model
        )
        sess = ort.InferenceSession(str(dst), opts, providers=["CPUExecutionProvider"])
        suffix_sessions[lnum] = sess
        suffix_input_names[lnum] = [i.name for i in sess.get_inputs()]

    dec_sess = ort.InferenceSession(str(dec_path), opts, providers=["CPUExecutionProvider"])

    # Load matched 5-region parallel groups (real Vashantor test if available + curated built-in)
    vash_groups, ds_source = _try_load_vashantor_test_groups(work_dir, seed)
    groups = vash_groups if vash_groups else list(BUILTIN_DIALECT_PARALLEL_GROUPS)
    pairs = build_matched_dialect_pairs(groups, max_pairs_per_direction=2, seed=seed)

    # Collect all unique utterances across groups for single-pass hidden-state caching & layerwise probing
    utterances: list[dict[str, Any]] = []
    utt_cache: dict[tuple[str, str], dict[str, Any]] = {}
    loop_tensors: list[str] = discovery["loop_tensors"]
    half_inp_name: str = discovery.get("half_inp_tensor") or ""
    inp_embed_name: str = discovery.get("inp_embed_tensor") or ""
    reg_bias_name: str = discovery.get("reg_bias_tensor") or ""
    enc_out_name: str = discovery.get("enc_out_tensor") or ""
    cross_kv_names: list[str] = discovery["cross_kv_outputs"]

    for grp in groups:
        for reg in BANGLA_REGIONS:
            if reg not in grp["regions"]:
                continue
            txt = grp["regions"][reg]
            key = (reg, txt)
            if key not in utt_cache:
                ids, feats = encode_source(txt, "<dialect>", int(cfg["max_src_len"]), schema=schema)
                src_mask = np.ones((1, len(ids)), dtype=np.float32)
                outs = probe_sess.run(
                    None,
                    {
                        "src_ids": np.array([ids], dtype=np.int64),
                        "src_feats": np.array([feats], dtype=np.float32),
                        "src_mask": src_mask,
                    },
                )
                cross = [outs[probe_out_idx[nm]] for nm in cross_kv_names]
                step0_lg = _decoder_step0_logits(dec_sess, cross, src_mask, cfg)
                reg_logits = {r: float(step0_lg[region_tok_ids[r]]) for r in BANGLA_REGIONS}
                pred_reg = max(BANGLA_REGIONS, key=lambda r: reg_logits[r])

                entry = {
                    "meaning_id": grp["meaning_id"],
                    "standard_bangla": grp["standard_bangla"],
                    "region": reg,
                    "text": txt,
                    "src_mask": src_mask,
                    "loop_h": {lnum: outs[probe_out_idx[loop_tensors[lnum - 1]]] for lnum in range(1, num_loops + 1)},
                    "inp_embed": outs[probe_out_idx[inp_embed_name]] if inp_embed_name in probe_out_idx else None,
                    "half_inp": outs[probe_out_idx[half_inp_name]] if half_inp_name in probe_out_idx else None,
                    "reg_bias": outs[probe_out_idx[reg_bias_name]] if reg_bias_name in probe_out_idx else None,
                    "enc_out": outs[probe_out_idx[enc_out_name]] if enc_out_name in probe_out_idx else None,
                    "cross_kv": cross,
                    "region_logits": reg_logits,
                    "pred_region": pred_reg,
                }
                utt_cache[key] = entry
                utterances.append(entry)

    # Part 2A: Causal Activation Patching across Loops 1..4 (both sequence_aligned & mean_pooled_shift)
    patching_by_method: dict[str, dict[str, Any]] = {}
    qualitative_examples: list[dict[str, Any]] = []
    valid_pair_count = 0
    clean_correct_count = 0
    for p in pairs:
        ca = utt_cache[(p["region_a"], p["text_a"])]
        cb = utt_cache[(p["region_b"], p["text_b"])]
        if ca["pred_region"] == p["region_a"]:
            clean_correct_count += 1
        if ca["pred_region"] == p["region_a"] and cb["pred_region"] == p["region_b"]:
            valid_pair_count += 1

    for patch_method in ("sequence_aligned", "mean_pooled_shift"):
        per_loop_stats: dict[str, dict[str, Any]] = {}
        for lnum in range(1, num_loops + 1):
            flips_all = 0
            flips_valid = 0
            recoveries_all: list[float] = []
            recoveries_valid: list[float] = []
            logit_shift_vals: list[float] = []
            h_name = loop_tensors[lnum - 1]
            sf_sess = suffix_sessions[lnum]
            sf_ins = set(suffix_input_names[lnum])

            for pair_idx, p in enumerate(pairs):
                ra, rb = p["region_a"], p["region_b"]
                ca = utt_cache[(ra, p["text_a"])]
                cb = utt_cache[(rb, p["text_b"])]
                is_valid = (ca["pred_region"] == ra) and (cb["pred_region"] == rb)

                ld_clean = ca["region_logits"][rb] - ca["region_logits"][ra]
                ld_source = cb["region_logits"][rb] - cb["region_logits"][ra]

                h_patched = align_and_patch_sequence_np(ca["loop_h"][lnum], cb["loop_h"][lnum], mode=patch_method)
                feed: dict[str, Any] = {h_name: h_patched}
                if "src_mask" in sf_ins:
                    feed["src_mask"] = ca["src_mask"]
                if half_inp_name and half_inp_name in sf_ins:
                    feed[half_inp_name] = ca["half_inp"]
                if inp_embed_name and inp_embed_name in sf_ins:
                    feed[inp_embed_name] = ca["inp_embed"]
                if reg_bias_name and reg_bias_name in sf_ins:
                    feed[reg_bias_name] = ca["reg_bias"]

                cross_patched = sf_sess.run(None, feed)
                lg_patched = _decoder_step0_logits(dec_sess, cross_patched, ca["src_mask"], cfg)
                p_reg_logits = {r: float(lg_patched[region_tok_ids[r]]) for r in BANGLA_REGIONS}
                p_pred = max(BANGLA_REGIONS, key=lambda r: p_reg_logits[r])
                ld_patched = p_reg_logits[rb] - p_reg_logits[ra]

                flipped = int(p_pred == rb)
                flips_all += flipped
                if is_valid:
                    flips_valid += flipped

                rec = compute_logit_diff_recovery(ld_clean, ld_source, ld_patched, min_delta=0.25)
                if rec is not None:
                    recoveries_all.append(rec)
                    if is_valid:
                        recoveries_valid.append(rec)
                logit_shift_vals.append(ld_patched - ld_clean)

                # Capture qualitative full-decoded counterfactuals on first 5 valid pairs (sequence_aligned)
                if patch_method == "sequence_aligned" and pair_idx < 5:
                    hyp_p, _, _ = _decode_from_cross_kv(
                        dec_sess,
                        cross_patched,
                        ca["src_mask"],
                        cfg,
                        pieces,
                        mode="<dialect>",
                        src_text=p["text_a"],
                        max_new_tokens=64,
                    )
                    if len(qualitative_examples) <= pair_idx:
                        clean_txt, _, _ = _decode_from_cross_kv(
                            dec_sess, ca["cross_kv"], ca["src_mask"], cfg, pieces, mode="<dialect>", src_text=p["text_a"], max_new_tokens=64
                        )
                        src_txt, _, _ = _decode_from_cross_kv(
                            dec_sess, cb["cross_kv"], cb["src_mask"], cfg, pieces, mode="<dialect>", src_text=p["text_b"], max_new_tokens=64
                        )
                        qualitative_examples.append(
                            {
                                "meaning_id": p["meaning_id"],
                                "region_a": ra,
                                "region_b": rb,
                                "text_a": p["text_a"],
                                "text_b": p["text_b"],
                                "clean_output": clean_txt,
                                "source_output": src_txt,
                                "patched_outputs": {},
                            }
                        )
                    qualitative_examples[pair_idx]["patched_outputs"][f"loop_{lnum}"] = hyp_p

            mean_rec_all = statistics.mean(recoveries_all) if recoveries_all else 0.0
            med_rec_all = _percentile(recoveries_all, 50.0) if recoveries_all else 0.0
            mean_rec_val = statistics.mean(recoveries_valid) if recoveries_valid else mean_rec_all
            per_loop_stats[f"loop_{lnum}"] = {
                "loop": lnum,
                "patched_tensor": h_name,
                "n_pairs": len(pairs),
                "n_valid_pairs": valid_pair_count,
                "causal_region_flip_rate_pct": round(100.0 * flips_all / max(len(pairs), 1), 2),
                "causal_region_flip_rate_valid_pairs_pct": (
                    round(100.0 * flips_valid / max(valid_pair_count, 1), 2) if valid_pair_count > 0 else None
                ),
                "causal_logit_mediation_mean": round(mean_rec_all, 4),
                "causal_logit_mediation_median": round(med_rec_all, 4),
                "causal_logit_mediation_valid_mean": round(mean_rec_val, 4),
                "mean_logit_diff_shift": round(statistics.mean(logit_shift_vals), 4) if logit_shift_vals else 0.0,
            }

        peak_med_key = max(per_loop_stats, key=lambda k: per_loop_stats[k]["causal_logit_mediation_mean"])
        peak_flip_key = max(per_loop_stats, key=lambda k: per_loop_stats[k]["causal_region_flip_rate_pct"])
        patching_by_method[patch_method] = {
            "peak_causal_mediation_loop": per_loop_stats[peak_med_key]["loop"],
            "peak_region_flip_loop": per_loop_stats[peak_flip_key]["loop"],
            "per_loop": per_loop_stats,
        }

    # Part 2B: Layerwise Dialect Representation Probing across embed + Loops 1..4 + enc_out
    labels = [u["region"] for u in utterances]
    group_ids = [u["meaning_id"] for u in utterances]

    layer_reps: dict[str, list[list[float]]] = {}
    if all(u["inp_embed"] is not None for u in utterances):
        layer_reps["loop_0_embed"] = [u["inp_embed"][0].mean(axis=0).astype(float).tolist() for u in utterances]
    for lnum in range(1, num_loops + 1):
        layer_reps[f"loop_{lnum}"] = [u["loop_h"][lnum][0].mean(axis=0).astype(float).tolist() for u in utterances]
    if all(u["enc_out"] is not None for u in utterances):
        layer_reps["final_enc_out"] = [u["enc_out"][0].mean(axis=0).astype(float).tolist() for u in utterances]

    probing_per_layer: dict[str, dict[str, Any]] = {}
    for lname, mat in layer_reps.items():
        fdr = compute_fisher_discriminant_ratio(mat, labels)
        sil = compute_silhouette_score(mat, labels, metric="cosine")
        probe = compute_grouped_ridge_probe_accuracy(mat, labels, group_ids, ridge_lambda=1.0)
        probing_per_layer[lname] = {
            "layer": lname,
            "n_utterances": len(utterances),
            "fisher_discriminant_ratio": fdr,
            "silhouette_cosine": sil,
            "linear_probe_accuracy_pct": probe["accuracy_pct"],
            "linear_probe_grouped_by_meaning": probe["grouped_by_meaning"],
            "linear_probe_folds": probe["n_folds"],
        }

    # Adjacent-loop Linear CKA trajectory across Loops 1..4
    loop_cka_steps = []
    for lnum in range(1, num_loops):
        cka_val = compute_linear_cka(layer_reps[f"loop_{lnum}"], layer_reps[f"loop_{lnum + 1}"])
        loop_cka_steps.append({"from_loop": lnum, "to_loop": lnum + 1, "linear_cka": cka_val})

    loop_only_keys = [f"loop_{l}" for l in range(1, num_loops + 1)]
    peak_fdr_key = max(loop_only_keys, key=lambda k: probing_per_layer[k]["fisher_discriminant_ratio"])
    peak_probe_key = max(loop_only_keys, key=lambda k: probing_per_layer[k]["linear_probe_accuracy_pct"])

    return {
        "status": "ok",
        "dataset_source": ds_source,
        "threads": threads,
        "regions": list(BANGLA_REGIONS),
        "region_token_ids": region_tok_ids,
        "n_parallel_groups": len(groups),
        "n_utterances_probed": len(utterances),
        "n_matched_pairs": len(pairs),
        "clean_region_accuracy_pct": round(100.0 * clean_correct_count / max(len(pairs), 1), 2),
        "valid_both_correct_pairs": valid_pair_count,
        "probe_encoder_graph": probe_meta,
        "suffix_encoder_graphs": suffix_reports,
        "causal_patching": patching_by_method["sequence_aligned"],
        "causal_patching_mean_pooled_ablation": patching_by_method["mean_pooled_shift"],
        "representation_probing": {
            "peak_fisher_loop": int(peak_fdr_key.replace("loop_", "")),
            "peak_linear_probe_loop": int(peak_probe_key.replace("loop_", "")),
            "per_layer": probing_per_layer,
            "adjacent_loop_cka": loop_cka_steps,
        },
        "qualitative_counterfactuals": qualitative_examples,
    }


# ---------------------------------------------------------------------------
# Live Experiment 3: Multi-Thread Production Systems Roofline (1T, 2T, 4T, 8T)
# ---------------------------------------------------------------------------


def run_experiment_roofline(
    models_dir: Path,
    threads: list[int],
    repeats: int,
    *,
    warmup: int = 3,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Benchmark P50/P95/P99 latency, QPS, Amdahl scaling, and RSS across all 5 shipped ONNX engines."""
    import numpy as np
    from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX

    engines_out: dict[str, Any] = {}

    # 1 & 2. Voice v2 Lite and Voice v2 Pro
    for eid, fname in (
        ("voice_v2_lite", "shobdo-voice-v2-lite-int8.onnx"),
        ("voice_v2_pro", "shobdo-voice-v2-pro-int8.onnx"),
    ):
        vpath = models_dir / fname
        if not vpath.is_file():
            engines_out[eid] = {"status": "missing_model", "file": fname}
            continue
        lats_by_t: dict[int, list[float]] = {}
        rss_by_t: dict[int, float] = {}
        extra_by_t: dict[int, dict[str, Any]] = {}
        for t in threads:
            eng = VoiceONNX(vpath, threads=t)
            for w in range(warmup):
                eng.speak(VOICE_ROOFLINE_PROBES[w % len(VOICE_ROOFLINE_PROBES)], voice="in_female")
            lats: list[float] = []
            audio_s = 0.0
            wall_s = 0.0
            for r in range(repeats):
                txt = VOICE_ROOFLINE_PROBES[r % len(VOICE_ROOFLINE_PROBES)]
                t0 = time.perf_counter()
                pcm, sr = eng.speak(txt, voice="in_female")
                dt = time.perf_counter() - t0
                lats.append(dt * 1000.0)
                wall_s += dt
                audio_s += len(pcm) / float(sr)
            cur_rss, peak_rss = _get_process_rss_mb()
            lats_by_t[t] = lats
            rss_by_t[t] = cur_rss
            extra_by_t[t] = {
                "peak_rss_mb": peak_rss,
                "rtf": round(wall_s / max(audio_s, 1e-9), 4),
                "realtime_factor_x": round(audio_s / max(wall_s, 1e-9), 2),
            }
        engines_out[eid] = {
            "status": "ok",
            "file": fname,
            **summarize_roofline_measurements(lats_by_t, rss_by_t, extra_by_t),
        }

    # 3. Sense v2 10-mode split encoder + decoder
    sense_ready = (
        (models_dir / "shobdo-sense-meta.json").is_file()
        and (models_dir / "shobdo-sense-encoder-int8.onnx").is_file()
        and (models_dir / "shobdo-sense-decoder-int8.onnx").is_file()
    )
    if sense_ready:
        sense_bench_probes = [(m, BUILTIN_SENSE_MODE_PROBES[m][0][0]) for m in SENSE_10_MODES]
        lats_by_t = {}
        rss_by_t = {}
        extra_by_t = {}
        for t in threads:
            eng = SenseONNX(models_dir, threads=t)
            for w in range(warmup):
                m, txt = sense_bench_probes[w % len(sense_bench_probes)]
                eng.run(txt, mode=m, max_new_tokens=48)
            lats = []
            tot_chars = 0
            for r in range(repeats):
                m, txt = sense_bench_probes[r % len(sense_bench_probes)]
                t0 = time.perf_counter()
                out_s = eng.run(txt, mode=m, max_new_tokens=48)
                lats.append((time.perf_counter() - t0) * 1000.0)
                tot_chars += max(len(out_s), 1)
            cur_rss, peak_rss = _get_process_rss_mb()
            lats_by_t[t] = lats
            rss_by_t[t] = cur_rss
            extra_by_t[t] = {
                "peak_rss_mb": peak_rss,
                "mean_chars_out": round(tot_chars / max(repeats, 1), 1),
            }
        engines_out["sense_v2_10mode"] = {
            "status": "ok",
            "file": "shobdo-sense-encoder-int8.onnx+shobdo-sense-decoder-int8.onnx",
            **summarize_roofline_measurements(lats_by_t, rss_by_t, extra_by_t),
        }
    else:
        engines_out["sense_v2_10mode"] = {"status": "missing_model"}

    # 4. Ear v1.4 FC22 streaming 320 ms chunk benchmark
    ear_path = models_dir / "shobdo-ear-fc22-int8.onnx"
    if ear_path.is_file():
        rng_np = np.random.default_rng(seed)
        lats_by_t = {}
        rss_by_t = {}
        extra_by_t = {}
        for t in threads:
            eng = EarONNX(ear_path, threads=t)
            chunk_frames = int(eng.meta.get("chunk_mel_frames", 32))
            chunk_mel = (rng_np.standard_normal((1, chunk_frames, 80)) * 0.5).astype(np.float32)
            caches = eng.reset_caches()
            out_index = {name: idx for idx, name in enumerate(getattr(eng, "_output_names", ()))}
            for _ in range(warmup):
                outs = eng.session.run(None, {"mel": chunk_mel, **caches})
                caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(eng._cache_names)}
            lats = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                outs = eng.session.run(None, {"mel": chunk_mel, **caches})
                lats.append((time.perf_counter() - t0) * 1000.0)
                caches = {k: outs[out_index.get(f"next_{k}", i + 1)] for i, k in enumerate(eng._cache_names)}
            cur_rss, peak_rss = _get_process_rss_mb()
            mean_ms = statistics.mean(lats)
            lats_by_t[t] = lats
            rss_by_t[t] = cur_rss
            extra_by_t[t] = {
                "peak_rss_mb": peak_rss,
                "streaming_rtf": round(mean_ms / 320.0, 5),
                "realtime_factor_x": round(320.0 / max(mean_ms, 1e-6), 2),
            }
        engines_out["ear_v14_320ms"] = {
            "status": "ok",
            "file": ear_path.name,
            **summarize_roofline_measurements(lats_by_t, rss_by_t, extra_by_t),
        }
    else:
        engines_out["ear_v14_320ms"] = {"status": "missing_model"}

    # 5. Read v2.1 full page (1x DBNet 512x512 + 10x SVTR 48x320 lines)
    det_path = models_dir / "shobdo-read-det-int8.onnx"
    rec_path = models_dir / "shobdo-read-rec-int8.onnx"
    if det_path.is_file() and rec_path.is_file():
        det_in = np.zeros((1, 3, 512, 512), dtype=np.float32)
        det_in[:, :, 120:160, 40:460] = 0.85
        rec_in = np.zeros((1, 3, 48, 320), dtype=np.float32)
        rec_in[:, :, 12:36, 16:304] = 0.75
        lats_by_t = {}
        rss_by_t = {}
        extra_by_t = {}
        for t in threads:
            eng = ReadONNX(models_dir, threads=t)
            for _ in range(warmup):
                eng.det.run(None, {"image": det_in})
                eng.rec.run(None, {"line_img": rec_in})
            lats = []
            det_lats: list[float] = []
            rec_lats: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                eng.det.run(None, {"image": det_in})
                dt_det = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                for _line in range(10):
                    eng.rec.run(None, {"line_img": rec_in})
                dt_rec10 = (time.perf_counter() - t1) * 1000.0
                det_lats.append(dt_det)
                rec_lats.append(dt_rec10)
                lats.append(dt_det + dt_rec10)
            cur_rss, peak_rss = _get_process_rss_mb()
            lats_by_t[t] = lats
            rss_by_t[t] = cur_rss
            extra_by_t[t] = {
                "peak_rss_mb": peak_rss,
                "mean_det_512_ms": round(statistics.mean(det_lats), 3),
                "mean_rec_10lines_ms": round(statistics.mean(rec_lats), 3),
            }
        engines_out["read_v21_page"] = {
            "status": "ok",
            "file": f"{det_path.name}+{rec_path.name}",
            **summarize_roofline_measurements(lats_by_t, rss_by_t, extra_by_t),
        }
    else:
        engines_out["read_v21_page"] = {"status": "missing_model"}

    return {
        "status": "ok",
        "threads_requested": threads,
        "warmup": warmup,
        "repeats": repeats,
        "engines": engines_out,
    }


# ---------------------------------------------------------------------------
# Experiment 4: Layerwise PTQ Sensitivity, Weight SQNR & Module Anatomy
# ---------------------------------------------------------------------------


def _decode_tensor_py_sampled(
    raw_bytes: bytes,
    rec: dict[str, Any],
    *,
    max_samples: int = 32768,
) -> tuple[list[float], list[int]] | None:
    """Decode ONNX tensor payload in pure Python, preserving per-channel alignment when row-subsampling."""
    dt = rec["data_type"]
    numel = rec["numel"]
    dims = list(rec["dims"])
    if numel == 0:
        return None
    raw_slice = rec.get("raw_slice")
    vals: list[float] | None = None
    if raw_slice is not None:
        seg = memoryview(raw_bytes)[raw_slice[0] : raw_slice[1]]
        if dt == 1:
            a = std_array("f")
            a.frombytes(seg)
            vals = [float(x) for x in a]
        elif dt == 2:
            vals = [float(b) for b in seg]
        elif dt == 3:
            a = std_array("b")
            a.frombytes(seg)
            vals = [float(x) for x in a]
        elif dt == 11:
            a = std_array("d")
            a.frombytes(seg)
            vals = [float(x) for x in a]
    elif rec.get("float_vals"):
        vals = [float(x) for x in rec["float_vals"]]
    elif rec.get("int32_vals"):
        vals = [float(v - 256 if (dt == 3 and v >= 128) else v) for v in rec["int32_vals"]]
    elif rec.get("double_vals"):
        vals = [float(x) for x in rec["double_vals"]]

    if vals is None:
        return None
    if len(vals) > max_samples:
        # Preserve exact column/channel alignment on 2D+ matrices by strided row sampling
        if len(dims) == 2 and dims[0] > 2 and dims[1] > 0:
            rows, cols = dims[0], dims[1]
            keep_rows = max(2, min(rows, max_samples // cols))
            step = (rows - 1) / float(keep_rows - 1)
            sampled: list[float] = []
            for i in range(keep_rows):
                r = int(round(i * step))
                sampled.extend(vals[r * cols : (r + 1) * cols])
            return sampled, [keep_rows, cols]
        step = len(vals) / float(max_samples)
        return [vals[int(i * step)] for i in range(max_samples)], [max_samples]
    return vals, dims


def _decode_tensor_np(np: Any, raw_bytes: bytes, rec: dict[str, Any]) -> Any | None:
    dt = rec["data_type"]
    dims = rec["dims"]
    if rec["numel"] == 0:
        return None
    dt_map = {1: np.float32, 2: np.uint8, 3: np.int8, 10: np.float16, 11: np.float64}
    raw_slice = rec.get("raw_slice")
    if raw_slice is not None and dt in dt_map:
        arr = np.frombuffer(memoryview(raw_bytes)[raw_slice[0] : raw_slice[1]], dtype=dt_map[dt])
        return arr.reshape(dims) if dims else arr.reshape(())
    if rec.get("float_vals"):
        arr = np.asarray(rec["float_vals"], dtype=np.float32)
        return arr.reshape(dims) if dims else arr.reshape(())
    if rec.get("int32_vals"):
        vals = [v - 256 if (dt == 3 and v >= 128) else v for v in rec["int32_vals"]]
        arr = np.asarray(vals, dtype=np.float32)
        return arr.reshape(dims) if dims else arr.reshape(())
    if rec.get("double_vals"):
        arr = np.asarray(rec["double_vals"], dtype=np.float64)
        return arr.reshape(dims) if dims else arr.reshape(())
    return None


def analyze_shard_ptq_anatomy(onnx_path: Path, *, family: str = "", label: str = "") -> dict[str, Any]:
    """Analyze a single ONNX shard with pure-Python protobuf parser + module-level PTQ SQNR & sensitivity."""
    from shobdo_interp.onnx_graph_analyzer import analyze_onnx_shard

    base_audit = analyze_onnx_shard(onnx_path, family=family, label=label)
    topo = parse_onnx_graph_topology_py(onnx_path, extract_raw=True)
    raw_bytes: bytes = topo["_raw_bytes"]

    # Map initializer name -> consuming nodes (op_type, node_name)
    consumers: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for n in topo["nodes"]:
        for inp in n["inputs"]:
            consumers[inp].append((n["op"], n["name"]))

    inits_by_name = {t["name"]: t for t in topo["initializers"]}

    np_mod: Any | None = None
    try:
        import numpy as np_mod  # type: ignore[no-redef]
    except ImportError:
        np_mod = None

    mod_acc: dict[str, dict[str, Any]] = {
        m: {
            "tensor_count": 0,
            "total_params": 0,
            "int8_params": 0,
            "fp32_params": 0,
            "sqnr_weighted_sum": 0.0,
            "sqnr_weight_total": 0,
            "dyn_vals": [],
            "kurt_vals": [],
            "outlier_vals": [],
        }
        for m in PTQ_MODULES
    }

    tensor_reports: list[dict[str, Any]] = []
    for t in topo["initializers"]:
        name = t["name"]
        dt = t["data_type"]
        if dt not in (1, 2, 3, 10, 11) or name.endswith(("_scale", "_zero_point")):
            continue
        numel = int(t["numel"])
        if numel <= 0:
            continue
        mod = classify_tensor_module(name, consumers.get(name, []), model_family=family)
        bucket = mod_acc[mod]
        bucket["tensor_count"] += 1
        bucket["total_params"] += numel
        is_int8 = dt in (2, 3)
        if is_int8:
            bucket["int8_params"] += numel
        else:
            bucket["fp32_params"] += numel

        # Profile SQNR + distribution on tensors with >= 16 elements
        if numel >= 16:
            base = name[: -len("_quantized")] if name.endswith("_quantized") else name
            sc_rec = inits_by_name.get(f"{base}_scale") if is_int8 else None
            zp_rec = inits_by_name.get(f"{base}_zero_point") if is_int8 else None
            stats: dict[str, float] | None = None
            if np_mod is not None:
                arr = _decode_tensor_np(np_mod, raw_bytes, t)
                if arr is not None:
                    sc_arr = _decode_tensor_np(np_mod, raw_bytes, sc_rec) if sc_rec is not None else None
                    zp_arr = _decode_tensor_np(np_mod, raw_bytes, zp_rec) if zp_rec is not None else None
                    stats = _compute_sqnr_and_stats_np(
                        np_mod, arr, is_quantized=is_int8, scale=sc_arr, zp=zp_arr
                    )
            else:
                dec_py = _decode_tensor_py_sampled(raw_bytes, t, max_samples=16384)
                if dec_py is not None:
                    vals_py, eff_dims = dec_py
                    if is_int8 and sc_rec is not None:
                        sc_dec = _decode_tensor_py_sampled(raw_bytes, sc_rec, max_samples=16384)
                        sc_vals = sc_dec[0] if sc_dec is not None else [1.0]
                        zp_dec = (
                            _decode_tensor_py_sampled(raw_bytes, zp_rec, max_samples=16384)
                            if zp_rec is not None
                            else None
                        )
                        zp_vals = zp_dec[0] if zp_dec is not None else [0.0]
                        stats = compute_int8_quantized_sqnr_db(vals_py, eff_dims, sc_vals, zp_vals)
                    else:
                        stats = compute_fp32_simulated_ptq_sqnr_db(vals_py, eff_dims)

            if stats is not None:
                bucket["sqnr_weighted_sum"] += stats["sqnr_db"] * numel
                bucket["sqnr_weight_total"] += numel
                bucket["dyn_vals"].append(stats["dynamic_range_db"])
                bucket["kurt_vals"].append(stats["excess_kurtosis"])
                bucket["outlier_vals"].append(stats["outlier_ratio"])
                tensor_reports.append(
                    {
                        "name": name,
                        "module": mod,
                        "dtype": t["dtype"],
                        "numel": numel,
                        "weight_sqnr_db": stats["sqnr_db"],
                        "dynamic_range_db": stats["dynamic_range_db"],
                        "excess_kurtosis": stats["excess_kurtosis"],
                    }
                )

    raw_modules: dict[str, dict[str, Any]] = {}
    for mod, acc in mod_acc.items():
        tot_p = acc["total_params"]
        int8_p = acc["int8_params"]
        fp32_p = acc["fp32_params"]
        sqnr = (acc["sqnr_weighted_sum"] / acc["sqnr_weight_total"]) if acc["sqnr_weight_total"] > 0 else 48.16
        dyn = max(acc["dyn_vals"]) if acc["dyn_vals"] else 0.0
        kurt = max(acc["kurt_vals"]) if acc["kurt_vals"] else 0.0
        out_r = max(acc["outlier_vals"]) if acc["outlier_vals"] else 1.0
        raw_modules[mod] = {
            "tensor_count": acc["tensor_count"],
            "total_params": tot_p,
            "int8_params": int8_p,
            "fp32_params": fp32_p,
            "int8_param_share_pct": round(100.0 * int8_p / max(tot_p, 1), 2) if tot_p > 0 else 0.0,
            "fp32_param_share_pct": round(100.0 * fp32_p / max(tot_p, 1), 2) if tot_p > 0 else 0.0,
            "weight_sqnr_db": round(sqnr, 2),
            "dynamic_range_db": round(dyn, 2),
            "excess_kurtosis": round(kurt, 4),
            "max_outlier_ratio": round(out_r, 4),
        }

    ranked_modules = rank_module_ptq_sensitivity(raw_modules)
    tensor_reports.sort(key=lambda r: (r["weight_sqnr_db"], -r["dynamic_range_db"]))
    return {
        "status": "ok",
        "file": base_audit["file"],
        "family": family,
        "label": label,
        "file_mb": base_audit["file_mb"],
        "under_30mb_cap": base_audit["under_30mb_cap"],
        "total_nodes": base_audit["total_nodes"],
        "total_params": base_audit["float_and_quant_params"],
        "int8_param_share_pct": base_audit["quant_param_coverage_pct"],
        "fp32_param_share_pct": round(100.0 - base_audit["quant_param_coverage_pct"], 2),
        "compression_ratio_x": base_audit["compression_ratio_x"],
        "forbidden_ops": base_audit["forbidden_ops"],
        "modules": ranked_modules,
        "most_sensitive_tensors": tensor_reports[:5],
    }


def run_experiment_ptq(models_dir: Path) -> dict[str, Any]:
    """Run layerwise PTQ sensitivity, SQNR (dB), and module anatomy across all 7 shipped ONNX shards."""
    shards_out: dict[str, Any] = {}
    missing: list[str] = []

    suite_mod_acc: dict[str, dict[str, Any]] = {
        m: {
            "tensor_count": 0,
            "total_params": 0,
            "int8_params": 0,
            "fp32_params": 0,
            "sqnr_weighted_sum": 0.0,
            "sqnr_weight_total": 0,
            "dyn_vals": [],
            "kurt_vals": [],
        }
        for m in PTQ_MODULES
    }

    for spec in SHIPPED_SHARDS:
        sid = spec["id"]
        path = models_dir / spec["filename"]
        if not path.is_file():
            missing.append(spec["filename"])
            shards_out[sid] = {"status": "missing_model", "file": spec["filename"], "family": spec["family"]}
            continue
        rep = analyze_shard_ptq_anatomy(path, family=spec["family"], label=spec["label"])
        rep["quant_strategy"] = spec["quant_strategy"]
        shards_out[sid] = rep

        for mod, minfo in rep["modules"].items():
            acc = suite_mod_acc[mod]
            tp = int(minfo["total_params"])
            acc["tensor_count"] += int(minfo["tensor_count"])
            acc["total_params"] += tp
            acc["int8_params"] += int(minfo["int8_params"])
            acc["fp32_params"] += int(minfo["fp32_params"])
            if tp > 0:
                acc["sqnr_weighted_sum"] += float(minfo["weight_sqnr_db"]) * tp
                acc["sqnr_weight_total"] += tp
                acc["dyn_vals"].append(float(minfo["dynamic_range_db"]))
                acc["kurt_vals"].append(float(minfo["excess_kurtosis"]))

    suite_raw: dict[str, dict[str, Any]] = {}
    for mod, acc in suite_mod_acc.items():
        tp = acc["total_params"]
        sqnr = (acc["sqnr_weighted_sum"] / acc["sqnr_weight_total"]) if acc["sqnr_weight_total"] > 0 else 48.16
        suite_raw[mod] = {
            "tensor_count": acc["tensor_count"],
            "total_params": tp,
            "int8_params": acc["int8_params"],
            "fp32_params": acc["fp32_params"],
            "int8_param_share_pct": round(100.0 * acc["int8_params"] / max(tp, 1), 2) if tp > 0 else 0.0,
            "fp32_param_share_pct": round(100.0 * acc["fp32_params"] / max(tp, 1), 2) if tp > 0 else 0.0,
            "weight_sqnr_db": round(sqnr, 2),
            "dynamic_range_db": round(max(acc["dyn_vals"]) if acc["dyn_vals"] else 0.0, 2),
            "excess_kurtosis": round(max(acc["kurt_vals"]) if acc["kurt_vals"] else 0.0, 4),
        }

    suite_ranked = rank_module_ptq_sensitivity(suite_raw)
    return {
        "status": "ok" if len(missing) < len(SHIPPED_SHARDS) else "missing_models",
        "shards_audited": len(SHIPPED_SHARDS) - len(missing),
        "shards_expected": len(SHIPPED_SHARDS),
        "missing_files": missing,
        "suite_module_anatomy": suite_ranked,
        "shards": shards_out,
    }


# ---------------------------------------------------------------------------
# Zero-Dependency Dry-Run Payload Builder (validates complete schema!)
# ---------------------------------------------------------------------------


def build_dry_run_payload(
    models_dir: Path,
    experiments: list[str],
    threads: list[int],
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    """Zero-dependency deterministic dry-run validating every analytical primitive and the full JSON schema."""
    rng = random.Random(seed)

    # Pure-Python loop discovery on real shipped Sense encoder if present on disk (<100ms, zero heavy deps)
    enc_path = models_dir / "shobdo-sense-encoder-int8.onnx"
    if enc_path.is_file():
        loop_discovery = discover_sense_encoder_loops(enc_path, expected_loops=4)
    else:
        loop_discovery = {
            "encoder_file": "shobdo-sense-encoder-int8.onnx",
            "total_nodes": 4770,
            "total_initializers": 165,
            "discovery_method": "dry_run_synthetic_schema",
            "num_loops": 4,
            "loop_tensors": [
                "/encoder/blocks.5/Mul_13_output_0",
                "/encoder/blocks.5_1/Mul_13_output_0",
                "/encoder/blocks.5_2/Mul_13_output_0",
                "/encoder/blocks.5_3/Mul_13_output_0",
            ],
            "loop_tensor_map": {
                "loop_1": "/encoder/blocks.5/Mul_13_output_0",
                "loop_2": "/encoder/blocks.5_1/Mul_13_output_0",
                "loop_3": "/encoder/blocks.5_2/Mul_13_output_0",
                "loop_4": "/encoder/blocks.5_3/Mul_13_output_0",
            },
            "inp_embed_tensor": "/encoder/Mul_output_0",
            "half_inp_tensor": "/encoder/Mul_2_output_0",
            "mask_unsqueeze_tensor": "/encoder/Unsqueeze_output_0",
            "enc_out_tensor": "/encoder/Mul_5_output_0",
            "final_norm_start_node_idx": 4553,
            "graph_inputs": ["src_ids", "src_feats", "src_mask"],
            "cross_kv_outputs": [f"cross_{kv}_{i}" for i in range(8) for kv in ("k", "v")],
            "aux_heads": {
                "loop2_region_logits_present": False,
                "loop2_region_logits_tensor": None,
                "halt_logits_present": False,
                "halt_logits_tensor": None,
                "decoder_step0_region_tokens_available": True,
            },
            "early_exit_plan": {
                f"loop_{l}": {
                    "loop": l,
                    "tensor_name": f"/encoder/blocks.5{'' if l == 1 else f'_{l - 1}'}/Mul_13_output_0",
                    "relative_encoder_flops": round(l / 4.0, 4),
                    "actual_matmul_ratio": round((17 + 24 * l) / 113.0, 4),
                }
                for l in range(1, 5)
            },
            "suffix_patching_plan": {
                f"from_loop_{l}": {"patch_loop": l, "boundary_inputs": ["src_mask"]}
                for l in range(1, 5)
            },
        }

    exp_out: dict[str, Any] = {}

    # 1. ACT dry-run exercising compute_act_pareto_summary & edit_distance/CER across all 10 modes
    if "act" in experiments:
        # Synthetic profiles reflecting local modes converging at Loop 1-2 vs compositional modes needing Loop 3-4
        mode_curves: dict[str, tuple[float, float, float, float]] = {
            "<punct>": (2.1, 1.3, 1.2, 1.2),
            "<norm>": (6.4, 2.2, 1.9, 1.8),
            "<g2p>": (1.8, 0.9, 0.8, 0.8),
            "<roman>": (4.5, 2.1, 1.7, 1.6),
            "<fix>": (7.2, 3.1, 2.3, 2.1),
            "<bn>": (12.4, 5.8, 3.4, 2.9),
            "<mix>": (16.2, 8.9, 4.9, 3.6),
            "<dialect>": (34.5, 22.8, 19.6, 18.2),
            "<register>": (14.8, 7.6, 4.4, 3.3),
            "<en>": (28.1, 17.5, 12.1, 9.8),
        }
        per_mode_syn: dict[str, dict[str, dict[str, Any]]] = {}
        for mode in SENSE_10_MODES:
            cers = mode_curves[mode]
            per_mode_syn[mode] = {}
            for lnum in range(1, 5):
                c = cers[lnum - 1]
                c4 = cers[3]
                enc_ms = round(5.5 * lnum + 1.2, 3)
                agree = round(max(15.0, min(100.0, 100.0 - (c - c4) * 5.0)), 2)
                exact = round(max(0.0, 100.0 - c * 2.5), 2)
                per_mode_syn[mode][f"loop_{lnum}"] = {
                    "loop": lnum,
                    "n_probes": len(BUILTIN_SENSE_MODE_PROBES[mode]),
                    "cer_pct": c,
                    "exact_pct": exact,
                    "agreement_with_loop4_pct": agree,
                    "cer_vs_loop4_pct": round(max(0.0, c - c4), 2),
                    "encoder_ms": enc_ms,
                    "encoder_p50_ms": enc_ms,
                    "total_ms": round(enc_ms + 42.0, 3),
                    "relative_encoder_flops": round(lnum / 4.0, 4),
                    "actual_matmul_ratio": loop_discovery["early_exit_plan"][f"loop_{lnum}"]["actual_matmul_ratio"],
                    "encoder_speedup_vs_loop4": round((5.5 * 4 + 1.2) / enc_ms, 3),
                }
        exp_out["act"] = {
            "status": "dry_run_synthetic",
            "dataset_source": "builtin_curated_synthetic",
            "threads": 1,
            "loop_boundary_tensors": loop_discovery["loop_tensor_map"],
            "aux_heads": loop_discovery["aux_heads"],
            "per_mode": per_mode_syn,
            "pareto_summary": compute_act_pareto_summary(per_mode_syn, cer_tolerance_pp=1.0),
        }

    # 2. Causal Patching & Layerwise Probing dry-run exercising real geometric & probe solvers
    if "patching" in experiments:
        pairs = build_matched_dialect_pairs(list(BUILTIN_DIALECT_PARALLEL_GROUPS), max_pairs_per_direction=2, seed=seed)
        # Verify sequence alignment primitive on unequal lengths
        _ = align_and_patch_sequence_py([[0.1] * 8 for _ in range(5)], [[0.4] * 8 for _ in range(7)], mode="sequence_aligned")
        _ = align_and_patch_sequence_py([[0.1] * 8 for _ in range(5)], [[0.4] * 8 for _ in range(7)], mode="mean_pooled_shift")

        # Synthetic 5-region embeddings peaking in dialect separability at Loop 2, partially dissolving by Loop 4
        dim = 12
        region_centers = {
            reg: [1.8 if (j % len(BANGLA_REGIONS)) == r_idx else -0.2 for j in range(dim)]
            for r_idx, reg in enumerate(BANGLA_REGIONS)
        }
        loop_signal_strength = {1: 0.75, 2: 1.65, 3: 1.15, 4: 0.85}
        syn_labels: list[str] = []
        syn_groups: list[str] = []
        for grp in BUILTIN_DIALECT_PARALLEL_GROUPS:
            for reg in BANGLA_REGIONS:
                syn_labels.append(reg)
                syn_groups.append(grp["meaning_id"])

        syn_reps: dict[str, list[list[float]]] = {}
        probing_layers: dict[str, dict[str, Any]] = {}
        for lnum in range(1, 5):
            gain = loop_signal_strength[lnum]
            mat = [
                [gain * region_centers[reg][j] + rng.gauss(0.0, 0.55) for j in range(dim)]
                for reg in syn_labels
            ]
            syn_reps[f"loop_{lnum}"] = mat
            probe_res = compute_grouped_ridge_probe_accuracy(mat, syn_labels, syn_groups, ridge_lambda=1.0)
            probing_layers[f"loop_{lnum}"] = {
                "layer": f"loop_{lnum}",
                "n_utterances": len(syn_labels),
                "fisher_discriminant_ratio": compute_fisher_discriminant_ratio(mat, syn_labels),
                "silhouette_cosine": compute_silhouette_score(mat, syn_labels, metric="cosine"),
                "linear_probe_accuracy_pct": probe_res["accuracy_pct"],
                "linear_probe_grouped_by_meaning": probe_res["grouped_by_meaning"],
                "linear_probe_folds": probe_res["n_folds"],
            }

        cka_steps = [
            {
                "from_loop": lnum,
                "to_loop": lnum + 1,
                "linear_cka": compute_linear_cka(syn_reps[f"loop_{lnum}"], syn_reps[f"loop_{lnum + 1}"]),
            }
            for lnum in range(1, 4)
        ]

        # Synthetic patching mediation curve verified via compute_logit_diff_recovery
        syn_patching_loops: dict[str, dict[str, Any]] = {}
        med_targets = {1: 0.42, 2: 0.84, 3: 0.71, 4: 0.62}
        flip_targets = {1: 45.0, 2: 87.5, 3: 75.0, 4: 65.0}
        for lnum in range(1, 5):
            rec_v = compute_logit_diff_recovery(-4.0, 4.0, -4.0 + 8.0 * med_targets[lnum])
            syn_patching_loops[f"loop_{lnum}"] = {
                "loop": lnum,
                "patched_tensor": loop_discovery["loop_tensors"][lnum - 1],
                "n_pairs": len(pairs),
                "n_valid_pairs": len(pairs),
                "causal_region_flip_rate_pct": flip_targets[lnum],
                "causal_region_flip_rate_valid_pairs_pct": flip_targets[lnum],
                "causal_logit_mediation_mean": rec_v if rec_v is not None else 0.0,
                "causal_logit_mediation_median": rec_v if rec_v is not None else 0.0,
                "causal_logit_mediation_valid_mean": rec_v if rec_v is not None else 0.0,
                "mean_logit_diff_shift": round(8.0 * med_targets[lnum], 4),
            }

        peak_fdr = max((f"loop_{l}" for l in range(1, 5)), key=lambda k: probing_layers[k]["fisher_discriminant_ratio"])
        peak_prb = max((f"loop_{l}" for l in range(1, 5)), key=lambda k: probing_layers[k]["linear_probe_accuracy_pct"])
        exp_out["patching"] = {
            "status": "dry_run_synthetic",
            "dataset_source": "builtin_curated_synthetic",
            "threads": 1,
            "regions": list(BANGLA_REGIONS),
            "region_token_ids": {"Barishal": 3, "Chittagong": 4, "Mymensingh": 5, "Noakhali": 6, "Sylhet": 7},
            "n_parallel_groups": len(BUILTIN_DIALECT_PARALLEL_GROUPS),
            "n_utterances_probed": len(syn_labels),
            "n_matched_pairs": len(pairs),
            "clean_region_accuracy_pct": 100.0,
            "valid_both_correct_pairs": len(pairs),
            "causal_patching": {
                "peak_causal_mediation_loop": 2,
                "peak_region_flip_loop": 2,
                "per_loop": syn_patching_loops,
            },
            "representation_probing": {
                "peak_fisher_loop": int(peak_fdr.replace("loop_", "")),
                "peak_linear_probe_loop": int(peak_prb.replace("loop_", "")),
                "per_layer": probing_layers,
                "adjacent_loop_cka": cka_steps,
            },
        }

    # 3. Roofline dry-run exercising summarize_roofline_measurements across all 5 engines and all threads
    if "roofline" in experiments:
        # Base 1T latency & Amdahl parallel fraction per engine
        engine_specs: dict[str, tuple[float, float, float]] = {
            "voice_v2_lite": (95.0, 0.72, 118.0),
            "voice_v2_pro": (132.0, 0.76, 126.0),
            "sense_v2_10mode": (148.0, 0.84, 185.0),
            "ear_v14_320ms": (8.6, 0.15, 108.0),
            "read_v21_page": (175.0, 0.80, 142.0),
        }
        syn_engines: dict[str, Any] = {}
        n_rep = max(5, min(repeats, 25))
        for eid in ROOFLINE_ENGINES:
            t1_ms, p_par, base_rss = engine_specs[eid]
            lats_by_t: dict[int, list[float]] = {}
            rss_by_t: dict[int, float] = {}
            for t in threads:
                # Realistic Amdahl + tiny thread-contention overhead at 8T
                contention = 1.0 + (0.04 * max(0, t - 2) if t1_ms < 20.0 else 0.015 * max(0, t - 4))
                mean_t = t1_ms * ((1.0 - p_par) + p_par / float(t)) * contention
                lats_by_t[t] = [max(0.5, mean_t * (1.0 + rng.gauss(0.0, 0.045))) for _ in range(n_rep)]
                rss_by_t[t] = round(base_rss + 2.5 * t, 2)
            syn_engines[eid] = {
                "status": "dry_run_synthetic",
                **summarize_roofline_measurements(lats_by_t, rss_by_t),
            }
        exp_out["roofline"] = {
            "status": "dry_run_synthetic",
            "threads_requested": threads,
            "warmup": 3,
            "repeats": repeats,
            "engines": syn_engines,
        }

    # 4. PTQ dry-run exercising pure-Python SQNR + sensitivity ranking + real protobuf shard metadata when on disk
    if "ptq" in experiments:
        # Synthetic weights contrasting heavy-tailed DSP vocoder vs well-behaved attention/ffn/conv
        dsp_w = [rng.gauss(0.0, 0.03) for _ in range(256)]
        dsp_w[0], dsp_w[17] = 16.0, -14.5
        ffn_q = [float(rng.randint(20, 235)) for _ in range(256)]
        attn_q = [float(rng.randint(35, 220)) for _ in range(256)]
        conv_w = [rng.uniform(-0.25, 0.25) for _ in range(256)]
        emb_w = [rng.gauss(0.0, 0.12) for _ in range(256)]
        head_w = [rng.gauss(0.0, 0.18) for _ in range(256)]
        norm_w = [1.0 + rng.gauss(0.0, 0.04) for _ in range(64)]

        dsp_s = compute_fp32_simulated_ptq_sqnr_db(dsp_w, [16, 16])
        conv_s = compute_fp32_simulated_ptq_sqnr_db(conv_w, [16, 16])
        emb_s = compute_fp32_simulated_ptq_sqnr_db(emb_w, [16, 16])
        head_s = compute_fp32_simulated_ptq_sqnr_db(head_w, [16, 16])
        norm_s = compute_fp32_simulated_ptq_sqnr_db(norm_w, [64])
        attn_s = compute_int8_quantized_sqnr_db(attn_q, [16, 16], [0.008] * 16, [128.0] * 16)
        ffn_s = compute_int8_quantized_sqnr_db(ffn_q, [16, 16], [0.009] * 16, [128.0] * 16)

        suite_raw = {
            "dsp_vocoder": {
                "tensor_count": 6,
                "total_params": 26246,
                "int8_params": 0,
                "fp32_params": 26246,
                "int8_param_share_pct": 0.0,
                "fp32_param_share_pct": 100.0,
                "weight_sqnr_db": dsp_s["sqnr_db"],
                "dynamic_range_db": dsp_s["dynamic_range_db"],
                "excess_kurtosis": dsp_s["excess_kurtosis"],
            },
            "attention": {
                "tensor_count": 84,
                "total_params": 18200000,
                "int8_params": 18100000,
                "fp32_params": 100000,
                "int8_param_share_pct": 99.45,
                "fp32_param_share_pct": 0.55,
                "weight_sqnr_db": attn_s["sqnr_db"],
                "dynamic_range_db": attn_s["dynamic_range_db"],
                "excess_kurtosis": attn_s["excess_kurtosis"],
            },
            "ffn": {
                "tensor_count": 112,
                "total_params": 31500000,
                "int8_params": 31200000,
                "fp32_params": 300000,
                "int8_param_share_pct": 99.05,
                "fp32_param_share_pct": 0.95,
                "weight_sqnr_db": ffn_s["sqnr_db"],
                "dynamic_range_db": ffn_s["dynamic_range_db"],
                "excess_kurtosis": ffn_s["excess_kurtosis"],
            },
            "conv": {
                "tensor_count": 68,
                "total_params": 1950000,
                "int8_params": 0,
                "fp32_params": 1950000,
                "int8_param_share_pct": 0.0,
                "fp32_param_share_pct": 100.0,
                "weight_sqnr_db": conv_s["sqnr_db"],
                "dynamic_range_db": conv_s["dynamic_range_db"],
                "excess_kurtosis": conv_s["excess_kurtosis"],
            },
            "embedding": {
                "tensor_count": 8,
                "total_params": 120000,
                "int8_params": 0,
                "fp32_params": 120000,
                "int8_param_share_pct": 0.0,
                "fp32_param_share_pct": 100.0,
                "weight_sqnr_db": emb_s["sqnr_db"],
                "dynamic_range_db": emb_s["dynamic_range_db"],
                "excess_kurtosis": emb_s["excess_kurtosis"],
            },
            "output_head": {
                "tensor_count": 10,
                "total_params": 4550000,
                "int8_params": 4240000,
                "fp32_params": 310000,
                "int8_param_share_pct": 93.19,
                "fp32_param_share_pct": 6.81,
                "weight_sqnr_db": head_s["sqnr_db"],
                "dynamic_range_db": head_s["dynamic_range_db"],
                "excess_kurtosis": head_s["excess_kurtosis"],
            },
            "norm": {
                "tensor_count": 96,
                "total_params": 48000,
                "int8_params": 0,
                "fp32_params": 48000,
                "int8_param_share_pct": 0.0,
                "fp32_param_share_pct": 100.0,
                "weight_sqnr_db": norm_s["sqnr_db"],
                "dynamic_range_db": norm_s["dynamic_range_db"],
                "excess_kurtosis": norm_s["excess_kurtosis"],
            },
        }
        shards_dry: dict[str, Any] = {}
        from shobdo_interp.onnx_graph_analyzer import analyze_onnx_shard

        for spec in SHIPPED_SHARDS:
            p = models_dir / spec["filename"]
            if p.is_file():
                a = analyze_onnx_shard(p, family=spec["family"], label=spec["label"])
                shards_dry[spec["id"]] = {
                    "status": "dry_run_header_only",
                    "file": a["file"],
                    "family": spec["family"],
                    "file_mb": a["file_mb"],
                    "under_30mb_cap": a["under_30mb_cap"],
                    "total_nodes": a["total_nodes"],
                    "total_params": a["float_and_quant_params"],
                    "int8_param_share_pct": a["quant_param_coverage_pct"],
                    "fp32_param_share_pct": round(100.0 - a["quant_param_coverage_pct"], 2),
                }
            else:
                shards_dry[spec["id"]] = {
                    "status": "dry_run_missing_on_disk",
                    "file": spec["filename"],
                    "family": spec["family"],
                }

        exp_out["ptq"] = {
            "status": "dry_run_synthetic",
            "shards_expected": len(SHIPPED_SHARDS),
            "suite_module_anatomy": rank_module_ptq_sensitivity(suite_raw),
            "shards": shards_dry,
        }

    return {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "dry_run": True,
        "seed": seed,
        "experiments_requested": experiments,
        "threads_requested": threads,
        "repeats": repeats,
        "models_dir": str(models_dir),
        "environment": {
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu_count": os.cpu_count() or 1,
            "python": platform.python_version(),
            "runtime_packages": _detect_runtime_packages(),
        },
        "onnx_loop_discovery": loop_discovery,
        "experiments": exp_out,
    }


# ---------------------------------------------------------------------------
# CLI Parsing & Main Entrypoint
# ---------------------------------------------------------------------------


def parse_csv_experiments(raw: str) -> list[str]:
    items = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not items:
        raise ValueError("--experiments must specify at least one experiment")
    out: list[str] = []
    for item in items:
        if item not in ALL_EXPERIMENTS:
            raise ValueError(f"Unknown experiment {item!r}; valid choices: {', '.join(ALL_EXPERIMENTS)}")
        if item not in out:
            out.append(item)
    return out


def parse_csv_threads(raw: str) -> list[int]:
    items = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not items:
        raise ValueError("--threads must specify at least one positive integer")
    out: list[int] = []
    for item in items:
        val = int(item)
        if val < 1:
            raise ValueError(f"Thread count must be >= 1, got {val}")
        if val not in out:
            out.append(val)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "EXP-INTERP-002: Causal Mechanistic Interpretability, Universal Transformer ACT, "
            "Multi-Thread Roofline, and Layerwise PTQ Sensitivity suite for Shobdo v1.0.0."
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
        default=Path("/content/shobdo/out"),
        help="Output directory where causal_interp_v2.json is written (default: /content/shobdo/out)",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=Path("/content/shobdo/interp2_work"),
        help="Scratch directory for ONNX surgery artifacts and dataset cache (default: /content/shobdo/interp2_work)",
    )
    p.add_argument(
        "--experiments",
        type=str,
        default="act,patching,roofline,ptq",
        help="Comma-separated experiments to run: act,patching,roofline,ptq (default: act,patching,roofline,ptq)",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=25,
        help="Timed inference repeats per thread count in roofline benchmark (default: 25)",
    )
    p.add_argument(
        "--threads",
        type=str,
        default="1,2,4,8",
        help="Comma-separated CPU thread counts for roofline benchmark (default: 1,2,4,8)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=20261209,
        help="Deterministic PRNG seed (default: 20261209)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-dependency validation (no network/GPU/torch/ort/onnx) emitting complete schema",
    )
    return p


def _ensure_colab_runtime_deps(experiments: list[str]) -> None:
    """Auto-install onnx/onnxruntime/numpy on Colab when running live experiments."""
    if not Path("/content").is_dir():
        return
    need = []
    if any(e in experiments for e in ("act", "patching", "roofline")):
        for pkg in ("numpy", "onnxruntime"):
            if importlib.util.find_spec(pkg) is None:
                need.append(pkg)
    if any(e in experiments for e in ("act", "patching")):
        if importlib.util.find_spec("onnx") is None:
            need.append("onnx")
    if need:
        import subprocess

        print(f"[{EXPERIMENT_ID}] Installing missing Colab packages: {', '.join(need)}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])


def main(argv: list[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = build_parser().parse_args(argv)

    try:
        experiments = parse_csv_experiments(args.experiments)
        threads = parse_csv_threads(args.threads)
    except ValueError as exc:
        print(f"[{EXPERIMENT_ID}] Argument error: {exc}", file=sys.stderr)
        return 2

    if args.repeats < 1:
        print(f"[{EXPERIMENT_ID}] --repeats must be >= 1, got {args.repeats}", file=sys.stderr)
        return 2

    if args.dry_run:
        payload = build_dry_run_payload(args.models_dir, experiments, threads, args.repeats, args.seed)
    else:
        _ensure_colab_runtime_deps(experiments)
        args.work_dir.mkdir(parents=True, exist_ok=True)
        pkgs = _detect_runtime_packages()

        enc_path = args.models_dir / "shobdo-sense-encoder-int8.onnx"
        loop_discovery = (
            discover_sense_encoder_loops(enc_path, expected_loops=4)
            if enc_path.is_file()
            else {"status": "missing_encoder", "encoder_file": enc_path.name}
        )

        exp_out: dict[str, Any] = {}
        if "act" in experiments:
            missing_act = [p for p in ("numpy", "onnx", "onnxruntime") if not pkgs[p]]
            if missing_act:
                exp_out["act"] = {"status": "skipped_missing_runtime", "missing_packages": missing_act}
            elif "loop_tensors" not in loop_discovery:
                exp_out["act"] = {"status": "missing_model", "file": enc_path.name}
            else:
                print(f"[{EXPERIMENT_ID}] Running Experiment 1: ACT Loop 1..4 Early-Exit Frontier...", flush=True)
                exp_out["act"] = run_experiment_act(args.models_dir, args.work_dir, loop_discovery, seed=args.seed)

        if "patching" in experiments:
            missing_p = [p for p in ("numpy", "onnx", "onnxruntime") if not pkgs[p]]
            if missing_p:
                exp_out["patching"] = {"status": "skipped_missing_runtime", "missing_packages": missing_p}
            elif "loop_tensors" not in loop_discovery:
                exp_out["patching"] = {"status": "missing_model", "file": enc_path.name}
            else:
                print(f"[{EXPERIMENT_ID}] Running Experiment 2: Causal Activation Patching & Probing...", flush=True)
                exp_out["patching"] = run_experiment_patching(
                    args.models_dir, args.work_dir, loop_discovery, seed=args.seed
                )

        if "roofline" in experiments:
            missing_r = [p for p in ("numpy", "onnxruntime") if not pkgs[p]]
            if missing_r:
                exp_out["roofline"] = {"status": "skipped_missing_runtime", "missing_packages": missing_r}
            else:
                print(
                    f"[{EXPERIMENT_ID}] Running Experiment 3: Roofline ({threads} threads, N={args.repeats})...",
                    flush=True,
                )
                exp_out["roofline"] = run_experiment_roofline(
                    args.models_dir, threads, args.repeats, seed=args.seed
                )

        if "ptq" in experiments:
            print(f"[{EXPERIMENT_ID}] Running Experiment 4: Layerwise PTQ Sensitivity & SQNR Audit...", flush=True)
            exp_out["ptq"] = run_experiment_ptq(args.models_dir)

        payload = {
            "experiment_id": EXPERIMENT_ID,
            "schema_version": SCHEMA_VERSION,
            "dry_run": False,
            "seed": args.seed,
            "experiments_requested": experiments,
            "threads_requested": threads,
            "repeats": args.repeats,
            "models_dir": str(args.models_dir),
            "environment": {
                "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
                "cpu_count": os.cpu_count() or 1,
                "python": platform.python_version(),
                "runtime_packages": pkgs,
            },
            "onnx_loop_discovery": loop_discovery,
            "experiments": exp_out,
        }

    payload["elapsed_s"] = round(time.perf_counter() - t0, 3)
    _assert_finite_structure(payload)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / OUTPUT_FILENAME
    out_path.write_text(serialized, encoding="utf-8")
    print(
        f"[{EXPERIMENT_ID}] Wrote strict JSON ({len(serialized):,} bytes, dry_run={payload['dry_run']}, "
        f"elapsed={payload['elapsed_s']}s) -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
