"""Build Shobdo Sense's curated multi-task Bangla training/validation/test datasets.

Four unified tasks (zero train/val/test leakage across every source):
  1. <bn>      Banglish -> Standard Bangla (BanglaTLit MIT + Aksharantar CC-BY-4.0 + Vashantor)
  2. <mix>     Code-Mixed Bangla + English -> Clean Mixed Script (keeping English tech/everyday words)
  3. <dialect> 5 Bangladeshi Regional Dialects (Bangla OR Banglish) -> "[Region] Standard Bangla | English"
               (zmsali/bangla-dialect-normalization, Apache-2.0, derived from Vashantor)
  4. <fix>     Noisy Bangla ASR/Typing -> Repaired Standard Bangla (homophone, ড়/র, স/শ/ষ, split suffix)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import urllib.request
import zipfile

from shobdo_sense.frontend import MODE_BN, MODE_DIALECT, MODE_FIX, MODE_MIX, normalize_input

# Common English words that stay in English in Bangladeshi/Kolkata <mix> code-mixed speech/writing
_MIX_ENGLISH_WORDS = (
    "office", "meeting", "deadline", "project", "report", "email", "laptop", "phone", "charge",
    "battery", "password", "internet", "wifi", "online", "class", "exam", "university", "college",
    "school", "doctor", "hospital", "medicine", "health", "coffee", "tea", "dinner", "lunch",
    "breakfast", "restaurant", "menu", "order", "delivery", "traffic", "train", "bus", "flight",
    "ticket", "hotel", "airport", "uber", "app", "update", "download", "upload", "file", "folder",
    "link", "message", "call", "video", "photo", "camera", "screen", "keyboard", "mouse", "server",
    "code", "bug", "deploy", "test", "review", "commit", "branch", "release", "model", "data",
    "dataset", "browser", "website", "account", "login", "bank", "card", "transfer", "payment",
    "salary", "budget", "invoice", "client", "team", "manager", "schedule", "reschedule", "cancel",
    "confirm", "submit", "check", "send", "share", "save", "backup", "sync", "install", "login",
    "shopping", "market", "discount", "gift", "party", "weekend", "holiday", "plan", "trip",
    "gym", "workout", "music", "movie", "series", "cricket", "football", "match", "score", "goal",
    "news", "post", "comment", "like", "profile", "group", "chat", "status", "story", "reel",
    "system", "network", "error", "fix", "patch", "version", "feature", "design", "demo", "launch",
)

# Realistic Bengali ASR / dictation error substitutions for <fix> training
_ASR_CONFUSIONS = (
    ("বাড়ি", "বারি"), ("বাড়ির", "বারির"), ("বাড়িতে", "বারিতে"), ("বড়", "বর"),
    ("পড়ে", "পরে"), ("পড়া", "পরা"), ("ছেড়ে", "ছেরে"), ("দাঁড়িয়ে", "দারিয়ে"),
    ("শাড়ি", "সারি"), ("গাড়ি", "গারি"), ("ঘড়ি", "ঘরি"), ("ছড়ি", "ছরি"),
    ("কাঁটা", "কাটা"), ("চাঁদ", "চাদ"), ("হাঁস", "হাস"), ("পাঁচ", "পাচ"),
    ("সাঁতার", "সাতার"), ("কাঁচা", "কাচা"), ("ভালো", "ভাল"), ("মিশাতে", "মিশাইতে"),
    ("খেয়েছি", "খেয়েসি"), ("গিয়েছি", "গিয়েসি"), ("করছি", "করসি"), ("বলছি", "বলসি"),
    ("কালকে", "কাল কে"), ("আজকে", "আজ কে"), ("আমাকে", "আমা কে"), ("তোমাকে", "তোমা কে"),
    ("বইটা", "বই টা"), ("কাজটা", "কাজ টা"), ("ফোনটা", "ফোন টা"), ("ছেলেটা", "ছেলে টা"),
    ("মানুষগুলো", "মানুষ গুলো"), ("কথাগুলো", "কথা গুলো"), ("ছবিগুলো", "ছবি গুলো"),
    ("নদী", "নদি"), ("পৃথিবী", "পৃথিবি"), ("শরীর", "শরির"), ("পরীক্ষা", "পরিক্ষা"),
    ("শিক্ষা", "শিক্খা"), ("বিজ্ঞান", "বিগ্যান"), ("স্বাধীন", "সাধিন"), ("ধন্যবাদ", "ধন্নবাদ"),
)

# High-frequency Bengali -> rough phonetic Banglish map for <mix> synthesis
_BN_SIMPLE_PHON = {
    "আমি": "ami", "তুমি": "tumi", "আপনি": "apni", "আমরা": "amra", "তারা": "tara",
    "আমার": "amar", "তোমার": "tomar", "আমাদের": "amader", "আজ": "aj", "কাল": "kal",
    "এখন": "ekhon", "সকালে": "sokale", "রাতে": "rate", "বিকেলে": "bikele", "সবাই": "sobai",
    "খুব": "khub", "অনেক": "onek", "ভালো": "bhalo", "খারাপ": "kharap", "নতুন": "notun",
    "একটা": "ekta", "একটি": "ekti", "কিন্তু": "kintu", "তাই": "tai", "আর": "ar", "এবং": "ebong",
    "করে": "kore", "করব": "korbo", "করি": "kori", "হবে": "hobe", "হয়েছে": "hoyeche",
    "আছে": "ache", "নেই": "nei", "না": "na", "কি": "ki", "কী": "ki", "কেন": "keno",
    "কখন": "kokhon", "কোথায়": "kothay", "যাব": "jabo", "যাই": "jai", "আসবে": "asbe",
    "দাও": "dao", "দিন": "din", "নাও": "nao", "শেষ": "shesh", "শুরু": "shuru",
    "কাজ": "kaj", "কথা": "kotha", "সময়": "somoy", "টাকা": "taka", "বাড়ি": "bari",
    "বন্ধ": "bondho", "ঠিক": "thik", "আগে": "age", "পরে": "pore", "সাথে": "sathe",
    "থেকে": "theke", "দিয়ে": "diye", "নিয়ে": "niye", "জন্য": "jonno", "এটা": "eta",
    "ওটা": "ota", "সেটা": "seta", "এখানে": "ekhane", "ওখানে": "okhane",
}

_MIX_TEMPLATES = [
    ("kal amar {w1} e {w2} ache", "কাল আমার {w1}-এ {w2} আছে।"),
    ("ami aj {w1} {w2} korbo", "আমি আজ {w1} {w2} করব।"),
    ("tumi {w1} ta {w2} kore dao", "তুমি {w1}-টা {w2} করে দাও।"),
    ("amar {w1} er {w2} shesh hoye geche", "আমার {w1}-এর {w2} শেষ হয়ে গেছে।"),
    ("amader {w1} er {w2} kobe?", "আমাদের {w1}-এর {w2} কবে?"),
    ("aj {w1} e onek {w2} chilo", "আজ {w1}-এ অনেক {w2} ছিল।"),
    ("ei {w1} ta {w2} korte hobe ekhon", "এই {w1}-টা {w2} করতে হবে এখন।"),
    ("apni ki {w1} ar {w2} check korechen?", "আপনি কি {w1} আর {w2} check করেছেন?"),
    ("amra kal {w1} theke {w2} e jabo", "আমরা কাল {w1} থেকে {w2}-এ যাব।"),
    ("amar notun {w1} e {w2} kaj korche na", "আমার নতুন {w1}-এ {w2} কাজ করছে না।"),
    ("tumi ki aj {w1} e {w2} share korbe?", "তুমি কি আজ {w1}-এ {w2} share করবে?"),
    ("khub druto {w1} er {w2} pathiye dao", "খুব দ্রুত {w1}-এর {w2} পাঠিয়ে দাও।"),
    ("amader team er {w1} ar {w2} ready ache", "আমাদের team-এর {w1} আর {w2} ready আছে।"),
    ("please {w1} ta {w2} kore confirm koro", "Please {w1}-টা {w2} করে confirm করো।"),
    ("sokale {w1} er jonno {w2} miss hoye geche", "সকালে {w1}-এর জন্য {w2} miss হয়ে গেছে।"),
    ("rate {w1} shesh kore {w2} niye kotha bolbo", "রাতে {w1} শেষ করে {w2} নিয়ে কথা বলব।"),
    ("ei {w1} gulo {w2} folder e save koro", "এই {w1}-গুলো {w2} folder-এ save করো।"),
    ("tumi {w1} theke {w2} ta download kore nao", "তুমি {w1} থেকে {w2}-টা download করে নাও।"),
]

# English loanword -> natural Bengali script mapping for <bn> contrast vs <mix>
_EN_TO_BN_LOAN = {
    "office": "অফিস", "meeting": "মিটিং", "deadline": "ডেডলাইন", "project": "প্রজেক্ট",
    "report": "রিপোর্ট", "email": "ইমেইল", "laptop": "ল্যাপটপ", "phone": "ফোন",
    "charge": "চার্জ", "battery": "ব্যাটারি", "password": "পাসওয়ার্ড", "internet": "ইন্টারনেট",
    "wifi": "ওয়াইফাই", "online": "অনলাইন", "class": "ক্লাস", "exam": "পরীক্ষা",
    "university": "ইউনিভার্সিটি", "college": "কলেজ", "school": "স্কুল", "doctor": "ডাক্তার",
    "hospital": "হাসপাতাল", "coffee": "কফি", "dinner": "ডিনার", "lunch": "লাঞ্চ",
    "restaurant": "রেস্টুরেন্ট", "order": "অর্ডার", "delivery": "ডেলিভারি", "traffic": "ট্রাফিক",
    "train": "ট্রেন", "bus": "বাস", "flight": "ফ্লাইট", "ticket": "টিকিট", "hotel": "হোটেল",
    "airport": "এয়ারপোর্ট", "app": "অ্যাপ", "update": "আপডেট", "download": "ডাউনলোড",
    "upload": "আপলোড", "file": "ফাইল", "folder": "ফোল্ডার", "link": "লিংক", "message": "মেসেজ",
    "call": "কল", "video": "ভিডিও", "photo": "ফটো", "camera": "ক্যামেরা", "screen": "স্ক্রিন",
    "keyboard": "কিবোর্ড", "server": "সার্ভার", "code": "কোড", "model": "মডেল", "data": "ডেটা",
    "browser": "ব্রাউজার", "website": "ওয়েবসাইট", "account": "অ্যাকাউন্ট", "bank": "ব্যাংক",
    "card": "কার্ড", "transfer": "ট্রান্সফার", "payment": "পেমেন্ট", "salary": "স্যালারি",
    "budget": "বাজেট", "client": "ক্লায়েন্ট", "team": "টিম", "manager": "ম্যানেজার",
    "schedule": "শিডিউল", "cancel": "ক্যানসেল", "confirm": "কনফার্ম", "check": "চেক",
    "share": "শেয়ার", "save": "সেভ", "backup": "ব্যাকআপ", "install": "ইনস্টল",
    "shopping": "শপিং", "market": "মার্কেট", "party": "পার্টি", "plan": "প্ল্যান",
    "cricket": "ক্রিকেট", "football": "ফুটবল", "match": "ম্যাচ", "news": "নিউজ",
    "post": "পোস্ট", "comment": "কমেন্ট", "profile": "প্রোফাইল", "group": "গ্রুপ",
    "chat": "চ্যাট", "system": "সিস্টেম", "network": "নেটওয়ার্ক", "version": "ভার্সন",
    "design": "ডিজাইন", "demo": "ডেমো", "launch": "লঞ্চ",
}


def corrupt_bangla_sentence(text: str, rng: random.Random) -> str | None:
    """Create a realistic noisy ASR / typing variant of a clean Bengali (or BN+EN mixed) sentence."""
    out = text
    changed = False
    # 0. Drop trailing dari on declarative sentences (very common in raw ASR transcripts)
    if out.endswith("।") and rng.random() < 0.55:
        out = out[:-1]
        changed = True

    # 1. Known homophone / split-suffix confusions
    candidates = [(good, bad) for good, bad in _ASR_CONFUSIONS if good in out]
    if candidates:
        good, bad = rng.choice(candidates)
        out = out.replace(good, bad, 1)
        changed = True

    # 2. Systematic orthographic noise (ড়->র, ী->ি, ূ->ু, শ/ষ->স, ণ->ন, ং->ঙ, drop ঁ)
    ops = []
    if "\u09dc" in out:
        ops.append(lambda s: s.replace("\u09dc", "র", 1))
    if "ী" in out:
        ops.append(lambda s: s.replace("ী", "ি", 1))
    if "ূ" in out:
        ops.append(lambda s: s.replace("ূ", "ু", 1))
    if "ঁ" in out:
        ops.append(lambda s: s.replace("ঁ", "", 1))
    if "ষ" in out:
        ops.append(lambda s: s.replace("ষ", "স", 1))
    if "ণ" in out:
        ops.append(lambda s: s.replace("ণ", "ন", 1))
    if "ং" in out:
        ops.append(lambda s: s.replace("ং", "ঙ", 1))
    if "শ" in out and rng.random() < 0.45:
        ops.append(lambda s: s.replace("শ", "স", 1))

    if ops and (not changed or rng.random() < 0.65):
        rng.shuffle(ops)
        for fn in ops[: rng.randint(1, 2)]:
            new_out = fn(out)
            if new_out != out:
                out = new_out
                changed = True

    if not changed or out == text:
        return None
    return out


def _load_broad_english_vocab(seed_words: tuple[str, ...], banglish_blocklist: set[str]) -> list[str]:
    """Build a broad (~4,500-word) Apache-2.0 English vocabulary from flan-t5-small's SentencePiece vocab
    so <mix> learns general Latin-script English preservation rather than memorizing 100 fixed words.
    """
    words = {w.lower() for w in seed_words}
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
        for piece in tok.get_vocab().keys():
            if not piece.startswith("\u2581"):
                continue
            w = piece[1:]
            if 3 <= len(w) <= 13 and w.isascii() and w.isalpha() and w.islower():
                if w not in banglish_blocklist:
                    words.add(w)
    except Exception:
        pass
    return sorted(words)


def build_datasets(work_dir: Path, out_dir: Path, seed: int = 20261205) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "validation": [], "test": []}
    stats = {}

    # --- 1. BanglaTLit (MIT): official train / val / test CSVs ---
    tlit_dir = Path(snapshot_download("aplycaebous/BanglaTLit", repo_type="dataset", local_dir=str(work_dir / "banglatlit")))
    tlit_files = {
        "train": tlit_dir / "BanglaTLit_train.csv",
        "validation": tlit_dir / "BanglaTLiT_val.csv",
        "test": tlit_dir / "BanglaTLiT_test.csv",
    }
    tlit_counts = {}
    tlit_bn_pool = {"train": [], "validation": [], "test": []}
    for sp, path in tlit_files.items():
        cnt = 0
        with path.open(encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                src = normalize_input(row.get("text_transliterated", ""))
                tgt = normalize_input(row.get("text_bengali", ""))
                if not src or not tgt or len(src) > 220 or len(tgt) > 220:
                    continue
                splits[sp].append({"mode": MODE_BN, "src": src, "tgt": tgt, "source": "banglatlit"})
                tlit_bn_pool[sp].append((src, tgt))
                cnt += 1
        tlit_counts[sp] = cnt
    stats["banglatlit"] = tlit_counts

    # --- 2. Vashantor / Bangla Dialect Normalization (Apache-2.0): official train / val / test JSONLs ---
    vash_dir = Path(snapshot_download("zmsali/bangla-dialect-normalization", repo_type="dataset", local_dir=str(work_dir / "vashantor")))
    vash_counts = {}
    vash_std_pool = {"train": [], "validation": [], "test": []}
    for sp in ("train", "validation", "test"):
        cnt = 0
        for line in (vash_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            reg = row["region"].strip()
            std_bn = normalize_input(row["standard_bangla"])
            std_en = normalize_input(row["english"])
            std_bl = normalize_input(row["standard_banglish"])
            dia_bn = normalize_input(row["dialect_bangla"])
            dia_bl = normalize_input(row["dialect_banglish"])
            if not std_bn or not dia_bn:
                continue
            vash_std_pool[sp].append(std_bn)
            target_struct = f"[{reg}] {std_bn} | {std_en}" if std_en else f"[{reg}] {std_bn}"
            # Dialect in Bengali script -> Region + Standard Bangla + English gloss
            splits[sp].append({"mode": MODE_DIALECT, "src": dia_bn, "tgt": target_struct, "source": "vashantor_bn", "region": reg})
            # Dialect in Banglish -> Region + Standard Bangla + English gloss
            if dia_bl:
                splits[sp].append({"mode": MODE_DIALECT, "src": dia_bl, "tgt": target_struct, "source": "vashantor_bl", "region": reg})
            # Standard Banglish -> Standard Bangla (bonus clean <bn> pair)
            if std_bl and sp == "train":
                splits[sp].append({"mode": MODE_BN, "src": std_bl, "tgt": std_bn, "source": "vashantor_std_bn"})
            # Upsample training dialect pairs (6x Bangla, 4x Banglish) so 5-region capacity stays sharp alongside Banglish rows
            if sp == "train":
                for _ in range(5):
                    splits[sp].append({"mode": MODE_DIALECT, "src": dia_bn, "tgt": target_struct, "source": "vashantor_bn_up", "region": reg})
                if dia_bl:
                    for _ in range(3):
                        splits[sp].append({"mode": MODE_DIALECT, "src": dia_bl, "tgt": target_struct, "source": "vashantor_bl_up", "region": reg})
            cnt += 1
        vash_counts[sp] = cnt
    stats["vashantor"] = vash_counts

    # --- 3. AI4Bharat Aksharantar Bengali (CC-BY-4.0): 1.25M human-verified Banglish <-> Bangla words ---
    aksh_zip = work_dir / "aksharantar_ben.zip"
    if not aksh_zip.exists():
        aksh_zip.parent.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/ben.zip"
        urllib.request.urlretrieve(url, aksh_zip)
    word_pairs = {"train": [], "validation": [], "test": []}
    with zipfile.ZipFile(aksh_zip) as zf:
        for zname in zf.namelist():
            if not zname.endswith(".json"):
                continue
            sp = "test" if "test" in zname else ("validation" if "valid" in zname else "train")
            with zf.open(zname) as f:
                for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    en_w = normalize_input(obj.get("english word", ""))
                    bn_w = normalize_input(obj.get("native word", ""))
                    if en_w and bn_w and en_w.isascii() and len(en_w) <= 32:
                        word_pairs[sp].append((en_w, bn_w))

    # Sample single-word + short multi-word Banglish phrases from Aksharantar (strictly split-isolated!)
    aksh_counts = {}
    for sp, cap_single, cap_phrase in (("train", 25000, 25000), ("validation", 1000, 500), ("test", 1500, 500)):
        pool = word_pairs[sp]
        rng.shuffle(pool)
        for en_w, bn_w in pool[:cap_single]:
            splits[sp].append({"mode": MODE_BN, "src": en_w, "tgt": bn_w, "source": "aksharantar_word"})
        if len(pool) >= 6:
            for _ in range(cap_phrase):
                k = rng.randint(2, 5)
                picks = rng.sample(pool, k)
                splits[sp].append({
                    "mode": MODE_BN,
                    "src": " ".join(p[0] for p in picks),
                    "tgt": " ".join(p[1] for p in picks),
                    "source": "aksharantar_phrase",
                })
        aksh_counts[sp] = {"raw_pool": len(pool), "added": min(len(pool), cap_single) + (cap_phrase if len(pool) >= 6 else 0)}
    stats["aksharantar"] = aksh_counts

    # --- 4. Code-Mixed Bangla + English (<mix> mode) with strict word-pair split separation ---
    # Collect common Banglish tokens from BanglaTLit train so English vocab never collides with native Banglish words.
    banglish_freq: dict[str, int] = {}
    for bl_s, _ in tlit_bn_pool["train"]:
        for tok in bl_s.lower().split():
            if tok.isascii() and tok.isalpha():
                banglish_freq[tok] = banglish_freq.get(tok, 0) + 1
    seed_en_set = {w.lower() for w in _MIX_ENGLISH_WORDS}
    banglish_blocklist = (
        {w for w, c in banglish_freq.items() if c >= 25 and w not in seed_en_set}
        | set(_BN_SIMPLE_PHON.values())
    )

    # Split core everyday words 80/10/10 + expand with broad flan-t5 English vocab (also strictly split 80/10/10)
    core_en = list(dict.fromkeys(_MIX_ENGLISH_WORDS))
    rng.shuffle(core_en)
    nc = len(core_en)
    broad_extra = [w for w in _load_broad_english_vocab(_MIX_ENGLISH_WORDS, banglish_blocklist) if w not in seed_en_set]
    rng.shuffle(broad_extra)
    nb = len(broad_extra)
    en_splits = {
        "train": core_en[: int(0.8 * nc)] + broad_extra[: int(0.8 * nb)],
        "validation": core_en[int(0.8 * nc): int(0.9 * nc)] + broad_extra[int(0.8 * nb): int(0.9 * nb)],
        "test": core_en[int(0.9 * nc):] + broad_extra[int(0.9 * nb): int(0.9 * nb) + 120],
    }
    stats["mix_english_vocab"] = {k: len(v) for k, v in en_splits.items()}

    mix_counts = {}
    mix_clean_pool = {"train": [], "validation": [], "test": []}
    for sp, n_tmpl, n_inject in (("train", 18000, 32000), ("validation", 400, 600), ("test", 500, 600)):
        ew = en_splits[sp]
        # Keep core everyday words well-represented in test/val while training broadly across thousands of English words
        ew_core = core_en[int(0.9 * nc):] if sp == "test" else (core_en[int(0.8 * nc): int(0.9 * nc)] if sp == "validation" else core_en[: int(0.8 * nc)])
        added = 0
        # 4a. Structured Bangladeshi code-mixed templates (<English>-এ / -টা / -এর / -গুলো)
        for _ in range(n_tmpl):
            if sp == "train":
                w1 = rng.choice(ew_core) if rng.random() < 0.25 else rng.choice(ew)
                w2 = rng.choice(ew)
                while w2 == w1:
                    w2 = rng.choice(ew)
            else:
                w1, w2 = rng.sample(ew_core if (rng.random() < 0.5 and len(ew_core) >= 2) else ew, 2)
            tmpl_src, tmpl_tgt = rng.choice(_MIX_TEMPLATES)
            tgt_s = tmpl_tgt.format(w1=w1, w2=w2)
            splits[sp].append({
                "mode": MODE_MIX,
                "src": tmpl_src.format(w1=w1, w2=w2),
                "tgt": tgt_s,
                "source": "mix_template",
            })
            mix_clean_pool[sp].append(tgt_s)
            added += 1
            # Contrastive <bn> pair on same English words when transliterated to Bengali loanword
            if sp == "train" and w1 in _EN_TO_BN_LOAN and w2 in _EN_TO_BN_LOAN and rng.random() < 0.35:
                splits[sp].append({
                    "mode": MODE_BN,
                    "src": tmpl_src.format(w1=w1, w2=w2),
                    "tgt": tmpl_tgt.format(w1=_EN_TO_BN_LOAN[w1], w2=_EN_TO_BN_LOAN[w2]).replace("-এ", "ে").replace("-এর", "ের").replace("-টা", "টা").replace("-গুলো", "গুলো"),
                    "source": "bn_loanword_contrast",
                })

        # 4b. Inject English words into real BanglaTLit sentence pairs (split-isolated!)
        tpool = tlit_bn_pool[sp]
        if tpool:
            for _ in range(min(n_inject, len(tpool) * 2)):
                bl_s, bn_s = rng.choice(tpool)
                bl_toks, bn_toks = bl_s.split(), bn_s.split()
                pick_pool = ew_core if (sp != "train" and rng.random() < 0.5 and ew_core) else ew
                if len(bl_toks) < 3 or len(bl_toks) != len(bn_toks):
                    # Append a clean code-mixed English clause
                    w1 = rng.choice(pick_pool)
                    suffix_src, suffix_tgt = rng.choice([
                        (f"{w1} er jonno", f"{w1}-এর জন্য"),
                        (f"{w1} e", f"{w1}-এ"),
                        (f"{w1} ta", f"{w1}-টা"),
                        (f"{w1} check kore", f"{w1} check করে"),
                    ])
                    tgt_s = f"{bn_s} {suffix_tgt}"
                    splits[sp].append({
                        "mode": MODE_MIX,
                        "src": f"{bl_s} {suffix_src}",
                        "tgt": tgt_s,
                        "source": "mix_clause",
                    })
                    mix_clean_pool[sp].append(tgt_s)
                else:
                    # Replace 1-2 positions with genuine English words kept identically in target
                    idxs = rng.sample(range(len(bl_toks)), min(rng.randint(1, 2), len(bl_toks)))
                    new_bl, new_bn = list(bl_toks), list(bn_toks)
                    for ix in idxs:
                        w = rng.choice(pick_pool)
                        new_bl[ix] = w
                        new_bn[ix] = w
                    tgt_s = " ".join(new_bn)
                    splits[sp].append({
                        "mode": MODE_MIX,
                        "src": " ".join(new_bl),
                        "tgt": tgt_s,
                        "source": "mix_inline",
                    })
                    mix_clean_pool[sp].append(tgt_s)
                added += 1
        mix_counts[sp] = added
    stats["mix"] = mix_counts

    # --- 5. Optional CC-BY-4.0 Formal Bengali Studio Sentences (IndicTTS_Bengali train-only text) ---
    formal_bn_train: list[str] = []
    try:
        import pyarrow.parquet as pq
        it_dir = Path(snapshot_download(
            "SPRINGLab/IndicTTS_Bengali",
            repo_type="dataset",
            local_dir=str(work_dir / "indictts_text"),
            allow_patterns=["data/*.parquet"],
        ))
        seen_txt: set[str] = set()
        for shard in sorted((it_dir / "data").glob("*.parquet")):
            tbl = pq.read_table(shard, columns=["text"])
            for raw_t in tbl.column("text").to_pylist():
                t = normalize_input(str(raw_t or ""))
                if not t or len(t) > 200 or t in seen_txt:
                    continue
                seen_txt.add(t)
                if not t.endswith(("।", "?", "!")):
                    t = t + "।"
                formal_bn_train.append(t)
        stats["indictts_formal_bn"] = {"train_sentences": len(formal_bn_train)}
    except Exception as exc:
        stats["indictts_formal_bn"] = {"skipped": str(exc)}

    # --- 6. Noisy ASR / Spelling / Homophone Repair (<fix> mode) from split-isolated clean Bangla & BN+EN mixed ---
    fix_counts = {}
    for sp, cap in (("train", 60000), ("validation", 900), ("test", 1100)):
        # Combine formal Standard Bangla (with dari) + IndicTTS studio text (train) + BanglaTLit + code-mixed BN+EN sentences
        std_sents = [s if s.endswith(("।", "?", "!")) else s + "।" for s in vash_std_pool[sp]]
        extra_formal = formal_bn_train if sp == "train" else []
        # Also include capitalized/mixed-case English dictation variants in <fix> so real-world code-mixed ASR preserves English!
        mix_pool_cap = []
        for ms in mix_clean_pool[sp][: max(300, cap // 3)]:
            mix_pool_cap.append(ms)
            if sp == "train" and rng.random() < 0.35:
                # Capitalize an English token (e.g. "API", "Zoom", "Office") to teach case preservation under <fix>
                toks = ms.split()
                for ti, tk in enumerate(toks):
                    if tk.isascii() and tk.isalpha() and len(tk) >= 3:
                        toks[ti] = tk.capitalize() if rng.random() < 0.7 else tk.upper()
                        break
                mix_pool_cap.append(" ".join(toks))
        clean_sents = [bn for _, bn in tlit_bn_pool[sp]] + std_sents + extra_formal + mix_pool_cap
        rng.shuffle(clean_sents)
        added = 0
        for sent in clean_sents:
            if added >= cap:
                break
            noisy = corrupt_bangla_sentence(sent, rng)
            if noisy:
                splits[sp].append({"mode": MODE_FIX, "src": noisy, "tgt": sent, "source": "fix_asr"})
                added += 1
                # Strong identity preservation (~25% clean inputs stay strictly unchanged!)
                if rng.random() < 0.25 and added < cap:
                    splits[sp].append({"mode": MODE_FIX, "src": sent, "tgt": sent, "source": "fix_identity"})
                    added += 1
        fix_counts[sp] = added
    stats["fix"] = fix_counts

    # Write shuffled JSONLs
    totals = {}
    for sp in ("train", "validation", "test"):
        rows = splits[sp]
        rng.shuffle(rows)
        out_path = out_dir / f"{sp}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        totals[sp] = len(rows)

    summary = {"totals": totals, "sources": stats}
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    build_datasets(args.work_dir, args.output, args.seed)


if __name__ == "__main__":
    main()
