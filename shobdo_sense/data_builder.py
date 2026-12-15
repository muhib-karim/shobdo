"""Build Shobdo Sense's split-isolated multi-task Bangla datasets (<bn>, <mix>, <dialect>, <fix>)."""

from __future__ import annotations

import argparse
from collections import Counter
import csv, io, json, random, urllib.request, zipfile
from pathlib import Path

from scripts.antileak_global import DEFAULT_BLOCKLIST, assert_registered_source, assert_zero_leakage, filter_leaked_train_rows
from shobdo_read.synth import corrupt_bangla_ocr
from shobdo_sense.frontend import MODE_BN, MODE_DIALECT, MODE_FIX, MODE_MIX, normalize_input
from shobdo_voice.indictts import split_of as indictts_split_of
from shobdo_voice.text import normalize_bangla as voice_normalize_bangla

_EXCLUDED_AKSHARANTAR_SOURCES = frozenset(("dakshina", "samanantar"))
_EXCLUDED_BPCC_SOURCES = frozenset(("bpcc-h-wiki", "wikipedia", "wiki"))


def filter_aksharantar_row(row: dict) -> bool:
    """Exclude CC-BY-SA (Dakshina) and CC-BY-NC (Samanantar) rows from Aksharantar."""
    src = str(row.get("source") or "").strip().lower()
    return not any(bad in src for bad in _EXCLUDED_AKSHARANTAR_SOURCES)


def filter_bpcc_row(row: dict) -> bool:
    """Exclude CC-BY-SA Wikipedia rows from BPCC / parallel corpora."""
    src = str(row.get("source") or "").strip().lower()
    return not any(bad in src for bad in _EXCLUDED_BPCC_SOURCES)

_EN_TO_BN_LOAN = dict(kv.split(":") for kv in (
    "office:অফিস meeting:মিটিং deadline:ডেডলাইন project:প্রজেক্ট report:রিপোর্ট email:ইমেইল laptop:ল্যাপটপ phone:ফোন charge:চার্জ battery:ব্যাটারি "
    "password:পাসওয়ার্ড internet:ইন্টারনেট wifi:ওয়াইফাই online:অনলাইন class:ক্লাস exam:পরীক্ষা university:ইউনিভার্সিটি college:কলেজ school:স্কুল doctor:ডাক্তার "
    "hospital:হাসপাতাল coffee:কফি dinner:ডিনার lunch:লাঞ্চ restaurant:রেস্টুরেন্ট order:অর্ডার delivery:ডেলিভারি traffic:ট্রাফিক train:ট্রেন bus:বাস "
    "flight:ফ্লাইট ticket:টিকিট hotel:হোটেল airport:এয়ারপোর্ট app:অ্যাপ update:আপডেট download:ডাউনলোড upload:আপলোড file:ফাইল folder:ফোল্ডার "
    "link:লিংক message:মেসেজ call:কল video:ভিডিও photo:ফটো camera:ক্যামেরা screen:স্ক্রিন keyboard:কিবোর্ড server:সার্ভার code:কোড model:মডেল data:ডেটা "
    "browser:ব্রাউজার website:ওয়েবসাইট account:অ্যাকাউন্ট bank:ব্যাংক card:কার্ড transfer:ট্রান্সফার payment:পেমেন্ট salary:স্যালারি budget:বাজেট client:ক্লায়েন্ট "
    "team:টিম manager:ম্যানেজার schedule:শিডিউল cancel:ক্যানসেল confirm:কনফার্ম check:চেক share:শেয়ার save:সেভ backup:ব্যাকআপ install:ইনস্টল "
    "shopping:শপিং market:মার্কেট party:পার্টি plan:প্ল্যান cricket:ক্রিকেট football:ফুটবল match:ম্যাচ news:নিউজ post:পোস্ট comment:কমেন্ট "
    "profile:প্রোফাইল group:গ্রুপ chat:চ্যাট system:সিস্টেম network:নেটওয়ার্ক version:ভার্সন design:ডিজাইন demo:ডেমো launch:লঞ্চ"
).split())
_MIX_ENGLISH_WORDS = (*_EN_TO_BN_LOAN, *(
    "medicine health tea breakfast menu uber mouse bug deploy test review commit branch release dataset login invoice "
    "reschedule submit send sync discount gift weekend holiday trip gym workout music movie series score goal like status story reel error fix patch feature"
).split())
_ASR_CONFUSIONS = tuple(tuple(p.split("|")) for p in (
    "বাড়ি|বারি;বাড়ির|বারির;বাড়িতে|বারিতে;বড়|বর;পড়ে|পরে;পড়া|পরা;ছেড়ে|ছেরে;দাঁড়িয়ে|দারিয়ে;শাড়ি|সারি;গাড়ি|গারি;ঘড়ি|ঘরি;ছড়ি|ছরি;"
    "ভিড়|ভির;আকাশ|আকাস;পরিষ্কার|পরিস্কার;জিনিস|জিনিষ;পৌঁছেছি|পৌছেছি;বৃষ্টি|ব্রিস্টি;প্রশ্ন|প্রস্ন;অবশ্যই|অবস্সই;মুহূর্ত|মুহুর্ত;উচ্চারণ|উচ্চারন;সন্ধ্যায়|সন্ধায়;"
    "কাঁটা|কাটা;চাঁদ|চাদ;হাঁস|হাস;পাঁচ|পাচ;সাঁতার|সাতার;কাঁচা|কাচা;ভালো|ভাল;মিশাতে|মিশাইতে;খেয়েছি|খেয়েসি;গিয়েছি|গিয়েসি;করছি|করসি;বলছি|বলসি;করেছি|করসি;হয়েছে|হইসে;"
    "কালকে|কাল কে;আজকে|আজ কে;আমাকে|আমা কে;তোমাকে|তোমা কে;বইটা|বই টা;কাজটা|কাজ টা;ফোনটা|ফোন টা;ছেলেটা|ছেলে টা;"
    "মানুষগুলো|মানুষ গুলো;কথাগুলো|কথা গুলো;ছবিগুলো|ছবি গুলো;নদী|নদি;পৃথিবী|পৃথিবি;শরীর|শরির;পরীক্ষা|পরিক্ষা;শিক্ষা|শিক্খা;বিজ্ঞান|বিগ্যান;স্বাধীন|সাধিন;ধন্যবাদ|ধন্নবাদ"
).split(";"))
_ORTHO_SWAPS = (("\u09dc", "র"), ("ী", "ি"), ("ূ", "ু"), ("ঁ", ""), ("ষ", "স"), ("ণ", "ন"), ("ং", "ঙ"))
_BANGLISH_STOP = frozenset((
    "ache age aj amader amar ami amra apni ar asbe bari bhalo bikele bondho dao din diye ebong ekhane ekhon ekta ekti eta hobe hoyeche jabo jai jonno "
    "kaj kal keno kharap khub ki kintu kokhon korbo kore kori kotha kothay na nao nei niye notun okhane onek ota pore rate sathe seta shesh shuru sobai sokale somoy tai taka tara theke thik tomar tumi"
).split())
_MIX_TEMPLATES = tuple(tuple(p.split("|")) for p in (
    "kal amar {w1} e {w2} ache|কাল আমার {w1}-এ {w2} আছে।;ami aj {w1} {w2} korbo|আমি আজ {w1} {w2} করব।;tumi {w1} ta {w2} kore dao|তুমি {w1}-টা {w2} করে দাও।;"
    "amar {w1} er {w2} shesh hoye geche|আমার {w1}-এর {w2} শেষ হয়ে গেছে।;amader {w1} er {w2} kobe?|আমাদের {w1}-এর {w2} কবে?;aj {w1} e onek {w2} chilo|আজ {w1}-এ অনেক {w2} ছিল।;"
    "ei {w1} ta {w2} korte hobe ekhon|এই {w1}-টা {w2} করতে হবে এখন।;apni ki {w1} ar {w2} check korechen?|আপনি কি {w1} আর {w2} check করেছেন?;amra kal {w1} theke {w2} e jabo|আমরা কাল {w1} থেকে {w2}-এ যাব।;"
    "amar notun {w1} e {w2} kaj korche na|আমার নতুন {w1}-এ {w2} কাজ করছে না।;tumi ki aj {w1} e {w2} share korbe?|তুমি কি আজ {w1}-এ {w2} share করবে?;khub druto {w1} er {w2} pathiye dao|খুব দ্রুত {w1}-এর {w2} পাঠিয়ে দাও।;"
    "amader team er {w1} ar {w2} ready ache|আমাদের team-এর {w1} আর {w2} ready আছে।;please {w1} ta {w2} kore confirm koro|Please {w1}-টা {w2} করে confirm করো।;sokale {w1} er jonno {w2} miss hoye geche|সকালে {w1}-এর জন্য {w2} miss হয়ে গেছে।;"
    "rate {w1} shesh kore {w2} niye kotha bolbo|রাতে {w1} শেষ করে {w2} নিয়ে কথা বলব।;ei {w1} gulo {w2} folder e save koro|এই {w1}-গুলো {w2} folder-এ save করো।;tumi {w1} theke {w2} ta download kore nao|তুমি {w1} থেকে {w2}-টা download করে নাও।"
).split(";"))
_MIX_CLAUSES = (("{w} er jonno", "{w}-এর জন্য"), ("{w} e", "{w}-এ"), ("{w} ta", "{w}-টা"), ("{w} check kore", "{w} check করে"))
_LOAN_SUFFIX = (("-এ", "ে"), ("-এর", "ের"), ("-টা", "টা"), ("-গুলো", "গুলো"))
_VASH_REGION_UPSAMPLE = {"Chittagong": (10, 5), "Sylhet": (10, 5), "Noakhali": (9, 5), "Barishal": (7, 4), "Mymensingh": (7, 4)}
_VASH_REGION_UPSAMPLE_V23 = {"Sylhet": (5, 2), "Chittagong": (5, 2), "Noakhali": (5, 2), "Barishal": (4, 2), "Mymensingh": (4, 2)}
_VASH_CONCAT2_REGION_SHARE = {"Sylhet": 0.24, "Chittagong": 0.22, "Noakhali": 0.22, "Barishal": 0.16, "Mymensingh": 0.16}
_SPLITS = ("train", "validation", "test")


def _parse_dialect_target(tgt: str, region: str) -> tuple[str, str]:
    prefix = f"[{region}]"
    body = tgt[len(prefix) :].strip() if tgt.startswith(prefix) else tgt.strip()
    if " | " in body:
        bn_part, en_part = body.split(" | ", 1)
        return bn_part.strip(), en_part.strip()
    return body.strip(), ""


def _join_sentence_pair(a: str, b: str, end_punct: str, valid_ends: tuple[str, ...]) -> str:
    a_s, b_s = a.strip(), b.strip()
    if a_s and not a_s.endswith(valid_ends):
        a_s = a_s + end_punct
    return f"{a_s} {b_s}".strip()


def cap_vashantor_raw_upsample(
    train_rows: list[dict],
    region_caps: dict[str, tuple[int, int]] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Rebuild raw Vashantor train copies to exact per-region (n_bn, n_bl) caps without touching other rows."""
    caps = region_caps if region_caps is not None else _VASH_REGION_UPSAMPLE_V23
    raw_tags = frozenset(("vashantor_bn", "vashantor_bn_up", "vashantor_bl", "vashantor_bl_up"))
    kept: list[dict] = []
    uniq_bn: dict[tuple[str, str, str], dict] = {}
    uniq_bl: dict[tuple[str, str, str], dict] = {}
    before_raw = 0
    for r in train_rows:
        src_tag = str(r.get("source", ""))
        if r.get("mode") == MODE_DIALECT and src_tag in raw_tags:
            before_raw += 1
            reg = str(r.get("region") or "").strip()
            key = (reg, str(r.get("src") or ""), str(r.get("tgt") or ""))
            if src_tag.startswith("vashantor_bn"):
                uniq_bn.setdefault(key, {**r, "source": "vashantor_bn", "region": reg})
            else:
                uniq_bl.setdefault(key, {**r, "source": "vashantor_bl", "region": reg})
        else:
            kept.append(r)

    stats: Counter[str] = Counter()
    after_raw = 0
    for base in uniq_bn.values():
        reg = str(base.get("region") or "")
        n_bn = max(1, int(caps.get(reg, (4, 2))[0]))
        for k in range(n_bn):
            kept.append({**base, "source": "vashantor_bn" if k == 0 else "vashantor_bn_up"})
            after_raw += 1
        stats[f"bn_{reg}"] += n_bn
    for base in uniq_bl.values():
        reg = str(base.get("region") or "")
        n_bl = max(0, int(caps.get(reg, (4, 2))[1]))
        for k in range(n_bl):
            kept.append({**base, "source": "vashantor_bl" if k == 0 else "vashantor_bl_up"})
            after_raw += 1
        stats[f"bl_{reg}"] += n_bl
    return kept, {"before_raw": before_raw, "after_raw": after_raw, **dict(stats)}


def build_vashantor_2sent_concat_rows(
    train_rows: list[dict],
    *,
    target_count: int = 12000,
    seed: int = 20261205,
    max_src_chars: int = 340,
    max_tgt_chars: int = 340,
    bl_fraction: float = 0.20,
    heldout_rows: list[dict] | None = None,
    blocklist_path: Path | None = DEFAULT_BLOCKLIST,
    verify_zero_leakage: bool = True,
) -> tuple[list[dict], dict]:
    """Generate deterministic, unique same-region 2-sentence Vashantor train rows with strict anti-leakage."""
    if target_count <= 0:
        return [], {"added": 0, "by_region": {}}
    rng = random.Random(seed)
    bn_by_reg: dict[str, list[dict]] = {}
    bl_by_reg: dict[str, list[dict]] = {}
    seen_bn: set[tuple[str, str]] = set()
    seen_bl: set[tuple[str, str]] = set()
    for r in train_rows:
        if r.get("mode") != MODE_DIALECT:
            continue
        reg = str(r.get("region") or "").strip()
        src_tag = str(r.get("source") or "")
        if not reg:
            continue
        if src_tag in ("vashantor_bn", "vashantor_bn_up") and (reg, r["src"]) not in seen_bn:
            seen_bn.add((reg, r["src"]))
            bn_by_reg.setdefault(reg, []).append({**r, "source": "vashantor_bn", "region": reg})
        elif src_tag in ("vashantor_bl", "vashantor_bl_up") and (reg, r["src"]) not in seen_bl:
            seen_bl.add((reg, r["src"]))
            bl_by_reg.setdefault(reg, []).append({**r, "source": "vashantor_bl", "region": reg})

    # Scrub component sentences first so no heldout/blocklisted sentence enters any pair
    held = list(heldout_rows or [])
    use_scrub = bool(held) or (blocklist_path is not None and Path(blocklist_path).is_file())
    if use_scrub:
        for reg in sorted(bn_by_reg):
            bn_by_reg[reg], _ = filter_leaked_train_rows(bn_by_reg[reg], held, blocklist_path=blocklist_path)
        for reg in sorted(bl_by_reg):
            bl_by_reg[reg], _ = filter_leaked_train_rows(bl_by_reg[reg], held, blocklist_path=blocklist_path)

    avail_regs = sorted(reg for reg in set(bn_by_reg) | set(bl_by_reg) if len(bn_by_reg.get(reg, ())) >= 2 or len(bl_by_reg.get(reg, ())) >= 2)
    if not avail_regs:
        return [], {"added": 0, "by_region": {}}

    w_sum = sum(_VASH_CONCAT2_REGION_SHARE.get(reg, 1.0 / len(avail_regs)) for reg in avail_regs)
    quotas = {reg: int(target_count * _VASH_CONCAT2_REGION_SHARE.get(reg, 1.0 / len(avail_regs)) / max(w_sum, 1e-9)) for reg in avail_regs}
    rem = target_count - sum(quotas.values())
    for reg in avail_regs[:rem]:
        quotas[reg] += 1

    out_rows: list[dict] = []
    by_region: Counter[str] = Counter()
    seen_comb: set[tuple[str, str]] = set()

    for reg in avail_regs:
        q_reg = quotas[reg]
        bn_pool = sorted(bn_by_reg.get(reg, ()), key=lambda x: (x["src"], x["tgt"]))
        bl_pool = sorted(bl_by_reg.get(reg, ()), key=lambda x: (x["src"], x["tgt"]))
        q_bl = int(round(q_reg * bl_fraction)) if len(bl_pool) >= 2 else 0
        q_bn = q_reg - q_bl if len(bn_pool) >= 2 else 0
        if len(bn_pool) < 2 and len(bl_pool) >= 2:
            q_bl = q_reg

        for pool, quota, src_tag, is_bl in ((bn_pool, q_bn, "vashantor_bn_concat2", False), (bl_pool, q_bl, "vashantor_bl_concat2", True)):
            if quota <= 0 or len(pool) < 2:
                continue
            n = len(pool)
            added_here = 0
            if n * (n - 1) <= quota * 4:
                pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
                rng.shuffle(pairs)
                pair_iter = iter(pairs)
                max_tries = len(pairs)
            else:
                pair_iter = None
                max_tries = max(quota * 20, 2000)

            used_idx: set[tuple[int, int]] = set()
            for _ in range(max_tries):
                if added_here >= quota:
                    break
                if pair_iter is not None:
                    i, j = next(pair_iter)
                else:
                    i = rng.randrange(n)
                    j = rng.randrange(n - 1)
                    if j >= i:
                        j += 1
                    if (i, j) in used_idx:
                        continue
                    used_idx.add((i, j))
                r1, r2 = pool[i], pool[j]
                if r1["src"] == r2["src"]:
                    continue
                bn1, en1 = _parse_dialect_target(r1["tgt"], reg)
                bn2, en2 = _parse_dialect_target(r2["tgt"], reg)
                if not bn1 or not bn2 or bn1 == bn2:
                    continue
                if is_bl or r1["src"].endswith(("।", "?", "!", ".")):
                    comb_src = normalize_input(f"{r1['src']} {r2['src']}")
                elif rng.random() < 0.5:
                    comb_src = normalize_input(f"{r1['src']}। {r2['src']}")
                else:
                    comb_src = normalize_input(f"{r1['src']} {r2['src']}")
                if not comb_src or len(comb_src) > max_src_chars or (reg, comb_src) in seen_comb:
                    continue
                comb_bn = normalize_input(_join_sentence_pair(bn1, bn2, "।", ("।", "?", "!")))
                if en1 and en2:
                    comb_en = normalize_input(_join_sentence_pair(en1, en2, ".", (".", "?", "!")))
                    comb_tgt = f"[{reg}] {comb_bn} | {comb_en}"
                else:
                    comb_tgt = f"[{reg}] {comb_bn}"
                if len(comb_tgt) > max_tgt_chars:
                    continue
                seen_comb.add((reg, comb_src))
                out_rows.append({"mode": MODE_DIALECT, "src": comb_src, "tgt": comb_tgt, "source": src_tag, "region": reg})
                added_here += 1
                by_region[reg] += 1

    post_scrub = {"exact_dropped": 0, "blocklist_dropped": 0, "near_dup_dropped": 0}
    leak_violations = 0
    if use_scrub and out_rows:
        out_rows, post_scrub = filter_leaked_train_rows(out_rows, held, blocklist_path=blocklist_path)
        if verify_zero_leakage:
            audit = assert_zero_leakage(out_rows, held, blocklist_path=blocklist_path)
            leak_violations = int(audit["violations"])
    return out_rows, {
        "added": len(out_rows),
        "by_region": dict(Counter(r["region"] for r in out_rows)),
        "scrub": post_scrub,
        "leakage_violations": leak_violations,
    }


def assert_no_split_overlap(name: str, split_sets: dict[str, set]) -> None:
    """Fail loudly if any item leaks across train, validation, or test splits."""
    for i, a in enumerate(_SPLITS):
        for b in _SPLITS[i + 1 :]:
            if overlap := (split_sets.get(a, set()) & split_sets.get(b, set())):
                raise ValueError(f"Split overlap in {name} between {a} and {b}: {len(overlap)} shared items (sample={next(iter(overlap))!r})")


def corrupt_bangla_sentence(text: str, rng: random.Random) -> str | None:
    """Create a realistic noisy ASR / typing variant of a clean Bengali (or BN+EN mixed) sentence."""
    out, changed = text, False
    if out.endswith(("।", "?")) and rng.random() < 0.55:
        out, changed = out[:-1], True
    cands = [p for p in _ASR_CONFUSIONS if p[0] in out]
    if cands:
        good, bad = rng.choice(cands)
        out, changed = out.replace(good, bad, 1), True
    ops = [p for p in _ORTHO_SWAPS if p[0] in out]
    if "শ" in out and rng.random() < 0.45:
        ops.append(("শ", "স"))
    if ops and (not changed or rng.random() < 0.65):
        rng.shuffle(ops)
        for a, b in ops[: rng.randint(1, 2)]:
            out, changed = out.replace(a, b, 1), True
    return out if changed and out != text else None


def _load_broad_english_vocab(seed_words: tuple[str, ...], banglish_blocklist: set[str], cache_path: Path | None = None) -> list[str]:
    """Expand English <mix> vocabulary deterministically from flan-t5-small's SentencePiece vocab (Apache-2.0)."""
    words = {w.lower() for w in seed_words}
    if cache_path is not None and cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            w = line.strip()
            if w and w not in banglish_blocklist:
                words.add(w)
        return sorted(words)
    from transformers import AutoTokenizer
    raw_vocab: list[str] = []
    for piece in sorted(AutoTokenizer.from_pretrained("google/flan-t5-small").get_vocab()):
        w = piece[1:] if piece.startswith("\u2581") else ""
        if 3 <= len(w) <= 13 and w.isascii() and w.isalpha() and w.islower():
            raw_vocab.append(w)
            if w not in banglish_blocklist:
                words.add(w)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("\n".join(sorted(set(raw_vocab))) + "\n", encoding="utf-8")
    return sorted(words)


def _cap_en_token(sent: str, rng: random.Random) -> str:
    toks = sent.split()
    for i, tk in enumerate(toks):
        if tk.isascii() and tk.isalpha() and len(tk) >= 3:
            toks[i] = tk.capitalize() if rng.random() < 0.7 else tk.upper()
            break
    return " ".join(toks)


def _load_json_line(line: str) -> dict | None:
    if not line.strip():
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def build_datasets(
    work_dir: Path,
    out_dir: Path,
    seed: int = 20261205,
    skip_indictts: bool = False,
    *,
    vash_region_upsample: dict[str, tuple[int, int]] | None = None,
    vash_concat2_count: int = 0,
) -> dict:
    from huggingface_hub import snapshot_download

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    mk = lambda: {sp: [] for sp in _SPLITS}
    splits, tlit_pool, vash_pool, word_pairs, mix_clean = mk(), mk(), mk(), mk(), mk()
    stats: dict = {"deleaked": {}}
    dl = lambda repo, sub, **kw: (assert_registered_source(repo), Path(snapshot_download(repo, repo_type="dataset", local_dir=str(work_dir / sub), **kw)))[1]
    add = lambda sp, mode, src, tgt, source, **kw: splits[sp].append({"mode": mode, "src": src, "tgt": tgt, "source": source, **kw})

    def _deleak_dict(name: str, by_sp: dict[str, list], key_fn):
        test_k = {key_fn(x) for x in by_sp["test"]}
        val_before = len(by_sp["validation"])
        by_sp["validation"] = [x for x in by_sp["validation"] if key_fn(x) not in test_k]
        held_k = test_k | {key_fn(x) for x in by_sp["validation"]}
        tr_before = len(by_sp["train"])
        by_sp["train"] = [x for x in by_sp["train"] if key_fn(x) not in held_k]
        stats["deleaked"][name] = {"train": tr_before - len(by_sp["train"]), "validation": val_before - len(by_sp["validation"])}
        assert_no_split_overlap(name, {sp: {key_fn(x) for x in by_sp[sp]} for sp in _SPLITS})

    # 1. BanglaTLit (MIT)
    tlit_dir = dl("aplycaebous/BanglaTLit", "banglatlit")
    for sp, fn in (("train", "BanglaTLit_train.csv"), ("validation", "BanglaTLiT_val.csv"), ("test", "BanglaTLiT_test.csv")):
        with (tlit_dir / fn).open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                src, tgt = normalize_input(row.get("text_transliterated", "")), normalize_input(row.get("text_bengali", ""))
                if src and tgt and len(src) <= 220 and len(tgt) <= 220:
                    tlit_pool[sp].append((src, tgt))
    _deleak_dict("banglatlit", tlit_pool, lambda p: p[0].lower())
    for sp in _SPLITS:
        for src, tgt in tlit_pool[sp]:
            add(sp, MODE_BN, src, tgt, "banglatlit")
    stats["banglatlit"] = {sp: len(tlit_pool[sp]) for sp in _SPLITS}

    # 2. Vashantor / Bangla Dialect Normalization (Apache-2.0)
    vash_dir = dl("zmsali/bangla-dialect-normalization", "vashantor")
    vash_raw = mk()
    for sp in _SPLITS:
        for r in filter(None, map(_load_json_line, (vash_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines())):
            reg = r["region"].strip()
            std_bn, std_en, std_bl, dia_bn, dia_bl = (normalize_input(r[k]) for k in ("standard_bangla", "english", "standard_banglish", "dialect_bangla", "dialect_banglish"))
            if std_bn and dia_bn:
                vash_raw[sp].append((reg, std_bn, std_en, std_bl, dia_bn, dia_bl))
    _deleak_dict("vashantor", vash_raw, lambda x: (x[0], x[4]))
    upsample_map = vash_region_upsample if vash_region_upsample is not None else _VASH_REGION_UPSAMPLE
    for sp in _SPLITS:
        for reg, std_bn, std_en, std_bl, dia_bn, dia_bl in vash_raw[sp]:
            vash_pool[sp].append(std_bn)
            tgt = f"[{reg}] {std_bn} | {std_en}" if std_en else f"[{reg}] {std_bn}"
            n_bn, n_bl = upsample_map.get(reg, (6, 4)) if sp == "train" else (1, 1)
            for k in range(n_bn):
                add(sp, MODE_DIALECT, dia_bn, tgt, "vashantor_bn" if k == 0 else "vashantor_bn_up", region=reg)
            for k in range(n_bl if dia_bl else 0):
                add(sp, MODE_DIALECT, dia_bl, tgt, "vashantor_bl" if k == 0 else "vashantor_bl_up", region=reg)
            if sp == "train" and std_bl:
                add(sp, MODE_BN, std_bl, std_bn, "vashantor_std_bn")
    stats["vashantor"] = {sp: len(vash_pool[sp]) for sp in _SPLITS}

    # 3. AI4Bharat Aksharantar Bengali (CC-BY-4.0)
    aksh_zip = work_dir / "aksharantar_ben.zip"
    if not aksh_zip.exists():
        assert_registered_source("ai4bharat/Aksharantar")
        aksh_zip.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/ben.zip", aksh_zip)
    with zipfile.ZipFile(aksh_zip) as zf:
        for zname in (z for z in zf.namelist() if z.endswith(".json")):
            sp = "test" if "test" in zname else ("validation" if "valid" in zname else "train")
            with zf.open(zname) as f:
                for obj in filter(None, map(_load_json_line, io.TextIOWrapper(f, encoding="utf-8", errors="replace"))):
                    if not filter_aksharantar_row(obj):
                        continue
                    en_w, bn_w = normalize_input(obj.get("english word", "")), normalize_input(obj.get("native word", ""))
                    if en_w and bn_w and en_w.isascii() and len(en_w) <= 32:
                        word_pairs[sp].append((en_w, bn_w))
    _deleak_dict("aksharantar", word_pairs, lambda p: p[0].lower())
    stats["aksharantar"] = {}
    for sp, cap_s, cap_p in (("train", 25000, 25000), ("validation", 1000, 500), ("test", 1500, 500)):
        pool = word_pairs[sp]; rng.shuffle(pool)
        for en_w, bn_w in pool[:cap_s]:
            add(sp, MODE_BN, en_w, bn_w, "aksharantar_word")
        for _ in range(cap_p if len(pool) >= 6 else 0):
            picks = rng.sample(pool, rng.randint(2, 5))
            add(sp, MODE_BN, " ".join(p[0] for p in picks), " ".join(p[1] for p in picks), "aksharantar_phrase")
        stats["aksharantar"][sp] = {"raw_pool": len(pool), "added": min(len(pool), cap_s) + (cap_p if len(pool) >= 6 else 0)}

    # 4. Code-Mixed Bangla + English (<mix>) with split-isolated English vocab
    bl_freq = Counter(t for bl, _ in tlit_pool["train"] for t in bl.lower().split() if t.isascii() and t.isalpha())
    seed_en = {w.lower() for w in _MIX_ENGLISH_WORDS}
    blocklist = {w for w, c in bl_freq.items() if c >= 25 and w not in seed_en} | _BANGLISH_STOP
    core_en = list(dict.fromkeys(_MIX_ENGLISH_WORDS))
    broad_ex = [w for w in _load_broad_english_vocab(_MIX_ENGLISH_WORDS, blocklist, cache_path=work_dir / "flan_t5_en_vocab.txt") if w not in seed_en]
    rng.shuffle(core_en); rng.shuffle(broad_ex)
    s811 = lambda xs: {"train": xs[: int(0.8 * len(xs))], "validation": xs[int(0.8 * len(xs)): int(0.9 * len(xs))], "test": xs[int(0.9 * len(xs)):]}
    core_sp, broad_sp = s811(core_en), s811(broad_ex)
    en_sp = {sp: core_sp[sp] + (broad_sp[sp][:120] if sp == "test" else broad_sp[sp]) for sp in _SPLITS}
    assert_no_split_overlap("mix_english_vocab", {sp: set(en_sp[sp]) for sp in _SPLITS})
    stats["mix_english_vocab"], stats["mix"] = {k: len(v) for k, v in en_sp.items()}, {}
    for sp, n_tmpl, n_inj in (("train", 18000, 32000), ("validation", 400, 600), ("test", 500, 600)):
        ew, ew_c, added = en_sp[sp], core_sp[sp], 0
        for _ in range(n_tmpl):
            if sp == "train":
                w1, w2 = rng.choice(ew_c if rng.random() < 0.25 else ew), rng.choice(ew)
                while w2 == w1: w2 = rng.choice(ew)
            else:
                w1, w2 = rng.sample(ew_c if (rng.random() < 0.5 and len(ew_c) >= 2) else ew, 2)
            t_src, t_tgt = rng.choice(_MIX_TEMPLATES)
            tgt_s = t_tgt.format(w1=w1, w2=w2)
            add(sp, MODE_MIX, t_src.format(w1=w1, w2=w2), tgt_s, "mix_template"); mix_clean[sp].append(tgt_s); added += 1
            if sp == "train" and w1 in _EN_TO_BN_LOAN and w2 in _EN_TO_BN_LOAN and rng.random() < 0.35:
                bn_t = t_tgt.format(w1=_EN_TO_BN_LOAN[w1], w2=_EN_TO_BN_LOAN[w2])
                for a, b in _LOAN_SUFFIX: bn_t = bn_t.replace(a, b)
                add(sp, MODE_BN, t_src.format(w1=w1, w2=w2), bn_t, "bn_loanword_contrast")
        for _ in range(min(n_inj, len(tlit_pool[sp]) * 2)):
            bl_s, bn_s = rng.choice(tlit_pool[sp])
            bl_t, bn_t = bl_s.split(), bn_s.split()
            pick = ew_c if (sp != "train" and rng.random() < 0.5 and ew_c) else ew
            if len(bl_t) < 3 or len(bl_t) != len(bn_t):
                c_src, c_tgt = rng.choice(_MIX_CLAUSES); w1 = rng.choice(pick)
                src_s, tgt_s, src_tag = f"{bl_s} {c_src.format(w=w1)}", f"{bn_s} {c_tgt.format(w=w1)}", "mix_clause"
            else:
                for ix in rng.sample(range(len(bl_t)), min(rng.randint(1, 2), len(bl_t))):
                    bl_t[ix] = bn_t[ix] = rng.choice(pick)
                src_s, tgt_s, src_tag = " ".join(bl_t), " ".join(bn_t), "mix_inline"
            add(sp, MODE_MIX, src_s, tgt_s, src_tag); mix_clean[sp].append(tgt_s); added += 1
        stats["mix"][sp] = added

    # 5. Formal Bengali Studio Sentences (IndicTTS_Bengali STRICTLY train-split only via split_of!)
    formal_train: list[str] = []
    if not skip_indictts:
        import pyarrow as pa
        import pyarrow.parquet as pq
        seen: set[str] = set()
        for shard in sorted((dl("SPRINGLab/IndicTTS_Bengali", "indictts_text", allow_patterns=["data/*.parquet"]) / "data").glob("*.parquet")):
            tbl = pq.read_table(shard, columns=["text"])
            for raw_t in tbl.column("text").to_pylist():
                t = normalize_input(str(raw_t or ""))
                if not t or len(t) > 200 or t in seen:
                    continue
                if indictts_split_of(voice_normalize_bangla(t), 40, 40) != "train":
                    continue
                seen.add(t)
                formal_train.append(t if t.endswith(("।", "?", "!")) else t + "।")
            del tbl
            pa.default_memory_pool().release_unused()
        stats["indictts_formal_bn"] = {"train_sentences": len(formal_train)}
    else:
        stats["indictts_formal_bn"] = {"skipped": "explicit --skip-indictts"}

    # 6. Noisy ASR / Spelling / Homophone Repair (<fix>) with 45% clean-identity preservation on train
    stats["fix"] = {}
    fix_clean_pools = mk()
    for sp, cap in (("train", 80000), ("validation", 900), ("test", 1100)):
        std_s = [s if s.endswith(("।", "?", "!")) else s + "।" for s in vash_pool[sp]]
        mix_cap = [s for ms in mix_clean[sp][: max(300, cap // 3)] for s in ((ms, _cap_en_token(ms, rng)) if (sp == "train" and rng.random() < 0.35) else (ms,))]
        fix_clean_pools[sp] = [bn for _, bn in tlit_pool[sp]] + std_s + (formal_train if sp == "train" else []) + mix_cap
    _deleak_dict("fix_clean", fix_clean_pools, lambda s: s)
    for sp, cap in (("train", 80000), ("validation", 900), ("test", 1100)):
        clean = fix_clean_pools[sp]; rng.shuffle(clean); added = 0
        id_prob = 0.45 if sp == "train" else 0.25
        for sent in clean:
            if added >= cap: break
            noisy = corrupt_bangla_sentence(sent, rng)
            if noisy:
                add(sp, MODE_FIX, noisy, sent, "fix_asr"); added += 1
                if rng.random() < id_prob and added < cap:
                    add(sp, MODE_FIX, sent, sent, "fix_identity"); added += 1
            elif sp == "train" and rng.random() < id_prob and added < cap:
                add(sp, MODE_FIX, sent, sent, "fix_identity_clean"); added += 1
        stats["fix"][sp] = added

    # Scrub any upstream cross-split exact/MinHash/blocklist near-duplicates from train, then assert 0 violations
    heldout_all = splits["validation"] + splits["test"]
    if vash_concat2_count > 0:
        concat_rows, stats["vashantor_concat2"] = build_vashantor_2sent_concat_rows(
            splits["train"],
            target_count=vash_concat2_count,
            seed=seed + 23,
            heldout_rows=heldout_all,
            blocklist_path=DEFAULT_BLOCKLIST,
            verify_zero_leakage=True,
        )
        splits["train"].extend(concat_rows)
    splits["train"], stats["leakage_scrub"] = filter_leaked_train_rows(
        splits["train"], heldout_all, blocklist_path=DEFAULT_BLOCKLIST,
    )
    stats["leakage_audit"] = assert_zero_leakage(
        splits["train"],
        heldout_all,
        audit_path=out_dir / "leakage_audit.json",
    )
    totals = {}
    for sp in _SPLITS:
        rows = splits[sp]; rng.shuffle(rows)
        (out_dir / f"{sp}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        totals[sp] = len(rows)
    summary = {"totals": totals, "sources": stats}
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261205)
    p.add_argument("--skip-indictts", action="store_true", help="Explicitly skip IndicTTS formal sentences (for offline tests)")
    args = p.parse_args(); build_datasets(args.work_dir, args.output, args.seed, skip_indictts=args.skip_indictts)


if __name__ == "__main__":
    main()
