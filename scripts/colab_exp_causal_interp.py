#!/usr/bin/env python3
"""EXP-INTERP-002: Causal Mechanistic Interpretability, Universal Transformer ACT, Roofline & PTQ Suite.

Top-level imports remain strictly Python stdlib; lazy runtime and _train_core imports stay inside functions.
"""

from __future__ import annotations

import argparse
from array import array as std_array
from collections import defaultdict
import csv, hashlib, importlib.util, json, math, os, platform, random, re, statistics, sys, time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/content/shobdo/repo") if Path("/content/shobdo/repo").is_dir() else Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPERIMENT_ID, SCHEMA_VERSION, OUTPUT_FILENAME = "EXP-INTERP-002", 2, "causal_interp_v2.json"
ALL_EXPERIMENTS: tuple[str, ...] = ("act", "patching", "roofline", "ptq")
SENSE_10_MODES: tuple[str, ...] = ("<punct>", "<norm>", "<g2p>", "<roman>", "<fix>", "<bn>", "<mix>", "<dialect>", "<register>", "<en>")
BANGLA_REGIONS: tuple[str, ...] = ("Barishal", "Chittagong", "Mymensingh", "Noakhali", "Sylhet")
PTQ_MODULES: tuple[str, ...] = ("attention", "ffn", "conv", "dsp_vocoder", "embedding", "output_head", "norm")

SHIPPED_SHARDS: tuple[dict[str, str], ...] = tuple(
    {"id": sid, "family": fam, "label": lbl, "filename": fn, "quant_strategy": qs}
    for sid, fam, lbl, fn, qs in (
        ("voice_v2_lite", "voice", "Voice v2 Lite", "shobdo-voice-v2-lite-int8.onnx", "safe_int8_fp32_dsp"),
        ("voice_v2_pro", "voice", "Voice v2 Pro-A", "shobdo-voice-v2-pro-int8.onnx", "safe_int8_fp32_dsp"),
        ("sense_v2_encoder", "sense", "Sense v2 Enc", "shobdo-sense-encoder-int8.onnx", "pure_int8_looped"),
        ("sense_v2_decoder", "sense", "Sense v2 Dec", "shobdo-sense-decoder-int8.onnx", "pure_int8_tied_emb"),
        ("ear_v14_fc22", "ear", "Ear v1.4 FC22", "shobdo-ear-fc22-int8.onnx", "selective_int8_causal"),
        ("read_v21_det", "read", "Read v2.1 Det", "shobdo-read-det-int8.onnx", "fp32_dbnet_lite"),
        ("read_v21_rec", "read", "Read v2.1 Rec", "shobdo-read-rec-int8.onnx", "selective_int8_svtr_lcnet"),
    )
)
ROOFLINE_ENGINES: tuple[str, ...] = ("voice_v2_lite", "voice_v2_pro", "sense_v2_10mode", "ear_v14_320ms", "read_v21_page")
VOICE_ROOFLINE_PROBES: tuple[str, ...] = (
    "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।", "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
    "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।", "ড. মো. করিমের জ্বর ৯৮.৬°F।",
)

BUILTIN_SENSE_MODE_PROBES: dict[str, tuple[tuple[str, str], ...]] = {
    "<punct>": (("আমি কাল ঢাকা যাব তুমি কি যাবে", "আমি কাল ঢাকা যাব। তুমি কি যাবে?"), ("আজ আকাশে অনেক মেঘ জমেছে বৃষ্টি হতে পারে", "আজ আকাশে অনেক মেঘ জমেছে, বৃষ্টি হতে পারে।"), ("রবীন্দ্রনাথ ঠাকুর বাংলা সাহিত্যের অন্যতম শ্রেষ্ঠ কবি", "রবীন্দ্রনাথ ঠাকুর বাংলা সাহিত্যের অন্যতম শ্রেষ্ঠ কবি।"), ("তুমি কখন বাড়ি ফিরবে আমাকে জানিও", "তুমি কখন বাড়ি ফিরবে, আমাকে জানিও।"), ("বাংলাদেশের রাজধানী ঢাকা এবং এটি বুড়িগঙ্গা নদীর তীরে অবস্থিত", "বাংলাদেশের রাজধানী ঢাকা এবং এটি বুড়িগঙ্গা নদীর তীরে অবস্থিত।"), ("সকালে ঘুম থেকে উঠে আমি চা খাই তারপর অফিসে যাই", "সকালে ঘুম থেকে উঠে আমি চা খাই, তারপর অফিসে যাই।"), ("কী সুন্দর দৃশ্য দেখে মন ভরে গেল", "কী সুন্দর দৃশ্য! দেখে মন ভরে গেল।"), ("আমরা সবাই মিলে বইমেলায় ঘুরতে গিয়েছিলাম", "আমরা সবাই মিলে বইমেলায় ঘুরতে গিয়েছিলাম।")),
    "<norm>": (("আজকে খরচ হয়েছে ৳১,২৫০ টাকা।", "আজকে খরচ হয়েছে এক হাজার দুইশো পঞ্চাশ টাকা।"), ("তার জন্ম ১৯৯৫ সালে ঢাকায়।", "তার জন্ম উনিশশো পঁচানব্বই সালে ঢাকায়।"), ("ড. করিমের জ্বর ৯৮.৬ ডিগ্রি।", "ডক্টর করিমের জ্বর আটানব্বই দশমিক ছয় ডিগ্রি।"), ("সকাল ৮:৩০ টায় মিটিং শুরু হবে।", "সকাল আটটা ত্রিশ টায় মিটিং শুরু হবে।"), ("বইটির দাম ৩৫০ টাকা মাত্র।", "বইটির দাম তিনশো পঞ্চাশ টাকা মাত্র।"), ("পরীক্ষায় সে ৯৫% নম্বর পেয়েছে।", "পরীক্ষায় সে পঁচানব্বই শতাংশ নম্বর পেয়েছে।"), ("আমাদের স্কুলে ৫০০ জন ছাত্রছাত্রী আছে।", "আমাদের স্কুলে পাঁচশো জন ছাত্রছাত্রী আছে।"), ("ট্রেনটি বিকাল ৪:১৫ টায় ছাড়বে।", "ট্রেনটি বিকাল চারটা পনেরো টায় ছাড়বে।")),
    "<g2p>": (("বিজ্ঞান ও শিক্ষা", "biggan o Sikkha"), ("আমি বাংলায় গান গাই", "ami baNlay gan gai"), ("আকাশে চাঁদ উঠেছে", "akaSe ca~d uqhece"), ("বাংলাদেশের রাজধানী ঢাকা", "baNladeSer rajdhani qhaka"), ("সকালে বৃষ্টি হচ্ছে", "SOkale briSqi hocce"), ("পদ্মা নদীর তীরে", "pOdda nodir tire"), ("কবিতা আর গল্প", "kobita ar gOlpo"), ("নতুন বছরের শুভেচ্ছা", "notun bOcorer Subhecca")),
    "<roman>": (("আমি বাংলায় গান গাই।", "ami banglay gan gai."), ("তুমি কেমন আছো?", "tumi kemon acho?"), ("বাংলাদেশ আমার প্রিয় দেশ।", "bangladesh amar priyo desh."), ("আজকে অনেক গরম পড়েছে।", "ajke onek gorom poreche."), ("আমরা কাল স্কুলে যাব।", "amra kal skule jabo."), ("বই পড়া আমার খুব ভালো লাগে।", "boi pora amar khub bhalo lage."), ("সকালে সূর্য পূর্ব দিকে ওঠে।", "sokale surjo purbo dike othe."), ("আমার বন্ধুর নাম রাহুল।", "amar bondhur nam rahul.")),
    "<fix>": (("আমি আজ সকালে বারি যাব।", "আমি আজ সকালে বাড়ি যাব।"), ("আকাস অনেক পরিস্কার আজকে।", "আকাশ অনেক পরিষ্কার আজকে।"), ("আমি পরিক্ষা দিয়ে বাসায় ফিরেছি।", "আমি পরীক্ষা দিয়ে বাসায় ফিরেছি।"), ("ব্রিস্টি পরলে রাস্তা ভিজা হয়ে যায়।", "বৃষ্টি পড়লে রাস্তা ভেজা হয়ে যায়।"), ("ধন্নবাদ আপনাকে অনেক সাহায্য করার জন্য।", "ধন্যবাদ আপনাকে অনেক সাহায্য করার জন্য।"), ("নদির পানি আজ খুব বর হয়ে গেছে।", "নদীর পানি আজ খুব বড় হয়ে গেছে।"), ("কাটা ফুটে আমার পায়ে ব্যথা করছে।", "কাঁটা ফুটে আমার পায়ে ব্যথা করছে।"), ("আমাদের সরির সুস্থ রাখা খুব জরুরি।", "আমাদের শরীর সুস্থ রাখা খুব জরুরি।")),
    "<bn>": (("ami banglay gan gai", "আমি বাংলায় গান গাই"), ("tumi kemon acho ajke?", "তুমি কেমন আছো আজকে?"), ("amader desher nam bangladesh", "আমাদের দেশের নাম বাংলাদেশ"), ("kal sokale ami dhaka jabo", "কাল সকালে আমি ঢাকা যাব"), ("bairer abohawa aj khub sundor", "বাইরের আবহাওয়া আজ খুব সুন্দর"), ("amar khub khida legeche ekhon", "আমার খুব খিদা লেগেছে এখন"), ("boi pora khub bhalo obhyas", "বই পড়া খুব ভালো অভ্যাস"), ("ratre chad onek alo dey", "রাতে চাঁদ অনেক আলো দেয়")),
    "<mix>": (("kal amar office e meeting ache", "কাল আমার office-এ meeting আছে।"), ("tumi email ta check kore confirm koro", "তুমি email-টা check করে confirm করো।"), ("amar laptop er battery charge shesh hoye geche", "আমার laptop-এর battery charge শেষ হয়ে গেছে।"), ("amader project er deadline kal sokale", "আমাদের project-এর deadline কাল সকালে।"), ("please file ta drive e upload kore link share koro", "Please file-টা drive-এ upload করে link share করো।"), ("aj traffic onek beshi tai train miss hoyeche", "আজ traffic অনেক বেশি তাই train miss হয়েছে।"), ("doctor hospital e patient er report check korchen", "Doctor hospital-এ patient-এর report check করছেন।"), ("notun app update download kore install koro", "নতুন app update download করে install করো।")),
    "<dialect>": (("তোর নাম কিতা?", "[Sylhet] তোমার নাম কী? | What is your name?"), ("আঁই ভাত খাইয়ুম।", "[Chittagong] আমি ভাত খাব। | I will eat rice."), ("আঁই বাজারত যাইতাম।", "[Noakhali] আমি বাজারে যাব। | I will go to the market."), ("মুই এহন বাড়ি যামু।", "[Barishal] আমি এখন বাড়ি যাব। | I will go home now."), ("তুই কই যাইতাছস?", "[Mymensingh] তুমি কোথায় যাচ্ছ? | Where are you going?"), ("আঁর বাড়ি সিলেটত।", "[Sylhet] আমার বাড়ি সিলেটে। | My home is in Sylhet."), ("তুঁই কেন আছো?", "[Chittagong] তুমি কেমন আছো? | How are you?"), ("মোগো বাড়ি বরিশালে।", "[Barishal] আমাদের বাড়ি বরিশালে। | Our home is in Barishal.")),
    "<register>": (("তাহারা বিদ্যালয়ে যাইতেছে।", "তারা বিদ্যালয়ে যাচ্ছে।"), ("আমি তাহাকে একটি পুস্তক দিয়াছিলাম।", "আমি তাকে একটি বই দিয়েছিলাম।"), ("সে প্রতিদিন প্রভাতে নদী তীরে ভ্রমণ করিত।", "সে প্রতিদিন সকালে নদীর তীরে ঘুরত।"), ("আমরা সকলেই দেশের উন্নতির জন্য কার্য করিব।", "আমরা সবাই দেশের উন্নতির জন্য কাজ করব।"), ("তাহার মাতা তাহাকে আহার করিতে ডাকিলেন।", "তার মা তাকে খেতে ডাকলেন।"), ("বালকটি দ্রুতগতিতে গৃহের দিকে দৌড়াইয়া গেল।", "ছেলেটি দ্রুত ঘরের দিকে দৌড়ে গেল।"), ("তিনি আমাদিগকে উত্তম উপদেশ প্রদান করিলেন।", "তিনি আমাদের ভালো উপদেশ দিলেন।"), ("আকাশে মেঘ দেখিয়া কৃষকেরা আনন্দিত হইল।", "আকাশে মেঘ দেখে কৃষকেরা খুশি হলো।")),
    "<en>": (("আমি বাংলায় গান গাই।", "I sing songs in Bengali."), ("বাংলাদেশের রাজধানী ঢাকা।", "Dhaka is the capital of Bangladesh."), ("আজকে আকাশে অনেক মেঘ জমেছে।", "Many clouds have gathered in the sky today."), ("সে প্রতিদিন সকালে বই পড়ে।", "He reads books every morning."), ("আমরা কাল বাজারে যাব।", "We will go to the market tomorrow."), ("নদীর পানি খুব পরিষ্কার।", "The water of the river is very clean."), ("তুমি কখন বাড়ি ফিরবে?", "When will you return home?"), ("শিক্ষা জাতির মেরুদণ্ড।", "Education is the backbone of a nation.")),
}

BUILTIN_DIALECT_PARALLEL_GROUPS: tuple[dict[str, Any], ...] = (
    {"meaning_id": "m0_name_question", "standard_bangla": "তোমার নাম কী?", "english": "What is your name?", "regions": {"Barishal": "তোমার নাম কি?", "Chittagong": "তুঁয়ার নাম কিয়া?", "Mymensingh": "তোর নাম কিবা?", "Noakhali": "তোর নাম কিতা রে?", "Sylhet": "তোর নাম কিতা?"}},
    {"meaning_id": "m1_go_home", "standard_bangla": "আমি এখন বাড়ি যাব।", "english": "I will go home now.", "regions": {"Barishal": "মুই এহন বাড়ি যামু।", "Chittagong": "আঁই এহন বাড়িত যাইয়ুম।", "Mymensingh": "আমি এহন বাড়ি যাইবাম।", "Noakhali": "আঁই এহন বাড়িত যাইতাম।", "Sylhet": "আমি অখন বাড়িত যাইমু।"}},
    {"meaning_id": "m2_eat_rice", "standard_bangla": "আমি ভাত খেয়েছি।", "english": "I have eaten rice.", "regions": {"Barishal": "মুই ভাত খাইছি।", "Chittagong": "আঁই ভাত খাইয়ি।", "Mymensingh": "আমি ভাত খাইছি গো।", "Noakhali": "আঁই ভাত খাইছি।", "Sylhet": "আমি ভাত খাইলাইছি।"}},
    {"meaning_id": "m3_how_are_you", "standard_bangla": "তুমি কেমন আছো?", "english": "How are you?", "regions": {"Barishal": "তুই কেমুন আছোস?", "Chittagong": "তুঁই কেন আছো?", "Mymensingh": "তুমি কিবা আছো?", "Noakhali": "তুই কেনে আছো?", "Sylhet": "তুমি কিরকম আছো?"}},
    {"meaning_id": "m4_where_going", "standard_bangla": "তুমি কোথায় যাচ্ছ?", "english": "Where are you going?", "regions": {"Barishal": "তুই কোম্মে যাও?", "Chittagong": "তুঁই হন্ডে যার?", "Mymensingh": "তুই কই যাইতাছস?", "Noakhali": "তুই কোন্ডে যাইতাছো?", "Sylhet": "তুমি কই যাইরায়?"}},
    {"meaning_id": "m5_very_good", "standard_bangla": "এই খাবারটা খুব ভালো।", "english": "This food is very good.", "regions": {"Barishal": "হেই খাবারডা মেলা ভালো।", "Chittagong": "এই খানাডা বেজায় গম।", "Mymensingh": "এই খাওনটা খুব ভালা।", "Noakhali": "এই খানাডা বহুত ভালা।", "Sylhet": "ই খাওয়াটা খুব বালা।"}},
)
_REG_PREFIX_RE = re.compile(r"^\[([A-Za-z]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$")


def normalize_bn_text(text: str) -> str:
    from scripts._train_core import normalize_bn_nfc
    return normalize_bn_nfc(text)


def edit_distance(a: str | list[str], b: str | list[str]) -> int:
    from scripts._train_core import edit_distance_seq
    return edit_distance_seq(a, b)


def compute_cer_and_exact(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    if len(refs) != len(hyps):
        raise ValueError(f"Mismatched ref/hyp lengths: {len(refs)} vs {len(hyps)}")
    if not refs:
        return {"n": 0, "cer_pct": 0.0, "exact_pct": 0.0}
    ced = ctot = exact = 0
    for r, h in zip(refs, hyps):
        nr, nh = normalize_bn_text(r), normalize_bn_text(h)
        exact += int(nr == nh); rc, hc = nr.replace(" ", ""), nh.replace(" ", ""); ced += edit_distance(rc, hc); ctot += max(len(rc), 1)
    return {"n": len(refs), "cer_pct": round(100.0 * ced / max(ctot, 1), 2), "exact_pct": round(100.0 * exact / len(refs), 2)}


def extract_region_tag(text: str) -> str:
    m = _REG_PREFIX_RE.match(normalize_bn_text(text))
    return m.group(1) if m else ""


def parse_onnx_graph_topology_py(onnx_path: Path, *, extract_raw: bool = False) -> dict[str, Any]:
    from scripts._train_core import pb_parse_onnx_graph
    return pb_parse_onnx_graph(onnx_path, extract_raw=extract_raw)


def _backward_reachable_nodes(nodes: list[dict[str, Any]], init_names: set[str], graph_inputs: set[str], target_outputs: list[str], *, stop_tensors: set[str] | None = None, rewire_from_idx: int | None = None, rewire_map: dict[str, str] | None = None) -> tuple[set[int], set[str]]:
    stops, rmap, out_to_node = stop_tensors or set(), rewire_map or {}, {o: n for n in nodes for o in n["outputs"]}
    visited, boundary, stack = set(), set(), list(target_outputs)
    while stack:
        t = stack.pop()
        if not t or t in init_names:
            continue
        if t in stops or t in graph_inputs or (n := out_to_node.get(t)) is None:
            boundary.add(t); continue
        if (nidx := n["idx"]) in visited:
            continue
        visited.add(nidx)
        stack.extend(rmap.get(inp, inp) if (rewire_from_idx is not None and nidx >= rewire_from_idx) else inp for inp in n["inputs"])
    return visited, boundary


def discover_sense_encoder_loops(encoder_onnx_path: Path, expected_loops: int = 4) -> dict[str, Any]:
    """Discover Loop 1..L hidden-state tensor names & graph surgery anchors in Sense encoder ONNX."""
    topo = parse_onnx_graph_topology_py(encoder_onnx_path, extract_raw=False)
    nodes, init_names, graph_inputs, graph_outputs = topo["nodes"], {t["name"] for t in topo["initializers"]}, set(topo["inputs"]), list(topo["outputs"])
    out_to_node = {o: n for n in nodes for o in n["outputs"]}
    fn_nodes = [n for n in nodes if n["op"] != "Constant" and ("final_norm" in n["name"] or any("final_norm" in i for i in n["inputs"]))]
    fn_pow = next((n for n in fn_nodes if n["op"] == "Pow"), fn_nodes[0] if fn_nodes else None)
    h_last, fn_start_idx = (fn_pow["inputs"][0] if fn_pow and fn_pow["inputs"] else ""), (fn_pow["idx"] if fn_pow else len(nodes))
    fn_scale = next((n for n in fn_nodes if n["op"] == "Mul" and any("final_norm.weight" in i for i in n["inputs"])), None)
    enc_out = mask_unsq = post_fn_add_out = reg_bias = ""
    if fn_scale is not None and fn_scale["outputs"]:
        fn_out = fn_scale["outputs"][0]
        if (mm := next((n for n in nodes if n["op"] == "Mul" and fn_out in n["inputs"]), None)) is not None and mm["outputs"]:
            enc_out = mm["outputs"][0]
            mask_unsq = next((i for i in mm["inputs"] if i != fn_out), "")
            if (pa := next((n for n in nodes if n["idx"] >= fn_start_idx and n["op"] == "Add" and enc_out in n["inputs"] and n["outputs"]), None)) is not None:
                post_fn_add_out, reg_bias = pa["outputs"][0], next((i for i in pa["inputs"] if i != enc_out), "")
    inp_embed = half_inp = residual_bnd = ""
    if (cg := next((n for n in nodes if n["op"] == "Gather" and "char_emb" in " ".join(n["inputs"])), None)) is not None and cg["outputs"]:
        if (ea := next((n for n in nodes if n["op"] == "Add" and cg["outputs"][0] in n["inputs"]), None)) is not None and ea["outputs"]:
            if (em := next((n for n in nodes if n["op"] == "Mul" and ea["outputs"][0] in n["inputs"]), None)) is not None and em["outputs"]:
                inp_embed = em["outputs"][0]
                rm = [n for n in nodes if n["op"] == "Mul" and inp_embed in n["inputs"] and n["idx"] > em["idx"]]
                if rm and rm[0]["outputs"]:
                    half_inp = rm[0]["outputs"][0]
                residual_bnd = inp_embed if len(rm) > 1 else half_inp

    loop_tensors, method = [], "uninitialized"
    if half_inp and h_last:
        chained = []
        for n in nodes:
            if n["op"] == "Add" and half_inp in n["inputs"] and (other := [x for x in n["inputs"] if x != half_inp]) and (prod := out_to_node.get(other[0])) is not None and prod["op"] == "Mul":
                for ci in prod["inputs"]:
                    if (p2 := out_to_node.get(ci)) is not None and p2["op"] != "Constant":
                        chained.append((p2["idx"], ci)); break
        cand = [t for _, t in sorted(chained)] + ([h_last] if h_last not in [t for _, t in chained] else [])
        if len(cand) == expected_loops:
            loop_tensors, method = cand, "residual_injection_chain_plus_final_norm"
    if len(loop_tensors) != expected_loops:
        blk_pat, by_blk = re.compile(r"/blocks\.(\d+)(?:_(\d+))?/Mul_\d+$"), defaultdict(list)
        for n in nodes:
            if (m := blk_pat.search(n["name"])) and n["outputs"] and (not mask_unsq or mask_unsq in n["inputs"]):
                by_blk[int(m.group(1))].append((int(m.group(2)) if m.group(2) is not None else 0, n["idx"], n["outputs"][0]))
        if by_blk:
            per_l = {}
            for l_i, nidx, ot in by_blk[max(by_blk)]:
                if l_i not in per_l or nidx > per_l[l_i][0]:
                    per_l[l_i] = (nidx, ot)
            if len(ordered := [per_l[k][1] for k in sorted(per_l)]) == expected_loops:
                loop_tensors, method = ordered, "last_block_mask_mul_pattern"
    if len(loop_tensors) != expected_loops:
        gen = [hits[-1] for k in range(expected_loops) if (pat := re.compile(rf"(?:^|[/_.-])loop[_.-]?{k}(?:$|[/_.-])", re.I)) and (hits := [n["outputs"][0] for n in nodes if n["outputs"] and (pat.search(n["name"]) or pat.search(n["outputs"][0]))])]
        if len(gen) == expected_loops:
            loop_tensors, method = gen, "generic_loop_name_pattern"
    if len(loop_tensors) != expected_loops:
        raise RuntimeError(f"Failed to discover {expected_loops} loop tensors in {encoder_onnx_path.name}; got {loop_tensors!r}")

    all_outs, aux_excl = [o for n in nodes for o in n["outputs"]] + graph_outputs, ("_quantized", "_scale", "scales", "_zero_point")
    find_aux = lambda kws: next((nm for nm in reversed(all_outs) if any(k in nm.lower() for k in kws) and not any(s in nm for s in aux_excl)), None)
    reg_head, halt_head = find_aux(("region_head", "region_logits")), find_aux(("halt_head", "halt_logits"))
    ee_plan, sf_plan, full_mm = {}, {}, max(sum(1 for n in nodes if n["op"] == "MatMulInteger"), 1)
    for lnum, h_t in enumerate(loop_tensors, start=1):
        rew = {loop_tensors[-1]: h_t} if lnum < expected_loops else {}
        if lnum == 1 and post_fn_add_out and enc_out:
            rew[post_fn_add_out] = enc_out
        ee_vis, ee_b = _backward_reachable_nodes(nodes, init_names, graph_inputs, graph_outputs, rewire_from_idx=fn_start_idx, rewire_map=rew)
        ee_mm = sum(1 for i in ee_vis if nodes[i]["op"] == "MatMulInteger")
        ee_plan[f"loop_{lnum}"] = {"loop": lnum, "tensor_name": h_t, "producer_node_idx": out_to_node[h_t]["idx"] if h_t in out_to_node else -1, "kept_nodes": len(ee_vis), "matmul_integer_ops": ee_mm, "conv_ops": sum(1 for i in ee_vis if nodes[i]["op"] == "Conv"), "actual_matmul_ratio": round(ee_mm / full_mm, 4), "relative_encoder_flops": round(lnum / float(expected_loops), 4), "boundary_inputs": sorted(ee_b)}
        stops = {h_t, residual_bnd} if (lnum < expected_loops and residual_bnd) else {h_t}
        if reg_bias and lnum >= 3:
            stops.add(reg_bias)
        sf_vis, sf_b = _backward_reachable_nodes(nodes, init_names, graph_inputs, graph_outputs, stop_tensors=stops)
        sf_plan[f"from_loop_{lnum}"] = {"patch_loop": lnum, "patched_tensor": h_t, "kept_nodes": len(sf_vis), "matmul_integer_ops": sum(1 for i in sf_vis if nodes[i]["op"] == "MatMulInteger"), "conv_ops": sum(1 for i in sf_vis if nodes[i]["op"] == "Conv"), "boundary_inputs": sorted(sf_b)}
    return {
        "encoder_file": encoder_onnx_path.name, "total_nodes": len(nodes), "total_initializers": len(topo["initializers"]), "discovery_method": method, "num_loops": len(loop_tensors),
        "loop_tensors": loop_tensors, "loop_tensor_map": {f"loop_{i}": t for i, t in enumerate(loop_tensors, start=1)}, "inp_embed_tensor": inp_embed, "half_inp_tensor": half_inp,
        "residual_boundary_tensor": residual_bnd, "reg_bias_tensor": reg_bias, "mask_unsqueeze_tensor": mask_unsq, "enc_out_tensor": enc_out, "final_norm_start_node_idx": fn_start_idx,
        "graph_inputs": topo["inputs"], "cross_kv_outputs": graph_outputs, "aux_heads": {"loop2_region_logits_present": reg_head is not None, "loop2_region_logits_tensor": reg_head, "halt_logits_present": halt_head is not None, "halt_logits_tensor": halt_head, "decoder_step0_region_tokens_available": True},
        "early_exit_plan": ee_plan, "suffix_patching_plan": sf_plan,
    }


def _prune_onnx_model(model: Any, kept_idx: set[int], new_ins: list[Any] | None = None) -> dict[str, int]:
    kept = [n for idx, n in enumerate(model.graph.node) if idx in kept_idx]
    del model.graph.node[:]; model.graph.node.extend(kept)
    if new_ins is not None:
        del model.graph.input[:]; model.graph.input.extend(new_ins)
    del model.graph.value_info[:]
    used = {i for n in model.graph.node for i in n.input} | {o.name for o in model.graph.output}
    ki = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]; model.graph.initializer.extend(ki)
    if new_ins is None and (kins := [vi for vi in model.graph.input if vi.name in used]):
        del model.graph.input[:]; model.graph.input.extend(kins)
    return {"kept_nodes": len(model.graph.node), "kept_initializers": len(model.graph.initializer), "matmul_integer_ops": sum(1 for n in model.graph.node if n.op_type == "MatMulInteger"), "conv_ops": sum(1 for n in model.graph.node if n.op_type == "Conv")}


def _nodes_meta_from_proto(model: Any) -> tuple[list[dict[str, Any]], set[str], dict[str, Any], list[str]]:
    inits = {t.name for t in model.graph.initializer}
    return [{"idx": i, "op": n.op_type, "name": n.name, "inputs": list(n.input), "outputs": list(n.output)} for i, n in enumerate(model.graph.node)], inits, {vi.name: vi for vi in model.graph.input if vi.name not in inits}, [o.name for o in model.graph.output]


def build_early_exit_encoder_onnx(src_onnx: Path, dst_onnx: Path, discovery: dict[str, Any], exit_loop: int) -> dict[str, Any]:
    import onnx
    lt = discovery["loop_tensors"]
    if not (1 <= exit_loop <= len(lt)):
        raise ValueError(f"exit_loop must be in 1..{len(lt)}, got {exit_loop}")
    model, h_t, h_last = onnx.load(str(src_onnx)), lt[exit_loop - 1], lt[-1]
    if exit_loop < len(lt):
        for idx in range(int(discovery["final_norm_start_node_idx"]), len(model.graph.node)):
            node = model.graph.node[idx]
            for j, inp in enumerate(node.input):
                if inp == h_last:
                    node.input[j] = h_t
    nm, inits, orig_ins, g_outs = _nodes_meta_from_proto(model)
    kept, bnd = _backward_reachable_nodes(nm, inits, set(orig_ins), g_outs)
    stats = _prune_onnx_model(model, kept)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True); onnx.save(model, str(dst_onnx))
    return {"exit_loop": exit_loop, "h_tensor": h_t, "path": str(dst_onnx), "inputs": sorted(bnd), **stats}


def build_all_loops_probe_encoder_onnx(src_onnx: Path, dst_onnx: Path, discovery: dict[str, Any], d_model: int = 512) -> dict[str, Any]:
    import onnx
    from onnx import TensorProto, helper
    model = onnx.load(str(src_onnx))
    existing, extra, added = {o.name for o in model.graph.output}, list(discovery["loop_tensors"]), []
    for key in ("inp_embed_tensor", "half_inp_tensor", "enc_out_tensor"):
        if (tname := discovery.get(key) or "") and tname not in extra:
            extra.append(tname)
    if (reg_b := discovery.get("reg_bias_tensor") or "") and reg_b not in existing and reg_b not in extra:
        model.graph.output.append(helper.make_tensor_value_info(reg_b, TensorProto.FLOAT, [1, 1, int(d_model)])); existing.add(reg_b); added.append(reg_b)
    valid_t, aux = {o for n in model.graph.node for o in n.output} | existing, discovery.get("aux_heads") or {}
    for nm, shape in [(n, [1, "src_len", int(d_model)]) for n in extra] + [(aux.get(k) or "", None) for k in ("loop2_region_logits_tensor", "halt_logits_tensor")]:
        if nm and nm in (valid_t if shape is None else {nm}) and nm not in existing and (shape is not None or nm not in extra):
            model.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, shape)); existing.add(nm); added.append(nm)
    kept_vi = [vi for vi in model.graph.value_info if vi.name not in set(added)]
    del model.graph.value_info[:]; model.graph.value_info.extend(kept_vi)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True); onnx.save(model, str(dst_onnx))
    return {"path": str(dst_onnx), "added_outputs": added, "total_outputs": len(model.graph.output)}


def build_patching_suffix_encoder_onnx(src_onnx: Path, dst_onnx: Path, discovery: dict[str, Any], patch_loop: int, d_model: int = 512) -> dict[str, Any]:
    import onnx
    from onnx import TensorProto, helper
    lt = discovery["loop_tensors"]
    if not (1 <= patch_loop <= len(lt)):
        raise ValueError(f"patch_loop must be in 1..{len(lt)}, got {patch_loop}")
    model, h_l = onnx.load(str(src_onnx)), lt[patch_loop - 1]
    res_bnd, reg_b = discovery.get("residual_boundary_tensor") or discovery.get("half_inp_tensor") or "", discovery.get("reg_bias_tensor") or ""
    stops = ({h_l, res_bnd} if (patch_loop < len(lt) and res_bnd) else {h_l}) | ({reg_b} if reg_b and patch_loop >= 3 else set())
    nm, inits, orig_ins, g_outs = _nodes_meta_from_proto(model)
    kept, bnd = _backward_reachable_nodes(nm, inits, set(orig_ins), g_outs, stop_tensors=stops)
    new_ins = [orig_ins[bn] if bn in orig_ins else helper.make_tensor_value_info(bn, TensorProto.FLOAT, [1, 1, int(d_model)] if bn == reg_b else [1, "src_len", int(d_model)]) for bn in sorted(bnd)]
    stats = _prune_onnx_model(model, kept, new_ins=new_ins)
    dst_onnx.parent.mkdir(parents=True, exist_ok=True); onnx.save(model, str(dst_onnx))
    return {"patch_loop": patch_loop, "patched_tensor": h_l, "path": str(dst_onnx), "inputs": sorted(bnd), **stats}


def compute_act_pareto_summary(per_mode_loops: dict[str, dict[str, dict[str, Any]]], *, cer_tolerance_pp: float = 1.0) -> dict[str, Any]:
    per_mode, early, deep, loops, flops, speedups = {}, [], [], [], [], []
    for mode, lmap in per_mode_loops.items():
        if not (entries := sorted(((int(v.get("loop", str(k).replace("loop_", ""))), v) for k, v in lmap.items()), key=lambda x: x[0])):
            continue
        max_l, full_m = entries[-1]
        full_cer, full_ms = float(full_m["cer_pct"]), max(float(full_m.get("encoder_ms", 1.0)), 1e-6)
        opt_l, opt_e = next(((ln, rec) for ln, rec in entries if float(rec["cer_pct"]) - full_cer < cer_tolerance_pp), (max_l, full_m))
        rel_f, sp = float(opt_e.get("relative_encoder_flops", opt_l / float(max_l))), full_ms / max(float(opt_e.get("encoder_ms", full_ms)), 1e-6)
        loops.append(opt_l); flops.append(rel_f); speedups.append(sp); (early if opt_l <= 2 else deep).append(mode)
        per_mode[mode] = {"optimal_exit_loop": opt_l, "optimal_cer_pct": round(float(opt_e["cer_pct"]), 2), "loop4_cer_pct": round(full_cer, 2), "delta_cer_vs_loop4_pp": round(float(opt_e["cer_pct"]) - full_cer, 2), "agreement_with_loop4_pct": round(float(opt_e.get("agreement_with_loop4_pct", 100.0)), 2), "relative_encoder_flops": round(rel_f, 4), "encoder_flops_saved_pct": round(100.0 * (1.0 - rel_f), 2), "encoder_speedup_vs_loop4": round(sp, 3), "regime": "early_converging" if opt_l <= 2 else "deep_reasoning"}
    n_m = max(len(loops), 1)
    mf = sum(flops) / n_m if flops else 1.0
    return {"cer_tolerance_pp": round(float(cer_tolerance_pp), 3), "modes_evaluated": len(loops), "mean_optimal_exit_loop": round(sum(loops) / n_m, 2) if loops else 4.0, "mean_relative_encoder_flops": round(mf, 4), "mean_encoder_flops_saved_pct": round(100.0 * (1.0 - mf), 2), "mean_encoder_speedup_vs_loop4": round(sum(speedups) / n_m, 3) if speedups else 1.0, "early_converging_modes": early, "deep_reasoning_modes": deep, "per_mode_optimal": per_mode}


def align_and_patch_sequence_py(h_clean: list[list[float]], h_source: list[list[float]], *, mode: str = "sequence_aligned") -> list[list[float]]:
    sa, sb = len(h_clean), len(h_source)
    if sa == 0 or sb == 0:
        raise ValueError("Hidden sequences must be non-empty")
    d = len(h_clean[0])
    if len(h_source[0]) != d:
        raise ValueError(f"Hidden dim mismatch: {d} vs {len(h_source[0])}")
    if mode == "mean_pooled_shift":
        delta = [sum(h_source[i][j] for i in range(sb)) / sb - sum(h_clean[i][j] for i in range(sa)) / sa for j in range(d)]
        return [[h_clean[i][j] + delta[j] for j in range(d)] for i in range(sa)]
    if mode != "sequence_aligned":
        raise ValueError(f"Unknown patch mode {mode!r}; expected 'sequence_aligned' or 'mean_pooled_shift'")
    if sa == sb:
        return [list(r) for r in h_source]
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
        else:
            pos = (i * (sb - 1) / float(sa - 1)) if (sa <= 2 or sb <= 2) else (1.0 + ((i - 1) / float(max(sa - 3, 1)) if sa > 3 else 0.5) * (sb - 3) if sb > 3 else 1.0)
            lo = int(math.floor(pos)) if (sa <= 2 or sb <= 2) else max(1, min(sb - 2, int(math.floor(pos))))
            hi = min(lo + 1, sb - 1) if (sa <= 2 or sb <= 2) else max(1, min(sb - 2, lo + 1))
            w = pos - lo
            out.append([(1.0 - w) * h_source[lo][j] + w * h_source[hi][j] for j in range(d)])
    return out


def align_and_patch_sequence_np(h_clean: Any, h_source: Any, *, mode: str = "sequence_aligned") -> Any:
    import numpy as np
    a, b = np.asarray(h_clean, dtype=np.float32), np.asarray(h_source, dtype=np.float32)
    if a.ndim != 3 or b.ndim != 3 or a.shape[0] != 1 or b.shape[0] != 1:
        raise ValueError(f"Expected (1, S, D) tensors, got {a.shape} and {b.shape}")
    sa, d, sb = int(a.shape[1]), int(a.shape[2]), int(b.shape[1])
    if mode == "mean_pooled_shift":
        return (a + (b[0].mean(axis=0, keepdims=True) - a[0].mean(axis=0, keepdims=True))[None, :, :]).astype(np.float32)
    if mode != "sequence_aligned":
        raise ValueError(f"Unknown patch mode {mode!r}")
    if sa == sb: return b.copy()
    if sa == 1: return b.mean(axis=1, keepdims=True).astype(np.float32)
    if sb == 1: return np.broadcast_to(b, (1, sa, d)).copy()
    out = np.empty((1, sa, d), dtype=np.float32); out[0, 0], out[0, -1] = b[0, 0], b[0, -1]
    if sa > 2:
        if sb <= 2:
            pos = np.linspace(0.0, float(sb - 1), sa, dtype=np.float32)[1:-1]
            lo, hi = np.floor(pos).astype(np.int64), np.minimum(np.floor(pos).astype(np.int64) + 1, sb - 1)
        else:
            frac = np.linspace(0.0, 1.0, sa - 2, dtype=np.float32) if sa > 3 else np.array([0.5], dtype=np.float32)
            pos = 1.0 + frac * float(sb - 3) if sb > 3 else np.full_like(frac, 1.0)
            lo = np.clip(np.floor(pos).astype(np.int64), 1, sb - 2); hi = np.clip(lo + 1, 1, sb - 2)
        w = (pos - lo)[:, None]; out[0, 1:-1] = (1.0 - w) * b[0, lo] + w * b[0, hi]
    return out


def compute_logit_diff_recovery(ld_clean: float, ld_source: float, ld_patched: float, *, min_delta: float = 0.25) -> float | None:
    denom = float(ld_source) - float(ld_clean)
    if abs(denom) < min_delta or not all(math.isfinite(x) for x in (ld_clean, ld_source, ld_patched)):
        return None
    rec = (float(ld_patched) - float(ld_clean)) / denom
    return round(rec, 6) if math.isfinite(rec) else None


def compute_fisher_discriminant_ratio(vectors: list[list[float]], labels: list[int | str]) -> float:
    n = len(vectors)
    if n < 2 or n != len(labels):
        return 0.0
    d, by_cls = len(vectors[0]), defaultdict(list)
    for v, lbl in zip(vectors, labels):
        by_cls[lbl].append(v)
    if len(by_cls) < 2:
        return 0.0
    gmean, tr_sb, tr_sw = [sum(v[j] for v in vectors) / n for j in range(d)], 0.0, 0.0
    for grp in by_cls.values():
        nc, cm = len(grp), [sum(v[j] for v in grp) / len(grp) for j in range(d)]
        tr_sb += nc * sum((cm[j] - gmean[j]) ** 2 for j in range(d))
        tr_sw += sum(sum((v[j] - cm[j]) ** 2 for j in range(d)) for v in grp)
    return round((tr_sb / n) / max(tr_sw / n, 1e-12), 6)


def compute_silhouette_score(vectors: list[list[float]], labels: list[int | str], *, metric: str = "cosine") -> float:
    n = len(vectors)
    if n < 3 or n != len(labels) or len(set(labels)) < 2:
        return 0.0
    norms = [math.sqrt(max(sum(x * x for x in v), 1e-24)) for v in vectors]
    dmat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            vi, vj = vectors[i], vectors[j]
            dmat[i][j] = dmat[j][i] = math.sqrt(sum((a - b) ** 2 for a, b in zip(vi, vj))) if metric == "euclidean" else (1.0 - max(-1.0, min(1.0, sum(a * b for a, b in zip(vi, vj)) / (norms[i] * norms[j]))))
    by_cls = defaultdict(list)
    for i, lbl in enumerate(labels):
        by_cls[lbl].append(i)
    s_vals = []
    for i in range(n):
        ci = labels[i]
        same = [j for j in by_cls[ci] if j != i]
        a_i = sum(dmat[i][j] for j in same) / len(same) if same else 0.0
        b_i = min(sum(dmat[i][j] for j in idxs) / len(idxs) for lbl, idxs in by_cls.items() if lbl != ci and idxs)
        denom = max(a_i, b_i)
        s_vals.append((b_i - a_i) / denom if denom > 1e-12 else 0.0)
    return round(sum(s_vals) / len(s_vals), 6)


def compute_grouped_ridge_probe_accuracy(vectors: list[list[float]], labels: list[int | str], group_ids: list[str] | None = None, *, ridge_lambda: float = 1.0) -> dict[str, Any]:
    n, classes = len(vectors), sorted(set(labels), key=str) if len(vectors) >= 4 and len(vectors) == len(labels) else []
    if len(classes) < 2:
        return {"accuracy_pct": 0.0, "n_samples": n, "n_folds": 0, "grouped_by_meaning": bool(group_ids)}
    cls_to_idx, k_cls = {c: i for i, c in enumerate(classes)}, len(classes)
    if group_ids is not None and len(set(group_ids)) >= 2:
        ug = sorted(set(group_ids))
        n_folds = min(len(ug), 6)
        g2f = {g: i % n_folds for i, g in enumerate(ug)}
        folds, grouped = [g2f[g] for g in group_ids], True
    else:
        n_folds = min(5, n)
        folds, grouped = [i % n_folds for i in range(n)], False
    from scripts._train_core import solve_linear_system_py, try_import_numpy
    correct = total = 0
    if (np := try_import_numpy()) is not None:
        x_all, y_idx = np.asarray(vectors, dtype=np.float64), np.array([cls_to_idx[c] for c in labels], dtype=np.int64)
        for f in range(n_folds):
            te = np.array([fi == f for fi in folds], dtype=bool); tr = ~te
            if not tr.any() or not te.any(): continue
            mu, sd = x_all[tr].mean(axis=0, keepdims=True), np.maximum(x_all[tr].std(axis=0, keepdims=True), 1e-6)
            xtr, xte = (x_all[tr] - mu) / sd, (x_all[te] - mu) / sd
            y_oh = np.zeros((xtr.shape[0], k_cls), dtype=np.float64); y_oh[np.arange(xtr.shape[0]), y_idx[tr]] = 1.0
            alpha = np.linalg.solve(xtr @ xtr.T + float(ridge_lambda) * np.eye(xtr.shape[0]), y_oh)
            correct += int(np.sum(np.argmax((xte @ xtr.T) @ alpha, axis=1) == y_idx[te])); total += int(te.sum())
    else:
        d = len(vectors[0])
        for f in range(n_folds):
            tr_i, te_i = [i for i in range(n) if folds[i] != f], [i for i in range(n) if folds[i] == f]
            if not tr_i or not te_i: continue
            ntr = len(tr_i)
            mu = [sum(vectors[i][j] for i in tr_i) / ntr for j in range(d)]
            sd = [max(math.sqrt(sum((vectors[i][j] - mu[j]) ** 2 for i in tr_i) / ntr), 1e-6) for j in range(d)]
            xtr = [[(vectors[i][j] - mu[j]) / sd[j] for j in range(d)] for i in tr_i]
            xte = [[(vectors[i][j] - mu[j]) / sd[j] for j in range(d)] for i in te_i]
            alpha = solve_linear_system_py([[sum(xtr[a][j] * xtr[b][j] for j in range(d)) + (ridge_lambda if a == b else 0.0) for b in range(ntr)] for a in range(ntr)], [[1.0 if cls_to_idx[labels[i]] == c else 0.0 for c in range(k_cls)] for i in tr_i])
            for lt_idx, orig_i in enumerate(te_i):
                kv = [sum(xte[lt_idx][j] * xtr[a][j] for j in range(d)) for a in range(ntr)]
                sc = [sum(kv[a] * alpha[a][c] for a in range(ntr)) for c in range(k_cls)]
                correct += int(max(range(k_cls), key=lambda c: sc[c]) == cls_to_idx[labels[orig_i]]); total += 1
    return {"accuracy_pct": round(100.0 * correct / max(total, 1), 2), "n_samples": total, "n_folds": n_folds, "grouped_by_meaning": grouped}


def compute_linear_cka(x: list[list[float]], y: list[list[float]]) -> float:
    if len(x) < 2 or len(x) != len(y):
        return 0.0
    from scripts._train_core import linear_cka_matrix
    return float(linear_cka_matrix({"x": x, "y": y}, ["x", "y"])["x"]["y"])


def summarize_roofline_measurements(latencies_by_thread: dict[int, list[float]], rss_by_thread: dict[int, float] | None = None, extra_by_thread: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    from scripts._train_core import percentile
    if not latencies_by_thread:
        raise ValueError("latencies_by_thread must be non-empty")
    ordered = sorted(int(t) for t in latencies_by_thread)
    if any(t < 1 for t in ordered):
        raise ValueError(f"Thread counts must be >= 1, got {ordered}")
    base_t = 1 if 1 in latencies_by_thread else ordered[0]
    base_lats = [float(v) for v in latencies_by_thread[base_t]]
    if not base_lats or any(v <= 0.0 or not math.isfinite(v) for v in base_lats):
        raise ValueError(f"Invalid latency samples at {base_t}T")
    base_mean, per_thread, p_ests = statistics.mean(base_lats), {}, []
    for t in ordered:
        lats = [float(v) for v in latencies_by_thread[t]]
        if not lats or any(v <= 0.0 or not math.isfinite(v) for v in lats):
            raise ValueError(f"Invalid latency samples at {t}T")
        mean_ms, speedup = statistics.mean(lats), base_mean / max(statistics.mean(lats), 1e-9)
        if t > 1 and speedup > 1.0:
            p_ests.append(max(0.0, min(1.0, (1.0 - 1.0 / speedup) / (1.0 - 1.0 / float(t)))))
        rec: dict[str, Any] = {"threads": t, "n_samples": len(lats), "p50_ms": round(percentile(lats, 50.0), 3), "p95_ms": round(percentile(lats, 95.0), 3), "p99_ms": round(percentile(lats, 99.0), 3), "mean_ms": round(mean_ms, 3), "std_ms": round(statistics.pstdev(lats) if len(lats) > 1 else 0.0, 3), "min_ms": round(min(lats), 3), "max_ms": round(max(lats), 3), "throughput_qps": round(1000.0 / max(mean_ms, 1e-9), 3), "speedup_vs_1t": round(speedup, 4), "amdahl_efficiency_pct": round(100.0 * speedup / float(t), 2), "rss_mb": round(float((rss_by_thread or {}).get(t, 0.0)), 2)}
        if extra_by_thread and t in extra_by_thread:
            rec.update(extra_by_thread[t])
        per_thread[str(t)] = rec
    rec_t, best_ms = base_t, per_thread[str(base_t)]["mean_ms"]
    for t in ordered:
        if t != base_t and per_thread[str(t)]["amdahl_efficiency_pct"] >= 50.0 and per_thread[str(t)]["mean_ms"] <= best_ms * 0.90:
            rec_t, best_ms = t, per_thread[str(t)]["mean_ms"]
    pf = statistics.mean(p_ests) if p_ests else 0.0
    sf, rec_info = 1.0 - pf, per_thread[str(rec_t)]
    return {"recommended_threads": rec_t, "best_throughput_qps": round(max(v["throughput_qps"] for v in per_thread.values()), 3), "recommended_p50_ms": rec_info["p50_ms"], "recommended_p95_ms": rec_info["p95_ms"], "recommended_p99_ms": rec_info["p99_ms"], "tail_amplification_p99_to_p50": round(rec_info["p99_ms"] / max(rec_info["p50_ms"], 1e-9), 3), "amdahl_parallel_fraction": round(pf, 4), "amdahl_serial_fraction": round(sf, 4), "amdahl_max_theoretical_speedup": round(min((1.0 / sf) if sf > 1e-6 else float(max(ordered)), 64.0), 2), "per_thread": per_thread}


_MODULE_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("dsp_vocoder", (), ("vocoder", "harmonic", "flap_gate", "/noise/", "vocoder.noise", "stft", "istft", "cepstrum", "dirichlet", "pulse", "treble", "polish")),
    ("output_head", (), ("lm_head", "ctc_head", "prob_head", "sc_head", "prosody_head", "duration/out", "duration.out")),
    ("embedding", ("Gather",), ("char_emb", "tgt_emb", "tokens.weight", "voices.weight", "frame_voices", "syllable_weight", "speaker_film.0")),
    ("norm", ("LayerNormalization", "BatchNormalization"), ("norm", "running_mean", "running_var", ".n1.", ".n2.", "/n1/", "/n2/", "ff1_n", "attn_n", "conv_n", "conv_dw_n")),
    ("conv", ("Conv", "ConvTranspose"), ("dw_conv", "depthwise", "conv_dw", "conv_pw", "/cnn/", "/stem/", "/s2/", "/s3/", "/s4/", "/s5/", "/l2/", "/l3/", "/l4/", "/l5/", "duration.conv")),
    ("attention", (), ("attention", "attn", "qkv", "self_q", "self_k", "self_v", "self_o", "cross_q", "cross_k", "cross_v", "cross_o", "/o/matmul")),
    ("ffn", ("MatMulInteger", "MatMul", "Gemm"), ("ff_in", "ff_out", "ff1", "ff2", "wi_0", "wi_1", "/wo/", "expand", "project", "feat_proj", "out_proj", "sc_backproj", "prosody_projection", "frame_position", "speaker_film", "/se/", ".se.")),
)


def classify_tensor_module(init_name: str, consumer_ops_and_names: list[tuple[str, str]], *, model_family: str = "") -> str:
    ops, combined = {op for op, _ in consumer_ops_and_names}, f"{init_name.lower()} {' '.join(nm.lower() for _, nm in consumer_ops_and_names)}"
    for mod, req_ops, kws in _MODULE_RULES:
        if (req_ops and not ops.isdisjoint(req_ops)) or any(kw in combined for kw in kws):
            return mod
    return "conv" if model_family == "read" else "ffn"


def _dist_stats_py(flat_vals: list[float]) -> dict[str, float]:
    from scripts._train_core import percentile
    if not (n := len(flat_vals)):
        return {"dynamic_range_db": 0.0, "excess_kurtosis": 0.0, "outlier_ratio": 1.0}
    mean = sum(flat_vals) / n
    var, m4 = sum((x - mean) ** 2 for x in flat_vals) / n, sum((x - mean) ** 4 for x in flat_vals)
    kurt = ((m4 / n) / (var * var) - 3.0) if var > 1e-24 else 0.0
    abs_s = sorted(abs(x) for x in flat_vals)
    p50, p999, nz = percentile(abs_s, 50.0), percentile(abs_s, 99.9), [v for v in abs_s if v > 1e-12]
    dyn_db, outlier = (20.0 * math.log10(max(abs_s[-1] / max(percentile(nz, 1.0), 1e-12), 1.0)), p999 / max(p50 if p50 > 1e-12 else percentile(nz, 50.0), 1e-12)) if nz else (0.0, 1.0)
    return {"dynamic_range_db": round(min(dyn_db, 140.0), 2), "excess_kurtosis": round(max(-3.0, min(kurt, 5000.0)), 4), "outlier_ratio": round(min(outlier, 10000.0), 4)}


def compute_fp32_simulated_ptq_sqnr_db(flat_vals: list[float], dims: list[int]) -> dict[str, float]:
    if not (n := len(flat_vals)):
        return {"sqnr_db": 48.16, "dynamic_range_db": 0.0, "excess_kurtosis": 0.0, "outlier_ratio": 1.0}
    per_col = len(dims) == 2 and min(dims) > 1
    n_ch = dims[-1] if per_col else (dims[0] if len(dims) >= 3 and dims[0] > 1 else 1)
    def _qerr(seq: list[float]) -> tuple[float, float]:
        if not seq:
            return 0.0, 0.0
        lo, hi = min(seq), max(seq)
        sc = (hi - lo) / 255.0
        return sum(x * x for x in seq), (sum((x - (lo + max(0, min(255, round((x - lo) / sc))) * sc)) ** 2 for x in seq) if sc > 1e-18 else 0.0)
    if n_ch == 1:
        sig_pow, err_pow = _qerr(flat_vals)
    elif per_col:
        cols, c_lo, c_hi, sig_pow, err_pow = dims[-1], [float("inf")] * dims[-1], [float("-inf")] * dims[-1], 0.0, 0.0
        for idx, x in enumerate(flat_vals):
            c = idx % cols
            if x < c_lo[c]: c_lo[c] = x
            if x > c_hi[c]: c_hi[c] = x
        scales = [(c_hi[c] - c_lo[c]) / 255.0 for c in range(cols)]
        for idx, x in enumerate(flat_vals):
            c, sig_pow = idx % cols, sig_pow + x * x
            if (sc := scales[c]) > 1e-18:
                err_pow += (x - (c_lo[c] + max(0, min(255, round((x - c_lo[c]) / sc))) * sc)) ** 2
    else:
        stride, sig_pow, err_pow = max(n // max(n_ch, 1), 1), 0.0, 0.0
        for ch in range(n_ch):
            sp, ep = _qerr(flat_vals[ch * stride : (ch + 1) * stride]); sig_pow += sp; err_pow += ep
    sqnr = 10.0 * math.log10(max(sig_pow, 1e-24) / max(err_pow, 1e-24)) if sig_pow > 1e-24 else 48.16
    return {"sqnr_db": round(max(0.0, min(60.0, sqnr)), 2), **_dist_stats_py(flat_vals)}


def compute_int8_quantized_sqnr_db(q_vals: list[float], dims: list[int], scales: list[float], zero_points: list[float] | None = None) -> dict[str, float]:
    if not (n := len(q_vals)):
        return {"sqnr_db": 48.16, "dynamic_range_db": 0.0, "excess_kurtosis": 0.0, "outlier_ratio": 1.0}
    zps, n_sc, n_zp, cols = (zero_points or [0.0]), len(scales), len(zero_points or [0.0]), (dims[-1] if len(dims) >= 2 else 1)
    stride, per_col, per_row = (max(n // max(dims[0], 1), 1) if len(dims) >= 2 else 1), (len(dims) >= 2 and n_sc == cols), (len(dims) >= 2 and n_sc != cols and n_sc == dims[0])
    deq, sig_pow, noise_pow = [], 0.0, 0.0
    for idx, qv in enumerate(q_vals):
        c_r = (idx % cols) if per_col else (min(idx // stride, dims[0] - 1) if per_row else 0)
        sc = scales[c_r] if (per_col or per_row) else (scales[0] if n_sc else 1.0)
        zp = zps[c_r] if ((per_col and n_zp == cols) or (per_row and n_zp == dims[0])) else zps[0]
        w = (qv - zp) * sc; deq.append(w); sig_pow += w * w; noise_pow += (sc * sc) / 12.0
    sqnr = 10.0 * math.log10(max(sig_pow, 1e-24) / max(noise_pow, 1e-24)) if sig_pow > 1e-24 else 48.16
    return {"sqnr_db": round(max(0.0, min(60.0, sqnr)), 2), **_dist_stats_py(deq)}


def _compute_sqnr_and_stats_np(np: Any, arr: Any, *, is_quantized: bool, scale: Any | None = None, zp: Any | None = None) -> dict[str, float]:
    dims = [int(d) for d in arr.shape]
    if arr.size == 0:
        return {"sqnr_db": 48.16, "dynamic_range_db": 0.0, "excess_kurtosis": 0.0, "outlier_ratio": 1.0}
    def _bcast(v: Any, fallback_mean: bool) -> Any:
        if v.ndim == 0 or v.size == 1:
            return np.broadcast_to(np.asarray(float(v.reshape(-1)[0]), dtype=np.float64), w_q.shape) if fallback_mean else float(v.reshape(-1)[0])
        if v.ndim == 1 and w_q.ndim >= 2 and v.size in (w_q.shape[-1], w_q.shape[0]):
            return np.broadcast_to(v.reshape((1,) * (w_q.ndim - 1) + (-1,)) if v.size == w_q.shape[-1] else v.reshape((-1,) + (1,) * (w_q.ndim - 1)), w_q.shape)
        return np.full(w_q.shape, float(np.mean(v)), dtype=np.float64) if fallback_mean else None
    if is_quantized and scale is not None:
        w_q = arr.astype(np.float64)
        if zp is not None and (zb := _bcast(np.asarray(zp, dtype=np.float64), False)) is not None:
            w_q = w_q - zb
        sc_b = _bcast(np.asarray(scale, dtype=np.float64), True)
        w = w_q * sc_b; sig_pow, noise_pow = float(np.mean(w * w)), float(np.mean((sc_b * sc_b) / 12.0))
    else:
        w = arr.astype(np.float64)
        axes = 0 if (w.ndim == 2 and min(dims) > 1) else (tuple(range(1, w.ndim)) if w.ndim >= 3 and dims[0] > 1 else None)
        lo, hi = (w.min(axis=axes, keepdims=True), w.max(axis=axes, keepdims=True)) if axes is not None else (np.min(w), np.max(w))
        sc = (hi - lo) / 255.0
        wq = np.where(sc > 1e-18, lo + np.clip(np.rint((w - lo) / np.where(sc > 1e-18, sc, 1.0)), 0.0, 255.0) * sc, w)
        sig_pow, noise_pow = float(np.mean(w * w)), float(np.mean((w - wq) ** 2))
    sqnr = max(0.0, min(60.0, 10.0 * math.log10(max(sig_pow, 1e-24) / max(noise_pow, 1e-24)) if sig_pow > 1e-24 else 48.16))
    flat = w.reshape(-1); c = flat - float(np.mean(flat)); var = float(np.mean(c * c))
    kurt = (float(np.mean((c * c) ** 2)) / (var * var) - 3.0) if var > 1e-24 else 0.0
    abs_v = np.abs(flat); p50, p999, nz = float(np.percentile(abs_v, 50.0)), float(np.percentile(abs_v, 99.9)), abs_v[abs_v > 1e-12]
    outlier, dyn_db = (p999 / max(p50 if p50 > 1e-12 else float(np.percentile(nz, 50.0)), 1e-12), 20.0 * math.log10(max(float(np.max(abs_v)) / max(float(np.percentile(nz, 1.0)), 1e-12), 1.0))) if nz.size > 0 else (1.0, 0.0)
    return {"sqnr_db": round(sqnr, 2), "dynamic_range_db": round(min(dyn_db, 140.0), 2), "excess_kurtosis": round(max(-3.0, min(kurt, 5000.0)), 4), "outlier_ratio": round(min(outlier, 10000.0), 4)}


def rank_module_ptq_sensitivity(module_stats: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    scored, out = [], {}
    for mod, info in module_stats.items():
        rec = dict(info)
        if int(rec.get("total_params", 0)) <= 0:
            rec["quantization_sensitivity_score"], rec["quantization_sensitivity_rank"] = 0.0, None
        else:
            score = max(0.0, 48.16 - float(rec.get("weight_sqnr_db", 48.16))) * 2.0 + max(0.0, float(rec.get("dynamic_range_db", 0.0)) - 48.16) * 0.5 + math.log1p(max(0.0, float(rec.get("excess_kurtosis", 0.0)))) * 3.0
            rec["quantization_sensitivity_score"] = round(score, 3); scored.append((score, mod))
        out[mod] = rec
    for rank, (_, mod) in enumerate(sorted(scored, key=lambda pair: (-pair[0], pair[1])), start=1):
        out[mod]["quantization_sensitivity_rank"] = rank
    return out


def _ensure_hf_snapshot_file(repo_id: str, filename: str, dst_dir: Path) -> Path | None:
    p = dst_dir / filename
    if not p.is_file() and importlib.util.find_spec("huggingface_hub") is not None:
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id, repo_type="dataset", local_dir=str(dst_dir), allow_patterns=[filename])
        except Exception:
            return None
    return p if p.is_file() else None


def _try_load_vashantor_test_groups(work_dir: Path, seed: int) -> tuple[list[dict[str, Any]], str]:
    if (test_jsonl := _ensure_hf_snapshot_file("zmsali/bangla-dialect-normalization", "test.jsonl", work_dir / "vashantor_cache")) is None:
        return [], "builtin_curated"
    by_std: dict[str, dict[str, Any]] = {}
    for line in test_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip(): continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        reg, std_bn, dia_bn = str(row.get("region", "")).strip(), normalize_bn_text(str(row.get("standard_bangla", ""))), normalize_bn_text(str(row.get("dialect_bangla", "")))
        if reg in BANGLA_REGIONS and std_bn and dia_bn and len(dia_bn) <= 160:
            by_std.setdefault(std_bn, {"meaning_id": f"vash_{hashlib.sha1(std_bn.encode()).hexdigest()[:8]}", "standard_bangla": std_bn, "english": normalize_bn_text(str(row.get("english", ""))), "regions": {}})["regions"].setdefault(reg, dia_bn)
    groups = sorted((g for g in by_std.values() if len(g["regions"]) >= 3), key=lambda g: (-len(g["regions"]), g["meaning_id"]))
    full5 = [g for g in groups if len(g["regions"]) == 5]
    if not (chosen := full5 if len(full5) >= 8 else (groups if len(groups) >= 6 else [])):
        return [], "builtin_curated"
    random.Random(seed).shuffle(chosen)
    return chosen[:24], "vashantor_test"


def _try_load_banglatlit_test_probes(work_dir: Path, seed: int, limit: int = 32) -> tuple[list[tuple[str, str]], str]:
    if (test_csv := _ensure_hf_snapshot_file("aplycaebous/BanglaTLit", "BanglaTLiT_test.csv", work_dir / "banglatlit_cache")) is None:
        return [], "builtin_curated"
    with test_csv.open(encoding="utf-8", errors="replace") as f:
        rows = [(s, t) for r in csv.DictReader(f) if (s := normalize_bn_text(r.get("text_transliterated", ""))) and (t := normalize_bn_text(r.get("text_bengali", ""))) and 8 <= len(s) <= 140 and len(t) <= 160]
    if not rows:
        return [], "builtin_curated"
    random.Random(seed).shuffle(rows)
    return rows[:limit], "banglatlit_test"


def build_matched_dialect_pairs(groups: list[dict[str, Any]], *, max_pairs_per_direction: int = 2, seed: int = 20261209) -> list[dict[str, Any]]:
    by_dir = defaultdict(list)
    for grp in groups:
        regs = grp["regions"]
        for ra in BANGLA_REGIONS:
            for rb in BANGLA_REGIONS:
                if ra != rb and ra in regs and rb in regs and regs[ra] != regs[rb]:
                    by_dir[(ra, rb)].append({"meaning_id": grp["meaning_id"], "standard_bangla": grp["standard_bangla"], "region_a": ra, "region_b": rb, "text_a": regs[ra], "text_b": regs[rb]})
    rng, pairs = random.Random(seed), []
    for ra in BANGLA_REGIONS:
        for rb in BANGLA_REGIONS:
            if ra != rb:
                cands = list(by_dir.get((ra, rb), [])); rng.shuffle(cands); pairs.extend(cands[:max_pairs_per_direction])
    return pairs


def _sense_cross_and_past(cross_outputs: list[Any], src_mask: Any, cfg: dict[str, Any], past: list[Any] | None = None) -> dict[str, Any]:
    import numpy as np
    n_l = int(cfg["dec_layers"])
    p_arr = past if past is not None else [np.zeros((1, int(cfg["dec_n_heads"]), 0, int(cfg["dec_d_kv"])), dtype=np.float32) for _ in range(2 * n_l)]
    return {"src_mask": src_mask, **{f"cross_{'kv'[o]}_{i}": cross_outputs[2 * i + o] for i in range(n_l) for o in (0, 1)}, **{f"past_{'kv'[o]}_{i}": p_arr[2 * i + o] for i in range(n_l) for o in (0, 1)}}


def _decode_from_cross_kv(dec_sess: Any, cross_outputs: list[Any], src_mask: Any, cfg: dict[str, Any], pieces: list[str], *, mode: str, src_text: str, max_new_tokens: int = 96, mix_bias: float = 1.5) -> tuple[str, list[int], Any]:
    import numpy as np
    from shobdo import SenseONNX
    from shobdo_sense.frontend import MODE_MIX, mix_latin_bias_ids
    n_l, pad_id, eos_id, bos_id = int(cfg["dec_layers"]), int(cfg.get("pad_id", 0)), int(cfg["eos_id"]), int(cfg["bos_id"])
    bias_ids = mix_latin_bias_ids(src_text, pieces) if (mode == MODE_MIX and mix_bias != 0.0) else []
    past, cur_tok, gen, step0_logits = [np.zeros((1, int(cfg["dec_n_heads"]), 0, int(cfg["dec_d_kv"])), dtype=np.float32) for _ in range(2 * n_l)], bos_id, [], None
    tok_buf, step_buf = np.empty((1, 1), dtype=np.int64), np.empty((1,), dtype=np.int64)
    for step in range(min(max_new_tokens, int(cfg["max_tgt_len"]) - 1)):
        tok_buf[0, 0], step_buf[0] = cur_tok, step
        outs = dec_sess.run(None, {**_sense_cross_and_past(cross_outputs, src_mask, cfg, past), "token_id": tok_buf, "step_pos": step_buf})
        logits = outs[0][0].astype(np.float32, copy=True)
        if step == 0:
            step0_logits = logits.copy(); logits[eos_id] = -1e9
        if pad_id >= 0: logits[pad_id] = -1e9
        if bias_ids: logits[bias_ids] += mix_bias
        if (nxt := int(np.argmax(logits))) == eos_id:
            break
        gen.append(nxt); cur_tok, past = nxt, outs[1:]
    return SenseONNX._decode_sp(gen, pieces), gen, step0_logits


def _decoder_step0_logits(dec_sess: Any, cross_outputs: list[Any], src_mask: Any, cfg: dict[str, Any]) -> Any:
    import numpy as np
    return dec_sess.run(None, {**_sense_cross_and_past(cross_outputs, src_mask, cfg), "token_id": np.array([[int(cfg["bos_id"])]], dtype=np.int64), "step_pos": np.array([0], dtype=np.int64)})[0][0].astype(np.float64)


def _load_sense_artifacts(models_dir: Path) -> tuple[dict[str, Any], list[str], int] | dict[str, Any]:
    paths = [models_dir / f for f in ("shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx", "shobdo-sense-meta.json", "shobdo-sense-tokenizer.json")]
    for p in paths:
        if not p.is_file():
            return {"status": "missing_model", "missing_file": str(p)}
    meta, tok = json.loads(paths[2].read_text(encoding="utf-8")), json.loads(paths[3].read_text(encoding="utf-8"))
    return meta["config"], tok["pieces"], int((meta.get("frontend") or {}).get("version", 2))


def run_experiment_act(models_dir: Path, work_dir: Path, discovery: dict[str, Any], *, seed: int = 20261209, threads: int = 1) -> dict[str, Any]:
    import numpy as np, onnxruntime as ort
    from shobdo_sense.frontend import encode_source
    from scripts._train_core import percentile
    if isinstance(loaded := _load_sense_artifacts(models_dir), dict):
        return loaded
    cfg, pieces, schema = loaded
    enc_path, dec_path, num_loops = models_dir / "shobdo-sense-encoder-int8.onnx", models_dir / "shobdo-sense-decoder-int8.onnx", int(discovery["num_loops"])
    opts = ort.SessionOptions(); opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    surgery_reports, enc_sessions = {}, {}
    for lnum in range(1, num_loops + 1):
        dst = work_dir / "onnx_act_early_exit" / f"sense_encoder_exit_loop{lnum}.onnx"
        surgery_reports[f"loop_{lnum}"] = build_early_exit_encoder_onnx(enc_path, dst, discovery, exit_loop=lnum)
        enc_sessions[lnum] = ort.InferenceSession(str(dst), opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_path), opts, providers=["CPUExecutionProvider"])
    probes_by_mode, sources_used = {m: list(BUILTIN_SENSE_MODE_PROBES[m]) for m in SENSE_10_MODES}, ["builtin_curated"]
    vash_groups, vash_src = _try_load_vashantor_test_groups(work_dir, seed)
    if vash_groups and (vp := [(grp["regions"][r], f"[{r}] {grp['standard_bangla']}" + (f" | {grp.get('english', '')}" if grp.get("english") else "")) for grp in vash_groups[:10] for r in BANGLA_REGIONS if r in grp["regions"]]):
        probes_by_mode["<dialect>"] = vp[:25]; sources_used.append(vash_src)
    tlit_probes, tlit_src = _try_load_banglatlit_test_probes(work_dir, seed, limit=24)
    if tlit_probes:
        probes_by_mode["<bn>"] = tlit_probes; sources_used.append(tlit_src)
    w_ids, w_feats = encode_source("ami banglay gan gai", "<bn>", int(cfg["max_src_len"]), schema=schema)
    w_feed = {"src_ids": np.array([w_ids], dtype=np.int64), "src_feats": np.array([w_feats], dtype=np.float32), "src_mask": np.ones((1, len(w_ids)), dtype=np.float32)}
    for lnum in range(1, num_loops + 1):
        _decoder_step0_logits(dec_sess, enc_sessions[lnum].run(None, w_feed), w_feed["src_mask"], cfg)
    per_mode_results, sample_trajectories = {}, {}
    for mode in SENSE_10_MODES:
        mprobes = probes_by_mode[mode]; refs = [r for _, r in mprobes]
        encoded = [{"src": src, "src_ids": np.array([ids], dtype=np.int64), "src_feats": np.array([feats], dtype=np.float32), "src_mask": np.ones((1, len(ids)), dtype=np.float32)} for src, _ in mprobes for ids, feats in [encode_source(src, mode, int(cfg["max_src_len"]), schema=schema)]]
        hyps_by_l, enc_ms_l, tot_ms_l = {}, {}, {}
        for lnum in range(1, num_loops + 1):
            hyps, etimes, ttimes = [], [], []
            for it in encoded:
                t0 = time.perf_counter(); cross = enc_sessions[lnum].run(None, {"src_ids": it["src_ids"], "src_feats": it["src_feats"], "src_mask": it["src_mask"]}); t_enc = time.perf_counter()
                hyp, _, _ = _decode_from_cross_kv(dec_sess, cross, it["src_mask"], cfg, pieces, mode=mode, src_text=it["src"], max_new_tokens=80); t_end = time.perf_counter()
                hyps.append(hyp); etimes.append((t_enc - t0) * 1000.0); ttimes.append((t_end - t0) * 1000.0)
            hyps_by_l[lnum], enc_ms_l[lnum], tot_ms_l[lnum] = hyps, etimes, ttimes
        l4_hyps, l4_enc, mode_dict = hyps_by_l[num_loops], max(statistics.mean(enc_ms_l[num_loops]), 1e-6), {}
        for lnum in range(1, num_loops + 1):
            hyps = hyps_by_l[lnum]
            if mode == "<dialect>":
                s_refs, s_hyps, rh = [], [], 0
                for r, h in zip(refs, hyps):
                    mr, mh = _REG_PREFIX_RE.match(normalize_bn_text(r)), _REG_PREFIX_RE.match(normalize_bn_text(h))
                    s_refs.append(mr.group(2).strip() if mr else normalize_bn_text(r)); s_hyps.append(mh.group(2).strip() if mh else normalize_bn_text(h))
                    if mr and mh and mh.group(1).lower() == mr.group(1).lower(): rh += 1
                scores, extra_d = compute_cer_and_exact(s_refs, s_hyps), {"region_acc_pct": round(100.0 * rh / max(len(refs), 1), 2)}
            else:
                scores, extra_d = compute_cer_and_exact(refs, hyps), {}
            agree, em = compute_cer_and_exact(l4_hyps, hyps), statistics.mean(enc_ms_l[lnum])
            mode_dict[f"loop_{lnum}"] = {"loop": lnum, "n_probes": len(refs), "cer_pct": scores["cer_pct"], "exact_pct": scores["exact_pct"], "agreement_with_loop4_pct": agree["exact_pct"], "cer_vs_loop4_pct": agree["cer_pct"], "encoder_ms": round(em, 3), "encoder_p50_ms": round(percentile(enc_ms_l[lnum], 50.0), 3), "total_ms": round(statistics.mean(tot_ms_l[lnum]), 3), "relative_encoder_flops": round(lnum / float(num_loops), 4), "actual_matmul_ratio": discovery["early_exit_plan"][f"loop_{lnum}"]["actual_matmul_ratio"], "encoder_speedup_vs_loop4": round(l4_enc / max(em, 1e-6), 3), **extra_d}
        per_mode_results[mode] = mode_dict
        sample_trajectories[mode] = [{"src": mprobes[i][0], "ref": mprobes[i][1], **{f"loop_{l}": hyps_by_l[l][i] for l in range(1, num_loops + 1)}} for i in range(min(2, len(mprobes)))]
    return {"status": "ok", "dataset_source": "+".join(sources_used), "threads": threads, "loop_boundary_tensors": discovery["loop_tensor_map"], "aux_heads": discovery["aux_heads"], "surgery_graphs": surgery_reports, "per_mode": per_mode_results, "pareto_summary": compute_act_pareto_summary(per_mode_results, cer_tolerance_pp=1.0), "sample_trajectories": sample_trajectories}


def run_experiment_patching(models_dir: Path, work_dir: Path, discovery: dict[str, Any], *, seed: int = 20261209, threads: int = 1) -> dict[str, Any]:
    import numpy as np, onnxruntime as ort
    from shobdo_sense.frontend import encode_source
    from scripts._train_core import percentile
    if isinstance(loaded := _load_sense_artifacts(models_dir), dict):
        return loaded
    cfg, pieces, schema = loaded
    enc_path, dec_path, d_model, num_loops = models_dir / "shobdo-sense-encoder-int8.onnx", models_dir / "shobdo-sense-decoder-int8.onnx", int(cfg.get("d_model", 512)), int(discovery["num_loops"])
    reg_tok_ids: dict[str, int] = {}
    for reg in BANGLA_REGIONS:
        if f"[{reg}]" not in pieces:
            return {"status": "missing_region_tokens", "missing_tag": f"[{reg}]"}
        reg_tok_ids[reg] = pieces.index(f"[{reg}]")
    opts = ort.SessionOptions(); opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    sdir = work_dir / "onnx_causal_patching"
    probe_meta = build_all_loops_probe_encoder_onnx(enc_path, sdir / "sense_encoder_all_loops.onnx", discovery, d_model=d_model)
    probe_sess = ort.InferenceSession(probe_meta["path"], opts, providers=["CPUExecutionProvider"])
    p_idx = {o.name: i for i, o in enumerate(probe_sess.get_outputs())}
    sf_reports, sf_sess, sf_ins = {}, {}, {}
    for lnum in range(1, num_loops + 1):
        dst = sdir / f"sense_encoder_suffix_from_loop{lnum}.onnx"
        sf_reports[f"from_loop_{lnum}"] = build_patching_suffix_encoder_onnx(enc_path, dst, discovery, patch_loop=lnum, d_model=d_model)
        s = ort.InferenceSession(str(dst), opts, providers=["CPUExecutionProvider"]); sf_sess[lnum], sf_ins[lnum] = s, [i.name for i in s.get_inputs()]
    dec_sess = ort.InferenceSession(str(dec_path), opts, providers=["CPUExecutionProvider"])
    vash_groups, ds_src = _try_load_vashantor_test_groups(work_dir, seed)
    groups = vash_groups or list(BUILTIN_DIALECT_PARALLEL_GROUPS)
    pairs = build_matched_dialect_pairs(groups, max_pairs_per_direction=2, seed=seed)
    lt, ck_names = discovery["loop_tensors"], discovery["cross_kv_outputs"]
    half_n, inp_n, reg_n, enc_n = (discovery.get(k) or "" for k in ("half_inp_tensor", "inp_embed_tensor", "reg_bias_tensor", "enc_out_tensor"))
    utterances, utt_cache = [], {}
    for grp in groups:
        for reg in BANGLA_REGIONS:
            if reg not in grp["regions"] or (reg, (txt := grp["regions"][reg])) in utt_cache:
                continue
            ids, feats = encode_source(txt, "<dialect>", int(cfg["max_src_len"]), schema=schema)
            sm = np.ones((1, len(ids)), dtype=np.float32)
            outs = probe_sess.run(None, {"src_ids": np.array([ids], dtype=np.int64), "src_feats": np.array([feats], dtype=np.float32), "src_mask": sm})
            cross = [outs[p_idx[nm]] for nm in ck_names]
            s0 = _decoder_step0_logits(dec_sess, cross, sm, cfg)
            rlg = {r: float(s0[reg_tok_ids[r]]) for r in BANGLA_REGIONS}
            ent = {"meaning_id": grp["meaning_id"], "standard_bangla": grp["standard_bangla"], "region": reg, "text": txt, "src_mask": sm, "loop_h": {l: outs[p_idx[lt[l - 1]]] for l in range(1, num_loops + 1)}, "inp_embed": outs[p_idx[inp_n]] if inp_n in p_idx else None, "half_inp": outs[p_idx[half_n]] if half_n in p_idx else None, "reg_bias": outs[p_idx[reg_n]] if reg_n in p_idx else None, "enc_out": outs[p_idx[enc_n]] if enc_n in p_idx else None, "cross_kv": cross, "region_logits": rlg, "pred_region": max(BANGLA_REGIONS, key=lambda r: rlg[r])}
            utt_cache[(reg, txt)] = ent; utterances.append(ent)
    clean_ok = sum(1 for p in pairs if utt_cache[(p["region_a"], p["text_a"])]["pred_region"] == p["region_a"])
    valid_n = sum(1 for p in pairs if utt_cache[(p["region_a"], p["text_a"])]["pred_region"] == p["region_a"] and utt_cache[(p["region_b"], p["text_b"])]["pred_region"] == p["region_b"])
    patching_by_m, qual = {}, []
    for pm in ("sequence_aligned", "mean_pooled_shift"):
        pls = {}
        for lnum in range(1, num_loops + 1):
            fl_all = fl_val = 0; rec_all, rec_val, lshifts = [], [], []
            h_nm, sfs, sins = lt[lnum - 1], sf_sess[lnum], set(sf_ins[lnum])
            for pidx, p in enumerate(pairs):
                ra, rb = p["region_a"], p["region_b"]; ca, cb = utt_cache[(ra, p["text_a"])], utt_cache[(rb, p["text_b"])]
                is_val = (ca["pred_region"] == ra) and (cb["pred_region"] == rb)
                ld_c, ld_s = ca["region_logits"][rb] - ca["region_logits"][ra], cb["region_logits"][rb] - cb["region_logits"][ra]
                feed = {h_nm: align_and_patch_sequence_np(ca["loop_h"][lnum], cb["loop_h"][lnum], mode=pm), **{k: val for k, val in (("src_mask", ca["src_mask"]), (half_n, ca["half_inp"]), (inp_n, ca["inp_embed"]), (reg_n, ca["reg_bias"])) if k and k in sins}}
                cp = sfs.run(None, feed)
                prlg = {r: float(_decoder_step0_logits(dec_sess, cp, ca["src_mask"], cfg)[reg_tok_ids[r]]) for r in BANGLA_REGIONS}
                ld_p, fl = prlg[rb] - prlg[ra], int(max(BANGLA_REGIONS, key=lambda r: prlg[r]) == rb)
                fl_all += fl; fl_val += fl if is_val else 0
                if (rec := compute_logit_diff_recovery(ld_c, ld_s, ld_p, min_delta=0.25)) is not None:
                    rec_all.append(rec)
                    if is_val: rec_val.append(rec)
                lshifts.append(ld_p - ld_c)
                if pm == "sequence_aligned" and pidx < 5:
                    hp, _, _ = _decode_from_cross_kv(dec_sess, cp, ca["src_mask"], cfg, pieces, mode="<dialect>", src_text=p["text_a"], max_new_tokens=64)
                    if len(qual) <= pidx:
                        ct, _, _ = _decode_from_cross_kv(dec_sess, ca["cross_kv"], ca["src_mask"], cfg, pieces, mode="<dialect>", src_text=p["text_a"], max_new_tokens=64)
                        st, _, _ = _decode_from_cross_kv(dec_sess, cb["cross_kv"], cb["src_mask"], cfg, pieces, mode="<dialect>", src_text=p["text_b"], max_new_tokens=64)
                        qual.append({"meaning_id": p["meaning_id"], "region_a": ra, "region_b": rb, "text_a": p["text_a"], "text_b": p["text_b"], "clean_output": ct, "source_output": st, "patched_outputs": {}})
                    qual[pidx]["patched_outputs"][f"loop_{lnum}"] = hp
            mr = statistics.mean(rec_all) if rec_all else 0.0
            pls[f"loop_{lnum}"] = {"loop": lnum, "patched_tensor": h_nm, "n_pairs": len(pairs), "n_valid_pairs": valid_n, "causal_region_flip_rate_pct": round(100.0 * fl_all / max(len(pairs), 1), 2), "causal_region_flip_rate_valid_pairs_pct": round(100.0 * fl_val / max(valid_n, 1), 2) if valid_n > 0 else None, "causal_logit_mediation_mean": round(mr, 4), "causal_logit_mediation_median": round(percentile(rec_all, 50.0) if rec_all else 0.0, 4), "causal_logit_mediation_valid_mean": round(statistics.mean(rec_val) if rec_val else mr, 4), "mean_logit_diff_shift": round(statistics.mean(lshifts), 4) if lshifts else 0.0}
        patching_by_m[pm] = {"peak_causal_mediation_loop": pls[max(pls, key=lambda k: pls[k]["causal_logit_mediation_mean"])]["loop"], "peak_region_flip_loop": pls[max(pls, key=lambda k: pls[k]["causal_region_flip_rate_pct"])]["loop"], "per_loop": pls}

    lbls, gids, lreps = [u["region"] for u in utterances], [u["meaning_id"] for u in utterances], {}
    if all(u["inp_embed"] is not None for u in utterances):
        lreps["loop_0_embed"] = [u["inp_embed"][0].mean(axis=0).astype(float).tolist() for u in utterances]
    for lnum in range(1, num_loops + 1):
        lreps[f"loop_{lnum}"] = [u["loop_h"][lnum][0].mean(axis=0).astype(float).tolist() for u in utterances]
    if all(u["enc_out"] is not None for u in utterances):
        lreps["final_enc_out"] = [u["enc_out"][0].mean(axis=0).astype(float).tolist() for u in utterances]
    probing = {ln: {"layer": ln, "n_utterances": len(utterances), "fisher_discriminant_ratio": compute_fisher_discriminant_ratio(mat, lbls), "silhouette_cosine": compute_silhouette_score(mat, lbls, metric="cosine"), "linear_probe_accuracy_pct": (pr := compute_grouped_ridge_probe_accuracy(mat, lbls, gids, ridge_lambda=1.0))["accuracy_pct"], "linear_probe_grouped_by_meaning": pr["grouped_by_meaning"], "linear_probe_folds": pr["n_folds"]} for ln, mat in lreps.items()}
    lkeys = [f"loop_{l}" for l in range(1, num_loops + 1)]
    return {"status": "ok", "dataset_source": ds_src, "threads": threads, "regions": list(BANGLA_REGIONS), "region_token_ids": reg_tok_ids, "n_parallel_groups": len(groups), "n_utterances_probed": len(utterances), "n_matched_pairs": len(pairs), "clean_region_accuracy_pct": round(100.0 * clean_ok / max(len(pairs), 1), 2), "valid_both_correct_pairs": valid_n, "probe_encoder_graph": probe_meta, "suffix_encoder_graphs": sf_reports, "causal_patching": patching_by_m["sequence_aligned"], "causal_patching_mean_pooled_ablation": patching_by_m["mean_pooled_shift"], "representation_probing": {"peak_fisher_loop": int(max(lkeys, key=lambda k: probing[k]["fisher_discriminant_ratio"]).replace("loop_", "")), "peak_linear_probe_loop": int(max(lkeys, key=lambda k: probing[k]["linear_probe_accuracy_pct"]).replace("loop_", "")), "per_layer": probing, "adjacent_loop_cka": [{"from_loop": l, "to_loop": l + 1, "linear_cka": compute_linear_cka(lreps[f"loop_{l}"], lreps[f"loop_{l + 1}"])} for l in range(1, num_loops)]}, "qualitative_counterfactuals": qual}


def run_experiment_roofline(models_dir: Path, threads: list[int], repeats: int, *, warmup: int = 3, seed: int = 20261209) -> dict[str, Any]:
    import numpy as np
    from shobdo import EarONNX, ReadONNX, SenseONNX, VoiceONNX
    from scripts._train_core import get_process_rss_mb
    engines_out: dict[str, Any] = {}
    def _bench(fn_init, fn_step):
        lats_by_t, rss_by_t, extra_by_t = {}, {}, {}
        for t in threads:
            ctx = fn_init(t)
            for w in range(warmup): fn_step(ctx, w, True)
            lats, extra = [], {}
            for r in range(repeats):
                t0 = time.perf_counter(); est = fn_step(ctx, r, False); lats.append((time.perf_counter() - t0) * 1000.0)
                if est:
                    for k, v in est.items(): extra[k] = extra.get(k, 0.0) + v
            cur_rss, peak_rss = get_process_rss_mb()
            lats_by_t[t], rss_by_t[t], extra_by_t[t] = lats, cur_rss, {"peak_rss_mb": peak_rss, **extra}
        return lats_by_t, rss_by_t, extra_by_t

    for eid, fname in (("voice_v2_lite", "shobdo-voice-v2-lite-int8.onnx"), ("voice_v2_pro", "shobdo-voice-v2-pro-int8.onnx")):
        if not (vp := models_dir / fname).is_file():
            engines_out[eid] = {"status": "missing_model", "file": fname}; continue
        lb, rb, eb = _bench(lambda t: VoiceONNX(vp, threads=t), lambda eng, idx, is_w: (lambda t0, ps: None if is_w else {"_wall": time.perf_counter() - t0, "_aud": len(ps[0]) / float(ps[1])})(time.perf_counter(), eng.speak(VOICE_ROOFLINE_PROBES[idx % len(VOICE_ROOFLINE_PROBES)], voice="in_female")))
        for t in threads:
            w_s, a_s = eb[t].pop("_wall", 1e-9), eb[t].pop("_aud", 0.0)
            eb[t].update({"rtf": round(w_s / max(a_s, 1e-9), 4), "realtime_factor_x": round(a_s / max(w_s, 1e-9), 2)})
        engines_out[eid] = {"status": "ok", "file": fname, **summarize_roofline_measurements(lb, rb, eb)}

    if all((models_dir / f).is_file() for f in ("shobdo-sense-meta.json", "shobdo-sense-encoder-int8.onnx", "shobdo-sense-decoder-int8.onnx")):
        s_probes = [(m, BUILTIN_SENSE_MODE_PROBES[m][0][0]) for m in SENSE_10_MODES]
        lb, rb, eb = _bench(lambda t: SenseONNX(models_dir, threads=t), lambda eng, idx, is_w: (lambda s: None if is_w else {"_ch": max(len(s), 1)})(eng.run(s_probes[idx % len(s_probes)][1], mode=s_probes[idx % len(s_probes)][0], max_new_tokens=48)))
        for t in threads: eb[t]["mean_chars_out"] = round(eb[t].pop("_ch", 0.0) / max(repeats, 1), 1)
        engines_out["sense_v2_10mode"] = {"status": "ok", "file": "shobdo-sense-encoder-int8.onnx+shobdo-sense-decoder-int8.onnx", **summarize_roofline_measurements(lb, rb, eb)}
    else:
        engines_out["sense_v2_10mode"] = {"status": "missing_model"}

    if (ear_p := models_dir / "shobdo-ear-fc22-int8.onnx").is_file():
        rng_np = np.random.default_rng(seed)
        def _einit(t):
            eng = EarONNX(ear_p, threads=t)
            return {"eng": eng, "cm": (rng_np.standard_normal((1, int(eng.meta.get("chunk_mel_frames", 32)), 80)) * 0.5).astype(np.float32), "c": eng.reset_caches(), "oi": {nm: idx for idx, nm in enumerate(getattr(eng, "_output_names", ()))}}
        def _estep(st, _i, _w):
            outs = st["eng"].session.run(None, {"mel": st["cm"], **st["c"]})
            st["c"] = {k: outs[st["oi"].get(f"next_{k}", i + 1)] for i, k in enumerate(st["eng"]._cache_names)}
        lb, rb, eb = _bench(_einit, _estep)
        for t in threads:
            mm = statistics.mean(lb[t]); eb[t].update({"streaming_rtf": round(mm / 320.0, 5), "realtime_factor_x": round(320.0 / max(mm, 1e-6), 2)})
        engines_out["ear_v14_320ms"] = {"status": "ok", "file": ear_p.name, **summarize_roofline_measurements(lb, rb, eb)}
    else:
        engines_out["ear_v14_320ms"] = {"status": "missing_model"}

    det_p, rec_p = models_dir / "shobdo-read-det-int8.onnx", models_dir / "shobdo-read-rec-int8.onnx"
    if det_p.is_file() and rec_p.is_file():
        det_in, rec_in = np.zeros((1, 3, 512, 512), dtype=np.float32), np.zeros((1, 3, 48, 320), dtype=np.float32)
        det_in[:, :, 120:160, 40:460], rec_in[:, :, 12:36, 16:304] = 0.85, 0.75
        def _rstep(eng, _i, is_w):
            t0 = time.perf_counter(); eng.det.run(None, {"image": det_in}); t1 = time.perf_counter()
            for _ in range(10): eng.rec.run(None, {"line_img": rec_in})
            return None if is_w else {"_det": (t1 - t0) * 1000.0, "_rec": (time.perf_counter() - t1) * 1000.0}
        lb, rb, eb = _bench(lambda t: ReadONNX(models_dir, threads=t), _rstep)
        for t in threads:
            eb[t]["mean_det_512_ms"], eb[t]["mean_rec_10lines_ms"] = round(eb[t].pop("_det", 0.0) / max(repeats, 1), 3), round(eb[t].pop("_rec", 0.0) / max(repeats, 1), 3)
        engines_out["read_v21_page"] = {"status": "ok", "file": f"{det_p.name}+{rec_p.name}", **summarize_roofline_measurements(lb, rb, eb)}
    else:
        engines_out["read_v21_page"] = {"status": "missing_model"}
    return {"status": "ok", "threads_requested": threads, "warmup": warmup, "repeats": repeats, "engines": engines_out}


def _decode_tensor_py_sampled(raw_bytes: bytes, rec: dict[str, Any], *, max_samples: int = 32768) -> tuple[list[float], list[int]] | None:
    dt, dims = rec["data_type"], list(rec["dims"])
    if rec["numel"] == 0:
        return None
    vals: list[float] | None = None
    if (rs := rec.get("raw_slice")) is not None:
        seg = memoryview(raw_bytes)[rs[0] : rs[1]]
        if dt in (1, 3, 11):
            a = std_array({1: "f", 3: "b", 11: "d"}[dt]); a.frombytes(seg); vals = [float(x) for x in a]
        elif dt == 2:
            vals = [float(b) for b in seg]
    elif rec.get("float_vals"): vals = [float(x) for x in rec["float_vals"]]
    elif rec.get("int32_vals"): vals = [float(v - 256 if (dt == 3 and v >= 128) else v) for v in rec["int32_vals"]]
    elif rec.get("double_vals"): vals = [float(x) for x in rec["double_vals"]]
    if vals is None:
        return None
    if len(vals) > max_samples:
        if len(dims) == 2 and dims[0] > 2 and dims[1] > 0:
            rows, cols = dims[0], dims[1]; kr = max(2, min(rows, max_samples // cols)); step = (rows - 1) / float(kr - 1)
            return [x for i in range(kr) for r in [int(round(i * step))] for x in vals[r * cols : (r + 1) * cols]], [kr, cols]
        step = len(vals) / float(max_samples)
        return [vals[int(i * step)] for i in range(max_samples)], [max_samples]
    return vals, dims


def _decode_tensor_np(np: Any, raw_bytes: bytes, rec: dict[str, Any]) -> Any | None:
    dt, dims = rec["data_type"], rec["dims"]
    if rec["numel"] == 0: return None
    dt_map = {1: np.float32, 2: np.uint8, 3: np.int8, 10: np.float16, 11: np.float64}
    if (rs := rec.get("raw_slice")) is not None and dt in dt_map: arr = np.frombuffer(memoryview(raw_bytes)[rs[0] : rs[1]], dtype=dt_map[dt])
    elif rec.get("float_vals"): arr = np.asarray(rec["float_vals"], dtype=np.float32)
    elif rec.get("int32_vals"): arr = np.asarray([v - 256 if (dt == 3 and v >= 128) else v for v in rec["int32_vals"]], dtype=np.float32)
    elif rec.get("double_vals"): arr = np.asarray(rec["double_vals"], dtype=np.float64)
    else: return None
    return arr.reshape(dims) if dims else arr.reshape(())


def _new_ptq_acc(with_out: bool) -> dict[str, dict[str, Any]]:
    return {m: {"tensor_count": 0, "total_params": 0, "int8_params": 0, "fp32_params": 0, "sqnr_ws": 0.0, "sqnr_wt": 0, "dyn": [], "kurt": [], **({"out": []} if with_out else {})} for m in PTQ_MODULES}


def _finalize_ptq_mods(acc: dict[str, dict[str, Any]], with_out: bool) -> dict[str, dict[str, Any]]:
    raw = {
        m: {
            "tensor_count": bk["tensor_count"], "total_params": (tp := bk["total_params"]), "int8_params": bk["int8_params"], "fp32_params": bk["fp32_params"],
            "int8_param_share_pct": round(100.0 * bk["int8_params"] / max(tp, 1), 2) if tp > 0 else 0.0, "fp32_param_share_pct": round(100.0 * bk["fp32_params"] / max(tp, 1), 2) if tp > 0 else 0.0,
            "weight_sqnr_db": round(bk["sqnr_ws"] / bk["sqnr_wt"] if bk["sqnr_wt"] > 0 else 48.16, 2), "dynamic_range_db": round(max(bk["dyn"]) if bk["dyn"] else 0.0, 2),
            "excess_kurtosis": round(max(bk["kurt"]) if bk["kurt"] else 0.0, 4), **({"max_outlier_ratio": round(max(bk["out"]) if bk["out"] else 1.0, 4)} if with_out else {}),
        }
        for m, bk in acc.items()
    }
    return rank_module_ptq_sensitivity(raw)


def analyze_shard_ptq_anatomy(onnx_path: Path, *, family: str = "", label: str = "") -> dict[str, Any]:
    from shobdo_interp.onnx_graph_analyzer import analyze_onnx_shard
    from scripts._train_core import try_import_numpy
    base, topo = analyze_onnx_shard(onnx_path, family=family, label=label), parse_onnx_graph_topology_py(onnx_path, extract_raw=True)
    raw_bytes, inits_by_name, consumers, np_mod, acc, treps = topo["_raw_bytes"], {t["name"]: t for t in topo["initializers"]}, defaultdict(list), try_import_numpy(), _new_ptq_acc(True), []
    for n in topo["nodes"]:
        for inp in n["inputs"]: consumers[inp].append((n["op"], n["name"]))
    for t in topo["initializers"]:
        nm, dt, numel = t["name"], t["data_type"], int(t["numel"])
        if dt not in (1, 2, 3, 10, 11) or nm.endswith(("_scale", "_zero_point")) or numel <= 0: continue
        mod, is_i8 = classify_tensor_module(nm, consumers.get(nm, []), model_family=family), dt in (2, 3)
        b = acc[mod]; b["tensor_count"] += 1; b["total_params"] += numel; b["int8_params" if is_i8 else "fp32_params"] += numel
        if numel >= 16:
            bn = nm[:-len("_quantized")] if nm.endswith("_quantized") else nm
            sc_r, zp_r, st = (inits_by_name.get(f"{bn}_scale") if is_i8 else None), (inits_by_name.get(f"{bn}_zero_point") if is_i8 else None), None
            if np_mod is not None:
                if (arr := _decode_tensor_np(np_mod, raw_bytes, t)) is not None:
                    st = _compute_sqnr_and_stats_np(np_mod, arr, is_quantized=is_i8, scale=_decode_tensor_np(np_mod, raw_bytes, sc_r) if sc_r else None, zp=_decode_tensor_np(np_mod, raw_bytes, zp_r) if zp_r else None)
            elif (dec := _decode_tensor_py_sampled(raw_bytes, t, max_samples=16384)) is not None:
                vp, ed = dec
                st = compute_int8_quantized_sqnr_db(vp, ed, (sd[0] if (sd := _decode_tensor_py_sampled(raw_bytes, sc_r, max_samples=16384)) else [1.0]), (zd[0] if (zp_r and (zd := _decode_tensor_py_sampled(raw_bytes, zp_r, max_samples=16384))) else [0.0])) if (is_i8 and sc_r is not None) else compute_fp32_simulated_ptq_sqnr_db(vp, ed)
            if st is not None:
                b["sqnr_ws"] += st["sqnr_db"] * numel; b["sqnr_wt"] += numel; b["dyn"].append(st["dynamic_range_db"]); b["kurt"].append(st["excess_kurtosis"]); b["out"].append(st["outlier_ratio"])
                treps.append({"name": nm, "module": mod, "dtype": t["dtype"], "numel": numel, "weight_sqnr_db": st["sqnr_db"], "dynamic_range_db": st["dynamic_range_db"], "excess_kurtosis": st["excess_kurtosis"]})
    treps.sort(key=lambda r: (r["weight_sqnr_db"], -r["dynamic_range_db"]))
    return {"status": "ok", "file": base["file"], "family": family, "label": label, "file_mb": base["file_mb"], "under_30mb_cap": base["under_30mb_cap"], "total_nodes": base["total_nodes"], "total_params": base["float_and_quant_params"], "int8_param_share_pct": base["quant_param_coverage_pct"], "fp32_param_share_pct": round(100.0 - base["quant_param_coverage_pct"], 2), "compression_ratio_x": base["compression_ratio_x"], "forbidden_ops": base["forbidden_ops"], "modules": _finalize_ptq_mods(acc, True), "most_sensitive_tensors": treps[:5]}


def run_experiment_ptq(models_dir: Path) -> dict[str, Any]:
    shards_out, missing, s_acc = {}, [], _new_ptq_acc(False)
    for spec in SHIPPED_SHARDS:
        sid, p = spec["id"], models_dir / spec["filename"]
        if not p.is_file():
            missing.append(spec["filename"]); shards_out[sid] = {"status": "missing_model", "file": spec["filename"], "family": spec["family"]}; continue
        rep = analyze_shard_ptq_anatomy(p, family=spec["family"], label=spec["label"])
        rep["quant_strategy"] = spec["quant_strategy"]; shards_out[sid] = rep
        for mod, mi in rep["modules"].items():
            ac, tp = s_acc[mod], int(mi["total_params"])
            ac["tensor_count"] += int(mi["tensor_count"]); ac["total_params"] += tp; ac["int8_params"] += int(mi["int8_params"]); ac["fp32_params"] += int(mi["fp32_params"])
            if tp > 0:
                ac["sqnr_ws"] += float(mi["weight_sqnr_db"]) * tp; ac["sqnr_wt"] += tp; ac["dyn"].append(float(mi["dynamic_range_db"])); ac["kurt"].append(float(mi["excess_kurtosis"]))
    return {"status": "ok" if len(missing) < len(SHIPPED_SHARDS) else "missing_models", "shards_audited": len(SHIPPED_SHARDS) - len(missing), "shards_expected": len(SHIPPED_SHARDS), "missing_files": missing, "suite_module_anatomy": _finalize_ptq_mods(s_acc, False), "shards": shards_out}


def _runtime_pkgs() -> dict[str, bool]:
    from scripts._train_core import detect_runtime_packages
    return detect_runtime_packages(("numpy", "onnx", "onnxruntime", "torch", "huggingface_hub"))


def build_dry_run_payload(models_dir: Path, experiments: list[str], threads: list[int], repeats: int, seed: int) -> dict[str, Any]:
    rng, enc_path = random.Random(seed), models_dir / "shobdo-sense-encoder-int8.onnx"
    if enc_path.is_file():
        loop_disc = discover_sense_encoder_loops(enc_path, expected_loops=4)
    else:
        lt = [f"/encoder/blocks.5{'' if l == 1 else f'_{l - 1}'}/Mul_13_output_0" for l in range(1, 5)]
        loop_disc = {"encoder_file": "shobdo-sense-encoder-int8.onnx", "total_nodes": 4770, "total_initializers": 165, "discovery_method": "dry_run_synthetic_schema", "num_loops": 4, "loop_tensors": lt, "loop_tensor_map": {f"loop_{i}": t for i, t in enumerate(lt, start=1)}, "inp_embed_tensor": "/encoder/Mul_output_0", "half_inp_tensor": "/encoder/Mul_2_output_0", "mask_unsqueeze_tensor": "/encoder/Unsqueeze_output_0", "enc_out_tensor": "/encoder/Mul_5_output_0", "final_norm_start_node_idx": 4553, "graph_inputs": ["src_ids", "src_feats", "src_mask"], "cross_kv_outputs": [f"cross_{kv}_{i}" for i in range(8) for kv in ("k", "v")], "aux_heads": {"loop2_region_logits_present": False, "loop2_region_logits_tensor": None, "halt_logits_present": False, "halt_logits_tensor": None, "decoder_step0_region_tokens_available": True}, "early_exit_plan": {f"loop_{l}": {"loop": l, "tensor_name": lt[l - 1], "relative_encoder_flops": round(l / 4.0, 4), "actual_matmul_ratio": round((17 + 24 * l) / 113.0, 4)} for l in range(1, 5)}, "suffix_patching_plan": {f"from_loop_{l}": {"patch_loop": l, "boundary_inputs": ["src_mask"]} for l in range(1, 5)}}
    exp_out: dict[str, Any] = {}
    if "act" in experiments:
        mcurves = {"<punct>": (2.1, 1.3, 1.2, 1.2), "<norm>": (6.4, 2.2, 1.9, 1.8), "<g2p>": (1.8, 0.9, 0.8, 0.8), "<roman>": (4.5, 2.1, 1.7, 1.6), "<fix>": (7.2, 3.1, 2.3, 2.1), "<bn>": (12.4, 5.8, 3.4, 2.9), "<mix>": (16.2, 8.9, 4.9, 3.6), "<dialect>": (34.5, 22.8, 19.6, 18.2), "<register>": (14.8, 7.6, 4.4, 3.3), "<en>": (28.1, 17.5, 12.1, 9.8)}
        pm_syn = {m: {f"loop_{l}": {"loop": l, "n_probes": len(BUILTIN_SENSE_MODE_PROBES[m]), "cer_pct": mcurves[m][l - 1], "exact_pct": round(max(0.0, 100.0 - mcurves[m][l - 1] * 2.5), 2), "agreement_with_loop4_pct": round(max(15.0, min(100.0, 100.0 - (mcurves[m][l - 1] - mcurves[m][3]) * 5.0)), 2), "cer_vs_loop4_pct": round(max(0.0, mcurves[m][l - 1] - mcurves[m][3]), 2), "encoder_ms": (em := round(5.5 * l + 1.2, 3)), "encoder_p50_ms": em, "total_ms": round(em + 42.0, 3), "relative_encoder_flops": round(l / 4.0, 4), "actual_matmul_ratio": loop_disc["early_exit_plan"][f"loop_{l}"]["actual_matmul_ratio"], "encoder_speedup_vs_loop4": round((5.5 * 4 + 1.2) / em, 3)} for l in range(1, 5)} for m in SENSE_10_MODES}
        exp_out["act"] = {"status": "dry_run_synthetic", "dataset_source": "builtin_curated_synthetic", "threads": 1, "loop_boundary_tensors": loop_disc["loop_tensor_map"], "aux_heads": loop_disc["aux_heads"], "per_mode": pm_syn, "pareto_summary": compute_act_pareto_summary(pm_syn, cer_tolerance_pp=1.0)}
    if "patching" in experiments:
        pairs = build_matched_dialect_pairs(list(BUILTIN_DIALECT_PARALLEL_GROUPS), max_pairs_per_direction=2, seed=seed)
        align_and_patch_sequence_py([[0.1] * 8] * 5, [[0.4] * 8] * 7, mode="sequence_aligned"); align_and_patch_sequence_py([[0.1] * 8] * 5, [[0.4] * 8] * 7, mode="mean_pooled_shift")
        dim, r_cent = 12, {reg: [1.8 if (j % len(BANGLA_REGIONS)) == ri else -0.2 for j in range(12)] for ri, reg in enumerate(BANGLA_REGIONS)}
        s_lbls, s_grps = [reg for _ in BUILTIN_DIALECT_PARALLEL_GROUPS for reg in BANGLA_REGIONS], [g["meaning_id"] for g in BUILTIN_DIALECT_PARALLEL_GROUPS for _ in BANGLA_REGIONS]
        syn_reps, p_layers = {}, {}
        for lnum, gain in ((1, 0.75), (2, 1.65), (3, 1.15), (4, 0.85)):
            mat = [[gain * r_cent[reg][j] + rng.gauss(0.0, 0.55) for j in range(dim)] for reg in s_lbls]
            syn_reps[f"loop_{lnum}"], pr = mat, compute_grouped_ridge_probe_accuracy(mat, s_lbls, s_grps, ridge_lambda=1.0)
            p_layers[f"loop_{lnum}"] = {"layer": f"loop_{lnum}", "n_utterances": len(s_lbls), "fisher_discriminant_ratio": compute_fisher_discriminant_ratio(mat, s_lbls), "silhouette_cosine": compute_silhouette_score(mat, s_lbls, metric="cosine"), "linear_probe_accuracy_pct": pr["accuracy_pct"], "linear_probe_grouped_by_meaning": pr["grouped_by_meaning"], "linear_probe_folds": pr["n_folds"]}
        sp_loops = {f"loop_{l}": {"loop": l, "patched_tensor": loop_disc["loop_tensors"][l - 1], "n_pairs": len(pairs), "n_valid_pairs": len(pairs), "causal_region_flip_rate_pct": {1: 45.0, 2: 87.5, 3: 75.0, 4: 65.0}[l], "causal_region_flip_rate_valid_pairs_pct": {1: 45.0, 2: 87.5, 3: 75.0, 4: 65.0}[l], "causal_logit_mediation_mean": (rv := compute_logit_diff_recovery(-4.0, 4.0, -4.0 + 8.0 * {1: 0.42, 2: 0.84, 3: 0.71, 4: 0.62}[l]) or 0.0), "causal_logit_mediation_median": rv, "causal_logit_mediation_valid_mean": rv, "mean_logit_diff_shift": round(8.0 * {1: 0.42, 2: 0.84, 3: 0.71, 4: 0.62}[l], 4)} for l in range(1, 5)}
        exp_out["patching"] = {"status": "dry_run_synthetic", "dataset_source": "builtin_curated_synthetic", "threads": 1, "regions": list(BANGLA_REGIONS), "region_token_ids": {r: i + 3 for i, r in enumerate(BANGLA_REGIONS)}, "n_parallel_groups": len(BUILTIN_DIALECT_PARALLEL_GROUPS), "n_utterances_probed": len(s_lbls), "n_matched_pairs": len(pairs), "clean_region_accuracy_pct": 100.0, "valid_both_correct_pairs": len(pairs), "causal_patching": {"peak_causal_mediation_loop": 2, "peak_region_flip_loop": 2, "per_loop": sp_loops}, "representation_probing": {"peak_fisher_loop": int(max((f"loop_{l}" for l in range(1, 5)), key=lambda k: p_layers[k]["fisher_discriminant_ratio"]).replace("loop_", "")), "peak_linear_probe_loop": int(max((f"loop_{l}" for l in range(1, 5)), key=lambda k: p_layers[k]["linear_probe_accuracy_pct"]).replace("loop_", "")), "per_layer": p_layers, "adjacent_loop_cka": [{"from_loop": l, "to_loop": l + 1, "linear_cka": compute_linear_cka(syn_reps[f"loop_{l}"], syn_reps[f"loop_{l + 1}"])} for l in range(1, 4)]}}
    if "roofline" in experiments:
        especs, n_rep = {"voice_v2_lite": (95.0, 0.72, 118.0), "voice_v2_pro": (132.0, 0.76, 126.0), "sense_v2_10mode": (148.0, 0.84, 185.0), "ear_v14_320ms": (8.6, 0.15, 108.0), "read_v21_page": (175.0, 0.80, 142.0)}, max(5, min(repeats, 25))
        syn_engs = {eid: {"status": "dry_run_synthetic", **summarize_roofline_measurements({t: [max(0.5, especs[eid][0] * ((1.0 - especs[eid][1]) + especs[eid][1] / t) * (1.0 + (0.04 * max(0, t - 2) if especs[eid][0] < 20.0 else 0.015 * max(0, t - 4))) * (1.0 + rng.gauss(0.0, 0.045))) for _ in range(n_rep)] for t in threads}, {t: round(especs[eid][2] + 2.5 * t, 2) for t in threads})} for eid in ROOFLINE_ENGINES}
        exp_out["roofline"] = {"status": "dry_run_synthetic", "threads_requested": threads, "warmup": 3, "repeats": repeats, "engines": syn_engs}
    if "ptq" in experiments:
        from shobdo_interp.onnx_graph_analyzer import analyze_onnx_shard
        dsp_w = [rng.gauss(0.0, 0.03) for _ in range(256)]; dsp_w[0], dsp_w[17] = 16.0, -14.5
        smap = {
            "dsp_vocoder": (compute_fp32_simulated_ptq_sqnr_db(dsp_w, [16, 16]), 6, 26246, 0),
            "attention": (compute_int8_quantized_sqnr_db([float(rng.randint(35, 220)) for _ in range(256)], [16, 16], [0.008] * 16, [128.0] * 16), 84, 18200000, 18100000),
            "ffn": (compute_int8_quantized_sqnr_db([float(rng.randint(20, 235)) for _ in range(256)], [16, 16], [0.009] * 16, [128.0] * 16), 112, 31500000, 31200000),
            "conv": (compute_fp32_simulated_ptq_sqnr_db([rng.uniform(-0.25, 0.25) for _ in range(256)], [16, 16]), 68, 1950000, 0),
            "embedding": (compute_fp32_simulated_ptq_sqnr_db([rng.gauss(0.0, 0.12) for _ in range(256)], [16, 16]), 8, 120000, 0),
            "output_head": (compute_fp32_simulated_ptq_sqnr_db([rng.gauss(0.0, 0.18) for _ in range(256)], [16, 16]), 10, 4550000, 4240000),
            "norm": (compute_fp32_simulated_ptq_sqnr_db([1.0 + rng.gauss(0.0, 0.04) for _ in range(64)], [64]), 96, 48000, 0),
        }
        suite_raw = {m: {"tensor_count": tc, "total_params": tp, "int8_params": ip, "fp32_params": tp - ip, "int8_param_share_pct": round(100.0 * ip / tp, 2), "fp32_param_share_pct": round(100.0 * (tp - ip) / tp, 2), "weight_sqnr_db": st["sqnr_db"], "dynamic_range_db": st["dynamic_range_db"], "excess_kurtosis": st["excess_kurtosis"]} for m, (st, tc, tp, ip) in smap.items()}
        shards_dry = {sp["id"]: ({"status": "dry_run_header_only", "file": (a := analyze_onnx_shard(models_dir / sp["filename"], family=sp["family"], label=sp["label"]))["file"], "family": sp["family"], "file_mb": a["file_mb"], "under_30mb_cap": a["under_30mb_cap"], "total_nodes": a["total_nodes"], "total_params": a["float_and_quant_params"], "int8_param_share_pct": a["quant_param_coverage_pct"], "fp32_param_share_pct": round(100.0 - a["quant_param_coverage_pct"], 2)} if (models_dir / sp["filename"]).is_file() else {"status": "dry_run_missing_on_disk", "file": sp["filename"], "family": sp["family"]}) for sp in SHIPPED_SHARDS}
        exp_out["ptq"] = {"status": "dry_run_synthetic", "shards_expected": len(SHIPPED_SHARDS), "suite_module_anatomy": rank_module_ptq_sensitivity(suite_raw), "shards": shards_dry}
    return {"experiment_id": EXPERIMENT_ID, "schema_version": SCHEMA_VERSION, "dry_run": True, "seed": seed, "experiments_requested": experiments, "threads_requested": threads, "repeats": repeats, "models_dir": str(models_dir), "environment": {"platform": f"{platform.system()} {platform.release()} ({platform.machine()})", "cpu_count": os.cpu_count() or 1, "python": platform.python_version(), "runtime_packages": _runtime_pkgs()}, "onnx_loop_discovery": loop_disc, "experiments": exp_out}


def _parse_csv_unique(raw: str, flag: str, fn) -> list[Any]:
    items = [t.strip() for t in raw.split(",") if t.strip()]
    if not items:
        raise ValueError(f"{flag} must specify at least one item")
    out: list[Any] = []
    for it in items:
        if (val := fn(it)) not in out:
            out.append(val)
    return out


def parse_csv_experiments(raw: str) -> list[str]:
    return _parse_csv_unique(raw, "--experiments", lambda s: s.lower() if s.lower() in ALL_EXPERIMENTS else (_ for _ in ()).throw(ValueError(f"Unknown experiment {s.lower()!r}; valid choices: {', '.join(ALL_EXPERIMENTS)}")))


def parse_csv_threads(raw: str) -> list[int]:
    return _parse_csv_unique(raw, "--threads", lambda s: int(s) if int(s) >= 1 else (_ for _ in ()).throw(ValueError(f"Thread count must be >= 1, got {int(s)}")))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EXP-INTERP-002: Causal Mechanistic Interpretability, Universal Transformer ACT, Roofline & PTQ suite.")
    p.add_argument("--models-dir", type=Path, default=REPO_ROOT / "web" / "models")
    p.add_argument("--out-dir", type=Path, default=Path("/content/shobdo/out"))
    p.add_argument("--work-dir", type=Path, default=Path("/content/shobdo/interp2_work"))
    p.add_argument("--experiments", type=str, default="act,patching,roofline,ptq")
    p.add_argument("--repeats", type=int, default=25); p.add_argument("--threads", type=str, default="1,2,4,8"); p.add_argument("--seed", type=int, default=20261209); p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    from scripts._train_core import assert_finite_json, ensure_pkgs, write_strict_json
    t0, args = time.perf_counter(), build_parser().parse_args(argv)
    try:
        experiments, threads = parse_csv_experiments(args.experiments), parse_csv_threads(args.threads)
    except ValueError as exc:
        print(f"[{EXPERIMENT_ID}] Argument error: {exc}", file=sys.stderr); return 2
    if args.repeats < 1:
        print(f"[{EXPERIMENT_ID}] --repeats must be >= 1, got {args.repeats}", file=sys.stderr); return 2
    if args.dry_run:
        payload = build_dry_run_payload(args.models_dir, experiments, threads, args.repeats, args.seed)
    else:
        if (need := [p for p in ("numpy", "onnxruntime") if any(e in experiments for e in ("act", "patching", "roofline"))] + (["onnx"] if any(e in experiments for e in ("act", "patching")) else [])):
            ensure_pkgs(need, tag=EXPERIMENT_ID)
        args.work_dir.mkdir(parents=True, exist_ok=True); pkgs, enc_p = _runtime_pkgs(), args.models_dir / "shobdo-sense-encoder-int8.onnx"
        ld = discover_sense_encoder_loops(enc_p, expected_loops=4) if enc_p.is_file() else {"status": "missing_encoder", "encoder_file": enc_p.name}
        exp_out = {
            key: ({"status": "skipped_missing_runtime", "missing_packages": miss} if (miss := [p for p in req_p if not pkgs[p]]) else ({"status": "missing_model", "file": enc_p.name} if key in ("act", "patching") and "loop_tensors" not in ld else fn()))
            for key, req_p, fn in (("act", ("numpy", "onnx", "onnxruntime"), lambda: run_experiment_act(args.models_dir, args.work_dir, ld, seed=args.seed)), ("patching", ("numpy", "onnx", "onnxruntime"), lambda: run_experiment_patching(args.models_dir, args.work_dir, ld, seed=args.seed)), ("roofline", ("numpy", "onnxruntime"), lambda: run_experiment_roofline(args.models_dir, threads, args.repeats, seed=args.seed)), ("ptq", (), lambda: run_experiment_ptq(args.models_dir)))
            if key in experiments
        }
        payload = {"experiment_id": EXPERIMENT_ID, "schema_version": SCHEMA_VERSION, "dry_run": False, "seed": args.seed, "experiments_requested": experiments, "threads_requested": threads, "repeats": args.repeats, "models_dir": str(args.models_dir), "environment": {"platform": f"{platform.system()} {platform.release()} ({platform.machine()})", "cpu_count": os.cpu_count() or 1, "python": platform.python_version(), "runtime_packages": pkgs}, "onnx_loop_discovery": ld, "experiments": exp_out}
    payload["elapsed_s"] = round(time.perf_counter() - t0, 3); assert_finite_json(payload)
    out_path = write_strict_json(args.out_dir / OUTPUT_FILENAME, payload, sanitize=False)
    print(f"[{EXPERIMENT_ID}] Wrote strict JSON (dry_run={payload['dry_run']}, elapsed={payload['elapsed_s']}s) -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
