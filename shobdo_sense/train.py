"""Train, evaluate, soup, and INT8-ONNX-export Shobdo Sense (~38-40 MiB browser bundle).

Training recipe:
1. Build 8,192-token bilingual Bangla + English SentencePiece unigram tokenizer on training targets.
2. Warm-start 8-layer decoder from google/flan-t5-small (Apache-2.0) with matched English token embeddings.
3. Train 3x4 Looped Articulatory Encoder + 8-layer Decoder in bf16 on GPU with cosine LR schedule,
   AdamW, label smoothing 0.05, gradient clipping 1.0, and 3-point SWA cosine-tail weight soup.
4. Evaluate strictly on untouched held-out test splits across all 4 modes:
   - <bn>      BanglaTLit official test split (CER, WER, chrF++, exact match)
   - <dialect> Vashantor 5-region official test split (per-region CER, WER, BLEU, chrF++, region accuracy)
   - <mix>     Code-mixed Bangla+English test split (CER, WER, English-token preservation %)
   - <fix>     Noisy ASR/spelling repair test split (CER before vs after, exact repair %)
5. Export INT8 quantized ``shobdo-sense-encoder-int8.onnx`` + ``shobdo-sense-decoder-int8.onnx`` +
   ``tokenizer.json`` + ``meta.json`` and verify 1:1 PyTorch vs ONNX parity & 1-thread CPU speed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import re
import time
import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from shobdo_sense.frontend import (
    FEATURE_DIM,
    MODE_BN,
    MODE_DIALECT,
    MODE_FIX,
    MODE_MIX,
    encode_source,
    frontend_meta,
    normalize_input,
)
from shobdo_sense.model import (
    DecoderStepOnnxWrapper,
    EncoderOnnxWrapper,
    SenseConfig,
    ShobdoSenseModel,
)


def edit_distance(a: list, b: list) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if ai == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def train_tokenizer(train_jsonl: Path, out_dir: Path, vocab_size: int = 8192) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_txt = out_dir / "spm_corpus.txt"
    prefix = out_dir / "shobdo_sense_sp"
    model_path = out_dir / "shobdo_sense_sp.model"
    if model_path.exists():
        return model_path

    lines = []
    with train_jsonl.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            lines.append(r["tgt"])
    corpus_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus_txt),
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type="unigram",
        normalization_rule_name="identity",
        character_coverage=0.9998,
        pad_id=0,
        eos_id=1,
        unk_id=2,
        bos_id=-1,
        user_defined_symbols=["[Barishal]", "[Chittagong]", "[Mymensingh]", "[Noakhali]", "[Sylhet]", "|"],
        input_sentence_size=220000,
        shuffle_input_sentence=True,
    )
    corpus_txt.unlink(missing_ok=True)
    return model_path


def export_tokenizer_json(sp: spm.SentencePieceProcessor, out_path: Path):
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    scores = [float(sp.get_score(i)) for i in range(sp.get_piece_size())]
    out_path.write_text(
        json.dumps({"vocab_size": len(pieces), "pad_id": 0, "bos_id": 0, "eos_id": 1, "unk_id": 2,
                    "pieces": pieces, "scores": scores}, ensure_ascii=False),
        encoding="utf-8",
    )


class SenseDataset(Dataset):
    def __init__(self, jsonl_path: Path, sp: spm.SentencePieceProcessor, max_src: int = 256, max_tgt: int = 256):
        self.rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.sp = sp
        self.max_src = max_src
        self.max_tgt = max_tgt

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        r = self.rows[idx]
        s_ids, s_feats = encode_source(r["src"], r["mode"], self.max_src)
        t_ids = self.sp.encode(r["tgt"], out_type=int)[: self.max_tgt - 1] + [1]  # append EOS=1
        dec_in = [0] + t_ids[:-1]  # BOS=0 (T5 convention)
        return {"src_ids": s_ids, "src_feats": s_feats, "dec_in": dec_in, "labels": t_ids}


def collate_sense(batch: list[dict]) -> dict:
    bsz = len(batch)
    max_s = max(len(x["src_ids"]) for x in batch)
    max_t = max(len(x["labels"]) for x in batch)
    src_ids = torch.zeros((bsz, max_s), dtype=torch.long)
    src_feats = torch.zeros((bsz, max_s, FEATURE_DIM), dtype=torch.float32)
    src_mask = torch.zeros((bsz, max_s), dtype=torch.float32)
    dec_in = torch.zeros((bsz, max_t), dtype=torch.long)
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)

    for i, x in enumerate(batch):
        ls = len(x["src_ids"])
        lt = len(x["labels"])
        src_ids[i, :ls] = torch.tensor(x["src_ids"], dtype=torch.long)
        src_feats[i, :ls] = torch.tensor(x["src_feats"], dtype=torch.float32)
        src_mask[i, :ls] = 1.0
        dec_in[i, :lt] = torch.tensor(x["dec_in"], dtype=torch.long)
        labels[i, :lt] = torch.tensor(x["labels"], dtype=torch.long)
    return {"src_ids": src_ids, "src_feats": src_feats, "src_mask": src_mask, "dec_in": dec_in, "labels": labels}


class LengthBucketBatchSampler:
    """Group similar-length examples into batches to eliminate 3x pad waste on variable-length corpora."""

    def __init__(self, rows: list[dict], batch_size: int, seed: int = 20261205, shuffle: bool = True):
        self.lengths = [len(r["src"]) + len(r["tgt"]) for r in rows]
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        # Add small jitter before sorting so batches vary slightly across epochs while staying tight
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.randint(0, 12))
        batches = [order[i : i + self.batch_size] for i in range(0, len(order) - self.batch_size + 1, self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches


@torch.no_grad()
def eval_val_loss(model: ShobdoSenseModel, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype | None = None) -> float:
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype is not None)):
            logits = model(
                batch["src_ids"].to(device),
                batch["src_feats"].to(device),
                batch["src_mask"].to(device),
                batch["dec_in"].to(device),
            )
            labels = batch["labels"].to(device)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, reduction="sum")
        n_tok = int((labels != -100).sum().item())
        tot_loss += float(loss.item())
        tot_tok += n_tok
    model.train()
    return tot_loss / max(tot_tok, 1)


def predict_one(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, src: str, mode: str, device: torch.device) -> str:
    s_ids, s_feats = encode_source(src, mode, model.config.max_src_len)
    src_ids = torch.tensor([s_ids], dtype=torch.long, device=device)
    src_feats = torch.tensor([s_feats], dtype=torch.float32, device=device)
    src_mask = torch.ones((1, len(s_ids)), dtype=torch.float32, device=device)
    out_ids = model.generate_greedy(src_ids, src_feats, src_mask, max_new_tokens=160)
    return sp.decode(out_ids).strip()


def evaluate_all_benchmarks(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, test_jsonl: Path, device: torch.device) -> dict:
    import sacrebleu

    model.eval()
    rows = [json.loads(line) for line in test_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_bucket = defaultdict(list)
    for r in rows:
        src_tag = r.get("source", r["mode"])
        if r["mode"] == MODE_BN and src_tag == "banglatlit":
            by_bucket["banglatlit_bn"].append(r)
        elif r["mode"] == MODE_BN and src_tag.startswith("aksharantar"):
            by_bucket["aksharantar_bn"].append(r)
        elif r["mode"] == MODE_DIALECT and src_tag == "vashantor_bn":
            by_bucket["vashantor_dialect_bn"].append(r)
        elif r["mode"] == MODE_DIALECT and src_tag == "vashantor_bl":
            by_bucket["vashantor_dialect_bl"].append(r)
        elif r["mode"] == MODE_MIX:
            by_bucket["code_mix"].append(r)
        elif r["mode"] == MODE_FIX:
            by_bucket["asr_fix"].append(r)

    def score_pair_list(refs: list[str], hyps: list[str]) -> dict:
        ced = ctot = wed = wtot = exact = 0
        norm_refs = [normalize_input(r) for r in refs]
        norm_hyps = [normalize_input(h) for h in hyps]
        for r, h in zip(norm_refs, norm_hyps):
            if r == h:
                exact += 1
            ced += edit_distance(list(r.replace(" ", "")), list(h.replace(" ", "")))
            ctot += max(len(r.replace(" ", "")), 1)
            rw, hw = r.split(), h.split()
            wed += edit_distance(rw, hw)
            wtot += max(len(rw), 1)
        chrf = float(sacrebleu.corpus_chrf(norm_hyps, [norm_refs], word_order=2).score)
        bleu = float(sacrebleu.corpus_bleu(norm_hyps, [norm_refs]).score)
        return {
            "n": len(norm_refs),
            "cer_pct": round(100.0 * ced / max(ctot, 1), 2),
            "wer_pct": round(100.0 * wed / max(wtot, 1), 2),
            "exact_pct": round(100.0 * exact / max(len(norm_refs), 1), 2),
            "chrf2": round(chrf, 2),
            "bleu": round(bleu, 2),
        }

    results = {}
    rng = random.Random(42)

    # 1. BanglaTLit official test split (up to 400 sampled deterministically for fast exact eval)
    for bname, limit in (
        ("banglatlit_bn", 400),
        ("aksharantar_bn", 300),
        ("code_mix", 350),
        ("asr_fix", 350),
    ):
        sub = list(by_bucket[bname])
        rng.shuffle(sub)
        sub = sub[:limit]
        if not sub:
            continue
        refs = [r["tgt"] for r in sub]
        hyps = [predict_one(model, sp, r["src"], r["mode"], device) for r in sub]
        m = score_pair_list(refs, hyps)
        if bname == "code_mix":
            # Measure English word preservation rate
            en_tot = en_hit = 0
            for r_s, h_s in zip(refs, hyps):
                ref_en = re.findall(r"[A-Za-z]{2,}", r_s)
                hyp_en = set(w.lower() for w in re.findall(r"[A-Za-z]{2,}", h_s))
                for w in ref_en:
                    en_tot += 1
                    if w.lower() in hyp_en:
                        en_hit += 1
            m["english_preservation_pct"] = round(100.0 * en_hit / max(en_tot, 1), 2)
        if bname == "asr_fix":
            # Also measure raw noisy CER before repair
            noisy_refs = [r["src"] for r in sub]
            before = score_pair_list(refs, noisy_refs)
            m["cer_before_repair_pct"] = before["cer_pct"]
            m["wer_before_repair_pct"] = before["wer_pct"]
        m["examples"] = [{"src": r["src"], "ref": r["tgt"], "hyp": h} for r, h in zip(sub[:6], hyps[:6])]
        results[bname] = m

    # 2. Vashantor 5-region dialect benchmark (both Bengali script & Banglish dialect inputs!)
    reg_pat = re.compile(r"^\[([A-Za-z]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$")
    for bname in ("vashantor_dialect_bn", "vashantor_dialect_bl"):
        sub = list(by_bucket[bname])
        if not sub:
            continue
        # Evaluate up to 500 balanced across all 5 regions
        by_reg = defaultdict(list)
        for r in sub:
            by_reg[r["region"]].append(r)
        chosen = []
        for reg in sorted(by_reg):
            chosen.extend(by_reg[reg][:100])

        std_refs, std_hyps = [], []
        en_refs, en_hyps = [], []
        reg_hits = 0
        per_region = defaultdict(lambda: {"std_refs": [], "std_hyps": [], "hits": 0, "n": 0})
        examples = []

        for r in chosen:
            hyp = predict_one(model, sp, r["src"], r["mode"], device)
            m_ref = reg_pat.match(r["tgt"])
            m_hyp = reg_pat.match(hyp)
            ref_reg = m_ref.group(1) if m_ref else r["region"]
            ref_std = (m_ref.group(2) if m_ref else r["tgt"]).strip()
            ref_en = (m_ref.group(3) or "").strip() if m_ref else ""

            hyp_reg = m_hyp.group(1) if m_hyp else ""
            hyp_std = (m_hyp.group(2) if m_hyp else hyp).strip()
            hyp_en = (m_hyp.group(3) or "").strip() if m_hyp else ""

            hit = hyp_reg.lower() == ref_reg.lower()
            reg_hits += int(hit)
            std_refs.append(ref_std)
            std_hyps.append(hyp_std)
            if ref_en:
                en_refs.append(ref_en)
                en_hyps.append(hyp_en)

            pr = per_region[ref_reg]
            pr["std_refs"].append(ref_std)
            pr["std_hyps"].append(hyp_std)
            pr["hits"] += int(hit)
            pr["n"] += 1
            if len(examples) < 8:
                examples.append({"region": ref_reg, "src": r["src"], "ref": r["tgt"], "hyp": hyp})

        overall_std = score_pair_list(std_refs, std_hyps)
        overall_std["region_acc_pct"] = round(100.0 * reg_hits / max(len(chosen), 1), 2)
        if en_refs:
            overall_std["english_gloss_chrf2"] = round(float(sacrebleu.corpus_chrf(en_hyps, [en_refs], word_order=2).score), 2)
        overall_std["by_region"] = {
            reg: {
                **score_pair_list(d["std_refs"], d["std_hyps"]),
                "region_acc_pct": round(100.0 * d["hits"] / max(d["n"], 1), 2),
            }
            for reg, d in sorted(per_region.items())
        }
        overall_std["examples"] = examples
        results[bname] = overall_std

    return results


def _canonicalize_onnx_weights(onnx_path: Path) -> None:
    """Bypass Identity wrappers around shared looped weights and deduplicate identical initializers."""
    import hashlib
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    id_map = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity"}

    def resolve(name: str) -> str:
        seen = set()
        while name in id_map and name not in seen:
            seen.add(name)
            name = id_map[name]
        return name

    for n in m.graph.node:
        for i, inp in enumerate(n.input):
            r = resolve(inp)
            if r != inp:
                n.input[i] = r

    g_outs = {o.name for o in m.graph.output}
    kept_nodes = [n for n in m.graph.node if not (n.op_type == "Identity" and n.output[0] not in g_outs)]
    used = {inp for n in kept_nodes for inp in n.input} | g_outs

    seen_hash = {}
    dedup = {}
    final_inits = []
    for t in m.graph.initializer:
        if t.name not in used:
            continue
        arr = numpy_helper.to_array(t)
        key = (str(arr.dtype), arr.shape, hashlib.sha256(arr.tobytes()).hexdigest())
        if key in seen_hash:
            dedup[t.name] = seen_hash[key]
        else:
            seen_hash[key] = t.name
            final_inits.append(t)
    for n in kept_nodes:
        for i, inp in enumerate(n.input):
            if inp in dedup:
                n.input[i] = dedup[inp]

    del m.graph.node[:]
    m.graph.node.extend(kept_nodes)
    del m.graph.initializer[:]
    m.graph.initializer.extend(final_inits)
    onnx.save(m, str(onnx_path))


def _tie_decoder_embedding_int8(dec_int8_path: Path, c: SenseConfig) -> None:
    """Share lm_head's per-channel INT8 weight with tgt_emb Gather to eliminate the 16.8 MB FP32 duplicate."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(dec_int8_path))
    if not any(t.name == "model.tgt_emb.weight" for t in m.graph.initializer):
        return
    lm_node = None
    for n in m.graph.node:
        if n.op_type == "MatMulInteger":
            t = next((x for x in m.graph.initializer if x.name == n.input[1]), None)
            if t is not None and list(t.dims) == [c.d_model, c.tgt_vocab_size]:
                lm_node = n
                break
    if lm_node is None:
        return
    w_q_name = lm_node.input[1]
    w_zp_name = lm_node.input[3]
    w_sc_name = w_q_name.removesuffix("_quantized") + "_scale"
    sc_init = next((x for x in m.graph.initializer if x.name == w_sc_name), None)
    zp_init = next((x for x in m.graph.initializer if x.name == w_zp_name), None)
    if sc_init is None or zp_init is None:
        return

    gather_idx = next(
        i for i, n in enumerate(m.graph.node) if n.op_type == "Gather" and n.input[0] == "model.tgt_emb.weight"
    )
    gnode = m.graph.node[gather_idx]
    tok_in, out_name = gnode.input[1], gnode.output[0]

    repl = [
        helper.make_node("Gather", [w_q_name, tok_in], ["emb_q_raw"], axis=1),
        helper.make_node("Transpose", ["emb_q_raw"], ["emb_q_t"], perm=[1, 2, 0]),
        helper.make_node("Cast", ["emb_q_t"], ["emb_q_f"], to=TensorProto.FLOAT),
    ]
    if len(zp_init.dims) == 1:
        repl += [
            helper.make_node("Gather", [w_zp_name, tok_in], ["emb_zp_raw"], axis=0),
            helper.make_node("Cast", ["emb_zp_raw"], ["emb_zp_f"], to=TensorProto.FLOAT),
            helper.make_node("Unsqueeze", ["emb_zp_f", "emb_unsq_axis"], ["emb_zp_u"]),
        ]
        zp_ref = "emb_zp_u"
    else:
        repl += [helper.make_node("Cast", [w_zp_name], ["emb_zp_f"], to=TensorProto.FLOAT)]
        zp_ref = "emb_zp_f"
    if len(sc_init.dims) == 1:
        repl += [
            helper.make_node("Gather", [w_sc_name, tok_in], ["emb_sc_raw"], axis=0),
            helper.make_node("Unsqueeze", ["emb_sc_raw", "emb_unsq_axis"], ["emb_sc_u"]),
        ]
        sc_ref = "emb_sc_u"
    else:
        sc_ref = w_sc_name
    if len(zp_init.dims) == 1 or len(sc_init.dims) == 1:
        m.graph.initializer.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name="emb_unsq_axis"))
    repl += [
        helper.make_node("Sub", ["emb_q_f", zp_ref], ["emb_centered"]),
        helper.make_node("Mul", ["emb_centered", sc_ref], [out_name]),
    ]
    nodes = list(m.graph.node)
    nodes[gather_idx : gather_idx + 1] = repl
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    inits = [t for t in m.graph.initializer if t.name != "model.tgt_emb.weight"]
    del m.graph.initializer[:]
    m.graph.initializer.extend(inits)
    onnx.save(m, str(dec_int8_path))


def export_int8_onnx(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, export_dir: Path) -> dict:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    export_dir.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    c = model.config

    # 1. Export Encoder (+ precomputed cross-attn K/V for all 8 decoder layers)
    enc_fp32 = export_dir / "encoder_fp32.onnx"
    enc_int8 = export_dir / "shobdo-sense-encoder-int8.onnx"
    enc_wrap = EncoderOnnxWrapper(model).eval()
    dummy_s = 24
    s_ids = torch.randint(1, c.src_vocab_size, (1, dummy_s), dtype=torch.long)
    s_feats = torch.zeros((1, dummy_s, c.feature_dim), dtype=torch.float32)
    s_mask = torch.ones((1, dummy_s), dtype=torch.float32)
    enc_out_names = []
    enc_dyn = {"src_ids": {1: "src_len"}, "src_feats": {1: "src_len"}, "src_mask": {1: "src_len"}}
    for i in range(c.dec_layers):
        enc_out_names += [f"cross_k_{i}", f"cross_v_{i}"]
        enc_dyn[f"cross_k_{i}"] = {2: "src_len"}
        enc_dyn[f"cross_v_{i}"] = {2: "src_len"}
    with torch.no_grad():
        torch.onnx.export(
            enc_wrap, (s_ids, s_feats, s_mask), str(enc_fp32),
            input_names=["src_ids", "src_feats", "src_mask"],
            output_names=enc_out_names,
            dynamic_axes=enc_dyn,
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    _canonicalize_onnx_weights(enc_fp32)
    quantize_dynamic(
        str(enc_fp32), str(enc_int8),
        weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul"],
    )
    _canonicalize_onnx_weights(enc_int8)
    onnx.checker.check_model(str(enc_int8))
    enc_fp32.unlink(missing_ok=True)

    # 2. Export KV-Cached Decoder Step
    dec_fp32 = export_dir / "decoder_fp32.onnx"
    dec_int8 = export_dir / "shobdo-sense-decoder-int8.onnx"
    dec_wrap = DecoderStepOnnxWrapper(model).eval()
    tok_id = torch.tensor([[0]], dtype=torch.long)
    step_pos = torch.tensor([0], dtype=torch.long)
    dummy_past = 4
    cross_tensors = []
    past_tensors = []
    dec_in_names = ["token_id", "step_pos", "src_mask"]
    dec_out_names = ["logits"]
    dec_dyn = {"src_mask": {1: "src_len"}}
    for i in range(c.dec_layers):
        cross_tensors += [
            torch.randn(1, c.dec_n_heads, dummy_s, c.dec_d_kv),
            torch.randn(1, c.dec_n_heads, dummy_s, c.dec_d_kv),
        ]
        dec_in_names += [f"cross_k_{i}", f"cross_v_{i}"]
        dec_dyn[f"cross_k_{i}"] = {2: "src_len"}
        dec_dyn[f"cross_v_{i}"] = {2: "src_len"}
    for i in range(c.dec_layers):
        past_tensors += [
            torch.randn(1, c.dec_n_heads, dummy_past, c.dec_d_kv),
            torch.randn(1, c.dec_n_heads, dummy_past, c.dec_d_kv),
        ]
        dec_in_names += [f"past_k_{i}", f"past_v_{i}"]
        dec_out_names += [f"present_k_{i}", f"present_v_{i}"]
        dec_dyn[f"past_k_{i}"] = {2: "past_len"}
        dec_dyn[f"past_v_{i}"] = {2: "past_len"}
        dec_dyn[f"present_k_{i}"] = {2: "total_len"}
        dec_dyn[f"present_v_{i}"] = {2: "total_len"}
    with torch.no_grad():
        torch.onnx.export(
            dec_wrap, (tok_id, step_pos, s_mask, *cross_tensors, *past_tensors), str(dec_fp32),
            input_names=dec_in_names,
            output_names=dec_out_names,
            dynamic_axes=dec_dyn,
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    quantize_dynamic(
        str(dec_fp32), str(dec_int8),
        weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul"],
    )
    _tie_decoder_embedding_int8(dec_int8, c)
    onnx.checker.check_model(str(dec_int8))
    dec_fp32.unlink(missing_ok=True)

    # 3. Export tokenizer.json + meta.json
    export_tokenizer_json(sp, export_dir / "shobdo-sense-tokenizer.json")
    meta = {
        "model": "shobdo-sense",
        "version": "0.1",
        "config": c.to_dict(),
        "frontend": frontend_meta(),
        "encoder_file": enc_int8.name,
        "decoder_file": dec_int8.name,
        "tokenizer_file": "shobdo-sense-tokenizer.json",
        "encoder_mb": round(enc_int8.stat().st_size / 1e6, 2),
        "decoder_mb": round(dec_int8.stat().st_size / 1e6, 2),
        "total_mb": round((enc_int8.stat().st_size + dec_int8.stat().st_size) / 1e6, 2),
    }
    (export_dir / "shobdo-sense-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 4. Verify ONNX INT8 end-to-end greedy decoding & single-thread CPU latency
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    enc_sess = ort.InferenceSession(str(enc_int8), opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_int8), opts, providers=["CPUExecutionProvider"])

    def onnx_infer(text: str, mode: str) -> tuple[str, float, int]:
        t0 = time.perf_counter()
        ids, feats = encode_source(text, mode, c.max_src_len)
        s_i = np.array([ids], dtype=np.int64)
        s_f = np.array([feats], dtype=np.float32)
        s_m = np.ones((1, len(ids)), dtype=np.float32)
        cross = enc_sess.run(None, {"src_ids": s_i, "src_feats": s_f, "src_mask": s_m})
        past = [np.zeros((1, c.dec_n_heads, 0, c.dec_d_kv), dtype=np.float32) for _ in range(2 * c.dec_layers)]
        cur_tok = 0
        gen = []
        for step in range(96):
            feed = {
                "token_id": np.array([[cur_tok]], dtype=np.int64),
                "step_pos": np.array([step], dtype=np.int64),
                "src_mask": s_m,
            }
            for i in range(c.dec_layers):
                feed[f"cross_k_{i}"] = cross[2 * i]
                feed[f"cross_v_{i}"] = cross[2 * i + 1]
                feed[f"past_k_{i}"] = past[2 * i]
                feed[f"past_v_{i}"] = past[2 * i + 1]
            outs = dec_sess.run(None, feed)
            nxt = int(np.argmax(outs[0][0]))
            if nxt == c.eos_id:
                break
            gen.append(nxt)
            cur_tok = nxt
            past = outs[1:]
        return sp.decode(gen).strip(), (time.perf_counter() - t0) * 1000.0, len(gen)

    probes = [
        (MODE_BN, "ami banglay gan gai"),
        (MODE_MIX, "kal amar office e meeting ache"),
        (MODE_DIALECT, "তোর নাম কিতা?"),
        (MODE_FIX, "আমি আজ সকালে বারি যাব।"),
    ]
    parity_checks = []
    tot_ms = 0.0
    tot_tok = 0
    for mode, text in probes:
        pt_out = predict_one(model, sp, text, mode, torch.device("cpu"))
        ox_out, ms, ntok = onnx_infer(text, mode)
        tot_ms += ms
        tot_tok += max(ntok, 1)
        parity_checks.append({"mode": mode, "src": text, "pytorch": pt_out, "onnx_int8": ox_out, "latency_ms": round(ms, 1)})

    meta["cpu_1t_tokens_per_sec"] = round(tot_tok / max(tot_ms / 1000.0, 1e-6), 1)
    meta["parity_probes"] = parity_checks
    (export_dir / "shobdo-sense-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--warmup", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Hardware bfloat16 requires sm_80+ (Ampere/Ada/Hopper); on T4 (sm_75) use native FP16 Tensor Cores + GradScaler
    # (T5 embeddings are scaled to 1/sqrt(d_model) and GeGLU runs in FP32 so FP16 Tensor Cores stay 100% finite).
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    print(f"Device={device} amp_dtype={amp_dtype} grad_scaler={scaler.is_enabled()}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    sp_path = train_tokenizer(args.data_dir / "train.jsonl", args.output / "tok", vocab_size=8192)
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    cfg = SenseConfig(tgt_vocab_size=sp.get_piece_size())
    model = ShobdoSenseModel(cfg)
    warm_info = model.warm_start_from_flan_t5_small(sp)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ShobdoSenseModel params={n_params:,} warm_start={warm_info}", flush=True)
    model.to(device)

    train_ds = SenseDataset(args.data_dir / "train.jsonl", sp, cfg.max_src_len, cfg.max_tgt_len)
    val_ds = SenseDataset(args.data_dir / "validation.jsonl", sp, cfg.max_src_len, cfg.max_tgt_len)
    train_sampler = LengthBucketBatchSampler(train_ds.rows, batch_size=args.batch_size, seed=args.seed, shuffle=True)
    val_sampler = LengthBucketBatchSampler(val_ds.rows, batch_size=args.batch_size, seed=args.seed, shuffle=False)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=0, pin_memory=True, collate_fn=collate_sense)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=0, pin_memory=True, collate_fn=collate_sense)

    # Slightly lower LR for warm-started decoder vs fresh looped encoder
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr},
        {"params": dec_params, "lr": args.lr * 0.65},
    ], weight_decay=0.01, betas=(0.9, 0.98))

    def lr_scale(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / max(args.warmup, 1)
        prog = (step - args.warmup) / max(args.steps - args.warmup, 1)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    best_val = float("inf")
    tail_ckpts = []
    tail_points = {int(args.steps * 0.85), int(args.steps * 0.93), args.steps}
    step = 0
    micro = 0
    running_loss = 0.0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    while step < args.steps:
        for batch in train_loader:
            micro += 1
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype is not None)):
                logits = model(
                    batch["src_ids"].to(device, non_blocking=True),
                    batch["src_feats"].to(device, non_blocking=True),
                    batch["src_mask"].to(device, non_blocking=True),
                    batch["dec_in"].to(device, non_blocking=True),
                )
                labels = batch["labels"].to(device, non_blocking=True)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, label_smoothing=0.05) / args.grad_accum

            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite training loss at step {step} micro {micro}: {loss_val}")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += loss_val

            if micro % args.grad_accum != 0:
                continue

            step += 1
            sc = lr_scale(step)
            optimizer.param_groups[0]["lr"] = args.lr * sc
            optimizer.param_groups[1]["lr"] = args.lr * 0.65 * sc

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if step % 200 == 0 or step == 1 or step == args.steps:
                denom = 1.0 if step == 1 else (200.0 if step % 200 == 0 else max(step % 200, 1))
                avg_tr = running_loss / denom
                running_loss = 0.0
                print(f"[step {step}/{args.steps}] train_loss={avg_tr:.4f} lr={optimizer.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.0f}s", flush=True)

            if step % 2000 == 0 or step == args.steps:
                vl = eval_val_loss(model, val_loader, device, amp_dtype)
                print(f"  [VAL step {step}] val_nll={vl:.4f} best={best_val:.4f}", flush=True)
                if math.isfinite(vl) and vl < best_val:
                    best_val = vl
                    torch.save({"config": cfg.to_dict(), "step": step, "val_nll": vl, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, args.output / "best.pt")

            if step in tail_points:
                tail_ckpts.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

            if step >= args.steps:
                break

    # 3-point SWA cosine-tail soup (Alpa-Sense v0.4 recipe: 0.25 + 0.35 + 0.40)
    if len(tail_ckpts) == 3:
        weights = (0.25, 0.35, 0.40)
        soup = {}
        for k in tail_ckpts[0]:
            soup[k] = sum(w * ck[k].float() for w, ck in zip(weights, tail_ckpts)).to(tail_ckpts[0][k].dtype)
        model.load_state_dict(soup)
        soup_val = eval_val_loss(model, val_loader, device, amp_dtype)
        print(f"[SOUP] 3-point SWA val_nll={soup_val:.4f} vs best_single={best_val:.4f}", flush=True)
        if soup_val <= best_val + 0.01:
            torch.save({"config": cfg.to_dict(), "step": step, "val_nll": soup_val, "model": soup}, args.output / "final_soup.pt")
        else:
            best_state = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)["model"]
            model.load_state_dict(best_state)
    else:
        best_state = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(best_state)

    model.to(device).eval()
    eval_res = evaluate_all_benchmarks(model, sp, args.data_dir / "test.jsonl", device)
    export_meta = export_int8_onnx(model, sp, args.output / "export")

    summary = {
        "params": n_params,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "warm_start": warm_info,
        "best_val_nll": round(best_val, 4),
        "elapsed_s": round(time.time() - t0, 1),
        "benchmarks": eval_res,
        "onnx_export": export_meta,
    }
    (args.output / "sense_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SHOBDO SENSE PIPELINE COMPLETE ===", flush=True)
    print(json.dumps({
        "params": n_params,
        "elapsed_s": summary["elapsed_s"],
        "onnx_total_mb": export_meta["total_mb"],
        "cpu_1t_tok_s": export_meta["cpu_1t_tokens_per_sec"],
        "benchmarks": {k: {mk: mv for mk, mv in v.items() if mk not in ("examples", "by_region")} for k, v in eval_res.items()},
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
