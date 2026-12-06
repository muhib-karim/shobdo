"""Train, evaluate, soup, and INT8-ONNX-export Shobdo Sense (~38-40 MiB browser bundle)."""

from __future__ import annotations

import argparse, hashlib, json, math, random, re, time
from collections import defaultdict
from pathlib import Path

from shobdo_sense.frontend import (
    FEATURE_DIM, MODE_BN, MODE_DIALECT, MODE_FIX, MODE_MIX, encode_source, frontend_meta, mix_latin_bias_ids, normalize_input,
)

try: import numpy as np
except ImportError: np = None
try: import sentencepiece as spm
except ImportError: spm = None
try:
    import torch, torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from shobdo_sense.model import DecoderStepOnnxWrapper, EncoderOnnxWrapper, SenseConfig, ShobdoSenseModel
except ImportError:
    torch = F = DataLoader = DecoderStepOnnxWrapper = EncoderOnnxWrapper = SenseConfig = ShobdoSenseModel = None
    Dataset = object

_REG_PAT = re.compile(r"^\[([A-Za-z]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$")
_DIALECT_REG_SYMS = ("[Barishal]", "[Chittagong]", "[Mymensingh]", "[Noakhali]", "[Sylhet]")
_DIALECT_REG_W, _DIALECT_BN_W, _DIALECT_GLOSS_W = 5.0, 2.0, 0.5
_SP_PIECES_CACHE: dict[tuple, list[str]] = {}


def edit_distance(a, b) -> int:
    """Fast exact Levenshtein distance via prefix/suffix trimming + Myers' bit-parallel DP."""
    if a == b: return 0
    na, nb = len(a), len(b)
    lo, lim = 0, na if na < nb else nb
    while lo < lim and a[lo] == b[lo]: lo += 1
    while na > lo and nb > lo and a[na - 1] == b[nb - 1]: na -= 1; nb -= 1
    if lo == na: return nb - lo
    if lo == nb: return na - lo
    a, b = a[lo:na], b[lo:nb]
    if len(a) < len(b): a, b = b, a
    if len(b) == 1: return len(a) - (1 if b[0] in a else 0)
    peq: dict = {}; bit = 1
    for ch in a: peq[ch] = peq.get(ch, 0) | bit; bit <<= 1
    mask, high, score, pv, mv = bit - 1, bit >> 1, len(a), bit - 1, 0
    for ch in b:
        eq = peq.get(ch, 0); xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask); mh = pv & xh
        score += 1 if (ph & high) else (-1 if (mh & high) else 0)
        ph = (ph << 1) | 1
        pv = ((mh << 1) | ~(xv | ph)) & mask; mv = ph & xv
    return score


def train_tokenizer(train_jsonl: Path, out_dir: Path, vocab_size: int = 8192) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "shobdo_sense_sp.model"
    if model_path.exists(): return model_path
    corpus_txt = out_dir / "spm_corpus.txt"
    with train_jsonl.open(encoding="utf-8") as f:
        corpus_txt.write_text("\n".join(json.loads(l)["tgt"] for l in f if l.strip()) + "\n", encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus_txt), model_prefix=str(out_dir / "shobdo_sense_sp"), vocab_size=vocab_size,
        model_type="unigram", normalization_rule_name="identity", character_coverage=0.9998,
        pad_id=0, eos_id=1, unk_id=2, bos_id=-1, input_sentence_size=220000, shuffle_input_sentence=True,
        user_defined_symbols=["[Barishal]", "[Chittagong]", "[Mymensingh]", "[Noakhali]", "[Sylhet]", "|"],
    )
    corpus_txt.unlink(missing_ok=True)
    return model_path


def export_tokenizer_json(sp: spm.SentencePieceProcessor, out_path: Path):
    n = sp.get_piece_size()
    out_path.write_text(json.dumps({
        "vocab_size": n, "pad_id": 0, "bos_id": 0, "eos_id": 1, "unk_id": 2,
        "pieces": [sp.id_to_piece(i) for i in range(n)], "scores": [float(sp.get_score(i)) for i in range(n)],
    }, ensure_ascii=False), encoding="utf-8")


class SenseDataset(Dataset):
    """RAM pre-encoded dataset (eliminates per-step Python/SPM CPU bottleneck on GPU)."""

    def __init__(self, jsonl_path: Path, sp: spm.SentencePieceProcessor, max_src: int = 256, max_tgt: int = 256):
        self.rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.max_src, self.max_tgt, t0 = max_src, max_tgt, time.time()
        unk_id = sp.unk_id()
        reg_ids = {sp.piece_to_id(s) for s in _DIALECT_REG_SYMS} - {unk_id}
        pipe_id = sp.piece_to_id("|")
        if pipe_id == unk_id: pipe_id = -1
        self.src_ids, self.src_feats, self.labels, self.tok_w = [], [], [], []
        for r in self.rows:
            s_ids, s_feats = encode_source(r["src"], r["mode"], max_src)
            lbl = sp.encode(r["tgt"], out_type=int)[: max_tgt - 1] + [1]
            self.src_ids.append(np.asarray(s_ids, dtype=np.int16))
            self.src_feats.append(np.asarray(s_feats, dtype=np.uint8))
            self.labels.append(np.asarray(lbl, dtype=np.int16))
            if r["mode"] == MODE_DIALECT:
                w = np.full(len(lbl), _DIALECT_BN_W, dtype=np.float32)
                if pipe_id >= 0 and pipe_id in lbl:
                    w[lbl.index(pipe_id) : -1] = _DIALECT_GLOSS_W
                w[-1] = 1.0
                for i, tid in enumerate(lbl[:3]):
                    if tid in reg_ids:
                        w[i] = _DIALECT_REG_W
                        break
                self.tok_w.append(w)
            else:
                self.tok_w.append(np.ones(len(lbl), dtype=np.float32))
        print(f"Pre-encoded {len(self.rows):,} rows from {jsonl_path.name} in {time.time() - t0:.1f}s", flush=True)

    def __len__(self) -> int: return len(self.rows)
    def __getitem__(self, idx: int) -> dict: return {"src_ids": self.src_ids[idx], "src_feats": self.src_feats[idx], "labels": self.labels[idx], "tok_w": self.tok_w[idx]}


def collate_sense(batch: list[dict]) -> dict:
    bsz, max_s, max_t = len(batch), max(len(x["src_ids"]) for x in batch), max(len(x["labels"]) for x in batch)
    src_ids, dec_in = torch.zeros((bsz, max_s), dtype=torch.long), torch.zeros((bsz, max_t), dtype=torch.long)
    src_feats, src_mask = torch.zeros((bsz, max_s, FEATURE_DIM)), torch.zeros((bsz, max_s))
    labels, tok_w = torch.full((bsz, max_t), -100, dtype=torch.long), torch.zeros((bsz, max_t), dtype=torch.float32)
    for i, x in enumerate(batch):
        si, sf, lb = x["src_ids"], x["src_feats"], x["labels"]
        ls, lt = len(si), len(lb)
        src_ids[i, :ls] = torch.from_numpy(si); src_feats[i, :ls] = torch.from_numpy(sf); src_mask[i, :ls] = 1.0
        if lt > 1: dec_in[i, 1:lt] = torch.from_numpy(lb[:-1])
        labels[i, :lt] = torch.from_numpy(lb); tok_w[i, :lt] = torch.from_numpy(x["tok_w"])
    return {"src_ids": src_ids, "src_feats": src_feats, "src_mask": src_mask, "dec_in": dec_in, "labels": labels, "tok_w": tok_w}


class LengthBucketBatchSampler:
    """Group similar-length examples into batches to eliminate pad waste on variable-length corpora."""

    def __init__(self, rows: list[dict], batch_size: int, seed: int = 20261205, shuffle: bool = True):
        self.lengths = [len(r["src"]) + len(r["tgt"]) for r in rows]
        self.batch_size, self.seed, self.shuffle, self.epoch = batch_size, seed, shuffle, 0

    def __len__(self) -> int: return len(self.lengths) // self.batch_size

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch); self.epoch += 1
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.randint(0, 12))
        batches = [order[i : i + self.batch_size] for i in range(0, len(order) - self.batch_size + 1, self.batch_size)]
        if self.shuffle: rng.shuffle(batches)
        yield from batches


def eval_val_loss(model: ShobdoSenseModel, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype | None = None) -> float:
    model.eval(); tot_loss, tot_tok, use_amp = 0.0, 0, (device.type == "cuda" and amp_dtype is not None)
    with torch.no_grad():
        for b in loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(b["src_ids"].to(device), b["src_feats"].to(device), b["src_mask"].to(device), b["dec_in"].to(device))
                labels = b["labels"].to(device)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, reduction="sum")
            tot_loss += float(loss.item()); tot_tok += int((labels != -100).sum().item())
    model.train()
    return tot_loss / max(tot_tok, 1)


def _mix_logit_bias(sp: spm.SentencePieceProcessor, src: str, device: torch.device, bias: float = 1.5) -> torch.Tensor | None:
    n = sp.get_piece_size()
    ck = (n, sp.id_to_piece(min(3, n - 1)), sp.id_to_piece(n // 2), sp.id_to_piece(n - 1)) if n else (0,)
    if (pieces := _SP_PIECES_CACHE.get(ck)) is None:
        pieces = [sp.id_to_piece(i) for i in range(n)]
        if len(_SP_PIECES_CACHE) > 8: _SP_PIECES_CACHE.clear()
        _SP_PIECES_CACHE[ck] = pieces
    ids = mix_latin_bias_ids(src, pieces)
    if not ids: return None
    vec = torch.zeros(sp.get_piece_size(), dtype=torch.float32, device=device)
    vec[ids] = bias
    return vec


def predict_one(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, src: str, mode: str, device: torch.device, beam_size: int = 4, n_loops: int | None = None) -> str:
    s_ids, s_feats = encode_source(src, mode, model.config.max_src_len)
    t_ids = torch.tensor([s_ids], dtype=torch.long, device=device)
    t_feats, t_mask = torch.tensor([s_feats], dtype=torch.float32, device=device), torch.ones((1, len(s_ids)), device=device)
    bias = _mix_logit_bias(sp, src, device) if mode == MODE_MIX else None
    out = model.generate_beam(t_ids, t_feats, t_mask, beam_size=beam_size, max_new_tokens=160, n_loops=n_loops, logit_bias=bias) if beam_size > 1 else model.generate_greedy(t_ids, t_feats, t_mask, max_new_tokens=160, n_loops=n_loops, logit_bias=bias)
    return normalize_input(sp.decode(out))


def _score_pair_list(refs: list[str], hyps: list[str]) -> dict:
    import sacrebleu
    ced = ctot = wed = wtot = exact = 0
    nr, nh = [normalize_input(r) for r in refs], [normalize_input(h) for h in hyps]
    for r, h in zip(nr, nh):
        exact += int(r == h)
        rc, hc = r.replace(" ", ""), h.replace(" ", "")
        ced += edit_distance(rc, hc); ctot += max(len(rc), 1)
        rw, hw = r.split(), h.split()
        wed += edit_distance(rw, hw); wtot += max(len(rw), 1)
    return {
        "n": len(nr), "cer_pct": round(100.0 * ced / max(ctot, 1), 2), "wer_pct": round(100.0 * wed / max(wtot, 1), 2),
        "exact_pct": round(100.0 * exact / max(len(nr), 1), 2),
        "chrf2": round(float(sacrebleu.corpus_chrf(nh, [nr], word_order=2).score), 2),
        "bleu": round(float(sacrebleu.corpus_bleu(nh, [nr]).score), 2),
    }


def _load_test_buckets(test_jsonl: Path) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    tag_map = {(MODE_BN, "banglatlit"): "banglatlit_bn", (MODE_DIALECT, "vashantor_bn"): "vashantor_dialect_bn", (MODE_DIALECT, "vashantor_bl"): "vashantor_dialect_bl"}
    for line in test_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r = json.loads(line); mode, src = r["mode"], r.get("source", r["mode"])
        key = tag_map.get((mode, src)) or ("aksharantar_bn" if mode == MODE_BN and src.startswith("aksharantar") else ("code_mix" if mode == MODE_MIX else ("asr_fix" if mode == MODE_FIX else None)))
        if key: buckets[key].append(r)
    return buckets


def _eval_dialect_rows(items: list[dict], infer_fn, include_gloss: bool = False, max_examples: int = 0) -> dict:
    import sacrebleu
    std_r, std_h, en_r, en_h, examples, hits = [], [], [], [], [], 0
    by_reg = defaultdict(lambda: {"r": [], "h": [], "hits": 0, "n": 0})
    for r in items:
        hyp = infer_fn(r["src"], r["mode"])
        mr, mh = _REG_PAT.match(r["tgt"]), _REG_PAT.match(hyp)
        rr, rs, re_s = (mr.group(1), mr.group(2).strip(), (mr.group(3) or "").strip()) if mr else (r["region"], r["tgt"].strip(), "")
        hr, hs, he_s = (mh.group(1), mh.group(2).strip(), (mh.group(3) or "").strip()) if mh else ("", hyp.strip(), "")
        hit = int(hr.lower() == rr.lower())
        hits += hit; std_r.append(rs); std_h.append(hs)
        if include_gloss and re_s: en_r.append(re_s); en_h.append(he_s)
        pr = by_reg[rr]; pr["r"].append(rs); pr["h"].append(hs); pr["hits"] += hit; pr["n"] += 1
        if len(examples) < max_examples: examples.append({"region": rr, "src": r["src"], "ref": r["tgt"], "hyp": hyp})
    out = _score_pair_list(std_r, std_h)
    out["region_acc_pct"] = round(100.0 * hits / max(len(items), 1), 2)
    if include_gloss and en_r: out["english_gloss_chrf2"] = round(float(sacrebleu.corpus_chrf(en_h, [en_r], word_order=2).score), 2)
    out["by_region"] = {k: {**_score_pair_list(d["r"], d["h"]), "region_acc_pct": round(100.0 * d["hits"] / max(d["n"], 1), 2)} for k, d in sorted(by_reg.items())}
    if max_examples: out["examples"] = examples
    return out


def make_onnx_decoder(export_dir: Path, cfg: SenseConfig, sp: spm.SentencePieceProcessor, threads: int = 1):
    """Build a reusable INT8 ONNX greedy decoder ``(text, mode, max_steps=120, return_stats=False)``."""
    import onnxruntime as ort
    opts = ort.SessionOptions(); opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    enc_sess = ort.InferenceSession(str(export_dir / "shobdo-sense-encoder-int8.onnx"), opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(export_dir / "shobdo-sense-decoder-int8.onnx"), opts, providers=["CPUExecutionProvider"])
    n_dec = cfg.dec_layers
    cross_keys = tuple(f"cross_{kv}_{i}" for i in range(n_dec) for kv in ("k", "v"))
    past_keys = tuple(f"past_{kv}_{i}" for i in range(n_dec) for kv in ("k", "v"))
    empty_kv = np.zeros((1, cfg.dec_n_heads, 0, cfg.dec_d_kv), dtype=np.float32)

    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]

    def decode(text: str, mode: str, max_steps: int = 120, return_stats: bool = False, beam_size: int = 1, length_penalty: float = 1.0):
        t0 = time.perf_counter()
        ids, feats = encode_source(text, mode, cfg.max_src_len)
        s_m = np.ones((1, len(ids)), dtype=np.float32)
        cross = enc_sess.run(None, {"src_ids": np.array([ids], dtype=np.int64), "src_feats": np.array([feats], dtype=np.float32), "src_mask": s_m})
        bias_ids = mix_latin_bias_ids(text, pieces) if mode == MODE_MIX else []
        if beam_size <= 1:
            tok_arr, pos_arr = np.array([[cfg.bos_id]], dtype=np.int64), np.zeros((1,), dtype=np.int64)
            feed = {"token_id": tok_arr, "step_pos": pos_arr, "src_mask": s_m, **dict(zip(cross_keys, cross))}
            past, gen = [empty_kv] * (2 * n_dec), []
            for step in range(max_steps):
                pos_arr[0] = step
                for k, v in zip(past_keys, past): feed[k] = v
                outs = dec_sess.run(None, feed)
                logits = outs[0][0].copy()
                logits[cfg.pad_id] = -1e9
                if step == 0: logits[cfg.eos_id] = -1e9
                if bias_ids: logits[bias_ids] += 1.5
                nxt = int(np.argmax(logits))
                if nxt == cfg.eos_id: break
                gen.append(nxt); tok_arr[0, 0] = nxt; past = outs[1:]
        else:
            scores, seqs, finished = [0.0], [[]], []
            tok_arr = np.array([[cfg.bos_id]], dtype=np.int64)
            past = [empty_kv] * (2 * n_dec)
            lp_norm = lambda n: ((5.0 + n) / 6.0) ** length_penalty
            base = {"src_mask": s_m, **dict(zip(cross_keys, cross))}
            for step in range(max_steps):
                if not scores: break
                outs = dec_sess.run(None, {**base, "token_id": tok_arr, "step_pos": np.array([step], dtype=np.int64), **dict(zip(past_keys, past))})
                lg, new_past = outs[0].astype(np.float32, copy=True), outs[1:]
                lg[:, cfg.pad_id] = -1e9
                if step == 0: lg[:, cfg.eos_id] = -1e9
                if bias_ids: lg[:, bias_ids] += 1.5
                mx = lg.max(axis=-1, keepdims=True)
                log_p = lg - mx - np.log(np.exp(lg - mx).sum(axis=-1, keepdims=True))
                k = min(max(beam_size * 2, beam_size + 1), log_p.shape[-1])
                cands = []
                for bi, (sc, seq) in enumerate(zip(scores, seqs)):
                    row = log_p[bi]
                    top_idx = np.argpartition(row, -k)[-k:]
                    top_idx = top_idx[np.argsort(row[top_idx])[::-1]]
                    for tid in top_idx.tolist():
                        ns = sc + float(row[tid])
                        if tid == cfg.eos_id: finished.append((ns / lp_norm(max(len(seq), 1)), seq))
                        else: cands.append((ns, bi, seq + [tid], tid))
                if not cands: break
                cands.sort(key=lambda it: it[0], reverse=True)
                top_c = cands[:beam_size]
                if len(finished) >= beam_size and max(s for s, _ in finished) >= top_c[0][0] / lp_norm(step + 2): break
                p_idx = np.array([c[1] for c in top_c], dtype=np.int64)
                past = [t[p_idx] for t in new_past]
                scores, seqs = [c[0] for c in top_c], [c[2] for c in top_c]
                tok_arr = np.array([[c[3]] for c in top_c], dtype=np.int64)
            gen = max(finished, key=lambda it: it[0])[1] if finished else (seqs[0] if seqs else [])
        out = normalize_input(sp.decode(gen))
        return (out, (time.perf_counter() - t0) * 1000.0, len(gen)) if return_stats else out

    return decode


def evaluate_all_benchmarks(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, test_jsonl: Path, device: torch.device, eval_scale: int = 1, beam_size: int = 1, n_loops: int | None = None, predict_fn=None) -> dict:
    model.eval()
    by_bucket, results, rng, scale = _load_test_buckets(test_jsonl), {}, random.Random(42), max(1, eval_scale)
    infer = predict_fn or (lambda src, mode: predict_one(model, sp, src, mode, device, beam_size=beam_size, n_loops=n_loops))
    for bname, base_limit in (("banglatlit_bn", 400), ("aksharantar_bn", 300), ("code_mix", 350), ("asr_fix", 350)):
        sub = list(by_bucket[bname]); rng.shuffle(sub); sub = sub[: base_limit * scale]
        if not sub: continue
        refs, hyps = [r["tgt"] for r in sub], [infer(r["src"], r["mode"]) for r in sub]
        m = _score_pair_list(refs, hyps)
        if bname == "code_mix":
            en_tot = en_hit = 0
            for r_s, h_s in zip(refs, hyps):
                hyp_en = {w.lower() for w in re.findall(r"[A-Za-z]{2,}", h_s)}
                for w in re.findall(r"[A-Za-z]{2,}", r_s): en_tot += 1; en_hit += int(w.lower() in hyp_en)
            m["english_preservation_pct"] = round(100.0 * en_hit / max(en_tot, 1), 2)
        elif bname == "asr_fix":
            before = _score_pair_list(refs, [r["src"] for r in sub])
            m["cer_before_repair_pct"], m["wer_before_repair_pct"] = before["cer_pct"], before["wer_pct"]
        m["examples"] = [{"src": r["src"], "ref": r["tgt"], "hyp": h} for r, h in zip(sub[:6], hyps[:6])]
        results[bname] = m
    for bname in ("vashantor_dialect_bn", "vashantor_dialect_bl"):
        if not by_bucket[bname]: continue
        by_reg = defaultdict(list)
        for r in by_bucket[bname]: by_reg[r["region"]].append(r)
        results[bname] = _eval_dialect_rows([r for reg in sorted(by_reg) for r in by_reg[reg][: 100 * scale]], infer, include_gloss=True, max_examples=8)
    return results


def run_advanced_sense_ablations(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, test_jsonl: Path, export_dir: Path, device: torch.device) -> dict:
    """Measure Beam-4 vs Greedy, Looped Encoder Depth (1..enc_loops), and INT8 vs FP32 parity."""
    by_bucket, vash_by_reg = _load_test_buckets(test_jsonl), defaultdict(list)
    for r in by_bucket["vashantor_dialect_bn"]: vash_by_reg[r["region"]].append(r)
    vash_250 = [r for reg in sorted(vash_by_reg) for r in vash_by_reg[reg][:50]]
    vash_500 = [r for reg in sorted(vash_by_reg) for r in vash_by_reg[reg][:100]]
    tlit_all = list(by_bucket["banglatlit_bn"]); random.Random(42).shuffle(tlit_all); tlit_250 = tlit_all[:250]
    score_plain = lambda items, fn: _score_pair_list([r["tgt"] for r in items], [fn(r["src"], r["mode"]) for r in items])

    print("Running Looped Encoder Depth Ablation (1..enc_loops)...", flush=True)
    loop_ablation = []
    for k in range(1, model.config.enc_loops + 1):
        inf_k = lambda s, m, kk=k: predict_one(model, sp, s, m, device, beam_size=1, n_loops=kk)
        tm, vm = score_plain(tlit_250, inf_k), _eval_dialect_rows(vash_250, inf_k)
        loop_ablation.append({
            "loops": k, "effective_encoder_layers": k * model.config.enc_layers, "banglatlit_cer_pct": tm["cer_pct"],
            "banglatlit_chrf2": tm["chrf2"], "vashantor_cer_pct": vm["cer_pct"], "vashantor_bleu": vm["bleu"], "vashantor_region_acc_pct": vm["region_acc_pct"],
        })
        print("  loop", k, loop_ablation[-1], flush=True)

    print("Running Beam-4 vs Greedy decoding benchmark...", flush=True)
    inf_b4 = lambda s, m: predict_one(model, sp, s, m, device, beam_size=4)
    beam_vash, beam_tlit = _eval_dialect_rows(vash_500, inf_b4), score_plain(tlit_250, inf_b4)
    print("  Beam-4 Vashantor CER:", beam_vash["cer_pct"], "BLEU:", beam_vash["bleu"], "RegAcc:", beam_vash["region_acc_pct"], flush=True)

    print("Running INT8 ONNX vs FP32 PyTorch quantization fidelity audit...", flush=True)
    onnx_inf, fp_inf, quant_audit = make_onnx_decoder(export_dir, model.config, sp, threads=4), (lambda s, m: predict_one(model, sp, s, m, device, beam_size=1)), {}
    for key, items in (("banglatlit_bn", tlit_250[:150]), ("code_mix", by_bucket["code_mix"][:150]), ("asr_fix", by_bucket["asr_fix"][:150]), ("vashantor_dialect_bn", vash_250[:150])):
        ev = _eval_dialect_rows if key == "vashantor_dialect_bn" else score_plain
        fp_m, i8_m = ev(items, fp_inf), ev(items, onnx_inf)
        quant_audit[key] = {"n": len(items), "fp32_cer_pct": fp_m["cer_pct"], "int8_cer_pct": i8_m["cer_pct"], "delta_cer_pct": round(i8_m["cer_pct"] - fp_m["cer_pct"], 2), "fp32_chrf2": fp_m["chrf2"], "int8_chrf2": i8_m["chrf2"]}
        print("  INT8 audit", key, quant_audit[key], flush=True)
    return {"loop_depth_ablation": loop_ablation, "beam_search_eval": {"vashantor_dialect_bn_beam4": beam_vash, "banglatlit_bn_beam4": beam_tlit}, "int8_quantization_audit": quant_audit}


def _canonicalize_onnx_weights(onnx_path: Path) -> None:
    """Bypass Identity wrappers around shared looped weights and deduplicate identical initializers."""
    import onnx
    from onnx import numpy_helper
    m = onnx.load(str(onnx_path))
    id_map = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity"}
    def resolve(name: str) -> str:
        seen = set()
        while name in id_map and name not in seen: seen.add(name); name = id_map[name]
        return name
    for n in m.graph.node:
        for i, inp in enumerate(n.input): n.input[i] = resolve(inp)
    g_outs = {o.name for o in m.graph.output}
    kept = [n for n in m.graph.node if not (n.op_type == "Identity" and n.output[0] not in g_outs)]
    used = {inp for n in kept for inp in n.input} | g_outs
    seen_hash, dedup, final_inits = {}, {}, []
    for t in m.graph.initializer:
        if t.name not in used: continue
        arr = numpy_helper.to_array(t)
        key = (str(arr.dtype), arr.shape, hashlib.sha256(arr.tobytes()).hexdigest())
        if key in seen_hash: dedup[t.name] = seen_hash[key]
        else: seen_hash[key] = t.name; final_inits.append(t)
    for n in kept:
        for i, inp in enumerate(n.input):
            if inp in dedup: n.input[i] = dedup[inp]
    del m.graph.node[:]; m.graph.node.extend(kept); del m.graph.initializer[:]; m.graph.initializer.extend(final_inits)
    onnx.save(m, str(onnx_path))


def _tie_decoder_embedding_int8(dec_int8_path: Path, c: SenseConfig) -> None:
    """Share lm_head's per-channel INT8 weight with tgt_emb Gather to eliminate the 16.8 MB FP32 duplicate."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(str(dec_int8_path))
    inits = {t.name: t for t in m.graph.initializer}
    if "model.tgt_emb.weight" not in inits: return
    lm = next((n for n in m.graph.node if n.op_type == "MatMulInteger" and n.input[1] in inits and list(inits[n.input[1]].dims) == [c.d_model, c.tgt_vocab_size]), None)
    if lm is None: return
    w_q, w_zp, w_sc = lm.input[1], lm.input[3], lm.input[1].removesuffix("_quantized") + "_scale"
    sc_init, zp_init = inits.get(w_sc), inits.get(w_zp)
    if sc_init is None or zp_init is None: return
    g_idx = next(i for i, n in enumerate(m.graph.node) if n.op_type == "Gather" and n.input[0] == "model.tgt_emb.weight")
    tok_in, out_name, mk = m.graph.node[g_idx].input[1], m.graph.node[g_idx].output[0], helper.make_node
    repl = [mk("Gather", [w_q, tok_in], ["emb_q_raw"], axis=1), mk("Transpose", ["emb_q_raw"], ["emb_q_t"], perm=[1, 2, 0]), mk("Cast", ["emb_q_t"], ["emb_q_f"], to=TensorProto.FLOAT)]
    zp_1d, sc_1d = len(zp_init.dims) == 1, len(sc_init.dims) == 1
    repl += [mk("Gather", [w_zp, tok_in], ["emb_zp_raw"], axis=0), mk("Cast", ["emb_zp_raw"], ["emb_zp_f"], to=TensorProto.FLOAT), mk("Unsqueeze", ["emb_zp_f", "emb_unsq_axis"], ["emb_zp_u"])] if zp_1d else [mk("Cast", [w_zp], ["emb_zp_f"], to=TensorProto.FLOAT)]
    if sc_1d: repl += [mk("Gather", [w_sc, tok_in], ["emb_sc_raw"], axis=0), mk("Unsqueeze", ["emb_sc_raw", "emb_unsq_axis"], ["emb_sc_u"])]
    if zp_1d or sc_1d: m.graph.initializer.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name="emb_unsq_axis"))
    repl += [mk("Sub", ["emb_q_f", "emb_zp_u" if zp_1d else "emb_zp_f"], ["emb_centered"]), mk("Mul", ["emb_centered", "emb_sc_u" if sc_1d else w_sc], [out_name])]
    nodes = list(m.graph.node); nodes[g_idx : g_idx + 1] = repl
    del m.graph.node[:]; m.graph.node.extend(nodes)
    kept_inits = [t for t in m.graph.initializer if t.name != "model.tgt_emb.weight"]
    del m.graph.initializer[:]; m.graph.initializer.extend(kept_inits)
    onnx.save(m, str(dec_int8_path))


def export_int8_onnx(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, export_dir: Path) -> dict:
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    export_dir.mkdir(parents=True, exist_ok=True)
    model, c = model.cpu().eval(), model.config

    def _export_quant(wrap, args, fp32: Path, int8: Path, ins, outs, dyn, pre=None, post=None):
        with torch.no_grad():
            torch.onnx.export(wrap, args, str(fp32), input_names=ins, output_names=outs, dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
        if pre: pre(fp32)
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul"])
        if post: post(int8)
        onnx.checker.check_model(str(int8)); fp32.unlink(missing_ok=True)

    dummy_s, dummy_past = 24, 4
    s_ids, s_feats, s_mask = torch.randint(1, c.src_vocab_size, (1, dummy_s), dtype=torch.long), torch.zeros((1, dummy_s, c.feature_dim)), torch.ones((1, dummy_s))
    mk_names = lambda pfx: [f"{pfx}_{kv}_{i}" for i in range(c.dec_layers) for kv in ("k", "v")]
    cross_n, past_n, pres_n = mk_names("cross"), mk_names("past"), mk_names("present")
    enc_int8, dec_int8 = export_dir / "shobdo-sense-encoder-int8.onnx", export_dir / "shobdo-sense-decoder-int8.onnx"
    _export_quant(EncoderOnnxWrapper(model).eval(), (s_ids, s_feats, s_mask), export_dir / "encoder_fp32.onnx", enc_int8,
                  ["src_ids", "src_feats", "src_mask"], cross_n,
                  {"src_ids": {1: "src_len"}, "src_feats": {1: "src_len"}, "src_mask": {1: "src_len"}, **{k: {2: "src_len"} for k in cross_n}},
                  pre=_canonicalize_onnx_weights, post=_canonicalize_onnx_weights)
    cross_t = [torch.randn(1, c.dec_n_heads, dummy_s, c.dec_d_kv) for _ in cross_n]
    dummy_b = 2
    past_t = [torch.randn(dummy_b, c.dec_n_heads, dummy_past, c.dec_d_kv) for _ in past_n]
    _export_quant(DecoderStepOnnxWrapper(model).eval(), (torch.zeros((dummy_b, 1), dtype=torch.long), torch.tensor([0], dtype=torch.long), s_mask, *cross_t, *past_t),
                  export_dir / "decoder_fp32.onnx", dec_int8, ["token_id", "step_pos", "src_mask", *cross_n, *past_n], ["logits", *pres_n],
                  {"token_id": {0: "beam"}, "logits": {0: "beam"}, "src_mask": {1: "src_len"}, **{k: {2: "src_len"} for k in cross_n}, **{k: {0: "beam", 2: "past_len"} for k in past_n}, **{k: {0: "beam", 2: "total_len"} for k in pres_n}},
                  post=lambda p: _tie_decoder_embedding_int8(p, c))

    export_tokenizer_json(sp, export_dir / "shobdo-sense-tokenizer.json")
    es, ds = enc_int8.stat().st_size, dec_int8.stat().st_size
    meta = {
        "model": "shobdo-sense", "version": "0.3", "config": c.to_dict(), "frontend": frontend_meta(),
        "encoder_file": enc_int8.name, "decoder_file": dec_int8.name, "tokenizer_file": "shobdo-sense-tokenizer.json",
        "encoder_mb": round(es / 1e6, 2), "decoder_mb": round(ds / 1e6, 2), "total_mb": round((es + ds) / 1e6, 2),
    }
    onnx_decode, parity, tot_ms, tot_tok = make_onnx_decoder(export_dir, c, sp, threads=1), [], 0.0, 0
    for mode, text in ((MODE_BN, "ami banglay gan gai"), (MODE_MIX, "kal amar office e meeting ache"), (MODE_DIALECT, "তোর নাম কিতা?"), (MODE_FIX, "আমি আজ সকালে বারি যাব।")):
        pt_out = predict_one(model, sp, text, mode, torch.device("cpu"), beam_size=1)
        ox_out, ms, ntok = onnx_decode(text, mode, max_steps=96, return_stats=True)
        tot_ms += ms; tot_tok += max(ntok, 1)
        parity.append({"mode": mode, "src": text, "pytorch": pt_out, "onnx_int8": ox_out, "latency_ms": round(ms, 1)})
    meta["cpu_1t_tokens_per_sec"], meta["parity_probes"] = round(tot_tok / max(tot_ms / 1000.0, 1e-6), 1), parity
    (export_dir / "shobdo-sense-meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--data-dir", dict(type=Path, required=True)), ("--output", dict(type=Path, required=True)),
        ("--steps", dict(type=int, default=20000)), ("--batch-size", dict(type=int, default=32)),
        ("--grad-accum", dict(type=int, default=2)), ("--lr", dict(type=float, default=6e-4)),
        ("--warmup", dict(type=int, default=800)), ("--enc-layers", dict(type=int, default=3)),
        ("--enc-loops", dict(type=int, default=4)), ("--enc-d-ff", dict(type=int, default=1536)),
        ("--rdrop-alpha", dict(type=float, default=0.0, help="R-Drop KL consistency weight (e.g. 0.4)")),
        ("--swa-points", dict(type=int, default=3, choices=(3, 5))),
        ("--eval-scale", dict(type=int, default=1, help="Multiplier for test evaluation sample sizes (1 or 2)")),
        ("--run-ablations", dict(action="store_true", help="Also run Beam-4, Loop-Depth 1..K, and INT8 vs FP32 audit")),
        ("--resume-from", dict(type=Path, default=None, help="Warm-start model weights from an existing Sense .pt checkpoint")),
        ("--tokenizer", dict(type=Path, default=None, help="Reuse an existing SentencePiece .model file (required with --resume-from)")),
        ("--seed", dict(type=int, default=20261205)),
    ):
        p.add_argument(flag, **kw)
    args = p.parse_args()
    if torch is None or np is None or spm is None:
        raise ImportError("Training requires torch, numpy, and sentencepiece (pip install shobdo[train]).")

    t0 = time.time()
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    print(f"Device={device} amp_dtype={amp_dtype} grad_scaler={scaler.is_enabled()} rdrop={args.rdrop_alpha}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    if args.tokenizer is not None:
        import shutil
        tok_dst = args.output / "tok" / "shobdo_sense_sp.model"
        tok_dst.parent.mkdir(parents=True, exist_ok=True)
        if args.tokenizer.resolve() != tok_dst.resolve():
            shutil.copy2(args.tokenizer, tok_dst)
        sp_path = tok_dst
    else:
        sp_path = train_tokenizer(args.data_dir / "train.jsonl", args.output / "tok", vocab_size=8192)
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    if args.resume_from is not None:
        ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        cfg = SenseConfig.from_dict(ckpt["config"])
        model = ShobdoSenseModel(cfg)
        model.load_state_dict(ckpt["model"], strict=True)
        warm_info = {"resumed_from": str(args.resume_from), "resumed_step": int(ckpt.get("step", 0))}
    else:
        cfg = SenseConfig(tgt_vocab_size=sp.get_piece_size(), enc_layers=args.enc_layers, enc_loops=args.enc_loops, enc_d_ff=args.enc_d_ff)
        model = ShobdoSenseModel(cfg)
        warm_info = model.warm_start_from_flan_t5_small(sp)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ShobdoSenseModel params={n_params:,} ({cfg.enc_layers}x{cfg.enc_loops}={cfg.enc_layers * cfg.enc_loops} eff. enc layers, d_ff={cfg.enc_d_ff}) warm_start={warm_info}", flush=True)
    model.to(device)

    train_ds, val_ds = SenseDataset(args.data_dir / "train.jsonl", sp, cfg.max_src_len, cfg.max_tgt_len), SenseDataset(args.data_dir / "validation.jsonl", sp, cfg.max_src_len, cfg.max_tgt_len)
    train_loader = DataLoader(train_ds, batch_sampler=LengthBucketBatchSampler(train_ds.rows, args.batch_size, args.seed, True), num_workers=0, pin_memory=True, collate_fn=collate_sense)
    val_loader = DataLoader(val_ds, batch_sampler=LengthBucketBatchSampler(val_ds.rows, args.batch_size, args.seed, False), num_workers=0, pin_memory=True, collate_fn=collate_sense)

    enc_params = list(model.encoder.parameters()); enc_ids = {id(p) for p in enc_params}
    optimizer = torch.optim.AdamW([{"params": enc_params, "lr": args.lr}, {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": args.lr * 0.65}], weight_decay=0.01, betas=(0.9, 0.98))
    lr_scale = lambda st: (st + 1) / max(args.warmup, 1) if st < args.warmup else 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - args.warmup) / max(args.steps - args.warmup, 1))))
    best_val, tail_ckpts, train_curve = float("inf"), [], []
    tail_points, swa_weights = (({int(args.steps * p) for p in (0.80, 0.85, 0.90, 0.95)} | {args.steps}, (0.12, 0.16, 0.20, 0.24, 0.28)) if args.swa_points == 5 else ({int(args.steps * 0.85), int(args.steps * 0.93), args.steps}, (0.25, 0.35, 0.40)))
    step = micro = 0; running_loss = 0.0; use_amp = device.type == "cuda" and amp_dtype is not None
    model.train(); optimizer.zero_grad(set_to_none=True)

    while step < args.steps:
        for batch in train_loader:
            micro += 1
            s_ids, s_feats, s_mask, d_in, labels, tok_w = (batch[k].to(device, non_blocking=True) for k in ("src_ids", "src_feats", "src_mask", "dec_in", "labels", "tok_w"))
            valid_n, tok_w_f = (labels != -100).sum().clamp_min(1), tok_w.reshape(-1)
            ce = lambda lg: (F.cross_entropy(lg.reshape(-1, lg.size(-1)), labels.reshape(-1), ignore_index=-100, label_smoothing=0.05, reduction="none") * tok_w_f).sum() / valid_n
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                if args.rdrop_alpha > 0.0 and step >= args.warmup:
                    l2_all = model(*(torch.cat((t, t), dim=0) for t in (s_ids, s_feats, s_mask, d_in)))
                    bsz = s_ids.shape[0]; l1, l2 = l2_all[:bsz].float(), l2_all[bsz:].float()
                    valid = (labels != -100).reshape(-1)
                    lp1, lp2 = F.log_softmax(l1.reshape(-1, l1.size(-1))[valid], dim=-1), F.log_softmax(l2.reshape(-1, l2.size(-1))[valid], dim=-1)
                    kl = 0.5 * (F.kl_div(lp1, lp2.exp(), reduction="batchmean") + F.kl_div(lp2, lp1.exp(), reduction="batchmean"))
                    loss = (0.5 * (ce(l1) + ce(l2)) + args.rdrop_alpha * min(1.0, (step - args.warmup + 1) / max(args.warmup, 1)) * kl) / args.grad_accum
                else:
                    loss = ce(model(s_ids, s_feats, s_mask, d_in).float()) / args.grad_accum
            loss_val = float(loss.item())
            if not math.isfinite(loss_val): raise RuntimeError(f"Non-finite training loss at step {step} micro {micro}: {loss_val}")
            (scaler.scale(loss) if scaler.is_enabled() else loss).backward(); running_loss += loss_val
            if micro % args.grad_accum != 0: continue
            step += 1; sc = lr_scale(step)
            optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = args.lr * sc, args.lr * 0.65 * sc
            if scaler.is_enabled():
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(optimizer); scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if step % 200 == 0 or step == 1 or step == args.steps:
                avg_tr = running_loss / (1.0 if step == 1 else (200.0 if step % 200 == 0 else max(step % 200, 1))); running_loss = 0.0
                if step % 1000 == 0 or step == 1 or step == args.steps:
                    train_curve.append({"step": step, "train_loss": round(avg_tr, 4), "lr": round(optimizer.param_groups[0]["lr"], 7), "elapsed_s": round(time.time() - t0, 1)})
                print(f"[step {step}/{args.steps}] train_loss={avg_tr:.4f} lr={optimizer.param_groups[0]['lr']:.2e} elapsed={time.time()-t0:.0f}s", flush=True)
            if step % 2000 == 0 or step == args.steps:
                vl = eval_val_loss(model, val_loader, device, amp_dtype)
                if train_curve and train_curve[-1]["step"] == step: train_curve[-1]["val_nll"] = round(vl, 4)
                else: train_curve.append({"step": step, "val_nll": round(vl, 4), "elapsed_s": round(time.time() - t0, 1)})
                print(f"  [VAL step {step}] val_nll={vl:.4f} best={best_val:.4f}", flush=True)
                if math.isfinite(vl) and vl < best_val:
                    best_val = vl
                    torch.save({"config": cfg.to_dict(), "step": step, "val_nll": vl, "model": {k: v.cpu() for k, v in model.state_dict().items()}}, args.output / "best.pt")
            if step in tail_points: tail_ckpts.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            if step >= args.steps: break

    soup_val = None
    if len(tail_ckpts) == len(swa_weights):
        soup = {k: sum(w * ck[k].float() for w, ck in zip(swa_weights, tail_ckpts)).to(tail_ckpts[0][k].dtype) for k in tail_ckpts[0]}
        model.load_state_dict(soup); soup_val = eval_val_loss(model, val_loader, device, amp_dtype)
        print(f"[SOUP] {len(swa_weights)}-point SWA val_nll={soup_val:.4f} vs best_single={best_val:.4f}", flush=True)
        if soup_val <= best_val + 0.01: torch.save({"config": cfg.to_dict(), "step": step, "val_nll": soup_val, "model": soup}, args.output / "final_soup.pt")
    if soup_val is None or soup_val > best_val + 0.01:
        model.load_state_dict(torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)["model"])

    model.to(device).eval()
    eval_res = evaluate_all_benchmarks(model, sp, args.data_dir / "test.jsonl", device, eval_scale=args.eval_scale)
    export_meta = export_int8_onnx(model, sp, args.output / "export")
    model.to(device).eval()
    adv = run_advanced_sense_ablations(model, sp, args.data_dir / "test.jsonl", args.output / "export", device) if args.run_ablations else {}

    summary = {
        "params": n_params, "steps": args.steps, "batch_size": args.batch_size, "rdrop_alpha": args.rdrop_alpha,
        "swa_points": args.swa_points, "config": cfg.to_dict(), "warm_start": warm_info, "best_val_nll": round(best_val, 4),
        "soup_val_nll": round(soup_val, 4) if soup_val is not None else None, "elapsed_s": round(time.time() - t0, 1),
        "training_curve": train_curve, "benchmarks": eval_res, "onnx_export": export_meta, **adv,
    }
    (args.output / "sense_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SHOBDO SENSE PIPELINE COMPLETE ===", flush=True)
    print(json.dumps({
        "params": n_params, "elapsed_s": summary["elapsed_s"], "best_val_nll": summary["best_val_nll"],
        "soup_val_nll": summary["soup_val_nll"], "onnx_total_mb": export_meta["total_mb"], "cpu_1t_tok_s": export_meta["cpu_1t_tokens_per_sec"],
        "benchmarks": {k: {mk: mv for mk, mv in v.items() if mk not in ("examples", "by_region")} for k, v in eval_res.items()},
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
