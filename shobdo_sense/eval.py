"""Evaluation, benchmark scoring, Beam-4/loop ablations, and FP32-vs-INT8 audits for Shobdo Sense."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
import re

from shobdo_sense.frontend import MODE_BN, MODE_DIALECT, MODE_FIX, MODE_MIX, encode_source, mix_latin_bias_ids, normalize_input

try:
    import sentencepiece as spm
except ImportError:
    spm = None
try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from shobdo_sense.model import ShobdoSenseModel
except ImportError:
    torch = F = DataLoader = ShobdoSenseModel = None

_REG_PAT = re.compile(r"^\[([A-Za-z]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$")
_SP_PIECES_CACHE: dict[tuple, list[str]] = {}


def edit_distance(a, b) -> int:
    """Fast exact Levenshtein distance via prefix/suffix trimming + Myers' bit-parallel DP."""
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
    peq: dict = {}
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


def eval_val_loss(model: ShobdoSenseModel, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype | None = None) -> float:
    model.eval()
    tot_loss, tot_tok, use_amp = 0.0, 0, (device.type == "cuda" and amp_dtype is not None)
    with torch.no_grad():
        for b in loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(b["src_ids"].to(device), b["src_feats"].to(device), b["src_mask"].to(device), b["dec_in"].to(device))
                labels = b["labels"].to(device)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, reduction="sum")
            tot_loss += float(loss.item())
            tot_tok += int((labels != -100).sum().item())
    model.train()
    return tot_loss / max(tot_tok, 1)


def _mix_logit_bias(sp: spm.SentencePieceProcessor, src: str, device: torch.device, bias: float = 1.5) -> torch.Tensor | None:
    n = sp.get_piece_size()
    ck = (n, sp.id_to_piece(min(3, n - 1)), sp.id_to_piece(n // 2), sp.id_to_piece(n - 1)) if n else (0,)
    if (pieces := _SP_PIECES_CACHE.get(ck)) is None:
        pieces = [sp.id_to_piece(i) for i in range(n)]
        if len(_SP_PIECES_CACHE) > 8:
            _SP_PIECES_CACHE.clear()
        _SP_PIECES_CACHE[ck] = pieces
    ids = mix_latin_bias_ids(src, pieces)
    if not ids:
        return None
    vec = torch.zeros(sp.get_piece_size(), dtype=torch.float32, device=device)
    vec[ids] = bias
    return vec


def predict_one(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, src: str, mode: str, device: torch.device,
                beam_size: int = 4, n_loops: int | None = None) -> str:
    schema = 2 if model.config.src_vocab_size >= 197 else 1
    s_ids, s_feats = encode_source(src, mode, model.config.max_src_len, schema=schema)
    t_ids = torch.tensor([s_ids], dtype=torch.long, device=device)
    t_feats, t_mask = torch.tensor([s_feats], dtype=torch.float32, device=device), torch.ones((1, len(s_ids)), device=device)
    bias = _mix_logit_bias(sp, src, device) if mode == MODE_MIX else None
    out = (
        model.generate_beam(t_ids, t_feats, t_mask, beam_size=beam_size, max_new_tokens=160, n_loops=n_loops, logit_bias=bias)
        if beam_size > 1
        else model.generate_greedy(t_ids, t_feats, t_mask, max_new_tokens=160, n_loops=n_loops, logit_bias=bias)
    )
    return normalize_input(sp.decode(out))


def _score_pair_list(refs: list[str], hyps: list[str]) -> dict:
    import sacrebleu
    ced = ctot = wed = wtot = exact = 0
    nr, nh = [normalize_input(r) for r in refs], [normalize_input(h) for h in hyps]
    for r, h in zip(nr, nh):
        exact += int(r == h)
        rc, hc = r.replace(" ", ""), h.replace(" ", "")
        ced += edit_distance(rc, hc)
        ctot += max(len(rc), 1)
        rw, hw = r.split(), h.split()
        wed += edit_distance(rw, hw)
        wtot += max(len(rw), 1)
    return {
        "n": len(nr), "cer_pct": round(100.0 * ced / max(ctot, 1), 2), "wer_pct": round(100.0 * wed / max(wtot, 1), 2),
        "exact_pct": round(100.0 * exact / max(len(nr), 1), 2),
        "chrf2": round(float(sacrebleu.corpus_chrf(nh, [nr], word_order=2).score), 2),
        "bleu": round(float(sacrebleu.corpus_bleu(nh, [nr]).score), 2),
    }


def _load_test_buckets(test_jsonl: Path) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    tag_map = {
        (MODE_BN, "banglatlit"): "banglatlit_bn",
        (MODE_DIALECT, "vashantor_bn"): "vashantor_dialect_bn",
        (MODE_DIALECT, "vashantor_bl"): "vashantor_dialect_bl",
    }
    for line in test_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        mode, src = r["mode"], r.get("source", r["mode"])
        key = tag_map.get((mode, src)) or (
            "aksharantar_bn" if mode == MODE_BN and src.startswith("aksharantar")
            else ("code_mix" if mode == MODE_MIX else ("asr_fix" if mode == MODE_FIX else None))
        )
        if key:
            buckets[key].append(r)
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
        hits += hit
        std_r.append(rs)
        std_h.append(hs)
        if include_gloss and re_s:
            en_r.append(re_s)
            en_h.append(he_s)
        pr = by_reg[rr]
        pr["r"].append(rs)
        pr["h"].append(hs)
        pr["hits"] += hit
        pr["n"] += 1
        if len(examples) < max_examples:
            examples.append({"region": rr, "src": r["src"], "ref": r["tgt"], "hyp": hyp})
    out = _score_pair_list(std_r, std_h)
    out["region_acc_pct"] = round(100.0 * hits / max(len(items), 1), 2)
    if include_gloss and en_r:
        out["english_gloss_chrf2"] = round(float(sacrebleu.corpus_chrf(en_h, [en_r], word_order=2).score), 2)
    out["by_region"] = {k: {**_score_pair_list(d["r"], d["h"]), "region_acc_pct": round(100.0 * d["hits"] / max(d["n"], 1), 2)} for k, d in sorted(by_reg.items())}
    if max_examples:
        out["examples"] = examples
    return out


def evaluate_all_benchmarks(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, test_jsonl: Path, device: torch.device,
                            eval_scale: int = 1, beam_size: int = 1, n_loops: int | None = None, predict_fn=None) -> dict:
    model.eval()
    by_bucket, results, rng, scale = _load_test_buckets(test_jsonl), {}, random.Random(42), max(1, eval_scale)
    infer = predict_fn or (lambda src, mode: predict_one(model, sp, src, mode, device, beam_size=beam_size, n_loops=n_loops))
    for bname, base_limit in (("banglatlit_bn", 400), ("aksharantar_bn", 300), ("code_mix", 350), ("asr_fix", 350)):
        sub = list(by_bucket[bname])
        rng.shuffle(sub)
        sub = sub[: base_limit * scale]
        if not sub:
            continue
        refs, hyps = [r["tgt"] for r in sub], [infer(r["src"], r["mode"]) for r in sub]
        m = _score_pair_list(refs, hyps)
        if bname == "code_mix":
            en_tot = en_hit = 0
            for r_s, h_s in zip(refs, hyps):
                hyp_en = {w.lower() for w in re.findall(r"[A-Za-z]{2,}", h_s)}
                for w in re.findall(r"[A-Za-z]{2,}", r_s):
                    en_tot += 1
                    en_hit += int(w.lower() in hyp_en)
            m["english_preservation_pct"] = round(100.0 * en_hit / max(en_tot, 1), 2)
        elif bname == "asr_fix":
            before = _score_pair_list(refs, [r["src"] for r in sub])
            m["cer_before_repair_pct"], m["wer_before_repair_pct"] = before["cer_pct"], before["wer_pct"]
        m["examples"] = [{"src": r["src"], "ref": r["tgt"], "hyp": h} for r, h in zip(sub[:6], hyps[:6])]
        results[bname] = m
    for bname in ("vashantor_dialect_bn", "vashantor_dialect_bl"):
        if not by_bucket[bname]:
            continue
        by_reg = defaultdict(list)
        for r in by_bucket[bname]:
            by_reg[r["region"]].append(r)
        results[bname] = _eval_dialect_rows([r for reg in sorted(by_reg) for r in by_reg[reg][: 100 * scale]], infer, include_gloss=True, max_examples=8)
    return results


def run_advanced_sense_ablations(model: ShobdoSenseModel, sp: spm.SentencePieceProcessor, test_jsonl: Path, export_dir: Path, device: torch.device) -> dict:
    """Measure Beam-4 vs Greedy, Looped Encoder Depth (1..enc_loops), and INT8 vs FP32 parity."""
    from shobdo_sense.export import make_onnx_decoder

    by_bucket, vash_by_reg = _load_test_buckets(test_jsonl), defaultdict(list)
    for r in by_bucket["vashantor_dialect_bn"]:
        vash_by_reg[r["region"]].append(r)
    vash_250 = [r for reg in sorted(vash_by_reg) for r in vash_by_reg[reg][:50]]
    vash_500 = [r for reg in sorted(vash_by_reg) for r in vash_by_reg[reg][:100]]
    tlit_all = list(by_bucket["banglatlit_bn"])
    random.Random(42).shuffle(tlit_all)
    tlit_250 = tlit_all[:250]
    score_plain = lambda items, fn: _score_pair_list([r["tgt"] for r in items], [fn(r["src"], r["mode"]) for r in items])

    print("Running Looped Encoder Depth Ablation (1..enc_loops)...", flush=True)
    loop_ablation = []
    for k in range(1, model.config.enc_loops + 1):
        inf_k = lambda s, m, kk=k: predict_one(model, sp, s, m, device, beam_size=1, n_loops=kk)
        tm, vm = score_plain(tlit_250, inf_k), _eval_dialect_rows(vash_250, inf_k)
        loop_ablation.append({
            "loops": k, "effective_encoder_layers": k * model.config.enc_layers, "banglatlit_cer_pct": tm["cer_pct"],
            "banglatlit_chrf2": tm["chrf2"], "vashantor_cer_pct": vm["cer_pct"], "vashantor_bleu": vm["bleu"],
            "vashantor_region_acc_pct": vm["region_acc_pct"],
        })
        print("  loop", k, loop_ablation[-1], flush=True)

    print("Running Beam-4 vs Greedy decoding benchmark...", flush=True)
    inf_b4 = lambda s, m: predict_one(model, sp, s, m, device, beam_size=4)
    beam_vash, beam_tlit = _eval_dialect_rows(vash_500, inf_b4), score_plain(tlit_250, inf_b4)
    print("  Beam-4 Vashantor CER:", beam_vash["cer_pct"], "BLEU:", beam_vash["bleu"], "RegAcc:", beam_vash["region_acc_pct"], flush=True)

    print("Running INT8 ONNX vs FP32 PyTorch quantization fidelity audit...", flush=True)
    onnx_inf = make_onnx_decoder(export_dir, model.config, sp, threads=4)
    fp_inf = lambda s, m: predict_one(model, sp, s, m, device, beam_size=1)
    quant_audit = {}
    for key, items in (("banglatlit_bn", tlit_250[:150]), ("code_mix", by_bucket["code_mix"][:150]), ("asr_fix", by_bucket["asr_fix"][:150]), ("vashantor_dialect_bn", vash_250[:150])):
        ev = _eval_dialect_rows if key == "vashantor_dialect_bn" else score_plain
        fp_m, i8_m = ev(items, fp_inf), ev(items, onnx_inf)
        quant_audit[key] = {
            "n": len(items), "fp32_cer_pct": fp_m["cer_pct"], "int8_cer_pct": i8_m["cer_pct"],
            "delta_cer_pct": round(i8_m["cer_pct"] - fp_m["cer_pct"], 2), "fp32_chrf2": fp_m["chrf2"], "int8_chrf2": i8_m["chrf2"],
        }
        print("  INT8 audit", key, quant_audit[key], flush=True)
    return {
        "loop_depth_ablation": loop_ablation,
        "beam_search_eval": {"vashantor_dialect_bn_beam4": beam_vash, "banglatlit_bn_beam4": beam_tlit},
        "int8_quantization_audit": quant_audit,
    }
