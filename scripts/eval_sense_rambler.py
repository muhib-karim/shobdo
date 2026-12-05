"""Evaluate exported Shobdo Sense INT8 ONNX models strictly zero-shot / out-of-domain
on a held-out real Bangladeshi dictation dataset (e.g., Rambler-Bangla bangla_eval.jsonl).

Uses deterministic realistic Bengali dictation corruption (phonetic sibilant/nasal/flap
confusions, missing dari/punctuation, dropped hasanta) to test <fix> repair without
touching any training data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo_sense.frontend import MODE_FIX, encode_source, normalize_input  # noqa: E402


def edit_distance(a: list, b: list) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def corrupt_dictation_bn(text: str, rng: random.Random) -> str:
    """Apply realistic Bengali ASR/dictation errors deterministically per sentence."""
    out = text
    # Drop final dari or question mark on half of sentences
    if out.endswith("।") and rng.random() < 0.7:
        out = out[:-1]
    swaps = [
        ("ড়", "র"),
        ("শ", "স"),
        ("ষ", "স"),
        ("ণ", "ন"),
        ("ী", "ি"),
        ("ূ", "ু"),
        ("ং", "ঙ"),
    ]
    rng.shuffle(swaps)
    applied = 0
    for src, dst in swaps:
        if src in out and applied < 2:
            out = out.replace(src, dst, 1)
            applied += 1
    if out == text and out.endswith("।"):
        out = out[:-1]
    return out


def score_lists(refs: list[str], hyps: list[str]) -> dict:
    ced = ctot = wed = wtot = exact = 0
    norm_refs = [normalize_input(r) for r in refs]
    norm_hyps = [normalize_input(h) for h in hyps]
    for rc, hc in zip(norm_refs, norm_hyps):
        if rc == hc:
            exact += 1
        ced += edit_distance(list(rc.replace(" ", "")), list(hc.replace(" ", "")))
        ctot += max(len(rc.replace(" ", "")), 1)
        rw, hw = rc.split(), hc.split()
        wed += edit_distance(rw, hw)
        wtot += max(len(rw), 1)
    res = {
        "n": len(norm_refs),
        "cer_pct": round(100.0 * ced / max(ctot, 1), 2),
        "wer_pct": round(100.0 * wed / max(wtot, 1), 2),
        "exact_pct": round(100.0 * exact / max(len(norm_refs), 1), 2),
    }
    try:
        import sacrebleu
        res["chrf2"] = round(float(sacrebleu.corpus_chrf(norm_hyps, [norm_refs], word_order=2).score), 2)
    except Exception:
        pass
    return res


def decode_pieces(tok_json: dict, ids: list[int]) -> str:
    pieces = tok_json["pieces"]
    raw = "".join(pieces[i] for i in ids if 0 <= i < len(pieces) and i not in (0, 1, 2))
    return raw.replace("\u2581", " ").strip()


def run_onnx_eval(models_dir: Path, eval_jsonl: Path, output: Path, limit: int = 200) -> dict:
    import onnxruntime as ort

    meta = json.loads((models_dir / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
    tok_json = json.loads((models_dir / "shobdo-sense-tokenizer.json").read_text(encoding="utf-8"))
    c = meta["config"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    enc_sess = ort.InferenceSession(str(models_dir / meta["encoder_file"]), opts, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(models_dir / meta["decoder_file"]), opts, providers=["CPUExecutionProvider"])

    def predict(text: str, mode: str) -> str:
        ids, feats = encode_source(text, mode, c["max_src_len"])
        s_i = np.array([ids], dtype=np.int64)
        s_f = np.array([feats], dtype=np.float32)
        s_m = np.ones((1, len(ids)), dtype=np.float32)
        cross = enc_sess.run(None, {"src_ids": s_i, "src_feats": s_f, "src_mask": s_m})
        past = [np.zeros((1, c["dec_n_heads"], 0, c["dec_d_kv"]), dtype=np.float32) for _ in range(2 * c["dec_layers"])]
        cur = 0
        gen = []
        for step in range(96):
            feed = {
                "token_id": np.array([[cur]], dtype=np.int64),
                "step_pos": np.array([step], dtype=np.int64),
                "src_mask": s_m,
            }
            for i in range(c["dec_layers"]):
                feed[f"cross_k_{i}"] = cross[2 * i]
                feed[f"cross_v_{i}"] = cross[2 * i + 1]
                feed[f"past_k_{i}"] = past[2 * i]
                feed[f"past_v_{i}"] = past[2 * i + 1]
            outs = dec_sess.run(None, feed)
            nxt = int(np.argmax(outs[0][0]))
            if nxt == c["eos_id"]:
                break
            gen.append(nxt)
            cur = nxt
            past = outs[1:]
        return decode_pieces(tok_json, gen)

    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    bn_rows = [r for r in rows if r.get("lang") == "bn"][: limit // 2]
    mx_rows = [r for r in rows if r.get("lang") == "mixed"][: limit - len(bn_rows)]
    chosen = bn_rows + mx_rows

    rng = random.Random(20261205)
    refs, noisy, hyps = [], [], []
    examples = []
    t0 = time.time()
    for r in chosen:
        ref = r["say"].strip()
        cor = corrupt_dictation_bn(ref, rng)
        hyp = predict(cor, MODE_FIX)
        refs.append(ref)
        noisy.append(cor)
        hyps.append(hyp)
        if len(examples) < 8:
            examples.append({"id": r.get("id"), "lang": r.get("lang"), "noisy": cor, "ref": ref, "hyp": hyp})

    before = score_lists(refs, noisy)
    after = score_lists(refs, hyps)
    payload = {
        "dataset": "Rambler-Bangla tests/dictation/bangla_eval.jsonl (strict zero-shot held-out)",
        "n": len(chosen),
        "n_bn": len(bn_rows),
        "n_mixed": len(mx_rows),
        "before_cer_pct": before["cer_pct"],
        "before_wer_pct": before["wer_pct"],
        "after_cer_pct": after["cer_pct"],
        "after_wer_pct": after["wer_pct"],
        "after_exact_pct": after["exact_pct"],
        "after_chrf2": after.get("chrf2"),
        "elapsed_s": round(time.time() - t0, 1),
        "examples": examples,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "examples"}, ensure_ascii=False, indent=2))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=160)
    args = parser.parse_args()
    run_onnx_eval(args.models_dir, args.eval_jsonl, args.output, args.limit)


if __name__ == "__main__":
    main()
