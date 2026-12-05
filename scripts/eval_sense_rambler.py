"""Zero-shot out-of-domain evaluation of exported Shobdo Sense INT8 ONNX models on Rambler-Bangla dictation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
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
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            dp[j], prev = (prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])), dp[j]
    return dp[-1]


def corrupt_dictation_bn(text: str, rng: random.Random) -> str:
    """Apply realistic deterministic Bengali ASR/dictation corruptions."""
    out = text[:-1] if text.endswith("।") and rng.random() < 0.7 else text
    swaps = [("ড়", "র"), ("শ", "স"), ("ষ", "স"), ("ণ", "ন"), ("ী", "ি"), ("ূ", "ু"), ("ং", "ঙ")]
    rng.shuffle(swaps)
    applied = 0
    for src, dst in swaps:
        if src in out and applied < 2:
            out, applied = out.replace(src, dst, 1), applied + 1
    return out[:-1] if out == text and out.endswith("।") else out


def score_lists(refs: list[str], hyps: list[str]) -> dict:
    ced = ctot = wed = wtot = exact = 0
    nr, nh = [normalize_input(r) for r in refs], [normalize_input(h) for h in hyps]
    for rc, hc in zip(nr, nh):
        exact += rc == hc
        r_ch, h_ch, rw, hw = list(rc.replace(" ", "")), list(hc.replace(" ", "")), rc.split(), hc.split()
        ced, ctot = ced + edit_distance(r_ch, h_ch), ctot + max(len(r_ch), 1)
        wed, wtot = wed + edit_distance(rw, hw), wtot + max(len(rw), 1)
    res = {"n": len(nr), "cer_pct": round(100.0 * ced / max(ctot, 1), 2), "wer_pct": round(100.0 * wed / max(wtot, 1), 2),
           "exact_pct": round(100.0 * exact / max(len(nr), 1), 2)}
    try:
        import sacrebleu
        res["chrf2"] = round(float(sacrebleu.corpus_chrf(nh, [nr], word_order=2).score), 2)
    except Exception:
        pass
    return res


def decode_pieces(tok_json: dict, ids: list[int]) -> str:
    pieces = tok_json["pieces"]
    return "".join(pieces[i] for i in ids if 0 <= i < len(pieces) and i not in (0, 1, 2)).replace("\u2581", " ").strip()


def run_onnx_eval(models_dir: Path, eval_jsonl: Path, output: Path, limit: int = 200) -> dict:
    import onnxruntime as ort
    meta = json.loads((models_dir / "shobdo-sense-meta.json").read_text(encoding="utf-8"))
    tok_json, c = json.loads((models_dir / "shobdo-sense-tokenizer.json").read_text(encoding="utf-8")), meta["config"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    enc = ort.InferenceSession(str(models_dir / meta["encoder_file"]), opts, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(models_dir / meta["decoder_file"]), opts, providers=["CPUExecutionProvider"])

    def predict(text: str, mode: str) -> str:
        ids, feats = encode_source(text, mode, c["max_src_len"])
        s_m = np.ones((1, len(ids)), dtype=np.float32)
        cross = enc.run(None, {"src_ids": np.array([ids], dtype=np.int64), "src_feats": np.array([feats], dtype=np.float32), "src_mask": s_m})
        past = [np.zeros((1, c["dec_n_heads"], 0, c["dec_d_kv"]), dtype=np.float32) for _ in range(2 * c["dec_layers"])]
        cur, gen = 0, []
        for step in range(96):
            feed = {"token_id": np.array([[cur]], dtype=np.int64), "step_pos": np.array([step], dtype=np.int64), "src_mask": s_m,
                    **{f"{k}_{i}": src[2 * i + o] for i in range(c["dec_layers"]) for k, src, o in (("cross_k", cross, 0), ("cross_v", cross, 1), ("past_k", past, 0), ("past_v", past, 1))}}
            outs = dec.run(None, feed)
            if (nxt := int(np.argmax(outs[0][0]))) == c["eos_id"]:
                break
            gen.append(nxt)
            cur, past = nxt, outs[1:]
        return decode_pieces(tok_json, gen)

    rows = [json.loads(l) for l in eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_rows = [r for r in rows if r.get("lang") == "bn"][:limit // 2]
    mx_rows = [r for r in rows if r.get("lang") == "mixed"][:limit - len(bn_rows)]
    chosen, rng, refs, noisy, hyps, examples, t0 = bn_rows + mx_rows, random.Random(20261205), [], [], [], [], time.time()
    for r in chosen:
        ref = r["say"].strip()
        cor = corrupt_dictation_bn(ref, rng)
        hyp = predict(cor, MODE_FIX)
        refs.append(ref)
        noisy.append(cor)
        hyps.append(hyp)
        if len(examples) < 8:
            examples.append({"id": r.get("id"), "lang": r.get("lang"), "noisy": cor, "ref": ref, "hyp": hyp})
    before, after = score_lists(refs, noisy), score_lists(refs, hyps)
    payload = {
        "dataset": "Rambler-Bangla tests/dictation/bangla_eval.jsonl (strict zero-shot held-out)",
        "n": len(chosen), "n_bn": len(bn_rows), "n_mixed": len(mx_rows), "before_cer_pct": before["cer_pct"],
        "before_wer_pct": before["wer_pct"], "after_cer_pct": after["cer_pct"], "after_wer_pct": after["wer_pct"],
        "after_exact_pct": after["exact_pct"], "after_chrf2": after.get("chrf2"), "elapsed_s": round(time.time() - t0, 1), "examples": examples,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "examples"}, ensure_ascii=False, indent=2))
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--eval-jsonl", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=160)
    args = p.parse_args()
    run_onnx_eval(args.models_dir, args.eval_jsonl, args.output, args.limit)


if __name__ == "__main__":
    main()
