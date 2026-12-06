"""Zero-shot out-of-domain evaluation of exported Shobdo Sense INT8 ONNX models on Rambler-Bangla dictation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo_sense.frontend import MODE_FIX, normalize_input  # noqa: E402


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


def run_onnx_eval(models_dir: Path, eval_jsonl: Path, output: Path, limit: int = 200, beam_size: int = 1) -> dict:
    from shobdo import SenseONNX

    sense = SenseONNX(models_dir, threads=2)
    rows = [json.loads(l) for l in eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bn_rows = [r for r in rows if r.get("lang") == "bn"][:limit // 2]
    mx_rows = [r for r in rows if r.get("lang") == "mixed"][:limit - len(bn_rows)]
    chosen, rng, refs, noisy, hyps, examples, t0 = bn_rows + mx_rows, random.Random(20261205), [], [], [], [], time.time()
    for r in chosen:
        ref = r["say"].strip()
        cor = corrupt_dictation_bn(ref, rng)
        hyp = sense.run(cor, mode=MODE_FIX, max_new_tokens=96, beam_size=beam_size)
        refs.append(ref)
        noisy.append(cor)
        hyps.append(hyp)
        if len(examples) < 8:
            examples.append({"id": r.get("id"), "lang": r.get("lang"), "noisy": cor, "ref": ref, "hyp": hyp})
    before, after = score_lists(refs, noisy), score_lists(refs, hyps)
    payload = {
        "dataset": "Rambler-Bangla tests/dictation/bangla_eval.jsonl (strict zero-shot held-out)",
        "n": len(chosen), "n_bn": len(bn_rows), "n_mixed": len(mx_rows), "beam_size": beam_size,
        "before_cer_pct": before["cer_pct"], "before_wer_pct": before["wer_pct"],
        "after_cer_pct": after["cer_pct"], "after_wer_pct": after["wer_pct"],
        "after_exact_pct": after["exact_pct"], "after_chrf2": after.get("chrf2"),
        "elapsed_s": round(time.time() - t0, 1), "examples": examples,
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
    p.add_argument("--beam-size", type=int, default=1)
    args = p.parse_args()
    run_onnx_eval(args.models_dir, args.eval_jsonl, args.output, args.limit, args.beam_size)


if __name__ == "__main__":
    main()
