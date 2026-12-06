"""Clean-room Apache-2.0 / MIT teacher distillation factory for Shobdo Sense v2.0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.antileak_global import assert_registered_source, assert_zero_leakage
from shobdo_sense.frontend import normalize_input

APPROVED_TEACHERS = (
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen2.5-32B-Instruct",
    "ai4bharat/indictrans2-indic-en-1B",
)

TASK_PROMPTS = {
    "<mix>": "Convert the following Standard Bangla sentence into natural Bangladeshi Banglish-English code-mixed input (Latin script). Return only the input line.\nSentence: {text}",
    "<dialect>": "Rewrite the following Standard Bangla sentence into natural {region} regional dialect (Bengali script). Return only the dialect sentence.\nSentence: {text}",
    "<register>": "Convert the following Bangla sentence between Shadhu and Cholito register cleanly. Return only the converted sentence.\nSentence: {text}",
    "<roman>": "Transliterate the following Bangla sentence into natural readable Latin Banglish. Return only the Latin text.\nSentence: {text}",
}


def validate_teacher_and_seed(teacher_id: str, seed_corpus_id: str) -> tuple[dict, dict]:
    """Fail closed unless both teacher and seed corpus are clean-room Apache-2.0/MIT/CC-BY-4.0/CC0."""
    t_reg = assert_registered_source(teacher_id, require_distillation=True)
    s_reg = assert_registered_source(seed_corpus_id, require_distillation=True)
    return t_reg, s_reg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", default="Qwen/Qwen3-30B-A3B")
    p.add_argument("--seed-corpus", default="ai4bharat/sangraha")
    p.add_argument("--seeds-jsonl", type=Path, required=True)
    p.add_argument("--mode", choices=tuple(TASK_PROMPTS), default="<mix>")
    p.add_argument("--region", default="Sylhet")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=1000)
    args = p.parse_args()

    validate_teacher_and_seed(args.teacher, args.seed_corpus)
    seeds = [json.loads(l) for l in args.seeds_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()][: args.limit]

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.teacher, dtype="bfloat16", max_model_len=1024)
    sp = SamplingParams(temperature=0.35, top_p=0.9, max_tokens=160)
    prompts = [TASK_PROMPTS[args.mode].format(text=normalize_input(s["text"]), region=args.region) for s in seeds]
    outputs = llm.generate(prompts, sp)

    rows = []
    for seed, out in zip(seeds, outputs):
        gen = normalize_input(out.outputs[0].text.strip().splitlines()[0] if out.outputs else "")
        ref = normalize_input(seed["text"])
        if gen and ref and gen != ref:
            if args.mode in ("<mix>", "<dialect>"):
                tgt = f"[{args.region}] {ref}" if args.mode == "<dialect>" else ref
                rows.append({"mode": args.mode, "src": gen, "tgt": tgt, "source": f"distill_{args.teacher.split('/')[-1]}"})
            else:
                rows.append({"mode": args.mode, "src": ref, "tgt": gen, "source": f"distill_{args.teacher.split('/')[-1]}"})

    assert_zero_leakage(rows, [], audit_path=args.output.with_suffix(".leakage_audit.json"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"distilled": len(rows), "teacher": args.teacher, "mode": args.mode}), flush=True)


if __name__ == "__main__":
    main()
