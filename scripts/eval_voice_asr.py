"""Independent Bengali ASR evaluation for Shobdo Voice (CER, WER, PER, and hard-phone contrasts)."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import unicodedata
import numpy as np
import soundfile as sf
import torch

from shobdo_voice.infer import load_model, speak
from shobdo_voice.model import Polish
from shobdo_voice.text import PHONE_SET, normalize_bangla, phonemize

ASR_MODEL = "bangla-speech-processing/BanglaASR"


def edit_distance(ref: list, hyp: list) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = prev if ri == hyp[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def align_pairs(ref: list, hyp: list) -> list[tuple[str | None, str | None]]:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    out = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            out.append((ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            out.append((ref[i - 1], None))
            i -= 1
        else:
            out.append((None, hyp[j - 1]))
            j -= 1
    out.reverse()
    return out


def clean_bn_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
    for ch in "।|,.;:?!\"'()-–—[]{}":
        text = text.replace(ch, " ")
    return " ".join(text.split())


def phones_only(text: str) -> list[str]:
    try:
        p = phonemize(text, mode="phonological")
        return [s for s in p.symbols if s in PHONE_SET]
    except ValueError:
        return []


class BanglaASRJudge:
    def __init__(self, device: str = "cuda", model_name: str = ASR_MODEL):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.device = torch.device(device)
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name).to(self.device).eval()
        if self.device.type == "cuda":
            self.model = self.model.half()

    def transcribe_batch(self, waves_24k: list[np.ndarray], batch_size: int = 16) -> list[str]:
        from scipy.signal import resample_poly
        waves_16k = [resample_poly(w.astype(np.float64), 2, 3).astype(np.float32) for w in waves_24k]
        results = []
        for i in range(0, len(waves_16k), batch_size):
            chunk = waves_16k[i:i + batch_size]
            feats = self.processor(chunk, sampling_rate=16000, return_tensors="pt").input_features
            feats = feats.to(self.device, dtype=self.model.dtype)
            with torch.inference_mode():
                ids = self.model.generate(feats, max_new_tokens=160)
            results.extend(self.processor.batch_decode(ids, skip_special_tokens=True))
        return results


def score_transcripts(refs: list[str], hyps: list[str]) -> dict:
    char_ed = char_tot = word_ed = word_tot = ph_ed = ph_tot = 0
    contrast_hits = Counter()
    contrast_tot = Counter()
    target_phones = {"w": "retroflex_t", "q": "retroflex_d", "R": "retroflex_flap", "r": "alveolar_r", "t": "dental_t", "d": "dental_d"}

    for r_raw, h_raw in zip(refs, hyps):
        rc = clean_bn_text(r_raw)
        hc = clean_bn_text(h_raw)
        char_ed += edit_distance(list(rc.replace(" ", "")), list(hc.replace(" ", "")))
        char_tot += max(len(rc.replace(" ", "")), 1)
        rw, hw = rc.split(), hc.split()
        word_ed += edit_distance(rw, hw)
        word_tot += max(len(rw), 1)
        rp, hp = phones_only(r_raw), phones_only(h_raw)
        ph_ed += edit_distance(rp, hp)
        ph_tot += max(len(rp), 1)

        aligned = align_pairs(rp, hp)
        for k, (a, b) in enumerate(aligned):
            if a in target_phones:
                contrast_tot[target_phones[a]] += 1
                if b == a:
                    contrast_hits[target_phones[a]] += 1

    contrasts = {
        name: round(100.0 * contrast_hits[name] / max(contrast_tot[name], 1), 2)
        for name in sorted(contrast_tot)
    }
    return {
        "n_sentences": len(refs),
        "cer_pct": round(100.0 * char_ed / max(char_tot, 1), 2),
        "wer_pct": round(100.0 * word_ed / max(word_tot, 1), 2),
        "per_pct": round(100.0 * ph_ed / max(ph_tot, 1), 2),
        "contrast_accuracy_pct": contrasts,
        "contrast_counts": dict(contrast_tot),
    }


def evaluate_system(judge: BanglaASRJudge, rows: list[dict], acoustic_root: Path | None, checkpoint: Path | None,
                    polish: bool, mode: str, device: str) -> dict:
    waves = []
    refs = []
    voices = []
    if checkpoint is None:
        # Human ground-truth recordings
        for r in rows:
            sample = torch.load(acoustic_root / r["path"], map_location="cpu", weights_only=True)
            waves.append(sample["wave"].numpy())
            refs.append(r["text"])
            voices.append(r["speaker"])
    else:
        model = load_model(checkpoint, device=device)
        p_cfg = Polish() if polish else None
        for r in rows:
            wav, _, _ = speak(model, r["text"], r["speaker"], polish=p_cfg, mode=mode)
            waves.append(wav.numpy())
            refs.append(r["text"])
            voices.append(r["speaker"])

    hyps = judge.transcribe_batch(waves)
    overall = score_transcripts(refs, hyps)
    by_voice = {}
    for v in sorted(set(voices)):
        vr = [r for r, sp in zip(refs, voices) if sp == v]
        vh = [h for h, sp in zip(hyps, voices) if sp == v]
        by_voice[v] = score_transcripts(vr, vh)
    samples = [{"voice": v, "ref": r, "hyp": h} for v, r, h in zip(voices[:8], refs[:8], hyps[:8])]
    return {"overall": overall, "by_voice": by_voice, "sample_transcripts": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--acoustic-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--mode", choices=("phonological", "naive"), default="phonological")
    parser.add_argument("--limit", type=int, default=160)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    all_rows = [json.loads(line) for line in args.test_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Balanced sampling across female and male speakers
    by_sp = {}
    for r in all_rows:
        by_sp.setdefault(r["speaker"], []).append(r)
    chosen = []
    per_sp = max(1, args.limit // max(len(by_sp), 1))
    for sp in sorted(by_sp):
        chosen.extend(by_sp[sp][:per_sp])

    judge = BanglaASRJudge(args.device)
    t0 = time.time()
    result = evaluate_system(judge, chosen, args.acoustic_root, args.checkpoint, not args.plain, args.mode, args.device)
    result["elapsed_s"] = round(time.time() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "overall": result["overall"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
