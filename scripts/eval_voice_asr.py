"""Independent Bengali ASR evaluation for Shobdo Voice (CER, WER, PER, and hard-phone contrasts)."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import unicodedata
import numpy as np
import torch

from shobdo_voice.infer import load_model, speak
from shobdo_voice.model import Polish
from shobdo_voice.text import PHONE_SET, phonemize

ASR_MODEL = "bangla-speech-processing/BanglaASR"
CALIBRATED_DUAL_ASR_MODELS = (
    "bangla-speech-processing/BanglaASR",
    "openai/whisper-large-v3-turbo",
    "ai4bharat/indic-conformer-600m-multilingual",
)
_PUNCT = str.maketrans({ch: " " for ch in "।|,.;:?!\"'()-–\u2014[]{}"})
_TARGET_PHONES = {"w": "retroflex_t", "q": "retroflex_d", "R": "retroflex_flap", "r": "alveolar_r", "t": "dental_t", "d": "dental_d"}


def edit_distance(ref: list, hyp: list) -> int:
    dp = list(range(len(hyp) + 1))
    for i, ri in enumerate(ref, 1):
        prev, dp[0] = dp[0], i
        for j, hj in enumerate(hyp, 1):
            dp[j], prev = (prev if ri == hj else 1 + min(prev, dp[j], dp[j - 1])), dp[j]
    return dp[-1]


def align_pairs(ref: list, hyp: list) -> list[tuple[str | None, str | None]]:
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    dp[0] = list(range(m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    out, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            out.append((ref[i - 1], None))
            i -= 1
        else:
            out.append((None, hyp[j - 1]))
            j -= 1
    out.reverse()
    return out


def clean_bn_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")
    return " ".join(text.translate(_PUNCT).split())


def phones_only(text: str) -> list[str]:
    try:
        return [s for s in phonemize(text, mode="phonological").symbols if s in PHONE_SET]
    except ValueError:
        return []


def sample_balanced_manifest(manifest_path: Path, limit: int) -> list[dict]:
    by_sp: dict[str, list[dict]] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_sp.setdefault(r["speaker"], []).append(r)
    per_sp = max(1, limit // max(len(by_sp), 1))
    return [r for sp in sorted(by_sp) for r in by_sp[sp][:per_sp]]


class BanglaASRJudge:
    def __init__(self, device: str = "cuda", model_name: str = ASR_MODEL):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.device = torch.device(device)
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name).to(self.device).eval()
        if self.device.type == "cuda":
            self.model = self.model.half()

    def transcribe_batch(self, waves_24k: list[np.ndarray], batch_size: int = 16, **gen_kwargs) -> list[str]:
        from scipy.signal import resample_poly
        w16 = [resample_poly(w.astype(np.float64), 2, 3).astype(np.float32) for w in waves_24k]
        # Whisper/BanglaASR Bengali BPE expands ~2.5-3.5 tokens per UTF-8 char; 160 tokens truncates long SUBAK.KO clips mid-codepoint.
        max_new_tokens = int(gen_kwargs.pop("max_new_tokens", 440))
        out = []
        for i in range(0, len(w16), batch_size):
            feats = self.processor(w16[i:i + batch_size], sampling_rate=16000, return_tensors="pt").input_features.to(self.device, dtype=self.model.dtype)
            with torch.inference_mode():
                ids = self.model.generate(feats, max_new_tokens=max_new_tokens, **gen_kwargs)
            out.extend(self.processor.batch_decode(ids, skip_special_tokens=True))
        return out


def score_transcripts(refs: list[str], hyps: list[str]) -> dict:
    ced = ctot = wed = wtot = ped = ptot = 0
    hits, tot = Counter(), Counter()
    for r_raw, h_raw in zip(refs, hyps):
        rc, hc = clean_bn_text(r_raw), clean_bn_text(h_raw)
        r_ch, h_ch, rw, hw, rp, hp = list(rc.replace(" ", "")), list(hc.replace(" ", "")), rc.split(), hc.split(), phones_only(r_raw), phones_only(h_raw)
        ced, ctot = ced + edit_distance(r_ch, h_ch), ctot + max(len(r_ch), 1)
        wed, wtot = wed + edit_distance(rw, hw), wtot + max(len(rw), 1)
        ped, ptot = ped + edit_distance(rp, hp), ptot + max(len(rp), 1)
        for a, b in align_pairs(rp, hp):
            if a in _TARGET_PHONES:
                tot[_TARGET_PHONES[a]] += 1
                hits[_TARGET_PHONES[a]] += b == a
    return {
        "n_sentences": len(refs), "cer_pct": round(100.0 * ced / max(ctot, 1), 2),
        "wer_pct": round(100.0 * wed / max(wtot, 1), 2), "per_pct": round(100.0 * ped / max(ptot, 1), 2),
        "contrast_accuracy_pct": {k: round(100.0 * hits[k] / max(tot[k], 1), 2) for k in sorted(tot)}, "contrast_counts": dict(tot),
    }


def evaluate_system(judge: BanglaASRJudge, rows: list[dict], acoustic_root: Path | None, checkpoint: Path | None,
                    polish: bool, mode: str, device: str) -> dict:
    if checkpoint is None:
        waves = [torch.load(acoustic_root / r["path"], map_location="cpu", weights_only=True)["wave"].numpy() for r in rows]
    else:
        model, p_cfg = load_model(checkpoint, device=device), (Polish() if polish else None)
        waves = [speak(model, r["text"], r["speaker"], polish=p_cfg, mode=mode)[0].numpy() for r in rows]
    refs, voices, hyps = [r["text"] for r in rows], [r["speaker"] for r in rows], judge.transcribe_batch(waves)
    by_voice = {v: score_transcripts([r for r, sp in zip(refs, voices) if sp == v], [h for h, sp in zip(hyps, voices) if sp == v]) for v in sorted(set(voices))}
    return {"overall": score_transcripts(refs, hyps), "by_voice": by_voice,
            "sample_transcripts": [{"voice": v, "ref": r, "hyp": h} for v, r, h in zip(voices[:8], refs[:8], hyps[:8])]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flg, kw in (("--test-manifest", {"type": Path, "required": True}), ("--acoustic-root", {"type": Path, "required": True}),
                    ("--checkpoint", {"type": Path}), ("--plain", {"action": "store_true"}),
                    ("--mode", {"choices": ("phonological", "naive"), "default": "phonological"}),
                    ("--limit", {"type": int, "default": 160}), ("--device", {"default": "cuda"}), ("--output", {"type": Path, "required": True})):
        p.add_argument(flg, **kw)
    args = p.parse_args()
    t0 = time.time()
    result = evaluate_system(BanglaASRJudge(args.device), sample_balanced_manifest(args.test_manifest, args.limit),
                             args.acoustic_root, args.checkpoint, not args.plain, args.mode, args.device)
    result["elapsed_s"] = round(time.time() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "overall": result["overall"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
