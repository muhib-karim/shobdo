# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0) for Bengali wav2vec2 CTC alignment.
"""Offline phoneme-level forced alignment for Bengali recordings (annotation time only)."""
from dataclasses import dataclass
import math
try:
    import numpy as np
except ImportError:
    np = None

from .text import PHONE_SET, PHONE_SET_V2, PUNCTUATION, SP, UNK, VOICELESS, VOWEL_SET, VOWEL_SET_V2

ALIGNER_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
ALIGNER_RATE, ALIGNER_STRIDE, ALIGNER_CENTER, ALIGNMENT_VERSION = 16000, 320, 200, 3
PAUSING = PUNCTUATION
_ORAL = {"O": "ɔ", "o": "o", "a": "a", "i": "i", "u": "u", "e": "e", "E": "æ"}
_NASAL_IPA = {"O~": "ɔ̃", "o~": "õ", "a~": "ã", "i~": "ĩ", "u~": "ũ", "e~": "ẽ", "E~": "æ̃", "oi~": "ɔɪ", "ou~": "oʊ"}
ALIGNER_LABELS = {
    **_ORAL, **_NASAL_IPA, "oi": "ɔɪ", "ou": "oʊ", UNK: "<unk>",
    "k": "k", "g": "ɡ", "N": "ŋ", "c": "tʃ", "j": "dʒ", "w": "ʈ", "q": "ɖ", "R": "ɽ",
    "t": "t", "d": "d", "n": "n", "p": "p", "b": "b", "m": "m", "y": "j", "r": "r", "l": "l", "S": "ʃ", "s": "s", "h": "h",
    # Schema v2 bilingual additions
    "I": "ɪ", "U": "ʊ", "@": "ə", "3": "ɜ", "V": "ʌ", "A": "ɑ", "ai": "aɪ", "au": "aʊ", "ei": "eɪ",
    "f": "f", "v": "v", "T": "θ", "D": "ð", "z": "z", "Z": "ʒ", "r\\": "ɹ", "W": "w", "L": "l",
}
_LABEL_FALLBACKS = {
    "ɔ": ("o", "a"), "o": ("oː", "ɔ"), "æ": ("a", "e"), "ɔɪ": ("o", "aɪ"), "oʊ": ("oː", "o"),
    "ʈ": ("t",), "ɖ": ("d",), "ɽ": ("r", "ɾ"),
    "ɔ̃": ("ɔ", "o"), "õ": ("o", "oː"), "ã": ("a",), "ĩ": ("i",), "ũ": ("u",), "ẽ": ("e",), "æ̃": ("æ", "a"),
    "ɪ": ("i",), "ʊ": ("u",), "ə": ("a", "ɔ"), "ɜ": ("a", "e"), "ʌ": ("a",), "ɑ": ("a",),
    "aɪ": ("a", "i"), "aʊ": ("a", "u"), "eɪ": ("e", "i"), "θ": ("t",), "ð": ("d",), "ʒ": ("dʒ", "z"), "ɹ": ("r",),
}
_DUAL_TARGET_SYMBOLS = {"o": ("o", "oː")}

@dataclass(frozen=True)
class AlignmentSettings:
    onset_offset_seconds: float = -0.019
    min_pause_frames: int = 5
    silence_below_peak_db: float = 45.0
    silence_above_floor_db: float = 8.0
    silence_ceiling_below_peak_db: float = 30.0
    energy_window: int = 512

    def to_dict(self): return {"alignment_version": ALIGNMENT_VERSION, "aligner": ALIGNER_MODEL, **self.__dict__}

def ctc_viterbi(log_probs, labels, blank=0):
    frames, count = log_probs.shape[0], len(labels)
    if count < 1: raise ValueError("no labels to align")
    states = 2 * count + 1
    ext, skip = np.full(states, blank, dtype=np.int64), np.zeros(states, dtype=bool)
    ext[1::2] = labels
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    score = np.full(states, -np.inf)
    score[0], score[1] = log_probs[0, blank], log_probs[0, ext[1]]
    back, one, two = np.zeros((frames, states), dtype=np.int8), np.full(states, -np.inf), np.full(states, -np.inf)
    for t in range(1, frames):
        one[1:], two[2:] = score[:-1], score[:-2]
        two[~skip] = -np.inf
        best, choice = score.copy(), np.zeros(states, dtype=np.int8)
        m1 = one > best; best[m1], choice[m1] = one[m1], 1
        m2 = two > best; best[m2], choice[m2] = two[m2], 2
        score, back[t] = best + log_probs[t, ext], choice
    state = states - 1 if score[states - 1] >= score[states - 2] else states - 2
    if not np.isfinite(score[state]): raise ValueError("audio is too short for this phoneme sequence")
    path = np.empty(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = state; state -= back[t, state]
    return path

def spans_from_states(states, count):
    spans = []
    for i in range(count):
        where = np.flatnonzero(states == 2 * i + 1)
        if not where.size: raise ValueError("forced alignment did not visit every phoneme")
        spans.append((int(where[0]), int(where[-1])))
    return spans

def token_spans(log_probs, labels, blank=0):
    count = len(labels)
    if log_probs.shape[0] < count + sum(a == b for a, b in zip(labels[:-1], labels[1:])):
        raise ValueError("audio is too short for this phoneme sequence")
    try:
        import torch
        from torchaudio.functional import forced_align
    except ImportError:
        return spans_from_states(ctc_viterbi(log_probs, np.asarray(labels), blank), count)
    path, _ = forced_align(torch.from_numpy(np.ascontiguousarray(log_probs, dtype=np.float32))[None],
                           torch.tensor([list(labels)], dtype=torch.long), blank=blank)
    spans, prev = [], blank
    for frame, lbl in enumerate(path[0].tolist()):
        if lbl != blank and (prev == blank or lbl != prev): spans.append([frame, frame])
        elif lbl != blank: spans[-1][1] = frame
        prev = lbl
    if len(spans) != count: raise ValueError("forced alignment did not visit every phoneme")
    return [(a, b) for a, b in spans]

def frame_energy_db(wave, hop, window=512):
    padded = np.pad(np.asarray(wave, dtype=np.float64), (window // 2, window // 2))
    sq = np.concatenate(([0.0], np.cumsum(padded ** 2)))
    starts = np.arange(len(wave) // hop) * hop
    return 10 * np.log10(np.maximum((sq[starts + window] - sq[starts]) / window, 1e-12))

def silence_mask(level_db, settings):
    loud, floor = np.percentile(level_db, 95), np.percentile(level_db, 2)
    thr = min(loud - settings.silence_ceiling_below_peak_db, max(loud - settings.silence_below_peak_db, floor + settings.silence_above_floor_db))
    return level_db < thr, float(thr)

def pause_carrier(symbols, group):
    for wanted in (PAUSING, PUNCTUATION, (SP,)):
        for i in group:
            if symbols[i] in wanted: return i
    return group[0]

def assemble(symbols, spans, frames, silent, hop, sample_rate, settings):
    phones = [i for i, s in enumerate(symbols) if s in PHONE_SET_V2 or s == UNK]
    count = len(phones)
    if count != len(spans) or count < 1: raise ValueError("phoneme count differs from alignment")
    emission = np.array([a for a, _ in spans], dtype=np.float64) * (ALIGNER_STRIDE / ALIGNER_RATE)
    keep = np.clip(np.round((emission + ALIGNER_CENTER / ALIGNER_RATE) * sample_rate / hop).astype(np.int64), 0, frames - 1)
    for k in range(1, count): keep[k] = max(keep[k], keep[k - 1] + 1)
    if keep[-1] > frames - 1: raise ValueError("audio is too short for this phoneme sequence")
    starts = np.minimum(np.searchsorted(np.arange(frames) * hop / sample_rate, emission + settings.onset_offset_seconds, side="left"), keep)
    starts[0] = 0
    for k in range(1, count): starts[k] = max(starts[k], keep[k - 1] + 1)
    token, bounds = np.empty(frames, dtype=np.int64), np.append(starts, frames)
    for k in range(count): token[bounds[k]:bounds[k + 1]] = phones[k]
    if (q := np.flatnonzero(silent[:keep[0]])).size: token[:q[-1] + 1] = 0
    if (q := np.flatnonzero(silent[keep[-1] + 1:]) + keep[-1] + 1).size: token[q[0]:] = len(symbols) - 1
    for k in range(count - 1):
        left, right = phones[k], phones[k + 1]
        if right > left + 1 and (q := np.flatnonzero(silent[keep[k] + 1:keep[k + 1]]) + keep[k] + 1).size >= settings.min_pause_frames:
            token[keep[k] + 1:q[0]], token[q[0]:q[-1] + 1], token[q[-1] + 1:keep[k + 1]] = left, pause_carrier(symbols, range(left + 1, right)), right
    if np.any(np.diff(token) < 0): raise ValueError("alignment is not monotonic")
    durations = np.bincount(token, minlength=len(symbols)).astype(np.int64)
    if durations.sum() != frames or np.any(durations[phones] < 1): raise ValueError("durations do not cover the acoustic frames")
    return durations

def quality(symbols, durations, spans, log_probs, labels, voiced, level_db, hop, sample_rate):
    durations = np.asarray(durations)
    ends = np.cumsum(durations); starts = ends - durations
    probs = np.array([float(np.exp(log_probs[a:b + 1, lbl]).mean()) for (a, b), lbl in zip(spans, labels)])
    pframes = np.array([d for s, d in zip(symbols, durations) if s in PHONE_SET_V2 or s == UNK])
    def voiced_share(wanted):
        tot = hits = 0
        for s, a, b in zip(symbols, starts, ends):
            if wanted(s) and b - a >= 3: tot += b - a - 2; hits += float(voiced[a + 1:b - 1].sum())
        return round(hits / tot, 4) if tot else None
    pause = np.zeros(len(voiced), dtype=bool)
    for s, a, b in zip(symbols, starts, ends):
        if s not in PHONE_SET_V2 and s != UNK: pause[a:b] = True
    return {
        "token_probability_mean": round(float(probs.mean()), 4), "weak_phone_fraction": round(float((probs < 0.1).mean()), 4),
        "max_phone_frames": int(pframes.max()), "one_frame_phone_fraction": round(float((pframes == 1).mean()), 4),
        "phones_per_second": round(len(pframes) / max(float((~pause).sum() * hop / sample_rate), 1e-6), 2), "pause_frames": int(pause.sum()),
        "leading_frames": int(durations[0]), "trailing_frames": int(durations[-1]),
        "vowel_voiced": voiced_share(VOWEL_SET_V2.__contains__), "voiceless_voiced": voiced_share(VOICELESS.__contains__),
        "pause_voiced": round(float(voiced[pause].mean()), 4) if pause.any() else None,
        "pause_level_db": round(float(level_db[pause].mean()), 1) if pause.any() else None,
        "speech_level_db": round(float(np.percentile(level_db[~pause], 95)), 1) if (~pause).any() else None,
    }

class PhoneRecognizer:
    def __init__(self, device="cuda", name=ALIGNER_MODEL, local_files_only=False):
        import json
        from pathlib import Path
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC
        self.torch, self.device = torch, torch.device(device)
        self.model = Wav2Vec2ForCTC.from_pretrained(name, local_files_only=local_files_only).to(self.device).eval()
        if self.device.type == "cuda": self.model = self.model.half()
        vp = Path(hf_hub_download(name, "vocab.json", local_files_only=local_files_only))
        self.vocabulary, self.blank, self.name, self.revision = json.loads(vp.read_text(encoding="utf-8")), int(self.model.config.pad_token_id), name, vp.parent.name
        self.resolved = {}
        self.dual_targets = {}
        for p in sorted(PHONE_SET_V2 | {UNK}):
            t = ALIGNER_LABELS[p]
            sym = t if t in self.vocabulary else next((x for x in _LABEL_FALLBACKS.get(t, ()) if x in self.vocabulary), None)
            if sym is None:
                continue
            self.resolved[p] = int(self.vocabulary[sym])
            if p in _DUAL_TARGET_SYMBOLS:
                alt_ids = [int(self.vocabulary[a]) for a in _DUAL_TARGET_SYMBOLS[p] if a in self.vocabulary]
                if len(alt_ids) >= 2:
                    self.dual_targets[self.resolved[p]] = tuple(alt_ids)

    def label(self, symbol): return self.resolved[symbol]

    def log_probs(self, wave, sample_rate):
        from scipy.signal import resample_poly
        g = math.gcd(sample_rate, ALIGNER_RATE)
        audio = resample_poly(np.asarray(wave, dtype=np.float64), ALIGNER_RATE // g, sample_rate // g)
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        with self.torch.inference_mode():
            lp = self.model(self.torch.from_numpy(audio.astype(np.float32))[None].to(self.device, self.model.dtype)).logits[0].float().log_softmax(-1).cpu().numpy()
        for primary_id, alt_ids in self.dual_targets.items():
            lp[:, primary_id] = np.maximum.reduce([lp[:, a] for a in alt_ids])
        return lp

def align_utterance(recognizer, phonemized, wave, voiced, config, settings):
    symbols, frames = phonemized.symbols, len(wave) // config.hop
    if len(wave) != frames * config.hop or len(voiced) != frames: raise ValueError("waveform length must be frames * hop")
    labels = [recognizer.label(s) for s in symbols if s in PHONE_SET_V2 or s == UNK]
    log_probs = recognizer.log_probs(wave, config.sample_rate)
    spans = token_spans(log_probs, labels, recognizer.blank)
    level = frame_energy_db(wave, config.hop, settings.energy_window)
    silent, thr = silence_mask(level, settings)
    durations = assemble(symbols, spans, frames, silent, config.hop, config.sample_rate, settings)
    qc = quality(symbols, durations, spans, log_probs, labels, np.asarray(voiced) > 0.5, level, config.hop, config.sample_rate)
    qc["silence_threshold_db"] = round(thr, 1)
    return durations.tolist(), qc
