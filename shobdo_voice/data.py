# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0). Training dataset and bucketed batching.
import hashlib, json
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence

from .journal import read_jsonl
from .sampler import SpeakerBalancedBucketSampler
from .text import PHONE_IDS, PHONE_IDS_V2, SYMBOL_TO_ID, SYMBOL_TO_ID_V2, VOWELS, VOWELS_V2, frontend_fingerprint

VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)
VOWEL_IDS_V2 = frozenset(SYMBOL_TO_ID_V2[v] for v in VOWELS_V2)

def continuous_pitch(pitch, voiced, default=0.0, window=5, tolerance=0.45):
    """Reject octave-jump outliers and linearly interpolate unvoiced/untrusted frames -> (curve, trusted)."""
    voiced = voiced > 0.5
    trusted = voiced.clone()
    if int(voiced.sum()) >= 3:
        vals = pitch[voiced]
        med = torch.nn.functional.pad(vals[None, None], (window // 2, window // 2), mode="replicate")[0, 0].unfold(0, window, 1).median(dim=1).values
        trusted[voiced.nonzero().squeeze(1)[(vals - med).abs() > tolerance]] = False
    idx = trusted.nonzero().squeeze(1)
    if idx.numel() == 0: return torch.full_like(pitch, default), trusted.float()
    pos = torch.arange(pitch.numel())
    right = torch.searchsorted(idx, pos).clamp(max=idx.numel() - 1)
    left = (torch.searchsorted(idx, pos, right=True) - 1).clamp(min=0)
    a, b = idx[left], idx[right]
    w = ((pos - a).float() / (b - a).clamp(min=1).float()).clamp(0, 1)
    return pitch[a] * (1 - w) + pitch[b] * w, trusted.float()

class AnnotatedDataset:
    def __init__(self, manifest, config, acoustic_root=None, cache=True, voiced_vowels=False):
        self.manifest = Path(manifest)
        meta_path = self.manifest.parent / "annotations.json"
        if not meta_path.exists(): raise ValueError("not an annotation manifest: run shobdo_voice.annotate")
        meta = json.loads(meta_path.read_text())
        if not meta.get("complete"): raise ValueError("annotation run is incomplete; finish it with --resume before training")
        self.annotation, self.root = meta["fingerprint"], Path(acoustic_root or meta["acoustic_root"])
        self._root_resolved = self.root.resolve()
        self.fingerprint = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        self.rows, self.config = read_jsonl(self.manifest), config
        if not self.rows: raise ValueError("empty dataset")
        frontend, seen = frontend_fingerprint(config.schema_version), set()
        phone_ids = PHONE_IDS_V2 if config.schema_version == 2 else PHONE_IDS
        self._vowel_ids = VOWEL_IDS_V2 if config.schema_version == 2 else VOWEL_IDS
        for r in self.rows:
            toks, durs, rid = r["tokens"], r.get("durations"), r["id"]
            for bad, msg in (
                (durs is None or r.get("frontend") != frontend, "tokens were produced by a different front end; re-run annotation"),
                (r.get("acoustic") != config.acoustic_fingerprint, "acoustic feature settings differ from this configuration"),
                (r.get("annotation") != self.annotation, "manifest rows come from a different annotation run"),
                (len(toks) != len(durs) or len(toks) != len(r["weight"]), f"token/duration length mismatch: {rid}"),
                (sum(durs) != r["frames"] or min(durs) < 0, f"durations do not cover the frames exactly: {rid}"),
                (any(d < 1 for t, d in zip(toks, durs) if t in phone_ids), f"phoneme without frames: {rid}"),
                (not 0 < len(toks) <= config.max_tokens or not 0 < r["frames"] <= config.max_frames, f"utterance exceeds model limits: {rid}"),
                (max(toks) >= config.vocab_size or min(toks) < 1 or r["speaker"] not in config.speakers, f"invalid token or speaker: {rid}"),
                (rid in seen, "duplicate IDs in manifest"),
            ):
                if bad: raise ValueError(msg)
            seen.add(rid)
        self.lengths, self._cache, self.voiced_vowels = [r["frames"] for r in self.rows], ({} if cache else None), voiced_vowels

    def __len__(self): return len(self.rows)

    def preload(self, indices=None, workers=8):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(self.__getitem__, range(len(self)) if indices is None else indices))

    def __getitem__(self, index):
        if self._cache is not None and index in self._cache: return self._cache[index]
        row, c = self.rows[index], self.config
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self._root_resolved): raise ValueError("feature file escapes the acoustic root")
        stored, t = torch.load(path, map_location="cpu", weights_only=True), row["frames"]
        if stored["mel"].shape != (t, c.n_mels) or stored["prosody"].shape != (t, 3) or stored["wave"].shape != (t * c.hop,):
            raise ValueError(f"feature dimensions differ from the manifest: {path.name}")
        if any(not torch.isfinite(stored[k]).all() for k in ("mel", "prosody", "wave")): raise ValueError("non-finite features")
        pitch, trusted = continuous_pitch(stored["prosody"][:, 0], stored["prosody"][:, 1])
        voiced = stored["prosody"][:, 1]
        if self.voiced_vowels:
            vowel = torch.repeat_interleave(torch.tensor([tok in self._vowel_ids for tok in row["tokens"]]), torch.tensor(row["durations"]))
            voiced = torch.maximum(voiced, vowel.to(voiced.dtype))
        item = {
            "tokens": torch.tensor(row["tokens"], dtype=torch.long), "weight": torch.tensor(row["weight"], dtype=torch.long),
            "durations": torch.tensor(row["durations"], dtype=torch.long), "speaker": c.speakers.index(row["speaker"]),
            "wave": stored["wave"], "mel": stored["mel"], "pitch_trusted": trusted,
            "prosody": torch.stack((pitch, voiced, (stored["prosody"][:, 2] - c.energy_mean) / c.energy_scale), dim=-1),
        }
        if self._cache is not None: self._cache[index] = item
        return item

def collate(items, device="cpu"):
    batch = {k: pad_sequence([x[k] for x in items], batch_first=True).to(device)
             for k in ("tokens", "weight", "durations", "mel", "prosody", "pitch_trusted", "wave")}
    batch["token_lengths"] = torch.tensor([x["tokens"].numel() for x in items], device=device)
    batch["frame_lengths"] = torch.tensor([x["mel"].shape[0] for x in items], device=device)
    batch["speakers"] = torch.tensor([x["speaker"] for x in items], device=device)
    return batch

class BucketSampler:
    def __init__(self, lengths, frame_budget, max_batch, seed, pool=256):
        self.lengths, self.frame_budget, self.max_batch, self.pool = lengths, frame_budget, max_batch, pool
        self.generator, self.pending = torch.Generator().manual_seed(seed), []

    def next(self):
        if not self.pending:
            idxs = sorted(torch.randint(len(self.lengths), (self.pool,), generator=self.generator).tolist(), key=self.lengths.__getitem__)
            batches, cur = [], []
            for idx in idxs:
                if cur and (len(cur) == self.max_batch or (len(cur) + 1) * self.lengths[idx] > self.frame_budget):
                    batches.append(cur); cur = []
                cur.append(idx)
            batches.append(cur)
            self.pending = [batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist()]
        return self.pending.pop()

    def state(self): return {"generator": self.generator.get_state(), "pending": [list(b) for b in self.pending]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.pending = [list(b) for b in state["pending"]]
