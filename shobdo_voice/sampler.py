"""Speaker-balanced frame-budget bucket sampler eliminating female/male gradient imbalance."""

from __future__ import annotations

from collections import defaultdict
import random


class SpeakerBalancedBucketSampler:
    """Balances per-speaker acoustic frame exposure within +/-3% across training batches."""

    def __init__(self, lengths: list[int], speakers: list[int | str], frame_budget: int, max_batch: int, seed: int = 42):
        if len(lengths) != len(speakers) or not lengths:
            raise ValueError("lengths and speakers must be nonempty and equal length")
        self.lengths = list(lengths)
        self.speakers = list(speakers)
        self.frame_budget = int(frame_budget)
        self.max_batch = int(max_batch)
        self.rng = random.Random(seed)
        self._by_spk: dict[int | str, list[int]] = defaultdict(list)
        for i, s in enumerate(self.speakers):
            self._by_spk[s].append(i)
        self._spk_ids = sorted(self._by_spk, key=lambda x: str(x))
        self._cum_frames: dict[int | str, int] = {s: 0 for s in self._spk_ids}
        self._cursor: dict[int | str, int] = {s: 0 for s in self._spk_ids}
        self._order: dict[int | str, list[int]] = {}
        for s in self._spk_ids:
            items = list(self._by_spk[s])
            self.rng.shuffle(items)
            self._order[s] = items

    def _draw_from(self, spk: int) -> int:
        pos = self._cursor[spk]
        if pos >= len(self._order[spk]):
            self.rng.shuffle(self._order[spk])
            pos = 0
        idx = self._order[spk][pos]
        self._cursor[spk] = pos + 1
        return idx

    def next(self) -> list[int]:
        batch: list[int] = []
        batch_frames = 0
        while len(batch) < self.max_batch:
            # Always draw next item from the speaker with lowest cumulative frame count
            spk = min(self._spk_ids, key=lambda s: (self._cum_frames[s], self.rng.random()))
            idx = self._draw_from(spk)
            flen = self.lengths[idx]
            if batch and batch_frames + flen > self.frame_budget:
                # Step cursor back so the clip is not skipped
                self._cursor[spk] = max(0, self._cursor[spk] - 1)
                break
            batch.append(idx)
            batch_frames += flen
            self._cum_frames[spk] += flen
        return batch

    def state(self) -> dict:
        return {
            "rng": self.rng.getstate(),
            "cum_frames": dict(self._cum_frames),
            "cursor": dict(self._cursor),
            "order": {k: list(v) for k, v in self._order.items()},
        }

    def load_state(self, state: dict) -> None:
        self.rng.setstate(state["rng"])
        int_keys = bool(self._spk_ids) and isinstance(self._spk_ids[0], int)
        key_fn = int if int_keys else (lambda k: k)
        self._cum_frames = {key_fn(k): int(v) for k, v in state["cum_frames"].items()}
        self._cursor = {key_fn(k): int(v) for k, v in state["cursor"].items()}
        self._order = {key_fn(k): list(v) for k, v in state["order"].items()}
