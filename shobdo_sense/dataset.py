"""Datasets, streaming JSONL shards, length-bucket batch sampler, and SentencePiece training for Shobdo Sense."""

from __future__ import annotations

import json
from pathlib import Path
import random
import time

from shobdo_sense.frontend import (
    CHAR_TO_ID,
    FEATURE_DIM,
    MODE_BN,
    MODE_DIALECT,
    MODE_G2P,
    _EOS_ID,
    _SPACE_ID,
    _UNK_ID,
    encode_source,
)

try:
    import numpy as np
except ImportError:
    np = None
try:
    import sentencepiece as spm
except ImportError:
    spm = None
try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset, IterableDataset
except ImportError:
    torch = None
    F = None
    Dataset = object
    IterableDataset = object

_DIALECT_REG_SYMS = ("[Barishal]", "[Chittagong]", "[Mymensingh]", "[Noakhali]", "[Sylhet]")
_REGION_TO_IDX = {"Barishal": 0, "Chittagong": 1, "Mymensingh": 2, "Noakhali": 3, "Sylhet": 4}
_DIALECT_REG_W, _DIALECT_BN_W, _DIALECT_GLOSS_W = 5.0, 3.0, 0.15
_MODE_BN_ID, _MODE_DIALECT_ID = CHAR_TO_ID[MODE_BN], CHAR_TO_ID[MODE_DIALECT]


def extract_spm_corpus_lines(train_jsonl: Path, *, exclude_g2p_from_spm: bool = False) -> list[str]:
    """Extract target lines for SentencePiece training, optionally excluding ASCII <g2p> rows."""
    lines: list[str] = []
    with train_jsonl.open(encoding="utf-8") as f:
        for raw in f:
            if not raw.strip():
                continue
            row = json.loads(raw)
            if exclude_g2p_from_spm and row.get("mode") == MODE_G2P:
                continue
            lines.append(row["tgt"])
    return lines


def train_tokenizer(
    train_jsonl: Path,
    out_dir: Path,
    vocab_size: int = 8192,
    *,
    exclude_g2p_from_spm: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "shobdo_sense_sp.model"
    if model_path.exists():
        return model_path
    corpus_txt = out_dir / "spm_corpus.txt"
    lines = extract_spm_corpus_lines(train_jsonl, exclude_g2p_from_spm=exclude_g2p_from_spm)
    if not lines:
        raise ValueError(f"Empty SentencePiece corpus after filtering {train_jsonl}")
    corpus_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus_txt), model_prefix=str(out_dir / "shobdo_sense_sp"), vocab_size=vocab_size,
        model_type="unigram", normalization_rule_name="identity", character_coverage=0.9998,
        pad_id=0, eos_id=1, unk_id=2, bos_id=-1, input_sentence_size=220000, shuffle_input_sentence=True,
        user_defined_symbols=[*_DIALECT_REG_SYMS, "|", "<bos>", "<sp>", "<eos>", "~"],
    )
    corpus_txt.unlink(missing_ok=True)
    return model_path


def export_tokenizer_json(sp: spm.SentencePieceProcessor, out_path: Path) -> None:
    n = sp.get_piece_size()
    out_path.write_text(json.dumps({
        "vocab_size": n, "pad_id": 0, "bos_id": 0, "eos_id": 1, "unk_id": 2,
        "pieces": [sp.id_to_piece(i) for i in range(n)], "scores": [float(sp.get_score(i)) for i in range(n)],
    }, ensure_ascii=False), encoding="utf-8")


def _encode_row(
    r: dict,
    sp,
    max_src: int,
    max_tgt: int,
    reg_ids: set[int],
    pipe_id: int,
    schema: int = 1,
    dialect_weights: tuple[float, float, float] | None = None,
) -> dict:
    s_ids, s_feats = encode_source(r["src"], r["mode"], max_src, schema=schema)
    lbl = sp.encode(r["tgt"], out_type=int)[: max_tgt - 1] + [1]
    reg_id = _REGION_TO_IDX.get(str(r.get("region") or "").strip(), -1)
    if reg_id < 0 and r["mode"] == MODE_DIALECT:
        tgt_s = str(r.get("tgt") or "")
        for rname, ridx in _REGION_TO_IDX.items():
            if tgt_s.startswith(f"[{rname}]"):
                reg_id = ridx
                break
    reg_w, bn_w, gloss_w = dialect_weights if dialect_weights is not None else (_DIALECT_REG_W, _DIALECT_BN_W, _DIALECT_GLOSS_W)
    if r["mode"] == MODE_DIALECT:
        w = [float(bn_w)] * len(lbl)
        if pipe_id >= 0 and pipe_id in lbl:
            for k in range(lbl.index(pipe_id), len(lbl) - 1):
                w[k] = float(gloss_w)
        w[-1] = 1.0
        for i, tid in enumerate(lbl[:3]):
            if tid in reg_ids:
                w[i] = float(reg_w)
                break
    else:
        w = [1.0] * len(lbl)
    if np is not None:
        return {
            "src_ids": np.asarray(s_ids, dtype=np.int16),
            "src_feats": np.asarray(s_feats, dtype=np.uint8),
            "labels": np.asarray(lbl, dtype=np.int16),
            "tok_w": np.asarray(w, dtype=np.float32),
            "region_id": reg_id,
        }
    return {"src_ids": s_ids, "src_feats": s_feats, "labels": lbl, "tok_w": w, "region_id": reg_id}


class SenseDataset(Dataset):
    """RAM pre-encoded dataset for fast GPU training on <=500k rows."""

    def __init__(
        self,
        jsonl_path: Path,
        sp: spm.SentencePieceProcessor,
        max_src: int = 256,
        max_tgt: int = 256,
        schema: int = 1,
        dialect_weights: tuple[float, float, float] | None = None,
    ):
        self.rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.max_src, self.max_tgt, self.schema, t0 = max_src, max_tgt, schema, time.time()
        self.dialect_weights = dialect_weights
        unk_id = sp.unk_id()
        reg_ids = {sp.piece_to_id(s) for s in _DIALECT_REG_SYMS} - {unk_id}
        pipe_id = sp.piece_to_id("|")
        if pipe_id == unk_id:
            pipe_id = -1
        self.src_ids, self.src_feats, self.labels, self.tok_w, self.region_ids = [], [], [], [], []
        for r in self.rows:
            item = _encode_row(r, sp, max_src, max_tgt, reg_ids, pipe_id, schema=schema, dialect_weights=dialect_weights)
            self.src_ids.append(item["src_ids"])
            self.src_feats.append(item["src_feats"])
            self.labels.append(item["labels"])
            self.tok_w.append(item["tok_w"])
            self.region_ids.append(item["region_id"])
        print(f"Pre-encoded {len(self.rows):,} rows from {jsonl_path.name} in {time.time() - t0:.1f}s", flush=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return {
            "src_ids": self.src_ids[idx], "src_feats": self.src_feats[idx],
            "labels": self.labels[idx], "tok_w": self.tok_w[idx], "region_id": self.region_ids[idx],
        }


class StreamingJsonlSenseDataset(IterableDataset):
    """Zero-RAM-preload streaming JSONL/Parquet shard dataset for 4M+ scale and DDP sharding."""

    def __init__(self, shard_paths: Path | list[Path], sp, max_src: int = 256, max_tgt: int = 256,
                 rank: int = 0, world_size: int = 1, schema: int = 1,
                 dialect_weights: tuple[float, float, float] | None = None):
        self.paths = [shard_paths] if isinstance(shard_paths, (str, Path)) else list(shard_paths)
        self.sp, self.max_src, self.max_tgt, self.schema = sp, max_src, max_tgt, schema
        self.dialect_weights = dialect_weights
        self.rank, self.world_size = int(rank), max(1, int(world_size))
        unk_id = sp.unk_id()
        self._reg_ids = {sp.piece_to_id(s) for s in _DIALECT_REG_SYMS} - {unk_id}
        pid = sp.piece_to_id("|")
        self._pipe_id = -1 if pid == unk_id else pid

    def _iter_rows(self, path: Path):
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq  # optional heavy dependency
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1024, columns=["src", "tgt", "mode"]):
                cols = batch.to_pydict()
                for s, t, m in zip(cols["src"], cols["tgt"], cols["mode"]):
                    yield {"src": s, "tgt": t, "mode": m}
        else:
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)

    def __iter__(self):
        idx = 0
        for path in self.paths:
            for row in self._iter_rows(Path(path)):
                if idx % self.world_size == self.rank:
                    yield _encode_row(row, self.sp, self.max_src, self.max_tgt, self._reg_ids, self._pipe_id, schema=self.schema, dialect_weights=self.dialect_weights)
                idx += 1


StreamingParquetSenseDataset = StreamingJsonlSenseDataset


def collate_sense(batch: list[dict]) -> dict:
    bsz = len(batch)
    max_s = ((max(len(x["src_ids"]) for x in batch) + 7) // 8) * 8
    max_t = ((max(len(x["labels"]) for x in batch) + 7) // 8) * 8
    src_ids = torch.zeros((bsz, max_s), dtype=torch.long)
    dec_in = torch.zeros((bsz, max_t), dtype=torch.long)
    src_feats = torch.zeros((bsz, max_s, FEATURE_DIM))
    src_mask = torch.zeros((bsz, max_s))
    labels = torch.full((bsz, max_t), -100, dtype=torch.long)
    tok_w = torch.zeros((bsz, max_t), dtype=torch.float32)
    for i, x in enumerate(batch):
        si, sf, lb = x["src_ids"], x["src_feats"], x["labels"]
        ls, lt = len(si), len(lb)
        src_ids[i, :ls] = torch.as_tensor(si, dtype=torch.long)
        src_feats[i, :ls] = torch.as_tensor(sf, dtype=torch.float32)
        src_mask[i, :ls] = 1.0
        if lt > 1:
            dec_in[i, 1:lt] = torch.as_tensor(lb[:-1], dtype=torch.long)
        labels[i, :lt] = torch.as_tensor(lb, dtype=torch.long)
        tok_w[i, :lt] = torch.as_tensor(x["tok_w"], dtype=torch.float32)
    region_id = torch.tensor([int(x.get("region_id", -1)) for x in batch], dtype=torch.long)
    return {"src_ids": src_ids, "src_feats": src_feats, "src_mask": src_mask, "dec_in": dec_in, "labels": labels, "tok_w": tok_w, "region_id": region_id}


class LengthBucketBatchSampler:
    """Group similar-length examples into batches to eliminate pad waste on variable-length corpora."""

    def __init__(self, rows: list[dict], batch_size: int, seed: int = 20261205, shuffle: bool = True):
        self.lengths = [len(r["src"]) + len(r["tgt"]) for r in rows]
        self.batch_size, self.seed, self.shuffle, self.epoch = batch_size, seed, shuffle, 0

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.randint(0, 12))
        batches = [order[i : i + self.batch_size] for i in range(0, len(order) - self.batch_size + 1, self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches


def apply_src_char_drop(src_ids, src_feats, src_mask, drop_prob: float):
    """Mask interior non-space chars to <unk> with zeroed articulatory feats on <dialect>/<bn> rows."""
    if drop_prob <= 0.0 or src_ids.shape[1] <= 2:
        return src_ids, src_feats
    mode_ok = (src_ids[:, 0] == _MODE_BN_ID) | (src_ids[:, 0] == _MODE_DIALECT_ID)
    if not bool(mode_ok.any()):
        return src_ids, src_feats
    pos_ok = (src_mask > 0.5) & (src_ids != _EOS_ID) & (src_ids != _SPACE_ID) & (src_ids != 0)
    pos_ok[:, 0] = False
    drop_m = mode_ok[:, None] & pos_ok & (torch.rand(src_ids.shape, device=src_ids.device) < drop_prob)
    if not bool(drop_m.any()):
        return src_ids, src_feats
    return src_ids.masked_fill(drop_m, _UNK_ID), src_feats.masked_fill(drop_m[..., None], 0.0)


def eval_vashantor_val(model, loader, device, amp_dtype=None) -> tuple[float, float | None]:
    """Compute held-out Vashantor validation NLL and Loop-2 region accuracy."""
    model.eval()
    tot_loss, tot_tok, reg_hit, reg_tot = 0.0, 0, 0, 0
    use_amp = device.type == "cuda" and amp_dtype is not None
    with torch.no_grad():
        for b in loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, reg_lg, _ = model(
                    b["src_ids"].to(device), b["src_feats"].to(device),
                    b["src_mask"].to(device), b["dec_in"].to(device), return_aux=True,
                )
                labels = b["labels"].to(device)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100, reduction="sum")
            tot_loss += float(loss.item())
            tot_tok += int((labels != -100).sum().item())
            if reg_lg is not None:
                reg_y = b["region_id"].to(device)
                rm = reg_y >= 0
                if bool(rm.any()):
                    reg_hit += int((reg_lg[rm].argmax(dim=-1) == reg_y[rm]).sum().item())
                    reg_tot += int(rm.sum().item())
    model.train()
    return tot_loss / max(tot_tok, 1), ((100.0 * reg_hit / reg_tot) if reg_tot > 0 else None)


class RollingTailBuffer:
    """Disk-backed rolling SWA tail checkpoint buffer retaining the last `max_keep` checkpoints."""

    def __init__(self, swa_dir: Path, max_keep: int = 5, total_steps: int = 20000):
        self.swa_dir = Path(swa_dir)
        self.max_keep = max(1, int(max_keep))
        self.every = max(500, int(total_steps) // 20)
        self.paths: list[Path] = []
        if self.swa_dir.is_dir():
            existing = sorted(self.swa_dir.glob("tail_*.pt"), key=self._step_key)
            self.paths = existing[-self.max_keep :]
            for stale in existing[: max(0, len(existing) - self.max_keep)]:
                stale.unlink(missing_ok=True)

    @staticmethod
    def _step_key(p: Path) -> tuple[int, str]:
        digits = "".join(ch for ch in p.stem if ch.isdigit())
        return (int(digits) if digits else -1, p.name)

    def should_save(self, step: int, total_steps: int, *, force: bool = False) -> bool:
        if step <= 0:
            return False
        tp = self.swa_dir / f"tail_{step:06d}.pt"
        if self.paths and self.paths[-1] == tp and tp.is_file():
            return False
        return bool(force or (step % self.every == 0) or (step >= total_steps))

    def record(self, step: int, save_fn) -> Path:
        self.swa_dir.mkdir(parents=True, exist_ok=True)
        tp = self.swa_dir / f"tail_{step:06d}.pt"
        save_fn(tp)
        if tp not in self.paths:
            self.paths.append(tp)
        self.paths.sort(key=self._step_key)
        while len(self.paths) > self.max_keep:
            self.paths.pop(0).unlink(missing_ok=True)
        return tp

    @staticmethod
    def swa_weights(n: int) -> tuple[float, ...]:
        if n <= 0:
            return ()
        if n == 3:
            return (0.25, 0.35, 0.40)
        if n == 4:
            return (0.15, 0.20, 0.30, 0.35)
        if n == 5:
            return (0.12, 0.16, 0.20, 0.24, 0.28)
        raw = [float(i + 1) for i in range(n)]
        tot = sum(raw)
        return tuple(w / tot for w in raw)
