"""Tests for modular shobdo_sense/{dataset,eval,export,train}.py split and CODEOWNERS isolation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sense_submodules_exist_and_train_is_slim():
    for fname in ("dataset.py", "eval.py", "export.py", "train.py"):
        assert (REPO_ROOT / "shobdo_sense" / fname).is_file(), f"Missing shobdo_sense/{fname}"

    t_lines = (REPO_ROOT / "shobdo_sense" / "train.py").read_text(encoding="utf-8").splitlines()
    assert len(t_lines) < 350, f"shobdo_sense/train.py still bloated ({len(t_lines)} LOC)"
    t_src = "\n".join(t_lines)
    assert "def make_onnx_decoder(" not in t_src, "Duplicate make_onnx_decoder still in train.py"

    exp_src = (REPO_ROOT / "shobdo_sense" / "export.py").read_text(encoding="utf-8")
    assert "SenseONNX" in exp_src, "export.make_onnx_decoder must delegate to shobdo.SenseONNX"


def test_streaming_jsonl_sense_dataset_shards_deterministically():
    from shobdo_sense.dataset import StreamingJsonlSenseDataset

    class _FakeSP:
        def unk_id(self): return 2
        def piece_to_id(self, s): return 2
        def encode(self, text, out_type=int): return [3 + (ord(c) % 20) for c in text[:8]]

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "train.jsonl"
        rows = [{"src": f"ami {i}", "tgt": f"আমি {i}", "mode": "<bn>"} for i in range(20)]
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        ds0 = list(StreamingJsonlSenseDataset(p, _FakeSP(), rank=0, world_size=2))
        ds1 = list(StreamingJsonlSenseDataset(p, _FakeSP(), rank=1, world_size=2))
        assert len(ds0) == 10 and len(ds1) == 10
        assert list(ds0[0]["src_ids"]) != list(ds1[0]["src_ids"])


def test_codeowners_and_telemetry_shard_dir_exist():
    assert (REPO_ROOT / "CODEOWNERS").is_file()
    assert (REPO_ROOT / "results" / "telemetry").is_dir()
    co = (REPO_ROOT / "CODEOWNERS").read_text(encoding="utf-8")
    for path_tok in ("shobdo_voice/", "shobdo_sense/", "shobdo_ear/", "shobdo_read/", "web/", "paper/"):
        assert path_tok in co, f"CODEOWNERS missing {path_tok}"
