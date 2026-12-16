"""Unit tests for global anti-leakage, clean-room provenance gating, and copyleft/NC row filters."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

from tests._helpers import REPO_ROOT


def test_global_antileak_blocks_indictts_and_rambler_hash():
    from scripts.antileak_global import LeakageError, assert_zero_leakage, minhash_13g, salted_sha256
    try:
        assert_zero_leakage([{"src": "আমি আজ সকালে বাড়ি যাব", "tgt": "আমি আজ সকালে বাড়ি যাব।", "speaker_id": "spk_01"}],
                            [{"src": "আমি আজ সকালে বাড়ি যাব", "tgt": "আমি আজ সকালে বাড়ি যাব।", "speaker_id": "spk_99", "source": "IndicTTS_val"}], blocklist_path=None)
        assert False
    except LeakageError as exc:
        assert "IndicTTS_val" in str(exc) or "exact" in str(exc).lower()
    base_utt = "আমার অফিসের মিটিং আগামীকাল সকাল দশটায় শুরু হবে বলে মনে হচ্ছে"
    pert_utt = "আমার অফিসের মিটিং আগামীকাল সকাল দশটায় শুরু হবে বলে মনে হচ্ছ!"
    with tempfile.TemporaryDirectory() as tmp:
        bl = Path(tmp) / "blocklist.json"
        bl.write_text(json.dumps({"schema_version": 1, "salt": "shobdo-eval-blocklist-v1", "minhash_k": 13, "minhash_perms": 64,
                                  "sets": {"rambler_bangla_dictation": {"count": 1, "salted_sha256": [salted_sha256(base_utt)], "minhash_13g": [minhash_13g(base_utt)]}}}), encoding="utf-8")
        try:
            assert_zero_leakage([{"src": pert_utt, "tgt": pert_utt}], [], blocklist_path=bl)
            assert False
        except LeakageError as exc:
            assert "rambler_bangla_dictation" in str(exc)
    for kw in ({"train_rows": [{"src": "ক", "tgt": "খ", "speaker_id": "spk_dup"}], "heldout_rows": [{"src": "গ", "tgt": "ঘ", "speaker_id": "spk_dup"}]},
               {"train_rows": [{"src": "ক", "tgt": "খ", "phash": "ffff0000ffff0000"}], "heldout_rows": [{"src": "গ", "tgt": "ঘ", "phash": "ffff0000ffff0003"}]},
               {"train_rows": [{"src": "ক", "tgt": "খ", "speaker_id": "tr_1"}], "heldout_rows": [{"src": "গ", "tgt": "ঘ", "speaker_id": "ev_1"}],
                "speaker_embeddings": {"tr_1": [1.0, 0.0, 0.0], "ev_1": [0.95, 0.31, 0.0]}}):
        try:
            assert_zero_leakage(blocklist_path=None, **kw)
            assert False
        except LeakageError:
            pass
    audit = assert_zero_leakage([{"src": "শব্দ প্রজেক্টের নতুন সংস্করণ এখন প্রস্তুত।", "tgt": "শব্দ প্রজেক্টের নতুন সংস্করণ এখন প্রস্তুত।", "speaker_id": "s_clean"}],
                                [{"src": "আকাশে অনেক মেঘ জমেছে।", "tgt": "আকাশে অনেক মেঘ জমেছে।", "speaker_id": "s_eval"}],
                                blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json")
    assert audit["violations"] == 0


def test_aksharantar_and_bpcc_filters_exclude_copyleft_sources():
    from shobdo_sense.data_builder import filter_aksharantar_row, filter_bpcc_row
    for src, exp in (("Dakshina", False), ("Samanantar", False), ("dakshina_val", False), ("AI4Bharat_crowd", True)):
        assert filter_aksharantar_row({"english word": "bangla", "native word": "বাংলা", "source": src}) is exp
    for src, exp in (("bpcc-h-wiki", False), ("wikipedia", False), ("bpcc-h-daily", True)):
        assert filter_bpcc_row({"src": "hello", "tgt": "হ্যালো", "source": src}) is exp


def test_provenance_gate_rejects_openslr53_and_wikipedia():
    from scripts.antileak_global import assert_registered_source
    from shobdo_sense.data_builder import assert_registered_source as sense_gate
    from shobdo_voice.ingest import assert_registered_source as voice_gate
    for gate in (assert_registered_source, sense_gate, voice_gate):
        assert gate("SUST-CSE-Speech/SUBAK.KO")["spdx"] == "CC-BY-4.0" and gate("Qwen/Qwen3-30B-A3B", require_distillation=True)["spdx"] == "Apache-2.0"
        for forbidden in ("openslr.org/53", "wikimedia/wikipedia", "csebuetnlp/banglat5", "google/gemma-2-27b", "unknown/random-ds"):
            try:
                gate(forbidden)
                assert False
            except ValueError:
                pass


def test_subak_ko_filter_excludes_youtube_split_and_indictts_train_only():
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla
    assert is_allowed_subak_row({"subset": "studio_dhaka", "source": "read"}) is True
    assert is_allowed_subak_row({"subset": "youtube_12h", "source": "youtube"}) is False and is_allowed_subak_row({"path": "data/yt_clip_01.wav"}) is False
    assert "split_of(" in (REPO_ROOT / "shobdo_sense" / "data_builder.py").read_text(encoding="utf-8")
    assert split_of(normalize_bangla("আমি বাংলায় গান গাই"), 40, 40) in ("train", "validation", "test")
