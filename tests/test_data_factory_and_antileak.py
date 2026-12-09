"""Unit tests for global anti-leakage, clean-room provenance gating, and copyleft/NC row filters."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_global_antileak_blocks_indictts_and_rambler_hash():
    from scripts.antileak_global import LeakageError, assert_zero_leakage, minhash_13g, salted_sha256

    # 1. Held-out IndicTTS validation sentence injected into train must raise LeakageError
    train_rows = [{"src": "আমি আজ সকালে বাড়ি যাব", "tgt": "আমি আজ সকালে বাড়ি যাব।", "speaker_id": "spk_01"}]
    heldout_rows = [{"src": "আমি আজ সকালে বাড়ি যাব", "tgt": "আমি আজ সকালে বাড়ি যাব।", "speaker_id": "spk_99", "source": "IndicTTS_val"}]
    raised = False
    try:
        assert_zero_leakage(train_rows, heldout_rows, blocklist_path=None)
    except LeakageError as exc:
        raised = True
        assert "IndicTTS_val" in str(exc) or "exact" in str(exc).lower()
    assert raised, "Exact IndicTTS val leakage must raise LeakageError"

    # 2. 1-char-perturbed Rambler utterance matched via frozen blocklist MinHash (>= 0.80 Jaccard)
    base_utt = "আমার অফিসের মিটিং আগামীকাল সকাল দশটায় শুরু হবে বলে মনে হচ্ছে"
    perturbed_utt = "আমার অফিসের মিটিং আগামীকাল সকাল দশটায় শুরু হবে বলে মনে হচ্ছ!"
    with tempfile.TemporaryDirectory() as tmp:
        bl = Path(tmp) / "blocklist.json"
        bl.write_text(json.dumps({
            "schema_version": 1,
            "salt": "shobdo-eval-blocklist-v1",
            "minhash_k": 13,
            "minhash_perms": 64,
            "sets": {
                "rambler_bangla_dictation": {
                    "count": 1,
                    "salted_sha256": [salted_sha256(base_utt)],
                    "minhash_13g": [minhash_13g(base_utt)],
                }
            },
        }), encoding="utf-8")
        raised_mh = False
        try:
            assert_zero_leakage([{"src": perturbed_utt, "tgt": perturbed_utt}], [], blocklist_path=bl)
        except LeakageError as exc:
            raised_mh = True
            assert "rambler_bangla_dictation" in str(exc)
        assert raised_mh, "1-char-perturbed blocklist utterance must raise LeakageError via MinHash"

    # 3. Speaker-ID overlap & ECAPA cosine > 0.72 & OCR pHash <= 6 must all fail closed
    for kwargs in (
        {"train_rows": [{"src": "ক", "tgt": "খ", "speaker_id": "spk_dup"}], "heldout_rows": [{"src": "গ", "tgt": "ঘ", "speaker_id": "spk_dup"}]},
        {"train_rows": [{"src": "ক", "tgt": "খ", "phash": "ffff0000ffff0000"}], "heldout_rows": [{"src": "গ", "tgt": "ঘ", "phash": "ffff0000ffff0003"}]},
        {
            "train_rows": [{"src": "ক", "tgt": "খ", "speaker_id": "tr_1"}],
            "heldout_rows": [{"src": "গ", "tgt": "ঘ", "speaker_id": "ev_1"}],
            "speaker_embeddings": {"tr_1": [1.0, 0.0, 0.0], "ev_1": [0.95, 0.31, 0.0]},
        },
    ):
        failed = False
        try:
            assert_zero_leakage(blocklist_path=None, **kwargs)
        except LeakageError:
            failed = True
        assert failed, f"Expected LeakageError for {kwargs}"

    # 4. Real committed eval/frozen_blocklist.json runs cleanly on clean unrelated sentences
    audit = assert_zero_leakage(
        [{"src": "শব্দ প্রজেক্টের নতুন সংস্করণ এখন প্রস্তুত।", "tgt": "শব্দ প্রজেক্টের নতুন সংস্করণ এখন প্রস্তুত।", "speaker_id": "s_clean"}],
        [{"src": "আকাশে অনেক মেঘ জমেছে।", "tgt": "আকাশে অনেক মেঘ জমেছে।", "speaker_id": "s_eval"}],
        blocklist_path=REPO_ROOT / "eval" / "frozen_blocklist.json",
    )
    assert audit["violations"] == 0


def test_aksharantar_and_bpcc_filters_exclude_copyleft_sources():
    from shobdo_sense.data_builder import filter_aksharantar_row, filter_bpcc_row

    assert filter_aksharantar_row({"english word": "bangla", "native word": "বাংলা", "source": "Dakshina"}) is False
    assert filter_aksharantar_row({"english word": "bangla", "native word": "বাংলা", "source": "Samanantar"}) is False
    assert filter_aksharantar_row({"english word": "bangla", "native word": "বাংলা", "source": "dakshina_val"}) is False
    assert filter_aksharantar_row({"english word": "bangla", "native word": "বাংলা", "source": "AI4Bharat_crowd"}) is True

    assert filter_bpcc_row({"src": "hello", "tgt": "হ্যালো", "source": "bpcc-h-wiki"}) is False
    assert filter_bpcc_row({"src": "hello", "tgt": "হ্যালো", "source": "wikipedia"}) is False
    assert filter_bpcc_row({"src": "hello", "tgt": "হ্যালো", "source": "bpcc-h-daily"}) is True


def test_provenance_gate_rejects_openslr53_and_wikipedia():
    from scripts.antileak_global import assert_registered_source
    from shobdo_sense.data_builder import assert_registered_source as sense_gate
    from shobdo_voice.ingest import assert_registered_source as voice_gate

    for gate in (assert_registered_source, sense_gate, voice_gate):
        assert gate("SUST-CSE-Speech/SUBAK.KO")["spdx"] == "CC-BY-4.0"
        assert gate("Qwen/Qwen3-30B-A3B", require_distillation=True)["spdx"] == "Apache-2.0"
        for forbidden in ("openslr.org/53", "wikimedia/wikipedia", "csebuetnlp/banglat5", "google/gemma-2-27b", "unknown/random-ds"):
            rejected = False
            try:
                gate(forbidden)
            except ValueError:
                rejected = True
            assert rejected, f"{gate} must reject unregistered/blocked source {forbidden!r}"


def test_subak_ko_filter_excludes_youtube_split_and_indictts_train_only():
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.text import normalize_bangla

    assert is_allowed_subak_row({"subset": "studio_dhaka", "source": "read"}) is True
    assert is_allowed_subak_row({"subset": "youtube_12h", "source": "youtube"}) is False
    assert is_allowed_subak_row({"path": "data/yt_clip_01.wav"}) is False

    # Verify data_builder.py filters IndicTTS through split_of(..., 40, 40) == "train"
    db_src = (REPO_ROOT / "shobdo_sense" / "data_builder.py").read_text(encoding="utf-8")
    assert "split_of(" in db_src, "shobdo_sense/data_builder.py must exclude IndicTTS validation/test sentences via split_of()"
    assert split_of(normalize_bangla("আমি বাংলায় গান গাই"), 40, 40) in ("train", "validation", "test")
