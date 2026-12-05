"""Import SPRINGLab/IndicTTS_Bengali (CC-BY-4.0) Parquet shards into Shobdo Voice layout."""

import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import soundfile as sf

from .config import Config
from .journal import atomic_json
from .text import normalize_bangla, phonemize

SPLITS = ("train", "validation", "test")
SOURCE_URL = "https://huggingface.co/datasets/SPRINGLab/IndicTTS_Bengali"
SOURCE_LICENSE = "CC-BY-4.0"
PEAK = 0.95


def split_of(norm_text: str, validation_permille: int, test_permille: int) -> str:
    """Deterministic split keyed strictly by normalized sentence text (zero cross-voice leakage)."""
    bucket = int(hashlib.sha256(norm_text.encode("utf-8")).hexdigest()[:8], 16) % 1000
    if bucket < validation_permille:
        return "validation"
    return "test" if bucket < validation_permille + test_permille else "train"


def convert(recording: bytes, sample_rate: int) -> np.ndarray:
    from scipy.signal import resample_poly
    wave, rate = sf.read(io.BytesIO(recording), dtype="float64", always_2d=True)
    wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
    if rate != sample_rate:
        factor = math.gcd(rate, sample_rate)
        wave = resample_poly(wave, sample_rate // factor, rate // factor)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    if peak < 1e-4:
        raise ValueError("silent recording")
    return (PEAK * wave / peak).astype(np.float32)


def records(source: Path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(source).iter_batches(batch_size=32):
        yield from batch.to_pylist()


def import_rows(inputs, output: Path, config: Config, validation_permille: int, test_permille: int, min_seconds: float):
    audio_dir = output / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    entries = {split: [] for split in SPLITS}
    left_out = Counter()
    seen = set()

    for source in inputs:
        for row in records(source):
            try:
                identifier = row.get("utterance_id") or row.get("filename") or row.get("id")
                text = row.get("text")
                raw_gender = str(row.get("gender", "")).strip().lower()
                # Note: SPRINGLab/IndicTTS_Bengali marks all rows gender='male' in Parquet metadata,
                # while utterance_id encodes the true speaker ('train_bengalifemale_*' vs 'train_bengalimale_*').
                id_lower = str(identifier or "").lower()
                if "female" in id_lower:
                    voice = "female"
                elif "male" in id_lower:
                    voice = "male"
                else:
                    voice = raw_gender
                if not isinstance(identifier, str) or not identifier or "/" in identifier:
                    raise ValueError("missing id")
                if identifier in seen:
                    raise ValueError("duplicate id")
                if voice not in config.speakers:
                    raise ValueError(f"unknown voice {voice}")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("empty text")
                norm = normalize_bangla(text)
                try:
                    tokens = phonemize(norm)
                except ValueError:
                    raise ValueError("nothing to pronounce") from None
                if tokens.unknown:
                    raise ValueError("non-Bengali characters")
                if len(tokens) > config.max_tokens:
                    raise ValueError("too many tokens")
                target = audio_dir / (identifier + ".flac")
                if not target.is_file():
                    recording = row.get("audio")
                    if not isinstance(recording, dict) or recording.get("bytes") is None:
                        raise ValueError("no audio bytes")
                    wave = convert(recording["bytes"], config.sample_rate)
                    if len(wave) < min_seconds * config.sample_rate:
                        raise ValueError("too short")
                    if math.ceil(len(wave) / config.hop) > config.max_frames:
                        raise ValueError("too long")
                    tmp = audio_dir / (identifier + ".flac.tmp")
                    sf.write(tmp, wave, config.sample_rate, format="FLAC", subtype="PCM_16")
                    os.replace(tmp, target)
            except ValueError as err:
                left_out[str(err)] += 1
                continue
            seen.add(identifier)
            split = split_of(norm, validation_permille, test_permille)
            entries[split].append({
                "id": identifier,
                "split": split,
                "voice_id": voice,
                "text": text.strip(),
                "audio": f"audio/{identifier}.flac",
                "origin": "IndicTTS_Bengali",
                "source_id": identifier,
                "source_license": SOURCE_LICENSE,
                "source_url": SOURCE_URL,
            })
    return entries, left_out


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-permille", type=int, default=40)
    parser.add_argument("--test-permille", type=int, default=40)
    parser.add_argument("--min-seconds", type=float, default=0.5)
    args = parser.parse_args(arguments)
    config = Config()
    entries, left_out = import_rows(
        sorted(args.inputs), args.output, config,
        args.validation_permille, args.test_permille, args.min_seconds,
    )
    for split in SPLITS:
        tmp = args.output / (split + ".jsonl.tmp")
        tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries[split]), encoding="utf-8")
        tmp.replace(args.output / (split + ".jsonl"))
    summary = {
        "sources": [p.name for p in sorted(args.inputs)],
        "kept": {s: dict(Counter(e["voice_id"] for e in entries[s])) for s in SPLITS},
        "left_out": dict(sorted(left_out.items())),
    }
    atomic_json(args.output / "indictts.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
