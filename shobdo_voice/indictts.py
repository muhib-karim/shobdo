"""Import SPRINGLab/IndicTTS_Bengali (CC-BY-4.0) Parquet shards into Shobdo Voice layout."""
import argparse, hashlib, io, json, math, os
from collections import Counter
from pathlib import Path

from .config import Config
from .journal import add_args, atomic_json, atomic_jsonl, iter_records
from .text import normalize_bangla, phonemize

SPLITS, SOURCE_LICENSE, PEAK = ("train", "validation", "test"), "CC-BY-4.0", 0.95
SOURCE_URL = "https://huggingface.co/datasets/SPRINGLab/IndicTTS_Bengali"
records = iter_records

def assert_no_split_overlap(entries: dict[str, list[dict]]) -> None:
    """Fail loudly if any normalized transcript appears in more than one split."""
    sets = {s: {normalize_bangla(e["text"]) for e in entries.get(s, [])} for s in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            if overlap := (sets[a] & sets[b]):
                raise ValueError(f"IndicTTS split overlap between {a} and {b}: {len(overlap)} shared transcripts (sample={next(iter(overlap))!r})")

def split_of(norm_text: str, validation_permille: int, test_permille: int) -> str:
    b = int(hashlib.sha256(norm_text.encode("utf-8")).hexdigest()[:8], 16) % 1000
    return "validation" if b < validation_permille else ("test" if b < validation_permille + test_permille else "train")

def convert(recording: bytes, sample_rate: int):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    wave, rate = sf.read(io.BytesIO(recording), dtype="float64", always_2d=True)
    wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
    if rate != sample_rate: g = math.gcd(rate, sample_rate); wave = resample_poly(wave, sample_rate // g, rate // g)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    if peak < 1e-4: raise ValueError("silent recording")
    return (PEAK * wave / peak).astype(np.float32)

def import_rows(inputs, output: Path, config: Config, validation_permille: int, test_permille: int, min_seconds: float):
    audio_dir = output / "audio"; audio_dir.mkdir(parents=True, exist_ok=True)
    entries, left_out, seen = {s: [] for s in SPLITS}, Counter(), set()
    for source in inputs:
        for row in records(source):
            try:
                ident, text = row.get("utterance_id") or row.get("filename") or row.get("id"), row.get("text")
                idl = str(ident or "").lower()
                voice = "female" if "female" in idl else ("male" if "male" in idl else str(row.get("gender", "")).strip().lower())
                for bad, msg in ((not isinstance(ident, str) or not ident or "/" in ident, "missing id"), (ident in seen, "duplicate id"),
                                 (voice not in config.speakers, f"unknown voice {voice}"), (not isinstance(text, str) or not text.strip(), "empty text")):
                    if bad: raise ValueError(msg)
                norm = normalize_bangla(text)
                try: tokens = phonemize(norm)
                except ValueError: raise ValueError("nothing to pronounce") from None
                if tokens.unknown: raise ValueError("non-Bengali characters")
                if len(tokens) > config.max_tokens: raise ValueError("too many tokens")
                target = audio_dir / f"{ident}.flac"
                if not target.is_file():
                    rec = row.get("audio")
                    if not isinstance(rec, dict) or rec.get("bytes") is None: raise ValueError("no audio bytes")
                    wave = convert(rec["bytes"], config.sample_rate)
                    if len(wave) < min_seconds * config.sample_rate: raise ValueError("too short")
                    if math.ceil(len(wave) / config.hop) > config.max_frames: raise ValueError("too long")
                    tmp = audio_dir / f"{ident}.flac.tmp"
                    import soundfile as sf
                    sf.write(tmp, wave, config.sample_rate, format="FLAC", subtype="PCM_16"); os.replace(tmp, target)
            except ValueError as err:
                left_out[str(err)] += 1; continue
            seen.add(ident); split = split_of(norm, validation_permille, test_permille)
            entries[split].append({"id": ident, "split": split, "voice_id": voice, "text": text.strip(), "audio": f"audio/{ident}.flac",
                                   "origin": "IndicTTS_Bengali", "source_id": ident, "source_license": SOURCE_LICENSE, "source_url": SOURCE_URL})
    assert_no_split_overlap(entries)
    return entries, left_out

def main(arguments=None):
    a = add_args(argparse.ArgumentParser(description=__doc__), (
        ("--inputs", dict(nargs="+", type=Path, required=True)), ("--output", dict(type=Path, required=True)),
        ("--validation-permille", dict(type=int, default=40)), ("--test-permille", dict(type=int, default=40)), ("--min-seconds", dict(type=float, default=0.5)),
    )).parse_args(arguments)
    entries, left_out = import_rows(sorted(a.inputs), a.output, Config(), a.validation_permille, a.test_permille, a.min_seconds)
    for s in SPLITS: atomic_jsonl(a.output / f"{s}.jsonl", entries[s])
    summary = {"sources": [q.name for q in sorted(a.inputs)], "kept": {s: dict(Counter(e["voice_id"] for e in entries[s])) for s in SPLITS}, "left_out": dict(sorted(left_out.items()))}
    atomic_json(a.output / "indictts.json", summary); print(json.dumps(summary, ensure_ascii=False))

if __name__ == "__main__": main()
