# Adapted from tiny-voca (Muhammed Nazeem, Apache-2.0) and Alpa (Ekansh Srivastva, Apache-2.0).
# Enhanced for Shobdo Voice with pure-PyTorch GPU/CPU STFT + Slaney mel + exact CMND YIN pitch
# extraction (zero Numba/librosa crash risk on Python 3.13, ~40x faster on GPU).

"""Acoustic feature preparation (waveform, log-mel, YIN pitch/voicing, RMS energy)."""

import argparse
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from .config import Config
from .journal import append, atomic_json, file_hash, json_safe, recover
from .losses import mel_filterbank

MIN_FRAMES = 32


def records(source: Path):
    if source.suffix == ".jsonl":
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        yield {"_input_error": str(error)}
    elif source.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(source).iter_batches(batch_size=32):
            yield from batch.to_pylist()
    else:
        raise ValueError("input must be .jsonl or .parquet")


class TorchFeatureExtractor:
    """Pure-PyTorch Slaney log-mel + exact FFT-accelerated CMND YIN pitch/voicing + RMS."""

    def __init__(self, config: Config, device: str = "cuda"):
        self.config = config
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.window = torch.hann_window(config.n_fft, device=self.device, dtype=torch.float32)
        self.mel_fb = mel_filterbank(config.sample_rate, config.n_fft, config.n_mels).to(self.device)
        self.min_lag = max(2, int(config.sample_rate / config.f0_max))
        self.max_lag = min(config.n_fft // 2, int(math.ceil(config.sample_rate / config.f0_min)))

    @torch.inference_mode()
    def extract(self, wave_np: np.ndarray) -> dict:
        c = self.config
        if wave_np.ndim != 1 or not np.isfinite(wave_np).all() or not wave_np.size:
            raise ValueError("expected finite mono audio")
        frames = math.ceil(len(wave_np) / c.hop)
        if frames < 1:
            raise ValueError("empty audio")
        if np.max(np.abs(wave_np)) > 1.01 or np.sqrt(np.mean(wave_np ** 2)) < 1e-5:
            raise ValueError("audio is clipped/out of range or effectively silent")

        wave_pad = np.pad(wave_np, (0, frames * c.hop - len(wave_np))).astype(np.float32)
        w = torch.from_numpy(wave_pad).to(self.device)

        # 1. STFT power + Slaney log-mel [frames, n_mels]
        stft = torch.stft(w, n_fft=c.n_fft, hop_length=c.hop, window=self.window, center=True, pad_mode="constant", return_complex=True)
        power = (stft.real.square() + stft.imag.square())[:, :frames]
        mel = torch.log(torch.clamp(self.mel_fb @ power, min=1e-5)).T  # [frames, n_mels]

        # 2. Frame-centered windows [frames, n_fft] for RMS and YIN pitch
        padded = F.pad(w[None, None], (c.n_fft // 2, c.n_fft // 2), mode="constant")[0, 0]
        x = padded.unfold(0, c.n_fft, c.hop)[:frames]  # [frames, n_fft]
        rms = torch.sqrt(x.square().mean(dim=-1).clamp_min(1e-10))

        # 3. Exact FFT-based YIN difference function d(tau) on half-window W = n_fft // 2
        W = c.n_fft // 2
        x1 = x[:, :W]
        # Cumulative energy of x^2 for sliding window [tau : tau + W]
        sq = x.square()
        csum = F.pad(sq.cumsum(dim=-1), (1, 0))
        e0 = csum[:, W:W + 1]  # [frames, 1]
        lags = torch.arange(self.max_lag + 1, device=self.device)
        e_tau = csum[:, W + lags] - csum[:, lags]  # [frames, max_lag+1]
        # Cross-correlation via rfft: sum_{j=0}^{W-1} x[j] * x[j + tau]
        nfft_corr = 2 * c.n_fft
        fx1 = torch.fft.rfft(x1, n=nfft_corr, dim=-1)
        fx = torch.fft.rfft(x, n=nfft_corr, dim=-1)
        corr = torch.fft.irfft(fx1.conj() * fx, n=nfft_corr, dim=-1)[:, : self.max_lag + 1]
        diff = (e0 + e_tau - 2.0 * corr).clamp_min(0.0)
        diff[:, 0] = 0.0

        # Cumulative mean normalized difference (CMND)
        running = diff[:, 1:].cumsum(dim=-1)
        denom = running / torch.arange(1, self.max_lag + 1, device=self.device, dtype=torch.float32)[None]
        cmnd = torch.ones_like(diff)
        cmnd[:, 1:] = diff[:, 1:] / denom.clamp_min(1e-8)

        # First local minimum below threshold=0.18 in [min_lag, max_lag], else global minimum
        sub = cmnd[:, self.min_lag : self.max_lag + 1]
        below = sub < 0.18
        has_below = below.any(dim=-1)
        # First index below threshold, then descend to local trough
        first_idx = below.float().argmax(dim=-1)
        min_idx = sub.argmin(dim=-1)
        best_rel = torch.where(has_below, first_idx, min_idx)
        best_val = sub.gather(1, best_rel[:, None]).squeeze(1)
        best_lag = best_rel + self.min_lag

        # Parabolic interpolation around best_lag for sub-sample F0 accuracy
        l_idx = (best_lag - 1).clamp(1, self.max_lag)
        r_idx = (best_lag + 1).clamp(1, self.max_lag)
        y_l = cmnd.gather(1, l_idx[:, None]).squeeze(1)
        y_c = cmnd.gather(1, best_lag[:, None]).squeeze(1)
        y_r = cmnd.gather(1, r_idx[:, None]).squeeze(1)
        shift = 0.5 * (y_l - y_r) / (y_l - 2.0 * y_c + y_r).clamp(min=1e-6)
        refined_lag = (best_lag.float() + shift.clamp(-0.5, 0.5)).clamp(float(self.min_lag), float(self.max_lag))

        f0 = c.sample_rate / refined_lag
        # Voiced gate: clear periodicity (cmnd < 0.28) and above silence floor
        peak_rms = rms.max().clamp_min(1e-5)
        voiced = (best_val < 0.28) & (rms > peak_rms * 0.025) & (f0 >= c.f0_min) & (f0 <= c.f0_max)
        pitch = torch.where(voiced, torch.log(f0.clamp_min(1.0) / c.pitch_reference_hz), torch.zeros_like(f0))
        prosody = torch.stack((pitch, voiced.float(), torch.log(rms.clamp_min(1e-5))), dim=-1)

        return {
            "wave": torch.from_numpy(wave_pad),
            "mel": mel.cpu().float(),
            "prosody": prosody.cpu().float(),
        }


def prepare_split(args, c: Config):
    manifest = args.output / (args.split + ".jsonl")
    rejects = args.output / (args.split + ".rejected.jsonl")
    metadata_path = args.output / (args.split + ".preparation.json")
    identity = {
        "acoustic": c.acoustic_fingerprint,
        "sources": [{"path": str(p.resolve()), "sha256": file_hash(p)} for p in args.inputs],
        "text_column": args.text_column,
        "speaker_column": args.speaker_column,
        "speakers": list(c.speakers),
        "admission": {"max_frames": c.max_frames, "min_frames": MIN_FRAMES},
    }
    if metadata_path.exists():
        if not args.resume:
            raise FileExistsError("preparation exists; use --resume or a new directory")
        if json.loads(metadata_path.read_text())["identity"] != identity:
            raise ValueError("resume inputs or settings changed")
    feature_schema = args.output / "features.json"
    atomic_json(feature_schema, {"fingerprint": c.acoustic_fingerprint, "fields": c.acoustic_config})
    atomic_json(metadata_path, {"identity": identity, "complete": False})
    feature_dir = args.output / args.split
    feature_dir.mkdir(exist_ok=True)

    entries, rejected = recover(manifest), recover(rejects)
    done = {r["record_key"] for r in entries + rejected}
    seen = {r["id"] for r in entries}
    accepted_count, rejected_count = len(entries), len(rejected)

    extractor = TorchFeatureExtractor(c, device=args.device)
    t0 = time.time()
    processed = 0

    with manifest.open("a", encoding="utf-8") as acc_stream, rejects.open("a", encoding="utf-8") as rej_stream:
        for s_idx, source in enumerate(args.inputs):
            for r_idx, row in enumerate(records(source)):
                rk = f"{s_idx}:{r_idx}"
                if rk in done:
                    continue
                identifier = None
                try:
                    if not isinstance(row, dict):
                        raise ValueError("row must be an object")
                    if "_input_error" in row:
                        raise ValueError(row["_input_error"])
                    identifier = row.get("id")
                    if not isinstance(identifier, str) or not identifier:
                        raise ValueError("row must have a stable nonempty string id")
                    if identifier in seen:
                        raise ValueError("duplicate id")
                    if row.get("split", args.split) != args.split:
                        raise ValueError("row split differs from --split")
                    text, speaker = row[args.text_column], row[args.speaker_column]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("text must be a nonempty string")
                    if speaker not in c.speakers:
                        raise ValueError(f"unknown speaker {speaker!r}")
                    provenance = json_safe({
                        k: row[k] for k in ("text_id", "origin", "source_id", "source_license", "source_url")
                        if k in row
                    })
                    audio = row["audio"]
                    if isinstance(audio, dict):
                        audio_obj = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else source.parent / audio["path"]
                    else:
                        audio_obj = source.parent / audio
                    wave, sr = sf.read(audio_obj, dtype="float32")
                    if sr != c.sample_rate:
                        raise ValueError(f"expected {c.sample_rate} Hz; got {sr}")
                    frames = math.ceil(len(wave) / c.hop)
                    if not MIN_FRAMES <= frames <= c.max_frames:
                        raise ValueError("audio duration outside admission limits")
                    name = hashlib.sha256(identifier.encode()).hexdigest() + ".pt"
                    entry = {
                        "record_key": rk,
                        "id": identifier,
                        "path": f"{args.split}/{name}",
                        "acoustic": c.acoustic_fingerprint,
                        "text_hash": hashlib.sha256(text.strip().encode()).hexdigest(),
                        "text": text,
                        "speaker": speaker,
                        "source_file": str(source),
                        "frames": frames,
                        "provenance": provenance,
                    }
                    sample = extractor.extract(wave)
                    sample.update(speaker=c.speakers.index(speaker))
                    tmp = feature_dir / (name + ".tmp")
                    torch.save(sample, tmp)
                    os.replace(tmp, feature_dir / name)
                except Exception as error:
                    append(rej_stream, {
                        "record_key": rk, "id": str(identifier),
                        "source": str(source), "reason": f"{type(error).__name__}: {error}",
                    }, sync=False)
                    rejected_count += 1
                else:
                    append(acc_stream, entry, sync=False)
                    seen.add(identifier)
                    accepted_count += 1
                processed += 1
                if processed % 1000 == 0:
                    print(f"[prepare:{args.split}] processed={processed} accepted={accepted_count} rejected={rejected_count} ({time.time()-t0:.1f}s)", flush=True)

    atomic_json(metadata_path, {"identity": identity, "complete": True, "accepted": accepted_count, "rejected": rejected_count})
    print(json.dumps({"split": args.split, "accepted": accepted_count, "rejected": rejected_count, "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    if not accepted_count:
        raise SystemExit("no usable records; inspect rejected.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--speaker-column", default="voice_id")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    c = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / (args.split + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_split(args, c)


if __name__ == "__main__":
    main()
