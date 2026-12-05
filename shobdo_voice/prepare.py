# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0); pure-PyTorch CUDA STFT + Slaney mel + FFT YIN.
"""Acoustic feature preparation (waveform, log-mel, YIN pitch/voicing, RMS energy)."""
import argparse, fcntl, hashlib, io, json, math, os, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from .config import Config
from .journal import add_args, append, atomic_json, file_hash, iter_records, json_safe, recover
from .losses import mel_filterbank

MIN_FRAMES = 32
records = iter_records

class TorchFeatureExtractor:
    """Pure-PyTorch Slaney log-mel + exact FFT-accelerated CMND YIN pitch/voicing + RMS."""

    def __init__(self, config: Config, device: str = "cuda"):
        self.config = config
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.window = torch.hann_window(config.n_fft, device=self.device, dtype=torch.float32)
        self.mel_fb = mel_filterbank(config.sample_rate, config.n_fft, config.n_mels).to(self.device)
        self.min_lag = max(2, int(config.sample_rate / config.f0_max))
        self.max_lag = min(config.n_fft // 2, int(math.ceil(config.sample_rate / config.f0_min)))
        self.lags = torch.arange(self.max_lag + 1, device=self.device)
        self.lag_div = torch.arange(1, self.max_lag + 1, device=self.device, dtype=torch.float32)[None]

    @torch.inference_mode()
    def extract(self, wave_np: np.ndarray) -> dict:
        c = self.config
        if wave_np.ndim != 1 or not np.isfinite(wave_np).all() or not wave_np.size: raise ValueError("expected finite mono audio")
        frames = math.ceil(len(wave_np) / c.hop)
        if frames < 1: raise ValueError("empty audio")
        if np.max(np.abs(wave_np)) > 1.01 or np.sqrt(np.mean(wave_np ** 2)) < 1e-5:
            raise ValueError("audio is clipped/out of range or effectively silent")
        wave_pad = np.pad(wave_np, (0, frames * c.hop - len(wave_np))).astype(np.float32)
        w = torch.from_numpy(wave_pad).to(self.device)
        stft = torch.stft(w, n_fft=c.n_fft, hop_length=c.hop, window=self.window, center=True, pad_mode="constant", return_complex=True)
        mel = torch.log(torch.clamp(self.mel_fb @ (stft.real.square() + stft.imag.square())[:, :frames], min=1e-5)).T
        half, nfft_c = c.n_fft // 2, 2 * c.n_fft
        x = F.pad(w[None, None], (half, half), mode="constant")[0, 0].unfold(0, c.n_fft, c.hop)[:frames]
        rms = torch.sqrt(x.square().mean(dim=-1).clamp_min(1e-10))
        csum = F.pad(x.square().cumsum(dim=-1), (1, 0))
        corr = torch.fft.irfft(torch.fft.rfft(x[:, :half], n=nfft_c, dim=-1).conj() * torch.fft.rfft(x, n=nfft_c, dim=-1), n=nfft_c, dim=-1)[:, :self.max_lag + 1]
        diff = (csum[:, half:half + 1] + (csum[:, half + self.lags] - csum[:, self.lags]) - 2.0 * corr).clamp_min(0.0)
        diff[:, 0] = 0.0
        cmnd = torch.ones_like(diff)
        cmnd[:, 1:] = diff[:, 1:] / (diff[:, 1:].cumsum(dim=-1) / self.lag_div).clamp_min(1e-8)
        sub = cmnd[:, self.min_lag:self.max_lag + 1]
        below = sub < 0.18
        best_rel = torch.where(below.any(dim=-1), below.float().argmax(dim=-1), sub.argmin(dim=-1))
        best_val, best_lag = sub.gather(1, best_rel[:, None]).squeeze(1), best_rel + self.min_lag
        y_l = cmnd.gather(1, (best_lag - 1).clamp(1, self.max_lag)[:, None]).squeeze(1)
        y_c = cmnd.gather(1, best_lag[:, None]).squeeze(1)
        y_r = cmnd.gather(1, (best_lag + 1).clamp(1, self.max_lag)[:, None]).squeeze(1)
        f0 = c.sample_rate / (best_lag.float() + (0.5 * (y_l - y_r) / (y_l - 2.0 * y_c + y_r).clamp(min=1e-6)).clamp(-0.5, 0.5)).clamp(float(self.min_lag), float(self.max_lag))
        voiced = (best_val < 0.28) & (rms > rms.max().clamp_min(1e-5) * 0.025) & (f0 >= c.f0_min) & (f0 <= c.f0_max)
        pitch = torch.where(voiced, torch.log(f0.clamp_min(1.0) / c.pitch_reference_hz), torch.zeros_like(f0))
        prosody = torch.stack((pitch, voiced.float(), torch.log(rms.clamp_min(1e-5))), dim=-1)
        return {"wave": torch.from_numpy(wave_pad), "mel": mel.cpu().float(), "prosody": prosody.cpu().float()}

def prepare_split(args, c: Config):
    manifest, rejects, meta_path = args.output / f"{args.split}.jsonl", args.output / f"{args.split}.rejected.jsonl", args.output / f"{args.split}.preparation.json"
    identity = {
        "acoustic": c.acoustic_fingerprint, "sources": [{"path": str(p.resolve()), "sha256": file_hash(p)} for p in args.inputs],
        "text_column": args.text_column, "speaker_column": args.speaker_column,
        "speakers": list(c.speakers), "admission": {"max_frames": c.max_frames, "min_frames": MIN_FRAMES},
    }
    if meta_path.exists():
        if not args.resume: raise FileExistsError("preparation exists; use --resume or a new directory")
        if json.loads(meta_path.read_text())["identity"] != identity: raise ValueError("resume inputs or settings changed")
    atomic_json(args.output / "features.json", {"fingerprint": c.acoustic_fingerprint, "fields": c.acoustic_config})
    atomic_json(meta_path, {"identity": identity, "complete": False})
    feat_dir = args.output / args.split
    feat_dir.mkdir(exist_ok=True)
    entries, rejected = recover(manifest), recover(rejects)
    done, seen = {r["record_key"] for r in entries + rejected}, {r["id"] for r in entries}
    acc_n, rej_n, processed, t0, extractor = len(entries), len(rejected), 0, time.time(), TorchFeatureExtractor(c, device=args.device)

    with manifest.open("a", encoding="utf-8") as acc_s, rejects.open("a", encoding="utf-8") as rej_s:
        for s_idx, source in enumerate(args.inputs):
            for r_idx, row in enumerate(records(source)):
                rk = f"{s_idx}:{r_idx}"
                if rk in done: continue
                ident = None
                try:
                    if not isinstance(row, dict): raise ValueError("row must be an object")
                    if "_input_error" in row: raise ValueError(row["_input_error"])
                    ident = row.get("id")
                    for bad, msg in ((not isinstance(ident, str) or not ident, "row must have a stable nonempty string id"),
                                     (ident in seen, "duplicate id"), (row.get("split", args.split) != args.split, "row split differs from --split")):
                        if bad: raise ValueError(msg)
                    text, speaker = row[args.text_column], row[args.speaker_column]
                    if not isinstance(text, str) or not text.strip(): raise ValueError("text must be a nonempty string")
                    if speaker not in c.speakers: raise ValueError(f"unknown speaker {speaker!r}")
                    prov = json_safe({k: row[k] for k in ("text_id", "origin", "source_id", "source_license", "source_url") if k in row})
                    audio = row["audio"]
                    aobj = (io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else source.parent / audio["path"]) if isinstance(audio, dict) else source.parent / audio
                    wave, sr = sf.read(aobj, dtype="float32")
                    if sr != c.sample_rate: raise ValueError(f"expected {c.sample_rate} Hz; got {sr}")
                    frames = math.ceil(len(wave) / c.hop)
                    if not MIN_FRAMES <= frames <= c.max_frames: raise ValueError("audio duration outside admission limits")
                    name = hashlib.sha256(ident.encode()).hexdigest() + ".pt"
                    entry = {"record_key": rk, "id": ident, "path": f"{args.split}/{name}", "acoustic": c.acoustic_fingerprint,
                             "text_hash": hashlib.sha256(text.strip().encode()).hexdigest(), "text": text, "speaker": speaker,
                             "source_file": str(source), "frames": frames, "provenance": prov}
                    sample = extractor.extract(wave)
                    sample["speaker"] = c.speakers.index(speaker)
                    tmp = feat_dir / f"{name}.tmp"
                    torch.save(sample, tmp); os.replace(tmp, feat_dir / name)
                except Exception as err:
                    append(rej_s, {"record_key": rk, "id": str(ident), "source": str(source), "reason": f"{type(err).__name__}: {err}"}, sync=False)
                    rej_n += 1
                else:
                    append(acc_s, entry, sync=False); seen.add(ident); acc_n += 1
                processed += 1
                if processed % 1000 == 0:
                    print(f"[prepare:{args.split}] processed={processed} accepted={acc_n} rejected={rej_n} ({time.time()-t0:.1f}s)", flush=True)

    atomic_json(meta_path, {"identity": identity, "complete": True, "accepted": acc_n, "rejected": rej_n})
    print(json.dumps({"split": args.split, "accepted": acc_n, "rejected": rej_n, "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    if not acc_n: raise SystemExit("no usable records; inspect rejected.jsonl")

def main():
    a = add_args(argparse.ArgumentParser(description=__doc__), (
        ("--inputs", dict(nargs="+", type=Path, required=True)), ("--output", dict(type=Path, required=True)),
        ("--text-column", dict(default="text")), ("--speaker-column", dict(default="voice_id")),
        ("--config", dict(type=Path)), ("--split", dict(choices=("train", "validation", "test"), required=True)),
        ("--device", dict(default="cuda")), ("--workers", dict(type=int, default=1)), ("--resume", dict(action="store_true")),
    )).parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / f"{a.split}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_split(a, Config.load(a.config))

if __name__ == "__main__": main()
