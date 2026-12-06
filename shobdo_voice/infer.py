# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0) for Shobdo Voice.
import argparse
from pathlib import Path
import torch

from .config import CHECKPOINT_FORMAT, Config
from .journal import add_args
from .model import Polish, ShobdoVoice
from .text import frontend_fingerprint, phonemize

def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT: raise ValueError("unsupported checkpoint format")
    cfg = Config.from_dict(state["config"])
    if state["frontend"]["fingerprint"] != frontend_fingerprint(cfg.schema_version): raise ValueError("checkpoint was trained with a different phoneme inventory/front end")
    model = ShobdoVoice(cfg)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()

def speak(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, polish=Polish(), mode="phonological"):
    device, cfg = next(model.parameters()).device, model.config
    phones = phonemize(text, mode=mode, rules="v2" if cfg.schema_version == 2 else "v1", schema=cfg.schema_version, normalize=(cfg.schema_version == 2))
    if len(phones) > cfg.max_tokens: raise ValueError("text is too long for one utterance; split it into sentences")
    if voice not in cfg.speakers: raise ValueError(f"unknown voice {voice!r}; this model has {cfg.speakers}")
    t = lambda x: torch.tensor([x], device=device)
    audio, lengths, details = model.synthesize(t(phones.ids), t(phones.weight), t(len(phones)), t(cfg.speakers.index(voice)), speed, pitch_shift, seed, pitch_range, polish=polish)
    if not torch.isfinite(audio).all(): raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), phones, details

def main():
    a = add_args(argparse.ArgumentParser(description="Generate Bangla speech from a trained Shobdo Voice checkpoint"), (
        ("--checkpoint", dict(type=Path, required=True)), ("--text", dict(required=True)), ("--voice", {}),
        ("--output", dict(type=Path, required=True)), ("--speed", dict(type=float, default=1)), ("--pitch-shift", dict(type=float, default=0)),
        ("--pitch-range", dict(type=float, default=1)), ("--plain", dict(action="store_true")), ("--device", dict(default="cpu")),
    )).parse_args()
    import soundfile as sf
    model = load_model(a.checkpoint, a.device)
    wave, phones, _ = speak(model, a.text, a.voice or model.config.speakers[0], a.speed, a.pitch_shift, pitch_range=a.pitch_range, polish=None if a.plain else Polish())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(a.output, wave.numpy(), model.config.sample_rate, subtype="FLOAT")
    print(" ".join(phones.symbols))
    print(f"Saved {len(wave)/model.config.sample_rate:.2f}s; peak={float(wave.abs().max()):.4f}")

if __name__ == "__main__": main()
