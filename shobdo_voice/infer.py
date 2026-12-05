# Adapted from tiny-voca by Muhammed Nazeem, commit 28e0722 (Apache-2.0; see LICENSES/Apache-2.0.txt
# and THIRD_PARTY_NOTICES.md). File: src/tiny_voca/infer.py. Changes for Alpa: Alpa's model and syllable weight; one
# front end, so the options for choosing between two are removed; the voice is checked against the checkpoint's own list;
# speech is polished (model.Polish) unless asked otherwise.

import argparse
from pathlib import Path
import torch
from .config import CHECKPOINT_FORMAT, Config
from .model import ShobdoVoice, Polish
from .text import frontend_fingerprint, phonemize


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported checkpoint format")
    if state["frontend"]["fingerprint"] != frontend_fingerprint():
        raise ValueError("checkpoint was trained with a different phoneme inventory/front end")
    model = ShobdoVoice(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def speak(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, polish=Polish(), mode='phonological'):
    """Text -> (float waveform tensor, phonemized text). Same front end as training. ``polish=None`` gives the
    sound exactly as the network was trained to make it."""
    device = next(model.parameters()).device
    phones = phonemize(text, mode=mode)
    if len(phones) > model.config.max_tokens:
        raise ValueError("text is too long for one utterance; split it into sentences")
    tokens = torch.tensor([phones.ids], device=device)
    weight = torch.tensor([phones.weight], device=device)
    if voice not in model.config.speakers:
        raise ValueError(f"unknown voice {voice!r}; this model has {model.config.speakers}")
    speaker = torch.tensor([model.config.speakers.index(voice)], device=device)
    audio, lengths, details = model.synthesize(tokens, weight, torch.tensor([len(phones)], device=device), speaker, speed, pitch_shift, seed, pitch_range,
                                              polish=polish)
    if not torch.isfinite(audio).all():
        raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), phones, details


def main():
    parser = argparse.ArgumentParser(description="Generate Bangla speech from a trained Shobdo Voice checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice", help="One of the model's voices (default: its first)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--pitch-shift", type=float, default=0, help="Added to log F0 (0.058 is about one semitone)")
    parser.add_argument("--pitch-range", type=float, default=1, help="Scale pitch movement around the utterance mean (1 = as predicted)")
    parser.add_argument("--plain", action="store_true", help="Leave out the corrections made while speaking (the sound of v0.1 as first published)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import soundfile as sf
    model = load_model(args.checkpoint, args.device)
    wave, phones, _ = speak(model, args.text, args.voice or model.config.speakers[0], args.speed, args.pitch_shift, pitch_range=args.pitch_range,
                           polish=None if args.plain else Polish())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Floating WAV preserves output for inspection; no silent clipping or normalization.
    sf.write(args.output, wave.numpy(), model.config.sample_rate, subtype="FLOAT")
    print(" ".join(phones.symbols))
    print(f"Saved {len(wave)/model.config.sample_rate:.2f}s; peak={float(wave.abs().max()):.4f}")


if __name__ == "__main__":
    main()
