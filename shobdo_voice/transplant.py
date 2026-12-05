# Adapted from Alpa (Ekansh Srivastva, Apache-2.0) and tiny-voca (Muhammed Nazeem, Apache-2.0).
# Original Bengali contribution: exact 7-oral + 7-nasalized vowel mapping, retroflex stop (ট/ড)
# r-colouring, retroflex flap (ড়) tap+rhotic mixture (0.6*ɾ + 0.4*ɹ), and nasal vowel
# resonance seeding (0.75*vowel + 0.25*ŋ), plus controlled "plain" baseline toggle.

"""Transplant tiny-voca's English weights into Shobdo Voice's Bengali phoneme inventory."""

import argparse
import hashlib
import json
from pathlib import Path
import torch

from .config import CHECKPOINT_FORMAT, Config
from .text import SYMBOLS, frontend_fingerprint

# Nearest single English phoneme in tiny-voca's inventory (used for plain baseline and base rows).
NEAREST = {
    "<pad>": "<pad>", "<bos>": "<bos>", "<eos>": "<eos>", "<sp>": "<sp>", "<unk>": "<unk>",
    ",": ",", "?": "?", "!": "!", "|": ".", "||": ".",
    # 7 core Bengali oral vowels + 2 diphthongs
    "O": "ɔ", "o": "oː", "a": "ɑː", "i": "iː", "u": "uː", "e": "eɪ", "E": "æ",
    "oi": "ɔɪ", "ou": "oʊ",
    # 7 nasalized Bengali vowels (plain baseline starts as oral vowel; articulatory blends + 0.25 ŋ)
    "O~": "ɔ", "o~": "oː", "a~": "ɑː", "i~": "iː", "u~": "uː", "e~": "eɪ", "E~": "æ",
    # Consonants (aspirates are decomposed as stop + h by the front-end)
    "k": "k", "g": "ɡ", "N": "ŋ",
    "c": "tʃ", "j": "dʒ",
    "w": "t", "q": "d", "R": "ɾ",
    "t": "t", "d": "d", "n": "n",
    "p": "p", "b": "b", "m": "m",
    "y": "j", "r": "ɾ", "l": "l",
    "S": "ʃ", "s": "s", "h": "h",
}

# Articulatory mixtures for sounds English lacks (Bengali-specific):
#   - Retroflex stops ট (w), ড (q): 70% dental + 30% English rhotic ɹ (lowers F3)
#   - Retroflex flap ড় (R): 60% alveolar tap ɾ + 40% English rhotic ɹ (distinct from both r and d)
#   - Nasalized vowels (ঁ): 75% oral vowel + 25% velar nasal ŋ (seeds nasal formant coupling)
ARTICULATORY_MIXTURES = {
    "w": (("t", 0.70), ("ɹ", 0.30)),
    "q": (("d", 0.70), ("ɹ", 0.30)),
    "R": (("ɾ", 0.60), ("ɹ", 0.40)),
    "O~": (("ɔ", 0.75), ("ŋ", 0.25)),
    "o~": (("oː", 0.75), ("ŋ", 0.25)),
    "a~": (("ɑː", 0.75), ("ŋ", 0.25)),
    "i~": (("iː", 0.75), ("ŋ", 0.25)),
    "u~": (("uː", 0.75), ("ŋ", 0.25)),
    "e~": (("eɪ", 0.75), ("ŋ", 0.25)),
    "E~": (("æ", 0.75), ("ŋ", 0.25)),
}

# Prosodic weight rows: 0 none -> no stress, 1 light -> secondary/no stress, 2 heavy/word-initial -> primary stress
WEIGHT_FROM_STRESS = (0, 0, 1)
LANGUAGE_SETTINGS = ("speakers", "vocab_size", "acoustic_attention")


def transplant(source: dict, config: Config, mode: str = "articulatory") -> dict:
    """Build Shobdo Voice weights from a tiny-voca checkpoint (``mode="articulatory"|"plain"``)."""
    theirs = source["config"]
    different = sorted(
        key for key, value in config.to_dict().items()
        if key not in LANGUAGE_SETTINGS and theirs.get(key) != value
    )
    if different:
        raise ValueError(f"architecture mismatch with source checkpoint: {different}")
    if len(theirs["speakers"]) != len(config.speakers):
        raise ValueError(f"speaker count mismatch: source={len(theirs['speakers'])}, config={len(config.speakers)}")
    english = {symbol: idx for idx, symbol in enumerate(source["frontend"]["symbols"])}
    needed = set(NEAREST.values())
    if mode == "articulatory":
        for parts in ARTICULATORY_MIXTURES.values():
            needed.update(sym for sym, _ in parts)
    missing = sorted(needed - set(english))
    if missing:
        raise ValueError(f"source tiny-voca missing expected phonemes: {missing}")

    weights = {}
    for name, tensor in source["model"].items():
        if name == "tokens.weight":
            rows = []
            for sym in SYMBOLS:
                if mode == "articulatory" and sym in ARTICULATORY_MIXTURES:
                    vec = sum(w * tensor[english[esym]] for esym, w in ARTICULATORY_MIXTURES[sym])
                    rows.append(vec)
                else:
                    rows.append(tensor[english[NEAREST[sym]]].clone())
            weights[name] = torch.stack(rows)
        elif name == "stress.weight":
            weights["syllable_weight.weight"] = tensor[list(WEIGHT_FROM_STRESS)].clone()
        else:
            if not config.acoustic_attention and name.startswith("acoustic_stack.blocks.") and (
                ".attention." in name or ".norm1." in name
            ):
                continue
            weights[name] = tensor.clone()
    return weights


def starting_checkpoint(source: dict, config: Config, origin: dict, mode: str = "articulatory") -> dict:
    from .model import ShobdoVoice
    weights = transplant(source, config, mode=mode)
    ShobdoVoice(config).load_state_dict(weights, strict=True)
    return {
        "format_version": CHECKPOINT_FORMAT,
        "config": config.to_dict(),
        "frontend": frontend_fingerprint(),
        "annotation": f"transplant_{mode}",
        "step": 0,
        "datasets": [],
        "recipe": {"gan_start": 0},
        "system": {"model." + name: tensor for name, tensor in weights.items()},
        "origin": {**origin, "transplant_mode": mode},
    }


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("articulatory", "plain"), default="articulatory")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--no-acoustic-attention", action="store_true", help="Prune all 5 acoustic self-attentions (shobdo-voice-lite)")
    args = parser.parse_args(arguments)
    if args.config:
        cfg_dict = json.loads(args.config.read_text())
        if args.no_acoustic_attention:
            cfg_dict["acoustic_attention"] = False
        config = Config.from_dict(cfg_dict)
    else:
        config = Config(acoustic_attention=not args.no_acoustic_attention)
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    origin = {
        "model": "n4ze3m/tiny-voca",
        "sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "step": int(source.get("step", 0)),
        "voices": dict(zip(config.speakers, source["config"]["speakers"])),
    }
    ckpt = starting_checkpoint(source, config, origin, mode=args.mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(args.output)
    print(json.dumps({"output": str(args.output), "mode": args.mode, "tensors": len(ckpt["system"]), **origin}))


if __name__ == "__main__":
    main()
