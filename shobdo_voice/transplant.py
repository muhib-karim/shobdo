# Adapted from Alpa (Apache-2.0) and tiny-voca (Apache-2.0) for Bengali articulatory transplant.
"""Transplant tiny-voca's English weights into Shobdo Voice's Bengali phoneme inventory."""
import argparse, hashlib, json
from pathlib import Path
import torch

from .config import CHECKPOINT_FORMAT, Config
from .journal import add_args
from .text import SYMBOLS, frontend_fingerprint

_ORAL = {"O": "ɔ", "o": "oː", "a": "ɑː", "i": "iː", "u": "uː", "e": "eɪ", "E": "æ"}
NEAREST = {
    **{k: k for k in ("<pad>", "<bos>", "<eos>", "<sp>", "<unk>", ",", "?", "!", "k", "t", "d", "n", "p", "b", "m", "l", "s", "h")},
    "|": ".", "||": ".", "oi": "ɔɪ", "ou": "oʊ", **_ORAL, **{f"{v}~": e for v, e in _ORAL.items()},
    "g": "ɡ", "N": "ŋ", "c": "tʃ", "j": "dʒ", "w": "t", "q": "d", "R": "ɾ", "y": "j", "r": "ɾ", "S": "ʃ",
}
ARTICULATORY_MIXTURES = {"w": (("t", 0.70), ("ɹ", 0.30)), "q": (("d", 0.70), ("ɹ", 0.30)), "R": (("ɾ", 0.60), ("ɹ", 0.40)),
                         **{f"{v}~": ((e, 0.75), ("ŋ", 0.25)) for v, e in _ORAL.items()}}
WEIGHT_FROM_STRESS, LANGUAGE_SETTINGS = (0, 0, 1), ("speakers", "vocab_size", "acoustic_attention")

def transplant(source: dict, config: Config, mode: str = "articulatory") -> dict:
    theirs = source["config"]
    if diff := sorted(k for k, v in config.to_dict().items() if k not in LANGUAGE_SETTINGS and theirs.get(k) != v):
        raise ValueError(f"architecture mismatch with source checkpoint: {diff}")
    if len(theirs["speakers"]) != len(config.speakers):
        raise ValueError(f"speaker count mismatch: source={len(theirs['speakers'])}, config={len(config.speakers)}")
    eng = {s: i for i, s in enumerate(source["frontend"]["symbols"])}
    needed = set(NEAREST.values()) | ({s for ps in ARTICULATORY_MIXTURES.values() for s, _ in ps} if mode == "articulatory" else set())
    if missing := sorted(needed - set(eng)): raise ValueError(f"source tiny-voca missing expected phonemes: {missing}")
    weights = {}
    for name, tensor in source["model"].items():
        if name == "tokens.weight":
            weights[name] = torch.stack([sum(w * tensor[eng[es]] for es, w in ARTICULATORY_MIXTURES[s]) if mode == "articulatory" and s in ARTICULATORY_MIXTURES else tensor[eng[NEAREST[s]]].clone() for s in SYMBOLS])
        elif name == "stress.weight": weights["syllable_weight.weight"] = tensor[list(WEIGHT_FROM_STRESS)].clone()
        elif config.acoustic_attention or not (name.startswith("acoustic_stack.blocks.") and (".attention." in name or ".norm1." in name)): weights[name] = tensor.clone()
    return weights

def starting_checkpoint(source: dict, config: Config, origin: dict, mode: str = "articulatory") -> dict:
    from .model import ShobdoVoice
    weights = transplant(source, config, mode=mode)
    model = ShobdoVoice(config)
    missing, unexpected = model.load_state_dict(weights, strict=config.acoustic_attention)
    if unexpected or any(not (k.startswith("acoustic_stack.blocks.") and (".depthwise_wide." in k or ".se." in k)) for k in missing):
        raise RuntimeError(f"unexpected transplant state_dict mismatch: missing={missing} unexpected={unexpected}")
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return {"format_version": CHECKPOINT_FORMAT, "config": config.to_dict(), "frontend": frontend_fingerprint(), "annotation": f"transplant_{mode}",
            "step": 0, "datasets": [], "recipe": {"gan_start": 0}, "system": {"model." + k: v for k, v in weights.items()}, "origin": {**origin, "transplant_mode": mode}}

def main(arguments=None):
    a = add_args(argparse.ArgumentParser(description=__doc__), (
        ("--source", dict(type=Path, required=True)), ("--output", dict(type=Path, required=True)),
        ("--mode", dict(choices=("articulatory", "plain"), default="articulatory")), ("--config", dict(type=Path)), ("--no-acoustic-attention", dict(action="store_true")),
    )).parse_args(arguments)
    cfg = Config.load(a.config, **({"acoustic_attention": False} if a.no_acoustic_attention else {}))
    source = torch.load(a.source, map_location="cpu", weights_only=True)
    origin = {"model": "n4ze3m/tiny-voca", "sha256": hashlib.sha256(a.source.read_bytes()).hexdigest(), "step": int(source.get("step", 0)), "voices": dict(zip(cfg.speakers, source["config"]["speakers"]))}
    ckpt = starting_checkpoint(source, cfg, origin, mode=a.mode)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(a.output.suffix + ".tmp")
    torch.save(ckpt, tmp); tmp.replace(a.output)
    print(json.dumps({"output": str(a.output), "mode": a.mode, "tensors": len(ckpt["system"]), **origin}))

if __name__ == "__main__": main()
