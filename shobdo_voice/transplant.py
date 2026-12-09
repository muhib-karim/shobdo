# Adapted from Alpa (Apache-2.0) and tiny-voca (Apache-2.0) for Bengali articulatory transplant.
"""Transplant tiny-voca's English weights into Shobdo Voice's Bengali phoneme inventory."""
import argparse, hashlib, json
from pathlib import Path
import torch

from .config import CHECKPOINT_FORMAT, Config
from .journal import add_args
from .text import SYMBOLS, SYMBOLS_V1, SYMBOLS_V2, frontend_fingerprint

_ORAL = {"O": "ɔ", "o": "oː", "a": "ɑː", "i": "iː", "u": "uː", "e": "eɪ", "E": "æ"}
NEAREST = {
    **{k: k for k in ("<pad>", "<bos>", "<eos>", "<sp>", "<unk>", ",", "?", "!", "k", "t", "d", "n", "p", "b", "m", "l", "s", "h")},
    "|": ".", "||": ".", "oi": "ɔɪ", "ou": "oʊ", **_ORAL, **{f"{v}~": e for v, e in _ORAL.items()},
    "g": "ɡ", "N": "ŋ", "c": "tʃ", "j": "dʒ", "w": "t", "q": "d", "R": "ɾ", "y": "j", "r": "ɾ", "S": "ʃ",
}
ARTICULATORY_MIXTURES = {"w": (("t", 0.70), ("ɹ", 0.30)), "q": (("d", 0.70), ("ɹ", 0.30)), "R": (("ɾ", 0.60), ("ɹ", 0.40)),
                         **{f"{v}~": ((e, 0.75), ("ŋ", 0.25)) for v, e in _ORAL.items()}}
WEIGHT_FROM_STRESS = (0, 0, 1)
LANGUAGE_SETTINGS = (
    "speakers", "vocab_size", "acoustic_attention",
    "schema_version", "locales", "speaker_locales", "speaker_f0_hz", "speaker_film_dim", "num_languages", "pro_mode",
)

def transplant(source: dict, config: Config, mode: str = "articulatory") -> dict:
    theirs = source["config"]
    if diff := sorted(k for k, v in config.to_dict().items() if k not in LANGUAGE_SETTINGS and theirs.get(k) != v):
        raise ValueError(f"architecture mismatch with source checkpoint: {diff}")
    if config.schema_version == 1 and len(theirs["speakers"]) != len(config.speakers):
        raise ValueError(f"speaker count mismatch: source={len(theirs['speakers'])}, config={len(config.speakers)}")
    eng = {s: i for i, s in enumerate(source["frontend"]["symbols"])}
    needed = set(NEAREST.values()) | ({s for ps in ARTICULATORY_MIXTURES.values() for s, _ in ps} if mode == "articulatory" else set())
    if missing := sorted(needed - set(eng)): raise ValueError(f"source tiny-voca missing expected phonemes: {missing}")
    en_v2_map = {
        "I": "ɪ", "U": "ʊ", "@": "ə", "3": "ɜː", "V": "ʌ", "A": "ɑː", "ai": "aɪ", "au": "aʊ", "ei": "eɪ",
        "f": "f", "v": "v", "T": "θ", "D": "ð", "z": "z", "Z": "ʒ", "r\\": "ɹ", "W": "w", "L": "l",
    }
    weights = {}
    for name, tensor in source["model"].items():
        if name == "tokens.weight":
            v1_rows = [sum(w * tensor[eng[es]] for es, w in ARTICULATORY_MIXTURES[s]) if mode == "articulatory" and s in ARTICULATORY_MIXTURES else tensor[eng[NEAREST[s]]].clone() for s in SYMBOLS_V1]
            if config.schema_version == 2:
                v1_idx = {s: i for i, s in enumerate(SYMBOLS_V1)}
                for sym in SYMBOLS_V2[len(SYMBOLS_V1):]:
                    if sym in en_v2_map and en_v2_map[sym] in eng:
                        v1_rows.append(tensor[eng[en_v2_map[sym]]].clone())
                    elif sym == "oi~":
                        v1_rows.append(0.75 * v1_rows[v1_idx["oi"]] + 0.25 * v1_rows[v1_idx["N"]])
                    elif sym == "ou~":
                        v1_rows.append(0.75 * v1_rows[v1_idx["ou"]] + 0.25 * v1_rows[v1_idx["N"]])
                    else:
                        v1_rows.append(v1_rows[v1_idx["<sp>"]].clone())
            weights[name] = torch.stack(v1_rows)
        elif name in ("voices.weight", "frame_voices.weight") and len(config.speakers) != tensor.shape[0]:
            idx = [i % tensor.shape[0] for i in range(len(config.speakers))]
            weights[name] = tensor[idx].clone()
        elif name == "stress.weight": weights["syllable_weight.weight"] = tensor[list(WEIGHT_FROM_STRESS)].clone()
        elif config.acoustic_attention or not (name.startswith("acoustic_stack.blocks.") and (".attention." in name or ".norm1." in name)): weights[name] = tensor.clone()
    return weights

def starting_checkpoint(source: dict, config: Config, origin: dict, mode: str = "articulatory") -> dict:
    from .model import ShobdoVoice
    weights = transplant(source, config, mode=mode)
    model = ShobdoVoice(config)
    allow_v2_new = config.schema_version == 2 or config.pro_mode != "none" or not config.acoustic_attention
    missing, unexpected = model.load_state_dict(weights, strict=not allow_v2_new)
    if unexpected:
        raise RuntimeError(f"unexpected transplant state_dict mismatch: unexpected={unexpected}")
    if not allow_v2_new and missing:
        raise RuntimeError(f"unexpected transplant state_dict mismatch: missing={missing}")
    weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return {"format_version": CHECKPOINT_FORMAT, "config": config.to_dict(), "frontend": frontend_fingerprint(config.schema_version), "annotation": f"transplant_{mode}",
            "step": 0, "datasets": [], "recipe": {"gan_start": 0}, "system": {"model." + k: v for k, v in weights.items()}, "origin": {**origin, "transplant_mode": mode}}

def transplant_v2(v03_source: dict, tiny_voca_source: dict, config: Config) -> dict:
    """Build Schema v2 (67-sym) weights preserving v0.3 rows 0..45 bit-for-bit + EN 46..63 + 64..66 mixtures."""
    if config.schema_version != 2 or config.vocab_size != len(SYMBOLS_V2):
        raise ValueError("transplant_v2 requires Config(schema_version=2, vocab_size=67)")
    en_map = {
        "I": "ɪ", "U": "ʊ", "@": "ə", "3": "ɜː", "V": "ʌ", "A": "ɑː", "ai": "aɪ", "au": "aʊ", "ei": "eɪ",
        "f": "f", "v": "v", "T": "θ", "D": "ð", "z": "z", "Z": "ʒ", "r\\": "ɹ", "W": "w", "L": "l",
    }
    eng_sym = {s: i for i, s in enumerate(tiny_voca_source["frontend"]["symbols"])}
    tv_tok = tiny_voca_source["model"]["tokens.weight"]
    v03_tok = v03_source["model"]["tokens.weight"]
    if v03_tok.shape[0] != len(SYMBOLS_V1):
        raise ValueError(f"Expected v0.3 46-row token table, got {v03_tok.shape[0]}")

    rows = [v03_tok[i].clone() for i in range(len(SYMBOLS_V1))]
    v1_idx = {s: i for i, s in enumerate(SYMBOLS_V1)}
    for sym in SYMBOLS_V2[len(SYMBOLS_V1):]:
        if sym in en_map and en_map[sym] in eng_sym:
            rows.append(tv_tok[eng_sym[en_map[sym]]].clone())
        elif sym == "oi~":
            rows.append(0.75 * v03_tok[v1_idx["oi"]] + 0.25 * v03_tok[v1_idx["N"]])
        elif sym == "ou~":
            rows.append(0.75 * v03_tok[v1_idx["ou"]] + 0.25 * v03_tok[v1_idx["N"]])
        elif sym == "<br>":
            rows.append(v03_tok[v1_idx["<sp>"]].clone())
        else:
            rows.append(v03_tok[v1_idx["<unk>"]].clone())

    weights = {k: v.clone() for k, v in v03_source["model"].items()}
    weights["tokens.weight"] = torch.stack(rows)
    return weights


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
