# Adapted from tiny-voca (Apache-2.0) and Alpa (Apache-2.0). Versioned CTC annotation layer.
"""Versioned annotation layer: phoneme tokens, CTC forced durations, timing probes, and QC gating."""
import argparse, concurrent.futures, hashlib, json, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch

from .align import ALIGNER_MODEL, AlignmentSettings, PhoneRecognizer, align_utterance
from .config import ANNOTATION_VERSION, Config
from .journal import add_args, append, atomic_json, atomic_jsonl, file_hash, read_jsonl, recover
from .text import PHONE_SET, PHONE_SET_V2, SYMBOL_TO_ID, SYMBOL_TO_ID_V2, UNK, VOICELESS, VOWEL_SET, Phonemized, frontend_fingerprint, phonemize

SPLITS, FRICATIVES = ("train", "validation", "test"), frozenset("Ss")
_QC_KEYS = ("token_probability_mean", "weak_phone_fraction", "max_phone_frames", "one_frame_phone_fraction",
            "phones_per_second", "vowel_voiced", "voiceless_voiced", "pause_voiced", "leading_frames", "trailing_frames", "pause_level_db")

def load_acoustic_rows(features, split, config):
    meta = features / f"{split}.preparation.json"
    if not meta.exists() or not json.loads(meta.read_text()).get("complete"):
        raise ValueError(f"acoustic preparation for {split} is missing or incomplete")
    rows = read_jsonl(features / f"{split}.jsonl")
    for r in rows:
        if r.get("acoustic") != config.acoustic_fingerprint:
            raise ValueError("feature files were not produced with compatible audio/DSP settings; rerun acoustic preparation")
        if r["speaker"] not in config.speakers: raise ValueError(f"unknown speaker {r['speaker']!r}")
    return rows

def text_key(text): return hashlib.sha256(text.strip().encode()).hexdigest()

def phonemize_texts(rows, cache, workers=16, log=print, mode="phonological", rules="v1", schema=1, normalize=False):
    sym_map = SYMBOL_TO_ID_V2 if schema == 2 else SYMBOL_TO_ID
    known = {r["text_hash"]: Phonemized(tuple(r["symbols"]), tuple(sym_map[s] for s in r["symbols"]),
                                        tuple(r["weight"]), tuple(r["unknown"])) for r in recover(cache)}
    todo = {}
    for r in rows:
        if r["text_hash"] != text_key(r["text"]): raise ValueError(f"text hash mismatch for {r['id']}")
        if r["text_hash"] not in known: todo[r["text_hash"]] = r["text"]
    if todo:
        log(f"phonemizing {len(todo)} distinct texts (rules={rules}, schema={schema}, normalize={normalize})")
        with cache.open("a", encoding="utf-8") as stream, concurrent.futures.ThreadPoolExecutor(workers) as pool:
            for key, res in zip(todo, pool.map(lambda t: phonemize(t, mode=mode, rules=rules, schema=schema, normalize=normalize), todo.values())):
                known[key] = res
                append(stream, {"text_hash": key, "symbols": list(res.symbols), "weight": list(res.weight), "unknown": list(res.unknown)}, sync=False)
    return known

def boundary_offsets(symbols, durations, voiced, reach=6):
    found, ends, active = {"vowel_to_voiceless": [], "fricative_to_vowel": []}, np.cumsum(durations), [i for i, d in enumerate(durations) if d > 0]
    for a, b in zip(active[:-1], active[1:]):
        if symbols[a] in VOWEL_SET and symbols[b] in VOICELESS: kind, before = "vowel_to_voiceless", True
        elif symbols[a] in FRICATIVES and symbols[b] in VOWEL_SET: kind, before = "fricative_to_vowel", False
        else: continue
        bnd, best = int(ends[a]), None
        for shift in range(-reach, reach + 1):
            f = bnd + shift
            if 0 < f < len(voiced) and bool(voiced[f - 1]) == before and bool(voiced[f]) != before:
                if best is None or abs(shift) < abs(best): best = shift
        found[kind].append(best)
    return found

def summarize_offsets(collected):
    out = {}
    for kind, vals in collected.items():
        hits = np.array([v for v in vals if v is not None], dtype=np.float64)
        out[kind] = {"boundaries": len(vals), "flip_found": round(len(hits) / max(len(vals), 1), 4)}
        if len(hits):
            ah = np.abs(hits)
            out[kind].update(mean_offset_frames=round(float(hits.mean()), 3), mean_abs_frames=round(float(ah.mean()), 3),
                             within_1_frame=round(float((ah <= 1).mean()), 4), within_2_frames=round(float((ah <= 2).mean()), 4))
    return out

def gate(row, limits):
    qc = row["qc"]
    checks = ((row["unknown"], "unknown_phoneme"), (qc["weak_phone_fraction"] > limits["max_weak_phone_fraction"], "weak_alignment"),
              (qc["token_probability_mean"] < limits["min_token_probability"], "low_confidence"),
              (qc["max_phone_frames"] > limits["max_phone_frames"], "overlong_phone"),
              (qc["vowel_voiced"] is not None and qc["vowel_voiced"] < limits["min_vowel_voiced"], "vowels_not_voiced"),
              (not limits["min_phones_per_second"] <= qc["phones_per_second"] <= limits["max_phones_per_second"], "implausible_rate"))
    return [reason for bad, reason in checks if bad]

def quantiles(values):
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    return {str(q): round(float(np.percentile(arr, q)), 4) for q in (0, 1, 5, 25, 50, 75, 95, 99, 100)} if len(arr) else None

def main():
    a = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter), (
        ("--features", dict(type=Path, required=True)), ("--output", dict(type=Path, required=True)),
        ("--dataset-revision", dict(required=True)), ("--config", dict(type=Path)), ("--device", dict(default="cuda")),
        ("--splits", dict(nargs="+", default=list(SPLITS), choices=SPLITS)), ("--limit", dict(type=int)),
        ("--resume", dict(action="store_true")), ("--mode", dict(choices=("phonological", "naive"), default="phonological")),
        ("--rules", dict(choices=("v1", "v2"), default="v1")), ("--normalize", dict(action="store_true")),
        ("--min-pause-frames", dict(type=int, default=AlignmentSettings.min_pause_frames)),
        ("--max-weak-phone-fraction", dict(type=float, default=0.25)), ("--min-token-probability", dict(type=float, default=0.5)),
        ("--max-phone-frames", dict(type=int, default=70)), ("--min-vowel-voiced", dict(type=float, default=0.5)),
        ("--min-phones-per-second", dict(type=float, default=4.0)), ("--max-phones-per-second", dict(type=float, default=30.0)),
    )).parse_args()
    cfg, settings, t0 = Config.load(a.config), AlignmentSettings(min_pause_frames=a.min_pause_frames), time.time()
    limits = {k: getattr(a, k) for k in ("max_weak_phone_fraction", "min_token_probability", "max_phone_frames",
                                         "min_vowel_voiced", "min_phones_per_second", "max_phones_per_second")}
    log = lambda msg: print(json.dumps({"elapsed": round(time.time() - t0, 1), "message": msg}), flush=True)
    rows = {s: load_acoustic_rows(a.features, s, cfg)[:a.limit or None] for s in a.splits}
    recognizer = PhoneRecognizer(a.device, local_files_only=False)
    fp_fe = frontend_fingerprint(cfg.schema_version)
    identity = {
        "annotation_version": ANNOTATION_VERSION, "acoustic": cfg.acoustic_fingerprint, "frontend": fp_fe, "mode": a.mode,
        "rules": a.rules, "normalize": bool(a.normalize), "schema_version": cfg.schema_version,
        "aligner": {"model": ALIGNER_MODEL, "revision": recognizer.revision}, "alignment": settings.to_dict(),
        "dataset_revision": a.dataset_revision, "limit": a.limit, "sources": {s: file_hash(a.features / f"{s}.jsonl") for s in a.splits},
    }
    fp, meta_path = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(), a.output / "annotations.json"
    a.output.mkdir(parents=True, exist_ok=True)
    if meta_path.exists():
        if not a.resume: raise FileExistsError("annotation directory exists; use --resume or a new directory")
        if json.loads(meta_path.read_text())["identity"] != identity:
            raise ValueError("front end, aligner, settings or sources changed: these annotations are stale; use a new directory")
    atomic_json(meta_path, {"identity": identity, "fingerprint": fp, "complete": False})
    (a.output / "raw").mkdir(exist_ok=True)
    phonemes = phonemize_texts([r for s in a.splits for r in rows[s]], a.output / "phonemes.jsonl", log=log, mode=a.mode, rules=a.rules, schema=cfg.schema_version, normalize=a.normalize)
    hashes = {s: {r["text_hash"] for r in rows[s]} for s in a.splits}
    for i, s1 in enumerate(a.splits):
        for s2 in a.splits[i + 1:]:
            if hashes[s1] & hashes[s2]: raise ValueError(f"sentence leakage between {s1} and {s2}")

    raw, voicing = {}, {}
    for s in a.splits:
        journal = a.output / "raw" / f"{s}.jsonl"
        done = {rec["id"]: rec for rec in recover(journal)}
        pending = [r for r in rows[s] if r["id"] not in done]
        log(f"aligning {s}: {len(pending)} pending, {len(done)} done")
        with journal.open("a", encoding="utf-8") as stream:
            for count, r in enumerate(pending, 1):
                item = torch.load(a.features / r["path"], map_location="cpu", weights_only=True)
                voicing[r["id"]] = item["prosody"][:, 1].numpy() > 0.5
                try:
                    if item["mel"].shape[0] != r["frames"]: raise ValueError("frame count differs from the manifest")
                    durs, qc = align_utterance(recognizer, phonemes[r["text_hash"]], item["wave"].numpy(), item["prosody"][:, 1].numpy(), cfg, settings)
                    rec = {"id": r["id"], "ok": True, "durations": durs, "qc": qc}
                except (ValueError, RuntimeError) as err:
                    rec = {"id": r["id"], "ok": False, "reason": f"{type(err).__name__}: {err}"}
                append(stream, rec, sync=count % 200 == 0 or count == len(pending))
                done[r["id"]] = rec
                if count % 500 == 0: log(f"aligned {s} {count}/{len(pending)}")
        raw[s] = done
    del recognizer
    if a.device.startswith("cuda"): torch.cuda.empty_cache()

    chosen, collected = {s: {k: v["durations"] for k, v in raw[s].items() if v["ok"]} for s in a.splits}, {v: defaultdict(list) for v in cfg.speakers}
    for s in a.splits:
        for r in rows[s]:
            if r["id"] not in chosen[s]: continue
            if r["id"] not in voicing:
                voicing[r["id"]] = torch.load(a.features / r["path"], map_location="cpu", weights_only=True)["prosody"][:, 1].numpy() > 0.5
            for kind, vals in boundary_offsets(phonemes[r["text_hash"]].symbols, chosen[s][r["id"]], voicing[r["id"]]).items():
                collected[r["speaker"]][kind].extend(vals)
    probe = {"ctc": {v: summarize_offsets(collected[v]) for v in cfg.speakers}}
    log({"timing_probe": "ctc", **probe["ctc"]})

    summary, phone_frames = {"limits": limits, "timing_probe": probe, "splits": {}}, {v: defaultdict(list) for v in cfg.speakers}
    pause_tokens, pause_nonzero = Counter(), Counter()
    for s in a.splits:
        accepted, rejected = [], []
        for r in rows[s]:
            rec, res = raw[s][r["id"]], phonemes[r["text_hash"]]
            if not rec["ok"]:
                rejected.append({"id": r["id"], "speaker": r["speaker"], "text": r["text"], "reasons": [rec["reason"]]}); continue
            durs = chosen[s][r["id"]]
            entry = {"id": r["id"], "split": s, "speaker": r["speaker"], "text": r["text"], "text_hash": r["text_hash"],
                     "path": r["path"], "frames": r["frames"], "symbols": " ".join(res.symbols), "tokens": list(res.ids),
                     "weight": list(res.weight), "durations": durs, "unknown": list(res.unknown), "qc": rec["qc"],
                     "provenance": {**r.get("provenance", {}), "dataset_revision": a.dataset_revision},
                     "acoustic": cfg.acoustic_fingerprint, "frontend": fp_fe, "mode": a.mode, "annotation": fp}
            if sum(durs) != r["frames"] or len(durs) != len(res.ids): raise RuntimeError(f"durations of {r['id']} do not match its frames/tokens")
            if reasons := gate(entry, limits):
                rejected.append({"id": r["id"], "speaker": r["speaker"], "text": r["text"], "reasons": reasons, "qc": rec["qc"]}); continue
            accepted.append(entry)
            pset = PHONE_SET_V2 if cfg.schema_version == 2 else PHONE_SET
            for sym, nf in zip(res.symbols, durs):
                if sym in pset or sym == UNK: phone_frames[r["speaker"]][sym].append(nf)
                else: pause_tokens[sym] += 1; pause_nonzero[sym] += nf > 0
        atomic_jsonl(a.output / f"{s}.jsonl", accepted); atomic_jsonl(a.output / f"{s}.rejected.jsonl", rejected)
        summary["splits"][s] = {
            "accepted": len(accepted), "rejected": len(rejected),
            "accepted_by_voice": {v: sum(r["speaker"] == v for r in accepted) for v in cfg.speakers},
            "accepted_hours": round(sum(r["frames"] for r in accepted) * cfg.hop / cfg.sample_rate / 3600, 3),
            "rejection_reasons": dict(Counter(reason.split(":")[0] for r in rejected for reason in r["reasons"])),
            "qc_quantiles": {k: quantiles([raw[s][r["id"]]["qc"].get(k) for r in rows[s] if raw[s][r["id"]]["ok"]]) for k in _QC_KEYS},
        }
    summary["phone_duration_frames"] = {
        v: {sym: {"count": len(vals), "mean": round(float(np.mean(vals)), 2), "median": float(np.median(vals)),
                  "one_frame": round(float(np.mean(np.asarray(vals) == 1)), 3)}
            for sym, vals in sorted(tbl.items(), key=lambda kv: -len(kv[1]))}
        for v, tbl in phone_frames.items()
    }
    summary["pause_tokens"] = {sym: {"count": pause_tokens[sym], "with_frames": round(pause_nonzero[sym] / pause_tokens[sym], 4)} for sym in pause_tokens}
    complete = not a.limit and set(a.splits) == set(SPLITS)
    atomic_json(a.output / "summary.json", summary)
    atomic_json(meta_path, {"identity": identity, "fingerprint": fp, "complete": complete, "acoustic_root": str(a.features.resolve()),
                            "limits": limits, "counts": {s: summary["splits"][s]["accepted"] for s in a.splits}})
    log({"complete": complete, "splits": {s: {k: v for k, v in summary["splits"][s].items() if k != "qc_quantiles"} for s in a.splits}})

if __name__ == "__main__": main()
