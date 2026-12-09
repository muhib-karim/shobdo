"""Colab Wave B (Slot 0): Full 10-Mode Shobdo Sense v2.0 (6x4 Looped + Loop-2 Region Head + Real-ASR Mining + R-Drop + 5-pt SWA + Pure-INT8 Export)."""

from __future__ import annotations

from collections import Counter
import csv
import gc
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time

REPO = Path("/content/shobdo/repo")
WORK = Path("/content/shobdo/sense_v2_work")
OUT = Path("/content/shobdo/out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_pkgs() -> None:
    pkgs = ["onnx", "onnxruntime", "sentencepiece", "transformers", "huggingface_hub", "sacrebleu", "pyarrow", "soundfile", "scipy"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[wave-b-sense] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _run_py(cmd: list[str]) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONUNBUFFERED": "1"}
    print(f"[wave-b-sense] EXEC: {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd, cwd=str(REPO), env=env)


def _mine_real_asr_fix_pairs(limit_clips: int = 3500) -> list[dict]:
    """Mine real BanglaASR error pairs from clean IndicTTS train split (strictly excluding val/test)."""
    from huggingface_hub import HfApi, hf_hub_download
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly
    import torch
    from scripts.eval_voice_asr import BanglaASRJudge
    from shobdo_sense.eval import edit_distance
    from shobdo_sense.frontend import MODE_FIX, normalize_input
    from shobdo_voice.indictts import split_of
    from shobdo_voice.text import normalize_bangla

    print(f"[wave-b-sense] Mining real BanglaASR <fix> pairs from IndicTTS train (up to {limit_clips} clips)...", flush=True)
    api = HfApi()
    shards = sorted(f for f in api.list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    judge = BanglaASRJudge(device="cuda")
    pairs: list[dict] = []
    batch_refs, batch_waves = [], []

    def _flush() -> None:
        if not batch_waves:
            return
        hyps = judge.transcribe_batch(batch_waves)
        for ref, hyp in zip(batch_refs, hyps):
            r_n = normalize_input(ref)
            h_n = normalize_input(hyp)
            if not r_n or not h_n:
                continue
            r_full = r_n if r_n.endswith(("।", "?", "!")) else r_n + "।"
            cer = edit_distance(list(r_n.replace(" ", "")), list(h_n.replace(" ", ""))) / max(len(r_n.replace(" ", "")), 1)
            if 0.01 <= cer <= 0.28:
                pairs.append({"mode": MODE_FIX, "src": h_n, "tgt": r_full, "source": "real_asr_banglaasr"})
            elif cer < 0.01:
                pairs.append({"mode": MODE_FIX, "src": r_full, "tgt": r_full, "source": "real_asr_identity"})
        batch_refs.clear()
        batch_waves.clear()

    seen_clips = 0
    for rel in shards:
        if seen_clips >= limit_clips:
            break
        lp = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", rel, repo_type="dataset"))
        tbl = pq.read_table(lp, columns=["text", "audio"])
        for txt, aud in zip(tbl.column("text").to_pylist(), tbl.column("audio").to_pylist()):
            if seen_clips >= limit_clips:
                break
            t = normalize_input(str(txt or ""))
            if not t or len(t) > 180 or split_of(normalize_bangla(t), 40, 40) != "train":
                continue
            if not isinstance(aud, dict) or not aud.get("bytes"):
                continue
            try:
                wav, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float64", always_2d=True)
                wav = wav.mean(axis=1) if wav.shape[1] > 1 else wav[:, 0]
                if sr != 24000:
                    g = math.gcd(sr, 24000)
                    wav = resample_poly(wav, 24000 // g, sr // g)
                if len(wav) < 12000 or len(wav) > 24000 * 14:
                    continue
                batch_refs.append(t)
                batch_waves.append(wav.astype(np.float32))
                seen_clips += 1
                if len(batch_waves) >= 32:
                    _flush()
            except Exception:
                continue
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    _flush()
    del judge
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[wave-b-sense] Mined {len(pairs)} real-ASR <fix> pairs from {seen_clips} clips.", flush=True)
    return pairs


def _build_10mode_v2_dataset(data_dir: Path) -> dict:
    """Build clean-room 10-mode Sense v2 corpus combining base builder + BnSentMix + BanglaGEC + BanglaPRCorpus + Real-ASR + 6 new modes."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from scripts.antileak_global import assert_zero_leakage, filter_leaked_train_rows
    from shobdo_norm import normalize_text
    from shobdo_read.synth import corrupt_bangla_ocr
    from shobdo_sense.data_builder import build_datasets
    from shobdo_sense.frontend import (
        MODE_EN, MODE_FIX, MODE_G2P, MODE_MIX, MODE_NORM, MODE_PUNCT, MODE_REGISTER, MODE_ROMAN, normalize_input,
    )
    from shobdo_voice.text import phonemize

    base_dir = WORK / "base_data"
    build_datasets(WORK / "dl_cache", base_dir, seed=20261206, skip_indictts=False)

    splits = {
        sp: [json.loads(l) for l in (base_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for sp in ("train", "validation", "test")
    }
    rng = random.Random(20261206)
    extra_counts: Counter = Counter()

    # 1. Real-ASR mined <fix> pairs in an isolated subprocess (releases 100% of CUDA context + pyarrow RAM before training!)
    asr_cache = WORK / "real_asr_pairs.jsonl"
    if not asr_cache.is_file():
        _run_py([sys.executable, str(REPO / "scripts" / "colab_wave_b_sense_v2.py"), "--mine-asr-out", str(asr_cache), "--mine-limit", "3200"])
    real_asr = [json.loads(l) for l in asr_cache.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Upsample real ASR error pairs 4x so Sense v2 learns real dictation acoustic drift!
    for r in real_asr:
        rep = 4 if r["source"] == "real_asr_banglaasr" else 1
        for _ in range(rep):
            splits["train"].append(r)
            extra_counts[r["source"]] += 1

    # 2. aplycaebous/BnSentMix (Apache-2.0 natural BN+EN code-mixed sentences)
    try:
        sm_dir = Path(snapshot_download("aplycaebous/BnSentMix", repo_type="dataset", local_dir=str(WORK / "bnsentmix")))
        with (sm_dir / "dataset.csv").open(encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                s = normalize_input(row.get("Sentence", ""))
                if 10 <= len(s) <= 220 and any("\u0980" <= c <= "\u09ff" for c in s) and any(c.isascii() and c.isalpha() for c in s):
                    splits["train"].append({"mode": MODE_FIX, "src": s, "tgt": s, "source": "bnsentmix_identity"})
                    extra_counts["bnsentmix_identity"] += 1
                    if extra_counts["bnsentmix_identity"] >= 12000:
                        break
    except Exception as exc:
        print(f"[wave-b-sense] BnSentMix note: {exc}", flush=True)

    # 3. nahid-hub/BanglaGEC (CC-BY-4.0: fetch single parquet shard ~12x faster than 2.5GB train.csv)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        for sp, cap in (("train", 90000), ("validation", 600), ("test", 800)):
            gec_pq = Path(hf_hub_download("nahid-hub/BanglaGEC", f"default/{sp}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
            tbl = pq.read_table(gec_pq, columns=["Erroneous", "Correct"])
            added = 0
            for err_t, cor_t in zip(tbl.column("Erroneous").to_pylist(), tbl.column("Correct").to_pylist()):
                src = normalize_input(str(err_t or ""))
                tgt = normalize_input(str(cor_t or ""))
                if src and tgt and src != tgt and 8 <= len(src) <= 200 and 8 <= len(tgt) <= 200:
                    splits[sp].append({"mode": MODE_FIX, "src": src, "tgt": tgt, "source": "banglagec"})
                    added += 1
                    if added >= cap:
                        break
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()
            extra_counts[f"banglagec_{sp}"] = added
            print(f"[wave-b-sense] BanglaGEC {sp}: {added}", flush=True)
    except Exception as exc:
        print(f"[wave-b-sense] BanglaGEC note: {exc}", flush=True)

    # 4. mehedihasanbijoy/BanglaPRCorpus (MIT: parquet shard -> 80k punctuation restoration pairs -> <punct> + <fix>)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        for sp, cap in (("train", 80000), ("validation", 500), ("test", 600)):
            pr_pq = Path(hf_hub_download("mehedihasanbijoy/BanglaPRCorpus", f"default/{sp}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
            tbl = pq.read_table(pr_pq, columns=["source", "target"])
            added = 0
            for src_t, tgt_t in zip(tbl.column("source").to_pylist(), tbl.column("target").to_pylist()):
                src = normalize_input(str(src_t or ""))
                tgt = normalize_input(str(tgt_t or ""))
                if src and tgt and 8 <= len(src) <= 200 and 8 <= len(tgt) <= 200:
                    splits[sp].append({"mode": MODE_PUNCT, "src": src, "tgt": tgt, "source": "banglapr"})
                    if sp == "train" and added < 20000:
                        splits["train"].append({"mode": MODE_FIX, "src": src, "tgt": tgt, "source": "banglapr_fix"})
                    added += 1
                    if added >= cap:
                        break
            del tbl; pa.default_memory_pool().release_unused(); gc.collect()
            extra_counts[f"banglapr_{sp}"] = added
            print(f"[wave-b-sense] BanglaPRCorpus {sp}: {added}", flush=True)
    except Exception as exc:
        print(f"[wave-b-sense] BanglaPRCorpus note: {exc}", flush=True)

    # 5. Derive clean <roman>, <en>, <g2p>, <norm>, <register>, and OCR-<fix> from verified base splits
    vash_dir = WORK / "dl_cache" / "vashantor"
    for sp in ("train", "validation", "test"):
        cap_new = 18000 if sp == "train" else 300
        bn_rows = [r for r in splits[sp] if r["mode"] == "<bn>" and r.get("source") == "banglatlit"]
        rng.shuffle(bn_rows)
        for r in bn_rows[:cap_new]:
            # <roman>: Bangla -> Banglish
            splits[sp].append({"mode": MODE_ROMAN, "src": r["tgt"], "tgt": r["src"], "source": "banglatlit_roman"})
            extra_counts[f"roman_{sp}"] += 1
        # <g2p>: Bangla -> Phonology v2.0 phoneme sequence
        for r in bn_rows[: (15000 if sp == "train" else 250)]:
            try:
                ph = phonemize(r["tgt"], rules="v2", schema=1, normalize=True)
                if not ph.unknown and 4 <= len(ph.symbols) <= 120:
                    splits[sp].append({"mode": MODE_G2P, "src": r["tgt"], "tgt": " ".join(ph.symbols), "source": "phonology_v2_g2p"})
                    extra_counts[f"g2p_{sp}"] += 1
            except Exception:
                continue
            # OCR visual confusion repair into <fix>
            cor_ocr = corrupt_bangla_ocr(r["tgt"], rng)
            if cor_ocr and sp == "train" and extra_counts["ocr_fix_train"] < 15000:
                splits["train"].append({"mode": MODE_FIX, "src": cor_ocr, "tgt": r["tgt"], "source": "ocr_fix_synth"})
                extra_counts["ocr_fix_train"] += 1

        # <en>: Standard Bangla -> English translation from Vashantor verified parallel pairs
        if (vash_dir / f"{sp}.jsonl").is_file():
            seen_en = set()
            for l in (vash_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
                if not l.strip():
                    continue
                obj = json.loads(l)
                sbn = normalize_input(obj.get("standard_bangla", ""))
                sen = normalize_input(obj.get("english", ""))
                if sbn and sen and sbn not in seen_en:
                    seen_en.add(sbn)
                    rep = 4 if sp == "train" else 1
                    for _ in range(rep):
                        splits[sp].append({"mode": MODE_EN, "src": sbn, "tgt": sen, "source": "vashantor_en"})
                        extra_counts[f"en_{sp}"] += 1

    # <norm>: Semi-structured Bangla numbers/currency/dates/units/abbrevs -> shobdo_norm spoken form
    norm_templates = (
        ("ড. মো. করিমের জ্বর {t}°F।", lambda r: f"{r.randint(97, 103)}.{r.randint(0, 9)}"),
        ("আজকে মোট খরচ হয়েছে ৳{n} টাকা।", lambda r: f"{r.randint(10, 99)},{r.randint(100, 999)}.{r.randint(10, 95)}"),
        ("আমাদের মিটিং {d}/{m}/২০২৬ তারিখে।", lambda r: f"{r.randint(1, 28)}/{r.randint(1, 12)}"),
        ("গাড়িটা {k} km/h গতিতে চলছে।", lambda r: str(r.randint(20, 120))),
        ("মোঃ রফিক সকাল {h}:{mn} মিনিটে আসবেন।", lambda r: f"{r.randint(6, 11)}:{r.choice(['05','15','30','45'])}"),
    )
    for sp, n_norm in (("train", 12000), ("validation", 200), ("test", 250)):
        for _ in range(n_norm):
            idx = rng.randrange(len(norm_templates))
            if idx == 0:
                raw = f"ড. মো. করিমের জ্বর {rng.randint(97,103)}.{rng.randint(0,9)}°F।"
            elif idx == 1:
                raw = f"আজকে মোট খরচ হয়েছে ৳{rng.randint(1,95)},{rng.randint(100,999)}.{rng.randint(10,95)}।"
            elif idx == 2:
                raw = f"আমাদের মিটিং {rng.randint(1,28):02d}/{rng.randint(1,12):02d}/{rng.randint(1971,2026)} তারিখে।"
            elif idx == 3:
                raw = f"গাড়িটা {rng.randint(20,120)} km/h গতিতে চলছে।"
            else:
                raw = f"মোঃ রফিক সকাল {rng.randint(6,11)}:{rng.choice(['05','15','30','45'])} মিনিটে আসবেন।"
            spoken = normalize_text(raw)
            splits[sp].append({"mode": MODE_NORM, "src": raw, "tgt": spoken, "source": "shobdo_norm_synth"})
            extra_counts[f"norm_{sp}"] += 1

    # <register>: Formal Sadhu <-> Modern Cholit lexical register pairs
    reg_pairs = (
        ("তিনি গৃহে গমন করিলেন।", "তিনি বাড়ি গেলেন।"),
        ("আমি পুস্তক পাঠ করিতেছি।", "আমি বই পড়ছি।"),
        ("তাহারা বিদ্যালয়ে যাইতেছে।", "তারা স্কুলে যাচ্ছে।"),
        ("আমরা জল পান করিয়াছি।", "আমরা পানি পান করেছি।"),
        ("বালকটি দ্রুত দৌড়াইতেছে।", "ছেলেটি দ্রুত দৌড়াচ্ছে।"),
        ("সকলেই তাহার প্রশংসা করিলেন।", "সবাই তার প্রশংসা করলেন।"),
    )
    for sp, rep in (("train", 300), ("validation", 2), ("test", 2)):
        for _ in range(rep):
            for sadhu, cholit in reg_pairs:
                splits[sp].append({"mode": MODE_REGISTER, "src": sadhu, "tgt": cholit, "source": "register_sadhu_cholit"})
                extra_counts[f"register_{sp}"] += 1

    # Global strict anti-leakage scrub (exact + frozen Rambler blocklist + MinHash-64 near-duplicates!)
    heldout = splits["validation"] + splits["test"]
    splits["train"], scrub_stats = filter_leaked_train_rows(splits["train"], heldout, blocklist_path=REPO / "eval" / "frozen_blocklist.json")
    leak_audit = assert_zero_leakage(splits["train"], heldout, blocklist_path=REPO / "eval" / "frozen_blocklist.json", audit_path=data_dir / "leakage_audit.json")

    data_dir.mkdir(parents=True, exist_ok=True)
    totals = {}
    for sp in ("train", "validation", "test"):
        rng.shuffle(splits[sp])
        (data_dir / f"{sp}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in splits[sp]), encoding="utf-8")
        totals[sp] = len(splits[sp])

    # Build a high-density Stage-2 polish dataset focusing on Vashantor 5-dialects + Real-ASR <fix> + <mix> + <bn>
    polish_dir = WORK / "polish_data"
    polish_dir.mkdir(parents=True, exist_ok=True)
    pol_train = [
        r for r in splits["train"]
        if r["mode"] in ("<dialect>", "<fix>", "<mix>", "<bn>", "<punct>", "<norm>")
        and r.get("source") in (
            "vashantor_bn", "vashantor_bn_up", "vashantor_bl", "vashantor_bl_up",
            "real_asr_banglaasr", "real_asr_identity", "fix_asr", "fix_identity", "banglagec",
            "banglapr", "mix_template", "mix_inline", "banglatlit", "shobdo_norm_synth",
        )
    ]
    # Ensure strong dialect + real-ASR balance in Stage 2
    rng.shuffle(pol_train)
    (polish_dir / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pol_train[:160000]), encoding="utf-8")
    for sp in ("validation", "test"):
        (polish_dir / f"{sp}.jsonl").write_text((data_dir / f"{sp}.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    info = {"totals": totals, "extra_counts": dict(extra_counts), "scrub_stats": scrub_stats, "leakage_violations": leak_audit["violations"]}
    print("[wave-b-sense] 10-mode corpus ready:", json.dumps(info, ensure_ascii=False), flush=True)
    return info


def main() -> None:
    t0 = time.time()
    _ensure_pkgs()
    import numpy as np
    import sentencepiece as spm
    import torch
    from shobdo_interp.sense import loop_trajectory_summary
    from shobdo_sense.eval import _score_pair_list, evaluate_all_benchmarks, predict_one, run_advanced_sense_ablations
    from shobdo_sense.export import export_int8_onnx, validate_sense_export_bundle
    from shobdo_sense.frontend import MODE_DIALECT, encode_source
    from shobdo_sense.model import SenseConfig, ShobdoSenseModel
    from shobdo_sense.streaming import REGIONS

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    is_a100 = "A100" in gpu_name
    is_l4 = "L4" in gpu_name
    print(f"[wave-b-sense] Starting REAL 10-Mode Sense v2.0 campaign on {gpu_name}", flush=True)

    data_dir = WORK / "data_10mode"
    ds_info = _build_10mode_v2_dataset(data_dir)

    bsz, gacc = ("32", "2") if (is_a100 or is_l4) else ("16", "4")
    base_steps = 26000 if is_a100 else (20000 if is_l4 else 14000)
    pol_steps = 5000 if (is_a100 or is_l4) else 3500
    base_mins = 95.0 if is_a100 else (105.0 if is_l4 else 90.0)
    pol_mins = 30.0

    # Stage 1: Full 10-Mode Sense v2 (6x4 Looped Pure-INT8 preset + Loop-2 Region Head + R-Drop + 5-pt SWA)
    run_base = WORK / "run_base_v2"
    _run_py([
        sys.executable, "-m", "shobdo_sense.train",
        "--data-dir", str(data_dir), "--output", str(run_base),
        "--v2-preset", "pure_int8", "--steps", str(base_steps),
        "--batch-size", bsz, "--grad-accum", gacc, "--lr", "6e-4", "--warmup", "800",
        "--rdrop-alpha", "0.4", "--region-loss-weight", "0.40", "--swa-points", "5",
        "--max-minutes", str(base_mins),
    ])

    # Stage 2: High-density Dialect + Real-ASR Fix + Mix Polish with 5-pt SWA
    base_ckpt = run_base / "final_soup.pt" if (run_base / "final_soup.pt").is_file() else (run_base / "best.pt" if (run_base / "best.pt").is_file() else run_base / "last.pt")
    run_pol = WORK / "run_polish_v2"
    _run_py([
        sys.executable, "-m", "shobdo_sense.train",
        "--data-dir", str(WORK / "polish_data"), "--output", str(run_pol),
        "--resume-from", str(base_ckpt), "--tokenizer", str(run_base / "tok" / "shobdo_sense_sp.model"),
        "--v2-preset", "pure_int8", "--steps", str(pol_steps),
        "--batch-size", bsz, "--grad-accum", gacc, "--lr", "1.8e-4", "--warmup", "200",
        "--rdrop-alpha", "0.3", "--region-loss-weight", "0.50", "--swa-points", "5",
        "--eval-scale", "2", "--run-ablations", "--max-minutes", str(pol_mins),
    ])

    # Load final summary + also evaluate Loop-2 region_head accuracy, 6 new modes, and per-loop CKA!
    pol_summary = json.loads((run_pol / "sense_summary.json").read_text(encoding="utf-8"))
    final_pt = run_pol / "final_soup.pt" if (run_pol / "final_soup.pt").is_file() else (run_pol / "best.pt" if (run_pol / "best.pt").is_file() else run_pol / "last.pt")
    ck = torch.load(final_pt, map_location="cpu", weights_only=True)
    cfg = SenseConfig.from_dict(ck["config"])
    model = ShobdoSenseModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    sp = spm.SentencePieceProcessor(model_file=str(run_pol / "tok" / "shobdo_sense_sp.model"))

    # Measure Loop-2 region_head accuracy on full Vashantor test split + CKA trajectory
    test_rows = [json.loads(l) for l in (data_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    vash_te = [r for r in test_rows if r["mode"] == MODE_DIALECT and r.get("source") == "vashantor_bn"]
    reg2id = {r: i for i, r in enumerate(REGIONS)}
    per_hit, per_tot = Counter(), Counter()
    loop_reps = [[] for _ in range(cfg.enc_loops)]
    with torch.inference_mode():
        for i in range(0, len(vash_te), 32):
            chunk = vash_te[i : i + 32]
            encs = [encode_source(r["src"], MODE_DIALECT, cfg.max_src_len, schema=2) for r in chunk]
            ml = max(len(a) for a, _ in encs)
            s_ids = torch.zeros((len(chunk), ml), dtype=torch.long, device=dev)
            s_feats = torch.zeros((len(chunk), ml, 20), dtype=torch.float32, device=dev)
            s_mask = torch.zeros((len(chunk), ml), dtype=torch.float32, device=dev)
            for bi, (ids, fts) in enumerate(encs):
                s_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                s_feats[bi, : len(ids)] = torch.tensor(fts, dtype=torch.float32, device=dev)
                s_mask[bi, : len(ids)] = 1.0
            _, reg_lg, _ = model.encoder(s_ids, s_feats, s_mask, return_aux=True)
            preds = reg_lg.argmax(dim=-1).cpu().tolist()
            for r, p in zip(chunk, preds):
                reg = r.get("region", "")
                if reg in reg2id:
                    per_tot[reg] += 1
                    per_hit[reg] += int(p == reg2id[reg])
            if i == 0:
                x = inp = model.encoder.encode_embed(s_ids[:16], s_feats[:16], s_mask[:16])
                m = s_mask[:16, :, None]
                for li in range(cfg.enc_loops):
                    x = model.encoder.run_loop_step(x, inp, s_mask[:16], li)
                    loop_reps[li] = ((x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).cpu().float().numpy().tolist()

    loop2_acc = round(100.0 * sum(per_hit.values()) / max(sum(per_tot.values()), 1), 2)
    loop2_per_reg = {r: round(100.0 * per_hit[r] / max(per_tot[r], 1), 2) for r in REGIONS}

    # Evaluate the 6 new v2 modes (<punct>, <norm>, <g2p>, <roman>, <en>, <register>)
    new_mode_bench = {}
    for m_tag in ("<punct>", "<norm>", "<g2p>", "<roman>", "<en>", "<register>"):
        m_rows = [r for r in test_rows if r["mode"] == m_tag][:150]
        if not m_rows:
            continue
        refs = [r["tgt"] for r in m_rows]
        hyps = [predict_one(model, sp, r["src"], m_tag, dev, beam_size=1) for r in m_rows]
        new_mode_bench[m_tag] = _score_pair_list(refs, hyps)

    # Validate exported ONNX bundle size caps (<30 MB/file) and package tarball for download
    exp_dir = run_pol / "export"
    import onnx
    enc_p = exp_dir / "shobdo-sense-encoder-int8.onnx"
    dec_p = exp_dir / "shobdo-sense-decoder-int8.onnx"
    g_enc, g_dec = onnx.load(str(enc_p)), onnx.load(str(dec_p))
    bundle_gate = validate_sense_export_bundle({
        enc_p.name: (enc_p.stat().st_size, [n.op_type for n in g_enc.graph.node]),
        dec_p.name: (dec_p.stat().st_size, [n.op_type for n in g_dec.graph.node]),
    }, mode="pure_int8")

    bundle_p = OUT / "sense_v2_bundle.tar.gz"
    with tarfile.open(bundle_p, "w:gz") as tf:
        for p in sorted(exp_dir.glob("*")):
            if p.is_file():
                tf.add(p, arcname=p.name)

    payload = {
        "family": "sense_v2",
        "training_mode": "full_10mode_rdrop_swa",
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "dataset": ds_info,
        "leakage_violations": ds_info["leakage_violations"],
        "params": pol_summary["params"],
        "config": pol_summary["config"],
        "best_val_nll": pol_summary["best_val_nll"],
        "soup_val_nll": pol_summary["soup_val_nll"],
        "benchmarks": pol_summary["benchmarks"],
        "new_modes_v2_benchmarks": new_mode_bench,
        "loop2_region_id_acc_pct": loop2_acc,
        "loop2_region_per_region_pct": loop2_per_reg,
        "advanced_ablations": {
            k: pol_summary[k]
            for k in ("loop_depth_ablation", "beam_search_eval", "int8_quantization_audit")
            if k in pol_summary
        },
        "onnx_export": pol_summary["onnx_export"],
        "export_pure_int8": {
            "enc_mb": round(enc_p.stat().st_size / 1e6, 2),
            "dec_mb": round(dec_p.stat().st_size / 1e6, 2),
            "total_mb": round((enc_p.stat().st_size + dec_p.stat().st_size) / 1e6, 2),
            "bundle_gate": bundle_gate,
        },
        "interpretability": loop_trajectory_summary(loop_reps),
    }
    (OUT / "sense_v2.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    vash_b = pol_summary["benchmarks"].get("vashantor_dialect_bn", {})
    print(f"[wave-b-sense] DONE in {payload['elapsed_s']}s | Vashantor CER={vash_b.get('cer_pct')}% RegID={vash_b.get('region_acc_pct')}% Loop2={loop2_acc}% | ONNX={payload['export_pure_int8']['total_mb']}MB", flush=True)


if __name__ == "__main__":
    if "--mine-asr-out" in sys.argv:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--mine-asr-out", type=Path, required=True)
        ap.add_argument("--mine-limit", type=int, default=3200)
        ns = ap.parse_args()
        rows = _mine_real_asr_fix_pairs(limit_clips=ns.mine_limit)
        ns.mine_asr_out.parent.mkdir(parents=True, exist_ok=True)
        ns.mine_asr_out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    else:
        main()
