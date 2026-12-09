"""Shared utilities for Shobdo Voice Colab pipelines and interpretability suites."""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np

ROOT = Path("/content/shobdo")
REPO = ROOT / "repo"

DEFAULT_BENCH_TEXTS = (
    "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।",
    "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
    "বাড়ি থেকে বারি আনতে গিয়ে কাঁটা ফুটে গেল।",
    "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
)
BASE_CONTRAST_PAIRS = (
    ("ট vs ত (w vs t)", "w", "t"), ("ড vs দ (q vs d)", "q", "d"),
    ("ড় vs র (R vs r)", "R", "r"), ("ড় vs ড (R vs q)", "R", "q"),
    ("আঁ vs আ (a~ vs a)", "a~", "a"), ("অঁ vs অ (O~ vs O)", "O~", "O"),
    ("অ vs ও (O vs o)", "O", "o"), ("এ vs অ্যা (e vs E)", "e", "E"),
)
EXTREME_CONTRAST_PAIRS = (
    *BASE_CONTRAST_PAIRS[:6],
    ("ইঁ vs ই (i~ vs i)", "i~", "i"), ("উঁ vs উ (u~ vs u)", "u~", "u"),
    *BASE_CONTRAST_PAIRS[6:],
)


def run_cmd(cmd: list, label: str, repo: Path = REPO, verbose: bool = True, heartbeat_s: float = 45.0) -> float:
    t0 = time.time()
    env = {**os.environ, "PYTHONPATH": str(repo), "PYTHONUNBUFFERED": "1"}
    print(f"\n=== [{label}]" + (f" {' '.join(map(str, cmd))}" if verbose else "") + " ===", flush=True)
    stop_ev = threading.Event()

    def _hb():
        while not stop_ev.wait(heartbeat_s):
            print(json.dumps({"event": "heartbeat", "label": label, "elapsed_s": round(time.time() - t0, 1)}), flush=True)

    th = threading.Thread(target=_hb, daemon=True)
    th.start()
    try:
        subprocess.check_call([str(x) for x in cmd], env=env, cwd=str(repo))
    finally:
        stop_ev.set()
    dt = time.time() - t0
    print(f"=== [{label}] DONE in {dt:.1f}s ===", flush=True)
    return dt


def compute_effective_rank(mat: np.ndarray) -> tuple[float, float, int]:
    """Roy-Vetterli spectral entropy effective rank of a 2D weight tensor."""
    m = mat.reshape(mat.shape[0], -1).astype(np.float64)
    max_r = int(min(m.shape))
    if max_r < 2:
        return 100.0, max_r, max_r
    s = np.linalg.svd(m, compute_uv=False)
    s = s[s > 1e-12]
    if not len(s):
        return 0.0, 0, max_r
    p = s / s.sum()
    erank = float(math.exp(-float(np.sum(p * np.log(p)))))
    return round(100.0 * erank / max_r, 1), round(erank, 1), max_r


def compute_2d_pca(embeddings: np.ndarray) -> np.ndarray:
    x = embeddings.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    proj = x @ vt[:2].T
    return proj / np.maximum(np.abs(proj).max(axis=0, keepdims=True), 1e-6)


def harmonic_ripple_db(wave: np.ndarray, sr: int = 24000) -> dict:
    """Measure spectral comb ripple depth (dB) across 4 frequency bands."""
    n_fft, hop = 1024, 256
    if len(wave) < n_fft:
        return {}
    win = np.hanning(n_fft)
    frames = [
        20.0 * np.log10(np.abs(np.fft.rfft(seg)) + 1e-6)
        for start in range(0, len(wave) - n_fft, hop)
        if np.sqrt(np.mean((seg := wave[start:start + n_fft] * win) ** 2)) >= 0.005
    ]
    if not frames:
        return {}
    spec, freqs, kernel = np.stack(frames), np.fft.rfftfreq(n_fft, 1.0 / sr), np.ones(5) / 5.0
    out = {}
    for label, lo, hi in (("0.1-1kHz", 100, 1000), ("1-2.5kHz", 1000, 2500), ("2.5-5kHz", 2500, 5000), ("5-9kHz", 5000, 9000)):
        sub = spec[:, (freqs >= lo) & (freqs < hi)]
        if sub.shape[1] >= 6:
            diffs = [float(np.percentile(np.abs(row - np.convolve(row, kernel, mode="same")), 90)) for row in sub]
            out[label] = round(float(np.mean(diffs)), 2)
    return out


def bench_onnx_cpu_1t(onnx_path: Path, bench_texts: tuple[str, ...] = DEFAULT_BENCH_TEXTS, warmup: bool = True) -> dict:
    import onnxruntime as ort
    from shobdo_voice.text import phonemize

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    def _feed(txt: str) -> dict:
        ph = phonemize(txt)
        return {
            "tokens": np.array([ph.ids], dtype=np.int64), "weight": np.array([ph.weight], dtype=np.int64),
            "voice": np.array([0], dtype=np.int64), "speed": np.array([1.0], dtype=np.float32),
            "pitch_shift": np.array([0.0], dtype=np.float32), "pitch_range": np.array([1.0], dtype=np.float32),
        }

    if warmup:
        sess.run(None, _feed(bench_texts[0]))
    total_audio_s = total_wall_s = 0.0
    for txt in bench_texts:
        feed = _feed(txt)
        t0 = time.perf_counter()
        audio, _ = sess.run(None, feed)
        total_wall_s += time.perf_counter() - t0
        total_audio_s += audio.shape[-1] / 24000.0
    return {
        "file": onnx_path.name, "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "cpu_1t_realtime_factor": round(total_audio_s / max(total_wall_s, 1e-6), 1),
        "bench_audio_s": round(total_audio_s, 2), "bench_wall_s": round(total_wall_s, 3),
    }


def write_step0_inference(start_ckpt: Path, out_path: Path) -> None:
    import torch
    from shobdo_voice.config import CHECKPOINT_FORMAT
    from shobdo_voice.text import frontend_fingerprint, frontend_identity

    s0 = torch.load(start_ckpt, map_location="cpu", weights_only=True)
    torch.save({
        "format_version": CHECKPOINT_FORMAT, "config": s0["config"], "step": 0,
        "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()}, "annotation": "step0",
        "model": {k.removeprefix("model."): v for k, v in s0["system"].items() if k.startswith("model.")},
    }, out_path)


def build_swa_inference(ckpt_paths: list[Path], weights: list[float], out_path: Path) -> None:
    """Average model weights across cosine-tail checkpoints into an inference checkpoint."""
    import torch
    from shobdo_voice.config import CHECKPOINT_FORMAT
    from shobdo_voice.text import frontend_fingerprint, frontend_identity

    loaded = [torch.load(p, map_location="cpu", weights_only=True) for p in ckpt_paths]
    dicts = [{k.removeprefix("model."): v for k, v in st["system"].items() if k.startswith("model.")} for st in loaded]
    avg = {
        k: (sum(w * d[k].float() for w, d in zip(weights, dicts)).to(dicts[0][k].dtype)
            if dicts[0][k].is_floating_point() else dicts[-1][k])
        for k in dicts[0]
    }
    last = loaded[-1]
    torch.save({
        "format_version": CHECKPOINT_FORMAT, "config": last["config"], "step": last["step"],
        "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()},
        "annotation": last.get("annotation"), "model": avg,
    }, out_path)
    print(f"Wrote {len(ckpt_paths)}-point SWA inference checkpoint -> {out_path}", flush=True)


def prepare_dataset_and_align(out_dir: Path, summary: dict, root: Path = ROOT, repo: Path = REPO) -> tuple[Path, Path]:
    raw_dir, feat_dir = out_dir / "indictts24", out_dir / "features"
    if not (raw_dir / "indictts.json").exists():
        shards = sorted((root / "indictts" / "data").glob("*.parquet"))
        summary["timings_s"]["import"] = run_cmd(
            [sys.executable, "-m", "shobdo_voice.indictts", "--inputs", *shards, "--output", raw_dir,
             "--validation-permille", "40", "--test-permille", "40"], "import_indictts", repo)
    summary["import"] = json.loads((raw_dir / "indictts.json").read_text())

    for split in ("validation", "test", "train"):
        mp = feat_dir / f"{split}.preparation.json"
        if not mp.exists() or not json.loads(mp.read_text()).get("complete"):
            summary["timings_s"][f"prepare_{split}"] = run_cmd(
                [sys.executable, "-m", "shobdo_voice.prepare", "--inputs", raw_dir / f"{split}.jsonl",
                 "--split", split, "--output", feat_dir, "--device", "cuda", "--resume"], f"prepare_{split}", repo)

    for mode, name in (("phonological", "ann_phon"), ("naive", "ann_naive")):
        ann_dir = out_dir / name
        mp = ann_dir / "annotations.json"
        if not mp.exists() or not json.loads(mp.read_text()).get("complete"):
            summary["timings_s"][f"annotate_{mode}"] = run_cmd(
                [sys.executable, "-m", "shobdo_voice.annotate", "--features", feat_dir, "--output", ann_dir,
                 "--dataset-revision", "indictts_bengali_ccby4", "--device", "cuda", "--mode", mode, "--resume"],
                f"annotate_{mode}", repo)
        ann_meta = json.loads(mp.read_text())
        summary[f"alignment_{mode}"] = ann_meta.get("summary") or ann_meta
    return raw_dir, feat_dir


def run_asr_eval_jobs(eval_dir: Path, test_manifest: Path, feat_dir: Path, jobs: list[tuple], limit: int, repo: Path = REPO) -> dict:
    eval_dir.mkdir(exist_ok=True)
    out = {}
    for name, ckpt, plain_flag, mode in jobs:
        out_json = eval_dir / f"{name}.json"
        cmd = [sys.executable, str(repo / "scripts" / "eval_voice_asr.py"),
               "--test-manifest", test_manifest, "--acoustic-root", feat_dir,
               "--mode", mode, "--limit", str(limit), "--device", "cuda", "--output", out_json]
        if ckpt is not None:
            cmd += ["--checkpoint", ckpt]
        if plain_flag:
            cmd.append("--plain")
        run_cmd(cmd, f"asr_eval_{name}", repo)
        out[name] = json.loads(out_json.read_text())
    return out


def render_showcase_wavs(samples_dir: Path, specs: list[tuple]) -> None:
    import soundfile as sf
    from shobdo_voice.infer import speak
    from shobdo_voice.model import Polish

    samples_dir.mkdir(exist_ok=True)
    for stem, mod, voice, txt, use_polish in specs:
        wav, _, _ = speak(mod, txt, voice, polish=Polish() if use_polish else None)
        sf.write(samples_dir / f"{stem}.wav", wav.numpy(), 24000, subtype="PCM_16")


def run_dual_asr_whisper_turbo(test_manifest: Path, feat_dir: Path, systems: list[tuple[str, Path]], per_speaker: int = 20) -> dict | None:
    import torch
    try:
        from scipy.signal import resample_poly
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from scripts.eval_voice_asr import score_transcripts
        from shobdo_voice.infer import load_model, speak
        from shobdo_voice.model import Polish

        all_test = [json.loads(l) for l in test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        probe = [r for r in all_test if r["speaker"] == "female"][:per_speaker] + [r for r in all_test if r["speaker"] == "male"][:per_speaker]
        refs = [r["text"] for r in probe]
        w_proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
        w_mod = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float16).to("cuda").eval()

        def transcribe(waves_24k: list[np.ndarray]) -> list[str]:
            w16 = [resample_poly(w.astype(np.float64), 2, 3).astype(np.float32) for w in waves_24k]
            txts = []
            for i in range(0, len(w16), 8):
                feats = w_proc(w16[i:i + 8], sampling_rate=16000, return_tensors="pt").input_features.to("cuda", dtype=torch.float16)
                with torch.inference_mode():
                    ids = w_mod.generate(feats, language="bn", task="transcribe", max_new_tokens=160)
                txts.extend(w_proc.batch_decode(ids, skip_special_tokens=True))
            return txts

        human_w = [torch.load(feat_dir / r["path"], map_location="cpu", weights_only=True)["wave"].numpy() for r in probe]
        res = {"human_recordings": score_transcripts(refs, transcribe(human_w))}
        for name, ckpt in systems:
            mod = load_model(ckpt, "cuda")
            waves = [speak(mod, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in probe]
            res[name] = score_transcripts(refs, transcribe(waves))
        return res
    except Exception as exc:
        print(f"[WARN] Secondary whisper-large-v3-turbo check skipped: {exc}", flush=True)
        return None


@contextmanager
def _mute_modules(mods: list):
    import torch
    saved = []
    with torch.no_grad():
        for m in mods:
            saved.append((m.weight.clone(), m.bias.clone()))
            m.weight.zero_()
            m.bias.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for m, (w, b) in zip(mods, saved):
                m.weight.copy_(w)
                m.bias.copy_(b)


def run_interpretability(
    ckpt_best: Path, ckpt_step0: Path, test_manifest: Path, out_json: Path,
    device: str = "cuda", include_layer_sweep: bool = False,
    contrast_pairs: tuple = BASE_CONTRAST_PAIRS, repo: Path = REPO,
) -> dict:
    import torch
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from scripts.eval_voice_asr import BanglaASRJudge, score_transcripts
    from shobdo_voice.infer import load_model, speak
    from shobdo_voice.model import Polish
    from shobdo_voice.text import NASAL_VOWELS, ORAL_VOWELS, SYMBOLS, SYMBOL_TO_ID

    model = load_model(ckpt_best, "cpu")
    emb_tr = model.tokens.weight.detach().numpy()
    emb_s0 = torch.load(ckpt_step0, map_location="cpu", weights_only=True)["model"]["tokens.weight"].detach().numpy()

    pca_xy = compute_2d_pca(emb_tr)
    points = [
        {
            "symbol": sym,
            "group": "special" if i < 10 else ("oral_vowel" if sym in ORAL_VOWELS else "nasal_vowel" if sym in NASAL_VOWELS else "retroflex" if sym in ("w", "q", "R") else "consonant"),
            "x": round(float(pca_xy[i, 0]), 4), "y": round(float(pca_xy[i, 1]), 4),
        }
        for i, sym in enumerate(SYMBOLS)
    ]
    pair_distances = [
        {"pair": lbl, "step0_l2": round(float(np.linalg.norm(emb_s0[SYMBOL_TO_ID[a]] - emb_s0[SYMBOL_TO_ID[b]])), 3),
         "trained_l2": round(float(np.linalg.norm(emb_tr[SYMBOL_TO_ID[a]] - emb_tr[SYMBOL_TO_ID[b]])), 3)}
        for lbl, a, b in contrast_pairs
    ]
    anatomy = [
        {"name": n, "shape": list(p.shape), "params": int(p.numel()), "effective_rank": er, "max_rank": mr, "rank_pct": pct}
        for n, p in model.named_parameters()
        if p.ndim >= 2 and p.numel() >= 4096 and (pct := (res := compute_effective_rank(p.detach().numpy()))[0]) is not None
        and (er := res[1]) is not None and (mr := res[2]) is not None
    ]

    all_test = [json.loads(l) for l in test_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    probe_rows = [r for r in all_test if r["speaker"] == "female"][:20] + [r for r in all_test if r["speaker"] == "male"][:20]
    refs, model_gpu, judge = [r["text"] for r in probe_rows], load_model(ckpt_best, device), BanglaASRJudge(device)

    def eval_probe() -> dict:
        waves = [speak(model_gpu, r["text"], r["speaker"], polish=Polish())[0].numpy() for r in probe_rows]
        sc = score_transcripts(refs, judge.transcribe_batch(waves))
        return {"per_pct": sc["per_pct"], "cer_pct": sc["cer_pct"], "wer_pct": sc["wer_pct"]}

    score_full = eval_probe()
    with _mute_modules([b.attention.out for b in model_gpu.acoustic_stack.blocks]):
        score_no_ac_attn = eval_probe()
    with _mute_modules([b.project for b in model_gpu.acoustic_stack.blocks[:3]]):
        score_no_ac_ffn = eval_probe()

    layer_sweep = []
    if include_layer_sweep:
        for sname, blocks in (("Encoder", model_gpu.encoder.blocks), ("Prosody", model_gpu.prosody_stack.blocks), ("Acoustic", model_gpu.acoustic_stack.blocks)):
            for bi, blk in enumerate(blocks):
                with _mute_modules([blk.attention.out]):
                    sc_a = eval_probe()
                with _mute_modules([blk.project]):
                    sc_f = eval_probe()
                entry = {
                    "stack": sname, "block": bi, "label": f"{sname} {bi}",
                    "attn_mute_per_pct": sc_a["per_pct"], "attn_delta_per": round(sc_a["per_pct"] - score_full["per_pct"], 2),
                    "ffn_mute_per_pct": sc_f["per_pct"], "ffn_delta_per": round(sc_f["per_pct"] - score_full["per_pct"], 2),
                }
                layer_sweep.append(entry)
                print("  Lesion", entry["label"], f"Attn dPER={entry['attn_delta_per']:+.2f}% | FFN dPER={entry['ffn_delta_per']:+.2f}%", flush=True)

    sib = "শান্তি, শিক্ষা, শাসন, শেষ, শিশু, শস্য ও স্বাধীন দেশের মানুষ।"
    ripple = {
        "sentence": sib,
        "raw_db": harmonic_ripple_db(speak(model_gpu, sib, "female", polish=None)[0].numpy()),
        "polished_db": harmonic_ripple_db(speak(model_gpu, sib, "female", polish=Polish())[0].numpy()),
    }
    ac_attn_params = sum(
        b.attention.qkv.weight.numel() + b.attention.qkv.bias.numel() + b.attention.out.weight.numel() + b.attention.out.bias.numel()
        for b in model.acoustic_stack.blocks
    )
    total_params = sum(p.numel() for p in model.parameters())
    payload = {
        "total_params": int(total_params), "acoustic_attention_params": int(ac_attn_params),
        "acoustic_attention_pct": round(100.0 * ac_attn_params / total_params, 1),
        "phoneme_pca": points, "articulatory_distances": pair_distances, "weight_anatomy": anatomy,
        "lesion_paradox": {
            "n_sentences": len(probe_rows), "full_v02": score_full,
            "mute_all_5_acoustic_attentions": score_no_ac_attn, "mute_acoustic_1_to_3_conv_ffn": score_no_ac_ffn,
        },
        **({"layer_lesion_sweep": layer_sweep} if include_layer_sweep else {}),
        "polish_ripple": ripple,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Interpretability saved:", out_json, flush=True)
    return payload
