"""Colab Slot 0 Fast Audit: Untruncated (max_new_tokens=440) Dual-ASR Re-Evaluation of Trained Shobdo Voice v2.0 Safe-INT8 ONNX vs Human Studio Speech."""

from __future__ import annotations

from collections import Counter
import gc
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path("/content/shobdo/repo")
WORK = Path("/content/shobdo/voice_v2_reeval_work")
OUT = Path("/content/shobdo/out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_pkgs() -> None:
    pkgs = ["onnxruntime", "soundfile", "transformers", "huggingface_hub", "scipy", "pyarrow"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[voice-reeval] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _collect_heldout_160(cfg) -> list[dict]:
    """Collect 160 exact held-out test utterances (40/voice: in_female, in_male, bd_female, bd_male) with human waveforms."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scipy.signal import resample_poly
    import soundfile as sf
    import torch
    from shobdo_voice.indictts import split_of
    from shobdo_voice.ingest import is_allowed_subak_row
    from shobdo_voice.prepare import TorchFeatureExtractor
    from shobdo_voice.text import normalize_bangla, phonemize

    by_voice: dict[str, list[dict]] = {v: [] for v in ("in_female", "in_male", "bd_female", "bd_male")}
    seen_ids: set[str] = set()

    # 1. IndicTTS test split (40 in_female + 40 in_male)
    print("[voice-reeval] Downloading SPRINGLab/IndicTTS_Bengali test utterances...", flush=True)
    ind_dir = Path(snapshot_download("SPRINGLab/IndicTTS_Bengali", repo_type="dataset", allow_patterns=["data/*.parquet"], local_dir=str(WORK / "indictts_dl")))
    for shard in sorted((ind_dir / "data").glob("*.parquet")):
        if len(by_voice["in_female"]) >= 40 and len(by_voice["in_male"]) >= 40:
            break
        tbl = pq.read_table(shard)
        for row in tbl.to_pylist():
            if len(by_voice["in_female"]) >= 40 and len(by_voice["in_male"]) >= 40:
                break
            ident = str(row.get("utterance_id") or row.get("filename") or row.get("id") or "").strip()
            text = str(row.get("text") or "").strip()
            if not ident or "/" in ident or ident in seen_ids or not text:
                continue
            idl = ident.lower()
            spk = "in_female" if "female" in idl else ("in_male" if "male" in idl else "in_male")
            if len(by_voice[spk]) >= 40:
                continue
            norm = normalize_bangla(text)
            if split_of(norm, 40, 40) != "test":
                continue
            try:
                ph = phonemize(norm, rules="v2", schema=2, normalize=True)
            except ValueError:
                continue
            if ph.unknown or len(ph) > cfg.max_tokens:
                continue
            rec = row.get("audio")
            if not isinstance(rec, dict) or not rec.get("bytes"):
                continue
            try:
                wave, sr = sf.read(io.BytesIO(rec["bytes"]), dtype="float64", always_2d=True)
                wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
                if sr != cfg.sample_rate:
                    g = math.gcd(sr, cfg.sample_rate)
                    wave = resample_poly(wave, cfg.sample_rate // g, sr // g)
                peak = float(np.abs(wave).max()) if wave.size else 0.0
                if peak < 1e-4 or len(wave) < 0.6 * cfg.sample_rate or math.ceil(len(wave) / cfg.hop) > cfg.max_frames:
                    continue
                wave32 = (0.95 * wave / peak).astype(np.float32)
            except Exception:
                continue
            seen_ids.add(ident)
            by_voice[spk].append({"voice": spk, "text": text, "human_wave": wave32, "origin": "IndicTTS_Bengali"})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    # 2. SUBAK.KO official test shard (40 bd_female + 40 bd_male)
    print("[voice-reeval] Downloading SUST-CSE-Speech/SUBAK.KO test shard...", flush=True)
    api = HfApi()
    te_shards = sorted(f for f in api.list_repo_files("SUST-CSE-Speech/SUBAK.KO", repo_type="dataset") if f.startswith("data/") and "/test-" in f and f.endswith(".parquet"))[:2]
    f0_ext = TorchFeatureExtractor(cfg, device="cuda" if torch.cuda.is_available() else "cpu")
    for rel in te_shards:
        if len(by_voice["bd_female"]) >= 40 and len(by_voice["bd_male"]) >= 40:
            break
        lp = Path(hf_hub_download("SUST-CSE-Speech/SUBAK.KO", rel, repo_type="dataset"))
        tbl = pq.read_table(lp)
        for idx, row in enumerate(tbl.to_pylist()):
            if len(by_voice["bd_female"]) >= 40 and len(by_voice["bd_male"]) >= 40:
                break
            if not is_allowed_subak_row({"path": row.get("file_path", ""), "id": str(idx)}):
                continue
            text = str(row.get("transcription") or row.get("text") or "").strip()
            if not text or len(text) < 8 or len(text) > 160:
                continue
            norm = normalize_bangla(text)
            try:
                ph = phonemize(norm, rules="v2", schema=2, normalize=True)
            except ValueError:
                continue
            if ph.unknown or len(ph) < 6 or len(ph) > cfg.max_tokens:
                continue
            rec = row.get("audio")
            if not isinstance(rec, dict) or not rec.get("bytes"):
                continue
            try:
                wave, sr = sf.read(io.BytesIO(rec["bytes"]), dtype="float64", always_2d=True)
                wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
                if sr != cfg.sample_rate:
                    g = math.gcd(sr, cfg.sample_rate)
                    wave = resample_poly(wave, cfg.sample_rate // g, sr // g)
                dur_s = len(wave) / cfg.sample_rate
                peak = float(np.abs(wave).max()) if wave.size else 0.0
                if peak < 1e-3 or dur_s < 1.2 or dur_s > 11.0 or math.ceil(len(wave) / cfg.hop) > cfg.max_frames:
                    continue
                wave32 = (0.95 * wave / peak).astype(np.float32)
                feat = f0_ext.extract(wave32)
                pros = feat["prosody"].numpy()
                voiced = pros[:, 1] > 0.5
                if int(voiced.sum()) < 25:
                    continue
                med_f0 = float(np.median(cfg.pitch_reference_hz * np.exp(pros[voiced, 0])))
                spk = "bd_female" if med_f0 >= 168.0 else "bd_male"
                if len(by_voice[spk]) >= 40:
                    continue
            except Exception:
                continue
            by_voice[spk].append({"voice": spk, "text": text, "human_wave": wave32, "origin": "SUBAK.KO"})
        del tbl; pa.default_memory_pool().release_unused(); gc.collect()

    del f0_ext
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rows = [r for v in ("in_female", "in_male", "bd_female", "bd_male") for r in by_voice[v]]
    print("[voice-reeval] Collected held-out rows:", dict(Counter(r["voice"] for r in rows)), flush=True)
    return rows


def _score_by_voice(refs: list[str], voices: list[str], hyps: list[str]) -> dict:
    from scripts.eval_voice_asr import score_transcripts

    by_voice = {
        v: score_transcripts([r for r, sp in zip(refs, voices) if sp == v], [h for h, sp in zip(hyps, voices) if sp == v])
        for v in sorted(set(voices))
    }
    bn_in_refs = [r for r, sp in zip(refs, voices) if sp.startswith("in_")]
    bn_in_hyps = [h for h, sp in zip(hyps, voices) if sp.startswith("in_")]
    bn_bd_refs = [r for r, sp in zip(refs, voices) if sp.startswith("bd_")]
    bn_bd_hyps = [h for h, sp in zip(hyps, voices) if sp.startswith("bd_")]
    replacement_char_count = sum(h.count("\ufffd") for h in hyps)
    return {
        "overall": score_transcripts(refs, hyps),
        "by_locale": {
            "bn-IN": score_transcripts(bn_in_refs, bn_in_hyps) if bn_in_refs else {},
            "bn-BD": score_transcripts(bn_bd_refs, bn_bd_hyps) if bn_bd_refs else {},
        },
        "by_voice": by_voice,
        "utf8_replacement_chars": replacement_char_count,
        "sample_transcripts": [
            {"voice": v, "ref": r, "hyp": h}
            for v in ("in_female", "in_male", "bd_female", "bd_male")
            for sp, r, h in [next((x for x in zip(voices, refs, hyps) if x[0] == v), (v, "", ""))]
        ],
    }


def main() -> None:
    t0 = time.time()
    _ensure_pkgs()
    import numpy as np
    import torch
    from scripts.eval_voice_asr import BanglaASRJudge
    from shobdo import VoiceONNX
    from shobdo_voice.model import Config

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    cfg = Config(
        schema_version=2,
        vocab_size=67,
        speakers=("in_female", "in_male", "bd_female", "bd_male"),
        locales=("bn-IN", "bn-BD", "en-US"),
        speaker_locales=(0, 0, 1, 1),
        speaker_f0_hz=(210.0, 120.0, 215.0, 125.0),
        speaker_film_dim=64,
        num_languages=2,
    )
    rows = _collect_heldout_160(cfg)
    refs = [r["text"] for r in rows]
    voices = [r["voice"] for r in rows]
    human_waves = [r["human_wave"] for r in rows]

    # Synthesize with trained Voice v2.0 Safe-INT8 ONNX models
    models = {
        "lite_v2_safe_int8": REPO / "web" / "models" / "shobdo-voice-v2-lite-int8.onnx",
        "pro_a_safe_int8": REPO / "web" / "models" / "shobdo-voice-v2-pro-int8.onnx",
    }
    synth_waves: dict[str, list[np.ndarray]] = {}
    rtf_1t: dict[str, float] = {}
    for key, onnx_path in models.items():
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing trained ONNX: {onnx_path}")
        eng = VoiceONNX(onnx_path, threads=1)
        waves = []
        t_syn = time.perf_counter()
        total_audio_s = 0.0
        for r in rows:
            pcm, sr = eng.speak(r["text"], voice=r["voice"], speed=1.0, normalize=True)
            arr = np.asarray(pcm, dtype=np.float32)
            waves.append(arr)
            total_audio_s += len(arr) / float(sr)
        dt = max(time.perf_counter() - t_syn, 1e-6)
        synth_waves[key] = waves
        rtf_1t[key] = round(total_audio_s / dt, 2)
        print(f"[voice-reeval] Synthesized {len(waves)} clips with {key} ({onnx_path.stat().st_size/1e6:.2f} MB) at {rtf_1t[key]}x 1T CPU RT", flush=True)

    # Primary untruncated BanglaASR (max_new_tokens=440!)
    print("[voice-reeval] Running UNTRUNCATED BanglaASR (max_new_tokens=440) across Human + Lite v2 + Pro-A SF+...", flush=True)
    judge_bn = BanglaASRJudge(device=device)
    bn_human = _score_by_voice(refs, voices, judge_bn.transcribe_batch(human_waves, batch_size=16, max_new_tokens=440))
    bn_lite = _score_by_voice(refs, voices, judge_bn.transcribe_batch(synth_waves["lite_v2_safe_int8"], batch_size=16, max_new_tokens=440))
    bn_pro = _score_by_voice(refs, voices, judge_bn.transcribe_batch(synth_waves["pro_a_safe_int8"], batch_size=16, max_new_tokens=440))
    del judge_bn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Secondary untruncated Whisper-large-v3-turbo (max_new_tokens=440!)
    print("[voice-reeval] Running UNTRUNCATED whisper-large-v3-turbo (max_new_tokens=440)...", flush=True)
    judge_wh = BanglaASRJudge(device=device, model_name="openai/whisper-large-v3-turbo")
    wh_kwargs = {"language": "bn", "task": "transcribe", "max_new_tokens": 440}
    wh_human = _score_by_voice(refs, voices, judge_wh.transcribe_batch(human_waves, batch_size=16, **wh_kwargs))
    wh_lite = _score_by_voice(refs, voices, judge_wh.transcribe_batch(synth_waves["lite_v2_safe_int8"], batch_size=16, **wh_kwargs))
    wh_pro = _score_by_voice(refs, voices, judge_wh.transcribe_batch(synth_waves["pro_a_safe_int8"], batch_size=16, **wh_kwargs))
    del judge_wh
    gc.collect()

    report = {
        "family": "voice_v2_untruncated_reeval",
        "gpu": gpu_name,
        "max_new_tokens": 440,
        "n_sentences": len(rows),
        "elapsed_s": round(time.time() - t0, 1),
        "cpu_1t_rtf": rtf_1t,
        "bangla_asr_untruncated": {
            "human_studio_ref": bn_human,
            "lite_v2_safe_int8": bn_lite,
            "pro_a_safe_int8": bn_pro,
        },
        "whisper_turbo_untruncated": {
            "human_studio_ref": wh_human,
            "lite_v2_safe_int8": wh_lite,
            "pro_a_safe_int8": wh_pro,
        },
    }
    out_p = OUT / "voice_v2_reeval.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[voice-reeval] DONE! Summary:", json.dumps({
        "bangla_asr_human_overall": bn_human["overall"]["per_pct"],
        "bangla_asr_human_bd": bn_human["by_locale"]["bn-BD"].get("per_pct"),
        "bangla_asr_lite_overall": bn_lite["overall"]["per_pct"],
        "bangla_asr_lite_bd": bn_lite["by_locale"]["bn-BD"].get("per_pct"),
        "bangla_asr_lite_in": bn_lite["by_locale"]["bn-IN"].get("per_pct"),
        "bangla_asr_pro_overall": bn_pro["overall"]["per_pct"],
        "bangla_asr_pro_bd": bn_pro["by_locale"]["bn-BD"].get("per_pct"),
        "bangla_asr_pro_in": bn_pro["by_locale"]["bn-IN"].get("per_pct"),
        "utf8_trunc_chars": [bn_human["utf8_replacement_chars"], bn_lite["utf8_replacement_chars"], bn_pro["utf8_replacement_chars"]],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
