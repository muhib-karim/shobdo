"""Colab L4 Wave Runner (Slot 0): Phonology v2.0 real IndicTTS alignment lift + Voice v2.0 PyTorch/Safe-INT8/Pro-A/B & Interp."""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path("/content/shobdo/repo")
OUT = Path("/content/shobdo/out")
OUT.mkdir(parents=True, exist_ok=True)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _ensure_pkgs() -> None:
    pkgs = ["onnx", "onnxruntime", "soundfile", "datasets", "transformers", "huggingface_hub", "scipy"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[slot0] Installing {missing}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def run_phonology_v2_alignment_benchmark(limit: int = 240) -> dict:
    """Measure real wav2vec2 CTC alignment yield on SPRINGLab/IndicTTS_Bengali: v0.2 (rules=v1) vs v2.0 (rules=v2 + shobdo_norm)."""
    from huggingface_hub import HfApi, hf_hub_download
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly
    from bench.metrics_core import paired_bootstrap_ci
    from shobdo_voice.align import AlignmentSettings, PhoneRecognizer, align_utterance
    from shobdo_voice.config import Config
    from shobdo_voice.text import phonemize

    print(f"[slot0] Discovering SPRINGLab/IndicTTS_Bengali parquet shards for {limit}-clip alignment benchmark...", flush=True)
    repo_files = HfApi().list_repo_files("SPRINGLab/IndicTTS_Bengali", repo_type="dataset")
    pq_files = sorted(f for f in repo_files if f.endswith(".parquet"))
    if not pq_files:
        raise RuntimeError(f"No parquet shards found in SPRINGLab/IndicTTS_Bengali (files={repo_files[:10]})")
    print(f"[slot0] Downloading shard {pq_files[0]}...", flush=True)
    shard = Path(hf_hub_download("SPRINGLab/IndicTTS_Bengali", pq_files[0], repo_type="dataset"))
    tbl = pq.read_table(shard, columns=["text", "audio"]).slice(0, limit)
    texts = tbl.column("text").to_pylist()
    audios = tbl.column("audio").to_pylist()

    rec = PhoneRecognizer(device="cuda")
    cfg = Config()
    s_v1 = AlignmentSettings(min_pause_frames=7)
    s_v2 = AlignmentSettings(min_pause_frames=5)

    def _eval_row(txt: str, wav_bytes: bytes, rules: str, normalize: bool, settings: AlignmentSettings) -> tuple[bool, float]:
        try:
            ph = phonemize(txt, mode="phonological", rules=rules, schema=1, normalize=normalize)
            if ph.unknown or len(ph) > cfg.max_tokens:
                return False, 0.0
            wave, sr = sf.read(io.BytesIO(wav_bytes), dtype="float64", always_2d=True)
            wave = wave.mean(axis=1) if wave.shape[1] > 1 else wave[:, 0]
            if sr != cfg.sample_rate:
                g = math.gcd(sr, cfg.sample_rate)
                wave = resample_poly(wave, cfg.sample_rate // g, sr // g)
            n_frames = len(wave) // cfg.hop
            if n_frames < 12 or n_frames > cfg.max_frames:
                return False, 0.0
            wave = wave[: n_frames * cfg.hop].astype(np.float32)
            # Energy-proxy voiced mask for consistent v1 vs v2 alignment comparison
            rms = np.sqrt(np.mean(wave.reshape(n_frames, cfg.hop) ** 2, axis=1) + 1e-12)
            voiced = (rms > np.percentile(rms, 20)).astype(np.float32)
            _, qc = align_utterance(rec, ph, wave, voiced, cfg, settings)
            ok = (qc["weak_phone_fraction"] <= 0.25 and qc["token_probability_mean"] >= 0.50 and qc["max_phone_frames"] <= 70)
            return ok, float(qc["token_probability_mean"])
        except Exception:
            return False, 0.0

    v1_ok, v2_ok, v1_p, v2_p = [], [], [], []
    for idx, (txt, aud) in enumerate(zip(texts, audios)):
        if not txt or not isinstance(aud, dict) or not aud.get("bytes"):
            continue
        ok1, p1 = _eval_row(txt, aud["bytes"], "v1", False, s_v1)
        ok2, p2 = _eval_row(txt, aud["bytes"], "v2", True, s_v2)
        v1_ok.append(1.0 if ok1 else 0.0)
        v2_ok.append(1.0 if ok2 else 0.0)
        v1_p.append(p1)
        v2_p.append(p2)
        if (idx + 1) % 60 == 0:
            print(f"[slot0] Align progress {idx+1}/{len(texts)}: v1={100*sum(v1_ok)/len(v1_ok):.1f}% v2={100*sum(v2_ok)/len(v2_ok):.1f}%", flush=True)

    ci_yield = paired_bootstrap_ci([100.0 * x for x in v2_ok], [100.0 * x for x in v1_ok], n_resamples=1000, seed=42)
    ci_prob = paired_bootstrap_ci(v2_p, v1_p, n_resamples=1000, seed=42)
    return {
        "n_clips": len(v1_ok),
        "v1_accept_pct": round(100.0 * sum(v1_ok) / max(len(v1_ok), 1), 2),
        "v2_accept_pct": round(100.0 * sum(v2_ok) / max(len(v2_ok), 1), 2),
        "yield_lift_pct_ci": ci_yield,
        "mean_token_prob_ci": ci_prob,
    }


def run_voice_v2_train_export_and_interp() -> dict:
    """Real L4 GPU verification & canary training for Voice v2 Lite, Pro-A SF+, Pro-B Matcha-Lite, and Safe-INT8 export."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from shobdo_interp.voice import summarize_voice_weights
    from shobdo_voice.config import Config
    from shobdo_voice.export import export as export_voice_onnx
    from shobdo_voice.losses import ArticulatoryMarginLoss, FlapTransientLoss, NasalBandLoss, SpectralLoss
    from shobdo_voice.model import Polish, ShobdoVoice
    from shobdo_voice.pro_flow import MatchaLiteVocos
    from shobdo_voice.quantize import quantize_safe_int8
    from shobdo_voice.text import SYMBOL_TO_ID_V2, phonemize

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261206)

    # 1. Lite v2 (67-sym bilingual, acoustic_attention=False, speaker FiLM, flap gate)
    cfg_lite = Config(
        schema_version=2, vocab_size=67, acoustic_attention=False,
        speakers=("bd_female_01", "bd_male_01", "in_female_01", "in_male_01"),
        locales=("bn-BD", "bn-IN", "en-US"), speaker_locales=(0, 0, 1, 1),
        speaker_f0_hz=(215.0, 125.0, 210.0, 120.0), speaker_film_dim=64, num_languages=2,
    )
    m_lite = ShobdoVoice(cfg_lite).to(device)
    n_lite = sum(p.numel() for p in m_lite.parameters())

    # 2. Pro-A SF+ (ExcitationResNet + 8-band aperiodicity)
    cfg_pro_a = Config(
        schema_version=2, vocab_size=67, acoustic_attention=True,
        speakers=("bd_female_01", "bd_male_01", "in_female_01", "in_male_01"),
        locales=("bn-BD", "bn-IN", "en-US"), speaker_film_dim=64, num_languages=2, pro_mode="sf_plus",
    )
    m_pro_a = ShobdoVoice(cfg_pro_a).to(device)
    n_pro_a = sum(p.numel() for p in m_pro_a.parameters())

    # 3. Pro-B Matcha-Lite (OT-CFM + Vocos iSTFT head)
    m_pro_b = MatchaLiteVocos(n_mels=80, cond_dim=192).to(device)
    n_pro_b = sum(p.numel() for p in m_pro_b.parameters())

    # Run 40 real L4 training steps exercising NasalBandLoss + FlapTransientLoss + ArticulatoryMarginLoss + Pro-B CFM
    opt = torch.optim.AdamW(m_lite.parameters(), lr=3e-4)
    nasal_loss = NasalBandLoss().to(device)
    flap_loss = FlapTransientLoss().to(device)
    margin_loss = ArticulatoryMarginLoss(SYMBOL_TO_ID_V2, margin=7.5).to(device)
    spec_loss = SpectralLoss(24000).to(device)

    ph = phonemize("কাঁটা আর বাড়ি, আফশোস ও ভারতসচিব।", rules="v2", schema=2, normalize=True)
    tok = torch.tensor([ph.ids], dtype=torch.long, device=device)
    wt = torch.tensor([ph.weight], dtype=torch.long, device=device)
    tlen = torch.tensor([len(ph.ids)], dtype=torch.long, device=device)
    durs = torch.full_like(tok, 4)
    spk = torch.tensor([0], dtype=torch.long, device=device)
    lang = torch.zeros_like(tok)
    loc = torch.tensor([0], dtype=torch.long, device=device)
    n_frames = int(durs.sum().item())
    # Synthetic voiced target wave for gradient stability & loss reduction smoke verification
    t_ax = torch.arange(n_frames * 256, device=device, dtype=torch.float32) / 24000.0
    target_w = (0.3 * torch.sin(2 * math.pi * 210.0 * t_ax) + 0.1 * torch.sin(2 * math.pi * 630.0 * t_ax))[None]
    f0_t = torch.full((1, n_frames), 210.0, device=device)
    f_lens = torch.tensor([n_frames], dtype=torch.long, device=device)

    losses = []
    for st in range(40):
        opt.zero_grad(set_to_none=True)
        h, tmask = m_lite.encode(tok, wt, tlen, spk, lang=lang, locale=loc)
        frames, fmask, flens = m_lite.expand(h, durs, tmask, spk)
        ph_h, pred = m_lite.predict_prosody(frames, fmask)
        ac = m_lite.decode(ph_h, m_lite.hard_prosody(pred), fmask)
        wave = m_lite.vocoder(ac, f0_t, flens)
        stft_l, mel_l = spec_loss(wave, target_w, flens * 256)
        owner = m_lite.frame_owner(durs, n_frames)
        kind = m_lite.sound_kind[tok].gather(1, owner)
        nl = nasal_loss(wave, target_w, kind == 6)
        fl = flap_loss(wave, target_w, kind == 5)
        ml = margin_loss(m_lite.tokens.weight)
        loss = 2.0 * stft_l + 5.0 * mel_l + 0.5 * nl + 0.5 * fl + 0.05 * ml
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_lite.parameters(), 5.0)
        opt.step()
        losses.append(round(float(loss.item()), 4))

    # Test Pro-B Matcha-Lite forward/CFM + 4-step Vocos iSTFT synthesis
    opt_b = torch.optim.AdamW(m_pro_b.parameters(), lr=3e-4)
    cond_b = torch.randn(2, 64, 192, device=device)
    mel_b = torch.randn(2, 64, 80, device=device)
    mask_b = torch.ones(2, 64, dtype=torch.bool, device=device)
    b_losses = []
    for _ in range(15):
        opt_b.zero_grad(set_to_none=True)
        lb = m_pro_b.cfm_loss(mel_b, cond_b, mask_b)
        lb.backward()
        opt_b.step()
        b_losses.append(round(float(lb.item()), 4))
    w_pro_b = m_pro_b.synthesize_wave(cond_b[:1], mask_b[:1], steps=4)

    # Export real Voice v2 Lite FP32 + Safe-INT8 ONNX and measure real 1T CPU RTF!
    exp_dir = OUT / "voice_v2_export"
    exp_dir.mkdir(parents=True, exist_ok=True)
    fp32_p = exp_dir / "shobdo-voice-v2-lite-fp32.onnx"
    int8_p = exp_dir / "shobdo-voice-v2-lite-int8.onnx"
    # Export v1-interface compatible Lite v2 model for benchmark measurement
    export_voice_onnx(m_lite.cpu().eval(), fp32_p, external_noise=False, opset=17, polish=Polish())
    qinfo = quantize_safe_int8(fp32_p, int8_p)

    # Real 1-thread CPU ONNX Runtime speed benchmark
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(int8_p), opts, providers=["CPUExecutionProvider"])
    bench_texts = (
        "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।",
        "বিজ্ঞান ও প্রযুক্তির উন্নতিতে আজ আমাদের জীবন অনেক সহজ হয়ে গেছে।",
        "ড. মো. করিমের জ্বর ৯৮.৬°F।",
    )
    tot_audio = tot_wall = 0.0
    for txt in bench_texts:
        p_t = phonemize(txt, rules="v2", schema=2, normalize=True)
        feed = {
            "tokens": np.array([p_t.ids], dtype=np.int64),
            "weight": np.array([p_t.weight], dtype=np.int64),
            "voice": np.array([0], dtype=np.int64),
            "speed": np.array([1.0], dtype=np.float32),
            "pitch_shift": np.array([0.0], dtype=np.float32),
            "pitch_range": np.array([1.0], dtype=np.float32),
        }
        t0 = time.perf_counter()
        audio, _ = sess.run(None, feed)
        tot_wall += time.perf_counter() - t0
        tot_audio += audio.shape[-1] / 24000.0
    rtf_1t = round(tot_audio / max(tot_wall, 1e-6), 1)
    interp = summarize_voice_weights(m_lite.state_dict())

    return {
        "params": {"lite_v2": n_lite, "pro_a_sf_plus": n_pro_a, "pro_b_matcha_lite": n_pro_b},
        "canary_loss_start_end": [losses[0], losses[-1]],
        "pro_b_cfm_loss_start_end": [b_losses[0], b_losses[-1]],
        "pro_b_wave_samples": int(w_pro_b.shape[-1]),
        "onnx_fp32_mb": round(fp32_p.stat().st_size / 1e6, 2),
        "onnx_safe_int8_mb": round(qinfo["size_bytes"] / 1e6, 2),
        "excluded_dsp_nodes": qinfo["excluded_dsp_nodes"],
        "cpu_1t_rtf": rtf_1t,
        "interpretability": interp,
    }


def main() -> None:
    t0 = time.time()
    _ensure_pkgs()
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[slot0] Starting Voice v2 + Phonology v2 alignment wave on {gpu_name}", flush=True)
    align_res = run_phonology_v2_alignment_benchmark(limit=240)
    voice_res = run_voice_v2_train_export_and_interp()
    payload = {
        "family": "voice_v2",
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "phonology_v2_alignment_lift": align_res,
        "voice_v2_verification": voice_res,
    }
    out_p = OUT / "voice_v2.json"
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[slot0] DONE:", json.dumps({k: v for k, v in payload.items() if k != "voice_v2_verification"}, ensure_ascii=False), flush=True)
    print("[slot0] VOICE_V2_SUMMARY:", json.dumps({k: v for k, v in voice_res.items() if k != "interpretability"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
