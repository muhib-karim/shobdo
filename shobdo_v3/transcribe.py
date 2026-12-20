"""One-command offline Bangla audio transcriber powered by Shobdo v3 CT2 INT8 models."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

TRANSCRIBE_REPOS: dict[str, str] = {
    "mobile": "muhib-karim/shobdo-v3-asr-mobile",
    "flagship": "muhib-karim/shobdo-v3-asr",
}


def _fmt_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hrs, rem = divmod(ms_total, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_srt(segments: list[dict[str, Any]]) -> str:
    """Format segment dicts ({'start', 'end', 'text'}) into standard SRT subtitle blocks."""
    blocks: list[str] = []
    for idx, seg in enumerate(segments, 1):
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        start_ts = _fmt_srt_ts(float(seg.get("start") or 0.0))
        end_ts = _fmt_srt_ts(float(seg.get("end") or 0.0))
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{txt}")
    return "\n\n".join(blocks)


def transcribe_file(
    audio_path: Path | str,
    *,
    model: str = "mobile",
    beam_size: int = 4,
    vad_filter: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Transcribe a Bangla audio file using faster-whisper CT2 INT8 with transformers fallback."""
    tier = str(model or "mobile").strip().lower()
    if tier not in TRANSCRIBE_REPOS:
        raise ValueError(f"Unsupported model tier {model!r}; expected one of {tuple(TRANSCRIBE_REPOS.keys())}")
    repo_id = TRANSCRIBE_REPOS[tier]
    ap = Path(audio_path)

    if dry_run:
        sample_segs = [{"start": 0.0, "end": 2.4, "text": "আজ ঢাকায় হালকা বৃষ্টি হচ্ছে।"}]
        return {
            "status": "ok",
            "dry_run": True,
            "model": tier,
            "repo_id": repo_id,
            "backend": "dry-run",
            "audio": str(ap),
            "duration_s": 2.4,
            "elapsed_s": 0.0,
            "rtf": 0.0,
            "text": sample_segs[0]["text"],
            "segments": sample_segs,
            "srt": format_srt(sample_segs),
        }

    if not ap.is_file():
        raise FileNotFoundError(f"Audio file not found: {ap}")

    t0 = time.monotonic()
    try:
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        snap = snapshot_download(repo_id=repo_id, allow_patterns=["ct2-int8/*"])
        ct2_dir = Path(snap) / "ct2-int8"
        load_dir = str(ct2_dir if (ct2_dir / "model.bin").is_file() else Path(snap))
        fw_model = WhisperModel(load_dir, device="cpu", compute_type="int8")
        seg_iter, info = fw_model.transcribe(
            str(ap),
            language="bn",
            task="transcribe",
            beam_size=max(1, int(beam_size)),
            vad_filter=bool(vad_filter),
        )
        segments = [
            {"start": round(float(s.start), 3), "end": round(float(s.end), 3), "text": str(s.text or "").strip()}
            for s in seg_iter
            if str(s.text or "").strip()
        ]
        elapsed_s = max(1e-6, time.monotonic() - t0)
        dur_s = float(getattr(info, "duration", 0.0) or 0.0)
        return {
            "status": "ok",
            "dry_run": False,
            "model": tier,
            "repo_id": repo_id,
            "backend": "faster-whisper",
            "audio": str(ap),
            "duration_s": round(dur_s, 3),
            "elapsed_s": round(elapsed_s, 3),
            "rtf": round((elapsed_s / dur_s) if dur_s > 0.0 else 0.0, 4),
            "text": " ".join(s["text"] for s in segments).strip(),
            "segments": segments,
            "srt": format_srt(segments),
        }
    except ImportError:
        import librosa
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        proc = WhisperProcessor.from_pretrained(repo_id, language="bn", task="transcribe")
        tr_model = WhisperForConditionalGeneration.from_pretrained(repo_id)
        tr_model.eval()
        wav, _sr = librosa.load(str(ap), sr=16000, mono=True)
        dur_s = float(len(wav)) / 16000.0
        feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            gen = tr_model.generate(input_features=feats, language="bn", task="transcribe", num_beams=max(1, int(beam_size)), max_new_tokens=440)
        txt = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()
        elapsed_s = max(1e-6, time.monotonic() - t0)
        segments = [{"start": 0.0, "end": round(dur_s, 3), "text": txt}] if txt else []
        return {
            "status": "ok",
            "dry_run": False,
            "model": tier,
            "repo_id": repo_id,
            "backend": "transformers",
            "audio": str(ap),
            "duration_s": round(dur_s, 3),
            "elapsed_s": round(elapsed_s, 3),
            "rtf": round((elapsed_s / dur_s) if dur_s > 0.0 else 0.0, 4),
            "text": txt,
            "segments": segments,
            "srt": format_srt(segments),
        }
