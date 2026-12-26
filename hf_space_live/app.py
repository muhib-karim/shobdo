#!/usr/bin/env python3
"""Shobdo Live Bangla ASR -- Interactive Gradio Space powered by Shobdo-ASR-v3-Mobile (CT2 INT8)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import gradio as gr
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

MODEL_REPO = "muhib-karim/shobdo-v3-asr-mobile"
_MODEL_CACHE: dict[str, WhisperModel] = {}


def _fmt_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hrs, rem = divmod(ms_total, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_srt(segments: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for idx, seg in enumerate(segments, 1):
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        start_s = _fmt_srt_ts(float(seg.get("start") or 0.0))
        end_s = _fmt_srt_ts(float(seg.get("end") or 0.0))
        blocks.append(f"{idx}\n{start_s} --> {end_s}\n{txt}")
    return "\n\n".join(blocks)


def _get_model() -> WhisperModel:
    if MODEL_REPO not in _MODEL_CACHE:
        snap = snapshot_download(
            repo_id=MODEL_REPO,
            allow_patterns=["ct2-int8/*"],
        )
        ct2_dir = Path(snap) / "ct2-int8"
        load_dir = str(ct2_dir if (ct2_dir / "model.bin").is_file() else Path(snap))
        _MODEL_CACHE[MODEL_REPO] = WhisperModel(load_dir, device="cpu", compute_type="int8")
    return _MODEL_CACHE[MODEL_REPO]


def transcribe_audio(audio_path: str | None, beam_size: int = 4, vad_filter: bool = True) -> tuple[str, str, str]:
    if not audio_path:
        return "", "", "Record from your microphone or upload an audio file to transcribe."

    t0 = time.monotonic()
    model = _get_model()
    seg_iter, info = model.transcribe(
        str(audio_path),
        language="bn",
        task="transcribe",
        beam_size=max(1, min(5, int(beam_size))),
        vad_filter=bool(vad_filter),
    )
    segments = [
        {"start": float(s.start), "end": float(s.end), "text": str(s.text or "").strip()}
        for s in seg_iter
        if str(s.text or "").strip()
    ]
    elapsed_s = max(1e-6, time.monotonic() - t0)
    dur_s = float(getattr(info, "duration", 0.0) or 0.0)
    rtf = (elapsed_s / dur_s) if dur_s > 0.0 else 0.0
    full_text = " ".join(s["text"] for s in segments).strip()
    srt_text = _format_srt(segments)
    stats = (
        f"Audio: {dur_s:.2f}s | Latency: {elapsed_s:.2f}s | RTF: {rtf:.2f}x | "
        f"Segments: {len(segments)} | Beam: {int(beam_size)} | VAD: {'on' if vad_filter else 'off'} | "
        f"Model: {MODEL_REPO} (CT2 INT8)"
    )
    return full_text, srt_text, stats


OFFLINE_SNIPPET = """```bash
# 1. One-command Shobdo CLI (downloads cached CT2 INT8 automatically)
shobdo transcribe voice_note.ogg --model mobile

# 2. faster-whisper (Python)
python -c "from huggingface_hub import snapshot_download; from faster_whisper import WhisperModel; m = WhisperModel(snapshot_download('muhib-karim/shobdo-v3-asr-mobile', allow_patterns=['ct2-int8/*']) + '/ct2-int8', compute_type='int8'); print(' '.join(s.text for s in m.transcribe('voice_note.wav', language='bn')[0]))"

# 3. whisper.cpp (139 MB Q4_K offline GGUF)
whisper-cli -m ggml-shobdo-asr-v3-mobile-q4_k.bin -l bn -f voice_note.wav
```"""


with gr.Blocks(title="Shobdo Live Bangla ASR", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Shobdo Live Bangla ASR\n"
        "Free, clean-room **Apache-2.0** Bangladeshi & standard Bangla speech-to-text.\n"
        "Speak into your microphone or upload a WhatsApp voice note (`.wav`, `.mp3`, `.ogg`, `.m4a`, `.webm`)."
    )
    with gr.Row():
        with gr.Column(scale=1):
            audio_in = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Microphone or Voice Note Upload",
            )
            beam_slider = gr.Slider(
                minimum=1,
                maximum=5,
                value=4,
                step=1,
                label="Beam Size (1 = fastest, 4 = best accuracy)",
            )
            vad_chk = gr.Checkbox(value=True, label="Enable VAD silence filter")
            run_btn = gr.Button("Transcribe Bangla", variant="primary")
        with gr.Column(scale=1):
            text_out = gr.Textbox(label="Bangla Transcript", lines=6, show_copy_button=True)
            srt_out = gr.Textbox(label="Timestamped SRT Subtitles", lines=6, show_copy_button=True)
            stats_out = gr.Textbox(label="Speed & Stats", lines=1)

    run_btn.click(
        fn=transcribe_audio,
        inputs=[audio_in, beam_slider, vad_chk],
        outputs=[text_out, srt_out, stats_out],
    )
    audio_in.change(
        fn=transcribe_audio,
        inputs=[audio_in, beam_slider, vad_chk],
        outputs=[text_out, srt_out, stats_out],
    )

    gr.Markdown("## Run Offline on Your Laptop or Phone\n" + OFFLINE_SNIPPET)


if __name__ == "__main__":
    demo.launch()
