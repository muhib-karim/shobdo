"""Turnkey OpenAI-compatible Shobdo HTTP quickstart (pure Python stdlib).

Demonstrates three local loopback (`shobdo serve`) workflows without external packages:
1. OpenAPI 3.1.0 discovery (`GET /v1/openapi.json`)
2. Bangla Text-to-Speech (`POST /v1/audio/speech` -> 24 kHz PCM16 WAV)
3. OpenAI drop-in multipart ASR (`POST /v1/audio/transcriptions` via RFC 7578 multipart/form-data)

Use `--dry-run` to run an in-process self-check against a mocked `create_server()`
in under 1 second with zero ONNX Runtime or model download requirements.

-------------------------------------------------------------------------------
Official OpenAI Python SDK Drop-In Example (`pip install openai`)
-------------------------------------------------------------------------------
# from pathlib import Path
# from openai import OpenAI
#
# client = OpenAI(
#     base_url="http://127.0.0.1:8080/v1",
#     api_key="shobdo-local",  # local loopback server requires no cloud API key
# )
#
# # 1. Text-to-Speech (POST /v1/audio/speech)
# with client.audio.speech.with_streaming_response.create(
#     model="shobdo-voice",
#     voice="bd_female",
#     input="আমি বাংলায় গান গাই।",
#     response_format="wav",
# ) as speech_resp:
#     speech_resp.stream_to_file("shobdo_tts.wav")
#
# # 2. Multipart Audio Transcription (POST /v1/audio/transcriptions)
# with Path("shobdo_tts.wav").open("rb") as audio_file:
#     transcript = client.audio.transcriptions.create(
#         model="shobdo-ear",
#         file=audio_file,
#         language="bn",
#         response_format="json",
#         extra_body={
#             "nbest_lm": "true",
#             "lm_weight": "0.10",
#             "word_bonus": "0.20",
#         },
#     )
# print(transcript.text)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.request
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo.server import ShobdoBackend, create_server  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_TEXT = "আমি বাংলায় গান গাই।"
DEFAULT_VOICE = "bd_female"


def encode_multipart_form_data(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
    *,
    boundary: str | None = None,
) -> tuple[bytes, str]:
    """Encode RFC 7578 `multipart/form-data` payload using pure Python stdlib."""
    bnd = boundary or f"----ShobdoBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    bnd_bytes = bnd.encode("ascii")

    for name, value in fields.items():
        chunks.extend(
            [
                b"--" + bnd_bytes + b"\r\n",
                f'Content-Disposition: form-data; name="{name}"\r\n'.encode("utf-8"),
                b"\r\n",
                value.encode("utf-8"),
                b"\r\n",
            ]
        )

    for name, (filename, data, content_type) in files.items():
        chunks.extend(
            [
                b"--" + bnd_bytes + b"\r\n",
                f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode("utf-8"),
                f"Content-Type: {content_type}\r\n".encode("utf-8"),
                b"\r\n",
                data,
                b"\r\n",
            ]
        )

    chunks.append(b"--" + bnd_bytes + b"--\r\n")
    return b"".join(chunks), f'multipart/form-data; boundary="{bnd}"'


def _http_call(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()


class _DryRunVoice:
    """Deterministic stub Voice engine for zero-dependency `--dry-run` self-check."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def speak(self, text: str, voice: str = "female", speed: float = 1.0, **kw: Any) -> tuple[list[float], int]:
        self.calls.append({"text": text, "voice": voice, "speed": speed, **kw})
        # Deterministic 20 ms 24 kHz waveform (480 samples)
        return [0.0, 0.15, -0.15, 0.0] * 120, 24000


class _DryRunEar:
    """Deterministic stub Ear engine for zero-dependency `--dry-run` self-check."""

    def __init__(self, transcript: str) -> None:
        self._transcript = transcript
        self.calls: list[dict[str, Any]] = []

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        nbest_lm: bool | None = None,
        lm_weight: float | None = None,
        word_bonus: float | None = None,
        return_details: bool = False,
        **kw: Any,
    ) -> str | dict[str, Any]:
        if not audio_bytes:
            raise ValueError("Empty audio buffer")
        self.calls.append(
            {
                "audio_bytes": len(audio_bytes),
                "nbest_lm": nbest_lm,
                "lm_weight": lm_weight,
                "word_bonus": word_bonus,
                "return_details": return_details,
                **kw,
            }
        )
        if return_details:
            return {
                "text": self._transcript,
                "beam_size": 8,
                "lm_rescored": bool(nbest_lm),
                "lm_weight": 0.10 if lm_weight is None else lm_weight,
                "word_bonus": 0.20 if word_bonus is None else word_bonus,
                "nbest": [{"text": self._transcript, "acoustic_score": -1.25, "lm_score": -0.42}],
            }
        return self._transcript


def run_workflow(
    base_url: str,
    *,
    text: str,
    voice: str,
    response_format: str,
    nbest_lm: bool,
    lm_weight: float,
    word_bonus: float,
    output_wav: Path | None = None,
) -> dict[str, Any]:
    """Execute OpenAPI discovery, TTS, and multipart ASR against a live or in-process server."""
    base = base_url.rstrip("/")
    t0 = time.perf_counter()

    # 1. OpenAPI 3.1.0 contract discovery
    st_spec, hdr_spec, raw_spec = _http_call(f"{base}/v1/openapi.json")
    if st_spec != 200:
        raise RuntimeError(f"GET /v1/openapi.json returned HTTP {st_spec}")
    spec = json.loads(raw_spec.decode("utf-8"))
    if spec.get("openapi") != "3.1.0":
        raise RuntimeError(f"Unexpected OpenAPI version: {spec.get('openapi')!r}")
    for required_path in ("/v1/audio/speech", "/v1/audio/transcriptions", "/v1/openapi.json"):
        if required_path not in spec.get("paths", {}):
            raise RuntimeError(f"OpenAPI spec missing required path {required_path!r}")

    # 2. Text-to-Speech (POST /v1/audio/speech)
    tts_payload = json.dumps(
        {
            "model": "shobdo-voice",
            "input": text,
            "voice": voice,
            "speed": 1.0,
            "response_format": "wav",
        },
        ensure_ascii=False,
    ).encode("utf-8")
    st_tts, hdr_tts, wav_bytes = _http_call(
        f"{base}/v1/audio/speech",
        method="POST",
        data=tts_payload,
        headers={"Content-Type": "application/json"},
    )
    if st_tts != 200 or wav_bytes[:4] != b"RIFF":
        raise RuntimeError(f"POST /v1/audio/speech failed (status={st_tts}, header={wav_bytes[:4]!r})")
    if output_wav is not None:
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        output_wav.write_bytes(wav_bytes)

    # 3. OpenAI drop-in multipart ASR (POST /v1/audio/transcriptions)
    fields: dict[str, str] = {
        "model": "shobdo-ear",
        "language": "bn",
        "response_format": response_format,
    }
    if nbest_lm:
        fields["nbest_lm"] = "true"
        fields["lm_weight"] = f"{lm_weight:.4f}"
        fields["word_bonus"] = f"{word_bonus:.4f}"

    mp_body, mp_ctype = encode_multipart_form_data(
        fields,
        {"file": ("quickstart_tts.wav", wav_bytes, "audio/wav")},
    )
    st_asr, hdr_asr, raw_asr = _http_call(
        f"{base}/v1/audio/transcriptions",
        method="POST",
        data=mp_body,
        headers={"Content-Type": mp_ctype},
    )
    if st_asr != 200:
        raise RuntimeError(f"POST /v1/audio/transcriptions failed (status={st_asr})")

    if response_format == "text":
        transcript_text = raw_asr.decode("utf-8")
        asr_parsed: Any = transcript_text
    else:
        asr_parsed = json.loads(raw_asr.decode("utf-8"))
        transcript_text = str(asr_parsed.get("text", ""))

    if not transcript_text:
        raise RuntimeError("Empty transcript returned from /v1/audio/transcriptions")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "base_url": base,
        "openapi_version": spec["openapi"],
        "api_version": spec["info"]["version"],
        "openapi_paths_count": len(spec["paths"]),
        "openapi_content_type": hdr_spec.get("content-type", ""),
        "tts_content_type": hdr_tts.get("content-type", ""),
        "tts_wav_bytes": len(wav_bytes),
        "tts_output_wav": str(output_wav) if output_wav is not None else None,
        "asr_response_format": response_format,
        "asr_content_type": hdr_asr.get("content-type", ""),
        "asr_text": transcript_text,
        "asr_payload": asr_parsed,
        "nbest_lm": nbest_lm,
        "elapsed_ms": elapsed_ms,
    }


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Spin up an ephemeral in-process mocked Shobdo server and verify all flows in <1s."""
    stub_voice = _DryRunVoice()
    stub_ear = _DryRunEar(args.text)
    srv = create_server(
        "127.0.0.1",
        0,
        backend=ShobdoBackend(voice=stub_voice, ear=stub_ear),
    )
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        result = run_workflow(
            base,
            text=args.text,
            voice=args.voice,
            response_format=args.response_format,
            nbest_lm=args.nbest_lm,
            lm_weight=args.lm_weight,
            word_bonus=args.word_bonus,
            output_wav=args.output_wav,
        )

        # Also verify text/plain response_format in dry-run self-check
        mp_txt_body, mp_txt_ctype = encode_multipart_form_data(
            {"model": "shobdo-ear", "language": "bn", "response_format": "text"},
            {"file": ("probe.wav", b"RIFF0000WAVE" + b"\x00" * 64, "audio/wav")},
        )
        st_txt, hdr_txt, raw_txt = _http_call(
            f"{base}/v1/audio/transcriptions",
            method="POST",
            data=mp_txt_body,
            headers={"Content-Type": mp_txt_ctype},
        )
        if st_txt != 200 or not hdr_txt.get("content-type", "").startswith("text/plain"):
            raise RuntimeError(f"Dry-run text/plain check failed: status={st_txt}, headers={hdr_txt}")
        if raw_txt.decode("utf-8") != args.text:
            raise RuntimeError("Dry-run text/plain transcript mismatch")

        result["dry_run"] = True
        result["text_plain_verified"] = True
        result["voice_calls"] = len(stub_voice.calls)
        result["ear_calls"] = len(stub_ear.calls)
        return result
    finally:
        srv.shutdown()
        srv.server_close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pure-stdlib OpenAI-compatible Shobdo HTTP quickstart (OpenAPI + TTS + multipart ASR)."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Running `shobdo serve` base URL (ignored with --dry-run; default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Bangla text to synthesize and transcribe.")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Shobdo voice ID (e.g. female, bd_female, in_male).")
    parser.add_argument(
        "--response-format",
        choices=("json", "text", "verbose_json"),
        default="json",
        help="ASR response_format sent to /v1/audio/transcriptions.",
    )
    parser.add_argument("--nbest-lm", action="store_true", help="Enable Ear two-pass N-best bigram LM rescoring.")
    parser.add_argument("--lm-weight", type=float, default=0.10, help="LM score weight when --nbest-lm is set.")
    parser.add_argument("--word-bonus", type=float, default=0.20, help="Word bonus when --nbest-lm is set.")
    parser.add_argument("--output-wav", type=Path, default=None, help="Optional path to save synthesized WAV audio.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run self-check against an in-process mocked `create_server()` with zero ONNX dependencies.",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON summary.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        res = run_dry_run(args)
    else:
        res = run_workflow(
            args.base_url,
            text=args.text,
            voice=args.voice,
            response_format=args.response_format,
            nbest_lm=args.nbest_lm,
            lm_weight=args.lm_weight,
            word_bonus=args.word_bonus,
            output_wav=args.output_wav,
        )
        res["dry_run"] = False

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        tag = "DRY-RUN OK" if res["dry_run"] else "OK"
        print(
            f"[{tag}] Shobdo OpenAI-compatible HTTP quickstart ({res['elapsed_ms']} ms)\n"
            f"  OpenAPI : {res['openapi_version']} (API v{res['api_version']}, {res['openapi_paths_count']} paths)\n"
            f"  TTS     : {res['tts_wav_bytes']} bytes ({res['tts_content_type']})\n"
            f"  ASR     : {res['asr_text']} ({res['asr_response_format']}, {res['asr_content_type']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
