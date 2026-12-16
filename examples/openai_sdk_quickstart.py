"""Turnkey OpenAI-compatible Shobdo HTTP quickstart (pure Python stdlib).

OpenAI SDK snippet:
  from openai import OpenAI
  client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="shobdo-local")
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

DEFAULT_BASE_URL, DEFAULT_TEXT, DEFAULT_VOICE = "http://127.0.0.1:8080", "আমি বাংলায় গান গাই।", "bd_female"


def encode_multipart_form_data(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]], *, boundary: str | None = None) -> tuple[bytes, str]:
    bnd = boundary or f"----ShobdoBoundary{uuid.uuid4().hex}"
    bb = bnd.encode("ascii")
    chunks: list[bytes] = []
    for n, v in fields.items():
        chunks.extend([b"--" + bb + b"\r\n", f'Content-Disposition: form-data; name="{n}"\r\n'.encode(), b"\r\n", v.encode(), b"\r\n"])
    for n, (fn, data, ct) in files.items():
        chunks.extend([b"--" + bb + b"\r\n", f'Content-Disposition: form-data; name="{n}"; filename="{fn}"\r\n'.encode(), f"Content-Type: {ct}\r\n".encode(), b"\r\n", data, b"\r\n"])
    chunks.append(b"--" + bb + b"--\r\n")
    return b"".join(chunks), f'multipart/form-data; boundary="{bnd}"'


def _http_call(url: str, *, method: str = "GET", data: bytes | None = None, headers: dict[str, str] | None = None, timeout: float = 10.0) -> tuple[int, dict[str, str], bytes]:
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers or {}, method=method), timeout=timeout) as resp:
        return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()


class _DryRunVoice:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def speak(self, text: str, voice: str = "female", speed: float = 1.0, **kw: Any) -> tuple[list[float], int]:
        self.calls.append({"text": text, "voice": voice, "speed": speed, **kw})
        return [0.0, 0.15, -0.15, 0.0] * 120, 24000


class _DryRunEar:
    def __init__(self, transcript: str) -> None:
        self._transcript, self.calls = transcript, []

    def transcribe(self, audio_bytes: bytes, *, nbest_lm: bool | None = None, lm_weight: float | None = None, word_bonus: float | None = None, return_details: bool = False, **kw: Any) -> str | dict[str, Any]:
        if not audio_bytes:
            raise ValueError("Empty audio buffer")
        self.calls.append({"audio_bytes": len(audio_bytes), "nbest_lm": nbest_lm, "lm_weight": lm_weight, "word_bonus": word_bonus, "return_details": return_details, **kw})
        if return_details:
            return {"text": self._transcript, "beam_size": 8, "lm_rescored": bool(nbest_lm), "lm_weight": 0.10 if lm_weight is None else lm_weight, "word_bonus": 0.20 if word_bonus is None else word_bonus, "nbest": [{"text": self._transcript, "acoustic_score": -1.25, "lm_score": -0.42}]}
        return self._transcript


def run_workflow(base_url: str, *, text: str, voice: str, response_format: str, nbest_lm: bool, lm_weight: float, word_bonus: float, output_wav: Path | None = None) -> dict[str, Any]:
    base, t0 = base_url.rstrip("/"), time.perf_counter()
    st_s, hdr_s, raw_s = _http_call(f"{base}/v1/openapi.json")
    if st_s != 200:
        raise RuntimeError(f"GET /v1/openapi.json returned HTTP {st_s}")
    spec = json.loads(raw_s.decode())
    if spec.get("openapi") != "3.1.0":
        raise RuntimeError(f"Unexpected OpenAPI version: {spec.get('openapi')!r}")
    for p in ("/v1/audio/speech", "/v1/audio/transcriptions", "/v1/openapi.json"):
        if p not in spec.get("paths", {}):
            raise RuntimeError(f"OpenAPI spec missing required path {p!r}")

    tts_body = json.dumps({"model": "shobdo-voice", "input": text, "voice": voice, "speed": 1.0, "response_format": "wav"}, ensure_ascii=False).encode()
    st_t, hdr_t, wav = _http_call(f"{base}/v1/audio/speech", method="POST", data=tts_body, headers={"Content-Type": "application/json"})
    if st_t != 200 or wav[:4] != b"RIFF":
        raise RuntimeError(f"POST /v1/audio/speech failed (status={st_t}, header={wav[:4]!r})")
    if output_wav is not None:
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        output_wav.write_bytes(wav)

    fields = {"model": "shobdo-ear", "language": "bn", "response_format": response_format}
    if nbest_lm:
        fields.update({"nbest_lm": "true", "lm_weight": f"{lm_weight:.4f}", "word_bonus": f"{word_bonus:.4f}"})
    mp_body, mp_ct = encode_multipart_form_data(fields, {"file": ("quickstart_tts.wav", wav, "audio/wav")})
    st_a, hdr_a, raw_a = _http_call(f"{base}/v1/audio/transcriptions", method="POST", data=mp_body, headers={"Content-Type": mp_ct})
    if st_a != 200:
        raise RuntimeError(f"POST /v1/audio/transcriptions failed (status={st_a})")
    parsed: Any = raw_a.decode() if response_format == "text" else json.loads(raw_a.decode())
    tx = parsed if response_format == "text" else str(parsed.get("text", ""))
    if not tx:
        raise RuntimeError("Empty transcript returned from /v1/audio/transcriptions")

    return {
        "base_url": base, "openapi_version": spec["openapi"], "api_version": spec["info"]["version"],
        "openapi_paths_count": len(spec["paths"]), "openapi_content_type": hdr_s.get("content-type", ""),
        "tts_content_type": hdr_t.get("content-type", ""), "tts_wav_bytes": len(wav),
        "tts_output_wav": str(output_wav) if output_wav else None, "asr_response_format": response_format,
        "asr_content_type": hdr_a.get("content-type", ""), "asr_text": tx, "asr_payload": parsed,
        "nbest_lm": nbest_lm, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    sv, se = _DryRunVoice(), _DryRunEar(args.text)
    srv = create_server("127.0.0.1", 0, backend=ShobdoBackend(voice=sv, ear=se))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        res = run_workflow(base, text=args.text, voice=args.voice, response_format=args.response_format, nbest_lm=args.nbest_lm, lm_weight=args.lm_weight, word_bonus=args.word_bonus, output_wav=args.output_wav)
        mp_b, mp_ct = encode_multipart_form_data({"model": "shobdo-ear", "language": "bn", "response_format": "text"}, {"file": ("probe.wav", b"RIFF0000WAVE" + b"\x00" * 64, "audio/wav")})
        st, hdr, raw = _http_call(f"{base}/v1/audio/transcriptions", method="POST", data=mp_b, headers={"Content-Type": mp_ct})
        if st != 200 or not hdr.get("content-type", "").startswith("text/plain") or raw.decode() != args.text:
            raise RuntimeError(f"Dry-run text/plain check failed: status={st}")
        res.update({"dry_run": True, "text_plain_verified": True, "voice_calls": len(sv.calls), "ear_calls": len(se.calls)})
        return res
    finally:
        srv.shutdown(); srv.server_close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure-stdlib OpenAI-compatible Shobdo HTTP quickstart (OpenAPI + TTS + multipart ASR).")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--text", default=DEFAULT_TEXT)
    p.add_argument("--voice", default=DEFAULT_VOICE)
    p.add_argument("--response-format", choices=("json", "text", "verbose_json"), default="json")
    p.add_argument("--nbest-lm", action="store_true")
    p.add_argument("--lm-weight", type=float, default=0.10)
    p.add_argument("--word-bonus", type=float, default=0.20)
    p.add_argument("--output-wav", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        res = run_dry_run(args)
    else:
        res = run_workflow(args.base_url, text=args.text, voice=args.voice, response_format=args.response_format, nbest_lm=args.nbest_lm, lm_weight=args.lm_weight, word_bonus=args.word_bonus, output_wav=args.output_wav)
        res["dry_run"] = False
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        tag = "DRY-RUN OK" if res["dry_run"] else "OK"
        print(f"[{tag}] Shobdo OpenAI-compatible HTTP quickstart ({res['elapsed_ms']} ms)\n  OpenAPI : {res['openapi_version']} (API v{res['api_version']}, {res['openapi_paths_count']} paths)\n  TTS     : {res['tts_wav_bytes']} bytes ({res['tts_content_type']})\n  ASR     : {res['asr_text']} ({res['asr_response_format']}, {res['asr_content_type']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
