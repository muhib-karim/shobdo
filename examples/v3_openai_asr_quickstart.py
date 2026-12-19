"""OpenAI SDK quickstart targeting Shobdo v3.5 ASR via `shobdo serve`.

OpenAI Python SDK snippet:
  from openai import OpenAI
  client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="shobdo-local")
  with open("clip.wav", "rb") as audio_file:
      res = client.audio.transcriptions.create(
          model="shobdo-v3-asr-mobile",
          file=audio_file,
          language="bn",
          response_format="verbose_json",
      )
  print(res.text)
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any
import urllib.request
import uuid
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo.server import ShobdoBackend, create_server  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_MODEL = "shobdo-v3-asr-mobile"


def _make_sample_wav(sample_rate: int = 16000, duration_s: float = 0.25) -> bytes:
    n_samples = max(1, int(sample_rate * duration_s))
    frames = b"".join(
        struct.pack("<h", int(4000.0 * math.sin(2.0 * math.pi * 220.0 * i / float(sample_rate))))
        for i in range(n_samples)
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(frames)
    return buf.getvalue()


def _encode_multipart(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = f"----ShobdoV3Boundary{uuid.uuid4().hex}"
    bb = boundary.encode("ascii")
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.extend([
            b"--" + bb + b"\r\n",
            f'Content-Disposition: form-data; name="{name}"\r\n'.encode("utf-8"),
            b"\r\n",
            value.encode("utf-8"),
            b"\r\n",
        ])
    for name, (filename, data, content_type) in files.items():
        chunks.extend([
            b"--" + bb + b"\r\n",
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode("utf-8"),
            f"Content-Type: {content_type}\r\n".encode("utf-8"),
            b"\r\n",
            data,
            b"\r\n",
        ])
    chunks.append(b"--" + bb + b"--\r\n")
    return b"".join(chunks), f'multipart/form-data; boundary="{boundary}"'


def _http_call(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()


def run_quickstart(
    base_url: str,
    *,
    model: str,
    audio_bytes: bytes,
    filename: str,
    response_format: str,
    dry_run: bool,
    postprocess: bool,
) -> dict[str, Any]:
    base = base_url.rstrip("/")
    t0 = time.perf_counter()

    st_m, _, raw_m = _http_call(f"{base}/v1/models")
    if st_m != 200:
        raise RuntimeError(f"GET /v1/models failed with HTTP {st_m}")
    model_ids = [str(m.get("id", "")) for m in json.loads(raw_m.decode("utf-8")).get("data", [])]
    if model not in model_ids:
        raise RuntimeError(f"Model {model!r} not advertised in /v1/models: {model_ids}")

    # Prefer the OpenAI SDK in live mode if installed; use stdlib multipart for --dry-run.
    if not dry_run:
        try:
            from openai import OpenAI  # type: ignore[import-not-found]

            client = OpenAI(base_url=f"{base}/v1", api_key="shobdo-local")
            bio = io.BytesIO(audio_bytes)
            bio.name = filename
            resp = client.audio.transcriptions.create(
                model=model,
                file=bio,
                language="bn",
                response_format=response_format,
            )
            payload: Any = resp if isinstance(resp, str) else resp.model_dump()
            text = payload if isinstance(payload, str) else str(payload.get("text", ""))
            return {
                "status": "ok",
                "dry_run": False,
                "client": "openai-sdk",
                "model": model,
                "response_format": response_format,
                "advertised_v3_models": [m for m in model_ids if m.startswith("shobdo-v3")],
                "text": text,
                "payload": payload,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except ImportError:
            pass

    fields = {
        "model": model,
        "language": "bn",
        "response_format": response_format,
        "dry_run": "true" if dry_run else "false",
        "postprocess": "true" if postprocess else "false",
    }
    body, ctype = _encode_multipart(fields, {"file": (filename, audio_bytes, "audio/wav")})
    st_a, hdr_a, raw_a = _http_call(
        f"{base}/v1/audio/transcriptions",
        method="POST",
        data=body,
        headers={"Content-Type": ctype},
    )
    if st_a != 200:
        raise RuntimeError(f"POST /v1/audio/transcriptions failed with HTTP {st_a}")
    decoded = raw_a.decode("utf-8")
    parsed: Any = decoded if response_format in ("text", "srt", "vtt") else json.loads(decoded)
    text = decoded.strip() if isinstance(parsed, str) else str(parsed.get("text", ""))
    return {
        "status": "ok",
        "dry_run": dry_run,
        "client": "stdlib-multipart",
        "model": model,
        "response_format": response_format,
        "content_type": hdr_a.get("content-type", ""),
        "advertised_v3_models": [m for m in model_ids if m.startswith("shobdo-v3")],
        "text": text,
        "payload": parsed,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OpenAI-compatible Shobdo v3.5 ASR quickstart.")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--audio-path", type=Path, default=None)
    p.add_argument("--response-format", choices=("json", "text", "verbose_json", "srt", "vtt"), default="json")
    p.add_argument("--no-postprocess", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.audio_path is not None:
        audio_bytes = args.audio_path.read_bytes()
        filename = args.audio_path.name
    elif args.dry_run:
        audio_bytes = _make_sample_wav()
        filename = "sample_dry_run.wav"
    else:
        raise SystemExit("--audio-path is required unless --dry-run is set")

    if args.dry_run:
        # Boot an ephemeral server with NO v2 EarONNX engine loaded to prove v3 routing.
        srv = create_server("127.0.0.1", 0, backend=ShobdoBackend())
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            result = run_quickstart(
                base,
                model=args.model,
                audio_bytes=audio_bytes,
                filename=filename,
                response_format=args.response_format,
                dry_run=True,
                postprocess=not args.no_postprocess,
            )
        finally:
            srv.shutdown()
            srv.server_close()
    else:
        result = run_quickstart(
            args.base_url,
            model=args.model,
            audio_bytes=audio_bytes,
            filename=filename,
            response_format=args.response_format,
            dry_run=False,
            postprocess=not args.no_postprocess,
        )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        tag = "DRY-RUN OK" if result["dry_run"] else "OK"
        print(
            f"[{tag}] Shobdo v3.5 OpenAI ASR quickstart ({result['elapsed_ms']} ms)\n"
            f"  Model  : {result['model']} ({len(result['advertised_v3_models'])} v3.5 models advertised)\n"
            f"  Format : {result['response_format']}\n"
            f"  Text   : {result['text']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
