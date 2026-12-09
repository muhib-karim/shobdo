"""Comprehensive tests for RFC-7578 multipart ASR, OpenAPI 3.1.0 spec, and OpenAI quickstart."""

from __future__ import annotations

import ast
import base64
import http.client
import io
import json
import math
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OPENAPI_DOC_PATH = REPO_ROOT / "docs" / "openapi.v1.json"
QUICKSTART_PATH = REPO_ROOT / "examples" / "openai_sdk_quickstart.py"


def _strict_json_loads(raw: str) -> dict:
    def _reject(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")

    parsed = json.loads(raw, parse_constant=_reject)
    if not isinstance(parsed, dict):
        raise AssertionError(f"Expected JSON object, got {type(parsed).__name__}")
    json.dumps(parsed, allow_nan=False)
    return parsed


def _assert_all_numbers_finite(obj: object, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numbers_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_numbers_finite(v, f"{path}[{i}]")


def _make_wav_bytes(sample_rate: int = 16000, n_samples: int = 3200) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_samples}h", *([0, 1200, -1200, 0] * (n_samples // 4))))
    return bio.getvalue()


def _http_request(
    url: str,
    *,
    method: str = "GET",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def _raw_http_exchange(port: int, raw_request: bytes) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_request)
        resp = http.client.HTTPResponse(sock)
        resp.begin()
        body = resp.read()
        headers = {k.lower(): v.lower() for k, v in resp.getheaders()}
        return resp.status, headers, body


def _build_multipart(
    parts: list[tuple[str, bytes, str | None, str | None]],
    *,
    boundary: str = "ShobdoTestBoundary1234",
    quote_boundary: bool = False,
    eol: bytes = b"\r\n",
) -> tuple[bytes, str]:
    bnd = boundary.encode("ascii")
    chunks: list[bytes] = []
    for name, payload, filename, content_type in parts:
        chunks.append(b"--" + bnd + eol)
        disp = f'Content-Disposition: form-data; name="{name}"'
        if filename is not None:
            disp += f'; filename="{filename}"'
        chunks.append(disp.encode("utf-8") + eol)
        if content_type is not None:
            chunks.append(f"Content-Type: {content_type}".encode("utf-8") + eol)
        chunks.append(eol)
        chunks.append(payload)
        chunks.append(eol)
    chunks.append(b"--" + bnd + b"--" + eol)
    ctype = (
        f'multipart/form-data; boundary="{boundary}"'
        if quote_boundary
        else f"multipart/form-data; boundary={boundary}"
    )
    return b"".join(chunks), ctype


class _RecordingEar:
    """Stub Ear engine capturing audio bytes and kwargs for transcription tests."""

    def __init__(self, transcript: str = "আমি বাংলায় গান গাই।") -> None:
        self.transcript = transcript
        self.calls: list[dict] = []
        self.last_result: dict | None = None

    def transcribe(
        self,
        audio_bytes: bytes,
        sample_rate: int | None = None,
        beam_size: int | None = None,
        nbest_lm: bool | None = None,
        lm_weight: float | None = None,
        word_bonus: float | None = None,
        return_details: bool = False,
    ) -> str | dict:
        rec = {
            "audio_bytes": audio_bytes,
            "sample_rate": sample_rate,
            "beam_size": beam_size,
            "nbest_lm": nbest_lm,
            "lm_weight": lm_weight,
            "word_bonus": word_bonus,
            "return_details": return_details,
        }
        self.calls.append(rec)
        details = {
            "text": self.transcript,
            "beam_size": 8 if beam_size is None else beam_size,
            "lm_rescored": bool(nbest_lm),
            "lm_weight": 0.10 if lm_weight is None else lm_weight,
            "word_bonus": 0.20 if word_bonus is None else word_bonus,
            "nbest": [{"text": self.transcript, "acoustic_score": -1.5, "lm_score": -0.3}],
        }
        self.last_result = details
        return details if return_details else self.transcript


class TestMultipartParserUnit(unittest.TestCase):
    def test_binary_preservation_quoted_boundary_lf_and_rfc5987_filename(self) -> None:
        from shobdo.server import parse_multipart_form_data

        # Tricky binary payload with nulls, CRLFs, and near-boundary byte sequences
        binary_audio = (
            b"RIFF\x00\x01\xff\xfeWAVE\r\n"
            b"--Bnd;Semi=1_not_boundary\r\n"
            b"--Bnd;Semi=1-single-dash\r\n"
            b"\r\n--Bnd;Semi=1--extra\r\n"
            b"\x80\x81\x82"
        )
        body, ctype = _build_multipart(
            [
                ("model", b"shobdo-ear", None, None),
                ("file", binary_audio, "sample.wav", "audio/wav"),
                ("nbest_lm", b"true", None, None),
            ],
            boundary="Bnd;Semi=1",
            quote_boundary=True,
        )
        parts = parse_multipart_form_data(ctype, body)
        self.assertEqual([p.name for p in parts], ["model", "file", "nbest_lm"])
        self.assertEqual(parts[0].body, b"shobdo-ear")
        self.assertEqual(parts[1].body, binary_audio)
        self.assertEqual(parts[1].filename, "sample.wav")
        self.assertEqual(parts[1].content_type, "audio/wav")
        self.assertEqual(parts[2].body, b"true")

        # LF-only framing + RFC 5987 filename* decoding + case-insensitive BOUNDARY
        lf_body = (
            b"--lfBnd\n"
            b"Content-Disposition: form-data; name=\"file\"; filename*=UTF-8''%E0%A6%AC%E0%A6%BE%E0%A6%82%E0%A6%B2%E0%A6%BE.wav\n"
            b"\n"
            b"WAVBYTES\n"
            b"--lfBnd--\n"
        )
        lf_parts = parse_multipart_form_data("multipart/form-data; charset=utf-8; BOUNDARY=lfBnd", lf_body)
        self.assertEqual(len(lf_parts), 1)
        self.assertEqual(lf_parts[0].filename, "বাংলা.wav")
        self.assertEqual(lf_parts[0].body, b"WAVBYTES")

    def test_malformed_multipart_inputs_fail_closed(self) -> None:
        from shobdo.server import MAX_MULTIPART_PARTS, parse_multipart_form_data

        bad_cases: list[tuple[str, bytes]] = [
            ("application/json", b"{}"),
            ("multipart/form-data", b"--abc\r\n--abc--"),
            ("multipart/form-data; boundary=", b"--abc\r\n--abc--"),
            ('multipart/form-data; boundary=""', b"--abc\r\n--abc--"),
            ('multipart/form-data; boundary="unterminated', b"--abc--"),
            ("multipart/form-data; boundary=a; boundary=b", b"--a--"),
            ("multipart/form-data; boundary=has space", b"--has space--"),
            ("multipart/form-data; boundary=" + ("x" * 201), b"--" + (b"x" * 201) + b"--"),
            ("multipart/form-data; boundary=abc", b""),
            ("multipart/form-data; boundary=abc", b"--wrong\r\n--wrong--"),
            (
                "multipart/form-data; boundary=abc",
                b"--abc\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nDATA",
            ),
            (
                "multipart/form-data; boundary=abc",
                b"--abc\r\nContent-Disposition: form-data; name=\"file\"\r\n--abc--",
            ),
            (
                "multipart/form-data; boundary=abc",
                b"--abc\r\nContent-Type: audio/wav\r\n\r\nDATA\r\n--abc--",
            ),
            (
                "multipart/form-data; boundary=abc",
                b"--abc\r\nContent-Disposition: attachment; name=\"file\"\r\n\r\nDATA\r\n--abc--",
            ),
            (
                "multipart/form-data; boundary=abc",
                b"--abc\r\nContent-Disposition: form-data; filename=\"a.wav\"\r\n\r\nDATA\r\n--abc--",
            ),
            (
                "multipart/form-data; boundary=abc",
                b"--abc\r\nContent-Disposition: form-data; name=\"file\"\r\nContent-Transfer-Encoding: base64\r\n\r\nQQ==\r\n--abc--",
            ),
        ]
        for ctype, body in bad_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for ctype={ctype!r}, body={body!r}"):
                parse_multipart_form_data(ctype, body)

        # Exceeding MAX_MULTIPART_PARTS fails closed
        too_many, ct_many = _build_multipart(
            [(f"f{i}", b"v", None, None) for i in range(MAX_MULTIPART_PARTS + 1)]
        )
        with self.assertRaises(ValueError):
            parse_multipart_form_data(ct_many, too_many)


class TestTranscriptionsMultipartAndBackwardCompat(unittest.TestCase):
    def test_multipart_happy_paths_forwarding_validation_413_json_compat_and_metrics(self) -> None:
        from shobdo.server import MAX_REQUEST_BYTES, ShobdoBackend, create_server

        ear = _RecordingEar("আমি বাংলায় গান গাই।")
        srv = create_server("127.0.0.1", 0, backend=ShobdoBackend(ear=ear))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{port}"
        wav = _make_wav_bytes(sample_rate=16000, n_samples=3200)  # 0.2s WAV

        try:
            # 1. Multipart happy path: default response_format (json)
            body_json, ct_json = _build_multipart(
                [
                    ("file", wav, "clip.wav", "audio/wav"),
                    ("model", b"shobdo-ear", None, None),
                    ("language", b"bn", None, None),
                ]
            )
            st, hdrs, raw = _http_request(
                f"{base}/v1/audio/transcriptions",
                method="POST",
                data=body_json,
                headers={"Content-Type": ct_json},
            )
            self.assertEqual(st, 200)
            self.assertIn("application/json", hdrs.get("content-type", ""))
            obj = _strict_json_loads(raw.decode("utf-8"))
            self.assertEqual(obj["text"], "আমি বাংলায় গান গাই।")
            self.assertEqual(obj["language"], "bn")
            self.assertEqual(obj["model"], "shobdo-ear")
            self.assertEqual(ear.calls[-1]["audio_bytes"], wav)

            # 2. Multipart happy path: response_format=text -> text/plain; charset=utf-8
            body_txt, ct_txt = _build_multipart(
                [
                    ("file", wav, "clip.wav", "audio/wav"),
                    ("response_format", b"text", None, None),
                ],
                boundary="----Quoted;Boundary=Text",
                quote_boundary=True,
            )
            st_t, hdrs_t, raw_t = _http_request(
                f"{base}/v1/audio/transcriptions",
                method="POST",
                data=body_txt,
                headers={"Content-Type": ct_txt},
            )
            self.assertEqual(st_t, 200)
            self.assertEqual(hdrs_t.get("content-type"), "text/plain; charset=utf-8")
            self.assertEqual(raw_t.decode("utf-8"), "আমি বাংলায় গান গাই।")
            self.assertEqual(ear.calls[-1]["audio_bytes"], wav)

            # 3. Multipart happy path: response_format=verbose_json + nbest_lm / lm_weight / word_bonus forwarding
            body_vj, ct_vj = _build_multipart(
                [
                    ("file", wav, "speech_bn.wav", "audio/wav"),
                    ("model", b"whisper-1", None, None),
                    ("language", b"bn", None, None),
                    ("response_format", b"verbose_json", None, None),
                    ("nbest_lm", b"true", None, None),
                    ("lm_weight", b"0.125", None, None),
                    ("word_bonus", b"0.25", None, None),
                    ("beam_size", b"6", None, None),
                    ("sample_rate", b"16000", None, None),
                    ("timestamp_granularities[]", b"segment", None, None),
                    ("timestamp_granularities[]", b"word", None, None),
                ]
            )
            st_v, hdrs_v, raw_v = _http_request(
                f"{base}/v1/audio/transcriptions",
                method="POST",
                data=body_vj,
                headers={"Content-Type": ct_vj},
            )
            self.assertEqual(st_v, 200)
            self.assertIn("application/json", hdrs_v.get("content-type", ""))
            vj = _strict_json_loads(raw_v.decode("utf-8"))
            _assert_all_numbers_finite(vj)
            self.assertEqual(vj["task"], "transcribe")
            self.assertEqual(vj["text"], "আমি বাংলায় গান গাই।")
            self.assertEqual(vj["language"], "bn")
            self.assertEqual(vj["model"], "whisper-1")
            self.assertEqual(vj["filename"], "speech_bn.wav")
            self.assertEqual(vj["audio_bytes"], len(wav))
            self.assertAlmostEqual(vj["duration"], 0.2, places=3)
            self.assertTrue(vj["lm_rescored"])
            self.assertTrue(vj["nbest_lm"])
            self.assertAlmostEqual(vj["lm_weight"], 0.125, places=6)
            self.assertAlmostEqual(vj["word_bonus"], 0.25, places=6)
            self.assertEqual(vj["beam_size"], 6)
            self.assertIsInstance(vj["nbest"], list)

            last_call = ear.calls[-1]
            self.assertIs(last_call["nbest_lm"], True)
            self.assertAlmostEqual(last_call["lm_weight"], 0.125, places=6)
            self.assertAlmostEqual(last_call["word_bonus"], 0.25, places=6)
            self.assertEqual(last_call["beam_size"], 6)
            self.assertEqual(last_call["sample_rate"], 16000)
            self.assertIs(last_call["return_details"], True)

            # 4. Strict 400 validation for malformed multipart, missing file, bad format, non-finite floats
            bad_multipart: list[tuple[bytes, str]] = [
                # Missing `file` part
                _build_multipart([("model", b"shobdo-ear", None, None)]),
                # Empty `file` part
                _build_multipart([("file", b"", "empty.wav", "audio/wav")]),
                # Duplicate `file` part
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("file", wav, "b.wav", "audio/wav")]),
                # Invalid response_format
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("response_format", b"srt", None, None)]),
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("response_format", b"", None, None)]),
                # Non-finite floats & invalid bool/int
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("lm_weight", b"nan", None, None)]),
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("lm_weight", b"inf", None, None)]),
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("word_bonus", b"-inf", None, None)]),
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("word_bonus", b"not-a-float", None, None)]),
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("nbest_lm", b"maybe", None, None)]),
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("beam_size", b"0", None, None)]),
                _build_multipart([("file", wav, "a.wav", "audio/wav"), ("model", b"\xff\xfe", None, None)]),
                # Missing / invalid boundary header or missing closing boundary
                (b"--abc\r\n--abc--\r\n", "multipart/form-data"),
                (b"--wrong\r\n--wrong--\r\n", "multipart/form-data; boundary=abc"),
                (
                    b"--abc\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nRIFF0000",
                    "multipart/form-data; boundary=abc",
                ),
            ]
            for payload, ctype in bad_multipart:
                st_b, _, raw_b = _http_request(
                    f"{base}/v1/audio/transcriptions",
                    method="POST",
                    data=payload,
                    headers={"Content-Type": ctype},
                )
                self.assertEqual(st_b, 400, f"Expected 400 for ctype={ctype!r}, got {st_b} ({raw_b!r})")
                self.assertIn("error", _strict_json_loads(raw_b.decode("utf-8")))
                self.assertNotIn("Traceback", raw_b.decode("utf-8"))

            # 5. Bounded-body 413 cap for multipart (Content-Length and chunked)
            st_413, _, raw_413 = _http_request(
                f"{base}/v1/audio/transcriptions",
                method="POST",
                data=b"--abc--",
                headers={
                    "Content-Type": "multipart/form-data; boundary=abc",
                    "Content-Length": str(MAX_REQUEST_BYTES + 1),
                },
            )
            self.assertEqual(st_413, 413)
            self.assertIn("error", _strict_json_loads(raw_413.decode("utf-8")))

            st_chk, hdrs_chk, raw_chk = _raw_http_exchange(
                port,
                (
                    "POST /v1/audio/transcriptions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    "Content-Type: multipart/form-data; boundary=abc\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "\r\n"
                    f"{MAX_REQUEST_BYTES + 64:x}\r\n"
                ).encode("ascii"),
            )
            self.assertEqual(st_chk, 413)
            self.assertEqual(hdrs_chk.get("connection"), "close")
            self.assertIn("error", _strict_json_loads(raw_chk.decode("utf-8")))

            # 6. JSON backward compatibility (`audio_b64`, nbest_lm, text/json/verbose_json)
            wav_b64 = base64.b64encode(wav).decode("ascii")
            st_j, _, raw_j = _http_request(
                f"{base}/v1/audio/transcriptions",
                method="POST",
                data=json.dumps(
                    {
                        "audio_b64": wav_b64,
                        "model": "shobdo-ear",
                        "language": "bn",
                        "nbest_lm": True,
                        "lm_weight": 0.10,
                        "word_bonus": 0.20,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_j, 200)
            j_obj = _strict_json_loads(raw_j.decode("utf-8"))
            self.assertEqual(j_obj["text"], "আমি বাংলায় গান গাই।")
            self.assertEqual(j_obj["language"], "bn")
            self.assertTrue(j_obj["lm_rescored"])
            self.assertIs(ear.calls[-1]["nbest_lm"], True)

            st_jt, hdrs_jt, raw_jt = _http_request(
                f"{base}/v1/audio/transcriptions",
                method="POST",
                data=json.dumps({"audio_b64": wav_b64, "response_format": "text"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_jt, 200)
            self.assertEqual(hdrs_jt.get("content-type"), "text/plain; charset=utf-8")
            self.assertEqual(raw_jt.decode("utf-8"), "আমি বাংলায় গান গাই।")

            # JSON error cases -> 400
            for bad_json in (
                b"{not-json",
                b"{}",
                b'{"audio_b64": "!!!not-base64!!!"}',
                f'{{"audio_b64": "{wav_b64}", "lm_weight": NaN}}'.encode("utf-8"),
                json.dumps({"audio_b64": wav_b64, "nbest_lm": "yes"}).encode("utf-8"),
                json.dumps({"audio_b64": wav_b64, "response_format": "xml"}).encode("utf-8"),
            ):
                st_jb, _, raw_jb = _http_request(
                    f"{base}/v1/audio/transcriptions",
                    method="POST",
                    data=bad_json,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_jb, 400, f"Expected 400 for JSON {bad_json!r}, got {st_jb}")
                self.assertIn("error", _strict_json_loads(raw_jb.decode("utf-8")))

            # 7. Raw binary backward compatibility (`application/octet-stream` / `audio/wav`)
            st_raw, _, raw_r = _http_request(
                f"{base}/v1/audio/transcriptions",
                method="POST",
                data=wav,
                headers={"Content-Type": "audio/wav"},
            )
            self.assertEqual(st_raw, 200)
            self.assertEqual(_strict_json_loads(raw_r.decode("utf-8"))["text"], "আমি বাংলায় গান গাই।")

            # 8. Hit /v1/openapi.json and verify ServerMetrics records both endpoints cleanly (not /unmatched)
            st_oa, _, _ = _http_request(f"{base}/v1/openapi.json")
            self.assertEqual(st_oa, 200)

            st_m, _, raw_m = _http_request(f"{base}/v1/metrics")
            self.assertEqual(st_m, 200)
            metrics = _strict_json_loads(raw_m.decode("utf-8"))
            self.assertIn("/v1/audio/transcriptions", metrics["endpoints"])
            self.assertIn("/v1/openapi.json", metrics["endpoints"])
            self.assertNotIn("/unmatched", metrics["endpoints"])
            self.assertEqual(metrics["endpoints"]["/v1/openapi.json"]["requests"], 1)
            self.assertGreaterEqual(metrics["endpoints"]["/v1/audio/transcriptions"]["requests"], 10)

            st_mp, _, raw_mp = _http_request(f"{base}/v1/metrics?format=prometheus")
            self.assertEqual(st_mp, 200)
            prom = raw_mp.decode("utf-8")
            self.assertIn('shobdo_http_requests_total{endpoint="/v1/openapi.json"} 1', prom)
            self.assertIn('shobdo_http_requests_total{endpoint="/v1/audio/transcriptions"}', prom)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_unloaded_ear_returns_503_for_multipart_and_json(self) -> None:
        from shobdo.server import ShobdoBackend, create_server

        srv = create_server("127.0.0.1", 0, backend=ShobdoBackend())
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{port}"
        try:
            mp_body, mp_ct = _build_multipart([("file", _make_wav_bytes(), "a.wav", "audio/wav")])
            st_mp, _, raw_mp = _http_request(
                f"{base}/v1/audio/transcriptions",
                method="POST",
                data=mp_body,
                headers={"Content-Type": mp_ct},
            )
            self.assertEqual(st_mp, 503)
            self.assertIn("error", _strict_json_loads(raw_mp.decode("utf-8")))

            st_js, _, raw_js = _http_request(
                f"{base}/v1/audio/transcriptions",
                method="POST",
                data=json.dumps({"audio_b64": base64.b64encode(b"RIFF0000").decode()}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_js, 503)
            self.assertIn("error", _strict_json_loads(raw_js.decode("utf-8")))
        finally:
            srv.shutdown()
            srv.server_close()


class TestOpenApiSpecAndQuickstart(unittest.TestCase):
    def _extract_server_routes_from_ast(self) -> set[str]:
        server_src = (REPO_ROOT / "shobdo" / "server.py").read_text(encoding="utf-8")
        tree = ast.parse(server_src, filename="shobdo/server.py")
        routes: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("_handle_get", "_handle_post"):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(sub.ops[0], ast.Eq):
                        left, right = sub.left, sub.comparators[0]
                        if (
                            isinstance(left, ast.Name)
                            and left.id == "path"
                            and isinstance(right, ast.Constant)
                            and isinstance(right.value, str)
                            and right.value.startswith("/")
                        ):
                            routes.add(right.value)
        return routes

    def _assert_all_refs_resolve(self, doc: dict) -> None:
        refs: list[str] = []

        def _walk(obj: object) -> None:
            if isinstance(obj, dict):
                self.assertNotIn("nullable", obj, "OpenAPI 3.1.0 must use JSON Schema type arrays instead of 'nullable'")
                if "$ref" in obj:
                    refs.append(str(obj["$ref"]))
                for v in obj.values():
                    _walk(v)
            elif isinstance(obj, list):
                for item in obj:
                    _walk(item)

        _walk(doc)
        self.assertGreater(len(refs), 10)
        for ref in refs:
            self.assertTrue(ref.startswith("#/"), f"Unexpected non-local $ref: {ref!r}")
            cur: object = doc
            for part in ref[2:].split("/"):
                self.assertIsInstance(cur, dict, f"Broken $ref traversal at {part!r} in {ref!r}")
                assert isinstance(cur, dict)
                self.assertIn(part, cur, f"Unresolved $ref target: {ref!r}")
                cur = cur[part]

    def test_live_openapi_endpoint_matches_committed_file_and_covers_all_server_routes(self) -> None:
        from shobdo._version import __version__
        from shobdo.openapi_spec import build_openapi_spec, render_openapi_json
        from shobdo.server import ShobdoBackend, _KNOWN_ENDPOINTS, create_server

        self.assertTrue(OPENAPI_DOC_PATH.is_file(), f"Missing generated OpenAPI file: {OPENAPI_DOC_PATH}")
        committed_raw = OPENAPI_DOC_PATH.read_text(encoding="utf-8")
        committed_spec = _strict_json_loads(committed_raw)
        generated_spec = build_openapi_spec()

        # Exact equality between live generator and committed file
        self.assertEqual(committed_spec, generated_spec)
        self.assertEqual(committed_raw, render_openapi_json(generated_spec))

        # Live GET /v1/openapi.json matches docs/openapi.v1.json identically
        srv = create_server("127.0.0.1", 0, backend=ShobdoBackend())
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            st, hdrs, raw = _http_request(f"http://127.0.0.1:{port}/v1/openapi.json")
            self.assertEqual(st, 200)
            self.assertIn("application/json", hdrs.get("content-type", ""))
            live_spec = _strict_json_loads(raw.decode("utf-8"))
            self.assertEqual(live_spec, committed_spec)
        finally:
            srv.shutdown()
            srv.server_close()

        # OpenAPI 3.1.0 structural invariants
        _assert_all_numbers_finite(committed_spec)
        self.assertEqual(committed_spec["openapi"], "3.1.0")
        self.assertEqual(committed_spec["info"]["version"], __version__)
        self._assert_all_refs_resolve(committed_spec)

        # Every single route in shobdo/server.py is documented in OpenAPI paths (no drift!)
        ast_routes = self._extract_server_routes_from_ast()
        spec_paths = set(committed_spec["paths"].keys())
        self.assertEqual(ast_routes, set(_KNOWN_ENDPOINTS))
        self.assertEqual(spec_paths, ast_routes)

        # Unique operationIds and complete status codes on all POST operations
        op_ids: list[str] = []
        for path, item in committed_spec["paths"].items():
            for method, op in item.items():
                op_ids.append(op["operationId"])
                self.assertIn("200", op["responses"], f"{method.upper()} {path} missing 200 response")
                if method == "post":
                    for code in ("400", "413", "503"):
                        self.assertIn(code, op["responses"], f"POST {path} missing {code} response")
        self.assertEqual(len(op_ids), len(set(op_ids)), f"Duplicate operationIds: {op_ids}")

        # /v1/audio/transcriptions documents BOTH application/json and multipart/form-data + text/plain
        tr_post = committed_spec["paths"]["/v1/audio/transcriptions"]["post"]
        tr_req_content = tr_post["requestBody"]["content"]
        self.assertIn("multipart/form-data", tr_req_content)
        self.assertIn("application/json", tr_req_content)
        tr_200_content = tr_post["responses"]["200"]["content"]
        self.assertIn("application/json", tr_200_content)
        self.assertIn("text/plain", tr_200_content)

    def test_openapi_spec_cli_check_write_and_drift_detection(self) -> None:
        # Committed docs/openapi.v1.json passes --check
        res_ok = subprocess.run(
            [sys.executable, "-m", "shobdo.openapi_spec", "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr + res_ok.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_spec = Path(tmp) / "openapi.tmp.json"
            res_w = subprocess.run(
                [sys.executable, "-m", "shobdo.openapi_spec", "--write", "--output", str(tmp_spec)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(res_w.returncode, 0, res_w.stderr + res_w.stdout)
            self.assertEqual(tmp_spec.read_text(encoding="utf-8"), OPENAPI_DOC_PATH.read_text(encoding="utf-8"))

            res_c = subprocess.run(
                [sys.executable, "-m", "shobdo.openapi_spec", "--check", "--output", str(tmp_spec)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(res_c.returncode, 0, res_c.stderr + res_c.stdout)

            # Mutating file triggers non-zero drift exit
            tmp_spec.write_text('{"openapi": "3.0.0"}\n', encoding="utf-8")
            res_drift = subprocess.run(
                [sys.executable, "-m", "shobdo.openapi_spec", "--check", "--output", str(tmp_spec)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(res_drift.returncode, 1)
            self.assertIn("drift", res_drift.stderr.lower())

    def test_openai_sdk_quickstart_dry_run_completes_fast(self) -> None:
        self.assertTrue(QUICKSTART_PATH.is_file(), f"Missing quickstart: {QUICKSTART_PATH}")
        src = QUICKSTART_PATH.read_text(encoding="utf-8")
        self.assertIn("from openai import OpenAI", src)

        t0 = time.perf_counter()
        res_txt = subprocess.run(
            [sys.executable, str(QUICKSTART_PATH), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        elapsed = time.perf_counter() - t0
        self.assertEqual(res_txt.returncode, 0, res_txt.stderr + res_txt.stdout)
        self.assertIn("DRY-RUN OK", res_txt.stdout)
        self.assertLess(elapsed, 5.0, f"Dry-run quickstart unexpectedly slow: {elapsed:.2f}s")

        res_json = subprocess.run(
            [sys.executable, str(QUICKSTART_PATH), "--dry-run", "--nbest-lm", "--response-format", "verbose_json", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        self.assertEqual(res_json.returncode, 0, res_json.stderr + res_json.stdout)
        payload = _strict_json_loads(res_json.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["openapi_version"], "3.1.0")
        self.assertGreater(payload["tts_wav_bytes"], 44)
        self.assertTrue(payload["text_plain_verified"])
        self.assertTrue(payload["asr_payload"]["lm_rescored"])

    def test_zero_em_dashes_and_no_cgi_import_in_owned_files(self) -> None:
        owned = (
            "shobdo/server.py",
            "shobdo/openapi_spec.py",
            "docs/openapi.v1.json",
            "examples/openai_sdk_quickstart.py",
            "tests/test_openapi_and_multipart.py",
        )
        for rel in owned:
            content = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", content, f"Found forbidden em-dash in {rel}")
            if rel.endswith(".py"):
                tree = ast.parse(content, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotEqual(alias.name, "cgi", f"Forbidden deprecated `cgi` import in {rel}")
                    elif isinstance(node, ast.ImportFrom):
                        self.assertNotEqual(node.module, "cgi", f"Forbidden deprecated `cgi` import in {rel}")


if __name__ == "__main__":
    unittest.main()
