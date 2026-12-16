"""Comprehensive unittest suite for Shobdo MCP Server (`shobdo.mcp_server`) and Batch Engine (`shobdo.batch`)."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

from shobdo.batch import BATCH_MODES, build_input_manifest, run_batch_job
from shobdo.mcp_server import (
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE,
    SENSE_MODES,
    EngineRegistry,
    ShobdoMCPServer,
    strict_json_dumps,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_tiny_wav(path: Path, *, sample_rate: int = 16000, n_frames: int = 800) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = struct.pack(f"<{n_frames}h", *([0] * n_frames))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return path


def _write_tiny_png(path: Path) -> Path:
    """Write a minimal valid 1x1 RGB PNG byte sequence using pure stdlib."""
    import zlib

    path.parent.mkdir(parents=True, exist_ok=True)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    idat = _chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
    iend = _chunk(b"IEND", b"")
    path.write_bytes(sig + ihdr + idat + iend)
    return path


class _MockSense:
    meta = {"encoder_file": "shobdo-sense-encoder-int8.onnx", "config": {"enc_loops": 4}}

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.last_telemetry: dict | None = None

    def run_with_details(
        self,
        text: str,
        mode: str = "<bn>",
        max_new_tokens: int = 128,
        beam_size: int = 1,
        mix_bias: float = 1.5,
        length_penalty: float = 1.0,
        act_early_exit: bool | None = None,
        exit_loop: int | None = None,
    ) -> dict:
        self.calls.append(
            {
                "text": text,
                "mode": mode,
                "max_new_tokens": max_new_tokens,
                "beam_size": beam_size,
                "act_early_exit": act_early_exit,
                "exit_loop": exit_loop,
            }
        )
        out = f"[{mode}] বাংলা:{text}"
        rec_loop = 2 if mode in ("<g2p>", "<roman>") else 4
        tel = {
            "text": out,
            "mode": mode,
            "enc_loops": 4,
            "recommended_exit_loop": rec_loop,
            "estimated_flops_saved_pct": round((4 - rec_loop) / 4.0 * 100.0, 1),
            "act_exit_loop": exit_loop or rec_loop,
            "act_sliced_used": rec_loop < 4,
            "act_realized_flops_saved_pct": round((4 - rec_loop) / 4.0 * 100.0, 1) if rec_loop < 4 else 0.0,
            "act_encoder_file": f"shobdo-sense-encoder-loop{rec_loop}-int8.onnx" if rec_loop < 4 else "shobdo-sense-encoder-int8.onnx",
            "encode_ms": 4.2,
            "decode_ms": 6.8,
        }
        self.last_telemetry = tel
        return tel

    def run(self, text: str, mode: str = "<bn>", **kwargs) -> str:
        return self.run_with_details(text, mode=mode, **kwargs)["text"]


class _MockVoice:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def speak_to_wav(
        self,
        text: str,
        output_path: Path,
        voice: str = "female",
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        ssml: bool | None = None,
    ) -> Path:
        self.calls.append(
            {
                "text": text,
                "output_path": str(output_path),
                "voice": voice,
                "speed": speed,
                "pitch_shift": pitch_shift,
                "pitch_range": pitch_range,
                "ssml": ssml,
            }
        )
        return _write_tiny_wav(Path(output_path), sample_rate=24000, n_frames=2400)


class _MockEar:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transcribe_with_details(
        self,
        audio_path: Path,
        sample_rate: int = 16000,
        beam_size: int = 8,
        nbest_lm: bool | None = None,
        lm_path: Path | None = None,
        lm_weight: float | None = None,
        word_bonus: float | None = None,
    ) -> dict:
        self.calls.append(
            {
                "audio_path": str(audio_path),
                "sample_rate": sample_rate,
                "beam_size": beam_size,
                "nbest_lm": nbest_lm,
                "lm_path": str(lm_path) if lm_path is not None else None,
                "lm_weight": lm_weight,
                "word_bonus": word_bonus,
            }
        )
        return {
            "text": "আমি বাংলায় গান গাই",
            "beam_size": beam_size,
            "lm_rescored": bool(nbest_lm),
            "lm_type": "kn3" if nbest_lm else "none",
            "lm_weight": 0.45 if lm_weight is None else lm_weight,
            "word_bonus": 0.25 if word_bonus is None else word_bonus,
            "lm_path": str(lm_path) if lm_path is not None else None,
            "nbest": [
                {"text": "আমি বাংলায় গান গাই", "score": -1.25},
                {"text": "আমি বাংলাই গান গাই", "score": -2.10},
            ],
        }


class _MockRead:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def read_image(self, image_path: Path, sense=None, conf_threshold: float = 0.92) -> list[dict]:
        self.calls.append(
            {
                "image_path": str(image_path),
                "has_sense": sense is not None,
                "conf_threshold": conf_threshold,
            }
        )
        line_text = "বাংলাদেশ সুন্দর"
        if sense is not None:
            line_text = sense.run(line_text, mode="<fix>")
        return [
            {"text": line_text, "conf": 0.965, "box": [4, 2, 180, 34]},
            {"text": "শব্দ এআই", "conf": 0.981, "box": [4, 40, 120, 70]},
        ]


class TestMCPProtocolAndZeroDepTools(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        self.allowed_root = self.tmp_root / "workspace"
        self.output_dir = self.tmp_root / "mcp_out"
        self.models_dir = self.tmp_root / "models"
        self.allowed_root.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_protocol_handshake_ping_tools_and_resources(self) -> None:
        server = ShobdoMCPServer(
            models_dir=self.models_dir,
            output_dir=self.output_dir,
            allowed_root=self.allowed_root,
            auto_load=False,
        )

        # Initialize with 2024-11-05
        init_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
            }
        )
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "shobdo-mcp")
        self.assertIn("tools", init_resp["result"]["capabilities"])
        self.assertIn("resources", init_resp["result"]["capabilities"])

        # Initialize with 2025-03-26
        init_resp2 = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": "init-2",
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            }
        )
        assert init_resp2 is not None
        self.assertEqual(init_resp2["result"]["protocolVersion"], "2025-03-26")

        # Notification emits no response
        self.assertIsNone(server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))

        # Ping
        ping_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert ping_resp is not None
        self.assertEqual(ping_resp["result"], {})

        # tools/list returns all 13 strictly typed schemas
        tools_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        assert tools_resp is not None
        tools = tools_resp["result"]["tools"]
        names = [t["name"] for t in tools]
        self.assertEqual(
            names,
            [
                "shobdo_phonemize",
                "shobdo_normalize",
                "shobdo_sense",
                "shobdo_speak_wav",
                "shobdo_transcribe_wav",
                "shobdo_read_image",
                "shobdo_models_info",
                "shobdo_doctor",
                "shobdo_enhance_wav",
                "shobdo_diarize_wav",
                "shobdo_verify_speaker",
                "shobdo_bridge_embed",
                "shobdo_bridge_search",
            ],
        )
        for tool in tools:
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertFalse(tool["inputSchema"]["additionalProperties"])

        # resources/list and resources/read
        res_list = server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})
        assert res_list is not None
        uris = [r["uri"] for r in res_list["result"]["resources"]]
        self.assertIn("shobdo://registry/v2", uris)
        self.assertIn("shobdo://phonology/rules-v2", uris)
        self.assertIn("shobdo://sense/modes", uris)
        self.assertIn("shobdo://server/status", uris)

        for uri in uris:
            read_resp = server.handle_message(
                {"jsonrpc": "2.0", "id": f"r-{uri}", "method": "resources/read", "params": {"uri": uri}}
            )
            assert read_resp is not None
            contents = read_resp["result"]["contents"]
            self.assertEqual(len(contents), 1)
            self.assertEqual(contents[0]["uri"], uri)
            parsed = json.loads(contents[0]["text"])
            self.assertIsInstance(parsed, dict)

        # Unknown resource / method / tool / NaN / parse errors
        bad_uri = server.handle_message(
            {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "file:///etc/passwd"}}
        )
        assert bad_uri is not None
        self.assertEqual(bad_uri["error"]["code"], ERR_INVALID_PARAMS)

        bad_method = server.handle_message({"jsonrpc": "2.0", "id": 6, "method": "nope/method"})
        assert bad_method is not None
        self.assertEqual(bad_method["error"]["code"], ERR_METHOD_NOT_FOUND)

        bad_tool = server.handle_message(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "shobdo_unknown", "arguments": {}}}
        )
        assert bad_tool is not None
        self.assertEqual(bad_tool["error"]["code"], ERR_INVALID_PARAMS)

        bad_json = json.loads(server.handle_line("{not valid json") or "{}")
        self.assertEqual(bad_json["error"]["code"], ERR_PARSE)

        nan_json = json.loads(server.handle_line('{"jsonrpc":"2.0","id":8,"method":"ping","params":{"x":NaN}}') or "{}")
        self.assertEqual(nan_json["error"]["code"], ERR_PARSE)

        bad_ver = server.handle_message({"jsonrpc": "1.0", "id": 9, "method": "ping"})
        assert bad_ver is not None
        self.assertEqual(bad_ver["error"]["code"], ERR_INVALID_REQUEST)

    def test_zero_dep_phonemize_normalize_models_info_and_doctor(self) -> None:
        server = ShobdoMCPServer(
            models_dir=self.models_dir,
            output_dir=self.output_dir,
            allowed_root=self.allowed_root,
            auto_load=False,
        )

        # shobdo_phonemize
        ph_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "shobdo_phonemize",
                    "arguments": {"text": "বিজ্ঞান", "rules": "v2", "schema": 2, "include_trace": True},
                },
            }
        )
        assert ph_resp is not None
        self.assertFalse(ph_resp["result"]["isError"])
        ph_data = json.loads(ph_resp["result"]["content"][0]["text"])
        self.assertEqual(ph_data["rules"], "v2")
        self.assertEqual(ph_data["schema"], 2)
        self.assertTrue(ph_data["ipa"].startswith("/") and ph_data["ipa"].endswith("/"))
        self.assertEqual(len(ph_data["symbols"]), len(ph_data["token_ids"]))
        self.assertEqual(len(ph_data["weights"]), len(ph_data["token_ids"]))
        self.assertIn("g", ph_data["phonemes"])
        self.assertIn("trace", ph_data)

        # shobdo_normalize (decomposed nukta + currency + Latin)
        norm_in = "ব\u09be\u09a1\u09bc\u09bf ৳২৫,০০০ এবং CPU।"
        norm_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "shobdo_normalize", "arguments": {"text": norm_in}},
            }
        )
        assert norm_resp is not None
        self.assertFalse(norm_resp["result"]["isError"])
        norm_data = json.loads(norm_resp["result"]["content"][0]["text"])
        self.assertIn("বা\u09dcি", norm_data["nfc_nukta_text"])
        self.assertIn("পঁচিশ হাজার", norm_data["normalized_text"])
        self.assertGreaterEqual(norm_data["script_audit"]["input"]["decomposed_nukta_count"], 1)
        self.assertEqual(norm_data["script_audit"]["output"]["decomposed_nukta_count"], 0)
        self.assertIn("CPU", norm_data["romanization_audit"]["latin_tokens"])
        self.assertTrue(len(norm_data["trace"]) >= 2)

        # shobdo_models_info
        mod_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "shobdo_models_info", "arguments": {"verify_sha256": True}},
            }
        )
        assert mod_resp is not None
        self.assertFalse(mod_resp["result"]["isError"])
        mod_data = json.loads(mod_resp["result"]["content"][0]["text"])
        self.assertEqual(mod_data["schema_version"], 2)
        self.assertEqual(set(mod_data["families"].keys()), {"voice", "sense", "ear", "read"})
        self.assertEqual(mod_data["summary"]["present_files"], 0)

        # shobdo_doctor (real zero-dep run on empty models_dir)
        doc_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "shobdo_doctor", "arguments": {"verify_sha256": False, "check_onnx_ops": False}},
            }
        )
        assert doc_resp is not None
        self.assertFalse(doc_resp["result"]["isError"])
        doc_data = json.loads(doc_resp["result"]["content"][0]["text"])
        self.assertIn(doc_data["status"], ("healthy", "degraded", "error"))
        self.assertGreaterEqual(doc_data["summary"]["probes_passed"], 1)

    def test_piped_stdio_subprocess_phonemize_and_models_info(self) -> None:
        req_lines = [
            strict_json_dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "sub", "version": "1"}},
                }
            ),
            strict_json_dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            strict_json_dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            strict_json_dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "shobdo_phonemize", "arguments": {"text": "স্বাধীন বাংলা"}},
                }
            ),
            strict_json_dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "shobdo_models_info", "arguments": {"verify_sha256": False, "family": "voice"}},
                }
            ),
        ]
        stdin_payload = "\n".join(req_lines) + "\n"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "shobdo.mcp_server",
                "--models-dir",
                str(self.models_dir),
                "--output-dir",
                str(self.output_dir),
                "--allowed-root",
                str(self.allowed_root),
                "--no-autoload",
            ],
            input=stdin_payload,
            text=True,
            capture_output=True,
            cwd=str(REPO_ROOT),
            env=env,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        # 4 requests with IDs -> exactly 4 JSON-RPC responses (notification produced none)
        self.assertEqual(len(out_lines), 4)
        resps = [json.loads(ln) for ln in out_lines]
        self.assertEqual([r["id"] for r in resps], [1, 2, 3, 4])
        self.assertEqual(resps[0]["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(resps[1]["result"], {})

        ph_payload = json.loads(resps[2]["result"]["content"][0]["text"])
        self.assertGreater(ph_payload["token_count"], 4)
        self.assertTrue(ph_payload["ipa"].startswith("/"))

        mod_payload = json.loads(resps[3]["result"]["content"][0]["text"])
        self.assertEqual(list(mod_payload["families"].keys()), ["voice"])


class TestMCPMockedEnginesAndSandboxSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        self.allowed_root = self.tmp_root / "allowed"
        self.outside_root = self.tmp_root / "outside"
        self.output_dir = self.tmp_root / "output"
        self.models_dir = self.tmp_root / "models"
        for d in (self.allowed_root, self.outside_root, self.output_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.mock_sense = _MockSense()
        self.mock_voice = _MockVoice()
        self.mock_ear = _MockEar()
        self.mock_read = _MockRead()
        self.registry = EngineRegistry(
            voice=self.mock_voice,
            sense=self.mock_sense,
            ear=self.mock_ear,
            read=self.mock_read,
            models_dir=self.models_dir,
            auto_load=False,
        )
        self.server = ShobdoMCPServer(
            models_dir=self.models_dir,
            output_dir=self.output_dir,
            allowed_root=self.allowed_root,
            registry=self.registry,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_mocked_sense_all_10_modes_and_act_telemetry(self) -> None:
        for idx, mode in enumerate(SENSE_MODES, 1):
            resp = self.server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {
                        "name": "shobdo_sense",
                        "arguments": {"text": "ami bangla likhi", "mode": mode, "beam_size": 2},
                    },
                }
            )
            assert resp is not None
            self.assertFalse(resp["result"]["isError"])
            data = json.loads(resp["result"]["content"][0]["text"])
            self.assertEqual(data["mode"], mode)
            self.assertIn(mode, data["output"])
            tel = data["act_telemetry"]
            self.assertEqual(tel["enc_loops"], 4)
            if mode in ("<g2p>", "<roman>"):
                self.assertEqual(tel["recommended_exit_loop"], 2)
                self.assertEqual(tel["estimated_flops_saved_pct"], 50.0)
            else:
                self.assertIn("recommended_exit_loop", tel)
        self.assertEqual(len(self.mock_sense.calls), 10)

        # Invalid mode rejected with -32602
        bad = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "shobdo_sense", "arguments": {"text": "hi", "mode": "<invalid>"}},
            }
        )
        assert bad is not None
        self.assertEqual(bad["error"]["code"], ERR_INVALID_PARAMS)

    def test_mocked_speak_wav_transcribe_wav_and_read_image(self) -> None:
        # 1. shobdo_speak_wav writes strictly inside output_dir
        speak_resp = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "shobdo_speak_wav",
                    "arguments": {
                        "text": "আমি বাংলায় গান গাই।",
                        "output_path": "clips/hello.wav",
                        "voice": "bd_female",
                        "speed": 1.05,
                    },
                },
            }
        )
        assert speak_resp is not None
        self.assertFalse(speak_resp["result"]["isError"])
        sp_data = json.loads(speak_resp["result"]["content"][0]["text"])
        out_wav = Path(sp_data["output_path"])
        self.assertTrue(out_wav.is_file())
        self.assertTrue(out_wav.resolve().is_relative_to(self.output_dir.resolve()))
        self.assertEqual(sp_data["sample_rate"], 24000)
        self.assertGreater(sp_data["bytes"], 44)
        self.assertEqual(sp_data["relative_path"], "clips/hello.wav")

        # 2. shobdo_transcribe_wav inside allowed_root with KN3-LM auto-discovery
        wav_in = _write_tiny_wav(self.allowed_root / "audio" / "sample.wav", sample_rate=16000, n_frames=1600)
        kn3_lm = self.models_dir / "shobdo-ear-kn3-lm.json.gz"
        kn3_lm.write_bytes(b"mock-kn3")
        ear_resp = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "shobdo_transcribe_wav",
                    "arguments": {"audio_path": "audio/sample.wav", "beam_size": 8, "nbest_lm": True},
                },
            }
        )
        assert ear_resp is not None
        self.assertFalse(ear_resp["result"]["isError"])
        ear_data = json.loads(ear_resp["result"]["content"][0]["text"])
        self.assertEqual(ear_data["text"], "আমি বাংলায় গান গাই")
        self.assertEqual(Path(ear_data["audio_path"]).resolve(), wav_in.resolve())
        self.assertTrue(ear_data["telemetry"]["lm_rescored"])
        self.assertEqual(ear_data["telemetry"]["lm_type"], "kn3")
        self.assertEqual(ear_data["telemetry"]["beam_size"], 8)

        # 3. shobdo_read_image inside allowed_root (with and without Sense <fix>)
        img_in = _write_tiny_png(self.allowed_root / "scans" / "page1.png")
        read_resp = self.server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "shobdo_read_image",
                    "arguments": {"image_path": "scans/page1.png", "conf_threshold": 0.92, "use_sense_fix": True},
                },
            }
        )
        assert read_resp is not None
        self.assertFalse(read_resp["result"]["isError"])
        rd_data = json.loads(read_resp["result"]["content"][0]["text"])
        self.assertEqual(rd_data["line_count"], 2)
        self.assertEqual(Path(rd_data["image_path"]).resolve(), img_in.resolve())
        self.assertTrue(rd_data["sense_fix_enabled"])
        self.assertIn("<fix>", rd_data["lines"][0]["text"])

    def test_sandbox_rejects_traversal_null_bytes_and_symlink_escapes(self) -> None:
        outside_wav = _write_tiny_wav(self.outside_root / "secret.wav")
        outside_png = _write_tiny_png(self.outside_root / "secret.png")

        # Create symlink files & symlinked dirs escaping sandboxes
        symlink_wav = self.allowed_root / "link_escape.wav"
        symlink_wav.symlink_to(outside_wav)
        symlink_png = self.allowed_root / "link_escape.png"
        symlink_png.symlink_to(outside_png)
        symlink_dir_in = self.allowed_root / "dir_escape"
        symlink_dir_in.symlink_to(self.outside_root)

        symlink_out_file = self.output_dir / "escape_out.wav"
        symlink_out_file.symlink_to(self.outside_root / "pwned.wav")
        symlink_out_dir = self.output_dir / "escape_dir"
        symlink_out_dir.symlink_to(self.outside_root)

        # Speak WAV sandbox attacks -> all must return JSON-RPC -32602
        bad_speak_paths = [
            "../outside.wav",
            "..\\outside.wav",
            "sub/../../outside.wav",
            "good\x00evil.wav",
            str(self.outside_root / "abs_escape.wav"),
            "escape_out.wav",
            "escape_dir/pwned.wav",
            "evil.sh",
        ]
        for idx, bad_path in enumerate(bad_speak_paths, 100):
            resp = self.server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": "shobdo_speak_wav", "arguments": {"text": "বাংলা", "output_path": bad_path}},
                }
            )
            assert resp is not None
            self.assertIn("error", resp, msg=f"Expected error for speak output_path={bad_path!r}")
            self.assertEqual(resp["error"]["code"], ERR_INVALID_PARAMS, msg=f"path={bad_path!r}")
        self.assertEqual(len(self.mock_voice.calls), 0)
        self.assertFalse((self.outside_root / "pwned.wav").exists())

        # Transcribe WAV sandbox attacks -> all must return JSON-RPC -32602
        bad_audio_paths = [
            "../outside/secret.wav",
            "..\\outside\\secret.wav",
            "audio\x00.wav",
            str(outside_wav),
            "link_escape.wav",
            "dir_escape/secret.wav",
        ]
        for idx, bad_path in enumerate(bad_audio_paths, 200):
            resp = self.server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": "shobdo_transcribe_wav", "arguments": {"audio_path": bad_path}},
                }
            )
            assert resp is not None
            self.assertIn("error", resp, msg=f"Expected error for audio_path={bad_path!r}")
            self.assertEqual(resp["error"]["code"], ERR_INVALID_PARAMS, msg=f"path={bad_path!r}")
        self.assertEqual(len(self.mock_ear.calls), 0)

        # Read image sandbox attacks -> all must return JSON-RPC -32602
        bad_img_paths = [
            "../outside/secret.png",
            "scans\x00.png",
            str(outside_png),
            "link_escape.png",
            "dir_escape/secret.png",
        ]
        for idx, bad_path in enumerate(bad_img_paths, 300):
            resp = self.server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": "shobdo_read_image", "arguments": {"image_path": bad_path}},
                }
            )
            assert resp is not None
            self.assertIn("error", resp, msg=f"Expected error for image_path={bad_path!r}")
            self.assertEqual(resp["error"]["code"], ERR_INVALID_PARAMS, msg=f"path={bad_path!r}")
        self.assertEqual(len(self.mock_read.calls), 0)

    def test_in_process_serve_stdio_eof_shutdown(self) -> None:
        buf_in = io.StringIO(
            strict_json_dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n\n"
        )
        buf_out = io.StringIO()
        rc = self.server.serve_stdio(stdin=buf_in, stdout=buf_out)
        self.assertEqual(rc, 0)
        lines = [ln for ln in buf_out.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["result"], {})


class TestResumableBatchEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_jsonl(self, path: Path, rows: list[dict | str]) -> Path:
        lines = [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in rows]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_phonemize_batch_full_run_and_resume_idempotency(self) -> None:
        in_jsonl = self._write_jsonl(
            self.tmp_root / "phon_in.jsonl",
            [
                {"id": "p1", "text": "বিজ্ঞান"},
                {"id": "p2", "text": "স্বাধীন বাংলা"},
                {"id": "p3", "text": "৳২৫০ টাকা"},
            ],
        )
        out_jsonl = self.tmp_root / "phon_out.jsonl"
        rep_json = self.tmp_root / "phon_report.json"

        summary1 = run_batch_job(
            mode="phonemize",
            input_path=in_jsonl,
            output_path=out_jsonl,
            report_path=rep_json,
            resume=False,
        )
        self.assertEqual(summary1["total"], 3)
        self.assertEqual(summary1["processed"], 3)
        self.assertEqual(summary1["skipped_resumed"], 0)
        self.assertEqual(summary1["failed"], 0)
        self.assertGreater(summary1["items_per_sec"], 0.0)
        self.assertGreaterEqual(summary1["p95_ms"], summary1["p50_ms"])
        self.assertEqual(len(summary1["input_sha256"]), 64)
        self.assertTrue(rep_json.is_file())

        rows1 = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual([r["id"] for r in rows1], ["p1", "p2", "p3"])
        for row in rows1:
            self.assertEqual(row["status"], "ok")
            self.assertGreaterEqual(row["latency_ms"], 0.0)
            self.assertTrue(row["result"]["ipa"].startswith("/"))

        # Re-running with resume=True skips all 3 already-completed IDs without duplicating rows
        summary2 = run_batch_job(
            mode="phonemize",
            input_path=in_jsonl,
            output_path=out_jsonl,
            resume=True,
        )
        self.assertEqual(summary2["total"], 3)
        self.assertEqual(summary2["processed"], 0)
        self.assertEqual(summary2["skipped_resumed"], 3)
        self.assertEqual(summary2["failed"], 0)
        self.assertEqual(summary2["input_sha256"], summary1["input_sha256"])
        self.assertEqual(summary2["manifest"]["manifest_sha256"], summary1["manifest"]["manifest_sha256"])
        rows2 = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(rows2), 3)

    def test_partial_resume_with_truncated_line_and_continue_on_error(self) -> None:
        in_jsonl = self._write_jsonl(
            self.tmp_root / "sense_in.jsonl",
            [
                {"id": "s1", "text": "ami bhalo achi"},
                {"id": "s2", "text": "TRIGGER_FAIL"},
                {"id": "s3", "text": "dhaka boro shohor"},
                "{broken json line",
            ],
        )
        out_jsonl = self.tmp_root / "sense_out.jsonl"

        seen_ids: list[str] = []

        def flaky_runner(item: dict) -> dict:
            seen_ids.append(item["id"])
            if item["text"] == "TRIGGER_FAIL":
                raise RuntimeError("simulated inference failure")
            return {"output": f"OK:{item['text']}"}

        # Run 1: continue_on_error=True processes s1, s3 and records errors for s2 and line-4
        sum1 = run_batch_job(
            mode="sense",
            input_path=in_jsonl,
            output_path=out_jsonl,
            resume=False,
            continue_on_error=True,
            runner=flaky_runner,
        )
        self.assertEqual(sum1["total"], 4)
        self.assertEqual(sum1["processed"], 2)
        self.assertEqual(sum1["failed"], 2)
        self.assertEqual(sum1["skipped_resumed"], 0)
        self.assertEqual(seen_ids, ["s1", "s2", "s3"])

        # Simulate a crash mid-write by appending a truncated line without newline
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write('{"id":"partial_crash","status":')

        # Run 2: fix flaky runner and resume -> s1 & s3 skipped, s2 retried and succeeds, line-4 isolated
        retried_ids: list[str] = []

        def fixed_runner(item: dict) -> dict:
            retried_ids.append(item["id"])
            return {"output": f"FIXED:{item['text']}"}

        sum2 = run_batch_job(
            mode="sense",
            input_path=in_jsonl,
            output_path=out_jsonl,
            resume=True,
            continue_on_error=True,
            runner=fixed_runner,
        )
        self.assertEqual(sum2["skipped_resumed"], 2)
        self.assertEqual(sum2["processed"], 1)
        self.assertEqual(sum2["failed"], 1)
        self.assertEqual(retried_ids, ["s2"])

        # Fail-fast when continue_on_error=False
        with self.assertRaises(RuntimeError):
            run_batch_job(
                mode="sense",
                input_path=self._write_jsonl(self.tmp_root / "failfast.jsonl", [{"id": "f1", "text": "TRIGGER_FAIL"}]),
                output_path=self.tmp_root / "failfast_out.jsonl",
                continue_on_error=False,
                runner=flaky_runner,
            )

    def test_all_five_modes_via_injected_engines_and_cli_smoke(self) -> None:
        self.assertEqual(BATCH_MODES, ("phonemize", "sense", "voice", "ear", "read"))

        mock_sense = _MockSense()
        mock_voice = _MockVoice()
        mock_ear = _MockEar()
        mock_read = _MockRead()

        allowed_root = self.tmp_root / "media"
        wav_file = _write_tiny_wav(allowed_root / "a1.wav")
        png_file = _write_tiny_png(allowed_root / "img1.png")
        wav_out_dir = self.tmp_root / "wav_out"

        # sense via engines
        s_sum = run_batch_job(
            mode="sense",
            input_path=self._write_jsonl(self.tmp_root / "m_sense.jsonl", [{"id": "1", "text": "bangla", "mode": "<roman>"}]),
            output_path=self.tmp_root / "m_sense_out.jsonl",
            engines={"sense": mock_sense},
        )
        self.assertEqual(s_sum["processed"], 1)

        # voice via engines (writes WAV inside wav_out_dir)
        v_sum = run_batch_job(
            mode="voice",
            input_path=self._write_jsonl(self.tmp_root / "m_voice.jsonl", [{"id": "clip_1", "text": "নমস্কার"}]),
            output_path=self.tmp_root / "m_voice_out.jsonl",
            output_dir=wav_out_dir,
            engines={"voice": mock_voice},
        )
        self.assertEqual(v_sum["processed"], 1)
        self.assertTrue((wav_out_dir / "clip_1.wav").is_file())

        # ear via engines with sandbox allowed_root
        e_sum = run_batch_job(
            mode="ear",
            input_path=self._write_jsonl(self.tmp_root / "m_ear.jsonl", [{"id": "e1", "path": "a1.wav", "nbest_lm": True}]),
            output_path=self.tmp_root / "m_ear_out.jsonl",
            allowed_root=allowed_root,
            engines={"ear": mock_ear},
        )
        self.assertEqual(e_sum["processed"], 1)
        self.assertEqual(Path(mock_ear.calls[0]["audio_path"]).resolve(), wav_file.resolve())

        # read via engines with sandbox allowed_root
        r_sum = run_batch_job(
            mode="read",
            input_path=self._write_jsonl(self.tmp_root / "m_read.jsonl", [{"id": "r1", "path": "img1.png"}]),
            output_path=self.tmp_root / "m_read_out.jsonl",
            allowed_root=allowed_root,
            engines={"read": mock_read},
        )
        self.assertEqual(r_sum["processed"], 1)
        self.assertEqual(Path(mock_read.calls[0]["image_path"]).resolve(), png_file.resolve())

        # Deterministic manifest check
        m1 = build_input_manifest(self.tmp_root / "m_sense.jsonl", mode="sense", total_records=1)
        m2 = build_input_manifest(self.tmp_root / "m_sense.jsonl", mode="sense", total_records=1)
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])

        # Real CLI smoke test: python3 -m shobdo.batch --mode phonemize
        cli_in = self._write_jsonl(self.tmp_root / "cli_in.jsonl", [{"id": "c1", "text": "বাংলাদেশ"}])
        cli_out = self.tmp_root / "cli_out.jsonl"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "shobdo.batch",
                "--mode",
                "phonemize",
                "--input",
                str(cli_in),
                "--output",
                str(cli_out),
            ],
            text=True,
            capture_output=True,
            cwd=str(REPO_ROOT),
            env=env,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        cli_summary = json.loads(proc.stdout)
        self.assertEqual(cli_summary["processed"], 1)
        self.assertEqual(cli_summary["failed"], 0)


class TestHygieneZeroEmDashAndStdlibTopLevel(unittest.TestCase):
    def test_zero_em_dashes_in_created_python_and_doc_files(self) -> None:
        targets = (
            REPO_ROOT / "shobdo" / "mcp_server.py",
            REPO_ROOT / "shobdo" / "batch.py",
            REPO_ROOT / "tests" / "test_mcp_and_batch.py",
            REPO_ROOT / "docs" / "MCP_AND_AGENT_INTEGRATION.md",
        )
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, msg=f"Unicode em-dash found in {path}")

    def test_top_level_imports_are_stdlib_only(self) -> None:
        stdlib_names = set(sys.stdlib_module_names) | {"__future__"}
        for rel in ("shobdo/mcp_server.py", "shobdo/batch.py"):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertIn(top, stdlib_names, msg=f"Non-stdlib top-level import {top!r} in {rel}")
                elif isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0, msg=f"Relative top-level import in {rel}")
                    assert node.module is not None
                    top = node.module.split(".", 1)[0]
                    self.assertIn(top, stdlib_names, msg=f"Non-stdlib top-level import {top!r} in {rel}")

    def test_docs_contains_all_four_client_configs_and_tools(self) -> None:
        doc = (REPO_ROOT / "docs" / "MCP_AND_AGENT_INTEGRATION.md").read_text(encoding="utf-8")
        for client in ("Claude Desktop", "Cursor", "Antigravity", "VS Code"):
            self.assertIn(client, doc)
        for tool in (
            "shobdo_phonemize",
            "shobdo_normalize",
            "shobdo_sense",
            "shobdo_speak_wav",
            "shobdo_transcribe_wav",
            "shobdo_read_image",
            "shobdo_models_info",
            "shobdo_doctor",
        ):
            self.assertIn(tool, doc)
        self.assertIn("shobdo.batch", doc)
        self.assertIn("-32602", doc)


if __name__ == "__main__":
    unittest.main()
