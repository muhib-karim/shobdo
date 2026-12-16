"""Unit & integration tests for Shobdo-Bench v4.0 (Axes 13-16), Frontier v4 Charts (#37-#42), and New Modality Ecosystem Wiring."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _write_wave(path: Path, samples: list[float], sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = [max(-32767, min(32767, int(round(x * 32767.0)))) for x in samples]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))
    return path


class TestBenchV4AndFrontierCharts(unittest.TestCase):
    def test_axes_13_to_16_and_backward_compat(self) -> None:
        from bench import axis_13_embed_and_bridge, axis_14_guard_safety, axis_15_clear_and_echo, axis_16_ten_modality_platonic
        from bench.runner import AXES, AXES_V2, AXES_V3, AXES_V4, list_axes, run_suite

        self.assertEqual(len(AXES), 8)
        self.assertEqual(len(AXES_V2), 10)
        self.assertEqual(len(AXES_V3), 12)
        self.assertEqual(len(AXES_V4), 16)
        self.assertEqual(len(list_axes("v1")), 8)
        self.assertEqual(len(list_axes("v2")), 10)
        self.assertEqual(len(list_axes("v3")), 12)
        self.assertEqual(len(list_axes("v4")), 16)
        self.assertEqual([a["id"] for a in list_axes("v4")], list(range(1, 17)))

        r13 = axis_13_embed_and_bridge.run()
        self.assertEqual(r13["axis"], 13)
        self.assertEqual(r13["status"], "ok")
        self.assertTrue(r13["gates"]["unit_probes_ok"])
        json.dumps(r13, ensure_ascii=False, allow_nan=False)

        r14 = axis_14_guard_safety.run()
        self.assertEqual(r14["axis"], 14)
        self.assertEqual(r14["status"], "ok")
        self.assertTrue(r14["gates"]["guard_all_gates_passed"])
        json.dumps(r14, ensure_ascii=False, allow_nan=False)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Missing clear/echo -> clean pending_colab_telemetry with passing unit probes
            r15_miss = axis_15_clear_and_echo.run(clear_path=tdir / "no_clear.json", echo_path=tdir / "no_echo.json")
            self.assertEqual(r15_miss["axis"], 15)
            self.assertEqual(r15_miss["status"], "pending_colab_telemetry")
            self.assertTrue(r15_miss["gates"]["unit_probes_ok"])

            # Synthetic passing clear & echo fixtures -> status == ok
            clr_p = tdir / "clear_v1.json"
            ech_p = tdir / "echo_v1.json"
            clr_p.write_text(json.dumps({
                "dry_run": False,
                "onnx_export": {"size_mb": 1.85},
                "metrics": {"mean_si_sdr_gain_db": 6.5, "ear_0db_cer_reduction_pp": 4.2, "cpu_1t_rtf": 0.08},
                "clear_v1_gates": {"all_passed": True},
            }), encoding="utf-8")
            ech_p.write_text(json.dumps({
                "dry_run": False,
                "onnx_export": {"size_mb": 4.82},
                "metrics": {"eer_pct": 4.5, "eer_64d_pct": 6.0, "auroc": 0.985, "two_speaker_der_pct": 8.0},
                "echo_v1_gates": {"all_passed": True},
            }), encoding="utf-8")
            r15_ok = axis_15_clear_and_echo.run(clear_path=clr_p, echo_path=ech_p)
            self.assertEqual(r15_ok["status"], "ok")
            json.dumps(r15_ok, ensure_ascii=False, allow_nan=False)

        r16 = axis_16_ten_modality_platonic.run()
        self.assertEqual(r16["axis"], 16)
        self.assertEqual(r16["status"], "ok")
        self.assertTrue(r16["gates"]["platonic_all_pairs_significant"])
        json.dumps(r16, ensure_ascii=False, allow_nan=False)

        s4 = run_suite("all", suite="v4")
        self.assertEqual(s4["schema_version"], 4)
        self.assertEqual(s4["suite"], "v4")
        self.assertEqual(len(s4["axes"]), 16)

        proc = subprocess.run(
            [sys.executable, "-m", "bench.runner", "run", "--axis", "13,14,15,16"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        cli_out = json.loads(proc.stdout)
        self.assertEqual(cli_out["schema_version"], 4)
        self.assertEqual([a["axis"] for a in cli_out["axes"]], [13, 14, 15, 16])

    def test_frontier_v4_charts_render_and_clear_preview_marker_on_live_data(self) -> None:
        from scripts.reporting.charts.frontier_v4_charts import (
            V6_CHART_NAMES,
            check_v6_frontier_charts,
            render_all_v6_frontier_charts,
        )

        self.assertEqual(len(V6_CHART_NAMES), 6)
        with tempfile.TemporaryDirectory() as tmp:
            charts_dir = Path(tmp) / "charts"
            empty_root = Path(tmp) / "empty_repo"
            empty_root.mkdir()

            paths_pre = render_all_v6_frontier_charts({}, charts_dir, repo_root=empty_root)
            self.assertEqual(len(paths_pre), 6)
            for p in paths_pre:
                svg = p.read_text(encoding="utf-8")
                self.assertIn("<svg", svg)
                self.assertNotIn("\u2014", svg)
                self.assertNotIn("NaN", svg)
            self.assertEqual(check_v6_frontier_charts({}, charts_dir, repo_root=empty_root), [])

            live_tel = {
                "clear_v1": {"dry_run": False, "experiment_id": "EXP-CLEAR-001", "gpu": "T4", "onnx_export": {"size_mb": 1.82, "parity_max_err": 1e-6}, "metrics": {"mean_si_sdr_gain_db": 7.1, "ear_0db_cer_reduction_pp": 5.2, "cpu_1t_rtf": 0.06}},
                "echo_v1": {"dry_run": False, "experiment_id": "EXP-ECHO-001", "gpu": "T4", "onnx_export": {"size_mb": 4.80}, "metrics": {"eer_pct": 4.2, "eer_64d_pct": 5.9, "auroc": 0.988, "two_speaker_der_pct": 7.4}},
                "bridge_v1": {"dry_run": False, "experiment_id": "EXP-BRIDGE-001", "gpu": "T4", "onnx_export": {"total_mb": 12.1, "towers": {"audio": {"size_bytes": 4000000}, "vision": {"size_bytes": 4100000}, "text": {"size_bytes": 4000000}}}, "retrieval": {"audio_to_image": {"mrr_at_10": 0.45}, "audio_to_text": {"mrr_at_10": 0.65}, "text_to_image": {"mrr_at_10": 0.70}, "audio_to_image_binary384": {"mrr_at_10": 0.39}}, "platonic_alignment": {"mean_cross_modal_cka": 0.62}},
                "distill_v1": {"dry_run": False, "experiment_id": "EXP-DISTILL-001", "gpu": "T4", "counts": {"bn_en_parallel_clean": 21000, "dialect_register_clean": 10000, "guard_adversarial_clean": 8000}},
                "platonic_alignment_v1": {"dry_run": False, "modalities": ["Voice", "Sense", "Ear", "Read", "Pulse", "Embed", "Guard", "Clear", "Echo", "Bridge"], "headline": {"n_modalities": 10, "mean_off_diag_cka": 0.49, "max_cross_family_cka": 0.74, "mean_mknn_lift_ratio": 2.45, "platonic_hub_modality": "Bridge"}, "cka_matrix": {}},
            }
            paths_live = render_all_v6_frontier_charts(live_tel, charts_dir, repo_root=empty_root)
            for p in paths_live:
                svg = p.read_text(encoding="utf-8")
                self.assertNotIn("[DRY-RUN PREVIEW]", svg, f"{p.name} retained dry-run preview pill on live telemetry")
            self.assertEqual(check_v6_frontier_charts(live_tel, charts_dir, repo_root=empty_root), [])

    def test_mcp_new_tools_duplex_hooks_and_new_cli_commands(self) -> None:
        from shobdo import BridgeONNX, ClearONNX, EchoONNX
        from shobdo.cli import main
        from shobdo.duplex import DuplexConfig, ShobdoDuplexEngine
        from shobdo.mcp_server import ShobdoMCPServer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            wav_a = root / "spk_a.wav"
            wav_b = root / "spk_b.wav"
            img_p = root / "sample.png"
            sig_a = [0.35 * math.sin(2.0 * math.pi * 160.0 * i / 16000.0) for i in range(8000)]
            sig_b = [0.35 * math.sin(2.0 * math.pi * 520.0 * i / 16000.0) for i in range(8000)]
            _write_wave(wav_a, sig_a)
            _write_wave(wav_b, sig_b)
            img_p.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(64))

            srv = ShobdoMCPServer(allowed_root=root, output_dir=out_dir)
            for tool_name, args in (
                ("shobdo_enhance_wav", {"audio_path": "spk_a.wav"}),
                ("shobdo_diarize_wav", {"audio_path": "spk_a.wav", "dim": 128}),
                ("shobdo_verify_speaker", {"audio_a_path": "spk_a.wav", "audio_b_path": "spk_b.wav", "dim": 128}),
                ("shobdo_bridge_embed", {"modality": "text", "text": "আমি বাংলায় কথা বলি", "dim": 128}),
                ("shobdo_bridge_search", {"query_modality": "image", "query_image_path": "sample.png", "candidates": ["রসিদ", "কবিতা"], "dim": 128}),
            ):
                resp = srv.handle_message({
                    "jsonrpc": "2.0",
                    "id": tool_name,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": args},
                })
                assert resp is not None and "result" in resp, f"MCP {tool_name} failed: {resp}"
                self.assertFalse(resp["result"]["isError"], resp["result"])

            # Duplex with optional Clear + Echo hooks
            clr = ClearONNX(fallback_mode=True)
            ech = EchoONNX(fallback_mode=True)
            _ = BridgeONNX(fallback_mode=True)
            eng = ShobdoDuplexEngine(
                config=DuplexConfig(barge_in_ms=80, hangover_ms=200, min_speech_ms=80),
                clear=clr,
                echo=ech,
                asr_fn=lambda _p, _sr: "বাংলা পরীক্ষা",
                sense_fn=lambda t, _m: t,
                tts_fn=lambda _t, _v, _sp: ([0.05] * 2400, 24000),
            )
            speech = [0.3 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(6400)]
            silence = [0.0] * 6400
            turns = eng.stream_session([speech, silence], sample_rate=16000, flush_tail=True)
            self.assertEqual(len(turns), 1)
            self.assertIsNotNone(turns[0].speaker_id)
            self.assertGreater(float(turns[0].speaker_embedding_norm or 0.0), 0.9)

            # CLI subcommands smoke (clear / echo / bridge)
            import contextlib
            import io as _io

            for argv in (
                ["clear", "--json"],
                ["echo", "--json"],
                ["bridge", "--dim", "128"],
                ["bridge", "বাংলা এআই", "--dim", "128"],
            ):
                buf = _io.StringIO()
                with contextlib.redirect_stdout(buf):
                    main(argv)
                parsed = json.loads(buf.getvalue())
                self.assertEqual(parsed["status"], "ok")


if __name__ == "__main__":
    unittest.main()
