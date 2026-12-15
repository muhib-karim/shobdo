"""Unit & integration tests for Modality #5 (Shobdo Pulse <500 KB VAD) and Full-Duplex engine."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestPulseAndDuplex(unittest.TestCase):
    def test_pulse_config_budget_logmel_and_streaming_endpointer_fallback(self) -> None:
        from shobdo_pulse import (
            MAX_PULSE_ONNX_BYTES,
            PulseConfig,
            PulseONNX,
            extract_pulse_logmel_frame,
            estimate_pulse_int8_bytes,
            estimate_pulse_param_count,
        )

        cfg = PulseConfig()
        params = estimate_pulse_param_count(cfg)
        est_bytes = estimate_pulse_int8_bytes(cfg)
        self.assertGreater(params, 100_000)
        self.assertLess(params, 300_000)
        self.assertLess(est_bytes, MAX_PULSE_ONNX_BYTES)

        # Deterministic 40-bin log-mel extraction handles non-finite input cleanly
        mel = extract_pulse_logmel_frame([0.1, float("nan"), float("inf")] + [0.05] * 317, config=cfg)
        self.assertEqual(len(mel), cfg.n_mels)
        self.assertTrue(all(math.isfinite(v) for v in mel))

        # Pure-Python fallback segmenter detects silence -> speech -> silence utterance
        eng = PulseONNX(fallback_mode=True, config=cfg)
        sr = cfg.sample_rate
        silence = [0.0] * int(0.30 * sr)
        speech = [
            0.30 * math.sin(2.0 * math.pi * 220.0 * i / sr)
            + 0.12 * math.sin(2.0 * math.pi * 550.0 * i / sr)
            for i in range(int(0.60 * sr))
        ]
        stream = silence + speech + silence + [0.0] * int(0.40 * sr)
        segs = eng.detect_speech_segments(stream, sample_rate=sr)
        self.assertGreaterEqual(len(segs), 1)
        self.assertGreater(segs[0]["duration_ms"], 300.0)
        self.assertTrue(math.isfinite(segs[0]["mean_snr_db"]))

    def test_duplex_full_turn_and_barge_in_cancellation(self) -> None:
        from shobdo.duplex import DuplexConfig, ShobdoDuplexEngine

        cfg = DuplexConfig(barge_in_ms=80, hangover_ms=200, min_speech_ms=80)
        barge_events: list[dict] = []

        eng = ShobdoDuplexEngine(
            config=cfg,
            asr_fn=lambda _pcm, _sr: "afne kila asoin",
            sense_fn=lambda text, _mode: f"[STD] {text}",
            tts_fn=lambda _txt, _v, _sp: ([0.05] * 4800, 24000),
            on_barge_in=barge_events.append,
        )

        def _probe(chunk_idx: int):
            if chunk_idx == 0:
                return [0.30 * math.sin(2.0 * math.pi * 260.0 * i / 16000) for i in range(4000)]
            return None

        speech = [
            0.30 * math.sin(2.0 * math.pi * 220.0 * i / 16000)
            + 0.12 * math.sin(2.0 * math.pi * 660.0 * i / 16000)
            for i in range(6400)
        ]
        silence = [0.0] * 6400
        turns = eng.stream_session([speech, silence], sample_rate=16000, flush_tail=True)
        self.assertEqual(len(turns), 1)
        turn = turns[0]
        self.assertEqual(turn.ear_text, "afne kila asoin")
        self.assertEqual(turn.sense_text, "[STD] afne kila asoin")

        # Now verify explicit barge-in cancellation mid-TTS
        eng.reset()
        eng.barge_in_probe_fn = _probe
        turns2 = eng.stream_session([speech, silence], sample_rate=16000, flush_tail=True)
        self.assertGreaterEqual(len(turns2), 1)
        self.assertTrue(turns2[0].interrupted_by_barge_in)
        self.assertGreaterEqual(len(barge_events), 1)

    def test_cli_pulse_and_duplex_smoke_and_pulse_vad_dry_run(self) -> None:
        from shobdo.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pulse_dry"
            proc_dry = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "autoresearch_pulse_vad.py"),
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_dry.returncode, 0, proc_dry.stderr + proc_dry.stdout)
            p_json = out_dir / "pulse_v1.json"
            self.assertTrue(p_json.is_file())
            payload = json.loads(p_json.read_text(encoding="utf-8"))
            self.assertTrue(payload["dry_run"])
            self.assertLess(payload["onnx_export"]["size_bytes"], 512_000)

        # CLI inspect & barge-in smoke
        proc_pl = subprocess.run(
            [sys.executable, "-m", "shobdo.cli", "pulse", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_pl.returncode, 0, proc_pl.stderr + proc_pl.stdout)
        pl_out = json.loads(proc_pl.stdout)
        self.assertEqual(pl_out["status"], "ok")
        self.assertLess(pl_out["estimated_int8_bytes"], 512_000)

        proc_dx = subprocess.run(
            [sys.executable, "-m", "shobdo.cli", "duplex", "--barge-in-test", "--json"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_dx.returncode, 0, proc_dx.stderr + proc_dx.stdout)
        dx_out = json.loads(proc_dx.stdout)
        self.assertEqual(dx_out["status"], "ok")
        self.assertTrue(any(t["interrupted_by_barge_in"] for t in dx_out["turns"]))
        self.assertTrue(callable(main))

    def test_shipped_pulse_v1_onnx_and_live_telemetry(self) -> None:
        import importlib.util
        onnx_p = REPO_ROOT / "web" / "models" / "shobdo-pulse-v1-int8.onnx"
        meta_p = REPO_ROOT / "web" / "models" / "shobdo-pulse-meta.json"
        tel_p = REPO_ROOT / "results" / "telemetry" / "pulse_v1.json"
        self.assertTrue(onnx_p.is_file(), f"Missing Pulse ONNX: {onnx_p}")
        self.assertTrue(meta_p.is_file(), f"Missing Pulse meta: {meta_p}")
        self.assertTrue(tel_p.is_file(), f"Missing Pulse telemetry: {tel_p}")
        self.assertGreater(onnx_p.stat().st_size, 0)
        self.assertLess(onnx_p.stat().st_size, 512_000)

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        self.assertEqual(meta.get("experiment_id"), "EXP-VAD-001")
        tel = json.loads(tel_p.read_text(encoding="utf-8"))
        json.dumps(tel, ensure_ascii=False, allow_nan=False)
        self.assertFalse(tel.get("dry_run", True))
        self.assertTrue(tel["pulse_v1_gates"]["all_passed"])
        self.assertGreaterEqual(float(tel["heldout_overall"]["auroc"]), 0.95)
        self.assertEqual(int(tel["onnx_export"]["conv_integer_nodes"]), 0)
        self.assertEqual(int(tel["leakage_violations"]), 0)

        if importlib.util.find_spec("onnxruntime") is not None:
            from shobdo_pulse import PulseONNX

            pulse = PulseONNX(REPO_ROOT / "web" / "models", threads=1)
            self.assertFalse(pulse.fallback_mode)
            frames = pulse.process_chunk([0.2 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(640)])
            self.assertGreaterEqual(len(frames), 2)
            for fr in frames:
                self.assertTrue(math.isfinite(float(fr.speech_prob)))
                self.assertTrue(math.isfinite(float(fr.endpoint_prob)))
                self.assertTrue(math.isfinite(float(fr.snr_est_db)))


if __name__ == "__main__":
    unittest.main()
