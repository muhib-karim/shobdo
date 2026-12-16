"""Unit & integration tests for Modality #5 (Shobdo Pulse <500 KB VAD) and Full-Duplex engine."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests._helpers import REPO_ROOT


class TestPulseAndDuplex(unittest.TestCase):
    def test_pulse_config_budget_logmel_and_streaming_endpointer_fallback(self) -> None:
        from shobdo_pulse import MAX_PULSE_ONNX_BYTES, PulseConfig, PulseONNX, estimate_pulse_int8_bytes, estimate_pulse_param_count, extract_pulse_logmel_frame
        cfg = PulseConfig()
        params, est_b = estimate_pulse_param_count(cfg), estimate_pulse_int8_bytes(cfg)
        self.assertTrue(100_000 < params < 300_000 and est_b < MAX_PULSE_ONNX_BYTES)
        mel = extract_pulse_logmel_frame([0.1, float("nan"), float("inf")] + [0.05] * 317, config=cfg)
        self.assertTrue(len(mel) == cfg.n_mels and all(math.isfinite(v) for v in mel))
        eng, sr = PulseONNX(fallback_mode=True, config=cfg), cfg.sample_rate
        sil = [0.0] * int(0.30 * sr)
        speech = [0.30 * math.sin(2.0 * math.pi * 220.0 * i / sr) + 0.12 * math.sin(2.0 * math.pi * 550.0 * i / sr) for i in range(int(0.60 * sr))]
        segs = eng.detect_speech_segments(sil + speech + sil + [0.0] * int(0.40 * sr), sample_rate=sr)
        self.assertTrue(len(segs) >= 1 and segs[0]["duration_ms"] > 300.0 and math.isfinite(segs[0]["mean_snr_db"]))

    def test_duplex_full_turn_and_barge_in_cancellation(self) -> None:
        from shobdo.duplex import DuplexConfig, ShobdoDuplexEngine
        barge_events: list[dict] = []
        eng = ShobdoDuplexEngine(
            config=DuplexConfig(barge_in_ms=80, hangover_ms=200, min_speech_ms=80),
            asr_fn=lambda _p, _sr: "afne kila asoin", sense_fn=lambda t, _m: f"[STD] {t}",
            tts_fn=lambda _t, _v, _sp: ([0.05] * 4800, 24000), on_barge_in=barge_events.append,
        )
        speech = [0.30 * math.sin(2.0 * math.pi * 220.0 * i / 16000) + 0.12 * math.sin(2.0 * math.pi * 660.0 * i / 16000) for i in range(6400)]
        sil = [0.0] * 6400
        turns = eng.stream_session([speech, sil], sample_rate=16000, flush_tail=True)
        self.assertTrue(len(turns) == 1 and turns[0].ear_text == "afne kila asoin" and turns[0].sense_text == "[STD] afne kila asoin")
        eng.reset()
        eng.barge_in_probe_fn = lambda idx: [0.30 * math.sin(2.0 * math.pi * 260.0 * i / 16000) for i in range(4000)] if idx == 0 else None
        turns2 = eng.stream_session([speech, sil], sample_rate=16000, flush_tail=True)
        self.assertTrue(len(turns2) >= 1 and turns2[0].interrupted_by_barge_in and len(barge_events) >= 1)

    def test_cli_pulse_and_duplex_smoke_and_pulse_vad_dry_run(self) -> None:
        from shobdo.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pulse_dry"
            r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "autoresearch_pulse_vad.py"), "--dry-run", "--out-dir", str(out_dir)], cwd=REPO_ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            p = json.loads((out_dir / "pulse_v1.json").read_text(encoding="utf-8"))
            self.assertTrue(p["dry_run"] and p["onnx_export"]["size_bytes"] < 512_000)
        p_pl = subprocess.run([sys.executable, "-m", "shobdo.cli", "pulse", "--json"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(p_pl.returncode, 0, p_pl.stderr)
        pl = json.loads(p_pl.stdout)
        self.assertTrue(pl["status"] == "ok" and pl["estimated_int8_bytes"] < 512_000)
        p_dx = subprocess.run([sys.executable, "-m", "shobdo.cli", "duplex", "--barge-in-test", "--json"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(p_dx.returncode, 0, p_dx.stderr)
        dx = json.loads(p_dx.stdout)
        self.assertTrue(dx["status"] == "ok" and any(t["interrupted_by_barge_in"] for t in dx["turns"]) and callable(main))

    def test_shipped_pulse_v1_onnx_and_live_telemetry(self) -> None:
        onnx_p, meta_p, tel_p = REPO_ROOT / "web" / "models" / "shobdo-pulse-v1-int8.onnx", REPO_ROOT / "web" / "models" / "shobdo-pulse-meta.json", REPO_ROOT / "results" / "telemetry" / "pulse_v1.json"
        self.assertTrue(onnx_p.is_file() and meta_p.is_file() and tel_p.is_file() and 0 < onnx_p.stat().st_size < 512_000)
        meta, tel = json.loads(meta_p.read_text(encoding="utf-8")), json.loads(tel_p.read_text(encoding="utf-8"))
        json.dumps(tel, ensure_ascii=False, allow_nan=False)
        self.assertTrue(meta.get("experiment_id") == "EXP-VAD-001" and not tel.get("dry_run", True) and tel["pulse_v1_gates"]["all_passed"]
                        and float(tel["heldout_overall"]["auroc"]) >= 0.95 and int(tel["onnx_export"]["conv_integer_nodes"]) == 0 and int(tel["leakage_violations"]) == 0)
        if importlib.util.find_spec("onnxruntime") is not None:
            from shobdo_pulse import PulseONNX
            pulse = PulseONNX(REPO_ROOT / "web" / "models", threads=1)
            frames = pulse.process_chunk([0.2 * math.sin(2.0 * math.pi * 220.0 * i / 16000.0) for i in range(640)])
            self.assertTrue(not pulse.fallback_mode and len(frames) >= 2 and all(math.isfinite(float(v)) for fr in frames for v in (fr.speech_prob, fr.endpoint_prob, fr.snr_est_db)))


if __name__ == "__main__":
    unittest.main()
