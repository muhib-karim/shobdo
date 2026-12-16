"""Tests for Charts #32-33 (sae_and_duplex.py), reporting CLI integration, and duplex_studio.js."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

from tests._helpers import EM_DASH, REPO_ROOT


class TestSaeDuplexChartsAndUi(unittest.TestCase):
    def test_v4_charts_render_deterministically_and_pass_xml_and_emdash_hygiene(self) -> None:
        from scripts.reporting.charts.sae_and_duplex import SVG_DUPLEX_NAME, SVG_SAE_NAME, build_duplex_and_robustness_svg, build_sae_circuit_svg, render_all_v4_charts
        sae1, dup1 = build_sae_circuit_svg({}, repo_root=REPO_ROOT), build_duplex_and_robustness_svg({}, repo_root=REPO_ROOT)
        self.assertTrue(sae1 == build_sae_circuit_svg({}, repo_root=REPO_ROOT) and dup1 == build_duplex_and_robustness_svg({}, repo_root=REPO_ROOT))
        for raw in (sae1, dup1):
            self.assertTrue(len(raw) > 15_000 and EM_DASH not in raw and ET.fromstring(raw).tag.endswith("svg"))
        with tempfile.TemporaryDirectory() as tmp:
            written = render_all_v4_charts({}, Path(tmp), repo_root=REPO_ROOT)
            self.assertTrue(written[SVG_SAE_NAME].is_file() and written[SVG_DUPLEX_NAME].is_file())

    def test_duplex_studio_js_syntax_zero_innerhtml_and_controller_barge_in(self) -> None:
        js_path = REPO_ROOT / "web" / "src" / "duplex_studio.js"
        src = js_path.read_text(encoding="utf-8")
        self.assertTrue(js_path.is_file() and EM_DASH not in src and "innerHTML" not in src and "outerHTML" not in src)
        self.assertEqual(subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True).returncode, 0)
        node_test = """import { DUPLEX_DEFAULT_CONFIG, computeAudioRmsDb, createDuplexController, formatDuplexTelemetry, renderDuplexSparklineSvg } from './web/src/duplex_studio.js';
if (DUPLEX_DEFAULT_CONFIG.inputSampleRate !== 16000) throw new Error('bad sr');
const rms = computeAudioRmsDb([0.5, -0.5, 0.5, -0.5]); if (!(rms > -10 && rms < 0)) throw new Error('bad rms');
let bargeEvents = 0;
const ctrl = createDuplexController({ config: { frameMs: 20, minSpeechMs: 40, bargeInMs: 40, hangoverMs: 40 }, onBargeIn: () => { bargeEvents += 1; } });
ctrl.beginTtsPlayback(); ctrl.ingestFrame({ speechProb: 0.9, samples: [0.2, 0.2] });
if (ctrl.ingestFrame({ speechProb: 0.9, samples: [0.2, 0.2] }).event !== 'barge_in' || bargeEvents !== 1) throw new Error('expected barge_in');
const stEl = { textContent: '' }, summary = ctrl.recordTurnResult({ accent_label: 'sylhet', mean_snr_db: 18.5, interrupted_by_barge_in: true, latency: { vad_ms: 0.8, asr_ms: 42.0, sense_ms: 81.0, tts_first_audio_ms: 35.0, total_turn_ms: 158.8 } }, stEl);
if (!stEl.textContent.includes('sylhet') || !summary.bargeIn) throw new Error('bad telemetry');
const svg = renderDuplexSparklineSvg([0.1, 0.6, 0.9, 0.2]); if (!svg.startsWith('<svg') || !svg.includes('<polyline')) throw new Error('bad svg');
console.log(JSON.stringify({ ok: true, bargeEvents }));"""
        proc = subprocess.run(["node", "--input-type=module", "-e", node_test], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(parsed["ok"] and parsed["bargeEvents"] == 1)

    def test_live_v4_chart_svgs_have_no_queued_banner(self) -> None:
        for fname in ("v2_sae_monosemantic_circuits.svg", "v2_duplex_and_snr_robustness.svg"):
            p = REPO_ROOT / "docs" / "charts" / fname
            txt = p.read_text(encoding="utf-8")
            self.assertTrue(p.is_file() and "QUEUED" not in txt.upper() and EM_DASH not in txt and ET.fromstring(txt) is not None)
        dup_txt = (REPO_ROOT / "docs" / "charts" / "v2_duplex_and_snr_robustness.svg").read_text(encoding="utf-8")
        self.assertTrue("Live Pulse v1.0 VAD" in dup_txt and "0.9542" in dup_txt)


if __name__ == "__main__":
    unittest.main()
