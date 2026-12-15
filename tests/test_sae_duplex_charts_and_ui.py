"""Tests for Charts #32-33 (sae_and_duplex.py), reporting CLI integration, and duplex_studio.js."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestSaeDuplexChartsAndUi(unittest.TestCase):
    def test_v4_charts_render_deterministically_and_pass_xml_and_emdash_hygiene(self) -> None:
        from scripts.reporting.charts.sae_and_duplex import (
            SVG_DUPLEX_NAME,
            SVG_SAE_NAME,
            build_duplex_and_robustness_svg,
            build_sae_circuit_svg,
            render_all_v4_charts,
        )

        svg_sae_1 = build_sae_circuit_svg({}, repo_root=REPO_ROOT)
        svg_sae_2 = build_sae_circuit_svg({}, repo_root=REPO_ROOT)
        svg_dup_1 = build_duplex_and_robustness_svg({}, repo_root=REPO_ROOT)
        svg_dup_2 = build_duplex_and_robustness_svg({}, repo_root=REPO_ROOT)

        self.assertEqual(svg_sae_1, svg_sae_2)
        self.assertEqual(svg_dup_1, svg_dup_2)

        for label, raw in ((SVG_SAE_NAME, svg_sae_1), (SVG_DUPLEX_NAME, svg_dup_1)):
            self.assertGreater(len(raw), 15_000, f"{label} unexpectedly small")
            self.assertNotIn("\u2014", raw, f"Forbidden em-dash in {label}")
            root = ET.fromstring(raw)
            self.assertTrue(root.tag.endswith("svg"), f"Invalid SVG root tag in {label}")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            written = render_all_v4_charts({}, out_dir, repo_root=REPO_ROOT)
            self.assertIn(SVG_SAE_NAME, written)
            self.assertIn(SVG_DUPLEX_NAME, written)
            self.assertTrue(written[SVG_SAE_NAME].is_file())
            self.assertTrue(written[SVG_DUPLEX_NAME].is_file())

    def test_duplex_studio_js_syntax_zero_innerhtml_and_controller_barge_in(self) -> None:
        js_path = REPO_ROOT / "web" / "src" / "duplex_studio.js"
        self.assertTrue(js_path.is_file(), "Missing web/src/duplex_studio.js")
        src = js_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", src)
        self.assertNotIn("innerHTML", src)
        self.assertNotIn("outerHTML", src)

        chk = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, check=False)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        node_test = """
import {
  DUPLEX_DEFAULT_CONFIG,
  computeAudioRmsDb,
  createDuplexController,
  formatDuplexTelemetry,
  renderDuplexSparklineSvg,
} from './web/src/duplex_studio.js';

if (DUPLEX_DEFAULT_CONFIG.inputSampleRate !== 16000) throw new Error('bad sample rate');
const rms = computeAudioRmsDb([0.5, -0.5, 0.5, -0.5]);
if (!(rms > -10 && rms < 0)) throw new Error('unexpected rms: ' + rms);

let bargeEvents = 0;
const ctrl = createDuplexController({
  config: { frameMs: 20, minSpeechMs: 40, bargeInMs: 40, hangoverMs: 40 },
  onBargeIn: () => { bargeEvents += 1; },
});
ctrl.beginTtsPlayback();
ctrl.ingestFrame({ speechProb: 0.9, samples: [0.2, 0.2] });
const r2 = ctrl.ingestFrame({ speechProb: 0.9, samples: [0.2, 0.2] });
if (r2.event !== 'barge_in' || bargeEvents !== 1) throw new Error('expected barge_in');

const statusEl = { textContent: '' };
const summary = ctrl.recordTurnResult({
  accent_label: 'sylhet',
  mean_snr_db: 18.5,
  interrupted_by_barge_in: true,
  latency: { vad_ms: 0.8, asr_ms: 42.0, sense_ms: 81.0, tts_first_audio_ms: 35.0, total_turn_ms: 158.8 },
}, statusEl);
if (!statusEl.textContent.includes('sylhet') || !summary.bargeIn) throw new Error('bad telemetry formatting');

const svg = renderDuplexSparklineSvg([0.1, 0.6, 0.9, 0.2]);
if (!svg.startsWith('<svg') || !svg.includes('<polyline')) throw new Error('invalid sparkline svg');
console.log(JSON.stringify({ ok: true, bargeEvents, summaryText: summary.summaryText }));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_test],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["bargeEvents"], 1)


    def test_live_v4_chart_svgs_have_no_queued_banner(self) -> None:
        for fname in ("v2_sae_monosemantic_circuits.svg", "v2_duplex_and_snr_robustness.svg"):
            p = REPO_ROOT / "docs" / "charts" / fname
            self.assertTrue(p.is_file(), f"Missing live SVG {p}")
            txt = p.read_text(encoding="utf-8")
            ET.fromstring(txt)
            self.assertNotIn("QUEUED", txt.upper(), f"Live SVG {fname} still shows QUEUED placeholder")
            self.assertNotIn("\u2014", txt, f"Live SVG {fname} contains Unicode em-dash")
        dup_txt = (REPO_ROOT / "docs" / "charts" / "v2_duplex_and_snr_robustness.svg").read_text(encoding="utf-8")
        self.assertIn("Live Pulse v1.0 VAD", dup_txt)
        self.assertIn("0.9542", dup_txt)


if __name__ == "__main__":
    unittest.main()
