"""Strict-CSP pure-DOM & Node module tests for web/src/deepmind_panels.js."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._helpers import REPO_ROOT, WEB_DIR, run_node_check, run_node_json

PANELS_JS = WEB_DIR / "src" / "deepmind_panels.js"
INSIDE_HTML, INSIDE_JS = WEB_DIR / "inside.html", WEB_DIR / "src" / "inside.js"
BENCHMARKS_HTML, BENCHMARKS_JS = WEB_DIR / "benchmarks.html", WEB_DIR / "src" / "benchmarks.js"
STYLES_CSS = WEB_DIR / "styles.css"
WEB_CAUSAL_JSON, WEB_SOTA_JSON = WEB_DIR / "assets" / "causal_interp_v2.json", WEB_DIR / "assets" / "sota_baselines_v1.json"
CAUSAL_JSON, SOTA_SCRIPT = REPO_ROOT / "results" / "telemetry" / "causal_interp_v2.json", REPO_ROOT / "scripts" / "colab_exp_sota_baselines.py"


class TestDeepMindWebPanels(unittest.TestCase):
    def test_syntax_check_and_static_strict_csp_audit(self) -> None:
        self.assertTrue(PANELS_JS.is_file())
        chk = run_node_check(PANELS_JS)
        self.assertEqual(chk.returncode, 0, f"node --check failed:\n{chk.stdout}\n{chk.stderr}")
        src = PANELS_JS.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", src)
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            self.assertNotIn(bad, src)
        self.assertIsNone(re.search(r"^\s*import\s+", src, flags=re.MULTILINE))
        for exp in ("export const LOOP_LAYER_ORDER", "export function renderCausalLoopExplorer", "export function renderActDepthFrontier", "export function renderSotaParetoTable"):
            self.assertIn(exp, src)

    def test_causal_loop_explorer_live_telemetry_and_interactive_selection(self) -> None:
        self.assertTrue(CAUSAL_JSON.is_file())
        js = """
import fs from 'node:fs';
import { LOOP_LAYER_ORDER, renderCausalLoopExplorer } from './web/src/deepmind_panels.js';
if (JSON.stringify(LOOP_LAYER_ORDER) !== JSON.stringify(['loop_0_embed', 'loop_1', 'loop_2', 'loop_3', 'loop_4', 'final_enc_out'])) throw new Error('Order mismatch');
const causal = JSON.parse(fs.readFileSync('./results/telemetry/causal_interp_v2.json', 'utf8'));
const host = new StrictDomNode('div');
const meta = renderCausalLoopExplorer(host, causal);
if (!meta || meta.selectedLoopKey !== 'loop_2' || meta.layersRendered.length !== 6) throw new Error('Bad default causal meta');
const txt = host.textContent;
assertCleanText('CausalLoopExplorer', txt);
for (const tok of ['Two-Phase Crystallize-Then-Canonicalize', 'Peak Loop-2', '12.9x', '86.0%', '0.0602', '0.5193', '0.7789', '0.4098', '0.2692', '0.1090', '-0.0360', '+0.2572', '39.17%', '67.50%', '60.83%', '35.0%', '37.5%', '45.0%', '0.6721', '0.8324', '0.9143', '1.0534']) if (!txt.includes(tok)) throw new Error('Missing ' + tok);
const rows = host.findAll((n) => n.tagName === 'TR' && n.getAttribute('data-loop-row'));
const hi = rows.filter((r) => r.className.includes('highlight-row'));
if (rows.length !== 6 || hi.length !== 1 || hi[0].getAttribute('data-loop-row') !== 'loop_2') throw new Error('Expected loop_2 highlighted');
host.findOne((n) => n.tagName === 'BUTTON' && n.getAttribute('data-loop-key') === 'loop_4').click();
if (host.findOne((n) => n.getAttribute('data-deepmind-panel') === 'causal-loop-explorer').getAttribute('data-selected-loop') !== 'loop_4') throw new Error('loop_4 click failed');
const hiAfter = host.findAll((n) => n.tagName === 'TR' && n.getAttribute('data-loop-row')).filter((r) => r.className.includes('highlight-row'));
if (hiAfter.length !== 1 || hiAfter[0].getAttribute('data-loop-row') !== 'loop_4') throw new Error('Expected loop_4 highlighted');
if (renderCausalLoopExplorer(host, causal, 'nonexistent_loop').selectedLoopKey !== 'loop_2') throw new Error('Invalid fallback');
if (renderCausalLoopExplorer(host, null) !== null || !host.textContent.toLowerCase().includes('unavailable')) throw new Error('Null fallback failed');
assertCleanText('CausalEmptyNull', host.textContent);
if (renderCausalLoopExplorer(host, { experiments: {} }) !== null || !host.textContent.toLowerCase().includes('unavailable')) throw new Error('Empty fallback failed');
console.log(JSON.stringify({ ok: true, crystallizationRatioX: Number(meta.crystallizationRatioX.toFixed(1)), canonicalErasurePct: Number(meta.canonicalErasurePct.toFixed(1)), layers: meta.layersRendered }));
"""
        out = run_node_json(js, strict_dom=True)
        self.assertTrue(out["ok"])
        self.assertAlmostEqual(out["crystallizationRatioX"], 12.9, places=1)
        self.assertAlmostEqual(out["canonicalErasurePct"], 86.0, places=1)
        self.assertEqual(out["layers"], ["loop_0_embed", "loop_1", "loop_2", "loop_3", "loop_4", "final_enc_out"])

    def test_act_depth_frontier_live_telemetry_and_filters(self) -> None:
        self.assertTrue(CAUSAL_JSON.is_file())
        js = """
import fs from 'node:fs';
import { renderActDepthFrontier } from './web/src/deepmind_panels.js';
const causal = JSON.parse(fs.readFileSync('./results/telemetry/causal_interp_v2.json', 'utf8'));
const host = new StrictDomNode('div');
const metaAll = renderActDepthFrontier(host, causal, 'all');
if (!metaAll || metaAll.visibleModes.length !== 10) throw new Error('Expected 10 ACT modes');
const txtAll = host.textContent;
assertCleanText('ActAll', txtAll);
for (const tok of ['<punct>', '<norm>', '<g2p>', '<roman>', '<fix>', '<bn>', '<mix>', '<dialect>', '<register>', '<en>', '3.2 / 4', '20.0%', '1.35x', 'Loop 2', 'Loop 3', 'Loop 4', '50.0%', '25.0%', '0.0%', '100.0%', '3.51%', '2.96%', '23.57%']) if (!txtAll.includes(tok)) throw new Error('ACT missing ' + tok);
const metaEarly = renderActDepthFrontier(host, causal, 'early');
if (JSON.stringify(metaEarly?.visibleModes) !== JSON.stringify(['<g2p>', '<roman>']) || host.findAll((n) => n.tagName === 'TR' && n.getAttribute('data-sense-mode')).length !== 2) throw new Error('Bad early filter');
assertCleanText('ActEarly', host.textContent);
const metaDeep = renderActDepthFrontier(host, causal, 'deep');
const deepRows = host.findAll((n) => n.tagName === 'TR' && n.getAttribute('data-sense-mode'));
if (!metaDeep || metaDeep.visibleModes.length !== 8 || deepRows.length !== 8 || deepRows.some((r) => r.getAttribute('data-sense-mode') === '<g2p>')) throw new Error('Bad deep filter');
assertCleanText('ActDeep', host.textContent);
host.findOne((n) => n.tagName === 'BUTTON' && n.getAttribute('data-act-filter-btn') === 'early').click();
if (host.findOne((n) => n.getAttribute('data-deepmind-panel') === 'act-depth-frontier').getAttribute('data-act-filter') !== 'early') throw new Error('Click failed');
if (renderActDepthFrontier(host, null, 'all') !== null || !host.textContent.toLowerCase().includes('unavailable')) throw new Error('Null ACT failed');
console.log(JSON.stringify({ ok: true, allCount: metaAll.visibleModes.length, earlyModes: metaEarly.visibleModes, deepCount: metaDeep.visibleModes.length }));
"""
        out = run_node_json(js, strict_dom=True)
        self.assertEqual((out["ok"], out["allCount"], out["earlyModes"], out["deepCount"]), (True, 10, ["<g2p>", "<roman>"], 8))

    def test_sota_pareto_table_all_modalities_dry_run_live_and_skipped(self) -> None:
        self.assertTrue(SOTA_SCRIPT.is_file())
        with tempfile.TemporaryDirectory() as tmpdir:
            gen = subprocess.run([sys.executable, str(SOTA_SCRIPT), "--dry-run", "--out-dir", tmpdir], cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(gen.returncode, 0, gen.stderr)
            sota_json_path = Path(tmpdir) / "sota_baselines_v1.json"
            self.assertTrue(sota_json_path.is_file())
            js = """
import fs from 'node:fs';
import { renderSotaParetoTable } from './web/src/deepmind_panels.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const sota = JSON.parse(fs.readFileSync(req.sotaPath, 'utf8'));
const host = new StrictDomNode('div');
const check = (mod, toks) => { const m = renderSotaParetoTable(host, sota, mod); const t = host.textContent; assertCleanText('Sota_' + mod, t); for (const tok of toks) if (!t.includes(tok)) throw new Error(mod + ' missing ' + tok); return m; };
const asrMeta = check('asr', ['DRY-RUN PREVIEW', 'SUBAK.KO', 'IndicTTS', 'FLEURS-bn', 'Shobdo Ear v1.4', 'Whisper-tiny', 'Whisper-base', 'Whisper-small', 'Whisper-large-v3-turbo', 'BanglaASR', '23.31 MB', '151.00 MB', '1620.00 MB', '0.031', '5.97x', '79.03x', 'Dominated by Shobdo', 'p = ']);
if (!asrMeta.dryRun || asrMeta.splitsRendered.length !== 3) throw new Error('Bad ASR meta');
const snrMeta = check('snr', ['Clean', '20 dB', '10 dB', '5 dB', '0 dB', 'pink noise', 'Shobdo Ear v1.4', 'Whisper-tiny', 'Whisper-base']);
if (snrMeta.rowCount < 3) throw new Error('Bad SNR rows');
const ocrMeta = check('ocr', ['Shobdo Read v2.1', 'Tesseract 5', 'EasyOCR', '7.01 MB', '18.5 ms/line', 'Dominated by Shobdo', 'p = ']);
if (ocrMeta.splitsRendered.length !== 3) throw new Error('Bad OCR meta');
const ttsMeta = check('tts', ['Shobdo Voice v2 Pro', 'Shobdo Voice v2 Lite', 'Meta MMS-TTS-ben', '9.48 MB', '145.00 MB', 'CC-BY-NC-4.0', 'Dominated by Shobdo', 'p = ']);
host.findOne((n) => n.tagName === 'BUTTON' && n.getAttribute('data-sota-modality-btn') === 'asr').click();
if (host.findOne((n) => n.getAttribute('data-deepmind-panel') === 'sota-pareto-table').getAttribute('data-sota-modality') !== 'asr') throw new Error('ASR click failed');
const liveSota = JSON.parse(JSON.stringify(sota));
liveSota.dry_run = false; liveSota.data_provenance = 'live_colab_t4_eval';
for (const sp of Object.values(liveSota.tasks.asr.splits)) for (const r of Object.values(sp.models)) r.status = 'ok';
const liveMeta = renderSotaParetoTable(host, liveSota, 'asr');
assertCleanText('SotaLive', host.textContent);
if (liveMeta.dryRun !== false || !host.textContent.includes('LIVE TELEMETRY') || host.textContent.includes('DRY-RUN PREVIEW')) throw new Error('Live banner mismatch');
const sk = JSON.parse(JSON.stringify(liveSota));
sk.tasks.ocr.splits.printed_multifont.models.tesseract_5_ben = { model_id: 'tesseract_5_ben', status: 'skipped', skip_reason: 'tesseract-ocr-ben unavailable in runtime environment', license: 'Apache-2.0' };
sk.tasks.asr.splits.subakko_bd_test.models.whisper_large_v3_turbo = { model_id: 'whisper_large_v3_turbo', status: 'error', error: 'CUDA out of memory during decode', license: 'MIT' };
sk.tasks.snr.models.whisper_base.levels['0db'] = { status: 'skipped', skip_reason: 'noise mixer skipped' };
sk.tasks.tts.models.mms_tts_ben = { model_id: 'mms_tts_ben', status: 'skipped', skip_reason: 'mms-tts-ben weights not cached', license: 'CC-BY-NC-4.0' };
for (const [m, tok] of [['ocr', 'tesseract-ocr-ben unavailable'], ['asr', 'CUDA out of memory'], ['snr', 'Skipped'], ['tts', 'mms-tts-ben weights not cached']]) {
  const res = renderSotaParetoTable(host, sk, m);
  assertCleanText('Sk_' + m, host.textContent);
  if (res.skippedCount < 1 || !host.textContent.includes(tok)) throw new Error('Skip/err missing for ' + m);
}
if (renderSotaParetoTable(host, null, 'asr') !== null || !host.textContent.toLowerCase().includes('unavailable')) throw new Error('Null SOTA failed');
console.log(JSON.stringify({ ok: true, asrRows: asrMeta.rowCount, snrRows: snrMeta.rowCount, ocrRows: ocrMeta.rowCount, ttsRows: ttsMeta.rowCount }));
"""
            out = run_node_json(js, {"sotaPath": str(sota_json_path)}, strict_dom=True)
            self.assertEqual((out["ok"], out["asrRows"], out["snrRows"], out["ocrRows"], out["ttsRows"]), (True, 21, 3, 9, 3))

    def test_xss_injection_immunity_all_renderers(self) -> None:
        self.assertTrue(CAUSAL_JSON.is_file())
        with tempfile.TemporaryDirectory() as tmpdir:
            gen = subprocess.run([sys.executable, str(SOTA_SCRIPT), "--dry-run", "--out-dir", tmpdir], cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(gen.returncode, 0, gen.stderr)
            js = """
import fs from 'node:fs';
import { renderCausalLoopExplorer, renderActDepthFrontier, renderSotaParetoTable } from './web/src/deepmind_panels.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const [xss1, xss2, xss3] = ['<script>window.__deepmindPwn=1</script>', '<img src=x onerror="window.__deepmindPwn=2">', '"><svg onload=alert(3)>'];
const causal = JSON.parse(fs.readFileSync('./results/telemetry/causal_interp_v2.json', 'utf8'));
causal.experiment_id = xss1; causal.experiments.patching.dataset_source = xss2; causal.experiments.patching.qualitative_counterfactuals[0].patched_outputs.loop_2 = xss3; causal.experiments.act.dataset_source = xss1;
const host = new StrictDomNode('div');
renderCausalLoopExplorer(host, causal, 'loop_2');
for (const p of [xss1, xss2, xss3]) if (!host.textContent.includes(p)) throw new Error('Causal XSS missing');
renderActDepthFrontier(host, causal, 'all');
if (!host.textContent.includes(xss1)) throw new Error('ACT XSS missing');
const sota = JSON.parse(fs.readFileSync(req.sotaPath, 'utf8'));
sota.experiment_id = xss1; sota.tasks.asr.splits.subakko_bd_test.models.whisper_tiny.source_id = xss2;
sota.tasks.ocr.splits.printed_multifont.models.easyocr_bn = { model_id: 'easyocr_bn', status: 'skipped', skip_reason: xss3, license: 'Apache-2.0' };
renderSotaParetoTable(host, sota, 'asr');
if (!host.textContent.includes(xss1) || !host.textContent.includes(xss2)) throw new Error('SOTA ASR XSS missing');
renderSotaParetoTable(host, sota, 'ocr');
if (!host.textContent.includes(xss3)) throw new Error('SOTA OCR XSS missing');
console.log(JSON.stringify({ ok: true, xssProbesVerified: 3 }));
"""
            out = run_node_json(js, {"sotaPath": str(Path(tmpdir) / "sota_baselines_v1.json")}, strict_dom=True)
            self.assertEqual((out["ok"], out["xssProbesVerified"]), (True, 3))

    def test_live_github_pages_mounting_inside_and_benchmarks_strict_csp(self) -> None:
        for p in (INSIDE_HTML, INSIDE_JS, BENCHMARKS_HTML, BENCHMARKS_JS, STYLES_CSS, WEB_CAUSAL_JSON, WEB_SOTA_JSON):
            self.assertTrue(p.is_file(), f"Missing {p}")
        inside_html, benchmarks_html = INSIDE_HTML.read_text(encoding="utf-8"), BENCHMARKS_HTML.read_text(encoding="utf-8")
        inside_js, benchmarks_js, styles_css = INSIDE_JS.read_text(encoding="utf-8"), BENCHMARKS_JS.read_text(encoding="utf-8"), STYLES_CSS.read_text(encoding="utf-8")
        for label, txt in (("inside.html", inside_html), ("benchmarks.html", benchmarks_html), ("inside.js", inside_js), ("benchmarks.js", benchmarks_js), ("styles.css", styles_css)):
            self.assertNotIn("\u2014", txt, label)

        for html, sec_id, reqs in (
            (inside_html, "causalLoopSection", ('id="causalLoopSection"', 'id="causalLoopExplorerMount"', 'id="actDepthFrontierMount"', "assets/causal_interp_v2.json")),
            (benchmarks_html, "sotaParetoSection", ('id="sotaParetoSection"', 'id="sotaParetoMount"', "assets/sota_baselines_v1.json")),
        ):
            for tok in reqs:
                self.assertIn(tok, html)
            sec_m = re.search(rf'<section[^>]*id="{sec_id}"[^>]*>.*?</section>', html, flags=re.DOTALL)
            assert sec_m is not None
            self.assertNotIn("style=", sec_m.group(0))
            self.assertIsNone(re.search(r"\son[a-z]+\s*=", sec_m.group(0), re.IGNORECASE))

        self.assertRegex(inside_js, r'import\s*\{[^}]*\brenderCausalLoopExplorer\b[^}]*\brenderActDepthFrontier\b[^}]*\}\s*from\s*["\']\./deepmind_panels\.js["\']')
        for tok in ("./assets/causal_interp_v2.json", "causalLoopExplorerMount", "actDepthFrontierMount"):
            self.assertIn(tok, inside_js)
        self.assertRegex(benchmarks_js, r'import\s*\{[^}]*\brenderSotaParetoTable\b[^}]*\}\s*from\s*["\']\./deepmind_panels\.js["\']')
        for tok in ("./assets/sota_baselines_v1.json", "sotaParetoMount"):
            self.assertIn(tok, benchmarks_js)
        for js_path, js_src in ((INSIDE_JS, inside_js), (BENCHMARKS_JS, benchmarks_js)):
            self.assertEqual(run_node_check(js_path).returncode, 0)
            for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
                self.assertNotIn(bad, js_src)
        for css_tok in (".deepmind-panel-mount", "[data-deepmind-panel]", "body.bench-obsidian [data-deepmind-panel]"):
            self.assertIn(css_tok, styles_css)

        js = """
import fs from 'node:fs';
import { renderCausalLoopExplorer, renderActDepthFrontier, renderSotaParetoTable } from './web/src/deepmind_panels.js';
const causal = JSON.parse(fs.readFileSync('./web/assets/causal_interp_v2.json', 'utf8'));
const sota = JSON.parse(fs.readFileSync('./web/assets/sota_baselines_v1.json', 'utf8'));
const causalHost = new StrictDomNode('div'), actHost = new StrictDomNode('div'), sotaHost = new StrictDomNode('div');
const cMeta = renderCausalLoopExplorer(causalHost, causal, 'loop_2'), aMeta = renderActDepthFrontier(actHost, causal, 'all');
assertCleanText('WebCausalLive', causalHost.textContent); assertCleanText('WebActLive', actHost.textContent);
if (cMeta?.layersRendered?.length !== 6 || aMeta?.visibleModes?.length !== 10) throw new Error('Bad live web causal/act counts');
const sotaCounts = {};
for (const mod of ['asr', 'snr', 'ocr', 'tts']) {
  const m = renderSotaParetoTable(sotaHost, sota, mod);
  assertCleanText('WebSotaLive_' + mod, sotaHost.textContent);
  if (!m || m.dryRun !== false || !sotaHost.textContent.includes('LIVE TELEMETRY') || sotaHost.textContent.includes('DRY-RUN PREVIEW')) throw new Error('Expected live SOTA ' + mod);
  sotaCounts[mod] = m.rowCount;
}
console.log(JSON.stringify({ ok: true, sotaCounts }));
"""
        out = run_node_json(js, strict_dom=True)
        self.assertTrue(out["ok"])
        self.assertGreaterEqual(out["sotaCounts"]["asr"], 15)
        self.assertGreaterEqual(out["sotaCounts"]["snr"], 3)
        self.assertGreaterEqual(out["sotaCounts"]["ocr"], 6)
        self.assertGreaterEqual(out["sotaCounts"]["tts"], 3)


if __name__ == "__main__":
    unittest.main()
