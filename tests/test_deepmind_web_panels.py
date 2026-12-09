"""Strict-CSP pure-DOM & Node module tests for web/src/deepmind_panels.js.

Verifies:
1. Syntax validity via `node --check web/src/deepmind_panels.js` and zero forbidden DOM/CSP patterns.
2. Two-Phase Crystallize-Then-Canonicalize Causal Loop X-Ray on live causal_interp_v2.json.
3. Universal Transformer ACT Loop-1..4 Early-Exit Depth Frontier & mode filters.
4. External SOTA Head-to-Head Pareto Table across ASR, SNR, OCR, TTS + dry_run/live/skipped states.
5. Zero-innerHTML StrictDomNode enforcement and adversarial XSS payload safety across all panels.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"
PANELS_JS = WEB_DIR / "src" / "deepmind_panels.js"
INSIDE_HTML = WEB_DIR / "inside.html"
INSIDE_JS = WEB_DIR / "src" / "inside.js"
BENCHMARKS_HTML = WEB_DIR / "benchmarks.html"
BENCHMARKS_JS = WEB_DIR / "src" / "benchmarks.js"
STYLES_CSS = WEB_DIR / "styles.css"
WEB_CAUSAL_JSON = WEB_DIR / "assets" / "causal_interp_v2.json"
WEB_SOTA_JSON = WEB_DIR / "assets" / "sota_baselines_v1.json"
CAUSAL_JSON = REPO_ROOT / "results" / "telemetry" / "causal_interp_v2.json"
SOTA_SCRIPT = REPO_ROOT / "scripts" / "colab_exp_sota_baselines.py"

_STRICT_DOM_HARNESS = r"""
class StrictDomNode {
  constructor(tag) {
    this.tagName = String(tag || '').toUpperCase();
    this.className = '';
    this.style = {};
    this._text = '';
    this.children = [];
    this.attrs = {};
    this.listeners = {};
  }
  set textContent(v) {
    this._text = String(v);
    this.children = [];
  }
  get textContent() {
    return this._text + this.children.map((c) => c.textContent).join('');
  }
  set innerHTML(_) {
    throw new Error('FORBIDDEN_INNERHTML');
  }
  set outerHTML(_) {
    throw new Error('FORBIDDEN_OUTERHTML');
  }
  insertAdjacentHTML() {
    throw new Error('FORBIDDEN_INSERT_ADJACENT_HTML');
  }
  setAttribute(k, v) {
    const key = String(k);
    if (/^on[a-z]/i.test(key)) {
      throw new Error('FORBIDDEN_INLINE_HANDLER:' + key);
    }
    this.attrs[key] = String(v);
  }
  getAttribute(k) {
    return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null;
  }
  addEventListener(evt, fn) {
    (this.listeners[evt] ||= []).push(fn);
  }
  click() {
    for (const fn of this.listeners.click || []) fn({ target: this, currentTarget: this });
  }
  appendChild(c) {
    if (c && c.tagName === '#FRAGMENT') {
      for (const ch of c.children) this.children.push(ch);
      c.children = [];
      return c;
    }
    this.children.push(c);
    return c;
  }
  append(...nodes) {
    for (const n of nodes) this.appendChild(n);
  }
  replaceChildren(...nodes) {
    this._text = '';
    this.children = [];
    for (const n of nodes) this.appendChild(n);
  }
  findAll(predicate, acc = []) {
    if (predicate(this)) acc.push(this);
    for (const ch of this.children) ch.findAll(predicate, acc);
    return acc;
  }
  findOne(predicate) {
    if (predicate(this)) return this;
    for (const ch of this.children) {
      const hit = ch.findOne(predicate);
      if (hit) return hit;
    }
    return null;
  }
}

globalThis.document = {
  createElement: (tag) => new StrictDomNode(tag),
  createElementNS: (_ns, tag) => new StrictDomNode(tag),
  createTextNode: (txt) => {
    const n = new StrictDomNode('#text');
    n._text = String(txt);
    return n;
  },
  createDocumentFragment: () => new StrictDomNode('#fragment'),
  write: () => {
    throw new Error('FORBIDDEN_DOCUMENT_WRITE');
  },
};

function assertCleanText(label, txt) {
  for (const bad of ['NaN', 'undefined', 'Infinity', '\u2014']) {
    if (txt.includes(bad)) {
      throw new Error(`${label} contains forbidden token ${JSON.stringify(bad)}`);
    }
  }
}
"""


def _run_node(script: str) -> dict:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Node execution failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return json.loads(res.stdout)


class TestDeepMindWebPanels(unittest.TestCase):
    def test_syntax_check_and_static_strict_csp_audit(self) -> None:
        self.assertTrue(PANELS_JS.is_file(), f"Missing {PANELS_JS}")
        chk = subprocess.run(
            ["node", "--check", str(PANELS_JS)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(chk.returncode, 0, f"node --check failed:\n{chk.stdout}\n{chk.stderr}")

        src = PANELS_JS.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", src, "web/src/deepmind_panels.js must contain zero em-dashes")
        for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            self.assertNotIn(forbidden, src, f"Forbidden token {forbidden!r} found in {PANELS_JS}")
        self.assertIsNone(
            re.search(r"^\s*import\s+", src, flags=re.MULTILINE),
            "web/src/deepmind_panels.js must have zero external module imports",
        )
        for required_export in (
            "export const LOOP_LAYER_ORDER",
            "export function renderCausalLoopExplorer",
            "export function renderActDepthFrontier",
            "export function renderSotaParetoTable",
        ):
            self.assertIn(required_export, src, f"Missing required export: {required_export}")

    def test_causal_loop_explorer_live_telemetry_and_interactive_selection(self) -> None:
        self.assertTrue(CAUSAL_JSON.is_file(), f"Missing live telemetry: {CAUSAL_JSON}")
        script = _STRICT_DOM_HARNESS + """
import fs from 'node:fs';
import {
  LOOP_LAYER_ORDER,
  renderCausalLoopExplorer,
} from './web/src/deepmind_panels.js';

const expectedOrder = ['loop_0_embed', 'loop_1', 'loop_2', 'loop_3', 'loop_4', 'final_enc_out'];
if (JSON.stringify(LOOP_LAYER_ORDER) !== JSON.stringify(expectedOrder)) {
  throw new Error('LOOP_LAYER_ORDER mismatch: ' + JSON.stringify(LOOP_LAYER_ORDER));
}

const causal = JSON.parse(fs.readFileSync('./results/telemetry/causal_interp_v2.json', 'utf8'));
const host = new StrictDomNode('div');

// Default selectedLoopKey = 'loop_2'
const meta = renderCausalLoopExplorer(host, causal);
if (!meta || meta.selectedLoopKey !== 'loop_2') {
  throw new Error('Expected default selectedLoopKey loop_2, got ' + JSON.stringify(meta));
}
if (meta.layersRendered.length !== 6) {
  throw new Error('Expected 6 layers rendered, got ' + meta.layersRendered.length);
}

const txt = host.textContent;
assertCleanText('CausalLoopExplorer', txt);
for (const tok of [
  'Two-Phase Crystallize-Then-Canonicalize',
  'Peak Loop-2',
  '12.9x',
  '86.0%',
  '0.0602',
  '0.5193',
  '0.7789',
  '0.4098',
  '0.2692',
  '0.1090',
  '-0.0360',
  '+0.2572',
  '39.17%',
  '67.50%',
  '60.83%',
  '35.0%',
  '37.5%',
  '45.0%',
  '0.6721',
  '0.8324',
  '0.9143',
  '1.0534',
]) {
  if (!txt.includes(tok)) throw new Error('CausalLoopExplorer missing live token: ' + tok);
}

const rows = host.findAll((n) => n.tagName === 'TR' && n.getAttribute('data-loop-row'));
if (rows.length !== 6) throw new Error('Expected 6 layer rows, got ' + rows.length);
const highlighted = rows.filter((r) => r.className.includes('highlight-row'));
if (highlighted.length !== 1 || highlighted[0].getAttribute('data-loop-row') !== 'loop_2') {
  throw new Error('Expected loop_2 row highlighted');
}

// Interactive click switching to loop_4
const loop4Btn = host.findOne((n) => n.tagName === 'BUTTON' && n.getAttribute('data-loop-key') === 'loop_4');
if (!loop4Btn) throw new Error('Missing interactive loop_4 button');
loop4Btn.click();
const panelAfterClick = host.findOne((n) => n.getAttribute('data-deepmind-panel') === 'causal-loop-explorer');
if (!panelAfterClick || panelAfterClick.getAttribute('data-selected-loop') !== 'loop_4') {
  throw new Error('Interactive click did not switch selected loop to loop_4');
}
const rowsAfter = host.findAll((n) => n.tagName === 'TR' && n.getAttribute('data-loop-row'));
const hiAfter = rowsAfter.filter((r) => r.className.includes('highlight-row'));
if (hiAfter.length !== 1 || hiAfter[0].getAttribute('data-loop-row') !== 'loop_4') {
  throw new Error('Expected loop_4 row highlighted after click');
}

// Invalid loop key falls back gracefully to loop_2
const metaFallback = renderCausalLoopExplorer(host, causal, 'nonexistent_loop');
if (!metaFallback || metaFallback.selectedLoopKey !== 'loop_2') {
  throw new Error('Expected invalid selectedLoopKey fallback to loop_2');
}

// Graceful empty-state fallback
const emptyRes1 = renderCausalLoopExplorer(host, null);
const emptyTxt1 = host.textContent;
assertCleanText('CausalEmptyNull', emptyTxt1);
if (emptyRes1 !== null || !emptyTxt1.toLowerCase().includes('unavailable')) {
  throw new Error('Expected graceful empty state for null payload');
}
const emptyRes2 = renderCausalLoopExplorer(host, { experiments: {} });
if (emptyRes2 !== null || !host.textContent.toLowerCase().includes('unavailable')) {
  throw new Error('Expected graceful empty state for empty payload');
}

console.log(JSON.stringify({
  ok: true,
  crystallizationRatioX: Number(meta.crystallizationRatioX.toFixed(1)),
  canonicalErasurePct: Number(meta.canonicalErasurePct.toFixed(1)),
  layers: meta.layersRendered,
}));
"""
        out = _run_node(script)
        self.assertTrue(out["ok"])
        self.assertAlmostEqual(out["crystallizationRatioX"], 12.9, places=1)
        self.assertAlmostEqual(out["canonicalErasurePct"], 86.0, places=1)
        self.assertEqual(
            out["layers"],
            ["loop_0_embed", "loop_1", "loop_2", "loop_3", "loop_4", "final_enc_out"],
        )

    def test_act_depth_frontier_live_telemetry_and_filters(self) -> None:
        self.assertTrue(CAUSAL_JSON.is_file(), f"Missing live telemetry: {CAUSAL_JSON}")
        script = _STRICT_DOM_HARNESS + """
import fs from 'node:fs';
import { renderActDepthFrontier } from './web/src/deepmind_panels.js';

const causal = JSON.parse(fs.readFileSync('./results/telemetry/causal_interp_v2.json', 'utf8'));
const host = new StrictDomNode('div');

const allModes = ['<punct>', '<norm>', '<g2p>', '<roman>', '<fix>', '<bn>', '<mix>', '<dialect>', '<register>', '<en>'];

// 1. All 10 modes
const metaAll = renderActDepthFrontier(host, causal, 'all');
if (!metaAll || metaAll.visibleModes.length !== 10) {
  throw new Error('Expected 10 ACT modes, got ' + JSON.stringify(metaAll));
}
const txtAll = host.textContent;
assertCleanText('ActAll', txtAll);
for (const mode of allModes) {
  if (!txtAll.includes(mode)) throw new Error('ACT table missing mode ' + mode);
}
for (const tok of ['3.2 / 4', '20.0%', '1.35x', 'Loop 2', 'Loop 3', 'Loop 4', '50.0%', '25.0%', '0.0%', '100.0%', '3.51%', '2.96%', '23.57%']) {
  if (!txtAll.includes(tok)) throw new Error('ACT table missing live metric ' + tok);
}

// 2. Early filter -> <g2p>, <roman>
const metaEarly = renderActDepthFrontier(host, causal, 'early');
if (!metaEarly || JSON.stringify(metaEarly.visibleModes) !== JSON.stringify(['<g2p>', '<roman>'])) {
  throw new Error('Expected early modes [<g2p>, <roman>], got ' + JSON.stringify(metaEarly?.visibleModes));
}
const earlyRows = host.findAll((n) => n.tagName === 'TR' && n.getAttribute('data-sense-mode'));
if (earlyRows.length !== 2) throw new Error('Expected 2 rows for early filter, got ' + earlyRows.length);
assertCleanText('ActEarly', host.textContent);

// 3. Deep filter -> 8 deep reasoning modes
const metaDeep = renderActDepthFrontier(host, causal, 'deep');
if (!metaDeep || metaDeep.visibleModes.length !== 8) {
  throw new Error('Expected 8 deep modes, got ' + JSON.stringify(metaDeep?.visibleModes));
}
const deepRows = host.findAll((n) => n.tagName === 'TR' && n.getAttribute('data-sense-mode'));
if (deepRows.length !== 8) throw new Error('Expected 8 rows for deep filter, got ' + deepRows.length);
if (host.textContent.includes('<g2p>') && deepRows.some((r) => r.getAttribute('data-sense-mode') === '<g2p>')) {
  throw new Error('Early mode <g2p> leaked into deep filter table');
}
assertCleanText('ActDeep', host.textContent);

// 4. Interactive filter click switching (deep -> early)
const earlyBtn = host.findOne((n) => n.tagName === 'BUTTON' && n.getAttribute('data-act-filter-btn') === 'early');
if (!earlyBtn) throw new Error('Missing early filter button');
earlyBtn.click();
const panelAfter = host.findOne((n) => n.getAttribute('data-deepmind-panel') === 'act-depth-frontier');
if (!panelAfter || panelAfter.getAttribute('data-act-filter') !== 'early') {
  throw new Error('Clicking early filter button did not update panel filter');
}

// 5. Graceful empty-state fallback
const emptyRes = renderActDepthFrontier(host, null, 'all');
if (emptyRes !== null || !host.textContent.toLowerCase().includes('unavailable')) {
  throw new Error('Expected graceful empty state for null ACT payload');
}

console.log(JSON.stringify({
  ok: true,
  allCount: metaAll.visibleModes.length,
  earlyModes: metaEarly.visibleModes,
  deepCount: metaDeep.visibleModes.length,
}));
"""
        out = _run_node(script)
        self.assertTrue(out["ok"])
        self.assertEqual(out["allCount"], 10)
        self.assertEqual(out["earlyModes"], ["<g2p>", "<roman>"])
        self.assertEqual(out["deepCount"], 8)

    def test_sota_pareto_table_all_modalities_dry_run_live_and_skipped(self) -> None:
        self.assertTrue(SOTA_SCRIPT.is_file(), f"Missing {SOTA_SCRIPT}")
        with tempfile.TemporaryDirectory() as tmpdir:
            gen = subprocess.run(
                [sys.executable, str(SOTA_SCRIPT), "--dry-run", "--out-dir", tmpdir],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, f"SOTA dry-run generator failed:\n{gen.stdout}\n{gen.stderr}")
            sota_json_path = Path(tmpdir) / "sota_baselines_v1.json"
            self.assertTrue(sota_json_path.is_file(), f"Dry-run JSON not created at {sota_json_path}")

            script = _STRICT_DOM_HARNESS + f"""
import fs from 'node:fs';
import {{ renderSotaParetoTable }} from './web/src/deepmind_panels.js';

const sota = JSON.parse(fs.readFileSync({json.dumps(str(sota_json_path))}, 'utf8'));
const host = new StrictDomNode('div');

// 1. ASR modality (dry_run preview)
const asrMeta = renderSotaParetoTable(host, sota, 'asr');
if (!asrMeta || !asrMeta.dryRun || asrMeta.splitsRendered.length !== 3) {{
  throw new Error('Unexpected ASR meta: ' + JSON.stringify(asrMeta));
}}
const asrTxt = host.textContent;
assertCleanText('SotaASR', asrTxt);
for (const tok of [
  'DRY-RUN PREVIEW',
  'SUBAK.KO',
  'IndicTTS',
  'FLEURS-bn',
  'Shobdo Ear v1.4',
  'Whisper-tiny',
  'Whisper-base',
  'Whisper-small',
  'Whisper-large-v3-turbo',
  'BanglaASR',
  '23.31 MB',
  '151.00 MB',
  '1620.00 MB',
  '0.031',
  '5.97x',
  '79.03x',
  'Dominated by Shobdo',
  'p = ',
]) {{
  if (!asrTxt.includes(tok)) throw new Error('ASR SOTA table missing token: ' + tok);
}}

// 2. SNR pink-noise degradation table
const snrMeta = renderSotaParetoTable(host, sota, 'snr');
const snrTxt = host.textContent;
assertCleanText('SotaSNR', snrTxt);
for (const tok of ['Clean', '20 dB', '10 dB', '5 dB', '0 dB', 'pink noise', 'Shobdo Ear v1.4', 'Whisper-tiny', 'Whisper-base']) {{
  if (!snrTxt.includes(tok)) throw new Error('SNR SOTA table missing token: ' + tok);
}}
if (!snrMeta || snrMeta.rowCount < 3) throw new Error('Expected >=3 SNR rows');

// 3. OCR modality
const ocrMeta = renderSotaParetoTable(host, sota, 'ocr');
const ocrTxt = host.textContent;
assertCleanText('SotaOCR', ocrTxt);
for (const tok of ['Shobdo Read v2.1', 'Tesseract 5', 'EasyOCR', '6.19 MB', '18.5 ms/line', 'Dominated by Shobdo', 'p = ']) {{
  if (!ocrTxt.includes(tok)) throw new Error('OCR SOTA table missing token: ' + tok);
}}
if (!ocrMeta || ocrMeta.splitsRendered.length !== 3) throw new Error('Expected 3 OCR splits');

// 4. TTS modality
const ttsMeta = renderSotaParetoTable(host, sota, 'tts');
const ttsTxt = host.textContent;
assertCleanText('SotaTTS', ttsTxt);
for (const tok of ['Shobdo Voice v2 Pro', 'Shobdo Voice v2 Lite', 'Meta MMS-TTS-ben', '9.95 MB', '145.00 MB', 'CC-BY-NC-4.0', 'Dominated by Shobdo', 'p = ']) {{
  if (!ttsTxt.includes(tok)) throw new Error('TTS SOTA table missing token: ' + tok);
}}

// 5. Interactive modality tab click (tts -> asr)
const asrTabBtn = host.findOne((n) => n.tagName === 'BUTTON' && n.getAttribute('data-sota-modality-btn') === 'asr');
if (!asrTabBtn) throw new Error('Missing ASR modality button');
asrTabBtn.click();
const rootAfterClick = host.findOne((n) => n.getAttribute('data-deepmind-panel') === 'sota-pareto-table');
if (!rootAfterClick || rootAfterClick.getAttribute('data-sota-modality') !== 'asr') {{
  throw new Error('Modality tab click did not switch back to asr');
}}

// 6. Live payload (dry_run: false, status: 'ok') suppresses dry-run banner and displays LIVE TELEMETRY
const liveSota = JSON.parse(JSON.stringify(sota));
liveSota.dry_run = false;
liveSota.data_provenance = 'live_colab_t4_eval';
for (const sp of Object.values(liveSota.tasks.asr.splits)) {{
  for (const rec of Object.values(sp.models)) rec.status = 'ok';
}}
const liveMeta = renderSotaParetoTable(host, liveSota, 'asr');
const liveTxt = host.textContent;
assertCleanText('SotaLive', liveTxt);
if (liveMeta.dryRun !== false || !liveTxt.includes('LIVE TELEMETRY') || liveTxt.includes('DRY-RUN PREVIEW')) {{
  throw new Error('Live SOTA payload should show LIVE TELEMETRY and omit DRY-RUN PREVIEW');
}}

// 7. Skipped & error baselines handled gracefully without NaN or throws
const skippedSota = JSON.parse(JSON.stringify(liveSota));
skippedSota.tasks.ocr.splits.printed_multifont.models.tesseract_5_ben = {{
  model_id: 'tesseract_5_ben',
  status: 'skipped',
  skip_reason: 'tesseract-ocr-ben unavailable in runtime environment',
  license: 'Apache-2.0',
}};
skippedSota.tasks.asr.splits.subakko_bd_test.models.whisper_large_v3_turbo = {{
  model_id: 'whisper_large_v3_turbo',
  status: 'error',
  error: 'CUDA out of memory during decode',
  license: 'MIT',
}};
skippedSota.tasks.snr.models.whisper_base.levels['0db'] = {{
  status: 'skipped',
  skip_reason: 'noise mixer skipped',
}};
skippedSota.tasks.tts.models.mms_tts_ben = {{
  model_id: 'mms_tts_ben',
  status: 'skipped',
  skip_reason: 'mms-tts-ben weights not cached',
  license: 'CC-BY-NC-4.0',
}};

const skOcr = renderSotaParetoTable(host, skippedSota, 'ocr');
const skOcrTxt = host.textContent;
assertCleanText('SkippedOCR', skOcrTxt);
if (skOcr.skippedCount < 1 || !skOcrTxt.includes('Skipped') || !skOcrTxt.includes('tesseract-ocr-ben unavailable')) {{
  throw new Error('Skipped OCR baseline not rendered gracefully');
}}

const skAsr = renderSotaParetoTable(host, skippedSota, 'asr');
const skAsrTxt = host.textContent;
assertCleanText('SkippedASR', skAsrTxt);
if (skAsr.skippedCount < 1 || !skAsrTxt.includes('Error') || !skAsrTxt.includes('CUDA out of memory')) {{
  throw new Error('Error ASR baseline not rendered gracefully');
}}

const skSnr = renderSotaParetoTable(host, skippedSota, 'snr');
assertCleanText('SkippedSNR', host.textContent);
if (skSnr.skippedCount < 1 || !host.textContent.includes('Skipped')) {{
  throw new Error('Skipped SNR level not rendered gracefully');
}}

const skTts = renderSotaParetoTable(host, skippedSota, 'tts');
assertCleanText('SkippedTTS', host.textContent);
if (skTts.skippedCount < 1 || !host.textContent.includes('mms-tts-ben weights not cached')) {{
  throw new Error('Skipped TTS baseline not rendered gracefully');
}}

// 8. Graceful empty-state fallback
if (renderSotaParetoTable(host, null, 'asr') !== null || !host.textContent.toLowerCase().includes('unavailable')) {{
  throw new Error('Expected graceful empty state for null SOTA payload');
}}

console.log(JSON.stringify({{
  ok: true,
  asrRows: asrMeta.rowCount,
  snrRows: snrMeta.rowCount,
  ocrRows: ocrMeta.rowCount,
  ttsRows: ttsMeta.rowCount,
}}));
"""
            out = _run_node(script)
            self.assertTrue(out["ok"])
            self.assertEqual(out["asrRows"], 21)
            self.assertEqual(out["snrRows"], 3)
            self.assertEqual(out["ocrRows"], 9)
            self.assertEqual(out["ttsRows"], 3)

    def test_xss_injection_immunity_all_renderers(self) -> None:
        self.assertTrue(CAUSAL_JSON.is_file(), f"Missing live telemetry: {CAUSAL_JSON}")
        with tempfile.TemporaryDirectory() as tmpdir:
            gen = subprocess.run(
                [sys.executable, str(SOTA_SCRIPT), "--dry-run", "--out-dir", tmpdir],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(gen.returncode, 0, f"SOTA dry-run generator failed:\n{gen.stdout}\n{gen.stderr}")
            sota_json_path = Path(tmpdir) / "sota_baselines_v1.json"

            script = _STRICT_DOM_HARNESS + f"""
import fs from 'node:fs';
import {{
  renderCausalLoopExplorer,
  renderActDepthFrontier,
  renderSotaParetoTable,
}} from './web/src/deepmind_panels.js';

const xss1 = '<script>window.__deepmindPwn=1</script>';
const xss2 = '<img src=x onerror="window.__deepmindPwn=2">';
const xss3 = '"><svg onload=alert(3)>';

const causal = JSON.parse(fs.readFileSync('./results/telemetry/causal_interp_v2.json', 'utf8'));
causal.experiment_id = xss1;
causal.experiments.patching.dataset_source = xss2;
causal.experiments.patching.qualitative_counterfactuals[0].patched_outputs.loop_2 = xss3;
causal.experiments.act.dataset_source = xss1;

const host = new StrictDomNode('div');

// 1. Causal Loop Explorer XSS check
renderCausalLoopExplorer(host, causal, 'loop_2');
const cTxt = host.textContent;
for (const probe of [xss1, xss2, xss3]) {{
  if (!cTxt.includes(probe)) throw new Error('Causal XSS probe missing as inert textContent: ' + probe);
}}

// 2. ACT Depth Frontier XSS check
renderActDepthFrontier(host, causal, 'all');
if (!host.textContent.includes(xss1)) {{
  throw new Error('ACT XSS probe missing as inert textContent');
}}

// 3. SOTA Pareto Table XSS check (active + skipped)
const sota = JSON.parse(fs.readFileSync({json.dumps(str(sota_json_path))}, 'utf8'));
sota.experiment_id = xss1;
sota.tasks.asr.splits.subakko_bd_test.models.whisper_tiny.source_id = xss2;
sota.tasks.ocr.splits.printed_multifont.models.easyocr_bn = {{
  model_id: 'easyocr_bn',
  status: 'skipped',
  skip_reason: xss3,
  license: 'Apache-2.0',
}};

renderSotaParetoTable(host, sota, 'asr');
if (!host.textContent.includes(xss1) || !host.textContent.includes(xss2)) {{
  throw new Error('SOTA ASR XSS probes missing as inert textContent');
}}

renderSotaParetoTable(host, sota, 'ocr');
if (!host.textContent.includes(xss3)) {{
  throw new Error('SOTA OCR skipped XSS probe missing as inert textContent');
}}

console.log(JSON.stringify({{ ok: true, xssProbesVerified: 3 }}));
"""
            out = _run_node(script)
            self.assertTrue(out["ok"])
            self.assertEqual(out["xssProbesVerified"], 3)

    def test_live_github_pages_mounting_inside_and_benchmarks_strict_csp(self) -> None:
        for path in (
            INSIDE_HTML,
            INSIDE_JS,
            BENCHMARKS_HTML,
            BENCHMARKS_JS,
            STYLES_CSS,
            WEB_CAUSAL_JSON,
            WEB_SOTA_JSON,
        ):
            self.assertTrue(path.is_file(), f"Missing required web file: {path}")

        inside_html = INSIDE_HTML.read_text(encoding="utf-8")
        benchmarks_html = BENCHMARKS_HTML.read_text(encoding="utf-8")
        inside_js = INSIDE_JS.read_text(encoding="utf-8")
        benchmarks_js = BENCHMARKS_JS.read_text(encoding="utf-8")
        styles_css = STYLES_CSS.read_text(encoding="utf-8")

        for label, txt in (
            ("web/inside.html", inside_html),
            ("web/benchmarks.html", benchmarks_html),
            ("web/src/inside.js", inside_js),
            ("web/src/benchmarks.js", benchmarks_js),
            ("web/styles.css", styles_css),
        ):
            self.assertNotIn("\u2014", txt, f"Forbidden em-dash found in {label}")

        # 1. web/inside.html mounts #causalLoopSection with #causalLoopExplorerMount & #actDepthFrontierMount
        for tok in (
            'id="causalLoopSection"',
            'id="causalLoopExplorerMount"',
            'id="actDepthFrontierMount"',
            "assets/causal_interp_v2.json",
        ):
            self.assertIn(tok, inside_html, f"web/inside.html missing {tok}")
        causal_sec_m = re.search(
            r'<section[^>]*id="causalLoopSection"[^>]*>.*?</section>',
            inside_html,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(causal_sec_m, "Could not locate #causalLoopSection block in web/inside.html")
        self.assertNotIn("style=", causal_sec_m.group(0), "#causalLoopSection must contain zero inline styles")
        self.assertIsNone(re.search(r"\son[a-z]+\s*=", causal_sec_m.group(0), re.IGNORECASE))

        # 2. web/benchmarks.html mounts #sotaParetoSection with #sotaParetoMount
        for tok in (
            'id="sotaParetoSection"',
            'id="sotaParetoMount"',
            "assets/sota_baselines_v1.json",
        ):
            self.assertIn(tok, benchmarks_html, f"web/benchmarks.html missing {tok}")
        sota_sec_m = re.search(
            r'<section[^>]*id="sotaParetoSection"[^>]*>.*?</section>',
            benchmarks_html,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(sota_sec_m, "Could not locate #sotaParetoSection block in web/benchmarks.html")
        self.assertNotIn("style=", sota_sec_m.group(0), "#sotaParetoSection must contain zero inline styles")
        self.assertIsNone(re.search(r"\son[a-z]+\s*=", sota_sec_m.group(0), re.IGNORECASE))

        # 3. web/src/inside.js & web/src/benchmarks.js import deepmind_panels.js cleanly with zero innerHTML
        self.assertRegex(
            inside_js,
            r'import\s*\{[^}]*\brenderCausalLoopExplorer\b[^}]*\brenderActDepthFrontier\b[^}]*\}\s*from\s*["\']\./deepmind_panels\.js["\']',
            "web/src/inside.js must import renderCausalLoopExplorer & renderActDepthFrontier from ./deepmind_panels.js",
        )
        for tok in ("./assets/causal_interp_v2.json", "causalLoopExplorerMount", "actDepthFrontierMount"):
            self.assertIn(tok, inside_js, f"web/src/inside.js missing {tok}")

        self.assertRegex(
            benchmarks_js,
            r'import\s*\{[^}]*\brenderSotaParetoTable\b[^}]*\}\s*from\s*["\']\./deepmind_panels\.js["\']',
            "web/src/benchmarks.js must import renderSotaParetoTable from ./deepmind_panels.js",
        )
        for tok in ("./assets/sota_baselines_v1.json", "sotaParetoMount"):
            self.assertIn(tok, benchmarks_js, f"web/src/benchmarks.js missing {tok}")

        for js_path, js_src in ((INSIDE_JS, inside_js), (BENCHMARKS_JS, benchmarks_js)):
            chk = subprocess.run(["node", "--check", str(js_path)], cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"node --check failed for {js_path}:\n{chk.stderr}")
            for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
                self.assertNotIn(forbidden, js_src, f"Forbidden token {forbidden!r} found in {js_path}")

        # 4. web/styles.css provides light & dark-obsidian styling for deepmind_panels.js
        for css_tok in (".deepmind-panel-mount", "[data-deepmind-panel]", "body.bench-obsidian [data-deepmind-panel]"):
            self.assertIn(css_tok, styles_css, f"web/styles.css missing DeepMind panel styling selector {css_tok!r}")

        # 5. Live web/assets JSON renders cleanly through deepmind_panels.js and both page scripts import cleanly
        script = _STRICT_DOM_HARNESS + """
import fs from 'node:fs';
import {
  renderCausalLoopExplorer,
  renderActDepthFrontier,
  renderSotaParetoTable,
} from './web/src/deepmind_panels.js';

const causal = JSON.parse(fs.readFileSync('./web/assets/causal_interp_v2.json', 'utf8'));
const sota = JSON.parse(fs.readFileSync('./web/assets/sota_baselines_v1.json', 'utf8'));

const causalHost = new StrictDomNode('div');
const actHost = new StrictDomNode('div');
const sotaHost = new StrictDomNode('div');

const cMeta = renderCausalLoopExplorer(causalHost, causal, 'loop_2');
const aMeta = renderActDepthFrontier(actHost, causal, 'all');
assertCleanText('WebCausalLive', causalHost.textContent);
assertCleanText('WebActLive', actHost.textContent);
if (!cMeta || cMeta.layersRendered.length !== 6) throw new Error('Expected 6 causal layers on web/assets JSON');
if (!aMeta || aMeta.visibleModes.length !== 10) throw new Error('Expected 10 ACT modes on web/assets JSON');

const sotaCounts = {};
for (const mod of ['asr', 'snr', 'ocr', 'tts']) {
  const mMeta = renderSotaParetoTable(sotaHost, sota, mod);
  const txt = sotaHost.textContent;
  assertCleanText('WebSotaLive_' + mod, txt);
  if (!mMeta || mMeta.dryRun !== false || !txt.includes('LIVE TELEMETRY') || txt.includes('DRY-RUN PREVIEW')) {
    throw new Error('Expected live SOTA telemetry without dry-run banner for modality ' + mod);
  }
  sotaCounts[mod] = mMeta.rowCount;
}

console.log(JSON.stringify({ ok: true, sotaCounts }));
"""
        out = _run_node(script)
        self.assertTrue(out["ok"])
        self.assertGreaterEqual(out["sotaCounts"]["asr"], 15)
        self.assertGreaterEqual(out["sotaCounts"]["snr"], 3)
        self.assertGreaterEqual(out["sotaCounts"]["ocr"], 6)
        self.assertGreaterEqual(out["sotaCounts"]["tts"], 3)


if __name__ == "__main__":
    unittest.main()
