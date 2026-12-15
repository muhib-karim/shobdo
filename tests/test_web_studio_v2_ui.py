"""UI contract, asset integrity, AutoResearch JSON parity, XSS-safe DOM rendering, and JS syntax tests."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import unittest

from scripts.autoresearch_ledger import (
    DEFAULT_JSON,
    DEFAULT_TSV,
    best_by_track,
    load_results,
    render_json,
    row_to_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"
VOICE_V2_SAMPLES = (
    ("voice_v2_in_female.wav", "bn-IN Female"),
    ("voice_v2_in_male.wav", "bn-IN Male"),
    ("voice_v2_bd_female.wav", "bn-BD Female"),
    ("voice_v2_bd_male.wav", "bn-BD Male"),
)


def _extract_local_refs(text: str) -> list[str]:
    """Extract local relative ./ paths from HTML attributes and JS string literals."""
    refs: set[str] = set()
    # HTML href/src attributes starting with ./
    for m in re.finditer(r'(?:href|src)\s*=\s*["\'](\./[^"\']+)["\']', text):
        refs.add(m.group(1))
    # Explicit relative file paths in SW precache list, scripts, or docs examples
    for m in re.finditer(
        r'["\'](\./(?:(?:assets|src|models|apps)/[^"\']+|styles\.css|favicon\.svg|manifest\.webmanifest|index\.html|inside\.html|benchmarks\.html|docs\.html))["\']',
        text,
    ):
        refs.add(m.group(1))
    return sorted(refs)


class TestWebStudioV2UI(unittest.TestCase):
    def test_all_local_relative_assets_in_html_and_sw_exist_on_disk(self) -> None:
        targets = (
            WEB_DIR / "index.html",
            WEB_DIR / "benchmarks.html",
            WEB_DIR / "inside.html",
            WEB_DIR / "docs.html",
            WEB_DIR / "sw.js",
        )
        total_checked = 0
        for page in targets:
            self.assertTrue(page.is_file(), f"Missing web file: {page}")
            txt = page.read_text(encoding="utf-8")
            refs = _extract_local_refs(txt)
            self.assertGreater(len(refs), 0, f"Expected local relative asset references in {page.name}")
            for raw_ref in refs:
                clean = raw_ref.split("#", 1)[0].split("?", 1)[0]
                if clean in ("./", "."):
                    continue
                if "${" in clean:
                    continue
                resolved = (WEB_DIR / clean[2:]).resolve()
                self.assertTrue(
                    resolved.is_file(),
                    f"Broken local asset link {raw_ref!r} in {page.relative_to(REPO_ROOT)} -> {resolved}",
                )
                total_checked += 1

        # Explicitly verify manifest.v2.json and every sample referenced in app.js exist on disk.
        self.assertTrue((WEB_DIR / "models" / "manifest.v2.json").is_file())
        app_js = (WEB_DIR / "src" / "app.js").read_text(encoding="utf-8")
        sample_wavs = sorted(set(re.findall(r'["\']([A-Za-z0-9_.-]+\.wav)["\']', app_js)))
        self.assertGreaterEqual(len(sample_wavs), 14, "Expected all 4 Voice v2.0 + 10 v0.3 WAV samples in app.js")
        for wav in sample_wavs:
            wav_path = WEB_DIR / "assets" / "samples" / wav
            self.assertTrue(wav_path.is_file(), f"Sample WAV referenced in app.js missing on disk: {wav_path}")
        self.assertGreater(total_checked, 40)

    def test_voice_v2_four_speaker_samples_wired_in_studio_and_sw(self) -> None:
        idx_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        app_js = (WEB_DIR / "src" / "app.js").read_text(encoding="utf-8")
        sw_js = (WEB_DIR / "sw.js").read_text(encoding="utf-8")

        self.assertIn('data-sample-filter="v2"', idx_html)
        for wav, label in VOICE_V2_SAMPLES:
            wav_path = WEB_DIR / "assets" / "samples" / wav
            self.assertTrue(wav_path.is_file(), f"Missing Voice v2.0 studio sample: {wav_path}")
            header = wav_path.read_bytes()[:12]
            self.assertEqual(header[:4], b"RIFF", f"{wav} is not a valid RIFF WAV")
            self.assertEqual(header[8:12], b"WAVE", f"{wav} is not a valid WAVE file")

            rel = f"./assets/samples/{wav}"
            self.assertIn(rel, idx_html, f"web/index.html missing sample link {rel}")
            self.assertIn(label, idx_html, f"web/index.html missing speaker label {label}")
            self.assertIn(wav, app_js, f"web/src/app.js missing sample {wav}")
            self.assertIn(label, app_js, f"web/src/app.js missing speaker label {label}")
            self.assertIn(rel, sw_js, f"web/sw.js missing precache entry {rel}")

        self.assertIn("./assets/autoresearch_ledger.json", sw_js)
        m_cache = re.search(r'const\s+SHELL_CACHE\s*=\s*"([^"]+)"', sw_js)
        self.assertIsNotNone(m_cache, "web/sw.js missing SHELL_CACHE declaration")
        cache_name = m_cache.group(1)
        self.assertTrue(cache_name.startswith("shobdo-shell-"), f"Unexpected SHELL_CACHE prefix: {cache_name}")
        self.assertNotEqual(cache_name, "shobdo-shell-v2", "SHELL_CACHE must be bumped past shobdo-shell-v2 for v1.0.0")

    def test_autoresearch_ledger_json_matches_results_tsv_row_for_row(self) -> None:
        rows = load_results(DEFAULT_TSV)
        self.assertTrue(DEFAULT_JSON.is_file(), f"Missing generated ledger JSON: {DEFAULT_JSON}")

        raw_json = DEFAULT_JSON.read_text(encoding="utf-8")
        self.assertEqual(raw_json, render_json(rows), "web/assets/autoresearch_ledger.json drifted from results.tsv")

        payload = json.loads(raw_json)
        self.assertEqual(payload["source"], "autoresearch/results.tsv")
        self.assertEqual(payload["total_experiments"], len(rows))
        self.assertEqual(len(payload["experiments"]), len(rows))
        self.assertEqual(sum(payload["status_counts"].values()), len(rows))

        for idx, (tsv_row, json_row) in enumerate(zip(rows, payload["experiments"])):
            self.assertEqual(json_row, row_to_dict(tsv_row), f"Row {idx} ({tsv_row.exp_id}) mismatch")

        expected_best = best_by_track(rows)
        for track, best_row in expected_best.items():
            self.assertIn(track, payload["tracks"])
            self.assertEqual(payload["tracks"][track]["best"], row_to_dict(best_row))

    def test_benchmarks_autoresearch_ui_wiring_and_xss_safe_renderer(self) -> None:
        b_html = (WEB_DIR / "benchmarks.html").read_text(encoding="utf-8")
        b_js = (WEB_DIR / "src" / "benchmarks.js").read_text(encoding="utf-8")

        for tok in (
            'id="autoresearch-ledger"',
            'id="autoresearch-track-filters"',
            'id="autoresearch-summary"',
            'id="autoresearch-root"',
            'data-ar-track="all"',
            'data-ar-track="voice"',
            'data-ar-track="sense"',
            'data-ar-track="ear"',
            'data-ar-track="read"',
            "./assets/autoresearch_ledger.json",
        ):
            self.assertIn(tok, b_html, f"web/benchmarks.html missing {tok}")

        self.assertIn("./assets/autoresearch_ledger.json", b_js)
        self.assertIn("export function renderAutoResearchLedger", b_js)
        ar_section = b_js.split("export function renderAutoResearchLedger", 1)[1]
        self.assertNotIn("innerHTML", ar_section, "AutoResearch renderer must use safe DOM APIs (zero innerHTML)")
        self.assertNotIn("outerHTML", ar_section, "AutoResearch renderer must use safe DOM APIs (zero outerHTML)")
        self.assertNotIn("insertAdjacentHTML", ar_section)

        # Execute renderAutoResearchLedger directly in Node against real JSON + XSS probe.
        node_script = """
import fs from 'node:fs';
import { renderAutoResearchLedger } from './web/src/benchmarks.js';

class MockNode {
  constructor(tag) {
    this.tagName = tag;
    this.className = '';
    this._text = '';
    this.children = [];
    this.attrs = {};
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  set innerHTML(_) { throw new Error('XSS_FORBIDDEN_INNERHTML'); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  appendChild(c) { this.children.push(c); return c; }
  append(...nodes) { for (const n of nodes) this.children.push(n); }
  replaceChildren(...nodes) { this._text = ''; this.children = [...nodes]; }
}
globalThis.document = {
  createElement: (tag) => new MockNode(tag),
  createTextNode: (txt) => { const n = new MockNode('#text'); n._text = String(txt); return n; },
};

const ledger = JSON.parse(fs.readFileSync('./web/assets/autoresearch_ledger.json', 'utf8'));
const root = new MockNode('div');
const summary = new MockNode('div');

renderAutoResearchLedger(root, summary, ledger, 'all');
const allTxt = root.textContent;
for (const exp of ledger.experiments) {
  if (!allTxt.includes(exp.exp_id) || !allTxt.includes(exp.status) || !allTxt.includes(exp.commit)) {
    throw new Error('Missing experiment fields for ' + exp.exp_id);
  }
}

for (const track of ['voice', 'sense', 'ear', 'read']) {
  renderAutoResearchLedger(root, summary, ledger, track);
  const tbody = root.children[0].children[0].children[1];
  const expectedN = ledger.experiments.filter((e) => e.track === track).length;
  if (tbody.children.length !== expectedN) {
    throw new Error(`Track ${track}: expected ${expectedN} rows, got ${tbody.children.length}`);
  }
}

// XSS payload stays inert literal textContent and never invokes innerHTML
const xssPayload = '<img src=x onerror="window.__pwn=1">';
const xssLedger = {
  ...ledger,
  experiments: [{ ...ledger.experiments[0], description: xssPayload }],
};
renderAutoResearchLedger(root, summary, xssLedger, 'all');
if (!root.textContent.includes(xssPayload)) throw new Error('XSS literal payload missing from textContent');
console.log('AUTORESEARCH_DOM_OK');
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"AutoResearch Node DOM test failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("AUTORESEARCH_DOM_OK", res.stdout)

    def test_studio_pro_v100_copy_hygiene_and_zero_stale_v12_v20_labels(self) -> None:
        idx_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        app_js = (WEB_DIR / "src" / "app.js").read_text(encoding="utf-8")
        vt_html = (WEB_DIR / "apps" / "voice-typing.html").read_text(encoding="utf-8")
        a11y_html = (WEB_DIR / "apps" / "a11y-reader.html").read_text(encoding="utf-8")

        stale_tokens = ("Ear v1.2", "16.59%", "12.44%", "8.44 ms", "Read v2.0", "2.14%")
        audited_files = [
            WEB_DIR / "index.html",
            WEB_DIR / "src" / "app.js",
            *sorted((WEB_DIR / "apps").glob("*.html")),
        ]
        for path in audited_files:
            txt = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"Forbidden em-dash in {path.relative_to(REPO_ROOT)}")
            for stale in stale_tokens:
                self.assertNotIn(stale, txt, f"Stale label {stale!r} still present in {path.relative_to(REPO_ROOT)}")

        # Required v1.0.0 Ear v1.3 + Read v2.1 + N-Best LM + CalibratedRepairGuard copy & controls in index.html
        for tok in (
            "Ear v1.3",
            "10.90%",
            "9.49%",
            "9.33 ms",
            "Read v2.1",
            "2.02%",
            "7.33%",
            "Wild Cam",
            "154.6 ms",
            'id="ear-lm-toggle"',
            'data-lm-url="./models/shobdo-ear-lm-v1.json"',
            'data-lm-weight="0.10"',
            'data-word-bonus="0.20"',
            'id="ear-lm-badge"',
            "N-Best LM Rescore (259 KB)",
            'id="ear-guard-bar"',
            'id="ear-guard-badge"',
            'id="ear-guard-reason"',
            'id="read-guard-bar"',
            'id="read-guard-badge"',
            'id="read-guard-reason"',
            'id="pipeline-conf"',
            'id="pipeline-guard-bar"',
            'id="pipeline-guard-badge"',
            'id="pipeline-guard-reason"',
            "CalibratedRepairGuard (tau=0.60, rho=0.08)",
        ):
            self.assertIn(tok, idx_html, f"web/index.html missing required v1.0.0 Studio token {tok!r}")

        for tok in ("Ear v1.3", "10.90%", "9.49%", "9.33 ms"):
            self.assertIn(tok, vt_html, f"web/apps/voice-typing.html missing {tok!r}")
        for tok in ("Read v2.1", "2.02%", "7.33%", "Wild Cam", "154.6 ms"):
            self.assertIn(tok, a11y_html, f"web/apps/a11y-reader.html missing {tok!r}")

        # Strict XSS / CSP / DOM hygiene in web/index.html, web/apps/*.html, and web/src/app.js
        for html_path in [WEB_DIR / "index.html", *sorted((WEB_DIR / "apps").glob("*.html"))]:
            htxt = html_path.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)", htxt, re.IGNORECASE), f"Inline <script> forbidden in {html_path.name}")
            self.assertIsNone(re.search(r"\son[a-z]+\s*=", htxt, re.IGNORECASE), f"Inline on* handler forbidden in {html_path.name}")

        self.assertIn('from "./ear_lm.js"', app_js)
        self.assertIn('from "./repair_guard.js"', app_js)
        self.assertNotIn("innerHTML", app_js, "web/src/app.js must contain ZERO innerHTML")
        self.assertNotIn("outerHTML", app_js, "web/src/app.js must contain ZERO outerHTML")
        self.assertNotIn("insertAdjacentHTML", app_js, "web/src/app.js must contain ZERO insertAdjacentHTML")
        self.assertIsNone(re.search(r"\beval\s*\(", app_js), "web/src/app.js must not call eval()")
        self.assertIsNone(re.search(r"\b(?:new\s+)?Function\s*\(", app_js), "web/src/app.js must not call Function()")
        self.assertIsNone(re.search(r"\.on[a-z]+\s*=", app_js), "web/src/app.js must not assign inline .on* handlers")

        # Ear JS LOC cap strictly preserved (<= 500 LOC)
        ear_js_files = sorted((WEB_DIR / "src").glob("*ear*.js"))
        ear_js_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in ear_js_files)
        self.assertLessEqual(ear_js_loc, 500, f"web/src/*ear*.js exceeded 500 LOC cap: {ear_js_loc}")

    def test_studio_ear_nbest_lm_and_repair_guard_live_node_execution(self) -> None:
        node_script = """
import fs from 'node:fs';
import {
  EAR_NBEST_LM_DEFAULTS,
  REPAIR_GUARD_DEFAULTS,
  extractCtcNBestHypotheses,
  estimateEarConfidence,
  loadEarLm,
  rescoreEarNBest,
  runGuardedSenseRepair,
  renderRepairGuardBadge,
} from './web/src/app.js';

class StrictDomNode {
  constructor(tag) {
    this.tagName = tag;
    this.className = '';
    this._text = '';
    this.attrs = {};
  }
  set textContent(v) { this._text = String(v); }
  get textContent() { return this._text; }
  set innerHTML(_) { throw new Error('FORBIDDEN_INNERHTML'); }
  set outerHTML(_) { throw new Error('FORBIDDEN_OUTERHTML'); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
}

// 1. Defaults match EXP-EAR-006 (lw=0.10, wb=0.20) & EXP-CHAIN-001 (tau=0.60, rho=0.08)
if (Math.abs(EAR_NBEST_LM_DEFAULTS.lmWeight - 0.10) > 1e-9 || Math.abs(EAR_NBEST_LM_DEFAULTS.wordBonus - 0.20) > 1e-9) {
  throw new Error('Unexpected EAR_NBEST_LM_DEFAULTS: ' + JSON.stringify(EAR_NBEST_LM_DEFAULTS));
}
if (Math.abs(REPAIR_GUARD_DEFAULTS.confThreshold - 0.60) > 1e-9 || Math.abs(REPAIR_GUARD_DEFAULTS.maxEditRatio - 0.08) > 1e-9) {
  throw new Error('Unexpected REPAIR_GUARD_DEFAULTS: ' + JSON.stringify(REPAIR_GUARD_DEFAULTS));
}

// 2. Load real 259 KB shobdo-ear-lm-v1.json on demand via loadEarLm
const lmJsonText = fs.readFileSync('./web/models/shobdo-ear-lm-v1.json', 'utf8');
let fetchedUrl = null;
const loaded = await loadEarLm('./models/shobdo-ear-lm-v1.json', async (url) => {
  fetchedUrl = url;
  return { ok: true, status: 200, json: async () => JSON.parse(lmJsonText) };
});
if (fetchedUrl !== './models/shobdo-ear-lm-v1.json') throw new Error('Unexpected LM fetch URL: ' + fetchedUrl);
if (loaded.vocabSize !== 5501 || loaded.bigramCount !== 2571) {
  throw new Error(`Unexpected LM stats: vocab=${loaded.vocabSize} bi=${loaded.bigramCount}`);
}

// 3. Two-pass CTC N-best extraction + CompactBigramLM rescue (lw=0.10, wb=0.20)
// Pieces: 0=<blank>, 1=▁এই▁কাজ, 2=▁কড়া▁হইছে (slightly higher acoustic), 3=▁করা▁হয়েছে (rescued by LM)
const pieces = ['<blank>', '\\u2581এই\\u2581কাজ', '\\u2581কড়া\\u2581হইছে', '\\u2581করা\\u2581হয়েছে'];
const V = pieces.length;
const f0 = new Float32Array([-8.0, -0.02, -9.0, -9.0]);
const f1 = new Float32Array([-8.0, -9.0, -0.65, -0.78]);
const frames = [f0, f1];

const nbest = extractCtcNBestHypotheses(frames, V, pieces, 8, 0);
if (nbest.length < 2 || nbest[0].text !== 'এই কাজ কড়া হইছে') {
  throw new Error('Acoustic top-1 mismatch: ' + JSON.stringify(nbest));
}
const offRes = rescoreEarNBest(frames, V, pieces, null, { beamSize: 8, blankId: 0 });
if (offRes.text !== 'এই কাজ কড়া হইছে' || offRes.changed !== false || offRes.lmWeight !== 0) {
  throw new Error('LM-off result unexpected: ' + JSON.stringify(offRes));
}
const onRes = rescoreEarNBest(frames, V, pieces, loaded.lm, { beamSize: 8, blankId: 0 });
if (onRes.text !== 'এই কাজ করা হয়েছে' || onRes.changed !== true) {
  throw new Error('N-Best LM did not rescue expected hypothesis: ' + JSON.stringify(onRes));
}
const earConf = estimateEarConfidence(frames, 0);
if (!(earConf > 0.5 && earConf < 1.0)) {
  throw new Error('Unexpected ear confidence estimate: ' + earConf);
}

// 4. CalibratedRepairGuard live gating: high_confidence_bypass, accepted, abstained + XSS-safe badge
const badgeEl = new StrictDomNode('span');
const reasonEl = new StrictDomNode('span');

let senseCallsBypass = 0;
const rBypass = await runGuardedSenseRepair(
  'আমি আজ সকালে বাড়ি যাব',
  async () => { senseCallsBypass += 1; return 'হ্যালো'; },
  0.72
);
if (senseCallsBypass !== 0 || rBypass.senseCalled !== false || rBypass.summary.status !== 'high_confidence_bypass' || rBypass.decision.reason !== 'high_confidence_bypass') {
  throw new Error('High-confidence bypass failed: ' + JSON.stringify(rBypass));
}
renderRepairGuardBadge(badgeEl, reasonEl, rBypass.decision, 'Pipeline Read->Sense');
if (badgeEl.getAttribute('data-guard-status') !== 'high_confidence_bypass' || !reasonEl.textContent.includes('tau=0.60, rho=0.08')) {
  throw new Error('Bypass badge rendering failed: ' + badgeEl.textContent + ' | ' + reasonEl.textContent);
}

let senseCallsAccept = 0;
const rAccept = await runGuardedSenseRepair(
  'আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে',
  async () => { senseCallsAccept += 1; return 'আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে'; },
  0.55
);
if (senseCallsAccept !== 1 || rAccept.senseCalled !== true || rAccept.summary.status !== 'accepted' || !rAccept.decision.accepted) {
  throw new Error('Accepted repair failed: ' + JSON.stringify(rAccept));
}
renderRepairGuardBadge(badgeEl, reasonEl, rAccept.decision, 'Ear->Sense');
if (badgeEl.getAttribute('data-guard-status') !== 'accepted' || !badgeEl.textContent.includes('accepted')) {
  throw new Error('Accepted badge rendering failed: ' + badgeEl.textContent);
}

const rawAbstain = 'আমি আজ সকালে বাড়ি যাব';
const rAbstain = await runGuardedSenseRepair(
  rawAbstain,
  async () => 'আমি আজ সকালে বাড়ি যাব যাব যাব',
  0.50
);
if (rAbstain.senseCalled !== true || rAbstain.summary.status !== 'abstained' || rAbstain.decision.accepted !== false || rAbstain.decision.text !== rawAbstain) {
  throw new Error('Abstained repair failed: ' + JSON.stringify(rAbstain));
}
const xssProbe = '<img src=x onerror="window.__pwn=1">';
renderRepairGuardBadge(badgeEl, reasonEl, rAbstain.decision, xssProbe);
if (badgeEl.getAttribute('data-guard-status') !== 'abstained' || badgeEl.getAttribute('data-guard-reason') !== 'degenerate_repetition' || !reasonEl.textContent.includes('abstained (degenerate_repetition') || !reasonEl.textContent.includes(xssProbe)) {
  throw new Error('Abstained/XSS badge rendering failed: ' + badgeEl.textContent + ' | ' + reasonEl.textContent);
}

// Also verify rho=0.08 edit_ratio_exceeded abstention
const rOverEdit = await runGuardedSenseRepair(
  'আমি আজ সকালে বারি যাব',
  async () => 'আমি আজ সকালে বাড়ি যাব।',
  0.55
);
if (rOverEdit.summary.status !== 'abstained' || rOverEdit.decision.reason !== 'edit_ratio_exceeded' || rOverEdit.decision.text !== 'আমি আজ সকালে বারি যাব') {
  throw new Error('rho=0.08 edit_ratio_exceeded abstention failed: ' + JSON.stringify(rOverEdit));
}

console.log('STUDIO_EAR_LM_AND_GUARD_OK');
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Studio Ear LM + RepairGuard Node test failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("STUDIO_EAR_LM_AND_GUARD_OK", res.stdout)

    def test_studio_kn3_gzip_load_rescore_and_sense_act_metrics(self) -> None:
        idx_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        sw_js = (WEB_DIR / "sw.js").read_text(encoding="utf-8")
        self.assertIn('id="ear-lm-model"', idx_html)
        self.assertIn("./models/shobdo-ear-kn3-lm.json.gz", idx_html)
        self.assertIn("./src/kn_lm.js", sw_js)

        node_script = """
import fs from 'node:fs';
import {
  EAR_KN3_LM_DEFAULTS,
  formatSenseMetrics,
  loadEarLm,
  rescoreEarNBest,
} from './web/src/app.js';

if (
  Math.abs(EAR_KN3_LM_DEFAULTS.lmWeight - 0.20) > 1e-9 ||
  Math.abs(EAR_KN3_LM_DEFAULTS.wordBonus - 0.15) > 1e-9 ||
  Math.abs(EAR_KN3_LM_DEFAULTS.charBackoffWeight - 0.0) > 1e-9
) {
  throw new Error('Unexpected EAR_KN3_LM_DEFAULTS: ' + JSON.stringify(EAR_KN3_LM_DEFAULTS));
}

const gzBuf = fs.readFileSync('./web/models/shobdo-ear-kn3-lm.json.gz');
const loadedKn3 = await loadEarLm('./models/shobdo-ear-kn3-lm.json.gz', async () => ({
  ok: true,
  status: 200,
  arrayBuffer: async () => gzBuf.buffer.slice(gzBuf.byteOffset, gzBuf.byteOffset + gzBuf.byteLength),
}));
if (loadedKn3.kind !== 'kn3' || loadedKn3.vocabSize !== 30001 || loadedKn3.bigramCount !== 45000 || loadedKn3.trigramCount !== 35000) {
  throw new Error('Unexpected KN3 loaded stats: ' + JSON.stringify({
    kind: loadedKn3.kind, vocab: loadedKn3.vocabSize, bi: loadedKn3.bigramCount, tri: loadedKn3.trigramCount,
  }));
}

const pieces = ['<blank>', '\\u2581এই\\u2581কাজ', '\\u2581কড়া\\u2581হইছে', '\\u2581করা\\u2581হয়েছে'];
const frames = [
  new Float32Array([-8.0, -0.02, -9.0, -9.0]),
  new Float32Array([-8.0, -9.0, -0.65, -0.78]),
];
const resKn3 = rescoreEarNBest(frames, pieces.length, pieces, loadedKn3.lm, { beamSize: 8, blankId: 0 });
if (resKn3.lmKind !== 'kn3' || resKn3.text !== 'এই কাজ করা হয়েছে' || resKn3.changed !== true) {
  throw new Error('KN3 N-Best rescue failed: ' + JSON.stringify(resKn3));
}
if (typeof resKn3.ranked[0].oov_count !== 'number') {
  throw new Error('Expected oov_count from rescoreCtcNbestWithKnLm');
}

const mEarly = formatSenseMetrics({
  tokens: 12, totalMs: 42, encodeMs: 14, decodeMs: 28, tokensPerSec: 428.5,
  encLoops: 4, recommendedExitLoop: 2, estimatedFlopsSavedPct: 50,
}, 1);
if (!mEarly.includes('4L enc (ACT exit L2, -50% FLOPs)') || !mEarly.includes('enc 14 ms / dec 28 ms')) {
  throw new Error('Unexpected early-exit Sense metrics string: ' + mEarly);
}
const mFull = formatSenseMetrics({
  tokens: 10, totalMs: 50, encodeMs: 20, decodeMs: 30, tokensPerSec: 333.3,
  encLoops: 4, recommendedExitLoop: 4, estimatedFlopsSavedPct: 0,
}, 4);
if (!mFull.includes('Beam-4') || !mFull.includes('4L enc (ACT full L4, 0% skip)')) {
  throw new Error('Unexpected full-depth Sense metrics string: ' + mFull);
}
console.log('STUDIO_KN3_AND_SENSE_ACT_OK');
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Studio KN3/ACT Node test failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("STUDIO_KN3_AND_SENSE_ACT_OK", res.stdout)

    def test_node_check_all_web_js_and_sw(self) -> None:
        js_files = sorted(list((WEB_DIR / "src").rglob("*.js")) + [WEB_DIR / "sw.js"])
        self.assertGreater(len(js_files), 15)
        for jf in js_files:
            res = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
            self.assertEqual(
                res.returncode,
                0,
                f"node --check syntax failure in {jf.relative_to(REPO_ROOT)}:\n{res.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
