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
