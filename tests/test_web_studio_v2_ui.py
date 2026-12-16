"""UI contract, asset integrity, AutoResearch JSON parity, XSS-safe DOM rendering, and JS syntax tests."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.autoresearch_ledger import DEFAULT_JSON, DEFAULT_TSV, best_by_track, load_results, render_json, row_to_dict  # noqa: E402
from tests._helpers import WEB_DIR, run_node_check, run_node_json  # noqa: E402

VOICE_V2_SAMPLES = (
    ("voice_v2_in_female.wav", "bn-IN Female"),
    ("voice_v2_in_male.wav", "bn-IN Male"),
    ("voice_v2_bd_female.wav", "bn-BD Female"),
    ("voice_v2_bd_male.wav", "bn-BD Male"),
)


def _extract_local_refs(text: str) -> list[str]:
    refs: set[str] = {m.group(1) for m in re.finditer(r'(?:href|src)\s*=\s*["\'](\./[^"\']+)["\']', text)}
    refs.update(
        m.group(1)
        for m in re.finditer(
            r'["\'](\./(?:(?:assets|src|models|apps)/[^"\']+|styles\.css|favicon\.svg|manifest\.webmanifest|index\.html|inside\.html|benchmarks\.html|docs\.html))["\']',
            text,
        )
    )
    return sorted(refs)


class TestWebStudioV2UI(unittest.TestCase):
    def test_all_local_relative_assets_in_html_and_sw_exist_on_disk(self) -> None:
        total_checked = 0
        for page in (WEB_DIR / "index.html", WEB_DIR / "benchmarks.html", WEB_DIR / "inside.html", WEB_DIR / "docs.html", WEB_DIR / "sw.js"):
            self.assertTrue(page.is_file(), f"Missing web file: {page}")
            refs = _extract_local_refs(page.read_text(encoding="utf-8"))
            self.assertGreater(len(refs), 0, f"Expected local relative asset references in {page.name}")
            for raw_ref in refs:
                clean = raw_ref.split("#", 1)[0].split("?", 1)[0]
                if clean in ("./", ".") or "${" in clean:
                    continue
                resolved = (WEB_DIR / clean[2:]).resolve()
                self.assertTrue(resolved.is_file(), f"Broken local asset link {raw_ref!r} in {page.relative_to(REPO_ROOT)} -> {resolved}")
                total_checked += 1

        self.assertTrue((WEB_DIR / "models" / "manifest.v2.json").is_file())
        sample_wavs = sorted(set(re.findall(r'["\']([A-Za-z0-9_.-]+\.wav)["\']', (WEB_DIR / "src" / "app.js").read_text(encoding="utf-8"))))
        self.assertGreaterEqual(len(sample_wavs), 14, "Expected all 4 Voice v2.0 + 10 v0.3 WAV samples in app.js")
        for wav in sample_wavs:
            self.assertTrue((WEB_DIR / "assets" / "samples" / wav).is_file(), f"Missing sample WAV in app.js: {wav}")
        self.assertGreater(total_checked, 40)

    def test_voice_v2_four_speaker_samples_wired_in_studio_and_sw(self) -> None:
        idx_html, app_js, sw_js = ((WEB_DIR / p).read_text(encoding="utf-8") for p in ("index.html", "src/app.js", "sw.js"))
        self.assertIn('data-sample-filter="v2"', idx_html)
        for wav, label in VOICE_V2_SAMPLES:
            hdr = (WEB_DIR / "assets" / "samples" / wav).read_bytes()[:12]
            self.assertEqual((hdr[:4], hdr[8:12]), (b"RIFF", b"WAVE"), f"Invalid WAV {wav}")
            rel = f"./assets/samples/{wav}"
            for tok, hay in ((rel, idx_html), (label, idx_html), (wav, app_js), (label, app_js), (rel, sw_js)):
                self.assertIn(tok, hay)
        self.assertIn("./assets/autoresearch_ledger.json", sw_js)
        m = re.search(r'const\s+SHELL_CACHE\s*=\s*"([^"]+)"', sw_js)
        self.assertIsNotNone(m)
        self.assertTrue(m.group(1).startswith("shobdo-shell-") and m.group(1) != "shobdo-shell-v2")

    def test_autoresearch_ledger_json_matches_results_tsv_row_for_row(self) -> None:
        rows = load_results(DEFAULT_TSV)
        self.assertTrue(DEFAULT_JSON.is_file(), f"Missing generated ledger JSON: {DEFAULT_JSON}")
        raw_json = DEFAULT_JSON.read_text(encoding="utf-8")
        self.assertEqual(raw_json, render_json(rows), "web/assets/autoresearch_ledger.json drifted from results.tsv")
        payload = json.loads(raw_json)
        self.assertEqual((payload["source"], payload["total_experiments"], len(payload["experiments"]), sum(payload["status_counts"].values())),
                         ("autoresearch/results.tsv", len(rows), len(rows), len(rows)))
        for idx, (tsv_row, json_row) in enumerate(zip(rows, payload["experiments"])):
            self.assertEqual(json_row, row_to_dict(tsv_row), f"Row {idx} ({tsv_row.exp_id}) mismatch")
        for track, best_row in best_by_track(rows).items():
            self.assertEqual(payload["tracks"][track]["best"], row_to_dict(best_row))

    def test_benchmarks_autoresearch_ui_wiring_and_xss_safe_renderer(self) -> None:
        b_html = (WEB_DIR / "benchmarks.html").read_text(encoding="utf-8")
        b_js = (WEB_DIR / "src" / "benchmarks.js").read_text(encoding="utf-8")
        for tok in ('id="autoresearch-ledger"', 'id="autoresearch-track-filters"', 'id="autoresearch-summary"',
                    'id="autoresearch-root"', 'data-ar-track="all"', 'data-ar-track="voice"',
                    'data-ar-track="sense"', 'data-ar-track="ear"', 'data-ar-track="read"', "./assets/autoresearch_ledger.json"):
            self.assertIn(tok, b_html, f"web/benchmarks.html missing {tok}")
        self.assertIn("./assets/autoresearch_ledger.json", b_js)
        self.assertIn("export function renderAutoResearchLedger", b_js)
        ar_section = b_js.split("export function renderAutoResearchLedger", 1)[1]
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML"):
            self.assertNotIn(bad, ar_section)

        out = run_node_json(r"""
import fs from 'node:fs';
import { renderAutoResearchLedger } from './web/src/benchmarks.js';
const ledger = JSON.parse(fs.readFileSync('./web/assets/autoresearch_ledger.json', 'utf8'));
const root = document.createElement('div'), summary = document.createElement('div');
renderAutoResearchLedger(root, summary, ledger, 'all');
const allTxt = root.textContent;
for (const exp of ledger.experiments) {
  if (!allTxt.includes(exp.exp_id) || !allTxt.includes(exp.status) || !allTxt.includes(exp.commit)) throw new Error('Missing ' + exp.exp_id);
}
for (const track of ['voice', 'sense', 'ear', 'read']) {
  renderAutoResearchLedger(root, summary, ledger, track);
  const tbody = root.children[0].children[0].children[1];
  const expectedN = ledger.experiments.filter((e) => e.track === track).length;
  if (tbody.children.length !== expectedN) throw new Error(`Track ${track}: ${tbody.children.length} != ${expectedN}`);
}
const xssPayload = '<img src=x onerror="window.__pwn=1">';
renderAutoResearchLedger(root, summary, { ...ledger, experiments: [{ ...ledger.experiments[0], description: xssPayload }] }, 'all');
if (!root.textContent.includes(xssPayload)) throw new Error('XSS literal missing');
console.log(JSON.stringify({ ok: true }));
""", strict_dom=True)
        self.assertTrue(out["ok"])

    def test_studio_pro_v100_copy_hygiene_and_zero_stale_v12_v20_labels(self) -> None:
        idx_html, app_js, vt_html, a11y_html = (
            (WEB_DIR / p).read_text(encoding="utf-8") for p in ("index.html", "src/app.js", "apps/voice-typing.html", "apps/a11y-reader.html")
        )
        stale = ("Ear v1.2", "16.59%", "12.44%", "8.44 ms", "Read v2.0", "2.14%")
        for path in [WEB_DIR / "index.html", WEB_DIR / "src" / "app.js", *sorted((WEB_DIR / "apps").glob("*.html"))]:
            txt = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"Em-dash in {path.relative_to(REPO_ROOT)}")
            for s in stale:
                self.assertNotIn(s, txt, f"Stale {s!r} in {path.relative_to(REPO_ROOT)}")

        for tok in ("Ear v1.3", "10.90%", "9.49%", "9.33 ms", "Read v2.1", "2.02%", "7.33%", "Wild Cam", "154.6 ms",
                    'id="ear-lm-toggle"', 'data-lm-url="./models/shobdo-ear-lm-v1.json"', 'data-lm-weight="0.10"',
                    'data-word-bonus="0.20"', 'id="ear-lm-badge"', "N-Best LM Rescore (259 KB)",
                    'id="ear-guard-bar"', 'id="ear-guard-badge"', 'id="ear-guard-reason"',
                    'id="read-guard-bar"', 'id="read-guard-badge"', 'id="read-guard-reason"',
                    'id="pipeline-conf"', 'id="pipeline-guard-bar"', 'id="pipeline-guard-badge"',
                    'id="pipeline-guard-reason"', "CalibratedRepairGuard (tau=0.60, rho=0.08)"):
            self.assertIn(tok, idx_html, f"web/index.html missing {tok!r}")
        for tok in ("Ear v1.3", "10.90%", "9.49%", "9.33 ms"):
            self.assertIn(tok, vt_html)
        for tok in ("Read v2.1", "2.02%", "7.33%", "Wild Cam", "154.6 ms"):
            self.assertIn(tok, a11y_html)

        for html_path in [WEB_DIR / "index.html", *sorted((WEB_DIR / "apps").glob("*.html"))]:
            htxt = html_path.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)", htxt, re.IGNORECASE))
            self.assertIsNone(re.search(r"\son[a-z]+\s*=", htxt, re.IGNORECASE))

        for tok in ('from "./ear_lm.js"', 'from "./repair_guard.js"'):
            self.assertIn(tok, app_js)
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML"):
            self.assertNotIn(bad, app_js)
        for pat in (r"\beval\s*\(", r"\b(?:new\s+)?Function\s*\(", r"\.on[a-z]+\s*="):
            self.assertIsNone(re.search(pat, app_js))
        ear_js_files = [p for p in sorted((WEB_DIR / "src").glob("*ear*.js")) if p.name != "onnx_clear.js"]
        ear_js_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in ear_js_files)
        self.assertLessEqual(ear_js_loc, 500, f"web/src Ear JS files exceeded 500 LOC cap: {ear_js_loc}")

    def test_studio_ear_nbest_lm_and_repair_guard_live_node_execution(self) -> None:
        out = run_node_json(r"""
import fs from 'node:fs';
import {
  EAR_NBEST_LM_DEFAULTS, REPAIR_GUARD_DEFAULTS, extractCtcNBestHypotheses,
  estimateEarConfidence, loadEarLm, rescoreEarNBest, runGuardedSenseRepair, renderRepairGuardBadge,
} from './web/src/app.js';

if (Math.abs(EAR_NBEST_LM_DEFAULTS.lmWeight - 0.10) > 1e-9 || Math.abs(EAR_NBEST_LM_DEFAULTS.wordBonus - 0.20) > 1e-9) {
  throw new Error('Unexpected EAR_NBEST_LM_DEFAULTS');
}
if (Math.abs(REPAIR_GUARD_DEFAULTS.confThreshold - 0.60) > 1e-9 || Math.abs(REPAIR_GUARD_DEFAULTS.maxEditRatio - 0.08) > 1e-9) {
  throw new Error('Unexpected REPAIR_GUARD_DEFAULTS');
}
const lmJsonText = fs.readFileSync('./web/models/shobdo-ear-lm-v1.json', 'utf8');
let fetchedUrl = null;
const loaded = await loadEarLm('./models/shobdo-ear-lm-v1.json', async (url) => {
  fetchedUrl = url;
  return { ok: true, status: 200, json: async () => JSON.parse(lmJsonText) };
});
if (fetchedUrl !== './models/shobdo-ear-lm-v1.json' || loaded.vocabSize !== 5501 || loaded.bigramCount !== 2571) {
  throw new Error('Unexpected LM load/stats');
}
const pieces = ['<blank>', '\u2581এই\u2581কাজ', '\u2581কড়া\u2581হইছে', '\u2581করা\u2581হয়েছে'];
const frames = [new Float32Array([-8.0, -0.02, -9.0, -9.0]), new Float32Array([-8.0, -9.0, -0.65, -0.78])];
const nbest = extractCtcNBestHypotheses(frames, pieces.length, pieces, 8, 0);
if (nbest.length < 2 || nbest[0].text !== 'এই কাজ কড়া হইছে') throw new Error('Acoustic top-1 mismatch');
const offRes = rescoreEarNBest(frames, pieces.length, pieces, null, { beamSize: 8, blankId: 0 });
if (offRes.text !== 'এই কাজ কড়া হইছে' || offRes.changed !== false || offRes.lmWeight !== 0) throw new Error('LM-off mismatch');
const onRes = rescoreEarNBest(frames, pieces.length, pieces, loaded.lm, { beamSize: 8, blankId: 0 });
if (onRes.text !== 'এই কাজ করা হয়েছে' || onRes.changed !== true) throw new Error('N-Best LM rescue failed');
const earConf = estimateEarConfidence(frames, 0);
if (!(earConf > 0.5 && earConf < 1.0)) throw new Error('Unexpected ear confidence');

const badgeEl = document.createElement('span'), reasonEl = document.createElement('span');
let senseCallsBypass = 0;
const rBypass = await runGuardedSenseRepair('আমি আজ সকালে বাড়ি যাব', async () => { senseCallsBypass += 1; return 'হ্যালো'; }, 0.72);
if (senseCallsBypass !== 0 || rBypass.senseCalled !== false || rBypass.summary.status !== 'high_confidence_bypass' || rBypass.decision.reason !== 'high_confidence_bypass') throw new Error('Bypass failed');
renderRepairGuardBadge(badgeEl, reasonEl, rBypass.decision, 'Pipeline Read->Sense');
if (badgeEl.getAttribute('data-guard-status') !== 'high_confidence_bypass' || !reasonEl.textContent.includes('tau=0.60, rho=0.08')) throw new Error('Bypass badge failed');

let senseCallsAccept = 0;
const rAccept = await runGuardedSenseRepair('আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে', async () => { senseCallsAccept += 1; return 'আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে'; }, 0.55);
if (senseCallsAccept !== 1 || rAccept.senseCalled !== true || rAccept.summary.status !== 'accepted' || !rAccept.decision.accepted) throw new Error('Accept failed');
renderRepairGuardBadge(badgeEl, reasonEl, rAccept.decision, 'Ear->Sense');
if (badgeEl.getAttribute('data-guard-status') !== 'accepted' || !badgeEl.textContent.includes('accepted')) throw new Error('Accept badge failed');

const rawAbstain = 'আমি আজ সকালে বাড়ি যাব';
const rAbstain = await runGuardedSenseRepair(rawAbstain, async () => 'আমি আজ সকালে বাড়ি যাব যাব যাব', 0.50);
if (rAbstain.senseCalled !== true || rAbstain.summary.status !== 'abstained' || rAbstain.decision.accepted !== false || rAbstain.decision.text !== rawAbstain) throw new Error('Abstain failed');
const xssProbe = '<img src=x onerror="window.__pwn=1">';
renderRepairGuardBadge(badgeEl, reasonEl, rAbstain.decision, xssProbe);
if (badgeEl.getAttribute('data-guard-status') !== 'abstained' || badgeEl.getAttribute('data-guard-reason') !== 'degenerate_repetition' || !reasonEl.textContent.includes('abstained (degenerate_repetition') || !reasonEl.textContent.includes(xssProbe)) throw new Error('Abstain badge/XSS failed');

const rOver = await runGuardedSenseRepair('আমি আজ সকালে বারি যাব', async () => 'আমি আজ সকালে বাড়ি যাব।', 0.55);
if (rOver.summary.status !== 'abstained' || rOver.decision.reason !== 'edit_ratio_exceeded' || rOver.decision.text !== 'আমি আজ সকালে বারি যাব') throw new Error('rho=0.08 abstention failed');
console.log(JSON.stringify({ ok: true }));
""", strict_dom=True)
        self.assertTrue(out["ok"])

    def test_studio_kn3_gzip_load_rescore_and_sense_act_metrics(self) -> None:
        self.assertIn('id="ear-lm-model"', (WEB_DIR / "index.html").read_text(encoding="utf-8"))
        self.assertIn("./models/shobdo-ear-kn3-lm.json.gz", (WEB_DIR / "index.html").read_text(encoding="utf-8"))
        self.assertIn("./src/kn_lm.js", (WEB_DIR / "sw.js").read_text(encoding="utf-8"))

        out = run_node_json(r"""
import fs from 'node:fs';
import { EAR_KN3_LM_DEFAULTS, formatSenseMetrics, loadEarLm, rescoreEarNBest } from './web/src/app.js';
if (Math.abs(EAR_KN3_LM_DEFAULTS.lmWeight - 0.20) > 1e-9 || Math.abs(EAR_KN3_LM_DEFAULTS.wordBonus - 0.15) > 1e-9 || Math.abs(EAR_KN3_LM_DEFAULTS.charBackoffWeight - 0.0) > 1e-9) {
  throw new Error('Unexpected EAR_KN3_LM_DEFAULTS');
}
const gzBuf = fs.readFileSync('./web/models/shobdo-ear-kn3-lm.json.gz');
const loadedKn3 = await loadEarLm('./models/shobdo-ear-kn3-lm.json.gz', async () => ({
  ok: true, status: 200, arrayBuffer: async () => gzBuf.buffer.slice(gzBuf.byteOffset, gzBuf.byteOffset + gzBuf.byteLength),
}));
if (loadedKn3.kind !== 'kn3' || loadedKn3.vocabSize < 50000 || loadedKn3.bigramCount < 80000 || loadedKn3.trigramCount < 45000) throw new Error('Unexpected KN3 stats');
const pieces = ['<blank>', '\u2581এই\u2581কাজ', '\u2581কড়া\u2581হইছে', '\u2581করা\u2581হয়েছে'];
const frames = [new Float32Array([-8.0, -0.02, -9.0, -9.0]), new Float32Array([-8.0, -9.0, -0.65, -0.78])];
const resKn3 = rescoreEarNBest(frames, pieces.length, pieces, loadedKn3.lm, { beamSize: 8, blankId: 0 });
if (resKn3.lmKind !== 'kn3' || resKn3.text !== 'এই কাজ করা হয়েছে' || resKn3.changed !== true || typeof resKn3.ranked[0].oov_count !== 'number') {
  throw new Error('KN3 N-Best rescue failed');
}
const mEarly = formatSenseMetrics({ tokens: 12, totalMs: 42, encodeMs: 14, decodeMs: 28, tokensPerSec: 428.5, encLoops: 4, recommendedExitLoop: 2, estimatedFlopsSavedPct: 50 }, 1);
if (!mEarly.includes('4L enc (ACT exit L2, -50% FLOPs)') || !mEarly.includes('enc 14 ms / dec 28 ms')) throw new Error('Early ACT metrics mismatch');
const mFull = formatSenseMetrics({ tokens: 10, totalMs: 50, encodeMs: 20, decodeMs: 30, tokensPerSec: 333.3, encLoops: 4, recommendedExitLoop: 4, estimatedFlopsSavedPct: 0 }, 4);
if (!mFull.includes('Beam-4') || !mFull.includes('4L enc (ACT full L4, 0% skip)')) throw new Error('Full ACT metrics mismatch');
console.log(JSON.stringify({ ok: true }));
""")
        self.assertTrue(out["ok"])

    def test_node_check_all_web_js_and_sw(self) -> None:
        js_files = sorted(list((WEB_DIR / "src").rglob("*.js")) + [WEB_DIR / "sw.js"])
        self.assertGreater(len(js_files), 15)
        for jf in js_files:
            res = run_node_check(jf)
            self.assertEqual(res.returncode, 0, f"node --check syntax failure in {jf.relative_to(REPO_ROOT)}:\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()
