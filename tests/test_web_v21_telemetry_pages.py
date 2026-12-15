"""Zero-drift, XSS-safe rendering, SVG validity, and live-telemetry tests for Studio Pro v2.1 web pages."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.reporting.renderers.web_assets import sync_web_metrics_v2  # noqa: E402
WEB_DIR = REPO_ROOT / "web"
METRICS_PATH = WEB_DIR / "assets" / "metrics.json"
INSIDE_V2_PATH = WEB_DIR / "assets" / "inside_data.v2.json"
ANATOMY_WEB_PATH = WEB_DIR / "assets" / "bangla_error_anatomy_v1.json"
TELEMETRY_DIR = REPO_ROOT / "results" / "telemetry"

_BAD_SVG_TOK = re.compile(r"\b(?:NaN|undefined|Infinity)\b", re.IGNORECASE)


def _assert_all_finite(tc: unittest.TestCase, obj: object, path: str = "$") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        tc.assertTrue(math.isfinite(float(obj)), f"Non-finite number at {path}: {obj!r}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite(tc, item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(tc, v, f"{path}.{k}")


class TestWebV21TelemetryPages(unittest.TestCase):
    def test_metrics_and_inside_v2_json_contain_exact_finite_v21_summaries_and_stay_lightweight(self) -> None:
        self.assertTrue(METRICS_PATH.is_file(), f"Missing {METRICS_PATH}")
        self.assertTrue(INSIDE_V2_PATH.is_file(), f"Missing {INSIDE_V2_PATH}")

        # Inside v2 JSON stays strictly under 250 KB; metrics.json preserves all legacy keys while new summaries stay tiny (<25 KB).
        inside_bytes = INSIDE_V2_PATH.stat().st_size
        metrics_bytes = METRICS_PATH.stat().st_size
        self.assertLess(inside_bytes, 250_000, f"inside_data.v2.json exceeded 250 KB budget: {inside_bytes:,} B")
        self.assertLess(metrics_bytes, 450_000, f"metrics.json bloated unexpectedly: {metrics_bytes:,} B")

        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        inside_v2 = json.loads(INSIDE_V2_PATH.read_text(encoding="utf-8"))

        # Preserve 100% of existing core top-level keys
        for req_key in ("voice", "sense", "rambler_eval", "voice_v2", "sense_v2", "ear_v1", "read_v1", "edge_quant", "wave_c"):
            self.assertIn(req_key, metrics, f"metrics.json missing preserved key {req_key!r}")
        for req_key in ("schema_version", "voice", "voice_v2", "sense_v2", "ear_v1", "read_v1", "sense_v2_interp", "ear_v1_interp"):
            self.assertIn(req_key, inside_v2, f"inside_data.v2.json missing preserved key {req_key!r}")

        # Verify all 5 new compact summary blocks in metrics.json
        new_metrics_keys = (
            "chain_calibration_summary",
            "redteam_summary",
            "statistical_audit_summary",
            "ear_lm_ablation_summary",
            "bench_v2_summary",
        )
        added_bytes = 0
        for k in new_metrics_keys:
            self.assertIn(k, metrics, f"metrics.json missing new v2.1 summary block {k!r}")
            _assert_all_finite(self, metrics[k], f"metrics.{k}")
            added_bytes += len(json.dumps(metrics[k], ensure_ascii=False, indent=2).encode("utf-8"))
        self.assertLess(added_bytes, 25_000, f"Added v2.1 summaries in metrics.json too large: {added_bytes:,} B")

        # Verify Read v2.2 Wild Camera Printed live score (3.96% vs 21.69% Tesseract)
        r1 = metrics["read_v1"]
        self.assertEqual(r1.get("revision"), "v2.3")
        self.assertAlmostEqual(float(r1["benchmarks_int8"]["wild_camera_printed"]["cer_pct"]), 3.23, places=2)
        self.assertAlmostEqual(float(r1["tesseract_ben_baseline"]["wild_camera_printed"]["cer_pct"]), 17.65, places=2)

        # Verify chain_calibration_summary
        cal = metrics["chain_calibration_summary"]
        self.assertAlmostEqual(float(cal["optimal_tau"]), 0.60, places=2)
        self.assertAlmostEqual(float(cal["optimal_rho"]), 0.08, places=2)
        self.assertEqual(len(cal["splits"]), 4)
        for sp in cal["splits"]:
            self.assertAlmostEqual(float(sp["p_value"]), 0.001, places=3)
            self.assertLess(float(sp["recovery_delta_cer_pp"]), 0.0)
        self.assertAlmostEqual(float(cal["max_speedup_vs_unconditional_x"]), 4.83, places=2)

        # Verify redteam_summary (119/119, 10/10 categories, 0 advisories, no raw cases arrays)
        rt = metrics["redteam_summary"]
        self.assertTrue(rt["all_passed"])
        self.assertEqual(rt["cases_passed"], 119)
        self.assertEqual(rt["cases_total"], 119)
        self.assertEqual(rt["categories_passed"], 10)
        self.assertEqual(rt["categories_total"], 10)
        self.assertEqual(rt["advisories_count"], 0)
        self.assertEqual(len(rt["categories"]), 10)
        for cat in rt["categories"]:
            self.assertNotIn("cases", cat, "redteam_summary must stay compact and omit raw per-case arrays")
            self.assertEqual(cat["passed_cases"], cat["total_cases"])

        # Verify statistical_audit_summary (exact 2^10 p=0.8203, 6/6 Pareto, 8/9 baselines, 87.29 MB)
        st = metrics["statistical_audit_summary"]
        self.assertEqual(st["permutation_mode"], "exact_2^10")
        self.assertAlmostEqual(float(st["quant_permutation_p_value"]), 0.8203, places=4)
        self.assertAlmostEqual(float(st["quant_mean_drift_pp"]), -0.053, places=3)
        self.assertAlmostEqual(float(st["quant_max_abs_drift_pp"]), 0.94, places=2)
        self.assertEqual(st["pareto_shobdo_on_frontier"], 6)
        self.assertEqual(st["pareto_shobdo_total"], 6)
        self.assertEqual(st["pareto_baselines_dominated"], 8)
        self.assertEqual(st["pareto_baselines_total"], 9)
        self.assertAlmostEqual(float(st["four_modality_default_lite_mb"]), 87.29, places=2)

        # Verify ear_lm_ablation_summary (259.27 KB, 0 leakage, 3 splits + finding)
        lm = metrics["ear_lm_ablation_summary"]
        self.assertAlmostEqual(float(lm["lm_artifact"]["kb"]), 259.27, places=2)
        self.assertEqual(lm["lm_artifact"]["leakage_violations"], 0)
        self.assertEqual(len(lm["splits"]), 3)
        self.assertIn("shallow fusion", lm["step_shallow_fusion_finding"].lower())

        # Verify bench_v2_summary (10/10 axes)
        b2 = metrics["bench_v2_summary"]
        self.assertEqual(b2["axes_total"], 10)
        self.assertEqual(b2["axes_passed"], 10)
        self.assertEqual(len(b2["axes"]), 10)

        # Verify inside_data.v2.json deep_interp_v1 block
        self.assertIn("deep_interp_v1", inside_v2)
        di = inside_v2["deep_interp_v1"]
        _assert_all_finite(self, di, "inside_v2.deep_interp_v1")
        di_bytes = len(json.dumps(di, ensure_ascii=False, indent=2).encode("utf-8"))
        self.assertLess(di_bytes, 15_000, f"deep_interp_v1 block unexpectedly large: {di_bytes:,} B")
        self.assertEqual(len(di["models"]), 7)
        self.assertAlmostEqual(float(di["voice_dsp_peak_db"]), 137.1, places=1)
        self.assertAlmostEqual(float(di["int8_theoretical_ceiling_db"]), 48.16, places=2)
        sca = di["sense_cross_attention"]
        self.assertEqual(len(sca["key_participation_ratios"]), 8)
        self.assertEqual(len(sca["value_participation_ratios"]), 8)
        self.assertAlmostEqual(float(sca["key_participation_ratios"][0]), 25.32, places=2)
        self.assertAlmostEqual(float(sca["key_participation_ratios"][-1]), 11.12, places=2)
        self.assertAlmostEqual(float(sca["value_participation_ratios"][0]), 12.44, places=2)
        self.assertAlmostEqual(float(sca["value_participation_ratios"][-1]), 38.55, places=2)
        ts = di["thread_scaling"]
        self.assertEqual(ts["optimal_1t_count"], 2)
        self.assertEqual(ts["total_engines"], 5)
        self.assertEqual(len(ts["engines"]), 5)

    def test_html_and_js_hygiene_containers_and_node_syntax(self) -> None:
        files = (
            WEB_DIR / "benchmarks.html",
            WEB_DIR / "inside.html",
            WEB_DIR / "src" / "benchmarks.js",
            WEB_DIR / "src" / "inside.js",
            WEB_DIR / "src" / "inside_viz.js",
        )
        for path in files:
            self.assertTrue(path.is_file(), f"Missing file: {path}")
            txt = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"Found forbidden em-dash in {path.relative_to(REPO_ROOT)}")

        b_html = (WEB_DIR / "benchmarks.html").read_text(encoding="utf-8")
        self.assertNotIn("Read v2.0", b_html, "benchmarks.html meta descriptions must be updated from Read v2.0 to Read v2.1")
        self.assertIn("Read v2.1", b_html)
        for cid in (
            'id="bench-v2-rigor"',
            'id="bench-v2-filters"',
            'id="bench-v2-summary-cards"',
            'id="bench-v2-root"',
            'id="calibration-lm"',
            'id="calibration-root"',
            'id="ear-lm-root"',
            'id="redteam-scorecard"',
            'id="redteam-modality-filters"',
            'id="redteam-collapse-badges"',
            'id="redteam-summary-cards"',
            'id="redteam-root"',
            'id="figure-explorer"',
            'id="figure-category-filters"',
            'id="figure-explorer-grid"',
            'id="figure-explorer-count"',
            'id="figure-modal"',
            'id="figure-modal-zoom-btn"',
            'id="figure-modal-img"',
            'id="figure-modal-close-btn"',
            'id="voice-audition"',
            'id="voice-audition-filters"',
            'id="voice-audition-speed"',
            'id="voice-audition-grid"',
            'data-rt-modality="all"',
            'data-rt-modality="voice"',
            'data-rt-modality="sense"',
            'data-rt-modality="ear"',
            'data-rt-modality="read"',
            'data-rt-modality="cross-modal"',
            'data-fig-cat="all"',
            'data-fig-cat="pareto"',
            'data-fig-cat="autoresearch"',
            'data-fig-cat="redteam"',
            'data-fig-cat="calibration"',
            'data-fig-cat="cka"',
            'data-fig-cat="xray"',
            'data-fig-cat="gallery"',
        ):
            self.assertIn(cid, b_html, f"web/benchmarks.html missing container/control {cid}")

        # Strict CSP & zero inline script/event handler hygiene in benchmarks.html
        csp_m = re.search(r'http-equiv="Content-Security-Policy"\s+content="([^"]+)"', b_html)
        self.assertIsNotNone(csp_m, "web/benchmarks.html missing Content-Security-Policy")
        csp_val = csp_m.group(1)
        script_src_m = re.search(r"script-src\s+([^;]+)", csp_val)
        self.assertIsNotNone(script_src_m, "CSP missing script-src directive")
        self.assertNotIn("unsafe-inline", script_src_m.group(1), "CSP script-src must not allow unsafe-inline")
        self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)", b_html, re.IGNORECASE), "Inline <script> forbidden in benchmarks.html")
        self.assertIsNone(re.search(r"\son[a-z]+\s*=", b_html, re.IGNORECASE), "Inline on* event handler forbidden in benchmarks.html")

        b_js = (WEB_DIR / "src" / "benchmarks.js").read_text(encoding="utf-8")
        self.assertIn("wild_camera_printed", b_js)
        self.assertIn("Wild Camera Printed", b_js)
        self.assertNotIn("innerHTML", b_js, "web/src/benchmarks.js must contain ZERO innerHTML")
        self.assertNotIn("outerHTML", b_js, "web/src/benchmarks.js must contain ZERO outerHTML")
        self.assertNotIn("insertAdjacentHTML", b_js, "web/src/benchmarks.js must contain ZERO insertAdjacentHTML")
        self.assertIsNone(re.search(r"\beval\s*\(", b_js), "web/src/benchmarks.js must not call eval()")
        self.assertIsNone(re.search(r"\b(?:new\s+)?Function\s*\(", b_js), "web/src/benchmarks.js must not call Function()")

        i_html = (WEB_DIR / "inside.html").read_text(encoding="utf-8")
        self.assertIn("Read v2.1", i_html)
        for cid in (
            'id="inside-deep-interp"',
            'id="inside-deep-kpis"',
            'id="inside-deep-dr-svg"',
            'id="inside-deep-kv-svg"',
            'id="inside-deep-threads-table"',
            'id="inside-deep-models-table"',
            'id="inside-linguistic-anatomy"',
            'id="inside-ling-summary"',
            'id="inside-ling-split-filter"',
            'id="inside-ling-bars"',
            'id="inside-ling-confusions"',
            'data-ling-split="all"',
            'data-ling-split="ear_subakko_bd"',
            'data-ling-split="ear_indictts_in"',
            'data-ling-split="ear_fleurs_bn"',
            'data-ling-split="read"',
            'data-ling-split="sense"',
        ):
            self.assertIn(cid, i_html, f"web/inside.html missing container/control {cid}")

        # Strict CSP & zero inline script/event handler hygiene in inside.html and inside.js
        i_csp_m = re.search(r'http-equiv="Content-Security-Policy"\s+content="([^"]+)"', i_html)
        self.assertIsNotNone(i_csp_m, "web/inside.html missing Content-Security-Policy")
        i_script_src_m = re.search(r"script-src\s+([^;]+)", i_csp_m.group(1))
        self.assertIsNotNone(i_script_src_m, "inside.html CSP missing script-src directive")
        self.assertNotIn("unsafe-inline", i_script_src_m.group(1), "inside.html CSP script-src must not allow unsafe-inline")
        self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)", i_html, re.IGNORECASE), "Inline <script> forbidden in inside.html")
        self.assertIsNone(re.search(r"\son[a-z]+\s*=", i_html, re.IGNORECASE), "Inline on* event handler forbidden in inside.html")

        i_js = (WEB_DIR / "src" / "inside.js").read_text(encoding="utf-8")
        self.assertIn("./assets/bangla_error_anatomy_v1.json", i_js)
        self.assertNotIn("innerHTML", i_js, "web/src/inside.js must contain ZERO innerHTML")
        self.assertNotIn("outerHTML", i_js, "web/src/inside.js must contain ZERO outerHTML")
        self.assertNotIn("insertAdjacentHTML", i_js, "web/src/inside.js must contain ZERO insertAdjacentHTML")
        self.assertIsNone(re.search(r"\beval\s*\(", i_js), "web/src/inside.js must not call eval()")
        self.assertIsNone(re.search(r"\b(?:new\s+)?Function\s*\(", i_js), "web/src/inside.js must not call Function()")
        self.assertIsNone(re.search(r"\.on[a-z]+\s*=", i_js), "web/src/inside.js must not assign inline .on* handlers")

        sw_js = (WEB_DIR / "sw.js").read_text(encoding="utf-8")
        self.assertIn("./assets/bangla_error_anatomy_v1.json", sw_js, "web/sw.js must precache ./assets/bangla_error_anatomy_v1.json")

        for js_rel in ("web/src/benchmarks.js", "web/src/inside.js", "web/src/inside_viz.js", "web/sw.js"):
            chk = subprocess.run(["node", "--check", str(REPO_ROOT / js_rel)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"node --check failed for {js_rel}:\n{chk.stderr}")

    def test_v21_dom_and_svg_renderers_execute_cleanly_in_node_with_xss_safety(self) -> None:
        node_script = """
import fs from 'node:fs';
import {
  renderBenchV2AndRigor,
  renderCalibrationAndEarLm,
  renderRedteamScorecard,
} from './web/src/benchmarks.js';
import {
  renderDynamicRangeSvg,
  renderSenseCrossAttnPrSvg,
  renderDeepInterpTables,
} from './web/src/inside_viz.js';

class StrictDomNode {
  constructor(tag) {
    this.tagName = tag;
    this.className = '';
    this.style = {};
    this._text = '';
    this.children = [];
    this.attrs = {};
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  set innerHTML(_) { throw new Error('FORBIDDEN_INNERHTML'); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  appendChild(c) {
    if (c && c.tagName === '#fragment') {
      for (const ch of c.children) this.children.push(ch);
      c.children = [];
      return c;
    }
    this.children.push(c);
    return c;
  }
  append(...nodes) { for (const n of nodes) this.appendChild(n); }
  replaceChildren(...nodes) { this._text = ''; this.children = []; for (const n of nodes) this.appendChild(n); }
}

globalThis.document = {
  createElement: (tag) => new StrictDomNode(tag),
  createTextNode: (txt) => { const n = new StrictDomNode('#text'); n._text = String(txt); return n; },
  createDocumentFragment: () => new StrictDomNode('#fragment'),
};

const metrics = JSON.parse(fs.readFileSync('./web/assets/metrics.json', 'utf8'));
const insideV2 = JSON.parse(fs.readFileSync('./web/assets/inside_data.v2.json', 'utf8'));

const b2Root = new StrictDomNode('div'), b2Cards = new StrictDomNode('div');
renderBenchV2AndRigor(b2Root, b2Cards, metrics);
const b2Txt = b2Cards.textContent + ' ' + b2Root.textContent;
for (const tok of ['10 / 10', '0.8203', '6 / 6', '8/9', '87.29 MB', 'phonology_and_normalization', 'deep_mechanistic_and_scaling']) {
  if (!b2Txt.includes(tok)) throw new Error('Bench v2 renderer missing ' + tok);
}

const calRoot = new StrictDomNode('div'), lmRoot = new StrictDomNode('div');
renderCalibrationAndEarLm(calRoot, lmRoot, metrics);
const calTxt = calRoot.textContent, lmTxt = lmRoot.textContent;
for (const tok of ['EXP-CHAIN-001', 'tau=0.60, rho=0.08', 'subakko_bd_test', 'bengali_ocr_synthetic_test', '4.83x', '0.001']) {
  if (!calTxt.includes(tok)) throw new Error('Calibration renderer missing ' + tok);
}
for (const tok of ['EXP-EAR-006', '259.27 KB', 'indictts_in_test', 'subakko_bd_test', 'fleurs_bn_test', 'shallow fusion']) {
  if (!lmTxt.toLowerCase().includes(tok.toLowerCase())) throw new Error('Ear LM renderer missing ' + tok);
}

const rtRoot = new StrictDomNode('div'), rtCards = new StrictDomNode('div');
renderRedteamScorecard(rtRoot, rtCards, metrics);
const rtTxt = rtCards.textContent + ' ' + rtRoot.textContent;
for (const tok of ['119 / 119', '10 / 10', 'Unicode NFC', 'Provenance']) {
  if (!rtTxt.includes(tok)) throw new Error('Red-team renderer missing ' + tok);
}

// XSS probe stays literal textContent and never triggers innerHTML
const xss = '<script>window.__pwn=1</script>';
renderRedteamScorecard(rtRoot, rtCards, {
  redteam_summary: {
    ...metrics.redteam_summary,
    categories: [{ ...metrics.redteam_summary.categories[0], title: xss }],
  },
});
if (!rtRoot.textContent.includes(xss)) throw new Error('XSS probe missing as safe textContent');

// Inside Lab EXP-INTERP-001 renderers
const drSvg = renderDynamicRangeSvg(insideV2.deep_interp_v1);
const kvSvg = renderSenseCrossAttnPrSvg(insideV2.deep_interp_v1.sense_cross_attention);
const kpis = new StrictDomNode('div'), thr = new StrictDomNode('div'), mods = new StrictDomNode('div');
renderDeepInterpTables(kpis, thr, mods, insideV2.deep_interp_v1);
const diTxt = kpis.textContent + ' ' + thr.textContent + ' ' + mods.textContent;
for (const tok of ['137.1 dB', '48.16 dB', '25.32 -> 11.12', '12.44 -> 38.55', '2 / 5 at 1T', '1T OPTIMAL']) {
  if (!diTxt.includes(tok)) throw new Error('Deep interp table missing ' + tok);
}

console.log(JSON.stringify({ ok: true, drSvg, kvSvg }));
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Node renderer execution failed:\n{res.stdout}\n{res.stderr}")
        payload = json.loads(res.stdout)
        self.assertTrue(payload["ok"])

        # Validate both generated SVGs parse as well-formed XML with zero NaN/undefined/Infinity
        for name, svg_str, expected_tokens in (
            ("drSvg", payload["drSvg"], ("137.1 dB", "48.16 dB", "Voice v2 Lite", "Sense v2 Encoder")),
            ("kvSvg", payload["kvSvg"], ("25.32", "11.12", "12.44", "38.55", "L0", "L7")),
        ):
            self.assertIsNone(_BAD_SVG_TOK.search(svg_str), f"{name} contains invalid numeric token")
            self.assertNotIn("\u2014", svg_str, f"{name} contains em-dash")
            root = ET.fromstring(svg_str)
            self.assertTrue(root.tag.endswith("svg"), f"{name} root is not <svg>")
            for tok in expected_tokens:
                self.assertIn(tok, svg_str, f"{name} missing live token {tok!r}")

    def test_v22_redteam_modality_filter_figure_explorer_and_voice_audition_pure_dom(self) -> None:
        node_script = """
import fs from 'node:fs';
import {
  RESEARCH_FIGURES,
  VOICE_AUDITION_SAMPLES,
  renderRedteamScorecard,
  renderErrorCollapseBadges,
  renderFigureExplorer,
  openFigureModal,
  toggleFigureModalZoom,
  closeFigureModal,
  renderVoiceAuditionStrip,
  renderBenchV2AndRigor,
  renderFullTelemetryTables,
} from './web/src/benchmarks.js';

class StrictDomNode {
  constructor(tag) {
    this.tagName = tag;
    this.className = '';
    this.style = {};
    this._text = '';
    this.children = [];
    this.attrs = {};
    this.hidden = false;
    this.listeners = {};
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  set innerHTML(_) { throw new Error('FORBIDDEN_INNERHTML'); }
  set outerHTML(_) { throw new Error('FORBIDDEN_OUTERHTML'); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener(evt, fn) { (this.listeners[evt] ||= []).push(fn); }
  appendChild(c) {
    if (c && c.tagName === '#fragment') {
      for (const ch of c.children) this.children.push(ch);
      c.children = [];
      return c;
    }
    this.children.push(c);
    return c;
  }
  append(...nodes) { for (const n of nodes) this.appendChild(n); }
  replaceChildren(...nodes) { this._text = ''; this.children = []; for (const n of nodes) this.appendChild(n); }
}

globalThis.document = {
  createElement: (tag) => new StrictDomNode(tag),
  createElementNS: (_ns, tag) => new StrictDomNode(tag),
  createTextNode: (txt) => { const n = new StrictDomNode('#text'); n._text = String(txt); return n; },
  createDocumentFragment: () => new StrictDomNode('#fragment'),
};

const metrics = JSON.parse(fs.readFileSync('./web/assets/metrics.json', 'utf8'));
const ledger = JSON.parse(fs.readFileSync('./web/assets/autoresearch_ledger.json', 'utf8'));

// 1. Multi-generation error-collapse badges & Red-Team modality filter
const rtRoot = new StrictDomNode('div');
const rtCards = new StrictDomNode('div');
const rtCollapse = new StrictDomNode('div');
renderRedteamScorecard(rtRoot, rtCards, metrics, 'all', rtCollapse, ledger);
const collapseTxt = rtCollapse.textContent;
const earSubakB8 = metrics.ear_v1.benchmarks_streaming_int8_beam8.subakko_bd_test.cer_pct.toFixed(2) + '%';
const earIndicB8 = metrics.ear_v1.benchmarks_streaming_int8_beam8.indictts_in_test.cer_pct.toFixed(2) + '%';
for (const tok of ['Ear SUBAK', '40.87%', earSubakB8, 'Ear IndicTTS', '29.62%', earIndicB8, 'Read Wild Cam', '17.65%', '3.23%', 'Voice Pro', '10.54%', '5.00%']) {
  if (!collapseTxt.includes(tok)) throw new Error('Error-collapse badges missing ' + tok);
}
const allRtTxt = rtCards.textContent + ' ' + rtRoot.textContent;
for (const tok of ['119 / 119', '10 / 10', '119/119 (100%)', '0 Advisories', '0 ConvInteger']) {
  if (!allRtTxt.includes(tok)) throw new Error('Red-team v2.2 missing ' + tok);
}

const modCounts = {};
for (const mod of ['voice', 'sense', 'ear', 'read', 'cross-modal']) {
  renderRedteamScorecard(rtRoot, rtCards, metrics, mod, rtCollapse, ledger);
  const pillsGrid = rtRoot.children.find((c) => c.className === 'rt-pills-grid');
  if (!pillsGrid) throw new Error('Missing rt-pills-grid for modality ' + mod);
  const n = pillsGrid.children.length;
  if (n < 1 || n >= 10) throw new Error(`Modality ${mod} expected 1..9 categories, got ${n}`);
  if (pillsGrid.getAttribute('data-rt-active-modality') !== mod) throw new Error('Bad active modality attr');
  modCounts[mod] = n;
}

// 2. Research Figure Explorer filtering + Pure-DOM Zoom Modal
const figGrid = new StrictDomNode('div');
const figCount = new StrictDomNode('span');
let inspectedFig = null;
const allFigs = renderFigureExplorer(figGrid, figCount, 'all', (f) => { inspectedFig = f; });
if (allFigs.length !== RESEARCH_FIGURES.length || figGrid.children.length !== RESEARCH_FIGURES.length) {
  throw new Error('Figure explorer all count mismatch');
}
for (const cat of ['pareto', 'autoresearch', 'redteam', 'calibration', 'cka', 'xray', 'gallery']) {
  const vis = renderFigureExplorer(figGrid, figCount, cat, (f) => { inspectedFig = f; });
  if (vis.length < 1 || figGrid.children.length !== vis.length) {
    throw new Error('Figure explorer empty category ' + cat);
  }
}

const modalEls = {
  backdrop: new StrictDomNode('div'),
  category: new StrictDomNode('span'),
  title: new StrictDomNode('h3'),
  badges: new StrictDomNode('div'),
  caption: new StrictDomNode('p'),
  stage: new StrictDomNode('div'),
  img: new StrictDomNode('img'),
  fallback: new StrictDomNode('div'),
  zoomBtn: new StrictDomNode('button'),
  sourceLink: new StrictDomNode('a'),
};
modalEls.backdrop.hidden = true;
openFigureModal(modalEls, RESEARCH_FIGURES[0]);
if (modalEls.backdrop.hidden !== false || modalEls.title.textContent !== RESEARCH_FIGURES[0].title) {
  throw new Error('openFigureModal did not populate modal');
}
const z1 = toggleFigureModalZoom(modalEls);
if (!z1 || !modalEls.stage.className.includes('fig-modal-zoomed') || modalEls.zoomBtn.getAttribute('aria-pressed') !== 'true') {
  throw new Error('toggleFigureModalZoom zoom-in failed');
}
const z2 = toggleFigureModalZoom(modalEls);
if (z2 || modalEls.stage.className.includes('fig-modal-zoomed') || modalEls.zoomBtn.getAttribute('aria-pressed') !== 'false') {
  throw new Error('toggleFigureModalZoom zoom-out failed');
}
closeFigureModal(modalEls);
if (modalEls.backdrop.hidden !== true) throw new Error('closeFigureModal failed');

// 3. Live Voice Audition Strip
const vaGrid = new StrictDomNode('div');
renderVoiceAuditionStrip(vaGrid, metrics, 'all', 1.0);
if (vaGrid.children.length !== 4) throw new Error('Voice audition strip expected 4 speakers');
for (const tok of ['3.17%', '4.88%', '5.48%', '4.77%']) {
  if (!vaGrid.textContent.includes(tok)) throw new Error('Voice audition missing live PER ' + tok);
}
renderVoiceAuditionStrip(vaGrid, metrics, 'bn-BD', 1.15);
if (vaGrid.children.length !== 2) throw new Error('Voice audition bn-BD filter expected 2 speakers');

// 4. Interactive Shobdo-Bench v2.0 10-Axis filter + CI badges
const b2Root = new StrictDomNode('div');
const b2Cards = new StrictDomNode('div');
renderBenchV2AndRigor(b2Root, b2Cards, metrics, 'all');
const b2FullTxt = b2Root.textContent;
for (const tok of ['Wilson 95% CI [83.82%, 88.11%]', 'p=0.8203', 'p=0.001', 'PASS']) {
  if (!b2FullTxt.includes(tok)) throw new Error('Bench v2.2 missing CI/pass badge ' + tok);
}
renderBenchV2AndRigor(b2Root, b2Cards, metrics, 'voice');
const axisGrid = b2Root.children.find((c) => c.className === 'bench-axis-grid');
if (!axisGrid || axisGrid.children.length !== 2) throw new Error('Bench v2 voice filter expected 2 axes');

// 5. Full telemetry tables & all 4 inline SVG curves render with ZERO innerHTML
const benchRoot = new StrictDomNode('div');
renderFullTelemetryTables(benchRoot, metrics);
const fullTxt = benchRoot.textContent;
for (const tok of ['Shobdo v1.0 Four-Modality Edge Platform Telemetry', 'Wild Camera Printed', 'Vashantor', 'Rambler-Bangla']) {
  if (!fullTxt.includes(tok)) throw new Error('renderFullTelemetryTables missing ' + tok);
}

console.log(JSON.stringify({
  ok: true,
  modCounts,
  figureFiles: RESEARCH_FIGURES.map((f) => f.file),
  figureTitles: RESEARCH_FIGURES.map((f) => f.title),
  voiceSamples: VOICE_AUDITION_SAMPLES.map((s) => s.src),
}));
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"v2.2 Node pure-DOM check failed:\n{res.stdout}\n{res.stderr}")
        payload = json.loads(res.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["figureFiles"]), 17)
        self.assertIn("v2_bangla_linguistic_anatomy.svg", payload["figureFiles"])
        self.assertIn("v2_pareto_and_multimodal_frontier.svg", payload["figureFiles"])
        self.assertIn("v2_onnx_graph_roofline.svg", payload["figureFiles"])
        self.assertIn("v2_causal_patching_and_act_frontier.svg", payload["figureFiles"])
        self.assertIn("v2_sota_pareto_head_to_head.svg", payload["figureFiles"])
        self.assertIn("9-Class Bengali Linguistic Error Anatomy", payload["figureTitles"])

        causal_web_path = WEB_DIR / "assets" / "causal_interp_v2.json"
        self.assertTrue(causal_web_path.is_file(), f"Missing synced web asset: {causal_web_path}")
        self.assertLess(causal_web_path.stat().st_size, 150_000, "causal_interp_v2.json exceeded 150 KB cap")
        causal_raw_txt = causal_web_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", causal_raw_txt, "web/assets/causal_interp_v2.json contains forbidden em-dash")
        _assert_all_finite(self, json.loads(causal_raw_txt), "causal_interp_v2")

        sota_web_path = WEB_DIR / "assets" / "sota_baselines_v1.json"
        self.assertTrue(sota_web_path.is_file(), f"Missing synced web asset: {sota_web_path}")
        self.assertLess(sota_web_path.stat().st_size, 150_000, "sota_baselines_v1.json exceeded 150 KB cap")
        sota_raw_txt = sota_web_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", sota_raw_txt, "web/assets/sota_baselines_v1.json contains forbidden em-dash")
        sota_obj = json.loads(sota_raw_txt)
        _assert_all_finite(self, sota_obj, "sota_baselines_v1")
        self.assertIs(sota_obj.get("dry_run"), False, "web/assets/sota_baselines_v1.json must be live (dry_run=False)")
        for chart_file in payload["figureFiles"]:
            self.assertTrue(
                (REPO_ROOT / "docs" / "charts" / chart_file).is_file(),
                f"Research Figure Explorer references missing chart: docs/charts/{chart_file}",
            )
        for sample_src in payload["voiceSamples"]:
            self.assertTrue(sample_src.startswith("./assets/samples/"))
            self.assertTrue(
                (WEB_DIR / sample_src[2:]).is_file(),
                f"Voice Audition Strip references missing sample: {sample_src}",
            )

        # Confirm web/ stays well under 400 MB budget
        total_web_bytes = sum(p.stat().st_size for p in WEB_DIR.rglob("*") if p.is_file())
        self.assertLess(total_web_bytes, 400_000_000, f"web/ exceeded 400 MB cap: {total_web_bytes:,} B")

    def test_v22_bangla_error_anatomy_web_asset_and_inside_pure_dom_renderer(self) -> None:
        self.assertTrue(ANATOMY_WEB_PATH.is_file(), f"Missing synced web asset: {ANATOMY_WEB_PATH}")
        anatomy_bytes = ANATOMY_WEB_PATH.stat().st_size
        self.assertLess(anatomy_bytes, 150_000, f"bangla_error_anatomy_v1.json exceeded 150 KB cap: {anatomy_bytes:,} B")

        raw_text = ANATOMY_WEB_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw_text, "web/assets/bangla_error_anatomy_v1.json contains forbidden em-dash")
        anatomy = json.loads(raw_text)
        _assert_all_finite(self, anatomy, "bangla_error_anatomy_v1")

        src_anatomy = json.loads((TELEMETRY_DIR / "bangla_error_anatomy_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(anatomy["aggregate"]["n_pairs"], src_anatomy["aggregate"]["n_pairs"])
        self.assertEqual(anatomy["aggregate"]["total_edits"], src_anatomy["aggregate"]["total_edits"])
        self.assertEqual(anatomy["aggregate"]["class_counts"], src_anatomy["aggregate"]["class_counts"])
        self.assertEqual(anatomy["aggregate"]["conjunct_stats"], src_anatomy["aggregate"]["conjunct_stats"])
        for req_split in ("ear_subakko_bd", "ear_indictts_in", "ear_fleurs_bn"):
            self.assertIn(req_split, anatomy["per_split"])
        for req_mod in ("ear", "read", "sense", "voice"):
            self.assertIn(req_mod, anatomy["by_modality"])

        # Verify sync_web_metrics_v2 check_only=True detects drift on bangla_error_anatomy_v1.json cleanly
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "web" / "assets").mkdir(parents=True)
            (tmp_root / "results" / "telemetry").mkdir(parents=True)
            (tmp_root / "results" / "telemetry" / "bangla_error_anatomy_v1.json").write_text(
                (TELEMETRY_DIR / "bangla_error_anatomy_v1.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            drifts_write = sync_web_metrics_v2({}, tmp_root, check_only=False)
            self.assertEqual(drifts_write, [])
            synced_tmp = tmp_root / "web" / "assets" / "bangla_error_anatomy_v1.json"
            self.assertEqual(synced_tmp.read_bytes(), ANATOMY_WEB_PATH.read_bytes())
            self.assertEqual(sync_web_metrics_v2({}, tmp_root, check_only=True), [])
            synced_tmp.write_text('{"tampered": true}\n', encoding="utf-8")
            drifts_tampered = sync_web_metrics_v2({}, tmp_root, check_only=True)
            self.assertTrue(
                any("bangla_error_anatomy_v1.json" in d for d in drifts_tampered),
                f"Expected drift detection for bangla_error_anatomy_v1.json, got {drifts_tampered}",
            )

        node_script = """
import fs from 'node:fs';
import {
  LINGUISTIC_CLASS_ORDER,
  LINGUISTIC_SPLIT_SPECS,
  renderLinguisticAnatomy,
} from './web/src/inside.js';

class StrictDomNode {
  constructor(tag) {
    this.tagName = tag;
    this.className = '';
    this.style = {};
    this._text = '';
    this.children = [];
    this.attrs = {};
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(''); }
  set innerHTML(_) { throw new Error('FORBIDDEN_INNERHTML'); }
  set outerHTML(_) { throw new Error('FORBIDDEN_OUTERHTML'); }
  insertAdjacentHTML() { throw new Error('FORBIDDEN_INSERT_ADJACENT_HTML'); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  appendChild(c) {
    if (c && c.tagName === '#fragment') {
      for (const ch of c.children) this.children.push(ch);
      c.children = [];
      return c;
    }
    this.children.push(c);
    return c;
  }
  append(...nodes) { for (const n of nodes) this.appendChild(n); }
  replaceChildren(...nodes) { this._text = ''; this.children = []; for (const n of nodes) this.appendChild(n); }
}

globalThis.document = {
  createElement: (tag) => new StrictDomNode(tag),
  createElementNS: (_ns, tag) => new StrictDomNode(tag),
  createTextNode: (txt) => { const n = new StrictDomNode('#text'); n._text = String(txt); return n; },
  createDocumentFragment: () => new StrictDomNode('#fragment'),
};

const anatomy = JSON.parse(fs.readFileSync('./web/assets/bangla_error_anatomy_v1.json', 'utf8'));
if (LINGUISTIC_CLASS_ORDER.length !== 9) throw new Error('Expected 9 linguistic classes');
if (LINGUISTIC_SPLIT_SPECS.length !== 6) throw new Error('Expected 6 split selector specs');

const summaryEl = new StrictDomNode('div');
const barsEl = new StrictDomNode('div');
const confEl = new StrictDomNode('div');

for (const spec of LINGUISTIC_SPLIT_SPECS) {
  const res = renderLinguisticAnatomy(summaryEl, barsEl, confEl, anatomy, spec.key);
  if (!res || res.split !== spec.key) throw new Error('Failed to render split ' + spec.key);
  const sumTxt = summaryEl.textContent;
  const barsTxt = barsEl.textContent;
  if (!sumTxt.includes('Conjunct') || !sumTxt.includes('Non-Conjunct')) {
    throw new Error('Missing conjunct badges for split ' + spec.key);
  }
  for (const cid of LINGUISTIC_CLASS_ORDER) {
    if (!barsTxt.includes(cid)) throw new Error(`Split ${spec.key} missing class ${cid}`);
  }
}

// Verify aggregate verbatim Bengali substitution pairs & citations dynamically against live telemetry
renderLinguisticAnatomy(summaryEl, barsEl, confEl, anatomy, 'all');
const confTxt = confEl.textContent;
for (const c of anatomy.aggregate.top_confusions.slice(0, 4)) {
  const pairTok = `${c.display_ref} -> ${c.display_hyp}`;
  if (!confTxt.includes(pairTok)) throw new Error('Aggregate confusions missing live pair ' + pairTok);
  if (c.examples && c.examples[0] && !confTxt.includes(c.examples[0])) {
    throw new Error('Aggregate confusions missing live example ' + c.examples[0]);
  }
}

// XSS safety: hostile markup stays inert literal textContent and never touches innerHTML
const xss = '<img src=x onerror="window.__lingPwn=1">';
const poisoned = {
  ...anatomy,
  aggregate: {
    ...anatomy.aggregate,
    top_confusions: [{ ...anatomy.aggregate.top_confusions[0], examples: [xss] }],
  },
};
renderLinguisticAnatomy(summaryEl, barsEl, confEl, poisoned, 'all');
if (!confEl.textContent.includes(xss)) throw new Error('XSS probe missing as inert textContent');

console.log(JSON.stringify({ ok: true, splits: LINGUISTIC_SPLIT_SPECS.map((s) => s.key) }));
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Inside linguistic anatomy Node check failed:\n{res.stdout}\n{res.stderr}")
        payload = json.loads(res.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["splits"], ["all", "ear_subakko_bd", "ear_indictts_in", "ear_fleurs_bn", "read", "sense"])

    def test_reporting_cli_and_build_report_zero_drift(self) -> None:
        r1 = subprocess.run(
            [sys.executable, "-m", "scripts.reporting.cli", "--target", "all", "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r1.returncode, 0, f"reporting.cli --target all --check failed:\n{r1.stdout}\n{r1.stderr}")

        r2 = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "build_report.py"), "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r2.returncode, 0, f"build_report.py --check failed:\n{r2.stdout}\n{r2.stderr}")


if __name__ == "__main__":
    unittest.main()
