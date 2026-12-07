"""Zero-drift, XSS-safe rendering, SVG validity, and live-telemetry tests for Studio Pro v2.1 web pages."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"
METRICS_PATH = WEB_DIR / "assets" / "metrics.json"
INSIDE_V2_PATH = WEB_DIR / "assets" / "inside_data.v2.json"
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

        # Verify Read v2.1 Wild Camera Printed live score (7.33% vs 21.02% Tesseract)
        r1 = metrics["read_v1"]
        self.assertEqual(r1.get("revision"), "v2.1")
        self.assertAlmostEqual(float(r1["benchmarks_int8"]["wild_camera_printed"]["cer_pct"]), 7.33, places=2)
        self.assertAlmostEqual(float(r1["tesseract_ben_baseline"]["wild_camera_printed"]["cer_pct"]), 21.02, places=2)

        # Verify chain_calibration_summary
        cal = metrics["chain_calibration_summary"]
        self.assertAlmostEqual(float(cal["optimal_tau"]), 0.60, places=2)
        self.assertAlmostEqual(float(cal["optimal_rho"]), 0.08, places=2)
        self.assertEqual(len(cal["splits"]), 4)
        for sp in cal["splits"]:
            self.assertAlmostEqual(float(sp["p_value"]), 0.001, places=3)
            self.assertLess(float(sp["recovery_delta_cer_pp"]), 0.0)
        self.assertAlmostEqual(float(cal["max_speedup_vs_unconditional_x"]), 6.62, places=2)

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

        # Verify statistical_audit_summary (exact 2^10 p=0.5000, 6/6 Pareto, 8/9 baselines, 86.76 MB)
        st = metrics["statistical_audit_summary"]
        self.assertEqual(st["permutation_mode"], "exact_2^10")
        self.assertAlmostEqual(float(st["quant_permutation_p_value"]), 0.5000, places=4)
        self.assertAlmostEqual(float(st["quant_mean_drift_pp"]), 0.029, places=3)
        self.assertAlmostEqual(float(st["quant_max_abs_drift_pp"]), 0.28, places=2)
        self.assertEqual(st["pareto_shobdo_on_frontier"], 6)
        self.assertEqual(st["pareto_shobdo_total"], 6)
        self.assertEqual(st["pareto_baselines_dominated"], 8)
        self.assertEqual(st["pareto_baselines_total"], 9)
        self.assertAlmostEqual(float(st["four_modality_default_lite_mb"]), 86.76, places=2)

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
        self.assertAlmostEqual(float(sca["key_participation_ratios"][0]), 18.89, places=2)
        self.assertAlmostEqual(float(sca["key_participation_ratios"][-1]), 8.23, places=2)
        self.assertAlmostEqual(float(sca["value_participation_ratios"][0]), 9.29, places=2)
        self.assertAlmostEqual(float(sca["value_participation_ratios"][-1]), 29.11, places=2)
        ts = di["thread_scaling"]
        self.assertEqual(ts["optimal_1t_count"], 5)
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
            'id="bench-v2-summary-cards"',
            'id="bench-v2-root"',
            'id="calibration-lm"',
            'id="calibration-root"',
            'id="ear-lm-root"',
            'id="redteam-scorecard"',
            'id="redteam-summary-cards"',
            'id="redteam-root"',
        ):
            self.assertIn(cid, b_html, f"web/benchmarks.html missing container {cid}")

        b_js = (WEB_DIR / "src" / "benchmarks.js").read_text(encoding="utf-8")
        self.assertIn("wild_camera_printed", b_js)
        self.assertIn("Wild Camera Printed", b_js)

        i_html = (WEB_DIR / "inside.html").read_text(encoding="utf-8")
        self.assertIn("Read v2.1", i_html)
        for cid in (
            'id="inside-deep-interp"',
            'id="inside-deep-kpis"',
            'id="inside-deep-dr-svg"',
            'id="inside-deep-kv-svg"',
            'id="inside-deep-threads-table"',
            'id="inside-deep-models-table"',
        ):
            self.assertIn(cid, i_html, f"web/inside.html missing container {cid}")

        for js_rel in ("web/src/benchmarks.js", "web/src/inside.js", "web/src/inside_viz.js"):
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
for (const tok of ['10 / 10', '0.5000', '6 / 6', '8/9', '86.76 MB', 'phonology_and_normalization', 'deep_mechanistic_and_scaling']) {
  if (!b2Txt.includes(tok)) throw new Error('Bench v2 renderer missing ' + tok);
}

const calRoot = new StrictDomNode('div'), lmRoot = new StrictDomNode('div');
renderCalibrationAndEarLm(calRoot, lmRoot, metrics);
const calTxt = calRoot.textContent, lmTxt = lmRoot.textContent;
for (const tok of ['EXP-CHAIN-001', 'tau=0.60, rho=0.08', 'subakko_bd_test', 'bengali_ocr_synthetic_test', '6.62x', '0.001']) {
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
for (const tok of ['137.1 dB', '48.16 dB', '18.89 -> 8.23', '9.29 -> 29.11', '5 / 5 at 1T', '1T OPTIMAL']) {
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
            ("kvSvg", payload["kvSvg"], ("18.89", "8.23", "9.29", "29.11", "L0", "L7")),
        ):
            self.assertIsNone(_BAD_SVG_TOK.search(svg_str), f"{name} contains invalid numeric token")
            self.assertNotIn("\u2014", svg_str, f"{name} contains em-dash")
            root = ET.fromstring(svg_str)
            self.assertTrue(root.tag.endswith("svg"), f"{name} root is not <svg>")
            for tok in expected_tokens:
                self.assertIn(tok, svg_str, f"{name} missing live token {tok!r}")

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
