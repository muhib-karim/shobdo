"""Zero-drift, XSS-safe rendering, SVG validity, and live-telemetry tests for Studio Pro v2.1 web pages."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reporting.renderers.web_assets import sync_web_metrics_v2
from tests._helpers import BAD_NUMERIC_RE as _BAD_SVG_TOK, EM_DASH, REPO_ROOT, WEB_DIR, assert_all_numbers_finite, run_node_check, run_node_json

METRICS_PATH = WEB_DIR / "assets" / "metrics.json"
INSIDE_V2_PATH = WEB_DIR / "assets" / "inside_data.v2.json"
ANATOMY_WEB_PATH = WEB_DIR / "assets" / "bangla_error_anatomy_v1.json"
TELEMETRY_DIR = REPO_ROOT / "results" / "telemetry"


class TestWebV21TelemetryPages(unittest.TestCase):
    def test_metrics_and_inside_v2_json_contain_exact_finite_v21_summaries_and_stay_lightweight(self) -> None:
        self.assertTrue(METRICS_PATH.is_file() and INSIDE_V2_PATH.is_file() and INSIDE_V2_PATH.stat().st_size < 250_000 and METRICS_PATH.stat().st_size < 450_000)
        metrics, inside_v2 = json.loads(METRICS_PATH.read_text(encoding="utf-8")), json.loads(INSIDE_V2_PATH.read_text(encoding="utf-8"))
        for k in ("voice", "sense", "rambler_eval", "voice_v2", "sense_v2", "ear_v1", "read_v1", "edge_quant", "wave_c"):
            self.assertIn(k, metrics)
        for k in ("schema_version", "voice", "voice_v2", "sense_v2", "ear_v1", "read_v1", "sense_v2_interp", "ear_v1_interp"):
            self.assertIn(k, inside_v2)

        added_bytes = 0
        for k in ("chain_calibration_summary", "redteam_summary", "statistical_audit_summary", "ear_lm_ablation_summary", "bench_v2_summary"):
            self.assertIn(k, metrics)
            assert_all_numbers_finite(metrics[k], f"metrics.{k}")
            added_bytes += len(json.dumps(metrics[k], ensure_ascii=False, indent=2).encode("utf-8"))
        self.assertLess(added_bytes, 25_000)

        r1 = metrics["read_v1"]
        self.assertEqual(r1.get("revision"), "v2.3")
        self.assertAlmostEqual(float(r1["benchmarks_int8"]["wild_camera_printed"]["cer_pct"]), 3.23, places=2)
        self.assertAlmostEqual(float(r1["tesseract_ben_baseline"]["wild_camera_printed"]["cer_pct"]), 17.65, places=2)

        cal = metrics["chain_calibration_summary"]
        self.assertAlmostEqual(float(cal["optimal_tau"]), 0.60, places=2)
        self.assertAlmostEqual(float(cal["optimal_rho"]), 0.08, places=2)
        self.assertEqual(len(cal["splits"]), 4)
        for sp in cal["splits"]:
            self.assertAlmostEqual(float(sp["p_value"]), 0.001, places=3)
            self.assertLess(float(sp["recovery_delta_cer_pp"]), 0.0)
        self.assertAlmostEqual(float(cal["max_speedup_vs_unconditional_x"]), 4.83, places=2)

        rt = metrics["redteam_summary"]
        self.assertTrue(rt["all_passed"] and rt["cases_total"] >= 145 and (rt["cases_passed"], rt["categories_passed"], rt["categories_total"], rt["advisories_count"], len(rt["categories"])) == (rt["cases_total"], 14, 14, 0, 14))
        self.assertTrue(all("cases" not in c and c["passed_cases"] == c["total_cases"] for c in rt["categories"]))

        st = metrics["statistical_audit_summary"]
        self.assertEqual(st["permutation_mode"], "exact_2^10")
        self.assertAlmostEqual(float(st["quant_permutation_p_value"]), 0.8203, places=4)
        self.assertAlmostEqual(float(st["quant_mean_drift_pp"]), -0.053, places=3)
        self.assertAlmostEqual(float(st["quant_max_abs_drift_pp"]), 0.94, places=2)
        self.assertEqual((st["pareto_shobdo_on_frontier"], st["pareto_shobdo_total"], st["pareto_baselines_dominated"], st["pareto_baselines_total"]), (6, 6, 8, 9))
        self.assertAlmostEqual(float(st["four_modality_default_lite_mb"]), 87.29, places=2)

        lm = metrics["ear_lm_ablation_summary"]
        self.assertAlmostEqual(float(lm["lm_artifact"]["kb"]), 259.27, places=2)
        self.assertTrue((lm["lm_artifact"]["leakage_violations"], len(lm["splits"])) == (0, 3) and "shallow fusion" in lm["step_shallow_fusion_finding"].lower())
        b2 = metrics["bench_v2_summary"]
        self.assertEqual((b2["axes_total"], b2["axes_passed"], len(b2["axes"])), (10, 10, 10))

        di = inside_v2["deep_interp_v1"]
        assert_all_numbers_finite(di, "inside_v2.deep_interp_v1")
        self.assertTrue(len(json.dumps(di, ensure_ascii=False, indent=2).encode("utf-8")) < 15_000 and len(di["models"]) == 7)
        self.assertAlmostEqual(float(di["voice_dsp_peak_db"]), 137.1, places=1)
        self.assertAlmostEqual(float(di["int8_theoretical_ceiling_db"]), 48.16, places=2)
        sca = di["sense_cross_attention"]
        self.assertEqual((len(sca["key_participation_ratios"]), len(sca["value_participation_ratios"])), (8, 8))
        for val, exp in ((sca["key_participation_ratios"][0], 25.32), (sca["key_participation_ratios"][-1], 11.12), (sca["value_participation_ratios"][0], 12.44), (sca["value_participation_ratios"][-1], 38.55)):
            self.assertAlmostEqual(float(val), exp, places=2)
        ts = di["thread_scaling"]
        self.assertEqual((ts["optimal_1t_count"], ts["total_engines"], len(ts["engines"])), (2, 5, 5))

    def test_html_and_js_hygiene_containers_and_node_syntax(self) -> None:
        for path in (WEB_DIR / "benchmarks.html", WEB_DIR / "inside.html", WEB_DIR / "src" / "benchmarks.js", WEB_DIR / "src" / "inside.js", WEB_DIR / "src" / "inside_viz.js"):
            self.assertTrue(path.is_file() and EM_DASH not in path.read_text(encoding="utf-8"), f"Found forbidden em-dash or missing {path.relative_to(REPO_ROOT)}")

        b_html = (WEB_DIR / "benchmarks.html").read_text(encoding="utf-8")
        self.assertTrue("Read v2.0" not in b_html and "Read v2.1" in b_html)
        for cid in ('id="bench-v2-rigor"', 'id="bench-v2-filters"', 'id="bench-v2-summary-cards"', 'id="bench-v2-root"', 'id="calibration-lm"', 'id="calibration-root"', 'id="ear-lm-root"', 'id="redteam-scorecard"', 'id="redteam-modality-filters"', 'id="redteam-collapse-badges"', 'id="redteam-summary-cards"', 'id="redteam-root"', 'id="figure-explorer"', 'id="figure-category-filters"', 'id="figure-explorer-grid"', 'id="figure-explorer-count"', 'id="figure-modal"', 'id="figure-modal-zoom-btn"', 'id="figure-modal-img"', 'id="figure-modal-close-btn"', 'id="voice-audition"', 'id="voice-audition-filters"', 'id="voice-audition-speed"', 'id="voice-audition-grid"', 'data-rt-modality="all"', 'data-rt-modality="voice"', 'data-rt-modality="sense"', 'data-rt-modality="ear"', 'data-rt-modality="read"', 'data-rt-modality="cross-modal"', 'data-fig-cat="all"', 'data-fig-cat="pareto"', 'data-fig-cat="autoresearch"', 'data-fig-cat="redteam"', 'data-fig-cat="calibration"', 'data-fig-cat="cka"', 'data-fig-cat="xray"', 'data-fig-cat="gallery"'):
            self.assertIn(cid, b_html, f"web/benchmarks.html missing {cid}")

        i_html = (WEB_DIR / "inside.html").read_text(encoding="utf-8")
        self.assertIn("Read v2.1", i_html)
        for cid in ('id="inside-deep-interp"', 'id="inside-deep-kpis"', 'id="inside-deep-dr-svg"', 'id="inside-deep-kv-svg"', 'id="inside-deep-threads-table"', 'id="inside-deep-models-table"', 'id="inside-linguistic-anatomy"', 'id="inside-ling-summary"', 'id="inside-ling-split-filter"', 'id="inside-ling-bars"', 'id="inside-ling-confusions"', 'data-ling-split="all"', 'data-ling-split="ear_subakko_bd"', 'data-ling-split="ear_indictts_in"', 'data-ling-split="ear_fleurs_bn"', 'data-ling-split="read"', 'data-ling-split="sense"'):
            self.assertIn(cid, i_html, f"web/inside.html missing {cid}")

        for name, html in (("benchmarks.html", b_html), ("inside.html", i_html)):
            csp_m = re.search(r'http-equiv="Content-Security-Policy"\s+content="([^"]+)"', html); assert csp_m is not None
            script_src_m = re.search(r"script-src\s+([^;]+)", csp_m.group(1)); assert script_src_m is not None
            self.assertNotIn("unsafe-inline", script_src_m.group(1))
            self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)", html, re.IGNORECASE), f"Inline <script> in {name}")
            self.assertIsNone(re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE), f"Inline on* handler in {name}")

        b_js, i_js = (WEB_DIR / "src" / "benchmarks.js").read_text(encoding="utf-8"), (WEB_DIR / "src" / "inside.js").read_text(encoding="utf-8")
        self.assertTrue("wild_camera_printed" in b_js and "Wild Camera Printed" in b_js and "./assets/bangla_error_anatomy_v1.json" in i_js)
        for js_name, js_src in (("benchmarks.js", b_js), ("inside.js", i_js)):
            for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML"):
                self.assertNotIn(bad, js_src, f"{bad} forbidden in {js_name}")
            self.assertIsNone(re.search(r"\beval\s*\(", js_src))
            self.assertIsNone(re.search(r"\b(?:new\s+)?Function\s*\(", js_src))
        self.assertIsNone(re.search(r"\.on[a-z]+\s*=", i_js))
        self.assertIn("./assets/bangla_error_anatomy_v1.json", (WEB_DIR / "sw.js").read_text(encoding="utf-8"))
        for js_rel in ("web/src/benchmarks.js", "web/src/inside.js", "web/src/inside_viz.js", "web/sw.js"):
            chk = run_node_check(REPO_ROOT / js_rel)
            self.assertEqual(chk.returncode, 0, f"node --check failed for {js_rel}:\n{chk.stderr}")

    def test_v21_dom_and_svg_renderers_execute_cleanly_in_node_with_xss_safety(self) -> None:
        js = """import fs from 'node:fs';
import { renderBenchV2AndRigor, renderCalibrationAndEarLm, renderRedteamScorecard } from './web/src/benchmarks.js';
import { renderDynamicRangeSvg, renderSenseCrossAttnPrSvg, renderDeepInterpTables } from './web/src/inside_viz.js';
const metrics = JSON.parse(fs.readFileSync('./web/assets/metrics.json', 'utf8')), insideV2 = JSON.parse(fs.readFileSync('./web/assets/inside_data.v2.json', 'utf8'));
const b2Root = new StrictDomNode('div'), b2Cards = new StrictDomNode('div'); renderBenchV2AndRigor(b2Root, b2Cards, metrics);
const b2Txt = b2Cards.textContent + ' ' + b2Root.textContent;
for (const t of ['10 / 10', '0.8203', '6 / 6', '8/9', '87.29 MB', 'phonology_and_normalization', 'deep_mechanistic_and_scaling']) if (!b2Txt.includes(t)) throw new Error('Bench v2 missing ' + t);
const calRoot = new StrictDomNode('div'), lmRoot = new StrictDomNode('div'); renderCalibrationAndEarLm(calRoot, lmRoot, metrics);
for (const t of ['EXP-CHAIN-001', 'tau=0.60, rho=0.08', 'subakko_bd_test', 'bengali_ocr_synthetic_test', '4.83x', '0.001']) if (!calRoot.textContent.includes(t)) throw new Error('Cal missing ' + t);
for (const t of ['EXP-EAR-006', '259.27 KB', 'indictts_in_test', 'subakko_bd_test', 'fleurs_bn_test', 'shallow fusion']) if (!lmRoot.textContent.toLowerCase().includes(t.toLowerCase())) throw new Error('LM missing ' + t);
const rtRoot = new StrictDomNode('div'), rtCards = new StrictDomNode('div'); renderRedteamScorecard(rtRoot, rtCards, metrics);
for (const t of ['149 / 149', '14 / 14', 'Unicode NFC', 'Provenance']) if (!(rtCards.textContent + ' ' + rtRoot.textContent).includes(t)) throw new Error('RT missing ' + t);
const xss = '<script>window.__pwn=1</script>';
renderRedteamScorecard(rtRoot, rtCards, { redteam_summary: { ...metrics.redteam_summary, categories: [{ ...metrics.redteam_summary.categories[0], title: xss }] } });
if (!rtRoot.textContent.includes(xss)) throw new Error('XSS probe missing');
const drSvg = renderDynamicRangeSvg(insideV2.deep_interp_v1), kvSvg = renderSenseCrossAttnPrSvg(insideV2.deep_interp_v1.sense_cross_attention);
const kpis = new StrictDomNode('div'), thr = new StrictDomNode('div'), mods = new StrictDomNode('div'); renderDeepInterpTables(kpis, thr, mods, insideV2.deep_interp_v1);
const diTxt = kpis.textContent + ' ' + thr.textContent + ' ' + mods.textContent;
for (const t of ['137.1 dB', '48.16 dB', '25.32 -> 11.12', '12.44 -> 38.55', '2 / 5 at 1T', '1T OPTIMAL']) if (!diTxt.includes(t)) throw new Error('Deep interp missing ' + t);
console.log(JSON.stringify({ ok: true, drSvg, kvSvg }));"""
        payload = run_node_json(js, strict_dom=True)
        self.assertTrue(payload["ok"])
        for name, svg_str, toks in (("drSvg", payload["drSvg"], ("137.1 dB", "48.16 dB", "Voice v2 Lite", "Sense v2 Encoder")), ("kvSvg", payload["kvSvg"], ("25.32", "11.12", "12.44", "38.55", "L0", "L7"))):
            self.assertIsNone(_BAD_SVG_TOK.search(svg_str), f"{name} bad numeric token")
            self.assertTrue(EM_DASH not in svg_str and ET.fromstring(svg_str).tag.endswith("svg"))
            for tok in toks:
                self.assertIn(tok, svg_str, f"{name} missing {tok!r}")

    def test_v22_redteam_modality_filter_figure_explorer_and_voice_audition_pure_dom(self) -> None:
        js = """import fs from 'node:fs';
import { RESEARCH_FIGURES, VOICE_AUDITION_SAMPLES, renderRedteamScorecard, renderFigureExplorer, openFigureModal, toggleFigureModalZoom, closeFigureModal, renderVoiceAuditionStrip, renderBenchV2AndRigor, renderFullTelemetryTables } from './web/src/benchmarks.js';
const metrics = JSON.parse(fs.readFileSync('./web/assets/metrics.json', 'utf8')), ledger = JSON.parse(fs.readFileSync('./web/assets/autoresearch_ledger.json', 'utf8'));
const rtRoot = new StrictDomNode('div'), rtCards = new StrictDomNode('div'), rtCollapse = new StrictDomNode('div');
renderRedteamScorecard(rtRoot, rtCards, metrics, 'all', rtCollapse, ledger);
const earSubakB8 = metrics.ear_v1.benchmarks_streaming_int8_beam8.subakko_bd_test.cer_pct.toFixed(2) + '%', earIndicB8 = metrics.ear_v1.benchmarks_streaming_int8_beam8.indictts_in_test.cer_pct.toFixed(2) + '%';
for (const t of ['Ear SUBAK', '40.87%', earSubakB8, 'Ear IndicTTS', '29.62%', earIndicB8, 'Read Wild Cam', '17.65%', '3.23%', 'Voice Pro', '10.54%', '5.00%']) if (!rtCollapse.textContent.includes(t)) throw new Error('Collapse missing ' + t);
for (const t of ['149 / 149', '14 / 14', '149/149 (100%)', '0 Advisories', '0 ConvInteger']) if (!(rtCards.textContent + ' ' + rtRoot.textContent).includes(t)) throw new Error('RT missing ' + t);
const modCounts = {};
for (const mod of ['voice', 'sense', 'ear', 'read', 'cross-modal']) {
  renderRedteamScorecard(rtRoot, rtCards, metrics, mod, rtCollapse, ledger);
  const pg = rtRoot.children.find((c) => c.className === 'rt-pills-grid');
  if (!pg || pg.children.length < 1 || pg.children.length >= 10 || pg.getAttribute('data-rt-active-modality') !== mod) throw new Error('Bad RT modality ' + mod);
  modCounts[mod] = pg.children.length;
}
const figGrid = new StrictDomNode('div'), figCount = new StrictDomNode('span');
if (renderFigureExplorer(figGrid, figCount, 'all', () => {}).length !== RESEARCH_FIGURES.length || figGrid.children.length !== RESEARCH_FIGURES.length) throw new Error('Fig all mismatch');
for (const cat of ['pareto', 'autoresearch', 'redteam', 'calibration', 'cka', 'xray', 'gallery']) {
  const vis = renderFigureExplorer(figGrid, figCount, cat, () => {});
  if (vis.length < 1 || figGrid.children.length !== vis.length) throw new Error('Fig cat empty ' + cat);
}
const modalEls = Object.fromEntries(['backdrop','category','title','badges','caption','stage','img','fallback','zoomBtn','sourceLink'].map((k) => [k, new StrictDomNode('div')]));
modalEls.backdrop.hidden = true; openFigureModal(modalEls, RESEARCH_FIGURES[0]);
if (modalEls.backdrop.hidden !== false || modalEls.title.textContent !== RESEARCH_FIGURES[0].title) throw new Error('Modal open failed');
if (!toggleFigureModalZoom(modalEls) || !modalEls.stage.className.includes('fig-modal-zoomed') || modalEls.zoomBtn.getAttribute('aria-pressed') !== 'true') throw new Error('Zoom in failed');
if (toggleFigureModalZoom(modalEls) || modalEls.stage.className.includes('fig-modal-zoomed') || modalEls.zoomBtn.getAttribute('aria-pressed') !== 'false') throw new Error('Zoom out failed');
closeFigureModal(modalEls); if (modalEls.backdrop.hidden !== true) throw new Error('Modal close failed');
const vaGrid = new StrictDomNode('div'); renderVoiceAuditionStrip(vaGrid, metrics, 'all', 1.0);
if (vaGrid.children.length !== 4) throw new Error('Expected 4 speakers');
for (const t of ['3.17%', '4.88%', '5.48%', '4.77%']) if (!vaGrid.textContent.includes(t)) throw new Error('Missing PER ' + t);
renderVoiceAuditionStrip(vaGrid, metrics, 'bn-BD', 1.15); if (vaGrid.children.length !== 2) throw new Error('Expected 2 bn-BD speakers');
const b2Root = new StrictDomNode('div'), b2Cards = new StrictDomNode('div'); renderBenchV2AndRigor(b2Root, b2Cards, metrics, 'all');
for (const t of ['Wilson 95% CI [83.82%, 88.11%]', 'p=0.8203', 'p=0.001', 'PASS']) if (!b2Root.textContent.includes(t)) throw new Error('Bench v2 missing ' + t);
renderBenchV2AndRigor(b2Root, b2Cards, metrics, 'voice');
const axisGrid = b2Root.children.find((c) => c.className === 'bench-axis-grid'); if (!axisGrid || axisGrid.children.length !== 2) throw new Error('Expected 2 voice axes');
const benchRoot = new StrictDomNode('div'); renderFullTelemetryTables(benchRoot, metrics);
for (const t of ['Shobdo v1.0 Four-Modality Edge Platform Telemetry', 'Wild Camera Printed', 'Vashantor', 'Rambler-Bangla']) if (!benchRoot.textContent.includes(t)) throw new Error('Full tables missing ' + t);
console.log(JSON.stringify({ ok: true, modCounts, figureFiles: RESEARCH_FIGURES.map((f) => f.file), figureTitles: RESEARCH_FIGURES.map((f) => f.title), voiceSamples: VOICE_AUDITION_SAMPLES.map((s) => s.src) }));"""
        payload = run_node_json(js, strict_dom=True)
        self.assertTrue(payload["ok"] and len(payload["figureFiles"]) == 17)
        for f in ("v2_bangla_linguistic_anatomy.svg", "v2_pareto_and_multimodal_frontier.svg", "v2_onnx_graph_roofline.svg", "v2_causal_patching_and_act_frontier.svg", "v2_sota_pareto_head_to_head.svg"):
            self.assertIn(f, payload["figureFiles"])
        self.assertIn("9-Class Bengali Linguistic Error Anatomy", payload["figureTitles"])

        for rel, key, check_live in (("causal_interp_v2.json", "causal_interp_v2", False), ("sota_baselines_v1.json", "sota_baselines_v1", True)):
            p = WEB_DIR / "assets" / rel
            self.assertTrue(p.is_file() and p.stat().st_size < 150_000)
            raw = p.read_text(encoding="utf-8"); self.assertNotIn(EM_DASH, raw)
            obj = json.loads(raw); assert_all_numbers_finite(obj, key)
            if check_live:
                self.assertIs(obj.get("dry_run"), False)
        for chart_file in payload["figureFiles"]:
            self.assertTrue((REPO_ROOT / "docs" / "charts" / chart_file).is_file(), f"Missing docs/charts/{chart_file}")
        for sample_src in payload["voiceSamples"]:
            self.assertTrue(sample_src.startswith("./assets/samples/") and (WEB_DIR / sample_src[2:]).is_file())
        self.assertLess(sum(p.stat().st_size for p in WEB_DIR.rglob("*") if p.is_file()), 400_000_000)

    def test_v22_bangla_error_anatomy_web_asset_and_inside_pure_dom_renderer(self) -> None:
        self.assertTrue(ANATOMY_WEB_PATH.is_file() and ANATOMY_WEB_PATH.stat().st_size < 150_000)
        raw_text = ANATOMY_WEB_PATH.read_text(encoding="utf-8"); self.assertNotIn(EM_DASH, raw_text)
        anatomy = json.loads(raw_text); assert_all_numbers_finite(anatomy, "bangla_error_anatomy_v1")

        src_anatomy = json.loads((TELEMETRY_DIR / "bangla_error_anatomy_v1.json").read_text(encoding="utf-8"))
        for k in ("n_pairs", "total_edits", "class_counts", "conjunct_stats"):
            self.assertEqual(anatomy["aggregate"][k], src_anatomy["aggregate"][k])
        for req_split in ("ear_subakko_bd", "ear_indictts_in", "ear_fleurs_bn"):
            self.assertIn(req_split, anatomy["per_split"])
        for req_mod in ("ear", "read", "sense", "voice"):
            self.assertIn(req_mod, anatomy["by_modality"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp); (tmp_root / "web" / "assets").mkdir(parents=True); (tmp_root / "results" / "telemetry").mkdir(parents=True)
            (tmp_root / "results" / "telemetry" / "bangla_error_anatomy_v1.json").write_text((TELEMETRY_DIR / "bangla_error_anatomy_v1.json").read_text(encoding="utf-8"), encoding="utf-8")
            self.assertEqual(sync_web_metrics_v2({}, tmp_root, check_only=False), [])
            synced_tmp = tmp_root / "web" / "assets" / "bangla_error_anatomy_v1.json"
            self.assertTrue(synced_tmp.read_bytes() == ANATOMY_WEB_PATH.read_bytes() and sync_web_metrics_v2({}, tmp_root, check_only=True) == [])
            synced_tmp.write_text('{"tampered": true}\n', encoding="utf-8")
            self.assertTrue(any("bangla_error_anatomy_v1.json" in d for d in sync_web_metrics_v2({}, tmp_root, check_only=True)))

        js = """import fs from 'node:fs';
import { LINGUISTIC_CLASS_ORDER, LINGUISTIC_SPLIT_SPECS, renderLinguisticAnatomy } from './web/src/inside.js';
const anatomy = JSON.parse(fs.readFileSync('./web/assets/bangla_error_anatomy_v1.json', 'utf8'));
if (LINGUISTIC_CLASS_ORDER.length !== 9 || LINGUISTIC_SPLIT_SPECS.length !== 6) throw new Error('Bad linguistic constants');
const summaryEl = new StrictDomNode('div'), barsEl = new StrictDomNode('div'), confEl = new StrictDomNode('div');
for (const spec of LINGUISTIC_SPLIT_SPECS) {
  const res = renderLinguisticAnatomy(summaryEl, barsEl, confEl, anatomy, spec.key);
  if (!res || res.split !== spec.key || !summaryEl.textContent.includes('Conjunct') || !summaryEl.textContent.includes('Non-Conjunct')) throw new Error('Split render failed ' + spec.key);
  for (const cid of LINGUISTIC_CLASS_ORDER) if (!barsEl.textContent.includes(cid)) throw new Error(`Split ${spec.key} missing ${cid}`);
}
renderLinguisticAnatomy(summaryEl, barsEl, confEl, anatomy, 'all');
for (const c of anatomy.aggregate.top_confusions.slice(0, 4)) {
  if (!confEl.textContent.includes(`${c.display_ref} -> ${c.display_hyp}`)) throw new Error('Missing confusion pair');
  if (c.examples && c.examples[0] && !confEl.textContent.includes(c.examples[0])) throw new Error('Missing confusion example');
}
const xss = '<img src=x onerror="window.__lingPwn=1">';
renderLinguisticAnatomy(summaryEl, barsEl, confEl, { ...anatomy, aggregate: { ...anatomy.aggregate, top_confusions: [{ ...anatomy.aggregate.top_confusions[0], examples: [xss] }] } }, 'all');
if (!confEl.textContent.includes(xss)) throw new Error('XSS probe missing');
console.log(JSON.stringify({ ok: true, splits: LINGUISTIC_SPLIT_SPECS.map((s) => s.key) }));"""
        payload = run_node_json(js, strict_dom=True)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["splits"], ["all", "ear_subakko_bd", "ear_indictts_in", "ear_fleurs_bn", "read", "sense"])

    def test_reporting_cli_and_build_report_zero_drift(self) -> None:
        r1 = subprocess.run([sys.executable, "-m", "scripts.reporting.cli", "--target", "all", "--check"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(r1.returncode, 0, f"reporting.cli --target all --check failed:\n{r1.stdout}\n{r1.stderr}")
        r2 = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "build_report.py"), "--check"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0, f"build_report.py --check failed:\n{r2.stdout}\n{r2.stderr}")


if __name__ == "__main__":
    unittest.main()
