"""Tests for scripts/v3/bench_v3_blind_ab.py and upgraded hf_space_static/ Bangla Studio."""
from __future__ import annotations

import ast
import contextlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from tests._helpers import (
    EM_DASH,
    REPO_ROOT,
    assert_all_numbers_finite,
    load_script_module,
    run_node_check,
    run_node_json,
    strict_json_loads,
)

BENCH_AB_PATH = REPO_ROOT / "scripts" / "v3" / "bench_v3_blind_ab.py"
STATIC_DIR = REPO_ROOT / "hf_space_static"
STATIC_DESIGN = STATIC_DIR / "DESIGN.md"
STATIC_HTML = STATIC_DIR / "index.html"
STATIC_JS = STATIC_DIR / "app.js"
STATIC_CSS = STATIC_DIR / "style.css"
STATIC_README = STATIC_DIR / "README.md"


class TestBenchV3BlindAB(unittest.TestCase):
    def test_help_and_lazy_huggingface_hub_import(self) -> None:
        src = BENCH_AB_PATH.read_text(encoding="utf-8")
        self.assertNotIn(EM_DASH, src)

        tree = ast.parse(src, filename=str(BENCH_AB_PATH))
        top_level_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_imports.add(node.module.split(".")[0])
        self.assertNotIn("huggingface_hub", top_level_imports)

        proc = subprocess.run(
            [sys.executable, str(BENCH_AB_PATH), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--dry-run", proc.stdout)
        self.assertIn("--fetch-hf", proc.stdout)
        self.assertIn("--out-json", proc.stdout)
        self.assertIn("--out-md", proc.stdout)

    def test_dry_run_outputs_strict_finite_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            empty_results = tmp / "results_v3"
            empty_results.mkdir(parents=True, exist_ok=True)
            tsv_path = tmp / "v3_results.tsv"
            tsv_path.write_text(
                "exp_id\ttrack\tstep\tprimary_metric\tprimary_val\tstatus\tdescription\n"
                "V3-ASR-001\tasr\t710\tfleurs_wer_pct\t52.15\tKEEP\tFlagship LoRA\n"
                "V3-MOB-001\tasr_mobile\t500\tfleurs_wer_pct\t58.60\tKEEP\tMobile whisper-small\n",
                encoding="utf-8",
            )
            out_json = tmp / "blind_ab.json"
            out_md = tmp / "blind_ab.md"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(BENCH_AB_PATH),
                    "--dry-run",
                    "--results-dir",
                    str(empty_results),
                    "--tsv-path",
                    str(tsv_path),
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            raw_json = out_json.read_text(encoding="utf-8")
            raw_md = out_md.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, raw_json)
            self.assertNotIn(EM_DASH, raw_md)
            for bad in ("NaN", "Infinity", "undefined"):
                self.assertNotIn(bad, raw_json)
                self.assertNotIn(bad, raw_md)

            parsed = strict_json_loads(raw_json, require_dict=True)
            assert_all_numbers_finite(parsed)
            self.assertEqual(parsed["mode"], "dry_run")
            self.assertEqual(parsed["autoresearch_v3_tsv"]["row_count"], 2)

            splits = parsed["asr_blind_ab"]["splits"]
            self.assertEqual(len(splits), 5)
            expected_splits = [
                "fleurs_bn_test",
                "subakko_bd_test",
                "subakko_noisy_5db",
                "ben10_dialect_test",
                "commonvoice_bn_test",
            ]
            self.assertEqual([row["split"] for row in splits], expected_splits)
            for row in splits:
                self.assertIsNotNone(row["base_flagship_wer_pct"])
                self.assertIsNotNone(row["mobile_wer_pct"])
                self.assertIsNotNone(row["flagship_wer_pct"])
                self.assertLess(row["flagship_wer_pct"], row["base_flagship_wer_pct"])
                self.assertLess(row["mobile_wer_pct"], row["base_mobile_wer_pct"])

            self.assertGreater(parsed["doc_progression"]["composite_score"]["delta_best_vs_base"], 0.5)
            self.assertLess(parsed["tts_progression"]["metrics"]["roundtrip_cer_pct"]["delta_best_vs_base_pp"], 0.0)

            mob_slots = parsed["mobile_offline_footprint"]["asr_mobile"]["slots"]
            self.assertEqual([s["slot"] for s in mob_slots], ["gguf_q4_k", "gguf_q5_0", "gguf_q8_0", "ct2_int8", "onnx_int8"])
            self.assertTrue(all(s["status"] == "live" for s in mob_slots))

            for tok in (
                "fleurs_bn_test",
                "subakko_bd_test",
                "subakko_noisy_5db",
                "ben10_dialect_test",
                "commonvoice_bn_test",
                "Shobdo-ASR-v3-Mobile",
                "Shobdo-ASR-v3 Flagship",
                "Shobdo-Doc-v3",
                "Shobdo-TTS-v3",
                "CTranslate2",
                "ONNX",
            ):
                self.assertIn(tok, raw_md)

    def test_parse_helpers_and_mocked_fetch_hf(self) -> None:
        mod = load_script_module(BENCH_AB_PATH, "shobdo_test_bench_v3_blind_ab")

        self.assertIsNone(mod.finite_float(None))
        self.assertIsNone(mod.finite_float(True))
        self.assertIsNone(mod.finite_float(float("nan")))
        self.assertIsNone(mod.finite_float(float("inf")))
        self.assertEqual(mod.finite_float("42.5"), 42.5)
        with self.assertRaises(ValueError):
            mod.sanitize_finite({"x": float("nan")})
        with self.assertRaises(ValueError):
            mod.sanitize_finite([float("inf")])

        self.assertEqual(mod.parse_int("12"), 12)
        self.assertEqual(mod.parse_int(True, -1), -1)
        self.assertEqual(mod.parse_epoch("epoch_0_baseline"), 0.0)
        self.assertGreater(mod.parse_epoch("e1_s250"), 0.0)
        self.assertAlmostEqual(mod.parse_epoch(0.352), 0.352, places=3)

        doc_score = mod.doc_composite_score({
            "bn_htrd_real_test": {"cer_pct": 71.73},
            "porcha_table_test": {"cell_f1": 0.7682},
            "bd_prescription_test": {"brand_f1": 1.0, "dosage_f1": 0.7822},
        })
        self.assertAlmostEqual(doc_score, 0.8159, places=3)

        pending_exp = mod.parse_offline_exports_snapshot(None, repo_id="muhib-karim/shobdo-v3-asr-mobile")
        self.assertEqual(pending_exp["status"], "pending")
        self.assertEqual(len(pending_exp["slots"]), 5)
        self.assertTrue(all(s["status"] == "pending" for s in pending_exp["slots"]))

        fixtures = mod.build_dry_run_fixtures()
        live_exp = mod.parse_offline_exports_snapshot(fixtures["asr_mobile_offline"], repo_id="muhib-karim/shobdo-v3-asr-mobile")
        self.assertEqual(live_exp["status"], "live")
        self.assertEqual(live_exp["artifact_count"], 5)
        self.assertGreater(live_exp["total_mb"], 500.0)

        self.assertEqual(mod.parse_v3_results_tsv(REPO_ROOT / "nonexistent_v3_results.tsv"), [])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dl_dir = tmp / "dl"
            dl_dir.mkdir(parents=True, exist_ok=True)
            res_dir = tmp / "fetched"
            out_json = tmp / "fetched_ab.json"
            out_md = tmp / "fetched_ab.md"

            remote = {
                ("muhib-karim/shobdo-v3-asr", "eval_metrics.json"): fixtures["asr"],
                ("muhib-karim/shobdo-v3-asr", "offline_exports.json"): fixtures["asr_offline"],
                ("muhib-karim/shobdo-v3-asr-mobile", "eval_metrics.json"): fixtures["asr_mobile"],
                ("muhib-karim/shobdo-v3-asr-mobile", "offline_exports.json"): fixtures["asr_mobile_offline"],
                ("muhib-karim/shobdo-v3-doc", "eval_metrics.json"): fixtures["doc"],
                ("muhib-karim/shobdo-v3-tts", "eval_metrics.json"): fixtures["tts"],
            }

            def _fake_hf_dl(repo_id: str, filename: str, **_kw):
                fp = dl_dir / f"{repo_id.replace('/', '__')}__{filename}"
                fp.write_text(json.dumps(remote[(repo_id, filename)]), encoding="utf-8")
                return str(fp)

            hf_stub = types.ModuleType("huggingface_hub")
            hf_stub.hf_hub_download = _fake_hf_dl

            with (
                mock.patch.dict(sys.modules, {"huggingface_hub": hf_stub}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = mod.main([
                    "--fetch-hf",
                    "--results-dir",
                    str(res_dir),
                    "--tsv-path",
                    str(tmp / "missing.tsv"),
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ])
            self.assertEqual(rc, 0)
            fetched_report = strict_json_loads(out_json.read_text(encoding="utf-8"), require_dict=True)
            assert_all_numbers_finite(fetched_report)
            self.assertEqual(fetched_report["mode"], "fetch_hf")
            self.assertEqual(fetched_report["sources"]["asr"], "hf_hub")
            self.assertEqual(fetched_report["sources"]["asr_mobile_offline"], "hf_hub")


class TestHfSpaceStaticUpgrades(unittest.TestCase):
    def test_strict_csp_zero_em_dash_and_dom_contracts(self) -> None:
        self.assertTrue(STATIC_DESIGN.is_file(), "Missing hf_space_static/DESIGN.md")
        for path in (STATIC_DESIGN, STATIC_HTML, STATIC_JS, STATIC_CSS, STATIC_README, BENCH_AB_PATH, Path(__file__)):
            txt = path.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, txt, f"Unicode em-dash found in {path}")

        self.assertEqual(run_node_check(STATIC_JS).returncode, 0)

        design_src = STATIC_DESIGN.read_text(encoding="utf-8")
        html_src = STATIC_HTML.read_text(encoding="utf-8")
        js_src = STATIC_JS.read_text(encoding="utf-8")
        css_src = STATIC_CSS.read_text(encoding="utf-8")

        for tok in ("#FAF7F0", "#B8292F", "#0D664E", "@container", "44", "popover"):
            self.assertIn(tok, design_src)

        self.assertIn('http-equiv="Content-Security-Policy"', html_src)
        self.assertNotIn("style=", html_src)
        self.assertIsNone(re.search(r"\son[a-z]+\s*=", html_src, re.IGNORECASE))
        self.assertIsNone(re.search(r"<script\b(?![^>]*\bsrc=)[^>]*>", html_src, re.IGNORECASE))

        for tok in ("viewport-fit=cover", "v3-menu-btn", "v3-site-menu", 'popover="auto"', "alpona-frieze", "334 DGDA", "Zero-WER Offline"):
            self.assertIn(tok, html_src)

        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "Function("):
            self.assertNotIn(bad, js_src)

        self.assertNotIn("transition: all", css_src)
        self.assertNotIn("transition:all", css_src)
        self.assertIsNone(re.search(r"overflow-x\s*:\s*(?:hidden|clip)", css_src, re.IGNORECASE))
        for tok in ("@container", "data-label", "pointer: coarse", "scroll-padding-top", "anchor(--menu-button"):
            self.assertIn(tok, css_src)

        expected_ids = (
            "v3-refresh-hf-btn",
            "v3-hf-status",
            "v3-exports-badge",
            "v3-exports-matrix-mount",
            "v3-exports-mount",
            "v3-futo-toggle-btn",
            "v3-futo-quick-panel",
            "v3-futo-artifact-status",
            "v3-copy-futo-url-btn",
            "v3-guide-status",
            "v3-guide-steps",
            "v3-guide-cmd-label",
            "v3-copy-guide-cmd-btn",
            "v3-guide-cmd",
            "v3-dictation-badge",
            "v3-dictation-input",
            "v3-dictation-run-btn",
            "v3-dictation-clear-btn",
            "v3-dictation-copy-btn",
            "v3-dictation-output",
            "v3-dictation-stats",
            "v3-frontier-badge",
            "v3-frontier-mount",
            "v3-hf-cards",
            "v3-hf-table-mount",
            "v3-hf-details-mount",
            "v3-med-brand",
            "v3-dgda-brands",
            "v3-med-dosage",
            "v3-med-timing",
            "v3-med-duration",
            "v3-rx-table-mount",
            "v3-rx-spoken",
            "v3-rx-audio-status",
            "v3-tts-epoch",
            "v3-tts-sample",
            "v3-tts-audio",
            "v3-tts-showcase-meta",
            "v3-rx-json",
            "v3-porcha-meta",
            "v3-porcha-table-mount",
            "v3-porcha-csv",
        )
        for dom_id in expected_ids:
            self.assertIn(f'id="{dom_id}"', html_src)

    def test_node_runtime_postprocess_dictation_and_strict_dom_panels(self) -> None:
        node_script = """
import {
  V3_HF_REPOS,
  ASR_SPLIT_SPECS,
  TTS_SHOWCASE_SAMPLES,
  OFFLINE_MATRIX_SLOTS,
  DICTATION_PLAYGROUND_PRESETS,
  docCompositeScore,
  parseHfMetricsSnapshot,
  resolveTtsSampleUrls,
  renderBenchmarkGrid,
  buildFrontierMilestones,
  renderAutoresearchFrontierPanel,
  parseOfflineExportsSnapshot,
  buildOfflineMatrixRows,
  renderOfflineExportsPanel,
  renderOfflineMatrix,
  postprocessDictationPreview,
  analyzeDictationPostprocess,
  verifyAndGroundMedicine,
  buildPlainBanglaPrescription,
  renderPrescriptionPanel,
  porchaPresetToCsv,
  renderPorchaPanel,
  PORCHA_PRESETS,
  makeDomTable,
  initResponsiveNav,
} from './hf_space_static/app.js';

if (ASR_SPLIT_SPECS.length !== 5) throw new Error('Expected 5 ASR splits');
if (TTS_SHOWCASE_SAMPLES.length !== 6) throw new Error('Expected 6 TTS samples');
if (OFFLINE_MATRIX_SLOTS.length !== 5) throw new Error('Expected 5 offline matrix slots');
if (DICTATION_PLAYGROUND_PRESETS.length < 3) throw new Error('Expected >=3 dictation presets');

// 1. Test postprocessDictationPreview (NFC + spoken Bangla punctuation + Whisper loop dedup)
const p1 = postprocessDictationPreview('হ্যালো কমা আমি বাংলায় কথা বলছি দাঁড়ি নতুন লাইন আপনি কেমন আছেন প্রশ্নবোধক নতুন লাইন ভালো আছি পূর্ণচ্ছেদ');
if (p1 !== 'হ্যালো, আমি বাংলায় কথা বলছি।\\nআপনি কেমন আছেন?\\nভালো আছি।') {
  throw new Error('Unexpected spoken punctuation output: ' + JSON.stringify(p1));
}

const p2 = postprocessDictationPreview('আমি দাঁ\\u09a1\\u09bcি\\u09dfে আছি দাঁ\\u09a1\\u09bcি দাম কমানো দরকার কমা ঠিক আছে দাড়ি');
if (p2 !== 'আমি দাঁড়িয়ে আছি। দাম কমানো দরকার, ঠিক আছে।') {
  throw new Error('Word boundary / nukta composition failed: ' + JSON.stringify(p2));
}

const p3 = postprocessDictationPreview('আজ বৃষ্টি হচ্ছে আজ বৃষ্টি হচ্ছে আজ বৃষ্টি হচ্ছে দাঁড়ি ধন্যবাদ ধন্যবাদ ধন্যবাদ দাঁড়ি');
if (p3 !== 'আজ বৃষ্টি হচ্ছে। ধন্যবাদ।') {
  throw new Error('Repetition loop dedup failed: ' + JSON.stringify(p3));
}

const p4 = postprocessDictationPreview('ধীরে ধীরে কথা বলুন দাঁড়ি');
if (p4 !== 'ধীরে ধীরে কথা বলুন।') {
  throw new Error('Legitimate 2-word Bangla reduplication was broken: ' + JSON.stringify(p4));
}

const p5 = postprocessDictationPreview('ভালো আছি। ভালো আছি।');
if (p5 !== 'ভালো আছি।') {
  throw new Error('Sentence loop dedup failed: ' + JSON.stringify(p5));
}

const analysis = analyzeDictationPostprocess('আমা\\u09b0 ব\\u09be\\u09a1\\u09bc\\u09bf ঢ\\u09beক\\u09be\\u09af\\u09bc দ\\u09be\\u09a1\\u09bc\\u09bf');
if (analysis.output !== 'আমার বাড়ি ঢাকায়।' || !analysis.nfcChanged || analysis.punctReplacements !== 1) {
  throw new Error('Unexpected analysis: ' + JSON.stringify(analysis));
}
if (postprocessDictationPreview('') !== '' || postprocessDictationPreview(null) !== '') {
  throw new Error('Empty input handling failed');
}

// 2. Test Autoresearch Live Frontier Panel + Benchmark Grid (live + offline fallback)
const asrBase = {
  fleurs_bn_test: { wer_pct: 90.23, cer_pct: 55.62, n: 100 },
  subakko_bd_test: { wer_pct: 95.45, cer_pct: 60.68, n: 100 },
  subakko_noisy_5db: { wer_pct: 101.37, cer_pct: 68.28, n: 100 },
  ben10_dialect_test: { wer_pct: 112.40, cer_pct: 81.15, n: 100 },
  commonvoice_bn_test: { wer_pct: 88.90, cer_pct: 44.80, n: 100 },
};
const asrBest = {
  fleurs_bn_test: { wer_pct: 52.15, cer_pct: 33.08, n: 100 },
  subakko_bd_test: { wer_pct: 51.52, cer_pct: 37.04, n: 100 },
  subakko_noisy_5db: { wer_pct: 64.13, cer_pct: 42.99, n: 100 },
  ben10_dialect_test: { wer_pct: 91.34, cer_pct: 70.12, n: 100 },
  commonvoice_bn_test: { wer_pct: 44.57, cer_pct: 14.71, n: 100 },
};
const mobBest = {
  fleurs_bn_test: { wer_pct: 58.60, cer_pct: 35.10, n: 100 },
  subakko_bd_test: { wer_pct: 56.40, cer_pct: 38.20, n: 100 },
  subakko_noisy_5db: { wer_pct: 68.70, cer_pct: 44.60, n: 100 },
  ben10_dialect_test: { wer_pct: 91.20, cer_pct: 67.40, n: 100 },
  commonvoice_bn_test: { wer_pct: 51.80, cer_pct: 17.90, n: 100 },
};

const asrSnap = parseHfMetricsSnapshot('asr', V3_HF_REPOS.asr, {
  base_model: 'openai/whisper-large-v3-turbo',
  step: 710,
  latest: { step: 710, metrics: asrBest },
  history: [{ step: 0, metrics: asrBase }, { step: 710, metrics: asrBest }],
});
const mobSnap = parseHfMetricsSnapshot('asr_mobile', V3_HF_REPOS.asr_mobile, {
  base_model: 'openai/whisper-small',
  step: 500,
  latest: { step: 500, metrics: mobBest },
  history: [{ step: 0, metrics: asrBase }, { step: 500, metrics: mobBest }],
});
const docSnap = parseHfMetricsSnapshot('doc', V3_HF_REPOS.doc, {
  base_model: 'Qwen/Qwen3-VL-4B-Instruct',
  step: 450,
  latest: { step: 450, metrics: { bn_htrd_real_test: { cer_pct: 72.88, wer_pct: 91.40 }, porcha_table_test: { cer_pct: 1.39, cell_f1: 0.8569 }, bd_prescription_test: { json_valid_pct: 100.0, brand_f1: 1.0, dosage_f1: 0.9422 } } },
  history: [{ step: 0, metrics: { bn_htrd_real_test: { cer_pct: 79.65, wer_pct: 98.27 }, porcha_table_test: { cer_pct: 46.98, cell_f1: 0.1442 }, bd_prescription_test: { json_valid_pct: 40.0, brand_f1: 0.3778, dosage_f1: 0.1333 } } }, { step: 450, metrics: { bn_htrd_real_test: { cer_pct: 72.88, wer_pct: 91.40 }, porcha_table_test: { cer_pct: 1.39, cell_f1: 0.8569 }, bd_prescription_test: { json_valid_pct: 100.0, brand_f1: 1.0, dosage_f1: 0.9422 } } }],
});
const ttsSnap = parseHfMetricsSnapshot('tts', V3_HF_REPOS.tts, {
  base_model: 'Qwen/Qwen3-TTS-12Hz-0.6B-Base',
  epoch: 'epoch_1',
  latest: { epoch: 1, metrics: { roundtrip_wer_pct: 82.35, roundtrip_cer_pct: 43.51, shobdo_asr_wer_pct: 44.71, shobdo_asr_cer_pct: 31.75 } },
  history: [{ epoch: 0, metrics: { roundtrip_wer_pct: 91.76, roundtrip_cer_pct: 60.41, shobdo_asr_wer_pct: 71.76, shobdo_asr_cer_pct: 39.59 } }, { epoch: 1, metrics: { roundtrip_wer_pct: 82.35, roundtrip_cer_pct: 43.51, shobdo_asr_wer_pct: 44.71, shobdo_asr_cer_pct: 31.75 } }],
});

const frontierHost = new StrictDomNode('div');
const frontierBadge = new StrictDomNode('span');
renderAutoresearchFrontierPanel(frontierHost, frontierBadge, [asrSnap, mobSnap, docSnap, ttsSnap], 'all');
const frontierTxt = frontierBadge.textContent + ' ' + frontierHost.textContent;
assertCleanText('FrontierLive', frontierTxt);
for (const tok of ['4 / 4 Live HF Tracks', '52.15%', '58.60%', '0.8769', '43.51%', '-6.45 pp']) {
  if (!frontierTxt.includes(tok)) throw new Error('Missing frontier token: ' + tok);
}

const offlineSnaps = [
  parseHfMetricsSnapshot('asr', V3_HF_REPOS.asr, null, 'offline'),
  parseHfMetricsSnapshot('asr_mobile', V3_HF_REPOS.asr_mobile, null, 'offline'),
  parseHfMetricsSnapshot('doc', V3_HF_REPOS.doc, null, 'offline'),
  parseHfMetricsSnapshot('tts', V3_HF_REPOS.tts, null, 'offline'),
];
renderAutoresearchFrontierPanel(frontierHost, frontierBadge, offlineSnaps, 'all');
assertCleanText('FrontierOffline', frontierBadge.textContent + ' ' + frontierHost.textContent);
if (!frontierHost.textContent.includes('Awaiting live HF checkpoint')) {
  throw new Error('Expected offline frontier fallback message');
}

// 3. Test Offline Download Matrix + Pending Fallback
const mobExp = parseOfflineExportsSnapshot('asr_mobile', V3_HF_REPOS.asr_mobile, {
  hf_repo: 'muhib-karim/shobdo-v3-asr-mobile',
  artifacts: [
    { rel_path: 'gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin', format: 'ggml', quant: 'q4_k', mb: 150.0, sha256: 'abc123def4560001' },
    { rel_path: 'gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin', format: 'ggml', quant: 'q5_0', mb: 180.0, sha256: 'abc123def4560002' },
    { rel_path: 'gguf/ggml-shobdo-asr-v3-mobile-q8_0.bin', format: 'ggml', quant: 'q8_0', mb: 270.0, sha256: 'abc123def4560003' },
    { rel_path: 'ct2-int8/model.bin', format: 'ctranslate2', quant: 'int8', mb: 250.0, sha256: 'abc123def4560004' },
    { rel_path: 'onnx-int8/encoder_model_quantized.onnx', format: 'onnx', quant: 'int8', mb: 260.0, sha256: 'abc123def4560005' },
  ],
});
const flagPendingExp = parseOfflineExportsSnapshot('asr', V3_HF_REPOS.asr, null, 'HTTP 404');
const matrixHost = new StrictDomNode('div');
const exportsHost = new StrictDomNode('div');
const exportsBadge = new StrictDomNode('span');
renderOfflineMatrix(matrixHost, [mobExp, flagPendingExp]);
renderOfflineExportsPanel(exportsHost, exportsBadge, [mobExp, flagPendingExp]);
const matrixTxt = matrixHost.textContent + ' ' + exportsHost.textContent;
assertCleanText('OfflineMatrix', matrixTxt);
for (const tok of ['ggml-shobdo-asr-v3-mobile-q5_0.bin', '180.0 MB', 'sha256:abc123def456', 'Pending export on Colab']) {
  if (!matrixTxt.includes(tok)) throw new Error('Missing matrix token: ' + tok);
}

// 4. Smoke-check existing Rx & Porcha & BenchmarkGrid exports
const cardsHost = new StrictDomNode('div');
const tableHost = new StrictDomNode('div');
const detailsHost = new StrictDomNode('div');
renderBenchmarkGrid(cardsHost, tableHost, [asrSnap, mobSnap, docSnap, ttsSnap], detailsHost);
assertCleanText('BenchmarkGrid', cardsHost.textContent + ' ' + tableHost.textContent + ' ' + detailsHost.textContent);

const rxRes = buildPlainBanglaPrescription([{ brand: 'Napa', dosage: '1+0+1', timing: 'খাওয়ার পর', duration: '৫ দিন' }]);
if (!rxRes.medicines[0].dgda_matched || !rxRes.spoken_bangla.includes('Paracetamol')) {
  throw new Error('DGDA Rx grounding failed');
}
const csvOut = porchaPresetToCsv(PORCHA_PRESETS[0]);
if (!csvOut.includes('দাগ নং')) throw new Error('Porcha CSV failed');

// 5. Verify responsive table data-label, tabindex, role=region, and initResponsiveNav behavior
if (typeof initResponsiveNav !== 'function' || initResponsiveNav() !== null) {
  throw new Error('initResponsiveNav should return null cleanly without full browser DOM');
}

function makeMockClassList(node) {
  const set = new Set();
  return {
    add: (...cls) => { for (const c of cls) set.add(c); node.className = [...set].join(' '); },
    remove: (...cls) => { for (const c of cls) set.delete(c); node.className = [...set].join(' '); },
    contains: (c) => set.has(c),
    toggle: (c) => { if (set.has(c)) { set.delete(c); } else { set.add(c); } node.className = [...set].join(' '); return set.has(c); },
  };
}
const mockHeader = new StrictDomNode('header');
mockHeader.classList = makeMockClassList(mockHeader);
const mockInner = new StrictDomNode('div');
mockInner.clientWidth = 360;
mockInner.scrollWidth = 720;
const mockBtn = new StrictDomNode('button');
mockBtn.setAttribute('aria-expanded', 'false');
const mockMenu = new StrictDomNode('ul');
mockMenu.classList = makeMockClassList(mockMenu);
mockMenu.setAttribute('popover', 'auto');
mockMenu.hasAttribute = (k) => Object.prototype.hasOwnProperty.call(mockMenu.attrs, k);
mockMenu.removeAttribute = (k) => { delete mockMenu.attrs[k]; };
const mockLink1 = new StrictDomNode('a');
mockLink1.setAttribute('href', '#dictation');
mockLink1.closest = (sel) => (sel === 'a' ? mockLink1 : null);
mockLink1.removeAttribute = (k) => { delete mockLink1.attrs[k]; };
const mockLink2 = new StrictDomNode('a');
mockLink2.setAttribute('href', '#benchmarks');
mockLink2.closest = (sel) => (sel === 'a' ? mockLink2 : null);
mockLink2.removeAttribute = (k) => { delete mockLink2.attrs[k]; };
mockMenu.querySelectorAll = () => [mockLink1, mockLink2];
mockHeader.querySelector = (sel) => (sel === '.header-inner' ? mockInner : null);
mockHeader.getBoundingClientRect = () => ({ width: mockInner.clientWidth });
mockMenu.contains = (t) => t === mockMenu || t === mockLink1 || t === mockLink2;
mockBtn.contains = (t) => t === mockBtn;

const prevQ = document.querySelector;
const prevQAll = document.querySelectorAll;
const prevById = document.getElementById;
const prevAddDoc = document.addEventListener;
const docListeners = {};
document.querySelector = (sel) => (sel === '.site-header' ? mockHeader : null);
document.querySelectorAll = () => [];
document.getElementById = (id) => (id === 'v3-menu-btn' ? mockBtn : id === 'v3-site-menu' ? mockMenu : null);
document.addEventListener = (evt, fn) => { (docListeners[evt] ||= []).push(fn); };

const navCtrl = initResponsiveNav();
if (!navCtrl || mockHeader.classList.contains('is-wide') || mockMenu.getAttribute('popover') !== 'auto') {
  throw new Error('Expected narrow popover mode at 360px');
}
mockBtn.click();
if (!mockMenu.classList.contains('is-open') || mockBtn.getAttribute('aria-expanded') !== 'true') {
  throw new Error('Fallback click should open menu and set aria-expanded=true');
}
mockMenu.dispatchEvent('click', { target: mockLink2 });
if (mockMenu.classList.contains('is-open') || mockBtn.getAttribute('aria-expanded') !== 'false') {
  throw new Error('Clicking nav link in narrow mode should close menu');
}
if (mockLink2.getAttribute('aria-current') !== 'page' || mockLink1.getAttribute('aria-current') !== null) {
  throw new Error('Clicking nav link should update aria-current=page');
}
mockMenu.dispatchEvent('toggle', { newState: 'open' });
if (mockBtn.getAttribute('aria-expanded') !== 'true') {
  throw new Error('toggle event should sync aria-expanded');
}
mockInner.clientWidth = 1200;
mockInner.scrollWidth = 720;
navCtrl.updateLayout(true);
if (!mockHeader.classList.contains('is-wide') || mockMenu.getAttribute('popover') !== null || mockBtn.getAttribute('aria-expanded') !== 'false') {
  throw new Error('Expected wide inline nav mode at 1200px');
}
document.querySelector = prevQ;
document.querySelectorAll = prevQAll;
document.getElementById = prevById;
document.addEventListener = prevAddDoc;

const customRow = document.createElement('tr');
const tdA = document.createElement('td');
tdA.textContent = 'Shobdo-ASR-v3-Mobile';
const tdB = document.createElement('td');
tdB.textContent = '58.60%';
customRow.append(tdA, tdB);
const customWrap = makeDomTable(['Model', 'FLEURS WER'], [customRow], 'Custom Test Table');
if (customWrap.tabIndex !== 0 || customWrap.getAttribute('tabindex') !== '0') {
  throw new Error('table-wrap missing tabIndex=0');
}
if (customWrap.getAttribute('role') !== 'region' || customWrap.getAttribute('aria-label') !== 'Custom Test Table') {
  throw new Error('table-wrap missing accessible region attributes');
}
const customTds = customWrap.findAll((n) => n.tagName === 'TD');
if (customTds.length !== 2 || customTds[0].getAttribute('data-label') !== 'Model' || customTds[1].getAttribute('data-label') !== 'FLEURS WER') {
  throw new Error('makeDomTable did not populate data-label attributes');
}
const matrixWraps = matrixHost.findAll((n) => n.className && n.className.includes('table-wrap'));
if (!matrixWraps.length || matrixWraps[0].getAttribute('role') !== 'region' || matrixWraps[0].tabIndex !== 0) {
  throw new Error('Offline matrix table-wrap missing region/tabIndex');
}
const matrixTds = matrixHost.findAll((n) => n.tagName === 'TD');
if (!matrixTds.length || !matrixTds.every((td) => Boolean(td.getAttribute('data-label')))) {
  throw new Error('Offline matrix <td> cells missing data-label');
}

console.log(JSON.stringify({ ok: true, milestones: buildFrontierMilestones([asrSnap, mobSnap, docSnap, ttsSnap]).liveCount, matrixRows: buildOfflineMatrixRows([mobExp, flagPendingExp]).length }));
"""
        out = run_node_json(node_script, strict_dom=True)
        self.assertEqual(out, {"ok": True, "milestones": 4, "matrixRows": 5})


if __name__ == "__main__":
    unittest.main()
