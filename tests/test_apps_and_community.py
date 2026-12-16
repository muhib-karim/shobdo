"""Tests for Task 16: 5 offline Bangla apps, 2 MV3 extensions, 4 examples, 6 notebooks, Docs Portal v2, and community governance."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import tempfile

from tests._helpers import EM_DASH, REPO_ROOT


def test_five_turnkey_offline_web_apps_and_js_syntax():
    for html_name in ("dialect-translator.html", "narrator.html", "ime-sandbox.html", "a11y-reader.html", "voice-typing.html"):
        txt = (REPO_ROOT / "web" / "apps" / html_name).read_text(encoding="utf-8")
        assert EM_DASH not in txt and "transition: all" not in txt and "Content-Security-Policy" in txt
    for js_name in ("dialect_translator.js", "narrator.js", "voice_typing.js"):
        jp = REPO_ROOT / "web" / "src" / "apps" / js_name
        assert jp.is_file() and EM_DASH not in jp.read_text(encoding="utf-8")
        res = subprocess.run(["node", "--check", str(jp)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


def test_mv3_browser_extensions_offline_and_valid():
    ime_dir, a11y_dir = REPO_ROOT / "extensions" / "shobdo-ime", REPO_ROOT / "extensions" / "shobdo-a11y"
    unsafe = (r"\.innerHTML\b", r"\.outerHTML\b", r"\beval\s*\(", r"\bnew\s+Function\s*\(", r"\bFunction\s*\(", r"\bdocument\.write\s*\(")
    inline_h, inline_s = re.compile(r"\bon[a-z]+\s*=", re.IGNORECASE), re.compile(r"<script\b(?![^>]*\bsrc=)[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
    url_re = re.compile(r"https?://[^\s\"'`<>)]+")
    for d, files in ((ime_dir, ("manifest.json", "background.js", "content.js", "offscreen.html", "popup.html", "popup.js", "README.md")),
                     (a11y_dir, ("manifest.json", "reader_content.js", "sidepanel.html", "sidepanel.js", "README.md"))):
        for fn in files:
            p = d / fn
            txt = p.read_text(encoding="utf-8")
            assert EM_DASH not in txt and "Ear v1.2" not in txt and "Read v2.0" not in txt
            if p.suffix in (".js", ".html"):
                assert not any(re.search(pat, txt) for pat in unsafe)
            if p.suffix == ".html":
                assert not inline_h.search(txt) and not inline_s.search(txt)
            if p.suffix == ".js":
                assert all(u.startswith("http://127.0.0.1:8080") for u in url_re.findall(txt))
        mf = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        assert mf["manifest_version"] == 3 and mf["version"] == "1.0.0" and not mf.get("host_permissions")
        readme = (d / "README.md").read_text(encoding="utf-8")
        for tok in ("/v1/health", "/v1/models", "Ear v1.3", "10.90%", "9.49%", "shobdo-ear-lm-v1.json", "Read v2.1", "2.02%", "7.33%", "154.6 ms/page", "CalibratedRepairGuard"):
            assert tok in readme
        for js in sorted(d.glob("*.js")):
            assert subprocess.run(["node", "--check", str(js)], capture_output=True, text=True).returncode == 0
    node_smoke = """import fs from 'node:fs'; import vm from 'node:vm';
let a11yListener = null;
const a11yCtx = { chrome: { runtime: { onMessage: { addListener: (fn) => { a11yListener = fn; } } } },
  window: { getSelection: () => '\\u202eবা\\u09a1\\u09bcি\\u202c \\ufeffর\\u200d\\u09cdযাব\\u200b' },
  document: { querySelectorAll: () => [{ textContent: '\\u2066আমি বাংলা\\u09af\\u09bc গান গাই\\u2069' }, { textContent: 'English only' }] } };
vm.runInNewContext(fs.readFileSync('extensions/shobdo-a11y/reader_content.js', 'utf8'), a11yCtx);
let a11yResp = null; a11yListener({ type: 'SHOBDO_A11Y_EXTRACT' }, {}, (r) => { a11yResp = r; });
if (!a11yResp || a11yResp.selection !== 'বা\\u09dcি র\\u200d\\u09cdযাব' || a11yResp.paragraphs.length !== 1 || a11yResp.paragraphs[0] !== 'আমি বাংলা\\u09df গান গাই') process.exit(1);
let imeListener = null; const store = {}, calls = [];
const imeCtx = {
  chrome: { runtime: { onMessage: { addListener: (fn) => { imeListener = fn; } } },
    storage: { local: { get: (_k, cb) => cb({ ...store }), set: (obj, cb) => { Object.assign(store, obj); if (cb) cb(); } } } },
  fetch: async (url, init) => {
    calls.push(String(url));
    if (String(url).endsWith('/v1/health')) return { ok: true, status: 200, json: async () => ({ status: 'ok', version: '1.0.0', loaded_modalities: ['sense'] }) };
    if (String(url).endsWith('/v1/models')) return { ok: true, status: 200, json: async () => ({ object: 'list', data: [{ id: 'shobdo-sense' }] }) };
    return { ok: true, status: 200, json: async () => ({ output: JSON.parse(init.body).mode === '<fix>' ? '<fix> leaked tag' : 'বাংলা\\u09df' }) };
  } };
vm.runInNewContext(fs.readFileSync('extensions/shobdo-ime/background.js', 'utf8'), imeCtx);
const hr = await new Promise((resolve) => imeListener({ type: 'SHOBDO_IME_HEALTH' }, {}, resolve));
if (!hr?.ok || !calls.includes('http://127.0.0.1:8080/v1/health') || !calls.includes('http://127.0.0.1:8080/v1/models')) process.exit(3);
const fr = await new Promise((resolve) => imeListener({ type: 'SHOBDO_IME_TRANSLITERATE', mode: '<fix>', text: 'আমি বাংলা\\u09af\\u09bc গান গাই' }, {}, resolve));
if (!fr?.ok || fr.guard_reason !== 'spurious_script_switch' || fr.output !== 'আমি বাংলা\\u09df গান গাই') process.exit(4);
console.log('EXT_SMOKE_OK');"""
    smoke = subprocess.run(["node", "--input-type=module", "-e", node_smoke], cwd=REPO_ROOT, capture_output=True, text=True)
    assert smoke.returncode == 0 and "EXT_SMOKE_OK" in smoke.stdout, smoke.stderr + smoke.stdout


def test_four_new_python_examples_and_six_clean_notebooks():
    for ex in ("live_dialect_translator.py", "pdf_to_audiobook.py", "desktop_a11y_clipboard_tts.py", "voice_typing_dictation.py"):
        ast.parse((REPO_ROOT / "examples" / ex).read_text(encoding="utf-8"), filename=ex)
    nbs = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nbs) >= 6
    for p in nbs:
        raw = p.read_text(encoding="utf-8")
        assert EM_DASH not in raw and "/home/ubuntu" not in raw
        nb = json.loads(raw)
        assert nb.get("nbformat") == 4 and int(nb.get("nbformat_minor", 0)) >= 5
        ccs = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(ccs) >= 2
        for c in ccs:
            if p.name == "07_shobdo_research_atlas_and_pareto.ipynb":
                assert all(o.get("output_type") != "error" for o in c.get("outputs", []))
            else:
                assert c.get("execution_count") is None and c.get("outputs") == []
            ast.parse("".join(c["source"]) if isinstance(c["source"], list) else c["source"], filename=f"{p.name}:{c.get('id')}")


def test_docs_portal_v2_index_and_community_submission_validator():
    idx = json.loads((REPO_ROOT / "web" / "assets" / "docs_index.json").read_text(encoding="utf-8"))
    docs_html = (REPO_ROOT / "web" / "docs.html").read_text(encoding="utf-8")
    assert len(idx.get("entries", [])) >= 8 and "docs-search" in docs_html and "shobdo serve" in docs_html
    for rel in ("docs/CONTRIBUTING_DIALECTS_AND_VOICES.md", "benchmarks/schema/submission_v2.schema.json", "scripts/validate_bench_submission.py",
                ".github/ISSUE_TEMPLATE/dialect_voice_proposal.yml", ".github/PULL_REQUEST_TEMPLATE/dialect_or_voice.md", ".github/PULL_REQUEST_TEMPLATE/shobdo_bench_submission.md"):
        assert (REPO_ROOT / rel).is_file()
    with tempfile.TemporaryDirectory() as tmp:
        good, bad = Path(tmp) / "good.json", Path(tmp) / "bad.json"
        good.write_text(json.dumps({"schema_version": 2, "model_id": "shobdo-sense-v2-community", "family": "sense", "license": "Apache-2.0",
                                    "max_onnx_file_bytes": 24_000_000, "leakage_violations": 0, "axes": {"axis_03_banglish_sense": {"cer_pct": 6.4, "ci95": [5.9, 6.9]}}}), encoding="utf-8")
        bad.write_text(json.dumps({"schema_version": 2, "model_id": "bad-sa-model", "family": "sense", "license": "CC-BY-SA-4.0",
                                   "max_onnx_file_bytes": 35_000_000, "leakage_violations": 1, "axes": {}}), encoding="utf-8")
        val = str(REPO_ROOT / "scripts" / "validate_bench_submission.py")
        assert subprocess.run(["python3", val, str(good)], capture_output=True, text=True).returncode == 0
        assert subprocess.run(["python3", val, str(bad)], capture_output=True, text=True).returncode != 0
