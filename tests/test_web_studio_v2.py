"""Contract, Worker-safety, fail-closed SHA-256 store, and PWA hygiene tests for Browser Studio Pro v2."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"


def test_studio_v2_files_present_and_node_syntax_clean():
    required = [
        "web/sw.js",
        "web/src/model_store.js",
        "web/src/worker_pool.js",
        "web/src/worker_inference.js",
        "web/src/pipeline_studio.js",
        "web/src/inside_viz.js",
        "web/src/worklets/tts_ring_processor.js",
        "web/src/worklets/mic_vad_processor.js",
        "tests/e2e/studio_v2.spec.mjs",
    ]
    for rel in required:
        assert (REPO_ROOT / rel).is_file(), f"Missing Studio Pro v2 deliverable: {rel}"

    js_files = sorted(list((WEB_DIR / "src").rglob("*.js")) + [WEB_DIR / "sw.js", REPO_ROOT / "tests" / "e2e" / "studio_v2.spec.mjs"])
    for jf in js_files:
        res = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert res.returncode == 0, f"JS syntax error in {jf}:\n{res.stderr}"


def test_studio_v2_hygiene_zero_em_dash_no_transition_all_no_bare_catch():
    bare_catch_re = re.compile(r"catch\s*(?:\([^)]*\))?\s*\{\s*\}")
    files = list(WEB_DIR.glob("*.html")) + [WEB_DIR / "styles.css", WEB_DIR / "sw.js"] + list((WEB_DIR / "src").rglob("*.js"))
    for p in files:
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Raw em-dash found in {p}"
        assert "transition: all" not in txt, f"'transition: all' found in {p}"
        assert not bare_catch_re.search(txt), f"Silent bare catch found in {p}"


def test_worker_safe_esm_imports_and_model_store_fail_closed_sha256():
    js = """
import { ModelStore } from './web/src/model_store.js';
import { selectExecutionProvider, routeModelToLane } from './web/src/worker_pool.js';
import { handleMessage } from './web/src/worker_inference.js';
import { planPipelineDAG } from './web/src/pipeline_studio.js';

// 1. 2-lane routing & low-memory collapse
if (routeModelToLane('voice', 4) !== 'laneA' || routeModelToLane('ear', 4) !== 'laneA') process.exit(2);
if (routeModelToLane('sense', 4) !== 'laneB' || routeModelToLane('read', 4) !== 'laneB') process.exit(3);
if (routeModelToLane('sense', 2) !== 'laneA') process.exit(4);

// 2. Non-COOP/COEP single-thread safety + WebGPU failure deterministic downgrade
const ep = await selectExecutionProvider({
  preferWebGPU: true,
  crossOriginIsolated: false,
  gpuStub: { requestAdapter: async () => { throw new Error('adapter lost'); } },
  hardwareConcurrency: 8,
});
if (ep.ep !== 'wasm-simd' || ep.threads !== 1 || !ep.reason) {
  console.error('Bad EP fallback:', ep); process.exit(5);
}

// 3. Fail-closed SHA-256 & mirror failover in ModelStore
const goodBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
const digestBuf = await crypto.subtle.digest('SHA-256', goodBytes);
const goodHex = Array.from(new Uint8Array(digestBuf)).map((b) => b.toString(16).padStart(2, '0')).join('');
let calls = 0;
const store = new ModelStore({
  fetchFn: async (url) => {
    calls++;
    if (url.includes('mirror1')) return new Response(null, { status: 500 });
    return new Response(goodBytes, { status: 200 });
  },
});
const got = await store.fetchVerifiedShard({
  name: 'test.onnx',
  sha256: goodHex,
  mirrors: ['https://mirror1.invalid/test.onnx', 'https://mirror2.valid/test.onnx'],
});
if (calls !== 2 || got.byteLength !== 8) { console.error('Mirror failover failed'); process.exit(6); }

// Flip 1 byte -> must throw ERR_HASH_MISMATCH and NOT store corrupted buffer
const badBytes = new Uint8Array([9, 2, 3, 4, 5, 6, 7, 8]);
const storeBad = new ModelStore({ fetchFn: async () => new Response(badBytes, { status: 200 }) });
let hashFailed = false;
try {
  await storeBad.fetchVerifiedShard({ name: 'bad.onnx', sha256: goodHex, mirrors: ['https://mirror2.valid/bad.onnx'] });
} catch (err) {
  hashFailed = String(err.message).includes('ERR_HASH_MISMATCH');
}
if (!hashFailed) { console.error('Tampered shard was not rejected'); process.exit(7); }

// Missing or empty sha256 must fail closed BEFORE reading/fetching any bytes
let fetchCalledOnMissing = false;
const storeMissing = new ModelStore({
  fetchFn: async () => { fetchCalledOnMissing = true; return new Response(goodBytes, { status: 200 }); },
});
for (const badSha of [undefined, null, '', 'not-a-hex-digest']) {
  let rejectedMissing = false;
  try {
    await storeMissing.fetchVerifiedShard({ name: 'unsigned.onnx', sha256: badSha, mirrors: ['https://mirror2.valid/unsigned.onnx'] });
  } catch (err) {
    rejectedMissing = String(err.message).includes('ERR_HASH_MISSING');
  }
  if (!rejectedMissing || fetchCalledOnMissing) {
    console.error('Missing/invalid sha256 bypassed verification:', badSha, fetchCalledOnMissing);
    process.exit(9);
  }
}

// Worker inference must reject unsupported request types and missing-shard LOAD_MODEL instead of posting DONE
for (const unsupported of ['RUN_EAR_CHUNK', 'RUN_SENSE', 'RUN_READ_OCR', 'UNKNOWN_OP']) {
  const posted = [];
  let rejected = false;
  try {
    await handleMessage({ type: unsupported, reqId: 42 }, (m) => posted.push(m), storeMissing);
  } catch (err) {
    rejected = String(err.message).includes('ERR_UNSUPPORTED_REQUEST');
  }
  if (!rejected || posted.some((m) => m.type === 'DONE')) {
    console.error('Unsupported worker request was not rejected:', unsupported, posted);
    process.exit(10);
  }
}
let loadMissingRejected = false;
try {
  await handleMessage({ type: 'LOAD_MODEL', reqId: 43, modelId: 'sense' }, () => {}, storeMissing);
} catch (err) {
  loadMissingRejected = String(err.message).includes('ERR_INVALID_SHARD');
}
if (!loadMissingRejected) {
  console.error('LOAD_MODEL without shard was not rejected');
  process.exit(11);
}

// 4. Pipeline DAG presets
const dag = planPipelineDAG('document_reader');
if (dag.stages.join('>') !== 'read>sense>voice') { console.error('Bad DAG:', dag); process.exit(8); }
console.log('STUDIO_V2_NODE_OK');
"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"Studio v2 Node verification failed:\n{res.stdout}\n{res.stderr}"
    assert "STUDIO_V2_NODE_OK" in res.stdout


def test_pwa_service_worker_and_index_tabs():
    sw = (WEB_DIR / "sw.js").read_text(encoding="utf-8")
    for tok in ("shobdo-shell-v2", "./index.html", "./inside.html", "./benchmarks.html", "./docs.html", "./models/manifest.v2.json"):
        assert tok in sw, f"web/sw.js missing precache entry {tok}"
    idx = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    for tab in ("tab-voice", "tab-sense", "tab-ear", "tab-read", "tab-pipeline", "tab-phonology"):
        assert tab in idx, f"web/index.html missing tab {tab}"
    inside = (WEB_DIR / "inside.html").read_text(encoding="utf-8")
    for t in ("Voice", "Sense", "Ear", "Read"):
        assert t in inside, f"web/inside.html missing {t} tab/section"
