"""Contract, Worker-safety, fail-closed SHA-256 store, and PWA hygiene tests for Browser Studio Pro v2."""
from __future__ import annotations

import re
import subprocess

from tests._helpers import EM_DASH, REPO_ROOT, WEB_DIR


def test_studio_v2_files_present_and_node_syntax_clean():
    for rel in ("web/sw.js", "web/src/model_store.js", "web/src/worker_pool.js", "web/src/worker_inference.js", "web/src/pipeline_studio.js",
                "web/src/inside_viz.js", "web/src/worklets/tts_ring_processor.js", "web/src/worklets/mic_vad_processor.js", "tests/e2e/studio_v2.spec.mjs"):
        assert (REPO_ROOT / rel).is_file()
    for jf in sorted(list((WEB_DIR / "src").rglob("*.js")) + [WEB_DIR / "sw.js", REPO_ROOT / "tests" / "e2e" / "studio_v2.spec.mjs"]):
        res = subprocess.run(["node", "--check", str(jf)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


def test_studio_v2_hygiene_zero_em_dash_no_transition_all_no_bare_catch():
    bare = re.compile(r"catch\s*(?:\([^)]*\))?\s*\{\s*\}")
    for p in list(WEB_DIR.glob("*.html")) + [WEB_DIR / "styles.css", WEB_DIR / "sw.js"] + list((WEB_DIR / "src").rglob("*.js")):
        txt = p.read_text(encoding="utf-8")
        assert EM_DASH not in txt and "transition: all" not in txt and not bare.search(txt), p


def test_worker_safe_esm_imports_and_model_store_fail_closed_sha256():
    js = """import { ModelStore } from './web/src/model_store.js';
import { selectExecutionProvider, routeModelToLane } from './web/src/worker_pool.js';
import { handleMessage } from './web/src/worker_inference.js';
import { planPipelineDAG } from './web/src/pipeline_studio.js';
if (routeModelToLane('voice', 4) !== 'laneA' || routeModelToLane('ear', 4) !== 'laneA' || routeModelToLane('sense', 4) !== 'laneB' || routeModelToLane('read', 4) !== 'laneB' || routeModelToLane('sense', 2) !== 'laneA') process.exit(2);
const ep = await selectExecutionProvider({ preferWebGPU: true, crossOriginIsolated: false, gpuStub: { requestAdapter: async () => { throw new Error('adapter lost'); } }, hardwareConcurrency: 8 });
if (ep.ep !== 'wasm-simd' || ep.threads !== 1 || !ep.reason) process.exit(5);
const good = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
const goodHex = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', good))).map((b) => b.toString(16).padStart(2, '0')).join('');
let calls = 0;
const got = await new ModelStore({ fetchFn: async (u) => { calls++; return u.includes('mirror1') ? new Response(null, { status: 500 }) : new Response(good, { status: 200 }); } })
  .fetchVerifiedShard({ name: 'test.onnx', sha256: goodHex, mirrors: ['https://mirror1.invalid/test.onnx', 'https://mirror2.valid/test.onnx'] });
if (calls !== 2 || got.byteLength !== 8) process.exit(6);
let hashFail = false; try { await new ModelStore({ fetchFn: async () => new Response(new Uint8Array([9, 2, 3, 4, 5, 6, 7, 8]), { status: 200 }) }).fetchVerifiedShard({ name: 'bad.onnx', sha256: goodHex, mirrors: ['https://mirror2.valid/bad.onnx'] }); } catch (e) { hashFail = String(e.message).includes('ERR_HASH_MISMATCH'); }
if (!hashFail) process.exit(7);
let fetchedMissing = false;
const storeMiss = new ModelStore({ fetchFn: async () => { fetchedMissing = true; return new Response(good, { status: 200 }); } });
for (const bad of [undefined, null, '', 'not-a-hex-digest']) {
  let rej = false; try { await storeMiss.fetchVerifiedShard({ name: 'u.onnx', sha256: bad, mirrors: ['https://mirror2.valid/u.onnx'] }); } catch (e) { rej = String(e.message).includes('ERR_HASH_MISSING'); }
  if (!rej || fetchedMissing) process.exit(9);
}
for (const unsup of ['RUN_EAR_CHUNK', 'RUN_SENSE', 'RUN_READ_OCR', 'UNKNOWN_OP']) {
  const posted = []; let rej = false;
  try { await handleMessage({ type: unsup, reqId: 42 }, (m) => posted.push(m), storeMiss); } catch (e) { rej = String(e.message).includes('ERR_UNSUPPORTED_REQUEST'); }
  if (!rej || posted.some((m) => m.type === 'DONE')) process.exit(10);
}
let loadMiss = false; try { await handleMessage({ type: 'LOAD_MODEL', reqId: 43, modelId: 'sense' }, () => {}, storeMiss); } catch (e) { loadMiss = String(e.message).includes('ERR_INVALID_SHARD'); }
if (!loadMiss || planPipelineDAG('document_reader').stages.join('>') !== 'read>sense>voice') process.exit(11);"""
    res = subprocess.run(["node", "--input-type=module", "-e", js], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, res.stderr + res.stdout


def test_pwa_service_worker_and_index_tabs():
    sw, idx, ins = (WEB_DIR / "sw.js").read_text(encoding="utf-8"), (WEB_DIR / "index.html").read_text(encoding="utf-8"), (WEB_DIR / "inside.html").read_text(encoding="utf-8")
    assert all(tok in sw for tok in ("shobdo-shell-v2", "./index.html", "./inside.html", "./benchmarks.html", "./docs.html", "./models/manifest.v2.json"))
    assert all(tab in idx for tab in ("tab-voice", "tab-sense", "tab-ear", "tab-read", "tab-pipeline", "tab-phonology"))
    assert all(t in ins for t in ("Voice", "Sense", "Ear", "Read"))
