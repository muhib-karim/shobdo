import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../../..");

async function loadPackage() {
  const entry = process.env.SHOBDO_NODE_ENTRY;
  if (entry) return import(pathToFileURL(entry).href);
  const distPath = path.resolve(__dirname, "../dist/index.js");
  return import(pathToFileURL(fs.existsSync(distPath) ? distPath : path.resolve(__dirname, "../src/index.ts")).href);
}
const nodePkg = await loadPackage();
const readJson = (rel) => JSON.parse(fs.readFileSync(path.join(REPO_ROOT, rel), "utf8"));

test("@shobdo/node: URL allowlist security blocks http://, file://, SSRF IPs, credentials, ports & malformed hosts", () => {
  for (const url of [
    "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-ear-fc22-int8.onnx",
    "https://objects.githubusercontent.com/release/shobdo.onnx", "https://release-assets.githubusercontent.com/release/shobdo.onnx",
    "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-ear-fc22-int8.onnx",
    "https://cdn-lfs.hf.co/repos/shobdo.onnx", "https://cdn-lfs-us-1.hf.co/repos/shobdo.onnx", "https://cas-bridge.xethub.hf.co/xet/blob",
  ]) assert.equal(nodePkg.assertAllowedMirrorUrl(url).protocol, "https:");
  for (const url of [
    "http://github.com/muhib-karim/shobdo/releases/download/v1.0.0/m.onnx", "http://huggingface.co/muhib-karim/shobdo/resolve/main/m.onnx",
    "file:///etc/hosts", "ftp://huggingface.co/m.onnx", "https://127.0.0.1/m.onnx", "https://169.254.169.254/latest/meta-data/",
    "https://[::1]/m.onnx", "https://10.0.0.5/m.onnx", "https://localhost/m.onnx", "https://evil.example/m.onnx", "https://evilhf.co/m.onnx",
    "https://hf.co/m.onnx", "https://cdn-lfs.hf.co.evil.com/m.onnx", "https://-bad.hf.co/m.onnx", "https://bad_label.hf.co/m.onnx",
    "https://alice:secret@github.com/m.onnx", "https://github.com:8080/m.onnx",
  ]) assert.throws(() => nodePkg.assertAllowedMirrorUrl(url), /allowlist/, `Expected rejection for ${url}`);
});

test("@shobdo/node: fetchAllowedMirror validates every redirect hop and verifies SHA-256", async () => {
  const bytes = fs.readFileSync(path.join(REPO_ROOT, "web/models/shobdo-voice-v2-lite-int8.json"));
  const expectedSha = crypto.createHash("sha256").update(bytes).digest("hex");
  const okRedirectFetch = async (url, init) => {
    assert.equal(init?.redirect, "manual");
    return String(url).startsWith("https://github.com/")
      ? new Response(null, { status: 302, headers: { location: "https://objects.githubusercontent.com/assets/shobdo-voice-v2-lite-int8.json" } })
      : new Response(bytes, { status: 200 });
  };
  const out = await nodePkg.fetchAllowedMirror("https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-voice-v2-lite-int8.json", { fetchFn: okRedirectFetch, expectedSha256: expectedSha });
  assert.equal(out.redirects, 1); assert.equal(out.buffer.byteLength, bytes.byteLength);
  for (const [src, loc] of [
    ["https://huggingface.co/muhib-karim/shobdo/resolve/main/p.onnx", "https://attacker.invalid/p.onnx"],
    ["https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/p.onnx", "https://127.0.0.1/internal"],
  ]) {
    await assert.rejects(nodePkg.fetchAllowedMirror(src, { fetchFn: async () => new Response(null, { status: 301, headers: { location: loc } }) }), /allowlist/);
  }
});

test("@shobdo/node: parses both web/models/manifest.v2.json and shobdo/registry.v2.json for all 4 modalities", async () => {
  for (const rel of ["web/models/manifest.v2.json", "shobdo/registry.v2.json"]) {
    const manifest = nodePkg.parseManifestV2(readJson(rel));
    assert.equal(manifest.schema_version, 2);
    const listed = nodePkg.listManifestVariants(manifest);
    for (const fam of ["voice", "sense", "ear", "read"]) {
      assert.ok(listed[fam].length >= 1, `${rel} missing variants for ${fam}`);
      const resolved = nodePkg.resolveManifestVariant(manifest, fam);
      assert.equal(resolved.family, fam); assert.ok(resolved.files.length >= 1);
      for (const f of resolved.files) assert.ok(resolved.mirrorsByFile[f.filename].length >= 1);
    }
  }
  const manifest = nodePkg.parseManifestV2(readJson("web/models/manifest.v2.json"));
  const jsonEntry = nodePkg.resolveManifestVariant(manifest, "voice", "v2-lite-int8").files.find((f) => f.filename === "shobdo-voice-v2-lite-int8.json");
  assert.ok(jsonEntry);
  const rawSidecar = fs.readFileSync(path.join(REPO_ROOT, "web/models/shobdo-voice-v2-lite-int8.json"));
  assert.equal(await nodePkg.verifySha256Hex(rawSidecar, jsonEntry.sha256), true);
  await assert.doesNotReject(nodePkg.assertSha256Hex(rawSidecar, jsonEntry.sha256));
});

test("@shobdo/node: ShobdoLocalClient sends expected OpenAI-compatible HTTP requests", async () => {
  const seen = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    seen.push({ url: String(url), method: init.method ?? "GET", body: init.body, headers: init.headers });
    const u = String(url);
    if (u.endsWith("/health")) return new Response(JSON.stringify({ status: "ok", version: "1.0.0" }), { status: 200 });
    if (u.endsWith("/v1/audio/speech")) return new Response(new Uint8Array([82, 73, 70, 70]), { status: 200 });
    if (u.endsWith("/v1/sense")) return new Response(JSON.stringify({ output: "আমি বাংলায় গান গাই" }), { status: 200 });
    if (u.endsWith("/v1/audio/transcriptions")) return new Response(JSON.stringify({ text: "হ্যালো", language: "bn" }), { status: 200 });
    if (u.endsWith("/v1/ocr")) return new Response(JSON.stringify({ text: "বাংলা", lines: [{ text: "বাংলা", conf: 0.99 }] }), { status: 200 });
    return new Response("not found", { status: 404 });
  };
  try {
    const client = new nodePkg.ShobdoLocalClient({ baseUrl: "http://127.0.0.1:8080/" });
    assert.equal(client.baseUrl, "http://127.0.0.1:8080");
    assert.deepEqual(await client.health(), { status: "ok", version: "1.0.0" });
    assert.equal((await client.speakWav("আমি বাংলায় গান গাই।", "bd_female", 1.05)).byteLength, 4);
    assert.equal(await client.runSense("ami banglay gan gai", "<bn>"), "আমি বাংলায় গান গাই");
    assert.deepEqual(await client.transcribeAudio(new Uint8Array([1, 2, 3]), "bn"), { text: "হ্যালো", language: "bn" });
    assert.deepEqual(await client.ocrImage(new Uint8Array([4, 5, 6])), { text: "বাংলা", lines: [{ text: "বাংলা", conf: 0.99 }] });
    assert.equal(seen.length, 5);
    assert.deepEqual(JSON.parse(seen[1].body), { input: "আমি বাংলায় গান গাই।", voice: "bd_female", speed: 1.05 });
  } finally { globalThis.fetch = origFetch; }
});

test("@shobdo/node: re-exports CalibratedRepairGuard, CompactBigramLM, and shipped v1.0.0 model revisions", async () => {
  const webGuard = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/repair_guard.js")).href);
  const webLmMod = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/ear_lm.js")).href);
  const [earMeta, readMeta, rawLmJson] = ["shobdo-ear-meta.json", "shobdo-read-meta.json", "shobdo-ear-lm-v1.json"].map((f) => readJson(`web/models/${f}`));
  assert.equal(nodePkg.EAR_MODEL_VERSION, "1.3"); assert.equal(nodePkg.READ_MODEL_VERSION, "2.3");
  assert.equal(nodePkg.EAR_LM_ARTIFACT_FILENAME, "shobdo-ear-lm-v1.json");
  assert.equal(String(earMeta.version), nodePkg.EAR_MODEL_VERSION); assert.equal(String(readMeta.version), nodePkg.READ_MODEL_VERSION);
  assert.deepEqual(nodePkg.SHIPPED_MODEL_REVISIONS, { voice: "2.0", sense: "2.0", ear: "1.3", read: "2.3", earLmArtifact: "shobdo-ear-lm-v1.json" });
  assert.equal(nodePkg.DEFAULT_CONF_THRESHOLD, 0.60); assert.equal(nodePkg.DEFAULT_MAX_EDIT_RATIO, 0.08);
  assert.equal(nodePkg.isValidBengaliNfc("বা\u09be\u09beংলা"), false); assert.equal(nodePkg.isValidBengaliNfc("বাংলা\u09cd\u09cdদেশ"), false); assert.equal(nodePkg.isValidBengaliNfc("বাংলাদেশ"), true);
  for (const [raw, cand, conf] of [
    ["আমি আজ সকালে বাড়ি যাব", "ভিন্ন লেখা", 0.60], ["\u09cdবাংলাদেশ আজ সুন্দর", "বাংলাদেশ আজ সুন্দর", 0.99],
    ["আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব", "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব", 0.50],
    ["ধীরে ধীরে হেঁটে বাংলাদেশ যাবো", "ধীরে ধীরে হেঁটে বাংলাদেশ যাব", 0.55],
  ]) assert.deepEqual(nodePkg.calibratedRepairDecision(raw, cand, conf), webGuard.evaluateRepairGuard(raw, cand, conf));
  assert.equal(nodePkg.DEFAULT_LM_WEIGHT, 0.10); assert.equal(nodePkg.DEFAULT_WORD_BONUS, 0.20);
  const [tsLm, jsLm] = [nodePkg.CompactBigramLM.fromDict(rawLmJson), webLmMod.CompactBigramLM.fromDict(rawLmJson)];
  assert.equal(tsLm.vocabSize, jsLm.vocabSize); assert.equal(tsLm.bigramCount, jsLm.bigramCount);
  assert.equal(tsLm.score("আজকে office এ নতুন project এর meeting আছে", true), jsLm.score("আজকে office এ নতুন project এর meeting আছে", true));
  const hyps = [["এই কাজ কড়া হইছে", -2.10], ["এই কাজ করা হয়েছে", -2.25], ["এই কাজ কোরা হইছে", -2.50]];
  assert.deepEqual(nodePkg.rescoreCtcBeamHypotheses(hyps, tsLm), webLmMod.rescoreCtcBeamHypotheses(hyps, jsLm, 0.10, 0.20));
});

test("@shobdo/node: ShobdoHttpClient covers every /v1/* route, RFC-7578 multipart, globalThis.fetch, and error handling", async () => {
  const seen = [];
  const wavBytes = new Uint8Array([82, 73, 70, 70, 0x00, 0x01, 0xff, 0xfe, 0x0d, 0x0a, 87, 65, 86, 69]);
  const imgBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x01]);
  const jsonRes = (obj, status = 200) => new Response(JSON.stringify(obj), { status });
  const wavB64 = Buffer.from(wavBytes).toString("base64");
  const mockFetch = async (url, init = {}) => {
    const u = new URL(String(url));
    seen.push({ path: u.pathname + u.search, method: init.method ?? "GET", headers: init.headers ?? {}, body: init.body });
    switch (u.pathname) {
      case "/v1/health": return jsonRes({ status: "ok", version: "1.0.0", schema_version: "2", uptime_s: 3.14, models_dir: "/opt/shobdo/models", loaded_modalities: ["voice", "ear"], available_artifacts: 4, total_shipped_artifacts: 6, loopback_only: true });
      case "/v1/models": return jsonRes({ object: "list", release_tag: "v1.0.0", models_dir: "/opt/shobdo/models", max_file_bytes: 30_000_000, data: [], artifacts: [] });
      case "/v1/metrics": return u.searchParams.get("format") === "prometheus" ? new Response("shobdo_server_uptime_seconds 3.140\n", { status: 200 }) : jsonRes({ status: "ok", version: "1.0.0", schema_version: "2", uptime_s: 3.14, ring_size: 1024, total_requests: 1, total_errors: 0, endpoints: {} });
      case "/v1/openapi.json": return jsonRes({ openapi: "3.1.0", info: { version: "1.0.0" }, paths: {} });
      case "/v1/audio/speech": return new Response(wavBytes, { status: 200, headers: { "Content-Type": "audio/wav" } });
      case "/v1/audio/transcriptions": return Buffer.from(init.body).toString("latin1").includes('name="response_format"\r\n\r\ntext\r\n')
        ? new Response("হ্যালো বাংলাদেশ", { status: 200 })
        : jsonRes({ task: "transcribe", language: "bn", duration: 0.5, text: "হ্যালো বাংলাদেশ", model: "shobdo-ear", audio_bytes: wavBytes.byteLength, lm_rescored: true, segments: [], nbest_lm: true });
      case "/v1/sense": return jsonRes({ output: "হ্যালো বাংলাদেশ", mode: "<mix>" });
      case "/v1/ocr": return jsonRes({ lines: [{ text: "শব্দ", conf: 0.99 }], text: "শব্দ" });
      case "/v1/pipeline/speech-to-speech": return JSON.parse(String(init.body)).response_format === "wav" ? new Response(wavBytes, { status: 200 }) : jsonRes({ ear_text: "হ্যালো", sense_text: "হ্যালো।", sample_rate: 24000, audio_wav_b64: wavB64, audio_bytes: wavBytes.byteLength, sense_loaded: true });
      case "/v1/pipeline/ocr-to-speech": return JSON.parse(String(init.body)).response_format === "wav" ? new Response(wavBytes, { status: 200 }) : jsonRes({ lines: [{ text: "শব্দ", conf: 0.99 }], raw_text: "শব্দ", text: "শব্দ", sample_rate: 24000, audio_wav_b64: wavB64, audio_bytes: wavBytes.byteLength, sense_loaded: true });
      default: return jsonRes({ error: "Not found" }, 404);
    }
  };
  const client = new nodePkg.ShobdoHttpClient({ baseUrl: "http://127.0.0.1:8080/", fetchFn: mockFetch });
  assert.equal((await client.health()).status, "ok");
  assert.equal((await client.models()).object, "list");
  assert.equal((await client.metrics()).ring_size, 1024);
  assert.match(await client.metrics("prometheus"), /shobdo_server_uptime_seconds/);
  assert.equal((await client.openapi()).openapi, "3.1.0");
  const speech = await client.speech({ input: "শব্দ", voice: "in_male", speed: 1.0 });
  assert.ok(speech instanceof Uint8Array); assert.deepEqual(speech, wavBytes);
  const tr = await client.transcriptions({ file: wavBytes, filename: 'clip "1".wav', model: "shobdo-ear", language: "bn", response_format: "verbose_json", nbest_lm: true, lm_weight: 0.10, word_bonus: 0.20 });
  assert.equal(tr.lm_rescored, true);
  const trCall = seen.find((s) => s.path === "/v1/audio/transcriptions");
  const ctype = trCall.headers["Content-Type"];
  assert.match(ctype, /^multipart\/form-data; boundary=----ShobdoBoundary[0-9a-f]+$/);
  const boundary = ctype.split("boundary=")[1];
  const rawMp = Buffer.from(trCall.body);
  const strMp = rawMp.toString("latin1");
  assert.ok(strMp.startsWith(`--${boundary}\r\n`) && strMp.endsWith(`--${boundary}--\r\n`) && strMp.includes('filename="clip \\"1\\".wav"') && rawMp.includes(Buffer.from(wavBytes)));
  assert.equal(await client.transcriptions({ file: wavBytes, response_format: "text" }), "হ্যালো বাংলাদেশ");
  assert.deepEqual(await client.sense({ text: "hello bangladesh", mode: "<mix>" }), { output: "হ্যালো বাংলাদেশ", mode: "<mix>" });
  assert.equal((await client.ocr(imgBytes)).text, "শব্দ");
  assert.equal((await client.speechToSpeech({ audio: wavBytes })).sense_text, "হ্যালো।");
  assert.deepEqual(await client.speechToSpeech({ audio: wavBytes, response_format: "wav" }), wavBytes);
  assert.equal((await client.ocrToSpeech({ image: imgBytes })).text, "শব্দ");
  assert.deepEqual(await client.ocrToSpeech({ image: imgBytes, response_format: "wav" }), wavBytes);
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => jsonRes({ error: "Ear engine not loaded", missing_engines: ["ear"] }, 503);
  try {
    await assert.rejects(new nodePkg.ShobdoHttpClient().transcriptions({ file: wavBytes }), (e) => e instanceof nodePkg.ShobdoHttpError && e.status === 503 && e.endpoint === "/v1/audio/transcriptions" && JSON.stringify(e.missingEngines) === '["ear"]');
  } finally { globalThis.fetch = origFetch; }
});

test("@shobdo/node: ShobdoHttpClient SSE streaming (senseStream & speechStream) and parseSseText", async () => {
  const sseFetch = async (url) => {
    const p = new URL(String(url)).pathname;
    const sse = p === "/v1/sense/stream" ? 'id: r1:0\nevent: chunk\ndata: {"index":0,"output":"আমি বাংলায়"}\n\nid: r1:done\nevent: done\ndata: {"chunks":1,"output":"আমি বাংলায়"}\n\n'
      : p === "/v1/audio/speech/stream" ? 'id: r2:0\nevent: audio_chunk\ndata: {"index":0,"audio_b64":"UklGRg=="}\n\nid: r2:done\nevent: done\ndata: {"total_chunks":1}\n\n' : null;
    return sse ? new Response(sse, { status: 200, headers: { "Content-Type": "text/event-stream" } }) : new Response("not found", { status: 404 });
  };
  const client = new nodePkg.ShobdoHttpClient({ baseUrl: "http://127.0.0.1:8080", fetchFn: sseFetch });
  const snEvs = []; for await (const ev of client.senseStream({ text: "ami banglay", mode: "<bn>" })) snEvs.push(ev);
  assert.equal(snEvs.length, 2); assert.equal(snEvs[0].event, "chunk"); assert.equal(snEvs[1].data.output, "আমি বাংলায়");
  const spEvs = []; for await (const ev of client.speechStream({ input: "আমি বাংলায় গান গাই।" })) spEvs.push(ev);
  assert.equal(spEvs.length, 2); assert.equal(spEvs[0].event, "audio_chunk"); assert.equal(spEvs[1].data.total_chunks, 1);
});

test("@shobdo/node: loadEarLmFile auto-decodes gzip KN3 and legacy bigram with bit-exact parity to web/src/kn_lm.js", async () => {
  const webKnMod = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/kn_lm.js")).href);
  const [kn3Path, biPath] = ["web/models/shobdo-ear-kn3-lm.json.gz", "web/models/shobdo-ear-lm-v1.json"].map((p) => path.join(REPO_ROOT, p));
  assert.equal(nodePkg.EAR_KN3_LM_ARTIFACT_FILENAME, "shobdo-ear-kn3-lm.json.gz");
  assert.equal(nodePkg.DEFAULT_KN3_LM_WEIGHT, 0.20); assert.equal(nodePkg.DEFAULT_KN3_WORD_BONUS, 0.15); assert.equal(nodePkg.DEFAULT_CHAR_BACKOFF_WEIGHT, 0.70);
  const [nodeKn3, nodeBigram, jsKn3] = await Promise.all([nodePkg.loadEarLmFile(kn3Path), nodePkg.loadEarLmFile(biPath), webKnMod.loadEarLmFromBytes(fs.readFileSync(kn3Path))]);
  assert.ok(nodeKn3 instanceof nodePkg.ModifiedKneserNeyLM && nodeKn3.charLm instanceof nodePkg.Char4GramBackoffLM && nodeBigram instanceof nodePkg.CompactBigramLM);
  assert.equal(nodeKn3.vocabSize, jsKn3.vocabSize); assert.equal(nodeKn3.bigramCount, jsKn3.bigramCount);
  assert.equal(nodeKn3.trigramCount, jsKn3.trigramCount); assert.equal(nodeKn3.charNgramCount, jsKn3.charNgramCount);
  assert.equal(nodeBigram.vocabSize, 5501); assert.equal(nodeBigram.bigramCount, 2571);
  const probes = ["আমি আজ সকালে বাড়ি যাব", "শিক্ষা ও প্রযুক্তির উন্নতির জন্য দেশের প্রতিটি বিদ্যালয়ে নতুন গবেষণাগার স্থাপন করা হবে", "অপরিচিতশব্দ৯৯৯ ফ্লেউর্সবন", "__proto__ constructor toString valueOf hasOwnProperty"];
  for (const cw of [0.0, 0.5, 0.7]) {
    for (const s of probes) { assert.equal(nodeKn3.score(s, true, cw), jsKn3.score(s, true, cw)); assert.equal(nodeKn3.score(s, false, cw), jsKn3.score(s, false, cw)); }
  }
  const hyps = [["এই কাজ কড়া হইছে", -2.10], ["এই কাজ করা হয়েছে", -2.25], ["এই কাজ কোরা হইছে", -2.50], ["__proto__ constructor", -2.60]];
  for (const cw of [0.0, 0.5, 0.7]) assert.deepEqual(nodePkg.rescoreCtcNbestWithKnLm(hyps, nodeKn3, 0.20, 0.15, cw), webKnMod.rescoreCtcNbestWithKnLm(hyps, jsKn3, 0.20, 0.15, cw));
});

test("@shobdo/node: Vibe, Rank, and Call-Center Audit wrappers + ShobdoLocalClient & ShobdoHttpClient endpoints", async () => {
  assert.equal(nodePkg.VIBE_ONNX_FILE, "shobdo-vibe-v1-int8.onnx");
  assert.equal(nodePkg.RANK_ONNX_FILE, "shobdo-rank-v1-int8.onnx");
  assert.deepEqual(nodePkg.VIBE_SENTIMENT_LABELS, ["negative", "neutral", "positive"]);
  assert.equal(nodePkg.VIBE_EMOTION_LABELS.length, 7);
  assert.equal(nodePkg.VIBE_REGISTER_LABELS.length, 4);
  const wavBytes = new Uint8Array([82, 73, 70, 70, 36, 0, 0, 0, 87, 65, 86, 69]);
  const seen = [];
  const mockFetch = async (url, init = {}) => {
    const u = new URL(String(url));
    const body = JSON.parse(String(init.body));
    seen.push({ path: u.pathname, body });
    if (u.pathname === "/v1/vibe/analyze") {
      if (Array.isArray(body.texts)) {
        return new Response(JSON.stringify({ object: "list", model: "shobdo-vibe-v1", fallback_mode: true, results: body.texts.map(() => ({ sentiment: "negative", sentiment_probs: { negative: 0.9 }, emotion: "anger", emotion_probs: { anger: 0.8 }, register: "banglish", register_probs: { banglish: 0.85 }, urgency: 0.85, urgency_label: "high", pooled_dim: 192, latency_ms: 0.4, fallback_mode: true })) }), { status: 200 });
      }
      return new Response(JSON.stringify({ sentiment: "negative", sentiment_probs: { negative: 0.9 }, emotion: "anger", emotion_probs: { anger: 0.8 }, register: "banglish", register_probs: { banglish: 0.85 }, urgency: 0.85, urgency_label: "high", pooled_dim: 192, latency_ms: 0.4, fallback_mode: true, model: "shobdo-vibe-v1" }), { status: 200 });
    }
    if (u.pathname === "/v1/rerank") {
      return new Response(JSON.stringify({ object: "list", model: "shobdo-rank-v1", query: body.query, top_k: body.top_k ?? body.docs.length, fallback_mode: true, results: [{ index: 0, doc: body.docs[0], score: 1.9, prob: 0.87 }] }), { status: 200 });
    }
    if (u.pathname === "/v1/pipelines/call-audit") {
      return new Response(JSON.stringify({ object: "call_center_audit", pipeline: "call_center_audit", sample_rate: 16000, duration_s: 1.0, num_speakers: 2, speakers: ["SPK_00", "SPK_01"], turns: [], transcript: "", redacted_transcript: "", vibe: { sentiment: "neutral", urgency: 0.1, urgency_label: "low" }, guard: { safe: true }, pii_count: 0, max_urgency: 0.1, escalation_recommended: false, latency_ms: 1.0 }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };
  const http = new nodePkg.ShobdoHttpClient({ baseUrl: "http://127.0.0.1:8080", fetchFn: mockFetch });
  const vibeClient = new nodePkg.ShobdoVibeClient(http);
  const rankClient = new nodePkg.ShobdoRankClient(http);
  assert.equal((await vibeClient.analyze("emergency help joruri")).urgency_label, "high");
  assert.equal((await vibeClient.analyzeBatch(["a", "b"])).results.length, 2);
  assert.equal((await rankClient.rerank("sylhet tea", ["সিলেটের চা বাগান", "অন্য বিষয়"], 1)).results[0].index, 0);
  assert.equal((await http.callCenterAudit({ audio: wavBytes, max_speakers: 2 })).num_speakers, 2);
  assert.equal(seen.length, 4);

  const origFetch = globalThis.fetch;
  globalThis.fetch = mockFetch;
  try {
    const local = new nodePkg.ShobdoLocalClient();
    assert.equal((await local.analyzeVibe("urgent")).sentiment, "negative");
    assert.equal((await local.rerank("q", ["doc1", "doc2"], 1)).top_k, 1);
  } finally { globalThis.fetch = origFetch; }

  await assert.rejects(http.vibeAnalyze({ texts: [] }), RangeError);
  await assert.rejects(http.rerank({ query: "", docs: ["a"] }), RangeError);
  await assert.rejects(http.rerank({ query: "q", docs: ["a"], top_k: 0 }), RangeError);
});
