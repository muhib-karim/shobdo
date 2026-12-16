import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../../..");

async function loadPackage() {
  const entry = process.env.SHOBDO_WEB_ENTRY;
  if (entry) return import(pathToFileURL(entry).href);
  const distPath = path.resolve(__dirname, "../dist/index.js");
  return import(pathToFileURL(fs.existsSync(distPath) ? distPath : path.resolve(__dirname, "../src/index.ts")).href);
}
const webPkg = await loadPackage();
const readJson = (rel) => JSON.parse(fs.readFileSync(path.join(REPO_ROOT, rel), "utf8"));

test("@shobdo/web: HTTPS URL allowlist accepts official mirrors and blocks http://, file://, SSRF IPs & lookalikes", () => {
  for (const url of [
    "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-voice-v2-lite-int8.onnx",
    "https://objects.githubusercontent.com/github-production-release-asset/shobdo.onnx",
    "https://release-assets.githubusercontent.com/github-production-release-asset/shobdo.onnx",
    "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-voice-v2-lite-int8.onnx",
    "https://cdn-lfs.hf.co/repos/shobdo.onnx", "https://cdn-lfs-us-1.hf.co/repos/shobdo.onnx",
    "https://cas-bridge.xethub.hf.co/xet/blob/123", "https://GITHUB.COM./muhib-karim/shobdo",
  ]) assert.equal(webPkg.assertAllowedMirrorUrl(url).protocol, "https:");
  for (const url of [
    "http://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo.onnx",
    "http://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo.onnx",
    "http://cdn-lfs.hf.co/repos/shobdo.onnx", "file:///etc/passwd", "ftp://github.com/shobdo.onnx", "javascript:alert(1)",
    "data:application/octet-stream;base64,AA==", "https://127.0.0.1/shobdo.onnx", "https://169.254.169.254/latest/meta-data/",
    "https://[::1]/shobdo.onnx", "https://10.0.0.1/shobdo.onnx", "https://192.168.1.1/shobdo.onnx", "https://localhost/shobdo.onnx",
    "https://evil.example/shobdo.onnx", "https://evilhf.co/shobdo.onnx", "https://hf.co/shobdo.onnx",
    "https://cdn-lfs.hf.co.evil.com/shobdo.onnx", "https://user:pass@github.com/shobdo.onnx", "https://github.com:8443/shobdo.onnx", "not-a-url",
  ]) assert.throws(() => webPkg.assertAllowedMirrorUrl(url), /allowlist/, `Expected rejection for ${url}`);
  for (const h of ["", ".hf.co", "a..b.hf.co", "-bad.hf.co", "bad-.hf.co", "bad_sub.hf.co", "hf.co", "127.0.0.1"]) {
    assert.equal(webPkg.isAllowedModelHost(h), false);
  }
});

test("@shobdo/web: fetchAllowedMirror validates every redirect hop and blocks untrusted/SSRF/downgrade redirects", async () => {
  const payload = new TextEncoder().encode("shobdo-onnx-bytes");
  const payloadSha = crypto.createHash("sha256").update(payload).digest("hex");
  const calls = [];
  const goodFetch = async (url, init) => {
    assert.equal(init?.redirect, "manual");
    calls.push(String(url));
    if (String(url).startsWith("https://huggingface.co/")) {
      return new Response(null, { status: 302, headers: { location: "https://cdn-lfs-us-1.hf.co/repos/shobdo-voice-v2-lite-int8.onnx" } });
    }
    return new Response(payload, { status: 200, headers: { "content-length": String(payload.byteLength) } });
  };
  const res = await webPkg.fetchAllowedMirror("https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-voice-v2-lite-int8.onnx", { fetchFn: goodFetch, expectedSha256: payloadSha });
  assert.equal(res.redirects, 1);
  assert.equal(res.url, "https://cdn-lfs-us-1.hf.co/repos/shobdo-voice-v2-lite-int8.onnx");
  assert.equal(res.buffer.byteLength, payload.byteLength);
  assert.equal(calls.length, 2);

  let followedEvil = false;
  await assert.rejects(webPkg.fetchAllowedMirror("https://huggingface.co/muhib-karim/shobdo/resolve/main/m.onnx", {
    fetchFn: async (u) => { if (String(u).includes("evil.example")) followedEvil = true; return new Response(null, { status: 302, headers: { location: "https://evil.example/payload.onnx" } }); },
  }), /allowlist/);
  assert.equal(followedEvil, false);
  for (const loc of ["http://169.254.169.254/latest/meta-data/", "http://objects.githubusercontent.com/m.onnx"]) {
    await assert.rejects(webPkg.fetchAllowedMirror("https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/m.onnx", {
      fetchFn: async () => new Response(null, { status: 302, headers: { location: loc } }),
    }), /allowlist/);
  }
  await assert.rejects(webPkg.fetchAllowedMirror("https://huggingface.co/loop", {
    fetchFn: async () => new Response(null, { status: 302, headers: { location: "https://cdn-lfs.hf.co/loop" } }), maxRedirects: 2,
  }), /Exceeded maximum redirects/);
  await assert.rejects(webPkg.fetchAllowedMirror("https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/big.onnx", {
    fetchFn: async () => new Response(new Uint8Array(8), { status: 200, headers: { "content-length": String(webPkg.MAX_EDGE_ONNX_BYTES) } }),
  }), /edge cap/);
  await assert.rejects(webPkg.fetchAllowedMirror("https://huggingface.co/muhib-karim/shobdo/resolve/main/m.onnx", {
    fetchFn: goodFetch, expectedSha256: "0".repeat(64),
  }), /ERR_HASH_MISMATCH/);
});

test("@shobdo/web: manifest v2 parsing and 4-modality variant resolution (voice, sense, ear, read)", () => {
  const rawManifest = readJson("web/models/manifest.v2.json");
  const manifest = webPkg.parseManifestV2(rawManifest);
  assert.equal(manifest.schema_version, 2); assert.equal(manifest.license, "Apache-2.0"); assert.equal(manifest.max_file_bytes, 30_000_000);
  const variants = webPkg.listManifestVariants(manifest);
  assert.deepEqual(variants.voice.sort(), ["full", "lite", "v2-lite-int8", "v2-pro-int8"]);
  assert.deepEqual(variants.sense.sort(), ["default", "v2-pure-int8"]);
  assert.deepEqual(variants.ear, ["fc22-int8"]);
  assert.deepEqual(variants.read, ["v1-int8"]);
  for (const [fam, expVar, expLen] of [["voice", "v2-lite-int8", 2], ["sense", "v2-pure-int8", 4], ["ear", "fc22-int8", 2], ["read", "v1-int8", 3]]) {
    const def = webPkg.resolveManifestVariant(manifest, fam);
    assert.equal(def.variant, expVar);
    assert.equal(def.files.length, expLen);
  }
  assert.equal(webPkg.resolveManifestVariant(manifest, "voice", "v2-pro-int8").variant, "v2-pro-int8");
  assert.equal(webPkg.resolveManifestVariant(manifest, "voice").mirrorsByFile["shobdo-voice-v2-lite-int8.onnx"].length, 2);
  assert.throws(() => webPkg.resolveManifestVariant(manifest, "voice", "nonexistent"), /Unknown variant/);
  assert.throws(() => webPkg.resolveManifestVariant(manifest, "video"), /Unknown Shobdo modality/);
  const tamper = (fn, re) => { const m = structuredClone(rawManifest); fn(m); assert.throws(() => webPkg.parseManifestV2(m), re); };
  tamper((m) => { m.families.ear["fc22-int8"].files[0].hf_url = "https://evil.example/ear.onnx"; }, /allowlist/);
  tamper((m) => { m.families.read["v1-int8"].files[0].filename = "../escape.onnx"; }, /Invalid manifest filename/);
  tamper((m) => { m.families.voice["v2-lite-int8"].files[0].bytes = 30_000_000; }, /byte size out of bounds/);
});

test("@shobdo/web: SHA-256 verification helpers handle ArrayBuffer, Uint8Array subarrays, and fail-closed errors", async () => {
  const bytes = new TextEncoder().encode("shobdo");
  const expected = "fa38d6a0ee6e973fd3190f5e0323a18c33e670816f815700928564683a9f6014";
  assert.equal(await webPkg.sha256Hex(bytes.buffer), expected);
  assert.equal(await webPkg.verifySha256Hex(bytes.buffer, expected), true);
  assert.equal(await webPkg.verifySha256Hex(bytes.buffer, expected.toUpperCase()), true);
  for (const bad of ["0".repeat(64), "not-hex", "z".repeat(64)]) assert.equal(await webPkg.verifySha256Hex(bytes.buffer, bad), false);
  const padded = new Uint8Array(bytes.length + 6).fill(0xff);
  padded.set(bytes, 3);
  const sub = padded.subarray(3, 3 + bytes.length);
  assert.equal(await webPkg.verifySha256Hex(sub, expected), true);
  await assert.doesNotReject(webPkg.assertSha256Hex(sub, expected));
  await assert.rejects(webPkg.assertSha256Hex(sub, "0".repeat(64)), /ERR_HASH_MISMATCH/);
  await assert.rejects(webPkg.assertSha256Hex(sub, "short"), /ERR_HASH_INVALID/);
});

test("@shobdo/web: re-exports CalibratedRepairGuard, CompactBigramLM, and shipped v1.0.0 model revisions", async () => {
  const webGuard = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/repair_guard.js")).href);
  const webLmMod = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/ear_lm.js")).href);
  const [earMeta, readMeta, rawLmJson] = ["shobdo-ear-meta.json", "shobdo-read-meta.json", "shobdo-ear-lm-v1.json"].map((f) => readJson(`web/models/${f}`));
  assert.equal(webPkg.EAR_MODEL_VERSION, "1.3"); assert.equal(webPkg.READ_MODEL_VERSION, "2.3");
  assert.equal(webPkg.EAR_LM_ARTIFACT_FILENAME, "shobdo-ear-lm-v1.json");
  assert.equal(String(earMeta.version), webPkg.EAR_MODEL_VERSION); assert.equal(String(readMeta.version), webPkg.READ_MODEL_VERSION);
  assert.deepEqual(webPkg.SHIPPED_MODEL_REVISIONS, { voice: "2.0", sense: "2.0", ear: "1.3", read: "2.3", earLmArtifact: "shobdo-ear-lm-v1.json" });
  assert.equal(webPkg.DEFAULT_CONF_THRESHOLD, 0.60); assert.equal(webPkg.DEFAULT_MAX_EDIT_RATIO, 0.08);
  assert.equal(webPkg.isValidBengaliNfc("বা\u09be\u09beংলা"), false); assert.equal(webPkg.isValidBengaliNfc("বাংলাদেশ"), true);
  for (const [raw, cand, conf] of [
    ["আমি আজ সকালে বাড়ি যাব", "ভিন্ন বাক্য", 0.65], ["\u09bfবাংলাদেশ আজ অনেক এগিয়ে", "বাংলাদেশ আজ অনেক এগিয়ে", 0.99],
    ["আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব", "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব", 0.50],
    ["আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে", "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে", 0.55],
  ]) assert.deepEqual(webPkg.calibratedRepairDecision(raw, cand, conf), webGuard.evaluateRepairGuard(raw, cand, conf));
  assert.equal(webPkg.DEFAULT_LM_WEIGHT, 0.10); assert.equal(webPkg.DEFAULT_WORD_BONUS, 0.20);
  const [tsLm, jsLm] = [webPkg.CompactBigramLM.fromDict(rawLmJson), webLmMod.CompactBigramLM.fromDict(rawLmJson)];
  assert.equal(tsLm.vocabSize, jsLm.vocabSize); assert.equal(tsLm.bigramCount, jsLm.bigramCount);
  assert.equal(tsLm.score("এই কাজ করা হয়েছে", true), jsLm.score("এই কাজ করা হয়েছে", true));
  const hyps = [["এই কাজ কড়া হইছে", -2.10], ["এই কাজ করা হয়েছে", -2.25], ["বাড\u09bcি থেকে যায\u09bc", -1.90], ["বাড়ি থেকে যায়", -1.90]];
  assert.deepEqual(webPkg.rescoreCtcBeamHypotheses(hyps, tsLm, webPkg.DEFAULT_LM_WEIGHT, webPkg.DEFAULT_WORD_BONUS), webLmMod.rescoreCtcBeamHypotheses(hyps, jsLm, 0.10, 0.20));
});

test("@shobdo/web: ShobdoHttpClient covers all /v1/* endpoints, RFC-7578 multipart framing, and errors", async () => {
  const calls = [];
  const wavOut = new Uint8Array([82, 73, 70, 70, 36, 0, 0, 0, 87, 65, 86, 69]);
  const binaryWavIn = new Uint8Array([82, 73, 70, 70, 0x00, 0xff, 0x0d, 0x0a, 87, 65, 86, 69]);
  const pngIn = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const jsonRes = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });
  const wavB64 = Buffer.from(wavOut).toString("base64");
  const mockFetch = async (url, init = {}) => {
    const u = new URL(String(url));
    calls.push({ path: u.pathname + u.search, method: init.method ?? "GET", headers: init.headers ?? {}, body: init.body });
    if (u.pathname === "/v1/health") return jsonRes({ status: "ok", version: "1.0.0", schema_version: "2", uptime_s: 12.5, models_dir: "/models", loaded_modalities: ["voice", "sense", "ear", "read"], available_artifacts: 6, total_shipped_artifacts: 6, loopback_only: true });
    if (u.pathname === "/v1/models") return jsonRes({ object: "list", release_tag: "v1.0.0", models_dir: "/models", max_file_bytes: 30_000_000, data: [], artifacts: [] });
    if (u.pathname === "/v1/metrics") return u.searchParams.get("format") === "prometheus" ? new Response('shobdo_http_requests_total{endpoint="/v1/health"} 1\n', { status: 200 }) : jsonRes({ status: "ok", version: "1.0.0", schema_version: "2", uptime_s: 12.5, ring_size: 1024, total_requests: 3, total_errors: 0, endpoints: {} });
    if (u.pathname === "/v1/openapi.json") return jsonRes({ openapi: "3.1.0", info: { title: "Shobdo" }, paths: { "/v1/health": {} } });
    if (u.pathname === "/v1/audio/speech") return new Response(wavOut, { status: 200, headers: { "Content-Type": "audio/wav" } });
    if (u.pathname === "/v1/audio/transcriptions") {
      const s = new TextDecoder("latin1").decode(init.body);
      if (s.includes('name="response_format"\r\n\r\ntext\r\n')) return new Response("আমি বাংলায় গান গাই।", { status: 200 });
      if (s.includes('name="response_format"\r\n\r\nverbose_json\r\n')) return jsonRes({ task: "transcribe", language: "bn", duration: 0.2, text: "আমি বাংলায় গান গাই।", model: "shobdo-ear", audio_bytes: binaryWavIn.byteLength, lm_rescored: true, segments: [], nbest_lm: true, lm_weight: 0.10, word_bonus: 0.20 });
      return jsonRes({ text: "আমি বাংলায় গান গাই।", language: "bn", model: "shobdo-ear", lm_rescored: false });
    }
    if (u.pathname === "/v1/sense") return jsonRes({ output: "আমি বাংলায় গান গাই", mode: JSON.parse(String(init.body)).mode });
    if (u.pathname === "/v1/ocr") return jsonRes({ lines: [{ text: "বাংলা", conf: 0.98 }], text: "বাংলা" });
    if (u.pathname === "/v1/pipeline/speech-to-speech") return JSON.parse(String(init.body)).response_format === "wav" ? new Response(wavOut, { status: 200 }) : jsonRes({ ear_text: "আমি বাংলায় গান গাই", sense_text: "আমি বাংলায় গান গাই।", sample_rate: 24000, audio_wav_b64: wavB64, audio_bytes: wavOut.byteLength, sense_loaded: true });
    if (u.pathname === "/v1/pipeline/ocr-to-speech") return JSON.parse(String(init.body)).response_format === "wav" ? new Response(wavOut, { status: 200 }) : jsonRes({ lines: [{ text: "বাংলা", conf: 0.97 }], raw_text: "বাংলা", text: "বাংলা", sample_rate: 24000, audio_wav_b64: wavB64, audio_bytes: wavOut.byteLength, sense_loaded: true });
    return jsonRes({ error: "Unknown route" }, 404);
  };
  const client = new webPkg.ShobdoHttpClient({ baseUrl: "http://127.0.0.1:8080///", fetchFn: mockFetch, apiKey: "test-key", headers: { "X-Client": "shobdo-web-test" } });
  assert.equal(client.baseUrl, "http://127.0.0.1:8080");
  const health = await client.health();
  assert.equal(health.status, "ok"); assert.deepEqual(health.loaded_modalities, ["voice", "sense", "ear", "read"]);
  assert.equal(calls[0].headers["Authorization"], "Bearer test-key"); assert.equal(calls[0].headers["X-Client"], "shobdo-web-test");
  assert.equal((await client.models()).release_tag, "v1.0.0");
  assert.equal((await client.metrics()).total_requests, 3);
  assert.ok((await client.metrics("prometheus")).includes("shobdo_http_requests_total"));
  assert.equal((await client.openapi()).openapi, "3.1.0");
  const speechBytes = await client.speech({ input: "আমি বাংলায় গান গাই।", voice: "bd_female", speed: 1.05, pitch_shift: 0.1 });
  assert.ok(speechBytes instanceof Uint8Array); assert.deepEqual(speechBytes, wavOut);
  assert.deepEqual(JSON.parse(calls.find((c) => c.path === "/v1/audio/speech").body), { input: "আমি বাংলায় গান গাই।", voice: "bd_female", speed: 1.05, pitch_shift: 0.1 });
  const trVerbose = await client.transcriptions({ file: binaryWavIn, filename: "clip.wav", model: "shobdo-ear", language: "bn", response_format: "verbose_json", nbest_lm: true, lm_weight: 0.10, word_bonus: 0.20, beam_size: 8, sample_rate: 16000, boundary: "ShobdoWebBoundary42" });
  assert.equal(trVerbose.lm_rescored, true); assert.equal(trVerbose.task, "transcribe");
  const mpCall = calls.find((c) => c.path === "/v1/audio/transcriptions");
  assert.equal(mpCall.headers["Content-Type"], "multipart/form-data; boundary=ShobdoWebBoundary42");
  const rawMultipart = Buffer.from(mpCall.body);
  const mpText = rawMultipart.toString("latin1");
  assert.ok(mpText.startsWith("--ShobdoWebBoundary42\r\n") && mpText.endsWith("--ShobdoWebBoundary42--\r\n"));
  assert.ok(mpText.includes('Content-Disposition: form-data; name="file"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n'));
  assert.ok(rawMultipart.includes(Buffer.from(binaryWavIn)));
  for (const [k, v] of [["model", "shobdo-ear"], ["language", "bn"], ["response_format", "verbose_json"], ["nbest_lm", "true"], ["lm_weight", "0.1"], ["word_bonus", "0.2"], ["beam_size", "8"], ["sample_rate", "16000"]]) {
    assert.ok(mpText.includes(`--ShobdoWebBoundary42\r\nContent-Disposition: form-data; name="${k}"\r\n\r\n${v}\r\n`));
  }
  assert.equal(await client.transcriptions({ file: binaryWavIn, response_format: "text" }), "আমি বাংলায় গান গাই।");
  assert.equal((await client.transcriptions({ file: binaryWavIn, language: "bn" })).text, "আমি বাংলায় গান গাই।");
  assert.deepEqual(await client.sense({ text: "ami banglay gan gai", mode: "<bn>", beam_size: 4 }), { output: "আমি বাংলায় গান গাই", mode: "<bn>" });
  assert.equal((await client.ocr(pngIn)).text, "বাংলা");
  assert.equal((await client.ocr({ image: pngIn, contentType: "image/png" })).lines[0].conf, 0.98);
  assert.equal((await client.ocr({ image_b64: Buffer.from(pngIn).toString("base64") })).text, "বাংলা");
  assert.equal((await client.speechToSpeech({ audio: binaryWavIn, voice: "in_female", sense_mode: "<mix>", use_repair_guard: true })).sense_text, "আমি বাংলায় গান গাই।");
  assert.equal(JSON.parse(calls.find((c) => c.path === "/v1/pipeline/speech-to-speech").body).audio_b64, Buffer.from(binaryWavIn).toString("base64"));
  assert.deepEqual(await client.speechToSpeech({ audio: binaryWavIn, response_format: "wav" }), wavOut);
  assert.equal((await client.ocrToSpeech({ image: pngIn, conf_threshold: 0.92, voice: "bd_male", use_repair_guard: true })).text, "বাংলা");
  assert.deepEqual(await client.ocrToSpeech({ image: pngIn, response_format: "wav" }), wavOut);

  const errClient = new webPkg.ShobdoHttpClient({
    baseUrl: "http://127.0.0.1:8080",
    fetchFn: async (url) => {
      const p = new URL(String(url)).pathname;
      if (p === "/v1/sense") return jsonRes({ error: "Invalid sense mode" }, 400);
      if (p === "/v1/ocr") return jsonRes({ error: "Payload exceeds 25 MB limit" }, 413);
      if (p === "/v1/pipeline/speech-to-speech") return jsonRes({ error: "Missing engines", missing_engines: ["ear", "voice"] }, 503);
      return new Response("upstream crash", { status: 500 });
    },
  });
  await assert.rejects(errClient.sense({ text: "hi" }), (e) => e instanceof webPkg.ShobdoHttpError && e.status === 400 && e.endpoint === "/v1/sense" && /Invalid sense mode/.test(e.message));
  await assert.rejects(errClient.ocr(pngIn), (e) => e instanceof webPkg.ShobdoHttpError && e.status === 413);
  await assert.rejects(errClient.speechToSpeech({ audio: binaryWavIn }), (e) => e instanceof webPkg.ShobdoHttpError && e.status === 503 && JSON.stringify(e.missingEngines) === '["ear","voice"]');
  await assert.rejects(errClient.health(), (e) => e instanceof webPkg.ShobdoHttpError && e.status === 500 && /upstream crash/.test(e.message));
  await assert.rejects(client.speech({ input: "   " }), RangeError);
  await assert.rejects(client.speech({ input: "বাংলা", speed: 0 }), RangeError);
  await assert.rejects(client.transcriptions({ file: new Uint8Array(0) }), RangeError);
  await assert.rejects(client.transcriptions({ file: binaryWavIn, lm_weight: Number.NaN }), RangeError);
  assert.throws(() => webPkg.buildMultipartFormData([{ name: "a\r\nb", value: "x" }]), RangeError);
  assert.throws(() => webPkg.buildMultipartFormData([{ name: "a", value: "x" }], "bad boundary"), RangeError);
});

test("@shobdo/web: ShobdoHttpClient SSE streaming (senseStream & speechStream) and parseSseText", async () => {
  const sseFetch = async (url) => {
    const p = new URL(String(url)).pathname;
    const sse = p === "/v1/sense/stream" ? 'id: w1:0\nevent: chunk\ndata: {"index":0,"output":"শব্দ"}\n\nid: w1:done\nevent: done\ndata: {"chunks":1,"output":"শব্দ"}\n\n'
      : p === "/v1/audio/speech/stream" ? 'id: w2:0\nevent: audio_chunk\ndata: {"index":0,"audio_b64":"UklGRg=="}\n\nid: w2:done\nevent: done\ndata: {"total_chunks":1}\n\n' : null;
    return sse ? new Response(sse, { status: 200, headers: { "Content-Type": "text/event-stream" } }) : new Response("not found", { status: 404 });
  };
  const client = new webPkg.ShobdoHttpClient({ baseUrl: "http://127.0.0.1:8080", fetchFn: sseFetch });
  const snEvs = []; for await (const ev of client.senseStream({ text: "shobdo", mode: "<bn>" })) snEvs.push(ev);
  assert.equal(snEvs.length, 2); assert.equal(snEvs[1].data.output, "শব্দ");
  const spEvs = []; for await (const ev of client.speechStream({ input: "শব্দ।" })) spEvs.push(ev);
  assert.equal(spEvs.length, 2); assert.equal(spEvs[0].event, "audio_chunk");
});

test("@shobdo/web: Vibe, Rank, and Call-Center Audit wrappers + ShobdoHttpClient endpoints", async () => {
  assert.equal(webPkg.VIBE_ONNX_FILE, "shobdo-vibe-v1-int8.onnx");
  assert.equal(webPkg.RANK_ONNX_FILE, "shobdo-rank-v1-int8.onnx");
  assert.deepEqual(webPkg.VIBE_SENTIMENT_LABELS, ["negative", "neutral", "positive"]);
  assert.equal(webPkg.VIBE_EMOTION_LABELS.length, 7);
  assert.equal(webPkg.VIBE_REGISTER_LABELS.length, 4);
  const wavIn = new Uint8Array([82, 73, 70, 70, 36, 0, 0, 0, 87, 65, 86, 69]);
  const calls = [];
  const mockFetch = async (url, init = {}) => {
    const u = new URL(String(url));
    const body = JSON.parse(String(init.body));
    calls.push({ path: u.pathname, body });
    if (u.pathname === "/v1/vibe/analyze") {
      if (Array.isArray(body.texts)) {
        return new Response(JSON.stringify({ object: "list", model: "shobdo-vibe-v1", fallback_mode: true, results: body.texts.map(() => ({ sentiment: "positive", sentiment_probs: { positive: 0.9 }, emotion: "joy", emotion_probs: { joy: 0.8 }, register: "cholit", register_probs: { cholit: 0.9 }, urgency: 0.1, urgency_label: "low", pooled_dim: 192, latency_ms: 0.5, fallback_mode: true })) }), { status: 200 });
      }
      return new Response(JSON.stringify({ sentiment: "positive", sentiment_probs: { positive: 0.9 }, emotion: "joy", emotion_probs: { joy: 0.8 }, register: "cholit", register_probs: { cholit: 0.9 }, urgency: 0.12, urgency_label: "low", pooled_dim: 192, latency_ms: 0.4, fallback_mode: true, model: "shobdo-vibe-v1" }), { status: 200 });
    }
    if (u.pathname === "/v1/rerank") {
      return new Response(JSON.stringify({ object: "list", model: "shobdo-rank-v1", query: body.query, top_k: body.top_k ?? body.docs.length, fallback_mode: true, results: [{ index: 1, doc: body.docs[1], score: 2.1, prob: 0.89 }] }), { status: 200 });
    }
    if (u.pathname === "/v1/pipelines/call-audit") {
      return new Response(JSON.stringify({ object: "call_center_audit", pipeline: "call_center_audit", sample_rate: 16000, duration_s: 1.0, num_speakers: 1, speakers: ["SPK_00"], turns: [], transcript: "", redacted_transcript: "", vibe: { sentiment: "neutral", urgency: 0.1, urgency_label: "low" }, guard: { safe: true }, pii_count: 0, max_urgency: 0.1, escalation_recommended: false, latency_ms: 1.2 }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };
  const http = new webPkg.ShobdoHttpClient({ baseUrl: "http://127.0.0.1:8080", fetchFn: mockFetch });
  const vibeClient = new webPkg.ShobdoVibeClient(http);
  const rankClient = new webPkg.ShobdoRankClient(http);
  const v1 = await vibeClient.analyze("দারুণ সেবা ধন্যবাদ");
  assert.equal(v1.sentiment, "positive");
  const vb = await vibeClient.analyzeBatch(["ভালো", "খারাপ"]);
  assert.equal(vb.results.length, 2);
  const rk = await rankClient.rerank("dhaka rain", ["unrelated", "আজ ঢাকায় বৃষ্টি হচ্ছে"], 1);
  assert.equal(rk.results[0].index, 1);
  const audit = await http.callCenterAudit({ audio: wavIn, sample_rate: 16000, max_speakers: 4 });
  assert.equal(audit.pipeline, "call_center_audit");
  assert.equal(calls.length, 4);
  await assert.rejects(http.vibeAnalyze({ texts: [] }), RangeError);
  await assert.rejects(http.rerank({ query: " ", docs: ["a"] }), RangeError);
  await assert.rejects(http.rerank({ query: "q", docs: [] }), RangeError);
});

test("@shobdo/web: ModifiedKneserNeyLM gzip load, Char4GramBackoffLM, and bit-exact parity with web/src/kn_lm.js", async () => {
  const webKnMod = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/kn_lm.js")).href);
  const kn3GzBytes = fs.readFileSync(path.join(REPO_ROOT, "web/models/shobdo-ear-kn3-lm.json.gz"));
  const bigramBytes = fs.readFileSync(path.join(REPO_ROOT, "web/models/shobdo-ear-lm-v1.json"));
  assert.equal(webPkg.EAR_KN3_LM_ARTIFACT_FILENAME, "shobdo-ear-kn3-lm.json.gz");
  assert.equal(webPkg.DEFAULT_KN3_LM_WEIGHT, 0.20); assert.equal(webPkg.DEFAULT_KN3_WORD_BONUS, 0.15); assert.equal(webPkg.DEFAULT_CHAR_BACKOFF_WEIGHT, 0.70);
  const [tsKn3, tsKn3FromAb, jsKn3, tsBigram] = await Promise.all([
    webPkg.loadEarLmFromBytes(kn3GzBytes),
    webPkg.loadEarLmFromBytes(kn3GzBytes.buffer.slice(kn3GzBytes.byteOffset, kn3GzBytes.byteOffset + kn3GzBytes.byteLength)),
    webKnMod.loadEarLmFromBytes(kn3GzBytes),
    webPkg.loadEarLmFromBytes(bigramBytes),
  ]);
  assert.ok(tsKn3 instanceof webPkg.ModifiedKneserNeyLM && tsKn3FromAb instanceof webPkg.ModifiedKneserNeyLM);
  assert.ok(tsKn3.charLm instanceof webPkg.Char4GramBackoffLM && tsBigram instanceof webPkg.CompactBigramLM);
  assert.equal(tsKn3.vocabSize, jsKn3.vocabSize); assert.equal(tsKn3.bigramCount, jsKn3.bigramCount);
  assert.equal(tsKn3.trigramCount, jsKn3.trigramCount); assert.equal(tsKn3.charNgramCount, jsKn3.charNgramCount);
  assert.ok(tsKn3.vocabSize >= 30000 && tsKn3.trigramCount >= 30000);
  const probes = ["এই কাজ করা হয়েছে এবং তা থেকে অনেক মানুষ উপকৃত হবে", "বাড\u09bcি এবং গাড\u09bcি করে যায\u09bc", "ফ্লেউর্সবন অপরিচিতনামকরণ চাঁদপুরবাসী", "ক\u09cd\u09cdষ \u09beভুল \u09cdভুল ক\u09be\u09bfর", "constructor toString valueOf hasOwnProperty __proto__"];
  for (const cw of [0.0, 0.5, 0.7]) {
    for (const s of probes) {
      assert.equal(tsKn3.score(s, true, cw), jsKn3.score(s, true, cw));
      assert.equal(tsKn3.score(s, false, cw), jsKn3.score(s, false, cw));
    }
  }
  assert.ok(tsKn3.oovLogProb("ফ্লেউর্সবন", 0.7) > tsKn3.oovLogProb("ক\u09cd\u09cdষ\u09be\u09bf", 0.7));
  const hyps = [["এই কাজ কড়া হইছে", -2.10], ["এই কাজ করা হয়েছে", -2.25], ["বাড\u09bcি থেকে যায\u09bc", -1.90], ["বাড়ি থেকে যায়", -1.90], ["constructor __proto__", -2.40]];
  for (const cw of [0.0, 0.5, 0.7]) {
    assert.deepEqual(webPkg.rescoreCtcNbestWithKnLm(hyps, tsKn3, webPkg.DEFAULT_KN3_LM_WEIGHT, webPkg.DEFAULT_KN3_WORD_BONUS, cw), webKnMod.rescoreCtcNbestWithKnLm(hyps, jsKn3, 0.20, 0.15, cw));
  }
});
