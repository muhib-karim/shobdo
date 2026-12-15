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
  if (fs.existsSync(distPath)) return import(pathToFileURL(distPath).href);
  return import(pathToFileURL(path.resolve(__dirname, "../src/index.ts")).href);
}

const webPkg = await loadPackage();

function readJson(relPath) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8"));
}

test("@shobdo/web: HTTPS URL allowlist accepts official mirrors and blocks http://, file://, SSRF IPs & lookalikes", () => {
  const allowedUrls = [
    "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-voice-v2-lite-int8.onnx",
    "https://objects.githubusercontent.com/github-production-release-asset/shobdo.onnx",
    "https://release-assets.githubusercontent.com/github-production-release-asset/shobdo.onnx",
    "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-voice-v2-lite-int8.onnx",
    "https://cdn-lfs.hf.co/repos/shobdo.onnx",
    "https://cdn-lfs-us-1.hf.co/repos/shobdo.onnx",
    "https://cas-bridge.xethub.hf.co/xet/blob/123",
    "https://GITHUB.COM./muhib-karim/shobdo",
  ];
  for (const url of allowedUrls) {
    assert.equal(webPkg.assertAllowedMirrorUrl(url).protocol, "https:");
  }

  const blockedUrls = [
    "http://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo.onnx",
    "http://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo.onnx",
    "http://cdn-lfs.hf.co/repos/shobdo.onnx",
    "file:///etc/passwd",
    "ftp://github.com/shobdo.onnx",
    "javascript:alert(1)",
    "data:application/octet-stream;base64,AA==",
    "https://127.0.0.1/shobdo.onnx",
    "https://169.254.169.254/latest/meta-data/",
    "https://[::1]/shobdo.onnx",
    "https://10.0.0.1/shobdo.onnx",
    "https://192.168.1.1/shobdo.onnx",
    "https://localhost/shobdo.onnx",
    "https://evil.example/shobdo.onnx",
    "https://evilhf.co/shobdo.onnx",
    "https://hf.co/shobdo.onnx",
    "https://cdn-lfs.hf.co.evil.com/shobdo.onnx",
    "https://user:pass@github.com/shobdo.onnx",
    "https://github.com:8443/shobdo.onnx",
    "not-a-url",
  ];
  for (const url of blockedUrls) {
    assert.throws(() => webPkg.assertAllowedMirrorUrl(url), /allowlist/, `Expected rejection for ${url}`);
  }

  for (const badHost of ["", ".hf.co", "a..b.hf.co", "-bad.hf.co", "bad-.hf.co", "bad_sub.hf.co", "hf.co", "127.0.0.1"]) {
    assert.equal(webPkg.isAllowedModelHost(badHost), false, `Host should be rejected: ${badHost}`);
  }
});

test("@shobdo/web: fetchAllowedMirror validates every redirect hop and blocks untrusted/SSRF/downgrade redirects", async () => {
  const payload = new TextEncoder().encode("shobdo-onnx-bytes");
  const payloadSha = crypto.createHash("sha256").update(payload).digest("hex");

  // 1. Valid redirect chain: huggingface.co -> cdn-lfs-us-1.hf.co -> 200
  const calls = [];
  const goodFetch = async (url, init) => {
    assert.equal(init?.redirect, "manual");
    calls.push(String(url));
    if (String(url).startsWith("https://huggingface.co/")) {
      return new Response(null, {
        status: 302,
        headers: { location: "https://cdn-lfs-us-1.hf.co/repos/shobdo-voice-v2-lite-int8.onnx" },
      });
    }
    return new Response(payload, { status: 200, headers: { "content-length": String(payload.byteLength) } });
  };

  const res = await webPkg.fetchAllowedMirror(
    "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-voice-v2-lite-int8.onnx",
    { fetchFn: goodFetch, expectedSha256: payloadSha }
  );
  assert.equal(res.redirects, 1);
  assert.equal(res.url, "https://cdn-lfs-us-1.hf.co/repos/shobdo-voice-v2-lite-int8.onnx");
  assert.equal(res.buffer.byteLength, payload.byteLength);
  assert.equal(calls.length, 2);

  // 2. Untrusted external redirect -> blocked before following
  let followedEvil = false;
  const evilRedirectFetch = async (url) => {
    if (String(url).includes("evil.example")) followedEvil = true;
    return new Response(null, { status: 302, headers: { location: "https://evil.example/payload.onnx" } });
  };
  await assert.rejects(
    webPkg.fetchAllowedMirror("https://huggingface.co/muhib-karim/shobdo/resolve/main/m.onnx", {
      fetchFn: evilRedirectFetch,
    }),
    /allowlist/
  );
  assert.equal(followedEvil, false);

  // 3. SSRF metadata redirect -> blocked
  const ssrfRedirectFetch = async () =>
    new Response(null, { status: 307, headers: { location: "http://169.254.169.254/latest/meta-data/" } });
  await assert.rejects(
    webPkg.fetchAllowedMirror("https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/m.onnx", {
      fetchFn: ssrfRedirectFetch,
    }),
    /allowlist/
  );

  // 4. HTTP downgrade redirect -> blocked
  const downgradeFetch = async () =>
    new Response(null, { status: 302, headers: { location: "http://objects.githubusercontent.com/m.onnx" } });
  await assert.rejects(
    webPkg.fetchAllowedMirror("https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/m.onnx", {
      fetchFn: downgradeFetch,
    }),
    /allowlist/
  );

  // 5. Redirect loop -> blocked
  const loopFetch = async () =>
    new Response(null, { status: 302, headers: { location: "https://cdn-lfs.hf.co/loop" } });
  await assert.rejects(
    webPkg.fetchAllowedMirror("https://huggingface.co/loop", { fetchFn: loopFetch, maxRedirects: 2 }),
    /Exceeded maximum redirects/
  );

  // 6. Oversized payload >= 30 MB -> blocked
  const hugeFetch = async () =>
    new Response(new Uint8Array(8), { status: 200, headers: { "content-length": String(webPkg.MAX_EDGE_ONNX_BYTES) } });
  await assert.rejects(
    webPkg.fetchAllowedMirror("https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/big.onnx", {
      fetchFn: hugeFetch,
    }),
    /edge cap/
  );

  // 7. Tampered SHA-256 -> ERR_HASH_MISMATCH
  await assert.rejects(
    webPkg.fetchAllowedMirror("https://huggingface.co/muhib-karim/shobdo/resolve/main/m.onnx", {
      fetchFn: goodFetch,
      expectedSha256: "0".repeat(64),
    }),
    /ERR_HASH_MISMATCH/
  );
});

test("@shobdo/web: manifest v2 parsing and 4-modality variant resolution (voice, sense, ear, read)", () => {
  const rawManifest = readJson("web/models/manifest.v2.json");
  const manifest = webPkg.parseManifestV2(rawManifest);
  assert.equal(manifest.schema_version, 2);
  assert.equal(manifest.license, "Apache-2.0");
  assert.equal(manifest.max_file_bytes, 30_000_000);

  const variants = webPkg.listManifestVariants(manifest);
  assert.deepEqual(variants.voice.sort(), ["full", "lite", "v2-lite-int8", "v2-pro-int8"]);
  assert.deepEqual(variants.sense.sort(), ["default", "v2-pure-int8"]);
  assert.deepEqual(variants.ear, ["fc22-int8"]);
  assert.deepEqual(variants.read, ["v1-int8"]);

  // Resolve defaults across all 4 modalities
  const voiceDef = webPkg.resolveManifestVariant(manifest, "voice");
  assert.equal(voiceDef.variant, "v2-lite-int8");
  assert.equal(voiceDef.entry.schema_version, 2);
  assert.equal(voiceDef.files.length, 2);
  assert.ok(voiceDef.mirrorsByFile["shobdo-voice-v2-lite-int8.onnx"].length === 2);

  const voicePro = webPkg.resolveManifestVariant(manifest, "voice", "v2-pro-int8");
  assert.equal(voicePro.variant, "v2-pro-int8");

  const senseDef = webPkg.resolveManifestVariant(manifest, "sense");
  assert.equal(senseDef.variant, "v2-pure-int8");
  assert.equal(senseDef.files.length, 4);

  const earDef = webPkg.resolveManifestVariant(manifest, "ear");
  assert.equal(earDef.variant, "fc22-int8");
  assert.equal(earDef.files.length, 2);

  const readDef = webPkg.resolveManifestVariant(manifest, "read");
  assert.equal(readDef.variant, "v1-int8");
  assert.equal(readDef.files.length, 3);

  // Fail-closed validation checks
  assert.throws(() => webPkg.resolveManifestVariant(manifest, "voice", "nonexistent"), /Unknown variant/);
  assert.throws(() => webPkg.resolveManifestVariant(manifest, "video"), /Unknown Shobdo modality/);

  const badUrlManifest = structuredClone(rawManifest);
  badUrlManifest.families.ear["fc22-int8"].files[0].hf_url = "https://evil.example/ear.onnx";
  assert.throws(() => webPkg.parseManifestV2(badUrlManifest), /allowlist/);

  const badTraversalManifest = structuredClone(rawManifest);
  badTraversalManifest.families.read["v1-int8"].files[0].filename = "../escape.onnx";
  assert.throws(() => webPkg.parseManifestV2(badTraversalManifest), /Invalid manifest filename/);

  const oversizedManifest = structuredClone(rawManifest);
  oversizedManifest.families.voice["v2-lite-int8"].files[0].bytes = 30_000_000;
  assert.throws(() => webPkg.parseManifestV2(oversizedManifest), /byte size out of bounds/);
});

test("@shobdo/web: SHA-256 verification helpers handle ArrayBuffer, Uint8Array subarrays, and fail-closed errors", async () => {
  const bytes = new TextEncoder().encode("shobdo");
  const expected = "fa38d6a0ee6e973fd3190f5e0323a18c33e670816f815700928564683a9f6014";

  assert.equal(await webPkg.sha256Hex(bytes.buffer), expected);
  assert.equal(await webPkg.verifySha256Hex(bytes.buffer, expected), true);
  assert.equal(await webPkg.verifySha256Hex(bytes.buffer, expected.toUpperCase()), true);
  assert.equal(await webPkg.verifySha256Hex(bytes.buffer, "0".repeat(64)), false);
  assert.equal(await webPkg.verifySha256Hex(bytes.buffer, "not-hex"), false);
  assert.equal(await webPkg.verifySha256Hex(bytes.buffer, "z".repeat(64)), false);

  // Subarray with non-zero byteOffset must hash ONLY its slice, not the full parent ArrayBuffer
  const padded = new Uint8Array(bytes.length + 6);
  padded.fill(0xff);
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
  const earMeta = readJson("web/models/shobdo-ear-meta.json");
  const readMeta = readJson("web/models/shobdo-read-meta.json");
  const rawLmJson = readJson("web/models/shobdo-ear-lm-v1.json");

  assert.equal(webPkg.EAR_MODEL_VERSION, "1.3");
  assert.equal(webPkg.READ_MODEL_VERSION, "2.2");
  assert.equal(webPkg.EAR_LM_ARTIFACT_FILENAME, "shobdo-ear-lm-v1.json");
  assert.equal(String(earMeta.version), webPkg.EAR_MODEL_VERSION);
  assert.equal(String(readMeta.version), webPkg.READ_MODEL_VERSION);
  assert.deepEqual(webPkg.SHIPPED_MODEL_REVISIONS, {
    voice: "2.0",
    sense: "2.0",
    ear: "1.3",
    read: "2.2",
    earLmArtifact: "shobdo-ear-lm-v1.json",
  });

  // CalibratedRepairGuard parity check
  assert.equal(webPkg.DEFAULT_CONF_THRESHOLD, 0.60);
  assert.equal(webPkg.DEFAULT_MAX_EDIT_RATIO, 0.08);
  assert.equal(webPkg.isValidBengaliNfc("বা\u09be\u09beংলা"), false);
  assert.equal(webPkg.isValidBengaliNfc("বাংলাদেশ"), true);

  const probeCases = [
    ["আমি আজ সকালে বাড়ি যাব", "ভিন্ন বাক্য", 0.65],
    ["\u09bfবাংলাদেশ আজ অনেক এগিয়ে", "বাংলাদেশ আজ অনেক এগিয়ে", 0.99],
    [
      "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব",
      "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব",
      0.50,
    ],
    ["আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে", "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে", 0.55],
  ];
  for (const [raw, cand, conf] of probeCases) {
    assert.deepEqual(
      webPkg.calibratedRepairDecision(raw, cand, conf),
      webGuard.evaluateRepairGuard(raw, cand, conf)
    );
  }

  // CompactBigramLM parity check against real web/models/shobdo-ear-lm-v1.json
  assert.equal(webPkg.DEFAULT_LM_WEIGHT, 0.10);
  assert.equal(webPkg.DEFAULT_WORD_BONUS, 0.20);
  const tsLm = webPkg.CompactBigramLM.fromDict(rawLmJson);
  const jsLm = webLmMod.CompactBigramLM.fromDict(rawLmJson);
  assert.equal(tsLm.vocabSize, jsLm.vocabSize);
  assert.equal(tsLm.bigramCount, jsLm.bigramCount);
  assert.equal(tsLm.score("এই কাজ করা হয়েছে", true), jsLm.score("এই কাজ করা হয়েছে", true));
  const hyps = [
    ["এই কাজ কড়া হইছে", -2.10],
    ["এই কাজ করা হয়েছে", -2.25],
    ["বাড\u09bcি থেকে যায\u09bc", -1.90],
    ["বাড়ি থেকে যায়", -1.90],
  ];
  assert.deepEqual(
    webPkg.rescoreCtcBeamHypotheses(hyps, tsLm, webPkg.DEFAULT_LM_WEIGHT, webPkg.DEFAULT_WORD_BONUS),
    webLmMod.rescoreCtcBeamHypotheses(hyps, jsLm, 0.10, 0.20)
  );
});

test("@shobdo/web: ShobdoHttpClient covers all /v1/* endpoints, RFC-7578 multipart framing, and errors", async () => {
  const calls = [];
  const wavOut = new Uint8Array([82, 73, 70, 70, 36, 0, 0, 0, 87, 65, 86, 69]);
  const binaryWavIn = new Uint8Array([82, 73, 70, 70, 0x00, 0xff, 0x0d, 0x0a, 87, 65, 86, 69]);
  const pngIn = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

  const mockFetch = async (url, init = {}) => {
    const u = new URL(String(url));
    const headers = init.headers ?? {};
    calls.push({ path: u.pathname + u.search, method: init.method ?? "GET", headers, body: init.body });

    if (u.pathname === "/v1/health") {
      return new Response(
        JSON.stringify({
          status: "ok",
          version: "1.0.0",
          schema_version: "2",
          uptime_s: 12.5,
          models_dir: "/models",
          loaded_modalities: ["voice", "sense", "ear", "read"],
          available_artifacts: 6,
          total_shipped_artifacts: 6,
          loopback_only: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.pathname === "/v1/models") {
      return new Response(
        JSON.stringify({
          object: "list",
          release_tag: "v1.0.0",
          models_dir: "/models",
          max_file_bytes: 30_000_000,
          data: [],
          artifacts: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.pathname === "/v1/metrics") {
      if (u.searchParams.get("format") === "prometheus") {
        return new Response('shobdo_http_requests_total{endpoint="/v1/health"} 1\n', {
          status: 200,
          headers: { "Content-Type": "text/plain; version=0.0.4; charset=utf-8" },
        });
      }
      return new Response(
        JSON.stringify({
          status: "ok",
          version: "1.0.0",
          schema_version: "2",
          uptime_s: 12.5,
          ring_size: 1024,
          total_requests: 3,
          total_errors: 0,
          endpoints: {},
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.pathname === "/v1/openapi.json") {
      return new Response(
        JSON.stringify({ openapi: "3.1.0", info: { title: "Shobdo" }, paths: { "/v1/health": {} } }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.pathname === "/v1/audio/speech") {
      return new Response(wavOut, { status: 200, headers: { "Content-Type": "audio/wav" } });
    }
    if (u.pathname === "/v1/audio/transcriptions") {
      const bodyStr = new TextDecoder("latin1").decode(init.body);
      if (bodyStr.includes('name="response_format"\r\n\r\ntext\r\n')) {
        return new Response("আমি বাংলায় গান গাই।", {
          status: 200,
          headers: { "Content-Type": "text/plain; charset=utf-8" },
        });
      }
      if (bodyStr.includes('name="response_format"\r\n\r\nverbose_json\r\n')) {
        return new Response(
          JSON.stringify({
            task: "transcribe",
            language: "bn",
            duration: 0.2,
            text: "আমি বাংলায় গান গাই।",
            model: "shobdo-ear",
            audio_bytes: binaryWavIn.byteLength,
            lm_rescored: true,
            segments: [],
            nbest_lm: true,
            lm_weight: 0.10,
            word_bonus: 0.20,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({ text: "আমি বাংলায় গান গাই।", language: "bn", model: "shobdo-ear", lm_rescored: false }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.pathname === "/v1/sense") {
      const parsed = JSON.parse(String(init.body));
      return new Response(JSON.stringify({ output: "আমি বাংলায় গান গাই", mode: parsed.mode }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (u.pathname === "/v1/ocr") {
      return new Response(
        JSON.stringify({ lines: [{ text: "বাংলা", conf: 0.98 }], text: "বাংলা" }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.pathname === "/v1/pipeline/speech-to-speech") {
      const parsed = JSON.parse(String(init.body));
      if (parsed.response_format === "wav") {
        return new Response(wavOut, { status: 200, headers: { "Content-Type": "audio/wav" } });
      }
      return new Response(
        JSON.stringify({
          ear_text: "আমি বাংলায় গান গাই",
          sense_text: "আমি বাংলায় গান গাই।",
          sample_rate: 24000,
          audio_wav_b64: Buffer.from(wavOut).toString("base64"),
          audio_bytes: wavOut.byteLength,
          sense_loaded: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (u.pathname === "/v1/pipeline/ocr-to-speech") {
      const parsed = JSON.parse(String(init.body));
      if (parsed.response_format === "wav") {
        return new Response(wavOut, { status: 200, headers: { "Content-Type": "audio/wav" } });
      }
      return new Response(
        JSON.stringify({
          lines: [{ text: "বাংলা", conf: 0.97 }],
          raw_text: "বাংলা",
          text: "বাংলা",
          sample_rate: 24000,
          audio_wav_b64: Buffer.from(wavOut).toString("base64"),
          audio_bytes: wavOut.byteLength,
          sense_loaded: true,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    return new Response(JSON.stringify({ error: "Unknown route" }), { status: 404 });
  };

  const client = new webPkg.ShobdoHttpClient({
    baseUrl: "http://127.0.0.1:8080///",
    fetchFn: mockFetch,
    apiKey: "test-key",
    headers: { "X-Client": "shobdo-web-test" },
  });
  assert.equal(client.baseUrl, "http://127.0.0.1:8080");

  // 1-4: GET endpoints
  const health = await client.health();
  assert.equal(health.status, "ok");
  assert.deepEqual(health.loaded_modalities, ["voice", "sense", "ear", "read"]);
  assert.equal(calls[0].headers["Authorization"], "Bearer test-key");
  assert.equal(calls[0].headers["X-Client"], "shobdo-web-test");

  const models = await client.models();
  assert.equal(models.object, "list");
  assert.equal(models.release_tag, "v1.0.0");

  const metricsJson = await client.metrics();
  assert.equal(metricsJson.total_requests, 3);
  const metricsProm = await client.metrics("prometheus");
  assert.ok(metricsProm.includes("shobdo_http_requests_total"));

  const openapi = await client.openapi();
  assert.equal(openapi.openapi, "3.1.0");

  // 5: /v1/audio/speech returns Uint8Array
  const speechBytes = await client.speech({
    input: "আমি বাংলায় গান গাই।",
    voice: "bd_female",
    speed: 1.05,
    pitch_shift: 0.1,
  });
  assert.ok(speechBytes instanceof Uint8Array);
  assert.deepEqual(speechBytes, wavOut);
  const speechCall = calls.find((c) => c.path === "/v1/audio/speech");
  assert.deepEqual(JSON.parse(speechCall.body), {
    input: "আমি বাংলায় গান গাই।",
    voice: "bd_female",
    speed: 1.05,
    pitch_shift: 0.1,
  });

  // 6: /v1/audio/transcriptions RFC-7578 multipart formatting (verbose_json + text + json)
  const trVerbose = await client.transcriptions({
    file: binaryWavIn,
    filename: "clip.wav",
    model: "shobdo-ear",
    language: "bn",
    response_format: "verbose_json",
    nbest_lm: true,
    lm_weight: 0.10,
    word_bonus: 0.20,
    beam_size: 8,
    sample_rate: 16000,
    boundary: "ShobdoWebBoundary42",
  });
  assert.equal(trVerbose.lm_rescored, true);
  assert.equal(trVerbose.task, "transcribe");

  const mpCall = calls.find((c) => c.path === "/v1/audio/transcriptions");
  assert.equal(mpCall.headers["Content-Type"], "multipart/form-data; boundary=ShobdoWebBoundary42");
  assert.ok(mpCall.body instanceof Uint8Array);
  const rawMultipart = Buffer.from(mpCall.body);
  const mpText = rawMultipart.toString("latin1");
  assert.ok(mpText.startsWith("--ShobdoWebBoundary42\r\n"));
  assert.ok(mpText.endsWith("--ShobdoWebBoundary42--\r\n"));
  assert.ok(mpText.includes('Content-Disposition: form-data; name="file"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n'));
  assert.ok(rawMultipart.includes(Buffer.from(binaryWavIn)), "Raw binary audio bytes must be preserved bit-for-bit");
  for (const [k, v] of [
    ["model", "shobdo-ear"],
    ["language", "bn"],
    ["response_format", "verbose_json"],
    ["nbest_lm", "true"],
    ["lm_weight", "0.1"],
    ["word_bonus", "0.2"],
    ["beam_size", "8"],
    ["sample_rate", "16000"],
  ]) {
    assert.ok(
      mpText.includes(`--ShobdoWebBoundary42\r\nContent-Disposition: form-data; name="${k}"\r\n\r\n${v}\r\n`),
      `Missing multipart field ${k}=${v}`
    );
  }

  const trText = await client.transcriptions({ file: binaryWavIn, response_format: "text" });
  assert.equal(trText, "আমি বাংলায় গান গাই।");
  const trJson = await client.transcriptions({ file: binaryWavIn, language: "bn" });
  assert.equal(trJson.text, "আমি বাংলায় গান গাই।");

  // 7: /v1/sense
  const senseOut = await client.sense({ text: "ami banglay gan gai", mode: "<bn>", beam_size: 4 });
  assert.deepEqual(senseOut, { output: "আমি বাংলায় গান গাই", mode: "<bn>" });

  // 8: /v1/ocr (raw Uint8Array, binary object with contentType, and base64 JSON)
  const ocrRaw = await client.ocr(pngIn);
  assert.equal(ocrRaw.text, "বাংলা");
  const ocrPng = await client.ocr({ image: pngIn, contentType: "image/png" });
  assert.equal(ocrPng.lines[0].conf, 0.98);
  const ocrB64 = await client.ocr({ image_b64: Buffer.from(pngIn).toString("base64") });
  assert.equal(ocrB64.text, "বাংলা");

  // 9: /v1/pipeline/speech-to-speech (json & wav)
  const s2sJson = await client.speechToSpeech({
    audio: binaryWavIn,
    voice: "in_female",
    sense_mode: "<mix>",
    use_repair_guard: true,
  });
  assert.equal(s2sJson.sense_text, "আমি বাংলায় গান গাই।");
  const s2sCall = calls.find((c) => c.path === "/v1/pipeline/speech-to-speech");
  assert.equal(JSON.parse(s2sCall.body).audio_b64, Buffer.from(binaryWavIn).toString("base64"));

  const s2sWav = await client.speechToSpeech({ audio: binaryWavIn, response_format: "wav" });
  assert.ok(s2sWav instanceof Uint8Array);
  assert.deepEqual(s2sWav, wavOut);

  // 10: /v1/pipeline/ocr-to-speech (json & wav)
  const o2sJson = await client.ocrToSpeech({
    image: pngIn,
    conf_threshold: 0.92,
    voice: "bd_male",
    use_repair_guard: true,
  });
  assert.equal(o2sJson.text, "বাংলা");
  const o2sWav = await client.ocrToSpeech({ image: pngIn, response_format: "wav" });
  assert.ok(o2sWav instanceof Uint8Array);
  assert.deepEqual(o2sWav, wavOut);

  // Error handling: 400, 413, 503 with missing_engines, and non-JSON 500
  const errFetch = async (url) => {
    const p = new URL(String(url)).pathname;
    if (p === "/v1/sense") {
      return new Response(JSON.stringify({ error: "Invalid sense mode" }), { status: 400 });
    }
    if (p === "/v1/ocr") {
      return new Response(JSON.stringify({ error: "Payload exceeds 25 MB limit" }), { status: 413 });
    }
    if (p === "/v1/pipeline/speech-to-speech") {
      return new Response(
        JSON.stringify({ error: "Missing engines", missing_engines: ["ear", "voice"] }),
        { status: 503 }
      );
    }
    return new Response("upstream crash", { status: 500 });
  };
  const errClient = new webPkg.ShobdoHttpClient({ baseUrl: "http://127.0.0.1:8080", fetchFn: errFetch });

  await assert.rejects(errClient.sense({ text: "hi" }), (err) => {
    assert.ok(err instanceof webPkg.ShobdoHttpError);
    assert.equal(err.status, 400);
    assert.equal(err.endpoint, "/v1/sense");
    assert.match(err.message, /Invalid sense mode/);
    return true;
  });
  await assert.rejects(errClient.ocr(pngIn), (err) => {
    assert.ok(err instanceof webPkg.ShobdoHttpError);
    assert.equal(err.status, 413);
    return true;
  });
  await assert.rejects(errClient.speechToSpeech({ audio: binaryWavIn }), (err) => {
    assert.ok(err instanceof webPkg.ShobdoHttpError);
    assert.equal(err.status, 503);
    assert.deepEqual(err.missingEngines, ["ear", "voice"]);
    return true;
  });
  await assert.rejects(errClient.health(), (err) => {
    assert.ok(err instanceof webPkg.ShobdoHttpError);
    assert.equal(err.status, 500);
    assert.match(err.message, /upstream crash/);
    return true;
  });

  // Fail-closed client-side input & multipart validation
  await assert.rejects(client.speech({ input: "   " }), RangeError);
  await assert.rejects(client.speech({ input: "বাংলা", speed: 0 }), RangeError);
  await assert.rejects(client.transcriptions({ file: new Uint8Array(0) }), RangeError);
  await assert.rejects(client.transcriptions({ file: binaryWavIn, lm_weight: Number.NaN }), RangeError);
  assert.throws(() => webPkg.buildMultipartFormData([{ name: "a\r\nb", value: "x" }]), RangeError);
  assert.throws(() => webPkg.buildMultipartFormData([{ name: "a", value: "x" }], "bad boundary"), RangeError);
});

test("@shobdo/web: ShobdoHttpClient SSE streaming (senseStream & speechStream) and parseSseText", async () => {
  const sseFetch = async (url) => {
    const u = new URL(String(url));
    if (u.pathname === "/v1/sense/stream") {
      const sse =
        'id: w1:0\nevent: chunk\ndata: {"index":0,"output":"শব্দ"}\n\n' +
        'id: w1:done\nevent: done\ndata: {"chunks":1,"output":"শব্দ"}\n\n';
      return new Response(sse, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    if (u.pathname === "/v1/audio/speech/stream") {
      const sse =
        'id: w2:0\nevent: audio_chunk\ndata: {"index":0,"audio_b64":"UklGRg=="}\n\n' +
        'id: w2:done\nevent: done\ndata: {"total_chunks":1}\n\n';
      return new Response(sse, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    return new Response("not found", { status: 404 });
  };
  const client = new webPkg.ShobdoHttpClient({ baseUrl: "http://127.0.0.1:8080", fetchFn: sseFetch });
  const snEvs = [];
  for await (const ev of client.senseStream({ text: "shobdo", mode: "<bn>" })) snEvs.push(ev);
  assert.equal(snEvs.length, 2);
  assert.equal(snEvs[1].data.output, "শব্দ");

  const spEvs = [];
  for await (const ev of client.speechStream({ input: "শব্দ।" })) spEvs.push(ev);
  assert.equal(spEvs.length, 2);
  assert.equal(spEvs[0].event, "audio_chunk");
});

test("@shobdo/web: ModifiedKneserNeyLM gzip load, Char4GramBackoffLM, and bit-exact parity with web/src/kn_lm.js", async () => {
  const webKnMod = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/kn_lm.js")).href);
  const kn3GzBytes = fs.readFileSync(path.join(REPO_ROOT, "web/models/shobdo-ear-kn3-lm.json.gz"));
  const bigramBytes = fs.readFileSync(path.join(REPO_ROOT, "web/models/shobdo-ear-lm-v1.json"));

  assert.equal(webPkg.EAR_KN3_LM_ARTIFACT_FILENAME, "shobdo-ear-kn3-lm.json.gz");
  assert.equal(webPkg.DEFAULT_KN3_LM_WEIGHT, 0.20);
  assert.equal(webPkg.DEFAULT_KN3_WORD_BONUS, 0.15);
  assert.equal(webPkg.DEFAULT_CHAR_BACKOFF_WEIGHT, 0.70);

  // Auto-detect gzip KN3 (from Uint8Array and ArrayBuffer) and plain JSON bigram
  const tsKn3 = await webPkg.loadEarLmFromBytes(kn3GzBytes);
  const tsKn3FromAb = await webPkg.loadEarLmFromBytes(
    kn3GzBytes.buffer.slice(kn3GzBytes.byteOffset, kn3GzBytes.byteOffset + kn3GzBytes.byteLength)
  );
  const jsKn3 = await webKnMod.loadEarLmFromBytes(kn3GzBytes);
  const tsBigram = await webPkg.loadEarLmFromBytes(bigramBytes);

  assert.ok(tsKn3 instanceof webPkg.ModifiedKneserNeyLM);
  assert.ok(tsKn3FromAb instanceof webPkg.ModifiedKneserNeyLM);
  assert.ok(tsKn3.charLm instanceof webPkg.Char4GramBackoffLM);
  assert.ok(tsBigram instanceof webPkg.CompactBigramLM);
  assert.equal(tsKn3.vocabSize, jsKn3.vocabSize);
  assert.equal(tsKn3.bigramCount, jsKn3.bigramCount);
  assert.equal(tsKn3.trigramCount, jsKn3.trigramCount);
  assert.equal(tsKn3.charNgramCount, jsKn3.charNgramCount);
  assert.ok(tsKn3.vocabSize >= 30000);
  assert.ok(tsKn3.trigramCount >= 30000);

  // Bit-exact scoring parity across cw in {0.0, 0.5, 0.7}, OOV proper nouns, orthography glitches, and prototype keys
  const probes = [
    "এই কাজ করা হয়েছে এবং তা থেকে অনেক মানুষ উপকৃত হবে",
    "বাড\u09bcি এবং গাড\u09bcি করে যায\u09bc",
    "ফ্লেউর্সবন অপরিচিতনামকরণ চাঁদপুরবাসী",
    "ক\u09cd\u09cdষ \u09beভুল \u09cdভুল ক\u09be\u09bfর",
    "constructor toString valueOf hasOwnProperty __proto__",
  ];
  for (const cw of [0.0, 0.5, 0.7]) {
    for (const s of probes) {
      assert.equal(tsKn3.score(s, true, cw), jsKn3.score(s, true, cw));
      assert.equal(tsKn3.score(s, false, cw), jsKn3.score(s, false, cw));
    }
  }
  // Valid unseen Bangla word beats malformed double-hasanta CTC glitch under char backoff
  assert.ok(
    tsKn3.oovLogProb("ফ্লেউর্সবন", 0.7) > tsKn3.oovLogProb("ক\u09cd\u09cdষ\u09be\u09bf", 0.7),
    "Char4GramBackoffLM must rank valid OOV above malformed CTC glitch"
  );

  // N-best rescoring parity across cw values
  const hyps = [
    ["এই কাজ কড়া হইছে", -2.10],
    ["এই কাজ করা হয়েছে", -2.25],
    ["বাড\u09bcি থেকে যায\u09bc", -1.90],
    ["বাড়ি থেকে যায়", -1.90],
    ["constructor __proto__", -2.40],
  ];
  for (const cw of [0.0, 0.5, 0.7]) {
    assert.deepEqual(
      webPkg.rescoreCtcNbestWithKnLm(hyps, tsKn3, webPkg.DEFAULT_KN3_LM_WEIGHT, webPkg.DEFAULT_KN3_WORD_BONUS, cw),
      webKnMod.rescoreCtcNbestWithKnLm(hyps, jsKn3, 0.20, 0.15, cw)
    );
  }
});
