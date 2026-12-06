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
