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
  if (fs.existsSync(distPath)) return import(pathToFileURL(distPath).href);
  return import(pathToFileURL(path.resolve(__dirname, "../src/index.ts")).href);
}

const nodePkg = await loadPackage();

function readJson(relPath) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8"));
}

test("@shobdo/node: URL allowlist security blocks http://, file://, SSRF IPs, credentials, ports & malformed hosts", () => {
  const allowed = [
    "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-ear-fc22-int8.onnx",
    "https://objects.githubusercontent.com/release/shobdo.onnx",
    "https://release-assets.githubusercontent.com/release/shobdo.onnx",
    "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-ear-fc22-int8.onnx",
    "https://cdn-lfs.hf.co/repos/shobdo.onnx",
    "https://cdn-lfs-us-1.hf.co/repos/shobdo.onnx",
    "https://cas-bridge.xethub.hf.co/xet/blob",
  ];
  for (const url of allowed) {
    assert.equal(nodePkg.assertAllowedMirrorUrl(url).protocol, "https:");
  }

  const blocked = [
    "http://github.com/muhib-karim/shobdo/releases/download/v1.0.0/m.onnx",
    "http://huggingface.co/muhib-karim/shobdo/resolve/main/m.onnx",
    "file:///etc/hosts",
    "ftp://huggingface.co/m.onnx",
    "https://127.0.0.1/m.onnx",
    "https://169.254.169.254/latest/meta-data/",
    "https://[::1]/m.onnx",
    "https://10.0.0.5/m.onnx",
    "https://localhost/m.onnx",
    "https://evil.example/m.onnx",
    "https://evilhf.co/m.onnx",
    "https://hf.co/m.onnx",
    "https://cdn-lfs.hf.co.evil.com/m.onnx",
    "https://-bad.hf.co/m.onnx",
    "https://bad_label.hf.co/m.onnx",
    "https://alice:secret@github.com/m.onnx",
    "https://github.com:8080/m.onnx",
  ];
  for (const url of blocked) {
    assert.throws(() => nodePkg.assertAllowedMirrorUrl(url), /allowlist/, `Expected rejection for ${url}`);
  }
});

test("@shobdo/node: fetchAllowedMirror validates every redirect hop and verifies SHA-256", async () => {
  const bytes = fs.readFileSync(path.join(REPO_ROOT, "web/models/shobdo-voice-v2-lite-int8.json"));
  const expectedSha = crypto.createHash("sha256").update(bytes).digest("hex");

  const okRedirectFetch = async (url, init) => {
    assert.equal(init?.redirect, "manual");
    if (String(url).startsWith("https://github.com/")) {
      return new Response(null, {
        status: 302,
        headers: { location: "https://objects.githubusercontent.com/assets/shobdo-voice-v2-lite-int8.json" },
      });
    }
    return new Response(bytes, { status: 200 });
  };

  const out = await nodePkg.fetchAllowedMirror(
    "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-voice-v2-lite-int8.json",
    { fetchFn: okRedirectFetch, expectedSha256: expectedSha }
  );
  assert.equal(out.redirects, 1);
  assert.equal(out.buffer.byteLength, bytes.byteLength);

  // Untrusted redirect blocked
  const badRedirectFetch = async () =>
    new Response(null, { status: 302, headers: { location: "https://attacker.invalid/p.onnx" } });
  await assert.rejects(
    nodePkg.fetchAllowedMirror("https://huggingface.co/muhib-karim/shobdo/resolve/main/p.onnx", {
      fetchFn: badRedirectFetch,
    }),
    /allowlist/
  );

  // SSRF IP redirect blocked
  const ssrfFetch = async () =>
    new Response(null, { status: 301, headers: { location: "https://127.0.0.1/internal" } });
  await assert.rejects(
    nodePkg.fetchAllowedMirror("https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/p.onnx", {
      fetchFn: ssrfFetch,
    }),
    /allowlist/
  );
});

test("@shobdo/node: parses both web/models/manifest.v2.json and shobdo/registry.v2.json for all 4 modalities", async () => {
  for (const rel of ["web/models/manifest.v2.json", "shobdo/registry.v2.json"]) {
    const manifest = nodePkg.parseManifestV2(readJson(rel));
    assert.equal(manifest.schema_version, 2);
    const listed = nodePkg.listManifestVariants(manifest);
    for (const fam of ["voice", "sense", "ear", "read"]) {
      assert.ok(listed[fam].length >= 1, `${rel} missing variants for ${fam}`);
      const resolved = nodePkg.resolveManifestVariant(manifest, fam);
      assert.equal(resolved.family, fam);
      assert.ok(resolved.files.length >= 1);
      for (const f of resolved.files) {
        assert.ok(resolved.mirrorsByFile[f.filename].length >= 1, `${rel} ${fam}/${f.filename} missing HTTPS mirrors`);
      }
    }
  }

  // Verify real shipped sidecar SHA-256 matches manifest.v2.json via @shobdo/node helper
  const manifest = nodePkg.parseManifestV2(readJson("web/models/manifest.v2.json"));
  const voiceV2 = nodePkg.resolveManifestVariant(manifest, "voice", "v2-lite-int8");
  const jsonEntry = voiceV2.files.find((f) => f.filename === "shobdo-voice-v2-lite-int8.json");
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
    if (String(url).endsWith("/health")) {
      return new Response(JSON.stringify({ status: "ok", version: "1.0.0" }), { status: 200 });
    }
    if (String(url).endsWith("/v1/audio/speech")) {
      return new Response(new Uint8Array([82, 73, 70, 70]), { status: 200 });
    }
    if (String(url).endsWith("/v1/sense")) {
      return new Response(JSON.stringify({ output: "আমি বাংলায় গান গাই" }), { status: 200 });
    }
    if (String(url).endsWith("/v1/audio/transcriptions")) {
      return new Response(JSON.stringify({ text: "হ্যালো", language: "bn" }), { status: 200 });
    }
    if (String(url).endsWith("/v1/ocr")) {
      return new Response(JSON.stringify({ text: "বাংলা", lines: [{ text: "বাংলা", conf: 0.99 }] }), { status: 200 });
    }
    return new Response("not found", { status: 404 });
  };
  try {
    const client = new nodePkg.ShobdoLocalClient({ baseUrl: "http://127.0.0.1:8080/" });
    assert.equal(client.baseUrl, "http://127.0.0.1:8080");
    assert.deepEqual(await client.health(), { status: "ok", version: "1.0.0" });
    const wav = await client.speakWav("আমি বাংলায় গান গাই।", "bd_female", 1.05);
    assert.equal(wav.byteLength, 4);
    assert.equal(await client.runSense("ami banglay gan gai", "<bn>"), "আমি বাংলায় গান গাই");
    assert.deepEqual(await client.transcribeAudio(new Uint8Array([1, 2, 3]), "bn"), { text: "হ্যালো", language: "bn" });
    assert.deepEqual(await client.ocrImage(new Uint8Array([4, 5, 6])), {
      text: "বাংলা",
      lines: [{ text: "বাংলা", conf: 0.99 }],
    });
    assert.equal(seen.length, 5);
    assert.deepEqual(JSON.parse(seen[1].body), { input: "আমি বাংলায় গান গাই।", voice: "bd_female", speed: 1.05 });
  } finally {
    globalThis.fetch = origFetch;
  }
});
