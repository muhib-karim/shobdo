/**
 * Client-side Shobdo Voice ONNX Runtime Web inference engine (24 kHz mono).
 * Supports both Full Flagship (4.53M params) and Pruned Lite (3.79M, zero acoustic attention) variants.
 * Downloads weights once, caches locally via Browser Cache API, and synthesizes on CPU/WASM.
 * License: Apache-2.0
 */

import { phonemize, traceText } from "./phonology.js";

export const CACHE_NAME = "shobdo-models-v2";

const VARIANT_FILES = {
  full: { onnx: "shobdo-voice-v0.1.onnx", json: "shobdo-voice-v0.1.json", label: "Full Flagship Voice" },
  lite: { onnx: "shobdo-voice-lite-v0.1.onnx", json: "shobdo-voice-lite-v0.1.json", label: "Pruned Lite Voice" },
};

async function fetchCachedArrayBuffer(url, label, onProgress) {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        if (onProgress) onProgress(100, `${label} loaded from browser cache`);
        return await cached.arrayBuffer();
      }
    } catch (_) {
      // Cache API unavailable in private browsing; fall through to network fetch.
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
  const total = Number(resp.headers.get("content-length") || 0);
  const reader = resp.body ? resp.body.getReader() : null;
  let bytes;
  if (!reader) {
    bytes = new Uint8Array(await resp.arrayBuffer());
  } else {
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (onProgress && total > 0) {
        const pct = Math.min(99, Math.round((100 * received) / total));
        onProgress(pct, `Downloading ${label} (${(received / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB)`);
      }
    }
    bytes = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(url, new Response(bytes.buffer.slice(0), { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (_) {}
  }
  if (onProgress) onProgress(100, `${label} ready locally`);
  return bytes.buffer;
}

export async function inspectModelCache() {
  if (typeof caches === "undefined") return { supported: false, entries: [], totalBytes: 0 };
  try {
    const cache = await caches.open(CACHE_NAME);
    const keys = await cache.keys();
    const entries = [];
    let totalBytes = 0;
    for (const req of keys) {
      const resp = await cache.match(req);
      if (!resp) continue;
      const buf = await resp.arrayBuffer();
      const name = new URL(req.url).pathname.split("/").pop() || req.url;
      entries.push({ name, bytes: buf.byteLength });
      totalBytes += buf.byteLength;
    }
    return { supported: true, entries, totalBytes };
  } catch (_) {
    return { supported: false, entries: [], totalBytes: 0 };
  }
}

export async function clearModelCache() {
  if (typeof caches === "undefined") return false;
  try {
    await caches.delete("shobdo-models-v1");
    return await caches.delete(CACHE_NAME);
  } catch (_) {
    return false;
  }
}

export class ShobdoVoiceEngine {
  constructor(basePath = "./models") {
    this.basePath = basePath;
    this.sessions = {};
    this.metas = {};
    this.loadingPromises = {};
  }

  async hasVariant(variant = "lite") {
    const spec = VARIANT_FILES[variant];
    if (!spec) return false;
    try {
      const resp = await fetch(`${this.basePath}/${spec.json}`, { method: "HEAD" });
      return resp.ok;
    } catch (_) {
      return false;
    }
  }

  async ensureLoaded(variant = "full", onProgress = null) {
    const key = VARIANT_FILES[variant] ? variant : "full";
    if (this.sessions[key]) return this.metas[key];
    if (this.loadingPromises[key]) return this.loadingPromises[key];

    const spec = VARIANT_FILES[key];
    this.loadingPromises[key] = (async () => {
      const ort = window.ort;
      if (!ort) throw new Error("ONNX Runtime Web (ort) did not load.");
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;

      if (onProgress) onProgress(5, `Loading ${spec.label} metadata`);
      const metaResp = await fetch(`${this.basePath}/${spec.json}`);
      if (!metaResp.ok) throw new Error(`${spec.label} metadata missing (HTTP ${metaResp.status})`);
      this.metas[key] = await metaResp.json();

      const buf = await fetchCachedArrayBuffer(`${this.basePath}/${spec.onnx}`, spec.label, onProgress);
      if (onProgress) onProgress(99, `Initializing ${spec.label} WASM engine`);
      this.sessions[key] = await ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      if (onProgress) onProgress(100, `${spec.label} ready locally`);
      return this.metas[key];
    })();

    try {
      return await this.loadingPromises[key];
    } catch (err) {
      this.loadingPromises[key] = null;
      throw err;
    }
  }

  splitUtterances(text) {
    const raw = text.trim();
    if (!raw) return [];
    const parts = raw.split(/(?<=[।|.?!॥])\s+/).map((s) => s.trim()).filter(Boolean);
    return parts.length ? parts : [raw];
  }

  async synthesize(text, { voice = "female", speed = 1.0, pitchShift = 0.0, pitchRange = 1.0, variant = "full" } = {}, onProgress) {
    const key = VARIANT_FILES[variant] ? variant : "full";
    const meta = await this.ensureLoaded(key, onProgress);
    const session = this.sessions[key];
    const ort = window.ort;
    const voiceIdx = Math.max(0, meta.voices.indexOf(voice));
    const chunks = this.splitUtterances(text);
    const audioPieces = [];
    const allTokens = [];
    const allDurations = [];
    let totalWallMs = 0;

    for (const chunk of chunks) {
      const ph = phonemize(chunk, "phonological");
      const n = ph.ids.length;
      const feeds = {
        tokens: new ort.Tensor("int64", BigInt64Array.from(ph.ids.map(BigInt)), [1, n]),
        weight: new ort.Tensor("int64", BigInt64Array.from(ph.weights.map(BigInt)), [1, n]),
        voice: new ort.Tensor("int64", BigInt64Array.from([BigInt(voiceIdx)]), [1]),
        speed: new ort.Tensor("float32", Float32Array.from([speed]), [1]),
        pitch_shift: new ort.Tensor("float32", Float32Array.from([pitchShift]), [1]),
        pitch_range: new ort.Tensor("float32", Float32Array.from([pitchRange]), [1]),
      };

      const t0 = performance.now();
      const out = await session.run(feeds);
      totalWallMs += performance.now() - t0;

      const pcm = new Float32Array(out.audio.data);
      const durs = Array.from(out.durations.data, Number);
      audioPieces.push(pcm);
      for (let i = 0; i < ph.symbols.length; i++) {
        allTokens.push(ph.symbols[i]);
        allDurations.push(durs[i] || 0);
      }
      if (chunks.length > 1) {
        audioPieces.push(new Float32Array(Math.round(meta.sample_rate * 0.14)));
      }
    }

    const totalSamples = audioPieces.reduce((acc, a) => acc + a.length, 0);
    const merged = new Float32Array(totalSamples);
    let off = 0;
    for (const piece of audioPieces) {
      merged.set(piece, off);
      off += piece.length;
    }

    const audioSec = merged.length / meta.sample_rate;
    const rtf = audioSec / Math.max(totalWallMs / 1000, 1e-4);
    const trace = traceText(text);
    return {
      pcm: merged,
      sampleRate: meta.sample_rate,
      hop: meta.hop,
      variant: key,
      tokens: allTokens,
      durations: allDurations,
      audioSec,
      wallMs: totalWallMs,
      rtf,
      trace,
    };
  }
}

export function encodeWavBlob(pcm, sampleRate = 24000) {
  const numSamples = pcm.length;
  const buf = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}
