/**
 * Client-side Shobdo Voice ONNX Runtime Web inference engine (4.5M params, ~18 MB, 24 kHz mono).
 * Downloads the model once, caches it via Browser Cache API, and synthesizes locally on CPU/WASM.
 * License: Apache-2.0
 */

import { phonemize, traceText } from "./phonology.js";

const CACHE_NAME = "shobdo-models-v1";

async function fetchCachedArrayBuffer(url, onProgress) {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        if (onProgress) onProgress(100, "Loaded from browser cache");
        return await cached.arrayBuffer();
      }
    } catch (_) {
      // Cache API unavailable (e.g. private browsing) — fall through to network fetch.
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
        onProgress(pct, `Downloading model (${(received / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB)`);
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
  if (onProgress) onProgress(100, "Model ready locally");
  return bytes.buffer;
}

export class ShobdoVoiceEngine {
  constructor(basePath = "./models") {
    this.basePath = basePath;
    this.session = null;
    this.meta = null;
    this.loadingPromise = null;
  }

  async ensureLoaded(onProgress) {
    if (this.session) return this.meta;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      const ort = window.ort;
      if (!ort) throw new Error("ONNX Runtime Web (ort) did not load.");
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;

      if (onProgress) onProgress(5, "Loading voice metadata");
      const metaResp = await fetch(`${this.basePath}/shobdo-voice-v0.1.json`);
      if (!metaResp.ok) throw new Error(`Voice metadata missing (HTTP ${metaResp.status})`);
      this.meta = await metaResp.json();

      const buf = await fetchCachedArrayBuffer(`${this.basePath}/shobdo-voice-v0.1.onnx`, onProgress);
      if (onProgress) onProgress(99, "Initializing local WASM voice engine");
      this.session = await ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      if (onProgress) onProgress(100, "Voice ready locally");
      return this.meta;
    })();

    try {
      return await this.loadingPromise;
    } catch (err) {
      this.loadingPromise = null;
      throw err;
    }
  }

  splitUtterances(text) {
    // Split long passages cleanly on danda/period/question/exclamation while staying under max_tokens
    const raw = text.trim();
    if (!raw) return [];
    const parts = raw.split(/(?<=[।|.?!॥])\s+/).map((s) => s.trim()).filter(Boolean);
    return parts.length ? parts : [raw];
  }

  async synthesize(text, { voice = "female", speed = 1.0, pitchShift = 0.0, pitchRange = 1.0 } = {}, onProgress) {
    await this.ensureLoaded(onProgress);
    const ort = window.ort;
    const voiceIdx = Math.max(0, this.meta.voices.indexOf(voice));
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
      const out = await this.session.run(feeds);
      totalWallMs += performance.now() - t0;

      const pcm = new Float32Array(out.audio.data);
      const durs = Array.from(out.durations.data, Number);
      audioPieces.push(pcm);
      for (let i = 0; i < ph.symbols.length; i++) {
        allTokens.push(ph.symbols[i]);
        allDurations.push(durs[i] || 0);
      }
      // Small silence gap between sentences (140 ms)
      if (chunks.length > 1) {
        audioPieces.push(new Float32Array(Math.round(this.meta.sample_rate * 0.14)));
      }
    }

    const totalSamples = audioPieces.reduce((acc, a) => acc + a.length, 0);
    const merged = new Float32Array(totalSamples);
    let off = 0;
    for (const piece of audioPieces) {
      merged.set(piece, off);
      off += piece.length;
    }

    const audioSec = merged.length / this.meta.sample_rate;
    const rtf = audioSec / Math.max(totalWallMs / 1000, 1e-4);
    const trace = traceText(text);
    return {
      pcm: merged,
      sampleRate: this.meta.sample_rate,
      hop: this.meta.hop,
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
