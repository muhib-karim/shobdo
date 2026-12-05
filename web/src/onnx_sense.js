/**
 * Client-side Shobdo Sense INT8 ONNX Runtime Web inference engine (~38-40 MB total).
 * 3x4 Looped Articulatory Encoder + 8-layer KV-cached Flan-T5-small Decoder running locally in WASM.
 * License: Apache-2.0
 */

import { decodeSentencePiece, encodeSenseSource, FEATURE_DIM } from "./sense_frontend.js";

const CACHE_NAME = "shobdo-models-v1";

async function fetchCached(url, label, onProgress) {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        if (onProgress) onProgress(100, `${label} loaded from cache`);
        return await hit.arrayBuffer();
      }
    } catch (_) {}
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
        onProgress(pct, `${label} (${(received / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB)`);
      }
    }
    bytes = new Uint8Array(received);
    let off = 0;
    for (const c of chunks) { bytes.set(c, off); off += c.byteLength; }
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(url, new Response(bytes.buffer.slice(0), { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (_) {}
  }
  return bytes.buffer;
}

export class ShobdoSenseEngine {
  constructor(basePath = "./models") {
    this.basePath = basePath;
    this.encSession = null;
    this.decSession = null;
    this.meta = null;
    this.tok = null;
    this.loadingPromise = null;
  }

  async ensureLoaded(onProgress) {
    if (this.encSession && this.decSession) return this.meta;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      const ort = window.ort;
      if (!ort) throw new Error("ONNX Runtime Web (ort) did not load.");
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;

      if (onProgress) onProgress(2, "Loading Shobdo Sense config");
      const [metaResp, tokResp] = await Promise.all([
        fetch(`${this.basePath}/shobdo-sense-meta.json`),
        fetch(`${this.basePath}/shobdo-sense-tokenizer.json`),
      ]);
      if (!metaResp.ok) throw new Error(`Sense metadata missing (HTTP ${metaResp.status})`);
      if (!tokResp.ok) throw new Error(`Sense tokenizer missing (HTTP ${tokResp.status})`);
      this.meta = await metaResp.json();
      this.tok = await tokResp.json();

      const encBuf = await fetchCached(`${this.basePath}/${this.meta.encoder_file}`, "Downloading Sense encoder", onProgress);
      const decBuf = await fetchCached(`${this.basePath}/${this.meta.decoder_file}`, "Downloading Sense decoder", onProgress);

      if (onProgress) onProgress(98, "Initializing local Sense WASM sessions");
      const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
      this.encSession = await ort.InferenceSession.create(encBuf, opts);
      this.decSession = await ort.InferenceSession.create(decBuf, opts);
      if (onProgress) onProgress(100, "Shobdo Sense ready locally");
      return this.meta;
    })();

    try {
      return await this.loadingPromise;
    } catch (err) {
      this.loadingPromise = null;
      throw err;
    }
  }

  async run(text, mode, { maxNewTokens = 128, onToken = null, onProgress = null } = {}) {
    await this.ensureLoaded(onProgress);
    const ort = window.ort;
    const c = this.meta.config;
    const t0 = performance.now();

    const { ids, feats } = encodeSenseSource(text, mode, this.meta.frontend.symbols, c.max_src_len);
    const seqLen = ids.length;
    const flatFeats = new Float32Array(seqLen * FEATURE_DIM);
    for (let i = 0; i < seqLen; i++) flatFeats.set(feats[i], i * FEATURE_DIM);
    const srcMaskArr = new Float32Array(seqLen).fill(1.0);

    const srcMaskTensor = new ort.Tensor("float32", srcMaskArr, [1, seqLen]);
    const encFeeds = {
      src_ids: new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, seqLen]),
      src_feats: new ort.Tensor("float32", flatFeats, [1, seqLen, FEATURE_DIM]),
      src_mask: srcMaskTensor,
    };

    const crossOut = await this.encSession.run(encFeeds);
    const encodeMs = performance.now() - t0;

    // Initialize empty KV caches: [1, dec_n_heads, 0, dec_d_kv]
    const nLayers = c.dec_layers;
    const pastK = [];
    const pastV = [];
    for (let i = 0; i < nLayers; i++) {
      pastK.push(new ort.Tensor("float32", new Float32Array(0), [1, c.dec_n_heads, 0, c.dec_d_kv]));
      pastV.push(new ort.Tensor("float32", new Float32Array(0), [1, c.dec_n_heads, 0, c.dec_d_kv]));
    }

    let curTok = c.bos_id;
    const generated = [];
    const stepLimit = Math.min(maxNewTokens, c.max_tgt_len - 1);

    for (let step = 0; step < stepLimit; step++) {
      const decFeeds = {
        token_id: new ort.Tensor("int64", BigInt64Array.from([BigInt(curTok)]), [1, 1]),
        step_pos: new ort.Tensor("int64", BigInt64Array.from([BigInt(step)]), [1]),
        src_mask: srcMaskTensor,
      };
      for (let i = 0; i < nLayers; i++) {
        decFeeds[`cross_k_${i}`] = crossOut[`cross_k_${i}`];
        decFeeds[`cross_v_${i}`] = crossOut[`cross_v_${i}`];
        decFeeds[`past_k_${i}`] = pastK[i];
        decFeeds[`past_v_${i}`] = pastV[i];
      }

      const decOut = await this.decSession.run(decFeeds);
      const logits = decOut.logits.data;
      let bestId = 0;
      let bestVal = -Infinity;
      for (let j = 0; j < logits.length; j++) {
        if (logits[j] > bestVal) { bestVal = logits[j]; bestId = j; }
      }
      if (bestId === c.eos_id) break;
      generated.push(bestId);
      curTok = bestId;
      for (let i = 0; i < nLayers; i++) {
        pastK[i] = decOut[`present_k_${i}`];
        pastV[i] = decOut[`present_v_${i}`];
      }
      if (onToken) {
        onToken(decodeSentencePiece(generated, this.tok.pieces));
        // Yield a frame so the browser paints live streamed tokens smoothly
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    const totalMs = performance.now() - t0;
    const output = decodeSentencePiece(generated, this.tok.pieces);
    return {
      output,
      tokens: generated.length,
      encodeMs,
      totalMs,
      tokensPerSec: generated.length / Math.max((totalMs - encodeMs) / 1000, 1e-4),
    };
  }
}
