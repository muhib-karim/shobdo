/**
 * Client-side Shobdo Sense INT8 ONNX Runtime Web engine (Looped Encoder + 8-layer KV-cached Decoder).
 * Reuses preallocated BigInt64Array step buffers and rAF-throttled streaming paints.
 * License: Apache-2.0
 */

import { decodeSentencePiece, encodeSenseSource, FEATURE_DIM, mixLatinBiasIds } from "./sense_frontend.js";
import { fetchCachedBuffer } from "./shared.js";

const yieldFrame = () => new Promise((r) =>
  typeof requestAnimationFrame === "function" && (typeof document === "undefined" || !document.hidden)
    ? requestAnimationFrame(r)
    : setTimeout(r, 0)
);

export class ShobdoSenseEngine {
  constructor(basePath = "./models") {
    this.basePath = basePath;
    this.encSession = this.decSession = this.meta = this.tok = this.loading = null;
  }

  async ensureLoaded(onProgress) {
    if (this.encSession && this.decSession) return this.meta;
    if (this.loading) return this.loading;
    this.loading = (async () => {
      const ort = window.ort;
      if (!ort) throw new Error("ONNX Runtime Web (ort) did not load.");
      ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true;
      onProgress?.(2, "Loading Shobdo Sense config");
      const [metaResp, tokResp] = await Promise.all([
        fetch(`${this.basePath}/shobdo-sense-meta.json`),
        fetch(`${this.basePath}/shobdo-sense-tokenizer.json`),
      ]);
      if (!metaResp.ok) throw new Error(`Sense metadata missing (HTTP ${metaResp.status})`);
      if (!tokResp.ok) throw new Error(`Sense tokenizer missing (HTTP ${tokResp.status})`);
      this.meta = await metaResp.json();
      this.tok = await tokResp.json();
      const encBuf = await fetchCachedBuffer(`${this.basePath}/${this.meta.encoder_file}`, "Sense encoder", onProgress, 5, 42);
      const decBuf = await fetchCachedBuffer(`${this.basePath}/${this.meta.decoder_file}`, "Sense decoder", onProgress, 47, 48);
      onProgress?.(96, "Initializing local Sense WASM sessions");
      const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
      this.encSession = await ort.InferenceSession.create(encBuf, opts);
      this.decSession = await ort.InferenceSession.create(decBuf, opts);
      onProgress?.(100, "Shobdo Sense ready locally");
      return this.meta;
    })();
    try { return await this.loading; } catch (err) { this.loading = null; throw err; }
  }

  async run(text, mode, { maxNewTokens = 128, mixBias = 1.5, onToken = null, onProgress = null } = {}) {
    await this.ensureLoaded(onProgress);
    const ort = window.ort, c = this.meta.config, t0 = performance.now();
    const { ids, feats } = encodeSenseSource(text, mode, this.meta.frontend.symbols, c.max_src_len);
    const seqLen = ids.length, srcIds = new BigInt64Array(seqLen), flatFeats = new Float32Array(seqLen * FEATURE_DIM);
    for (let i = 0; i < seqLen; i++) { srcIds[i] = BigInt(ids[i]); flatFeats.set(feats[i], i * FEATURE_DIM); }

    const srcMaskTensor = new ort.Tensor("float32", new Float32Array(seqLen).fill(1.0), [1, seqLen]);
    const crossOut = await this.encSession.run({
      src_ids: new ort.Tensor("int64", srcIds, [1, seqLen]),
      src_feats: new ort.Tensor("float32", flatFeats, [1, seqLen, FEATURE_DIM]),
      src_mask: srcMaskTensor,
    });
    const encodeMs = performance.now() - t0;

    // Preallocate reusable per-run step buffers & static KV feed slots
    const nLayers = c.dec_layers, tokBuf = new BigInt64Array(1), posBuf = new BigInt64Array(1);
    const emptyKV = new ort.Tensor("float32", new Float32Array(0), [1, c.dec_n_heads, 0, c.dec_d_kv]);
    const decFeeds = { token_id: new ort.Tensor("int64", tokBuf, [1, 1]), step_pos: new ort.Tensor("int64", posBuf, [1]), src_mask: srcMaskTensor };
    const kvKeys = Array.from({ length: nLayers }, (_, i) => [`past_k_${i}`, `past_v_${i}`, `present_k_${i}`, `present_v_${i}`]);
    for (let i = 0; i < nLayers; i++) {
      decFeeds[`cross_k_${i}`] = crossOut[`cross_k_${i}`]; decFeeds[`cross_v_${i}`] = crossOut[`cross_v_${i}`];
      decFeeds[kvKeys[i][0]] = decFeeds[kvKeys[i][1]] = emptyKV;
    }

    let curTok = c.bos_id, lastPaint = 0, paintedLen = 0;
    const generated = [], stepLimit = Math.min(maxNewTokens, c.max_tgt_len - 1);
    const padId = c.pad_id ?? 0;
    const biasIds = mode === "<mix>" && mixBias !== 0 ? mixLatinBiasIds(text, this.tok.pieces) : [];
    for (let step = 0; step < stepLimit; step++) {
      tokBuf[0] = BigInt(curTok); posBuf[0] = BigInt(step);
      const decOut = await this.decSession.run(decFeeds), logits = decOut.logits.data;
      if (padId >= 0) logits[padId] = -1e9;
      if (step === 0) logits[c.eos_id] = -1e9;
      for (let b = 0; b < biasIds.length; b++) logits[biasIds[b]] += mixBias;
      let bestId = 0, bestVal = -Infinity;
      for (let j = 0; j < logits.length; j++) if (logits[j] > bestVal) { bestVal = logits[j]; bestId = j; }
      if (bestId === c.eos_id) break;
      generated.push(bestId); curTok = bestId;
      for (let i = 0; i < nLayers; i++) { decFeeds[kvKeys[i][0]] = decOut[kvKeys[i][2]]; decFeeds[kvKeys[i][1]] = decOut[kvKeys[i][3]]; }
      if (onToken && performance.now() - lastPaint >= 16) {
        lastPaint = performance.now(); paintedLen = generated.length;
        onToken(decodeSentencePiece(generated, this.tok.pieces));
        await yieldFrame();
      }
    }

    const totalMs = performance.now() - t0, output = decodeSentencePiece(generated, this.tok.pieces);
    if (onToken && generated.length > paintedLen) onToken(output);
    return { output, tokens: generated.length, encodeMs, totalMs, tokensPerSec: generated.length / Math.max((totalMs - encodeMs) / 1000, 1e-4) };
  }
}
