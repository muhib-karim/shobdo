/**
 * Client-side Shobdo Sense INT8 ONNX Runtime Web engine (Looped Encoder + 8-layer KV-cached Decoder).
 * Reuses preallocated BigInt64Array step buffers and rAF-throttled streaming paints.
 * License: Apache-2.0
 */

import { SENSE_FRONTEND_FINGERPRINT, SENSE_FRONTEND_FINGERPRINT_V2, SYMBOLS_V1, SYMBOLS_V2, decodeSentencePiece, encodeSenseSource, FEATURE_DIM, mixLatinBiasIds } from "./sense_frontend.js";
import { fetchCachedBuffer, lookupManifestSha256 } from "./shared.js";

const yieldFrame = () => new Promise((r) =>
  typeof requestAnimationFrame === "function" && (typeof document === "undefined" || !document.hidden)
    ? requestAnimationFrame(r)
    : setTimeout(r, 0)
);

export const SENSE_ACT_EXIT_LOOP = Object.freeze({
  "<g2p>": 2,
  "<roman>": 2,
  "<norm>": 3,
  "<fix>": 3,
  "<register>": 3,
  "<en>": 3,
  "<dialect>": 4,
  "<bn>": 4,
  "<mix>": 4,
  "<punct>": 4,
});

export function getSenseActTelemetry(mode, encLoops = 4) {
  const loops = Math.max(1, Math.trunc(Number(encLoops) || 4));
  const target = Object.prototype.hasOwnProperty.call(SENSE_ACT_EXIT_LOOP, mode)
    ? SENSE_ACT_EXIT_LOOP[mode]
    : loops;
  const recommendedExitLoop = Math.min(loops, target);
  const estimatedFlopsSavedPct = Math.round(Math.max(0, (loops - recommendedExitLoop) / loops) * 1000) / 10;
  return { encLoops: loops, recommendedExitLoop, estimatedFlopsSavedPct };
}

export class ShobdoSenseEngine {
  constructor(basePath = "./models") {
    this.basePath = basePath;
    this.encSession = this.decSession = this.meta = this.tok = this.loading = this.lastTelemetry = null;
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
      const schema = Number(this.meta.frontend?.version || 1);
      const expectedFp = schema >= 2 ? SENSE_FRONTEND_FINGERPRINT_V2 : SENSE_FRONTEND_FINGERPRINT;
      if (this.meta.frontend?.fingerprint && this.meta.frontend.fingerprint !== expectedFp) {
        throw new Error(`Sense frontend fingerprint mismatch: model=${this.meta.frontend.fingerprint} runtime=${expectedFp}`);
      }
      this.tok = await tokResp.json();
      const variants = schema >= 2 ? ["v2-pure-int8", "default"] : ["default", "v2-pure-int8"];
      const [encSha, decSha] = await Promise.all([
        lookupManifestSha256(this.basePath, "sense", variants, this.meta.encoder_file),
        lookupManifestSha256(this.basePath, "sense", variants, this.meta.decoder_file),
      ]);
      const encBuf = await fetchCachedBuffer(`${this.basePath}/${this.meta.encoder_file}`, "Sense encoder", onProgress, 5, 42, encSha);
      const decBuf = await fetchCachedBuffer(`${this.basePath}/${this.meta.decoder_file}`, "Sense decoder", onProgress, 47, 48, decSha);
      onProgress?.(96, "Initializing local Sense WASM sessions");
      const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
      this.encSession = await ort.InferenceSession.create(encBuf, opts);
      this.decSession = await ort.InferenceSession.create(decBuf, opts);
      onProgress?.(100, "Shobdo Sense ready locally");
      return this.meta;
    })();
    try { return await this.loading; } catch (err) { this.loading = null; throw err; }
  }

  async run(text, mode, { maxNewTokens = 128, mixBias = 1.5, beamSize = 1, lengthPenalty = 1.0, onToken = null, onProgress = null } = {}) {
    await this.ensureLoaded(onProgress);
    const ort = window.ort, c = this.meta.config, t0 = performance.now();
    const schema = Number(this.meta.frontend?.version || 1);
    const symbols = this.meta.frontend?.symbols || (schema >= 2 ? SYMBOLS_V2 : SYMBOLS_V1);
    const { ids, feats } = encodeSenseSource(text, mode, symbols, c.max_src_len, schema);
    const seqLen = ids.length, srcIds = new BigInt64Array(seqLen), flatFeats = new Float32Array(seqLen * FEATURE_DIM);
    for (let i = 0; i < seqLen; i++) { srcIds[i] = BigInt(ids[i]); flatFeats.set(feats[i], i * FEATURE_DIM); }

    const srcMaskTensor = new ort.Tensor("float32", new Float32Array(seqLen).fill(1.0), [1, seqLen]);
    const crossOut = await this.encSession.run({
      src_ids: new ort.Tensor("int64", srcIds, [1, seqLen]),
      src_feats: new ort.Tensor("float32", flatFeats, [1, seqLen, FEATURE_DIM]),
      src_mask: srcMaskTensor,
    });
    const encodeMs = performance.now() - t0;
    const tDec0 = performance.now();

    const nLayers = c.dec_layers, stepLimit = Math.min(maxNewTokens, c.max_tgt_len - 1);
    const padId = c.pad_id ?? 0;
    const biasIds = mode === "<mix>" && mixBias !== 0 ? mixLatinBiasIds(text, this.tok.pieces) : [];
    const kvKeys = Array.from({ length: nLayers }, (_, i) => [`past_k_${i}`, `past_v_${i}`, `present_k_${i}`, `present_v_${i}`]);
    const emptyKV = new ort.Tensor("float32", new Float32Array(0), [1, c.dec_n_heads, 0, c.dec_d_kv]);
    const crossFeeds = { src_mask: srcMaskTensor };
    for (let i = 0; i < nLayers; i++) { crossFeeds[`cross_k_${i}`] = crossOut[`cross_k_${i}`]; crossFeeds[`cross_v_${i}`] = crossOut[`cross_v_${i}`]; }

    let generated = [], lastPaint = 0, paintedLen = 0;
    if (beamSize <= 1) {
      const tokBuf = new BigInt64Array(1), posBuf = new BigInt64Array(1);
      const decFeeds = { ...crossFeeds, token_id: new ort.Tensor("int64", tokBuf, [1, 1]), step_pos: new ort.Tensor("int64", posBuf, [1]) };
      for (let i = 0; i < nLayers; i++) decFeeds[kvKeys[i][0]] = decFeeds[kvKeys[i][1]] = emptyKV;
      let curTok = c.bos_id;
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
    } else {
      const sliceBatch = (t, idxs) => {
        const [, h, len, d] = t.dims, stride = h * len * d, out = new Float32Array(idxs.length * stride);
        for (let i = 0; i < idxs.length; i++) out.set(t.data.subarray(idxs[i] * stride, (idxs[i] + 1) * stride), i * stride);
        return new ort.Tensor("float32", out, [idxs.length, h, len, d]);
      };
      const stackTensors = (list) => {
        const stride = list[0].data.length, out = new Float32Array(list.length * stride), dims = [list.length, ...list[0].dims.slice(1)];
        for (let i = 0; i < list.length; i++) out.set(list[i].data, i * stride);
        return new ort.Tensor("float32", out, dims);
      };
      const lpNorm = (n) => Math.pow((5 + n) / 6, lengthPenalty);
      let scores = [0], seqs = [[]], tokIds = [c.bos_id], past = Array.from({ length: nLayers }, () => [emptyKV, emptyKV]);
      const finished = [], topK = Math.max(beamSize * 2, beamSize + 1);
      for (let step = 0; step < stepLimit && scores.length; step++) {
        const B = scores.length, posT = new ort.Tensor("int64", BigInt64Array.from([BigInt(step)]), [1]);
        let lgData, V, nextPast;
        const runBatched = async () => {
          const feeds = { ...crossFeeds, token_id: new ort.Tensor("int64", BigInt64Array.from(tokIds, BigInt), [B, 1]), step_pos: posT };
          for (let i = 0; i < nLayers; i++) { feeds[kvKeys[i][0]] = past[i][0]; feeds[kvKeys[i][1]] = past[i][1]; }
          const out = await this.decSession.run(feeds);
          lgData = out.logits.data; V = out.logits.dims[out.logits.dims.length - 1];
          nextPast = Array.from({ length: nLayers }, (_, i) => [out[kvKeys[i][2]], out[kvKeys[i][3]]]);
        };
        if (B === 1 || this._dynBatch !== false) {
          try { await runBatched(); if (B > 1) this._dynBatch = true; }
          catch (_) { this._dynBatch = false; }
        }
        if (!lgData) {
          const outs = [];
          for (let bi = 0; bi < B; bi++) {
            const feeds = { ...crossFeeds, token_id: new ort.Tensor("int64", BigInt64Array.from([BigInt(tokIds[bi])]), [1, 1]), step_pos: posT };
            for (let i = 0; i < nLayers; i++) { feeds[kvKeys[i][0]] = sliceBatch(past[i][0], [bi]); feeds[kvKeys[i][1]] = sliceBatch(past[i][1], [bi]); }
            outs.push(await this.decSession.run(feeds));
          }
          const lgT = stackTensors(outs.map((o) => o.logits));
          lgData = lgT.data; V = lgT.dims[lgT.dims.length - 1];
          nextPast = Array.from({ length: nLayers }, (_, i) => [stackTensors(outs.map((o) => o[kvKeys[i][2]])), stackTensors(outs.map((o) => o[kvKeys[i][3]]))]);
        }
        const cands = [];
        for (let bi = 0; bi < B; bi++) {
          const off = bi * V;
          if (padId >= 0) lgData[off + padId] = -1e9;
          if (step === 0) lgData[off + c.eos_id] = -1e9;
          for (let b = 0; b < biasIds.length; b++) lgData[off + biasIds[b]] += mixBias;
          let mx = -Infinity;
          for (let j = 0; j < V; j++) if (lgData[off + j] > mx) mx = lgData[off + j];
          let sumExp = 0;
          for (let j = 0; j < V; j++) sumExp += Math.exp(lgData[off + j] - mx);
          const lse = mx + Math.log(sumExp);
          const top = [];
          for (let j = 0; j < V; j++) {
            const lp = lgData[off + j] - lse;
            if (top.length < topK || lp > top[top.length - 1][0]) {
              let k = top.length;
              while (k > 0 && lp > top[k - 1][0]) k--;
              top.splice(k, 0, [lp, j]);
              if (top.length > topK) top.pop();
            }
          }
          for (const [lp, tid] of top) {
            const ns = scores[bi] + lp;
            if (tid === c.eos_id) finished.push([ns / lpNorm(Math.max(seqs[bi].length, 1)), seqs[bi]]);
            else cands.push([ns, bi, [...seqs[bi], tid], tid]);
          }
        }
        if (!cands.length) break;
        cands.sort((a, b) => b[0] - a[0]);
        const topC = cands.slice(0, beamSize);
        if (finished.length >= beamSize && Math.max(...finished.map((f) => f[0])) >= topC[0][0] / lpNorm(step + 2)) break;
        const pIdx = topC.map((x) => x[1]);
        past = nextPast.map(([pk, pv]) => [sliceBatch(pk, pIdx), sliceBatch(pv, pIdx)]);
        scores = topC.map((x) => x[0]); seqs = topC.map((x) => x[2]); tokIds = topC.map((x) => x[3]);
        if (onToken && performance.now() - lastPaint >= 24) {
          lastPaint = performance.now(); paintedLen = seqs[0].length;
          onToken(decodeSentencePiece(seqs[0], this.tok.pieces));
          await yieldFrame();
        }
      }
      generated = finished.length ? finished.reduce((a, b) => (b[0] > a[0] ? b : a))[1] : (seqs[0] || []);
    }

    const decodeMs = performance.now() - tDec0;
    const totalMs = performance.now() - t0, output = decodeSentencePiece(generated, this.tok.pieces);
    if (onToken && generated.length > paintedLen) onToken(output);
    const { encLoops, recommendedExitLoop, estimatedFlopsSavedPct } = getSenseActTelemetry(mode, c.enc_loops ?? 4);
    this.lastTelemetry = { mode, encLoops, recommendedExitLoop, estimatedFlopsSavedPct, encodeMs, decodeMs };
    return {
      output,
      tokens: generated.length,
      encodeMs,
      decodeMs,
      totalMs,
      tokensPerSec: generated.length / Math.max(decodeMs / 1000, 1e-4),
      encLoops,
      recommendedExitLoop,
      estimatedFlopsSavedPct,
    };
  }
}
