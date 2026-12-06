/**
 * Browser/Worker ONNX Runtime Web streaming runner for Shobdo Ear FC22 + TEN-VAD.
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { N_MELS, ctcGreedyDecode, extractLogMel, resampleFir } from "./ear_frontend.js";

export class EarONNXEngine {
  constructor(ort, session, meta) {
    this.ort = ort;
    this.session = session;
    this.meta = meta;
    this.pieces = meta.pieces || [];
    this.numLayers = meta.num_layers || 14;
    this.numHeads = meta.num_heads || 4;
    this.headDim = (meta.d_model || 256) / this.numHeads;
    this.leftCtx = meta.left_context_frames || 64;
    this.convK = (meta.conv_kernel || 9) - 1;
    this.dModel = meta.d_model || 256;
    this.reset();
  }

  reset() {
    const T = this.ort.Tensor;
    this.prevSample = 0.0;
    this.tokenHistory = [];
    this.cacheK = new T("float32", new Float32Array(this.numLayers * this.numHeads * this.leftCtx * this.headDim), [this.numLayers, 1, this.numHeads, this.leftCtx, this.headDim]);
    this.cacheV = new T("float32", new Float32Array(this.numLayers * this.numHeads * this.leftCtx * this.headDim), [this.numLayers, 1, this.numHeads, this.leftCtx, this.headDim]);
    this.cacheConv = new T("float32", new Float32Array(this.numLayers * this.dModel * this.convK), [this.numLayers, 1, this.dModel, this.convK]);
  }

  async pushAudioChunk(pcm, sampleRate = 16000) {
    const pcm16 = sampleRate === 16000 ? pcm : resampleFir(pcm, sampleRate, 16000);
    const { mel, frames, prevSample } = extractLogMel(pcm16, {
      prevSample: this.prevSample,
      mean: this.meta.mel_mean || null,
      invStd: this.meta.mel_inv_std || null,
    });
    this.prevSample = prevSample;
    if (frames < 8) return { text: ctcGreedyDecode(this.tokenHistory, this.pieces), frames: 0, mel };

    const feeds = {
      mel: new this.ort.Tensor("float32", mel, [1, frames, N_MELS]),
      cache_k: this.cacheK,
      cache_v: this.cacheV,
      cache_conv: this.cacheConv,
    };
    const out = await this.session.run(feeds);
    this.cacheK = out.next_cache_k;
    this.cacheV = out.next_cache_v;
    this.cacheConv = out.next_cache_conv;

    const lp = out.log_probs.data;
    const [_, tEnc, vocab] = out.log_probs.dims;
    for (let t = 0; t < tEnc; t++) {
      let bestId = 0, bestVal = -Infinity;
      const off = t * vocab;
      for (let v = 0; v < vocab; v++) {
        if (lp[off + v] > bestVal) { bestVal = lp[off + v]; bestId = v; }
      }
      this.tokenHistory.push(bestId);
    }
    return { text: ctcGreedyDecode(this.tokenHistory, this.pieces), frames: tEnc, mel };
  }
}
