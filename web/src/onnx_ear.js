/**
 * Browser/Worker ONNX Runtime Web streaming runner for Shobdo Ear FC22 + TEN-VAD.
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { LOG_FLOOR, N_MELS, ctcGreedyDecode, ctcPrefixBeamDecode, extractLogMel, resampleFir } from "./ear_frontend.js";

export class EarONNXEngine {
  constructor(ort, session, meta = {}) {
    this.ort = ort;
    this.session = session;
    this.meta = meta || {};
    this.pieces = this.meta.pieces || [];
    this.numLayers = this.meta.num_layers || 14;
    this.numHeads = this.meta.num_heads || 4;
    this.dModel = this.meta.d_model || 256;
    this.headDim = this.dModel / this.numHeads;
    this.leftCtx = this.meta.left_context_frames || 64;
    this.convK = (this.meta.conv_kernel || 9) - 1;
    this.nMels = this.meta.n_mels || N_MELS;
    this.chunkFrames = this.meta.chunk_mel_frames || 32;
    const inNames = Array.isArray(session?.inputNames) && session.inputNames.length
      ? session.inputNames
      : ["mel", "cache_k", "cache_v", "cache_conv"];
    this.cacheNames = inNames.filter((n) => n !== "mel");
    this._queue = Promise.resolve();
    this.reset();
  }

  _cacheShapes() {
    const cStem = Math.floor(this.dModel / 2);
    const f1 = Math.floor((this.nMels + 1) / 2);
    const f2 = Math.floor((f1 + 1) / 2);
    const defaults = {
      cache_k: [this.numLayers, 1, this.numHeads, this.leftCtx, this.headDim],
      cache_v: [this.numLayers, 1, this.numHeads, this.leftCtx, this.headDim],
      cache_conv: [this.numLayers, 1, this.dModel, this.convK],
      cache_len: [1],
      cache_s1: [1, 1, 2, this.nMels],
      cache_s2: [1, cStem, 2, f1],
      cache_s3: [1, cStem, 2, f2],
    };
    return { ...defaults, ...(this.meta.cache_shapes || {}) };
  }

  reset() {
    const T = this.ort.Tensor;
    const shapes = this._cacheShapes();
    this.prevSample = 0.0;
    this.tokenHistory = [];
    this.logProbFrames = [];
    this.vocabSize = this.pieces.length || 1025;
    this.beamSize = Number(this.meta.beam_size ?? this.meta.beam_size_default ?? 8);
    this.caches = {};
    for (const name of this.cacheNames) {
      const dims = shapes[name];
      if (!dims) continue;
      const len = dims.reduce((a, b) => a * b, 1);
      this.caches[name] = new T("float32", new Float32Array(len), dims);
    }
    this.cacheK = this.caches.cache_k || null;
    this.cacheV = this.caches.cache_v || null;
    this.cacheConv = this.caches.cache_conv || null;
  }

  pushAudioChunk(pcm, sampleRate = 16000) {
    const task = this._queue.then(() => this._runAudioChunk(pcm, sampleRate));
    this._queue = task.catch((err) => err);
    return task;
  }

  async _runAudioChunk(pcm, sampleRate = 16000) {
    const pcm16 = sampleRate === 16000 ? pcm : resampleFir(pcm, sampleRate, 16000);
    const mean = this.meta.mel_mean || null;
    const invStd = this.meta.mel_inv_std || null;
    const { mel, frames: rawFrames, prevSample } = extractLogMel(pcm16, {
      prevSample: this.prevSample,
      mean,
      invStd,
    });
    this.prevSample = prevSample;
    if (rawFrames <= 0) return { text: ctcGreedyDecode(this.tokenHistory, this.pieces), frames: 0, mel };

    const nMels = this.nMels;
    const cf = this.chunkFrames;
    const logFloor = Math.log(LOG_FLOOR);
    const padVec = new Float32Array(nMels);
    for (let m = 0; m < nMels; m++) {
      padVec[m] = mean && invStd ? (logFloor - mean[m]) * invStd[m] : logFloor;
    }

    const emitted = [];
    const emittedLp = [];
    let vocab = this.vocabSize;
    for (let st = 0; st < rawFrames; st += cf) {
      const take = Math.min(cf, rawFrames - st);
      const chunkData = new Float32Array(cf * nMels);
      chunkData.set(mel.subarray(st * nMels, (st + take) * nMels), 0);
      for (let f = take; f < cf; f++) chunkData.set(padVec, f * nMels);

      const feeds = {
        mel: new this.ort.Tensor("float32", chunkData, [1, cf, nMels]),
        ...this.caches,
      };
      const out = await this.session.run(feeds);
      for (const name of this.cacheNames) {
        const nextKey = `next_${name}`;
        if (out[nextKey]) this.caches[name] = out[nextKey];
      }
      this.cacheK = this.caches.cache_k || null;
      this.cacheV = this.caches.cache_v || null;
      this.cacheConv = this.caches.cache_conv || null;

      const lp = out.log_probs.data;
      const [, tEnc, vDim] = out.log_probs.dims;
      vocab = vDim;
      for (let t = 0; t < tEnc; t++) {
        let bestId = 0, bestVal = -Infinity;
        const off = t * vocab;
        for (let v = 0; v < vocab; v++) {
          if (lp[off + v] > bestVal) { bestVal = lp[off + v]; bestId = v; }
        }
        emitted.push(bestId);
        if (this.beamSize > 1) emittedLp.push(lp.slice(off, off + vocab));
      }
    }
    const keep = Math.max(1, Math.floor(rawFrames / 8));
    const kept = emitted.slice(0, keep);
    for (const tid of kept) this.tokenHistory.push(tid);
    if (this.beamSize > 1 && emittedLp.length) {
      this.vocabSize = vocab;
      for (let i = 0; i < Math.min(keep, emittedLp.length); i++) this.logProbFrames.push(emittedLp[i]);
      const flat = new Float32Array(this.logProbFrames.length * vocab);
      for (let i = 0; i < this.logProbFrames.length; i++) flat.set(this.logProbFrames[i], i * vocab);
      return { text: ctcPrefixBeamDecode(flat, this.logProbFrames.length, vocab, this.pieces, this.beamSize), frames: kept.length, mel };
    }
    return { text: ctcGreedyDecode(this.tokenHistory, this.pieces), frames: kept.length, mel };
  }
}
