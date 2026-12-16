/**
 * Browser/Worker/Node ONNX Runtime streaming runner for Shobdo Clear v1.0 speech denoiser.
 * Implements causal sqrt-Hann STFT/iSTFT (n_fft=320 = 5 * 64 mixed-radix FFT, hop=160).
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { resampleFir } from "./ear_frontend.js";
import { ModelStore } from "./model_store.js";
import { fetchCachedBuffer, lookupManifestSha256, reportDiagnostic } from "./shared.js";

export const CLEAR_ONNX_FILE = "shobdo-clear-v1-int8.onnx";
export const CLEAR_META_FILE = "shobdo-clear-meta.json";

export const CLEAR_DEFAULT_CONFIG = Object.freeze({
  sampleRate: 16000,
  nFft: 320,
  hopLength: 160,
  winLength: 320,
  nErb: 48,
  dModel: 128,
  nBlocks: 4,
  convKernel: 5,
  dFf: 256,
  gruHidden: 128,
  nBins: 161,
  cacheDim: 2176,
  frameMs: 10.0,
});

const _SQRT_HANN_CACHE = new Map();

export function buildClearSqrtHann(winLength = 320) {
  const n = Math.trunc(winLength);
  if (_SQRT_HANN_CACHE.has(n)) return _SQRT_HANN_CACHE.get(n);
  const win = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    win[k] = Math.sqrt(0.5 * (1.0 - Math.cos((2.0 * Math.PI * k) / n)));
  }
  _SQRT_HANN_CACHE.set(n, win);
  return win;
}

// Precomputed 5x64 mixed-radix twiddles for exact n_fft=320 FFT/iFFT
const TW64_RE = new Float64Array(64);
const TW64_IM = new Float64Array(64);
const TW5_RE = new Float64Array(25);
const TW5_IM = new Float64Array(25);
const TW320_RE = new Float64Array(320);
const TW320_IM = new Float64Array(320);

for (let i = 0; i < 64; i++) {
  const a = (-2.0 * Math.PI * i) / 64;
  TW64_RE[i] = Math.cos(a);
  TW64_IM[i] = Math.sin(a);
}
for (let p = 0; p < 5; p++) {
  for (let r = 0; r < 5; r++) {
    const a = (-2.0 * Math.PI * p * r) / 5;
    TW5_RE[p * 5 + r] = Math.cos(a);
    TW5_IM[p * 5 + r] = Math.sin(a);
  }
}
for (let r = 0; r < 5; r++) {
  for (let q = 0; q < 64; q++) {
    const a = (-2.0 * Math.PI * q * r) / 320;
    TW320_RE[r * 64 + q] = Math.cos(a);
    TW320_IM[r * 64 + q] = Math.sin(a);
  }
}

function fft64InPlace(re, im) {
  let j = 0;
  for (let i = 1; i < 64; i++) {
    let bit = 32;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      const ti = im[i];
      re[i] = re[j];
      im[i] = im[j];
      re[j] = tr;
      im[j] = ti;
    }
  }
  for (let len = 2; len <= 64; len <<= 1) {
    const half = len >> 1;
    const step = 64 / len;
    for (let i = 0; i < 64; i += len) {
      for (let k = 0; k < half; k++) {
        const wr = TW64_RE[k * step];
        const wi = TW64_IM[k * step];
        const ur = re[i + k];
        const ui = im[i + k];
        const vr = re[i + k + half] * wr - im[i + k + half] * wi;
        const vi = re[i + k + half] * wi + im[i + k + half] * wr;
        re[i + k] = ur + vr;
        im[i + k] = ui + vi;
        re[i + k + half] = ur - vr;
        im[i + k + half] = ui - vi;
      }
    }
  }
}

function fft320Complex(inRe, inIm) {
  const subRe = [new Float64Array(64), new Float64Array(64), new Float64Array(64), new Float64Array(64), new Float64Array(64)];
  const subIm = [new Float64Array(64), new Float64Array(64), new Float64Array(64), new Float64Array(64), new Float64Array(64)];
  for (let r = 0; r < 5; r++) {
    const sr = subRe[r];
    const si = subIm[r];
    for (let m = 0; m < 64; m++) {
      const idx = 5 * m + r;
      sr[m] = inRe[idx];
      si[m] = inIm ? inIm[idx] : 0.0;
    }
    fft64InPlace(sr, si);
  }
  const twRe = new Float64Array(5);
  const twIm = new Float64Array(5);
  const outRe = new Float64Array(320);
  const outIm = new Float64Array(320);
  for (let q = 0; q < 64; q++) {
    for (let r = 0; r < 5; r++) {
      const wr = TW320_RE[r * 64 + q];
      const wi = TW320_IM[r * 64 + q];
      const sr = subRe[r][q];
      const si = subIm[r][q];
      twRe[r] = sr * wr - si * wi;
      twIm[r] = sr * wi + si * wr;
    }
    for (let p = 0; p < 5; p++) {
      let accR = 0.0;
      let accI = 0.0;
      const pOff = p * 5;
      for (let r = 0; r < 5; r++) {
        const cr = TW5_RE[pOff + r];
        const ci = TW5_IM[pOff + r];
        accR += twRe[r] * cr - twIm[r] * ci;
        accI += twRe[r] * ci + twIm[r] * cr;
      }
      const k = 64 * p + q;
      outRe[k] = accR;
      outIm[k] = accI;
    }
  }
  return { outRe, outIm };
}

export function rfft320(frame) {
  const nBins = 161;
  const inRe = new Float64Array(320);
  for (let i = 0; i < Math.min(320, frame.length); i++) inRe[i] = frame[i];
  const { outRe, outIm } = fft320Complex(inRe, null);
  const re = new Float32Array(nBins);
  const im = new Float32Array(nBins);
  for (let k = 0; k < nBins; k++) {
    re[k] = outRe[k];
    im[k] = outIm[k];
  }
  return { re, im };
}

export function irfft320(re, im) {
  const fullRe = new Float64Array(320);
  const fullIm = new Float64Array(320);
  fullRe[0] = re[0];
  fullIm[0] = 0.0;
  for (let k = 1; k < 160; k++) {
    fullRe[k] = re[k];
    fullIm[k] = -im[k];
    fullRe[320 - k] = re[k];
    fullIm[320 - k] = im[k];
  }
  fullRe[160] = re[160];
  fullIm[160] = 0.0;
  const { outRe } = fft320Complex(fullRe, fullIm);
  const out = new Float32Array(320);
  const invN = 1.0 / 320.0;
  for (let n = 0; n < 320; n++) out[n] = outRe[n] * invN;
  return out;
}

function rfftGeneral(frame, nFft) {
  if (nFft === 320) return rfft320(frame);
  const nBins = (nFft >> 1) + 1;
  const re = new Float32Array(nBins);
  const im = new Float32Array(nBins);
  for (let k = 0; k < nBins; k++) {
    let ar = 0.0;
    let ai = 0.0;
    const base = (-2.0 * Math.PI * k) / nFft;
    for (let n = 0; n < nFft; n++) {
      const ang = base * n;
      ar += frame[n] * Math.cos(ang);
      ai += frame[n] * Math.sin(ang);
    }
    re[k] = ar;
    im[k] = ai;
  }
  return { re, im };
}

function irfftGeneral(re, im, nFft) {
  if (nFft === 320) return irfft320(re, im);
  const half = nFft >> 1;
  const out = new Float32Array(nFft);
  const invN = 1.0 / nFft;
  for (let n = 0; n < nFft; n++) {
    let acc = re[0] + (nFft % 2 === 0 ? re[half] * (n % 2 === 0 ? 1.0 : -1.0) : 0.0);
    const limit = nFft % 2 === 0 ? half : half + 1;
    for (let k = 1; k < limit; k++) {
      const ang = (2.0 * Math.PI * k * n) / nFft;
      acc += 2.0 * (re[k] * Math.cos(ang) - im[k] * Math.sin(ang));
    }
    out[n] = acc * invN;
  }
  return out;
}

export function computeSiSdrDb(ref, est, eps = 1e-8) {
  const n = Math.min(ref?.length || 0, est?.length || 0);
  if (n <= 0) return 0.0;
  let rSum = 0.0;
  let eSum = 0.0;
  for (let i = 0; i < n; i++) {
    rSum += ref[i];
    eSum += est[i];
  }
  const rMean = rSum / n;
  const eMean = eSum / n;
  let rPow = 0.0;
  let dot = 0.0;
  for (let i = 0; i < n; i++) {
    const r0 = ref[i] - rMean;
    const e0 = est[i] - eMean;
    rPow += r0 * r0;
    dot += e0 * r0;
  }
  if (rPow <= eps) return 0.0;
  const alpha = dot / (rPow + eps);
  let projPow = 0.0;
  let noisePow = 0.0;
  for (let i = 0; i < n; i++) {
    const r0 = ref[i] - rMean;
    const e0 = est[i] - eMean;
    const p = alpha * r0;
    const err = e0 - p;
    projPow += p * p;
    noisePow += err * err;
  }
  const val = 10.0 * Math.log10((projPow + eps) / (noisePow + eps));
  return Number.isFinite(val) ? val : 0.0;
}

function computePcmStats(samples) {
  const n = samples.length;
  if (!n) return { rms: 0.0, rmsDb: -120.0, peak: 0.0 };
  let sq = 0.0;
  let peak = 0.0;
  for (let i = 0; i < n; i++) {
    const v = samples[i];
    sq += v * v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
  }
  const rms = Math.sqrt(sq / n);
  const rmsDb = 20.0 * Math.log10(Math.max(rms, 1e-6));
  return { rms, rmsDb, peak };
}

function normalizeClearConfig(raw = {}) {
  const nFft = Number(raw.nFft ?? raw.n_fft ?? CLEAR_DEFAULT_CONFIG.nFft);
  const nBlocks = Number(raw.nBlocks ?? raw.n_blocks ?? CLEAR_DEFAULT_CONFIG.nBlocks);
  const dModel = Number(raw.dModel ?? raw.d_model ?? CLEAR_DEFAULT_CONFIG.dModel);
  const convKernel = Number(raw.convKernel ?? raw.conv_kernel ?? CLEAR_DEFAULT_CONFIG.convKernel);
  const gruHidden = Number(raw.gruHidden ?? raw.gru_hidden ?? CLEAR_DEFAULT_CONFIG.gruHidden);
  return {
    sampleRate: Number(raw.sampleRate ?? raw.sample_rate ?? CLEAR_DEFAULT_CONFIG.sampleRate),
    nFft,
    hopLength: Number(raw.hopLength ?? raw.hop_length ?? CLEAR_DEFAULT_CONFIG.hopLength),
    winLength: Number(raw.winLength ?? raw.win_length ?? CLEAR_DEFAULT_CONFIG.winLength),
    nBins: Number(raw.nBins ?? raw.n_bins ?? ((nFft >> 1) + 1)),
    cacheDim: Number(raw.cacheDim ?? raw.cache_dim ?? (nBlocks * dModel * (convKernel - 1) + gruHidden)),
  };
}

function parseEngineArgs(arg1, arg2, arg3) {
  if (typeof arg1 === "string") return { basePath: arg1, ...(arg2 && typeof arg2 === "object" ? arg2 : {}) };
  if (arg1 && typeof arg1 === "object" && (typeof arg1.Tensor === "function" || typeof arg1.InferenceSession === "object")) {
    return { ort: arg1, session: arg2 || null, meta: arg3 || null };
  }
  return arg1 && typeof arg1 === "object" ? arg1 : {};
}

async function loadOnnxBuffer({ basePath, family, variants, filename, label, modelStore, fetchFn, hasCustomFetch, onProgress, basePct, spanPct }) {
  if (modelStore && typeof modelStore.ensureFamilyFile === "function") {
    return await modelStore.ensureFamilyFile(family, filename, { onProgress });
  }
  const sha256 = hasCustomFetch ? null : await lookupManifestSha256(basePath, family, variants, filename);
  const url = `${basePath}/${filename}`;
  if (!hasCustomFetch && sha256 && globalThis.crypto?.subtle) {
    const store = modelStore || new ModelStore({ fetchFn });
    return await store.fetchVerifiedShard(
      { name: filename, sha256, mirrors: [url] },
      {
        onProgress: (p) => {
          if (!onProgress) return;
          const pct = p.totalBytes > 0 ? Math.round(basePct + (spanPct * p.receivedBytes) / p.totalBytes) : basePct + spanPct;
          onProgress(Math.min(basePct + spanPct, pct), `${label} (${p.phase})`);
        },
      },
    );
  }
  if (hasCustomFetch) {
    const resp = await fetchFn(url);
    if (!resp.ok) throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
    return await resp.arrayBuffer();
  }
  return await fetchCachedBuffer(url, label, onProgress, basePct, spanPct, sha256);
}

export class ClearONNXEngine {
  constructor(arg1 = "./models", arg2 = null, arg3 = null) {
    const opts = parseEngineArgs(arg1, arg2, arg3);
    this.basePath = opts.basePath || "./models";
    this.ort = opts.ort || null;
    this.session = opts.session || null;
    this.meta = opts.meta || null;
    this.modelStore = opts.modelStore || null;
    this._hasCustomFetch = typeof opts.fetchFn === "function";
    this.fetchFn = opts.fetchFn || ((...a) => globalThis.fetch(...a));
    this._loading = null;
    this.config = normalizeClearConfig(this.meta?.config || {});
    this.reset();
  }

  async ensureLoaded(onProgress = null) {
    if (this.session) {
      this.config = normalizeClearConfig(this.meta?.config || {});
      return this.meta;
    }
    if (this._loading) return this._loading;
    this._loading = (async () => {
      const ort = this.ort || globalThis.ort;
      if (!ort) throw new Error("ONNX Runtime Web (ort) did not load.");
      this.ort = ort;
      if (ort.env?.wasm) {
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
      }
      onProgress?.(5, "Loading Shobdo Clear metadata");
      if (!this.meta) {
        try {
          const mr = await this.fetchFn(`${this.basePath}/${CLEAR_META_FILE}`);
          if (!mr.ok) throw new Error(`Clear metadata missing (HTTP ${mr.status})`);
          this.meta = await mr.json();
        } catch (err) {
          reportDiagnostic("clear-meta", err);
          throw err;
        }
      }
      this.config = normalizeClearConfig(this.meta?.config || {});
      const onnxFile = this.meta?.onnx_file || CLEAR_ONNX_FILE;
      const buf = await loadOnnxBuffer({
        basePath: this.basePath,
        family: "clear",
        variants: ["v1-int8", "default"],
        filename: onnxFile,
        label: "Shobdo Clear",
        modelStore: this.modelStore,
        fetchFn: this.fetchFn,
        hasCustomFetch: this._hasCustomFetch,
        onProgress,
        basePct: 10,
        spanPct: 85,
      });
      onProgress?.(96, "Initializing Shobdo Clear WASM session");
      this.session = await ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      this.reset();
      onProgress?.(100, "Shobdo Clear ready locally");
      return this.meta;
    })();
    try {
      return await this._loading;
    } catch (err) {
      this._loading = null;
      throw err;
    }
  }

  reset() {
    const ort = this.ort || globalThis.ort;
    const { nFft, hopLength, winLength, cacheDim } = this.config;
    const overlap = Math.max(0, nFft - hopLength);
    this._inBuf = new Float32Array(overlap);
    this._olaBuf = new Float32Array(overlap);
    this._pending = [];
    this._win = buildClearSqrtHann(winLength);
    this._frameBuf = new Float32Array(nFft);
    this.cache = ort?.Tensor
      ? new ort.Tensor("float32", new Float32Array(cacheDim), [1, cacheDim])
      : { data: new Float32Array(cacheDim), dims: [1, cacheDim] };
  }

  resetState() {
    this.reset();
  }

  async enhanceHop(hopSamples) {
    await this.ensureLoaded();
    const ort = this.ort || globalThis.ort;
    const { nFft, hopLength, nBins, cacheDim } = this.config;
    const overlap = nFft - hopLength;
    const frame = this._frameBuf;
    frame.set(this._inBuf, 0);
    for (let i = 0; i < hopLength; i++) {
      const s = i < hopSamples.length ? Number(hopSamples[i]) : 0.0;
      frame[overlap + i] = Number.isFinite(s) ? s : 0.0;
    }
    this._inBuf.set(frame.subarray(hopLength, nFft), 0);

    const win = this._win;
    const windowed = new Float32Array(nFft);
    for (let i = 0; i < nFft; i++) windowed[i] = frame[i] * win[i];

    const { re, im } = rfftGeneral(windowed, nFft);
    const specRi = new Float32Array(2 * nBins);
    specRi.set(re, 0);
    specRi.set(im, nBins);

    const cacheTensor =
      this.cache && typeof this.cache.dims !== "undefined" && typeof this.cache.type === "string"
        ? this.cache
        : new ort.Tensor("float32", this.cache?.data || new Float32Array(cacheDim), [1, cacheDim]);

    const out = await this.session.run({
      spec_ri: new ort.Tensor("float32", specRi, [1, 1, 2 * nBins]),
      cache_in: cacheTensor,
    });
    if (out.cache_out) this.cache = out.cache_out;
    const cleanData = out.clean_ri?.data;
    const cr = cleanData.subarray(0, nBins);
    const ci = cleanData.subarray(nBins, 2 * nBins);
    const tdRaw = irfftGeneral(cr, ci, nFft);
    const outHop = new Float32Array(hopLength);
    for (let i = 0; i < hopLength; i++) {
      outHop[i] = this._olaBuf[i] + tdRaw[i] * win[i];
    }
    for (let i = 0; i < overlap; i++) {
      this._olaBuf[i] = tdRaw[hopLength + i] * win[hopLength + i];
    }
    return outHop;
  }

  async enhanceChunk(pcmSamples, { sampleRate = null } = {}) {
    await this.ensureLoaded();
    const sr = Number(sampleRate || this.config.sampleRate);
    const rawIn = pcmSamples || [];
    let raw = new Float32Array(rawIn.length);
    for (let i = 0; i < rawIn.length; i++) {
      const v = Number(rawIn[i]);
      raw[i] = Number.isFinite(v) ? v : 0.0;
    }
    if (sr !== this.config.sampleRate && raw.length > 0) {
      raw = resampleFir(raw, sr, this.config.sampleRate);
    }
    for (let i = 0; i < raw.length; i++) this._pending.push(raw[i]);
    const hop = this.config.hopLength;
    const hops = [];
    let pos = 0;
    while (pos + hop <= this._pending.length) {
      const blk = this._pending.slice(pos, pos + hop);
      hops.push(await this.enhanceHop(blk));
      pos += hop;
    }
    if (pos > 0) this._pending = this._pending.slice(pos);
    const out = new Float32Array(hops.length * hop);
    for (let i = 0; i < hops.length; i++) out.set(hops[i], i * hop);
    return out;
  }

  async enhancePcm(pcmSamples, { sampleRate = null } = {}) {
    await this.ensureLoaded();
    this.reset();
    const sr = Number(sampleRate || this.config.sampleRate);
    const rawIn = pcmSamples || [];
    let raw = new Float32Array(rawIn.length);
    for (let i = 0; i < rawIn.length; i++) {
      const v = Number(rawIn[i]);
      raw[i] = Number.isFinite(v) ? v : 0.0;
    }
    if (sr !== this.config.sampleRate && raw.length > 0) {
      raw = resampleFir(raw, sr, this.config.sampleRate);
    }
    const nOrig = raw.length;
    const inStats = computePcmStats(raw);
    if (nOrig === 0) {
      return {
        pcm: new Float32Array(0),
        sampleRate: this.config.sampleRate,
        frames: 0,
        inputRmsDb: inStats.rmsDb,
        outputRmsDb: inStats.rmsDb,
        stats: {
          inputRms: 0.0,
          outputRms: 0.0,
          inputRmsDb: inStats.rmsDb,
          outputRmsDb: inStats.rmsDb,
          inputPeak: 0.0,
          outputPeak: 0.0,
          rmsDeltaDb: 0.0,
        },
      };
    }
    const hop = this.config.hopLength;
    const pad = nOrig % hop !== 0 ? hop - (nOrig % hop) : 0;
    const padded = new Float32Array(nOrig + pad + hop);
    padded.set(raw, 0);
    const enhanced = await this.enhanceChunk(padded, { sampleRate: this.config.sampleRate });
    const outPcm = new Float32Array(nOrig);
    const avail = Math.min(nOrig, Math.max(0, enhanced.length - hop));
    for (let i = 0; i < avail; i++) {
      const v = enhanced[hop + i];
      outPcm[i] = v < -1.0 ? -1.0 : v > 1.0 ? 1.0 : v;
    }
    const outStats = computePcmStats(outPcm);
    return {
      pcm: outPcm,
      sampleRate: this.config.sampleRate,
      frames: Math.ceil(nOrig / hop) + 1,
      inputRmsDb: Math.round(inStats.rmsDb * 100) / 100,
      outputRmsDb: Math.round(outStats.rmsDb * 100) / 100,
      stats: {
        inputRms: Math.round(inStats.rms * 1e6) / 1e6,
        outputRms: Math.round(outStats.rms * 1e6) / 1e6,
        inputRmsDb: Math.round(inStats.rmsDb * 100) / 100,
        outputRmsDb: Math.round(outStats.rmsDb * 100) / 100,
        inputPeak: Math.round(inStats.peak * 1e6) / 1e6,
        outputPeak: Math.round(outStats.peak * 1e6) / 1e6,
        rmsDeltaDb: Math.round((outStats.rmsDb - inStats.rmsDb) * 100) / 100,
      },
    };
  }
}
