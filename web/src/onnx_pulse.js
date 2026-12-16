/**
 * Browser/Worker/Node ONNX Runtime streaming runner for Shobdo Pulse v1.0 VAD, accent & SNR.
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { resampleFir } from "./ear_frontend.js";
import { ModelStore } from "./model_store.js";
import { fetchCachedBuffer, lookupManifestSha256, reportDiagnostic } from "./shared.js";

export const PULSE_ONNX_FILE = "shobdo-pulse-v1-int8.onnx";
export const PULSE_META_FILE = "shobdo-pulse-meta.json";
export const PULSE_LOG_FLOOR = 1e-6;
export const PULSE_SNR_MIN_DB = -15.0;
export const PULSE_SNR_MAX_DB = 35.0;
export const PULSE_ACCENT_LABELS = Object.freeze([
  "standard_bd",
  "standard_in",
  "sylhet",
  "chittagong",
  "noakhali_barishal",
  "non_speech",
]);

export const PULSE_DEFAULT_CONFIG = Object.freeze({
  sampleRate: 16000,
  frameMs: 20,
  nFft: 512,
  nMels: 40,
  fmin: 50.0,
  fmax: 7600.0,
  preemph: 0.97,
  dModel: 48,
  nBlocks: 3,
  convKernel: 5,
  dFf: 192,
  gruHidden: 128,
  nAccentClasses: 6,
  frameSamples: 320,
  cacheDim: 704,
  accentLabels: PULSE_ACCENT_LABELS,
});

const _HANN_CACHE = new Map();
const _MEL_CACHE = new Map();

function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function softmax(logits) {
  const n = logits.length;
  if (!n) return [];
  let maxVal = -Infinity;
  const clean = new Array(n);
  for (let i = 0; i < n; i++) {
    const v = Number(logits[i]);
    const fv = Number.isFinite(v) ? v : 0.0;
    clean[i] = fv;
    if (fv > maxVal) maxVal = fv;
  }
  const exps = new Array(n);
  let sum = 0.0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(clean[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  if (!(sum > 0.0) || !Number.isFinite(sum)) return new Array(n).fill(1.0 / n);
  for (let i = 0; i < n; i++) exps[i] /= sum;
  return exps;
}

function hzToMel(hz) {
  return 2595.0 * Math.log10(1.0 + hz / 700.0);
}

function melToHz(mel) {
  return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
}

export function buildPulseHannWindow(winLen = 320) {
  const n = Math.trunc(winLen);
  if (_HANN_CACHE.has(n)) return _HANN_CACHE.get(n);
  const win = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    win[i] = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / n);
  }
  _HANN_CACHE.set(n, win);
  return win;
}

export function buildPulseMelBank(sr = 16000, nFft = 512, nMels = 40, fmin = 50.0, fmax = 7600.0) {
  const key = `${sr}|${nFft}|${nMels}|${fmin}|${fmax}`;
  if (_MEL_CACHE.has(key)) return _MEL_CACHE.get(key);
  const nBins = (nFft >> 1) + 1;
  const mLo = hzToMel(fmin);
  const mHi = hzToMel(fmax);
  const hzPts = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    hzPts[i] = melToHz(mLo + ((mHi - mLo) * i) / (nMels + 1));
  }
  const freqs = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) freqs[k] = (sr * k) / nFft;
  const bank = [];
  for (let m = 0; m < nMels; m++) {
    const left = hzPts[m];
    const center = hzPts[m + 1];
    const right = hzPts[m + 2];
    const sp = [];
    for (let k = 0; k < nBins; k++) {
      const f = freqs[k];
      let w = 0.0;
      if (f > left && f < center) w = (f - left) / Math.max(center - left, 1e-12);
      else if (f >= center && f < right) w = (right - f) / Math.max(right - center, 1e-12);
      if (w > 0.0) sp.push([k, w]);
    }
    if (!sp.length) {
      let bestK = 0;
      let bestDist = Infinity;
      for (let k = 0; k < nBins; k++) {
        const d = Math.abs(freqs[k] - center);
        if (d < bestDist) {
          bestDist = d;
          bestK = k;
        }
      }
      sp.push([bestK, 1.0]);
    }
    bank.push(sp);
  }
  _MEL_CACHE.set(key, bank);
  return bank;
}

function radix2PowerSpectrum(frame, nFft) {
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  for (let i = 0; i < frame.length; i++) re[i] = frame[i];
  let j = 0;
  for (let i = 1; i < nFft; i++) {
    let bit = nFft >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
    }
  }
  for (let len = 2; len <= nFft; len <<= 1) {
    const half = len >> 1;
    const ang = (-2.0 * Math.PI) / len;
    const wlr = Math.cos(ang);
    const wli = Math.sin(ang);
    for (let i = 0; i < nFft; i += len) {
      let wr = 1.0;
      let wi = 0.0;
      for (let k = 0; k < half; k++) {
        const ur = re[i + k];
        const ui = im[i + k];
        const vr = re[i + k + half] * wr - im[i + k + half] * wi;
        const vi = re[i + k + half] * wi + im[i + k + half] * wr;
        re[i + k] = ur + vr;
        im[i + k] = ui + vi;
        re[i + k + half] = ur - vr;
        im[i + k + half] = ui - vi;
        const nwr = wr * wlr - wi * wli;
        wi = wr * wli + wi * wlr;
        wr = nwr;
      }
    }
  }
  const nBins = (nFft >> 1) + 1;
  const pwr = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) pwr[k] = re[k] * re[k] + im[k] * im[k];
  return pwr;
}

function normalizePulseConfig(raw = {}) {
  const sampleRate = Number(raw.sampleRate ?? raw.sample_rate ?? PULSE_DEFAULT_CONFIG.sampleRate);
  const frameMs = Number(raw.frameMs ?? raw.frame_ms ?? PULSE_DEFAULT_CONFIG.frameMs);
  const nFft = Number(raw.nFft ?? raw.n_fft ?? PULSE_DEFAULT_CONFIG.nFft);
  const nMels = Number(raw.nMels ?? raw.n_mels ?? PULSE_DEFAULT_CONFIG.nMels);
  const fmin = Number(raw.fmin ?? PULSE_DEFAULT_CONFIG.fmin);
  const fmax = Number(raw.fmax ?? PULSE_DEFAULT_CONFIG.fmax);
  const preemph = Number(raw.preemph ?? PULSE_DEFAULT_CONFIG.preemph);
  const dModel = Number(raw.dModel ?? raw.d_model ?? PULSE_DEFAULT_CONFIG.dModel);
  const nBlocks = Number(raw.nBlocks ?? raw.n_blocks ?? PULSE_DEFAULT_CONFIG.nBlocks);
  const convKernel = Number(raw.convKernel ?? raw.conv_kernel ?? PULSE_DEFAULT_CONFIG.convKernel);
  const gruHidden = Number(raw.gruHidden ?? raw.gru_hidden ?? PULSE_DEFAULT_CONFIG.gruHidden);
  const nAccentClasses = Number(raw.nAccentClasses ?? raw.n_accent_classes ?? PULSE_DEFAULT_CONFIG.nAccentClasses);
  const frameSamples = Number(raw.frameSamples ?? raw.frame_samples ?? Math.trunc((sampleRate * frameMs) / 1000));
  const cacheDim = Number(raw.cacheDim ?? raw.cache_dim ?? (nBlocks * dModel * (convKernel - 1) + gruHidden));
  const accentLabels = Array.isArray(raw.accentLabels || raw.accent_labels)
    ? [...(raw.accentLabels || raw.accent_labels)]
    : [...PULSE_ACCENT_LABELS];
  return {
    sampleRate,
    frameMs,
    nFft,
    nMels,
    fmin,
    fmax,
    preemph,
    dModel,
    nBlocks,
    convKernel,
    gruHidden,
    nAccentClasses,
    frameSamples,
    cacheDim,
    accentLabels,
  };
}

export function extractPulseLogMelFrame(
  pcmFrame,
  { config = null, prevSample = 0.0, mean = null, invStd = null } = {},
) {
  const cfg = normalizePulseConfig(config || {});
  const winLen = cfg.frameSamples;
  const pre = cfg.preemph;
  let prev = Number.isFinite(Number(prevSample)) ? Number(prevSample) : 0.0;
  const win = buildPulseHannWindow(winLen);
  const windowed = new Float64Array(winLen);
  const limit = Math.min(pcmFrame ? pcmFrame.length : 0, winLen);
  for (let i = 0; i < winLen; i++) {
    const raw = i < limit ? Number(pcmFrame[i]) : 0.0;
    const s = Number.isFinite(raw) ? raw : 0.0;
    windowed[i] = (s - pre * prev) * win[i];
    prev = s;
  }
  const pwr = radix2PowerSpectrum(windowed, cfg.nFft);
  const bank = buildPulseMelBank(cfg.sampleRate, cfg.nFft, cfg.nMels, cfg.fmin, cfg.fmax);
  const useNorm = Array.isArray(mean) && Array.isArray(invStd) && mean.length >= cfg.nMels && invStd.length >= cfg.nMels;
  const logFloorVal = Math.log(PULSE_LOG_FLOOR);
  const mel = new Float32Array(cfg.nMels);
  for (let m = 0; m < cfg.nMels; m++) {
    let e = 0.0;
    for (const [k, w] of bank[m]) e += pwr[k] * w;
    let lv = Math.log(Math.max(e, PULSE_LOG_FLOOR));
    if (useNorm) lv = (lv - Number(mean[m])) * Number(invStd[m]);
    mel[m] = Number.isFinite(lv) ? lv : logFloorVal;
  }
  return { mel, prevSample: prev };
}

export function extractPulseLogMelFrames(
  pcm,
  { config = null, prevSample = 0.0, mean = null, invStd = null, padLast = false } = {},
) {
  const cfg = normalizePulseConfig(config || {});
  const step = cfg.frameSamples;
  const n = pcm ? pcm.length : 0;
  let prev = Number.isFinite(Number(prevSample)) ? Number(prevSample) : 0.0;
  if (!n) return { frames: [], mel: new Float32Array(0), numFrames: 0, prevSample: prev };
  const frames = [];
  let pos = 0;
  while (pos + step <= n) {
    const slice = pcm.subarray ? pcm.subarray(pos, pos + step) : pcm.slice(pos, pos + step);
    const res = extractPulseLogMelFrame(slice, { config: cfg, prevSample: prev, mean, invStd });
    frames.push(res.mel);
    prev = res.prevSample;
    pos += step;
  }
  if (padLast && pos < n) {
    const slice = pcm.subarray ? pcm.subarray(pos) : pcm.slice(pos);
    const res = extractPulseLogMelFrame(slice, { config: cfg, prevSample: prev, mean, invStd });
    frames.push(res.mel);
    prev = res.prevSample;
  }
  const mel = new Float32Array(frames.length * cfg.nMels);
  for (let i = 0; i < frames.length; i++) mel.set(frames[i], i * cfg.nMels);
  return { frames, mel, numFrames: frames.length, prevSample: prev };
}

export class StreamingEndpointer {
  constructor({
    frameMs = 20,
    onsetThreshold = 0.55,
    offsetThreshold = 0.35,
    endpointThreshold = 0.65,
    minSpeechMs = 120,
    hangoverMs = 400,
    endpointFastHangoverMs = 160,
    bargeInMs = 100,
    bargeInThreshold = null,
  } = {}) {
    if (Math.trunc(frameMs) <= 0) throw new Error(`frameMs must be > 0, got ${frameMs}`);
    if (!(0.0 < offsetThreshold && offsetThreshold <= onsetThreshold && onsetThreshold < 1.0)) {
      throw new Error("Invalid hysteresis thresholds");
    }
    if (!(0.0 < endpointThreshold && endpointThreshold <= 1.0)) {
      throw new Error("Invalid endpointThreshold");
    }
    const bThr = bargeInThreshold === null || bargeInThreshold === undefined ? onsetThreshold : Number(bargeInThreshold);
    if (!(0.0 < bThr && bThr < 1.0)) throw new Error("Invalid bargeInThreshold");
    this.frameMs = Math.trunc(frameMs);
    this.onsetThreshold = Number(onsetThreshold);
    this.offsetThreshold = Number(offsetThreshold);
    this.endpointThreshold = Number(endpointThreshold);
    this.bargeInThreshold = bThr;
    this.minSpeechMs = Math.max(this.frameMs, Math.trunc(minSpeechMs));
    this.hangoverMs = Math.max(this.frameMs, Math.trunc(hangoverMs));
    this.endpointFastHangoverMs = Math.max(this.frameMs, Math.min(this.hangoverMs, Math.trunc(endpointFastHangoverMs)));
    this.bargeInMs = Math.max(this.frameMs, Math.trunc(bargeInMs));
    this.minSpeechFrames = Math.max(1, Math.ceil(this.minSpeechMs / this.frameMs));
    this.hangoverFrames = Math.max(1, Math.ceil(this.hangoverMs / this.frameMs));
    this.endpointFastFrames = Math.max(1, Math.ceil(this.endpointFastHangoverMs / this.frameMs));
    this.bargeInFrames = Math.max(1, Math.ceil(this.bargeInMs / this.frameMs));
    this.reset();
  }

  reset() {
    this.inSpeech = false;
    this.frameIndex = 0;
    this.segmentStartFrame = null;
    this.lastSegmentFrames = null;
    this._onsetRun = 0;
    this._speechFrames = 0;
    this._hangoverRun = 0;
    this._endpointHighRun = 0;
    this._bargeInRun = 0;
    this._bargeInTriggered = false;
  }

  _clearActive() {
    this.inSpeech = false;
    this.segmentStartFrame = null;
    this._onsetRun = 0;
    this._speechFrames = 0;
    this._hangoverRun = 0;
    this._endpointHighRun = 0;
  }

  step(speechProb, endpointProb = 0.0, { ttsActive = false } = {}) {
    const sp = clamp(Number(speechProb), 0.0, 1.0);
    const ep = clamp(Number(endpointProb), 0.0, 1.0);
    const cur = this.frameIndex;
    this.frameIndex += 1;
    if (ttsActive) {
      if (!this._bargeInTriggered) {
        if (sp >= this.bargeInThreshold) {
          this._bargeInRun += 1;
          if (this._bargeInRun >= this.bargeInFrames) {
            this._bargeInTriggered = true;
            this.inSpeech = true;
            this._onsetRun = 0;
            this._speechFrames = this._bargeInRun;
            this._hangoverRun = 0;
            this._endpointHighRun = 0;
            this.segmentStartFrame = Math.max(0, cur - this._bargeInRun + 1);
            return "barge_in";
          }
        } else {
          this._bargeInRun = 0;
        }
        return "silence";
      }
    } else {
      this._bargeInRun = 0;
      this._bargeInTriggered = false;
    }
    if (!this.inSpeech) {
      if (sp >= this.onsetThreshold) {
        this._onsetRun += 1;
        if (this._onsetRun >= this.minSpeechFrames) {
          this.inSpeech = true;
          this._speechFrames = this._onsetRun;
          this._hangoverRun = 0;
          this._endpointHighRun = 0;
          this.segmentStartFrame = Math.max(0, cur - this._onsetRun + 1);
          this._onsetRun = 0;
          return "onset";
        }
      } else {
        this._onsetRun = 0;
      }
      return "silence";
    }
    if (sp >= this.offsetThreshold) {
      this._hangoverRun = 0;
      this._endpointHighRun = 0;
      this._speechFrames += 1;
      return "speech";
    }
    this._hangoverRun += 1;
    this._endpointHighRun = ep >= this.endpointThreshold ? this._endpointHighRun + 1 : 0;
    if (
      this._hangoverRun >= this.hangoverFrames ||
      (this._hangoverRun >= this.endpointFastFrames && this._endpointHighRun >= this.endpointFastFrames)
    ) {
      this.lastSegmentFrames = [this.segmentStartFrame !== null ? this.segmentStartFrame : cur, cur + 1];
      this._clearActive();
      return "endpoint";
    }
    this._speechFrames += 1;
    return "hangover";
  }

  flush() {
    if (!this.inSpeech) return null;
    const start = this.segmentStartFrame !== null ? this.segmentStartFrame : Math.max(0, this.frameIndex - 1);
    this.lastSegmentFrames = [start, this.frameIndex];
    this._clearActive();
    return "endpoint";
  }
}

function parseEngineArgs(arg1, arg2, arg3) {
  if (typeof arg1 === "string") return { basePath: arg1, ...(arg2 && typeof arg2 === "object" ? arg2 : {}) };
  if (arg1 && typeof arg1 === "object" && (typeof arg1.Tensor === "function" || typeof arg1.InferenceSession === "object")) {
    return { ort: arg1, session: arg2 || null, meta: arg3 || null };
  }
  return arg1 && typeof arg1 === "object" ? arg1 : {};
}

async function fetchJsonWith(fetchFn, url, label) {
  const resp = await fetchFn(url);
  if (!resp.ok) throw new Error(`${label} missing (HTTP ${resp.status})`);
  return await resp.json();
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

export class PulseONNXEngine {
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
    this.endpointer = new StreamingEndpointer();
    this._applyMeta(this.meta);
    this.reset();
  }

  _applyMeta(meta) {
    this.config = normalizePulseConfig(meta?.config || {});
    this.melMean = Array.isArray(meta?.mel_mean) ? meta.mel_mean.map(Number) : null;
    this.melInvStd = Array.isArray(meta?.mel_inv_std) ? meta.mel_inv_std.map(Number) : null;
    if (this.endpointer.frameMs !== this.config.frameMs) {
      this.endpointer = new StreamingEndpointer({ frameMs: this.config.frameMs });
    }
  }

  async ensureLoaded(onProgress = null) {
    if (this.session) {
      if (!this.config) this._applyMeta(this.meta);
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
      onProgress?.(5, "Loading Shobdo Pulse metadata");
      if (!this.meta) {
        try {
          this.meta = await fetchJsonWith(this.fetchFn, `${this.basePath}/${PULSE_META_FILE}`, "Pulse metadata");
        } catch (err) {
          reportDiagnostic("pulse-meta", err);
          throw err;
        }
      }
      this._applyMeta(this.meta);
      const onnxFile = this.meta?.onnx_file || PULSE_ONNX_FILE;
      const buf = await loadOnnxBuffer({
        basePath: this.basePath,
        family: "pulse",
        variants: ["v1-int8", "default"],
        filename: onnxFile,
        label: "Shobdo Pulse",
        modelStore: this.modelStore,
        fetchFn: this.fetchFn,
        hasCustomFetch: this._hasCustomFetch,
        onProgress,
        basePct: 10,
        spanPct: 85,
      });
      onProgress?.(96, "Initializing Shobdo Pulse WASM session");
      this.session = await ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      this.reset();
      onProgress?.(100, "Shobdo Pulse ready locally");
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
    this._pcmRemainder = [];
    this._prevSample = 0.0;
    this._frameIndex = 0;
    this.endpointer.reset();
    const cDim = this.config.cacheDim;
    this.cache = ort?.Tensor
      ? new ort.Tensor("float32", new Float32Array(cDim), [1, cDim])
      : { data: new Float32Array(cDim), dims: [1, cDim] };
  }

  resetState() {
    this.reset();
  }

  async processFrame(framePcm, { ttsActive = false } = {}) {
    await this.ensureLoaded();
    const ort = this.ort || globalThis.ort;
    const { mel, prevSample } = extractPulseLogMelFrame(framePcm, {
      config: this.config,
      prevSample: this._prevSample,
      mean: this.melMean,
      invStd: this.melInvStd,
    });
    this._prevSample = prevSample;

    const melTensor = new ort.Tensor("float32", mel, [1, 1, this.config.nMels]);
    const cacheTensor =
      this.cache && typeof this.cache.dims !== "undefined" && typeof this.cache.type === "string"
        ? this.cache
        : new ort.Tensor("float32", this.cache?.data || new Float32Array(this.config.cacheDim), [1, this.config.cacheDim]);

    const out = await this.session.run({ mel: melTensor, cache_in: cacheTensor });
    const sp = clamp(Number(out.speech_prob?.data?.[0] ?? 0.0), 0.0, 1.0);
    const ep = clamp(Number(out.endpoint_prob?.data?.[0] ?? 0.0), 0.0, 1.0);
    const snrDb = clamp(Number(out.snr_est_db?.data?.[0] ?? PULSE_SNR_MIN_DB), PULSE_SNR_MIN_DB, PULSE_SNR_MAX_DB);
    if (out.cache_out) this.cache = out.cache_out;

    const accRaw = out.accent_logits?.data ? Array.from(out.accent_logits.data, (v) => (Number.isFinite(Number(v)) ? Number(v) : 0.0)) : [];
    const accentProbs = softmax(accRaw);
    const labels = this.config.accentLabels;
    const accentProbMap = {};
    let bestIdx = 0;
    let bestLogit = -Infinity;
    for (let i = 0; i < accRaw.length; i++) {
      if (accRaw[i] > bestLogit) {
        bestLogit = accRaw[i];
        bestIdx = i;
      }
      const lbl = i < labels.length ? labels[i] : `accent_${i}`;
      accentProbMap[lbl] = accentProbs[i];
    }
    const accentLabel = bestIdx < labels.length ? labels[bestIdx] : `accent_${bestIdx}`;
    const state = this.endpointer.step(sp, ep, { ttsActive });
    const idx = this._frameIndex;
    this._frameIndex += 1;

    return {
      frameIndex: idx,
      timestampMs: idx * this.config.frameMs,
      speechProb: sp,
      endpointProb: ep,
      accentLogits: accRaw,
      accentProbs,
      accent_probs: accentProbMap,
      accentLabel,
      snrDb,
      snr_db: snrDb,
      state,
      isSpeech: state === "onset" || state === "speech" || state === "hangover" || state === "barge_in",
      isEndpoint: state === "endpoint",
      isBargeIn: state === "barge_in",
    };
  }

  async processChunk(pcm, { sampleRate = null, ttsActive = false } = {}) {
    await this.ensureLoaded();
    const sr = sampleRate === null || sampleRate === undefined ? this.config.sampleRate : Number(sampleRate);
    let samples = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm || []);
    if (sr !== this.config.sampleRate && samples.length > 0) {
      samples = resampleFir(samples, sr, this.config.sampleRate);
    }
    for (let i = 0; i < samples.length; i++) this._pcmRemainder.push(samples[i]);
    const step = this.config.frameSamples;
    const results = [];
    let pos = 0;
    while (pos + step <= this._pcmRemainder.length) {
      const frame = this._pcmRemainder.slice(pos, pos + step);
      results.push(await this.processFrame(frame, { ttsActive }));
      pos += step;
    }
    if (pos > 0) this._pcmRemainder = this._pcmRemainder.slice(pos);
    return results;
  }

  _summarizeSegment(startFrame, endFrame, frames, maxMs) {
    const fms = this.config.frameMs;
    const startMs = Math.min(maxMs, startFrame * fms);
    let endMs = Math.min(maxMs, endFrame * fms);
    if (endMs < startMs) endMs = startMs;
    const n = Math.max(frames.length, 1);
    let sumSp = 0.0;
    let sumSnr = 0.0;
    for (const f of frames) {
      sumSp += f.speechProb;
      sumSnr += f.snrDb;
    }
    const meanSp = sumSp / n;
    const meanSnr = sumSnr / n;
    const nonHangover = frames.filter((f) => f.state !== "hangover");
    const speechOnly = nonHangover.length ? nonHangover : frames;
    const nCls = this.config.nAccentClasses;
    const agg = new Array(nCls).fill(0.0);
    for (const f of speechOnly) {
      for (let i = 0; i < Math.min(nCls, f.accentProbs.length); i++) agg[i] += f.accentProbs[i];
    }
    const denom = Math.max(speechOnly.length, 1);
    const avgProbs = agg.map((v) => v / denom);
    const speechClsCount = Math.max(1, nCls - 1);
    let bestIdx = 0;
    for (let i = 1; i < speechClsCount; i++) {
      if (avgProbs[i] > avgProbs[bestIdx]) bestIdx = i;
    }
    const labels = this.config.accentLabels;
    const accentProbMap = {};
    for (let i = 0; i < nCls; i++) {
      accentProbMap[i < labels.length ? labels[i] : `accent_${i}`] = avgProbs[i];
    }
    return {
      startMs: Math.round(startMs * 100) / 100,
      endMs: Math.round(endMs * 100) / 100,
      startSample: Math.round((startMs * this.config.sampleRate) / 1000.0),
      endSample: Math.round((endMs * this.config.sampleRate) / 1000.0),
      durationMs: Math.round((endMs - startMs) * 100) / 100,
      meanSpeechProb: Math.round(meanSp * 1e6) / 1e6,
      meanSnrDb: Math.round(meanSnr * 1e3) / 1e3,
      snr_db: Math.round(meanSnr * 1e3) / 1e3,
      accentLabel: bestIdx < labels.length ? labels[bestIdx] : `accent_${bestIdx}`,
      accentConfidence: Math.round(avgProbs[bestIdx] * 1e6) / 1e6,
      accentProbs: avgProbs,
      accent_probs: accentProbMap,
    };
  }

  async detectSpeechSegments(pcm, { sampleRate = null, padTailSilenceMs = 500 } = {}) {
    await this.ensureLoaded();
    this.reset();
    const sr = sampleRate === null || sampleRate === undefined ? this.config.sampleRate : Number(sampleRate);
    let samples = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm || []);
    if (sr !== this.config.sampleRate && samples.length > 0) {
      samples = resampleFir(samples, sr, this.config.sampleRate);
    }
    if (!samples.length) return [];

    const padSamples = Math.max(0, Math.round((this.config.sampleRate * padTailSilenceMs) / 1000.0));
    const padded = new Float32Array(samples.length + padSamples);
    padded.set(samples, 0);
    const frames = await this.processChunk(padded, { sampleRate: this.config.sampleRate });
    const origDurationMs = (1000.0 * samples.length) / this.config.sampleRate;

    const segments = [];
    let activeFrames = [];
    let segStartIdx = null;
    for (let idx = 0; idx < frames.length; idx++) {
      const fr = frames[idx];
      if (fr.state === "onset" || fr.state === "barge_in") {
        const lookback = fr.state === "onset" ? this.endpointer.minSpeechFrames : this.endpointer.bargeInFrames;
        segStartIdx = Math.max(0, fr.frameIndex - lookback + 1);
        const startPos = Math.max(0, idx - lookback + 1);
        activeFrames = frames.slice(startPos, idx + 1);
      } else if ((fr.state === "speech" || fr.state === "hangover") && segStartIdx !== null) {
        activeFrames.push(fr);
      } else if (fr.state === "endpoint" && segStartIdx !== null) {
        const nonHang = activeFrames.filter((f) => f.state !== "hangover");
        const speechOnly = nonHang.length ? nonHang : activeFrames;
        const endIdx = speechOnly[speechOnly.length - 1].frameIndex + 1;
        segments.push(this._summarizeSegment(segStartIdx, endIdx, activeFrames, origDurationMs));
        segStartIdx = null;
        activeFrames = [];
      }
    }
    if (segStartIdx !== null && activeFrames.length) {
      const endIdx = activeFrames[activeFrames.length - 1].frameIndex + 1;
      segments.push(this._summarizeSegment(segStartIdx, endIdx, activeFrames, origDurationMs));
    }
    this.reset();
    return segments;
  }

  async analyzeAudio(pcm, { sampleRate = null, padTailSilenceMs = 500 } = {}) {
    await this.ensureLoaded();
    this.reset();
    const sr = sampleRate === null || sampleRate === undefined ? this.config.sampleRate : Number(sampleRate);
    let samples = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm || []);
    if (sr !== this.config.sampleRate && samples.length > 0) {
      samples = resampleFir(samples, sr, this.config.sampleRate);
    }
    const frames = samples.length ? await this.processChunk(samples, { sampleRate: this.config.sampleRate }) : [];
    const nCls = this.config.nAccentClasses;
    const agg = new Array(nCls).fill(0.0);
    let sumSnr = 0.0;
    for (const f of frames) {
      sumSnr += f.snrDb;
      for (let i = 0; i < Math.min(nCls, f.accentProbs.length); i++) agg[i] += f.accentProbs[i];
    }
    const denom = Math.max(frames.length, 1);
    const accentProbs = agg.map((v) => v / denom);
    const labels = this.config.accentLabels;
    const accentProbMap = {};
    let bestIdx = 0;
    for (let i = 0; i < nCls; i++) {
      accentProbMap[i < labels.length ? labels[i] : `accent_${i}`] = accentProbs[i];
      if (accentProbs[i] > accentProbs[bestIdx]) bestIdx = i;
    }
    const segments = await this.detectSpeechSegments(samples, { sampleRate: this.config.sampleRate, padTailSilenceMs });
    return {
      frames,
      segments,
      speechProbs: frames.map((f) => f.speechProb),
      accentProbs,
      accent_probs: accentProbMap,
      accentLabel: bestIdx < labels.length ? labels[bestIdx] : `accent_${bestIdx}`,
      snr_db: frames.length ? sumSnr / frames.length : PULSE_SNR_MIN_DB,
    };
  }
}
