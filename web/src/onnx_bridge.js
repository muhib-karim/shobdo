/**
 * Browser/Worker/Node ONNX Runtime runner for Shobdo Bridge v1.0 tri-modal retrieval.
 * Loads audio, vision, and text towers + exact UTF-8 FNV-1a text encoder and 40-mel frontend.
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { extractLogMel, resampleFir } from "./ear_frontend.js";
import { ModelStore } from "./model_store.js";
import { fetchCachedBuffer, lookupManifestSha256, reportDiagnostic } from "./shared.js";

export const BRIDGE_AUDIO_ONNX_FILE = "shobdo-bridge-audio-v1-int8.onnx";
export const BRIDGE_VISION_ONNX_FILE = "shobdo-bridge-vision-v1-int8.onnx";
export const BRIDGE_TEXT_ONNX_FILE = "shobdo-bridge-text-v1-int8.onnx";
export const BRIDGE_META_FILE = "shobdo-bridge-meta.json";

export const BRIDGE_DEFAULT_CONFIG = Object.freeze({
  embedDim: 384,
  mrlDims: Object.freeze([64, 128, 256, 384]),
  sampleRate: 16000,
  nMels: 40,
  visionHeight: 48,
  visionMaxW: 512,
  byteVocabSize: 260,
  ngramBuckets: 4096,
  maxSeqLen: 128,
});

const UTF8_ENC = new TextEncoder();

export function l2Normalize(vec, dim = null) {
  const len = dim === null || dim === undefined ? vec.length : Math.min(vec.length, Math.trunc(dim));
  const out = new Float32Array(len);
  let sq = 0.0;
  for (let i = 0; i < len; i++) {
    const v = Number(vec[i]);
    const fv = Number.isFinite(v) ? v : 0.0;
    out[i] = fv;
    sq += fv * fv;
  }
  const norm = Math.sqrt(sq);
  if (!(norm > 1e-12) || !Number.isFinite(norm)) return new Float32Array(len);
  const inv = 1.0 / norm;
  for (let i = 0; i < len; i++) out[i] *= inv;
  return out;
}

export function cosineSimilarity(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  if (n === 0) return 0.0;
  let dot = 0.0;
  let na = 0.0;
  let nb = 0.0;
  for (let i = 0; i < n; i++) {
    const x = Number(a[i]);
    const y = Number(b[i]);
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (!(denom > 1e-12)) return 0.0;
  return Math.max(-1.0, Math.min(1.0, dot / denom));
}

export function packBinaryCode(vec) {
  const n = vec?.length || 0;
  const out = new Uint8Array((n + 7) >> 3);
  for (let i = 0; i < n; i++) {
    if (Number(vec[i]) >= 0.0) out[i >> 3] |= 1 << (7 - (i & 7));
  }
  return out;
}

const POPCNT = (() => {
  const lut = new Uint8Array(256);
  for (let i = 0; i < 256; i++) {
    let x = i;
    let c = 0;
    while (x) {
      c += x & 1;
      x >>= 1;
    }
    lut[i] = c;
  }
  return lut;
})();

export function hammingSimilarity(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  if (n === 0) return 0.0;
  let diff = 0;
  for (let i = 0; i < n; i++) diff += POPCNT[(a[i] ^ b[i]) & 0xff];
  return 1.0 - (2.0 * diff) / (n * 8);
}

function normalizeBridgeConfig(raw = {}, meta = {}) {
  const mrl = Array.isArray(raw.mrlDims || raw.mrl_dims || meta?.mrl_dims)
    ? (raw.mrlDims || raw.mrl_dims || meta.mrl_dims).map(Number)
    : [...BRIDGE_DEFAULT_CONFIG.mrlDims];
  return {
    embedDim: Number(raw.embedDim ?? raw.embed_dim ?? meta?.embed_dim ?? BRIDGE_DEFAULT_CONFIG.embedDim),
    mrlDims: mrl,
    sampleRate: Number(raw.sampleRate ?? raw.sample_rate ?? BRIDGE_DEFAULT_CONFIG.sampleRate),
    nMels: Number(raw.nMels ?? raw.n_mels ?? BRIDGE_DEFAULT_CONFIG.nMels),
    visionHeight: Number(raw.visionHeight ?? raw.vision_height ?? BRIDGE_DEFAULT_CONFIG.visionHeight),
    visionMaxW: Number(raw.visionMaxW ?? raw.vision_max_w ?? BRIDGE_DEFAULT_CONFIG.visionMaxW),
    byteVocabSize: Number(raw.byteVocabSize ?? raw.byte_vocab_size ?? BRIDGE_DEFAULT_CONFIG.byteVocabSize),
    ngramBuckets: Number(raw.ngramBuckets ?? raw.ngram_buckets ?? BRIDGE_DEFAULT_CONFIG.ngramBuckets),
    maxSeqLen: Number(raw.maxSeqLen ?? raw.max_seq_len ?? BRIDGE_DEFAULT_CONFIG.maxSeqLen),
  };
}

export function encodeBridgeText(text, config = {}) {
  const cfg = normalizeBridgeConfig(config);
  const maxSeqLen = cfg.maxSeqLen;
  const ngramBuckets = cfg.ngramBuckets;
  const nfc = String(text ?? "").normalize("NFC").trim();
  let folded = "";
  for (let i = 0; i < nfc.length; i++) {
    const cp = nfc.charCodeAt(i);
    folded += cp >= 0x09e6 && cp <= 0x09ef ? String(cp - 0x09e6) : nfc[i];
  }
  const utf8 = UTF8_ENC.encode(folded);
  const take = Math.min(utf8.length, maxSeqLen - 2);
  const bIds = [1];
  for (let i = 0; i < take; i++) bIds.push(utf8[i] + 4);
  bIds.push(2);

  const ngIds = [];
  for (let idx = 0; idx < bIds.length; idx++) {
    let h = 2166136261;
    const prev = idx > 0 ? bIds[idx - 1] : 0;
    const cur = bIds[idx];
    const next = idx + 1 < bIds.length ? bIds[idx + 1] : 0;
    for (const x of [prev, cur, next]) {
      h = Math.imul((h ^ x) >>> 0, 16777619) >>> 0;
    }
    ngIds.push(1 + (h % Math.max(1, ngramBuckets - 1)));
  }

  const inputIds = new Array(maxSeqLen).fill(0);
  const ngramIds = new Array(maxSeqLen).fill(0);
  const attentionMask = new Array(maxSeqLen).fill(0);
  const copyLen = Math.min(maxSeqLen, bIds.length);
  for (let i = 0; i < copyLen; i++) {
    inputIds[i] = bIds[i];
    ngramIds[i] = ngIds[i];
    attentionMask[i] = 1;
  }
  return { inputIds, ngramIds, attentionMask };
}

export function extractBridgeLogMel40(pcm, { sampleRate = 16000, targetSampleRate = 16000, nMels = 40 } = {}) {
  let samples = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm || [], (v) => (Number.isFinite(Number(v)) ? Number(v) : 0.0));
  if (sampleRate !== targetSampleRate && samples.length > 0) {
    samples = resampleFir(samples, sampleRate, targetSampleRate);
  }
  const { mel: mel80, frames } = extractLogMel(samples);
  if (!frames) return { logMel: new Float32Array(0), frames: 0, nMels };
  const logMel = new Float32Array(frames * nMels);
  const means = new Float64Array(nMels);
  for (let t = 0; t < frames; t++) {
    const inOff = t * 80;
    const outOff = t * nMels;
    for (let b = 0; b < nMels; b++) {
      const v = 0.5 * (mel80[inOff + 2 * b] + mel80[inOff + 2 * b + 1]);
      logMel[outOff + b] = v;
      means[b] += v;
    }
  }
  for (let b = 0; b < nMels; b++) means[b] /= frames;
  for (let t = 0; t < frames; t++) {
    const outOff = t * nMels;
    for (let b = 0; b < nMels; b++) logMel[outOff + b] -= means[b];
  }
  return { logMel, frames, nMels };
}

export function prepareBridgeGrayscaleImage(lumaInput, { height = 48, width = null, normalize255 = false } = {}) {
  const H = Math.trunc(height);
  if (!lumaInput) throw new Error("Image input is required");
  let W;
  let data;
  if (Array.isArray(lumaInput) && Array.isArray(lumaInput[0])) {
    const inH = lumaInput.length;
    W = width !== null && width !== undefined ? Math.trunc(width) : lumaInput[0].length;
    if (inH !== H) throw new Error(`Expected image height ${H}, got ${inH}`);
    data = new Float32Array(H * W);
    for (let y = 0; y < H; y++) {
      const row = lumaInput[y];
      for (let x = 0; x < W; x++) {
        const raw = Number(row[x] ?? 0.0);
        data[y * W + x] = normalize255 ? (raw / 255.0 - 0.5) / 0.5 : raw;
      }
    }
  } else if (Array.isArray(lumaInput) && ArrayBuffer.isView(lumaInput[0])) {
    const inH = lumaInput.length;
    W = width !== null && width !== undefined ? Math.trunc(width) : lumaInput[0].length;
    if (inH !== H) throw new Error(`Expected image height ${H}, got ${inH}`);
    data = new Float32Array(H * W);
    const isU8 = lumaInput[0] instanceof Uint8Array;
    for (let y = 0; y < H; y++) {
      const row = lumaInput[y];
      for (let x = 0; x < W; x++) {
        const raw = Number(row[x] ?? 0.0);
        data[y * W + x] = normalize255 || isU8 ? (raw / 255.0 - 0.5) / 0.5 : raw;
      }
    }
  } else {
    const flat = lumaInput;
    W = width !== null && width !== undefined ? Math.trunc(width) : Math.floor(flat.length / H);
    if (W <= 0 || flat.length < H * W) {
      throw new Error(`Invalid flat grayscale image length ${flat.length} for height ${H}`);
    }
    const isU8 = flat instanceof Uint8Array;
    data = new Float32Array(H * W);
    for (let i = 0; i < H * W; i++) {
      const raw = Number(flat[i] ?? 0.0);
      data[i] = normalize255 || isU8 ? (raw / 255.0 - 0.5) / 0.5 : raw;
    }
  }
  return { data, height: H, width: W };
}

function parseEngineArgs(arg1, arg2, arg3) {
  if (typeof arg1 === "string") return { basePath: arg1, ...(arg2 && typeof arg2 === "object" ? arg2 : {}) };
  if (arg1 && typeof arg1 === "object" && (typeof arg1.Tensor === "function" || typeof arg1.InferenceSession === "object")) {
    return { ort: arg1, sessions: arg2 || null, meta: arg3 || null };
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

export class BridgeONNXEngine {
  constructor(arg1 = "./models", arg2 = null, arg3 = null) {
    const opts = parseEngineArgs(arg1, arg2, arg3);
    this.basePath = opts.basePath || "./models";
    this.ort = opts.ort || null;
    this.sessions = {
      audio: opts.sessions?.audio || opts.audioSession || null,
      vision: opts.sessions?.vision || opts.visionSession || null,
      text: opts.sessions?.text || opts.textSession || null,
    };
    this.meta = opts.meta || null;
    this.modelStore = opts.modelStore || null;
    this._hasCustomFetch = typeof opts.fetchFn === "function";
    this.fetchFn = opts.fetchFn || ((...a) => globalThis.fetch(...a));
    this._towerLoading = {};
    this._metaLoading = null;
    this.config = normalizeBridgeConfig(this.meta?.config || {}, this.meta || {});
  }

  async _ensureMeta() {
    if (this.meta) {
      this.config = normalizeBridgeConfig(this.meta?.config || {}, this.meta || {});
      return this.meta;
    }
    if (this._metaLoading) return this._metaLoading;
    this._metaLoading = (async () => {
      try {
        const mr = await this.fetchFn(`${this.basePath}/${BRIDGE_META_FILE}`);
        if (!mr.ok) throw new Error(`Bridge metadata missing (HTTP ${mr.status})`);
        this.meta = await mr.json();
        this.config = normalizeBridgeConfig(this.meta?.config || {}, this.meta || {});
        return this.meta;
      } catch (err) {
        reportDiagnostic("bridge-meta", err);
        this._metaLoading = null;
        throw err;
      }
    })();
    return await this._metaLoading;
  }

  async ensureTower(tower, onProgress = null) {
    const fileDefaults = {
      audio: BRIDGE_AUDIO_ONNX_FILE,
      vision: BRIDGE_VISION_ONNX_FILE,
      text: BRIDGE_TEXT_ONNX_FILE,
    };
    if (!fileDefaults[tower]) throw new Error(`Unknown Bridge tower "${tower}"`);
    if (this.sessions[tower]) return this.sessions[tower];
    if (this._towerLoading[tower]) return this._towerLoading[tower];

    this._towerLoading[tower] = (async () => {
      const ort = this.ort || globalThis.ort;
      if (!ort) throw new Error("ONNX Runtime Web (ort) did not load.");
      this.ort = ort;
      if (ort.env?.wasm) {
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.simd = true;
      }
      if (!this.meta) {
        try {
          await this._ensureMeta();
        } catch (err) {
          reportDiagnostic(`bridge-${tower}-meta-fallback`, err);
        }
      }
      const filename = this.meta?.towers?.[tower]?.onnx_file || fileDefaults[tower];
      const buf = await loadOnnxBuffer({
        basePath: this.basePath,
        family: "bridge",
        variants: ["v1-int8", "default"],
        filename,
        label: `Shobdo Bridge (${tower})`,
        modelStore: this.modelStore,
        fetchFn: this.fetchFn,
        hasCustomFetch: this._hasCustomFetch,
        onProgress,
        basePct: 5,
        spanPct: 90,
      });
      this.sessions[tower] = await ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      onProgress?.(100, `Shobdo Bridge (${tower}) ready locally`);
      return this.sessions[tower];
    })();
    try {
      return await this._towerLoading[tower];
    } catch (err) {
      this._towerLoading[tower] = null;
      throw err;
    }
  }

  async ensureLoaded(onProgress = null) {
    if (this.sessions.audio && this.sessions.vision && this.sessions.text) {
      this.config = normalizeBridgeConfig(this.meta?.config || {}, this.meta || {});
      return this.meta;
    }
    onProgress?.(2, "Loading Shobdo Bridge metadata");
    if (!this.meta) await this._ensureMeta();
    await this.ensureTower("audio", (pct, msg) => onProgress?.(Math.round(pct * 0.33), msg));
    await this.ensureTower("vision", (pct, msg) => onProgress?.(33 + Math.round(pct * 0.33), msg));
    await this.ensureTower("text", (pct, msg) => onProgress?.(66 + Math.round(pct * 0.34), msg));
    return this.meta;
  }

  _validateDim(dim) {
    const d = Math.trunc(dim);
    if (!this.config.mrlDims.includes(d)) {
      throw new Error(`Unsupported Bridge MRL dim ${d}; expected one of ${JSON.stringify(this.config.mrlDims)}`);
    }
    return d;
  }

  async encodeText(textOrTexts, dimOrOpts = 384) {
    await this.ensureTower("text");
    const opts = typeof dimOrOpts === "number" ? { dim: dimOrOpts } : (dimOrOpts || {});
    const dim = this._validateDim(opts.dim ?? 384);
    const ort = this.ort || globalThis.ort;
    const isSingle = typeof textOrTexts === "string";
    const texts = isSingle ? [textOrTexts] : Array.from(textOrTexts || [], (t) => String(t ?? ""));
    if (!texts.length) return [];

    const seqLen = this.config.maxSeqLen;
    const b = texts.length;
    const flatIds = new BigInt64Array(b * seqLen);
    const flatNg = new BigInt64Array(b * seqLen);
    const flatMask = new BigInt64Array(b * seqLen);
    for (let i = 0; i < b; i++) {
      const enc = encodeBridgeText(texts[i], this.config);
      for (let j = 0; j < seqLen; j++) {
        flatIds[i * seqLen + j] = BigInt(enc.inputIds[j]);
        flatNg[i * seqLen + j] = BigInt(enc.ngramIds[j]);
        flatMask[i * seqLen + j] = BigInt(enc.attentionMask[j]);
      }
    }
    const out = await this.sessions.text.run({
      input_ids: new ort.Tensor("int64", flatIds, [b, seqLen]),
      ngram_ids: new ort.Tensor("int64", flatNg, [b, seqLen]),
      attention_mask: new ort.Tensor("int64", flatMask, [b, seqLen]),
    });
    const embT = out.embedding || Object.values(out)[0];
    const stride = embT.dims?.[1] || this.config.embedDim;
    const vecs = [];
    for (let i = 0; i < b; i++) {
      vecs.push(l2Normalize(embT.data.subarray(i * stride, (i + 1) * stride), dim));
    }
    return isSingle ? vecs[0] : vecs;
  }

  async encodeAudio(pcm16k, dimOrOpts = 384, extraOpts = {}) {
    await this.ensureTower("audio");
    const opts = typeof dimOrOpts === "number" ? { ...extraOpts, dim: dimOrOpts } : (dimOrOpts || {});
    const dim = this._validateDim(opts.dim ?? 384);
    const sampleRate = Number(opts.sampleRate ?? this.config.sampleRate);
    const { logMel, frames, nMels } = extractBridgeLogMel40(pcm16k, {
      sampleRate,
      targetSampleRate: this.config.sampleRate,
      nMels: this.config.nMels,
    });
    if (!frames) {
      const fallback = new Float32Array(dim);
      fallback[0] = 1.0;
      return fallback;
    }
    const ort = this.ort || globalThis.ort;
    const out = await this.sessions.audio.run({
      log_mel: new ort.Tensor("float32", logMel, [1, frames, nMels]),
    });
    const embT = out.embedding || Object.values(out)[0];
    return l2Normalize(embT.data, dim);
  }

  async encodeImageGrayscale(lumaFloat2D, dimOrOpts = 384, extraOpts = {}) {
    await this.ensureTower("vision");
    const opts = typeof dimOrOpts === "number" ? { ...extraOpts, dim: dimOrOpts } : (dimOrOpts || {});
    const dim = this._validateDim(opts.dim ?? 384);
    const { data, height, width } = prepareBridgeGrayscaleImage(lumaFloat2D, {
      height: opts.height ?? this.config.visionHeight,
      width: opts.width ?? null,
      normalize255: Boolean(opts.normalize255),
    });
    const ort = this.ort || globalThis.ort;
    const out = await this.sessions.vision.run({
      image: new ort.Tensor("float32", data, [1, 1, height, width]),
    });
    const embT = out.embedding || Object.values(out)[0];
    return l2Normalize(embT.data, dim);
  }

  cosineSimilarity(a, b) {
    return cosineSimilarity(a, b);
  }

  crossModalSearch(queryVec, corpusVecs, { topK = 5 } = {}) {
    const scored = (corpusVecs || []).map((cv, index) => ({
      index,
      score: Math.round(cosineSimilarity(queryVec, cv) * 1e6) / 1e6,
    }));
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, Math.max(1, Math.trunc(topK)));
  }
}
