/**
 * Browser/Worker/Node ONNX Runtime runner for Shobdo Echo v1.0 speaker verification & diarization.
 * Implements 40-bin centered log-mel extraction and spherical K-means clustering matching shobdo_echo.
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { extractLogMel, resampleFir } from "./ear_frontend.js";
import { ModelStore } from "./model_store.js";
import { fetchCachedBuffer, lookupManifestSha256, reportDiagnostic } from "./shared.js";

export const ECHO_ONNX_FILE = "shobdo-echo-v1-int8.onnx";
export const ECHO_META_FILE = "shobdo-echo-meta.json";

export const ECHO_DEFAULT_CONFIG = Object.freeze({
  sampleRate: 16000,
  nMels: 40,
  winLength: 400,
  hopLength: 160,
  nFft: 512,
  channels: 384,
  seBottleneck: 96,
  dModel: 192,
  mrlDims: Object.freeze([64, 128, 192]),
  windowSec: 1.2,
  hopSec: 0.4,
  defaultThreshold: 0.3615,
  diarizationThreshold: 0.46,
});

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

export function extractEchoLogMel40(pcm, { sampleRate = 16000, targetSampleRate = 16000, nMels = 40 } = {}) {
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

export function clusterEmbeddingsCosine(embs, { threshold = 0.46, maxSpeakers = 6 } = {}) {
  if (!embs || !embs.length) return [];
  const vecs = embs.map((v) => l2Normalize(v));
  const n = vecs.length;
  if (n <= 2 || maxSpeakers <= 1) return new Array(n).fill(0);
  const dim = vecs[0].length;

  let core;
  if (n >= 6) {
    const scores = [];
    for (let i = 0; i < n; i++) {
      let minAdj = Infinity;
      if (i > 0) minAdj = Math.min(minAdj, cosineSimilarity(vecs[i], vecs[i - 1]));
      if (i + 1 < n) minAdj = Math.min(minAdj, cosineSimilarity(vecs[i], vecs[i + 1]));
      scores.push([minAdj, i]);
    }
    scores.sort((a, b) => (b[0] !== a[0] ? b[0] - a[0] : b[1] - a[1]));
    const kKeep = Math.max(4, Math.round(n * 0.78));
    core = scores.slice(0, kKeep).map(([, idx]) => vecs[idx]);
  } else {
    core = vecs;
  }

  const meanNorm = (pts) => {
    const acc = new Float32Array(dim);
    for (const p of pts) for (let d = 0; d < dim; d++) acc[d] += p[d];
    return l2Normalize(acc);
  };

  const fitK = (pts, k) => {
    if (k === 1) {
      const c = meanNorm(pts);
      let sc = 0.0;
      for (const p of pts) sc += cosineSimilarity(p, c);
      return { cents: [c], assign: new Array(pts.length).fill(0), score: sc / pts.length, maxCC: -1.0 };
    }
    const mu = meanNorm(pts);
    let seed0 = 0;
    let minSim0 = Infinity;
    for (let i = 0; i < pts.length; i++) {
      const s = cosineSimilarity(pts[i], mu);
      if (s < minSim0) {
        minSim0 = s;
        seed0 = i;
      }
    }
    const seeds = [seed0];
    for (let sIdx = 1; sIdx < k; sIdx++) {
      let bestIdx = 0;
      let bestMaxSim = Infinity;
      for (let i = 0; i < pts.length; i++) {
        let maxSim = -Infinity;
        for (const s of seeds) maxSim = Math.max(maxSim, cosineSimilarity(pts[i], pts[s]));
        if (maxSim < bestMaxSim) {
          bestMaxSim = maxSim;
          bestIdx = i;
        }
      }
      seeds.push(bestIdx);
    }
    let cents = seeds.map((s) => new Float32Array(pts[s]));
    let assign = new Array(pts.length).fill(0);
    for (let it = 0; it < 15; it++) {
      const newA = new Array(pts.length);
      for (let i = 0; i < pts.length; i++) {
        let bestC = 0;
        let bestS = -Infinity;
        for (let ci = 0; ci < k; ci++) {
          const sim = cosineSimilarity(pts[i], cents[ci]);
          if (sim > bestS) {
            bestS = sim;
            bestC = ci;
          }
        }
        newA[i] = bestC;
      }
      if (it > 0 && newA.every((v, idx) => v === assign[idx])) break;
      assign = newA;
      cents = Array.from({ length: k }, (_, ci) => {
        const members = [];
        for (let idx = 0; idx < assign.length; idx++) if (assign[idx] === ci) members.push(pts[idx]);
        return members.length ? meanNorm(members) : cents[ci];
      });
    }
    let sc = 0.0;
    for (let idx = 0; idx < pts.length; idx++) sc += cosineSimilarity(pts[idx], cents[assign[idx]]);
    sc /= pts.length;
    let maxCC = -Infinity;
    for (let i = 0; i < k; i++) {
      for (let j = i + 1; j < k; j++) maxCC = Math.max(maxCC, cosineSimilarity(cents[i], cents[j]));
    }
    return { cents, assign, score: sc, maxCC };
  };

  let best = fitK(core, 1);
  const kLim = Math.min(Math.trunc(maxSpeakers), Math.floor(core.length / 2));
  for (let k = 2; k <= kLim; k++) {
    const res = fitK(core, k);
    const counts = new Array(k).fill(0);
    for (const a of res.assign) counts[a] += 1;
    if (Math.min(...counts) < 2) continue;
    const dispPrev = Math.max(1e-6, 1.0 - best.score);
    const relGain = (res.score - best.score) / dispPrev;
    const minRel = k === 2 ? 0.34 : 0.24;
    if (res.maxCC <= Number(threshold) + 0.04 && relGain >= minRel) {
      best = res;
    } else {
      break;
    }
  }

  const raw = vecs.map((v) => {
    let bestC = 0;
    let bestS = -Infinity;
    for (let ci = 0; ci < best.cents.length; ci++) {
      const sim = cosineSimilarity(v, best.cents[ci]);
      if (sim > bestS) {
        bestS = sim;
        bestC = ci;
      }
    }
    return bestC;
  });

  const ordered = new Map();
  let labels = raw.map((r) => {
    if (!ordered.has(r)) ordered.set(r, ordered.size);
    return ordered.get(r);
  });
  if (n >= 3) {
    const smoothed = labels.slice();
    for (let i = 1; i < n - 1; i++) {
      if (smoothed[i - 1] === smoothed[i + 1] && smoothed[i] !== smoothed[i - 1]) {
        smoothed[i] = smoothed[i - 1];
      }
    }
    labels = smoothed;
  }
  return labels;
}

function normalizeEchoConfig(raw = {}, meta = {}) {
  const mrl = Array.isArray(raw.mrlDims || raw.mrl_dims || meta?.mrl_dims)
    ? (raw.mrlDims || raw.mrl_dims || meta.mrl_dims).map(Number)
    : [...ECHO_DEFAULT_CONFIG.mrlDims];
  return {
    sampleRate: Number(raw.sampleRate ?? raw.sample_rate ?? ECHO_DEFAULT_CONFIG.sampleRate),
    nMels: Number(raw.nMels ?? raw.n_mels ?? ECHO_DEFAULT_CONFIG.nMels),
    dModel: Number(raw.dModel ?? raw.d_model ?? ECHO_DEFAULT_CONFIG.dModel),
    mrlDims: mrl,
    windowSec: Number(raw.windowSec ?? raw.window_sec ?? ECHO_DEFAULT_CONFIG.windowSec),
    hopSec: Number(raw.hopSec ?? raw.hop_sec ?? ECHO_DEFAULT_CONFIG.hopSec),
    defaultThreshold: Number(meta?.recommended_threshold ?? raw.defaultThreshold ?? ECHO_DEFAULT_CONFIG.defaultThreshold),
    diarizationThreshold: Number(meta?.diarization_threshold ?? raw.diarizationThreshold ?? ECHO_DEFAULT_CONFIG.diarizationThreshold),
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

export class EchoONNXEngine {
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
    this.config = normalizeEchoConfig(this.meta?.config || {}, this.meta || {});
  }

  async ensureLoaded(onProgress = null) {
    if (this.session) {
      this.config = normalizeEchoConfig(this.meta?.config || {}, this.meta || {});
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
      onProgress?.(5, "Loading Shobdo Echo metadata");
      if (!this.meta) {
        try {
          const mr = await this.fetchFn(`${this.basePath}/${ECHO_META_FILE}`);
          if (!mr.ok) throw new Error(`Echo metadata missing (HTTP ${mr.status})`);
          this.meta = await mr.json();
        } catch (err) {
          reportDiagnostic("echo-meta", err);
          throw err;
        }
      }
      this.config = normalizeEchoConfig(this.meta?.config || {}, this.meta || {});
      const onnxFile = this.meta?.onnx_file || ECHO_ONNX_FILE;
      const buf = await loadOnnxBuffer({
        basePath: this.basePath,
        family: "echo",
        variants: ["v1-int8", "default"],
        filename: onnxFile,
        label: "Shobdo Echo",
        modelStore: this.modelStore,
        fetchFn: this.fetchFn,
        hasCustomFetch: this._hasCustomFetch,
        onProgress,
        basePct: 10,
        spanPct: 85,
      });
      onProgress?.(96, "Initializing Shobdo Echo WASM session");
      this.session = await ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      onProgress?.(100, "Shobdo Echo ready locally");
      return this.meta;
    })();
    try {
      return await this._loading;
    } catch (err) {
      this._loading = null;
      throw err;
    }
  }

  _validateDim(dim) {
    const d = Math.trunc(dim);
    if (!this.config.mrlDims.includes(d)) {
      throw new Error(`Unsupported Echo MRL dim ${d}; expected one of ${JSON.stringify(this.config.mrlDims)}`);
    }
    return d;
  }

  async embedAudio(pcm, dimOrOpts = 192) {
    await this.ensureLoaded();
    const opts = typeof dimOrOpts === "number" ? { dim: dimOrOpts } : (dimOrOpts || {});
    const dim = this._validateDim(opts.dim ?? 192);
    const sampleRate = Number(opts.sampleRate ?? this.config.sampleRate);
    const { logMel, frames, nMels } = extractEchoLogMel40(pcm, {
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
    const out = await this.session.run({
      log_mel: new ort.Tensor("float32", logMel, [1, frames, nMels]),
    });
    const embT = out.embedding || Object.values(out)[0];
    return l2Normalize(embT.data, dim);
  }

  async verify(pcmA, pcmB, dimOrOpts = 192) {
    await this.ensureLoaded();
    const opts = typeof dimOrOpts === "number" ? { dim: dimOrOpts } : (dimOrOpts || {});
    const dim = this._validateDim(opts.dim ?? 192);
    const sampleRate = Number(opts.sampleRate ?? this.config.sampleRate);
    const threshold = Number(opts.threshold ?? this.config.defaultThreshold);
    const embeddingA = await this.embedAudio(pcmA, { dim, sampleRate });
    const embeddingB = await this.embedAudio(pcmB, { dim, sampleRate });
    const sim = cosineSimilarity(embeddingA, embeddingB);
    const rounded = Math.round(sim * 1e6) / 1e6;
    const same = sim >= threshold;
    return {
      sameSpeaker: same,
      same_speaker: same,
      cosineSimilarity: rounded,
      cosine_similarity: rounded,
      threshold: Math.round(threshold * 1e4) / 1e4,
      dim,
      embeddingA,
      embeddingB,
    };
  }

  async diarize(pcm, dimOrOpts = 192) {
    await this.ensureLoaded();
    const opts = typeof dimOrOpts === "number" ? { dim: dimOrOpts } : (dimOrOpts || {});
    const dim = this._validateDim(opts.dim ?? 192);
    const sampleRate = Number(opts.sampleRate ?? this.config.sampleRate);
    const threshold = Number(opts.clusterThreshold ?? this.config.diarizationThreshold);
    const maxSpeakers = Number(opts.maxSpeakers ?? 6);

    const sr = this.config.sampleRate;
    let wav = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm || [], (v) => (Number.isFinite(Number(v)) ? Number(v) : 0.0));
    if (sampleRate !== sr && wav.length > 0) wav = resampleFir(wav, sampleRate, sr);

    const dur = wav.length / sr;
    if (dur < 0.4) {
      return { durationS: Math.round(dur * 1e3) / 1e3, numSpeakers: 0, speakers: [], segments: [] };
    }
    const winN = Math.max(Math.trunc(this.config.windowSec * sr), 8000);
    const hopN = Math.max(Math.trunc(this.config.hopSec * sr), 4000);
    const windows = [];
    let pos = 0;
    while (pos < wav.length) {
      const end = Math.min(wav.length, pos + winN);
      const seg = wav.subarray(pos, end);
      if (seg.length < 4800 && windows.length) break;
      const emb = await this.embedAudio(seg, { dim, sampleRate: sr });
      windows.push({ startS: pos / sr, endS: end / sr, emb });
      if (end === wav.length) break;
      pos += hopN;
    }
    if (!windows.length) {
      const seg0 = { speaker: "SPK_00", startS: 0.0, endS: Math.round(dur * 1e3) / 1e3, start_s: 0.0, end_s: Math.round(dur * 1e3) / 1e3 };
      return { durationS: Math.round(dur * 1e3) / 1e3, numSpeakers: 1, speakers: ["SPK_00"], segments: [seg0] };
    }
    const labels = clusterEmbeddingsCosine(windows.map((w) => w.emb), { threshold, maxSpeakers });
    const mids = windows.map((w) => 0.5 * (w.startS + w.endS));
    const merged = [];
    for (let i = 0; i < labels.length; i++) {
      const ownSt = i === 0 ? 0.0 : 0.5 * (mids[i - 1] + mids[i]);
      const ownEn = i === windows.length - 1 ? dur : 0.5 * (mids[i] + mids[i + 1]);
      const spk = `SPK_${String(labels[i]).padStart(2, "0")}`;
      const rSt = Math.round(ownSt * 1e3) / 1e3;
      const rEn = Math.round(ownEn * 1e3) / 1e3;
      if (merged.length && merged[merged.length - 1].speaker === spk) {
        merged[merged.length - 1].endS = rEn;
        merged[merged.length - 1].end_s = rEn;
      } else {
        merged.push({ speaker: spk, startS: rSt, endS: rEn, start_s: rSt, end_s: rEn });
      }
    }
    const speakers = Array.from(new Set(merged.map((s) => s.speaker))).sort();
    return {
      durationS: Math.round(dur * 1e3) / 1e3,
      numSpeakers: speakers.length,
      speakers,
      segments: merged,
    };
  }

  async diarizeAudio(pcm, dimOrOpts = 192) {
    return await this.diarize(pcm, dimOrOpts);
  }
}
