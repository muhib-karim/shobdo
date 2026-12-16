/**
 * Browser/Worker/Node ONNX Runtime runner for Shobdo Rank v1.0 Cross-Encoder Reranker.
 * Implements bit-exact NFC + UTF-8 byte + FNV-1a 32-bit 3-gram pair encoding parity with shobdo_rank/config.py.
 * Worker-safe, strict-CSP ESM module. License: Apache-2.0
 */

import { ModelStore } from "./model_store.js";
import { fetchCachedBuffer, lookupManifestSha256, reportDiagnostic } from "./shared.js";

export const RANK_ONNX_FILE = "shobdo-rank-v1-int8.onnx";
export const RANK_META_FILE = "shobdo-rank-meta.json";

export const RANK_DEFAULT_CONFIG = Object.freeze({
  maxLen: 256,
  byteVocab: 260,
  ngramBuckets: 8192,
  ngramEmbDim: 48,
  typeVocab: 2,
  dModel: 256,
  nHeads: 4,
  numLayers: 4,
  dFf: 768,
  padId: 0,
  clsId: 1,
  sepId: 2,
  unkId: 3,
});

const UTF8_ENC = new TextEncoder();
const FNV1A_OFFSET_BASIS = 2166136261;
const FNV1A_PRIME = 16777619;

function normalizeRankConfig(raw = {}) {
  return {
    maxLen: Number(raw.maxLen ?? raw.max_len ?? RANK_DEFAULT_CONFIG.maxLen),
    byteVocab: Number(raw.byteVocab ?? raw.byte_vocab ?? RANK_DEFAULT_CONFIG.byteVocab),
    ngramBuckets: Number(raw.ngramBuckets ?? raw.ngram_buckets ?? RANK_DEFAULT_CONFIG.ngramBuckets),
    ngramEmbDim: Number(raw.ngramEmbDim ?? raw.ngram_emb_dim ?? RANK_DEFAULT_CONFIG.ngramEmbDim),
    typeVocab: Number(raw.typeVocab ?? raw.type_vocab ?? RANK_DEFAULT_CONFIG.typeVocab),
    dModel: Number(raw.dModel ?? raw.d_model ?? RANK_DEFAULT_CONFIG.dModel),
    nHeads: Number(raw.nHeads ?? raw.n_heads ?? RANK_DEFAULT_CONFIG.nHeads),
    numLayers: Number(raw.numLayers ?? raw.num_layers ?? RANK_DEFAULT_CONFIG.numLayers),
    dFf: Number(raw.dFf ?? raw.d_ff ?? RANK_DEFAULT_CONFIG.dFf),
    padId: Number(raw.padId ?? raw.pad_id ?? RANK_DEFAULT_CONFIG.padId),
    clsId: Number(raw.clsId ?? raw.cls_id ?? RANK_DEFAULT_CONFIG.clsId),
    sepId: Number(raw.sepId ?? raw.sep_id ?? RANK_DEFAULT_CONFIG.sepId),
    unkId: Number(raw.unkId ?? raw.unk_id ?? RANK_DEFAULT_CONFIG.unkId),
  };
}

export function fnv1a32Bytes(bytes, start = 0, end = bytes.length) {
  let h = FNV1A_OFFSET_BASIS;
  for (let i = start; i < end; i++) {
    h = Math.imul((h ^ bytes[i]) >>> 0, FNV1A_PRIME) >>> 0;
  }
  return h >>> 0;
}

export function sigmoid(x) {
  const xf = Number(x);
  if (!Number.isFinite(xf)) {
    throw new Error(`Non-finite logit passed to sigmoid: ${x}`);
  }
  if (xf >= 0.0) {
    const z = Math.exp(-xf);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(xf);
  return z / (1.0 + z);
}

export function encodeRankPair(query, doc, config = {}, { padToMax = true } = {}) {
  const cfg = normalizeRankConfig(config);
  const qStr = (query === null || query === undefined ? "" : String(query)).normalize("NFC");
  const dStr = (doc === null || doc === undefined ? "" : String(doc)).normalize("NFC");

  const qRaw = UTF8_ENC.encode(qStr);
  const dRaw = UTF8_ENC.encode(dStr);

  const qCap = Math.max(0, Math.trunc(cfg.maxLen / 2) - 2);
  const qBytes = qRaw.subarray(0, qCap);
  const dCap = Math.max(0, (cfg.maxLen - 3) - qBytes.length);
  const dBytes = dRaw.subarray(0, dCap);

  const byteIds = [cfg.clsId];
  const ngramIds = [0];
  const segmentIds = [0];
  const attentionMask = [1];

  for (let i = 0; i < qBytes.length; i++) {
    byteIds.push(4 + qBytes[i]);
    ngramIds.push(fnv1a32Bytes(qBytes, Math.max(0, i - 2), i + 1) % cfg.ngramBuckets);
    segmentIds.push(0);
    attentionMask.push(1);
  }

  byteIds.push(cfg.sepId);
  ngramIds.push(0);
  segmentIds.push(0);
  attentionMask.push(1);

  for (let i = 0; i < dBytes.length; i++) {
    byteIds.push(4 + dBytes[i]);
    ngramIds.push(fnv1a32Bytes(dBytes, Math.max(0, i - 2), i + 1) % cfg.ngramBuckets);
    segmentIds.push(1);
    attentionMask.push(1);
  }

  byteIds.push(cfg.sepId);
  ngramIds.push(0);
  segmentIds.push(1);
  attentionMask.push(1);

  if (padToMax && byteIds.length < cfg.maxLen) {
    const pn = cfg.maxLen - byteIds.length;
    for (let i = 0; i < pn; i++) {
      byteIds.push(cfg.padId);
      ngramIds.push(0);
      segmentIds.push(0);
      attentionMask.push(0);
    }
  }

  return {
    byteIds,
    ngramIds,
    segmentIds,
    attentionMask,
    seqLen: byteIds.length,
  };
}

export function encodeRankBatch(pairs, config = {}, { padToMax = false } = {}) {
  if (!pairs || !pairs.length) {
    return { byteIds: [], ngramIds: [], segmentIds: [], attentionMask: [], seqLen: 0 };
  }
  const cfg = normalizeRankConfig(config);
  const rows = pairs.map((p) => {
    const q = Array.isArray(p) ? p[0] : p?.query ?? "";
    const d = Array.isArray(p) ? p[1] : p?.doc ?? "";
    return encodeRankPair(q, d, cfg, { padToMax: false });
  });
  const maxObs = Math.max(...rows.map((r) => r.byteIds.length));
  const tlen = Math.max(3, Math.min(cfg.maxLen, padToMax ? cfg.maxLen : maxObs));

  const byteIds = [];
  const ngramIds = [];
  const segmentIds = [];
  const attentionMask = [];
  for (const r of rows) {
    const rowB = new Array(tlen).fill(cfg.padId);
    const rowG = new Array(tlen).fill(0);
    const rowS = new Array(tlen).fill(0);
    const rowM = new Array(tlen).fill(0);
    const take = Math.min(tlen, r.byteIds.length);
    for (let i = 0; i < take; i++) {
      rowB[i] = r.byteIds[i];
      rowG[i] = r.ngramIds[i];
      rowS[i] = r.segmentIds[i];
      rowM[i] = r.attentionMask[i];
    }
    byteIds.push(rowB);
    ngramIds.push(rowG);
    segmentIds.push(rowS);
    attentionMask.push(rowM);
  }
  return { byteIds, ngramIds, segmentIds, attentionMask, seqLen: tlen };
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

export class RankONNXEngine {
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
    this.config = normalizeRankConfig(this.meta?.config || {});
  }

  async ensureLoaded(onProgress = null) {
    if (this.session) {
      this.config = normalizeRankConfig(this.meta?.config || {});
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
      onProgress?.(5, "Loading Shobdo Rank metadata");
      if (!this.meta) {
        try {
          const mr = await this.fetchFn(`${this.basePath}/${RANK_META_FILE}`);
          if (!mr.ok) throw new Error(`Rank metadata missing (HTTP ${mr.status})`);
          this.meta = await mr.json();
        } catch (err) {
          reportDiagnostic("rank-meta", err);
          throw err;
        }
      }
      this.config = normalizeRankConfig(this.meta?.config || {});
      const onnxFile = this.meta?.onnx_file || RANK_ONNX_FILE;
      const buf = await loadOnnxBuffer({
        basePath: this.basePath,
        family: "rank",
        variants: ["v1-int8", "default"],
        filename: onnxFile,
        label: "Shobdo Rank",
        modelStore: this.modelStore,
        fetchFn: this.fetchFn,
        hasCustomFetch: this._hasCustomFetch,
        onProgress,
        basePct: 10,
        spanPct: 85,
      });
      onProgress?.(96, "Initializing Shobdo Rank WASM session");
      this.session = await ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      onProgress?.(100, "Shobdo Rank ready locally");
      return this.meta;
    })();
    try {
      return await this._loading;
    } catch (err) {
      this._loading = null;
      throw err;
    }
  }

  async scorePairsWithRepr(pairs, { batchSize = 32 } = {}) {
    await this.ensureLoaded();
    if (!pairs || !pairs.length) return { scores: [], clsReprs: [] };
    const ort = this.ort || globalThis.ort;
    const bs = Math.max(1, Math.trunc(batchSize));
    const dModel = this.config.dModel;
    const scores = [];
    const clsReprs = [];

    for (let st = 0; st < pairs.length; st += bs) {
      const chunk = pairs.slice(st, st + bs);
      const { byteIds, ngramIds, segmentIds, attentionMask, seqLen } = encodeRankBatch(chunk, this.config, { padToMax: false });
      const b = chunk.length;
      const flatB = new BigInt64Array(b * seqLen);
      const flatG = new BigInt64Array(b * seqLen);
      const flatS = new BigInt64Array(b * seqLen);
      const flatM = new BigInt64Array(b * seqLen);
      for (let i = 0; i < b; i++) {
        const off = i * seqLen;
        for (let j = 0; j < seqLen; j++) {
          flatB[off + j] = BigInt(byteIds[i][j]);
          flatG[off + j] = BigInt(ngramIds[i][j]);
          flatS[off + j] = BigInt(segmentIds[i][j]);
          flatM[off + j] = BigInt(attentionMask[i][j]);
        }
      }
      const out = await this.session.run({
        byte_ids: new ort.Tensor("int64", flatB, [b, seqLen]),
        ngram_ids: new ort.Tensor("int64", flatG, [b, seqLen]),
        segment_ids: new ort.Tensor("int64", flatS, [b, seqLen]),
        attention_mask: new ort.Tensor("int64", flatM, [b, seqLen]),
      });

      const scoreT = out.score || Object.values(out)[0];
      const sData = scoreT.data;
      for (let i = 0; i < b; i++) {
        const val = Number(sData[i]);
        if (!Number.isFinite(val)) throw new Error(`Non-finite score produced at index ${i}`);
        scores.push(val);
      }

      const clsT = out.cls_repr || (Object.values(out).length > 1 ? Object.values(out)[1] : null);
      if (clsT) {
        const cData = clsT.data;
        const stride = clsT.dims?.[1] || dModel;
        for (let i = 0; i < b; i++) {
          const row = new Float32Array(stride);
          for (let j = 0; j < stride; j++) {
            const v = Number(cData[i * stride + j]);
            if (!Number.isFinite(v)) throw new Error(`Non-finite cls_repr element at (${i}, ${j})`);
            row[j] = v;
          }
          clsReprs.push(row);
        }
      } else {
        for (let i = 0; i < b; i++) clsReprs.push(new Float32Array(dModel));
      }
    }
    return { scores, clsReprs };
  }

  async scorePairs(pairs, { batchSize = 32 } = {}) {
    const { scores } = await this.scorePairsWithRepr(pairs, { batchSize });
    return scores;
  }

  async rerank(query, docs, topKOrOpts = 10, opts = {}) {
    const docList = Array.isArray(docs) ? docs.map((d) => (d === null || d === undefined ? "" : String(d))) : [];
    if (!docList.length) return [];
    let topK = 10;
    let batchSize = 32;
    if (typeof topKOrOpts === "object" && topKOrOpts !== null) {
      topK = topKOrOpts.topK ?? topKOrOpts.top_k ?? 10;
      batchSize = topKOrOpts.batchSize ?? topKOrOpts.batch_size ?? 32;
    } else {
      if (topKOrOpts !== undefined && topKOrOpts !== null) topK = topKOrOpts;
      if (opts && typeof opts === "object") {
        batchSize = opts.batchSize ?? opts.batch_size ?? 32;
      }
    }
    const k = Math.max(1, Math.min(Math.trunc(topK), docList.length));
    const qStr = query === null || query === undefined ? "" : String(query);
    const pairs = docList.map((d) => [qStr, d]);
    const scores = await this.scorePairs(pairs, { batchSize });
    const ranked = scores.map((score, index) => ({
      index,
      doc: docList[index],
      score,
      prob: sigmoid(score),
    }));
    ranked.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.index - b.index));
    return ranked.slice(0, k);
  }
}
