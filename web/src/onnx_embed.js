/**
 * Browser/Worker/Node ONNX Runtime runner for Shobdo Embed v1.0 multilingual Bangla/EN embeddings.
 * Implements exact RFC 7693 BLAKE2b-64 char n-gram tokenizer parity with shobdo_embed/model.py.
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { ModelStore } from "./model_store.js";
import { fetchCachedBuffer, lookupManifestSha256, reportDiagnostic } from "./shared.js";

export const EMBED_ONNX_FILE = "shobdo-embed-v1-int8.onnx";
export const EMBED_META_FILE = "shobdo-embed-meta.json";

export const EMBED_DEFAULT_CONFIG = Object.freeze({
  vocabSize: 8192,
  dModel: 384,
  maxSeqLen: 256,
  mrlDims: Object.freeze([64, 128, 256, 384]),
  charNgramMin: 2,
  charNgramMax: 4,
  padId: 0,
  bosId: 1,
  eosId: 2,
  unkId: 3,
  reservedTokens: 16,
});

const HASH_BUCKET_OFFSET = 256;
const EXACT_CHAR_OFFSET = 16;
const ZERO_WIDTH_RE = /[\u200b\ufeff\u00ad]/g;
const TOKEN_SPLIT_RE = /[A-Za-z0-9_\u0980-\u09ff]+|[^\s]/gu;
const NUKTA_COMPOSE = [
  ["\u09a1\u09bc", "\u09dc"],
  ["\u09a2\u09bc", "\u09dd"],
  ["\u09af\u09bc", "\u09df"],
  ["\u09c7\u09be", "\u09cb"],
  ["\u09c7\u09d7", "\u09cc"],
];

const EXACT_CHAR_TO_ID = (() => {
  const map = new Map();
  let idx = 0;
  for (let cp = 32; cp < 127; cp++) map.set(String.fromCodePoint(cp), EXACT_CHAR_OFFSET + idx++);
  for (let cp = 0x0980; cp < 0x0a00; cp++) map.set(String.fromCodePoint(cp), EXACT_CHAR_OFFSET + idx++);
  map.set("\u0964", EXACT_CHAR_OFFSET + idx++);
  map.set("\u0965", EXACT_CHAR_OFFSET + idx++);
  return map;
})();

const UTF8_ENC = new TextEncoder();

// RFC 7693 BLAKE2b constants for exact parity with hashlib.blake2b(key, digest_size=8)
const B2B_IV = [
  0x6a09e667f3bcc908n,
  0xbb67ae8584caa73bn,
  0x3c6ef372fe94f82bn,
  0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n,
  0x9b05688c2b3e6c1fn,
  0x1f83d9abfb41bd6bn,
  0x5be0cd19137e2179n,
];

const B2B_SIGMA = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
  [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
  [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
  [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
  [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
  [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
  [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
  [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
  [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
  [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

const MASK64 = 0xffffffffffffffffn;
const rotr64 = (x, n) => ((x >> n) | (x << (64n - n))) & MASK64;

function b2bG(v, a, b, c, d, x, y) {
  v[a] = (v[a] + v[b] + x) & MASK64;
  v[d] = rotr64(v[d] ^ v[a], 32n);
  v[c] = (v[c] + v[d]) & MASK64;
  v[b] = rotr64(v[b] ^ v[c], 24n);
  v[a] = (v[a] + v[b] + y) & MASK64;
  v[d] = rotr64(v[d] ^ v[a], 16n);
  v[c] = (v[c] + v[d]) & MASK64;
  v[b] = rotr64(v[b] ^ v[c], 63n);
}

function b2bCompress(h, block, tLo, isLast) {
  const m = new Array(16);
  const dv = new DataView(block.buffer, block.byteOffset, 128);
  for (let i = 0; i < 16; i++) m[i] = dv.getBigUint64(i * 8, true);
  const v = new Array(16);
  for (let i = 0; i < 8; i++) {
    v[i] = h[i];
    v[i + 8] = B2B_IV[i];
  }
  v[12] ^= tLo & MASK64;
  v[13] ^= 0n;
  if (isLast) v[14] ^= MASK64;
  for (let r = 0; r < 12; r++) {
    const s = B2B_SIGMA[r];
    b2bG(v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
    b2bG(v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
    b2bG(v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
    b2bG(v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
    b2bG(v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
    b2bG(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
    b2bG(v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
    b2bG(v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
  }
  for (let i = 0; i < 8; i++) h[i] = (h[i] ^ v[i] ^ v[i + 8]) & MASK64;
}

export function blake2b64(input) {
  const bytes = typeof input === "string" ? UTF8_ENC.encode(input) : input;
  const h = B2B_IV.slice();
  h[0] ^= 0x01010008n;
  const len = bytes.length;
  const block = new Uint8Array(128);
  let off = 0;
  while (len - off > 128) {
    block.set(bytes.subarray(off, off + 128), 0);
    off += 128;
    b2bCompress(h, block, BigInt(off), false);
  }
  block.fill(0);
  if (off < len) block.set(bytes.subarray(off), 0);
  b2bCompress(h, block, BigInt(len), true);
  return h[0] & MASK64;
}

function isAsciiString(str) {
  for (let i = 0; i < str.length; i++) {
    if (str.charCodeAt(i) > 127) return false;
  }
  return true;
}

function normalizeConfig(raw = {}) {
  const mrl = Array.isArray(raw.mrlDims || raw.mrl_dims) ? (raw.mrlDims || raw.mrl_dims).map(Number) : [...EMBED_DEFAULT_CONFIG.mrlDims];
  return {
    vocabSize: Number(raw.vocabSize ?? raw.vocab_size ?? EMBED_DEFAULT_CONFIG.vocabSize),
    dModel: Number(raw.dModel ?? raw.d_model ?? EMBED_DEFAULT_CONFIG.dModel),
    maxSeqLen: Number(raw.maxSeqLen ?? raw.max_seq_len ?? EMBED_DEFAULT_CONFIG.maxSeqLen),
    mrlDims: mrl,
    charNgramMin: Number(raw.charNgramMin ?? raw.char_ngram_min ?? EMBED_DEFAULT_CONFIG.charNgramMin),
    charNgramMax: Number(raw.charNgramMax ?? raw.char_ngram_max ?? EMBED_DEFAULT_CONFIG.charNgramMax),
    padId: Number(raw.padId ?? raw.pad_id ?? EMBED_DEFAULT_CONFIG.padId),
    bosId: Number(raw.bosId ?? raw.bos_id ?? EMBED_DEFAULT_CONFIG.bosId),
    eosId: Number(raw.eosId ?? raw.eos_id ?? EMBED_DEFAULT_CONFIG.eosId),
    unkId: Number(raw.unkId ?? raw.unk_id ?? EMBED_DEFAULT_CONFIG.unkId),
  };
}

export function normalizeEmbedText(text) {
  const raw = text === null || text === undefined ? "" : String(text);
  if (!raw) return "";
  let norm = raw.normalize("NFKC").replace(ZERO_WIDTH_RE, "");
  if (!isAsciiString(norm)) {
    norm = norm.normalize("NFC");
    if (norm.includes("\u09bc") || norm.includes("\u09c7")) {
      for (const [src, dst] of NUKTA_COMPOSE) {
        if (norm.includes(src)) norm = norm.split(src).join(dst);
      }
    }
  }
  return norm.toLowerCase().trim().split(/\s+/).filter(Boolean).join(" ");
}

function hashTokenId(key, vocabSize) {
  const span = BigInt(Math.max(1, Math.trunc(vocabSize) - HASH_BUCKET_OFFSET));
  return HASH_BUCKET_OFFSET + Number(blake2b64(key) % span);
}

function charToId(ch, vocabSize) {
  const cid = EXACT_CHAR_TO_ID.get(ch);
  return cid !== undefined && cid < HASH_BUCKET_OFFSET ? cid : hashTokenId(`c:${ch}`, vocabSize);
}

function tokenizeWordPieceIds(word, cfg) {
  const v = cfg.vocabSize;
  const chars = Array.from(word);
  const n = chars.length;
  if (n === 1) return [charToId(chars[0], v)];
  const ids = [hashTokenId(`w:${word}`, v)];
  if (n === 2) {
    ids.push(charToId(chars[0], v), charToId(chars[1], v));
    return ids;
  }
  const bd = ["<", ...chars, ">"];
  const nMin = Math.max(2, cfg.charNgramMin);
  const nMax = Math.max(nMin, Math.min(cfg.charNgramMax, bd.length));
  if (n <= 5) {
    for (let sz = nMin; sz <= Math.min(4, nMax); sz++) {
      const step = sz === 3 ? 1 : 2;
      for (let st = 0; st <= bd.length - sz; st += step) {
        ids.push(hashTokenId(`g${sz}:${bd.slice(st, st + sz).join("")}`, v));
        if (ids.length >= 6) return ids;
      }
    }
  } else {
    ids.push(
      hashTokenId(`gp:${bd.slice(0, 4).join("")}`, v),
      hashTokenId(`gs:${bd.slice(-4).join("")}`, v),
    );
    for (let st = 1; st < bd.length - 3; st += 2) {
      ids.push(hashTokenId(`g3:${bd.slice(st, st + 3).join("")}`, v));
      if (ids.length >= 7) break;
    }
  }
  return ids;
}

export function encodeTextIds(text, config = {}, { maxSeqLen = null, padToMax = true } = {}) {
  const cfg = normalizeConfig(config);
  const effMax = maxSeqLen === null || maxSeqLen === undefined ? cfg.maxSeqLen : Math.trunc(maxSeqLen);
  if (effMax < 4) throw new Error(`maxSeqLen must be >= 4, got ${effMax}`);
  const norm = normalizeEmbedText(text);
  const lim = effMax - 2;
  let cids = [];
  if (norm) {
    const tokens = norm.match(TOKEN_SPLIT_RE) || [];
    for (const tok of tokens) {
      for (const id of tokenizeWordPieceIds(tok, cfg)) cids.push(id);
      if (cids.length >= lim) {
        cids = cids.slice(0, lim);
        break;
      }
    }
  }
  const ids = [cfg.bosId, ...cids, cfg.eosId];
  const mask = new Array(ids.length).fill(1);
  if (padToMax && ids.length < effMax) {
    const pn = effMax - ids.length;
    for (let i = 0; i < pn; i++) {
      ids.push(cfg.padId);
      mask.push(0);
    }
  }
  return { ids, mask };
}

export function encodeBatchIds(texts, config = {}, { maxSeqLen = null, padToMax = false } = {}) {
  if (!texts || !texts.length) return { ids: [], mask: [], seqLen: 0 };
  const cfg = normalizeConfig(config);
  const effMax = maxSeqLen === null || maxSeqLen === undefined ? cfg.maxSeqLen : Math.trunc(maxSeqLen);
  const pairs = texts.map((t) => encodeTextIds(t, cfg, { maxSeqLen: effMax, padToMax: false }));
  const maxObs = Math.max(...pairs.map((p) => p.ids.length));
  const tlen = Math.max(2, Math.min(effMax, padToMax ? effMax : maxObs));
  const ids = [];
  const mask = [];
  for (const p of pairs) {
    const rowI = new Array(tlen).fill(cfg.padId);
    const rowM = new Array(tlen).fill(0);
    const take = Math.min(tlen, p.ids.length);
    for (let i = 0; i < take; i++) {
      rowI[i] = p.ids[i];
      rowM[i] = p.mask[i];
    }
    ids.push(rowI);
    mask.push(rowM);
  }
  return { ids, mask, seqLen: tlen };
}

export function truncateAndNormalize(vec, dim = null) {
  if (!vec || !vec.length) throw new Error("Cannot truncate/normalize an empty vector");
  const w = vec.length;
  const ed = dim === null || dim === undefined ? w : Math.trunc(dim);
  if (!(0 < ed && ed <= w)) throw new Error(`Requested dim=${ed} out of range [1, ${w}]`);
  const out = new Float32Array(ed);
  let sq = 0.0;
  for (let i = 0; i < ed; i++) {
    const v = Number(vec[i]);
    if (!Number.isFinite(v)) throw new Error(`Non-finite vector element at index ${i}`);
    out[i] = v;
    sq += v * v;
  }
  if (sq <= 1e-24) return new Float32Array(ed);
  const inv = 1.0 / Math.sqrt(sq);
  for (let i = 0; i < ed; i++) out[i] *= inv;
  return out;
}

export function cosineSimilarity(vecA, vecB) {
  if (!vecA || !vecB || !vecA.length || vecA.length !== vecB.length) {
    throw new Error(`Vector length mismatch: ${vecA?.length || 0} vs ${vecB?.length || 0}`);
  }
  let dot = 0.0;
  let na = 0.0;
  let nb = 0.0;
  for (let i = 0; i < vecA.length; i++) {
    const a = Number(vecA[i]);
    const b = Number(vecB[i]);
    if (!Number.isFinite(a) || !Number.isFinite(b)) throw new Error("Non-finite vector value");
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  const denom = Math.sqrt(na * nb);
  if (denom <= 1e-12) return 0.0;
  return Math.max(-1.0, Math.min(1.0, dot / denom));
}

export function packBinaryEmbedding(vec, dim = null) {
  if (!vec || !vec.length) throw new Error("Cannot pack an empty embedding");
  const w = vec.length;
  const ed = dim === null || dim === undefined ? w : Math.trunc(dim);
  if (!(0 < ed && ed <= w)) throw new Error(`Requested dim=${ed} out of range [1, ${w}]`);
  const buf = new Uint8Array((ed + 7) >> 3);
  for (let i = 0; i < ed; i++) {
    const v = Number(vec[i]);
    if (!Number.isFinite(v)) throw new Error(`Non-finite element at index ${i}`);
    if (v > 0.0) buf[i >> 3] |= 1 << (7 - (i & 7));
  }
  return buf;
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

export function hammingDistance(bitsA, bitsB, nBits = null) {
  if (!bitsA || !bitsB || !bitsA.length || bitsA.length !== bitsB.length) {
    throw new Error(`Binary embedding byte-length mismatch: ${bitsA?.length || 0} vs ${bitsB?.length || 0}`);
  }
  const tot = bitsA.length * 8;
  const effBits = nBits === null || nBits === undefined ? tot : Math.trunc(nBits);
  if (!(0 < effBits && effBits <= tot)) throw new Error(`nBits (${effBits}) out of range [1, ${tot}]`);
  const fullBytes = effBits >> 3;
  const rem = effBits & 7;
  let dist = 0;
  for (let i = 0; i < fullBytes; i++) dist += POPCNT[(bitsA[i] ^ bitsB[i]) & 0xff];
  if (rem > 0) {
    const mask = (0xff << (8 - rem)) & 0xff;
    dist += POPCNT[((bitsA[fullBytes] ^ bitsB[fullBytes]) & mask) & 0xff];
  }
  return dist;
}

export function hammingSimilarity(bitsA, bitsB, nBits = null) {
  if (!bitsA || !bitsB || !bitsA.length || bitsA.length !== bitsB.length) {
    throw new Error(`Binary embedding byte-length mismatch: ${bitsA?.length || 0} vs ${bitsB?.length || 0}`);
  }
  const tot = bitsA.length * 8;
  const effBits = nBits === null || nBits === undefined ? tot : Math.trunc(nBits);
  if (!(0 < effBits && effBits <= tot)) throw new Error(`nBits (${effBits}) out of range`);
  return Math.max(0.0, Math.min(1.0, 1.0 - hammingDistance(bitsA, bitsB, effBits) / effBits));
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

export class EmbedONNXEngine {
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
    this.config = normalizeConfig(this.meta?.config || {});
  }

  async ensureLoaded(onProgress = null) {
    if (this.session) {
      this.config = normalizeConfig(this.meta?.config || {});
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
      onProgress?.(5, "Loading Shobdo Embed metadata");
      if (!this.meta) {
        try {
          const mr = await this.fetchFn(`${this.basePath}/${EMBED_META_FILE}`);
          if (!mr.ok) throw new Error(`Embed metadata missing (HTTP ${mr.status})`);
          this.meta = await mr.json();
        } catch (err) {
          reportDiagnostic("embed-meta", err);
          throw err;
        }
      }
      this.config = normalizeConfig(this.meta?.config || {});
      const onnxFile = this.meta?.onnx_file || EMBED_ONNX_FILE;
      const buf = await loadOnnxBuffer({
        basePath: this.basePath,
        family: "embed",
        variants: ["v1-int8", "default"],
        filename: onnxFile,
        label: "Shobdo Embed",
        modelStore: this.modelStore,
        fetchFn: this.fetchFn,
        hasCustomFetch: this._hasCustomFetch,
        onProgress,
        basePct: 10,
        spanPct: 85,
      });
      onProgress?.(96, "Initializing Shobdo Embed WASM session");
      this.session = await ort.InferenceSession.create(buf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      onProgress?.(100, "Shobdo Embed ready locally");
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
      throw new Error(`Unsupported Matryoshka dim ${d}; expected one of ${JSON.stringify(this.config.mrlDims)}`);
    }
    return d;
  }

  async _encodeBatchFull(texts, batchSize = 32) {
    await this.ensureLoaded();
    if (!texts.length) return [];
    const ort = this.ort || globalThis.ort;
    const bs = Math.max(1, Math.trunc(batchSize));
    const dModel = this.config.dModel;
    const allVecs = [];
    for (let st = 0; st < texts.length; st += bs) {
      const chunk = texts.slice(st, st + bs);
      const { ids, mask, seqLen } = encodeBatchIds(chunk, this.config, { padToMax: false });
      const b = chunk.length;
      const flatIds = new BigInt64Array(b * seqLen);
      const flatMask = new BigInt64Array(b * seqLen);
      for (let i = 0; i < b; i++) {
        for (let j = 0; j < seqLen; j++) {
          flatIds[i * seqLen + j] = BigInt(ids[i][j]);
          flatMask[i * seqLen + j] = BigInt(mask[i][j]);
        }
      }
      const out = await this.session.run({
        input_ids: new ort.Tensor("int64", flatIds, [b, seqLen]),
        attention_mask: new ort.Tensor("int64", flatMask, [b, seqLen]),
      });
      const embT = out.embedding || Object.values(out)[0];
      const data = embT.data;
      const stride = embT.dims?.[1] || dModel;
      for (let i = 0; i < b; i++) {
        allVecs.push(truncateAndNormalize(data.subarray(i * stride, (i + 1) * stride), dModel));
      }
    }
    return allVecs;
  }

  async encodeBatch(texts, { dim = 384, binary = false, batchSize = 32 } = {}) {
    const effDim = this._validateDim(dim);
    const list = (texts || []).map((t) => (t === null || t === undefined ? "" : String(t)));
    if (!list.length) return [];
    const full = await this._encodeBatchFull(list, batchSize);
    const mrl = full.map((v) => truncateAndNormalize(v, effDim));
    return binary ? mrl.map((v) => packBinaryEmbedding(v, effDim)) : mrl;
  }

  async encode(textOrTexts, { dim = 384, binary = false, batchSize = 32 } = {}) {
    if (typeof textOrTexts === "string") {
      const res = await this.encodeBatch([textOrTexts], { dim, binary, batchSize: 1 });
      return res[0];
    }
    return await this.encodeBatch(textOrTexts, { dim, binary, batchSize });
  }

  async encodeMrl(texts, { batchSize = 32 } = {}) {
    const list = (texts || []).map((t) => (t === null || t === undefined ? "" : String(t)));
    const full = await this._encodeBatchFull(list, batchSize);
    const out = {};
    for (const d of this.config.mrlDims) {
      out[d] = full.map((v) => truncateAndNormalize(v, d));
    }
    return out;
  }

  async search(query, corpus, { dim = 384, binary = false, topK = 5 } = {}) {
    const docs = Array.isArray(corpus) ? corpus : [];
    if (!docs.length) return [];
    const qEmb = await this.encode(String(query ?? ""), { dim, binary });
    const dEmbs = await this.encodeBatch(docs, { dim, binary });
    const scored = docs.map((text, index) => ({
      index,
      text,
      score: binary ? hammingSimilarity(qEmb, dEmbs[index], dim) : cosineSimilarity(qEmb, dEmbs[index]),
    }));
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, Math.max(1, Math.trunc(topK)));
  }
}
