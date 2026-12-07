/**
 * Dedicated ES Module Inference Worker hosting Lane A (Voice+Ear) or Lane B (Sense+Read).
 * Runs zero-copy ONNX Runtime Web sessions off the main UI thread with explicit BACKEND_NOTICE.
 * License: Apache-2.0
 */

import { ModelStore } from "./model_store.js";
import { phonemize, splitUtterances } from "./phonology.js";
import { selectExecutionProvider } from "./worker_pool.js";

const store = new ModelStore();
const cancelled = new Set();
let epInfo = { ep: "wasm-simd", threads: 1, reason: null };

export async function handleMessage(msg, post = (payload) => self.postMessage(payload), modelStore = store) {
  const { type, reqId } = msg || {};
  if (type === "CANCEL") {
    cancelled.add(msg.targetReqId);
    return;
  }
  if (type === "INIT") {
    epInfo = await selectExecutionProvider({
      preferWebGPU: Boolean(msg.preferWebGPU),
      crossOriginIsolated: Boolean(msg.crossOriginIsolated),
    });
    if (epInfo.reason) {
      post({ type: "BACKEND_NOTICE", reqId, ts: Date.now(), ...epInfo });
    }
    post({ type: "INIT_OK", reqId, ts: Date.now(), ...epInfo });
    return;
  }
  if (type === "RUN_VOICE_STREAM") {
    const chunks = splitUtterances(msg.text || "", 180, { rules: "v2", normalize: true });
    for (let i = 0; i < chunks.length; i++) {
      if (cancelled.has(reqId)) return;
      const ph = phonemize(chunks[i], "phonological", { rules: "v2", schema: 1, normalize: true });
      post({
        type: "VOICE_CHUNK", reqId, ts: Date.now(),
        chunkIdx: i, isFinal: i === chunks.length - 1, tokens: ph.symbols, ids: ph.ids,
      });
    }
    post({ type: "DONE", reqId, ts: Date.now(), modelId: "voice", metrics: { chunks: chunks.length } });
    return;
  }
  if (type === "LOAD_MODEL") {
    const shard = msg.shard;
    if (!shard || typeof shard !== "object") {
      throw new Error("ERR_INVALID_SHARD: LOAD_MODEL requires a shard descriptor with a SHA-256 digest");
    }
    await modelStore.fetchVerifiedShard(shard, {
      onProgress: (p) => post({ type: "DOWNLOAD_PROGRESS", reqId, ts: Date.now(), modelId: msg.modelId, ...p }),
    });
    post({ type: "MODEL_READY", reqId, ts: Date.now(), modelId: msg.modelId, sha256Verified: true });
    return;
  }
  throw new Error(`ERR_UNSUPPORTED_REQUEST: Unsupported worker inference request type "${String(type || "unknown")}"`);
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("message", (ev) => {
    handleMessage(ev.data || {}).catch((err) => {
      self.postMessage({
        type: "ERROR",
        reqId: ev.data?.reqId ?? 0,
        ts: Date.now(),
        code: String(err?.message || "").split(":")[0] || "ERR_WORKER",
        phase: ev.data?.type || "unknown",
        recoverable: true,
        message: err?.message || String(err),
      });
    });
  });
}
