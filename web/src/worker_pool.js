/**
 * 2-lane ES Module Web Worker Pool + automatic WebGPU -> WASM-SIMD (COOP/COEP-safe) -> WASM EP cascade.
 * Worker-safe / Node-testable. License: Apache-2.0
 */

const SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);

export function routeModelToLane(modelId, hardwareConcurrency = 4, deviceMemoryGb = 4) {
  if (hardwareConcurrency <= 2 || deviceMemoryGb <= 2) return "laneA";
  const m = String(modelId).toLowerCase();
  if (m.startsWith("voice") || m.startsWith("ear")) return "laneA";
  return "laneB";
}

export async function selectExecutionProvider({
  preferWebGPU = true,
  crossOriginIsolated = Boolean(globalThis.crossOriginIsolated),
  hardwareConcurrency = globalThis.navigator?.hardwareConcurrency || 4,
  gpuStub = undefined,
} = {}) {
  let reason = null;
  if (preferWebGPU) {
    const gpu = gpuStub !== undefined ? gpuStub : globalThis.navigator?.gpu;
    if (gpu) {
      try {
        const adapter = await gpu.requestAdapter();
        if (adapter) {
          const device = await adapter.requestDevice();
          if (device) return { ep: "webgpu", threads: 1, reason: null };
        }
        reason = "WebGPU adapter unavailable; downgraded to WASM-SIMD";
      } catch (err) {
        reason = `WebGPU probe failed (${err?.message || err}); downgraded to WASM-SIMD`;
      }
    } else {
      reason = "WebGPU unsupported in this browser; using WASM-SIMD";
    }
  }
  const hasSimd = typeof WebAssembly !== "undefined" && WebAssembly.validate(SIMD_PROBE);
  const threads = crossOriginIsolated ? Math.min(4, Math.max(1, hardwareConcurrency)) : 1;
  return { ep: hasSimd ? "wasm-simd" : "wasm", threads, reason };
}

export class ShobdoWorkerPool {
  constructor({ workerUrl = "./src/worker_inference.js", onNotice = null } = {}) {
    this.workerUrl = workerUrl;
    this.onNotice = onNotice;
    this.reqSeq = 1;
    this.pending = new Map();
    this.workers = {};
  }

  _ensureLane(lane) {
    if (this.workers[lane]) return this.workers[lane];
    const w = new Worker(this.workerUrl, { type: "module" });
    w.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "BACKEND_NOTICE") {
        this.onNotice?.(msg);
        return;
      }
      const slot = this.pending.get(msg.reqId);
      if (!slot) return;
      if (msg.type === "VOICE_CHUNK" || msg.type === "SENSE_TOKEN" || msg.type === "EAR_PARTIAL" || msg.type === "DOWNLOAD_PROGRESS") {
        slot.onStream?.(msg);
        return;
      }
      this.pending.delete(msg.reqId);
      if (msg.type === "ERROR") slot.reject(new Error(`${msg.code || "ERR_WORKER"}: ${msg.message}`));
      else slot.resolve(msg);
    };
    w.onerror = (err) => this.onNotice?.({ type: "BACKEND_NOTICE", ep: "error", reason: err.message });
    this.workers[lane] = w;
    return w;
  }

  send(lane, type, payload = {}, { transfer = [], onStream = null } = {}) {
    const reqId = this.reqSeq++;
    const worker = this._ensureLane(lane);
    return new Promise((resolve, reject) => {
      this.pending.set(reqId, { resolve, reject, onStream });
      worker.postMessage({ type, reqId, ts: Date.now(), ...payload }, transfer);
    });
  }

  cancel(lane, targetReqId) {
    const w = this.workers[lane];
    if (w) w.postMessage({ type: "CANCEL", reqId: this.reqSeq++, targetReqId, ts: Date.now() });
    this.pending.delete(targetReqId);
  }
}
