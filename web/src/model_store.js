/**
 * Fail-closed OPFS (primary) + Cache API (fallback) verified SHA-256 model store with mirror failover.
 * Worker-safe (no window/document). License: Apache-2.0
 */

import { reportDiagnostic, verifySha256Hex } from "./shared.js";

export const OPFS_DIR = "shobdo-models-v2";
export const CACHE_FALLBACK = "shobdo-models-v4";
const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;

function requireSha256Hex(sha256, name) {
  if (typeof sha256 !== "string" || !SHA256_HEX_RE.test(sha256.trim())) {
    throw new Error(`ERR_HASH_MISSING: shard "${name || "unknown"}" requires a 64-character hex SHA-256 digest`);
  }
  return sha256.trim().toLowerCase();
}

export class ModelStore {
  constructor({ fetchFn = null } = {}) {
    this.fetchFn = fetchFn || ((...args) => globalThis.fetch(...args));
  }

  async _opfsRoot() {
    if (!globalThis.navigator?.storage?.getDirectory) return null;
    try {
      const root = await globalThis.navigator.storage.getDirectory();
      return await root.getDirectoryHandle(OPFS_DIR, { create: true });
    } catch (err) {
      reportDiagnostic("opfs-init", err);
      return null;
    }
  }

  async _readLocal(name, expectedSha256) {
    const digest = requireSha256Hex(expectedSha256, name);
    const dir = await this._opfsRoot();
    if (dir) {
      try {
        const fh = await dir.getFileHandle(name);
        const buf = await (await fh.getFile()).arrayBuffer();
        await verifySha256Hex(buf, digest);
        return buf;
      } catch (err) {
        if (err?.name !== "NotFoundError") {
          reportDiagnostic("opfs-read", err, { name });
          try { await dir.removeEntry(name); } catch (rmErr) { reportDiagnostic("opfs-evict", rmErr, { name }); }
        }
      }
    }
    if (typeof caches !== "undefined") {
      try {
        const hit = await (await caches.open(CACHE_FALLBACK)).match(`./models/${name}`);
        if (hit) {
          const buf = await hit.arrayBuffer();
          await verifySha256Hex(buf, digest);
          return buf;
        }
      } catch (err) {
        reportDiagnostic("cache-read", err, { name });
        try { await (await caches.open(CACHE_FALLBACK)).delete(`./models/${name}`); } catch (dErr) { reportDiagnostic("cache-evict", dErr, { name }); }
      }
    }
    return null;
  }

  async _writeLocal(name, buffer, sha256) {
    const dir = await this._opfsRoot();
    if (dir) {
      try {
        const tmpName = `${name}.part`;
        const fh = await dir.getFileHandle(tmpName, { create: true });
        const wr = await fh.createWritable();
        await wr.write(buffer);
        await wr.close();
        const dst = await dir.getFileHandle(name, { create: true });
        const dw = await dst.createWritable();
        await dw.write(buffer);
        await dw.close();
        try { await dir.removeEntry(tmpName); } catch (e) { reportDiagnostic("opfs-tmp-clean", e, { tmpName }); }
        return "opfs";
      } catch (err) {
        reportDiagnostic("opfs-write", err, { name });
      }
    }
    if (typeof caches !== "undefined") {
      try {
        const headers = { "Content-Type": "application/octet-stream", "X-Shobdo-Bytes": String(buffer.byteLength) };
        if (sha256) headers["X-Shobdo-Sha256"] = sha256.toLowerCase();
        await (await caches.open(CACHE_FALLBACK)).put(`./models/${name}`, new Response(buffer.slice(0), { headers }));
        return "cache";
      } catch (err) {
        reportDiagnostic("cache-write", err, { name });
      }
    }
    return "memory";
  }

  async fetchVerifiedShard(shard, { onProgress = null, signal = null } = {}) {
    if (!shard || typeof shard !== "object") {
      throw new Error("ERR_HASH_MISSING: shard descriptor is required");
    }
    const { name, mirrors = [] } = shard;
    const expectedSha256 = requireSha256Hex(shard.sha256, name);
    const cached = await this._readLocal(name, expectedSha256);
    if (cached) {
      onProgress?.({ name, receivedBytes: cached.byteLength, totalBytes: cached.byteLength, phase: "cached" });
      return cached;
    }
    let lastErr = new Error(`No mirrors configured for shard ${name}`);
    for (const url of mirrors) {
      try {
        const resp = await this.fetchFn(url, signal ? { signal } : undefined);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} from ${url}`);
        const total = Number(resp.headers.get("content-length") || shard.bytes || 0);
        const buf = await resp.arrayBuffer();
        onProgress?.({ name, receivedBytes: buf.byteLength, totalBytes: total || buf.byteLength, phase: "verifying" });
        await verifySha256Hex(buf, expectedSha256);
        await this._writeLocal(name, buf, expectedSha256);
        onProgress?.({ name, receivedBytes: buf.byteLength, totalBytes: buf.byteLength, phase: "ready" });
        return buf;
      } catch (err) {
        lastErr = err;
        reportDiagnostic("mirror-fail", err, { name, url });
        const msg = String(err?.message || "");
        if (msg.includes("ERR_HASH_MISMATCH") || msg.includes("ERR_HASH_MISSING")) throw err;
      }
    }
    throw lastErr;
  }

  async deleteShard(name) {
    const dir = await this._opfsRoot();
    if (dir) {
      try { await dir.removeEntry(name); } catch (err) { reportDiagnostic("opfs-delete", err, { name }); }
    }
    if (typeof caches !== "undefined") {
      try { await (await caches.open(CACHE_FALLBACK)).delete(`./models/${name}`); } catch (err) { reportDiagnostic("cache-delete", err, { name }); }
    }
  }
}
