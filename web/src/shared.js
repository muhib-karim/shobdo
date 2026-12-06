/**
 * Shared Shobdo browser utilities: Cache API model store, UI/DOM helpers, SVG & table builders.
 * License: Apache-2.0
 */

export const CACHE_NAME = "shobdo-models-v4";
export const FONT_SANS = "Plus Jakarta Sans, sans-serif";
export const FONT_MONO = "ui-monospace, Menlo, monospace";

export const $ = (id) => document.getElementById(id);
export const esc = (s) => String(s ?? "")
  .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;").replaceAll("'", "&#39;");

export const DIAGNOSTICS = [];
export function reportDiagnostic(scope, err, ctx = null) {
  const entry = { ts: Date.now(), scope, message: err?.message || String(err), ctx };
  DIAGNOSTICS.push(entry);
  if (DIAGNOSTICS.length > 64) DIAGNOSTICS.shift();
  if (typeof console !== "undefined" && console.warn) console.warn(`[shobdo:${scope}]`, entry.message, ctx ?? "");
  return entry;
}

const _SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export function pyJsonDumpsSorted(val) {
  if (val === null || typeof val !== "object") return JSON.stringify(val);
  if (Array.isArray(val)) return `[${val.map(pyJsonDumpsSorted).join(", ")}]`;
  const keys = Object.keys(val).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}: ${pyJsonDumpsSorted(val[k])}`).join(", ")}}`;
}

export function sha256HexSync(str) {
  const bytes = new TextEncoder().encode(String(str));
  const bitLen = bytes.length * 8;
  const padLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const buf = new Uint8Array(padLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const dv = new DataView(buf.buffer);
  dv.setUint32(padLen - 8, Math.floor(bitLen / 0x100000000), false);
  dv.setUint32(padLen - 4, bitLen >>> 0, false);
  let h0 = 0x6a09e667, h1 = 0xbb67ae85, h2 = 0x3c6ef372, h3 = 0xa54ff53a;
  let h4 = 0x510e527f, h5 = 0x9b05688c, h6 = 0x1f83d9ab, h7 = 0x5be0cd19;
  const w = new Uint32Array(64);
  const rotr = (x, n) => (x >>> n) | (x << (32 - n));
  for (let off = 0; off < padLen; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + _SHA256_K[i] + w[i]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
  }
  return [h0, h1, h2, h3, h4, h5, h6, h7].map((x) => x.toString(16).padStart(8, "0")).join("");
}

const _MANIFEST_CACHE = new Map();
export async function lookupManifestSha256(basePath, family, variants, filename) {
  if (typeof fetch !== "function") return null;
  let prom = _MANIFEST_CACHE.get(basePath);
  if (!prom) {
    prom = fetch(`${basePath}/manifest.v2.json`)
      .then((r) => (r.ok ? r.json() : null))
      .catch((err) => { reportDiagnostic("manifest-fetch", err, { basePath }); return null; });
    _MANIFEST_CACHE.set(basePath, prom);
  }
  const manifest = await prom;
  const fam = manifest?.families?.[family];
  if (!fam) return null;
  const tryVariants = Array.isArray(variants) ? variants : [variants];
  for (const v of tryVariants) {
    const hit = fam[v]?.files?.find((f) => f.filename === filename);
    if (hit?.sha256) return hit.sha256;
  }
  for (const entry of Object.values(fam)) {
    const hit = entry?.files?.find((f) => f.filename === filename);
    if (hit?.sha256) return hit.sha256;
  }
  return null;
}

export async function verifySha256Hex(arrayBuffer, expectedHex) {
  if (!expectedHex) return;
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) throw new Error("ERR_HASH_UNAVAILABLE: Web Crypto subtle.digest is required for model integrity verification");
  const digest = await subtle.digest("SHA-256", arrayBuffer);
  const actual = Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
  if (actual !== expectedHex.toLowerCase()) {
    throw new Error(`ERR_HASH_MISMATCH: expected=${expectedHex.toLowerCase()} actual=${actual}`);
  }
}

export async function fetchCachedBuffer(url, label, onProgress, basePct = 0, spanPct = 100, expectedSha256 = null) {
  if (typeof caches !== "undefined") {
    try {
      const hit = await (await caches.open(CACHE_NAME)).match(url);
      if (hit) {
        const buf = await hit.arrayBuffer();
        if (expectedSha256) await verifySha256Hex(buf, expectedSha256);
        onProgress?.(Math.min(100, basePct + spanPct), `${label} loaded from browser cache`);
        return buf;
      }
    } catch (err) {
      reportDiagnostic("cache-read", err, { url });
      try { await (await caches.open(CACHE_NAME)).delete(url); } catch (delErr) { reportDiagnostic("cache-evict", delErr, { url }); }
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
  const total = Number(resp.headers.get("content-length") || 0);
  const reader = resp.body?.getReader();
  let bytes;
  if (!reader) {
    bytes = new Uint8Array(await resp.arrayBuffer());
  } else {
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (onProgress && total > 0) {
        const pct = Math.min(basePct + spanPct - 1, Math.round(basePct + (spanPct * received) / total));
        onProgress(pct, `Downloading ${label} (${(received / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB)`);
      }
    }
    bytes = new Uint8Array(received);
    for (let off = 0, i = 0; i < chunks.length; i++) { bytes.set(chunks[i], off); off += chunks[i].byteLength; }
  }
  if (expectedSha256) await verifySha256Hex(bytes.buffer, expectedSha256);
  if (typeof caches !== "undefined") {
    try {
      const headers = { "Content-Type": "application/octet-stream", "X-Shobdo-Bytes": String(bytes.byteLength) };
      if (expectedSha256) headers["X-Shobdo-Sha256"] = expectedSha256.toLowerCase();
      await (await caches.open(CACHE_NAME)).put(url, new Response(bytes.buffer.slice(0), { headers }));
    } catch (err) {
      reportDiagnostic("cache-write", err, { url, bytes: bytes.byteLength });
    }
  }
  if (basePct + spanPct >= 100) onProgress?.(100, `${label} ready locally`);
  return bytes.buffer;
}

export async function inspectModelCache() {
  if (typeof caches === "undefined") return { supported: false, entries: [], totalBytes: 0 };
  try {
    const cache = await caches.open(CACHE_NAME), entries = [];
    let totalBytes = 0;
    for (const req of await cache.keys()) {
      const resp = await cache.match(req);
      if (!resp) continue;
      let bytes = Number(resp.headers.get("X-Shobdo-Bytes") || resp.headers.get("content-length") || 0);
      if (!bytes) bytes = (await resp.blob()).size;
      entries.push({ name: new URL(req.url).pathname.split("/").pop() || req.url, bytes });
      totalBytes += bytes;
    }
    return { supported: true, entries, totalBytes };
  } catch (err) {
    reportDiagnostic("cache-inspect", err);
    return { supported: false, entries: [], totalBytes: 0 };
  }
}

export async function clearModelCache() {
  if (typeof caches === "undefined") return false;
  try { await caches.delete("shobdo-models-v1"); await caches.delete("shobdo-models-v2"); await caches.delete("shobdo-models-v3"); return await caches.delete(CACHE_NAME); }
  catch (err) { reportDiagnostic("cache-clear", err); return false; }
}

export async function copyText(text) {
  if (!text) return false;
  if (navigator.clipboard?.writeText) {
    try { await navigator.clipboard.writeText(text); return true; }
    catch (err) { reportDiagnostic("clipboard", err); }
  }
  const ta = Object.assign(document.createElement("textarea"), { value: text });
  ta.setAttribute("readonly", ""); ta.style.cssText = "position:fixed;opacity:0";
  document.body.appendChild(ta); ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); }
  catch (err) { reportDiagnostic("clipboard-fallback", err); }
  ta.remove();
  return ok;
}

const flashState = new WeakMap();
export function flashText(el, msg, ms = 1500) {
  const st = flashState.get(el) || { orig: el.textContent, timer: null };
  if (st.timer) clearTimeout(st.timer);
  el.textContent = msg;
  st.timer = setTimeout(() => { el.textContent = st.orig; st.timer = null; }, ms);
  flashState.set(el, st);
}

export function bindSegmented(selector, onSelect) {
  const btns = Array.from(document.querySelectorAll(selector));
  const sync = (pred) => btns.forEach((b) => b.setAttribute("aria-pressed", pred(b) ? "true" : "false"));
  btns.forEach((btn) => btn.addEventListener("click", () => { sync((b) => b === btn); onSelect(btn); }));
  return { btns, sync };
}

export function bindSubmitShortcut(inputEl, btnEl) {
  inputEl.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !btnEl.disabled) { e.preventDefault(); btnEl.click(); }
  });
}

export async function withProgress(btn, statusEl, wrapEl, fillEl, initPct, minPct, fn) {
  btn.disabled = true; statusEl.className = "status-line"; wrapEl.hidden = false; fillEl.style.width = `${initPct}%`;
  const onProgress = (pct, msg) => { fillEl.style.width = `${Math.max(minPct, Math.min(100, pct))}%`; statusEl.textContent = msg; };
  try {
    await fn(onProgress);
  } catch (err) {
    statusEl.className = "status-line error"; statusEl.textContent = err.message || String(err);
  } finally {
    btn.disabled = false; setTimeout(() => { wrapEl.hidden = true; }, 500);
  }
}

export function tableHtml(cols, rowsHtml, wrap = true) {
  const head = cols.map((c) => (typeof c === "string" ? `<th>${c}</th>` : `<th class="${c[1]}">${c[0]}</th>`)).join("");
  const tbl = `<table class="data-table"><thead><tr>${head}</tr></thead><tbody>${rowsHtml}</tbody></table>`;
  return wrap ? `<div class="table-wrap">${tbl}</div>` : tbl;
}

export function svgEl(tag, attrs = {}, inner = null) {
  let a = "";
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) a += ` ${k}="${esc(v)}"`;
  return inner === null ? `<${tag}${a}/>` : `<${tag}${a}>${inner}</${tag}>`;
}

export const svgWrap = (W, H, label, inner) =>
  `<div class="viz-surface" style="margin: 1rem 0 1.25rem;">${svgEl("svg", { class: "viz-svg", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label }, inner)}</div>`;

export const svgTxt = (x, y, text, { size = 12, fill = "#0b132b", anchor, weight, mono = false, opacity } = {}) =>
  svgEl("text", { x, y, "text-anchor": anchor, "font-family": mono ? FONT_MONO : FONT_SANS, "font-size": size, "font-weight": weight, fill, opacity }, text);

export const svgTitle = (text, x = 0, y = 20) => svgTxt(x, y, esc(text), { size: 14, weight: 700 });

export function svgGridY(left, rightX, top, ph, steps, yMin, yMax, fmt) {
  let out = "";
  for (let i = 0; i <= steps; i++) {
    const v = yMin + ((yMax - yMin) * i) / steps, gy = top + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;
    out += svgEl("line", { x1: left, y1: gy.toFixed(1), x2: rightX, y2: gy.toFixed(1), stroke: "#dce2ea", "stroke-width": 1 });
    out += svgTxt(left - 10, (gy + 4).toFixed(1), fmt(v), { anchor: "end", fill: "#475569" });
  }
  return out;
}

export function svgGridX(left, chartW, top, bottomY, labelY, steps, xMax, fmt) {
  let out = "";
  for (let i = 0; i <= steps; i++) {
    const v = (xMax * i) / steps, gx = (left + (v / xMax) * chartW).toFixed(1);
    out += svgEl("line", { x1: gx, y1: top, x2: gx, y2: bottomY, stroke: "#dce2ea", "stroke-width": 1 });
    out += svgTxt(gx, labelY, fmt(v), { anchor: "middle", fill: "#475569" });
  }
  return out;
}

export function svgLegend(items, y) {
  return items.map(({ x, label, fill, opacity, kind = "rect", dash }) => {
    const mark = kind === "line" ? svgEl("line", { x1: x, y1: y - 4, x2: x + 22, y2: y - 4, stroke: fill, "stroke-width": 2, "stroke-dasharray": dash })
      : kind === "circle" ? svgEl("circle", { cx: x + 5, cy: y - 4, r: 4.5, fill })
      : svgEl("rect", { x, y: y - 10, width: 11, height: 11, rx: 2, fill, opacity });
    return mark + svgTxt(x + (kind === "line" ? 28 : 16), y, esc(label));
  }).join("");
}
