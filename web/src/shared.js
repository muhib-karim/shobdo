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
  `<div class="viz-surface" style="margin: 1rem 0 1.25rem;">${svgEl("svg", { class: "viz-svg", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": esc(label) }, inner)}</div>`;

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
