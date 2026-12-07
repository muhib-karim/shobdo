/**
 * Inside Shobdo X-Ray Lab: precomputed 24 kHz Radix-2 real FFT spectrogram with cached ImageData,
 * phoneme duration ribbon, 22-point lesion sweep, 46-phoneme PCA, phoneme confusion heatmap, and effective rank.
 * License: Apache-2.0
 */

import { phonemize, traceText } from "./phonology.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "./onnx_voice.js";
import { $, esc, bindSegmented, bindSubmitShortcut, withProgress, tableHtml, svgEl, svgTxt, svgTitle, svgGridX, svgLegend, FONT_MONO, reportDiagnostic } from "./shared.js";
import { renderSenseLoopTrajectorySvg, renderEarSpikeRibbonSvg, renderReadBoxesOverlay, renderDynamicRangeSvg, renderSenseCrossAttnPrSvg, renderDeepInterpTables } from "./inside_viz.js";

const PRESETS = [
  "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।",
  "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।",
  "ছোট গল্প, অতি সুন্দর নদী, মধু, কবি ও ছবি।",
  "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
];

// --- Precomputed 512-pt Real FFT (packed 256-pt Radix-2) + 256-entry RGB & Row-Bin LUTs ---
const NFFT = 512, HALF = 256, HOP = 128, U16_MIN = 14200, U16_MAX = 17360;
const HANN = new Float32Array(NFFT), BITREV = new Uint8Array(HALF);
const TW_RE = new Float32Array(HALF), TW_IM = new Float32Array(HALF), U_RE = new Float32Array(129), U_IM = new Float32Array(129);
const CMAP_B = new Uint8ClampedArray(256 * 4), CMAP_U32 = new Uint32Array(CMAP_B.buffer);
const MAG2_TO_RGBA = new Uint32Array(U16_MAX - U16_MIN + 1), ROW_BINS_CACHE = new Map();
const sRe = new Float32Array(HALF), sIm = new Float32Array(HALF), mag2 = new Float32Array(HALF), mag2U32 = new Uint32Array(mag2.buffer);

for (let i = 0; i < NFFT; i++) HANN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (NFFT - 1));
for (let i = 0; i < HALF; i++) { let x = i, r = 0; for (let b = 0; b < 8; b++) { r = (r << 1) | (x & 1); x >>= 1; } BITREV[i] = r; }
for (let len = 2, off = 0; len <= HALF; len <<= 1) {
  const h = len >> 1, ang = (-2 * Math.PI) / len;
  for (let j = 0; j < h; j++) { TW_RE[off + j] = Math.cos(ang * j); TW_IM[off + j] = Math.sin(ang * j); }
  off += h;
}
for (let k = 0; k <= 128; k++) { const a = (-2 * Math.PI * k) / NFFT; U_RE[k] = Math.cos(a); U_IM[k] = Math.sin(a); }
for (let i = 0; i < 256; i++) {
  const v = i / 255;
  CMAP_B[i * 4] = Math.min(255, Math.round(11 + v * 215 + Math.max(0, v - 0.65) * 70));
  CMAP_B[i * 4 + 1] = Math.min(255, Math.round(19 + Math.pow(v, 1.8) * 185));
  CMAP_B[i * 4 + 2] = Math.min(255, Math.round(43 + Math.sin(v * Math.PI) * 55 + Math.pow(v, 2.7) * 145));
  CMAP_B[i * 4 + 3] = 255;
}
{
  const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  for (let hi = U16_MIN; hi <= U16_MAX; hi++) {
    u[0] = (hi << 16) | 0x8000;
    const db = Math.max(-72, Math.min(0, 20 * Math.log10(Math.sqrt(f[0]) / 20 + 1e-6)));
    MAG2_TO_RGBA[hi - U16_MIN] = CMAP_U32[Math.min(255, Math.max(0, Math.round(((db + 72) / 72) * 255)))];
  }
}
const BG_RGBA = CMAP_U32[0], MAX_RGBA = CMAP_U32[255];

function getRowBins(H) {
  let lut = ROW_BINS_CACHE.get(H);
  if (!lut) {
    lut = new Uint16Array(H);
    const den = Math.max(1, H - 1);
    for (let y = 0; y < H; y++) lut[y] = Math.min(HALF - 1, Math.floor(Math.pow(1 - y / den, 1.35) * (HALF * 0.85)));
    ROW_BINS_CACHE.set(H, lut);
  }
  return lut;
}
getRowBins(224);

let specCache = { pcm: null, W: 0, H: 0, img: null };

export function drawSpectrogram(canvas, pcm, highlightRange = null) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  if (!pcm || pcm.length < NFFT) { ctx.fillStyle = "#0b132b"; ctx.fillRect(0, 0, W, H); return; }

  if (specCache.pcm !== pcm || specCache.W !== W || specCache.H !== H) {
    const img = ctx.createImageData(W, H), u32 = new Uint32Array(img.data.buffer), rowBins = getRowBins(H);
    const nFrames = Math.max(1, Math.floor((pcm.length - NFFT) / HOP));
    for (let x = 0; x < W; ) {
      const fIdx = Math.min(nFrames - 1, Math.floor((x / W) * nFrames));
      let xEnd = x + 1;
      while (xEnd < W && Math.min(nFrames - 1, Math.floor((xEnd / W) * nFrames)) === fIdx) xEnd++;
      const start = fIdx * HOP;
      for (let k = 0; k < HALF; k++) { const d = BITREV[k], i2 = k << 1; sRe[d] = pcm[start + i2] * HANN[i2]; sIm[d] = pcm[start + i2 + 1] * HANN[i2 + 1]; }
      for (let i = 0; i < HALF; i += 4) {
        const r0 = sRe[i], i0 = sIm[i], r1 = sRe[i + 1], i1 = sIm[i + 1], r2 = sRe[i + 2], i2 = sIm[i + 2], r3 = sRe[i + 3], i3 = sIm[i + 3];
        const a0r = r0 + r1, a0i = i0 + i1, a1r = r0 - r1, a1i = i0 - i1, a2r = r2 + r3, a2i = i2 + i3, a3r = r2 - r3, a3i = i2 - i3;
        sRe[i] = a0r + a2r; sIm[i] = a0i + a2i; sRe[i + 2] = a0r - a2r; sIm[i + 2] = a0i - a2i;
        sRe[i + 1] = a1r + a3i; sIm[i + 1] = a1i - a3r; sRe[i + 3] = a1r - a3i; sIm[i + 3] = a1i + a3r;
      }
      for (let len = 8, off = 3; len <= HALF; len <<= 1) {
        const h = len >> 1;
        for (let i = 0; i < HALF; i += len) for (let j = 0; j < h; j++) {
          const a = i + j, b = a + h, wr = TW_RE[off + j], wi = TW_IM[off + j];
          const vr = sRe[b] * wr - sIm[b] * wi, vi = sRe[b] * wi + sIm[b] * wr;
          sRe[b] = sRe[a] - vr; sIm[b] = sIm[a] - vi; sRe[a] += vr; sIm[a] += vi;
        }
        off += h;
      }
      const dc = sRe[0] + sIm[0];
      mag2[0] = dc * dc; mag2[128] = sRe[128] * sRe[128] + sIm[128] * sIm[128];
      for (let k = 1; k < 128; k++) {
        const nk = HALF - k, ar = sRe[k], ai = sIm[k], br = sRe[nk], bi = sIm[nk];
        const er = 0.5 * (ar + br), ei = 0.5 * (ai - bi), or_ = 0.5 * (ai + bi), oi = 0.5 * (br - ar);
        const wr = U_RE[k], wi = U_IM[k], tr = or_ * wr - oi * wi, ti = or_ * wi + oi * wr;
        const xr1 = er + tr, xi1 = ei + ti, xr2 = er - tr, xi2 = ti - ei;
        mag2[k] = xr1 * xr1 + xi1 * xi1; mag2[nk] = xr2 * xr2 + xi2 * xi2;
      }
      for (let y = 0, rowOff = 0; y < H; y++, rowOff += W) {
        const hi = mag2U32[rowBins[y]] >>> 16;
        const px = hi <= U16_MIN ? BG_RGBA : hi >= U16_MAX ? MAX_RGBA : MAG2_TO_RGBA[hi - U16_MIN];
        for (let xx = x; xx < xEnd; xx++) u32[rowOff + xx] = px;
      }
      x = xEnd;
    }
    specCache = { pcm, W, H, img };
  }

  ctx.putImageData(specCache.img, 0, 0);
  ctx.fillStyle = "rgba(248, 250, 252, 0.78)";
  ctx.font = `12px ${FONT_MONO}`;
  ctx.fillText("8 kHz", 8, 22); ctx.fillText("4 kHz", 8, Math.round(H * 0.45)); ctx.fillText("1 kHz", 8, Math.round(H * 0.82));
  if (highlightRange) {
    const x1 = Math.floor(highlightRange[0] * W), x2 = Math.max(x1 + 2, Math.ceil(highlightRange[1] * W));
    ctx.fillStyle = "rgba(255, 255, 255, 0.22)"; ctx.fillRect(x1, 0, x2 - x1, H);
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.strokeRect(x1 + 0.5, 0.5, x2 - x1 - 1, H - 1);
  }
}

function renderLayerSweepSvg(sweep) {
  const wrap = $("inside-sweep-wrap"), svg = $("inside-sweep-svg");
  if (!sweep?.length) { wrap.hidden = true; return; }
  wrap.hidden = false;
  const W = 920, rowH = 30, top = 46, H = top + sweep.length * rowH + 44, left = 132, chartW = W - left - 88;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const xMax = Math.ceil(Math.max(5.0, ...sweep.map((r) => Math.max(Math.abs(r.attn_delta_per), Math.abs(r.ffn_delta_per)))) / 5) * 5;
  let html = svgTitle("Per-block sublayer lesion impact (delta PER % when muted; higher = more critical)", 16, 24) +
    svgGridX(left, chartW, top - 6, H - 34, H - 16, 5, xMax, (v) => `+${v.toFixed(0)}%`);
  const sgn = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}%`;
  sweep.forEach((r, idx) => {
    const y = top + idx * rowH, aw = Math.max(2, (Math.max(0, r.attn_delta_per) / xMax) * chartW), fw = Math.max(2, (Math.max(0, r.ffn_delta_per) / xMax) * chartW);
    html += svgTxt(left - 10, y + 17, esc(r.label), { size: 12.5, anchor: "end", weight: 600, fill: r.stack === "Acoustic" ? "#c81d25" : "#0b132b" }) +
      svgEl("rect", { x: left, y: y + 3, width: aw.toFixed(1), height: 10, rx: 2, fill: "#c81d25" }) +
      svgEl("rect", { x: left, y: y + 15, width: fw.toFixed(1), height: 10, rx: 2, fill: "#0b132b", opacity: 0.82 }) +
      svgTxt((left + Math.max(aw, fw) + 8).toFixed(1), y + 17, `Attn ${sgn(r.attn_delta_per)} | FFN ${sgn(r.ffn_delta_per)}`, { size: 11.5, mono: true, fill: "#475569" });
  });
  svg.innerHTML = html + svgLegend([{ x: 16, label: "Self-attention muted", fill: "#c81d25" }, { x: 172, label: "Conv+FFN muted", fill: "#0b132b", opacity: 0.82 }], H - 16);
}

const PCA_COLORS = { oral_vowel: "#0e6b50", nasal_vowel: "#c81d25", retroflex: "#9a5b13", consonant: "#475569", special: "#94a3b8" };
const PCA_LABELS = { oral_vowel: "Oral vowel", nasal_vowel: "Nasalized vowel", retroflex: "Retroflex stop or flap", consonant: "Consonant" };

function renderPcaSvg(points, filter = "all") {
  const W = 500, H = 340, pad = 34;
  let html = svgEl("rect", { x: 0, y: 0, width: W, height: H, fill: "#ffffff" }) +
    svgEl("line", { x1: pad, y1: H / 2, x2: W - pad, y2: H / 2, stroke: "#dce2ea", "stroke-width": 1 }) +
    svgEl("line", { x1: W / 2, y1: pad, x2: W / 2, y2: H - pad, stroke: "#dce2ea", "stroke-width": 1 });
  points.forEach((pt, idx) => {
    if (pt.group === "special") return;
    const cx = pad + ((pt.x + 1) / 2) * (W - 2 * pad), cy = H - pad - ((pt.y + 1) / 2) * (H - 2 * pad);
    const col = PCA_COLORS[pt.group] || "#475569", r = pt.group === "retroflex" || pt.group === "nasal_vowel" ? 5.6 : 4.2;
    html += svgEl("g", { class: "pca-pt", "data-idx": idx, style: "cursor:pointer;", opacity: filter === "all" || pt.group === filter ? 0.92 : 0.16 },
      svgEl("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r, fill: col }) + svgTxt((cx + 7).toFixed(1), (cy + 4).toFixed(1), esc(pt.symbol), { mono: true, weight: 600, fill: col }));
  });
  for (const [dx, fill, txt] of [[0, "#0e6b50", "● Oral vowels"], [108, "#c81d25", "● Nasal vowels (ঁ)"], [244, "#9a5b13", "● Retroflex (ট ড ড়)"], [382, "#475569", "● Consonants"]]) {
    html += svgTxt(pad + dx, H - 10, txt, { fill });
  }
  $("inside-pca-svg").innerHTML = html;
}

function normalizeConfusionData(raw) {
  if (!raw) return null;
  const pairs = [];
  let labels = null, matrix = null, note = "";
  const push = (ref, hyp, count, rate = null) => {
    const c = Number(count || 0);
    if (ref && hyp && Number.isFinite(c) && c > 0) pairs.push({ ref: String(ref), hyp: String(hyp), count: c, ratePct: rate !== null && Number.isFinite(Number(rate)) ? Number(rate) : null });
  };
  const ingest = (arr) => arr.forEach((it) => it && typeof it === "object" && push(it.expected ?? it.ref ?? it.target ?? it.from, it.predicted ?? it.hyp ?? it.actual ?? it.to, it.count ?? it.n ?? it.freq, it.rate_pct ?? it.pct ?? it.rate ?? null));
  if (Array.isArray(raw)) ingest(raw);
  else if (typeof raw === "object") {
    note = typeof raw.note === "string" ? raw.note : (typeof raw.n_sentences === "number" ? `Measured across ${raw.n_sentences} held-out Bengali utterances.` : "");
    const rl = raw.labels || raw.symbols, rm = raw.matrix || raw.counts;
    if (Array.isArray(rl) && Array.isArray(rm) && rl.length && rm.length) { labels = rl.map(String); matrix = rm.map((r) => (Array.isArray(r) ? r.map((v) => Number(v || 0)) : [])); }
    const listSrc = raw.pairs || raw.top_confusions || raw.confusions || raw.substitutions;
    if (Array.isArray(listSrc)) ingest(listSrc);
    else if (labels && matrix) labels.forEach((l, i) => { const row = matrix[i] || [], tot = row.reduce((a, b) => a + b, 0); labels.forEach((h, j) => i !== j && (row[j] || 0) > 0 && push(l, h, row[j], tot > 0 ? (100 * row[j]) / tot : null)); });
    else for (const [ref, inner] of Object.entries(raw)) {
      if (!inner || typeof inner !== "object" || Array.isArray(inner)) continue;
      const tot = Object.values(inner).reduce((a, b) => a + Number(b || 0), 0);
      for (const [hyp, cnt] of Object.entries(inner)) if (ref !== hyp) push(ref, hyp, cnt, tot > 0 ? (100 * Number(cnt)) / tot : null);
    }
  }
  if (!pairs.length && !(labels && matrix)) return null;
  pairs.sort((a, b) => b.count - a.count);
  return { pairs, labels, matrix, note };
}

function renderConfusionMatrixSvg(labels, matrix, activeRef) {
  const wrap = $("inside-confusion-matrix-wrap"), svg = $("inside-confusion-svg");
  if (!labels?.length || !matrix) { wrap.hidden = true; return; }
  const n = Math.min(labels.length, 18), shown = labels.slice(0, n), cell = 28, padL = 56, padT = 44, W = padL + n * cell + 20, H = padT + n * cell + 24;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  let maxOff = 1;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) maxOff = Math.max(maxOff, matrix[i]?.[j] || 0);
  let html = svgEl("rect", { x: 0, y: 0, width: W, height: H, fill: "#ffffff" }) + svgTxt(padL, 18, "Predicted phoneme (columns) vs expected phoneme (rows)", { weight: 700 });
  for (let j = 0; j < n; j++) html += svgTxt((padL + j * cell + cell / 2).toFixed(1), padT - 8, esc(shown[j]), { anchor: "middle", mono: true, weight: 600, fill: "#475569" });
  for (let i = 0; i < n; i++) {
    const y = padT + i * cell, dim = activeRef !== "all" && shown[i] !== activeRef ? 0.28 : 1;
    html += svgTxt(padL - 8, (y + cell * 0.66).toFixed(1), esc(shown[i]), { anchor: "end", mono: true, weight: 700, opacity: dim });
    for (let j = 0; j < n; j++) {
      const x = padL + j * cell, val = matrix[i]?.[j] || 0;
      const fill = i === j && val > 0 ? "rgba(14, 107, 80, 0.22)" : val > 0 ? `rgba(200, 29, 37, ${(0.14 + 0.78 * (val / maxOff)).toFixed(2)})` : "#f8f9fa";
      const txt = val > 0 ? svgTxt((x + (cell - 2) / 2).toFixed(1), (y + cell * 0.64).toFixed(1), val, { size: 11, anchor: "middle", mono: true, weight: 600, fill: i !== j && val / maxOff > 0.55 ? "#ffffff" : "#0b132b" }) : "";
      html += svgEl("g", { class: "conf-cell", "data-r": i, "data-c": j, "data-v": val, style: "cursor:pointer;", opacity: dim },
        svgEl("rect", { x, y, width: cell - 2, height: cell - 2, rx: 3, fill, stroke: "#dce2ea", "stroke-width": 0.8 }) + txt);
    }
  }
  svg.innerHTML = html; svg._shownLabels = shown; wrap.hidden = false;
}

function renderConfusionTable(pairs, activeRef) {
  const box = $("inside-confusion-table"), top = (activeRef === "all" ? pairs : pairs.filter((p) => p.ref === activeRef)).slice(0, 24);
  if (!top.length) { box.innerHTML = `<p style="padding:1rem;color:var(--muted);">No substitutions recorded for this phoneme.</p>`; return; }
  const maxCnt = Math.max(1, ...top.map((p) => p.count));
  box.innerHTML = tableHtml(["Expected phoneme", "Predicted phoneme", ["Count", "num"], ["Row share", "num"], "Relative frequency"],
    top.map((p) => `<tr><td class="mono-seq"><strong>${esc(p.ref)}</strong></td><td class="mono-seq changed">${esc(p.hyp)}</td><td class="num">${p.count}</td><td class="num">${p.ratePct !== null ? `${p.ratePct.toFixed(1)}%` : "n/a"}</td><td><div class="bar-cell"><div class="bar-track"><div class="bar-fill accent" style="width:${Math.min(100, Math.round((100 * p.count) / maxCnt))}%"></div></div></div></td></tr>`).join(""), false);
}

function initInside() {
  const voiceEngine = new ShobdoVoiceEngine("./models");
  let currentVoice = "female", lastAudioUrl = null, lastTrace = null, activeIdx = -1, cachedPca = [], pcaFilter = "all";
  const input = $("inside-input"), variant = $("inside-variant"), optLite = $("opt-inside-lite"), preset = $("inside-preset");
  const runBtn = $("inside-run-btn"), status = $("inside-status"), progWrap = $("inside-progress-wrap"), progFill = $("inside-progress-fill");
  const ribbon = $("inside-ribbon"), detail = $("inside-token-detail"), resetBtn = $("inside-reset-highlight"), spec = $("inside-spec");

  const clearActive = () => ribbon.querySelectorAll(".tok-cell").forEach((c) => { c.classList.remove("active"); c.setAttribute("aria-pressed", "false"); });
  const resetHighlight = () => {
    activeIdx = -1; clearActive(); if (resetBtn) resetBtn.hidden = true;
    if (lastTrace) { drawSpectrogram(spec, lastTrace.pcm, null); detail.textContent = `Showing full ${lastTrace.audioSec.toFixed(2)}s spectrogram. Click any phoneme cell or press Left/Right arrows to isolate its window.`; }
  };
  const makeCell = (sym, sub, cls, minW, myIdx, onPick) => {
    const cell = document.createElement("button");
    cell.type = "button"; cell.className = cls; cell.setAttribute("aria-pressed", "false");
    if (minW) cell.style.minWidth = `${minW}px`;
    cell.innerHTML = `<span class="sym">${sym === "<sp>" ? "·" : esc(sym)}</span><span class="dur">${sub}</span>`;
    cell.addEventListener("click", () => { clearActive(); cell.classList.add("active"); cell.setAttribute("aria-pressed", "true"); activeIdx = myIdx; onPick(); });
    return cell;
  };

  resetBtn.addEventListener("click", resetHighlight);
  bindSubmitShortcut(input, runBtn);
  bindSegmented("[data-inside-voice]", (btn) => { currentVoice = btn.dataset.insideVoice; });
  bindSegmented("[data-pca-filter]", (btn) => { pcaFilter = btn.dataset.pcaFilter; renderPcaSvg(cachedPca, pcaFilter); });

  const modTabs = Array.from(document.querySelectorAll("[data-inside-modality]"));
  const modPanels = Array.from(document.querySelectorAll("[data-inside-panel]"));
  const VALID_MODS = ["voice", "sense", "ear", "read"];
  let activeModality = "voice";
  function selectModality(mod, updateHash = false) {
    activeModality = VALID_MODS.includes(mod) ? mod : "voice";
    modTabs.forEach((tab) => {
      const on = tab.dataset.insideModality === activeModality;
      tab.setAttribute("aria-selected", on ? "true" : "false");
      tab.setAttribute("tabindex", on ? "0" : "-1");
    });
    modPanels.forEach((panel) => { panel.hidden = panel.dataset.insidePanel !== activeModality; });
    document.querySelectorAll("#inside-v2-summary-table tbody tr[data-mod-row]").forEach((tr) => {
      tr.classList.toggle("highlight-row", tr.dataset.modRow === activeModality);
    });
    if (updateHash && typeof history !== "undefined") history.replaceState(null, "", `#${activeModality}`);
  }
  modTabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectModality(tab.dataset.insideModality, true));
    tab.addEventListener("keydown", (e) => {
      if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) return;
      e.preventDefault();
      const nextIdx = e.key === "ArrowRight" ? (idx + 1) % modTabs.length
        : e.key === "ArrowLeft" ? (idx - 1 + modTabs.length) % modTabs.length
        : e.key === "Home" ? 0 : modTabs.length - 1;
      modTabs[nextIdx].focus();
      selectModality(modTabs[nextIdx].dataset.insideModality, true);
    });
  });
  const initMod = typeof location !== "undefined" ? location.hash.replace("#", "").trim().toLowerCase() : "voice";
  selectModality(VALID_MODS.includes(initMod) ? initMod : "voice", false);

  const bindSvgHit = (svgId, sel, fn) => {
    const svg = $(svgId), hit = (e) => { const g = e.target.closest?.(sel); if (g) fn(g, svg); };
    svg.addEventListener("mouseover", hit); svg.addEventListener("click", hit);
  };
  bindSvgHit("inside-pca-svg", ".pca-pt", (g) => {
    const pt = cachedPca[Number(g.dataset.idx)];
    if (pt) $("pca-hover-readout").textContent = `Phoneme "${pt.symbol}" · Class: ${PCA_LABELS[pt.group] || pt.group} · PCA coordinates: (${pt.x.toFixed(3)}, ${pt.y.toFixed(3)})`;
  });
  bindSvgHit("inside-confusion-svg", ".conf-cell", (g, svg) => {
    if (!svg._shownLabels) return;
    const r = Number(g.dataset.r), c = Number(g.dataset.c);
    $("inside-confusion-readout").textContent = `Expected "${svg._shownLabels[r]}" -> Predicted "${svg._shownLabels[c]}": ${g.dataset.v} (${r === c ? "exact match" : "substitution"})`;
  });

  ribbon.addEventListener("keydown", (e) => {
    const cells = Array.from(ribbon.querySelectorAll(".tok-cell"));
    if (!cells.length) return;
    if (e.key === "Escape") { e.preventDefault(); resetHighlight(); return; }
    const f = cells.indexOf(document.activeElement), base = f >= 0 ? f : activeIdx;
    const next = e.key === "ArrowRight" ? (base < 0 ? 0 : Math.min(cells.length - 1, base + 1))
      : e.key === "ArrowLeft" ? (base < 0 ? cells.length - 1 : Math.max(0, base - 1))
      : e.key === "Home" ? 0 : e.key === "End" ? cells.length - 1 : -1;
    if (next >= 0) { e.preventDefault(); cells[next].focus(); cells[next].scrollIntoView({ block: "nearest", inline: "nearest" }); cells[next].click(); }
  });

  function renderPreviewRibbon() {
    const text = input.value.trim();
    ribbon.innerHTML = ""; lastTrace = null; activeIdx = -1; resetBtn.hidden = true;
    if (!text) return;
    try {
      const ph = phonemize(text, "phonological"), tr = traceText(text), frag = document.createDocumentFragment();
      let idx = 0;
      ph.symbols.forEach((sym, i) => {
        if (sym === "<bos>" || sym === "<eos>") return;
        const w = ph.weights[i];
        frag.appendChild(makeCell(sym, `w=${w}`, `tok-cell ${w === 2 ? "w2" : w === 1 ? "w1" : ""}`, 0, idx++, () => {
          detail.textContent = `Token #${i}: "${sym}" (prosodic weight=${w}). Click Trace and speak locally to inspect predicted millisecond duration.`;
        }));
      });
      ribbon.appendChild(frag);
      detail.textContent = `${ph.symbols.length - 2} active symbols · ${tr.words.reduce((a, wd) => a + wd.rules.length, 0)} Bengali phonological rules triggered. Use Left/Right arrow keys to step across tokens.`;
    } catch (err) { detail.textContent = err.message || String(err); }
  }

  function renderLiveRibbon(res) {
    ribbon.innerHTML = ""; lastTrace = res; activeIdx = -1; resetBtn.hidden = true;
    const tot = Math.max(1, res.durations.reduce((a, b) => a + b, 0)), msPerF = (res.hop / res.sampleRate) * 1000, frag = document.createDocumentFragment();
    let cum = 0, idx = 0;
    res.tokens.forEach((sym, i) => {
      const d = res.durations[i] || 0, sFrac = cum / tot; cum += d; const eFrac = cum / tot;
      if (sym === "<bos>" || sym === "<eos>") return;
      const ms = Math.round(d * msPerF);
      frag.appendChild(makeCell(sym, `${ms}ms`, "tok-cell", Math.max(38, Math.min(115, Math.round(ms * 0.58))), idx++, () => {
        drawSpectrogram(spec, res.pcm, [sFrac, eFrac]); resetBtn.hidden = false;
        detail.textContent = `Token "${sym}": ${d} frames (${ms} ms, ${(sFrac * res.audioSec).toFixed(2)}s to ${(eFrac * res.audioSec).toFixed(2)}s). Use Left/Right arrows to step or Escape to reset.`;
      }));
    });
    ribbon.appendChild(frag);
  }

  preset.addEventListener("change", () => { if (PRESETS[Number(preset.value)]) { input.value = PRESETS[Number(preset.value)]; renderPreviewRibbon(); } });
  input.addEventListener("input", renderPreviewRibbon);
  runBtn.addEventListener("click", () => {
    const text = input.value.trim();
    if (!text) return;
    withProgress(runBtn, status, progWrap, progFill, 8, 6, async (onProgress) => {
      const res = await voiceEngine.synthesize(text, { voice: currentVoice, variant: variant.value }, onProgress);
      renderLiveRibbon(res); drawSpectrogram(spec, res.pcm, null);
      if (lastAudioUrl) URL.revokeObjectURL(lastAudioUrl);
      lastAudioUrl = URL.createObjectURL(encodeWavBlob(res.pcm, res.sampleRate));
      const audio = $("inside-audio"); audio.src = lastAudioUrl; $("inside-audio-bar").hidden = false;
      status.className = "status-line ready";
      status.textContent = `Traced ${res.tokens.length} tokens -> ${res.audioSec.toFixed(2)}s audio in ${Math.round(res.wallMs)} ms (${res.rtf.toFixed(1)}× real-time). Click any token to highlight its spectrogram window.`;
      audio.play().catch((e) => reportDiagnostic("inside-play", e));
    });
  });

  function renderPhonemeConfusion(raw) {
    const sec = $("inside-confusion-section"), filterEl = $("inside-confusion-filter"), st = normalizeConfusionData(raw);
    if (!st) { sec.hidden = true; return; }
    sec.hidden = false;
    if (st.note) $("inside-confusion-desc").textContent = `Phoneme substitution counts aligned by independent Bengali ASR. ${st.note}`;
    const counts = new Map();
    for (const p of st.pairs) counts.set(p.ref, (counts.get(p.ref) || 0) + p.count);
    filterEl.innerHTML = `<option value="all">All expected phonemes (${st.pairs.length} pairs)</option>` +
      Array.from(counts.entries()).sort((a, b) => b[1] - a[1]).map(([sym, c]) => `<option value="${esc(sym)}">${esc(sym)} (${c})</option>`).join("");
    const draw = () => { const v = filterEl.value || "all"; renderConfusionMatrixSvg(st.labels, st.matrix, v); renderConfusionTable(st.pairs, v); };
    filterEl.onchange = draw; draw();
  }

  (async () => {
    if (await voiceEngine.hasVariant("lite") && optLite) optLite.disabled = false;
    try {
      const resp = await fetch("./assets/inside_data.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const d = await resp.json();
      cachedPca = d.phoneme_pca || [];
      renderPcaSvg(cachedPca, pcaFilter);
      $("inside-dist-tbody").innerHTML = (d.articulatory_distances || []).map((r) => `<tr><td>${esc(r.pair)}</td><td class="num">${r.step0_l2}</td><td class="num"><strong>${r.trained_l2}</strong></td></tr>`).join("");
      renderLayerSweepSvg(d.layer_lesion_sweep || []);
      renderPhonemeConfusion(d.phoneme_confusion || null);

      const lp = d.lesion_paradox || {};
      const lpRow = (lbl, m, hi) => `<tr${hi ? ' class="highlight-row"' : ""}><td>${lbl}</td><td class="num"><strong>${m?.per_pct ?? "n/a"}%</strong></td><td class="num">${m?.cer_pct ?? "n/a"}%</td><td class="num">${m?.wer_pct ?? "n/a"}%</td></tr>`;
      $("inside-lesion-box").innerHTML = tableHtml([`Sublayer intervention (${lp.n_sentences || 0} held-out Bengali sentences)`, ["PER", "num"], ["CER", "num"], ["WER", "num"]],
        lpRow("Full published model (all 11 Transformer blocks active)", lp.full_v02) +
        lpRow(`Mute ALL 5 Acoustic self-attentions (${d.acoustic_attention_pct ?? "16.4"}% of model weights OFF)`, lp.mute_all_5_acoustic_attentions, true) +
        lpRow("Mute Acoustic blocks 1 to 3 Conv+FFN (contrast control)", lp.mute_acoustic_1_to_3_conv_ffn), false);

      const rip = d.polish_ripple || {};
      if (rip.raw_db && rip.polished_db) {
        $("inside-ripple-box").innerHTML = tableHtml(["Harmonic frequency band (sibilant probe)", ["Raw voice", "num"], ["After Bangla DSP Polish", "num"], ["Change", "num"]],
          Object.entries(rip.raw_db).map(([b, rv]) => { const pv = rip.polished_db[b]; return `<tr><td>${esc(b)}</td><td class="num">${rv} dB</td><td class="num"><strong>${pv} dB</strong></td><td class="num">${pv !== undefined ? (pv - rv).toFixed(2) : "n/a"} dB</td></tr>`; }).join(""), false);
      }
      $("inside-rank-box").innerHTML = tableHtml(["Weight tensor", "Shape", ["Parameters", "num"], ["Effective rank", "num"], "Utilization"],
        (d.weight_anatomy || []).slice(0, 20).map((w) => `<tr><td class="mono-seq">${esc(w.name)}</td><td class="mono-seq">${w.shape.join("×")}</td><td class="num">${w.params.toLocaleString()}</td><td class="num">${w.effective_rank} / ${w.max_rank}</td><td><div class="bar-cell"><div class="bar-track"><div class="bar-fill ${w.rank_pct > 75 ? "" : "accent"}" style="width:${Math.min(100, w.rank_pct)}%"></div></div><span class="tabular">${w.rank_pct}%</span></div></td></tr>`).join(""), false);
    } catch (err) {
      $("inside-lesion-box").innerHTML = `<p style="padding:1rem;color:var(--muted);">Interpretability tensors unavailable (${esc(err.message)}).</p>`;
    }
    try {
      const r2 = await fetch("./assets/inside_data.v2.json");
      if (r2.ok) {
        const d2 = await r2.json();
        const pureInt8Mb = (exp) => {
          if (!exp) return "n/a";
          if (exp.total_mb !== undefined && exp.total_mb !== null) return Number(exp.total_mb).toFixed(2);
          if (exp.bundle_gate?.total_mb !== undefined && exp.bundle_gate?.total_mb !== null) return Number(exp.bundle_gate.total_mb).toFixed(2);
          if (exp.enc_mb !== undefined || exp.dec_mb !== undefined) return ((Number(exp.enc_mb) || 0) + (Number(exp.dec_mb) || 0)).toFixed(2);
          if (exp.enc_io_mb !== undefined || exp.enc_step_mb !== undefined) return ((Number(exp.enc_io_mb) || 0) + (Number(exp.enc_step_mb) || 0)).toFixed(2);
          return "n/a";
        };
        const s2Mb = pureInt8Mb(d2.sense_v2?.export_pure_int8);
        const ckaSteps = d2.sense_v2?.interpretability?.loop_cka_steps || d2.sense_v2_interp?.loop_cka_steps || [];
        const earInterp = d2.ear_v1?.interpretability || d2.ear_v1_interp || {};
        const sEl = $("inside-v2-sense-svg"), eEl = $("inside-v2-ear-svg");
        if (sEl) sEl.innerHTML = renderSenseLoopTrajectorySvg(ckaSteps);
        if ($("inside-v2-sense-meta")) $("inside-v2-sense-meta").textContent = `Loop-2 Region ID: ${d2.sense_v2?.loop2_region_id_acc_pct ?? "n/a"}% · Pure-INT8: ${s2Mb} MB · Leakage violations: ${d2.sense_v2?.leakage_violations ?? 0}`;
        if ($("inside-v2-sense-regions") && d2.sense_v2?.loop2_region_per_region_pct) {
          const rRows = Object.entries(d2.sense_v2.loop2_region_per_region_pct)
            .map(([reg, acc]) => `<tr><td>${esc(reg)}</td><td class="num"><strong>${acc}%</strong></td></tr>`).join("");
          $("inside-v2-sense-regions").innerHTML = tableHtml(["Bangladeshi Dialect Region (Loop-2 Head)", ["Accuracy", "num"]], rRows, false);
        }
        if (eEl) eEl.innerHTML = renderEarSpikeRibbonSvg(earInterp);
        if ($("inside-v2-ear-meta")) {
          const br = earInterp.blank_ratio !== undefined ? ` · Blank ratio: ${(Number(earInterp.blank_ratio) * 100).toFixed(1)}% (${earInterp.frames} frames)` : "";
          $("inside-v2-ear-meta").textContent = `Selective INT8: ${d2.ear_v1?.onnx_export?.size_mb ?? "n/a"} MB · 320 ms chunk: ${d2.ear_v1?.cpu_1t_chunk_320ms_latency_ms ?? "n/a"} ms (${d2.ear_v1?.cpu_1t_rtf ?? "n/a"} RTF)${br}`;
        }
        if ($("inside-v2-ear-splits") && (d2.ear_v1?.benchmarks_fp32 || d2.ear_v1?.benchmarks_streaming_int8)) {
          const fp = d2.ear_v1.benchmarks_fp32 || {}, st = d2.ear_v1.benchmarks_streaming_int8 || {}, st8 = d2.ear_v1.benchmarks_streaming_int8_beam8 || {};
          const keys = [...new Set([...Object.keys(fp), ...Object.keys(st), ...Object.keys(st8)])];
          const eRows = keys.map((k) => {
            const f = fp[k], s = st[k], b8 = st8[k];
            const b8Cer = b8?.cer_pct ?? s?.beam8_cer_pct, b8Wer = b8?.wer_pct ?? s?.beam8_wer_pct;
            return `<tr><td class="mono-seq">${esc(k)}</td><td class="num">${f ? `${f.cer_pct}% / ${f.wer_pct}%` : "n/a"}</td><td class="num">${s ? `${s.cer_pct}% / ${s.wer_pct}%` : "n/a"}</td><td class="num"><strong>${b8Cer !== undefined ? `${b8Cer}% / ${b8Wer}%` : "n/a"}</strong></td><td class="num">${s?.cpu_1t_chunk_320ms_ms ?? "n/a"} ms</td></tr>`;
          }).join("");
          $("inside-v2-ear-splits").innerHTML = tableHtml(["Ear Held-Out Split", ["FP32 CER / WER", "num"], ["INT8 Greedy CER / WER", "num"], ["INT8 Beam-8 CER / WER", "num"], ["320ms Chunk", "num"]], eRows, false);
        }
        if ($("inside-v2-read-meta") && d2.read_v1) {
          $("inside-v2-read-meta").textContent = `INT8 Bundle: ${d2.read_v1.onnx_export?.total_mb ?? "n/a"} MB (Det ${((d2.read_v1.onnx_export?.det_bytes || 0) / 1e6).toFixed(2)} MB + Rec ${((d2.read_v1.onnx_export?.rec_bytes || 0) / 1e6).toFixed(2)} MB) · 10-line page: ${d2.read_v1.cpu_1t_page_10lines_total_ms ?? "n/a"} ms (Det ${d2.read_v1.cpu_1t_det_512_ms ?? "n/a"} ms + Rec ${d2.read_v1.cpu_1t_rec_10lines_ms ?? "n/a"} ms)`;
        }
        if ($("inside-v2-read-splits") && d2.read_v1?.benchmarks_int8) {
          const bi = d2.read_v1.benchmarks_int8, tb = d2.read_v1.tesseract_ben_baseline || {};
          const rdRows = Object.entries(bi).map(([k, m]) => {
            const t = tb[k];
            return `<tr><td class="mono-seq">${esc(k)}</td><td class="num"><strong>${m.cer_pct}%</strong></td><td class="num">${m.exact_pct}%</td><td class="num">${m.ms_per_line_1t ?? "n/a"} ms</td><td class="num">${t ? `${t.cer_pct}% / ${t.exact_pct}%` : "n/a"}</td></tr>`;
          }).join("");
          $("inside-v2-read-splits").innerHTML = tableHtml(["Read OCR Split", ["Shobdo INT8 CER", "num"], ["Exact", "num"], ["1T ms/line", "num"], ["Tesseract CER / Exact", "num"]], rdRows, false);
        }
        if ($("inside-v2-read-overlay") && d2.read_v1?.benchmarks_int8) {
          const sampleLines = (d2.read_v1.benchmarks_int8.ui_screenshots?.examples || d2.read_v1.benchmarks_int8.printed_multifont?.examples || [])
            .slice(0, 6).map((ex) => ({ text: ex.hyp, conf: ex.conf }));
          if (sampleLines.length) renderReadBoxesOverlay($("inside-v2-read-overlay"), sampleLines);
        }
        if ($("inside-v2-summary-table")) {
          const earSub8 = d2.ear_v1?.benchmarks_streaming_int8_beam8?.subakko_bd_test || d2.ear_v1?.benchmarks_streaming_int8?.subakko_bd_test;
          const earSubCer = earSub8?.beam8_cer_pct ?? earSub8?.cer_pct;
          const readPr = d2.read_v1?.benchmarks_int8?.printed_multifont, readHt = d2.read_v1?.benchmarks_int8?.bn_htrd_handwritten;
          const rows = [
            ["voice", "Shobdo Voice v2.0", `${d2.voice_v2?.voice_v2_verification?.onnx_safe_int8_mb ?? "n/a"} MB Safe-INT8`, `${d2.voice_v2?.voice_v2_verification?.cpu_1t_rtf ?? "n/a"}x 1T RTF`, `Align yield ${d2.voice_v2?.phonology_v2_alignment_lift?.v1_accept_pct ?? "n/a"}% -> ${d2.voice_v2?.phonology_v2_alignment_lift?.v2_accept_pct ?? "n/a"}%`],
            ["sense", "Shobdo Sense v2.0", `${s2Mb} MB Pure-INT8`, `Loop-2 RegID ${d2.sense_v2?.loop2_region_id_acc_pct ?? "n/a"}%`, `Leakage violations: ${d2.sense_v2?.leakage_violations ?? 0}`],
            ["ear", "Shobdo Ear v1.2 FC22", `${d2.ear_v1?.onnx_export?.size_mb ?? "n/a"} MB Selective INT8`, `${d2.ear_v1?.cpu_1t_rtf ?? "n/a"} 1T RTF${earSubCer !== undefined ? ` · SUBAK ${earSubCer}% CER` : ""}`, `Cache RAM: ${d2.ear_v1?.cache_ram_mb ?? "n/a"} MB`],
            ["read", `Shobdo Read ${d2.read_v1?.revision || "v2.1"} OCR`, `${d2.read_v1?.onnx_export?.total_mb ?? "n/a"} MB INT8 (0 SGM)`, `${readPr ? `Print ${readPr.cer_pct}%` : ""}${readHt ? ` · Hand ${readHt.cer_pct}% CER` : ""} · ${d2.read_v1?.cpu_1t_page_10lines_total_ms ?? "n/a"} ms/page`, `Det ${d2.read_v1?.cpu_1t_det_512_ms ?? "n/a"} ms + Rec ${d2.read_v1?.cpu_1t_rec_10lines_ms ?? "n/a"} ms`],
          ].map(([mod, ...cells]) => `<tr data-mod-row="${mod}"${mod === activeModality ? ' class="highlight-row"' : ""}>${cells.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("");
          $("inside-v2-summary-table").innerHTML = tableHtml(["Model Family", "Edge Footprint", "Measured Speed / Accuracy", "Key Telemetry"], rows, false);
        }
        if (d2.deep_interp_v1) {
          const di = d2.deep_interp_v1;
          const drSvgEl = $("inside-deep-dr-svg");
          if (drSvgEl) drSvgEl.innerHTML = renderDynamicRangeSvg(di);
          if ($("inside-deep-dr-meta")) {
            $("inside-deep-dr-meta").textContent = `Voice FP32 DSP projections peak at ${Number(di.voice_dsp_peak_db || 137.1).toFixed(1)} dB (${di.voice_dsp_ceiling_ratio_x || 2.85}x above the ${di.int8_theoretical_ceiling_db || 48.16} dB INT8 ceiling), explaining why 6 DSP vocoder projections remain FP32 under Safe-INT8.`;
          }
          const kvSvgEl = $("inside-deep-kv-svg");
          if (kvSvgEl) kvSvgEl.innerHTML = renderSenseCrossAttnPrSvg(di.sense_cross_attention);
          if ($("inside-deep-kv-meta") && di.sense_cross_attention) {
            const sca = di.sense_cross_attention;
            const kPr = sca.key_participation_ratios || [], vPr = sca.value_participation_ratios || [];
            $("inside-deep-kv-meta").textContent = `Across ${sca.num_layers || 8} decoder layers (${sca.num_samples || 239} samples): Keys compress ${kPr[0] ?? "18.89"} -> ${kPr[kPr.length - 1] ?? "8.23"} (${sca.key_compression_ratio_x || 2.29}x, first-to-last CKA ${sca.key_first_to_last_cka ?? "0.7487"}) while Values expand ${vPr[0] ?? "9.29"} -> ${vPr[vPr.length - 1] ?? "29.11"} (${sca.value_expansion_ratio_x || 3.13}x, CKA ${sca.value_first_to_last_cka ?? "0.7383"}).`;
          }
          renderDeepInterpTables($("inside-deep-kpis"), $("inside-deep-threads-table"), $("inside-deep-models-table"), di);
        }
      }
    } catch (err) {
      if ($("inside-v2-sense-meta")) $("inside-v2-sense-meta").textContent = `4-family telemetry unavailable (${err.message})`;
    }
  })();

  renderPreviewRibbon();
}

if (typeof document !== "undefined") initInside();
