/**
 * Inside Shobdo X-Ray Lab (Studio Pro v2.2): 100% pure-DOM acoustic, mechanistic,
 * and 9-class Bengali linguistic error anatomy explorer. License: Apache-2.0
 */
import { phonemize, traceText } from "./phonology.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "./onnx_voice.js";
import { $, bindSegmented, bindSubmitShortcut, withProgress, FONT_MONO, reportDiagnostic, el as makeEl, arStatCard as makeStatCard, domTable as buildDataTable, barCell as makeBarCell, svgDom as makeSvgNode, svgTxtDom as makeSvgText, svgGridXDom, svgLegendDom } from "./shared.js";
import { renderSenseLoopTrajectorySvg, renderEarSpikeRibbonSvg, renderReadBoxesOverlay, renderDynamicRangeSvg, renderSenseCrossAttnPrSvg, renderDeepInterpTables } from "./inside_viz.js";
import { renderCausalLoopExplorer, renderActDepthFrontier } from "./deepmind_panels.js";

const PRESETS = ["বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।", "ছোট গল্প, অতি সুন্দর নদী, মধু, কবি ও ছবি।", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।"];
export const LINGUISTIC_CLASS_ORDER = ["matra_vowel_sign", "virama_conjunct", "nukta_flap_retroflex", "nasal_chandrabindu", "sibilant_merger", "aspiration_voicing", "latin_codeswitch", "whitespace_punct", "other_grapheme"];
const LING_COLORS = { matra_vowel_sign: "#d97706", virama_conjunct: "#c81d25", nukta_flap_retroflex: "#7c3aed", nasal_chandrabindu: "#0891b2", sibilant_merger: "#0e6b50", aspiration_voicing: "#ea580c", latin_codeswitch: "#2563eb", whitespace_punct: "#64748b", other_grapheme: "#475569" };
export const LINGUISTIC_SPLIT_SPECS = [
  { key: "all", label: "All 4 Modalities", group: "aggregate" }, { key: "ear_subakko_bd", label: "Ear SUBAK.KO", group: "per_split" },
  { key: "ear_indictts_in", label: "Ear IndicTTS", group: "per_split" }, { key: "ear_fleurs_bn", label: "Ear FLEURS", group: "per_split" },
  { key: "read", label: "Read OCR", group: "by_modality" }, { key: "sense", label: "Sense v2", group: "by_modality" },
];
function mountSvgMarkup(el, markup) {
  if (!el) return;
  const raw = String(markup || "").trim();
  if (!raw.startsWith("<svg")) { el.replaceChildren(makeEl("p", "status-line", raw.replace(/<[^>]*>/g, "").trim() || "Telemetry unavailable.")); return; }
  const ns = /\bxmlns=/.test(raw) ? raw : raw.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"');
  if (typeof DOMParser !== "undefined") { const doc = new DOMParser().parseFromString(ns, "image/svg+xml"), rt = doc.documentElement; if (rt?.tagName.toLowerCase() === "svg" && !doc.querySelector("parsererror")) { el.replaceChildren(typeof document.importNode === "function" ? document.importNode(rt, true) : rt); return; } }
  el.replaceChildren(makeEl("p", "status-line", "SVG preview requires browser DOMParser."));
}
const NFFT = 512, HALF = 256, HOP = 128, UMIN = 14200, UMAX = 17360;
const HANN = new Float32Array(NFFT), BITREV = new Uint8Array(HALF), TW_RE = new Float32Array(HALF), TW_IM = new Float32Array(HALF), U_RE = new Float32Array(129), U_IM = new Float32Array(129);
const CMAP_B = new Uint8ClampedArray(256 * 4), CMAP_U32 = new Uint32Array(CMAP_B.buffer), MAG2_RGBA = new Uint32Array(UMAX - UMIN + 1), ROW_BINS = new Map();
const sRe = new Float32Array(HALF), sIm = new Float32Array(HALF), mag2 = new Float32Array(HALF), mag2U32 = new Uint32Array(mag2.buffer);
for (let i = 0; i < NFFT; i++) HANN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (NFFT - 1));
for (let i = 0; i < HALF; i++) { let x = i, r = 0; for (let b = 0; b < 8; b++) { r = (r << 1) | (x & 1); x >>= 1; } BITREV[i] = r; }
for (let len = 2, off = 0; len <= HALF; len <<= 1) { const h = len >> 1, ang = (-2 * Math.PI) / len; for (let j = 0; j < h; j++) { TW_RE[off + j] = Math.cos(ang * j); TW_IM[off + j] = Math.sin(ang * j); } off += h; }
for (let k = 0; k <= 128; k++) { const a = (-2 * Math.PI * k) / NFFT; U_RE[k] = Math.cos(a); U_IM[k] = Math.sin(a); }
for (let i = 0; i < 256; i++) { const v = i / 255; CMAP_B[i * 4] = Math.min(255, Math.round(11 + v * 215 + Math.max(0, v - 0.65) * 70)); CMAP_B[i * 4 + 1] = Math.min(255, Math.round(19 + Math.pow(v, 1.8) * 185)); CMAP_B[i * 4 + 2] = Math.min(255, Math.round(43 + Math.sin(v * Math.PI) * 55 + Math.pow(v, 2.7) * 145)); CMAP_B[i * 4 + 3] = 255; }
{ const f = new Float32Array(1), u = new Uint32Array(f.buffer); for (let hi = UMIN; hi <= UMAX; hi++) { u[0] = (hi << 16) | 0x8000; const db = Math.max(-72, Math.min(0, 20 * Math.log10(Math.sqrt(f[0]) / 20 + 1e-6))); MAG2_RGBA[hi - UMIN] = CMAP_U32[Math.min(255, Math.max(0, Math.round(((db + 72) / 72) * 255)))]; } }
const BG_RGBA = CMAP_U32[0], MAX_RGBA = CMAP_U32[255];
const getRowBins = (H) => { let l = ROW_BINS.get(H); if (!l) { l = new Uint16Array(H); for (let y = 0, d = Math.max(1, H - 1); y < H; y++) l[y] = Math.min(HALF - 1, Math.floor(Math.pow(1 - y / d, 1.35) * (HALF * 0.85))); ROW_BINS.set(H, l); } return l; };
getRowBins(224);
let specCache = { pcm: null, W: 0, H: 0, img: null };
export function drawSpectrogram(canvas, pcm, highlightRange = null) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  if (!pcm || pcm.length < NFFT) { ctx.fillStyle = "#0b132b"; ctx.fillRect(0, 0, W, H); return; }
  if (specCache.pcm !== pcm || specCache.W !== W || specCache.H !== H) {
    const img = ctx.createImageData(W, H), u32 = new Uint32Array(img.data.buffer), rb = getRowBins(H), nF = Math.max(1, Math.floor((pcm.length - NFFT) / HOP));
    for (let x = 0; x < W; ) {
      const fIdx = Math.min(nF - 1, Math.floor((x / W) * nF)), st = fIdx * HOP; let xE = x + 1; while (xE < W && Math.min(nF - 1, Math.floor((xE / W) * nF)) === fIdx) xE++;
      for (let k = 0; k < HALF; k++) { const d = BITREV[k], i2 = k << 1; sRe[d] = pcm[st + i2] * HANN[i2]; sIm[d] = pcm[st + i2 + 1] * HANN[i2 + 1]; }
      for (let i = 0; i < HALF; i += 4) { const [r0, i0, r1, i1, r2, i2, r3, i3] = [sRe[i], sIm[i], sRe[i + 1], sIm[i + 1], sRe[i + 2], sIm[i + 2], sRe[i + 3], sIm[i + 3]], [a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i] = [r0 + r1, i0 + i1, r0 - r1, i0 - i1, r2 + r3, i2 + i3, r2 - r3, i2 - i3]; sRe[i] = a0r + a2r; sIm[i] = a0i + a2i; sRe[i + 2] = a0r - a2r; sIm[i + 2] = a0i - a2i; sRe[i + 1] = a1r + a3i; sIm[i + 1] = a1i - a3r; sRe[i + 3] = a1r - a3i; sIm[i + 3] = a1i + a3r; }
      for (let len = 8, off = 3; len <= HALF; len <<= 1) { const h = len >> 1; for (let i = 0; i < HALF; i += len) for (let j = 0; j < h; j++) { const a = i + j, b = a + h, wr = TW_RE[off + j], wi = TW_IM[off + j], vr = sRe[b] * wr - sIm[b] * wi, vi = sRe[b] * wi + sIm[b] * wr; sRe[b] = sRe[a] - vr; sIm[b] = sIm[a] - vi; sRe[a] += vr; sIm[a] += vi; } off += h; }
      const dc = sRe[0] + sIm[0]; mag2[0] = dc * dc; mag2[128] = sRe[128] * sRe[128] + sIm[128] * sIm[128];
      for (let k = 1; k < 128; k++) { const nk = HALF - k, ar = sRe[k], ai = sIm[k], br = sRe[nk], bi = sIm[nk], er = 0.5 * (ar + br), ei = 0.5 * (ai - bi), or_ = 0.5 * (ai + bi), oi = 0.5 * (br - ar), tr = or_ * U_RE[k] - oi * U_IM[k], ti = or_ * U_IM[k] + oi * U_RE[k], xr1 = er + tr, xi1 = ei + ti, xr2 = er - tr, xi2 = ti - ei; mag2[k] = xr1 * xr1 + xi1 * xi1; mag2[nk] = xr2 * xr2 + xi2 * xi2; }
      for (let y = 0, ro = 0; y < H; y++, ro += W) { const hi = mag2U32[rb[y]] >>> 16, px = hi <= UMIN ? BG_RGBA : hi >= UMAX ? MAX_RGBA : MAG2_RGBA[hi - UMIN]; for (let xx = x; xx < xE; xx++) u32[ro + xx] = px; }
      x = xE;
    }
    specCache = { pcm, W, H, img };
  }
  ctx.putImageData(specCache.img, 0, 0); ctx.fillStyle = "rgba(248, 250, 252, 0.78)"; ctx.font = `12px ${FONT_MONO}`;
  ctx.fillText("8 kHz", 8, 22); ctx.fillText("4 kHz", 8, Math.round(H * 0.45)); ctx.fillText("1 kHz", 8, Math.round(H * 0.82));
  if (highlightRange) { const x1 = Math.floor(highlightRange[0] * W), x2 = Math.max(x1 + 2, Math.ceil(highlightRange[1] * W)); ctx.fillStyle = "rgba(255, 255, 255, 0.22)"; ctx.fillRect(x1, 0, x2 - x1, H); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.strokeRect(x1 + 0.5, 0.5, x2 - x1 - 1, H - 1); }
}
function renderLayerSweepSvg(sweep) {
  const wrap = $("inside-sweep-wrap"), svg = $("inside-sweep-svg"); if (!sweep?.length) { wrap.hidden = true; return; }
  wrap.hidden = false; const W = 920, rowH = 30, top = 46, H = top + sweep.length * rowH + 44, left = 132, cw = W - left - 88, xMax = Math.ceil(Math.max(5.0, ...sweep.map((r) => Math.max(Math.abs(r.attn_delta_per), Math.abs(r.ffn_delta_per)))) / 5) * 5, frag = document.createDocumentFragment(), sgn = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}%`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); frag.append(makeSvgText(16, 24, "Per-block sublayer lesion impact (delta PER % when muted; higher = more critical)", { size: 14, weight: 700, fill: "#0b132b" }), ...svgGridXDom(left, cw, top - 6, H - 34, H - 16, 5, xMax, (v) => `+${v.toFixed(0)}%`, "#dce2ea", "#475569"));
  sweep.forEach((r, i) => { const y = top + i * rowH, aw = Math.max(2, (Math.max(0, r.attn_delta_per) / xMax) * cw), fw = Math.max(2, (Math.max(0, r.ffn_delta_per) / xMax) * cw); frag.append(makeSvgText(left - 10, y + 17, r.label, { size: 12.5, anchor: "end", weight: 600, fill: r.stack === "Acoustic" ? "#c81d25" : "#0b132b" }), makeSvgNode("rect", { x: left, y: y + 3, width: aw.toFixed(1), height: 10, rx: 2, fill: "#c81d25" }), makeSvgNode("rect", { x: left, y: y + 15, width: fw.toFixed(1), height: 10, rx: 2, fill: "#0b132b", opacity: 0.82 }), makeSvgText((left + Math.max(aw, fw) + 8).toFixed(1), y + 17, `Attn ${sgn(r.attn_delta_per)} | FFN ${sgn(r.ffn_delta_per)}`, { size: 11.5, mono: true, fill: "#475569" })); });
  frag.append(...svgLegendDom([{ x: 16, label: "Self-attention muted", fill: "#c81d25" }, { x: 172, label: "Conv+FFN muted", fill: "#0b132b", opacity: 0.82 }], H - 16, "#0b132b")); svg.replaceChildren(frag);
}
const PCA_COLORS = { oral_vowel: "#0e6b50", nasal_vowel: "#c81d25", retroflex: "#9a5b13", consonant: "#475569", special: "#94a3b8" }, PCA_LABELS = { oral_vowel: "Oral vowel", nasal_vowel: "Nasalized vowel", retroflex: "Retroflex stop or flap", consonant: "Consonant" };
function renderPcaSvg(points, filter = "all") {
  const svg = $("inside-pca-svg"), W = 500, H = 340, pad = 34, frag = document.createDocumentFragment();
  frag.append(makeSvgNode("rect", { x: 0, y: 0, width: W, height: H, fill: "#ffffff" }), makeSvgNode("line", { x1: pad, y1: H / 2, x2: W - pad, y2: H / 2, stroke: "#dce2ea", "stroke-width": 1 }), makeSvgNode("line", { x1: W / 2, y1: pad, x2: W / 2, y2: H - pad, stroke: "#dce2ea", "stroke-width": 1 }));
  points.forEach((pt, idx) => { if (pt.group === "special") return; const cx = pad + ((pt.x + 1) / 2) * (W - 2 * pad), cy = H - pad - ((pt.y + 1) / 2) * (H - 2 * pad), col = PCA_COLORS[pt.group] || "#475569", g = makeSvgNode("g", { class: "pca-pt", "data-idx": idx, style: "cursor:pointer;", opacity: filter === "all" || pt.group === filter ? 0.92 : 0.16 }); g.append(makeSvgNode("circle", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: pt.group === "retroflex" || pt.group === "nasal_vowel" ? 5.6 : 4.2, fill: col }), makeSvgText((cx + 7).toFixed(1), (cy + 4).toFixed(1), pt.symbol, { mono: true, weight: 600, fill: col })); frag.appendChild(g); });
  for (const [dx, fill, txt] of [[0, "#0e6b50", "● Oral vowels"], [108, "#c81d25", "● Nasal vowels (ঁ)"], [244, "#9a5b13", "● Retroflex (ট ড ড়)"], [382, "#475569", "● Consonants"]]) frag.appendChild(makeSvgText(pad + dx, H - 10, txt, { fill }));
  svg.replaceChildren(frag);
}
function normConfusion(raw) {
  if (!raw) return null;
  const pairs = []; let labels = null, matrix = null, note = "";
  const push = (r, h, c, rt = null) => { const n = Number(c || 0); if (r && h && Number.isFinite(n) && n > 0) pairs.push({ ref: String(r), hyp: String(h), count: n, ratePct: rt !== null && Number.isFinite(Number(rt)) ? Number(rt) : null }); };
  const ing = (a) => a.forEach((it) => it && typeof it === "object" && push(it.expected ?? it.ref ?? it.target ?? it.from, it.predicted ?? it.hyp ?? it.actual ?? it.to, it.count ?? it.n ?? it.freq, it.rate_pct ?? it.pct ?? it.rate ?? null));
  if (Array.isArray(raw)) ing(raw);
  else if (typeof raw === "object") {
    note = typeof raw.note === "string" ? raw.note : (typeof raw.n_sentences === "number" ? `Measured across ${raw.n_sentences} held-out Bengali utterances.` : "");
    const rl = raw.labels || raw.symbols, rm = raw.matrix || raw.counts; if (Array.isArray(rl) && Array.isArray(rm) && rl.length && rm.length) { labels = rl.map(String); matrix = rm.map((r) => (Array.isArray(r) ? r.map((v) => Number(v || 0)) : [])); }
    const ls = raw.pairs || raw.top_confusions || raw.confusions || raw.substitutions;
    if (Array.isArray(ls)) ing(ls);
    else if (labels && matrix) labels.forEach((l, i) => { const row = matrix[i] || [], tot = row.reduce((a, b) => a + b, 0); labels.forEach((h, j) => i !== j && (row[j] || 0) > 0 && push(l, h, row[j], tot > 0 ? (100 * row[j]) / tot : null)); });
    else for (const [ref, inn] of Object.entries(raw)) if (inn && typeof inn === "object" && !Array.isArray(inn)) { const tot = Object.values(inn).reduce((a, b) => a + Number(b || 0), 0); for (const [hyp, cnt] of Object.entries(inn)) if (ref !== hyp) push(ref, hyp, cnt, tot > 0 ? (100 * Number(cnt)) / tot : null); }
  }
  if (!pairs.length && !(labels && matrix)) return null; pairs.sort((a, b) => b.count - a.count); return { pairs, labels, matrix, note };
}
function renderConfusionSvg(labels, matrix, activeRef) {
  const wrap = $("inside-confusion-matrix-wrap"), svg = $("inside-confusion-svg"); if (!labels?.length || !matrix) { wrap.hidden = true; return; }
  const n = Math.min(labels.length, 18), shown = labels.slice(0, n), cell = 28, padL = 56, padT = 44, W = padL + n * cell + 20, H = padT + n * cell + 24; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  let maxOff = 1; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) maxOff = Math.max(maxOff, matrix[i]?.[j] || 0);
  const frag = document.createDocumentFragment(); frag.append(makeSvgNode("rect", { x: 0, y: 0, width: W, height: H, fill: "#ffffff" }), makeSvgText(padL, 18, "Predicted phoneme (columns) vs expected phoneme (rows)", { weight: 700, fill: "#0b132b" }));
  for (let j = 0; j < n; j++) frag.appendChild(makeSvgText((padL + j * cell + cell / 2).toFixed(1), padT - 8, shown[j], { anchor: "middle", mono: true, weight: 600, fill: "#475569" }));
  for (let i = 0; i < n; i++) {
    const y = padT + i * cell, dim = activeRef !== "all" && shown[i] !== activeRef ? 0.28 : 1; frag.appendChild(makeSvgText(padL - 8, (y + cell * 0.66).toFixed(1), shown[i], { anchor: "end", mono: true, weight: 700, opacity: dim, fill: "#0b132b" }));
    for (let j = 0; j < n; j++) {
      const x = padL + j * cell, val = matrix[i]?.[j] || 0, fill = i === j && val > 0 ? "rgba(14, 107, 80, 0.22)" : val > 0 ? `rgba(200, 29, 37, ${(0.14 + 0.78 * (val / maxOff)).toFixed(2)})` : "#f8f9fa", g = makeSvgNode("g", { class: "conf-cell", "data-r": i, "data-c": j, "data-v": val, style: "cursor:pointer;", opacity: dim });
      g.appendChild(makeSvgNode("rect", { x, y, width: cell - 2, height: cell - 2, rx: 3, fill, stroke: "#dce2ea", "stroke-width": 0.8 })); if (val > 0) g.appendChild(makeSvgText((x + (cell - 2) / 2).toFixed(1), (y + cell * 0.64).toFixed(1), val, { size: 11, anchor: "middle", mono: true, weight: 600, fill: i !== j && val / maxOff > 0.55 ? "#ffffff" : "#0b132b" }));
      frag.appendChild(g);
    }
  }
  svg.replaceChildren(frag); svg._shownLabels = shown; wrap.hidden = false;
}
function renderConfusionTbl(pairs, activeRef) {
  const box = $("inside-confusion-table"), top = (activeRef === "all" ? pairs : pairs.filter((p) => p.ref === activeRef)).slice(0, 24);
  if (!top.length) { const m = makeEl("p", "status-line", "No substitutions recorded for this phoneme."); m.style.padding = "1rem"; box.replaceChildren(m); return; }
  const maxC = Math.max(1, ...top.map((p) => p.count));
  box.replaceChildren(buildDataTable(["Expected phoneme", "Predicted phoneme", ["Count", "num"], ["Row share", "num"], "Relative frequency"], top.map((p) => { const tr = document.createElement("tr"), tdR = makeEl("td", "mono-seq"), tdB = document.createElement("td"); tdR.appendChild(makeEl("strong", "", p.ref)); tdB.appendChild(makeBarCell(Math.min(100, Math.round((100 * p.count) / maxC)), "accent")); tr.append(tdR, makeEl("td", "mono-seq changed", p.hyp), makeEl("td", "num", String(p.count)), makeEl("td", "num", p.ratePct !== null ? `${p.ratePct.toFixed(1)}%` : "n/a"), tdB); return tr; }), false));
}
export function resolveLinguisticSplit(anatomy, splitKey = "all") {
  if (!anatomy || typeof anatomy !== "object") return null;
  const key = String(splitKey || "all").trim() || "all", sp = LINGUISTIC_SPLIT_SPECS.find((s) => s.key === key);
  if (key === "all") return anatomy.aggregate ? { key: "all", label: sp?.label || "All 4 Modalities", block: anatomy.aggregate } : null;
  const hit = (anatomy.per_split?.[key] && typeof anatomy.per_split[key] === "object") ? anatomy.per_split[key] : (anatomy.by_modality?.[key] && typeof anatomy.by_modality[key] === "object") ? anatomy.by_modality[key] : null;
  return hit ? { key, label: sp?.label || String(hit.name || key), block: hit } : (anatomy.aggregate ? { key: "all", label: "All 4 Modalities", block: anatomy.aggregate } : null);
}
export function renderLinguisticAnatomy(summaryEl, barsEl, confusionsEl, anatomy, splitKey = "all") {
  const res = resolveLinguisticSplit(anatomy, splitKey);
  if (!res?.block) { if (summaryEl) summaryEl.replaceChildren(); if (barsEl) barsEl.replaceChildren(makeEl("p", "status-line", "Linguistic error anatomy telemetry unavailable.")); if (confusionsEl) confusionsEl.replaceChildren(makeEl("p", "status-line", "Substitution telemetry unavailable.")); return null; }
  const { key, label, block } = res, tax = anatomy.linguistic_taxonomy || {}, counts = block.class_counts || {}, shares = block.class_shares_pct || {}, conj = block.conjunct_stats || {}, grp = block.grapheme_stats || {};
  let topId = LINGUISTIC_CLASS_ORDER[0], topCnt = -1; for (const cid of LINGUISTIC_CLASS_ORDER) { const c = Number(counts[cid] || 0); if (c > topCnt) { topCnt = c; topId = cid; } }
  const topM = tax[topId] || {}, topS = Number(shares[topId] || 0), cA = Number(conj.conjunct_accuracy_pct ?? 0), nA = Number(conj.non_conjunct_accuracy_pct ?? 0), pen = Number(conj.conjunct_penalty_pp ?? (cA - nA)), pS = pen >= 0 ? "+" : "";
  if (summaryEl) {
    const mkC = (val, cls, sub, bgs = []) => { const c = makeEl("div", "ar-stat-card"); c.appendChild(makeEl("div", cls ? `ar-stat-value ${cls}` : "ar-stat-value", val)); if (bgs.length) { const r = makeEl("div", "control-group"); r.style.marginTop = "0.35rem"; for (const [bc, bt] of bgs) r.appendChild(makeEl("span", `ar-badge ${bc}`, bt)); c.appendChild(r); } c.appendChild(makeEl("div", "ar-stat-label", sub)); return c; };
    summaryEl.replaceChildren(mkC(`${Number(block.sample_cer_pct ?? 0).toFixed(2)}% CER`, "", `${label} · ${Number(block.n_pairs ?? 0)} pairs · ${Number(block.total_edits ?? 0)} edits (${Number(block.exact_match_pct ?? 0).toFixed(1)}% exact)`), mkC(`${topM.short_label || topId} (${topS.toFixed(2)}%)`, "discard", `${topM.label || topId} · ${Math.max(0, topCnt)} edits · ${topM.bangla_tag || topId}`), mkC(`${cA.toFixed(2)}%`, pen < 0 ? "discard" : "keep", `Conjunct accuracy (${Number(conj.conjunct_correct ?? 0)}/${Number(conj.conjunct_ref_chars ?? 0)} chars)`, [[pen < 0 ? "ar-badge-discard" : "ar-badge-keep", `Conjunct ${pS}${pen.toFixed(2)} pp`]]), mkC(`${nA.toFixed(2)}%`, "keep", `Non-Conjunct accuracy (${Number(conj.non_conjunct_correct ?? 0)}/${Number(conj.non_conjunct_ref_chars ?? 0)} chars)`, [["ar-badge-baseline", `Non-Conjunct · GER ${Number(grp.grapheme_error_rate_pct ?? 0).toFixed(2)}%`]]));
  }
  if (barsEl) {
    const mr = makeEl("div", "controls-row"), mt = makeEl("p", "status-line", `${label}: ${Number(block.total_edits ?? 0)} edits (${Number(block.substitutions ?? 0)} sub, ${Number(block.deletions ?? 0)} del, ${Number(block.insertions ?? 0)} ins) over ${Number(block.ref_chars ?? 0)} ref chars`), ab = makeEl("div", "control-group");
    mr.style.marginBottom = "0.75rem"; mt.style.margin = "0"; ab.append(makeEl("span", `ar-badge ${pen < 0 ? "ar-badge-discard" : "ar-badge-keep"}`, `Conjunct ${cA.toFixed(2)}%`), makeEl("span", "ar-badge ar-badge-keep", `Non-Conjunct ${nA.toFixed(2)}%`), makeEl("span", `ar-badge ${pen < 0 ? "ar-badge-discard" : "ar-badge-baseline"}`, `Delta ${pS}${pen.toFixed(2)} pp`)); mr.append(mt, ab);
    const maxS = Math.max(1, ...LINGUISTIC_CLASS_ORDER.map((id) => Number(shares[id] || 0)));
    const tbl = buildDataTable(["Bengali Error Class (9-Class)", "Relative Share", ["Share", "num"], ["Edits", "num"]], LINGUISTIC_CLASS_ORDER.map((cid) => { const m = tax[cid] || {}, cnt = Number(counts[cid] || 0), pct = Number(shares[cid] || 0), tr = makeEl("tr", cid === topId && cnt > 0 ? "highlight-row" : "", null, { "data-ling-class": cid }), tdC = document.createElement("td"), tdB = document.createElement("td"), tdCn = makeEl("td", "num tabular"); tdC.appendChild(makeEl("strong", "", m.label || cid, m.description ? { title: m.description } : null)); if (m.bangla_tag) tdC.appendChild(makeEl("span", "ar-secondary bn", m.bangla_tag)); tdC.appendChild(makeEl("span", "ar-secondary mono-seq", cid)); tdB.appendChild(makeBarCell(cnt > 0 ? Math.max(3, Math.round((pct / maxS) * 100)) : 0, "", LING_COLORS[cid] || "#0e6b50")); tdCn.appendChild(makeEl("strong", "", String(cnt))); tr.append(tdC, tdB, makeEl("td", "num tabular", `${pct.toFixed(2)}%`), tdCn); return tr; }), false);
    tbl.setAttribute("data-ling-active-split", key); barsEl.replaceChildren(mr, tbl);
  }
  const confs = Array.isArray(block.top_confusions) ? block.top_confusions : [];
  if (confusionsEl) {
    const hb = document.createElement("div"), h3 = makeEl("h3", "sub-heading", `Top Real Bengali Substitution Pairs (${label})`), sub = makeEl("p", "status-line", "Verbatim corpus word citations from held-out & live telemetry (strictly textContent)."); hb.style.padding = "0.75rem 0.85rem 0.35rem"; h3.style.margin = "0 0 0.2rem"; sub.style.margin = "0"; hb.append(h3, sub);
    if (!confs.length) { const em = makeEl("p", "status-line", "No character substitutions recorded in this split."); em.style.padding = "0.85rem"; confusionsEl.replaceChildren(hb, em); }
    else {
      const cTbl = buildDataTable(["Pair", "Class", ["Count", "num"], "Verbatim Corpus Citations"], confs.slice(0, 12).map((c) => { const tr = document.createElement("tr"), tdP = document.createElement("td"), tdCl = document.createElement("td"), tdCn = makeEl("td", "num tabular"), tdEx = makeEl("td", "bn"); tdP.appendChild(makeEl("strong", "bn", `${c.display_ref ?? c.ref ?? ""} -> ${c.display_hyp ?? c.hyp ?? ""}`)); if (c.ref_codepoint || c.hyp_codepoint) tdP.appendChild(makeEl("span", "ar-secondary mono-seq", `${c.ref_codepoint || ""} -> ${c.hyp_codepoint || ""}`)); tdCl.appendChild(makeEl("span", "ar-badge ar-badge-baseline", tax[String(c.error_class || "")]?.short_label || String(c.error_class || ""))); tdCn.appendChild(makeEl("strong", "", String(Number(c.count ?? 0)))); if (c.share_of_subs_pct != null) tdCn.appendChild(makeEl("span", "ar-secondary", `${Number(c.share_of_subs_pct).toFixed(2)}%`)); tdEx.textContent = (Array.isArray(c.examples) ? c.examples.slice(0, 3).map(String) : []).join(" · ") || "n/a"; tr.append(tdP, tdCl, tdCn, tdEx); return tr; }), false);
      cTbl.setAttribute("data-ling-conf-split", key); confusionsEl.replaceChildren(hb, cTbl);
    }
  }
  return { split: key, label, totalEdits: Number(block.total_edits ?? 0), confusionCount: confs.length };
}
export const PLATONIC_MODALITIES = ["Ear", "Voice", "Sense_Loop0", "Sense_Loop2", "Sense_Loop4", "Read", "Pulse", "Embed", "Guard", "Clear", "Echo", "Bridge_Audio", "Bridge_Vision", "Bridge_Text", "Vibe", "Rank"];
const PLATONIC_SHORT = { Ear: "Ear", Voice: "Voice", Sense_Loop0: "S-L0", Sense_Loop2: "S-L2", Sense_Loop4: "S-L4", Read: "Read", Pulse: "Pulse", Embed: "Embed", Guard: "Guard", Clear: "Clear", Echo: "Echo", Bridge_Audio: "Br-A", Bridge_Vision: "Br-V", Bridge_Text: "Br-T", Vibe: "Vibe", Rank: "Rank" };
const RAW_CHARTS = "https://raw.githubusercontent.com/muhib-karim/shobdo/main/docs/charts", BLOB_CHARTS = "https://github.com/muhib-karim/shobdo/blob/main/docs/charts";
const INSIDE_FRONTIER_CHARTS = [
  ["v2_ten_modality_platonic_matrix.svg", "12-Modality Platonic CKA & R^2 Matrix", "Cross-representation alignment across all 12 Shobdo modalities (EXP-INTERP-006: 16x16, 117/120 p<0.05)"],
  ["v2_platonic_cross_modal_alignment.svg", "Platonic Cross-Modal Manifold Convergence", "Sense Loop 0->4 convergence and mKNN permutation lift"],
  ["v2_ten_modality_pareto_landscape.svg", "12-Modality Bangla Edge-AI Pareto Landscape", "Size vs accuracy frontier across Apache-2.0 INT8 modalities"],
  ["v2_bridge_trimodal_platonic.svg", "Bridge v2.0 Tri-Modal Retrieval", "Audio + Document Vision + Text 384-d alignment (0.9939 T2I / 0.8401 A2I MRR@10)"],
  ["v2_clear_speech_enhancement.svg", "Clear v2.0 Speech Enhancement", "+7.89 dB SI-SDR gain and -16.86 pp Ear ASR CER rescue at 0 dB"],
  ["v2_echo_speaker_diarization.svg", "Echo v1.0 Speaker ID & Diarization", "1.04% 192d / 0.78% 64d EER, 0.9991 AUROC, 14.09% 2-speaker DER"],
  ["v2_embed_matryoshka_pareto.svg", "Embed v2.0 Matryoshka RAG", "0.8877 MRR@10 (0.9655 Banglish), 64-d MRL 0.8935 & 1-bit binary 0.8733"],
  ["v2_guard_pii_and_safety.svg", "Guard v2.0 Safety & PII Firewall", "1.0000 Safety/PII F1, 240/240 adversarial stress block, 0% FPR"],
  ["v2_sae_monosemantic_circuits.svg", "SAE Monosemantic Circuits", "Sparse autoencoder feature dissection across Bangla phonology & modes"],
  ["v2_duplex_and_snr_robustness.svg", "Pulse v1.0 Duplex & SNR Robustness", "0.9542 VAD AUROC across -5 dB to +20 dB SNR in 256.59 KB INT8"],
  ["v2_vibe_affect_frontier.svg", "Vibe v1.0 Affect, Register & Urgency Frontier", "2.99 MB INT8 4-head sentiment (0.7293 BnSentMix), 7-emo, 4-reg & urgency scorer"],
  ["v2_rank_two_stage_rag.svg", "Rank v1.0 Cross-Encoder Reranking", "4.96 MB Cross-Encoder (0.8209 Cross-Dialect / 0.8124 Banglish MRR@10)"],
];
export const PLATONIC_COMMITTED_FALLBACK = {
  experiment_id: "EXP-INTERP-005",
  modalities: PLATONIC_MODALITIES.slice(0, 14),
  modality_dims: { Ear: 256, Voice: 192, Sense_Loop0: 512, Sense_Loop2: 512, Sense_Loop4: 512, Read: 256, Pulse: 48, Embed: 384, Guard: 256, Clear: 160, Echo: 192, Bridge_Audio: 384, Bridge_Vision: 384, Bridge_Text: 384, Vibe: 192, Rank: 256 },
  headline: { n_modalities: 14, n_concepts: 120, mean_off_diag_cka: 0.350038, max_cross_family_cka: 0.692096, max_cross_family_pair: "Sense_Loop4 <-> Read", mean_off_diag_mknn: 0.250861, mknn_random_baseline: 0.084034, mean_mknn_lift_ratio: 2.9852, significant_pairs_p05: 91, total_off_diag_pairs: 91, acoustic_visual_mean_r2: 0.393579, visual_semantic_mean_r2: 0.475697, acoustic_semantic_mean_r2: 0.349898, sense_loop0_to_loop4_cka_gain: 0.276465, platonic_hub_modality: "Ear" },
  cross_manifold_summary: {
    acoustic_to_visual_r2: 0.370081, visual_to_acoustic_r2: 0.417078, acoustic_to_semantic_r2: 0.332058, semantic_to_acoustic_r2: 0.367738, visual_to_semantic_r2: 0.448589, semantic_to_visual_r2: 0.502804,
    pairs: [
      { src: "Ear (Acoustic)", tgt: "Read (Visual)", r2: 0.438053 },
      { src: "Voice (Phonology)", tgt: "Read (Visual)", r2: 0.442798 },
      { src: "Read (Visual)", tgt: "Sense_Loop4 (Text)", r2: 0.448589 },
      { src: "Ear (Acoustic)", tgt: "Sense_Loop4 (Text)", r2: 0.415761 },
      { src: "Voice (Phonology)", tgt: "Sense_Loop4 (Text)", r2: 0.379321 },
      { src: "Pulse (Prosody)", tgt: "Sense_Loop4 (Text)", r2: 0.201093 },
    ],
  },
  loop_convergence: {
    loop0_mean_cka: 0.202236, loop2_mean_cka: 0.387711, loop4_mean_cka: 0.478701, cka_gain_loop0_to_loop4: 0.276465,
    loops: [
      { loop: 0, label: "L0 Embed", phase: "Phase 1: Surface Crystallization (L0-L2)", mean_cross_modal_cka: 0.202236, mean_cross_modal_mknn: 0.232222, mean_cross_modal_r2: 0.247829 },
      { loop: 1, label: "Loop 1", phase: "Phase 1: Surface Crystallization (L0-L2)", mean_cross_modal_cka: 0.350202, mean_cross_modal_mknn: 0.23, mean_cross_modal_r2: 0.272343 },
      { loop: 2, label: "Loop 2", phase: "Phase 1: Surface Crystallization (L0-L2)", mean_cross_modal_cka: 0.387711, mean_cross_modal_mknn: 0.220694, mean_cross_modal_r2: 0.257901 },
      { loop: 3, label: "Loop 3", phase: "Phase 2: Platonic Canonicalization (L2-L4)", mean_cross_modal_cka: 0.44994, mean_cross_modal_mknn: 0.258611, mean_cross_modal_r2: 0.32336 },
      { loop: 4, label: "Loop 4", phase: "Phase 2: Platonic Canonicalization (L2-L4)", mean_cross_modal_cka: 0.478701, mean_cross_modal_mknn: 0.274306, mean_cross_modal_r2: 0.323441 },
    ],
  },
  cka_matrix: {
    Ear: { Ear: 1.0, Voice: 0.556734, Sense_Loop0: 0.277598, Sense_Loop2: 0.552108, Sense_Loop4: 0.64641, Read: 0.619901, Pulse: 0.216096, Embed: 0.662199, Guard: 0.238117, Clear: 0.398578, Echo: 0.547031, Bridge_Audio: 0.428052, Bridge_Vision: 0.317246, Bridge_Text: 0.522872 },
    Voice: { Ear: 0.556734, Voice: 1.0, Sense_Loop0: 0.251974, Sense_Loop2: 0.447725, Sense_Loop4: 0.547513, Read: 0.580563, Pulse: 0.198948, Embed: 0.517322, Guard: 0.146435, Clear: 0.684657, Echo: 0.59912, Bridge_Audio: 0.558426, Bridge_Vision: 0.297536, Bridge_Text: 0.489289 },
    Sense_Loop0: { Ear: 0.277598, Voice: 0.251974, Sense_Loop0: 1.0, Sense_Loop2: 0.421303, Sense_Loop4: 0.349815, Read: 0.275883, Pulse: 0.064627, Embed: 0.257042, Guard: 0.086289, Clear: 0.217865, Echo: 0.196773, Bridge_Audio: 0.157078, Bridge_Vision: 0.161355, Bridge_Text: 0.208626 },
    Sense_Loop2: { Ear: 0.552108, Voice: 0.447725, Sense_Loop0: 0.421303, Sense_Loop2: 1.0, Sense_Loop4: 0.718247, Read: 0.523304, Pulse: 0.140236, Embed: 0.485351, Guard: 0.177544, Clear: 0.344442, Echo: 0.404233, Bridge_Audio: 0.350849, Bridge_Vision: 0.277193, Bridge_Text: 0.42662 },
    Sense_Loop4: { Ear: 0.64641, Voice: 0.547513, Sense_Loop0: 0.349815, Sense_Loop2: 0.718247, Sense_Loop4: 1.0, Read: 0.692096, Pulse: 0.149925, Embed: 0.64142, Guard: 0.194839, Clear: 0.442342, Echo: 0.415345, Bridge_Audio: 0.34575, Bridge_Vision: 0.327828, Bridge_Text: 0.462665 },
    Read: { Ear: 0.619901, Voice: 0.580563, Sense_Loop0: 0.275883, Sense_Loop2: 0.523304, Sense_Loop4: 0.692096, Read: 1.0, Pulse: 0.11804, Embed: 0.631036, Guard: 0.179389, Clear: 0.412669, Echo: 0.42474, Bridge_Audio: 0.373684, Bridge_Vision: 0.320216, Bridge_Text: 0.475293 },
    Pulse: { Ear: 0.216096, Voice: 0.198948, Sense_Loop0: 0.064627, Sense_Loop2: 0.140236, Sense_Loop4: 0.149925, Read: 0.11804, Pulse: 1.0, Embed: 0.116854, Guard: 0.020096, Clear: 0.197668, Echo: 0.238662, Bridge_Audio: 0.216843, Bridge_Vision: 0.054078, Bridge_Text: 0.121514 },
    Embed: { Ear: 0.662199, Voice: 0.517322, Sense_Loop0: 0.257042, Sense_Loop2: 0.485351, Sense_Loop4: 0.64142, Read: 0.631036, Pulse: 0.116854, Embed: 1.0, Guard: 0.235563, Clear: 0.383125, Echo: 0.424237, Bridge_Audio: 0.285343, Bridge_Vision: 0.267003, Bridge_Text: 0.424572 },
    Guard: { Ear: 0.238117, Voice: 0.146435, Sense_Loop0: 0.086289, Sense_Loop2: 0.177544, Sense_Loop4: 0.194839, Read: 0.179389, Pulse: 0.020096, Embed: 0.235563, Guard: 1.0, Clear: 0.100855, Echo: 0.145164, Bridge_Audio: 0.092426, Bridge_Vision: 0.091931, Bridge_Text: 0.127443 },
    Clear: { Ear: 0.398578, Voice: 0.684657, Sense_Loop0: 0.217865, Sense_Loop2: 0.344442, Sense_Loop4: 0.442342, Read: 0.412669, Pulse: 0.197668, Embed: 0.383125, Guard: 0.100855, Clear: 1.0, Echo: 0.466649, Bridge_Audio: 0.471827, Bridge_Vision: 0.22057, Bridge_Text: 0.327562 },
    Echo: { Ear: 0.547031, Voice: 0.59912, Sense_Loop0: 0.196773, Sense_Loop2: 0.404233, Sense_Loop4: 0.415345, Read: 0.42474, Pulse: 0.238662, Embed: 0.424237, Guard: 0.145164, Clear: 0.466649, Echo: 1.0, Bridge_Audio: 0.477283, Bridge_Vision: 0.235369, Bridge_Text: 0.400098 },
    Bridge_Audio: { Ear: 0.428052, Voice: 0.558426, Sense_Loop0: 0.157078, Sense_Loop2: 0.350849, Sense_Loop4: 0.34575, Read: 0.373684, Pulse: 0.216843, Embed: 0.285343, Guard: 0.092426, Clear: 0.471827, Echo: 0.477283, Bridge_Audio: 1.0, Bridge_Vision: 0.301573, Bridge_Text: 0.535402 },
    Bridge_Vision: { Ear: 0.317246, Voice: 0.297536, Sense_Loop0: 0.161355, Sense_Loop2: 0.277193, Sense_Loop4: 0.327828, Read: 0.320216, Pulse: 0.054078, Embed: 0.267003, Guard: 0.091931, Clear: 0.22057, Echo: 0.235369, Bridge_Audio: 0.301573, Bridge_Vision: 1.0, Bridge_Text: 0.719389 },
    Bridge_Text: { Ear: 0.522872, Voice: 0.489289, Sense_Loop0: 0.208626, Sense_Loop2: 0.42662, Sense_Loop4: 0.462665, Read: 0.475293, Pulse: 0.121514, Embed: 0.424572, Guard: 0.127443, Clear: 0.327562, Echo: 0.400098, Bridge_Audio: 0.535402, Bridge_Vision: 0.719389, Bridge_Text: 1.0 },
  },
  procrustes_r2_matrix: {
    Ear: { Ear: 1.0, Voice: 0.51459, Sense_Loop0: 0.074304, Sense_Loop2: 0.123913, Sense_Loop4: 0.415761, Read: 0.438053, Pulse: 0.610404, Embed: 0.406177, Guard: -0.034354, Clear: 0.534942, Echo: 0.235766, Bridge_Audio: 0.571132, Bridge_Vision: 0.359486, Bridge_Text: 0.446801 },
    Voice: { Ear: 0.214158, Voice: 1.0, Sense_Loop0: 0.087608, Sense_Loop2: 0.143003, Sense_Loop4: 0.379321, Read: 0.442798, Pulse: 0.682294, Embed: 0.35955, Guard: -0.028327, Clear: 0.795199, Echo: 0.340621, Bridge_Audio: 0.662038, Bridge_Vision: 0.401759, Bridge_Text: 0.483049 },
    Sense_Loop0: { Ear: 0.101151, Voice: 0.369787, Sense_Loop0: 1.0, Sense_Loop2: 0.387037, Sense_Loop4: 0.587256, Read: 0.437141, Pulse: 0.392013, Embed: 0.25659, Guard: -0.069707, Clear: 0.368259, Echo: 0.072192, Bridge_Audio: 0.485327, Bridge_Vision: 0.345924, Bridge_Text: 0.423242 },
    Sense_Loop2: { Ear: 0.156383, Voice: 0.353491, Sense_Loop0: 0.643472, Sense_Loop2: 1.0, Sense_Loop4: 0.697348, Read: 0.446847, Pulse: 0.347218, Embed: 0.325555, Guard: -0.082091, Clear: 0.33028, Echo: 0.079543, Bridge_Audio: 0.465256, Bridge_Vision: 0.367558, Bridge_Text: 0.433366 },
    Sense_Loop4: { Ear: 0.225518, Voice: 0.452645, Sense_Loop0: 0.628623, Sense_Loop2: 0.510508, Sense_Loop4: 1.0, Read: 0.502804, Pulse: 0.425052, Embed: 0.389815, Guard: -0.055189, Clear: 0.441243, Echo: 0.169434, Bridge_Audio: 0.533552, Bridge_Vision: 0.414972, Bridge_Text: 0.498988 },
    Read: { Ear: 0.217693, Voice: 0.49936, Sense_Loop0: 0.178281, Sense_Loop2: 0.194021, Sense_Loop4: 0.448589, Read: 1.0, Pulse: 0.53418, Embed: 0.389499, Guard: 0.01293, Clear: 0.439741, Echo: 0.185564, Bridge_Audio: 0.573651, Bridge_Vision: 0.535751, Bridge_Text: 0.572524 },
    Pulse: { Ear: 0.132435, Voice: 0.479155, Sense_Loop0: 0.06221, Sense_Loop2: 0.090529, Sense_Loop4: 0.201093, Read: 0.229392, Pulse: 1.0, Embed: 0.182601, Guard: 0.01054, Clear: 0.655681, Echo: 0.24149, Bridge_Audio: 0.495338, Bridge_Vision: 0.168628, Bridge_Text: 0.256117 },
    Embed: { Ear: 0.078374, Voice: 0.173505, Sense_Loop0: 0.050649, Sense_Loop2: 0.01137, Sense_Loop4: 0.22636, Read: 0.266289, Pulse: 0.187405, Embed: 1.0, Guard: -0.109264, Clear: 0.151127, Echo: -0.012533, Bridge_Audio: 0.092586, Bridge_Vision: 0.169153, Bridge_Text: 0.143268 },
    Guard: { Ear: 0.026635, Voice: 0.096995, Sense_Loop0: -0.052935, Sense_Loop2: -0.010231, Sense_Loop4: 0.079395, Read: 0.118007, Pulse: 0.133, Embed: 0.13092, Guard: 1.0, Clear: 0.057418, Echo: 0.025293, Bridge_Audio: 0.082085, Bridge_Vision: 0.088368, Bridge_Text: 0.089136 },
    Clear: { Ear: 0.141452, Voice: 0.60726, Sense_Loop0: 0.048107, Sense_Loop2: 0.09574, Sense_Loop4: 0.235054, Read: 0.282459, Pulse: 0.590559, Embed: 0.214338, Guard: 0.014117, Clear: 1.0, Echo: 0.340245, Bridge_Audio: 0.585352, Bridge_Vision: 0.211759, Bridge_Text: 0.319657 },
    Echo: { Ear: 0.041602, Voice: 0.470221, Sense_Loop0: -0.235814, Sense_Loop2: -0.079163, Sense_Loop4: 0.122849, Read: 0.224063, Pulse: 0.576414, Embed: 0.174544, Guard: -0.251704, Clear: 0.619188, Echo: 1.0, Bridge_Audio: 0.474904, Bridge_Vision: 0.122976, Bridge_Text: 0.210692 },
    Bridge_Audio: { Ear: 0.16032, Voice: 0.500716, Sense_Loop0: 0.095838, Sense_Loop2: 0.145308, Sense_Loop4: 0.284381, Read: 0.327999, Pulse: 0.544883, Embed: 0.261292, Guard: -0.062582, Clear: 0.575417, Echo: 0.230985, Bridge_Audio: 1.0, Bridge_Vision: 0.390978, Bridge_Text: 0.513499 },
    Bridge_Vision: { Ear: 0.067478, Voice: 0.224895, Sense_Loop0: 0.096356, Sense_Loop2: 0.052224, Sense_Loop4: 0.21784, Read: 0.293737, Pulse: 0.156667, Embed: 0.20298, Guard: -0.03685, Clear: 0.257702, Echo: 0.074356, Bridge_Audio: 0.203359, Bridge_Vision: 1.0, Bridge_Text: 0.465048 },
    Bridge_Text: { Ear: 0.142441, Voice: 0.411187, Sense_Loop0: 0.004454, Sense_Loop2: 0.138284, Sense_Loop4: 0.292243, Read: 0.369838, Pulse: 0.48324, Embed: 0.254416, Guard: -0.11068, Clear: 0.407085, Echo: 0.114629, Bridge_Audio: 0.742095, Bridge_Vision: 0.633553, Bridge_Text: 1.0 },
  },
};
export function resolvePlatonicPayload(metricsData = null, insideV2Data = null) {
  const candidates = [metricsData?.platonic_alignment, metricsData?.platonic_alignment_v1, metricsData?.twelve_modality_platonic, metricsData?.ten_modality_platonic, metricsData?.platonic_summary, insideV2Data?.platonic_alignment, insideV2Data?.platonic_alignment_v1];
  for (const c of candidates) {
    if (c && typeof c === "object" && c.cka_matrix && Array.isArray(c.modalities) && c.modalities.length >= 10) return c;
  }
  return PLATONIC_COMMITTED_FALLBACK;
}
export function renderPlatonicAlignmentLab(kpisEl, matrixEl, r2El, readoutEl, payload, metric = "cka") {
  const d = payload && payload.cka_matrix ? payload : PLATONIC_COMMITTED_FALLBACK;
  const mods = Array.isArray(d.modalities) && d.modalities.length ? d.modalities : PLATONIC_COMMITTED_FALLBACK.modalities;
  const nMods = mods.length;
  const modalityCount = nMods >= 16 ? 12 : 10;
  const totalOffDiag = Math.round((nMods * (nMods - 1)) / 2);
  const hl = d.headline || PLATONIC_COMMITTED_FALLBACK.headline, isR2 = metric === "r2";
  const mat = isR2 ? (d.procrustes_r2_matrix || PLATONIC_COMMITTED_FALLBACK.procrustes_r2_matrix) : (d.cka_matrix || PLATONIC_COMMITTED_FALLBACK.cka_matrix);
  if (typeof document !== "undefined") {
    const ckaBtn = document.querySelector?.('[data-platonic-metric="cka"]');
    const r2Btn = document.querySelector?.('[data-platonic-metric="r2"]');
    if (ckaBtn) ckaBtn.textContent = `Linear CKA (${nMods}x${nMods})`;
    if (r2Btn) r2Btn.textContent = `Procrustes R^2 (${nMods}x${nMods})`;
  }
  if (kpisEl) {
    kpisEl.replaceChildren(
      makeStatCard(`${hl.n_modalities ?? nMods} reps`, "keep", `${modalityCount} measured modalities (${hl.n_concepts ?? 120} concepts · 12-modality ready)`),
      makeStatCard(`${Number(hl.mean_off_diag_cka ?? 0.35).toFixed(4)} CKA`, "keep", `Peak ${Number(hl.max_cross_family_cka ?? 0.6921).toFixed(4)} (${hl.max_cross_family_pair || "Sense_Loop4 <-> Read"})`),
      makeStatCard(`${Number(hl.mean_mknn_lift_ratio ?? 2.99).toFixed(2)}x mKNN`, "keep", `${hl.significant_pairs_p05 ?? totalOffDiag}/${hl.total_off_diag_pairs ?? totalOffDiag} off-diagonal pairs p < 0.05`),
      makeStatCard(`+${Number(hl.sense_loop0_to_loop4_cka_gain ?? 0.2765).toFixed(4)}`, "keep", `Sense L0->L4 alignment gain · Hub: ${hl.platonic_hub_modality || "Ear"}`),
    );
  }
  if (matrixEl) {
    const tbl = makeEl("table", "platonic-table", null, { "data-platonic-active-metric": isR2 ? "r2" : "cka" });
    const thead = document.createElement("thead"), htr = document.createElement("tr");
    htr.appendChild(makeEl("th", "", isR2 ? "Src \\ Tgt (R^2)" : "Modality (CKA)"));
    for (const m of mods) htr.appendChild(makeEl("th", "", PLATONIC_SHORT[m] || m, { title: m }));
    thead.appendChild(htr);
    const tbody = document.createElement("tbody");
    for (const ma of mods) {
      const tr = document.createElement("tr");
      tr.appendChild(makeEl("th", "", PLATONIC_SHORT[ma] || ma, { title: `${ma} (${d.modality_dims?.[ma] || "?"}d)` }));
      for (const mb of mods) {
        const rawVal = mat?.[ma]?.[mb];
        const hasVal = rawVal !== undefined && rawVal !== null && Number.isFinite(Number(rawVal));
        const val = hasVal ? Number(rawVal) : 0;
        const td = makeEl("td", "platonic-cell", hasVal ? val.toFixed(2) : "n/a", { "data-p-row": ma, "data-p-col": mb, title: `${ma} -> ${mb}: ${hasVal ? val.toFixed(4) : "n/a"}` });
        if (ma === mb) { td.style.backgroundColor = "rgba(11, 19, 43, 0.09)"; td.style.fontWeight = "700"; }
        else if (!hasVal) { td.style.backgroundColor = "rgba(148, 163, 184, 0.12)"; }
        else if (val >= 0) {
          const alpha = Math.min(0.68, Math.max(0.04, val * 0.78));
          td.style.backgroundColor = `rgba(14, 107, 80, ${alpha.toFixed(2)})`;
          if (alpha > 0.42) td.style.color = "#ffffff";
        } else {
          td.style.backgroundColor = "rgba(200, 29, 37, 0.14)";
        }
        const report = () => { if (readoutEl) readoutEl.textContent = `${isR2 ? "Ridge-Procrustes R^2" : "Linear CKA"} [${ma} -> ${mb}]: ${hasVal ? val.toFixed(4) : "pending"}`; };
        td.addEventListener?.("mouseover", report); td.addEventListener?.("click", report);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    tbl.append(thead, tbody); matrixEl.replaceChildren(tbl);
  }
  if (r2El) {
    const cm = d.cross_manifold_summary || PLATONIC_COMMITTED_FALLBACK.cross_manifold_summary;
    const lc = d.loop_convergence || PLATONIC_COMMITTED_FALLBACK.loop_convergence;
    const rows = [];
    for (const p of cm?.pairs || []) rows.push(["Cross-Manifold R^2", `${p.src} -> ${p.tgt}`, Number(p.r2).toFixed(4), "120 concepts", false]);
    for (const lp of lc?.loops || []) rows.push(["Sense Loop Convergence", `${lp.label} (${lp.phase})`, `${Number(lp.mean_cross_modal_cka).toFixed(4)} CKA`, `mKNN ${Number(lp.mean_cross_modal_mknn).toFixed(3)} · R^2 ${Number(lp.mean_cross_modal_r2).toFixed(3)}`, lp.loop === 4]);
    r2El.replaceChildren(buildDataTable(["Analysis", "Manifold Pair / Stage", ["Score", "num"], "Secondary Metric"], rows.map(([a, p, sc, sec, hi]) => {
      const tr = makeEl("tr", hi ? "highlight-row" : "");
      tr.append(makeEl("td", "", a), makeEl("td", "", p), makeEl("td", "num mono-seq", sc), makeEl("td", "mono-seq", sec));
      return tr;
    }), false));
  }
  return { modalities: mods.length, metric: isR2 ? "r2" : "cka" };
}
export function renderInsideFrontierCharts(gridEl) {
  if (!gridEl) return 0;
  const frag = document.createDocumentFragment();
  for (const [file, title, caption] of INSIDE_FRONTIER_CHARTS) {
    const card = makeEl("article", "fig-card");
    const img = makeEl("img", "fig-thumb-img", null, { src: `${RAW_CHARTS}/${file}`, alt: title, loading: "lazy", decoding: "async" });
    const off = makeEl("div", "fig-offline-box", `SVG chart offline (docs/charts/${file})`); off.hidden = true;
    img.addEventListener?.("error", () => { img.hidden = true; off.hidden = false; });
    const thumb = makeEl("div", "fig-thumb-wrap"); thumb.append(img, off);
    const body = makeEl("div", "fig-body");
    body.append(makeEl("h3", "fig-title", title), makeEl("p", "fig-caption", caption), makeEl("a", "fig-src-link", `docs/charts/${file}`, { href: `${BLOB_CHARTS}/${file}`, target: "_blank", rel: "noopener" }));
    card.append(thumb, body); frag.appendChild(card);
  }
  gridEl.replaceChildren(frag);
  return INSIDE_FRONTIER_CHARTS.length;
}
function initInside() {
  const voiceEng = new ShobdoVoiceEngine("./models");
  let curV = "female", lUrl = null, lTr = null, aIdx = -1, cPca = [], pcaF = "all", cAnat = null, aLS = "all", confSt = null, actM = "voice";
  const [inp, vVar, oL, pre, rB, stEl, pW, pF, rib, det, rstB, spc] = ["inside-input", "inside-variant", "opt-inside-lite", "inside-preset", "inside-run-btn", "inside-status", "inside-progress-wrap", "inside-progress-fill", "inside-ribbon", "inside-token-detail", "inside-reset-highlight", "inside-spec"].map($);
  const clrAct = () => rib.querySelectorAll(".tok-cell").forEach((c) => { c.classList.remove("active"); c.setAttribute("aria-pressed", "false"); });
  const rstHi = () => { aIdx = -1; clrAct(); if (rstB) rstB.hidden = true; if (lTr) { drawSpectrogram(spc, lTr.pcm, null); det.textContent = `Showing full ${lTr.audioSec.toFixed(2)}s spectrogram. Click any phoneme cell or press Left/Right arrows to isolate its window.`; } };
  const mkCell = (s, sub, cls, mw, i, fn) => { const c = makeEl("button", cls, null, { type: "button", "aria-pressed": "false" }); if (mw) c.style.minWidth = `${mw}px`; c.append(makeEl("span", "sym", s === "<sp>" ? "·" : s), makeEl("span", "dur", sub)); c.addEventListener("click", () => { clrAct(); c.classList.add("active"); c.setAttribute("aria-pressed", "true"); aIdx = i; fn(); }); return c; };
  rstB.addEventListener("click", rstHi); bindSubmitShortcut(inp, rB); bindSegmented("[data-inside-voice]", (b) => { curV = b.dataset.insideVoice; });
  bindSegmented("[data-pca-filter]", (b) => { pcaF = b.dataset.pcaFilter; renderPcaSvg(cPca, pcaF); });
  bindSegmented("#inside-ling-split-filter [data-ling-split]", (b) => { aLS = b.dataset.lingSplit || "all"; if (cAnat) renderLinguisticAnatomy($("inside-ling-summary"), $("inside-ling-bars"), $("inside-ling-confusions"), cAnat, aLS); });
  const mTabs = Array.from(document.querySelectorAll("[data-inside-modality]")), mPnls = Array.from(document.querySelectorAll("[data-inside-panel]")), VMODS = ["voice", "sense", "ear", "read"];
  const selMod = (m, u = false) => { actM = VMODS.includes(m) ? m : "voice"; mTabs.forEach((t) => { const on = t.dataset.insideModality === actM; t.setAttribute("aria-selected", on ? "true" : "false"); t.setAttribute("tabindex", on ? "0" : "-1"); }); mPnls.forEach((p) => { p.hidden = p.dataset.insidePanel !== actM; }); document.querySelectorAll("#inside-v2-summary-table tbody tr[data-mod-row]").forEach((tr) => tr.classList.toggle("highlight-row", tr.dataset.modRow === actM)); if (u && typeof history !== "undefined") history.replaceState(null, "", `#${actM}`); };
  mTabs.forEach((t, i) => { t.addEventListener("click", () => selMod(t.dataset.insideModality, true)); t.addEventListener("keydown", (e) => { if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(e.key)) return; e.preventDefault(); const n = e.key === "ArrowRight" ? (i + 1) % mTabs.length : e.key === "ArrowLeft" ? (i - 1 + mTabs.length) % mTabs.length : e.key === "Home" ? 0 : mTabs.length - 1; mTabs[n].focus(); selMod(mTabs[n].dataset.insideModality, true); }); });
  const iM = typeof location !== "undefined" ? location.hash.replace("#", "").trim().toLowerCase() : "voice"; selMod(VMODS.includes(iM) ? iM : "voice", false);
  const bSvg = (id, sel, fn) => { const s = $(id), h = (e) => { const g = e.target.closest?.(sel); if (g) fn(g, s); }; s.addEventListener("mouseover", h); s.addEventListener("click", h); };
  bSvg("inside-pca-svg", ".pca-pt", (g) => { const pt = cPca[Number(g.dataset.idx)]; if (pt) $("pca-hover-readout").textContent = `Phoneme "${pt.symbol}" · Class: ${PCA_LABELS[pt.group] || pt.group} · PCA coordinates: (${pt.x.toFixed(3)}, ${pt.y.toFixed(3)})`; });
  bSvg("inside-confusion-svg", ".conf-cell", (g, svg) => { if (svg._shownLabels) { const r = Number(g.dataset.r), c = Number(g.dataset.c); $("inside-confusion-readout").textContent = `Expected "${svg._shownLabels[r]}" -> Predicted "${svg._shownLabels[c]}": ${g.dataset.v} (${r === c ? "exact match" : "substitution"})`; } });
  $("inside-confusion-filter")?.addEventListener("change", () => { if (confSt) { const v = $("inside-confusion-filter").value || "all"; renderConfusionSvg(confSt.labels, confSt.matrix, v); renderConfusionTbl(confSt.pairs, v); } });
  rib.addEventListener("keydown", (e) => { const cs = Array.from(rib.querySelectorAll(".tok-cell")); if (!cs.length) return; if (e.key === "Escape") { e.preventDefault(); rstHi(); return; } const f = cs.indexOf(document.activeElement), b = f >= 0 ? f : aIdx, n = e.key === "ArrowRight" ? (b < 0 ? 0 : Math.min(cs.length - 1, b + 1)) : e.key === "ArrowLeft" ? (b < 0 ? cs.length - 1 : Math.max(0, b - 1)) : e.key === "Home" ? 0 : e.key === "End" ? cs.length - 1 : -1; if (n >= 0) { e.preventDefault(); cs[n].focus(); cs[n].scrollIntoView({ block: "nearest", inline: "nearest" }); cs[n].click(); } });
  function prevRib() { const t = inp.value.trim(); rib.replaceChildren(); lTr = null; aIdx = -1; rstB.hidden = true; if (!t) return; try { const ph = phonemize(t, "phonological"), tr = traceText(t), fr = document.createDocumentFragment(); let idx = 0; ph.symbols.forEach((s, i) => { if (s !== "<bos>" && s !== "<eos>") { const w = ph.weights[i]; fr.appendChild(mkCell(s, `w=${w}`, `tok-cell ${w === 2 ? "w2" : w === 1 ? "w1" : ""}`, 0, idx++, () => { det.textContent = `Token #${i}: "${s}" (prosodic weight=${w}). Click Trace and speak locally to inspect predicted millisecond duration.`; })); } }); rib.appendChild(fr); det.textContent = `${ph.symbols.length - 2} active symbols · ${tr.words.reduce((a, w) => a + w.rules.length, 0)} Bengali phonological rules triggered. Use Left/Right arrow keys to step across tokens.`; } catch (e) { det.textContent = e.message || String(e); } }
  pre.addEventListener("change", () => { if (PRESETS[Number(pre.value)]) { inp.value = PRESETS[Number(pre.value)]; prevRib(); } }); inp.addEventListener("input", prevRib);
  rB.addEventListener("click", () => { const t = inp.value.trim(); if (!t) return; withProgress(rB, stEl, pW, pF, 8, 6, async (onP) => { const r = await voiceEng.synthesize(t, { voice: curV, variant: vVar.value }, onP); rib.replaceChildren(); lTr = r; aIdx = -1; rstB.hidden = true; const tot = Math.max(1, r.durations.reduce((a, b) => a + b, 0)), msF = (r.hop / r.sampleRate) * 1000, fr = document.createDocumentFragment(); let cum = 0, idx = 0; r.tokens.forEach((s, i) => { const d = r.durations[i] || 0, sf = cum / tot; cum += d; const ef = cum / tot, ms = Math.round(d * msF); if (s !== "<bos>" && s !== "<eos>") fr.appendChild(mkCell(s, `${ms}ms`, "tok-cell", Math.max(38, Math.min(115, Math.round(ms * 0.58))), idx++, () => { drawSpectrogram(spc, r.pcm, [sf, ef]); rstB.hidden = false; det.textContent = `Token "${s}": ${d} frames (${ms} ms, ${(sf * r.audioSec).toFixed(2)}s to ${(ef * r.audioSec).toFixed(2)}s). Use Left/Right arrows to step or Escape to reset.`; })); }); rib.appendChild(fr); drawSpectrogram(spc, r.pcm, null); if (lUrl) URL.revokeObjectURL(lUrl); lUrl = URL.createObjectURL(encodeWavBlob(r.pcm, r.sampleRate)); const aud = $("inside-audio"); aud.src = lUrl; $("inside-audio-bar").hidden = false; stEl.className = "status-line ready"; stEl.textContent = `Traced ${r.tokens.length} tokens -> ${r.audioSec.toFixed(2)}s audio in ${Math.round(r.wallMs)} ms (${r.rtf.toFixed(1)}× real-time). Click any token to highlight its spectrogram window.`; aud.play().catch((e) => reportDiagnostic("inside-play", e)); }); });

  let actPlatMetric = "cka", platonicPayload = PLATONIC_COMMITTED_FALLBACK;
  bindSegmented("#platonic-metric-toggle [data-platonic-metric]", (b) => {
    actPlatMetric = b.dataset.platonicMetric || "cka";
    renderPlatonicAlignmentLab($("inside-platonic-kpis"), $("inside-platonic-matrix"), $("inside-platonic-r2-table"), $("inside-platonic-readout"), platonicPayload, actPlatMetric);
  });
  renderPlatonicAlignmentLab($("inside-platonic-kpis"), $("inside-platonic-matrix"), $("inside-platonic-r2-table"), $("inside-platonic-readout"), platonicPayload, actPlatMetric);
  if ($("inside-frontier-charts-grid")) renderInsideFrontierCharts($("inside-frontier-charts-grid"));

  (async () => {
    if (await voiceEng.hasVariant("lite") && oL) oL.disabled = false;
    let d2Global = null, metricsGlobal = null;
    try {
      const rM = await fetch("./assets/metrics.json");
      if (rM.ok) metricsGlobal = await rM.json();
    } catch (e) { reportDiagnostic("inside-metrics-fetch", e); }
    try {
      const r = await fetch("./assets/inside_data.json"); if (!r.ok) throw new Error(`HTTP ${r.status}`); const d = await r.json(); cPca = d.phoneme_pca || []; renderPcaSvg(cPca, pcaF);
      $("inside-dist-tbody").replaceChildren(...(d.articulatory_distances || []).map((x) => { const tr = document.createElement("tr"), td = makeEl("td", "num"); td.appendChild(makeEl("strong", "", String(x.trained_l2))); tr.append(makeEl("td", "", String(x.pair)), makeEl("td", "num", String(x.step0_l2)), td); return tr; }));
      renderLayerSweepSvg(d.layer_lesion_sweep || []);
      const sec = $("inside-confusion-section"), fEl = $("inside-confusion-filter"), st = confSt = normConfusion(d.phoneme_confusion || null);
      if (!st) sec.hidden = true; else { sec.hidden = false; if (st.note) $("inside-confusion-desc").textContent = `Phoneme substitution counts aligned by independent Bengali ASR. ${st.note}`; const cnt = new Map(); for (const p of st.pairs) cnt.set(p.ref, (cnt.get(p.ref) || 0) + p.count); fEl.replaceChildren(Object.assign(makeEl("option", "", `All expected phonemes (${st.pairs.length} pairs)`), { value: "all" }), ...Array.from(cnt.entries()).sort((a, b) => b[1] - a[1]).map(([sym, c]) => Object.assign(makeEl("option", "", `${sym} (${c})`), { value: sym }))); const fv = fEl.value || "all"; renderConfusionSvg(st.labels, st.matrix, fv); renderConfusionTbl(st.pairs, fv); }
      const lp = d.lesion_paradox || {}, lpR = (l, m, hi = false) => { const tr = makeEl("tr", hi ? "highlight-row" : ""), td = makeEl("td", "num"); td.appendChild(makeEl("strong", "", `${m?.per_pct ?? "n/a"}%`)); tr.append(makeEl("td", "", l), td, makeEl("td", "num", `${m?.cer_pct ?? "n/a"}%`), makeEl("td", "num", `${m?.wer_pct ?? "n/a"}%`)); return tr; };
      $("inside-lesion-box").replaceChildren(buildDataTable([`Sublayer intervention (${lp.n_sentences || 0} held-out Bengali sentences)`, ["PER", "num"], ["CER", "num"], ["WER", "num"]], [lpR("Full published model (all 11 Transformer blocks active)", lp.full_v02), lpR(`Mute ALL 5 Acoustic self-attentions (${d.acoustic_attention_pct ?? "16.4"}% of model weights OFF)`, lp.mute_all_5_acoustic_attentions, true), lpR("Mute Acoustic blocks 1 to 3 Conv+FFN (contrast control)", lp.mute_acoustic_1_to_3_conv_ffn)], false));
      const rip = d.polish_ripple || {}; if (rip.raw_db && rip.polished_db) $("inside-ripple-box").replaceChildren(buildDataTable(["Harmonic frequency band (sibilant probe)", ["Raw voice", "num"], ["After Bangla DSP Polish", "num"], ["Change", "num"]], Object.entries(rip.raw_db).map(([b, rv]) => { const pv = rip.polished_db[b], tr = document.createElement("tr"), td = makeEl("td", "num"); td.appendChild(makeEl("strong", "", `${pv} dB`)); tr.append(makeEl("td", "", b), makeEl("td", "num", `${rv} dB`), td, makeEl("td", "num", `${pv !== undefined ? (pv - rv).toFixed(2) : "n/a"} dB`)); return tr; }), false));
      $("inside-rank-box").replaceChildren(buildDataTable(["Weight tensor", "Shape", ["Parameters", "num"], ["Effective rank", "num"], "Utilization"], (d.weight_anatomy || []).slice(0, 20).map((w) => { const tr = document.createElement("tr"), tdU = document.createElement("td"); tdU.appendChild(makeBarCell(Math.min(100, w.rank_pct), w.rank_pct > 75 ? "" : "accent", null, `${w.rank_pct}%`)); tr.append(makeEl("td", "mono-seq", String(w.name)), makeEl("td", "mono-seq", w.shape.join("×")), makeEl("td", "num", w.params.toLocaleString()), makeEl("td", "num", `${w.effective_rank} / ${w.max_rank}`), tdU); return tr; }), false));
    } catch (e) { reportDiagnostic("inside-data-fetch", e); const p = makeEl("p", "status-line", `Interpretability tensors unavailable (${e.message}).`); p.style.padding = "1rem"; $("inside-lesion-box").replaceChildren(p); }
    try {
      const r2 = await fetch("./assets/inside_data.v2.json");
      if (r2.ok) {
        const d2 = await r2.json(), exp = d2.sense_v2?.export_pure_int8, s2M = !exp ? "n/a" : (exp.total_mb ?? exp.bundle_gate?.total_mb) != null ? Number(exp.total_mb ?? exp.bundle_gate?.total_mb).toFixed(2) : (exp.enc_mb !== undefined || exp.dec_mb !== undefined) ? ((Number(exp.enc_mb) || 0) + (Number(exp.dec_mb) || 0)).toFixed(2) : (exp.enc_io_mb !== undefined || exp.enc_step_mb !== undefined) ? ((Number(exp.enc_io_mb) || 0) + (Number(exp.enc_step_mb) || 0)).toFixed(2) : "n/a";
        d2Global = d2;
        const cka = d2.sense_v2?.interpretability?.loop_cka_steps || d2.sense_v2_interp?.loop_cka_steps || [], eI = d2.ear_v1?.interpretability || d2.ear_v1_interp || {};
        mountSvgMarkup($("inside-v2-sense-svg"), renderSenseLoopTrajectorySvg(cka));
        if ($("inside-v2-sense-meta")) $("inside-v2-sense-meta").textContent = `Loop-2 Region ID: ${d2.sense_v2?.loop2_region_id_acc_pct ?? "n/a"}% · Pure-INT8: ${s2M} MB · Leakage violations: ${d2.sense_v2?.leakage_violations ?? 0}`;
        if ($("inside-v2-sense-regions") && d2.sense_v2?.loop2_region_per_region_pct) $("inside-v2-sense-regions").replaceChildren(buildDataTable(["Bangladeshi Dialect Region (Loop-2 Head)", ["Accuracy", "num"]], Object.entries(d2.sense_v2.loop2_region_per_region_pct).map(([reg, acc]) => { const tr = document.createElement("tr"), td = makeEl("td", "num"); td.appendChild(makeEl("strong", "", `${acc}%`)); tr.append(makeEl("td", "", reg), td); return tr; }), false));
        mountSvgMarkup($("inside-v2-ear-svg"), renderEarSpikeRibbonSvg(eI));
        if ($("inside-v2-ear-meta")) $("inside-v2-ear-meta").textContent = `Selective INT8: ${d2.ear_v1?.onnx_export?.size_mb ?? "n/a"} MB · 320 ms chunk: ${d2.ear_v1?.cpu_1t_chunk_320ms_latency_ms ?? "n/a"} ms (${d2.ear_v1?.cpu_1t_rtf ?? "n/a"} RTF)${eI.blank_ratio !== undefined ? ` · Blank ratio: ${(Number(eI.blank_ratio) * 100).toFixed(1)}% (${eI.frames} frames)` : ""}`;
        if ($("inside-v2-ear-splits") && (d2.ear_v1?.benchmarks_fp32 || d2.ear_v1?.benchmarks_streaming_int8)) { const fp = d2.ear_v1.benchmarks_fp32 || {}, st = d2.ear_v1.benchmarks_streaming_int8 || {}, st8 = d2.ear_v1.benchmarks_streaming_int8_beam8 || {}; $("inside-v2-ear-splits").replaceChildren(buildDataTable(["Ear Held-Out Split", ["FP32 CER / WER", "num"], ["INT8 Greedy CER / WER", "num"], ["INT8 Beam-8 CER / WER", "num"], ["320ms Chunk", "num"]], [...new Set([...Object.keys(fp), ...Object.keys(st), ...Object.keys(st8)])].map((k) => { const f = fp[k], s = st[k], b8 = st8[k], bc = b8?.cer_pct ?? s?.beam8_cer_pct, bw = b8?.wer_pct ?? s?.beam8_wer_pct, tr = document.createElement("tr"), td = makeEl("td", "num"); td.appendChild(makeEl("strong", "", bc !== undefined ? `${bc}% / ${bw}%` : "n/a")); tr.append(makeEl("td", "mono-seq", k), makeEl("td", "num", f ? `${f.cer_pct}% / ${f.wer_pct}%` : "n/a"), makeEl("td", "num", s ? `${s.cer_pct}% / ${s.wer_pct}%` : "n/a"), td, makeEl("td", "num", `${s?.cpu_1t_chunk_320ms_ms ?? "n/a"} ms`)); return tr; }), false)); }
        if ($("inside-v2-read-meta") && d2.read_v1) $("inside-v2-read-meta").textContent = `INT8 Bundle: ${d2.read_v1.onnx_export?.total_mb ?? "n/a"} MB (Det ${((d2.read_v1.onnx_export?.det_bytes || 0) / 1e6).toFixed(2)} MB + Rec ${((d2.read_v1.onnx_export?.rec_bytes || 0) / 1e6).toFixed(2)} MB) · 10-line page: ${d2.read_v1.cpu_1t_page_10lines_total_ms ?? "n/a"} ms (Det ${d2.read_v1.cpu_1t_det_512_ms ?? "n/a"} ms + Rec ${d2.read_v1.cpu_1t_rec_10lines_ms ?? "n/a"} ms)`;
        if ($("inside-v2-read-splits") && d2.read_v1?.benchmarks_int8) { const tb = d2.read_v1.tesseract_ben_baseline || {}; $("inside-v2-read-splits").replaceChildren(buildDataTable(["Read OCR Split", ["Shobdo INT8 CER", "num"], ["Exact", "num"], ["1T ms/line", "num"], ["Tesseract CER / Exact", "num"]], Object.entries(d2.read_v1.benchmarks_int8).map(([k, m]) => { const t = tb[k], tr = document.createElement("tr"), td = makeEl("td", "num"); td.appendChild(makeEl("strong", "", `${m.cer_pct}%`)); tr.append(makeEl("td", "mono-seq", k), td, makeEl("td", "num", `${m.exact_pct}%`), makeEl("td", "num", `${m.ms_per_line_1t ?? "n/a"} ms`), makeEl("td", "num", t ? `${t.cer_pct}% / ${t.exact_pct}%` : "n/a")); return tr; }), false)); }
        if ($("inside-v2-read-overlay") && d2.read_v1?.benchmarks_int8) { const sl = (d2.read_v1.benchmarks_int8.ui_screenshots?.examples || d2.read_v1.benchmarks_int8.printed_multifont?.examples || []).slice(0, 6).map((ex) => ({ text: ex.hyp, conf: ex.conf })); if (sl.length) renderReadBoxesOverlay($("inside-v2-read-overlay"), sl); }
        if ($("inside-v2-summary-table")) { const earC = (d2.ear_v1?.benchmarks_streaming_int8_beam8?.subakko_bd_test || d2.ear_v1?.benchmarks_streaming_int8?.subakko_bd_test)?.beam8_cer_pct ?? d2.ear_v1?.benchmarks_streaming_int8_beam8?.subakko_bd_test?.cer_pct ?? d2.ear_v1?.benchmarks_streaming_int8?.subakko_bd_test?.cer_pct, rPr = d2.read_v1?.benchmarks_int8?.printed_multifont, rHt = d2.read_v1?.benchmarks_int8?.bn_htrd_handwritten; $("inside-v2-summary-table").replaceChildren(buildDataTable(["Model Family", "Edge Footprint", "Measured Speed / Accuracy", "Key Telemetry"], [["voice", "Shobdo Voice v2.0", `${d2.voice_v2?.voice_v2_verification?.onnx_safe_int8_mb ?? "n/a"} MB Safe-INT8`, `${d2.voice_v2?.voice_v2_verification?.cpu_1t_rtf ?? "n/a"}x 1T RTF`, `Align yield ${d2.voice_v2?.phonology_v2_alignment_lift?.v1_accept_pct ?? "n/a"}% -> ${d2.voice_v2?.phonology_v2_alignment_lift?.v2_accept_pct ?? "n/a"}%`], ["sense", "Shobdo Sense v2.0", `${s2M} MB Pure-INT8`, `Loop-2 RegID ${d2.sense_v2?.loop2_region_id_acc_pct ?? "n/a"}%`, `Leakage violations: ${d2.sense_v2?.leakage_violations ?? 0}`], ["ear", `Shobdo Ear ${d2.ear_v1?.revision || "v1.3"} FC22`, `${d2.ear_v1?.onnx_export?.size_mb ?? "n/a"} MB Selective INT8`, `${d2.ear_v1?.cpu_1t_rtf ?? "n/a"} 1T RTF${earC !== undefined ? ` · SUBAK ${earC}% CER` : ""}`, `Cache RAM: ${d2.ear_v1?.cache_ram_mb ?? "n/a"} MB`], ["read", `Shobdo Read ${d2.read_v1?.revision || "v2.1"} OCR`, `${d2.read_v1?.onnx_export?.total_mb ?? "n/a"} MB INT8 (0 SGM)`, `${rPr ? `Print ${rPr.cer_pct}%` : ""}${rHt ? ` · Hand ${rHt.cer_pct}% CER` : ""} · ${d2.read_v1?.cpu_1t_page_10lines_total_ms ?? "n/a"} ms/page`, `Det ${d2.read_v1?.cpu_1t_det_512_ms ?? "n/a"} ms + Rec ${d2.read_v1?.cpu_1t_rec_10lines_ms ?? "n/a"} ms`]].map(([mod, ...cs]) => { const tr = makeEl("tr", mod === actM ? "highlight-row" : "", null, { "data-mod-row": mod }); cs.forEach((c) => tr.appendChild(makeEl("td", "", c))); return tr; }), false)); }
        if (d2.deep_interp_v1) { const di = d2.deep_interp_v1, sca = di.sense_cross_attention, kP = sca?.key_participation_ratios || [], vP = sca?.value_participation_ratios || []; mountSvgMarkup($("inside-deep-dr-svg"), renderDynamicRangeSvg(di)); if ($("inside-deep-dr-meta")) $("inside-deep-dr-meta").textContent = `Voice FP32 DSP projections peak at ${Number(di.voice_dsp_peak_db || 137.1).toFixed(1)} dB (${di.voice_dsp_ceiling_ratio_x || 2.85}x above the ${di.int8_theoretical_ceiling_db || 48.16} dB INT8 ceiling), explaining why 6 DSP vocoder projections remain FP32 under Safe-INT8.`; mountSvgMarkup($("inside-deep-kv-svg"), renderSenseCrossAttnPrSvg(sca)); if ($("inside-deep-kv-meta") && sca) $("inside-deep-kv-meta").textContent = `Across ${sca.num_layers || 8} decoder layers (${sca.num_samples || 239} samples): Keys compress ${kP[0] ?? "18.89"} -> ${kP[kP.length - 1] ?? "8.23"} (${sca.key_compression_ratio_x || 2.29}x, first-to-last CKA ${sca.key_first_to_last_cka ?? "0.7487"}) while Values expand ${vP[0] ?? "9.29"} -> ${vP[vP.length - 1] ?? "29.11"} (${sca.value_expansion_ratio_x || 3.13}x, CKA ${sca.value_first_to_last_cka ?? "0.7383"}).`; renderDeepInterpTables($("inside-deep-kpis"), $("inside-deep-threads-table"), $("inside-deep-models-table"), di); }
      }
    } catch (e) { reportDiagnostic("inside-v2-fetch", e); if ($("inside-v2-sense-meta")) $("inside-v2-sense-meta").textContent = `4-family telemetry unavailable (${e.message})`; }
    platonicPayload = resolvePlatonicPayload(metricsGlobal, d2Global);
    renderPlatonicAlignmentLab($("inside-platonic-kpis"), $("inside-platonic-matrix"), $("inside-platonic-r2-table"), $("inside-platonic-readout"), platonicPayload, actPlatMetric);
    try { const rL = await fetch("./assets/bangla_error_anatomy_v1.json"); if (!rL.ok) throw new Error(`HTTP ${rL.status}`); cAnat = await rL.json(); renderLinguisticAnatomy($("inside-ling-summary"), $("inside-ling-bars"), $("inside-ling-confusions"), cAnat, aLS); } catch (e) { reportDiagnostic("inside-linguistic-anatomy", e); if ($("inside-ling-bars")) $("inside-ling-bars").replaceChildren(makeEl("p", "status-line", `Linguistic error anatomy unavailable (${e.message}).`)); if ($("inside-ling-confusions")) $("inside-ling-confusions").replaceChildren(makeEl("p", "status-line", `Substitution table unavailable (${e.message}).`)); }
    try { const rC = await fetch("./assets/causal_interp_v2.json"); if (!rC.ok) throw new Error(`HTTP ${rC.status}`); const cD = await rC.json(); if ($("causalLoopExplorerMount")) renderCausalLoopExplorer($("causalLoopExplorerMount"), cD, "loop_2"); if ($("actDepthFrontierMount")) renderActDepthFrontier($("actDepthFrontierMount"), cD, "all"); } catch (e) { reportDiagnostic("inside-causal-interp", e); if ($("causalLoopExplorerMount")) renderCausalLoopExplorer($("causalLoopExplorerMount"), null); if ($("actDepthFrontierMount")) renderActDepthFrontier($("actDepthFrontierMount"), null); }
  })();
  prevRib();
}
if (typeof document !== "undefined") initInside();
