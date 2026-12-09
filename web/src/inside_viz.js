/**
 * 4-Model Inside X-Ray Lab v2 renderers (Voice, Sense Loop-2 trajectory, Ear CTC spikes, Read OCR boxes).
 * Uses strict DOM textContent/SVG attribute escaping (zero raw innerHTML on dynamic text).
 * License: Apache-2.0
 */

import { esc, svgEl, svgTxt, svgTitle, svgGridX, svgGridY, svgLegend } from "./shared.js";

export function renderSenseLoopTrajectorySvg(steps) {
  if (!steps || !steps.length) return "<p>No loop trajectory telemetry loaded.</p>";
  const w = 420, h = 140, pad = 28;
  const pts = steps.map((s, i) => {
    const x = pad + (i / Math.max(steps.length - 1, 1)) * (w - 2 * pad);
    const y = h - pad - Math.max(0, Math.min(1, Number(s.linear_cka || 0))) * (h - 2 * pad);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Sense encoder per-loop linear CKA trajectory">` +
    `<polyline fill="none" stroke="#10b981" stroke-width="2.5" points="${pts.join(" ")}" />` +
    steps.map((s, i) => {
      const [x, y] = pts[i].split(",");
      return `<circle cx="${x}" cy="${y}" r="4" fill="#0b132b" /><text x="${x}" y="${h - 8}" text-anchor="middle" font-size="10">L${esc(s.from_loop)}-${esc(s.to_loop)}</text>`;
    }).join("") +
    `</svg>`;
}

export function renderEarSpikeRibbonSvg(spikeSummary) {
  const frames = Math.max(1, Number(spikeSummary?.frames || 1));
  const spikes = spikeSummary?.spike_frames || [];
  const w = 460, h = 64;
  const bars = spikes.map((s) => {
    const x = ((Number(s.frame) / frames) * w).toFixed(1);
    return `<rect x="${x}" y="8" width="3" height="40" fill="#2563eb"><title>frame ${esc(s.frame)} tok ${esc(s.token_id)}</title></rect>`;
  }).join("");
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Shobdo Ear CTC posterior spike ribbon"><rect width="${w}" height="${h}" fill="#f8fafc" />${bars}</svg>`;
}

export function renderReadBoxesOverlay(containerEl, lines) {
  containerEl.textContent = "";
  const list = document.createElement("ol");
  list.className = "read-overlay-list";
  for (const ln of lines || []) {
    const li = document.createElement("li");
    const badge = document.createElement("span");
    badge.className = "conf-badge";
    badge.textContent = `${Math.round(Number(ln.conf || 0) * 100)}%`;
    const body = document.createElement("span");
    body.textContent = ` ${ln.text || ""}`; // Strictly textContent: XSS-proof on adversarial OCR text
    li.append(badge, body);
    list.append(li);
  }
  containerEl.append(list);
}

const DEEP_MODEL_LABELS = {
  voice_v2_lite: "Voice v2 Lite (DSP)",
  voice_v2_pro: "Voice v2 Pro-A (DSP)",
  sense_v2_encoder: "Sense v2 Encoder",
  sense_v2_decoder: "Sense v2 Decoder",
  ear_v12_fc22: "Ear v1.2 FC22",
  read_v2_det: "Read v2 Det",
  read_v2_rec: "Read v2 Rec",
};

export function renderDynamicRangeSvg(deepInterp) {
  const models = Array.isArray(deepInterp?.models) ? deepInterp.models : [];
  if (!models.length) return "<p>No weight dynamic range telemetry loaded.</p>";
  const ceiling = Number(deepInterp.int8_theoretical_ceiling_db || 48.16);
  const sorted = [...models].sort((a, b) => Number(b.peak_dynamic_range_db || 0) - Number(a.peak_dynamic_range_db || 0));
  const W = 540, rowH = 30, top = 40, bottom = 38, H = top + sorted.length * rowH + bottom;
  const left = 152, right = 112, chartW = W - left - right;
  const xMax = Math.max(150, Math.ceil(Math.max(...sorted.map((m) => Number(m.peak_dynamic_range_db || 0))) / 30) * 30);
  const mapX = (db) => left + (Math.max(0, Math.min(db, xMax)) / xMax) * chartW;

  let html = svgEl("rect", { x: 0, y: 0, width: W, height: H, fill: "#ffffff" }) +
    svgTitle("Peak weight dynamic range (dB) across 7 shipped ONNX models", 12, 22) +
    svgGridX(left, chartW, top - 4, H - bottom + 4, H - 20, 5, xMax, (v) => `${v.toFixed(0)} dB`);

  sorted.forEach((m, idx) => {
    const y = top + idx * rowH;
    const peak = Number(m.peak_dynamic_range_db || 0);
    const qPeak = m.quantized_peak_db !== null && m.quantized_peak_db !== undefined ? Number(m.quantized_peak_db) : null;
    const bw = Math.max(2, mapX(peak) - left);
    const isVoiceDsp = m.family === "voice" && peak > 100;
    const barFill = isVoiceDsp ? "#c81d25" : "#0e6b50";
    const lbl = DEEP_MODEL_LABELS[m.key] || String(m.key || "");
    html += svgTxt(left - 8, y + 16, esc(lbl), { size: 11.5, anchor: "end", weight: isVoiceDsp ? 700 : 600, fill: isVoiceDsp ? "#c81d25" : "#0b132b" }) +
      svgEl("rect", { x: left, y: y + 4, width: bw.toFixed(1), height: 14, rx: 3, fill: barFill, opacity: isVoiceDsp ? 0.92 : 0.82 });
    if (qPeak !== null && Number.isFinite(qPeak) && qPeak < peak - 2) {
      const qw = Math.max(2, mapX(qPeak) - left);
      html += svgEl("rect", { x: left, y: y + 19, width: qw.toFixed(1), height: 4, rx: 1.5, fill: "#0b132b", opacity: 0.45 });
    }
    const erTxt = m.mean_effective_rank_pct !== undefined && m.mean_effective_rank_pct !== null ? ` · ER ${Number(m.mean_effective_rank_pct).toFixed(0)}%` : "";
    html += svgTxt((left + bw + 6).toFixed(1), y + 15, `${peak.toFixed(1)} dB${erTxt}`, { size: 10.5, mono: true, weight: isVoiceDsp ? 700 : 500, fill: isVoiceDsp ? "#c81d25" : "#0b132b" });
  });

  const ceilX = mapX(ceiling);
  html += svgEl("line", { x1: ceilX.toFixed(1), y1: top - 6, x2: ceilX.toFixed(1), y2: H - bottom + 6, stroke: "#0b132b", "stroke-width": 1.8, "stroke-dasharray": "4,3" }) +
    svgTxt((ceilX + 4).toFixed(1), top + 2, `${ceiling.toFixed(2)} dB INT8 ceiling`, { size: 10, mono: true, weight: 700, fill: "#0b132b" }) +
    svgLegend([
      { x: 12, label: "Voice FP32 DSP peak (137.1 dB)", fill: "#c81d25" },
      { x: 235, label: "Sense / Ear / Read peak", fill: "#0e6b50" },
    ], H - 4);

  return svgEl("svg", { class: "viz-svg", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Peak weight dynamic range comparison against 48.16 dB INT8 ceiling" }, html);
}

export function renderSenseCrossAttnPrSvg(senseCrossAttn) {
  const kPr = Array.isArray(senseCrossAttn?.key_participation_ratios) ? senseCrossAttn.key_participation_ratios.map(Number) : [];
  const vPr = Array.isArray(senseCrossAttn?.value_participation_ratios) ? senseCrossAttn.value_participation_ratios.map(Number) : [];
  const n = Math.min(kPr.length, vPr.length);
  if (n < 2) return "<p>No Sense cross-attention participation ratio telemetry loaded.</p>";

  const W = 540, H = 285, left = 46, right = 26, top = 42, bottom = 52;
  const pw = W - left - right, ph = H - top - bottom;
  const yMax = Math.max(32, Math.ceil(Math.max(...kPr, ...vPr) / 5) * 5);
  const mapX = (i) => left + (i / (n - 1)) * pw;
  const mapY = (v) => top + ph - (Math.max(0, v) / yMax) * ph;

  let html = svgEl("rect", { x: 0, y: 0, width: W, height: H, fill: "#ffffff" }) +
    svgTitle("Sense v2.0 8-Layer Decoder Cross-Attention Participation Ratio", 12, 22) +
    svgGridY(left, W - right, top, ph, 5, 0, yMax, (v) => v.toFixed(0));

  for (let i = 0; i < n; i++) {
    html += svgTxt(mapX(i).toFixed(1), top + ph + 18, `L${i}`, { size: 11.5, anchor: "middle", mono: true, weight: 600, fill: "#475569" });
  }

  const buildPath = (arr) => arr.slice(0, n).map((v, i) => `${i === 0 ? "M" : "L"}${mapX(i).toFixed(1)},${mapY(v).toFixed(1)}`).join(" ");
  html += svgEl("path", { d: buildPath(kPr), fill: "none", stroke: "#c81d25", "stroke-width": 2.6 }) +
    svgEl("path", { d: buildPath(vPr), fill: "none", stroke: "#0e6b50", "stroke-width": 2.6 });

  for (let i = 0; i < n; i++) {
    const kx = mapX(i), ky = mapY(kPr[i]);
    const vx = mapX(i), vy = mapY(vPr[i]);
    html += svgEl("circle", { cx: kx.toFixed(1), cy: ky.toFixed(1), r: 4, fill: "#c81d25" }) +
      svgEl("circle", { cx: vx.toFixed(1), cy: vy.toFixed(1), r: 4, fill: "#0e6b50" });
    if (i === 0 || i === n - 1) {
      const anchor = i === 0 ? "start" : "end";
      const dx = i === 0 ? 6 : -6;
      html += svgTxt((kx + dx).toFixed(1), (ky - 8).toFixed(1), kPr[i].toFixed(2), { size: 11, anchor, mono: true, weight: 700, fill: "#c81d25" }) +
        svgTxt((vx + dx).toFixed(1), (i === 0 ? vy + 15 : vy - 8).toFixed(1), vPr[i].toFixed(2), { size: 11, anchor, mono: true, weight: 700, fill: "#0e6b50" });
    }
  }

  html += svgLegend([
    { x: 12, label: `Keys compress (${kPr[0].toFixed(2)} -> ${kPr[n - 1].toFixed(2)})`, fill: "#c81d25", kind: "line" },
    { x: 268, label: `Values expand (${vPr[0].toFixed(2)} -> ${vPr[n - 1].toFixed(2)})`, fill: "#0e6b50", kind: "line" },
  ], H - 10);

  return svgEl("svg", { class: "viz-svg", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Sense v2.0 8-layer decoder cross-attention key compression vs value expansion" }, html);
}

function makeVizEl(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
}

export function renderDeepInterpTables(kpisEl, threadsEl, modelsEl, deepInterp) {
  if (!deepInterp) return;

  if (kpisEl) {
    const g = deepInterp.gates || {};
    const sca = deepInterp.sense_cross_attention || {};
    const ts = deepInterp.thread_scaling || {};
    const kPr = sca.key_participation_ratios || [];
    const vPr = sca.value_participation_ratios || [];
    const mkCard = (val, cls, lbl) => {
      const c = makeVizEl("div", "ar-stat-card");
      c.append(makeVizEl("div", cls ? `ar-stat-value ${cls}` : "ar-stat-value", val), makeVizEl("div", "ar-stat-label", lbl));
      return c;
    };
    kpisEl.replaceChildren(
      mkCard(`${Number(deepInterp.voice_dsp_peak_db || 137.1).toFixed(1)} dB`, "discard", `Voice FP32 DSP peak (${deepInterp.voice_dsp_ceiling_ratio_x || 2.85}x above ${deepInterp.int8_theoretical_ceiling_db || 48.16} dB INT8 ceiling)`),
      mkCard(
        kPr.length >= 2 ? `${kPr[0]} -> ${kPr[kPr.length - 1]}` : "n/a",
        "keep",
        vPr.length >= 2 ? `Sense 8L Keys compress (Values expand ${vPr[0]} -> ${vPr[vPr.length - 1]}, ${sca.value_expansion_ratio_x || 3.13}x)` : "Sense cross-attention PR divergence"
      ),
      mkCard(`${ts.optimal_1t_count ?? 5} / ${ts.total_engines ?? 5} at 1T`, "keep", "Engines optimal at 1 CPU thread on edge"),
      mkCard(`${g.audited_count ?? 7} / ${g.expected_count ?? 7} ONNX`, "", `${g.total_suite_mb ?? 96.71} MB suite, max ${g.max_file_mb ?? 26.97} MB < 30 MB, ${g.total_conv_integer ?? 0} ConvInteger`)
    );
  }

  if (threadsEl) {
    const engines = deepInterp.thread_scaling?.engines || [];
    const table = makeVizEl("table", "data-table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    for (const [lbl, cls] of [["Engine", ""], ["Workload Unit", ""], ["1T Latency", "num"], ["2T Latency (Speedup)", "num"], ["4T Latency (Speedup)", "num"], ["Edge Recommendation", ""]]) {
      hr.appendChild(makeVizEl("th", cls, lbl));
    }
    thead.appendChild(hr);
    const tbody = document.createElement("tbody");
    for (const eng of engines) {
      const tr = document.createElement("tr");
      if (eng.recommended_threads === 1) tr.className = "highlight-row";
      const td1 = makeVizEl("td", "num tabular");
      td1.appendChild(makeVizEl("strong", "", `${Number(eng.t1_ms).toFixed(2)} ms`));
      const tdRec = document.createElement("td");
      tdRec.appendChild(makeVizEl("span", "ar-badge ar-badge-keep", `${eng.recommended_threads}T OPTIMAL`));
      tr.append(
        makeVizEl("td", "", String(eng.label || eng.key || "")),
        makeVizEl("td", "mono-seq", String(eng.metric_unit || "")),
        td1,
        makeVizEl("td", "num tabular", `${Number(eng.t2_ms).toFixed(2)} ms (${Number(eng.t2_speedup).toFixed(2)}x)`),
        makeVizEl("td", "num tabular", `${Number(eng.t4_ms).toFixed(2)} ms (${Number(eng.t4_speedup).toFixed(2)}x)`),
        tdRec
      );
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    threadsEl.replaceChildren(table);
  }

  if (modelsEl) {
    const models = deepInterp.models || [];
    const table = makeVizEl("table", "data-table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    for (const [lbl, cls] of [["ONNX Artifact", ""], ["Quant Strategy", ""], ["Size", "num"], ["Params", "num"], ["Quant / ConvInt", "num"], ["Mean Eff. Rank", "num"], ["Peak Dynamic Range", "num"], ["Max Kurtosis", "num"]]) {
      hr.appendChild(makeVizEl("th", cls, lbl));
    }
    thead.appendChild(hr);
    const tbody = document.createElement("tbody");
    for (const m of models) {
      const tr = document.createElement("tr");
      const isVoiceDsp = m.family === "voice" && Number(m.peak_dynamic_range_db) > 100;
      if (isVoiceDsp) tr.className = "highlight-row";
      const tdPeak = makeVizEl("td", "num tabular");
      tdPeak.appendChild(makeVizEl("strong", "", `${Number(m.peak_dynamic_range_db).toFixed(1)} dB`));
      tr.append(
        makeVizEl("td", "mono-seq", String(m.filename || m.key || "")),
        makeVizEl("td", "mono-seq", String(m.quant_strategy || "")),
        makeVizEl("td", "num tabular", `${Number(m.size_mb).toFixed(2)} MB`),
        makeVizEl("td", "num tabular", `${(Number(m.params || 0) / 1e6).toFixed(2)}M`),
        makeVizEl("td", "num tabular", `${m.quant_ops ?? 0} / ${m.conv_integer ?? 0}`),
        makeVizEl("td", "num tabular", `${Number(m.mean_effective_rank_pct).toFixed(1)}%`),
        tdPeak,
        makeVizEl("td", "num tabular", Number(m.max_excess_kurtosis).toFixed(2))
      );
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    modelsEl.replaceChildren(table);
  }
}
