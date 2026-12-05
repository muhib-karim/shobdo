/**
 * Shobdo Benchmarks Explorer: renders all real Voice & Sense tables,
 * live inline SVG charts (Voice ablation, Vashantor vs 247M BanglaT5,
 * Looped-Encoder depth scaling, and Sense convergence) from ./assets/metrics.json.
 * License: Apache-2.0
 */

const PUB_BANGLAT5 = {
  Chittagong: { cer: 20.4, wer: 33.9, bleu: 44.0 },
  Noakhali: { cer: 18.6, wer: 32.1, bleu: 47.4 },
  Sylhet: { cer: 17.2, wer: 28.0, bleu: 51.1 },
  Barishal: { cer: 15.0, wer: 24.6, bleu: 53.5 },
  Mymensingh: { cer: 8.2, wer: 15.5, bleu: 69.1 },
};

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function buildVoiceSvg(asr) {
  const ordered = [
    ["human_recordings", "Human recordings (IndicTTS ref)", "#475569"],
    ["step0_transplant", "Step 0 articulatory transplant", "#9a5b13"],
    ["ablation_naive_3k", "Ablation: literal grapheme G2P (3k)", "#e18c90"],
    ["ablation_plain_3k", "Ablation: plain English copy (3k)", "#e18c90"],
    ["shobdo_v01_raw", "Shobdo Voice spectral raw", "#c81d25"],
    ["shobdo_v01_polish", "Shobdo Voice spectral + Polish", "#6eb29c"],
    ["shobdo_v02_gan_raw", "Shobdo Voice adversarial GAN raw", "#c81d25"],
    ["shobdo_v02_gan_polish", "Shobdo Voice adversarial GAN + Polish", "#0e6b50"],
    ["shobdo_lite_gan_polish", "Shobdo Voice Lite (3.79M, pruned)", "#0b132b"],
  ];
  const rows = [];
  for (const [k, label, col] of ordered) {
    const ov = asr[k]?.overall;
    if (ov && ov.per_pct !== undefined) {
      rows.push({ label, per: Number(ov.per_pct), cer: Number(ov.cer_pct || 0), col });
    }
  }
  if (!rows.length) return "";
  const W = 920;
  const rowH = 38;
  const top = 36;
  const H = top + rows.length * rowH + 34;
  const left = 310;
  const chartW = W - left - 125;
  const maxVal = Math.max(20, ...rows.map((r) => Math.max(r.per, r.cer)));
  const xMax = Math.min(100, Math.ceil(maxVal / 10) * 10);

  let html = `<svg class="viz-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Shobdo Voice BanglaASR ablation chart">`;
  html += `<text x="0" y="20" font-family="Plus Jakarta Sans, sans-serif" font-size="14" font-weight="700" fill="#0b132b">BanglaASR Phoneme Error Rate (solid) and Character Error Rate (thin lower bar, lower is better)</text>`;
  for (let i = 0; i <= 5; i++) {
    const v = (xMax * i) / 5;
    const gx = left + (v / xMax) * chartW;
    html += `<line x1="${gx.toFixed(1)}" y1="${top}" x2="${gx.toFixed(1)}" y2="${H - 26}" stroke="#dce2ea" stroke-width="1"/>`;
    html += `<text x="${gx.toFixed(1)}" y="${H - 8}" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#475569">${v.toFixed(0)}%</text>`;
  }
  rows.forEach((r, idx) => {
    const y = top + idx * rowH;
    const pw = Math.max(2, (Math.min(r.per, xMax) / xMax) * chartW);
    const cw = Math.max(2, (Math.min(r.cer, xMax) / xMax) * chartW);
    html += `<text x="${left - 12}" y="${y + 18}" text-anchor="end" font-family="Plus Jakarta Sans, sans-serif" font-size="13" fill="#0b132b">${esc(r.label)}</text>`;
    html += `<rect x="${left}" y="${y + 5}" width="${pw.toFixed(1)}" height="14" rx="3" fill="${r.col}"/>`;
    html += `<rect x="${left}" y="${y + 21}" width="${cw.toFixed(1)}" height="6" rx="2" fill="#0b132b" opacity="0.24"/>`;
    html += `<text x="${(left + Math.max(pw, cw) + 8).toFixed(1)}" y="${y + 18}" font-family="ui-monospace, Menlo, monospace" font-size="12" fill="#0b132b">${r.per.toFixed(2)}% / ${r.cer.toFixed(2)}%</text>`;
  });
  html += `</svg>`;
  return `<div class="viz-surface" style="margin: 1rem 0 1.25rem;">${html}</div>`;
}

function buildVashantorSvg(byReg, senseLabel) {
  const regions = ["Chittagong", "Noakhali", "Sylhet", "Barishal", "Mymensingh"].filter((r) => byReg[r]);
  if (!regions.length) return "";
  const W = 920;
  const H = 320;
  const left = 56;
  const right = 24;
  const top = 46;
  const bottom = 62;
  const pw = W - left - right;
  const ph = H - top - bottom;
  const maxC = Math.max(...regions.map((r) => Math.max(Number(byReg[r].cer_pct), PUB_BANGLAT5[r].cer)));
  const yMax = Math.max(25, Math.ceil(maxC / 5) * 5);

  let html = `<svg class="viz-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Vashantor 5-region CER comparison against 247M BanglaT5">`;
  html += `<text x="0" y="20" font-family="Plus Jakarta Sans, sans-serif" font-size="14" font-weight="700" fill="#0b132b">Vashantor 5-region CER % (lower is better): Shobdo Sense (${esc(senseLabel)}) vs 247M BanglaT5 (~1 GB)</text>`;
  for (let i = 0; i <= 5; i++) {
    const v = (yMax * i) / 5;
    const gy = top + ph - (v / yMax) * ph;
    html += `<line x1="${left}" y1="${gy.toFixed(1)}" x2="${W - right}" y2="${gy.toFixed(1)}" stroke="#dce2ea" stroke-width="1"/>`;
    html += `<text x="${left - 10}" y="${gy + 4}" text-anchor="end" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#475569">${v.toFixed(0)}%</text>`;
  }

  const gw = pw / regions.length;
  const bw = Math.min(46, gw * 0.28);
  regions.forEach((reg, idx) => {
    const cx = left + (idx + 0.5) * gw;
    const sCer = Number(byReg[reg].cer_pct);
    const sAcc = Number(byReg[reg].region_acc_pct || 0);
    const bCer = PUB_BANGLAT5[reg].cer;
    const sh = (sCer / yMax) * ph;
    const bh = (bCer / yMax) * ph;
    const sx = cx - bw - 4;
    const bx = cx + 4;
    const sy = top + ph - sh;
    const by = top + ph - bh;
    html += `<rect x="${sx.toFixed(1)}" y="${sy.toFixed(1)}" width="${bw.toFixed(1)}" height="${sh.toFixed(1)}" rx="4" fill="#0e6b50"/>`;
    html += `<text x="${(sx + bw / 2).toFixed(1)}" y="${sy - 6}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="12" font-weight="700" fill="#0e6b50">${sCer.toFixed(1)}%</text>`;
    html += `<text x="${(sx + bw / 2).toFixed(1)}" y="${sy - 20}" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="11" fill="#475569">ID ${sAcc.toFixed(0)}%</text>`;
    html += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="#475569" opacity="0.52"/>`;
    html += `<text x="${(bx + bw / 2).toFixed(1)}" y="${by - 6}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="12" fill="#475569">${bCer.toFixed(1)}%</text>`;
    html += `<text x="${cx.toFixed(1)}" y="${top + ph + 22}" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="13" font-weight="700" fill="#0b132b">${reg}</text>`;
  });

  const ly = H - 14;
  html += `<rect x="${left}" y="${ly - 10}" width="11" height="11" rx="2" fill="#0e6b50"/>`;
  html += `<text x="${left + 16}" y="${ly}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0b132b">Shobdo Sense (${esc(senseLabel)}, multi-task)</text>`;
  html += `<rect x="${left + 350}" y="${ly - 10}" width="11" height="11" rx="2" fill="#475569" opacity="0.52"/>`;
  html += `<text x="${left + 366}" y="${ly}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0b132b">Published BanglaT5 (247M, single-task)</text>`;
  html += `</svg>`;
  return `<div class="viz-surface" style="margin: 1rem 0 1.25rem;">${html}</div>`;
}

function buildLoopSvg(loops) {
  if (!loops || !loops.length) return "";
  const W = 920;
  const H = 260;
  const left = 58;
  const right = 34;
  const top = 40;
  const bottom = 46;
  const pw = W - left - right;
  const ph = H - top - bottom;
  const maxC = Math.max(20, ...loops.map((r) => Math.max(Number(r.banglatlit_cer_pct), Number(r.vashantor_cer_pct))));
  const yMax = Math.ceil(maxC / 5) * 5;

  let html = `<svg class="viz-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Looped encoder depth scaling curve">`;
  html += `<text x="0" y="20" font-family="Plus Jakarta Sans, sans-serif" font-size="14" font-weight="700" fill="#0b132b">Looped Encoder Depth Scaling (same weights evaluated at 1 to ${loops.length} recurrent depth loops; lower CER is better)</text>`;
  for (let i = 0; i <= 4; i++) {
    const v = (yMax * i) / 4;
    const gy = top + ph - (v / yMax) * ph;
    html += `<line x1="${left}" y1="${gy.toFixed(1)}" x2="${W - right}" y2="${gy.toFixed(1)}" stroke="#dce2ea" stroke-width="1"/>`;
    html += `<text x="${left - 10}" y="${gy + 4}" text-anchor="end" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#475569">${v.toFixed(0)}%</text>`;
  }

  const ptsTlit = [];
  const ptsVash = [];
  loops.forEach((r, idx) => {
    const x = left + (loops.length === 1 ? pw / 2 : (idx / (loops.length - 1)) * pw);
    const yt = top + ph - (Number(r.banglatlit_cer_pct) / yMax) * ph;
    const yv = top + ph - (Number(r.vashantor_cer_pct) / yMax) * ph;
    ptsTlit.push([x, yt, r]);
    ptsVash.push([x, yv, r]);
    html += `<text x="${x.toFixed(1)}" y="${top + ph + 22}" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="12.5" font-weight="600" fill="#0b132b">${r.loops} loop${r.loops > 1 ? "s" : ""} (${r.effective_encoder_layers}L)</text>`;
  });

  const pathOf = (pts) => pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
  html += `<path d="${pathOf(ptsVash)}" fill="none" stroke="#c81d25" stroke-width="2.5"/>`;
  html += `<path d="${pathOf(ptsTlit)}" fill="none" stroke="#0e6b50" stroke-width="2.5"/>`;

  for (const [x, y, r] of ptsVash) {
    html += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.5" fill="#c81d25"/>`;
    html += `<text x="${x.toFixed(1)}" y="${(y - 9).toFixed(1)}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#c81d25">${Number(r.vashantor_cer_pct).toFixed(1)}%</text>`;
  }
  for (const [x, y, r] of ptsTlit) {
    html += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.5" fill="#0e6b50"/>`;
    html += `<text x="${x.toFixed(1)}" y="${(y + 17).toFixed(1)}" text-anchor="middle" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#0e6b50">${Number(r.banglatlit_cer_pct).toFixed(1)}%</text>`;
  }

  const ly = H - 8;
  html += `<rect x="${left}" y="${ly - 9}" width="11" height="11" rx="2" fill="#c81d25"/>`;
  html += `<text x="${left + 16}" y="${ly}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0b132b">Vashantor Dialect CER</text>`;
  html += `<rect x="${left + 190}" y="${ly - 9}" width="11" height="11" rx="2" fill="#0e6b50"/>`;
  html += `<text x="${left + 206}" y="${ly}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0b132b">BanglaTLit CER</text>`;
  html += `</svg>`;
  return `<div class="viz-surface" style="margin: 1rem 0 1.25rem;">${html}</div>`;
}

function buildSenseConvergenceSvg(curve, senseMeta = {}) {
  if (!Array.isArray(curve) || curve.length < 2) return "";
  const valPtsRaw = curve
    .filter((pt) => pt && pt.val_nll !== undefined && pt.val_nll !== null && Number.isFinite(Number(pt.val_nll)))
    .map((pt) => ({ step: Number(pt.step || 0), val: Number(pt.val_nll) }));
  const trPtsRaw = curve
    .filter((pt) => pt && pt.train_loss !== undefined && pt.train_loss !== null && Number.isFinite(Number(pt.train_loss)))
    .map((pt) => ({ step: Number(pt.step || 0), val: Number(pt.train_loss) }));
  if (valPtsRaw.length < 2 && trPtsRaw.length < 2) return "";

  const W = 920;
  const H = 290;
  const left = 64;
  const right = 34;
  const top = 44;
  const bottom = 52;
  const pw = W - left - right;
  const ph = H - top - bottom;

  const allSteps = [...valPtsRaw, ...trPtsRaw].map((p) => p.step);
  const maxStep = Math.max(1, ...allSteps);
  const soupVal = senseMeta.soup_val_nll !== undefined && senseMeta.soup_val_nll !== null && Number.isFinite(Number(senseMeta.soup_val_nll))
    ? Number(senseMeta.soup_val_nll)
    : null;
  const allVals = [
    ...valPtsRaw.map((p) => p.val),
    ...trPtsRaw.map((p) => p.val),
    ...(soupVal !== null ? [soupVal] : []),
  ];
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const padY = Math.max(0.12, (rawMax - rawMin) * 0.12);
  const yMin = Math.max(0, rawMin - padY);
  const yMax = Math.max(yMin + 0.2, rawMax + padY);

  const mapX = (st) => left + (st / maxStep) * pw;
  const mapY = (v) => top + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;

  let html = `<svg class="viz-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Shobdo Sense training and validation NLL convergence curve">`;
  html += `<text x="0" y="20" font-family="Plus Jakarta Sans, sans-serif" font-size="14" font-weight="700" fill="#0b132b">Shobdo Sense convergence trajectory (${maxStep.toLocaleString()} steps; lower NLL is better)</text>`;

  for (let i = 0; i <= 4; i++) {
    const v = yMin + ((yMax - yMin) * i) / 4;
    const gy = mapY(v);
    html += `<line x1="${left}" y1="${gy.toFixed(1)}" x2="${W - right}" y2="${gy.toFixed(1)}" stroke="#dce2ea" stroke-width="1"/>`;
    html += `<text x="${left - 10}" y="${(gy + 4).toFixed(1)}" text-anchor="end" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#475569">${v.toFixed(2)}</text>`;
  }

  for (let i = 0; i <= 4; i++) {
    const st = Math.round((maxStep * i) / 4);
    const gx = mapX(st);
    html += `<text x="${gx.toFixed(1)}" y="${top + ph + 20}" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#475569">${st.toLocaleString()}</text>`;
  }

  const pathOf = (pts) => pts.map((p, i) => `${i === 0 ? "M" : "L"}${mapX(p.step).toFixed(1)},${mapY(p.val).toFixed(1)}`).join(" ");

  if (trPtsRaw.length >= 2) {
    html += `<path d="${pathOf(trPtsRaw)}" fill="none" stroke="#475569" stroke-width="1.9" stroke-dasharray="5,4" opacity="0.72"/>`;
  }
  if (valPtsRaw.length >= 2) {
    html += `<path d="${pathOf(valPtsRaw)}" fill="none" stroke="#0e6b50" stroke-width="2.6"/>`;
    for (const pt of valPtsRaw) {
      html += `<circle cx="${mapX(pt.step).toFixed(1)}" cy="${mapY(pt.val).toFixed(1)}" r="3.4" fill="#0e6b50"/>`;
    }
    const last = valPtsRaw[valPtsRaw.length - 1];
    const lx = mapX(last.step);
    const ly = mapY(last.val);
    html += `<circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="4.8" fill="#0e6b50"/>`;
    html += `<text x="${(lx - 8).toFixed(1)}" y="${Math.max(top + 14, ly - 10).toFixed(1)}" text-anchor="end" font-family="ui-monospace, Menlo, monospace" font-size="12" font-weight="700" fill="#0e6b50">val_nll ${last.val.toFixed(4)}</text>`;
  }
  if (soupVal !== null) {
    const sx = mapX(maxStep);
    const sy = mapY(soupVal);
    html += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="5" fill="#c81d25" stroke="#ffffff" stroke-width="1.5"/>`;
    html += `<text x="${(sx - 8).toFixed(1)}" y="${Math.min(top + ph - 6, sy + 18).toFixed(1)}" text-anchor="end" font-family="ui-monospace, Menlo, monospace" font-size="12" font-weight="700" fill="#c81d25">SWA ${soupVal.toFixed(4)}</text>`;
  }

  const ly = H - 10;
  let legendX = left;
  if (valPtsRaw.length >= 2) {
    html += `<rect x="${legendX}" y="${ly - 10}" width="11" height="11" rx="2" fill="#0e6b50"/>`;
    html += `<text x="${legendX + 16}" y="${ly}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0b132b">Validation NLL</text>`;
    legendX += 140;
  }
  if (trPtsRaw.length >= 2) {
    html += `<line x1="${legendX}" y1="${ly - 4}" x2="${legendX + 22}" y2="${ly - 4}" stroke="#475569" stroke-width="2" stroke-dasharray="5,4"/>`;
    html += `<text x="${legendX + 28}" y="${ly}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0b132b">Training loss</text>`;
    legendX += 140;
  }
  if (soupVal !== null) {
    html += `<circle cx="${legendX + 5}" cy="${ly - 4}" r="4.5" fill="#c81d25"/>`;
    html += `<text x="${legendX + 16}" y="${ly}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0b132b">SWA weight soup</text>`;
  }

  html += `</svg>`;
  return `<div class="viz-surface" style="margin: 1rem 0 1.25rem;">${html}</div>`;
}

async function initBenchmarks() {
  const root = document.getElementById("bench-root");
  const tsEl = document.getElementById("bench-ts");
  try {
    const resp = await fetch("./assets/metrics.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    if (tsEl) tsEl.textContent = data.generated_utc || "n/a";

    const v = data.voice || {};
    const s = data.sense || {};
    const asr = v.asr_eval || {};
    const sb = s.benchmarks || {};
    const adv = s.advanced_ablations || {};

    // 1. Voice ASR Table
    const vOrder = [
      ["human_recordings", "Human studio recordings (IndicTTS Bengali reference)"],
      ["step0_transplant", "Step 0: English to Bangla articulatory transplant (0 steps)"],
      ["ablation_naive_3k", "Ablation: Literal grapheme G2P (3k steps)"],
      ["ablation_plain_3k", "Ablation: Plain English copy start (3k steps)"],
      ["shobdo_v01_raw", "Shobdo Voice spectral raw (no Polish)"],
      ["shobdo_v01_polish", "Shobdo Voice spectral + Bangla DSP Polish"],
      ["shobdo_v02_gan_raw", "Shobdo Voice adversarial GAN raw"],
      ["shobdo_v02_gan_polish", "Shobdo Voice adversarial GAN + Bangla DSP Polish"],
      ["shobdo_lite_gan_polish", "Shobdo Voice Lite (3.79M, zero acoustic attention, pruned)"],
    ];
    let voiceRows = "";
    for (const [k, label] of vOrder) {
      const ov = asr[k]?.overall;
      if (!ov) continue;
      const ca = ov.contrast_accuracy_pct || {};
      const cls = k === "shobdo_v02_gan_polish" ? ' class="highlight-row"' : "";
      voiceRows += `<tr${cls}><td>${esc(label)}</td><td class="num">${ov.n_sentences}</td><td class="num"><strong>${ov.per_pct}%</strong></td><td class="num">${ov.cer_pct}%</td><td class="num">${ov.wer_pct}%</td><td class="num">${ca.retroflex_flap ?? "n/a"}%</td><td class="num">${ca.retroflex_t ?? "n/a"}%</td></tr>`;
    }

    // 2. Dual ASR table
    let dualHtml = "";
    if (v.dual_asr_whisper_turbo) {
      const dRows = Object.entries(v.dual_asr_whisper_turbo).map(([k, m]) =>
        `<tr><td class="mono-seq">${esc(k)}</td><td class="num">${m.n_sentences}</td><td class="num"><strong>${m.per_pct}%</strong></td><td class="num">${m.cer_pct}%</td><td class="num">${m.wer_pct}%</td></tr>`
      ).join("");
      dualHtml = `<h3 class="sub-heading">Secondary independent ASR cross-check (openai/whisper-large-v3-turbo)</h3>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>System</th><th class="num">Sentences</th><th class="num">PER</th><th class="num">CER</th><th class="num">WER</th></tr></thead>
          <tbody>${dRows}</tbody>
        </table></div>`;
    }

    // 3. Objective Acoustic Metrics table (DTW MCD, MR-STFT, Mel L1, Duration, F0)
    let acousticHtml = "";
    if (v.acoustic_metrics && Object.keys(v.acoustic_metrics).length) {
      const aRows = Object.entries(v.acoustic_metrics).map(([k, m]) =>
        `<tr><td class="mono-seq">${esc(k)}</td><td class="num">${m.n_sentences}</td><td class="num"><strong>${m.mcd_db} dB</strong></td><td class="num">${m.mr_stft_loss}</td><td class="num">${m.mel_l1}</td><td class="num">${m.duration_mae_pct}%</td><td class="num">${m.f0_mean_err_semitones ?? "n/a"} st</td></tr>`
      ).join("");
      acousticHtml = `<h3 class="sub-heading">Objective acoustic fidelity against held-out studio waveforms</h3>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>Checkpoint</th><th class="num">Clips</th><th class="num">DTW MCD (↓)</th><th class="num">MR-STFT (↓)</th><th class="num">Mel L1 (↓)</th><th class="num">Duration MAE</th><th class="num">Voiced F0 error</th></tr></thead>
          <tbody>${aRows}</tbody>
        </table></div>`;
    }

    // 4. Full vs Pruned Lite ONNX Tradeoff
    let edgeVoiceHtml = "";
    if (v.onnx_export) {
      const vx = v.onnx_export;
      const vl = v.onnx_export_lite;
      edgeVoiceHtml = `<h3 class="sub-heading">Edge ONNX footprint and 1-thread CPU synthesis speed</h3>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>Variant</th><th>File</th><th class="num">Parameters</th><th class="num">ONNX size</th><th class="num">1-thread CPU RTF</th></tr></thead>
          <tbody>
            <tr><td>Full flagship (all 11 blocks)</td><td class="mono-seq">${esc(vx.file)}</td><td class="num">4.53M</td><td class="num">${vx.size_mb} MB</td><td class="num"><strong>${vx.cpu_1t_realtime_factor}× real-time</strong></td></tr>
            ${vl ? `<tr class="highlight-row"><td>Pruned Lite (zero acoustic attention)</td><td class="mono-seq">${esc(vl.file)}</td><td class="num">3.79M</td><td class="num">${vl.size_mb} MB</td><td class="num"><strong>${vl.cpu_1t_realtime_factor}× real-time</strong></td></tr>` : ""}
          </tbody>
        </table></div>`;
    }

    // 5. Sense Multi-Task Table
    const sLabel = `${s.params ? (s.params / 1e6).toFixed(2) + "M" : "37.36M"}, ${s.onnx_export?.total_mb ?? "39"} MB INT8`;
    const encCfg = s.config || s.onnx_export?.config || {};
    const encDesc = encCfg.enc_layers && encCfg.enc_loops
      ? `${encCfg.enc_layers}×${encCfg.enc_loops} looped encoder (${encCfg.enc_layers * encCfg.enc_loops} effective layers, d_ff=${encCfg.enc_d_ff || 1536})`
      : "3×4 looped encoder (12 effective layers)";

    const senseSpecs = [
      ["banglatlit_bn", "BanglaTLit official test", "<bn>", (m) => `Exact: ${m.exact_pct}%`],
      ["aksharantar_bn", "Aksharantar held-out", "<bn>", (m) => `Exact: ${m.exact_pct}%`],
      ["code_mix", "Code-Mixed BN+EN", "<mix>", (m) => `EN preserved: ${m.english_preservation_pct ?? "n/a"}%`],
      ["asr_fix", "ASR / spelling repair", "<fix>", (m) => `WER ${m.wer_before_repair_pct ?? "n/a"}% -> ${m.wer_pct}% · Exact: ${m.exact_pct}%`],
      ["vashantor_dialect_bn", "Vashantor 5-region dialect (Bangla)", "<dialect>", (m) => `Region ID: ${m.region_acc_pct}% · EN chrF++: ${m.english_gloss_chrf2 ?? "n/a"}`],
      ["vashantor_dialect_bl", "Vashantor 5-region dialect (Banglish)", "<dialect>", (m) => `Region ID: ${m.region_acc_pct}%`],
    ];
    let senseRows = "";
    for (const [k, label, tag, fn] of senseSpecs) {
      const m = sb[k];
      if (!m) continue;
      senseRows += `<tr><td>${esc(label)}</td><td class="mono-seq">${esc(tag)}</td><td class="num">${m.n}</td><td class="num"><strong>${m.cer_pct}%</strong></td><td class="num">${m.wer_pct}%</td><td class="num">${m.chrf2}</td><td>${esc(fn(m))}</td></tr>`;
    }

    // 6. Vashantor per-region
    const vashByReg = sb.vashantor_dialect_bn?.by_region || {};
    let vashHtml = "";
    if (Object.keys(vashByReg).length) {
      const rRows = ["Chittagong", "Noakhali", "Sylhet", "Barishal", "Mymensingh"]
        .filter((r) => vashByReg[r])
        .map((r) => {
          const m = vashByReg[r];
          const p = PUB_BANGLAT5[r];
          return `<tr><td><strong>${r}</strong></td><td class="num"><strong>${m.cer_pct}%</strong></td><td class="num">${m.wer_pct}%</td><td class="num">${m.bleu}</td><td class="num">${m.region_acc_pct}%</td><td class="num">${p.cer}% / ${p.wer}% / ${p.bleu}</td></tr>`;
        }).join("");
      vashHtml = `<h3 class="sub-heading">Vashantor 5-region breakdown vs published 247M BanglaT5 (~1 GB)</h3>
        ${buildVashantorSvg(vashByReg, sLabel)}
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>Region</th><th class="num">Shobdo CER</th><th class="num">Shobdo WER</th><th class="num">Shobdo BLEU</th><th class="num">Region ID</th><th class="num">BanglaT5 (CER / WER / BLEU)</th></tr></thead>
          <tbody>${rRows}</tbody>
        </table></div>`;
    }

    // 7. Sense Convergence Curve + Loop Depth Ablation + Beam-4 + Full INT8 Quantization Audit
    let advHtml = "";
    const convSvg = buildSenseConvergenceSvg(s.training_curve, s);
    if (convSvg) {
      advHtml += `<h3 class="sub-heading">Training and validation NLL convergence</h3>${convSvg}`;
    }

    const loopAblation = adv.loop_depth_ablation || s.loop_depth_ablation;
    if (loopAblation && loopAblation.length) {
      const lRows = loopAblation.map((r) =>
        `<tr><td class="num">${r.loops}</td><td class="num">${r.effective_encoder_layers}</td><td class="num"><strong>${r.banglatlit_cer_pct}%</strong></td><td class="num">${r.banglatlit_chrf2}</td><td class="num"><strong>${r.vashantor_cer_pct}%</strong></td><td class="num">${r.vashantor_bleu}</td><td class="num">${r.vashantor_region_acc_pct}%</td></tr>`
      ).join("");
      advHtml += `<h3 class="sub-heading">Looped encoder depth scaling (evaluating trained weights at 1 to ${loopAblation.length} loops)</h3>
        ${buildLoopSvg(loopAblation)}
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th class="num">Loops</th><th class="num">Eff. layers</th><th class="num">BanglaTLit CER</th><th class="num">BanglaTLit chrF++</th><th class="num">Vashantor CER</th><th class="num">Vashantor BLEU</th><th class="num">Region ID</th></tr></thead>
          <tbody>${lRows}</tbody>
        </table></div>`;
    }

    const beamEval = adv.beam_search_eval || s.beam_search_eval;
    if (beamEval) {
      const bv = beamEval.vashantor_dialect_bn_beam4;
      const bt = beamEval.banglatlit_bn_beam4;
      const gv = sb.vashantor_dialect_bn;
      const gt = sb.banglatlit_bn;
      advHtml += `<h3 class="sub-heading">Beam-4 decoding vs fast greedy decoding</h3>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>Benchmark</th><th class="num">Greedy CER</th><th class="num">Beam-4 CER</th><th class="num">Greedy BLEU / chrF++</th><th class="num">Beam-4 BLEU / chrF++</th></tr></thead>
          <tbody>
            ${bv ? `<tr><td>Vashantor 5-region dialect</td><td class="num">${gv?.cer_pct ?? "n/a"}%</td><td class="num"><strong>${bv.cer_pct}%</strong></td><td class="num">${gv?.bleu ?? "n/a"} / ${gv?.chrf2 ?? "n/a"}</td><td class="num"><strong>${bv.bleu} / ${bv.chrf2}</strong></td></tr>` : ""}
            ${bt ? `<tr><td>BanglaTLit official test</td><td class="num">${gt?.cer_pct ?? "n/a"}%</td><td class="num"><strong>${bt.cer_pct}%</strong></td><td class="num">${gt?.chrf2 ?? "n/a"}</td><td class="num"><strong>${bt.chrf2}</strong></td></tr>` : ""}
          </tbody>
        </table></div>`;
    }

    const quantAudit = adv.int8_quantization_audit || s.int8_quantization_audit;
    if (quantAudit && Object.keys(quantAudit).length) {
      const qRows = Object.entries(quantAudit).map(([k, m]) =>
        `<tr><td class="mono-seq">${esc(k)}</td><td class="num">${m.n}</td><td class="num">${m.fp32_cer_pct}%</td><td class="num"><strong>${m.int8_cer_pct}%</strong></td><td class="num">${m.delta_cer_pct >= 0 ? "+" : ""}${m.delta_cer_pct}%</td><td class="num">${m.fp32_chrf2} -> ${m.int8_chrf2}</td></tr>`
      ).join("");
      advHtml += `<h3 class="sub-heading">Full-benchmark INT8 ONNX vs FP32 PyTorch quantization fidelity audit</h3>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>Task</th><th class="num">Items</th><th class="num">FP32 CER</th><th class="num">INT8 ONNX CER</th><th class="num">Delta CER</th><th class="num">chrF++ (FP32 -> INT8)</th></tr></thead>
          <tbody>${qRows}</tbody>
        </table></div>`;
    }

    // 8. Zero-shot Rambler-Bangla
    const reval = data.rambler_eval;
    const ramblerHtml = reval ? `
      <h3 class="sub-heading">Zero-shot real-world dictation transfer (Rambler-Bangla, ${reval.n} utterances)</h3>
      <div class="table-wrap"><table class="data-table">
        <thead><tr><th>Stage</th><th class="num">CER (↓)</th><th class="num">WER (↓)</th><th class="num">Exact match (↑)</th><th class="num">chrF++ (↑)</th></tr></thead>
        <tbody>
          <tr><td>Before Shobdo Sense &lt;fix&gt; (raw noisy dictation)</td><td class="num">${reval.before_cer_pct}%</td><td class="num">${reval.before_wer_pct}%</td><td class="num">${reval.before_exact_pct ?? "n/a"}%</td><td class="num">${reval.before_chrf2 ?? "n/a"}</td></tr>
          <tr class="highlight-row"><td>After Shobdo Sense &lt;fix&gt; (split INT8 ONNX, strictly zero-shot)</td><td class="num"><strong>${reval.after_cer_pct}%</strong></td><td class="num"><strong>${reval.after_wer_pct}%</strong></td><td class="num"><strong>${reval.after_exact_pct}%</strong></td><td class="num"><strong>${reval.after_chrf2}</strong></td></tr>
        </tbody>
      </table></div>` : "";

    root.innerHTML = `
      <h2 class="section-title">Shobdo Voice: Bangla phonology, GAN, and pruning ablations</h2>
      <p class="section-desc">Trained on <code>SPRINGLab/IndicTTS_Bengali</code> (CC-BY-4.0, 15.06 h dual-speaker studio recordings with recovered <code>utterance_id</code> gender labels) starting from <code>n4ze3m/tiny-voca</code>. Evaluated on unseen test sentences with independent <code>BanglaASR</code>.</p>
      ${buildVoiceSvg(asr)}
      <div class="table-wrap"><table class="data-table">
        <thead><tr><th>Model / ablation</th><th class="num">Sent.</th><th class="num">PER (↓)</th><th class="num">CER (↓)</th><th class="num">WER (↓)</th><th class="num">ড় flap</th><th class="num">ট retroflex</th></tr></thead>
        <tbody>${voiceRows}</tbody>
      </table></div>
      ${dualHtml}
      ${acousticHtml}
      ${edgeVoiceHtml}

      <h2 class="section-title" style="margin-top: 3rem;">Shobdo Sense: unified multi-task Bangla intelligence (${esc(sLabel)})</h2>
      <p class="section-desc">Architecture: ${esc(encDesc)} with 20-dim Bangla-Latin articulatory features + 8-layer KV-cached <code>google/flan-t5-small</code> decoder, 8,192 bilingual SentencePiece vocabulary, SWA cosine-tail weight soup, running at <strong>${s.onnx_export?.cpu_1t_tokens_per_sec ?? "n/a"} tok/s</strong> on 1 CPU thread.</p>
      <div class="table-wrap"><table class="data-table">
        <thead><tr><th>Held-out benchmark</th><th>Tag</th><th class="num">Items</th><th class="num">CER (↓)</th><th class="num">WER (↓)</th><th class="num">chrF++ (↑)</th><th>Task metric</th></tr></thead>
        <tbody>${senseRows}</tbody>
      </table></div>
      ${vashHtml}
      ${advHtml}
      ${ramblerHtml}
    `;
  } catch (err) {
    root.innerHTML = `<p class="status-line error">Failed to load benchmark telemetry: ${esc(err.message)}</p>`;
  }
}

initBenchmarks();
