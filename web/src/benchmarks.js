/**
 * Shobdo Benchmarks Explorer: renders all real Voice & Sense tables and live inline SVG charts
 * (Voice ablation, Vashantor vs 247M BanglaT5, Looped-Encoder depth scaling, Sense convergence)
 * from ./assets/metrics.json.
 * License: Apache-2.0
 */

import { $, esc, tableHtml, svgEl, svgWrap, svgTxt, svgTitle, svgGridX, svgGridY, svgLegend } from "./shared.js";

const PUB_BANGLAT5 = {
  Chittagong: { cer: 20.4, wer: 33.9, bleu: 44.0 },
  Noakhali: { cer: 18.6, wer: 32.1, bleu: 47.4 },
  Sylhet: { cer: 17.2, wer: 28.0, bleu: 51.1 },
  Barishal: { cer: 15.0, wer: 24.6, bleu: 53.5 },
  Mymensingh: { cer: 8.2, wer: 15.5, bleu: 69.1 },
};

const VOICE_ORDER = [
  ["human_recordings", "Human recordings (IndicTTS ref)", "Human studio recordings (IndicTTS Bengali reference)", "#475569"],
  ["step0_transplant", "Step 0 articulatory transplant", "Step 0: English to Bangla articulatory transplant (0 steps)", "#9a5b13"],
  ["ablation_naive_3k", "Ablation: literal grapheme G2P (3k)", "Ablation: Literal grapheme G2P (3k steps)", "#e18c90"],
  ["ablation_plain_3k", "Ablation: plain English copy (3k)", "Ablation: Plain English copy start (3k steps)", "#e18c90"],
  ["shobdo_v01_raw", "Shobdo Voice spectral raw", "Shobdo Voice spectral raw (no Polish)", "#c81d25"],
  ["shobdo_v01_polish", "Shobdo Voice spectral + Polish", "Shobdo Voice spectral + Bangla DSP Polish", "#6eb29c"],
  ["shobdo_v02_gan_raw", "Shobdo Voice adversarial GAN raw", "Shobdo Voice adversarial GAN raw", "#c81d25"],
  ["shobdo_v02_gan_polish", "Shobdo Voice adversarial GAN + Polish", "Shobdo Voice adversarial GAN + Bangla DSP Polish", "#0e6b50"],
  ["shobdo_lite_gan_polish", "Shobdo Voice Lite (3.94M SE-FiLM)", "Shobdo Voice Lite v0.2 (3.94M, pruned + dilated DW-conv + SE FiLM)", "#0b132b"],
];

const sectionTbl = (heading, cols, rows, extra = "") => `<h3 class="sub-heading">${heading}</h3>${extra}${tableHtml(cols, rows)}`;

function buildVoiceSvg(asr) {
  const rows = VOICE_ORDER.filter(([k]) => asr[k]?.overall?.per_pct !== undefined)
    .map(([k, label, , col]) => ({ label, per: Number(asr[k].overall.per_pct), cer: Number(asr[k].overall.cer_pct || 0), col }));
  if (!rows.length) return "";
  const W = 920, rowH = 38, top = 36, H = top + rows.length * rowH + 34, left = 310, chartW = W - left - 125;
  const xMax = Math.min(100, Math.ceil(Math.max(20, ...rows.map((r) => Math.max(r.per, r.cer))) / 10) * 10);
  let html = svgTitle("BanglaASR Phoneme Error Rate (solid) and Character Error Rate (thin lower bar, lower is better)") +
    svgGridX(left, chartW, top, H - 26, H - 8, 5, xMax, (v) => `${v.toFixed(0)}%`);
  rows.forEach((r, idx) => {
    const y = top + idx * rowH, pw = Math.max(2, (Math.min(r.per, xMax) / xMax) * chartW), cw = Math.max(2, (Math.min(r.cer, xMax) / xMax) * chartW);
    html += svgTxt(left - 12, y + 18, esc(r.label), { size: 13, anchor: "end" }) +
      svgEl("rect", { x: left, y: y + 5, width: pw.toFixed(1), height: 14, rx: 3, fill: r.col }) +
      svgEl("rect", { x: left, y: y + 21, width: cw.toFixed(1), height: 6, rx: 2, fill: "#0b132b", opacity: 0.24 }) +
      svgTxt((left + Math.max(pw, cw) + 8).toFixed(1), y + 18, `${r.per.toFixed(2)}% / ${r.cer.toFixed(2)}%`, { mono: true });
  });
  return svgWrap(W, H, "Shobdo Voice BanglaASR ablation chart", html);
}

function buildVashantorSvg(byReg, senseLabel) {
  const regions = Object.keys(PUB_BANGLAT5).filter((r) => byReg[r]);
  if (!regions.length) return "";
  const W = 920, H = 320, left = 56, right = 24, top = 46, bottom = 62, pw = W - left - right, ph = H - top - bottom;
  const yMax = Math.max(25, Math.ceil(Math.max(...regions.map((r) => Math.max(Number(byReg[r].cer_pct), PUB_BANGLAT5[r].cer))) / 5) * 5);
  let html = svgTitle(`Vashantor 5-region CER % (lower is better): Shobdo Sense (${senseLabel}) vs 247M BanglaT5 (~1 GB)`) +
    svgGridY(left, W - right, top, ph, 5, 0, yMax, (v) => `${v.toFixed(0)}%`);
  const gw = pw / regions.length, bw = Math.min(46, gw * 0.28);
  regions.forEach((reg, idx) => {
    const cx = left + (idx + 0.5) * gw, sCer = Number(byReg[reg].cer_pct), sAcc = Number(byReg[reg].region_acc_pct || 0), bCer = PUB_BANGLAT5[reg].cer;
    const sh = (sCer / yMax) * ph, bh = (bCer / yMax) * ph, sx = cx - bw - 4, bx = cx + 4, sy = top + ph - sh, by = top + ph - bh;
    html += svgEl("rect", { x: sx.toFixed(1), y: sy.toFixed(1), width: bw.toFixed(1), height: sh.toFixed(1), rx: 4, fill: "#0e6b50" }) +
      svgTxt((sx + bw / 2).toFixed(1), (sy - 6).toFixed(1), `${sCer.toFixed(1)}%`, { anchor: "middle", mono: true, weight: 700, fill: "#0e6b50" }) +
      svgTxt((sx + bw / 2).toFixed(1), (sy - 20).toFixed(1), `ID ${sAcc.toFixed(0)}%`, { size: 11, anchor: "middle", fill: "#475569" }) +
      svgEl("rect", { x: bx.toFixed(1), y: by.toFixed(1), width: bw.toFixed(1), height: bh.toFixed(1), rx: 4, fill: "#475569", opacity: 0.52 }) +
      svgTxt((bx + bw / 2).toFixed(1), (by - 6).toFixed(1), `${bCer.toFixed(1)}%`, { anchor: "middle", mono: true, fill: "#475569" }) +
      svgTxt(cx.toFixed(1), top + ph + 22, reg, { size: 13, anchor: "middle", weight: 700 });
  });
  html += svgLegend([
    { x: left, label: `Shobdo Sense (${senseLabel}, multi-task)`, fill: "#0e6b50" },
    { x: left + 350, label: "Published BanglaT5 (247M, single-task)", fill: "#475569", opacity: 0.52 },
  ], H - 14);
  return svgWrap(W, H, "Vashantor 5-region CER comparison against 247M BanglaT5", html);
}

function buildLoopSvg(loops) {
  if (!loops?.length) return "";
  const W = 920, H = 260, left = 58, right = 34, top = 40, bottom = 46, pw = W - left - right, ph = H - top - bottom;
  const yMax = Math.ceil(Math.max(20, ...loops.map((r) => Math.max(Number(r.banglatlit_cer_pct), Number(r.vashantor_cer_pct)))) / 5) * 5;
  let html = svgTitle(`Looped Encoder Depth Scaling (same weights evaluated at 1 to ${loops.length} recurrent depth loops; lower CER is better)`) +
    svgGridY(left, W - right, top, ph, 4, 0, yMax, (v) => `${v.toFixed(0)}%`);
  const ptsT = [], ptsV = [];
  loops.forEach((r, idx) => {
    const x = left + (loops.length === 1 ? pw / 2 : (idx / (loops.length - 1)) * pw);
    ptsT.push([x, top + ph - (Number(r.banglatlit_cer_pct) / yMax) * ph, Number(r.banglatlit_cer_pct)]);
    ptsV.push([x, top + ph - (Number(r.vashantor_cer_pct) / yMax) * ph, Number(r.vashantor_cer_pct)]);
    html += svgTxt(x.toFixed(1), top + ph + 22, `${r.loops} loop${r.loops > 1 ? "s" : ""} (${r.effective_encoder_layers}L)`, { size: 12.5, anchor: "middle", weight: 600 });
  });
  const pathOf = (pts) => pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
  for (const [pts, col, dy] of [[ptsV, "#c81d25", -9], [ptsT, "#0e6b50", 17]]) {
    html += svgEl("path", { d: pathOf(pts), fill: "none", stroke: col, "stroke-width": 2.5 });
    for (const [x, y, val] of pts) {
      html += svgEl("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 4.5, fill: col }) +
        svgTxt(x.toFixed(1), (y + dy).toFixed(1), `${val.toFixed(1)}%`, { size: 11.5, anchor: "middle", mono: true, fill: col });
    }
  }
  html += svgLegend([{ x: left, label: "Vashantor Dialect CER", fill: "#c81d25" }, { x: left + 190, label: "BanglaTLit CER", fill: "#0e6b50" }], H - 8);
  return svgWrap(W, H, "Looped encoder depth scaling curve", html);
}

function buildSenseConvergenceSvg(curve, senseMeta = {}) {
  if (!Array.isArray(curve) || curve.length < 2) return "";
  const parse = (k) => curve.filter((pt) => pt?.[k] !== undefined && pt[k] !== null && Number.isFinite(Number(pt[k]))).map((pt) => ({ step: Number(pt.step || 0), val: Number(pt[k]) }));
  const valPts = parse("val_nll"), trPts = parse("train_loss");
  if (valPts.length < 2 && trPts.length < 2) return "";
  const W = 920, H = 290, left = 64, right = 34, top = 44, bottom = 52, pw = W - left - right, ph = H - top - bottom;
  const maxStep = Math.max(1, ...valPts.map((p) => p.step), ...trPts.map((p) => p.step));
  const soupVal = senseMeta.soup_val_nll !== undefined && senseMeta.soup_val_nll !== null && Number.isFinite(Number(senseMeta.soup_val_nll)) ? Number(senseMeta.soup_val_nll) : null;
  const allVals = [...valPts.map((p) => p.val), ...trPts.map((p) => p.val), ...(soupVal !== null ? [soupVal] : [])];
  const rawMin = Math.min(...allVals), rawMax = Math.max(...allVals), padY = Math.max(0.12, (rawMax - rawMin) * 0.12);
  const yMin = Math.max(0, rawMin - padY), yMax = Math.max(yMin + 0.2, rawMax + padY);
  const mapX = (st) => left + (st / maxStep) * pw, mapY = (v) => top + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;
  const pathOf = (pts) => pts.map((p, i) => `${i === 0 ? "M" : "L"}${mapX(p.step).toFixed(1)},${mapY(p.val).toFixed(1)}`).join(" ");

  let html = svgTitle(`Shobdo Sense convergence trajectory (${maxStep.toLocaleString()} steps; lower NLL is better)`) +
    svgGridY(left, W - right, top, ph, 4, yMin, yMax, (v) => v.toFixed(2));
  for (let i = 0; i <= 4; i++) {
    const st = Math.round((maxStep * i) / 4);
    html += svgTxt(mapX(st).toFixed(1), top + ph + 20, st.toLocaleString(), { anchor: "middle", fill: "#475569" });
  }
  const legend = [];
  let lx = left;
  if (trPts.length >= 2) html += svgEl("path", { d: pathOf(trPts), fill: "none", stroke: "#475569", "stroke-width": 1.9, "stroke-dasharray": "5,4", opacity: 0.72 });
  if (valPts.length >= 2) {
    html += svgEl("path", { d: pathOf(valPts), fill: "none", stroke: "#0e6b50", "stroke-width": 2.6 });
    for (const pt of valPts) html += svgEl("circle", { cx: mapX(pt.step).toFixed(1), cy: mapY(pt.val).toFixed(1), r: 3.4, fill: "#0e6b50" });
    const last = valPts[valPts.length - 1], ex = mapX(last.step), ey = mapY(last.val);
    html += svgEl("circle", { cx: ex.toFixed(1), cy: ey.toFixed(1), r: 4.8, fill: "#0e6b50" }) +
      svgTxt((ex - 8).toFixed(1), Math.max(top + 14, ey - 10).toFixed(1), `val_nll ${last.val.toFixed(4)}`, { anchor: "end", mono: true, weight: 700, fill: "#0e6b50" });
    legend.push({ x: lx, label: "Validation NLL", fill: "#0e6b50" }); lx += 140;
  }
  if (trPts.length >= 2) { legend.push({ x: lx, label: "Training loss", fill: "#475569", kind: "line", dash: "5,4" }); lx += 140; }
  if (soupVal !== null) {
    const sx = mapX(maxStep), sy = mapY(soupVal);
    html += svgEl("circle", { cx: sx.toFixed(1), cy: sy.toFixed(1), r: 5, fill: "#c81d25", stroke: "#ffffff", "stroke-width": 1.5 }) +
      svgTxt((sx - 8).toFixed(1), Math.min(top + ph - 6, sy + 18).toFixed(1), `SWA ${soupVal.toFixed(4)}`, { anchor: "end", mono: true, weight: 700, fill: "#c81d25" });
    legend.push({ x: lx, label: "SWA weight soup", fill: "#c81d25", kind: "circle" });
  }
  return svgWrap(W, H, "Shobdo Sense training and validation NLL convergence curve", html + svgLegend(legend, H - 10));
}

async function initBenchmarks() {
  const root = $("bench-root"), tsEl = $("bench-ts");
  try {
    const resp = await fetch("./assets/metrics.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    if (tsEl) tsEl.textContent = data.generated_utc || "n/a";

    const v = data.voice || {}, s = data.sense || {}, asr = v.asr_eval || {}, sb = s.benchmarks || {}, adv = s.advanced_ablations || {};
    const voiceRows = VOICE_ORDER.filter(([k]) => asr[k]?.overall).map(([k, , label]) => {
      const ov = asr[k].overall, ca = ov.contrast_accuracy_pct || {};
      return `<tr${k === "shobdo_v02_gan_polish" ? ' class="highlight-row"' : ""}><td>${esc(label)}</td><td class="num">${ov.n_sentences}</td><td class="num"><strong>${ov.per_pct}%</strong></td><td class="num">${ov.cer_pct}%</td><td class="num">${ov.wer_pct}%</td><td class="num">${ca.retroflex_flap ?? "n/a"}%</td><td class="num">${ca.retroflex_t ?? "n/a"}%</td></tr>`;
    }).join("");

    const dualHtml = v.dual_asr_whisper_turbo
      ? sectionTbl("Secondary independent ASR cross-check (openai/whisper-large-v3-turbo)", ["System", ["Sentences", "num"], ["PER", "num"], ["CER", "num"], ["WER", "num"]],
          Object.entries(v.dual_asr_whisper_turbo).map(([k, m]) => `<tr><td class="mono-seq">${esc(k)}</td><td class="num">${m.n_sentences}</td><td class="num"><strong>${m.per_pct}%</strong></td><td class="num">${m.cer_pct}%</td><td class="num">${m.wer_pct}%</td></tr>`).join("")) : "";

    const acousticHtml = v.acoustic_metrics && Object.keys(v.acoustic_metrics).length
      ? sectionTbl("Objective acoustic fidelity against held-out studio waveforms", ["Checkpoint", ["Clips", "num"], ["DTW MCD (↓)", "num"], ["MR-STFT (↓)", "num"], ["Mel L1 (↓)", "num"], ["Duration MAE", "num"], ["Voiced F0 error", "num"]],
          Object.entries(v.acoustic_metrics).map(([k, m]) => `<tr><td class="mono-seq">${esc(k)}</td><td class="num">${m.n_sentences}</td><td class="num"><strong>${m.mcd_db} dB</strong></td><td class="num">${m.mr_stft_loss}</td><td class="num">${m.mel_l1}</td><td class="num">${m.duration_mae_pct}%</td><td class="num">${m.f0_mean_err_semitones ?? "n/a"} st</td></tr>`).join("")) : "";

    const vx = v.onnx_export, vl = v.onnx_export_lite;
    const vlParams = vl?.params ? `${(vl.params / 1e6).toFixed(2)}M` : "3.94M";
    const edgeVoiceHtml = vx ? sectionTbl("Edge ONNX footprint and 1-thread CPU synthesis speed", ["Variant", "File", ["Parameters", "num"], ["ONNX size", "num"], ["1-thread CPU RTF", "num"]],
      `<tr><td>Full flagship (all 11 blocks)</td><td class="mono-seq">${esc(vx.file)}</td><td class="num">4.53M</td><td class="num">${vx.size_mb} MB</td><td class="num"><strong>${vx.cpu_1t_realtime_factor}× real-time</strong></td></tr>` +
      (vl ? `<tr class="highlight-row"><td>Pruned Lite SE-FiLM (0 acoustic attn)</td><td class="mono-seq">${esc(vl.file)}</td><td class="num">${vlParams}</td><td class="num">${vl.size_mb} MB</td><td class="num"><strong>${vl.cpu_1t_realtime_factor}× real-time</strong></td></tr>` : "")) : "";

    const sLabel = `${s.params ? (s.params / 1e6).toFixed(2) + "M" : "37.36M"}, ${s.onnx_export?.total_mb ?? "39"} MB INT8`;
    const encCfg = s.config || s.onnx_export?.config || {};
    const encDesc = encCfg.enc_layers && encCfg.enc_loops ? `${encCfg.enc_layers}×${encCfg.enc_loops} looped encoder (${encCfg.enc_layers * encCfg.enc_loops} effective layers, d_ff=${encCfg.enc_d_ff || 1536})` : "3×4 looped encoder (12 effective layers)";

    const senseRows = [
      ["banglatlit_bn", "BanglaTLit official test", "<bn>", (m) => `Exact: ${m.exact_pct}%`],
      ["aksharantar_bn", "Aksharantar held-out", "<bn>", (m) => `Exact: ${m.exact_pct}%`],
      ["code_mix", "Code-Mixed BN+EN", "<mix>", (m) => `EN preserved: ${m.english_preservation_pct ?? "n/a"}%`],
      ["asr_fix", "ASR / spelling repair", "<fix>", (m) => `WER ${m.wer_before_repair_pct ?? "n/a"}% -> ${m.wer_pct}% · Exact: ${m.exact_pct}%`],
      ["vashantor_dialect_bn", "Vashantor 5-region dialect (Bangla)", "<dialect>", (m) => `Region ID: ${m.region_acc_pct}% · EN chrF++: ${m.english_gloss_chrf2 ?? "n/a"}`],
      ["vashantor_dialect_bl", "Vashantor 5-region dialect (Banglish)", "<dialect>", (m) => `Region ID: ${m.region_acc_pct}%`],
    ].filter(([k]) => sb[k]).map(([k, label, tag, fn]) => {
      const m = sb[k];
      return `<tr><td>${esc(label)}</td><td class="mono-seq">${esc(tag)}</td><td class="num">${m.n}</td><td class="num"><strong>${m.cer_pct}%</strong></td><td class="num">${m.wer_pct}%</td><td class="num">${m.chrf2}</td><td>${esc(fn(m))}</td></tr>`;
    }).join("");

    const vashByReg = sb.vashantor_dialect_bn?.by_region || {};
    const vashHtml = Object.keys(vashByReg).length
      ? sectionTbl("Vashantor 5-region breakdown vs published 247M BanglaT5 (~1 GB)", ["Region", ["Shobdo CER", "num"], ["Shobdo WER", "num"], ["Shobdo BLEU", "num"], ["Region ID", "num"], ["BanglaT5 (CER / WER / BLEU)", "num"]],
          Object.keys(PUB_BANGLAT5).filter((r) => vashByReg[r]).map((r) => {
            const m = vashByReg[r], p = PUB_BANGLAT5[r];
            return `<tr><td><strong>${r}</strong></td><td class="num"><strong>${m.cer_pct}%</strong></td><td class="num">${m.wer_pct}%</td><td class="num">${m.bleu}</td><td class="num">${m.region_acc_pct}%</td><td class="num">${p.cer}% / ${p.wer}% / ${p.bleu}</td></tr>`;
          }).join(""), buildVashantorSvg(vashByReg, sLabel)) : "";

    let advHtml = "";
    const convSvg = buildSenseConvergenceSvg(s.training_curve, s);
    if (convSvg) advHtml += `<h3 class="sub-heading">Training and validation NLL convergence</h3>${convSvg}`;
    const loopAbl = adv.loop_depth_ablation || s.loop_depth_ablation;
    if (loopAbl?.length) {
      advHtml += sectionTbl(`Looped encoder depth scaling (evaluating trained weights at 1 to ${loopAbl.length} loops)`,
        [["Loops", "num"], ["Eff. layers", "num"], ["BanglaTLit CER", "num"], ["BanglaTLit chrF++", "num"], ["Vashantor CER", "num"], ["Vashantor BLEU", "num"], ["Region ID", "num"]],
        loopAbl.map((r) => `<tr><td class="num">${r.loops}</td><td class="num">${r.effective_encoder_layers}</td><td class="num"><strong>${r.banglatlit_cer_pct}%</strong></td><td class="num">${r.banglatlit_chrf2}</td><td class="num"><strong>${r.vashantor_cer_pct}%</strong></td><td class="num">${r.vashantor_bleu}</td><td class="num">${r.vashantor_region_acc_pct}%</td></tr>`).join(""), buildLoopSvg(loopAbl));
    }
    const beam = adv.beam_search_eval || s.beam_search_eval;
    if (beam) {
      const sg = s.benchmarks_greedy || sb;
      const bv = beam.vashantor_dialect_bn_beam4, bt = beam.banglatlit_bn_beam4, gv = sg.vashantor_dialect_bn, gt = sg.banglatlit_bn;
      advHtml += sectionTbl("Beam-4 decoding vs fast greedy decoding", ["Benchmark", ["Greedy CER", "num"], ["Beam-4 CER", "num"], ["Greedy BLEU / chrF++", "num"], ["Beam-4 BLEU / chrF++", "num"]],
        (bv ? `<tr><td>Vashantor 5-region dialect</td><td class="num">${gv?.cer_pct ?? "n/a"}%</td><td class="num"><strong>${bv.cer_pct}%</strong></td><td class="num">${gv?.bleu ?? "n/a"} / ${gv?.chrf2 ?? "n/a"}</td><td class="num"><strong>${bv.bleu} / ${bv.chrf2}</strong></td></tr>` : "") +
        (bt ? `<tr><td>BanglaTLit official test</td><td class="num">${gt?.cer_pct ?? "n/a"}%</td><td class="num"><strong>${bt.cer_pct}%</strong></td><td class="num">${gt?.chrf2 ?? "n/a"}</td><td class="num"><strong>${bt.chrf2}</strong></td></tr>` : ""));
    }
    const qa = adv.int8_quantization_audit || s.int8_quantization_audit;
    if (qa && Object.keys(qa).length) {
      advHtml += sectionTbl("Full-benchmark INT8 ONNX vs FP32 PyTorch quantization fidelity audit", ["Task", ["Items", "num"], ["FP32 CER", "num"], ["INT8 ONNX CER", "num"], ["Delta CER", "num"], ["chrF++ (FP32 -> INT8)", "num"]],
        Object.entries(qa).map(([k, m]) => `<tr><td class="mono-seq">${esc(k)}</td><td class="num">${m.n}</td><td class="num">${m.fp32_cer_pct}%</td><td class="num"><strong>${m.int8_cer_pct}%</strong></td><td class="num">${m.delta_cer_pct >= 0 ? "+" : ""}${m.delta_cer_pct}%</td><td class="num">${m.fp32_chrf2} -> ${m.int8_chrf2}</td></tr>`).join(""));
    }

    const re = data.rambler_eval;
    const ramblerHtml = re ? sectionTbl(`Zero-shot real-world dictation transfer (Rambler-Bangla, ${re.n} utterances)`, ["Stage", ["CER (↓)", "num"], ["WER (↓)", "num"], ["Exact match (↑)", "num"], ["chrF++ (↑)", "num"]],
      `<tr><td>Before Shobdo Sense &lt;fix&gt; (raw noisy dictation)</td><td class="num">${re.before_cer_pct}%</td><td class="num">${re.before_wer_pct}%</td><td class="num">${re.before_exact_pct ?? "n/a"}%</td><td class="num">${re.before_chrf2 ?? "n/a"}</td></tr>` +
      `<tr class="highlight-row"><td>After Shobdo Sense &lt;fix&gt; (split INT8 ONNX, strictly zero-shot)</td><td class="num"><strong>${re.after_cer_pct}%</strong></td><td class="num"><strong>${re.after_wer_pct}%</strong></td><td class="num"><strong>${re.after_exact_pct}%</strong></td><td class="num"><strong>${re.after_chrf2}</strong></td></tr>`) : "";

    const v2 = data.voice_v2 || {}, s2 = data.sense_v2 || {}, e1 = data.ear_v1 || {}, r1 = data.read_v1 || {};
    let v1PlatformHtml = "";
    const v2Rows = [];
    if (v2.phonology_v2_alignment_lift) {
      const al = v2.phonology_v2_alignment_lift;
      v2Rows.push(`<tr><td>Phonology v2.0 + 10-Stage Norm Alignment</td><td class="num">${al.v1_accept_pct}% -> <strong>${al.v2_accept_pct}%</strong></td><td>${al.n_clips} real IndicTTS clips</td></tr>`);
    }
    if (v2.voice_v2_verification) {
      const vv = v2.voice_v2_verification;
      const v2Per = v2.lite_v2?.eval?.bangla_asr_safe_int8?.per_pct ?? v2.lite_v2?.eval?.bangla_asr_fp32?.overall?.per_pct;
      v2Rows.push(`<tr class="highlight-row"><td>Shobdo Voice v2.0 Lite Safe-INT8 (bn-IN + bn-BD)</td><td class="num"><strong>${vv.onnx_safe_int8_mb} MB</strong> · ${vv.cpu_1t_rtf}x 1T RTF</td><td>${v2Per !== undefined ? `Held-out PER: ${v2Per}% · ` : ""}${vv.excluded_dsp_nodes} DSP nodes in FP32</td></tr>`);
    }
    if (s2.loop2_region_id_acc_pct !== undefined) {
      const s2Mb = s2.export_pure_int8?.total_mb ?? ((s2.export_pure_int8?.enc_io_mb || 0) + (s2.export_pure_int8?.enc_step_mb || 0)).toFixed(2);
      v2Rows.push(`<tr><td>Shobdo Sense v2.0 (10-Mode + Loop-2 Region Head)</td><td class="num"><strong>${s2.loop2_region_id_acc_pct}%</strong> Loop-2 RegID</td><td>${s2Mb} MB Pure-INT8 · ${s2.leakage_violations ?? 0} leakage violations</td></tr>`);
    }
    if (e1.onnx_export) {
      const fl = e1.benchmarks_streaming_int8?.fleurs_bn_test || e1.benchmarks_fp32?.fleurs_bn_test;
      v2Rows.push(`<tr><td>Shobdo Ear FC22 (Streaming 16 kHz Bangla ASR)</td><td class="num"><strong>${e1.onnx_export.size_mb} MB</strong> · ${e1.cpu_1t_rtf} 1T RTF</td><td>${e1.cpu_1t_chunk_320ms_latency_ms} ms/320ms chunk${fl ? ` · FLEURS WER: ${fl.wer_pct}%` : ""} · 0 ConvInteger</td></tr>`);
    }
    if (r1.onnx_export) {
      const ui = r1.benchmarks_int8?.ui_screenshots, pr = r1.benchmarks_int8?.printed_multifont, ts = r1.tesseract_ben_baseline?.printed_multifont;
      v2Rows.push(`<tr><td>Shobdo Read (DBNet-Lite + SGM-Stripped SVTR OCR)</td><td class="num"><strong>${r1.onnx_export.total_mb} MB</strong> · ${r1.cpu_1t_page_10lines_total_ms} ms/page</td><td>${ui ? `UI CER: ${ui.cer_pct}% · ` : ""}${pr ? `Print CER: ${pr.cer_pct}%` : "0 SGM nodes"}${ts ? ` (vs Tesseract ${ts.cer_pct}%)` : ""}</td></tr>`);
    }
    if (v2Rows.length) {
      v1PlatformHtml = `<h2 class="section-title" style="margin-top: 3rem;">Shobdo v1.0 Four-Modality Edge Platform Telemetry</h2>` +
        `<p class="section-desc">Live GPU-verified metrics across Voice v2.0 (bn-IN + bn-BD), Sense v2.0 (10 modes), Ear FC22 streaming ASR, and Read Bangla OCR, all strictly under 30 MB per ONNX shard.</p>` +
        tableHtml(["Modality / Milestone", ["Primary Metric", "num"], "Edge & Held-Out Details"], v2Rows.join(""));
    }

    root.innerHTML = `${v1PlatformHtml}<h2 class="section-title" style="margin-top: 2.5rem;">Shobdo Voice: Bangla phonology, GAN, and pruning ablations</h2>
      <p class="section-desc">Trained on <code>SPRINGLab/IndicTTS_Bengali</code> (CC-BY-4.0, 15.06 h dual-speaker studio recordings with recovered <code>utterance_id</code> gender labels) starting from <code>n4ze3m/tiny-voca</code>. Evaluated on unseen test sentences with independent <code>BanglaASR</code>.</p>
      ${buildVoiceSvg(asr)}${tableHtml(["Model / ablation", ["Sent.", "num"], ["PER (↓)", "num"], ["CER (↓)", "num"], ["WER (↓)", "num"], ["ড় flap", "num"], ["ট retroflex", "num"]], voiceRows)}${dualHtml}${acousticHtml}${edgeVoiceHtml}
      <h2 class="section-title" style="margin-top: 3rem;">Shobdo Sense: unified multi-task Bangla intelligence (${esc(sLabel)})</h2>
      <p class="section-desc">Architecture: ${esc(encDesc)} with 20-dim Bangla-Latin articulatory features + 8-layer KV-cached <code>google/flan-t5-small</code> decoder, 8,192 bilingual SentencePiece vocabulary, SWA cosine-tail weight soup, running at <strong>${s.onnx_export?.cpu_1t_tokens_per_sec ?? "n/a"} tok/s</strong> on 1 CPU thread.</p>
      ${tableHtml(["Held-out benchmark", "Tag", ["Items", "num"], ["CER (↓)", "num"], ["WER (↓)", "num"], ["chrF++ (↑)", "num"], "Task metric"], senseRows)}${vashHtml}${advHtml}${ramblerHtml}`;
  } catch (err) {
    root.innerHTML = `<p class="status-line error">Failed to load benchmark telemetry: ${esc(err.message)}</p>`;
  }
}

initBenchmarks();
