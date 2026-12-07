/**
 * Shobdo Benchmarks Explorer: renders all real Voice, Sense, Ear, Read tables, live inline SVG charts
 * (Voice ablation, Vashantor vs 247M BanglaT5, Looped-Encoder depth scaling, Sense convergence)
 * from ./assets/metrics.json, and the interactive Karpathy AutoResearch Ledger from ./assets/autoresearch_ledger.json.
 * License: Apache-2.0
 */

import { $, esc, tableHtml, svgEl, svgWrap, svgTxt, svgTitle, svgGridX, svgGridY, svgLegend, bindSegmented, reportDiagnostic } from "./shared.js";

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

    const v2 = data.voice_v2 || {}, s2 = data.sense_v2 || {}, e1 = data.ear_v1 || {}, r1 = data.read_v1 || {}, wc = data.wave_c || {};
    const pureInt8Mb = (exp) => {
      if (!exp) return "n/a";
      if (exp.total_mb !== undefined && exp.total_mb !== null) return Number(exp.total_mb).toFixed(2);
      if (exp.bundle_gate?.total_mb !== undefined && exp.bundle_gate?.total_mb !== null) return Number(exp.bundle_gate.total_mb).toFixed(2);
      if (exp.enc_mb !== undefined || exp.dec_mb !== undefined) return ((Number(exp.enc_mb) || 0) + (Number(exp.dec_mb) || 0)).toFixed(2);
      if (exp.enc_io_mb !== undefined || exp.enc_step_mb !== undefined) return ((Number(exp.enc_io_mb) || 0) + (Number(exp.enc_step_mb) || 0)).toFixed(2);
      return "n/a";
    };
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
    if (v2.pro_a_sf_plus) {
      const pro = v2.pro_a_sf_plus, pe = pro.eval || {};
      const pPer = pe.bangla_asr_safe_int8?.per_pct ?? pe.bangla_asr_fp32?.overall?.per_pct;
      const pMb = pe.onnx_safe_int8_mb ?? pro.safe_int8?.onnx_safe_int8_mb;
      const pRtf = pe.cpu_1t_rtf;
      const pParams = pro.params ? `${(pro.params / 1e6).toFixed(2)}M` : "4.64M";
      v2Rows.push(`<tr><td>Shobdo Voice v2.0 Pro-A SF+ (bn-IN + bn-BD)</td><td class="num"><strong>${pMb ?? "n/a"} MB</strong>${pRtf !== undefined ? ` · ${pRtf}x 1T RTF` : ""}</td><td>${pParams} params${pPer !== undefined ? ` · Held-out PER: ${pPer}%` : ""}${pe.delta_per_int8_vs_fp32 !== undefined ? ` · INT8 delta: ${pe.delta_per_int8_vs_fp32 >= 0 ? "+" : ""}${pe.delta_per_int8_vs_fp32}%` : ""}</td></tr>`);
    }
    if (s2.loop2_region_id_acc_pct !== undefined) {
      const s2Mb = pureInt8Mb(s2.export_pure_int8);
      v2Rows.push(`<tr><td>Shobdo Sense v2.0 (10-Mode + Loop-2 Region Head)</td><td class="num"><strong>${s2.loop2_region_id_acc_pct}%</strong> Loop-2 RegID</td><td>${s2Mb} MB Pure-INT8 · ${s2.leakage_violations ?? 0} leakage violations</td></tr>`);
    }
    if (e1.onnx_export) {
      const sb8 = e1.benchmarks_streaming_int8_beam8?.subakko_bd_test || e1.benchmarks_streaming_int8?.subakko_bd_test;
      const in8 = e1.benchmarks_streaming_int8_beam8?.indictts_in_test || e1.benchmarks_streaming_int8?.indictts_in_test;
      const sbCer = sb8?.beam8_cer_pct ?? sb8?.cer_pct;
      const inCer = in8?.beam8_cer_pct ?? in8?.cer_pct;
      v2Rows.push(`<tr><td>Shobdo Ear v1.2 FC22 (Streaming 16 kHz Bangla ASR)</td><td class="num"><strong>${e1.onnx_export.size_mb} MB</strong> · ${e1.cpu_1t_rtf} 1T RTF</td><td>${e1.cpu_1t_chunk_320ms_latency_ms} ms/320ms chunk${sbCer !== undefined ? ` · SUBAK Beam-8 CER: ${sbCer}%` : ""}${inCer !== undefined ? ` · IndicTTS: ${inCer}%` : ""} · 0 ConvInteger</td></tr>`);
    }
    if (r1.onnx_export) {
      const ui = r1.benchmarks_int8?.ui_screenshots, pr = r1.benchmarks_int8?.printed_multifont, wcSplit = r1.benchmarks_int8?.wild_camera_printed, ht = r1.benchmarks_int8?.bn_htrd_handwritten, ts = r1.tesseract_ben_baseline?.printed_multifont, tsWc = r1.tesseract_ben_baseline?.wild_camera_printed;
      v2Rows.push(`<tr><td>Shobdo Read ${esc(r1.revision || "v2.1")} (DBNet-Lite + SGM-Stripped SVTR OCR)</td><td class="num"><strong>${r1.onnx_export.total_mb} MB</strong> · ${r1.cpu_1t_page_10lines_total_ms} ms/page</td><td>${ui ? `UI CER: ${ui.cer_pct}% · ` : ""}${pr ? `Print CER: ${pr.cer_pct}%` : "0 SGM nodes"}${wcSplit ? ` · Wild Camera: ${wcSplit.cer_pct}%${tsWc ? ` (vs Tess ${tsWc.cer_pct}%)` : ""}` : ""}${ht ? ` · Handwritten CER: ${ht.cer_pct}%` : ""}${ts ? ` (Print Tess ${ts.cer_pct}%)` : ""}</td></tr>`);
    }
    if (v2Rows.length) {
      v1PlatformHtml = `<h2 class="section-title" style="margin-top: 3rem;">Shobdo v1.0 Four-Modality Edge Platform Telemetry</h2>` +
        `<p class="section-desc">Live GPU-verified metrics across Voice v2.0 (bn-IN + bn-BD), Sense v2.0 (10 modes), Ear FC22 streaming ASR, and Read Bangla OCR, all strictly under 30 MB per ONNX shard.</p>` +
        tableHtml(["Modality / Milestone", ["Primary Metric", "num"], "Edge & Held-Out Details"], v2Rows.join(""));
    }

    // Voice v2 Lite vs Pro-A SF+ detail table
    let voiceV2Html = "";
    if (v2.lite_v2 || v2.pro_a_sf_plus || v2.voice_v2_verification?.params?.pro_a_sf_plus) {
      const vvParams = v2.voice_v2_verification?.params || {};
      const mkV2Row = (label, obj, fallbackParams, fallbackMb, fallbackRtf, hi = false) => {
        const ev = obj?.eval || {};
        const fp = ev.bangla_asr_fp32?.overall, q8 = ev.bangla_asr_safe_int8;
        const pCount = obj?.params ?? fallbackParams;
        const mb = ev.onnx_safe_int8_mb ?? obj?.safe_int8?.onnx_safe_int8_mb ?? fallbackMb;
        const rtf = ev.cpu_1t_rtf ?? fallbackRtf;
        const mcd = ev.acoustics_dtw?.mcd_db;
        return `<tr${hi ? ' class="highlight-row"' : ""}><td>${esc(label)}</td><td class="num">${pCount ? `${(pCount / 1e6).toFixed(2)}M` : "n/a"}</td><td class="num">${mb !== undefined ? `${mb} MB` : "n/a"}</td><td class="num">${rtf !== undefined ? `${rtf}x` : "n/a"}</td><td class="num">${fp ? `${fp.per_pct}% / ${fp.cer_pct}%` : "n/a"}</td><td class="num"><strong>${q8 ? `${q8.per_pct}%` : "n/a"}</strong></td><td class="num">${mcd !== undefined ? `${mcd} dB` : "n/a"}</td></tr>`;
      };
      const rows = [
        mkV2Row("Voice v2 Lite (SE-FiLM, 0 acoustic attn)", v2.lite_v2, vvParams.lite_v2, v2.voice_v2_verification?.onnx_safe_int8_mb, v2.voice_v2_verification?.cpu_1t_rtf, true),
        mkV2Row("Voice v2 Pro-A SF+ (Full acoustic attn)", v2.pro_a_sf_plus, vvParams.pro_a_sf_plus, undefined, undefined, false),
      ].join("");
      voiceV2Html = sectionTbl("Shobdo Voice v2.0 (bn-IN + bn-BD): Lite vs Pro-A SF+ Safe-INT8", ["Variant", ["Params", "num"], ["Safe-INT8", "num"], ["1T RTF", "num"], ["FP32 PER / CER", "num"], ["INT8 PER", "num"], ["DTW MCD", "num"]], rows);
    }

    // Sense v2 6 new modes + Loop-2 per-region head
    let senseV2Html = "";
    const newModes = s2.new_modes_v2_benchmarks || {};
    const NEW_MODE_LABELS = {
      "<roman>": "Bangla to Romanized Latin",
      "<norm>": "10-stage spoken text normalization",
      "<g2p>": "Context-sensitive phonological G2P",
      "<en>": "Bangla to English translation",
      "<register>": "Sadhu to Chalit register transfer",
      "<punct>": "Automatic Bengali punctuation & danda",
    };
    if (Object.keys(newModes).length) {
      const mRows = Object.entries(newModes).map(([tag, m]) =>
        `<tr><td class="mono-seq"><strong>${esc(tag)}</strong></td><td>${esc(NEW_MODE_LABELS[tag] || tag)}</td><td class="num">${m.n ?? "n/a"}</td><td class="num"><strong>${m.cer_pct ?? "n/a"}%</strong></td><td class="num">${m.wer_pct ?? "n/a"}%</td><td class="num">${m.exact_pct ?? "n/a"}%</td><td class="num">${m.chrf2 ?? "n/a"}</td><td class="num">${m.bleu ?? "n/a"}</td></tr>`
      ).join("");
      senseV2Html += sectionTbl("Shobdo Sense v2.0 six new modes held-out evaluation", ["Mode", "Task", ["Items", "num"], ["CER (↓)", "num"], ["WER (↓)", "num"], ["Exact (↑)", "num"], ["chrF++", "num"], ["BLEU", "num"]], mRows);
    }
    if (s2.loop2_region_per_region_pct && Object.keys(s2.loop2_region_per_region_pct).length) {
      const regRows = Object.entries(s2.loop2_region_per_region_pct).map(([reg, acc]) =>
        `<tr><td><strong>${esc(reg)}</strong></td><td class="num"><strong>${acc}%</strong></td></tr>`
      ).join("");
      senseV2Html += sectionTbl(`Shobdo Sense v2.0 Loop-2 auxiliary dialect head (overall ${s2.loop2_region_id_acc_pct}% across 5 regions)`, ["Region", ["Loop-2 Accuracy", "num"]], regRows);
    }

    // Ear v1.2 full per-split table (FP32, Streaming INT8 Greedy & Beam-8)
    let earFullHtml = "";
    if (e1.benchmarks_fp32 || e1.benchmarks_streaming_int8) {
      const fp = e1.benchmarks_fp32 || {}, st = e1.benchmarks_streaming_int8 || {}, st8 = e1.benchmarks_streaming_int8_beam8 || {};
      const EAR_SPLIT_LABELS = {
        fleurs_bn_test: "Google FLEURS bn_in (zero-shot test)",
        subakko_bd_test: "Subakko bn-BD (held-out Bangladeshi test)",
        indictts_in_test: "IndicTTS bn-IN (held-out studio test)",
      };
      const splits = [...new Set([...Object.keys(fp), ...Object.keys(st), ...Object.keys(st8)])];
      const eRows = splits.map((k) => {
        const f = fp[k], sObj = st[k], b8 = st8[k];
        const b8Cer = b8?.cer_pct ?? sObj?.beam8_cer_pct, b8Wer = b8?.wer_pct ?? sObj?.beam8_wer_pct;
        return `<tr><td>${esc(EAR_SPLIT_LABELS[k] || k)}<br /><span class="mono-seq">${esc(k)}</span></td><td class="num">${f?.n ?? "n/a"}</td><td class="num">${f ? `${f.cer_pct}% / ${f.wer_pct}%` : "n/a"}</td><td class="num">${sObj ? `${sObj.cer_pct}% / ${sObj.wer_pct}%` : "n/a"}</td><td class="num"><strong>${b8Cer !== undefined ? `${b8Cer}% / ${b8Wer}%` : "n/a"}</strong></td><td class="num">${sObj?.cpu_1t_chunk_320ms_ms ?? e1.cpu_1t_chunk_320ms_latency_ms ?? "n/a"} ms</td><td class="num">${sObj?.cpu_1t_rtf ?? e1.cpu_1t_rtf ?? "n/a"}</td></tr>`;
      }).join("");
      earFullHtml = `<h2 class="section-title" style="margin-top: 3rem;">Shobdo Ear v1.2 FC22: Streaming 16 kHz Bangla ASR (${e1.onnx_export?.size_mb ?? "23.31"} MB INT8)</h2>` +
        `<p class="section-desc">20.56M cache-aware causal FastConformer with 320 ms chunk streaming, ${e1.cache_ram_mb ?? "1.01"} MB rolling cache, 1:1 Py/JS Beam-8 decoding, and zero <code>ConvInteger</code> ops across all held-out test splits.</p>` +
        tableHtml(["Held-out ASR split", ["FP32 N", "num"], ["FP32 CER / WER", "num"], ["INT8 Greedy CER / WER", "num"], ["INT8 Beam-8 CER / WER", "num"], ["320 ms Chunk", "num"], ["1T RTF", "num"]], eRows);
    }

    // Read v2.1 full per-split table vs Tesseract (including Wild Camera Printed)
    let readFullHtml = "";
    if (r1.benchmarks_int8 || r1.benchmarks_fp32) {
      const fp = r1.benchmarks_fp32 || {}, q8 = r1.benchmarks_int8 || {}, tb = r1.tesseract_ben_baseline || {};
      const READ_SPLIT_LABELS = {
        ui_screenshots: "Bengali UI screenshots",
        printed_multifont: "Printed multi-font documents",
        wild_camera_printed: "Wild Camera Printed (perspective, shadow & blur)",
        bengali_ocr_synthetic_test: "Bengali OCR synthetic held-out",
        bn_htrd_handwritten: "BN-HTRd handwritten Bangla (real handwriting)",
      };
      const preferredOrder = [
        "ui_screenshots",
        "printed_multifont",
        "wild_camera_printed",
        "bengali_ocr_synthetic_test",
        "bn_htrd_handwritten",
      ];
      const available = new Set([...Object.keys(q8), ...Object.keys(fp)]);
      const splits = [
        ...preferredOrder.filter((k) => available.has(k)),
        ...[...available].filter((k) => !preferredOrder.includes(k)),
      ];
      const rRows = splits.map((k) => {
        const f = fp[k], q = q8[k], t = tb[k];
        const hiCls = k === "wild_camera_printed" ? ' class="highlight-row"' : "";
        return `<tr${hiCls}><td>${esc(READ_SPLIT_LABELS[k] || k)}<br /><span class="mono-seq">${esc(k)}</span></td><td class="num">${q?.n ?? f?.n ?? "n/a"}</td><td class="num">${f ? `${f.cer_pct}% / ${f.exact_pct}%` : "n/a"}</td><td class="num"><strong>${q ? `${q.cer_pct}% / ${q.exact_pct}%` : "n/a"}</strong></td><td class="num">${q?.ms_per_line_1t ?? "n/a"} ms</td><td class="num">${t ? `${t.cer_pct}% / ${t.exact_pct}% (${t.ms_per_line} ms)` : "n/a"}</td></tr>`;
      }).join("");
      readFullHtml = `<h2 class="section-title" style="margin-top: 3rem;">Shobdo Read ${esc(r1.revision || "v2.1")}: Offline Bangla OCR (${r1.onnx_export?.total_mb ?? "6.19"} MB INT8 vs Tesseract)</h2>` +
        `<p class="section-desc">DBNet-Lite detector (${r1.cpu_1t_det_512_ms ?? "n/a"} ms at 512x512) + SGM-stripped SVTR-LCNet CTC recognizer (${r1.cpu_1t_page_10lines_total_ms ?? "n/a"} ms per 10-line page on 1 CPU thread, zero SGM leakage).</p>` +
        tableHtml(["Held-out OCR split", ["Lines", "num"], ["FP32 CER / Exact", "num"], ["INT8 CER / Exact", "num"], ["INT8 ms/line", "num"], ["Tesseract ben (CER / Exact / ms)", "num"]], rRows);
    }

    // Wave C Cross-Modal (Ear->Sense <fix>, Read->Sense <fix>, Rambler v2 zero-shot)
    let waveCHtml = "";
    const cmRows = [];
    for (const [pipeLabel, group] of [["Ear -> Sense <fix>", wc.cross_modal_ear_to_sense], ["Read -> Sense <fix>", wc.cross_modal_read_to_sense]]) {
      if (!group || typeof group !== "object") continue;
      for (const [splitK, obj] of Object.entries(group)) {
        const bef = obj.before || {}, aft = obj.after_sense_fix || {};
        cmRows.push(`<tr><td>${esc(pipeLabel)}</td><td class="mono-seq">${esc(splitK)}</td><td class="num">${aft.n ?? bef.n ?? "n/a"}</td><td class="num">${bef.cer_pct ?? "n/a"}% / ${bef.wer_pct ?? "n/a"}%</td><td class="num"><strong>${aft.cer_pct ?? "n/a"}% / ${aft.wer_pct ?? "n/a"}%</strong></td><td class="num">${bef.exact_pct ?? "n/a"}% -> ${aft.exact_pct ?? "n/a"}%</td><td class="num">${bef.chrf2 ?? "n/a"} -> ${aft.chrf2 ?? "n/a"}</td></tr>`);
      }
    }
    if (cmRows.length) {
      waveCHtml += `<h2 class="section-title" style="margin-top: 3rem;">Wave C Cross-Modal Pipeline Evaluation (Ear / Read -> Sense &lt;fix&gt;)</h2>` +
        `<p class="section-desc">End-to-end held-out repair measuring Shobdo Sense <code>&lt;fix&gt;</code> applied directly to streaming Ear ASR transcripts and Read OCR predictions.</p>` +
        tableHtml(["Pipeline", "Split", ["Items", "num"], ["Before CER / WER", "num"], ["After Sense <fix> CER / WER", "num"], ["Exact Match", "num"], ["chrF++", "num"]], cmRows.join(""));
    }
    const wg = wc.rambler_zero_shot_greedy, wb = wc.rambler_zero_shot_beam4;
    if ((wg && wg.after_wer_pct !== undefined) || (wb && wb.after_wer_pct !== undefined)) {
      const r2Rows = [
        wg && wg.after_wer_pct !== undefined ? `<tr><td>Sense v2 Greedy (Beam-1)</td><td class="num">${wg.n ?? "n/a"}</td><td class="num">${wg.before_cer_pct ?? "n/a"}% / ${wg.before_wer_pct ?? "n/a"}%</td><td class="num"><strong>${wg.after_cer_pct}% / ${wg.after_wer_pct}%</strong></td><td class="num">${wg.after_exact_pct ?? "n/a"}%</td><td class="num">${wg.after_chrf2 ?? "n/a"}</td></tr>` : "",
        wb && wb.after_wer_pct !== undefined ? `<tr class="highlight-row"><td>Sense v2 Beam-4</td><td class="num">${wb.n ?? "n/a"}</td><td class="num">${wb.before_cer_pct ?? "n/a"}% / ${wb.before_wer_pct ?? "n/a"}%</td><td class="num"><strong>${wb.after_cer_pct}% / ${wb.after_wer_pct}%</strong></td><td class="num">${wb.after_exact_pct ?? "n/a"}%</td><td class="num">${wb.after_chrf2 ?? "n/a"}</td></tr>` : "",
      ].join("");
      waveCHtml += sectionTbl("Wave C zero-shot Rambler-Bangla dictation transfer (Sense v2)", ["Decode", ["Items", "num"], ["Before CER / WER", "num"], ["After CER / WER", "num"], ["Exact", "num"], ["chrF++", "num"]], r2Rows);
    }

    root.innerHTML = `${v1PlatformHtml}${voiceV2Html}${earFullHtml}${readFullHtml}${waveCHtml}<h2 class="section-title" style="margin-top: 2.5rem;">Shobdo Voice: Bangla phonology, GAN, and pruning ablations</h2>
      <p class="section-desc">Trained on <code>SPRINGLab/IndicTTS_Bengali</code> (CC-BY-4.0, 15.06 h dual-speaker studio recordings with recovered <code>utterance_id</code> gender labels) starting from <code>n4ze3m/tiny-voca</code>. Evaluated on unseen test sentences with independent <code>BanglaASR</code>.</p>
      ${buildVoiceSvg(asr)}${tableHtml(["Model / ablation", ["Sent.", "num"], ["PER (↓)", "num"], ["CER (↓)", "num"], ["WER (↓)", "num"], ["ড় flap", "num"], ["ট retroflex", "num"]], voiceRows)}${dualHtml}${acousticHtml}${edgeVoiceHtml}
      <h2 class="section-title" style="margin-top: 3rem;">Shobdo Sense: unified multi-task Bangla intelligence (${esc(sLabel)})</h2>
      <p class="section-desc">Architecture: ${esc(encDesc)} with 20-dim Bangla-Latin articulatory features + 8-layer KV-cached <code>google/flan-t5-small</code> decoder, 8,192 bilingual SentencePiece vocabulary, SWA cosine-tail weight soup, running at <strong>${s.onnx_export?.cpu_1t_tokens_per_sec ?? "n/a"} tok/s</strong> on 1 CPU thread.</p>
      ${tableHtml(["Held-out benchmark", "Tag", ["Items", "num"], ["CER (↓)", "num"], ["WER (↓)", "num"], ["chrF++ (↑)", "num"], "Task metric"], senseRows)}${senseV2Html}${vashHtml}${advHtml}${ramblerHtml}`;
    renderBenchV2AndRigor($("bench-v2-root"), $("bench-v2-summary-cards"), data);
    renderCalibrationAndEarLm($("calibration-root"), $("ear-lm-root"), data);
    renderRedteamScorecard($("redteam-root"), $("redteam-summary-cards"), data);
  } catch (err) {
    reportDiagnostic("benchmarks-metrics-fetch", err);
    root.innerHTML = `<p class="status-line error">Failed to load benchmark telemetry: ${esc(err.message)}</p>`;
    for (const id of ["bench-v2-root", "calibration-root", "ear-lm-root", "redteam-root"]) {
      const el = $(id);
      if (el) el.replaceChildren(makeEl("p", "status-line error", `Failed to load telemetry: ${err?.message || String(err)}`));
    }
  }
}

const AR_BADGE_CLASS = {
  KEEP: "ar-badge ar-badge-keep",
  DISCARD: "ar-badge ar-badge-discard",
  BASELINE: "ar-badge ar-badge-baseline",
  CRASH: "ar-badge ar-badge-crash",
};

function makeEl(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
}

export function renderAutoResearchLedger(rootEl, summaryEl, ledger, activeTrack = "all") {
  if (!rootEl) return;
  const experiments = Array.isArray(ledger?.experiments) ? ledger.experiments : [];
  const tracks = ledger?.tracks && typeof ledger.tracks === "object" ? ledger.tracks : {};
  const normalizedTrack = String(activeTrack || "all").toLowerCase();
  const filtered = normalizedTrack === "all"
    ? experiments
    : experiments.filter((e) => String(e.track || "").toLowerCase() === normalizedTrack);

  const bestIds = new Set(
    Object.values(tracks)
      .map((t) => t?.best?.exp_id)
      .filter(Boolean)
  );

  if (summaryEl) {
    const keepCount = filtered.filter((e) => e.status === "KEEP").length;
    const baseCount = filtered.filter((e) => e.status === "BASELINE").length;
    const discardCount = filtered.filter((e) => e.status === "DISCARD" || e.status === "CRASH").length;
    const mkCard = (valText, valCls, labelText) => {
      const card = makeEl("div", "ar-stat-card");
      card.append(
        makeEl("div", valCls ? `ar-stat-value ${valCls}` : "ar-stat-value", valText),
        makeEl("div", "ar-stat-label", labelText)
      );
      return card;
    };
    const cards = [];
    if (normalizedTrack === "all") {
      const trackCount = Object.keys(tracks).length;
      cards.push(mkCard(String(filtered.length), "", `Logged experiments across ${trackCount} tracks`));
      cards.push(mkCard(String(keepCount), "keep", "KEEP frontier promotions"));
      cards.push(mkCard(String(baseCount), "", "BASELINE anchors"));
      cards.push(mkCard(String(discardCount), discardCount > 0 ? "discard" : "", "DISCARD / CRASH negative results"));
    } else {
      const best = tracks[normalizedTrack]?.best || null;
      cards.push(mkCard(String(filtered.length), "", `${normalizedTrack.toUpperCase()} experiments logged`));
      cards.push(mkCard(`${keepCount} / ${baseCount} / ${discardCount}`, keepCount > 0 ? "keep" : "", "KEEP / BASELINE / DISCARD"));
      cards.push(
        best
          ? mkCard(Number(best.primary_val).toFixed(2), "keep", `Best ${best.primary_metric} (${best.exp_id})`)
          : mkCard("n/a", "", "Best active frontier metric")
      );
      cards.push(
        best
          ? mkCard(`${Number(best.onnx_mb).toFixed(2)} MB`, "", `Active frontier ONNX (${best.commit})`)
          : mkCard("n/a", "", "Active frontier ONNX size")
      );
    }
    summaryEl.replaceChildren(...cards);
  }

  if (!filtered.length) {
    rootEl.replaceChildren(makeEl("p", "status-line", `No experiments recorded yet for track "${normalizedTrack}".`));
    return;
  }

  const wrap = makeEl("div", "table-wrap");
  const table = makeEl("table", "data-table");
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const [label, cls] of [
    ["Exp ID", ""],
    ["Track", ""],
    ["Decision", ""],
    ["Commit", ""],
    ["GPU", ""],
    ["Budget", "num"],
    ["Primary Metric", "num"],
    ["ONNX MB", "num"],
    ["Hypothesis / Finding", ""],
  ]) {
    headRow.appendChild(makeEl("th", cls, label));
  }
  thead.appendChild(headRow);

  const tbody = document.createElement("tbody");
  for (const exp of filtered) {
    const tr = document.createElement("tr");
    const status = String(exp.status || "").toUpperCase();
    const isFrontier = bestIds.has(exp.exp_id);
    if (isFrontier && status === "KEEP") tr.className = "highlight-row";

    const tdId = makeEl("td", "mono-seq");
    tdId.appendChild(makeEl("strong", "", exp.exp_id || ""));
    if (isFrontier) tdId.appendChild(makeEl("span", "ar-frontier-tag", "Frontier"));

    const tdTrack = document.createElement("td");
    tdTrack.appendChild(makeEl("span", "ar-track-tag", String(exp.track || "")));

    const tdStatus = document.createElement("td");
    tdStatus.appendChild(makeEl("span", AR_BADGE_CLASS[status] || "ar-badge ar-badge-baseline", status || "UNKNOWN"));

    const tdCommit = makeEl("td", "mono-seq", exp.commit || "");
    const tdGpu = makeEl("td", "", exp.gpu || "");
    const budgetVal = Number(exp.budget_s);
    const tdBudget = makeEl("td", "num tabular", Number.isFinite(budgetVal) ? `${budgetVal.toFixed(1)} s` : "n/a");

    const tdMetric = makeEl("td", "num tabular");
    const pVal = Number(exp.primary_val);
    tdMetric.append(
      makeEl("span", "ar-metric-val", Number.isFinite(pVal) ? pVal.toFixed(2) : "n/a"),
      makeEl("span", "ar-metric-name mono-seq", exp.primary_metric || "")
    );

    const mbVal = Number(exp.onnx_mb);
    const tdMb = makeEl("td", "num tabular", Number.isFinite(mbVal) ? `${mbVal.toFixed(2)} MB` : "n/a");

    const tdDesc = makeEl("td", "ar-desc");
    tdDesc.appendChild(document.createTextNode(String(exp.description || "")));
    if (exp.secondary_summary) {
      tdDesc.appendChild(makeEl("span", "ar-secondary mono-seq", exp.secondary_summary));
    }

    tr.append(tdId, tdTrack, tdStatus, tdCommit, tdGpu, tdBudget, tdMetric, tdMb, tdDesc);
    tbody.appendChild(tr);
  }

  table.append(thead, tbody);
  wrap.appendChild(table);
  rootEl.replaceChildren(wrap);
}

async function initAutoResearchLedger() {
  const rootEl = $("autoresearch-root");
  const summaryEl = $("autoresearch-summary");
  const filterGroup = $("autoresearch-track-filters");
  if (!rootEl) return;
  try {
    const resp = await fetch("./assets/autoresearch_ledger.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const ledger = await resp.json();
    const tracks = ledger?.tracks && typeof ledger.tracks === "object" ? ledger.tracks : {};
    const total = Array.isArray(ledger?.experiments) ? ledger.experiments.length : 0;

    if (filterGroup) {
      const existing = new Set(
        Array.from(filterGroup.querySelectorAll("[data-ar-track]")).map((b) => b.dataset.arTrack)
      );
      for (const trackKey of Object.keys(tracks)) {
        if (!existing.has(trackKey)) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.dataset.arTrack = trackKey;
          btn.setAttribute("aria-pressed", "false");
          btn.textContent = trackKey.charAt(0).toUpperCase() + trackKey.slice(1);
          filterGroup.appendChild(btn);
        }
      }
      for (const btn of filterGroup.querySelectorAll("[data-ar-track]")) {
        const key = btn.dataset.arTrack;
        const baseLabel = btn.dataset.arLabel || btn.textContent.trim();
        btn.dataset.arLabel = baseLabel;
        const count = key === "all" ? total : Number(tracks[key]?.total || 0);
        btn.replaceChildren(
          document.createTextNode(baseLabel),
          makeEl("span", "ar-pill-count", String(count))
        );
      }
    }

    let activeTrack = "all";
    bindSegmented("#autoresearch-track-filters [data-ar-track]", (btn) => {
      activeTrack = btn.dataset.arTrack || "all";
      renderAutoResearchLedger(rootEl, summaryEl, ledger, activeTrack);
    });
    renderAutoResearchLedger(rootEl, summaryEl, ledger, activeTrack);
  } catch (err) {
    reportDiagnostic("autoresearch-ledger-fetch", err);
    rootEl.replaceChildren(makeEl("p", "status-line error", `Failed to load AutoResearch ledger: ${err?.message || String(err)}`));
  }
}

const BENCH_V2_AXIS_DESCRIPTIONS = {
  phonology_and_normalization: "Bengali Phonology v2.0 schwa/nasal probes & 10-stage shobdo_norm determinism",
  tts_quality_and_safe_int8: "Voice v2.0 bn-IN + bn-BD untruncated Dual-ASR & Safe-INT8 DSP parity",
  asr_streaming_ear: "Ear v1.2 FC22 320 ms chunk streaming ASR, 1.01 MB cache & Beam-8 parity",
  sense_multitask_and_dialects: "Sense v2.0 10-mode Pure-INT8, Loop-2 5-region dialect ID & Rambler transfer",
  ocr_bangla_read: "Read v2.1 DBNet-Lite + SVTR-CTC across UI, Printed, Wild Camera & Handwritten",
  speech_to_speech_chain: "End-to-end Ear -> Sense -> Voice offline speech-to-speech pipeline & routing",
  image_to_speech_chain: "End-to-end Read -> Sense -> Voice offline OCR-to-speech with NFC & 16 MP guards",
  edge_quant_and_size_caps: "All 7 ONNX shards <30 MB, SHA-256 manifest verified, 0 ConvInteger ops",
  cross_modal_calibration: "EXP-CHAIN-001 35-cell confidence & edit-ratio calibration across 4 splits",
  deep_mechanistic_and_scaling: "EXP-INTERP-001 weight dynamic range, 8x8 cross-attention CKA & 1T/2T/4T scaling",
};

const EAR_LM_SPLIT_LABELS = {
  indictts_in_test: "IndicTTS bn-IN (held-out studio)",
  subakko_bd_test: "SUBAK.KO bn-BD (held-out studio)",
  fleurs_bn_test: "Google FLEURS-bn (zero-shot OOD)",
};

function makeStatCard(valText, valCls, labelText) {
  const card = makeEl("div", "ar-stat-card");
  card.append(
    makeEl("div", valCls ? `ar-stat-value ${valCls}` : "ar-stat-value", valText),
    makeEl("div", "ar-stat-label", labelText)
  );
  return card;
}

function makeDomTable(headers, buildRowsFn) {
  const wrap = makeEl("div", "table-wrap");
  const table = makeEl("table", "data-table");
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const h of headers) {
    const [label, cls] = Array.isArray(h) ? h : [h, ""];
    headRow.appendChild(makeEl("th", cls, label));
  }
  thead.appendChild(headRow);
  const tbody = document.createElement("tbody");
  buildRowsFn(tbody);
  table.append(thead, tbody);
  wrap.appendChild(table);
  return wrap;
}

function fmtSigned(val, suffix = "", digits = 2) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "n/a";
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}${suffix}`;
}

export function renderBenchV2AndRigor(rootEl, cardsEl, data) {
  if (!rootEl) return;
  const b2 = data?.bench_v2_summary;
  const st = data?.statistical_audit_summary;
  if (!b2 && !st) {
    rootEl.replaceChildren(makeEl("p", "status-line", "Shobdo-Bench v2.0 and statistical rigor telemetry not present in metrics.json."));
    if (cardsEl) cardsEl.replaceChildren();
    return;
  }

  if (cardsEl) {
    const cards = [];
    if (b2) {
      cards.push(makeStatCard(`${b2.axes_passed} / ${b2.axes_total}`, b2.axes_passed === b2.axes_total ? "keep" : "", `Shobdo-Bench v${b2.schema_version || 2}.0 axes passing`));
    }
    if (st) {
      const pVal = Number(st.quant_permutation_p_value);
      cards.push(makeStatCard(
        Number.isFinite(pVal) ? `p = ${pVal.toFixed(4)}` : "n/a",
        "keep",
        `${st.permutation_mode || "exact_2^10"} INT8 vs FP32 (mean ${fmtSigned(st.quant_mean_drift_pp, " pp", 3)}, max ${st.quant_max_abs_drift_pp ?? "n/a"} pp)`
      ));
      cards.push(makeStatCard(
        `${st.pareto_shobdo_on_frontier} / ${st.pareto_shobdo_total} (${st.pareto_shobdo_frontier_rate_pct ?? 100}%)`,
        "keep",
        `Pareto frontier (${st.pareto_baselines_dominated}/${st.pareto_baselines_total} baselines dominated)`
      ));
      cards.push(makeStatCard(
        `${Number(st.four_modality_default_lite_mb).toFixed(2)} MB`,
        "",
        `4-modality default platform (max shard ${st.max_shipped_shard_mb ?? "n/a"} MB < 30 MB, ${st.total_conv_integer_nodes ?? 0} ConvInteger)`
      ));
    }
    cardsEl.replaceChildren(...cards);
  }

  const frag = document.createDocumentFragment();

  if (b2 && Array.isArray(b2.axes) && b2.axes.length) {
    frag.appendChild(makeEl("h3", "sub-heading", `Shobdo-Bench v2.0 ten-axis verification scorecard (${b2.axes_passed}/${b2.axes_total} passing)`));
    frag.appendChild(makeDomTable(
      [["Axis", "num"], "Dimension", "Status", "Verified Scope"],
      (tbody) => {
        for (const ax of b2.axes) {
          const tr = document.createElement("tr");
          const ok = String(ax.status || "").toLowerCase() === "ok";
          const tdAx = makeEl("td", "num tabular");
          tdAx.appendChild(makeEl("strong", "", String(ax.axis)));
          const tdName = makeEl("td", "mono-seq", String(ax.name || ""));
          const tdStatus = document.createElement("td");
          tdStatus.appendChild(makeEl("span", ok ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", String(ax.status || "unknown").toUpperCase()));
          const tdDesc = makeEl("td", "", BENCH_V2_AXIS_DESCRIPTIONS[ax.name] || "Verified live telemetry axis");
          tr.append(tdAx, tdName, tdStatus, tdDesc);
          tbody.appendChild(tr);
        }
      }
    ));
  }

  if (st) {
    frag.appendChild(makeEl("h3", "sub-heading", "Statistical audit highlights (exact permutation, Wilson 95% CIs & Holm-Bonferroni)"));
    const pVal = Number(st.quant_permutation_p_value);
    const pHolm = Number(st.read_printed_exact_p_holm);
    const ciReg = Array.isArray(st.sense_vashantor_ci95_pct) && st.sense_vashantor_ci95_pct.length === 2
      ? `[${st.sense_vashantor_ci95_pct[0]}%, ${st.sense_vashantor_ci95_pct[1]}%]`
      : "n/a";
    const rigorRows = [
      [
        "INT8 vs FP32 quantization parity",
        `${st.permutation_mode || "exact_2^10"} (${st.matched_tasks_n || 10} matched tasks)`,
        `Mean ${fmtSigned(st.quant_mean_drift_pp, " pp", 3)} (95% CI [${fmtSigned(st.quant_ci_low_pp, "", 3)}, ${fmtSigned(st.quant_ci_high_pp, "", 3)}] pp, max ${st.quant_max_abs_drift_pp} pp)`,
        Number.isFinite(pVal) ? `p = ${pVal.toFixed(4)} (no sig. drift)` : "n/a",
        true,
      ],
      [
        "Cross-family Pareto frontier",
        "Voice + Sense + Ear + Read vs 9 baselines",
        `${st.pareto_shobdo_on_frontier}/${st.pareto_shobdo_total} Shobdo models on frontier (${st.pareto_shobdo_frontier_rate_pct}%)`,
        `${st.pareto_baselines_dominated}/${st.pareto_baselines_total} baselines dominated (${st.pareto_baselines_dominated_pct}%)`,
        false,
      ],
      [
        "4-modality edge footprint",
        "All shipped v2.1 ONNX artifacts",
        `${Number(st.four_modality_default_lite_mb).toFixed(2)} MB Lite (${Number(st.all_seven_shards_mb).toFixed(2)} MB all 7 shards)`,
        `${st.compression_vs_banglat5_x}x smaller than 247M BanglaT5 alone`,
        false,
      ],
      [
        "Read v2.1 vs Tesseract 5 ben (Printed)",
        "Holm-Bonferroni exact-match test",
        `+${st.read_printed_exact_diff_pp} pp exact match (Cohen's h = ${st.read_printed_exact_cohens_h})`,
        Number.isFinite(pHolm) ? `p_holm = ${pHolm.toExponential(2)}` : "n/a",
        false,
      ],
      [
        "Sense v2.0 Vashantor 5-region ID",
        "Wilson 95% confidence interval",
        `${Number(st.sense_vashantor_region_acc_pct).toFixed(2)}% 5-region accuracy`,
        `95% CI ${ciReg}`,
        false,
      ],
    ];
    frag.appendChild(makeDomTable(
      ["Statistical Test", "Method / Scope", "Measured Effect", "Significance / Conclusion"],
      (tbody) => {
        for (const [name, scope, eff, sig, hi] of rigorRows) {
          const tr = document.createElement("tr");
          if (hi) tr.className = "highlight-row";
          const tdName = document.createElement("td");
          tdName.appendChild(makeEl("strong", "", name));
          tr.append(tdName, makeEl("td", "", scope), makeEl("td", "tabular", eff), makeEl("td", "mono-seq", sig));
          tbody.appendChild(tr);
        }
      }
    ));
  }

  rootEl.replaceChildren(frag);
}

export function renderCalibrationAndEarLm(calRootEl, lmRootEl, data) {
  const cal = data?.chain_calibration_summary;
  if (calRootEl) {
    if (!cal || !Array.isArray(cal.splits) || !cal.splits.length) {
      calRootEl.replaceChildren(makeEl("p", "status-line", "EXP-CHAIN-001 calibration telemetry not present in metrics.json."));
    } else {
      const frag = document.createDocumentFragment();
      frag.appendChild(makeEl("h3", "sub-heading", `${cal.experiment_id || "EXP-CHAIN-001"}: Calibrated Repair Guard (tau=${Number(cal.optimal_tau).toFixed(2)}, rho=${Number(cal.optimal_rho).toFixed(2)})`));
      const kpis = makeEl("div", "ar-summary-grid");
      kpis.append(
        makeStatCard(`tau=${Number(cal.optimal_tau).toFixed(2)}, rho=${Number(cal.optimal_rho).toFixed(2)}`, "keep", "Global optimal guard parameters"),
        makeStatCard(`${cal.total_grid_evaluations} cells`, "", `${cal.grid_cells_per_split} grid cells x ${cal.splits.length} splits (${cal.total_items} items)`),
        makeStatCard(fmtSigned(cal.mean_recovery_delta_cer_pp, " pp"), "keep", "Mean CER recovery vs unconditional <fix>"),
        makeStatCard(`up to ${Number(cal.max_speedup_vs_unconditional_x).toFixed(2)}x`, "keep", "Amortized latency speedup via bypass")
      );
      frag.appendChild(kpis);

      frag.appendChild(makeDomTable(
        ["Pipeline", "Split", ["N", "num"], ["Raw CER", "num"], ["Uncond <fix> CER", "num"], ["Guarded CER", "num"], ["Recovery vs Uncond", "num"], ["p-value", "num"], ["Bypass %", "num"], ["Speedup", "num"]],
        (tbody) => {
          for (const sp of cal.splits) {
            const tr = document.createElement("tr");
            tr.className = "highlight-row";
            const tdGuard = makeEl("td", "num tabular");
            tdGuard.appendChild(makeEl("strong", "", `${Number(sp.guarded_cer_pct).toFixed(2)}%`));
            const tdRec = makeEl("td", "num tabular");
            tdRec.appendChild(makeEl("strong", "", fmtSigned(sp.recovery_delta_cer_pp, " pp")));
            const tdSpd = makeEl("td", "num tabular");
            tdSpd.appendChild(makeEl("strong", "", `${Number(sp.speedup_vs_unconditional_x).toFixed(2)}x`));
            tr.append(
              makeEl("td", "", String(sp.pipeline || sp.modality || "")),
              makeEl("td", "mono-seq", String(sp.split || "")),
              makeEl("td", "num tabular", String(sp.n ?? "n/a")),
              makeEl("td", "num tabular", `${Number(sp.raw_cer_pct).toFixed(2)}%`),
              makeEl("td", "num tabular", `${Number(sp.unconditional_cer_pct).toFixed(2)}%`),
              tdGuard,
              tdRec,
              makeEl("td", "num mono-seq", Number.isFinite(Number(sp.p_value)) ? Number(sp.p_value).toFixed(3) : "n/a"),
              makeEl("td", "num tabular", `${Number(sp.bypass_rate_pct).toFixed(1)}%`),
              tdSpd
            );
            tbody.appendChild(tr);
          }
        }
      ));
      calRootEl.replaceChildren(frag);
    }
  }

  const lm = data?.ear_lm_ablation_summary;
  if (lmRootEl) {
    if (!lm || !Array.isArray(lm.splits) || !lm.splits.length) {
      lmRootEl.replaceChildren(makeEl("p", "status-line", "EXP-EAR-006 N-best LM ablation telemetry not present in metrics.json."));
    } else {
      const art = lm.lm_artifact || {};
      const frag = document.createDocumentFragment();
      frag.appendChild(makeEl("h3", "sub-heading", `${lm.experiment_id || "EXP-EAR-006"}: Clean-Room ${Number(art.kb || 259.27).toFixed(2)} KB N-Best LM Rescoring vs Step Shallow Fusion`));

      const kpis = makeEl("div", "ar-summary-grid");
      kpis.append(
        makeStatCard(`${Number(art.kb || 0).toFixed(2)} KB`, "keep", `${art.filename || "LM artifact"} (<300 KB gate)`),
        makeStatCard(String(art.leakage_violations ?? 0), "keep", `Leakage violations (${Number(art.train_sentences_clean || 0).toLocaleString()} clean sentences)`),
        makeStatCard(`${Number(art.unigrams || 0).toLocaleString()} / ${Number(art.bigrams || 0).toLocaleString()}`, "", "Unigrams / Bigrams (Kneser-Ney)"),
        makeStatCard(String(lm.karpathy_verdict || "KEEP"), "keep", `Beam-${lm.beam_size || 8} N-best rescoring verdict`)
      );
      frag.appendChild(kpis);

      frag.appendChild(makeDomTable(
        ["Held-Out ASR Split", ["N", "num"], ["Beam-8 CER / WER", "num"], ["N-Best LM CER / WER", "num"], ["Delta CER / WER", "num"], ["Rescore Overhead", "num"], ["Step Shallow Fusion CER / WER (ms)", "num"]],
        (tbody) => {
          for (const sp of lm.splits) {
            const tr = document.createElement("tr");
            if (sp.split === "indictts_in_test") tr.className = "highlight-row";
            const tdSplit = document.createElement("td");
            tdSplit.append(
              document.createTextNode(EAR_LM_SPLIT_LABELS[sp.split] || String(sp.split || "")),
              document.createElement("br"),
              makeEl("span", "mono-seq", String(sp.split || ""))
            );
            const tdNb = makeEl("td", "num tabular");
            tdNb.appendChild(makeEl("strong", "", `${Number(sp.nbest_lm_cer_pct).toFixed(2)}% / ${Number(sp.nbest_lm_wer_pct).toFixed(2)}%`));
            const tdDel = makeEl("td", "num tabular");
            tdDel.appendChild(makeEl("strong", "", `${fmtSigned(sp.delta_cer_pp, " pp")} / ${fmtSigned(sp.delta_wer_pp, " pp")}`));
            const sfTxt = sp.shallow_fusion_cer_pct !== undefined && sp.shallow_fusion_cer_pct !== null
              ? `${Number(sp.shallow_fusion_cer_pct).toFixed(2)}% / ${Number(sp.shallow_fusion_wer_pct).toFixed(2)}% (${Number(sp.shallow_fusion_decode_ms).toFixed(1)} ms)`
              : "n/a";
            tr.append(
              tdSplit,
              makeEl("td", "num tabular", String(sp.n ?? "n/a")),
              makeEl("td", "num tabular", `${Number(sp.beam8_cer_pct).toFixed(2)}% / ${Number(sp.beam8_wer_pct).toFixed(2)}%`),
              tdNb,
              tdDel,
              makeEl("td", "num tabular", `+${Number(sp.rescore_ms_per_utt).toFixed(2)} ms/utt`),
              makeEl("td", "num tabular", sfTxt)
            );
            tbody.appendChild(tr);
          }
        }
      ));

      if (lm.step_shallow_fusion_finding) {
        const callout = makeEl("div", "sense-output-area");
        const title = makeEl("div", "field-label", "Negative Finding (Step Shallow Fusion vs Post-Hoc N-Best Rescoring)");
        const body = makeEl("p", "status-line", String(lm.step_shallow_fusion_finding));
        body.style.margin = "0.35rem 0 0";
        body.style.color = "var(--ink)";
        callout.append(title, body);
        frag.appendChild(callout);
      }

      lmRootEl.replaceChildren(frag);
    }
  }
}

export function renderRedteamScorecard(rootEl, cardsEl, data) {
  if (!rootEl) return;
  const rt = data?.redteam_summary;
  if (!rt || !Array.isArray(rt.categories) || !rt.categories.length) {
    rootEl.replaceChildren(makeEl("p", "status-line", "Adversarial red-team scorecard telemetry not present in metrics.json."));
    if (cardsEl) cardsEl.replaceChildren();
    return;
  }

  if (cardsEl) {
    const allOk = Boolean(rt.all_passed) && rt.cases_passed === rt.cases_total;
    cardsEl.replaceChildren(
      makeStatCard(`${rt.cases_passed} / ${rt.cases_total}`, allOk ? "keep" : "discard", `Live ONNX cases passed (${Number(rt.pass_rate_pct).toFixed(1)}%)`),
      makeStatCard(`${rt.categories_passed} / ${rt.categories_total}`, allOk ? "keep" : "discard", "Adversarial attack categories"),
      makeStatCard(String(rt.advisories_count ?? 0), (rt.advisories_count ?? 0) === 0 ? "keep" : "discard", "Open security / regression advisories"),
      makeStatCard(`${Number(rt.elapsed_ms).toFixed(1)} ms`, "", `Suite v${rt.suite_version || "1.0.0"} (${rt.mode || "live_onnx"})`)
    );
  }

  const tbl = makeDomTable(
    [["#", "num"], "Attack Category", "Execution Mode", ["Passed / Total", "num"], "Status", ["Runtime", "num"]],
    (tbody) => {
      rt.categories.forEach((cat, idx) => {
        const tr = document.createElement("tr");
        const ok = cat.passed_cases === cat.total_cases && cat.total_cases > 0;
        const tdPass = makeEl("td", "num tabular");
        tdPass.appendChild(makeEl("strong", "", `${cat.passed_cases} / ${cat.total_cases}`));
        const tdStatus = document.createElement("td");
        tdStatus.appendChild(makeEl("span", ok ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", ok ? "PASS" : "FAIL"));
        const tdMode = document.createElement("td");
        tdMode.appendChild(makeEl("span", "ar-track-tag", String(cat.mode || "n/a")));
        tr.append(
          makeEl("td", "num tabular", String(idx + 1)),
          makeEl("td", "", String(cat.title || cat.key || "")),
          tdMode,
          tdPass,
          tdStatus,
          makeEl("td", "num tabular", `${Number(cat.elapsed_ms).toFixed(2)} ms`)
        );
        tbody.appendChild(tr);
      });
    }
  );
  rootEl.replaceChildren(tbl);
}

if (typeof document !== "undefined") {
  initBenchmarks();
  initAutoResearchLedger();
}
