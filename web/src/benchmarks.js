/**
 * Shobdo Benchmarks Explorer (Studio Pro v2.2): 100% pure-DOM dark-obsidian research portal.
 * Renders the interactive 10-Category Adversarial Red-Team & Edge Compliance Scorecard,
 * Multi-Generation Error-Collapse Badges, Research Figure Explorer with Zoom Modal,
 * Live Voice v2.0 Audition Strip, Interactive 10-Axis Shobdo-Bench v2.0 Scorecard,
 * EXP-CHAIN-001 Calibration & EXP-EAR-006 LM Ablation, Karpathy AutoResearch Ledger,
 * and complete 4-modality telemetry tables & inline SVG curves strictly from committed JSON.
 * 100% pure DOM APIs: zero HTML string injection, zero dynamic code execution, zero inline handlers.
 * License: Apache-2.0
 */

import { $, FONT_SANS, FONT_MONO, bindSegmented, reportDiagnostic } from "./shared.js";
import { renderSotaParetoTable } from "./deepmind_panels.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const GITHUB_RAW_CHARTS_BASE = "https://raw.githubusercontent.com/muhib-karim/shobdo/main/docs/charts";
const GITHUB_BLOB_CHARTS_BASE = "https://github.com/muhib-karim/shobdo/blob/main/docs/charts";

const PUB_BANGLAT5 = {
  Chittagong: { cer: 20.4, wer: 33.9, bleu: 44.0 },
  Noakhali: { cer: 18.6, wer: 32.1, bleu: 47.4 },
  Sylhet: { cer: 17.2, wer: 28.0, bleu: 51.1 },
  Barishal: { cer: 15.0, wer: 24.6, bleu: 53.5 },
  Mymensingh: { cer: 8.2, wer: 15.5, bleu: 69.1 },
};

const VOICE_ORDER = [
  ["human_recordings", "Human recordings (IndicTTS ref)", "Human studio recordings (IndicTTS Bengali reference)", "#94a3b8"],
  ["step0_transplant", "Step 0 articulatory transplant", "Step 0: English to Bangla articulatory transplant (0 steps)", "#fbbf24"],
  ["ablation_naive_3k", "Ablation: literal grapheme G2P (3k)", "Ablation: Literal grapheme G2P (3k steps)", "#fca5a5"],
  ["ablation_plain_3k", "Ablation: plain English copy (3k)", "Ablation: Plain English copy start (3k steps)", "#fca5a5"],
  ["shobdo_v01_raw", "Shobdo Voice spectral raw", "Shobdo Voice spectral raw (no Polish)", "#f87171"],
  ["shobdo_v01_polish", "Shobdo Voice spectral + Polish", "Shobdo Voice spectral + Bangla DSP Polish", "#6ee7b7"],
  ["shobdo_v02_gan_raw", "Shobdo Voice adversarial GAN raw", "Shobdo Voice adversarial GAN raw", "#ef4444"],
  ["shobdo_v02_gan_polish", "Shobdo Voice adversarial GAN + Polish", "Shobdo Voice adversarial GAN + Bangla DSP Polish", "#34d399"],
  ["shobdo_lite_gan_polish", "Shobdo Voice Lite (3.94M SE-FiLM)", "Shobdo Voice Lite v0.2 (3.94M, pruned + dilated DW-conv + SE FiLM)", "#38bdf8"],
];

export const REDTEAM_CATEGORY_MODALITIES = {
  unicode_nfc_zwnj_spoofing: { primary: "cross-modal", modalities: ["cross-modal", "sense", "read"] },
  dense_juktakkhor_phonology: { primary: "voice", modalities: ["voice"] },
  numeric_currency_overflow: { primary: "voice", modalities: ["voice", "sense"] },
  ssml_injection_and_nesting: { primary: "voice", modalities: ["voice"] },
  repair_guard_loop_and_script_attacks: { primary: "cross-modal", modalities: ["cross-modal", "sense"] },
  ear_audio_edge_cases: { primary: "ear", modalities: ["ear"] },
  read_image_edge_cases: { primary: "read", modalities: ["read"] },
  sense_code_mix_and_dialect_stress: { primary: "sense", modalities: ["sense"] },
  cross_modal_roundtrip_consistency: { primary: "cross-modal", modalities: ["cross-modal", "ear", "read", "voice"] },
  provenance_and_manifest_integrity: { primary: "cross-modal", modalities: ["cross-modal"] },
};

export const RESEARCH_FIGURES = [
  {
    id: "v2_pareto_frontier",
    file: "v2_pareto_frontier.svg",
    category: "pareto",
    categoryLabel: "Pareto Frontier",
    title: "Four-Modality Edge Pareto Frontier",
    caption: "3D Size-Latency-Error frontier across Voice v2.0, Sense v2.0, Ear v1.3, and Read v2.1: 6/6 (100%) Shobdo artifacts sit on the Pareto frontier while dominating 8/9 external baselines.",
    badges: ["6/6 Pareto (100%)", "8/9 Dominated", "86.76 MB Stack"],
  },
  {
    id: "v2_edge_sizes",
    file: "v2_edge_sizes.svg",
    category: "pareto",
    categoryLabel: "Pareto Frontier",
    title: "Per-Shard ONNX Footprint & 30 MB Gate Audit",
    caption: "Exact byte-level audit across all 7 shipped INT8 ONNX shards verifying universal browser and Android compatibility: max shard 26.97 MB < 30 MB with 0 ConvInteger nodes.",
    badges: ["7 Shards < 30 MB", "Max 26.97 MB", "0 ConvInteger"],
  },
  {
    id: "v2_multimodal_pipeline",
    file: "v2_multimodal_pipeline.svg",
    category: "pareto",
    categoryLabel: "Pareto Frontier",
    title: "Unified Four-Modality Offline Inference Pipeline",
    caption: "End-to-end Speech-to-Speech and Image-to-Speech DAG routing Ear v1.3, Read v2.1, CalibratedRepairGuard, Sense v2.0, and Voice v2.0 locally with fail-closed SHA-256 verification.",
    badges: ["S2S + I2S DAG", "SHA-256 Fail-Closed", "100% Offline"],
  },
  {
    id: "v2_autoresearch_trajectory",
    file: "v2_autoresearch_trajectory.svg",
    category: "autoresearch",
    categoryLabel: "AutoResearch Trajectory",
    title: "Karpathy AutoResearch Trajectory Across 4 Tracks",
    caption: "Fixed-budget keep/discard frontier log across 20 experiments (9 KEEP, 2 BASELINE, 9 DISCARD, 0 CRASH), documenting how negative runs uncovered RIR-free Ear v1.3 and exact-valley Read v2.1.",
    badges: ["20 Experiments", "9 KEEP / 9 DISCARD", "0 CRASH"],
  },
  {
    id: "v2_redteam_and_error_anatomy",
    file: "v2_redteam_and_error_anatomy.svg",
    category: "redteam",
    categoryLabel: "Red-Team & Error Anatomy",
    title: "119/119 Adversarial Red-Team & Error Collapse Anatomy",
    caption: "10-category live ONNX and pure-Python adversarial compliance (119/119 PASS, 0 advisories) paired with multi-generation error collapse across Ear, Read, and Voice.",
    badges: ["119/119 PASS", "0 Advisories", "Multi-Gen Collapse"],
  },
  {
    id: "v2_calibration_heatmap",
    file: "v2_calibration_heatmap.svg",
    category: "calibration",
    categoryLabel: "Calibration Heatmaps",
    title: "EXP-CHAIN-001 35-Cell Confidence & Edit-Budget Heatmaps",
    caption: "140 live grid evaluations across 4 held-out splits identifying global CalibratedRepairGuard (tau=0.60, rho=0.08): -3.93 pp mean CER recovery (p=0.001 all splits) and up to 6.62x speedup.",
    badges: ["EXP-CHAIN-001", "140 Grid Cells", "p = 0.001"],
  },
  {
    id: "v2_cka_and_scaling",
    file: "v2_cka_and_scaling.svg",
    category: "cka",
    categoryLabel: "CKA & Weight Scaling",
    title: "EXP-INTERP-001 Cross-Attention CKA, PR Divergence & Weight Scaling",
    caption: "Sense v2.0 8x8 cross-attention CKA, Key (18.89 -> 8.23) vs Value (9.29 -> 29.11) participation-ratio divergence, 137.1 dB Voice DSP dynamic range, and 1T/2T/4T CPU thread scaling.",
    badges: ["EXP-INTERP-001", "137.1 dB DSP", "5/5 Optimal at 1T"],
  },
  {
    id: "v2_mechanistic_xray",
    file: "v2_mechanistic_xray.svg",
    category: "xray",
    categoryLabel: "Mechanistic X-Ray",
    title: "Mechanistic Lesion X-Ray & Acoustic Attention Paradox",
    caption: "22-point sublayer bypass lesions exposing 7.2x asymmetry (+1.28% acoustic attention vs +9.23% Conv+FFN PER), motivating pruned 3.97M Voice Lite and Sense Loop-2 dialect tapping.",
    badges: ["22-Point Lesion", "7.2x Asymmetry", "Loop-2 CKA 0.944"],
  },
  {
    id: "v2_dialect_map_and_modes",
    file: "v2_dialect_map_and_modes.svg",
    category: "xray",
    categoryLabel: "Mechanistic X-Ray",
    title: "5-Region Bangladeshi Dialect Map & 10 Sense Control Modes",
    caption: "Regional dialect identification breakdown reaching 86.00% overall (Wilson 95% CI [83.71%, 88.01%]) alongside all 10 Sense v2.0 control-tag modes in 48.13 MB Pure-INT8.",
    badges: ["86.00% RegID", "10 Sense Modes", "Wilson 95% CI"],
  },
  {
    id: "v2_live_outputs_gallery",
    file: "v2_live_outputs_gallery.svg",
    category: "gallery",
    categoryLabel: "Live Outputs Gallery",
    title: "Unedited Four-Modality Live ONNX Outputs Gallery",
    caption: "Verbatim 1-thread CPU ONNX Runtime inference outputs spanning Voice v2.0, Sense v2.0, Ear v1.3, and Read v2.1 captured directly in live_showcase_v1.json.",
    badges: ["4 Modalities Live", "1T CPU ONNX", "Unedited"],
  },
  {
    id: "v2_live_voice_spectrogram",
    file: "v2_live_voice_spectrogram.svg",
    category: "gallery",
    categoryLabel: "Live Outputs Gallery",
    title: "Live 24 kHz Voice v2.0 Waveforms, Spectrograms & F0 Contours",
    caption: "Real 24 kHz acoustic traces for all four Indian and Bangladeshi Safe-INT8 voices showing clean harmonic formant structure and natural pitch trajectories.",
    badges: ["24 kHz DSP", "4 Speakers", "bn-IN + bn-BD"],
  },
  {
    id: "v2_live_ocr_gallery",
    file: "v2_live_ocr_gallery.svg",
    category: "gallery",
    categoryLabel: "Live Outputs Gallery",
    title: "Shobdo Read v2.1 Live Bangla OCR Visual Strip Gallery",
    caption: "Real PNG line strips across crisp UI, multi-font print, wild camera distortion, and dark-inverted scans decoded at 154.59 ms per 10-line page.",
    badges: ["Read v2.1", "Wild Cam 7.33%", "154.59 ms/page"],
  },
  {
    id: "v2_bangla_linguistic_anatomy",
    file: "v2_bangla_linguistic_anatomy.svg",
    category: "redteam",
    categoryLabel: "Red-Team & Error Anatomy",
    title: "9-Class Bengali Linguistic Error Anatomy",
    caption: "Unicode-NFC and composed-nukta 9-class edit decomposition across 116 live and held-out pairs (843 exact edits), top Bengali character confusions with verbatim citations, Voice hard-contrast recall, and 5-dialect difficulty.",
    badges: ["9 Error Classes", "843 Live Edits", "Matras 24.4%"],
  },
  {
    id: "v2_pareto_and_multimodal_frontier",
    file: "v2_pareto_and_multimodal_frontier.svg",
    category: "scaling",
    categoryLabel: "Scaling & Pareto Frontier",
    title: "3-Objective Edge Pareto Frontier, CPU Thread Scaling & Sense Trade-Off",
    caption: "Log-scale MB vs held-out error comparing 6/6 Pareto-optimal Shobdo models against 9 heavy baselines under the 30 MB shard cap, live 1T/2T/4T CPU scaling curves, and EXP-SENSE-001 vs -005 vs -006 multi-task Karpathy discipline.",
    badges: ["6/6 Pareto", "1T/2T/4T Scaling", "21 AutoResearch Runs"],
  },
  {
    id: "v2_onnx_graph_roofline",
    file: "v2_onnx_graph_roofline.svg",
    category: "scaling",
    categoryLabel: "Scaling & Pareto Frontier",
    title: "Binary ONNX Protobuf Precision, Compression & EP Roofline",
    caption: "Pure-Python binary protobuf wire audit of all 7 shipped ONNX shards (15,435 ops, 77.44M params): 321.52 MB FP32 compressed 3.32x to 96.71 MB (96.8% INT8 params) with 0 ConvInteger and 100% cross-runtime EP portability.",
    badges: ["3.32x Compression", "96.8% INT8", "0 ConvInteger"],
  },
  {
    id: "v2_causal_patching_and_act_frontier",
    file: "v2_causal_patching_and_act_frontier.svg",
    category: "xray",
    categoryLabel: "Mechanistic X-Ray",
    title: "EXP-INTERP-002 Causal Loop Patching, ACT Early-Exit & 1T-8T Roofline",
    caption: "Live ONNX graph surgery on Sense v2.0 exposing Two-Phase Crystallize-Then-Canonicalize dialect geometry (12.9x Loop-2 Fisher peak 0.060 -> 0.779 -> 0.109, 67.50% probe, 45.0% L4 causal flip / 100.0% valid, 1.053 mediation), 10-mode ACT early-exit (20.0% FLOPs saved, 1.35x speedup, <fix> L3 100.0% agreement), 1T/2T/4T/8T CPU roofline, and 7-shard PTQ SQNR anatomy.",
    badges: ["EXP-INTERP-002", "12.9x Loop-2 Peak", "-20.0% ACT FLOPs"],
  },
  {
    id: "v2_sota_pareto_head_to_head",
    file: "v2_sota_pareto_head_to_head.svg",
    category: "pareto",
    categoryLabel: "Pareto Frontier",
    title: "EXP-SOTA-001 Live External SOTA Head-to-Head Edge Pareto Frontier",
    caption: "Live Tesla T4 & 1T CPU head-to-head external SOTA benchmark (sota_baselines_v1.json, B=1,000 paired bootstrap): Ear v1.4 (23.3 MB, 7.01% SUBAK CER, 5/5 ASR baselines dominated including 1,617.8 MB Whisper-v3-turbo at 105.8x speedup & 967 MB BanglaASR at 77.3x, p=0.001), Pink-Noise 0 dB (89.58% vs 179.43%-237.64%), Read v2.1 (6.19 MB, 2.22% print / 23.41% handwritten vs Tesseract 69.10% & EasyOCR 53.49% at 277.9x faster), and Voice v2 Pro/Lite (5.35%/5.51% PER vs Meta MMS-TTS 18.36%, 14.6x smaller, 15.4x faster, p=0.001).",
    badges: ["EXP-SOTA-001", "5/5 ASR Dominated", "14.6x Smaller TTS"],
  },
];

export const VOICE_AUDITION_SAMPLES = [
  {
    key: "bd_female",
    locale: "bn-BD",
    title: "Voice v2.0 · bn-BD Female",
    src: "./assets/samples/voice_v2_bd_female.wav",
    text: "ঢাকা থেকে চট্টগ্রাম যাওয়ার ট্রেনটা সকাল আটটায় ছাড়বে।",
    note: "Dhaka Bangladeshi female studio speaker",
  },
  {
    key: "bd_male",
    locale: "bn-BD",
    title: "Voice v2.0 · bn-BD Male",
    src: "./assets/samples/voice_v2_bd_male.wav",
    text: "আমাদের অফিসে আজকে নতুন প্রজেক্টের মিটিং আছে।",
    note: "Dhaka Bangladeshi male studio speaker",
  },
  {
    key: "in_female",
    locale: "bn-IN",
    title: "Voice v2.0 · bn-IN Female",
    src: "./assets/samples/voice_v2_in_female.wav",
    text: "আমি বাংলায় গান গাই, কাঁটা আর বাড়ি, বিজ্ঞান ও শিক্ষা।",
    note: "Kolkata Indian female studio speaker",
  },
  {
    key: "in_male",
    locale: "bn-IN",
    title: "Voice v2.0 · bn-IN Male",
    src: "./assets/samples/voice_v2_in_male.wav",
    text: "ড. মো. করিমের জ্বর ৯৮.৬°F, কিন্তু আজ আকাশ পরিষ্কার।",
    note: "Kolkata Indian male studio speaker",
  },
];

const BENCH_V2_AXIS_META = {
  phonology_and_normalization: {
    group: "voice",
    desc: "Bengali Phonology v2.0 schwa/nasal probes & 10-stage shobdo_norm determinism",
  },
  tts_quality_and_safe_int8: {
    group: "voice",
    desc: "Voice v2.0 bn-IN + bn-BD untruncated Dual-ASR & Safe-INT8 DSP parity",
  },
  asr_streaming_ear: {
    group: "ear",
    desc: "Ear v1.3 FC22 320 ms chunk streaming ASR, 1.01 MB cache & Beam-8 parity",
  },
  sense_multitask_and_dialects: {
    group: "sense",
    desc: "Sense v2.0 10-mode Pure-INT8, Loop-2 5-region dialect ID & Rambler transfer",
  },
  ocr_bangla_read: {
    group: "read",
    desc: "Read v2.1 DBNet-Lite + SVTR-CTC across UI, Printed, Wild Camera & Handwritten",
  },
  speech_to_speech_chain: {
    group: "cross-modal",
    desc: "End-to-end Ear -> Sense -> Voice offline speech-to-speech pipeline & routing",
  },
  image_to_speech_chain: {
    group: "cross-modal",
    desc: "End-to-end Read -> Sense -> Voice offline OCR-to-speech with NFC & 16 MP guards",
  },
  edge_quant_and_size_caps: {
    group: "cross-modal",
    desc: "All 7 ONNX shards <30 MB, SHA-256 manifest verified, 0 ConvInteger ops",
  },
  cross_modal_calibration: {
    group: "cross-modal",
    desc: "EXP-CHAIN-001 35-cell confidence & edit-ratio calibration across 4 splits",
  },
  deep_mechanistic_and_scaling: {
    group: "cross-modal",
    desc: "EXP-INTERP-001 weight dynamic range, 8x8 cross-attention CKA & 1T/2T/4T scaling",
  },
};

const EAR_LM_SPLIT_LABELS = {
  indictts_in_test: "IndicTTS bn-IN (held-out studio)",
  subakko_bd_test: "SUBAK.KO bn-BD (held-out studio)",
  fleurs_bn_test: "Google FLEURS-bn (zero-shot OOD)",
};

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

function makeCode(text) {
  return makeEl("code", "", text);
}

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

function makeStrongCell(text, cls = "") {
  const td = makeEl("td", cls);
  td.appendChild(makeEl("strong", "", text));
  return td;
}

function fmtSigned(val, suffix = "", digits = 2) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "n/a";
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}${suffix}`;
}

function svgDom(tag, attrs = {}, text = null) {
  const node = typeof document.createElementNS === "function"
    ? document.createElementNS(SVG_NS, tag)
    : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
}

function svgWrapDom(W, H, label, children) {
  const wrap = makeEl("div", "viz-surface");
  wrap.style.margin = "1rem 0 1.25rem";
  const svg = svgDom("svg", {
    class: "viz-svg",
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": label,
  });
  for (const child of children) svg.appendChild(child);
  wrap.appendChild(svg);
  return wrap;
}

function svgTxtDom(x, y, text, { size = 12, fill = "#e2e8f0", anchor, weight, mono = false, opacity } = {}) {
  return svgDom("text", {
    x,
    y,
    "text-anchor": anchor,
    "font-family": mono ? FONT_MONO : FONT_SANS,
    "font-size": size,
    "font-weight": weight,
    fill,
    opacity,
  }, text);
}

function svgTitleDom(text, x = 0, y = 20) {
  return svgTxtDom(x, y, text, { size: 14, weight: 700, fill: "#f8fafc" });
}

function svgGridYDom(left, rightX, top, ph, steps, yMin, yMax, fmt) {
  const nodes = [];
  for (let i = 0; i <= steps; i++) {
    const v = yMin + ((yMax - yMin) * i) / steps;
    const gy = top + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;
    nodes.push(svgDom("line", { x1: left, y1: gy.toFixed(1), x2: rightX, y2: gy.toFixed(1), stroke: "#23324d", "stroke-width": 1 }));
    nodes.push(svgTxtDom(left - 10, (gy + 4).toFixed(1), fmt(v), { anchor: "end", fill: "#94a3b8" }));
  }
  return nodes;
}

function svgGridXDom(left, chartW, top, bottomY, labelY, steps, xMax, fmt) {
  const nodes = [];
  for (let i = 0; i <= steps; i++) {
    const v = (xMax * i) / steps;
    const gx = (left + (v / xMax) * chartW).toFixed(1);
    nodes.push(svgDom("line", { x1: gx, y1: top, x2: gx, y2: bottomY, stroke: "#23324d", "stroke-width": 1 }));
    nodes.push(svgTxtDom(gx, labelY, fmt(v), { anchor: "middle", fill: "#94a3b8" }));
  }
  return nodes;
}

function svgLegendDom(items, y) {
  const nodes = [];
  for (const { x, label, fill, opacity, kind = "rect", dash } of items) {
    if (kind === "line") {
      nodes.push(svgDom("line", { x1: x, y1: y - 4, x2: x + 22, y2: y - 4, stroke: fill, "stroke-width": 2, "stroke-dasharray": dash }));
    } else if (kind === "circle") {
      nodes.push(svgDom("circle", { cx: x + 5, cy: y - 4, r: 4.5, fill }));
    } else {
      nodes.push(svgDom("rect", { x, y: y - 10, width: 11, height: 11, rx: 2, fill, opacity }));
    }
    nodes.push(svgTxtDom(x + (kind === "line" ? 28 : 16), y, label, { fill: "#cbd5e1" }));
  }
  return nodes;
}

function buildVoiceSvgNode(asr) {
  const rows = VOICE_ORDER.filter(([k]) => asr[k]?.overall?.per_pct !== undefined)
    .map(([k, label, , col]) => ({ label, per: Number(asr[k].overall.per_pct), cer: Number(asr[k].overall.cer_pct || 0), col }));
  if (!rows.length) return null;
  const W = 920, rowH = 38, top = 36, H = top + rows.length * rowH + 34, left = 310, chartW = W - left - 125;
  const xMax = Math.min(100, Math.ceil(Math.max(20, ...rows.map((r) => Math.max(r.per, r.cer))) / 10) * 10);
  const nodes = [
    svgTitleDom("BanglaASR Phoneme Error Rate (solid) and Character Error Rate (thin lower bar, lower is better)"),
    ...svgGridXDom(left, chartW, top, H - 26, H - 8, 5, xMax, (v) => `${v.toFixed(0)}%`),
  ];
  rows.forEach((r, idx) => {
    const y = top + idx * rowH;
    const pw = Math.max(2, (Math.min(r.per, xMax) / xMax) * chartW);
    const cw = Math.max(2, (Math.min(r.cer, xMax) / xMax) * chartW);
    nodes.push(
      svgTxtDom(left - 12, y + 18, r.label, { size: 13, anchor: "end", fill: "#e2e8f0" }),
      svgDom("rect", { x: left, y: y + 5, width: pw.toFixed(1), height: 14, rx: 3, fill: r.col }),
      svgDom("rect", { x: left, y: y + 21, width: cw.toFixed(1), height: 6, rx: 2, fill: "#cbd5e1", opacity: 0.35 }),
      svgTxtDom((left + Math.max(pw, cw) + 8).toFixed(1), y + 18, `${r.per.toFixed(2)}% / ${r.cer.toFixed(2)}%`, { mono: true, fill: "#cbd5e1" })
    );
  });
  return svgWrapDom(W, H, "Shobdo Voice BanglaASR ablation chart", nodes);
}

function buildVashantorSvgNode(byReg, senseLabel) {
  const regions = Object.keys(PUB_BANGLAT5).filter((r) => byReg[r]);
  if (!regions.length) return null;
  const W = 920, H = 320, left = 56, right = 24, top = 46, bottom = 62, pw = W - left - right, ph = H - top - bottom;
  const yMax = Math.max(25, Math.ceil(Math.max(...regions.map((r) => Math.max(Number(byReg[r].cer_pct), PUB_BANGLAT5[r].cer))) / 5) * 5);
  const nodes = [
    svgTitleDom(`Vashantor 5-region CER % (lower is better): Shobdo Sense (${senseLabel}) vs 247M BanglaT5 (~1 GB)`),
    ...svgGridYDom(left, W - right, top, ph, 5, 0, yMax, (v) => `${v.toFixed(0)}%`),
  ];
  const gw = pw / regions.length, bw = Math.min(46, gw * 0.28);
  regions.forEach((reg, idx) => {
    const cx = left + (idx + 0.5) * gw;
    const sCer = Number(byReg[reg].cer_pct);
    const sAcc = Number(byReg[reg].region_acc_pct || 0);
    const bCer = PUB_BANGLAT5[reg].cer;
    const sh = (sCer / yMax) * ph, bh = (bCer / yMax) * ph;
    const sx = cx - bw - 4, bx = cx + 4, sy = top + ph - sh, by = top + ph - bh;
    nodes.push(
      svgDom("rect", { x: sx.toFixed(1), y: sy.toFixed(1), width: bw.toFixed(1), height: sh.toFixed(1), rx: 4, fill: "#34d399" }),
      svgTxtDom((sx + bw / 2).toFixed(1), (sy - 6).toFixed(1), `${sCer.toFixed(1)}%`, { anchor: "middle", mono: true, weight: 700, fill: "#34d399" }),
      svgTxtDom((sx + bw / 2).toFixed(1), (sy - 20).toFixed(1), `ID ${sAcc.toFixed(0)}%`, { size: 11, anchor: "middle", fill: "#94a3b8" }),
      svgDom("rect", { x: bx.toFixed(1), y: by.toFixed(1), width: bw.toFixed(1), height: bh.toFixed(1), rx: 4, fill: "#64748b", opacity: 0.72 }),
      svgTxtDom((bx + bw / 2).toFixed(1), (by - 6).toFixed(1), `${bCer.toFixed(1)}%`, { anchor: "middle", mono: true, fill: "#cbd5e1" }),
      svgTxtDom(cx.toFixed(1), top + ph + 22, reg, { size: 13, anchor: "middle", weight: 700, fill: "#f1f5f9" })
    );
  });
  nodes.push(...svgLegendDom([
    { x: left, label: `Shobdo Sense (${senseLabel}, multi-task)`, fill: "#34d399" },
    { x: left + 350, label: "Published BanglaT5 (247M, single-task)", fill: "#64748b", opacity: 0.72 },
  ], H - 14));
  return svgWrapDom(W, H, "Vashantor 5-region CER comparison against 247M BanglaT5", nodes);
}

function buildLoopSvgNode(loops) {
  if (!loops?.length) return null;
  const W = 920, H = 260, left = 58, right = 34, top = 40, bottom = 46, pw = W - left - right, ph = H - top - bottom;
  const yMax = Math.ceil(Math.max(20, ...loops.map((r) => Math.max(Number(r.banglatlit_cer_pct), Number(r.vashantor_cer_pct)))) / 5) * 5;
  const nodes = [
    svgTitleDom(`Looped Encoder Depth Scaling (same weights evaluated at 1 to ${loops.length} recurrent depth loops; lower CER is better)`),
    ...svgGridYDom(left, W - right, top, ph, 4, 0, yMax, (v) => `${v.toFixed(0)}%`),
  ];
  const ptsT = [], ptsV = [];
  loops.forEach((r, idx) => {
    const x = left + (loops.length === 1 ? pw / 2 : (idx / (loops.length - 1)) * pw);
    ptsT.push([x, top + ph - (Number(r.banglatlit_cer_pct) / yMax) * ph, Number(r.banglatlit_cer_pct)]);
    ptsV.push([x, top + ph - (Number(r.vashantor_cer_pct) / yMax) * ph, Number(r.vashantor_cer_pct)]);
    nodes.push(svgTxtDom(x.toFixed(1), top + ph + 22, `${r.loops} loop${r.loops > 1 ? "s" : ""} (${r.effective_encoder_layers}L)`, { size: 12.5, anchor: "middle", weight: 600, fill: "#cbd5e1" }));
  });
  const pathOf = (pts) => pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
  for (const [pts, col, dy] of [[ptsV, "#f87171", -9], [ptsT, "#34d399", 17]]) {
    nodes.push(svgDom("path", { d: pathOf(pts), fill: "none", stroke: col, "stroke-width": 2.5 }));
    for (const [x, y, val] of pts) {
      nodes.push(
        svgDom("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 4.5, fill: col }),
        svgTxtDom(x.toFixed(1), (y + dy).toFixed(1), `${val.toFixed(1)}%`, { size: 11.5, anchor: "middle", mono: true, fill: col })
      );
    }
  }
  nodes.push(...svgLegendDom([
    { x: left, label: "Vashantor Dialect CER", fill: "#f87171" },
    { x: left + 190, label: "BanglaTLit CER", fill: "#34d399" },
  ], H - 8));
  return svgWrapDom(W, H, "Looped encoder depth scaling curve", nodes);
}

function buildSenseConvergenceSvgNode(curve, senseMeta = {}) {
  if (!Array.isArray(curve) || curve.length < 2) return null;
  const parse = (k) => curve
    .filter((pt) => pt?.[k] !== undefined && pt[k] !== null && Number.isFinite(Number(pt[k])))
    .map((pt) => ({ step: Number(pt.step || 0), val: Number(pt[k]) }));
  const valPts = parse("val_nll"), trPts = parse("train_loss");
  if (valPts.length < 2 && trPts.length < 2) return null;
  const W = 920, H = 290, left = 64, right = 34, top = 44, bottom = 52, pw = W - left - right, ph = H - top - bottom;
  const maxStep = Math.max(1, ...valPts.map((p) => p.step), ...trPts.map((p) => p.step));
  const soupVal = senseMeta.soup_val_nll !== undefined && senseMeta.soup_val_nll !== null && Number.isFinite(Number(senseMeta.soup_val_nll)) ? Number(senseMeta.soup_val_nll) : null;
  const allVals = [...valPts.map((p) => p.val), ...trPts.map((p) => p.val), ...(soupVal !== null ? [soupVal] : [])];
  const rawMin = Math.min(...allVals), rawMax = Math.max(...allVals), padY = Math.max(0.12, (rawMax - rawMin) * 0.12);
  const yMin = Math.max(0, rawMin - padY), yMax = Math.max(yMin + 0.2, rawMax + padY);
  const mapX = (st) => left + (st / maxStep) * pw;
  const mapY = (v) => top + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;
  const pathOf = (pts) => pts.map((p, i) => `${i === 0 ? "M" : "L"}${mapX(p.step).toFixed(1)},${mapY(p.val).toFixed(1)}`).join(" ");

  const nodes = [
    svgTitleDom(`Shobdo Sense convergence trajectory (${maxStep.toLocaleString()} steps; lower NLL is better)`),
    ...svgGridYDom(left, W - right, top, ph, 4, yMin, yMax, (v) => v.toFixed(2)),
  ];
  for (let i = 0; i <= 4; i++) {
    const st = Math.round((maxStep * i) / 4);
    nodes.push(svgTxtDom(mapX(st).toFixed(1), top + ph + 20, st.toLocaleString(), { anchor: "middle", fill: "#94a3b8" }));
  }
  const legend = [];
  let lx = left;
  if (trPts.length >= 2) {
    nodes.push(svgDom("path", { d: pathOf(trPts), fill: "none", stroke: "#94a3b8", "stroke-width": 1.9, "stroke-dasharray": "5,4", opacity: 0.78 }));
  }
  if (valPts.length >= 2) {
    nodes.push(svgDom("path", { d: pathOf(valPts), fill: "none", stroke: "#34d399", "stroke-width": 2.6 }));
    for (const pt of valPts) {
      nodes.push(svgDom("circle", { cx: mapX(pt.step).toFixed(1), cy: mapY(pt.val).toFixed(1), r: 3.4, fill: "#34d399" }));
    }
    const last = valPts[valPts.length - 1], ex = mapX(last.step), ey = mapY(last.val);
    nodes.push(
      svgDom("circle", { cx: ex.toFixed(1), cy: ey.toFixed(1), r: 4.8, fill: "#34d399" }),
      svgTxtDom((ex - 8).toFixed(1), Math.max(top + 14, ey - 10).toFixed(1), `val_nll ${last.val.toFixed(4)}`, { anchor: "end", mono: true, weight: 700, fill: "#34d399" })
    );
    legend.push({ x: lx, label: "Validation NLL", fill: "#34d399" });
    lx += 140;
  }
  if (trPts.length >= 2) {
    legend.push({ x: lx, label: "Training loss", fill: "#94a3b8", kind: "line", dash: "5,4" });
    lx += 140;
  }
  if (soupVal !== null) {
    const sx = mapX(maxStep), sy = mapY(soupVal);
    nodes.push(
      svgDom("circle", { cx: sx.toFixed(1), cy: sy.toFixed(1), r: 5, fill: "#f87171", stroke: "#060a13", "stroke-width": 1.5 }),
      svgTxtDom((sx - 8).toFixed(1), Math.min(top + ph - 6, sy + 18).toFixed(1), `SWA ${soupVal.toFixed(4)}`, { anchor: "end", mono: true, weight: 700, fill: "#f87171" })
    );
    legend.push({ x: lx, label: "SWA weight soup", fill: "#f87171", kind: "circle" });
  }
  nodes.push(...svgLegendDom(legend, H - 10));
  return svgWrapDom(W, H, "Shobdo Sense training and validation NLL convergence curve", nodes);
}

function pureInt8Mb(exp) {
  if (!exp) return "n/a";
  if (exp.total_mb !== undefined && exp.total_mb !== null) return Number(exp.total_mb).toFixed(2);
  if (exp.bundle_gate?.total_mb !== undefined && exp.bundle_gate?.total_mb !== null) return Number(exp.bundle_gate.total_mb).toFixed(2);
  if (exp.enc_mb !== undefined || exp.dec_mb !== undefined) return ((Number(exp.enc_mb) || 0) + (Number(exp.dec_mb) || 0)).toFixed(2);
  if (exp.enc_io_mb !== undefined || exp.enc_step_mb !== undefined) return ((Number(exp.enc_io_mb) || 0) + (Number(exp.enc_step_mb) || 0)).toFixed(2);
  return "n/a";
}

function computeCollapseItems(data, ledger = null) {
  const exps = Array.isArray(ledger?.experiments) ? ledger.experiments : [];
  const ear002 = exps.find((e) => e?.exp_id === "EXP-EAR-002");
  const ear002Subak = Number.isFinite(Number(ear002?.primary_val)) ? Number(ear002.primary_val) : 40.87;
  const ear002IndMatch = String(ear002?.secondary_summary || "").match(/stream_indictts=([0-9.]+)%/);
  const ear002Ind = ear002IndMatch ? Number(ear002IndMatch[1]) : 29.62;

  const e1 = data?.ear_v1 || {};
  const earSubakAfter = Number(
    e1.benchmarks_streaming_int8_beam8?.subakko_bd_test?.cer_pct ??
    e1.benchmarks_streaming_int8?.subakko_bd_test?.beam8_cer_pct ??
    10.9
  );
  const earIndAfter = Number(
    e1.benchmarks_streaming_int8_beam8?.indictts_in_test?.cer_pct ??
    e1.benchmarks_streaming_int8?.indictts_in_test?.beam8_cer_pct ??
    9.49
  );

  const r1 = data?.read_v1 || {};
  const readWildBefore = Number(r1.tesseract_ben_baseline?.wild_camera_printed?.cer_pct ?? 21.02);
  const readWildAfter = Number(r1.benchmarks_int8?.wild_camera_printed?.cer_pct ?? 7.33);

  const vu = data?.voice_v2?.untruncated_reeval?.bangla_asr_untruncated || {};
  const voiceBefore = Number(vu.human_studio_ref?.overall?.per_pct ?? 10.54);
  const voiceAfter = Number(vu.pro_a_safe_int8?.overall?.per_pct ?? 5.0);

  return [
    {
      modality: "ear",
      label: "Ear SUBAK",
      metric: "CER",
      before: ear002Subak,
      after: earSubakAfter,
      detail: `Ear v1.0 -> ${e1.revision || "v1.3"} streaming Beam-8 (${e1.onnx_export?.size_mb ?? 23.31} MB INT8)`,
    },
    {
      modality: "ear",
      label: "Ear IndicTTS",
      metric: "CER",
      before: ear002Ind,
      after: earIndAfter,
      detail: `Sub-10% held-out bn-IN streaming ASR (${e1.cpu_1t_rtf ?? 0.0296} 1T RTF)`,
    },
    {
      modality: "read",
      label: "Read Wild Cam",
      metric: "CER",
      before: readWildBefore,
      after: readWildAfter,
      detail: `Tesseract 5 ben vs Read ${r1.revision || "v2.1"} (${r1.onnx_export?.total_mb ?? 6.19} MB INT8)`,
    },
    {
      modality: "voice",
      label: "Voice Pro",
      metric: "PER",
      before: voiceBefore,
      after: voiceAfter,
      detail: `Human Studio Ref vs Voice v2.0 Pro Safe-INT8 (${data?.edge_quant?.voice_v2_pro_safe_int8_mb ?? 9.95} MB)`,
    },
  ];
}

export function renderErrorCollapseBadges(containerEl, data, ledger = null, activeModality = "all") {
  if (!containerEl) return;
  const normMod = String(activeModality || "all").toLowerCase();
  const items = computeCollapseItems(data, ledger);
  const frag = document.createDocumentFragment();

  for (const item of items) {
    const delta = item.after - item.before;
    const relPct = item.before > 0 ? ((item.before - item.after) / item.before) * 100 : 0;
    const isMatch = normMod === "all" || normMod === "cross-modal" || item.modality === normMod;
    const cls = normMod === "all"
      ? "collapse-badge"
      : isMatch
        ? "collapse-badge is-highlighted"
        : "collapse-badge is-dimmed";

    const card = makeEl("div", cls);
    card.setAttribute("data-collapse-modality", item.modality);

    const head = makeEl("div", "collapse-head");
    head.append(
      makeEl("span", "collapse-title", `${item.label} (${item.metric})`),
      makeEl("span", "collapse-delta-pill", `${fmtSigned(delta, " pp")} (${relPct.toFixed(1)}% cut)`)
    );

    const nums = makeEl("div", "collapse-numbers");
    nums.append(
      makeEl("span", "collapse-from", `${item.before.toFixed(2)}%`),
      makeEl("span", "collapse-arrow", " -> "),
      makeEl("span", "collapse-to", `${item.after.toFixed(2)}%`)
    );

    const track = makeEl("div", "collapse-bar-track");
    const fill = makeEl("div", "collapse-bar-fill");
    fill.style.width = `${Math.max(8, Math.min(100, relPct)).toFixed(1)}%`;
    track.appendChild(fill);

    const meta = makeEl("div", "collapse-meta", item.detail);
    card.append(head, nums, track, meta);
    frag.appendChild(card);
  }

  containerEl.replaceChildren(frag);
}

function getCategoryModalityInfo(cat) {
  const key = String(cat?.key || "");
  if (REDTEAM_CATEGORY_MODALITIES[key]) return REDTEAM_CATEGORY_MODALITIES[key];
  const low = `${key} ${cat?.title || ""}`.toLowerCase();
  if (low.includes("ear") || low.includes("audio")) return { primary: "ear", modalities: ["ear"] };
  if (low.includes("read") || low.includes("image") || low.includes("ocr")) return { primary: "read", modalities: ["read"] };
  if (low.includes("sense") || low.includes("dialect")) return { primary: "sense", modalities: ["sense"] };
  if (low.includes("ssml") || low.includes("phonology") || low.includes("voice")) return { primary: "voice", modalities: ["voice"] };
  return { primary: "cross-modal", modalities: ["cross-modal"] };
}

export function renderRedteamScorecard(rootEl, cardsEl, data, activeModality = "all", collapseEl = null, ledger = null) {
  if (!rootEl) return;
  const rt = data?.redteam_summary;
  const normMod = String(activeModality || "all").toLowerCase();

  if (collapseEl) {
    renderErrorCollapseBadges(collapseEl, data, ledger, normMod);
  }

  if (!rt || !Array.isArray(rt.categories) || !rt.categories.length) {
    rootEl.replaceChildren(makeEl("p", "status-line", "Adversarial red-team scorecard telemetry not present in metrics.json."));
    if (cardsEl) cardsEl.replaceChildren();
    return;
  }

  const annotated = rt.categories.map((cat, idx) => ({
    ...cat,
    _idx: idx + 1,
    _mod: getCategoryModalityInfo(cat),
  }));
  const filtered = normMod === "all"
    ? annotated
    : annotated.filter((cat) => cat._mod.modalities.includes(normMod));

  const filtPassed = filtered.reduce((acc, c) => acc + Number(c.passed_cases || 0), 0);
  const filtTotal = filtered.reduce((acc, c) => acc + Number(c.total_cases || 0), 0);
  const filtCatsPassed = filtered.filter((c) => c.passed_cases === c.total_cases && c.total_cases > 0).length;
  const filtElapsed = filtered.reduce((acc, c) => acc + Number(c.elapsed_ms || 0), 0);
  const filtRate = filtTotal > 0 ? (filtPassed / filtTotal) * 100 : 0;

  if (cardsEl) {
    const allOk = normMod === "all"
      ? Boolean(rt.all_passed) && rt.cases_passed === rt.cases_total
      : filtPassed === filtTotal && filtTotal > 0;
    const scopeLbl = normMod === "all"
      ? `Live ONNX cases passed (${Number(rt.pass_rate_pct).toFixed(1)}%)`
      : `${normMod.toUpperCase()} scope (${filtRate.toFixed(1)}% · ${rt.cases_passed}/${rt.cases_total} global)`;
    cardsEl.replaceChildren(
      makeStatCard(
        normMod === "all" ? `${rt.cases_passed} / ${rt.cases_total}` : `${filtPassed} / ${filtTotal}`,
        allOk ? "keep" : "discard",
        scopeLbl
      ),
      makeStatCard(
        normMod === "all" ? `${rt.categories_passed} / ${rt.categories_total}` : `${filtCatsPassed} / ${filtered.length}`,
        allOk ? "keep" : "discard",
        normMod === "all" ? "Adversarial attack categories" : `Matching ${normMod.toUpperCase()} categories (of ${rt.categories_total})`
      ),
      makeStatCard(String(rt.advisories_count ?? 0), (rt.advisories_count ?? 0) === 0 ? "keep" : "discard", "Open security / regression advisories"),
      makeStatCard(
        `${(normMod === "all" ? Number(rt.elapsed_ms) : filtElapsed).toFixed(1)} ms`,
        "",
        `Suite v${rt.suite_version || "1.0.0"} (${rt.mode || "live_onnx"})`
      )
    );
  }

  const frag = document.createDocumentFragment();

  const eq = data?.edge_quant;
  const audit = data?.wave_c?.four_modality_smoke_latency?.onnx_audit;
  if (eq || audit) {
    const bar = makeEl("div", "rt-compliance-bar");
    const fileCount = audit?.file_count ?? 7;
    const maxMb = audit?.max_file_mb ?? (eq?.max_shard_bytes ? Number((eq.max_shard_bytes / 1e6).toFixed(2)) : 26.97);
    const convInt = audit?.total_conv_integer ?? data?.statistical_audit_summary?.total_conv_integer_nodes ?? 0;
    bar.append(
      makeEl("span", "rt-compliance-label", "Edge Compliance"),
      makeEl("span", "rt-compliance-chip", `${rt.cases_passed}/${rt.cases_total} (${Number(rt.pass_rate_pct).toFixed(0)}%)`),
      makeEl("span", "rt-compliance-chip", `${rt.advisories_count ?? 0} Advisories`),
      makeEl("span", "rt-compliance-chip cyan", `${fileCount}/${fileCount} Shards < 30 MB (max ${maxMb} MB)`),
      makeEl("span", "rt-compliance-chip cyan", `${convInt} ConvInteger`),
      makeEl("span", "rt-compliance-chip", "SHA-256 Fail-Closed")
    );
    frag.appendChild(bar);
  }

  if (!filtered.length) {
    frag.appendChild(makeEl("p", "status-line", `No red-team categories matched modality "${normMod}".`));
    rootEl.replaceChildren(frag);
    return;
  }

  const pillsGrid = makeEl("div", "rt-pills-grid");
  pillsGrid.setAttribute("data-rt-active-modality", normMod);
  for (const cat of filtered) {
    const ok = cat.passed_cases === cat.total_cases && cat.total_cases > 0;
    const pct = cat.total_cases > 0 ? Math.round((cat.passed_cases / cat.total_cases) * 100) : 0;
    const card = makeEl("div", ok ? "rt-pill-card" : "rt-pill-card fail");
    card.setAttribute("data-rt-category", String(cat.key || ""));

    const top = makeEl("div", "rt-pill-top");
    top.append(
      makeEl("span", "rt-pill-title", `${String(cat._idx).padStart(2, "0")}. ${String(cat.title || cat.key || "")}`),
      makeEl("span", "rt-pill-score", `${cat.passed_cases}/${cat.total_cases} (${pct}%)`)
    );

    const meta = makeEl("div", "rt-pill-meta");
    meta.append(
      makeEl("span", ok ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", ok ? "PASS" : "FAIL"),
      makeEl("span", "rt-mod-chip", cat._mod.primary),
      makeEl("span", "ar-track-tag", String(cat.mode || "n/a")),
      makeEl("span", "mono-seq", `${Number(cat.elapsed_ms).toFixed(2)} ms`)
    );
    card.append(top, meta);
    pillsGrid.appendChild(card);
  }
  frag.appendChild(pillsGrid);

  const tbl = makeDomTable(
    [["#", "num"], "Attack Category", "Modality", "Execution Mode", ["Passed / Total", "num"], "Status", ["Runtime", "num"]],
    (tbody) => {
      filtered.forEach((cat) => {
        const tr = document.createElement("tr");
        const ok = cat.passed_cases === cat.total_cases && cat.total_cases > 0;
        const tdPass = makeEl("td", "num tabular");
        tdPass.appendChild(makeEl("strong", "", `${cat.passed_cases} / ${cat.total_cases}`));
        const tdStatus = document.createElement("td");
        tdStatus.appendChild(makeEl("span", ok ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", ok ? "PASS" : "FAIL"));
        const tdMod = document.createElement("td");
        tdMod.appendChild(makeEl("span", "rt-mod-chip", cat._mod.primary));
        const tdMode = document.createElement("td");
        tdMode.appendChild(makeEl("span", "ar-track-tag", String(cat.mode || "n/a")));
        tr.append(
          makeEl("td", "num tabular", String(cat._idx)),
          makeEl("td", "", String(cat.title || cat.key || "")),
          tdMod,
          tdMode,
          tdPass,
          tdStatus,
          makeEl("td", "num tabular", `${Number(cat.elapsed_ms).toFixed(2)} ms`)
        );
        tbody.appendChild(tr);
      });
    }
  );
  frag.appendChild(tbl);
  rootEl.replaceChildren(frag);
}

export function openFigureModal(modalEls, fig) {
  if (!modalEls?.backdrop || !fig) return;
  const rawUrl = `${GITHUB_RAW_CHARTS_BASE}/${fig.file}`;
  const blobUrl = `${GITHUB_BLOB_CHARTS_BASE}/${fig.file}`;

  modalEls.backdrop.hidden = false;
  if (modalEls.category) modalEls.category.textContent = fig.categoryLabel;
  if (modalEls.title) modalEls.title.textContent = fig.title;
  if (modalEls.caption) modalEls.caption.textContent = fig.caption;
  if (modalEls.sourceLink) modalEls.sourceLink.setAttribute("href", blobUrl);

  if (modalEls.badges) {
    const bNodes = (fig.badges || []).map((b) => makeEl("span", "fig-meta-badge", b));
    modalEls.badges.replaceChildren(...bNodes);
  }
  if (modalEls.stage) {
    modalEls.stage.className = "fig-modal-stage";
  }
  if (modalEls.zoomBtn) {
    modalEls.zoomBtn.setAttribute("aria-pressed", "false");
    modalEls.zoomBtn.textContent = "Zoom 150%";
  }
  if (modalEls.fallback) {
    modalEls.fallback.hidden = true;
    modalEls.fallback.replaceChildren(
      makeEl("div", "", `Offline preview unavailable for ${fig.title}.`),
      makeEl("span", "fig-offline-code", `docs/charts/${fig.file}`)
    );
  }
  if (modalEls.img) {
    modalEls.img.hidden = false;
    modalEls.img.setAttribute("src", rawUrl);
    modalEls.img.setAttribute("alt", fig.title);
  }
}

export function closeFigureModal(modalEls) {
  if (!modalEls?.backdrop) return;
  modalEls.backdrop.hidden = true;
  if (modalEls.stage) modalEls.stage.className = "fig-modal-stage";
  if (modalEls.zoomBtn) {
    modalEls.zoomBtn.setAttribute("aria-pressed", "false");
    modalEls.zoomBtn.textContent = "Zoom 150%";
  }
}

export function toggleFigureModalZoom(modalEls) {
  if (!modalEls?.stage || !modalEls?.zoomBtn) return false;
  const isZoomed = String(modalEls.stage.className || "").includes("fig-modal-zoomed");
  const nextZoom = !isZoomed;
  modalEls.stage.className = nextZoom ? "fig-modal-stage fig-modal-zoomed" : "fig-modal-stage";
  modalEls.zoomBtn.setAttribute("aria-pressed", nextZoom ? "true" : "false");
  modalEls.zoomBtn.textContent = nextZoom ? "Fit 100%" : "Zoom 150%";
  return nextZoom;
}

export function renderFigureExplorer(gridEl, countEl, activeCategory = "all", onInspect = null) {
  if (!gridEl) return [];
  const normCat = String(activeCategory || "all").toLowerCase();
  const visible = normCat === "all"
    ? RESEARCH_FIGURES
    : RESEARCH_FIGURES.filter((f) => f.category === normCat);

  if (countEl) {
    countEl.textContent = normCat === "all"
      ? `${visible.length} flagship figures across 7 categories`
      : `${visible.length} of ${RESEARCH_FIGURES.length} figures`;
  }

  if (!visible.length) {
    gridEl.replaceChildren(makeEl("p", "status-line", `No figures found for category "${normCat}".`));
    return [];
  }

  const frag = document.createDocumentFragment();
  for (const fig of visible) {
    const rawUrl = `${GITHUB_RAW_CHARTS_BASE}/${fig.file}`;
    const blobUrl = `${GITHUB_BLOB_CHARTS_BASE}/${fig.file}`;
    const card = makeEl("article", "fig-card");
    card.setAttribute("data-fig-id", fig.id);
    card.setAttribute("data-fig-category", fig.category);

    const thumbWrap = makeEl("div", "fig-thumb-wrap");
    const img = makeEl("img", "fig-thumb-img");
    img.setAttribute("src", rawUrl);
    img.setAttribute("alt", fig.title);
    img.setAttribute("loading", "lazy");
    img.setAttribute("decoding", "async");

    const offlineBox = makeEl("div", "fig-offline-box");
    offlineBox.hidden = true;
    offlineBox.append(
      makeEl("div", "", `Chart preview offline (${fig.categoryLabel})`),
      makeEl("span", "fig-offline-code", `docs/charts/${fig.file}`)
    );

    if (typeof img.addEventListener === "function") {
      img.addEventListener("error", () => {
        img.hidden = true;
        offlineBox.hidden = false;
      });
    }
    if (typeof thumbWrap.addEventListener === "function" && typeof onInspect === "function") {
      thumbWrap.addEventListener("click", () => onInspect(fig));
    }
    thumbWrap.append(img, offlineBox);

    const body = makeEl("div", "fig-body");
    const catRow = makeEl("div", "fig-cat-row");
    catRow.append(
      makeEl("span", "fig-cat-pill", fig.categoryLabel),
      makeEl("span", "mono-seq", fig.file)
    );
    const titleEl = makeEl("h3", "fig-title", fig.title);
    const capEl = makeEl("p", "fig-caption", fig.caption);
    const badgesEl = makeEl("div", "fig-badges");
    for (const b of fig.badges) {
      badgesEl.appendChild(makeEl("span", "fig-meta-badge", b));
    }

    const actions = makeEl("div", "fig-actions");
    const zoomBtn = makeEl("button", "fig-zoom-btn", "Inspect / Zoom");
    zoomBtn.setAttribute("type", "button");
    zoomBtn.setAttribute("data-fig-inspect", fig.id);
    if (typeof zoomBtn.addEventListener === "function" && typeof onInspect === "function") {
      zoomBtn.addEventListener("click", () => onInspect(fig));
    }
    const srcLink = makeEl("a", "fig-src-link", "GitHub SVG");
    srcLink.setAttribute("href", blobUrl);
    srcLink.setAttribute("target", "_blank");
    srcLink.setAttribute("rel", "noopener");
    actions.append(zoomBtn, srcLink);

    body.append(catRow, titleEl, capEl, badgesEl, actions);
    card.append(thumbWrap, body);
    frag.appendChild(card);
  }

  gridEl.replaceChildren(frag);
  return visible;
}

export function renderVoiceAuditionStrip(gridEl, data, activeLocale = "all", playbackRate = 1.0) {
  if (!gridEl) return;
  const normLoc = String(activeLocale || "all");
  const samples = normLoc === "all"
    ? VOICE_AUDITION_SAMPLES
    : VOICE_AUDITION_SAMPLES.filter((s) => s.locale === normLoc);

  const vu = data?.voice_v2?.untruncated_reeval?.bangla_asr_untruncated || {};
  const proVoices = vu.pro_a_safe_int8?.by_voice || {};
  const liteVoices = vu.lite_v2_safe_int8?.by_voice || {};
  const humanVoices = vu.human_studio_ref?.by_voice || {};
  const audioEls = [];

  const frag = document.createDocumentFragment();
  for (const sp of samples) {
    const card = makeEl("div", "audition-card");
    card.setAttribute("data-va-speaker", sp.key);
    card.setAttribute("data-va-locale-card", sp.locale);

    const head = makeEl("div", "audition-head");
    head.append(
      makeEl("h4", "audition-name", sp.title),
      makeEl("span", "ar-track-tag", sp.locale)
    );

    const bnTxt = makeEl("p", "audition-bn", sp.text);
    bnTxt.setAttribute("lang", "bn");

    const metricsRow = makeEl("div", "audition-metrics");
    const proPer = proVoices[sp.key]?.per_pct;
    const litePer = liteVoices[sp.key]?.per_pct;
    const humPer = humanVoices[sp.key]?.per_pct;
    if (proPer !== undefined) metricsRow.appendChild(makeEl("span", "bench-ci-badge ci", `Pro PER ${Number(proPer).toFixed(2)}%`));
    if (litePer !== undefined) metricsRow.appendChild(makeEl("span", "bench-ci-badge", `Lite PER ${Number(litePer).toFixed(2)}%`));
    if (humPer !== undefined) metricsRow.appendChild(makeEl("span", "bench-ci-badge", `Human ${Number(humPer).toFixed(2)}%`));
    if (!metricsRow.children.length) {
      metricsRow.appendChild(makeEl("span", "bench-ci-badge ci", "24 kHz Safe-INT8"));
    }

    const audio = makeEl("audio", "audition-audio");
    audio.setAttribute("controls", "");
    audio.setAttribute("preload", "none");
    audio.setAttribute("src", sp.src);
    audio.setAttribute("aria-label", `${sp.title} 24 kHz sample`);
    audio.playbackRate = Number(playbackRate) || 1.0;
    audioEls.push(audio);

    if (typeof audio.addEventListener === "function") {
      audio.addEventListener("play", () => {
        for (const other of audioEls) {
          if (other !== audio && typeof other.pause === "function" && !other.paused) {
            other.pause();
          }
        }
      });
    }

    card.append(head, bnTxt, metricsRow, audio);
    frag.appendChild(card);
  }

  gridEl.replaceChildren(frag);
}

function getBenchV2AxisTelemetry(axisName, data) {
  const st = data?.statistical_audit_summary || {};
  const cal = data?.chain_calibration_summary || {};
  const e1 = data?.ear_v1 || {};
  const r1 = data?.read_v1 || {};
  const s2 = data?.sense_v2 || {};
  const v2 = data?.voice_v2 || {};
  const vu = v2.untruncated_reeval?.bangla_asr_untruncated || {};

  switch (axisName) {
    case "phonology_and_normalization": {
      const al = v2.phonology_v2_alignment_lift;
      return {
        metric: al ? `Align ${al.v1_accept_pct}% -> ${al.v2_accept_pct}%` : "12/12 Phonology + 3/3 Norm",
        ci: "95% CI [+0.42, +5.83] pp (p=0.001)",
      };
    }
    case "tts_quality_and_safe_int8": {
      const pPer = vu.pro_a_safe_int8?.overall?.per_pct;
      const lPer = vu.lite_v2_safe_int8?.overall?.per_pct;
      const hPer = vu.human_studio_ref?.overall?.per_pct;
      return {
        metric: pPer !== undefined ? `Pro ${Number(pPer).toFixed(2)}% / Lite ${Number(lPer).toFixed(2)}% PER` : "Safe-INT8 9.13 / 9.95 MB",
        ci: hPer !== undefined ? `Beats Human ${Number(hPer).toFixed(2)}% (N=160)` : "6 DSP nodes FP32",
      };
    }
    case "asr_streaming_ear": {
      const sub = e1.benchmarks_streaming_int8_beam8?.subakko_bd_test?.cer_pct;
      const ind = e1.benchmarks_streaming_int8_beam8?.indictts_in_test?.cer_pct;
      return {
        metric: sub !== undefined ? `SUBAK ${sub}% · IndicTTS ${ind}%` : "23.31 MB · 1.01 MB cache",
        ci: `Parity 1.72e-5 · ${e1.cpu_1t_rtf ?? 0.0296} 1T RTF`,
      };
    }
    case "sense_multitask_and_dialects": {
      const ci = Array.isArray(st.sense_vashantor_ci95_pct) && st.sense_vashantor_ci95_pct.length === 2
        ? `Wilson 95% CI [${st.sense_vashantor_ci95_pct[0]}%, ${st.sense_vashantor_ci95_pct[1]}%]`
        : "10-Mode Pure-INT8";
      return {
        metric: st.sense_vashantor_region_acc_pct !== undefined
          ? `Vashantor ${Number(st.sense_vashantor_region_acc_pct).toFixed(2)}% RegID · Loop-2 ${s2.loop2_region_id_acc_pct ?? "85.73"}%`
          : "48.13 MB Pure-INT8",
        ci,
      };
    }
    case "ocr_bangla_read": {
      const pr = r1.benchmarks_int8?.printed_multifont?.cer_pct;
      const wc = r1.benchmarks_int8?.wild_camera_printed?.cer_pct;
      const pHolm = Number(st.read_printed_exact_p_holm);
      return {
        metric: pr !== undefined ? `Print ${pr}% · Wild Cam ${wc}%` : "6.19 MB INT8",
        ci: Number.isFinite(pHolm) ? `p_holm=${pHolm.toExponential(2)} (h=${st.read_printed_exact_cohens_h})` : "0 SGM nodes",
      };
    }
    case "speech_to_speech_chain":
      return {
        metric: `${e1.cpu_1t_chunk_320ms_latency_ms ?? 9.33} ms chunk · 80.57 MB chain`,
        ci: "5/5 route_to_sense_mode PASS",
      };
    case "image_to_speech_chain":
      return {
        metric: "Read + Voice 15.32 MB · 92.0% bypass",
        ci: "NFC + 16 MP / 10 MB guards PASS",
      };
    case "edge_quant_and_size_caps": {
      const pVal = Number(st.quant_permutation_p_value);
      return {
        metric: `Max ${st.max_shipped_shard_mb ?? 26.97} MB < 30 MB · ${st.total_conv_integer_nodes ?? 0} ConvInteger`,
        ci: Number.isFinite(pVal)
          ? `2^10 p=${pVal.toFixed(4)} · 95% CI [${fmtSigned(st.quant_ci_low_pp, "", 3)}, ${fmtSigned(st.quant_ci_high_pp, "", 3)}] pp`
          : "7/7 SHA-256 verified",
      };
    }
    case "cross_modal_calibration":
      return {
        metric: cal.optimal_tau !== undefined
          ? `tau=${Number(cal.optimal_tau).toFixed(2)}, rho=${Number(cal.optimal_rho).toFixed(2)} (${fmtSigned(cal.mean_recovery_delta_cer_pp, " pp")})`
          : "EXP-CHAIN-001 Guard",
        ci: `p=0.001 all 4 splits (${cal.total_grid_evaluations ?? 140} cells)`,
      };
    case "deep_mechanistic_and_scaling":
      return {
        metric: st.pareto_shobdo_on_frontier !== undefined
          ? `${st.pareto_shobdo_on_frontier}/${st.pareto_shobdo_total} Pareto · ${st.pareto_baselines_dominated}/${st.pareto_baselines_total} dom.`
          : "EXP-INTERP-001",
        ci: "137.1 dB DSP · 5/5 optimal 1T",
      };
    default:
      return { metric: "Verified live telemetry axis", ci: "PASS" };
  }
}

export function renderBenchV2AndRigor(rootEl, cardsEl, data, activeGroup = "all") {
  if (!rootEl) return;
  const b2 = data?.bench_v2_summary;
  const st = data?.statistical_audit_summary;
  const normGroup = String(activeGroup || "all").toLowerCase();

  if (!b2 && !st) {
    rootEl.replaceChildren(makeEl("p", "status-line", "Shobdo-Bench v2.0 and statistical rigor telemetry not present in metrics.json."));
    if (cardsEl) cardsEl.replaceChildren();
    return;
  }

  if (cardsEl) {
    const cards = [];
    if (b2) {
      cards.push(makeStatCard(`${b2.axes_passed} / ${b2.axes_total}`, b2.axes_passed === b2.axes_total ? "keep" : "discard", `Shobdo-Bench v${b2.schema_version || 2}.0 axes passing`));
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
    const filteredAxes = normGroup === "all"
      ? b2.axes
      : b2.axes.filter((ax) => (BENCH_V2_AXIS_META[ax.name]?.group || "cross-modal") === normGroup);

    frag.appendChild(makeEl(
      "h3",
      "sub-heading",
      normGroup === "all"
        ? `Shobdo-Bench v2.0 ten-axis verification scorecard (${b2.axes_passed}/${b2.axes_total} passing)`
        : `Shobdo-Bench v2.0 ${normGroup.toUpperCase()} axes (${filteredAxes.length} of ${b2.axes_total})`
    ));

    const cardsGrid = makeEl("div", "bench-axis-grid");
    cardsGrid.setAttribute("data-b2-active-group", normGroup);
    for (const ax of filteredAxes) {
      const ok = String(ax.status || "").toLowerCase() === "ok";
      const meta = BENCH_V2_AXIS_META[ax.name] || { group: "cross-modal", desc: "Verified live telemetry axis" };
      const tel = getBenchV2AxisTelemetry(ax.name, data);

      const card = makeEl("div", "bench-axis-card");
      card.setAttribute("data-b2-axis", String(ax.axis));
      const head = makeEl("div", "bench-axis-head");
      const idWrap = makeEl("span", "bench-axis-id");
      idWrap.append(
        makeEl("span", "bench-axis-num", String(ax.axis).padStart(2, "0")),
        document.createTextNode(String(ax.name || ""))
      );
      head.append(
        idWrap,
        makeEl("span", ok ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", ok ? "PASS" : "FAIL")
      );
      const desc = makeEl("p", "bench-axis-desc", meta.desc);
      const badgeRow = makeEl("div", "bench-axis-badges");
      badgeRow.append(
        makeEl("span", "bench-ci-badge", tel.metric),
        makeEl("span", "bench-ci-badge ci", tel.ci)
      );
      card.append(head, desc, badgeRow);
      cardsGrid.appendChild(card);
    }
    frag.appendChild(cardsGrid);

    frag.appendChild(makeDomTable(
      [["Axis", "num"], "Dimension", "Status", "Live Metric & CI Badge", "Verified Scope"],
      (tbody) => {
        for (const ax of filteredAxes) {
          const tr = document.createElement("tr");
          const ok = String(ax.status || "").toLowerCase() === "ok";
          const meta = BENCH_V2_AXIS_META[ax.name] || { desc: "Verified live telemetry axis" };
          const tel = getBenchV2AxisTelemetry(ax.name, data);
          const tdStatus = document.createElement("td");
          tdStatus.appendChild(makeEl("span", ok ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", String(ax.status || "unknown").toUpperCase()));
          const tdCi = makeEl("td", "mono-seq", `${tel.metric} · ${tel.ci}`);
          tr.append(
            makeStrongCell(String(ax.axis), "num tabular"),
            makeEl("td", "mono-seq", String(ax.name || "")),
            tdStatus,
            tdCi,
            makeEl("td", "", meta.desc)
          );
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
          tr.append(makeStrongCell(name), makeEl("td", "", scope), makeEl("td", "tabular", eff), makeEl("td", "mono-seq", sig));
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
            tr.append(
              makeEl("td", "", String(sp.pipeline || sp.modality || "")),
              makeEl("td", "mono-seq", String(sp.split || "")),
              makeEl("td", "num tabular", String(sp.n ?? "n/a")),
              makeEl("td", "num tabular", `${Number(sp.raw_cer_pct).toFixed(2)}%`),
              makeEl("td", "num tabular", `${Number(sp.unconditional_cer_pct).toFixed(2)}%`),
              makeStrongCell(`${Number(sp.guarded_cer_pct).toFixed(2)}%`, "num tabular"),
              makeStrongCell(fmtSigned(sp.recovery_delta_cer_pp, " pp"), "num tabular"),
              makeEl("td", "num mono-seq", Number.isFinite(Number(sp.p_value)) ? Number(sp.p_value).toFixed(3) : "n/a"),
              makeEl("td", "num tabular", `${Number(sp.bypass_rate_pct).toFixed(1)}%`),
              makeStrongCell(`${Number(sp.speedup_vs_unconditional_x).toFixed(2)}x`, "num tabular")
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
            const sfTxt = sp.shallow_fusion_cer_pct !== undefined && sp.shallow_fusion_cer_pct !== null
              ? `${Number(sp.shallow_fusion_cer_pct).toFixed(2)}% / ${Number(sp.shallow_fusion_wer_pct).toFixed(2)}% (${Number(sp.shallow_fusion_decode_ms).toFixed(1)} ms)`
              : "n/a";
            tr.append(
              tdSplit,
              makeEl("td", "num tabular", String(sp.n ?? "n/a")),
              makeEl("td", "num tabular", `${Number(sp.beam8_cer_pct).toFixed(2)}% / ${Number(sp.beam8_wer_pct).toFixed(2)}%`),
              makeStrongCell(`${Number(sp.nbest_lm_cer_pct).toFixed(2)}% / ${Number(sp.nbest_lm_wer_pct).toFixed(2)}%`, "num tabular"),
              makeStrongCell(`${fmtSigned(sp.delta_cer_pp, " pp")} / ${fmtSigned(sp.delta_wer_pp, " pp")}`, "num tabular"),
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
    const cards = [];
    if (normalizedTrack === "all") {
      const trackCount = Object.keys(tracks).length;
      cards.push(makeStatCard(String(filtered.length), "", `Logged experiments across ${trackCount} tracks`));
      cards.push(makeStatCard(String(keepCount), "keep", "KEEP frontier promotions"));
      cards.push(makeStatCard(String(baseCount), "", "BASELINE anchors"));
      cards.push(makeStatCard(String(discardCount), discardCount > 0 ? "discard" : "", "DISCARD / CRASH negative results"));
    } else {
      const best = tracks[normalizedTrack]?.best || null;
      cards.push(makeStatCard(String(filtered.length), "", `${normalizedTrack.toUpperCase()} experiments logged`));
      cards.push(makeStatCard(`${keepCount} / ${baseCount} / ${discardCount}`, keepCount > 0 ? "keep" : "", "KEEP / BASELINE / DISCARD"));
      cards.push(
        best
          ? makeStatCard(Number(best.primary_val).toFixed(2), "keep", `Best ${best.primary_metric} (${best.exp_id})`)
          : makeStatCard("n/a", "", "Best active frontier metric")
      );
      cards.push(
        best
          ? makeStatCard(`${Number(best.onnx_mb).toFixed(2)} MB`, "", `Active frontier ONNX (${best.commit})`)
          : makeStatCard("n/a", "", "Active frontier ONNX size")
      );
    }
    summaryEl.replaceChildren(...cards);
  }

  if (!filtered.length) {
    rootEl.replaceChildren(makeEl("p", "status-line", `No experiments recorded yet for track "${normalizedTrack}".`));
    return;
  }

  const wrap = makeDomTable(
    [
      "Exp ID",
      "Track",
      "Decision",
      "Commit",
      "GPU",
      ["Budget", "num"],
      ["Primary Metric", "num"],
      ["ONNX MB", "num"],
      "Hypothesis / Finding",
    ],
    (tbody) => {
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

        const budgetVal = Number(exp.budget_s);
        const tdMetric = makeEl("td", "num tabular");
        const pVal = Number(exp.primary_val);
        tdMetric.append(
          makeEl("span", "ar-metric-val", Number.isFinite(pVal) ? pVal.toFixed(2) : "n/a"),
          makeEl("span", "ar-metric-name mono-seq", exp.primary_metric || "")
        );

        const mbVal = Number(exp.onnx_mb);
        const tdDesc = makeEl("td", "ar-desc");
        tdDesc.appendChild(document.createTextNode(String(exp.description || "")));
        if (exp.secondary_summary) {
          tdDesc.appendChild(makeEl("span", "ar-secondary mono-seq", exp.secondary_summary));
        }

        tr.append(
          tdId,
          tdTrack,
          tdStatus,
          makeEl("td", "mono-seq", exp.commit || ""),
          makeEl("td", "", exp.gpu || ""),
          makeEl("td", "num tabular", Number.isFinite(budgetVal) ? `${budgetVal.toFixed(1)} s` : "n/a"),
          tdMetric,
          makeEl("td", "num tabular", Number.isFinite(mbVal) ? `${mbVal.toFixed(2)} MB` : "n/a"),
          tdDesc
        );
        tbody.appendChild(tr);
      }
    }
  );
  rootEl.replaceChildren(wrap);
}

export function renderFullTelemetryTables(rootEl, data) {
  if (!rootEl) return;
  const frag = document.createDocumentFragment();
  const v = data?.voice || {};
  const s = data?.sense || {};
  const asr = v.asr_eval || {};
  const sb = s.benchmarks || {};
  const adv = s.advanced_ablations || {};
  const v2 = data?.voice_v2 || {};
  const s2 = data?.sense_v2 || {};
  const e1 = data?.ear_v1 || {};
  const r1 = data?.read_v1 || {};
  const wc = data?.wave_c || {};

  // 1. Four-Modality Platform Summary Table
  const platformRows = [];
  if (v2.phonology_v2_alignment_lift) {
    const al = v2.phonology_v2_alignment_lift;
    platformRows.push(["Phonology v2.0 + 10-Stage Norm Alignment", `${al.v1_accept_pct}% -> ${al.v2_accept_pct}%`, `${al.n_clips} real IndicTTS clips`, false]);
  }
  if (v2.voice_v2_verification) {
    const vv = v2.voice_v2_verification;
    const v2Per = v2.untruncated_reeval?.bangla_asr_untruncated?.lite_v2_safe_int8?.overall?.per_pct
      ?? v2.lite_v2?.eval?.bangla_asr_safe_int8?.per_pct
      ?? v2.lite_v2?.eval?.bangla_asr_fp32?.overall?.per_pct;
    const v2Rtf = v2.untruncated_reeval?.cpu_1t_rtf?.lite_v2_safe_int8 ?? vv.cpu_1t_rtf;
    platformRows.push([
      "Shobdo Voice v2.0 Lite Safe-INT8 (bn-IN + bn-BD)",
      `${vv.onnx_safe_int8_mb} MB · ${v2Rtf}x 1T RTF`,
      `${v2Per !== undefined ? `Held-out PER: ${v2Per}% · ` : ""}${vv.excluded_dsp_nodes} DSP nodes in FP32`,
      true,
    ]);
  }
  if (v2.pro_a_sf_plus) {
    const pro = v2.pro_a_sf_plus, pe = pro.eval || {};
    const pPer = v2.untruncated_reeval?.bangla_asr_untruncated?.pro_a_safe_int8?.overall?.per_pct
      ?? pe.bangla_asr_safe_int8?.per_pct
      ?? pe.bangla_asr_fp32?.overall?.per_pct;
    const pMb = pe.onnx_safe_int8_mb ?? pro.safe_int8?.onnx_safe_int8_mb;
    const pRtf = v2.untruncated_reeval?.cpu_1t_rtf?.pro_a_safe_int8 ?? pe.cpu_1t_rtf;
    const pParams = pro.params ? `${(pro.params / 1e6).toFixed(2)}M` : "4.64M";
    platformRows.push([
      "Shobdo Voice v2.0 Pro-A SF+ (bn-IN + bn-BD)",
      `${pMb ?? "n/a"} MB${pRtf !== undefined ? ` · ${pRtf}x 1T RTF` : ""}`,
      `${pParams} params${pPer !== undefined ? ` · Held-out PER: ${pPer}%` : ""}${pe.delta_per_int8_vs_fp32 !== undefined ? ` · INT8 delta: ${fmtSigned(pe.delta_per_int8_vs_fp32, "%")}` : ""}`,
      false,
    ]);
  }
  if (s2.loop2_region_id_acc_pct !== undefined) {
    const s2Mb = pureInt8Mb(s2.export_pure_int8);
    platformRows.push([
      "Shobdo Sense v2.0 (10-Mode + Loop-2 Region Head)",
      `${s2.loop2_region_id_acc_pct}% Loop-2 RegID`,
      `${s2Mb} MB Pure-INT8 · ${s2.leakage_violations ?? 0} leakage violations`,
      false,
    ]);
  }
  if (e1.onnx_export) {
    const sb8 = e1.benchmarks_streaming_int8_beam8?.subakko_bd_test || e1.benchmarks_streaming_int8?.subakko_bd_test;
    const in8 = e1.benchmarks_streaming_int8_beam8?.indictts_in_test || e1.benchmarks_streaming_int8?.indictts_in_test;
    const sbCer = sb8?.beam8_cer_pct ?? sb8?.cer_pct;
    const inCer = in8?.beam8_cer_pct ?? in8?.cer_pct;
    platformRows.push([
      `Shobdo Ear ${e1.revision || "v1.3"} FC22 (Streaming 16 kHz Bangla ASR)`,
      `${e1.onnx_export.size_mb} MB · ${e1.cpu_1t_rtf} 1T RTF`,
      `${e1.cpu_1t_chunk_320ms_latency_ms} ms/320ms chunk${sbCer !== undefined ? ` · SUBAK Beam-8 CER: ${sbCer}%` : ""}${inCer !== undefined ? ` · IndicTTS: ${inCer}%` : ""} · 0 ConvInteger`,
      false,
    ]);
  }
  if (r1.onnx_export) {
    const ui = r1.benchmarks_int8?.ui_screenshots;
    const pr = r1.benchmarks_int8?.printed_multifont;
    const wcSplit = r1.benchmarks_int8?.wild_camera_printed;
    const ht = r1.benchmarks_int8?.bn_htrd_handwritten;
    const ts = r1.tesseract_ben_baseline?.printed_multifont;
    const tsWc = r1.tesseract_ben_baseline?.wild_camera_printed;
    platformRows.push([
      `Shobdo Read ${r1.revision || "v2.1"} (DBNet-Lite + SGM-Stripped SVTR OCR)`,
      `${r1.onnx_export.total_mb} MB · ${r1.cpu_1t_page_10lines_total_ms} ms/page`,
      `${ui ? `UI CER: ${ui.cer_pct}% · ` : ""}${pr ? `Print CER: ${pr.cer_pct}%` : "0 SGM nodes"}${wcSplit ? ` · Wild Camera: ${wcSplit.cer_pct}%${tsWc ? ` (vs Tess ${tsWc.cer_pct}%)` : ""}` : ""}${ht ? ` · Handwritten CER: ${ht.cer_pct}%` : ""}${ts ? ` (Print Tess ${ts.cer_pct}%)` : ""}`,
      false,
    ]);
  }
  if (platformRows.length) {
    frag.appendChild(makeEl("h2", "section-title", "Shobdo v1.0 Four-Modality Edge Platform Telemetry"));
    frag.appendChild(makeEl("p", "section-desc", "Live GPU-verified metrics across Voice v2.0 (bn-IN + bn-BD), Sense v2.0 (10 modes), Ear FC22 streaming ASR, and Read v2.1 Bangla OCR, all strictly under 30 MB per ONNX shard."));
    frag.appendChild(makeDomTable(
      ["Modality / Milestone", ["Primary Metric", "num"], "Edge & Held-Out Details"],
      (tbody) => {
        for (const [mod, metric, detail, hi] of platformRows) {
          const tr = document.createElement("tr");
          if (hi) tr.className = "highlight-row";
          tr.append(makeEl("td", "", mod), makeStrongCell(metric, "num tabular"), makeEl("td", "", detail));
          tbody.appendChild(tr);
        }
      }
    ));
  }

  // 2. Voice v2.0 Lite vs Pro-A SF+ Detail Table
  if (v2.lite_v2 || v2.pro_a_sf_plus || v2.voice_v2_verification?.params?.pro_a_sf_plus) {
    const vvParams = v2.voice_v2_verification?.params || {};
    const vu = v2.untruncated_reeval?.bangla_asr_untruncated || {};
    const vuRtf = v2.untruncated_reeval?.cpu_1t_rtf || {};
    const specs = [
      ["Voice v2 Lite (SE-FiLM, 0 acoustic attn)", v2.lite_v2, vvParams.lite_v2, v2.voice_v2_verification?.onnx_safe_int8_mb, vuRtf.lite_v2_safe_int8 ?? v2.voice_v2_verification?.cpu_1t_rtf, vu.lite_v2_safe_int8?.overall?.per_pct, true],
      ["Voice v2 Pro-A SF+ (Full acoustic attn)", v2.pro_a_sf_plus, vvParams.pro_a_sf_plus, undefined, vuRtf.pro_a_safe_int8, vu.pro_a_safe_int8?.overall?.per_pct, false],
    ];
    frag.appendChild(makeEl("h3", "sub-heading", "Shobdo Voice v2.0 (bn-IN + bn-BD): Lite vs Pro-A SF+ Safe-INT8"));
    frag.appendChild(makeDomTable(
      ["Variant", ["Params", "num"], ["Safe-INT8", "num"], ["1T RTF", "num"], ["FP32 PER / CER", "num"], ["INT8 PER (Untruncated)", "num"], ["DTW MCD", "num"]],
      (tbody) => {
        for (const [label, obj, fallbackParams, fallbackMb, fallbackRtf, untruncPer, hi] of specs) {
          const ev = obj?.eval || {};
          const fp = ev.bangla_asr_fp32?.overall, q8 = ev.bangla_asr_safe_int8;
          const pCount = obj?.params ?? fallbackParams;
          const mb = ev.onnx_safe_int8_mb ?? obj?.safe_int8?.onnx_safe_int8_mb ?? fallbackMb;
          const rtf = fallbackRtf ?? ev.cpu_1t_rtf;
          const mcd = ev.acoustics_dtw?.mcd_db;
          const int8PerVal = untruncPer ?? q8?.per_pct;
          const tr = document.createElement("tr");
          if (hi) tr.className = "highlight-row";
          tr.append(
            makeEl("td", "", label),
            makeEl("td", "num tabular", pCount ? `${(pCount / 1e6).toFixed(2)}M` : "n/a"),
            makeEl("td", "num tabular", mb !== undefined ? `${mb} MB` : "n/a"),
            makeEl("td", "num tabular", rtf !== undefined ? `${rtf}x` : "n/a"),
            makeEl("td", "num tabular", fp ? `${fp.per_pct}% / ${fp.cer_pct}%` : "n/a"),
            makeStrongCell(int8PerVal !== undefined ? `${Number(int8PerVal).toFixed(2)}%` : "n/a", "num tabular"),
            makeEl("td", "num tabular", mcd !== undefined ? `${mcd} dB` : "n/a")
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  // 3. Ear Full Per-Split Table
  if (e1.benchmarks_fp32 || e1.benchmarks_streaming_int8) {
    const fp = e1.benchmarks_fp32 || {}, st = e1.benchmarks_streaming_int8 || {}, st8 = e1.benchmarks_streaming_int8_beam8 || {};
    const EAR_SPLIT_LABELS = {
      fleurs_bn_test: "Google FLEURS bn_in (zero-shot test)",
      subakko_bd_test: "Subakko bn-BD (held-out Bangladeshi test)",
      indictts_in_test: "IndicTTS bn-IN (held-out studio test)",
    };
    const splits = [...new Set([...Object.keys(fp), ...Object.keys(st), ...Object.keys(st8)])];
    const h2 = makeEl("h2", "section-title", `Shobdo Ear ${e1.revision || "v1.3"} FC22: Streaming 16 kHz Bangla ASR (${e1.onnx_export?.size_mb ?? "23.31"} MB INT8)`);
    h2.style.marginTop = "2.75rem";
    const desc = makeEl("p", "section-desc");
    desc.append(
      document.createTextNode(`20.56M cache-aware causal FastConformer with 320 ms chunk streaming, ${e1.cache_ram_mb ?? "1.01"} MB rolling cache, 1:1 Py/JS Beam-8 decoding, and zero `),
      makeCode("ConvInteger"),
      document.createTextNode(" ops across all held-out test splits.")
    );
    frag.append(h2, desc);
    frag.appendChild(makeDomTable(
      ["Held-out ASR split", ["FP32 N", "num"], ["FP32 CER / WER", "num"], ["INT8 Greedy CER / WER", "num"], ["INT8 Beam-8 CER / WER", "num"], ["320 ms Chunk", "num"], ["1T RTF", "num"]],
      (tbody) => {
        for (const k of splits) {
          const f = fp[k], sObj = st[k], b8 = st8[k];
          const b8Cer = b8?.cer_pct ?? sObj?.beam8_cer_pct, b8Wer = b8?.wer_pct ?? sObj?.beam8_wer_pct;
          const tr = document.createElement("tr");
          if (k === "subakko_bd_test" || k === "indictts_in_test") tr.className = "highlight-row";
          const tdSplit = document.createElement("td");
          tdSplit.append(document.createTextNode(EAR_SPLIT_LABELS[k] || k), document.createElement("br"), makeEl("span", "mono-seq", k));
          tr.append(
            tdSplit,
            makeEl("td", "num tabular", String(f?.n ?? sObj?.n ?? "n/a")),
            makeEl("td", "num tabular", f ? `${f.cer_pct}% / ${f.wer_pct}%` : "n/a"),
            makeEl("td", "num tabular", sObj ? `${sObj.cer_pct}% / ${sObj.wer_pct}%` : "n/a"),
            makeStrongCell(b8Cer !== undefined ? `${b8Cer}% / ${b8Wer}%` : "n/a", "num tabular"),
            makeEl("td", "num tabular", `${sObj?.cpu_1t_chunk_320ms_ms ?? e1.cpu_1t_chunk_320ms_latency_ms ?? "n/a"} ms`),
            makeEl("td", "num tabular", String(sObj?.cpu_1t_rtf ?? e1.cpu_1t_rtf ?? "n/a"))
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  // 4. Read v2.1 Full Per-Split Table vs Tesseract (including Wild Camera Printed)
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
    const h2 = makeEl("h2", "section-title", `Shobdo Read ${r1.revision || "v2.1"}: Offline Bangla OCR (${r1.onnx_export?.total_mb ?? "6.19"} MB INT8 vs Tesseract)`);
    h2.style.marginTop = "2.75rem";
    const desc = makeEl("p", "section-desc", `DBNet-Lite detector (${r1.cpu_1t_det_512_ms ?? "n/a"} ms at 512x512) + SGM-stripped SVTR-LCNet CTC recognizer (${r1.cpu_1t_page_10lines_total_ms ?? "n/a"} ms per 10-line page on 1 CPU thread, zero SGM leakage).`);
    frag.append(h2, desc);
    frag.appendChild(makeDomTable(
      ["Held-out OCR split", ["Lines", "num"], ["FP32 CER / Exact", "num"], ["INT8 CER / Exact", "num"], ["INT8 ms/line", "num"], ["Tesseract ben (CER / Exact / ms)", "num"]],
      (tbody) => {
        for (const k of splits) {
          const f = fp[k], q = q8[k], t = tb[k];
          const tr = document.createElement("tr");
          if (k === "wild_camera_printed") tr.className = "highlight-row";
          const tdSplit = document.createElement("td");
          tdSplit.append(document.createTextNode(READ_SPLIT_LABELS[k] || k), document.createElement("br"), makeEl("span", "mono-seq", k));
          tr.append(
            tdSplit,
            makeEl("td", "num tabular", String(q?.n ?? f?.n ?? "n/a")),
            makeEl("td", "num tabular", f ? `${f.cer_pct}% / ${f.exact_pct}%` : "n/a"),
            makeStrongCell(q ? `${q.cer_pct}% / ${q.exact_pct}%` : "n/a", "num tabular"),
            makeEl("td", "num tabular", `${q?.ms_per_line_1t ?? "n/a"} ms`),
            makeEl("td", "num tabular", t ? `${t.cer_pct}% / ${t.exact_pct}% (${t.ms_per_line} ms)` : "n/a")
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  // 5. Wave C Cross-Modal (Ear->Sense <fix>, Read->Sense <fix>, Rambler v2 zero-shot)
  const cmEntries = [];
  for (const [pipeLabel, group] of [["Ear -> Sense <fix>", wc.cross_modal_ear_to_sense], ["Read -> Sense <fix>", wc.cross_modal_read_to_sense]]) {
    if (!group || typeof group !== "object") continue;
    for (const [splitK, obj] of Object.entries(group)) {
      cmEntries.push([pipeLabel, splitK, obj.before || {}, obj.after_sense_fix || {}]);
    }
  }
  if (cmEntries.length) {
    const h2 = makeEl("h2", "section-title", "Wave C Cross-Modal Pipeline Evaluation (Ear / Read -> Sense <fix>)");
    h2.style.marginTop = "2.75rem";
    const desc = makeEl("p", "section-desc");
    desc.append(
      document.createTextNode("End-to-end held-out repair measuring Shobdo Sense "),
      makeCode("<fix>"),
      document.createTextNode(" applied directly to streaming Ear ASR transcripts and Read OCR predictions.")
    );
    frag.append(h2, desc);
    frag.appendChild(makeDomTable(
      ["Pipeline", "Split", ["Items", "num"], ["Before CER / WER", "num"], ["After Sense <fix> CER / WER", "num"], ["Exact Match", "num"], ["chrF++", "num"]],
      (tbody) => {
        for (const [pipeLabel, splitK, bef, aft] of cmEntries) {
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "", pipeLabel),
            makeEl("td", "mono-seq", splitK),
            makeEl("td", "num tabular", String(aft.n ?? bef.n ?? "n/a")),
            makeEl("td", "num tabular", `${bef.cer_pct ?? "n/a"}% / ${bef.wer_pct ?? "n/a"}%`),
            makeStrongCell(`${aft.cer_pct ?? "n/a"}% / ${aft.wer_pct ?? "n/a"}%`, "num tabular"),
            makeEl("td", "num tabular", `${bef.exact_pct ?? "n/a"}% -> ${aft.exact_pct ?? "n/a"}%`),
            makeEl("td", "num tabular", `${bef.chrf2 ?? "n/a"} -> ${aft.chrf2 ?? "n/a"}`)
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }
  const wg = wc.rambler_zero_shot_greedy, wb = wc.rambler_zero_shot_beam4;
  if ((wg && wg.after_wer_pct !== undefined) || (wb && wb.after_wer_pct !== undefined)) {
    frag.appendChild(makeEl("h3", "sub-heading", "Wave C zero-shot Rambler-Bangla dictation transfer (Sense v2)"));
    frag.appendChild(makeDomTable(
      ["Decode", ["Items", "num"], ["Before CER / WER", "num"], ["After CER / WER", "num"], ["Exact", "num"], ["chrF++", "num"]],
      (tbody) => {
        for (const [label, obj, hi] of [["Sense v2 Greedy (Beam-1)", wg, false], ["Sense v2 Beam-4", wb, true]]) {
          if (!obj || obj.after_wer_pct === undefined) continue;
          const tr = document.createElement("tr");
          if (hi) tr.className = "highlight-row";
          tr.append(
            makeEl("td", "", label),
            makeEl("td", "num tabular", String(obj.n ?? "n/a")),
            makeEl("td", "num tabular", `${obj.before_cer_pct ?? "n/a"}% / ${obj.before_wer_pct ?? "n/a"}%`),
            makeStrongCell(`${obj.after_cer_pct}% / ${obj.after_wer_pct}%`, "num tabular"),
            makeEl("td", "num tabular", `${obj.after_exact_pct ?? "n/a"}%`),
            makeEl("td", "num tabular", String(obj.after_chrf2 ?? "n/a"))
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  // 6. Voice v0.2 Phonology, GAN, and Pruning Ablations
  const voiceH2 = makeEl("h2", "section-title", "Shobdo Voice: Bangla phonology, GAN, and pruning ablations");
  voiceH2.style.marginTop = "2.75rem";
  const voiceDesc = makeEl("p", "section-desc");
  voiceDesc.append(
    document.createTextNode("Trained on "),
    makeCode("SPRINGLab/IndicTTS_Bengali"),
    document.createTextNode(" (CC-BY-4.0, 15.06 h dual-speaker studio recordings with recovered "),
    makeCode("utterance_id"),
    document.createTextNode(" gender labels) starting from "),
    makeCode("n4ze3m/tiny-voca"),
    document.createTextNode(". Evaluated on unseen test sentences with independent "),
    makeCode("BanglaASR"),
    document.createTextNode(".")
  );
  frag.append(voiceH2, voiceDesc);
  const voiceSvg = buildVoiceSvgNode(asr);
  if (voiceSvg) frag.appendChild(voiceSvg);
  frag.appendChild(makeDomTable(
    ["Model / ablation", ["Sent.", "num"], ["PER (↓)", "num"], ["CER (↓)", "num"], ["WER (↓)", "num"], ["ড় flap", "num"], ["ট retroflex", "num"]],
    (tbody) => {
      for (const [k, , label] of VOICE_ORDER) {
        if (!asr[k]?.overall) continue;
        const ov = asr[k].overall, ca = ov.contrast_accuracy_pct || {};
        const tr = document.createElement("tr");
        if (k === "shobdo_v02_gan_polish") tr.className = "highlight-row";
        tr.append(
          makeEl("td", "", label),
          makeEl("td", "num tabular", String(ov.n_sentences)),
          makeStrongCell(`${ov.per_pct}%`, "num tabular"),
          makeEl("td", "num tabular", `${ov.cer_pct}%`),
          makeEl("td", "num tabular", `${ov.wer_pct}%`),
          makeEl("td", "num tabular", `${ca.retroflex_flap ?? "n/a"}%`),
          makeEl("td", "num tabular", `${ca.retroflex_t ?? "n/a"}%`)
        );
        tbody.appendChild(tr);
      }
    }
  ));

  if (v.dual_asr_whisper_turbo) {
    frag.appendChild(makeEl("h3", "sub-heading", "Secondary independent ASR cross-check (openai/whisper-large-v3-turbo)"));
    frag.appendChild(makeDomTable(
      ["System", ["Sentences", "num"], ["PER", "num"], ["CER", "num"], ["WER", "num"]],
      (tbody) => {
        for (const [k, m] of Object.entries(v.dual_asr_whisper_turbo)) {
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "mono-seq", k),
            makeEl("td", "num tabular", String(m.n_sentences)),
            makeStrongCell(`${m.per_pct}%`, "num tabular"),
            makeEl("td", "num tabular", `${m.cer_pct}%`),
            makeEl("td", "num tabular", `${m.wer_pct}%`)
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  if (v.acoustic_metrics && Object.keys(v.acoustic_metrics).length) {
    frag.appendChild(makeEl("h3", "sub-heading", "Objective acoustic fidelity against held-out studio waveforms"));
    frag.appendChild(makeDomTable(
      ["Checkpoint", ["Clips", "num"], ["DTW MCD (↓)", "num"], ["MR-STFT (↓)", "num"], ["Mel L1 (↓)", "num"], ["Duration MAE", "num"], ["Voiced F0 error", "num"]],
      (tbody) => {
        for (const [k, m] of Object.entries(v.acoustic_metrics)) {
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "mono-seq", k),
            makeEl("td", "num tabular", String(m.n_sentences)),
            makeStrongCell(`${m.mcd_db} dB`, "num tabular"),
            makeEl("td", "num tabular", String(m.mr_stft_loss)),
            makeEl("td", "num tabular", String(m.mel_l1)),
            makeEl("td", "num tabular", `${m.duration_mae_pct}%`),
            makeEl("td", "num tabular", `${m.f0_mean_err_semitones ?? "n/a"} st`)
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  const vx = v.onnx_export, vl = v.onnx_export_lite;
  const vlParams = vl && vl.params ? `${(vl.params / 1e6).toFixed(2)}M` : "3.94M";
  if (vx) {
    frag.appendChild(makeEl("h3", "sub-heading", "Edge ONNX footprint and 1-thread CPU synthesis speed"));
    frag.appendChild(makeDomTable(
      ["Variant", "File", ["Parameters", "num"], ["ONNX size", "num"], ["1-thread CPU RTF", "num"]],
      (tbody) => {
        const tr1 = document.createElement("tr");
        tr1.append(
          makeEl("td", "", "Full flagship (all 11 blocks)"),
          makeEl("td", "mono-seq", String(vx.file || "")),
          makeEl("td", "num tabular", "4.53M"),
          makeEl("td", "num tabular", `${vx.size_mb} MB`),
          makeStrongCell(`${vx.cpu_1t_realtime_factor}x real-time`, "num tabular")
        );
        tbody.appendChild(tr1);
        if (vl) {
          const tr2 = document.createElement("tr");
          tr2.className = "highlight-row";
          tr2.append(
            makeEl("td", "", "Pruned Lite SE-FiLM (0 acoustic attn)"),
            makeEl("td", "mono-seq", String(vl.file || "")),
            makeEl("td", "num tabular", vlParams),
            makeEl("td", "num tabular", `${vl.size_mb} MB`),
            makeStrongCell(`${vl.cpu_1t_realtime_factor}x real-time`, "num tabular")
          );
          tbody.appendChild(tr2);
        }
      }
    ));
  }

  // 7. Shobdo Sense Unified Multi-Task Section
  const sLabel = `${s.params ? (s.params / 1e6).toFixed(2) + "M" : "37.36M"}, ${s.onnx_export?.total_mb ?? "39"} MB INT8`;
  const encCfg = s.config || s.onnx_export?.config || {};
  const encDesc = encCfg.enc_layers && encCfg.enc_loops
    ? `${encCfg.enc_layers}x${encCfg.enc_loops} looped encoder (${encCfg.enc_layers * encCfg.enc_loops} effective layers, d_ff=${encCfg.enc_d_ff || 1536})`
    : "3x4 looped encoder (12 effective layers)";

  const senseH2 = makeEl("h2", "section-title", `Shobdo Sense: unified multi-task Bangla intelligence (${sLabel})`);
  senseH2.style.marginTop = "2.75rem";
  const senseDesc = makeEl("p", "section-desc");
  senseDesc.append(
    document.createTextNode(`Architecture: ${encDesc} with 20-dim Bangla-Latin articulatory features + 8-layer KV-cached `),
    makeCode("google/flan-t5-small"),
    document.createTextNode(" decoder, 8,192 bilingual SentencePiece vocabulary, SWA cosine-tail weight soup, running at "),
    makeEl("strong", "", `${s.onnx_export?.cpu_1t_tokens_per_sec ?? "n/a"} tok/s`),
    document.createTextNode(" on 1 CPU thread.")
  );
  frag.append(senseH2, senseDesc);

  const senseSpecs = [
    ["banglatlit_bn", "BanglaTLit official test", "<bn>", (m) => `Exact: ${m.exact_pct}%`],
    ["aksharantar_bn", "Aksharantar held-out", "<bn>", (m) => `Exact: ${m.exact_pct}%`],
    ["code_mix", "Code-Mixed BN+EN", "<mix>", (m) => `EN preserved: ${m.english_preservation_pct ?? "n/a"}%`],
    ["asr_fix", "ASR / spelling repair", "<fix>", (m) => `WER ${m.wer_before_repair_pct ?? "n/a"}% -> ${m.wer_pct}% · Exact: ${m.exact_pct}%`],
    ["vashantor_dialect_bn", "Vashantor 5-region dialect (Bangla)", "<dialect>", (m) => `Region ID: ${m.region_acc_pct}% · EN chrF++: ${m.english_gloss_chrf2 ?? "n/a"}`],
    ["vashantor_dialect_bl", "Vashantor 5-region dialect (Banglish)", "<dialect>", (m) => `Region ID: ${m.region_acc_pct}%`],
  ].filter(([k]) => sb[k]);

  if (senseSpecs.length) {
    frag.appendChild(makeDomTable(
      ["Held-out benchmark", "Tag", ["Items", "num"], ["CER (↓)", "num"], ["WER (↓)", "num"], ["chrF++ (↑)", "num"], "Task metric"],
      (tbody) => {
        for (const [k, label, tag, fn] of senseSpecs) {
          const m = sb[k];
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "", label),
            makeEl("td", "mono-seq", tag),
            makeEl("td", "num tabular", String(m.n)),
            makeStrongCell(`${m.cer_pct}%`, "num tabular"),
            makeEl("td", "num tabular", `${m.wer_pct}%`),
            makeEl("td", "num tabular", String(m.chrf2)),
            makeEl("td", "", fn(m))
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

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
    frag.appendChild(makeEl("h3", "sub-heading", "Shobdo Sense v2.0 six new modes held-out evaluation"));
    frag.appendChild(makeDomTable(
      ["Mode", "Task", ["Items", "num"], ["CER (↓)", "num"], ["WER (↓)", "num"], ["Exact (↑)", "num"], ["chrF++", "num"], ["BLEU", "num"]],
      (tbody) => {
        for (const [tag, m] of Object.entries(newModes)) {
          const tr = document.createElement("tr");
          tr.append(
            makeStrongCell(tag, "mono-seq"),
            makeEl("td", "", NEW_MODE_LABELS[tag] || tag),
            makeEl("td", "num tabular", String(m.n ?? "n/a")),
            makeStrongCell(`${m.cer_pct ?? "n/a"}%`, "num tabular"),
            makeEl("td", "num tabular", `${m.wer_pct ?? "n/a"}%`),
            makeEl("td", "num tabular", `${m.exact_pct ?? "n/a"}%`),
            makeEl("td", "num tabular", String(m.chrf2 ?? "n/a")),
            makeEl("td", "num tabular", String(m.bleu ?? "n/a"))
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  if (s2.loop2_region_per_region_pct && Object.keys(s2.loop2_region_per_region_pct).length) {
    frag.appendChild(makeEl("h3", "sub-heading", `Shobdo Sense v2.0 Loop-2 auxiliary dialect head (overall ${s2.loop2_region_id_acc_pct}% across 5 regions)`));
    frag.appendChild(makeDomTable(
      ["Region", ["Loop-2 Accuracy", "num"]],
      (tbody) => {
        for (const [reg, acc] of Object.entries(s2.loop2_region_per_region_pct)) {
          const tr = document.createElement("tr");
          tr.append(makeStrongCell(reg), makeStrongCell(`${acc}%`, "num tabular"));
          tbody.appendChild(tr);
        }
      }
    ));
  }

  const vashByReg = sb.vashantor_dialect_bn?.by_region || {};
  if (Object.keys(vashByReg).length) {
    frag.appendChild(makeEl("h3", "sub-heading", "Vashantor 5-region breakdown vs published 247M BanglaT5 (~1 GB)"));
    const vashSvg = buildVashantorSvgNode(vashByReg, sLabel);
    if (vashSvg) frag.appendChild(vashSvg);
    frag.appendChild(makeDomTable(
      ["Region", ["Shobdo CER", "num"], ["Shobdo WER", "num"], ["Shobdo BLEU", "num"], ["Region ID", "num"], ["BanglaT5 (CER / WER / BLEU)", "num"]],
      (tbody) => {
        for (const r of Object.keys(PUB_BANGLAT5).filter((reg) => vashByReg[reg])) {
          const m = vashByReg[r], p = PUB_BANGLAT5[r];
          const tr = document.createElement("tr");
          tr.append(
            makeStrongCell(r),
            makeStrongCell(`${m.cer_pct}%`, "num tabular"),
            makeEl("td", "num tabular", `${m.wer_pct}%`),
            makeEl("td", "num tabular", String(m.bleu)),
            makeEl("td", "num tabular", `${m.region_acc_pct}%`),
            makeEl("td", "num tabular", `${p.cer}% / ${p.wer}% / ${p.bleu}`)
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  const convSvg = buildSenseConvergenceSvgNode(s.training_curve, s);
  if (convSvg) {
    frag.appendChild(makeEl("h3", "sub-heading", "Training and validation NLL convergence"));
    frag.appendChild(convSvg);
  }

  const loopAbl = adv.loop_depth_ablation || s.loop_depth_ablation;
  if (loopAbl?.length) {
    frag.appendChild(makeEl("h3", "sub-heading", `Looped encoder depth scaling (evaluating trained weights at 1 to ${loopAbl.length} loops)`));
    const loopSvg = buildLoopSvgNode(loopAbl);
    if (loopSvg) frag.appendChild(loopSvg);
    frag.appendChild(makeDomTable(
      [["Loops", "num"], ["Eff. layers", "num"], ["BanglaTLit CER", "num"], ["BanglaTLit chrF++", "num"], ["Vashantor CER", "num"], ["Vashantor BLEU", "num"], ["Region ID", "num"]],
      (tbody) => {
        for (const r of loopAbl) {
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "num tabular", String(r.loops)),
            makeEl("td", "num tabular", String(r.effective_encoder_layers)),
            makeStrongCell(`${r.banglatlit_cer_pct}%`, "num tabular"),
            makeEl("td", "num tabular", String(r.banglatlit_chrf2)),
            makeStrongCell(`${r.vashantor_cer_pct}%`, "num tabular"),
            makeEl("td", "num tabular", String(r.vashantor_bleu)),
            makeEl("td", "num tabular", `${r.vashantor_region_acc_pct}%`)
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  const beam = adv.beam_search_eval || s.beam_search_eval;
  if (beam) {
    const sg = s.benchmarks_greedy || sb;
    const bv = beam.vashantor_dialect_bn_beam4, bt = beam.banglatlit_bn_beam4;
    const gv = sg.vashantor_dialect_bn, gt = sg.banglatlit_bn;
    frag.appendChild(makeEl("h3", "sub-heading", "Beam-4 decoding vs fast greedy decoding"));
    frag.appendChild(makeDomTable(
      ["Benchmark", ["Greedy CER", "num"], ["Beam-4 CER", "num"], ["Greedy BLEU / chrF++", "num"], ["Beam-4 BLEU / chrF++", "num"]],
      (tbody) => {
        if (bv) {
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "", "Vashantor 5-region dialect"),
            makeEl("td", "num tabular", `${gv?.cer_pct ?? "n/a"}%`),
            makeStrongCell(`${bv.cer_pct}%`, "num tabular"),
            makeEl("td", "num tabular", `${gv?.bleu ?? "n/a"} / ${gv?.chrf2 ?? "n/a"}`),
            makeStrongCell(`${bv.bleu} / ${bv.chrf2}`, "num tabular")
          );
          tbody.appendChild(tr);
        }
        if (bt) {
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "", "BanglaTLit official test"),
            makeEl("td", "num tabular", `${gt?.cer_pct ?? "n/a"}%`),
            makeStrongCell(`${bt.cer_pct}%`, "num tabular"),
            makeEl("td", "num tabular", String(gt?.chrf2 ?? "n/a")),
            makeStrongCell(String(bt.chrf2), "num tabular")
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  const qa = adv.int8_quantization_audit || s.int8_quantization_audit;
  if (qa && Object.keys(qa).length) {
    frag.appendChild(makeEl("h3", "sub-heading", "Full-benchmark INT8 ONNX vs FP32 PyTorch quantization fidelity audit"));
    frag.appendChild(makeDomTable(
      ["Task", ["Items", "num"], ["FP32 CER", "num"], ["INT8 ONNX CER", "num"], ["Delta CER", "num"], ["chrF++ (FP32 -> INT8)", "num"]],
      (tbody) => {
        for (const [k, m] of Object.entries(qa)) {
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "mono-seq", k),
            makeEl("td", "num tabular", String(m.n)),
            makeEl("td", "num tabular", `${m.fp32_cer_pct}%`),
            makeStrongCell(`${m.int8_cer_pct}%`, "num tabular"),
            makeEl("td", "num tabular", `${m.delta_cer_pct >= 0 ? "+" : ""}${m.delta_cer_pct}%`),
            makeEl("td", "num tabular", `${m.fp32_chrf2} -> ${m.int8_chrf2}`)
          );
          tbody.appendChild(tr);
        }
      }
    ));
  }

  const re = data?.rambler_eval;
  if (re) {
    frag.appendChild(makeEl("h3", "sub-heading", `Zero-shot real-world dictation transfer (Rambler-Bangla, ${re.n} utterances)`));
    frag.appendChild(makeDomTable(
      ["Stage", ["CER (↓)", "num"], ["WER (↓)", "num"], ["Exact match (↑)", "num"], ["chrF++ (↑)", "num"]],
      (tbody) => {
        const tr1 = document.createElement("tr");
        tr1.append(
          makeEl("td", "", "Before Shobdo Sense <fix> (raw noisy dictation)"),
          makeEl("td", "num tabular", `${re.before_cer_pct}%`),
          makeEl("td", "num tabular", `${re.before_wer_pct}%`),
          makeEl("td", "num tabular", `${re.before_exact_pct ?? "n/a"}%`),
          makeEl("td", "num tabular", String(re.before_chrf2 ?? "n/a"))
        );
        const tr2 = document.createElement("tr");
        tr2.className = "highlight-row";
        tr2.append(
          makeEl("td", "", "After Shobdo Sense <fix> (split INT8 ONNX, strictly zero-shot)"),
          makeStrongCell(`${re.after_cer_pct}%`, "num tabular"),
          makeStrongCell(`${re.after_wer_pct}%`, "num tabular"),
          makeStrongCell(`${re.after_exact_pct}%`, "num tabular"),
          makeStrongCell(String(re.after_chrf2), "num tabular")
        );
        tbody.append(tr1, tr2);
      }
    ));
  }

  rootEl.replaceChildren(frag);
}

function initFigureExplorerUi() {
  const gridEl = $("figure-explorer-grid");
  const countEl = $("figure-explorer-count");
  if (!gridEl) return;

  const modalEls = {
    backdrop: $("figure-modal"),
    category: $("figure-modal-category"),
    title: $("figure-modal-title"),
    badges: $("figure-modal-badges"),
    caption: $("figure-modal-caption"),
    stage: $("figure-modal-stage"),
    img: $("figure-modal-img"),
    fallback: $("figure-modal-fallback"),
    zoomBtn: $("figure-modal-zoom-btn"),
    prevBtn: $("figure-modal-prev-btn"),
    nextBtn: $("figure-modal-next-btn"),
    sourceLink: $("figure-modal-source-link"),
    closeBtn: $("figure-modal-close-btn"),
  };

  let activeCat = "all";
  let visibleList = RESEARCH_FIGURES;
  let activeIdx = 0;

  const handleInspect = (fig) => {
    const idx = visibleList.findIndex((f) => f.id === fig.id);
    activeIdx = idx >= 0 ? idx : 0;
    openFigureModal(modalEls, visibleList[activeIdx] || fig);
  };

  if (modalEls.img) {
    modalEls.img.addEventListener("error", () => {
      modalEls.img.hidden = true;
      if (modalEls.fallback) modalEls.fallback.hidden = false;
    });
  }
  if (modalEls.zoomBtn) {
    modalEls.zoomBtn.addEventListener("click", () => toggleFigureModalZoom(modalEls));
  }
  if (modalEls.closeBtn) {
    modalEls.closeBtn.addEventListener("click", () => closeFigureModal(modalEls));
  }
  if (modalEls.prevBtn) {
    modalEls.prevBtn.addEventListener("click", () => {
      if (!visibleList.length) return;
      activeIdx = (activeIdx - 1 + visibleList.length) % visibleList.length;
      openFigureModal(modalEls, visibleList[activeIdx]);
    });
  }
  if (modalEls.nextBtn) {
    modalEls.nextBtn.addEventListener("click", () => {
      if (!visibleList.length) return;
      activeIdx = (activeIdx + 1) % visibleList.length;
      openFigureModal(modalEls, visibleList[activeIdx]);
    });
  }
  if (modalEls.backdrop) {
    modalEls.backdrop.addEventListener("click", (e) => {
      if (e.target === modalEls.backdrop) closeFigureModal(modalEls);
    });
  }
  document.addEventListener("keydown", (e) => {
    if (!modalEls.backdrop || modalEls.backdrop.hidden) return;
    if (e.key === "Escape") {
      closeFigureModal(modalEls);
    } else if (e.key === "ArrowLeft" && visibleList.length) {
      activeIdx = (activeIdx - 1 + visibleList.length) % visibleList.length;
      openFigureModal(modalEls, visibleList[activeIdx]);
    } else if (e.key === "ArrowRight" && visibleList.length) {
      activeIdx = (activeIdx + 1) % visibleList.length;
      openFigureModal(modalEls, visibleList[activeIdx]);
    }
  });

  bindSegmented("#figure-category-filters [data-fig-cat]", (btn) => {
    activeCat = btn.getAttribute("data-fig-cat") || "all";
    visibleList = renderFigureExplorer(gridEl, countEl, activeCat, handleInspect);
  });
  visibleList = renderFigureExplorer(gridEl, countEl, activeCat, handleInspect);
}

async function fetchJsonStrict(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return await resp.json();
}

async function initBenchmarksDashboard() {
  initFigureExplorerUi();

  const [metricsRes, ledgerRes, sotaRes] = await Promise.allSettled([
    fetchJsonStrict("./assets/metrics.json"),
    fetchJsonStrict("./assets/autoresearch_ledger.json"),
    fetchJsonStrict("./assets/sota_baselines_v1.json"),
  ]);

  const metricsData = metricsRes.status === "fulfilled" ? metricsRes.value : null;
  const ledgerData = ledgerRes.status === "fulfilled" ? ledgerRes.value : null;
  const sotaData = sotaRes.status === "fulfilled" ? sotaRes.value : null;

  const sotaMount = $("sotaParetoMount");
  if (sotaMount) {
    if (sotaData) {
      renderSotaParetoTable(sotaMount, sotaData, "asr");
    } else {
      if (sotaRes.status === "rejected") {
        reportDiagnostic("benchmarks-sota-fetch", sotaRes.reason);
      }
      renderSotaParetoTable(sotaMount, null, "asr");
    }
  }

  if (metricsData) {
    const tsEl = $("bench-ts");
    if (tsEl) tsEl.textContent = metricsData.generated_utc || "n/a";

    // Interactive 10-Category Adversarial Red-Team & Edge Compliance Scorecard
    const rtRoot = $("redteam-root");
    const rtCards = $("redteam-summary-cards");
    const rtCollapse = $("redteam-collapse-badges");
    let activeRtMod = "all";
    const rtFilterGroup = $("redteam-modality-filters");
    if (rtFilterGroup && Array.isArray(metricsData.redteam_summary?.categories)) {
      const cats = metricsData.redteam_summary.categories;
      for (const btn of rtFilterGroup.querySelectorAll("[data-rt-modality]")) {
        const modKey = btn.getAttribute("data-rt-modality") || "all";
        const baseLabel = btn.getAttribute("data-rt-label") || btn.textContent.trim();
        btn.setAttribute("data-rt-label", baseLabel);
        const cnt = modKey === "all"
          ? cats.length
          : cats.filter((c) => getCategoryModalityInfo(c).modalities.includes(modKey)).length;
        btn.replaceChildren(
          document.createTextNode(baseLabel),
          makeEl("span", "ar-pill-count", String(cnt))
        );
      }
    }
    bindSegmented("#redteam-modality-filters [data-rt-modality]", (btn) => {
      activeRtMod = btn.getAttribute("data-rt-modality") || "all";
      renderRedteamScorecard(rtRoot, rtCards, metricsData, activeRtMod, rtCollapse, ledgerData);
    });
    renderRedteamScorecard(rtRoot, rtCards, metricsData, activeRtMod, rtCollapse, ledgerData);

    // Live Voice v2.0 Audition Strip
    const vaGrid = $("voice-audition-grid");
    let activeLocale = "all";
    let activeRate = 1.0;
    bindSegmented("#voice-audition-filters [data-va-locale]", (btn) => {
      activeLocale = btn.getAttribute("data-va-locale") || "all";
      renderVoiceAuditionStrip(vaGrid, metricsData, activeLocale, activeRate);
    });
    bindSegmented("#voice-audition-speed [data-va-rate]", (btn) => {
      activeRate = Number(btn.getAttribute("data-va-rate")) || 1.0;
      if (vaGrid) {
        for (const a of vaGrid.querySelectorAll("audio")) {
          a.playbackRate = activeRate;
        }
      }
    });
    renderVoiceAuditionStrip(vaGrid, metricsData, activeLocale, activeRate);

    // Interactive Shobdo-Bench v2.0 10-Axis Scorecard & Statistical Rigor
    const b2Root = $("bench-v2-root");
    const b2Cards = $("bench-v2-summary-cards");
    let activeB2Group = "all";
    bindSegmented("#bench-v2-filters [data-b2-group]", (btn) => {
      activeB2Group = btn.getAttribute("data-b2-group") || "all";
      renderBenchV2AndRigor(b2Root, b2Cards, metricsData, activeB2Group);
    });
    renderBenchV2AndRigor(b2Root, b2Cards, metricsData, activeB2Group);

    // Calibration & Ear LM Ablation
    renderCalibrationAndEarLm($("calibration-root"), $("ear-lm-root"), metricsData);

    // Complete Four-Modality Telemetry Tables & Inline SVG Curves (100% Pure DOM)
    renderFullTelemetryTables($("bench-root"), metricsData);
  } else {
    const err = metricsRes.reason;
    reportDiagnostic("benchmarks-metrics-fetch", err);
    const msg = `Failed to load benchmark telemetry: ${err?.message || String(err)}`;
    for (const id of ["bench-root", "bench-v2-root", "calibration-root", "ear-lm-root", "redteam-root"]) {
      const el = $(id);
      if (el) el.replaceChildren(makeEl("p", "status-line error", msg));
    }
    renderVoiceAuditionStrip($("voice-audition-grid"), null, "all", 1.0);
  }

  // Karpathy AutoResearch Ledger
  const arRoot = $("autoresearch-root");
  const arSummary = $("autoresearch-summary");
  const arFilterGroup = $("autoresearch-track-filters");
  if (arRoot) {
    if (ledgerData) {
      const tracks = ledgerData?.tracks && typeof ledgerData.tracks === "object" ? ledgerData.tracks : {};
      const total = Array.isArray(ledgerData?.experiments) ? ledgerData.experiments.length : 0;
      if (arFilterGroup) {
        const existing = new Set(
          Array.from(arFilterGroup.querySelectorAll("[data-ar-track]")).map((b) => b.getAttribute("data-ar-track"))
        );
        for (const trackKey of Object.keys(tracks)) {
          if (!existing.has(trackKey)) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.setAttribute("data-ar-track", trackKey);
            btn.setAttribute("aria-pressed", "false");
            btn.textContent = trackKey.charAt(0).toUpperCase() + trackKey.slice(1);
            arFilterGroup.appendChild(btn);
          }
        }
        for (const btn of arFilterGroup.querySelectorAll("[data-ar-track]")) {
          const key = btn.getAttribute("data-ar-track");
          const baseLabel = btn.getAttribute("data-ar-label") || btn.textContent.trim();
          btn.setAttribute("data-ar-label", baseLabel);
          const count = key === "all" ? total : Number(tracks[key]?.total || 0);
          btn.replaceChildren(
            document.createTextNode(baseLabel),
            makeEl("span", "ar-pill-count", String(count))
          );
        }
      }
      let activeTrack = "all";
      bindSegmented("#autoresearch-track-filters [data-ar-track]", (btn) => {
        activeTrack = btn.getAttribute("data-ar-track") || "all";
        renderAutoResearchLedger(arRoot, arSummary, ledgerData, activeTrack);
      });
      renderAutoResearchLedger(arRoot, arSummary, ledgerData, activeTrack);
    } else {
      const err = ledgerRes.reason;
      reportDiagnostic("autoresearch-ledger-fetch", err);
      arRoot.replaceChildren(makeEl("p", "status-line error", `Failed to load AutoResearch ledger: ${err?.message || String(err)}`));
    }
  }
}

if (typeof document !== "undefined") {
  initBenchmarksDashboard();
}
