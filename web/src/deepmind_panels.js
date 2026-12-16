/**
 * Shobdo DeepMind Research Explorer Panels: pure-DOM, strict-CSP, zero-dependency telemetry renderers.
 * Security: zero external imports, zero HTML strings/eval/inline handlers/em-dashes. License: Apache-2.0
 */
export const LOOP_LAYER_ORDER = ["loop_0_embed", "loop_1", "loop_2", "loop_3", "loop_4", "final_enc_out"];
export const SENSE_MODE_ORDER = ["<punct>", "<norm>", "<g2p>", "<roman>", "<fix>", "<bn>", "<mix>", "<dialect>", "<register>", "<en>"];
export const SOTA_MODALITIES = ["asr", "snr", "ocr", "tts"];

const LOOP_META = {
  loop_0_embed: { label: "Loop 0 (Embed)", shortLabel: "Embed", phase: "Baseline Input" }, loop_1: { label: "Loop 1", shortLabel: "Loop 1", phase: "Phase 1: Crystallize" },
  loop_2: { label: "Loop 2", shortLabel: "Loop 2", phase: "Phase 1: Peak Crystallization" }, loop_3: { label: "Loop 3", shortLabel: "Loop 3", phase: "Phase 2: Canonicalize" },
  loop_4: { label: "Loop 4", shortLabel: "Loop 4", phase: "Phase 2: Canonicalize" }, final_enc_out: { label: "Final Enc Out", shortLabel: "Final Out", phase: "Phase 2: Canonical Output" },
};
const SENSE_DESC = { "<punct>": "Bengali punctuation restoration", "<norm>": "Numeral and currency normalization", "<g2p>": "Grapheme-to-phoneme conversion", "<roman>": "Bengali to Latin romanization", "<fix>": "Orthographic spelling repair", "<bn>": "Banglish to Bengali script", "<mix>": "Bengali-English code-mixing", "<dialect>": "5-region dialect canonicalization", "<register>": "Sadhu to Chalit register shift", "<en>": "Bengali to English translation" };
const ASR_SPLITS = ["subakko_bd_test", "indictts_in_test", "fleurs_bn_test"], ASR_LABELS = { subakko_bd_test: "SUBAK.KO (bn-BD)", indictts_in_test: "IndicTTS (bn-IN)", fleurs_bn_test: "FLEURS-bn" };
const OCR_SPLITS = ["printed_multifont", "wild_camera_printed", "bn_htrd_handwritten"], OCR_LABELS = { printed_multifont: "Printed Multi-Font", wild_camera_printed: "Wild Camera Printed", bn_htrd_handwritten: "BN-HTRd Handwritten" };
const SNR_LEVELS = [{ key: "clean", label: "Clean" }, { key: "20db", label: "20 dB" }, { key: "10db", label: "10 dB" }, { key: "5db", label: "5 dB" }, { key: "0db", label: "0 dB" }];
const MODEL_NAMES = {
  shobdo_ear_v14_beam8: "Shobdo Ear v1.4 (Beam-8)", shobdo_ear_v14_greedy: "Shobdo Ear v1.4 (Greedy)", whisper_tiny: "Whisper-tiny", whisper_base: "Whisper-base", whisper_small: "Whisper-small",
  bangla_asr: "BanglaASR", whisper_large_v3_turbo: "Whisper-large-v3-turbo", shobdo_read_v21_int8: "Shobdo Read v2.1 (INT8)", tesseract_5_ben: "Tesseract 5 (ben)",
  easyocr_bn: "EasyOCR (bn)", shobdo_voice_v2_pro_int8: "Shobdo Voice v2 Pro (INT8)", shobdo_voice_v2_lite_int8: "Shobdo Voice v2 Lite (INT8)", mms_tts_ben: "Meta MMS-TTS-ben",
};
const ASR_ORDER = ["shobdo_ear_v14_beam8", "shobdo_ear_v14_greedy", "whisper_tiny", "whisper_base", "whisper_small", "bangla_asr", "whisper_large_v3_turbo"];
const OCR_ORDER = ["shobdo_read_v21_int8", "tesseract_5_ben", "easyocr_bn"], TTS_ORDER = ["shobdo_voice_v2_pro_int8", "shobdo_voice_v2_lite_int8", "mms_tts_ben"];
const MOD_LABELS = { asr: "ASR (Ear v1.4)", snr: "SNR Noise Sweep", ocr: "OCR (Read v2.1)", tts: "TTS (Voice v2)" };

function makeEl(tag, className = "", text = null, attrs = null) {
  const n = document.createElement(tag);
  if (className) n.className = className;
  if (text !== null && text !== undefined) n.textContent = String(text);
  if (attrs) for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) n.setAttribute(k, String(v));
  return n;
}
function mount(el, nodes) { if (!el) return; if (typeof el.replaceChildren === "function") el.replaceChildren(...nodes); else { el.textContent = ""; for (const n of nodes) if (n) el.appendChild(n); } }
const bindClick = (el, fn) => { if (el && typeof el.addEventListener === "function") el.addEventListener("click", fn); };
const toNum = (v) => (v === null || v === undefined || v === "" || typeof v === "boolean") ? null : (Number.isFinite(Number(v)) ? Number(v) : null);
const fmtF = (v, d = 2, s = "") => { const n = toNum(v); return n === null ? "n/a" : `${n.toFixed(d)}${s}`; };
const fmtS = (v, d = 2, s = "") => { const n = toNum(v); return n === null ? "n/a" : `${n > 0 ? "+" : ""}${n.toFixed(d)}${s}`; };
const fmtP = (p) => { const n = toNum(p); return n === null ? "n/a" : n < 0.001 ? "p < 0.001" : `p = ${n.toFixed(3)}`; };
const fmtModel = (k, r) => MODEL_NAMES[k] || (typeof r?.display_name === "string" && r.display_name.trim()) || String(k || "unknown");
const isSkipped = (r) => !r || typeof r !== "object" || ["skipped", "error"].includes(String(r.status || "").toLowerCase());
function orderedKeys(obj, pref) {
  if (!obj || typeof obj !== "object") return [];
  const seen = new Set(), out = [];
  for (const k of pref) if (Object.prototype.hasOwnProperty.call(obj, k)) { out.push(k); seen.add(k); }
  for (const k of Object.keys(obj)) if (!seen.has(k)) out.push(k);
  return out;
}
function makeStatCard(val, tone, label, badges = []) {
  const c = makeEl("div", "ar-stat-card"); c.appendChild(makeEl("div", tone ? `ar-stat-value ${tone}` : "ar-stat-value", val));
  if (badges.length) { const r = makeEl("div", "control-group"); r.style.marginTop = "0.35rem"; for (const [t, txt] of badges) r.appendChild(makeEl("span", `ar-badge ar-badge-${t}`, txt)); c.appendChild(r); }
  c.appendChild(makeEl("div", "ar-stat-label", label)); return c;
}
function makeBarCell(pct, cls = "", color = null, suffix = null) {
  const w = makeEl("div", "bar-cell"), tr = makeEl("div", "bar-track"), f = makeEl("div", cls ? `bar-fill ${cls}` : "bar-fill");
  f.style.width = `${Math.max(0, Math.min(100, toNum(pct) ?? 0)).toFixed(1)}%`; if (color) f.style.backgroundColor = color;
  tr.appendChild(f); w.appendChild(tr); if (suffix !== null && suffix !== undefined) w.appendChild(makeEl("span", "tabular", suffix)); return w;
}
function buildTable(cols, rows, attrs = {}) {
  const wrap = makeEl("div", "table-wrap"), tbl = makeEl("table", "data-table", null, attrs), th = makeEl("thead"), htr = makeEl("tr"), tb = makeEl("tbody");
  for (const c of cols) htr.appendChild(typeof c === "string" ? makeEl("th", "", c) : makeEl("th", c[1] || "", c[0]));
  th.appendChild(htr); for (const r of rows) tb.appendChild(r); tbl.append(th, tb); wrap.appendChild(tbl); return wrap;
}
function makeEmptyPanel(el, msg, kind) { const b = makeEl("div", "viz-surface", null, { "data-deepmind-panel": kind, "data-empty": "true" }); b.appendChild(makeEl("p", "status-line", msg)); mount(el, [b]); return null; }
function makeDryBanner(lbl, det) { const b = makeEl("div", "ar-stat-card", null, { "data-dry-run": "true" }), r = makeEl("div", "controls-row"); b.style.marginBottom = "1rem"; r.style.marginBottom = "0.25rem"; r.append(makeEl("span", "ar-badge ar-badge-discard", lbl), makeEl("span", "status-line", det)); b.appendChild(r); return b; }
function makeSegRow(lbl, aria, specs, onPick) {
  const r = makeEl("div", "controls-row"), seg = makeEl("div", "segmented", null, { role: "group", "aria-label": aria }); r.appendChild(makeEl("span", "status-line", lbl));
  for (const s of specs) { const b = makeEl("button", "", s.label, { type: "button", [s.attr]: s.key, "aria-pressed": s.pressed ? "true" : "false" }); bindClick(b, () => onPick(s.key)); seg.appendChild(b); }
  r.appendChild(seg); return r;
}
const makePairCell = (main, sub, skipped = false) => { const td = makeEl("td", "num tabular"); if (skipped) td.textContent = "n/a"; else { td.appendChild(makeEl("strong", "", main)); if (sub) td.appendChild(makeEl("span", "ar-secondary", sub)); } return td; };

export function renderCausalLoopExplorer(containerEl, causalPayload, selectedLoopKey = "loop_2") {
  if (!containerEl) return null;
  const patching = (!causalPayload || typeof causalPayload !== "object") ? null : causalPayload.experiments?.patching || ((causalPayload.representation_probing || causalPayload.causal_patching) ? causalPayload : null);
  const rep = patching?.representation_probing && typeof patching.representation_probing === "object" ? patching.representation_probing : null;
  const perLayer = rep?.per_layer && typeof rep.per_layer === "object" ? rep.per_layer : null;
  const avail = perLayer ? LOOP_LAYER_ORDER.filter((k) => perLayer[k] && typeof perLayer[k] === "object") : [];
  if (!avail.length) return makeEmptyPanel(containerEl, "Causal loop interpretability telemetry unavailable.", "causal-loop-explorer");
  const cPer = patching?.causal_patching?.per_loop && typeof patching.causal_patching.per_loop === "object" ? patching.causal_patching.per_loop : {};
  const req = String(selectedLoopKey || "loop_2").trim(), activeKey = avail.includes(req) ? req : (avail.includes("loop_2") ? "loop_2" : avail[0]);
  let peakKey = "loop_2", maxF = 0.0001, peakAcc = null, peakAccK = "loop_2", peakCK = null, peakFlip = null, peakVF = null, peakMed = null;
  const decl = toNum(rep.peak_fisher_loop);
  if (decl !== null && perLayer[`loop_${decl}`]) peakKey = `loop_${decl}`;
  else { let bf = -Infinity; for (const k of avail) { const f = toNum(perLayer[k]?.fisher_discriminant_ratio); if (f !== null && f > bf) { bf = f; peakKey = k; } } }
  for (const k of avail) { const f = toNum(perLayer[k]?.fisher_discriminant_ratio), a = toNum(perLayer[k]?.linear_probe_accuracy_pct); if (f !== null && f > maxF) maxF = f; if (a !== null && (peakAcc === null || a > peakAcc)) { peakAcc = a; peakAccK = k; } }
  for (const k of LOOP_LAYER_ORDER) { const cp = cPer[k], fl = toNum(cp?.causal_region_flip_rate_pct); if (cp && fl !== null && (peakFlip === null || fl > peakFlip)) { peakFlip = fl; peakVF = toNum(cp.causal_region_flip_rate_valid_pairs_pct); peakMed = toNum(cp.causal_logit_mediation_mean); peakCK = k; } }
  const pLbl = peakKey.startsWith("loop_") ? `Loop-${peakKey.slice(5)}` : (LOOP_META[peakKey]?.shortLabel || peakKey);
  const eF = toNum(perLayer.loop_0_embed?.fisher_discriminant_ratio), pF = toNum(perLayer[peakKey]?.fisher_discriminant_ratio), fnF = toNum(perLayer.final_enc_out?.fisher_discriminant_ratio);
  const crystX = (eF !== null && eF > 0 && pF !== null) ? pF / eF : null, erasPct = (pF !== null && pF > 0 && fnF !== null) ? (1 - fnF / pF) * 100 : null;
  const root = makeEl("div", "viz-surface", null, { "data-deepmind-panel": "causal-loop-explorer", "data-selected-loop": activeKey });
  if (causalPayload?.dry_run === true) root.appendChild(makeDryBanner("DRY-RUN PREVIEW", "Synthetic schema preview for causal loop interpretability (not live telemetry)."));
  const headRow = makeEl("div", "sub-heading-row"), bg = makeEl("div", "control-group"); headRow.style.marginTop = "0";
  bg.appendChild(makeEl("span", "ar-badge ar-badge-keep", (crystX !== null && erasPct !== null) ? `Peak ${pLbl}: ${crystX.toFixed(1)}x Fisher crystallization -> ${erasPct.toFixed(1)}% canonical erasure` : `Peak ${pLbl}: Fisher ${fmtF(pF, 4)}`, { "data-peak-badge": "true" }));
  if (causalPayload?.experiment_id) bg.appendChild(makeEl("span", "ar-track-tag", causalPayload.experiment_id));
  headRow.append(makeEl("h3", "sub-heading", "Two-Phase Crystallize-Then-Canonicalize Causal Loop X-Ray"), bg); root.appendChild(headRow);
  const sub = [patching.dataset_source ? `Dataset: ${patching.dataset_source}` : null, toNum(patching.n_utterances_probed) !== null ? `${toNum(patching.n_utterances_probed)} dialect utterances probed` : null, toNum(patching.n_matched_pairs) !== null ? `${toNum(patching.n_matched_pairs)} matched counterfactual pairs` : null, Array.isArray(patching.regions) && patching.regions.length ? `Regions: ${patching.regions.join(", ")}` : null].filter(Boolean);
  if (sub.length) { const sl = makeEl("p", "status-line", sub.join(" | ")); sl.style.margin = "0 0 0.85rem"; root.appendChild(sl); }
  const pf = toNum(perLayer[peakAccK]?.linear_probe_folds), grid = makeEl("div", "ar-summary-grid");
  grid.append(
    makeStatCard(crystX !== null ? `${crystX.toFixed(1)}x` : fmtF(pF, 4), "keep", `Fisher crystallization (${fmtF(eF, 4)} embed -> ${fmtF(pF, 4)} at ${pLbl})`, [["keep", `Peak ${pLbl}`]]),
    makeStatCard(erasPct !== null ? `${erasPct.toFixed(1)}%` : "n/a", "discard", `Canonical dialect erasure (${pLbl} -> Final Enc Out ${fmtF(fnF, 4)})`, [["discard", "Phase 2 Erasure"]]),
    makeStatCard(fmtF(peakAcc, 2, "%"), "keep", `5-Region Linear Probe peak at ${LOOP_META[peakAccK]?.shortLabel || peakAccK}${pf !== null ? ` (${pf}-fold grouped)` : ""}`),
    makeStatCard(peakFlip !== null ? `${peakFlip.toFixed(1)}% flip` : "n/a", "", `Peak causal dialect flip at ${LOOP_META[peakCK]?.shortLabel || "Loop 4"} (${fmtF(peakVF, 0, "%")} valid pairs, mediation ${fmtF(peakMed, 4)})`),
  );
  root.append(grid, makeSegRow("Inspect encoder depth:", "Select causal encoder loop layer", avail.map((k) => ({ key: k, attr: "data-loop-key", pressed: k === activeKey, label: k === peakKey ? `${(LOOP_META[k] || { shortLabel: k }).shortLabel} *` : (LOOP_META[k] || { shortLabel: k }).shortLabel })), (k) => renderCausalLoopExplorer(containerEl, causalPayload, k)));
  const rows = avail.map((k) => {
    const ld = perLayer[k] || {}, pd = cPer[k] || null, meta = LOOP_META[k] || { label: k, phase: "Encoder Layer" }, isS = k === activeKey, isP = k === peakKey;
    const f = toNum(ld.fisher_discriminant_ratio), sil = toNum(ld.silhouette_cosine), pr = toNum(ld.linear_probe_accuracy_pct), fl = toNum(pd?.causal_region_flip_rate_pct), vf = toNum(pd?.causal_region_flip_rate_valid_pairs_pct), med = toNum(pd?.causal_logit_mediation_mean), sh = toNum(pd?.mean_logit_diff_shift);
    const tr = makeEl("tr", isS ? "highlight-row" : "", null, { "data-loop-row": k, "data-selected": isS ? "true" : "false" }), tdL = makeEl("td"), tdF = makeEl("td"), tdP = makeEl("td");
    tdL.appendChild(makeEl("strong", "", meta.label)); if (isP) tdL.appendChild(makeEl("span", "ar-frontier-tag", `PEAK ${pLbl.toUpperCase()}`)); tdL.appendChild(makeEl("span", "ar-secondary mono-seq", `${k} | ${meta.phase}`));
    tdF.appendChild(makeBarCell(f !== null ? Math.max(2, (f / maxF) * 100) : 0, "", isP ? "#0e6b50" : (k === "loop_0_embed" || k === "final_enc_out") ? "#64748b" : "#2563eb", fmtF(f, 4)));
    tdP.appendChild(makeBarCell(pr ?? 0, "", isP ? "#0e6b50" : "#0891b2", fmtF(pr, 2, "%")));
    tr.append(tdL, tdF, makeEl("td", "num tabular", fmtS(sil, 4)), tdP, makePairCell(fl !== null ? `${fl.toFixed(1)}%` : "n/a", vf !== null ? `${vf.toFixed(0)}% valid pairs` : null, fl === null), makePairCell(med !== null ? med.toFixed(4) : "n/a", sh !== null ? `shift ${fmtS(sh, 3)}` : null, med === null));
    return tr;
  });
  root.appendChild(buildTable(["Encoder Layer", "Fisher Discriminant Ratio", ["Cosine Silhouette", "num"], "5-Region Linear Probe", ["Causal Dialect Flip", "num"], ["Logit Mediation", "num"]], rows, { "data-causal-table": "true", "data-selected-loop": activeKey }));
  const actL = perLayer[activeKey] || {}, actP = cPer[activeKey] || null, actM = LOOP_META[activeKey] || { label: activeKey, phase: "Encoder Layer", shortLabel: activeKey };
  const insp = makeEl("div", "ar-stat-card", null, { "data-inspector-loop": activeKey }), iHead = makeEl("div", "controls-row");
  insp.style.marginTop = "1rem"; iHead.style.marginBottom = "0.45rem";
  iHead.append(makeEl("strong", "", `Selected Layer Spotlight: ${actM.label}`), makeEl("span", "ar-badge ar-badge-baseline", actM.phase));
  if (activeKey === peakKey && crystX !== null && erasPct !== null) iHead.appendChild(makeEl("span", "ar-badge ar-badge-keep", `${crystX.toFixed(1)}x crystallization -> ${erasPct.toFixed(1)}% erasure`));
  insp.append(iHead, makeEl("p", "status-line", [`Fisher ${fmtF(actL.fisher_discriminant_ratio, 4)}`, `Silhouette ${fmtS(actL.silhouette_cosine, 4)}`, `5-Region Probe ${fmtF(actL.linear_probe_accuracy_pct, 2, "%")}`, actP ? `Causal Flip ${fmtF(actP.causal_region_flip_rate_pct, 1, "%")}` : "Causal Flip n/a (probe layer)", actP ? `Logit Mediation ${fmtF(actP.causal_logit_mediation_mean, 4)}` : "Logit Mediation n/a"].join(" | ")));
  const adj = Array.isArray(rep.adjacent_loop_cka) ? rep.adjacent_loop_cka : [];
  if (adj.length) insp.appendChild(makeEl("span", "ar-secondary mono-seq", `Adjacent Loop Linear CKA: ${adj.map((e) => `L${e.from_loop}->L${e.to_loop}: ${fmtF(e.linear_cka, 4)}`).join(" | ")}`));
  const cf = (Array.isArray(patching.qualitative_counterfactuals) ? patching.qualitative_counterfactuals : []).find((it) => typeof it?.patched_outputs?.[activeKey] === "string");
  if (cf) { const cb = makeEl("div", "ar-secondary"); cb.style.marginTop = "0.55rem"; cb.append(makeEl("strong", "", `Counterfactual patch (${cf.region_a || ""} -> ${cf.region_b || ""} at ${actM.shortLabel}): `), makeEl("span", "", cf.patched_outputs[activeKey])); insp.appendChild(cb); }
  root.appendChild(insp); mount(containerEl, [root]);
  return { selectedLoopKey: activeKey, layersRendered: avail, peakLayerKey: peakKey, crystallizationRatioX: crystX, canonicalErasurePct: erasPct };
}
export function renderActDepthFrontier(containerEl, causalPayload, modeFilter = "all") {
  if (!containerEl) return null;
  const act = (!causalPayload || typeof causalPayload !== "object") ? null : causalPayload.experiments?.act || ((causalPayload.per_mode || causalPayload.pareto_summary) ? causalPayload : null);
  const perMode = act?.per_mode && typeof act.per_mode === "object" ? act.per_mode : null, pareto = act?.pareto_summary && typeof act.pareto_summary === "object" ? act.pareto_summary : {}, optMap = pareto.per_mode_optimal && typeof pareto.per_mode_optimal === "object" ? pareto.per_mode_optimal : {};
  const allModes = orderedKeys(perMode || optMap, SENSE_MODE_ORDER);
  if (!allModes.length) return makeEmptyPanel(containerEl, "ACT early-exit depth budget telemetry unavailable.", "act-depth-frontier");
  const rawF = String(modeFilter || "all").trim().toLowerCase(), activeF = (rawF === "early" || rawF === "early_converging") ? "early" : (rawF === "deep" || rawF === "deep_reasoning") ? "deep" : "all";
  const earlySet = new Set(Array.isArray(pareto.early_converging_modes) ? pareto.early_converging_modes : []), deepSet = new Set(Array.isArray(pareto.deep_reasoning_modes) ? pareto.deep_reasoning_modes : []);
  const classify = (m) => { const o = optMap[m]; if (o?.regime === "early_converging" || earlySet.has(m)) return "early"; if (o?.regime === "deep_reasoning" || deepSet.has(m)) return "deep"; const l = toNum(o?.optimal_exit_loop); return l !== null && l <= 2 ? "early" : "deep"; };
  const earlyM = allModes.filter((m) => classify(m) === "early"), deepM = allModes.filter((m) => classify(m) === "deep"), vis = activeF === "early" ? earlyM : activeF === "deep" ? deepM : allModes;
  const root = makeEl("div", "viz-surface", null, { "data-deepmind-panel": "act-depth-frontier", "data-act-filter": activeF });
  if (causalPayload?.dry_run === true) root.appendChild(makeDryBanner("DRY-RUN PREVIEW", "Synthetic schema preview for ACT loop-depth frontier (not live telemetry)."));
  const head = makeEl("div", "sub-heading-row"), bg = makeEl("div", "control-group"), tol = toNum(pareto.cer_tolerance_pp), thr = toNum(act.threads); head.style.marginTop = "0";
  if (tol !== null) bg.appendChild(makeEl("span", "ar-badge ar-badge-baseline", `CER tol <= +${tol.toFixed(1)} pp vs Loop-4`)); if (thr !== null) bg.appendChild(makeEl("span", "ar-track-tag", `${thr}T CPU ONNX`));
  head.append(makeEl("h3", "sub-heading", "Universal Transformer ACT Loop-1..4 Early-Exit Depth Budget"), bg); root.appendChild(head);
  if (act.dataset_source) { const sl = makeEl("p", "status-line", `Probes: ${act.dataset_source}`); sl.style.margin = "0 0 0.85rem"; root.appendChild(sl); }
  const mLoop = toNum(pareto.mean_optimal_exit_loop), mSaved = toNum(pareto.mean_encoder_flops_saved_pct), grid = makeEl("div", "ar-summary-grid");
  grid.append(makeStatCard(mLoop !== null ? `${mLoop.toFixed(1)} / 4` : "n/a", "keep", `Mean optimal exit loop across ${allModes.length} Sense modes`), makeStatCard(fmtF(mSaved, 1, "%"), "keep", `Mean encoder FLOPs saved (relative FLOPs ${fmtF(pareto.mean_relative_encoder_flops, 2)}x)`), makeStatCard(fmtF(pareto.mean_encoder_speedup_vs_loop4, 2, "x"), "", "Mean 1T encoder speedup vs fixed Loop-4 execution"), makeStatCard(`${earlyM.length} Early / ${deepM.length} Deep`, "", `Early-converging: ${earlyM.length ? earlyM.join(", ") : "none"}`));
  root.append(grid, makeSegRow("Regime filter:", "Filter ACT modes by convergence regime", [["all", `All (${allModes.length})`], ["early", `Early-Converging (${earlyM.length})`], ["deep", `Deep Reasoning (${deepM.length})`]].map(([k, l]) => ({ key: k, attr: "data-act-filter-btn", pressed: activeF === k, label: l })), (k) => renderActDepthFrontier(containerEl, causalPayload, k)));
  const rows = vis.map((m) => {
    const ml = perMode?.[m] && typeof perMode[m] === "object" ? perMode[m] : {}, opt = optMap[m] || {}, reg = classify(m), oLoop = toNum(opt.optimal_exit_loop), oRec = ml[oLoop !== null ? `loop_${oLoop}` : "loop_4"] || {};
    const agree = toNum(opt.agreement_with_loop4_pct) ?? toNum(oRec.agreement_with_loop4_pct), dC = toNum(opt.delta_cer_vs_loop4_pp), fSaved = toNum(opt.encoder_flops_saved_pct) ?? (oLoop !== null ? Math.max(0, (1 - oLoop / 4) * 100) : null), spd = toNum(opt.encoder_speedup_vs_loop4) ?? toNum(oRec.encoder_speedup_vs_loop4);
    const tr = makeEl("tr", reg === "early" ? "highlight-row" : "", null, { "data-sense-mode": m, "data-regime": reg }), tdM = makeEl("td"), tdO = makeEl("td"), tdF = makeEl("td"), nP = toNum(ml.loop_4?.n_probes ?? ml.loop_1?.n_probes), sub = [SENSE_DESC[m], nP !== null ? `n=${nP}` : null].filter(Boolean).join(" | ");
    tdM.append(makeEl("strong", "mono-seq", m), makeEl("span", reg === "early" ? "ar-frontier-tag" : "ar-track-tag", reg === "early" ? "EARLY" : "DEEP")); if (sub) tdM.appendChild(makeEl("span", "ar-secondary", sub));
    tdO.appendChild(makeEl("span", `ar-badge ar-badge-${oLoop !== null && oLoop <= 2 ? "keep" : oLoop === 3 ? "baseline" : "discard"}`, oLoop !== null ? `Loop ${oLoop}` : "n/a")); if (spd !== null) tdO.appendChild(makeEl("span", "ar-secondary tabular", `${spd.toFixed(2)}x enc`));
    tdF.appendChild(makeBarCell(fSaved ?? 0, "", (fSaved !== null && fSaved >= 50) ? "#0e6b50" : (fSaved !== null && fSaved > 0) ? "#2563eb" : "#94a3b8", fmtF(fSaved, 1, "%")));
    tr.append(tdM, tdO, ...[1, 2, 3, 4].map((i) => { const cer = toNum((ml[`loop_${i}`] || {}).cer_pct), td = makeEl("td", "num tabular"); if (oLoop === i && cer !== null) td.appendChild(makeEl("strong", "", `${cer.toFixed(2)}%`)); else td.textContent = fmtF(cer, 2, "%"); return td; }), makePairCell(fmtF(agree, 1, "%"), dC !== null ? `${fmtS(dC, 2, " pp")} CER` : null), tdF);
    return tr;
  });
  root.appendChild(rows.length ? buildTable(["Sense Mode", "Optimal Exit", ["Loop-1 CER", "num"], ["Loop-2 CER", "num"], ["Loop-3 CER", "num"], ["Loop-4 CER", "num"], ["Loop-4 Agree", "num"], "Encoder FLOPs Saved"], rows, { "data-act-table": "true", "data-act-filter": activeF }) : makeEl("p", "status-line", `No Sense modes matched filter "${activeF}".`));
  mount(containerEl, [root]);
  return { modeFilter: activeF, visibleModes: vis, totalModes: allModes.length, earlyModes: earlyM, deepModes: deepM, meanOptimalExitLoop: mLoop, meanFlopsSavedPct: mSaved };
}
function makeParetoCell(mKey, rec, anchorKey, frontier) {
  const td = makeEl("td");
  if (isSkipped(rec)) td.append(makeEl("span", "ar-badge ar-badge-baseline", String(rec?.status || "").toLowerCase() === "error" ? "Error" : "Skipped"), makeEl("span", "ar-secondary", String(rec?.skip_reason || rec?.error || "Unavailable in runtime environment")));
  else td.appendChild(makeEl("span", (rec.pareto_dominated_by_shobdo === true || mKey === anchorKey || frontier.has(mKey)) ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-baseline", rec.pareto_dominated_by_shobdo === true ? "Dominated by Shobdo" : mKey === anchorKey ? "Shobdo Anchor" : frontier.has(mKey) ? "Pareto Frontier" : "Non-Dominated"));
  return td;
}
function makePValCell(mKey, rec, anchorKey, pKey, metricKey) {
  const td = makeEl("td", "num tabular");
  if (isSkipped(rec)) { td.textContent = "n/a"; return td; }
  if (mKey === anchorKey) { td.appendChild(makeEl("span", "ar-secondary", "Anchor")); return td; }
  const b = rec?.[pKey]?.[metricKey] || rec?.[pKey]?.cer; if (!b || typeof b !== "object") { td.textContent = "n/a"; return td; }
  const diff = toNum(b.diff_mean); td.appendChild(makeEl("strong", "", fmtP(b.p_value))); if (diff !== null) td.appendChild(makeEl("span", "ar-secondary", `delta ${fmtS(diff, 2, " pp")}`)); return td;
}
function makeSizeCell(rec, isShobdo, skipped, digits) {
  const td = makeEl("td", "num tabular"); if (skipped) { td.textContent = "n/a"; return td; }
  const sz = toNum(rec.disk_mb), r = toNum(rec.size_ratio_vs_shobdo);
  td.appendChild(makeEl("strong", "", sz !== null ? `${sz.toFixed(2)} MB` : "n/a")); if (!isShobdo && r !== null) td.appendChild(makeEl("span", "ar-secondary", `${r.toFixed(digits)}x size`)); return td;
}
const makeSpeedupCell = (mKey, rec, anchorKey, skipped) => { const td = makeEl("td", "num tabular"); if (skipped) td.textContent = "n/a"; else if (mKey === anchorKey) td.textContent = "1.00x (Anchor)"; else td.appendChild(makeEl("strong", "", fmtF(rec.cpu_speedup_vs_shobdo, 2, "x"))); return td; };

function renderSplitModality(root, task, cfg) {
  const splits = task?.splits && typeof task.splits === "object" ? task.splits : null, keys = orderedKeys(splits, cfg.splits);
  if (!keys.length) { root.appendChild(makeEl("p", "status-line", cfg.emptyMsg)); return { rowCount: 0, splitsRendered: [], dominatedCount: 0, skippedCount: 0 }; }
  const anchor = String(task.anchor_model || cfg.defAnchor);
  let dom = 0, ext = 0, skip = 0, maxSpd = null, ancRec = null;
  for (const sp of keys) {
    const ms = splits[sp]?.models || {}; if (!ancRec && ms[anchor] && !isSkipped(ms[anchor])) ancRec = ms[anchor];
    for (const [k, r] of Object.entries(ms)) { if (isSkipped(r)) { skip += 1; continue; } if (!k.startsWith("shobdo_")) { ext += 1; if (r.pareto_dominated_by_shobdo === true) dom += 1; const spd = toNum(r.cpu_speedup_vs_shobdo); if (spd !== null && (maxSpd === null || spd > maxSpd)) maxSpd = spd; } }
  }
  const grid = makeEl("div", "ar-summary-grid");
  grid.append(cfg.anchorCard(ancRec), makeStatCard(`${keys.length} Splits`, "", keys.map((k) => cfg.labels[k] || k).join(" | ")), makeStatCard(`${dom} / ${ext}`, "keep", cfg.domLbl), cfg.rightCard({ maxSpd, skip }));
  root.appendChild(grid);
  let rowCount = 0;
  for (const sk of keys) {
    const rep = splits[sk] || {}, ms = rep.models && typeof rep.models === "object" ? rep.models : {}, fIds = new Set(Array.isArray(rep.pareto_frontier?.frontier_ids) ? rep.pareto_frontier.frontier_ids : []), spA = String(rep.anchor_model || anchor), hd = makeEl("div", "sub-heading-row");
    hd.appendChild(makeEl("h4", "sub-heading", cfg.labels[sk] || sk)); cfg.badge(hd, rep); root.appendChild(hd);
    const rows = orderedKeys(ms, cfg.order).map((k) => { rowCount += 1; const rec = ms[k] || {}, tr = makeEl("tr", k === spA ? "highlight-row" : "", null, { "data-split": sk, "data-model-id": k, "data-status": String(rec.status || "unknown") }); tr.append(...cfg.cells(k, rec, spA, fIds, isSkipped(rec))); return tr; });
    root.appendChild(buildTable(cfg.cols, rows, { "data-sota-split-table": sk }));
  }
  return { rowCount, splitsRendered: keys, dominatedCount: dom, skippedCount: skip };
}
function renderSnrSection(root, snrTask) {
  const models = snrTask?.models && typeof snrTask.models === "object" ? snrTask.models : null, keys = orderedKeys(models, ASR_ORDER);
  if (!keys.length) { root.appendChild(makeEl("p", "status-line", "No SNR pink-noise sweep telemetry available.")); return { rowCount: 0, splitsRendered: [], dominatedCount: 0, skippedCount: 0 }; }
  const shK = keys.find((k) => k.startsWith("shobdo_")) || keys[0], sh = models[shK] || {}, nU = toNum(snrTask.n), grid = makeEl("div", "ar-summary-grid");
  grid.append(makeStatCard("Clean -> 0 dB", "", `Sweep: Clean -> 20 -> 10 -> 5 -> 0 dB (${snrTask.noise_type || "pink"} noise)`), makeStatCard(ASR_LABELS[snrTask.split] || String(snrTask.split || "SUBAK.KO"), "", `Evaluation split${nU !== null ? ` (n=${nU} utterances)` : ""}`), makeStatCard(fmtF(sh.levels?.["0db"]?.cer_pct, 2, "%"), "keep", `Shobdo Ear v1.4 CER at 0 dB (Clean ${fmtF(sh.levels?.clean?.cer_pct, 2, "%")})`), makeStatCard(fmtS(sh.cer_degradation_clean_to_0db_pp, 2, " pp"), "", `Shobdo Clean -> 0 dB CER shift (${keys.length} models compared)`));
  root.appendChild(grid); let skip = 0;
  const rows = keys.map((k) => {
    const rec = models[k] || {}, lvs = rec.levels && typeof rec.levels === "object" ? rec.levels : {}, tr = makeEl("tr", k.startsWith("shobdo_") ? "highlight-row" : "", null, { "data-model-id": k }), tdM = makeEl("td");
    tdM.append(makeEl("strong", "", fmtModel(k, rec)), makeEl("span", "ar-secondary mono-seq", k));
    tr.append(tdM, ...SNR_LEVELS.map(({ key }) => {
      const lr = lvs[key], td = makeEl("td", "num tabular");
      if (isSkipped(lr)) { skip += 1; td.appendChild(makeEl("span", "ar-badge ar-badge-baseline", String(lr?.status || "").toLowerCase() === "error" ? "Error" : "Skipped")); return td; }
      const deg = toNum(lr.cer_degradation_pp), wer = toNum(lr.wer_pct), pv = toNum(lr.paired_vs_shobdo_beam8?.cer?.p_value);
      return makePairCell(fmtF(lr.cer_pct, 2, "%"), key === "clean" && wer !== null ? `WER ${wer.toFixed(1)}%` : (key !== "clean" && deg !== null) ? (pv !== null ? `${fmtS(deg, 2, " pp")} | ${fmtP(pv)}` : fmtS(deg, 2, " pp")) : null);
    }), makePairCell(fmtS(rec.cer_degradation_clean_to_0db_pp, 2, " pp"), toNum(rec.wer_degradation_clean_to_0db_pp) !== null ? `WER ${fmtS(rec.wer_degradation_clean_to_0db_pp, 2, " pp")}` : null));
    return tr;
  });
  root.appendChild(buildTable(["Model", ["Clean", "num"], ["20 dB", "num"], ["10 dB", "num"], ["5 dB", "num"], ["0 dB", "num"], ["Clean -> 0 dB", "num"]], rows, { "data-sota-snr-table": "true" }));
  return { rowCount: rows.length, splitsRendered: [String(snrTask.split || "snr")], dominatedCount: 0, skippedCount: skip };
}
function renderTtsSection(root, ttsTask) {
  const models = ttsTask?.models && typeof ttsTask.models === "object" ? ttsTask.models : null, keys = orderedKeys(models, TTS_ORDER);
  if (!keys.length) { root.appendChild(makeEl("p", "status-line", "No TTS SOTA telemetry available.")); return { rowCount: 0, splitsRendered: [], dominatedCount: 0, skippedCount: 0 }; }
  const anchor = String(ttsTask.anchor_model || "shobdo_voice_v2_pro_int8"), fIds = new Set(Array.isArray(ttsTask.pareto_frontier?.frontier_ids) ? ttsTask.pareto_frontier.frontier_ids : []), aRec = models[anchor] && !isSkipped(models[anchor]) ? models[anchor] : null;
  let dom = 0, ext = 0, skip = 0;
  for (const [k, r] of Object.entries(models)) { if (isSkipped(r)) skip += 1; else if (!k.startsWith("shobdo_")) { ext += 1; if (r.pareto_dominated_by_shobdo === true) dom += 1; } }
  const grid = makeEl("div", "ar-summary-grid");
  grid.append(makeStatCard(aRec ? `${fmtF(aRec.disk_mb, 2)} MB` : "n/a", "keep", `Shobdo Voice v2 Pro (${fmtF(aRec?.cpu_1t_speed_x_rt, 1)}x RT, ${fmtF(aRec?.sample_rate_hz ? aRec.sample_rate_hz / 1000 : null, 0)} kHz)`), makeStatCard(ttsTask.evaluator_asr ? String(ttsTask.evaluator_asr).split("/").pop() : "BanglaASR", "", `Judge ASR: ${ttsTask.evaluator_asr || "BanglaASR"} (n=${toNum(ttsTask.n) ?? "n/a"}, ${Array.isArray(ttsTask.datasets) ? ttsTask.datasets.map(String).join(", ") : "IndicTTS + SUBAK.KO"})`), makeStatCard(`${dom} / ${ext}`, "keep", "External TTS baselines Pareto-dominated by Shobdo"), makeStatCard(`${skip} Skipped`, skip > 0 ? "discard" : "keep", "Apache-2.0 Shobdo Voice v2 vs eval-only baselines"));
  root.appendChild(grid);
  const rows = keys.map((k) => {
    const rec = models[k] || {}, sk = isSkipped(rec), sr = toNum(rec.sample_rate_hz), tr = makeEl("tr", k === anchor ? "highlight-row" : "", null, { "data-model-id": k, "data-status": String(rec.status || "unknown") }), tdM = makeEl("td");
    tdM.appendChild(makeEl("strong", "", fmtModel(k, rec))); const bits = [rec.source_id ? String(rec.source_id) : null, sr !== null ? `${Math.round(sr / 1000)} kHz` : null, rec.license ? String(rec.license) : null].filter(Boolean);
    if (bits.length) tdM.appendChild(makeEl("span", "ar-secondary mono-seq", bits.join(" | ")));
    tr.append(tdM, makeSizeCell(rec, k.startsWith("shobdo_"), sk, 2), makeEl("td", "num tabular", sk ? "n/a" : fmtF(rec.per_pct, 2, "%")), makePairCell(`${fmtF(rec.cer_pct, 2, "%")} CER`, `${fmtF(rec.wer_pct, 2, "%")} WER`, sk), makePairCell(fmtF(rec.cpu_1t_rtf, 3), toNum(rec.cpu_1t_speed_x_rt) !== null ? `${toNum(rec.cpu_1t_speed_x_rt).toFixed(1)}x RT` : null, sk), makeSpeedupCell(k, rec, anchor, sk), makeParetoCell(k, rec, anchor, fIds), makePValCell(k, rec, anchor, "paired_vs_shobdo_pro", "per"));
    return tr;
  });
  root.appendChild(buildTable(["Model", ["Size (MB)", "num"], ["PER (%)", "num"], ["CER / WER", "num"], ["1T CPU RTF", "num"], ["Speedup", "num"], "Pareto Status", ["Paired p-value", "num"]], rows, { "data-sota-tts-table": "true" }));
  return { rowCount: rows.length, splitsRendered: ["tts"], dominatedCount: dom, skippedCount: skip };
}
export function renderSotaParetoTable(containerEl, sotaPayload, modality = "asr") {
  if (!containerEl) return null;
  if (!sotaPayload || typeof sotaPayload !== "object" || !sotaPayload.tasks || typeof sotaPayload.tasks !== "object") return makeEmptyPanel(containerEl, "External SOTA Pareto telemetry unavailable.", "sota-pareto-table");
  const mod = SOTA_MODALITIES.includes(String(modality || "asr").trim().toLowerCase()) ? String(modality || "asr").trim().toLowerCase() : "asr";
  const tBlock = sotaPayload.tasks[mod], hasSynth = (m) => Boolean(m && typeof m === "object" && Object.values(m).some((v) => v?.status === "dry_run_synthetic"));
  const dryRun = Boolean(sotaPayload.dry_run === true || String(sotaPayload.data_provenance || "").toLowerCase().includes("dry_run") || hasSynth(tBlock?.models) || (tBlock?.splits && typeof tBlock.splits === "object" && Object.values(tBlock.splits).some((sp) => hasSynth(sp?.models))));
  const root = makeEl("div", "viz-surface", null, { "data-deepmind-panel": "sota-pareto-table", "data-sota-modality": mod, "data-dry-run": dryRun ? "true" : "false" }), hd = makeEl("div", "sub-heading-row"), bg = makeEl("div", "control-group");
  hd.style.marginTop = "0"; bg.appendChild(makeEl("span", dryRun ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-keep", dryRun ? "DRY-RUN PREVIEW" : "LIVE TELEMETRY"));
  if (sotaPayload.experiment_id) bg.appendChild(makeEl("span", "ar-track-tag", sotaPayload.experiment_id));
  if (toNum(sotaPayload.bootstrap_resamples) !== null) bg.appendChild(makeEl("span", "ar-badge ar-badge-baseline", `${toNum(sotaPayload.bootstrap_resamples)}x paired bootstrap`));
  hd.append(makeEl("h3", "sub-heading", "Live External SOTA Head-to-Head Pareto Table"), bg); root.appendChild(hd);
  if (dryRun) root.appendChild(makeDryBanner("DRY-RUN PREVIEW (SYNTHETIC)", "Showing dry_run schema preview (not live evaluation numbers). Live Colab measurements replace this banner automatically."));
  root.appendChild(makeSegRow("Modality:", "Select SOTA benchmark modality", SOTA_MODALITIES.map((k) => ({ key: k, attr: "data-sota-modality-btn", pressed: mod === k, label: MOD_LABELS[k] || k.toUpperCase() })), (k) => renderSotaParetoTable(containerEl, sotaPayload, k)));
  const splitCfgs = {
    asr: { splits: ASR_SPLITS, labels: ASR_LABELS, order: ASR_ORDER, defAnchor: "shobdo_ear_v14_beam8", emptyMsg: "No ASR SOTA split telemetry available.", domLbl: "External ASR baselines Pareto-dominated by Shobdo", anchorCard: (a) => makeStatCard(a ? `${fmtF(a.disk_mb, 2)} MB` : "n/a", "keep", `Shobdo Ear v1.4 anchor (${fmtF(a?.cpu_1t_rtf, 3)} 1T RTF, ${fmtF(a?.streaming_chunk_ms, 2)} ms chunk)`), rightCard: (s) => makeStatCard(s.maxSpd !== null ? `${s.maxSpd.toFixed(1)}x` : "n/a", "keep", `Peak 1T CPU speedup vs external SOTA (${s.skip} skipped)`), badge: (h, r) => { const g = makeEl("div", "control-group"), n = toNum(r.n), a = toNum(r.total_audio_s), hv = toNum(r.pareto_frontier?.hypervolume_normalized); if (n !== null) g.appendChild(makeEl("span", "ar-badge ar-badge-baseline", `n=${n}${a !== null ? ` (${a.toFixed(1)}s)` : ""}`)); if (hv !== null) g.appendChild(makeEl("span", "ar-badge ar-badge-keep", `Pareto HV ${hv.toFixed(4)}`)); h.appendChild(g); }, cols: ["Model", ["Size (MB)", "num"], ["CER (%)", "num"], ["WER (%)", "num"], ["1T CPU RTF", "num"], ["Speedup", "num"], "Pareto Status", ["Paired p-value", "num"]], cells: (k, r, a, f, sk) => { const td = makeEl("td"); td.appendChild(makeEl("strong", "", fmtModel(k, r))); if (r.is_streaming === true) td.appendChild(makeEl("span", "ar-frontier-tag", "STREAMING")); const bits = [r.source_id, r.license].filter(Boolean).map(String); if (bits.length) td.appendChild(makeEl("span", "ar-secondary mono-seq", bits.join(" | "))); return [td, makeSizeCell(r, k.startsWith("shobdo_"), sk, 1), makeEl("td", "num tabular", sk ? "n/a" : fmtF(r.cer_pct, 2, "%")), makeEl("td", "num tabular", sk ? "n/a" : fmtF(r.wer_pct, 2, "%")), makePairCell(fmtF(r.cpu_1t_rtf, 3), toNum(r.cpu_1t_ms_per_utt) !== null ? `${toNum(r.cpu_1t_ms_per_utt).toFixed(0)} ms/utt` : null, sk), makeSpeedupCell(k, r, a, sk), makeParetoCell(k, r, a, f), makePValCell(k, r, a, "paired_vs_shobdo_beam8", "cer")]; } },
    ocr: { splits: OCR_SPLITS, labels: OCR_LABELS, order: OCR_ORDER, defAnchor: "shobdo_read_v21_int8", emptyMsg: "No OCR SOTA split telemetry available.", domLbl: "External OCR baselines Pareto-dominated by Shobdo", anchorCard: (a) => makeStatCard(a ? `${fmtF(a.disk_mb, 2)} MB` : "n/a", "keep", `Shobdo Read v2.1 anchor (${fmtF(a?.cpu_1t_ms_per_line, 1)} ms/line, ${fmtF(a?.page_10lines_ms, 0)} ms/page)`), rightCard: (s) => makeStatCard(`${s.skip} Skipped`, s.skip > 0 ? "discard" : "keep", "Gracefully reported unavailable OCR engines"), badge: (h, r) => { const n = toNum(r.n); if (n !== null) h.appendChild(makeEl("span", "ar-badge ar-badge-baseline", `n=${n} lines`)); }, cols: ["Model", ["Size (MB)", "num"], ["CER (%)", "num"], ["WER (%)", "num"], ["1T CPU Latency", "num"], ["Speedup", "num"], "Pareto Status", ["Paired p-value", "num"]], cells: (k, r, a, f, sk) => { const td = makeEl("td"); td.append(makeEl("strong", "", fmtModel(k, r)), makeEl("span", "ar-secondary mono-seq", [k, r.license ? String(r.license) : null].filter(Boolean).join(" | "))); return [td, makeSizeCell(r, k.startsWith("shobdo_"), sk, 2), makeEl("td", "num tabular", sk ? "n/a" : fmtF(r.cer_pct, 2, "%")), makeEl("td", "num tabular", sk ? "n/a" : fmtF(r.wer_pct, 2, "%")), makePairCell(`${fmtF(r.cpu_1t_ms_per_line, 1)} ms/line`, toNum(r.page_10lines_ms) !== null ? `${toNum(r.page_10lines_ms).toFixed(0)} ms / 10 lines` : null, sk), makeSpeedupCell(k, r, a, sk), makeParetoCell(k, r, a, f), makePValCell(k, r, a, "paired_vs_shobdo_read", "cer")]; } },
  };
  const resMeta = (!tBlock || typeof tBlock !== "object") ? (root.appendChild(makeEl("p", "status-line", `No SOTA telemetry recorded for modality "${mod}".`)), { rowCount: 0, splitsRendered: [], dominatedCount: 0, skippedCount: 0 })
    : mod === "snr" ? renderSnrSection(root, tBlock) : mod === "tts" ? renderTtsSection(root, tBlock) : renderSplitModality(root, tBlock, splitCfgs[mod]);
  mount(containerEl, [root]); return { modality: mod, dryRun, ...resMeta };
}
