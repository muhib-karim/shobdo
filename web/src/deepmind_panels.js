/**
 * Shobdo DeepMind Research Explorer Panels: 100% pure-DOM, strict-CSP, zero-dependency
 * interactive telemetry renderers for GitHub Pages.
 *
 * Modules rendered strictly via document.createElement / textContent:
 *   1. Two-Phase Crystallize-Then-Canonicalize Causal Loop X-Ray (EXP-INTERP-002)
 *   2. Universal Transformer ACT Loop-1..4 Early-Exit Depth Frontier (EXP-INTERP-002)
 *   3. Live External SOTA Head-to-Head Pareto Table (EXP-SOTA-001: ASR, SNR, OCR, TTS)
 *
 * Security invariants: zero external imports, zero HTML string parsing, zero inline event
 * attributes, zero dynamic code execution, and zero em-dash characters.
 * License: Apache-2.0
 */

export const LOOP_LAYER_ORDER = [
  "loop_0_embed",
  "loop_1",
  "loop_2",
  "loop_3",
  "loop_4",
  "final_enc_out",
];

export const SENSE_MODE_ORDER = [
  "<punct>",
  "<norm>",
  "<g2p>",
  "<roman>",
  "<fix>",
  "<bn>",
  "<mix>",
  "<dialect>",
  "<register>",
  "<en>",
];

export const SOTA_MODALITIES = ["asr", "snr", "ocr", "tts"];

const LOOP_META = {
  loop_0_embed: { label: "Loop 0 (Embed)", shortLabel: "Embed", phase: "Baseline Input", tone: "baseline" },
  loop_1: { label: "Loop 1", shortLabel: "Loop 1", phase: "Phase 1: Crystallize", tone: "keep" },
  loop_2: { label: "Loop 2", shortLabel: "Loop 2", phase: "Phase 1: Peak Crystallization", tone: "keep" },
  loop_3: { label: "Loop 3", shortLabel: "Loop 3", phase: "Phase 2: Canonicalize", tone: "discard" },
  loop_4: { label: "Loop 4", shortLabel: "Loop 4", phase: "Phase 2: Canonicalize", tone: "discard" },
  final_enc_out: { label: "Final Enc Out", shortLabel: "Final Out", phase: "Phase 2: Canonical Output", tone: "baseline" },
};

const SENSE_MODE_DESC = {
  "<punct>": "Bengali punctuation restoration",
  "<norm>": "Numeral and currency normalization",
  "<g2p>": "Grapheme-to-phoneme conversion",
  "<roman>": "Bengali to Latin romanization",
  "<fix>": "Orthographic spelling repair",
  "<bn>": "Banglish to Bengali script",
  "<mix>": "Bengali-English code-mixing",
  "<dialect>": "5-region dialect canonicalization",
  "<register>": "Sadhu to Chalit register shift",
  "<en>": "Bengali to English translation",
};

const ASR_SPLIT_ORDER = ["subakko_bd_test", "indictts_in_test", "fleurs_bn_test"];
const ASR_SPLIT_LABELS = {
  subakko_bd_test: "SUBAK.KO (bn-BD)",
  indictts_in_test: "IndicTTS (bn-IN)",
  fleurs_bn_test: "FLEURS-bn",
};

const OCR_SPLIT_ORDER = ["printed_multifont", "wild_camera_printed", "bn_htrd_handwritten"];
const OCR_SPLIT_LABELS = {
  printed_multifont: "Printed Multi-Font",
  wild_camera_printed: "Wild Camera Printed",
  bn_htrd_handwritten: "BN-HTRd Handwritten",
};

const SNR_LEVEL_SPECS = [
  { key: "clean", label: "Clean" },
  { key: "20db", label: "20 dB" },
  { key: "10db", label: "10 dB" },
  { key: "5db", label: "5 dB" },
  { key: "0db", label: "0 dB" },
];

const MODEL_DISPLAY_NAMES = {
  shobdo_ear_v14_beam8: "Shobdo Ear v1.4 (Beam-8)",
  shobdo_ear_v14_greedy: "Shobdo Ear v1.4 (Greedy)",
  whisper_tiny: "Whisper-tiny",
  whisper_base: "Whisper-base",
  whisper_small: "Whisper-small",
  bangla_asr: "BanglaASR",
  whisper_large_v3_turbo: "Whisper-large-v3-turbo",
  shobdo_read_v21_int8: "Shobdo Read v2.1 (INT8)",
  tesseract_5_ben: "Tesseract 5 (ben)",
  easyocr_bn: "EasyOCR (bn)",
  shobdo_voice_v2_pro_int8: "Shobdo Voice v2 Pro (INT8)",
  shobdo_voice_v2_lite_int8: "Shobdo Voice v2 Lite (INT8)",
  mms_tts_ben: "Meta MMS-TTS-ben",
};

const ASR_MODEL_ORDER = [
  "shobdo_ear_v14_beam8",
  "shobdo_ear_v14_greedy",
  "whisper_tiny",
  "whisper_base",
  "whisper_small",
  "bangla_asr",
  "whisper_large_v3_turbo",
];

const OCR_MODEL_ORDER = [
  "shobdo_read_v21_int8",
  "tesseract_5_ben",
  "easyocr_bn",
];

const TTS_MODEL_ORDER = [
  "shobdo_voice_v2_pro_int8",
  "shobdo_voice_v2_lite_int8",
  "mms_tts_ben",
];

const MODALITY_LABELS = {
  asr: "ASR (Ear v1.4)",
  snr: "SNR Noise Sweep",
  ocr: "OCR (Read v2.1)",
  tts: "TTS (Voice v2)",
};

// --- Pure DOM Primitives & Formatting Helpers ---

function makeEl(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
}

function mountChildren(containerEl, nodes) {
  if (!containerEl) return;
  if (typeof containerEl.replaceChildren === "function") {
    containerEl.replaceChildren(...nodes);
    return;
  }
  containerEl.textContent = "";
  for (const node of nodes) {
    if (node) containerEl.appendChild(node);
  }
}

function bindClick(el, handler) {
  if (el && typeof el.addEventListener === "function") {
    el.addEventListener("click", handler);
  }
}

function toFiniteNum(v) {
  if (v === null || v === undefined || v === "" || typeof v === "boolean") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function fmtFixed(v, digits = 2, suffix = "") {
  const n = toFiniteNum(v);
  return n === null ? "n/a" : `${n.toFixed(digits)}${suffix}`;
}

function fmtSigned(v, digits = 2, suffix = "") {
  const n = toFiniteNum(v);
  if (n === null) return "n/a";
  const sign = n > 0 ? "+" : "";
  return `${sign}${n.toFixed(digits)}${suffix}`;
}

function fmtPValue(p) {
  const n = toFiniteNum(p);
  if (n === null) return "n/a";
  if (n < 0.001) return "p < 0.001";
  return `p = ${n.toFixed(3)}`;
}

function fmtModelLabel(modelKey, rec) {
  if (MODEL_DISPLAY_NAMES[modelKey]) return MODEL_DISPLAY_NAMES[modelKey];
  if (rec && typeof rec.display_name === "string" && rec.display_name.trim()) {
    return rec.display_name.trim();
  }
  return String(modelKey || "unknown");
}

function orderedKeys(obj, preferredOrder) {
  if (!obj || typeof obj !== "object") return [];
  const present = Object.keys(obj);
  const out = [];
  const seen = new Set();
  for (const key of preferredOrder) {
    if (Object.prototype.hasOwnProperty.call(obj, key)) {
      out.push(key);
      seen.add(key);
    }
  }
  for (const key of present) {
    if (!seen.has(key)) out.push(key);
  }
  return out;
}

function makeStatCard(valText, valTone, labelText, badges = []) {
  const card = makeEl("div", "ar-stat-card");
  const valCls = valTone ? `ar-stat-value ${valTone}` : "ar-stat-value";
  card.appendChild(makeEl("div", valCls, valText));
  if (badges.length) {
    const row = makeEl("div", "control-group");
    row.style.marginTop = "0.35rem";
    for (const [bTone, bText] of badges) {
      row.appendChild(makeEl("span", `ar-badge ar-badge-${bTone}`, bText));
    }
    card.appendChild(row);
  }
  card.appendChild(makeEl("div", "ar-stat-label", labelText));
  return card;
}

function makeBarCell(pct, barClass = "", fillColor = null, suffixText = null) {
  const wrap = makeEl("div", "bar-cell");
  const track = makeEl("div", "bar-track");
  const clamped = Math.max(0, Math.min(100, toFiniteNum(pct) ?? 0));
  const fill = makeEl("div", barClass ? `bar-fill ${barClass}` : "bar-fill");
  fill.style.width = `${clamped.toFixed(1)}%`;
  if (fillColor) fill.style.backgroundColor = fillColor;
  track.appendChild(fill);
  wrap.appendChild(track);
  if (suffixText !== null && suffixText !== undefined) {
    wrap.appendChild(makeEl("span", "tabular", suffixText));
  }
  return wrap;
}

function buildDataTable(cols, rows, tableAttrs = {}) {
  const wrap = makeEl("div", "table-wrap");
  const table = makeEl("table", "data-table");
  for (const [k, v] of Object.entries(tableAttrs)) {
    if (v !== undefined && v !== null) table.setAttribute(k, String(v));
  }
  const thead = document.createElement("thead");
  const htr = document.createElement("tr");
  for (const col of cols) {
    if (typeof col === "string") {
      htr.appendChild(makeEl("th", "", col));
    } else {
      htr.appendChild(makeEl("th", col[1] || "", col[0]));
    }
  }
  thead.appendChild(htr);
  const tbody = document.createElement("tbody");
  for (const row of rows) tbody.appendChild(row);
  table.append(thead, tbody);
  wrap.appendChild(table);
  return wrap;
}

function makeEmptyPanel(containerEl, message, panelKind) {
  const box = makeEl("div", "viz-surface");
  box.setAttribute("data-deepmind-panel", panelKind);
  box.setAttribute("data-empty", "true");
  box.appendChild(makeEl("p", "status-line", message));
  mountChildren(containerEl, [box]);
  return null;
}

function makeDryRunBanner(label, detail) {
  const banner = makeEl("div", "ar-stat-card");
  banner.setAttribute("data-dry-run", "true");
  banner.style.marginBottom = "1rem";
  const row = makeEl("div", "controls-row");
  row.style.marginBottom = "0.25rem";
  row.appendChild(makeEl("span", "ar-badge ar-badge-discard", label));
  row.appendChild(makeEl("span", "status-line", detail));
  banner.appendChild(row);
  return banner;
}

// --- 1. Two-Phase Crystallize-Then-Canonicalize Causal Loop X-Ray ---

function resolvePatchingBlock(causalPayload) {
  if (!causalPayload || typeof causalPayload !== "object") return null;
  if (causalPayload.experiments && typeof causalPayload.experiments === "object" && causalPayload.experiments.patching) {
    return causalPayload.experiments.patching;
  }
  if (causalPayload.representation_probing || causalPayload.causal_patching) {
    return causalPayload;
  }
  return null;
}

export function renderCausalLoopExplorer(containerEl, causalPayload, selectedLoopKey = "loop_2") {
  if (!containerEl) return null;
  const patching = resolvePatchingBlock(causalPayload);
  const rep = patching && typeof patching.representation_probing === "object" ? patching.representation_probing : null;
  const perLayer = rep && typeof rep.per_layer === "object" ? rep.per_layer : null;

  const availableLayers = perLayer
    ? LOOP_LAYER_ORDER.filter((k) => perLayer[k] && typeof perLayer[k] === "object")
    : [];
  if (!availableLayers.length) {
    return makeEmptyPanel(
      containerEl,
      "Causal loop interpretability telemetry unavailable.",
      "causal-loop-explorer"
    );
  }

  const causalPerLoop =
    patching && patching.causal_patching && typeof patching.causal_patching.per_loop === "object"
      ? patching.causal_patching.per_loop
      : {};

  const requestedKey = String(selectedLoopKey || "loop_2").trim();
  const activeKey = availableLayers.includes(requestedKey)
    ? requestedKey
    : availableLayers.includes("loop_2")
      ? "loop_2"
      : availableLayers[0];

  // Dynamically identify peak Fisher crystallization layer and compute ratios
  let peakLayerKey = "loop_2";
  const declaredPeakLoop = toFiniteNum(rep.peak_fisher_loop);
  if (declaredPeakLoop !== null && perLayer[`loop_${declaredPeakLoop}`]) {
    peakLayerKey = `loop_${declaredPeakLoop}`;
  } else {
    let bestF = -Infinity;
    for (const k of availableLayers) {
      const f = toFiniteNum(perLayer[k]?.fisher_discriminant_ratio);
      if (f !== null && f > bestF) {
        bestF = f;
        peakLayerKey = k;
      }
    }
  }
  const peakLoopLabel = peakLayerKey.startsWith("loop_")
    ? `Loop-${peakLayerKey.slice(5)}`
    : (LOOP_META[peakLayerKey]?.shortLabel || peakLayerKey);

  const embedFisher = toFiniteNum(perLayer.loop_0_embed?.fisher_discriminant_ratio);
  const peakFisher = toFiniteNum(perLayer[peakLayerKey]?.fisher_discriminant_ratio);
  const finalFisher = toFiniteNum(perLayer.final_enc_out?.fisher_discriminant_ratio);

  const crystallizationRatioX =
    embedFisher !== null && embedFisher > 0 && peakFisher !== null
      ? peakFisher / embedFisher
      : null;
  const canonicalErasurePct =
    peakFisher !== null && peakFisher > 0 && finalFisher !== null
      ? (1 - finalFisher / peakFisher) * 100
      : null;

  let maxFisher = 0.0001;
  for (const k of availableLayers) {
    const f = toFiniteNum(perLayer[k]?.fisher_discriminant_ratio);
    if (f !== null && f > maxFisher) maxFisher = f;
  }

  let peakProbeAcc = null;
  let peakProbeKey = peakLayerKey;
  for (const k of availableLayers) {
    const acc = toFiniteNum(perLayer[k]?.linear_probe_accuracy_pct);
    if (acc !== null && (peakProbeAcc === null || acc > peakProbeAcc)) {
      peakProbeAcc = acc;
      peakProbeKey = k;
    }
  }

  let peakCausalKey = null;
  let peakFlipRate = null;
  let peakValidFlip = null;
  let peakMediation = null;
  for (const k of LOOP_LAYER_ORDER) {
    const cp = causalPerLoop[k];
    if (!cp || typeof cp !== "object") continue;
    const flip = toFiniteNum(cp.causal_region_flip_rate_pct);
    const med = toFiniteNum(cp.causal_logit_mediation_mean);
    if (flip !== null && (peakFlipRate === null || flip > peakFlipRate)) {
      peakFlipRate = flip;
      peakValidFlip = toFiniteNum(cp.causal_region_flip_rate_valid_pairs_pct);
      peakMediation = med;
      peakCausalKey = k;
    }
  }

  const root = makeEl("div", "viz-surface");
  root.setAttribute("data-deepmind-panel", "causal-loop-explorer");
  root.setAttribute("data-selected-loop", activeKey);

  if (causalPayload && causalPayload.dry_run === true) {
    root.appendChild(
      makeDryRunBanner(
        "DRY-RUN PREVIEW",
        "Synthetic schema preview for causal loop interpretability (not live telemetry)."
      )
    );
  }

  // Header + Peak Loop-2 badge
  const headRow = makeEl("div", "sub-heading-row");
  headRow.style.marginTop = "0";
  headRow.appendChild(
    makeEl("h3", "sub-heading", "Two-Phase Crystallize-Then-Canonicalize Causal Loop X-Ray")
  );
  const badgeGroup = makeEl("div", "control-group");
  const peakBadgeText =
    crystallizationRatioX !== null && canonicalErasurePct !== null
      ? `Peak ${peakLoopLabel}: ${crystallizationRatioX.toFixed(1)}x Fisher crystallization -> ${canonicalErasurePct.toFixed(1)}% canonical erasure`
      : `Peak ${peakLoopLabel}: Fisher ${fmtFixed(peakFisher, 4)}`;
  const peakBadge = makeEl("span", "ar-badge ar-badge-keep", peakBadgeText);
  peakBadge.setAttribute("data-peak-badge", "true");
  badgeGroup.appendChild(peakBadge);
  if (causalPayload && causalPayload.experiment_id) {
    badgeGroup.appendChild(makeEl("span", "ar-track-tag", String(causalPayload.experiment_id)));
  }
  headRow.appendChild(badgeGroup);
  root.appendChild(headRow);

  const regionsList = Array.isArray(patching.regions) ? patching.regions.map(String) : [];
  const subParts = [];
  if (patching.dataset_source) subParts.push(`Dataset: ${String(patching.dataset_source)}`);
  const nUtt = toFiniteNum(patching.n_utterances_probed);
  const nPairs = toFiniteNum(patching.n_matched_pairs);
  if (nUtt !== null) subParts.push(`${nUtt} dialect utterances probed`);
  if (nPairs !== null) subParts.push(`${nPairs} matched counterfactual pairs`);
  if (regionsList.length) subParts.push(`Regions: ${regionsList.join(", ")}`);
  if (subParts.length) {
    const subLine = makeEl("p", "status-line", subParts.join(" | "));
    subLine.style.margin = "0 0 0.85rem";
    root.appendChild(subLine);
  }

  // KPI summary cards
  const summaryGrid = makeEl("div", "ar-summary-grid");
  const probeFolds = toFiniteNum(perLayer[peakProbeKey]?.linear_probe_folds);
  summaryGrid.append(
    makeStatCard(
      crystallizationRatioX !== null ? `${crystallizationRatioX.toFixed(1)}x` : fmtFixed(peakFisher, 4),
      "keep",
      `Fisher crystallization (${fmtFixed(embedFisher, 4)} embed -> ${fmtFixed(peakFisher, 4)} at ${peakLoopLabel})`,
      [["keep", `Peak ${peakLoopLabel}`]]
    ),
    makeStatCard(
      canonicalErasurePct !== null ? `${canonicalErasurePct.toFixed(1)}%` : "n/a",
      "discard",
      `Canonical dialect erasure (${peakLoopLabel} -> Final Enc Out ${fmtFixed(finalFisher, 4)})`,
      [["discard", "Phase 2 Erasure"]]
    ),
    makeStatCard(
      fmtFixed(peakProbeAcc, 2, "%"),
      "keep",
      `5-Region Linear Probe peak at ${LOOP_META[peakProbeKey]?.shortLabel || peakProbeKey}${probeFolds !== null ? ` (${probeFolds}-fold grouped)` : ""}`
    ),
    makeStatCard(
      peakFlipRate !== null ? `${peakFlipRate.toFixed(1)}% flip` : "n/a",
      "",
      `Peak causal dialect flip at ${LOOP_META[peakCausalKey]?.shortLabel || "Loop 4"} (${fmtFixed(peakValidFlip, 0, "%")} valid pairs, mediation ${fmtFixed(peakMediation, 4)})`
    )
  );
  root.appendChild(summaryGrid);

  // Interactive 6-layer selector bar
  const ctrlRow = makeEl("div", "controls-row");
  ctrlRow.appendChild(makeEl("span", "status-line", "Inspect encoder depth:"));
  const seg = makeEl("div", "segmented");
  seg.setAttribute("role", "group");
  seg.setAttribute("aria-label", "Select causal encoder loop layer");
  for (const layerKey of availableLayers) {
    const meta = LOOP_META[layerKey] || { shortLabel: layerKey };
    const isSel = layerKey === activeKey;
    const btn = makeEl("button", "", layerKey === peakLayerKey ? `${meta.shortLabel} *` : meta.shortLabel);
    btn.setAttribute("type", "button");
    btn.setAttribute("data-loop-key", layerKey);
    btn.setAttribute("aria-pressed", isSel ? "true" : "false");
    bindClick(btn, () => renderCausalLoopExplorer(containerEl, causalPayload, layerKey));
    seg.appendChild(btn);
  }
  ctrlRow.appendChild(seg);
  root.appendChild(ctrlRow);

  // 6-layer telemetry table with Fisher & Linear Probe visual bars
  const rows = availableLayers.map((layerKey) => {
    const layerData = perLayer[layerKey] || {};
    const patchData = causalPerLoop[layerKey] || null;
    const meta = LOOP_META[layerKey] || { label: layerKey, phase: "Encoder Layer", tone: "baseline" };
    const isSelected = layerKey === activeKey;
    const isPeak = layerKey === peakLayerKey;

    const fisher = toFiniteNum(layerData.fisher_discriminant_ratio);
    const sil = toFiniteNum(layerData.silhouette_cosine);
    const probeAcc = toFiniteNum(layerData.linear_probe_accuracy_pct);
    const flipRate = toFiniteNum(patchData?.causal_region_flip_rate_pct);
    const validFlip = toFiniteNum(patchData?.causal_region_flip_rate_valid_pairs_pct);
    const mediation = toFiniteNum(patchData?.causal_logit_mediation_mean);
    const logitShift = toFiniteNum(patchData?.mean_logit_diff_shift);

    const tr = document.createElement("tr");
    tr.setAttribute("data-loop-row", layerKey);
    tr.setAttribute("data-selected", isSelected ? "true" : "false");
    if (isSelected) tr.className = "highlight-row";

    const tdLayer = document.createElement("td");
    tdLayer.appendChild(makeEl("strong", "", meta.label));
    if (isPeak) {
      tdLayer.appendChild(makeEl("span", "ar-frontier-tag", `PEAK ${peakLoopLabel.toUpperCase()}`));
    }
    tdLayer.appendChild(makeEl("span", "ar-secondary mono-seq", `${layerKey} | ${meta.phase}`));

    const tdFisher = document.createElement("td");
    const fisherPct = fisher !== null ? Math.max(2, (fisher / maxFisher) * 100) : 0;
    const fisherColor = isPeak ? "#0e6b50" : layerKey === "loop_0_embed" || layerKey === "final_enc_out" ? "#64748b" : "#2563eb";
    tdFisher.appendChild(makeBarCell(fisherPct, "", fisherColor, fmtFixed(fisher, 4)));

    const tdSil = makeEl("td", "num tabular", fmtSigned(sil, 4));

    const tdProbe = document.createElement("td");
    tdProbe.appendChild(makeBarCell(probeAcc ?? 0, "", isPeak ? "#0e6b50" : "#0891b2", fmtFixed(probeAcc, 2, "%")));

    const tdFlip = makeEl("td", "num tabular");
    if (flipRate !== null) {
      tdFlip.appendChild(makeEl("strong", "", `${flipRate.toFixed(1)}%`));
      if (validFlip !== null) {
        tdFlip.appendChild(makeEl("span", "ar-secondary", `${validFlip.toFixed(0)}% valid pairs`));
      }
    } else {
      tdFlip.appendChild(makeEl("span", "ar-secondary", "n/a"));
    }

    const tdMed = makeEl("td", "num tabular");
    if (mediation !== null) {
      tdMed.appendChild(makeEl("strong", "", mediation.toFixed(4)));
      if (logitShift !== null) {
        tdMed.appendChild(makeEl("span", "ar-secondary", `shift ${fmtSigned(logitShift, 3)}`));
      }
    } else {
      tdMed.appendChild(makeEl("span", "ar-secondary", "n/a"));
    }

    tr.append(tdLayer, tdFisher, tdSil, tdProbe, tdFlip, tdMed);
    return tr;
  });

  root.appendChild(
    buildDataTable(
      [
        "Encoder Layer",
        "Fisher Discriminant Ratio",
        ["Cosine Silhouette", "num"],
        "5-Region Linear Probe",
        ["Causal Dialect Flip", "num"],
        ["Logit Mediation", "num"],
      ],
      rows,
      { "data-causal-table": "true", "data-selected-loop": activeKey }
    )
  );

  // Selected layer inspector card + adjacent CKA & qualitative counterfactual preview
  const activeLayer = perLayer[activeKey] || {};
  const activePatch = causalPerLoop[activeKey] || null;
  const activeMeta = LOOP_META[activeKey] || { label: activeKey, phase: "Encoder Layer" };

  const inspector = makeEl("div", "ar-stat-card");
  inspector.style.marginTop = "1rem";
  inspector.setAttribute("data-inspector-loop", activeKey);

  const inspHead = makeEl("div", "controls-row");
  inspHead.style.marginBottom = "0.45rem";
  inspHead.appendChild(makeEl("strong", "", `Selected Layer Spotlight: ${activeMeta.label}`));
  inspHead.appendChild(makeEl("span", "ar-badge ar-badge-baseline", activeMeta.phase));
  if (activeKey === peakLayerKey && crystallizationRatioX !== null && canonicalErasurePct !== null) {
    inspHead.appendChild(
      makeEl(
        "span",
        "ar-badge ar-badge-keep",
        `${crystallizationRatioX.toFixed(1)}x crystallization -> ${canonicalErasurePct.toFixed(1)}% erasure`
      )
    );
  }
  inspector.appendChild(inspHead);

  const detailLine = [
    `Fisher ${fmtFixed(activeLayer.fisher_discriminant_ratio, 4)}`,
    `Silhouette ${fmtSigned(activeLayer.silhouette_cosine, 4)}`,
    `5-Region Probe ${fmtFixed(activeLayer.linear_probe_accuracy_pct, 2, "%")}`,
    activePatch ? `Causal Flip ${fmtFixed(activePatch.causal_region_flip_rate_pct, 1, "%")}` : "Causal Flip n/a (probe layer)",
    activePatch ? `Logit Mediation ${fmtFixed(activePatch.causal_logit_mediation_mean, 4)}` : "Logit Mediation n/a",
  ].join(" | ");
  inspector.appendChild(makeEl("p", "status-line", detailLine));

  const adjCka = Array.isArray(rep.adjacent_loop_cka) ? rep.adjacent_loop_cka : [];
  if (adjCka.length) {
    const ckaText = adjCka
      .map((entry) => `L${entry.from_loop}->L${entry.to_loop}: ${fmtFixed(entry.linear_cka, 4)}`)
      .join(" | ");
    inspector.appendChild(makeEl("span", "ar-secondary mono-seq", `Adjacent Loop Linear CKA: ${ckaText}`));
  }

  const cfs = Array.isArray(patching.qualitative_counterfactuals) ? patching.qualitative_counterfactuals : [];
  const matchingCf = cfs.find((item) => item && item.patched_outputs && typeof item.patched_outputs[activeKey] === "string");
  if (matchingCf) {
    const cfBox = makeEl("div", "ar-secondary");
    cfBox.style.marginTop = "0.55rem";
    cfBox.appendChild(
      makeEl(
        "strong",
        "",
        `Counterfactual patch (${String(matchingCf.region_a || "")} -> ${String(matchingCf.region_b || "")} at ${activeMeta.shortLabel}): `
      )
    );
    cfBox.appendChild(makeEl("span", "", String(matchingCf.patched_outputs[activeKey])));
    inspector.appendChild(cfBox);
  }

  root.appendChild(inspector);
  mountChildren(containerEl, [root]);

  return {
    selectedLoopKey: activeKey,
    layersRendered: availableLayers,
    peakLayerKey,
    crystallizationRatioX,
    canonicalErasurePct,
  };
}

// --- 2. Universal Transformer ACT Loop-1..4 Early-Exit Depth Budget ---

function resolveActBlock(causalPayload) {
  if (!causalPayload || typeof causalPayload !== "object") return null;
  if (causalPayload.experiments && typeof causalPayload.experiments === "object" && causalPayload.experiments.act) {
    return causalPayload.experiments.act;
  }
  if (causalPayload.per_mode || causalPayload.pareto_summary) {
    return causalPayload;
  }
  return null;
}

function normalizeModeFilter(modeFilter) {
  const raw = String(modeFilter || "all").trim().toLowerCase();
  if (raw === "early" || raw === "early_converging") return "early";
  if (raw === "deep" || raw === "deep_reasoning") return "deep";
  return "all";
}

export function renderActDepthFrontier(containerEl, causalPayload, modeFilter = "all") {
  if (!containerEl) return null;
  const act = resolveActBlock(causalPayload);
  const perMode = act && typeof act.per_mode === "object" ? act.per_mode : null;
  const pareto = act && typeof act.pareto_summary === "object" ? act.pareto_summary : {};
  const perModeOpt = pareto && typeof pareto.per_mode_optimal === "object" ? pareto.per_mode_optimal : {};

  const allModes = orderedKeys(perMode || perModeOpt, SENSE_MODE_ORDER);
  if (!allModes.length) {
    return makeEmptyPanel(
      containerEl,
      "ACT early-exit depth budget telemetry unavailable.",
      "act-depth-frontier"
    );
  }

  const activeFilter = normalizeModeFilter(modeFilter);
  const earlySet = new Set(Array.isArray(pareto.early_converging_modes) ? pareto.early_converging_modes : []);
  const deepSet = new Set(Array.isArray(pareto.deep_reasoning_modes) ? pareto.deep_reasoning_modes : []);

  const classifyMode = (mode) => {
    const opt = perModeOpt[mode];
    if (opt && opt.regime === "early_converging") return "early";
    if (opt && opt.regime === "deep_reasoning") return "deep";
    if (earlySet.has(mode)) return "early";
    if (deepSet.has(mode)) return "deep";
    const optLoop = toFiniteNum(opt?.optimal_exit_loop);
    return optLoop !== null && optLoop <= 2 ? "early" : "deep";
  };

  const earlyModes = allModes.filter((m) => classifyMode(m) === "early");
  const deepModes = allModes.filter((m) => classifyMode(m) === "deep");
  const visibleModes =
    activeFilter === "early" ? earlyModes : activeFilter === "deep" ? deepModes : allModes;

  const root = makeEl("div", "viz-surface");
  root.setAttribute("data-deepmind-panel", "act-depth-frontier");
  root.setAttribute("data-act-filter", activeFilter);

  if (causalPayload && causalPayload.dry_run === true) {
    root.appendChild(
      makeDryRunBanner(
        "DRY-RUN PREVIEW",
        "Synthetic schema preview for ACT loop-depth frontier (not live telemetry)."
      )
    );
  }

  // Header + filter tabs
  const headRow = makeEl("div", "sub-heading-row");
  headRow.style.marginTop = "0";
  headRow.appendChild(
    makeEl("h3", "sub-heading", "Universal Transformer ACT Loop-1..4 Early-Exit Depth Budget")
  );
  const headerBadges = makeEl("div", "control-group");
  const tolPp = toFiniteNum(pareto.cer_tolerance_pp);
  if (tolPp !== null) {
    headerBadges.appendChild(makeEl("span", "ar-badge ar-badge-baseline", `CER tol <= +${tolPp.toFixed(1)} pp vs Loop-4`));
  }
  const threads = toFiniteNum(act.threads);
  if (threads !== null) {
    headerBadges.appendChild(makeEl("span", "ar-track-tag", `${threads}T CPU ONNX`));
  }
  headRow.appendChild(headerBadges);
  root.appendChild(headRow);

  if (act.dataset_source) {
    const srcLine = makeEl("p", "status-line", `Probes: ${String(act.dataset_source)}`);
    srcLine.style.margin = "0 0 0.85rem";
    root.appendChild(srcLine);
  }

  // Summary KPI grid
  const meanLoop = toFiniteNum(pareto.mean_optimal_exit_loop);
  const meanSaved = toFiniteNum(pareto.mean_encoder_flops_saved_pct);
  const meanRelFlops = toFiniteNum(pareto.mean_relative_encoder_flops);
  const meanSpeedup = toFiniteNum(pareto.mean_encoder_speedup_vs_loop4);

  const summaryGrid = makeEl("div", "ar-summary-grid");
  summaryGrid.append(
    makeStatCard(
      meanLoop !== null ? `${meanLoop.toFixed(1)} / 4` : "n/a",
      "keep",
      `Mean optimal exit loop across ${allModes.length} Sense modes`
    ),
    makeStatCard(
      fmtFixed(meanSaved, 1, "%"),
      "keep",
      `Mean encoder FLOPs saved (relative FLOPs ${fmtFixed(meanRelFlops, 2)}x)`
    ),
    makeStatCard(
      fmtFixed(meanSpeedup, 2, "x"),
      "",
      "Mean 1T encoder speedup vs fixed Loop-4 execution"
    ),
    makeStatCard(
      `${earlyModes.length} Early / ${deepModes.length} Deep`,
      "",
      `Early-converging: ${earlyModes.length ? earlyModes.join(", ") : "none"}`
    )
  );
  root.appendChild(summaryGrid);

  // Interactive filter selector
  const ctrlRow = makeEl("div", "controls-row");
  ctrlRow.appendChild(makeEl("span", "status-line", "Regime filter:"));
  const seg = makeEl("div", "segmented");
  seg.setAttribute("role", "group");
  seg.setAttribute("aria-label", "Filter ACT modes by convergence regime");
  const filterSpecs = [
    ["all", `All (${allModes.length})`],
    ["early", `Early-Converging (${earlyModes.length})`],
    ["deep", `Deep Reasoning (${deepModes.length})`],
  ];
  for (const [fKey, fLabel] of filterSpecs) {
    const btn = makeEl("button", "", fLabel);
    btn.setAttribute("type", "button");
    btn.setAttribute("data-act-filter-btn", fKey);
    btn.setAttribute("aria-pressed", activeFilter === fKey ? "true" : "false");
    bindClick(btn, () => renderActDepthFrontier(containerEl, causalPayload, fKey));
    seg.appendChild(btn);
  }
  ctrlRow.appendChild(seg);
  root.appendChild(ctrlRow);

  // Mode table rows
  const rows = visibleModes.map((mode) => {
    const modeLoops = perMode && typeof perMode[mode] === "object" ? perMode[mode] : {};
    const opt = perModeOpt[mode] || {};
    const regime = classifyMode(mode);
    const optLoop = toFiniteNum(opt.optimal_exit_loop);
    const optLoopKey = optLoop !== null ? `loop_${optLoop}` : "loop_4";
    const optLoopRec = modeLoops[optLoopKey] || {};

    const agreementPct =
      toFiniteNum(opt.agreement_with_loop4_pct) ?? toFiniteNum(optLoopRec.agreement_with_loop4_pct);
    const deltaCerPp = toFiniteNum(opt.delta_cer_vs_loop4_pp);
    const flopsSavedPct =
      toFiniteNum(opt.encoder_flops_saved_pct) ??
      (optLoop !== null ? Math.max(0, (1 - optLoop / 4) * 100) : null);
    const speedup =
      toFiniteNum(opt.encoder_speedup_vs_loop4) ?? toFiniteNum(optLoopRec.encoder_speedup_vs_loop4);

    const tr = document.createElement("tr");
    tr.setAttribute("data-sense-mode", mode);
    tr.setAttribute("data-regime", regime);
    if (regime === "early") tr.className = "highlight-row";

    const tdMode = document.createElement("td");
    tdMode.appendChild(makeEl("strong", "mono-seq", mode));
    tdMode.appendChild(
      makeEl(
        "span",
        regime === "early" ? "ar-frontier-tag" : "ar-track-tag",
        regime === "early" ? "EARLY" : "DEEP"
      )
    );
    const desc = SENSE_MODE_DESC[mode];
    const nProbes = toFiniteNum(modeLoops.loop_4?.n_probes ?? modeLoops.loop_1?.n_probes);
    const subTxt = [desc, nProbes !== null ? `n=${nProbes}` : null].filter(Boolean).join(" | ");
    if (subTxt) tdMode.appendChild(makeEl("span", "ar-secondary", subTxt));

    const tdOpt = document.createElement("td");
    const optBadgeTone = optLoop !== null && optLoop <= 2 ? "keep" : optLoop === 3 ? "baseline" : "discard";
    tdOpt.appendChild(
      makeEl("span", `ar-badge ar-badge-${optBadgeTone}`, optLoop !== null ? `Loop ${optLoop}` : "n/a")
    );
    if (speedup !== null) {
      tdOpt.appendChild(makeEl("span", "ar-secondary tabular", `${speedup.toFixed(2)}x enc`));
    }

    const loopCells = [1, 2, 3, 4].map((loopIdx) => {
      const lrec = modeLoops[`loop_${loopIdx}`] || {};
      const cer = toFiniteNum(lrec.cer_pct);
      const td = makeEl("td", "num tabular");
      if (optLoop === loopIdx && cer !== null) {
        td.appendChild(makeEl("strong", "", `${cer.toFixed(2)}%`));
      } else {
        td.textContent = fmtFixed(cer, 2, "%");
      }
      return td;
    });

    const tdAgree = makeEl("td", "num tabular");
    tdAgree.appendChild(makeEl("strong", "", fmtFixed(agreementPct, 1, "%")));
    if (deltaCerPp !== null) {
      tdAgree.appendChild(makeEl("span", "ar-secondary", `${fmtSigned(deltaCerPp, 2, " pp")} CER`));
    }

    const tdFlops = document.createElement("td");
    const barColor =
      flopsSavedPct !== null && flopsSavedPct >= 50
        ? "#0e6b50"
        : flopsSavedPct !== null && flopsSavedPct > 0
          ? "#2563eb"
          : "#94a3b8";
    tdFlops.appendChild(makeBarCell(flopsSavedPct ?? 0, "", barColor, fmtFixed(flopsSavedPct, 1, "%")));

    tr.append(tdMode, tdOpt, ...loopCells, tdAgree, tdFlops);
    return tr;
  });

  if (!rows.length) {
    root.appendChild(makeEl("p", "status-line", `No Sense modes matched filter "${activeFilter}".`));
  } else {
    root.appendChild(
      buildDataTable(
        [
          "Sense Mode",
          "Optimal Exit",
          ["Loop-1 CER", "num"],
          ["Loop-2 CER", "num"],
          ["Loop-3 CER", "num"],
          ["Loop-4 CER", "num"],
          ["Loop-4 Agree", "num"],
          "Encoder FLOPs Saved",
        ],
        rows,
        { "data-act-table": "true", "data-act-filter": activeFilter }
      )
    );
  }

  mountChildren(containerEl, [root]);

  return {
    modeFilter: activeFilter,
    visibleModes,
    totalModes: allModes.length,
    earlyModes,
    deepModes,
    meanOptimalExitLoop: meanLoop,
    meanFlopsSavedPct: meanSaved,
  };
}

// --- 3. Live External SOTA Head-to-Head Pareto Table ---

function normalizeModality(modality) {
  const raw = String(modality || "asr").trim().toLowerCase();
  return SOTA_MODALITIES.includes(raw) ? raw : "asr";
}

function isSkippedOrError(rec) {
  if (!rec || typeof rec !== "object") return true;
  const st = String(rec.status || "").toLowerCase();
  return st === "skipped" || st === "error";
}

function isDryRunPayload(sotaPayload, activeModality) {
  if (!sotaPayload || typeof sotaPayload !== "object") return false;
  if (sotaPayload.dry_run === true) return true;
  if (String(sotaPayload.data_provenance || "").toLowerCase().includes("dry_run")) return true;
  const task = sotaPayload.tasks?.[activeModality];
  if (!task || typeof task !== "object") return false;
  const checkModels = (modelsObj) => {
    if (!modelsObj || typeof modelsObj !== "object") return false;
    return Object.values(modelsObj).some((m) => m && m.status === "dry_run_synthetic");
  };
  if (checkModels(task.models)) return true;
  if (task.splits && typeof task.splits === "object") {
    return Object.values(task.splits).some((sp) => checkModels(sp?.models));
  }
  return false;
}

function makeParetoStatusCell(modelKey, rec, anchorKey, frontierIds) {
  const td = document.createElement("td");
  if (isSkippedOrError(rec)) {
    const st = String(rec?.status || "skipped").toLowerCase();
    td.appendChild(makeEl("span", "ar-badge ar-badge-baseline", st === "error" ? "Error" : "Skipped"));
    const reason = rec?.skip_reason || rec?.error || "Unavailable in runtime environment";
    td.appendChild(makeEl("span", "ar-secondary", String(reason)));
    return td;
  }
  if (rec.pareto_dominated_by_shobdo === true) {
    td.appendChild(makeEl("span", "ar-badge ar-badge-keep", "Dominated by Shobdo"));
    return td;
  }
  if (modelKey === anchorKey) {
    td.appendChild(makeEl("span", "ar-badge ar-badge-keep", "Shobdo Anchor"));
    return td;
  }
  if (frontierIds.has(modelKey)) {
    td.appendChild(makeEl("span", "ar-badge ar-badge-keep", "Pareto Frontier"));
    return td;
  }
  td.appendChild(makeEl("span", "ar-badge ar-badge-baseline", "Non-Dominated"));
  return td;
}

function makePairedPValueCell(modelKey, rec, anchorKey, pairedKey, metricKey = "cer") {
  const td = makeEl("td", "num tabular");
  if (isSkippedOrError(rec)) {
    td.textContent = "n/a";
    return td;
  }
  if (modelKey === anchorKey) {
    td.appendChild(makeEl("span", "ar-secondary", "Anchor"));
    return td;
  }
  const paired = rec && typeof rec[pairedKey] === "object" ? rec[pairedKey] : null;
  const block = paired && typeof paired[metricKey] === "object"
    ? paired[metricKey]
    : paired && typeof paired.cer === "object"
      ? paired.cer
      : null;
  if (!block) {
    td.textContent = "n/a";
    return td;
  }
  const pText = fmtPValue(block.p_value);
  const diff = toFiniteNum(block.diff_mean);
  td.appendChild(makeEl("strong", "", pText));
  if (diff !== null) {
    td.appendChild(makeEl("span", "ar-secondary", `delta ${fmtSigned(diff, 2, " pp")}`));
  }
  return td;
}

function renderAsrSotaSection(root, asrTask) {
  const splits = asrTask && typeof asrTask.splits === "object" ? asrTask.splits : null;
  const splitKeys = orderedKeys(splits, ASR_SPLIT_ORDER);
  if (!splitKeys.length) {
    root.appendChild(makeEl("p", "status-line", "No ASR SOTA split telemetry available."));
    return { rowCount: 0, splitsRendered: [], dominatedCount: 0, skippedCount: 0 };
  }

  const anchorKey = String(asrTask.anchor_model || "shobdo_ear_v14_beam8");
  let dominatedCount = 0;
  let evaluatedExternal = 0;
  let skippedCount = 0;
  let maxSpeedup = null;
  let anchorRec = null;

  for (const spKey of splitKeys) {
    const models = splits[spKey]?.models || {};
    if (!anchorRec && models[anchorKey] && !isSkippedOrError(models[anchorKey])) {
      anchorRec = models[anchorKey];
    }
    for (const [mKey, rec] of Object.entries(models)) {
      if (isSkippedOrError(rec)) {
        skippedCount += 1;
        continue;
      }
      if (!mKey.startsWith("shobdo_")) {
        evaluatedExternal += 1;
        if (rec.pareto_dominated_by_shobdo === true) dominatedCount += 1;
        const spd = toFiniteNum(rec.cpu_speedup_vs_shobdo);
        if (spd !== null && (maxSpeedup === null || spd > maxSpeedup)) maxSpeedup = spd;
      }
    }
  }

  const summaryGrid = makeEl("div", "ar-summary-grid");
  summaryGrid.append(
    makeStatCard(
      anchorRec ? `${fmtFixed(anchorRec.disk_mb, 2)} MB` : "n/a",
      "keep",
      `Shobdo Ear v1.4 anchor (${fmtFixed(anchorRec?.cpu_1t_rtf, 3)} 1T RTF, ${fmtFixed(anchorRec?.streaming_chunk_ms, 2)} ms chunk)`
    ),
    makeStatCard(
      `${splitKeys.length} Splits`,
      "",
      splitKeys.map((k) => ASR_SPLIT_LABELS[k] || k).join(" | ")
    ),
    makeStatCard(
      `${dominatedCount} / ${evaluatedExternal}`,
      "keep",
      "External ASR baselines Pareto-dominated by Shobdo"
    ),
    makeStatCard(
      maxSpeedup !== null ? `${maxSpeedup.toFixed(1)}x` : "n/a",
      "keep",
      `Peak 1T CPU speedup vs external SOTA (${skippedCount} skipped)`
    )
  );
  root.appendChild(summaryGrid);

  let rowCount = 0;
  for (const spKey of splitKeys) {
    const rep = splits[spKey] || {};
    const models = rep.models && typeof rep.models === "object" ? rep.models : {};
    const modelKeys = orderedKeys(models, ASR_MODEL_ORDER);
    const frontierIds = new Set(Array.isArray(rep.pareto_frontier?.frontier_ids) ? rep.pareto_frontier.frontier_ids : []);
    const spAnchor = String(rep.anchor_model || anchorKey);

    const spHead = makeEl("div", "sub-heading-row");
    spHead.appendChild(makeEl("h4", "sub-heading", ASR_SPLIT_LABELS[spKey] || spKey));
    const spMeta = makeEl("div", "control-group");
    const nUtt = toFiniteNum(rep.n);
    const audioS = toFiniteNum(rep.total_audio_s);
    if (nUtt !== null) {
      spMeta.appendChild(
        makeEl("span", "ar-badge ar-badge-baseline", `n=${nUtt}${audioS !== null ? ` (${audioS.toFixed(1)}s)` : ""}`)
      );
    }
    const hv = toFiniteNum(rep.pareto_frontier?.hypervolume_normalized);
    if (hv !== null) {
      spMeta.appendChild(makeEl("span", "ar-badge ar-badge-keep", `Pareto HV ${hv.toFixed(4)}`));
    }
    spHead.appendChild(spMeta);
    root.appendChild(spHead);

    const rows = modelKeys.map((mKey) => {
      rowCount += 1;
      const rec = models[mKey] || {};
      const skipped = isSkippedOrError(rec);
      const isShobdo = mKey.startsWith("shobdo_");

      const tr = document.createElement("tr");
      tr.setAttribute("data-split", spKey);
      tr.setAttribute("data-model-id", mKey);
      tr.setAttribute("data-status", String(rec.status || "unknown"));
      if (mKey === spAnchor) tr.className = "highlight-row";

      const tdModel = document.createElement("td");
      tdModel.appendChild(makeEl("strong", "", fmtModelLabel(mKey, rec)));
      if (rec.is_streaming === true) {
        tdModel.appendChild(makeEl("span", "ar-frontier-tag", "STREAMING"));
      }
      const metaBits = [
        rec.source_id ? String(rec.source_id) : null,
        rec.license ? String(rec.license) : null,
      ].filter(Boolean);
      if (metaBits.length) {
        tdModel.appendChild(makeEl("span", "ar-secondary mono-seq", metaBits.join(" | ")));
      }

      const tdSize = makeEl("td", "num tabular");
      if (skipped) {
        tdSize.textContent = "n/a";
      } else {
        const sz = toFiniteNum(rec.disk_mb);
        const ratio = toFiniteNum(rec.size_ratio_vs_shobdo);
        tdSize.appendChild(makeEl("strong", "", sz !== null ? `${sz.toFixed(2)} MB` : "n/a"));
        if (!isShobdo && ratio !== null) {
          tdSize.appendChild(makeEl("span", "ar-secondary", `${ratio.toFixed(1)}x size`));
        }
      }

      const tdCer = makeEl("td", "num tabular", skipped ? "n/a" : fmtFixed(rec.cer_pct, 2, "%"));
      const tdWer = makeEl("td", "num tabular", skipped ? "n/a" : fmtFixed(rec.wer_pct, 2, "%"));

      const tdRtf = makeEl("td", "num tabular");
      if (skipped) {
        tdRtf.textContent = "n/a";
      } else {
        tdRtf.appendChild(makeEl("strong", "", fmtFixed(rec.cpu_1t_rtf, 3)));
        const msUtt = toFiniteNum(rec.cpu_1t_ms_per_utt);
        if (msUtt !== null) {
          tdRtf.appendChild(makeEl("span", "ar-secondary", `${msUtt.toFixed(0)} ms/utt`));
        }
      }

      const tdSpeedup = makeEl("td", "num tabular");
      if (skipped) {
        tdSpeedup.textContent = "n/a";
      } else if (mKey === spAnchor) {
        tdSpeedup.textContent = "1.00x (Anchor)";
      } else {
        const spd = toFiniteNum(rec.cpu_speedup_vs_shobdo);
        tdSpeedup.appendChild(makeEl("strong", "", spd !== null ? `${spd.toFixed(2)}x` : "n/a"));
      }

      const tdPareto = makeParetoStatusCell(mKey, rec, spAnchor, frontierIds);
      const tdPval = makePairedPValueCell(mKey, rec, spAnchor, "paired_vs_shobdo_beam8", "cer");

      tr.append(tdModel, tdSize, tdCer, tdWer, tdRtf, tdSpeedup, tdPareto, tdPval);
      return tr;
    });

    root.appendChild(
      buildDataTable(
        [
          "Model",
          ["Size (MB)", "num"],
          ["CER (%)", "num"],
          ["WER (%)", "num"],
          ["1T CPU RTF", "num"],
          ["Speedup", "num"],
          "Pareto Status",
          ["Paired p-value", "num"],
        ],
        rows,
        { "data-sota-split-table": spKey }
      )
    );
  }

  return { rowCount, splitsRendered: splitKeys, dominatedCount, skippedCount };
}

function renderSnrSotaSection(root, snrTask) {
  const models = snrTask && typeof snrTask.models === "object" ? snrTask.models : null;
  const modelKeys = orderedKeys(models, ASR_MODEL_ORDER);
  if (!modelKeys.length) {
    root.appendChild(makeEl("p", "status-line", "No SNR pink-noise sweep telemetry available."));
    return { rowCount: 0, splitsRendered: [], dominatedCount: 0, skippedCount: 0 };
  }

  const splitLabel = ASR_SPLIT_LABELS[snrTask.split] || String(snrTask.split || "SUBAK.KO");
  const noiseType = String(snrTask.noise_type || "pink");
  const nUtt = toFiniteNum(snrTask.n);
  const shobdoKey = modelKeys.find((k) => k.startsWith("shobdo_")) || modelKeys[0];
  const shobdoSnr = models[shobdoKey] || {};
  const shobdoCleanCer = toFiniteNum(shobdoSnr.levels?.clean?.cer_pct);
  const shobdo0Cer = toFiniteNum(shobdoSnr.levels?.["0db"]?.cer_pct);
  const shobdoDeg = toFiniteNum(shobdoSnr.cer_degradation_clean_to_0db_pp);

  const summaryGrid = makeEl("div", "ar-summary-grid");
  summaryGrid.append(
    makeStatCard(
      "Clean -> 0 dB",
      "",
      `Sweep: Clean -> 20 -> 10 -> 5 -> 0 dB (${noiseType} noise)`
    ),
    makeStatCard(
      splitLabel,
      "",
      `Evaluation split${nUtt !== null ? ` (n=${nUtt} utterances)` : ""}`
    ),
    makeStatCard(
      fmtFixed(shobdo0Cer, 2, "%"),
      "keep",
      `Shobdo Ear v1.4 CER at 0 dB (Clean ${fmtFixed(shobdoCleanCer, 2, "%")})`
    ),
    makeStatCard(
      fmtSigned(shobdoDeg, 2, " pp"),
      "",
      `Shobdo Clean -> 0 dB CER shift (${modelKeys.length} models compared)`
    )
  );
  root.appendChild(summaryGrid);

  let skippedCount = 0;
  const rows = modelKeys.map((mKey) => {
    const mrec = models[mKey] || {};
    const levels = mrec.levels && typeof mrec.levels === "object" ? mrec.levels : {};
    const isShobdo = mKey.startsWith("shobdo_");

    const tr = document.createElement("tr");
    tr.setAttribute("data-model-id", mKey);
    if (isShobdo) tr.className = "highlight-row";

    const tdModel = document.createElement("td");
    tdModel.appendChild(makeEl("strong", "", fmtModelLabel(mKey, mrec)));
    tdModel.appendChild(makeEl("span", "ar-secondary mono-seq", mKey));

    const levelCells = SNR_LEVEL_SPECS.map(({ key }) => {
      const lrec = levels[key];
      const td = makeEl("td", "num tabular");
      if (isSkippedOrError(lrec)) {
        skippedCount += 1;
        const st = String(lrec?.status || "skipped").toLowerCase();
        td.appendChild(makeEl("span", "ar-badge ar-badge-baseline", st === "error" ? "Error" : "Skipped"));
        return td;
      }
      const cer = toFiniteNum(lrec.cer_pct);
      const deg = toFiniteNum(lrec.cer_degradation_pp);
      const wer = toFiniteNum(lrec.wer_pct);
      td.appendChild(makeEl("strong", "", fmtFixed(cer, 2, "%")));
      if (key === "clean") {
        if (wer !== null) td.appendChild(makeEl("span", "ar-secondary", `WER ${wer.toFixed(1)}%`));
      } else if (deg !== null) {
        const pVal = toFiniteNum(lrec.paired_vs_shobdo_beam8?.cer?.p_value);
        const subTxt = pVal !== null ? `${fmtSigned(deg, 2, " pp")} | ${fmtPValue(pVal)}` : `${fmtSigned(deg, 2, " pp")}`;
        td.appendChild(makeEl("span", "ar-secondary", subTxt));
      }
      return td;
    });

    const tdDelta = makeEl("td", "num tabular");
    const cerDeg = toFiniteNum(mrec.cer_degradation_clean_to_0db_pp);
    const werDeg = toFiniteNum(mrec.wer_degradation_clean_to_0db_pp);
    tdDelta.appendChild(makeEl("strong", "", fmtSigned(cerDeg, 2, " pp")));
    if (werDeg !== null) {
      tdDelta.appendChild(makeEl("span", "ar-secondary", `WER ${fmtSigned(werDeg, 2, " pp")}`));
    }

    tr.append(tdModel, ...levelCells, tdDelta);
    return tr;
  });

  root.appendChild(
    buildDataTable(
      [
        "Model",
        ["Clean", "num"],
        ["20 dB", "num"],
        ["10 dB", "num"],
        ["5 dB", "num"],
        ["0 dB", "num"],
        ["Clean -> 0 dB", "num"],
      ],
      rows,
      { "data-sota-snr-table": "true" }
    )
  );

  return { rowCount: rows.length, splitsRendered: [String(snrTask.split || "snr")], dominatedCount: 0, skippedCount };
}

function renderOcrSotaSection(root, ocrTask) {
  const splits = ocrTask && typeof ocrTask.splits === "object" ? ocrTask.splits : null;
  const splitKeys = orderedKeys(splits, OCR_SPLIT_ORDER);
  if (!splitKeys.length) {
    root.appendChild(makeEl("p", "status-line", "No OCR SOTA split telemetry available."));
    return { rowCount: 0, splitsRendered: [], dominatedCount: 0, skippedCount: 0 };
  }

  const anchorKey = String(ocrTask.anchor_model || "shobdo_read_v21_int8");
  let dominatedCount = 0;
  let evaluatedExternal = 0;
  let skippedCount = 0;
  let anchorRec = null;

  for (const spKey of splitKeys) {
    const models = splits[spKey]?.models || {};
    if (!anchorRec && models[anchorKey] && !isSkippedOrError(models[anchorKey])) {
      anchorRec = models[anchorKey];
    }
    for (const [mKey, rec] of Object.entries(models)) {
      if (isSkippedOrError(rec)) {
        skippedCount += 1;
        continue;
      }
      if (!mKey.startsWith("shobdo_")) {
        evaluatedExternal += 1;
        if (rec.pareto_dominated_by_shobdo === true) dominatedCount += 1;
      }
    }
  }

  const summaryGrid = makeEl("div", "ar-summary-grid");
  summaryGrid.append(
    makeStatCard(
      anchorRec ? `${fmtFixed(anchorRec.disk_mb, 2)} MB` : "n/a",
      "keep",
      `Shobdo Read v2.1 anchor (${fmtFixed(anchorRec?.cpu_1t_ms_per_line, 1)} ms/line, ${fmtFixed(anchorRec?.page_10lines_ms, 0)} ms/page)`
    ),
    makeStatCard(
      `${splitKeys.length} Splits`,
      "",
      splitKeys.map((k) => OCR_SPLIT_LABELS[k] || k).join(" | ")
    ),
    makeStatCard(
      `${dominatedCount} / ${evaluatedExternal}`,
      "keep",
      "External OCR baselines Pareto-dominated by Shobdo"
    ),
    makeStatCard(
      `${skippedCount} Skipped`,
      skippedCount > 0 ? "discard" : "keep",
      "Gracefully reported unavailable OCR engines"
    )
  );
  root.appendChild(summaryGrid);

  let rowCount = 0;
  for (const spKey of splitKeys) {
    const rep = splits[spKey] || {};
    const models = rep.models && typeof rep.models === "object" ? rep.models : {};
    const modelKeys = orderedKeys(models, OCR_MODEL_ORDER);
    const frontierIds = new Set(Array.isArray(rep.pareto_frontier?.frontier_ids) ? rep.pareto_frontier.frontier_ids : []);
    const spAnchor = String(rep.anchor_model || anchorKey);

    const spHead = makeEl("div", "sub-heading-row");
    spHead.appendChild(makeEl("h4", "sub-heading", OCR_SPLIT_LABELS[spKey] || spKey));
    const nLines = toFiniteNum(rep.n);
    if (nLines !== null) {
      spHead.appendChild(makeEl("span", "ar-badge ar-badge-baseline", `n=${nLines} lines`));
    }
    root.appendChild(spHead);

    const rows = modelKeys.map((mKey) => {
      rowCount += 1;
      const rec = models[mKey] || {};
      const skipped = isSkippedOrError(rec);
      const isShobdo = mKey.startsWith("shobdo_");

      const tr = document.createElement("tr");
      tr.setAttribute("data-split", spKey);
      tr.setAttribute("data-model-id", mKey);
      tr.setAttribute("data-status", String(rec.status || "unknown"));
      if (mKey === spAnchor) tr.className = "highlight-row";

      const tdModel = document.createElement("td");
      tdModel.appendChild(makeEl("strong", "", fmtModelLabel(mKey, rec)));
      const metaBits = [mKey, rec.license ? String(rec.license) : null].filter(Boolean);
      tdModel.appendChild(makeEl("span", "ar-secondary mono-seq", metaBits.join(" | ")));

      const tdSize = makeEl("td", "num tabular");
      if (skipped) {
        tdSize.textContent = "n/a";
      } else {
        const sz = toFiniteNum(rec.disk_mb);
        const ratio = toFiniteNum(rec.size_ratio_vs_shobdo);
        tdSize.appendChild(makeEl("strong", "", sz !== null ? `${sz.toFixed(2)} MB` : "n/a"));
        if (!isShobdo && ratio !== null) {
          tdSize.appendChild(makeEl("span", "ar-secondary", `${ratio.toFixed(2)}x size`));
        }
      }

      const tdCer = makeEl("td", "num tabular", skipped ? "n/a" : fmtFixed(rec.cer_pct, 2, "%"));
      const tdWer = makeEl("td", "num tabular", skipped ? "n/a" : fmtFixed(rec.wer_pct, 2, "%"));

      const tdLat = makeEl("td", "num tabular");
      if (skipped) {
        tdLat.textContent = "n/a";
      } else {
        tdLat.appendChild(makeEl("strong", "", `${fmtFixed(rec.cpu_1t_ms_per_line, 1)} ms/line`));
        const pageMs = toFiniteNum(rec.page_10lines_ms);
        if (pageMs !== null) {
          tdLat.appendChild(makeEl("span", "ar-secondary", `${pageMs.toFixed(0)} ms / 10 lines`));
        }
      }

      const tdSpeedup = makeEl("td", "num tabular");
      if (skipped) {
        tdSpeedup.textContent = "n/a";
      } else if (mKey === spAnchor) {
        tdSpeedup.textContent = "1.00x (Anchor)";
      } else {
        const spd = toFiniteNum(rec.cpu_speedup_vs_shobdo);
        tdSpeedup.appendChild(makeEl("strong", "", spd !== null ? `${spd.toFixed(2)}x` : "n/a"));
      }

      const tdPareto = makeParetoStatusCell(mKey, rec, spAnchor, frontierIds);
      const tdPval = makePairedPValueCell(mKey, rec, spAnchor, "paired_vs_shobdo_read", "cer");

      tr.append(tdModel, tdSize, tdCer, tdWer, tdLat, tdSpeedup, tdPareto, tdPval);
      return tr;
    });

    root.appendChild(
      buildDataTable(
        [
          "Model",
          ["Size (MB)", "num"],
          ["CER (%)", "num"],
          ["WER (%)", "num"],
          ["1T CPU Latency", "num"],
          ["Speedup", "num"],
          "Pareto Status",
          ["Paired p-value", "num"],
        ],
        rows,
        { "data-sota-split-table": spKey }
      )
    );
  }

  return { rowCount, splitsRendered: splitKeys, dominatedCount, skippedCount };
}

function renderTtsSotaSection(root, ttsTask) {
  const models = ttsTask && typeof ttsTask.models === "object" ? ttsTask.models : null;
  const modelKeys = orderedKeys(models, TTS_MODEL_ORDER);
  if (!modelKeys.length) {
    root.appendChild(makeEl("p", "status-line", "No TTS SOTA telemetry available."));
    return { rowCount: 0, splitsRendered: [], dominatedCount: 0, skippedCount: 0 };
  }

  const anchorKey = String(ttsTask.anchor_model || "shobdo_voice_v2_pro_int8");
  const frontierIds = new Set(Array.isArray(ttsTask.pareto_frontier?.frontier_ids) ? ttsTask.pareto_frontier.frontier_ids : []);
  const anchorRec = models[anchorKey] && !isSkippedOrError(models[anchorKey]) ? models[anchorKey] : null;

  let dominatedCount = 0;
  let evaluatedExternal = 0;
  let skippedCount = 0;
  for (const [mKey, rec] of Object.entries(models)) {
    if (isSkippedOrError(rec)) {
      skippedCount += 1;
      continue;
    }
    if (!mKey.startsWith("shobdo_")) {
      evaluatedExternal += 1;
      if (rec.pareto_dominated_by_shobdo === true) dominatedCount += 1;
    }
  }

  const summaryGrid = makeEl("div", "ar-summary-grid");
  const datasetsTxt = Array.isArray(ttsTask.datasets) ? ttsTask.datasets.map(String).join(", ") : "IndicTTS + SUBAK.KO";
  summaryGrid.append(
    makeStatCard(
      anchorRec ? `${fmtFixed(anchorRec.disk_mb, 2)} MB` : "n/a",
      "keep",
      `Shobdo Voice v2 Pro (${fmtFixed(anchorRec?.cpu_1t_speed_x_rt, 1)}x RT, ${fmtFixed(anchorRec?.sample_rate_hz ? anchorRec.sample_rate_hz / 1000 : null, 0)} kHz)`
    ),
    makeStatCard(
      ttsTask.evaluator_asr ? String(ttsTask.evaluator_asr).split("/").pop() : "BanglaASR",
      "",
      `Judge ASR: ${String(ttsTask.evaluator_asr || "BanglaASR")} (n=${toFiniteNum(ttsTask.n) ?? "n/a"}, ${datasetsTxt})`
    ),
    makeStatCard(
      `${dominatedCount} / ${evaluatedExternal}`,
      "keep",
      "External TTS baselines Pareto-dominated by Shobdo"
    ),
    makeStatCard(
      `${skippedCount} Skipped`,
      skippedCount > 0 ? "discard" : "keep",
      "Apache-2.0 Shobdo Voice v2 vs eval-only baselines"
    )
  );
  root.appendChild(summaryGrid);

  const rows = modelKeys.map((mKey) => {
    const rec = models[mKey] || {};
    const skipped = isSkippedOrError(rec);
    const isShobdo = mKey.startsWith("shobdo_");

    const tr = document.createElement("tr");
    tr.setAttribute("data-model-id", mKey);
    tr.setAttribute("data-status", String(rec.status || "unknown"));
    if (mKey === anchorKey) tr.className = "highlight-row";

    const tdModel = document.createElement("td");
    tdModel.appendChild(makeEl("strong", "", fmtModelLabel(mKey, rec)));
    const sr = toFiniteNum(rec.sample_rate_hz);
    const metaBits = [
      rec.source_id ? String(rec.source_id) : null,
      sr !== null ? `${Math.round(sr / 1000)} kHz` : null,
      rec.license ? String(rec.license) : null,
    ].filter(Boolean);
    if (metaBits.length) {
      tdModel.appendChild(makeEl("span", "ar-secondary mono-seq", metaBits.join(" | ")));
    }

    const tdSize = makeEl("td", "num tabular");
    if (skipped) {
      tdSize.textContent = "n/a";
    } else {
      const sz = toFiniteNum(rec.disk_mb);
      const ratio = toFiniteNum(rec.size_ratio_vs_shobdo);
      tdSize.appendChild(makeEl("strong", "", sz !== null ? `${sz.toFixed(2)} MB` : "n/a"));
      if (!isShobdo && ratio !== null) {
        tdSize.appendChild(makeEl("span", "ar-secondary", `${ratio.toFixed(2)}x size`));
      }
    }

    const tdPer = makeEl("td", "num tabular", skipped ? "n/a" : fmtFixed(rec.per_pct, 2, "%"));

    const tdCerWer = makeEl("td", "num tabular");
    if (skipped) {
      tdCerWer.textContent = "n/a";
    } else {
      tdCerWer.appendChild(makeEl("strong", "", `${fmtFixed(rec.cer_pct, 2, "%")} CER`));
      tdCerWer.appendChild(makeEl("span", "ar-secondary", `${fmtFixed(rec.wer_pct, 2, "%")} WER`));
    }

    const tdRtf = makeEl("td", "num tabular");
    if (skipped) {
      tdRtf.textContent = "n/a";
    } else {
      tdRtf.appendChild(makeEl("strong", "", fmtFixed(rec.cpu_1t_rtf, 3)));
      const xrt = toFiniteNum(rec.cpu_1t_speed_x_rt);
      if (xrt !== null) {
        tdRtf.appendChild(makeEl("span", "ar-secondary", `${xrt.toFixed(1)}x RT`));
      }
    }

    const tdSpeedup = makeEl("td", "num tabular");
    if (skipped) {
      tdSpeedup.textContent = "n/a";
    } else if (mKey === anchorKey) {
      tdSpeedup.textContent = "1.00x (Anchor)";
    } else {
      const spd = toFiniteNum(rec.cpu_speedup_vs_shobdo);
      tdSpeedup.appendChild(makeEl("strong", "", spd !== null ? `${spd.toFixed(2)}x` : "n/a"));
    }

    const tdPareto = makeParetoStatusCell(mKey, rec, anchorKey, frontierIds);
    const tdPval = makePairedPValueCell(mKey, rec, anchorKey, "paired_vs_shobdo_pro", "per");

    tr.append(tdModel, tdSize, tdPer, tdCerWer, tdRtf, tdSpeedup, tdPareto, tdPval);
    return tr;
  });

  root.appendChild(
    buildDataTable(
      [
        "Model",
        ["Size (MB)", "num"],
        ["PER (%)", "num"],
        ["CER / WER", "num"],
        ["1T CPU RTF", "num"],
        ["Speedup", "num"],
        "Pareto Status",
        ["Paired p-value", "num"],
      ],
      rows,
      { "data-sota-tts-table": "true" }
    )
  );

  return { rowCount: rows.length, splitsRendered: ["tts"], dominatedCount, skippedCount };
}

export function renderSotaParetoTable(containerEl, sotaPayload, modality = "asr") {
  if (!containerEl) return null;
  if (!sotaPayload || typeof sotaPayload !== "object" || !sotaPayload.tasks || typeof sotaPayload.tasks !== "object") {
    return makeEmptyPanel(
      containerEl,
      "External SOTA Pareto telemetry unavailable.",
      "sota-pareto-table"
    );
  }

  const activeModality = normalizeModality(modality);
  const dryRun = isDryRunPayload(sotaPayload, activeModality);

  const root = makeEl("div", "viz-surface");
  root.setAttribute("data-deepmind-panel", "sota-pareto-table");
  root.setAttribute("data-sota-modality", activeModality);
  root.setAttribute("data-dry-run", dryRun ? "true" : "false");

  // Header + live/dry-run status tag
  const headRow = makeEl("div", "sub-heading-row");
  headRow.style.marginTop = "0";
  headRow.appendChild(makeEl("h3", "sub-heading", "Live External SOTA Head-to-Head Pareto Table"));
  const badgeRow = makeEl("div", "control-group");
  if (dryRun) {
    badgeRow.appendChild(makeEl("span", "ar-badge ar-badge-discard", "DRY-RUN PREVIEW"));
  } else {
    badgeRow.appendChild(makeEl("span", "ar-badge ar-badge-keep", "LIVE TELEMETRY"));
  }
  if (sotaPayload.experiment_id) {
    badgeRow.appendChild(makeEl("span", "ar-track-tag", String(sotaPayload.experiment_id)));
  }
  const resamples = toFiniteNum(sotaPayload.bootstrap_resamples);
  if (resamples !== null) {
    badgeRow.appendChild(makeEl("span", "ar-badge ar-badge-baseline", `${resamples}x paired bootstrap`));
  }
  headRow.appendChild(badgeRow);
  root.appendChild(headRow);

  if (dryRun) {
    root.appendChild(
      makeDryRunBanner(
        "DRY-RUN PREVIEW (SYNTHETIC)",
        "Showing dry_run schema preview (not live evaluation numbers). Live Colab measurements replace this banner automatically."
      )
    );
  }

  // Interactive modality selector tabs
  const ctrlRow = makeEl("div", "controls-row");
  ctrlRow.appendChild(makeEl("span", "status-line", "Modality:"));
  const seg = makeEl("div", "segmented");
  seg.setAttribute("role", "group");
  seg.setAttribute("aria-label", "Select SOTA benchmark modality");
  for (const modKey of SOTA_MODALITIES) {
    const btn = makeEl("button", "", MODALITY_LABELS[modKey] || modKey.toUpperCase());
    btn.setAttribute("type", "button");
    btn.setAttribute("data-sota-modality-btn", modKey);
    btn.setAttribute("aria-pressed", activeModality === modKey ? "true" : "false");
    bindClick(btn, () => renderSotaParetoTable(containerEl, sotaPayload, modKey));
    seg.appendChild(btn);
  }
  ctrlRow.appendChild(seg);
  root.appendChild(ctrlRow);

  const taskBlock = sotaPayload.tasks[activeModality];
  let resultMeta = { rowCount: 0, splitsRendered: [], dominatedCount: 0, skippedCount: 0 };
  if (!taskBlock || typeof taskBlock !== "object") {
    root.appendChild(
      makeEl("p", "status-line", `No SOTA telemetry recorded for modality "${activeModality}".`)
    );
  } else if (activeModality === "asr") {
    resultMeta = renderAsrSotaSection(root, taskBlock);
  } else if (activeModality === "snr") {
    resultMeta = renderSnrSotaSection(root, taskBlock);
  } else if (activeModality === "ocr") {
    resultMeta = renderOcrSotaSection(root, taskBlock);
  } else if (activeModality === "tts") {
    resultMeta = renderTtsSotaSection(root, taskBlock);
  }

  mountChildren(containerEl, [root]);

  return {
    modality: activeModality,
    dryRun,
    ...resultMeta,
  };
}
