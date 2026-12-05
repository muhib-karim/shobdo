/**
 * Shobdo Studio UI controller: Voice synthesis (Full & Pruned Lite) + waveform,
 * Sense 4-mode streaming + live Voice chaining, instant Phonology Lab,
 * A/B audio listening deck, live metric ledger, and Browser Cache Manager.
 * License: Apache-2.0
 */

import { traceText } from "./phonology.js";
import { ShobdoVoiceEngine, encodeWavBlob, inspectModelCache, clearModelCache } from "./onnx_voice.js";
import { ShobdoSenseEngine } from "./onnx_sense.js";

const VOICE_PRESETS = [
  "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
  "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই চলছে শব্দ।",
  "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।",
  "বিজ্ঞান ও স্বাধীন দেশের মানুষ, ক্ষমা ও শিক্ষা, দুঃখ, ব্রাহ্মণ ও পদ্মা।",
  "২০২৬ সালে অতি সুন্দর নদী, মধু, কবি ও ছবি। কেন এখন এক মন?",
  "শান্তি, শিক্ষা, শাসন, শেষ, শিশু, শস্য ও স্বাধীন দেশের মানুষ।",
];

const SENSE_PRESETS = {
  "<bn>": [
    { label: "Everyday song lyric", text: "ami banglay gan gai, ami banglar gan gai" },
    { label: "Daily planning", text: "aj sokale barite onek kaj ache, tai bikale dekha korbo" },
    { label: "Weather and travel", text: "bristir karone rastay khub jam chilo" },
  ],
  "<mix>": [
    { label: "Office meeting (Rambler mixed)", text: "kal amar office e meeting ache" },
    { label: "Project deadline", text: "tumi report ta email kore confirm koro" },
    { label: "Tech troubleshooting", text: "amar laptop e internet kaj korche na" },
  ],
  "<dialect>": [
    { label: "Sylheti (Bangla script)", text: "তোর নাম কিতা?" },
    { label: "Sylheti (Banglish)", text: "afne kila asoin?" },
    { label: "Chittagonian (Bangla script)", text: "তুই হডে যর?" },
    { label: "Noakhalia (Bangla script)", text: "তুই কেমন আছস রে?" },
    { label: "Barishali (Bangla script)", text: "মুই ভাত খামু না।" },
  ],
  "<fix>": [
    { label: "Homophone and split suffix", text: "আমি আজ সকালে বারি যাব কাল কে।" },
    { label: "Conjunct and spelling drift", text: "বিগ্যান ও সাধিন দেসের মানুস ধন্নবাদ।" },
    { label: "Nasal and flap repair", text: "গারি থেকে নেমে দারিয়ে চাদ দেখছি।" },
  ],
};

const ALL_SAMPLES = [
  { file: "01_tagore_female.wav", group: ["gan"], title: "Tagore verse (Female, Spectral + Polish)", text: "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।" },
  { file: "06_v02_gan_tagore_female.wav", group: ["gan", "lite"], title: "Tagore verse (Female, Adversarial GAN + Polish)", text: "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।" },
  { file: "08_lite_tagore_female.wav", group: ["lite"], optional: true, title: "Tagore verse (Female, Pruned Lite 3.79M)", text: "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।" },
  { file: "02_everyday_male.wav", group: ["gan"], title: "Everyday Bangla (Male, Spectral + Polish)", text: "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।" },
  { file: "07_v02_gan_everyday_male.wav", group: ["gan", "lite"], title: "Everyday Bangla (Male, Adversarial GAN + Polish)", text: "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।" },
  { file: "09_lite_everyday_male.wav", group: ["lite"], optional: true, title: "Everyday Bangla (Male, Pruned Lite 3.79M)", text: "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।" },
  { file: "04_polish_before.wav", group: ["polish"], title: "Before Bangla DSP Polish (Raw)", text: "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।" },
  { file: "05_polish_after.wav", group: ["polish"], title: "After Bangla DSP Polish (Polished)", text: "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।" },
  { file: "03_minimal_pairs_female.wav", group: ["gan"], title: "Minimal pairs: বাড়ি/বারি, কাঁটা/কাটা (Female)", text: "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।" },
  { file: "10_conjuncts_female.wav", group: ["gan"], optional: true, title: "Conjuncts and phalas (Female, Adversarial GAN)", text: "বিজ্ঞান, ক্ষমা, শিক্ষা, পদ্মা, দুঃখ ও ব্রাহ্মণ শব্দগুলোতে বাংলার ফলা ও স্বরসঙ্গতি স্পষ্ট।" },
];

const voiceEngine = new ShobdoVoiceEngine("./models");
const senseEngine = new ShobdoSenseEngine("./models");

let currentVoice = "female";
let currentSenseMode = "<bn>";
let currentSampleFilter = "all";
let currentAudioUrl = null;
let lastSenseBangla = "";
let availableSamples = ALL_SAMPLES.filter((s) => !s.optional);

// --- Scroll-aware clean header separation ---
const headerEl = document.getElementById("site-header");
function updateHeaderScroll() {
  if (!headerEl) return;
  headerEl.classList.toggle("scrolled", window.scrollY > 18);
}
window.addEventListener("scroll", updateHeaderScroll, { passive: true });
updateHeaderScroll();

// --- Studio tabs ---
function selectTab(tabName) {
  for (const btn of document.querySelectorAll(".studio-tab[data-tab]")) {
    btn.setAttribute("aria-selected", btn.dataset.tab === tabName ? "true" : "false");
  }
  for (const panel of document.querySelectorAll(".studio-panel")) {
    panel.classList.toggle("active", panel.id === `panel-${tabName}`);
  }
  if (tabName === "phonology") renderPhonologyLab();
}

for (const el of document.querySelectorAll("[data-tab]")) {
  el.addEventListener("click", (e) => {
    e.preventDefault();
    selectTab(el.dataset.tab);
    history.replaceState(null, "", `#${el.dataset.tab}`);
  });
}

// --- Waveform renderer (Bengal indigo baseline + vermilion envelope) ---
function drawWaveform(canvas, pcm) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#f8f9fa";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "#dce2ea";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) return;
  const step = Math.max(1, Math.floor(pcm.length / w));
  ctx.fillStyle = "#c81d25";
  const mid = h / 2;
  for (let x = 0; x < w; x++) {
    let min = 0;
    let max = 0;
    const start = x * step;
    const end = Math.min(pcm.length, start + step);
    for (let i = start; i < end; i++) {
      const v = pcm[i];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const y1 = mid - max * (mid - 8);
    const y2 = mid - min * (mid - 8);
    ctx.fillRect(x, y1, 1, Math.max(1, y2 - y1));
  }
}

// --- Voice Workbench ---
const voiceInput = document.getElementById("voice-input");
const voiceVariant = document.getElementById("voice-variant");
const optVoiceLite = document.getElementById("opt-voice-lite");
const voicePreset = document.getElementById("voice-preset");
const voiceSpeed = document.getElementById("voice-speed");
const voiceSpeedVal = document.getElementById("voice-speed-val");
const voiceSpeakBtn = document.getElementById("voice-speak-btn");
const voiceStatus = document.getElementById("voice-status");
const voiceProgressWrap = document.getElementById("voice-progress-wrap");
const voiceProgressFill = document.getElementById("voice-progress-fill");
const voiceStage = document.getElementById("voice-stage");
const voiceCanvas = document.getElementById("voice-canvas");
const voiceAudio = document.getElementById("voice-audio");
const voiceDownload = document.getElementById("voice-download");

for (const btn of document.querySelectorAll("[data-voice]")) {
  btn.addEventListener("click", () => {
    currentVoice = btn.dataset.voice;
    for (const b of document.querySelectorAll("[data-voice]")) {
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    }
  });
}

voiceSpeed.addEventListener("input", () => {
  voiceSpeedVal.textContent = `${Number(voiceSpeed.value).toFixed(2)}×`;
});

voicePreset.addEventListener("change", () => {
  const idx = Number(voicePreset.value);
  if (VOICE_PRESETS[idx]) voiceInput.value = VOICE_PRESETS[idx];
});

document.getElementById("voice-inspect-link").addEventListener("click", () => {
  document.getElementById("phono-input").value = voiceInput.value;
  selectTab("phonology");
});

voiceSpeakBtn.addEventListener("click", async () => {
  const text = voiceInput.value.trim();
  if (!text) return;
  voiceSpeakBtn.disabled = true;
  voiceStatus.className = "status-line";
  voiceProgressWrap.hidden = false;
  voiceProgressFill.style.width = "8%";
  try {
    const res = await voiceEngine.synthesize(
      text,
      { voice: currentVoice, speed: Number(voiceSpeed.value), variant: voiceVariant.value },
      (pct, msg) => {
        voiceProgressFill.style.width = `${Math.max(6, Math.min(100, pct))}%`;
        voiceStatus.textContent = msg;
      }
    );
    const blob = encodeWavBlob(res.pcm, res.sampleRate);
    if (currentAudioUrl) URL.revokeObjectURL(currentAudioUrl);
    currentAudioUrl = URL.createObjectURL(blob);
    voiceAudio.src = currentAudioUrl;
    voiceDownload.href = currentAudioUrl;
    voiceStage.hidden = false;
    drawWaveform(voiceCanvas, res.pcm);
    voiceStatus.className = "status-line ready";
    voiceStatus.textContent = `Synthesized ${res.audioSec.toFixed(2)}s audio in ${Math.round(res.wallMs)} ms (${res.rtf.toFixed(1)}× real-time on local CPU)`;
    voiceAudio.play().catch(() => {});
    refreshCacheStatus();
  } catch (err) {
    voiceStatus.className = "status-line error";
    voiceStatus.textContent = err.message || String(err);
  } finally {
    voiceSpeakBtn.disabled = false;
    setTimeout(() => { voiceProgressWrap.hidden = true; }, 500);
  }
});

// --- Sense Workbench ---
const senseInput = document.getElementById("sense-input");
const sensePreset = document.getElementById("sense-preset");
const senseRunBtn = document.getElementById("sense-run-btn");
const senseStatus = document.getElementById("sense-status");
const senseProgressWrap = document.getElementById("sense-progress-wrap");
const senseProgressFill = document.getElementById("sense-progress-fill");
const senseResultMain = document.getElementById("sense-result-main");
const senseResultGloss = document.getElementById("sense-result-gloss");
const senseMetrics = document.getElementById("sense-metrics");
const senseSpeakBtn = document.getElementById("sense-speak-btn");

function populateSensePresets(mode) {
  const list = SENSE_PRESETS[mode] || [];
  sensePreset.innerHTML = "";
  list.forEach((item, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = item.label;
    sensePreset.appendChild(opt);
  });
  if (list[0]) senseInput.value = list[0].text;
  senseInput.classList.toggle("latin-mode", mode === "<bn>" || mode === "<mix>");
}

for (const btn of document.querySelectorAll("[data-sense-mode]")) {
  btn.addEventListener("click", () => {
    currentSenseMode = btn.dataset.senseMode;
    for (const b of document.querySelectorAll("[data-sense-mode]")) {
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    }
    populateSensePresets(currentSenseMode);
  });
}

sensePreset.addEventListener("change", () => {
  const item = (SENSE_PRESETS[currentSenseMode] || [])[Number(sensePreset.value)];
  if (item) senseInput.value = item.text;
});

function formatSenseOutput(raw, mode) {
  if (mode === "<dialect>") {
    const m = raw.match(/^\[([^\]]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$/);
    if (m) {
      const [, region, stdBn, gloss] = m;
      return {
        main: stdBn.trim(),
        gloss: `Detected region: ${region}${gloss ? ` · English gloss: ${gloss.trim()}` : ""}`,
        speakable: stdBn.trim(),
      };
    }
  }
  return { main: raw, gloss: "", speakable: raw };
}

senseRunBtn.addEventListener("click", async () => {
  const text = senseInput.value.trim();
  if (!text) return;
  senseRunBtn.disabled = true;
  senseSpeakBtn.hidden = true;
  senseStatus.className = "status-line";
  senseProgressWrap.hidden = false;
  senseProgressFill.style.width = "6%";
  senseResultMain.textContent = "Computing locally...";
  senseResultGloss.hidden = true;
  senseMetrics.textContent = "";

  try {
    const res = await senseEngine.run(text, currentSenseMode, {
      onProgress: (pct, msg) => {
        senseProgressFill.style.width = `${Math.max(5, Math.min(100, pct))}%`;
        senseStatus.textContent = msg;
      },
      onToken: (partial) => {
        const f = formatSenseOutput(partial, currentSenseMode);
        senseResultMain.textContent = f.main || partial;
        if (f.gloss) {
          senseResultGloss.textContent = f.gloss;
          senseResultGloss.hidden = false;
        }
      },
    });
    const f = formatSenseOutput(res.output, currentSenseMode);
    senseResultMain.textContent = f.main || "(empty output)";
    if (f.gloss) {
      senseResultGloss.textContent = f.gloss;
      senseResultGloss.hidden = false;
    }
    lastSenseBangla = f.speakable;
    senseSpeakBtn.hidden = !/[\u0980-\u09ff]/.test(lastSenseBangla);
    senseMetrics.textContent = `${res.tokens} tokens in ${Math.round(res.totalMs)} ms (encode ${Math.round(res.encodeMs)} ms · ${res.tokensPerSec.toFixed(1)} tok/s on CPU)`;
    senseStatus.className = "status-line ready";
    senseStatus.textContent = "Computed locally via split INT8 ONNX WASM";
    refreshCacheStatus();
  } catch (err) {
    senseStatus.className = "status-line error";
    senseStatus.textContent = err.message || String(err);
  } finally {
    senseRunBtn.disabled = false;
    setTimeout(() => { senseProgressWrap.hidden = true; }, 500);
  }
});

senseSpeakBtn.addEventListener("click", () => {
  if (!lastSenseBangla) return;
  voiceInput.value = lastSenseBangla;
  selectTab("voice");
  document.getElementById("studio").scrollIntoView({ behavior: "smooth" });
  voiceSpeakBtn.click();
});

// --- Instant Zero-Download Phonology Lab ---
const phonoInput = document.getElementById("phono-input");
const phonoTbody = document.getElementById("phono-tbody");
const phonoSummary = document.getElementById("phono-summary");

function renderPhonologyLab() {
  const text = phonoInput.value.trim();
  phonoTbody.innerHTML = "";
  if (!text) {
    phonoSummary.textContent = "";
    return;
  }
  try {
    const tr = traceText(text);
    const changed = tr.words.filter((w) => w.changed).length;
    phonoSummary.textContent = `${tr.words.length} words analyzed · ${changed} modified by Bengali phonological rules (${tr.symbols.length} total tokens)`;
    for (const w of tr.words) {
      const row = document.createElement("tr");
      const tdW = document.createElement("td");
      tdW.className = "bn";
      tdW.textContent = w.word;

      const tdN = document.createElement("td");
      tdN.className = "mono-seq";
      tdN.textContent = w.naive.join(" ");

      const tdP = document.createElement("td");
      tdP.className = w.changed ? "mono-seq changed" : "mono-seq";
      tdP.textContent = w.phonological.join(" ");

      const tdR = document.createElement("td");
      tdR.textContent = w.rules.length
        ? w.rules.map((r) => r.detail).join("; ")
        : (w.changed ? "Phonological refinement" : "Direct reading");

      row.append(tdW, tdN, tdP, tdR);
      phonoTbody.appendChild(row);
    }
  } catch (err) {
    phonoSummary.textContent = err.message || String(err);
  }
}

phonoInput.addEventListener("input", renderPhonologyLab);
document.getElementById("phono-speak-btn").addEventListener("click", () => {
  voiceInput.value = phonoInput.value;
  selectTab("voice");
});

// --- Audio Sample Deck ---
function renderSampleGrid() {
  const grid = document.getElementById("voice-samples-grid");
  grid.innerHTML = "";
  const shown = currentSampleFilter === "all"
    ? availableSamples
    : availableSamples.filter((s) => s.group.includes(currentSampleFilter));
  for (const s of shown) {
    const div = document.createElement("div");
    div.className = "sample-item";
    div.innerHTML = `<h3>${s.title}</h3><p class="sample-text" lang="bn">${s.text}</p><audio controls preload="none" src="./assets/samples/${s.file}"></audio>`;
    grid.appendChild(div);
  }
}

for (const btn of document.querySelectorAll("[data-sample-filter]")) {
  btn.addEventListener("click", () => {
    currentSampleFilter = btn.dataset.sampleFilter;
    for (const b of document.querySelectorAll("[data-sample-filter]")) {
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    }
    renderSampleGrid();
  });
}

async function detectOptionalAssets() {
  const hasLite = await voiceEngine.hasVariant("lite");
  if (hasLite && optVoiceLite) {
    optVoiceLite.disabled = false;
  }
  const optionalChecks = await Promise.all(
    ALL_SAMPLES.filter((s) => s.optional).map(async (s) => {
      try {
        const r = await fetch(`./assets/samples/${s.file}`, { method: "HEAD" });
        return r.ok ? s : null;
      } catch (_) {
        return null;
      }
    })
  );
  const presentOptional = new Set(optionalChecks.filter(Boolean).map((s) => s.file));
  availableSamples = ALL_SAMPLES.filter((s) => !s.optional || presentOptional.has(s.file));
  renderSampleGrid();
}

// --- Editorial Live Metric Ledger ---
async function loadHomeLedger() {
  try {
    const resp = await fetch("./assets/metrics.json");
    if (!resp.ok) return;
    const data = await resp.json();
    const v = data.voice || {};
    const s = data.sense || {};
    const asr = v.asr_eval || {};
    const bestV = (asr.shobdo_v02_gan_polish || asr.shobdo_v01_polish || {}).overall;
    const humanV = (asr.human_recordings || {}).overall;

    if (bestV) {
      document.getElementById("ledger-voice-per").textContent = `${bestV.per_pct}% PER`;
      document.getElementById("ledger-voice-per-lbl").textContent = humanV
        ? `Unseen test set (${bestV.n_sentences} sentences vs ${humanV.per_pct}% human ref)`
        : `Unseen IndicTTS test set (${bestV.n_sentences} sentences)`;
    }
    if (v.onnx_export) {
      const liteStr = v.onnx_export_lite ? ` · Lite ${v.onnx_export_lite.cpu_1t_realtime_factor}×` : "";
      document.getElementById("ledger-voice-speed").textContent = `${v.onnx_export.cpu_1t_realtime_factor}× RT`;
      document.getElementById("ledger-voice-speed-lbl").textContent = `1-thread CPU (${v.onnx_export.size_mb} MB ONNX${liteStr})`;
    }
    if (s.onnx_export) {
      document.getElementById("ledger-sense-size").textContent = `${s.onnx_export.total_mb} MB`;
      document.getElementById("ledger-sense-size-lbl").textContent = `Split INT8 ONNX (${s.onnx_export.cpu_1t_tokens_per_sec} tok/s on 1 CPU thread)`;
    }
    const vash = (s.benchmarks || {}).vashantor_dialect_bn;
    if (vash) {
      document.getElementById("ledger-sense-vash").textContent = `${vash.region_acc_pct}% ID`;
      document.getElementById("ledger-sense-vash-lbl").textContent = `Vashantor 5-region dialects (${vash.cer_pct}% CER, ${vash.bleu} BLEU)`;
    }
  } catch (_) {}
}

// --- Browser Cache Manager ---
const cacheSummaryEl = document.getElementById("cache-summary");
const cacheClearBtn = document.getElementById("cache-clear-btn");

async function refreshCacheStatus() {
  const st = await inspectModelCache();
  if (!st.supported) {
    cacheSummaryEl.textContent = "Browser Cache API unavailable in this context (private window). Models run in memory.";
    cacheClearBtn.hidden = true;
    return;
  }
  if (!st.entries.length) {
    cacheSummaryEl.textContent = "0 MB cached locally. Run Voice or Sense above to cache weights once in your browser.";
    cacheClearBtn.hidden = true;
    return;
  }
  const mb = (st.totalBytes / 1e6).toFixed(1);
  cacheSummaryEl.textContent = `${st.entries.length} model file${st.entries.length > 1 ? "s" : ""} cached locally (${mb} MB total): ${st.entries.map((e) => e.name).join(", ")}`;
  cacheClearBtn.hidden = false;
}

cacheClearBtn.addEventListener("click", async () => {
  await clearModelCache();
  await refreshCacheStatus();
});

populateSensePresets("<bn>");
renderPhonologyLab();
renderSampleGrid();
detectOptionalAssets();
loadHomeLedger();
refreshCacheStatus();

const hashTab = location.hash.replace("#", "");
if (["voice", "sense", "phonology"].includes(hashTab)) {
  selectTab(hashTab);
}
