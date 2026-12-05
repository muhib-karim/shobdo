/**
 * Shobdo Studio UI controller: Voice synthesis + waveform, Sense streaming, live Phonology Lab,
 * and dynamic Report renderer reading committed results/metrics.json.
 * License: Apache-2.0
 */

import { traceText } from "./phonology.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "./onnx_voice.js";
import { ShobdoSenseEngine } from "./onnx_sense.js";

const VOICE_PRESETS = [
  "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
  "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই চলছে শব্দ।",
  "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।",
  "বিজ্ঞান ও স্বাধীন দেশের মানুষ, ক্ষমা ও শিক্ষা, দুঃখ, ব্রাহ্মণ ও পদ্মা।",
  "২০২৬ সালে অতি সুন্দর নদী, মধু, কবি ও ছবি। কেন এখন এক মন?",
];

const SENSE_PRESETS = {
  "<bn>": [
    { label: "Everyday song lyric", text: "ami banglay gan gai, ami banglar gan gai" },
    { label: "Daily planning", text: "aj sokale barite onek kaj ache, tai bikale dekha korbo" },
    { label: "Weather & travel", text: "bristir karone rastay khub jam chilo" },
  ],
  "<mix>": [
    { label: "Office meeting (Rambler Mixed)", text: "kal amar office e meeting ache" },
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
    { label: "Homophone + split suffix", text: "আমি আজ সকালে বারি যাব কাল কে।" },
    { label: "Conjunct & spelling drift", text: "বিগ্যান ও সাধিন দেসের মানুস ধন্নবাদ।" },
    { label: "Nasal & flap repair", text: "গারি থেকে নেমে দারিয়ে চাদ দেখছি।" },
  ],
};

const voiceEngine = new ShobdoVoiceEngine("./models");
const senseEngine = new ShobdoSenseEngine("./models");

let currentVoice = "female";
let currentSenseMode = "<bn>";
let currentAudioUrl = null;
let lastSenseBangla = "";

// --- Navigation tabs ---
function selectTab(tabName) {
  for (const btn of document.querySelectorAll(".nav-tab[data-tab]")) {
    const active = btn.dataset.tab === tabName;
    btn.setAttribute("aria-selected", active ? "true" : "false");
  }
  for (const panel of document.querySelectorAll(".panel")) {
    panel.classList.toggle("active", panel.id === `panel-${tabName}`);
  }
  if (tabName === "phonology") renderPhonologyLab();
}

for (const el of document.querySelectorAll("[data-tab], [data-tab-link]")) {
  el.addEventListener("click", (e) => {
    const target = el.dataset.tab || el.dataset.tabLink;
    if (!target) return;
    e.preventDefault();
    selectTab(target);
    history.replaceState(null, "", `#${target}`);
  });
}

// --- Waveform renderer ---
function drawWaveform(canvas, pcm) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#f7f5ef";
  ctx.fillRect(0, 0, w, h);

  // Center baseline
  ctx.strokeStyle = "#d8d1c4";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!pcm || !pcm.length) return;
  const step = Math.max(1, Math.floor(pcm.length / w));
  ctx.fillStyle = "#b62e2c";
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
const voicePreset = document.getElementById("voice-preset");
const voiceSpeed = document.getElementById("voice-speed");
const voiceSpeedVal = document.getElementById("voice-speed-val");
const voiceSpeakBtn = document.getElementById("voice-speak-btn");
const voiceStatus = document.getElementById("voice-status");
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
  try {
    const res = await voiceEngine.synthesize(
      text,
      { voice: currentVoice, speed: Number(voiceSpeed.value) },
      (_pct, msg) => { voiceStatus.textContent = msg; }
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
  } catch (err) {
    voiceStatus.className = "status-line error";
    voiceStatus.textContent = err.message || String(err);
  } finally {
    voiceSpeakBtn.disabled = false;
  }
});

// --- Sense Workbench ---
const senseInput = document.getElementById("sense-input");
const sensePreset = document.getElementById("sense-preset");
const senseRunBtn = document.getElementById("sense-run-btn");
const senseStatus = document.getElementById("sense-status");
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
      return { main: stdBn.trim(), gloss: `Detected region: ${region}${gloss ? ` · English gloss: ${gloss.trim()}` : ""}`, speakable: stdBn.trim() };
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
  senseResultMain.textContent = "Thinking locally…";
  senseResultGloss.hidden = true;
  senseMetrics.textContent = "";

  try {
    const res = await senseEngine.run(text, currentSenseMode, {
      onProgress: (_pct, msg) => { senseStatus.textContent = msg; },
      onToken: (partial) => {
        const f = formatSenseOutput(partial, currentSenseMode);
        senseResultMain.textContent = f.main || partial;
        if (f.gloss) { senseResultGloss.textContent = f.gloss; senseResultGloss.hidden = false; }
      },
    });
    const f = formatSenseOutput(res.output, currentSenseMode);
    senseResultMain.textContent = f.main || "(empty output)";
    if (f.gloss) { senseResultGloss.textContent = f.gloss; senseResultGloss.hidden = false; }
    lastSenseBangla = f.speakable;
    senseSpeakBtn.hidden = !/[\u0980-\u09ff]/.test(lastSenseBangla);
    senseMetrics.textContent = `${res.tokens} tokens in ${Math.round(res.totalMs)} ms (encode ${Math.round(res.encodeMs)} ms · ${res.tokensPerSec.toFixed(1)} tok/s on local CPU)`;
    senseStatus.className = "status-line ready";
    senseStatus.textContent = "Computed locally via INT8 ONNX WASM";
  } catch (err) {
    senseStatus.className = "status-line error";
    senseStatus.textContent = err.message || String(err);
  } finally {
    senseRunBtn.disabled = false;
  }
});

senseSpeakBtn.addEventListener("click", () => {
  if (!lastSenseBangla) return;
  voiceInput.value = lastSenseBangla;
  selectTab("voice");
  voiceSpeakBtn.click();
});

// --- Instant Phonology Lab ---
const phonoInput = document.getElementById("phono-input");
const phonoTbody = document.getElementById("phono-tbody");
const phonoSummary = document.getElementById("phono-summary");

function renderPhonologyLab() {
  const text = phonoInput.value.trim();
  phonoTbody.innerHTML = "";
  if (!text) { phonoSummary.textContent = ""; return; }
  try {
    const tr = traceText(text);
    const changed = tr.words.filter((w) => w.changed).length;
    phonoSummary.textContent = `${tr.words.length} words analyzed · ${changed} modified by Bengali phonological rules (${tr.symbols.length} total tokens)`;
    for (const w of tr.words) {
      const row = document.createElement("tr");
      const tdW = document.createElement("td");
      tdW.className = "bn";
      tdW.style.fontSize = "1.1rem";
      tdW.textContent = w.word;

      const tdN = document.createElement("td");
      tdN.className = "mono-seq";
      tdN.textContent = w.naive.join(" ");

      const tdP = document.createElement("td");
      tdP.className = w.changed ? "mono-seq changed" : "mono-seq";
      tdP.textContent = w.phonological.join(" ");

      const tdR = document.createElement("td");
      tdR.className = "rule-detail";
      tdR.textContent = w.rules.length ? w.rules.map((r) => r.detail).join("; ") : (w.changed ? "Phonological refinement" : "Direct reading");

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

// --- Samples + Committed Benchmark Report ---
const SAMPLE_MANIFEST = [
  { file: "01_tagore_female.wav", title: "Tagore verse (Female, v0.1 Spectral + Polish)", text: "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।" },
  { file: "06_v02_gan_tagore_female.wav", title: "Tagore verse (Female, v0.2 Adversarial GAN + Polish)", text: "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।" },
  { file: "02_everyday_male.wav", title: "Everyday Bangla (Male, v0.1 Spectral + Polish)", text: "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।" },
  { file: "07_v02_gan_everyday_male.wav", title: "Everyday Bangla (Male, v0.2 Adversarial GAN + Polish)", text: "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।" },
  { file: "03_minimal_pairs_female.wav", title: "Minimal pairs (Female, Polished)", text: "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।" },
  { file: "04_polish_before.wav", title: "Before Bangla DSP Polish (Raw v0.1)", text: "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।" },
  { file: "05_polish_after.wav", title: "After Bangla DSP Polish (v0.1)", text: "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।" },
];

function renderSampleGrid() {
  const grid = document.getElementById("voice-samples-grid");
  grid.innerHTML = "";
  for (const s of SAMPLE_MANIFEST) {
    const div = document.createElement("div");
    div.className = "sample-row";
    div.innerHTML = `<h3>${s.title}</h3><div class="bn" lang="bn">${s.text}</div><audio controls preload="none" src="./assets/samples/${s.file}"></audio>`;
    grid.appendChild(div);
  }
}

async function loadReport() {
  const box = document.getElementById("report-container");
  try {
    const resp = await fetch("./assets/metrics.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    const v = data.voice || {};
    const s = data.sense || {};

    let voiceRows = "";
    const labels = [
      ["human_recordings", "Human studio recordings (IndicTTS Bengali reference)"],
      ["step0_transplant", "Step 0: English→Bangla articulatory transplant (0 steps)"],
      ["ablation_naive_3k", "Ablation: Literal grapheme front-end (3k steps)"],
      ["ablation_plain_3k", "Ablation: Plain English copy start (3k steps)"],
      ["shobdo_v01_raw", "Shobdo Voice v0.1 raw (10k steps, no Polish)"],
      ["shobdo_v01_polish", "Shobdo Voice v0.1 + Bangla Polish"],
      ["shobdo_v02_gan_raw", "Shobdo Voice v0.2 Adversarial GAN raw (20k steps)"],
      ["shobdo_v02_gan_polish", "Shobdo Voice v0.2 Adversarial GAN + Bangla Polish"],
    ];
    for (const [k, label] of labels) {
      const m = v.asr_eval?.[k]?.overall;
      if (!m) continue;
      const ca = m.contrast_accuracy_pct || {};
      voiceRows += `<tr><td>${label}</td><td>${m.per_pct}%</td><td>${m.cer_pct}%</td><td>${m.wer_pct}%</td><td>${ca.retroflex_flap ?? "n/a"}%</td><td>${ca.retroflex_t ?? "n/a"}%</td></tr>`;
    }

    const sb = s.benchmarks || {};
    const vashBn = sb.vashantor_dialect_bn || {};
    let regionRows = "";
    const pubBanglaT5 = { Chittagong: "20.4% / 33.9% / 44.0", Noakhali: "18.6% / 32.1% / 47.4", Sylhet: "17.2% / 28.0% / 51.1", Barishal: "15.0% / 24.6% / 53.5", Mymensingh: "8.2% / 15.5% / 69.1" };
    for (const [reg, m] of Object.entries(vashBn.by_region || {})) {
      regionRows += `<tr><td>${reg}</td><td>${m.cer_pct}%</td><td>${m.wer_pct}%</td><td>${m.bleu}</td><td>${m.region_acc_pct}%</td><td>${pubBanglaT5[reg] || "n/a"}</td></tr>`;
    }

    const lp = v.interpretability?.lesion_paradox;
    const lesionHtml = lp ? `
      <h3>Mechanistic Interpretability: Acoustic Attention Paradox (<a href="./inside.html">open Inside X-Ray Lab</a>)</h3>
      <div class="phonology-table-wrap"><table class="data-table">
        <thead><tr><th>Sublayer Intervention (${lp.n_sentences} held-out Bengali sentences)</th><th>PER</th><th>CER</th><th>WER</th></tr></thead>
        <tbody>
          <tr><td>Full published v0.2 GAN (all 11 blocks active)</td><td><strong>${lp.full_v02?.per_pct}%</strong></td><td>${lp.full_v02?.cer_pct}%</td><td>${lp.full_v02?.wer_pct}%</td></tr>
          <tr><td>Mute ALL 5 Acoustic self-attentions (${v.interpretability?.acoustic_attention_pct ?? "16.4"}% weights OFF)</td><td><strong>${lp.mute_all_5_acoustic_attentions?.per_pct}%</strong></td><td>${lp.mute_all_5_acoustic_attentions?.cer_pct}%</td><td>${lp.mute_all_5_acoustic_attentions?.wer_pct}%</td></tr>
          <tr><td>Mute Acoustic blocks 1 to 3 Conv+FFN (contrast control)</td><td><strong>${lp.mute_acoustic_1_to_3_conv_ffn?.per_pct}%</strong></td><td>${lp.mute_acoustic_1_to_3_conv_ffn?.cer_pct}%</td><td>${lp.mute_acoustic_1_to_3_conv_ffn?.wer_pct}%</td></tr>
        </tbody>
      </table></div>` : "";

    const reval = data.rambler_eval;
    const ramblerHtml = reval ? `
      <h3>Zero-Shot Out-of-Domain Dictation Transfer (Rambler-Bangla, ${reval.n} utterances)</h3>
      <p>Evaluated strictly zero-shot on <code>${reval.dataset}</code>: raw noisy CER <strong>${reval.before_cer_pct}%</strong> (WER ${reval.before_wer_pct}%) -> Shobdo Sense <code>&lt;fix&gt;</code> CER <strong>${reval.after_cer_pct}%</strong>, WER <strong>${reval.after_wer_pct}%</strong>, chrF++ <strong>${reval.after_chrf2}</strong>.</p>` : "";

    box.innerHTML = `
      <h2>Shobdo Voice: Bangla Phonology &amp; Articulatory Ablations</h2>
      <p>Trained on <code>SPRINGLab/IndicTTS_Bengali</code> (CC-BY-4.0, 15.06 h studio male + female) starting from <code>n4ze3m/tiny-voca</code> (4.53M params, Apache-2.0). Evaluated on ${v.asr_eval?.human_recordings?.overall?.n_sentences ?? "held-out"} unseen sentences with an independent Bengali Whisper ASR judge (<code>bangla-speech-processing/BanglaASR</code>). Browser ONNX size: <strong>${v.onnx_export?.size_mb ?? "n/a"} MB</strong>, measured at <strong>${v.onnx_export?.cpu_1t_realtime_factor ?? "n/a"}× real-time</strong> on 1 CPU thread.</p>
      <div class="phonology-table-wrap"><table class="data-table">
        <thead><tr><th>Model / Ablation</th><th>PER</th><th>CER</th><th>WER</th><th>ড় flap acc.</th><th>ট retroflex acc.</th></tr></thead>
        <tbody>${voiceRows}</tbody>
      </table></div>
      ${lesionHtml}

      <h2>Shobdo Sense: Multi-Task Benchmarks (${s.onnx_export?.total_mb ?? "39"} MB INT8 ONNX)</h2>
      <p>Architecture: 3×4 looped character + 20-dim Bangla-Latin articulatory encoder paired with an 8-layer KV-cached <code>google/flan-t5-small</code> decoder (${s.params ? (s.params / 1e6).toFixed(2) + "M" : "n/a"} params, 3-point SWA cosine-tail soup, ${s.onnx_export?.cpu_1t_tokens_per_sec ?? "n/a"} tok/s on 1 CPU thread).</p>
      <div class="phonology-table-wrap"><table class="data-table">
        <thead><tr><th>Held-out Benchmark</th><th>Items</th><th>CER</th><th>WER</th><th>chrF++</th><th>Task metric</th></tr></thead>
        <tbody>
          ${sb.banglatlit_bn ? `<tr><td>BanglaTLit official test (&lt;bn&gt;)</td><td>${sb.banglatlit_bn.n}</td><td>${sb.banglatlit_bn.cer_pct}%</td><td>${sb.banglatlit_bn.wer_pct}%</td><td>${sb.banglatlit_bn.chrf2}</td><td>Exact: ${sb.banglatlit_bn.exact_pct}%</td></tr>` : ""}
          ${sb.aksharantar_bn ? `<tr><td>Aksharantar held-out (&lt;bn&gt;)</td><td>${sb.aksharantar_bn.n}</td><td>${sb.aksharantar_bn.cer_pct}%</td><td>${sb.aksharantar_bn.wer_pct}%</td><td>${sb.aksharantar_bn.chrf2}</td><td>Exact: ${sb.aksharantar_bn.exact_pct}%</td></tr>` : ""}
          ${sb.code_mix ? `<tr><td>Code-Mixed BN+EN (&lt;mix&gt;)</td><td>${sb.code_mix.n}</td><td>${sb.code_mix.cer_pct}%</td><td>${sb.code_mix.wer_pct}%</td><td>${sb.code_mix.chrf2}</td><td>EN preserved: ${sb.code_mix.english_preservation_pct}%</td></tr>` : ""}
          ${sb.asr_fix ? `<tr><td>ASR / Spelling Repair (&lt;fix&gt;)</td><td>${sb.asr_fix.n}</td><td>${sb.asr_fix.cer_pct}% (from ${sb.asr_fix.cer_before_repair_pct}%)</td><td>${sb.asr_fix.wer_pct}%</td><td>${sb.asr_fix.chrf2}</td><td>Exact: ${sb.asr_fix.exact_pct}%</td></tr>` : ""}
          ${vashBn.n ? `<tr><td>Vashantor 5-Region Dialect Bangla (&lt;dialect&gt;)</td><td>${vashBn.n}</td><td>${vashBn.cer_pct}%</td><td>${vashBn.wer_pct}%</td><td>${vashBn.chrf2}</td><td>Region acc: ${vashBn.region_acc_pct}% · EN gloss chrF++: ${vashBn.english_gloss_chrf2 ?? "n/a"}</td></tr>` : ""}
          ${sb.vashantor_dialect_bl?.n ? `<tr><td>Vashantor 5-Region Dialect Banglish (&lt;dialect&gt;)</td><td>${sb.vashantor_dialect_bl.n}</td><td>${sb.vashantor_dialect_bl.cer_pct}%</td><td>${sb.vashantor_dialect_bl.wer_pct}%</td><td>${sb.vashantor_dialect_bl.chrf2}</td><td>Region acc: ${sb.vashantor_dialect_bl.region_acc_pct}%</td></tr>` : ""}
        </tbody>
      </table></div>

      ${regionRows ? `
      <h3>Vashantor Per-Region Breakdown vs Published 247M BanglaT5 (~1 GB)</h3>
      <div class="phonology-table-wrap"><table class="data-table">
        <thead><tr><th>Region</th><th>Shobdo CER</th><th>Shobdo WER</th><th>Shobdo BLEU</th><th>Region Acc</th><th>Published BanglaT5 (CER/WER/BLEU)</th></tr></thead>
        <tbody>${regionRows}</tbody>
      </table></div>` : ""}
      ${ramblerHtml}

      <h2>Known limits &amp; honest caveats</h2>
      <ul>
        <li><strong>Accent &amp; dialect of Shobdo Voice:</strong> <code>SPRINGLab/IndicTTS_Bengali</code> reflects Standard Indian Bengali (<code>bn-IN</code>) studio speech. Adding a CC-BY-4.0 Bangladeshi (<code>bn-BD</code>) studio voice is a planned next milestone; we intentionally did not mix CC-BY-SA-4.0 audio into Apache-2.0 weights.</li>
        <li><strong>Automated ASR is not a human ear:</strong> Whisper ASR confirms intelligibility and phoneme separation, not natural prosody or emotional expressiveness.</li>
        <li><strong>Rule-based schwa exceptions:</strong> Uncommon archaic words and novel proper nouns may still retain or drop an unexpected medial schwa in the deterministic front-end.</li>
        <li><strong>Synthetic code-mix &amp; repair bounds:</strong> <code>&lt;mix&gt;</code> and <code>&lt;fix&gt;</code> evaluate on held-out lexical items and corruption templates; real-world spontaneous speech errors will be broader and are tracked in <code>Rambler-Bangla</code>.</li>
      </ul>
    `;
  } catch (err) {
    box.innerHTML = `<p>Benchmark metrics are not published yet (${err.message}). Run the Colab pipeline to populate <code>assets/metrics.json</code>.</p>`;
  }
}

populateSensePresets("<bn>");
renderPhonologyLab();
renderSampleGrid();
loadReport();

// Restore hash tab if deep-linked
const hashTab = location.hash.replace("#", "");
if (["voice", "sense", "phonology", "report"].includes(hashTab)) {
  selectTab(hashTab);
}
