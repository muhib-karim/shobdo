/**
 * Inside Shobdo: live pure-JS 24 kHz Radix-2 FFT spectrogram, phoneme duration ribbon,
 * real 46-phoneme 2D PCA plot, and mechanistic lesion/rank inspection.
 * License: Apache-2.0
 */

import { phonemize, traceText } from "./phonology.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "./onnx_voice.js";

const PRESETS = [
  "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।",
  "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।",
  "ছোট গল্প, অতি সুন্দর নদী, মধু, কবি ও ছবি।",
  "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
];

const voiceEngine = new ShobdoVoiceEngine("./models");
let currentVoice = "female";
let lastAudioUrl = null;
let lastResult = null;

// --- Pure JS in-place Radix-2 Cooley-Tukey FFT ---
function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let uRe = 1;
      let uIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const a = i + j;
        const b = a + half;
        const vRe = re[b] * uRe - im[b] * uIm;
        const vIm = re[b] * uIm + im[b] * uRe;
        re[b] = re[a] - vRe;
        im[b] = im[a] - vIm;
        re[a] += vRe;
        im[a] += vIm;
        const nextRe = uRe * wRe - uIm * wIm;
        uIm = uRe * wIm + uIm * wRe;
        uRe = nextRe;
      }
    }
  }
}

function drawSpectrogram(canvas, pcm, highlightRange = null) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = "#15181c";
  ctx.fillRect(0, 0, W, H);
  if (!pcm || pcm.length < 512) return;

  const nfft = 512;
  const hop = 128;
  const nFrames = Math.max(1, Math.floor((pcm.length - nfft) / hop));
  const bins = nfft >> 1;
  const win = new Float32Array(nfft);
  for (let i = 0; i < nfft; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (nfft - 1));

  const re = new Float32Array(nfft);
  const im = new Float32Array(nfft);
  const img = ctx.createImageData(W, H);
  const data = img.data;

  // Map each horizontal pixel column to a frame
  for (let x = 0; x < W; x++) {
    const fIdx = Math.min(nFrames - 1, Math.floor((x / W) * nFrames));
    const start = fIdx * hop;
    for (let k = 0; k < nfft; k++) {
      re[k] = (pcm[start + k] || 0) * win[k];
      im[k] = 0;
    }
    fftRadix2(re, im);

    for (let y = 0; y < H; y++) {
      // Bottom = 0 Hz, Top = 10 kHz (mel-like mild compression via sqrt)
      const normY = 1 - y / (H - 1);
      const bin = Math.min(bins - 1, Math.floor(Math.pow(normY, 1.35) * (bins * 0.85)));
      const mag = Math.sqrt(re[bin] * re[bin] + im[bin] * im[bin]);
      const db = Math.max(-72, Math.min(0, 20 * Math.log10(mag / 20 + 1e-6)));
      const v = (db + 72) / 72; // 0..1

      // Archival obsidian -> Bengal vermilion -> warm parchment gold colormap
      const r = Math.min(255, Math.round(21 + v * 215 + Math.max(0, v - 0.65) * 60));
      const g = Math.min(255, Math.round(24 + Math.pow(v, 1.7) * 185));
      const b = Math.min(255, Math.round(28 + Math.pow(v, 2.6) * 150));

      const p = (y * W + x) * 4;
      data[p] = r;
      data[p + 1] = g;
      data[p + 2] = b;
      data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  if (highlightRange) {
    const [fStart, fEnd] = highlightRange;
    const x1 = Math.floor(fStart * W);
    const x2 = Math.max(x1 + 2, Math.ceil(fEnd * W));
    ctx.fillStyle = "rgba(255, 245, 225, 0.22)";
    ctx.fillRect(x1, 0, x2 - x1, H);
    ctx.strokeStyle = "#f7f5ef";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x1 + 0.5, 0.5, x2 - x1 - 1, H - 1);
  }
}

const insideInput = document.getElementById("inside-input");
const insidePreset = document.getElementById("inside-preset");
const insideRunBtn = document.getElementById("inside-run-btn");
const insideStatus = document.getElementById("inside-status");
const insideRibbon = document.getElementById("inside-ribbon");
const insideTokenDetail = document.getElementById("inside-token-detail");
const insideSpec = document.getElementById("inside-spec");
const insideAudioBar = document.getElementById("inside-audio-bar");
const insideAudio = document.getElementById("inside-audio");

for (const btn of document.querySelectorAll("[data-inside-voice]")) {
  btn.addEventListener("click", () => {
    currentVoice = btn.dataset.insideVoice;
    for (const b of document.querySelectorAll("[data-inside-voice]")) {
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    }
  });
}

insidePreset.addEventListener("change", () => {
  const txt = PRESETS[Number(insidePreset.value)];
  if (txt) { insideInput.value = txt; renderPreviewRibbon(); }
});

function renderPreviewRibbon() {
  const text = insideInput.value.trim();
  insideRibbon.innerHTML = "";
  if (!text) return;
  try {
    const ph = phonemize(text, "phonological");
    const tr = traceText(text);
    ph.symbols.forEach((sym, i) => {
      if (sym === "<bos>" || sym === "<eos>") return;
      const cell = document.createElement("button");
      cell.type = "button";
      const w = ph.weights[i];
      cell.className = `tok-cell ${w === 2 ? "w2" : w === 1 ? "w1" : ""}`;
      cell.innerHTML = `<span class="sym">${sym === "<sp>" ? "·" : sym}</span><span class="dur">w=${w}</span>`;
      cell.addEventListener("click", () => {
        insideTokenDetail.textContent = `Token #${i}: "${sym}" (prosodic weight=${w}). Click Trace & speak locally to inspect exact predicted millisecond duration.`;
      });
      insideRibbon.appendChild(cell);
    });
    const ruleCount = tr.words.reduce((acc, wd) => acc + wd.rules.length, 0);
    insideTokenDetail.textContent = `${ph.symbols.length - 2} active symbols · ${ruleCount} Bengali phonological rules triggered.`;
  } catch (err) {
    insideTokenDetail.textContent = err.message || String(err);
  }
}

function renderLiveRibbon(res) {
  insideRibbon.innerHTML = "";
  const totalFrames = Math.max(1, res.durations.reduce((a, b) => a + b, 0));
  const msPerFrame = (res.hop / res.sampleRate) * 1000;
  let cum = 0;

  res.tokens.forEach((sym, i) => {
    const d = res.durations[i] || 0;
    const startFrac = cum / totalFrames;
    cum += d;
    const endFrac = cum / totalFrames;
    if (sym === "<bos>" || sym === "<eos>") return;

    const ms = Math.round(d * msPerFrame);
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "tok-cell";
    cell.style.minWidth = `${Math.max(32, Math.min(110, Math.round(ms * 0.55)))}px`;
    cell.innerHTML = `<span class="sym">${sym === "<sp>" ? "·" : sym}</span><span class="dur">${ms}ms</span>`;
    cell.addEventListener("click", () => {
      for (const c of insideRibbon.querySelectorAll(".tok-cell")) c.classList.remove("active");
      cell.classList.add("active");
      drawSpectrogram(insideSpec, res.pcm, [startFrac, endFrac]);
      insideTokenDetail.textContent = `Token "${sym}": ${d} frames (${ms} ms, ${(startFrac * res.audioSec).toFixed(2)}s to ${(endFrac * res.audioSec).toFixed(2)}s)`;
    });
    insideRibbon.appendChild(cell);
  });
}

insideInput.addEventListener("input", renderPreviewRibbon);

insideRunBtn.addEventListener("click", async () => {
  const text = insideInput.value.trim();
  if (!text) return;
  insideRunBtn.disabled = true;
  insideStatus.className = "status-line";
  try {
    const res = await voiceEngine.synthesize(text, { voice: currentVoice }, (_p, msg) => {
      insideStatus.textContent = msg;
    });
    lastResult = res;
    renderLiveRibbon(res);
    drawSpectrogram(insideSpec, res.pcm, null);
    const blob = encodeWavBlob(res.pcm, res.sampleRate);
    if (lastAudioUrl) URL.revokeObjectURL(lastAudioUrl);
    lastAudioUrl = URL.createObjectURL(blob);
    insideAudio.src = lastAudioUrl;
    insideAudioBar.hidden = false;
    insideStatus.className = "status-line ready";
    insideStatus.textContent = `Traced ${res.tokens.length} tokens -> ${res.audioSec.toFixed(2)}s audio in ${Math.round(res.wallMs)} ms (${res.rtf.toFixed(1)}× real-time). Click any token to highlight its spectrogram window.`;
    insideAudio.play().catch(() => {});
  } catch (err) {
    insideStatus.className = "status-line error";
    insideStatus.textContent = err.message || String(err);
  } finally {
    insideRunBtn.disabled = false;
  }
});

// --- Load Real Interpretability Measurements from assets/inside_data.json ---
function renderPcaSvg(points) {
  const svg = document.getElementById("inside-pca-svg");
  const W = 460;
  const H = 320;
  const pad = 34;
  const colors = {
    oral_vowel: "#15624b",
    nasal_vowel: "#b62e2c",
    retroflex: "#8b4513",
    consonant: "#3d4652",
    special: "#9a9386",
  };
  let html = `<rect x="0" y="0" width="${W}" height="${H}" fill="#fdfcf9"/>`;
  html += `<line x1="${pad}" y1="${H / 2}" x2="${W - pad}" y2="${H / 2}" stroke="#e2dbd0" stroke-width="1"/>`;
  html += `<line x1="${W / 2}" y1="${pad}" x2="${W / 2}" y2="${H - pad}" stroke="#e2dbd0" stroke-width="1"/>`;

  for (const pt of points) {
    if (pt.group === "special") continue;
    const cx = pad + ((pt.x + 1) / 2) * (W - 2 * pad);
    const cy = H - pad - ((pt.y + 1) / 2) * (H - 2 * pad);
    const col = colors[pt.group] || "#3d4652";
    html += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${pt.group === "retroflex" || pt.group === "nasal_vowel" ? 5.2 : 3.8}" fill="${col}" opacity="0.88"/>`;
    html += `<text x="${(cx + 6).toFixed(1)}" y="${(cy + 3).toFixed(1)}" font-family="ui-monospace, Menlo, monospace" font-size="11" fill="${col}">${pt.symbol}</text>`;
  }
  // Minimal legend at bottom
  html += `<text x="${pad}" y="${H - 10}" font-family="Inter, sans-serif" font-size="11" fill="#15624b">● Oral vowels</text>`;
  html += `<text x="${pad + 95}" y="${H - 10}" font-family="Inter, sans-serif" font-size="11" fill="#b62e2c">● Nasal vowels (ঁ)</text>`;
  html += `<text x="${pad + 225}" y="${H - 10}" font-family="Inter, sans-serif" font-size="11" fill="#8b4513">● Retroflex (ট ড ড়)</text>`;
  html += `<text x="${pad + 355}" y="${H - 10}" font-family="Inter, sans-serif" font-size="11" fill="#3d4652">● Consonants</text>`;
  svg.innerHTML = html;
}

async function loadInterpretability() {
  try {
    const resp = await fetch("./assets/inside_data.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const d = await resp.json();

    renderPcaSvg(d.phoneme_pca || []);

    const distTbody = document.getElementById("inside-dist-tbody");
    distTbody.innerHTML = (d.articulatory_distances || [])
      .map((r) => `<tr><td>${r.pair}</td><td>${r.step0_l2}</td><td><strong>${r.trained_l2}</strong></td></tr>`)
      .join("");

    const lp = d.lesion_paradox || {};
    const lesionBox = document.getElementById("inside-lesion-box");
    lesionBox.innerHTML = `<table class="data-table">
      <thead><tr><th>Sublayer intervention (${lp.n_sentences || 0} held-out Bengali sentences)</th><th>PER</th><th>CER</th><th>WER</th></tr></thead>
      <tbody>
        <tr><td>Full published model (all 11 blocks active)</td><td>${lp.full_v02?.per_pct ?? "n/a"}%</td><td>${lp.full_v02?.cer_pct ?? "n/a"}%</td><td>${lp.full_v02?.wer_pct ?? "n/a"}%</td></tr>
        <tr><td>Mute ALL 5 Acoustic self-attentions (${d.acoustic_attention_pct ?? "16.4"}% of weights OFF)</td><td>${lp.mute_all_5_acoustic_attentions?.per_pct ?? "n/a"}%</td><td>${lp.mute_all_5_acoustic_attentions?.cer_pct ?? "n/a"}%</td><td>${lp.mute_all_5_acoustic_attentions?.wer_pct ?? "n/a"}%</td></tr>
        <tr><td>Mute Acoustic blocks 1 to 3 Conv+FFN (contrast control)</td><td>${lp.mute_acoustic_1_to_3_conv_ffn?.per_pct ?? "n/a"}%</td><td>${lp.mute_acoustic_1_to_3_conv_ffn?.cer_pct ?? "n/a"}%</td><td>${lp.mute_acoustic_1_to_3_conv_ffn?.wer_pct ?? "n/a"}%</td></tr>
      </tbody>
    </table>`;

    const anatomy = (d.weight_anatomy || []).slice(0, 18);
    document.getElementById("inside-rank-box").innerHTML = `<table class="data-table">
      <thead><tr><th>Weight tensor</th><th>Shape</th><th>Parameters</th><th>Effective rank</th><th>Rank utilization</th></tr></thead>
      <tbody>${anatomy.map((w) => `<tr><td class="mono-seq">${w.name}</td><td>${w.shape.join("×")}</td><td>${w.params.toLocaleString()}</td><td>${w.effective_rank} / ${w.max_rank}</td><td>${w.rank_pct}%</td></tr>`).join("")}</tbody>
    </table>`;
  } catch (err) {
    document.getElementById("inside-lesion-box").innerHTML = `<p style="padding:0.8rem;color:var(--muted);">Interpretability tensors will populate automatically after Voice v0.2 completes (${err.message}).</p>`;
  }
}

const COMPARE_SAMPLES = [
  { file: "04_polish_before.wav", title: "v0.1 Raw (before Bangla DSP Polish)", text: "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।" },
  { file: "05_polish_after.wav", title: "v0.1 + Bangla DSP Polish", text: "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।" },
  { file: "01_tagore_female.wav", title: "v0.1 Spectral (Tagore, Female)", text: "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।" },
  { file: "06_v02_gan_tagore_female.wav", title: "v0.2 Adversarial GAN (Tagore, Female)", text: "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।" },
];

document.getElementById("inside-compare-grid").innerHTML = COMPARE_SAMPLES.map(
  (s) => `<div class="sample-row"><h3>${s.title}</h3><div class="bn" lang="bn">${s.text}</div><audio controls preload="none" src="./assets/samples/${s.file}"></audio></div>`
).join("");

renderPreviewRibbon();
loadInterpretability();
