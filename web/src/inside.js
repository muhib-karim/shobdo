/**
 * Inside Shobdo X-Ray Lab controller:
 * Pure-JS 24 kHz Radix-2 FFT spectrogram, clickable phoneme duration ribbon,
 * interactive 22-point sublayer lesion sweep, interactive 46-phoneme 2D PCA,
 * 4-band Bangla DSP Polish ripple, and Roy-Vetterli effective rank anatomy.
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
let cachedPcaPoints = [];
let activePcaFilter = "all";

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
  ctx.fillStyle = "#0b132b";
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

  for (let x = 0; x < W; x++) {
    const fIdx = Math.min(nFrames - 1, Math.floor((x / W) * nFrames));
    const start = fIdx * hop;
    for (let k = 0; k < nfft; k++) {
      re[k] = (pcm[start + k] || 0) * win[k];
      im[k] = 0;
    }
    fftRadix2(re, im);

    for (let y = 0; y < H; y++) {
      const normY = 1 - y / (H - 1);
      const bin = Math.min(bins - 1, Math.floor(Math.pow(normY, 1.35) * (bins * 0.85)));
      const mag = Math.sqrt(re[bin] * re[bin] + im[bin] * im[bin]);
      const db = Math.max(-72, Math.min(0, 20 * Math.log10(mag / 20 + 1e-6)));
      const v = (db + 72) / 72;

      // Deep Bengal Indigo -> Vermilion -> Warm Ivory scientific colormap
      const r = Math.min(255, Math.round(11 + v * 215 + Math.max(0, v - 0.65) * 70));
      const g = Math.min(255, Math.round(19 + Math.pow(v, 1.8) * 185));
      const b = Math.min(255, Math.round(43 + Math.sin(v * Math.PI) * 55 + Math.pow(v, 2.7) * 145));

      const p = (y * W + x) * 4;
      data[p] = r;
      data[p + 1] = g;
      data[p + 2] = b;
      data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  // Frequency guide labels (0 to ~10.2 kHz)
  ctx.fillStyle = "rgba(248, 250, 252, 0.78)";
  ctx.font = "12px ui-monospace, Menlo, monospace";
  ctx.fillText("8 kHz", 8, 22);
  ctx.fillText("4 kHz", 8, Math.round(H * 0.45));
  ctx.fillText("1 kHz", 8, Math.round(H * 0.82));

  if (highlightRange) {
    const [fStart, fEnd] = highlightRange;
    const x1 = Math.floor(fStart * W);
    const x2 = Math.max(x1 + 2, Math.ceil(fEnd * W));
    ctx.fillStyle = "rgba(255, 255, 255, 0.22)";
    ctx.fillRect(x1, 0, x2 - x1, H);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x1 + 0.5, 0.5, x2 - x1 - 1, H - 1);
  }
}

const insideInput = document.getElementById("inside-input");
const insideVariant = document.getElementById("inside-variant");
const optInsideLite = document.getElementById("opt-inside-lite");
const insidePreset = document.getElementById("inside-preset");
const insideRunBtn = document.getElementById("inside-run-btn");
const insideStatus = document.getElementById("inside-status");
const insideProgressWrap = document.getElementById("inside-progress-wrap");
const insideProgressFill = document.getElementById("inside-progress-fill");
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
  if (txt) {
    insideInput.value = txt;
    renderPreviewRibbon();
  }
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
        insideTokenDetail.textContent = `Token #${i}: "${sym}" (prosodic weight=${w}). Click Trace and speak locally to inspect predicted millisecond duration.`;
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
    cell.style.minWidth = `${Math.max(38, Math.min(115, Math.round(ms * 0.58)))}px`;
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
  insideProgressWrap.hidden = false;
  insideProgressFill.style.width = "8%";
  try {
    const res = await voiceEngine.synthesize(
      text,
      { voice: currentVoice, variant: insideVariant.value },
      (pct, msg) => {
        insideProgressFill.style.width = `${Math.max(6, Math.min(100, pct))}%`;
        insideStatus.textContent = msg;
      }
    );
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
    setTimeout(() => { insideProgressWrap.hidden = true; }, 500);
  }
});

// --- 22-Point Per-Block Lesion Sweep Chart ---
function renderLayerSweepSvg(sweep) {
  const wrap = document.getElementById("inside-sweep-wrap");
  const svg = document.getElementById("inside-sweep-svg");
  if (!sweep || !sweep.length) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  const W = 920;
  const rowH = 30;
  const top = 46;
  const H = top + sweep.length * rowH + 44;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const left = 132;
  const right = 88;
  const chartW = W - left - right;
  const maxVal = Math.max(5.0, ...sweep.map((r) => Math.max(Math.abs(r.attn_delta_per), Math.abs(r.ffn_delta_per))));
  const xMax = Math.ceil(maxVal / 5) * 5;

  let html = `<text x="16" y="24" font-family="Plus Jakarta Sans, sans-serif" font-size="14" font-weight="700" fill="#0b132b">Per-block sublayer lesion impact (delta PER % when muted; higher = more critical)</text>`;
  for (let i = 0; i <= 5; i++) {
    const v = (xMax * i) / 5;
    const gx = left + (v / xMax) * chartW;
    html += `<line x1="${gx.toFixed(1)}" y1="${top - 6}" x2="${gx.toFixed(1)}" y2="${H - 34}" stroke="#dce2ea" stroke-width="1"/>`;
    html += `<text x="${gx.toFixed(1)}" y="${H - 16}" text-anchor="middle" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#475569">+${v.toFixed(0)}%</text>`;
  }

  sweep.forEach((r, idx) => {
    const y = top + idx * rowH;
    const aw = Math.max(2, (Math.max(0, r.attn_delta_per) / xMax) * chartW);
    const fw = Math.max(2, (Math.max(0, r.ffn_delta_per) / xMax) * chartW);
    const labelColor = r.stack === "Acoustic" ? "#c81d25" : "#0b132b";
    html += `<text x="${left - 10}" y="${y + 17}" text-anchor="end" font-family="Plus Jakarta Sans, sans-serif" font-size="12.5" font-weight="600" fill="${labelColor}">${r.label}</text>`;
    html += `<rect x="${left}" y="${y + 3}" width="${aw.toFixed(1)}" height="10" rx="2" fill="#c81d25"/>`;
    html += `<rect x="${left}" y="${y + 15}" width="${fw.toFixed(1)}" height="10" rx="2" fill="#0b132b" opacity="0.82"/>`;
    html += `<text x="${(left + Math.max(aw, fw) + 8).toFixed(1)}" y="${y + 17}" font-family="ui-monospace, Menlo, monospace" font-size="11.5" fill="#475569">Attn ${r.attn_delta_per >= 0 ? "+" : ""}${r.attn_delta_per.toFixed(2)}% | FFN ${r.ffn_delta_per >= 0 ? "+" : ""}${r.ffn_delta_per.toFixed(2)}%</text>`;
  });

  // Legend
  const ly = H - 16;
  html += `<rect x="16" y="${ly - 10}" width="10" height="10" rx="2" fill="#c81d25"/>`;
  html += `<text x="30" y="${ly}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0b132b">Self-attention muted</text>`;
  html += `<rect x="172" y="${ly - 10}" width="10" height="10" rx="2" fill="#0b132b" opacity="0.82"/>`;
  html += `<text x="186" y="${ly}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0b132b">Conv+FFN muted</text>`;
  svg.innerHTML = html;
}

// --- Interactive 46-Phoneme 2D PCA Explorer ---
function renderPcaSvg(points, filter = "all") {
  const svg = document.getElementById("inside-pca-svg");
  const readout = document.getElementById("pca-hover-readout");
  const W = 500;
  const H = 340;
  const pad = 34;
  const colors = {
    oral_vowel: "#0e6b50",
    nasal_vowel: "#c81d25",
    retroflex: "#9a5b13",
    consonant: "#475569",
    special: "#94a3b8",
  };
  const labels = {
    oral_vowel: "Oral vowel",
    nasal_vowel: "Nasalized vowel",
    retroflex: "Retroflex stop or flap",
    consonant: "Consonant",
  };

  let html = `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`;
  html += `<line x1="${pad}" y1="${H / 2}" x2="${W - pad}" y2="${H / 2}" stroke="#dce2ea" stroke-width="1"/>`;
  html += `<line x1="${W / 2}" y1="${pad}" x2="${W / 2}" y2="${H - pad}" stroke="#dce2ea" stroke-width="1"/>`;

  points.forEach((pt, idx) => {
    if (pt.group === "special") return;
    const match = filter === "all" || pt.group === filter;
    const cx = pad + ((pt.x + 1) / 2) * (W - 2 * pad);
    const cy = H - pad - ((pt.y + 1) / 2) * (H - 2 * pad);
    const col = colors[pt.group] || "#475569";
    const r = pt.group === "retroflex" || pt.group === "nasal_vowel" ? 5.6 : 4.2;
    const op = match ? 0.92 : 0.16;
    html += `<g class="pca-pt" data-idx="${idx}" style="cursor:pointer;" opacity="${op}">`;
    html += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${col}"/>`;
    html += `<text x="${(cx + 7).toFixed(1)}" y="${(cy + 4).toFixed(1)}" font-family="ui-monospace, Menlo, monospace" font-size="12" font-weight="600" fill="${col}">${pt.symbol}</text>`;
    html += `</g>`;
  });

  html += `<text x="${pad}" y="${H - 10}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#0e6b50">● Oral vowels</text>`;
  html += `<text x="${pad + 108}" y="${H - 10}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#c81d25">● Nasal vowels (ঁ)</text>`;
  html += `<text x="${pad + 244}" y="${H - 10}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#9a5b13">● Retroflex (ট ড ড়)</text>`;
  html += `<text x="${pad + 382}" y="${H - 10}" font-family="Plus Jakarta Sans, sans-serif" font-size="12" fill="#475569">● Consonants</text>`;
  svg.innerHTML = html;

  for (const g of svg.querySelectorAll(".pca-pt")) {
    const pt = points[Number(g.dataset.idx)];
    const show = () => {
      readout.textContent = `Phoneme "${pt.symbol}" · Class: ${labels[pt.group] || pt.group} · PCA coordinates: (${pt.x.toFixed(3)}, ${pt.y.toFixed(3)})`;
    };
    g.addEventListener("mouseenter", show);
    g.addEventListener("click", show);
  }
}

for (const btn of document.querySelectorAll("[data-pca-filter]")) {
  btn.addEventListener("click", () => {
    activePcaFilter = btn.dataset.pcaFilter;
    for (const b of document.querySelectorAll("[data-pca-filter]")) {
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    }
    renderPcaSvg(cachedPcaPoints, activePcaFilter);
  });
}

async function loadInterpretability() {
  const hasLite = await voiceEngine.hasVariant("lite");
  if (hasLite && optInsideLite) optInsideLite.disabled = false;

  try {
    const resp = await fetch("./assets/inside_data.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const d = await resp.json();

    cachedPcaPoints = d.phoneme_pca || [];
    renderPcaSvg(cachedPcaPoints, activePcaFilter);

    const distTbody = document.getElementById("inside-dist-tbody");
    distTbody.innerHTML = (d.articulatory_distances || [])
      .map((r) => `<tr><td>${r.pair}</td><td class="num">${r.step0_l2}</td><td class="num"><strong>${r.trained_l2}</strong></td></tr>`)
      .join("");

    renderLayerSweepSvg(d.layer_lesion_sweep || []);

    const lp = d.lesion_paradox || {};
    document.getElementById("inside-lesion-box").innerHTML = `<table class="data-table">
      <thead><tr><th>Sublayer intervention (${lp.n_sentences || 0} held-out Bengali sentences)</th><th class="num">PER</th><th class="num">CER</th><th class="num">WER</th></tr></thead>
      <tbody>
        <tr><td>Full published model (all 11 Transformer blocks active)</td><td class="num"><strong>${lp.full_v02?.per_pct ?? "n/a"}%</strong></td><td class="num">${lp.full_v02?.cer_pct ?? "n/a"}%</td><td class="num">${lp.full_v02?.wer_pct ?? "n/a"}%</td></tr>
        <tr class="highlight-row"><td>Mute ALL 5 Acoustic self-attentions (${d.acoustic_attention_pct ?? "16.4"}% of model weights OFF)</td><td class="num"><strong>${lp.mute_all_5_acoustic_attentions?.per_pct ?? "n/a"}%</strong></td><td class="num">${lp.mute_all_5_acoustic_attentions?.cer_pct ?? "n/a"}%</td><td class="num">${lp.mute_all_5_acoustic_attentions?.wer_pct ?? "n/a"}%</td></tr>
        <tr><td>Mute Acoustic blocks 1 to 3 Conv+FFN (contrast control)</td><td class="num"><strong>${lp.mute_acoustic_1_to_3_conv_ffn?.per_pct ?? "n/a"}%</strong></td><td class="num">${lp.mute_acoustic_1_to_3_conv_ffn?.cer_pct ?? "n/a"}%</td><td class="num">${lp.mute_acoustic_1_to_3_conv_ffn?.wer_pct ?? "n/a"}%</td></tr>
      </tbody>
    </table>`;

    const rip = d.polish_ripple || {};
    if (rip.raw_db && rip.polished_db) {
      const bandRows = Object.entries(rip.raw_db).map(([band, rawV]) => {
        const polV = rip.polished_db[band];
        const delta = polV !== undefined ? (polV - rawV).toFixed(2) : "n/a";
        return `<tr><td>${band}</td><td class="num">${rawV} dB</td><td class="num"><strong>${polV} dB</strong></td><td class="num">${delta} dB</td></tr>`;
      }).join("");
      document.getElementById("inside-ripple-box").innerHTML = `<table class="data-table">
        <thead><tr><th>Harmonic frequency band (sibilant probe)</th><th class="num">Raw voice</th><th class="num">After Bangla DSP Polish</th><th class="num">Change</th></tr></thead>
        <tbody>${bandRows}</tbody>
      </table>`;
    }

    const anatomy = (d.weight_anatomy || []).slice(0, 20);
    document.getElementById("inside-rank-box").innerHTML = `<table class="data-table">
      <thead><tr><th>Weight tensor</th><th>Shape</th><th class="num">Parameters</th><th class="num">Effective rank</th><th>Utilization</th></tr></thead>
      <tbody>${anatomy.map((w) => `<tr><td class="mono-seq">${w.name}</td><td class="mono-seq">${w.shape.join("×")}</td><td class="num">${w.params.toLocaleString()}</td><td class="num">${w.effective_rank} / ${w.max_rank}</td><td><div class="bar-cell"><div class="bar-track"><div class="bar-fill ${w.rank_pct > 75 ? "" : "accent"}" style="width:${Math.min(100, w.rank_pct)}%"></div></div><span class="tabular">${w.rank_pct}%</span></div></td></tr>`).join("")}</tbody>
    </table>`;
  } catch (err) {
    document.getElementById("inside-lesion-box").innerHTML = `<p style="padding:1rem;color:var(--muted);">Interpretability tensors unavailable (${err.message}).</p>`;
  }
}

renderPreviewRibbon();
loadInterpretability();
