/**
 * Shobdo Studio UI controller: Voice synthesis (Full & Pruned Lite) + fast DPR waveform,
 * Sense 4-mode streaming + live Voice chaining, Phonology Lab, A/B audio deck, ledger, and Cache Manager.
 * License: Apache-2.0
 */

import { traceText, splitUtterances } from "./phonology.js";
import { normalizeText } from "./normalizer.js";
import { extractLogMel, resampleFir } from "./ear_frontend.js";
import { EarONNXEngine } from "./onnx_ear.js";
import { ReadONNXEngine } from "./onnx_read.js";
import { validateImageLimits } from "./read_canvas.js";
import { renderReadBoxesOverlay } from "./inside_viz.js";
import { runAbortablePipeline } from "./pipeline_studio.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "./onnx_voice.js";
import { ShobdoSenseEngine } from "./onnx_sense.js";
import { $, esc, copyText, flashText, bindSegmented, bindSubmitShortcut, withProgress, inspectModelCache, clearModelCache, reportDiagnostic } from "./shared.js";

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
    ["Everyday song lyric", "ami banglay gan gai, ami banglar gan gai"],
    ["Daily planning", "aj sokale barite onek kaj ache, tai bikale dekha korbo"],
    ["Weather and travel", "bristir karone rastay khub jam chilo"],
  ],
  "<mix>": [
    ["Office meeting (Rambler mixed)", "kal amar office e meeting ache"],
    ["Project deadline", "tumi report ta email kore confirm koro"],
    ["Tech troubleshooting", "amar laptop e internet kaj korche na"],
  ],
  "<dialect>": [
    ["Sylheti (Bangla script)", "তোর নাম কিতা?"],
    ["Sylheti (Banglish)", "afne kila asoin?"],
    ["Chittagonian (Bangla script)", "তুই হডে যর?"],
    ["Noakhalia (Bangla script)", "তুই কেমন আছস রে?"],
    ["Barishali (Bangla script)", "মুই ভাত খামু না।"],
  ],
  "<fix>": [
    ["Homophone and split suffix", "আমি আজ সকালে বারি যাব কাল কে।"],
    ["Conjunct and spelling drift", "বিগ্যান ও সাধিন দেসের মানুস ধন্নবাদ।"],
    ["Nasal and flap repair", "গারি থেকে নেমে দারিয়ে চাদ দেখছি।"],
  ],
};

// [file, group[], title, text, optional?]
const ALL_SAMPLES = [
  ["01_tagore_female.wav", ["gan"], "Tagore verse (Female, Spectral + Polish)", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।"],
  ["06_v02_gan_tagore_female.wav", ["gan", "lite"], "Tagore verse (Female, Adversarial GAN + Polish)", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।"],
  ["08_lite_tagore_female.wav", ["lite"], "Tagore verse (Female, Pruned Lite 3.94M)", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।", 1],
  ["02_everyday_male.wav", ["gan"], "Everyday Bangla (Male, Spectral + Polish)", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।"],
  ["07_v02_gan_everyday_male.wav", ["gan", "lite"], "Everyday Bangla (Male, Adversarial GAN + Polish)", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।"],
  ["09_lite_everyday_male.wav", ["lite"], "Everyday Bangla (Male, Pruned Lite 3.94M)", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।", 1],
  ["04_polish_before.wav", ["polish"], "Before Bangla DSP Polish (Raw)", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।"],
  ["05_polish_after.wav", ["polish"], "After Bangla DSP Polish (Polished)", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।"],
  ["03_minimal_pairs_female.wav", ["gan"], "Minimal pairs: বাড়ি/বারি, কাঁটা/কাটা (Female)", "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।"],
  ["10_conjuncts_female.wav", ["gan"], "Conjuncts and phalas (Female, Adversarial GAN)", "বিজ্ঞান, ক্ষমা, শিক্ষা, পদ্মা, দুঃখ ও ব্রাহ্মণ শব্দগুলোতে বাংলার ফলা ও স্বরসঙ্গতি স্পষ্ট।", 1],
];

const SENSE_MODE_MAP = { bn: "<bn>", "<bn>": "<bn>", mix: "<mix>", "<mix>": "<mix>", dialect: "<dialect>", "<dialect>": "<dialect>", fix: "<fix>", "<fix>": "<fix>" };
const VALID_TABS = ["voice", "sense", "ear", "read", "pipeline", "phonology"];

export function drawWaveform(canvas, pcm) {
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1, 2);
  const w = canvas.clientWidth || 960, h = canvas.clientHeight || 112;
  const tw = Math.round(w * dpr), th = Math.round(h * dpr);
  if (canvas.width !== tw || canvas.height !== th) { canvas.width = tw; canvas.height = th; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#f8f9fa"; ctx.fillRect(0, 0, w, h);
  const mid = h / 2;
  ctx.strokeStyle = "#dce2ea"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid); ctx.stroke();
  if (!pcm?.length) return;

  const n = pcm.length, step = Math.max(1, n / w), stride = Math.max(1, Math.floor(step) >> 5), amp = mid - 8;
  ctx.fillStyle = "#c81d25";
  ctx.beginPath();
  for (let x = 0; x < w; x++) {
    let min = 0, max = 0;
    const end = Math.min(n, Math.floor((x + 1) * step));
    for (let i = Math.floor(x * step); i < end; i += stride) { const v = pcm[i]; if (v < min) min = v; if (v > max) max = v; }
    const y1 = mid - max * amp;
    ctx.rect(x, y1, 1, Math.max(1, mid - min * amp - y1));
  }
  ctx.fill();
}

function formatSenseOutput(raw, mode) {
  if (mode === "<dialect>") {
    const m = raw.match(/^\[([^\]]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$/);
    if (m) return { main: m[2].trim(), gloss: `Detected region: ${m[1]}${m[3] ? ` · English gloss: ${m[3].trim()}` : ""}`, speakable: m[2].trim() };
  }
  return { main: raw, gloss: "", speakable: raw };
}

function initStudio() {
  const voiceEngine = new ShobdoVoiceEngine("./models"), senseEngine = new ShobdoSenseEngine("./models");
  let currentVoice = "female", currentSenseMode = "<bn>", sampleFilter = "all", currentTab = "voice";
  let currentAudioUrl = null, lastSenseBangla = "", lastSenseCopy = "", pendingVariant = null;
  let availableSamples = ALL_SAMPLES.filter((s) => !s[4]);

  const vInput = $("voice-input"), vVariant = $("voice-variant"), vSpeed = $("voice-speed"), vSpeakBtn = $("voice-speak-btn");
  const sInput = $("sense-input"), sPreset = $("sense-preset"), sRunBtn = $("sense-run-btn");
  const sMain = $("sense-result-main"), sGloss = $("sense-result-gloss"), sCopyBtn = $("sense-copy-btn"), sSpeakBtn = $("sense-speak-btn");
  const pInput = $("phono-input"), pTbody = $("phono-tbody"), pSummary = $("phono-summary"), pNote = $("phono-contrast-note");
  const DEFAULT_PHONO = pInput.value;

  const syncHeader = () => $("site-header")?.classList.toggle("scrolled", window.scrollY > 18);
  window.addEventListener("scroll", syncHeader, { passive: true });
  syncHeader();

  function selectTab(tabName) {
    currentTab = VALID_TABS.includes(tabName) ? tabName : "voice";
    document.querySelectorAll(".studio-tab[data-tab]").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === currentTab ? "true" : "false"));
    document.querySelectorAll(".studio-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${currentTab}`));
    if (currentTab === "phonology") renderPhonologyLab();
  }
  document.querySelectorAll("[data-tab]").forEach((el) => el.addEventListener("click", (e) => {
    e.preventDefault(); selectTab(el.dataset.tab); history.replaceState(null, "", `#${el.dataset.tab}`);
  }));

  $("studio-share-btn").addEventListener("click", async (e) => {
    const url = new URL(window.location.href);
    url.search = ""; url.hash = ""; url.searchParams.set("tab", currentTab);
    if (currentTab === "voice") {
      url.searchParams.set("mode", currentVoice);
      if (vVariant.value && vVariant.value !== "full") url.searchParams.set("variant", vVariant.value);
      if (Math.abs(Number(vSpeed.value) - 1.0) > 0.001) url.searchParams.set("speed", Number(vSpeed.value).toFixed(2));
      if (vInput.value.trim()) url.searchParams.set("text", vInput.value.trim());
    } else if (currentTab === "sense") {
      url.searchParams.set("mode", currentSenseMode);
      if (sInput.value.trim()) url.searchParams.set("text", sInput.value.trim());
    } else {
      url.searchParams.set("mode", "phonological");
      if (pInput.value.trim()) url.searchParams.set("text", pInput.value.trim());
    }
    const shareUrl = url.toString();
    history.replaceState(null, "", shareUrl);
    flashText(e.currentTarget, (await copyText(shareUrl)) ? "Share link copied" : "Link updated in URL bar", 1800);
  });

  // --- Voice Workbench ---
  const vSeg = bindSegmented("[data-voice]", (btn) => { currentVoice = btn.dataset.voice === "male" ? "male" : "female"; });
  const setVoice = (v) => { currentVoice = v === "male" ? "male" : "female"; vSeg.sync((b) => b.dataset.voice === currentVoice); };
  bindSubmitShortcut(vInput, vSpeakBtn);
  vSpeed.addEventListener("input", () => { $("voice-speed-val").textContent = `${Number(vSpeed.value).toFixed(2)}×`; });
  $("voice-preset").addEventListener("change", (e) => { if (VOICE_PRESETS[Number(e.target.value)]) vInput.value = VOICE_PRESETS[Number(e.target.value)]; });
  $("voice-inspect-link").addEventListener("click", () => { pInput.value = vInput.value; selectTab("phonology"); });

  vSpeakBtn.addEventListener("click", () => {
    const text = vInput.value.trim();
    if (!text) return;
    const status = $("voice-status");
    withProgress(vSpeakBtn, status, $("voice-progress-wrap"), $("voice-progress-fill"), 8, 6, async (onProgress) => {
      const res = await voiceEngine.synthesize(text, { voice: currentVoice, speed: Number(vSpeed.value), variant: vVariant.value }, onProgress);
      if (currentAudioUrl) URL.revokeObjectURL(currentAudioUrl);
      currentAudioUrl = URL.createObjectURL(encodeWavBlob(res.pcm, res.sampleRate));
      const audio = $("voice-audio"); audio.src = currentAudioUrl; $("voice-download").href = currentAudioUrl;
      $("voice-stage").hidden = false; drawWaveform($("voice-canvas"), res.pcm);
      status.className = "status-line ready";
      status.textContent = `Synthesized ${res.audioSec.toFixed(2)}s audio in ${Math.round(res.wallMs)} ms (${res.rtf.toFixed(1)}× real-time on local CPU)`;
      audio.play().catch(() => {}); refreshCacheStatus();
    });
  });

  // --- Sense Workbench ---
  function populateSensePresets(mode, resetInput = true) {
    const list = SENSE_PRESETS[mode] || [];
    sPreset.innerHTML = list.map(([lbl], i) => `<option value="${i}">${esc(lbl)}</option>`).join("");
    if (resetInput && list[0]) sInput.value = list[0][1];
    sInput.classList.toggle("latin-mode", mode === "<bn>" || mode === "<mix>");
  }
  const sSeg = bindSegmented("[data-sense-mode]", (btn) => setSenseMode(btn.dataset.senseMode, { resetInput: true }));
  function setSenseMode(mode, { resetInput = true } = {}) {
    currentSenseMode = SENSE_PRESETS[mode] ? mode : "<bn>";
    sSeg.sync((b) => b.dataset.senseMode === currentSenseMode);
    populateSensePresets(currentSenseMode, resetInput);
  }
  bindSubmitShortcut(sInput, sRunBtn);
  sPreset.addEventListener("change", () => { const it = (SENSE_PRESETS[currentSenseMode] || [])[Number(sPreset.value)]; if (it) sInput.value = it[1]; });

  let currentSenseBeam = 1;
  bindSegmented("[data-sense-beam]", (btn) => { currentSenseBeam = Number(btn.dataset.senseBeam) || 1; });
  sRunBtn.addEventListener("click", () => {
    const text = sInput.value.trim();
    if (!text) return;
    sCopyBtn.hidden = sSpeakBtn.hidden = sGloss.hidden = true;
    lastSenseCopy = lastSenseBangla = ""; sMain.textContent = "Computing locally..."; $("sense-metrics").textContent = "";
    const status = $("sense-status");
    const applyOut = (raw, fb) => {
      const f = formatSenseOutput(raw, currentSenseMode);
      sMain.textContent = f.main || fb;
      if (f.gloss) { sGloss.textContent = f.gloss; sGloss.hidden = false; }
      return f;
    };
    withProgress(sRunBtn, status, $("sense-progress-wrap"), $("sense-progress-fill"), 6, 5, async (onProgress) => {
      const res = await senseEngine.run(text, currentSenseMode, { beamSize: currentSenseBeam, onProgress, onToken: (p) => applyOut(p, p) });
      const f = applyOut(res.output, "(empty output)");
      lastSenseBangla = f.speakable; lastSenseCopy = f.main || res.output || "";
      sCopyBtn.hidden = !lastSenseCopy.trim(); sSpeakBtn.hidden = !/[\u0980-\u09ff]/.test(lastSenseBangla);
      $("sense-metrics").textContent = `${res.tokens} tokens in ${Math.round(res.totalMs)} ms (encode ${Math.round(res.encodeMs)} ms · ${res.tokensPerSec.toFixed(1)} tok/s${currentSenseBeam > 1 ? ` · Beam-${currentSenseBeam}` : ""})`;
      status.className = "status-line ready"; status.textContent = "Computed locally via split INT8 ONNX WASM";
      refreshCacheStatus();
    });
  });

  sCopyBtn.addEventListener("click", async () => { if (lastSenseCopy) flashText(sCopyBtn, (await copyText(lastSenseCopy)) ? "Copied" : "Select output text", 1500); });
  sSpeakBtn.addEventListener("click", () => { if (lastSenseBangla) { vInput.value = lastSenseBangla; selectTab("voice"); $("studio").scrollIntoView({ behavior: "smooth" }); vSpeakBtn.click(); } });

  // --- Instant Zero-Download Phonology Lab ---
  const phonoBtns = Array.from(document.querySelectorAll("[data-phono-pair]"));
  function syncPairs() {
    const cur = pInput.value.trim();
    let note = "";
    for (const btn of phonoBtns) {
      const match = btn.dataset.phonoPair === "all" ? cur === DEFAULT_PHONO.trim() : cur === btn.dataset.phonoPair;
      btn.setAttribute("aria-pressed", match ? "true" : "false");
      if (match && btn.dataset.phonoNote) note = btn.dataset.phonoNote;
    }
    pNote.textContent = note; pNote.hidden = !note;
  }
  phonoBtns.forEach((btn) => btn.addEventListener("click", () => { pInput.value = btn.dataset.phonoPair === "all" ? DEFAULT_PHONO : btn.dataset.phonoPair; syncPairs(); renderPhonologyLab(); }));

  function renderPhonologyLab() {
    const text = pInput.value.trim();
    pTbody.innerHTML = "";
    const normEl = $("phono-norm-preview");
    if (!text) { pSummary.textContent = ""; if (normEl) normEl.hidden = true; return; }
    try {
      const normTrace = [];
      const normalized = normalizeText(text, {}, normTrace);
      if (normEl) {
        if (normTrace.length) {
          normEl.textContent = `10-Stage shobdo_norm (${normTrace.length} rule${normTrace.length > 1 ? "s" : ""}): ${normalized}`;
          normEl.hidden = false;
        } else {
          normEl.hidden = true;
        }
      }
      const tr = traceText(normalized, { rules: "v2" }), frag = document.createDocumentFragment();
      pSummary.textContent = `${tr.words.length} words analyzed · ${tr.words.filter((w) => w.changed).length} modified by Phonology v2.0 rules (${tr.symbols.length} total tokens)`;
      for (const w of tr.words) {
        const row = document.createElement("tr");
        for (const [cls, txt] of [["bn", w.word], ["mono-seq", w.naive.join(" ")], [w.changed ? "mono-seq changed" : "mono-seq", w.phonological.join(" ")], ["", w.rules.length ? w.rules.map((r) => r.detail).join("; ") : (w.changed ? "Phonological refinement" : "Direct reading")]]) {
          const td = document.createElement("td"); if (cls) td.className = cls; td.textContent = txt; row.appendChild(td);
        }
        frag.appendChild(row);
      }
      pTbody.appendChild(frag);
    } catch (err) { pSummary.textContent = err.message || String(err); }
  }
  pInput.addEventListener("input", () => { syncPairs(); renderPhonologyLab(); });
  $("phono-speak-btn").addEventListener("click", () => { vInput.value = normalizeText(pInput.value); selectTab("voice"); });

  // --- Ear Streaming ASR Workbench (16 kHz FIR + Log-Mel + ONNX Ear) ---
  const earBtn = $("ear-mic-btn"), earFile = $("ear-file-input"), earStatus = $("ear-status"), earTx = $("ear-transcript"), earMetrics = $("ear-metrics"), earToSense = $("ear-to-sense-btn");
  let earStream = null, earAudioCtx = null, earEngine = null, earActive = false;
  async function ensureEarEngine() {
    if (earEngine) return earEngine;
    if (typeof ort === "undefined") return null;
    try {
      const metaResp = await fetch("./models/shobdo-ear-meta.json");
      if (!metaResp.ok) return null;
      const meta = await metaResp.json();
      ort.env.wasm.numThreads = 1;
      const sess = await ort.InferenceSession.create(`./models/${meta.onnx_file || "shobdo-ear-fc22-int8.onnx"}`, { executionProviders: ["wasm"] });
      earEngine = new EarONNXEngine(ort, sess, meta);
      return earEngine;
    } catch (err) {
      reportDiagnostic("ear-load", err);
      return null;
    }
  }
  async function transcribeAudioBuffer(pcmFloat, sr) {
    const t0 = performance.now();
    const pcm16 = sr === 16000 ? pcmFloat : resampleFir(pcmFloat, sr, 16000);
    const { frames } = extractLogMel(pcm16);
    const eng = await ensureEarEngine();
    if (eng) {
      eng.reset();
      const res = await eng.pushAudioChunk(pcm16, 16000);
      const ms = Math.round(performance.now() - t0);
      earTx.textContent = res.text || "(silence detected)";
      earMetrics.textContent = `${(pcm16.length / 16000).toFixed(2)}s audio · ${frames} mel frames · ${ms} ms on local CPU`;
      earToSense.hidden = !res.text;
      earStatus.className = "status-line ready";
      earStatus.textContent = "Transcribed locally with ShobdoEar-FC22 INT8 ONNX";
    } else {
      const rms = Math.sqrt(pcm16.reduce((a, v) => a + v * v, 0) / Math.max(pcm16.length, 1));
      earTx.textContent = `16 kHz frontend active: captured ${(pcm16.length / 16000).toFixed(2)}s (${frames} causal 80-bin log-mel frames, RMS ${rms.toFixed(4)}). Place shobdo-ear-fc22-int8.onnx in models/ to decode tokens live.`;
      earMetrics.textContent = `${frames} mel frames extracted in ${Math.round(performance.now() - t0)} ms`;
      earStatus.className = "status-line";
      earStatus.textContent = "Ear 16 kHz frontend verified locally (awaiting Ear ONNX shard)";
    }
  }
  if (earBtn) {
    earBtn.addEventListener("click", async () => {
      if (earActive) {
        earActive = false;
        earBtn.textContent = "Start local microphone";
        earStream?.getTracks().forEach((t) => t.stop());
        earAudioCtx?.close().catch((e) => reportDiagnostic("ear-close", e));
        earStream = earAudioCtx = null;
        earStatus.textContent = "Microphone stopped.";
        return;
      }
      try {
        earStream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
        earAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const src = earAudioCtx.createMediaStreamSource(earStream);
        const proc = earAudioCtx.createScriptProcessor(4096, 1, 1);
        const buf = [];
        let total = 0;
        proc.onaudioprocess = (ev) => {
          if (!earActive) return;
          const ch = new Float32Array(ev.inputBuffer.getChannelData(0));
          buf.push(ch); total += ch.length;
          if (total >= earAudioCtx.sampleRate * 1.5) {
            const merged = new Float32Array(total);
            let off = 0;
            for (const c of buf) { merged.set(c, off); off += c.length; }
            buf.length = 0; total = 0;
            transcribeAudioBuffer(merged, earAudioCtx.sampleRate).catch((e) => reportDiagnostic("ear-mic-run", e));
          }
        };
        src.connect(proc); proc.connect(earAudioCtx.destination);
        earActive = true;
        earBtn.textContent = "Stop microphone";
        earStatus.className = "status-line ready";
        earStatus.textContent = "Listening locally at 16 kHz (zero audio leaves your device)...";
      } catch (err) {
        earStatus.className = "status-line error";
        earStatus.textContent = err.message || "Microphone access denied.";
      }
    });
  }
  if (earFile) {
    earFile.addEventListener("change", async () => {
      const f = earFile.files?.[0];
      if (!f) return;
      try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const decoded = await ctx.decodeAudioData(await f.arrayBuffer());
        await transcribeAudioBuffer(decoded.getChannelData(0), decoded.sampleRate);
        ctx.close().catch((e) => reportDiagnostic("ear-file-close", e));
      } catch (err) {
        earStatus.className = "status-line error";
        earStatus.textContent = err.message || String(err);
      }
    });
  }
  if (earToSense) {
    earToSense.addEventListener("click", () => {
      const txt = (earTx.textContent || "").trim();
      if (txt) { setSenseMode("<fix>", { resetInput: false }); sInput.value = txt; selectTab("sense"); sRunBtn.click(); }
    });
  }

  // --- Read Offline Bangla OCR Workbench (Canvas H=48 + XSS-Proof Overlay) ---
  const readInput = $("read-file-input"), readStatus = $("read-status"), readBox = $("read-output-box"), readCanvas = $("read-preview-canvas"), readSpeakBtn = $("read-speak-btn");
  let readEngine = null, lastReadText = "";
  async function ensureReadEngine() {
    if (readEngine) return readEngine;
    if (typeof ort === "undefined") return null;
    try {
      const metaResp = await fetch("./models/shobdo-read-meta.json");
      if (!metaResp.ok) return null;
      const meta = await metaResp.json();
      ort.env.wasm.numThreads = 1;
      const [detS, recS] = await Promise.all([
        ort.InferenceSession.create(`./models/${meta.det_file || "shobdo-read-det-int8.onnx"}`, { executionProviders: ["wasm"] }),
        ort.InferenceSession.create(`./models/${meta.rec_file || "shobdo-read-rec-int8.onnx"}`, { executionProviders: ["wasm"] }),
      ]);
      readEngine = new ReadONNXEngine(ort, detS, recS);
      return readEngine;
    } catch (err) {
      reportDiagnostic("read-load", err);
      return null;
    }
  }
  async function handleReadImageFile(file) {
    if (!file) return;
    try {
      const bmp = await createImageBitmap(file);
      validateImageLimits(bmp.width, bmp.height, file.size);
      readCanvas.width = bmp.width; readCanvas.height = bmp.height;
      const ctx = readCanvas.getContext("2d");
      ctx.drawImage(bmp, 0, 0);
      readCanvas.hidden = false;
      const rgba = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
      const rgb = new Uint8Array(bmp.width * bmp.height * 3);
      for (let i = 0, j = 0; i < rgba.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; }
      const eng = await ensureReadEngine();
      if (eng) {
        const lines = await eng.recognizeDocument(rgb, bmp.width, bmp.height, file.size, null, async (raw) => {
          const r = await senseEngine.run(raw, "<fix>", { beamSize: 1 });
          return r.output || raw;
        });
        renderReadBoxesOverlay(readBox, lines);
        lastReadText = lines.map((l) => l.text).join(" ").trim();
        readSpeakBtn.hidden = !lastReadText;
        readStatus.className = "status-line ready";
        readStatus.textContent = `Extracted ${lines.length} line(s) locally (${bmp.width}x${bmp.height}, zero upload).`;
      } else {
        readBox.textContent = `Validated ${bmp.width}x${bmp.height} RGB document (${(file.size / 1e3).toFixed(1)} KB, within 16 MP / 10 MB security cap). Place shobdo-read-{det,rec}-int8.onnx in models/ to decode Bangla text locally.`;
        readStatus.className = "status-line";
        readStatus.textContent = "Read Canvas H=48 preprocessor verified (awaiting Read ONNX shards)";
      }
    } catch (err) {
      readStatus.className = "status-line error";
      readStatus.textContent = err.message || String(err);
    }
  }
  if (readInput) readInput.addEventListener("change", () => handleReadImageFile(readInput.files?.[0]));
  if (readSpeakBtn) readSpeakBtn.addEventListener("click", () => { if (lastReadText) { vInput.value = lastReadText; selectTab("voice"); vSpeakBtn.click(); } });

  // --- Multimodal Pipeline Studio DAG Executor ---
  let currentPipeline = "dialect_translator", pipelineAbort = null, pipelineAudioUrl = null;
  bindSegmented("[data-pipeline-preset]", (btn) => { currentPipeline = btn.dataset.pipelinePreset || "dialect_translator"; });
  const pRunBtn = $("pipeline-run-btn"), pCancelBtn = $("pipeline-cancel-btn"), pStatus = $("pipeline-status"), pStagesBox = $("pipeline-stages-box"), pAudioWrap = $("pipeline-audio-wrap"), pAudio = $("pipeline-audio");
  if (pCancelBtn) pCancelBtn.addEventListener("click", () => { pipelineAbort?.abort(); });
  if (pRunBtn) {
    pRunBtn.addEventListener("click", async () => {
      const raw = ($("pipeline-input")?.value || "").trim();
      if (!raw) return;
      pipelineAbort?.abort();
      pipelineAbort = new AbortController();
      pRunBtn.disabled = true; pCancelBtn.hidden = false; pStagesBox.hidden = false; pStagesBox.textContent = "Running local DAG...";
      pStatus.className = "status-line"; pStatus.textContent = `Executing ${currentPipeline} locally...`;
      const logs = [];
      try {
        const res = await runAbortablePipeline(currentPipeline, raw, {
          norm: async (txt) => normalizeText(txt),
          ear: async (txt) => txt,
          read: async (txt) => normalizeText(txt),
          sense: async (txt, { senseMode }) => {
            const out = await senseEngine.run(txt, senseMode || "<fix>", { beamSize: 1 });
            return formatSenseOutput(out.output || txt, senseMode || "<fix>").speakable || txt;
          },
          voice: async (txt) => {
            const clauses = splitUtterances(normalizeText(txt), 180, { rules: "v2", normalize: false });
            const parts = [];
            let sr = 24000;
            for (const c of clauses) {
              if (pipelineAbort.signal.aborted) throw new Error("ERR_ABORTED: Pipeline cancelled");
              const r = await voiceEngine.synthesize(c, { voice: currentVoice, speed: Number(vSpeed.value), variant: vVariant.value });
              parts.push(r.pcm); sr = r.sampleRate;
            }
            const total = parts.reduce((a, b) => a + b.length, 0);
            const pcm = new Float32Array(total);
            let off = 0;
            for (const p of parts) { pcm.set(p, off); off += p.length; }
            return { pcm, sr, text: txt, clauses: clauses.length };
          },
        }, {
          signal: pipelineAbort.signal,
          onStage: ({ stage, ms }) => {
            logs.push(`${stage}: ${ms} ms`);
            pStagesBox.textContent = logs.join(" -> ");
          },
        });
        if (res.output?.pcm) {
          if (pipelineAudioUrl) URL.revokeObjectURL(pipelineAudioUrl);
          pipelineAudioUrl = URL.createObjectURL(encodeWavBlob(res.output.pcm, res.output.sr));
          pAudio.src = pipelineAudioUrl; pAudioWrap.hidden = false;
          pAudio.play().catch((e) => reportDiagnostic("pipeline-play", e));
          pStagesBox.textContent = `${logs.join(" -> ")} | Final text: ${res.output.text}`;
        }
        pStatus.className = "status-line ready";
        pStatus.textContent = `Completed ${currentPipeline} locally (${Object.entries(res.timings).map(([k, v]) => `${k} ${v}ms`).join(", ")})`;
      } catch (err) {
        pStatus.className = "status-line error";
        pStatus.textContent = err.message || String(err);
      } finally {
        pRunBtn.disabled = false; pCancelBtn.hidden = true;
      }
    });
  }

  // --- Audio Deck, Optional Assets, Ledger, Cache ---
  const renderSampleGrid = () => {
    const shown = sampleFilter === "all" ? availableSamples : availableSamples.filter((s) => s[1].includes(sampleFilter));
    $("voice-samples-grid").innerHTML = shown.map(([file, , title, text]) =>
      `<div class="sample-item"><h3>${esc(title)}</h3><p class="sample-text" lang="bn">${esc(text)}</p><audio controls preload="none" src="./assets/samples/${esc(file)}"></audio></div>`
    ).join("");
  };
  bindSegmented("[data-sample-filter]", (btn) => { sampleFilter = btn.dataset.sampleFilter; renderSampleGrid(); });

  async function refreshCacheStatus() {
    const el = $("cache-summary"), btn = $("cache-clear-btn"), st = await inspectModelCache();
    if (!st.supported) { el.textContent = "Browser Cache API unavailable in this context (private window). Models run in memory."; btn.hidden = true; return; }
    if (!st.entries.length) { el.textContent = "0 MB cached locally. Run Voice or Sense above to cache weights once in your browser."; btn.hidden = true; return; }
    el.textContent = `${st.entries.length} model file${st.entries.length > 1 ? "s" : ""} cached locally (${(st.totalBytes / 1e6).toFixed(1)} MB total): ${st.entries.map((e) => e.name).join(", ")}`;
    btn.hidden = false;
  }
  $("cache-clear-btn").addEventListener("click", async () => { await clearModelCache(); await refreshCacheStatus(); });

  (async () => {
    const optLite = $("opt-voice-lite");
    if (await voiceEngine.hasVariant("lite") && optLite) { optLite.disabled = false; if (pendingVariant === "lite") { vVariant.value = "lite"; pendingVariant = null; } }
    const okFiles = new Set((await Promise.all(ALL_SAMPLES.filter((s) => s[4]).map(async (s) => {
      try { return (await fetch(`./assets/samples/${s[0]}`, { method: "HEAD" })).ok ? s[0] : null; } catch (_) { return null; }
    }))).filter(Boolean));
    availableSamples = ALL_SAMPLES.filter((s) => !s[4] || okFiles.has(s[0]));
    renderSampleGrid();
  })();

  (async () => {
    try {
      const resp = await fetch("./assets/metrics.json");
      if (!resp.ok) return;
      const { voice: v = {}, sense: s = {} } = await resp.json(), asr = v.asr_eval || {};
      const bestV = (asr.shobdo_v02_gan_polish || asr.shobdo_v01_polish || {}).overall, humanV = (asr.human_recordings || {}).overall;
      if (bestV) {
        $("ledger-voice-per").textContent = `${bestV.per_pct}% PER`;
        $("ledger-voice-per-lbl").textContent = humanV ? `Unseen test set (${bestV.n_sentences} sentences vs ${humanV.per_pct}% human ref)` : `Unseen IndicTTS test set (${bestV.n_sentences} sentences)`;
      }
      if (v.onnx_export) {
        $("ledger-voice-speed").textContent = `${v.onnx_export.cpu_1t_realtime_factor}× RT`;
        $("ledger-voice-speed-lbl").textContent = `1-thread CPU (${v.onnx_export.size_mb} MB ONNX${v.onnx_export_lite ? ` · Lite ${v.onnx_export_lite.cpu_1t_realtime_factor}×` : ""})`;
      }
      if (s.onnx_export) {
        $("ledger-sense-size").textContent = `${s.onnx_export.total_mb} MB`;
        $("ledger-sense-size-lbl").textContent = `Split INT8 ONNX (${s.onnx_export.cpu_1t_tokens_per_sec} tok/s on 1 CPU thread)`;
      }
      const vash = s.benchmarks?.vashantor_dialect_bn;
      if (vash) {
        $("ledger-sense-vash").textContent = `${vash.region_acc_pct}% ID`;
        $("ledger-sense-vash-lbl").textContent = `Vashantor 5-region dialects (${vash.cer_pct}% CER, ${vash.bleu} BLEU)`;
      }
    } catch (err) { reportDiagnostic("metrics-fetch", err); }
  })();

  if (typeof navigator !== "undefined" && "serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js").catch((err) => reportDiagnostic("sw-register", err));
  }

  // --- Initial URL State ---
  const params = new URLSearchParams(window.location.search);
  const rawTab = (params.get("tab") || "").trim().toLowerCase(), hashTab = location.hash.replace("#", "").trim().toLowerCase();
  const modeParam = params.get("mode"), textParam = params.get("text")?.trim(), speedParam = params.get("speed");
  const resolved = VALID_TABS.includes(rawTab) ? rawTab : (VALID_TABS.includes(hashTab) ? hashTab : "voice");
  populateSensePresets("<bn>");
  if (resolved === "voice") {
    if (modeParam === "male" || modeParam === "female") setVoice(modeParam);
    if ((params.get("variant") || "").trim().toLowerCase() === "lite") pendingVariant = "lite";
    if (speedParam !== null) { const sp = Number(speedParam); if (Number.isFinite(sp) && sp >= 0.75 && sp <= 1.35) { vSpeed.value = sp.toFixed(2); $("voice-speed-val").textContent = `${sp.toFixed(2)}×`; } }
    if (textParam) vInput.value = textParam;
  } else if (resolved === "sense") {
    const norm = modeParam ? SENSE_MODE_MAP[modeParam.trim().toLowerCase()] : null;
    if (norm) setSenseMode(norm, { resetInput: !textParam });
    if (textParam) sInput.value = textParam;
  } else if (textParam) pInput.value = textParam;

  syncPairs(); selectTab(resolved); renderPhonologyLab(); renderSampleGrid(); refreshCacheStatus();
}

if (typeof document !== "undefined") initStudio();
