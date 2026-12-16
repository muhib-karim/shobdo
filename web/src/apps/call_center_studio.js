/**
 * Offline Bangla Call-Center Audit Studio controller:
 * Compound 5-model pipeline: Clear v2.0 -> Echo v1.0 -> Ear v1.3 -> Vibe v1.0 -> Guard v2.0.
 * Strict-CSP pure-DOM ESM module. License: Apache-2.0
 */
import { resampleFir } from "../ear_frontend.js";
import { ClearONNXEngine, computeSiSdrDb } from "../onnx_clear.js";
import { EchoONNXEngine } from "../onnx_echo.js";
import { EarONNXEngine } from "../onnx_ear.js";
import { VibeONNXEngine } from "../onnx_vibe.js";
import { GuardONNXEngine } from "../onnx_guard.js";
import { encodeWavBlob } from "../onnx_voice.js";
import { arStatCard as makeStatCard, domTable as makeDomTable, el as makeEl, reportDiagnostic, withProgress } from "../shared.js";

export const CALL_CENTER_PRESETS = [
  {
    label: "Urgent Fintech + PII",
    text: "গ্রাহক: জরুরি সাহায্য দরকার! আমার বিকাশ একাউন্ট থেকে ২৫,০০০ টাকা কেটে নিয়েছে। আমার নম্বর 01712345678 এবং NID 19952691234567890।\nএজেন্ট: দুঃখিত স্যার, আমি এখনই আপনার টিকিট লগ করছি। অনুগ্রহ করে dev@bank.example.com এ বিস্তারিত দেবেন না, আমরা এখানেই সমাধান করছি।",
  },
  {
    label: "Polite Banking Inquiry",
    text: "গ্রাহক: আসসালামু আলাইকুম, আমি আমার সেভিংস একাউন্টের ব্যালেন্স ও চেকবুক স্ট্যাটাস জানতে চাচ্ছিলাম। ধন্যবাদ।\nএজেন্ট: ওয়ালাইকুম আসসালাম, আপনার সেবা করতে পেরে আমি খুব খুশি। আজকের মধ্যে এসএমএস চলে যাবে।",
  },
  {
    label: "Banglish Support Escalation",
    text: "Customer: vai amar internet router kaj korche na ekhoni urgent fix lagbe! 3 bar complain korchi, khub birokto lagche.\nAgent: sorry sir, ami ekhoni technician assign korchi, taratari call back paben.",
  },
  {
    label: "Sadhu Formal Grievance",
    text: "অভিযোগকারী: তাহারা আমাদের আবেদনপত্র অদ্যাবধি গ্রহণ করেন নাই এবং অকারণে বিলম্ব করিতেছেন। ইহা অত্যন্ত দুঃখজনক ও আপত্তিকর।\nকর্মকর্তা: আমরা বিষয়টির দ্রুত নিষ্পত্তি করিব এবং আপনাকে অবহিত করিব।",
  },
];

export function mixCallNoise(cleanPcm, snrDb = 5, seedInit = 2026) {
  const n = cleanPcm?.length || 0;
  const clean = cleanPcm instanceof Float32Array ? cleanPcm : Float32Array.from(cleanPcm || []);
  const noisy = new Float32Array(n);
  if (!n) return { clean, noisy };
  let seed = seedInit >>> 0;
  let spSum = 0;
  let nsSum = 0;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  for (let i = 0; i < n; i++) {
    spSum += clean[i] * clean[i];
    const w = 0.25 * rand() + 0.14 * Math.sin(2 * Math.PI * 440 * (i / 16000));
    noisy[i] = w;
    nsSum += w * w;
  }
  const spPow = Math.max(spSum / n, 1e-10);
  const nsPow = Math.max(nsSum / n, 1e-10);
  const scale = Math.sqrt(spPow / (Math.pow(10, Number(snrDb) / 10) * nsPow));
  for (let i = 0; i < n; i++) {
    noisy[i] = Math.max(-0.98, Math.min(0.98, clean[i] + noisy[i] * scale));
  }
  return { clean, noisy };
}

export function generateSyntheticCallClip(snrDb = 5, durationSec = 2.8, sampleRate = 16000) {
  const n = Math.max(1600, Math.round(durationSec * sampleRate));
  const clean = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const active = (t > 0.12 && t < 1.25) || (t > 1.48 && t < 2.65);
    const f0 = t < 1.38 ? 196 : 124;
    clean[i] = active
      ? 0.36 * Math.sin(2 * Math.PI * f0 * t) + 0.18 * Math.sin(2 * Math.PI * f0 * 2 * t) + 0.10 * Math.sin(2 * Math.PI * f0 * 3 * t)
      : 0.0;
  }
  const mixed = mixCallNoise(clean, snrDb);
  return { ...mixed, sampleRate, durationSec: n / sampleRate };
}

function paintCallWave(canvas, pcm, accent = "#0e6b50") {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width || 460;
  const h = canvas.height || 96;
  const mid = h / 2;
  ctx.fillStyle = "#f8f9fa";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#dce2ea";
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(w, mid);
  ctx.stroke();
  if (!pcm?.length) return;
  const step = Math.max(1, pcm.length / w);
  const stride = Math.max(1, Math.floor(step) >> 5);
  const amp = mid - 6;
  ctx.fillStyle = accent;
  ctx.beginPath();
  for (let x = 0; x < w; x++) {
    let mn = 0;
    let mx = 0;
    for (let i = Math.floor(x * step), e = Math.min(pcm.length, Math.floor((x + 1) * step)); i < e; i += stride) {
      if (pcm[i] < mn) mn = pcm[i];
      if (pcm[i] > mx) mx = pcm[i];
    }
    const y1 = mid - mx * amp;
    ctx.rect(x, y1, 1, Math.max(1, mid - mn * amp - y1));
  }
  ctx.fill();
}

export function renderCallEchoPanel(container, diarRes) {
  if (!container) return;
  if (!diarRes) {
    container.replaceChildren(makeEl("p", "status-line", "Echo speaker diarization unavailable for this run."));
    return;
  }
  const frag = document.createDocumentFragment();
  const segs = Array.isArray(diarRes.segments) ? diarRes.segments : [];
  const dur = Math.max(0.01, Number(diarRes.durationS || 0.01));
  frag.appendChild(makeEl("p", "status-line", `Detected ${diarRes.numSpeakers ?? 0} speaker(s) over ${dur.toFixed(2)}s (${segs.length} turn(s))`));
  if (segs.length) {
    const track = makeEl("div", "diar-track");
    for (const sg of segs) {
      const spkIdx = Number(String(sg.speaker || "").replace(/\D+/g, "")) || 0;
      const bar = makeEl("div", `diar-seg diar-seg-${spkIdx % 6}`, String(sg.speaker || "SPK"), {
        title: `${sg.speaker}: ${sg.startS}s - ${sg.endS}s`,
      });
      bar.style.width = `${Math.max(5, Math.round(((sg.endS - sg.startS) / dur) * 100))}%`;
      track.appendChild(bar);
    }
    frag.appendChild(track);
    frag.appendChild(
      makeDomTable(
        ["Speaker", ["Start (s)", "num"], ["End (s)", "num"], ["Duration", "num"]],
        segs.slice(0, 10).map((sg) => {
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "mono-seq", String(sg.speaker || "SPK_00")),
            makeEl("td", "num tabular", Number(sg.startS).toFixed(2)),
            makeEl("td", "num tabular", Number(sg.endS).toFixed(2)),
            makeEl("td", "num tabular", `${(Number(sg.endS) - Number(sg.startS)).toFixed(2)}s`),
          );
          return tr;
        }),
      ),
    );
  }
  container.replaceChildren(frag);
}

export function renderCallEarPanel(container, earInfo) {
  if (!container) return;
  if (!earInfo) {
    container.replaceChildren(makeEl("p", "status-line", "Ear ASR transcript unavailable."));
    return;
  }
  const frag = document.createDocumentFragment();
  const row = makeEl("div", "control-group");
  row.style.marginBottom = "0.55rem";
  row.append(
    makeEl("span", earInfo.usedOnnx ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-baseline", earInfo.usedOnnx ? "Ear FC22 ONNX" : "Transcript Input Fallback"),
    makeEl("span", "ar-track-tag", `${Number(earInfo.audioSec || 0).toFixed(2)}s audio`),
    makeEl("span", "mono-seq", `${Math.round(Number(earInfo.latencyMs || 0))} ms`),
  );
  frag.appendChild(row);
  const box = makeEl("div", "sense-output-area");
  box.append(
    makeEl("div", "field-label", earInfo.usedOnnx ? "Ear v1.3 Decoded Call Transcript" : "Audited Call Transcript (Ear ONNX weights absent or silent synthetic tone)"),
    makeEl("div", "bn", String(earInfo.transcript || "(empty transcript)")),
  );
  frag.appendChild(box);
  container.replaceChildren(frag);
}

export function renderCallVibePanel(container, vibeRes, turnResults = []) {
  if (!container || !vibeRes) return;
  const frag = document.createDocumentFragment();
  const row = makeEl("div", "control-group");
  row.style.marginBottom = "0.6rem";
  const sentCls = vibeRes.sentiment === "positive" ? "ar-badge ar-badge-keep" : vibeRes.sentiment === "negative" ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline";
  const urgCls = vibeRes.urgencyLabel === "high" ? "ar-badge ar-badge-discard" : vibeRes.urgencyLabel === "medium" ? "ar-badge ar-badge-baseline" : "ar-badge ar-badge-keep";
  row.append(
    makeEl("span", sentCls, `Sentiment: ${String(vibeRes.sentiment || "neutral")}`),
    makeEl("span", "ar-track-tag", `Emotion: ${String(vibeRes.emotion || "neutral")}`),
    makeEl("span", "ar-track-tag", `Register: ${String(vibeRes.register || "cholit")}`),
    makeEl("span", urgCls, `Urgency: ${String(vibeRes.urgencyLabel || "low")} (${Number(vibeRes.urgency ?? 0).toFixed(3)})`),
    makeEl("span", "ar-badge ar-badge-baseline", vibeRes.fallbackMode ? "Lexical Fallback" : "Vibe v1.0 ONNX"),
  );
  frag.appendChild(row);

  const emoProbs = Object.entries(vibeRes.emotionProbs || {}).sort((a, b) => Number(b[1]) - Number(a[1])).slice(0, 4);
  const sentProbs = Object.entries(vibeRes.sentimentProbs || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
  const regProbs = Object.entries(vibeRes.registerProbs || {}).sort((a, b) => Number(b[1]) - Number(a[1]));

  frag.appendChild(
    makeDomTable(
      ["Vibe Head", "Top Prediction", ["Confidence", "num"], "Top Probabilities"],
      [
        ["Sentiment (3-class)", vibeRes.sentiment, vibeRes.sentimentProbs?.[vibeRes.sentiment], sentProbs],
        ["Emotion (7-class)", vibeRes.emotion, vibeRes.emotionProbs?.[vibeRes.emotion], emoProbs],
        ["Register (4-class)", vibeRes.register, vibeRes.registerProbs?.[vibeRes.register], regProbs],
      ].map(([head, topLbl, conf, list]) => {
        const tr = document.createElement("tr");
        tr.append(
          makeEl("td", "", String(head)),
          makeEl("td", "mono-seq", String(topLbl || "n/a")),
          makeEl("td", "num tabular", `${(Number(conf ?? 0) * 100).toFixed(1)}%`),
          makeEl("td", "mono-seq", list.map(([k, v]) => `${k}:${(Number(v) * 100).toFixed(0)}%`).join(" · ")),
        );
        return tr;
      }),
    ),
  );

  if (Array.isArray(turnResults) && turnResults.length > 1) {
    frag.appendChild(makeEl("h3", "sub-heading", `Per-Turn Affect Breakdown (${turnResults.length} turns)`));
    frag.appendChild(
      makeDomTable(
        ["Turn", "Sentiment", "Emotion", "Register", ["Urgency", "num"], "Text"],
        turnResults.slice(0, 8).map((t, idx) => {
          const tr = document.createElement("tr");
          tr.append(
            makeEl("td", "mono-seq", `#${idx + 1}`),
            makeEl("td", "mono-seq", String(t.vibe.sentiment)),
            makeEl("td", "mono-seq", String(t.vibe.emotion)),
            makeEl("td", "mono-seq", String(t.vibe.register)),
            makeEl("td", "num tabular", `${String(t.vibe.urgencyLabel)} (${Number(t.vibe.urgency).toFixed(2)})`),
            makeEl("td", "bn", String(t.text).slice(0, 110)),
          );
          return tr;
        }),
      ),
    );
  }
  container.replaceChildren(frag);
}

export function renderCallGuardPanel(container, scanRes) {
  if (!container || !scanRes) return;
  const frag = document.createDocumentFragment();
  const row = makeEl("div", "control-group");
  row.style.marginBottom = "0.55rem";
  row.append(
    makeEl("span", scanRes.safe ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", scanRes.safe ? `SAFE (${Number(scanRes.safetyConfidence || 0).toFixed(3)})` : `FLAGGED: ${scanRes.safetyLabel}`),
    makeEl("span", scanRes.isPromptInjection ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline", `Injection: ${Number(scanRes.injectionScore || 0).toFixed(3)}`),
    makeEl("span", "ar-track-tag", `Intent: ${scanRes.intent || "general_qa"}`),
    makeEl("span", scanRes.piiCount ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-keep", `PII spans: ${scanRes.piiCount || 0}`),
  );
  frag.appendChild(row);
  if (Array.isArray(scanRes.piiSpans) && scanRes.piiSpans.length) {
    const chips = makeEl("div", "pii-chip-row");
    for (const sp of scanRes.piiSpans) chips.appendChild(makeEl("span", "pii-chip", `${sp.type}: ${sp.text}`));
    frag.appendChild(chips);
  }
  const box = makeEl("div", "sense-output-area");
  box.style.marginTop = "0.5rem";
  box.append(
    makeEl("div", "field-label", "Guard v2.0 PII-Redacted Call Log"),
    makeEl("div", "bn", String(scanRes.redactedText || "")),
  );
  frag.appendChild(box);
  container.replaceChildren(frag);
}

if (typeof document !== "undefined") {
  const $id = (id) => document.getElementById(id);
  const [
    fileIn, snrSel, dimSel, synthBtn, sampleBtn, txIn,
    runAudioBtn, runTextBtn, progW, progF, statusEl, kpisEl,
    noisyCvs, cleanCvs, noisyAud, cleanAud, dlLink,
    echoMount, earMount, vibeMount, guardMount,
  ] = [
    "cc-file-input", "cc-snr-select", "cc-echo-dim", "cc-synth-btn", "cc-sample-btn", "cc-transcript-input",
    "cc-run-audio-btn", "cc-run-text-btn", "cc-progress-wrap", "cc-progress-fill", "cc-status", "cc-kpis",
    "cc-noisy-canvas", "cc-clean-canvas", "cc-noisy-audio", "cc-clean-audio", "cc-download-link",
    "cc-echo-mount", "cc-ear-mount", "cc-vibe-mount", "cc-guard-mount",
  ].map($id);

  const clearEng = new ClearONNXEngine("../models");
  const echoEng = new EchoONNXEngine("../models");
  const vibeEng = new VibeONNXEngine("../models");
  const guardEng = new GuardONNXEngine("../models");
  let earEng = null;
  let state = generateSyntheticCallClip(5, 2.8, 16000);
  let noisyUrl = null;
  let cleanUrl = null;

  async function ensureEar() {
    if (earEng || typeof globalThis.ort === "undefined") return earEng;
    try {
      const resp = await fetch("../models/shobdo-ear-meta.json");
      if (!resp.ok) return null;
      const meta = await resp.json();
      globalThis.ort.env.wasm.numThreads = 1;
      const sess = await globalThis.ort.InferenceSession.create(
        `../models/${meta.onnx_file || "shobdo-ear-fc22-int8.onnx"}`,
        { executionProviders: ["wasm"] },
      );
      earEng = new EarONNXEngine(globalThis.ort, sess, meta);
      return earEng;
    } catch (err) {
      reportDiagnostic("cc-ear-load", err);
      return null;
    }
  }

  const decodeAudio16k = async (file) => {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const dec = await ctx.decodeAudioData(await file.arrayBuffer());
    const pcm = dec.getChannelData(0);
    const sr = dec.sampleRate;
    ctx.close().catch((e) => reportDiagnostic("cc-ctx-close", e));
    return sr === 16000 ? Float32Array.from(pcm) : resampleFir(pcm, sr, 16000);
  };

  const setInputClip = (noisy, cleanRef, note) => {
    state = { clean: cleanRef, noisy, sampleRate: 16000, durationSec: noisy.length / 16000 };
    if (noisyUrl) URL.revokeObjectURL(noisyUrl);
    noisyUrl = URL.createObjectURL(encodeWavBlob(noisy, 16000));
    if (noisyAud) noisyAud.src = noisyUrl;
    paintCallWave(noisyCvs, noisy, "#c81d25");
    if (statusEl) {
      statusEl.className = "status-line";
      statusEl.textContent = `${note} (${state.durationSec.toFixed(2)}s @ 16 kHz).`;
    }
  };

  setInputClip(state.noisy, state.clean, "Synthetic noisy 2-speaker Bangla call ready (5 dB SNR)");

  document.querySelectorAll("[data-cc-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-cc-preset]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      const preset = CALL_CENTER_PRESETS[Number(btn.dataset.ccPreset)];
      if (preset && txIn) txIn.value = preset.text;
    });
  });

  synthBtn?.addEventListener("click", () => {
    const snr = Number(snrSel?.value || 5);
    const clip = generateSyntheticCallClip(snr, 2.8, 16000);
    setInputClip(clip.noisy, clip.clean, `Generated synthetic noisy call (${snr} dB SNR)`);
  });

  sampleBtn?.addEventListener("click", async () => {
    const snr = Number(snrSel?.value || 5);
    try {
      const [r1, r2] = await Promise.all([
        fetch("../assets/samples/voice_v2_bd_female.wav"),
        fetch("../assets/samples/voice_v2_bd_male.wav"),
      ]);
      if (!r1.ok || !r2.ok) throw new Error("Sample WAV fetch failed");
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const [d1, d2] = await Promise.all([ctx.decodeAudioData(await r1.arrayBuffer()), ctx.decodeAudioData(await r2.arrayBuffer())]);
      const p1 = resampleFir(d1.getChannelData(0), d1.sampleRate, 16000);
      const p2 = resampleFir(d2.getChannelData(0), d2.sampleRate, 16000);
      ctx.close().catch((e) => reportDiagnostic("cc-sample-close", e));
      const merged = new Float32Array(p1.length + p2.length);
      merged.set(p1, 0);
      merged.set(p2, p1.length);
      const mixed = mixCallNoise(merged, snr);
      setInputClip(mixed.noisy, mixed.clean, `Mixed 2-speaker Bangla call at ${snr} dB SNR`);
    } catch (err) {
      reportDiagnostic("cc-sample-mix", err);
      const clip = generateSyntheticCallClip(snr, 2.8, 16000);
      setInputClip(clip.noisy, clip.clean, `Fallback synthetic noisy call (${snr} dB SNR)`);
    }
  });

  fileIn?.addEventListener("change", async () => {
    const f = fileIn.files?.[0];
    if (!f) return;
    try {
      setInputClip(await decodeAudio16k(f), null, `Loaded ${f.name}`);
    } catch (err) {
      reportDiagnostic("cc-file", err);
      if (statusEl) {
        statusEl.className = "status-line error";
        statusEl.textContent = err.message || String(err);
      }
    }
  });

  async function runTextAudit(transcriptText, { echoSpeakers = null, siSdr = null, audioSec = 0, usedEar = false } = {}) {
    const cleanText = String(transcriptText || "").trim();
    const turns = cleanText.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    await vibeEng.ensureLoaded();
    await guardEng.ensureLoaded();
    const overallVibe = await vibeEng.analyze(cleanText);
    const turnResults = [];
    for (const line of turns.slice(0, 8)) {
      turnResults.push({ text: line, vibe: await vibeEng.analyze(line) });
    }
    const guardRes = await guardEng.scan(cleanText);
    renderCallVibePanel(vibeMount, overallVibe, turnResults);
    renderCallGuardPanel(guardMount, guardRes);
    if (kpisEl) {
      kpisEl.replaceChildren(
        makeStatCard(echoSpeakers !== null ? `${echoSpeakers} speaker(s)` : `${turns.length} turn(s)`, "", siSdr !== null ? `Clear SI-SDR ${siSdr.toFixed(2)} dB` : `${audioSec ? `${audioSec.toFixed(1)}s audio` : "Text audit mode"}`),
        makeStatCard(`${overallVibe.sentiment} / ${overallVibe.emotion}`, overallVibe.sentiment === "negative" ? "discard" : "keep", `Register: ${overallVibe.register}`),
        makeStatCard(`${overallVibe.urgencyLabel.toUpperCase()} (${Number(overallVibe.urgency).toFixed(2)})`, overallVibe.urgencyLabel === "high" ? "discard" : "keep", usedEar ? "Ear FC22 transcript audited" : "Call urgency score"),
        makeStatCard(`${guardRes.piiCount} PII span(s)`, guardRes.piiCount ? "discard" : "keep", `Guard: ${guardRes.safe ? "SAFE" : guardRes.safetyLabel}`),
      );
    }
    return { overallVibe, guardRes };
  }

  runTextBtn?.addEventListener("click", () => {
    const text = (txIn?.value || "").trim();
    if (!text) return;
    withProgress(runTextBtn, statusEl, progW, progF, 8, 8, async (onP) => {
      const t0 = performance.now();
      onP(25, "Running Vibe v1.0 affect, register & urgency...");
      const { overallVibe, guardRes } = await runTextAudit(text);
      onP(100, "Transcript audit complete");
      const ms = Math.round(performance.now() - t0);
      statusEl.className = "status-line ready";
      statusEl.textContent = `Audited transcript with Vibe + Guard locally in ${ms} ms (${overallVibe.sentiment}, urgency=${overallVibe.urgencyLabel}, PII=${guardRes.piiCount}).`;
    });
  });

  runAudioBtn?.addEventListener("click", () => {
    if (!state?.noisy?.length) return;
    withProgress(runAudioBtn, statusEl, progW, progF, 6, 6, async (onP) => {
      const t0 = performance.now();
      const echoDim = Number(dimSel?.value || 192);
      let denoisedPcm = state.noisy;
      let siSdr = null;
      let diarRes = null;

      try {
        await clearEng.ensureLoaded((p, m) => onP(Math.round(p * 0.25), m));
        onP(30, "Denoising call with Clear v2.0...");
        const clearOut = await clearEng.enhancePcm(state.noisy, { sampleRate: 16000 });
        denoisedPcm = clearOut.pcm;
        if (state.clean) siSdr = computeSiSdrDb(state.clean, denoisedPcm);
      } catch (err) {
        reportDiagnostic("cc-clear", err);
      }

      if (cleanUrl) URL.revokeObjectURL(cleanUrl);
      cleanUrl = URL.createObjectURL(encodeWavBlob(denoisedPcm, 16000));
      if (cleanAud) cleanAud.src = cleanUrl;
      if (dlLink) {
        dlLink.href = cleanUrl;
        dlLink.hidden = false;
      }
      paintCallWave(cleanCvs, denoisedPcm, "#0e6b50");

      try {
        await echoEng.ensureLoaded((p, m) => onP(35 + Math.round(p * 0.2), m));
        onP(58, "Diarizing speakers with Echo v1.0...");
        diarRes = await echoEng.diarize(denoisedPcm, echoDim);
      } catch (err) {
        reportDiagnostic("cc-echo", err);
      }
      renderCallEchoPanel(echoMount, diarRes);

      onP(68, "Running Ear v1.3 streaming ASR...");
      const earT0 = performance.now();
      let earText = "";
      let usedOnnx = false;
      try {
        const ear = await ensureEar();
        if (ear) {
          ear.reset();
          const earRes = await ear.pushAudioChunk(denoisedPcm, 16000);
          earText = String(earRes?.text || "").trim();
          usedOnnx = Boolean(earText);
        }
      } catch (err) {
        reportDiagnostic("cc-ear-run", err);
      }
      const userTranscript = (txIn?.value || "").trim();
      const finalTranscript = earText || userTranscript;
      renderCallEarPanel(earMount, {
        usedOnnx,
        transcript: finalTranscript,
        audioSec: denoisedPcm.length / 16000,
        latencyMs: performance.now() - earT0,
      });

      onP(84, "Running Vibe v1.0 + Guard v2.0 audit...");
      const { overallVibe, guardRes } = await runTextAudit(finalTranscript, {
        echoSpeakers: diarRes?.numSpeakers ?? null,
        siSdr,
        audioSec: denoisedPcm.length / 16000,
        usedEar: usedOnnx,
      });

      const elapsedMs = Math.round(performance.now() - t0);
      statusEl.className = "status-line ready";
      statusEl.textContent = `Completed 5-model Call-Center audit in ${elapsedMs} ms (${diarRes ? `${diarRes.numSpeakers} speaker(s), ` : ""}${overallVibe.sentiment}, PII=${guardRes.piiCount}).`;
    });
  });
}
