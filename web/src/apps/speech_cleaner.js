/**
 * Offline Speech Cleaner, VAD & Speaker Diarizer controller:
 * Clear v1.0 + Pulse v1.0 + Echo v1.0 running 100% locally via WebAssembly. License: Apache-2.0
 */
import { resampleFir } from "../ear_frontend.js";
import { ClearONNXEngine, computeSiSdrDb } from "../onnx_clear.js";
import { EchoONNXEngine } from "../onnx_echo.js";
import { PulseONNXEngine } from "../onnx_pulse.js";
import { encodeWavBlob } from "../onnx_voice.js";
import { arStatCard as makeStatCard, domTable as makeDomTable, el as makeEl, reportDiagnostic, withProgress } from "../shared.js";

export function mixCleanWithNoise(cleanPcm, snrDb = 5, seedInit = 2026) {
  const n = cleanPcm?.length || 0;
  const clean = cleanPcm instanceof Float32Array ? cleanPcm : Float32Array.from(cleanPcm || []);
  const noisy = new Float32Array(n);
  if (!n) return { clean, noisy };
  let seed = seedInit >>> 0, spSum = 0, nsSum = 0;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed / 0xffffffff) * 2 - 1; };
  for (let i = 0; i < n; i++) {
    spSum += clean[i] * clean[i];
    const w = 0.25 * rand() + 0.14 * Math.sin(2 * Math.PI * 440 * (i / 16000));
    noisy[i] = w;
    nsSum += w * w;
  }
  const spPow = Math.max(spSum / n, 1e-10), nsPow = Math.max(nsSum / n, 1e-10);
  const scale = Math.sqrt(spPow / (Math.pow(10, Number(snrDb) / 10) * nsPow));
  for (let i = 0; i < n; i++) noisy[i] = Math.max(-0.98, Math.min(0.98, clean[i] + noisy[i] * scale));
  return { clean, noisy };
}

export function generateNoisySpeechClip(snrDb = 5, durationSec = 2.6, sampleRate = 16000) {
  const n = Math.max(1600, Math.round(durationSec * sampleRate)), clean = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const active = (t > 0.15 && t < 1.15) || (t > 1.45 && t < 2.45);
    const f0 = t < 1.3 ? 190 : 128;
    clean[i] = active ? 0.36 * Math.sin(2 * Math.PI * f0 * t) + 0.18 * Math.sin(2 * Math.PI * f0 * 2 * t) + 0.1 * Math.sin(2 * Math.PI * f0 * 3 * t) : 0.0;
  }
  const mixed = mixCleanWithNoise(clean, snrDb);
  return { ...mixed, sampleRate, durationSec: n / sampleRate };
}

export function summarizeAudioPipeline({ clearOut, pulseOut, diarOut, siSdrDb = null, elapsedMs = 0 }) {
  return {
    outputRmsDb: Number(clearOut?.outputRmsDb ?? 0),
    rmsDeltaDb: Number(clearOut?.stats?.rmsDeltaDb ?? 0),
    siSdrDb: siSdrDb !== null && Number.isFinite(Number(siSdrDb)) ? Number(siSdrDb) : null,
    meanSnrDb: Number(pulseOut?.snr_db ?? 0),
    accentLabel: String(pulseOut?.accentLabel || "unknown"),
    speechSegments: Array.isArray(pulseOut?.segments) ? pulseOut.segments.length : 0,
    numSpeakers: Number(diarOut?.numSpeakers ?? 0),
    elapsedMs: Math.round(Number(elapsedMs) || 0),
  };
}

function paintWave(canvas, pcm) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d"), w = canvas.width || 460, h = canvas.height || 96, mid = h / 2;
  ctx.fillStyle = "#f8f9fa"; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#dce2ea"; ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid); ctx.stroke();
  if (!pcm?.length) return;
  const step = Math.max(1, pcm.length / w), stride = Math.max(1, Math.floor(step) >> 5), amp = mid - 6;
  ctx.fillStyle = "#0e6b50"; ctx.beginPath();
  for (let x = 0; x < w; x++) {
    let mn = 0, mx = 0;
    for (let i = Math.floor(x * step), e = Math.min(pcm.length, Math.floor((x + 1) * step)); i < e; i += stride) {
      if (pcm[i] < mn) mn = pcm[i];
      if (pcm[i] > mx) mx = pcm[i];
    }
    const y1 = mid - mx * amp;
    ctx.rect(x, y1, 1, Math.max(1, mid - mn * amp - y1));
  }
  ctx.fill();
}

export function renderPulseTimeline(container, analysis) {
  if (!container) return;
  const frames = Array.isArray(analysis?.frames) ? analysis.frames : [], segs = Array.isArray(analysis?.segments) ? analysis.segments : [];
  const frag = document.createDocumentFragment();
  frag.appendChild(makeEl("p", "status-line", `Accent: ${analysis?.accentLabel || "n/a"} · Mean SNR: ${Number(analysis?.snr_db ?? 0).toFixed(2)} dB · Segments: ${segs.length}`));
  const bar = makeEl("div", "vad-timeline-bar", null, { role: "img", "aria-label": "Pulse speech probability timeline" });
  const step = Math.max(1, Math.floor(frames.length / 64));
  for (let i = 0; i < frames.length; i += step) {
    const fr = frames[i], col = makeEl("div", fr.isBargeIn ? "vad-bar-col barge" : fr.isSpeech ? "vad-bar-col speech" : "vad-bar-col", null, { title: `${Math.round(fr.timestampMs || 0)} ms | speech=${Number(fr.speechProb || 0).toFixed(2)} | SNR=${Number(fr.snrDb || 0).toFixed(1)} dB` });
    col.style.height = `${Math.max(8, Math.min(100, Math.round(Number(fr.speechProb || 0) * 100)))}%`;
    bar.appendChild(col);
  }
  frag.appendChild(bar);
  if (segs.length) {
    frag.appendChild(makeDomTable(["Seg", ["Window (ms)", "num"], ["Prob", "num"], ["SNR", "num"], "Accent"], segs.slice(0, 8).map((s, idx) => {
      const tr = document.createElement("tr");
      tr.append(makeEl("td", "mono-seq", `#${idx + 1}`), makeEl("td", "num tabular", `${Math.round(s.startMs)} - ${Math.round(s.endMs)}`), makeEl("td", "num tabular", Number(s.meanSpeechProb ?? 0).toFixed(2)), makeEl("td", "num tabular", `${Number(s.meanSnrDb ?? 0).toFixed(1)} dB`), makeEl("td", "mono-seq", String(s.accentLabel || "n/a")));
      return tr;
    })));
  }
  container.replaceChildren(frag);
}

export function renderEchoPanel(container, diarRes, verifyRes = null) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  if (verifyRes) {
    const row = makeEl("div", "control-group"); row.style.marginBottom = "0.6rem";
    row.append(makeEl("span", verifyRes.sameSpeaker ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", verifyRes.sameSpeaker ? "SAME SPEAKER" : "DIFFERENT SPEAKERS"), makeEl("span", "status-line", `Cosine ${Number(verifyRes.cosineSimilarity).toFixed(4)} (threshold ${Number(verifyRes.threshold).toFixed(4)}, ${verifyRes.dim}-d)`));
    frag.appendChild(row);
  }
  if (diarRes) {
    const segs = Array.isArray(diarRes.segments) ? diarRes.segments : [], dur = Math.max(0.01, Number(diarRes.durationS || 0.01));
    frag.appendChild(makeEl("p", "status-line", `${diarRes.numSpeakers ?? 0} speaker(s) over ${dur.toFixed(2)}s`));
    if (segs.length) {
      const track = makeEl("div", "diar-track");
      for (const sg of segs) {
        const spkIdx = Number(String(sg.speaker || "").replace(/\D+/g, "")) || 0;
        const bar = makeEl("div", `diar-seg diar-seg-${spkIdx % 6}`, sg.speaker, { title: `${sg.speaker}: ${sg.startS}s - ${sg.endS}s` });
        bar.style.width = `${Math.max(4, Math.round(((sg.endS - sg.startS) / dur) * 100))}%`;
        track.appendChild(bar);
      }
      frag.appendChild(track);
      frag.appendChild(makeDomTable(["Speaker", ["Start (s)", "num"], ["End (s)", "num"]], segs.slice(0, 10).map((sg) => {
        const tr = document.createElement("tr");
        tr.append(makeEl("td", "mono-seq", String(sg.speaker || "SPK_00")), makeEl("td", "num tabular", Number(sg.startS).toFixed(2)), makeEl("td", "num tabular", Number(sg.endS).toFixed(2)));
        return tr;
      })));
    }
  }
  container.replaceChildren(frag);
}

if (typeof document !== "undefined") {
  const $id = (id) => document.getElementById(id);
  const [fileIn, compIn, micBtn, synthBtn, sampleBtn, snrSel, dimSel, runBtn, verifyBtn, progW, progF, statusEl, kpisEl, noisyCvs, cleanCvs, noisyAud, cleanAud, dlLink, pulseMount, echoMount] = [
    "sc-file-input", "sc-compare-input", "sc-mic-btn", "sc-synth-btn", "sc-sample-btn", "sc-snr-select", "sc-echo-dim", "sc-run-btn", "sc-verify-btn", "sc-progress-wrap", "sc-progress-fill", "sc-status", "sc-kpis", "sc-noisy-canvas", "sc-clean-canvas", "sc-noisy-audio", "sc-clean-audio", "sc-download-link", "sc-pulse-mount", "sc-echo-mount",
  ].map($id);

  const clearEng = new ClearONNXEngine("../models"), pulseEng = new PulseONNXEngine("../models"), echoEng = new EchoONNXEngine("../models");
  let state = generateNoisySpeechClip(5, 2.6, 16000), comparePcm = null, lastClean = null, lastDiar = null, noisyUrl = null, cleanUrl = null;

  const decodeFile16k = async (file) => {
    const ctx = new (window.AudioContext || window.webkitAudioContext)(), dec = await ctx.decodeAudioData(await file.arrayBuffer());
    const pcm = dec.getChannelData(0), sr = dec.sampleRate; ctx.close().catch((e) => reportDiagnostic("sc-ctx-close", e));
    return sr === 16000 ? Float32Array.from(pcm) : resampleFir(pcm, sr, 16000);
  };
  const setInputClip = (noisy, cleanRef, note) => {
    state = { clean: cleanRef, noisy, sampleRate: 16000, durationSec: noisy.length / 16000 };
    if (noisyUrl) URL.revokeObjectURL(noisyUrl);
    noisyUrl = URL.createObjectURL(encodeWavBlob(noisy, 16000));
    if (noisyAud) noisyAud.src = noisyUrl;
    paintWave(noisyCvs, noisy);
    if (statusEl) { statusEl.className = "status-line"; statusEl.textContent = `${note} (${state.durationSec.toFixed(2)}s @ 16 kHz).`; }
  };

  setInputClip(state.noisy, state.clean, "Synthetic noisy Bangla probe ready (5 dB SNR)");
  synthBtn?.addEventListener("click", () => {
    const snr = Number(snrSel?.value || 5), c = generateNoisySpeechClip(snr, 2.6, 16000);
    setInputClip(c.noisy, c.clean, `Generated noisy test clip (${snr} dB SNR)`);
  });
  sampleBtn?.addEventListener("click", async () => {
    const snr = Number(snrSel?.value || 5);
    try {
      const [r1, r2] = await Promise.all([fetch("../assets/samples/voice_v2_bd_female.wav"), fetch("../assets/samples/voice_v2_bd_male.wav")]);
      if (!r1.ok || !r2.ok) throw new Error("Sample WAV fetch failed");
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const [d1, d2] = await Promise.all([ctx.decodeAudioData(await r1.arrayBuffer()), ctx.decodeAudioData(await r2.arrayBuffer())]);
      const p1 = resampleFir(d1.getChannelData(0), d1.sampleRate, 16000), p2 = resampleFir(d2.getChannelData(0), d2.sampleRate, 16000);
      ctx.close().catch((e) => reportDiagnostic("sc-sample-close", e));
      const merged = new Float32Array(p1.length + p2.length); merged.set(p1, 0); merged.set(p2, p1.length);
      const mixed = mixCleanWithNoise(merged, snr); comparePcm = p2;
      setInputClip(mixed.noisy, mixed.clean, `Mixed 2-speaker Bangla clip at ${snr} dB SNR`);
    } catch (err) {
      reportDiagnostic("sc-sample-mix", err);
      const c = generateNoisySpeechClip(snr, 2.6, 16000);
      setInputClip(c.noisy, c.clean, `Fallback synthetic noisy probe (${snr} dB SNR)`);
    }
  });
  fileIn?.addEventListener("change", async () => {
    const f = fileIn.files?.[0]; if (!f) return;
    try { setInputClip(await decodeFile16k(f), null, `Loaded ${f.name}`); }
    catch (err) { reportDiagnostic("sc-file", err); statusEl.className = "status-line error"; statusEl.textContent = err.message || String(err); }
  });
  compIn?.addEventListener("change", async () => {
    const f = compIn.files?.[0]; if (!f) { comparePcm = null; return; }
    try { comparePcm = await decodeFile16k(f); }
    catch (err) { reportDiagnostic("sc-comp-file", err); comparePcm = null; }
  });
  micBtn?.addEventListener("click", async () => {
    try {
      micBtn.disabled = true; statusEl.className = "status-line"; statusEl.textContent = "Recording 3s microphone audio locally...";
      const ms = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false } });
      const ctx = new (window.AudioContext || window.webkitAudioContext)(), src = ctx.createMediaStreamSource(ms), proc = ctx.createScriptProcessor(4096, 1, 1), chunks = [];
      let total = 0; const targetN = ctx.sampleRate * 3;
      await new Promise((resolve) => {
        proc.addEventListener("audioprocess", (ev) => { const ch = new Float32Array(ev.inputBuffer.getChannelData(0)); chunks.push(ch); total += ch.length; if (total >= targetN) resolve(); });
        src.connect(proc); proc.connect(ctx.destination);
      });
      ms.getTracks().forEach((t) => t.stop()); proc.disconnect(); src.disconnect();
      const merged = new Float32Array(total); for (let o = 0, i = 0; i < chunks.length; i++) { merged.set(chunks[i], o); o += chunks[i].length; }
      const p16 = ctx.sampleRate === 16000 ? merged : resampleFir(merged, ctx.sampleRate, 16000);
      ctx.close().catch((e) => reportDiagnostic("sc-mic-close", e));
      setInputClip(p16, null, "Recorded 3s microphone audio");
    } catch (err) { reportDiagnostic("sc-mic", err); statusEl.className = "status-line error"; statusEl.textContent = err.message || "Microphone permission denied."; }
    finally { micBtn.disabled = false; }
  });
  runBtn?.addEventListener("click", () => {
    if (!state?.noisy?.length) return;
    withProgress(runBtn, statusEl, progW, progF, 6, 6, async (onP) => {
      const t0 = performance.now(), echoDim = Number(dimSel?.value || 192);
      await clearEng.ensureLoaded((p, m) => onP(Math.round(p * 0.3), m));
      await pulseEng.ensureLoaded((p, m) => onP(30 + Math.round(p * 0.3), m));
      await echoEng.ensureLoaded((p, m) => onP(60 + Math.round(p * 0.25), m));
      onP(88, "Denoising with Clear v1.0...");
      const clearOut = await clearEng.enhancePcm(state.noisy, { sampleRate: 16000 });
      lastClean = clearOut.pcm;
      const siSdr = state.clean ? computeSiSdrDb(state.clean, clearOut.pcm) : null;
      onP(93, "Tracing Pulse v1.0 VAD, SNR & accent...");
      const pulseOut = await pulseEng.analyzeAudio(clearOut.pcm, { sampleRate: 16000 });
      onP(97, "Diarizing speakers with Echo v1.0...");
      lastDiar = await echoEng.diarize(clearOut.pcm, echoDim);
      const sum = summarizeAudioPipeline({ clearOut, pulseOut, diarOut: lastDiar, siSdrDb: siSdr, elapsedMs: performance.now() - t0 });
      if (cleanUrl) URL.revokeObjectURL(cleanUrl);
      cleanUrl = URL.createObjectURL(encodeWavBlob(clearOut.pcm, 16000));
      if (cleanAud) cleanAud.src = cleanUrl;
      if (dlLink) { dlLink.href = cleanUrl; dlLink.hidden = false; }
      paintWave(cleanCvs, clearOut.pcm);
      if (kpisEl) {
        kpisEl.replaceChildren(
          makeStatCard(`${sum.outputRmsDb.toFixed(1)} dB`, "keep", `Output RMS (${sum.rmsDeltaDb >= 0 ? "+" : ""}${sum.rmsDeltaDb.toFixed(1)} dB delta)`),
          makeStatCard(sum.siSdrDb !== null ? `${sum.siSdrDb.toFixed(2)} dB` : `${sum.meanSnrDb.toFixed(1)} dB`, "keep", sum.siSdrDb !== null ? "Clear SI-SDR vs clean ref" : "Pulse mean SNR"),
          makeStatCard(sum.accentLabel, "", `${sum.speechSegments} speech segment(s)`),
          makeStatCard(`${sum.numSpeakers} speaker(s)`, "", `Total runtime: ${sum.elapsedMs} ms`),
        );
      }
      renderPulseTimeline(pulseMount, pulseOut);
      renderEchoPanel(echoMount, lastDiar, null);
      statusEl.className = "status-line ready";
      statusEl.textContent = `Completed Clear + Pulse + Echo locally in ${sum.elapsedMs} ms.`;
    });
  });
  verifyBtn?.addEventListener("click", () => {
    const clipA = lastClean || state.noisy, clipB = comparePcm || state.noisy;
    withProgress(verifyBtn, statusEl, progW, progF, 10, 10, async (onP) => {
      const echoDim = Number(dimSel?.value || 192);
      await echoEng.ensureLoaded(onP);
      const ver = await echoEng.verify(clipA, clipB, echoDim);
      renderEchoPanel(echoMount, lastDiar, ver);
      statusEl.className = "status-line ready";
      statusEl.textContent = `Echo ${echoDim}-d verify: cosine=${ver.cosineSimilarity.toFixed(4)} (${ver.sameSpeaker ? "SAME SPEAKER" : "DIFFERENT SPEAKERS"}).`;
    });
  });
}
