/**
 * Offline Bangla Voice Typing controller: 16 kHz causal log-mel + Ear ONNX + Sense <fix>. License: Apache-2.0
 */
import { extractLogMel, resampleFir } from "../ear_frontend.js";
import { EarONNXEngine } from "../onnx_ear.js";
import { ShobdoSenseEngine } from "../onnx_sense.js";
import { copyText, flashText, reportDiagnostic } from "../shared.js";

export function buildEarChunkFrames(pcm, srcSampleRate = 16000) {
  return extractLogMel(srcSampleRate === 16000 ? pcm : resampleFir(pcm, srcSampleRate, 16000));
}

if (typeof document !== "undefined") {
  const sense = new ShobdoSenseEngine("../models"), $id = (id) => document.getElementById(id);
  const [btn, polishBtn, copyBtn, txEl, status] = ["vt-toggle-btn", "vt-polish-btn", "vt-copy-btn", "vt-transcript", "vt-status"].map($id);
  let active = false, stream = null, ctx = null, earEngine = null, sessionId = 0, earQueue = Promise.resolve();
  const enqueueEar = (fn) => (earQueue = earQueue.then(fn).catch((e) => { reportDiagnostic("vt-queue", e); return null; }));
  const ensureEar = async () => {
    if (earEngine || typeof ort === "undefined") return earEngine;
    try {
      const mr = await fetch("../models/shobdo-ear-meta.json"); if (!mr.ok) return null;
      const meta = await mr.json(); ort.env.wasm.numThreads = 1;
      earEngine = new EarONNXEngine(ort, await ort.InferenceSession.create(`../models/${meta.onnx_file || "shobdo-ear-fc22-int8.onnx"}`, { executionProviders: ["wasm"] }), meta);
      return earEngine;
    } catch (err) { reportDiagnostic("vt-ear-load", err); return null; }
  };
  btn && status && btn.addEventListener("click", async () => {
    if (active) {
      active = false; sessionId++; btn.textContent = "Start Dictation";
      stream?.getTracks().forEach((t) => t.stop()); ctx?.close().catch((e) => reportDiagnostic("vt-close", e)); stream = ctx = null;
      enqueueEar(() => { earEngine?.reset(); }); status.textContent = "Stopped (offline mode)."; return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
      ctx = new (window.AudioContext || window.webkitAudioContext)();
      const sr = ctx.sampleRate, sid = ++sessionId, src = ctx.createMediaStreamSource(stream), proc = ctx.createScriptProcessor(4096, 1, 1), eng = await ensureEar(), chunks = [];
      let n = 0; if (eng) enqueueEar(() => { eng.reset(); });
      proc.addEventListener("audioprocess", (ev) => {
        if (!active || sid !== sessionId) return;
        const pcm = new Float32Array(ev.inputBuffer.getChannelData(0)); chunks.push(pcm); n += pcm.length;
        if (n >= sr * 0.64) {
          const merged = new Float32Array(n); for (let off = 0, i = 0; i < chunks.length; i++) { merged.set(chunks[i], off); off += chunks[i].length; }
          chunks.length = 0; n = 0;
          if (eng) enqueueEar(async () => { if (!active || sid !== sessionId) return; const r = await eng.pushAudioChunk(merged, sr); if (r.text && txEl) txEl.value = r.text; }).catch((e) => reportDiagnostic("vt-chunk", e));
          else status.textContent = `Listening locally: ${buildEarChunkFrames(merged, sr).frames} causal log-mel frames/chunk (awaiting Ear ONNX shard).`;
        }
      });
      src.connect(proc); proc.connect(ctx.destination); active = true; btn.textContent = "Stop Dictation";
      status.textContent = eng ? "Listening locally with ShobdoEar-FC22 INT8 ONNX..." : "Listening locally (16 kHz FIR + 80-mel frontend active)...";
    } catch (err) { status.textContent = err.message || "Microphone permission denied."; }
  });
  polishBtn && txEl && status && polishBtn.addEventListener("click", async () => {
    const raw = txEl.value.trim(); if (!raw) return; polishBtn.disabled = true; status.textContent = "Polishing transcript locally with Shobdo Sense <fix>...";
    try { const res = await sense.run(raw, "<fix>", { beamSize: 4 }); txEl.value = res.output || raw; status.textContent = `Polished locally in ${Math.round(res.totalMs)} ms.`; }
    catch (err) { status.textContent = err.message || String(err); } finally { polishBtn.disabled = false; }
  });
  copyBtn && txEl && copyBtn.addEventListener("click", async () => { flashText(copyBtn, (await copyText(txEl.value)) ? "Copied" : "Copy failed", 1400); });
}
