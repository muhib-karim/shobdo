/**
 * Offline Bangla Voice Typing controller: 16 kHz causal log-mel chunking + Ear streaming ONNX + Sense <fix> polish.
 * License: Apache-2.0
 */
import { extractLogMel, resampleFir } from "../ear_frontend.js";
import { EarONNXEngine } from "../onnx_ear.js";
import { ShobdoSenseEngine } from "../onnx_sense.js";
import { copyText, flashText, reportDiagnostic } from "../shared.js";

export function buildEarChunkFrames(pcm, srcSampleRate = 16000) {
  const pcm16 = srcSampleRate === 16000 ? pcm : resampleFir(pcm, srcSampleRate, 16000);
  return extractLogMel(pcm16);
}

if (typeof document !== "undefined") {
  const sense = new ShobdoSenseEngine("../models");
  const btn = document.getElementById("vt-toggle-btn");
  const polishBtn = document.getElementById("vt-polish-btn");
  const copyBtn = document.getElementById("vt-copy-btn");
  const txEl = document.getElementById("vt-transcript");
  const status = document.getElementById("vt-status");
  let active = false, stream = null, ctx = null, earEngine = null, sessionId = 0, earQueue = Promise.resolve();

  function enqueueEar(fn) {
    const next = earQueue.then(fn);
    earQueue = next.catch((e) => { reportDiagnostic("vt-queue", e); return null; });
    return next;
  }

  async function ensureEar() {
    if (earEngine) return earEngine;
    if (typeof ort === "undefined") return null;
    try {
      const mr = await fetch("../models/shobdo-ear-meta.json");
      if (!mr.ok) return null;
      const meta = await mr.json();
      ort.env.wasm.numThreads = 1;
      const sess = await ort.InferenceSession.create(`../models/${meta.onnx_file || "shobdo-ear-fc22-int8.onnx"}`, { executionProviders: ["wasm"] });
      earEngine = new EarONNXEngine(ort, sess, meta);
      return earEngine;
    } catch (err) {
      reportDiagnostic("vt-ear-load", err);
      return null;
    }
  }

  if (btn && status) {
    btn.addEventListener("click", async () => {
      if (active) {
        active = false;
        sessionId++;
        btn.textContent = "Start Dictation";
        stream?.getTracks().forEach((t) => t.stop());
        ctx?.close().catch((e) => reportDiagnostic("vt-close", e));
        stream = ctx = null;
        enqueueEar(() => { earEngine?.reset(); });
        status.textContent = "Stopped (offline mode).";
        return;
      }
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
        ctx = new (window.AudioContext || window.webkitAudioContext)();
        const sampleRate = ctx.sampleRate;
        const sid = ++sessionId;
        const src = ctx.createMediaStreamSource(stream);
        const proc = ctx.createScriptProcessor(4096, 1, 1);
        const eng = await ensureEar();
        if (eng) enqueueEar(() => { eng.reset(); });
        const chunks = [];
        let n = 0;
        proc.onaudioprocess = (ev) => {
          if (!active || sid !== sessionId) return;
          const pcm = new Float32Array(ev.inputBuffer.getChannelData(0));
          chunks.push(pcm); n += pcm.length;
          if (n >= sampleRate * 0.64) {
            const merged = new Float32Array(n);
            let off = 0;
            for (const c of chunks) { merged.set(c, off); off += c.length; }
            chunks.length = 0; n = 0;
            if (eng) {
              enqueueEar(async () => {
                if (!active || sid !== sessionId) return;
                const r = await eng.pushAudioChunk(merged, sampleRate);
                if (r.text && txEl) txEl.value = r.text;
              }).catch((e) => reportDiagnostic("vt-chunk", e));
            } else {
              const { frames } = buildEarChunkFrames(merged, sampleRate);
              status.textContent = `Listening locally: ${frames} causal log-mel frames/chunk (awaiting Ear ONNX shard).`;
            }
          }
        };
        src.connect(proc); proc.connect(ctx.destination);
        active = true;
        btn.textContent = "Stop Dictation";
        status.textContent = eng ? "Listening locally with ShobdoEar-FC22 INT8 ONNX..." : "Listening locally (16 kHz FIR + 80-mel frontend active)...";
      } catch (err) {
        status.textContent = err.message || "Microphone permission denied.";
      }
    });
  }

  if (polishBtn && txEl && status) {
    polishBtn.addEventListener("click", async () => {
      const raw = txEl.value.trim();
      if (!raw) return;
      polishBtn.disabled = true;
      status.textContent = "Polishing transcript locally with Shobdo Sense <fix>...";
      try {
        const res = await sense.run(raw, "<fix>", { beamSize: 4 });
        txEl.value = res.output || raw;
        status.textContent = `Polished locally in ${Math.round(res.totalMs)} ms.`;
      } catch (err) {
        status.textContent = err.message || String(err);
      } finally {
        polishBtn.disabled = false;
      }
    });
  }

  if (copyBtn && txEl) {
    copyBtn.addEventListener("click", async () => { flashText(copyBtn, (await copyText(txEl.value)) ? "Copied" : "Copy failed", 1400); });
  }
}
