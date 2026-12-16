/**
 * Offline Bangla Audiobook Narrator controller: 10-stage normalization + SSML-Lite + WAV export. License: Apache-2.0
 */
import { normalizeText } from "../normalizer.js";
import { splitUtterances } from "../phonology.js";
import { parseSSML } from "../ssml.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "../onnx_voice.js";
import { reportDiagnostic } from "../shared.js";

export function planNarrationSegments(rawText) {
  const planned = [];
  for (const seg of parseSSML(String(rawText || ""))) {
    const pauseMs = Number(seg.break_ms ?? seg.pauseMs ?? 0), speed = Number(seg.rate ?? seg.speed ?? 1.0), norm = normalizeText(seg.text || "");
    if (!norm && pauseMs) { planned.push({ text: "", speed: 1.0, pauseMs }); continue; }
    for (const clause of splitUtterances(norm)) planned.push({ text: clause, speed, pauseMs: 0 });
  }
  return planned;
}

if (typeof document !== "undefined") {
  const voiceEngine = new ShobdoVoiceEngine("../models"), $id = (id) => document.getElementById(id);
  const [inp, listEl, prevBtn, expBtn, status, audioWrap, audioEl, dlEl, voiceSel, varSel] = ["narrator-text", "narrator-clauses", "narrator-preview-btn", "narrator-export-btn", "narrator-status", "narrator-audio-wrap", "narrator-audio", "narrator-download", "narrator-voice", "narrator-variant"].map($id);
  let wavUrl = null;
  const renderPlan = (segs) => {
    if (!listEl) return; listEl.textContent = "";
    for (const s of segs) { const li = document.createElement("li"); li.textContent = s.text ? `${s.text} (rate ${s.speed.toFixed(2)}x${s.pauseMs ? `, +${s.pauseMs}ms pause` : ""})` : `[Pause ${s.pauseMs} ms]`; listEl.appendChild(li); }
  };
  prevBtn && inp && prevBtn.addEventListener("click", () => { const segs = planNarrationSegments(inp.value); renderPlan(segs); if (status) { status.className = "status-line ready"; status.textContent = `Planned ${segs.length} normalized narration segment(s).`; } });
  expBtn && inp && expBtn.addEventListener("click", async () => {
    const segs = planNarrationSegments(inp.value); if (!segs.length) return; renderPlan(segs); expBtn.disabled = true;
    const parts = [], t0 = performance.now(); let sr = 24000;
    try {
      for (let i = 0; i < segs.length; i++) {
        const s = segs[i]; if (status) { status.className = "status-line"; status.textContent = `Synthesizing segment ${i + 1}/${segs.length} locally...`; }
        if (s.text) { const res = await voiceEngine.synthesize(s.text, { voice: voiceSel?.value || "in_female", variant: varSel?.value || "v2-lite-int8", speed: s.speed || 1.0 }); parts.push(res.pcm); sr = res.sampleRate; }
        if (s.pauseMs > 0) parts.push(new Float32Array(Math.round((s.pauseMs / 1000) * sr)));
      }
      const merged = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
      for (let off = 0, i = 0; i < parts.length; i++) { merged.set(parts[i], off); off += parts[i].length; }
      if (wavUrl) URL.revokeObjectURL(wavUrl); wavUrl = URL.createObjectURL(encodeWavBlob(merged, sr));
      if (audioEl) { audioEl.src = wavUrl; audioEl.play().catch((e) => reportDiagnostic("narrator-play", e)); }
      if (dlEl) dlEl.href = wavUrl; if (audioWrap) audioWrap.hidden = false;
      if (status) { status.className = "status-line ready"; status.textContent = `Rendered ${(merged.length / sr).toFixed(2)}s audiobook (${segs.length} segments) in ${Math.round(performance.now() - t0)} ms locally.`; }
    } catch (err) { if (status) { status.className = "status-line error"; status.textContent = err.message || String(err); } } finally { expBtn.disabled = false; }
  });
}
