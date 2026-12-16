/**
 * Offline Dialect Translator app controller: live Shobdo Sense <dialect> + Shobdo Voice TTS. License: Apache-2.0
 */
import { normalizeText } from "../normalizer.js";
import { splitUtterances } from "../phonology.js";
import { ShobdoSenseEngine } from "../onnx_sense.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "../onnx_voice.js";
import { reportDiagnostic } from "../shared.js";

export function prepareDialectPayload(rawText) {
  const cleaned = String(rawText || "").trim(); if (!cleaned) return { mode: "<dialect>", text: "", clauses: [] };
  const normalized = normalizeText(cleaned); return { mode: "<dialect>", text: normalized, clauses: splitUtterances(normalized) };
}
export function parseDialectResult(raw) {
  const m = String(raw || "").match(/^\[([^\]]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$/);
  return m ? { region: m[1].trim(), standard: m[2].trim(), gloss: (m[3] || "").trim() } : { region: "", standard: String(raw || "").trim(), gloss: "" };
}

if (typeof document !== "undefined") {
  const sense = new ShobdoSenseEngine("../models"), voice = new ShobdoVoiceEngine("../models"), $id = (id) => document.getElementById(id);
  const [inp, out, regEl, glossEl, status, runBtn, speakBtn, audioWrap, audioEl] = ["dialect-input", "dialect-output", "dialect-region", "dialect-gloss", "dialect-status", "dialect-run-btn", "dialect-speak-btn", "dialect-audio-wrap", "dialect-audio"].map($id);
  let lastStandard = "", audioUrl = null;
  document.querySelectorAll("[data-dialect-sample]").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("[data-dialect-sample]").forEach((x) => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
    if (inp) inp.value = b.dataset.dialectSample || "";
  }));
  runBtn && inp && out && runBtn.addEventListener("click", async () => {
    const raw = inp.value.trim(); if (!raw) return; runBtn.disabled = true;
    if (status) { status.className = "status-line"; status.textContent = "Translating dialect locally via Shobdo Sense..."; }
    try {
      const res = await sense.run(raw, "<dialect>", { beamSize: 4, onToken: (p) => { out.textContent = parseDialectResult(p).standard || p; } }), p = parseDialectResult(res.output);
      lastStandard = p.standard || res.output; out.textContent = lastStandard;
      if (regEl) { regEl.textContent = p.region ? `Detected region: ${p.region}` : ""; regEl.hidden = !p.region; }
      if (glossEl) { glossEl.textContent = p.gloss ? `English gloss: ${p.gloss}` : ""; glossEl.hidden = !p.gloss; }
      if (speakBtn) speakBtn.hidden = !lastStandard; if (status) { status.className = "status-line ready"; status.textContent = `Translated in ${Math.round(res.totalMs)} ms locally (${res.tokensPerSec.toFixed(1)} tok/s).`; }
    } catch (err) { if (status) { status.className = "status-line error"; status.textContent = err.message || String(err); } } finally { runBtn.disabled = false; }
  });
  speakBtn && speakBtn.addEventListener("click", async () => {
    if (!lastStandard) return; speakBtn.disabled = true; if (status) status.textContent = "Synthesizing Standard Bangla locally via Shobdo Voice...";
    try {
      const res = await voice.synthesize(lastStandard, { voice: "female", variant: "lite" });
      if (audioUrl) URL.revokeObjectURL(audioUrl); audioUrl = URL.createObjectURL(encodeWavBlob(res.pcm, res.sampleRate));
      if (audioEl) { audioEl.src = audioUrl; audioEl.play().catch((e) => reportDiagnostic("dialect-play", e)); } if (audioWrap) audioWrap.hidden = false;
      if (status) { status.className = "status-line ready"; status.textContent = `Spoke ${res.audioSec.toFixed(2)}s audio in ${Math.round(res.wallMs)} ms (${res.rtf.toFixed(1)}x RT).`; }
    } catch (err) { if (status) { status.className = "status-line error"; status.textContent = err.message || String(err); } } finally { speakBtn.disabled = false; }
  });
}
