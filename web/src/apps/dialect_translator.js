/**
 * Offline Dialect Translator app controller: live Shobdo Sense <dialect> + Shobdo Voice TTS.
 * License: Apache-2.0
 */
import { normalizeText } from "../normalizer.js";
import { splitUtterances } from "../phonology.js";
import { ShobdoSenseEngine } from "../onnx_sense.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "../onnx_voice.js";
import { reportDiagnostic } from "../shared.js";

export function prepareDialectPayload(rawText) {
  const cleaned = String(rawText || "").trim();
  if (!cleaned) return { mode: "<dialect>", text: "", clauses: [] };
  const normalized = normalizeText(cleaned);
  return { mode: "<dialect>", text: normalized, clauses: splitUtterances(normalized) };
}

export function parseDialectResult(raw) {
  const m = String(raw || "").match(/^\[([^\]]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$/);
  if (m) return { region: m[1].trim(), standard: m[2].trim(), gloss: (m[3] || "").trim() };
  return { region: "", standard: String(raw || "").trim(), gloss: "" };
}

if (typeof document !== "undefined") {
  const sense = new ShobdoSenseEngine("../models");
  const voice = new ShobdoVoiceEngine("../models");
  const inp = document.getElementById("dialect-input");
  const out = document.getElementById("dialect-output");
  const regEl = document.getElementById("dialect-region");
  const glossEl = document.getElementById("dialect-gloss");
  const status = document.getElementById("dialect-status");
  const runBtn = document.getElementById("dialect-run-btn");
  const speakBtn = document.getElementById("dialect-speak-btn");
  const audioWrap = document.getElementById("dialect-audio-wrap");
  const audioEl = document.getElementById("dialect-audio");
  let lastStandard = "";
  let audioUrl = null;

  document.querySelectorAll("[data-dialect-sample]").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("[data-dialect-sample]").forEach((x) => x.setAttribute("aria-pressed", x === b ? "true" : "false"));
      if (inp) inp.value = b.dataset.dialectSample || "";
    });
  });

  if (runBtn && inp && out) {
    runBtn.addEventListener("click", async () => {
      const raw = inp.value.trim();
      if (!raw) return;
      runBtn.disabled = true;
      if (status) { status.className = "status-line"; status.textContent = "Translating dialect locally via Shobdo Sense..."; }
      try {
        const res = await sense.run(raw, "<dialect>", {
          beamSize: 4,
          onToken: (p) => { out.textContent = parseDialectResult(p).standard || p; },
        });
        const parsed = parseDialectResult(res.output);
        lastStandard = parsed.standard || res.output;
        out.textContent = lastStandard;
        if (regEl) { regEl.textContent = parsed.region ? `Detected region: ${parsed.region}` : ""; regEl.hidden = !parsed.region; }
        if (glossEl) { glossEl.textContent = parsed.gloss ? `English gloss: ${parsed.gloss}` : ""; glossEl.hidden = !parsed.gloss; }
        if (speakBtn) speakBtn.hidden = !lastStandard;
        if (status) { status.className = "status-line ready"; status.textContent = `Translated in ${Math.round(res.totalMs)} ms locally (${res.tokensPerSec.toFixed(1)} tok/s).`; }
      } catch (err) {
        if (status) { status.className = "status-line error"; status.textContent = err.message || String(err); }
      } finally {
        runBtn.disabled = false;
      }
    });
  }

  if (speakBtn) {
    speakBtn.addEventListener("click", async () => {
      if (!lastStandard) return;
      speakBtn.disabled = true;
      if (status) status.textContent = "Synthesizing Standard Bangla locally via Shobdo Voice...";
      try {
        const res = await voice.synthesize(lastStandard, { voice: "female", variant: "lite" });
        if (audioUrl) URL.revokeObjectURL(audioUrl);
        audioUrl = URL.createObjectURL(encodeWavBlob(res.pcm, res.sampleRate));
        if (audioEl) { audioEl.src = audioUrl; audioEl.play().catch((e) => reportDiagnostic("dialect-play", e)); }
        if (audioWrap) audioWrap.hidden = false;
        if (status) { status.className = "status-line ready"; status.textContent = `Spoke ${res.audioSec.toFixed(2)}s audio in ${Math.round(res.wallMs)} ms (${res.rtf.toFixed(1)}x RT).`; }
      } catch (err) {
        if (status) { status.className = "status-line error"; status.textContent = err.message || String(err); }
      } finally {
        speakBtn.disabled = false;
      }
    });
  }
}
