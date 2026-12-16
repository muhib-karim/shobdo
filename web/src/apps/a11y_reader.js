/**
 * Offline Accessibility Bangla Document & Screen Reader. License: Apache-2.0
 */
import { normalizeText } from "../normalizer.js";
import { splitUtterances } from "../phonology.js";
import { validateImageLimits } from "../read_canvas.js";
import { ReadONNXEngine } from "../onnx_read.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "../onnx_voice.js";
import { reportDiagnostic } from "../shared.js";

if (typeof document !== "undefined") {
  const voice = new ShobdoVoiceEngine("../models"), $id = (id) => document.getElementById(id);
  const [fileEl, textEl, readBtn, statusEl, contrastBtn, sizeEl, audioWrap, audioEl] = ["a11y-file", "a11y-text", "a11y-read-btn", "a11y-status", "a11y-contrast-btn", "a11y-font-size", "a11y-audio-wrap", "a11y-audio"].map($id);
  let wavUrl = null;
  contrastBtn?.addEventListener("click", () => {
    const high = document.body.dataset.highContrast !== "1"; document.body.dataset.highContrast = high ? "1" : "0";
    document.body.style.background = high ? "#000000" : ""; document.body.style.color = high ? "#ffffff" : ""; contrastBtn.setAttribute("aria-pressed", high ? "true" : "false");
  });
  sizeEl && textEl && sizeEl.addEventListener("input", () => { textEl.style.fontSize = `${sizeEl.value}px`; });
  fileEl && textEl && fileEl.addEventListener("change", async () => {
    const f = fileEl.files?.[0]; if (!f) return;
    try {
      const bmp = await createImageBitmap(f); validateImageLimits(bmp.width, bmp.height, f.size);
      const c = Object.assign(document.createElement("canvas"), { width: bmp.width, height: bmp.height }), ctx = c.getContext("2d"); ctx.drawImage(bmp, 0, 0);
      const rgba = ctx.getImageData(0, 0, bmp.width, bmp.height).data, rgb = new Uint8Array(bmp.width * bmp.height * 3);
      for (let i = 0, j = 0; i < rgba.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; }
      if (typeof ort !== "undefined") {
        const mr = await fetch("../models/shobdo-read-meta.json");
        if (mr.ok) {
          const meta = await mr.json(); ort.env.wasm.numThreads = 1;
          const [detS, recS] = await Promise.all([ort.InferenceSession.create(`../models/${meta.det_file || "shobdo-read-det-int8.onnx"}`, { executionProviders: ["wasm"] }), ort.InferenceSession.create(`../models/${meta.rec_file || "shobdo-read-rec-int8.onnx"}`, { executionProviders: ["wasm"] })]);
          const lines = await new ReadONNXEngine(ort, detS, recS, { meta }).recognizeDocument(rgb, bmp.width, bmp.height, f.size);
          textEl.value = lines.map((l) => l.text).join("\n"); if (statusEl) statusEl.textContent = `Extracted ${lines.length} line(s) offline via Shobdo Read.`; return;
        }
      }
      if (statusEl) statusEl.textContent = `Validated ${bmp.width}x${bmp.height} document image locally (within 16 MP cap).`;
    } catch (err) { if (statusEl) statusEl.textContent = err.message || String(err); }
  });
  readBtn && textEl && readBtn.addEventListener("click", async () => {
    const clauses = splitUtterances(normalizeText(textEl.value)); if (!clauses.length) return; readBtn.disabled = true;
    const parts = []; let sr = 24000;
    try {
      for (let i = 0; i < clauses.length; i++) { if (statusEl) statusEl.textContent = `Reading clause ${i + 1}/${clauses.length} locally...`; const r = await voice.synthesize(clauses[i], { voice: "female", variant: "lite" }); parts.push(r.pcm); sr = r.sampleRate; }
      const merged = new Float32Array(parts.reduce((a, b) => a + b.length, 0)); for (let off = 0, i = 0; i < parts.length; i++) { merged.set(parts[i], off); off += parts[i].length; }
      if (wavUrl) URL.revokeObjectURL(wavUrl); wavUrl = URL.createObjectURL(encodeWavBlob(merged, sr));
      if (audioEl) { audioEl.src = wavUrl; audioEl.play().catch((e) => reportDiagnostic("a11y-play", e)); } if (audioWrap) audioWrap.hidden = false;
      if (statusEl) statusEl.textContent = `Playing ${(merged.length / sr).toFixed(2)}s spoken Bangla offline.`;
    } catch (err) { if (statusEl) statusEl.textContent = err.message || String(err); } finally { readBtn.disabled = false; }
  });
}
