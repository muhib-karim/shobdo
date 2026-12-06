/**
 * Offline Banglish & Code-Mix IME Sandbox powered by local Shobdo Sense INT8 ONNX.
 * License: Apache-2.0
 */
import { ShobdoSenseEngine } from "../onnx_sense.js";
import { copyText, flashText } from "../shared.js";

if (typeof document !== "undefined") {
  const sense = new ShobdoSenseEngine("../models");
  const modeSel = document.getElementById("ime-mode");
  const inp = document.getElementById("ime-input");
  const out = document.getElementById("ime-preview");
  const btn = document.getElementById("ime-decode-btn");
  const copyBtn = document.getElementById("ime-copy-btn");
  const status = document.getElementById("ime-status");
  let lastDecoded = "";

  async function runIme() {
    const raw = (inp?.value || "").trim();
    if (!raw || !out) return;
    if (btn) btn.disabled = true;
    const mode = modeSel?.value || "<mix>";
    if (status) { status.className = "status-line"; status.textContent = `Decoding ${mode} locally...`; }
    try {
      const res = await sense.run(raw, mode, {
        beamSize: 1,
        onToken: (partial) => { out.textContent = partial; },
      });
      lastDecoded = res.output || "";
      out.textContent = lastDecoded || "(empty)";
      if (status) { status.className = "status-line ready"; status.textContent = `${res.tokens} tokens in ${Math.round(res.totalMs)} ms (${res.tokensPerSec.toFixed(1)} tok/s, offline).`; }
    } catch (err) {
      if (status) { status.className = "status-line error"; status.textContent = err.message || String(err); }
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  if (btn) btn.addEventListener("click", runIme);
  if (inp) inp.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); runIme(); } });
  if (copyBtn) copyBtn.addEventListener("click", async () => { if (lastDecoded) flashText(copyBtn, (await copyText(lastDecoded)) ? "Copied" : "Copy failed", 1400); });
}
