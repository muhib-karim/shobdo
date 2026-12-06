/**
 * Offline Bangla Audiobook Narrator controller: 10-stage normalization + SSML-Lite + clause splitting.
 * License: Apache-2.0
 */
import { normalizeText } from "../normalizer.js";
import { splitUtterances } from "../phonology.js";
import { parseSsmlLite } from "../ssml.js";

export function planNarrationSegments(rawText) {
  const segments = parseSsmlLite(String(rawText || ""));
  const planned = [];
  for (const seg of segments) {
    const norm = normalizeText(seg.text || "");
    for (const clause of splitUtterances(norm)) {
      planned.push({ text: clause, speed: seg.speed ?? 1.0, pauseMs: seg.pauseMs ?? 0 });
    }
  }
  return planned;
}

if (typeof document !== "undefined") {
  const inp = document.getElementById("narrator-text");
  const out = document.getElementById("narrator-clauses");
  const btn = document.getElementById("narrator-preview-btn");
  if (inp && out && btn) {
    btn.addEventListener("click", () => {
      out.textContent = JSON.stringify(planNarrationSegments(inp.value), null, 2);
    });
  }
}
