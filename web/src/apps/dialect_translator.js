/**
 * Offline Dialect Translator app controller: chains Normalizer + Sense <dialect> + Voice.
 * License: Apache-2.0
 */
import { normalizeText } from "../normalizer.js";
import { splitUtterances } from "../phonology.js";

export function prepareDialectPayload(rawText) {
  const cleaned = String(rawText || "").trim();
  if (!cleaned) return { mode: "<dialect>", text: "", clauses: [] };
  const normalized = normalizeText(cleaned);
  return { mode: "<dialect>", text: normalized, clauses: splitUtterances(normalized) };
}

if (typeof document !== "undefined") {
  const inp = document.getElementById("dialect-input");
  const out = document.getElementById("dialect-output");
  const btn = document.getElementById("dialect-run-btn");
  if (inp && out && btn) {
    btn.addEventListener("click", () => {
      const payload = prepareDialectPayload(inp.value);
      out.textContent = JSON.stringify(payload, null, 2);
    });
  }
}
