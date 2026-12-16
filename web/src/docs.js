/**
 * Shobdo Docs Portal v2 controller: copy-to-clipboard buttons + offline client-side search.
 * License: Apache-2.0
 */
import { copyText, flashText, reportDiagnostic } from "./shared.js";

if (typeof document !== "undefined") {
  for (const btn of document.querySelectorAll("[data-copy]")) {
    btn.addEventListener("click", async () => { const pre = btn.closest(".code-block-wrap")?.querySelector("pre"); if (pre) flashText(btn, (await copyText(pre.textContent || "")) ? "Copied" : "Select text", 1400); });
  }
  const searchIn = document.getElementById("docs-search"), resultsList = document.getElementById("docs-search-results");
  if (searchIn && resultsList) {
    let entries = [];
    fetch("./assets/docs_index.json").then((r) => (r.ok ? r.json() : { entries: [] })).then((d) => { entries = Array.isArray(d.entries) ? d.entries : []; }).catch((e) => { reportDiagnostic("docs-index-fetch", e); entries = []; });
    searchIn.addEventListener("input", () => {
      const q = searchIn.value.trim().toLowerCase(); resultsList.textContent = ""; if (!q) return;
      for (const hit of entries.filter((e) => `${e.title} ${e.snippet} ${e.path}`.toLowerCase().includes(q)).slice(0, 6)) {
        const li = document.createElement("li"), a = document.createElement("a"); li.style.margin = "0.25rem 0"; a.href = hit.url; a.textContent = `[${hit.kind}] ${hit.title}`; li.appendChild(a); resultsList.appendChild(li);
      }
    });
  }
}
