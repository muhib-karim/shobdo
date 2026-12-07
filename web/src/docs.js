/**
 * Shobdo Docs Portal v2 controller: copy-to-clipboard buttons + offline client-side search.
 * License: Apache-2.0
 */
import { copyText, flashText } from "./shared.js";

if (typeof document !== "undefined") {
  for (const btn of document.querySelectorAll("[data-copy]")) {
    btn.addEventListener("click", async () => {
      const pre = btn.closest(".code-block-wrap")?.querySelector("pre");
      if (pre) flashText(btn, (await copyText(pre.textContent || "")) ? "Copied" : "Select text", 1400);
    });
  }

  const searchInput = document.getElementById("docs-search");
  const resultsList = document.getElementById("docs-search-results");
  if (searchInput && resultsList) {
    let indexEntries = [];
    fetch("./assets/docs_index.json")
      .then((r) => (r.ok ? r.json() : { entries: [] }))
      .then((data) => {
        indexEntries = Array.isArray(data.entries) ? data.entries : [];
      })
      .catch(() => {
        indexEntries = [];
      });

    searchInput.addEventListener("input", () => {
      const q = searchInput.value.trim().toLowerCase();
      resultsList.textContent = "";
      if (!q) return;
      const hits = indexEntries
        .filter((e) => `${e.title} ${e.snippet} ${e.path}`.toLowerCase().includes(q))
        .slice(0, 6);
      for (const hit of hits) {
        const li = document.createElement("li");
        li.style.margin = "0.25rem 0";
        const a = document.createElement("a");
        a.href = hit.url;
        a.textContent = `[${hit.kind}] ${hit.title}`;
        li.appendChild(a);
        resultsList.appendChild(li);
      }
    });
  }
}
