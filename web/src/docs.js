/**
 * Shobdo Docs controller: copy-to-clipboard buttons for code snippets.
 * License: Apache-2.0
 */
import { copyText, flashText } from "./shared.js";

for (const btn of document.querySelectorAll("[data-copy]")) {
  btn.addEventListener("click", async () => {
    const pre = btn.closest(".code-block-wrap")?.querySelector("pre");
    if (pre) flashText(btn, (await copyText(pre.textContent || "")) ? "Copied" : "Select text", 1400);
  });
}
