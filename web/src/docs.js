/**
 * Shobdo Docs controller: clean copy-to-clipboard buttons for every code snippet.
 * License: Apache-2.0
 */

for (const btn of document.querySelectorAll("[data-copy]")) {
  btn.addEventListener("click", async () => {
    const pre = btn.closest(".code-block-wrap")?.querySelector("pre");
    if (!pre) return;
    try {
      await navigator.clipboard.writeText(pre.textContent || "");
      const old = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = old; }, 1400);
    } catch (_) {
      btn.textContent = "Select text";
    }
  });
}
