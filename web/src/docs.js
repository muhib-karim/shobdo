/**
 * Shobdo Docs controller: clean copy-to-clipboard buttons for every code snippet.
 * License: Apache-2.0
 */

async function copyCode(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_) {}
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch (_) {}
  document.body.removeChild(ta);
  return ok;
}

for (const btn of document.querySelectorAll("[data-copy]")) {
  btn.addEventListener("click", async () => {
    const pre = btn.closest(".code-block-wrap")?.querySelector("pre");
    if (!pre) return;
    const old = btn.textContent;
    const ok = await copyCode(pre.textContent || "");
    btn.textContent = ok ? "Copied" : "Select text";
    setTimeout(() => { btn.textContent = old; }, 1400);
  });
}
