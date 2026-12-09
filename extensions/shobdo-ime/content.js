/**
 * Shobdo Offline IME content script: Alt+Shift+B converts active input selection locally via Shobdo Sense v2.
 * Classic MV3 content script (no top-level ESM export, zero innerHTML/eval).
 * License: Apache-2.0
 */
if (typeof document !== "undefined") {
  document.addEventListener("keydown", (ev) => {
    if (!(ev.altKey && ev.shiftKey && ev.code === "KeyB")) return;
    const el = document.activeElement;
    if (!el || !("value" in el) || typeof chrome === "undefined" || !chrome.runtime) return;
    const start = el.selectionStart ?? 0;
    const end = el.selectionEnd ?? el.value.length;
    const selected = start !== end ? el.value.slice(start, end) : el.value;
    if (!selected.trim()) return;
    chrome.runtime.sendMessage({ type: "SHOBDO_IME_TRANSLITERATE", text: selected }, (resp) => {
      if (chrome.runtime.lastError) return;
      if (resp && resp.ok && resp.output) {
        if (start !== end) {
          el.value = el.value.slice(0, start) + resp.output + el.value.slice(end);
          const caret = start + resp.output.length;
          if (typeof el.setSelectionRange === "function") {
            el.setSelectionRange(caret, caret);
          }
        } else {
          el.value = resp.output;
        }
        el.dispatchEvent(new Event("input", { bubbles: true }));
      }
    });
  });
}
