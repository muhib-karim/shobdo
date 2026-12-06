/**
 * Shobdo Offline IME content script: captures Alt+Shift+B to convert selected Banglish locally.
 * License: Apache-2.0
 */
if (typeof document !== "undefined") {
  document.addEventListener("keydown", (ev) => {
    if (ev.altKey && ev.shiftKey && ev.code === "KeyB") {
      const el = document.activeElement;
      if (el && ("value" in el) && typeof chrome !== "undefined" && chrome.runtime) {
        chrome.runtime.sendMessage({ type: "SHOBDO_IME_PING", text: String(el.value || "") });
      }
    }
  });
}
