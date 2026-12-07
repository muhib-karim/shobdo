/**
 * Shobdo Offline IME MV3 background service worker: mode storage, offscreen routing, and local server fallback.
 * License: Apache-2.0
 */
const DEFAULT_MODE = "<mix>";
const ALLOWED_MODES = new Set([
  "<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>",
]);

if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.onMessage) {
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg) return false;
    if (msg.type === "SHOBDO_IME_PING") {
      const mode = ALLOWED_MODES.has(msg.mode) ? msg.mode : DEFAULT_MODE;
      sendResponse({ ok: true, mode, offline: true });
      return true;
    }
    if (msg.type === "SHOBDO_IME_TRANSLITERATE") {
      const mode = ALLOWED_MODES.has(msg.mode) ? msg.mode : DEFAULT_MODE;
      const text = String(msg.text || "").trim();
      if (!text) { sendResponse({ ok: true, output: "", mode }); return true; }
      fetch("http://127.0.0.1:8080/v1/sense", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, mode }),
      })
        .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
        .then((d) => sendResponse({ ok: true, output: d.output || text, mode, engine: "local-daemon" }))
        .catch(() => sendResponse({ ok: false, output: text, mode, error: "Start `shobdo serve` or open local Studio for offline decoding." }));
      return true;
    }
    return false;
  });
}
