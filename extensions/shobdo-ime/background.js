/**
 * Shobdo Offline IME MV3 background service worker (routes text to local offscreen ONNX runner).
 * License: Apache-2.0
 */
const DEFAULT_MODE = "<mix>";

if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.onMessage) {
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg && msg.type === "SHOBDO_IME_PING") {
      sendResponse({ ok: true, mode: msg.mode || DEFAULT_MODE, offline: true });
      return true;
    }
    return false;
  });
}
