/**
 * Shobdo Offline IME MV3 popup controller (strict CSP: zero innerHTML, zero eval, addEventListener only).
 * Syncs Sense v2 mode selection and checks local shobdo serve via /v1/health + /v1/models.
 * License: Apache-2.0
 */
function setStatusText(el, message) {
  if (el) el.textContent = String(message || "");
}

function initImePopup() {
  if (typeof document === "undefined") return;
  const modeSel = document.getElementById("ime-mode-sel");
  const checkBtn = document.getElementById("ime-check-health");
  const statusEl = document.getElementById("ime-server-status");

  const hasChromeRuntime = typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.sendMessage;

  function refreshHealth() {
    if (!hasChromeRuntime) {
      setStatusText(statusEl, "Offline preview (load unpacked in Chrome MV3).");
      return;
    }
    setStatusText(statusEl, "Checking http://127.0.0.1:8080/v1/health ...");
    chrome.runtime.sendMessage({ type: "SHOBDO_IME_HEALTH" }, (resp) => {
      if (chrome.runtime.lastError || !resp || !resp.ok) {
        setStatusText(
          statusEl,
          (resp && resp.error) || "Server offline. Run `shobdo serve` on 127.0.0.1:8080."
        );
        return;
      }
      const h = resp.health || {};
      const loaded = Array.isArray(h.loaded_modalities) ? h.loaded_modalities.join(", ") || "lazy" : "ready";
      const modelCount = resp.models && Array.isArray(resp.models.data) ? resp.models.data.length : 0;
      setStatusText(
        statusEl,
        `Local server v${h.version || "1.0.0"} OK (${modelCount} modalities, loaded: ${loaded})`
      );
    });
  }

  if (modeSel) {
    if (hasChromeRuntime) {
      chrome.runtime.sendMessage({ type: "SHOBDO_IME_GET_MODE" }, (resp) => {
        if (!chrome.runtime.lastError && resp && resp.ok && resp.mode) {
          modeSel.value = resp.mode;
        }
      });
    }
    modeSel.addEventListener("change", () => {
      const nextMode = modeSel.value;
      if (hasChromeRuntime) {
        chrome.runtime.sendMessage({ type: "SHOBDO_IME_SET_MODE", mode: nextMode }, (resp) => {
          if (!chrome.runtime.lastError && resp && resp.ok) {
            setStatusText(statusEl, `Active mode saved: ${resp.mode}`);
          }
        });
      }
    });
  }

  if (checkBtn) {
    checkBtn.addEventListener("click", refreshHealth);
  }
  refreshHealth();
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initImePopup);
  } else {
    initImePopup();
  }
}
