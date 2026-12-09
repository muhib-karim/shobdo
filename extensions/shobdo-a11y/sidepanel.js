/**
 * Shobdo Accessibility Reader MV3 side panel controller.
 * Strict CSP compliance: zero innerHTML/outerHTML/eval/Function, textContent + addEventListener only.
 * Connects strictly to local loopback shobdo serve (127.0.0.1:8080):
 * /v1/health, /v1/models, /v1/audio/speech (Voice v2.0), and /v1/pipeline/ocr-to-speech (Read v2.1 + CalibratedRepairGuard).
 * License: Apache-2.0
 */
const A11Y_SERVER_ORIGIN = "http://127.0.0.1:8080";
const A11Y_MAX_IMAGE_BYTES = 10_000_000;
const ALLOWED_VOICES = new Set(["bd_female", "bd_male", "in_female", "in_male"]);

let activeAudio = null;
let activeAudioUrl = null;

function setPlainText(el, msg) {
  if (el) el.textContent = String(msg || "");
}

function stopPlayback() {
  if (activeAudio) {
    activeAudio.pause();
    activeAudio = null;
  }
  if (activeAudioUrl && typeof URL !== "undefined" && URL.revokeObjectURL) {
    URL.revokeObjectURL(activeAudioUrl);
    activeAudioUrl = null;
  }
}

function playWavBlob(blob, statusEl) {
  stopPlayback();
  activeAudioUrl = URL.createObjectURL(blob);
  const audio = new Audio(activeAudioUrl);
  activeAudio = audio;
  const cleanup = () => {
    if (activeAudioUrl) {
      URL.revokeObjectURL(activeAudioUrl);
      activeAudioUrl = null;
    }
    if (activeAudio === audio) activeAudio = null;
  };
  audio.addEventListener("ended", cleanup, { once: true });
  audio.addEventListener("error", () => {
    cleanup();
    setPlainText(statusEl, "Audio playback failed.");
  }, { once: true });
  return audio.play();
}

function bytesToBase64(bytes) {
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

function base64ToBlob(b64, mimeType) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mimeType });
}

async function checkLocalServerHealth(statusEl) {
  setPlainText(statusEl, `Checking ${A11Y_SERVER_ORIGIN}/v1/health ...`);
  try {
    const [hResp, mResp] = await Promise.all([
      fetch(`${A11Y_SERVER_ORIGIN}/v1/health`, { method: "GET" }),
      fetch(`${A11Y_SERVER_ORIGIN}/v1/models`, { method: "GET" }),
    ]);
    if (!hResp.ok) throw new Error(`HTTP ${hResp.status}`);
    const health = await hResp.json();
    const models = mResp.ok ? await mResp.json() : null;
    const loaded = Array.isArray(health.loaded_modalities) ? health.loaded_modalities.join(", ") || "lazy" : "ready";
    const count = models && Array.isArray(models.data) ? models.data.length : 0;
    setPlainText(
      statusEl,
      `Local server v${health.version || "1.0.0"} OK (${count} modalities, loaded: ${loaded})`
    );
  } catch (_err) {
    setPlainText(statusEl, "Server offline. Start `shobdo serve` on 127.0.0.1:8080.");
  }
}

async function synthesizeSpeech(text, voice, statusEl, previewEl) {
  const safeVoice = ALLOWED_VOICES.has(voice) ? voice : "bd_female";
  setPlainText(previewEl, text);
  setPlainText(statusEl, `Synthesizing 24 kHz Voice v2.0 (${safeVoice})...`);
  const resp = await fetch(`${A11Y_SERVER_ORIGIN}/v1/audio/speech`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input: text, voice: safeVoice, speed: 1.0 }),
  });
  if (!resp.ok) throw new Error(`Voice HTTP ${resp.status}`);
  const wavBlob = await resp.blob();
  await playWavBlob(wavBlob, statusEl);
  setPlainText(statusEl, `Playing 24 kHz audio locally (${safeVoice}).`);
}

function queryActiveSelection(callback) {
  if (typeof chrome === "undefined" || !chrome.tabs || !chrome.tabs.query) {
    callback(null, "Chrome tabs API unavailable outside MV3 side panel.");
    return;
  }
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    const tab = tabs && tabs[0];
    if (!tab || typeof tab.id !== "number") {
      callback(null, "No active browser tab found.");
      return;
    }
    chrome.tabs.sendMessage(tab.id, { type: "SHOBDO_A11Y_EXTRACT" }, (resp) => {
      if (chrome.runtime.lastError || !resp || !resp.ok) {
        callback(null, "Reload the page so the Bangla reader content script is active.");
        return;
      }
      const chosen = resp.selection || (Array.isArray(resp.paragraphs) && resp.paragraphs[0]) || "";
      if (!chosen) {
        callback(null, "No Bangla selection or paragraph detected on this page.");
        return;
      }
      callback(chosen, null);
    });
  });
}

function initA11ySidePanel() {
  if (typeof document === "undefined") return;
  const voiceSel = document.getElementById("a11y-voice-sel");
  const speakBtn = document.getElementById("a11y-speak-sel");
  const ocrFile = document.getElementById("a11y-ocr-file");
  const ocrBtn = document.getElementById("a11y-ocr-speak");
  const healthBtn = document.getElementById("a11y-check-health");
  const statusEl = document.getElementById("a11y-status");
  const previewEl = document.getElementById("a11y-preview");

  if (speakBtn) {
    speakBtn.addEventListener("click", () => {
      const voice = voiceSel ? voiceSel.value : "bd_female";
      queryActiveSelection((text, err) => {
        if (err || !text) {
          setPlainText(statusEl, err || "No Bangla text selected.");
          return;
        }
        synthesizeSpeech(text, voice, statusEl, previewEl).catch((e) => {
          setPlainText(statusEl, `Speech failed: ${e.message}. Start \`shobdo serve\`.`);
        });
      });
    });
  }

  if (ocrBtn) {
    ocrBtn.addEventListener("click", async () => {
      const file = ocrFile && ocrFile.files && ocrFile.files[0];
      if (!file) {
        setPlainText(statusEl, "Select a PNG/JPEG/WebP image first.");
        return;
      }
      if (file.size <= 0 || file.size > A11Y_MAX_IMAGE_BYTES) {
        setPlainText(statusEl, "Image rejected by fail-closed 10 MB safety cap.");
        return;
      }
      const voice = voiceSel && ALLOWED_VOICES.has(voiceSel.value) ? voiceSel.value : "bd_female";
      setPlainText(statusEl, "Running Read v2.1 OCR + CalibratedRepairGuard + Voice v2.0...");
      try {
        const bytes = new Uint8Array(await file.arrayBuffer());
        const resp = await fetch(`${A11Y_SERVER_ORIGIN}/v1/pipeline/ocr-to-speech`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_b64: bytesToBase64(bytes),
            voice,
            speed: 1.0,
            use_repair_guard: true,
            response_format: "json",
          }),
        });
        if (!resp.ok) throw new Error(`OCR pipeline HTTP ${resp.status}`);
        const data = await resp.json();
        setPlainText(previewEl, data.text || data.raw_text || "(No Bangla text detected)");
        if (data.audio_wav_b64) {
          await playWavBlob(base64ToBlob(data.audio_wav_b64, "audio/wav"), statusEl);
          setPlainText(statusEl, `OCR complete (${(data.lines || []).length} lines); playing audio locally.`);
        } else {
          setPlainText(statusEl, "OCR complete (no audio emitted).");
        }
      } catch (e) {
        setPlainText(statusEl, `OCR-to-speech failed: ${e.message}. Start \`shobdo serve\`.`);
      }
    });
  }

  if (healthBtn) {
    healthBtn.addEventListener("click", () => {
      checkLocalServerHealth(statusEl);
    });
  }
  checkLocalServerHealth(statusEl);
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initA11ySidePanel);
  } else {
    initA11ySidePanel();
  }
}
