/**
 * Offline Bangla Voice Typing controller: 16 kHz causal log-mel chunking + Ear streaming session hook.
 * License: Apache-2.0
 */
import { extractLogMel, resampleFir } from "../ear_frontend.js";

export function buildEarChunkFrames(pcm, srcSampleRate = 16000) {
  const pcm16 = srcSampleRate === 16000 ? pcm : resampleFir(pcm, srcSampleRate, 16000);
  return extractLogMel(pcm16);
}

if (typeof document !== "undefined") {
  const btn = document.getElementById("vt-toggle-btn");
  const status = document.getElementById("vt-status");
  let active = false;
  if (btn && status) {
    btn.addEventListener("click", () => {
      active = !active;
      btn.textContent = active ? "Stop Dictation" : "Start Dictation";
      status.textContent = active ? "Listening locally (16 kHz AudioWorklet ready)." : "Idle (offline mode).";
    });
  }
}
