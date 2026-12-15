/**
 * Zero-dependency strict-CSP Full-Duplex Studio controller and telemetry helpers for Shobdo.
 * Coordinates Pulse streaming VAD hysteresis, TTS barge-in cancellation, and deterministic
 * SVG sparkline rendering using pure DOM APIs and zero external network dependencies.
 * License: Apache-2.0
 */

export const DUPLEX_DEFAULT_CONFIG = Object.freeze({
  inputSampleRate: 16000,
  outputSampleRate: 24000,
  frameMs: 20,
  onsetThreshold: 0.55,
  offsetThreshold: 0.35,
  endpointThreshold: 0.65,
  minSpeechMs: 120,
  hangoverMs: 400,
  bargeInMs: 100,
  useKn3Lm: true,
});

export const DUPLEX_STATES = Object.freeze([
  "idle",
  "listening",
  "thinking",
  "speaking",
  "barge_in",
]);

function clampFinite(val, lo, hi, fallback = lo) {
  const num = Number(val);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(hi, Math.max(lo, num));
}

function escapeXml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function computeAudioRmsDb(samples) {
  if (!samples || typeof samples.length !== "number" || samples.length === 0) {
    return -90.0;
  }
  let sumSq = 0.0;
  let count = 0;
  for (let i = 0; i < samples.length; i += 1) {
    const v = Number(samples[i]);
    if (Number.isFinite(v)) {
      sumSq += v * v;
      count += 1;
    }
  }
  if (count === 0) return -90.0;
  const rms = Math.sqrt(sumSq / count);
  const db = 20.0 * Math.log10(Math.max(rms, 1e-4));
  return Math.round(clampFinite(db, -90.0, 0.0, -90.0) * 100) / 100;
}

export function formatDuplexTelemetry(turn) {
  const safe = turn && typeof turn === "object" ? turn : {};
  const lat = safe.latency && typeof safe.latency === "object" ? safe.latency : {};
  const vadMs = clampFinite(lat.vad_ms ?? lat.vadMs, 0, 60000, 0);
  const asrMs = clampFinite(lat.asr_ms ?? lat.asrMs, 0, 60000, 0);
  const senseMs = clampFinite(lat.sense_ms ?? lat.senseMs, 0, 60000, 0);
  const ttsFirstMs = clampFinite(lat.tts_first_audio_ms ?? lat.ttsFirstAudioMs, 0, 60000, 0);
  const totalTurnMs = clampFinite(
    lat.total_turn_ms ?? lat.totalTurnMs,
    0,
    120000,
    Math.round((vadMs + asrMs + senseMs + ttsFirstMs) * 100) / 100
  );
  const accentLabel = String(safe.accent_label ?? safe.accentLabel ?? "standard_bd");
  const snrDb = clampFinite(safe.mean_snr_db ?? safe.meanSnrDb, -30, 60, 0);
  const bargeIn = Boolean(safe.interrupted_by_barge_in ?? safe.interruptedByBargeIn);
  const summaryText = [
    `Accent: ${accentLabel}`,
    `SNR: ${snrDb.toFixed(1)} dB`,
    `VAD: ${vadMs.toFixed(1)} ms`,
    `ASR: ${asrMs.toFixed(1)} ms`,
    `Sense: ${senseMs.toFixed(1)} ms`,
    `TTS 1st: ${ttsFirstMs.toFixed(1)} ms`,
    `Turn: ${totalTurnMs.toFixed(1)} ms`,
    bargeIn ? "Barge-In: YES" : "Barge-In: no",
  ].join(" | ");

  return {
    accentLabel,
    snrDb,
    vadMs,
    asrMs,
    senseMs,
    ttsFirstMs,
    totalTurnMs,
    bargeIn,
    summaryText,
  };
}

export function renderDuplexSparklineSvg(points, opts = {}) {
  const width = Math.max(80, Math.trunc(Number(opts.width) || 320));
  const height = Math.max(32, Math.trunc(Number(opts.height) || 72));
  const stroke = String(opts.stroke || "#38BDF8");
  const bg = String(opts.background || "#0B1020");
  const thresh = clampFinite(opts.threshold, 0.0, 1.0, 0.55);
  const values = Array.isArray(points)
    ? points.map((p) => clampFinite(p, 0.0, 1.0, 0.0))
    : [];

  const pad = 6;
  const innerW = width - pad * 2;
  const innerH = height - pad * 2;
  const threshY = (pad + innerH * (1.0 - thresh)).toFixed(1);

  let polyline = "";
  if (values.length === 1) {
    const y = (pad + innerH * (1.0 - values[0])).toFixed(1);
    polyline = `<line x1="${pad}" y1="${y}" x2="${width - pad}" y2="${y}" stroke="${escapeXml(stroke)}" stroke-width="2" />`;
  } else if (values.length > 1) {
    const pts = values
      .map((v, idx) => {
        const x = pad + (idx / (values.length - 1)) * innerW;
        const y = pad + innerH * (1.0 - v);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
    polyline = `<polyline fill="none" stroke="${escapeXml(stroke)}" stroke-width="2" points="${pts}" />`;
  }

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="Pulse VAD speech probability">`,
    `<rect x="0" y="0" width="${width}" height="${height}" rx="8" fill="${escapeXml(bg)}" />`,
    `<line x1="${pad}" y1="${threshY}" x2="${width - pad}" y2="${threshY}" stroke="#F59E0B" stroke-width="1" stroke-dasharray="4 3" />`,
    polyline,
    "</svg>",
  ].join("");
}

export function createDuplexController(opts = {}) {
  const config = { ...DUPLEX_DEFAULT_CONFIG, ...(opts.config || {}) };
  const onBargeIn = typeof opts.onBargeIn === "function" ? opts.onBargeIn : null;
  const onStateChange = typeof opts.onStateChange === "function" ? opts.onStateChange : null;

  let state = "idle";
  let isSpeakingTts = false;
  let speechFrames = 0;
  let silenceFrames = 0;
  let bargeInFrames = 0;
  let turnsCompleted = 0;
  let bargeInCount = 0;
  let probHistory = [];
  let lastSummary = null;

  const minSpeechFrames = Math.max(1, Math.round(config.minSpeechMs / config.frameMs));
  const hangoverFrames = Math.max(1, Math.round(config.hangoverMs / config.frameMs));
  const minBargeInFrames = Math.max(1, Math.round(config.bargeInMs / config.frameMs));

  function setState(next) {
    if (state !== next) {
      state = next;
      if (onStateChange) onStateChange(next);
    }
  }

  function pushProb(p) {
    probHistory.push(p);
    if (probHistory.length > 80) {
      probHistory = probHistory.slice(probHistory.length - 80);
    }
  }

  return {
    config,
    getState: () => state,
    getStats: () => ({
      state,
      isSpeakingTts,
      turnsCompleted,
      bargeInCount,
      historyLength: probHistory.length,
      lastSummary,
    }),
    getProbHistory: () => [...probHistory],
    beginTtsPlayback() {
      isSpeakingTts = true;
      bargeInFrames = 0;
      setState("speaking");
    },
    endTtsPlayback() {
      isSpeakingTts = false;
      bargeInFrames = 0;
      if (state === "speaking") setState("idle");
    },
    ingestFrame({ speechProb = 0, samples = null } = {}) {
      const prob = clampFinite(speechProb, 0.0, 1.0, 0.0);
      const rmsDb = samples ? computeAudioRmsDb(samples) : null;
      pushProb(prob);

      if (isSpeakingTts) {
        if (prob >= config.onsetThreshold) {
          bargeInFrames += 1;
          if (bargeInFrames >= minBargeInFrames) {
            isSpeakingTts = false;
            bargeInCount += 1;
            speechFrames = bargeInFrames;
            silenceFrames = 0;
            setState("barge_in");
            if (onBargeIn) {
              onBargeIn({ reason: "user_barge_in", speechProb: prob, rmsDb });
            }
            return { event: "barge_in", state, speechProb: prob, rmsDb };
          }
        } else {
          bargeInFrames = 0;
        }
        return { event: "speaking", state, speechProb: prob, rmsDb };
      }

      if (state === "idle") {
        if (prob >= config.onsetThreshold) {
          speechFrames += 1;
          if (speechFrames >= minSpeechFrames) {
            silenceFrames = 0;
            setState("listening");
            return { event: "onset", state, speechProb: prob, rmsDb };
          }
        } else {
          speechFrames = 0;
        }
        return { event: "silence", state, speechProb: prob, rmsDb };
      }

      if (state === "listening" || state === "barge_in") {
        if (prob >= config.offsetThreshold) {
          speechFrames += 1;
          silenceFrames = 0;
          if (state === "barge_in") setState("listening");
          return { event: "speech", state, speechProb: prob, rmsDb };
        }
        silenceFrames += 1;
        if (silenceFrames >= hangoverFrames) {
          speechFrames = 0;
          silenceFrames = 0;
          setState("thinking");
          return { event: "endpoint", state, speechProb: prob, rmsDb };
        }
        return { event: "hangover", state, speechProb: prob, rmsDb };
      }

      return { event: state, state, speechProb: prob, rmsDb };
    },
    recordTurnResult(turn, statusEl = null) {
      turnsCompleted += 1;
      lastSummary = formatDuplexTelemetry(turn);
      if (statusEl && typeof statusEl === "object" && "textContent" in statusEl) {
        statusEl.textContent = lastSummary.summaryText;
      }
      if (!isSpeakingTts) setState("idle");
      return lastSummary;
    },
    reset() {
      state = "idle";
      isSpeakingTts = false;
      speechFrames = 0;
      silenceFrames = 0;
      bargeInFrames = 0;
      turnsCompleted = 0;
      bargeInCount = 0;
      probHistory = [];
      lastSummary = null;
    },
  };
}
