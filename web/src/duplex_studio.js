/**
 * Zero-dependency strict-CSP Full-Duplex Studio controller and telemetry helpers for Shobdo.
 * License: Apache-2.0
 */

export const DUPLEX_DEFAULT_CONFIG = Object.freeze({ inputSampleRate: 16000, outputSampleRate: 24000, frameMs: 20, onsetThreshold: 0.55, offsetThreshold: 0.35, endpointThreshold: 0.65, minSpeechMs: 120, hangoverMs: 400, bargeInMs: 100, useKn3Lm: true });
export const DUPLEX_STATES = Object.freeze(["idle", "listening", "thinking", "speaking", "barge_in"]);

const clampFinite = (val, lo, hi, fb = lo) => { const n = Number(val); return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : fb; };
const escXml = (s) => String(s ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");

export function computeAudioRmsDb(samples) {
  if (!samples || typeof samples.length !== "number" || !samples.length) return -90.0;
  let sumSq = 0.0, cnt = 0;
  for (let i = 0; i < samples.length; i += 1) { const v = Number(samples[i]); if (Number.isFinite(v)) { sumSq += v * v; cnt += 1; } }
  return cnt ? Math.round(clampFinite(20.0 * Math.log10(Math.max(Math.sqrt(sumSq / cnt), 1e-4)), -90.0, 0.0, -90.0) * 100) / 100 : -90.0;
}

export function formatDuplexTelemetry(turn) {
  const safe = turn && typeof turn === "object" ? turn : {}, lat = safe.latency && typeof safe.latency === "object" ? safe.latency : {};
  const vadMs = clampFinite(lat.vad_ms ?? lat.vadMs, 0, 60000, 0), asrMs = clampFinite(lat.asr_ms ?? lat.asrMs, 0, 60000, 0);
  const senseMs = clampFinite(lat.sense_ms ?? lat.senseMs, 0, 60000, 0), ttsFirstMs = clampFinite(lat.tts_first_audio_ms ?? lat.ttsFirstAudioMs, 0, 60000, 0);
  const totalTurnMs = clampFinite(lat.total_turn_ms ?? lat.totalTurnMs, 0, 120000, Math.round((vadMs + asrMs + senseMs + ttsFirstMs) * 100) / 100);
  const accentLabel = String(safe.accent_label ?? safe.accentLabel ?? "standard_bd"), snrDb = clampFinite(safe.mean_snr_db ?? safe.meanSnrDb, -30, 60, 0);
  const bargeIn = Boolean(safe.interrupted_by_barge_in ?? safe.interruptedByBargeIn);
  const summaryText = [`Accent: ${accentLabel}`, `SNR: ${snrDb.toFixed(1)} dB`, `VAD: ${vadMs.toFixed(1)} ms`, `ASR: ${asrMs.toFixed(1)} ms`, `Sense: ${senseMs.toFixed(1)} ms`, `TTS 1st: ${ttsFirstMs.toFixed(1)} ms`, `Turn: ${totalTurnMs.toFixed(1)} ms`, bargeIn ? "Barge-In: YES" : "Barge-In: no"].join(" | ");
  return { accentLabel, snrDb, vadMs, asrMs, senseMs, ttsFirstMs, totalTurnMs, bargeIn, summaryText };
}

export function renderDuplexSparklineSvg(points, opts = {}) {
  const w = Math.max(80, Math.trunc(Number(opts.width) || 320)), h = Math.max(32, Math.trunc(Number(opts.height) || 72)), pad = 6;
  const stroke = String(opts.stroke || "#38BDF8"), bg = String(opts.background || "#0B1020"), thresh = clampFinite(opts.threshold, 0.0, 1.0, 0.55);
  const vals = Array.isArray(points) ? points.map((p) => clampFinite(p, 0.0, 1.0, 0.0)) : [], iw = w - pad * 2, ih = h - pad * 2;
  const ty = (pad + ih * (1.0 - thresh)).toFixed(1);
  let poly = "";
  if (vals.length === 1) { const y = (pad + ih * (1.0 - vals[0])).toFixed(1); poly = `<line x1="${pad}" y1="${y}" x2="${w - pad}" y2="${y}" stroke="${escXml(stroke)}" stroke-width="2" />`; }
  else if (vals.length > 1) poly = `<polyline fill="none" stroke="${escXml(stroke)}" stroke-width="2" points="${vals.map((v, i) => `${(pad + (i / (vals.length - 1)) * iw).toFixed(1)},${(pad + ih * (1.0 - v)).toFixed(1)}`).join(" ")}" />`;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="Pulse VAD speech probability"><rect x="0" y="0" width="${w}" height="${h}" rx="8" fill="${escXml(bg)}" /><line x1="${pad}" y1="${ty}" x2="${w - pad}" y2="${ty}" stroke="#F59E0B" stroke-width="1" stroke-dasharray="4 3" />${poly}</svg>`;
}

export function createDuplexController(opts = {}) {
  const config = { ...DUPLEX_DEFAULT_CONFIG, ...(opts.config || {}) };
  const onBargeIn = typeof opts.onBargeIn === "function" ? opts.onBargeIn : null, onStateChange = typeof opts.onStateChange === "function" ? opts.onStateChange : null;
  let state = "idle", isSpeakingTts = false, speechFrames = 0, silenceFrames = 0, bargeInFrames = 0, turnsCompleted = 0, bargeInCount = 0, probHistory = [], lastSummary = null;
  const minSpeech = Math.max(1, Math.round(config.minSpeechMs / config.frameMs)), hangover = Math.max(1, Math.round(config.hangoverMs / config.frameMs)), minBarge = Math.max(1, Math.round(config.bargeInMs / config.frameMs));
  const setState = (nxt) => { if (state !== nxt) { state = nxt; onStateChange?.(nxt); } };
  return {
    config, getState: () => state, getProbHistory: () => [...probHistory],
    getStats: () => ({ state, isSpeakingTts, turnsCompleted, bargeInCount, historyLength: probHistory.length, lastSummary }),
    beginTtsPlayback() { isSpeakingTts = true; bargeInFrames = 0; setState("speaking"); },
    endTtsPlayback() { isSpeakingTts = false; bargeInFrames = 0; if (state === "speaking") setState("idle"); },
    ingestFrame({ speechProb = 0, samples = null } = {}) {
      const prob = clampFinite(speechProb, 0.0, 1.0, 0.0), rmsDb = samples ? computeAudioRmsDb(samples) : null;
      probHistory.push(prob); if (probHistory.length > 80) probHistory = probHistory.slice(probHistory.length - 80);
      if (isSpeakingTts) {
        if (prob >= config.onsetThreshold) {
          bargeInFrames += 1;
          if (bargeInFrames >= minBarge) {
            isSpeakingTts = false; bargeInCount += 1; speechFrames = bargeInFrames; silenceFrames = 0; setState("barge_in");
            onBargeIn?.({ reason: "user_barge_in", speechProb: prob, rmsDb }); return { event: "barge_in", state, speechProb: prob, rmsDb };
          }
        } else bargeInFrames = 0;
        return { event: "speaking", state, speechProb: prob, rmsDb };
      }
      if (state === "idle") {
        if (prob >= config.onsetThreshold) { speechFrames += 1; if (speechFrames >= minSpeech) { silenceFrames = 0; setState("listening"); return { event: "onset", state, speechProb: prob, rmsDb }; } }
        else speechFrames = 0;
        return { event: "silence", state, speechProb: prob, rmsDb };
      }
      if (state === "listening" || state === "barge_in") {
        if (prob >= config.offsetThreshold) { speechFrames += 1; silenceFrames = 0; if (state === "barge_in") setState("listening"); return { event: "speech", state, speechProb: prob, rmsDb }; }
        silenceFrames += 1;
        if (silenceFrames >= hangover) { speechFrames = silenceFrames = 0; setState("thinking"); return { event: "endpoint", state, speechProb: prob, rmsDb }; }
        return { event: "hangover", state, speechProb: prob, rmsDb };
      }
      return { event: state, state, speechProb: prob, rmsDb };
    },
    recordTurnResult(turn, statusEl = null) {
      turnsCompleted += 1; lastSummary = formatDuplexTelemetry(turn);
      if (statusEl && typeof statusEl === "object" && "textContent" in statusEl) statusEl.textContent = lastSummary.summaryText;
      if (!isSpeakingTts) setState("idle");
      return lastSummary;
    },
    reset() { state = "idle"; isSpeakingTts = false; speechFrames = silenceFrames = bargeInFrames = turnsCompleted = bargeInCount = 0; probHistory = []; lastSummary = null; },
  };
}
