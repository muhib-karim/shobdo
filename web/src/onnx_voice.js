/**
 * Client-side Shobdo Voice ONNX Runtime Web inference engine (24 kHz mono, Full 4.53M & Pruned Lite 3.94M).
 * License: Apache-2.0
 */

import { VOICE_FRONTEND_FINGERPRINT, VOICE_FRONTEND_FINGERPRINT_V2, phonemize, traceText } from "./phonology.js";
import { CACHE_NAME, fetchCachedBuffer, inspectModelCache, clearModelCache, lookupManifestSha256 } from "./shared.js";

export { CACHE_NAME, inspectModelCache, clearModelCache };

const VARIANTS = {
  full: { onnx: "shobdo-voice-v0.1.onnx", json: "shobdo-voice-v0.1.json", label: "Full Flagship Voice" },
  lite: { onnx: "shobdo-voice-lite-v0.1.onnx", json: "shobdo-voice-lite-v0.1.json", label: "Pruned Lite Voice" },
  "v2-lite-int8": { onnx: "shobdo-voice-v2-lite-int8.onnx", json: "shobdo-voice-v2-lite-int8.json", label: "Voice v2 Lite Safe-INT8" },
  "v2-pro-int8": { onnx: "shobdo-voice-v2-pro-int8.onnx", json: "shobdo-voice-v2-pro-int8.json", label: "Voice v2 Pro Safe-INT8" },
};
const IS_LE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

export class ShobdoVoiceEngine {
  constructor(basePath = "./models") {
    this.basePath = basePath;
    this.sessions = {}; this.metas = {}; this.loading = {};
  }

  async hasVariant(variant = "lite") {
    const spec = VARIANTS[variant];
    if (!spec) return false;
    try { return (await fetch(`${this.basePath}/${spec.json}`, { method: "HEAD" })).ok; } catch (_) { return false; }
  }

  async ensureLoaded(variant = "full", onProgress = null) {
    const key = VARIANTS[variant] ? variant : "full";
    if (this.sessions[key]) return this.metas[key];
    if (this.loading[key]) return this.loading[key];
    const spec = VARIANTS[key];
    this.loading[key] = (async () => {
      const ort = window.ort;
      if (!ort) throw new Error("ONNX Runtime Web (ort) did not load.");
      ort.env.wasm.numThreads = 1; ort.env.wasm.simd = true;
      onProgress?.(5, `Loading ${spec.label} metadata`);
      const metaResp = await fetch(`${this.basePath}/${spec.json}`);
      if (!metaResp.ok) throw new Error(`${spec.label} metadata missing (HTTP ${metaResp.status})`);
      this.metas[key] = await metaResp.json();
      const schema = Number(this.metas[key].symbol_schema || 1);
      const expectedFp = schema >= 2 ? VOICE_FRONTEND_FINGERPRINT_V2 : VOICE_FRONTEND_FINGERPRINT;
      if (this.metas[key].frontend_fingerprint && this.metas[key].frontend_fingerprint !== expectedFp) {
        throw new Error(`${spec.label} frontend_fingerprint mismatch: model=${this.metas[key].frontend_fingerprint} runtime=${expectedFp}`);
      }
      const expectedSha = await lookupManifestSha256(this.basePath, "voice", key, spec.onnx);
      const buf = await fetchCachedBuffer(`${this.basePath}/${spec.onnx}`, spec.label, onProgress, 5, 93, expectedSha);
      onProgress?.(99, `Initializing ${spec.label} WASM engine`);
      this.sessions[key] = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      onProgress?.(100, `${spec.label} ready locally`);
      return this.metas[key];
    })();
    try { return await this.loading[key]; } catch (err) { this.loading[key] = null; throw err; }
  }

  splitUtterances(text) {
    const raw = text.trim();
    if (!raw) return [];
    const parts = raw.split(/(?<=[।|.?!॥])\s+/).map((s) => s.trim()).filter(Boolean);
    return parts.length ? parts : [raw];
  }

  async synthesize(text, { voice = "female", speed = 1.0, pitchShift = 0.0, pitchRange = 1.0, variant = "full" } = {}, onProgress) {
    const key = VARIANTS[variant] ? variant : "full";
    const meta = await this.ensureLoaded(key, onProgress);
    const session = this.sessions[key], ort = window.ort, chunks = this.splitUtterances(text);
    const schema = Number(meta.symbol_schema || 1);
    const phOpts = { schema, rules: schema >= 2 ? "v2" : "v1", normalize: schema >= 2 };
    let resolvedVoice = voice;
    if (!meta.voices.includes(resolvedVoice)) {
      if (resolvedVoice === "female" && meta.voices.includes("in_female")) resolvedVoice = "in_female";
      else if (resolvedVoice === "male" && meta.voices.includes("in_male")) resolvedVoice = "in_male";
      else if ((resolvedVoice === "in_female" || resolvedVoice === "bd_female") && meta.voices.includes("female")) resolvedVoice = "female";
      else if ((resolvedVoice === "in_male" || resolvedVoice === "bd_male") && meta.voices.includes("male")) resolvedVoice = "male";
    }
    const voiceIdx = meta.voices.indexOf(resolvedVoice);
    if (voiceIdx < 0) throw new Error(`Unknown voice ${JSON.stringify(voice)}; expected one of ${JSON.stringify(meta.voices)}`);
    const scalars = {
      voice: new ort.Tensor("int64", BigInt64Array.of(BigInt(voiceIdx)), [1]),
      speed: new ort.Tensor("float32", Float32Array.of(speed), [1]),
      pitch_shift: new ort.Tensor("float32", Float32Array.of(pitchShift), [1]),
      pitch_range: new ort.Tensor("float32", Float32Array.of(pitchRange), [1]),
    };
    const gap = chunks.length > 1 ? new Float32Array(Math.round(meta.sample_rate * 0.14)) : null;
    const pieces = [], tokens = [], durations = [];
    let wallMs = 0;

    for (const chunk of chunks) {
      const ph = phonemize(chunk, "phonological", phOpts), n = ph.ids.length;
      const tokArr = new BigInt64Array(n), wArr = new BigInt64Array(n);
      for (let i = 0; i < n; i++) { tokArr[i] = BigInt(ph.ids[i]); wArr[i] = BigInt(ph.weights[i]); }
      const t0 = performance.now();
      const out = await session.run({ tokens: new ort.Tensor("int64", tokArr, [1, n]), weight: new ort.Tensor("int64", wArr, [1, n]), ...scalars });
      wallMs += performance.now() - t0;
      pieces.push(new Float32Array(out.audio.data));
      const durs = out.durations.data;
      for (let i = 0; i < ph.symbols.length; i++) { tokens.push(ph.symbols[i]); durations.push(Number(durs[i] || 0)); }
      if (gap) pieces.push(gap);
    }

    const pcm = new Float32Array(pieces.reduce((a, p) => a + p.length, 0));
    for (let off = 0, i = 0; i < pieces.length; i++) { pcm.set(pieces[i], off); off += pieces[i].length; }
    const audioSec = pcm.length / meta.sample_rate;
    return { pcm, sampleRate: meta.sample_rate, hop: meta.hop, variant: key, voice: resolvedVoice, tokens, durations, audioSec, wallMs, rtf: audioSec / Math.max(wallMs / 1000, 1e-4), trace: traceText(text, phOpts) };
  }
}

export function encodeWavBlob(pcm, sampleRate = 24000) {
  const n = pcm.length, buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
  const wStr = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  wStr(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); wStr(8, "WAVE"); wStr(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); wStr(36, "data"); v.setUint32(40, n * 2, true);
  if (IS_LE) {
    const out = new Int16Array(buf, 44, n);
    for (let i = 0; i < n; i++) { const s = pcm[i]; out[i] = s <= -1 ? -32768 : s >= 1 ? 32767 : (s < 0 ? s * 0x8000 : s * 0x7fff); }
  } else {
    for (let i = 0; i < n; i++) { const s = Math.max(-1, Math.min(1, pcm[i])); v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true); }
  }
  return new Blob([buf], { type: "audio/wav" });
}
