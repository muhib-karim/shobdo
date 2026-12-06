/**
 * 1:1 zero-dependency ESM mirror of shobdo_ear/frontend.py (16 kHz causal log-mel + FIR resampler + CTC).
 * Worker-safe (no window/document). License: Apache-2.0
 */

export const SR = 16000;
export const WIN = 400;
export const HOP = 160;
export const N_FFT = 512;
export const N_BINS = 257;
export const N_MELS = 80;
export const PREEMPH = 0.97;
export const LOG_FLOOR = 1e-6;

let _HANN = null;
let _MEL_BANK = null;

function hzToMel(hz) { return 2595.0 * Math.log10(1.0 + hz / 700.0); }
function melToHz(mel) { return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0); }

function getHannWindow() {
  if (_HANN) return _HANN;
  _HANN = new Float64Array(WIN);
  for (let i = 0; i < WIN; i++) _HANN[i] = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / WIN);
  return _HANN;
}

function getHtkMelBank() {
  if (_MEL_BANK) return _MEL_BANK;
  const mLo = hzToMel(0.0);
  const mHi = hzToMel(8000.0);
  const hzPts = [];
  for (let i = 0; i < N_MELS + 2; i++) hzPts.push(melToHz(mLo + ((mHi - mLo) * i) / (N_MELS + 1)));
  const freqs = new Float64Array(N_BINS);
  for (let k = 0; k < N_BINS; k++) freqs[k] = (SR * k) / N_FFT;
  _MEL_BANK = [];
  for (let m = 0; m < N_MELS; m++) {
    const [left, center, right] = [hzPts[m], hzPts[m + 1], hzPts[m + 2]];
    const sparse = [];
    for (let k = 0; k < N_BINS; k++) {
      const f = freqs[k];
      let w = 0.0;
      if (f > left && f < center) w = (f - left) / Math.max(center - left, 1e-12);
      else if (f >= center && f < right) w = (right - f) / Math.max(right - center, 1e-12);
      if (w > 0.0) sparse.push([k, w]);
    }
    _MEL_BANK.push(sparse);
  }
  return _MEL_BANK;
}

function radix2PowerSpectrum(frame) {
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  for (let i = 0; i < frame.length; i++) re[i] = frame[i];
  let j = 0;
  for (let i = 1; i < N_FFT; i++) {
    let bit = N_FFT >> 1;
    while (j & bit) { j ^= bit; bit >>= 1; }
    j ^= bit;
    if (i < j) { const t = re[i]; re[i] = re[j]; re[j] = t; }
  }
  for (let len = 2; len <= N_FFT; len <<= 1) {
    const half = len >> 1;
    const ang = (-2.0 * Math.PI) / len;
    const wlenR = Math.cos(ang);
    const wlenI = Math.sin(ang);
    for (let i = 0; i < N_FFT; i += len) {
      let wr = 1.0, wi = 0.0;
      for (let k = 0; k < half; k++) {
        const uR = re[i + k], uI = im[i + k];
        const vR = re[i + k + half] * wr - im[i + k + half] * wi;
        const vI = re[i + k + half] * wi + im[i + k + half] * wr;
        re[i + k] = uR + vR; im[i + k] = uI + vI;
        re[i + k + half] = uR - vR; im[i + k + half] = uI - vI;
        const nwr = wr * wlenR - wi * wlenI;
        wi = wr * wlenI + wi * wlenR;
        wr = nwr;
      }
    }
  }
  const pwr = new Float64Array(N_BINS);
  for (let k = 0; k < N_BINS; k++) pwr[k] = re[k] * re[k] + im[k] * im[k];
  return pwr;
}

export function resampleFir(pcm, srcSr, dstSr = SR, halfTaps = 8) {
  const nIn = pcm.length;
  if (srcSr === dstSr || nIn === 0) return Float32Array.from(pcm);
  const ratio = dstSr / srcSr;
  const cutoff = Math.min(1.0, ratio) * 0.95;
  const nOut = Math.max(1, Math.floor(nIn * ratio));
  const out = new Float32Array(nOut);
  for (let o = 0; o < nOut; o++) {
    const pos = o / ratio;
    const c = Math.floor(pos);
    let acc = 0.0, wsum = 0.0;
    for (let tap = -halfTaps + 1; tap <= halfTaps; tap++) {
      const idx = c + tap;
      if (idx >= 0 && idx < nIn) {
        const d = pos - idx;
        const x = cutoff * d;
        const sinc = Math.abs(x) < 1e-8 ? 1.0 : Math.sin(Math.PI * x) / (Math.PI * x);
        const u = (d + halfTaps) / (2.0 * halfTaps);
        const win = (u >= 0.0 && u <= 1.0) ? 0.5 - 0.5 * Math.cos(2.0 * Math.PI * u) : 0.0;
        const w = sinc * win * cutoff;
        acc += pcm[idx] * w;
        wsum += w;
      }
    }
    out[o] = Math.abs(wsum) > 1e-12 ? acc / wsum : 0.0;
  }
  return out;
}

export function extractLogMel(pcm, { prevSample = 0.0, mean = null, invStd = null } = {}) {
  const n = pcm.length;
  if (!n) return { mel: new Float32Array(0), frames: 0, prevSample };
  const pre = new Float64Array(n);
  let prev = prevSample;
  for (let i = 0; i < n; i++) {
    const s = pcm[i];
    pre[i] = s - PREEMPH * prev;
    prev = s;
  }
  const frames = Math.max(0, Math.floor((n - WIN) / HOP) + 1);
  const win = getHannWindow();
  const bank = getHtkMelBank();
  const mel = new Float32Array(frames * N_MELS);
  const frameBuf = new Float64Array(WIN);
  for (let f = 0; f < frames; f++) {
    const st = f * HOP;
    for (let i = 0; i < WIN; i++) frameBuf[i] = pre[st + i] * win[i];
    const pwr = radix2PowerSpectrum(frameBuf);
    const off = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      let e = 0.0;
      for (const [k, w] of bank[m]) e += pwr[k] * w;
      let lv = Math.log(Math.max(e, LOG_FLOOR));
      if (mean && invStd) lv = (lv - mean[m]) * invStd[m];
      mel[off + m] = lv;
    }
  }
  return { mel, frames, prevSample: prev };
}

export function ctcGreedyDecode(tokenIds, pieces, blankId = 0) {
  let out = "";
  let prev = blankId;
  for (const tid of tokenIds) {
    if (tid !== blankId && tid !== prev && tid >= 0 && tid < pieces.length) out += pieces[tid];
    prev = tid;
  }
  out = out.replace(/\u2581/g, " ").trim().normalize("NFC");
  if (out.includes("\u09bc")) {
    out = out.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  }
  return out.replace(/\s+/g, " ").trim();
}
