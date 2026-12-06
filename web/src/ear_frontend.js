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

const NEG_INF = -Infinity;
const BLANK_SKIP_PROB = 0.995;

function logAdd(a, b) {
  if (a === NEG_INF) return b;
  if (b === NEG_INF) return a;
  if (a < b) { const t = a; a = b; b = t; }
  return a + Math.log1p(Math.exp(b - a));
}

function comparePrefix(a, b) {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return a[i] - b[i];
  return a.length - b.length;
}

function piecesToText(tokenIds, pieces) {
  let out = "";
  for (const tid of tokenIds) {
    if (tid >= 0 && tid < pieces.length) out += pieces[tid];
  }
  out = out.replace(/\u2581/g, " ").trim().normalize("NFC");
  if (out.includes("\u09bc")) {
    out = out.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  }
  return out.replace(/\s+/g, " ").trim();
}

export function ctcGreedyDecode(tokenIds, pieces, blankId = 0) {
  const outIds = [];
  let prev = blankId;
  for (const tid of tokenIds) {
    if (tid !== blankId && tid !== prev && tid >= 0 && tid < pieces.length) outIds.push(tid);
    prev = tid;
  }
  return piecesToText(outIds, pieces);
}

export function ctcPrefixBeamDecode(logProbs, T, V, pieces, beamSize = 8, blankId = 0) {
  if (!logProbs || T <= 0 || V <= 0 || beamSize <= 0 || logProbs.length < T * V) return "";
  let beams = [{ ids: [], key: "", pb: 0.0, pnb: NEG_INF }];
  const candK = Math.max(beamSize, 8);

  for (let t = 0; t < T; t++) {
    if (blankId < 0 || blankId >= V) continue;
    const off = t * V;
    const pBlank = logProbs[off + blankId];
    if (Math.exp(pBlank) > BLANK_SKIP_PROB) {
      for (const b of beams) {
        b.pb = logAdd(b.pb, b.pnb) + pBlank;
        b.pnb = NEG_INF;
      }
      continue;
    }

    const cands = [];
    if (V <= candK + 1) {
      for (let v = 0; v < V; v++) if (v !== blankId) cands.push([logProbs[off + v], v]);
    } else {
      let maxAll = NEG_INF;
      for (let v = 0; v < V; v++) {
        const lv = logProbs[off + v];
        if (lv > maxAll) maxAll = lv;
      }
      const cutoff = maxAll - 10.0;
      for (let v = 0; v < V; v++) {
        const lv = logProbs[off + v];
        if (lv >= cutoff && v !== blankId) cands.push([lv, v]);
      }
      if (!cands.length) {
        let mx = NEG_INF;
        for (let v = 0; v < V; v++) {
          if (v !== blankId && logProbs[off + v] > mx) mx = logProbs[off + v];
        }
        if (mx > NEG_INF) {
          const fbCut = mx - 10.0;
          for (let v = 0; v < V; v++) {
            const lv = logProbs[off + v];
            if (lv >= fbCut && v !== blankId) cands.push([lv, v]);
          }
        }
      }
      if (cands.length > candK) {
        cands.sort((a, b) => (a[0] !== b[0] ? (b[0] > a[0] ? 1 : -1) : a[1] - b[1]));
        cands.length = candK;
      }
    }

    const nxt = new Map();
    const getOrInit = (ids, key) => {
      let e = nxt.get(key);
      if (!e) { e = { ids, key, pb: NEG_INF, pnb: NEG_INF }; nxt.set(key, e); }
      return e;
    };

    for (const b of beams) {
      const ptot = logAdd(b.pb, b.pnb);
      const cur = getOrInit(b.ids, b.key);
      cur.pb = logAdd(cur.pb, ptot + pBlank);
      const endT = b.ids.length ? b.ids[b.ids.length - 1] : -1;
      for (let i = 0; i < cands.length; i++) {
        const lpC = cands[i][0], c = cands[i][1];
        if (c === endT) {
          if (b.pnb !== NEG_INF) cur.pnb = logAdd(cur.pnb, b.pnb + lpC);
          if (b.pb !== NEG_INF) {
            const nKey = b.key ? `${b.key},${c}` : `${c}`;
            const ne = getOrInit(b.ids.concat(c), nKey);
            ne.pnb = logAdd(ne.pnb, b.pb + lpC);
          }
        } else {
          const nKey = b.key ? `${b.key},${c}` : `${c}`;
          const ne = getOrInit(b.ids.concat(c), nKey);
          ne.pnb = logAdd(ne.pnb, ptot + lpC);
        }
      }
    }

    const arr = Array.from(nxt.values());
    for (const e of arr) e.tot = logAdd(e.pb, e.pnb);
    arr.sort((a, b) => (a.tot !== b.tot ? (b.tot > a.tot ? 1 : -1) : comparePrefix(a.ids, b.ids)));
    beams = arr.slice(0, beamSize);
  }

  let best = beams[0];
  let bestTot = logAdd(best.pb, best.pnb);
  for (let i = 1; i < beams.length; i++) {
    const t = logAdd(beams[i].pb, beams[i].pnb);
    if (t > bestTot || (t === bestTot && comparePrefix(beams[i].ids, best.ids) < 0)) {
      best = beams[i];
      bestTot = t;
    }
  }
  return piecesToText(best.ids, pieces);
}
