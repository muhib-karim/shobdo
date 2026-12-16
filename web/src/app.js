/**
 * Shobdo Studio UI controller: Voice synthesis (v2.0 Safe-INT8, Full & Pruned Lite), Sense 10-mode
 * streaming + Voice chaining, Ear v1.3 ASR (+ N-Best LM), Read v2.1 OCR, CalibratedRepairGuard,
 * Phonology Lab, A/B audio deck, ledger, and Cache Manager. License: Apache-2.0
 */
import { traceText, splitUtterances } from "./phonology.js";
import { normalizeText } from "./normalizer.js";
import { extractLogMel, resampleFir } from "./ear_frontend.js";
import { CompactBigramLM, normalizeTranscriptNfc, rescoreCtcBeamHypotheses } from "./ear_lm.js";
import { ModifiedKneserNeyLM, loadEarLmFromBytes, rescoreCtcNbestWithKnLm } from "./kn_lm.js";
import { EarONNXEngine } from "./onnx_ear.js";
import { ReadONNXEngine } from "./onnx_read.js";
import { validateImageLimits } from "./read_canvas.js";
import { CALIBRATED_DEFAULTS, CalibratedRepairGuard } from "./repair_guard.js";
import { renderReadBoxesOverlay } from "./inside_viz.js";
import { runAbortablePipeline } from "./pipeline_studio.js";
import { ShobdoVoiceEngine, encodeWavBlob } from "./onnx_voice.js";
import { ShobdoSenseEngine } from "./onnx_sense.js";
import { PulseONNXEngine } from "./onnx_pulse.js";
import { EmbedONNXEngine } from "./onnx_embed.js";
import { GuardONNXEngine } from "./onnx_guard.js";
import { ClearONNXEngine, computeSiSdrDb } from "./onnx_clear.js";
import { EchoONNXEngine } from "./onnx_echo.js";
import { BridgeONNXEngine } from "./onnx_bridge.js";
import { VibeONNXEngine } from "./onnx_vibe.js";
import { RankONNXEngine, sigmoid as rankSigmoid } from "./onnx_rank.js";
import { $, copyText, flashText, bindSegmented, bindSubmitShortcut, withProgress, inspectModelCache, clearModelCache, reportDiagnostic, el as makeEl, arStatCard as makeStatCard, domTable as makeDomTable } from "./shared.js";

const VOICE_PRESETS = ["চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই চলছে শব্দ।", "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।", "বিজ্ঞান ও স্বাধীন দেশের মানুষ, ক্ষমা ও শিক্ষা, দুঃখ, ব্রাহ্মণ ও পদ্মা।", "২০২৬ সালে অতি সুন্দর নদী, মধু, কবি ও ছবি। কেন এখন এক মন?", "শান্তি, শিক্ষা, শাসন, শেষ, শিশু, শস্য ও স্বাধীন দেশের মানুষ।"];
const SENSE_PRESETS = {
  "<bn>": [["Everyday song lyric", "ami banglay gan gai, ami banglar gan gai"], ["Daily planning", "aj sokale barite onek kaj ache, tai bikale dekha korbo"], ["Weather and travel", "bristir karone rastay khub jam chilo"]],
  "<mix>": [["Office meeting (Rambler mixed)", "kal amar office e meeting ache"], ["Project deadline", "tumi report ta email kore confirm koro"], ["Tech troubleshooting", "amar laptop e internet kaj korche na"]],
  "<dialect>": [["Sylheti (Bangla script)", "তোর নাম কিতা?"], ["Sylheti (Banglish)", "afne kila asoin?"], ["Chittagonian (Bangla script)", "তুই হডে যর?"], ["Noakhalia (Bangla script)", "তুই কেমন আছস রে?"], ["Barishali (Bangla script)", "মুই ভাত খামু না।"]],
  "<fix>": [["Homophone and split suffix", "আমি আজ সকালে বারি যাব কাল কে।"], ["Conjunct and spelling drift", "বিগ্যান ও সাধিন দেসের মানুস ধন্নবাদ।"], ["Nasal and flap repair", "গারি থেকে নেমে দারিয়ে চাদ দেখছি।"]],
  "<roman>": [["Classic lyric", "আমি বাংলায় গান গাই, আমি বাংলার গান গাই।"], ["Everyday greeting", "আপনি কেমন আছেন? আজ আকাশ খুব পরিষ্কার।"]],
  "<norm>": [["Currency and date", "৳১,২৫,০০০.৫০ দান করা হয় ১৬ই ডিসেম্বর ১৯৭১ সালে।"], ["Title and temperature", "ড. মো. করিমের জ্বর ৯৮.৬°F।"]],
  "<g2p>": [["Compound and conjuncts", "ভারতসচিব ও বিজ্ঞানমনস্ক মানুষেরা"], ["Minimal pairs", "বাড়ি আর বারি, কাঁটা আর কাটা"]],
  "<en>": [["Everyday Bangla", "আমি বাংলায় গান গাই।"], ["Travel update", "ঢাকা থেকে চট্টগ্রাম যাওয়ার ট্রেনটা সকাল আটটায় ছাড়বে।"]],
  "<register>": [["Sadhu verb to Chalit", "তাহারা আজ সকালে বিদ্যালয়ে যাইতেছে।"], ["Formal prose", "তিনি আমাকে এই সংবাদটি জানাইয়াছিলেন।"]],
  "<punct>": [["Unpunctuated dialogue", "আমি কাল ঢাকা যাব তুমি কি যাবে"], ["Question and statement", "তোমার নাম কী আমি তোমার জন্য অপেক্ষা করছি"]],
};
const ALL_SAMPLES = [
  ["voice_v2_in_female.wav", ["v2"], "Voice v2.0 · bn-IN Female (Safe-INT8 9.13 MB)", "আমি বাংলায় গান গাই, কাঁটা আর বাড়ি, বিজ্ঞান ও শিক্ষা।"],
  ["voice_v2_in_male.wav", ["v2"], "Voice v2.0 · bn-IN Male (Safe-INT8 9.13 MB)", "ড. মো. করিমের জ্বর ৯৮.৬°F, কিন্তু আজ আকাশ পরিষ্কার।"],
  ["voice_v2_bd_female.wav", ["v2"], "Voice v2.0 · bn-BD Female (Safe-INT8 9.13 MB)", "ঢাকা থেকে চট্টগ্রাম যাওয়ার ট্রেনটা সকাল আটটায় ছাড়বে।"],
  ["voice_v2_bd_male.wav", ["v2"], "Voice v2.0 · bn-BD Male (Safe-INT8 9.13 MB)", "আমাদের অফিসে আজকে নতুন প্রজেক্টের মিটিং আছে।"],
  ["01_tagore_female.wav", ["gan"], "Tagore verse (Female, Spectral + Polish)", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।"],
  ["06_v02_gan_tagore_female.wav", ["gan", "lite"], "Tagore verse (Female, Adversarial GAN + Polish)", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।"],
  ["08_lite_tagore_female.wav", ["lite"], "Tagore verse (Female, Pruned Lite 3.94M)", "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।", 1],
  ["02_everyday_male.wav", ["gan"], "Everyday Bangla (Male, Spectral + Polish)", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।"],
  ["07_v02_gan_everyday_male.wav", ["gan", "lite"], "Everyday Bangla (Male, Adversarial GAN + Polish)", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।"],
  ["09_lite_everyday_male.wav", ["lite"], "Everyday Bangla (Male, Pruned Lite 3.94M)", "বাংলাদেশ ও পশ্চিমবঙ্গের কোটি মানুষের ভাষা বাংলা। আজ ব্রাউজারের ভেতরেই শোনা যাচ্ছে শব্দ ভয়েস।", 1],
  ["04_polish_before.wav", ["polish"], "Before Bangla DSP Polish (Raw)", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।"],
  ["05_polish_after.wav", ["polish"], "After Bangla DSP Polish (Polished)", "শান্তি, শিক্ষা, বিজ্ঞান ও স্বাধীন দেশের মানুষ।"],
  ["03_minimal_pairs_female.wav", ["gan"], "Minimal pairs: বাড়ি/বারি, কাঁটা/কাটা (Female)", "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।"],
  ["10_conjuncts_female.wav", ["gan"], "Conjuncts and phalas (Female, Adversarial GAN)", "বিজ্ঞান, ক্ষমা, শিক্ষা, পদ্মা, দুঃখ ও ব্রাহ্মণ শব্দগুলোতে বাংলার ফলা ও স্বরসঙ্গতি স্পষ্ট।", 1],
];
const SENSE_MODE_MAP = Object.fromEntries(["bn", "mix", "dialect", "fix", "roman", "norm", "g2p", "en", "register", "punct"].flatMap((k) => [[k, `<${k}>`], [`<${k}>`, `<${k}>`]]));
const VALID_VOICES = new Set(["female", "male", "in_female", "in_male", "bd_female", "bd_male"]), VALID_TABS = ["voice", "sense", "ear", "read", "pipeline", "phonology", "audio-frontier", "semantic-safety", "trimodal"];

export function drawWaveform(canvas, pcm) {
  const ctx = canvas.getContext("2d"), dpr = Math.min(typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1, 2), w = canvas.clientWidth || 960, h = canvas.clientHeight || 112, tw = Math.round(w * dpr), th = Math.round(h * dpr);
  if (canvas.width !== tw || canvas.height !== th) { canvas.width = tw; canvas.height = th; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = "#f8f9fa"; ctx.fillRect(0, 0, w, h);
  const mid = h / 2; ctx.strokeStyle = "#dce2ea"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid); ctx.stroke();
  if (!pcm?.length) return;
  const n = pcm.length, step = Math.max(1, n / w), stride = Math.max(1, Math.floor(step) >> 5), amp = mid - 8; ctx.fillStyle = "#c81d25"; ctx.beginPath();
  for (let x = 0; x < w; x++) { let mn = 0, mx = 0; for (let i = Math.floor(x * step), e = Math.min(n, Math.floor((x + 1) * step)); i < e; i += stride) { const v = pcm[i]; if (v < mn) mn = v; if (v > mx) mx = v; } const y1 = mid - mx * amp; ctx.rect(x, y1, 1, Math.max(1, mid - mn * amp - y1)); }
  ctx.fill();
}
export const EAR_NBEST_LM_DEFAULTS = Object.freeze({ lmWeight: 0.10, wordBonus: 0.20 });
export const EAR_KN3_LM_DEFAULTS = Object.freeze({ lmWeight: 0.20, wordBonus: 0.15, charBackoffWeight: 0.0 });
export const REPAIR_GUARD_DEFAULTS = CALIBRATED_DEFAULTS;
const NINF = -Infinity, logAdd = (a, b) => a === NINF ? b : b === NINF ? a : (a < b ? b + Math.log1p(Math.exp(a - b)) : a + Math.log1p(Math.exp(b - a)));
const cmpPre = (a, b) => { for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return a[i] - b[i]; return a.length - b.length; };
const decPcs = (ids, pcs) => normalizeTranscriptNfc(ids.map((id) => (id >= 0 && id < pcs.length ? pcs[id] : "")).join("").replace(/\u2581/g, " "));

export function extractCtcNBestHypotheses(logProbFrames, vocabSize, pieces, beamSize = 8, blankId = 0) {
  if (!logProbFrames || !vocabSize || beamSize <= 0) return [];
  const nest = Array.isArray(logProbFrames) && logProbFrames.length > 0 && typeof logProbFrames[0] !== "number", T = nest ? logProbFrames.length : Math.floor(logProbFrames.length / vocabSize), V = vocabSize;
  if (T <= 0 || V <= 0) return [];
  let beams = [{ ids: [], key: "", pb: 0.0, pnb: NINF }]; const ck = Math.max(beamSize, 8);
  for (let t = 0; t < T; t++) {
    if (blankId < 0 || blankId >= V) continue;
    const row = nest ? logProbFrames[t] : logProbFrames.subarray(t * V, (t + 1) * V), pB = Number(row[blankId]);
    if (Math.exp(pB) > 0.995) { for (const b of beams) { b.pb = logAdd(b.pb, b.pnb) + pB; b.pnb = NINF; } continue; }
    const cands = [];
    if (V <= ck + 1) for (let v = 0; v < V; v++) { if (v !== blankId) cands.push([Number(row[v]), v]); }
    else {
      let ma = NINF, mx = NINF; for (let v = 0; v < V; v++) { const lv = Number(row[v]); if (lv > ma) ma = lv; if (v !== blankId && lv > mx) mx = lv; }
      for (let v = 0, c1 = ma - 10.0; v < V; v++) if (Number(row[v]) >= c1 && v !== blankId) cands.push([Number(row[v]), v]);
      if (!cands.length && mx > NINF) for (let v = 0, c2 = mx - 10.0; v < V; v++) if (Number(row[v]) >= c2 && v !== blankId) cands.push([Number(row[v]), v]);
      if (cands.length > ck) { cands.sort((a, b) => (a[0] !== b[0] ? (b[0] > a[0] ? 1 : -1) : a[1] - b[1])); cands.length = ck; }
    }
    const nxt = new Map(), getE = (ids, key) => { let e = nxt.get(key); if (!e) { e = { ids, key, pb: NINF, pnb: NINF }; nxt.set(key, e); } return e; };
    for (const b of beams) {
      const pt = logAdd(b.pb, b.pnb), cur = getE(b.ids, b.key), endT = b.ids.length ? b.ids[b.ids.length - 1] : -1;
      cur.pb = logAdd(cur.pb, pt + pB);
      for (const [lp, c] of cands) { const nk = b.key ? `${b.key},${c}` : `${c}`; if (c === endT) { if (b.pnb !== NINF) cur.pnb = logAdd(cur.pnb, b.pnb + lp); if (b.pb !== NINF) { const ne = getE(b.ids.concat(c), nk); ne.pnb = logAdd(ne.pnb, b.pb + lp); } } else { const ne = getE(b.ids.concat(c), nk); ne.pnb = logAdd(ne.pnb, pt + lp); } }
    }
    const arr = Array.from(nxt.values()); for (const e of arr) e.tot = logAdd(e.pb, e.pnb);
    arr.sort((a, b) => (a.tot !== b.tot ? (b.tot > a.tot ? 1 : -1) : cmpPre(a.ids, b.ids))); beams = arr.slice(0, beamSize);
  }
  return beams.map((b) => ({ text: decPcs(b.ids, pieces), acoustic_score: logAdd(b.pb, b.pnb) }));
}
export function estimateEarConfidence(frames, blankId = 0) {
  if (!Array.isArray(frames) || !frames.length) return null;
  let nbS = 0, nbC = 0, aS = 0, aC = 0;
  for (const r of frames) { if (!r?.length) continue; let bid = 0, blp = NINF; for (let v = 0; v < r.length; v++) if (r[v] > blp) { blp = r[v]; bid = v; } const p = Math.max(0, Math.min(1, Math.exp(blp))); aS += p; aC += 1; if (bid !== blankId) { nbS += p; nbC += 1; } }
  return nbC > 0 ? nbS / nbC : (aC > 0 ? aS / aC : null);
}
export async function loadEarLm(lmUrl, fetchFn = globalThis.fetch) {
  if (!lmUrl || typeof lmUrl !== "string") throw new Error("ERR_EAR_LM_URL: Missing Ear N-Best LM artifact URL");
  const resp = await fetchFn(lmUrl); if (!resp || !resp.ok) throw new Error(`ERR_EAR_LM_FETCH: Failed to load Ear N-Best LM (${resp?.status || "network"})`);
  let lm; if (typeof resp.arrayBuffer === "function") lm = await loadEarLmFromBytes(await resp.arrayBuffer());
  else { const raw = await resp.json(); lm = raw && (raw.schema_version === 2 || Array.isArray(raw.v)) ? ModifiedKneserNeyLM.fromDict(raw) : CompactBigramLM.fromDict(raw); }
  const isK = lm instanceof ModifiedKneserNeyLM;
  return { lm, kind: isK ? "kn3" : "bigram", vocabSize: lm.vocabSize, bigramCount: lm.bigramCount, trigramCount: isK ? lm.trigramCount : 0, charNgramCount: isK ? lm.charNgramCount : 0 };
}
export function rescoreEarNBest(frames, V, pieces, lm, opts = {}) {
  const beamSize = Number(opts.beamSize ?? 8), blankId = Number(opts.blankId ?? 0), isK = lm instanceof ModifiedKneserNeyLM, def = isK ? EAR_KN3_LM_DEFAULTS : EAR_NBEST_LM_DEFAULTS;
  const nb = extractCtcNBestHypotheses(frames, V, pieces, beamSize, blankId);
  if (!nb.length) return { text: "", acousticTop1: "", changed: false, ranked: [], lmWeight: 0.0, wordBonus: 0.0, lmKind: isK ? "kn3" : (lm ? "bigram" : "none") };
  const acTop1 = nb[0].text, lw = lm ? Number(opts.lmWeight ?? def.lmWeight) : 0.0, wb = lm ? Number(opts.wordBonus ?? def.wordBonus) : 0.0, cw = Number(opts.charBackoffWeight ?? EAR_KN3_LM_DEFAULTS.charBackoffWeight);
  const ranked = isK ? rescoreCtcNbestWithKnLm(nb, lm, lw, wb, cw) : rescoreCtcBeamHypotheses(nb, lm || null, lw, wb), text = ranked.length ? ranked[0].text : acTop1;
  return { text, acousticTop1: acTop1, changed: text !== acTop1, ranked, lmWeight: lw, wordBonus: wb, ...(isK ? { charBackoffWeight: cw } : {}), lmKind: isK ? "kn3" : (lm ? "bigram" : "none") };
}
export function formatSenseMetrics(res, beamSize = 1) {
  const eL = Number(res.encLoops ?? 4), rL = Number(res.recommendedExitLoop ?? eL), sv = Number(res.estimatedFlopsSavedPct ?? 0), dM = Math.round(Number(res.decodeMs ?? Math.max(0, (res.totalMs || 0) - (res.encodeMs || 0))));
  return `${res.tokens} tokens in ${Math.round(res.totalMs)} ms (enc ${Math.round(res.encodeMs)} ms / dec ${dM} ms · ${res.tokensPerSec.toFixed(1)} tok/s${beamSize > 1 ? ` · Beam-${beamSize}` : ""} · ${eL}L enc (ACT ${sv > 0 ? `exit L${rL}, -${sv}% FLOPs` : `full L${rL}, 0% skip`}))`;
}
export function classifyGuardDecision(d) {
  if (!d) return { status: "abstained", badgeClass: "ar-badge ar-badge-discard", label: "abstained", detail: "no_decision" };
  const tau = REPAIR_GUARD_DEFAULTS.confThreshold.toFixed(2), rho = REPAIR_GUARD_DEFAULTS.maxEditRatio.toFixed(2);
  if (d.bypassed || d.reason === "high_confidence_bypass") return { status: "high_confidence_bypass", badgeClass: "ar-badge ar-badge-baseline", label: "high_confidence_bypass", detail: `high_confidence_bypass (conf=${d.confidence != null ? Number(d.confidence).toFixed(2) : "n/a"} >= tau=${tau}, 0 ms Sense overhead)` };
  if (d.accepted) return { status: "accepted", badgeClass: "ar-badge ar-badge-keep", label: "accepted", detail: `${d.reason} (edit_ratio=${Number(d.edit_ratio).toFixed(3)} <= rho=${rho}, len_ratio=${Number(d.length_ratio).toFixed(2)})` };
  return { status: "abstained", badgeClass: "ar-badge ar-badge-discard", label: "abstained", detail: `abstained (${d.reason}, edit_ratio=${Number(d.edit_ratio).toFixed(3)}, len_ratio=${Number(d.length_ratio).toFixed(2)})` };
}
export async function runGuardedSenseRepair(rawText, senseFn, confidence = null, opts = {}) {
  const g = opts.guard instanceof CalibratedRepairGuard ? opts.guard : CalibratedRepairGuard.calibrated(opts), fS = Boolean(opts.forceSense);
  if (!String(rawText || "").trim()) { const d = g.repair(rawText, () => "", confidence, { forceSense: fS }); return { decision: d, summary: classifyGuardDecision(d), senseCalled: false }; }
  if (!fS && !g.shouldRoute(rawText, confidence)) { const d = g.repair(rawText, () => rawText, confidence, { forceSense: false }); return { decision: d, summary: classifyGuardDecision(d), senseCalled: false }; }
  const d = g.evaluateRewrite(rawText, await senseFn(rawText), confidence); return { decision: d, summary: classifyGuardDecision(d), senseCalled: true };
}
export function renderRepairGuardBadge(badgeEl, reasonEl, decision, ctxLbl = "") {
  const sum = classifyGuardDecision(decision);
  if (badgeEl) { badgeEl.className = sum.badgeClass; badgeEl.textContent = `Guard: ${sum.label}`; badgeEl.setAttribute("data-guard-status", sum.status); badgeEl.setAttribute("data-guard-reason", String(decision?.reason || "unknown")); }
  if (reasonEl) reasonEl.textContent = `${ctxLbl ? `${ctxLbl} · ` : ""}CalibratedRepairGuard (tau=${REPAIR_GUARD_DEFAULTS.confThreshold.toFixed(2)}, rho=${REPAIR_GUARD_DEFAULTS.maxEditRatio.toFixed(2)}): ${sum.detail}`;
  return sum;
}
export function synthesizeNoisyTestClip(snrDb = 5, durationSec = 2.4, sampleRate = 16000) {
  const n = Math.max(1600, Math.round(durationSec * sampleRate)), clean = new Float32Array(n), noisy = new Float32Array(n);
  let spSum = 0, nsSum = 0, seed = 1337;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed / 0xffffffff) * 2 - 1; };
  for (let i = 0; i < n; i++) {
    const t = i / sampleRate, env = (t > 0.15 && t < 1.05) || (t > 1.35 && t < 2.25) ? Math.sin(Math.PI * ((t % 1.2) / 1.2)) : 0.0;
    const f0 = t < 1.2 ? 185 : 132, s = env * (0.42 * Math.sin(2 * Math.PI * f0 * t) + 0.22 * Math.sin(2 * Math.PI * f0 * 2 * t) + 0.12 * Math.sin(2 * Math.PI * f0 * 3 * t));
    clean[i] = s; spSum += s * s;
    const w = 0.28 * rand() + 0.16 * Math.sin(2 * Math.PI * 520 * t); nsSum += w * w; noisy[i] = w;
  }
  const scale = nsSum > 1e-12 ? Math.sqrt((spSum / Math.max(n, 1)) / (Math.pow(10, Number(snrDb) / 10) * (nsSum / Math.max(n, 1)))) : 0.1;
  for (let i = 0; i < n; i++) noisy[i] = Math.max(-0.98, Math.min(0.98, clean[i] + noisy[i] * scale));
  return { clean, noisy, sampleRate, durationSec: n / sampleRate };
}
export function canvasToBridgeGrayscale(canvas, targetH = 48, targetW = 256) {
  if (!canvas || typeof canvas.getContext !== "function") return Array.from({ length: targetH }, () => new Float32Array(targetW));
  let srcCanvas = canvas;
  if (canvas.width !== targetW || canvas.height !== targetH) {
    const tmp = document.createElement("canvas"); tmp.width = targetW; tmp.height = targetH;
    const tctx = tmp.getContext("2d"); tctx.fillStyle = "#ffffff"; tctx.fillRect(0, 0, targetW, targetH); tctx.drawImage(canvas, 0, 0, targetW, targetH);
    srcCanvas = tmp;
  }
  const rgba = srcCanvas.getContext("2d").getImageData(0, 0, targetW, targetH).data, rows = [];
  for (let y = 0; y < targetH; y++) {
    const row = new Float32Array(targetW);
    for (let x = 0; x < targetW; x++) {
      const idx = (y * targetW + x) * 4, luma = 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
      row[x] = (luma / 255.0 - 0.5) / 0.5;
    }
    rows.push(row);
  }
  return rows;
}
export function renderTextStripToCanvas(canvas, text) {
  if (!canvas || typeof canvas.getContext !== "function") return;
  const ctx = canvas.getContext("2d"), W = canvas.width || 256, H = canvas.height || 48;
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#0b132b"; ctx.font = "600 20px 'Noto Serif Bengali', 'Plus Jakarta Sans', sans-serif";
  ctx.textBaseline = "middle"; ctx.fillText(String(text || "বাংলা").slice(0, 42), 10, Math.round(H / 2));
}
export function renderPulseTimelineDom(container, analysis) {
  if (!container) return;
  const frames = Array.isArray(analysis?.frames) ? analysis.frames : [], segs = Array.isArray(analysis?.segments) ? analysis.segments : [];
  const frag = document.createDocumentFragment();
  const top = makeEl("p", "status-line", `Dominant accent: ${analysis?.accentLabel || "unknown"} · Mean SNR: ${Number(analysis?.snr_db ?? 0).toFixed(2)} dB · Speech segments: ${segs.length} (${frames.length} frames @ 20 ms)`);
  const bar = makeEl("div", "vad-timeline-bar", null, { role: "img", "aria-label": "Pulse speech probability timeline" });
  const step = Math.max(1, Math.floor(frames.length / 64));
  for (let i = 0; i < frames.length; i += step) {
    const fr = frames[i], pct = Math.max(8, Math.min(100, Math.round(Number(fr.speechProb || 0) * 100)));
    const col = makeEl("div", fr.isBargeIn ? "vad-bar-col barge" : fr.isSpeech ? "vad-bar-col speech" : "vad-bar-col", null, { title: `${Math.round(fr.timestampMs || 0)} ms | speech=${Number(fr.speechProb || 0).toFixed(2)} | SNR=${Number(fr.snrDb || 0).toFixed(1)} dB | ${fr.accentLabel || ""}` });
    col.style.height = `${pct}%`; bar.appendChild(col);
  }
  frag.append(top, bar);
  if (segs.length) {
    frag.appendChild(makeDomTable(["Segment", ["Window (ms)", "num"], ["Speech Prob", "num"], ["SNR", "num"], "Accent"], segs.slice(0, 8).map((sg, idx) => {
      const tr = document.createElement("tr");
      tr.append(makeEl("td", "mono-seq", `#${idx + 1}`), makeEl("td", "num tabular", `${Math.round(sg.startMs)} - ${Math.round(sg.endMs)}`), makeEl("td", "num tabular", Number(sg.meanSpeechProb ?? 0).toFixed(2)), makeEl("td", "num tabular", `${Number(sg.meanSnrDb ?? sg.snr_db ?? 0).toFixed(1)} dB`), makeEl("td", "mono-seq", String(sg.accentLabel || "n/a")));
      return tr;
    })));
  }
  container.replaceChildren(frag);
}
export function renderEchoDiarizationDom(container, diarRes, verifyRes = null) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  if (verifyRes) {
    const badgeCls = verifyRes.sameSpeaker ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard";
    const vRow = makeEl("div", "sense-meta-row");
    vRow.style.marginTop = "0"; vRow.style.borderTop = "0"; vRow.style.paddingTop = "0";
    vRow.append(makeEl("span", badgeCls, verifyRes.sameSpeaker ? "SAME SPEAKER" : "DIFFERENT SPEAKERS"), makeEl("span", "status-line", `Cosine: ${Number(verifyRes.cosineSimilarity).toFixed(4)} (threshold ${Number(verifyRes.threshold).toFixed(4)}, ${verifyRes.dim}-d)`));
    frag.appendChild(vRow);
  }
  if (diarRes) {
    const segs = Array.isArray(diarRes.segments) ? diarRes.segments : [], dur = Math.max(0.01, Number(diarRes.durationS || 0.01));
    frag.appendChild(makeEl("p", "status-line", `Detected ${diarRes.numSpeakers ?? 0} speaker(s) across ${dur.toFixed(2)}s (${segs.length} turn(s))`));
    if (segs.length) {
      const track = makeEl("div", "diar-track");
      for (const sg of segs) {
        const spkIdx = Number(String(sg.speaker || "").replace(/\D+/g, "")) || 0, pct = Math.max(4, Math.round(((sg.endS - sg.startS) / dur) * 100));
        const item = makeEl("div", `diar-seg diar-seg-${spkIdx % 6}`, `${sg.speaker}`, { title: `${sg.speaker}: ${sg.startS}s - ${sg.endS}s` });
        item.style.width = `${pct}%`; track.appendChild(item);
      }
      frag.appendChild(track);
      frag.appendChild(makeDomTable(["Speaker", ["Start (s)", "num"], ["End (s)", "num"], ["Duration", "num"]], segs.slice(0, 10).map((sg) => {
        const tr = document.createElement("tr");
        tr.append(makeEl("td", "mono-seq", String(sg.speaker || "SPK_00")), makeEl("td", "num tabular", Number(sg.startS).toFixed(2)), makeEl("td", "num tabular", Number(sg.endS).toFixed(2)), makeEl("td", "num tabular", `${(Number(sg.endS) - Number(sg.startS)).toFixed(2)}s`));
        return tr;
      })));
    }
  }
  container.replaceChildren(frag);
}
export function renderEmbedResultsDom(container, query, ranked, { dim = 384, binary = false, elapsedMs = 0 } = {}) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  const metricLbl = binary ? "Hamming Sim" : "Cosine Sim";
  frag.appendChild(makeEl("p", "status-line", `Query "${String(query || "").slice(0, 60)}" · ${dim}-d ${binary ? "1-bit Binary" : "FP32"} · ${Math.round(elapsedMs)} ms`));
  frag.appendChild(makeDomTable([["Rank", "num"], [metricLbl, "num"], "Matched Document"], (ranked || []).map((r, idx) => {
    const tr = document.createElement("tr"); if (idx === 0) tr.className = "highlight-row";
    tr.append(makeEl("td", "num tabular", `#${idx + 1}`), makeEl("td", "num mono-seq", Number(r.score ?? 0).toFixed(4)), makeEl("td", "bn", String(r.text || "")));
    return tr;
  })));
  container.replaceChildren(frag);
}
export function renderGuardReportDom(container, scanRes) {
  if (!container || !scanRes) return;
  const frag = document.createDocumentFragment();
  const row = makeEl("div", "control-group"); row.style.marginBottom = "0.55rem";
  row.append(
    makeEl("span", scanRes.safe ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", scanRes.safe ? `SAFE (${Number(scanRes.safetyConfidence || 0).toFixed(3)})` : `FLAGGED: ${scanRes.safetyLabel}`),
    makeEl("span", scanRes.isPromptInjection ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline", `Injection: ${Number(scanRes.injectionScore || 0).toFixed(3)}`),
    makeEl("span", "ar-track-tag", `Intent: ${scanRes.intent || "general_qa"}`),
    makeEl("span", scanRes.piiCount ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-keep", `PII spans: ${scanRes.piiCount || 0}`),
  );
  frag.appendChild(row);
  if (Array.isArray(scanRes.piiSpans) && scanRes.piiSpans.length) {
    const chips = makeEl("div", "pii-chip-row");
    for (const sp of scanRes.piiSpans) chips.appendChild(makeEl("span", "pii-chip", `${sp.type}: ${sp.text}`));
    frag.appendChild(chips);
  }
  const box = makeEl("div", "sense-output-area"); box.style.marginTop = "0.5rem";
  box.append(makeEl("div", "field-label", "Redacted Output (strictly textContent)"), makeEl("div", "bn", String(scanRes.redactedText || "")));
  frag.appendChild(box);
  container.replaceChildren(frag);
}
export function rerankLexicalFallback(query, docs, topK = 10) {
  const list = Array.isArray(docs) ? docs.map((d) => String(d ?? "")) : [];
  const tok = (s) => new Set(String(s || "").toLowerCase().normalize("NFKC").split(/[^a-z0-9\u0980-\u09ff]+/).filter((w) => w.length >= 2));
  const qToks = tok(query);
  const scored = list.map((doc, index) => {
    const dToks = tok(doc);
    let hits = 0;
    for (const w of qToks) if (dToks.has(w)) hits += 1;
    const overlap = qToks.size ? hits / qToks.size : 0.0;
    const score = Number((overlap * 5.0 - 1.35).toFixed(4));
    return { index, doc, score, prob: Number(rankSigmoid(score).toFixed(6)), fallbackMode: true };
  });
  scored.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.index - b.index));
  return scored.slice(0, Math.max(1, Math.min(Number(topK) || 10, scored.length)));
}
export function renderVibeReportDom(container, vibeRes) {
  if (!container || !vibeRes) return;
  const frag = document.createDocumentFragment();
  const row = makeEl("div", "control-group"); row.style.marginBottom = "0.55rem";
  const sentCls = vibeRes.sentiment === "positive" ? "ar-badge ar-badge-keep" : vibeRes.sentiment === "negative" ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline";
  const urgCls = vibeRes.urgencyLabel === "high" ? "ar-badge ar-badge-discard" : vibeRes.urgencyLabel === "medium" ? "ar-badge ar-badge-baseline" : "ar-badge ar-badge-keep";
  row.append(
    makeEl("span", sentCls, `Sentiment: ${String(vibeRes.sentiment || "neutral")}`),
    makeEl("span", "ar-track-tag", `Emotion: ${String(vibeRes.emotion || "neutral")}`),
    makeEl("span", "ar-track-tag", `Register: ${String(vibeRes.register || "cholit")}`),
    makeEl("span", urgCls, `Urgency: ${String(vibeRes.urgencyLabel || "low")} (${Number(vibeRes.urgency ?? 0).toFixed(3)})`),
    makeEl("span", "ar-badge ar-badge-baseline", vibeRes.fallbackMode ? "Lexical Fallback" : "Vibe v1.0 ONNX"),
  );
  frag.appendChild(row);
  const topList = (obj, lim = 3) => Object.entries(obj || {}).sort((a, b) => Number(b[1]) - Number(a[1])).slice(0, lim).map(([k, v]) => `${k} ${(Number(v) * 100).toFixed(0)}%`).join(" · ");
  frag.appendChild(makeDomTable(["Head", "Prediction", "Distribution"], [
    ["Sentiment", vibeRes.sentiment, topList(vibeRes.sentimentProbs, 3)],
    ["Emotion (7-way)", vibeRes.emotion, topList(vibeRes.emotionProbs, 4)],
    ["Register (4-way)", vibeRes.register, topList(vibeRes.registerProbs, 4)],
  ].map(([h, p, d]) => {
    const tr = document.createElement("tr");
    tr.append(makeEl("td", "", String(h)), makeEl("td", "mono-seq", String(p || "n/a")), makeEl("td", "mono-seq", d));
    return tr;
  })));
  container.replaceChildren(frag);
}
export function renderRankResultsDom(container, query, rows, { elapsedMs = 0, fallbackMode = false } = {}) {
  if (!container) return;
  const frag = document.createDocumentFragment();
  frag.appendChild(makeEl("p", "status-line", `Query "${String(query || "").slice(0, 60)}" · 2-Stage Embed -> ${fallbackMode ? "Overlap Fallback" : "Rank v1.0 ONNX"} · ${Math.round(elapsedMs)} ms`));
  frag.appendChild(makeDomTable([["Rank", "num"], "Delta", ["Rank Prob", "num"], ["Stage-1 Sim", "num"], "Candidate Document"], (rows || []).map((r, idx) => {
    const tr = document.createElement("tr"); if (idx === 0) tr.className = "highlight-row";
    const delta = Number(r.delta ?? 0);
    const tdDelta = document.createElement("td");
    tdDelta.append(
      makeEl("span", "mono-seq", `#${r.beforeRank} -> #${r.afterRank} `),
      makeEl("span", delta > 0 ? "ar-badge ar-badge-keep" : delta < 0 ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline", delta > 0 ? `+${delta}` : delta < 0 ? String(delta) : "=0"),
    );
    tr.append(
      makeEl("td", "num tabular", `#${r.afterRank}`),
      tdDelta,
      makeEl("td", "num mono-seq", `${Number(r.rankProb ?? 0).toFixed(4)} (${Number(r.rankScore ?? 0) >= 0 ? "+" : ""}${Number(r.rankScore ?? 0).toFixed(2)})`),
      makeEl("td", "num mono-seq", Number(r.stage1Score ?? 0).toFixed(4)),
      makeEl("td", "bn", String(r.doc || "")),
    );
    return tr;
  })));
  container.replaceChildren(frag);
}
export function renderTriModalResultsDom(matrixEl, searchEl, labels, simMatrix, ranked, dim = 384) {
  if (matrixEl && Array.isArray(labels) && Array.isArray(simMatrix)) {
    matrixEl.replaceChildren(makeEl("h3", "sub-heading", `Tri-Modal Cosine Similarity Matrix (${dim}-d Platonic Space)`), makeDomTable(["Tower", ...labels.map((l) => [l, "num"])], labels.map((lbl, i) => {
      const tr = document.createElement("tr");
      tr.appendChild(makeEl("td", "mono-seq", lbl));
      for (let j = 0; j < labels.length; j++) {
        const val = Number(simMatrix[i]?.[j] ?? 0);
        const td = makeEl("td", "num mono-seq", val.toFixed(4));
        if (i !== j && val >= 0.35) td.style.fontWeight = "700";
        tr.appendChild(td);
      }
      return tr;
    })));
  }
  if (searchEl && Array.isArray(ranked)) {
    searchEl.replaceChildren(makeEl("h3", "sub-heading", "Audio-to-Text Zero-Shot Cross-Modal Ranking"), makeDomTable([["Rank", "num"], ["Cosine Sim", "num"], "Candidate Text"], ranked.map((r, idx) => {
      const tr = document.createElement("tr"); if (idx === 0) tr.className = "highlight-row";
      tr.append(makeEl("td", "num tabular", `#${idx + 1}`), makeEl("td", "num mono-seq", Number(r.score ?? 0).toFixed(4)), makeEl("td", "bn", String(r.text || "")));
      return tr;
    })));
  }
}
const fmtSenseOut = (raw, mode) => { const m = mode === "<dialect>" && raw.match(/^\[([^\]]+)\]\s*(.*?)(?:\s*\|\s*(.*))?$/); return m ? { main: m[2].trim(), gloss: `Detected region: ${m[1]}${m[3] ? ` · English gloss: ${m[3].trim()}` : ""}`, speakable: m[2].trim() } : { main: raw, gloss: "", speakable: raw }; };

function initStudio() {
  const voiceEng = new ShobdoVoiceEngine("./models"), senseEng = new ShobdoSenseEngine("./models");
  let curV = "female", curSM = "<bn>", sampF = "all", curTab = "voice", curUrl = null, lastSBn = "", lastSCopy = "", pendVar = null, curBeam = 1, availSamp = ALL_SAMPLES.filter((s) => !s[4]);
  const [vIn, vVar, vSpd, vSpk, sIn, sPre, sRun, sMain, sGls, sCpy, sSpk, pIn, pTb, pSum, pNote] = ["voice-input", "voice-variant", "voice-speed", "voice-speak-btn", "sense-input", "sense-preset", "sense-run-btn", "sense-result-main", "sense-result-gloss", "sense-copy-btn", "sense-speak-btn", "phono-input", "phono-tbody", "phono-summary", "phono-contrast-note"].map($);
  const DEF_PH = pIn.value, syncHdr = () => $("site-header")?.classList.toggle("scrolled", window.scrollY > 18);
  window.addEventListener("scroll", syncHdr, { passive: true }); syncHdr();
  const selectTab = (t) => { curTab = VALID_TABS.includes(t) ? t : "voice"; document.querySelectorAll(".studio-tab[data-tab]").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === curTab ? "true" : "false")); document.querySelectorAll(".studio-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${curTab}`)); if (curTab === "phonology") renderPhonoLab(); };
  document.querySelectorAll("[data-tab]").forEach((e) => e.addEventListener("click", (ev) => { ev.preventDefault(); selectTab(e.dataset.tab); history.replaceState(null, "", `#${e.dataset.tab}`); }));
  $("studio-share-btn").addEventListener("click", async (e) => {
    const u = new URL(window.location.href); u.search = u.hash = ""; u.searchParams.set("tab", curTab);
    if (curTab === "voice") { u.searchParams.set("mode", curV); if (vVar.value && vVar.value !== "full") u.searchParams.set("variant", vVar.value); if (Math.abs(Number(vSpd.value) - 1) > 0.001) u.searchParams.set("speed", Number(vSpd.value).toFixed(2)); if (vIn.value.trim()) u.searchParams.set("text", vIn.value.trim()); }
    else if (curTab === "sense") { u.searchParams.set("mode", curSM); if (sIn.value.trim()) u.searchParams.set("text", sIn.value.trim()); }
    else { u.searchParams.set("mode", "phonological"); if (pIn.value.trim()) u.searchParams.set("text", pIn.value.trim()); }
    history.replaceState(null, "", u.toString()); flashText(e.currentTarget, (await copyText(u.toString())) ? "Share link copied" : "Link updated in URL bar", 1800);
  });
  const v1B = Array.from(document.querySelectorAll("[data-voice-v1]")), v2B = Array.from(document.querySelectorAll("[data-voice-v2]"));
  const vSeg = bindSegmented("[data-voice]", (b) => { curV = VALID_VOICES.has(b.dataset.voice) ? b.dataset.voice : "female"; }), setV = (v) => { curV = VALID_VOICES.has(v) ? v : "female"; vSeg.sync((b) => b.dataset.voice === curV); };
  const syncVBtns = (v2) => { v1B.forEach((b) => { b.hidden = v2; }); v2B.forEach((b) => { b.hidden = !v2; }); setV(v2 ? (curV === "female" ? "in_female" : curV === "male" ? "in_male" : curV) : ((curV === "in_female" || curV === "bd_female") ? "female" : (curV === "in_male" || curV === "bd_male") ? "male" : curV)); };
  vVar.addEventListener("change", () => syncVBtns(vVar.value.startsWith("v2-"))); bindSubmitShortcut(vIn, vSpk);
  vSpd.addEventListener("input", () => { $("voice-speed-val").textContent = `${Number(vSpd.value).toFixed(2)}×`; });
  $("voice-preset").addEventListener("change", (e) => { if (VOICE_PRESETS[Number(e.target.value)]) vIn.value = VOICE_PRESETS[Number(e.target.value)]; });
  $("voice-inspect-link").addEventListener("click", () => { pIn.value = vIn.value; selectTab("phonology"); });
  vSpk.addEventListener("click", () => {
    const t = vIn.value.trim(); if (!t) return;
    withProgress(vSpk, $("voice-status"), $("voice-progress-wrap"), $("voice-progress-fill"), 8, 6, async (onP) => {
      const r = await voiceEng.synthesize(t, { voice: curV, speed: Number(vSpd.value), variant: vVar.value }, onP);
      if (voiceEng.metas[r.variant]?.voices?.some((v) => v === "bd_female" || v === "in_female")) syncVBtns(true);
      if (curUrl) URL.revokeObjectURL(curUrl); curUrl = URL.createObjectURL(encodeWavBlob(r.pcm, r.sampleRate));
      const aud = $("voice-audio"); aud.src = curUrl; $("voice-download").href = curUrl; $("voice-stage").hidden = false; drawWaveform($("voice-canvas"), r.pcm);
      const st = $("voice-status"); st.className = "status-line ready"; st.textContent = `Synthesized ${r.audioSec.toFixed(2)}s audio in ${Math.round(r.wallMs)} ms (${r.rtf.toFixed(1)}× real-time on local CPU)`; aud.play().catch((e) => reportDiagnostic("voice-play", e)); refreshCache();
    });
  });
  const sV2B = Array.from(document.querySelectorAll("[data-sense-v2]")), syncSV2 = (m) => { const v2 = Number(m?.frontend?.version || 1) >= 2 || Boolean(m?.frontend?.symbols?.includes("<roman>")); sV2B.forEach((b) => { b.hidden = !v2; b.disabled = !v2; }); };
  const popSPre = (m, rst = true) => { const l = SENSE_PRESETS[m] || [], fr = document.createDocumentFragment(); l.forEach(([lb], i) => fr.appendChild(Object.assign(document.createElement("option"), { value: String(i), textContent: lb }))); sPre.replaceChildren(fr); if (rst && l[0]) sIn.value = l[0][1]; sIn.classList.toggle("latin-mode", m === "<bn>" || m === "<mix>"); };
  const sSeg = bindSegmented("[data-sense-mode]", (b) => setSMode(b.dataset.senseMode, { resetInput: true }));
  const setSMode = (m, { resetInput = true } = {}) => { curSM = SENSE_PRESETS[m] ? m : "<bn>"; sSeg.sync((b) => b.dataset.senseMode === curSM); popSPre(curSM, resetInput); };
  bindSubmitShortcut(sIn, sRun); bindSegmented("[data-sense-beam]", (b) => { curBeam = Number(b.dataset.senseBeam) || 1; });
  sPre.addEventListener("change", () => { const it = (SENSE_PRESETS[curSM] || [])[Number(sPre.value)]; if (it) sIn.value = it[1]; });
  sRun.addEventListener("click", () => {
    const t = sIn.value.trim(); if (!t) return; sCpy.hidden = sSpk.hidden = sGls.hidden = true; lastSCopy = lastSBn = ""; sMain.textContent = "Computing locally..."; $("sense-metrics").textContent = "";
    const app = (raw, fb) => { const f = fmtSenseOut(raw, curSM); sMain.textContent = f.main || fb; if (f.gloss) { sGls.textContent = f.gloss; sGls.hidden = false; } return f; };
    withProgress(sRun, $("sense-status"), $("sense-progress-wrap"), $("sense-progress-fill"), 6, 5, async (onP) => {
      const r = await senseEng.run(t, curSM, { beamSize: curBeam, onProgress: onP, onToken: (p) => app(p, p) }); syncSV2(senseEng.meta); const f = app(r.output, "(empty output)");
      lastSBn = f.speakable; lastSCopy = f.main || r.output || ""; sCpy.hidden = !lastSCopy.trim(); sSpk.hidden = !/[\u0980-\u09ff]/.test(lastSBn);
      $("sense-metrics").textContent = formatSenseMetrics(r, curBeam); const st = $("sense-status"); st.className = "status-line ready"; st.textContent = "Computed locally via split INT8 ONNX WASM"; refreshCache();
    });
  });
  sCpy.addEventListener("click", async () => { if (lastSCopy) flashText(sCpy, (await copyText(lastSCopy)) ? "Copied" : "Select output text", 1500); });
  sSpk.addEventListener("click", () => { if (lastSBn) { vIn.value = lastSBn; selectTab("voice"); $("studio").scrollIntoView({ behavior: "smooth" }); vSpk.click(); } });
  const phBtns = Array.from(document.querySelectorAll("[data-phono-pair]"));
  function syncPairs() { const c = pIn.value.trim(); let nt = ""; for (const b of phBtns) { const m = b.dataset.phonoPair === "all" ? c === DEF_PH.trim() : c === b.dataset.phonoPair; b.setAttribute("aria-pressed", m ? "true" : "false"); if (m && b.dataset.phonoNote) nt = b.dataset.phonoNote; } pNote.textContent = nt; pNote.hidden = !nt; }
  function renderPhonoLab() {
    const t = pIn.value.trim(); pTb.replaceChildren(); const nEl = $("phono-norm-preview"); if (!t) { pSum.textContent = ""; if (nEl) nEl.hidden = true; return; }
    try {
      const nTr = [], norm = normalizeText(t, {}, nTr); if (nEl) { if (nTr.length) { nEl.textContent = `10-Stage shobdo_norm (${nTr.length} rule${nTr.length > 1 ? "s" : ""}): ${norm}`; nEl.hidden = false; } else nEl.hidden = true; }
      const tr = traceText(norm, { rules: "v2" }), fr = document.createDocumentFragment(); pSum.textContent = `${tr.words.length} words analyzed · ${tr.words.filter((w) => w.changed).length} modified by Phonology v2.0 rules (${tr.symbols.length} total tokens)`;
      for (const w of tr.words) { const r = document.createElement("tr"); for (const [c, x] of [["bn", w.word], ["mono-seq", w.naive.join(" ")], [w.changed ? "mono-seq changed" : "mono-seq", w.phonological.join(" ")], ["", w.rules.length ? w.rules.map((z) => z.detail).join("; ") : (w.changed ? "Phonological refinement" : "Direct reading")]]) r.appendChild(makeEl("td", c, x)); fr.appendChild(r); }
      pTb.appendChild(fr);
    } catch (e) { pSum.textContent = e.message || String(e); }
  }
  phBtns.forEach((b) => b.addEventListener("click", () => { pIn.value = b.dataset.phonoPair === "all" ? DEF_PH : b.dataset.phonoPair; syncPairs(); renderPhonoLab(); }));
  pIn.addEventListener("input", () => { syncPairs(); renderPhonoLab(); }); $("phono-speak-btn").addEventListener("click", () => { vIn.value = normalizeText(pIn.value); selectTab("voice"); });

  const [earBtn, earFile, earSt, earTx, earMet, earToS, earLmT, earLmM, earLmB, earGB, earGBd, earGR] = ["ear-mic-btn", "ear-file-input", "ear-status", "ear-transcript", "ear-metrics", "ear-to-sense-btn", "ear-lm-toggle", "ear-lm-model", "ear-lm-badge", "ear-guard-bar", "ear-guard-badge", "ear-guard-reason"].map($);
  let earStr = null, earCtx = null, earEng = null, earAct = false, earSid = 0, earQ = Promise.resolve(), lastEC = null, lastES = 0, lastEF = 0; const lmCache = new Map(), lmProm = new Map();
  const lmParams = () => { const s = earLmM?.selectedOptions?.[0] || null, u = s?.dataset?.lmUrl || earLmT?.dataset?.kn3Url || earLmT?.dataset?.lmUrl || "", d = (u.endsWith(".gz") || s?.value === "kn3") ? EAR_KN3_LM_DEFAULTS : EAR_NBEST_LM_DEFAULTS; return { lmUrl: u, lmWeight: Number(s?.dataset?.lmWeight ?? earLmT?.dataset?.lmWeight ?? d.lmWeight), wordBonus: Number(s?.dataset?.wordBonus ?? earLmT?.dataset?.wordBonus ?? d.wordBonus), charBackoffWeight: Number(s?.dataset?.charWeight ?? EAR_KN3_LM_DEFAULTS.charBackoffWeight) }; };
  const syncEB = (st, det = "") => { if (earLmB) { earLmB.className = st === "active" ? "ar-badge ar-badge-keep" : st === "error" ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline"; earLmB.textContent = det || (st === "active" ? "LM active" : st === "error" ? "LM unavailable (acoustic fallback)" : st === "loading" ? "Loading N-Best LM..." : "LM off (Beam-8 acoustic)"); } };
  const fmtB = (l, p) => l.kind === "kn3" ? `KN3 active (lw=${p.lmWeight.toFixed(2)}, wb=${p.wordBonus.toFixed(2)}, cw=${p.charBackoffWeight.toFixed(2)} · ${l.vocabSize} uni / ${l.bigramCount} bi / ${l.trigramCount} tri)` : `LM active (lw=${p.lmWeight.toFixed(2)}, wb=${p.wordBonus.toFixed(2)} · ${l.vocabSize} uni / ${l.bigramCount} bi)`;
  async function ensureLm() {
    const p = lmParams(), c = lmCache.get(p.lmUrl); if (c) { syncEB("active", fmtB(c, p)); return c.lm; } if (lmProm.has(p.lmUrl)) return lmProm.get(p.lmUrl);
    syncEB("loading", p.lmUrl.endsWith(".gz") ? "Loading 1.29 MB KN3 LM..." : "Loading 259 KB LM...");
    const pr = loadEarLm(p.lmUrl).then((l) => { lmCache.set(p.lmUrl, l); lmProm.delete(p.lmUrl); syncEB("active", fmtB(l, p)); return l.lm; }).catch((e) => { lmProm.delete(p.lmUrl); reportDiagnostic("ear-lm-load", e); syncEB("error"); return null; });
    lmProm.set(p.lmUrl, pr); return pr;
  }
  const enqEar = (fn) => (earQ = earQ.then(fn).catch((e) => { reportDiagnostic("ear-queue", e); return null; }));
  async function ensureEar() { if (earEng || typeof ort === "undefined") return earEng; try { const r = await fetch("./models/shobdo-ear-meta.json"); if (!r.ok) return null; const m = await r.json(); ort.env.wasm.numThreads = 1; earEng = new EarONNXEngine(ort, await ort.InferenceSession.create(`./models/${m.onnx_file || "shobdo-ear-fc22-int8.onnx"}`, { executionProviders: ["wasm"] }), m); return earEng; } catch (e) { reportDiagnostic("ear-load", e); return null; } }
  async function applyEarDec(eng, base, ms, sec, frms) {
    let fin = base, tag = "", kind = "none"; const p = lmParams();
    if (earLmT?.checked && eng.logProbFrames?.length) { const lm = await ensureLm(); if (lm) { const t0 = performance.now(), rc = rescoreEarNBest(eng.logProbFrames, eng.vocabSize, eng.pieces, lm, { beamSize: eng.beamSize, blankId: eng.meta?.blank_id ?? 0, ...p }), dt = (performance.now() - t0).toFixed(1); fin = rc.text || fin; kind = rc.lmKind; tag = kind === "kn3" ? ` · KN3 LM (lw=${p.lmWeight.toFixed(2)}, wb=${p.wordBonus.toFixed(2)}, cw=${p.charBackoffWeight.toFixed(2)}, ${dt} ms)` : ` · N-Best LM (lw=${p.lmWeight.toFixed(2)}, wb=${p.wordBonus.toFixed(2)}, ${dt} ms)`; } }
    lastEC = estimateEarConfidence(eng.logProbFrames, eng.meta?.blank_id ?? 0); lastES = sec; lastEF = frms;
    earTx.textContent = fin || "(silence detected)"; earMet.textContent = `${sec.toFixed(2)}s audio · ${frms} mel frames · ${ms} ms on local CPU${lastEC !== null ? ` · conf=${lastEC.toFixed(2)}` : ""}${tag}`;
    earToS.hidden = !fin; if (earGB) earGB.hidden = true; earSt.className = "status-line ready";
    earSt.textContent = kind === "kn3" ? "Transcribed locally with Ear v1.3 FC22 INT8 + 1.29 MB KN3 3-Gram LM" : (tag ? "Transcribed locally with Ear v1.3 FC22 INT8 + 259 KB N-Best LM" : "Transcribed locally with Ear v1.3 FC22 INT8 ONNX (Beam-8)");
  }
  const txBuf = (pcm, sr, { reset = false, sessionId = null } = {}) => enqEar(async () => {
    if (sessionId !== null && (!earAct || sessionId !== earSid)) return;
    const t0 = performance.now(), p16 = sr === 16000 ? pcm : resampleFir(pcm, sr, 16000), { frames } = extractLogMel(p16), eng = await ensureEar();
    if (eng) { if (reset) eng.reset(); const r = await eng.pushAudioChunk(p16, 16000); await applyEarDec(eng, r.text, Math.round(performance.now() - t0), p16.length / 16000, frames); }
    else { const rms = Math.sqrt(p16.reduce((a, v) => a + v * v, 0) / Math.max(p16.length, 1)); earTx.textContent = `16 kHz frontend active: captured ${(p16.length / 16000).toFixed(2)}s (${frames} causal 80-bin log-mel frames, RMS ${rms.toFixed(4)}). Place shobdo-ear-fc22-int8.onnx in models/ to decode tokens live.`; earMet.textContent = `${frames} mel frames extracted in ${Math.round(performance.now() - t0)} ms`; earSt.className = "status-line"; earSt.textContent = "Ear v1.3 16 kHz frontend verified locally (awaiting Ear ONNX shard)"; }
  });
  const refELm = async () => { if (earLmT?.checked) { if (!(await ensureLm())) { earLmT.checked = false; return; } } else syncEB("off"); if (earEng?.logProbFrames?.length) { const t0 = performance.now(), b = rescoreEarNBest(earEng.logProbFrames, earEng.vocabSize, earEng.pieces, null, { beamSize: earEng.beamSize, blankId: earEng.meta?.blank_id ?? 0 }).acousticTop1; await applyEarDec(earEng, b, Math.round(performance.now() - t0), lastES, lastEF); } };
  earLmT?.addEventListener("change", refELm); earLmM?.addEventListener("change", () => { if (earLmT?.checked) refELm(); });
  earBtn?.addEventListener("click", async () => {
    if (earAct) { earAct = false; earSid++; earBtn.textContent = "Start local microphone"; earStr?.getTracks().forEach((t) => t.stop()); earCtx?.close().catch((e) => reportDiagnostic("ear-close", e)); earStr = earCtx = null; enqEar(() => { earEng?.reset(); }); earSt.textContent = "Microphone stopped."; return; }
    try {
      earStr = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } }); earCtx = new (window.AudioContext || window.webkitAudioContext)();
      const mSr = earCtx.sampleRate, sid = ++earSid, eng = await ensureEar(), src = earCtx.createMediaStreamSource(earStr), proc = earCtx.createScriptProcessor(4096, 1, 1), buf = []; let tot = 0; if (eng) enqEar(() => { eng.reset(); });
      proc.addEventListener("audioprocess", (ev) => { if (!earAct || sid !== earSid) return; const c = new Float32Array(ev.inputBuffer.getChannelData(0)); buf.push(c); tot += c.length; if (tot >= mSr * 1.5) { const mg = new Float32Array(tot); for (let o = 0, i = 0; i < buf.length; i++) { mg.set(buf[i], o); o += buf[i].length; } buf.length = 0; tot = 0; txBuf(mg, mSr, { reset: false, sessionId: sid }).catch((e) => reportDiagnostic("ear-mic-run", e)); } });
      src.connect(proc); proc.connect(earCtx.destination); earAct = true; earBtn.textContent = "Stop microphone"; earSt.className = "status-line ready"; earSt.textContent = "Listening locally at 16 kHz (zero audio leaves your device)...";
    } catch (e) { earSt.className = "status-line error"; earSt.textContent = e.message || "Microphone access denied."; }
  });
  earFile?.addEventListener("change", async () => { const f = earFile.files?.[0]; if (!f) return; try { const c = new (window.AudioContext || window.webkitAudioContext)(), d = await c.decodeAudioData(await f.arrayBuffer()); await txBuf(d.getChannelData(0), d.sampleRate, { reset: true }); c.close().catch((e) => reportDiagnostic("ear-file-close", e)); } catch (e) { earSt.className = "status-line error"; earSt.textContent = e.message || String(e); } });
  earToS?.addEventListener("click", async () => {
    const t = (earTx.textContent || "").trim(); if (!t) return; earToS.disabled = true;
    try { const { decision: d, summary: sm } = await runGuardedSenseRepair(t, async (r) => (await senseEng.run(r, "<fix>", { beamSize: 1 })).output || r, lastEC); if (earGB) earGB.hidden = false; renderRepairGuardBadge(earGBd, earGR, d, "Ear->Sense <fix>"); earTx.textContent = d.text || t; earSt.className = "status-line ready"; earSt.textContent = sm.status === "high_confidence_bypass" ? "Ear->Sense <fix> bypassed at 0 ms (high_confidence_bypass)" : sm.status === "accepted" ? "Ear->Sense <fix> accepted by CalibratedRepairGuard (tau=0.60, rho=0.08)" : `Ear->Sense <fix> abstained (${d.reason}); kept raw Ear v1.3 transcript`; }
    catch (e) { reportDiagnostic("ear-sense-guard", e); earSt.className = "status-line error"; earSt.textContent = e.message || String(e); } finally { earToS.disabled = false; }
  });

  const [rIn, rSt, rBox, rCvs, rSpk, rGB, rGBd, rGR] = ["read-file-input", "read-status", "read-output-box", "read-preview-canvas", "read-speak-btn", "read-guard-bar", "read-guard-badge", "read-guard-reason"].map($);
  let readEng = null, lastRTxt = "";
  async function ensureRead() { if (readEng || typeof ort === "undefined") return readEng; try { const r = await fetch("./models/shobdo-read-meta.json"); if (!r.ok) return null; const m = await r.json(); ort.env.wasm.numThreads = 1; const [dS, rS] = await Promise.all([ort.InferenceSession.create(`./models/${m.det_file || "shobdo-read-det-int8.onnx"}`, { executionProviders: ["wasm"] }), ort.InferenceSession.create(`./models/${m.rec_file || "shobdo-read-rec-int8.onnx"}`, { executionProviders: ["wasm"] })]); return (readEng = new ReadONNXEngine(ort, dS, rS, { meta: m, confThreshold: REPAIR_GUARD_DEFAULTS.confThreshold })); } catch (e) { reportDiagnostic("read-load", e); return null; } }
  async function handleReadFile(f) {
    if (!f) return;
    try {
      const bmp = await createImageBitmap(f); validateImageLimits(bmp.width, bmp.height, f.size); rCvs.width = bmp.width; rCvs.height = bmp.height; const ctx = rCvs.getContext("2d"); ctx.drawImage(bmp, 0, 0); rCvs.hidden = false;
      const rgba = ctx.getImageData(0, 0, bmp.width, bmp.height).data, rgb = new Uint8Array(bmp.width * bmp.height * 3); for (let i = 0, j = 0; i < rgba.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; }
      const eng = await ensureRead();
      if (eng) {
        const rg = CalibratedRepairGuard.calibrated(), gd = [], lns = await eng.recognizeDocument(rgb, bmp.width, bmp.height, f.size, null, async (raw) => { const dec = rg.evaluateRewrite(raw, (await senseEng.run(raw, "<fix>", { beamSize: 1 })).output || raw, null); gd.push(dec); return dec.text; });
        for (const ln of lns) if (!ln.senseFixed) gd.push(rg.repair(ln.rawText || ln.text, () => ln.text, ln.conf)); renderReadBoxesOverlay(rBox, lns);
        if (rGB && gd.length) { rGB.hidden = false; const cnt = { high_confidence_bypass: 0, accepted: 0, abstained: 0 }; let head = gd[0]; for (const d of gd) { const cls = classifyGuardDecision(d).status; cnt[cls] = (cnt[cls] || 0) + 1; if (cls === "abstained") head = d; else if (cls === "accepted" && classifyGuardDecision(head).status === "high_confidence_bypass") head = d; } renderRepairGuardBadge(rGBd, rGR, head, `Read->Sense (${cnt.high_confidence_bypass} bypass, ${cnt.accepted} accepted, ${cnt.abstained} abstained)`); }
        lastRTxt = lns.map((l) => l.text).join(" ").trim(); rSpk.hidden = !lastRTxt; rSt.className = "status-line ready"; rSt.textContent = `Extracted ${lns.length} line(s) locally with Read v2.1 (${bmp.width}x${bmp.height}, zero upload).`;
      } else { rBox.textContent = `Validated ${bmp.width}x${bmp.height} RGB document (${(f.size / 1e3).toFixed(1)} KB, within 16 MP / 10 MB security cap). Place shobdo-read-{det,rec}-int8.onnx in models/ to decode Bangla text locally.`; rSt.className = "status-line"; rSt.textContent = "Read v2.1 Canvas H=48 preprocessor verified (awaiting Read ONNX shards)"; }
    } catch (e) { rSt.className = "status-line error"; rSt.textContent = e.message || String(e); }
  }
  rIn?.addEventListener("change", () => handleReadFile(rIn.files?.[0]));
  const rPnl = $("panel-read"), rDrp = $("read-dropzone");
  if (rPnl) {
    const sDrg = (on) => { rPnl.classList.toggle("drag-over", on); if (rDrp) rDrp.style.outline = on ? "2px dashed var(--accent, #c81d25)" : ""; };
    rPnl.addEventListener("dragover", (e) => { e.preventDefault(); sDrg(true); }); rPnl.addEventListener("dragleave", (e) => { if (!rPnl.contains(e.relatedTarget)) sDrg(false); });
    rPnl.addEventListener("drop", (e) => { e.preventDefault(); sDrg(false); const fs = Array.from(e.dataTransfer?.files || []), img = fs.find((f) => !f.type || f.type.startsWith("image/")); if (img) handleReadFile(img); else if (fs.length && rSt) { rSt.className = "status-line error"; rSt.textContent = "Please drop a PNG, JPEG, or WebP image file."; } });
  }
  document.addEventListener("paste", (e) => { if (curTab !== "read" && !rPnl?.contains(document.activeElement)) return; const f = Array.from(e.clipboardData?.items || []).find((i) => i.type?.startsWith("image/"))?.getAsFile(); if (f) { e.preventDefault(); handleReadFile(f); } });
  rSpk?.addEventListener("click", () => { if (lastRTxt) { vIn.value = lastRTxt; selectTab("voice"); vSpk.click(); } });

  let curPipe = "dialect_translator", pipeAbort = null, pipeUrl = null;
  const [pRun, pCnl, pSt, pBox, pAW, pAud, pCf, pCfV, pGBd, pGR] = ["pipeline-run-btn", "pipeline-cancel-btn", "pipeline-status", "pipeline-stages-box", "pipeline-audio-wrap", "pipeline-audio", "pipeline-conf", "pipeline-conf-val", "pipeline-guard-badge", "pipeline-guard-reason"].map($);
  const prevPG = () => {
    const c = pCf ? Number(pCf.value) : 0.55; if (pCfV) pCfV.textContent = c.toFixed(2); if (!pGBd || !pGR) return;
    const raw = ($("pipeline-input")?.value || "").trim(), g = CalibratedRepairGuard.calibrated();
    if (curPipe === "document_reader") { if (raw && !g.shouldRoute(raw, c)) renderRepairGuardBadge(pGBd, pGR, g.repair(raw, () => raw, c), "Read->Sense <fix> preview"); else { pGBd.className = "ar-badge ar-badge-keep"; pGBd.textContent = "Guard: route Sense <fix>"; pGBd.setAttribute("data-guard-status", "route"); pGR.textContent = `CalibratedRepairGuard (tau=0.60, rho=0.08): conf=${c.toFixed(2)} < 0.60 routes through Sense <fix> and checks accepted / abstained`; } }
    else { const d = curPipe === "dialect_translator"; pGBd.className = "ar-badge ar-badge-baseline"; pGBd.textContent = d ? "Guard: tau=0.60, rho=0.08" : "Guard: norm->voice"; pGBd.setAttribute("data-guard-status", d ? "ready" : "bypassed"); pGR.textContent = d ? "CalibratedRepairGuard (tau=0.60, rho=0.08): active on <fix> repair chains (Read->Sense / Ear->Sense); dialect mode translates unconditionally" : "CalibratedRepairGuard (tau=0.60, rho=0.08): deterministic 10-stage Normalizer -> Voice pipeline (no Sense stage)"; }
  };
  bindSegmented("[data-pipeline-preset]", (b) => { curPipe = b.dataset.pipelinePreset || "dialect_translator"; prevPG(); });
  pCf?.addEventListener("input", prevPG); $("pipeline-input")?.addEventListener("input", prevPG); prevPG();
  pCnl?.addEventListener("click", () => { pipeAbort?.abort(); });
  pRun?.addEventListener("click", async () => {
    const raw = ($("pipeline-input")?.value || "").trim(); if (!raw) return; const uC = pCf ? Number(pCf.value) : 0.55;
    pipeAbort?.abort(); pipeAbort = new AbortController(); pRun.disabled = true; pCnl.hidden = false; pBox.hidden = false; pBox.textContent = "Running local DAG..."; pSt.className = "status-line"; pSt.textContent = `Executing ${curPipe} locally...`;
    const logs = []; let lGS = null;
    try {
      const res = await runAbortablePipeline(curPipe, raw, {
        norm: async (t) => normalizeText(t), ear: async (t) => t, read: async (t) => normalizeText(t),
        sense: async (t, { senseMode }) => { const m = senseMode || "<fix>"; if (m === "<fix>") { const { decision: d, summary: sm } = await runGuardedSenseRepair(t, async (s) => fmtSenseOut((await senseEng.run(s, "<fix>", { beamSize: 1 })).output || s, "<fix>").speakable || s, uC); lGS = sm; renderRepairGuardBadge(pGBd, pGR, d, "Pipeline Read->Sense <fix>"); return d.text || t; } return fmtSenseOut((await senseEng.run(t, m, { beamSize: 1 })).output || t, m).speakable || t; },
        voice: async (t) => { const cl = splitUtterances(normalizeText(t), 180, { rules: "v2", normalize: false }), ps = []; let sr = 24000; for (const c of cl) { if (pipeAbort.signal.aborted) throw new Error("ERR_ABORTED: Pipeline cancelled"); const r = await voiceEng.synthesize(c, { voice: curV, speed: Number(vSpd.value), variant: vVar.value }); ps.push(r.pcm); sr = r.sampleRate; } const pcm = new Float32Array(ps.reduce((a, b) => a + b.length, 0)); for (let o = 0, i = 0; i < ps.length; i++) { pcm.set(ps[i], o); o += ps[i].length; } return { pcm, sr, text: t, clauses: cl.length }; },
      }, { signal: pipeAbort.signal, onStage: ({ stage, ms }) => { logs.push(`${stage}${stage === "sense" && lGS ? ` [${lGS.label}]` : ""}: ${ms} ms`); pBox.textContent = logs.join(" -> "); } });
      if (res.output?.pcm) { if (pipeUrl) URL.revokeObjectURL(pipeUrl); pipeUrl = URL.createObjectURL(encodeWavBlob(res.output.pcm, res.output.sr)); pAud.src = pipeUrl; pAW.hidden = false; pAud.play().catch((e) => reportDiagnostic("pipeline-play", e)); pBox.textContent = `${logs.join(" -> ")} | Final text: ${res.output.text}`; }
      pSt.className = "status-line ready"; pSt.textContent = `Completed ${curPipe} locally (${Object.entries(res.timings).map(([k, v]) => `${k} ${v}ms`).join(", ")})`;
    } catch (e) { pSt.className = "status-line error"; pSt.textContent = e.message || String(e); } finally { pRun.disabled = false; pCnl.hidden = true; }
  });

  const renderGrid = () => {
    const g = $("voice-samples-grid"); if (!g) return; const sh = sampF === "all" ? availSamp : availSamp.filter((s) => s[1].includes(sampF)), fr = document.createDocumentFragment();
    for (const [f, grp, tit, txt] of sh) { const it = makeEl("div", grp.includes("v2") ? "sample-item sample-item-v2" : "sample-item"), hd = makeEl("div", "sample-head"), au = makeEl("audio", "", null, { controls: "", preload: "none", src: `./assets/samples/${f}` }); hd.appendChild(makeEl("h3", "", tit)); if (grp.includes("v2")) hd.appendChild(makeEl("span", "sample-badge", f.includes("_bd_") ? "v2.0 · bn-BD" : "v2.0 · bn-IN")); au.addEventListener("play", () => g.querySelectorAll("audio").forEach((o) => { if (o !== au && !o.paused) o.pause(); })); it.append(hd, makeEl("p", "sample-text", txt, { lang: "bn" }), au); fr.appendChild(it); }
    g.replaceChildren(fr);
  };
  bindSegmented("[data-sample-filter]", (b) => { sampF = b.dataset.sampleFilter; renderGrid(); });

  const pulseEng = new PulseONNXEngine("./models"), embedEng = new EmbedONNXEngine("./models"), guardEng = new GuardONNXEngine("./models"), clearEng = new ClearONNXEngine("./models"), echoEng = new EchoONNXEngine("./models"), bridgeEng = new BridgeONNXEngine("./models"), vibeEng = new VibeONNXEngine("./models"), rankEng = new RankONNXEngine("./models");
  let afAudio = synthesizeNoisyTestClip(5, 2.4, 16000), afNoisyUrl = null, afCleanUrl = null, afCompAudio = null;
  const decodeAudioFile16k = async (file) => {
    const c = new (window.AudioContext || window.webkitAudioContext)(), dec = await c.decodeAudioData(await file.arrayBuffer());
    const pcm = dec.getChannelData(0), sr = dec.sampleRate; c.close().catch((e) => reportDiagnostic("af-ctx-close", e));
    return { pcm: sr === 16000 ? Float32Array.from(pcm) : resampleFir(pcm, sr, 16000), sampleRate: 16000 };
  };
  const setAfClip = (noisyPcm, cleanRef = null, label = "clip ready") => {
    afAudio = { noisy: noisyPcm, clean: cleanRef, sampleRate: 16000 };
    if (afNoisyUrl) URL.revokeObjectURL(afNoisyUrl);
    afNoisyUrl = URL.createObjectURL(encodeWavBlob(noisyPcm, 16000));
    if ($("af-noisy-audio")) $("af-noisy-audio").src = afNoisyUrl;
    if ($("af-noisy-canvas")) drawWaveform($("af-noisy-canvas"), noisyPcm);
    if ($("af-status")) { $("af-status").className = "status-line"; $("af-status").textContent = `${label} (${(noisyPcm.length / 16000).toFixed(2)}s @ 16 kHz). Click Run Clear + Pulse + Echo.`; }
  };
  $("af-synth-btn")?.addEventListener("click", () => {
    const snr = Number($("af-snr-select")?.value || 5), synth = synthesizeNoisyTestClip(snr, 2.4, 16000);
    setAfClip(synth.noisy, synth.clean, `Generated synthetic noisy Bangla probe (${snr} dB SNR)`);
  });
  $("af-file-input")?.addEventListener("change", async () => {
    const f = $("af-file-input").files?.[0]; if (!f) return;
    try { const { pcm } = await decodeAudioFile16k(f); setAfClip(pcm, null, `Loaded ${f.name}`); }
    catch (err) { reportDiagnostic("af-file", err); if ($("af-status")) { $("af-status").className = "status-line error"; $("af-status").textContent = err.message || String(err); } }
  });
  $("af-compare-input")?.addEventListener("change", async () => {
    const f = $("af-compare-input").files?.[0]; if (!f) { afCompAudio = null; return; }
    try { afCompAudio = (await decodeAudioFile16k(f)).pcm; }
    catch (err) { reportDiagnostic("af-comp-file", err); afCompAudio = null; }
  });
  $("af-mic-btn")?.addEventListener("click", async () => {
    const btn = $("af-mic-btn"), st = $("af-status");
    try {
      btn.disabled = true; st.className = "status-line"; st.textContent = "Recording 3 seconds from local microphone...";
      const ms = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false } });
      const ctx = new (window.AudioContext || window.webkitAudioContext)(), src = ctx.createMediaStreamSource(ms), proc = ctx.createScriptProcessor(4096, 1, 1), chunks = [];
      let total = 0; const targetN = ctx.sampleRate * 3;
      await new Promise((resolve) => {
        proc.addEventListener("audioprocess", (ev) => {
          const ch = new Float32Array(ev.inputBuffer.getChannelData(0)); chunks.push(ch); total += ch.length;
          if (total >= targetN) resolve();
        });
        src.connect(proc); proc.connect(ctx.destination);
      });
      ms.getTracks().forEach((t) => t.stop()); proc.disconnect(); src.disconnect();
      const merged = new Float32Array(total); for (let o = 0, i = 0; i < chunks.length; i++) { merged.set(chunks[i], o); o += chunks[i].length; }
      const p16 = ctx.sampleRate === 16000 ? merged : resampleFir(merged, ctx.sampleRate, 16000);
      ctx.close().catch((e) => reportDiagnostic("af-mic-close", e));
      setAfClip(p16, null, "Recorded 3s microphone clip");
    } catch (err) { reportDiagnostic("af-mic", err); st.className = "status-line error"; st.textContent = err.message || "Microphone unavailable."; }
    finally { btn.disabled = false; }
  });
  let lastCleanPcm = null, lastPulseAnalysis = null, lastDiar = null;
  $("af-run-btn")?.addEventListener("click", () => {
    if (!afAudio?.noisy?.length) return;
    withProgress($("af-run-btn"), $("af-status"), $("af-progress-wrap"), $("af-progress-fill"), 6, 6, async (onP) => {
      const t0 = performance.now(), echoDim = Number($("af-echo-dim")?.value || 192);
      onP(10, "Loading Clear v1.0, Pulse v1.0 & Echo v1.0...");
      await clearEng.ensureLoaded((p, m) => onP(Math.round(p * 0.3), m));
      await pulseEng.ensureLoaded((p, m) => onP(30 + Math.round(p * 0.3), m));
      await echoEng.ensureLoaded((p, m) => onP(60 + Math.round(p * 0.25), m));
      onP(88, "Denoising speech with Clear v1.0...");
      const clearOut = await clearEng.enhancePcm(afAudio.noisy, { sampleRate: 16000 });
      lastCleanPcm = clearOut.pcm;
      const siSdr = afAudio.clean ? computeSiSdrDb(afAudio.clean, clearOut.pcm) : null;
      onP(93, "Analyzing VAD, SNR & accent with Pulse v1.0...");
      lastPulseAnalysis = await pulseEng.analyzeAudio(clearOut.pcm, { sampleRate: 16000 });
      onP(97, "Running Echo v1.0 speaker diarization...");
      lastDiar = await echoEng.diarize(clearOut.pcm, echoDim);
      const dt = Math.round(performance.now() - t0);
      if (afCleanUrl) URL.revokeObjectURL(afCleanUrl);
      afCleanUrl = URL.createObjectURL(encodeWavBlob(clearOut.pcm, 16000));
      if ($("af-clean-audio")) $("af-clean-audio").src = afCleanUrl;
      if ($("af-clean-download")) $("af-clean-download").href = afCleanUrl;
      if ($("af-clean-canvas")) drawWaveform($("af-clean-canvas"), clearOut.pcm);
      if ($("af-noisy-canvas")) drawWaveform($("af-noisy-canvas"), afAudio.noisy);
      if ($("af-noisy-audio") && !$("af-noisy-audio").src) setAfClip(afAudio.noisy, afAudio.clean, "Test clip");
      if ($("af-kpis")) {
        $("af-kpis").replaceChildren(
          makeStatCard(`${clearOut.outputRmsDb.toFixed(1)} dB`, "keep", `Output RMS (${clearOut.stats?.rmsDeltaDb >= 0 ? "+" : ""}${clearOut.stats?.rmsDeltaDb ?? 0} dB vs input)`),
          makeStatCard(siSdr !== null ? `${siSdr.toFixed(2)} dB` : `${Number(lastPulseAnalysis.snr_db).toFixed(1)} dB`, "keep", siSdr !== null ? "Clear SI-SDR vs clean ref" : "Pulse estimated SNR"),
          makeStatCard(String(lastPulseAnalysis.accentLabel), "", `${lastPulseAnalysis.segments.length} speech segment(s)`),
          makeStatCard(`${lastDiar.numSpeakers} speaker(s)`, "", `Echo ${echoDim}-d (${dt} ms total)`),
        );
      }
      renderPulseTimelineDom($("af-pulse-timeline"), lastPulseAnalysis);
      renderEchoDiarizationDom($("af-echo-results"), lastDiar, null);
      if ($("af-results")) $("af-results").hidden = false;
      $("af-status").className = "status-line ready";
      $("af-status").textContent = `Clear + Pulse + Echo completed locally in ${dt} ms.`;
      refreshCache();
    });
  });
  $("af-verify-btn")?.addEventListener("click", () => {
    const clipA = lastCleanPcm || afAudio.noisy, clipB = afCompAudio || afAudio.noisy;
    withProgress($("af-verify-btn"), $("af-status"), $("af-progress-wrap"), $("af-progress-fill"), 10, 10, async (onP) => {
      const echoDim = Number($("af-echo-dim")?.value || 192);
      await echoEng.ensureLoaded(onP);
      const ver = await echoEng.verify(clipA, clipB, echoDim);
      renderEchoDiarizationDom($("af-echo-results"), lastDiar, ver);
      if ($("af-results")) $("af-results").hidden = false;
      $("af-status").className = "status-line ready";
      $("af-status").textContent = `Echo verify (${echoDim}-d): cosine=${ver.cosineSimilarity.toFixed(4)} (${ver.sameSpeaker ? "SAME SPEAKER" : "DIFFERENT SPEAKERS"}).`;
      refreshCache();
    });
  });

  bindSegmented("[data-embed-preset]", (b) => { if ($("ss-embed-query")) $("ss-embed-query").value = b.dataset.embedPreset || ""; });
  bindSegmented("[data-guard-sample]", (b) => { if ($("ss-guard-input")) $("ss-guard-input").value = b.dataset.guardSample || ""; });
  $("ss-embed-run-btn")?.addEventListener("click", () => {
    const query = ($("ss-embed-query")?.value || "").trim(), docs = ($("ss-embed-corpus")?.value || "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    if (!query || !docs.length) return;
    withProgress($("ss-embed-run-btn"), $("ss-embed-status"), $("ss-embed-progress-wrap"), $("ss-embed-progress-fill"), 8, 8, async (onP) => {
      const t0 = performance.now(), dim = Number($("ss-embed-dim")?.value || 384), binary = $("ss-embed-quant")?.value === "binary";
      await embedEng.ensureLoaded(onP);
      const ranked = await embedEng.search(query, docs, { dim, binary, topK: docs.length });
      const elapsedMs = performance.now() - t0;
      renderEmbedResultsDom($("ss-embed-results"), query, ranked, { dim, binary, elapsedMs });
      $("ss-embed-status").className = "status-line ready";
      $("ss-embed-status").textContent = `Ranked ${docs.length} docs locally (${dim}-d ${binary ? "1-bit" : "FP32"}) in ${Math.round(elapsedMs)} ms.`;
      refreshCache();
    });
  });
  $("ss-guard-run-btn")?.addEventListener("click", () => {
    const text = ($("ss-guard-input")?.value || "").trim(); if (!text) return;
    withProgress($("ss-guard-run-btn"), $("ss-guard-status"), $("ss-guard-progress-wrap"), $("ss-guard-progress-fill"), 8, 8, async (onP) => {
      const t0 = performance.now(); await guardEng.ensureLoaded(onP);
      const res = await guardEng.scan(text), elapsedMs = Math.round(performance.now() - t0);
      renderGuardReportDom($("ss-guard-results"), res);
      $("ss-guard-status").className = "status-line ready";
      $("ss-guard-status").textContent = `Guard v2.0 scanned locally in ${elapsedMs} ms (${res.piiCount} PII span(s), ${res.safe ? "safe" : res.safetyLabel}).`;
      refreshCache();
    });
  });
  bindSegmented("[data-vibe-sample]", (b) => { if ($("ss-vibe-input")) $("ss-vibe-input").value = b.dataset.vibeSample || ""; });
  bindSegmented("[data-rank-preset]", (b) => { if ($("ss-rank-query")) $("ss-rank-query").value = b.dataset.rankPreset || ""; });
  $("ss-vibe-run-btn")?.addEventListener("click", () => {
    const text = ($("ss-vibe-input")?.value || "").trim(); if (!text) return;
    withProgress($("ss-vibe-run-btn"), $("ss-vibe-status"), $("ss-vibe-progress-wrap"), $("ss-vibe-progress-fill"), 8, 8, async (onP) => {
      const t0 = performance.now(); await vibeEng.ensureLoaded(onP);
      const res = await vibeEng.analyze(text), elapsedMs = Math.round(performance.now() - t0);
      renderVibeReportDom($("ss-vibe-results"), res);
      $("ss-vibe-status").className = "status-line ready";
      $("ss-vibe-status").textContent = `Vibe v1.0 (${res.fallbackMode ? "lexical fallback" : "ONNX"}) analyzed in ${elapsedMs} ms (${res.sentiment} / ${res.emotion} / ${res.register} / ${res.urgencyLabel}).`;
      refreshCache();
    });
  });
  $("ss-rank-run-btn")?.addEventListener("click", () => {
    const query = ($("ss-rank-query")?.value || "").trim(), docs = ($("ss-rank-corpus")?.value || "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    if (!query || !docs.length) return;
    withProgress($("ss-rank-run-btn"), $("ss-rank-status"), $("ss-rank-progress-wrap"), $("ss-rank-progress-fill"), 6, 6, async (onP) => {
      const t0 = performance.now();
      let stage1Hits;
      try {
        await embedEng.ensureLoaded((p, m) => onP(Math.round(p * 0.45), m));
        stage1Hits = await embedEng.search(query, docs, { dim: 384, binary: false, topK: docs.length });
      } catch (err) {
        reportDiagnostic("studio-rank-stage1-fallback", err);
        stage1Hits = rerankLexicalFallback(query, docs, docs.length).map((h) => ({ text: h.doc, score: h.prob }));
      }
      const candDocs = stage1Hits.map((h) => h.text);
      let stage2Ranked, fallbackMode = false;
      try {
        await rankEng.ensureLoaded((p, m) => onP(50 + Math.round(p * 0.45), m));
        stage2Ranked = await rankEng.rerank(query, candDocs, candDocs.length);
      } catch (err) {
        reportDiagnostic("studio-rank-stage2-fallback", err);
        stage2Ranked = rerankLexicalFallback(query, candDocs, candDocs.length);
        fallbackMode = true;
      }
      const rows = stage2Ranked.map((r, afterIdx) => {
        const beforeRank = r.index + 1, afterRank = afterIdx + 1;
        return { afterRank, beforeRank, delta: beforeRank - afterRank, doc: r.doc, stage1Score: Number(stage1Hits[r.index]?.score ?? 0), rankScore: Number(r.score ?? 0), rankProb: Number(r.prob ?? 0) };
      });
      const elapsedMs = performance.now() - t0;
      renderRankResultsDom($("ss-rank-results"), query, rows, { elapsedMs, fallbackMode });
      $("ss-rank-status").className = "status-line ready";
      $("ss-rank-status").textContent = `2-Stage Embed -> ${fallbackMode ? "Overlap Fallback" : "Rank v1.0 ONNX"} reranked ${rows.length} docs in ${Math.round(elapsedMs)} ms.`;
      refreshCache();
    });
  });

  let tmAudioPcm = synthesizeNoisyTestClip(15, 2.0, 16000).clean;
  if ($("tm-vision-canvas")) renderTextStripToCanvas($("tm-vision-canvas"), $("tm-vision-text")?.value || "ঢাকা থেকে চট্টগ্রাম ট্রেন");
  $("tm-render-canvas-btn")?.addEventListener("click", () => renderTextStripToCanvas($("tm-vision-canvas"), $("tm-vision-text")?.value || "বাংলা"));
  $("tm-vision-file")?.addEventListener("change", async () => {
    const f = $("tm-vision-file").files?.[0], cvs = $("tm-vision-canvas"); if (!f || !cvs) return;
    try {
      const bmp = await createImageBitmap(f), ctx = cvs.getContext("2d");
      ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, cvs.width, cvs.height); ctx.drawImage(bmp, 0, 0, cvs.width, cvs.height);
    } catch (err) { reportDiagnostic("tm-vision-img", err); }
  });
  $("tm-audio-file")?.addEventListener("change", async () => {
    const f = $("tm-audio-file").files?.[0]; if (!f) return;
    try { tmAudioPcm = (await decodeAudioFile16k(f)).pcm; if ($("tm-audio-label")) $("tm-audio-label").textContent = `Audio source: ${f.name} (${(tmAudioPcm.length / 16000).toFixed(2)}s @ 16 kHz)`; }
    catch (err) { reportDiagnostic("tm-audio-file", err); }
  });
  $("tm-audio-sample-btn")?.addEventListener("click", async () => {
    try {
      const resp = await fetch(`./assets/samples/${ALL_SAMPLES[2][0]}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const c = new (window.AudioContext || window.webkitAudioContext)(), dec = await c.decodeAudioData(await resp.arrayBuffer());
      const pcm = dec.getChannelData(0), sr = dec.sampleRate; c.close().catch((e) => reportDiagnostic("tm-sample-close", e));
      tmAudioPcm = sr === 16000 ? Float32Array.from(pcm) : resampleFir(pcm, sr, 16000);
      if ($("tm-audio-label")) $("tm-audio-label").textContent = `Audio source: Voice v2.0 BD Female (${(tmAudioPcm.length / 16000).toFixed(2)}s @ 16 kHz)`;
    } catch (err) {
      reportDiagnostic("tm-sample-fetch", err);
      tmAudioPcm = synthesizeNoisyTestClip(15, 2.0, 16000).clean;
      if ($("tm-audio-label")) $("tm-audio-label").textContent = "Audio source: local synthetic Bangla speech-band probe";
    }
  });
  $("tm-run-btn")?.addEventListener("click", () => {
    const textQuery = ($("tm-text-input")?.value || "").trim(), corpusLines = ($("tm-text-corpus")?.value || "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    if (!textQuery || !corpusLines.length) return;
    withProgress($("tm-run-btn"), $("tm-status"), $("tm-progress-wrap"), $("tm-progress-fill"), 6, 6, async (onP) => {
      const t0 = performance.now(), dim = Number($("tm-dim")?.value || 384);
      await bridgeEng.ensureLoaded(onP);
      const vTxt = await bridgeEng.encodeText(textQuery, dim);
      const vAud = await bridgeEng.encodeAudio(tmAudioPcm, dim);
      const vVis = await bridgeEng.encodeImageGrayscale(canvasToBridgeGrayscale($("tm-vision-canvas"), 48, 256), dim);
      const corpusVecs = await bridgeEng.encodeText(corpusLines, dim);
      const embs = [vTxt, vAud, vVis], labels = ["Text", "Audio", "Vision"];
      const simMatrix = embs.map((ea) => embs.map((eb) => bridgeEng.cosineSimilarity(ea, eb)));
      const ranked = bridgeEng.crossModalSearch(vAud, corpusVecs, { topK: corpusLines.length }).map((r) => ({ ...r, text: corpusLines[r.index] }));
      renderTriModalResultsDom($("tm-matrix"), $("tm-search-results"), labels, simMatrix, ranked, dim);
      $("tm-status").className = "status-line ready";
      $("tm-status").textContent = `Bridge v1.0 (${dim}-d) encoded Text, Audio & Vision in ${Math.round(performance.now() - t0)} ms.`;
      refreshCache();
    });
  });

  async function refreshCache() {
    const el = $("cache-summary"), b = $("cache-clear-btn"), st = await inspectModelCache();
    if (!st.supported) { el.textContent = "Browser Cache API unavailable in this context (private window). Models run in memory."; b.hidden = true; return; }
    if (!st.entries.length) { el.textContent = "0 MB cached locally. Run Voice or Sense above to cache weights once in your browser."; b.hidden = true; return; }
    el.textContent = `${st.entries.length} model file${st.entries.length > 1 ? "s" : ""} cached locally (${(st.totalBytes / 1e6).toFixed(1)} MB total): ${st.entries.map((e) => e.name).join(", ")}`; b.hidden = false;
  }
  $("cache-clear-btn").addEventListener("click", async () => { await clearModelCache(); await refreshCache(); });
  (async () => {
    const [oL, oV2L, oV2P] = ["opt-voice-lite", "opt-voice-v2-lite", "opt-voice-v2-pro"].map($), [hL, hV2L, hV2P] = await Promise.all([voiceEng.hasVariant("lite"), voiceEng.hasVariant("v2-lite-int8"), voiceEng.hasVariant("v2-pro-int8")]);
    for (const [has, opt, val, v2] of [[hL, oL, "lite", false], [hV2L, oV2L, "v2-lite-int8", true], [hV2P, oV2P, "v2-pro-int8", true]]) if (has && opt) { opt.disabled = false; if (v2) opt.hidden = false; if (pendVar === val) { vVar.value = val; if (v2) syncVBtns(true); pendVar = null; } }
    try { const sr = await fetch("./models/shobdo-sense-meta.json"); if (sr.ok) syncSV2(await sr.json()); } catch (e) { reportDiagnostic("sense-meta-probe", e); }
    const okF = new Set((await Promise.all(ALL_SAMPLES.filter((s) => s[4]).map(async (s) => { try { return (await fetch(`./assets/samples/${s[0]}`, { method: "HEAD" })).ok ? s[0] : null; } catch (e) { reportDiagnostic("sample-probe", e); return null; } }))).filter(Boolean));
    availSamp = ALL_SAMPLES.filter((s) => !s[4] || okF.has(s[0])); renderGrid();
  })();
  (async () => {
    try {
      const r = await fetch("./assets/metrics.json"); if (!r.ok) return;
      const { voice: v = {}, sense: s = {}, voice_v2: v2 = {}, sense_v2: s2 = {}, ear_v1: e1 = {}, read_v1: r1 = {}, vibe_v1: vb1 = null, rank_v1: rk1 = null } = await r.json(), asr = v.asr_eval || {}, bestV = (asr.shobdo_v02_gan_polish || asr.shobdo_v01_polish || {}).overall, humV = (asr.human_recordings || {}).overall;
      if ($("ledger-vibe-rank") && (vb1 || rk1)) {
        const vbF1 = vb1?.sentiment_f1 ?? vb1?.macro_f1 ?? vb1?.accuracy_pct;
        const rkMrr = rk1?.mrr10 ?? rk1?.mrr_at_10 ?? rk1?.ndcg10;
        $("ledger-vibe-rank").textContent = rkMrr !== undefined ? `${Number(rkMrr).toFixed(4)} MRR@10` : (vbF1 !== undefined ? `${Number(vbF1).toFixed(2)} Vibe` : "4 Heads + 2-Stage");
        $("ledger-vibe-rank-lbl").textContent = `Vibe v1.0 (${vb1?.onnx_mb ?? 2.96} MB affect/register/urgency) + Rank v1.0 (${rk1?.onnx_mb ?? 5.12} MB 2-stage reranker)`;
      }
      if (bestV) { $("ledger-voice-per").textContent = `${bestV.per_pct}% PER`; $("ledger-voice-per-lbl").textContent = humV ? `Unseen test set (${bestV.n_sentences} sentences vs ${humV.per_pct}% human ref)` : `Unseen IndicTTS test set (${bestV.n_sentences} sentences)`; }
      if (v2.voice_v2_verification) { $("ledger-voice-speed").textContent = `${v2.voice_v2_verification.cpu_1t_rtf}× RT`; $("ledger-voice-speed-lbl").textContent = `Voice v2.0 Safe-INT8 (${v2.voice_v2_verification.onnx_safe_int8_mb} MB, 4 speakers bn-IN + bn-BD)`; }
      else if (v.onnx_export) { $("ledger-voice-speed").textContent = `${v.onnx_export.cpu_1t_realtime_factor}× RT`; $("ledger-voice-speed-lbl").textContent = `1-thread CPU (${v.onnx_export.size_mb} MB ONNX${v.onnx_export_lite ? ` · Lite ${v.onnx_export_lite.cpu_1t_realtime_factor}×` : ""})`; }
      const s2M = s2.export_pure_int8?.total_mb ?? s2.export_pure_int8?.bundle_gate?.total_mb;
      if (s2M !== undefined) { $("ledger-sense-size").textContent = `${Number(s2M).toFixed(2)} MB`; const tp = s2.onnx_export?.cpu_1t_tokens_per_sec ?? s.onnx_export?.cpu_1t_tokens_per_sec; $("ledger-sense-size-lbl").textContent = `Sense v2.0 10-mode Pure-INT8${tp ? ` (${tp} tok/s on 1 CPU thread)` : ""}`; }
      else if (s.onnx_export) { $("ledger-sense-size").textContent = `${s.onnx_export.total_mb} MB`; $("ledger-sense-size-lbl").textContent = `Split INT8 ONNX (${s.onnx_export.cpu_1t_tokens_per_sec} tok/s on 1 CPU thread)`; }
      const vsh = s2.benchmarks?.vashantor_dialect_bn || s.benchmarks?.vashantor_dialect_bn; if (vsh) { $("ledger-sense-vash").textContent = `${vsh.region_acc_pct}% ID`; $("ledger-sense-vash-lbl").textContent = `Vashantor 5-region dialects (${vsh.cer_pct}% CER, ${vsh.bleu} BLEU)`; }
      const es8 = e1.benchmarks_streaming_int8_beam8?.subakko_bd_test || e1.benchmarks_streaming_int8?.subakko_bd_test, ei8 = e1.benchmarks_streaming_int8_beam8?.indictts_in_test;
      if ($("ledger-ear-cer") && es8 && e1.onnx_export) { const ec = Number(es8.beam8_cer_pct ?? es8.cer_pct).toFixed(2), em = e1.cpu_1t_chunk_320ms_latency_ms ?? es8.cpu_1t_chunk_320ms_ms; $("ledger-ear-cer").textContent = `${ec}% CER`; $("ledger-ear-cer-lbl").textContent = `Ear ${e1.revision || "v1.3"} FC22 (${e1.onnx_export.size_mb} MB INT8${ei8 ? ` · ${Number(ei8.beam8_cer_pct ?? ei8.cer_pct).toFixed(2)}% IN` : ""}${em ? ` · ${Number(em).toFixed(2)} ms` : ""})`; }
      const rPr = r1.benchmarks_int8?.printed_multifont, rWd = r1.benchmarks_int8?.wild_camera_printed, rPm = r1.cpu_1t_page_10lines_total_ms;
      if ($("ledger-read-cer") && rPr && r1.onnx_export) { $("ledger-read-cer").textContent = `${Number(rPr.cer_pct).toFixed(2)}% CER`; $("ledger-read-cer-lbl").textContent = `Read ${r1.revision || "v2.1"} OCR (${r1.onnx_export.total_mb} MB INT8${rWd ? ` · ${Number(rWd.cer_pct).toFixed(2)}% Wild Cam` : ""}${rPm ? ` · ${Number(rPm).toFixed(1)} ms` : ""})`; }
    } catch (e) { reportDiagnostic("metrics-fetch", e); }
  })();
  if (typeof navigator !== "undefined" && "serviceWorker" in navigator) navigator.serviceWorker.register("./sw.js").catch((e) => reportDiagnostic("sw-register", e));
  const prm = new URLSearchParams(window.location.search), rTab = (prm.get("tab") || "").trim().toLowerCase(), hTab = location.hash.replace("#", "").trim().toLowerCase(), mP = prm.get("mode"), tP = prm.get("text")?.trim(), spP = prm.get("speed");
  const resTab = VALID_TABS.includes(rTab) ? rTab : (VALID_TABS.includes(hTab) ? hTab : "voice"); popSPre("<bn>");
  if (resTab === "voice") { const vp = (prm.get("variant") || "").trim().toLowerCase(); if (["lite", "v2-lite-int8", "v2-pro-int8"].includes(vp)) pendVar = vp; if (mP && VALID_VOICES.has(mP)) setV(mP); if (spP !== null) { const sp = Number(spP); if (Number.isFinite(sp) && sp >= 0.75 && sp <= 1.35) { vSpd.value = sp.toFixed(2); $("voice-speed-val").textContent = `${sp.toFixed(2)}×`; } } if (tP) vIn.value = tP; }
  else if (resTab === "sense") { const nm = mP ? SENSE_MODE_MAP[mP.trim().toLowerCase()] : null; if (nm) setSMode(nm, { resetInput: !tP }); if (tP) sIn.value = tP; }
  else if (tP) pIn.value = tP;
  syncPairs(); selectTab(resTab); renderPhonoLab(); renderGrid(); refreshCache();
}
if (typeof document !== "undefined") initStudio();
