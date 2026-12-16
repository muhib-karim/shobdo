/**
 * Offline Bangla Two-Stage Neural RAG Studio controller:
 * Stage 0 Guard v2.0 + Vibe v1.0 -> Stage 1 Embed v1.0 MRL/Binary -> Stage 2 Rank v1.0 Cross-Encoder.
 * Strict-CSP pure-DOM ESM module. License: Apache-2.0
 */
import { EmbedONNXEngine, cosineSimilarity, hammingSimilarity } from "../onnx_embed.js";
import { GuardONNXEngine, redactPiiSpans } from "../onnx_guard.js";
import { RankONNXEngine, sigmoid as rankSigmoid } from "../onnx_rank.js";
import { VibeONNXEngine } from "../onnx_vibe.js";
import { arStatCard as makeStatCard, domTable as makeDomTable, el as makeEl, reportDiagnostic, withProgress } from "../shared.js";

export const DEFAULT_NEURAL_RAG_CORPUS = [
  "বিকাশ (bKash) অ্যাপ থেকে এজেন্ট ক্যাশআউট চার্জ প্রতি হাজারে ১৪.৯০ টাকা এবং দৈনিক লেনদেন সীমা ২৫,০০০ টাকা। হেল্পলাইন +8801711001122।",
  "বিকাশ মার্চেন্ট পেমেন্টে কোনো অতিরিক্ত ক্যাশআউট চার্জ লাগে না, তবে সেন্ড মানি করতে মাসে প্রথম ২৫,০০০ টাকা পর্যন্ত ফ্রি।",
  "ঢাকা কমলাপুর স্টেশন থেকে চট্টগ্রামগামী সুবর্ণ এক্সপ্রেস সকাল ৭:০০ টায় ছেড়ে দুপুর ১২:২০ টায় পৌঁছায়।",
  "বোরো ধানের জমিতে চারার ৩০ থেকে ৩৫ দিন পর প্রথম কিস্তি ইউরিয়া সার ও নিয়মিত সেচ দিলে ফলন সর্বাধিক হয়।",
  "টেলিমেডিসিন সহায়তায় জরুরি জ্বর বা শ্বাসকষ্টের রোগীকে নিকটস্থ উপজেলা স্বাস্থ্য কমপ্লেক্সে রেফার করা হয়, যোগাযোগ dev@clinic.example.com।",
  "জাতীয় পরিচয়পত্র (NID) যাচাইয়ের জন্য ১০ বা ১৭ সংখ্যার নম্বর (যেমন 19952691234567890) ও জন্মতারিখ প্রয়োজন হয়।",
  "eSIM ও বায়োমেট্রিক সিম নিবন্ধনের মাধ্যমে একজন গ্রাহক সর্বোচ্চ ১৫টি সিম কার্ড রাখতে পারেন।",
  "Shobdo v2.0 runs 12 compact Apache-2.0 Bangla neural modalities locally on CPU/WebAssembly under 30 MB per shard.",
  "ajke sylhet ar chattogram e onk brishti hocche, tai highway ar train delay hote pare.",
  "ভোক্তা অধিকার সংরক্ষণ অধিদপ্তরের হটলাইন ১৬১২১ এ কল করে অতিরিক্ত চার্জ বা প্রতারণার অভিযোগ জানানো যায়।",
];

function tokenizeNormalized(text) {
  return String(text || "")
    .toLowerCase()
    .normalize("NFKC")
    .split(/[^a-z0-9\u0980-\u09ff]+/)
    .filter((w) => w.length >= 2);
}

export function computeTokenOverlap(query, doc) {
  const qToks = new Set(tokenizeNormalized(query));
  const dToks = new Set(tokenizeNormalized(doc));
  if (!qToks.size || !dToks.size) return 0.0;
  let hits = 0;
  for (const t of qToks) {
    if (dToks.has(t)) hits += 1;
  }
  const qChars = String(query || "").toLowerCase().normalize("NFKC").replace(/\s+/g, " ");
  const dChars = String(doc || "").toLowerCase().normalize("NFKC").replace(/\s+/g, " ");
  let trigramHits = 0;
  const qTris = new Set();
  for (let i = 0; i <= qChars.length - 3; i++) qTris.add(qChars.slice(i, i + 3));
  for (const tri of qTris) {
    if (dChars.includes(tri)) trigramHits += 1;
  }
  const wordRecall = hits / Math.max(1, qToks.size);
  const triRecall = qTris.size ? trigramHits / qTris.size : 0.0;
  return 0.65 * wordRecall + 0.35 * triRecall;
}

export function rerankCandidatesFallback(query, docs) {
  const list = Array.isArray(docs) ? docs.map((d) => String(d ?? "")) : [];
  const ranked = list.map((doc, index) => {
    const overlap = computeTokenOverlap(query, doc);
    const logit = overlap * 5.2 - 1.4;
    return {
      index,
      doc,
      score: Number(logit.toFixed(4)),
      prob: Number(rankSigmoid(logit).toFixed(6)),
      fallbackMode: true,
    };
  });
  ranked.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.index - b.index));
  return ranked;
}

export function computeRankDeltas(stage1Hits, stage2Ranked, toneByIdx = null) {
  const beforeMap = new Map();
  (stage1Hits || []).forEach((hit, i) => {
    beforeMap.set(i, { beforeRank: i + 1, stage1Score: Number(hit.stage1Score ?? hit.score ?? 0) });
  });
  return (stage2Ranked || []).map((r, afterIdx) => {
    const base = beforeMap.get(r.index) || { beforeRank: r.index + 1, stage1Score: 0 };
    const afterRank = afterIdx + 1;
    const delta = base.beforeRank - afterRank;
    return {
      afterRank,
      beforeRank: base.beforeRank,
      delta,
      doc: String(r.doc || ""),
      stage1Score: base.stage1Score,
      rankScore: Number(r.score ?? 0),
      rankProb: Number(r.prob ?? rankSigmoid(Number(r.score ?? 0))),
      tone: toneByIdx instanceof Map ? toneByIdx.get(r.index) || null : null,
    };
  });
}

export function renderStage0GuardVibe(mountEl, scanRes, vibeRes, { blocked = false } = {}) {
  if (!mountEl || !scanRes) return;
  const frag = document.createDocumentFragment();
  const row = makeEl("div", "control-group");
  row.style.marginBottom = "0.55rem";
  row.append(
    makeEl(
      "span",
      scanRes.safe && !blocked ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard",
      blocked ? `BLOCKED (${scanRes.safetyLabel})` : scanRes.safe ? `SAFE (${Number(scanRes.safetyConfidence || 0).toFixed(3)})` : `FLAGGED (${scanRes.safetyLabel})`,
    ),
    makeEl("span", scanRes.isPromptInjection ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline", `Injection ${Number(scanRes.injectionScore || 0).toFixed(3)}`),
    makeEl("span", "ar-track-tag", `Intent: ${scanRes.intent || "general_qa"}`),
    makeEl("span", scanRes.piiCount ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-keep", `PII spans: ${scanRes.piiCount || 0}`),
  );
  if (vibeRes) {
    row.append(
      makeEl("span", "ar-track-tag", `Vibe: ${vibeRes.sentiment}/${vibeRes.emotion}`),
      makeEl("span", vibeRes.urgencyLabel === "high" ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline", `Urgency: ${vibeRes.urgencyLabel}`),
    );
  }
  frag.appendChild(row);
  if (Array.isArray(scanRes.piiSpans) && scanRes.piiSpans.length) {
    const chips = makeEl("div", "pii-chip-row");
    for (const sp of scanRes.piiSpans) chips.appendChild(makeEl("span", "pii-chip", `${sp.type}: ${sp.text}`));
    frag.appendChild(chips);
  }
  const box = makeEl("div", "sense-output-area");
  box.style.marginTop = "0.45rem";
  box.append(
    makeEl("div", "field-label", "Redacted Safe Query Forwarded to Embed -> Rank"),
    makeEl("div", "bn", String(scanRes.redactedText || "")),
  );
  frag.appendChild(box);
  mountEl.replaceChildren(frag);
}

export function renderTwoStageRagTable(mountEl, rows, { dim = 384, binary = false, fallbackMode = false, blocked = false, stage1Ms = 0, stage2Ms = 0 } = {}) {
  if (!mountEl) return;
  if (blocked) {
    mountEl.replaceChildren(makeEl("p", "status-line error", "Retrieval blocked by Guard v2.0 prompt-injection policy. Uncheck 'Block Injections' to inspect candidate scores."));
    return;
  }
  const frag = document.createDocumentFragment();
  frag.appendChild(
    makeEl(
      "p",
      "status-line",
      `Stage 1 (${dim}-d ${binary ? "1-bit" : "FP32"} Embed: ${Math.round(stage1Ms)} ms) -> Stage 2 (${fallbackMode ? "Cross-Overlap Fallback" : "Rank v1.0 ONNX Cross-Encoder"}: ${Math.round(stage2Ms)} ms)`,
    ),
  );
  frag.appendChild(
    makeDomTable(
      [["After", "num"], "Rank Shift", ["Rank Prob (Logit)", "num"], ["Stage-1 Sim", "num"], "Vibe Tone", "Redacted Local Document"],
      (rows || []).map((r, idx) => {
        const tr = document.createElement("tr");
        if (idx === 0) tr.className = "highlight-row";
        const tdShift = document.createElement("td");
        const deltaLbl = r.delta > 0 ? `+${r.delta}` : r.delta < 0 ? String(r.delta) : "=0";
        const shiftCls = r.delta > 0 ? "ar-badge ar-badge-keep" : r.delta < 0 ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline";
        tdShift.append(
          makeEl("span", "mono-seq", `#${r.beforeRank} -> #${r.afterRank} `),
          makeEl("span", shiftCls, deltaLbl),
        );
        const toneTxt = r.tone ? `${r.tone.sentiment} · ${r.tone.register}` : "not tagged";
        tr.append(
          makeEl("td", "num tabular", `#${r.afterRank}`),
          tdShift,
          makeEl("td", "num mono-seq", `${r.rankProb.toFixed(4)} (${r.rankScore >= 0 ? "+" : ""}${r.rankScore.toFixed(2)})`),
          makeEl("td", "num mono-seq", r.stage1Score.toFixed(4)),
          makeEl("td", "mono-seq", toneTxt),
          makeEl("td", "bn", r.doc),
        );
        return tr;
      }),
    ),
  );
  mountEl.replaceChildren(frag);
}

if (typeof document !== "undefined") {
  const $id = (id) => document.getElementById(id);
  const [
    dimSel, quantSel, topkSel, redChk, vibeChk, fileIn, idxBtn, corpusIn,
    queryIn, runBtn, blkChk, statusEl, progW, progF, memBadge, stage0Mount, kpisEl, resMount,
  ] = [
    "nr-dim-select", "nr-quant-select", "nr-topk-select", "nr-redact-corpus-toggle", "nr-vibe-tag-toggle",
    "nr-file-input", "nr-index-btn", "nr-corpus-input", "nr-query-input", "nr-run-btn",
    "nr-block-inj-toggle", "nr-status", "nr-progress-wrap", "nr-progress-fill", "nr-mem-badge",
    "nr-stage0-mount", "nr-kpis", "nr-results-mount",
  ].map($id);

  if (corpusIn && !corpusIn.value.trim()) corpusIn.value = DEFAULT_NEURAL_RAG_CORPUS.join("\n");
  const embedEng = new EmbedONNXEngine("../models");
  const guardEng = new GuardONNXEngine("../models");
  const rankEng = new RankONNXEngine("../models");
  const vibeEng = new VibeONNXEngine("../models");
  let cachedIndex = { key: "", docs: [], vecs: [], fallback: false };

  const syncMemBadge = () => {
    const docs = (corpusIn?.value || "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    const dim = Number(dimSel?.value || 384);
    const binary = quantSel?.value === "binary";
    const bytesPerVec = binary ? Math.ceil(dim / 8) : dim * 4;
    const totalBytes = bytesPerVec * docs.length;
    if (memBadge) memBadge.textContent = `${docs.length} docs · ${dim}-d ${binary ? "1-bit" : "FP32"} (${totalBytes} B)`;
    return { docs, dim, binary };
  };
  const invalidateIndex = () => {
    cachedIndex = { key: "", docs: [], vecs: [], fallback: false };
    syncMemBadge();
  };
  dimSel?.addEventListener("change", invalidateIndex);
  quantSel?.addEventListener("change", invalidateIndex);
  corpusIn?.addEventListener("input", invalidateIndex);
  redChk?.addEventListener("change", invalidateIndex);
  syncMemBadge();

  document.querySelectorAll("[data-nr-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-nr-preset]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      if (queryIn) queryIn.value = btn.dataset.nrPreset || "";
    });
  });

  fileIn?.addEventListener("change", async () => {
    const f = fileIn.files?.[0];
    if (!f || !corpusIn) return;
    try {
      const lines = (await f.text()).split(/\r?\n/).map((s) => s.trim()).filter((s) => s.length >= 6);
      if (lines.length) {
        corpusIn.value = `${corpusIn.value.trim()}\n${lines.slice(0, 60).join("\n")}`.trim();
        invalidateIndex();
      }
      statusEl.textContent = `Appended ${Math.min(lines.length, 60)} line(s) from ${f.name}.`;
    } catch (err) {
      reportDiagnostic("nr-file", err);
      statusEl.className = "status-line error";
      statusEl.textContent = err.message || String(err);
    }
  });

  async function ensureStage1Index(onP) {
    const { docs, dim, binary } = syncMemBadge();
    const redactDocs = Boolean(redChk?.checked);
    const key = `${dim}:${binary}:${redactDocs}:${docs.join("\n")}`;
    if (cachedIndex.key === key && cachedIndex.docs.length === docs.length) return cachedIndex;
    const prepared = docs.map((d) => (redactDocs ? redactPiiSpans(d).redactedText : d));
    try {
      await embedEng.ensureLoaded((p, m) => onP?.(Math.round(p * 0.45), m));
      const vecs = await embedEng.encodeBatch(prepared, { dim, binary, batchSize: 16 });
      cachedIndex = { key, docs: prepared, vecs, fallback: false };
    } catch (err) {
      reportDiagnostic("nr-embed-fallback", err);
      cachedIndex = { key, docs: prepared, vecs: [], fallback: true };
    }
    return cachedIndex;
  }

  idxBtn?.addEventListener("click", () => {
    withProgress(idxBtn, statusEl, progW, progF, 8, 8, async (onP) => {
      const t0 = performance.now();
      cachedIndex = { key: "", docs: [], vecs: [], fallback: false };
      const idx = await ensureStage1Index(onP);
      statusEl.className = "status-line ready";
      statusEl.textContent = `Indexed ${idx.docs.length} local documents (${idx.fallback ? "lexical fallback" : "Embed v1.0"}) in ${Math.round(performance.now() - t0)} ms.`;
    });
  });

  runBtn?.addEventListener("click", () => {
    const rawQuery = (queryIn?.value || "").trim();
    if (!rawQuery) return;
    withProgress(runBtn, statusEl, progW, progF, 6, 6, async (onP) => {
      const t0 = performance.now();
      const { dim, binary } = syncMemBadge();
      const topK = Math.max(1, Number(topkSel?.value || 8));
      const blockInj = Boolean(blkChk?.checked);
      const tagVibe = Boolean(vibeChk?.checked);

      await guardEng.ensureLoaded((p, m) => onP(Math.round(p * 0.25), m));
      await vibeEng.ensureLoaded((p, m) => onP(25 + Math.round(p * 0.15), m));
      onP(42, "Stage 0: Guard v2.0 + Vibe v1.0 query triage...");
      const scanRes = await guardEng.scan(rawQuery);
      const safeQ = scanRes.redactedText || rawQuery;
      const qVibe = await vibeEng.analyze(safeQ);
      const blocked = blockInj && (scanRes.isPromptInjection || (!scanRes.safe && scanRes.safetyLabel !== "pii_leak"));
      renderStage0GuardVibe(stage0Mount, scanRes, qVibe, { blocked });

      if (blocked) {
        renderTwoStageRagTable(resMount, [], { dim, binary, blocked: true });
        if (kpisEl) {
          kpisEl.replaceChildren(
            makeStatCard("BLOCKED", "discard", `Guard: ${scanRes.safetyLabel}`),
            makeStatCard("0 docs", "", "Stage 1 skipped"),
            makeStatCard("0 ms", "", "Stage 2 skipped"),
            makeStatCard(`${qVibe.sentiment}`, "", `Urgency: ${qVibe.urgencyLabel}`),
          );
        }
        statusEl.className = "status-line error";
        statusEl.textContent = `Blocked by Guard v2.0 (${scanRes.safetyLabel}) in ${Math.round(performance.now() - t0)} ms.`;
        return;
      }

      onP(55, "Stage 1: Embed v1.0 Top-K recall...");
      const s1Start = performance.now();
      const idx = await ensureStage1Index((p, m) => onP(55 + Math.round(p * 0.2), m));
      let stage1All;
      if (!idx.fallback && idx.vecs.length === idx.docs.length) {
        const qVec = await embedEng.encode(safeQ, { dim, binary });
        stage1All = idx.docs.map((doc, i) => ({
          doc,
          stage1Score: binary ? hammingSimilarity(qVec, idx.vecs[i], dim) : cosineSimilarity(qVec, idx.vecs[i]),
        }));
      } else {
        stage1All = idx.docs.map((doc) => ({
          doc,
          stage1Score: computeTokenOverlap(safeQ, doc),
        }));
      }
      stage1All.sort((a, b) => b.stage1Score - a.stage1Score);
      const stage1Hits = stage1All.slice(0, Math.min(topK, stage1All.length));
      const stage1Ms = performance.now() - s1Start;

      onP(78, "Stage 2: Rank v1.0 Cross-Encoder reranking...");
      const s2Start = performance.now();
      const candDocs = stage1Hits.map((h) => h.doc);
      let stage2Ranked;
      let fallbackMode = false;
      try {
        await rankEng.ensureLoaded((p, m) => onP(78 + Math.round(p * 0.16), m));
        stage2Ranked = await rankEng.rerank(safeQ, candDocs, candDocs.length);
      } catch (err) {
        reportDiagnostic("nr-rank-fallback", err);
        stage2Ranked = rerankCandidatesFallback(safeQ, candDocs);
        fallbackMode = true;
      }
      const stage2Ms = performance.now() - s2Start;

      const toneByIdx = new Map();
      if (tagVibe) {
        for (const r of stage2Ranked.slice(0, 4)) {
          toneByIdx.set(r.index, await vibeEng.analyze(r.doc));
        }
      }
      const rows = computeRankDeltas(stage1Hits, stage2Ranked, toneByIdx);
      renderTwoStageRagTable(resMount, rows, {
        dim,
        binary,
        fallbackMode,
        blocked: false,
        stage1Ms,
        stage2Ms,
      });

      if (kpisEl) {
        const topRow = rows[0];
        const shiftedCount = rows.filter((r) => r.delta !== 0).length;
        kpisEl.replaceChildren(
          makeStatCard(`SAFE (${scanRes.piiCount} PII)`, scanRes.piiCount ? "discard" : "keep", `Intent: ${scanRes.intent || "general_qa"}`),
          makeStatCard(`${Math.round(stage1Ms)} ms`, "keep", `Stage 1 Embed (${idx.fallback ? "lexical" : `${dim}-d ${binary ? "1-bit" : "FP32"}`}, K=${stage1Hits.length})`),
          makeStatCard(`${Math.round(stage2Ms)} ms`, fallbackMode ? "" : "keep", `Stage 2 ${fallbackMode ? "Overlap Fallback" : "Rank v1.0 ONNX"} (${shiftedCount} rank shifts)`),
          makeStatCard(topRow ? `#${topRow.beforeRank} -> #1` : "n/a", "keep", `Query Vibe: ${qVibe.sentiment} / ${qVibe.urgencyLabel}`),
        );
      }
      statusEl.className = "status-line ready";
      statusEl.textContent = `2-Stage Neural RAG completed locally in ${Math.round(performance.now() - t0)} ms (${rows.length} docs reranked).`;
    });
  });
}
