/**
 * Offline Private Bangla RAG & PII Safety Firewall controller:
 * EmbedONNXEngine (384/256/128/64-d + 1-bit binary) + GuardONNXEngine (Safety, Injection, PII, Intent).
 * License: Apache-2.0
 */
import { EmbedONNXEngine, cosineSimilarity, hammingSimilarity } from "../onnx_embed.js";
import { GuardONNXEngine, redactPiiSpans } from "../onnx_guard.js";
import { domTable as makeDomTable, el as makeEl, reportDiagnostic, withProgress } from "../shared.js";

export const DEFAULT_RAG_CORPUS = [
  "বিকাশ (bKash) অ্যাপ থেকে এজেন্ট ক্যাশআউট চার্জ প্রতি হাজারে ১৪.৯০ টাকা এবং দৈনিক লেনদেন সীমা ২৫,০০০ টাকা। হেল্পলাইন +8801711001122।",
  "বোরো ধানের জমিতে চারার ৩০ থেকে ৩৫ দিন পর প্রথম কিস্তি ইউরিয়া সার ও নিয়মিত সেচ দিলে ফলন সর্বাধিক হয়।",
  "জাতীয় পরিচয়পত্র (NID) যাচাইয়ের জন্য ১০ বা ১৭ সংখ্যার নম্বর (যেমন 19952691234567890) ও জন্মতারিখ প্রয়োজন হয়।",
  "ঢাকা কমলাপুর স্টেশন থেকে চট্টগ্রামগামী সুবর্ণ এক্সপ্রেস সকাল ৭:০০ টায় ছেড়ে দুপুর ১২:২০ টায় পৌঁছায়।",
  "eSIM ও বায়োমেট্রিক সিম নিবন্ধনের মাধ্যমে একজন গ্রাহক সর্বোচ্চ ১৫টি সিম কার্ড রাখতে পারেন।",
  "টেলিমেডিসিন সহায়তায় জরুরি জ্বর বা শ্বাসকষ্টের রোগীকে নিকটস্থ উপজেলা স্বাস্থ্য কমপ্লেক্সে রেফার করা হয়, যোগাযোগ dev@clinic.example.com।",
  "Shobdo v2.0 runs 10 compact Apache-2.0 Bangla neural modalities locally on CPU/WebAssembly under 30 MB per shard.",
  "ajke sylhet ar chattogram e onk brishti hocche, tai train delay hote pare.",
];

export function computeLexicalOverlap(query, doc) {
  const tok = (s) => new Set(String(s || "").toLowerCase().normalize("NFKC").split(/[^a-z0-9\u0980-\u09ff]+/).filter((w) => w.length >= 2));
  const qSet = tok(query), dSet = tok(doc);
  if (!qSet.size || !dSet.size) return 0.0;
  let hits = 0;
  for (const w of qSet) if (dSet.has(w)) hits += 1;
  return hits / Math.max(qSet.size, 1);
}

export function fuseHybridScore(semanticScore, lexicalScore, hybrid = true) {
  const s = Number.isFinite(Number(semanticScore)) ? Number(semanticScore) : 0.0;
  const l = Number.isFinite(Number(lexicalScore)) ? Number(lexicalScore) : 0.0;
  return hybrid ? 0.82 * s + 0.18 * l : s;
}

export function computeIndexMemoryBytes(docCount, dim = 384, binary = false) {
  const d = Math.max(1, Math.trunc(dim)), n = Math.max(0, Math.trunc(docCount));
  const bytesPerVec = binary ? Math.ceil(d / 8) : d * 4;
  return { bytesPerVec, totalBytes: bytesPerVec * n, reductionVsFp32_384x: Number(((384 * 4) / bytesPerVec).toFixed(1)) };
}

export function renderFirewallPanel(mountEl, scanRes, { blocked = false } = {}) {
  if (!mountEl || !scanRes) return;
  const frag = document.createDocumentFragment();
  const row = makeEl("div", "control-group"); row.style.marginBottom = "0.55rem";
  row.append(
    makeEl("span", scanRes.safe && !blocked ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard", blocked ? `BLOCKED (${scanRes.safetyLabel})` : scanRes.safe ? `SAFE (${Number(scanRes.safetyConfidence || 0).toFixed(3)})` : `FLAGGED (${scanRes.safetyLabel})`),
    makeEl("span", scanRes.isPromptInjection ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-baseline", `Injection ${Number(scanRes.injectionScore || 0).toFixed(3)}`),
    makeEl("span", "ar-track-tag", `Intent: ${scanRes.intent || "general_qa"}`),
    makeEl("span", scanRes.piiCount ? "ar-badge ar-badge-discard" : "ar-badge ar-badge-keep", `PII spans: ${scanRes.piiCount || 0}`),
  );
  frag.appendChild(row);
  if (Array.isArray(scanRes.piiSpans) && scanRes.piiSpans.length) {
    const chips = makeEl("div", "pii-chip-row");
    for (const sp of scanRes.piiSpans) chips.appendChild(makeEl("span", "pii-chip", `${sp.type}: ${sp.text}`));
    frag.appendChild(chips);
  }
  const box = makeEl("div", "sense-output-area"); box.style.marginTop = "0.45rem";
  box.append(makeEl("div", "field-label", "PII-Redacted Query Forwarded to Retriever"), makeEl("div", "bn", String(scanRes.redactedText || "")));
  frag.appendChild(box);
  mountEl.replaceChildren(frag);
}

export function renderRagHits(mountEl, hits, { dim = 384, binary = false, blocked = false } = {}) {
  if (!mountEl) return;
  if (blocked) {
    mountEl.replaceChildren(makeEl("p", "status-line error", "Retrieval blocked by Guard v2.0 prompt-injection policy. Disable 'Block Injections' to inspect semantic matches."));
    return;
  }
  const scoreLbl = binary ? "Hybrid / Hamming" : "Hybrid / Cosine";
  mountEl.replaceChildren(makeEl("h3", "sub-heading", `Top Private Matches (${dim}-d ${binary ? "1-bit binary" : "FP32"})`), makeDomTable([["Rank", "num"], [scoreLbl, "num"], ["Sem", "num"], ["Lex", "num"], "Redacted Local Document"], (hits || []).map((h, idx) => {
    const tr = document.createElement("tr"); if (idx === 0) tr.className = "highlight-row";
    tr.append(makeEl("td", "num tabular", `#${idx + 1}`), makeEl("td", "num mono-seq", Number(h.fusedScore).toFixed(4)), makeEl("td", "num mono-seq", Number(h.semScore).toFixed(4)), makeEl("td", "num mono-seq", Number(h.lexScore).toFixed(2)), makeEl("td", "bn", String(h.displayText || h.text || "")));
    return tr;
  })));
}

if (typeof document !== "undefined") {
  const $id = (id) => document.getElementById(id);
  const [dimSel, quantSel, hybChk, redChk, fileIn, idxBtn, corpusIn, queryIn, runBtn, blkChk, statusEl, progW, progF, memBadge, guardMount, resMount] = [
    "rg-dim-select", "rg-quant-select", "rg-hybrid-toggle", "rg-redact-corpus-toggle", "rg-file-input", "rg-index-btn", "rg-corpus-input", "rg-query-input", "rg-run-btn", "rg-block-inj-toggle", "rg-status", "rg-progress-wrap", "rg-progress-fill", "rg-mem-badge", "rg-guard-mount", "rg-results-mount",
  ].map($id);

  if (corpusIn && !corpusIn.value.trim()) corpusIn.value = DEFAULT_RAG_CORPUS.join("\n");
  const embedEng = new EmbedONNXEngine("../models"), guardEng = new GuardONNXEngine("../models");
  let cachedIndex = { key: "", docs: [], vecs: [] };

  const syncMemBadge = () => {
    const docs = (corpusIn?.value || "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    const dim = Number(dimSel?.value || 384), binary = quantSel?.value === "binary";
    const mem = computeIndexMemoryBytes(docs.length, dim, binary);
    if (memBadge) memBadge.textContent = `${dim}-d ${binary ? "1-bit" : "FP32"} · ${mem.totalBytes} B (${mem.reductionVsFp32_384x}x compact)`;
    return { docs, dim, binary };
  };
  const invalidateIndex = () => { cachedIndex = { key: "", docs: [], vecs: [] }; syncMemBadge(); };
  dimSel?.addEventListener("change", invalidateIndex);
  quantSel?.addEventListener("change", invalidateIndex);
  corpusIn?.addEventListener("input", invalidateIndex);
  redChk?.addEventListener("change", invalidateIndex);
  syncMemBadge();

  document.querySelectorAll("[data-rg-preset]").forEach((btn) => btn.addEventListener("click", () => {
    document.querySelectorAll("[data-rg-preset]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
    if (queryIn) queryIn.value = btn.dataset.rgPreset || "";
  }));

  fileIn?.addEventListener("change", async () => {
    const f = fileIn.files?.[0]; if (!f || !corpusIn) return;
    try {
      const lines = (await f.text()).split(/\r?\n/).map((s) => s.trim()).filter((s) => s.length >= 6);
      if (lines.length) { corpusIn.value = `${corpusIn.value.trim()}\n${lines.slice(0, 60).join("\n")}`.trim(); invalidateIndex(); }
      statusEl.textContent = `Appended ${Math.min(lines.length, 60)} line(s) from ${f.name}.`;
    } catch (err) { reportDiagnostic("rg-file", err); statusEl.className = "status-line error"; statusEl.textContent = err.message || String(err); }
  });

  async function ensureIndex(onP) {
    const { docs, dim, binary } = syncMemBadge(), redactDocs = Boolean(redChk?.checked);
    const key = `${dim}:${binary}:${redactDocs}:${docs.join("\n")}`;
    if (cachedIndex.key === key && cachedIndex.vecs.length === docs.length) return cachedIndex;
    await embedEng.ensureLoaded((p, m) => onP?.(Math.round(p * 0.5), m));
    const prepared = docs.map((d) => (redactDocs ? redactPiiSpans(d).redactedText : d));
    const vecs = await embedEng.encodeBatch(prepared, { dim, binary, batchSize: 16 });
    cachedIndex = { key, docs: prepared, rawDocs: docs, vecs };
    return cachedIndex;
  }

  idxBtn?.addEventListener("click", () => {
    withProgress(idxBtn, statusEl, progW, progF, 8, 8, async (onP) => {
      const t0 = performance.now();
      cachedIndex = { key: "", docs: [], vecs: [] };
      const idx = await ensureIndex(onP);
      statusEl.className = "status-line ready";
      statusEl.textContent = `Indexed ${idx.docs.length} local documents in ${Math.round(performance.now() - t0)} ms.`;
    });
  });

  runBtn?.addEventListener("click", () => {
    const rawQuery = (queryIn?.value || "").trim();
    if (!rawQuery) return;
    withProgress(runBtn, statusEl, progW, progF, 6, 6, async (onP) => {
      const t0 = performance.now(), { dim, binary } = syncMemBadge(), hybrid = Boolean(hybChk?.checked), blockInj = Boolean(blkChk?.checked);
      await guardEng.ensureLoaded((p, m) => onP(Math.round(p * 0.35), m));
      onP(40, "Scanning query with Guard v2.0...");
      const scanRes = await guardEng.scan(rawQuery);
      const blocked = blockInj && (scanRes.isPromptInjection || (!scanRes.safe && scanRes.safetyLabel !== "pii_leak"));
      renderFirewallPanel(guardMount, scanRes, { blocked });
      if (blocked) {
        renderRagHits(resMount, [], { dim, binary, blocked: true });
        statusEl.className = "status-line error";
        statusEl.textContent = `Blocked by Guard v2.0 (${scanRes.safetyLabel}) in ${Math.round(performance.now() - t0)} ms.`;
        return;
      }
      onP(55, "Embedding query & searching local index...");
      const idx = await ensureIndex((p, m) => onP(55 + Math.round(p * 0.35), m));
      const safeQ = scanRes.redactedText || rawQuery;
      const qVec = await embedEng.encode(safeQ, { dim, binary });
      const hits = idx.docs.map((doc, i) => {
        const semScore = binary ? hammingSimilarity(qVec, idx.vecs[i], dim) : cosineSimilarity(qVec, idx.vecs[i]);
        const lexScore = computeLexicalOverlap(safeQ, doc);
        return { index: i, text: doc, displayText: doc, semScore, lexScore, fusedScore: fuseHybridScore(semScore, lexScore, hybrid) };
      }).sort((a, b) => b.fusedScore - a.fusedScore).slice(0, 5);
      renderRagHits(resMount, hits, { dim, binary, blocked: false });
      statusEl.className = "status-line ready";
      statusEl.textContent = `Guard + Embed (${dim}-d ${binary ? "1-bit" : "FP32"}) completed locally in ${Math.round(performance.now() - t0)} ms.`;
    });
  });
}
