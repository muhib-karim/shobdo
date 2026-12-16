/**
 * Shobdo Docs Portal v2.0 controller: copy-to-clipboard buttons + offline 12-modality client-side search.
 * License: Apache-2.0
 */
import { copyText, flashText, reportDiagnostic } from "./shared.js";

const GH_DOCS_BLOB = "https://github.com/muhib-karim/shobdo/blob/main";
export const V2_DOCS_ENTRIES = [
  { kind: "cli", title: "shobdo omni (12-Modality Engine Inspector & Verifier)", path: "shobdo/cli.py", url: "./docs.html#python-sdk", snippet: "shobdo omni --models-dir web/models --verify --json inspects Voice Sense Ear Read Pulse Embed Guard Clear Echo Bridge Vibe Rank ShobdoOmni" },
  { kind: "cli", title: "4 Compound Super-Pipelines CLI & SDK (call-center, neural-rag, duplex, doc-intel)", path: "shobdo/pipeline.py", url: "./docs.html#super-pipelines", snippet: "shobdo pipeline call-center neural-rag duplex doc-intel Clear Echo Ear Vibe Guard Embed Rank Pulse Sense Voice Read" },
  { kind: "app", title: "Offline Bangla Call-Center Audit Studio", path: "web/apps/call-center-studio.html", url: "./apps/call-center-studio.html", snippet: "ClearONNXEngine EchoONNXEngine EarONNXEngine VibeONNXEngine GuardONNXEngine 5-model call-center audit diarization ASR sentiment emotion register urgency PII redaction" },
  { kind: "app", title: "Offline Bangla Two-Stage Neural RAG Studio", path: "web/apps/neural-rag-studio.html", url: "./apps/neural-rag-studio.html", snippet: "GuardONNXEngine VibeONNXEngine EmbedONNXEngine RankONNXEngine 2-stage Matryoshka RAG Cross-Encoder reranking rank deltas" },
  { kind: "app", title: "Offline Speech Cleaner, VAD & Speaker Diarizer", path: "web/apps/speech-cleaner.html", url: "./apps/speech-cleaner.html", snippet: "ClearONNXEngine PulseONNXEngine EchoONNXEngine speech denoising VAD SNR accent speaker verification diarization" },
  { kind: "app", title: "Offline Private Bangla RAG & PII Safety Firewall", path: "web/apps/bangla-rag-guard.html", url: "./apps/bangla-rag-guard.html", snippet: "EmbedONNXEngine GuardONNXEngine Matryoshka 384-d 64-d 1-bit binary Bangla Banglish RAG PII redaction prompt injection" },
  { kind: "notebook", title: "Notebook 08: Shobdo v2.0 10-Modality Frontier & Platonic Alignment", path: "notebooks/08_shobdo_v2_ten_modality_frontier.ipynb", url: `${GH_DOCS_BLOB}/notebooks/08_shobdo_v2_ten_modality_frontier.ipynb`, snippet: "Pulse Embed Guard Clear Echo Bridge Platonic CKA Procrustes R2 10-modality" },
  { kind: "notebook", title: "Notebook 09: Shobdo v2.0 12-Modality Vibe, Rank & 4 Compound Super-Pipelines", path: "notebooks/09_shobdo_v2_twelve_modality_super_pipelines.ipynb", url: `${GH_DOCS_BLOB}/notebooks/09_shobdo_v2_twelve_modality_super_pipelines.ipynb`, snippet: "Vibe Rank 12-modality call-center neural-rag duplex doc-intel compound super-pipelines" },
  { kind: "card", title: "Model Card: Shobdo Pulse v1.0 (VAD, Endpointer, SNR & Accent)", path: "docs/MODEL_CARD_PULSE.md", url: `${GH_DOCS_BLOB}/docs/MODEL_CARD_PULSE.md`, snippet: "shobdo-pulse-v1-int8.onnx 256.59 KB 0.9542 AUROC 1.66 dB SNR MAE 37.8x RT" },
  { kind: "card", title: "Model Card: Shobdo Embed v1.0 (MRL 64/128/256/384-d + 1-Bit RAG)", path: "docs/MODEL_CARD_EMBED.md", url: `${GH_DOCS_BLOB}/docs/MODEL_CARD_EMBED.md`, snippet: "shobdo-embed-v1-int8.onnx 10.81 MB 0.7971 MRR@10 0.9615 Banglish 64-d binary" },
  { kind: "card", title: "Model Card: Shobdo Guard v2.0 (Safety, Injection, PII & Intent)", path: "docs/MODEL_CARD_GUARD.md", url: `${GH_DOCS_BLOB}/docs/MODEL_CARD_GUARD.md`, snippet: "shobdo-guard-v1-int8.onnx 6.21 MB 1.0000 Safety PII F1 85.33% intent 0% FPR" },
  { kind: "card", title: "Model Card: Shobdo Clear v2.0 (Causal CRM+ERB Speech Enhancer)", path: "docs/MODEL_CARD_CLEAR.md", url: `${GH_DOCS_BLOB}/docs/MODEL_CARD_CLEAR.md`, snippet: "shobdo-clear-v1-int8.onnx 1.39 MB +7.89 dB SI-SDR -16.86 pp Ear CER 13.3x RT" },
  { kind: "card", title: "Model Card: Shobdo Echo v1.0 (Speaker Verification & Diarization)", path: "docs/MODEL_CARD_ECHO.md", url: `${GH_DOCS_BLOB}/docs/MODEL_CARD_ECHO.md`, snippet: "shobdo-echo-v1-int8.onnx 2.70 MB 1.04% 192d 0.78% 64d EER 0.9991 AUROC 14.09% DER" },
  { kind: "card", title: "Model Card: Shobdo Bridge v1.0 (Tri-Modal Audio+Vision+Text)", path: "docs/MODEL_CARD_BRIDGE.md", url: `${GH_DOCS_BLOB}/docs/MODEL_CARD_BRIDGE.md`, snippet: "shobdo-bridge audio vision text int8 onnx 6.28 MB 0.9059 T2I 0.6221 A2T MRR@10" },
  { kind: "card", title: "Model Card: Shobdo Vibe v1.0 (Sentiment, 7-Emotion, 4-Register & Urgency)", path: "docs/MODEL_CARD_VIBE.md", url: `${GH_DOCS_BLOB}/docs/MODEL_CARD_VIBE.md`, snippet: "shobdo-vibe int8 onnx 2.96 MB sentiment emotion register cholit sadhu banglish dialect urgency" },
  { kind: "card", title: "Model Card: Shobdo Rank v1.0 (Two-Stage Cross-Encoder RAG Reranker)", path: "docs/MODEL_CARD_RANK.md", url: `${GH_DOCS_BLOB}/docs/MODEL_CARD_RANK.md`, snippet: "shobdo-rank int8 onnx 5.12 MB two-stage cross-encoder reranker Embed Rank RAG" },
];

export function mergeDocsEntries(remoteEntries) {
  const seen = new Set();
  const merged = [];
  for (const e of [...V2_DOCS_ENTRIES, ...(Array.isArray(remoteEntries) ? remoteEntries : [])]) {
    const key = String(e?.path || e?.url || e?.title || "");
    if (!key || seen.has(key)) continue;
    seen.add(key);
    merged.push(e);
  }
  return merged;
}

if (typeof document !== "undefined") {
  for (const btn of document.querySelectorAll("[data-copy]")) {
    btn.addEventListener("click", async () => { const pre = btn.closest(".code-block-wrap")?.querySelector("pre"); if (pre) flashText(btn, (await copyText(pre.textContent || "")) ? "Copied" : "Select text", 1400); });
  }
  const searchIn = document.getElementById("docs-search"), resultsList = document.getElementById("docs-search-results");
  if (searchIn && resultsList) {
    let entries = mergeDocsEntries([]);
    fetch("./assets/docs_index.json").then((r) => (r.ok ? r.json() : { entries: [] })).then((d) => { entries = mergeDocsEntries(d.entries); }).catch((e) => { reportDiagnostic("docs-index-fetch", e); entries = mergeDocsEntries([]); });
    searchIn.addEventListener("input", () => {
      const q = searchIn.value.trim().toLowerCase(); resultsList.textContent = ""; if (!q) return;
      for (const hit of entries.filter((e) => `${e.title} ${e.snippet} ${e.path}`.toLowerCase().includes(q)).slice(0, 8)) {
        const li = document.createElement("li"), a = document.createElement("a"); li.style.margin = "0.25rem 0"; a.href = hit.url; a.textContent = `[${hit.kind}] ${hit.title}`;
        if (/^https?:\/\//.test(hit.url)) { a.target = "_blank"; a.rel = "noopener"; }
        li.appendChild(a); resultsList.appendChild(li);
      }
    });
  }
}
