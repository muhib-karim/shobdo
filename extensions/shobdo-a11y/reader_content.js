/**
 * Shobdo Accessibility Reader content script: extracts visible Bangla paragraphs & active selection locally
 * with Stage-1 Unicode sanitization (bidi/ZWSP/BOM stripping + Bengali nukta recomposition).
 * Classic MV3 content script (no top-level ESM export, zero innerHTML/eval).
 * License: Apache-2.0
 */
const A11Y_INVISIBLE_RE = /[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]/g;
const A11Y_ZWJ = "\u200d";
const A11Y_ZWNJ = "\u200c";
const A11Y_RY_SEQ = "র\u200d\u09cdয";

function sanitizeBanglaText(text) {
  let s = String(text || "").replace(A11Y_INVISIBLE_RE, "").normalize("NFC");
  if (s.includes("\u09bc")) {
    s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  }
  if (s.includes(A11Y_ZWJ) || s.includes(A11Y_ZWNJ)) {
    s = s.replaceAll(A11Y_RY_SEQ, "\uE000").replaceAll(A11Y_ZWJ, "").replaceAll(A11Y_ZWNJ, "").replaceAll("\uE000", A11Y_RY_SEQ);
  }
  return s.replace(/[\s\u00a0]+/g, " ").trim();
}

function extractBanglaParagraphs(doc) {
  if (!doc || !doc.querySelectorAll) return [];
  const out = [];
  for (const node of doc.querySelectorAll("p, h1, h2, h3, li, blockquote")) {
    const txt = sanitizeBanglaText(node.textContent || "");
    if (/[\u0980-\u09FF]/.test(txt)) out.push(txt);
  }
  return out;
}

if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.onMessage) {
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg && msg.type === "SHOBDO_A11Y_EXTRACT") {
      const rawSel = typeof window !== "undefined" ? String(window.getSelection?.() || "") : "";
      sendResponse({
        ok: true,
        selection: sanitizeBanglaText(rawSel),
        paragraphs: extractBanglaParagraphs(document),
      });
      return true;
    }
    return false;
  });
}
