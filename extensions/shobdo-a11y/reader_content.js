/**
 * Shobdo Accessibility Reader content script: extracts visible Bangla paragraphs & active selection locally.
 * License: Apache-2.0
 */
export function extractBanglaParagraphs(doc) {
  if (!doc || !doc.querySelectorAll) return [];
  const out = [];
  for (const node of doc.querySelectorAll("p, h1, h2, h3, li, blockquote")) {
    const txt = String(node.textContent || "").trim();
    if (/[\u0980-\u09FF]/.test(txt)) out.push(txt);
  }
  return out;
}

if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.onMessage) {
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg && msg.type === "SHOBDO_A11Y_EXTRACT") {
      const sel = typeof window !== "undefined" ? String(window.getSelection?.() || "").trim() : "";
      sendResponse({ ok: true, selection: sel, paragraphs: extractBanglaParagraphs(document) });
      return true;
    }
    return false;
  });
}
