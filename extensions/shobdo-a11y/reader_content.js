/**
 * Shobdo Accessibility Reader content script: extracts visible Bangla paragraphs locally.
 * License: Apache-2.0
 */
export function extractBanglaParagraphs(doc) {
  if (!doc || !doc.querySelectorAll) return [];
  const out = [];
  for (const node of doc.querySelectorAll("p, h1, h2, h3, li")) {
    const txt = String(node.textContent || "").trim();
    if (/[\u0980-\u09FF]/.test(txt)) out.push(txt);
  }
  return out;
}
