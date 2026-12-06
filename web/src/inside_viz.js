/**
 * 4-Model Inside X-Ray Lab v2 renderers (Voice, Sense Loop-2 trajectory, Ear CTC spikes, Read OCR boxes).
 * Uses strict DOM textContent/SVG attribute escaping (zero raw innerHTML on dynamic text).
 * License: Apache-2.0
 */

import { esc } from "./shared.js";

export function renderSenseLoopTrajectorySvg(steps) {
  if (!steps || !steps.length) return "<p>No loop trajectory telemetry loaded.</p>";
  const w = 420, h = 140, pad = 28;
  const pts = steps.map((s, i) => {
    const x = pad + (i / Math.max(steps.length - 1, 1)) * (w - 2 * pad);
    const y = h - pad - Math.max(0, Math.min(1, Number(s.linear_cka || 0))) * (h - 2 * pad);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Sense encoder per-loop linear CKA trajectory">` +
    `<polyline fill="none" stroke="#10b981" stroke-width="2.5" points="${pts.join(" ")}" />` +
    steps.map((s, i) => {
      const [x, y] = pts[i].split(",");
      return `<circle cx="${x}" cy="${y}" r="4" fill="#0b132b" /><text x="${x}" y="${h - 8}" text-anchor="middle" font-size="10">L${esc(s.from_loop)}-${esc(s.to_loop)}</text>`;
    }).join("") +
    `</svg>`;
}

export function renderEarSpikeRibbonSvg(spikeSummary) {
  const frames = Math.max(1, Number(spikeSummary?.frames || 1));
  const spikes = spikeSummary?.spike_frames || [];
  const w = 460, h = 64;
  const bars = spikes.map((s) => {
    const x = ((Number(s.frame) / frames) * w).toFixed(1);
    return `<rect x="${x}" y="8" width="3" height="40" fill="#2563eb"><title>frame ${esc(s.frame)} tok ${esc(s.token_id)}</title></rect>`;
  }).join("");
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Shobdo Ear CTC posterior spike ribbon"><rect width="${w}" height="${h}" fill="#f8fafc" />${bars}</svg>`;
}

export function renderReadBoxesOverlay(containerEl, lines) {
  containerEl.textContent = "";
  const list = document.createElement("ol");
  list.className = "read-overlay-list";
  for (const ln of lines || []) {
    const li = document.createElement("li");
    const badge = document.createElement("span");
    badge.className = "conf-badge";
    badge.textContent = `${Math.round(Number(ln.conf || 0) * 100)}%`;
    const body = document.createElement("span");
    body.textContent = ` ${ln.text || ""}`; // Strictly textContent: XSS-proof on adversarial OCR text
    li.append(badge, body);
    list.append(li);
  }
  containerEl.append(list);
}
