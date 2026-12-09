"""Pure-stdlib SVG drawing primitives for Shobdo v1.0 multi-modality charts."""

from __future__ import annotations

from html import escape
from pathlib import Path

PALETTE = {
    "bg": "#F8F9FA",
    "surface": "#FFFFFF",
    "border": "#DCE2EA",
    "grid": "#E2E8F0",
    "ink": "#0B132B",
    "muted": "#475569",
    "red": "#C81D25",
    "green": "#0E6B50",
    "ochre": "#9A5B13",
    "blue": "#1D4ED8",
}
FONT_SANS = "Plus Jakarta Sans, Inter, sans-serif"
FONT_MONO = "ui-monospace, Menlo, monospace"


def svg_open(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}">',
        f'  <rect width="{w}" height="{h}" rx="10" fill="{PALETTE["bg"]}" stroke="{PALETTE["border"]}" stroke-width="1.2"/>',
        f'  <text x="24" y="34" font-family="{FONT_SANS}" font-size="16" font-weight="800" fill="{PALETTE["ink"]}">{escape(title)}</text>',
        f'  <text x="24" y="54" font-family="{FONT_SANS}" font-size="12" fill="{PALETTE["muted"]}">{escape(subtitle)}</text>',
    ]


def svg_hbar(path: Path, title: str, subtitle: str, rows: list[tuple[str, float, str, str]], x_max: float) -> Path:
    max_lbl = max((len(r[0]) for r in rows), default=20)
    max_val = max((len(r[2]) for r in rows), default=12)
    left = max(210, min(300, max_lbl * 7 + 34))
    right = max(110, min(220, max_val * 7 + 28))
    w, top, rh = max(760, left + 430 + right), 82, 34
    h = top + max(len(rows), 1) * rh + 32
    cw = w - left - right
    lines = svg_open(w, h, title, subtitle)
    span = max(float(x_max), 1e-6)
    for i, (label, val, val_lbl, color) in enumerate(rows):
        y = top + i * rh
        bw = max(2.0, min(cw, (float(val) / span) * cw))
        lines.append(f'  <text x="{left - 12}" y="{y + 16}" text-anchor="end" font-family="{FONT_SANS}" font-size="12" fill="{PALETTE["ink"]}">{escape(label)}</text>')
        lines.append(f'  <rect x="{left}" y="{y + 4}" width="{bw:.1f}" height="18" rx="4" fill="{color}"/>')
        lines.append(f'  <text x="{left + bw + 8:.1f}" y="{y + 17}" font-family="{FONT_MONO}" font-size="11.5" fill="{PALETTE["muted"]}">{escape(val_lbl)}</text>')
    lines.append("</svg>\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
