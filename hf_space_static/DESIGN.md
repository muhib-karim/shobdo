---
version: alpha
name: Shantiniketan Archival Paper & Alpona Ink
description: Editorial Bangla speech, prescription, and land-record research studio on warm Shantiniketan cotton paper, grounded in Bengal Alta Vermilion, Padma Emerald, and matte Alpona ink.
colors:
  canvas: "#FAF7F0"
  surface: "#FFFFFF"
  surface-subtle: "#F3EDE2"
  hairline: "#DDD4C5"
  hairline-strong: "#C5B9A5"
  ink: "#151B18"
  ink-muted: "#4C5751"
  accent: "#B8292F"
  accent-hover: "#961F24"
  emerald: "#0D664E"
  jute: "#9A6012"
  dark-stage: "#10171D"
typography:
  display-bn:
    fontFamily: "\"Noto Serif Bengali\", \"Hind Siliguri\", \"Noto Sans Bengali\", Georgia, serif"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 1.15
  hero-title:
    fontFamily: "\"Plus Jakarta Sans\", -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 38px
    fontWeight: 800
    lineHeight: 1.14
    letterSpacing: -0.025em
  section-title:
    fontFamily: "\"Plus Jakarta Sans\", -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 24px
    fontWeight: 800
    lineHeight: 1.22
    letterSpacing: -0.02em
  body:
    fontFamily: "\"Plus Jakarta Sans\", -apple-system, BlinkMacSystemFont, sans-serif"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 1.6
  body-bn:
    fontFamily: "\"Noto Serif Bengali\", \"Hind Siliguri\", \"Noto Sans Bengali\", Georgia, serif"
    fontSize: 18px
    fontWeight: 500
    lineHeight: 1.7
  mono-metric:
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 1.5
    fontFeature: "\"tnum\" 1"
rounded:
  sm: 7px
  md: 10px
  full: 9999px
spacing:
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 32px
  max-width: 1160px
motion:
  state-change:
    duration: 160ms
    delay: 0ms
    timingFunction: "cubic-bezier(0.22, 1, 0.36, 1)"
  popover-entry:
    duration: 180ms
    delay: 0ms
    timingFunction: "cubic-bezier(0.22, 1, 0.36, 1)"
---

# DESIGN.md: Shantiniketan Archival Paper & Alpona Ink

## Overview

**Shobdo v3 Bangla Studio** is an offline-first Bangla dictation, live benchmark telemetry, DGDA prescription voice explainer, and Porcha land-table research studio. The interface adopts **Shantiniketan Archival Paper & Alpona Ink**: every screen rests on warm archival cotton paper (`#FAF7F0`), structured with `1px` oat hairlines (`#DDD4C5`), deep charcoal ink (`#151B18`), crisp Bengali serif calligraphy (`শব্দ`), and an inline Alpona lotus-diamond frieze above a calm Padma river wave hairline.

Visual Restraint & Anti-Slop Mandate:
- One physical material across the entire studio: matte archival cotton paper paired with crisp print ink and a single dark terminal stage (`#10171D`) for copyable CLI/HTTP commands.
- Zero purple, indigo, or neon gradients. Zero multi-stop decorative mesh blobs. Zero glossy glass cards.
- Bengal Alta Vermilion (`#B8292F`) is strictly rationed (`<= 10%` of viewport area) for primary interactive actions and focal indicators.
- Asymmetric editorial rhythm: left-aligned research narrative with comfortable reading measure (`72ch`) paired with live tabular benchmark grids.

## Colors

| Role | Hex / Token | Usage & Contrast Mandate |
| --- | --- | --- |
| Archival Canvas | `#FAF7F0` (`--bg`) | Page backdrop, sticky masthead glaze, mobile card tray. |
| Surface | `#FFFFFF` (`--surface`) | Elevated workbenches, table rows, native navigation popover, form inputs. |
| Subtle Oat | `#F3EDE2` (`--surface-subtle`) | Table headers, baseline chips, segmented control tracks, neutral badges. |
| Hairline | `#DDD4C5` (`--border`) | `1px` card borders, section dividers, table cell rules. |
| Strong Hairline | `#C5B9A5` (`--border-strong`) | Secondary button borders, sticky `thead` bottom rule, Padma wave stroke. |
| Deep Charcoal Ink | `#151B18` (`--ink`) | Primary prose, headings, focus rings (`2px solid`), wordmark English title. |
| Muted Slate | `#4C5751` (`--muted`) | Descriptions, metadata, table mobile `data-label` prefixes (>= 6.3:1 on paper/oat). |
| Bengal Alta Vermilion | `#B8292F` (`--accent`) | Primary CTAs, `শব্দ` wordmark, Alpona dot accents, external link ink (`<= 10%`). |
| Padma Emerald | `#0D664E` (`--emerald`) | Live HF checkpoint badges, card top accent rules, positive delta values. |
| Jute Gold | `#9A6012` (`--amber`) | Pending Colab export notices, awaiting checkpoint indicators. |
| Dark Code Stage | `#10171D` (`--dark-stage`) | CLI quickstart, extracted Porcha CSV, and DGDA JSON `<pre>` blocks. |

## Typography

- **Bengali Display & Spoken Readouts:** `"Noto Serif Bengali", "Hind Siliguri", "Noto Sans Bengali", Georgia, serif` renders the calligraphic `শব্দ` brand mark, Rx plain-Bangla voice preview, dictation playground, and Porcha Khatian values.
- **UI & Research Sans:** `"Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif` drives headings, navigation, form controls, and documentation.
- **Tabular Monospace:** `ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace` with `font-variant-numeric: tabular-nums` aligns WER/CER metrics, SHA-256 prefixes, and model identifiers.
- **Wrapping & Fluidity:** Headings use `text-wrap: balance`; paragraphs and list items use `text-wrap: pretty`. Fluid `clamp()` headings keep `max <= 2.5 * min` so 200% browser zoom remains unobstructed.

## Cultural Craft

- **Inline CSP-Safe Alpona Ribbon:** Placed inside `<main id="top">` above `.workspace-head`, `<svg class="alpona-frieze" viewBox="0 0 1200 28" aria-hidden="true">` draws stylized Bengali lotus medallions, Alpona diamond lattice motifs, and a continuous Padma river wave hairline (`#C5B9A5` / `#B8292F` / `#0D664E`). All styling lives in `style.css` (zero inline `style=` attributes).
- **Wordmark Emblem:** An inline Alpona lotus-seal `<svg class="brand-mark" aria-hidden="true">` pairs with `<span class="brand-bn" lang="bn">শব্দ</span>` in Bengali display serif.

## Layout & Mobile Responsiveness Contract (`320px-390px` Zero Overflow)

1. **Viewport & Safe Areas:**
   - `<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />`.
   - `html { scroll-padding-top: calc(4.75rem + env(safe-area-inset-top, 0px)); }` keeps anchor targets clear of the sticky header.
   - Safe-area horizontal insets (`max(1rem, env(safe-area-inset-left, 0px))` / `safe-area-inset-right`) protect notched mobile viewports.
2. **Overflow Prevention Without Clipping:**
   - Never apply `overflow-x: hidden` or `overflow-x: clip` to `html` or `body`.
   - `body { overflow-wrap: break-word; }` and `:where(a, code) { overflow-wrap: anywhere; }`.
   - All CSS grid/flex children (`.frontier-split > *`, `.ar-summary-grid > *`, `.guide-steps-grid > *`, `.frontier-milestones-grid > *`, `.export-row > *`) enforce `min-inline-size: 0`.
   - `.sample-badge` allows clean wrapping (`white-space: normal; overflow-wrap: anywhere; max-inline-size: 100%;`) so wide repo badges (`muhib-karim/shobdo-v3-{asr,asr-mobile,doc,tts}`) never widen `320px` viewports.
   - `<pre>` blocks stay constrained (`max-inline-size: 100%; overflow-x: auto;`).
   - `.export-row` stacks vertically below `520px`.
3. **Content-Driven Native Popover Navbar:**
   - Single semantic `<nav class="site-nav">` at every viewport width.
   - Collapsed mobile state is the default: `<button id="v3-menu-btn" popovertarget="v3-site-menu" popovertargetaction="toggle" aria-controls="v3-site-menu" aria-expanded="false">` opens `<ul id="v3-site-menu" class="site-menu" popover="auto">`.
   - Positioned via CSS Anchor Positioning (`anchor-name: --menu-button`, `inset-block-start: anchor(--menu-button bottom)`) with `inset-block-start: 4.5rem` fallback, `inline-size: min(86dvw, 20rem)`, `max-block-size: calc(100dvh - 5.5rem)`, `@supports not selector(:popover-open)` guard, and `.is-open` JS fallback when `HTMLElement.prototype` lacks `popover`.
   - `initResponsiveNav()` toggles `.is-wide` via `ResizeObserver` by measuring `inner.scrollWidth <= inner.clientWidth` with `.is-measuring`.
4. **Container-Query Responsive Card Tables:**
   - Every data table lives inside `.table-wrap` (`tabindex="0"`, `role="region"`, `aria-label`, `container: tablewrap / inline-size; max-inline-size: 100%; overflow: auto;`).
   - `makeDomTable` injects `data-label="<Header>"` onto every `<td>`.
   - Desktop uses sticky `thead th`.
   - Under `@container tablewrap (inline-size < 600px)`, `thead` hides (`display: none`), `tr` renders as a bordered archival card, and `td` renders as a label-value row via `td::before { content: attr(data-label); flex: 0 0 42%; }`, stacking full-width for multi-line Bangla values and multi-line download cells.
5. **Touch & Accessibility Targets:**
   - `:root { --target-size: 24px; }` upgrades to `:root { --target-size: 44px; }` under `@media (pointer: coarse)`, applied via `min-block-size: var(--target-size); min-inline-size: var(--target-size);`.
   - Current section link sets `aria-current="page"` with a non-color-only visual indicator (`3:1+` contrast) and `forced-colors: active` adaptation.

## Elevation & Depth

- Flat tonal layering: `#FAF7F0` canvas, `#FFFFFF` bordered cards (`1px solid #DDD4C5`, `3px` emerald or alta top accent stripe), `#F3EDE2` recessed tracks.
- Drop shadows appear only on top-layer floating popovers (`#v3-site-menu`).

## Shapes

- `--radius`: `10px` on cards and popover panels.
- `--radius-sm`: `7px` on buttons, inputs, code blocks, table wraps, and mobile table cards.
- `--radius-full`: `9999px` on status pills and step chips.

## Motion & Micro-interaction

- Fast, decelerated state transitions (`160ms cubic-bezier(0.22, 1, 0.36, 1)`) strictly on discrete visual properties (`color`, `background-color`, `border-color`, `opacity`, `translate`, `transform`). Zero `transition: all`.
- Native popover entry/exit uses `@starting-style`, `display`, `overlay`, and standalone `transition-behavior: allow-discrete`.
- `@media (prefers-reduced-motion: reduce)` disables smooth scroll and collapses animations/transitions.

## Components & CSP Contract

- Strict CSP: zero inline `style="..."`, zero inline `<script>`, zero `on*=` attributes, zero `innerHTML`/`outerHTML`/`insertAdjacentHTML`/`document.write`/`eval`/`new Function`.
- Zero Unicode em-dashes (`U+2014`) across HTML, CSS, JS, Markdown, and tests.
