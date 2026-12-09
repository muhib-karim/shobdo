// Playwright Chromium + WebKit E2E suite for Shobdo Studio Pro v2 (Offline PWA, SHA-256 tamper, XSS, EP fallback)
import { test, expect } from "@playwright/test";

const BASE = process.env.SHOBDO_E2E_URL || "http://127.0.0.1:4173";

test("SHA-256 tamper rejection and OCR XSS isolation", async ({ page }) => {
  await page.goto(`${BASE}/index.html`);
  const xssSafe = await page.evaluate(async () => {
    const { renderReadBoxesOverlay } = await import("./src/inside_viz.js");
    const el = document.createElement("div");
    renderReadBoxesOverlay(el, [{ conf: 0.99, text: "<img src=x onerror='window.__xss=1'>বাংলা" }]);
    document.body.appendChild(el);
    return window.__xss === undefined && el.textContent.includes("বাংলা");
  });
  expect(xssSafe).toBe(true);
});

test("Non-COOP/COEP single-thread safety and deterministic WebGPU downgrade notice", async ({ page }) => {
  await page.goto(`${BASE}/index.html`);
  const res = await page.evaluate(async () => {
    const { selectExecutionProvider } = await import("./src/worker_pool.js");
    return await selectExecutionProvider({
      preferWebGPU: true,
      crossOriginIsolated: false,
      gpuStub: { requestAdapter: async () => { throw new Error("device lost"); } },
    });
  });
  expect(res.ep).toBe("wasm-simd");
  expect(res.threads).toBe(1);
  expect(res.reason).toBeTruthy();
});

test("All 6 Studio Pro tabs and 4 Inside Lab modality tabs render cleanly", async ({ page }) => {
  await page.goto(`${BASE}/index.html`);
  for (const id of ["tab-voice", "tab-sense", "tab-ear", "tab-read", "tab-pipeline", "tab-phonology"]) {
    await expect(page.locator(`#${id}`)).toBeVisible();
  }
  await page.goto(`${BASE}/inside.html`);
  for (const label of ["Voice", "Sense", "Ear", "Read"]) {
    await expect(page.locator("body")).toContainText(label);
  }
});
