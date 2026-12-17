/**
 * Shobdo Airplane-Mode Offline Service Worker (shobdo-shell-v2-2.0.0-12m).
 * Precaches shell HTML/CSS/ESM/assets, all 12-modality ONNX ESM modules, 9 offline apps, AutoResearch ledger & manifest.v2.json.
 * License: Apache-2.0
 */

const SHELL_CACHE = "shobdo-shell-v2-2.0.0-12m";
const PRECACHE_URLS = [
  "./",
  "./index.html",
  "./inside.html",
  "./benchmarks.html",
  "./docs.html",
  "./pricing.html",
  "./apps/a11y-reader.html",
  "./apps/dialect-translator.html",
  "./apps/ime-sandbox.html",
  "./apps/narrator.html",
  "./apps/voice-typing.html",
  "./apps/speech-cleaner.html",
  "./apps/bangla-rag-guard.html",
  "./apps/call-center-studio.html",
  "./apps/neural-rag-studio.html",
  "./apps/v3-bangla-studio.html",
  "./styles.css",
  "./favicon.svg",
  "./manifest.webmanifest",
  "./models/manifest.v2.json",
  "./assets/metrics.json",
  "./assets/inside_data.json",
  "./assets/inside_data.v2.json",
  "./assets/bangla_error_anatomy_v1.json",
  "./assets/causal_interp_v2.json",
  "./assets/sota_baselines_v1.json",
  "./assets/docs_index.json",
  "./assets/autoresearch_ledger.json",
  "./assets/samples/voice_v2_in_female.wav",
  "./assets/samples/voice_v2_in_male.wav",
  "./assets/samples/voice_v2_bd_female.wav",
  "./assets/samples/voice_v2_bd_male.wav",
  "./src/shared.js",
  "./src/model_store.js",
  "./src/worker_pool.js",
  "./src/worker_inference.js",
  "./src/pipeline_studio.js",
  "./src/duplex_studio.js",
  "./src/repair_guard.js",
  "./src/inside_viz.js",
  "./src/phonology.js",
  "./src/phonology_v2_data.js",
  "./src/normalizer.js",
  "./src/en_bn_lexicon.js",
  "./src/ssml.js",
  "./src/onnx_voice.js",
  "./src/sense_frontend.js",
  "./src/onnx_sense.js",
  "./src/sense_act_runtime.js",
  "./src/ear_frontend.js",
  "./src/ear_lm.js",
  "./src/kn_lm.js",
  "./src/onnx_ear.js",
  "./src/read_canvas.js",
  "./src/read_postprocess.js",
  "./src/onnx_read.js",
  "./src/onnx_pulse.js",
  "./src/onnx_embed.js",
  "./src/onnx_guard.js",
  "./src/onnx_clear.js",
  "./src/onnx_echo.js",
  "./src/onnx_bridge.js",
  "./src/onnx_vibe.js",
  "./src/onnx_rank.js",
  "./src/worklets/tts_ring_processor.js",
  "./src/worklets/mic_vad_processor.js",
  "./src/apps/a11y_reader.js",
  "./src/apps/dialect_translator.js",
  "./src/apps/ime_sandbox.js",
  "./src/apps/narrator.js",
  "./src/apps/voice_typing.js",
  "./src/apps/speech_cleaner.js",
  "./src/apps/bangla_rag_guard.js",
  "./src/apps/call_center_studio.js",
  "./src/apps/neural_rag_studio.js",
  "./src/apps/v3_bangla_studio.js",
  "./src/app.js",
  "./src/inside.js",
  "./src/deepmind_panels.js",
  "./src/benchmarks.js",
  "./src/docs.js",
  "./src/pricing_roi.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE).then((cache) => cache.addAll(PRECACHE_URLS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k.startsWith("shobdo-shell-") && k !== SHELL_CACHE).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;
  event.respondWith(
    caches.match(event.request).then((hit) => {
      if (hit) return hit;
      return fetch(event.request).then((resp) => {
        if (resp && resp.ok && !url.pathname.endsWith(".onnx")) {
          const copy = resp.clone();
          caches.open(SHELL_CACHE).then((c) => c.put(event.request, copy)).catch((err) => console.warn("[sw:put]", err));
        }
        return resp;
      });
    })
  );
});
