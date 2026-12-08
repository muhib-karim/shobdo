/**
 * Shobdo Offline IME MV3 background service worker: mode persistence, Stage-1 Unicode
 * sanitization, local loopback server integration (/v1/health, /v1/models, /v1/sense),
 * and lightweight CalibratedRepairGuard safety checks for <fix> mode.
 * License: Apache-2.0
 */
const SERVER_ORIGIN = "http://127.0.0.1:8080";
const HEALTH_URL = `${SERVER_ORIGIN}/v1/health`;
const MODELS_URL = `${SERVER_ORIGIN}/v1/models`;
const SENSE_URL = `${SERVER_ORIGIN}/v1/sense`;
const MODE_STORAGE_KEY = "shobdo_ime_mode";
const DEFAULT_MODE = "<mix>";
const ALLOWED_MODES = new Set([
  "<bn>", "<mix>", "<dialect>", "<fix>", "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>",
]);

const INVISIBLE_CONTROL_RE = /[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]/g;
const SPECIAL_TAG_RE = /<[a-z][a-z0-9_]{0,15}>|\[[A-Za-z][A-Za-z0-9_-]{1,20}\]/g;
const KAR_SIGNS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7");
const HASANTA = "\u09cd";
const ZWJ = "\u200d";
const ZWNJ = "\u200c";
const RY_SEQ = "র\u200d\u09cdয";

function stage1Sanitize(text) {
  let s = String(text || "").replace(INVISIBLE_CONTROL_RE, "").normalize("NFC");
  if (s.includes("\u09bc")) {
    s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  }
  if (s.includes(ZWJ) || s.includes(ZWNJ)) {
    s = s.replaceAll(RY_SEQ, "\uE000").replaceAll(ZWJ, "").replaceAll(ZWNJ, "").replaceAll("\uE000", RY_SEQ);
  }
  return s.replace(/[\s\u00a0]+/g, " ").trim();
}

function isValidBengaliNfc(text) {
  const s = String(text || "").trim();
  if (!s || s.includes(HASANTA + HASANTA)) return false;
  for (const tok of s.split(/\s+/)) {
    if (!tok) continue;
    if (KAR_SIGNS.has(tok[0]) || tok[0] === HASANTA) return false;
    let prev = "";
    for (const ch of tok) {
      if (ch === prev && KAR_SIGNS.has(ch)) return false;
      prev = ch;
    }
  }
  return true;
}

function guardFixOutput(rawText, candidateText) {
  const rawNorm = stage1Sanitize(rawText);
  const fixedNorm = stage1Sanitize(candidateText);
  if (!rawNorm) return { text: "", accepted: false, reason: "empty_input" };
  if (!fixedNorm) return { text: rawNorm, accepted: false, reason: "empty_rewrite" };
  if (fixedNorm === rawNorm) return { text: fixedNorm, accepted: true, reason: "identity" };

  const rawTags = new Set(rawNorm.match(SPECIAL_TAG_RE) || []);
  for (const tag of fixedNorm.match(SPECIAL_TAG_RE) || []) {
    if (!rawTags.has(tag)) return { text: rawNorm, accepted: false, reason: "spurious_script_switch" };
  }
  if (isValidBengaliNfc(rawNorm) && !isValidBengaliNfc(fixedNorm)) {
    return { text: rawNorm, accepted: false, reason: "invalid_bengali_nfc" };
  }
  const ratio = Array.from(fixedNorm).length / Math.max(Array.from(rawNorm).length, 1);
  if (ratio < 0.75 || ratio > 1.30) {
    return { text: rawNorm, accepted: false, reason: "length_ratio_out_of_bounds" };
  }
  return { text: fixedNorm, accepted: true, reason: "accepted" };
}

function resolveMode(rawMode, callback) {
  if (ALLOWED_MODES.has(rawMode)) {
    callback(rawMode);
    return;
  }
  if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
    chrome.storage.local.get([MODE_STORAGE_KEY], (res) => {
      const stored = res && res[MODE_STORAGE_KEY];
      callback(ALLOWED_MODES.has(stored) ? stored : DEFAULT_MODE);
    });
    return;
  }
  callback(DEFAULT_MODE);
}

async function fetchLocalServerStatus() {
  const [healthResp, modelsResp] = await Promise.all([
    fetch(HEALTH_URL, { method: "GET" }),
    fetch(MODELS_URL, { method: "GET" }),
  ]);
  if (!healthResp.ok) throw new Error(`Health HTTP ${healthResp.status}`);
  const health = await healthResp.json();
  const models = modelsResp.ok ? await modelsResp.json() : null;
  return { ok: true, server: SERVER_ORIGIN, health, models };
}

if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.onMessage) {
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg) return false;
    if (msg.type === "SHOBDO_IME_PING") {
      resolveMode(msg.mode, (mode) => {
        sendResponse({ ok: true, mode, offline: true, version: "1.0.0" });
      });
      return true;
    }
    if (msg.type === "SHOBDO_IME_GET_MODE") {
      resolveMode(null, (mode) => sendResponse({ ok: true, mode }));
      return true;
    }
    if (msg.type === "SHOBDO_IME_SET_MODE") {
      const mode = ALLOWED_MODES.has(msg.mode) ? msg.mode : DEFAULT_MODE;
      if (chrome.storage && chrome.storage.local) {
        chrome.storage.local.set({ [MODE_STORAGE_KEY]: mode }, () => {
          sendResponse({ ok: true, mode });
        });
      } else {
        sendResponse({ ok: true, mode });
      }
      return true;
    }
    if (msg.type === "SHOBDO_IME_HEALTH") {
      fetchLocalServerStatus()
        .then((status) => sendResponse(status))
        .catch(() =>
          sendResponse({
            ok: false,
            server: SERVER_ORIGIN,
            error: "Local server unreachable. Start `shobdo serve` on 127.0.0.1:8080.",
          })
        );
      return true;
    }
    if (msg.type === "SHOBDO_IME_TRANSLITERATE") {
      const text = stage1Sanitize(msg.text);
      resolveMode(msg.mode, (mode) => {
        if (!text) {
          sendResponse({ ok: true, output: "", mode });
          return;
        }
        fetch(SENSE_URL, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, mode }),
        })
          .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
          .then((d) => {
            const rawOut = typeof d.output === "string" ? d.output : text;
            if (mode === "<fix>") {
              const decision = guardFixOutput(text, rawOut);
              sendResponse({
                ok: true,
                output: decision.text,
                mode,
                engine: "local-daemon",
                guard_reason: decision.reason,
              });
              return;
            }
            sendResponse({ ok: true, output: stage1Sanitize(rawOut) || text, mode, engine: "local-daemon" });
          })
          .catch(() =>
            sendResponse({
              ok: false,
              output: text,
              mode,
              error: "Start `shobdo serve` (127.0.0.1:8080) or open local Studio for offline decoding.",
            })
          );
      });
      return true;
    }
    return false;
  });
}
