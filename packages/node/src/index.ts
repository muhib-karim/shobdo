/**
 * @shobdo/node - Node.js local ONNX inference client, fail-closed HTTPS mirror allowlist,
 * manifest v2 4-modality resolver, SHA-256 helpers, CalibratedRepairGuard, CompactBigramLM,
 * ModifiedKneserNeyLM, ShobdoLocalClient, and ShobdoHttpClient.
 */

export const EAR_MODEL_VERSION = "1.3" as const;
export const READ_MODEL_VERSION = "2.3" as const;
export const EAR_LM_ARTIFACT_FILENAME = "shobdo-ear-lm-v1.json" as const;
export const EAR_KN3_LM_ARTIFACT_FILENAME = "shobdo-ear-kn3-lm.json.gz" as const;

export const SHIPPED_MODEL_REVISIONS: Readonly<{
  readonly voice: "2.0"; readonly sense: "2.0"; readonly ear: typeof EAR_MODEL_VERSION;
  readonly read: typeof READ_MODEL_VERSION; readonly earLmArtifact: typeof EAR_LM_ARTIFACT_FILENAME;
}> = Object.freeze({ voice: "2.0", sense: "2.0", ear: EAR_MODEL_VERSION, read: READ_MODEL_VERSION, earLmArtifact: EAR_LM_ARTIFACT_FILENAME });

export type ModalityFamily = "voice" | "sense" | "ear" | "read";
export const MODALITY_FAMILIES: readonly ModalityFamily[] = ["voice", "sense", "ear", "read"] as const;
export const MAX_EDGE_ONNX_BYTES = 30_000_000 as const;
export const MAX_REDIRECTS = 5 as const;
export const ALLOWED_MODEL_HOSTS: ReadonlySet<string> = new Set(["huggingface.co", "github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com"]);
export const ALLOWED_MODEL_HOST_SUFFIXES: readonly string[] = [".hf.co"];
export const DEFAULT_MODALITY_VARIANTS: Readonly<Record<ModalityFamily, readonly string[]>> = Object.freeze({
  voice: ["v2-lite-int8", "v2-pro-int8", "full", "lite"], sense: ["v2-pure-int8", "default"], ear: ["fc22-int8"], read: ["v1-int8", "default"],
});

export interface ManifestFileEntry { readonly filename: string; readonly bytes: number; readonly sha256: string; readonly url: string; readonly hf_url?: string; readonly release_url?: string; readonly mirrors?: readonly string[]; }
export interface ManifestVariantEntry { readonly schema_version?: number; readonly frontend_fingerprint?: string; readonly files: readonly ManifestFileEntry[]; }
export interface ModelManifestV2 { readonly schema_version: 2; readonly release_tag: string; readonly license: "Apache-2.0"; readonly max_file_bytes: number; readonly frontend_fingerprint?: string; readonly families: Record<string, Record<string, ManifestVariantEntry>>; }
export interface ResolvedManifestVariant { readonly family: ModalityFamily; readonly variant: string; readonly entry: ManifestVariantEntry; readonly files: readonly ManifestFileEntry[]; readonly mirrorsByFile: Readonly<Record<string, readonly string[]>>; }
export interface FetchMirrorOptions { readonly fetchFn?: typeof fetch; readonly maxRedirects?: number; readonly maxBytes?: number; readonly expectedSha256?: string; }
export interface LocalServerClientOptions { readonly baseUrl?: string; }

const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;
const DNS_LABEL_RE = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;
const REDIRECT_STATUSES: ReadonlySet<number> = new Set([301, 302, 303, 307, 308]);

function toArrayBuffer(input: ArrayBuffer | ArrayBufferView): ArrayBuffer {
  if (input instanceof ArrayBuffer) return input;
  const copy = new Uint8Array(input.byteLength);
  copy.set(new Uint8Array(input.buffer, input.byteOffset, input.byteLength));
  return copy.buffer;
}

export const isValidSha256Hex = (hex: string): boolean => typeof hex === "string" && SHA256_HEX_RE.test(hex);

export function isAllowedModelHost(rawHost: string): boolean {
  const host = String(rawHost ?? "").trim().toLowerCase().replace(/\.+$/, "");
  if (!host) return false;
  if (ALLOWED_MODEL_HOSTS.has(host)) return true;
  if (host.startsWith(".") || host.includes("..")) return false;
  for (const sfx of ALLOWED_MODEL_HOST_SUFFIXES) {
    if (host.endsWith(sfx) && host.length > sfx.length) {
      const labels = host.slice(0, host.length - sfx.length).split(".");
      if (labels.length > 0 && labels.every((lbl) => DNS_LABEL_RE.test(lbl))) return true;
    }
  }
  return false;
}

export function assertAllowedMirrorUrl(rawUrl: string): URL {
  let parsed: URL;
  try { parsed = new URL(rawUrl); } catch { throw new Error(`Mirror URL rejected by HTTPS allowlist: ${rawUrl}`); }
  if (parsed.protocol !== "https:") throw new Error(`Mirror URL rejected by HTTPS allowlist: ${rawUrl}`);
  if (parsed.username || parsed.password) throw new Error(`Mirror URL rejected by HTTPS allowlist (embedded credentials): ${rawUrl}`);
  if (parsed.port !== "" && parsed.port !== "443") throw new Error(`Mirror URL rejected by HTTPS allowlist (non-443 port=${parsed.port}): ${rawUrl}`);
  if (!isAllowedModelHost(parsed.hostname.toLowerCase())) throw new Error(`Mirror URL rejected by HTTPS allowlist: ${rawUrl}`);
  return parsed;
}

export function resolveAllowedRedirectUrl(currentUrl: string, locationHeader: string | null): URL {
  if (!locationHeader || !locationHeader.trim()) throw new Error(`Redirect missing Location header from ${currentUrl}`);
  return assertAllowedMirrorUrl(new URL(locationHeader, currentUrl).toString());
}

export async function sha256Hex(buffer: ArrayBuffer | ArrayBufferView): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", toArrayBuffer(buffer));
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function verifySha256Hex(buffer: ArrayBuffer | ArrayBufferView, expectedHex: string): Promise<boolean> {
  return isValidSha256Hex(expectedHex) ? (await sha256Hex(buffer)) === expectedHex.toLowerCase() : false;
}

export async function assertSha256Hex(buffer: ArrayBuffer | ArrayBufferView, expectedHex: string): Promise<void> {
  if (!isValidSha256Hex(expectedHex)) throw new Error(`ERR_HASH_INVALID: expected 64-char SHA-256 hex digest, got ${JSON.stringify(expectedHex)}`);
  const [actual, expected] = [await sha256Hex(buffer), expectedHex.toLowerCase()];
  if (actual !== expected) throw new Error(`ERR_HASH_MISMATCH: expected=${expected} actual=${actual}`);
}

export async function fetchAllowedMirror(rawUrl: string, options: FetchMirrorOptions = {}): Promise<{ readonly url: string; readonly buffer: ArrayBuffer; readonly redirects: number }> {
  const [fetchImpl, maxRedirects, maxBytes] = [options.fetchFn ?? fetch, options.maxRedirects ?? MAX_REDIRECTS, options.maxBytes ?? MAX_EDGE_ONNX_BYTES];
  let current = assertAllowedMirrorUrl(rawUrl);
  for (let hop = 0; hop <= maxRedirects; hop += 1) {
    const resp = await fetchImpl(current.toString(), { method: "GET", redirect: "manual" });
    if (REDIRECT_STATUSES.has(resp.status)) {
      if (hop >= maxRedirects) throw new Error(`Exceeded maximum redirects (${maxRedirects}) downloading ${rawUrl}`);
      current = resolveAllowedRedirectUrl(current.toString(), resp.headers.get("location"));
      continue;
    }
    if (!resp.ok) throw new Error(`Mirror download failed with HTTP ${resp.status} for ${current.toString()}`);
    const contentLength = Number(resp.headers.get("content-length") ?? "0");
    if (Number.isFinite(contentLength) && contentLength >= maxBytes) throw new Error(`Artifact ${current.toString()} exceeds ${maxBytes} byte edge cap (content-length=${contentLength})`);
    const buffer = await resp.arrayBuffer();
    if (buffer.byteLength >= maxBytes) throw new Error(`Artifact ${current.toString()} exceeds ${maxBytes} byte edge cap (${buffer.byteLength} bytes)`);
    if (options.expectedSha256 !== undefined) await assertSha256Hex(buffer, options.expectedSha256);
    return { url: current.toString(), buffer, redirects: hop };
  }
  throw new Error(`Exceeded maximum redirects (${maxRedirects}) downloading ${rawUrl}`);
}

const isRec = (v: unknown): v is Record<string, unknown> => Boolean(v && typeof v === "object" && !Array.isArray(v));

function validateSafeFilename(name: unknown): string {
  if (typeof name !== "string" || !name.trim() || name.includes("..") || name.includes("/") || name.includes("\\")) throw new Error(`Invalid manifest filename: ${JSON.stringify(name)}`);
  return name;
}

function checkOptMirror(val: unknown, label: string, filename: string): string | undefined {
  if (val === undefined) return undefined;
  if (typeof val !== "string") throw new Error(`Invalid ${label} for ${filename}`);
  assertAllowedMirrorUrl(val);
  return val;
}

export function parseManifestV2(raw: unknown): ModelManifestV2 {
  const doc: unknown = typeof raw === "string" ? JSON.parse(raw) : raw;
  if (!isRec(doc)) throw new Error("Manifest v2 must be a JSON object");
  if (doc.schema_version !== 2) throw new Error(`Unsupported manifest schema_version: ${String(doc.schema_version)} (expected 2)`);
  if (typeof doc.release_tag !== "string" || !doc.release_tag.trim()) throw new Error("Manifest v2 missing release_tag");
  if (doc.license !== "Apache-2.0") throw new Error(`Manifest v2 license must be 'Apache-2.0', got ${String(doc.license)}`);
  const maxFileBytes = Number(doc.max_file_bytes);
  if (!Number.isInteger(maxFileBytes) || maxFileBytes <= 0 || maxFileBytes > MAX_EDGE_ONNX_BYTES) throw new Error(`Manifest v2 max_file_bytes out of bounds: ${String(doc.max_file_bytes)}`);
  if (!isRec(doc.families)) throw new Error("Manifest v2 missing families object");
  const parsedFamilies: Record<string, Record<string, ManifestVariantEntry>> = {};
  for (const [familyName, rawVariants] of Object.entries(doc.families)) {
    if (!isRec(rawVariants)) throw new Error(`Manifest v2 family ${familyName} must be an object`);
    const familyMap: Record<string, ManifestVariantEntry> = {};
    for (const [variantName, rawVariant] of Object.entries(rawVariants)) {
      if (!isRec(rawVariant)) throw new Error(`Manifest v2 variant ${familyName}/${variantName} must be an object`);
      if (!Array.isArray(rawVariant.files) || rawVariant.files.length === 0) throw new Error(`Manifest v2 variant ${familyName}/${variantName} must contain a non-empty files array`);
      const files: ManifestFileEntry[] = rawVariant.files.map((f) => {
        if (!isRec(f)) throw new Error(`Invalid file entry in ${familyName}/${variantName}`);
        const filename = validateSafeFilename(f.filename ?? f.file);
        const bytes = Number(f.bytes);
        if (!Number.isInteger(bytes) || bytes <= 0 || bytes >= MAX_EDGE_ONNX_BYTES || bytes > maxFileBytes) throw new Error(`File ${filename} byte size out of bounds: ${String(f.bytes)}`);
        if (typeof f.sha256 !== "string" || !isValidSha256Hex(f.sha256)) throw new Error(`File ${filename} has invalid SHA-256: ${String(f.sha256)}`);
        let mirrors: string[] | undefined;
        if (f.mirrors !== undefined) {
          if (!Array.isArray(f.mirrors) || f.mirrors.length === 0) throw new Error(`Invalid mirrors array for ${filename}`);
          mirrors = f.mirrors.map((m) => { if (typeof m !== "string") throw new Error(`Invalid mirror URL for ${filename}`); assertAllowedMirrorUrl(m); return m; });
        }
        const hfUrl = checkOptMirror(f.hf_url, "hf_url", filename);
        const releaseUrl = checkOptMirror(f.release_url, "release_url", filename);
        let url: string;
        if (typeof f.url === "string" && f.url.trim()) {
          if (!(f.url.startsWith("./") && !f.url.includes(".."))) assertAllowedMirrorUrl(f.url);
          url = f.url;
        } else if (mirrors && mirrors.length > 0) {
          url = mirrors[0];
        } else {
          throw new Error(`File ${filename} missing url/mirrors`);
        }
        return { filename, bytes, sha256: f.sha256.toLowerCase(), url, ...(hfUrl ? { hf_url: hfUrl } : {}), ...(releaseUrl ? { release_url: releaseUrl } : {}), ...(mirrors ? { mirrors } : {}) };
      });
      familyMap[variantName] = {
        ...(typeof rawVariant.schema_version === "number" ? { schema_version: rawVariant.schema_version } : {}),
        ...(typeof rawVariant.frontend_fingerprint === "string" ? { frontend_fingerprint: rawVariant.frontend_fingerprint } : {}),
        files,
      };
    }
    parsedFamilies[familyName] = familyMap;
  }
  return {
    schema_version: 2, release_tag: doc.release_tag, license: "Apache-2.0", max_file_bytes: maxFileBytes,
    ...(typeof doc.frontend_fingerprint === "string" ? { frontend_fingerprint: doc.frontend_fingerprint } : {}),
    families: parsedFamilies,
  };
}

export function listManifestVariants(manifest: ModelManifestV2): Record<ModalityFamily, string[]> {
  return { voice: Object.keys(manifest.families.voice ?? {}), sense: Object.keys(manifest.families.sense ?? {}), ear: Object.keys(manifest.families.ear ?? {}), read: Object.keys(manifest.families.read ?? {}) };
}

export function resolveManifestVariant(manifest: ModelManifestV2, family: ModalityFamily, variant?: string): ResolvedManifestVariant {
  if (!MODALITY_FAMILIES.includes(family)) throw new Error(`Unknown Shobdo modality family ${JSON.stringify(family)}; expected one of ${MODALITY_FAMILIES.join(", ")}`);
  const familyMap = manifest.families[family];
  if (!familyMap || Object.keys(familyMap).length === 0) throw new Error(`Manifest does not define modality family '${family}'`);
  const resolvedName = variant || DEFAULT_MODALITY_VARIANTS[family].find((n) => Object.prototype.hasOwnProperty.call(familyMap, n)) || Object.keys(familyMap)[0];
  const entry = familyMap[resolvedName];
  if (!entry) throw new Error(`Unknown variant ${JSON.stringify(resolvedName)} for modality '${family}'; available: ${Object.keys(familyMap).join(", ")}`);
  const mirrorsByFile: Record<string, readonly string[]> = {};
  for (const file of entry.files) {
    const mirrors: string[] = [];
    for (const candidate of [...(file.mirrors ?? []), file.release_url, file.hf_url, file.url.startsWith("https://") ? file.url : undefined]) {
      if (candidate) { assertAllowedMirrorUrl(candidate); if (!mirrors.includes(candidate)) mirrors.push(candidate); }
    }
    mirrorsByFile[file.filename] = mirrors;
  }
  return { family, variant: resolvedName, entry, files: entry.files, mirrorsByFile };
}

/** Zero-dep client for the local `shobdo serve` OpenAI-compatible HTTP daemon. */
export class ShobdoLocalClient {
  public readonly baseUrl: string;
  constructor(options: LocalServerClientOptions = {}) { this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8080").replace(/\/+$/, ""); }
  private async req(path: string, label: string, init?: RequestInit): Promise<Response> {
    const res = await fetch(`${this.baseUrl}${path}`, init);
    if (!res.ok) throw new Error(`${label} failed: HTTP ${res.status}`);
    return res;
  }
  async health(): Promise<{ status: string; version: string }> { return (await (await this.req("/health", "Health check")).json()) as { status: string; version: string }; }
  async speakWav(input: string, voice = "female", speed = 1.0): Promise<ArrayBuffer> {
    return (await this.req("/v1/audio/speech", "TTS", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ input, voice, speed }) })).arrayBuffer();
  }
  async runSense(text: string, mode = "<bn>"): Promise<string> {
    return ((await (await this.req("/v1/sense", "Sense", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, mode }) })).json()) as { output: string }).output;
  }
  async transcribeAudio(wavBytes: Uint8Array, language = "bn"): Promise<{ text: string; language: string }> {
    return (await (await this.req("/v1/audio/transcriptions", "Transcription", { method: "POST", headers: { "Content-Type": "application/octet-stream", "X-Shobdo-Language": language }, body: new Uint8Array(wavBytes) })).json()) as { text: string; language: string };
  }
  async ocrImage(imageBytes: Uint8Array): Promise<{ text: string; lines: Array<{ text: string; conf: number }> }> {
    return (await (await this.req("/v1/ocr", "OCR", { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: new Uint8Array(imageBytes) })).json()) as { text: string; lines: Array<{ text: string; conf: number }> };
  }
  async analyzeVibe(text: string): Promise<VibeAnalyzeResult> {
    return (await (await this.req("/v1/vibe/analyze", "Vibe", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) })).json()) as VibeAnalyzeResult;
  }
  async rerank(query: string, docs: readonly string[], topK?: number): Promise<RankRerankResponse> {
    const body = topK !== undefined ? { query, docs: [...docs], top_k: topK } : { query, docs: [...docs] };
    return (await (await this.req("/v1/rerank", "Rank", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json()) as RankRerankResponse;
  }
}

// --- CalibratedRepairGuard ---
export const DEFAULT_CONF_THRESHOLD = 0.60 as const;
export const DEFAULT_MAX_EDIT_RATIO = 0.08 as const;
export const CALIBRATED_DEFAULTS: Readonly<{ readonly confThreshold: typeof DEFAULT_CONF_THRESHOLD; readonly maxEditRatio: typeof DEFAULT_MAX_EDIT_RATIO; }> =
  Object.freeze({ confThreshold: DEFAULT_CONF_THRESHOLD, maxEditRatio: DEFAULT_MAX_EDIT_RATIO });

export type RepairGuardReason =
  | "empty_input" | "empty_rewrite" | "identity" | "high_confidence_bypass" | "degenerate_repetition"
  | "spurious_script_switch" | "latin_token_deleted" | "invalid_bengali_nfc" | "length_ratio_out_of_bounds" | "edit_ratio_exceeded" | "accepted";
export type RepairGuardPreset = "calibrated" | "asr" | "ocr" | "default";
export interface RepairGuardOptions {
  readonly confThreshold?: number; readonly conf_threshold?: number; readonly maxEditRatio?: number; readonly max_edit_ratio?: number;
  readonly minLengthRatio?: number; readonly min_length_ratio?: number; readonly maxLengthRatio?: number; readonly max_length_ratio?: number;
  readonly maxNgramRepeats?: number; readonly max_ngram_repeats?: number; readonly maxSpuriousLatinRatio?: number;
  readonly max_spurious_latin_ratio?: number; readonly requireValidNfc?: boolean; readonly require_valid_nfc?: boolean;
}
export interface RepairCallOptions { readonly forceSense?: boolean; readonly force_sense?: boolean; }
export interface EvaluateRepairGuardOptions extends RepairGuardOptions, RepairCallOptions { readonly preset?: RepairGuardPreset; }
export interface RepairGuardDecision { readonly text: string; readonly accepted: boolean; readonly bypassed: boolean; readonly reason: RepairGuardReason; readonly edit_ratio: number; readonly length_ratio: number; readonly confidence: number | null; }
export interface RepairGuardLike {
  shouldRoute(rawText: string, confidence?: number | null): boolean;
  evaluateRewrite(rawText: string, candidateText: string, confidence?: number | null): RepairGuardDecision;
  repair(rawText: string, repairFn: ((rawText: string) => string) | string, confidence?: number | null, opts?: RepairCallOptions): RepairGuardDecision;
}

const RG_DEPENDENT_MARKS = new Set("\u09bc\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09cd\u09d7");
const RG_KAR_SIGNS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7");
const RG_HASANTA = "\u09cd";
const RG_SPECIAL_TAG_RE = /<[a-z][a-z0-9_]{0,15}>|\[[A-Za-z][A-Za-z0-9_-]{1,20}\]/g;
const RG_AUTHENTIC_LATIN_TOKEN_RE = /(?<![A-Za-z\u0980-\u09ff])[A-Za-z]{2,}(?![A-Za-z\u0980-\u09ff])/g;
const RG_ALPHA_RE = /^\p{L}$/u;

function round6HalfToEven(x: number): number {
  const scaled = x * 1e6;
  const floored = Math.floor(scaled);
  const diff = scaled - floored;
  return (diff > 0.5 ? floored + 1 : diff < 0.5 ? floored : floored % 2 === 0 ? floored : floored + 1) / 1e6;
}
const splitWhitespaceWords = (text: string): string[] => { const s = String(text ?? "").trim(); return s ? s.split(/\s+/) : []; };

export function normalizeNfcBangla(text: string): string {
  let s = String(text ?? "").normalize("NFC");
  if (s.includes("\u09bc")) s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  return s.trim().replace(/\s+/g, " ");
}

export function isValidBengaliNfc(text: string): boolean {
  const s = String(text ?? "").trim();
  if (!s || s.includes(RG_HASANTA + RG_HASANTA)) return false;
  for (const tok of s.split(/\s+/)) {
    if (RG_KAR_SIGNS.has(tok[0]) || tok[0] === RG_HASANTA) return false;
    let prev = "";
    for (const ch of tok) { if (ch === prev && RG_KAR_SIGNS.has(ch)) return false; prev = ch; }
  }
  return true;
}

export function levenshtein(a: string, b: string): number {
  if (a === b) return 0;
  let [sa, sb] = [Array.from(a), Array.from(b)];
  if (sa.length < sb.length) [sa, sb] = [sb, sa];
  if (sb.length === 0) return sa.length;
  const dp = new Int32Array(sb.length + 1);
  for (let j = 0; j <= sb.length; j += 1) dp[j] = j;
  for (let i = 1; i <= sa.length; i += 1) {
    let prev = dp[0];
    dp[0] = i;
    const ca = sa[i - 1];
    for (let j = 1; j <= sb.length; j += 1) {
      const cur = dp[j];
      dp[j] = ca === sb[j - 1] ? prev : 1 + Math.min(prev, cur, dp[j - 1]);
      prev = cur;
    }
  }
  return dp[sb.length];
}

function maxConsecutiveNgramRun(words: readonly string[], n: number): Map<string, number> {
  const best = new Map<string, number>();
  const limit = words.length - n + 1;
  for (let offset = 0; offset < n && words.length >= n; offset += 1) {
    for (let idx = offset; idx < limit; ) {
      const ng = words.slice(idx, idx + n).join(" ");
      let [run, nxt] = [1, idx + n];
      while (nxt < limit && words.slice(nxt, nxt + n).join(" ") === ng) { run += 1; nxt += n; }
      if (run > (best.get(ng) ?? 0)) best.set(ng, run);
      idx = nxt;
    }
  }
  return best;
}

function hasCharOrSubwordLoop(rawNorm: string, fixedNorm: string, maxRepeats: number): boolean {
  const chars = Array.from(fixedNorm);
  for (let i = 0; i < chars.length - 1; i += 1) {
    if (RG_DEPENDENT_MARKS.has(chars[i]) && chars[i + 1] === chars[i] && !rawNorm.includes(chars[i] + chars[i])) return true;
  }
  for (let i = 1, run = 1; i < chars.length; i += 1) {
    run = chars[i] === chars[i - 1] ? run + 1 : 1;
    if (run >= 4 && !rawNorm.includes(chars[i].repeat(4))) return true;
  }
  const minRep = Math.max(3, maxRepeats);
  for (const tok of splitWhitespaceWords(fixedNorm)) {
    const tChars = Array.from(tok);
    for (let k = 2; k <= Math.min(12, Math.floor(tChars.length / minRep)); k += 1) {
      for (let start = 0; start <= tChars.length - k * minRep; start += 1) {
        let matched = true;
        for (let m = k; m < k * minRep; m += 1) {
          if (tChars[start + m] !== tChars[start + (m % k)]) { matched = false; break; }
        }
        if (matched && !rawNorm.includes(tChars.slice(start, start + k).join("").repeat(minRep))) return true;
      }
    }
  }
  return false;
}

export function hasDegenerateRepetition(rawNorm: string, fixedNorm: string, maxNgramRepeats = 3): boolean {
  if (hasCharOrSubwordLoop(rawNorm, fixedNorm, maxNgramRepeats)) return true;
  const [fWords, rWords] = [splitWhitespaceWords(fixedNorm), splitWhitespaceWords(rawNorm)];
  if (fWords.length < 3) return false;
  for (const n of [1, 2, 3, 4]) {
    if (fWords.length < n * 2) continue;
    const reqRun = n <= 2 ? maxNgramRepeats : 2;
    const rRuns = maxConsecutiveNgramRun(rWords, n);
    for (const [ng, cnt] of maxConsecutiveNgramRun(fWords, n).entries()) if (cnt >= reqRun && cnt > (rRuns.get(ng) ?? 0)) return true;
  }
  const countNgrams = (ws: readonly string[], n: number): Map<string, number> => {
    const m = new Map<string, number>();
    for (let i = 0; i <= ws.length - n; i += 1) { const ng = ws.slice(i, i + n).join(" "); m.set(ng, (m.get(ng) ?? 0) + 1); }
    return m;
  };
  for (const n of [2, 3, 4]) {
    if (fWords.length < n * maxNgramRepeats) continue;
    const rCounts = countNgrams(rWords, n);
    for (const [ng, cnt] of countNgrams(fWords, n).entries()) if (cnt >= maxNgramRepeats && cnt > (rCounts.get(ng) ?? 0)) return true;
  }
  return false;
}

function scriptCounts(text: string): readonly [number, number, number] {
  let [bn, latin, other] = [0, 0, 0];
  for (const ch of text) {
    const cp = ch.codePointAt(0) ?? 0;
    if (cp >= 0x0980 && cp <= 0x09ff) bn += 1;
    else if ((cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a)) latin += 1;
    else if (RG_ALPHA_RE.test(ch)) other += 1;
  }
  return [bn, latin, other];
}

export function hasSpuriousScriptSwitch(rawNorm: string, fixedNorm: string, maxSpuriousLatinRatio = 0.0): boolean {
  const rawTags = new Set(rawNorm.match(RG_SPECIAL_TAG_RE) ?? []);
  if ((fixedNorm.match(RG_SPECIAL_TAG_RE) ?? []).some((t) => !rawTags.has(t))) return true;
  const [[rBn, rLat, rOth], [fBn, fLat, fOth]] = [scriptCounts(rawNorm), scriptCounts(fixedNorm)];
  if (fOth > rOth) return true;
  return rBn > 0 && rLat === 0 && (fBn === 0 || (fLat > 0 && fLat / Math.max(fBn + fLat, 1) > maxSpuriousLatinRatio));
}

const extractLatinTokens = (text: string): string[] =>
  (text.replace(RG_SPECIAL_TAG_RE, " ").match(RG_AUTHENTIC_LATIN_TOKEN_RE) ?? []).map((t) => t.toLowerCase());

export function hasDeletedLatinToken(rawNorm: string, fixedNorm: string): boolean {
  const rawTokens = extractLatinTokens(rawNorm);
  if (rawTokens.length === 0) return false;
  const fixedTokens = extractLatinTokens(fixedNorm);
  if (fixedTokens.length === 0) return true;
  const fixedCounts = new Map<string, number>();
  for (const tok of fixedTokens) fixedCounts.set(tok, (fixedCounts.get(tok) ?? 0) + 1);
  const unmatchedRaw: string[] = [];
  for (const tok of rawTokens) {
    const c = fixedCounts.get(tok) ?? 0;
    if (c > 0) fixedCounts.set(tok, c - 1); else unmatchedRaw.push(tok);
  }
  if (unmatchedRaw.length === 0) return false;
  const unmatchedFixed: string[] = [];
  for (const tok of fixedTokens) {
    const c = fixedCounts.get(tok) ?? 0;
    if (c > 0) { unmatchedFixed.push(tok); fixedCounts.set(tok, c - 1); }
  }
  if (unmatchedFixed.length === 0) return true;
  if (unmatchedRaw.join("") === unmatchedFixed.join("")) return false;
  const used = new Uint8Array(unmatchedFixed.length);
  for (const rTok of unmatchedRaw) {
    let [bestIdx, bestDist] = [-1, 1e9];
    for (let j = 0; j < unmatchedFixed.length; j += 1) {
      if (used[j]) continue;
      const d = levenshtein(rTok, unmatchedFixed[j]);
      if (d <= 2 && d * 5 <= Math.max(rTok.length, unmatchedFixed[j].length) * 2 && d < bestDist) { bestDist = d; bestIdx = j; }
    }
    if (bestIdx < 0) return true;
    used[bestIdx] = 1;
  }
  return false;
}

const makeRepairDecision = (
  text: string, accepted: boolean, bypassed: boolean, reason: RepairGuardReason,
  edit_ratio: number, length_ratio: number, confidence: number | null | undefined
): RepairGuardDecision => Object.freeze({ text, accepted, bypassed, reason, edit_ratio, length_ratio, confidence: confidence ?? null });

function isRepairGuardLike(value: unknown): value is RepairGuardLike {
  if (!value || typeof value !== "object") return false;
  const c = value as Partial<RepairGuardLike>;
  return typeof c.repair === "function" && typeof c.evaluateRewrite === "function" && typeof c.shouldRoute === "function";
}

function makePresetGuard(defConf: number, defMaxEdit: number, confOrOpts: number | RepairGuardOptions = defConf, maxEditRatio = defMaxEdit, opts: RepairGuardOptions = {}): CalibratedRepairGuard {
  return typeof confOrOpts === "object" && confOrOpts !== null
    ? new CalibratedRepairGuard({ confThreshold: defConf, maxEditRatio: defMaxEdit, ...confOrOpts })
    : new CalibratedRepairGuard({ ...opts, confThreshold: confOrOpts, maxEditRatio });
}

export class CalibratedRepairGuard implements RepairGuardLike {
  public readonly confThreshold: number;
  public readonly maxEditRatio: number;
  public readonly minLengthRatio: number;
  public readonly maxLengthRatio: number;
  public readonly maxNgramRepeats: number;
  public readonly maxSpuriousLatinRatio: number;
  public readonly requireValidNfc: boolean;

  constructor(opts: RepairGuardOptions = {}) {
    const o = opts ?? {};
    this.confThreshold = Number(o.confThreshold ?? o.conf_threshold ?? 0.90);
    this.maxEditRatio = Number(o.maxEditRatio ?? o.max_edit_ratio ?? 0.20);
    this.minLengthRatio = Number(o.minLengthRatio ?? o.min_length_ratio ?? 0.75);
    this.maxLengthRatio = Number(o.maxLengthRatio ?? o.max_length_ratio ?? 1.30);
    this.maxNgramRepeats = Math.trunc(Number(o.maxNgramRepeats ?? o.max_ngram_repeats ?? 3));
    this.maxSpuriousLatinRatio = Number(o.maxSpuriousLatinRatio ?? o.max_spurious_latin_ratio ?? 0.0);
    const reqNfc = o.requireValidNfc ?? o.require_valid_nfc;
    this.requireValidNfc = reqNfc === undefined ? true : Boolean(reqNfc);
    if (!(this.confThreshold >= 0 && this.confThreshold <= 1)) throw new RangeError(`confThreshold must be in [0, 1], got ${this.confThreshold}`);
    if (!(this.maxEditRatio >= 0)) throw new RangeError(`maxEditRatio must be >= 0, got ${this.maxEditRatio}`);
    if (!(this.minLengthRatio > 0 && this.minLengthRatio <= this.maxLengthRatio)) throw new RangeError(`length ratio bounds must satisfy 0 < min <= max, got [${this.minLengthRatio}, ${this.maxLengthRatio}]`);
    if (!Number.isFinite(this.maxNgramRepeats) || this.maxNgramRepeats < 2) throw new RangeError(`maxNgramRepeats must be >= 2, got ${this.maxNgramRepeats}`);
    Object.freeze(this);
  }

  static forOcr(opts?: RepairGuardOptions): CalibratedRepairGuard;
  static forOcr(confThreshold?: number, maxEditRatio?: number, opts?: RepairGuardOptions): CalibratedRepairGuard;
  static forOcr(confThreshold: number | RepairGuardOptions = 0.92, maxEditRatio = 0.18, opts: RepairGuardOptions = {}): CalibratedRepairGuard {
    return makePresetGuard(0.92, 0.18, confThreshold, maxEditRatio, opts);
  }

  static forAsr(opts?: RepairGuardOptions): CalibratedRepairGuard;
  static forAsr(confThreshold?: number, maxEditRatio?: number, opts?: RepairGuardOptions): CalibratedRepairGuard;
  static forAsr(confThreshold: number | RepairGuardOptions = 0.85, maxEditRatio = 0.22, opts: RepairGuardOptions = {}): CalibratedRepairGuard {
    return makePresetGuard(0.85, 0.22, confThreshold, maxEditRatio, opts);
  }

  static calibrated(opts: RepairGuardOptions = {}): CalibratedRepairGuard {
    return new CalibratedRepairGuard({ ...CALIBRATED_DEFAULTS, ...(opts ?? {}) });
  }

  shouldRoute(rawText: string, confidence: number | null = null): boolean {
    if (!String(rawText ?? "").trim()) return false;
    if (this.requireValidNfc && !isValidBengaliNfc(rawText)) return true;
    return confidence === null || confidence === undefined ? true : Number(confidence) < this.confThreshold;
  }

  evaluateRewrite(rawText: string, candidateText: string, confidence: number | null = null): RepairGuardDecision {
    const [rawNorm, fixedNorm] = [normalizeNfcBangla(rawText), normalizeNfcBangla(candidateText)];
    if (!rawNorm) return makeRepairDecision("", false, true, "empty_input", 0.0, 1.0, confidence);
    if (!fixedNorm) return makeRepairDecision(rawText, false, false, "empty_rewrite", 1.0, 0.0, confidence);
    if (fixedNorm === rawNorm) return makeRepairDecision(fixedNorm, true, false, "identity", 0.0, 1.0, confidence);
    const denom = Math.max(Array.from(rawNorm).length, 1);
    const [lengthRatio, editRatio] = [Array.from(fixedNorm).length / denom, levenshtein(rawNorm, fixedNorm) / denom];
    const [er, lr] = [round6HalfToEven(editRatio), round6HalfToEven(lengthRatio)];
    const reject = (r: RepairGuardReason): RepairGuardDecision => makeRepairDecision(rawText, false, false, r, er, lr, confidence);
    if (hasDegenerateRepetition(rawNorm, fixedNorm, this.maxNgramRepeats)) return reject("degenerate_repetition");
    if (hasSpuriousScriptSwitch(rawNorm, fixedNorm, this.maxSpuriousLatinRatio)) return reject("spurious_script_switch");
    if (hasDeletedLatinToken(rawNorm, fixedNorm)) return reject("latin_token_deleted");
    if (this.requireValidNfc && isValidBengaliNfc(rawNorm) && !isValidBengaliNfc(fixedNorm)) return reject("invalid_bengali_nfc");
    if (lengthRatio < this.minLengthRatio || lengthRatio > this.maxLengthRatio) return reject("length_ratio_out_of_bounds");
    if (editRatio > this.maxEditRatio) return reject("edit_ratio_exceeded");
    return makeRepairDecision(candidateText, true, false, "accepted", er, lr, confidence);
  }

  repair(rawText: string, repairFn: ((rawText: string) => string) | string, confidence: number | null = null, opts: RepairCallOptions = {}): RepairGuardDecision {
    const forceSense = Boolean(opts && (opts.forceSense ?? opts.force_sense));
    if (!String(rawText ?? "").trim()) return makeRepairDecision("", false, true, "empty_input", 0.0, 1.0, confidence);
    if (!forceSense && !this.shouldRoute(rawText, confidence)) return makeRepairDecision(rawText, false, true, "high_confidence_bypass", 0.0, 1.0, confidence);
    return this.evaluateRewrite(rawText, typeof repairFn === "function" ? repairFn(rawText) : repairFn, confidence);
  }
}

export function evaluateRepairGuard(rawText: string, candidateText: string, confidence: number | null = null, opts: RepairGuardLike | EvaluateRepairGuardOptions = {}): RepairGuardDecision {
  let guard: RepairGuardLike;
  let forceSense = false;
  if (opts instanceof CalibratedRepairGuard || isRepairGuardLike(opts)) {
    guard = opts;
  } else {
    const o = opts ?? {};
    forceSense = Boolean(o.forceSense ?? o.force_sense);
    guard = o.preset === "asr" ? CalibratedRepairGuard.forAsr(o) : o.preset === "ocr" ? CalibratedRepairGuard.forOcr(o) : o.preset === "default" ? new CalibratedRepairGuard(o) : CalibratedRepairGuard.calibrated(o);
  }
  return guard.repair(rawText, () => candidateText, confidence, { forceSense });
}

export const calibratedRepairDecision = (rawText: string, candidateText: string, confidence: number | null = null, opts: RepairGuardLike | EvaluateRepairGuardOptions = {}): RepairGuardDecision =>
  evaluateRepairGuard(rawText, candidateText, confidence, opts);

// --- CompactBigramLM & ModifiedKneserNeyLM ---
export const BOS = "<s>" as const;
export const EOS = "</s>" as const;
export const DEFAULT_LM_WEIGHT = 0.10 as const;
export const DEFAULT_WORD_BONUS = 0.20 as const;

export interface CompactBigramLMJson {
  readonly schema_version?: number; readonly u?: Readonly<Record<string, number>>;
  readonly b?: Readonly<Record<string, Readonly<Record<string, number>>>>; readonly bo?: Readonly<Record<string, number>>;
  readonly unk?: number; readonly d?: number; readonly k?: number; readonly meta?: Readonly<Record<string, unknown>>;
}
export interface CompactBigramLMOptions {
  readonly unigrams?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly bigrams?: ReadonlyMap<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>> | Readonly<Record<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>> | null;
  readonly backoff?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly unkLogp?: number; readonly discount?: number; readonly addK?: number; readonly meta?: Readonly<Record<string, unknown>> | null;
}
export interface ScoreTextOptions { readonly includeEos?: boolean; }
export type BeamHypothesisTuple = readonly [text: string, acousticScore: number];
export interface BeamHypothesisObject { readonly text: string; readonly acoustic_score?: number; readonly acousticScore?: number; readonly score?: number; }
export type BeamHypothesis = BeamHypothesisTuple | BeamHypothesisObject;
export interface RescoredHypothesis { readonly text: string; readonly score: number; readonly acoustic_score: number; readonly lm_score: number; readonly word_count: number; }

const LM_TOKEN_RE = /[\u0980-\u09ff]+|[a-z0-9]+(?:[-'][a-z0-9]+)*/g;
const lmLogAdd = (a: number, b: number): number => (a === -Infinity ? b : b === -Infinity ? a : a < b ? b + Math.log1p(Math.exp(a - b)) : a + Math.log1p(Math.exp(b - a)));

function toFloatMap(src: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null | undefined): Map<string, number> {
  const out = new Map<string, number>();
  if (!src) return out;
  for (const [k, v] of (src instanceof Map ? src.entries() : Object.entries(src))) out.set(String(k), Number(v));
  return out;
}

type NestedFloatInput = ReadonlyMap<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>> | Readonly<Record<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>> | null | undefined;
function toNestedFloatMap(src: NestedFloatInput): Map<string, Map<string, number>> {
  const out = new Map<string, Map<string, number>>();
  if (!src) return out;
  for (const [k, row] of (src instanceof Map ? src.entries() : Object.entries(src))) out.set(String(k), toFloatMap(row));
  return out;
}

export const normalizeTranscriptNfc = (text: string): string => normalizeNfcBangla(text);
export const tokenizeLmText = (text: string): string[] => normalizeTranscriptNfc(text).toLowerCase().match(LM_TOKEN_RE) ?? [];

export class CompactBigramLM {
  public readonly unigrams: Map<string, number>;
  public readonly bigrams: Map<string, Map<string, number>>;
  public readonly backoff: Map<string, number>;
  public readonly unkLogp: number;
  public readonly discount: number;
  public readonly addK: number;
  public readonly meta: Record<string, unknown>;

  constructor({ unigrams = null, bigrams = null, backoff = null, unkLogp = -11.5, discount = 0.75, addK = 0.5, meta = null }: CompactBigramLMOptions = {}) {
    this.unigrams = toFloatMap(unigrams);
    this.bigrams = toNestedFloatMap(bigrams);
    this.backoff = toFloatMap(backoff);
    this.unkLogp = Number(unkLogp);
    this.discount = Number(discount);
    this.addK = Number(addK);
    this.meta = meta ? { ...meta } : {};
  }

  get vocabSize(): number { return this.unigrams.size; }
  get bigramCount(): number { let n = 0; for (const m of this.bigrams.values()) n += m.size; return n; }

  static fromDict(d: CompactBigramLMJson | null | undefined): CompactBigramLM {
    const o = d ?? {};
    return new CompactBigramLM({ unigrams: o.u ?? {}, bigrams: o.b ?? {}, backoff: o.bo ?? {}, unkLogp: o.unk ?? -11.5, discount: o.d ?? 0.75, addK: o.k ?? 0.5, meta: o.meta ?? {} });
  }
  static fromJSON(raw: string | CompactBigramLMJson): CompactBigramLM {
    return CompactBigramLM.fromDict(typeof raw === "string" ? (JSON.parse(raw) as CompactBigramLMJson) : raw);
  }

  toDict(): CompactBigramLMJson {
    const b: Record<string, Record<string, number>> = {};
    for (const [prev, row] of this.bigrams.entries()) b[prev] = Object.fromEntries(row.entries());
    return {
      schema_version: 1, unk: this.unkLogp, d: this.discount, k: this.addK,
      u: Object.fromEntries(this.unigrams.entries()), b, bo: Object.fromEntries(this.backoff.entries()),
      meta: { ...this.meta, vocab_size: this.vocabSize, bigram_count: this.bigramCount },
    };
  }

  wordLogProb(word: string, prev: string | null = null): number {
    const uni = this.unigrams.get(word) ?? this.unkLogp;
    if (prev === null || prev === undefined) return uni;
    const hit = this.bigrams.get(prev)?.get(word);
    return hit !== undefined ? hit : Math.min(0.0, (this.backoff.get(prev) ?? 0.0) + uni);
  }

  scoreWords(words: readonly string[] | null | undefined, includeEos: boolean | ScoreTextOptions = true): number {
    const useEos = typeof includeEos === "object" && includeEos !== null ? includeEos.includeEos !== false : Boolean(includeEos);
    if (!words || words.length === 0) return 0.0;
    let [total, prev] = [0.0, BOS as string];
    for (const w of words) { total += this.wordLogProb(w, prev); prev = w; }
    return useEos ? total + this.wordLogProb(EOS, prev) : total;
  }

  score(text: string, includeEos: boolean | ScoreTextOptions = true): number {
    return this.scoreWords(tokenizeLmText(text), includeEos);
  }
}

function mergeHypotheses(hyps: readonly BeamHypothesis[] | null | undefined, normFn: (s: string) => string, fallbackZero = false): Map<string, number> {
  const merged = new Map<string, number>();
  for (const item of hyps ?? []) {
    const hyp = Array.isArray(item) ? item[0] : item.text;
    const rawScore = Array.isArray(item) ? item[1] : (item.acoustic_score ?? item.acousticScore ?? item.score);
    const ac = Number(fallbackZero ? (rawScore ?? 0.0) : rawScore);
    const norm = normFn(hyp);
    const prev = merged.get(norm);
    merged.set(norm, prev !== undefined ? lmLogAdd(prev, ac) : ac);
  }
  return merged;
}

const sortRanked = <T extends RescoredHypothesis>(ranked: T[]): T[] =>
  ranked.sort((a, b) => (a.score !== b.score ? b.score - a.score : a.acoustic_score !== b.acoustic_score ? b.acoustic_score - a.acoustic_score : a.text < b.text ? -1 : a.text > b.text ? 1 : 0));

export function rescoreCtcBeamHypotheses(
  hypsWithAcousticScores: readonly BeamHypothesis[] | null | undefined,
  lm: Pick<CompactBigramLM, "scoreWords"> | null | undefined,
  lmWeight: number = DEFAULT_LM_WEIGHT,
  wordBonus: number = DEFAULT_WORD_BONUS
): RescoredHypothesis[] {
  const [lw, wb] = [Number(lmWeight), Number(wordBonus)];
  const ranked: RescoredHypothesis[] = [];
  for (const [text, ac] of mergeHypotheses(hypsWithAcousticScores, normalizeTranscriptNfc).entries()) {
    const toks = tokenizeLmText(text);
    const lp = lm && toks.length > 0 ? lm.scoreWords(toks, true) : 0.0;
    ranked.push({ text, score: ac + (lm ? lw * lp : 0.0) + wb * toks.length, acoustic_score: ac, lm_score: lp, word_count: toks.length });
  }
  return sortRanked(ranked);
}

export const CHAR_BOS = "^" as const;
export const CHAR_EOS = "$" as const;
export const DEFAULT_KN3_LM_WEIGHT = 0.20 as const;
export const DEFAULT_KN3_WORD_BONUS = 0.15 as const;
export const DEFAULT_CHAR_BACKOFF_WEIGHT = 0.70 as const;

export interface Char4GramBackoffLMJson {
  readonly u?: Readonly<Record<string, number>>; readonly n2?: Readonly<Record<string, Readonly<Record<string, number>>>>;
  readonly n3?: Readonly<Record<string, Readonly<Record<string, number>>>>; readonly n4?: Readonly<Record<string, Readonly<Record<string, number>>>>;
  readonly bo2?: Readonly<Record<string, number>>; readonly bo3?: Readonly<Record<string, number>>; readonly bo4?: Readonly<Record<string, number>>;
  readonly unk?: number; readonly ref?: number;
}
export interface Char4GramBackoffLMOptions {
  readonly unigrams?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly n2?: NestedFloatInput; readonly n3?: NestedFloatInput; readonly n4?: NestedFloatInput;
  readonly bo2?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly bo3?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly bo4?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly unkCharLogp?: number; readonly refAvgLogp?: number;
}
export type KnIndexedPair = readonly [number, number];
export type KnBigramEntry = readonly [number, readonly KnIndexedPair[], number];
export type KnTrigramEntry = readonly [number, number, readonly KnIndexedPair[], number];
export interface ModifiedKneserNeyLMJson {
  readonly schema_version?: number; readonly v?: readonly string[]; readonly u?: readonly KnIndexedPair[];
  readonly b?: readonly KnBigramEntry[]; readonly t?: readonly KnTrigramEntry[]; readonly c?: Char4GramBackoffLMJson | null;
  readonly unk?: number; readonly tail?: number; readonly ceil?: number; readonly slope?: number; readonly cw?: number;
  readonly d2?: readonly number[]; readonly d3?: readonly number[]; readonly meta?: Readonly<Record<string, unknown>>;
}
export interface ModifiedKneserNeyLMOptions {
  readonly unigrams?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly bigrams?: NestedFloatInput; readonly backoff2?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly trigrams?: ReadonlyMap<string, ReadonlyMap<string, ReadonlyMap<string, number>>> | null;
  readonly backoff3?: NestedFloatInput; readonly charLm?: Char4GramBackoffLM | Char4GramBackoffLMJson | null;
  readonly unkLogp?: number; readonly tailUniLogp?: number; readonly oovCeilLogp?: number; readonly charSlope?: number;
  readonly defaultCharBackoffWeight?: number; readonly discounts2?: readonly number[]; readonly discounts3?: readonly number[];
  readonly meta?: Readonly<Record<string, unknown>> | null;
}
export interface KnScoreOptions { readonly includeEos?: boolean; readonly include_eos?: boolean; readonly charBackoffWeight?: number | null; readonly char_backoff_weight?: number | null; }
export interface KnRescoreOptions {
  readonly lmWeight?: number; readonly lm_weight?: number; readonly wordBonus?: number; readonly word_bonus?: number;
  readonly charBackoffWeight?: number; readonly char_backoff_weight?: number; readonly includeEos?: boolean; readonly include_eos?: boolean;
}
export interface KnRescoredHypothesis extends RescoredHypothesis { readonly oov_count: number; }
export type EarLanguageModel = CompactBigramLM | ModifiedKneserNeyLM;

const KN_BN_MATRAS = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7");
const KN_BN_HASANTA = "\u09cd";
const KN_BN_SIGNS = new Set("\u0981\u0982\u0983");

export const normalizeKnText = (text: string): string => normalizeTranscriptNfc(text);
export const tokenizeKnText = (text: string): string[] => normalizeKnText(text).toLowerCase().match(LM_TOKEN_RE) ?? [];

export function banglaOrthographyPenaltyPerChar(word: string): number {
  const chars = Array.from(String(word ?? ""));
  const n = chars.length;
  if (n === 0) return -4.0;
  let violations = 0.0;
  if (KN_BN_MATRAS.has(chars[0]) || chars[0] === KN_BN_HASANTA || KN_BN_SIGNS.has(chars[0])) violations += 1.5;
  if (chars[n - 1] === KN_BN_HASANTA) violations += 1.0;
  for (let i = 0; i < n - 1; i += 1) {
    const [p, c] = [chars[i], chars[i + 1]];
    if (p === KN_BN_HASANTA && c === KN_BN_HASANTA) violations += 2.5;
    else if ((KN_BN_MATRAS.has(p) && (c === KN_BN_HASANTA || KN_BN_MATRAS.has(c))) || (p === KN_BN_HASANTA && KN_BN_MATRAS.has(c))) violations += 2.0;
    else if (KN_BN_SIGNS.has(p) && c === KN_BN_HASANTA) violations += 1.5;
  }
  return violations <= 0.0 ? 0.0 : -Math.min(6.0, (2.2 * violations) / Math.max(n, 1));
}

export class Char4GramBackoffLM {
  public readonly unigrams: Map<string, number>;
  public readonly n2: Map<string, Map<string, number>>;
  public readonly n3: Map<string, Map<string, number>>;
  public readonly n4: Map<string, Map<string, number>>;
  public readonly bo2: Map<string, number>;
  public readonly bo3: Map<string, number>;
  public readonly bo4: Map<string, number>;
  public readonly unkCharLogp: number;
  public readonly refAvgLogp: number;

  constructor({ unigrams = null, n2 = null, n3 = null, n4 = null, bo2 = null, bo3 = null, bo4 = null, unkCharLogp = -7.5, refAvgLogp = -2.2 }: Char4GramBackoffLMOptions = {}) {
    this.unigrams = toFloatMap(unigrams);
    this.n2 = toNestedFloatMap(n2);
    this.n3 = toNestedFloatMap(n3);
    this.n4 = toNestedFloatMap(n4);
    this.bo2 = toFloatMap(bo2);
    this.bo3 = toFloatMap(bo3);
    this.bo4 = toFloatMap(bo4);
    this.unkCharLogp = Number(unkCharLogp);
    this.refAvgLogp = Number(refAvgLogp);
  }

  get numEntries(): number {
    let n = this.unigrams.size;
    for (const map of [this.n2, this.n3, this.n4]) for (const m of map.values()) n += m.size;
    return n;
  }

  static fromDict(data: Char4GramBackoffLMJson | null | undefined): Char4GramBackoffLM {
    const d = data ?? {};
    return new Char4GramBackoffLM({ unigrams: d.u, n2: d.n2, n3: d.n3, n4: d.n4, bo2: d.bo2, bo3: d.bo3, bo4: d.bo4, unkCharLogp: d.unk ?? -7.5, refAvgLogp: d.ref ?? -2.2 });
  }

  charLogProb(ch: string, ctx = ""): number {
    let c = Array.from(String(ctx ?? ""));
    if (c.length >= 3) {
      c = c.slice(c.length - 3);
      const k3 = c.join("");
      const row4 = this.n4.get(k3);
      if (row4 !== undefined) return row4.get(ch) ?? Math.min(0.0, (this.bo4.get(k3) ?? 0.0) + this.charLogProb(ch, c.slice(1).join("")));
      c = c.slice(1);
    }
    if (c.length === 2) {
      const k2 = c.join("");
      const row3 = this.n3.get(k2);
      if (row3 !== undefined) return row3.get(ch) ?? Math.min(0.0, (this.bo3.get(k2) ?? 0.0) + this.charLogProb(ch, c.slice(1).join("")));
      c = c.slice(1);
    }
    if (c.length === 1) {
      const row2 = this.n2.get(c[0]);
      if (row2 !== undefined) return row2.get(ch) ?? Math.min(0.0, (this.bo2.get(c[0]) ?? 0.0) + (this.unigrams.get(ch) ?? this.unkCharLogp));
    }
    return this.unigrams.get(ch) ?? this.unkCharLogp;
  }

  avgWordCharLogProb(word: string, maxOrder: number | { readonly maxOrder?: number; readonly max_order?: number } = 4): number {
    const order = typeof maxOrder === "object" && maxOrder !== null ? Number(maxOrder.maxOrder ?? maxOrder.max_order ?? 4) : Number(maxOrder);
    const w = normalizeKnText(word).toLowerCase();
    const wChars = Array.from(w);
    if (wChars.length === 0) return this.unkCharLogp;
    const padded = [CHAR_BOS, CHAR_BOS, CHAR_BOS, ...wChars, CHAR_EOS];
    let total = 0.0;
    const nSteps = wChars.length + 1;
    const ctxLen = Math.max(0, Math.min(Math.trunc(order) - 1, 3));
    for (let idx = 3; idx < 3 + nSteps; idx += 1) total += this.charLogProb(padded[idx], ctxLen > 0 ? padded.slice(idx - ctxLen, idx).join("") : "");
    return total / nSteps + banglaOrthographyPenaltyPerChar(w);
  }
}

export class ModifiedKneserNeyLM {
  public readonly unigrams: Map<string, number>;
  public readonly bigrams: Map<string, Map<string, number>>;
  public readonly backoff2: Map<string, number>;
  public readonly trigrams: Map<string, Map<string, Map<string, number>>>;
  public readonly backoff3: Map<string, Map<string, number>>;
  public readonly charLm: Char4GramBackoffLM;
  public readonly unkLogp: number;
  public readonly tailUniLogp: number;
  public readonly oovCeilLogp: number;
  public readonly charSlope: number;
  public readonly defaultCharBackoffWeight: number;
  public readonly discounts2: readonly [number, number, number];
  public readonly discounts3: readonly [number, number, number];
  public readonly meta: Record<string, unknown>;

  constructor({
    unigrams = null, bigrams = null, backoff2 = null, trigrams = null, backoff3 = null, charLm = null,
    unkLogp = -11.5, tailUniLogp = -9.5, oovCeilLogp = -7.0, charSlope = 2.5,
    defaultCharBackoffWeight = DEFAULT_CHAR_BACKOFF_WEIGHT, discounts2 = [0.5, 1.0, 1.5], discounts3 = [0.5, 1.0, 1.5], meta = null,
  }: ModifiedKneserNeyLMOptions = {}) {
    this.unigrams = toFloatMap(unigrams);
    this.bigrams = toNestedFloatMap(bigrams);
    this.backoff2 = toFloatMap(backoff2);
    this.trigrams = new Map();
    if (trigrams instanceof Map) for (const [u, byV] of trigrams.entries()) this.trigrams.set(String(u), toNestedFloatMap(byV));
    this.backoff3 = toNestedFloatMap(backoff3);
    this.charLm = charLm instanceof Char4GramBackoffLM ? charLm : Char4GramBackoffLM.fromDict(charLm);
    this.unkLogp = Number(unkLogp); this.tailUniLogp = Number(tailUniLogp); this.oovCeilLogp = Number(oovCeilLogp);
    this.charSlope = Number(charSlope); this.defaultCharBackoffWeight = Number(defaultCharBackoffWeight);
    this.discounts2 = [Number(discounts2[0]), Number(discounts2[1]), Number(discounts2[2])] as const;
    this.discounts3 = [Number(discounts3[0]), Number(discounts3[1]), Number(discounts3[2])] as const;
    this.meta = meta ? { ...meta } : {};
  }

  get vocabSize(): number { return this.unigrams.size; }
  get bigramCount(): number { let n = 0; for (const m of this.bigrams.values()) n += m.size; return n; }
  get trigramCount(): number { let n = 0; for (const byV of this.trigrams.values()) for (const m of byV.values()) n += m.size; return n; }
  get charNgramCount(): number { return this.charLm.numEntries; }

  static fromDict(data: ModifiedKneserNeyLMJson | null | undefined): ModifiedKneserNeyLM {
    const d = data ?? {};
    const vocab = (d.v ?? []).map((w) => String(w));
    const idxWord = (k: number): string => vocab[Math.trunc(Number(k))];
    const pairsToMap = (pairs: readonly KnIndexedPair[] | undefined): Map<string, number> => {
      const m = new Map<string, number>();
      for (const p of pairs ?? []) m.set(idxWord(p[0]), Number(p[1]));
      return m;
    };
    const unigrams = pairsToMap(d.u);
    const bigrams = new Map<string, Map<string, number>>();
    const backoff2 = new Map<string, number>();
    for (const [vi, pairs, bo] of d.b ?? []) { const v = idxWord(vi); bigrams.set(v, pairsToMap(pairs)); backoff2.set(v, Number(bo)); }
    const trigrams = new Map<string, Map<string, Map<string, number>>>();
    const backoff3 = new Map<string, Map<string, number>>();
    for (const [ui, vi, pairs, bo] of d.t ?? []) {
      const [u, v] = [idxWord(ui), idxWord(vi)];
      let byV = trigrams.get(u); if (!byV) { byV = new Map(); trigrams.set(u, byV); }
      byV.set(v, pairsToMap(pairs));
      let boByV = backoff3.get(u); if (!boByV) { boByV = new Map(); backoff3.set(u, boByV); }
      boByV.set(v, Number(bo));
    }
    return new ModifiedKneserNeyLM({
      unigrams, bigrams, backoff2, trigrams, backoff3, charLm: Char4GramBackoffLM.fromDict(d.c),
      unkLogp: d.unk ?? -11.5, tailUniLogp: d.tail ?? -9.5, oovCeilLogp: d.ceil ?? -7.0, charSlope: d.slope ?? 2.5,
      defaultCharBackoffWeight: d.cw ?? DEFAULT_CHAR_BACKOFF_WEIGHT, discounts2: d.d2 ?? [0.5, 1.0, 1.5], discounts3: d.d3 ?? [0.5, 1.0, 1.5], meta: d.meta ?? {},
    });
  }
  static fromJSON(raw: string | ModifiedKneserNeyLMJson): ModifiedKneserNeyLM {
    return ModifiedKneserNeyLM.fromDict(typeof raw === "string" ? (JSON.parse(raw) as ModifiedKneserNeyLMJson) : raw);
  }

  oovLogProb(word: string, charBackoffWeight: number | null | { readonly charBackoffWeight?: number | null; readonly char_backoff_weight?: number | null } = null): number {
    const rawCw = typeof charBackoffWeight === "object" && charBackoffWeight !== null ? (charBackoffWeight.charBackoffWeight ?? charBackoffWeight.char_backoff_weight ?? null) : charBackoffWeight;
    const cw = rawCw === null || rawCw === undefined ? this.defaultCharBackoffWeight : Math.max(0.0, Number(rawCw));
    if (cw <= 0.0 || this.charLm.numEntries === 0) return this.unkLogp;
    const alpha = Math.min(cw, 1.0);
    const lp = (1.0 - alpha) * this.unkLogp + alpha * this.tailUniLogp + cw * this.charSlope * (this.charLm.avgWordCharLogProb(word) - this.charLm.refAvgLogp);
    return Math.max(this.unkLogp - 8.0, Math.min(Math.min(this.oovCeilLogp, -0.5), lp));
  }

  unigramLogProb(word: string, cw: number | null = null): number { return this.unigrams.get(word) ?? this.oovLogProb(word, cw); }

  bigramLogProb(word: string, prev: string | null = null, cw: number | null = null): number {
    if (prev === null || prev === undefined) return this.unigramLogProb(word, cw);
    const row = this.bigrams.get(prev);
    if (row !== undefined) return row.get(word) ?? Math.min(0.0, (this.backoff2.get(prev) ?? 0.0) + this.unigramLogProb(word, cw));
    return this.unigramLogProb(word, cw);
  }

  wordLogProb(word: string, prev: string | null = null, prev2: string | null = null, cw: number | null = null): number {
    if (prev2 !== null && prev2 !== undefined && prev !== null && prev !== undefined) {
      const row3 = this.trigrams.get(prev2)?.get(prev);
      if (row3 !== undefined) return row3.get(word) ?? Math.min(0.0, (this.backoff3.get(prev2)?.get(prev) ?? 0.0) + this.bigramLogProb(word, prev, cw));
    }
    return this.bigramLogProb(word, prev, cw);
  }

  scoreWords(words: readonly string[] | null | undefined, includeEos: boolean | KnScoreOptions = true, charBackoffWeight: number | null = null): number {
    const useEos = typeof includeEos === "object" && includeEos !== null ? (includeEos.includeEos ?? includeEos.include_eos) !== false : Boolean(includeEos);
    const cw = typeof includeEos === "object" && includeEos !== null ? (includeEos.charBackoffWeight ?? includeEos.char_backoff_weight ?? null) : charBackoffWeight;
    if (!words || words.length === 0) return 0.0;
    let [total, p2, p1] = [0.0, BOS as string, BOS as string];
    for (const w of words) { total += this.wordLogProb(w, p1, p2, cw); p2 = p1; p1 = w; }
    return useEos ? total + this.wordLogProb(EOS, p1, p2, cw) : total;
  }

  score(text: string, includeEos: boolean | KnScoreOptions = true, charBackoffWeight: number | null = null): number {
    return this.scoreWords(tokenizeKnText(text), includeEos, charBackoffWeight);
  }

  countOovWords(words: readonly string[] | null | undefined): number {
    let n = 0; for (const w of words ?? []) if (!this.unigrams.has(w)) n += 1; return n;
  }
}

export function rescoreCtcNbestWithKnLm(
  nbestHyps: readonly BeamHypothesis[] | null | undefined,
  lm: Pick<ModifiedKneserNeyLM, "scoreWords" | "countOovWords"> | null | undefined,
  lmWeight: number | KnRescoreOptions = DEFAULT_KN3_LM_WEIGHT,
  wordBonus: number = DEFAULT_KN3_WORD_BONUS,
  charBackoffWeight: number = DEFAULT_CHAR_BACKOFF_WEIGHT,
  includeEos: boolean | { readonly includeEos?: boolean; readonly include_eos?: boolean } = true
): KnRescoredHypothesis[] {
  let [lw, wb, cw, useEos] = [Number(DEFAULT_KN3_LM_WEIGHT), Number(DEFAULT_KN3_WORD_BONUS), Number(DEFAULT_CHAR_BACKOFF_WEIGHT), true];
  if (typeof lmWeight === "object" && lmWeight !== null) {
    lw = Number(lmWeight.lmWeight ?? lmWeight.lm_weight ?? DEFAULT_KN3_LM_WEIGHT);
    wb = Number(lmWeight.wordBonus ?? lmWeight.word_bonus ?? DEFAULT_KN3_WORD_BONUS);
    cw = Number(lmWeight.charBackoffWeight ?? lmWeight.char_backoff_weight ?? DEFAULT_CHAR_BACKOFF_WEIGHT);
    useEos = (lmWeight.includeEos ?? lmWeight.include_eos) !== false;
  } else {
    lw = Number(lmWeight); wb = Number(wordBonus); cw = Number(charBackoffWeight);
    useEos = typeof includeEos === "object" && includeEos !== null ? (includeEos.includeEos ?? includeEos.include_eos) !== false : Boolean(includeEos);
  }
  const ranked: KnRescoredHypothesis[] = [];
  for (const [text, ac] of mergeHypotheses(nbestHyps, normalizeKnText, true).entries()) {
    const toks = tokenizeKnText(text);
    const lp = lm && toks.length > 0 ? lm.scoreWords(toks, useEos, cw) : 0.0;
    const oovCount = lm && toks.length > 0 && typeof lm.countOovWords === "function" ? lm.countOovWords(toks) : 0;
    ranked.push({ text, score: ac + (lm ? lw * lp : 0.0) + wb * toks.length, acoustic_score: ac, lm_score: lp, word_count: toks.length, oov_count: oovCount });
  }
  return sortRanked(ranked);
}

interface DecompressionStreamLike {
  readonly writable: { getWriter(): { write(chunk: Uint8Array): Promise<void>; close(): Promise<void> } };
  readonly readable: { getReader(): { read(): Promise<{ value?: Uint8Array; done: boolean }> } };
}

async function gunzipLmBytes(u8: Uint8Array): Promise<Uint8Array> {
  const slice = new Uint8Array(u8.buffer, u8.byteOffset, u8.byteLength);
  const dsCtor = (globalThis as unknown as { DecompressionStream?: new (format: string) => DecompressionStreamLike }).DecompressionStream;
  if (typeof dsCtor === "function") {
    const ds = new dsCtor("gzip");
    const writeAll = async (): Promise<void> => { const w = ds.writable.getWriter(); await w.write(slice); await w.close(); };
    const readAll = async (): Promise<Uint8Array> => {
      const r = ds.readable.getReader();
      const chunks: Uint8Array[] = [];
      let total = 0;
      for (;;) { const { value, done } = await r.read(); if (done) break; if (value) { chunks.push(value); total += value.byteLength; } }
      const out = new Uint8Array(total);
      for (let off = 0, i = 0; i < chunks.length; i += 1) { out.set(chunks[i], off); off += chunks[i].byteLength; }
      return out;
    };
    const [, out] = await Promise.all([writeAll(), readAll()]);
    return out;
  }
  const zlibMod = (await import("node:zlib")) as { gunzipSync(buf: Uint8Array): Uint8Array };
  const out = zlibMod.gunzipSync(slice);
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

export async function loadEarLmFromBytes(bytes: ArrayBuffer | ArrayBufferView): Promise<EarLanguageModel> {
  let u8: Uint8Array;
  if (bytes instanceof Uint8Array) u8 = bytes;
  else if (bytes instanceof ArrayBuffer) u8 = new Uint8Array(bytes);
  else if (ArrayBuffer.isView(bytes)) u8 = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  else throw new TypeError("loadEarLmFromBytes expects ArrayBuffer or ArrayBufferView bytes");
  const rawBytes = u8.byteLength >= 2 && u8[0] === 0x1f && u8[1] === 0x8b ? await gunzipLmBytes(u8) : u8;
  const raw = JSON.parse(new TextDecoder("utf-8").decode(rawBytes)) as Record<string, unknown> | null;
  if (raw && (raw.schema_version === 2 || Array.isArray(raw.v))) return ModifiedKneserNeyLM.fromDict(raw as unknown as ModifiedKneserNeyLMJson);
  return CompactBigramLM.fromDict((raw ?? {}) as unknown as CompactBigramLMJson);
}

/** Load and auto-decode a local .json.gz (ModifiedKneserNeyLM) or .json (CompactBigramLM) file in Node.js. */
export async function loadEarLmFile(filePath: string | URL): Promise<EarLanguageModel> {
  const fsPromises = (await import("node:fs/promises")) as { readFile(p: string | URL): Promise<Uint8Array> };
  return loadEarLmFromBytes(await fsPromises.readFile(filePath));
}

// --- Zero-dependency typed ShobdoHttpClient ---
export interface ShobdoHttpClientOptions { readonly baseUrl?: string; readonly fetchFn?: typeof fetch; readonly headers?: Readonly<Record<string, string>>; readonly apiKey?: string; readonly timeoutMs?: number; }
export interface V1HealthResponse { readonly status: string; readonly version: string; readonly schema_version: string; readonly uptime_s: number; readonly models_dir: string; readonly loaded_modalities: readonly ModalityFamily[]; readonly available_artifacts: number; readonly total_shipped_artifacts: number; readonly loopback_only: boolean; }
export interface ModelArtifact { readonly id: string; readonly object: "model_artifact"; readonly owned_by: string; readonly family: ModalityFamily; readonly variant: string; readonly file: string; readonly sha256: string; readonly bytes: number; readonly expected_bytes: number; readonly on_disk: boolean; readonly under_30mb: boolean; readonly conv_integer_nodes: number; readonly matmul_nbits_nodes: number; readonly ready: boolean; }
export interface ModelEntry { readonly id: string; readonly object: "model"; readonly owned_by: string; readonly family: ModalityFamily; readonly variant: string; readonly file: string | null; readonly sha256: string; readonly bytes: number; readonly total_bytes: number; readonly ready: boolean; readonly on_disk: boolean; readonly under_30mb: boolean; readonly conv_integer_nodes: number; readonly matmul_nbits_nodes: number; readonly artifacts: readonly ModelArtifact[]; }
export interface ModelsListResponse { readonly object: "list"; readonly release_tag: string; readonly models_dir: string; readonly max_file_bytes: number; readonly data: readonly ModelEntry[]; readonly artifacts: readonly ModelArtifact[]; }
export interface LatencyStats { readonly count: number; readonly mean: number; readonly min: number; readonly max: number; readonly p50: number; readonly p95: number; readonly p99: number; }
export interface EndpointMetrics { readonly requests: number; readonly errors: number; readonly status_codes: Readonly<Record<string, number>>; readonly latency_sum_ms: number; readonly latency_ms: LatencyStats; }
export interface MetricsSnapshot { readonly status: string; readonly version: string; readonly schema_version: string; readonly uptime_s: number; readonly ring_size: number; readonly total_requests: number; readonly total_errors: number; readonly endpoints: Readonly<Record<string, EndpointMetrics>>; }
export interface OpenApiSpec { readonly openapi: string; readonly jsonSchemaDialect?: string; readonly info: Readonly<Record<string, unknown>>; readonly paths: Readonly<Record<string, unknown>>; readonly components?: Readonly<Record<string, unknown>>; readonly [key: string]: unknown; }
export interface SpeechRequest { readonly input: string; readonly model?: string; readonly voice?: string; readonly speed?: number; readonly pitch_shift?: number; readonly pitch_range?: number; readonly response_format?: "wav"; }
export type TranscriptionResponseFormat = "json" | "text" | "verbose_json";
export interface TranscriptionRequest { readonly file: Uint8Array | ArrayBuffer; readonly filename?: string; readonly contentType?: string; readonly model?: string; readonly language?: string; readonly response_format?: TranscriptionResponseFormat; readonly nbest_lm?: boolean; readonly lm_weight?: number; readonly word_bonus?: number; readonly beam_size?: number; readonly sample_rate?: number; readonly temperature?: number; readonly prompt?: string; readonly boundary?: string; }
export interface TranscriptionNBestHypothesis { readonly text: string; readonly acoustic_score?: number; readonly lm_score?: number; readonly word_count?: number; readonly total_score?: number; readonly [key: string]: unknown; }
export interface TranscriptionResponse { readonly text: string; readonly language: string; readonly model?: string; readonly nbest_lm?: boolean; readonly lm_rescored?: boolean; }
export interface TranscriptionVerboseResponse { readonly task: "transcribe"; readonly language: string; readonly duration: number; readonly text: string; readonly model: string; readonly audio_bytes: number; readonly lm_rescored: boolean; readonly segments: readonly Readonly<Record<string, unknown>>[]; readonly filename?: string; readonly nbest_lm?: boolean; readonly lm_weight?: number; readonly word_bonus?: number; readonly beam_size?: number; readonly nbest?: readonly TranscriptionNBestHypothesis[]; }
export interface SenseRequest { readonly text: string; readonly mode?: string; readonly beam_size?: number; readonly max_new_tokens?: number; }
export interface SenseResponse { readonly output: string; readonly mode: string; }
export interface OcrBinaryRequest { readonly image: Uint8Array | ArrayBuffer; readonly contentType?: string; }
export interface OcrBase64Request { readonly image_b64: string; }
export type OcrRequest = OcrBinaryRequest | OcrBase64Request;
export interface OcrLine { readonly text: string; readonly conf?: number; readonly box?: readonly [number, number, number, number]; readonly [key: string]: unknown; }
export interface OcrResponse { readonly lines: readonly OcrLine[]; readonly text: string; }
export interface PipelineRepairDecision { readonly accepted?: boolean; readonly applied?: boolean; readonly bypassed?: boolean; readonly reason?: string; readonly mode?: string | null; readonly confidence?: number | null; readonly [key: string]: unknown; }
export interface SpeechToSpeechRequest { readonly audio?: Uint8Array | ArrayBuffer; readonly audio_b64?: string; readonly sample_rate?: number; readonly sense_mode?: string | null; readonly voice?: string; readonly speed?: number; readonly use_repair_guard?: boolean; readonly response_format?: "json" | "wav"; }
export interface SpeechToSpeechResponse { readonly ear_text: string; readonly sense_text: string; readonly sample_rate: number; readonly audio_wav_b64: string; readonly audio_bytes: number; readonly sense_loaded: boolean; readonly repair_decision?: PipelineRepairDecision; }
export interface OcrToSpeechRequest { readonly image?: Uint8Array | ArrayBuffer; readonly image_b64?: string; readonly sense_mode?: string | null; readonly conf_threshold?: number; readonly voice?: string; readonly speed?: number; readonly force_sense?: boolean; readonly use_repair_guard?: boolean; readonly response_format?: "json" | "wav"; }
export interface OcrToSpeechResponse { readonly lines: readonly OcrLine[]; readonly raw_text: string; readonly text: string; readonly sample_rate: number; readonly audio_wav_b64: string; readonly audio_bytes: number; readonly sense_loaded: boolean; readonly repair_decisions?: readonly PipelineRepairDecision[]; readonly repair_decision?: PipelineRepairDecision; }

export const VIBE_ONNX_FILE = "shobdo-vibe-v1-int8.onnx" as const;
export const VIBE_META_FILE = "shobdo-vibe-meta.json" as const;
export const RANK_ONNX_FILE = "shobdo-rank-v1-int8.onnx" as const;
export const RANK_META_FILE = "shobdo-rank-meta.json" as const;
export const VIBE_SENTIMENT_LABELS = Object.freeze(["negative", "neutral", "positive"] as const);
export const VIBE_EMOTION_LABELS = Object.freeze(["neutral", "joy", "anger", "sadness", "fear", "surprise", "disgust"] as const);
export const VIBE_REGISTER_LABELS = Object.freeze(["cholit", "sadhu", "banglish", "regional_dialect"] as const);
export const VIBE_URGENCY_LABELS = Object.freeze(["low", "medium", "high"] as const);

export type VibeSentimentLabel = (typeof VIBE_SENTIMENT_LABELS)[number];
export type VibeEmotionLabel = (typeof VIBE_EMOTION_LABELS)[number];
export type VibeRegisterLabel = (typeof VIBE_REGISTER_LABELS)[number];
export type VibeUrgencyLabel = (typeof VIBE_URGENCY_LABELS)[number];
export interface VibeAnalyzeSingleRequest { readonly text: string; }
export interface VibeAnalyzeBatchRequest { readonly texts: readonly string[]; }
export type VibeAnalyzeRequest = VibeAnalyzeSingleRequest | VibeAnalyzeBatchRequest;
export interface VibeAnalyzeResult {
  readonly sentiment: VibeSentimentLabel; readonly sentiment_probs: Readonly<Record<string, number>>;
  readonly emotion: VibeEmotionLabel; readonly emotion_probs: Readonly<Record<string, number>>;
  readonly register: VibeRegisterLabel; readonly register_probs: Readonly<Record<string, number>>;
  readonly urgency: number; readonly urgency_label: VibeUrgencyLabel;
  readonly pooled_dim: number; readonly latency_ms: number; readonly fallback_mode: boolean; readonly model?: string;
}
export interface VibeAnalyzeBatchResponse { readonly object: "list"; readonly model: string; readonly fallback_mode: boolean; readonly results: readonly VibeAnalyzeResult[]; }
export interface RankRerankRequest { readonly query: string; readonly docs: readonly string[]; readonly top_k?: number; }
export interface RankRerankItem { readonly index: number; readonly doc: string; readonly score: number; readonly prob: number; }
export interface RankRerankResponse { readonly object: "list"; readonly model: string; readonly query: string; readonly top_k: number; readonly fallback_mode: boolean; readonly results: readonly RankRerankItem[]; }
export interface CallCenterAuditRequest { readonly audio?: Uint8Array | ArrayBuffer; readonly audio_b64?: string; readonly sample_rate?: number; readonly max_speakers?: number; }
export interface CallCenterAuditTurn { readonly speaker: string; readonly start_s: number; readonly end_s: number; readonly text: string; readonly vibe: VibeAnalyzeResult; readonly guard: Readonly<Record<string, unknown>>; }
export interface CallCenterAuditResponse {
  readonly object?: string; readonly pipeline: "call_center_audit"; readonly sample_rate: number; readonly duration_s: number;
  readonly num_speakers: number; readonly speakers: readonly string[]; readonly turns: readonly CallCenterAuditTurn[];
  readonly transcript: string; readonly redacted_transcript: string; readonly vibe: VibeAnalyzeResult;
  readonly guard: Readonly<Record<string, unknown>>; readonly pii_count: number; readonly max_urgency: number;
  readonly escalation_recommended: boolean; readonly ear_loaded?: boolean; readonly latency_ms: number;
}
export interface MultipartField { readonly name: string; readonly value: string | Uint8Array | ArrayBuffer; readonly filename?: string; readonly contentType?: string; }
export interface BuiltMultipartBody { readonly contentType: string; readonly boundary: string; readonly body: Uint8Array; }

export class ShobdoHttpError extends Error {
  public readonly status: number;
  public readonly endpoint: string;
  public readonly bodyText: string;
  public readonly errorDetail: string;
  public readonly missingEngines?: readonly string[];
  constructor(status: number, endpoint: string, errorDetail: string, bodyText = "", missingEngines?: readonly string[]) {
    super(`Shobdo HTTP ${status} on ${endpoint}: ${errorDetail}`);
    this.name = "ShobdoHttpError"; this.status = status; this.endpoint = endpoint; this.bodyText = bodyText; this.errorDetail = errorDetail;
    if (missingEngines !== undefined) this.missingEngines = missingEngines;
  }
}

const B64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const UTF8_ENCODER = new TextEncoder();
let multipartCounter = 0;

const toUint8ArrayView = (input: Uint8Array | ArrayBuffer): Uint8Array => (input instanceof Uint8Array ? input : new Uint8Array(input));

function bytesToBase64(bytes: Uint8Array): string {
  const len = bytes.byteLength;
  if (len === 0) return "";
  const chunks: string[] = [];
  for (let i = 0; i < len; i += 3) {
    const [hasB1, hasB2] = [i + 1 < len, i + 2 < len];
    const t = (bytes[i] << 16) | ((hasB1 ? bytes[i + 1] : 0) << 8) | (hasB2 ? bytes[i + 2] : 0);
    chunks.push(B64_ALPHABET[(t >>> 18) & 0x3f] + B64_ALPHABET[(t >>> 12) & 0x3f] + (hasB1 ? B64_ALPHABET[(t >>> 6) & 0x3f] : "=") + (hasB2 ? B64_ALPHABET[t & 0x3f] : "="));
  }
  return chunks.join("");
}

function bytesContainSubsequence(haystack: Uint8Array, needle: Uint8Array): boolean {
  if (needle.byteLength === 0 || needle.byteLength > haystack.byteLength) return false;
  outer: for (let i = 0; i <= haystack.byteLength - needle.byteLength; i += 1) {
    for (let j = 0; j < needle.byteLength; j += 1) if (haystack[i + j] !== needle[j]) continue outer;
    return true;
  }
  return false;
}

const escapeQuotedHeaderParam = (v: string, label: string): string => {
  if (/[\r\n\0]/.test(v)) throw new RangeError(`Invalid control character in multipart ${label}`);
  return v.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
};
const sanitizeHeaderValue = (v: string, label: string): string => {
  const t = v.trim();
  if (!t || /[\r\n\0]/.test(t)) throw new RangeError(`Invalid multipart ${label} header value`);
  return t;
};

function validateBoundary(boundary: string): string {
  if (!boundary || boundary.length > 200 || boundary.endsWith(" ")) throw new RangeError(`Invalid multipart boundary length or trailing space: ${JSON.stringify(boundary)}`);
  for (let i = 0; i < boundary.length; i += 1) {
    const code = boundary.charCodeAt(i);
    if (code < 0x21 || code > 0x7e || boundary[i] === '"' || boundary[i] === ";") throw new RangeError(`Invalid multipart boundary character in ${JSON.stringify(boundary)}`);
  }
  return boundary;
}

function generateMultipartBoundary(payloads: readonly Uint8Array[]): string {
  for (let attempt = 0; attempt < 8; attempt += 1) {
    let token = "";
    if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
      token = Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, "0")).join("");
    } else {
      multipartCounter += 1;
      token = `${Date.now().toString(16)}${multipartCounter.toString(16).padStart(8, "0")}`;
    }
    const candidate = `----ShobdoBoundary${token}`;
    const needle = UTF8_ENCODER.encode(candidate);
    if (!payloads.some((p) => bytesContainSubsequence(p, needle))) return candidate;
  }
  throw new Error("Failed to generate collision-free multipart boundary");
}

export function buildMultipartFormData(fields: readonly MultipartField[], boundary?: string): BuiltMultipartBody {
  const encodedValues = fields.map((f) => (typeof f.value === "string" ? UTF8_ENCODER.encode(f.value) : toUint8ArrayView(f.value)));
  const resolvedBoundary = boundary !== undefined ? validateBoundary(boundary) : generateMultipartBoundary(encodedValues);
  const chunks: Uint8Array[] = [];
  const crlf = UTF8_ENCODER.encode("\r\n");
  for (let i = 0; i < fields.length; i += 1) {
    const field = fields[i];
    if (!field.name || !field.name.trim()) throw new RangeError("Multipart field 'name' must be a non-empty string");
    let hdr = `--${resolvedBoundary}\r\nContent-Disposition: form-data; name="${escapeQuotedHeaderParam(field.name, "name")}"`;
    if (field.filename !== undefined) hdr += `; filename="${escapeQuotedHeaderParam(field.filename, "filename")}"`;
    hdr += "\r\n";
    if (field.contentType !== undefined) hdr += `Content-Type: ${sanitizeHeaderValue(field.contentType, "Content-Type")}\r\n`;
    chunks.push(UTF8_ENCODER.encode(`${hdr}\r\n`), encodedValues[i], crlf);
  }
  chunks.push(UTF8_ENCODER.encode(`--${resolvedBoundary}--\r\n`));
  const body = new Uint8Array(chunks.reduce((s, c) => s + c.byteLength, 0));
  for (let off = 0, i = 0; i < chunks.length; i += 1) { body.set(chunks[i], off); off += chunks[i].byteLength; }
  return { contentType: `multipart/form-data; boundary=${resolvedBoundary}`, boundary: resolvedBoundary, body };
}

function pickDefined(src: object, keys: readonly string[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  const rec = src as Record<string, unknown>;
  for (const k of keys) if (rec[k] !== undefined) out[k] = rec[k];
  return out;
}

export class ShobdoHttpClient {
  public readonly baseUrl: string;
  private readonly fetchFn?: typeof fetch;
  private readonly defaultHeaders: Readonly<Record<string, string>>;
  private readonly apiKey?: string;
  private readonly timeoutMs?: number;

  constructor(options: ShobdoHttpClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8080").replace(/\/+$/, "");
    this.fetchFn = options.fetchFn;
    this.defaultHeaders = Object.freeze({ ...(options.headers ?? {}) });
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs;
  }

  private async request(endpoint: string, init: { readonly method: "GET" | "POST"; readonly headers?: Readonly<Record<string, string>>; readonly body?: string | Uint8Array }): Promise<Response> {
    const fetchImpl = this.fetchFn ?? globalThis.fetch;
    if (typeof fetchImpl !== "function") throw new Error("Fetch API is unavailable; pass options.fetchFn to ShobdoHttpClient");
    const headers: Record<string, string> = { ...this.defaultHeaders };
    if (this.apiKey && !Object.keys(headers).some((k) => k.toLowerCase() === "authorization")) headers["Authorization"] = `Bearer ${this.apiKey}`;
    if (init.headers) Object.assign(headers, init.headers);
    let controller: AbortController | undefined;
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (this.timeoutMs !== undefined && this.timeoutMs > 0 && typeof AbortController !== "undefined") {
      controller = new AbortController();
      timer = setTimeout(() => controller?.abort(), this.timeoutMs);
    }
    try {
      const reqInit: RequestInit = {
        method: init.method, headers,
        ...(init.body !== undefined ? { body: typeof init.body === "string" ? init.body : new Uint8Array(init.body) } : {}),
        ...(controller ? { signal: controller.signal } : {}),
      };
      const res = await fetchImpl(`${this.baseUrl}${endpoint}`, reqInit);
      if (!res.ok) {
        let bodyText = "";
        try { bodyText = await res.text(); } catch { bodyText = ""; }
        let detail = bodyText.trim() || res.statusText || "Request failed";
        let missingEngines: string[] | undefined;
        if (bodyText) {
          try {
            const p = JSON.parse(bodyText) as Record<string, unknown>;
            if (isRec(p) && typeof p.error === "string") detail = p.error;
            if (isRec(p) && Array.isArray(p.missing_engines)) missingEngines = p.missing_engines.map(String);
          } catch { /* keep raw bodyText */ }
        }
        throw new ShobdoHttpError(res.status, endpoint, detail, bodyText, missingEngines);
      }
      return res;
    } finally {
      if (timer !== undefined) clearTimeout(timer);
    }
  }

  private async getJson<T>(endpoint: string): Promise<T> { return (await (await this.request(endpoint, { method: "GET" })).json()) as T; }
  private async postJson<T>(endpoint: string, payload: Record<string, unknown>): Promise<T> {
    return (await (await this.request(endpoint, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })).json()) as T;
  }

  health(): Promise<V1HealthResponse> { return this.getJson<V1HealthResponse>("/v1/health"); }
  models(): Promise<ModelsListResponse> { return this.getJson<ModelsListResponse>("/v1/models"); }
  metrics(format?: "json"): Promise<MetricsSnapshot>;
  metrics(format: "prometheus"): Promise<string>;
  metrics(format?: "json" | "prometheus"): Promise<MetricsSnapshot | string>;
  async metrics(format?: "json" | "prometheus"): Promise<MetricsSnapshot | string> {
    return format === "prometheus" ? (await this.request("/v1/metrics?format=prometheus", { method: "GET" })).text() : this.getJson<MetricsSnapshot>("/v1/metrics");
  }
  openapi(): Promise<OpenApiSpec> { return this.getJson<OpenApiSpec>("/v1/openapi.json"); }

  async speech(request: SpeechRequest): Promise<Uint8Array> {
    const input = String(request.input ?? "");
    if (!input.trim()) throw new RangeError("Speech 'input' text must be non-empty");
    if (request.speed !== undefined && (!Number.isFinite(request.speed) || request.speed <= 0)) throw new RangeError(`Speech 'speed' must be a finite number > 0, got ${request.speed}`);
    const payload = { input, ...pickDefined(request, ["model", "voice", "speed", "pitch_shift", "pitch_range", "response_format"]) };
    return new Uint8Array(await (await this.request("/v1/audio/speech", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })).arrayBuffer());
  }

  transcriptions(request: TranscriptionRequest & { readonly response_format: "text" }): Promise<string>;
  transcriptions(request: TranscriptionRequest & { readonly response_format: "verbose_json" }): Promise<TranscriptionVerboseResponse>;
  transcriptions(request: TranscriptionRequest & { readonly response_format?: "json" }): Promise<TranscriptionResponse>;
  transcriptions(request: TranscriptionRequest): Promise<TranscriptionResponse | TranscriptionVerboseResponse | string>;
  async transcriptions(request: TranscriptionRequest): Promise<TranscriptionResponse | TranscriptionVerboseResponse | string> {
    const fileBytes = toUint8ArrayView(request.file);
    if (fileBytes.byteLength === 0) throw new RangeError("Transcription 'file' audio payload must be non-empty");
    if (request.lm_weight !== undefined && !Number.isFinite(request.lm_weight)) throw new RangeError(`Transcription 'lm_weight' must be finite, got ${request.lm_weight}`);
    if (request.word_bonus !== undefined && !Number.isFinite(request.word_bonus)) throw new RangeError(`Transcription 'word_bonus' must be finite, got ${request.word_bonus}`);
    if (request.beam_size !== undefined && (!Number.isInteger(request.beam_size) || request.beam_size < 1)) throw new RangeError(`Transcription 'beam_size' must be a positive integer, got ${request.beam_size}`);
    if (request.sample_rate !== undefined && (!Number.isInteger(request.sample_rate) || request.sample_rate < 1)) throw new RangeError(`Transcription 'sample_rate' must be a positive integer, got ${request.sample_rate}`);
    if (request.temperature !== undefined && (!Number.isFinite(request.temperature) || request.temperature < 0)) throw new RangeError(`Transcription 'temperature' must be finite >= 0, got ${request.temperature}`);
    const fields: MultipartField[] = [{ name: "file", value: fileBytes, filename: request.filename ?? "audio.wav", contentType: request.contentType ?? "audio/wav" }];
    for (const k of ["model", "language", "response_format", "nbest_lm", "lm_weight", "word_bonus", "beam_size", "sample_rate", "temperature", "prompt"] as const) {
      const v = request[k];
      if (v !== undefined) fields.push({ name: k, value: typeof v === "boolean" ? (v ? "true" : "false") : String(v) });
    }
    const mp = buildMultipartFormData(fields, request.boundary);
    const res = await this.request("/v1/audio/transcriptions", { method: "POST", headers: { "Content-Type": mp.contentType }, body: mp.body });
    return request.response_format === "text" ? res.text() : ((await res.json()) as TranscriptionResponse | TranscriptionVerboseResponse);
  }

  sense(request: SenseRequest): Promise<SenseResponse> {
    return this.postJson<SenseResponse>("/v1/sense", { text: request.text, mode: request.mode ?? "<bn>", ...pickDefined(request, ["beam_size", "max_new_tokens"]) });
  }

  async ocr(request: OcrRequest | Uint8Array | ArrayBuffer): Promise<OcrResponse> {
    if (request instanceof Uint8Array || request instanceof ArrayBuffer || "image" in request) {
      const bytes = toUint8ArrayView(request instanceof Uint8Array || request instanceof ArrayBuffer ? request : request.image);
      if (bytes.byteLength === 0) throw new RangeError("OCR image payload must be non-empty");
      const contentType = request instanceof Uint8Array || request instanceof ArrayBuffer ? "application/octet-stream" : (request.contentType ?? "application/octet-stream");
      return (await (await this.request("/v1/ocr", { method: "POST", headers: { "Content-Type": contentType }, body: bytes })).json()) as OcrResponse;
    }
    if (!request.image_b64 || !request.image_b64.trim()) throw new RangeError("OCR 'image_b64' string must be non-empty");
    return this.postJson<OcrResponse>("/v1/ocr", { image_b64: request.image_b64 });
  }

  private async postPipeline<T>(endpoint: string, b64: string | undefined, rawBytes: Uint8Array | ArrayBuffer | undefined, b64Key: string, label: string, payload: Record<string, unknown>, isWav: boolean): Promise<T | Uint8Array> {
    let resolvedB64 = b64;
    if (resolvedB64 === undefined && rawBytes !== undefined) {
      const bytes = toUint8ArrayView(rawBytes);
      if (bytes.byteLength === 0) throw new RangeError(`${label} payload must be non-empty`);
      resolvedB64 = bytesToBase64(bytes);
    }
    if (!resolvedB64 || !resolvedB64.trim()) throw new RangeError(`${label} requires non-empty bytes or '${b64Key}'`);
    const res = await this.request(endpoint, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ [b64Key]: resolvedB64, ...payload }) });
    return isWav ? new Uint8Array(await res.arrayBuffer()) : ((await res.json()) as T);
  }

  speechToSpeech(request: SpeechToSpeechRequest & { readonly response_format: "wav" }): Promise<Uint8Array>;
  speechToSpeech(request: SpeechToSpeechRequest & { readonly response_format?: "json" }): Promise<SpeechToSpeechResponse>;
  speechToSpeech(request: SpeechToSpeechRequest): Promise<SpeechToSpeechResponse | Uint8Array>;
  speechToSpeech(request: SpeechToSpeechRequest): Promise<SpeechToSpeechResponse | Uint8Array> {
    return this.postPipeline<SpeechToSpeechResponse>("/v1/pipeline/speech-to-speech", request.audio_b64, request.audio, "audio_b64", "Speech-to-speech", pickDefined(request, ["sample_rate", "sense_mode", "voice", "speed", "use_repair_guard", "response_format"]), request.response_format === "wav");
  }

  ocrToSpeech(request: OcrToSpeechRequest & { readonly response_format: "wav" }): Promise<Uint8Array>;
  ocrToSpeech(request: OcrToSpeechRequest & { readonly response_format?: "json" }): Promise<OcrToSpeechResponse>;
  ocrToSpeech(request: OcrToSpeechRequest): Promise<OcrToSpeechResponse | Uint8Array>;
  ocrToSpeech(request: OcrToSpeechRequest): Promise<OcrToSpeechResponse | Uint8Array> {
    return this.postPipeline<OcrToSpeechResponse>("/v1/pipeline/ocr-to-speech", request.image_b64, request.image, "image_b64", "OCR-to-speech", pickDefined(request, ["sense_mode", "conf_threshold", "voice", "speed", "force_sense", "use_repair_guard", "response_format"]), request.response_format === "wav");
  }

  private async *postSse(endpoint: string, payload: object): AsyncGenerator<SseEvent, void, void> {
    const res = await this.request(endpoint, { method: "POST", headers: { "Content-Type": "application/json", Accept: "text/event-stream" }, body: JSON.stringify(payload) });
    for (const ev of parseSseText(await res.text())) yield ev;
  }

  async *senseStream(request: { readonly text: string; readonly mode?: string; readonly beam_size?: number; readonly chunk_chars?: number; readonly overlap_chars?: number }): AsyncGenerator<SseEvent, void, void> {
    if (!request.text || !request.text.trim()) throw new RangeError("senseStream requires non-empty 'text'");
    yield* this.postSse("/v1/sense/stream", request);
  }

  async *speechStream(request: { readonly input: string; readonly voice?: string; readonly speed?: number; readonly max_chunk_chars?: number; readonly format?: "wav" | "pcm16" }): AsyncGenerator<SseEvent, void, void> {
    if (!request.input || !request.input.trim()) throw new RangeError("speechStream requires non-empty 'input'");
    yield* this.postSse("/v1/audio/speech/stream", request);
  }

  vibeAnalyze(request: VibeAnalyzeSingleRequest): Promise<VibeAnalyzeResult>;
  vibeAnalyze(request: VibeAnalyzeBatchRequest): Promise<VibeAnalyzeBatchResponse>;
  vibeAnalyze(request: VibeAnalyzeRequest): Promise<VibeAnalyzeResult | VibeAnalyzeBatchResponse>;
  async vibeAnalyze(request: VibeAnalyzeRequest): Promise<VibeAnalyzeResult | VibeAnalyzeBatchResponse> {
    if ("texts" in request) {
      if (!Array.isArray(request.texts) || request.texts.length === 0 || request.texts.some((t) => typeof t !== "string")) {
        throw new RangeError("vibeAnalyze 'texts' must be a non-empty string array");
      }
      return this.postJson<VibeAnalyzeBatchResponse>("/v1/vibe/analyze", { texts: [...request.texts] });
    }
    if (typeof request.text !== "string") throw new RangeError("vibeAnalyze requires a string 'text' field");
    return this.postJson<VibeAnalyzeResult>("/v1/vibe/analyze", { text: request.text });
  }

  async rerank(request: RankRerankRequest): Promise<RankRerankResponse> {
    if (typeof request.query !== "string" || !request.query.trim()) throw new RangeError("rerank requires a non-empty 'query' string");
    if (!Array.isArray(request.docs) || request.docs.length === 0 || request.docs.some((d) => typeof d !== "string")) {
      throw new RangeError("rerank 'docs' must be a non-empty string array");
    }
    if (request.top_k !== undefined && (!Number.isInteger(request.top_k) || request.top_k < 1)) {
      throw new RangeError(`rerank 'top_k' must be a positive integer, got ${request.top_k}`);
    }
    return this.postJson<RankRerankResponse>("/v1/rerank", { query: request.query, docs: [...request.docs], ...pickDefined(request, ["top_k"]) });
  }

  callCenterAudit(request: CallCenterAuditRequest): Promise<CallCenterAuditResponse> {
    return this.postPipeline<CallCenterAuditResponse>("/v1/pipelines/call-audit", request.audio_b64, request.audio, "audio_b64", "Call-center audit", pickDefined(request, ["sample_rate", "max_speakers"]), false) as Promise<CallCenterAuditResponse>;
  }
}

export class ShobdoVibeClient {
  private readonly client: ShobdoHttpClient;
  constructor(optionsOrClient: ShobdoHttpClient | ShobdoHttpClientOptions = {}) {
    this.client = optionsOrClient instanceof ShobdoHttpClient ? optionsOrClient : new ShobdoHttpClient(optionsOrClient);
  }
  analyze(text: string): Promise<VibeAnalyzeResult> { return this.client.vibeAnalyze({ text }); }
  analyzeBatch(texts: readonly string[]): Promise<VibeAnalyzeBatchResponse> { return this.client.vibeAnalyze({ texts }); }
}

export class ShobdoRankClient {
  private readonly client: ShobdoHttpClient;
  constructor(optionsOrClient: ShobdoHttpClient | ShobdoHttpClientOptions = {}) {
    this.client = optionsOrClient instanceof ShobdoHttpClient ? optionsOrClient : new ShobdoHttpClient(optionsOrClient);
  }
  rerank(query: string, docs: readonly string[], topK?: number): Promise<RankRerankResponse> {
    return this.client.rerank(topK !== undefined ? { query, docs, top_k: topK } : { query, docs });
  }
}

export interface SseEvent { readonly event: string; readonly id?: string; readonly data: unknown; }

export function parseSseText(raw: string): SseEvent[] {
  const out: SseEvent[] = [];
  let [eventName, eventId, dataLines]: [string, string | undefined, string[]] = ["message", undefined, []];
  const flush = (): void => {
    if (dataLines.length === 0 && eventId === undefined && eventName === "message") return;
    const joined = dataLines.join("\n");
    let parsed: unknown = joined;
    if (joined) { try { parsed = JSON.parse(joined); } catch { parsed = joined; } }
    out.push(eventId !== undefined ? { event: eventName, id: eventId, data: parsed } : { event: eventName, data: parsed });
    eventName = "message"; eventId = undefined; dataLines = [];
  };
  for (const rawLine of String(raw ?? "").split(/\r?\n/)) {
    if (rawLine === "") { flush(); continue; }
    if (rawLine.startsWith(":")) continue;
    const colonIdx = rawLine.indexOf(":");
    const field = colonIdx >= 0 ? rawLine.slice(0, colonIdx) : rawLine;
    let value = colonIdx >= 0 ? rawLine.slice(colonIdx + 1) : "";
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") eventName = value || "message";
    else if (field === "id") eventId = value;
    else if (field === "data") dataLines.push(value);
  }
  flush();
  return out;
}
