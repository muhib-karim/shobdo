/**
 * @shobdo/node - Node.js local ONNX inference client, fail-closed HTTPS mirror allowlist,
 * manifest v2 4-modality resolver (Voice v2.0, Sense v2.0, Ear v1.3 with optional
 * shobdo-ear-lm-v1.json, Read v2.1), SHA-256 verification helpers, CalibratedRepairGuard,
 * CompactBigramLM, ShobdoLocalClient, and zero-dependency ShobdoHttpClient.
 */

export const EAR_MODEL_VERSION = "1.3" as const;
export const READ_MODEL_VERSION = "2.2" as const;
export const EAR_LM_ARTIFACT_FILENAME = "shobdo-ear-lm-v1.json" as const;
export const EAR_KN3_LM_ARTIFACT_FILENAME = "shobdo-ear-kn3-lm.json.gz" as const;

export const SHIPPED_MODEL_REVISIONS: Readonly<{
  readonly voice: "2.0";
  readonly sense: "2.0";
  readonly ear: typeof EAR_MODEL_VERSION;
  readonly read: typeof READ_MODEL_VERSION;
  readonly earLmArtifact: typeof EAR_LM_ARTIFACT_FILENAME;
}> = Object.freeze({
  voice: "2.0",
  sense: "2.0",
  ear: EAR_MODEL_VERSION,
  read: READ_MODEL_VERSION,
  earLmArtifact: EAR_LM_ARTIFACT_FILENAME,
});

export type ModalityFamily = "voice" | "sense" | "ear" | "read";

export const MODALITY_FAMILIES: readonly ModalityFamily[] = ["voice", "sense", "ear", "read"] as const;

export const MAX_EDGE_ONNX_BYTES = 30_000_000 as const;
export const MAX_REDIRECTS = 5 as const;

export const ALLOWED_MODEL_HOSTS: ReadonlySet<string> = new Set([
  "huggingface.co",
  "github.com",
  "objects.githubusercontent.com",
  "release-assets.githubusercontent.com",
]);

export const ALLOWED_MODEL_HOST_SUFFIXES: readonly string[] = [".hf.co"];

export const DEFAULT_MODALITY_VARIANTS: Readonly<Record<ModalityFamily, readonly string[]>> = Object.freeze({
  voice: ["v2-lite-int8", "v2-pro-int8", "full", "lite"],
  sense: ["v2-pure-int8", "default"],
  ear: ["fc22-int8"],
  read: ["v1-int8", "default"],
});

export interface ManifestFileEntry {
  readonly filename: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly url: string;
  readonly hf_url?: string;
  readonly release_url?: string;
  readonly mirrors?: readonly string[];
}

export interface ManifestVariantEntry {
  readonly schema_version?: number;
  readonly frontend_fingerprint?: string;
  readonly files: readonly ManifestFileEntry[];
}

export interface ModelManifestV2 {
  readonly schema_version: 2;
  readonly release_tag: string;
  readonly license: "Apache-2.0";
  readonly max_file_bytes: number;
  readonly frontend_fingerprint?: string;
  readonly families: Record<string, Record<string, ManifestVariantEntry>>;
}

export interface ResolvedManifestVariant {
  readonly family: ModalityFamily;
  readonly variant: string;
  readonly entry: ManifestVariantEntry;
  readonly files: readonly ManifestFileEntry[];
  readonly mirrorsByFile: Readonly<Record<string, readonly string[]>>;
}

export interface FetchMirrorOptions {
  readonly fetchFn?: typeof fetch;
  readonly maxRedirects?: number;
  readonly maxBytes?: number;
  readonly expectedSha256?: string;
}

export interface LocalServerClientOptions {
  readonly baseUrl?: string;
}

const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;
const DNS_LABEL_RE = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;
const REDIRECT_STATUSES: ReadonlySet<number> = new Set([301, 302, 303, 307, 308]);

function toArrayBuffer(input: ArrayBuffer | ArrayBufferView): ArrayBuffer {
  if (input instanceof ArrayBuffer) return input;
  const copy = new Uint8Array(input.byteLength);
  copy.set(new Uint8Array(input.buffer, input.byteOffset, input.byteLength));
  return copy.buffer;
}

export function isValidSha256Hex(hex: string): boolean {
  return typeof hex === "string" && SHA256_HEX_RE.test(hex);
}

/** Return true iff rawHost is an exact allowed mirror host or a strict valid DNS subdomain of `.hf.co`. */
export function isAllowedModelHost(rawHost: string): boolean {
  const host = String(rawHost ?? "").trim().toLowerCase().replace(/\.+$/, "");
  if (!host) return false;
  if (ALLOWED_MODEL_HOSTS.has(host)) return true;
  if (host.startsWith(".") || host.includes("..")) return false;
  for (const sfx of ALLOWED_MODEL_HOST_SUFFIXES) {
    if (host.endsWith(sfx) && host.length > sfx.length) {
      const prefix = host.slice(0, host.length - sfx.length);
      const labels = prefix.split(".");
      if (labels.length > 0 && labels.every((lbl) => DNS_LABEL_RE.test(lbl))) {
        return true;
      }
    }
  }
  return false;
}

/** Fail-closed HTTPS mirror URL validator blocking http://, file://, credentials, non-443 ports, and SSRF IPs. */
export function assertAllowedMirrorUrl(rawUrl: string): URL {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new Error(`Mirror URL rejected by HTTPS allowlist: ${rawUrl}`);
  }
  if (parsed.protocol !== "https:") {
    throw new Error(`Mirror URL rejected by HTTPS allowlist: ${rawUrl}`);
  }
  if (parsed.username || parsed.password) {
    throw new Error(`Mirror URL rejected by HTTPS allowlist (embedded credentials): ${rawUrl}`);
  }
  if (parsed.port !== "" && parsed.port !== "443") {
    throw new Error(`Mirror URL rejected by HTTPS allowlist (non-443 port=${parsed.port}): ${rawUrl}`);
  }
  if (!isAllowedModelHost(parsed.hostname.toLowerCase())) {
    throw new Error(`Mirror URL rejected by HTTPS allowlist: ${rawUrl}`);
  }
  return parsed;
}

/** Resolve and validate an HTTP redirect Location header against the HTTPS mirror allowlist. */
export function resolveAllowedRedirectUrl(currentUrl: string, locationHeader: string | null): URL {
  if (!locationHeader || !locationHeader.trim()) {
    throw new Error(`Redirect missing Location header from ${currentUrl}`);
  }
  const nextUrl = new URL(locationHeader, currentUrl);
  return assertAllowedMirrorUrl(nextUrl.toString());
}

/** Compute lowercase SHA-256 hex digest using Web Crypto SubtleCrypto (Node 18+ / 22 / 24). */
export async function sha256Hex(buffer: ArrayBuffer | ArrayBufferView): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", toArrayBuffer(buffer));
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

/** Verify SHA-256 hex digest fail-closed. */
export async function verifySha256Hex(
  buffer: ArrayBuffer | ArrayBufferView,
  expectedHex: string
): Promise<boolean> {
  if (!isValidSha256Hex(expectedHex)) return false;
  const actual = await sha256Hex(buffer);
  return actual === expectedHex.toLowerCase();
}

/** Assert SHA-256 hex digest matches fail-closed, throwing ERR_HASH_INVALID or ERR_HASH_MISMATCH. */
export async function assertSha256Hex(
  buffer: ArrayBuffer | ArrayBufferView,
  expectedHex: string
): Promise<void> {
  if (!isValidSha256Hex(expectedHex)) {
    throw new Error(`ERR_HASH_INVALID: expected 64-char SHA-256 hex digest, got ${JSON.stringify(expectedHex)}`);
  }
  const actual = await sha256Hex(buffer);
  const expected = expectedHex.toLowerCase();
  if (actual !== expected) {
    throw new Error(`ERR_HASH_MISMATCH: expected=${expected} actual=${actual}`);
  }
}

/** Fetch an ONNX/JSON artifact with manual per-hop redirect allowlist checks, 30 MB cap, and optional SHA-256 check. */
export async function fetchAllowedMirror(
  rawUrl: string,
  options: FetchMirrorOptions = {}
): Promise<{ readonly url: string; readonly buffer: ArrayBuffer; readonly redirects: number }> {
  const fetchImpl = options.fetchFn ?? fetch;
  const maxRedirects = options.maxRedirects ?? MAX_REDIRECTS;
  const maxBytes = options.maxBytes ?? MAX_EDGE_ONNX_BYTES;
  let current = assertAllowedMirrorUrl(rawUrl);

  for (let hop = 0; hop <= maxRedirects; hop += 1) {
    const resp = await fetchImpl(current.toString(), { method: "GET", redirect: "manual" });
    if (REDIRECT_STATUSES.has(resp.status)) {
      if (hop >= maxRedirects) {
        throw new Error(`Exceeded maximum redirects (${maxRedirects}) downloading ${rawUrl}`);
      }
      current = resolveAllowedRedirectUrl(current.toString(), resp.headers.get("location"));
      continue;
    }
    if (!resp.ok) {
      throw new Error(`Mirror download failed with HTTP ${resp.status} for ${current.toString()}`);
    }
    const contentLength = Number(resp.headers.get("content-length") ?? "0");
    if (Number.isFinite(contentLength) && contentLength >= maxBytes) {
      throw new Error(`Artifact ${current.toString()} exceeds ${maxBytes} byte edge cap (content-length=${contentLength})`);
    }
    const buffer = await resp.arrayBuffer();
    if (buffer.byteLength >= maxBytes) {
      throw new Error(`Artifact ${current.toString()} exceeds ${maxBytes} byte edge cap (${buffer.byteLength} bytes)`);
    }
    if (options.expectedSha256 !== undefined) {
      await assertSha256Hex(buffer, options.expectedSha256);
    }
    return { url: current.toString(), buffer, redirects: hop };
  }
  throw new Error(`Exceeded maximum redirects (${maxRedirects}) downloading ${rawUrl}`);
}

function validateSafeFilename(name: unknown): string {
  if (typeof name !== "string" || !name.trim() || name.includes("..") || name.includes("/") || name.includes("\\")) {
    throw new Error(`Invalid manifest filename: ${JSON.stringify(name)}`);
  }
  return name;
}

/** Parse and fail-closed validate a Shobdo manifest.v2.json or registry.v2.json object/string. */
export function parseManifestV2(raw: unknown): ModelManifestV2 {
  const doc: unknown = typeof raw === "string" ? JSON.parse(raw) : raw;
  if (!doc || typeof doc !== "object" || Array.isArray(doc)) {
    throw new Error("Manifest v2 must be a JSON object");
  }
  const obj = doc as Record<string, unknown>;
  if (obj.schema_version !== 2) {
    throw new Error(`Unsupported manifest schema_version: ${String(obj.schema_version)} (expected 2)`);
  }
  if (typeof obj.release_tag !== "string" || !obj.release_tag.trim()) {
    throw new Error("Manifest v2 missing release_tag");
  }
  if (obj.license !== "Apache-2.0") {
    throw new Error(`Manifest v2 license must be 'Apache-2.0', got ${String(obj.license)}`);
  }
  const maxFileBytes = Number(obj.max_file_bytes);
  if (!Number.isInteger(maxFileBytes) || maxFileBytes <= 0 || maxFileBytes > MAX_EDGE_ONNX_BYTES) {
    throw new Error(`Manifest v2 max_file_bytes out of bounds: ${String(obj.max_file_bytes)}`);
  }
  if (!obj.families || typeof obj.families !== "object" || Array.isArray(obj.families)) {
    throw new Error("Manifest v2 missing families object");
  }

  const parsedFamilies: Record<string, Record<string, ManifestVariantEntry>> = {};
  for (const [familyName, rawVariants] of Object.entries(obj.families as Record<string, unknown>)) {
    if (!rawVariants || typeof rawVariants !== "object" || Array.isArray(rawVariants)) {
      throw new Error(`Manifest v2 family ${familyName} must be an object`);
    }
    const familyMap: Record<string, ManifestVariantEntry> = {};
    for (const [variantName, rawVariant] of Object.entries(rawVariants as Record<string, unknown>)) {
      if (!rawVariant || typeof rawVariant !== "object" || Array.isArray(rawVariant)) {
        throw new Error(`Manifest v2 variant ${familyName}/${variantName} must be an object`);
      }
      const vObj = rawVariant as Record<string, unknown>;
      if (!Array.isArray(vObj.files) || vObj.files.length === 0) {
        throw new Error(`Manifest v2 variant ${familyName}/${variantName} must contain a non-empty files array`);
      }
      const files: ManifestFileEntry[] = vObj.files.map((rawFile) => {
        if (!rawFile || typeof rawFile !== "object" || Array.isArray(rawFile)) {
          throw new Error(`Invalid file entry in ${familyName}/${variantName}`);
        }
        const f = rawFile as Record<string, unknown>;
        const filename = validateSafeFilename(f.filename ?? f.file);
        const bytes = Number(f.bytes);
        if (!Number.isInteger(bytes) || bytes <= 0 || bytes >= MAX_EDGE_ONNX_BYTES || bytes > maxFileBytes) {
          throw new Error(`File ${filename} byte size out of bounds: ${String(f.bytes)}`);
        }
        if (typeof f.sha256 !== "string" || !isValidSha256Hex(f.sha256)) {
          throw new Error(`File ${filename} has invalid SHA-256: ${String(f.sha256)}`);
        }
        let mirrors: string[] | undefined;
        if (f.mirrors !== undefined) {
          if (!Array.isArray(f.mirrors) || f.mirrors.length === 0) {
            throw new Error(`Invalid mirrors array for ${filename}`);
          }
          mirrors = f.mirrors.map((m) => {
            if (typeof m !== "string") throw new Error(`Invalid mirror URL for ${filename}`);
            assertAllowedMirrorUrl(m);
            return m;
          });
        }
        let hfUrl: string | undefined;
        let releaseUrl: string | undefined;
        if (f.hf_url !== undefined) {
          if (typeof f.hf_url !== "string") throw new Error(`Invalid hf_url for ${filename}`);
          assertAllowedMirrorUrl(f.hf_url);
          hfUrl = f.hf_url;
        }
        if (f.release_url !== undefined) {
          if (typeof f.release_url !== "string") throw new Error(`Invalid release_url for ${filename}`);
          assertAllowedMirrorUrl(f.release_url);
          releaseUrl = f.release_url;
        }
        let url: string;
        if (typeof f.url === "string" && f.url.trim()) {
          if (f.url.startsWith("./") && !f.url.includes("..")) {
            url = f.url;
          } else {
            assertAllowedMirrorUrl(f.url);
            url = f.url;
          }
        } else if (mirrors && mirrors.length > 0) {
          url = mirrors[0];
        } else {
          throw new Error(`File ${filename} missing url/mirrors`);
        }
        return {
          filename,
          bytes,
          sha256: f.sha256.toLowerCase(),
          url,
          ...(hfUrl ? { hf_url: hfUrl } : {}),
          ...(releaseUrl ? { release_url: releaseUrl } : {}),
          ...(mirrors ? { mirrors } : {}),
        };
      });
      familyMap[variantName] = {
        ...(typeof vObj.schema_version === "number" ? { schema_version: vObj.schema_version } : {}),
        ...(typeof vObj.frontend_fingerprint === "string" ? { frontend_fingerprint: vObj.frontend_fingerprint } : {}),
        files,
      };
    }
    parsedFamilies[familyName] = familyMap;
  }

  return {
    schema_version: 2,
    release_tag: obj.release_tag,
    license: "Apache-2.0",
    max_file_bytes: maxFileBytes,
    ...(typeof obj.frontend_fingerprint === "string" ? { frontend_fingerprint: obj.frontend_fingerprint } : {}),
    families: parsedFamilies,
  };
}

/** List available variant names for all 4 Shobdo modalities (`voice`, `sense`, `ear`, `read`). */
export function listManifestVariants(manifest: ModelManifestV2): Record<ModalityFamily, string[]> {
  return {
    voice: Object.keys(manifest.families.voice ?? {}),
    sense: Object.keys(manifest.families.sense ?? {}),
    ear: Object.keys(manifest.families.ear ?? {}),
    read: Object.keys(manifest.families.read ?? {}),
  };
}

/** Resolve a 4-modality variant (`voice`, `sense`, `ear`, `read`) and return validated HTTPS mirrors per file. */
export function resolveManifestVariant(
  manifest: ModelManifestV2,
  family: ModalityFamily,
  variant?: string
): ResolvedManifestVariant {
  if (!MODALITY_FAMILIES.includes(family)) {
    throw new Error(`Unknown Shobdo modality family ${JSON.stringify(family)}; expected one of ${MODALITY_FAMILIES.join(", ")}`);
  }
  const familyMap = manifest.families[family];
  if (!familyMap || Object.keys(familyMap).length === 0) {
    throw new Error(`Manifest does not define modality family '${family}'`);
  }

  let resolvedName = variant;
  if (!resolvedName) {
    const preferred = DEFAULT_MODALITY_VARIANTS[family];
    resolvedName = preferred.find((name) => Object.prototype.hasOwnProperty.call(familyMap, name))
      ?? Object.keys(familyMap)[0];
  }
  const entry = familyMap[resolvedName];
  if (!entry) {
    throw new Error(
      `Unknown variant ${JSON.stringify(resolvedName)} for modality '${family}'; available: ${Object.keys(familyMap).join(", ")}`
    );
  }

  const mirrorsByFile: Record<string, readonly string[]> = {};
  for (const file of entry.files) {
    const candidates: Array<string | undefined> = [
      ...(file.mirrors ?? []),
      file.release_url,
      file.hf_url,
      file.url.startsWith("https://") ? file.url : undefined,
    ];
    const mirrors: string[] = [];
    for (const candidate of candidates) {
      if (candidate) {
        assertAllowedMirrorUrl(candidate);
        if (!mirrors.includes(candidate)) mirrors.push(candidate);
      }
    }
    mirrorsByFile[file.filename] = mirrors;
  }

  return {
    family,
    variant: resolvedName,
    entry,
    files: entry.files,
    mirrorsByFile,
  };
}

/** Zero-dep client for the local `shobdo serve` OpenAI-compatible HTTP daemon. */
export class ShobdoLocalClient {
  public readonly baseUrl: string;

  constructor(options: LocalServerClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8080").replace(/\/+$/, "");
  }

  async health(): Promise<{ status: string; version: string }> {
    const res = await fetch(`${this.baseUrl}/health`);
    if (!res.ok) throw new Error(`Health check failed: HTTP ${res.status}`);
    return (await res.json()) as { status: string; version: string };
  }

  async speakWav(input: string, voice = "female", speed = 1.0): Promise<ArrayBuffer> {
    const res = await fetch(`${this.baseUrl}/v1/audio/speech`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input, voice, speed }),
    });
    if (!res.ok) throw new Error(`TTS failed: HTTP ${res.status}`);
    return res.arrayBuffer();
  }

  async runSense(text: string, mode = "<bn>"): Promise<string> {
    const res = await fetch(`${this.baseUrl}/v1/sense`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, mode }),
    });
    if (!res.ok) throw new Error(`Sense failed: HTTP ${res.status}`);
    const data = (await res.json()) as { output: string };
    return data.output;
  }

  async transcribeAudio(wavBytes: Uint8Array, language = "bn"): Promise<{ text: string; language: string }> {
    const res = await fetch(`${this.baseUrl}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-Shobdo-Language": language },
      body: new Uint8Array(wavBytes),
    });
    if (!res.ok) throw new Error(`Transcription failed: HTTP ${res.status}`);
    return (await res.json()) as { text: string; language: string };
  }

  async ocrImage(imageBytes: Uint8Array): Promise<{ text: string; lines: Array<{ text: string; conf: number }> }> {
    const res = await fetch(`${this.baseUrl}/v1/ocr`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: new Uint8Array(imageBytes),
    });
    if (!res.ok) throw new Error(`OCR failed: HTTP ${res.status}`);
    return (await res.json()) as { text: string; lines: Array<{ text: string; conf: number }> };
  }
}

// ---------------------------------------------------------------------------
// CalibratedRepairGuard (1:1 bit-exact mirror of @shobdo/phonology, shobdo/pipeline.py & web/src/repair_guard.js)
// ---------------------------------------------------------------------------

export const DEFAULT_CONF_THRESHOLD = 0.60 as const;
export const DEFAULT_MAX_EDIT_RATIO = 0.08 as const;

export const CALIBRATED_DEFAULTS: Readonly<{
  readonly confThreshold: typeof DEFAULT_CONF_THRESHOLD;
  readonly maxEditRatio: typeof DEFAULT_MAX_EDIT_RATIO;
}> = Object.freeze({
  confThreshold: DEFAULT_CONF_THRESHOLD,
  maxEditRatio: DEFAULT_MAX_EDIT_RATIO,
});

export type RepairGuardReason =
  | "empty_input"
  | "empty_rewrite"
  | "identity"
  | "high_confidence_bypass"
  | "degenerate_repetition"
  | "spurious_script_switch"
  | "latin_token_deleted"
  | "invalid_bengali_nfc"
  | "length_ratio_out_of_bounds"
  | "edit_ratio_exceeded"
  | "accepted";

export type RepairGuardPreset = "calibrated" | "asr" | "ocr" | "default";

export interface RepairGuardOptions {
  readonly confThreshold?: number;
  readonly conf_threshold?: number;
  readonly maxEditRatio?: number;
  readonly max_edit_ratio?: number;
  readonly minLengthRatio?: number;
  readonly min_length_ratio?: number;
  readonly maxLengthRatio?: number;
  readonly max_length_ratio?: number;
  readonly maxNgramRepeats?: number;
  readonly max_ngram_repeats?: number;
  readonly maxSpuriousLatinRatio?: number;
  readonly max_spurious_latin_ratio?: number;
  readonly requireValidNfc?: boolean;
  readonly require_valid_nfc?: boolean;
}

export interface RepairCallOptions {
  readonly forceSense?: boolean;
  readonly force_sense?: boolean;
}

export interface EvaluateRepairGuardOptions extends RepairGuardOptions, RepairCallOptions {
  readonly preset?: RepairGuardPreset;
}

export interface RepairGuardDecision {
  readonly text: string;
  readonly accepted: boolean;
  readonly bypassed: boolean;
  readonly reason: RepairGuardReason;
  readonly edit_ratio: number;
  readonly length_ratio: number;
  readonly confidence: number | null;
}

export interface RepairGuardLike {
  shouldRoute(rawText: string, confidence?: number | null): boolean;
  evaluateRewrite(rawText: string, candidateText: string, confidence?: number | null): RepairGuardDecision;
  repair(
    rawText: string,
    repairFn: ((rawText: string) => string) | string,
    confidence?: number | null,
    opts?: RepairCallOptions
  ): RepairGuardDecision;
}

const RG_DEPENDENT_MARKS: ReadonlySet<string> = new Set(
  "\u09bc\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc\u09cd\u09d7"
);
const RG_KAR_SIGNS: ReadonlySet<string> = new Set(
  "\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7"
);
const RG_HASANTA = "\u09cd";
const RG_SPECIAL_TAG_RE = /<[a-z][a-z0-9_]{0,15}>|\[[A-Za-z][A-Za-z0-9_-]{1,20}\]/g;
const RG_AUTHENTIC_LATIN_TOKEN_RE = /(?<![A-Za-z\u0980-\u09ff])[A-Za-z]{2,}(?![A-Za-z\u0980-\u09ff])/g;
const RG_ALPHA_RE = /^\p{L}$/u;

function round6HalfToEven(x: number): number {
  const scaled = x * 1e6;
  const floored = Math.floor(scaled);
  const diff = scaled - floored;
  if (diff > 0.5) return (floored + 1) / 1e6;
  if (diff < 0.5) return floored / 1e6;
  return (floored % 2 === 0 ? floored : floored + 1) / 1e6;
}

function splitWhitespaceWords(text: string): string[] {
  const s = String(text ?? "").trim();
  return s ? s.split(/\s+/) : [];
}

/** Normalize Bangla text to canonical NFC with composed nuktas and single-space whitespace. */
export function normalizeNfcBangla(text: string): string {
  let s = String(text ?? "").normalize("NFC");
  if (s.includes("\u09bc")) {
    s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  }
  const t = s.trim();
  return t ? t.replace(/\s+/g, " ") : "";
}

/** Reject empty strings, double hasanta, dangling leading kar/hasanta, and duplicate consecutive kars. */
export function isValidBengaliNfc(text: string): boolean {
  const s = String(text ?? "").trim();
  if (!s || s.includes(RG_HASANTA + RG_HASANTA)) return false;
  for (const tok of s.split(/\s+/)) {
    if (RG_KAR_SIGNS.has(tok[0]) || tok[0] === RG_HASANTA) return false;
    let prev = "";
    for (const ch of tok) {
      if (ch === prev && RG_KAR_SIGNS.has(ch)) return false;
      prev = ch;
    }
  }
  return true;
}

/** Codepoint-level Levenshtein edit distance matching Python's str edit distance. */
export function levenshtein(a: string, b: string): number {
  if (a === b) return 0;
  let sa = Array.from(a);
  let sb = Array.from(b);
  if (sa.length < sb.length) {
    const tmp = sa;
    sa = sb;
    sb = tmp;
  }
  if (sb.length === 0) return sa.length;
  const dp = new Int32Array(sb.length + 1);
  for (let j = 0; j <= sb.length; j += 1) dp[j] = j;
  for (let i = 1; i <= sa.length; i += 1) {
    let prev = dp[0];
    dp[0] = i;
    const ca = sa[i - 1];
    for (let j = 1; j <= sb.length; j += 1) {
      const cur = dp[j];
      if (ca === sb[j - 1]) {
        dp[j] = prev;
      } else {
        let m = prev;
        if (cur < m) m = cur;
        if (dp[j - 1] < m) m = dp[j - 1];
        dp[j] = 1 + m;
      }
      prev = cur;
    }
  }
  return dp[sb.length];
}

function maxConsecutiveNgramRun(words: readonly string[], n: number): Map<string, number> {
  const best = new Map<string, number>();
  if (words.length < n) return best;
  const limit = words.length - n + 1;
  for (let offset = 0; offset < n; offset += 1) {
    let idx = offset;
    while (idx < limit) {
      const ng = words.slice(idx, idx + n).join(" ");
      let run = 1;
      let nxt = idx + n;
      while (nxt < limit && words.slice(nxt, nxt + n).join(" ") === ng) {
        run += 1;
        nxt += n;
      }
      if (run > (best.get(ng) ?? 0)) best.set(ng, run);
      idx = nxt;
    }
  }
  return best;
}

function hasCharOrSubwordLoop(rawNorm: string, fixedNorm: string, maxRepeats: number): boolean {
  const chars = Array.from(fixedNorm);
  for (let i = 0; i < chars.length - 1; i += 1) {
    const ch = chars[i];
    if (RG_DEPENDENT_MARKS.has(ch) && chars[i + 1] === ch) {
      if (!rawNorm.includes(ch + ch)) return true;
    }
  }

  let run = 1;
  for (let i = 1; i < chars.length; i += 1) {
    if (chars[i] === chars[i - 1]) {
      run += 1;
      if (run >= 4 && !rawNorm.includes(chars[i].repeat(4))) return true;
    } else {
      run = 1;
    }
  }

  const minRep = Math.max(3, maxRepeats);
  for (const tok of splitWhitespaceWords(fixedNorm)) {
    const tChars = Array.from(tok);
    const tLen = tChars.length;
    const maxK = Math.min(12, Math.floor(tLen / minRep));
    for (let k = 2; k <= maxK; k += 1) {
      const maxStart = tLen - k * minRep;
      for (let start = 0; start <= maxStart; start += 1) {
        let matched = true;
        for (let m = k; m < k * minRep; m += 1) {
          if (tChars[start + m] !== tChars[start + (m % k)]) {
            matched = false;
            break;
          }
        }
        if (matched) {
          const repBlock = tChars.slice(start, start + k).join("").repeat(minRep);
          if (!rawNorm.includes(repBlock)) return true;
        }
      }
    }
  }
  return false;
}

/** Detect newly introduced char, subword, consecutive n-gram, or non-consecutive n-gram decoder loops. */
export function hasDegenerateRepetition(rawNorm: string, fixedNorm: string, maxNgramRepeats = 3): boolean {
  if (hasCharOrSubwordLoop(rawNorm, fixedNorm, maxNgramRepeats)) return true;
  const fWords = splitWhitespaceWords(fixedNorm);
  const rWords = splitWhitespaceWords(rawNorm);
  if (fWords.length < 3) return false;

  for (const n of [1, 2, 3, 4]) {
    if (fWords.length < n * 2) continue;
    const reqRun = n <= 2 ? maxNgramRepeats : 2;
    const fRuns = maxConsecutiveNgramRun(fWords, n);
    const rRuns = maxConsecutiveNgramRun(rWords, n);
    for (const [ng, cnt] of fRuns.entries()) {
      if (cnt >= reqRun && cnt > (rRuns.get(ng) ?? 0)) return true;
    }
  }

  for (const n of [2, 3, 4]) {
    if (fWords.length < n * maxNgramRepeats) continue;
    const fCounts = new Map<string, number>();
    for (let i = 0; i <= fWords.length - n; i += 1) {
      const ng = fWords.slice(i, i + n).join(" ");
      fCounts.set(ng, (fCounts.get(ng) ?? 0) + 1);
    }
    const rCounts = new Map<string, number>();
    for (let i = 0; i <= rWords.length - n; i += 1) {
      const ng = rWords.slice(i, i + n).join(" ");
      rCounts.set(ng, (rCounts.get(ng) ?? 0) + 1);
    }
    for (const [ng, cnt] of fCounts.entries()) {
      if (cnt >= maxNgramRepeats && cnt > (rCounts.get(ng) ?? 0)) return true;
    }
  }
  return false;
}

function scriptCounts(text: string): readonly [number, number, number] {
  let bn = 0;
  let latin = 0;
  let other = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0) ?? 0;
    if (cp >= 0x0980 && cp <= 0x09ff) bn += 1;
    else if ((cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a)) latin += 1;
    else if (RG_ALPHA_RE.test(ch)) other += 1;
  }
  return [bn, latin, other];
}

/** Detect leaked control/dialect tags or spurious non-Bangla/Latin script switches. */
export function hasSpuriousScriptSwitch(rawNorm: string, fixedNorm: string, maxSpuriousLatinRatio = 0.0): boolean {
  const rawTags = new Set(rawNorm.match(RG_SPECIAL_TAG_RE) ?? []);
  for (const tag of fixedNorm.match(RG_SPECIAL_TAG_RE) ?? []) {
    if (!rawTags.has(tag)) return true;
  }

  const [rBn, rLat, rOth] = scriptCounts(rawNorm);
  const [fBn, fLat, fOth] = scriptCounts(fixedNorm);
  if (fOth > rOth) return true;
  if (rBn > 0 && rLat === 0) {
    if (fBn === 0) return true;
    if (fLat > 0) {
      const latRatio = fLat / Math.max(fBn + fLat, 1);
      if (latRatio > maxSpuriousLatinRatio) return true;
    }
  }
  return false;
}

function extractLatinTokens(text: string): string[] {
  const stripped = text.replace(RG_SPECIAL_TAG_RE, " ");
  return (stripped.match(RG_AUTHENTIC_LATIN_TOKEN_RE) ?? []).map((tok) => tok.toLowerCase());
}

/** Guard against code-mixed authentic Latin tokens (len >= 2) being deleted or overwritten by Bangla. */
export function hasDeletedLatinToken(rawNorm: string, fixedNorm: string): boolean {
  const rawTokens = extractLatinTokens(rawNorm);
  if (rawTokens.length === 0) return false;
  const fixedTokens = extractLatinTokens(fixedNorm);
  if (fixedTokens.length === 0) return true;

  const fixedCounts = new Map<string, number>();
  for (const tok of fixedTokens) {
    fixedCounts.set(tok, (fixedCounts.get(tok) ?? 0) + 1);
  }
  const unmatchedRaw: string[] = [];
  for (const tok of rawTokens) {
    const cnt = fixedCounts.get(tok) ?? 0;
    if (cnt > 0) fixedCounts.set(tok, cnt - 1);
    else unmatchedRaw.push(tok);
  }
  if (unmatchedRaw.length === 0) return false;

  const unmatchedFixed: string[] = [];
  for (const tok of fixedTokens) {
    const cnt = fixedCounts.get(tok) ?? 0;
    if (cnt > 0) {
      unmatchedFixed.push(tok);
      fixedCounts.set(tok, cnt - 1);
    }
  }
  if (unmatchedFixed.length === 0) return true;

  if (unmatchedRaw.join("") === unmatchedFixed.join("")) return false;

  const usedFixed = new Uint8Array(unmatchedFixed.length);
  for (const rTok of unmatchedRaw) {
    let bestIdx = -1;
    let bestDist = 1e9;
    for (let j = 0; j < unmatchedFixed.length; j += 1) {
      if (usedFixed[j]) continue;
      const fTok = unmatchedFixed[j];
      const d = levenshtein(rTok, fTok);
      const maxLen = Math.max(rTok.length, fTok.length);
      if (d <= 2 && d * 5 <= maxLen * 2 && d < bestDist) {
        bestDist = d;
        bestIdx = j;
      }
    }
    if (bestIdx < 0) return true;
    usedFixed[bestIdx] = 1;
  }
  return false;
}

function makeRepairDecision(
  text: string,
  accepted: boolean,
  bypassed: boolean,
  reason: RepairGuardReason,
  editRatio: number,
  lengthRatio: number,
  confidence: number | null | undefined
): RepairGuardDecision {
  return Object.freeze({
    text,
    accepted,
    bypassed,
    reason,
    edit_ratio: editRatio,
    length_ratio: lengthRatio,
    confidence: confidence === undefined ? null : confidence,
  });
}

function isRepairGuardLike(value: unknown): value is RepairGuardLike {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<RepairGuardLike>;
  return (
    typeof candidate.repair === "function" &&
    typeof candidate.evaluateRewrite === "function" &&
    typeof candidate.shouldRoute === "function"
  );
}

/** Selective edit-guarded calibration layer for Ear -> Sense and Read -> Sense chains (EXP-CHAIN-001). */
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

    if (!(this.confThreshold >= 0.0 && this.confThreshold <= 1.0)) {
      throw new RangeError(`confThreshold must be in [0, 1], got ${this.confThreshold}`);
    }
    if (!(this.maxEditRatio >= 0.0)) {
      throw new RangeError(`maxEditRatio must be >= 0, got ${this.maxEditRatio}`);
    }
    if (!(this.minLengthRatio > 0.0 && this.minLengthRatio <= this.maxLengthRatio)) {
      throw new RangeError(
        `length ratio bounds must satisfy 0 < min <= max, got [${this.minLengthRatio}, ${this.maxLengthRatio}]`
      );
    }
    if (!Number.isFinite(this.maxNgramRepeats) || this.maxNgramRepeats < 2) {
      throw new RangeError(`maxNgramRepeats must be >= 2, got ${this.maxNgramRepeats}`);
    }
    Object.freeze(this);
  }

  static forOcr(opts?: RepairGuardOptions): CalibratedRepairGuard;
  static forOcr(confThreshold?: number, maxEditRatio?: number, opts?: RepairGuardOptions): CalibratedRepairGuard;
  static forOcr(
    confThreshold: number | RepairGuardOptions = 0.92,
    maxEditRatio = 0.18,
    opts: RepairGuardOptions = {}
  ): CalibratedRepairGuard {
    if (typeof confThreshold === "object" && confThreshold !== null) {
      return new CalibratedRepairGuard({ confThreshold: 0.92, maxEditRatio: 0.18, ...confThreshold });
    }
    return new CalibratedRepairGuard({ ...opts, confThreshold, maxEditRatio });
  }

  static forAsr(opts?: RepairGuardOptions): CalibratedRepairGuard;
  static forAsr(confThreshold?: number, maxEditRatio?: number, opts?: RepairGuardOptions): CalibratedRepairGuard;
  static forAsr(
    confThreshold: number | RepairGuardOptions = 0.85,
    maxEditRatio = 0.22,
    opts: RepairGuardOptions = {}
  ): CalibratedRepairGuard {
    if (typeof confThreshold === "object" && confThreshold !== null) {
      return new CalibratedRepairGuard({ confThreshold: 0.85, maxEditRatio: 0.22, ...confThreshold });
    }
    return new CalibratedRepairGuard({ ...opts, confThreshold, maxEditRatio });
  }

  static calibrated(opts: RepairGuardOptions = {}): CalibratedRepairGuard {
    return new CalibratedRepairGuard({ ...CALIBRATED_DEFAULTS, ...(opts ?? {}) });
  }

  shouldRoute(rawText: string, confidence: number | null = null): boolean {
    if (!String(rawText ?? "").trim()) return false;
    if (this.requireValidNfc && !isValidBengaliNfc(rawText)) return true;
    if (confidence === null || confidence === undefined) return true;
    return Number(confidence) < this.confThreshold;
  }

  evaluateRewrite(rawText: string, candidateText: string, confidence: number | null = null): RepairGuardDecision {
    const rawNorm = normalizeNfcBangla(rawText);
    const fixedNorm = normalizeNfcBangla(candidateText);
    if (!rawNorm) return makeRepairDecision("", false, true, "empty_input", 0.0, 1.0, confidence);
    if (!fixedNorm) return makeRepairDecision(rawText, false, false, "empty_rewrite", 1.0, 0.0, confidence);

    const rawLen = Array.from(rawNorm).length;
    const fixedLen = Array.from(fixedNorm).length;
    const denom = Math.max(rawLen, 1);
    const lengthRatio = fixedLen / denom;
    const editRatio = levenshtein(rawNorm, fixedNorm) / denom;

    if (fixedNorm === rawNorm) {
      return makeRepairDecision(fixedNorm, true, false, "identity", 0.0, 1.0, confidence);
    }
    if (hasDegenerateRepetition(rawNorm, fixedNorm, this.maxNgramRepeats)) {
      return makeRepairDecision(
        rawText,
        false,
        false,
        "degenerate_repetition",
        round6HalfToEven(editRatio),
        round6HalfToEven(lengthRatio),
        confidence
      );
    }
    if (hasSpuriousScriptSwitch(rawNorm, fixedNorm, this.maxSpuriousLatinRatio)) {
      return makeRepairDecision(
        rawText,
        false,
        false,
        "spurious_script_switch",
        round6HalfToEven(editRatio),
        round6HalfToEven(lengthRatio),
        confidence
      );
    }
    if (hasDeletedLatinToken(rawNorm, fixedNorm)) {
      return makeRepairDecision(
        rawText,
        false,
        false,
        "latin_token_deleted",
        round6HalfToEven(editRatio),
        round6HalfToEven(lengthRatio),
        confidence
      );
    }
    if (this.requireValidNfc && isValidBengaliNfc(rawNorm) && !isValidBengaliNfc(fixedNorm)) {
      return makeRepairDecision(
        rawText,
        false,
        false,
        "invalid_bengali_nfc",
        round6HalfToEven(editRatio),
        round6HalfToEven(lengthRatio),
        confidence
      );
    }
    if (lengthRatio < this.minLengthRatio || lengthRatio > this.maxLengthRatio) {
      return makeRepairDecision(
        rawText,
        false,
        false,
        "length_ratio_out_of_bounds",
        round6HalfToEven(editRatio),
        round6HalfToEven(lengthRatio),
        confidence
      );
    }
    if (editRatio > this.maxEditRatio) {
      return makeRepairDecision(
        rawText,
        false,
        false,
        "edit_ratio_exceeded",
        round6HalfToEven(editRatio),
        round6HalfToEven(lengthRatio),
        confidence
      );
    }

    return makeRepairDecision(
      candidateText,
      true,
      false,
      "accepted",
      round6HalfToEven(editRatio),
      round6HalfToEven(lengthRatio),
      confidence
    );
  }

  repair(
    rawText: string,
    repairFn: ((rawText: string) => string) | string,
    confidence: number | null = null,
    opts: RepairCallOptions = {}
  ): RepairGuardDecision {
    const forceSense = Boolean(opts && (opts.forceSense ?? opts.force_sense));
    if (!String(rawText ?? "").trim()) {
      return makeRepairDecision("", false, true, "empty_input", 0.0, 1.0, confidence);
    }
    if (!forceSense && !this.shouldRoute(rawText, confidence)) {
      return makeRepairDecision(rawText, false, true, "high_confidence_bypass", 0.0, 1.0, confidence);
    }
    const candidate = typeof repairFn === "function" ? repairFn(rawText) : repairFn;
    return this.evaluateRewrite(rawText, candidate, confidence);
  }
}

/** Functional wrapper evaluating a candidate repair with calibrated defaults (tau=0.60, rho=0.08). */
export function evaluateRepairGuard(
  rawText: string,
  candidateText: string,
  confidence: number | null = null,
  opts: RepairGuardLike | EvaluateRepairGuardOptions = {}
): RepairGuardDecision {
  let guard: RepairGuardLike;
  let forceSense = false;
  if (opts instanceof CalibratedRepairGuard || isRepairGuardLike(opts)) {
    guard = opts;
  } else {
    const o = opts ?? {};
    forceSense = Boolean(o.forceSense ?? o.force_sense);
    if (o.preset === "asr") guard = CalibratedRepairGuard.forAsr(o);
    else if (o.preset === "ocr") guard = CalibratedRepairGuard.forOcr(o);
    else if (o.preset === "default") guard = new CalibratedRepairGuard(o);
    else guard = CalibratedRepairGuard.calibrated(o);
  }
  return guard.repair(rawText, () => candidateText, confidence, { forceSense });
}

/** Alias of `evaluateRepairGuard` for ergonomic calibrated repair gating (tau=0.60, rho=0.08). */
export function calibratedRepairDecision(
  rawText: string,
  candidateText: string,
  confidence: number | null = null,
  opts: RepairGuardLike | EvaluateRepairGuardOptions = {}
): RepairGuardDecision {
  return evaluateRepairGuard(rawText, candidateText, confidence, opts);
}

// ---------------------------------------------------------------------------
// CompactBigramLM & CTC N-Best Rescorer (1:1 bit-exact mirror of @shobdo/phonology & web/src/ear_lm.js)
// ---------------------------------------------------------------------------

export const BOS = "<s>" as const;
export const EOS = "</s>" as const;
export const DEFAULT_LM_WEIGHT = 0.10 as const;
export const DEFAULT_WORD_BONUS = 0.20 as const;

export interface CompactBigramLMJson {
  readonly schema_version?: number;
  readonly u?: Readonly<Record<string, number>>;
  readonly b?: Readonly<Record<string, Readonly<Record<string, number>>>>;
  readonly bo?: Readonly<Record<string, number>>;
  readonly unk?: number;
  readonly d?: number;
  readonly k?: number;
  readonly meta?: Readonly<Record<string, unknown>>;
}

export interface CompactBigramLMOptions {
  readonly unigrams?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly bigrams?:
    | ReadonlyMap<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>
    | Readonly<Record<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>>
    | null;
  readonly backoff?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly unkLogp?: number;
  readonly discount?: number;
  readonly addK?: number;
  readonly meta?: Readonly<Record<string, unknown>> | null;
}

export interface ScoreTextOptions {
  readonly includeEos?: boolean;
}

export type BeamHypothesisTuple = readonly [text: string, acousticScore: number];

export interface BeamHypothesisObject {
  readonly text: string;
  readonly acoustic_score?: number;
  readonly acousticScore?: number;
  readonly score?: number;
}

export type BeamHypothesis = BeamHypothesisTuple | BeamHypothesisObject;

export interface RescoredHypothesis {
  readonly text: string;
  readonly score: number;
  readonly acoustic_score: number;
  readonly lm_score: number;
  readonly word_count: number;
}

const LM_TOKEN_RE = /[\u0980-\u09ff]+|[a-z0-9]+(?:[-'][a-z0-9]+)*/g;

function lmLogAdd(a: number, b: number): number {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  return a < b ? b + Math.log1p(Math.exp(a - b)) : a + Math.log1p(Math.exp(b - a));
}

function toFloatMap(
  src: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null | undefined
): Map<string, number> {
  const out = new Map<string, number>();
  if (!src) return out;
  const entries: Iterable<readonly [string, number]> =
    src instanceof Map ? src.entries() : Object.entries(src);
  for (const [k, v] of entries) {
    out.set(String(k), Number(v));
  }
  return out;
}

function isBeamHypothesisTuple(item: BeamHypothesis): item is BeamHypothesisTuple {
  return Array.isArray(item);
}

/** Normalize ASR transcript to canonical NFC Bangla with recomposed nuktas and single spaces. */
export function normalizeTranscriptNfc(text: string): string {
  let s = String(text ?? "").trim().normalize("NFC");
  if (s.includes("\u09bc")) {
    s = s.replace(/\u09a1\u09bc/g, "\u09dc").replace(/\u09a2\u09bc/g, "\u09dd").replace(/\u09af\u09bc/g, "\u09df");
  }
  return s.replace(/\s+/g, " ").trim();
}

/** Tokenize Bangla and Banglish text for CompactBigramLM scoring. */
export function tokenizeLmText(text: string): string[] {
  return normalizeTranscriptNfc(text).toLowerCase().match(LM_TOKEN_RE) ?? [];
}

/** Kneser-Ney / add-k smoothed compact Bangla+Banglish word bigram LM (<300 KB JSON). */
export class CompactBigramLM {
  public readonly unigrams: Map<string, number>;
  public readonly bigrams: Map<string, Map<string, number>>;
  public readonly backoff: Map<string, number>;
  public readonly unkLogp: number;
  public readonly discount: number;
  public readonly addK: number;
  public readonly meta: Record<string, unknown>;

  constructor({
    unigrams = null,
    bigrams = null,
    backoff = null,
    unkLogp = -11.5,
    discount = 0.75,
    addK = 0.5,
    meta = null,
  }: CompactBigramLMOptions = {}) {
    this.unigrams = toFloatMap(unigrams);
    this.bigrams = new Map<string, Map<string, number>>();
    if (bigrams) {
      const outerEntries: Iterable<
        readonly [string, ReadonlyMap<string, number> | Readonly<Record<string, number>>]
      > = bigrams instanceof Map ? bigrams.entries() : Object.entries(bigrams);
      for (const [p, nxt] of outerEntries) {
        this.bigrams.set(String(p), toFloatMap(nxt));
      }
    }
    this.backoff = toFloatMap(backoff);
    this.unkLogp = Number(unkLogp);
    this.discount = Number(discount);
    this.addK = Number(addK);
    this.meta = meta ? { ...meta } : {};
  }

  get vocabSize(): number {
    return this.unigrams.size;
  }

  get bigramCount(): number {
    let n = 0;
    for (const m of this.bigrams.values()) n += m.size;
    return n;
  }

  static fromDict(d: CompactBigramLMJson | null | undefined): CompactBigramLM {
    const o = d ?? {};
    return new CompactBigramLM({
      unigrams: o.u ?? {},
      bigrams: o.b ?? {},
      backoff: o.bo ?? {},
      unkLogp: o.unk ?? -11.5,
      discount: o.d ?? 0.75,
      addK: o.k ?? 0.5,
      meta: o.meta ?? {},
    });
  }

  static fromJSON(raw: string | CompactBigramLMJson): CompactBigramLM {
    const parsed: CompactBigramLMJson =
      typeof raw === "string" ? (JSON.parse(raw) as CompactBigramLMJson) : raw;
    return CompactBigramLM.fromDict(parsed);
  }

  toDict(): CompactBigramLMJson {
    const u: Record<string, number> = {};
    for (const [k, v] of this.unigrams.entries()) u[k] = v;
    const b: Record<string, Record<string, number>> = {};
    for (const [prev, row] of this.bigrams.entries()) {
      const inner: Record<string, number> = {};
      for (const [nxt, lp] of row.entries()) inner[nxt] = lp;
      b[prev] = inner;
    }
    const bo: Record<string, number> = {};
    for (const [k, v] of this.backoff.entries()) bo[k] = v;
    return {
      schema_version: 1,
      unk: this.unkLogp,
      d: this.discount,
      k: this.addK,
      u,
      b,
      bo,
      meta: { ...this.meta, vocab_size: this.vocabSize, bigram_count: this.bigramCount },
    };
  }

  wordLogProb(word: string, prev: string | null = null): number {
    const uni = this.unigrams.has(word) ? (this.unigrams.get(word) as number) : this.unkLogp;
    if (prev === null || prev === undefined) return uni;
    const row = this.bigrams.get(prev);
    if (row && row.has(word)) return row.get(word) as number;
    const bo = this.backoff.has(prev) ? (this.backoff.get(prev) as number) : 0.0;
    return Math.min(0.0, bo + uni);
  }

  scoreWords(words: readonly string[] | null | undefined, includeEos: boolean | ScoreTextOptions = true): number {
    const useEos =
      typeof includeEos === "object" && includeEos !== null ? includeEos.includeEos !== false : Boolean(includeEos);
    if (!words || words.length === 0) return 0.0;
    let total = 0.0;
    let prev: string = BOS;
    for (let i = 0; i < words.length; i += 1) {
      total += this.wordLogProb(words[i], prev);
      prev = words[i];
    }
    return useEos ? total + this.wordLogProb(EOS, prev) : total;
  }

  score(text: string, includeEos: boolean | ScoreTextOptions = true): number {
    return this.scoreWords(tokenizeLmText(text), includeEos);
  }
}

/** Merge duplicate NFC hypotheses via log-sum-exp and rank with CompactBigramLM + word bonus. */
export function rescoreCtcBeamHypotheses(
  hypsWithAcousticScores: readonly BeamHypothesis[] | null | undefined,
  lm: Pick<CompactBigramLM, "scoreWords"> | null | undefined,
  lmWeight: number = DEFAULT_LM_WEIGHT,
  wordBonus: number = DEFAULT_WORD_BONUS
): RescoredHypothesis[] {
  const merged = new Map<string, number>();
  for (const item of hypsWithAcousticScores ?? []) {
    const hyp = isBeamHypothesisTuple(item) ? item[0] : item.text;
    const ac = Number(
      isBeamHypothesisTuple(item) ? item[1] : (item.acoustic_score ?? item.acousticScore ?? item.score)
    );
    const norm = normalizeTranscriptNfc(hyp);
    const prev = merged.get(norm);
    merged.set(norm, prev !== undefined ? lmLogAdd(prev, ac) : ac);
  }
  const lw = Number(lmWeight);
  const wb = Number(wordBonus);
  const ranked: RescoredHypothesis[] = [];
  for (const [text, ac] of merged.entries()) {
    const toks = tokenizeLmText(text);
    const lp = lm && toks.length > 0 ? lm.scoreWords(toks, true) : 0.0;
    ranked.push({
      text,
      score: ac + (lm ? lw * lp : 0.0) + wb * toks.length,
      acoustic_score: ac,
      lm_score: lp,
      word_count: toks.length,
    });
  }
  ranked.sort((a, b) => {
    if (a.score !== b.score) return b.score > a.score ? 1 : -1;
    if (a.acoustic_score !== b.acoustic_score) return b.acoustic_score > a.acoustic_score ? 1 : -1;
    return a.text < b.text ? -1 : a.text > b.text ? 1 : 0;
  });
  return ranked;
}

// ---------------------------------------------------------------------------
// ModifiedKneserNeyLM & Char4GramBackoffLM (1:1 bit-exact port of shobdo/kn_lm.py & web/src/kn_lm.js)
// ---------------------------------------------------------------------------

export const CHAR_BOS = "^" as const;
export const CHAR_EOS = "$" as const;
export const DEFAULT_KN3_LM_WEIGHT = 0.20 as const;
export const DEFAULT_KN3_WORD_BONUS = 0.15 as const;
export const DEFAULT_CHAR_BACKOFF_WEIGHT = 0.70 as const;

export interface Char4GramBackoffLMJson {
  readonly u?: Readonly<Record<string, number>>;
  readonly n2?: Readonly<Record<string, Readonly<Record<string, number>>>>;
  readonly n3?: Readonly<Record<string, Readonly<Record<string, number>>>>;
  readonly n4?: Readonly<Record<string, Readonly<Record<string, number>>>>;
  readonly bo2?: Readonly<Record<string, number>>;
  readonly bo3?: Readonly<Record<string, number>>;
  readonly bo4?: Readonly<Record<string, number>>;
  readonly unk?: number;
  readonly ref?: number;
}

export interface Char4GramBackoffLMOptions {
  readonly unigrams?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly n2?:
    | ReadonlyMap<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>
    | Readonly<Record<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>>
    | null;
  readonly n3?:
    | ReadonlyMap<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>
    | Readonly<Record<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>>
    | null;
  readonly n4?:
    | ReadonlyMap<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>
    | Readonly<Record<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>>
    | null;
  readonly bo2?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly bo3?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly bo4?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly unkCharLogp?: number;
  readonly refAvgLogp?: number;
}

export type KnIndexedPair = readonly [number, number];
export type KnBigramEntry = readonly [number, readonly KnIndexedPair[], number];
export type KnTrigramEntry = readonly [number, number, readonly KnIndexedPair[], number];

export interface ModifiedKneserNeyLMJson {
  readonly schema_version?: number;
  readonly v?: readonly string[];
  readonly u?: readonly KnIndexedPair[];
  readonly b?: readonly KnBigramEntry[];
  readonly t?: readonly KnTrigramEntry[];
  readonly c?: Char4GramBackoffLMJson | null;
  readonly unk?: number;
  readonly tail?: number;
  readonly ceil?: number;
  readonly slope?: number;
  readonly cw?: number;
  readonly d2?: readonly number[];
  readonly d3?: readonly number[];
  readonly meta?: Readonly<Record<string, unknown>>;
}

export interface ModifiedKneserNeyLMOptions {
  readonly unigrams?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly bigrams?:
    | ReadonlyMap<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>
    | Readonly<Record<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>>
    | null;
  readonly backoff2?: ReadonlyMap<string, number> | Readonly<Record<string, number>> | null;
  readonly trigrams?: ReadonlyMap<string, ReadonlyMap<string, ReadonlyMap<string, number>>> | null;
  readonly backoff3?:
    | ReadonlyMap<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>
    | Readonly<Record<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>>
    | null;
  readonly charLm?: Char4GramBackoffLM | Char4GramBackoffLMJson | null;
  readonly unkLogp?: number;
  readonly tailUniLogp?: number;
  readonly oovCeilLogp?: number;
  readonly charSlope?: number;
  readonly defaultCharBackoffWeight?: number;
  readonly discounts2?: readonly number[];
  readonly discounts3?: readonly number[];
  readonly meta?: Readonly<Record<string, unknown>> | null;
}

export interface KnScoreOptions {
  readonly includeEos?: boolean;
  readonly include_eos?: boolean;
  readonly charBackoffWeight?: number | null;
  readonly char_backoff_weight?: number | null;
}

export interface KnRescoreOptions {
  readonly lmWeight?: number;
  readonly lm_weight?: number;
  readonly wordBonus?: number;
  readonly word_bonus?: number;
  readonly charBackoffWeight?: number;
  readonly char_backoff_weight?: number;
  readonly includeEos?: boolean;
  readonly include_eos?: boolean;
}

export interface KnRescoredHypothesis extends RescoredHypothesis {
  readonly oov_count: number;
}

export type EarLanguageModel = CompactBigramLM | ModifiedKneserNeyLM;

const KN_BN_MATRAS: ReadonlySet<string> = new Set("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc\u09d7");
const KN_BN_HASANTA = "\u09cd";
const KN_BN_SIGNS: ReadonlySet<string> = new Set("\u0981\u0982\u0983");

function toNestedFloatMap(
  src:
    | ReadonlyMap<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>
    | Readonly<Record<string, ReadonlyMap<string, number> | Readonly<Record<string, number>>>>
    | null
    | undefined
): Map<string, Map<string, number>> {
  const out = new Map<string, Map<string, number>>();
  if (!src) return out;
  const entries: Iterable<readonly [string, ReadonlyMap<string, number> | Readonly<Record<string, number>>]> =
    src instanceof Map ? src.entries() : Object.entries(src);
  for (const [k, row] of entries) {
    out.set(String(k), toFloatMap(row));
  }
  return out;
}

/** Normalize text with NFC + Bengali nukta canonicalization matching shobdo/kn_lm.py. */
export function normalizeKnText(text: string): string {
  return normalizeTranscriptNfc(text);
}

/** Tokenize NFC+nukta normalized Bangla + Banglish text into KN3 LM word tokens. */
export function tokenizeKnText(text: string): string[] {
  return normalizeKnText(text).toLowerCase().match(LM_TOKEN_RE) ?? [];
}

/** Non-positive structural penalty per char for impossible Bengali CTC glitch clusters. */
export function banglaOrthographyPenaltyPerChar(word: string): number {
  const chars = Array.from(String(word ?? ""));
  const n = chars.length;
  if (n === 0) return -4.0;
  let violations = 0.0;
  const first = chars[0];
  if (KN_BN_MATRAS.has(first) || first === KN_BN_HASANTA || KN_BN_SIGNS.has(first)) violations += 1.5;
  if (chars[n - 1] === KN_BN_HASANTA) violations += 1.0;
  for (let i = 0; i < n - 1; i += 1) {
    const prevC = chars[i];
    const curC = chars[i + 1];
    if (prevC === KN_BN_HASANTA && curC === KN_BN_HASANTA) violations += 2.5;
    else if (KN_BN_MATRAS.has(prevC) && curC === KN_BN_HASANTA) violations += 2.0;
    else if (KN_BN_MATRAS.has(prevC) && KN_BN_MATRAS.has(curC)) violations += 2.0;
    else if (prevC === KN_BN_HASANTA && KN_BN_MATRAS.has(curC)) violations += 2.0;
    else if (KN_BN_SIGNS.has(prevC) && curC === KN_BN_HASANTA) violations += 1.5;
  }
  if (violations <= 0.0) return 0.0;
  return -Math.min(6.0, (2.2 * violations) / Math.max(n, 1));
}

/** Compact 4-gram character backoff LM for OOV Bengali/Banglish word scoring. */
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

  constructor({
    unigrams = null,
    n2 = null,
    n3 = null,
    n4 = null,
    bo2 = null,
    bo3 = null,
    bo4 = null,
    unkCharLogp = -7.5,
    refAvgLogp = -2.2,
  }: Char4GramBackoffLMOptions = {}) {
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
    for (const m of this.n2.values()) n += m.size;
    for (const m of this.n3.values()) n += m.size;
    for (const m of this.n4.values()) n += m.size;
    return n;
  }

  static fromDict(data: Char4GramBackoffLMJson | null | undefined): Char4GramBackoffLM {
    const d = data ?? {};
    return new Char4GramBackoffLM({
      unigrams: d.u,
      n2: d.n2,
      n3: d.n3,
      n4: d.n4,
      bo2: d.bo2,
      bo3: d.bo3,
      bo4: d.bo4,
      unkCharLogp: d.unk ?? -7.5,
      refAvgLogp: d.ref ?? -2.2,
    });
  }

  charLogProb(ch: string, ctx = ""): number {
    let c = Array.from(String(ctx ?? ""));
    if (c.length >= 3) {
      c = c.slice(c.length - 3);
      const k3 = c.join("");
      const row4 = this.n4.get(k3);
      if (row4 !== undefined) {
        const hit = row4.get(ch);
        if (hit !== undefined) return hit;
        return Math.min(0.0, (this.bo4.get(k3) ?? 0.0) + this.charLogProb(ch, c.slice(1).join("")));
      }
      c = c.slice(1);
    }
    if (c.length === 2) {
      const k2 = c.join("");
      const row3 = this.n3.get(k2);
      if (row3 !== undefined) {
        const hit = row3.get(ch);
        if (hit !== undefined) return hit;
        return Math.min(0.0, (this.bo3.get(k2) ?? 0.0) + this.charLogProb(ch, c.slice(1).join("")));
      }
      c = c.slice(1);
    }
    if (c.length === 1) {
      const k1 = c[0];
      const row2 = this.n2.get(k1);
      if (row2 !== undefined) {
        const hit = row2.get(ch);
        if (hit !== undefined) return hit;
        return Math.min(0.0, (this.bo2.get(k1) ?? 0.0) + (this.unigrams.get(ch) ?? this.unkCharLogp));
      }
    }
    return this.unigrams.get(ch) ?? this.unkCharLogp;
  }

  avgWordCharLogProb(word: string, maxOrder: number | { readonly maxOrder?: number; readonly max_order?: number } = 4): number {
    const order = typeof maxOrder === "object" && maxOrder !== null
      ? Number(maxOrder.maxOrder ?? maxOrder.max_order ?? 4)
      : Number(maxOrder);
    const w = normalizeKnText(word).toLowerCase();
    const wChars = Array.from(w);
    if (wChars.length === 0) return this.unkCharLogp;
    const padded = [CHAR_BOS, CHAR_BOS, CHAR_BOS, ...wChars, CHAR_EOS];
    let total = 0.0;
    const nSteps = wChars.length + 1;
    const ctxLen = Math.max(0, Math.min(Math.trunc(order) - 1, 3));
    for (let idx = 3; idx < 3 + nSteps; idx += 1) {
      const ctx = ctxLen > 0 ? padded.slice(idx - ctxLen, idx).join("") : "";
      total += this.charLogProb(padded[idx], ctx);
    }
    return total / nSteps + banglaOrthographyPenaltyPerChar(w);
  }
}

/** Modified Kneser-Ney Interpolated 3-Gram + Character 4-Gram Backoff LM (<1.5 MB .json.gz). */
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
    unigrams = null,
    bigrams = null,
    backoff2 = null,
    trigrams = null,
    backoff3 = null,
    charLm = null,
    unkLogp = -11.5,
    tailUniLogp = -9.5,
    oovCeilLogp = -7.0,
    charSlope = 2.5,
    defaultCharBackoffWeight = DEFAULT_CHAR_BACKOFF_WEIGHT,
    discounts2 = [0.5, 1.0, 1.5],
    discounts3 = [0.5, 1.0, 1.5],
    meta = null,
  }: ModifiedKneserNeyLMOptions = {}) {
    this.unigrams = toFloatMap(unigrams);
    this.bigrams = toNestedFloatMap(bigrams);
    this.backoff2 = toFloatMap(backoff2);
    this.trigrams = new Map<string, Map<string, Map<string, number>>>();
    if (trigrams instanceof Map) {
      for (const [u, byV] of trigrams.entries()) {
        this.trigrams.set(String(u), toNestedFloatMap(byV));
      }
    }
    this.backoff3 = toNestedFloatMap(backoff3);
    this.charLm = charLm instanceof Char4GramBackoffLM ? charLm : Char4GramBackoffLM.fromDict(charLm);
    this.unkLogp = Number(unkLogp);
    this.tailUniLogp = Number(tailUniLogp);
    this.oovCeilLogp = Number(oovCeilLogp);
    this.charSlope = Number(charSlope);
    this.defaultCharBackoffWeight = Number(defaultCharBackoffWeight);
    this.discounts2 = [Number(discounts2[0]), Number(discounts2[1]), Number(discounts2[2])] as const;
    this.discounts3 = [Number(discounts3[0]), Number(discounts3[1]), Number(discounts3[2])] as const;
    this.meta = meta ? { ...meta } : {};
  }

  get vocabSize(): number {
    return this.unigrams.size;
  }

  get bigramCount(): number {
    let n = 0;
    for (const m of this.bigrams.values()) n += m.size;
    return n;
  }

  get trigramCount(): number {
    let n = 0;
    for (const byV of this.trigrams.values()) {
      for (const m of byV.values()) n += m.size;
    }
    return n;
  }

  get charNgramCount(): number {
    return this.charLm.numEntries;
  }

  static fromDict(data: ModifiedKneserNeyLMJson | null | undefined): ModifiedKneserNeyLM {
    const d = data ?? {};
    const vocab = (d.v ?? []).map((w) => String(w));
    const unigrams = new Map<string, number>();
    for (const pair of d.u ?? []) {
      unigrams.set(vocab[Math.trunc(Number(pair[0]))], Number(pair[1]));
    }
    const bigrams = new Map<string, Map<string, number>>();
    const backoff2 = new Map<string, number>();
    for (const entry of d.b ?? []) {
      const v = vocab[Math.trunc(Number(entry[0]))];
      const row = new Map<string, number>();
      for (const pair of entry[1] ?? []) row.set(vocab[Math.trunc(Number(pair[0]))], Number(pair[1]));
      bigrams.set(v, row);
      backoff2.set(v, Number(entry[2]));
    }
    const trigrams = new Map<string, Map<string, Map<string, number>>>();
    const backoff3 = new Map<string, Map<string, number>>();
    for (const entry of d.t ?? []) {
      const u = vocab[Math.trunc(Number(entry[0]))];
      const v = vocab[Math.trunc(Number(entry[1]))];
      const row = new Map<string, number>();
      for (const pair of entry[2] ?? []) row.set(vocab[Math.trunc(Number(pair[0]))], Number(pair[1]));
      let byV = trigrams.get(u);
      if (!byV) {
        byV = new Map<string, Map<string, number>>();
        trigrams.set(u, byV);
      }
      byV.set(v, row);
      let boByV = backoff3.get(u);
      if (!boByV) {
        boByV = new Map<string, number>();
        backoff3.set(u, boByV);
      }
      boByV.set(v, Number(entry[3]));
    }
    return new ModifiedKneserNeyLM({
      unigrams,
      bigrams,
      backoff2,
      trigrams,
      backoff3,
      charLm: Char4GramBackoffLM.fromDict(d.c),
      unkLogp: d.unk ?? -11.5,
      tailUniLogp: d.tail ?? -9.5,
      oovCeilLogp: d.ceil ?? -7.0,
      charSlope: d.slope ?? 2.5,
      defaultCharBackoffWeight: d.cw ?? DEFAULT_CHAR_BACKOFF_WEIGHT,
      discounts2: d.d2 ?? [0.5, 1.0, 1.5],
      discounts3: d.d3 ?? [0.5, 1.0, 1.5],
      meta: d.meta ?? {},
    });
  }

  static fromJSON(raw: string | ModifiedKneserNeyLMJson): ModifiedKneserNeyLM {
    const parsed: ModifiedKneserNeyLMJson =
      typeof raw === "string" ? (JSON.parse(raw) as ModifiedKneserNeyLMJson) : raw;
    return ModifiedKneserNeyLM.fromDict(parsed);
  }

  oovLogProb(
    word: string,
    charBackoffWeight: number | null | { readonly charBackoffWeight?: number | null; readonly char_backoff_weight?: number | null } = null
  ): number {
    const rawCw = typeof charBackoffWeight === "object" && charBackoffWeight !== null
      ? (charBackoffWeight.charBackoffWeight ?? charBackoffWeight.char_backoff_weight ?? null)
      : charBackoffWeight;
    const cw = rawCw === null || rawCw === undefined ? this.defaultCharBackoffWeight : Math.max(0.0, Number(rawCw));
    if (cw <= 0.0 || this.charLm.numEntries === 0) return this.unkLogp;
    const avgClp = this.charLm.avgWordCharLogProb(word);
    const alpha = Math.min(cw, 1.0);
    const baseOov = (1.0 - alpha) * this.unkLogp + alpha * this.tailUniLogp;
    const lp = baseOov + cw * this.charSlope * (avgClp - this.charLm.refAvgLogp);
    const floorLp = this.unkLogp - 8.0;
    const ceilLp = Math.min(this.oovCeilLogp, -0.5);
    return lp < floorLp ? floorLp : lp > ceilLp ? ceilLp : lp;
  }

  unigramLogProb(word: string, charBackoffWeight: number | null = null): number {
    const hit = this.unigrams.get(word);
    return hit !== undefined ? hit : this.oovLogProb(word, charBackoffWeight);
  }

  bigramLogProb(word: string, prev: string | null = null, charBackoffWeight: number | null = null): number {
    if (prev === null || prev === undefined) return this.unigramLogProb(word, charBackoffWeight);
    const row = this.bigrams.get(prev);
    if (row !== undefined) {
      const hit = row.get(word);
      if (hit !== undefined) return hit;
      return Math.min(0.0, (this.backoff2.get(prev) ?? 0.0) + this.unigramLogProb(word, charBackoffWeight));
    }
    return this.unigramLogProb(word, charBackoffWeight);
  }

  wordLogProb(
    word: string,
    prev: string | null = null,
    prev2: string | null = null,
    charBackoffWeight: number | null = null
  ): number {
    if (prev2 !== null && prev2 !== undefined && prev !== null && prev !== undefined) {
      const row3 = this.trigrams.get(prev2)?.get(prev);
      if (row3 !== undefined) {
        const hit3 = row3.get(word);
        if (hit3 !== undefined) return hit3;
        const bo3 = this.backoff3.get(prev2)?.get(prev) ?? 0.0;
        return Math.min(0.0, bo3 + this.bigramLogProb(word, prev, charBackoffWeight));
      }
    }
    return this.bigramLogProb(word, prev, charBackoffWeight);
  }

  scoreWords(
    words: readonly string[] | null | undefined,
    includeEos: boolean | KnScoreOptions = true,
    charBackoffWeight: number | null = null
  ): number {
    let useEos = true;
    let cw: number | null = charBackoffWeight;
    if (typeof includeEos === "object" && includeEos !== null) {
      useEos = (includeEos.includeEos ?? includeEos.include_eos) !== false;
      cw = includeEos.charBackoffWeight ?? includeEos.char_backoff_weight ?? null;
    } else {
      useEos = Boolean(includeEos);
    }
    if (!words || words.length === 0) return 0.0;
    let total = 0.0;
    let p2: string = BOS;
    let p1: string = BOS;
    for (let i = 0; i < words.length; i += 1) {
      total += this.wordLogProb(words[i], p1, p2, cw);
      p2 = p1;
      p1 = words[i];
    }
    return useEos ? total + this.wordLogProb(EOS, p1, p2, cw) : total;
  }

  score(text: string, includeEos: boolean | KnScoreOptions = true, charBackoffWeight: number | null = null): number {
    return this.scoreWords(tokenizeKnText(text), includeEos, charBackoffWeight);
  }

  countOovWords(words: readonly string[] | null | undefined): number {
    let n = 0;
    for (const w of words ?? []) {
      if (!this.unigrams.has(w)) n += 1;
    }
    return n;
  }
}

/** Merge duplicate NFC hypotheses via log-sum-exp and rank with ModifiedKneserNeyLM + char backoff. */
export function rescoreCtcNbestWithKnLm(
  nbestHyps: readonly BeamHypothesis[] | null | undefined,
  lm: Pick<ModifiedKneserNeyLM, "scoreWords" | "countOovWords"> | null | undefined,
  lmWeight: number | KnRescoreOptions = DEFAULT_KN3_LM_WEIGHT,
  wordBonus: number = DEFAULT_KN3_WORD_BONUS,
  charBackoffWeight: number = DEFAULT_CHAR_BACKOFF_WEIGHT,
  includeEos: boolean | { readonly includeEos?: boolean; readonly include_eos?: boolean } = true
): KnRescoredHypothesis[] {
  let lw: number = DEFAULT_KN3_LM_WEIGHT;
  let wb: number = DEFAULT_KN3_WORD_BONUS;
  let cw: number = DEFAULT_CHAR_BACKOFF_WEIGHT;
  let useEos = true;
  if (typeof lmWeight === "object" && lmWeight !== null) {
    lw = Number(lmWeight.lmWeight ?? lmWeight.lm_weight ?? DEFAULT_KN3_LM_WEIGHT);
    wb = Number(lmWeight.wordBonus ?? lmWeight.word_bonus ?? DEFAULT_KN3_WORD_BONUS);
    cw = Number(lmWeight.charBackoffWeight ?? lmWeight.char_backoff_weight ?? DEFAULT_CHAR_BACKOFF_WEIGHT);
    useEos = (lmWeight.includeEos ?? lmWeight.include_eos) !== false;
  } else {
    lw = Number(lmWeight);
    wb = Number(wordBonus);
    cw = Number(charBackoffWeight);
    useEos = typeof includeEos === "object" && includeEos !== null
      ? (includeEos.includeEos ?? includeEos.include_eos) !== false
      : Boolean(includeEos);
  }

  const merged = new Map<string, number>();
  for (const item of nbestHyps ?? []) {
    const hyp = isBeamHypothesisTuple(item) ? item[0] : item.text;
    const ac = Number(
      isBeamHypothesisTuple(item) ? item[1] : (item.acoustic_score ?? item.acousticScore ?? item.score ?? 0.0)
    );
    const norm = normalizeKnText(hyp);
    const prev = merged.get(norm);
    merged.set(norm, prev !== undefined ? lmLogAdd(prev, ac) : ac);
  }

  const ranked: KnRescoredHypothesis[] = [];
  for (const [text, ac] of merged.entries()) {
    const toks = tokenizeKnText(text);
    let lp = 0.0;
    let oovCount = 0;
    if (lm && toks.length > 0) {
      lp = lm.scoreWords(toks, useEos, cw);
      oovCount = typeof lm.countOovWords === "function" ? lm.countOovWords(toks) : 0;
    }
    ranked.push({
      text,
      score: ac + (lm ? lw * lp : 0.0) + wb * toks.length,
      acoustic_score: ac,
      lm_score: lp,
      word_count: toks.length,
      oov_count: oovCount,
    });
  }
  ranked.sort((a, b) => {
    if (a.score !== b.score) return b.score > a.score ? 1 : -1;
    if (a.acoustic_score !== b.acoustic_score) return b.acoustic_score > a.acoustic_score ? 1 : -1;
    return a.text < b.text ? -1 : a.text > b.text ? 1 : 0;
  });
  return ranked;
}

interface DecompressionStreamLike {
  readonly writable: {
    getWriter(): {
      write(chunk: Uint8Array): Promise<void>;
      close(): Promise<void>;
    };
  };
  readonly readable: {
    getReader(): {
      read(): Promise<{ value?: Uint8Array; done: boolean }>;
    };
  };
}

async function gunzipLmBytes(u8: Uint8Array): Promise<Uint8Array> {
  const slice = new Uint8Array(u8.buffer, u8.byteOffset, u8.byteLength);
  const dsCtor = (globalThis as unknown as {
    DecompressionStream?: new (format: string) => DecompressionStreamLike;
  }).DecompressionStream;
  if (typeof dsCtor === "function") {
    const ds = new dsCtor("gzip");
    const writeAll = async (): Promise<void> => {
      const w = ds.writable.getWriter();
      await w.write(slice);
      await w.close();
    };
    const readAll = async (): Promise<Uint8Array> => {
      const r = ds.readable.getReader();
      const chunks: Uint8Array[] = [];
      let total = 0;
      for (;;) {
        const { value, done } = await r.read();
        if (done) break;
        if (value) {
          chunks.push(value);
          total += value.byteLength;
        }
      }
      const out = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) {
        out.set(c, off);
        off += c.byteLength;
      }
      return out;
    };
    const [, out] = await Promise.all([writeAll(), readAll()]);
    return out;
  }
  const zlibSpec: string = "node:zlib";
  const zlibMod = (await import(zlibSpec)) as { gunzipSync(buf: Uint8Array): Uint8Array };
  const out = zlibMod.gunzipSync(slice);
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

/** Auto-decode gzip (.json.gz) or plain JSON bytes into ModifiedKneserNeyLM or CompactBigramLM. */
export async function loadEarLmFromBytes(bytes: ArrayBuffer | ArrayBufferView): Promise<EarLanguageModel> {
  let u8: Uint8Array;
  if (bytes instanceof Uint8Array) u8 = bytes;
  else if (bytes instanceof ArrayBuffer) u8 = new Uint8Array(bytes);
  else if (ArrayBuffer.isView(bytes)) u8 = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  else throw new TypeError("loadEarLmFromBytes expects ArrayBuffer or ArrayBufferView bytes");
  const rawBytes = u8.byteLength >= 2 && u8[0] === 0x1f && u8[1] === 0x8b ? await gunzipLmBytes(u8) : u8;
  const raw = JSON.parse(new TextDecoder("utf-8").decode(rawBytes)) as Record<string, unknown> | null;
  if (raw && (raw.schema_version === 2 || Array.isArray(raw.v))) {
    return ModifiedKneserNeyLM.fromDict(raw as unknown as ModifiedKneserNeyLMJson);
  }
  return CompactBigramLM.fromDict((raw ?? {}) as unknown as CompactBigramLMJson);
}

/** Load and auto-decode a local .json.gz (ModifiedKneserNeyLM) or .json (CompactBigramLM) file in Node.js. */
export async function loadEarLmFile(filePath: string | URL): Promise<EarLanguageModel> {
  const fsSpec: string = "node:fs/promises";
  const fsPromises = (await import(fsSpec)) as { readFile(p: string | URL): Promise<Uint8Array> };
  const rawBytes = await fsPromises.readFile(filePath);
  return loadEarLmFromBytes(rawBytes);
}

// ---------------------------------------------------------------------------
// Zero-dependency typed ShobdoHttpClient (OpenAPI 3.1.0 /v1/* HTTP client)
// ---------------------------------------------------------------------------

export interface ShobdoHttpClientOptions {
  readonly baseUrl?: string;
  readonly fetchFn?: typeof fetch;
  readonly headers?: Readonly<Record<string, string>>;
  readonly apiKey?: string;
  readonly timeoutMs?: number;
}

export interface V1HealthResponse {
  readonly status: string;
  readonly version: string;
  readonly schema_version: string;
  readonly uptime_s: number;
  readonly models_dir: string;
  readonly loaded_modalities: readonly ModalityFamily[];
  readonly available_artifacts: number;
  readonly total_shipped_artifacts: number;
  readonly loopback_only: boolean;
}

export interface ModelArtifact {
  readonly id: string;
  readonly object: "model_artifact";
  readonly owned_by: string;
  readonly family: ModalityFamily;
  readonly variant: string;
  readonly file: string;
  readonly sha256: string;
  readonly bytes: number;
  readonly expected_bytes: number;
  readonly on_disk: boolean;
  readonly under_30mb: boolean;
  readonly conv_integer_nodes: number;
  readonly matmul_nbits_nodes: number;
  readonly ready: boolean;
}

export interface ModelEntry {
  readonly id: string;
  readonly object: "model";
  readonly owned_by: string;
  readonly family: ModalityFamily;
  readonly variant: string;
  readonly file: string | null;
  readonly sha256: string;
  readonly bytes: number;
  readonly total_bytes: number;
  readonly ready: boolean;
  readonly on_disk: boolean;
  readonly under_30mb: boolean;
  readonly conv_integer_nodes: number;
  readonly matmul_nbits_nodes: number;
  readonly artifacts: readonly ModelArtifact[];
}

export interface ModelsListResponse {
  readonly object: "list";
  readonly release_tag: string;
  readonly models_dir: string;
  readonly max_file_bytes: number;
  readonly data: readonly ModelEntry[];
  readonly artifacts: readonly ModelArtifact[];
}

export interface LatencyStats {
  readonly count: number;
  readonly mean: number;
  readonly min: number;
  readonly max: number;
  readonly p50: number;
  readonly p95: number;
  readonly p99: number;
}

export interface EndpointMetrics {
  readonly requests: number;
  readonly errors: number;
  readonly status_codes: Readonly<Record<string, number>>;
  readonly latency_sum_ms: number;
  readonly latency_ms: LatencyStats;
}

export interface MetricsSnapshot {
  readonly status: string;
  readonly version: string;
  readonly schema_version: string;
  readonly uptime_s: number;
  readonly ring_size: number;
  readonly total_requests: number;
  readonly total_errors: number;
  readonly endpoints: Readonly<Record<string, EndpointMetrics>>;
}

export interface OpenApiSpec {
  readonly openapi: string;
  readonly jsonSchemaDialect?: string;
  readonly info: Readonly<Record<string, unknown>>;
  readonly paths: Readonly<Record<string, unknown>>;
  readonly components?: Readonly<Record<string, unknown>>;
  readonly [key: string]: unknown;
}

export interface SpeechRequest {
  readonly input: string;
  readonly model?: string;
  readonly voice?: string;
  readonly speed?: number;
  readonly pitch_shift?: number;
  readonly pitch_range?: number;
  readonly response_format?: "wav";
}

export type TranscriptionResponseFormat = "json" | "text" | "verbose_json";

export interface TranscriptionRequest {
  readonly file: Uint8Array | ArrayBuffer;
  readonly filename?: string;
  readonly contentType?: string;
  readonly model?: string;
  readonly language?: string;
  readonly response_format?: TranscriptionResponseFormat;
  readonly nbest_lm?: boolean;
  readonly lm_weight?: number;
  readonly word_bonus?: number;
  readonly beam_size?: number;
  readonly sample_rate?: number;
  readonly temperature?: number;
  readonly prompt?: string;
  readonly boundary?: string;
}

export interface TranscriptionNBestHypothesis {
  readonly text: string;
  readonly acoustic_score?: number;
  readonly lm_score?: number;
  readonly word_count?: number;
  readonly total_score?: number;
  readonly [key: string]: unknown;
}

export interface TranscriptionResponse {
  readonly text: string;
  readonly language: string;
  readonly model?: string;
  readonly nbest_lm?: boolean;
  readonly lm_rescored?: boolean;
}

export interface TranscriptionVerboseResponse {
  readonly task: "transcribe";
  readonly language: string;
  readonly duration: number;
  readonly text: string;
  readonly model: string;
  readonly audio_bytes: number;
  readonly lm_rescored: boolean;
  readonly segments: readonly Readonly<Record<string, unknown>>[];
  readonly filename?: string;
  readonly nbest_lm?: boolean;
  readonly lm_weight?: number;
  readonly word_bonus?: number;
  readonly beam_size?: number;
  readonly nbest?: readonly TranscriptionNBestHypothesis[];
}

export interface SenseRequest {
  readonly text: string;
  readonly mode?: string;
  readonly beam_size?: number;
  readonly max_new_tokens?: number;
}

export interface SenseResponse {
  readonly output: string;
  readonly mode: string;
}

export interface OcrBinaryRequest {
  readonly image: Uint8Array | ArrayBuffer;
  readonly contentType?: string;
}

export interface OcrBase64Request {
  readonly image_b64: string;
}

export type OcrRequest = OcrBinaryRequest | OcrBase64Request;

export interface OcrLine {
  readonly text: string;
  readonly conf?: number;
  readonly box?: readonly [number, number, number, number];
  readonly [key: string]: unknown;
}

export interface OcrResponse {
  readonly lines: readonly OcrLine[];
  readonly text: string;
}

export interface PipelineRepairDecision {
  readonly accepted?: boolean;
  readonly applied?: boolean;
  readonly bypassed?: boolean;
  readonly reason?: string;
  readonly mode?: string | null;
  readonly confidence?: number | null;
  readonly [key: string]: unknown;
}

export interface SpeechToSpeechRequest {
  readonly audio?: Uint8Array | ArrayBuffer;
  readonly audio_b64?: string;
  readonly sample_rate?: number;
  readonly sense_mode?: string | null;
  readonly voice?: string;
  readonly speed?: number;
  readonly use_repair_guard?: boolean;
  readonly response_format?: "json" | "wav";
}

export interface SpeechToSpeechResponse {
  readonly ear_text: string;
  readonly sense_text: string;
  readonly sample_rate: number;
  readonly audio_wav_b64: string;
  readonly audio_bytes: number;
  readonly sense_loaded: boolean;
  readonly repair_decision?: PipelineRepairDecision;
}

export interface OcrToSpeechRequest {
  readonly image?: Uint8Array | ArrayBuffer;
  readonly image_b64?: string;
  readonly sense_mode?: string | null;
  readonly conf_threshold?: number;
  readonly voice?: string;
  readonly speed?: number;
  readonly force_sense?: boolean;
  readonly use_repair_guard?: boolean;
  readonly response_format?: "json" | "wav";
}

export interface OcrToSpeechResponse {
  readonly lines: readonly OcrLine[];
  readonly raw_text: string;
  readonly text: string;
  readonly sample_rate: number;
  readonly audio_wav_b64: string;
  readonly audio_bytes: number;
  readonly sense_loaded: boolean;
  readonly repair_decisions?: readonly PipelineRepairDecision[];
  readonly repair_decision?: PipelineRepairDecision;
}

export interface MultipartField {
  readonly name: string;
  readonly value: string | Uint8Array | ArrayBuffer;
  readonly filename?: string;
  readonly contentType?: string;
}

export interface BuiltMultipartBody {
  readonly contentType: string;
  readonly boundary: string;
  readonly body: Uint8Array;
}

/** Structured HTTP error thrown by ShobdoHttpClient on non-2xx responses. */
export class ShobdoHttpError extends Error {
  public readonly status: number;
  public readonly endpoint: string;
  public readonly bodyText: string;
  public readonly errorDetail: string;
  public readonly missingEngines?: readonly string[];

  constructor(
    status: number,
    endpoint: string,
    errorDetail: string,
    bodyText = "",
    missingEngines?: readonly string[]
  ) {
    super(`Shobdo HTTP ${status} on ${endpoint}: ${errorDetail}`);
    this.name = "ShobdoHttpError";
    this.status = status;
    this.endpoint = endpoint;
    this.bodyText = bodyText;
    this.errorDetail = errorDetail;
    if (missingEngines !== undefined) {
      this.missingEngines = missingEngines;
    }
  }
}

const B64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const UTF8_ENCODER = new TextEncoder();
let multipartCounter = 0;

function toUint8ArrayView(input: Uint8Array | ArrayBuffer): Uint8Array {
  return input instanceof Uint8Array ? input : new Uint8Array(input);
}

function bytesToBase64(bytes: Uint8Array): string {
  const len = bytes.byteLength;
  if (len === 0) return "";
  const chunks: string[] = [];
  for (let i = 0; i < len; i += 3) {
    const b0 = bytes[i];
    const hasB1 = i + 1 < len;
    const hasB2 = i + 2 < len;
    const b1 = hasB1 ? bytes[i + 1] : 0;
    const b2 = hasB2 ? bytes[i + 2] : 0;
    const triple = (b0 << 16) | (b1 << 8) | b2;
    chunks.push(
      B64_ALPHABET[(triple >>> 18) & 0x3f] +
        B64_ALPHABET[(triple >>> 12) & 0x3f] +
        (hasB1 ? B64_ALPHABET[(triple >>> 6) & 0x3f] : "=") +
        (hasB2 ? B64_ALPHABET[triple & 0x3f] : "=")
    );
  }
  return chunks.join("");
}

function bytesContainSubsequence(haystack: Uint8Array, needle: Uint8Array): boolean {
  if (needle.byteLength === 0 || needle.byteLength > haystack.byteLength) return false;
  outer: for (let i = 0; i <= haystack.byteLength - needle.byteLength; i += 1) {
    for (let j = 0; j < needle.byteLength; j += 1) {
      if (haystack[i + j] !== needle[j]) continue outer;
    }
    return true;
  }
  return false;
}

function escapeQuotedHeaderParam(value: string, label: string): string {
  if (/[\r\n\0]/.test(value)) {
    throw new RangeError(`Invalid control character in multipart ${label}`);
  }
  return value.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
}

function sanitizeHeaderValue(value: string, label: string): string {
  const trimmed = value.trim();
  if (!trimmed || /[\r\n\0]/.test(trimmed)) {
    throw new RangeError(`Invalid multipart ${label} header value`);
  }
  return trimmed;
}

function validateBoundary(boundary: string): string {
  if (!boundary || boundary.length > 200 || boundary.endsWith(" ")) {
    throw new RangeError(`Invalid multipart boundary length or trailing space: ${JSON.stringify(boundary)}`);
  }
  for (let i = 0; i < boundary.length; i += 1) {
    const code = boundary.charCodeAt(i);
    if (code < 0x21 || code > 0x7e || boundary[i] === '"' || boundary[i] === ";") {
      throw new RangeError(`Invalid multipart boundary character in ${JSON.stringify(boundary)}`);
    }
  }
  return boundary;
}

function generateMultipartBoundary(payloads: readonly Uint8Array[]): string {
  for (let attempt = 0; attempt < 8; attempt += 1) {
    let token = "";
    if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
      const rnd = new Uint8Array(12);
      crypto.getRandomValues(rnd);
      token = Array.from(rnd, (b) => b.toString(16).padStart(2, "0")).join("");
    } else {
      multipartCounter += 1;
      token = `${Date.now().toString(16)}${multipartCounter.toString(16).padStart(8, "0")}`;
    }
    const candidate = `----ShobdoBoundary${token}`;
    const needle = UTF8_ENCODER.encode(candidate);
    if (!payloads.some((p) => bytesContainSubsequence(p, needle))) {
      return candidate;
    }
  }
  throw new Error("Failed to generate collision-free multipart boundary");
}

/** Build an RFC-7578 `multipart/form-data` binary payload with validated headers and boundary framing. */
export function buildMultipartFormData(
  fields: readonly MultipartField[],
  boundary?: string
): BuiltMultipartBody {
  const encodedValues: Uint8Array[] = fields.map((f) =>
    typeof f.value === "string" ? UTF8_ENCODER.encode(f.value) : toUint8ArrayView(f.value)
  );
  const resolvedBoundary = boundary !== undefined
    ? validateBoundary(boundary)
    : generateMultipartBoundary(encodedValues);

  const chunks: Uint8Array[] = [];
  const crlf = UTF8_ENCODER.encode("\r\n");

  for (let i = 0; i < fields.length; i += 1) {
    const field = fields[i];
    if (!field.name || !field.name.trim()) {
      throw new RangeError("Multipart field 'name' must be a non-empty string");
    }
    let headerText =
      `--${resolvedBoundary}\r\n` +
      `Content-Disposition: form-data; name="${escapeQuotedHeaderParam(field.name, "name")}"`;
    if (field.filename !== undefined) {
      headerText += `; filename="${escapeQuotedHeaderParam(field.filename, "filename")}"`;
    }
    headerText += "\r\n";
    if (field.contentType !== undefined) {
      headerText += `Content-Type: ${sanitizeHeaderValue(field.contentType, "Content-Type")}\r\n`;
    }
    headerText += "\r\n";

    chunks.push(UTF8_ENCODER.encode(headerText));
    chunks.push(encodedValues[i]);
    chunks.push(crlf);
  }
  chunks.push(UTF8_ENCODER.encode(`--${resolvedBoundary}--\r\n`));

  let totalBytes = 0;
  for (const c of chunks) totalBytes += c.byteLength;
  const body = new Uint8Array(totalBytes);
  let offset = 0;
  for (const c of chunks) {
    body.set(c, offset);
    offset += c.byteLength;
  }

  return {
    contentType: `multipart/form-data; boundary=${resolvedBoundary}`,
    boundary: resolvedBoundary,
    body,
  };
}

/** Zero-dependency typed Fetch API client for all Shobdo `/v1/*` OpenAI-compatible & pipeline endpoints. */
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

  private async request(
    endpoint: string,
    init: {
      readonly method: "GET" | "POST";
      readonly headers?: Readonly<Record<string, string>>;
      readonly body?: string | Uint8Array;
    }
  ): Promise<Response> {
    const fetchImpl = this.fetchFn ?? globalThis.fetch;
    if (typeof fetchImpl !== "function") {
      throw new Error("Fetch API is unavailable; pass options.fetchFn to ShobdoHttpClient");
    }

    const headers: Record<string, string> = { ...this.defaultHeaders };
    if (this.apiKey && !Object.keys(headers).some((k) => k.toLowerCase() === "authorization")) {
      headers["Authorization"] = `Bearer ${this.apiKey}`;
    }
    if (init.headers) {
      for (const [k, v] of Object.entries(init.headers)) {
        headers[k] = v;
      }
    }

    let controller: AbortController | undefined;
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (this.timeoutMs !== undefined && this.timeoutMs > 0 && typeof AbortController !== "undefined") {
      controller = new AbortController();
      timer = setTimeout(() => controller?.abort(), this.timeoutMs);
    }

    try {
      const reqInit: RequestInit = {
        method: init.method,
        headers,
        ...(init.body !== undefined
          ? { body: typeof init.body === "string" ? init.body : new Uint8Array(init.body) }
          : {}),
        ...(controller ? { signal: controller.signal } : {}),
      };
      const res = await fetchImpl(`${this.baseUrl}${endpoint}`, reqInit);
      if (!res.ok) {
        let bodyText = "";
        try {
          bodyText = await res.text();
        } catch {
          bodyText = "";
        }
        let detail = bodyText.trim() || res.statusText || "Request failed";
        let missingEngines: string[] | undefined;
        if (bodyText) {
          try {
            const parsed = JSON.parse(bodyText) as Record<string, unknown>;
            if (parsed && typeof parsed === "object" && typeof parsed.error === "string") {
              detail = parsed.error;
            }
            if (parsed && typeof parsed === "object" && Array.isArray(parsed.missing_engines)) {
              missingEngines = parsed.missing_engines.map((m) => String(m));
            }
          } catch {
            // Keep raw text detail for non-JSON error bodies
          }
        }
        throw new ShobdoHttpError(res.status, endpoint, detail, bodyText, missingEngines);
      }
      return res;
    } finally {
      if (timer !== undefined) clearTimeout(timer);
    }
  }

  /** GET /v1/health - Detailed readiness and model-store probe. */
  async health(): Promise<V1HealthResponse> {
    const res = await this.request("/v1/health", { method: "GET" });
    return (await res.json()) as V1HealthResponse;
  }

  /** GET /v1/models - List shipped Shobdo modalities and ONNX shards. */
  async models(): Promise<ModelsListResponse> {
    const res = await this.request("/v1/models", { method: "GET" });
    return (await res.json()) as ModelsListResponse;
  }

  /** GET /v1/metrics - Read bounded ring-buffer server metrics as JSON or Prometheus text. */
  async metrics(format?: "json"): Promise<MetricsSnapshot>;
  async metrics(format: "prometheus"): Promise<string>;
  async metrics(format?: "json" | "prometheus"): Promise<MetricsSnapshot | string>;
  async metrics(format?: "json" | "prometheus"): Promise<MetricsSnapshot | string> {
    if (format === "prometheus") {
      const res = await this.request("/v1/metrics?format=prometheus", { method: "GET" });
      return res.text();
    }
    const res = await this.request("/v1/metrics", { method: "GET" });
    return (await res.json()) as MetricsSnapshot;
  }

  /** GET /v1/openapi.json - Fetch live OpenAPI 3.1.0 specification. */
  async openapi(): Promise<OpenApiSpec> {
    const res = await this.request("/v1/openapi.json", { method: "GET" });
    return (await res.json()) as OpenApiSpec;
  }

  /** POST /v1/audio/speech - Synthesize 24 kHz PCM16 WAV speech bytes. */
  async speech(request: SpeechRequest): Promise<Uint8Array> {
    const input = String(request.input ?? "");
    if (!input.trim()) {
      throw new RangeError("Speech 'input' text must be non-empty");
    }
    if (request.speed !== undefined && (!Number.isFinite(request.speed) || request.speed <= 0)) {
      throw new RangeError(`Speech 'speed' must be a finite number > 0, got ${request.speed}`);
    }
    const payload: Record<string, unknown> = { input };
    if (request.model !== undefined) payload.model = request.model;
    if (request.voice !== undefined) payload.voice = request.voice;
    if (request.speed !== undefined) payload.speed = request.speed;
    if (request.pitch_shift !== undefined) payload.pitch_shift = request.pitch_shift;
    if (request.pitch_range !== undefined) payload.pitch_range = request.pitch_range;
    if (request.response_format !== undefined) payload.response_format = request.response_format;

    const res = await this.request("/v1/audio/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return new Uint8Array(await res.arrayBuffer());
  }

  /** POST /v1/audio/transcriptions - Transcribe Bangla audio via RFC-7578 multipart/form-data. */
  async transcriptions(request: TranscriptionRequest & { readonly response_format: "text" }): Promise<string>;
  async transcriptions(
    request: TranscriptionRequest & { readonly response_format: "verbose_json" }
  ): Promise<TranscriptionVerboseResponse>;
  async transcriptions(
    request: TranscriptionRequest & { readonly response_format?: "json" }
  ): Promise<TranscriptionResponse>;
  async transcriptions(
    request: TranscriptionRequest
  ): Promise<TranscriptionResponse | TranscriptionVerboseResponse | string>;
  async transcriptions(
    request: TranscriptionRequest
  ): Promise<TranscriptionResponse | TranscriptionVerboseResponse | string> {
    const fileBytes = toUint8ArrayView(request.file);
    if (fileBytes.byteLength === 0) {
      throw new RangeError("Transcription 'file' audio payload must be non-empty");
    }
    if (request.lm_weight !== undefined && !Number.isFinite(request.lm_weight)) {
      throw new RangeError(`Transcription 'lm_weight' must be finite, got ${request.lm_weight}`);
    }
    if (request.word_bonus !== undefined && !Number.isFinite(request.word_bonus)) {
      throw new RangeError(`Transcription 'word_bonus' must be finite, got ${request.word_bonus}`);
    }
    if (request.beam_size !== undefined && (!Number.isInteger(request.beam_size) || request.beam_size < 1)) {
      throw new RangeError(`Transcription 'beam_size' must be a positive integer, got ${request.beam_size}`);
    }
    if (request.sample_rate !== undefined && (!Number.isInteger(request.sample_rate) || request.sample_rate < 1)) {
      throw new RangeError(`Transcription 'sample_rate' must be a positive integer, got ${request.sample_rate}`);
    }
    if (request.temperature !== undefined && (!Number.isFinite(request.temperature) || request.temperature < 0)) {
      throw new RangeError(`Transcription 'temperature' must be finite >= 0, got ${request.temperature}`);
    }

    const fields: MultipartField[] = [
      {
        name: "file",
        value: fileBytes,
        filename: request.filename ?? "audio.wav",
        contentType: request.contentType ?? "audio/wav",
      },
    ];
    if (request.model !== undefined) fields.push({ name: "model", value: request.model });
    if (request.language !== undefined) fields.push({ name: "language", value: request.language });
    if (request.response_format !== undefined) {
      fields.push({ name: "response_format", value: request.response_format });
    }
    if (request.nbest_lm !== undefined) {
      fields.push({ name: "nbest_lm", value: request.nbest_lm ? "true" : "false" });
    }
    if (request.lm_weight !== undefined) {
      fields.push({ name: "lm_weight", value: String(request.lm_weight) });
    }
    if (request.word_bonus !== undefined) {
      fields.push({ name: "word_bonus", value: String(request.word_bonus) });
    }
    if (request.beam_size !== undefined) {
      fields.push({ name: "beam_size", value: String(request.beam_size) });
    }
    if (request.sample_rate !== undefined) {
      fields.push({ name: "sample_rate", value: String(request.sample_rate) });
    }
    if (request.temperature !== undefined) {
      fields.push({ name: "temperature", value: String(request.temperature) });
    }
    if (request.prompt !== undefined) {
      fields.push({ name: "prompt", value: request.prompt });
    }

    const mp = buildMultipartFormData(fields, request.boundary);
    const res = await this.request("/v1/audio/transcriptions", {
      method: "POST",
      headers: { "Content-Type": mp.contentType },
      body: mp.body,
    });
    if (request.response_format === "text") {
      return res.text();
    }
    return (await res.json()) as TranscriptionResponse | TranscriptionVerboseResponse;
  }

  /** POST /v1/sense - Run Shobdo Sense multi-task Bangla text model. */
  async sense(request: SenseRequest): Promise<SenseResponse> {
    const payload: Record<string, unknown> = {
      text: request.text,
      mode: request.mode ?? "<bn>",
    };
    if (request.beam_size !== undefined) payload.beam_size = request.beam_size;
    if (request.max_new_tokens !== undefined) payload.max_new_tokens = request.max_new_tokens;

    const res = await this.request("/v1/sense", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return (await res.json()) as SenseResponse;
  }

  /** POST /v1/ocr - Recognize Bangla text lines from raw image bytes or base64 JSON. */
  async ocr(request: OcrRequest | Uint8Array | ArrayBuffer): Promise<OcrResponse> {
    if (request instanceof Uint8Array || request instanceof ArrayBuffer) {
      const bytes = toUint8ArrayView(request);
      if (bytes.byteLength === 0) throw new RangeError("OCR image payload must be non-empty");
      const res = await this.request("/v1/ocr", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: bytes,
      });
      return (await res.json()) as OcrResponse;
    }
    if ("image" in request) {
      const bytes = toUint8ArrayView(request.image);
      if (bytes.byteLength === 0) throw new RangeError("OCR image payload must be non-empty");
      const res = await this.request("/v1/ocr", {
        method: "POST",
        headers: { "Content-Type": request.contentType ?? "application/octet-stream" },
        body: bytes,
      });
      return (await res.json()) as OcrResponse;
    }
    if (!request.image_b64 || !request.image_b64.trim()) {
      throw new RangeError("OCR 'image_b64' string must be non-empty");
    }
    const res = await this.request("/v1/ocr", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: request.image_b64 }),
    });
    return (await res.json()) as OcrResponse;
  }

  /** POST /v1/pipeline/speech-to-speech - Run Ear -> CalibratedRepairGuard -> Sense -> Voice pipeline. */
  async speechToSpeech(request: SpeechToSpeechRequest & { readonly response_format: "wav" }): Promise<Uint8Array>;
  async speechToSpeech(
    request: SpeechToSpeechRequest & { readonly response_format?: "json" }
  ): Promise<SpeechToSpeechResponse>;
  async speechToSpeech(request: SpeechToSpeechRequest): Promise<SpeechToSpeechResponse | Uint8Array>;
  async speechToSpeech(request: SpeechToSpeechRequest): Promise<SpeechToSpeechResponse | Uint8Array> {
    let audioB64 = request.audio_b64;
    if (audioB64 === undefined && request.audio !== undefined) {
      const bytes = toUint8ArrayView(request.audio);
      if (bytes.byteLength === 0) throw new RangeError("Speech-to-speech 'audio' payload must be non-empty");
      audioB64 = bytesToBase64(bytes);
    }
    if (!audioB64 || !audioB64.trim()) {
      throw new RangeError("Speech-to-speech requires non-empty 'audio' bytes or 'audio_b64'");
    }
    const payload: Record<string, unknown> = { audio_b64: audioB64 };
    if (request.sample_rate !== undefined) payload.sample_rate = request.sample_rate;
    if (request.sense_mode !== undefined) payload.sense_mode = request.sense_mode;
    if (request.voice !== undefined) payload.voice = request.voice;
    if (request.speed !== undefined) payload.speed = request.speed;
    if (request.use_repair_guard !== undefined) payload.use_repair_guard = request.use_repair_guard;
    if (request.response_format !== undefined) payload.response_format = request.response_format;

    const res = await this.request("/v1/pipeline/speech-to-speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (request.response_format === "wav") {
      return new Uint8Array(await res.arrayBuffer());
    }
    return (await res.json()) as SpeechToSpeechResponse;
  }

  /** POST /v1/pipeline/ocr-to-speech - Run Read -> CalibratedRepairGuard -> Sense -> Voice pipeline. */
  async ocrToSpeech(request: OcrToSpeechRequest & { readonly response_format: "wav" }): Promise<Uint8Array>;
  async ocrToSpeech(
    request: OcrToSpeechRequest & { readonly response_format?: "json" }
  ): Promise<OcrToSpeechResponse>;
  async ocrToSpeech(request: OcrToSpeechRequest): Promise<OcrToSpeechResponse | Uint8Array>;
  async ocrToSpeech(request: OcrToSpeechRequest): Promise<OcrToSpeechResponse | Uint8Array> {
    let imageB64 = request.image_b64;
    if (imageB64 === undefined && request.image !== undefined) {
      const bytes = toUint8ArrayView(request.image);
      if (bytes.byteLength === 0) throw new RangeError("OCR-to-speech 'image' payload must be non-empty");
      imageB64 = bytesToBase64(bytes);
    }
    if (!imageB64 || !imageB64.trim()) {
      throw new RangeError("OCR-to-speech requires non-empty 'image' bytes or 'image_b64'");
    }
    const payload: Record<string, unknown> = { image_b64: imageB64 };
    if (request.sense_mode !== undefined) payload.sense_mode = request.sense_mode;
    if (request.conf_threshold !== undefined) payload.conf_threshold = request.conf_threshold;
    if (request.voice !== undefined) payload.voice = request.voice;
    if (request.speed !== undefined) payload.speed = request.speed;
    if (request.force_sense !== undefined) payload.force_sense = request.force_sense;
    if (request.use_repair_guard !== undefined) payload.use_repair_guard = request.use_repair_guard;
    if (request.response_format !== undefined) payload.response_format = request.response_format;

    const res = await this.request("/v1/pipeline/ocr-to-speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (request.response_format === "wav") {
      return new Uint8Array(await res.arrayBuffer());
    }
    return (await res.json()) as OcrToSpeechResponse;
  }

  /** POST /v1/sense/stream - Async generator yielding live SSE chunk and done events. */
  async *senseStream(request: {
    readonly text: string;
    readonly mode?: string;
    readonly beam_size?: number;
    readonly chunk_chars?: number;
    readonly overlap_chars?: number;
  }): AsyncGenerator<SseEvent, void, void> {
    if (!request.text || !request.text.trim()) {
      throw new RangeError("senseStream requires non-empty 'text'");
    }
    const res = await this.request("/v1/sense/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(request),
    });
    const txt = await res.text();
    for (const ev of parseSseText(txt)) {
      yield ev;
    }
  }

  /** POST /v1/audio/speech/stream - Async generator yielding sentence-segmented SSE audio_chunk and done events. */
  async *speechStream(request: {
    readonly input: string;
    readonly voice?: string;
    readonly speed?: number;
    readonly max_chunk_chars?: number;
    readonly format?: "wav" | "pcm16";
  }): AsyncGenerator<SseEvent, void, void> {
    if (!request.input || !request.input.trim()) {
      throw new RangeError("speechStream requires non-empty 'input'");
    }
    const res = await this.request("/v1/audio/speech/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(request),
    });
    const txt = await res.text();
    for (const ev of parseSseText(txt)) {
      yield ev;
    }
  }
}

export interface SseEvent {
  readonly event: string;
  readonly id?: string;
  readonly data: unknown;
}

/** Parse RFC-8895 Server-Sent Events UTF-8 text into structured event records. */
export function parseSseText(raw: string): SseEvent[] {
  const out: SseEvent[] = [];
  let eventName = "message";
  let eventId: string | undefined = undefined;
  let dataLines: string[] = [];

  const flush = (): void => {
    if (dataLines.length === 0 && eventId === undefined && eventName === "message") return;
    const joined = dataLines.join("\n");
    let parsed: unknown = joined;
    if (joined) {
      try {
        parsed = JSON.parse(joined);
      } catch {
        parsed = joined;
      }
    }
    out.push(eventId !== undefined ? { event: eventName, id: eventId, data: parsed } : { event: eventName, data: parsed });
    eventName = "message";
    eventId = undefined;
    dataLines = [];
  };

  for (const rawLine of String(raw ?? "").split(/\r?\n/)) {
    if (rawLine === "") {
      flush();
      continue;
    }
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
