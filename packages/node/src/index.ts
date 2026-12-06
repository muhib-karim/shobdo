/**
 * @shobdo/node - Node.js local ONNX inference client, fail-closed HTTPS mirror allowlist,
 * manifest v2 4-modality resolver, and SHA-256 verification helpers.
 */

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
