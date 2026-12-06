/**
 * @shobdo/web - Strict TypeScript browser contract for Shobdo 4-modality edge inference.
 */

export type ModalityFamily = "voice" | "sense" | "ear" | "read";

export interface ManifestFileEntry {
  readonly filename: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly url: string;
  readonly release_url?: string;
}

export interface ModelManifestV2 {
  readonly schema_version: 2;
  readonly release_tag: string;
  readonly license: "Apache-2.0";
  readonly max_file_bytes: number;
  readonly families: Record<string, Record<string, { readonly files: readonly ManifestFileEntry[] }>>;
}

export interface ShobdoWorkerRequest {
  readonly id: string;
  readonly lane: "audio" | "vision_text";
  readonly action: "voice.speak" | "ear.chunk" | "sense.run" | "read.ocr";
  readonly payload: Record<string, unknown>;
}

export interface ShobdoWorkerResponse {
  readonly id: string;
  readonly ok: boolean;
  readonly result?: Record<string, unknown>;
  readonly error?: string;
}

export const MAX_EDGE_ONNX_BYTES = 30_000_000 as const;

/** Verify SHA-256 hex digest using Web Crypto SubtleCrypto (fail-closed). */
export async function verifySha256Hex(buffer: ArrayBuffer, expectedHex: string): Promise<boolean> {
  if (!expectedHex || expectedHex.length !== 64) return false;
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  const actual = Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
  return actual === expectedHex.toLowerCase();
}
