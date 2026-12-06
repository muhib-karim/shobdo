/**
 * @shobdo/web - Strict TypeScript browser contract for Shobdo 4-modality edge inference.
 */

export type ModalityFamily = "voice" | "sense" | "ear" | "read";

export type WorkerLane = "laneA" | "laneB";

export type ShobdoWorkerRequestType =
  | "INIT"
  | "LOAD_MODEL"
  | "RUN_VOICE_STREAM"
  | "RUN_EAR_CHUNK"
  | "RUN_SENSE"
  | "RUN_READ_OCR"
  | "CANCEL";

export type ShobdoWorkerResponseType =
  | "INIT_OK"
  | "BACKEND_NOTICE"
  | "MODEL_READY"
  | "DOWNLOAD_PROGRESS"
  | "VOICE_CHUNK"
  | "SENSE_TOKEN"
  | "EAR_PARTIAL"
  | "DONE"
  | "ERROR";

export interface ManifestFileEntry {
  readonly filename: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly url: string;
  readonly hf_url?: string;
  readonly release_url?: string;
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

export interface ShobdoWorkerRequest {
  readonly reqId: number;
  readonly lane: WorkerLane;
  readonly type: ShobdoWorkerRequestType;
  readonly ts?: number;
  readonly targetReqId?: number;
  readonly modelId?: string;
  readonly payload?: Record<string, unknown>;
}

export interface ShobdoWorkerResponse {
  readonly reqId: number;
  readonly type: ShobdoWorkerResponseType;
  readonly ts?: number;
  readonly ok?: boolean;
  readonly modelId?: string;
  readonly code?: string;
  readonly message?: string;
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
