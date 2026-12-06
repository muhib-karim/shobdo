/**
 * @shobdo/phonology - Zero-dependency Bengali text normalization & Phonology v2.0 G2P.
 * Mirrors shobdo_norm/ and shobdo_voice/text.py bit-for-bit.
 */

export interface PhonemizeOptions {
  readonly mode?: "phonological" | "naive";
  readonly rules?: "v1" | "v2";
  readonly schema?: 1 | 2;
  readonly normalize?: boolean;
}

export interface PhonemizedResult {
  readonly symbols: readonly string[];
  readonly ids: readonly number[];
  readonly weights: readonly number[];
  /** @deprecated Alias kept for backward compatibility; prefer `weights` (matches web/src/phonology.js). */
  readonly weight?: readonly number[];
  readonly unknown: readonly string[];
}

export interface NormalizationResult {
  readonly input: string;
  readonly normalized: string;
  readonly schemaVersion: 1 | 2;
}

export const SHOBDO_SCHEMA_VERSION = 2 as const;
export const VOICE_V1_VOCAB_SIZE = 46 as const;
export const VOICE_V2_VOCAB_SIZE = 67 as const;
export const SENSE_V1_VOCAB_SIZE = 187 as const;
export const SENSE_V2_VOCAB_SIZE = 197 as const;

export const ALLOWED_SENSE_MODES = [
  "<bn>",
  "<mix>",
  "<dialect>",
  "<fix>",
  "<roman>",
  "<norm>",
  "<g2p>",
  "<en>",
  "<register>",
  "<punct>",
] as const;

export type SenseMode = (typeof ALLOWED_SENSE_MODES)[number];

/** Canonical NFC normalization with nukta recomposition for Bengali Unicode. */
export function canonicalBanglaNfc(text: string): string {
  const nfc = String(text ?? "").normalize("NFC");
  if (!nfc.includes("\u09bc")) return nfc;
  return nfc
    .replaceAll("\u09a1\u09bc", "\u09dc")
    .replaceAll("\u09a2\u09bc", "\u09dd")
    .replaceAll("\u09af\u09bc", "\u09df");
}

/** Validate token IDs fail-closed against schema v1 (46) or v2 (67) bounds. */
export function validateSchemaIds(ids: readonly number[], expectedSchema: 1 | 2 = 2): void {
  const maxId = expectedSchema === 1 ? VOICE_V1_VOCAB_SIZE : VOICE_V2_VOCAB_SIZE;
  for (let i = 0; i < ids.length; i += 1) {
    const id = ids[i];
    if (!Number.isInteger(id) || id < 0 || id >= maxId) {
      throw new RangeError(`Token ID ${id} at index ${i} out of bounds for schema v${expectedSchema} [0, ${maxId})`);
    }
  }
}
