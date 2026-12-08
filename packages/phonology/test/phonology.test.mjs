import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../../..");

async function loadPackage() {
  const entry = process.env.SHOBDO_PHONOLOGY_ENTRY;
  if (entry) return import(pathToFileURL(entry).href);
  const distPath = path.resolve(__dirname, "../dist/index.js");
  if (fs.existsSync(distPath)) return import(pathToFileURL(distPath).href);
  return import(pathToFileURL(path.resolve(__dirname, "../src/index.ts")).href);
}

const pkg = await loadPackage();

function readJson(relPath) {
  return JSON.parse(fs.readFileSync(path.join(REPO_ROOT, relPath), "utf8"));
}

test("@shobdo/phonology: schema v1 & v2 symbol tables match schemas/symbols.json and model sidecars", () => {
  const symbolsSchema = readJson("schemas/symbols.json");
  const voiceV1Meta = readJson("web/models/shobdo-voice-v0.1.json");
  const voiceV1LiteMeta = readJson("web/models/shobdo-voice-lite-v0.1.json");
  const voiceV2LiteMeta = readJson("web/models/shobdo-voice-v2-lite-int8.json");
  const voiceV2ProMeta = readJson("web/models/shobdo-voice-v2-pro-int8.json");
  const senseMeta = readJson("web/models/shobdo-sense-meta.json");

  assert.equal(pkg.SHOBDO_SCHEMA_VERSION, 2);
  assert.equal(pkg.VOICE_V1_VOCAB_SIZE, 46);
  assert.equal(pkg.VOICE_V2_VOCAB_SIZE, 67);
  assert.equal(pkg.SENSE_V1_VOCAB_SIZE, 187);
  assert.equal(pkg.SENSE_V2_VOCAB_SIZE, 197);

  assert.equal(pkg.VOICE_SYMBOLS_V1.length, 46);
  assert.equal(pkg.VOICE_SYMBOLS_V2.length, 67);
  assert.deepEqual([...pkg.VOICE_SYMBOLS_V1], symbolsSchema.voice.v1);
  assert.deepEqual([...pkg.VOICE_SYMBOLS_V1], voiceV1Meta.symbols);
  assert.deepEqual([...pkg.VOICE_SYMBOLS_V1], voiceV1LiteMeta.symbols);
  assert.deepEqual([...pkg.VOICE_SYMBOLS_V2], symbolsSchema.voice.v2);
  assert.deepEqual([...pkg.VOICE_SYMBOLS_V2], voiceV2LiteMeta.symbols);
  assert.deepEqual([...pkg.VOICE_SYMBOLS_V2], voiceV2ProMeta.symbols);
  // Strict append-only invariant
  assert.deepEqual(pkg.VOICE_SYMBOLS_V2.slice(0, 46), [...pkg.VOICE_SYMBOLS_V1]);

  assert.equal(pkg.SENSE_SYMBOLS_V1.length, 187);
  assert.equal(pkg.SENSE_SYMBOLS_V2.length, 197);
  assert.deepEqual([...pkg.SENSE_SYMBOLS_V1], symbolsSchema.sense.v1);
  assert.deepEqual([...pkg.SENSE_SYMBOLS_V2], symbolsSchema.sense.v2);
  const senseSchema = Number(senseMeta.frontend?.version || 1);
  assert.deepEqual(
    senseSchema >= 2 ? [...pkg.SENSE_SYMBOLS_V2] : [...pkg.SENSE_SYMBOLS_V1],
    senseMeta.frontend.symbols,
  );
  assert.deepEqual(pkg.SENSE_SYMBOLS_V2.slice(0, 187), [...pkg.SENSE_SYMBOLS_V1]);

  assert.equal(pkg.ALLOWED_SENSE_MODES.length, 10);
  for (const mode of pkg.ALLOWED_SENSE_MODES) {
    assert.ok(pkg.SENSE_SYMBOLS_V2.includes(mode), `Sense mode ${mode} missing from SENSE_SYMBOLS_V2`);
  }
});

test("@shobdo/phonology: SHA-256 frontend fingerprints match shipped Voice v2/v0.1 & Sense sidecars", () => {
  const symbolsSchema = readJson("schemas/symbols.json");
  const voiceV1Meta = readJson("web/models/shobdo-voice-v0.1.json");
  const voiceV1LiteMeta = readJson("web/models/shobdo-voice-lite-v0.1.json");
  const voiceV2LiteMeta = readJson("web/models/shobdo-voice-v2-lite-int8.json");
  const voiceV2ProMeta = readJson("web/models/shobdo-voice-v2-pro-int8.json");
  const senseMeta = readJson("web/models/shobdo-sense-meta.json");

  const EXPECTED_V2 = "ebda3248dd817da20ecc2a4d0dfe6332c6942b556e6dd67c19465d8606ae66dd";
  const EXPECTED_V1 = "c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d";
  const EXPECTED_SENSE_V1 = "5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8";

  // Verify pure-TS SHA-256 implementation against Node's OpenSSL crypto
  for (const sample of ["", "shobdo", "আমি বাংলায় গান গাই।", "a".repeat(256)]) {
    const nodeHash = crypto.createHash("sha256").update(sample, "utf8").digest("hex");
    assert.equal(pkg.sha256HexSync(sample), nodeHash);
  }

  assert.equal(pkg.VOICE_FRONTEND_FINGERPRINT_V2, EXPECTED_V2);
  assert.equal(pkg.voiceFrontendFingerprint(2), EXPECTED_V2);
  assert.equal(voiceV2LiteMeta.frontend_fingerprint, EXPECTED_V2);
  assert.equal(voiceV2ProMeta.frontend_fingerprint, EXPECTED_V2);

  assert.equal(pkg.VOICE_FRONTEND_FINGERPRINT_V1, EXPECTED_V1);
  assert.equal(pkg.voiceFrontendFingerprint(1), EXPECTED_V1);
  assert.equal(voiceV1Meta.frontend_fingerprint, EXPECTED_V1);
  assert.equal(voiceV1LiteMeta.frontend_fingerprint, EXPECTED_V1);
  assert.equal(symbolsSchema.voice.v1_fingerprint, EXPECTED_V1);

  const senseSchema = Number(senseMeta.frontend?.version || 1);
  assert.equal(pkg.SENSE_FRONTEND_FINGERPRINT_V1, EXPECTED_SENSE_V1);
  assert.equal(symbolsSchema.sense.v1_fingerprint, EXPECTED_SENSE_V1);
  assert.equal(
    senseMeta.frontend.fingerprint,
    senseSchema >= 2 ? pkg.SENSE_FRONTEND_FINGERPRINT_V2 : EXPECTED_SENSE_V1,
  );
  assert.notEqual(pkg.SENSE_FRONTEND_FINGERPRINT_V2, pkg.SENSE_FRONTEND_FINGERPRINT_V1);

  assert.doesNotThrow(() => pkg.assertFrontendFingerprint(voiceV2LiteMeta.frontend_fingerprint, 2, "voice"));
  assert.doesNotThrow(() => pkg.assertFrontendFingerprint(voiceV1Meta.frontend_fingerprint, 1, "voice"));
  assert.doesNotThrow(() => pkg.assertFrontendFingerprint(senseMeta.frontend.fingerprint, senseSchema, "sense"));
  assert.throws(() => pkg.assertFrontendFingerprint("0".repeat(64), 2, "voice"), /mismatch/);
  assert.throws(() => pkg.assertFrontendFingerprint(voiceV1Meta.frontend_fingerprint, 2, "voice"), /mismatch/);
});

test("@shobdo/phonology: validateSchemaIds fails closed on out-of-bounds and non-integer IDs", () => {
  assert.doesNotThrow(() => pkg.validateSchemaIds([0, 1, 2, 45], 1));
  assert.throws(() => pkg.validateSchemaIds([46], 1), RangeError);
  assert.throws(() => pkg.validateSchemaIds([55], 1), RangeError);
  assert.throws(() => pkg.validateSchemaIds([-1], 1), RangeError);
  assert.throws(() => pkg.validateSchemaIds([1.5], 1), RangeError);

  assert.doesNotThrow(() => pkg.validateSchemaIds([0, 46, 55, 66], 2));
  assert.throws(() => pkg.validateSchemaIds([67], 2), RangeError);
  assert.throws(() => pkg.validateSchemaIds([Number.NaN], 2), RangeError);
  assert.throws(() => pkg.validateSchemaIds([0], 3), RangeError);
});

test("@shobdo/phonology: bn-IN / bn-BD multi-locale voice normalization matches Voice v2.0 sidecars", () => {
  const voiceV2LiteMeta = readJson("web/models/shobdo-voice-v2-lite-int8.json");
  const voiceV1Meta = readJson("web/models/shobdo-voice-v0.1.json");

  assert.deepEqual([...pkg.VOICE_V2_SPEAKERS], voiceV2LiteMeta.voices);
  assert.deepEqual([...pkg.VOICE_V2_LOCALES], voiceV2LiteMeta.locales);

  assert.equal(pkg.normalizeLocaleTag("bn-IN"), "bn-IN");
  assert.equal(pkg.normalizeLocaleTag("bn_in"), "bn-IN");
  assert.equal(pkg.normalizeLocaleTag("kolkata"), "bn-IN");
  assert.equal(pkg.normalizeLocaleTag("bn-BD"), "bn-BD");
  assert.equal(pkg.normalizeLocaleTag("bn_bd"), "bn-BD");
  assert.equal(pkg.normalizeLocaleTag("dhaka"), "bn-BD");
  assert.throws(() => pkg.normalizeLocaleTag("fr-FR"), RangeError);

  assert.deepEqual(pkg.normalizeVoiceId("in_female", voiceV2LiteMeta.voices), {
    voice: "in_female", voiceIndex: 0, locale: "bn-IN", gender: "female",
  });
  assert.deepEqual(pkg.normalizeVoiceId("in-male", voiceV2LiteMeta.voices), {
    voice: "in_male", voiceIndex: 1, locale: "bn-IN", gender: "male",
  });
  assert.deepEqual(pkg.normalizeVoiceId("bn-BD:female", voiceV2LiteMeta.voices), {
    voice: "bd_female", voiceIndex: 2, locale: "bn-BD", gender: "female",
  });
  assert.deepEqual(pkg.normalizeVoiceId("BD_MALE", voiceV2LiteMeta.voices), {
    voice: "bd_male", voiceIndex: 3, locale: "bn-BD", gender: "male",
  });

  // Legacy aliases resolve to bn-IN by default or bn-BD when locale="bn-BD"
  assert.deepEqual(pkg.normalizeVoiceId("female", voiceV2LiteMeta.voices), {
    voice: "in_female", voiceIndex: 0, locale: "bn-IN", gender: "female",
  });
  assert.deepEqual(pkg.normalizeVoiceId("male", voiceV2LiteMeta.voices, "bn-BD"), {
    voice: "bd_male", voiceIndex: 3, locale: "bn-BD", gender: "male",
  });

  // Legacy v0.1 2-speaker model
  assert.deepEqual(pkg.normalizeVoiceId("female", voiceV1Meta.voices), {
    voice: "female", voiceIndex: 0, locale: "bn-IN", gender: "female",
  });
  assert.deepEqual(pkg.normalizeVoiceId("male", voiceV1Meta.voices), {
    voice: "male", voiceIndex: 1, locale: "bn-IN", gender: "male",
  });
  assert.throws(() => pkg.normalizeVoiceId("bd_female", voiceV1Meta.voices), RangeError);
  assert.throws(() => pkg.normalizeVoiceId("unknown_voice", voiceV2LiteMeta.voices), RangeError);
  assert.throws(() => pkg.normalizeVoiceId("", voiceV2LiteMeta.voices), RangeError);
});

test("@shobdo/phonology: canonicalBanglaNfc and shobdo_norm parity across golden fixture and regression cases", () => {
  // All 3 nukta recompositions
  assert.equal(pkg.canonicalBanglaNfc("বা\u09a1\u09bcি"), "বা\u09dcি");
  assert.equal(pkg.canonicalBanglaNfc("দৃ\u09a2\u09bc"), "দৃ\u09dd");
  assert.equal(pkg.canonicalBanglaNfc("বাংলা\u09af\u09bc"), "বাংলা\u09df");

  // Golden parity_v2.json voice cases
  const parityV2 = readJson("tests/fixtures/parity_v2.json");
  assert.ok(parityV2.voice_v2_cases.length >= 10);
  for (const c of parityV2.voice_v2_cases) {
    assert.equal(
      pkg.normalizeText(c.text),
      c.normalized,
      `shobdo_norm drift on golden case: ${c.text}`
    );
  }

  // Production-incident shobdo_norm regression cases
  const cases = [
    ["১০-১৫", "দশ থেকে পনেরো"],
    ["-৪২", "মাইনাস বিয়াল্লিশ"],
    ["-12.5%", "মাইনাস বারো দশমিক পাঁচ শতাংশ"],
    ["-42.5", "মাইনাস বিয়াল্লিশ দশমিক পাঁচ"],
    ["-৳50", "মাইনাস পঞ্চাশ টাকা"],
    ["৳50.75", "পঞ্চাশ টাকা পঁচাত্তর পয়সা"],
    ["২য়", "দ্বিতীয়"],
    ["৩য়", "তৃতীয়"],
    ["৳১,২৫,০০০.৫০", "এক লক্ষ পঁচিশ হাজার টাকা পঞ্চাশ পয়সা"],
    ["ড. মো. করিমের জ্বর ৯৮.৬°F।", "ডক্টর মোহাম্মদ করিমের জ্বর আটানব্বই দশমিক ছয় ডিগ্রি ফারেনহাইট।"],
    ["মোঃ কামাল", "মোহাম্মদ কামাল"],
    ["১৬ই ডিসেম্বর ১৯৭১ ও ২৬/০৩/২০২৬", "ষোলোই ডিসেম্বর উনিশশো একাত্তর ও ছাব্বিশে মার্চ দুই হাজার ছাব্বিশ"],
    ["+৮৮০১৭১২-৩৪৫৬৭৮", "প্লাস আট আট শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট"],
    ["১,০০,০০,০০,০০০", "একশো কোটি"],
    ["BBC ও AI-এর COVID-19 meeting", "বি বি সি ও এ আই এর কোভিড উনিশ মিটিং"],
    ["কথা।। শেষ||", "কথা॥ শেষ॥"],
    ["র\u200d\u09cdযাব এবং আ\u200cমি", "র\u200d\u09cdযাব এবং আমি"],
  ];
  for (const [src, expected] of cases) {
    const out = pkg.normalizeText(src);
    assert.equal(out, expected, `Normalization mismatch for ${src}`);
    assert.equal(pkg.normalizeText(out), out, `Non-idempotent normalization for ${src}`);
  }

  const structured = pkg.normalizeBanglaText("৳১,২৫,০০০.৫০");
  assert.deepEqual(structured, {
    input: "৳১,২৫,০০০.৫০",
    normalized: "এক লক্ষ পঁচিশ হাজার টাকা পঞ্চাশ পয়সা",
    schemaVersion: 2,
  });
});
