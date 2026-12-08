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

test("@shobdo/phonology: CalibratedRepairGuard & isValidBengaliNfc match web/src/repair_guard.js bit-for-bit", async () => {
  const webGuard = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/repair_guard.js")).href);

  assert.equal(pkg.DEFAULT_CONF_THRESHOLD, 0.60);
  assert.equal(pkg.DEFAULT_MAX_EDIT_RATIO, 0.08);
  assert.deepEqual(pkg.CALIBRATED_DEFAULTS, webGuard.CALIBRATED_DEFAULTS);

  // isValidBengaliNfc parity including duplicate consecutive kars and dangling marks
  const nfcCases = [
    "",
    "   ",
    "আমি বাংলায় গান গাই।",
    "\u09bfবাংলাদেশ",
    "\u09beকথা",
    "\u09c4কথা",
    "\u09cdবাংলাদেশ",
    "বাংলা\u09cd\u09cdদেশ",
    "বা\u09be\u09beংলা",
    "সম্মানসু\u09c2\u09c2ক",
    "ক\u09c4\u09c4ষি",
    "কৃষি ও বিজ্ঞান",
    "একটি নতুন \u09beশব্দ",
    "আ\u09bf\u09bfমি",
  ];
  for (const sample of nfcCases) {
    assert.equal(
      pkg.isValidBengaliNfc(sample),
      webGuard.isValidBengaliNfc(sample),
      `isValidBengaliNfc mismatch for ${JSON.stringify(sample)}`
    );
  }
  assert.equal(pkg.isValidBengaliNfc("বা\u09be\u09beংলা"), false);
  assert.equal(pkg.isValidBengaliNfc("ক\u09c4\u09c4ষি"), false);
  assert.equal(pkg.isValidBengaliNfc("বাংলা\u09cd\u09cdদেশ"), false);
  assert.equal(pkg.isValidBengaliNfc("আমি বাংলায় গান গাই।"), true);

  // Adversarial decision parity across calibrated, asr, ocr, and default presets
  const cases = [
    { name: "empty_raw", preset: "calibrated", raw: "", cand: "বাংলাদেশ", conf: 0.40 },
    { name: "whitespace_raw", preset: "calibrated", raw: "   \t\n ", cand: "বাংলাদেশ", conf: 0.40 },
    { name: "empty_rewrite", preset: "calibrated", raw: "আমি বাড়ি যাব", cand: "", conf: 0.40 },
    { name: "identity_exact", preset: "calibrated", raw: "আমি আজ সকালে বাড়ি যাব", cand: "আমি আজ সকালে বাড়ি যাব", conf: 0.50 },
    { name: "identity_nfc_nukta", preset: "calibrated", raw: "আমি আজ বাড\u09bcি যাব", cand: "আমি আজ বাড়ি যাব", conf: 0.50 },
    { name: "bypass_above_tau_060", preset: "calibrated", raw: "আমি আজ সকালে বাড়ি যাব", cand: "হ্যালো ওয়ার্ল্ড", conf: 0.65 },
    { name: "bypass_exact_boundary_060", preset: "calibrated", raw: "আমি আজ সকালে বাড়ি যাব", cand: "হ্যালো ওয়ার্ল্ড", conf: 0.60 },
    { name: "bypass_ocr_preset", preset: "ocr", raw: "আত্মজীবনী লেখা", cand: "ভুল বাক্য", conf: 0.95 },
    { name: "bypass_asr_preset", preset: "asr", raw: "আমি বাংলায় গান গাই", cand: "ভুল বাক্য", conf: 0.88 },
    { name: "none_conf_routes", preset: "calibrated", raw: "আমি আজ সকালে বাংলাদেশ যাবো", cand: "আমি আজ সকালে বাংলাদেশ যাব", conf: null },
    { name: "force_sense_overrides_high_conf", preset: "ocr", raw: "বাংলাদেশ সুন্দর দেশ", cand: "কলকাতা শহরের বাজার", conf: 0.99, forceSense: true },
    { name: "malformed_leading_kar_forces_repair", preset: "calibrated", raw: "\u09bfবাংলাদেশ আজ অনেক এগিয়ে", cand: "বাংলাদেশ আজ অনেক এগিয়ে", conf: 0.99 },
    { name: "malformed_double_hasanta_forces_repair", preset: "asr", raw: "বাংলা\u09cd\u09cdদেশ আজ সুন্দর", cand: "বাংলাদেশ আজ সুন্দর", conf: 0.99 },
    { name: "rewrite_introduces_leading_kar", preset: "asr", raw: "আমি আজ সকালে বাড়ি যাব", cand: "আমি আজ সকালে \u09bfবাড়ি যাব", conf: 0.50 },
    { name: "double_kar_loop", preset: "asr", raw: "সম্মানসূচক ডিগ্রি প্রদান", cand: "সম্মানসুূূক ডিগ্রি প্রদান", conf: 0.50 },
    { name: "double_hasanta_loop", preset: "asr", raw: "আমি আজ সকালে বাড়ি যাব", cand: "আমি আজ সকালে ব\u09cd\u09cdাড়ি যাব", conf: 0.50 },
    { name: "four_repeat_char_loop", preset: "asr", raw: "আমি আজ সকালে বাড়ি যাব", cand: "আমি আজ সকালে আআআআ বাড়ি যাব", conf: 0.50 },
    { name: "subword_period_loop", preset: "asr", raw: "আমি আজ বাংলা শিখি", cand: "আমি আজ বাংলাবাংলাবাংলা শিখি", conf: 0.50 },
    { name: "word_1gram_3x_loop", preset: "default", raw: "আমি আজ সকালে বাড়ি যাব", cand: "আমি আজ সকালে বাড়ি যাব যাব যাব", conf: 0.50 },
    { name: "word_2gram_3x_loop", preset: "default", raw: "আমি আজ বাড়ি যাব", cand: "আমি আজ বাড়ি যাব বাড়ি যাব বাড়ি যাব", conf: 0.50 },
    { name: "word_3gram_2x_loop", preset: "default", raw: "আমি আজ সকালে বাড়ি যাব", cand: "আমি আজ সকালে আমি আজ সকালে বাড়ি যাব", conf: 0.50 },
    { name: "word_4gram_2x_loop", preset: "default", raw: "আমি আজ সকালে বাড়ি যাব", cand: "আমি আজ সকালে বাড়ি আমি আজ সকালে বাড়ি যাব", conf: 0.50 },
    { name: "nonconsecutive_2gram_explosion", preset: "default", raw: "আমি আজ বাড়ি যাব", cand: "বাড়ি যাব আমি বাড়ি যাব আজ বাড়ি যাব", conf: 0.50 },
    { name: "legit_reduplication_preserved", preset: "calibrated", raw: "ধীরে ধীরে হেঁটে বাংলাদেশ যাবো", cand: "ধীরে ধীরে হেঁটে বাংলাদেশ যাব", conf: 0.55 },
    { name: "spurious_latin_leak", preset: "asr", raw: "আমি আজ সকালে বাড়ি যাব", cand: "আমি আজ সকালে বাড়ি যাব ok", conf: 0.50 },
    { name: "spurious_arabic_leak", preset: "asr", raw: "আমি আজ সকালে বাড়ি যাব", cand: "আমি আজ সকালে مرحبا যাব", conf: 0.50 },
    { name: "leaked_mode_tag_fix", preset: "asr", raw: "আমি আজ সকালে বাড়ি যাব", cand: "<fix> আমি আজ সকালে বাড়ি যাব", conf: 0.50 },
    { name: "leaked_dialect_tag", preset: "asr", raw: "আমি আজ সকালে বাড়ি যাব", cand: "[Barishal] আমি আজ সকালে বাড়ি যাব", conf: 0.50 },
    { name: "codemixed_banglish_allows_latin", preset: "asr", raw: "আমার office এ আজকে meeting আচে", cand: "আমার office এ আজকে meeting আছে", conf: 0.55 },
    {
      name: "codemixed_latin_deleted",
      preset: "calibrated",
      raw: "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব",
      cand: "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব",
      conf: 0.50,
    },
    {
      name: "codemixed_latin_overwritten",
      preset: "asr",
      raw: "আজকে সকালে আমরা সবাই মিলে ঢাকার অফিসে গিয়ে PDF ফাইল জমা দেব",
      cand: "আজকে সকালে আমরা সবাই মিলে ঢাকার অফিসে গিয়ে পিডিএফ ফাইল জমা দেব",
      conf: 0.50,
    },
    {
      name: "codemixed_latin_typo_repair",
      preset: "asr",
      raw: "আজকের deeliveery-এর সময় সকাল দশটা",
      cand: "আজকের delivery-এর সময় সকাল দশটা",
      conf: 0.55,
    },
    {
      name: "codemixed_latin_hyphen_merge",
      preset: "asr",
      raw: "আমাদের অফিসের Wi-Fi লাইন বন্ধ",
      cand: "আমাদের অফিসের WiFi লাইন বন্ধ",
      conf: 0.55,
    },
    {
      name: "ocr_single_char_latin_glitch_removed",
      preset: "calibrated",
      raw: "আজকে সকালে শহরে অsংখ্য মানুষ জড়ো হয়েছে",
      cand: "আজকে সকালে শহরে অসংখ্য মানুষ জড়ো হয়েছে",
      conf: 0.55,
    },
    { name: "edit_ratio_rejected_at_008", preset: "calibrated", raw: "আমি আজ সকালে বারি যাব", cand: "আমি আজ সকালে বাড়ি যাব।", conf: 0.55 },
    { name: "edit_ratio_accepted_at_022", preset: "asr", raw: "আমি আজ সকালে বারি যাব", cand: "আমি আজ সকালে বাড়ি যাব।", conf: 0.55 },
    { name: "edit_ratio_accepted_at_008", preset: "calibrated", raw: "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে", cand: "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে", conf: 0.55 },
    { name: "severe_truncation", preset: "asr", raw: "আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব", cand: "আমি আজ ঢাকা যাব", conf: 0.50 },
    { name: "severe_expansion", preset: "asr", raw: "আমি ঢাকা যাব", cand: "আমি আজ সকালে ট্রেনে করে ঢাকা শহরে যাব", conf: 0.50 },
  ];

  const makeGuard = (mod, preset) => {
    if (preset === "calibrated") return mod.CalibratedRepairGuard.calibrated();
    if (preset === "asr") return mod.CalibratedRepairGuard.forAsr();
    if (preset === "ocr") return mod.CalibratedRepairGuard.forOcr();
    return new mod.CalibratedRepairGuard();
  };

  for (const c of cases) {
    const tsG = makeGuard(pkg, c.preset);
    const jsG = makeGuard(webGuard, c.preset);
    let tsCalls = 0;
    let jsCalls = 0;
    const tsDec = tsG.repair(c.raw, () => { tsCalls += 1; return c.cand; }, c.conf, { forceSense: Boolean(c.forceSense) });
    const jsDec = jsG.repair(c.raw, () => { jsCalls += 1; return c.cand; }, c.conf, { forceSense: Boolean(c.forceSense) });
    assert.equal(tsCalls, jsCalls, `Call-count mismatch on ${c.name}`);
    assert.deepEqual(tsDec, jsDec, `Decision mismatch on ${c.name}`);

    if (c.preset === "calibrated") {
      const fnDec = pkg.calibratedRepairDecision(c.raw, c.cand, c.conf, { forceSense: Boolean(c.forceSense) });
      const evalDec = pkg.evaluateRepairGuard(c.raw, c.cand, c.conf, { forceSense: Boolean(c.forceSense) });
      assert.deepEqual(fnDec, jsDec, `calibratedRepairDecision mismatch on ${c.name}`);
      assert.deepEqual(evalDec, jsDec, `evaluateRepairGuard mismatch on ${c.name}`);
    }
  }

  // Verify explicit reason assertions for key protections
  assert.equal(
    pkg.calibratedRepairDecision(
      "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব",
      "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব",
      0.50
    ).reason,
    "latin_token_deleted"
  );
  assert.equal(
    pkg.calibratedRepairDecision("আমি আজ সকালে বাড়ি যাব", "ভিন্ন লেখা", 0.60).reason,
    "high_confidence_bypass"
  );

  // Passing an existing guard instance into calibratedRepairDecision works cleanly
  const customGuard = pkg.CalibratedRepairGuard.forAsr(0.85, 0.22);
  assert.deepEqual(
    pkg.calibratedRepairDecision("আমি আজ সকালে বারি যাব", "আমি আজ সকালে বাড়ি যাব।", 0.55, customGuard),
    customGuard.repair("আমি আজ সকালে বারি যাব", "আমি আজ সকালে বাড়ি যাব।", 0.55)
  );

  // Invalid configurations throw RangeError
  for (const bad of [
    { confThreshold: -0.1 },
    { confThreshold: 1.5 },
    { maxEditRatio: -0.01 },
    { minLengthRatio: 0.0 },
    { minLengthRatio: 1.5, maxLengthRatio: 1.2 },
    { maxNgramRepeats: 1 },
  ]) {
    assert.throws(() => new pkg.CalibratedRepairGuard(bad), RangeError);
  }
});

test("@shobdo/phonology: CompactBigramLM & rescoreCtcBeamHypotheses match web/src/ear_lm.js on real shobdo-ear-lm-v1.json", async () => {
  const webLmMod = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/ear_lm.js")).href);
  const rawLmJson = readJson("web/models/shobdo-ear-lm-v1.json");

  assert.equal(pkg.BOS, "<s>");
  assert.equal(pkg.EOS, "</s>");
  assert.equal(pkg.DEFAULT_LM_WEIGHT, 0.10);
  assert.equal(pkg.DEFAULT_WORD_BONUS, 0.20);

  const tsLm = pkg.CompactBigramLM.fromDict(rawLmJson);
  const tsLmFromStr = pkg.CompactBigramLM.fromJSON(JSON.stringify(rawLmJson));
  const jsLm = webLmMod.CompactBigramLM.fromDict(rawLmJson);

  assert.equal(tsLm.vocabSize, jsLm.vocabSize);
  assert.equal(tsLm.bigramCount, jsLm.bigramCount);
  assert.equal(tsLm.unkLogp, jsLm.unkLogp);
  assert.ok(tsLm.vocabSize > 1000);
  assert.ok(tsLm.bigramCount > 1000);

  // Round-trip toDict() preserves exact model dimensions and scores
  const roundTripped = pkg.CompactBigramLM.fromDict(tsLm.toDict());
  assert.equal(roundTripped.vocabSize, tsLm.vocabSize);
  assert.equal(roundTripped.bigramCount, tsLm.bigramCount);
  assert.equal(tsLmFromStr.vocabSize, tsLm.vocabSize);

  const scoreTexts = [
    "",
    "   । , ! ? - ",
    "আমি আজ সকালে বাড়ি যাব",
    "বাড\u09bcি এবং গাড\u09bcি করে যায\u09bc",
    "এই কাজ করা হয়েছে এবং তা থেকে অনেক মানুষ উপকৃত হবে",
    "বাংলাদেশ",
    "অপরিচিতশব্দ৯৯৯",
    "আজকে office এ নতুন project এর meeting আছে",
    "We don't need e-mail or Wi-Fi for offline-first v2",
    "constructor toString valueOf hasOwnProperty __proto__",
    "ধীরে ধীরে এগিয়ে যেতে হবে",
  ];
  for (const t of scoreTexts) {
    assert.deepEqual(pkg.tokenizeLmText(t), webLmMod.tokenizeLmText(t), `tokenizeLmText mismatch for ${t}`);
    assert.equal(pkg.normalizeTranscriptNfc(t), webLmMod.normalizeTranscriptNfc(t));
    assert.equal(tsLm.score(t, true), jsLm.score(t, true), `score(eos=true) mismatch for ${t}`);
    assert.equal(tsLm.score(t, false), jsLm.score(t, false), `score(eos=false) mismatch for ${t}`);
    assert.equal(tsLm.score(t, { includeEos: false }), jsLm.score(t, { includeEos: false }));
    assert.equal(roundTripped.score(t, true), tsLm.score(t, true));
  }

  const firstCtx = tsLm.bigrams.keys().next().value;
  const firstNxt = tsLm.bigrams.get(firstCtx).keys().next().value;
  const wordQueries = [
    ["ও", null],
    ["করে", null],
    ["unseen_oov_xyz", null],
    ["toString", null],
    ["constructor", null],
    ["__proto__", null],
    [firstNxt, firstCtx],
    ["unseen_oov_xyz", firstCtx],
    ["ও", "unseen_prev_ctx"],
    ["</s>", firstCtx],
    ["</s>", "unseen_prev_ctx"],
  ];
  for (const [w, prev] of wordQueries) {
    assert.equal(tsLm.wordLogProb(w, prev), jsLm.wordLogProb(w, prev), `wordLogProb mismatch for (${w}, ${prev})`);
  }

  // N-best CTC beam rescoring parity (tuples, objects, NFC merge, -Infinity, tie-breaks, null LM)
  const nbestCases = [
    {
      useLm: true,
      lw: 0.10,
      wb: 0.20,
      hyps: [
        ["এই কাজ কড়া হইছে", -2.10],
        ["এই কাজ করা হয়েছে", -2.25],
        ["এই কাজ কোরা হইছে", -2.50],
      ],
    },
    {
      useLm: true,
      lw: 0.10,
      wb: 0.20,
      hyps: [
        ["বাড\u09bcি  থেকে  যায\u09bc", -1.80],
        ["বাড়ি থেকে যায়", -1.80],
        ["  বাড\u09bcি থেকে যায\u09bc  ", -3.10],
        ["বাড়ি থেকে যাবে", -1.15],
      ],
    },
    {
      useLm: true,
      lw: 0.0,
      wb: 0.50,
      hyps: [
        ["এক", -1.00],
        ["এক দুই", -1.50],
      ],
    },
    {
      useLm: false,
      lw: 0.10,
      wb: 0.20,
      hyps: [
        ["কমল", -1.25],
        ["অমল", -1.25],
        ["আমল", -1.25],
        ["zebra", -1.25],
        ["alpha", -1.25],
      ],
    },
    {
      useLm: true,
      lw: 0.10,
      wb: 0.20,
      hyps: [
        ["হতে পারে", -Infinity],
        ["হতে পারে", -2.30],
        ["করা হবে", -2.40],
        ["অসম্ভব", -Infinity],
      ],
    },
    {
      useLm: true,
      lw: 0.10,
      wb: 0.20,
      hyps: [
        { text: "Office এ meeting আছে", acoustic_score: -1.70 },
        { text: "office এ meeting আছে", acousticScore: -1.70 },
        { text: "OFFICE এ MEETING আছে", score: -1.90 },
      ],
    },
    {
      useLm: true,
      lw: 0.10,
      wb: 0.20,
      hyps: [],
    },
  ];
  for (const c of nbestCases) {
    const tsRanked = pkg.rescoreCtcBeamHypotheses(c.hyps, c.useLm ? tsLm : null, c.lw, c.wb);
    const jsRanked = webLmMod.rescoreCtcBeamHypotheses(c.hyps, c.useLm ? jsLm : null, c.lw, c.wb);
    assert.deepEqual(tsRanked, jsRanked);
  }
});
