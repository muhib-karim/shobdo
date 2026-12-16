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
  return import(pathToFileURL(fs.existsSync(distPath) ? distPath : path.resolve(__dirname, "../src/index.ts")).href);
}
const pkg = await loadPackage();
const readJson = (rel) => JSON.parse(fs.readFileSync(path.join(REPO_ROOT, rel), "utf8"));

test("@shobdo/phonology: schema v1 & v2 symbol tables match schemas/symbols.json and model sidecars", () => {
  const symbolsSchema = readJson("schemas/symbols.json");
  const [v1, v1l, v2l, v2p, senseMeta] = [
    "shobdo-voice-v0.1.json", "shobdo-voice-lite-v0.1.json", "shobdo-voice-v2-lite-int8.json",
    "shobdo-voice-v2-pro-int8.json", "shobdo-sense-meta.json",
  ].map((f) => readJson(`web/models/${f}`));
  assert.equal(pkg.SHOBDO_SCHEMA_VERSION, 2);
  assert.equal(pkg.VOICE_V1_VOCAB_SIZE, 46);
  assert.equal(pkg.VOICE_V2_VOCAB_SIZE, 67);
  assert.equal(pkg.SENSE_V1_VOCAB_SIZE, 187);
  assert.equal(pkg.SENSE_V2_VOCAB_SIZE, 197);
  assert.equal(pkg.VOICE_SYMBOLS_V1.length, 46);
  assert.equal(pkg.VOICE_SYMBOLS_V2.length, 67);
  for (const arr of [symbolsSchema.voice.v1, v1.symbols, v1l.symbols]) assert.deepEqual([...pkg.VOICE_SYMBOLS_V1], arr);
  for (const arr of [symbolsSchema.voice.v2, v2l.symbols, v2p.symbols]) assert.deepEqual([...pkg.VOICE_SYMBOLS_V2], arr);
  assert.deepEqual(pkg.VOICE_SYMBOLS_V2.slice(0, 46), [...pkg.VOICE_SYMBOLS_V1]);
  assert.equal(pkg.SENSE_SYMBOLS_V1.length, 187);
  assert.equal(pkg.SENSE_SYMBOLS_V2.length, 197);
  assert.deepEqual([...pkg.SENSE_SYMBOLS_V1], symbolsSchema.sense.v1);
  assert.deepEqual([...pkg.SENSE_SYMBOLS_V2], symbolsSchema.sense.v2);
  const senseSchema = Number(senseMeta.frontend?.version || 1);
  assert.deepEqual(senseSchema >= 2 ? [...pkg.SENSE_SYMBOLS_V2] : [...pkg.SENSE_SYMBOLS_V1], senseMeta.frontend.symbols);
  assert.deepEqual(pkg.SENSE_SYMBOLS_V2.slice(0, 187), [...pkg.SENSE_SYMBOLS_V1]);
  assert.equal(pkg.ALLOWED_SENSE_MODES.length, 10);
  for (const mode of pkg.ALLOWED_SENSE_MODES) assert.ok(pkg.SENSE_SYMBOLS_V2.includes(mode), `Sense mode ${mode} missing`);
});

test("@shobdo/phonology: SHA-256 frontend fingerprints match shipped Voice v2/v0.1 & Sense sidecars", () => {
  const [symbolsSchema, v1, v1l, v2l, v2p, senseMeta] = [
    "schemas/symbols.json", "web/models/shobdo-voice-v0.1.json", "web/models/shobdo-voice-lite-v0.1.json",
    "web/models/shobdo-voice-v2-lite-int8.json", "web/models/shobdo-voice-v2-pro-int8.json", "web/models/shobdo-sense-meta.json",
  ].map(readJson);
  const EXPECTED_V2 = "ebda3248dd817da20ecc2a4d0dfe6332c6942b556e6dd67c19465d8606ae66dd";
  const EXPECTED_V1 = "c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d";
  const EXPECTED_SENSE_V1 = "5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8";
  for (const s of ["", "shobdo", "আমি বাংলায় গান গাই।", "a".repeat(256)]) {
    assert.equal(pkg.sha256HexSync(s), crypto.createHash("sha256").update(s, "utf8").digest("hex"));
  }
  assert.equal(pkg.VOICE_FRONTEND_FINGERPRINT_V2, EXPECTED_V2);
  assert.equal(pkg.voiceFrontendFingerprint(2), EXPECTED_V2);
  assert.equal(v2l.frontend_fingerprint, EXPECTED_V2);
  assert.equal(v2p.frontend_fingerprint, EXPECTED_V2);
  assert.equal(pkg.VOICE_FRONTEND_FINGERPRINT_V1, EXPECTED_V1);
  assert.equal(pkg.voiceFrontendFingerprint(1), EXPECTED_V1);
  assert.equal(v1.frontend_fingerprint, EXPECTED_V1);
  assert.equal(v1l.frontend_fingerprint, EXPECTED_V1);
  assert.equal(symbolsSchema.voice.v1_fingerprint, EXPECTED_V1);
  const senseSchema = Number(senseMeta.frontend?.version || 1);
  assert.equal(pkg.SENSE_FRONTEND_FINGERPRINT_V1, EXPECTED_SENSE_V1);
  assert.equal(symbolsSchema.sense.v1_fingerprint, EXPECTED_SENSE_V1);
  assert.equal(senseMeta.frontend.fingerprint, senseSchema >= 2 ? pkg.SENSE_FRONTEND_FINGERPRINT_V2 : EXPECTED_SENSE_V1);
  assert.notEqual(pkg.SENSE_FRONTEND_FINGERPRINT_V2, pkg.SENSE_FRONTEND_FINGERPRINT_V1);
  assert.doesNotThrow(() => pkg.assertFrontendFingerprint(v2l.frontend_fingerprint, 2, "voice"));
  assert.doesNotThrow(() => pkg.assertFrontendFingerprint(v1.frontend_fingerprint, 1, "voice"));
  assert.doesNotThrow(() => pkg.assertFrontendFingerprint(senseMeta.frontend.fingerprint, senseSchema, "sense"));
  assert.throws(() => pkg.assertFrontendFingerprint("0".repeat(64), 2, "voice"), /mismatch/);
  assert.throws(() => pkg.assertFrontendFingerprint(v1.frontend_fingerprint, 2, "voice"), /mismatch/);
});

test("@shobdo/phonology: validateSchemaIds fails closed on out-of-bounds and non-integer IDs", () => {
  assert.doesNotThrow(() => pkg.validateSchemaIds([0, 1, 2, 45], 1));
  for (const bad of [[46], [55], [-1], [1.5]]) assert.throws(() => pkg.validateSchemaIds(bad, 1), RangeError);
  assert.doesNotThrow(() => pkg.validateSchemaIds([0, 46, 55, 66], 2));
  for (const bad of [[67], [Number.NaN]]) assert.throws(() => pkg.validateSchemaIds(bad, 2), RangeError);
  assert.throws(() => pkg.validateSchemaIds([0], 3), RangeError);
});

test("@shobdo/phonology: bn-IN / bn-BD multi-locale voice normalization matches Voice v2.0 sidecars", () => {
  const voiceV2LiteMeta = readJson("web/models/shobdo-voice-v2-lite-int8.json");
  const voiceV1Meta = readJson("web/models/shobdo-voice-v0.1.json");
  assert.deepEqual([...pkg.VOICE_V2_SPEAKERS], voiceV2LiteMeta.voices);
  assert.deepEqual([...pkg.VOICE_V2_LOCALES], voiceV2LiteMeta.locales);
  for (const [inp, exp] of [["bn-IN", "bn-IN"], ["bn_in", "bn-IN"], ["kolkata", "bn-IN"], ["bn-BD", "bn-BD"], ["bn_bd", "bn-BD"], ["dhaka", "bn-BD"]]) {
    assert.equal(pkg.normalizeLocaleTag(inp), exp);
  }
  assert.throws(() => pkg.normalizeLocaleTag("fr-FR"), RangeError);
  const v2Expect = [
    ["in_female", undefined, { voice: "in_female", voiceIndex: 0, locale: "bn-IN", gender: "female" }],
    ["in-male", undefined, { voice: "in_male", voiceIndex: 1, locale: "bn-IN", gender: "male" }],
    ["bn-BD:female", undefined, { voice: "bd_female", voiceIndex: 2, locale: "bn-BD", gender: "female" }],
    ["BD_MALE", undefined, { voice: "bd_male", voiceIndex: 3, locale: "bn-BD", gender: "male" }],
    ["female", undefined, { voice: "in_female", voiceIndex: 0, locale: "bn-IN", gender: "female" }],
    ["male", "bn-BD", { voice: "bd_male", voiceIndex: 3, locale: "bn-BD", gender: "male" }],
  ];
  for (const [v, loc, exp] of v2Expect) assert.deepEqual(pkg.normalizeVoiceId(v, voiceV2LiteMeta.voices, loc), exp);
  assert.deepEqual(pkg.normalizeVoiceId("female", voiceV1Meta.voices), { voice: "female", voiceIndex: 0, locale: "bn-IN", gender: "female" });
  assert.deepEqual(pkg.normalizeVoiceId("male", voiceV1Meta.voices), { voice: "male", voiceIndex: 1, locale: "bn-IN", gender: "male" });
  assert.throws(() => pkg.normalizeVoiceId("bd_female", voiceV1Meta.voices), RangeError);
  assert.throws(() => pkg.normalizeVoiceId("unknown_voice", voiceV2LiteMeta.voices), RangeError);
  assert.throws(() => pkg.normalizeVoiceId("", voiceV2LiteMeta.voices), RangeError);
});

test("@shobdo/phonology: canonicalBanglaNfc and shobdo_norm parity across golden fixture and regression cases", () => {
  assert.equal(pkg.canonicalBanglaNfc("বা\u09a1\u09bcি"), "বা\u09dcি");
  assert.equal(pkg.canonicalBanglaNfc("দৃ\u09a2\u09bc"), "দৃ\u09dd");
  assert.equal(pkg.canonicalBanglaNfc("বাংলা\u09af\u09bc"), "বাংলা\u09df");
  const parityV2 = readJson("tests/fixtures/parity_v2.json");
  assert.ok(parityV2.voice_v2_cases.length >= 10);
  for (const c of parityV2.voice_v2_cases) assert.equal(pkg.normalizeText(c.text), c.normalized, `shobdo_norm drift on golden case: ${c.text}`);
  const cases = [
    ["১০-১৫", "দশ থেকে পনেরো"], ["-৪২", "মাইনাস বিয়াল্লিশ"], ["-12.5%", "মাইনাস বারো দশমিক পাঁচ শতাংশ"],
    ["-42.5", "মাইনাস বিয়াল্লিশ দশমিক পাঁচ"], ["-৳50", "মাইনাস পঞ্চাশ টাকা"], ["৳50.75", "পঞ্চাশ টাকা পঁচাত্তর পয়সা"],
    ["২য়", "দ্বিতীয়"], ["৩য়", "তৃতীয়"], ["৳১,২৫,০০০.৫০", "এক লক্ষ পঁচিশ হাজার টাকা পঞ্চাশ পয়সা"],
    ["ড. মো. করিমের জ্বর ৯৮.৬°F।", "ডক্টর মোহাম্মদ করিমের জ্বর আটানব্বই দশমিক ছয় ডিগ্রি ফারেনহাইট।"],
    ["মোঃ কামাল", "মোহাম্মদ কামাল"], ["১৬ই ডিসেম্বর ১৯৭১ ও ২৬/০৩/২০২৬", "ষোলোই ডিসেম্বর উনিশশো একাত্তর ও ছাব্বিশে মার্চ দুই হাজার ছাব্বিশ"],
    ["+৮৮০১৭১২-৩৪৫৬৭৮", "প্লাস আট আট শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট"], ["১,০০,০০,০০,০০০", "একশো কোটি"],
    ["BBC ও AI-এর COVID-19 meeting", "বি বি সি ও এ আই এর কোভিড উনিশ মিটিং"], ["কথা।। শেষ||", "কথা॥ শেষ॥"],
    ["র\u200d\u09cdযাব এবং আ\u200cমি", "র\u200d\u09cdযাব এবং আমি"],
  ];
  for (const [src, expected] of cases) {
    const out = pkg.normalizeText(src);
    assert.equal(out, expected, `Normalization mismatch for ${src}`);
    assert.equal(pkg.normalizeText(out), out, `Non-idempotent normalization for ${src}`);
  }
  assert.deepEqual(pkg.normalizeBanglaText("৳১,২৫,০০০.৫০"), { input: "৳১,২৫,০০০.৫০", normalized: "এক লক্ষ পঁচিশ হাজার টাকা পঞ্চাশ পয়সা", schemaVersion: 2 });
});

test("@shobdo/phonology: CalibratedRepairGuard & isValidBengaliNfc match web/src/repair_guard.js bit-for-bit", async () => {
  const webGuard = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/repair_guard.js")).href);
  assert.equal(pkg.DEFAULT_CONF_THRESHOLD, 0.60);
  assert.equal(pkg.DEFAULT_MAX_EDIT_RATIO, 0.08);
  assert.deepEqual(pkg.CALIBRATED_DEFAULTS, webGuard.CALIBRATED_DEFAULTS);
  const nfcCases = [
    "", "   ", "আমি বাংলায় গান গাই।", "\u09bfবাংলাদেশ", "\u09beকথা", "\u09c4কথা", "\u09cdবাংলাদেশ",
    "বাংলা\u09cd\u09cdদেশ", "বা\u09be\u09beংলা", "সম্মানসু\u09c2\u09c2ক", "ক\u09c4\u09c4ষি", "কৃষি ও বিজ্ঞান", "একটি নতুন \u09beশব্দ", "আ\u09bf\u09bfমি",
  ];
  for (const s of nfcCases) assert.equal(pkg.isValidBengaliNfc(s), webGuard.isValidBengaliNfc(s), `isValidBengaliNfc mismatch for ${JSON.stringify(s)}`);
  assert.equal(pkg.isValidBengaliNfc("বা\u09be\u09beংলা"), false);
  assert.equal(pkg.isValidBengaliNfc("ক\u09c4\u09c4ষি"), false);
  assert.equal(pkg.isValidBengaliNfc("বাংলা\u09cd\u09cdদেশ"), false);
  assert.equal(pkg.isValidBengaliNfc("আমি বাংলায় গান গাই।"), true);

  const cases = [
    ["empty_raw", "calibrated", "", "বাংলাদেশ", 0.40],
    ["whitespace_raw", "calibrated", "   \t\n ", "বাংলাদেশ", 0.40],
    ["empty_rewrite", "calibrated", "আমি বাড়ি যাব", "", 0.40],
    ["identity_exact", "calibrated", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি যাব", 0.50],
    ["identity_nfc_nukta", "calibrated", "আমি আজ বাড\u09bcি যাব", "আমি আজ বাড়ি যাব", 0.50],
    ["bypass_above_tau_060", "calibrated", "আমি আজ সকালে বাড়ি যাব", "হ্যালো ওয়ার্ল্ড", 0.65],
    ["bypass_exact_boundary_060", "calibrated", "আমি আজ সকালে বাড়ি যাব", "হ্যালো ওয়ার্ল্ড", 0.60],
    ["bypass_ocr_preset", "ocr", "আত্মজীবনী লেখা", "ভুল বাক্য", 0.95],
    ["bypass_asr_preset", "asr", "আমি বাংলায় গান গাই", "ভুল বাক্য", 0.88],
    ["none_conf_routes", "calibrated", "আমি আজ সকালে বাংলাদেশ যাবো", "আমি আজ সকালে বাংলাদেশ যাব", null],
    ["force_sense_overrides_high_conf", "ocr", "বাংলাদেশ সুন্দর দেশ", "কলকাতা শহরের বাজার", 0.99, true],
    ["malformed_leading_kar_forces_repair", "calibrated", "\u09bfবাংলাদেশ আজ অনেক এগিয়ে", "বাংলাদেশ আজ অনেক এগিয়ে", 0.99],
    ["malformed_double_hasanta_forces_repair", "asr", "বাংলা\u09cd\u09cdদেশ আজ সুন্দর", "বাংলাদেশ আজ সুন্দর", 0.99],
    ["rewrite_introduces_leading_kar", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে \u09bfবাড়ি যাব", 0.50],
    ["double_kar_loop", "asr", "সম্মানসূচক ডিগ্রি প্রদান", "সম্মানসুূূক ডিগ্রি প্রদান", 0.50],
    ["double_hasanta_loop", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে ব\u09cd\u09cdাড়ি যাব", 0.50],
    ["four_repeat_char_loop", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে আআআআ বাড়ি যাব", 0.50],
    ["subword_period_loop", "asr", "আমি আজ বাংলা শিখি", "আমি আজ বাংলাবাংলাবাংলা শিখি", 0.50],
    ["word_1gram_3x_loop", "default", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি যাব যাব যাব", 0.50],
    ["word_2gram_3x_loop", "default", "আমি আজ বাড়ি যাব", "আমি আজ বাড়ি যাব বাড়ি যাব বাড়ি যাব", 0.50],
    ["word_3gram_2x_loop", "default", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে আমি আজ সকালে বাড়ি যাব", 0.50],
    ["word_4gram_2x_loop", "default", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি আমি আজ সকালে বাড়ি যাব", 0.50],
    ["nonconsecutive_2gram_explosion", "default", "আমি আজ বাড়ি যাব", "বাড়ি যাব আমি বাড়ি যাব আজ বাড়ি যাব", 0.50],
    ["legit_reduplication_preserved", "calibrated", "ধীরে ধীরে হেঁটে বাংলাদেশ যাবো", "ধীরে ধীরে হেঁটে বাংলাদেশ যাব", 0.55],
    ["spurious_latin_leak", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে বাড়ি যাব ok", 0.50],
    ["spurious_arabic_leak", "asr", "আমি আজ সকালে বাড়ি যাব", "আমি আজ সকালে مرحبا যাব", 0.50],
    ["leaked_mode_tag_fix", "asr", "আমি আজ সকালে বাড়ি যাব", "<fix> আমি আজ সকালে বাড়ি যাব", 0.50],
    ["leaked_dialect_tag", "asr", "আমি আজ সকালে বাড়ি যাব", "[Barishal] আমি আজ সকালে বাড়ি যাব", 0.50],
    ["codemixed_banglish_allows_latin", "asr", "আমার office এ আজকে meeting আচে", "আমার office এ আজকে meeting আছে", 0.55],
    ["codemixed_latin_deleted", "calibrated", "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব", "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব", 0.50],
    ["codemixed_latin_overwritten", "asr", "আজকে সকালে আমরা সবাই মিলে ঢাকার অফিসে গিয়ে PDF ফাইল জমা দেব", "আজকে সকালে আমরা সবাই মিলে ঢাকার অফিসে গিয়ে পিডিএফ ফাইল জমা দেব", 0.50],
    ["codemixed_latin_typo_repair", "asr", "আজকের deeliveery-এর সময় সকাল দশটা", "আজকের delivery-এর সময় সকাল দশটা", 0.55],
    ["codemixed_latin_hyphen_merge", "asr", "আমাদের অফিসের Wi-Fi লাইন বন্ধ", "আমাদের অফিসের WiFi লাইন বন্ধ", 0.55],
    ["ocr_single_char_latin_glitch_removed", "calibrated", "আজকে সকালে শহরে অsংখ্য মানুষ জড়ো হয়েছে", "আজকে সকালে শহরে অসংখ্য মানুষ জড়ো হয়েছে", 0.55],
    ["edit_ratio_rejected_at_008", "calibrated", "আমি আজ সকালে বারি যাব", "আমি আজ সকালে বাড়ি যাব।", 0.55],
    ["edit_ratio_accepted_at_022", "asr", "আমি আজ সকালে বারি যাব", "আমি আজ সকালে বাড়ি যাব।", 0.55],
    ["edit_ratio_accepted_at_008", "calibrated", "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচে", "আমাদের বিদ্যালয়ে আজকে বার্ষিক অনুষ্ঠান হচ্ছে", 0.55],
    ["severe_truncation", "asr", "আমি আজ সকালে ঢাকা থেকে চট্টগ্রাম যাব", "আমি আজ ঢাকা যাব", 0.50],
    ["severe_expansion", "asr", "আমি ঢাকা যাব", "আমি আজ সকালে ট্রেনে করে ঢাকা শহরে যাব", 0.50],
  ];
  const makeGuard = (mod, p) => (p === "calibrated" ? mod.CalibratedRepairGuard.calibrated() : p === "asr" ? mod.CalibratedRepairGuard.forAsr() : p === "ocr" ? mod.CalibratedRepairGuard.forOcr() : new mod.CalibratedRepairGuard());
  for (const [name, preset, raw, cand, conf, force] of cases) {
    const [tsG, jsG] = [makeGuard(pkg, preset), makeGuard(webGuard, preset)];
    let [tsCalls, jsCalls] = [0, 0];
    const tsDec = tsG.repair(raw, () => { tsCalls += 1; return cand; }, conf, { forceSense: Boolean(force) });
    const jsDec = jsG.repair(raw, () => { jsCalls += 1; return cand; }, conf, { forceSense: Boolean(force) });
    assert.equal(tsCalls, jsCalls, `Call-count mismatch on ${name}`);
    assert.deepEqual(tsDec, jsDec, `Decision mismatch on ${name}`);
    if (preset === "calibrated") {
      assert.deepEqual(pkg.calibratedRepairDecision(raw, cand, conf, { forceSense: Boolean(force) }), jsDec);
      assert.deepEqual(pkg.evaluateRepairGuard(raw, cand, conf, { forceSense: Boolean(force) }), jsDec);
    }
  }
  assert.equal(pkg.calibratedRepairDecision("আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি PDF ফাইল জমা দিয়ে বাড়ি ফিরে আসব", "আজকে সকালে আমরা সবাই মিলে ঢাকার বড় বড় অফিসে গিয়ে একটি জরুরি ফাইল জমা দিয়ে বাড়ি ফিরে আসব", 0.50).reason, "latin_token_deleted");
  assert.equal(pkg.calibratedRepairDecision("আমি আজ সকালে বাড়ি যাব", "ভিন্ন লেখা", 0.60).reason, "high_confidence_bypass");
  const customGuard = pkg.CalibratedRepairGuard.forAsr(0.85, 0.22);
  assert.deepEqual(pkg.calibratedRepairDecision("আমি আজ সকালে বারি যাব", "আমি আজ সকালে বাড়ি যাব।", 0.55, customGuard), customGuard.repair("আমি আজ সকালে বারি যাব", "আমি আজ সকালে বাড়ি যাব।", 0.55));
  for (const bad of [{ confThreshold: -0.1 }, { confThreshold: 1.5 }, { maxEditRatio: -0.01 }, { minLengthRatio: 0.0 }, { minLengthRatio: 1.5, maxLengthRatio: 1.2 }, { maxNgramRepeats: 1 }]) {
    assert.throws(() => new pkg.CalibratedRepairGuard(bad), RangeError);
  }
});

test("@shobdo/phonology: CompactBigramLM & rescoreCtcBeamHypotheses match web/src/ear_lm.js on real shobdo-ear-lm-v1.json", async () => {
  const webLmMod = await import(pathToFileURL(path.join(REPO_ROOT, "web/src/ear_lm.js")).href);
  const rawLmJson = readJson("web/models/shobdo-ear-lm-v1.json");
  assert.equal(pkg.BOS, "<s>"); assert.equal(pkg.EOS, "</s>");
  assert.equal(pkg.DEFAULT_LM_WEIGHT, 0.10); assert.equal(pkg.DEFAULT_WORD_BONUS, 0.20);
  const [tsLm, tsLmFromStr, jsLm] = [pkg.CompactBigramLM.fromDict(rawLmJson), pkg.CompactBigramLM.fromJSON(JSON.stringify(rawLmJson)), webLmMod.CompactBigramLM.fromDict(rawLmJson)];
  assert.equal(tsLm.vocabSize, jsLm.vocabSize); assert.equal(tsLm.bigramCount, jsLm.bigramCount); assert.equal(tsLm.unkLogp, jsLm.unkLogp);
  assert.ok(tsLm.vocabSize > 1000 && tsLm.bigramCount > 1000);
  const roundTripped = pkg.CompactBigramLM.fromDict(tsLm.toDict());
  assert.equal(roundTripped.vocabSize, tsLm.vocabSize); assert.equal(roundTripped.bigramCount, tsLm.bigramCount); assert.equal(tsLmFromStr.vocabSize, tsLm.vocabSize);
  const scoreTexts = [
    "", "   । , ! ? - ", "আমি আজ সকালে বাড়ি যাব", "বাড\u09bcি এবং গাড\u09bcি করে যায\u09bc",
    "এই কাজ করা হয়েছে এবং তা থেকে অনেক মানুষ উপকৃত হবে", "বাংলাদেশ", "অপরিচিতশব্দ৯৯৯",
    "আজকে office এ নতুন project এর meeting আছে", "We don't need e-mail or Wi-Fi for offline-first v2",
    "constructor toString valueOf hasOwnProperty __proto__", "ধীরে ধীরে এগিয়ে যেতে হবে",
  ];
  for (const t of scoreTexts) {
    assert.deepEqual(pkg.tokenizeLmText(t), webLmMod.tokenizeLmText(t));
    assert.equal(pkg.normalizeTranscriptNfc(t), webLmMod.normalizeTranscriptNfc(t));
    assert.equal(tsLm.score(t, true), jsLm.score(t, true));
    assert.equal(tsLm.score(t, false), jsLm.score(t, false));
    assert.equal(tsLm.score(t, { includeEos: false }), jsLm.score(t, { includeEos: false }));
    assert.equal(roundTripped.score(t, true), tsLm.score(t, true));
  }
  const firstCtx = tsLm.bigrams.keys().next().value;
  const firstNxt = tsLm.bigrams.get(firstCtx).keys().next().value;
  for (const [w, prev] of [
    ["ও", null], ["করে", null], ["unseen_oov_xyz", null], ["toString", null], ["constructor", null], ["__proto__", null],
    [firstNxt, firstCtx], ["unseen_oov_xyz", firstCtx], ["ও", "unseen_prev_ctx"], ["</s>", firstCtx], ["</s>", "unseen_prev_ctx"],
  ]) {
    assert.equal(tsLm.wordLogProb(w, prev), jsLm.wordLogProb(w, prev));
  }
  const nbestCases = [
    [true, 0.10, 0.20, [["এই কাজ কড়া হইছে", -2.10], ["এই কাজ করা হয়েছে", -2.25], ["এই কাজ কোরা হইছে", -2.50]]],
    [true, 0.10, 0.20, [["বাড\u09bcি  থেকে  যায\u09bc", -1.80], ["বাড়ি থেকে যায়", -1.80], ["  বাড\u09bcি থেকে যায\u09bc  ", -3.10], ["বাড়ি থেকে যাবে", -1.15]]],
    [true, 0.0, 0.50, [["এক", -1.00], ["এক দুই", -1.50]]],
    [false, 0.10, 0.20, [["কমল", -1.25], ["অমল", -1.25], ["আমল", -1.25], ["zebra", -1.25], ["alpha", -1.25]]],
    [true, 0.10, 0.20, [["হতে পারে", -Infinity], ["হতে পারে", -2.30], ["করা হবে", -2.40], ["অসম্ভব", -Infinity]]],
    [true, 0.10, 0.20, [{ text: "Office এ meeting আছে", acoustic_score: -1.70 }, { text: "office এ meeting আছে", acousticScore: -1.70 }, { text: "OFFICE এ MEETING আছে", score: -1.90 }]],
    [true, 0.10, 0.20, []],
  ];
  for (const [useLm, lw, wb, hyps] of nbestCases) {
    assert.deepEqual(pkg.rescoreCtcBeamHypotheses(hyps, useLm ? tsLm : null, lw, wb), webLmMod.rescoreCtcBeamHypotheses(hyps, useLm ? jsLm : null, lw, wb));
  }
});
