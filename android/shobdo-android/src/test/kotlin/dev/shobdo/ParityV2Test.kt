package dev.shobdo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.URL
import java.nio.file.Files
import java.util.zip.GZIPOutputStream
import kotlin.math.ln

/**
 * Cross-platform Shobdo v1.0.0 parity & security contract test suite for Android/Kotlin SDK.
 * Covers all 4 modalities (Voice v2.0, Sense v2, Ear FC22 v1.3, Read v2.1 DBNet+SVTR),
 * Phonology v2.0 schema bounds, 10-stage BanglaNormalizer parity, CalibratedRepairGuard,
 * Voice v2.0 4-speaker IDs, and fail-closed HTTPS/redirect allowlist.
 */
class ParityV2Test {

    private fun resolveRepoFile(relativePath: String): File? {
        val candidates = listOf(
            File("../../$relativePath"),
            File("../$relativePath"),
            File(relativePath)
        )
        return candidates.firstOrNull { it.isFile }
    }

    private fun assertThrowsIllegalArgument(label: String, block: () -> Unit) {
        try {
            block()
            fail("Expected IllegalArgumentException for: $label")
        } catch (_: IllegalArgumentException) {
            // Expected fail-closed behavior
        }
    }

    @Test
    fun phonologyCanonicalNfcAndSchemaBoundsHold() {
        assertEquals(46, BanglaPhonology.SCHEMA_V1_VOCAB)
        assertEquals(67, BanglaPhonology.SCHEMA_V2_VOCAB)

        // All 3 Bengali nukta recompositions (ড+়->ড়, ঢ+়->ঢ়, য+়->য়)
        assertEquals("বা\u09dcি যাব", BanglaPhonology.canonicalNfc("বা\u09a1\u09bcি যাব"))
        assertEquals("দৃ\u09dd", BanglaPhonology.canonicalNfc("দৃ\u09a2\u09bc"))
        assertEquals("বাংলা\u09df গান গাই", BanglaPhonology.canonicalNfc("বাংলা\u09af\u09bc গান গাই"))
        assertEquals("", BanglaPhonology.canonicalNfc(""))

        // Stage-1 Unicode sanitization strips bidi/ZWSP/BOM while preserving Bengali rya-phala
        assertEquals(
            "বাংলাদেশ ঢাকা কলকাতা",
            BanglaPhonology.stage1Unicode("\u202eবাংলাদেশ\u202c \u2066ঢাকা\u2069 \u200eকলকাতা\u200f")
        )
        assertEquals(
            "র\u200d\u09cdযাব আমি",
            BanglaPhonology.stage1Unicode("\u202a\u202b\u202dর\u200d\u09cdযাব\u202c \u2067\u2068আ\u200cমি\u2069")
        )

        // Schema v1 valid bounds [0, 46)
        BanglaPhonology.validateIds(intArrayOf(0, 1, 2, 45), schema = 1)
        assertThrowsIllegalArgument("schema v1 negative ID") {
            BanglaPhonology.validateIds(intArrayOf(-1), schema = 1)
        }
        assertThrowsIllegalArgument("schema v1 upper bound 46") {
            BanglaPhonology.validateIds(intArrayOf(46), schema = 1)
        }
        assertThrowsIllegalArgument("schema v2 token ID leaked into schema v1") {
            BanglaPhonology.validateIds(intArrayOf(55), schema = 1)
        }

        // Schema v2 valid bounds [0, 67)
        BanglaPhonology.validateIds(intArrayOf(0, 1, 46, 55, 66), schema = 2)
        assertThrowsIllegalArgument("schema v2 negative ID") {
            BanglaPhonology.validateIds(intArrayOf(-1), schema = 2)
        }
        assertThrowsIllegalArgument("schema v2 upper bound 67") {
            BanglaPhonology.validateIds(intArrayOf(67), schema = 2)
        }
    }

    @Test
    fun voiceV2FourSpeakerIdsAndEngineContractHold() {
        // Canonical Voice v2.0 4-speaker IDs & indices (bn-IN + bn-BD)
        val v2Speakers = listOf("in_female", "in_male", "bd_female", "bd_male")
        val v1Speakers = listOf("female", "male")
        assertEquals(0L, v2Speakers.indexOf("in_female").toLong())
        assertEquals(1L, v2Speakers.indexOf("in_male").toLong())
        assertEquals(2L, v2Speakers.indexOf("bd_female").toLong())
        assertEquals(3L, v2Speakers.indexOf("bd_male").toLong())
        assertEquals(2, v1Speakers.size)

        // Verify VoiceEngine.speakIds signature matches ONNX I/O contract
        // (tokens, weight, voice, speed, pitch_shift, pitch_range -> audio)
        val speakMethod = VoiceEngine::class.java.getDeclaredMethod(
            "speakIds",
            LongArray::class.java,
            LongArray::class.java,
            java.lang.Long.TYPE,
            java.lang.Float.TYPE,
            java.lang.Float.TYPE,
            java.lang.Float.TYPE
        )
        assertEquals(FloatArray::class.java, speakMethod.returnType)

        // Verify Voice v2.0 and v0.1 sidecars when running inside repository
        val v2Meta = resolveRepoFile("web/models/shobdo-voice-v2-lite-int8.json")
        if (v2Meta != null) {
            val txt = v2Meta.readText()
            assertTrue(txt.contains("ebda3248dd817da20ecc2a4d0dfe6332c6942b556e6dd67c19465d8606ae66dd"))
            for (spk in v2Speakers) {
                assertTrue("Voice v2 sidecar missing speaker $spk", txt.contains("\"$spk\""))
            }
            for (inp in listOf("tokens", "weight", "voice", "speed", "pitch_shift", "pitch_range")) {
                assertTrue("Voice v2 sidecar missing input $inp", txt.contains("\"$inp\""))
            }
        }
        val v1Meta = resolveRepoFile("web/models/shobdo-voice-v0.1.json")
        if (v1Meta != null) {
            assertTrue(v1Meta.readText().contains("c9f5b3068331a4c31d5fbe977545d5c0885629a0034d45c4de68340e7417990d"))
        }
    }

    @Test
    fun senseV2FrontendModesAndEngineContractHold() {
        assertEquals(187, SenseFrontend.VOCAB_SIZE_V1)
        assertEquals(197, SenseFrontend.VOCAB_SIZE_V2)
        assertEquals(20, SenseFrontend.CHAR_FEAT_DIM)

        val expectedModes = listOf(
            "<bn>", "<mix>", "<dialect>", "<fix>",
            "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>"
        )
        assertEquals(expectedModes, SenseFrontend.MODES_V2)
        for (mode in expectedModes) {
            assertTrue("Expected Sense v2 mode $mode to be supported", SenseFrontend.isSupportedMode(mode))
        }
        assertFalse(SenseFrontend.isSupportedMode(""))
        assertFalse(SenseFrontend.isSupportedMode("<unknown>"))
        assertFalse(SenseFrontend.isSupportedMode("bn"))

        // Verify SenseEngine greedy decode & piece decoding contracts
        val decodeGreedy = SenseEngine::class.java.getDeclaredMethod(
            "decodeGreedy",
            LongArray::class.java,
            FloatArray::class.java,
            java.lang.Integer.TYPE
        )
        assertNotNull(decodeGreedy)
        val decodePieces = SenseEngine::class.java.getDeclaredMethod("decodePieces", IntArray::class.java)
        assertEquals(String::class.java, decodePieces.returnType)

        val senseMeta = resolveRepoFile("web/models/shobdo-sense-meta.json")
        if (senseMeta != null) {
            val txt = senseMeta.readText()
            val v1SenseFp = "5019973461fce8a224a45f4dd08b27bee636f3b1ce80202690de799ea21157d8"
            val v2SenseFp = "c843a5953d5b3412dffaad48d1b9d1768d746d20c32990e9260937a6fc628246"
            if (txt.contains("\"version\": 2")) {
                assertTrue("Sense v2 meta missing v2 frontend fingerprint", txt.contains(v2SenseFp))
            } else {
                assertTrue("Sense v1 meta missing v1 frontend fingerprint", txt.contains(v1SenseFp))
            }
            assertTrue(txt.contains("\"dec_layers\": 8"))
            assertTrue(txt.contains("\"dec_n_heads\": 6"))
            assertTrue(txt.contains("\"dec_d_kv\": 64"))
            assertTrue(txt.contains("\"feature_dim\": 20"))
        }
    }

    @Test
    fun earFc22StreamingV13StemCacheAndLmContractsHold() {
        assertEquals("1.3", EarEngine.MODEL_VERSION)
        assertEquals("shobdo-ear-lm-v1.json", EarEngine.LM_ARTIFACT_FILENAME)
        assertEquals(0.10f, EarEngine.LM_WEIGHT_DEFAULT, 1e-6f)
        assertEquals(0.20f, EarEngine.WORD_BONUS_DEFAULT, 1e-6f)
        assertEquals(8, EarEngine.BEAM_SIZE_DEFAULT)
        assertEquals(1e-6f, EarEngine.LOG_FLOOR, 1e-12f)
        assertEquals(ln(1e-6).toFloat(), EarEngine.SILENCE_LOG_MEL, 1e-5f)

        // Exact FC22 default dimensions: layers=14, heads=4, dModel=256 (headDim=64), leftCtx=64, convK=9, nMels=80
        val numLayers = 14
        val numHeads = 4
        val leftCtx = 64
        val dModel = 256
        val headDim = dModel / numHeads // 64
        val convKernel = 9
        val nMels = 80
        val cStem = dModel / 2 // 128
        val f1 = (nMels + 1) / 2 // 40
        val f2 = (f1 + 1) / 2 // 20

        val state = EarEngine.StreamState(
            cacheK = FloatArray(numLayers * numHeads * leftCtx * headDim),
            cacheV = FloatArray(numLayers * numHeads * leftCtx * headDim),
            cacheConv = FloatArray(numLayers * dModel * (convKernel - 1)),
            cacheLen = FloatArray(1),
            cacheS1 = FloatArray(1 * 1 * 2 * nMels),
            cacheS2 = FloatArray(1 * cStem * 2 * f1),
            cacheS3 = FloatArray(1 * cStem * 2 * f2)
        )
        assertEquals(229_376, state.cacheK.size)
        assertEquals(229_376, state.cacheV.size)
        assertEquals(28_672, state.cacheConv.size)
        assertEquals(1, state.cacheLen.size)
        assertEquals(160, state.cacheS1.size)
        assertEquals(10_240, state.cacheS2.size)
        assertEquals(5_120, state.cacheS3.size)
        assertEquals(0, state.lastToken)

        // Verify EarEngine streaming method contracts via reflection
        assertNotNull(EarEngine::class.java.getDeclaredMethod("newStreamState"))
        assertNotNull(
            EarEngine::class.java.getDeclaredMethod(
                "prepareChunk",
                FloatArray::class.java,
                java.lang.Boolean.TYPE
            )
        )
        assertNotNull(EarEngine::class.java.getDeclaredMethod("decodeTokens", IntArray::class.java))
        assertNotNull(
            EarEngine::class.java.getDeclaredMethod(
                "stepChunk",
                FloatArray::class.java,
                EarEngine.StreamState::class.java,
                java.lang.Boolean.TYPE
            )
        )

        val earMeta = resolveRepoFile("web/models/shobdo-ear-meta.json")
        if (earMeta != null) {
            val txt = earMeta.readText()
            assertTrue(txt.contains("\"version\": \"1.3\""))
            assertTrue(txt.contains("\"vocab_size\": 1025"))
            assertTrue(txt.contains("\"n_mels\": 80"))
            assertTrue(txt.contains("\"num_layers\": 14"))
            assertTrue(txt.contains("\"chunk_mel_frames\": 32"))
            assertTrue(txt.contains("\"left_context_frames\": 64"))
        }
    }

    @Test
    fun readOcrDbnetAndSvtrLineImgContractsHold() {
        assertEquals("2.2", ReadEngine.MODEL_VERSION)
        assertEquals(16_000_000L, ReadEngine.MAX_IMAGE_PIXELS)
        assertEquals(10_000_000L, ReadEngine.MAX_IMAGE_BYTES)
        assertEquals(0.92f, ReadEngine.SENSE_CONF_THRESHOLD, 1e-6f)
        assertEquals(0.60f, ReadEngine.CALIBRATED_CONF_THRESHOLD, 1e-6f)
        assertEquals(0.08f, ReadEngine.CALIBRATED_MAX_EDIT_RATIO, 1e-6f)
        assertFalse(ReadEngine.shouldRouteToSenseFix("আমি বাংলায় গান গাই।", 0.95f))
        assertTrue(ReadEngine.shouldRouteToSenseFix("আমি বাংলায় গান গাই।", 0.85f))
        assertTrue(ReadEngine.shouldRouteToSenseFix("\u09bfবাংলা", 0.99f))
        assertTrue(ReadEngine.shouldRouteToSenseFix("\u09c4বাংলা", 0.99f))
        assertTrue(ReadEngine.shouldRouteToSenseFix("কা\u09be বাংলা", 0.99f))
        assertFalse(ReadEngine.isValidBengaliNfc("কা\u09be"))
        assertFalse(ReadEngine.isValidBengaliNfc("বাংলা\u09cd\u09cdদেশ"))

        val line = ReadEngine.LineResult(text = "আমি বাংলায় গান গাই।", confidence = 0.98f)
        assertEquals("আমি বাংলায় গান গাই।", line.text)
        assertEquals(0.98f, line.confidence, 1e-6f)

        // Verify ReadEngine detector ("image") & recognizer ("line_img", H=48) contracts
        val detectMethod = ReadEngine::class.java.getDeclaredMethod(
            "detectTextMap",
            FloatArray::class.java,
            java.lang.Integer.TYPE,
            java.lang.Integer.TYPE
        )
        assertEquals(FloatArray::class.java, detectMethod.returnType)

        val recognizeMethod = ReadEngine::class.java.getDeclaredMethod(
            "recognizeLine",
            FloatArray::class.java,
            java.lang.Integer.TYPE,
            java.lang.Integer.TYPE
        )
        assertEquals(ReadEngine.LineResult::class.java, recognizeMethod.returnType)

        val readMeta = resolveRepoFile("web/models/shobdo-read-meta.json")
        if (readMeta != null) {
            val txt = readMeta.readText()
            assertTrue(txt.contains("\"version\": \"2.1\""))
            assertTrue(txt.contains("\"vocab_size\": 188"))
            assertTrue(txt.contains("\"shobdo-read-det-int8.onnx\""))
            assertTrue(txt.contains("\"shobdo-read-rec-int8.onnx\""))
        }
    }

    @Test
    fun banglaNormalizerV1ParityAndIdempotencyHold() {
        // Stage-1 bidi, ZWSP, BOM, NBSP stripping while preserving Bengali rya-phala
        assertEquals(
            "বাংলাদেশ ঢাকা কলকাতা",
            BanglaNormalizer.normalizeText("\u202eবাংলাদেশ\u202c \u2066ঢাকা\u2069 \u200eকলকাতা\u200f")
        )
        assertEquals(
            "বাংলাদেশ সুন্দর",
            BanglaNormalizer.normalizeText("\ufeffবাংলা\u200bদেশ\u00a0সুন্দর")
        )
        assertEquals(
            "র\u200d\u09cdযাব আমি",
            BanglaNormalizer.normalizeText("\u202a\u202b\u202dর\u200d\u09cdযাব\u202c \u2067\u2068আ\u200cমি\u2069")
        )

        // Tatsama ordinals with decomposed or composed nukta \u09df (2yo/3yo)
        assertEquals("দ্বিতী\u09df", BanglaNormalizer.normalizeText("২\u09af\u09bc"))
        assertEquals("দ্বিতী\u09df", BanglaNormalizer.normalizeText("২\u09df"))
        assertEquals("তৃতী\u09df", BanglaNormalizer.normalizeText("৩\u09af\u09bc"))
        assertEquals("তৃতী\u09df", BanglaNormalizer.normalizeText("৩\u09df"))

        // Negative percentages, decimals, currency, integers, ranges
        assertEquals("মাইনাস বারো দশমিক পাঁচ শতাংশ", BanglaNormalizer.normalizeText("-12.5%"))
        assertEquals("মাইনাস বি\u09dfাল্লিশ দশমিক পাঁচ", BanglaNormalizer.normalizeText("-42.5"))
        assertEquals("মাইনাস পঞ্চাশ টাকা", BanglaNormalizer.normalizeText("-৳50"))
        assertEquals("মাইনাস বি\u09dfাল্লিশ", BanglaNormalizer.normalizeText("-৪২"))
        assertEquals("দশ থেকে পনেরো", BanglaNormalizer.normalizeText("১০-১৫"))

        // Composed-nukta idempotency across currency, dates, phones, abbreviations, and koti
        val idempotentCases = listOf(
            "৳১,২৫,০০০.৫০" to "এক লক্ষ পঁচিশ হাজার টাকা পঞ্চাশ প\u09dfসা",
            "৳50.75" to "পঞ্চাশ টাকা পঁচাত্তর প\u09dfসা",
            "ড. মো. করিমের জ্বর ৯৮.৬°F।" to "ডক্টর মোহাম্মদ করিমের জ্বর আটানব্বই দশমিক ছ\u09df ডিগ্রি ফারেনহাইট।",
            "১৬ই ডিসেম্বর ১৯৭১ ও ২৬/০৩/২০২৬" to "ষোলোই ডিসেম্বর উনিশশো একাত্তর ও ছাব্বিশে মার্চ দুই হাজার ছাব্বিশ",
            "+৮৮০১৭১২-৩৪৫৬৭৮" to "প্লাস আট আট শূন্য এক সাত এক দুই তিন চার পাঁচ ছ\u09df সাত আট",
            "১,০০,০০,০০,০০০" to "একশো কোটি"
        )
        for ((src, exp) in idempotentCases) {
            val got = BanglaNormalizer.normalizeText(src)
            assertEquals("Normalizer mismatch for $src", exp, got)
            assertEquals("Normalizer not idempotent for $src", got, BanglaNormalizer.normalizeText(got))
        }
    }

    @Test
    fun calibratedRepairGuardV1ContractsHold() {
        val calibrated = CalibratedRepairGuard.calibrated()
        assertEquals(0.60f, calibrated.confThreshold, 1e-6f)
        assertEquals(0.08f, calibrated.maxEditRatio, 1e-6f)

        val ocr = CalibratedRepairGuard.forOcr()
        assertEquals(0.92f, ocr.confThreshold, 1e-6f)
        assertEquals(0.18f, ocr.maxEditRatio, 1e-6f)

        val asr = CalibratedRepairGuard.forAsr()
        assertEquals(0.85f, asr.confThreshold, 1e-6f)
        assertEquals(0.22f, asr.maxEditRatio, 1e-6f)

        // High-confidence valid NFC bypasses Sense at 0 ms overhead
        val bypass = calibrated.repair("আমি আজ সকালে বা\u09dcি যাব", confidence = 0.65f) { "হ্যালো ও\u09dfার্ল্ড" }
        assertTrue(bypass.bypassed)
        assertFalse(bypass.accepted)
        assertEquals("high_confidence_bypass", bypass.reason)

        // Malformed Bengali NFC forces Sense repair even at 0.99 confidence
        val fixedKar = calibrated.repair("\u09bfবাংলাদেশ আজ অনেক এগি\u09dfে", confidence = 0.99f) { "বাংলাদেশ আজ অনেক এগি\u09dfে" }
        assertFalse(fixedKar.bypassed)
        assertTrue(fixedKar.accepted)
        assertEquals("accepted", fixedKar.reason)

        // Reject degenerate repetition while preserving natural 2x Bengali reduplication
        val loop = asr.repair("আমি আজ বাংলা শিখি", confidence = 0.50f) { "আমি আজ বাংলাবাংলাবাংলা শিখি" }
        assertFalse(loop.accepted)
        assertEquals("degenerate_repetition", loop.reason)

        val redup = asr.repair("ধীরে ধীরে হেঁটে বারি যাব", confidence = 0.55f) { "ধীরে ধীরে হেঁটে বা\u09dcি যাব।" }
        assertTrue(redup.accepted)
        assertEquals("accepted", redup.reason)

        // Reject mode/dialect tag leak and spurious Latin on pure Bengali input
        val tagLeak = asr.repair("আমি আজ সকালে বা\u09dcি যাব", confidence = 0.50f) { "<fix> আমি আজ সকালে বা\u09dcি যাব" }
        assertFalse(tagLeak.accepted)
        assertEquals("spurious_script_switch", tagLeak.reason)

        // Reject deletion of authentic code-mixed Latin token while permitting OCR 1-char glitch removal
        val latinDel = calibrated.repair(
            "আজকে সকালে আমরা সবাই মিলে ঢাকার ব\u09dc ব\u09dc অফিসে গি\u09dfে একটি জরুরি PDF ফাইল জমা দি\u09dfে বা\u09dcি ফিরে আসব",
            confidence = 0.50f
        ) {
            "আজকে সকালে আমরা সবাই মিলে ঢাকার ব\u09dc ব\u09dc অফিসে গি\u09dfে একটি জরুরি ফাইল জমা দি\u09dfে বা\u09dcি ফিরে আসব"
        }
        assertFalse(latinDel.accepted)
        assertEquals("latin_token_deleted", latinDel.reason)

        val ocrGlitch = calibrated.repair(
            "আজকে সকালে শহরে অsংখ্য মানুষ জ\u09dcো হ\u09dfেছে",
            confidence = 0.55f
        ) {
            "আজকে সকালে শহরে অসংখ্য মানুষ জ\u09dcো হ\u09dfেছে"
        }
        assertTrue(ocrGlitch.accepted)
        assertEquals("accepted", ocrGlitch.reason)

        // Fail-closed parameter validation
        assertThrowsIllegalArgument("invalid confThreshold") { CalibratedRepairGuard(confThreshold = 1.5f) }
        assertThrowsIllegalArgument("invalid maxEditRatio") { CalibratedRepairGuard(maxEditRatio = -0.1f) }
        assertThrowsIllegalArgument("invalid maxNgramRepeats") { CalibratedRepairGuard(maxNgramRepeats = 1) }
    }

    @Test
    fun modelManagerHttpsRedirectAllowlistAndSha256Hold() {
        assertEquals(30_000_000L, ShobdoModelManager.MAX_FILE_BYTES)
        assertEquals(5, ShobdoModelManager.MAX_REDIRECTS)
        assertEquals(".hf.co", ShobdoModelManager.ALLOWED_HOST_SUFFIX)

        // Allowed official HTTPS mirrors & redirect targets
        val allowedUrls = listOf(
            "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-voice-v2-lite-int8.onnx",
            "https://objects.githubusercontent.com/github-production-release-asset/shobdo.onnx",
            "https://raw.githubusercontent.com/muhib-karim/shobdo/main/shobdo/registry.v2.json",
            "https://release-assets.githubusercontent.com/github-production-release-asset/shobdo.onnx",
            "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-voice-v2-lite-int8.onnx",
            "https://cdn-lfs.hf.co/repos/shobdo.onnx",
            "https://cdn-lfs-us-1.hf.co/repos/shobdo.onnx",
            "https://cas-bridge.xethub.hf.co/xet/blob",
            "https://GITHUB.COM./muhib-karim/shobdo"
        )
        for (raw in allowedUrls) {
            assertEquals("https", ShobdoModelManager.validateUrl(raw).protocol)
        }

        // Valid redirect hop resolution (huggingface.co -> cdn-lfs-us-1.hf.co, github.com -> objects.githubusercontent.com)
        val hfOrigin = ShobdoModelManager.validateUrl(
            "https://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo-ear-fc22-int8.onnx"
        )
        val hfHop = URL(hfOrigin, "https://cdn-lfs-us-1.hf.co/repos/shobdo-ear-fc22-int8.onnx")
        assertEquals("cdn-lfs-us-1.hf.co", ShobdoModelManager.validateUrl(hfHop.toString()).host)

        val ghOrigin = ShobdoModelManager.validateUrl(
            "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo-read-rec-int8.onnx"
        )
        val ghHop = URL(ghOrigin, "https://objects.githubusercontent.com/release/shobdo-read-rec-int8.onnx")
        assertEquals("objects.githubusercontent.com", ShobdoModelManager.validateUrl(ghHop.toString()).host)

        // Untrusted, downgrade, file://, and SSRF IP URLs must fail closed
        val blockedUrls = listOf(
            "http://github.com/muhib-karim/shobdo/releases/download/v1.0.0/shobdo.onnx",
            "http://huggingface.co/muhib-karim/shobdo/resolve/main/shobdo.onnx",
            "http://cdn-lfs.hf.co/repos/shobdo.onnx",
            "file:///etc/passwd",
            "ftp://github.com/shobdo.onnx",
            "https://127.0.0.1/shobdo.onnx",
            "https://169.254.169.254/latest/meta-data/",
            "https://[::1]/shobdo.onnx",
            "https://10.0.0.1/shobdo.onnx",
            "https://localhost/shobdo.onnx",
            "https://evil.example/shobdo.onnx",
            "https://evil@github.com/shobdo.onnx",
            "https://evilhf.co/shobdo.onnx",
            "https://hf.co/shobdo.onnx",
            "https://cdn-lfs.hf.co.evil.com/shobdo.onnx"
        )
        for (raw in blockedUrls) {
            assertThrowsIllegalArgument("blocked URL $raw") {
                ShobdoModelManager.validateUrl(raw)
            }
        }

        // Untrusted redirect hop from an allowed origin must fail closed
        val evilHop = URL(hfOrigin, "https://evil.example/payload.onnx")
        assertThrowsIllegalArgument("untrusted redirect hop") {
            ShobdoModelManager.validateUrl(evilHop.toString())
        }
        val ssrfHop = URL(ghOrigin, "http://169.254.169.254/latest/meta-data/")
        assertThrowsIllegalArgument("SSRF redirect hop") {
            ShobdoModelManager.validateUrl(ssrfHop.toString())
        }

        // Malformed host allowlist edge cases
        assertFalse(ShobdoModelManager.isAllowedHost(null))
        assertFalse(ShobdoModelManager.isAllowedHost(""))
        assertFalse(ShobdoModelManager.isAllowedHost("evilhf.co"))
        assertFalse(ShobdoModelManager.isAllowedHost("cdn-lfs.hf.co.evil.com"))
        assertFalse(ShobdoModelManager.isAllowedHost(".hf.co"))
        assertFalse(ShobdoModelManager.isAllowedHost("a..b.hf.co"))
        assertFalse(ShobdoModelManager.isAllowedHost("hf.co"))

        // SHA-256 verification and fail-closed ensureVerified cache contract
        val tmpDir = Files.createTempDirectory("shobdo-android-test").toFile()
        try {
            val cached = File(tmpDir, "probe.bin")
            cached.writeBytes("shobdo".toByteArray(Charsets.UTF_8))
            val expectedHash = "fa38d6a0ee6e973fd3190f5e0323a18c33e670816f815700928564683a9f6014"
            assertEquals(expectedHash, ShobdoModelManager.sha256Hex(cached))

            // Verified cache hit returns immediately without network access
            val resolved = ShobdoModelManager.ensureVerified(
                cacheDir = tmpDir,
                filename = "probe.bin",
                expectedSha256 = expectedHash,
                mirrorUrl = "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/probe.bin"
            )
            assertEquals(cached.absolutePath, resolved.absolutePath)

            // Reject short/missing SHA-256 and disallowed URLs fail-closed
            assertThrowsIllegalArgument("short SHA-256") {
                ShobdoModelManager.ensureVerified(
                    cacheDir = tmpDir,
                    filename = "probe.bin",
                    expectedSha256 = "abcd",
                    mirrorUrl = "https://github.com/muhib-karim/shobdo/releases/download/v1.0.0/probe.bin"
                )
            }
            assertThrowsIllegalArgument("disallowed mirror in ensureVerified") {
                ShobdoModelManager.ensureVerified(
                    cacheDir = tmpDir,
                    filename = "probe.bin",
                    expectedSha256 = expectedHash,
                    mirrorUrl = "http://evil.example/probe.bin"
                )
            }
        } finally {
            tmpDir.deleteRecursively()
        }

        // Validate every mirror URL in web/models/manifest.v2.json passes validateUrl
        val manifestFile = resolveRepoFile("web/models/manifest.v2.json")
        if (manifestFile != null) {
            val urlRegex = Regex("\"(?:hf_url|release_url)\"\\s*:\\s*\"([^\"]+)\"")
            val matches = urlRegex.findAll(manifestFile.readText()).toList()
            assertTrue("Expected >= 10 external mirror URLs in manifest.v2.json", matches.size >= 10)
            for (m in matches) {
                val mirrorUrl = m.groupValues[1]
                assertEquals("https", ShobdoModelManager.validateUrl(mirrorUrl).protocol)
            }
        }
    }

    @Test
    fun parityV2FixtureContractHoldsWhenPresent() {
        val fixture = resolveRepoFile("tests/fixtures/parity_v2.json") ?: return
        val txt = fixture.readText()
        assertTrue("Expected schema_version 2 in parity_v2.json", txt.contains("\"schema_version\": 2"))
        assertTrue(txt.contains("\"voice_v2_cases\""))
        assertTrue(txt.contains("\"sense_v2_cases\""))
        assertEquals("আমি বাংলা\u09df গান গাই।", BanglaPhonology.canonicalNfc("আমি বাংলা\u09af\u09bc গান গাই।"))
    }

    @Test
    fun modifiedKneserNeyLmAndEarRescoringContractsHold() {
        assertEquals(2, ModifiedKneserNeyLM.SCHEMA_VERSION)
        assertEquals("shobdo-ear-kn3-lm.json.gz", ModifiedKneserNeyLM.ARTIFACT_FILENAME)
        assertEquals(0.20, ModifiedKneserNeyLM.DEFAULT_LM_WEIGHT, 1e-12)
        assertEquals(0.15, ModifiedKneserNeyLM.DEFAULT_WORD_BONUS, 1e-12)
        assertEquals(0.70, ModifiedKneserNeyLM.DEFAULT_CHAR_BACKOFF_WEIGHT, 1e-12)
        assertEquals(0.0, ModifiedKneserNeyLM.FAST_CHAR_BACKOFF_WEIGHT, 1e-12)

        assertEquals("shobdo-ear-kn3-lm.json.gz", EarEngine.KN3_LM_ARTIFACT_FILENAME)
        assertEquals(0.20, EarEngine.KN3_LM_WEIGHT_DEFAULT, 1e-12)
        assertEquals(0.15, EarEngine.KN3_WORD_BONUS_DEFAULT, 1e-12)
        assertEquals(0.70, EarEngine.KN3_CHAR_BACKOFF_WEIGHT_DEFAULT, 1e-12)
        assertEquals(0.0, EarEngine.KN3_CHAR_BACKOFF_WEIGHT_FAST, 1e-12)

        // NFC + Bengali nukta normalization and tokenization parity with shobdo/kn_lm.py
        assertEquals("আমি বাংলা\u09df গান গাই", normalizeKnText("  আমি   বাংলা\u09af\u09bc  গান গাই  "))
        assertEquals("ডা\u09dcি দৃ\u09dd বাংলা\u09df", normalizeKnText("ডা\u09a1\u09bcি দৃ\u09a2\u09bc বাংলা\u09af\u09bc"))
        assertEquals(
            listOf("ডা\u09dcি", "office", "এ", "যাব"),
            tokenizeKnText("ডা\u09a1\u09bcি Office-এ যাব")
        )

        // Orthography penalty parity for clean Bengali vs malformed CTC clusters
        assertEquals(0.0, banglaOrthographyPenaltyPerChar("বাংলাদেশ"), 1e-12)
        assertEquals(-0.55, banglaOrthographyPenaltyPerChar("\u09bfবাংলা"), 1e-12)
        assertEquals(-0.99, banglaOrthographyPenaltyPerChar("বাংলা\u09cd\u09cdদেশ"), 1e-12)
        assertEquals(-4.4 / 3.0, banglaOrthographyPenaltyPerChar("কা\u09be"), 1e-12)
        assertEquals(-1.1, banglaOrthographyPenaltyPerChar("বাংলা\u09cd"), 1e-12)
        assertEquals(-4.0, banglaOrthographyPenaltyPerChar(""), 1e-12)

        // Synthetic schema_version=2 gzipped KN3 LM round-trip & char-4gram OOV backoff check
        val syntheticJson = "{" +
            "\"schema_version\":2," +
            "\"v\":[\"<s>\",\"</s>\",\"আমি\",\"বাংলা\u09df\",\"গান\",\"গাই\"]," +
            "\"u\":[[1,-1.5],[2,-2.0],[3,-2.5],[4,-2.2],[5,-2.3]]," +
            "\"b\":[[0,[[2,-0.6]],-0.5],[2,[[3,-0.4]],-0.5],[3,[[4,-0.3]],-0.5],[4,[[5,-0.3]],-0.5],[5,[[1,-0.2]],-0.5]]," +
            "\"t\":[[0,0,[[2,-0.5]],-0.4],[0,2,[[3,-0.3]],-0.4],[2,3,[[4,-0.25]],-0.4],[3,4,[[5,-0.25]],-0.4]]," +
            "\"c\":{\"u\":{\"ব\":-2.0,\"া\":-2.0,\"ং\":-2.2,\"ল\":-2.1,\"দ\":-2.2,\"ে\":-2.1,\"শ\":-2.3,\"\$\":-2.0}," +
            "\"n2\":{\"^\":{\"ব\":-1.2}},\"n3\":{\"^^\":{\"ব\":-1.1}},\"n4\":{\"^^^\":{\"ব\":-1.0}}," +
            "\"bo2\":{\"^\":-0.5},\"bo3\":{\"^^\":-0.5},\"bo4\":{\"^^^\":-0.5},\"unk\":-8.0,\"ref\":-2.5}," +
            "\"unk\":-12.0,\"tail\":-9.5,\"ceil\":-7.0,\"slope\":2.5,\"cw\":0.70," +
            "\"d2\":[0.5,1.0,1.5],\"d3\":[0.5,1.0,1.5],\"meta\":{\"schema_version\":2}" +
            "}"
        val bos = ByteArrayOutputStream()
        GZIPOutputStream(bos).use { gz -> gz.write(syntheticJson.toByteArray(Charsets.UTF_8)) }
        val synLm = ModifiedKneserNeyLM.fromGzipBytes(bos.toByteArray())
        val synCharLm: Char4GramBackoffLM = synLm.charLm
        assertEquals(2, synLm.schemaVersion)
        assertEquals(5, synLm.vocabSize)
        assertEquals(5, synLm.bigramCount)
        assertEquals(4, synLm.trigramCount)
        assertEquals(11, synCharLm.numEntries)
        assertEquals(-1.0, synCharLm.charLogProb("ব", "^^^"), 1e-12)
        assertEquals(-0.25, synLm.wordLogProb("গান", prev = "বাংলা\u09df", prev2 = "আমি"), 1e-12)
        assertEquals(-12.0, synLm.oovLogProb("বাংলাদেশ", charBackoffWeight = 0.0), 1e-12)
        assertTrue(
            synLm.oovLogProb("বাংলাদেশ", charBackoffWeight = 0.70) >
                synLm.oovLogProb("\u09bfবাংলা\u09cd\u09cd", charBackoffWeight = 0.70)
        )

        // Fail-closed checks for empty bytes and unsupported schema_version
        assertThrowsIllegalArgument("empty KN3 LM bytes") {
            ModifiedKneserNeyLM.fromGzipBytes(ByteArray(0))
        }
        assertThrowsIllegalArgument("unsupported schema_version") {
            ModifiedKneserNeyLM.fromJson("{\"schema_version\":99,\"v\":[]}")
        }

        // Verify EarEngine KN3 rescoring reflection signature & NFC duplicate log-sum-exp merge
        assertNotNull(
            EarEngine::class.java.getDeclaredMethod(
                "rescoreHypothesesWithKnLm",
                List::class.java,
                ModifiedKneserNeyLM::class.java,
                java.lang.Double.TYPE,
                java.lang.Double.TYPE,
                java.lang.Double.TYPE,
                java.lang.Boolean.TYPE
            )
        )
        val synRanked = EarEngine.rescoreHypothesesWithKnLm(
            hypotheses = listOf(
                "আমি বাংলা\u09af\u09bc গান গাই" to -2.5,
                "আমি বাংলা\u09df গান গাই" to -3.0,
                "আমি বংলা\u09df গান গাই" to -2.3
            ),
            lm = synLm
        )
        assertEquals(2, synRanked.size)
        assertEquals("আমি বাংলা\u09df গান গাই", synRanked[0].text)
        assertEquals(0, synRanked[0].oovCount)
        assertEquals(1, synRanked[1].oovCount)

        // Verify shipped shobdo-ear-kn3-lm.json.gz bit-exact parity when running inside repository
        val kn3File = resolveRepoFile("web/models/shobdo-ear-kn3-lm.json.gz")
        if (kn3File != null) {
            val shippedLm = ModifiedKneserNeyLM.fromFile(kn3File)
            assertEquals(30_001, shippedLm.vocabSize)
            assertEquals(45_000, shippedLm.bigramCount)
            assertEquals(35_000, shippedLm.trigramCount)
            assertEquals(11_212, shippedLm.charNgramCount)
            assertEquals(-40.819, shippedLm.score("আমি বাংলা\u09df গান গাই"), 1e-6)
            assertEquals(-13.077161363636364, shippedLm.oovLogProb("অপরিচিতনাম", charBackoffWeight = 0.70), 1e-6)
            assertEquals(-16.9344, shippedLm.oovLogProb("অপরিচিতনাম", charBackoffWeight = 0.0), 1e-6)
            assertEquals(-23.248775, shippedLm.oovLogProb("ক\u09cd\u09cdখ\u09be\u09bf", charBackoffWeight = 0.70), 1e-6)

            val hyps = listOf(
                "আমি বাংলা\u09af\u09bc গান গাই" to -2.5,
                "আমি বাংলা\u09df গান গাই" to -3.0,
                "আমি বংলা\u09df গান গাই" to -2.3
            )
            val rankedDefault = rescoreCtcNbestWithKnLm(hyps, shippedLm)
            assertEquals("আমি বাংলা\u09df গান গাই", rankedDefault[0].text)
            assertEquals(-9.589723015819894, rankedDefault[0].score, 1e-6)
            assertEquals(-10.722046666666666, rankedDefault[1].score, 1e-6)

            val rankedFast = EarEngine.rescoreHypothesesWithKnLm(
                hyps,
                shippedLm,
                charBackoffWeight = EarEngine.KN3_CHAR_BACKOFF_WEIGHT_FAST
            )
            assertEquals("আমি বাংলা\u09df গান গাই", rankedFast[0].text)
            assertEquals(-11.26548, rankedFast[1].score, 1e-6)
        }
    }

    @Test
    fun senseActParetoPolicyContractsHold() {
        assertEquals(4, SenseEngine.ACT_MAX_LOOPS)
        assertEquals(10, SenseEngine.SENSE_ACT_EXIT_LOOP.size)

        // Exact EXP-INTERP-002 ACT Pareto policy matching shobdo/__init__.py & web/src/onnx_sense.js
        val expected = mapOf(
            "<g2p>" to (2 to 50.0),
            "<roman>" to (2 to 50.0),
            "<norm>" to (3 to 25.0),
            "<fix>" to (3 to 25.0),
            "<register>" to (3 to 25.0),
            "<en>" to (3 to 25.0),
            "<dialect>" to (4 to 0.0),
            "<bn>" to (4 to 0.0),
            "<mix>" to (4 to 0.0),
            "<punct>" to (4 to 0.0)
        )
        var loopSum = 0.0
        var savedSum = 0.0
        for ((mode, pair) in expected) {
            val (expLoop, expSaved) = pair
            val gotLoop = SenseEngine.recommendActExitLoop(mode)
            val gotSaved = SenseEngine.estimateActFlopsSavedPct(gotLoop, SenseEngine.ACT_MAX_LOOPS)
            assertEquals("ACT exit loop mismatch for $mode", expLoop, gotLoop)
            assertEquals("ACT FLOPs saved mismatch for $mode", expSaved, gotSaved, 1e-9)

            val tel = SenseEngine.actTelemetry(mode)
            assertEquals(mode, tel.mode)
            assertEquals(4, tel.maxLoops)
            assertEquals(expLoop, tel.recommendedExitLoop)
            assertEquals(expSaved, tel.estimatedFlopsSavedPct, 1e-9)
            loopSum += gotLoop
            savedSum += gotSaved
        }
        assertEquals(3.2, loopSum / expected.size, 1e-9)
        assertEquals(20.0, savedSum / expected.size, 1e-9)

        // Unknown mode fallback & maxLoops clamping
        assertEquals(4, SenseEngine.recommendActExitLoop("<unknown>"))
        assertEquals(3, SenseEngine.recommendActExitLoop("<bn>", maxLoops = 3))
        assertEquals(1, SenseEngine.recommendActExitLoop("<g2p>", maxLoops = 1))
        assertEquals(33.3, SenseEngine.estimateActFlopsSavedPct(2, 3), 1e-9)
        assertEquals(0.0, SenseEngine.estimateActFlopsSavedPct(5, 4), 1e-9)
        assertEquals(75.0, SenseEngine.estimateActFlopsSavedPct(0, 4), 1e-9)
    }
}
