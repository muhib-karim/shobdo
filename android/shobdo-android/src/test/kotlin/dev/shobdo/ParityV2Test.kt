package dev.shobdo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.net.URL
import java.nio.file.Files
import kotlin.math.ln

/**
 * Cross-platform Shobdo v1.0 parity & security contract test suite for Android/Kotlin SDK.
 * Covers all 4 modalities (Voice v2.0, Sense v2, Ear FC22 v1.0/v1.1, Read DBNet+SVTR),
 * Phonology v2.0 schema bounds, Voice v2.0 4-speaker IDs, and fail-closed HTTPS/redirect allowlist.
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
    fun earFc22StreamingV1AndV11StemCacheContractsHold() {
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
            assertTrue(txt.contains("\"vocab_size\": 1025"))
            assertTrue(txt.contains("\"n_mels\": 80"))
            assertTrue(txt.contains("\"num_layers\": 14"))
            assertTrue(txt.contains("\"chunk_mel_frames\": 32"))
            assertTrue(txt.contains("\"left_context_frames\": 64"))
        }
    }

    @Test
    fun readOcrDbnetAndSvtrLineImgContractsHold() {
        assertEquals(16_000_000L, ReadEngine.MAX_IMAGE_PIXELS)
        assertEquals(10_000_000L, ReadEngine.MAX_IMAGE_BYTES)
        assertEquals(0.92f, ReadEngine.SENSE_CONF_THRESHOLD, 1e-6f)
        assertFalse(ReadEngine.shouldRouteToSenseFix("আমি বাংলায় গান গাই।", 0.95f))
        assertTrue(ReadEngine.shouldRouteToSenseFix("আমি বাংলায় গান গাই।", 0.85f))
        assertTrue(ReadEngine.shouldRouteToSenseFix("\u09bfবাংলা", 0.99f))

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
            assertTrue(txt.contains("\"vocab_size\": 188"))
            assertTrue(txt.contains("\"shobdo-read-det-int8.onnx\""))
            assertTrue(txt.contains("\"shobdo-read-rec-int8.onnx\""))
        }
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
}
