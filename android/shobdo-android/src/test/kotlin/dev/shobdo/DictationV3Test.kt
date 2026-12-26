package dev.shobdo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import kotlin.math.PI
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * JUnit4 contract suite for offline Shobdo v3 Android mobile dictation (`DictationV3Engine`).
 * Covers fail-closed SHA-256 verification, RMS+ZCR VAD chunking with overlap, canonical NFC +
 * Bangla spoken punctuation + repetition loop collapse, and end-to-end `dictatePcm16`.
 */
class DictationV3Test {

    private fun sineSpeech(durationMs: Int, sampleRateHz: Int = 16000, freqHz: Double = 320.0, amp: Int = 8000): ShortArray {
        val count = (sampleRateHz * durationMs) / 1000
        return ShortArray(count) { i ->
            val v = sin(2.0 * PI * freqHz * i.toDouble() / sampleRateHz.toDouble()) * amp.toDouble()
            v.roundToInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }
    }

    private fun silence(durationMs: Int, sampleRateHz: Int = 16000): ShortArray =
        ShortArray((sampleRateHz * durationMs) / 1000)

    private fun concatPcm(vararg chunks: ShortArray): ShortArray {
        val total = chunks.sumOf { it.size }
        val out = ShortArray(total)
        var offset = 0
        for (chunk in chunks) {
            System.arraycopy(chunk, 0, out, offset, chunk.size)
            offset += chunk.size
        }
        return out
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
    fun verifySha256HexAndFileSha256ContractsHold() {
        val payload = "shobdo".toByteArray(Charsets.UTF_8)
        val expectedHash = "fa38d6a0ee6e973fd3190f5e0323a18c33e670816f815700928564683a9f6014"

        assertTrue(DictationV3Engine.verifySha256Hex(payload, expectedHash))
        assertTrue(DictationV3Engine.verifySha256Hex(payload, expectedHash.uppercase()))
        assertFalse(DictationV3Engine.verifySha256Hex(payload, "0".repeat(64)))
        assertFalse(DictationV3Engine.verifySha256Hex(payload, ""))
        assertFalse(DictationV3Engine.verifySha256Hex(payload, "   "))
        assertFalse(DictationV3Engine.verifySha256Hex(payload, "abcd"))
        assertFalse(DictationV3Engine.verifySha256Hex(payload, "g".repeat(64)))
        assertFalse(DictationV3Engine.verifySha256Hex(payload, expectedHash + "0"))

        val tmpDir = Files.createTempDirectory("shobdo-v3-sha-test").toFile()
        try {
            val modelFile = File(tmpDir, "ggml-shobdo-asr-v3-mobile-q5_0.bin")
            val modelBytes = "fake-ggml-shobdo-v3-weights".toByteArray(Charsets.UTF_8)
            modelFile.writeBytes(modelBytes)
            val digestHex = MessageDigest.getInstance("SHA-256")
                .digest(modelBytes)
                .joinToString("") { "%02x".format(it) }

            assertTrue(DictationV3Engine.verifyFileSha256(modelFile, digestHex))
            assertFalse(DictationV3Engine.verifyFileSha256(modelFile, "f".repeat(64)))
            assertFalse(DictationV3Engine.verifyFileSha256(modelFile, ""))
            assertFalse(DictationV3Engine.verifyFileSha256(File(tmpDir, "missing.bin"), digestHex))
            assertFalse(DictationV3Engine.verifyFileSha256(tmpDir, digestHex))
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun segmentSpeechPcm16RejectsSilenceExtractsSpeechAndSplitsWithOverlap() {
        val defaultCfg = DictationConfig()
        assertTrue(DictationV3Engine.segmentSpeechPcm16(ShortArray(0), defaultCfg).isEmpty())
        assertTrue(DictationV3Engine.segmentSpeechPcm16(silence(1500), defaultCfg).isEmpty())

        // High-frequency Nyquist alternating noise (ZCR = 1.0 > MAX_SPEECH_ZCR) must be rejected
        val nyquistNoise = ShortArray(16000) { i -> if (i % 2 == 0) 6000 else -6000 }
        assertTrue(DictationV3Engine.segmentSpeechPcm16(nyquistNoise, defaultCfg).isEmpty())

        // Short transient blip (< minSpeechMs = 240 ms) must be rejected
        val shortBlip = concatPcm(silence(300), sineSpeech(90), silence(300))
        assertTrue(DictationV3Engine.segmentSpeechPcm16(shortBlip, defaultCfg).isEmpty())

        // Two distinct voiced utterances separated by 600 ms silence must produce 2 segments
        val twoUtterances = concatPcm(
            silence(600),
            sineSpeech(720, freqHz = 280.0),
            silence(600),
            sineSpeech(840, freqHz = 360.0),
            silence(600)
        )
        val extracted = DictationV3Engine.segmentSpeechPcm16(twoUtterances, defaultCfg)
        assertEquals(2, extracted.size)
        assertTrue(extracted[0].startMs in 550..650)
        assertTrue(extracted[0].endMs in 1280..1400)
        assertTrue(extracted[1].startMs in 1880..1980)
        assertTrue(extracted[1].endMs in 2700..2850)

        // Long continuous speech (5.0 s) with maxChunkSeconds=2.0, overlapMs=250 -> 3 overlapped chunks
        val splitCfg = DictationConfig(maxChunkSeconds = 2.0, overlapMs = 250)
        val longSpeech = sineSpeech(5000, freqHz = 260.0)
        val chunks = DictationV3Engine.segmentSpeechPcm16(longSpeech, splitCfg)
        assertEquals(3, chunks.size)
        assertEquals(0, chunks[0].startMs)
        assertEquals(2000, chunks[0].endMs)
        assertEquals(32_000, chunks[0].samples.size)
        assertEquals(1750, chunks[1].startMs)
        assertEquals(3750, chunks[1].endMs)
        assertEquals(250, chunks[0].endMs - chunks[1].startMs)
        assertEquals(3500, chunks[2].startMs)
        assertEquals(5000, chunks[2].endMs)
        assertEquals(250, chunks[1].endMs - chunks[2].startMs)
    }

    @Test
    fun postprocessDictationHandlesNfcSpokenPunctuationAndRepetitionCollapse() {
        // Canonical NFC + nukta recomposition + all Bangla spoken punctuation commands
        val rawCommands = "আমি বা\u09a1\u09bcি যাচ্ছি দাঁড়ি নতুন লাইন তুমি কেমন আছ প্রশ্নবোধক " +
            "বা\u0982লা\u09af\u09bc দারুণ বিস্ম\u09af\u09bcসূচক কমা আসছি দাড়ি পূর্ণচ্ছেদ"
        val punctOut = DictationV3Engine.applySpokenPunctuation(rawCommands)
        assertEquals(
            "আমি বা\u09dcি যাচ্ছি।\nতুমি কেমন আছ? বাংলা\u09df দারুণ!, আসছি।।",
            punctOut
        )

        // Separate clean end-to-end spoken punctuation sentence
        assertEquals(
            "হ্যালো, কেমন আছেন?\nআমি ঢাকা যাচ্ছি।",
            DictationV3Engine.applySpokenPunctuation(
                "হ্যালো কমা কেমন আছেন প্রশ্নবোধক নতুন লাইন আমি ঢাকা যাচ্ছি পূর্ণচ্ছেদ"
            )
        )
        assertEquals(
            "আমি যাব। তুমি যাবে?",
            DictationV3Engine.applySpokenPunctuation("আমি যাব।তুমি যাবে?")
        )
        assertEquals(
            "এক। দুই। তিন!",
            DictationV3Engine.applySpokenPunctuation("এক দাঁ\u09a1\u09bcি। দুই দা\u09a1\u09bcি তিন বিস্ম\u09af\u09bcসূচক!")
        )

        // Must NOT corrupt Bangla words containing command substrings or comma-grouped digits
        assertEquals(
            "দাম ১,২৫০ টাকা কমানো হলো।",
            DictationV3Engine.applySpokenPunctuation("দাম ১,২৫০ টাকা কমানো হলো দাঁড়ি")
        )

        // Preserve natural 2x Bengali reduplication while collapsing >= 3 consecutive n-gram loops
        assertEquals(
            "ধীরে ধীরে হেঁটে বা\u09dcি যাব",
            DictationV3Engine.collapseRepetitions("ধীরে ধীরে হেঁটে বা\u09dcি যাব")
        )
        assertEquals(
            "ধন্যবাদ",
            DictationV3Engine.collapseRepetitions("ধন্যবাদ ধন্যবাদ ধন্যবাদ ধন্যবাদ")
        )
        assertEquals(
            "আমি বাংলা বলি",
            DictationV3Engine.collapseRepetitions("আমি বাংলা বলি আমি বাংলা বলি আমি বাংলা বলি")
        )
        assertEquals(
            "আজ আবহাওয়া খুব ভালো।",
            DictationV3Engine.collapseRepetitions(
                "আজ আবহাওয়া খুব ভালো আজ আবহাওয়া খুব ভালো আজ আবহাওয়া খুব ভালো।"
            )
        )

        // Full postprocessDictation integration (NFC + loop collapse + spoken punctuation)
        val combined = DictationV3Engine.postprocessDictation(
            "বা\u09a1\u09bcি যাব বা\u09a1\u09bcি যাব বা\u09a1\u09bcি যাব দাঁড়ি " +
                "নতুন লাইন ধীরে ধীরে চলো চলো চলো কমা ঠিক আছে প্রশ্নবোধক"
        )
        assertEquals("বা\u09dcি যাব।\nধীরে ধীরে চলো, ঠিক আছে?", combined)

        // Flags disabled still normalize NFC and respect opt-outs
        val optOut = DictationV3Engine.postprocessDictation(
            "বাংলা\u09af\u09bc কমা ধন্যবাদ ধন্যবাদ ধন্যবাদ",
            spokenPunctuation = false,
            dedupRepetitions = false
        )
        assertEquals("বাংলা\u09df কমা ধন্যবাদ ধন্যবাদ ধন্যবাদ", optOut)
    }

    @Test
    fun dictatePcm16RunsFakeBackendAndEnforcesFailClosedSha256() {
        val seenCalls = ArrayList<Triple<Int, Int, String>>()
        val fakeBackend = object : WhisperBackend {
            override fun transcribePcm16(samples: ShortArray, sampleRateHz: Int, language: String): String {
                seenCalls.add(Triple(samples.size, sampleRateHz, language))
                return if (seenCalls.size == 1) {
                    "আমি বাংলা\u09af\u09bc ডিক্টেট করছি দাঁড়ি"
                } else {
                    "নতুন লাইন ধন্যবাদ ধন্যবাদ ধন্যবাদ"
                }
            }
        }

        // Silence-only input does not invoke Whisper backend
        val silentRes = DictationV3Engine.dictatePcm16(silence(900), fakeBackend)
        assertEquals("", silentRes.text)
        assertEquals("", silentRes.rawText)
        assertEquals(0, silentRes.segmentCount)
        assertEquals(0.9, silentRes.durationSeconds, 1e-6)
        assertEquals("mobile-q5_0", silentRes.tier)
        assertFalse(silentRes.sha256Verified)
        assertTrue(seenCalls.isEmpty())

        // Verified model file + 2-chunk speech audio
        val tmpDir = Files.createTempDirectory("shobdo-v3-dictate-test").toFile()
        try {
            val modelFile = File(tmpDir, "ggml-shobdo-asr-v3-mobile-q5_0.bin")
            val modelBytes = "shobdo-v3-mobile-ggml-stub".toByteArray(Charsets.UTF_8)
            modelFile.writeBytes(modelBytes)
            val validSha = MessageDigest.getInstance("SHA-256")
                .digest(modelBytes)
                .joinToString("") { "%02x".format(it) }

            val audio = concatPcm(
                silence(300),
                sineSpeech(600, freqHz = 250.0),
                silence(600),
                sineSpeech(600, freqHz = 350.0),
                silence(300)
            )
            val res = DictationV3Engine.dictatePcm16(
                samples = audio,
                backend = fakeBackend,
                config = DictationConfig(tier = "mobile-q5_0"),
                modelFile = modelFile,
                expectedSha256 = validSha
            )
            assertTrue(res.sha256Verified)
            assertEquals("mobile-q5_0", res.tier)
            assertEquals(2, res.segmentCount)
            assertEquals(2.4, res.durationSeconds, 1e-6)
            assertEquals(2, seenCalls.size)
            assertTrue(seenCalls.all { it.second == 16000 && it.third == "bn" })
            assertEquals("আমি বাংলা\u09df ডিক্টেট করছি।\nধন্যবাদ", res.text)

            // Fail-closed checks must abort BEFORE invoking backend
            seenCalls.clear()
            assertThrowsIllegalArgument("mismatched SHA-256") {
                DictationV3Engine.dictatePcm16(
                    samples = audio,
                    backend = fakeBackend,
                    modelFile = modelFile,
                    expectedSha256 = "0".repeat(64)
                )
            }
            assertThrowsIllegalArgument("empty SHA-256") {
                DictationV3Engine.dictatePcm16(
                    samples = audio,
                    backend = fakeBackend,
                    modelFile = modelFile,
                    expectedSha256 = ""
                )
            }
            assertThrowsIllegalArgument("null modelFile with non-null SHA-256") {
                DictationV3Engine.dictatePcm16(
                    samples = audio,
                    backend = fakeBackend,
                    modelFile = null,
                    expectedSha256 = validSha
                )
            }
            assertThrowsIllegalArgument("missing modelFile with non-null SHA-256") {
                DictationV3Engine.dictatePcm16(
                    samples = audio,
                    backend = fakeBackend,
                    modelFile = File(tmpDir, "missing.bin"),
                    expectedSha256 = validSha
                )
            }
            assertTrue(seenCalls.isEmpty())
        } finally {
            tmpDir.deleteRecursively()
        }

        // Catalog lookup integration with ShobdoModelManager.V3_MOBILE_CATALOG
        val catArt = DictationV3Engine.resolveCatalogArtifact("mobile-q5_0")
        assertNotNull(catArt)
        assertEquals("shobdo-asr-v3-mobile-ggml-q5_0", catArt?.id)
        assertEquals(ShobdoModelManager.V3_ASR_MOBILE_REPO, catArt?.repoId)
    }
}
