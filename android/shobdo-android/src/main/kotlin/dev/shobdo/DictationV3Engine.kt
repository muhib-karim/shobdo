package dev.shobdo

import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest
import java.util.Locale
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Configuration for offline Shobdo v3 Whisper dictation over 16 kHz mono PCM16 audio.
 */
data class DictationConfig(
    val tier: String = "mobile-q5_0",
    val sampleRateHz: Int = 16000,
    val frameMs: Int = 30,
    val energyThreshold: Double = 0.012,
    val minSpeechMs: Int = 240,
    val maxChunkSeconds: Double = 28.0,
    val overlapMs: Int = 250,
    val spokenPunctuation: Boolean = true,
    val dedupRepetitions: Boolean = true
) {
    init {
        require(sampleRateHz > 0) { "sampleRateHz must be > 0, got $sampleRateHz" }
        require(frameMs > 0) { "frameMs must be > 0, got $frameMs" }
        require(energyThreshold >= 0.0 && energyThreshold.isFinite()) {
            "energyThreshold must be finite and >= 0, got $energyThreshold"
        }
        require(minSpeechMs >= 0) { "minSpeechMs must be >= 0, got $minSpeechMs" }
        require(maxChunkSeconds > 0.0 && maxChunkSeconds.isFinite()) {
            "maxChunkSeconds must be finite and > 0, got $maxChunkSeconds"
        }
        require(overlapMs >= 0) { "overlapMs must be >= 0, got $overlapMs" }
    }
}

/**
 * Contiguous speech chunk extracted by RMS + ZCR VAD segmentation.
 */
data class AudioSpeechSegment(
    val startMs: Int,
    val endMs: Int,
    val samples: ShortArray
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is AudioSpeechSegment) return false
        return startMs == other.startMs &&
            endMs == other.endMs &&
            samples.contentEquals(other.samples)
    }

    override fun hashCode(): Int {
        var result = startMs
        result = 31 * result + endMs
        result = 31 * result + samples.contentHashCode()
        return result
    }
}

/**
 * End-to-end result returned by [DictationV3Engine.dictatePcm16].
 */
data class DictationResult(
    val text: String,
    val rawText: String,
    val segmentCount: Int,
    val durationSeconds: Double,
    val tier: String,
    val sha256Verified: Boolean
)

/**
 * Pluggable offline Whisper runtime interface (whisper.cpp JNI, ONNX Runtime, or test fake).
 */
interface WhisperBackend {
    fun transcribePcm16(samples: ShortArray, sampleRateHz: Int, language: String): String
}

/**
 * Offline Shobdo v3 mobile dictation pipeline for Android/Kotlin:
 * - Fail-closed SHA-256 verification for GGML/GGUF/CT2/ONNX model artifacts
 * - Zero-dependency frame RMS + ZCR VAD segmentation with overlap chunking
 * - Canonical Bengali NFC + spoken punctuation + n-gram hallucination loop collapse
 */
object DictationV3Engine {
    const val DEFAULT_LANGUAGE: String = "bn"
    const val MAX_SPEECH_ZCR: Double = 0.45
    private const val HANGOVER_CAP_MS: Int = 180
    private const val HEX_CHARS: String = "0123456789abcdef"

    private val TIER_TO_CATALOG_ID: Map<String, String> = mapOf(
        "mobile-q5_0" to "shobdo-asr-v3-mobile-ggml-q5_0",
        "mobile-q4_k" to "shobdo-asr-v3-mobile-ggml-q4_k",
        "mobile-q8_0" to "shobdo-asr-v3-mobile-ggml-q8_0",
        "mobile-ct2-int8" to "shobdo-asr-v3-mobile-ct2-int8",
        "mobile-onnx-int8" to "shobdo-asr-v3-mobile-onnx-int8",
        "flagship-q4_k" to "shobdo-asr-v3-flagship-ggml-q4_k",
        "flagship-q5_0" to "shobdo-asr-v3-flagship-ggml-q5_0",
        "flagship-ct2-int8" to "shobdo-asr-v3-flagship-ct2-int8",
        "flagship-onnx-int8" to "shobdo-asr-v3-flagship-onnx-int8"
    )

    private val HORIZONTAL_WS_RE = Regex("[ \\t\\u00a0]+")
    private val NEWLINE_PAD_RE = Regex("[ \\t]*\\n[ \\t]*")
    private val SPACE_BEFORE_PUNCT_RE = Regex("[ \\t]+([।,?!])")
    private val SENTENCE_PUNCT_SPACE_RE = Regex("([।?!])([^\\s।,?!\"')\\]”’])")
    private val COMMA_ALPHA_SPACE_RE = Regex(",(?=[\\p{L}])")
    private val COMMA_NON_NUMERIC_SPACE_RE = Regex("(?<!\\p{N}),([^\\s।,?!\"')\\]”’])")

    private val CMD_DANDA_RE = Regex(
        "(?<![\\p{L}\\p{M}\\p{N}])(?:" +
            BanglaPhonology.canonicalNfc("দাঁ\u09dcি") + "|" +
            BanglaPhonology.canonicalNfc("দা\u09dcি") + "|" +
            BanglaPhonology.canonicalNfc("পূর্ণচ্ছেদ") +
            ")(?:[ \\t]*।)?(?![\\p{L}\\p{M}\\p{N}])"
    )
    private val CMD_QUESTION_RE = Regex(
        "(?<![\\p{L}\\p{M}\\p{N}])" + BanglaPhonology.canonicalNfc("প্রশ্নবোধক") +
            "(?:[ \\t]*\\?)?(?![\\p{L}\\p{M}\\p{N}])"
    )
    private val CMD_EXCLAIM_RE = Regex(
        "(?<![\\p{L}\\p{M}\\p{N}])" + BanglaPhonology.canonicalNfc("বিস্ম\u09dfসূচক") +
            "(?:[ \\t]*!)?(?![\\p{L}\\p{M}\\p{N}])"
    )
    private val CMD_COMMA_RE = Regex(
        "(?<![\\p{L}\\p{M}\\p{N}])" + BanglaPhonology.canonicalNfc("কমা") +
            "(?:[ \\t]*,)?(?![\\p{L}\\p{M}\\p{N}])"
    )
    private val CMD_NEWLINE_RE = Regex(
        "(?<![\\p{L}\\p{M}\\p{N}])" + BanglaPhonology.canonicalNfc("নতুন") + "[ \\t]+" +
            BanglaPhonology.canonicalNfc("লাইন") + "(?![\\p{L}\\p{M}\\p{N}])"
    )

    private val TRAILING_PUNCT_RE = Regex("[।.,?!;:]+$")

    /**
     * Resolve a short tier alias (e.g. "mobile-q5_0") or full artifact ID against
     * [ShobdoModelManager.V3_MOBILE_CATALOG].
     */
    fun resolveCatalogArtifact(tierOrId: String): ShobdoModelManager.V3OfflineArtifact? {
        val key = tierOrId.trim()
        if (key.isEmpty()) return null
        val catalogId = TIER_TO_CATALOG_ID[key.lowercase(Locale.ROOT)] ?: key
        return ShobdoModelManager.findV3Artifact(catalogId)
    }

    private fun isValidSha256Hex(expectedSha256: String): Boolean {
        if (expectedSha256.length != 64) return false
        for (ch in expectedSha256) {
            val isHex = (ch in '0'..'9') || (ch in 'a'..'f') || (ch in 'A'..'F')
            if (!isHex) return false
        }
        return true
    }

    private fun digestToLowerHex(digest: ByteArray): String {
        val out = CharArray(digest.size * 2)
        for (i in digest.indices) {
            val v = digest[i].toInt() and 0xFF
            out[i * 2] = HEX_CHARS[v ushr 4]
            out[i * 2 + 1] = HEX_CHARS[v and 0x0F]
        }
        return String(out)
    }

    /**
     * Fail-closed lowercase SHA-256 verification over an in-memory byte buffer.
     * Returns `false` on empty, malformed, or mismatching digests.
     */
    fun verifySha256Hex(bytes: ByteArray, expectedSha256: String): Boolean {
        val clean = expectedSha256.trim()
        if (!isValidSha256Hex(clean)) return false
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        val actual = digestToLowerHex(digest)
        return MessageDigest.isEqual(
            actual.toByteArray(Charsets.US_ASCII),
            clean.lowercase(Locale.ROOT).toByteArray(Charsets.US_ASCII)
        )
    }

    /**
     * Fail-closed streaming SHA-256 verification for an on-disk artifact file.
     * Returns `false` if the file is missing/unreadable or if [expectedSha256] is invalid or mismatches.
     */
    fun verifyFileSha256(file: File, expectedSha256: String): Boolean {
        val clean = expectedSha256.trim()
        if (!isValidSha256Hex(clean) || !file.isFile) return false
        return try {
            val digest = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { input ->
                val buf = ByteArray(65_536)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    digest.update(buf, 0, n)
                }
            }
            val actual = digestToLowerHex(digest.digest())
            MessageDigest.isEqual(
                actual.toByteArray(Charsets.US_ASCII),
                clean.lowercase(Locale.ROOT).toByteArray(Charsets.US_ASCII)
            )
        } catch (_: Exception) {
            false
        }
    }

    private fun frameRmsAndZcr(samples: ShortArray, start: Int, end: Int): Pair<Double, Double> {
        val n = end - start
        if (n <= 0) return Pair(0.0, 0.0)
        var sumSq = 0.0
        var crossings = 0
        var prevNonNeg = samples[start] >= 0
        for (i in start until end) {
            val norm = samples[i].toDouble() / 32768.0
            sumSq += norm * norm
            if (i > start) {
                val curNonNeg = samples[i] >= 0
                if (curNonNeg != prevNonNeg) {
                    crossings += 1
                    prevNonNeg = curNonNeg
                }
            }
        }
        val rms = sqrt(sumSq / n.toDouble())
        val zcr = if (n > 1) crossings.toDouble() / (n - 1).toDouble() else 0.0
        return Pair(rms, zcr)
    }

    private fun emitSpeechRegion(
        samples: ShortArray,
        regionStartSample: Int,
        regionEndSample: Int,
        config: DictationConfig,
        out: MutableList<AudioSpeechSegment>
    ) {
        val regionSamples = regionEndSample - regionStartSample
        if (regionSamples <= 0) return
        if (regionSamples.toLong() * 1000L < config.minSpeechMs.toLong() * config.sampleRateHz.toLong()) {
            return
        }

        val maxChunkSamples = maxOf(1, (config.maxChunkSeconds * config.sampleRateHz.toDouble()).roundToInt())
        val overlapSamples = maxOf(0, ((config.overlapMs.toLong() * config.sampleRateHz.toLong()) / 1000L).toInt())
        val effectiveOverlap = if (maxChunkSamples > 1) minOf(overlapSamples, maxChunkSamples - 1) else 0
        val stride = maxChunkSamples - effectiveOverlap

        var chunkStart = regionStartSample
        while (chunkStart < regionEndSample) {
            val chunkEnd = minOf(regionEndSample, chunkStart + maxChunkSamples)
            val slice = samples.copyOfRange(chunkStart, chunkEnd)
            val startMs = ((chunkStart.toLong() * 1000L) / config.sampleRateHz.toLong()).toInt()
            val endMs = ((chunkEnd.toLong() * 1000L) / config.sampleRateHz.toLong()).toInt()
            out.add(AudioSpeechSegment(startMs = startMs, endMs = endMs, samples = slice))
            if (chunkEnd >= regionEndSample) break
            chunkStart += stride
        }
    }

    /**
     * Segment mono PCM16 audio into voiced speech chunks using frame RMS + ZCR VAD.
     * Long utterances exceeding [DictationConfig.maxChunkSeconds] are split with
     * [DictationConfig.overlapMs] overlap between consecutive segments.
     */
    fun segmentSpeechPcm16(
        samples: ShortArray,
        config: DictationConfig = DictationConfig()
    ): List<AudioSpeechSegment> {
        if (samples.isEmpty()) return emptyList()
        val frameSamples = maxOf(1, ((config.sampleRateHz.toLong() * config.frameMs.toLong()) / 1000L).toInt())
        val hangoverMs = minOf(HANGOVER_CAP_MS, config.minSpeechMs)
        val hangoverFrames = maxOf(0, hangoverMs / config.frameMs)

        val out = ArrayList<AudioSpeechSegment>()
        var inSpeech = false
        var regionStartSample = 0
        var lastActiveEndSample = 0
        var silentRunFrames = 0

        var fStart = 0
        while (fStart < samples.size) {
            val fEnd = minOf(samples.size, fStart + frameSamples)
            val (rms, zcr) = frameRmsAndZcr(samples, fStart, fEnd)
            val active = rms >= config.energyThreshold && zcr <= MAX_SPEECH_ZCR
            if (!inSpeech) {
                if (active) {
                    inSpeech = true
                    regionStartSample = fStart
                    lastActiveEndSample = fEnd
                    silentRunFrames = 0
                }
            } else {
                if (active) {
                    lastActiveEndSample = fEnd
                    silentRunFrames = 0
                } else {
                    silentRunFrames += 1
                    if (silentRunFrames > hangoverFrames) {
                        emitSpeechRegion(samples, regionStartSample, lastActiveEndSample, config, out)
                        inSpeech = false
                        silentRunFrames = 0
                    }
                }
            }
            fStart = fEnd
        }

        if (inSpeech) {
            emitSpeechRegion(samples, regionStartSample, lastActiveEndSample, config, out)
        }
        return out
    }

    /**
     * Canonicalize NFC (including Bengali nukta recomposition) and replace spoken Bangla
     * punctuation commands (`দাঁড়ি`/`দাড়ি`/`পূর্ণচ্ছেদ` -> `।`, `প্রশ্নবোধক` -> `?`,
     * `বিস্ময়সূচক` -> `!`, `কমা` -> `,`, `নতুন লাইন` -> `\n`) with clean spacing.
     */
    fun applySpokenPunctuation(text: String): String {
        var out = BanglaPhonology.canonicalNfc(text)
        if (out.isBlank()) return ""

        out = CMD_DANDA_RE.replace(out, "।")
        out = CMD_QUESTION_RE.replace(out, "?")
        out = CMD_EXCLAIM_RE.replace(out, "!")
        out = CMD_COMMA_RE.replace(out, ",")
        out = CMD_NEWLINE_RE.replace(out, "\n")

        out = HORIZONTAL_WS_RE.replace(out, " ")
        out = SPACE_BEFORE_PUNCT_RE.replace(out, "$1")
        out = SENTENCE_PUNCT_SPACE_RE.replace(out, "$1 $2")
        out = COMMA_ALPHA_SPACE_RE.replace(out, ", ")
        out = COMMA_NON_NUMERIC_SPACE_RE.replace(out, ", $1")
        out = NEWLINE_PAD_RE.replace(out, "\n")
        out = HORIZONTAL_WS_RE.replace(out, " ")
        return out.trim()
    }

    private fun tokenKey(token: String): String {
        val stripped = TRAILING_PUNCT_RE.replace(token, "")
        val base = if (stripped.isNotEmpty()) stripped else token
        return base.lowercase(Locale.ROOT)
    }

    private fun keysEqual(tokens: List<String>, startA: Int, startB: Int, n: Int): Boolean {
        for (k in 0 until n) {
            if (tokenKey(tokens[startA + k]) != tokenKey(tokens[startB + k])) {
                return false
            }
        }
        return true
    }

    private fun mergeLastTokenPunct(firstEnd: String, runEnd: String): String {
        val firstPunct = TRAILING_PUNCT_RE.find(firstEnd)?.value.orEmpty()
        val runPunct = TRAILING_PUNCT_RE.find(runEnd)?.value.orEmpty()
        if (runPunct.isEmpty()) return firstEnd
        val stem = TRAILING_PUNCT_RE.replace(firstEnd, "")
        if (stem.isEmpty()) return runEnd
        return if (firstPunct == runPunct) firstEnd else stem + runPunct
    }

    private fun collapseLineRepetitions(line: String, maxNgram: Int): String {
        val trimmed = line.trim()
        if (trimmed.isEmpty()) return ""
        var current = trimmed.split(HORIZONTAL_WS_RE).filter { it.isNotEmpty() }
        if (current.size < 3) return current.joinToString(" ")

        var changed = true
        while (changed) {
            changed = false
            val upperN = minOf(maxNgram, current.size / 3)
            for (n in 1..upperN) {
                val next = ArrayList<String>(current.size)
                var i = 0
                while (i < current.size) {
                    if (i + n * 3 <= current.size) {
                        var run = 1
                        while (i + (run + 1) * n <= current.size &&
                            keysEqual(current, i, i + run * n, n)
                        ) {
                            run += 1
                        }
                        if (run >= 3) {
                            val runEndToken = current[i + run * n - 1]
                            for (k in 0 until n - 1) {
                                next.add(current[i + k])
                            }
                            next.add(mergeLastTokenPunct(current[i + n - 1], runEndToken))
                            i += run * n
                            changed = true
                            continue
                        }
                    }
                    next.add(current[i])
                    i += 1
                }
                current = next
                if (changed) break
            }
        }
        return current.joinToString(" ")
    }

    /**
     * Collapse `>= 3` consecutive identical 1..[maxNgram]-word hallucination loops while
     * preserving natural 2x Bengali reduplication (e.g. `ধীরে ধীরে`, `বড় বড়`) and line breaks.
     */
    fun collapseRepetitions(text: String, maxNgram: Int = 4): String {
        require(maxNgram >= 1) { "maxNgram must be >= 1, got $maxNgram" }
        if (text.isBlank()) return ""
        val lines = text.split('\n')
        return lines.joinToString("\n") { line -> collapseLineRepetitions(line, maxNgram) }.trim()
    }

    /**
     * Post-process raw Whisper dictation output with canonical NFC normalization,
     * optional repetition collapse, and optional spoken Bangla punctuation replacement.
     */
    fun postprocessDictation(
        text: String,
        spokenPunctuation: Boolean = true,
        dedupRepetitions: Boolean = true
    ): String {
        var out = BanglaPhonology.canonicalNfc(text).trim()
        if (out.isEmpty()) return ""
        if (dedupRepetitions) {
            out = collapseRepetitions(out)
        }
        out = if (spokenPunctuation) {
            applySpokenPunctuation(out)
        } else {
            val cleaned = HORIZONTAL_WS_RE.replace(out, " ")
            NEWLINE_PAD_RE.replace(cleaned, "\n").trim()
        }
        return BanglaPhonology.canonicalNfc(out).trim()
    }

    /**
     * Run full offline dictation on mono PCM16 audio:
     * 1. Enforce fail-closed SHA-256 verification when [expectedSha256] is non-null.
     * 2. Segment voiced audio chunks via [segmentSpeechPcm16].
     * 3. Invoke [backend] per speech segment with language `"bn"`.
     * 4. Post-process transcript via [postprocessDictation].
     */
    fun dictatePcm16(
        samples: ShortArray,
        backend: WhisperBackend,
        config: DictationConfig = DictationConfig(),
        modelFile: File? = null,
        expectedSha256: String? = null
    ): DictationResult {
        val sha256Verified = if (expectedSha256 != null) {
            require(modelFile != null) {
                "modelFile must be provided when expectedSha256 is non-null"
            }
            require(verifyFileSha256(modelFile, expectedSha256)) {
                "Fail-closed SHA-256 verification failed for ${modelFile.path}"
            }
            true
        } else {
            false
        }

        val durationSeconds = samples.size.toDouble() / config.sampleRateHz.toDouble()
        val segments = segmentSpeechPcm16(samples, config)
        if (segments.isEmpty()) {
            return DictationResult(
                text = "",
                rawText = "",
                segmentCount = 0,
                durationSeconds = durationSeconds,
                tier = config.tier,
                sha256Verified = sha256Verified
            )
        }

        val rawPieces = ArrayList<String>(segments.size)
        for (seg in segments) {
            val piece = backend.transcribePcm16(seg.samples, config.sampleRateHz, DEFAULT_LANGUAGE).trim()
            if (piece.isNotEmpty()) {
                rawPieces.add(piece)
            }
        }
        val rawText = rawPieces.joinToString(" ").trim()
        val cleanText = postprocessDictation(
            text = rawText,
            spokenPunctuation = config.spokenPunctuation,
            dedupRepetitions = config.dedupRepetitions
        )
        return DictationResult(
            text = cleanText,
            rawText = rawText,
            segmentCount = segments.size,
            durationSeconds = durationSeconds,
            tier = config.tier,
            sha256Verified = sha256Verified
        )
    }
}
