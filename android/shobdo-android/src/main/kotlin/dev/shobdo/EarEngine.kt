package dev.shobdo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.ln

/**
 * Local cache-aware streaming 320 ms chunk ONNX Runtime engine for Shobdo Ear v1.3
 * (ShobdoEar-FC22 EXP-EAR-007, 23.31 MB selective-INT8, 0 ConvInteger).
 * Held-out Streaming Beam-8 CER: 10.90% SUBAK.KO (bn-BD), 9.49% IndicTTS (bn-IN), 34.05% FLEURS-bn;
 * 9.33 ms/chunk (0.0296 RTF on 1T CPU). Optional post-beam N-best WER rescoring via
 * shobdo-ear-lm-v1.json (bigram) or shobdo-ear-kn3-lm.json.gz (Modified Kneser-Ney 3-gram + char-4gram).
 */
class EarEngine(
    modelFile: File,
    private val pieces: List<String> = emptyList(),
    private val numLayers: Int = 14,
    private val leftCtx: Int = 64,
    private val dModel: Int = 256,
    private val convKernel: Int = 9,
    private val chunkFrames: Int = 32,
    private val nMels: Int = 80,
    private val numHeads: Int = 4,
    private val melMean: FloatArray? = null,
    private val melInvStd: FloatArray? = null,
    threads: Int = 2,
    val knLm: ModifiedKneserNeyLM? = null
) : AutoCloseable {
    companion object {
        const val MODEL_VERSION: String = "1.3"
        const val LM_ARTIFACT_FILENAME: String = "shobdo-ear-lm-v1.json"
        const val KN3_LM_ARTIFACT_FILENAME: String = ModifiedKneserNeyLM.ARTIFACT_FILENAME
        const val LM_WEIGHT_DEFAULT: Float = 0.10f
        const val WORD_BONUS_DEFAULT: Float = 0.20f
        const val KN3_LM_WEIGHT_DEFAULT: Double = ModifiedKneserNeyLM.DEFAULT_LM_WEIGHT
        const val KN3_WORD_BONUS_DEFAULT: Double = ModifiedKneserNeyLM.DEFAULT_WORD_BONUS
        const val KN3_CHAR_BACKOFF_WEIGHT_DEFAULT: Double = ModifiedKneserNeyLM.DEFAULT_CHAR_BACKOFF_WEIGHT
        const val KN3_CHAR_BACKOFF_WEIGHT_FAST: Double = ModifiedKneserNeyLM.FAST_CHAR_BACKOFF_WEIGHT
        const val BEAM_SIZE_DEFAULT: Int = 8
        const val LOG_FLOOR: Float = 1e-6f
        val SILENCE_LOG_MEL: Float = ln(LOG_FLOOR.toDouble()).toFloat()

        /**
         * Rescore CTC N-best (text, acousticLogProb) hypotheses using an optional ModifiedKneserNeyLM
         * (default lw = 0.20, wb = 0.15, cw = 0.70; fast operating point cw = 0.0).
         */
        fun rescoreHypothesesWithKnLm(
            hypotheses: List<Pair<String, Double>>,
            lm: ModifiedKneserNeyLM?,
            lmWeight: Double = KN3_LM_WEIGHT_DEFAULT,
            wordBonus: Double = KN3_WORD_BONUS_DEFAULT,
            charBackoffWeight: Double = KN3_CHAR_BACKOFF_WEIGHT_DEFAULT,
            includeEos: Boolean = true
        ): List<KnRescoredHypothesis> = rescoreCtcNbestWithKnLm(
            nbestHyps = hypotheses,
            lm = lm,
            lmWeight = lmWeight,
            wordBonus = wordBonus,
            charBackoffWeight = charBackoffWeight,
            includeEos = includeEos
        )
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val session: OrtSession
    private val headDim: Int = dModel / numHeads
    private val cStem: Int = dModel / 2
    private val f1: Int = (nMels + 1) / 2
    private val f2: Int = (f1 + 1) / 2
    private val hasCacheLen: Boolean
    private val hasCacheS1: Boolean
    private val hasCacheS2: Boolean
    private val hasCacheS3: Boolean

    data class StreamState(
        val cacheK: FloatArray,
        val cacheV: FloatArray,
        val cacheConv: FloatArray,
        val cacheLen: FloatArray = FloatArray(1),
        val cacheS1: FloatArray = FloatArray(0),
        val cacheS2: FloatArray = FloatArray(0),
        val cacheS3: FloatArray = FloatArray(0),
        var lastToken: Int = 0
    )

    init {
        require(numHeads > 0 && dModel % numHeads == 0) {
            "dModel ($dModel) must be divisible by numHeads ($numHeads)"
        }
        if (melMean != null) require(melMean.size == nMels) { "melMean size (${melMean.size}) != nMels ($nMels)" }
        if (melInvStd != null) require(melInvStd.size == nMels) { "melInvStd size (${melInvStd.size}) != nMels ($nMels)" }
        session = OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(threads)
            opts.setInterOpNumThreads(1)
            env.createSession(modelFile.absolutePath, opts)
        }
        val inputNames = session.inputNames
        hasCacheLen = "cache_len" in inputNames
        hasCacheS1 = "cache_s1" in inputNames
        hasCacheS2 = "cache_s2" in inputNames
        hasCacheS3 = "cache_s3" in inputNames
    }

    fun newStreamState(): StreamState = StreamState(
        cacheK = FloatArray(numLayers * numHeads * leftCtx * headDim),
        cacheV = FloatArray(numLayers * numHeads * leftCtx * headDim),
        cacheConv = FloatArray(numLayers * dModel * (convKernel - 1)),
        cacheLen = FloatArray(1),
        cacheS1 = FloatArray(1 * 1 * 2 * nMels),
        cacheS2 = FloatArray(1 * cStem * 2 * f1),
        cacheS3 = FloatArray(1 * cStem * 2 * f2)
    )

    /** Normalize valid log-mel frames with melMean/melInvStd and pad partial tail frames with silence floor. */
    fun prepareChunk(melChunk: FloatArray, applyNorm: Boolean = true): Pair<FloatArray, Int> {
        val rawFrames = (melChunk.size / nMels).coerceAtMost(chunkFrames)
        val out = FloatArray(chunkFrames * nMels)
        val mean = melMean
        val invStd = melInvStd
        val hasStats = mean != null && invStd != null
        for (t in 0 until rawFrames) {
            val off = t * nMels
            if (applyNorm && hasStats) {
                for (m in 0 until nMels) {
                    out[off + m] = (melChunk[off + m] - mean!![m]) * invStd!![m]
                }
            } else {
                System.arraycopy(melChunk, off, out, off, nMels)
            }
        }
        if (rawFrames < chunkFrames) {
            val padFrame = FloatArray(nMels) { m ->
                if (hasStats) (SILENCE_LOG_MEL - mean!![m]) * invStd!![m] else SILENCE_LOG_MEL
            }
            for (t in rawFrames until chunkFrames) {
                System.arraycopy(padFrame, 0, out, t * nMels, nMels)
            }
        }
        return Pair(out, rawFrames)
    }

    /** Decode BPE token IDs to canonical NFC Bangla text with Bengali nukta recomposition (ড+়->ড়, ঢ+়->ঢ়, য+়->য়). */
    fun decodeTokens(ids: IntArray): String {
        if (pieces.isEmpty() || ids.isEmpty()) return ""
        val sb = StringBuilder()
        for (id in ids) {
            if (id > 0 && id < pieces.size) {
                val piece = pieces[id]
                if (!(piece.startsWith("<") && piece.endsWith(">"))) {
                    sb.append(piece)
                }
            }
        }
        return BanglaPhonology.canonicalNfc(sb.toString().replace('\u2581', ' '))
    }

    /** Run one causal 320 ms mel chunk (up to [chunkFrames * nMels]) and return newly emitted BPE tokens + NFC text. */
    fun stepChunk(melChunk: FloatArray, state: StreamState, applyNorm: Boolean = true): Pair<IntArray, String> {
        val (preparedMel, rawFrames) = prepareChunk(melChunk, applyNorm = applyNorm)
        if (rawFrames <= 0) return Pair(IntArray(0), "")

        val inputs = LinkedHashMap<String, OnnxTensor>(8)
        val emitted = ArrayList<Int>(8)
        try {
            inputs["mel"] = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(preparedMel), longArrayOf(1L, chunkFrames.toLong(), nMels.toLong())
            )
            inputs["cache_k"] = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(state.cacheK),
                longArrayOf(numLayers.toLong(), 1L, numHeads.toLong(), leftCtx.toLong(), headDim.toLong())
            )
            inputs["cache_v"] = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(state.cacheV),
                longArrayOf(numLayers.toLong(), 1L, numHeads.toLong(), leftCtx.toLong(), headDim.toLong())
            )
            inputs["cache_conv"] = OnnxTensor.createTensor(
                env, FloatBuffer.wrap(state.cacheConv),
                longArrayOf(numLayers.toLong(), 1L, dModel.toLong(), (convKernel - 1).toLong())
            )
            if (hasCacheLen) {
                inputs["cache_len"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(state.cacheLen), longArrayOf(1L))
            }
            if (hasCacheS1) {
                inputs["cache_s1"] = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(state.cacheS1), longArrayOf(1L, 1L, 2L, nMels.toLong())
                )
            }
            if (hasCacheS2) {
                inputs["cache_s2"] = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(state.cacheS2), longArrayOf(1L, cStem.toLong(), 2L, f1.toLong())
                )
            }
            if (hasCacheS3) {
                inputs["cache_s3"] = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(state.cacheS3), longArrayOf(1L, cStem.toLong(), 2L, f2.toLong())
                )
            }

            session.run(inputs).use { out ->
                @Suppress("UNCHECKED_CAST")
                val logProbs = (out[0].value as Array<Array<FloatArray>>)[0]
                val validEncFrames = if (rawFrames >= chunkFrames) {
                    logProbs.size
                } else {
                    minOf(logProbs.size, maxOf(1, rawFrames / 8))
                }
                for (t in 0 until validEncFrames) {
                    val frame = logProbs[t]
                    var best = 0
                    var bestScore = Float.NEGATIVE_INFINITY
                    for (i in frame.indices) {
                        if (frame[i] > bestScore) {
                            bestScore = frame[i]
                            best = i
                        }
                    }
                    if (best != 0 && best != state.lastToken) {
                        emitted.add(best)
                    }
                    state.lastToken = best
                }

                fun copyCacheOut(name: String, fallbackIdx: Int, dst: FloatArray) {
                    if (dst.isEmpty()) return
                    val opt = out.get(name)
                    val tensor = if (opt.isPresent) opt.get() as OnnxTensor else out[fallbackIdx] as OnnxTensor
                    tensor.floatBuffer.get(dst)
                }

                copyCacheOut("next_cache_k", 1, state.cacheK)
                copyCacheOut("next_cache_v", 2, state.cacheV)
                copyCacheOut("next_cache_conv", 3, state.cacheConv)
                var nextIdx = 4
                if (hasCacheLen) copyCacheOut("next_cache_len", nextIdx++, state.cacheLen)
                if (hasCacheS1) copyCacheOut("next_cache_s1", nextIdx++, state.cacheS1)
                if (hasCacheS2) copyCacheOut("next_cache_s2", nextIdx++, state.cacheS2)
                if (hasCacheS3) copyCacheOut("next_cache_s3", nextIdx++, state.cacheS3)
            }
        } finally {
            inputs.values.forEach { it.close() }
        }
        val ids = emitted.toIntArray()
        return Pair(ids, decodeTokens(ids))
    }

    /** Rescore CTC N-best (text, acousticLogProb) hypotheses using the attached or explicit [knLm]. */
    fun rescoreHypothesesWithKnLm(
        hypotheses: List<Pair<String, Double>>,
        lm: ModifiedKneserNeyLM? = this.knLm,
        lmWeight: Double = KN3_LM_WEIGHT_DEFAULT,
        wordBonus: Double = KN3_WORD_BONUS_DEFAULT,
        charBackoffWeight: Double = KN3_CHAR_BACKOFF_WEIGHT_DEFAULT,
        includeEos: Boolean = true
    ): List<KnRescoredHypothesis> = Companion.rescoreHypothesesWithKnLm(
        hypotheses = hypotheses,
        lm = lm,
        lmWeight = lmWeight,
        wordBonus = wordBonus,
        charBackoffWeight = charBackoffWeight,
        includeEos = includeEos
    )

    override fun close() {
        session.close()
    }
}
