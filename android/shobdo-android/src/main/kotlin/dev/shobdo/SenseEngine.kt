package dev.shobdo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.round

/**
 * Local split-INT8 ONNX Runtime engine for Shobdo Sense v2 (10-mode Bangla/Banglish seq2seq;
 * 21.16 MB encoder + 26.97 MB decoder, both under 30 MB edge cap).
 * Pair <fix> mode with CalibratedRepairGuard (tau=0.60, rho=0.08) for Ear v1.3 and Read v2.1 cascades.
 * Exposes EXP-INTERP-002 ACT Pareto early-exit policy helpers matching Python and JS runtimes.
 */
class SenseEngine(
    encoderFile: File,
    decoderFile: File,
    private val pieces: List<String> = emptyList(),
    private val decLayers: Int = 8,
    private val decHeads: Int = 6,
    private val decDKv: Int = 64,
    private val bosId: Long = 0L,
    private val eosId: Long = 1L,
    private val padId: Int = 0,
    threads: Int = 2
) : AutoCloseable {
    data class ActTelemetry(
        val mode: String,
        val maxLoops: Int,
        val recommendedExitLoop: Int,
        val estimatedFlopsSavedPct: Double
    )

    companion object {
        const val ACT_MAX_LOOPS: Int = 4

        /**
         * EXP-INTERP-002 ACT Pareto early-exit policy across all 10 Sense v2 modes:
         * Loop-2 (-50% FLOPs), Loop-3 (-25% FLOPs), or Loop-4 (full depth).
         * Matches Python shobdo.SENSE_ACT_EXIT_LOOP and web/src/onnx_sense.js SENSE_ACT_EXIT_LOOP.
         */
        val SENSE_ACT_EXIT_LOOP: Map<String, Int> = mapOf(
            "<g2p>" to 2,
            "<roman>" to 2,
            "<norm>" to 3,
            "<fix>" to 3,
            "<register>" to 3,
            "<en>" to 3,
            "<dialect>" to 4,
            "<bn>" to 4,
            "<mix>" to 4,
            "<punct>" to 4
        )

        /** Return recommended ACT encoder exit loop depth for [mode] clamped to [1, maxLoops]. */
        fun recommendActExitLoop(mode: String, maxLoops: Int = ACT_MAX_LOOPS): Int {
            val loops = maxOf(1, maxLoops)
            val target = SENSE_ACT_EXIT_LOOP[mode] ?: loops
            return minOf(loops, maxOf(1, target))
        }

        /** Estimate percentage of encoder FLOPs saved when exiting after [executedLoops] of [maxLoops]. */
        fun estimateActFlopsSavedPct(executedLoops: Int, maxLoops: Int = ACT_MAX_LOOPS): Double {
            val maxL = maxOf(1, maxLoops)
            val execL = executedLoops.coerceIn(1, maxL)
            return round(((maxL - execL).toDouble() / maxL.toDouble()) * 1000.0) / 10.0
        }

        /** Return structured EXP-INTERP-002 ACT exit-loop and FLOPs-savings telemetry for [mode]. */
        fun actTelemetry(mode: String, maxLoops: Int = ACT_MAX_LOOPS): ActTelemetry {
            val loops = maxOf(1, maxLoops)
            val exitLoop = recommendActExitLoop(mode, loops)
            val savedPct = estimateActFlopsSavedPct(exitLoop, loops)
            return ActTelemetry(
                mode = mode,
                maxLoops = loops,
                recommendedExitLoop = exitLoop,
                estimatedFlopsSavedPct = savedPct
            )
        }
    }
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val encoder: OrtSession
    val decoder: OrtSession

    init {
        OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(threads)
            opts.setInterOpNumThreads(1)
            encoder = env.createSession(encoderFile.absolutePath, opts)
            decoder = env.createSession(decoderFile.absolutePath, opts)
        }
    }

    /** Greedy KV-cached autoregressive decode for a pre-encoded Sense source sequence. */
    fun decodeGreedy(
        srcIds: LongArray,
        srcFeats: FloatArray,
        maxNewTokens: Int = 128
    ): Pair<IntArray, String> {
        require(srcIds.isNotEmpty()) { "srcIds must not be empty" }
        require(srcFeats.size == srcIds.size * SenseFrontend.CHAR_FEAT_DIM) {
            "srcFeats size (${srcFeats.size}) != srcIds.size * ${SenseFrontend.CHAR_FEAT_DIM}"
        }
        val sLen = srcIds.size.toLong()
        val maskArr = FloatArray(srcIds.size) { 1.0f }
        val encInputs = mapOf(
            "src_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(srcIds), longArrayOf(1L, sLen)),
            "src_feats" to OnnxTensor.createTensor(env, FloatBuffer.wrap(srcFeats), longArrayOf(1L, sLen, 20L)),
            "src_mask" to OnnxTensor.createTensor(env, FloatBuffer.wrap(maskArr), longArrayOf(1L, sLen))
        )
        val generated = ArrayList<Int>(32)
        try {
            encoder.run(encInputs).use { encOut ->
                val crossMap = HashMap<String, OnnxTensor>(decLayers * 2 + 1)
                val maskTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(maskArr), longArrayOf(1L, sLen))
                crossMap["src_mask"] = maskTensor
                for (i in 0 until decLayers) {
                    crossMap["cross_k_$i"] = encOut[2 * i] as OnnxTensor
                    crossMap["cross_v_$i"] = encOut[2 * i + 1] as OnnxTensor
                }
                var pastTensors = Array(decLayers * 2) {
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(0)), longArrayOf(1L, decHeads.toLong(), 0L, decDKv.toLong()))
                }
                var curTok = bosId
                var prevResult: OrtSession.Result? = null
                try {
                    for (step in 0 until maxNewTokens) {
                        val tokTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(curTok)), longArrayOf(1L, 1L))
                        val stepTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(step.toLong())), longArrayOf(1L))
                        val decIn = HashMap<String, OnnxTensor>(crossMap.size + pastTensors.size + 2)
                        decIn.putAll(crossMap)
                        decIn["token_id"] = tokTensor
                        decIn["step_pos"] = stepTensor
                        for (i in 0 until decLayers) {
                            decIn["past_k_$i"] = pastTensors[2 * i]
                            decIn["past_v_$i"] = pastTensors[2 * i + 1]
                        }
                        val nextRes = try {
                            decoder.run(decIn)
                        } finally {
                            tokTensor.close()
                            stepTensor.close()
                        }
                        @Suppress("UNCHECKED_CAST")
                        val logits = (nextRes[0].value as Array<FloatArray>)[0]
                        if (padId in logits.indices) logits[padId] = -1e9f
                        if (step == 0 && eosId.toInt() in logits.indices) logits[eosId.toInt()] = -1e9f
                        var bestId = 0
                        var bestVal = Float.NEGATIVE_INFINITY
                        for (idx in logits.indices) {
                            if (logits[idx] > bestVal) {
                                bestVal = logits[idx]
                                bestId = idx
                            }
                        }
                        if (prevResult == null) {
                            pastTensors.forEach { it.close() }
                        } else {
                            prevResult.close()
                        }
                        prevResult = nextRes
                        if (bestId.toLong() == eosId) break
                        generated.add(bestId)
                        curTok = bestId.toLong()
                        pastTensors = Array(decLayers * 2) { k -> nextRes[k + 1] as OnnxTensor }
                    }
                } finally {
                    if (prevResult == null) pastTensors.forEach { it.close() } else prevResult.close()
                    maskTensor.close()
                }
            }
        } finally {
            encInputs.values.forEach { it.close() }
        }
        val ids = generated.toIntArray()
        return Pair(ids, decodePieces(ids))
    }

    fun decodePieces(ids: IntArray): String {
        if (pieces.isEmpty()) return ""
        val sb = StringBuilder()
        for (id in ids) {
            if (id > 2 && id < pieces.size) sb.append(pieces[id])
        }
        return BanglaPhonology.canonicalNfc(sb.toString().replace('\u2581', ' ').trim())
    }

    override fun close() {
        encoder.close()
        decoder.close()
    }
}
