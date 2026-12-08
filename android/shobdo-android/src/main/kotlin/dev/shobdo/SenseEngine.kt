package dev.shobdo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * Local split-INT8 ONNX Runtime engine for Shobdo Sense v2 (10-mode Bangla/Banglish seq2seq;
 * 21.16 MB encoder + 26.97 MB decoder, both under 30 MB edge cap).
 * Pair <fix> mode with CalibratedRepairGuard (tau=0.60, rho=0.08) for Ear v1.3 and Read v2.1 cascades.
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
