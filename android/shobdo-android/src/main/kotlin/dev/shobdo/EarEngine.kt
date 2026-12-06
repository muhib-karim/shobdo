package dev.shobdo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer

/** Local cache-aware streaming 320 ms chunk ONNX Runtime engine for Shobdo Ear (ShobdoEar-FC22). */
class EarEngine(
    modelFile: File,
    private val pieces: List<String> = emptyList(),
    private val numLayers: Int = 14,
    private val leftCtx: Int = 64,
    private val dModel: Int = 256,
    private val convKernel: Int = 9,
    private val chunkFrames: Int = 32,
    private val nMels: Int = 80,
    threads: Int = 2
) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val session: OrtSession

    data class StreamState(
        val cacheK: FloatArray,
        val cacheV: FloatArray,
        val cacheConv: FloatArray,
        var lastToken: Int = 0
    )

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
        }
        session = env.createSession(modelFile.absolutePath, opts)
    }

    fun newStreamState(): StreamState = StreamState(
        cacheK = FloatArray(numLayers * leftCtx * dModel),
        cacheV = FloatArray(numLayers * leftCtx * dModel),
        cacheConv = FloatArray(numLayers * dModel * (convKernel - 1))
    )

    /** Run one causal 320 ms mel chunk [chunkFrames * nMels] and return newly emitted BPE tokens. */
    fun stepChunk(melChunk: FloatArray, state: StreamState): Pair<IntArray, String> {
        val inputs = mapOf(
            "mel" to OnnxTensor.createTensor(env, FloatBuffer.wrap(melChunk), longArrayOf(1L, chunkFrames.toLong(), nMels.toLong())),
            "cache_k" to OnnxTensor.createTensor(env, FloatBuffer.wrap(state.cacheK), longArrayOf(numLayers.toLong(), 1L, leftCtx.toLong(), dModel.toLong())),
            "cache_v" to OnnxTensor.createTensor(env, FloatBuffer.wrap(state.cacheV), longArrayOf(numLayers.toLong(), 1L, leftCtx.toLong(), dModel.toLong())),
            "cache_conv" to OnnxTensor.createTensor(env, FloatBuffer.wrap(state.cacheConv), longArrayOf(numLayers.toLong(), 1L, dModel.toLong(), (convKernel - 1).toLong()))
        )
        val emitted = ArrayList<Int>(8)
        try {
            session.run(inputs).use { out ->
                @Suppress("UNCHECKED_CAST")
                val logProbs = (out[0].value as Array<Array<FloatArray>>)[0]
                for (frame in logProbs) {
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
                (out[1] as OnnxTensor).floatBuffer.get(state.cacheK)
                (out[2] as OnnxTensor).floatBuffer.get(state.cacheV)
                (out[3] as OnnxTensor).floatBuffer.get(state.cacheConv)
            }
        } finally {
            inputs.values.forEach { it.close() }
        }
        val ids = emitted.toIntArray()
        val text = if (pieces.isEmpty()) "" else ids.filter { it > 0 && it < pieces.size }
            .joinToString("") { pieces[it] }
            .replace('\u2581', ' ')
        return Pair(ids, text)
    }

    override fun close() {
        session.close()
    }
}
