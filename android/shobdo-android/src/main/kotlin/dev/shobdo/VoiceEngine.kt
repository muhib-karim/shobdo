package dev.shobdo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/** Local CPU/NNAPI ONNX Runtime wrapper for Shobdo Voice (24 kHz TTS). */
class VoiceEngine(modelFile: File, threads: Int = 2) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
        }
        session = env.createSession(modelFile.absolutePath, opts)
    }

    fun speakIds(
        tokenIds: LongArray,
        weights: LongArray,
        voiceIdx: Long = 0L,
        speed: Float = 1.0f,
        pitchShift: Float = 0.0f,
        pitchRange: Float = 1.0f
    ): FloatArray {
        val tLen = tokenIds.size.toLong()
        val inputs = mapOf(
            "tokens" to OnnxTensor.createTensor(env, LongBuffer.wrap(tokenIds), longArrayOf(1L, tLen)),
            "weight" to OnnxTensor.createTensor(env, LongBuffer.wrap(weights), longArrayOf(1L, tLen)),
            "voice" to OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(voiceIdx)), longArrayOf(1L)),
            "speed" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(speed)), longArrayOf(1L)),
            "pitch_shift" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(pitchShift)), longArrayOf(1L)),
            "pitch_range" to OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(pitchRange)), longArrayOf(1L))
        )
        try {
            session.run(inputs).use { out ->
                @Suppress("UNCHECKED_CAST")
                val wave = out[0].value as Array<FloatArray>
                return wave[0]
            }
        } finally {
            inputs.values.forEach { it.close() }
        }
    }

    override fun close() {
        session.close()
    }
}
