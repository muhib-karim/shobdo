package dev.shobdo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/** Local CPU/NNAPI ONNX Runtime wrapper for Shobdo Voice (24 kHz TTS, v1 & v2 4-speaker bn-IN/bn-BD). */
class VoiceEngine(modelFile: File, threads: Int = 2) : AutoCloseable {
    companion object {
        val VOICES_V1: List<String> = listOf("female", "male")
        val VOICES_V2: List<String> = listOf("in_female", "in_male", "bd_female", "bd_male")

        private val VOICE_ALIASES: Map<String, String> = mapOf(
            "female" to "in_female",
            "male" to "in_male",
            "in_female" to "female",
            "bd_female" to "female",
            "in_male" to "male",
            "bd_male" to "male",
            "bn-IN" to "in_female",
            "bn-BD" to "bd_female",
            "bn-IN-female" to "in_female",
            "bn-IN-male" to "in_male",
            "bn-BD-female" to "bd_female",
            "bn-BD-male" to "bd_male"
        )

        fun resolveVoiceIndex(voice: String, voices: List<String> = VOICES_V2): Long {
            val direct = voices.indexOf(voice)
            if (direct >= 0) return direct.toLong()
            val alias = VOICE_ALIASES[voice]
            if (alias != null) {
                val idx = voices.indexOf(alias)
                if (idx >= 0) return idx.toLong()
                val alias2 = VOICE_ALIASES[alias]
                if (alias2 != null) {
                    val idx2 = voices.indexOf(alias2)
                    if (idx2 >= 0) return idx2.toLong()
                }
            }
            throw IllegalArgumentException("Unknown voice '$voice'; expected one of $voices")
        }
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        session = OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(threads)
            opts.setInterOpNumThreads(1)
            env.createSession(modelFile.absolutePath, opts)
        }
    }

    fun speakIds(
        tokenIds: LongArray,
        weights: LongArray,
        voiceIdx: Long = 0L,
        speed: Float = 1.0f,
        pitchShift: Float = 0.0f,
        pitchRange: Float = 1.0f
    ): FloatArray {
        require(tokenIds.isNotEmpty()) { "tokenIds must not be empty" }
        require(tokenIds.size == weights.size) {
            "tokenIds size (${tokenIds.size}) != weights size (${weights.size})"
        }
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
