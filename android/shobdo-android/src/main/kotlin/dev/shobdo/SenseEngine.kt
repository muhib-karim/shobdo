package dev.shobdo

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File

/** Local split-INT8 ONNX Runtime wrapper for Shobdo Sense (Rambler-Bangla IME & dictation repair). */
class SenseEngine(encoderFile: File, decoderFile: File, threads: Int = 2) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val encoder: OrtSession
    val decoder: OrtSession

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
        }
        encoder = env.createSession(encoderFile.absolutePath, opts)
        decoder = env.createSession(decoderFile.absolutePath, opts)
    }

    override fun close() {
        encoder.close()
        decoder.close()
    }
}
