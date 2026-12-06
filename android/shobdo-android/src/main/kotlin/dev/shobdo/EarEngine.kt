package dev.shobdo

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File

/** Local streaming 320 ms chunk ONNX Runtime wrapper for Shobdo Ear (ShobdoEar-FC22 Bangla ASR). */
class EarEngine(modelFile: File, threads: Int = 2) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val session: OrtSession

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
        }
        session = env.createSession(modelFile.absolutePath, opts)
    }

    override fun close() {
        session.close()
    }
}
