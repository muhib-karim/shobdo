package dev.shobdo

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File

/** Local offline Bangla OCR wrapper for Shobdo Read (DBNet-Lite detector + SVTR-LCNet recognizer). */
class ReadEngine(detFile: File, recFile: File, threads: Int = 2) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val detector: OrtSession
    val recognizer: OrtSession

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
        }
        detector = env.createSession(detFile.absolutePath, opts)
        recognizer = env.createSession(recFile.absolutePath, opts)
    }

    override fun close() {
        detector.close()
        recognizer.close()
    }
}
