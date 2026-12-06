package dev.shobdo

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp

/** Local offline Bangla OCR engine for Shobdo Read (DBNet-Lite detector + SVTR-LCNet recognizer). */
class ReadEngine(
    detFile: File,
    recFile: File,
    private val symbols: List<String> = emptyList(),
    threads: Int = 2
) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    val detector: OrtSession
    val recognizer: OrtSession

    data class LineResult(val text: String, val confidence: Float)

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
        }
        detector = env.createSession(detFile.absolutePath, opts)
        recognizer = env.createSession(recFile.absolutePath, opts)
    }

    /** Run DBNet-Lite on a [1, 3, H, W] normalized RGB page tensor and return probability map [H * W]. */
    fun detectTextMap(chwImage: FloatArray, height: Int, width: Int): FloatArray {
        val tIn = OnnxTensor.createTensor(env, FloatBuffer.wrap(chwImage), longArrayOf(1L, 3L, height.toLong(), width.toLong()))
        try {
            detector.run(mapOf("image" to tIn)).use { out ->
                val buf = (out[0] as OnnxTensor).floatBuffer
                val prob = FloatArray(buf.remaining())
                buf.get(prob)
                return prob
            }
        } finally {
            tIn.close()
        }
    }

    companion object {
        private val WHITESPACE_RE = Regex("\\s+")
    }

    /** Run SVTR-LCNet on an H=48 normalized line crop [1, 3, 48, W] and greedy-CTC decode to Bangla NFC text. */
    fun recognizeLine(chwLine: FloatArray, width: Int, height: Int = 48): LineResult {
        val tIn = OnnxTensor.createTensor(env, FloatBuffer.wrap(chwLine), longArrayOf(1L, 3L, height.toLong(), width.toLong()))
        try {
            recognizer.run(mapOf("line_img" to tIn)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val logProbs = (out[0].value as Array<Array<FloatArray>>)[0]
                val sb = StringBuilder()
                var prev = -1
                var confSum = 0.0
                var confN = 0
                for (step in logProbs) {
                    var best = 0
                    var bestVal = Float.NEGATIVE_INFINITY
                    for (i in step.indices) {
                        if (step[i] > bestVal) {
                            bestVal = step[i]
                            best = i
                        }
                    }
                    if (best != 0 && best != prev && best < symbols.size) {
                        val sym = symbols[best]
                        if (!(sym.startsWith("<") && sym.endsWith(">"))) {
                            sb.append(sym)
                            confSum += exp(bestVal.toDouble()).coerceIn(0.0, 1.0)
                            confN += 1
                        }
                    }
                    prev = best
                }
                val meanConf = if (confN > 0) (confSum / confN).toFloat() else 0.0f
                val normalized = BanglaPhonology.canonicalNfc(sb.toString()).trim().replace(WHITESPACE_RE, " ")
                return LineResult(normalized, meanConf)
            }
        } finally {
            tIn.close()
        }
    }

    override fun close() {
        detector.close()
        recognizer.close()
    }
}
