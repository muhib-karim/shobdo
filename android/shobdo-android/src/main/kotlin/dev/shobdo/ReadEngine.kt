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
        OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(threads)
            opts.setInterOpNumThreads(1)
            detector = env.createSession(detFile.absolutePath, opts)
            recognizer = env.createSession(recFile.absolutePath, opts)
        }
    }

    /** Run DBNet-Lite on a [1, 3, H, W] normalized RGB page tensor and return probability map [H * W]. */
    fun detectTextMap(chwImage: FloatArray, height: Int, width: Int): FloatArray {
        require(height > 0 && width > 0) { "Invalid image dimensions: ${width}x$height" }
        require(height.toLong() * width.toLong() <= MAX_IMAGE_PIXELS) {
            "Image exceeds 16 MP safety cap: ${width}x$height"
        }
        require(chwImage.size == 3 * height * width) {
            "chwImage size (${chwImage.size}) != 3 * $height * $width"
        }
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
        const val MAX_IMAGE_PIXELS: Long = 16_000_000L
        const val MAX_IMAGE_BYTES: Long = 10_000_000L
        const val SENSE_CONF_THRESHOLD: Float = 0.92f
        private val WHITESPACE_RE = Regex("\\s+")
        private val KAR_SIGNS: Set<Char> = setOf(
            '\u09be', '\u09bf', '\u09c0', '\u09c1', '\u09c2', '\u09c3',
            '\u09c7', '\u09c8', '\u09cb', '\u09cc', '\u09d7'
        )
        private const val HASANTA: Char = '\u09cd'

        fun isValidBengaliNfc(text: String): Boolean {
            val s = text.trim()
            if (s.isEmpty() || s.contains("\u09cd\u09cd")) return false
            for (tok in s.split(WHITESPACE_RE)) {
                if (tok.isNotEmpty() && (tok[0] in KAR_SIGNS || tok[0] == HASANTA)) return false
            }
            return true
        }

        fun shouldRouteToSenseFix(
            text: String,
            confidence: Float,
            threshold: Float = SENSE_CONF_THRESHOLD
        ): Boolean {
            if (!isValidBengaliNfc(text)) return true
            return confidence < threshold
        }
    }

    /** Run SVTR-LCNet on an H=48 normalized line crop [1, 3, 48, W] and greedy-CTC decode to Bangla NFC text. */
    fun recognizeLine(chwLine: FloatArray, width: Int, height: Int = 48): LineResult {
        require(height > 0 && width > 0) { "Invalid line dimensions: ${width}x$height" }
        require(chwLine.size == 3 * height * width) {
            "chwLine size (${chwLine.size}) != 3 * $height * $width"
        }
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
