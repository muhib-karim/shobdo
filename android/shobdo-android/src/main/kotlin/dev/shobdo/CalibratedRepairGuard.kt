package dev.shobdo

import kotlin.math.rint

/**
 * 1:1 zero-dependency Kotlin mirror of shobdo/pipeline.py CalibratedRepairGuard and
 * web/src/repair_guard.js (EXP-CHAIN-001 calibrated operating point: tau=0.60, rho=0.08).
 * Guards Ear v1.3 -> Sense <fix> and Read v2.1 -> Sense <fix> cascades against repetition loops,
 * spurious script switches, mode/dialect tag leaks, deleted code-mixed Latin tokens, invalid
 * Bengali NFC, length drift, and excessive edit ratios.
 */
class CalibratedRepairGuard(
    val confThreshold: Float = 0.90f,
    val maxEditRatio: Float = 0.20f,
    val minLengthRatio: Float = 0.75f,
    val maxLengthRatio: Float = 1.30f,
    val maxNgramRepeats: Int = 3,
    val maxSpuriousLatinRatio: Float = 0.0f,
    val requireValidNfc: Boolean = true
) {
    data class RepairDecision(
        val text: String,
        val accepted: Boolean,
        val bypassed: Boolean,
        val reason: String,
        val editRatio: Double,
        val lengthRatio: Double,
        val confidence: Float? = null
    )

    init {
        require(confThreshold in 0.0f..1.0f) { "confThreshold must be in [0, 1], got $confThreshold" }
        require(maxEditRatio >= 0.0f) { "maxEditRatio must be >= 0, got $maxEditRatio" }
        require(minLengthRatio > 0.0f && minLengthRatio <= maxLengthRatio) {
            "length ratio bounds must satisfy 0 < min <= max, got [$minLengthRatio, $maxLengthRatio]"
        }
        require(maxNgramRepeats >= 2) { "maxNgramRepeats must be >= 2, got $maxNgramRepeats" }
    }

    companion object {
        const val CALIBRATED_CONF_THRESHOLD: Float = 0.60f
        const val CALIBRATED_MAX_EDIT_RATIO: Float = 0.08f

        private val DEPENDENT_MARKS: Set<Char> = setOf(
            '\u09bc', '\u09be', '\u09bf', '\u09c0', '\u09c1', '\u09c2', '\u09c3',
            '\u09c7', '\u09c8', '\u09cb', '\u09cc', '\u09cd', '\u09d7'
        )
        private val WHITESPACE_RE = Regex("[\\s\\u00a0]+")
        private val SPECIAL_TAG_RE = Regex("<[a-z][a-z0-9_]{0,15}>|\\[[A-Za-z][A-Za-z0-9_-]{1,20}\\]")
        private val AUTHENTIC_LATIN_TOKEN_RE = Regex("(?<![A-Za-z\\u0980-\\u09ff])[A-Za-z]{2,}(?![A-Za-z\\u0980-\\u09ff])")

        fun calibrated(
            confThreshold: Float = CALIBRATED_CONF_THRESHOLD,
            maxEditRatio: Float = CALIBRATED_MAX_EDIT_RATIO
        ): CalibratedRepairGuard = CalibratedRepairGuard(
            confThreshold = confThreshold,
            maxEditRatio = maxEditRatio
        )

        fun forOcr(
            confThreshold: Float = 0.92f,
            maxEditRatio: Float = 0.18f
        ): CalibratedRepairGuard = CalibratedRepairGuard(
            confThreshold = confThreshold,
            maxEditRatio = maxEditRatio
        )

        fun forAsr(
            confThreshold: Float = 0.85f,
            maxEditRatio: Float = 0.22f
        ): CalibratedRepairGuard = CalibratedRepairGuard(
            confThreshold = confThreshold,
            maxEditRatio = maxEditRatio
        )

        private fun round6(x: Double): Double = rint(x * 1_000_000.0) / 1_000_000.0

        private fun splitWords(text: String): List<String> {
            val s = text.trim()
            return if (s.isEmpty()) emptyList() else s.split(WHITESPACE_RE)
        }

        fun normalizeNfcBangla(text: String): String {
            val s = BanglaPhonology.canonicalNfc(text).trim()
            return if (s.isEmpty()) "" else s.replace(WHITESPACE_RE, " ")
        }

        fun isValidBengaliNfc(text: String): Boolean = ReadEngine.isValidBengaliNfc(text)

        fun levenshtein(a: String, b: String): Int {
            if (a == b) return 0
            var sa = a.codePoints().toArray()
            var sb = b.codePoints().toArray()
            if (sa.size < sb.size) {
                val tmp = sa
                sa = sb
                sb = tmp
            }
            if (sb.isEmpty()) return sa.size
            val dp = IntArray(sb.size + 1) { it }
            for (i in 1..sa.size) {
                var prev = dp[0]
                dp[0] = i
                val ca = sa[i - 1]
                for (j in 1..sb.size) {
                    val cur = dp[j]
                    dp[j] = if (ca == sb[j - 1]) {
                        prev
                    } else {
                        1 + minOf(prev, cur, dp[j - 1])
                    }
                    prev = cur
                }
            }
            return dp[sb.size]
        }

        private fun maxConsecutiveNgramRun(words: List<String>, n: Int): Map<String, Int> {
            val best = HashMap<String, Int>()
            if (words.size < n) return best
            val limit = words.size - n + 1
            for (offset in 0 until n) {
                var idx = offset
                while (idx < limit) {
                    val ng = words.subList(idx, idx + n).joinToString(" ")
                    var run = 1
                    var nxt = idx + n
                    while (nxt < limit && words.subList(nxt, nxt + n).joinToString(" ") == ng) {
                        run += 1
                        nxt += n
                    }
                    val prev = best[ng] ?: 0
                    if (run > prev) best[ng] = run
                    idx = nxt
                }
            }
            return best
        }

        private fun hasCharOrSubwordLoop(rawNorm: String, fixedNorm: String, maxRepeats: Int): Boolean {
            val cps = fixedNorm.codePoints().toArray()
            // 1. Newly introduced consecutive Bengali dependent marks (e.g., double kar/hasanta)
            for (i in 0 until cps.size - 1) {
                val cp = cps[i]
                if (cp <= 0xFFFF && cp.toChar() in DEPENDENT_MARKS && cps[i + 1] == cp) {
                    val pair = String(intArrayOf(cp, cp), 0, 2)
                    if (!rawNorm.contains(pair)) return true
                }
            }

            // 2. Same code point repeated >= 4 times back-to-back when not in raw
            var run = 1
            for (i in 1 until cps.size) {
                if (cps[i] == cps[i - 1]) {
                    run += 1
                    if (run >= 4) {
                        val unit = String(intArrayOf(cps[i]), 0, 1)
                        if (!rawNorm.contains(unit.repeat(4))) return true
                    }
                } else {
                    run = 1
                }
            }

            // 3. No-space subword period loop inside a single token
            val minRep = maxOf(3, maxRepeats)
            for (tok in splitWords(fixedNorm)) {
                val tCps = tok.codePoints().toArray()
                val tLen = tCps.size
                val maxK = minOf(12, tLen / minRep)
                for (k in 2..maxK) {
                    val maxStart = tLen - k * minRep
                    for (start in 0..maxStart) {
                        var matched = true
                        for (m in k until k * minRep) {
                            if (tCps[start + m] != tCps[start + (m % k)]) {
                                matched = false
                                break
                            }
                        }
                        if (matched) {
                            val repBlock = String(tCps, start, k).repeat(minRep)
                            if (!rawNorm.contains(repBlock)) return true
                        }
                    }
                }
            }
            return false
        }

        fun hasDegenerateRepetition(rawNorm: String, fixedNorm: String, maxNgramRepeats: Int = 3): Boolean {
            if (hasCharOrSubwordLoop(rawNorm, fixedNorm, maxNgramRepeats)) return true
            val fWords = splitWords(fixedNorm)
            val rWords = splitWords(rawNorm)
            if (fWords.size < 3) return false

            for (n in intArrayOf(1, 2, 3, 4)) {
                if (fWords.size < n * 2) continue
                val reqRun = if (n <= 2) maxNgramRepeats else 2
                val fRuns = maxConsecutiveNgramRun(fWords, n)
                val rRuns = maxConsecutiveNgramRun(rWords, n)
                for ((ng, cnt) in fRuns) {
                    if (cnt >= reqRun && cnt > (rRuns[ng] ?: 0)) return true
                }
            }

            for (n in intArrayOf(2, 3, 4)) {
                if (fWords.size < n * maxNgramRepeats) continue
                val fCounts = HashMap<String, Int>()
                for (i in 0..fWords.size - n) {
                    val ng = fWords.subList(i, i + n).joinToString(" ")
                    fCounts[ng] = (fCounts[ng] ?: 0) + 1
                }
                val rCounts = HashMap<String, Int>()
                for (i in 0..rWords.size - n) {
                    val ng = rWords.subList(i, i + n).joinToString(" ")
                    rCounts[ng] = (rCounts[ng] ?: 0) + 1
                }
                for ((ng, cnt) in fCounts) {
                    if (cnt >= maxNgramRepeats && cnt > (rCounts[ng] ?: 0)) return true
                }
            }
            return false
        }

        private fun scriptCounts(text: String): Triple<Int, Int, Int> {
            var bn = 0
            var latin = 0
            var other = 0
            val cps = text.codePoints().toArray()
            for (cp in cps) {
                when {
                    cp in 0x0980..0x09FF -> bn += 1
                    cp in 'A'.code..'Z'.code || cp in 'a'.code..'z'.code -> latin += 1
                    Character.isLetter(cp) -> other += 1
                }
            }
            return Triple(bn, latin, other)
        }

        fun hasSpuriousScriptSwitch(
            rawNorm: String,
            fixedNorm: String,
            maxSpuriousLatinRatio: Float = 0.0f
        ): Boolean {
            val rawTags = SPECIAL_TAG_RE.findAll(rawNorm).map { it.value }.toSet()
            for (m in SPECIAL_TAG_RE.findAll(fixedNorm)) {
                if (m.value !in rawTags) return true
            }

            val (rBn, rLat, rOth) = scriptCounts(rawNorm)
            val (fBn, fLat, fOth) = scriptCounts(fixedNorm)
            if (fOth > rOth) return true
            if (rBn > 0 && rLat == 0) {
                if (fBn == 0) return true
                if (fLat > 0) {
                    val latRatio = fLat.toDouble() / maxOf(fBn + fLat, 1).toDouble()
                    if (latRatio > maxSpuriousLatinRatio.toDouble()) return true
                }
            }
            return false
        }

        private fun extractLatinTokens(text: String): List<String> {
            val stripped = SPECIAL_TAG_RE.replace(text, " ")
            return AUTHENTIC_LATIN_TOKEN_RE.findAll(stripped).map { it.value.lowercase() }.toList()
        }

        fun hasDeletedLatinToken(rawNorm: String, fixedNorm: String): Boolean {
            val rawTokens = extractLatinTokens(rawNorm)
            if (rawTokens.isEmpty()) return false
            val fixedTokens = extractLatinTokens(fixedNorm)
            if (fixedTokens.isEmpty()) return true

            val fixedCounts = HashMap<String, Int>()
            for (tok in fixedTokens) fixedCounts[tok] = (fixedCounts[tok] ?: 0) + 1

            val unmatchedRaw = ArrayList<String>()
            for (tok in rawTokens) {
                val cnt = fixedCounts[tok] ?: 0
                if (cnt > 0) fixedCounts[tok] = cnt - 1 else unmatchedRaw.add(tok)
            }
            if (unmatchedRaw.isEmpty()) return false

            val unmatchedFixed = ArrayList<String>()
            for (tok in fixedTokens) {
                val cnt = fixedCounts[tok] ?: 0
                if (cnt > 0) {
                    unmatchedFixed.add(tok)
                    fixedCounts[tok] = cnt - 1
                }
            }
            if (unmatchedFixed.isEmpty()) return true

            if (unmatchedRaw.joinToString("") == unmatchedFixed.joinToString("")) return false

            val usedFixed = BooleanArray(unmatchedFixed.size)
            for (rTok in unmatchedRaw) {
                var bestIdx = -1
                var bestDist = Int.MAX_VALUE
                for (j in unmatchedFixed.indices) {
                    if (usedFixed[j]) continue
                    val fTok = unmatchedFixed[j]
                    val d = levenshtein(rTok, fTok)
                    val maxLen = maxOf(rTok.length, fTok.length)
                    if (d <= 2 && d * 5 <= maxLen * 2 && d < bestDist) {
                        bestDist = d
                        bestIdx = j
                    }
                }
                if (bestIdx < 0) return true
                usedFixed[bestIdx] = true
            }
            return false
        }
    }

    fun shouldRoute(rawText: String, confidence: Float? = null): Boolean {
        if (rawText.trim().isEmpty()) return false
        if (requireValidNfc && !isValidBengaliNfc(rawText)) return true
        if (confidence == null) return true
        return confidence < confThreshold
    }

    fun evaluateRewrite(rawText: String, candidateText: String, confidence: Float? = null): RepairDecision {
        val rawNorm = normalizeNfcBangla(rawText)
        val fixedNorm = normalizeNfcBangla(candidateText)
        if (rawNorm.isEmpty()) return RepairDecision("", false, true, "empty_input", 0.0, 1.0, confidence)
        if (fixedNorm.isEmpty()) return RepairDecision(rawText, false, false, "empty_rewrite", 1.0, 0.0, confidence)

        val rawLen = rawNorm.codePointCount(0, rawNorm.length)
        val fixedLen = fixedNorm.codePointCount(0, fixedNorm.length)
        val denom = maxOf(rawLen, 1).toDouble()
        val lengthRatio = fixedLen.toDouble() / denom
        val editRatio = levenshtein(rawNorm, fixedNorm).toDouble() / denom

        if (fixedNorm == rawNorm) {
            return RepairDecision(fixedNorm, true, false, "identity", 0.0, 1.0, confidence)
        }
        if (hasDegenerateRepetition(rawNorm, fixedNorm, maxNgramRepeats)) {
            return RepairDecision(rawText, false, false, "degenerate_repetition", round6(editRatio), round6(lengthRatio), confidence)
        }
        if (hasSpuriousScriptSwitch(rawNorm, fixedNorm, maxSpuriousLatinRatio)) {
            return RepairDecision(rawText, false, false, "spurious_script_switch", round6(editRatio), round6(lengthRatio), confidence)
        }
        if (hasDeletedLatinToken(rawNorm, fixedNorm)) {
            return RepairDecision(rawText, false, false, "latin_token_deleted", round6(editRatio), round6(lengthRatio), confidence)
        }
        if (requireValidNfc && isValidBengaliNfc(rawNorm) && !isValidBengaliNfc(fixedNorm)) {
            return RepairDecision(rawText, false, false, "invalid_bengali_nfc", round6(editRatio), round6(lengthRatio), confidence)
        }
        if (lengthRatio < minLengthRatio.toDouble() || lengthRatio > maxLengthRatio.toDouble()) {
            return RepairDecision(rawText, false, false, "length_ratio_out_of_bounds", round6(editRatio), round6(lengthRatio), confidence)
        }
        if (editRatio > maxEditRatio.toDouble()) {
            return RepairDecision(rawText, false, false, "edit_ratio_exceeded", round6(editRatio), round6(lengthRatio), confidence)
        }
        return RepairDecision(candidateText, true, false, "accepted", round6(editRatio), round6(lengthRatio), confidence)
    }

    fun repair(
        rawText: String,
        confidence: Float? = null,
        forceSense: Boolean = false,
        repairFn: (String) -> String
    ): RepairDecision {
        if (rawText.trim().isEmpty()) {
            return RepairDecision("", false, true, "empty_input", 0.0, 1.0, confidence)
        }
        if (!forceSense && !shouldRoute(rawText, confidence)) {
            return RepairDecision(rawText, false, true, "high_confidence_bypass", 0.0, 1.0, confidence)
        }
        return evaluateRewrite(rawText, repairFn(rawText), confidence)
    }
}
