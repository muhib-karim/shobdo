package dev.shobdo

import java.io.ByteArrayInputStream
import java.io.File
import java.text.Normalizer
import java.util.Locale
import java.util.zip.GZIPInputStream
import kotlin.math.exp
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min

/**
 * Zero-dependency pure Kotlin/JVM stdlib 1:1 port of shobdo/kn_lm.py and web/src/kn_lm.js
 * (Modified Kneser-Ney Interpolated 3-Gram Word LM + Character 4-Gram Backoff LM).
 *
 * Supports shobdo-ear-kn3-lm.json.gz (schema_version = 2) with O(1) HashMap lookups,
 * NFC + Bengali nukta normalization, orthography penalty for malformed Bengali CTC glitches,
 * and CTC N-best rescoring (default lw = 0.20, wb = 0.15, cw = 0.70; fast operating point cw = 0.0).
 */

data class KnRescoredHypothesis(
    val text: String,
    val score: Double,
    val acousticScore: Double,
    val lmScore: Double,
    val wordCount: Int,
    val oovCount: Int
)

private val KN_WHITESPACE_RE = Regex("[\\s\\u00a0\\p{Z}]+")
private val KN_TOKEN_RE = Regex("[\\u0980-\\u09ff]+|[a-z0-9]+(?:[-'][a-z0-9]+)*")
private val KN_BN_MATRAS: Set<Int> = hashSetOf(
    0x09be, 0x09bf, 0x09c0, 0x09c1, 0x09c2, 0x09c3,
    0x09c4, 0x09c7, 0x09c8, 0x09cb, 0x09cc, 0x09d7
)
private const val KN_BN_HASANTA_CP: Int = 0x09cd
private val KN_BN_SIGNS: Set<Int> = hashSetOf(0x0981, 0x0982, 0x0983)
private const val KN_GZIP_MAGIC_0: Int = 0x1f
private const val KN_GZIP_MAGIC_1: Int = 0x8b

internal fun knLogAdd(a: Double, b: Double): Double {
    if (a == Double.NEGATIVE_INFINITY) return b
    if (b == Double.NEGATIVE_INFINITY) return a
    return if (a < b) {
        b + ln1p(exp(a - b))
    } else {
        a + ln1p(exp(b - a))
    }
}

/** Normalize text with Unicode NFC + Bengali nukta recomposition and whitespace collapse. */
fun normalizeKnText(text: String?): String {
    val raw = (text ?: "").trim()
    if (raw.isEmpty()) return ""
    var s = Normalizer.normalize(raw, Normalizer.Form.NFC)
    if (s.indexOf('\u09bc') >= 0) {
        s = s
            .replace("\u09a1\u09bc", "\u09dc")
            .replace("\u09a2\u09bc", "\u09dd")
            .replace("\u09af\u09bc", "\u09df")
    }
    return KN_WHITESPACE_RE.replace(s, " ").trim()
}

/** Tokenize NFC+nukta normalized Bangla + Banglish text into LM word tokens. */
fun tokenizeKnText(text: String?): List<String> {
    val norm = normalizeKnText(text).lowercase(Locale.ROOT)
    if (norm.isEmpty()) return emptyList()
    val out = ArrayList<String>()
    for (m in KN_TOKEN_RE.findAll(norm)) {
        out.add(m.value)
    }
    return out
}

/**
 * Return non-positive structural penalty per char for impossible Bengali CTC glitch clusters.
 * Valid Bengali proper nouns, loanwords, and conjuncts incur 0.0 penalty; malformed CTC output
 * (double hasanta, leading matra/hasanta/sign, matra+hasanta, stacked matras, hasanta+matra,
 * sign+hasanta, trailing hasanta) is penalized cleanly.
 */
fun banglaOrthographyPenaltyPerChar(word: String?): Double {
    val s = word ?: ""
    if (s.isEmpty()) return -4.0
    val n = s.codePointCount(0, s.length)
    if (n <= 0) return -4.0
    var violations = 0.0
    var idx = 0
    var firstC = -1
    var prevC = -1
    while (idx < s.length) {
        val curC = s.codePointAt(idx)
        if (firstC == -1) {
            firstC = curC
            if (curC in KN_BN_MATRAS || curC == KN_BN_HASANTA_CP || curC in KN_BN_SIGNS) {
                violations += 1.5
            }
        } else {
            when {
                prevC == KN_BN_HASANTA_CP && curC == KN_BN_HASANTA_CP -> violations += 2.5
                prevC in KN_BN_MATRAS && curC == KN_BN_HASANTA_CP -> violations += 2.0
                prevC in KN_BN_MATRAS && curC in KN_BN_MATRAS -> violations += 2.0
                prevC == KN_BN_HASANTA_CP && curC in KN_BN_MATRAS -> violations += 2.0
                prevC in KN_BN_SIGNS && curC == KN_BN_HASANTA_CP -> violations += 1.5
            }
        }
        prevC = curC
        idx += Character.charCount(curC)
    }
    if (prevC == KN_BN_HASANTA_CP) {
        violations += 1.0
    }
    if (violations <= 0.0) return 0.0
    return -min(6.0, 2.2 * violations / max(n, 1).toDouble())
}

private fun splitKnCodePoints(text: String): List<String> {
    val out = ArrayList<String>(text.length)
    var i = 0
    while (i < text.length) {
        val cp = text.codePointAt(i)
        val count = Character.charCount(cp)
        out.add(text.substring(i, i + count))
        i += count
    }
    return out
}

private fun copyNestedDoubleMap(
    src: Map<String, Map<String, Double>>
): HashMap<String, HashMap<String, Double>> {
    val out = HashMap<String, HashMap<String, Double>>(src.size * 4 / 3 + 4)
    for ((k, row) in src) {
        out[k] = HashMap(row)
    }
    return out
}

private fun indexTrigramMap(
    src: Map<Pair<String, String>, Map<String, Double>>
): HashMap<String, HashMap<String, HashMap<String, Double>>> {
    val out = HashMap<String, HashMap<String, HashMap<String, Double>>>()
    for ((ctx, row) in src) {
        val byV = out.getOrPut(ctx.first) { HashMap() }
        byV[ctx.second] = HashMap(row)
    }
    return out
}

private fun indexBackoff3Map(
    src: Map<Pair<String, String>, Double>
): HashMap<String, HashMap<String, Double>> {
    val out = HashMap<String, HashMap<String, Double>>()
    for ((ctx, bo) in src) {
        val byV = out.getOrPut(ctx.first) { HashMap() }
        byV[ctx.second] = bo
    }
    return out
}

@Suppress("UNCHECKED_CAST")
private fun asMapOrNull(value: Any?): Map<String, Any?>? = value as? Map<String, Any?>

@Suppress("UNCHECKED_CAST")
private fun asListOrNull(value: Any?): List<Any?>? = value as? List<Any?>

private fun toDoubleOrDefault(value: Any?, default: Double): Double = when (value) {
    is Number -> value.toDouble()
    is String -> value.toDoubleOrNull() ?: default
    else -> default
}

private fun toIntOrThrow(value: Any?, label: String): Int = when (value) {
    is Number -> value.toInt()
    is String -> value.toIntOrNull()
        ?: throw IllegalArgumentException("Expected integer for $label, got '$value'")
    else -> throw IllegalArgumentException("Expected integer for $label, got $value")
}

private fun toDoubleOrThrow(value: Any?, label: String): Double = when (value) {
    is Number -> value.toDouble()
    is String -> value.toDoubleOrNull()
        ?: throw IllegalArgumentException("Expected number for $label, got '$value'")
    else -> throw IllegalArgumentException("Expected number for $label, got $value")
}

private fun parseDoubleMap(raw: Any?): HashMap<String, Double> {
    val m = asMapOrNull(raw) ?: return HashMap()
    val out = HashMap<String, Double>(m.size * 4 / 3 + 4)
    for ((k, v) in m) {
        out[k] = toDoubleOrThrow(v, "map.$k")
    }
    return out
}

private fun parseNestedDoubleMap(raw: Any?): HashMap<String, HashMap<String, Double>> {
    val m = asMapOrNull(raw) ?: return HashMap()
    val out = HashMap<String, HashMap<String, Double>>(m.size * 4 / 3 + 4)
    for ((k, v) in m) {
        out[k] = parseDoubleMap(v)
    }
    return out
}

/** Compact zero-dependency 4-gram character backoff LM for OOV word scoring. */
class Char4GramBackoffLM private constructor(
    private val unigramsMap: HashMap<String, Double>,
    private val n2Map: HashMap<String, HashMap<String, Double>>,
    private val n3Map: HashMap<String, HashMap<String, Double>>,
    private val n4Map: HashMap<String, HashMap<String, Double>>,
    private val bo2Map: HashMap<String, Double>,
    private val bo3Map: HashMap<String, Double>,
    private val bo4Map: HashMap<String, Double>,
    val unkCharLogp: Double,
    val refAvgLogp: Double
) {
    constructor(
        unigrams: Map<String, Double> = emptyMap(),
        n2: Map<String, Map<String, Double>> = emptyMap(),
        n3: Map<String, Map<String, Double>> = emptyMap(),
        n4: Map<String, Map<String, Double>> = emptyMap(),
        bo2: Map<String, Double> = emptyMap(),
        bo3: Map<String, Double> = emptyMap(),
        bo4: Map<String, Double> = emptyMap(),
        unkCharLogp: Double = -7.5,
        refAvgLogp: Double = -2.2
    ) : this(
        unigramsMap = HashMap(unigrams),
        n2Map = copyNestedDoubleMap(n2),
        n3Map = copyNestedDoubleMap(n3),
        n4Map = copyNestedDoubleMap(n4),
        bo2Map = HashMap(bo2),
        bo3Map = HashMap(bo3),
        bo4Map = HashMap(bo4),
        unkCharLogp = unkCharLogp,
        refAvgLogp = refAvgLogp
    )

    val numEntries: Int =
        unigramsMap.size +
            n2Map.values.sumOf { it.size } +
            n3Map.values.sumOf { it.size } +
            n4Map.values.sumOf { it.size }

    /** O(1) interpolated backoff log-prob for character [ch] given up to 3 preceding chars. */
    fun charLogProb(ch: String, ctx: String = ""): Double {
        if (ctx.length != ctx.codePointCount(0, ctx.length)) {
            return charLogProbCodePoints(ch, splitKnCodePoints(ctx))
        }
        var c = ctx
        if (c.length >= 3) {
            val c3 = c.substring(c.length - 3)
            val row4 = n4Map[c3]
            if (row4 != null) {
                val hit = row4[ch]
                if (hit != null) return hit
                val bo = bo4Map[c3] ?: 0.0
                return min(0.0, bo + charLogProb(ch, c3.substring(1)))
            }
            c = c3.substring(1)
        }
        if (c.length == 2) {
            val row3 = n3Map[c]
            if (row3 != null) {
                val hit = row3[ch]
                if (hit != null) return hit
                val bo = bo3Map[c] ?: 0.0
                return min(0.0, bo + charLogProb(ch, c.substring(1)))
            }
            c = c.substring(1)
        }
        if (c.length == 1) {
            val row2 = n2Map[c]
            if (row2 != null) {
                val hit = row2[ch]
                if (hit != null) return hit
                val bo = bo2Map[c] ?: 0.0
                return min(0.0, bo + (unigramsMap[ch] ?: unkCharLogp))
            }
        }
        return unigramsMap[ch] ?: unkCharLogp
    }

    private fun charLogProbCodePoints(ch: String, ctxCps: List<String>): Double {
        var c = ctxCps
        if (c.size >= 3) {
            c = c.subList(c.size - 3, c.size)
            val k3 = c[0] + c[1] + c[2]
            val row4 = n4Map[k3]
            if (row4 != null) {
                val hit = row4[ch]
                if (hit != null) return hit
                val bo = bo4Map[k3] ?: 0.0
                return min(0.0, bo + charLogProbCodePoints(ch, c.subList(1, 3)))
            }
            c = c.subList(1, 3)
        }
        if (c.size == 2) {
            val k2 = c[0] + c[1]
            val row3 = n3Map[k2]
            if (row3 != null) {
                val hit = row3[ch]
                if (hit != null) return hit
                val bo = bo3Map[k2] ?: 0.0
                return min(0.0, bo + charLogProbCodePoints(ch, c.subList(1, 2)))
            }
            c = c.subList(1, 2)
        }
        if (c.size == 1) {
            val k1 = c[0]
            val row2 = n2Map[k1]
            if (row2 != null) {
                val hit = row2[ch]
                if (hit != null) return hit
                val bo = bo2Map[k1] ?: 0.0
                return min(0.0, bo + (unigramsMap[ch] ?: unkCharLogp))
            }
        }
        return unigramsMap[ch] ?: unkCharLogp
    }

    /** Length-normalized average per-character log-prob over `^^^ + word + $`. */
    fun avgWordCharLogProb(word: String, maxOrder: Int = 4): Double {
        val w = normalizeKnText(word).lowercase(Locale.ROOT)
        if (w.isEmpty()) return unkCharLogp
        val wChars = splitKnCodePoints(w)
        val nSteps = wChars.size + 1
        val padded = ArrayList<String>(nSteps + 3)
        padded.add(ModifiedKneserNeyLM.CHAR_BOS)
        padded.add(ModifiedKneserNeyLM.CHAR_BOS)
        padded.add(ModifiedKneserNeyLM.CHAR_BOS)
        padded.addAll(wChars)
        padded.add(ModifiedKneserNeyLM.CHAR_EOS)
        var total = 0.0
        val ctxLen = max(0, min(maxOrder - 1, 3))
        for (idx in 3 until 3 + nSteps) {
            val ctx = if (ctxLen > 0) {
                val sb = StringBuilder(ctxLen)
                for (k in (idx - ctxLen) until idx) {
                    sb.append(padded[k])
                }
                sb.toString()
            } else {
                ""
            }
            total += charLogProb(padded[idx], ctx)
        }
        return (total / nSteps.toDouble()) + banglaOrthographyPenaltyPerChar(w)
    }

    companion object {
        fun fromMap(data: Map<String, Any?>?): Char4GramBackoffLM {
            if (data == null) return Char4GramBackoffLM()
            return Char4GramBackoffLM(
                unigramsMap = parseDoubleMap(data["u"]),
                n2Map = parseNestedDoubleMap(data["n2"]),
                n3Map = parseNestedDoubleMap(data["n3"]),
                n4Map = parseNestedDoubleMap(data["n4"]),
                bo2Map = parseDoubleMap(data["bo2"]),
                bo3Map = parseDoubleMap(data["bo3"]),
                bo4Map = parseDoubleMap(data["bo4"]),
                unkCharLogp = toDoubleOrDefault(data["unk"], -7.5),
                refAvgLogp = toDoubleOrDefault(data["ref"], -2.2)
            )
        }
    }
}

/**
 * Zero-dependency Modified Kneser-Ney Interpolated 3-Gram Word LM + Character 4-Gram Backoff LM.
 * Loads shobdo-ear-kn3-lm.json.gz (schema_version = 2) directly via java.util.zip.GZIPInputStream.
 */
class ModifiedKneserNeyLM private constructor(
    private val unigramsMap: HashMap<String, Double>,
    private val bigramsMap: HashMap<String, HashMap<String, Double>>,
    private val backoff2Map: HashMap<String, Double>,
    private val trigramsIndex: HashMap<String, HashMap<String, HashMap<String, Double>>>,
    private val backoff3Index: HashMap<String, HashMap<String, Double>>,
    val charLm: Char4GramBackoffLM,
    val unkLogp: Double,
    val tailUniLogp: Double,
    val oovCeilLogp: Double,
    val charSlope: Double,
    val defaultCharBackoffWeight: Double,
    val discounts2: DoubleArray,
    val discounts3: DoubleArray,
    val schemaVersion: Int,
    val meta: Map<String, Any?>
) {
    constructor(
        unigrams: Map<String, Double> = emptyMap(),
        bigrams: Map<String, Map<String, Double>> = emptyMap(),
        backoff2: Map<String, Double> = emptyMap(),
        trigrams: Map<Pair<String, String>, Map<String, Double>> = emptyMap(),
        backoff3: Map<Pair<String, String>, Double> = emptyMap(),
        charLm: Char4GramBackoffLM = Char4GramBackoffLM(),
        unkLogp: Double = -11.5,
        tailUniLogp: Double = -9.5,
        oovCeilLogp: Double = -7.0,
        charSlope: Double = 2.5,
        defaultCharBackoffWeight: Double = DEFAULT_CHAR_BACKOFF_WEIGHT,
        discounts2: DoubleArray = doubleArrayOf(0.5, 1.0, 1.5),
        discounts3: DoubleArray = doubleArrayOf(0.5, 1.0, 1.5),
        schemaVersion: Int = SCHEMA_VERSION,
        meta: Map<String, Any?> = emptyMap()
    ) : this(
        unigramsMap = HashMap(unigrams),
        bigramsMap = copyNestedDoubleMap(bigrams),
        backoff2Map = HashMap(backoff2),
        trigramsIndex = indexTrigramMap(trigrams),
        backoff3Index = indexBackoff3Map(backoff3),
        charLm = charLm,
        unkLogp = unkLogp,
        tailUniLogp = tailUniLogp,
        oovCeilLogp = oovCeilLogp,
        charSlope = charSlope,
        defaultCharBackoffWeight = defaultCharBackoffWeight,
        discounts2 = discounts2.copyOf(),
        discounts3 = discounts3.copyOf(),
        schemaVersion = schemaVersion,
        meta = HashMap(meta)
    )

    init {
        require(discounts2.size == 3) { "discounts2 must have 3 elements, got ${discounts2.size}" }
        require(discounts3.size == 3) { "discounts3 must have 3 elements, got ${discounts3.size}" }
    }

    val vocabSize: Int = unigramsMap.size
    val bigramCount: Int = bigramsMap.values.sumOf { it.size }
    val trigramCount: Int = trigramsIndex.values.sumOf { byV -> byV.values.sumOf { it.size } }
    val charNgramCount: Int = charLm.numEntries

    fun containsWord(word: String): Boolean = unigramsMap.containsKey(word)

    /**
     * Score an out-of-vocabulary word using calibrated 4-gram character backoff.
     * Passing charBackoffWeight = 0.0 selects the fast flat-OOV operating point.
     */
    fun oovLogProb(word: String, charBackoffWeight: Double? = null): Double {
        val cw = if (charBackoffWeight == null) defaultCharBackoffWeight else max(0.0, charBackoffWeight)
        if (cw <= 0.0 || charLm.numEntries == 0) {
            return unkLogp
        }
        val avgClp = charLm.avgWordCharLogProb(word)
        val alpha = min(cw, 1.0)
        val baseOov = (1.0 - alpha) * unkLogp + alpha * tailUniLogp
        val lp = baseOov + cw * charSlope * (avgClp - charLm.refAvgLogp)
        val floorLp = unkLogp - 8.0
        val ceilLp = min(oovCeilLogp, -0.5)
        return when {
            lp < floorLp -> floorLp
            lp > ceilLp -> ceilLp
            else -> lp
        }
    }

    fun unigramLogProb(word: String, charBackoffWeight: Double? = null): Double =
        unigramsMap[word] ?: oovLogProb(word, charBackoffWeight)

    fun bigramLogProb(
        word: String,
        prev: String? = null,
        charBackoffWeight: Double? = null
    ): Double {
        if (prev == null) return unigramLogProb(word, charBackoffWeight)
        val row = bigramsMap[prev]
        if (row != null) {
            val hit = row[word]
            if (hit != null) return hit
            val bo = backoff2Map[prev] ?: 0.0
            return min(0.0, bo + unigramLogProb(word, charBackoffWeight))
        }
        return unigramLogProb(word, charBackoffWeight)
    }

    /** O(1) Modified Kneser-Ney interpolated trigram -> bigram -> unigram/char-4gram log-prob. */
    fun wordLogProb(
        word: String,
        prev: String? = null,
        prev2: String? = null,
        charBackoffWeight: Double? = null
    ): Double {
        if (prev2 != null && prev != null) {
            val row3 = trigramsIndex[prev2]?.get(prev)
            if (row3 != null) {
                val hit3 = row3[word]
                if (hit3 != null) return hit3
                val bo3 = backoff3Index[prev2]?.get(prev) ?: 0.0
                return min(0.0, bo3 + bigramLogProb(word, prev, charBackoffWeight))
            }
        }
        return bigramLogProb(word, prev, charBackoffWeight)
    }

    /** Score a tokenized sequence under the Modified Kneser-Ney 3-gram + char-backoff LM. */
    fun scoreWords(
        words: List<String>,
        includeEos: Boolean = true,
        charBackoffWeight: Double? = null
    ): Double {
        if (words.isEmpty()) return 0.0
        var total = 0.0
        var p2 = BOS
        var p1 = BOS
        for (w in words) {
            total += wordLogProb(w, prev = p1, prev2 = p2, charBackoffWeight = charBackoffWeight)
            p2 = p1
            p1 = w
        }
        if (includeEos) {
            total += wordLogProb(EOS, prev = p1, prev2 = p2, charBackoffWeight = charBackoffWeight)
        }
        return total
    }

    fun score(
        text: String,
        includeEos: Boolean = true,
        charBackoffWeight: Double? = null
    ): Double = scoreWords(tokenizeKnText(text), includeEos = includeEos, charBackoffWeight = charBackoffWeight)

    fun countOovWords(words: List<String>): Int {
        var count = 0
        for (w in words) {
            if (!unigramsMap.containsKey(w)) count += 1
        }
        return count
    }

    companion object {
        const val SCHEMA_VERSION: Int = 2
        const val ARTIFACT_FILENAME: String = "shobdo-ear-kn3-lm.json.gz"
        const val BOS: String = "<s>"
        const val EOS: String = "</s>"
        const val CHAR_BOS: String = "^"
        const val CHAR_EOS: String = "\$"
        const val DEFAULT_LM_WEIGHT: Double = 0.20
        const val DEFAULT_WORD_BONUS: Double = 0.15
        const val DEFAULT_CHAR_BACKOFF_WEIGHT: Double = 0.70
        const val FAST_CHAR_BACKOFF_WEIGHT: Double = 0.0

        fun fromMap(data: Map<String, Any?>): ModifiedKneserNeyLM {
            val rawSchema = data["schema_version"]
            val schemaVer = if (rawSchema != null) toIntOrThrow(rawSchema, "schema_version") else SCHEMA_VERSION
            require(schemaVer == SCHEMA_VERSION) {
                "Unsupported ModifiedKneserNeyLM schema_version=$schemaVer (expected $SCHEMA_VERSION)"
            }

            val rawVocab = asListOrNull(data["v"]).orEmpty()
            val vocab = ArrayList<String>(rawVocab.size)
            for (item in rawVocab) {
                vocab.add(item?.toString() ?: "")
            }

            fun vocabWord(idx: Int, label: String): String {
                require(idx in 0 until vocab.size) {
                    "Vocab index $idx out of bounds [0, ${vocab.size}) for $label"
                }
                return vocab[idx]
            }

            val rawU = asListOrNull(data["u"]).orEmpty()
            val unigrams = HashMap<String, Double>(rawU.size * 4 / 3 + 4)
            for (item in rawU) {
                val pair = asListOrNull(item) ?: continue
                if (pair.size < 2) continue
                val wid = toIntOrThrow(pair[0], "u.wid")
                val lp = toDoubleOrThrow(pair[1], "u.lp")
                unigrams[vocabWord(wid, "u")] = lp
            }

            val rawB = asListOrNull(data["b"]).orEmpty()
            val bigrams = HashMap<String, HashMap<String, Double>>(rawB.size * 4 / 3 + 4)
            val backoff2 = HashMap<String, Double>(rawB.size * 4 / 3 + 4)
            for (item in rawB) {
                val entry = asListOrNull(item) ?: continue
                if (entry.size < 3) continue
                val vid = toIntOrThrow(entry[0], "b.vid")
                val v = vocabWord(vid, "b.v")
                val pairs = asListOrNull(entry[1]).orEmpty()
                val bo = toDoubleOrThrow(entry[2], "b.bo")
                val row = HashMap<String, Double>(pairs.size * 4 / 3 + 4)
                for (pItem in pairs) {
                    val pair = asListOrNull(pItem) ?: continue
                    if (pair.size < 2) continue
                    val wid = toIntOrThrow(pair[0], "b.wid")
                    val lp = toDoubleOrThrow(pair[1], "b.lp")
                    row[vocabWord(wid, "b.w")] = lp
                }
                bigrams[v] = row
                backoff2[v] = bo
            }

            val rawT = asListOrNull(data["t"]).orEmpty()
            val trigrams = HashMap<String, HashMap<String, HashMap<String, Double>>>()
            val backoff3 = HashMap<String, HashMap<String, Double>>()
            for (item in rawT) {
                val entry = asListOrNull(item) ?: continue
                if (entry.size < 4) continue
                val uid = toIntOrThrow(entry[0], "t.uid")
                val vid = toIntOrThrow(entry[1], "t.vid")
                val u = vocabWord(uid, "t.u")
                val v = vocabWord(vid, "t.v")
                val pairs = asListOrNull(entry[2]).orEmpty()
                val bo = toDoubleOrThrow(entry[3], "t.bo")
                val row = HashMap<String, Double>(pairs.size * 4 / 3 + 4)
                for (pItem in pairs) {
                    val pair = asListOrNull(pItem) ?: continue
                    if (pair.size < 2) continue
                    val wid = toIntOrThrow(pair[0], "t.wid")
                    val lp = toDoubleOrThrow(pair[1], "t.lp")
                    row[vocabWord(wid, "t.w")] = lp
                }
                val byV = trigrams.getOrPut(u) { HashMap() }
                byV[v] = row
                val boByV = backoff3.getOrPut(u) { HashMap() }
                boByV[v] = bo
            }

            val d2List = asListOrNull(data["d2"])
            val d3List = asListOrNull(data["d3"])
            val discounts2 = if (d2List != null && d2List.size >= 3) {
                doubleArrayOf(
                    toDoubleOrDefault(d2List[0], 0.5),
                    toDoubleOrDefault(d2List[1], 1.0),
                    toDoubleOrDefault(d2List[2], 1.5)
                )
            } else {
                doubleArrayOf(0.5, 1.0, 1.5)
            }
            val discounts3 = if (d3List != null && d3List.size >= 3) {
                doubleArrayOf(
                    toDoubleOrDefault(d3List[0], 0.5),
                    toDoubleOrDefault(d3List[1], 1.0),
                    toDoubleOrDefault(d3List[2], 1.5)
                )
            } else {
                doubleArrayOf(0.5, 1.0, 1.5)
            }

            val metaMap = HashMap<String, Any?>()
            asMapOrNull(data["meta"])?.let { metaMap.putAll(it) }

            return ModifiedKneserNeyLM(
                unigramsMap = unigrams,
                bigramsMap = bigrams,
                backoff2Map = backoff2,
                trigramsIndex = trigrams,
                backoff3Index = backoff3,
                charLm = Char4GramBackoffLM.fromMap(asMapOrNull(data["c"])),
                unkLogp = toDoubleOrDefault(data["unk"], -11.5),
                tailUniLogp = toDoubleOrDefault(data["tail"], -9.5),
                oovCeilLogp = toDoubleOrDefault(data["ceil"], -7.0),
                charSlope = toDoubleOrDefault(data["slope"], 2.5),
                defaultCharBackoffWeight = toDoubleOrDefault(data["cw"], DEFAULT_CHAR_BACKOFF_WEIGHT),
                discounts2 = discounts2,
                discounts3 = discounts3,
                schemaVersion = schemaVer,
                meta = metaMap
            )
        }

        fun fromJson(jsonText: String): ModifiedKneserNeyLM {
            val parsed = MinimalJsonParser(jsonText).parseRoot()
            val root = asMapOrNull(parsed)
                ?: throw IllegalArgumentException("Expected JSON object at root of KN3 LM payload")
            return fromMap(root)
        }

        /** Load transparently from gzip (.json.gz) or plain UTF-8 JSON bytes. */
        fun fromGzipBytes(bytes: ByteArray): ModifiedKneserNeyLM {
            require(bytes.isNotEmpty()) { "KN3 LM payload bytes must not be empty" }
            val jsonBytes = if (
                bytes.size >= 2 &&
                (bytes[0].toInt() and 0xFF) == KN_GZIP_MAGIC_0 &&
                (bytes[1].toInt() and 0xFF) == KN_GZIP_MAGIC_1
            ) {
                GZIPInputStream(ByteArrayInputStream(bytes)).use { gz ->
                    gz.readBytes()
                }
            } else {
                bytes
            }
            return fromJson(String(jsonBytes, Charsets.UTF_8))
        }

        /** Load transparently from a local .json.gz or plain .json file. */
        fun fromFile(file: File): ModifiedKneserNeyLM {
            require(file.isFile) { "KN3 LM file not found: ${file.absolutePath}" }
            return fromGzipBytes(file.readBytes())
        }
    }
}

/**
 * Rescore CTC N-best (text, acousticScore) hypotheses using ModifiedKneserNeyLM + 4-gram char backoff.
 * Merges duplicate NFC-normalized texts via log-sum-exp and sorts descending by (score, acousticScore),
 * breaking ties lexicographically by text.
 */
fun rescoreCtcNbestWithKnLm(
    nbestHyps: List<Pair<String, Double>>,
    lm: ModifiedKneserNeyLM?,
    lmWeight: Double = ModifiedKneserNeyLM.DEFAULT_LM_WEIGHT,
    wordBonus: Double = ModifiedKneserNeyLM.DEFAULT_WORD_BONUS,
    charBackoffWeight: Double = ModifiedKneserNeyLM.DEFAULT_CHAR_BACKOFF_WEIGHT,
    includeEos: Boolean = true
): List<KnRescoredHypothesis> {
    require(lmWeight.isFinite()) { "lmWeight must be finite, got $lmWeight" }
    require(wordBonus.isFinite()) { "wordBonus must be finite, got $wordBonus" }
    require(charBackoffWeight.isFinite()) { "charBackoffWeight must be finite, got $charBackoffWeight" }

    val merged = LinkedHashMap<String, Double>(nbestHyps.size * 4 / 3 + 4)
    for ((rawText, acScore) in nbestHyps) {
        val norm = normalizeKnText(rawText)
        val existing = merged[norm]
        merged[norm] = if (existing != null) knLogAdd(existing, acScore) else acScore
    }

    val scored = ArrayList<KnRescoredHypothesis>(merged.size)
    for ((normText, acScore) in merged) {
        val toks = tokenizeKnText(normText)
        val lmScore: Double
        val oovCount: Int
        if (lm != null && toks.isNotEmpty()) {
            lmScore = lm.scoreWords(toks, includeEos = includeEos, charBackoffWeight = charBackoffWeight)
            oovCount = lm.countOovWords(toks)
        } else {
            lmScore = 0.0
            oovCount = 0
        }
        val totalScore = acScore + (if (lm != null) lmWeight * lmScore else 0.0) + wordBonus * toks.size.toDouble()
        scored.add(
            KnRescoredHypothesis(
                text = normText,
                score = totalScore,
                acousticScore = acScore,
                lmScore = lmScore,
                wordCount = toks.size,
                oovCount = oovCount
            )
        )
    }

    scored.sortWith(
        compareByDescending<KnRescoredHypothesis> { it.score }
            .thenByDescending { it.acousticScore }
            .thenBy { it.text }
    )
    return scored
}

/** Zero-dependency RFC 8259 JSON parser built purely on Kotlin/JVM stdlib. */
private class MinimalJsonParser(private val src: String) {
    private var pos: Int = 0
    private val len: Int = src.length

    fun parseRoot(): Any? {
        skipWs()
        val value = parseValue(0)
        skipWs()
        if (pos != len) {
            throw IllegalArgumentException("Unexpected trailing JSON content at index $pos")
        }
        return value
    }

    private fun skipWs() {
        while (pos < len) {
            when (src[pos]) {
                ' ', '\t', '\n', '\r' -> pos += 1
                else -> return
            }
        }
    }

    private fun parseValue(depth: Int): Any? {
        if (depth > 64) {
            throw IllegalArgumentException("JSON nesting exceeds max depth 64")
        }
        skipWs()
        if (pos >= len) {
            throw IllegalArgumentException("Unexpected end of JSON input")
        }
        return when (src[pos]) {
            '{' -> parseObject(depth + 1)
            '[' -> parseArray(depth + 1)
            '"' -> parseString()
            't' -> parseLiteral("true", true)
            'f' -> parseLiteral("false", false)
            'n' -> parseLiteral("null", null)
            '-', in '0'..'9' -> parseNumber()
            else -> throw IllegalArgumentException("Unexpected JSON character '${src[pos]}' at index $pos")
        }
    }

    private fun parseLiteral(expected: String, value: Any?): Any? {
        if (src.startsWith(expected, pos)) {
            pos += expected.length
            return value
        }
        throw IllegalArgumentException("Expected JSON literal '$expected' at index $pos")
    }

    private fun parseObject(depth: Int): HashMap<String, Any?> {
        pos += 1
        val map = HashMap<String, Any?>()
        skipWs()
        if (pos < len && src[pos] == '}') {
            pos += 1
            return map
        }
        while (true) {
            skipWs()
            if (pos >= len || src[pos] != '"') {
                throw IllegalArgumentException("Expected JSON object key string at index $pos")
            }
            val key = parseString()
            skipWs()
            if (pos >= len || src[pos] != ':') {
                throw IllegalArgumentException("Expected ':' after JSON key '$key' at index $pos")
            }
            pos += 1
            map[key] = parseValue(depth)
            skipWs()
            if (pos >= len) {
                throw IllegalArgumentException("Unterminated JSON object")
            }
            when (src[pos]) {
                ',' -> pos += 1
                '}' -> {
                    pos += 1
                    return map
                }
                else -> throw IllegalArgumentException("Expected ',' or '}' in JSON object at index $pos")
            }
        }
    }

    private fun parseArray(depth: Int): ArrayList<Any?> {
        pos += 1
        val list = ArrayList<Any?>()
        skipWs()
        if (pos < len && src[pos] == ']') {
            pos += 1
            return list
        }
        while (true) {
            list.add(parseValue(depth))
            skipWs()
            if (pos >= len) {
                throw IllegalArgumentException("Unterminated JSON array")
            }
            when (src[pos]) {
                ',' -> pos += 1
                ']' -> {
                    pos += 1
                    return list
                }
                else -> throw IllegalArgumentException("Expected ',' or ']' in JSON array at index $pos")
            }
        }
    }

    private fun parseString(): String {
        pos += 1
        val start = pos
        while (pos < len) {
            val c = src[pos]
            if (c == '"') {
                val out = src.substring(start, pos)
                pos += 1
                return out
            }
            if (c == '\\') break
            if (c.code < 0x20) {
                throw IllegalArgumentException("Unescaped control char in JSON string at index $pos")
            }
            pos += 1
        }
        if (pos >= len) {
            throw IllegalArgumentException("Unterminated JSON string starting at $start")
        }
        val sb = StringBuilder(pos - start + 16)
        sb.append(src, start, pos)
        while (pos < len) {
            val c = src[pos]
            pos += 1
            if (c == '"') return sb.toString()
            if (c == '\\') {
                if (pos >= len) throw IllegalArgumentException("Unterminated JSON escape sequence")
                val esc = src[pos]
                pos += 1
                when (esc) {
                    '"' -> sb.append('"')
                    '\\' -> sb.append('\\')
                    '/' -> sb.append('/')
                    'b' -> sb.append('\b')
                    'f' -> sb.append('\u000c')
                    'n' -> sb.append('\n')
                    'r' -> sb.append('\r')
                    't' -> sb.append('\t')
                    'u' -> {
                        if (pos + 4 > len) {
                            throw IllegalArgumentException("Truncated \\uXXXX escape at index $pos")
                        }
                        var code = 0
                        for (k in 0 until 4) {
                            val h = hexDigit(src[pos + k])
                            if (h < 0) {
                                throw IllegalArgumentException("Invalid hex escape at index ${pos + k}")
                            }
                            code = (code shl 4) or h
                        }
                        pos += 4
                        sb.append(code.toChar())
                    }
                    else -> throw IllegalArgumentException("Invalid JSON escape '\\$esc' at index ${pos - 1}")
                }
            } else if (c.code < 0x20) {
                throw IllegalArgumentException("Unescaped control char in JSON string at index ${pos - 1}")
            } else {
                sb.append(c)
            }
        }
        throw IllegalArgumentException("Unterminated JSON string starting at $start")
    }

    private fun hexDigit(c: Char): Int = when (c) {
        in '0'..'9' -> c.code - '0'.code
        in 'a'..'f' -> c.code - 'a'.code + 10
        in 'A'..'F' -> c.code - 'A'.code + 10
        else -> -1
    }

    private fun parseNumber(): Number {
        val start = pos
        var isFloat = false
        if (pos < len && src[pos] == '-') pos += 1
        if (pos >= len) throw IllegalArgumentException("Invalid JSON number at index $start")
        if (src[pos] == '0') {
            pos += 1
        } else if (src[pos] in '1'..'9') {
            while (pos < len && src[pos] in '0'..'9') pos += 1
        } else {
            throw IllegalArgumentException("Invalid JSON number at index $start")
        }
        if (pos < len && src[pos] == '.') {
            isFloat = true
            pos += 1
            val fracStart = pos
            while (pos < len && src[pos] in '0'..'9') pos += 1
            if (pos == fracStart) {
                throw IllegalArgumentException("Invalid JSON fraction at index $start")
            }
        }
        if (pos < len && (src[pos] == 'e' || src[pos] == 'E')) {
            isFloat = true
            pos += 1
            if (pos < len && (src[pos] == '+' || src[pos] == '-')) pos += 1
            val expStart = pos
            while (pos < len && src[pos] in '0'..'9') pos += 1
            if (pos == expStart) {
                throw IllegalArgumentException("Invalid JSON exponent at index $start")
            }
        }
        val token = src.substring(start, pos)
        if (!isFloat) {
            val asLong = token.toLongOrNull()
            if (asLong != null) return asLong
        }
        val asDouble = token.toDoubleOrNull()
            ?: throw IllegalArgumentException("Invalid JSON number '$token' at index $start")
        if (!asDouble.isFinite()) {
            throw IllegalArgumentException("Non-finite JSON number '$token' at index $start")
        }
        return asDouble
    }
}
