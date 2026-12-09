package dev.shobdo

/**
 * Deterministic 10-stage Bengali text normalizer for Android/Kotlin.
 * Mirrors shobdo_norm/rules.py, shobdo_norm/numbers.py, shobdo_norm/latin.py, and @shobdo/phonology:
 * Stage-1 bidi/ZWSP/BOM stripping + nukta composition (idempotent composed nuktas),
 * phone numbers, signed currency, times/dates/years, signed percentages & ranges,
 * units, abbreviations, signed decimals & fractions, tatsama/tomo ordinals (2yo/3yo),
 * optional bilingual Latin expansion, and recursive koti cardinals.
 */
object BanglaNormalizer {
    data class Options(
        val expandLatin: Boolean = true,
        val yearCenturyStyle: Boolean = true
    )

    val BN_NUMS_0_99: List<String> = (
        "শূন্য এক দুই তিন চার পাঁচ ছ\u09df সাত আট ন\u09df দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোলো সতেরো আঠারো উনিশ " +
            "বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ উনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁ\u09dfত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ উনচল্লিশ " +
            "চল্লিশ একচল্লিশ বি\u09dfাল্লিশ তেতাল্লিশ চু\u09dfাল্লিশ পঁ\u09dfতাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ পঞ্চাশ একান্ন বা\u09dfান্ন তিপ্পান্ন চু\u09dfান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন উনষাট " +
            "ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁ\u09dfষট্টি ছেষট্টি সাতষট্টি আটষট্টি উনসত্তর সত্তর একাত্তর বাহাত্তর তি\u09dfাত্তর চু\u09dfাত্তর পঁচাত্তর ছি\u09dfাত্তর সাতাত্তর আটাত্তর উনআশি " +
            "আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছি\u09dfাশি সাতাশি আটাশি উননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছি\u09dfানব্বই সাতানব্বই আটানব্বই নিরানব্বই"
        ).split(' ')

    val TATSAMA_ORDINALS: Map<Int, String> = mapOf(
        1 to "প্রথম", 2 to "দ্বিতী\u09df", 3 to "তৃতী\u09df", 4 to "চতুর্থ", 5 to "পঞ্চম",
        6 to "ষষ্ঠ", 7 to "সপ্তম", 8 to "অষ্টম", 9 to "নবম", 10 to "দশম",
        11 to "একাদশ", 12 to "দ্বাদশ", 13 to "ত্র\u09dfোদশ", 14 to "চতুর্দশ", 15 to "পঞ্চদশ",
        16 to "ষো\u09dcশ", 17 to "সপ্তদশ", 18 to "অষ্টাদশ", 19 to "ঊনবিংশ", 20 to "বিংশ"
    )

    val DATE_ORDINALS: Map<Int, String> = mapOf(
        1 to "পহেলা", 2 to "দোসরা", 3 to "তেসরা", 4 to "চৌঠা",
        5 to "পাঁচই", 6 to "ছ\u09dfই", 7 to "সাতই", 8 to "আটই", 9 to "ন\u09dfই", 10 to "দশই",
        11 to "এগারোই", 12 to "বারোই", 13 to "তেরোই", 14 to "চৌদ্দই", 15 to "পনেরোই",
        16 to "ষোলোই", 17 to "সতেরোই", 18 to "আঠারোই",
        19 to "উনিশে", 20 to "বিশে", 21 to "একুশে", 22 to "বাইশে", 23 to "তেইশে",
        24 to "চব্বিশে", 25 to "পঁচিশে", 26 to "ছাব্বিশে", 27 to "সাতাশে", 28 to "আটাশে",
        29 to "উনত্রিশে", 30 to "ত্রিশে", 31 to "একত্রিশে"
    )

    val MONTH_NAMES: Map<Int, String> = mapOf(
        1 to "জানু\u09dfারি", 2 to "ফেব্রু\u09dfারি", 3 to "মার্চ", 4 to "এপ্রিল", 5 to "মে", 6 to "জুন",
        7 to "জুলাই", 8 to "আগস্ট", 9 to "সেপ্টেম্বর", 10 to "অক্টোবর", 11 to "নভেম্বর", 12 to "ডিসেম্বর"
    )

    private val ALL_MONTHS: List<String> = (
        MONTH_NAMES.values + listOf(
            "বৈশাখ", "জ্যৈষ্ঠ", "আষা\u09dd", "শ্রাবণ", "ভাদ্র", "আশ্বিন",
            "কার্তিক", "অগ্রহা\u09dfণ", "পৌষ", "মাঘ", "ফাল্গুন", "চৈত্র"
        )
        ).sortedByDescending { it.length }

    private val CURRENCIES: Map<String, Pair<String, String>> = mapOf(
        "৳" to ("টাকা" to "প\u09dfসা"),
        "Tk." to ("টাকা" to "প\u09dfসা"),
        "Tk" to ("টাকা" to "প\u09dfসা"),
        "BDT" to ("টাকা" to "প\u09dfসা"),
        "₹" to ("রুপি" to "প\u09dfসা"),
        "Rs." to ("রুপি" to "প\u09dfসা"),
        "Rs" to ("রুপি" to "প\u09dfসা"),
        "\$" to ("ডলার" to "সেন্ট"),
        "USD" to ("ডলার" to "সেন্ট"),
        "€" to ("ইউরো" to "সেন্ট"),
        "£" to ("পাউন্ড" to "পেন্স")
    )

    private val UNITS: List<Pair<String, String>> = listOf(
        "°সে" to "ডিগ্রি সেলসি\u09dfাস",
        "°C" to "ডিগ্রি সেলসি\u09dfাস",
        "°F" to "ডিগ্রি ফারেনহাইট",
        "°ফা" to "ডিগ্রি ফারেনহাইট",
        "°" to "ডিগ্রি",
        "কি.মি." to "কিলোমিটার", "কিমি" to "কিলোমিটার", "km" to "কিলোমিটার",
        "কে.জি." to "কিলোগ্রাম", "কেজি" to "কিলোগ্রাম", "kg" to "কিলোগ্রাম",
        "মি.লি." to "মিলিলিটার", "মিলি" to "মিলিলিটার", "ml" to "মিলিলিটার",
        "সে.মি." to "সেন্টিমিটার", "সেমি" to "সেন্টিমিটার", "cm" to "সেন্টিমিটার",
        "মি.মি." to "মিলিমিটার", "mm" to "মিলিমিটার",
        "টিবি" to "টেরাবাইট", "TB" to "টেরাবাইট",
        "জিবি" to "গিগাবাইট", "GB" to "গিগাবাইট",
        "এমবি" to "মেগাবাইট", "MB" to "মেগাবাইট",
        "কেবি" to "কিলোবাইট", "KB" to "কিলোবাইট",
        "মি." to "মিটার"
    )
    private val UNIT_MAP: Map<String, String> = UNITS.toMap()

    private val ABBREVS: List<Pair<String, String>> = listOf(
        "খ্রি.পূ." to "খ্রিষ্টপূর্ব",
        "বি.দ্র." to "বিশেষ দ্রষ্টব্য",
        "অধ্যা." to "অধ্যাপক",
        "ক্যাপ্ট." to "ক্যাপ্টেন",
        "অ্যাড." to "অ্যাডভোকেট",
        "ইঞ্জি." to "ইঞ্জিনি\u09dfার",
        "ব্রি." to "ব্রিগেডি\u09dfার",
        "খ্রি." to "খ্রিষ্টাব্দ",
        "প্রো." to "প্রফেসর",
        "ডা." to "ডাক্তার",
        "মোঃ" to "মোহাম্মদ",
        "মো." to "মোহাম্মদ",
        "লি." to "লিমিটেড",
        "পৃ." to "পৃষ্ঠা",
        "মে." to "মেজর",
        "নং." to "নম্বর",
        "নং" to "নম্বর",
        "ড." to "ডক্টর"
    )
    private val ABBREV_MAP: Map<String, String> = ABBREVS.toMap()

    private val ACRONYMS_WORD: Map<String, String> = mapOf(
        "COVID" to "কোভিড", "NASA" to "নাসা", "UNESCO" to "ইউনেস্কো", "UNICEF" to "ইউনিসেফ",
        "SAARC" to "সার্ক", "NATO" to "ন্যাটো", "BRAC" to "ব্র্যাক", "BUET" to "বু\u09dfেট",
        "ASEAN" to "আসি\u09dfান", "FIFA" to "ফিফা", "ISRO" to "ইসরো", "OPEC" to "ওপেক",
        "LASER" to "লেজার", "RADAR" to "রাডার", "WASM" to "ও\u09dfাজম", "ONNX" to "অনিক্স"
    )

    private val LATIN_LETTERS: Map<Char, String> = mapOf(
        'A' to "এ", 'B' to "বি", 'C' to "সি", 'D' to "ডি", 'E' to "ই", 'F' to "এফ", 'G' to "জি",
        'H' to "এইচ", 'I' to "আই", 'J' to "জে", 'K' to "কে", 'L' to "এল", 'M' to "এম", 'N' to "এন",
        'O' to "ও", 'P' to "পি", 'Q' to "কিউ", 'R' to "আর", 'S' to "এস", 'T' to "টি", 'U' to "ইউ",
        'V' to "ভি", 'W' to "ডব্লিউ", 'X' to "এক্স", 'Y' to "ও\u09dfাই", 'Z' to "জেড"
    )

    private val CORE_EN_BN_WORDS: Map<String, String> = mapOf(
        "office" to "অফিস", "meeting" to "মিটিং", "email" to "ইমেইল", "phone" to "ফোন",
        "laptop" to "ল্যাপটপ", "server" to "সার্ভার", "browser" to "ব্রাউজার", "hospital" to "হাসপাতাল",
        "doctor" to "ডক্টর", "school" to "স্কুল", "college" to "কলেজ", "university" to "ইউনিভার্সিটি",
        "bank" to "ব্যাংক", "card" to "কার্ড", "order" to "অর্ডার", "delivery" to "ডেলিভারি",
        "ticket" to "টিকিট", "project" to "প্রজেক্ট", "deadline" to "ডেডলাইন", "deploy" to "ডিপ্ল\u09df",
        "download" to "ডাউনলোড", "upload" to "আপলোড", "whatsapp" to "হো\u09dfাটসঅ্যাপ", "hello" to "হ্যালো"
    )

    private val LTS_DIGRAPHS: List<Pair<String, String>> = listOf(
        "tion" to "শন", "sion" to "শন", "sh" to "শ", "ch" to "চ", "th" to "থ",
        "ph" to "ফ", "kh" to "খ", "gh" to "ঘ", "bh" to "ভ", "dh" to "ধ",
        "ng" to "ং", "ck" to "ক", "qu" to "কু", "ee" to "ই", "oo" to "উ",
        "ai" to "আই", "au" to "অ", "ea" to "ই", "ou" to "আউ", "ow" to "আউ",
        "oy" to "অ\u09df", "oi" to "অ\u09df"
    )
    private val LTS_CONS_DIGRAPHS: Set<String> = setOf("sh", "ch", "th", "ph", "kh", "gh", "bh", "dh", "ck")
    private val LTS_CONS: Map<Char, String> = mapOf(
        'b' to "ব", 'c' to "ক", 'd' to "ড", 'f' to "ফ", 'g' to "গ", 'h' to "হ", 'j' to "জ",
        'k' to "ক", 'l' to "ল", 'm' to "ম", 'n' to "ন", 'p' to "প", 'q' to "ক", 'r' to "র",
        's' to "স", 't' to "ট", 'v' to "ভ", 'w' to "ও", 'x' to "ক্স", 'y' to "ই", 'z' to "জ"
    )
    private val LTS_VOWEL_IND: Map<Char, String> = mapOf('a' to "অ্যা", 'e' to "এ", 'i' to "ই", 'o' to "ও", 'u' to "উ")
    private val LTS_VOWEL_SIGN: Map<Char, String> = mapOf(
        'a' to "\u09be", 'e' to "\u09c7", 'i' to "\u09bf", 'o' to "\u09cb", 'u' to "\u09c1"
    )

    private const val D = "[০-৯0-9]"
    private const val DGROUP = "[০-৯0-9]+(?:,[০-৯0-9]+)*"
    private const val NEG_BOUNDARY = "(?<![^\\s(\\[{])"

    private val PHONE_BD_RE = Regex("(?<![০-৯0-9])(\\+?(?:৮৮|88))?(?:০১|01)[৩-৯3-9]${D}{2}[-\\s]?${D}{6}(?![০-৯0-9])")
    private val PHONE_INTL_RE = Regex("(?<!\\S)\\+(${D}{1,3})[-\\s]?(${D}{3,5})[-\\s]?(${D}{4,8})(?![০-৯0-9])")
    private val PHONE_ZERO_LONG_RE = Regex("(?<![০-৯0-9])(?:০|0)${D}{9,14}(?![০-৯0-9])")

    private val CURR_PREFIX_RE = Regex(
        "(${NEG_BOUNDARY}-)?(৳|₹|\\\$|€|£|Tk\\.|Tk|BDT|Rs\\.|Rs|USD)\\s*(${DGROUP})(?:\\.(${D}+))?(?:\\s*(কোটি|লক্ষ|লাখ|হাজার|মিলি\u09dfন|বিলি\u09dfন))?"
    )
    private val CURR_POSTFIX_RE = Regex("(${NEG_BOUNDARY}-)?(${DGROUP})(?:\\.(${D}+))?\\s*(৳|BDT|USD)(?!\\w)")

    private val TIME_RE = Regex("(?<![০-৯0-9])(${D}{1,2}):(${D}{2})(?::(${D}{2}))?(?:\\s*(AM|PM|am|pm))?(?![০-৯0-9A-Za-z])")
    private val DATE_ISO_RE = Regex(
        "(?<![০-৯0-9])(?<![০-৯0-9][/-])(${D}{4})([/-])(${D}{1,2})\\2(${D}{1,2})(?![০-৯0-9]|[/-][০-৯0-9])"
    )
    private val DATE_NUM_RE = Regex("(?<![০-৯0-9])(${D}{1,2})[/-](${D}{1,2})[/-](${D}{4})(?![০-৯0-9])")
    private val DATE_ORD_RE = Regex("(?<![০-৯0-9])(${D}{1,2})(লা|রা|ঠা|ই|শে)(?=\\s|\$|[।|,?!])")
    private val YEAR_AFTER_MONTH_RE = Regex(
        "(${ALL_MONTHS.joinToString("|") { Regex.escape(it) }})\\s+(${D}{4})(?![০-৯0-9])"
    )
    private val YEAR_BEFORE_SAL_RE = Regex("(?<![০-৯0-9])(${D}{4})\\s+(সাল|সালে|সালের|খ্রি\\.|খ্রিষ্টাব্দ)")

    private val PCT_RE = Regex("(${NEG_BOUNDARY}-)?(${DGROUP}(?:\\.${D}+)?)\\s*%")
    private val RANGE_RE = Regex("(?<![০-৯0-9+A-Za-z])(${D}+)[-\u2013](${D}+)(?![০-৯0-9A-Za-z])")
    private val UNIT_RE = Regex(
        "(${DGROUP}(?:\\.${D}+)?)\\s*(${UNITS.joinToString("|") { Regex.escape(it.first) }})(?![A-Za-z\\u0980-\\u09FF])"
    )
    private val ABBREV_RE = Regex(
        "(?<![\\u0980-\\u09FF])(${ABBREVS.joinToString("|") { Regex.escape(it.first) }})(?=\\s|\$|[।|,?!])"
    )
    private val DECIMAL_RE = Regex("(${NEG_BOUNDARY}-)?(?<![০-৯0-9])(${DGROUP})\\.(${D}+)(?![০-৯0-9])")
    private val FRACTION_RE = Regex("(${NEG_BOUNDARY}-)?(?<![০-৯0-9])(${D}+)/(${D}+)(?![০-৯0-9])")
    private val TATSAMA_ORD_RE = Regex("(?<![০-৯0-9])(${D}{1,2})(ম|\u09df|র্থ|ষ্ঠ|শ)(?=\\s|\$|[।|,?!])")
    private val TOMO_ORD_RE = Regex("(?<![০-৯0-9])(${D}+)তম(?=\\s|\$|[।|,?!])")
    private val NEG_NUM_RE = Regex("${NEG_BOUNDARY}-(${DGROUP})(?=\\s|\$|[।|,?!)\\]}])")
    private val CARDINAL_RE = Regex("(?<![০-৯0-9])(${DGROUP})(?![০-৯0-9])")

    private val DOTTED_ACRONYM_RE = Regex("\\b(?:[A-Za-z]\\.){2,6}")
    private val LATIN_BN_HYPHEN_RE = Regex("\\b([A-Za-z]{2,})-([\\u0980-\\u09FF]+)")
    private val ALNUM_SPLIT_RE = Regex(
        "(?<![A-Za-z০-৯0-9])([A-Za-z]+)-?([0-9০-৯]+)(?![A-Za-z০-৯0-9])|(?<![A-Za-z০-৯0-9])([0-9০-৯]+)-?([A-Za-z]+)(?![A-Za-z০-৯0-9])"
    )
    private val LATIN_TOKEN_RE = Regex("\\b[A-Za-z]+\\b")
    private val UPPER_ACRONYM_RE = Regex("^[A-Z]{2,6}\$")
    private val WHITESPACE_RE = Regex("[\\s\\u00a0]+")

    fun toAsciiDigits(text: String): String {
        val sb = StringBuilder(text.length)
        for (ch in text) {
            if (ch in '\u09e6'..'\u09ef') sb.append(('0'.code + (ch.code - 0x09e6)).toChar()) else sb.append(ch)
        }
        return sb.toString()
    }

    fun digitsToBangla(text: String): String {
        val ascii = toAsciiDigits(text)
        val out = ArrayList<String>(ascii.length)
        for (ch in ascii) {
            if (ch in '0'..'9') out.add(BN_NUMS_0_99[ch - '0'])
        }
        return out.joinToString(" ")
    }

    fun numberToBangla(n: Long): String {
        if (n < 0L) return "মাইনাস ${numberToBangla(-n)}"
        if (n < 100L) return BN_NUMS_0_99[n.toInt()]
        var rem = n
        val parts = ArrayList<String>(6)
        val scales = arrayOf(
            10_000_000L to "কোটি",
            100_000L to "লক্ষ",
            1_000L to "হাজার",
            100L to "শো"
        )
        for ((unit, name) in scales) {
            if (rem >= unit) {
                val q = rem / unit
                rem %= unit
                if (unit == 100L && q < 10L) {
                    parts.add("${BN_NUMS_0_99[q.toInt()]}শো")
                } else {
                    parts.add("${numberToBangla(q)} $name")
                }
            }
        }
        if (rem > 0L) parts.add(BN_NUMS_0_99[rem.toInt()])
        return parts.joinToString(" ")
    }

    fun ordinalToBangla(n: Int, form: String = "tatsama"): String {
        if (form == "date") return DATE_ORDINALS[n] ?: "${numberToBangla(n.toLong())}শে"
        if (form == "tatsama") {
            TATSAMA_ORDINALS[n]?.let { return it }
        }
        return "${numberToBangla(n.toLong())}তম"
    }

    fun yearToBangla(year: Int, centuryStyle: Boolean = true): String {
        if (centuryStyle && year in 1100..1999) {
            val c = year / 100
            val rem = year % 100
            val head = "${BN_NUMS_0_99[c]}শো"
            return if (rem == 0) head else "$head ${BN_NUMS_0_99[rem]}"
        }
        return numberToBangla(year.toLong())
    }

    fun decimalToBangla(intStr: String, fracStr: String): String {
        val iClean = toAsciiDigits(intStr).replace(",", "")
        val fClean = toAsciiDigits(fracStr)
        val iWord = if (iClean.isNotEmpty()) numberToBangla(iClean.toLong()) else "শূন্য"
        return "$iWord দশমিক ${digitsToBangla(fClean)}"
    }

    fun spellAcronym(token: String): String {
        val parts = ArrayList<String>(token.length)
        for (ch in token) {
            if (ch in 'A'..'Z' || ch in 'a'..'z') {
                parts.add(LATIN_LETTERS[ch.uppercaseChar()] ?: ch.toString())
            }
        }
        return parts.joinToString(" ")
    }

    fun latinToBanglaLts(word: String): String {
        val w = word.lowercase()
        if (w.isEmpty()) return ""
        val sb = StringBuilder()
        var i = 0
        var lastIsCons = false
        while (i < w.length) {
            var matched = false
            for ((dg, bn) in LTS_DIGRAPHS) {
                if (w.startsWith(dg, i)) {
                    if ((dg == "ee" || dg == "oo" || dg == "ea") && lastIsCons) {
                        sb.append(if (dg != "oo") "\u09bf" else "\u09c1")
                        lastIsCons = false
                    } else {
                        sb.append(bn)
                        lastIsCons = dg in LTS_CONS_DIGRAPHS
                    }
                    i += dg.length
                    matched = true
                    break
                }
            }
            if (matched) continue
            val ch = w[i]
            val vowelInd = LTS_VOWEL_IND[ch]
            if (vowelInd != null) {
                if (ch == 'e' && i == w.length - 1 && w.length > 2) {
                    i += 1
                    lastIsCons = false
                    continue
                }
                sb.append(if (lastIsCons) LTS_VOWEL_SIGN[ch] else vowelInd)
                lastIsCons = false
            } else {
                val cons = LTS_CONS[ch]
                if (cons != null) {
                    val cBn = if (ch == 'c' && i + 1 < w.length && w[i + 1] in "eiy") "স" else cons
                    sb.append(cBn)
                    lastIsCons = ch !in setOf('w', 'y', 'x')
                }
            }
            i += 1
        }
        val res = sb.toString()
        return if (res.isNotEmpty()) res else spellAcronym(word)
    }

    fun expandLatinToken(tok: String): String {
        ACRONYMS_WORD[tok]?.let { return it }
        if (UPPER_ACRONYM_RE.matches(tok)) return spellAcronym(tok)
        val low = tok.lowercase()
        CORE_EN_BN_WORDS[low]?.let { return it }
        if (low.endsWith("s") && low.length > 3) {
            CORE_EN_BN_WORDS[low.dropLast(1)]?.let { return "${it}স" }
        }
        if (tok.length == 1) return LATIN_LETTERS[tok[0].uppercaseChar()] ?: tok
        return latinToBanglaLts(tok)
    }

    private fun expandCurrency(sym: String, intPart: String, fracPart: String?, scale: String?): String {
        val (major, minor) = CURRENCIES[sym] ?: return intPart
        if (!scale.isNullOrEmpty()) {
            val num = if (!fracPart.isNullOrEmpty()) {
                decimalToBangla(intPart, fracPart)
            } else {
                numberToBangla(toAsciiDigits(intPart).replace(",", "").toLong())
            }
            return "$num $scale $major"
        }
        val iVal = toAsciiDigits(intPart).replace(",", "").toLong()
        if (fracPart.isNullOrEmpty()) return "${numberToBangla(iVal)} $major"
        val fAscii = toAsciiDigits(fracPart)
        if (fAscii.length <= 2) {
            val fVal = fAscii.padEnd(2, '0').toLong()
            if (fVal == 0L) return "${numberToBangla(iVal)} $major"
            return "${numberToBangla(iVal)} $major ${numberToBangla(fVal)} $minor"
        }
        return "${decimalToBangla(intPart, fracPart)} $major"
    }

    /** Run the full 10-stage deterministic Bengali normalization pipeline (idempotent canonical NFC). */
    fun normalizeText(text: String, options: Options = Options()): String {
        // Stage 1: Unicode NFC, bidi/ZWSP/BOM stripping, nukta recomposition, double danda, rya-phala safe ZWJ
        var out = BanglaPhonology.stage1Unicode(text)

        // Stage 2: Phone numbers
        val phoneSub: (MatchResult) -> CharSequence = { m ->
            val raw = m.value
            val prefix = if (raw.startsWith("+")) "প্লাস " else ""
            prefix + digitsToBangla(raw)
        }
        out = PHONE_BD_RE.replace(out, phoneSub)
        out = PHONE_INTL_RE.replace(out, phoneSub)
        out = PHONE_ZERO_LONG_RE.replace(out, phoneSub)

        // Stage 3: Currency (including unary negative currency like -৳50)
        out = CURR_PREFIX_RE.replace(out) { m ->
            val prefix = if (m.groupValues[1].isNotEmpty()) "মাইনাস " else ""
            prefix + expandCurrency(
                m.groupValues[2],
                m.groupValues[3],
                m.groupValues[4].ifEmpty { null },
                m.groupValues[5].ifEmpty { null }
            )
        }
        out = CURR_POSTFIX_RE.replace(out) { m ->
            val prefix = if (m.groupValues[1].isNotEmpty()) "মাইনাস " else ""
            prefix + expandCurrency(
                m.groupValues[4],
                m.groupValues[2],
                m.groupValues[3].ifEmpty { null },
                null
            )
        }

        // Stage 4: Times, dates, and years
        out = TIME_RE.replace(out) { m ->
            val hh = toAsciiDigits(m.groupValues[1]).toLong()
            val mm = toAsciiDigits(m.groupValues[2]).toLong()
            val parts = ArrayList<String>(4)
            parts.add("${numberToBangla(hh)}টা")
            if (mm > 0L) parts.add(numberToBangla(mm))
            val sec = m.groupValues[3]
            if (sec.isNotEmpty()) {
                val ss = toAsciiDigits(sec).toLong()
                if (ss > 0L) parts.add("${numberToBangla(ss)} সেকেন্ড")
            }
            val ampm = m.groupValues[4]
            if (ampm.isNotEmpty()) parts.add(if (ampm.uppercase() == "AM") "এ এম" else "পি এম")
            parts.joinToString(" ")
        }
        out = DATE_ISO_RE.replace(out) { m ->
            val yyyy = toAsciiDigits(m.groupValues[1]).toInt()
            val mm = toAsciiDigits(m.groupValues[3]).toInt()
            val dd = toAsciiDigits(m.groupValues[4]).toInt()
            if (yyyy !in 1000..2999 || mm !in 1..12 || dd !in 1..31) {
                m.value
            } else {
                "${ordinalToBangla(dd, "date")} ${MONTH_NAMES[mm]} ${yearToBangla(yyyy, options.yearCenturyStyle)}"
            }
        }
        out = DATE_NUM_RE.replace(out) { m ->
            val dd = toAsciiDigits(m.groupValues[1]).toInt()
            val mm = toAsciiDigits(m.groupValues[2]).toInt()
            val yyyy = toAsciiDigits(m.groupValues[3]).toInt()
            if (dd !in 1..31 || mm !in 1..12) {
                m.value
            } else {
                "${ordinalToBangla(dd, "date")} ${MONTH_NAMES[mm]} ${yearToBangla(yyyy, options.yearCenturyStyle)}"
            }
        }
        out = DATE_ORD_RE.replace(out) { m ->
            val dd = toAsciiDigits(m.groupValues[1]).toInt()
            if (dd in 1..31) ordinalToBangla(dd, "date") else m.value
        }
        out = YEAR_AFTER_MONTH_RE.replace(out) { m ->
            val yyyy = toAsciiDigits(m.groupValues[2]).toInt()
            if (yyyy in 1000..2199) "${m.groupValues[1]} ${yearToBangla(yyyy, options.yearCenturyStyle)}" else m.value
        }
        out = YEAR_BEFORE_SAL_RE.replace(out) { m ->
            val yyyy = toAsciiDigits(m.groupValues[1]).toInt()
            if (yyyy in 1000..2199) "${yearToBangla(yyyy, options.yearCenturyStyle)} ${m.groupValues[2]}" else m.value
        }

        // Stage 5: Percentages (including unary negative like -12.5%) & ranges
        out = PCT_RE.replace(out) { m ->
            val prefix = if (m.groupValues[1].isNotEmpty()) "মাইনাস " else ""
            val raw = m.groupValues[2]
            val num = if (raw.contains('.')) {
                val idx = raw.indexOf('.')
                decimalToBangla(raw.substring(0, idx), raw.substring(idx + 1))
            } else {
                numberToBangla(toAsciiDigits(raw).replace(",", "").toLong())
            }
            "$prefix$num শতাংশ"
        }
        out = RANGE_RE.replace(out) { m ->
            val a = toAsciiDigits(m.groupValues[1]).toLongOrNull()
            val b = toAsciiDigits(m.groupValues[2]).toLongOrNull()
            if (a != null && b != null) "${numberToBangla(a)} থেকে ${numberToBangla(b)}" else m.value
        }

        // Stage 6: Units
        out = UNIT_RE.replace(out) { m ->
            val unit = UNIT_MAP[m.groupValues[2]] ?: m.groupValues[2]
            "${m.groupValues[1]} $unit"
        }

        // Stage 7: Abbreviations
        out = ABBREV_RE.replace(out) { m -> ABBREV_MAP[m.groupValues[1]] ?: m.value }

        // Stage 8: Decimals & fractions (including unary negatives like -42.5, -3/4)
        out = DECIMAL_RE.replace(out) { m ->
            val prefix = if (m.groupValues[1].isNotEmpty()) "মাইনাস " else ""
            prefix + decimalToBangla(m.groupValues[2], m.groupValues[3])
        }
        out = FRACTION_RE.replace(out) { m ->
            val prefix = if (m.groupValues[1].isNotEmpty()) "মাইনাস " else ""
            val a = toAsciiDigits(m.groupValues[2]).toLong()
            val b = toAsciiDigits(m.groupValues[3]).toLong()
            "$prefix${numberToBangla(a)} বাই ${numberToBangla(b)}"
        }

        // Stage 9: Tatsama ordinals (2yo/3yo with composed \u09df), tomo ordinals, unary negative cardinals
        out = TATSAMA_ORD_RE.replace(out) { m ->
            val n = toAsciiDigits(m.groupValues[1]).toInt()
            if (n in 1..20) ordinalToBangla(n, "tatsama") else m.value
        }
        out = TOMO_ORD_RE.replace(out) { m ->
            val n = toAsciiDigits(m.groupValues[1]).toLong()
            "${numberToBangla(n)}তম"
        }
        out = NEG_NUM_RE.replace(out) { m ->
            val n = toAsciiDigits(m.groupValues[1]).replace(",", "").toLong()
            "মাইনাস ${numberToBangla(n)}"
        }

        // Stage 10: Optional bilingual Latin expansion
        if (options.expandLatin) {
            out = DOTTED_ACRONYM_RE.replace(out) { m -> spellAcronym(m.value.replace(".", "")) }
            out = LATIN_BN_HYPHEN_RE.replace(out) { m -> "${expandLatinToken(m.groupValues[1])} ${m.groupValues[2]}" }
            out = ALNUM_SPLIT_RE.replace(out) { m ->
                val w1 = m.groupValues[1]
                val n1 = m.groupValues[2]
                if (w1.isNotEmpty() && n1.isNotEmpty()) {
                    val numTxt = toAsciiDigits(n1).toLongOrNull()?.let { numberToBangla(it) } ?: digitsToBangla(n1)
                    "${expandLatinToken(w1)} $numTxt"
                } else {
                    val n2 = m.groupValues[3]
                    val w2 = m.groupValues[4]
                    val numTxt = toAsciiDigits(n2).toLongOrNull()?.let { numberToBangla(it) } ?: digitsToBangla(n2)
                    "$numTxt ${expandLatinToken(w2)}"
                }
            }
            out = LATIN_TOKEN_RE.replace(out) { m -> expandLatinToken(m.value) }
        }

        // Remaining cardinals
        out = CARDINAL_RE.replace(out) { m ->
            val raw = toAsciiDigits(m.groupValues[1])
            val hasComma = raw.contains(',')
            val clean = raw.replace(",", "")
            if (!hasComma && clean.length > 12) {
                digitsToBangla(clean)
            } else {
                clean.toLongOrNull()?.let { numberToBangla(it) } ?: digitsToBangla(clean)
            }
        }

        return BanglaPhonology.canonicalNfc(out)
            .replace(WHITESPACE_RE, " ")
            .trim()
    }
}
