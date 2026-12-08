package dev.shobdo

import java.text.Normalizer

/**
 * Deterministic Bengali canonical NFC, Stage-1 Unicode sanitization (bidi/ZWSP/BOM stripping
 * preserving rya-phala), and Phonology v2.0 schema validator (Schema v1=46, v2=67).
 * Mirrors shobdo_norm/rules.py, shobdo_voice/text.py, web/src/phonology.js, and @shobdo/phonology.
 */
object BanglaPhonology {
    const val SCHEMA_V1_VOCAB = 46
    const val SCHEMA_V2_VOCAB = 67

    private const val ZWJ: Char = '\u200d'
    private const val ZWNJ: Char = '\u200c'
    private const val RY_SEQ: String = "র\u200d\u09cdয"
    private const val RY_SENTINEL: String = "\uE000"
    private val INVISIBLE_CONTROL_RE = Regex("[\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]")

    fun canonicalNfc(text: String): String {
        val nfc = Normalizer.normalize(text, Normalizer.Form.NFC)
        if (!nfc.contains('\u09bc')) return nfc
        return nfc
            .replace("\u09a1\u09bc", "\u09dc")
            .replace("\u09a2\u09bc", "\u09dd")
            .replace("\u09af\u09bc", "\u09df")
    }

    /**
     * Stage-1 Unicode sanitization mirroring shobdo_norm/rules.py:_stage1_unicode:
     * strips BOM/ZWSP/bidi controls, recomposes Bengali nuktas, normalizes double danda,
     * and strips stray ZWJ/ZWNJ while preserving Bengali rya-phala.
     */
    fun stage1Unicode(text: String): String {
        var out = canonicalNfc(INVISIBLE_CONTROL_RE.replace(text, ""))
        out = out.replace("।।", "॥").replace("||", "॥")
        if (out.contains(ZWJ) || out.contains(ZWNJ)) {
            out = out
                .replace(RY_SEQ, RY_SENTINEL)
                .replace(ZWJ.toString(), "")
                .replace(ZWNJ.toString(), "")
                .replace(RY_SENTINEL, RY_SEQ)
        }
        return out
    }

    fun validateIds(ids: IntArray, schema: Int = 2) {
        val maxVocab = if (schema == 1) SCHEMA_V1_VOCAB else SCHEMA_V2_VOCAB
        for (i in ids.indices) {
            val v = ids[i]
            require(v in 0 until maxVocab) {
                "Phonology token ID $v at index $i outside schema v$schema [0, $maxVocab)"
            }
        }
    }
}
