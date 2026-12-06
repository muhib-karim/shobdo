package dev.shobdo

import java.text.Normalizer

/**
 * Deterministic Bengali canonical NFC & Phonology v2.0 schema validator (Schema v1=46, v2=67).
 * Mirrors shobdo_voice/text.py and web/src/phonology.js.
 */
object BanglaPhonology {
    const val SCHEMA_V1_VOCAB = 46
    const val SCHEMA_V2_VOCAB = 67

    fun canonicalNfc(text: String): String {
        val nfc = Normalizer.normalize(text, Normalizer.Form.NFC)
        if (!nfc.contains('\u09bc')) return nfc
        return nfc
            .replace("\u09a1\u09bc", "\u09dc")
            .replace("\u09a2\u09bc", "\u09dd")
            .replace("\u09af\u09bc", "\u09df")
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
