package dev.shobdo

/**
 * Shobdo Sense v2 frontend constants (10 unified modes, 197-symbol vocabulary).
 * Matches shobdo_sense/frontend.py and web/src/sense_frontend.js.
 */
object SenseFrontend {
    const val VOCAB_SIZE_V1 = 187
    const val VOCAB_SIZE_V2 = 197
    const val CHAR_FEAT_DIM = 20

    val MODES_V2: List<String> = listOf(
        "<bn>", "<mix>", "<dialect>", "<fix>",
        "<roman>", "<norm>", "<g2p>", "<en>", "<register>", "<punct>"
    )

    fun isSupportedMode(mode: String): Boolean = mode in MODES_V2
}
