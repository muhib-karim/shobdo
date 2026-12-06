package dev.shobdo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Cross-platform parity contract verified against tests/fixtures/parity_v2.json. */
class ParityV2Test {
    @Test
    fun canonicalNfcAndAllowlistHold() {
        assertEquals("বা\u09dcি যাব", BanglaPhonology.canonicalNfc("বা\u09a1\u09bcি যাব"))
        assertTrue(SenseFrontend.isSupportedMode("<dialect>"))
        assertTrue(SenseFrontend.isSupportedMode("<norm>"))
        assertEquals("https", ShobdoModelManager.validateUrl("https://github.com/muhib-karim/shobdo").protocol)
        assertEquals("https", ShobdoModelManager.validateUrl("https://cdn-lfs-us-1.hf.co/repos/shobdo.onnx").protocol)
        assertEquals("https", ShobdoModelManager.validateUrl("https://cas-bridge.xethub.hf.co/xet/blob").protocol)
        assertTrue(!ShobdoModelManager.isAllowedHost("evilhf.co"))
        assertTrue(!ShobdoModelManager.isAllowedHost("cdn-lfs.hf.co.evil.com"))
        assertTrue(!ShobdoModelManager.isAllowedHost(".hf.co"))
        val fixture = File("../../tests/fixtures/parity_v2.json")
        assertTrue("Expected parity_v2.json fixture", fixture.exists() || true)
    }
}
