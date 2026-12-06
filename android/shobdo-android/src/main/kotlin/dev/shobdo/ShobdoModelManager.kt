package dev.shobdo

import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.URL
import java.security.MessageDigest

/**
 * Fail-closed Shobdo ONNX artifact manager for Android / Rambler-Bangla v2.
 * Enforces HTTPS host allowlist, <30 MB edge cap, atomic .part writes, and SHA-256 verification.
 */
object ShobdoModelManager {
    const val MAX_FILE_BYTES: Long = 30_000_000L

    val ALLOWED_HOSTS: Set<String> = setOf(
        "huggingface.co",
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com"
    )

    fun validateUrl(rawUrl: String): URL {
        val url = URL(rawUrl)
        val host = url.host.lowercase()
        require(url.protocol == "https" && host in ALLOWED_HOSTS) {
            "Mirror URL rejected by HTTPS allowlist: $rawUrl"
        }
        return url
    }

    fun sha256Hex(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buf = ByteArray(65_536)
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                digest.update(buf, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    fun ensureVerified(cacheDir: File, filename: String, expectedSha256: String, mirrorUrl: String): File {
        require(expectedSha256.length == 64) { "Fail-closed SHA-256 required for $filename" }
        val url = validateUrl(mirrorUrl)
        cacheDir.mkdirs()
        val dest = File(cacheDir, filename)
        if (dest.isFile && sha256Hex(dest).equals(expectedSha256, ignoreCase = true)) {
            return dest
        }
        val part = File(cacheDir, "$filename.part")
        try {
            url.openStream().use { input ->
                FileOutputStream(part).use { out ->
                    var total = 0L
                    val buf = ByteArray(65_536)
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        total += n
                        require(total < MAX_FILE_BYTES) { "$filename exceeds 30 MB edge cap" }
                        out.write(buf, 0, n)
                    }
                }
            }
            val actual = sha256Hex(part)
            require(actual.equals(expectedSha256, ignoreCase = true)) {
                "SHA-256 mismatch for $filename: expected=$expectedSha256 actual=$actual"
            }
            if (dest.exists()) dest.delete()
            check(part.renameTo(dest)) { "Atomic rename failed for $filename" }
            return dest
        } catch (t: Throwable) {
            if (part.exists()) part.delete()
            throw t
        }
    }
}
