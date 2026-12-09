package dev.shobdo

import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * Fail-closed Shobdo ONNX artifact manager for Android / Rambler-Bangla v2.
 * Enforces HTTPS host allowlist (including per-hop redirect validation for *.hf.co),
 * <30 MB edge cap, atomic .part writes, and SHA-256 verification.
 */
object ShobdoModelManager {
    const val MAX_FILE_BYTES: Long = 30_000_000L
    const val MAX_REDIRECTS: Int = 5
    private const val CONNECT_TIMEOUT_MS: Int = 15_000
    private const val READ_TIMEOUT_MS: Int = 60_000
    const val ALLOWED_HOST_SUFFIX: String = ".hf.co"

    val ALLOWED_HOSTS: Set<String> = setOf(
        "huggingface.co",
        "cdn-lfs.hf.co",
        "cdn-lfs-us-1.hf.co",
        "cas-bridge.xethub.hf.co",
        "github.com",
        "objects.githubusercontent.com",
        "raw.githubusercontent.com",
        "release-assets.githubusercontent.com"
    )

    fun isAllowedHost(rawHost: String?): Boolean {
        val host = rawHost?.trim()?.lowercase()?.trimEnd('.') ?: return false
        if (host.isEmpty()) return false
        if (host in ALLOWED_HOSTS) return true
        return host.endsWith(ALLOWED_HOST_SUFFIX) &&
            host.length > ALLOWED_HOST_SUFFIX.length &&
            !host.startsWith(".") &&
            !host.contains("..")
    }

    fun validateUrl(rawUrl: String): URL {
        val url = URL(rawUrl)
        require(url.protocol == "https" && url.userInfo == null && isAllowedHost(url.host)) {
            "Mirror URL rejected by HTTPS allowlist: $rawUrl"
        }
        return url
    }

    private fun openValidatedConnection(initialUrl: URL): HttpURLConnection {
        var currentUrl = validateUrl(initialUrl.toString())
        for (hop in 0..MAX_REDIRECTS) {
            val conn = (currentUrl.openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                requestMethod = "GET"
                setRequestProperty("User-Agent", "shobdo-android/1.0.0")
            }
            val code = try {
                conn.responseCode
            } catch (t: Throwable) {
                conn.disconnect()
                throw t
            }
            if (code == HttpURLConnection.HTTP_MOVED_PERM ||
                code == HttpURLConnection.HTTP_MOVED_TEMP ||
                code == HttpURLConnection.HTTP_SEE_OTHER ||
                code == 307 ||
                code == 308
            ) {
                val location = conn.getHeaderField("Location")
                conn.disconnect()
                require(!location.isNullOrBlank()) {
                    "HTTP $code redirect missing Location header from $currentUrl"
                }
                val nextUrl = URL(currentUrl, location)
                currentUrl = validateUrl(nextUrl.toString())
                continue
            }
            if (code !in 200..299) {
                conn.disconnect()
                throw IllegalStateException("HTTP $code downloading $currentUrl")
            }
            return conn
        }
        throw IllegalStateException("Exceeded maximum redirects ($MAX_REDIRECTS) downloading $initialUrl")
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
        require(filename.isNotBlank() && !filename.contains('/') && !filename.contains('\\') && filename != "." && filename != "..") {
            "Unsafe artifact filename: $filename"
        }
        require(expectedSha256.length == 64 && expectedSha256.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }) {
            "Fail-closed SHA-256 required for $filename"
        }
        val url = validateUrl(mirrorUrl)
        cacheDir.mkdirs()
        val dest = File(cacheDir, filename)
        if (dest.isFile && sha256Hex(dest).equals(expectedSha256, ignoreCase = true)) {
            return dest
        }
        val part = File(cacheDir, "$filename.part")
        try {
            val conn = openValidatedConnection(url)
            try {
                conn.inputStream.use { input ->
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
            } finally {
                conn.disconnect()
            }
            val actual = sha256Hex(part)
            require(actual.equals(expectedSha256, ignoreCase = true)) {
                "SHA-256 mismatch for $filename: expected=$expectedSha256 actual=$actual"
            }
            if (!part.renameTo(dest)) {
                if (dest.exists()) dest.delete()
                check(part.renameTo(dest)) { "Atomic rename failed for $filename" }
            }
            return dest
        } catch (t: Throwable) {
            if (part.exists()) part.delete()
            throw t
        }
    }
}
