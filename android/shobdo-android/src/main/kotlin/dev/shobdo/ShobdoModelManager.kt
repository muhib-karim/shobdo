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

    const val V3_ASR_MOBILE_REPO: String = "muhib-karim/shobdo-v3-asr-mobile"
    const val V3_ASR_FLAGSHIP_REPO: String = "muhib-karim/shobdo-v3-asr"
    const val V3_MAX_MOBILE_ARTIFACT_BYTES: Long = 1_100_000_000L

    /**
     * Metadata descriptor for a Shobdo v3 offline ASR artifact (GGML, CTranslate2, or ONNX).
     *
     * Shobdo v2 ONNX edge shards enforce a strict 30 MB cap ([MAX_FILE_BYTES] = 30,000,000 bytes).
     * Whisper-based Shobdo v3 mobile/desktop artifacts exceed v2's 30 MB shard cap and carry
     * their own per-artifact v3 size budget ([maxSizeBytes]) up to [V3_MAX_MOBILE_ARTIFACT_BYTES].
     */
    data class V3OfflineArtifact(
        val id: String,
        val repoId: String,
        val relativePath: String,
        val format: String,
        val quantization: String,
        val baseModel: String,
        val maxSizeBytes: Long,
        val isDirectory: Boolean = false,
        val notes: String = ""
    ) {
        val mirrorUrl: String
            get() {
                val cleanPath = relativePath.trimStart('/')
                return if (isDirectory || cleanPath.endsWith("/")) {
                    val dirPath = cleanPath.trimEnd('/')
                    "https://huggingface.co/$repoId/tree/main/$dirPath"
                } else {
                    "https://huggingface.co/$repoId/resolve/main/$cleanPath"
                }
            }
    }

    /**
     * Catalog of Shobdo v3 offline mobile and desktop ASR export targets under huggingface.co.
     * Note: These Whisper-based artifacts exceed v2's 30 MB [MAX_FILE_BYTES] shard cap and have
     * their own v3 size budget for external runners (FUTO Voice Input, WhisperBoard, whisper.cpp,
     * faster-whisper, and ONNX Runtime).
     */
    val V3_MOBILE_CATALOG: List<V3OfflineArtifact> = listOf(
        V3OfflineArtifact(
            id = "shobdo-asr-v3-mobile-ggml-q5_0",
            repoId = V3_ASR_MOBILE_REPO,
            relativePath = "gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin",
            format = "ggml",
            quantization = "Q5_0",
            baseModel = "openai/whisper-small",
            maxSizeBytes = 250_000_000L,
            notes = "Recommended Android/iOS mobile dictation default (Whisper-small 244M Q5_0 target ~180 MB; exceeds v2 30 MB cap)"
        ),
        V3OfflineArtifact(
            id = "shobdo-asr-v3-mobile-ggml-q4_k",
            repoId = V3_ASR_MOBILE_REPO,
            relativePath = "gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin",
            format = "ggml",
            quantization = "Q4_K",
            baseModel = "openai/whisper-small",
            maxSizeBytes = 220_000_000L,
            notes = "Compact low-RAM mobile dictation GGML (Whisper-small 244M Q4_K target ~150 MB; exceeds v2 30 MB cap)"
        ),
        V3OfflineArtifact(
            id = "shobdo-asr-v3-mobile-ggml-q8_0",
            repoId = V3_ASR_MOBILE_REPO,
            relativePath = "gguf/ggml-shobdo-asr-v3-mobile-q8_0.bin",
            format = "ggml",
            quantization = "Q8_0",
            baseModel = "openai/whisper-small",
            maxSizeBytes = 350_000_000L,
            notes = "High-precision mobile GGML (Whisper-small 244M Q8_0 target ~270 MB; exceeds v2 30 MB cap)"
        ),
        V3OfflineArtifact(
            id = "shobdo-asr-v3-mobile-ct2-int8",
            repoId = V3_ASR_MOBILE_REPO,
            relativePath = "ct2-int8/",
            format = "ctranslate2",
            quantization = "INT8",
            baseModel = "openai/whisper-small",
            maxSizeBytes = 350_000_000L,
            isDirectory = true,
            notes = "CTranslate2 INT8 bundle for faster-whisper desktop dictation (~250 MB target; exceeds v2 30 MB cap)"
        ),
        V3OfflineArtifact(
            id = "shobdo-asr-v3-mobile-onnx-int8",
            repoId = V3_ASR_MOBILE_REPO,
            relativePath = "onnx-int8/",
            format = "onnx",
            quantization = "INT8",
            baseModel = "openai/whisper-small",
            maxSizeBytes = 400_000_000L,
            isDirectory = true,
            notes = "ONNX INT8 encoder/decoder bundle for mobile/desktop ORT (~260-300 MB target; exceeds v2 30 MB cap)"
        ),
        V3OfflineArtifact(
            id = "shobdo-asr-v3-flagship-ggml-q4_k",
            repoId = V3_ASR_FLAGSHIP_REPO,
            relativePath = "gguf/ggml-shobdo-asr-v3-q4_k.bin",
            format = "ggml",
            quantization = "Q4_K",
            baseModel = "openai/whisper-large-v3-turbo",
            maxSizeBytes = 600_000_000L,
            notes = "Flagship Turbo Q4_K GGML for high-RAM phones/macOS/desktop (Whisper-large-v3-turbo 809M target ~480 MB; exceeds v2 30 MB cap)"
        ),
        V3OfflineArtifact(
            id = "shobdo-asr-v3-flagship-ggml-q5_0",
            repoId = V3_ASR_FLAGSHIP_REPO,
            relativePath = "gguf/ggml-shobdo-asr-v3-q5_0.bin",
            format = "ggml",
            quantization = "Q5_0",
            baseModel = "openai/whisper-large-v3-turbo",
            maxSizeBytes = 700_000_000L,
            notes = "Flagship Turbo Q5_0 GGML for macOS/Windows/Linux (Whisper-large-v3-turbo 809M target ~580 MB; exceeds v2 30 MB cap)"
        ),
        V3OfflineArtifact(
            id = "shobdo-asr-v3-flagship-ct2-int8",
            repoId = V3_ASR_FLAGSHIP_REPO,
            relativePath = "ct2-int8/",
            format = "ctranslate2",
            quantization = "INT8",
            baseModel = "openai/whisper-large-v3-turbo",
            maxSizeBytes = 1_100_000_000L,
            isDirectory = true,
            notes = "Flagship Turbo CTranslate2 INT8 bundle for faster-whisper (~820 MB target; exceeds v2 30 MB cap)"
        ),
        V3OfflineArtifact(
            id = "shobdo-asr-v3-flagship-onnx-int8",
            repoId = V3_ASR_FLAGSHIP_REPO,
            relativePath = "onnx-int8/",
            format = "onnx",
            quantization = "INT8",
            baseModel = "openai/whisper-large-v3-turbo",
            maxSizeBytes = 1_100_000_000L,
            isDirectory = true,
            notes = "Flagship Turbo ONNX INT8 bundle (~850-950 MB target; exceeds v2 30 MB cap)"
        )
    )

    fun findV3Artifact(id: String): V3OfflineArtifact? =
        V3_MOBILE_CATALOG.firstOrNull { it.id == id }

    fun v3ArtifactsForRepo(repoId: String): List<V3OfflineArtifact> =
        V3_MOBILE_CATALOG.filter { it.repoId == repoId }
}
