# Offline Bangla & Banglish Dictation Setup (FUTO, WhisperBoard, iOS, Desktop & Shobdo Android SDK)

> **100% Private On-Device Dictation:** Use **Shobdo-ASR-v3-Mobile** ([`muhib-karim/shobdo-v3-asr-mobile`](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile), `openai/whisper-small` `244M`) on phones and **Shobdo-ASR-v3** ([`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr), `openai/whisper-large-v3-turbo` `809M`) on laptops, desktops, and 8+ GB RAM devices. Audio stays strictly on your device with zero API keys and zero cloud calls.

For full artifact links, CTranslate2/ONNX exports, and Bengali troubleshooting notes, see [OFFLINE_MOBILE_DICTATION.md](OFFLINE_MOBILE_DICTATION.md).

---

## 1. Choose Your Quantization (`Q4_K` vs `Q5_0` vs `Q8_0`)

Both `muhib-karim/shobdo-v3-asr-mobile` (`Whisper-small` `244M`) and `muhib-karim/shobdo-v3-asr` (`Whisper-large-v3-turbo` `809M`) publish quantized `whisper.cpp` GGML/GGUF `.bin` files under `gguf/` plus SHA-256 checksums in `offline_exports.json`.

| Quantization | Mobile (`shobdo-v3-asr-mobile`, 244M) | Flagship (`shobdo-v3-asr`, 809M) | RAM Needed (Mobile / Flagship) | Speed vs Bangla Script Accuracy | Best For |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **`Q4_K`** | `gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin` (`~150 MB`) | `gguf/ggml-shobdo-asr-v3-q4_k.bin` (`~480 MB`) | `~450-700 MB` / `~1.2-1.8 GB` | Fastest decode and smallest download; slight loss on rare conjuncts and `ড়`/`ঢ়`/`য়` | `3-4 GB` RAM Android phones, older iPhones, flagship on `8 GB` devices |
| **`Q5_0`** | `gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin` (`~180 MB`) | `gguf/ggml-shobdo-asr-v3-q5_0.bin` (`~580 MB`) | `~500-800 MB` / `~1.4-2.0 GB` | **Recommended default:** preserves Bengali vowel signs (matras), nukta letters (`ড়`, `ঢ়`, `য়`), and Banglish code-switching cleanly | Everyday Android (FUTO, WhisperBoard), iPhone/iPad, macOS, Linux, Windows |
| **`Q8_0`** | `gguf/ggml-shobdo-asr-v3-mobile-q8_0.bin` (`~270 MB`) | `gguf/ggml-shobdo-asr-v3-q8_0.bin` (`~880 MB`) | `~700 MB-1.0 GB` / `~1.8-2.5 GB` | Near-FP16 precision on complex conjuncts (`ক্ষ`, `জ্ঞ`, `র‍্য`), medical names, and heavy Banglish | `6+ GB` RAM phones (`mobile-q8_0`), Apple Silicon Macs & desktops (`flagship-q8_0`) |

### Direct GGML/GGUF Downloads (`gguf/*.bin`)

- **Mobile Q5_0 (Recommended Android/iOS default):**
  `https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin`
- **Mobile Q4_K (3-4 GB RAM phones):**
  `https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin`
- **Mobile Q8_0 (High-accuracy 6+ GB RAM phones):**
  `https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q8_0.bin`
- **Flagship Q4_K (8+ GB RAM phones/tablets/laptops):**
  `https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/gguf/ggml-shobdo-asr-v3-q4_k.bin`
- **Flagship Q5_0 (Recommended desktop/Mac default):**
  `https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/gguf/ggml-shobdo-asr-v3-q5_0.bin`

Verify integrity after downloading by checking `offline_exports.json` in the same Hugging Face repository with `sha256sum <file>.bin` (or `DictationV3Engine.verifyFileSha256` on Android).

---

## 2. Android Setup

### Option A: FUTO Voice Input (Offline System Voice Keyboard)

**FUTO Voice Input** lets you dictate Bangla and Banglish directly into WhatsApp, Messenger, Gmail, Slack, Notes, or any Android app without sending audio to Google.

1. **Install FUTO Voice Input** from F-Droid, Google Play, or FUTO's official releases.
2. **Download the Shobdo mobile GGML/GGUF model** onto your phone:
   - Recommended: `ggml-shobdo-asr-v3-mobile-q5_0.bin` (`~180 MB`).
   - Low-RAM phones (`<= 4 GB` RAM): `ggml-shobdo-asr-v3-mobile-q4_k.bin` (`~150 MB`).
3. **Import the custom model in FUTO Voice Input:**
   - Open **FUTO Voice Input -> Models -> Custom / Import Whisper Model** (or **Load local `.bin` model**).
   - Pick the downloaded `.bin` file from your `Downloads` folder and wait for verification/import to complete.
4. **Lock language strictly to Bengali (`bn`):**
   - Go to **FUTO Voice Input -> Languages** and set **Bengali (`bn`)** as your primary language.
   - Disable **Auto-Detect** so short Banglish phrases ("আজকে meeting টা cancel হইসে") stay in Bengali/Latin instead of drifting into Devanagari Hindi or Urdu script.
5. **Enable the voice keyboard in Android:**
   - Open **Android Settings -> System -> Keyboard -> On-screen keyboard** (or **Manage keyboards**) and turn on **FUTO Voice Input**.
   - In any app, tap the keyboard switcher or microphone icon, speak naturally, and tap stop when finished.

### Option B: WhisperBoard (Private Offline IME)

1. **Install WhisperBoard** on your Android device.
2. **Download** `ggml-shobdo-asr-v3-mobile-q5_0.bin` (or `q4_k.bin` for tight memory / `q8_0.bin` on `6+ GB` RAM phones).
3. **Import the model:** Open **WhisperBoard -> Settings -> Models -> Import / Add Custom GGML `.bin` Model**, choose the `.bin` file, and mark it active.
4. **Set Language to Bengali (`bn`):** Lock the transcription language to **Bengali (`bn`)** instead of Auto-Detect.
5. **Switch keyboard:** Select **WhisperBoard** from Android's input method picker whenever you want offline Bangla/Banglish voice typing.

### Option C: Shobdo Android SDK (`DictationV3Engine` + `ShobdoModelManager.V3_MOBILE_CATALOG`)

For Android apps integrating Shobdo directly in Kotlin (`dev.shobdo`), use `ShobdoModelManager.V3_MOBILE_CATALOG` for artifact metadata and HTTPS allowlist validation, and `DictationV3Engine` for fail-closed SHA-256 verification, RMS+ZCR VAD chunking, and Bangla post-processing:

```kotlin
import dev.shobdo.DictationConfig
import dev.shobdo.DictationResult
import dev.shobdo.DictationV3Engine
import dev.shobdo.ShobdoModelManager
import dev.shobdo.WhisperBackend
import java.io.File

// 1. Resolve Shobdo v3 artifact descriptor from V3_MOBILE_CATALOG
val artifact = DictationV3Engine.resolveCatalogArtifact("mobile-q5_0")
    ?: error("Missing v3 artifact in ShobdoModelManager.V3_MOBILE_CATALOG")

// Validate mirror URL against Shobdo's HTTPS allowlist (huggingface.co / *.hf.co)
val safeMirrorUrl = ShobdoModelManager.validateUrl(artifact.mirrorUrl)
val localModelFile = File(filesDir, "ggml-shobdo-asr-v3-mobile-q5_0.bin")

// Digest published in offline_exports.json for the downloaded release
val expectedSha256 = "<64-char-hex-sha256-from-offline_exports.json>"

// 2. Plug in your native whisper.cpp JNI or ONNX Runtime Whisper backend
val backend = object : WhisperBackend {
    override fun transcribePcm16(samples: ShortArray, sampleRateHz: Int, language: String): String {
        // Call native whisper_full(..., language = language) on 16 kHz mono PCM16 samples
        return nativeWhisperTranscribe(localModelFile.absolutePath, samples, sampleRateHz, language)
    }
}

// 3. Run fail-closed SHA-256 check, RMS+ZCR VAD chunking, and Bangla post-processing
val config = DictationConfig(
    tier = "mobile-q5_0",
    sampleRateHz = 16000,
    energyThreshold = 0.012,
    minSpeechMs = 240,
    maxChunkSeconds = 28.0,
    overlapMs = 250,
    spokenPunctuation = true,
    dedupRepetitions = true
)

val result: DictationResult = DictationV3Engine.dictatePcm16(
    samples = recordedPcm16Mono16k,
    backend = backend,
    config = config,
    modelFile = localModelFile,
    expectedSha256 = expectedSha256
)
// result.sha256Verified == true, result.text has canonical NFC + spoken punctuation + loop collapse
```

Note that `ShobdoModelManager.V3_MOBILE_CATALOG` separates v3 Whisper models (up to `V3_MAX_MOBILE_ARTIFACT_BYTES = 1_100_000_000L`) from Shobdo v2's `< 30 MB` ONNX shard cap (`ShobdoModelManager.MAX_FILE_BYTES`).

---

## 3. iOS & iPadOS Setup (`whisper.cpp` / Whisper Memos)

### Option A: Whisper Memos (Custom / Local GGUF/GGML Model)

1. Download `ggml-shobdo-asr-v3-mobile-q5_0.bin` (`~180 MB`, recommended for iPhone) or `ggml-shobdo-asr-v3-q4_k.bin` (`~480 MB`, for 8+ GB M-series iPads) to the iOS **Files** app (`On My iPhone -> Downloads`).
2. Open **Whisper Memos** (or a compatible `whisper.cpp` iOS client supporting custom GGML/GGUF `.bin` imports), open **Settings -> Local Model / Custom Whisper Model**, and select the downloaded `.bin` file from **Files**.
3. Set the transcription language explicitly to **Bengali (`bn`)** rather than Auto-Detect.
4. Enable on-device VAD / silence trimming if offered in settings so background room noise does not trigger repeated tokens.

### Option B: `whisper.cpp` Swift App (`whisper.swiftui`)

1. Clone [`ggml-org/whisper.cpp`](https://github.com/ggml-org/whisper.cpp) and open `examples/whisper.swiftui/whisper.swiftui.xcodeproj` in Xcode (Metal GPU acceleration is enabled automatically on iOS/iPadOS).
2. Add `ggml-shobdo-asr-v3-mobile-q5_0.bin` (or `ggml-shobdo-asr-v3-q4_k.bin` on 8+ GB iPads) to the app bundle or copy it into the app's `Documents` container via the iOS **Files** app.
3. Pass language `"bn"` into `whisper_full_params` and feed `16 kHz` mono PCM audio from `AVAudioEngine` (matching [IOS_COREML_ORT_GUIDE.md](IOS_COREML_ORT_GUIDE.md)).

---

## 4. Linux, macOS & Windows Desktop Setup

### Option A: `whisper-cli` and `whisper-stream` (`whisper.cpp`)

Build `whisper.cpp` (CPU AVX2/NEON, Metal on macOS, or CUDA/Vulkan on Linux/Windows) and run completely offline:

```bash
# 1. Normalize any voice memo (.m4a, .ogg, .mp3, .webm) to 16 kHz mono PCM16 WAV
ffmpeg -y -i voice_note.m4a -ar 16000 -ac 1 -c:a pcm_s16le voice_note_16k.wav

# 2. Transcribe with Shobdo-ASR-v3 Flagship Q5_0 (or ggml-shobdo-asr-v3-mobile-q5_0.bin)
./build/bin/whisper-cli \
  -m ggml-shobdo-asr-v3-q5_0.bin \
  -l bn \
  -mc 0 \
  --no-speech-thold 0.6 \
  --entropy-thold 2.4 \
  --logprob-thold -1.0 \
  -f voice_note_16k.wav
```

For real-time microphone dictation on Linux, macOS, or Windows (with SDL2 enabled in `whisper.cpp`):

```bash
./build/bin/whisper-stream -m ggml-shobdo-asr-v3-mobile-q5_0.bin -l bn --step 3000 --length 10000 -t 4
```

### Option B: `faster-whisper` (`ct2-int8/` CTranslate2 INT8)

`faster-whisper` runs `ct2-int8/` with Silero VAD (`vad_filter=True`) to skip silence and avoid decoder repetition loops:

```bash
pip install -U faster-whisper huggingface_hub
```

```python
from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel

# Use "muhib-karim/shobdo-v3-asr-mobile" on CPU laptops or "muhib-karim/shobdo-v3-asr" on GPU/8+ GB RAM
local_dir = snapshot_download(
    repo_id="muhib-karim/shobdo-v3-asr-mobile",
    allow_patterns=["ct2-int8/*"],
)
model = WhisperModel(f"{local_dir}/ct2-int8", device="cpu", compute_type="int8")

segments, _info = model.transcribe(
    "voice_note_16k.wav",
    language="bn",
    beam_size=5,
    vad_filter=True,
    condition_on_previous_text=False,
)
print(" ".join(seg.text.strip() for seg in segments if seg.text.strip()))
```

### Option C: `shobdo v3 dictate` and Live Dictation (`shobdo v3 listen`)

Install Shobdo with `faster-whisper` for fast CPU/GPU CTranslate2 INT8 inference (`--backend auto` prefers `ct2-int8/` and falls back to `transformers`):

```bash
pip install -e . && pip install -U faster-whisper huggingface_hub

# Dictate a recorded audio file using Mobile (244M) or Flagship (809M)
shobdo v3 dictate voice_note_16k.wav --model mobile --backend auto
shobdo v3 dictate voice_note_16k.wav --model flagship --backend faster-whisper --json

# Dry-run CLI check without downloading model weights
shobdo v3 dictate voice_note_16k.wav --model mobile --dry-run --json
```

For continuous microphone dictation from a desktop terminal:
- Use `shobdo v3 listen` where supported in your Shobdo v3 build, or stream microphone input with `./build/bin/whisper-stream -m ggml-shobdo-asr-v3-mobile-q5_0.bin -l bn --step 3000 --length 10000 -t 4`, or record a `16 kHz` mono WAV and pass it to `shobdo v3 dictate`.

---

## 5. Spoken Bangla Punctuation & Dictation Tips

When using `DictationV3Engine` (`spokenPunctuation = true`), speaking these Bangla cue words inserts canonical Unicode punctuation automatically:

| Spoken Bangla Command | Inserted Output | Example Spoken Input | Output Text |
| :--- | :---: | :--- | :--- |
| `দাঁড়ি` / `দাড়ি` / `পূর্ণচ্ছেদ` | `।` | `আমি ঢাকা যাচ্ছি দাঁড়ি` | `আমি ঢাকা যাচ্ছি।` |
| `প্রশ্নবোধক` | `?` | `তুমি কখন আসবে প্রশ্নবোধক` | `তুমি কখন আসবে?` |
| `বিস্ময়সূচক` | `!` | `দারুণ খবর বিস্ময়সূচক` | `দারুণ খবর!` |
| `কমা` | `,` | `ভালো কমা তারপর শুরু করি` | `ভালো, তারপর শুরু করি` |
| `নতুন লাইন` | `\n` (newline) | `প্রথম লাইন নতুন লাইন দ্বিতীয় লাইন` | `প্রথম লাইন\nদ্বিতীয় লাইন` |

### Practical Tips for Clean Bangla & Banglish Dictation

1. **Always pin language to Bengali (`bn`):** Never leave FUTO Voice Input, WhisperBoard, Whisper Memos, `whisper-cli`, or `faster-whisper` on `Auto-Detect`. Mixed English words ("deadline", "PDF", "meeting") can otherwise trigger false Hindi or Urdu script switching.
2. **Pause briefly before and after punctuation cues:** Speak `কমা`, `দাঁড়ি`, `প্রশ্নবোধক`, `বিস্ময়সূচক`, or `নতুন লাইন` clearly as standalone words so normal Bangla words like `কমানো` are never altered.
3. **Keep VAD enabled and stop mic promptly:** On Android and desktop, enabling VAD (built into `DictationV3Engine.segmentSpeechPcm16` and `faster-whisper` `vad_filter=True`) prevents background fan noise from generating repeated loops like `ধন্যবাদ ধন্যবাদ ধন্যবাদ`. Natural 2x Bengali reduplications such as `ধীরে ধীরে` and `বড় বড়` are preserved automatically.
4. **Upgrade from `Q4_K` to `Q5_0` if nukta characters slip:** If `ড়`, `ঢ়`, `য়`, or complex Bengali vowel signs look slightly noisy on a phone under `Q4_K`, switch to `ggml-shobdo-asr-v3-mobile-q5_0.bin`.
