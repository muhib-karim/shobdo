# Offline Bangla & Banglish Dictation Guide (Shobdo v3)

> **100% On-Device Speech-to-Text:** Run **Shobdo-ASR-v3-Mobile** ([`muhib-karim/shobdo-v3-asr-mobile`](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile)) and **Shobdo-ASR-v3** ([`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr)) completely offline on Android, iPhone/iPad, macOS, Windows, and Linux. Zero API keys, zero cloud servers, and zero audio ever leave your device.

---

## 1. Which Model Should You Download?

Shobdo v3 provides two Apache-2.0 Bangla & Banglish ASR checkpoints exported for standard offline dictation apps (`whisper.cpp` GGML `.bin`, CTranslate2 `ct2-int8/`, and ONNX `onnx-int8/`):

| Model Family | Hugging Face Hub Repo | Base Architecture | Best For | License |
| :--- | :--- | :--- | :--- | :---: |
| **Shobdo-ASR-v3-Mobile** | [`muhib-karim/shobdo-v3-asr-mobile`](https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile) | `openai/whisper-small` (`244M`, full fine-tune) | Android phones, iPhones, low-RAM laptops, fast real-time voice keyboards | Apache-2.0 |
| **Shobdo-ASR-v3** (Flagship) | [`muhib-karim/shobdo-v3-asr`](https://huggingface.co/muhib-karim/shobdo-v3-asr) | `openai/whisper-large-v3-turbo` (`809M`, LoRA/merged) | Apple Silicon Macs, Windows/Linux desktops, 8+ GB RAM phones/tablets | Apache-2.0 |

> **v2 Edge vs. v3 Whisper Footprint:** Shobdo v2's `Shobdo Ear v1.4` (`23.31 MB` ONNX INT8) stays strictly under `< 30 MB` per shard for embedded browser WASM and Android ONNX pipelines. Shobdo v3 Whisper GGML/CT2/ONNX exports are larger (`~150 MB` to `~950 MB` target format sizes) and use their own v3 size budget for offline dictation runners.
>
> **Harvested Telemetry Note:** On Wave-3 GPU evaluation (`docs/SHOBDO_V3_ROADMAP.md`), `Shobdo-ASR-v3` (step `710`) reduced held-out WER from `90.23% -> 52.15%` on `FLEURS-bn`, `95.45% -> 51.52%` on `SUBAK.KO` (`bn-BD`), `101.37% -> 64.13%` on `SUBAK 5 dB` noisy telephony, and reached `44.57%` WER (`14.71%` CER) on `CommonVoice-bn`. Export sizes below reflect standard Whisper quantization format specifications for Wave-4 mobile/desktop exports.

### Exact Hugging Face Hub Paths, Target Format Specs & RAM Requirements

| Artifact / Directory | HF Repo | Exact HF Hub Path | Format / Quant | Target Format Size | Runtime RAM Needed |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Mobile Default (Recommended)** | `muhib-karim/shobdo-v3-asr-mobile` | `gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin` | GGML `Q5_0` | `~180 MB` | `~500-800 MB` |
| **Mobile Ultra-Light** | `muhib-karim/shobdo-v3-asr-mobile` | `gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin` | GGML `Q4_K` | `~150 MB` | `~450-700 MB` |
| **Mobile High-Precision** | `muhib-karim/shobdo-v3-asr-mobile` | `gguf/ggml-shobdo-asr-v3-mobile-q8_0.bin` | GGML `Q8_0` | `~270 MB` | `~700 MB-1.0 GB` |
| **Mobile CTranslate2** | `muhib-karim/shobdo-v3-asr-mobile` | `ct2-int8/` | CTranslate2 `INT8` | `~250 MB` | `~600 MB-1.0 GB` |
| **Mobile ONNX INT8** | `muhib-karim/shobdo-v3-asr-mobile` | `onnx-int8/` | ONNX `INT8` | `~260-300 MB` | `~650 MB-1.0 GB` |
| **Flagship Compact** | `muhib-karim/shobdo-v3-asr` | `gguf/ggml-shobdo-asr-v3-q4_k.bin` | GGML `Q4_K` | `~480 MB` | `~1.2-1.8 GB` |
| **Flagship Balanced** | `muhib-karim/shobdo-v3-asr` | `gguf/ggml-shobdo-asr-v3-q5_0.bin` | GGML `Q5_0` | `~580 MB` | `~1.4-2.0 GB` |
| **Flagship High-Precision** | `muhib-karim/shobdo-v3-asr` | `gguf/ggml-shobdo-asr-v3-q8_0.bin` | GGML `Q8_0` | `~880 MB` | `~1.8-2.5 GB` |
| **Flagship CTranslate2** | `muhib-karim/shobdo-v3-asr` | `ct2-int8/` | CTranslate2 `INT8` | `~820 MB` | `~1.5-2.2 GB` |
| **Flagship ONNX INT8** | `muhib-karim/shobdo-v3-asr` | `onnx-int8/` | ONNX `INT8` | `~850-950 MB` | `~1.8-2.5 GB` |

*Storage tip:* Keep at least `2x` the model file size free on internal storage during download and model import.

### Direct Download Links & CLI Fetch

Single-file GGML `.bin` downloads (for FUTO Voice Input, WhisperBoard, MacWhisper, and `whisper.cpp`):

- **Mobile Q5_0 (recommended for phones):**  
  `https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin`
- **Mobile Q4_K (lowest RAM on phones):**  
  `https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin`
- **Flagship Q4_K (8+ GB phones / laptops):**  
  `https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/gguf/ggml-shobdo-asr-v3-q4_k.bin`
- **Flagship Q5_0 (recommended for Mac / desktop):**  
  `https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/gguf/ggml-shobdo-asr-v3-q5_0.bin`

Or download directory bundles (`ct2-int8/`, `onnx-int8/`) using Hugging Face CLI:

```bash
pip install -U huggingface_hub

# Download Mobile CTranslate2 INT8 + ONNX INT8
hf download muhib-karim/shobdo-v3-asr-mobile --include "ct2-int8/*" "onnx-int8/*" --local-dir ./shobdo-v3-mobile

# Download Flagship GGML Q5_0
hf download muhib-karim/shobdo-v3-asr gguf/ggml-shobdo-asr-v3-q5_0.bin --local-dir ./shobdo-v3-flagship
```

---

## 2. Android Setup (100% Offline Voice Keyboard & App SDK)

### Option A: FUTO Voice Input (Recommended Offline Voice Keyboard)

1. Install **FUTO Voice Input** (available on F-Droid, Google Play, or FUTO GitHub releases).
2. Download `gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin` onto your phone (use `gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin` if your phone has `<= 4 GB` RAM).
3. Open **FUTO Voice Input -> Models -> Custom / Import Whisper Model** and select the downloaded `.bin` file from `Downloads`.
4. Open **Languages** inside FUTO Voice Input and set **Bengali (`bn`)** as your primary dictation language. Avoid Auto-Detect so short Banglish words stay in Bengali/Latin cleanly instead of switching to Hindi.
5. Enable **FUTO Voice Input** under Android **Settings -> System -> Keyboard -> On-screen keyboard** (or **Manage keyboards**), then tap the microphone button in WhatsApp, Messenger, Gmail, or Notes.

### Option B: WhisperBoard

1. Install **WhisperBoard** on your Android device.
2. Download `gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin` (or `q4_k.bin`).
3. Inside WhisperBoard, open **Settings -> Models -> Import / Add Custom GGML `.bin` Model** and select the `.bin` file.
4. Set the model language strictly to **Bengali (`bn`)** and switch to WhisperBoard via Android's input method picker whenever you want offline Bangla or Banglish dictation.

### Option C: `whisper.cpp` Android / Termux

- **Native Android APK:** Build `examples/whisper.android` from [`ggml-org/whisper.cpp`](https://github.com/ggml-org/whisper.cpp), copy `ggml-shobdo-asr-v3-mobile-q5_0.bin` into the app's local `models/` directory, and set language to `bn`.
- **Termux CLI (no Android Studio needed):**

```bash
pkg update && pkg install -y git cmake clang ffmpeg
git clone https://github.com/ggml-org/whisper.cpp.git && cd whisper.cpp
cmake -B build && cmake --build build -j$(nproc)

curl -L -o ggml-shobdo-asr-v3-mobile-q5_0.bin \
  "https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin"

./build/bin/whisper-cli -m ggml-shobdo-asr-v3-mobile-q5_0.bin -l bn -mc 0 -f recording.wav
```

### Option D: `shobdo-android` Kotlin SDK (`dev.shobdo.ShobdoModelManager`)

Android developers embedding Shobdo into their own apps should note the strict separation between **v2** and **v3**:

- **v2 ONNX Edge Stack (`VoiceEngine`, `SenseEngine`, `EarEngine`, `ReadEngine`):** `ShobdoModelManager.ensureVerified(...)` enforces `MAX_FILE_BYTES = 30_000_000L` (`< 30 MB` per shard), HTTPS host allowlisting (`huggingface.co`, `*.hf.co`, `github.com`), atomic `.part` writes, and fail-closed 64-hex SHA-256 verification.
- **v3 Offline Catalog (`V3_MOBILE_CATALOG`):** `ShobdoModelManager.kt` exposes `V3OfflineArtifact`, `V3_MOBILE_CATALOG`, `findV3Artifact(id)`, and `v3ArtifactsForRepo(repoId)` pointing to `muhib-karim/shobdo-v3-asr-mobile` and `muhib-karim/shobdo-v3-asr` artifacts. Because Whisper-based v3 files exceed v2's `30 MB` shard cap, each `V3OfflineArtifact` specifies its own v3 `maxSizeBytes` budget (`<= V3_MAX_MOBILE_ARTIFACT_BYTES`) while still validating HTTPS mirror URLs via `ShobdoModelManager.validateUrl(...)` and computing checksums via `ShobdoModelManager.sha256Hex(...)`.

---

## 3. iOS & macOS Setup

### iPhone & iPad: `whisper.cpp` Swift App (`whisper.swiftui`)

1. Clone [`ggml-org/whisper.cpp`](https://github.com/ggml-org/whisper.cpp) and open `examples/whisper.swiftui/whisper.swiftui.xcodeproj` in Xcode (Metal GPU acceleration is enabled automatically on iOS/iPadOS).
2. Download `gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin` (recommended for 4-6 GB RAM iPhones) or `gguf/ggml-shobdo-asr-v3-q4_k.bin` (for M-series iPads with 8+ GB RAM).
3. Add the `.bin` file to the app bundle or import it via the iOS Files container.
4. Pass language `"bn"` in the Whisper context parameters and feed `16 kHz` mono PCM audio (matching the `AVAudioEngine` tap setup in [`docs/IOS_COREML_ORT_GUIDE.md`](IOS_COREML_ORT_GUIDE.md)).

### macOS: MacWhisper / Whisper Transcription (`.bin` GGML Import)

1. Download `gguf/ggml-shobdo-asr-v3-q5_0.bin` (best accuracy on Apple Silicon M1/M2/M3/M4 Macs) or `gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin` (ultra-low memory).
2. Open **MacWhisper** (or **Whisper Transcription**), go to **Manage Models -> Add Local / Custom Model (`.bin`)**, and select your downloaded GGML file.
3. In the model/dictation panel, set **Language** to **Bengali (`bn`)** instead of **Auto-Detect**.
4. Configure a global dictation hotkey in MacWhisper to dictate Bangla and Banglish offline into any macOS editor, browser, or terminal.

---

## 4. Windows & Linux Setup

### Option A: `whisper-cli` (`whisper.cpp`)

Works identically on Linux, macOS, and Windows (`whisper-cli.exe` with CPU AVX2, CUDA, or Vulkan):

```bash
# 1. Convert any audio file (.mp3, .m4a, .ogg, .webm) to 16 kHz mono WAV
ffmpeg -y -i voice_note.m4a -ar 16000 -ac 1 -c:a pcm_s16le voice_note_16k.wav

# 2. Run offline Bangla/Banglish transcription with Shobdo-ASR-v3 (or Mobile)
./whisper-cli \
  -m ggml-shobdo-asr-v3-q5_0.bin \
  -l bn \
  -mc 0 \
  --no-speech-thold 0.6 \
  --entropy-thold 2.4 \
  --logprob-thold -1.0 \
  -f voice_note_16k.wav
```

For live microphone dictation with `whisper.cpp`:

```bash
./whisper-stream -m ggml-shobdo-asr-v3-mobile-q5_0.bin -l bn --step 3000 --length 10000 -t 4
```

### Option B: `faster-whisper` (`ct2-int8/` CTranslate2 INT8)

Fastest Python desktop engine with built-in Silero VAD (`vad_filter=True`) to eliminate silence hallucinations:

```bash
pip install -U faster-whisper huggingface_hub
```

```python
from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel

# Use "muhib-karim/shobdo-v3-asr-mobile" for light laptops or "muhib-karim/shobdo-v3-asr" for flagship accuracy
local_root = snapshot_download(
    repo_id="muhib-karim/shobdo-v3-asr-mobile",
    allow_patterns=["ct2-int8/*"],
)
model = WhisperModel(f"{local_root}/ct2-int8", device="cpu", compute_type="int8")

segments, info = model.transcribe(
    "voice_note_16k.wav",
    language="bn",
    beam_size=5,
    vad_filter=True,
    condition_on_previous_text=False,
)
print("".join(seg.text for seg in segments).strip())
```

### Option C: Shobdo CLI (`shobdo v3 dictate` & `shobdo v3 transcribe`)

Run offline dictation or file transcription directly through the Shobdo CLI (`shobdo v3 dictate` uses `faster-whisper` `ct2-int8/` first in `--backend auto` mode and falls back to `transformers`):

```bash
# Install Shobdo CLI + runtime dependencies (faster-whisper for ct2-int8, or .[train] + peft for transformers)
pip install -e . && pip install -U faster-whisper huggingface_hub

# Dictate an audio file using Shobdo-ASR-v3-Mobile (244M ct2-int8) or Flagship (809M)
shobdo v3 dictate path/to/audio_16k.wav --model mobile --backend auto
shobdo v3 dictate path/to/audio_16k.wav --model flagship --backend faster-whisper

# Or transcribe directly via transformers LoRA/full weights
shobdo v3 transcribe path/to/audio_16k.wav --hf-repo muhib-karim/shobdo-v3-asr-mobile
```

Each exported repository also publishes `offline_exports.json` with SHA-256 digests (`sha256`) and byte sizes so `ShobdoModelManager.sha256Hex(...)` or `sha256sum` can verify downloaded `.bin` / `ct2-int8/model.bin` artifacts offline.

---

## 5. বাংলায় সংক্ষিপ্ত সেটআপ টিপস (Bengali Quick Setup Tips)

১. **সঠিক মডেল বেছে নিন:** সাধারণ অ্যান্ড্রয়েড ফোন বা আইফোনে দ্রুত অফলাইন ভয়েস টাইপিংয়ের জন্য `ggml-shobdo-asr-v3-mobile-q5_0.bin` ব্যবহার করুন। ফোনের RAM `3-4 GB` হলে `ggml-shobdo-asr-v3-mobile-q4_k.bin` বেছে নিন। Mac বা শক্তিশালী কম্পিউটারের জন্য `ggml-shobdo-asr-v3-q5_0.bin` সবচেয়ে ভালো।

২. **অবশ্যই ভাষা `Bengali (bn)` সেট করে রাখুন:** অ্যাপের সেটিংসে কখনোই `Auto-Detect` রাখবেন না। বাংলা এবং বাংলিশ কথার মাঝে ইংরেজি শব্দ থাকলে Auto-Detect ভুল করে হিন্দি বা উর্দু অক্ষরে লিখে ফেলতে পারে।

৩. **পরিষ্কার ভয়েস ইনপুট ও নীরবতা এড়িয়ে চলুন:** মাইক্রোফোন মুখ থেকে আনুমানিক ১৫-২০ সেন্টিমিটার দূরে রাখুন। কথা শেষ হওয়ার সাথে সাথে রেকর্ডিং থামান এবং অ্যাপে **VAD (Voice Activity Detection)** চালু রাখুন, যাতে নীরব অবস্থায় মডেল অপ্রয়োজনীয় পুনরাবৃত্তি না করে।

৪. **বাংলা যুক্তাক্ষর ও `ড়` / `ঢ়` / `য়`:** ফোনে বা ডেস্কটপে `Q5_0` বা `Q8_0` কোয়ান্টাইজেশন ব্যবহার করলে বাংলা মাত্রা, যুক্তাক্ষর এবং `ড়`/`ঢ়`/`য়` ধ্বনি তুলনামূলকভাবে বেশি নির্ভুল থাকে।

---

## 6. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| **Output switches to Hindi (Devanagari) or Urdu** | Language left on `Auto-Detect` for short Banglish or regional dialect utterances | Lock language explicitly to Bengali (`-l bn` in `whisper-cli`, `language="bn"` in `faster-whisper`, **Bengali** in FUTO / WhisperBoard / MacWhisper) |
| **Repeated phrases on silence ("ধন্যবাদ ধন্যবাদ...")** | Whisper decoder hallucinating over empty/noisy audio frames | Enable `vad_filter=True` (or app VAD), set `condition_on_previous_text=False` / `-mc 0`, and set `--no-speech-thold 0.6 --entropy-thold 2.4` |
| **App crashes or freezes while loading model on Android** | Device RAM too tight for `shobdo-v3-asr` (809M) or `q8_0` | Switch to `gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin` (`~180 MB`) or `gguf/ggml-shobdo-asr-v3-mobile-q4_k.bin` (`~150 MB`) |
| **Garbled audio / empty transcript in `whisper-cli`** | Non-16 kHz sample rate, stereo file, or compressed `.m4a`/`.ogg` passed directly | Convert first: `ffmpeg -i in.m4a -ar 16000 -ac 1 -c:a pcm_s16le out_16k.wav` |
| **Frequent spelling errors on mobile `q4_k`** | Aggressive 4-bit quantization on Bengali vowel signs & retroflex flaps | Upgrade to `gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin` or desktop `gguf/ggml-shobdo-asr-v3-q5_0.bin` |
| **Need `< 30 MB` ultra-tiny Android/WASM ASR instead** | Project requires strict `< 30 MB` ONNX shard cap | Use Shobdo v2's `Shobdo Ear v1.4` (`23.31 MB` ONNX INT8 via `EarEngine.kt`) instead of v3 Whisper models |
