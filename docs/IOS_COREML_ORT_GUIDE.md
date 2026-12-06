# Shobdo v1.0 iOS Deployment Guide (CoreML EP + ONNX Runtime)

This guide covers running all four clean-room **Apache-2.0** Shobdo ONNX families (`Voice`, `Sense`, `Ear`, `Read`) offline on iOS 16+ / iPadOS / macOS Catalyst with strict `< 30 MB` per-file bundles and zero network calls at inference time.

## 1. Execution Provider Routing (CoreML EP vs XNNPACK CPU)

| Model Family | Recommended EP on iOS | Memory Budget (Peak RSS) | Notes |
| :--- | :--- | :--- | :--- |
| **Shobdo Voice v2 (Safe-INT8)** | CPU / XNNPACK (`intra_op=2`) | `~45 MB` | Keeps FP32 DSP STFT / harmonic filter ops off ANE quantization drift. |
| **Shobdo Sense v2 (Pure-INT8)** | CPU / XNNPACK (Encoder & KV-Cache Decoder) | `~110 MB` | Dynamic `past_len` KV-cache shapes run fastest on XNNPACK without CoreML shape recompilation stalls. |
| **Shobdo Ear FC22 (Selective INT8)** | CoreML EP (`MLComputeUnits.cpuAndNeuralEngine`) or XNNPACK | `~65 MB` | Fixed `320 ms` (`[1, 32, 80]`) streaming chunks + fixed `[16, 1, 4, 24, 64]` caches avoid shape recompiles. |
| **Shobdo Read (DBNet + SVTR)** | CoreML EP (`512x512` detector) + XNNPACK (`H=48` variable-width rec) | `~55 MB` | Detector uses static `512x512`; recognizer uses dynamic width `<= 640`. |

## 2. Swift Package Manager Setup

Add `onnxruntime-swift-package-manager` (`>= 1.20.1`) in Xcode or `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/microsoft/onnxruntime-swift-package-manager", from: "1.20.1")
]
```

## 3. Fail-Closed Bundle Verification (`rambler_manifest.v2.json`)

1. Bundle or download ONNX files strictly from HTTPS allowlisted mirrors (`github.com`, `huggingface.co`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`).
2. Write downloads to `<file>.part`, verify `CryptoKit.SHA256.hash(data:)` against `rambler_manifest.v2.json` (`< 30 MB` per file), and atomically move via `FileManager.default.replaceItemAt`.
3. Verify `frontend_fingerprint` before opening any `ORTSession`.

## 4. Real-Time Audio with `AVAudioEngine`

- **Shobdo Voice (24 kHz output):** Configure `AVAudioSession.Category.playback`, schedule `AVAudioPCMBuffer` chunks (`24,000 Hz`, mono `Float32`) into an `AVAudioPlayerNode` ring queue for low-latency clause streaming.
- **Shobdo Ear (16 kHz input):** Install an `AVAudioInputNode` tap, resample via a deterministic windowed-sinc FIR filter (matching `shobdo_ear/frontend.py`) to `16,000 Hz`, accumulate `5,120`-sample (`320 ms`) frames, and pass fixed-shape `[1, 32, 80]` log-mel tensors plus carry-over `(cache_k, cache_v, cache_conv)` caches to `ORTSession.run`.
