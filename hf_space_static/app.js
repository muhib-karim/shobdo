/**
 * Shobdo v3.5 Bangla Studio -- Standalone Static Hugging Face Space Controller.
 * Fetches live eval_metrics.json (7 repos), baselines_v3.json, and offline_exports.json (2 ASR repos),
 * renders multi-architecture SOTA leaderboard, client-side Bangla Error Anatomy lab,
 * 1-click GGML/GGUF/CT2/ONNX download links + 3-step dictation install guides,
 * 334-brand DGDA Rx plain-Bangla explainer, 24 kHz TTS audition, and Porcha/CLI quickstart.
 * Strict-CSP pure-DOM ESM module. License: Apache-2.0.
 */

export const V3_HF_REPOS = {
  asr_mobile: {
    id: "muhib-karim/shobdo-v3-asr-mobile",
    title: "Shobdo-ASR-v3-Mobile",
    subtitle: "244M Mobile Dictation (Android / iOS / Edge)",
    baseModel: "openai/whisper-small",
    paramsLabel: "244M (139-252 MB GGUF)",
    metricsUrl: "https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/eval_metrics.json",
    offlineExportsUrl: "https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/offline_exports.json",
  },
  asr: {
    id: "muhib-karim/shobdo-v3-asr",
    title: "Shobdo-ASR-v3",
    subtitle: "Flagship Bangla, Banglish & Dialect ASR (Desktop / GPU)",
    baseModel: "openai/whisper-large-v3-turbo",
    paramsLabel: "809M (452-834 MB GGUF)",
    metricsUrl: "https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/eval_metrics.json",
    offlineExportsUrl: "https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/offline_exports.json",
    baselinesUrl: "https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/baselines_v3.json",
  },
  asr_ctc: {
    id: "muhib-karim/shobdo-v3-asr-ctc",
    title: "Shobdo-W2V-BERT-CTC",
    subtitle: "Non-Autoregressive Native Bengali CTC (MIT)",
    baseModel: "facebook/w2v-bert-2.0",
    paramsLabel: "605M CTC (~590 MB)",
    metricsUrl: "https://huggingface.co/muhib-karim/shobdo-v3-asr-ctc/resolve/main/eval_metrics.json",
  },
  asr_qwen: {
    id: "muhib-karim/shobdo-v3-asr-qwen",
    title: "Shobdo-Qwen3-ASR-1.7B",
    subtitle: "Apache-2.0 Native Bengali BPE LoRA ASR",
    baseModel: "Qwen/Qwen3-ASR-1.7B",
    paramsLabel: "1.7B LoRA r=32 (~1.65 GB)",
    metricsUrl: "https://huggingface.co/muhib-karim/shobdo-v3-asr-qwen/resolve/main/eval_metrics.json",
  },
  rescorer: {
    id: "muhib-karim/shobdo-v3-rescorer",
    title: "Shobdo-KenLM-5G",
    subtitle: "Quantized 5-Gram Bengali LM (6M Lines, 180k Vocab)",
    baseModel: "KenLM 5-gram",
    paramsLabel: "153.95 MB KLM",
    metricsUrl: "https://huggingface.co/muhib-karim/shobdo-v3-rescorer/resolve/main/eval_metrics.json",
  },
  doc: {
    id: "muhib-karim/shobdo-v3-doc",
    title: "Shobdo-Doc-v3",
    subtitle: "Bangla Prescription, Porcha & Handwriting VLM",
    baseModel: "Qwen/Qwen3-VL-4B-Instruct",
    paramsLabel: "4B NF4 QLoRA",
    metricsUrl: "https://huggingface.co/muhib-karim/shobdo-v3-doc/resolve/main/eval_metrics.json",
  },
  tts: {
    id: "muhib-karim/shobdo-v3-tts",
    title: "Shobdo-TTS-v3",
    subtitle: "24 kHz Zero-Shot Bangla Voice Cloning",
    baseModel: "Qwen/Qwen3-TTS-12Hz",
    paramsLabel: "0.6B/1.7B 12Hz",
    metricsUrl: "https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/eval_metrics.json",
  },
  baselinesUrl: "https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/baselines_v3.json",
  spaceUrl: "https://huggingface.co/spaces/muhib-karim/shobdo-v3-studio",
};

export const VERIFIED_SOTA_SNAPSHOT = {
  generatedAtUtc: "2026-12-19T08:27:24Z",
  rescorer: {
    order: 5,
    lines_used: 6000000,
    vocab_size: 180000,
    klm_mb: 153.95,
    perplexity: 0.0,
  },
  shobdo: [
    {
      key: "asr",
      label: "Shobdo-ASR-v3 Flagship",
      subtitle: "809M Whisper-large-v3-turbo LoRA r=32 (step 2400 best; step 2544 latest)",
      repoId: "muhib-karim/shobdo-v3-asr",
      group: "shobdo",
      metrics: {
        fleurs_bn_test: { wer_pct: 24.54, cer_pct: 7.63, n: 100 },
        subakko_bd_test: { wer_pct: 21.76, cer_pct: 6.18, n: 100 },
        subakko_noisy_5db: { wer_pct: 37.23, cer_pct: 12.82, n: 100 },
        ben10_dialect_test: { wer_pct: 73.31, cer_pct: 43.78, n: 100 },
        commonvoice_bn_test: { wer_pct: 31.84, cer_pct: 8.26, n: 100 },
      },
    },
    {
      key: "asr_mobile",
      label: "Shobdo-ASR-v3-Mobile",
      subtitle: "244M Whisper-small Full FT (V3-MOB-V6-02 step 7750)",
      repoId: "muhib-karim/shobdo-v3-asr-mobile",
      group: "shobdo",
      metrics: {
        fleurs_bn_test: { wer_pct: 21.19, cer_pct: 6.54, n: 100 },
        subakko_bd_test: { wer_pct: 16.66, cer_pct: 5.14, n: 100 },
        subakko_noisy_5db: { wer_pct: 33.50, cer_pct: 12.93, n: 100 },
        ben10_dialect_test: { wer_pct: 72.77, cer_pct: 45.81, n: 100 },
        commonvoice_bn_test: { wer_pct: 28.60, cer_pct: 7.97, n: 100 },
      },
    },
    {
      key: "asr_ctc",
      label: "Shobdo-W2V-BERT 2.0 CTC",
      subtitle: "605M Native Bengali Character CTC (step 1174, MIT)",
      repoId: "muhib-karim/shobdo-v3-asr-ctc",
      group: "shobdo",
      metrics: {
        fleurs_bn_test: { wer_pct: 30.06, cer_pct: 7.43, n: 100 },
        subakko_bd_test: { wer_pct: 34.32, cer_pct: 9.46, n: 100 },
        subakko_noisy_5db: { wer_pct: 45.56, cer_pct: 15.62, n: 100 },
        ben10_dialect_test: { wer_pct: 83.40, cer_pct: 41.25, n: 100 },
        commonvoice_bn_test: { wer_pct: 33.92, cer_pct: 8.66, n: 100 },
      },
    },
    {
      key: "asr_qwen",
      label: "Shobdo-Qwen3-ASR-1.7B",
      subtitle: "1.7B Native Bengali BPE LoRA r=32 (step 250, Apache-2.0)",
      repoId: "muhib-karim/shobdo-v3-asr-qwen",
      group: "shobdo",
      metrics: {
        fleurs_bn_test: { wer_pct: 31.70, cer_pct: 11.25, n: 100 },
        subakko_bd_test: { wer_pct: 35.55, cer_pct: 12.60, n: 100 },
        subakko_noisy_5db: { wer_pct: 59.58, cer_pct: 28.07, n: 100 },
        ben10_dialect_test: { wer_pct: 92.26, cer_pct: 53.24, n: 100 },
        commonvoice_bn_test: { wer_pct: 35.59, cer_pct: 14.30, n: 100 },
      },
    },
    {
      key: "asr_ensemble",
      label: "Shobdo ROVER Ensemble",
      subtitle: "4-Arch Word-Confusion Vote (Mobile+Turbo+Full+W2V-BERT)",
      repoId: "muhib-karim/shobdo-v3-asr",
      group: "shobdo",
      metrics: {
        fleurs_bn_test: { wer_pct: 28.31, cer_pct: 17.00, n: 100 },
        subakko_bd_test: { wer_pct: 26.85, cer_pct: 9.88, n: 100 },
        subakko_noisy_5db: { wer_pct: 42.19, cer_pct: 17.54, n: 100 },
        ben10_dialect_test: { wer_pct: 73.08, cer_pct: 42.40, n: 100 },
        commonvoice_bn_test: { wer_pct: 35.28, cer_pct: 10.64, n: 100 },
      },
    },
  ],
  external: [
    {
      key: "tugstugi",
      label: "tugstugi Whisper-Medium",
      subtitle: "bengaliAI/tugstugi_bengaliai-asr_whisper-medium (Kaggle 1st)",
      repoId: "bengaliAI/tugstugi_bengaliai-asr_whisper-medium",
      group: "external",
      metrics: {
        fleurs_bn_test: { wer_pct: 16.04, cer_pct: 4.86, n: 100 },
        subakko_bd_test: { wer_pct: 20.94, cer_pct: 9.05, n: 100 },
        subakko_noisy_5db: { wer_pct: 28.77, cer_pct: 12.83, n: 100 },
        ben10_dialect_test: { wer_pct: 80.13, cer_pct: 52.75, n: 100 },
        commonvoice_bn_test: { wer_pct: 10.02, cer_pct: 2.50, n: 100 },
      },
    },
    {
      key: "bangla_asr",
      label: "BanglaASR",
      subtitle: "bangla-speech-processing/BanglaASR (CV-tuned)",
      repoId: "bangla-speech-processing/BanglaASR",
      group: "external",
      metrics: {
        fleurs_bn_test: { wer_pct: 31.70, cer_pct: 10.68, n: 100 },
        subakko_bd_test: { wer_pct: 44.15, cer_pct: 20.35, n: 100 },
        subakko_noisy_5db: { wer_pct: 65.36, cer_pct: 32.84, n: 100 },
        ben10_dialect_test: { wer_pct: 94.00, cer_pct: 67.69, n: 100 },
        commonvoice_bn_test: { wer_pct: 1.98, cer_pct: 0.50, n: 100 },
      },
    },
    {
      key: "whisper_lv3",
      label: "Whisper-large-v3 (Zero-Shot)",
      subtitle: "openai/whisper-large-v3",
      repoId: "openai/whisper-large-v3",
      group: "external",
      metrics: {
        fleurs_bn_test: { wer_pct: 82.26, cer_pct: 31.02, n: 100 },
        subakko_bd_test: { wer_pct: 85.21, cer_pct: 41.20, n: 100 },
        subakko_noisy_5db: { wer_pct: 102.69, cer_pct: 46.11, n: 100 },
        ben10_dialect_test: { wer_pct: 105.75, cer_pct: 71.88, n: 100 },
        commonvoice_bn_test: { wer_pct: 130.38, cer_pct: 56.62, n: 100 },
      },
    },
    {
      key: "whisper_turbo",
      label: "Whisper-large-v3-turbo (Zero-Shot)",
      subtitle: "openai/whisper-large-v3-turbo",
      repoId: "openai/whisper-large-v3-turbo",
      group: "external",
      metrics: {
        fleurs_bn_test: { wer_pct: 91.08, cer_pct: 46.90, n: 100 },
        subakko_bd_test: { wer_pct: 104.37, cer_pct: 53.38, n: 100 },
        subakko_noisy_5db: { wer_pct: 114.88, cer_pct: 72.06, n: 100 },
        ben10_dialect_test: { wer_pct: 119.67, cer_pct: 105.13, n: 100 },
        commonvoice_bn_test: { wer_pct: 105.53, cer_pct: 78.82, n: 100 },
      },
    },
    {
      key: "qwen3_zs",
      label: "Qwen3-ASR-1.7B (Zero-Shot)",
      subtitle: "Qwen/Qwen3-ASR-1.7B",
      repoId: "Qwen/Qwen3-ASR-1.7B",
      group: "external",
      metrics: {
        fleurs_bn_test: { wer_pct: 116.04, cer_pct: 93.01, n: 100 },
        subakko_bd_test: { wer_pct: 115.43, cer_pct: 94.07, n: 100 },
        subakko_noisy_5db: { wer_pct: 123.76, cer_pct: 95.96, n: 100 },
        ben10_dialect_test: { wer_pct: 112.21, cer_pct: 91.46, n: 100 },
        commonvoice_bn_test: { wer_pct: 115.87, cer_pct: 94.75, n: 100 },
      },
    },
    {
      key: "whisper_medium",
      label: "Whisper-medium (Zero-Shot)",
      subtitle: "openai/whisper-medium",
      repoId: "openai/whisper-medium",
      group: "external",
      metrics: {
        fleurs_bn_test: { wer_pct: 120.71, cer_pct: 118.79, n: 100 },
        subakko_bd_test: { wer_pct: 137.87, cer_pct: 116.06, n: 100 },
        subakko_noisy_5db: { wer_pct: 132.82, cer_pct: 118.40, n: 100 },
        ben10_dialect_test: { wer_pct: 131.90, cer_pct: 116.95, n: 100 },
        commonvoice_bn_test: { wer_pct: 141.34, cer_pct: 177.52, n: 100 },
      },
    },
  ],
};

export const ERROR_ANATOMY_PRESETS = {
  dhaka_banglish: {
    label: "Dhaka Banglish",
    hyp: "ভাই উবার ফ\u09c7\u09beন দাও কমা বা\u09a1\u09bcি থেকে গুলশান চ\u09c7\u09d7রাস্তা যাব দা\u09a1\u09bcি মিটিং ক\u09af\u09bcটায় প্রশ্নবোধক নতুন লাইন ঠিক আছে ঠিক আছে ঠিক আছে",
    ref: "ভাই উবার ফোন দাও, বাড়ি থেকে গুলশান চৌরাস্তা যাব। মিটিং কয়টায়?\nঠিক আছে",
  },
  sylheti: {
    label: "Sylheti Dialect",
    hyp: "আমার বা\u09a1\u09bcি ম\u09c7\u09d7লভীবাজার দা\u09a1\u09bcি আপনে কিতা খাইন প্রশ্নবোধক চা খামু চা খামু চা খামু কমা ভালা আছি পূর্ণচ্ছেদ",
    ref: "আমার বাড়ি মৌলভীবাজার। আপনে কিতা খাইন? চা খামু, ভালা আছি।",
  },
  bkash: {
    label: "bKash Fintech",
    hyp: "আপনার বিকাশ অ্যাকাউন্টে ২৫০০ টাকা পাঠানো হ\u09af\u09bcেছে দা\u09a1\u09bcি পিন কাউকে দিবেন না কমা ঠিক আছে ত\u09c7\u09be প্রশ্নবোধক নতুন লাইন ধন্যবাদ ধন্যবাদ ধন্যবাদ দা\u09a1\u09bcি",
    ref: "আপনার বিকাশ অ্যাকাউন্টে ২৫০০ টাকা পাঠানো হয়েছে। পিন কাউকে দিবেন না, ঠিক আছে তো?\nধন্যবাদ।",
  },
  medical_rx: {
    label: "Medical Rx",
    hyp: "নাপা ৫০০ মিলিগ্রাম সকালে ১টি ও রাতে ১টি খা\u0993\u09af\u09bcার পর ৫ দিন দা\u09a1\u09bcি সার্জেল ২০ মিলিগ্রাম খালি পেটে ১৪ দিন কমা আর ক\u09c7\u09beন\u09c7\u09be ওষুধ লাগবে কি প্রশ্নবোধক",
    ref: "নাপা ৫০০ মিলিগ্রাম সকালে ১টি ও রাতে ১টি খাওয়ার পর ৫ দিন। সার্জেল ২০ মিলিগ্রাম খালি পেটে ১৪ দিন, আর কোনো ওষুধ লাগবে কি?",
  },
};

export const ASR_SPLIT_SPECS = [
  { key: "fleurs_bn_test", shortLabel: "fleurs", label: "FLEURS bn_in Test" },
  { key: "subakko_bd_test", shortLabel: "subakko", label: "SUBAK.KO bn-BD Test" },
  { key: "subakko_noisy_5db", shortLabel: "noisy_5db", label: "SUBAK.KO Telephony 5 dB" },
  { key: "ben10_dialect_test", shortLabel: "ben10", label: "Ben-10 Dialect Held-Out" },
  { key: "commonvoice_bn_test", shortLabel: "commonvoice", label: "Common Voice 17 bn" },
];

export const TTS_SHOWCASE_SAMPLES = [
  { idx: 0, file: "sample_00.wav", label: "sample_00 (BD Bangla Intro)", prompt: "আমি বাংলায় কথা বলছি এবং এটি বাংলাদেশের মানুষের জন্য তৈরি কৃত্রিম কণ্ঠস্বর।" },
  { idx: 1, file: "sample_01.wav", label: "sample_01 (Dhaka Weather)", prompt: "আজ ঢাকায় হালকা বৃষ্টি হচ্ছে, তবে বিকেলে আবহাওয়া ভালো থাকবে।" },
  { idx: 2, file: "sample_02.wav", label: "sample_02 (Fintech Safety)", prompt: "আপনার বিকাশ অ্যাকাউন্টের পাসওয়ার্ড কখনো কারও সাথে শেয়ার করবেন না।" },
  { idx: 3, file: "sample_03.wav", label: "sample_03 (Currency & Date)", prompt: "৳১,২৫০ আগামী ২৬শে মার্চের মধ্যে পরিশোধ করতে হবে।" },
  { idx: 4, file: "sample_04.wav", label: "sample_04 (Prescription Readout)", prompt: "1 নম্বর ওষুধ Napa 500mg, সকালে খাবার পর একটি, রাতে খাবার পর একটি করে, ৫ দিন খাবেন।" },
  { idx: 5, file: "sample_05.wav", label: "sample_05 (Regional Dialects)", prompt: "সিলেট ও চট্টগ্রামের আঞ্চলিক উচ্চারণ বুঝতে পারা এখন আরও সহজ হবে।" },
];

/* Real verified e2_s750 round-trip transcripts from results/v3/tts/eval_metrics.json */
export const AUDIO_ARENA_SAMPLES = [
  {
    idx: 0,
    file: "sample_00.wav",
    pillLabel: "BD Intro",
    title: "BD Bangla Intro (sample_00.wav)",
    epochTag: "e2_s750",
    ref: "আমি বাংলায় কথা বলছি এবং এটি বাংলাদেশের মানুষের জন্য তৈরি কৃত্রিম কণ্ঠস্বর",
    whisperHyp: "आमें বাংলায় কথা বলছি এবং এটি বাংলাদেশের মানুষের জন তোইরি ক্রিত্রিম কন্থশ্ষর",
    shobdoHyp: "আমি বাংলায় কথা বলছি এবং এটি বাংলাদেশের মানুষের জন্য তৈরি কৃত্রিম কণ্ঠোস্যর",
  },
  {
    idx: 1,
    file: "sample_01.wav",
    pillLabel: "Dhaka Weather",
    title: "Dhaka Weather (sample_01.wav)",
    epochTag: "e2_s750",
    ref: "আজ ঢাকায় হালকা বৃষ্টি হচ্ছে তবে বিকেলে আবহাওয়া ভালো থাকবে",
    whisperHyp: "आস্ঠাকায় হালকা ব্রিষ্টি হোছে তুবে বিকেলে আব্বহাওয়া বালো থাকবে",
    shobdoHyp: "আজ ঠাকায় হালকা বৃষ্টি হচ্ছে তবে বিকেলে আব্যাহাওয়া ভালো থাকবে",
  },
  {
    idx: 2,
    file: "sample_02.wav",
    pillLabel: "bKash Fintech",
    title: "bKash Fintech Safety (sample_02.wav)",
    epochTag: "e2_s750",
    ref: "আপনার বিকাশ অ্যাকাউন্টের পাসওয়ার্ড কখনো কারও সাথে শেয়ার করবেন না",
    whisperHyp: "आपनार बिकाश একাউন্টের পাস্঵ার্ড কহনো কারো সাথে শেয়েয়ের কর্বেনা",
    shobdoHyp: "আপনার বিকাশ অ্যাকাউন্টের পাসওয়ার্ড কখনো কারোর সাথে শেয়ার করবেন না",
  },
  {
    idx: 5,
    file: "sample_05.wav",
    pillLabel: "Regional Dialects",
    title: "Regional Dialects (sample_05.wav)",
    epochTag: "e2_s750",
    ref: "সিলেট ও চট্টগ্রামের আঞ্চলিক উচ্চারণ বুঝতে পারা এখন আরও সহজ হবে",
    whisperHyp: "सी লেট ও চোট্টো গ্রামের আন্চলেক উচ্চারন বুঝ্যে পারা এখো নারো সহ ছবে",
    shobdoHyp: "সিলেট ও চট্টগ্রামের আঞ্চলিক উচ্চারণ বুঝে পারা এখন আরও সহজ হবে",
  },
];

export const QUICKSTART_MODELS = {
  asr_mobile: {
    repo: "muhib-karim/shobdo-v3-asr-mobile",
    label: "Shobdo-ASR-v3-Mobile (244M)",
    meta: "SUBAK.KO 16.66% (#1) | FLEURS 21.19% | W4 29.19% (#1) | GGUF Q5_0 167.1 MB",
    cliModel: "mobile",
    ggufFile: "gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin",
    ct2Subdir: "ct2-int8",
    task: "asr",
  },
  asr: {
    repo: "muhib-karim/shobdo-v3-asr",
    label: "Shobdo-ASR-v3 Flagship (809M)",
    meta: "SUBAK.KO 21.76% | FLEURS 24.54% | W5 31.44% | GGUF Q5_0 547.4 MB",
    cliModel: "flagship",
    ggufFile: "gguf/ggml-shobdo-asr-v3-q5_0.bin",
    ct2Subdir: "ct2-int8",
    task: "asr",
  },
  asr_ctc: {
    repo: "muhib-karim/shobdo-v3-asr-ctc",
    label: "Shobdo-W2V-BERT-CTC (605M, MIT)",
    meta: "FLEURS 30.06% | Ben-10 CER 41.25% | Native Bengali Character CTC",
    cliModel: "ctc",
    ggufFile: "",
    ct2Subdir: "",
    task: "ctc",
  },
  asr_qwen: {
    repo: "muhib-karim/shobdo-v3-asr-qwen",
    label: "Shobdo-Qwen3-ASR-1.7B (Apache-2.0)",
    meta: "FLEURS 31.70% | SUBAK.KO 35.55% | CV-17 35.59% | LoRA r=32",
    cliModel: "qwen",
    ggufFile: "",
    ct2Subdir: "",
    task: "qwen",
  },
  rescorer: {
    repo: "muhib-karim/shobdo-v3-rescorer",
    label: "Shobdo-KenLM-5G (153.95 MB)",
    meta: "5-gram quantized Bengali LM | 6.0M clean-room lines | 180k vocab",
    cliModel: "rescorer",
    ggufFile: "",
    ct2Subdir: "",
    task: "kenlm",
  },
  doc: {
    repo: "muhib-karim/shobdo-v3-doc",
    label: "Shobdo-Doc-v3 (4B Qwen3-VL)",
    meta: "Rx JSON 100% | Porcha CER 0.25% (F1 0.9453) | 334 DGDA Brands",
    cliModel: "doc",
    ggufFile: "",
    ct2Subdir: "",
    task: "doc",
  },
  tts: {
    repo: "muhib-karim/shobdo-v3-tts",
    label: "Shobdo-TTS-v3 (24 kHz Zero-Shot)",
    meta: "Shobdo-ASR RT-CER 18.14% (e2_s750) | Zero-shot Bangladeshi voice cloning",
    cliModel: "tts",
    ggufFile: "",
    ct2Subdir: "",
    task: "tts",
  },
};

export function buildQuickstartSnippet(modelKey, tabKey = "python") {
  const m = QUICKSTART_MODELS[modelKey] || QUICKSTART_MODELS.asr_mobile;
  if (tabKey === "faster_whisper") {
    if (m.task === "asr") {
      return {
        label: `faster-whisper (${m.label})`,
        code: [
          "from huggingface_hub import snapshot_download",
          "from faster_whisper import WhisperModel",
          "",
          `local_dir = snapshot_download("${m.repo}", allow_patterns=["${m.ct2Subdir}/*"])`,
          `model = WhisperModel(f"{local_dir}/${m.ct2Subdir}", device="cpu", compute_type="int8")`,
          'segments, _ = model.transcribe("call_banglish.wav", language="bn", beam_size=5)',
          'print(" ".join(s.text.strip() for s in segments))',
        ].join("\n"),
      };
    }
    return {
      label: `faster-whisper note (${m.label})`,
      code: [
        `# ${m.repo} is a ${m.task.toUpperCase()} model, not a Whisper CTranslate2 checkpoint.`,
        "# Switch to Mobile 244M or Flagship 809M for faster-whisper CT2-INT8,",
        "# or use the Python / CLI tabs for this repository.",
      ].join("\n"),
    };
  }
  if (tabKey === "openai_api") {
    if (m.task === "tts") {
      return {
        label: "OpenAI-Compatible TTS (/v1/audio/speech)",
        code: [
          "curl -s http://127.0.0.1:8080/v1/audio/speech \\",
          '  -H "Content-Type: application/json" \\',
          '  -d \'{"model":"shobdo-v3-tts","input":"আমি বাংলায় কথা বলছি।","voice":"bd_female"}\' \\',
          "  --output out_24k.wav",
        ].join("\n"),
      };
    }
    if (m.task === "doc") {
      return {
        label: "Local Rx Grounding HTTP (/v3/prescription/explain)",
        code: [
          "curl -X POST http://127.0.0.1:8080/v3/prescription/explain \\",
          '  -H "Content-Type: application/json" \\',
          '  -d \'{"medicines":[{"brand":"Napa","strength":"500mg","dosage":"1+0+1","timing":"খাওয়ার পর","duration":"৫ দিন"}]}\'',
        ].join("\n"),
      };
    }
    return {
      label: `OpenAI-Compatible STT (/v1/audio/transcriptions)`,
      code: [
        "curl -s http://127.0.0.1:8080/v1/audio/transcriptions \\",
        '  -F "file=@call_banglish.wav" \\',
        `  -F "model=${m.repo}" \\`,
        '  -F "language=bn"',
      ].join("\n"),
    };
  }
  if (tabKey === "cli") {
    if (m.task === "asr") {
      return {
        label: `CLI (${m.label})`,
        code: `shobdo v3 dictate call_banglish.wav --model ${m.cliModel} --backend auto --json`,
      };
    }
    if (m.task === "doc") {
      return {
        label: "CLI (Prescription & Porcha)",
        code: [
          'shobdo v3 read-doc khatian_scan.jpg --mode porcha --json',
          'shobdo v3 ground-med "Sergel 20mg" --json',
        ].join("\n"),
      };
    }
    if (m.task === "tts") {
      return {
        label: "CLI (Rx -> 24 kHz Voice)",
        code: 'shobdo v3 read-prescription rx_photo.jpg --ref-audio family_3s.wav --out-wav explain.wav --json',
      };
    }
    return {
      label: `CLI (${m.label})`,
      code: `shobdo v3 transcribe call_banglish.wav --hf-repo ${m.repo} --json`,
    };
  }
  if (tabKey === "gguf") {
    if (m.ggufFile) {
      return {
        label: `1-Line GGUF Q5_0 Download (${m.label})`,
        code: `curl -fL "https://huggingface.co/${m.repo}/resolve/main/${m.ggufFile}" -o "${m.ggufFile.split("/").pop()}"`,
      };
    }
    if (m.task === "kenlm") {
      return {
        label: "1-Line KenLM Binary Download",
        code: `curl -fL "https://huggingface.co/${m.repo}/resolve/main/shobdo_bn_5g.binary" -o shobdo_bn_5g.binary`,
      };
    }
    return {
      label: `1-Line Repo Snapshot (${m.label})`,
      code: `huggingface-cli download ${m.repo} --local-dir ./models/${m.repo.split("/")[1]}`,
    };
  }
  // Default: python
  if (m.task === "doc") {
    return {
      label: `Python (${m.label})`,
      code: [
        "from shobdo_v3 import extract_and_ground_prescription",
        "",
        'res = extract_and_ground_prescription([{"brand": "Napa", "dosage": "1+0+1", "timing": "খাওয়ার পর", "duration": "৫ দিন"}])',
        'print(res["spoken_bangla"])',
      ].join("\n"),
    };
  }
  if (m.task === "tts") {
    return {
      label: `Python (${m.label})`,
      code: [
        "from huggingface_hub import hf_hub_download",
        `wav = hf_hub_download("${m.repo}", "samples/e2_s750/sample_00.wav")`,
        "print(wav)",
      ].join("\n"),
    };
  }
  if (m.task === "kenlm") {
    return {
      label: `Python (${m.label})`,
      code: [
        "import kenlm",
        "from huggingface_hub import hf_hub_download",
        `path = hf_hub_download("${m.repo}", "shobdo_bn_5g.binary")`,
        "lm = kenlm.Model(path)",
        'print(lm.score("আমি বাংলায় কথা বলছি"))',
      ].join("\n"),
    };
  }
  if (m.task === "ctc") {
    return {
      label: `Python (${m.label})`,
      code: [
        "from transformers import pipeline",
        `asr = pipeline("automatic-speech-recognition", model="${m.repo}")`,
        'print(asr("call_banglish.wav")["text"])',
      ].join("\n"),
    };
  }
  return {
    label: `Python (${m.label})`,
    code: [
      "import shobdo_v3",
      `# pip install "shobdo[v3-asr]"  |  repo: ${m.repo}`,
      'res = shobdo_v3.OfflineDictationPipeline(model_tier="' + m.cliModel + '").transcribe("call_banglish.wav")',
      'print(res["text"])',
    ].join("\n"),
  };
}

export const DICTATION_GUIDES = {
  futo: {
    title: "Android: FUTO Voice Input (100% Offline Keyboard Dictation)",
    summary: "Recommended: Shobdo-ASR-v3-Mobile GGML Q5_0 (gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin) or Q4_K for <=4 GB RAM phones.",
    steps: [
      {
        title: "Download GGML / GGUF Model",
        body: "Tap the 1-click GGML Q5_0 (or Q4_K) download button under Shobdo-ASR-v3-Mobile above and save the .bin file to your phone's Downloads folder.",
      },
      {
        title: "Import into FUTO Voice Input",
        body: "Open FUTO Voice Input -> Models -> Custom / Import Whisper Model, then select the downloaded .bin file from Downloads.",
      },
      {
        title: "Lock Language to Bengali (bn)",
        body: "Set Primary Language to Bengali (bn) (avoid Auto-Detect so Banglish stays accurate), enable FUTO Voice Input in Android Keyboard Settings, and tap the mic key.",
      },
    ],
    cmdLabel: "FUTO Voice Input Recommended Direct GGML Q5_0 URL",
    cmd: "https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin",
  },
  whisperboard: {
    title: "Android: WhisperBoard (Private Offline IME Keyboard)",
    summary: "Recommended: Shobdo-ASR-v3-Mobile GGML Q5_0 (or Q8_0 on 6+ GB RAM devices) for crisp Bengali & Banglish typing.",
    steps: [
      {
        title: "Save Mobile GGML Weights",
        body: "Download Shobdo-ASR-v3-Mobile GGML Q5_0 (or Q8_0) from the 1-click export list above.",
      },
      {
        title: "Load Local Model in WhisperBoard",
        body: "Open WhisperBoard -> Settings -> Models -> Import / Add Custom GGML .bin Model, select the downloaded file, and verify it is active.",
      },
      {
        title: "Enable Bengali Input Method",
        body: "Set the model language strictly to Bengali (bn), enable WhisperBoard in Android Languages & Input, and press the mic key to dictate offline.",
      },
    ],
    cmdLabel: "WhisperBoard Recommended Direct GGML Q5_0 URL",
    cmd: "https://huggingface.co/muhib-karim/shobdo-v3-asr-mobile/resolve/main/gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin",
  },
  macwhisper: {
    title: "iOS / MacWhisper (Apple Silicon Mac, iPhone & iPad)",
    summary: "Use Shobdo-ASR-v3 (gguf/ggml-shobdo-asr-v3-q5_0.bin) on Mac, or Shobdo-ASR-v3-Mobile on iPhone/iPad.",
    steps: [
      {
        title: "Download Apple-Ready GGML File",
        body: "Click GGML Q5_0 or Q8_0 under Shobdo-ASR-v3 (Mac) or Shobdo-ASR-v3-Mobile (iPhone/iPad) to download the quantized .bin file.",
      },
      {
        title: "Import Custom GGML in App",
        body: "In MacWhisper (Manage Models -> Add Local / Custom Model .bin) or iOS Whisper apps, select the downloaded Shobdo GGML file.",
      },
      {
        title: "Set Language to Bengali (bn)",
        body: "Set Transcription Language to Bengali (bn) instead of Auto-Detect, then dictate live or drop voice notes for local transcription.",
      },
    ],
    cmdLabel: "MacWhisper Flagship Direct GGML Q5_0 URL",
    cmd: "https://huggingface.co/muhib-karim/shobdo-v3-asr/resolve/main/gguf/ggml-shobdo-asr-v3-q5_0.bin",
  },
  cli: {
    title: "Desktop CLI: shobdo v3 dictate (faster-whisper / transformers)",
    summary: "Run offline Bangla & Banglish dictation on CPU or GPU using Shobdo-ASR-v3-Mobile (ct2-int8) or Flagship.",
    steps: [
      {
        title: "Install Shobdo CLI & Runtime",
        body: "Install Shobdo with faster-whisper (or transformers) locally, or download the ct2-int8 / onnx-int8 bundle from the links above.",
      },
      {
        title: "Choose Flagship or Mobile Tier",
        body: "Use --model mobile for lightweight 244M CTranslate2 INT8 CPU speed, or --model flagship for Whisper-large-v3-turbo accuracy.",
      },
      {
        title: "Run Offline Dictation",
        body: "Run shobdo v3 dictate <audio.wav> --model mobile --backend faster-whisper --json in your terminal for local Unicode Bangla output.",
      },
    ],
    cmdLabel: "shobdo v3 dictate CLI Command",
    cmd: "shobdo v3 dictate call_banglish.wav --model mobile --backend faster-whisper --json",
  },
};

const EXPECTED_EXPORT_SPECS = [
  { format: "GGUF / GGML", quant: "Q4_K", target: "FUTO Voice Input / WhisperBoard (smallest)" },
  { format: "GGUF / GGML", quant: "Q5_0", target: "FUTO / WhisperBoard / MacWhisper (balanced)" },
  { format: "GGUF / GGML", quant: "Q8_0", target: "MacWhisper / Desktop / High-RAM Mobile" },
  { format: "CTranslate2", quant: "INT8", target: "faster-whisper / shobdo v3 dictate" },
  { format: "ONNX", quant: "INT8", target: "ONNX Runtime Edge / Android / Desktop" },
];

export const OFFLINE_MATRIX_SLOTS = [
  { slot: "gguf_q4_k", format: "GGUF / GGML", quant: "q4_k", target: "Android FUTO / WhisperBoard (<=4 GB RAM)" },
  { slot: "gguf_q5_0", format: "GGUF / GGML", quant: "q5_0", target: "Android FUTO / WhisperBoard / MacWhisper" },
  { slot: "gguf_q8_0", format: "GGUF / GGML", quant: "q8_0", target: "High-RAM Mobile / Apple Silicon Mac" },
  { slot: "ct2_int8", format: "CTranslate2", quant: "int8", target: "faster-whisper / shobdo v3 dictate" },
  { slot: "onnx_int8", format: "ONNX", quant: "int8", target: "ONNX Runtime Edge / Mobile" },
];

export const DICTATION_PLAYGROUND_PRESETS = [
  {
    label: "Spoken Punctuation",
    text: "হ্যালো কমা আমি বাংলায় কথা বলছি দাঁড়ি নতুন লাইন আপনি কেমন আছেন প্রশ্নবোধক নতুন লাইন সব ঠিক আছে পূর্ণচ্ছেদ",
  },
  {
    label: "Repetition Loop Rescue",
    text: "আজ ঢাকায় হালকা বৃষ্টি হচ্ছে আজ ঢাকায় হালকা বৃষ্টি হচ্ছে আজ ঢাকায় হালকা বৃষ্টি হচ্ছে দাঁড়ি ধন্যবাদ ধন্যবাদ ধন্যবাদ দাঁড়ি",
  },
  {
    label: "NFD + Mixed Dictation",
    text: "আমা\u09b0 ব\u09be\u09a1\u09bc\u09bf ঢ\u09beক\u09be\u09af\u09bc দ\u09be\u09a1\u09bc\u09bf নতুন লাইন দাম কম কমা কথা ধীরে ধীরে বলুন প্রশ্নবোধক",
  },
];

export const BD_MEDICINES = [
  { brand: "Napa", generic: "Paracetamol", strength: "500mg", form: "Tab" },
  { brand: "Napa Extra", generic: "Paracetamol + Caffeine", strength: "500mg+65mg", form: "Tab" },
  { brand: "Napa Extend", generic: "Paracetamol SR", strength: "665mg", form: "Tab" },
  { brand: "Napa Syrup", generic: "Paracetamol", strength: "120mg/5ml", form: "Syrup" },
  { brand: "Ace", generic: "Paracetamol", strength: "500mg", form: "Tab" },
  { brand: "Ace Plus", generic: "Paracetamol + Caffeine", strength: "500mg+65mg", form: "Tab" },
  { brand: "Renova", generic: "Paracetamol", strength: "500mg", form: "Tab" },
  { brand: "Tamen", generic: "Paracetamol", strength: "500mg", form: "Tab" },
  { brand: "Sergel", generic: "Esomeprazole", strength: "20mg", form: "Cap" },
  { brand: "Sergel", generic: "Esomeprazole", strength: "40mg", form: "Cap" },
  { brand: "Maxpro", generic: "Esomeprazole", strength: "20mg", form: "Tab" },
  { brand: "Maxpro", generic: "Esomeprazole", strength: "40mg", form: "Tab" },
  { brand: "Nexum", generic: "Esomeprazole", strength: "20mg", form: "Cap" },
  { brand: "Esoral", generic: "Esomeprazole", strength: "20mg", form: "Cap" },
  { brand: "Seclo", generic: "Omeprazole", strength: "20mg", form: "Cap" },
  { brand: "Losectil", generic: "Omeprazole", strength: "20mg", form: "Cap" },
  { brand: "Pantonix", generic: "Pantoprazole", strength: "20mg", form: "Tab" },
  { brand: "Pantonix", generic: "Pantoprazole", strength: "40mg", form: "Tab" },
  { brand: "Finix", generic: "Rabeprazole", strength: "20mg", form: "Tab" },
  { brand: "Xeldrin", generic: "Dexlansoprazole", strength: "30mg", form: "Cap" },
  { brand: "Entacyd Plus", generic: "Al-OH + Mg-OH + Simethicone", strength: "200ml", form: "Susp" },
  { brand: "Gavisol", generic: "Sodium Alginate + Bicarbonate", strength: "200ml", form: "Susp" },
  { brand: "Monas", generic: "Montelukast", strength: "10mg", form: "Tab" },
  { brand: "Montair", generic: "Montelukast", strength: "10mg", form: "Tab" },
  { brand: "M-Kast", generic: "Montelukast", strength: "10mg", form: "Tab" },
  { brand: "Fexo", generic: "Fexofenadine", strength: "120mg", form: "Tab" },
  { brand: "Fexo", generic: "Fexofenadine", strength: "180mg", form: "Tab" },
  { brand: "Alatrol", generic: "Cetirizine", strength: "10mg", form: "Tab" },
  { brand: "Histacin", generic: "Chlorpheniramine", strength: "4mg", form: "Tab" },
  { brand: "Deslor", generic: "Desloratadine", strength: "5mg", form: "Tab" },
  { brand: "Rupada", generic: "Rupatadine", strength: "10mg", form: "Tab" },
  { brand: "Deflux", generic: "Domperidone", strength: "10mg", form: "Tab" },
  { brand: "Omidon", generic: "Domperidone", strength: "10mg", form: "Tab" },
  { brand: "Motigut", generic: "Domperidone", strength: "10mg", form: "Tab" },
  { brand: "Azith", generic: "Azithromycin", strength: "500mg", form: "Tab" },
  { brand: "Zimax", generic: "Azithromycin", strength: "500mg", form: "Tab" },
  { brand: "Azithromycin", generic: "Azithromycin", strength: "500mg", form: "Tab" },
  { brand: "Fimoxyl", generic: "Amoxicillin", strength: "500mg", form: "Cap" },
  { brand: "Moxaclav", generic: "Amoxicillin + Clavulanic Acid", strength: "625mg", form: "Tab" },
  { brand: "Ciprocin", generic: "Ciprofloxacin", strength: "500mg", form: "Tab" },
  { brand: "Cef-3", generic: "Cefixime", strength: "200mg", form: "Cap" },
  { brand: "Zinnat", generic: "Cefuroxime", strength: "500mg", form: "Tab" },
  { brand: "Flagyl", generic: "Metronidazole", strength: "400mg", form: "Tab" },
  { brand: "Amodis", generic: "Metronidazole", strength: "400mg", form: "Tab" },
  { brand: "Bactrim DS", generic: "Sulfamethoxazole + Trimethoprim", strength: "800/160mg", form: "Tab" },
  { brand: "Amdocal", generic: "Amlodipine", strength: "5mg", form: "Tab" },
  { brand: "Bizoran", generic: "Amlodipine + Olmesartan", strength: "5/20mg", form: "Tab" },
  { brand: "Osartil", generic: "Losartan Potassium", strength: "50mg", form: "Tab" },
  { brand: "Losardil", generic: "Losartan Potassium", strength: "50mg", form: "Tab" },
  { brand: "Concor", generic: "Bisoprolol", strength: "2.5mg", form: "Tab" },
  { brand: "Comet", generic: "Metformin", strength: "500mg", form: "Tab" },
  { brand: "Comet XR", generic: "Metformin XR", strength: "500mg", form: "Tab" },
  { brand: "Linatab", generic: "Linagliptin", strength: "5mg", form: "Tab" },
  { brand: "Empa", generic: "Empagliflozin", strength: "10mg", form: "Tab" },
  { brand: "Atorva", generic: "Atorvastatin", strength: "10mg", form: "Tab" },
  { brand: "Ecosprin", generic: "Aspirin", strength: "75mg", form: "Tab" },
  { brand: "Clopid", generic: "Clopidogrel", strength: "75mg", form: "Tab" },
  { brand: "Tufnil", generic: "Tolfenamic Acid", strength: "200mg", form: "Tab" },
  { brand: "Tofen", generic: "Ketotifen", strength: "1mg", form: "Tab" },
  { brand: "Brodil", generic: "Salbutamol", strength: "4mg", form: "Tab" },
  { brand: "Doxiva", generic: "Doxofylline", strength: "200mg", form: "Tab" },
  { brand: "Adryl", generic: "Diphenhydramine", strength: "100ml", form: "Syrup" },
  { brand: "Tuska", generic: "Guaifenesin + Dextromethorphan", strength: "100ml", form: "Syrup" },
  { brand: "Orsaline-N", generic: "ORS", strength: "Sachet", form: "Powder" },
  { brand: "Ceevit", generic: "Ascorbic Acid", strength: "250mg", form: "Tab" },
  { brand: "Neuro-B", generic: "Vitamin B1+B6+B12", strength: "100+200+200", form: "Tab" },
  { brand: "Neobion", generic: "Vitamin B1+B6+B12", strength: "100+200+200", form: "Tab" },
  { brand: "Coralcal-D", generic: "Calcium + Vitamin D3", strength: "500mg+200IU", form: "Tab" },
  { brand: "Calbo-D", generic: "Calcium + Vitamin D3", strength: "500mg+200IU", form: "Tab" },
  { brand: "D-Rise", generic: "Cholecalciferol", strength: "20000IU", form: "Cap" },
  { brand: "Filwel Gold", generic: "Multivitamin + Minerals", strength: "Standard", form: "Tab" },
  { brand: "Bextram Gold", generic: "Multivitamin + Minerals", strength: "Standard", form: "Tab" },
  { brand: "Xinc", generic: "Zinc Sulfate", strength: "20mg", form: "Tab" },
  { brand: "Folic Acid", generic: "Folic Acid", strength: "5mg", form: "Tab" },
  { brand: "Rivotril", generic: "Clonazepam", strength: "0.5mg", form: "Tab" },
  { brand: "Bactrocin", generic: "Mupirocin", strength: "2%", form: "Ointment" },
  { brand: "Sermion", generic: "Nicergoline", strength: "10mg", form: "Tab" },
  { brand: "Uromax", generic: "Tamsulosin", strength: "0.4mg", form: "Cap" },
  { brand: "Algin", generic: "Tiemonium Methylsulfate", strength: "50mg", form: "Tab" },
  { brand: "Visceralgin", generic: "Tiemonium Methylsulfate", strength: "50mg", form: "Tab" },
  { brand: "Hysomide", generic: "Hyoscine Butylbromide", strength: "10mg", form: "Tab" },
  { brand: "Rolac", generic: "Ketorolac", strength: "10mg", form: "Tab" },
  { brand: "Naprosyn", generic: "Naproxen", strength: "500mg", form: "Tab" },
  { brand: "Acelon", generic: "Aceclofenac", strength: "100mg", form: "Tab" },
  { brand: "Flexi", generic: "Aceclofenac", strength: "100mg", form: "Tab" },
  { brand: "Clofenac", generic: "Diclofenac Sodium", strength: "50mg", form: "Tab" },
  { brand: "Maxbon", generic: "Calcium + Vitamin D3", strength: "500mg", form: "Tab" },
  { brand: "Camlodin", generic: "Amlodipine", strength: "5mg", form: "Tab" },
  { brand: "Amlopin", generic: "Amlodipine", strength: "5mg", form: "Tab" },
  { brand: "Amdocal Plus", generic: "Amlodipine + Atenolol", strength: "5mg+50mg", form: "Tab" },
  { brand: "Bizoran", generic: "Amlodipine + Olmesartan", strength: "5/40mg", form: "Tab" },
  { brand: "Osartil", generic: "Losartan Potassium", strength: "25mg", form: "Tab" },
  { brand: "Osartil", generic: "Losartan Potassium", strength: "100mg", form: "Tab" },
  { brand: "Osartil Plus", generic: "Losartan + Hydrochlorothiazide", strength: "50/12.5mg", form: "Tab" },
  { brand: "Olmesan", generic: "Olmesartan", strength: "20mg", form: "Tab" },
  { brand: "Olmesan Plus", generic: "Olmesartan + Hydrochlorothiazide", strength: "20/12.5mg", form: "Tab" },
  { brand: "Telma", generic: "Telmisartan", strength: "40mg", form: "Tab" },
  { brand: "Telma", generic: "Telmisartan", strength: "80mg", form: "Tab" },
  { brand: "Telsartan", generic: "Telmisartan", strength: "40mg", form: "Tab" },
  { brand: "Camlosart", generic: "Amlodipine + Valsartan", strength: "5/80mg", form: "Tab" },
  { brand: "Diovan", generic: "Valsartan", strength: "80mg", form: "Tab" },
  { brand: "Concor", generic: "Bisoprolol", strength: "5mg", form: "Tab" },
  { brand: "Bislol", generic: "Bisoprolol", strength: "2.5mg", form: "Tab" },
  { brand: "Bislol", generic: "Bisoprolol", strength: "5mg", form: "Tab" },
  { brand: "Tenormin", generic: "Atenolol", strength: "50mg", form: "Tab" },
  { brand: "Indever", generic: "Propranolol", strength: "10mg", form: "Tab" },
  { brand: "Indever", generic: "Propranolol", strength: "40mg", form: "Tab" },
  { brand: "Carvista", generic: "Carvedilol", strength: "6.25mg", form: "Tab" },
  { brand: "Nebita", generic: "Nebivolol", strength: "5mg", form: "Tab" },
  { brand: "Ramoril", generic: "Ramipril", strength: "2.5mg", form: "Tab" },
  { brand: "Ramoril", generic: "Ramipril", strength: "5mg", form: "Tab" },
  { brand: "Rosuva", generic: "Rosuvastatin", strength: "10mg", form: "Tab" },
  { brand: "Rovast", generic: "Rosuvastatin", strength: "10mg", form: "Tab" },
  { brand: "Atorva", generic: "Atorvastatin", strength: "20mg", form: "Tab" },
  { brand: "Tiginor", generic: "Atorvastatin", strength: "10mg", form: "Tab" },
  { brand: "Anclog", generic: "Clopidogrel", strength: "75mg", form: "Tab" },
  { brand: "Ecosprin", generic: "Aspirin", strength: "150mg", form: "Tab" },
  { brand: "Carva", generic: "Aspirin", strength: "75mg", form: "Tab" },
  { brand: "Lasix", generic: "Furosemide", strength: "40mg", form: "Tab" },
  { brand: "Fusid", generic: "Furosemide", strength: "40mg", form: "Tab" },
  { brand: "Frulac", generic: "Furosemide + Spironolactone", strength: "20/50mg", form: "Tab" },
  { brand: "Edemid", generic: "Spironolactone", strength: "25mg", form: "Tab" },
  { brand: "Nitrocard SR", generic: "Nitroglycerin", strength: "2.6mg", form: "Tab" },
  { brand: "Nitromint", generic: "Nitroglycerin", strength: "0.4mg/spray", form: "Spray" },
  { brand: "Vastarel MR", generic: "Trimetazidine", strength: "35mg", form: "Tab" },
  { brand: "Metacard MR", generic: "Trimetazidine", strength: "35mg", form: "Tab" },
  { brand: "Centoxin", generic: "Digoxin", strength: "0.25mg", form: "Tab" },
  { brand: "Comet", generic: "Metformin", strength: "850mg", form: "Tab" },
  { brand: "Glucophage", generic: "Metformin", strength: "500mg", form: "Tab" },
  { brand: "Diamicron MR", generic: "Gliclazide", strength: "30mg", form: "Tab" },
  { brand: "Diamicron MR", generic: "Gliclazide", strength: "60mg", form: "Tab" },
  { brand: "Consucon", generic: "Gliclazide", strength: "80mg", form: "Tab" },
  { brand: "Amaryl", generic: "Glimepiride", strength: "1mg", form: "Tab" },
  { brand: "Amaryl", generic: "Glimepiride", strength: "2mg", form: "Tab" },
  { brand: "Secrin", generic: "Glimepiride", strength: "2mg", form: "Tab" },
  { brand: "Januvia", generic: "Sitagliptin", strength: "100mg", form: "Tab" },
  { brand: "Janumet", generic: "Sitagliptin + Metformin", strength: "50/500mg", form: "Tab" },
  { brand: "Silinor", generic: "Sitagliptin", strength: "100mg", form: "Tab" },
  { brand: "Silinor M", generic: "Sitagliptin + Metformin", strength: "50/500mg", form: "Tab" },
  { brand: "Linatab M", generic: "Linagliptin + Metformin", strength: "2.5/500mg", form: "Tab" },
  { brand: "Lino", generic: "Linagliptin", strength: "5mg", form: "Tab" },
  { brand: "Galvus", generic: "Vildagliptin", strength: "50mg", form: "Tab" },
  { brand: "Galvus Met", generic: "Vildagliptin + Metformin", strength: "50/500mg", form: "Tab" },
  { brand: "Viglip", generic: "Vildagliptin", strength: "50mg", form: "Tab" },
  { brand: "Jardiance", generic: "Empagliflozin", strength: "10mg", form: "Tab" },
  { brand: "Empa", generic: "Empagliflozin", strength: "25mg", form: "Tab" },
  { brand: "Empa M", generic: "Empagliflozin + Metformin", strength: "5/500mg", form: "Tab" },
  { brand: "Forxiga", generic: "Dapagliflozin", strength: "10mg", form: "Tab" },
  { brand: "Dapazin", generic: "Dapagliflozin", strength: "10mg", form: "Tab" },
  { brand: "Mixtard 30", generic: "Human Insulin 30/70", strength: "100IU/ml", form: "Inj" },
  { brand: "Lantus", generic: "Insulin Glargine", strength: "100IU/ml", form: "Inj" },
  { brand: "NovoRapid", generic: "Insulin Aspart", strength: "100IU/ml", form: "Inj" },
  { brand: "Pioglit", generic: "Pioglitazone", strength: "15mg", form: "Tab" },
  { brand: "Thyrox", generic: "Levothyroxine", strength: "25mcg", form: "Tab" },
  { brand: "Thyrox", generic: "Levothyroxine", strength: "50mcg", form: "Tab" },
  { brand: "Thyrox", generic: "Levothyroxine", strength: "100mcg", form: "Tab" },
  { brand: "Neo-Mercazole", generic: "Carbimazole", strength: "5mg", form: "Tab" },
  { brand: "Nexum", generic: "Esomeprazole", strength: "40mg", form: "Cap" },
  { brand: "Esoral", generic: "Esomeprazole", strength: "40mg", form: "Cap" },
  { brand: "Seclo", generic: "Omeprazole", strength: "40mg", form: "Cap" },
  { brand: "Losectil", generic: "Omeprazole", strength: "40mg", form: "Cap" },
  { brand: "Finix", generic: "Rabeprazole", strength: "10mg", form: "Tab" },
  { brand: "Acifix", generic: "Rabeprazole", strength: "20mg", form: "Tab" },
  { brand: "Xeldrin", generic: "Dexlansoprazole", strength: "60mg", form: "Cap" },
  { brand: "Vono", generic: "Vonoprazan", strength: "20mg", form: "Tab" },
  { brand: "Famotack", generic: "Famotidine", strength: "20mg", form: "Tab" },
  { brand: "Emistat", generic: "Ondansetron", strength: "8mg", form: "Tab" },
  { brand: "Osetron", generic: "Ondansetron", strength: "4mg", form: "Tab" },
  { brand: "Emeren", generic: "Ondansetron", strength: "8mg", form: "Tab" },
  { brand: "Flacol", generic: "Simethicone", strength: "40mg", form: "Tab" },
  { brand: "Meverine", generic: "Mebeverine", strength: "135mg", form: "Tab" },
  { brand: "Avolac", generic: "Lactulose", strength: "200ml", form: "Syrup" },
  { brand: "Duphalac", generic: "Lactulose", strength: "200ml", form: "Syrup" },
  { brand: "Dulcolax", generic: "Bisacodyl", strength: "5mg", form: "Tab" },
  { brand: "Imotil", generic: "Loperamide", strength: "2mg", form: "Cap" },
  { brand: "Ursol", generic: "Ursodeoxycholic Acid", strength: "300mg", form: "Tab" },
  { brand: "Rifax", generic: "Rifaximin", strength: "550mg", form: "Tab" },
  { brand: "Don-A", generic: "Domperidone", strength: "10mg", form: "Tab" },
  { brand: "Tridosil", generic: "Azithromycin", strength: "500mg", form: "Tab" },
  { brand: "Zimax Susp", generic: "Azithromycin", strength: "200mg/5ml", form: "Susp" },
  { brand: "Cef-3", generic: "Cefixime", strength: "400mg", form: "Cap" },
  { brand: "Cef-3 DS", generic: "Cefixime", strength: "100mg/5ml", form: "Susp" },
  { brand: "Denvar", generic: "Cefixime", strength: "200mg", form: "Cap" },
  { brand: "Zinnat", generic: "Cefuroxime", strength: "250mg", form: "Tab" },
  { brand: "Kilbac", generic: "Cefuroxime", strength: "500mg", form: "Tab" },
  { brand: "Kilbac Plus", generic: "Cefuroxime + Clavulanic Acid", strength: "500mg", form: "Tab" },
  { brand: "Cefotil", generic: "Cefuroxime", strength: "500mg", form: "Tab" },
  { brand: "Cefotil Plus", generic: "Cefuroxime + Clavulanic Acid", strength: "500mg", form: "Tab" },
  { brand: "Vanprox", generic: "Cefpodoxime", strength: "200mg", form: "Tab" },
  { brand: "Lebac", generic: "Cephradine", strength: "500mg", form: "Cap" },
  { brand: "Oricef", generic: "Ceftriaxone", strength: "1g", form: "Inj" },
  { brand: "Ceftron", generic: "Ceftriaxone", strength: "1g", form: "Inj" },
  { brand: "Moxacil", generic: "Amoxicillin", strength: "500mg", form: "Cap" },
  { brand: "Moxaclav", generic: "Amoxicillin + Clavulanic Acid", strength: "1g", form: "Tab" },
  { brand: "Fluclox", generic: "Flucloxacillin", strength: "500mg", form: "Cap" },
  { brand: "Ciprocin", generic: "Ciprofloxacin", strength: "250mg", form: "Tab" },
  { brand: "Neoflox", generic: "Ciprofloxacin", strength: "500mg", form: "Tab" },
  { brand: "Levoxin", generic: "Levofloxacin", strength: "500mg", form: "Tab" },
  { brand: "Levoking", generic: "Levofloxacin", strength: "500mg", form: "Tab" },
  { brand: "Optimox", generic: "Moxifloxacin", strength: "400mg", form: "Tab" },
  { brand: "Doxicap", generic: "Doxycycline", strength: "100mg", form: "Cap" },
  { brand: "Klaricid", generic: "Clarithromycin", strength: "500mg", form: "Tab" },
  { brand: "Flugal", generic: "Fluconazole", strength: "150mg", form: "Cap" },
  { brand: "Flugal", generic: "Fluconazole", strength: "50mg", form: "Cap" },
  { brand: "Omastin", generic: "Fluconazole", strength: "150mg", form: "Cap" },
  { brand: "Virux", generic: "Acyclovir", strength: "400mg", form: "Tab" },
  { brand: "Zox", generic: "Nitazoxanide", strength: "500mg", form: "Tab" },
  { brand: "Almex", generic: "Albendazole", strength: "400mg", form: "Tab" },
  { brand: "Monas", generic: "Montelukast", strength: "4mg", form: "Tab" },
  { brand: "Monas", generic: "Montelukast", strength: "5mg", form: "Tab" },
  { brand: "Provair", generic: "Montelukast", strength: "10mg", form: "Tab" },
  { brand: "Fexo", generic: "Fexofenadine", strength: "60mg", form: "Tab" },
  { brand: "Fenadin", generic: "Fexofenadine", strength: "120mg", form: "Tab" },
  { brand: "Neolor", generic: "Desloratadine", strength: "5mg", form: "Tab" },
  { brand: "Rupa", generic: "Rupatadine", strength: "10mg", form: "Tab" },
  { brand: "Ebatin", generic: "Ebastine", strength: "10mg", form: "Tab" },
  { brand: "Bilastin", generic: "Bilastine", strength: "20mg", form: "Tab" },
  { brand: "Alcet", generic: "Levocetirizine", strength: "5mg", form: "Tab" },
  { brand: "Sultolin", generic: "Salbutamol", strength: "100mcg", form: "Inhaler" },
  { brand: "Azmasol", generic: "Salbutamol", strength: "100mcg", form: "Inhaler" },
  { brand: "Windel Plus", generic: "Salbutamol + Ipratropium", strength: "2.5mg+0.5mg", form: "NebSol" },
  { brand: "Budicort", generic: "Budesonide", strength: "200mcg", form: "Inhaler" },
  { brand: "Seretide", generic: "Salmeterol + Fluticasone", strength: "25/250mcg", form: "Inhaler" },
  { brand: "Budeform", generic: "Budesonide + Formoterol", strength: "200/6mcg", form: "Inhaler" },
  { brand: "Flixonase", generic: "Fluticasone Propionate", strength: "50mcg", form: "NasalSpray" },
  { brand: "Doxiva", generic: "Doxofylline", strength: "400mg", form: "Tab" },
  { brand: "Ambrox", generic: "Ambroxol", strength: "30mg", form: "Tab" },
  { brand: "Mucospel", generic: "Bromhexine", strength: "8mg", form: "Tab" },
  { brand: "Oradexon", generic: "Dexamethasone", strength: "0.5mg", form: "Tab" },
  { brand: "Cortan", generic: "Prednisolone", strength: "5mg", form: "Tab" },
  { brand: "Napa Drop", generic: "Paracetamol", strength: "80mg/ml", form: "Drop" },
  { brand: "Ace Syrup", generic: "Paracetamol", strength: "120mg/5ml", form: "Syrup" },
  { brand: "Ace Drop", generic: "Paracetamol", strength: "80mg/ml", form: "Drop" },
  { brand: "Baby Zinc", generic: "Zinc Sulfate", strength: "10mg/5ml", form: "Syrup" },
  { brand: "Zis", generic: "Zinc Sulfate", strength: "20mg/5ml", form: "Syrup" },
  { brand: "Alatrol Syrup", generic: "Cetirizine", strength: "5mg/5ml", form: "Syrup" },
  { brand: "Deslor Syrup", generic: "Desloratadine", strength: "2.5mg/5ml", form: "Syrup" },
  { brand: "Brodil Syrup", generic: "Salbutamol", strength: "2mg/5ml", form: "Syrup" },
  { brand: "Tofen Syrup", generic: "Ketotifen", strength: "1mg/5ml", form: "Syrup" },
  { brand: "Moxacil Susp", generic: "Amoxicillin", strength: "125mg/5ml", form: "Susp" },
  { brand: "Moxaclav Susp", generic: "Amoxicillin + Clavulanic Acid", strength: "156mg/5ml", form: "Susp" },
  { brand: "Zinnat Susp", generic: "Cefuroxime", strength: "125mg/5ml", form: "Susp" },
  { brand: "Nystat Drop", generic: "Nystatin", strength: "100000IU/ml", form: "Drop" },
  { brand: "Pedicon", generic: "Simethicone", strength: "67mg/ml", form: "Drop" },
  { brand: "Fexo Susp", generic: "Fexofenadine", strength: "30mg/5ml", form: "Susp" },
  { brand: "Ambrox Syrup", generic: "Ambroxol", strength: "15mg/5ml", form: "Syrup" },
  { brand: "Fucidin", generic: "Fusidic Acid", strength: "2%", form: "Cream" },
  { brand: "Betnovate-N", generic: "Betamethasone + Neomycin", strength: "0.1%+0.5%", form: "Cream" },
  { brand: "Dermovate", generic: "Clobetasol Propionate", strength: "0.05%", form: "Cream" },
  { brand: "Pevisone", generic: "Econazole + Triamcinolone", strength: "1%+0.1%", form: "Cream" },
  { brand: "Fungidal HC", generic: "Miconazole + Hydrocortisone", strength: "2%+1%", form: "Cream" },
  { brand: "Clotrim", generic: "Clotrimazole", strength: "1%", form: "Cream" },
  { brand: "Nizoder", generic: "Ketoconazole", strength: "2%", form: "Shampoo" },
  { brand: "Scabex", generic: "Permethrin", strength: "5%", form: "Cream" },
  { brand: "Tacrol", generic: "Tacrolimus", strength: "0.1%", form: "Ointment" },
  { brand: "Adapen", generic: "Adapalene", strength: "0.1%", form: "Gel" },
  { brand: "Clindex", generic: "Clindamycin", strength: "1%", form: "Gel" },
  { brand: "Burnsil", generic: "Silver Sulfadiazine", strength: "1%", form: "Cream" },
  { brand: "Rivotril", generic: "Clonazepam", strength: "2mg", form: "Tab" },
  { brand: "Epitra", generic: "Clonazepam", strength: "0.5mg", form: "Tab" },
  { brand: "Pase", generic: "Clonazepam", strength: "0.5mg", form: "Tab" },
  { brand: "Sedil", generic: "Diazepam", strength: "5mg", form: "Tab" },
  { brand: "Laxyl", generic: "Bromazepam", strength: "3mg", form: "Tab" },
  { brand: "Alprox", generic: "Alprazolam", strength: "0.5mg", form: "Tab" },
  { brand: "Loravan", generic: "Lorazepam", strength: "1mg", form: "Tab" },
  { brand: "Feliz", generic: "Escitalopram", strength: "10mg", form: "Tab" },
  { brand: "Seralin", generic: "Sertraline", strength: "50mg", form: "Tab" },
  { brand: "Tryptin", generic: "Amitriptyline", strength: "10mg", form: "Tab" },
  { brand: "Tryptin", generic: "Amitriptyline", strength: "25mg", form: "Tab" },
  { brand: "Pregaba", generic: "Pregabalin", strength: "75mg", form: "Cap" },
  { brand: "Gabapen", generic: "Gabapentin", strength: "300mg", form: "Cap" },
  { brand: "Levitam", generic: "Levetiracetam", strength: "500mg", form: "Tab" },
  { brand: "Valex CR", generic: "Sodium Valproate", strength: "500mg", form: "Tab" },
  { brand: "Tegretol", generic: "Carbamazepine", strength: "200mg", form: "Tab" },
  { brand: "Flunazin", generic: "Flunarizine", strength: "5mg", form: "Tab" },
  { brand: "Vertin", generic: "Betahistine", strength: "16mg", form: "Tab" },
  { brand: "Stugeron", generic: "Cinnarizine", strength: "25mg", form: "Tab" },
  { brand: "Somazina", generic: "Citicoline", strength: "500mg", form: "Tab" },
  { brand: "Antazol", generic: "Xylometazoline", strength: "0.1%", form: "NasalDrop" },
  { brand: "Afrin", generic: "Oxymetazoline", strength: "0.05%", form: "NasalSpray" },
  { brand: "Nasamist", generic: "Sodium Chloride", strength: "0.9%", form: "NasalSpray" },
  { brand: "Moxiquin", generic: "Moxifloxacin", strength: "0.5%", form: "EyeDrop" },
  { brand: "Vigamox", generic: "Moxifloxacin", strength: "0.5%", form: "EyeDrop" },
  { brand: "Tobrex", generic: "Tobramycin", strength: "0.3%", form: "EyeDrop" },
  { brand: "Tobradex", generic: "Tobramycin + Dexamethasone", strength: "0.3%+0.1%", form: "EyeDrop" },
  { brand: "Refresh Tears", generic: "Carboxymethylcellulose", strength: "0.5%", form: "EyeDrop" },
  { brand: "Olopat", generic: "Olopatadine", strength: "0.1%", form: "EyeDrop" },
  { brand: "Timol", generic: "Timolol", strength: "0.5%", form: "EyeDrop" },
  { brand: "Candibiotic", generic: "Chloramphenicol + Beclomethasone + Clotrimazole", strength: "5ml", form: "EarDrop" },
  { brand: "Naprosyn Plus", generic: "Naproxen + Esomeprazole", strength: "500/20mg", form: "Tab" },
  { brand: "Naxen", generic: "Naproxen", strength: "500mg", form: "Tab" },
  { brand: "Etorix", generic: "Etoricoxib", strength: "60mg", form: "Tab" },
  { brand: "Etorix", generic: "Etoricoxib", strength: "90mg", form: "Tab" },
  { brand: "Etorix", generic: "Etoricoxib", strength: "120mg", form: "Tab" },
  { brand: "Inflam", generic: "Ibuprofen", strength: "400mg", form: "Tab" },
  { brand: "Anadol", generic: "Tramadol", strength: "50mg", form: "Cap" },
  { brand: "Myolax", generic: "Tolperisone", strength: "50mg", form: "Tab" },
  { brand: "Sirdalud", generic: "Tizanidine", strength: "2mg", form: "Tab" },
  { brand: "Baclof", generic: "Baclofen", strength: "10mg", form: "Tab" },
  { brand: "Eperison", generic: "Eperisone", strength: "50mg", form: "Tab" },
  { brand: "Febux", generic: "Febuxostat", strength: "40mg", form: "Tab" },
  { brand: "Zyloric", generic: "Allopurinol", strength: "100mg", form: "Tab" },
  { brand: "Cartilax", generic: "Glucosamine + Chondroitin", strength: "750+600mg", form: "Tab" },
  { brand: "Tamsulin", generic: "Tamsulosin", strength: "0.4mg", form: "Cap" },
  { brand: "Avodart", generic: "Dutasteride", strength: "0.5mg", form: "Cap" },
  { brand: "Finas", generic: "Finasteride", strength: "5mg", form: "Tab" },
  { brand: "Xatral", generic: "Alfuzosin", strength: "10mg", form: "Tab" },
  { brand: "Betmiga", generic: "Mirabegron", strength: "50mg", form: "Tab" },
  { brand: "Vesicare", generic: "Solifenacin", strength: "5mg", form: "Tab" },
  { brand: "Citralka", generic: "Disodium Hydrogen Citrate", strength: "1.4g/5ml", form: "Syrup" },
  { brand: "Ketosteril", generic: "Ketoanalogues of Amino Acids", strength: "Standard", form: "Tab" },
  { brand: "Silden", generic: "Sildenafil", strength: "50mg", form: "Tab" },
  { brand: "Tada", generic: "Tadalafil", strength: "20mg", form: "Tab" },
  { brand: "Irofol", generic: "Iron + Folic Acid", strength: "150mg+0.5mg", form: "Cap" },
  { brand: "Fefol-CI", generic: "Carbonyl Iron + Folic Acid + Zinc", strength: "Standard", form: "Cap" },
  { brand: "IFAD", generic: "Iron + Folic Acid + Zinc", strength: "Standard", form: "Cap" },
  { brand: "Xamic", generic: "Tranexamic Acid", strength: "500mg", form: "Tab" },
  { brand: "Normens", generic: "Norethisterone", strength: "5mg", form: "Tab" },
  { brand: "Duphaston", generic: "Dydrogesterone", strength: "10mg", form: "Tab" },
  { brand: "Microgest", generic: "Progesterone", strength: "200mg", form: "Cap" },
  { brand: "Letrol", generic: "Letrozole", strength: "2.5mg", form: "Tab" },
  { brand: "Cytomis", generic: "Misoprostol", strength: "200mcg", form: "Tab" },
  { brand: "D-Rise", generic: "Cholecalciferol", strength: "40000IU", form: "Cap" },
  { brand: "Osteo-D", generic: "Calcium + Vitamin D3", strength: "500mg+200IU", form: "Tab" },
  { brand: "Coralcal-DX", generic: "Calcium + Vitamin D3", strength: "600mg+400IU", form: "Tab" },
  { brand: "Calbo-D Forte", generic: "Calcium + Vitamin D3", strength: "500mg+400IU", form: "Tab" },
  { brand: "Bicozin", generic: "Vitamin B-Complex + Zinc", strength: "200ml", form: "Syrup" },
  { brand: "B-50 Forte", generic: "Vitamin B-Complex", strength: "Standard", form: "Tab" },
  { brand: "Becozinc", generic: "Vitamin B-Complex + Zinc", strength: "Standard", form: "Cap" },
  { brand: "Aristovit-X", generic: "Multivitamin + Zinc", strength: "Standard", form: "Tab" },
  { brand: "E-Cap", generic: "Vitamin E", strength: "400IU", form: "Cap" },
  { brand: "Methycobal", generic: "Mecobalamin", strength: "500mcg", form: "Tab" },
  { brand: "Folison", generic: "Folic Acid", strength: "5mg", form: "Tab" },
  { brand: "Eskim", generic: "Omega-3 Fatty Acid", strength: "1000mg", form: "Cap" },
];

export const DEFAULT_RX_ITEMS = [
  { brand: "Napa", dosage: "1+0+1", timing: "খাওয়ার পর", duration: "৫ দিন" },
  { brand: "Sergel", dosage: "1+0+0", timing: "খাওয়ার আগে", duration: "১৪ দিন" },
];

export const PORCHA_PRESETS = [
  {
    label: "Savar, Dhaka (Khatian 1245)",
    meta: "জেলা: ঢাকা | উপজেলা: সাভার | মৌজা: বিরুলিয়া | জে.এল. নং: ১৪২ | খতিয়ান নং: ১২৪৫",
    headers: ["দাগ নং", "জমির শ্রেণি", "অংশ", "পরিমাণ (শতাংশ)", "মালিক বা দখলদারের নাম ও ঠিকানা"],
    rows: [
      ["৫১২", "নাল", "০.৫০০", "৩৪.৫০", "মোঃ আব্দুল হামিদ (পিতা: মৃত জব্বার আলী)"],
      ["৫১৪", "ভিটি", "০.৫০০", "১২.২৫", "হালিমা খাতুন (স্বামী: মোঃ রফিকুল ইসলাম)"],
      ["৫১৮", "বাড়ি", "১.০০০", "১৮.০০", "সাইফুল ইসলাম (পিতা: আব্দুর রহমান)"],
    ],
  },
  {
    label: "Beanibazar, Sylhet (Khatian 832)",
    meta: "জেলা: সিলেট | উপজেলা: বিয়ানীবাজার | মৌজা: মাথিউরা | জে.এল. নং: ০৮৭ | খতিয়ান নং: ৮৩২",
    headers: ["দাগ নং", "জমির শ্রেণি", "অংশ", "পরিমাণ (শতাংশ)", "মালিক বা দখলদারের নাম ও ঠিকানা"],
    rows: [
      ["১০৪১", "বোরো", "০.২৫০", "২২.৪০", "কামরুজ্জামান মিয়া (পিতা: হাবিবুর রহমান)"],
      ["১০৪৫", "পুকুর", "০.৫০০", "০৯.১৫", "মর্জিনা বেগম (পিতা: সিরাজুল হক)"],
    ],
  },
  {
    label: "Daudkandi, Cumilla (Khatian 304)",
    meta: "জেলা: কুমিল্লা | উপজেলা: দাউদকান্দি | মৌজা: গৌরীপুর | জে.এল. নং: ০৫৫ | খতিয়ান নং: ৩০৪",
    headers: ["দাগ নং", "জমির শ্রেণি", "অংশ", "পরিমাণ (শতাংশ)", "মালিক বা দখলদারের নাম ও ঠিকানা"],
    rows: [
      ["৭২০", "চারা", "১.০০০", "৪১.০০", "আনোয়ার হোসেন (পিতা: শামসুল আলম)"],
      ["৭২৫", "বাগান", "০.১২৫", "১৫.৭৫", "সাইফুল ইসলাম (পিতা: আব্দুর রহমান)"],
    ],
  },
];

/* Pure-DOM Helpers */
function makeEl(tag, className = "", text = null, attrs = null) {
  const n = document.createElement(tag);
  if (className) n.className = className;
  if (text !== null && text !== undefined) n.textContent = String(text);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== undefined && v !== null) n.setAttribute(k, String(v));
    }
  }
  return n;
}

function makeStatCard(valText, valCls, labelText) {
  const card = makeEl("div", "ar-stat-card");
  card.append(
    makeEl("div", valCls ? `ar-stat-value ${valCls}` : "ar-stat-value", valText),
    makeEl("div", "ar-stat-label", labelText),
  );
  return card;
}

export function makeDomTable(headers, rows, captionLabel = "Data table") {
  const headerLabels = headers.map((h) => String(Array.isArray(h) ? h[0] : h));
  const table = makeEl("table", "data-table");
  const thead = document.createElement("thead");
  const htr = document.createElement("tr");
  for (const h of headers) {
    const [lbl, cls] = Array.isArray(h) ? h : [h, ""];
    htr.appendChild(makeEl("th", cls, lbl));
  }
  thead.appendChild(htr);
  const tbody = document.createElement("tbody");
  for (const r of rows) {
    const cells = Array.from(r?.children || []).filter((el) => {
      const tag = String(el?.tagName || "").toUpperCase();
      return tag === "TD" || tag === "TH";
    });
    cells.forEach((cell, idx) => {
      if (typeof cell.getAttribute === "function" && typeof cell.setAttribute === "function") {
        if (!cell.getAttribute("data-label")) {
          cell.setAttribute("data-label", headerLabels[idx] || "");
        }
      }
      const txt = String(cell?.textContent || "");
      const hasMeta = Array.from(cell?.children || []).some((ch) =>
        String(ch?.className || "").split(/\s+/).includes("export-row-meta"),
      );
      if ((txt.length > 36 || hasMeta) && !String(cell?.className || "").split(/\s+/).includes("cell-wide")) {
        cell.className = cell.className ? `${cell.className} cell-wide` : "cell-wide";
      }
    });
    tbody.appendChild(r);
  }
  table.append(thead, tbody);
  const wrap = makeEl("div", "table-wrap", null, {
    tabindex: "0",
    role: "region",
    "aria-label": captionLabel,
  });
  wrap.tabIndex = 0;
  wrap.appendChild(table);
  return wrap;
}

async function copyText(text) {
  if (!text) return false;
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      /* fallback below */
    }
  }
  if (typeof document === "undefined" || !document.body) return false;
  const ta = makeEl("textarea", "sr-copy-ta", null, { readonly: "" });
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  ta.remove();
  return ok;
}

const _flashState = new WeakMap();
function flashText(node, msg, ms = 1500) {
  if (!node) return;
  const st = _flashState.get(node) || { orig: node.textContent, timer: null };
  if (st.timer) clearTimeout(st.timer);
  node.textContent = msg;
  st.timer = setTimeout(() => {
    node.textContent = st.orig;
    st.timer = null;
  }, ms);
  _flashState.set(node, st);
}

/* DGDA Grounding & Spoken Bangla Helpers */
const BN_DIGITS = "০১২৩৪৫৬৭৮৯";
const QTY_WORDS = { "1": "একটি", "2": "দুটি", "3": "তিনটি", "4": "চারটি" };
const SLOT_LABELS = ["সকালে", "দুপুরে", "রাতে"];

export function bnToAsciiDigits(val) {
  return String(val || "").replace(/[০-৯]/g, (ch) => String(BN_DIGITS.indexOf(ch)));
}

export function asciiToBnDigits(val) {
  return String(val ?? "").replace(/[0-9]/g, (d) => BN_DIGITS[Number(d)]);
}

function gestaltRatio(a, b) {
  if (!a && !b) return 1.0;
  if (!a || !b) return 0.0;
  if (a === b) return 1.0;
  const matchCount = (s1, s2, i1, j1, i2, j2) => {
    let bestLen = 0;
    let bestI = 0;
    let bestJ = 0;
    const len1 = j1 - i1;
    const len2 = j2 - i2;
    const prev = new Int32Array(len2 + 1);
    const curr = new Int32Array(len2 + 1);
    for (let x = 1; x <= len1; x++) {
      curr.fill(0);
      for (let y = 1; y <= len2; y++) {
        if (s1[i1 + x - 1] === s2[i2 + y - 1]) {
          const val = prev[y - 1] + 1;
          curr[y] = val;
          if (val > bestLen) {
            bestLen = val;
            bestI = i1 + x - val;
            bestJ = i2 + y - val;
          }
        }
      }
      prev.set(curr);
    }
    if (!bestLen) return 0;
    let total = bestLen;
    if (bestI > i1 && bestJ > i2) total += matchCount(s1, s2, i1, bestI, i2, bestJ);
    if (bestI + bestLen < j1 && bestJ + bestLen < j2) {
      total += matchCount(s1, s2, bestI + bestLen, j1, bestJ + bestLen, j2);
    }
    return total;
  };
  return (2 * matchCount(a, b, 0, a.length, 0, b.length)) / (a.length + b.length);
}

export function verifyAndGroundMedicine(rawName) {
  const q = String(rawName || "").trim().replace(/\s+/g, " ");
  if (!q) return { matched: false, confidence: 0.0, query: q, entry: null };
  const qLow = q.toLowerCase();
  let bestScore = -1.0;
  let bestEntry = null;
  for (const entry of BD_MEDICINES) {
    const brand = entry.brand.toLowerCase();
    const combo = `${entry.brand} ${entry.strength}`.toLowerCase();
    const s1 = gestaltRatio(qLow, brand);
    const s2 = gestaltRatio(qLow, combo);
    const bonus = qLow.includes(brand) || combo.includes(qLow) ? 0.15 : 0.0;
    const score = Math.min(1.0, Math.max(s1, s2) + bonus);
    if (score > bestScore) {
      bestScore = score;
      bestEntry = { ...entry };
    }
  }
  return {
    matched: Boolean(bestEntry && bestScore >= 0.62),
    confidence: Number(Math.max(0.0, bestScore).toFixed(4)),
    query: q,
    entry: bestEntry,
  };
}

export function dosageToPlainBangla(dosage, timing = "") {
  const clean = bnToAsciiDigits(String(dosage || "").trim().replace(/\s+/g, " "));
  const timingNorm = String(timing || "").trim().replace(/\s+/g, " ");
  const timingSpoken = timingNorm === "খাওয়ার পর" ? "খাবার পর" : timingNorm === "খাওয়ার আগে" ? "খাবার আগে" : timingNorm;
  const parts = clean.split("+").map((p) => p.trim());
  if (parts.length === 3) {
    const clauses = [];
    for (let i = 0; i < 3; i++) {
      const tok = parts[i];
      if (!tok || tok === "0" || tok === "0.0") continue;
      const qtyWord = QTY_WORDS[tok] || (tok === "0.5" || tok === "1/2" ? "আধা টি" : `${asciiToBnDigits(tok)}টি`);
      if (timingSpoken === "রাতে ঘুমানোর আগে" && SLOT_LABELS[i] === "রাতে") {
        clauses.push(`রাতে ঘুমানোর আগে ${qtyWord}`);
      } else if (timingSpoken) {
        clauses.push(`${SLOT_LABELS[i]} ${timingSpoken} ${qtyWord}`);
      } else {
        clauses.push(`${SLOT_LABELS[i]} ${qtyWord}`);
      }
    }
    if (clauses.length) return `${clauses.join(", ")} করে`;
  }
  return [clean, timingSpoken].filter(Boolean).join(", ");
}

export function groundPrescriptionItems(rawItems) {
  return (Array.isArray(rawItems) ? rawItems : []).map((item) => {
    const rawBrand = String(item?.brand || item?.name || "").trim();
    const res = verifyAndGroundMedicine(rawBrand);
    const entry = res.entry || {};
    const hit = Boolean(res.matched);
    return {
      brand: hit ? entry.brand : rawBrand,
      generic: String(item?.generic || (hit ? entry.generic : "")),
      strength: String(item?.strength || (hit ? entry.strength : "")),
      form: String(item?.form || (hit ? entry.form : "")),
      dosage: String(item?.dosage || "").trim(),
      timing: String(item?.timing || "").trim(),
      duration: String(item?.duration || "").trim(),
      dgda_matched: hit,
      match_confidence: res.confidence,
    };
  });
}

export function buildPlainBanglaPrescription(medicines) {
  const grounded = groundPrescriptionItems(medicines);
  if (!grounded.length) {
    return {
      doc_type: "prescription",
      medicines: [],
      spoken_bangla: "কোনো ওষুধের তালিকা পাওয়া যায়নি। ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন।",
    };
  }
  const lines = grounded.map((m, idx) => {
    const numBn = asciiToBnDigits(idx + 1);
    const nameStr = [m.brand, m.strength].filter(Boolean).join(" ");
    const title = m.generic ? `${nameStr} (${m.generic})` : nameStr;
    const dosePhrase = dosageToPlainBangla(m.dosage, m.timing);
    const durPhrase = m.duration === "চলবে" ? "নিয়মিত চালিয়ে যাবেন" : m.duration ? `${m.duration} খাবেন` : "খাবেন";
    const segs = [`${numBn} নম্বর ওষুধ ${title}`, dosePhrase, durPhrase].filter(Boolean);
    return `${segs.join(", ")}।`;
  });
  lines.push("ডাক্তারের পরামর্শ অনুযায়ী ওষুধ খাবেন।");
  return {
    doc_type: "prescription",
    medicines: grounded,
    spoken_bangla: lines.join(" "),
  };
}

/* Bangla Dictation Post-Processor Preview (Client-Side) */
const INVISIBLE_DICTATION_RE = /[\ufeff\u200b\u200e\u200f]/g;
const BN_WORD_BOUNDARY_CHAR = "[\\u0980-\\u09FFA-Za-z0-9_]";
const SPOKEN_PUNCT_RE = new RegExp(
  `(?<!${BN_WORD_BOUNDARY_CHAR})(নতুন[ \\t]+লাইন|প্রশ্নবোধক(?:[ \\t]+চিহ্ন)?|পূর্ণচ্ছেদ|দাঁ\\u09dcি|দা\\u09dcি|কমা)(?!${BN_WORD_BOUNDARY_CHAR})`,
  "g",
);

function composeBanglaNfc(text) {
  let s = String(text ?? "").replace(INVISIBLE_DICTATION_RE, "").normalize("NFC");
  if (s.includes("\u09bc")) {
    s = s
      .replace(/\u09a1\u09bc/g, "\u09dc")
      .replace(/\u09a2\u09bc/g, "\u09dd")
      .replace(/\u09af\u09bc/g, "\u09df");
  }
  return s;
}

function deduplicateLineWords(line) {
  const words = String(line || "").split(/[ \t]+/).filter(Boolean);
  if (words.length < 2) return { text: words.join(" "), removedTokens: 0 };

  const cur = [...words];
  let removedTokens = 0;

  let changed = true;
  while (changed) {
    changed = false;
    const maxK = Math.min(16, Math.floor(cur.length / 2));
    for (let k = maxK; k >= 2; k--) {
      for (let i = 0; i <= cur.length - 2 * k; i++) {
        let reps = 1;
        while (i + (reps + 1) * k <= cur.length) {
          let match = true;
          for (let j = 0; j < k; j++) {
            if (cur[i + j] !== cur[i + reps * k + j]) {
              match = false;
              break;
            }
          }
          if (!match) break;
          reps++;
        }
        if (reps >= 2) {
          cur.splice(i + k, (reps - 1) * k);
          removedTokens += (reps - 1) * k;
          changed = true;
          break;
        }
      }
      if (changed) break;
    }
  }

  const out = [];
  let i = 0;
  while (i < cur.length) {
    let j = i + 1;
    while (j < cur.length && cur[j] === cur[i]) j++;
    const runLen = j - i;
    const isSentenceLoop = runLen >= 2 && cur[i].length > 1 && /[\u0964?]$/.test(cur[i]);
    if (runLen >= 3 || isSentenceLoop) {
      out.push(cur[i]);
      removedTokens += runLen - 1;
    } else {
      for (let t = i; t < j; t++) out.push(cur[t]);
    }
    i = j;
  }

  return { text: out.join(" "), removedTokens };
}

function deduplicateMultiline(text) {
  let removedTokens = 0;
  const lines = String(text || "").split("\n").map((ln) => {
    const res = deduplicateLineWords(ln);
    removedTokens += res.removedTokens;
    return res.text;
  });
  return { text: lines.join("\n"), removedTokens };
}

function convertSpokenBanglaPunctuation(text) {
  let punctCount = 0;
  let out = String(text || "").replace(SPOKEN_PUNCT_RE, (tok) => {
    punctCount += 1;
    if (/^নতুন/.test(tok)) return "\n";
    if (/^প্রশ্নবোধক/.test(tok)) return "?";
    if (tok === "কমা") return ",";
    return "\u0964";
  });
  out = out
    .replace(/[ \t]*\n[ \t]*/g, "\n")
    .replace(/[ \t]+([\u0964,?!])/g, "$1")
    .replace(/\u0964{2,}/g, "\u0964")
    .replace(/,{2,}/g, ",")
    .replace(/\?{2,}/g, "?")
    .replace(/([\u0964,?!])([^\s\u0964,?!\n])/g, "$1 $2");
  return { text: out, punctCount };
}

export function analyzeDictationPostprocess(text) {
  const raw = String(text ?? "");
  const nfcText = composeBanglaNfc(raw);
  const nfcChanged = nfcText !== raw;

  const dedup1 = deduplicateMultiline(nfcText.replace(/[ \t]+/g, " "));
  const punct = convertSpokenBanglaPunctuation(dedup1.text);
  const dedup2 = deduplicateMultiline(punct.text);

  const cleaned = composeBanglaNfc(
    dedup2.text
      .split("\n")
      .map((ln) => ln.replace(/[ \t]+/g, " ").trim())
      .join("\n"),
  ).trim();

  return {
    input: raw,
    output: cleaned,
    changed: cleaned !== raw,
    nfcChanged,
    punctReplacements: punct.punctCount,
    dedupRemovedTokens: dedup1.removedTokens + dedup2.removedTokens,
  };
}

export function postprocessDictationPreview(text) {
  return analyzeDictationPostprocess(text).output;
}

/* Bangla Error Anatomy & Spoken-Punctuation Lab (Client-Side Pure DOM) */
const SPLIT_KAR_O_RE = /\u09c7\u09be/g;
const SPLIT_KAR_AU_RE = /\u09c7\u09d7/g;
const NUKTA_RRA_RE = /\u09a1\u09bc/g;
const NUKTA_RHA_RE = /\u09a2\u09bc/g;
const NUKTA_YYA_RE = /\u09af\u09bc/g;

function countRegexMatches(text, re) {
  const flags = re.flags.includes("g") ? re.flags : `${re.flags}g`;
  const m = String(text || "").match(new RegExp(re.source, flags));
  return m ? m.length : 0;
}

function canonicalizeWithStats(raw) {
  const input = String(raw ?? "");
  const invisibleRemoved = countRegexMatches(input, INVISIBLE_DICTATION_RE);
  const withoutInv = input.replace(INVISIBLE_DICTATION_RE, "");

  const splitKarOMerged = countRegexMatches(withoutInv, SPLIT_KAR_O_RE);
  const splitKarAuMerged = countRegexMatches(withoutInv, SPLIT_KAR_AU_RE);
  const afterKar = withoutInv
    .replace(SPLIT_KAR_O_RE, "\u09cb")
    .replace(SPLIT_KAR_AU_RE, "\u09cc")
    .normalize("NFC");

  const nuktaRra = countRegexMatches(afterKar, NUKTA_RRA_RE);
  const nuktaRha = countRegexMatches(afterKar, NUKTA_RHA_RE);
  const nuktaYya = countRegexMatches(afterKar, NUKTA_YYA_RE);
  const afterNukta = afterKar
    .replace(NUKTA_RRA_RE, "\u09dc")
    .replace(NUKTA_RHA_RE, "\u09dd")
    .replace(NUKTA_YYA_RE, "\u09df");

  return {
    text: afterNukta,
    invisibleRemoved,
    splitKarMerged: splitKarOMerged + splitKarAuMerged,
    nuktaRepaired: nuktaRra + nuktaRha + nuktaYya,
    nuktaChanged: afterNukta !== input,
  };
}

function tokenizeForError(text) {
  return String(text || "").trim().split(/\s+/).filter(Boolean);
}

function levenshteinAlign(refSeq, hypSeq) {
  const m = refSeq.length;
  const n = hypSeq.length;
  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = refSeq[i - 1] === hypSeq[j - 1] ? 0 : 1;
      const del = dp[i - 1][j] + 1;
      const ins = dp[i][j - 1] + 1;
      const sub = dp[i - 1][j - 1] + cost;
      dp[i][j] = Math.min(del, ins, sub);
    }
  }
  const ops = [];
  let i = m;
  let j = n;
  let s = 0;
  let d = 0;
  let ins = 0;
  let ok = 0;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && refSeq[i - 1] === hypSeq[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
      ops.push({ type: "ok", ref: refSeq[i - 1], hyp: hypSeq[j - 1] });
      ok++;
      i--;
      j--;
    } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
      ops.push({ type: "sub", ref: refSeq[i - 1], hyp: hypSeq[j - 1] });
      s++;
      i--;
      j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      ops.push({ type: "del", ref: refSeq[i - 1], hyp: "" });
      d++;
      i--;
    } else {
      ops.push({ type: "ins", ref: "", hyp: hypSeq[j - 1] });
      ins++;
      j--;
    }
  }
  ops.reverse();
  const dist = dp[m][n];
  return { dist, s, d, i: ins, ok, ops };
}

function charEditDistance(a, b) {
  const s1 = Array.from(String(a || "").replace(/\s+/g, " ").trim());
  const s2 = Array.from(String(b || "").replace(/\s+/g, " ").trim());
  const m = s1.length;
  const n = s2.length;
  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    for (let j = 1; j <= n; j++) {
      const cost = s1[i - 1] === s2[j - 1] ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return { dist: prev[n], refLen: m };
}

/* 9-Class Bengali Linguistic Error Anatomy Taxonomy (matches docs/BANGLA_LINGUISTIC_ERROR_ANATOMY.md) */
const BN_MATRA_SET = new Set(["\u09be", "\u09bf", "\u09c0", "\u09c1", "\u09c2", "\u09c3", "\u09c4", "\u09c7", "\u09c8", "\u09cb", "\u09cc", "\u09d7"]);
const BN_NASAL_SET = new Set(["\u0981", "\u0982", "\u0999", "\u099e", "\u09a3", "\u09a8", "\u09ae"]);
const BN_SIBILANT_SET = new Set(["\u09b6", "\u09b7", "\u09b8"]);
const BN_NUKTA_FLAP_SET = new Set(["\u09dc", "\u09dd", "\u09df", "\u09bc", "\u09b0", "\u09a1", "\u09a2", "\u09af"]);
const BN_NUKTA_FOLD = { "\u09dc": "\u09a1", "\u09dd": "\u09a2", "\u09df": "\u09af" };
const BN_RETRO_DENTAL_PAIRS = new Set([
  "\u099f|\u09a4", "\u09a4|\u099f", "\u09a0|\u09a5", "\u09a5|\u09a0",
  "\u09a1|\u09a6", "\u09a6|\u09a1", "\u09a2|\u09a7", "\u09a7|\u09a2",
]);
const BN_ASP_VOICE_GROUPS = [
  new Set(["\u0995", "\u0996", "\u0997", "\u0998"]),
  new Set(["\u099a", "\u099b", "\u099c", "\u099d"]),
  new Set(["\u099f", "\u09a0", "\u09a1", "\u09a2"]),
  new Set(["\u09a4", "\u09a5", "\u09a6", "\u09a7"]),
  new Set(["\u09aa", "\u09ab", "\u09ac", "\u09ad"]),
];
const NINE_CLASS_DEFS = [
  { id: "matra_vowel_sign", label: "Matra Vowel Signs", cue: "কার (◌া-◌ৌ)" },
  { id: "whitespace_punct", label: "Whitespace / Punct", cue: "শব্দসীমা / । ," },
  { id: "other_grapheme", label: "Other Graphemes", cue: "স্বরবর্ণ / অন্যান্য" },
  { id: "virama_conjunct", label: "Conjuncts / Hasanta", cue: "যুক্তাক্ষর / ◌্" },
  { id: "nukta_flap_retroflex", label: "Nukta / Flap / Retroflex", cue: "ড় ঢ় য় র / ট-ত" },
  { id: "nasal_chandrabindu", label: "Nasals / Chandrabindu", cue: "◌ঁ ◌ং ঙ ঞ ণ ন ম" },
  { id: "sibilant_merger", label: "Sibilant Merger", cue: "শ ষ স" },
  { id: "aspiration_voicing", label: "Aspiration / Voicing", cue: "ক/খ, গ/ঘ, দ/ধ" },
  { id: "latin_codeswitch", label: "Latin Code-Switch", cue: "ASCII / Banglish" },
];
const PUNCT_WS_RE = /[\s\u0964\u0965.,!?;:'"()\-]/;
const ASCII_LATIN_CHAR_RE = /[A-Za-z]/;
const GARBLE_RUN_RE = /([\u0900-\u097f]+|\u09b5+)/g;

function sameAspVoiceGroup(a, b) {
  if (!a || !b || a === b) return false;
  for (const grp of BN_ASP_VOICE_GROUPS) {
    if (grp.has(a) && grp.has(b)) return true;
  }
  return false;
}

function classifyCharEdit(rc, hc) {
  const pair = `${rc}|${hc}`;
  if (ASCII_LATIN_CHAR_RE.test(rc) || ASCII_LATIN_CHAR_RE.test(hc)) return "latin_codeswitch";
  if (rc === "\u09cd" || hc === "\u09cd") return "virama_conjunct";
  if (BN_MATRA_SET.has(rc) || BN_MATRA_SET.has(hc)) return "matra_vowel_sign";
  if (BN_SIBILANT_SET.has(rc) && BN_SIBILANT_SET.has(hc)) return "sibilant_merger";
  if ((BN_SIBILANT_SET.has(rc) || BN_SIBILANT_SET.has(hc)) && (!rc || !hc)) return "sibilant_merger";
  if (BN_NUKTA_FOLD[rc] === hc || BN_NUKTA_FOLD[hc] === rc || BN_RETRO_DENTAL_PAIRS.has(pair)) return "nukta_flap_retroflex";
  if (BN_NUKTA_FLAP_SET.has(rc) || BN_NUKTA_FLAP_SET.has(hc)) {
    if (sameAspVoiceGroup(rc, hc)) return "aspiration_voicing";
    if (!rc || !hc || rc === "\u09dc" || hc === "\u09dc" || rc === "\u09dd" || hc === "\u09dd" || rc === "\u09df" || hc === "\u09df" || rc === "\u09b0" || hc === "\u09b0") {
      return "nukta_flap_retroflex";
    }
  }
  if (BN_NASAL_SET.has(rc) || BN_NASAL_SET.has(hc)) return "nasal_chandrabindu";
  if (sameAspVoiceGroup(rc, hc)) return "aspiration_voicing";
  if ((rc && PUNCT_WS_RE.test(rc)) || (hc && PUNCT_WS_RE.test(hc))) return "whitespace_punct";
  return "other_grapheme";
}

function alignCharsWithAnatomy(refStr, hypStr) {
  const s1 = Array.from(String(refStr || "").replace(/\s+/g, " ").trim());
  const s2 = Array.from(String(hypStr || "").replace(/\s+/g, " ").trim());
  const m = s1.length;
  const n = s2.length;
  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = s1[i - 1] === s2[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  const counts = {};
  for (const d of NINE_CLASS_DEFS) counts[d.id] = 0;
  let nuktaConf = 0;
  let chandraDrop = 0;
  let sibConf = 0;
  let i = m;
  let j = n;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && s1[i - 1] === s2[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
      i--;
      j--;
    } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
      const rc = s1[i - 1];
      const hc = s2[j - 1];
      const cls = classifyCharEdit(rc, hc);
      counts[cls] += 1;
      if ((BN_NUKTA_FOLD[rc] || rc) === (BN_NUKTA_FOLD[hc] || hc) && (BN_NUKTA_FOLD[rc] || BN_NUKTA_FOLD[hc])) nuktaConf += 1;
      if (BN_SIBILANT_SET.has(rc) && BN_SIBILANT_SET.has(hc)) sibConf += 1;
      if (rc === "\u0981" && hc !== "\u0981") chandraDrop += 1;
      i--;
      j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      const rc = s1[i - 1];
      counts[classifyCharEdit(rc, "")] += 1;
      if (rc === "\u0981") chandraDrop += 1;
      i--;
    } else {
      const hc = s2[j - 1];
      counts[classifyCharEdit("", hc)] += 1;
      j--;
    }
  }
  const totalEdits = dp[m][n];
  const nineClasses = NINE_CLASS_DEFS.map((d) => ({
    id: d.id,
    label: d.label,
    cue: d.cue,
    count: counts[d.id],
    sharePct: totalEdits > 0 ? Number(((counts[d.id] / totalEdits) * 100).toFixed(1)) : 0.0,
  }));
  return { dist: totalEdits, refLen: m, nineClasses, nuktaConf, chandraDrop, sibConf };
}

function stripEdgePunct(tok) {
  return String(tok || "").replace(/^[^\w\u0980-\u09ff\u200c\u200d]+|[^\w\u0980-\u09ff\u200c\u200d]+$/g, "");
}

export function renderWhisperGarbleText(container, text) {
  if (!container) return;
  const raw = String(text || "");
  const parts = [];
  let lastIdx = 0;
  for (const m of raw.matchAll(GARBLE_RUN_RE)) {
    const start = m.index ?? 0;
    if (start > lastIdx) parts.push(document.createTextNode(raw.slice(lastIdx, start)));
    parts.push(makeEl("mark", "garble-tok", m[0], { title: "Non-Bangla / Devanagari script bleed" }));
    lastIdx = start + m[0].length;
  }
  if (lastIdx < raw.length) parts.push(document.createTextNode(raw.slice(lastIdx)));
  container.replaceChildren(...parts);
}

export function renderAudioArena(cardsMount, statusEl, playBtnEl, sampleFile, livePairs = null) {
  const sample = AUDIO_ARENA_SAMPLES.find((s) => s.file === sampleFile) || AUDIO_ARENA_SAMPLES[0];
  const livePair = Array.isArray(livePairs) && livePairs[sample.idx] && typeof livePairs[sample.idx] === "object"
    ? livePairs[sample.idx]
    : null;
  const refTxt = livePair?.ref || sample.ref;
  const whisperTxt = livePair?.hyp || sample.whisperHyp;
  const shobdoTxt = livePair?.shobdo_asr_hyp || sample.shobdoHyp;
  const garbleMatches = String(whisperTxt).match(GARBLE_RUN_RE);
  const garbleCount = garbleMatches ? garbleMatches.length : 0;

  if (playBtnEl) playBtnEl.textContent = `Load & Play ${sample.file}`;
  if (statusEl) {
    statusEl.textContent = `Selected ${sample.title} (${livePair ? "live HF pairs" : sample.epochTag + " verified pairs"}). ${garbleCount > 0 ? `Whisper shows ${garbleCount} Devanagari/garble span(s).` : "Ready to stream 24 kHz audio."}`;
  }
  if (!cardsMount) return { sample, refTxt, whisperTxt, shobdoTxt };

  const mkHead = (title, badgeText, badgeCls) => {
    const h = makeEl("div", "arena-card-head");
    h.append(makeEl("span", "arena-card-title", title), makeEl("span", badgeCls, badgeText));
    return h;
  };

  const refCard = makeEl("article", "arena-card");
  refCard.append(mkHead("Ground Truth Reference", sample.file, "ar-badge ar-badge-baseline"), makeEl("p", "arena-card-text bn", refTxt, { lang: "bn" }));

  const whCard = makeEl("article", "arena-card is-whisper");
  const whTextEl = makeEl("p", "arena-card-text bn", null, { lang: "bn" });
  renderWhisperGarbleText(whTextEl, whisperTxt);
  whCard.append(
    mkHead("Whisper Zero-Shot", garbleCount > 0 ? `${garbleCount} Garble Span(s)` : "Zero-Shot", "ar-badge ar-badge-discard"),
    whTextEl,
  );

  const shCard = makeEl("article", "arena-card is-shobdo");
  shCard.append(mkHead("Shobdo-ASR-v3", "Clean Bangla", "ar-badge ar-badge-keep"), makeEl("p", "arena-card-text bn", shobdoTxt, { lang: "bn" }));

  cardsMount.replaceChildren(refCard, whCard, shCard);
  return { sample, refTxt, whisperTxt, shobdoTxt };
}

export function analyzeBanglaErrorAnatomy(rawHyp, referenceText) {
  const raw = String(rawHyp ?? "");
  const refRaw = String(referenceText ?? "");
  const canon = canonicalizeWithStats(raw);
  const refCanon = canonicalizeWithStats(refRaw).text.trim();

  const dedup1 = deduplicateMultiline(canon.text.replace(/[ \t]+/g, " "));
  const punct = convertSpokenBanglaPunctuation(dedup1.text);
  const dedup2 = deduplicateMultiline(punct.text);
  const output = canonicalizeWithStats(
    dedup2.text.split("\n").map((ln) => ln.replace(/[ \t]+/g, " ").trim()).join("\n"),
  ).text.trim();

  const refWords = tokenizeForError(refCanon);
  const rawWords = tokenizeForError(raw);
  const outWords = tokenizeForError(output);
  const rawAlign = levenshteinAlign(refWords, rawWords);
  const outAlign = levenshteinAlign(refWords, outWords);
  const rawChar = charEditDistance(refCanon, raw);
  const outCharAnat = alignCharsWithAnatomy(refCanon, output);

  // Juktakkhor accuracy & Banglish Token F1 matching shobdo_v3/error_anatomy.py
  let juktakkhorTotal = 0;
  let juktakkhorHits = 0;
  for (const op of outAlign.ops) {
    if (op.ref && op.ref.includes("\u09cd")) {
      juktakkhorTotal += 1;
      if (op.type === "ok") juktakkhorHits += 1;
    }
  }
  const juktakkhorAccuracyPct = juktakkhorTotal > 0
    ? Number(((juktakkhorHits / juktakkhorTotal) * 100).toFixed(1))
    : null;

  const refLat = new Map();
  const hypLat = new Map();
  let refLatN = 0;
  let hypLatN = 0;
  for (const tok of refWords) {
    const core = stripEdgePunct(tok).toLowerCase();
    if (core && ASCII_LATIN_CHAR_RE.test(core)) {
      refLat.set(core, (refLat.get(core) || 0) + 1);
      refLatN += 1;
    }
  }
  for (const tok of outWords) {
    const core = stripEdgePunct(tok).toLowerCase();
    if (core && ASCII_LATIN_CHAR_RE.test(core)) {
      hypLat.set(core, (hypLat.get(core) || 0) + 1);
      hypLatN += 1;
    }
  }
  let banglishTokenF1 = null;
  if (refLatN > 0 || hypLatN > 0) {
    let tp = 0;
    for (const [k, rv] of refLat.entries()) {
      tp += Math.min(rv, hypLat.get(k) || 0);
    }
    banglishTokenF1 = Number(((2 * tp) / (refLatN + hypLatN)).toFixed(4));
  }

  const wDen = Math.max(1, refWords.length);
  const cDen = Math.max(1, outCharAnat.refLen);
  const rawWerPct = Number(((rawAlign.dist / wDen) * 100).toFixed(2));
  const outWerPct = Number(((outAlign.dist / wDen) * 100).toFixed(2));
  const rawCerPct = Number(((rawChar.dist / cDen) * 100).toFixed(2));
  const outCerPct = Number(((outCharAnat.dist / cDen) * 100).toFixed(2));
  const unicodeNoiseDeltaPp = Number((rawWerPct - outWerPct).toFixed(2));

  return {
    input: raw,
    reference: refCanon,
    output,
    nuktaRepaired: canon.nuktaRepaired,
    splitKarMerged: canon.splitKarMerged,
    invisibleRemoved: canon.invisibleRemoved,
    punctReplacements: punct.punctCount,
    dedupRemovedTokens: dedup1.removedTokens + dedup2.removedTokens,
    rawWerPct,
    outWerPct,
    werDeltaPp: Number((outWerPct - rawWerPct).toFixed(2)),
    unicodeNoiseDeltaPp,
    rawCerPct,
    outCerPct,
    cerDeltaPp: Number((outCerPct - rawCerPct).toFixed(2)),
    refWordCount: refWords.length,
    substitutions: outAlign.s,
    deletions: outAlign.d,
    insertions: outAlign.i,
    correctWords: outAlign.ok,
    nuktaConfusionCount: outCharAnat.nuktaConf,
    chandrabinduDropCount: outCharAnat.chandraDrop,
    sibilantConfusionCount: outCharAnat.sibConf,
    juktakkhorTotal,
    juktakkhorAccuracyPct,
    banglishTokenF1,
    nineClasses: outCharAnat.nineClasses,
    diffOps: outAlign.ops,
  };
}

export function renderErrorAnatomyPanel(els, analysis) {
  if (!els || !analysis) return;
  if (els.outputEl) els.outputEl.textContent = analysis.output || "(empty output)";
  if (els.deltaBadgeEl) {
    const improved = analysis.werDeltaPp < 0;
    const sign = analysis.werDeltaPp > 0 ? "+" : "";
    els.deltaBadgeEl.className = improved ? "ar-badge ar-badge-keep" : (analysis.werDeltaPp === 0 ? "ar-badge ar-badge-baseline" : "ar-badge ar-badge-discard");
    els.deltaBadgeEl.textContent = `WER ${sign}${analysis.werDeltaPp.toFixed(2)} pp`;
  }
  if (els.metricsMount) {
    const mk = (val, label, cls = "") => {
      const c = makeEl("div", "anatomy-kpi-card");
      c.append(
        makeEl("div", cls ? `anatomy-kpi-val ${cls}` : "anatomy-kpi-val", val),
        makeEl("div", "anatomy-kpi-label", label),
      );
      return c;
    };
    els.metricsMount.replaceChildren(
      mk(`${analysis.rawWerPct.toFixed(1)}% -> ${analysis.outWerPct.toFixed(1)}%`, "WER (Raw -> Clean)", analysis.outWerPct <= analysis.rawWerPct ? "is-good" : "is-warn"),
      mk(`${analysis.rawCerPct.toFixed(1)}% -> ${analysis.outCerPct.toFixed(1)}%`, "CER (Raw -> Clean)", analysis.outCerPct <= analysis.rawCerPct ? "is-good" : "is-warn"),
      mk(`${analysis.unicodeNoiseDeltaPp >= 0 ? "+" : ""}${analysis.unicodeNoiseDeltaPp.toFixed(1)} pp`, "Unicode Noise Delta", analysis.unicodeNoiseDeltaPp > 0 ? "is-good" : ""),
      mk(`S:${analysis.substitutions} D:${analysis.deletions} I:${analysis.insertions}`, `Edits (${analysis.correctWords}/${analysis.refWordCount} OK)`),
    );
  }
  if (els.opsMount) {
    const jukTxt = analysis.juktakkhorAccuracyPct !== null
      ? `Juktakkhor acc: ${analysis.juktakkhorAccuracyPct.toFixed(1)}%`
      : "Juktakkhor acc: n/a";
    const blTxt = analysis.banglishTokenF1 !== null
      ? `Banglish F1: ${analysis.banglishTokenF1.toFixed(4)}`
      : "Banglish F1: n/a";
    const chips = [
      makeEl("span", analysis.nuktaRepaired > 0 ? "milestone-chip is-best" : "milestone-chip is-base", `Nukta repairs (ড়/ঢ়/য়): ${analysis.nuktaRepaired}`),
      makeEl("span", analysis.splitKarMerged > 0 ? "milestone-chip is-best" : "milestone-chip is-base", `Split-kar merges (ো/ৌ): ${analysis.splitKarMerged}`),
      makeEl("span", analysis.punctReplacements > 0 ? "milestone-chip is-best" : "milestone-chip is-base", `Spoken punct: ${analysis.punctReplacements}`),
      makeEl("span", analysis.dedupRemovedTokens > 0 ? "milestone-chip is-best" : "milestone-chip is-base", `Loops collapsed: ${analysis.dedupRemovedTokens}`),
      makeEl("span", analysis.nuktaConfusionCount > 0 ? "milestone-chip is-base" : "milestone-chip is-best", `Nukta confusions: ${analysis.nuktaConfusionCount}`),
      makeEl("span", analysis.chandrabinduDropCount > 0 ? "milestone-chip is-base" : "milestone-chip is-best", `Chandrabindu drops: ${analysis.chandrabinduDropCount}`),
      makeEl("span", analysis.sibilantConfusionCount > 0 ? "milestone-chip is-base" : "milestone-chip is-best", `Sibilant merger (শ/ষ/স): ${analysis.sibilantConfusionCount}`),
      makeEl("span", "milestone-chip is-base", jukTxt),
      makeEl("span", "milestone-chip is-base", blTxt),
    ];
    if (analysis.invisibleRemoved > 0) {
      chips.push(makeEl("span", "milestone-chip is-best", `Invisible chars stripped: ${analysis.invisibleRemoved}`));
    }
    els.opsMount.replaceChildren(...chips);
  }
  if (els.nineClassMount && Array.isArray(analysis.nineClasses)) {
    const classCards = analysis.nineClasses.map((cls) => {
      const row = makeEl("div", cls.count > 0 ? "class-row is-nonzero" : "class-row");
      const head = makeEl("div", "class-row-head");
      head.append(
        makeEl("span", "class-row-name", cls.label),
        makeEl("span", "class-row-val", `${cls.count} (${cls.sharePct.toFixed(1)}%)`),
      );
      const meter = makeEl("meter", "class-meter", `${cls.sharePct}%`, {
        min: "0",
        max: "100",
        low: "15",
        high: "30",
        optimum: "0",
        value: String(cls.sharePct),
        "aria-label": `${cls.label} edit share`,
      });
      row.append(head, meter, makeEl("span", "class-row-cue bn", cls.cue, { lang: "bn" }));
      return row;
    });
    els.nineClassMount.replaceChildren(...classCards);
  }
  if (els.diffMount) {
    if (!analysis.diffOps.length) {
      els.diffMount.replaceChildren(makeEl("span", "card-meta-sub", "Enter reference ground truth to compute token diff."));
    } else {
      const nodes = analysis.diffOps.slice(0, 64).map((op) => {
        const cls = `diff-chip is-${op.type}`;
        const chip = makeEl("span", cls);
        const tag = makeEl("span", "diff-chip-tag", op.type.toUpperCase());
        const txt = op.type === "ok"
          ? op.hyp
          : op.type === "sub"
            ? `${op.hyp} -> ${op.ref}`
            : op.type === "del"
              ? `(${op.ref})`
              : op.hyp;
        chip.append(tag, makeEl("span", "", txt));
        return chip;
      });
      els.diffMount.replaceChildren(...nodes);
    }
  }
}

/* Metrics Parsing & Numeric Safety */
function toFiniteNum(v) {
  if (v === null || v === undefined || v === "" || typeof v === "boolean") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function fmtNum(v, suffix = "", digits = 2) {
  const n = toFiniteNum(v);
  return n !== null ? `${n.toFixed(digits)}${suffix}` : "pending";
}

function fmtEpochTag(val) {
  if (typeof val === "boolean" || val === null || val === undefined) return "epoch_?";
  const s = String(val).trim();
  if (!s) return "epoch_?";
  if (s === "0" || s === "epoch_0_baseline") return "epoch_0_baseline";
  return s.startsWith("epoch_") ? s : `epoch_${s}`;
}

function parseEntryIdx(entry, key, fallback = 0) {
  if (!entry || typeof entry !== "object") return fallback;
  const val = entry[key];
  if (typeof val === "string" && val.startsWith("epoch_")) {
    if (val === "epoch_0_baseline") return 0;
    const parsed = Number(val.slice(6));
    return Number.isFinite(parsed) ? parsed : fallback;
  }
  const n = toFiniteNum(val);
  return n !== null ? n : fallback;
}

export function docCompositeScore(metrics) {
  if (!metrics || typeof metrics !== "object") return 0;
  const rx = metrics.bd_prescription_test || {};
  const pt = metrics.porcha_table_test || {};
  const ht = metrics.bn_htrd_real_test || {};
  const cerVal = toFiniteNum(ht.cer_pct) ?? 100.0;
  const brandF1 = toFiniteNum(rx.brand_f1) ?? 0;
  const dosageF1 = toFiniteNum(rx.dosage_f1) ?? 0;
  const cellF1 = toFiniteNum(pt.cell_f1) ?? 0;
  return 0.40 * brandF1 + 0.25 * dosageF1 + 0.25 * cellF1 + 0.10 * Math.max(0.0, 1.0 - cerVal / 100.0);
}

function fmtAsrSplitCell(splitObj) {
  if (!splitObj || typeof splitObj !== "object") return "pending";
  const wer = fmtNum(splitObj.wer_pct, "%", 2);
  const cer = fmtNum(splitObj.cer_pct, "%", 2);
  if (wer === "pending" && cer === "pending") return "pending";
  return cer !== "pending" ? `WER ${wer} / CER ${cer}` : `WER ${wer}`;
}

function fmtAsrSummary(metrics) {
  const m = metrics && typeof metrics === "object" ? metrics : {};
  return ASR_SPLIT_SPECS.map((sp) => {
    const val = m[sp.key];
    const wer = fmtNum(val?.wer_pct, "%", 2);
    const cer = toFiniteNum(val?.cer_pct);
    if (wer === "pending" && cer === null) return `${sp.shortLabel} pending`;
    return cer !== null ? `${sp.shortLabel} ${wer} (CER ${cer.toFixed(2)}%)` : `${sp.shortLabel} ${wer}`;
  }).join(", ");
}

function fmtDocSummary(metrics) {
  const m = metrics && typeof metrics === "object" ? metrics : {};
  const rx = m.bd_prescription_test || {};
  const pt = m.porcha_table_test || {};
  const ht = m.bn_htrd_real_test || {};
  return (
    `Rx JSON ${fmtNum(rx.json_valid_pct, "%", 2)} (Brand F1 ${fmtNum(rx.brand_f1, "", 4)}, Dosage F1 ${fmtNum(rx.dosage_f1, "", 4)}), ` +
    `Porcha Cell F1 ${fmtNum(pt.cell_f1, "", 4)} (CER ${fmtNum(pt.cer_pct, "%", 2)}), ` +
    `HTRd CER ${fmtNum(ht.cer_pct, "%", 2)}`
  );
}

function fmtTtsSummary(metrics) {
  const m = metrics && typeof metrics === "object" ? metrics : {};
  return (
    `Whisper RT CER ${fmtNum(m.roundtrip_cer_pct, "%", 2)} / WER ${fmtNum(m.roundtrip_wer_pct, "%", 2)} | ` +
    `Shobdo-ASR RT CER ${fmtNum(m.shobdo_asr_cer_pct, "%", 2)} / WER ${fmtNum(m.shobdo_asr_wer_pct, "%", 2)}`
  );
}

export function weightedAsrCompositeWer(metrics) {
  if (!metrics || typeof metrics !== "object") return null;
  const weights = [
    ["subakko_bd_test", 0.35],
    ["fleurs_bn_test", 0.25],
    ["subakko_noisy_5db", 0.15],
    ["commonvoice_bn_test", 0.15],
    ["ben10_dialect_test", 0.10],
  ];
  let wSum = 0;
  let valSum = 0;
  for (const [k, w] of weights) {
    const wer = toFiniteNum(metrics[k]?.wer_pct);
    if (wer !== null) {
      wSum += w;
      valSum += w * wer;
    }
  }
  return wSum > 0 ? Number((valSum / wSum).toFixed(2)) : null;
}

function fmtKenLmSummary(metrics) {
  const m = metrics && typeof metrics === "object" ? metrics : {};
  const lines = toFiniteNum(m.lines_used);
  const vocab = toFiniteNum(m.vocab_size);
  const mb = toFiniteNum(m.klm_mb);
  const order = toFiniteNum(m.order) ?? 5;
  const linesLbl = lines !== null ? `${(lines / 1e6).toFixed(1)}M lines` : "pending lines";
  const vocabLbl = vocab !== null ? `${Math.round(vocab / 1000)}k vocab` : "pending vocab";
  const mbLbl = mb !== null ? `${mb.toFixed(2)} MB` : "pending size";
  return `${order}-gram KenLM | ${linesLbl} | ${vocabLbl} | ${mbLbl}`;
}

export function parseHfMetricsSnapshot(trackKey, spec, rawJson, errorMsg = null) {
  if (!rawJson || typeof rawJson !== "object") {
    return {
      track: trackKey,
      id: spec.id,
      title: spec.title,
      baseModel: spec.baseModel,
      status: "awaiting",
      progressLabel: "Awaiting live HF checkpoint",
      bestProgressLabel: "Pending",
      baselineSummary: "Baseline pending upload",
      bestSummary: "Best checkpoint pending upload",
      latestSummary: errorMsg ? `Awaiting upload (${errorMsg})` : "Awaiting live HF checkpoint",
      deltaLabel: "Pending",
      epochTag: null,
      bestEpochTag: null,
      splits: [],
      docTracks: [],
      ttsRows: [],
      pairs: [],
      milestones: [],
      rawMetrics: null,
      bestMetrics: null,
    };
  }
  if (trackKey === "rescorer") {
    const summary = fmtKenLmSummary(rawJson);
    const lines = toFiniteNum(rawJson.lines_used);
    const mb = toFiniteNum(rawJson.klm_mb);
    return {
      track: trackKey,
      id: spec.id,
      title: spec.title,
      baseModel: spec.baseModel,
      status: lines !== null ? "live" : "awaiting",
      progressLabel: lines !== null ? `${(lines / 1e6).toFixed(1)}M lines` : "Pending",
      bestProgressLabel: mb !== null ? `${mb.toFixed(1)} MB` : "Pending",
      baselineSummary: "2.2M lines (v1 KenLM)",
      bestSummary: summary,
      latestSummary: summary,
      deltaLabel: mb !== null ? `${mb.toFixed(2)} MB quantized KLM` : "Pending",
      epochTag: null,
      bestEpochTag: null,
      splits: [],
      docTracks: [],
      ttsRows: [],
      pairs: [],
      milestones: [],
      rawMetrics: rawJson,
      bestMetrics: rawJson,
    };
  }
  const hist = Array.isArray(rawJson.history) ? rawJson.history.filter((h) => h && typeof h === "object") : [];
  const idxKey = trackKey === "tts" ? "epoch" : "step";
  let baseEntry = hist.find((h) => parseEntryIdx(h, idxKey, -1) === 0) || null;
  if (!baseEntry && hist.length && parseEntryIdx(hist[0], idxKey, 0) <= 0) baseEntry = hist[0];
  const baseMetrics = (baseEntry && baseEntry.metrics) || {};

  const latest = (rawJson.latest && typeof rawJson.latest === "object" && rawJson.latest.metrics)
    ? rawJson.latest
    : (hist[hist.length - 1] || {});
  const latMetrics = latest.metrics || {};

  const trained = hist.filter((h) => parseEntryIdx(h, idxKey, 0) > 0 && h.metrics && typeof h.metrics === "object");
  if (latest && latest.metrics && parseEntryIdx(latest, idxKey, 0) > 0 && !trained.includes(latest)) {
    trained.push(latest);
  }

  if (trackKey === "asr" || trackKey === "asr_mobile" || trackKey === "asr_ctc" || trackKey === "asr_qwen") {
    let bestEntry = baseEntry || latest;
    if (trained.length) {
      bestEntry = trained.reduce((best, cand) => {
        const cm = cand.metrics || {};
        const bm = best.metrics || {};
        const cFl = toFiniteNum(cm.fleurs_bn_test?.wer_pct);
        const bFl = toFiniteNum(bm.fleurs_bn_test?.wer_pct);
        const meanWer = (m) => {
          const vals = ASR_SPLIT_SPECS.map((sp) => toFiniteNum(m[sp.key]?.wer_pct)).filter((x) => x !== null);
          return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : Number.POSITIVE_INFINITY;
        };
        const cScore = cFl ?? meanWer(cm);
        const bScore = bFl ?? meanWer(bm);
        if (cScore < bScore) return cand;
        if (cScore === bScore && parseEntryIdx(cand, "step", 0) >= parseEntryIdx(best, "step", 0)) return cand;
        return best;
      }, trained[0]);
    }
    const bestMetrics = bestEntry?.metrics || {};
    const step = rawJson.step ?? latest.step ?? 0;
    const bestStep = trained.length ? (bestEntry?.step ?? step) : 0;
    const bFl = toFiniteNum(baseMetrics.fleurs_bn_test?.wer_pct);
    const lFl = toFiniteNum(latMetrics.fleurs_bn_test?.wer_pct);
    const liveSplitsCount = ASR_SPLIT_SPECS.filter((sp) => toFiniteNum(latMetrics[sp.key]?.wer_pct) !== null).length;
    const delta = bFl !== null && lFl !== null
      ? `${(lFl - bFl).toFixed(2)} pp FLEURS WER (${liveSplitsCount}/5 splits)`
      : `Step 0 baseline (${liveSplitsCount}/5 splits)`;
    const splits = ASR_SPLIT_SPECS.map((sp) => {
      const b = baseMetrics[sp.key] || null;
      const k = bestMetrics[sp.key] || null;
      const l = latMetrics[sp.key] || null;
      const bw = toFiniteNum(b?.wer_pct);
      const lw = toFiniteNum(l?.wer_pct);
      return {
        key: sp.key,
        shortLabel: sp.shortLabel,
        label: sp.label,
        base: b,
        best: k,
        latest: l,
        deltaWerPp: bw !== null && lw !== null ? Number((lw - bw).toFixed(2)) : null,
      };
    });
    const mSource = hist.length ? hist : (latest && latest.metrics ? [latest] : []);
    const milestones = [...mSource]
      .sort((a, b) => parseEntryIdx(a, "step", 0) - parseEntryIdx(b, "step", 0))
      .map((h) => {
        const sIdx = parseEntryIdx(h, "step", 0);
        const hm = h.metrics || {};
        return {
          label: sIdx === 0 ? "Step 0 (Base)" : `Step ${sIdx}`,
          index: sIdx,
          isBase: sIdx === 0,
          isBest: Boolean(trained.length && sIdx === parseEntryIdx(bestEntry, "step", -2)),
          isLatest: sIdx === parseEntryIdx(latest, "step", -2),
          primaryLabel: "FLEURS WER",
          primaryValue: fmtNum(hm.fleurs_bn_test?.wer_pct, "%", 2),
          summary: fmtAsrSummary(hm),
        };
      });
    return {
      track: trackKey,
      id: spec.id,
      title: spec.title,
      baseModel: rawJson.base_model || spec.baseModel,
      status: "live",
      progressLabel: `Step ${step}`,
      bestProgressLabel: trained.length ? `Step ${bestStep}` : "Baseline only",
      baselineSummary: fmtAsrSummary(baseMetrics),
      bestSummary: trained.length ? fmtAsrSummary(bestMetrics) : `Baseline only (${fmtAsrSummary(baseMetrics)})`,
      latestSummary: fmtAsrSummary(latMetrics),
      deltaLabel: delta,
      epochTag: null,
      bestEpochTag: null,
      splits,
      docTracks: [],
      ttsRows: [],
      pairs: [],
      milestones,
      rawMetrics: latMetrics,
      bestMetrics,
    };
  }

  if (trackKey === "doc") {
    let bestEntry = baseEntry || latest;
    if (trained.length) {
      bestEntry = trained.reduce((best, cand) => (
        docCompositeScore(cand.metrics) >= docCompositeScore(best.metrics) ? cand : best
      ), trained[0]);
    }
    const bestMetrics = bestEntry?.metrics || {};
    const step = rawJson.step ?? latest.step ?? 0;
    const bestStep = trained.length ? (bestEntry?.step ?? step) : 0;
    const lRx = latMetrics.bd_prescription_test || {};
    const lPt = latMetrics.porcha_table_test || {};
    const lHt = latMetrics.bn_htrd_real_test || {};
    const bCer = toFiniteNum(baseMetrics.bn_htrd_real_test?.cer_pct);
    const lCer = toFiniteNum(lHt.cer_pct);
    const delta = toFiniteNum(lRx.json_valid_pct) !== null
      ? `1200-tok Rx JSON ${fmtNum(lRx.json_valid_pct, "%")} | Brand F1 ${fmtNum(lRx.brand_f1, "", 4)} | Porcha F1 ${fmtNum(lPt.cell_f1, "", 4)}`
      : (bCer !== null && lCer !== null ? `${(lCer - bCer).toFixed(2)} pp HTRd CER` : "Step 0 baseline");
    const fmtRx = (m) => {
      const r = m.bd_prescription_test || {};
      return `JSON ${fmtNum(r.json_valid_pct, "%")} | Brand F1 ${fmtNum(r.brand_f1, "", 4)} | Dosage F1 ${fmtNum(r.dosage_f1, "", 4)}`;
    };
    const fmtPorcha = (m) => {
      const p = m.porcha_table_test || {};
      return `Cell F1 ${fmtNum(p.cell_f1, "", 4)} | CER ${fmtNum(p.cer_pct, "%")}`;
    };
    const fmtHtrd = (m) => {
      const h = m.bn_htrd_real_test || {};
      return `CER ${fmtNum(h.cer_pct, "%")} | WER ${fmtNum(h.wer_pct, "%")}`;
    };
    const docTracks = [
      { key: "bd_prescription_test", label: "BD Prescription (1200-tok JSON / Brand F1 / Dosage F1)", base: fmtRx(baseMetrics), best: fmtRx(bestMetrics), latest: fmtRx(latMetrics) },
      { key: "porcha_table_test", label: "Porcha / Khatian Table (Cell F1 / CER)", base: fmtPorcha(baseMetrics), best: fmtPorcha(bestMetrics), latest: fmtPorcha(latMetrics) },
      { key: "bn_htrd_real_test", label: "BN-HTRd Real Handwriting (CER / WER)", base: fmtHtrd(baseMetrics), best: fmtHtrd(bestMetrics), latest: fmtHtrd(latMetrics) },
    ];
    const mSource = hist.length ? hist : (latest && latest.metrics ? [latest] : []);
    const milestones = [...mSource]
      .sort((a, b) => parseEntryIdx(a, "step", 0) - parseEntryIdx(b, "step", 0))
      .map((h) => {
        const sIdx = parseEntryIdx(h, "step", 0);
        const hm = h.metrics || {};
        return {
          label: sIdx === 0 ? "Step 0 (Base)" : `Step ${sIdx}`,
          index: sIdx,
          isBase: sIdx === 0,
          isBest: Boolean(trained.length && h === bestEntry),
          isLatest: h === latest,
          primaryLabel: "Composite",
          primaryValue: Object.keys(hm).length ? docCompositeScore(hm).toFixed(4) : "pending",
          summary: fmtDocSummary(hm),
        };
      });
    return {
      track: trackKey,
      id: spec.id,
      title: spec.title,
      baseModel: rawJson.base_model || spec.baseModel,
      status: "live",
      progressLabel: `Step ${step}`,
      bestProgressLabel: trained.length ? `Step ${bestStep}` : "Baseline only",
      baselineSummary: fmtDocSummary(baseMetrics),
      bestSummary: trained.length ? fmtDocSummary(bestMetrics) : `Baseline only (${fmtDocSummary(baseMetrics)})`,
      latestSummary: fmtDocSummary(latMetrics),
      deltaLabel: delta,
      epochTag: null,
      bestEpochTag: null,
      splits: [],
      docTracks,
      ttsRows: [],
      pairs: [],
      milestones,
      rawMetrics: latMetrics,
      bestMetrics,
    };
  }

  let bestEntry = baseEntry || latest;
  let bestShobdoEntry = null;
  if (trained.length) {
    bestEntry = trained.reduce((best, cand) => {
      const cCer = toFiniteNum(cand.metrics?.roundtrip_cer_pct) ?? Number.POSITIVE_INFINITY;
      const bCer = toFiniteNum(best.metrics?.roundtrip_cer_pct) ?? Number.POSITIVE_INFINITY;
      if (cCer < bCer) return cand;
      if (cCer === bCer) {
        const cWer = toFiniteNum(cand.metrics?.roundtrip_wer_pct) ?? Number.POSITIVE_INFINITY;
        const bWer = toFiniteNum(best.metrics?.roundtrip_wer_pct) ?? Number.POSITIVE_INFINITY;
        if (cWer < bWer) return cand;
      }
      return best;
    }, trained[0]);
    const shobdoCands = trained.filter((ent) => toFiniteNum(ent.metrics?.shobdo_asr_cer_pct) !== null);
    if (shobdoCands.length) {
      bestShobdoEntry = shobdoCands.reduce((best, cand) => {
        const cCer = toFiniteNum(cand.metrics?.shobdo_asr_cer_pct) ?? Number.POSITIVE_INFINITY;
        const bCer = toFiniteNum(best.metrics?.shobdo_asr_cer_pct) ?? Number.POSITIVE_INFINITY;
        if (cCer < bCer) return cand;
        if (cCer === bCer) {
          const cWer = toFiniteNum(cand.metrics?.shobdo_asr_wer_pct) ?? Number.POSITIVE_INFINITY;
          const bWer = toFiniteNum(best.metrics?.shobdo_asr_wer_pct) ?? Number.POSITIVE_INFINITY;
          if (cWer < bWer) return cand;
        }
        return best;
      }, shobdoCands[0]);
    }
  }
  const bestMetrics = bestEntry?.metrics || {};
  const bCer = toFiniteNum(baseMetrics.roundtrip_cer_pct);
  const lCer = toFiniteNum(latMetrics.roundtrip_cer_pct);
  const bAsrCer = toFiniteNum(baseMetrics.shobdo_asr_cer_pct);
  const lAsrCer = toFiniteNum(latMetrics.shobdo_asr_cer_pct);
  const rawEp = rawJson.epoch ?? latest.epoch ?? 0;
  const ep = fmtEpochTag(rawEp);
  const bestEp = trained.length ? fmtEpochTag(bestEntry?.epoch) : "Baseline only";
  const bestShobdoEp = bestShobdoEntry ? fmtEpochTag(bestShobdoEntry.epoch) : null;
  let delta = "Epoch 0 baseline";
  if (bCer !== null && lCer !== null) {
    delta = `${(lCer - bCer).toFixed(2)} pp Whisper RT-CER`;
    if (bAsrCer !== null && lAsrCer !== null) {
      delta += ` | ${(lAsrCer - bAsrCer).toFixed(2)} pp Shobdo-ASR CER`;
    }
  }
  let bestSummary = trained.length ? fmtTtsSummary(bestMetrics) : `Baseline only (${fmtTtsSummary(baseMetrics)})`;
  if (bestShobdoEntry && bestShobdoEp && bestShobdoEp !== bestEp) {
    const sm = bestShobdoEntry.metrics || {};
    bestSummary += ` (Best Shobdo-ASR @ ${bestShobdoEp}: CER ${fmtNum(sm.shobdo_asr_cer_pct, "%")} / WER ${fmtNum(sm.shobdo_asr_wer_pct, "%")})`;
  }
  const fmtWhisperPair = (m) => `CER ${fmtNum(m.roundtrip_cer_pct, "%")} | WER ${fmtNum(m.roundtrip_wer_pct, "%")}`;
  const fmtShobdoPair = (m) => `CER ${fmtNum(m.shobdo_asr_cer_pct, "%")} | WER ${fmtNum(m.shobdo_asr_wer_pct, "%")}`;
  const shobdoBestTarget = bestShobdoEntry?.metrics || bestMetrics;
  const shobdoBestCell = bestShobdoEntry && bestShobdoEp && bestShobdoEp !== bestEp
    ? `${fmtShobdoPair(shobdoBestTarget)} (${bestShobdoEp})`
    : fmtShobdoPair(shobdoBestTarget);
  const ttsRows = [
    { key: "whisper_rt", label: "Whisper-large-v3-turbo Round-Trip (24 kHz)", base: fmtWhisperPair(baseMetrics), best: fmtWhisperPair(bestMetrics), latest: fmtWhisperPair(latMetrics) },
    { key: "shobdo_asr_rt", label: "Shobdo-ASR-v3 Round-Trip (24 kHz)", base: fmtShobdoPair(baseMetrics), best: shobdoBestCell, latest: fmtShobdoPair(latMetrics) },
  ];
  const mSource = hist.length ? hist : (latest && latest.metrics ? [latest] : []);
  const milestones = [...mSource]
    .sort((a, b) => parseEntryIdx(a, "epoch", 0) - parseEntryIdx(b, "epoch", 0))
    .map((h) => {
      const eIdx = parseEntryIdx(h, "epoch", 0);
      const hm = h.metrics || {};
      const tag = eIdx === 0 ? "Epoch 0 (Base)" : fmtEpochTag(h.sample_tag || h.epoch);
      return {
        label: tag,
        index: eIdx,
        isBase: eIdx === 0,
        isBest: Boolean(trained.length && h === bestEntry),
        isLatest: h === latest,
        primaryLabel: "Whisper RT-CER",
        primaryValue: fmtNum(hm.roundtrip_cer_pct, "%", 2),
        summary: fmtTtsSummary(hm),
      };
    });
  return {
    track: trackKey,
    id: spec.id,
    title: spec.title,
    baseModel: rawJson.base_model || spec.baseModel,
    status: "live",
    progressLabel: ep,
    bestProgressLabel: bestEp,
    baselineSummary: fmtTtsSummary(baseMetrics),
    bestSummary,
    latestSummary: fmtTtsSummary(latMetrics),
    deltaLabel: delta,
    epochTag: ep,
    bestEpochTag: trained.length ? bestEp : ep,
    splits: [],
    docTracks: [],
    ttsRows,
    pairs: Array.isArray(latMetrics.pairs) ? latMetrics.pairs : [],
    milestones,
  };
}

export function resolveTtsSampleUrls(epochHints = null, sampleName = "sample_04.wav") {
  const base = "https://huggingface.co/muhib-karim/shobdo-v3-tts/resolve/main/samples";
  const hints = Array.isArray(epochHints) ? epochHints : (epochHints ? [epochHints] : []);
  const epochs = [];
  for (const h of hints) {
    if (h && h !== "auto" && !epochs.includes(String(h))) epochs.push(String(h));
  }
  for (const fallbackEp of ["epoch_4", "epoch_3", "epoch_2", "epoch_1", "epoch_0_baseline"]) {
    if (!epochs.includes(fallbackEp)) epochs.push(fallbackEp);
  }
  return epochs.map((ep) => `${base}/${ep}/${sampleName}`);
}

export function renderBenchmarkGrid(cardsMount, tableMount, snapshots, detailsMount = null) {
  const list = Array.isArray(snapshots) ? snapshots : [];
  if (cardsMount) {
    const liveCount = list.filter((s) => s.status === "live").length;
    const cards = [
      makeStatCard(`${liveCount} / ${list.length || 4}`, liveCount ? "keep" : "", "Live HF Hub v3 checkpoints"),
      ...list.map((s) =>
        makeStatCard(
          s.status === "live" ? s.progressLabel : "Awaiting HF",
          s.status === "live" ? "keep" : "",
          `${s.title}: ${s.deltaLabel}`,
        ),
      ),
    ];
    cardsMount.replaceChildren(...cards);
  }

  const detailNodes = [];
  for (const [trackKey, heading] of [
    ["asr", "Flagship ASR Split (whisper-large-v3-turbo, 5 Held-Out)"],
    ["asr_mobile", "Mobile ASR Split (whisper-small 244M, 5 Held-Out)"],
  ]) {
    const snap = list.find((s) => s.track === trackKey && Array.isArray(s.splits) && s.splits.length);
    if (!snap) continue;
    const splitRows = snap.splits.map((sp) => {
      const tr = document.createElement("tr");
      const deltaStr = sp.deltaWerPp !== null ? `${sp.deltaWerPp > 0 ? "+" : ""}${sp.deltaWerPp.toFixed(2)} pp` : "pending";
      tr.append(
        makeEl("td", "", `${sp.label} (${sp.shortLabel})`),
        makeEl("td", "mono-seq", fmtAsrSplitCell(sp.base)),
        makeEl("td", "mono-seq", fmtAsrSplitCell(sp.best)),
        makeEl("td", "mono-seq", fmtAsrSplitCell(sp.latest)),
        makeEl("td", "mono-seq", deltaStr),
      );
      return tr;
    });
    detailNodes.push(
      makeDomTable([heading, "Step 0 WER / CER", `Best (${snap.bestProgressLabel})`, `Latest (${snap.progressLabel})`, "WER Delta"], splitRows, heading),
    );
  }

  const docSnap = list.find((s) => s.track === "doc" && Array.isArray(s.docTracks) && s.docTracks.length);
  if (docSnap) {
    const docRows = docSnap.docTracks.map((dt) => {
      const tr = document.createElement("tr");
      tr.append(
        makeEl("td", "", dt.label),
        makeEl("td", "mono-seq", dt.base),
        makeEl("td", "mono-seq", dt.best),
        makeEl("td", "mono-seq", dt.latest),
      );
      return tr;
    });
    detailNodes.push(
      makeDomTable(["Doc Track (3 VLM Benchmarks)", "Step 0 Base", `Best (${docSnap.bestProgressLabel})`, `Latest (${docSnap.progressLabel})`], docRows, "Doc Track (3 VLM Benchmarks)"),
    );
  }

  const ttsSnap = list.find((s) => s.track === "tts" && Array.isArray(s.ttsRows) && s.ttsRows.length);
  if (ttsSnap) {
    const ttsRows = ttsSnap.ttsRows.map((trItem) => {
      const tr = document.createElement("tr");
      tr.append(
        makeEl("td", "", trItem.label),
        makeEl("td", "mono-seq", trItem.base),
        makeEl("td", "mono-seq", trItem.best),
        makeEl("td", "mono-seq", trItem.latest),
      );
      return tr;
    });
    detailNodes.push(
      makeDomTable(["TTS Dual Round-Trip Evaluator", "Epoch 0 Base", `Best (${ttsSnap.bestProgressLabel})`, `Latest (${ttsSnap.progressLabel})`], ttsRows, "TTS Dual Round-Trip Evaluator"),
    );
  }

  if (tableMount) {
    const rows = list.map((s) => {
      const tr = document.createElement("tr");
      const badgeText = s.status === "live"
        ? (s.bestProgressLabel && s.bestProgressLabel !== s.progressLabel && s.bestProgressLabel !== "Baseline only"
          ? `LIVE (${s.progressLabel} | Best ${s.bestProgressLabel})`
          : `LIVE (${s.progressLabel})`)
        : "Awaiting live HF checkpoint";
      const badge = makeEl(
        "span",
        s.status === "live" ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-baseline",
        badgeText,
      );
      const stCell = document.createElement("td");
      stCell.appendChild(badge);
      const repoCell = document.createElement("td");
      repoCell.appendChild(
        makeEl("a", "mono-seq", s.id, {
          href: `https://huggingface.co/${s.id}`,
          target: "_blank",
          rel: "noopener",
        }),
      );
      tr.append(
        makeEl("td", "", s.title),
        repoCell,
        stCell,
        makeEl("td", "mono-seq", s.baselineSummary),
        makeEl("td", "mono-seq", s.bestSummary || s.latestSummary),
        makeEl("td", "mono-seq", s.latestSummary),
      );
      return tr;
    });
    const summaryTable = makeDomTable(
      ["Model", "HF Repo", "Status", "Before (Step/Epoch 0)", "Best Checkpoint", "Latest Checkpoint"],
      rows,
      "Shobdo v3 Live Hugging Face Hub Benchmarks",
    );
    if (detailsMount) {
      tableMount.replaceChildren(summaryTable);
    } else {
      tableMount.replaceChildren(summaryTable, ...detailNodes);
    }
  }
  if (detailsMount) {
    detailsMount.replaceChildren(...detailNodes);
  }
}

/* Live 7-Repo Multi-Architecture SOTA Leaderboard */
export function buildSotaLeaderboardModel(snapshots = [], baselinesJson = null) {
  const snapList = Array.isArray(snapshots) ? snapshots : [];
  const snapByTrack = new Map(snapList.filter((s) => s?.track).map((s) => [s.track, s]));
  let liveAny = false;

  const shobdoRows = VERIFIED_SOTA_SNAPSHOT.shobdo.map((fb) => {
    const snap = snapByTrack.get(fb.key);
    const liveMetrics = snap?.status === "live"
      ? (fb.key === "asr_mobile" ? (snap.rawMetrics || snap.bestMetrics) : (snap.bestMetrics || snap.rawMetrics))
      : null;
    const hasLiveSplit = liveMetrics && ASR_SPLIT_SPECS.some((sp) => toFiniteNum(liveMetrics[sp.key]?.wer_pct) !== null);
    if (hasLiveSplit) liveAny = true;
    const metrics = hasLiveSplit ? liveMetrics : fb.metrics;
    const source = hasLiveSplit ? "live" : "snapshot";
    return {
      key: fb.key,
      label: fb.label,
      subtitle: hasLiveSplit && snap?.progressLabel
        ? `${snap.baseModel} (${snap.bestProgressLabel && snap.bestProgressLabel !== "Baseline only" ? `best ${snap.bestProgressLabel}` : snap.progressLabel})`
        : fb.subtitle,
      repoId: fb.repoId,
      group: "shobdo",
      source,
      metrics,
      w5Wer: weightedAsrCompositeWer(metrics),
    };
  });

  const liveExtMap = baselinesJson && typeof baselinesJson === "object" && baselinesJson.asr && typeof baselinesJson.asr === "object"
    ? baselinesJson.asr
    : null;

  const externalRows = VERIFIED_SOTA_SNAPSHOT.external.map((fb) => {
    const liveEntry = liveExtMap ? liveExtMap[fb.repoId] : null;
    const liveMetrics = liveEntry?.status === "ok" && liveEntry?.metrics ? liveEntry.metrics : null;
    const hasLiveSplit = liveMetrics && ASR_SPLIT_SPECS.some((sp) => toFiniteNum(liveMetrics[sp.key]?.wer_pct) !== null);
    if (hasLiveSplit) liveAny = true;
    const metrics = hasLiveSplit ? liveMetrics : fb.metrics;
    return {
      key: fb.key,
      label: fb.label,
      subtitle: fb.subtitle,
      repoId: fb.repoId,
      group: "external",
      source: hasLiveSplit ? "live" : "snapshot",
      metrics,
      w5Wer: weightedAsrCompositeWer(metrics),
    };
  });

  const allRows = [...shobdoRows, ...externalRows];
  const splitBestWer = {};
  const splitBestCer = {};
  for (const sp of ASR_SPLIT_SPECS) {
    const werVals = allRows.map((r) => toFiniteNum(r.metrics?.[sp.key]?.wer_pct)).filter((x) => x !== null);
    const cerVals = allRows.map((r) => toFiniteNum(r.metrics?.[sp.key]?.cer_pct)).filter((x) => x !== null);
    splitBestWer[sp.key] = werVals.length ? Math.min(...werVals) : null;
    splitBestCer[sp.key] = cerVals.length ? Math.min(...cerVals) : null;
  }

  const tugstugi = externalRows.find((r) => r.key === "tugstugi") || null;
  const banglaAsr = externalRows.find((r) => r.key === "bangla_asr") || null;
  const fleetOrder = ["asr_mobile", "asr", "asr_ctc", "asr_qwen", "rescorer", "doc", "tts"];
  const fleet = fleetOrder.map((trackKey) => {
    const spec = V3_HF_REPOS[trackKey];
    const snap = snapByTrack.get(trackKey);
    const live = snap?.status === "live";
    return {
      track: trackKey,
      id: spec.id,
      title: spec.title,
      paramsLabel: spec.paramsLabel || "",
      baseModel: spec.baseModel,
      status: live ? "live" : "snapshot",
      badgeText: live ? `LIVE ${snap.progressLabel}` : "Verified Snapshot",
    };
  });

  return {
    liveAny,
    fleet,
    rows: allRows,
    splitBestWer,
    splitBestCer,
    tugstugi,
    banglaAsr,
  };
}

export function renderSotaLeaderboardPanel(fleetMount, tableMount, badgeEl, snapshots = [], baselinesJson = null, options = {}) {
  const filter = options.filter || "all";
  const metricMode = options.metricMode || "wer";
  const model = buildSotaLeaderboardModel(snapshots, baselinesJson);

  if (badgeEl) {
    const liveRepos = model.fleet.filter((f) => f.status === "live").length;
    badgeEl.textContent = liveRepos > 0
      ? `LIVE HF Sync (${liveRepos}/7 repos)`
      : `Verified v3.5 Snapshot (7/7 repos)`;
  }

  if (fleetMount) {
    const cards = model.fleet.map((repo) => {
      const card = makeEl("div", repo.status === "live" ? "fleet-repo-card" : "fleet-repo-card awaiting");
      const head = makeEl("div", "fleet-repo-head");
      head.append(
        makeEl("a", "fleet-repo-title", repo.title, {
          href: `https://huggingface.co/${repo.id}`,
          target: "_blank",
          rel: "noopener",
        }),
        makeEl("span", repo.status === "live" ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-baseline", repo.badgeText),
      );
      card.append(
        head,
        makeEl("div", "fleet-repo-meta mono-seq", repo.paramsLabel),
        makeEl("div", "fleet-repo-meta", repo.id),
      );
      return card;
    });
    fleetMount.replaceChildren(...cards);
  }

  if (!tableMount) return model;

  const visibleRows = filter === "all"
    ? model.rows
    : model.rows.filter((r) => r.group === filter);

  const captionId = "v3-sota-table-caption";
  const table = makeEl("table", "data-table");
  const caption = makeEl("caption", "sota-caption", "5-Split Bangla ASR WER / CER vs External SOTA (n=100 held-out clips per split)", { id: captionId });
  const thead = document.createElement("thead");
  const htr = document.createElement("tr");
  const headers = ["Model & Architecture", "W5 Composite", ...ASR_SPLIT_SPECS.map((s) => s.shortLabel)];
  for (const h of headers) {
    htr.appendChild(makeEl("th", "", h, { scope: "col" }));
  }
  thead.appendChild(htr);

  const tbody = document.createElement("tbody");
  for (const row of visibleRows) {
    const tr = document.createElement("tr");
    if (row.group === "shobdo") tr.className = "sota-row-shobdo";

    const th = makeEl("th", "", null, { scope: "row" });
    th.append(
      makeEl("span", "sota-model-name", row.label),
      makeEl("span", "sota-model-sub", row.subtitle),
    );
    tr.appendChild(th);

    const w5Td = makeEl("td", "mono-seq", row.w5Wer !== null ? `${row.w5Wer.toFixed(2)}%` : "n/a", {
      "data-label": "W5 Composite",
    });
    if (row.group === "shobdo" && row.w5Wer !== null && model.banglaAsr?.w5Wer !== null && row.w5Wer < model.banglaAsr.w5Wer) {
      const wrap = makeEl("div", "sota-win-wrap");
      wrap.appendChild(makeEl("span", "win-pill", "BEAT BanglaASR"));
      w5Td.appendChild(wrap);
    }
    tr.appendChild(w5Td);

    for (const sp of ASR_SPLIT_SPECS) {
      const entry = row.metrics?.[sp.key];
      const wer = toFiniteNum(entry?.wer_pct);
      const cer = toFiniteNum(entry?.cer_pct);
      const td = makeEl("td", "mono-seq", null, { "data-label": sp.shortLabel });
      if (wer === null) {
        td.textContent = "pending";
      } else {
        td.appendChild(makeEl("span", "sota-cell-val", `${wer.toFixed(2)}%`));
        if (metricMode === "both" && cer !== null) {
          td.appendChild(makeEl("span", "sota-cell-sub", `CER ${cer.toFixed(2)}%`));
        }
        if (row.group === "shobdo") {
          const pills = [];
          const bestWer = model.splitBestWer[sp.key];
          const tugWer = toFiniteNum(model.tugstugi?.metrics?.[sp.key]?.wer_pct);
          const banWer = toFiniteNum(model.banglaAsr?.metrics?.[sp.key]?.wer_pct);
          const tugCer = toFiniteNum(model.tugstugi?.metrics?.[sp.key]?.cer_pct);
          if (bestWer !== null && wer <= bestWer + 1e-6) {
            pills.push(makeEl("span", "win-pill is-top", "#1 BEST"));
          } else if (tugWer !== null && wer < tugWer) {
            pills.push(makeEl("span", "win-pill", "BEAT tugstugi"));
          } else if (banWer !== null && wer < banWer) {
            pills.push(makeEl("span", "win-pill", "BEAT BanglaASR"));
          }
          if (metricMode === "both" && cer !== null && tugCer !== null && cer < tugCer && !(bestWer !== null && wer <= bestWer + 1e-6)) {
            pills.push(makeEl("span", "win-pill", "BEST CER"));
          }
          if (pills.length) {
            const pWrap = makeEl("div", "sota-win-wrap");
            pWrap.append(...pills);
            td.appendChild(pWrap);
          }
        }
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  table.append(caption, thead, tbody);
  const wrap = makeEl("div", "table-wrap", null, {
    tabindex: "0",
    role: "region",
    "aria-labelledby": captionId,
  });
  wrap.tabIndex = 0;
  wrap.appendChild(table);
  tableMount.replaceChildren(wrap);
  return model;
}

/* Autoresearch Live Frontier Panel & Blind A/B */
export function buildFrontierMilestones(snapshots) {
  const list = Array.isArray(snapshots) ? snapshots : [];
  const liveCount = list.filter((s) => s && s.status === "live").length;
  const asrSnap = list.find((s) => s?.track === "asr");
  const mobSnap = list.find((s) => s?.track === "asr_mobile");

  const blindAbRows = ASR_SPLIT_SPECS.map((sp) => {
    const aSplit = asrSnap?.splits?.find((x) => x.key === sp.key) || null;
    const mSplit = mobSnap?.splits?.find((x) => x.key === sp.key) || null;
    const flagBestWer = toFiniteNum(aSplit?.best?.wer_pct);
    const mobBestWer = toFiniteNum(mSplit?.best?.wer_pct);
    const deltaFlagVsMob = flagBestWer !== null && mobBestWer !== null
      ? Number((flagBestWer - mobBestWer).toFixed(2))
      : null;
    return {
      key: sp.key,
      shortLabel: sp.shortLabel,
      label: sp.label,
      baseTurbo: aSplit?.base || null,
      baseMobile: mSplit?.base || null,
      mobileBest: mSplit?.best || null,
      flagshipBest: aSplit?.best || null,
      flagshipVsMobileWerPp: deltaFlagVsMob,
    };
  });

  const tracks = list.map((s) => ({
    track: s.track,
    id: s.id,
    title: s.title,
    baseModel: s.baseModel,
    status: s.status,
    progressLabel: s.progressLabel,
    bestProgressLabel: s.bestProgressLabel,
    baselineSummary: s.baselineSummary,
    bestSummary: s.bestSummary,
    latestSummary: s.latestSummary,
    deltaLabel: s.deltaLabel,
    milestones: Array.isArray(s.milestones) ? s.milestones : [],
  }));

  return {
    liveCount,
    totalCount: list.length || 4,
    tracks,
    blindAbRows,
  };
}

export function renderAutoresearchFrontierPanel(mountEl, badgeEl, snapshots, activeTrack = "all") {
  if (!mountEl) return;
  const frontier = buildFrontierMilestones(snapshots);
  const totalMilestones = frontier.tracks.reduce((acc, t) => acc + t.milestones.length, 0);

  if (badgeEl) {
    badgeEl.textContent = frontier.liveCount
      ? `${frontier.liveCount} / ${frontier.totalCount} Live HF Tracks (${totalMilestones} milestone(s))`
      : "Awaiting live HF checkpoint (offline fallback)";
  }

  const visibleTracks = activeTrack && activeTrack !== "all"
    ? frontier.tracks.filter((t) => t.track === activeTrack)
    : frontier.tracks;

  const cardsWrap = makeEl("div", "frontier-milestones-grid");
  for (const t of visibleTracks) {
    const card = makeEl(
      "div",
      t.status === "live" ? "milestone-track-card" : "milestone-track-card awaiting",
    );
    const head = makeEl("div", "frontier-card-head");
    head.append(
      makeEl("h3", "", t.title),
      makeEl(
        "span",
        t.status === "live" ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-building",
        t.status === "live" ? `${t.progressLabel} | Best ${t.bestProgressLabel}` : "Awaiting live HF checkpoint",
      ),
    );
    const meta = makeEl("p", "card-meta-sub");
    meta.append(
      document.createTextNode("Base: "),
      makeEl("code", "mono-seq", t.baseModel),
      document.createTextNode(" | Delta: "),
      document.createTextNode(t.deltaLabel || "Pending"),
    );
    const prog = makeEl("div", "export-row-meta");
    prog.textContent = t.status === "live"
      ? `Baseline: ${t.baselineSummary} -> Best: ${t.bestSummary}`
      : t.latestSummary;

    const chips = makeEl("div", "milestone-chips");
    if (t.milestones.length) {
      for (const ms of t.milestones) {
        const cls = ms.isBest
          ? "milestone-chip is-best"
          : (ms.isBase ? "milestone-chip is-base" : "milestone-chip");
        const suffix = ms.isBest ? " (Best)" : (ms.isLatest && !ms.isBase ? " (Latest)" : "");
        chips.appendChild(
          makeEl("span", cls, `${ms.label}${suffix}: ${ms.primaryLabel} ${ms.primaryValue}`),
        );
      }
    } else {
      chips.appendChild(makeEl("span", "milestone-chip is-base", "Awaiting live HF checkpoint"));
    }

    card.append(head, meta, prog, chips);
    cardsWrap.appendChild(card);
  }

  const children = [cardsWrap];
  if (!activeTrack || activeTrack === "all" || activeTrack === "asr" || activeTrack === "asr_mobile") {
    const abRows = frontier.blindAbRows.map((r) => {
      const tr = document.createElement("tr");
      const deltaStr = r.flagshipVsMobileWerPp !== null
        ? `${r.flagshipVsMobileWerPp > 0 ? "+" : ""}${r.flagshipVsMobileWerPp.toFixed(2)} pp`
        : "pending";
      tr.append(
        makeEl("td", "", `${r.label} (${r.shortLabel})`),
        makeEl("td", "mono-seq", fmtAsrSplitCell(r.baseTurbo)),
        makeEl("td", "mono-seq", fmtAsrSplitCell(r.baseMobile)),
        makeEl("td", "mono-seq", fmtAsrSplitCell(r.mobileBest)),
        makeEl("td", "mono-seq", fmtAsrSplitCell(r.flagshipBest)),
        makeEl("td", "mono-seq", deltaStr),
      );
      return tr;
    });
    children.push(
      makeDomTable(
        [
          "Blind A/B Split (5 Held-Out)",
          "Base Turbo (step=0)",
          "Base Small (step=0)",
          "Shobdo-ASR-v3-Mobile (Best)",
          "Shobdo-ASR-v3 Flagship (Best)",
          "Flagship vs Mobile WER",
        ],
        abRows,
        "Autoresearch Blind A/B Split (5 Held-Out)",
      ),
    );
  }

  mountEl.replaceChildren(...children);
}

/* Offline Exports Parsing & Rendering */
function normalizeExportUrl(repoId, rawUrl, rawPath) {
  const u = String(rawUrl || "").trim();
  if (/^https:\/\/(?:huggingface\.co|[^/]+\.huggingface\.co|[^/]+\.hf\.co)\//i.test(u)) return u;
  const rel = String(rawPath || "").trim().replace(/^\/+/, "");
  if (!rel) return `https://huggingface.co/${repoId}/tree/main`;
  if (rel.endsWith("/")) return `https://huggingface.co/${repoId}/tree/main/${rel.slice(0, -1)}`;
  const looksDirectory = !/\.[a-z0-9]{1,8}$/i.test(rel);
  return looksDirectory
    ? `https://huggingface.co/${repoId}/tree/main/${rel}`
    : `https://huggingface.co/${repoId}/resolve/main/${rel}`;
}

function classifyFormat(rawFmt, rawName, hintKey = "") {
  const probe = `${rawFmt || ""} ${rawName || ""} ${hintKey || ""}`.toLowerCase();
  if (probe.includes("gguf")) return "GGUF";
  if (probe.includes("ggml")) return "GGML";
  if (probe.includes("ctranslate2") || probe.includes("ct2")) return "CTranslate2 INT8";
  if (probe.includes("onnx")) return "ONNX INT8";
  if (probe.includes("merged")) return "Merged HF";
  return rawFmt ? String(rawFmt) : "Export";
}

function classifyQuant(rawQuant, rawName, hintKey = "") {
  const probe = `${rawQuant || ""} ${rawName || ""} ${hintKey || ""}`.toLowerCase();
  if (probe.includes("q4_k")) return "Q4_K";
  if (probe.includes("q5_0")) return "Q5_0";
  if (probe.includes("q8_0")) return "Q8_0";
  if (probe.includes("int8")) return "INT8";
  if (probe.includes("fp16") || probe.includes("f16")) return "FP16";
  return rawQuant ? String(rawQuant).toUpperCase() : "Standard";
}

function formatExportSize(entry) {
  const mb = toFiniteNum(entry?.mb ?? entry?.size_mb);
  if (mb !== null && mb > 0) return `${mb.toFixed(1)} MB`;
  const bytes = toFiniteNum(entry?.size_bytes ?? entry?.bytes);
  if (bytes !== null && bytes > 0) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return null;
}

function classifyMatrixSlot(fmt, quant, relPath = "", filename = "") {
  const probe = `${fmt || ""} ${quant || ""} ${relPath || ""} ${filename || ""}`.toLowerCase();
  if (probe.includes("ctranslate2") || probe.includes("ct2") || probe.includes("faster-whisper")) return "ct2_int8";
  if (probe.includes("onnx")) return "onnx_int8";
  if (probe.includes("q4_k")) return "gguf_q4_k";
  if (probe.includes("q5_0")) return "gguf_q5_0";
  if (probe.includes("q8_0")) return "gguf_q8_0";
  return null;
}

export function parseOfflineExportsSnapshot(trackKey, spec, rawJson, errorMsg = null) {
  const repoUrl = `https://huggingface.co/${spec.id}`;
  const treeUrl = `${repoUrl}/tree/main`;
  if (!rawJson || typeof rawJson !== "object") {
    return {
      track: trackKey,
      id: spec.id,
      title: spec.title,
      subtitle: spec.subtitle || spec.baseModel,
      baseModel: spec.baseModel,
      status: "building",
      statusText: errorMsg ? `Pending export on Colab (${errorMsg})` : "Pending export on Colab",
      updatedAt: null,
      repoUrl,
      treeUrl,
      items: [],
    };
  }

  const items = [];
  const seen = new Set();

  const pushItem = (obj, fmtHint = "", quantHint = "") => {
    if (!obj || typeof obj !== "object") return;
    if (String(obj.status || "").trim().toLowerCase() in { failed: 1, error: 1, skipped: 1 }) return;
    const relPath = obj.rel_path || obj.path_in_repo || obj.path || obj.repo_path || obj.file || obj.filename || "";
    const url = normalizeExportUrl(spec.id, obj.download_url || obj.url, relPath);
    const key = `${url}|${obj.filename || relPath}`;
    if (seen.has(key)) return;
    seen.add(key);
    const filename = String(obj.filename || (relPath ? relPath.split("/").pop() : "") || fmtHint || "model");
    const fmt = classifyFormat(obj.format || obj.kind, filename, fmtHint);
    const quant = classifyQuant(obj.quant || obj.quantization, filename, quantHint);
    const sizeLabel = formatExportSize(obj);
    const target = obj.target || obj.clients || (
      fmt === "GGML" || fmt === "GGUF"
        ? "FUTO / WhisperBoard / MacWhisper"
        : fmt.includes("CTranslate2")
          ? "faster-whisper / shobdo v3 dictate"
          : fmt.includes("ONNX")
            ? "ONNX Runtime Edge / Mobile"
            : "HF Hub"
    );
    const sha = typeof obj.sha256 === "string" && obj.sha256.trim() ? obj.sha256.trim().slice(0, 12) : null;
    items.push({
      slot: classifyMatrixSlot(fmt, quant, relPath, filename),
      format: fmt,
      quant,
      label: obj.label || `${fmt} (${quant})`,
      filename,
      relPath: String(relPath || filename),
      url,
      sizeLabel,
      target: Array.isArray(target) ? target.join(", ") : String(target),
      shaPrefix: sha,
    });
  };

  const scanNode = (node, fmtHint = "", quantHint = "") => {
    if (Array.isArray(node)) {
      for (const elItem of node) scanNode(elItem, fmtHint, quantHint);
      return;
    }
    if (!node || typeof node !== "object") return;
    if (node.rel_path || node.filename || node.path_in_repo || node.path || node.download_url || node.url || node.file) {
      pushItem(node, fmtHint, quantHint);
      if (Array.isArray(node.files)) {
        for (const subF of node.files) scanNode(subF, fmtHint || node.format, quantHint || node.quant);
      }
      return;
    }
    for (const [k, v] of Object.entries(node)) {
      if (["schema_version", "dry_run", "hf_repo", "repo_id", "base_model", "mode", "prefix", "updated_at", "exported_at", "generated_at_utc", "verified_sample_wav", "onnx_status", "status", "notes"].includes(k)) continue;
      const nextFmt = /ggml|gguf|ctranslate|ct2|onnx|merged/i.test(k) ? k : fmtHint;
      const nextQuant = /q4|q5|q8|int8|fp16/i.test(k) ? k : quantHint;
      scanNode(v, nextFmt, nextQuant);
    }
  };

  scanNode(rawJson.artifacts ?? rawJson.exports ?? rawJson.formats ?? rawJson.files ?? rawJson);

  return {
    track: trackKey,
    id: spec.id,
    title: spec.title,
    subtitle: spec.subtitle || spec.baseModel,
    baseModel: rawJson.base_model || spec.baseModel,
    status: items.length ? "live" : "building",
    statusText: items.length ? `LIVE (${items.length} offline export artifact(s))` : "Pending export on Colab",
    updatedAt: rawJson.generated_at_utc || rawJson.updated_at || rawJson.exported_at || null,
    repoUrl,
    treeUrl,
    items,
  };
}

export function buildOfflineMatrixRows(exportSnapshots) {
  const list = Array.isArray(exportSnapshots) ? exportSnapshots : [];
  const mobileSnap = list.find((s) => s?.track === "asr_mobile") || null;
  const flagshipSnap = list.find((s) => s?.track === "asr") || null;

  const pickCell = (snap, slotSpec) => {
    const hit = snap?.items?.find((it) => it.slot === slotSpec.slot) || null;
    if (!hit) {
      return {
        available: false,
        statusText: "Pending export on Colab",
        url: snap?.treeUrl || null,
        filename: null,
        sizeLabel: null,
        shaPrefix: null,
      };
    }
    return {
      available: true,
      statusText: "Ready",
      url: hit.url,
      filename: hit.filename,
      sizeLabel: hit.sizeLabel,
      shaPrefix: hit.shaPrefix,
    };
  };

  return OFFLINE_MATRIX_SLOTS.map((slotSpec) => ({
    slot: slotSpec.slot,
    format: slotSpec.format,
    quant: slotSpec.quant,
    target: slotSpec.target,
    mobile: pickCell(mobileSnap, slotSpec),
    flagship: pickCell(flagshipSnap, slotSpec),
  }));
}

export function renderOfflineMatrix(mountEl, exportSnapshots) {
  if (!mountEl) return;
  const matrixRows = buildOfflineMatrixRows(exportSnapshots);
  const renderCell = (cell) => {
    const td = document.createElement("td");
    if (!cell.available) {
      td.appendChild(makeEl("span", "matrix-cell-pending", cell.statusText));
      return td;
    }
    const parts = [cell.sizeLabel, cell.shaPrefix ? `sha256:${cell.shaPrefix}` : null].filter(Boolean);
    td.appendChild(
      makeEl("a", "mono-seq", cell.filename || "Download", {
        href: cell.url,
        target: "_blank",
        rel: "noopener",
        download: cell.filename && !/\/tree\/main\//i.test(cell.url) ? cell.filename : undefined,
      }),
    );
    if (parts.length) {
      td.appendChild(makeEl("div", "export-row-meta", parts.join(" | ")));
    }
    return td;
  };

  const trs = matrixRows.map((row) => {
    const tr = document.createElement("tr");
    tr.append(
      makeEl("td", "mono-seq", `${row.format} (${row.quant})`),
      makeEl("td", "", row.target),
      renderCell(row.mobile),
      renderCell(row.flagship),
    );
    return tr;
  });

  mountEl.replaceChildren(
    makeDomTable(
      [
        "Format / Quant",
        "Target Client",
        "Shobdo-ASR-v3-Mobile (244M)",
        "Shobdo-ASR-v3 Flagship (809M)",
      ],
      trs,
      "Offline Dictation Model Download Matrix",
    ),
  );
}

export function renderOfflineExportsPanel(mountEl, badgeEl, exportSnapshots) {
  if (!mountEl) return;
  const list = Array.isArray(exportSnapshots) ? exportSnapshots : [];
  const liveRepos = list.filter((s) => s.status === "live").length;
  if (badgeEl) {
    badgeEl.textContent = liveRepos
      ? `${liveRepos} / ${list.length} Export Manifests Live`
      : "GGUF (q4_k/q5_0/q8_0) | CTranslate2 INT8 | ONNX INT8 (Pending export on Colab)";
  }

  const cards = list.map((snap) => {
    const card = makeEl("div", snap.track === "asr_mobile" ? "frontier-card" : "frontier-card accent-top");
    const head = makeEl("div", "frontier-card-head");
    head.append(
      makeEl("h3", "", snap.title),
      makeEl(
        "span",
        snap.status === "live" ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-building",
        snap.statusText,
      ),
    );
    const sub = makeEl("p", "card-meta-sub");
    sub.append(
      document.createTextNode(`${snap.subtitle} | Base: `),
      makeEl("code", "mono-seq", snap.baseModel),
      document.createTextNode(" | Repo: "),
      makeEl("a", "mono-seq", snap.id, { href: snap.repoUrl, target: "_blank", rel: "noopener" }),
    );
    const rowsWrap = makeEl("div", "export-list");

    if (snap.items.length) {
      for (const item of snap.items) {
        const row = makeEl("div", "export-row");
        const info = makeEl("div", "export-row-info");
        info.appendChild(makeEl("div", "export-row-title", `${item.format} ${item.quant} -- ${item.filename}`));
        const metaParts = [item.target];
        if (item.sizeLabel) metaParts.push(item.sizeLabel);
        if (item.shaPrefix) metaParts.push(`sha256:${item.shaPrefix}`);
        info.appendChild(makeEl("div", "export-row-meta", metaParts.join(" | ")));
        const actions = makeEl("div", "export-row-actions");
        actions.appendChild(
          makeEl("a", "btn-secondary", "1-Click Download", {
            href: item.url,
            target: "_blank",
            rel: "noopener",
            download: item.filename,
          }),
        );
        row.append(info, actions);
        rowsWrap.appendChild(row);
      }
    } else {
      for (const exp of EXPECTED_EXPORT_SPECS) {
        const row = makeEl("div", "export-row");
        const info = makeEl("div", "export-row-info");
        info.appendChild(makeEl("div", "export-row-title", `${exp.format} ${exp.quant}`));
        info.appendChild(makeEl("div", "export-row-meta", `${exp.target} | Pending export on Colab`));
        const actions = makeEl("div", "export-row-actions");
        actions.appendChild(
          makeEl("a", "btn-secondary", "Browse HF Files", {
            href: snap.treeUrl,
            target: "_blank",
            rel: "noopener",
          }),
        );
        row.append(info, actions);
        rowsWrap.appendChild(row);
      }
    }

    card.append(head, sub, rowsWrap);
    return card;
  });

  mountEl.replaceChildren(...cards);
}

export function renderPrescriptionPanel(tableMount, spokenEl, jsonEl, countBadge, rxList, onRemove) {
  const result = buildPlainBanglaPrescription(rxList);
  if (countBadge) countBadge.textContent = `${result.medicines.length} medicine(s)`;
  if (spokenEl) spokenEl.textContent = result.spoken_bangla;
  if (jsonEl) jsonEl.textContent = JSON.stringify(result, null, 2);
  if (tableMount) {
    const rows = result.medicines.map((m, idx) => {
      const tr = document.createElement("tr");
      const matchCell = document.createElement("td");
      matchCell.appendChild(
        makeEl(
          "span",
          m.dgda_matched ? "ar-badge ar-badge-keep" : "ar-badge ar-badge-discard",
          m.dgda_matched ? `DGDA ${m.match_confidence.toFixed(2)}` : `Custom ${m.match_confidence.toFixed(2)}`,
        ),
      );
      const rmBtn = makeEl("button", "link-action", "Remove", { type: "button" });
      rmBtn.addEventListener("click", () => onRemove?.(idx));
      const actCell = document.createElement("td");
      actCell.appendChild(rmBtn);
      tr.append(
        makeEl("td", "mono-seq", [m.brand, m.strength].filter(Boolean).join(" ")),
        makeEl("td", "", m.generic || "Unlisted"),
        makeEl("td", "mono-seq", m.dosage),
        makeEl("td", "bn", [m.timing, m.duration].filter(Boolean).join(", ")),
        matchCell,
        actCell,
      );
      return tr;
    });
    tableMount.replaceChildren(
      makeDomTable(["Medicine", "Generic", "Dosage", "Timing & Days", "DGDA Match", "Action"], rows, "Grounded Prescription Medicines"),
    );
  }
  return result;
}

export function porchaPresetToCsv(preset) {
  const escapeCsv = (cell) => {
    const s = String(cell ?? "");
    return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  const lines = [preset.headers.map(escapeCsv).join(",")];
  for (const row of preset.rows) lines.push(row.map(escapeCsv).join(","));
  return lines.join("\n");
}

export function renderPorchaPanel(metaEl, tableMount, csvEl, preset) {
  if (!preset) return "";
  if (metaEl) metaEl.textContent = preset.meta;
  if (tableMount) {
    const rows = preset.rows.map((r) => {
      const tr = document.createElement("tr");
      for (const cell of r) tr.appendChild(makeEl("td", "bn", cell));
      return tr;
    });
    tableMount.replaceChildren(makeDomTable(preset.headers, rows, preset.label || "Porcha Khatian Land Table"));
  }
  const csv = porchaPresetToCsv(preset);
  if (csvEl) csvEl.textContent = csv;
  return csv;
}

/* Responsive Popover Site Navigation */
export function initResponsiveNav() {
  if (typeof document === "undefined" || typeof document.querySelector !== "function") {
    return null;
  }
  const header = document.querySelector(".site-header");
  const inner = header?.querySelector?.(".header-inner");
  const menuBtn = document.getElementById("v3-menu-btn");
  const menu = document.getElementById("v3-site-menu");
  if (!header || !inner || !menuBtn || !menu) return null;

  const hasNativePopover =
    typeof HTMLElement !== "undefined" &&
    Object.hasOwn(HTMLElement.prototype, "popover") &&
    typeof menu.showPopover === "function" &&
    typeof menu.hidePopover === "function";

  const setExpanded = (open) => {
    menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
  };

  const isMenuOpen = () => {
    if (hasNativePopover && menu.hasAttribute("popover")) {
      try {
        return menu.matches(":popover-open");
      } catch {
        return false;
      }
    }
    return menu.classList.contains("is-open");
  };

  const openMenu = () => {
    if (hasNativePopover && menu.hasAttribute("popover")) {
      try {
        menu.showPopover();
      } catch {
        /* ignore */
      }
    } else {
      menu.classList.add("is-open");
      setExpanded(true);
    }
  };

  const closeMenu = () => {
    if (hasNativePopover && menu.hasAttribute("popover")) {
      try {
        if (menu.matches(":popover-open")) menu.hidePopover();
      } catch {
        /* ignore */
      }
    } else {
      menu.classList.remove("is-open");
      setExpanded(false);
    }
  };

  let lastCollapsedWidth = 0;
  let rafHandle = 0;

  const updateLayout = (forceMeasure = false) => {
    const headerWidth = header.getBoundingClientRect ? header.getBoundingClientRect().width : inner.clientWidth;
    const currentlyWide = header.classList.contains("is-wide");
    if (!forceMeasure && !currentlyWide && headerWidth <= lastCollapsedWidth) {
      return;
    }

    const wasOpen = !currentlyWide && isMenuOpen();
    header.classList.add("is-measuring", "is-wide");
    menu.classList.remove("is-open");
    if (menu.hasAttribute("popover")) {
      menu.removeAttribute("popover");
    }

    const wide = inner.clientWidth > 0 && inner.scrollWidth <= inner.clientWidth;
    if (wide) {
      header.classList.add("is-wide");
      menu.removeAttribute("popover");
      setExpanded(false);
      lastCollapsedWidth = 0;
    } else {
      header.classList.remove("is-wide");
      menu.setAttribute("popover", "auto");
      lastCollapsedWidth = headerWidth;
      if (wasOpen) {
        openMenu();
      } else {
        setExpanded(false);
      }
    }

    if (typeof requestAnimationFrame === "function") {
      if (rafHandle) cancelAnimationFrame(rafHandle);
      rafHandle = requestAnimationFrame(() => {
        header.classList.remove("is-measuring");
        rafHandle = 0;
      });
    } else {
      header.classList.remove("is-measuring");
    }
  };

  menu.addEventListener("toggle", (evt) => {
    const open = evt?.newState ? evt.newState === "open" : isMenuOpen();
    setExpanded(open);
  });

  if (!hasNativePopover) {
    menuBtn.addEventListener("click", () => {
      if (header.classList.contains("is-wide")) return;
      if (menu.classList.contains("is-open")) {
        closeMenu();
      } else {
        openMenu();
      }
    });
    document.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape" && !header.classList.contains("is-wide") && menu.classList.contains("is-open")) {
        closeMenu();
        menuBtn.focus();
      }
    });
    document.addEventListener("click", (evt) => {
      if (header.classList.contains("is-wide") || !menu.classList.contains("is-open")) return;
      if (!menu.contains(evt.target) && !menuBtn.contains(evt.target)) {
        closeMenu();
      }
    });
  }

  const navLinks = Array.from(menu.querySelectorAll("a[href]"));
  const syncCurrentLink = () => {
    const hash = typeof window !== "undefined" ? window.location.hash : "";
    for (const a of navLinks) {
      const href = a.getAttribute("href") || "";
      if (href.startsWith("#") && ((hash && href === hash) || (!hash && href === "#dictation"))) {
        a.setAttribute("aria-current", "page");
      } else {
        a.removeAttribute("aria-current");
      }
    }
  };
  syncCurrentLink();
  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("hashchange", syncCurrentLink);
  }

  menu.addEventListener("click", (evt) => {
    const link = evt.target?.closest?.("a");
    if (!link) return;
    const href = link.getAttribute("href") || "";
    if (href.startsWith("#")) {
      for (const a of navLinks) {
        if (a === link) a.setAttribute("aria-current", "page");
        else a.removeAttribute("aria-current");
      }
    }
    if (!header.classList.contains("is-wide")) {
      closeMenu();
    }
  });

  updateLayout(true);
  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver(() => updateLayout(false));
    ro.observe(header);
    ro.observe(menu);
  } else if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("resize", () => updateLayout(false));
  }
  if (document.fonts?.ready?.then) {
    document.fonts.ready.then(() => updateLayout(true)).catch(() => {});
  }

  return { updateLayout, openMenu, closeMenu };
}

/* Browser DOM Wiring */
if (typeof document !== "undefined" && typeof document.getElementById === "function" && typeof document.querySelectorAll === "function") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => initResponsiveNav(), { once: true });
  } else {
    initResponsiveNav();
  }
  const $id = (id) => document.getElementById(id);

  const refreshBtn = $id("v3-refresh-hf-btn");
  const hfStatusEl = $id("v3-hf-status");
  const exportsMatrixMount = $id("v3-exports-matrix-mount");
  const exportsMount = $id("v3-exports-mount");
  const exportsBadge = $id("v3-exports-badge");
  const futoToggleBtn = $id("v3-futo-toggle-btn");
  const futoQuickPanel = $id("v3-futo-quick-panel");
  const futoArtifactStatusEl = $id("v3-futo-artifact-status");
  const copyFutoUrlBtn = $id("v3-copy-futo-url-btn");
  const guideStatusEl = $id("v3-guide-status");
  const guideStepsMount = $id("v3-guide-steps");
  const guideCmdLabelEl = $id("v3-guide-cmd-label");
  const guideCmdEl = $id("v3-guide-cmd");
  const copyGuideBtn = $id("v3-copy-guide-cmd-btn");

  const dictationInput = $id("v3-dictation-input");
  const dictationRunBtn = $id("v3-dictation-run-btn");
  const dictationClearBtn = $id("v3-dictation-clear-btn");
  const dictationCopyBtn = $id("v3-dictation-copy-btn");
  const dictationOutputEl = $id("v3-dictation-output");
  const dictationStatsEl = $id("v3-dictation-stats");

  const sotaBadgeEl = $id("v3-sota-badge");
  const fleetStripMount = $id("v3-fleet-strip");
  const sotaTableMount = $id("v3-sota-table-mount");

  const anatomyHypEl = $id("v3-anatomy-hyp");
  const anatomyRefEl = $id("v3-anatomy-ref");
  const anatomyRunBtn = $id("v3-anatomy-run-btn");
  const anatomyCopyBtn = $id("v3-anatomy-copy-btn");
  const anatomyEls = {
    outputEl: $id("v3-anatomy-output"),
    deltaBadgeEl: $id("v3-anatomy-delta-badge"),
    metricsMount: $id("v3-anatomy-metrics-mount"),
    opsMount: $id("v3-anatomy-ops-mount"),
    nineClassMount: $id("v3-anatomy-9class-mount"),
    diffMount: $id("v3-anatomy-diff-mount"),
  };

  const arenaPlayBtn = $id("v3-arena-play-btn");
  const arenaSendBtn = $id("v3-arena-send-btn");
  const arenaAudioEl = $id("v3-arena-audio");
  const arenaStatusEl = $id("v3-arena-status");
  const arenaCardsMount = $id("v3-arena-cards");
  const labPanelAnatomy = $id("v3-lab-panel-anatomy");
  const labPanelPostprocess = $id("v3-lab-panel-postprocess");
  const qsModelSel = $id("v3-qs-model");
  const qsMetaEl = $id("v3-qs-meta");
  const qsLabelEl = $id("v3-qs-label");
  const qsCodeEl = $id("v3-qs-code");
  const qsCopyBtn = $id("v3-qs-copy-btn");

  const frontierMount = $id("v3-frontier-mount");
  const frontierBadge = $id("v3-frontier-badge");

  const hfCardsMount = $id("v3-hf-cards");
  const hfTableMount = $id("v3-hf-table-mount");
  const hfDetailsMount = $id("v3-hf-details-mount");

  const brandIn = $id("v3-med-brand");
  const brandList = $id("v3-dgda-brands");
  const dosageSel = $id("v3-med-dosage");
  const timingSel = $id("v3-med-timing");
  const durationSel = $id("v3-med-duration");
  const explainOneBtn = $id("v3-rx-explain-one-btn");
  const addRxBtn = $id("v3-rx-add-btn");
  const sampleRxBtn = $id("v3-rx-sample-btn");
  const clearRxBtn = $id("v3-rx-clear-btn");
  const rxCountBadge = $id("v3-rx-count-badge");
  const rxTableMount = $id("v3-rx-table-mount");
  const rxSpokenEl = $id("v3-rx-spoken");
  const rxAudioStatus = $id("v3-rx-audio-status");
  const rxJsonEl = $id("v3-rx-json");
  const speakBrowserBtn = $id("v3-speak-browser-btn");
  const playHfTtsBtn = $id("v3-play-hf-tts-btn");
  const ttsEpochSel = $id("v3-tts-epoch");
  const ttsSampleSel = $id("v3-tts-sample");
  const ttsShowcaseMetaEl = $id("v3-tts-showcase-meta");
  const ttsAudioEl = $id("v3-tts-audio");
  const copyRxJsonBtn = $id("v3-copy-rx-json-btn");

  const porchaMetaEl = $id("v3-porcha-meta");
  const porchaTableMount = $id("v3-porcha-table-mount");
  const porchaCsvEl = $id("v3-porcha-csv");
  const copyCsvBtn = $id("v3-copy-csv-btn");

  /* Setup guide tabs */
  const renderGuideTab = (tabKey) => {
    const g = DICTATION_GUIDES[tabKey] || DICTATION_GUIDES.futo;
    if (guideStatusEl) guideStatusEl.textContent = `${g.title}: ${g.summary}`;
    if (guideStepsMount) {
      const cards = g.steps.map((st, idx) => {
        const card = makeEl("div", "guide-step-card");
        card.append(
          makeEl("span", "guide-step-num", `Step ${idx + 1}`),
          makeEl("h4", "guide-step-title", st.title),
          makeEl("p", "guide-step-body", st.body),
        );
        return card;
      });
      guideStepsMount.replaceChildren(...cards);
    }
    if (guideCmdLabelEl) guideCmdLabelEl.textContent = g.cmdLabel;
    if (guideCmdEl) guideCmdEl.textContent = g.cmd;
  };
  renderGuideTab("futo");

  document.querySelectorAll("[data-guide-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-guide-tab]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      renderGuideTab(btn.dataset.guideTab || "futo");
    });
  });

  copyGuideBtn?.addEventListener("click", async () => {
    if (await copyText(guideCmdEl?.textContent || "")) flashText(copyGuideBtn, "Copied");
  });

  /* FUTO Voice Input Android quick-setup toggle */
  futoToggleBtn?.addEventListener("click", () => {
    if (!futoQuickPanel) return;
    const isExpanded = futoToggleBtn.getAttribute("aria-expanded") !== "false";
    const nextExpanded = !isExpanded;
    futoToggleBtn.setAttribute("aria-expanded", nextExpanded ? "true" : "false");
    futoToggleBtn.textContent = nextExpanded ? "Hide Android Quick-Setup" : "Show Android Quick-Setup";
    futoQuickPanel.hidden = !nextExpanded;
  });

  copyFutoUrlBtn?.addEventListener("click", async () => {
    if (await copyText(DICTATION_GUIDES.futo.cmd)) flashText(copyFutoUrlBtn, "Copied");
  });

  /* Interactive Bangla Dictation Post-Processor Playground */
  const syncDictationPlayground = () => {
    if (!dictationInput) return;
    const analysis = analyzeDictationPostprocess(dictationInput.value);
    if (dictationOutputEl) dictationOutputEl.textContent = analysis.output;
    if (dictationStatsEl) {
      dictationStatsEl.textContent =
        `NFC normalized: ${analysis.nfcChanged ? "applied" : "clean"} | ` +
        `Punctuation converted: ${analysis.punctReplacements} | ` +
        `Repetition tokens removed: ${analysis.dedupRemovedTokens}`;
    }
  };
  if (dictationInput) {
    dictationInput.value = DICTATION_PLAYGROUND_PRESETS[0].text;
    syncDictationPlayground();
    dictationInput.addEventListener("input", syncDictationPlayground);
  }
  dictationRunBtn?.addEventListener("click", syncDictationPlayground);
  dictationClearBtn?.addEventListener("click", () => {
    if (dictationInput) dictationInput.value = "";
    syncDictationPlayground();
  });
  dictationCopyBtn?.addEventListener("click", async () => {
    if (await copyText(dictationOutputEl?.textContent || "")) flashText(dictationCopyBtn, "Copied");
  });
  document.querySelectorAll("[data-dictation-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.dictationPreset || 0);
      const preset = DICTATION_PLAYGROUND_PRESETS[idx] || DICTATION_PLAYGROUND_PRESETS[0];
      if (dictationInput) dictationInput.value = preset.text;
      syncDictationPlayground();
    });
  });

  /* Autoresearch Live Frontier track filter */
  let latestSnapshots = [];
  let latestBaselinesJson = null;
  let activeSotaFilter = "all";
  let activeSotaMetric = "wer";
  let activeFrontierTrack = "all";

  const syncSotaBoard = () => {
    renderSotaLeaderboardPanel(fleetStripMount, sotaTableMount, sotaBadgeEl, latestSnapshots, latestBaselinesJson, {
      filter: activeSotaFilter,
      metricMode: activeSotaMetric,
    });
  };
  syncSotaBoard();

  document.querySelectorAll("[data-sota-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-sota-filter]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      activeSotaFilter = btn.dataset.sotaFilter || "all";
      syncSotaBoard();
    });
  });

  document.querySelectorAll("[data-sota-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-sota-metric]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      activeSotaMetric = btn.dataset.sotaMetric || "wer";
      syncSotaBoard();
    });
  });

  /* Live Bangla Error Anatomy & Spoken-Punctuation Dictation Lab (merged mode toggle) */
  const setLabMode = (mode) => {
    const isAnatomy = mode !== "postprocess";
    if (labPanelAnatomy) labPanelAnatomy.hidden = !isAnatomy;
    if (labPanelPostprocess) labPanelPostprocess.hidden = isAnatomy;
    document.querySelectorAll("[data-lab-mode]").forEach((b) => {
      b.setAttribute("aria-pressed", (b.dataset.labMode === (isAnatomy ? "anatomy" : "postprocess")) ? "true" : "false");
    });
  };
  document.querySelectorAll("[data-lab-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setLabMode(btn.dataset.labMode || "anatomy"));
  });

  const syncErrorAnatomy = () => {
    if (!anatomyHypEl || !anatomyRefEl) return;
    const analysis = analyzeBanglaErrorAnatomy(anatomyHypEl.value, anatomyRefEl.value);
    renderErrorAnatomyPanel(anatomyEls, analysis);
  };
  const applyAnatomyPreset = (presetKey) => {
    const preset = ERROR_ANATOMY_PRESETS[presetKey] || ERROR_ANATOMY_PRESETS.dhaka_banglish;
    if (anatomyHypEl) anatomyHypEl.value = preset.hyp;
    if (anatomyRefEl) anatomyRefEl.value = preset.ref;
    syncErrorAnatomy();
  };
  if (anatomyHypEl && anatomyRefEl) {
    applyAnatomyPreset("dhaka_banglish");
    anatomyHypEl.addEventListener("input", syncErrorAnatomy);
    anatomyRefEl.addEventListener("input", syncErrorAnatomy);
  }
  anatomyRunBtn?.addEventListener("click", syncErrorAnatomy);
  anatomyCopyBtn?.addEventListener("click", async () => {
    if (await copyText(anatomyEls.outputEl?.textContent || "")) flashText(anatomyCopyBtn, "Copied");
  });
  document.querySelectorAll("[data-anatomy-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-anatomy-preset]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      applyAnatomyPreset(btn.dataset.anatomyPreset || "dhaka_banglish");
    });
  });

  /* Hear & Compare Audio Arena (defaults to crisp sample_00.wav) */
  let activeArenaFile = "sample_00.wav";
  let arenaBlobUrl = null;
  let lastArenaState = null;
  const syncAudioArena = () => {
    lastArenaState = renderAudioArena(arenaCardsMount, arenaStatusEl, arenaPlayBtn, activeArenaFile, latestTtsPairs);
  };
  document.querySelectorAll("[data-arena-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeArenaFile = btn.dataset.arenaSample || "sample_00.wav";
      document.querySelectorAll("[data-arena-sample]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      syncAudioArena();
    });
  });
  arenaPlayBtn?.addEventListener("click", async () => {
    const candidates = resolveTtsSampleUrls(["e2_s750", bestTtsEpoch, latestTtsEpoch], activeArenaFile);
    if (arenaStatusEl) arenaStatusEl.textContent = `Fetching 24 kHz ${activeArenaFile} from Hugging Face Hub...`;
    for (const url of candidates) {
      try {
        const resp = await fetch(url);
        if (!resp.ok) continue;
        const blob = await resp.blob();
        if (arenaBlobUrl) URL.revokeObjectURL(arenaBlobUrl);
        arenaBlobUrl = URL.createObjectURL(blob);
        if (arenaAudioEl) {
          arenaAudioEl.src = arenaBlobUrl;
          await arenaAudioEl.play().catch(() => {});
        }
        if (arenaStatusEl) arenaStatusEl.textContent = `Playing live 24 kHz sample: ${url.split("/samples/")[1]}`;
        return;
      } catch {
        /* try next candidate */
      }
    }
    if (arenaStatusEl) arenaStatusEl.textContent = `Audio unavailable offline for ${activeArenaFile}; transcripts below remain live.`;
  });
  arenaSendBtn?.addEventListener("click", () => {
    if (!lastArenaState) syncAudioArena();
    setLabMode("anatomy");
    if (anatomyHypEl) anatomyHypEl.value = lastArenaState?.whisperTxt || "";
    if (anatomyRefEl) anatomyRefEl.value = lastArenaState?.refTxt || "";
    syncErrorAnatomy();
    const labEl = $id("error-anatomy-lab");
    if (labEl && typeof labEl.scrollIntoView === "function") {
      labEl.scrollIntoView({ behavior: "smooth" });
    }
  });

  /* Model-Aware Developer Quickstart Workbench */
  let activeQsTab = "python";
  const syncQuickstart = () => {
    const mk = String(qsModelSel?.value || "asr_mobile");
    const info = QUICKSTART_MODELS[mk] || QUICKSTART_MODELS.asr_mobile;
    const sn = buildQuickstartSnippet(mk, activeQsTab);
    if (qsMetaEl) qsMetaEl.textContent = `${info.repo} | ${info.meta}`;
    if (qsLabelEl) qsLabelEl.textContent = sn.label;
    if (qsCodeEl) qsCodeEl.textContent = sn.code;
  };
  syncQuickstart();
  qsModelSel?.addEventListener("change", syncQuickstart);
  document.querySelectorAll("[data-qs-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeQsTab = btn.dataset.qsTab || "python";
      document.querySelectorAll("[data-qs-tab]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      syncQuickstart();
    });
  });
  qsCopyBtn?.addEventListener("click", async () => {
    if (await copyText(qsCodeEl?.textContent || "")) flashText(qsCopyBtn, "Copied");
  });

  document.querySelectorAll("[data-frontier-track]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-frontier-track]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      activeFrontierTrack = btn.dataset.frontierTrack || "all";
      const coreSnaps = latestSnapshots.filter((s) => ["asr", "asr_mobile", "doc", "tts"].includes(s.track));
      renderAutoresearchFrontierPanel(frontierMount, frontierBadge, coreSnaps, activeFrontierTrack);
    });
  });

  /* Brand datalist */
  if (brandList) {
    const seen = new Set();
    const opts = [];
    for (const entry of BD_MEDICINES) {
      if (seen.has(entry.brand)) continue;
      seen.add(entry.brand);
      opts.push(makeEl("option", "", null, { value: entry.brand }));
    }
    brandList.replaceChildren(...opts);
  }

  let rxState = DEFAULT_RX_ITEMS.map((item) => ({ ...item }));
  let latestTtsEpoch = null;
  let bestTtsEpoch = null;
  let latestTtsPairs = [];
  let ttsBlobUrl = null;

  const syncTtsShowcaseUi = () => {
    const sampleFile = String(ttsSampleSel?.value || "sample_04.wav");
    const sampleInfo = TTS_SHOWCASE_SAMPLES.find((s) => s.file === sampleFile) || TTS_SHOWCASE_SAMPLES[4];
    if (playHfTtsBtn) playHfTtsBtn.textContent = `Play 24 kHz HF TTS Sample (${sampleInfo.file})`;
    if (ttsShowcaseMetaEl) {
      const pair = latestTtsPairs[sampleInfo.idx];
      if (pair && typeof pair === "object") {
        const refTxt = pair.ref || sampleInfo.prompt;
        const wHyp = pair.hyp || "pending";
        const sHyp = pair.shobdo_asr_hyp || "pending";
        ttsShowcaseMetaEl.textContent = `24 kHz Prompt: ${refTxt} | Whisper: ${wHyp} | Shobdo-ASR: ${sHyp}`;
      } else {
        ttsShowcaseMetaEl.textContent = `24 kHz Showcase Prompt (${sampleInfo.label}): ${sampleInfo.prompt}`;
      }
    }
  };
  syncTtsShowcaseUi();
  syncAudioArena();
  ttsSampleSel?.addEventListener("change", syncTtsShowcaseUi);

  const syncRx = () => {
    renderPrescriptionPanel(rxTableMount, rxSpokenEl, rxJsonEl, rxCountBadge, rxState, (idx) => {
      rxState.splice(idx, 1);
      syncRx();
    });
  };
  syncRx();

  const readFormItem = () => ({
    brand: String(brandIn?.value || "").trim(),
    dosage: String(dosageSel?.value || "1+0+1"),
    timing: String(timingSel?.value || "খাওয়ার পর"),
    duration: String(durationSel?.value || "৫ দিন"),
  });

  explainOneBtn?.addEventListener("click", () => {
    const item = readFormItem();
    if (!item.brand) return;
    rxState = [item];
    syncRx();
  });

  addRxBtn?.addEventListener("click", () => {
    const item = readFormItem();
    if (!item.brand) return;
    rxState.push(item);
    syncRx();
  });

  sampleRxBtn?.addEventListener("click", () => {
    rxState = DEFAULT_RX_ITEMS.map((item) => ({ ...item }));
    syncRx();
  });

  clearRxBtn?.addEventListener("click", () => {
    rxState = [];
    syncRx();
  });

  document.querySelectorAll("[data-rx-quick]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (brandIn) brandIn.value = btn.dataset.rxQuick || "Napa";
      if (dosageSel && btn.dataset.rxDose) dosageSel.value = btn.dataset.rxDose;
      if (timingSel && btn.dataset.rxTiming) timingSel.value = btn.dataset.rxTiming;
      if (durationSel && btn.dataset.rxDays) durationSel.value = btn.dataset.rxDays;
      rxState = [readFormItem()];
      syncRx();
    });
  });

  speakBrowserBtn?.addEventListener("click", () => {
    const text = (rxSpokenEl?.textContent || "").trim();
    if (!text) return;
    if (typeof window === "undefined" || typeof window.speechSynthesis === "undefined") {
      if (rxAudioStatus) rxAudioStatus.textContent = "Browser SpeechSynthesis is unavailable here; try the HF TTS sample player.";
      return;
    }
    try {
      window.speechSynthesis.cancel();
      const utt = new SpeechSynthesisUtterance(text);
      const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
      const bnVoice = voices.find((v) => /^bn/i.test(v.lang));
      if (bnVoice) utt.voice = bnVoice;
      utt.lang = bnVoice?.lang || "bn-BD";
      utt.rate = 0.95;
      window.speechSynthesis.speak(utt);
      if (rxAudioStatus) {
        rxAudioStatus.textContent = bnVoice
          ? `Speaking with browser voice ${bnVoice.name} (${bnVoice.lang}).`
          : "Dispatched bn-BD utterance to browser SpeechSynthesis.";
      }
    } catch (err) {
      if (rxAudioStatus) rxAudioStatus.textContent = err?.message || String(err);
    }
  });

  playHfTtsBtn?.addEventListener("click", async () => {
    const selectedEpoch = String(ttsEpochSel?.value || "auto");
    const epochHints = selectedEpoch !== "auto" ? [selectedEpoch] : [bestTtsEpoch, latestTtsEpoch];
    const sampleFile = String(ttsSampleSel?.value || "sample_04.wav");
    const candidates = resolveTtsSampleUrls(epochHints, sampleFile);
    if (rxAudioStatus) rxAudioStatus.textContent = `Probing 24 kHz Shobdo-TTS-v3 HF Hub ${sampleFile}...`;
    for (const url of candidates) {
      try {
        const resp = await fetch(url);
        if (!resp.ok) continue;
        const blob = await resp.blob();
        if (ttsBlobUrl) URL.revokeObjectURL(ttsBlobUrl);
        ttsBlobUrl = URL.createObjectURL(blob);
        if (ttsAudioEl) {
          ttsAudioEl.src = ttsBlobUrl;
          await ttsAudioEl.play().catch(() => {});
        }
        if (rxAudioStatus) rxAudioStatus.textContent = `Playing 24 kHz live HF sample: ${url.split("/samples/")[1]}`;
        return;
      } catch {
        /* try next candidate epoch */
      }
    }
    if (rxAudioStatus) {
      rxAudioStatus.textContent = `Awaiting live HF checkpoint (samples/epoch_*/${sampleFile} on muhib-karim/shobdo-v3-tts).`;
    }
  });

  copyRxJsonBtn?.addEventListener("click", async () => {
    if (await copyText(rxJsonEl?.textContent || "")) flashText(copyRxJsonBtn, "Copied");
  });

  let activePorchaIdx = 0;
  const syncPorcha = (idx) => {
    activePorchaIdx = idx;
    renderPorchaPanel(porchaMetaEl, porchaTableMount, porchaCsvEl, PORCHA_PRESETS[idx]);
  };
  syncPorcha(0);

  document.querySelectorAll("[data-porcha-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-porcha-preset]").forEach((b) => b.setAttribute("aria-pressed", b === btn ? "true" : "false"));
      syncPorcha(Number(btn.dataset.porchaPreset || 0));
    });
  });

  copyCsvBtn?.addEventListener("click", async () => {
    const csv = porchaPresetToCsv(PORCHA_PRESETS[activePorchaIdx]);
    if (await copyText(csv)) flashText(copyCsvBtn, "Copied");
  });

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = $id(btn.dataset.copyTarget);
      if (target && await copyText(target.textContent || "")) flashText(btn, "Copied");
    });
  });

  async function refreshAllLiveData() {
    if (hfStatusEl) {
      hfStatusEl.className = "status-line";
      hfStatusEl.textContent = "Fetching live eval_metrics.json (7 repos), baselines_v3.json, and offline_exports.json from Hugging Face Hub...";
    }
    const metricEntries = [
      ["asr", V3_HF_REPOS.asr],
      ["asr_mobile", V3_HF_REPOS.asr_mobile],
      ["asr_ctc", V3_HF_REPOS.asr_ctc],
      ["asr_qwen", V3_HF_REPOS.asr_qwen],
      ["rescorer", V3_HF_REPOS.rescorer],
      ["doc", V3_HF_REPOS.doc],
      ["tts", V3_HF_REPOS.tts],
    ];
    const exportEntries = [
      ["asr_mobile", V3_HF_REPOS.asr_mobile],
      ["asr", V3_HF_REPOS.asr],
    ];

    const [snapshots, exportSnapshots, baselinesJson] = await Promise.all([
      Promise.all(
        metricEntries.map(async ([key, spec]) => {
          try {
            const resp = await fetch(spec.metricsUrl, { cache: "no-store" });
            if (!resp.ok) return parseHfMetricsSnapshot(key, spec, null, `HTTP ${resp.status}`);
            const json = await resp.json();
            return parseHfMetricsSnapshot(key, spec, json);
          } catch {
            return parseHfMetricsSnapshot(key, spec, null, "offline / pending");
          }
        }),
      ),
      Promise.all(
        exportEntries.map(async ([key, spec]) => {
          try {
            const resp = await fetch(spec.offlineExportsUrl, { cache: "no-store" });
            if (!resp.ok) return parseOfflineExportsSnapshot(key, spec, null, `HTTP ${resp.status}`);
            const json = await resp.json();
            return parseOfflineExportsSnapshot(key, spec, json);
          } catch {
            return parseOfflineExportsSnapshot(key, spec, null, "offline / pending");
          }
        }),
      ),
      (async () => {
        try {
          const resp = await fetch(V3_HF_REPOS.baselinesUrl, { cache: "no-store" });
          if (!resp.ok) return null;
          return await resp.json();
        } catch {
          return null;
        }
      })(),
    ]);

    const coreSnapshots = snapshots.filter((s) => ["asr", "asr_mobile", "doc", "tts"].includes(s.track));
    const ttsSnap = snapshots.find((s) => s.track === "tts");
    if (ttsSnap?.epochTag) latestTtsEpoch = ttsSnap.epochTag;
    if (ttsSnap?.bestEpochTag) bestTtsEpoch = ttsSnap.bestEpochTag;
    if (Array.isArray(ttsSnap?.pairs)) {
      latestTtsPairs = ttsSnap.pairs;
      syncTtsShowcaseUi();
      syncAudioArena();
    }

    latestSnapshots = snapshots;
    latestBaselinesJson = baselinesJson;
    syncSotaBoard();
    renderOfflineMatrix(exportsMatrixMount, exportSnapshots);
    renderOfflineExportsPanel(exportsMount, exportsBadge, exportSnapshots);
    renderAutoresearchFrontierPanel(frontierMount, frontierBadge, coreSnapshots, activeFrontierTrack);
    renderBenchmarkGrid(hfCardsMount, hfTableMount, coreSnapshots, hfDetailsMount);

    if (futoArtifactStatusEl) {
      const mobileSnap = exportSnapshots.find((s) => s.track === "asr_mobile");
      const q5 = mobileSnap?.items?.find((it) => it.slot === "gguf_q5_0") || mobileSnap?.items?.find((it) => it.slot === "gguf_q4_k");
      if (q5) {
        const meta = [q5.sizeLabel, q5.shaPrefix ? `sha256:${q5.shaPrefix}` : null].filter(Boolean).join(" | ");
        futoArtifactStatusEl.textContent = `Mobile GGUF ready: ${q5.filename}${meta ? ` (${meta})` : ""}`;
      } else {
        futoArtifactStatusEl.textContent = "Pending export on Colab (expected mobile path: gguf/ggml-shobdo-asr-v3-mobile-q5_0.bin).";
      }
    }

    const liveMetrics = snapshots.filter((s) => s.status === "live").length;
    const liveExports = exportSnapshots.filter((s) => s.status === "live").length;
    const baseTxt = baselinesJson ? ", baselines live" : ", baselines snapshot";
    if (hfStatusEl) {
      hfStatusEl.className = liveMetrics || liveExports ? "status-line ready" : "status-line";
      hfStatusEl.textContent = liveMetrics || liveExports
        ? `Live HF Hub synced: ${liveMetrics}/7 repos, ${liveExports}/2 offline export manifests${baseTxt}.`
        : "Offline preview mode: showing verified v3.5 snapshot (7 repos).";
    }
  }

  refreshBtn?.addEventListener("click", refreshAllLiveData);
  refreshAllLiveData();
}
