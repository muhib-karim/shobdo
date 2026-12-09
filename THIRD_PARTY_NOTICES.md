# Third-Party Notices

Shobdo (শব্দ) builds upon and credits the following open-source models, recipes, datasets, and libraries:

1. **tiny-voca** by Muhammed Nazeem (`n4ze3m/tiny-voca`)
   - License: Apache-2.0
   - Used for: Base 4.5M-parameter source-filter TTS architecture, trainer, forced-alignment pipeline, ONNX export design, and English starting weights (`tiny-voca.pt`).

2. **Alpa & Alpa-Sense** by Ekansh Srivastva (`77ethers/alpa`, `77ethers/alpa-sense`, `alpa.blog`)
   - License: Apache-2.0
   - Used for: Cross-lingual lookup-table transplant methodology, articulatory retroflex seeding, zero-retrain source-filter DSP (`Polish`), and the looped-encoder + KV-cached Flan-T5-small browser architecture (`Alpa-Sense`).

3. **IndicTTS Bengali (`SPRINGLab/IndicTTS_Bengali`)** by IIT Madras / Speech Technology Consortium / SPRINGLab
   - License: CC-BY-4.0
   - Used for: Studio Bengali speech recordings (10.05 h male, 5.01 h female) for Shobdo Voice training and held-out evaluation.

4. **google/flan-t5-small** by Google Research
   - License: Apache-2.0
   - Used for: Pretrained decoder initialization for Shobdo Sense.

5. **AI4Bharat Aksharantar (`ai4bharat/Aksharantar`)** by AI4Bharat
   - License: CC-BY-4.0
   - Used for: Human-verified Bengali romanized-to-native transliteration pairs.

6. **BanglaTLit (`aplycaebous/BanglaTLit`)**
   - License: MIT
   - Used for: Sentence-level Romanized Bangla (Banglish) back-transliteration training and evaluation splits.

7. **Vashantor (`10.17632/bj5jgk878b.2` / `Mukaffi28/Vashantor-A-Large-scale-Multilingual-Benchmark-Dataset`, HF mirror `zmsali/bangla-dialect-normalization`)**
   - License: CC-BY-4.0 (canonical Mendeley Data DOI `10.17632/bj5jgk878b.2`; HF mirror Apache-2.0)
   - Used for: Bangladeshi regional dialect (Chittagong, Noakhali, Sylhet, Barishal, Mymensingh) to Standard Bangla + English pairs.

8. **wav2vec2-lv-60-espeak-cv-ft (`facebook/wav2vec2-lv-60-espeak-cv-ft`)** by Meta AI
   - License: Apache-2.0
   - Used strictly offline for forced phoneme-boundary alignment during training data preparation; no weights enter released models.

9. **BanglaASR (`bangla-speech-processing/BanglaASR`)** and **OpenAI Whisper (`openai/whisper-large-v3-turbo`)**
   - License: MIT
   - Used strictly as independent automated ASR evaluators on held-out audio.

10. **ONNX Runtime Web** by Microsoft
    - License: MIT
    - Used for client-side in-browser WebAssembly/WebGPU inference.

Shobdo is an independent project by Muhib Karim (`muhib-karim`). None of the upstream authors or institutions above has reviewed or endorsed it.
