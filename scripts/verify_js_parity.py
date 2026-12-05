"""Verify 100% bit-for-bit parity between Python and JavaScript front-ends for Voice and Sense."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shobdo import SenseONNX
from shobdo_sense.frontend import MODE_BN, MODE_DIALECT, MODE_FIX, MODE_MIX, SYMBOLS as S_SYMS, encode_source, mix_latin_bias_ids
from shobdo_voice.text import phonemize

VOICE_SENTENCES = [
    "আমি বাংলায় গান গাই।",
    "বিজ্ঞান ও স্বাধীন দেশের মানুষ, ক্ষমা ও শিক্ষা।",
    "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।",
    "দুঃখ, হঠাৎ, ব্রাহ্মণ, পদ্মা, জন্ম, স্মরণ, ব্যক্তি, ব্যথা, রাস্তা, শান্তি।",
    "২০২৬ সালে অতি সুন্দর নদী ও মধু। কেন এখন এক মন?",
    "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
    "সূর্য ও ধর্ম, হ্যাঁ চিহ্ন আহ্লাদ, স্বাস্থ্য ও লক্ষ্য, তখনও এখনই।",
    "স্কুল ও শ্রম, মুখ লাভ ফুটপাথ খ্রিস্টান, চ্যানেলটি রাজনৈতিক হয়েছে সময় দেয়।",
]
SENSE_CASES = [
    (MODE_BN, "ami kal office e jabo na"),
    (MODE_MIX, "kal amar office e meeting ache"),
    (MODE_DIALECT, "তোর নাম কিতা?"),
    (MODE_DIALECT, "afne kila asoin?"),
    (MODE_FIX, "আমি আজ সকালে বা\u09a1\u09bcি যাব কাল কে।"),
]


def main():
    py_voice = {s: {"ids": list(p.ids), "weights": list(p.weight)} for s in VOICE_SENTENCES for p in (phonemize(s),)}
    py_sense = [{"mode": m, "text": t, "ids": ids, "feats": feats} for m, t in SENSE_CASES for ids, feats in (encode_source(t, m),)]
    tok_path = ROOT / "web" / "models" / "shobdo-sense-tokenizer.json"
    pieces = json.loads(tok_path.read_text(encoding="utf-8"))["pieces"] if tok_path.exists() else ["<pad>", "</s>", "<unk>", "[Barishal]", "\u2581office", "\u2581meeting"]
    mix_probes = ["kal amar office e meeting ache", "deploy korbo Kubernetes e", "আমি বাংলায় গান গাই"]
    py_mix = {t: mix_latin_bias_ids(t, pieces) for t in mix_probes}
    nfc_pieces = ["<pad>", "</s>", "<unk>", "[Barishal]", "\u2581বা\u09a1\u09bcি", "\u2581খে\u09af\u09bcেছ"]
    py_nfc = SenseONNX._decode_sp([3, 4, 5], nfc_pieces)
    js = f"""
import fs from 'node:fs';
import {{ phonemize }} from './web/src/phonology.js';
import {{ decodeSentencePiece, encodeSenseSource, mixLatinBiasIds }} from './web/src/sense_frontend.js';
const pyVoice = {json.dumps(py_voice, ensure_ascii=False)};
for (const [sent, exp] of Object.entries(pyVoice)) {{
  const got = phonemize(sent);
  if (JSON.stringify(got.ids) !== JSON.stringify(exp.ids) || JSON.stringify(got.weights) !== JSON.stringify(exp.weights)) {{
    console.error('VOICE MISMATCH:', sent, exp, got); process.exit(1);
  }}
}}
const syms = {json.dumps(list(S_SYMS), ensure_ascii=False)}, pySense = {json.dumps(py_sense, ensure_ascii=False)};
for (const item of pySense) {{
  const got = encodeSenseSource(item.text, item.mode, syms);
  if (JSON.stringify(got.ids) !== JSON.stringify(item.ids) || JSON.stringify(got.feats) !== JSON.stringify(item.feats)) {{
    console.error('SENSE MISMATCH:', item.text); process.exit(1);
  }}
}}
const tokPath = './web/models/shobdo-sense-tokenizer.json';
const pieces = fs.existsSync(tokPath) ? JSON.parse(fs.readFileSync(tokPath, 'utf8')).pieces : ["<pad>", "</s>", "<unk>", "[Barishal]", "\\u2581office", "\\u2581meeting"];
const pyMix = {json.dumps(py_mix, ensure_ascii=False)};
for (const [txt, exp] of Object.entries(pyMix)) {{
  const got = mixLatinBiasIds(txt, pieces);
  if (JSON.stringify(got) !== JSON.stringify(exp)) {{
    console.error('MIX BIAS MISMATCH:', txt, exp, got); process.exit(1);
  }}
}}
const nfcGot = decodeSentencePiece([3, 4, 5], {json.dumps(nfc_pieces, ensure_ascii=False)});
if (nfcGot !== {json.dumps(py_nfc, ensure_ascii=False)}) {{
  console.error('NFC DECODE MISMATCH:', nfcGot); process.exit(1);
}}
console.log('PARITY OK: ' + Object.keys(pyVoice).length + ' voice sentences + ' + pySense.length + ' sense probes + ' + Object.keys(pyMix).length + ' mix-bias probes + NFC decode.');
"""
    subprocess.check_call(["node", "--input-type=module", "-e", js], cwd=str(ROOT))


if __name__ == "__main__":
    main()
