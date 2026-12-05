"""Verify 100% bit-for-bit parity between Python and JavaScript front-ends for Voice and Sense."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shobdo_voice.text import phonemize
from shobdo_sense.frontend import (
    MODE_BN,
    MODE_DIALECT,
    MODE_FIX,
    MODE_MIX,
    SYMBOLS as S_SYMS,
    encode_source,
)

VOICE_SENTENCES = [
    "আমি বাংলায় গান গাই।",
    "বিজ্ঞান ও স্বাধীন দেশের মানুষ, ক্ষমা ও শিক্ষা।",
    "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।",
    "দুঃখ, হঠাৎ, ব্রাহ্মণ, পদ্মা, জন্ম, স্মরণ, ব্যক্তি, ব্যথা, রাস্তা, শান্তি।",
    "২০২৬ সালে অতি সুন্দর নদী ও মধু। কেন এখন এক মন?",
    "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির, জ্ঞান যেথা মুক্ত, যেথা গৃহের প্রাচীর।",
]

SENSE_CASES = [
    (MODE_BN, "ami kal office e jabo na"),
    (MODE_MIX, "kal amar office e meeting ache"),
    (MODE_DIALECT, "তোর নাম কিতা?"),
    (MODE_DIALECT, "afne kila asoin?"),
    (MODE_FIX, "আমি আজ সকালে বা\u09a1\u09bcি যাব কাল কে।"),
]


def main():
    py_voice = {
        s: {"ids": list(phonemize(s).ids), "weights": list(phonemize(s).weight)}
        for s in VOICE_SENTENCES
    }
    py_sense = []
    for m, t in SENSE_CASES:
        ids, feats = encode_source(t, m)
        py_sense.append({"mode": m, "text": t, "ids": ids, "feats": feats})

    js = f"""
import {{ phonemize }} from './web/src/phonology.js';
import {{ encodeSenseSource }} from './web/src/sense_frontend.js';

const pyVoice = {json.dumps(py_voice, ensure_ascii=False)};
for (const [sent, expected] of Object.entries(pyVoice)) {{
  const got = phonemize(sent);
  if (JSON.stringify(got.ids) !== JSON.stringify(expected.ids) ||
      JSON.stringify(got.weights) !== JSON.stringify(expected.weights)) {{
    console.error('VOICE MISMATCH:', sent, expected, got);
    process.exit(1);
  }}
}}

const syms = {json.dumps(list(S_SYMS), ensure_ascii=False)};
const pySense = {json.dumps(py_sense, ensure_ascii=False)};
for (const item of pySense) {{
  const got = encodeSenseSource(item.text, item.mode, syms);
  if (JSON.stringify(got.ids) !== JSON.stringify(item.ids) ||
      JSON.stringify(got.feats) !== JSON.stringify(item.feats)) {{
    console.error('SENSE MISMATCH:', item.text);
    process.exit(1);
  }}
}}
console.log('PARITY OK: ' + Object.keys(pyVoice).length + ' voice sentences + ' + pySense.length + ' sense probes.');
"""
    subprocess.check_call(["node", "--input-type=module", "-e", js], cwd=str(ROOT))


if __name__ == "__main__":
    main()
