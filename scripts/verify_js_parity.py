"""Verify 100% bit-for-bit parity between Python and JavaScript front-ends for Voice (v1+v2), Golden 100+ Phonology, Norm, and Sense."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shobdo import SenseONNX
from shobdo_norm import normalize_text
from shobdo_sense.frontend import MODE_BN, MODE_DIALECT, MODE_FIX, MODE_MIX, SYMBOLS as S_SYMS, encode_source, mix_latin_bias_ids
from shobdo_voice.text import frontend_fingerprint, normalize_bangla, phonemize

GOLDEN_PATH = ROOT / "tests" / "fixtures" / "phonology_parity_golden.json"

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

VOICE_V2_SENTENCES = [
    "বিপরীত অপরাধী আশাহত প্রসারিত সংসদীয় জলীয়।",
    "আমি কাজ করছি আর কথা বলছি, দেখেছি অনেক কিছু।",
    "কালভার্ট আর ব্যাঙ্কিং, শব্দ ও ব্যক্তি।",
    "আফশোস মুখ লাভ ভারতসচিব মা-বাবা।",
    "নজরুল আর গণপ্রজাতন্ত্রী বাংলাদেশ।",
    "ড. মো. করিমের জ্বর ৯৮.৬°F।",
    "মোঃ কামাল ১৬ই ডিসেম্বর ১৯৭১ ও ২৬/০৩/২০২৬।",
    "৳১,২৫,০০০.৫০ এবং ১০-১৫ জন ও -৪২ ডিগ্রি।",
    "+৮৮০১৭১২-৩৪৫৬৭৮ এবং ১,০০,০০,০০,০০০ টাকা।",
    "BBC ও AI-এর COVID-19 meeting এখন চলছে।",
    "সকাল ১০:৩০ AM-এ ৩/৪ অংশ ও ৫০% ছাড়।",
    "১ম থেকে ২০শ এবং ২৫তম বার্ষিকী।",
    "৫.৫ কিমি আর ২.৫ কেজি এবং ১২৮ GB।",
    "ট্যাক্সি আর ফ্যামিলি, অফিস ও ফোকাস।",
    "হয়েছে সময় দেয় এবং চ্যানেলটি রাজনৈতিক।",
]

NORM_CASES = [
    "১০-১৫",
    "-৪২",
    "-12.5%",
    "-42.5",
    "-৳50",
    "৳50.75",
    "৳১,২৫,০০০.৫০",
    "৳২.৫ কোটি",
    "ড. মো. করিমের জ্বর ৯৮.৬°F।",
    "মোঃ কামাল",
    "১৬ই ডিসেম্বর ১৯৭১ ও ২৬/০৩/২০২৬",
    "+৮৮০১৭১২-৩৪৫৬৭৮",
    "১,০০,০০,০০,০০০",
    "BBC ও AI-এর COVID-19 meeting",
    "১০:৩০ AM",
    "৮:০০",
    "১ম ২য় ৩য় ১০ম ২০শ ২৫তম",
    "৯৮.৬% এবং ৩/৪ অংশ",
    "৫ কিমি ও ১২ কেজি ও ২৫৬ MB",
]

SENSE_CASES = [
    (MODE_BN, "ami kal office e jabo na"),
    (MODE_MIX, "kal amar office e meeting ache"),
    (MODE_DIALECT, "তোর নাম কিতা?"),
    (MODE_DIALECT, "afne kila asoin?"),
    (MODE_FIX, "আমি আজ সকালে বা\u09a1\u09bcি যাব কাল কে।"),
]


def _verify_golden_python() -> dict:
    if not GOLDEN_PATH.is_file():
        raise FileNotFoundError(f"Missing golden phonology parity fixture: {GOLDEN_PATH}")
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    cases = golden["cases"]
    if len(cases) < 100:
        raise AssertionError(f"Expected >= 100 golden cases in {GOLDEN_PATH}, found {len(cases)}")
    if golden["fingerprints"]["v1"] != frontend_fingerprint(1) or golden["fingerprints"]["v2"] != frontend_fingerprint(2):
        raise AssertionError("Golden fixture frontend fingerprint mismatch")
    for c in cases:
        got_norm = normalize_text(c["text"]) if c["normalize"] else normalize_bangla(c["text"])
        if got_norm != c["normalized"]:
            raise AssertionError(f"Golden Python norm mismatch on {c['id']}: {got_norm!r} != {c['normalized']!r}")
        if "expect_error" in c:
            try:
                phonemize(c["text"], mode=c["mode"], rules=c["rules"], schema=c["schema"], normalize=c["normalize"])
            except ValueError as exc:
                if str(exc) != c["expect_error"]:
                    raise AssertionError(f"Golden Python error mismatch on {c['id']}: {exc!r} != {c['expect_error']!r}")
            else:
                raise AssertionError(f"Golden Python expected error on {c['id']}")
        else:
            ph = phonemize(c["text"], mode=c["mode"], rules=c["rules"], schema=c["schema"], normalize=c["normalize"])
            if (
                list(ph.symbols) != c["symbols"]
                or list(ph.ids) != c["ids"]
                or list(ph.weight) != c["weights"]
                or list(ph.unknown) != c["unknown"]
            ):
                raise AssertionError(f"Golden Python phoneme mismatch on {c['id']}")
    return golden


def main():
    golden = _verify_golden_python()
    py_voice = {s: {"ids": list(p.ids), "weights": list(p.weight)} for s in VOICE_SENTENCES for p in (phonemize(s),)}
    py_norm = {s: normalize_text(s) for s in NORM_CASES}
    py_voice_v2 = {
        s: {
            "s1": {"ids": list(p1.ids), "weights": list(p1.weight)},
            "s2": {"ids": list(p2.ids), "weights": list(p2.weight)},
        }
        for s in VOICE_V2_SENTENCES
        for p1, p2 in ((phonemize(s, rules="v2", schema=1, normalize=True), phonemize(s, rules="v2", schema=2, normalize=True)),)
    }
    py_sense = [{"mode": m, "text": t, "ids": ids, "feats": feats} for m, t in SENSE_CASES for ids, feats in (encode_source(t, m),)]
    tok_path = ROOT / "web" / "models" / "shobdo-sense-tokenizer.json"
    pieces = json.loads(tok_path.read_text(encoding="utf-8"))["pieces"] if tok_path.exists() else ["<pad>", "</s>", "<unk>", "[Barishal]", "\u2581office", "\u2581meeting"]
    mix_probes = ["kal amar office e meeting ache", "deploy korbo Kubernetes e", "আমি বাংলায় গান গাই"]
    py_mix = {t: mix_latin_bias_ids(t, pieces) for t in mix_probes}
    nfc_pieces = ["<pad>", "</s>", "<unk>", "[Barishal]", "\u2581বা\u09a1\u09bcি", "\u2581খে\u09af\u09bcেছ"]
    py_nfc = SenseONNX._decode_sp([3, 4, 5], nfc_pieces)
    js_payload = json.dumps(
        {
            "golden": golden,
            "pyVoice": py_voice,
            "pyNorm": py_norm,
            "pyVoiceV2": py_voice_v2,
            "syms": list(S_SYMS),
            "pySense": py_sense,
            "pyMix": py_mix,
            "nfcPieces": nfc_pieces,
            "pyNfc": py_nfc,
        },
        ensure_ascii=False,
    )
    js = r"""
import fs from 'node:fs';
import { normalizeText } from './web/src/normalizer.js';
import {
  VOICE_FRONTEND_FINGERPRINT,
  VOICE_FRONTEND_FINGERPRINT_V2,
  normalizeBangla,
  phonemize,
} from './web/src/phonology.js';
import { decodeSentencePiece, encodeSenseSource, mixLatinBiasIds } from './web/src/sense_frontend.js';

const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const { golden, pyVoice, pyNorm, pyVoiceV2, syms, pySense, pyMix, nfcPieces, pyNfc } = data;

if (VOICE_FRONTEND_FINGERPRINT !== golden.fingerprints.v1 || VOICE_FRONTEND_FINGERPRINT_V2 !== golden.fingerprints.v2) {
  console.error('FINGERPRINT MISMATCH'); process.exit(1);
}
for (const c of golden.cases) {
  const gotNorm = c.normalize ? normalizeText(c.text) : normalizeBangla(c.text);
  if (gotNorm !== c.normalized) {
    console.error('GOLDEN NORM MISMATCH:', c.id, c.normalized, gotNorm); process.exit(1);
  }
  if (c.expect_error) {
    let err = null;
    try { phonemize(c.text, c.mode, { rules: c.rules, schema: c.schema, normalize: c.normalize }); }
    catch (e) { err = String(e.message || e); }
    if (err !== c.expect_error) {
      console.error('GOLDEN ERR MISMATCH:', c.id, c.expect_error, err); process.exit(1);
    }
  } else {
    const got = phonemize(c.text, c.mode, { rules: c.rules, schema: c.schema, normalize: c.normalize });
    for (const k of ['symbols', 'ids', 'weights', 'unknown']) {
      if (JSON.stringify(got[k]) !== JSON.stringify(c[k])) {
        console.error('GOLDEN MISMATCH:', c.id, k, c[k], got[k]); process.exit(1);
      }
    }
  }
}
for (const [sent, exp] of Object.entries(pyVoice)) {
  const got = phonemize(sent);
  if (JSON.stringify(got.ids) !== JSON.stringify(exp.ids) || JSON.stringify(got.weights) !== JSON.stringify(exp.weights)) {
    console.error('VOICE MISMATCH:', sent, exp, got); process.exit(1);
  }
}
for (const [src, exp] of Object.entries(pyNorm)) {
  const got = normalizeText(src);
  if (got !== exp) {
    console.error('NORM MISMATCH:', src, 'EXP:', exp, 'GOT:', got); process.exit(1);
  }
  if (normalizeText(got) !== got) {
    console.error('NORM NOT IDEMPOTENT:', src, got); process.exit(1);
  }
}
for (const [sent, exp] of Object.entries(pyVoiceV2)) {
  const g1 = phonemize(sent, 'phonological', { rules: 'v2', schema: 1, normalize: true });
  const g2 = phonemize(sent, 'phonological', { rules: 'v2', schema: 2, normalize: true });
  if (JSON.stringify(g1.ids) !== JSON.stringify(exp.s1.ids) || JSON.stringify(g1.weights) !== JSON.stringify(exp.s1.weights)) {
    console.error('VOICE V2 S1 MISMATCH:', sent, exp.s1, g1); process.exit(1);
  }
  if (JSON.stringify(g2.ids) !== JSON.stringify(exp.s2.ids) || JSON.stringify(g2.weights) !== JSON.stringify(exp.s2.weights)) {
    console.error('VOICE V2 S2 MISMATCH:', sent, exp.s2, g2); process.exit(1);
  }
}
for (const item of pySense) {
  const got = encodeSenseSource(item.text, item.mode, syms);
  if (JSON.stringify(got.ids) !== JSON.stringify(item.ids) || JSON.stringify(got.feats) !== JSON.stringify(item.feats)) {
    console.error('SENSE MISMATCH:', item.text); process.exit(1);
  }
}
const tokPath = './web/models/shobdo-sense-tokenizer.json';
const pieces = fs.existsSync(tokPath) ? JSON.parse(fs.readFileSync(tokPath, 'utf8')).pieces : ["<pad>", "</s>", "<unk>", "[Barishal]", "\u2581office", "\u2581meeting"];
for (const [txt, exp] of Object.entries(pyMix)) {
  const got = mixLatinBiasIds(txt, pieces);
  if (JSON.stringify(got) !== JSON.stringify(exp)) {
    console.error('MIX BIAS MISMATCH:', txt, exp, got); process.exit(1);
  }
}
const nfcGot = decodeSentencePiece([3, 4, 5], nfcPieces);
if (nfcGot !== pyNfc) {
  console.error('NFC DECODE MISMATCH:', nfcGot); process.exit(1);
}
console.log(
  'PARITY OK: ' + golden.cases.length + ' golden phonology + ' + Object.keys(pyVoice).length + ' v1 voice + ' +
  Object.keys(pyVoiceV2).length + ' v2 voice (s1+s2) + ' + Object.keys(pyNorm).length + ' norm + ' +
  pySense.length + ' sense + ' + Object.keys(pyMix).length + ' mix-bias + NFC decode.'
);
"""
    subprocess.run(["node", "--input-type=module", "-e", js], input=js_payload, text=True, cwd=str(ROOT), check=True)


if __name__ == "__main__":
    main()
