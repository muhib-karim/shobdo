"""100+ case golden Bangla phonology & grapheme parity suite (shobdo_voice/text.py === web/src/phonology.js)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shobdo_norm import normalize_text
from shobdo_voice.text import (
    frontend_fingerprint,
    normalize_bangla,
    phonemize,
    split_utterances,
    trace_text,
    word_to_phonemes,
)

GOLDEN_FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "phonology_parity_golden.json"
REQUIRED_CATEGORIES = (
    "conjuncts",
    "hasant",
    "nukta",
    "chandrabindu",
    "khanda_ta_visarga",
    "schwa_harmony_v2",
    "numbers_numerals",
    "banglish_codemix",
    "punctuation",
    "edge_strings",
)


def _load_golden() -> dict:
    raw = GOLDEN_FIXTURE_PATH.read_text(encoding="utf-8")
    assert "\u2014" not in raw, "Raw UTF-8 em-dash not allowed in golden fixture"
    return json.loads(raw)


def test_golden_fixture_coverage_and_schema() -> None:
    assert GOLDEN_FIXTURE_PATH.is_file(), f"Missing {GOLDEN_FIXTURE_PATH}"
    data = _load_golden()
    assert data["schema_version"] == 1
    assert data["fingerprints"]["v1"] == frontend_fingerprint(1)
    assert data["fingerprints"]["v2"] == frontend_fingerprint(2)
    cases = data["cases"]
    assert len(cases) >= 100, f"Expected >= 100 golden cases, found {len(cases)}"

    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate golden case IDs"
    by_cat: dict[str, int] = {}
    for c in cases:
        by_cat[c["category"]] = by_cat.get(c["category"], 0) + 1
    for cat in REQUIRED_CATEGORIES:
        assert by_cat.get(cat, 0) >= 10, f"Category {cat!r} has only {by_cat.get(cat, 0)} cases (< 10)"


def test_golden_python_phonology_exact() -> None:
    cases = _load_golden()["cases"]
    for c in cases:
        norm_got = normalize_text(c["text"]) if c["normalize"] else normalize_bangla(c["text"])
        assert norm_got == c["normalized"], f"[{c['id']}] normalized mismatch: {norm_got!r} != {c['normalized']!r}"
        if "expect_error" in c:
            try:
                phonemize(
                    c["text"],
                    mode=c["mode"],
                    rules=c["rules"],
                    schema=c["schema"],
                    normalize=c["normalize"],
                )
            except ValueError as exc:
                assert str(exc) == c["expect_error"], f"[{c['id']}] error mismatch: {exc!r}"
            else:
                raise AssertionError(f"[{c['id']}] expected ValueError({c['expect_error']!r})")
        else:
            ph = phonemize(
                c["text"],
                mode=c["mode"],
                rules=c["rules"],
                schema=c["schema"],
                normalize=c["normalize"],
            )
            assert list(ph.symbols) == c["symbols"], f"[{c['id']}] symbols mismatch"
            assert list(ph.ids) == c["ids"], f"[{c['id']}] ids mismatch"
            assert list(ph.weight) == c["weights"], f"[{c['id']}] weights mismatch"
            assert list(ph.unknown) == c["unknown"], f"[{c['id']}] unknown mismatch"


def test_golden_python_js_byte_for_byte_parity() -> None:
    data = _load_golden()
    trace_probes = [
        "আমি বাংলায় গান গাই। বিজ্ঞান ও স্বাধীন দেশ।",
        "ড. মো. করিমের জ্বর ৯৮.৬°F।",
        "আফশোস মুখ লাভ ভারতসচিব মা-বাবা।",
    ]
    py_traces = {t: trace_text(t, rules="v2", schema=2, normalize=True) for t in trace_probes}
    py_splits = {t: split_utterances(" ".join([t] * 12), max_tokens=80, rules="v2", normalize=True) for t in trace_probes}
    py_words = {}
    for w in ("ক্ষমা", "বিজ্ঞান", "কাঁটা", "ফল", "র\u200d্যাব", "পৌঁছে"):
        for mode in ("phonological", "naive"):
            for schema in (1, 2):
                p, wt, u = word_to_phonemes(w, mode=mode, rules="v2", schema=schema)
                py_words[f"{w}|{mode}|{schema}"] = {"phones": p, "weights": wt, "unknown": u}

    payload = json.dumps(
        {
            "golden": data,
            "trace_probes": py_traces,
            "split_probes": py_splits,
            "word_probes": py_words,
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
  splitUtterances,
  traceText,
  wordToPhonemes,
} from './web/src/phonology.js';

const { golden, trace_probes, split_probes, word_probes } = JSON.parse(fs.readFileSync(0, 'utf8'));
if (VOICE_FRONTEND_FINGERPRINT !== golden.fingerprints.v1 || VOICE_FRONTEND_FINGERPRINT_V2 !== golden.fingerprints.v2) {
  console.error('Fingerprint mismatch');
  process.exit(1);
}
for (const c of golden.cases) {
  const gotNorm = c.normalize ? normalizeText(c.text) : normalizeBangla(c.text);
  if (gotNorm !== c.normalized) {
    console.error('NORM MISMATCH:', c.id, c.normalized, gotNorm);
    process.exit(1);
  }
  if (c.expect_error) {
    let err = null;
    try { phonemize(c.text, c.mode, { rules: c.rules, schema: c.schema, normalize: c.normalize }); }
    catch (e) { err = String(e.message || e); }
    if (err !== c.expect_error) {
      console.error('ERR MISMATCH:', c.id, c.expect_error, err);
      process.exit(1);
    }
  } else {
    const got = phonemize(c.text, c.mode, { rules: c.rules, schema: c.schema, normalize: c.normalize });
    for (const k of ['symbols', 'ids', 'weights', 'unknown']) {
      if (JSON.stringify(got[k]) !== JSON.stringify(c[k])) {
        console.error('GOLDEN MISMATCH:', c.id, k, c[k], got[k]);
        process.exit(1);
      }
    }
  }
}
for (const [k, exp] of Object.entries(word_probes)) {
  const [w, mode, schemaStr] = k.split('|');
  const got = wordToPhonemes(w, mode, null, { rules: 'v2', schema: Number(schemaStr) });
  if (JSON.stringify({ phones: got.phones, weights: got.weights, unknown: got.unknown }) !== JSON.stringify(exp)) {
    console.error('WORD MISMATCH:', k, exp, got);
    process.exit(1);
  }
}
for (const [txt, exp] of Object.entries(trace_probes)) {
  const got = traceText(txt, { rules: 'v2', schema: 2, normalize: true });
  if (JSON.stringify(got) !== JSON.stringify(exp)) {
    console.error('TRACE MISMATCH:', txt);
    process.exit(1);
  }
}
for (const [txt, exp] of Object.entries(split_probes)) {
  const got = splitUtterances(Array(12).fill(txt).join(' '), 80, { rules: 'v2', normalize: true });
  if (JSON.stringify(got) !== JSON.stringify(exp)) {
    console.error('SPLIT MISMATCH:', txt, exp, got);
    process.exit(1);
  }
}
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js],
        input=payload,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"JS golden parity failed:\n{proc.stderr}\n{proc.stdout}"
