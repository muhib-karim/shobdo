"""Zero-dependency quickstart: inspect Bengali schwa deletion, vowel harmony,
and conjunct assimilation using Shobdo's deterministic phonology front-end.
"""

from shobdo import Phonology

SENTENCES = [
    "বাড়ি আর বারি, কাঁটা আর কাটা, ছোট গল্প আর বড় স্বপ্ন।",
    "বিজ্ঞান, ক্ষমা, শিক্ষা, পদ্মা, দুঃখ ও ব্রাহ্মণ শব্দগুলোতে ফলা স্পষ্ট।",
    "২০২৬ সালে অতি সুন্দর নদী, মধু, কবি ও ছবি।",
]

for sent in SENTENCES:
    tr = Phonology.trace(sent)
    print("\nInput:", sent)
    print("Tokens:", " ".join(tr["symbols"]))
    for wd in tr["words"]:
        if wd["changed"]:
            rules = "; ".join(r["detail"] for r in wd["rules"])
            print(f"  {wd['word']}: {' '.join(wd['naive'])} -> {' '.join(wd['phonological'])} ({rules})")
