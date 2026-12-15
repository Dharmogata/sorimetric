"""Build leak-free train / dev / test splits of Zeroth-Korean.

Zeroth-Korean's test speakers do not appear in train, but its text does:
the corpus is ~3,000 sentences each read by several speakers, and 456 of
the 457 test sentences are also read in the training set. Fine-tuning on
the raw train split (or training an LM on its transcripts) would let the
model memorise test sentences. This script therefore:

* drops every training utterance whose text is a test sentence;
* carves a dev set (for LM weight tuning) out of train: whole speakers
  held out, and every other reading of a dev sentence dropped from train,
  so dev is speaker- and text-disjoint from train too;
* writes ref TSVs, the LM training text, and a manifest of row indices.

Usage: python prepare.py DATA_DIR OUT_DIR   (DATA_DIR holds the parquet files)
"""

from __future__ import annotations

import glob
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq


def norm(s: str) -> str:
    return " ".join(s.split())


def main() -> None:
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "speaker_id", "text"]

    test = pq.read_table(data / "test_0.parquet", columns=cols).to_pylist()
    train = []
    for f in sorted(glob.glob(str(data / "train_*.parquet"))):
        for row, r in enumerate(pq.read_table(f, columns=cols).to_pylist()):
            r["file"], r["row"] = Path(f).name, row
            train.append(r)
    for row, r in enumerate(test):
        r["file"], r["row"] = "test_0.parquet", row

    test_text = {norm(r["text"]) for r in test}
    leaked = [r for r in train if norm(r["text"]) in test_text]
    pool = [r for r in train if norm(r["text"]) not in test_text]

    # dev: 6 held-out speakers; then remove their sentences from train
    rng = random.Random(0)
    speakers = sorted({r["speaker_id"] for r in pool})
    dev_spk = set(rng.sample(speakers, 6))
    dev = [r for r in pool if r["speaker_id"] in dev_spk]
    dev_text = {norm(r["text"]) for r in dev}
    tr = [r for r in pool if r["speaker_id"] not in dev_spk and norm(r["text"]) not in dev_text]

    assert not ({norm(r["text"]) for r in tr} & (test_text | dev_text))
    assert not ({r["speaker_id"] for r in tr} & ({r["speaker_id"] for r in test} | dev_spk))

    def dump(rows, name):
        with open(out / f"{name}_ref.tsv", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(f"{r['id']}\t{norm(r['text'])}\n")

    dump(test, "test")
    dump(dev, "dev")
    with open(out / "lm_train.txt", "w", encoding="utf-8") as f:
        for t in sorted({norm(r["text"]) for r in tr}):
            f.write(t + "\n")
    manifest = {
        name: [(r["file"], r["row"], r["id"], norm(r["text"])) for r in rows]
        for name, rows in (("train", tr), ("dev", dev), ("test", test))
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
    stats = {
        "train_raw_utts": len(train),
        "train_utts_reading_a_test_sentence": len(leaked),
        "test_sentences_also_in_train": sum(norm(r["text"]) in {norm(x["text"]) for x in train} for r in test),
        "train_utts": len(tr),
        "train_sentences": len({norm(r["text"]) for r in tr}),
        "train_speakers": len({r["speaker_id"] for r in tr}),
        "dev_utts": len(dev),
        "dev_sentences": len(dev_text),
        "dev_speakers": len(dev_spk),
        "test_utts": len(test),
        "test_speakers": len({r["speaker_id"] for r in test}),
    }
    (out / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
