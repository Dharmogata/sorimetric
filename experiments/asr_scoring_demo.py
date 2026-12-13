"""Why Korean ASR needs Korean-aware scoring: a controlled demonstration.

Real sentences (NSMC reviews + Korean news), SYNTHETIC hypotheses: errors
are injected by sorimetric.simulate at known rates. This tests the
scoring and analysis code against ground truth; it says nothing about
any real recogniser. For real models see examples/whisper_zeroth.

Three "systems" share the same utterances:
  spacing_heavy  mostly spacing and number-format differences
  acoustic       vowel / batchim / particle confusions, little spacing noise
  acoustic_tuned same as acoustic with 30% fewer acoustic errors

Usage: python experiments/asr_scoring_demo.py DATA_DIR [--n 2000]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from sorimetric.errors import CATEGORIES, analyze
from sorimetric.metrics import score
from sorimetric.normalize import Normalizer
from sorimetric.simulate import ErrorRates, corrupt
from sorimetric.stats import bootstrap_ci, paired_bootstrap

SEED = 7


def sentences(data_dir: Path, n: int) -> list[str]:
    keep = Normalizer(numbers="keep")
    with open(data_dir / "nsmc" / "ratings_test.txt", encoding="utf-8") as f:
        rev = [keep(r["document"]) for r in csv.DictReader(f, delimiter="\t")]
    news = [keep(l) for l in (data_dir / "news" / "korean-english-park.train.ko").read_text(encoding="utf-8").splitlines()[:20000]]
    pool = [s for s in rev + news if 10 <= len(s) <= 80]
    rng = random.Random(SEED)
    # keep some sentences with digits so number formatting shows up
    with_digits = [s for s in pool if any(c.isdigit() for c in s)]
    without = [s for s in pool if not any(c.isdigit() for c in s)]
    return rng.sample(with_digits, n // 10) + rng.sample(without, n - n // 10)


SYSTEMS = {
    "spacing_heavy": ErrorRates(spacing=0.15, split=0.05, particle=0.0, vowel=0.0, batchim=0.0, deletion=0.002, numbers=1.0),
    "acoustic": ErrorRates(spacing=0.01, split=0.0, particle=0.05, vowel=0.05, batchim=0.03, deletion=0.02, numbers=0.0),
    "acoustic_tuned": ErrorRates(spacing=0.01, split=0.0, particle=0.035, vowel=0.035, batchim=0.021, deletion=0.014, numbers=0.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path("experiments/results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    refs = sentences(args.data_dir, args.n)
    ids = [f"utt{i:05d}" for i in range(len(refs))]

    hyps = {}
    for k, (name, rates) in enumerate(SYSTEMS.items()):
        # the two acoustic systems share a random stream so their errors
        # overlap, as two checkpoints of one model would
        rng = random.Random(SEED + (1 if name.startswith("acoustic") else 0))
        hyps[name] = [corrupt(r, rng, rates) for r in refs]

    res: dict = {"utterances": len(refs), "note": "synthetic hypotheses on real sentences", "systems": {}}
    reports = {}
    for name, h in hyps.items():
        rep = score(refs, h, ids)
        raw = score(refs, h, ids, normalizer=Normalizer(numbers="keep"))
        reports[name] = rep
        _, lo, hi = bootstrap_ci(rep, "char", n=1000)
        a = analyze(refs, h)
        res["systems"][name] = {
            "cer": rep.cer, "cer_ci95": [lo, hi], "jer": rep.jer, "wer": rep.wer, "ser": rep.ser,
            "cer_without_number_normalisation": raw.cer,
            "error_category_share": {c: round(v, 4) for c, v in a.shares().items()},
            "top_syllable_confusions": [[r, h_, n] for (r, h_), n in a.syllable_confusions.most_common(8)],
            "top_jamo_confusions": [[s, r, h_, n] for (s, r, h_), n in a.jamo_confusions.most_common(8)],
        }
    p = paired_bootstrap(reports["acoustic"], reports["acoustic_tuned"], "char", n=2000)
    res["paired_acoustic_vs_tuned"] = p.__dict__
    # same comparison on a small test set, to show what too few utterances does
    small = slice(0, 150)
    a_s = score(refs[small], hyps["acoustic"][small], ids[small])
    b_s = score(refs[small], hyps["acoustic_tuned"][small], ids[small])
    res["paired_on_150_utterances"] = paired_bootstrap(a_s, b_s, "char", n=2000).__dict__

    (args.out / "asr_demo.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, s in res["systems"].items():
        print(f"{name:15} CER {s['cer']*100:5.2f}% [{s['cer_ci95'][0]*100:.2f}-{s['cer_ci95'][1]*100:.2f}]"
              f"  JER {s['jer']*100:5.2f}%  WER {s['wer']*100:5.2f}%  raw-number CER {s['cer_without_number_normalisation']*100:5.2f}%")
        print("   ", {c: f"{v*100:.0f}%" for c, v in s["error_category_share"].items() if v})
    for key in ("paired_acoustic_vs_tuned", "paired_on_150_utterances"):
        r = res[key]
        print(key, f"delta {r['delta']*100:+.2f} CI [{r['ci_low']*100:+.2f},{r['ci_high']*100:+.2f}] p={r['p_value']:.3f}")


if __name__ == "__main__":
    main()
