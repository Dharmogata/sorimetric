"""N-best rescoring of Whisper beams with sorimetric's character n-gram LM.

    score(h) = AM(h) + lam * LM(h)

AM(h) is Whisper's length-normalised log-probability of the beam
(``sequences_scores``); LM(h) is the mean natural-log probability per
character under a linear mixture of two char 5-gram LMs: one on the
in-domain training transcripts (leak-free split) and one on public news
text (korean-english-park, normalised the same way). Mixture weights are
fitted by EM on the dev transcripts; lam is picked on dev CER; the test
set is touched once, at the end.

Usage:
    python rescore.py WORK_DIR NEWS_TXT RESULTS_DIR --tag ft-small
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from sorimetric.lm import CharNgramLM, em_weights
from sorimetric.metrics import score
from sorimetric.normalize import DEFAULT
from sorimetric.stats import bootstrap_ci, paired_bootstrap


def read_tsv(p: Path) -> dict[str, str]:
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        uid, _, text = line.partition("\t")
        out[uid] = text
    return out


def read_nbest(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("news", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("--tag", default="ft-small")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--news_n", type=int, default=40000)
    ap.add_argument("--order", type=int, default=5)
    args = ap.parse_args()
    R = args.results

    in_dom = [DEFAULT(l) for l in (args.work / "lm_train.txt").read_text(encoding="utf-8").splitlines()]
    news = [l for l in args.news.read_text(encoding="utf-8").splitlines() if l.strip()]
    news = [DEFAULT(l) for l in random.Random(0).sample(news, min(args.news_n, len(news)))]
    news = [l for l in news if l]
    dev_ref = read_tsv(R / "dev_ref.tsv")
    test_ref = read_tsv(R / "test_ref.tsv")
    dev_text = [DEFAULT(t) for t in dev_ref.values()]

    lms = [CharNgramLM(args.order).fit(in_dom), CharNgramLM(args.order).fit(news)]
    w = em_weights(lms, dev_text)

    def lm_score(text: str) -> float:
        t = DEFAULT(text)
        if not t:
            return -10.0
        p = np.vstack([m.token_probs([t]) for m in lms])
        return float(np.log((w[:, None] * p).sum(axis=0)).mean())

    def pick(nb: list[dict], lam: float) -> list[str]:
        out = []
        for row in nb:
            best = max(row["_scored"], key=lambda c: c[1] + lam * c[2])
            out.append(best[0])
        return out

    def prep(split: str) -> list[dict]:
        nb = read_nbest(R / f"{args.tag}_beam{args.beams}{'' if split == 'test' else '_' + split}.nbest.jsonl")
        for row in nb:
            row["_scored"] = [(t, am, lm_score(t)) for t, am in row["nbest"]]
        return nb

    dev_nb, test_nb = prep("dev"), prep("test")
    dev_refs = [dev_ref[r["id"]] for r in dev_nb]
    test_refs = [test_ref[r["id"]] for r in test_nb]
    test_ids = [r["id"] for r in test_nb]

    grid = [round(x, 2) for x in np.arange(0, 1.01, 0.05)]
    dev_cer = {lam: score(dev_refs, pick(dev_nb, lam)).cer for lam in grid}
    lam = min(grid, key=lambda l: (dev_cer[l], l))

    base = score(test_refs, pick(test_nb, 0.0), ids=test_ids)
    resc_h = pick(test_nb, lam)
    resc = score(test_refs, resc_h, ids=test_ids)
    oracle_h = [min((c[0] for c in r["_scored"]), key=lambda h, ref=ref: score([ref], [h]).cer)
                for r, ref in zip(test_nb, test_refs)]
    oracle = score(test_refs, oracle_h, ids=test_ids)
    pr = paired_bootstrap(base, resc, "char", n=2000)

    with open(R / f"{args.tag}_beam{args.beams}_lm.tsv", "w", encoding="utf-8") as f:
        for uid, h in zip(test_ids, resc_h):
            f.write(f"{uid}\t{h}\n")
    out = {
        "lm": {"order": args.order, "in_domain_sentences": len(in_dom), "news_sentences": len(news),
               "em_weights": [round(float(x), 3) for x in w],
               "dev_ppl_in": lms[0].perplexity(dev_text), "dev_ppl_news": lms[1].perplexity(dev_text)},
        "dev_cer_by_lambda": dev_cer,
        "lambda": lam,
        "test": {
            "beam_1best": bootstrap_ci(base, "char"),
            "lm_rescored": bootstrap_ci(resc, "char"),
            "nbest_oracle_cer": oracle.cer,
            "paired": pr.__dict__,
        },
    }
    (R / f"{args.tag}_rescore.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["lm"], indent=1))
    print("lambda", lam, "dev CER", dev_cer[0.0], "->", dev_cer[lam])
    print(json.dumps(out["test"], indent=1))


if __name__ == "__main__":
    main()
