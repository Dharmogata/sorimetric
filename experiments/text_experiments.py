"""Reproducible text-side experiments on public Korean corpora.

Corpora (fetched by scripts/fetch_data.sh, not redistributed here):
  * NSMC movie reviews (CC0)      - stands in for a conversational target domain
  * Korean news, korean-english-park (CC BY-SA 3.0) - stands in for a large
    out-of-domain text pool

Experiments:
  1. de-duplication of the review corpus
  2. unsupervised clustering of a mixed pool vs. the true source
  3. LM interpolation: small in-domain + large out-of-domain, EM weights
  4. LM count pruning: size vs. perplexity
  5. Moore-Lewis data selection vs. random selection

Usage: python experiments/text_experiments.py DATA_DIR [--out experiments/results]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np

from sorimetric.data import cluster, dedupe, moore_lewis
from sorimetric.lm import CharNgramLM, em_weights, mixture_perplexity
from sorimetric.normalize import DEFAULT

SEED = 13


def hangul_share(s: str) -> float:
    h = sum("가" <= c <= "힣" for c in s)
    return h / max(1, len(s.replace(" ", "")))


def clean(lines, lo=8, hi=120):
    out = []
    for line in lines:
        s = DEFAULT(line)
        if lo <= len(s) <= hi and hangul_share(s) >= 0.6:
            out.append(s)
    return out


def load(data_dir: Path):
    with open(data_dir / "nsmc" / "ratings.txt", encoding="utf-8") as f:
        reviews_raw = [row["document"] for row in csv.DictReader(f, delimiter="\t") if row["document"]]
    news_raw = (data_dir / "news" / "korean-english-park.train.ko").read_text(encoding="utf-8").splitlines()
    return reviews_raw, news_raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("experiments/results"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    res: dict = {"seed": SEED}
    t0 = time.time()

    reviews_raw, news_raw = load(args.data_dir)

    # 1. dedupe ---------------------------------------------------------
    reviews_all = clean(reviews_raw)
    d = dedupe(reviews_all, threshold=0.8)
    res["dedupe"] = {
        "raw_lines": len(reviews_raw),
        "after_cleaning": len(reviews_all),
        "exact_duplicates": d.exact_dupes,
        "near_duplicates": d.near_dupes,
        "kept": len(d.keep),
        "example_groups": [[reviews_all[i] for i in g[:3]] for g in d.groups[:5]],
    }
    reviews = [reviews_all[i] for i in d.keep]
    news = clean(news_raw)
    news = list(dict.fromkeys(news))  # exact dedupe for news
    res["corpus_sizes"] = {"reviews_after_dedupe": len(d.keep), "news_after_cleaning": len(news)}
    rng.shuffle(reviews)
    rng.shuffle(news)
    print(f"[1] dedupe done {time.time()-t0:.0f}s", res["dedupe"]["exact_duplicates"], res["dedupe"]["near_duplicates"])

    rev_dev, rev_test = reviews[:1000], reviews[1000:2000]
    rev_pool = reviews[2000:]

    # 2. clustering -----------------------------------------------------
    mix = rev_pool[:10000] + news[:10000]
    truth = np.array([0] * 10000 + [1] * 10000)
    rows = []
    for k in (2, 8):
        c = cluster(mix, k=k, seed=SEED)
        agree = sum(np.bincount(truth[c.labels == j], minlength=2).max() for j in range(k))
        clusters = []
        for j in range(k):
            m = c.labels == j
            clusters.append({
                "size": int(m.sum()),
                "review_share": float((truth[m] == 0).mean()),
                "top_terms": [t.strip() for t in c.top_terms[j]],
            })
        rows.append({"k": k, "purity": agree / len(truth), "clusters": clusters})
    res["clustering"] = rows
    print(f"[2] clustering done {time.time()-t0:.0f}s", [r["purity"] for r in rows])

    # 3. interpolation --------------------------------------------------
    order = 5
    small_in = rev_pool[:2000]
    big_out = news[10000:40000]
    lm_in = CharNgramLM(order).fit(small_in)
    lm_out = CharNgramLM(order).fit(big_out)
    lam = em_weights([lm_in, lm_out], rev_dev)
    res["interpolation"] = {
        "order": order,
        "in_domain_sentences": len(small_in),
        "out_of_domain_sentences": len(big_out),
        "test_ppl_in_domain_only": lm_in.perplexity(rev_test),
        "test_ppl_out_of_domain_only": lm_out.perplexity(rev_test),
        "em_weights": {"in_domain": float(lam[0]), "out_of_domain": float(lam[1])},
        "test_ppl_interpolated": mixture_perplexity([lm_in, lm_out], lam, rev_test),
        "test_ppl_equal_weights": mixture_perplexity([lm_in, lm_out], [0.5, 0.5], rev_test),
    }
    print(f"[3] interpolation done {time.time()-t0:.0f}s", res["interpolation"])

    # 4. pruning --------------------------------------------------------
    lm_big = CharNgramLM(order).fit(rev_pool[:40000])
    prune = []
    for mc in (1, 2, 3, 5, 10, 20):
        m = lm_big if mc == 1 else lm_big.pruned(mc)
        prune.append({"min_count": mc, "size": m.size, "test_ppl": m.perplexity(rev_test)})
    res["pruning"] = {"train_sentences": 40000, "order": order, "curve": prune}
    print(f"[4] pruning done {time.time()-t0:.0f}s")

    # 5. Moore-Lewis ----------------------------------------------------
    out_pool = news[40000:71500]
    if len(out_pool) < 31500:
        raise SystemExit(f"need 31500 unused news sentences, have {len(out_pool)}")
    in_pool = rev_pool[2000:5500]
    budget = len(in_pool)
    pool = in_pool + out_pool
    is_rev = np.array([1] * len(in_pool) + [0] * len(out_pool))
    assert len(is_rev) == len(pool)
    seed_in = rev_pool[:1000]  # small in-domain seed, disjoint from pool
    ranked = moore_lewis(pool, seed_in, order=4, seed=SEED)
    sel_ml = ranked[:budget]
    sel_rand = np.random.default_rng(SEED).choice(len(pool), size=budget, replace=False)
    ml_lm = CharNgramLM(order).fit([pool[i] for i in sel_ml])
    rand_lm = CharNgramLM(order).fit([pool[i] for i in sel_rand])
    res["moore_lewis"] = {
        "pool": len(pool),
        "pool_review_share": float(is_rev.mean()),
        "seed_in_domain": len(seed_in),
        "budget": budget,
        "selected_review_share_moore_lewis": float(is_rev[sel_ml].mean()),
        "selected_review_share_random": float(is_rev[sel_rand].mean()),
        "test_ppl_moore_lewis": ml_lm.perplexity(rev_test),
        "test_ppl_random": rand_lm.perplexity(rev_test),
    }
    print(f"[5] moore-lewis done {time.time()-t0:.0f}s", res["moore_lewis"])

    res["runtime_seconds"] = round(time.time() - t0)
    (args.out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()
