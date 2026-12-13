"""Command line interface: ``sorimetric <command> --help``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .data import cluster, dedupe, moore_lewis
from .errors import CATEGORIES, analyze
from .io import paired, read_transcripts
from .lm import CharNgramLM, em_weights, mixture_perplexity
from .metrics import score
from .normalize import Normalizer
from .stats import bootstrap_ci, paired_bootstrap


def _lines(path: str) -> list[str]:
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _normalizer(args) -> Normalizer:
    return Normalizer(numbers="keep" if args.keep_numbers else "verbalize")


def _scored(args, ref_path, hyp_path):
    ids, refs, hyps = paired(
        read_transcripts(ref_path), read_transcripts(hyp_path), args.allow_missing
    )
    return score(refs, hyps, ids, _normalizer(args))


def cmd_score(args) -> int:
    rep = _scored(args, args.ref, args.hyp)
    out = rep.summary()
    if args.bootstrap:
        for unit, key in (("char", "cer"), ("word", "wer")):
            _, lo, hi = bootstrap_ci(rep, unit, n=args.bootstrap)
            out[f"{key}_ci95"] = [lo, hi]
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"utterances {out['utterances']}")
        for k in ("cer", "jer", "wer", "ser"):
            ci = out.get(f"{k}_ci95")
            extra = f"  (95% CI {ci[0]*100:.2f}-{ci[1]*100:.2f})" if ci else ""
            print(f"{k.upper():4} {out[k]*100:6.2f}%{extra}")
        print(f"chars: sub {out['char_sub']} del {out['char_del']} ins {out['char_ins']} / ref {out['char_ref']}")
    return 0


def cmd_compare(args) -> int:
    a = _scored(args, args.ref, args.hyp_a)
    b = _scored(args, args.ref, args.hyp_b)
    r = paired_bootstrap(a, b, args.unit, n=args.bootstrap)
    name = {"char": "CER", "word": "WER", "jamo": "JER"}[args.unit]
    print(f"{name}  A {r.rate_a*100:.2f}%   B {r.rate_b*100:.2f}%   B-A {r.delta*100:+.2f} pts "
          f"(95% CI {r.ci_low*100:+.2f} to {r.ci_high*100:+.2f})")
    print(f"utterances better in B {r.b_wins}, better in A {r.a_wins}, tied {r.ties}")
    verdict = "significant" if r.significant else "not significant"
    print(f"paired bootstrap p = {r.p_value:.3f} ({verdict} at 0.05)")
    return 0


def cmd_sweep(args) -> int:
    reports = [(Path(h).stem, _scored(args, args.ref, h)) for h in args.hyps]
    base_name, base = reports[0]
    print(f"{'system':28} {'CER':>7} {'95% CI':>15} {'JER':>7} {'WER':>7} {'SER':>7}  vs {base_name}")
    for name, rep in reports:
        _, lo, hi = bootstrap_ci(rep, "char", n=args.bootstrap)
        cmp = ""
        if rep is not base:
            r = paired_bootstrap(base, rep, "char", n=args.bootstrap)
            cmp = f"{r.delta*100:+.2f} p={r.p_value:.3f}"
        print(f"{name[:28]:28} {rep.cer*100:6.2f}% {lo*100:6.2f}-{hi*100:5.2f}% "
              f"{rep.jer*100:6.2f}% {rep.wer*100:6.2f}% {rep.ser*100:6.2f}%  {cmp}")
    return 0


def cmd_errors(args) -> int:
    ids, refs, hyps = paired(read_transcripts(args.ref), read_transcripts(args.hyp), args.allow_missing)
    a = analyze(refs, hyps)
    shares = a.shares()
    print(f"error regions: {a.regions}")
    for c in CATEGORIES:
        print(f"  {c:14} {a.categories[c]:6}  {shares[c]*100:5.1f}%")
        for r, h in a.examples[c][: args.examples]:
            print(f"      {r!r:>30} -> {h!r}")
    print("\ntop syllable confusions (ref -> hyp):")
    for (r, h), n in a.syllable_confusions.most_common(args.top):
        print(f"  {r} -> {h}  {n}")
    print("\ntop jamo confusions (slot: ref -> hyp):")
    for (slot, r, h), n in a.jamo_confusions.most_common(args.top):
        print(f"  {slot:7} {r} -> {h}  {n}")
    return 0


def cmd_lm_mix(args) -> int:
    dev = _lines(args.dev)
    models, names = [], []
    for path in args.train:
        m = CharNgramLM(args.order).fit(_lines(path))
        models.append(m)
        names.append(Path(path).stem)
        print(f"{names[-1]:24} size {m.size:9,}  dev ppl {m.perplexity(dev):8.2f}")
    lam = em_weights(models, dev)
    print("EM weights: " + ", ".join(f"{n}={w:.3f}" for n, w in zip(names, lam)))
    print(f"interpolated dev ppl {mixture_perplexity(models, lam, dev):.2f}")
    return 0


def cmd_lm_prune(args) -> int:
    dev = _lines(args.dev)
    m = CharNgramLM(args.order).fit(_lines(args.train))
    print(f"{'min_count':>9} {'size':>10} {'dev ppl':>9}")
    for c in [1] + args.min_counts:
        p = m if c == 1 else m.pruned(c)
        print(f"{c:9} {p.size:10,} {p.perplexity(dev):9.2f}")
    return 0


def cmd_dedupe(args) -> int:
    texts = _lines(args.input)
    r = dedupe(texts, threshold=args.threshold)
    Path(args.output).write_text("\n".join(texts[i] for i in r.keep) + "\n", encoding="utf-8")
    print(f"in {len(texts)}  exact dupes {r.exact_dupes}  near dupes {r.near_dupes}  kept {len(r.keep)}")
    return 0


def cmd_cluster(args) -> int:
    texts = _lines(args.input)
    c = cluster(texts, k=args.k)
    for i, (size, terms) in enumerate(zip(c.sizes, c.top_terms)):
        print(f"cluster {i:2}  n={size:6}  {' | '.join(t.strip() for t in terms)}")
    if args.labels:
        Path(args.labels).write_text("\n".join(map(str, c.labels)) + "\n", encoding="utf-8")
    return 0


def cmd_select(args) -> int:
    pool = _lines(args.pool)
    order = moore_lewis(pool, _lines(args.in_domain), order=args.order)
    top = order[: args.top]
    Path(args.output).write_text("\n".join(pool[i] for i in top) + "\n", encoding="utf-8")
    print(f"selected {len(top)} of {len(pool)} sentences -> {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sorimetric", description="Korean ASR evaluation and data tools")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def scoring(sp):
        sp.add_argument("--keep-numbers", action="store_true", help="do not spell digits as Sino-Korean")
        sp.add_argument("--allow-missing", action="store_true", help="score missing hypotheses as empty")
        sp.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples")

    s = sub.add_parser("score", help="CER/JER/WER/SER for one system")
    s.add_argument("ref"); s.add_argument("hyp"); s.add_argument("--json", action="store_true")
    scoring(s); s.set_defaults(fn=cmd_score)

    s = sub.add_parser("compare", help="paired bootstrap test between two systems")
    s.add_argument("ref"); s.add_argument("hyp_a"); s.add_argument("hyp_b")
    s.add_argument("--unit", choices=["char", "jamo", "word"], default="char")
    scoring(s); s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("sweep", help="table of systems, e.g. one per decoding setting")
    s.add_argument("ref"); s.add_argument("hyps", nargs="+", help="first one is the baseline")
    scoring(s); s.set_defaults(fn=cmd_sweep)

    s = sub.add_parser("errors", help="Korean error categories and confusion pairs")
    s.add_argument("ref"); s.add_argument("hyp")
    s.add_argument("--top", type=int, default=15); s.add_argument("--examples", type=int, default=3)
    s.add_argument("--allow-missing", action="store_true"); s.set_defaults(fn=cmd_errors)

    s = sub.add_parser("lm-mix", help="per-domain char LMs + EM interpolation weights")
    s.add_argument("--train", nargs="+", required=True); s.add_argument("--dev", required=True)
    s.add_argument("--order", type=int, default=5); s.set_defaults(fn=cmd_lm_mix)

    s = sub.add_parser("lm-prune", help="model size vs perplexity under count pruning")
    s.add_argument("--train", required=True); s.add_argument("--dev", required=True)
    s.add_argument("--order", type=int, default=5)
    s.add_argument("--min-counts", type=int, nargs="+", default=[2, 3, 5, 10])
    s.set_defaults(fn=cmd_lm_prune)

    s = sub.add_parser("dedupe", help="remove exact and near-duplicate lines")
    s.add_argument("input"); s.add_argument("output")
    s.add_argument("--threshold", type=float, default=0.8); s.set_defaults(fn=cmd_dedupe)

    s = sub.add_parser("cluster", help="k-means clusters of lines with their top n-grams")
    s.add_argument("input"); s.add_argument("-k", type=int, default=8)
    s.add_argument("--labels", help="write one cluster id per line"); s.set_defaults(fn=cmd_cluster)

    s = sub.add_parser("select", help="Moore-Lewis selection of in-domain lines from a pool")
    s.add_argument("--pool", required=True); s.add_argument("--in-domain", required=True)
    s.add_argument("--top", type=int, required=True); s.add_argument("--order", type=int, default=4)
    s.add_argument("output"); s.set_defaults(fn=cmd_select)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, FileNotFoundError) as e:
        print(f"sorimetric: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
