"""Character n-gram language models for Korean ASR text work.

Small, dependency-free tooling for three jobs that come up when building
an ASR language model:

* train an interpolated Kneser-Ney character n-gram model and measure
  perplexity on held-out text;
* prune it by count and see how much perplexity each size costs;
* find linear interpolation weights for several domain models with EM
  on held-out in-domain text.

Characters are the unit (Hangul syllables, with "▁" marking a space),
which keeps the vocabulary small and avoids needing a Korean morpheme
analyser. Production systems use KenLM or a neural LM on subwords; the
point here is the method, implemented end to end and tested.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

BOS, EOS, SPACE = "<s>", "</s>", "▁"


def chars(sentence: str) -> list[str]:
    return [SPACE if c == " " else c for c in " ".join(sentence.split())]


@dataclass
class _Node:
    counts: dict[str, float]  # kept (possibly pruned) counts for next char
    total: float  # count of the context before pruning
    gamma: float  # probability mass passed to the lower order


class CharNgramLM:
    """Interpolated Kneser-Ney over characters."""

    def __init__(self, order: int = 5, discount: float = 0.75):
        if order < 1:
            raise ValueError("order must be >= 1")
        if not 0 < discount < 1:
            raise ValueError("discount must be in (0, 1)")
        self.order = order
        self.d = discount
        self.tables: list[dict[tuple[str, ...], _Node]] = []
        self.vocab: set[str] = set()

    # ------------------------------------------------------------ training
    def fit(self, sentences: Iterable[str]) -> "CharNgramLM":
        n = self.order
        raw: list[dict[tuple, Counter]] = [defaultdict(Counter) for _ in range(n)]
        for s in sentences:
            seq = [BOS] * (n - 1) + chars(s) + [EOS]
            self.vocab.update(seq[n - 1 :])
            for i in range(n - 1, len(seq)):
                w = seq[i]
                ctx = tuple(seq[i - n + 1 : i])
                raw[n - 1][ctx][w] += 1
        # Lower orders use continuation counts: how many distinct
        # one-longer contexts each (context, word) was seen after.
        for k in range(n - 1, 0, -1):
            for ctx, nxt in raw[k].items():
                shorter = ctx[1:]
                for w in nxt:
                    raw[k - 1][shorter][w] += 1
        self.tables = []
        for k in range(n):
            table = {}
            for ctx, nxt in raw[k].items():
                total = float(sum(nxt.values()))
                table[ctx] = _Node(dict(nxt), total, self.d * len(nxt) / total)
            self.tables.append(table)
        return self

    # ------------------------------------------------------------ pruning
    def pruned(self, min_count: int) -> "CharNgramLM":
        """Copy with n-grams of order >= 2 seen fewer than min_count times
        removed. Their probability mass is handed to the lower order, so
        the model stays normalised."""
        new = CharNgramLM(self.order, self.d)
        new.vocab = set(self.vocab)
        new.tables = [dict(self.tables[0])]
        for k in range(1, self.order):
            table = {}
            for ctx, node in self.tables[k].items():
                kept = {w: c for w, c in node.counts.items() if c >= min_count}
                if not kept:
                    continue
                disc = sum(max(c - self.d, 0.0) for c in kept.values()) / node.total
                table[ctx] = _Node(kept, node.total, 1.0 - disc)
            new.tables.append(table)
        return new

    @property
    def size(self) -> int:
        """Number of stored n-gram entries (all orders)."""
        return sum(len(node.counts) for t in self.tables for node in t.values())

    # ------------------------------------------------------------ scoring
    def prob(self, ctx: Sequence[str], w: str) -> float:
        """P(w | ctx), ctx being the preceding order-1 symbols."""
        ctx = tuple(ctx[len(ctx) - (self.order - 1) :]) if self.order > 1 else ()
        return self._p(ctx, w)

    def _p(self, ctx: tuple[str, ...], w: str) -> float:
        k = len(ctx)
        node = self.tables[k].get(ctx)
        if k == 0:
            base = 1.0 / (len(self.vocab) + 1)  # +1 reserves mass for unseen chars
            if node is None:
                return base
            c = node.counts.get(w, 0.0)
            return max(c - self.d, 0.0) / node.total + node.gamma * base
        lower = self._p(ctx[1:], w)
        if node is None:
            return lower
        c = node.counts.get(w, 0.0)
        return max(c - self.d, 0.0) / node.total + node.gamma * lower

    def token_probs(self, sentences: Iterable[str]) -> np.ndarray:
        """Probability of every predicted symbol (characters and </s>)."""
        n = self.order
        out = []
        for s in sentences:
            seq = [BOS] * (n - 1) + chars(s) + [EOS]
            for i in range(n - 1, len(seq)):
                out.append(self._p(tuple(seq[i - n + 1 : i]) if n > 1 else (), seq[i]))
        return np.array(out)

    def cross_entropy(self, sentence: str) -> float:
        """Bits per symbol for one sentence."""
        p = self.token_probs([sentence])
        return float(-np.log2(p).mean())

    def perplexity(self, sentences: Iterable[str]) -> float:
        p = self.token_probs(sentences)
        return float(2 ** (-np.log2(p).mean()))


# ---------------------------------------------------------------- mixing
def em_weights(
    models: Sequence[CharNgramLM], heldout: Sequence[str], iters: int = 50, tol: float = 1e-6
) -> np.ndarray:
    """Linear interpolation weights that maximise held-out likelihood (EM)."""
    probs = np.vstack([m.token_probs(heldout) for m in models])  # (k, T)
    lam = np.full(len(models), 1.0 / len(models))
    prev = -math.inf
    for _ in range(iters):
        mix = lam[:, None] * probs
        tot = mix.sum(axis=0)
        ll = float(np.log(tot).sum())
        lam = (mix / tot).mean(axis=1)
        if ll - prev < tol:
            break
        prev = ll
    return lam


def mixture_perplexity(
    models: Sequence[CharNgramLM], weights: Sequence[float], sentences: Sequence[str]
) -> float:
    probs = np.vstack([m.token_probs(sentences) for m in models])
    mix = (np.asarray(weights)[:, None] * probs).sum(axis=0)
    return float(2 ** (-np.log2(mix).mean()))
