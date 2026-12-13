"""Training-text curation: de-duplication, clustering and data selection.

    dedupe()        exact and near-duplicate removal (MinHash + LSH)
    cluster()       group sentences by character n-gram TF-IDF + k-means,
                    with the terms that characterise each cluster
    moore_lewis()   rank a large general pool by how in-domain each
                    sentence looks (cross-entropy difference,
                    Moore & Lewis 2010), to pick LM/ASR training text
                    that matches a target product
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .lm import CharNgramLM

_PRIME = (1 << 61) - 1


# ------------------------------------------------------------ dedupe
def _shingles(text: str, k: int) -> set[int]:
    s = " ".join(text.split())
    if len(s) < k:
        return {zlib.crc32(s.encode())}
    return {zlib.crc32(s[i : i + k].encode()) for i in range(len(s) - k + 1)}


@dataclass
class DedupeResult:
    keep: list[int]  # indices to keep, in input order
    exact_dupes: int
    near_dupes: int
    groups: list[list[int]]  # near-duplicate groups (size > 1), first index is kept


def dedupe(
    texts: Sequence[str],
    threshold: float = 0.8,
    shingle: int = 3,
    num_perm: int = 64,
    bands: int = 16,
    seed: int = 0,
) -> DedupeResult:
    """Drop exact duplicates (after whitespace normalisation), then
    near-duplicates whose character-shingle Jaccard similarity is at
    least ``threshold``. MinHash + LSH finds candidate pairs; each
    candidate is confirmed with the exact Jaccard before merging."""
    if num_perm % bands:
        raise ValueError("num_perm must be divisible by bands")
    seen: dict[str, int] = {}
    uniq: list[int] = []
    for i, t in enumerate(texts):
        key = " ".join(t.split())
        if key in seen:
            continue
        seen[key] = i
        uniq.append(i)
    exact = len(texts) - len(uniq)

    rng = np.random.default_rng(seed)
    a = rng.integers(1, _PRIME, size=num_perm, dtype=np.uint64)
    b = rng.integers(0, _PRIME, size=num_perm, dtype=np.uint64)
    sh = [_shingles(texts[i], shingle) for i in uniq]
    sigs = np.empty((len(uniq), num_perm), dtype=np.uint64)
    for row, s in enumerate(sh):
        x = np.fromiter(s, dtype=np.uint64)
        # (a*x + b) mod p, evaluated in uint64 with wrap-around; good enough
        # as a hash family for LSH, and exact Jaccard confirms every merge.
        sigs[row] = ((np.outer(a, x) + b[:, None]) % _PRIME).min(axis=1)

    parent = list(range(len(uniq)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rows = num_perm // bands
    checked: set[tuple[int, int]] = set()
    for band in range(bands):
        buckets: dict[bytes, list[int]] = {}
        part = sigs[:, band * rows : (band + 1) * rows]
        for r in range(len(uniq)):
            buckets.setdefault(part[r].tobytes(), []).append(r)
        for members in buckets.values():
            if len(members) < 2:
                continue
            first = members[0]
            for other in members[1:]:
                pair = (first, other)
                if pair in checked:
                    continue
                checked.add(pair)
                inter = len(sh[first] & sh[other])
                jac = inter / (len(sh[first]) + len(sh[other]) - inter)
                if jac >= threshold:
                    ra, rb = find(first), find(other)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)

    groups: dict[int, list[int]] = {}
    for r in range(len(uniq)):
        groups.setdefault(find(r), []).append(uniq[r])
    keep = sorted(min(g) for g in groups.values())
    big = [sorted(g) for g in groups.values() if len(g) > 1]
    return DedupeResult(keep=keep, exact_dupes=exact, near_dupes=len(uniq) - len(keep), groups=big)


# ------------------------------------------------------------ clustering
@dataclass
class Clustering:
    labels: np.ndarray
    top_terms: list[list[str]]
    sizes: list[int]


def cluster(texts: Sequence[str], k: int = 8, seed: int = 0, top_n: int = 8) -> Clustering:
    """K-means over character 2-3-gram TF-IDF (no tokenizer needed)."""
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 3), min_df=2, max_features=50000, sublinear_tf=True
    )
    X = vec.fit_transform(texts)
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=5, batch_size=2048)
    labels = km.fit_predict(X)
    terms = np.array(vec.get_feature_names_out())
    top = []
    for c in km.cluster_centers_:
        seen: list[str] = []
        for t in terms[np.argsort(c)[::-1]]:
            t = t.strip()  # char_wb pads n-grams with spaces at word edges
            if len(t) > 1 and t not in seen:
                seen.append(t)
            if len(seen) == top_n:
                break
        top.append(seen)
    sizes = [int((labels == i).sum()) for i in range(k)]
    return Clustering(labels=labels, top_terms=top, sizes=sizes)


# ------------------------------------------------------------ selection
def moore_lewis(
    pool: Sequence[str],
    in_domain: Sequence[str],
    general: Sequence[str] | None = None,
    order: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Return pool indices sorted from most to least in-domain.

    score(s) = H_in(s) - H_general(s), in bits per character. ``general``
    defaults to a random sample of the pool the same size as in_domain,
    so both models see the same amount of text.
    """
    if general is None:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pool), size=min(len(in_domain), len(pool)), replace=False)
        general = [pool[i] for i in idx]
    lm_in = CharNgramLM(order).fit(in_domain)
    lm_gen = CharNgramLM(order).fit(general)
    scores = np.array([lm_in.cross_entropy(s) - lm_gen.cross_entropy(s) for s in pool])
    return np.argsort(scores, kind="stable")
