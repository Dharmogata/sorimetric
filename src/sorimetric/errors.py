"""Korean-specific error analysis.

A single CER number does not say what to fix. This module groups the
differences between reference and hypothesis into categories that map to
different remedies:

    spacing       same characters, different word boundaries
                  -> a scoring/normalisation issue or a text post-processor
    number_format same reading, written differently ("3" vs "삼")
                  -> inverse text normalisation, not the acoustic model
    particle      same stem, different case particle (학교에 / 학교에서)
                  -> language-model context, often a weak signal in audio
    single_jamo   one jamo differs in one syllable (되/돼, 밖/박)
                  -> pronunciation-level confusion, acoustic or spelling
    deletion / insertion / other
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from .align import EQUAL, SUB, align
from .jamo import jamo_diff
from .normalize import DEFAULT, Normalizer, verbalize_numbers

PARTICLES = sorted(
    {
        "은", "는", "이", "가", "을", "를", "에", "에서", "에게", "께", "께서",
        "의", "도", "만", "로", "으로", "와", "과", "랑", "이랑", "하고",
        "까지", "부터", "보다", "처럼", "조차", "마저", "한테", "이나", "나",
        "라도", "이라도", "요", "에는", "에서는", "으로는", "로는", "에도",
    },
    key=len,
    reverse=True,
)

CATEGORIES = ("spacing", "number_format", "particle", "single_jamo", "deletion", "insertion", "other")

_KEEP = Normalizer(numbers="keep")


def split_particle(word: str) -> tuple[str, str]:
    """Split a trailing particle off an eojeol (longest match, stem kept non-empty)."""
    for p in PARTICLES:
        if len(word) > len(p) and word.endswith(p):
            return word[: -len(p)], p
    return word, ""


def classify_region(ref: Sequence[str], hyp: Sequence[str]) -> str:
    """Classify one contiguous block of eojeol-level edits."""
    r, h = "".join(ref), "".join(hyp)
    if not hyp:
        return "deletion"
    if not ref:
        return "insertion"
    if r == h:
        return "spacing"
    if verbalize_numbers(r) == verbalize_numbers(h):
        return "number_format"
    if len(ref) == 1 and len(hyp) == 1:
        (rs, rp), (hs, hp) = split_particle(ref[0]), split_particle(hyp[0])
        if rs == hs and rp != hp:
            return "particle"
    if len(r) == len(h):
        diffs = [(a, b) for a, b in zip(r, h) if a != b]
        if len(diffs) == 1:
            d = jamo_diff(*diffs[0])
            if d is not None and len(d) == 1:
                return "single_jamo"
    return "other"


def error_regions(ref: str, hyp: str) -> list[tuple[list[str], list[str]]]:
    """Group the eojeol alignment into maximal runs of non-matching edits."""
    regions: list[tuple[list[str], list[str]]] = []
    cur_r: list[str] = []
    cur_h: list[str] = []
    for e in align(ref.split(), hyp.split()):
        if e.op == EQUAL:
            if cur_r or cur_h:
                regions.append((cur_r, cur_h))
                cur_r, cur_h = [], []
            continue
        if e.ref is not None:
            cur_r.append(e.ref)
        if e.hyp is not None:
            cur_h.append(e.hyp)
    if cur_r or cur_h:
        regions.append((cur_r, cur_h))
    return regions


@dataclass
class ErrorAnalysis:
    categories: Counter = field(default_factory=Counter)
    examples: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    syllable_confusions: Counter = field(default_factory=Counter)
    jamo_confusions: Counter = field(default_factory=Counter)
    regions: int = 0

    def shares(self) -> dict[str, float]:
        total = sum(self.categories.values()) or 1
        return {c: self.categories[c] / total for c in CATEGORIES}


def analyze(
    refs: Sequence[str], hyps: Sequence[str], max_examples: int = 5
) -> ErrorAnalysis:
    """Categorise errors and collect syllable/jamo confusion pairs.

    Regions are classified on text normalised with numbers kept as
    written, so number-format differences are still visible; confusion
    pairs are counted on fully normalised text.
    """
    out = ErrorAnalysis(examples={c: [] for c in CATEGORIES})
    for r_raw, h_raw in zip(refs, hyps):
        r, h = _KEEP(r_raw), _KEEP(h_raw)
        for rr, hh in error_regions(r, h):
            cat = classify_region(rr, hh)
            out.categories[cat] += 1
            out.regions += 1
            if len(out.examples[cat]) < max_examples:
                out.examples[cat].append((" ".join(rr), " ".join(hh)))
        # confusion pairs use fully normalised text, so "3" vs "삼" is not
        # counted as a syllable confusion
        rv, hv = DEFAULT(r_raw), DEFAULT(h_raw)
        for e in align(list(rv.replace(" ", "")), list(hv.replace(" ", ""))):
            if e.op != SUB:
                continue
            out.syllable_confusions[(e.ref, e.hyp)] += 1
            for slot, a, b in jamo_diff(e.ref, e.hyp) or []:
                out.jamo_confusions[(slot, a or "∅", b or "∅")] += 1
    return out
