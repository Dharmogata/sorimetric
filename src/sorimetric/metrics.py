"""Corpus-level error rates for Korean ASR.

Korean is written with spaces between eojeol (a word plus its attached
particles and endings), and spacing rules are loose even for native
writers. A word error rate over eojeol therefore punishes spacing
disagreements and particle slips as whole-word errors, so Korean ASR is
usually reported by character error rate instead. This module computes
all of them from the same alignment code so they can be compared:

    wer   eojeol (space-separated) tokens
    cer   Hangul syllables / characters, spaces removed
    jer   jamo, spaces removed (finer than syllables: 되/돼 is one error)
    ser   share of utterances with any character error
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from .align import Counts, align, count
from .jamo import to_jamo
from .normalize import DEFAULT

UNITS = ("word", "char", "jamo")


def tokenize(text: str, unit: str) -> list[str]:
    if unit == "word":
        return text.split()
    if unit == "char":
        return list(text.replace(" ", ""))
    if unit == "jamo":
        return to_jamo(text.replace(" ", ""))
    raise ValueError(f"unknown unit {unit!r}; expected one of {UNITS}")


@dataclass
class Report:
    """Per-utterance counts for every unit, plus corpus totals."""

    ids: list[str]
    per_utt: dict[str, list[Counts]] = field(default_factory=dict)

    def total(self, unit: str) -> Counts:
        tot = Counts()
        for c in self.per_utt[unit]:
            tot = tot + c
        return tot

    def rate(self, unit: str) -> float:
        t = self.total(unit)
        return t.errors / t.ref_len if t.ref_len else 0.0

    @property
    def wer(self) -> float:
        return self.rate("word")

    @property
    def cer(self) -> float:
        return self.rate("char")

    @property
    def jer(self) -> float:
        return self.rate("jamo")

    @property
    def ser(self) -> float:
        utts = self.per_utt["char"]
        return sum(c.errors > 0 for c in utts) / len(utts) if utts else 0.0

    def summary(self) -> dict[str, float | int]:
        c = self.total("char")
        return {
            "utterances": len(self.ids),
            "wer": self.wer,
            "cer": self.cer,
            "jer": self.jer,
            "ser": self.ser,
            "char_sub": c.subs,
            "char_del": c.dels,
            "char_ins": c.ins,
            "char_ref": c.ref_len,
        }


def score(
    refs: Sequence[str],
    hyps: Sequence[str],
    ids: Sequence[str] | None = None,
    normalizer: Callable[[str], str] = DEFAULT,
) -> Report:
    """Score aligned lists of reference and hypothesis transcripts."""
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} hypotheses")
    ids = list(ids) if ids is not None else [str(i) for i in range(len(refs))]
    report = Report(ids=ids, per_utt={u: [] for u in UNITS})
    for r, h in zip(refs, hyps):
        r, h = normalizer(r), normalizer(h)
        for unit in UNITS:
            report.per_utt[unit].append(count(align(tokenize(r, unit), tokenize(h, unit))))
    return report
