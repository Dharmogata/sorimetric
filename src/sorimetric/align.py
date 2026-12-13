"""Minimum-edit-distance alignment between a reference and a hypothesis.

Works on any token sequence (eojeol, syllables or jamo). Returns the edit
script, not just the distance, because error analysis needs to know which
reference token was replaced by which hypothesis token.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

EQUAL, SUB, INS, DEL = "=", "S", "I", "D"


@dataclass(frozen=True)
class Edit:
    op: str  # one of = S I D
    ref: str | None
    hyp: str | None


@dataclass(frozen=True)
class Counts:
    hits: int = 0
    subs: int = 0
    ins: int = 0
    dels: int = 0

    @property
    def errors(self) -> int:
        return self.subs + self.ins + self.dels

    @property
    def ref_len(self) -> int:
        return self.hits + self.subs + self.dels

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(
            self.hits + other.hits,
            self.subs + other.subs,
            self.ins + other.ins,
            self.dels + other.dels,
        )


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[Edit]:
    """Levenshtein alignment with unit costs.

    On ties the backtrace prefers a match/substitution over an
    insertion/deletion pair, which gives the alignment a human would draw.
    """
    n, m = len(ref), len(hyp)
    # dp[i][j] = distance between ref[:i] and hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prev[j - 1] + cost, prev[j] + 1, row[j - 1] + 1)

    edits: list[Edit] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                edits.append(Edit(EQUAL if cost == 0 else SUB, ref[i - 1], hyp[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            edits.append(Edit(DEL, ref[i - 1], None))
            i -= 1
        else:
            edits.append(Edit(INS, None, hyp[j - 1]))
            j -= 1
    edits.reverse()
    return edits


def count(edits: Sequence[Edit]) -> Counts:
    h = s = ins = d = 0
    for e in edits:
        if e.op == EQUAL:
            h += 1
        elif e.op == SUB:
            s += 1
        elif e.op == INS:
            ins += 1
        else:
            d += 1
    return Counts(h, s, ins, d)
