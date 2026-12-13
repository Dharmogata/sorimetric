"""Bootstrap confidence intervals and paired significance tests.

An ASR tuning experiment (a new beam size, LM weight or fine-tuned
checkpoint) usually moves CER by a few tenths of a point. Whether that is
a real gain or noise from which utterances happen to be in the test set
is answered here by resampling utterances (Koehn 2004; Bisani & Ney 2004).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import Report


def _arrays(report: Report, unit: str) -> tuple[np.ndarray, np.ndarray]:
    utts = report.per_utt[unit]
    errs = np.array([c.errors for c in utts], dtype=np.int64)
    lens = np.array([c.ref_len for c in utts], dtype=np.int64)
    return errs, lens


def _resample_rates(errs, lens, idx) -> np.ndarray:
    tot = lens[idx].sum(axis=1)
    return np.divide(errs[idx].sum(axis=1), tot, out=np.zeros(len(idx)), where=tot > 0)


def bootstrap_ci(
    report: Report, unit: str = "char", n: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Return (rate, low, high): the corpus rate and its percentile CI."""
    errs, lens = _arrays(report, unit)
    if len(errs) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(errs), size=(n, len(errs)))
    rates = _resample_rates(errs, lens, idx)
    lo, hi = np.quantile(rates, [alpha / 2, 1 - alpha / 2])
    return report.rate(unit), float(lo), float(hi)


@dataclass(frozen=True)
class PairedResult:
    unit: str
    rate_a: float
    rate_b: float
    delta: float  # rate_b - rate_a; negative means B is better
    ci_low: float
    ci_high: float
    p_value: float  # two-sided: chance the sign of delta flips under resampling
    b_wins: int
    a_wins: int
    ties: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def paired_bootstrap(
    a: Report, b: Report, unit: str = "char", n: int = 1000, seed: int = 0
) -> PairedResult:
    """Compare two systems scored on the same utterances.

    Both reports must cover the same utterance ids in the same order.
    """
    if a.ids != b.ids:
        raise ValueError("reports cover different utterances; align them first")
    ea, la = _arrays(a, unit)
    eb, lb = _arrays(b, unit)
    if not np.array_equal(la, lb):
        raise ValueError("reference lengths differ; were both scored with the same normaliser?")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ea), size=(n, len(ea)))
    ra = _resample_rates(ea, la, idx)
    rb = _resample_rates(eb, lb, idx)
    d = rb - ra
    observed = b.rate(unit) - a.rate(unit)
    if observed < 0:
        p = 2 * np.mean(d >= 0)
    elif observed > 0:
        p = 2 * np.mean(d <= 0)
    else:
        p = 1.0
    lo, hi = np.quantile(d, [0.025, 0.975])
    # utterance-level win/loss counts, useful when reading the result
    pa = np.array([c.errors for c in a.per_utt[unit]])
    pb = np.array([c.errors for c in b.per_utt[unit]])
    return PairedResult(
        unit=unit,
        rate_a=a.rate(unit),
        rate_b=b.rate(unit),
        delta=observed,
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=float(min(1.0, p)),
        b_wins=int((pb < pa).sum()),
        a_wins=int((pa < pb).sum()),
        ties=int((pa == pb).sum()),
    )
