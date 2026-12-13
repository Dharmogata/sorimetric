"""Synthetic ASR-style errors for testing scoring and analysis code.

This is NOT a model of any real recogniser. It injects the error types
that the analysis module is supposed to find, at known rates, so that
tests and demos can check that each category is detected and that the
metrics react the way they should. Real evaluation needs real
hypotheses (see examples/whisper_zeroth).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .errors import split_particle
from .jamo import is_syllable, join_jamo, split_syllable
from .normalize import verbalize_numbers

# vowel pairs Korean listeners (and recognisers) commonly merge
VOWEL_SWAPS = {"ㅐ": "ㅔ", "ㅔ": "ㅐ", "ㅙ": "ㅞ", "ㅞ": "ㅙ", "ㅚ": "ㅙ"}
PARTICLE_SWAPS = {"에": "에서", "에서": "에", "은": "이", "는": "가", "이": "은",
                  "가": "는", "을": "이", "를": "가", "로": "으로", "으로": "로"}


@dataclass(frozen=True)
class ErrorRates:
    spacing: float = 0.05     # per word boundary: merge two eojeol
    split: float = 0.02       # per eojeol: insert a space inside it
    particle: float = 0.03    # per eojeol with a particle: swap it
    vowel: float = 0.01       # per syllable: ㅐ/ㅔ-type confusion
    batchim: float = 0.005    # per syllable with a final: drop it
    deletion: float = 0.01    # per eojeol: drop it
    numbers: float = 1.0      # per utterance with digits: spell them out


def _mutate_syllable(ch: str, rng: random.Random, r: ErrorRates) -> str:
    if not is_syllable(ch):
        return ch
    i, m, f = split_syllable(ch)
    if m in VOWEL_SWAPS and rng.random() < r.vowel:
        m = VOWEL_SWAPS[m]
    if f and rng.random() < r.batchim:
        f = ""
    return join_jamo(i, m, f)


def corrupt(text: str, rng: random.Random, rates: ErrorRates = ErrorRates()) -> str:
    if any(c.isdigit() for c in text) and rng.random() < rates.numbers:
        text = verbalize_numbers(text)
    words = []
    for w in text.split():
        if rng.random() < rates.deletion:
            continue
        stem, p = split_particle(w)
        if p in PARTICLE_SWAPS and rng.random() < rates.particle:
            w = stem + PARTICLE_SWAPS[p]
        w = "".join(_mutate_syllable(c, rng, rates) for c in w)
        if len(w) >= 4 and rng.random() < rates.split:
            cut = rng.randint(1, len(w) - 1)
            w = w[:cut] + " " + w[cut:]
        words.append(w)
    out = []
    for w in words:
        if out and rng.random() < rates.spacing:
            out[-1] += w
        else:
            out.append(w)
    return " ".join(out)
