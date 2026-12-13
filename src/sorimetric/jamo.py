"""Hangul syllable <-> jamo conversion.

A precomposed Hangul syllable (U+AC00..U+D7A3) is
    0xAC00 + (initial * 21 + medial) * 28 + final
so it can be split into its initial consonant, vowel and optional final
consonant (batchim) with integer arithmetic, without any lookup tables
beyond the three jamo inventories below.
"""

from __future__ import annotations

SBASE = 0xAC00
SLAST = 0xD7A3
N_MEDIAL = 21
N_FINAL = 28

INITIALS = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
MEDIALS = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
FINALS = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")


def is_syllable(ch: str) -> bool:
    return len(ch) == 1 and SBASE <= ord(ch) <= SLAST


def split_syllable(ch: str) -> tuple[str, str, str]:
    """Return (initial, medial, final) for one Hangul syllable.

    ``final`` is the empty string when the syllable has no batchim.
    Raises ValueError for anything that is not a precomposed syllable.
    """
    if not is_syllable(ch):
        raise ValueError(f"not a Hangul syllable: {ch!r}")
    idx = ord(ch) - SBASE
    initial, rest = divmod(idx, N_MEDIAL * N_FINAL)
    medial, final = divmod(rest, N_FINAL)
    return INITIALS[initial], MEDIALS[medial], FINALS[final]


def join_jamo(initial: str, medial: str, final: str = "") -> str:
    """Compose one syllable from its jamo (inverse of split_syllable)."""
    i = INITIALS.index(initial)
    m = MEDIALS.index(medial)
    f = FINALS.index(final)
    return chr(SBASE + (i * N_MEDIAL + m) * N_FINAL + f)


def to_jamo(text: str) -> list[str]:
    """Explode text into a jamo sequence.

    Hangul syllables become 2 or 3 jamo; every other character (Latin,
    digits, already-decomposed jamo, spaces) is passed through unchanged
    as a single unit, so the result can be aligned like any token list.
    """
    out: list[str] = []
    for ch in text:
        if is_syllable(ch):
            i, m, f = split_syllable(ch)
            out.append(i)
            out.append(m)
            if f:
                out.append(f)
        else:
            out.append(ch)
    return out


def jamo_diff(a: str, b: str) -> list[tuple[str, str, str]] | None:
    """Positional jamo differences between two syllables.

    Returns a list of (slot, jamo_in_a, jamo_in_b) for the slots
    ("initial", "medial", "final") that differ, or None if either
    character is not a Hangul syllable.
    """
    if not (is_syllable(a) and is_syllable(b)):
        return None
    slots = ("initial", "medial", "final")
    return [
        (slot, x, y)
        for slot, x, y in zip(slots, split_syllable(a), split_syllable(b))
        if x != y
    ]
