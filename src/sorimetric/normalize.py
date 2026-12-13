"""Text normalisation for scoring Korean ASR output.

Two transcripts of the same audio can differ in ways a listener would not
call an error: punctuation, Latin letter case, full-width characters, and
whether a number is written as digits ("25") or spelled out ("이십오").
Scoring them as errors inflates WER/CER and hides the errors that matter,
so both reference and hypothesis go through the same normaliser first.

Only Sino-Korean readings (일, 이, 삼 ...) are produced for digits. Native
Korean counting (하나, 둘, 셋; "세 시", "다섯 개") depends on the counter
word and is left alone, which is a known limitation (see README).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DIGITS = "영일이삼사오육칠팔구"
SMALL_UNITS = ["", "십", "백", "천"]
BIG_UNITS = ["", "만", "억", "조", "경"]

_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def _four_digits(n: int) -> str:
    """Read 0 < n < 10000 in Sino-Korean, dropping 일 before 십/백/천."""
    out = []
    for pos in range(3, -1, -1):
        d = (n // 10**pos) % 10
        if d == 0:
            continue
        if pos > 0 and d == 1:
            out.append(SMALL_UNITS[pos])
        else:
            out.append(DIGITS[d] + SMALL_UNITS[pos])
    return "".join(out)


def sino_korean(n: int) -> str:
    """Spell a non-negative integer in Sino-Korean.

    >>> sino_korean(0), sino_korean(15), sino_korean(10000), sino_korean(2026)
    ('영', '십오', '만', '이천이십육')
    """
    if n < 0:
        raise ValueError("negative numbers are not supported")
    if n == 0:
        return DIGITS[0]
    groups = []
    big = 0
    while n:
        n, chunk = divmod(n, 10000)
        if chunk:
            word = _four_digits(chunk)
            # 10000 is read 만, not 일만; same for 억/조 is NOT true
            # (일억 is standard), so only drop 일 before 만.
            if big == 1 and chunk == 1:
                word = ""
            groups.append(word + BIG_UNITS[big])
        big += 1
        if big >= len(BIG_UNITS) and n:
            raise ValueError("number too large")
    return "".join(reversed(groups))


MAX_CARDINAL = 10 ** (4 * len(BIG_UNITS)) - 1


def _digit_by_digit(token: str) -> str:
    return "".join(DIGITS[int(d)] for d in token)


def verbalize_number(token: str) -> str:
    """Spell one digit string (commas and a decimal point allowed).

    Strings with a leading zero (010, 007) or too long to be a cardinal
    (phone numbers, IDs) are read digit by digit, as they are spoken.
    """
    token = token.replace(",", "")
    whole, _, frac = token.partition(".")
    if (len(whole) > 1 and whole.startswith("0")) or int(whole) > MAX_CARDINAL:
        spoken = _digit_by_digit(whole)
    else:
        spoken = sino_korean(int(whole))
    return spoken + ("점" + _digit_by_digit(frac) if frac else "")


def verbalize_numbers(text: str) -> str:
    """Replace every digit run in text with its Sino-Korean reading."""
    text = re.sub(r"(\d)\s*%", r"\1퍼센트", text)
    return _NUMBER_RE.sub(lambda m: verbalize_number(m.group(0)), text)


def to_halfwidth(text: str) -> str:
    """Map full-width ASCII (ＡＢＣ１２３) and the ideographic space to ASCII.

    NFKC would do this too, but it also rewrites Hangul compatibility
    jamo (the ㅋ in ㅋㅋ) into conjoining jamo, a different code point
    that breaks matching against normally typed text. So only the
    full-width block is folded here, on top of NFC.
    """
    return "".join(
        chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else (" " if c == "\u3000" else c)
        for c in text
    )


@dataclass(frozen=True)
class Normalizer:
    """Configurable normaliser; the defaults suit most Korean ASR scoring.

    numbers:    "verbalize" spells digits in Sino-Korean, "keep" leaves them.
    lowercase:  lower-case Latin letters (code-switched English words).
    strip_punct: drop punctuation and symbols.
    """

    numbers: str = "verbalize"
    lowercase: bool = True
    strip_punct: bool = True

    def __post_init__(self) -> None:
        if self.numbers not in ("verbalize", "keep"):
            raise ValueError("numbers must be 'verbalize' or 'keep'")

    def __call__(self, text: str) -> str:
        text = to_halfwidth(unicodedata.normalize("NFC", text))
        if self.numbers == "verbalize":
            text = verbalize_numbers(text)
        if self.lowercase:
            text = text.lower()
        if self.strip_punct:
            text = "".join(
                " " if unicodedata.category(ch)[0] in "PS" else ch for ch in text
            )
        return " ".join(text.split())


DEFAULT = Normalizer()
RAW = Normalizer(numbers="keep", lowercase=False, strip_punct=False)
