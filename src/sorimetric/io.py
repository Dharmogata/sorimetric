"""Read transcripts keyed by utterance id.

Accepted formats, one utterance per line:
    TSV:   <id>\t<text>
    Kaldi: <id> <text>        (first whitespace splits id from text)
Lines starting with '#' and blank lines are ignored.
"""

from __future__ import annotations

from pathlib import Path


def read_transcripts(path: str | Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip() or line.startswith("#"):
                continue
            if "\t" in line:
                uid, _, text = line.partition("\t")
            else:
                uid, _, text = line.partition(" ")
            uid = uid.strip()
            if uid in out:
                raise ValueError(f"{path}:{n}: duplicate utterance id {uid!r}")
            out[uid] = text.strip()
    return out


def paired(ref: dict[str, str], hyp: dict[str, str], allow_missing: bool = False):
    """Return (ids, refs, hyps) over reference ids, in reference order.

    A reference with no hypothesis is scored as an empty hypothesis (all
    deletions) when allow_missing is True, otherwise it is an error:
    silently dropping utterances makes a system look better than it is.
    """
    missing = [k for k in ref if k not in hyp]
    if missing and not allow_missing:
        raise ValueError(
            f"{len(missing)} reference utterances have no hypothesis "
            f"(first: {missing[0]!r}); pass --allow-missing to score them as empty"
        )
    ids = list(ref)
    return ids, [ref[k] for k in ids], [hyp.get(k, "") for k in ids]
