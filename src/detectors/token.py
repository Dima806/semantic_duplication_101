"""Token detector: k-gram winnowing fingerprints. The MOSS idea, from scratch.

This is what linters and classic clone tools do. We tokenize, normalize every
identifier to ``ID`` and every literal to ``NUM`` / ``STR`` (so renamed clones
collapse), take k-grams of the token stream, and keep a representative subset with
winnowing. Similarity is the Jaccard overlap of two fingerprint sets.

It catches Type-1 and Type-2 and falls off a cliff on Type-3 and Type-4, because
restructured and semantic clones do not share enough token k-grams. That cliff is
the whole story of the project.
"""

from __future__ import annotations

import io
import keyword
import tokenize
import zlib
from itertools import combinations

from src.corpus.clone_types import CodeUnit

KGRAM = 5
WINDOW = 4

_SKIP = {
    "ENCODING",
    "NL",
    "NEWLINE",
    "INDENT",
    "DEDENT",
    "COMMENT",
    "ENDMARKER",
}


def normalized_tokens(source: str) -> list[str]:
    """Token stream with identifiers and literals abstracted away.

    Keywords and operators are kept verbatim. Every other name becomes ``ID``,
    numbers ``NUM``, and strings ``STR`` (f-strings included). This abstraction is
    exactly what lets a renamed copy match its original.
    """
    out: list[str] = []
    reader = io.StringIO(source).readline
    for tok in tokenize.generate_tokens(reader):
        name = tokenize.tok_name.get(tok.type, "")
        if name in _SKIP:
            continue
        if tok.type == tokenize.NAME:
            out.append(tok.string if keyword.iskeyword(tok.string) else "ID")
        elif tok.type == tokenize.NUMBER:
            out.append("NUM")
        elif name == "STRING" or name.startswith("FSTRING"):
            out.append("STR")
        else:
            out.append(tok.string)
    return out


def _hash(text: str) -> int:
    """A process-stable hash (``hash()`` is salted, so we use crc32)."""
    return zlib.crc32(text.encode("utf-8"))


def fingerprints(source: str, kgram: int = KGRAM, window: int = WINDOW) -> set[int]:
    """Winnowed k-gram fingerprints of the normalized token stream."""
    tokens = normalized_tokens(source)
    if len(tokens) < kgram:
        return {_hash(" ".join(tokens))} if tokens else set()
    grams = [_hash(" ".join(tokens[i : i + kgram])) for i in range(len(tokens) - kgram + 1)]
    if len(grams) <= window:
        return set(grams)
    selected: set[int] = set()
    for start in range(len(grams) - window + 1):
        selected.add(min(grams[start : start + window]))
    return selected


class TokenDetector:
    """Scores pairs by Jaccard overlap of their winnowing fingerprints."""

    name = "token"

    def __init__(self, kgram: int = KGRAM, window: int = WINDOW) -> None:
        self.kgram = kgram
        self.window = window

    def score_pairs(self, units: list[CodeUnit]) -> dict[frozenset[str], float]:
        """Jaccard similarity of fingerprint sets for every pair."""
        prints = {unit.uid: fingerprints(unit.source, self.kgram, self.window) for unit in units}
        scores: dict[frozenset[str], float] = {}
        for left, right in combinations(units, 2):
            a, b = prints[left.uid], prints[right.uid]
            union = a | b
            score = len(a & b) / len(union) if union else 0.0
            scores[frozenset((left.uid, right.uid))] = score
        return scores
