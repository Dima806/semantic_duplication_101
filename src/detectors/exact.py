"""Exact detector: a hash of the normalized source. Catches Type-1 only.

Parsing and unparsing strips comments and normalizes whitespace, so two copies
that differ only in formatting hash the same. Identifiers are preserved, so a
renamed clone (Type-2) does not collapse: this detector is blind to everything
past an exact copy, which is the point.
"""

from __future__ import annotations

import ast
import hashlib
from itertools import combinations

from src.corpus.clone_types import CodeUnit


def normalize_source(source: str) -> str:
    """Round-trip the source through the AST to drop comments and formatting."""
    return ast.unparse(ast.parse(source))


def source_hash(source: str) -> str:
    """A stable hash of the normalized source."""
    return hashlib.sha256(normalize_source(source).encode("utf-8")).hexdigest()


class ExactDetector:
    """Groups units by the hash of their normalized source."""

    name = "exact"

    def score_pairs(self, units: list[CodeUnit]) -> dict[frozenset[str], float]:
        """1.0 for a pair with identical normalized source, else 0.0."""
        hashes = {unit.uid: source_hash(unit.source) for unit in units}
        scores: dict[frozenset[str], float] = {}
        for left, right in combinations(units, 2):
            same = hashes[left.uid] == hashes[right.uid]
            scores[frozenset((left.uid, right.uid))] = 1.0 if same else 0.0
        return scores
