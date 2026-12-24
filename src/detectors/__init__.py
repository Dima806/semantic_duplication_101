"""The three from-scratch detectors and a tiny shared interface.

Each detector scores every unordered pair of units in ``[0, 1]``. A pair is called
a duplicate when its score is at or above a threshold. Watch the reach grow:
``exact`` finds copies, ``token`` finds copies and renames, ``embedding`` finds
meaning.
"""

from __future__ import annotations

from typing import Protocol

from src.corpus.clone_types import CodeUnit
from src.detectors.embedding import EmbeddingDetector, FeatureCodeEmbedder, extract_features
from src.detectors.exact import ExactDetector, normalize_source, source_hash
from src.detectors.token import TokenDetector, fingerprints, normalized_tokens

__all__ = [
    "Detector",
    "EmbeddingDetector",
    "ExactDetector",
    "FeatureCodeEmbedder",
    "TokenDetector",
    "extract_features",
    "fingerprints",
    "normalize_source",
    "normalized_tokens",
    "predicted_pairs",
    "source_hash",
]


class Detector(Protocol):
    """Anything that can score every pair of units in ``[0, 1]``."""

    name: str

    def score_pairs(self, units: list[CodeUnit]) -> dict[frozenset[str], float]: ...


def predicted_pairs(
    detector: Detector, units: list[CodeUnit], threshold: float
) -> set[frozenset[str]]:
    """The set of pairs the detector calls duplicates at ``threshold``."""
    return {pair for pair, score in detector.score_pairs(units).items() if score >= threshold}
