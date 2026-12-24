"""The embedding detector recovers Type-3/4, including duplicates far apart in the tree."""

from __future__ import annotations

from src.config import load_settings
from src.evaluation.arena import predicted_for, run_arena
from src.evaluation.comparison import cross_tree_pairs

SETTINGS = load_settings()
RESULT = run_arena(settings=SETTINGS)
SCORES = {score.name: score for score in RESULT.detectors}


def test_embedding_recovers_restructured_and_semantic() -> None:
    embedding = SCORES["embedding"]
    assert embedding.recall_by_type["restructured"] >= 0.7
    assert embedding.recall_by_type["semantic"] >= 0.5


def test_embedding_recovers_what_token_misses() -> None:
    token, embedding = SCORES["token"], SCORES["embedding"]
    assert embedding.recall_by_type["restructured"] > token.recall_by_type["restructured"]
    assert embedding.recall_by_type["semantic"] > token.recall_by_type["semantic"]


def test_embedding_catches_duplicates_across_the_tree() -> None:
    predicted = predicted_for(RESULT, "embedding")
    deep = cross_tree_pairs(RESULT.units, RESULT.truth.true_pairs)
    assert deep, "expected planted duplicates in different packages"
    assert predicted & deep, "embedding should link at least one cross-tree duplicate"


def test_embedding_also_catches_type_1_and_2() -> None:
    embedding = SCORES["embedding"]
    assert embedding.recall_by_type["exact"] == 1.0
    assert embedding.recall_by_type["renamed"] == 1.0


def test_embedding_is_deterministic() -> None:
    again = run_arena(units=RESULT.units, settings=SETTINGS)
    assert again.scores["embedding"] == RESULT.scores["embedding"]
