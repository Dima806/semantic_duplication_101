"""Exact and token detectors catch Type-1/2 and miss Type-3/4. Measured, asserted."""

from __future__ import annotations

from src.config import load_settings
from src.corpus.clone_types import CloneType
from src.evaluation.arena import run_arena

SETTINGS = load_settings()
RESULT = run_arena(settings=SETTINGS)
SCORES = {score.name: score for score in RESULT.detectors}


def test_exact_catches_only_exact_copies() -> None:
    exact = SCORES["exact"]
    assert exact.recall_by_type["exact"] == 1.0
    assert exact.recall_by_type["renamed"] == 0.0
    assert exact.recall_by_type["restructured"] == 0.0
    assert exact.recall_by_type["semantic"] == 0.0


def test_exact_is_precise() -> None:
    assert SCORES["exact"].precision == 1.0


def test_token_catches_copies_and_renames() -> None:
    token = SCORES["token"]
    assert token.recall_by_type["exact"] == 1.0
    assert token.recall_by_type["renamed"] == 1.0


def test_token_collapses_on_restructured_and_semantic() -> None:
    token = SCORES["token"]
    assert token.recall_by_type["restructured"] <= 0.1
    assert token.recall_by_type["semantic"] <= 0.1


def test_token_misses_every_semantic_clone() -> None:
    token_scores = RESULT.scores["token"]
    threshold = RESULT.thresholds["token"]
    semantic_pairs = RESULT.truth.labeled_by_type[CloneType.SEMANTIC]
    caught = {p for p in semantic_pairs if token_scores[p] >= threshold}
    assert caught == set()
