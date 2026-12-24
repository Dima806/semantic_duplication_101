"""Similarity is not equivalence: look-alikes are flagged yet kept separate."""

from __future__ import annotations

from src.config import load_settings
from src.corpus.generate import sample_inputs
from src.evaluation.arena import predicted_for, run_arena
from src.triage.decide import Decision, decide_pair

SETTINGS = load_settings()
RESULT = run_arena(settings=SETTINGS)
SCORES = {score.name: score for score in RESULT.detectors}
BY_UID = {unit.uid: unit for unit in RESULT.units}
PROBES = sample_inputs()


def test_embedding_flags_every_planted_look_alike() -> None:
    embedding = SCORES["embedding"]
    assert embedding.traps_flagged == embedding.traps_total
    predicted = predicted_for(RESULT, "embedding")
    assert RESULT.truth.trap_pairs <= predicted


def test_embedding_over_flags_so_precision_drops() -> None:
    # The whole caveat: high recall comes with lower precision than the exact match.
    assert SCORES["embedding"].precision < SCORES["exact"].precision
    assert SCORES["embedding"].precision < 0.9


def test_each_look_alike_is_kept_separate_on_evidence() -> None:
    scores = RESULT.scores["embedding"]
    for pair in RESULT.truth.trap_pairs:
        uid_a, uid_b = sorted(pair)
        unit_a, unit_b = BY_UID[uid_a], BY_UID[uid_b]
        probes = list(PROBES[unit_a.behavior] or PROBES[unit_b.behavior])
        record = decide_pair(unit_a, unit_b, scores[pair], probes)
        assert record.decision is Decision.KEEP_SEPARATE
        assert record.behavioral_match is False


def test_equivalent_pairs_are_consolidate_candidates() -> None:
    # A true duplicate, by contrast, triages to consolidate.
    original = BY_UID["sum_list::original"]
    semantic = BY_UID["sum_list::semantic"]
    record = decide_pair(original, semantic, 0.9, list(PROBES["sum_list"]))
    assert record.decision is Decision.CONSOLIDATE
    assert record.behavioral_match is True
