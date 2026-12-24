"""The planted corpus: every pair is labeled, and each clone type is valid."""

from __future__ import annotations

import ast

import pytest

from src.corpus.clone_types import ORDERED_TYPES, CloneType, CodeUnit, Role
from src.corpus.generate import BEHAVIORS, DISTRACTORS, generate_corpus, sample_inputs
from src.evaluation.comparison import ground_truth
from src.triage.decide import behavioral_equivalence

UNITS = generate_corpus()
BY_UID = {unit.uid: unit for unit in UNITS}
PROBES = sample_inputs()


def test_corpus_is_deterministic() -> None:
    again = generate_corpus()
    assert [u.uid for u in UNITS] == [u.uid for u in again]
    assert [u.source for u in UNITS] == [u.source for u in again]


def test_counts() -> None:
    originals = [u for u in UNITS if u.role is Role.ORIGINAL]
    clones = [u for u in UNITS if u.role is Role.CLONE]
    distractors = [u for u in UNITS if u.role is Role.DISTRACTOR]
    assert len(originals) == len(BEHAVIORS) == 10
    assert len(clones) == len(BEHAVIORS) * len(ORDERED_TYPES) == 40
    assert len(distractors) == len(DISTRACTORS) == 5


def test_every_behavior_has_all_clone_types() -> None:
    for spec in BEHAVIORS:
        present = {u.clone_type for u in UNITS if u.behavior == spec.key and u.role is Role.CLONE}
        assert present == set(ORDERED_TYPES), f"{spec.key} missing {set(ORDERED_TYPES) - present}"


def test_all_sources_parse_to_one_function() -> None:
    for unit in UNITS:
        tree = ast.parse(unit.source)
        funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        assert len(funcs) == 1, unit.uid
        assert funcs[0].name == unit.name


@pytest.mark.parametrize("spec", BEHAVIORS, ids=[s.key for s in BEHAVIORS])
def test_clones_are_behaviorally_equivalent_to_their_original(spec: object) -> None:
    key = spec.key  # type: ignore[attr-defined]
    original = BY_UID[f"{key}::original"]
    inputs = list(PROBES[key])
    for clone in ORDERED_TYPES:
        clone_unit = BY_UID[f"{key}::{clone.short}"]
        match, matched, total = behavioral_equivalence(original, clone_unit, inputs)
        assert match is True, f"{clone_unit.uid}: only {matched}/{total} probes matched"


def test_distractors_behave_differently_from_their_look_alike() -> None:
    for distractor in DISTRACTORS:
        trap = BY_UID[f"{distractor.key}::distractor"]
        base = BY_UID[f"{distractor.mimics}::original"]
        match, _matched, total = behavioral_equivalence(base, trap, list(PROBES[distractor.key]))
        assert total > 0
        assert match is False, f"{trap.uid} should differ from {base.uid}"


def test_ground_truth_shape() -> None:
    truth = ground_truth(UNITS)
    assert len(truth.true_pairs) == 100
    assert len(truth.trap_pairs) == len(DISTRACTORS)
    for clone in CloneType:
        assert len(truth.labeled_by_type[clone]) == len(BEHAVIORS)


def test_unit_dict_round_trip() -> None:
    for unit in UNITS:
        assert CodeUnit.from_dict(unit.to_dict()) == unit
