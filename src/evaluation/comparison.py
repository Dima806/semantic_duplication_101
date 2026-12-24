"""Ground truth derived from the planted design, and detector-vs-detector views.

Two units are true duplicates exactly when they share a behaviour and neither is a
distractor. Per-type recall is scored against the specific (original, clone) pairs.
Trap pairs (an original and its look-alike distractor) are known non-duplicates:
flagging one is a false positive and the subject of the precision caveat.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from src.corpus.clone_types import CloneType, CodeUnit, Role


@dataclass(frozen=True)
class GroundTruth:
    """Everything the arena scores against, read off the planted corpus."""

    true_pairs: set[frozenset[str]]
    labeled_by_type: dict[CloneType, set[frozenset[str]]]
    trap_pairs: set[frozenset[str]]


def ground_truth(units: list[CodeUnit]) -> GroundTruth:
    """Build the ground truth from the units' planted labels."""
    real = [unit for unit in units if unit.is_real_duplicate_candidate]
    true_pairs = {
        frozenset((a.uid, b.uid)) for a, b in combinations(real, 2) if a.behavior == b.behavior
    }

    labeled: dict[CloneType, set[frozenset[str]]] = {clone: set() for clone in CloneType}
    traps: set[frozenset[str]] = set()
    for unit in units:
        if unit.origin_uid is None:
            continue
        pair = frozenset((unit.origin_uid, unit.uid))
        if unit.role is Role.CLONE and unit.clone_type is not None:
            labeled[unit.clone_type].add(pair)
        elif unit.role is Role.DISTRACTOR:
            traps.add(pair)
    return GroundTruth(true_pairs=true_pairs, labeled_by_type=labeled, trap_pairs=traps)


def cross_tree_pairs(units: list[CodeUnit], pairs: set[frozenset[str]]) -> set[frozenset[str]]:
    """Pairs whose two units live in different top-level packages.

    These are the duplicates that sit far apart in the tree: the copies a
    neighbour-only check would never connect.
    """
    top = {unit.uid: unit.module.split("/", 1)[0] for unit in units}
    out: set[frozenset[str]] = set()
    for pair in pairs:
        uid_a, uid_b = tuple(pair)
        if top.get(uid_a) != top.get(uid_b):
            out.add(pair)
    return out


def caught_and_missed(
    scores: dict[frozenset[str], float],
    threshold: float,
    target: set[frozenset[str]],
) -> tuple[set[frozenset[str]], set[frozenset[str]]]:
    """Split ``target`` pairs into those the detector catches and those it misses."""
    caught = {pair for pair in target if scores.get(pair, 0.0) >= threshold}
    return caught, target - caught
