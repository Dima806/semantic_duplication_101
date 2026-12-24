"""Turn a similarity hit into a decision backed by evidence.

The evidence here is behavioural: we run both functions on the same sample inputs
and compare their outputs. Identical outputs on every probe is evidence the two
are equivalent and a candidate to consolidate. Differing outputs is proof they are
not, however similar they look, so they are kept separate. If a function cannot be
run, or there is nothing to probe it with, equivalence is unproven and we HOLD:
the withhold rule, because an unverifiable merge is not acceptable.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from src.corpus.clone_types import CodeUnit


def _outputs_equal(left: object, right: object) -> bool:
    """Compare two outputs, tolerating float rounding between implementations.

    Two spellings of one formula can differ in the last bit, so numbers are
    compared with a tiny tolerance. The tolerance is far smaller than any real
    behavioural difference, so look-alikes that truly diverge still read as unequal.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, int | float) and isinstance(right, int | float):
        return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(left, list | tuple) and isinstance(right, list | tuple):
        return len(left) == len(right) and all(
            _outputs_equal(x, y) for x, y in zip(left, right, strict=False)
        )
    return left == right


class Decision(StrEnum):
    """What to do with a hit. Never an automatic merge."""

    REUSE = "reuse"
    CONSOLIDATE = "consolidate"
    KEEP_SEPARATE = "keep-separate"
    HOLD = "hold"


@dataclass(frozen=True)
class TriageRecord:
    """A triaged hit: the pair, the evidence, and the decision that follows."""

    uid_a: str
    uid_b: str
    similarity: float
    behavioral_match: bool | None
    probes_matched: int
    probes_total: int
    decision: Decision
    note: str

    def to_dict(self) -> dict[str, object]:
        return {
            "uid_a": self.uid_a,
            "uid_b": self.uid_b,
            "similarity": round(self.similarity, 4),
            "behavioral_match": self.behavioral_match,
            "probes": f"{self.probes_matched}/{self.probes_total}",
            "decision": self.decision.value,
            "note": self.note,
        }


def _load_callable(unit: CodeUnit) -> Callable[..., object]:
    """Define the unit's function in a fresh namespace and hand it back.

    The source is our own generated, trusted code, so ``exec`` is safe here.
    """
    namespace: dict[str, object] = {}
    exec(unit.source, namespace)
    func = namespace.get(unit.name)
    if not callable(func):
        raise ValueError(f"{unit.uid}: no callable named {unit.name}")
    return func


def behavioral_equivalence(
    unit_a: CodeUnit,
    unit_b: CodeUnit,
    inputs: list[tuple[object, ...]],
) -> tuple[bool | None, int, int]:
    """Run both functions on each input and compare outputs.

    Returns ``(match, matched, total)``. ``match`` is None when equivalence cannot
    be established (a call raised, or there were no inputs to probe with).
    """
    if not inputs:
        return None, 0, 0
    try:
        func_a = _load_callable(unit_a)
        func_b = _load_callable(unit_b)
    except (ValueError, SyntaxError):
        return None, 0, 0

    matched = 0
    for args in inputs:
        try:
            out_a = func_a(*copy.deepcopy(args))
            out_b = func_b(*copy.deepcopy(args))
        except Exception:
            # A crash on a shared input means equivalence is unproven: hold.
            return None, matched, len(inputs)
        if _outputs_equal(out_a, out_b):
            matched += 1
    return matched == len(inputs), matched, len(inputs)


def decide_pair(
    unit_a: CodeUnit,
    unit_b: CodeUnit,
    similarity: float,
    inputs: list[tuple[object, ...]],
) -> TriageRecord:
    """Decide one hit from behavioural evidence."""
    match, matched, total = behavioral_equivalence(unit_a, unit_b, inputs)
    if match is None:
        decision = Decision.HOLD
        note = "Equivalence unproven (could not run or no inputs). Hold, do not merge."
    elif match:
        decision = Decision.CONSOLIDATE
        note = f"Identical outputs on {matched}/{total} probes. Candidate to consolidate."
    else:
        decision = Decision.KEEP_SEPARATE
        note = f"Outputs differ ({matched}/{total} match). Similar but not equivalent."
    return TriageRecord(
        uid_a=unit_a.uid,
        uid_b=unit_b.uid,
        similarity=similarity,
        behavioral_match=match,
        probes_matched=matched,
        probes_total=total,
        decision=decision,
        note=note,
    )


def triage_report(
    pairs: set[frozenset[str]],
    units: list[CodeUnit],
    scores: dict[frozenset[str], float],
    inputs_by_behavior: dict[str, tuple[tuple[object, ...], ...]],
) -> list[TriageRecord]:
    """Triage every predicted pair, most similar first."""
    by_uid = {unit.uid: unit for unit in units}
    records: list[TriageRecord] = []
    for pair in pairs:
        uid_a, uid_b = sorted(pair)
        unit_a, unit_b = by_uid[uid_a], by_uid[uid_b]
        probes = inputs_by_behavior.get(unit_a.behavior) or inputs_by_behavior.get(
            unit_b.behavior, ()
        )
        record = decide_pair(unit_a, unit_b, scores.get(pair, 0.0), list(probes))
        records.append(record)
    records.sort(key=lambda item: item.similarity, reverse=True)
    return records
