"""Triage: the discipline the detector cannot supply.

A detector gives you similarity. Triage turns a hit into a decision (reuse,
consolidate, or keep separate) backed by evidence, and withholds when equivalence
cannot be shown. It also handles the ignore file for narrow, justified exceptions.
"""

from src.triage.decide import (
    Decision,
    TriageRecord,
    behavioral_equivalence,
    decide_pair,
    triage_report,
)
from src.triage.ignore import IgnoreSpec, apply_ignores, parse_ignore_file

__all__ = [
    "Decision",
    "IgnoreSpec",
    "TriageRecord",
    "apply_ignores",
    "behavioral_equivalence",
    "decide_pair",
    "parse_ignore_file",
    "triage_report",
]
