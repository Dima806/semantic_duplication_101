"""Score the detectors against the planted truth: the arena.

Import the arena from its module (``from src.evaluation.arena import run_arena``);
it is intentionally not re-exported here, so ``python -m src.evaluation.arena``
runs without a double-import warning.
"""

from src.evaluation.comparison import GroundTruth, cross_tree_pairs, ground_truth

__all__ = ["GroundTruth", "cross_tree_pairs", "ground_truth"]
