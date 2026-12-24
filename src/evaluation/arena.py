"""The arena: precision and recall by clone type, across detectors, vs the truth.

This is the measured heart of the project. Each detector scores every pair; at its
threshold we compute recall per clone type, overall recall and precision, and how
many planted look-alikes it flagged. The token detector's collapse on Type-3 and
Type-4 and the embedding detector's recovery (with its lower precision) come out as
numbers, not claims.

Run ``python -m src.evaluation.arena`` to print the table and save it to the
figure-data directory as JSON.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from src.config import Settings, load_settings
from src.corpus.clone_types import ORDERED_TYPES, CodeUnit
from src.corpus.generate import load_corpus
from src.detectors import (
    Detector,
    EmbeddingDetector,
    ExactDetector,
    TokenDetector,
)
from src.evaluation.comparison import GroundTruth, ground_truth


@dataclass(frozen=True)
class DetectorScore:
    """One detector's results against the planted truth, at its threshold."""

    name: str
    threshold: float
    recall_by_type: dict[str, float]
    recall_overall: float
    precision: float
    predicted: int
    true_positives: int
    traps_flagged: int
    traps_total: int

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "threshold": self.threshold,
            "recall_by_type": {key: round(value, 4) for key, value in self.recall_by_type.items()},
            "recall_overall": round(self.recall_overall, 4),
            "precision": round(self.precision, 4),
            "predicted": self.predicted,
            "true_positives": self.true_positives,
            "traps_flagged": self.traps_flagged,
            "traps_total": self.traps_total,
        }


@dataclass(frozen=True)
class ArenaResult:
    """The whole arena: per-detector scores, the raw pair scores, the truth."""

    detectors: list[DetectorScore]
    scores: dict[str, dict[frozenset[str], float]]
    thresholds: dict[str, float]
    truth: GroundTruth
    units: list[CodeUnit]

    def to_records(self) -> list[dict[str, object]]:
        """Long-form rows (detector, clone_type, recall) for plotting."""
        rows: list[dict[str, object]] = []
        for score in self.detectors:
            for clone in ORDERED_TYPES:
                rows.append(
                    {
                        "detector": score.name,
                        "clone_type": clone.label,
                        "clone_short": clone.short,
                        "recall": score.recall_by_type[clone.short],
                    }
                )
        return rows

    def to_dict(self) -> dict[str, object]:
        return {
            "detectors": [score.to_dict() for score in self.detectors],
            "n_units": len(self.units),
            "n_true_pairs": len(self.truth.true_pairs),
            "n_trap_pairs": len(self.truth.trap_pairs),
        }


def build_detectors(settings: Settings) -> list[tuple[Detector, float]]:
    """The three from-scratch detectors paired with their thresholds."""
    return [
        (ExactDetector(), settings.thresholds.exact),
        (TokenDetector(), settings.thresholds.token),
        (EmbeddingDetector(), settings.thresholds.embedding),
    ]


def _recall(predicted: set[frozenset[str]], target: set[frozenset[str]]) -> float:
    if not target:
        return 0.0
    return len(predicted & target) / len(target)


def _score_detector(
    detector: Detector,
    threshold: float,
    scores: dict[frozenset[str], float],
    truth: GroundTruth,
) -> DetectorScore:
    predicted = {pair for pair, value in scores.items() if value >= threshold}
    true_positives = predicted & truth.true_pairs
    precision = len(true_positives) / len(predicted) if predicted else 0.0
    recall_by_type = {
        clone.short: _recall(predicted, truth.labeled_by_type[clone]) for clone in ORDERED_TYPES
    }
    return DetectorScore(
        name=detector.name,
        threshold=threshold,
        recall_by_type=recall_by_type,
        recall_overall=_recall(predicted, truth.true_pairs),
        precision=precision,
        predicted=len(predicted),
        true_positives=len(true_positives),
        traps_flagged=len(predicted & truth.trap_pairs),
        traps_total=len(truth.trap_pairs),
    )


def run_arena(
    units: list[CodeUnit] | None = None, settings: Settings | None = None
) -> ArenaResult:
    """Score every detector against the planted truth and return the full result."""
    settings = settings or load_settings()
    units = units if units is not None else load_corpus(settings)
    truth = ground_truth(units)

    detector_scores: list[DetectorScore] = []
    raw_scores: dict[str, dict[frozenset[str], float]] = {}
    thresholds: dict[str, float] = {}
    for detector, threshold in build_detectors(settings):
        scores = detector.score_pairs(units)
        raw_scores[detector.name] = scores
        thresholds[detector.name] = threshold
        detector_scores.append(_score_detector(detector, threshold, scores, truth))

    return ArenaResult(
        detectors=detector_scores,
        scores=raw_scores,
        thresholds=thresholds,
        truth=truth,
        units=units,
    )


def predicted_for(result: ArenaResult, detector_name: str) -> set[frozenset[str]]:
    """The pairs a named detector predicts as duplicates, at its threshold."""
    return {
        pair
        for pair, value in result.scores[detector_name].items()
        if value >= result.thresholds[detector_name]
    }


def _print_table(result: ArenaResult) -> None:
    header = f"{'detector':12}" + "".join(f"{clone.short:>14}" for clone in ORDERED_TYPES)
    header += f"{'precision':>12}{'recall':>9}{'traps':>8}"
    print(header)
    print("-" * len(header))
    for score in result.detectors:
        row = f"{score.name:12}"
        row += "".join(f"{score.recall_by_type[clone.short]:>14.2f}" for clone in ORDERED_TYPES)
        row += f"{score.precision:>12.2f}{score.recall_overall:>9.2f}"
        row += f"{score.traps_flagged:>5}/{score.traps_total}"
        print(row)


def main() -> None:
    """Run the arena on the saved corpus and write the results as JSON."""
    settings = load_settings()
    result = run_arena(settings=settings)
    _print_table(result)

    out_dir = settings.as_absolute(settings.figure_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "arena.json"
    out_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved arena results to {out_path}")


if __name__ == "__main__":
    main()
