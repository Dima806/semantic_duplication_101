"""Figures for the notebooks and the article, each saved as a readable PNG.

Every figure is paired with the numbers behind it: :func:`save_outputs` writes a
PNG to the figures directory and a JSON of the figure's data to the figure-data
directory, so the inputs travel with the picture. Colours come from a
colorblind-safe categorical palette; marks, labels, and legends are sized to stay
legible at article scale.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from sklearn.decomposition import PCA

from src.config import Settings
from src.corpus.clone_types import ORDERED_TYPES, Role

if TYPE_CHECKING:
    from src.evaluation.arena import ArenaResult
    from src.triage.decide import TriageRecord

# Colorblind-safe categorical slots (validated light-mode palette).
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
GREEN = "#008a17"
INK = "#191919"
MUTED = "#666666"
GRID = "#dcdcdc"

DETECTOR_COLORS = {"exact": BLUE, "token": ORANGE, "embedding": AQUA}
DETECTOR_LABELS = {
    "exact": "exact (hash)",
    "token": "token (winnowing)",
    "embedding": "embedding (cosine)",
}
ROLE_COLORS = {Role.ORIGINAL: BLUE, Role.CLONE: AQUA, Role.DISTRACTOR: ORANGE}
CATEGORY_COLORS = {"duplicate": AQUA, "look-alike": ORANGE, "unrelated": MUTED}


def setup_style() -> None:
    """Apply a clean, legible matplotlib style. Call once per notebook."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 12.5,
            "axes.titlesize": 15.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 12.5,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 11,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )


@dataclass(frozen=True)
class FigurePaths:
    """Where a figure and its data landed."""

    png: Path
    json: Path


def save_outputs(
    fig: Figure, name: str, data: Mapping[str, object], settings: Settings
) -> FigurePaths:
    """Save ``fig`` as ``name.png`` and ``data`` as ``name.json``. Returns the paths."""
    fig_dir = settings.as_absolute(settings.figures_dir)
    data_dir = settings.as_absolute(settings.figure_data_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    png = fig_dir / f"{name}.png"
    js = data_dir / f"{name}.json"
    fig.savefig(png)
    plt.close(fig)
    js.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return FigurePaths(png=png, json=js)


def save_json(data: Mapping[str, object], name: str, settings: Settings) -> Path:
    """Save a standalone JSON of textual or numerical inputs (no figure)."""
    data_dir = settings.as_absolute(settings.figure_data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{name}.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _annotate_bars(axis: plt.Axes, bars: Any, values: list[float]) -> None:
    for rect, value in zip(bars, values, strict=False):
        axis.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color=INK,
        )


def plot_recall_by_type(
    result: ArenaResult, settings: Settings, name: str, detectors: list[str] | None = None
) -> FigurePaths:
    """Grouped bars: recall by clone type, one group of bars per detector.

    This is the showpiece: the token detector's bars drop to the floor on
    restructured and semantic clones while the embedding detector's stay up.
    """
    names = detectors or [score.name for score in result.detectors]
    scores = {s.name: s for s in result.detectors}
    labels = [clone.short for clone in ORDERED_TYPES]
    x = np.arange(len(labels))
    width = 0.8 / len(names)

    fig, axis = plt.subplots(figsize=(10.6, 5.7))
    for index, det in enumerate(names):
        values = [scores[det].recall_by_type[clone.short] for clone in ORDERED_TYPES]
        offset = (index - (len(names) - 1) / 2) * width
        bars = axis.bar(
            x + offset,
            values,
            width,
            label=DETECTOR_LABELS.get(det, det),
            color=DETECTOR_COLORS.get(det, MUTED),
            edgecolor="white",
            linewidth=0.8,
        )
        _annotate_bars(axis, bars, values)

    axis.set_xticks(x, [clone.label for clone in ORDERED_TYPES])
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("recall (share of planted clones found)")
    axis.set_title("What each detector catches, by clone type")
    axis.axvspan(1.5, 3.5, color=YELLOW, alpha=0.08)
    axis.text(2.5, 1.065, "where token tools go blind", ha="center", color=MUTED, fontsize=11.5)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), title="detector")
    fig.tight_layout()

    data = {"records": result.to_records(), "thresholds": result.thresholds}
    return save_outputs(fig, name, data, settings)


def plot_precision_recall(result: ArenaResult, settings: Settings, name: str) -> FigurePaths:
    """Grouped bars: overall precision and recall per detector."""
    names = [score.name for score in result.detectors]
    scores = {s.name: s for s in result.detectors}
    x = np.arange(len(names))
    width = 0.38

    fig, axis = plt.subplots(figsize=(8.6, 5.4))
    recall = [scores[n].recall_overall for n in names]
    precision = [scores[n].precision for n in names]
    bars_r = axis.bar(x - width / 2, recall, width, label="recall", color=BLUE, edgecolor="white")
    bars_p = axis.bar(
        x + width / 2, precision, width, label="precision", color=ORANGE, edgecolor="white"
    )
    _annotate_bars(axis, bars_r, recall)
    _annotate_bars(axis, bars_p, precision)

    axis.set_xticks(x, [DETECTOR_LABELS.get(n, n) for n in names])
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("score vs the planted truth")
    axis.set_title("Recall rises, precision falls: the embedding trade-off")
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", ncols=2)
    fig.tight_layout()

    data = {s.name: s.to_dict() for s in result.detectors}
    return save_outputs(fig, name, data, settings)


def _pair_category(pair: frozenset[str], result: ArenaResult) -> str:
    if pair in result.truth.true_pairs:
        return "duplicate"
    if pair in result.truth.trap_pairs:
        return "look-alike"
    return "unrelated"


def plot_token_vs_embedding(result: ArenaResult, settings: Settings, name: str) -> FigurePaths:
    """Scatter every pair: token similarity (x) against embedding similarity (y).

    Planted duplicates sit high on the embedding axis whatever the token score;
    look-alikes sit high too, which is the precision caveat made visible.
    """
    token = result.scores["token"]
    embedding = result.scores["embedding"]
    fig, axis = plt.subplots(figsize=(8.8, 6.2))
    plotted: dict[str, dict[str, list[float]]] = {}
    for pair in embedding:
        category = _pair_category(pair, result)
        if category == "unrelated" and embedding[pair] < 0.5 and token.get(pair, 0.0) < 0.3:
            continue  # thin the cloud of obvious non-pairs so the story is legible
        bucket = plotted.setdefault(category, {"x": [], "y": []})
        bucket["x"].append(token.get(pair, 0.0))
        bucket["y"].append(embedding[pair])

    order = ["unrelated", "duplicate", "look-alike"]
    sizes = {"unrelated": 26, "duplicate": 46, "look-alike": 70}
    markers = {"unrelated": "o", "duplicate": "o", "look-alike": "X"}
    for category in order:
        if category not in plotted:
            continue
        axis.scatter(
            plotted[category]["x"],
            plotted[category]["y"],
            s=sizes[category],
            c=CATEGORY_COLORS[category],
            marker=markers[category],
            edgecolors="white",
            linewidths=0.6,
            alpha=0.9,
            label=f"{category} ({len(plotted[category]['x'])})",
        )
    axis.axhline(result.thresholds["embedding"], color=AQUA, linestyle="--", linewidth=1.3)
    axis.axvline(result.thresholds["token"], color=ORANGE, linestyle="--", linewidth=1.3)
    axis.text(
        0.02, result.thresholds["embedding"] + 0.01, "embedding threshold", color=AQUA, fontsize=10
    )
    axis.text(
        result.thresholds["token"] + 0.01, 0.02, "token\nthreshold", color=ORANGE, fontsize=10
    )
    axis.set_xlabel("token similarity (winnowing)")
    axis.set_ylabel("embedding similarity (cosine)")
    axis.set_xlim(-0.03, 1.03)
    axis.set_ylim(-0.03, 1.05)
    axis.set_title("Token vs embedding similarity, per pair")
    axis.grid(color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.legend(loc="lower right", title="pair kind")
    fig.tight_layout()

    data = {
        "counts": {cat: len(vals["x"]) for cat, vals in plotted.items()},
        "thresholds": result.thresholds,
    }
    return save_outputs(fig, name, data, settings)


def plot_embedding_space(result: ArenaResult, settings: Settings, name: str) -> FigurePaths:
    """A 2-D projection of the code embeddings, with planted duplicates linked.

    Scores are computed in full vector space; this projection is only a readable
    shadow of it. Lines join planted duplicate pairs, including the many that sit
    in different packages, far apart in the tree.
    """
    from src.detectors import EmbeddingDetector

    units = result.units
    vectors = EmbeddingDetector().embed(units)
    coords = PCA(n_components=2, random_state=settings.seed).fit_transform(vectors)
    index = {unit.uid: position for position, unit in enumerate(units)}

    fig, axis = plt.subplots(figsize=(9.4, 6.6))
    for pair in result.truth.true_pairs:
        uid_a, uid_b = tuple(pair)
        axis.plot(
            [coords[index[uid_a], 0], coords[index[uid_b], 0]],
            [coords[index[uid_a], 1], coords[index[uid_b], 1]],
            color=AQUA,
            alpha=0.18,
            linewidth=0.9,
            zorder=1,
        )
    for role in (Role.CLONE, Role.ORIGINAL, Role.DISTRACTOR):
        rows = [index[u.uid] for u in units if u.role is role]
        axis.scatter(
            coords[rows, 0],
            coords[rows, 1],
            s=90 if role is Role.ORIGINAL else 58,
            c=ROLE_COLORS[role],
            marker="*" if role is Role.ORIGINAL else ("X" if role is Role.DISTRACTOR else "o"),
            edgecolors="white",
            linewidths=0.7,
            zorder=3,
            label={
                Role.ORIGINAL: "original",
                Role.CLONE: "clone",
                Role.DISTRACTOR: "distractor (look-alike)",
            }[role],
        )
    axis.set_title("Code embeddings: clones cluster, distractors sit in the trap")
    axis.set_xlabel("projection axis 1")
    axis.set_ylabel("projection axis 2")
    axis.grid(color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.legend(loc="best", title="role")
    fig.text(
        0.5,
        -0.02,
        "Lines join planted duplicate pairs. Similarity is measured in full vector space, not read off this projection.",
        ha="center",
        color=MUTED,
        fontsize=9.5,
    )
    fig.tight_layout()

    data = {"n_units": len(units), "n_linked_pairs": len(result.truth.true_pairs)}
    return save_outputs(fig, name, data, settings)


def plot_score_distribution(
    result: ArenaResult, detector_name: str, settings: Settings, name: str
) -> FigurePaths:
    """Histogram of a detector's pair scores, split by planted category."""
    scores = result.scores[detector_name]
    buckets: dict[str, list[float]] = {"duplicate": [], "look-alike": [], "unrelated": []}
    for pair, value in scores.items():
        buckets[_pair_category(pair, result)].append(value)

    fig, axis = plt.subplots(figsize=(9.0, 5.4))
    bins = list(np.linspace(0, 1, 26))
    for category in ("unrelated", "duplicate", "look-alike"):
        if buckets[category]:
            axis.hist(
                buckets[category],
                bins=bins,
                color=CATEGORY_COLORS[category],
                alpha=0.72,
                label=f"{category} ({len(buckets[category])})",
                edgecolor="white",
                linewidth=0.5,
            )
    axis.axvline(result.thresholds[detector_name], color=INK, linestyle="--", linewidth=1.3)
    axis.text(
        result.thresholds[detector_name] + 0.01,
        axis.get_ylim()[1] * 0.9,
        f"threshold {result.thresholds[detector_name]:.2f}",
        color=INK,
        fontsize=10,
    )
    axis.set_xlabel(f"{DETECTOR_LABELS.get(detector_name, detector_name)} similarity")
    axis.set_ylabel("number of pairs")
    axis.set_title(f"Where the {detector_name} detector puts each kind of pair")
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), title="pair kind")
    fig.tight_layout()

    data = {
        cat: {"count": len(vals), "scores": [round(v, 4) for v in sorted(vals)]}
        for cat, vals in buckets.items()
    }
    return save_outputs(fig, name, data, settings)


def plot_triage_outcomes(
    records: list[TriageRecord], settings: Settings, name: str
) -> FigurePaths:
    """Bar chart of triage decisions over the embedding detector's hits."""
    counts: dict[str, int] = {}
    for record in records:
        decision = record.decision.value
        counts[decision] = counts.get(decision, 0) + 1
    order = ["consolidate", "keep-separate", "hold", "reuse"]
    labels = [d for d in order if d in counts]
    values = [counts[d] for d in labels]
    colors = {"consolidate": AQUA, "keep-separate": ORANGE, "hold": YELLOW, "reuse": BLUE}

    fig, axis = plt.subplots(figsize=(8.0, 5.0))
    bars = axis.bar(
        labels, values, color=[colors.get(d, MUTED) for d in labels], edgecolor="white"
    )
    for rect, value in zip(bars, values, strict=False):
        axis.text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.1,
            str(value),
            ha="center",
            va="bottom",
            fontsize=11.5,
            color=INK,
        )
    axis.set_ylabel("number of hits")
    axis.set_title("Triage turns similarity hits into decisions, with evidence")
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    fig.tight_layout()

    data = {"counts": counts}
    return save_outputs(fig, name, data, settings)


def plot_guardrail_stack(settings: Settings, name: str) -> FigurePaths:
    """A simple schematic of where Slopo sits in the guardrail stack."""
    layers = [
        ("Linters + type checker (ruff, ty)", "the foundation: syntax, style, types", BLUE),
        ("Vulture", "dead code (inventory to review)", AQUA),
        ("Convention checks", "project rules, e.g. embeddings-local-only", GREEN),
        ("Slopo", "semantic duplication, with triage", ORANGE),
    ]
    fig, axis = plt.subplots(figsize=(9.0, 5.2))
    for position, (title, subtitle, color) in enumerate(layers):
        y = len(layers) - 1 - position
        axis.add_patch(Rectangle((0.04, y + 0.12), 0.92, 0.76, color=color, alpha=0.9))
        axis.text(
            0.5,
            y + 0.6,
            title,
            ha="center",
            va="center",
            color="white",
            fontsize=13.5,
            fontweight="bold",
        )
        axis.text(0.5, y + 0.33, subtitle, ha="center", va="center", color="white", fontsize=10.5)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, len(layers))
    axis.axis("off")
    axis.set_title("The guardrail stack: Slopo owns duplication")
    fig.tight_layout()

    data = {"layers": [{"name": title, "role": subtitle} for title, subtitle, _ in layers]}
    return save_outputs(fig, name, data, settings)


def plot_similarity_heatmap(
    labels: list[str],
    matrix: Any,
    title: str,
    settings: Settings,
    name: str,
    note: str = "",
) -> FigurePaths:
    """Heatmap of pairwise cosine similarity for a small set of functions.

    Used to show that a real local embedding model (sentence-transformers) places
    clone variants close together and keeps an unrelated function far: the same
    signal the from-scratch detector uses, read straight off the vectors.
    """
    grid = np.asarray(matrix, dtype=float)
    ramp = LinearSegmentedColormap.from_list("slopo_blue", ["#eef4fc", BLUE, "#123f72"])
    span = 0.62 * len(labels) + 3.4
    fig, axis = plt.subplots(figsize=(span, span * 0.84))
    image = axis.imshow(grid, cmap=ramp, vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = float(grid[i, j])
            axis.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.55 else INK,
                fontsize=10,
            )
    bar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    bar.set_label("cosine similarity", fontsize=11)
    axis.set_title(title)
    if note:
        fig.text(0.5, -0.04, note, ha="center", color=MUTED, fontsize=9.5)
    fig.tight_layout()

    data = {"labels": labels, "matrix": [[round(float(v), 4) for v in row] for row in grid]}
    return save_outputs(fig, name, data, settings)
