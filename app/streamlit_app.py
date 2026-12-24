"""Streamlit app: explore semantic duplication on the planted corpus.

Four views: a duplication explorer (two functions, three detectors, a verdict), the
arena (recall by clone type, precision and recall), the embedding space (a 2-D
projection with planted pairs linked), and a triage queue (hits turned into
decisions, with an ignore-file preview).

Run with ``make run`` (it puts the repo root on PYTHONPATH).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from src.config import load_settings
from src.corpus.clone_types import ORDERED_TYPES, Role
from src.corpus.generate import load_corpus, sample_inputs
from src.detectors import (
    EmbeddingDetector,
    fingerprints,
    source_hash,
)
from src.detectors.embedding import FeatureCodeEmbedder
from src.evaluation.arena import predicted_for, run_arena
from src.evaluation.comparison import cross_tree_pairs
from src.triage import apply_ignores, parse_ignore_file, triage_report

SERIES = {"exact": "#257de0", "token": "#f47230", "embedding": "#00b894"}
ROLE_COLOR = {
    Role.ORIGINAL.value: "#257de0",
    Role.CLONE.value: "#00b894",
    Role.DISTRACTOR.value: "#f47230",
}


@st.cache_resource
def _load():
    settings = load_settings()
    units = load_corpus(settings)
    result = run_arena(units, settings)
    return settings, units, result


def _token_similarity(code_a: str, code_b: str) -> float:
    fa, fb = fingerprints(code_a), fingerprints(code_b)
    union = fa | fb
    return len(fa & fb) / len(union) if union else 0.0


def _embedding_similarity(code_a: str, code_b: str) -> float:
    vectors = FeatureCodeEmbedder().encode([code_a, code_b])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vectors / norms
    return float(np.clip(unit[0] @ unit[1], 0.0, 1.0))


def _verdict(exact: bool, token: float, embedding: float, settings) -> tuple[str, str]:
    if exact:
        return "Exact copy (Type-1)", "Identical normalized source. Safe to consolidate."
    if token >= settings.thresholds.token:
        return "Renamed copy (Type-2)", "Token tools catch this. Likely a consolidate candidate."
    if embedding >= settings.thresholds.embedding:
        return (
            "Semantic match (Type-3/4): review",
            "Only the embedding sees this. Similarity is not equivalence: inspect and run both before merging.",
        )
    return "Distinct", "No detector calls these duplicates."


def view_explorer(settings, units) -> None:
    st.subheader("Duplication explorer")
    st.caption(
        "Pick or paste two functions. See exact, token, and embedding similarity, and a verdict."
    )
    labels = {f"{u.name}  ({u.uid})": u for u in units}
    names = list(labels)
    col_a, col_b = st.columns(2)
    with col_a:
        pick_a = st.selectbox(
            "Function A",
            names,
            index=names.index(next(n for n in names if "sum_list::original" in n)),
        )
        code_a = st.text_area("Code A", labels[pick_a].source, height=200, key="code_a")
    with col_b:
        default_b = next(n for n in names if "sum_list::semantic" in n)
        pick_b = st.selectbox("Function B", names, index=names.index(default_b))
        code_b = st.text_area("Code B", labels[pick_b].source, height=200, key="code_b")

    try:
        exact = source_hash(code_a) == source_hash(code_b)
        token = _token_similarity(code_a, code_b)
        embedding = _embedding_similarity(code_a, code_b)
    except SyntaxError as error:
        st.error(f"Could not parse one of the functions: {error}")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("exact", "match" if exact else "no")
    m2.metric("token (winnowing)", f"{token:.2f}")
    m3.metric("embedding (cosine)", f"{embedding:.2f}")
    verdict, note = _verdict(exact, token, embedding, settings)
    st.info(f"**{verdict}.** {note}")


def view_arena(result) -> None:
    st.subheader("The arena")
    st.caption("Recall by clone type and overall precision, scored against the planted truth.")
    rows = result.to_records()
    frame = pd.DataFrame(rows)
    frame["clone_type"] = pd.Categorical(
        frame["clone_type"], [clone.label for clone in ORDERED_TYPES], ordered=True
    )
    fig = px.bar(
        frame,
        x="clone_type",
        y="recall",
        color="detector",
        barmode="group",
        color_discrete_map=SERIES,
        range_y=[0, 1.05],
        labels={"clone_type": "clone type", "recall": "recall"},
    )
    fig.update_layout(legend_title_text="detector", height=440)
    st.plotly_chart(fig, use_container_width=True)

    summary = pd.DataFrame(
        [
            {
                "detector": s.name,
                "precision": round(s.precision, 2),
                "recall": round(s.recall_overall, 2),
                "look-alikes flagged": f"{s.traps_flagged}/{s.traps_total}",
                "threshold": s.threshold,
            }
            for s in result.detectors
        ]
    )
    st.dataframe(summary, hide_index=True, use_container_width=True)
    st.caption(
        "Token recall collapses on Type-3/4. The embedding recovers them, and its precision falls because it flags the look-alikes."
    )


def view_space(settings, result) -> None:
    st.subheader("Embedding space")
    st.caption(
        "A 2-D projection of the code embeddings. Scores are computed in full vector space, not read off this picture."
    )
    units = result.units
    vectors = EmbeddingDetector().embed(units)
    coords = PCA(n_components=2, random_state=settings.seed).fit_transform(vectors)
    index = {u.uid: i for i, u in enumerate(units)}

    fig = go.Figure()
    for pair in result.truth.true_pairs:
        a, b = tuple(pair)
        fig.add_trace(
            go.Scatter(
                x=[coords[index[a], 0], coords[index[b], 0]],
                y=[coords[index[a], 1], coords[index[b], 1]],
                mode="lines",
                line={"color": "rgba(0,184,148,0.25)", "width": 1},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    frame = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "role": [u.role.value for u in units],
            "name": [u.name for u in units],
            "module": [u.module for u in units],
        }
    )
    for role, color in ROLE_COLOR.items():
        sub = frame[frame["role"] == role]
        fig.add_trace(
            go.Scatter(
                x=sub["x"],
                y=sub["y"],
                mode="markers",
                name=role,
                marker={"color": color, "size": 11, "line": {"color": "white", "width": 1}},
                text=sub["name"] + "  (" + sub["module"] + ")",
                hoverinfo="text",
            )
        )
    fig.update_layout(height=560, legend_title_text="role")
    st.plotly_chart(fig, use_container_width=True)
    cross = cross_tree_pairs(units, result.truth.true_pairs)
    st.caption(
        f"{len(cross)} of {len(result.truth.true_pairs)} planted duplicate pairs sit in different packages: far apart in the tree."
    )


def view_triage(settings, result) -> None:
    st.subheader("Triage queue")
    st.caption(
        "Every embedding hit becomes a decision, backed by running both functions. Similarity is not equivalence."
    )
    pairs = predicted_for(result, "embedding")
    ignore_text = st.text_area(
        "slopo.ignore.txt (narrow, justified exceptions only, never the whole report)",
        "# uid_a :: uid_b   to silence one hit\n# lib/metrics/*     to exclude an area\n",
        height=110,
    )
    spec = parse_ignore_file(ignore_text)
    kept, ignored = apply_ignores(pairs, result.units, spec)
    records = triage_report(kept, result.units, result.scores["embedding"], sample_inputs())
    by_uid = {u.uid: u for u in result.units}
    table = pd.DataFrame(
        [
            {
                "A": by_uid[r.uid_a].name,
                "B": by_uid[r.uid_b].name,
                "similarity": round(r.similarity, 2),
                "probes": f"{r.probes_matched}/{r.probes_total}",
                "decision": r.decision.value,
                "note": r.note,
            }
            for r in records
        ]
    )
    st.write(f"{len(kept)} hits in queue, {len(ignored)} ignored.")
    st.dataframe(table, hide_index=True, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="Semantic Duplication 101", layout="wide")
    st.title("Semantic Duplication 101")
    st.caption("The copy-paste your linter can't see, and how an embedding detector finds it.")
    settings, units, result = _load()
    tabs = st.tabs(["Explorer", "The arena", "Embedding space", "Triage queue"])
    with tabs[0]:
        view_explorer(settings, units)
    with tabs[1]:
        view_arena(result)
    with tabs[2]:
        view_space(settings, result)
    with tabs[3]:
        view_triage(settings, result)


if __name__ == "__main__":
    main()
