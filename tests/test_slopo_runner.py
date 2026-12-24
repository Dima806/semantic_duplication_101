"""The Slopo runner builds a local-only config and parses the report correctly."""

from __future__ import annotations

from src.corpus.generate import generate_corpus
from src.detectors.slopo_runner import (
    build_config_text,
    clusters_to_unit_pairs,
    parse_cluster_markdown,
)

UNITS = generate_corpus()


def test_config_is_local_only() -> None:
    text = build_config_text(
        source_dir="src",
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimensions=384,
        exclude=["tests/", "notebooks/"],
    )
    assert "embedding_api_key" not in text
    assert "source_dir: src" in text
    assert "embedding_model: all-MiniLM-L6-v2" in text
    assert "embedding_dimensions: 384" in text
    assert "source_dir_exclude:" in text


def test_parse_cluster_markdown() -> None:
    sample = (
        "## (3) score 0.91-0.98\n\n"
        "Hash: `abc123`\n\n"
        "### ______ 1 ______\n\n"
        "- `services/ingest/sum_list.py` lines 1-6\n"
        "- `lib/metrics/accumulate.py` lines 2-7\n"
        "```python\n...\n```\n"
    )
    cluster = parse_cluster_markdown(sample)
    assert cluster is not None
    assert cluster.number == 3
    assert cluster.score_low == 0.91
    assert cluster.score_high == 0.98
    assert len(cluster.units) == 2
    assert cluster.units[0].file_path == "services/ingest/sum_list.py"
    assert cluster.units[0].start_line == 1
    assert cluster.units[1].end_line == 7


def test_parse_returns_none_without_a_header() -> None:
    assert parse_cluster_markdown("no cluster here") is None


def test_clusters_map_back_to_corpus_pairs() -> None:
    original = next(u for u in UNITS if u.uid == "sum_list::original")
    renamed = next(u for u in UNITS if u.uid == "sum_list::renamed")
    markdown = (
        f"## (1) score 0.99\n\n- `{original.module}` lines 1-6\n- `{renamed.module}` lines 1-6\n"
    )
    cluster = parse_cluster_markdown(markdown)
    assert cluster is not None
    pairs = clusters_to_unit_pairs([cluster], UNITS)
    assert pairs == {frozenset((original.uid, renamed.uid))}
