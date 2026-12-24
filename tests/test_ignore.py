"""The ignore file narrows scope: specific pairs and areas, never the whole report."""

from __future__ import annotations

from src.corpus.generate import generate_corpus
from src.triage.ignore import apply_ignores, is_pair_ignored, parse_ignore_file

UNITS = generate_corpus()
BY_UID = {unit.uid: unit for unit in UNITS}


def test_parse_skips_comments_and_blanks() -> None:
    text = "# a comment\n\n  \nsum_list::original :: sum_list::exact\nlib/metrics/*\n"
    spec = parse_ignore_file(text)
    assert spec.globs == ("lib/metrics/*",)
    assert frozenset(("sum_list::original", "sum_list::exact")) in spec.pairs
    assert not spec.is_empty


def test_explicit_pair_is_ignored_both_orders() -> None:
    spec = parse_ignore_file("count_vowels::original :: count_vowels::renamed\n")
    forward = frozenset(("count_vowels::original", "count_vowels::renamed"))
    reversed_pair = frozenset(("count_vowels::renamed", "count_vowels::original"))
    assert is_pair_ignored(forward, BY_UID, spec)
    assert is_pair_ignored(reversed_pair, BY_UID, spec)


def test_glob_excludes_pairs_touching_an_area() -> None:
    # Ignore any pair with a unit in the lib/text area.
    spec = parse_ignore_file("lib/text/*\n")
    text_uid = next(u.uid for u in UNITS if u.module.startswith("lib/text/"))
    other_uid = next(u.uid for u in UNITS if not u.module.startswith("lib/text/"))
    assert is_pair_ignored(frozenset((text_uid, other_uid)), BY_UID, spec)


def test_apply_ignores_partitions_without_touching_unrelated() -> None:
    uids = [u.uid for u in UNITS[:4]]
    pair_ignored = frozenset((uids[0], uids[1]))
    pair_kept = frozenset((uids[2], uids[3]))
    spec = parse_ignore_file(f"{uids[0]} :: {uids[1]}\n")
    kept, ignored = apply_ignores({pair_ignored, pair_kept}, UNITS, spec)
    assert ignored == {pair_ignored}
    assert kept == {pair_kept}


def test_empty_ignore_keeps_everything() -> None:
    spec = parse_ignore_file("# nothing here\n")
    assert spec.is_empty
    pairs = {frozenset((UNITS[0].uid, UNITS[1].uid))}
    kept, ignored = apply_ignores(pairs, UNITS, spec)
    assert kept == pairs
    assert ignored == set()
