"""The ignore file: narrow, justified exceptions, never a blanket whitelist.

``slopo.ignore.txt`` has one entry per line. Blank lines and ``#`` comments are
skipped. An entry is either:

* an explicit pair, ``uid_a :: uid_b`` (order does not matter), to silence one hit; or
* a glob over a uid or a module path, such as ``lib/metrics/*``, to exclude a unit
  from duplication reports.

The rule the project insists on: ignore specific, explained cases. Do not list the
whole report; that hides the duplication instead of deciding about it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch

from src.corpus.clone_types import CodeUnit

# A uid already contains "::", so the pair separator is "::" wrapped in spaces.
PAIR_SEPARATOR = " :: "


@dataclass(frozen=True)
class IgnoreSpec:
    """Parsed ignore entries: explicit pairs plus unit/module globs."""

    pairs: set[frozenset[str]] = field(default_factory=set)
    globs: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.pairs and not self.globs


def parse_ignore_file(text: str) -> IgnoreSpec:
    """Parse the text of an ignore file into an :class:`IgnoreSpec`."""
    pairs: set[frozenset[str]] = set()
    globs: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if PAIR_SEPARATOR in line:
            left, right = (part.strip() for part in line.split(PAIR_SEPARATOR, 1))
            if left and right:
                pairs.add(frozenset((left, right)))
        else:
            globs.append(line)
    return IgnoreSpec(pairs=pairs, globs=tuple(globs))


def _unit_ignored(unit: CodeUnit, spec: IgnoreSpec) -> bool:
    return any(fnmatch(unit.module, glob) or fnmatch(unit.uid, glob) for glob in spec.globs)


def is_pair_ignored(
    pair: frozenset[str], units_by_uid: dict[str, CodeUnit], spec: IgnoreSpec
) -> bool:
    """A pair is ignored if listed explicitly or either unit is in ignored scope."""
    if pair in spec.pairs:
        return True
    return any(uid in units_by_uid and _unit_ignored(units_by_uid[uid], spec) for uid in pair)


def apply_ignores(
    pairs: set[frozenset[str]], units: list[CodeUnit], spec: IgnoreSpec
) -> tuple[set[frozenset[str]], set[frozenset[str]]]:
    """Split predicted pairs into ``(kept, ignored)``."""
    units_by_uid = {unit.uid: unit for unit in units}
    ignored = {pair for pair in pairs if is_pair_ignored(pair, units_by_uid, spec)}
    return pairs - ignored, ignored
