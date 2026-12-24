"""The four clone types and the code-unit record the corpus is built from.

The clone taxonomy (Roy and Cordy, 2007):

* Type-1 exact: identical up to whitespace and comments.
* Type-2 renamed: the same structure with renamed identifiers.
* Type-3 restructured: reordered statements, a loop turned into a comprehension,
  code extracted or inlined. Same algorithm, different shape.
* Type-4 semantic: the same behaviour in genuinely different code, the "slop" an
  agent produces, sharing almost no tokens with the original.

Token tools reach Type-1 and Type-2 only, by construction. The whole project is
about what happens to Type-3 and Type-4.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum


class CloneType(StrEnum):
    """The clone type of a planted duplicate, relative to its original."""

    EXACT = "Type-1"
    RENAMED = "Type-2"
    RESTRUCTURED = "Type-3"
    SEMANTIC = "Type-4"

    @property
    def short(self) -> str:
        """A one-word name, handy for figures."""
        return {
            CloneType.EXACT: "exact",
            CloneType.RENAMED: "renamed",
            CloneType.RESTRUCTURED: "restructured",
            CloneType.SEMANTIC: "semantic",
        }[self]

    @property
    def label(self) -> str:
        """A full axis label, for example ``Type-2 (renamed)``."""
        return f"{self.value} ({self.short})"


ORDERED_TYPES: tuple[CloneType, ...] = (
    CloneType.EXACT,
    CloneType.RENAMED,
    CloneType.RESTRUCTURED,
    CloneType.SEMANTIC,
)


class Role(StrEnum):
    """What a unit is in the planted design."""

    ORIGINAL = "original"
    CLONE = "clone"
    DISTRACTOR = "distractor"


@dataclass(frozen=True)
class CodeUnit:
    """One function in the corpus, with everything a detector or scorer needs.

    ``behavior`` is the ground-truth label: two units are true duplicates when and
    only when they share a behavior and neither is a distractor. ``origin_uid``
    points a clone or a distractor at the original it was planted against.
    """

    uid: str
    name: str
    module: str
    source: str
    behavior: str
    role: Role
    clone_type: CloneType | None = None
    origin_uid: str | None = None

    def to_dict(self) -> dict[str, object]:
        """A JSON-ready view, with enums flattened to their string values."""
        raw = asdict(self)
        raw["role"] = self.role.value
        raw["clone_type"] = self.clone_type.value if self.clone_type else None
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CodeUnit:
        """Rebuild a unit from :meth:`to_dict` output."""
        clone_type = data.get("clone_type")
        return cls(
            uid=str(data["uid"]),
            name=str(data["name"]),
            module=str(data["module"]),
            source=str(data["source"]),
            behavior=str(data["behavior"]),
            role=Role(str(data["role"])),
            clone_type=CloneType(str(clone_type)) if clone_type else None,
            origin_uid=str(data["origin_uid"]) if data.get("origin_uid") else None,
        )

    @property
    def is_real_duplicate_candidate(self) -> bool:
        """True for originals and clones, false for distractors.

        Distractors look alike but implement a different behavior, so they are
        never a true duplicate of anything.
        """
        return self.role in (Role.ORIGINAL, Role.CLONE)
