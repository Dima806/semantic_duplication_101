"""Plant a Python corpus whose duplicate relationships are known by construction.

For each of ten base behaviours we plant an original plus one clone of every type:

* Type-1 exact: a verbatim copy (derived here by adding comments and spacing).
* Type-2 renamed: the same code with every identifier renamed.
* Type-3 restructured: the same algorithm with a different shape.
* Type-4 semantic: the same behaviour written a genuinely different way.

We also plant look-alike *distractors*: functions that share the shape of a base
but compute something else (max versus min, sum versus product). They are the
planted trap for "similarity is not equivalence".

Two units are true duplicates exactly when they share a behaviour and neither is a
distractor. The variants of one behaviour are scattered across different packages,
so a detector that only compares neighbours would miss them.

Run ``python -m src.corpus.generate`` to write the corpus to ``data/``.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from src.config import Settings, load_settings
from src.corpus.clone_types import CloneType, CodeUnit, Role

PACKAGES: tuple[str, ...] = (
    "services/ingest",
    "services/reporting",
    "lib/metrics",
    "lib/text",
    "jobs/nightly",
)


@dataclass(frozen=True)
class Variant:
    """One concrete spelling of a behaviour: a function name and its source."""

    func_name: str
    source: str


@dataclass(frozen=True)
class BehaviorSpec:
    """A base behaviour and its renamed, restructured, and semantic rewrites."""

    key: str
    original: Variant
    renamed: Variant
    restructured: Variant
    semantic: Variant
    sample_inputs: tuple[tuple[object, ...], ...]


@dataclass(frozen=True)
class DistractorSpec:
    """A look-alike that shares shape with ``mimics`` but behaves differently."""

    key: str
    variant: Variant
    mimics: str


def _fn(func_name: str, source: str) -> Variant:
    return Variant(func_name=func_name, source=source.strip("\n") + "\n")


BEHAVIORS: tuple[BehaviorSpec, ...] = (
    BehaviorSpec(
        key="sum_list",
        original=_fn(
            "sum_list",
            """
def sum_list(numbers):
    total = 0
    for value in numbers:
        total += value
    return total
""",
        ),
        renamed=_fn(
            "accumulate",
            """
def accumulate(seq):
    running = 0
    for item in seq:
        running += item
    return running
""",
        ),
        restructured=_fn(
            "total_by_index",
            """
def total_by_index(numbers):
    total = 0
    index = 0
    while index < len(numbers):
        total = total + numbers[index]
        index += 1
    return total
""",
        ),
        semantic=_fn(
            "add_up",
            """
def add_up(numbers):
    return sum(numbers)
""",
        ),
        sample_inputs=(([1, 2, 3],), ([],), ([5, -2, 7, 0],), ([10],)),
    ),
    BehaviorSpec(
        key="max_value",
        original=_fn(
            "max_value",
            """
def max_value(numbers):
    best = numbers[0]
    for value in numbers[1:]:
        if value > best:
            best = value
    return best
""",
        ),
        renamed=_fn(
            "largest",
            """
def largest(items):
    top = items[0]
    for element in items[1:]:
        if element > top:
            top = element
    return top
""",
        ),
        restructured=_fn(
            "running_max",
            """
def running_max(numbers):
    best = numbers[0]
    for index in range(1, len(numbers)):
        candidate = numbers[index]
        if best < candidate:
            best = candidate
    return best
""",
        ),
        semantic=_fn(
            "peak",
            """
def peak(numbers):
    return max(numbers)
""",
        ),
        sample_inputs=(([3, 1, 2],), ([5],), ([-1, -5, -3],), ([2, 2, 9, 4],)),
    ),
    BehaviorSpec(
        key="count_positives",
        original=_fn(
            "count_positives",
            """
def count_positives(numbers):
    count = 0
    for value in numbers:
        if value > 0:
            count += 1
    return count
""",
        ),
        renamed=_fn(
            "tally_positive",
            """
def tally_positive(values):
    hits = 0
    for item in values:
        if item > 0:
            hits += 1
    return hits
""",
        ),
        restructured=_fn(
            "count_positive_values",
            """
def count_positive_values(numbers):
    count = 0
    for index in range(len(numbers)):
        if numbers[index] > 0:
            count += 1
    return count
""",
        ),
        semantic=_fn(
            "number_above_zero",
            """
def number_above_zero(numbers):
    return sum(1 for value in numbers if value > 0)
""",
        ),
        sample_inputs=(([1, -2, 3],), ([],), ([-1, -2],), ([0, 0, 5],)),
    ),
    BehaviorSpec(
        key="reverse_list",
        original=_fn(
            "reverse_list",
            """
def reverse_list(items):
    result = []
    for item in items:
        result.insert(0, item)
    return result
""",
        ),
        renamed=_fn(
            "flip",
            """
def flip(seq):
    output = []
    for element in seq:
        output.insert(0, element)
    return output
""",
        ),
        restructured=_fn(
            "reverse_by_index",
            """
def reverse_by_index(items):
    output = []
    for index in range(len(items) - 1, -1, -1):
        output.append(items[index])
    return output
""",
        ),
        semantic=_fn(
            "reversed_items",
            """
def reversed_items(items):
    return list(reversed(items))
""",
        ),
        sample_inputs=(([1, 2, 3],), ([],), (["a", "b"],), ([7],)),
    ),
    BehaviorSpec(
        key="mean_value",
        original=_fn(
            "mean_value",
            """
def mean_value(numbers):
    total = 0
    for value in numbers:
        total += value
    return total / len(numbers)
""",
        ),
        renamed=_fn(
            "average",
            """
def average(samples):
    running = 0
    for sample in samples:
        running += sample
    return running / len(samples)
""",
        ),
        restructured=_fn(
            "mean_via_count",
            """
def mean_via_count(numbers):
    total = 0
    count = 0
    for value in numbers:
        total += value
        count += 1
    return total / count
""",
        ),
        semantic=_fn(
            "arithmetic_mean",
            """
def arithmetic_mean(numbers):
    return sum(numbers) / len(numbers)
""",
        ),
        sample_inputs=(([2, 4],), ([10],), ([1, 2, 3, 4],), ([5, 5, 5],)),
    ),
    BehaviorSpec(
        key="factorial",
        original=_fn(
            "factorial",
            """
def factorial(n):
    result = 1
    for multiplier in range(2, n + 1):
        result *= multiplier
    return result
""",
        ),
        renamed=_fn(
            "fact",
            """
def fact(k):
    product = 1
    for factor in range(2, k + 1):
        product *= factor
    return product
""",
        ),
        restructured=_fn(
            "factorial_while",
            """
def factorial_while(n):
    result = 1
    current = n
    while current > 1:
        result *= current
        current -= 1
    return result
""",
        ),
        semantic=_fn(
            "factorial_recursive",
            """
def factorial_recursive(n):
    if n <= 1:
        return 1
    return n * factorial_recursive(n - 1)
""",
        ),
        sample_inputs=((0,), (1,), (4,), (6,)),
    ),
    BehaviorSpec(
        key="unique_sorted",
        original=_fn(
            "unique_sorted",
            """
def unique_sorted(items):
    seen = []
    for item in items:
        if item not in seen:
            seen.append(item)
    seen.sort()
    return seen
""",
        ),
        renamed=_fn(
            "distinct_sorted",
            """
def distinct_sorted(values):
    collected = []
    for value in values:
        if value not in collected:
            collected.append(value)
    collected.sort()
    return collected
""",
        ),
        restructured=_fn(
            "sorted_unique",
            """
def sorted_unique(items):
    ordered = sorted(items)
    result = []
    for item in ordered:
        if not result or result[-1] != item:
            result.append(item)
    return result
""",
        ),
        semantic=_fn(
            "unique_values",
            """
def unique_values(items):
    return sorted(set(items))
""",
        ),
        sample_inputs=(([3, 1, 2, 1],), ([],), ([5, 5, 5],), ([2, 1, 3, 2, 1],)),
    ),
    BehaviorSpec(
        key="celsius_to_f",
        original=_fn(
            "celsius_to_f",
            """
def celsius_to_f(celsius):
    return celsius * 9 / 5 + 32
""",
        ),
        renamed=_fn(
            "c_to_fahrenheit",
            """
def c_to_fahrenheit(temp):
    return temp * 9 / 5 + 32
""",
        ),
        restructured=_fn(
            "celsius_fahrenheit",
            """
def celsius_fahrenheit(celsius):
    scaled = celsius * 9
    divided = scaled / 5
    return divided + 32
""",
        ),
        semantic=_fn(
            "to_fahrenheit",
            """
def to_fahrenheit(celsius):
    return 32 + 1.8 * celsius
""",
        ),
        sample_inputs=((0,), (100,), (-40,), (37,)),
    ),
    BehaviorSpec(
        key="count_vowels",
        original=_fn(
            "count_vowels",
            """
def count_vowels(text):
    count = 0
    for char in text:
        if char in "aeiou":
            count += 1
    return count
""",
        ),
        renamed=_fn(
            "vowel_count",
            """
def vowel_count(word):
    total = 0
    for letter in word:
        if letter in "aeiou":
            total += 1
    return total
""",
        ),
        restructured=_fn(
            "count_vowel_chars",
            """
def count_vowel_chars(text):
    count = 0
    for position in range(len(text)):
        if text[position] in "aeiou":
            count += 1
    return count
""",
        ),
        semantic=_fn(
            "number_of_vowels",
            """
def number_of_vowels(text):
    return sum(1 for char in text if char in set("aeiou"))
""",
        ),
        sample_inputs=(("hello",), ("",), ("xyz",), ("aeiou",)),
    ),
    BehaviorSpec(
        key="fibonacci",
        original=_fn(
            "fib",
            """
def fib(n):
    a = 0
    b = 1
    for _ in range(n):
        a, b = b, a + b
    return a
""",
        ),
        renamed=_fn(
            "fibonacci",
            """
def fibonacci(count):
    first = 0
    second = 1
    for _ in range(count):
        first, second = second, first + second
    return first
""",
        ),
        restructured=_fn(
            "fib_iter",
            """
def fib_iter(n):
    previous = 0
    current = 1
    for _ in range(n):
        nxt = previous + current
        previous = current
        current = nxt
    return previous
""",
        ),
        semantic=_fn(
            "fib_recursive",
            """
def fib_recursive(n):
    if n < 2:
        return n
    return fib_recursive(n - 1) + fib_recursive(n - 2)
""",
        ),
        sample_inputs=((0,), (1,), (7,), (10,)),
    ),
)


DISTRACTORS: tuple[DistractorSpec, ...] = (
    DistractorSpec(
        # Same shape as max_value, but the comparison points the other way. The
        # embedding does not encode comparison direction, so it reads as a copy.
        key="min_value",
        mimics="max_value",
        variant=_fn(
            "smallest",
            """
def smallest(numbers):
    best = numbers[0]
    for value in numbers[1:]:
        if value < best:
            best = value
    return best
""",
        ),
    ),
    DistractorSpec(
        # The comparison flips from > 0 to < 0: a one-token behavioural change.
        key="count_negatives",
        mimics="count_positives",
        variant=_fn(
            "count_below_zero",
            """
def count_below_zero(numbers):
    count = 0
    for value in numbers:
        if value < 0:
            count += 1
    return count
""",
        ),
    ),
    DistractorSpec(
        # Membership polarity flips from `in` to `not in`: counts the opposite set.
        key="count_non_vowels",
        mimics="count_vowels",
        variant=_fn(
            "count_non_vowels",
            """
def count_non_vowels(text):
    count = 0
    for char in text:
        if char not in "aeiou":
            count += 1
    return count
""",
        ),
    ),
    DistractorSpec(
        # Builds a list in a loop like reverse_list, but keeps the order: a copy,
        # not a reversal. Same shape, different result.
        key="copy_list",
        mimics="reverse_list",
        variant=_fn(
            "copy_items",
            """
def copy_items(items):
    output = []
    for item in items:
        output.append(item)
    return output
""",
        ),
    ),
    DistractorSpec(
        # Accumulates like sum_list, but over absolute values: diverges on negatives.
        key="sum_absolute",
        mimics="sum_list",
        variant=_fn(
            "sum_absolute",
            """
def sum_absolute(numbers):
    total = 0
    for value in numbers:
        total += abs(value)
    return total
""",
        ),
    ),
)


def sample_inputs() -> dict[str, tuple[tuple[object, ...], ...]]:
    """Behaviour key to the argument tuples triage probes equivalence with."""
    probes = {spec.key: spec.sample_inputs for spec in BEHAVIORS}
    for distractor in DISTRACTORS:
        probes[distractor.key] = probes[distractor.mimics]
    return probes


def _derive_exact(source: str) -> str:
    """A Type-1 copy: the same code with comments and spacing added."""
    body = source.strip("\n")
    return (
        "# A Type-1 clone: a verbatim copy, differing only in comments and spacing.\n"
        f"{body}\n"
        "# (end of the copied block)\n"
    )


def generate_corpus(settings: Settings | None = None) -> list[CodeUnit]:
    """Build the full list of planted code units, deterministically from the seed."""
    settings = settings or load_settings()
    rng = random.Random(settings.seed)
    units: list[CodeUnit] = []

    for spec in BEHAVIORS:
        placements = list(PACKAGES)
        rng.shuffle(placements)
        plan = (
            (Role.ORIGINAL, None, spec.original),
            (
                Role.CLONE,
                CloneType.EXACT,
                Variant(spec.original.func_name, _derive_exact(spec.original.source)),
            ),
            (Role.CLONE, CloneType.RENAMED, spec.renamed),
            (Role.CLONE, CloneType.RESTRUCTURED, spec.restructured),
            (Role.CLONE, CloneType.SEMANTIC, spec.semantic),
        )
        origin_uid = f"{spec.key}::original"
        for position, (role, clone_type, variant) in enumerate(plan):
            suffix = "original" if clone_type is None else clone_type.short
            package = placements[position % len(placements)]
            units.append(
                CodeUnit(
                    uid=f"{spec.key}::{suffix}",
                    name=variant.func_name,
                    module=f"{package}/{variant.func_name}.py",
                    source=variant.source,
                    behavior=spec.key,
                    role=role,
                    clone_type=clone_type,
                    origin_uid=None if role is Role.ORIGINAL else origin_uid,
                )
            )

    for distractor in DISTRACTORS:
        package = rng.choice(PACKAGES)
        units.append(
            CodeUnit(
                uid=f"{distractor.key}::distractor",
                name=distractor.variant.func_name,
                module=f"{package}/{distractor.variant.func_name}.py",
                source=distractor.variant.source,
                behavior=distractor.key,
                role=Role.DISTRACTOR,
                clone_type=None,
                origin_uid=f"{distractor.mimics}::original",
            )
        )

    units.sort(key=lambda unit: unit.uid)
    return units


def save_corpus(units: list[CodeUnit], settings: Settings | None = None) -> Path:
    """Write the corpus and the input probes to ``data/`` as JSON. Returns the dir."""
    settings = settings or load_settings()
    data_dir = settings.as_absolute(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = data_dir / "corpus.json"
    corpus_path.write_text(
        json.dumps([unit.to_dict() for unit in units], indent=2) + "\n",
        encoding="utf-8",
    )
    probes_path = data_dir / "sample_inputs.json"
    probes_path.write_text(
        json.dumps({key: list(values) for key, values in sample_inputs().items()}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return data_dir


def load_corpus(settings: Settings | None = None) -> list[CodeUnit]:
    """Read a corpus written by :func:`save_corpus`, or generate it if absent."""
    settings = settings or load_settings()
    corpus_path = settings.as_absolute(settings.data_dir) / "corpus.json"
    if not corpus_path.exists():
        return generate_corpus(settings)
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    return [CodeUnit.from_dict(item) for item in raw]


def main() -> None:
    """Generate and save the corpus, then print a short summary."""
    settings = load_settings()
    units = generate_corpus(settings)
    data_dir = save_corpus(units, settings)

    originals = sum(1 for unit in units if unit.role is Role.ORIGINAL)
    clones = sum(1 for unit in units if unit.role is Role.CLONE)
    distractors = sum(1 for unit in units if unit.role is Role.DISTRACTOR)
    print(f"Wrote {len(units)} units to {data_dir}")
    print(f"  originals={originals}  clones={clones}  distractors={distractors}")
    print(f"  behaviours={len(BEHAVIORS)}  packages={len(PACKAGES)}")


if __name__ == "__main__":
    main()
