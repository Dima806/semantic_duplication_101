"""Embedding detector: a from-scratch code embedding plus cosine nearest-neighbor.

This is the mechanism Slopo uses, built by hand so the idea is visible. Each
function is turned into a vector that describes *what it does* rather than *how it
is spelled*: behavioural flags (does it reduce an iterable to a scalar, build a
collection, filter with a condition, recurse) alongside compressed structural
counts. Similar behaviour lands near in vector space, so renamed, restructured, and
semantic clones all come close, even across the tree.

The behavioural flags are weighted above the structural counts. That is what lets a
``for`` loop and a ``sum(...)`` call read as the same thing, and it is also why
look-alikes that share a shape but not a behaviour score high. Similarity is not
equivalence: resolving that is triage's job, not the detector's.

An alternative backend (a real local sentence-transformers model) lives in
``src.embedding.local_backend`` and plugs in here unchanged.
"""

from __future__ import annotations

import ast
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from src.corpus.clone_types import CodeUnit

if TYPE_CHECKING:
    from src.embedding.local_backend import EmbeddingBackend

COUNT_FEATURES: tuple[str, ...] = (
    "n_args",
    "n_return",
    "n_for",
    "n_while",
    "n_if",
    "n_compare",
    "n_call",
    "n_assign",
    "n_augassign",
    "n_subscript",
    "n_comp",
    "n_boolop",
    "n_binop",
    "n_const",
)

ABSTRACT_FEATURES: tuple[str, ...] = (
    "iterates",
    "over_range",
    "builds_collection",
    "additive",
    "multiplicative",
    "division",
    "selective",
    "conditional",
    "membership",
    "recursion",
    "sorts",
    "arithmetic_only",
)

FEATURE_ORDER: tuple[str, ...] = COUNT_FEATURES + tuple(
    f"abs::{name}" for name in ABSTRACT_FEATURES
)

# Behaviour (what it does) is weighted above structure (how it is spelled), so a
# loop and the builtin that replaces it read alike. Comparison *direction* and
# membership *polarity* are deliberately not encoded: that blind spot is exactly
# what a look-alike distractor exploits.
WEIGHT_ABSTRACT = 3.0
WEIGHT_COUNT = 0.5

_ITER_BUILTINS = {
    "sum",
    "max",
    "min",
    "sorted",
    "set",
    "reversed",
    "any",
    "all",
    "map",
    "filter",
    "range",
    "list",
    "tuple",
}

_MUTATORS = {"append", "insert", "add", "extend"}
_COLLECTION_CALLS = {"list", "set", "dict", "sorted", "reversed", "tuple"}
_COLLECTION_NODES = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.SetComp, ast.DictComp)


def _first_function(tree: ast.AST) -> ast.FunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            return node
    return None


def _collection_vars(func: ast.FunctionDef) -> set[str]:
    """Names that hold a collection: assigned a literal or mutated in place."""
    names: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and isinstance(node.value, _COLLECTION_NODES):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _MUTATORS
            and isinstance(node.func.value, ast.Name)
        ):
            names.add(node.func.value.id)
    return names


def _returns_collection(func: ast.FunctionDef, collection_vars: set[str]) -> bool:
    for node in ast.walk(func):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        value = node.value
        if isinstance(value, _COLLECTION_NODES):
            return True
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id in _COLLECTION_CALLS
        ):
            return True
        if isinstance(value, ast.Name) and value.id in collection_vars:
            return True
    return False


def extract_features(source: str) -> dict[str, float]:
    """Turn one function's source into a named feature dict (what it does)."""
    tree = ast.parse(source)
    func = _first_function(tree)
    if func is None:
        return {}

    counts = dict.fromkeys(COUNT_FEATURES, 0.0)
    counts["n_args"] = float(len(func.args.args))
    own_name = func.name
    collection_vars = _collection_vars(func)
    called = _called_names(func)

    over_range = "range" in called
    additive = "sum" in called
    multiplicative = "prod" in called
    division = False
    selective = bool(called & {"max", "min"})
    membership = False
    conditional = False
    recursion = own_name in called
    sorts = "sorted" in called or _calls_method(func, "sort")
    has_loop = False

    for node in ast.walk(func):
        if isinstance(node, ast.Return):
            counts["n_return"] += 1
        elif isinstance(node, ast.For):
            counts["n_for"] += 1
            has_loop = True
        elif isinstance(node, ast.While):
            counts["n_while"] += 1
            has_loop = True
        elif isinstance(node, (ast.If, ast.IfExp)):
            counts["n_if"] += 1
            conditional = True
        elif isinstance(node, ast.Compare):
            counts["n_compare"] += 1
            if any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                membership = True
            if any(isinstance(op, _ORDER_OPS) for op in node.ops):
                selective = True
        elif isinstance(node, ast.Call):
            counts["n_call"] += 1
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            counts["n_assign"] += 1
        elif isinstance(node, ast.AugAssign):
            counts["n_augassign"] += 1
            additive = additive or isinstance(node.op, (ast.Add, ast.Sub))
            multiplicative = multiplicative or isinstance(node.op, ast.Mult)
            division = division or isinstance(node.op, (ast.Div, ast.FloorDiv))
        elif isinstance(node, ast.Subscript):
            counts["n_subscript"] += 1
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            counts["n_comp"] += 1
            conditional = conditional or any(gen.ifs for gen in node.generators)
        elif isinstance(node, ast.BoolOp):
            counts["n_boolop"] += 1
            conditional = True
        elif isinstance(node, ast.BinOp):
            counts["n_binop"] += 1
            additive = additive or isinstance(node.op, (ast.Add, ast.Sub))
            multiplicative = multiplicative or isinstance(node.op, ast.Mult)
            division = division or isinstance(node.op, (ast.Div, ast.FloorDiv))
        elif isinstance(node, ast.Constant):
            counts["n_const"] += 1

    builds = _returns_collection(func, collection_vars)
    iterates = has_loop or counts["n_comp"] > 0 or recursion or bool(called & _ITER_BUILTINS)
    arithmetic_only = not iterates and _returns_binop(func)

    abstract = {
        "abs::iterates": float(iterates),
        "abs::over_range": float(over_range),
        "abs::builds_collection": float(builds),
        "abs::additive": float(additive),
        "abs::multiplicative": float(multiplicative),
        "abs::division": float(division),
        "abs::selective": float(selective),
        "abs::conditional": float(conditional),
        "abs::membership": float(membership),
        "abs::recursion": float(recursion),
        "abs::sorts": float(sorts),
        "abs::arithmetic_only": float(arithmetic_only),
    }
    return {**counts, **abstract}


_ORDER_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def _called_names(func: ast.FunctionDef) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name is not None:
                names.add(name)
    return names


def _calls_method(func: ast.FunctionDef, attr: str) -> bool:
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
        for node in ast.walk(func)
    )


def _returns_binop(func: ast.FunctionDef) -> bool:
    return any(
        isinstance(node, ast.Return) and isinstance(node.value, ast.BinOp)
        for node in ast.walk(func)
    )


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


class FeatureCodeEmbedder:
    """The from-scratch code embedding: behavioural features, L2-comparable."""

    name = "feature-code-embedding"
    dimensions = len(FEATURE_ORDER)

    def encode(self, sources: list[str]) -> np.ndarray:
        """One weighted feature vector per source (counts compressed by sqrt)."""
        rows: list[list[float]] = []
        for source in sources:
            feats = extract_features(source)
            rows.append([self._component(key, feats.get(key, 0.0)) for key in FEATURE_ORDER])
        return np.asarray(rows, dtype=float)

    @staticmethod
    def _component(key: str, value: float) -> float:
        if key.startswith("abs::"):
            return WEIGHT_ABSTRACT * value
        return WEIGHT_COUNT * float(np.sqrt(value))


class EmbeddingDetector:
    """Cosine nearest-neighbor over code embeddings. Catches meaning, across the tree."""

    name = "embedding"

    def __init__(self, backend: EmbeddingBackend | None = None) -> None:
        self.backend: EmbeddingBackend = backend or FeatureCodeEmbedder()

    def embed(self, units: list[CodeUnit]) -> np.ndarray:
        """Row-normalized embedding matrix, so a dot product is a cosine."""
        vectors = np.asarray(self.backend.encode([unit.source for unit in units]), dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def score_pairs(self, units: list[CodeUnit]) -> dict[frozenset[str], float]:
        """Cosine similarity, clipped to ``[0, 1]``, for every pair."""
        vectors = self.embed(units)
        similarity = vectors @ vectors.T
        scores: dict[frozenset[str], float] = {}
        for left, right in combinations(range(len(units)), 2):
            value = float(similarity[left, right])
            value = min(1.0, max(0.0, value))
            scores[frozenset((units[left].uid, units[right].uid))] = value
        return scores
