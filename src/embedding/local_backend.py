"""The local CPU embedding model: sentence-transformers, keyless, in process.

This is the "real model" the embedding detector can swap in, and the one nb02
uses to show semantically similar functions landing near each other. It runs
locally on CPU and needs no API key: the model is downloaded once to the local
cache, and your code is embedded in process, so no code leaves the box. That is
the privacy rule the whole project keeps.

The import of sentence-transformers is deferred to first use, so importing this
module stays cheap and the from-scratch embedder remains usable with no model
present.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Turns a list of source strings into a 2-D array of vectors."""

    def encode(self, sources: list[str]) -> np.ndarray: ...


class SentenceTransformerBackend:
    """A local sentence-transformers model, loaded lazily and cached."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: object | None = None

    @property
    def name(self) -> str:
        return f"sentence-transformers:{self.model_name}"

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, sources: list[str]) -> np.ndarray:
        """Embed every source with the local model. No network call at inference."""
        model = self._load()
        vectors = model.encode(
            sources,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=float)
