"""Local, keyless embedding backends. No code leaves the box."""

from src.embedding.local_backend import EmbeddingBackend, SentenceTransformerBackend

__all__ = ["EmbeddingBackend", "SentenceTransformerBackend"]
