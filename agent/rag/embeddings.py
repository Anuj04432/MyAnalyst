"""
Embedding Provider Wrapper for the Agentic Data Analyst RAG Pipeline.

Provides a fast, zero-dependency local TF-IDF embedding model (using scikit-learn)
that works completely offline and deterministically without API keys, while also
exposing a clean `get_embeddings_model()` factory ready for external providers
(e.g., OpenAI or Gemini) when configured.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class LocalTfidfEmbeddings:
    """
    Deterministic, offline L2-normalized TF-IDF embedder.

    Produces dense float vectors suitable for cosine similarity retrieval
    (dot product of unit vectors) without external API calls or model downloads.
    """

    def __init__(
        self,
        max_features: int = 2048,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
    ) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            norm="l2",
            token_pattern=r"(?u)\b\w+\b",
        )
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, texts: Sequence[str]) -> "LocalTfidfEmbeddings":
        """Fits the TF-IDF vocabulary on a corpus of document texts."""
        cleaned = [str(t or "").strip() for t in texts]
        non_empty = [t for t in cleaned if t]
        if not non_empty:
            self._fitted = False
            return self
        self.vectorizer.fit(non_empty)
        self._fitted = True
        return self

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """
        Embeds a batch of document strings. Fits automatically on first call
        if the vectorizer has not been fitted yet.
        """
        cleaned = [str(t or "").strip() for t in texts]
        if not cleaned:
            return []
        if not self._fitted:
            self.fit(cleaned)
        if not self._fitted:
            return [[0.0] for _ in cleaned]
        matrix = self.vectorizer.transform(cleaned).toarray().astype(np.float32)
        return matrix.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embeds a single query string into the fitted TF-IDF vector space."""
        text = str(query or "").strip()
        if not self._fitted:
            raise ValueError(
                "LocalTfidfEmbeddings must be fitted via fit() or embed_documents() before embed_query()."
            )
        if not text:
            dim = len(self.vectorizer.vocabulary_)
            return [0.0] * max(1, dim)
        vec = self.vectorizer.transform([text]).toarray().astype(np.float32)[0]
        return vec.tolist()


def get_embeddings_model(
    provider: str = "auto",
    max_features: int = 2048,
) -> LocalTfidfEmbeddings:
    """
    Factory returning the configured embeddings provider.

    Currently defaults to `LocalTfidfEmbeddings` so RAG runs deterministically
    offline without extra package installs or API keys. External providers
    (`openai`, `gemini`) can be added cleanly behind this same interface.

    Args:
        provider: One of `"auto"`, `"local"`, `"openai"`, or `"gemini"`.
        max_features: Maximum vocabulary size for the local TF-IDF model.

    Returns:
        Embeddings model implementing `embed_documents()` and `embed_query()`.
    """
    normalized = (provider or "auto").strip().lower()
    if normalized == "local":
        return LocalTfidfEmbeddings(max_features=max_features)

    # Check if an external provider was explicitly requested and fall back cleanly
    # if optional SDK packages or API keys are unavailable in this environment.
    if normalized == "openai" and os.getenv("OPENAI_API_KEY"):
        try:
            from langchain_openai import OpenAIEmbeddings  # type: ignore
            return OpenAIEmbeddings()  # type: ignore[return-value]
        except Exception:
            pass
    if normalized == "gemini" and os.getenv("GEMINI_API_KEY"):
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings  # type: ignore
            return GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")  # type: ignore[return-value]
        except Exception:
            pass

    return LocalTfidfEmbeddings(max_features=max_features)


def embed_texts(
    texts: Sequence[str],
    model: Optional[LocalTfidfEmbeddings] = None,
) -> List[List[float]]:
    """Convenience helper to embed a sequence of texts."""
    embedder = model or get_embeddings_model("local")
    return embedder.embed_documents(texts)


def embed_query(
    query: str,
    model: LocalTfidfEmbeddings,
) -> List[float]:
    """Convenience helper to embed a single query with an existing embedder."""
    return model.embed_query(query)


__all__ = [
    "LocalTfidfEmbeddings",
    "embed_query",
    "embed_texts",
    "get_embeddings_model",
]
