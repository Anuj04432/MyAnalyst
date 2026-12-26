"""
In-Memory Vector & Metadata-Aware Retriever for the Agentic Data Analyst RAG Pipeline.

Ties together document chunking (`document_splitter.py`) and embeddings
(`embeddings.py`) to provide fast cosine-similarity retrieval over dataset
schemas, tabular rows, PDF pages, and business context documents.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

from langchain_core.documents import Document
import numpy as np

from agent.rag.document_splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    split_documents,
)
from agent.rag.embeddings import get_embeddings_model


class DocumentRetriever:
    """
    Lightweight cosine-similarity retriever over LangChain `Document` chunks.

    Supports:
    - Always including dataset `schema` summary documents for grounded reasoning.
    - Filtering by `doc_kind` (e.g., `"schema"`, `"row"`, `"page"`).
    - Returning scored matches `(Document, score)` for UI provenance badges.
    """

    def __init__(
        self,
        documents: Sequence[Document],
        embedder: Optional[Any] = None,
    ) -> None:
        self.documents: List[Document] = list(documents)
        self.embedder = embedder or get_embeddings_model("local")
        self._matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)

        if self.documents:
            texts = [doc.page_content or "" for doc in self.documents]
            vectors = self.embedder.embed_documents(texts)
            if vectors:
                arr = np.asarray(vectors, dtype=np.float32)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms == 0.0] = 1.0
                self._matrix = arr / norms

    @property
    def total_chunks(self) -> int:
        return len(self.documents)

    def retrieve_with_scores(
        self,
        query: str,
        k: int = 5,
        include_schema: bool = True,
        doc_kind_filter: Optional[str] = None,
        min_score: float = 0.0,
    ) -> List[Tuple[Document, float]]:
        """
        Retrieves the top-`k` most relevant chunks along with cosine similarity scores.

        When `include_schema=True`, schema summary documents are prepended once
        so LLM reasoning stays grounded in exact column names and types.
        """
        if not self.documents or self._matrix.size == 0:
            return []

        results: List[Tuple[Document, float]] = []
        seen_ids: set[int] = set()

        if include_schema and doc_kind_filter in (None, "schema"):
            for idx, doc in enumerate(self.documents):
                if str(doc.metadata.get("doc_kind", "")).lower() == "schema":
                    results.append((doc, 1.0))
                    seen_ids.add(idx)

        if k <= 0:
            return results

        q_vec_list = self.embedder.embed_query(query or "")
        q_vec = np.asarray(q_vec_list, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))

        if q_norm > 0.0 and q_vec.shape[0] == self._matrix.shape[1]:
            scores = self._matrix @ (q_vec / q_norm)
        else:
            scores = np.zeros(len(self.documents), dtype=np.float32)

        ranked_indices = np.argsort(-scores)
        added = 0
        for idx_raw in ranked_indices:
            idx = int(idx_raw)
            if idx in seen_ids:
                continue
            doc = self.documents[idx]
            if doc_kind_filter is not None:
                if str(doc.metadata.get("doc_kind", "")).lower() != doc_kind_filter.lower():
                    continue
            score = float(scores[idx])
            if score < min_score:
                continue
            results.append((doc, round(score, 4)))
            seen_ids.add(idx)
            added += 1
            if added >= k:
                break

        return results

    def retrieve(
        self,
        query: str,
        k: int = 5,
        include_schema: bool = True,
        doc_kind_filter: Optional[str] = None,
        min_score: float = 0.0,
    ) -> List[Document]:
        """Returns the top-`k` relevant `Document` chunks without similarity scores."""
        return [
            doc
            for doc, _ in self.retrieve_with_scores(
                query=query,
                k=k,
                include_schema=include_schema,
                doc_kind_filter=doc_kind_filter,
                min_score=min_score,
            )
        ]


def build_retriever(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    preserve_rows: bool = True,
    provider: str = "local",
    embedder: Optional[Any] = None,
) -> DocumentRetriever:
    """
    Splits raw LangChain `Document` objects and indexes them in a `DocumentRetriever`.
    """
    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        preserve_rows=preserve_rows,
    )
    active_embedder = embedder or get_embeddings_model(provider=provider)
    return DocumentRetriever(documents=chunks, embedder=active_embedder)


def format_retrieved_context(
    documents: Sequence[Document],
    max_chars: int = 4000,
) -> str:
    """
    Formats retrieved `Document` chunks into a compact, provenance-tagged text block
    suitable for injection into `agent/prompts.py`.
    """
    if not documents:
        return "No relevant context documents retrieved."

    sections: List[str] = []
    used = 0
    for idx, doc in enumerate(documents, start=1):
        meta = doc.metadata or {}
        source = meta.get("filename") or meta.get("source") or "unknown"
        kind = meta.get("doc_kind") or "chunk"
        header = f"[{idx}] ({kind} | {source})"
        content = (doc.page_content or "").strip()
        block = f"{header}\n{content}"
        if used + len(block) > max_chars and sections:
            remaining = max_chars - used
            if remaining > len(header) + 20:
                sections.append(block[:remaining].rstrip() + "…")
            break
        sections.append(block)
        used += len(block) + 2

    return "\n\n".join(sections)


__all__ = [
    "DocumentRetriever",
    "build_retriever",
    "format_retrieved_context",
]
