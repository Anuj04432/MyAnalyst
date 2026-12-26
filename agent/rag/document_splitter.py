"""
Metadata-aware Document Splitter for the Agentic Data Analyst RAG Pipeline.

Chunks long unstructured documents (PDF pages, large schemas, markdown notes,
and business glossaries) using `RecursiveCharacterTextSplitter` while keeping
compact tabular row documents intact so individual records retain full context.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def create_text_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: Optional[Sequence[str]] = None,
) -> RecursiveCharacterTextSplitter:
    """
    Constructs a configured `RecursiveCharacterTextSplitter`.

    Args:
        chunk_size: Maximum character count per chunk.
        chunk_overlap: Overlapping characters between consecutive chunks.
        separators: Optional priority list of split delimiters.

    Returns:
        Configured text splitter instance.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=list(separators) if separators is not None else list(DEFAULT_SEPARATORS),
        length_function=len,
        keep_separator=True,
    )


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    preserve_rows: bool = True,
    separators: Optional[Sequence[str]] = None,
) -> List[Document]:
    """
    Splits a sequence of LangChain `Document` objects into retrieval-ready chunks.

    - Compact `doc_kind == "row"` documents are preserved intact when `preserve_rows=True`
      and their length does not exceed `chunk_size`.
    - Longer documents (`schema`, `page`, oversized rows, glossary/policy text) are
      split into overlapping chunks with `chunk_index` and `total_chunks` metadata.

    Args:
        documents: Input LangChain Documents.
        chunk_size: Maximum character length per output chunk.
        chunk_overlap: Character overlap between adjacent chunks.
        preserve_rows: Keep row records unsplit when they already fit inside `chunk_size`.
        separators: Optional custom separator hierarchy.

    Returns:
        List of chunked LangChain `Document` objects with preserved metadata.
    """
    splitter = create_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )
    if not documents:
        return []

    output: List[Document] = []
    for doc in documents:
        text = (doc.page_content or "").strip()
        if not text:
            continue

        base_meta = dict(doc.metadata or {})
        doc_kind = str(base_meta.get("doc_kind", "")).lower()

        if (preserve_rows and doc_kind == "row" and len(text) <= chunk_size) or len(text) <= chunk_size:
            meta = {
                **base_meta,
                "chunk_index": 0,
                "total_chunks": 1,
                "chunked": False,
            }
            output.append(Document(page_content=text, metadata=meta))
            continue

        chunks = splitter.split_text(text)
        total = len(chunks)
        for idx, chunk_text in enumerate(chunks):
            chunk_clean = chunk_text.strip()
            if not chunk_clean:
                continue
            meta = {
                **base_meta,
                "chunk_index": idx,
                "total_chunks": total,
                "chunked": True,
            }
            output.append(Document(page_content=chunk_clean, metadata=meta))

    return output


__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_SEPARATORS",
    "create_text_splitter",
    "split_documents",
]
