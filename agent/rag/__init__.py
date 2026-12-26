"""
RAG pipeline package for Agentic Data Analyst.
Exports unified document loaders, metadata-aware chunking, offline/extensible
embeddings, and cosine-similarity retrieval helpers.
"""

from agent.rag.document_splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    create_text_splitter,
    split_documents,
)
from agent.rag.documents import (
    load_csv_documents,
    load_dataframe_documents,
    load_documents_from_source,
    load_excel_documents,
    load_pdf_documents,
    load_sql_documents,
)
from agent.rag.embeddings import (
    LocalTfidfEmbeddings,
    embed_query,
    embed_texts,
    get_embeddings_model,
)
from agent.rag.retriever import (
    DocumentRetriever,
    build_retriever,
    format_retrieved_context,
)

__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DocumentRetriever",
    "LocalTfidfEmbeddings",
    "build_retriever",
    "create_text_splitter",
    "embed_query",
    "embed_texts",
    "format_retrieved_context",
    "get_embeddings_model",
    "load_csv_documents",
    "load_dataframe_documents",
    "load_documents_from_source",
    "load_excel_documents",
    "load_pdf_documents",
    "load_sql_documents",
    "split_documents",
]
