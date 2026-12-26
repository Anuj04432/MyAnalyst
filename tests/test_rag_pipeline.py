"""
Unit and end-to-end tests for the RAG pipeline modules:
- agent/rag/document_splitter.py
- agent/rag/embeddings.py
- agent/rag/retriever.py
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document
import numpy as np
import pandas as pd
import pytest

from agent.rag import (
    DocumentRetriever,
    LocalTfidfEmbeddings,
    build_retriever,
    format_retrieved_context,
    get_embeddings_model,
    load_dataframe_documents,
    split_documents,
)


def test_split_documents_preserves_compact_rows_and_chunks_long_pages():
    row_doc = Document(
        page_content="product: Laptop\nsales: 1500",
        metadata={"doc_kind": "row", "filename": "sales.csv", "row": 0},
    )
    long_text = ("Revenue definition excludes refunded orders and tax. " * 40).strip()
    page_doc = Document(
        page_content=long_text,
        metadata={"doc_kind": "page", "filename": "glossary.pdf", "page": 1},
    )

    chunks = split_documents([row_doc, page_doc], chunk_size=300, chunk_overlap=50)
    row_chunks = [c for c in chunks if c.metadata["doc_kind"] == "row"]
    page_chunks = [c for c in chunks if c.metadata["doc_kind"] == "page"]

    assert len(row_chunks) == 1
    assert row_chunks[0].metadata["chunked"] is False
    assert row_chunks[0].metadata["row"] == 0

    assert len(page_chunks) > 1
    assert all(c.metadata["chunked"] is True for c in page_chunks)
    assert all(c.metadata["filename"] == "glossary.pdf" for c in page_chunks)
    assert [c.metadata["chunk_index"] for c in page_chunks] == list(range(len(page_chunks)))
    assert all(c.metadata["total_chunks"] == len(page_chunks) for c in page_chunks)


def test_split_documents_validation():
    with pytest.raises(ValueError):
        split_documents([], chunk_size=0)
    with pytest.raises(ValueError):
        split_documents([], chunk_size=100, chunk_overlap=100)


def test_local_tfidf_embeddings_cosine_ranking():
    embedder = get_embeddings_model("local")
    assert isinstance(embedder, LocalTfidfEmbeddings)

    with pytest.raises(ValueError):
        embedder.embed_query("not fitted yet")

    docs = [
        "Laptop computer sales in North America increased strongly",
        "Customer refund policy allows returns within 30 days",
        "Database schema has columns order_id and customer_id",
    ]
    mat = np.asarray(embedder.embed_documents(docs), dtype=np.float32)
    q = np.asarray(embedder.embed_query("return and refund policy"), dtype=np.float32)

    assert mat.shape[0] == 3
    scores = mat @ q
    assert int(np.argmax(scores)) == 1


def test_build_retriever_and_end_to_end_dataframe_rag():
    df = pd.DataFrame(
        {
            "product": ["Laptop", "Coffee Maker", "Standing Desk", "Keyboard"],
            "category": ["Electronics", "Appliances", "Furniture", "Electronics"],
            "revenue": [1500, 120, 650, 95],
        }
    )
    docs = load_dataframe_documents(df, source_name="orders.csv")
    policy_doc = Document(
        page_content="Enterprise SLA requires shipping electronics within 24 hours of payment.",
        metadata={"doc_kind": "page", "filename": "sla_policy.pdf"},
    )
    retriever = build_retriever(docs + [policy_doc], chunk_size=500, chunk_overlap=50)
    assert isinstance(retriever, DocumentRetriever)
    assert retriever.total_chunks >= 6

    scored = retriever.retrieve_with_scores("SLA shipping electronics", k=2, include_schema=True)
    assert scored[0][0].metadata["doc_kind"] == "schema"
    retrieved_texts = [d.page_content for d, _ in scored]
    assert any("24 hours" in t for t in retrieved_texts)

    # Filter strictly to page docs
    page_only = retriever.retrieve("electronics shipping", k=2, include_schema=False, doc_kind_filter="page")
    assert len(page_only) == 1
    assert page_only[0].metadata["filename"] == "sla_policy.pdf"

    formatted = format_retrieved_context([d for d, _ in scored], max_chars=2000)
    assert "[1] (schema | orders.csv)" in formatted
    assert "sla_policy.pdf" in formatted


def test_empty_retriever_handles_gracefully():
    retriever = build_retriever([])
    assert retriever.total_chunks == 0
    assert retriever.retrieve("anything") == []
    assert format_retrieved_context([]) == "No relevant context documents retrieved."
