"""
Unit and integration tests for agent/rag/documents.py and its Web UI bridge
(/api/rag/documents & get_workspace_documents in web_app.py).
"""

import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest

from agent.rag.documents import (
    load_csv_documents,
    load_dataframe_documents,
    load_documents_from_source,
    load_excel_documents,
    load_sql_documents,
)
from tests.test_web_app import _asgi_call, _extract_ws_cookie
import web_app


@pytest.fixture(autouse=True)
def clear_workspaces():
    web_app._WORKSPACES.clear()
    yield
    web_app._WORKSPACES.clear()


def test_load_csv_documents(tmp_path):
    csv_path = tmp_path / "sales.csv"
    csv_path.write_text("product,sales\nLaptop,1200\nMouse,25\n", encoding="utf-8")

    docs = load_csv_documents(csv_path)
    assert len(docs) == 2
    assert "Laptop" in docs[0].page_content
    assert docs[0].metadata["source_type"] == "csv"
    assert docs[0].metadata["filename"] == "sales.csv"


def test_load_excel_documents_multi_sheet(tmp_path):
    xlsx_path = tmp_path / "workbook.xlsx"
    df1 = pd.DataFrame({"city": ["Delhi", "Mumbai"], "orders": [10, 20]})
    df2 = pd.DataFrame({"item": ["Pen"], "price": [5]})
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df1.to_excel(writer, sheet_name="Orders", index=False)
        df2.to_excel(writer, sheet_name="Catalog", index=False)

    docs = load_excel_documents(xlsx_path)
    sheets = {d.metadata.get("sheet") for d in docs}
    assert sheets == {"Orders", "Catalog"}
    assert any(d.metadata.get("doc_kind") == "schema" for d in docs)
    assert any("Delhi" in d.page_content for d in docs)


def test_load_sql_documents_from_sqlite(tmp_path):
    db_path = tmp_path / "metrics.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, plan TEXT)")
    conn.execute("INSERT INTO users (name, plan) VALUES ('Alice', 'Pro'), ('Bob', 'Free')")
    conn.commit()
    conn.close()

    docs = load_sql_documents(db_path, table_name="users")
    assert len(docs) == 3  # 1 schema doc + 2 row docs
    assert docs[0].metadata["doc_kind"] == "schema"
    assert "CREATE TABLE" in docs[0].page_content
    row_text = "\n".join(d.page_content for d in docs[1:])
    assert "Alice" in row_text and "Bob" in row_text


def test_load_dataframe_documents_and_modified_dispatch(tmp_path):
    csv_path = tmp_path / "raw.csv"
    csv_path.write_text("name,score\nA,10\n", encoding="utf-8")

    cleaned_df = pd.DataFrame({"name": ["CleanedRow"], "score": [99]})
    docs = load_documents_from_source(
        source=csv_path,
        df=cleaned_df,
        source_name="raw.csv",
        is_modified=True,
    )
    assert docs[0].metadata["doc_kind"] == "schema"
    assert any("CleanedRow" in d.page_content for d in docs[1:])
    assert not any("A" == d.page_content for d in docs)


def test_web_loaded_dataset_becomes_rag_document_loader(tmp_path, monkeypatch):
    """Uploading or selecting a dataset on the web exposes its RAG Documents via /api/rag/documents."""
    import utils.history as hist_mod
    monkeypatch.setattr(hist_mod, "UPLOAD_DIR", tmp_path)

    # 1. Load a CSV via web upload
    csv_content = b"product,region,revenue\nLaptop,West,1500\nKeyboard,East,\n"
    boundary = "----RagWebBoundary"
    multipart_body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="web_sales.csv"\r\n'
        "Content-Type: text/csv\r\n\r\n"
    ).encode("utf-8") + csv_content + f"\r\n--{boundary}--\r\n".encode("utf-8")

    status, headers, _ = _asgi_call(
        "POST",
        "/api/datasets/upload",
        raw_body=multipart_body,
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
    )
    assert status == 200
    cookies = _extract_ws_cookie(headers)

    # 2. Query /api/rag/documents directly — uses backing CSVLoader + schema doc
    status, _, rag_body = _asgi_call("GET", "/api/rag/documents", cookies=cookies)
    assert status == 200
    rag_data = json.loads(rag_body)
    assert rag_data["filename"] == "web_sales.csv"
    assert rag_data["is_modified"] is False
    assert rag_data["schema_documents"] == 1
    assert rag_data["row_documents"] == 2
    assert rag_data["total_documents"] == 3

    # 3. Clean missing value in Web UI -> loader automatically switches to live modified DataFrame
    status, _, _ = _asgi_call(
        "POST",
        "/api/eda/clean/impute",
        json_body={"scope": "auto"},
        cookies=cookies,
    )
    assert status == 200

    status, _, rag_body_clean = _asgi_call("GET", "/api/rag/documents", cookies=cookies)
    assert status == 200
    rag_clean = json.loads(rag_body_clean)
    assert rag_clean["is_modified"] is True
    assert rag_clean["total_documents"] == 3
    joined = "\n".join(d["page_content"] for d in rag_clean["sample_documents"])
    assert "1500" in joined
