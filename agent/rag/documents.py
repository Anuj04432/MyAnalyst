"""
Unified Document Loader for the Agentic Data Analyst RAG Pipeline.

Supports loading LangChain `Document` objects from:
1. Active in-memory Web/Workspace DataFrames (`load_dataframe_documents`)
2. CSV files via `CSVLoader` (`load_csv_documents`)
3. Excel workbooks across all sheets (`load_excel_documents`)
4. SQLite / SQLAlchemy databases via `SQLDatabaseLoader` (`load_sql_documents`)
5. PDF files via `PyPDFLoader` (`load_pdf_documents`)

`load_documents_from_source()` dispatches seamlessly between live workspace
DataFrames (including cleaned web sessions) and persisted file/database sources.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Union

from langchain_community.document_loaders import (
    CSVLoader,
    PyPDFLoader,
    SQLDatabaseLoader,
    UnstructuredExcelLoader,
)
from langchain_community.utilities import SQLDatabase
from langchain_core.documents import Document
import pandas as pd
from sqlalchemy import inspect

from agent.prompts import format_dataset_context


_SAFE_SQL_IDENT_RE = re.compile(r"^[A-Za-z0-9_ .-]+$")


def _to_sqlite_uri(path: Path) -> str:
    """Builds a cross-platform SQLAlchemy SQLite URI from a filesystem Path."""
    resolved = path.resolve()
    return f"sqlite:///{resolved.as_posix()}"


def _quote_sql_identifier(name: str) -> str:
    """Safely quotes a SQL table name for read-only SELECT queries."""
    if not name or not _SAFE_SQL_IDENT_RE.match(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _format_row_content(row_dict: Dict[str, Any]) -> str:
    """Formats a tabular row mapping into readable key-value text for retrieval."""
    lines: List[str] = []
    for col, val in row_dict.items():
        display = "N/A" if (val is None or (isinstance(val, float) and pd.isna(val))) else str(val)
        lines.append(f"{col}: {display}")
    return "\n".join(lines)


def load_dataframe_documents(
    df: Optional[pd.DataFrame],
    source_name: str = "active_dataset",
    source_path: Optional[Union[str, Path]] = None,
    max_rows: Optional[int] = 500,
    include_schema_doc: bool = True,
) -> List[Document]:
    """
    Converts an active pandas DataFrame (such as the dataset currently loaded in
    the Web UI workspace) into LangChain `Document` objects.

    Args:
        df: Active pandas DataFrame.
        source_name: Display name / filename of the loaded dataset.
        source_path: Optional backing file path or URI on disk.
        max_rows: Maximum row documents to emit (None emits all rows).
        include_schema_doc: Whether to prepend a schema/statistics summary document.

    Returns:
        List of LangChain `Document` objects with structured metadata.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []

    docs: List[Document] = []
    source_str = str(source_path) if source_path is not None else source_name

    if include_schema_doc:
        schema_text = format_dataset_context(df, max_sample_rows=5)
        docs.append(
            Document(
                page_content=schema_text,
                metadata={
                    "source": source_str,
                    "filename": source_name,
                    "source_type": "dataframe",
                    "doc_kind": "schema",
                    "rows": int(len(df)),
                    "columns": [str(c) for c in df.columns],
                },
            )
        )

    target_df = df.head(max_rows) if (max_rows is not None and max_rows > 0) else df
    if max_rows == 0:
        return docs

    col_names = [str(c) for c in target_df.columns]
    for idx, row_vals in zip(target_df.index, target_df.itertuples(index=False, name=None)):
        row_dict = dict(zip(col_names, row_vals))
        docs.append(
            Document(
                page_content=_format_row_content(row_dict),
                metadata={
                    "source": source_str,
                    "filename": source_name,
                    "source_type": "dataframe",
                    "doc_kind": "row",
                    "row": int(idx) if isinstance(idx, (int,)) else str(idx),
                },
            )
        )

    return docs


def load_csv_documents(
    file_path: Union[str, Path],
    max_rows: Optional[int] = None,
    encoding: Optional[str] = None,
) -> List[Document]:
    """
    Loads a CSV file into LangChain `Document` objects using `CSVLoader`
    with automatic encoding fallback for real-world CSV files.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    if encoding:
        loader = CSVLoader(file_path=str(path), encoding=encoding)
        docs = loader.load()
    else:
        try:
            loader = CSVLoader(file_path=str(path), autodetect_encoding=True)
            docs = loader.load()
        except Exception:
            docs = []
            last_err: Optional[Exception] = None
            for enc in ("utf-8", "cp1252", "latin-1"):
                try:
                    loader = CSVLoader(file_path=str(path), encoding=enc)
                    docs = loader.load()
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
            if last_err is not None:
                raise last_err

    for doc in docs:
        doc.metadata.setdefault("filename", path.name)
        doc.metadata["source_type"] = "csv"
        doc.metadata.setdefault("doc_kind", "row")

    if max_rows is not None and max_rows >= 0:
        return docs[:max_rows]
    return docs


def load_excel_documents(
    file_path: Union[str, Path],
    sheet_name: Optional[str] = None,
    max_rows_per_sheet: Optional[int] = None,
    use_unstructured: bool = False,
) -> List[Document]:
    """
    Loads an Excel workbook (`.xlsx` / `.xls`) into LangChain `Document` objects.

    Uses `openpyxl` / `pandas` by default so multi-sheet workbooks work cleanly
    with sheet metadata without requiring external `unstructured` binaries.
    Optionally delegates to `UnstructuredExcelLoader` when `use_unstructured=True`
    and `unstructured` is installed.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Excel file not found: {path}")

    if (
        use_unstructured
        and sheet_name is None
        and importlib.util.find_spec("unstructured") is not None
    ):
        loader = UnstructuredExcelLoader(str(path), mode="elements")
        docs = loader.load()
        for doc in docs:
            doc.metadata.setdefault("filename", path.name)
            doc.metadata["source_type"] = "excel"
        return docs[:max_rows_per_sheet] if max_rows_per_sheet is not None else docs

    excel_file = pd.ExcelFile(path)
    target_sheets = [sheet_name] if sheet_name else list(excel_file.sheet_names)

    docs: List[Document] = []
    for sheet in target_sheets:
        if sheet not in excel_file.sheet_names:
            raise ValueError(
                f"Sheet '{sheet}' not found in '{path.name}'. Available: {excel_file.sheet_names}"
            )
        sheet_df = excel_file.parse(sheet_name=sheet)
        if sheet_df.empty:
            continue

        # Sheet schema summary document
        docs.append(
            Document(
                page_content=f"Sheet: {sheet}\n{format_dataset_context(sheet_df, max_sample_rows=3)}",
                metadata={
                    "source": str(path),
                    "filename": path.name,
                    "source_type": "excel",
                    "doc_kind": "schema",
                    "sheet": sheet,
                    "rows": int(len(sheet_df)),
                },
            )
        )

        sliced = (
            sheet_df.head(max_rows_per_sheet)
            if (max_rows_per_sheet is not None and max_rows_per_sheet >= 0)
            else sheet_df
        )
        col_names = [str(c) for c in sliced.columns]
        for row_idx, row_vals in enumerate(sliced.itertuples(index=False, name=None)):
            row_dict = dict(zip(col_names, row_vals))
            docs.append(
                Document(
                    page_content=f"Sheet: {sheet}\n{_format_row_content(row_dict)}",
                    metadata={
                        "source": str(path),
                        "filename": path.name,
                        "source_type": "excel",
                        "doc_kind": "row",
                        "sheet": sheet,
                        "row": row_idx,
                    },
                )
            )

    return docs


def load_sql_documents(
    db_uri_or_path: Union[str, Path],
    table_name: Optional[str] = None,
    query: Optional[str] = None,
    max_rows_per_table: Optional[int] = 500,
    include_schema_doc: bool = True,
) -> List[Document]:
    """
    Loads table schemas and row records from a SQLite file or SQLAlchemy URI
    using `SQLDatabase` and `SQLDatabaseLoader`.
    """
    if isinstance(db_uri_or_path, Path) or "://" not in str(db_uri_or_path):
        db_path = Path(db_uri_or_path)
        if not db_path.exists() or not db_path.is_file():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")
        db_uri = _to_sqlite_uri(db_path)
        source_label = db_path.name
    else:
        db_uri = str(db_uri_or_path)
        source_label = db_uri.split("@")[-1]

    db = SQLDatabase.from_uri(db_uri)
    inspector = inspect(db._engine)
    available_tables = inspector.get_table_names()

    if not available_tables:
        return []

    target_tables = [table_name] if table_name else available_tables
    for tbl in target_tables:
        if tbl not in available_tables:
            raise ValueError(f"Table '{tbl}' not found. Available tables: {available_tables}")

    docs: List[Document] = []

    if include_schema_doc:
        schema_info = db.get_table_info(table_names=target_tables)
        docs.append(
            Document(
                page_content=schema_info,
                metadata={
                    "source": str(db_uri_or_path),
                    "filename": source_label,
                    "source_type": "sql",
                    "doc_kind": "schema",
                    "tables": target_tables,
                },
            )
        )

    if query:
        loader = SQLDatabaseLoader(
            query=query,
            db=db,
            include_rownum_into_metadata=True,
            include_query_into_metadata=True,
        )
        query_docs = loader.load()
        for doc in query_docs:
            doc.metadata.setdefault("source", str(db_uri_or_path))
            doc.metadata["filename"] = source_label
            doc.metadata["source_type"] = "sql"
            doc.metadata["doc_kind"] = "row"
        docs.extend(query_docs[:max_rows_per_table] if max_rows_per_table is not None else query_docs)
        return docs

    for tbl in target_tables:
        quoted = _quote_sql_identifier(tbl)
        limit_clause = f" LIMIT {int(max_rows_per_table)}" if (max_rows_per_table is not None and max_rows_per_table >= 0) else ""
        sql_query = f"SELECT * FROM {quoted}{limit_clause}"
        loader = SQLDatabaseLoader(
            query=sql_query,
            db=db,
            include_rownum_into_metadata=True,
        )
        tbl_docs = loader.load()
        for doc in tbl_docs:
            doc.metadata["source"] = str(db_uri_or_path)
            doc.metadata["filename"] = source_label
            doc.metadata["source_type"] = "sql"
            doc.metadata["doc_kind"] = "row"
            doc.metadata["table"] = tbl
        docs.extend(tbl_docs)

    return docs


def load_pdf_documents(file_path: Union[str, Path]) -> List[Document]:
    """Loads pages from a PDF file using `PyPDFLoader`."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    loader = PyPDFLoader(str(path))
    docs = loader.load()
    for doc in docs:
        doc.metadata.setdefault("filename", path.name)
        doc.metadata["source_type"] = "pdf"
        doc.metadata.setdefault("doc_kind", "page")
    return docs


def load_documents_from_source(
    source: Optional[Union[str, Path]] = None,
    *,
    df: Optional[pd.DataFrame] = None,
    source_name: Optional[str] = None,
    table_name: Optional[str] = None,
    sheet_name: Optional[str] = None,
    max_rows: Optional[int] = 500,
    is_modified: bool = False,
) -> List[Document]:
    """
    Master document loader connecting the Web UI's active dataset (and backing
    CSV, Excel, SQL, JSON, Parquet, Feather, or PDF source) to the RAG backend.

    When `is_modified=True` (e.g., after in-memory cleaning/imputation on the web)
    or when no file path is supplied, documents are built directly from `df` so
    retrieval reflects the live workspace state.
    """
    display_name = source_name or (Path(source).name if source is not None and "://" not in str(source) else str(source or "active_dataset"))

    # If the user cleaned/modified the dataset in memory or it has no backing path,
    # load directly from the active DataFrame.
    if df is not None and (is_modified or source is None):
        return load_dataframe_documents(
            df=df,
            source_name=display_name,
            source_path=source,
            max_rows=max_rows,
            include_schema_doc=True,
        )

    if source is None:
        return []

    source_str = str(source)
    if "://" in source_str:
        return load_sql_documents(
            source_str,
            table_name=table_name,
            max_rows_per_table=max_rows,
            include_schema_doc=True,
        )

    path = Path(source)
    ext = path.suffix.lower()

    if ext == ".csv":
        docs: List[Document] = []
        if df is not None:
            docs.extend(
                load_dataframe_documents(
                    df=df,
                    source_name=display_name,
                    source_path=path,
                    max_rows=0,
                    include_schema_doc=True,
                )
            )
        docs.extend(load_csv_documents(path, max_rows=max_rows))
        return docs

    if ext in (".xlsx", ".xls"):
        return load_excel_documents(path, sheet_name=sheet_name, max_rows_per_sheet=max_rows)

    if ext in (".db", ".sqlite", ".sqlite3"):
        return load_sql_documents(
            path,
            table_name=table_name,
            max_rows_per_table=max_rows,
            include_schema_doc=True,
        )

    if ext == ".pdf":
        return load_pdf_documents(path)

    # JSON / Parquet / Feather or other tabular formats loaded via file_handler
    if df is not None:
        return load_dataframe_documents(
            df=df,
            source_name=display_name,
            source_path=path,
            max_rows=max_rows,
            include_schema_doc=True,
        )

    raise ValueError(f"Unsupported document source format: '{ext or source_str}'")
