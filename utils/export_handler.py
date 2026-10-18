"""
Multi-format Data Export and Serialization Engine.

Provides in-memory DataFrame serialization (CSV, Excel, JSON, Parquet, SQLite)
for zero-disk-leak browser downloads and sandboxed workspace persistence.
"""

from datetime import datetime, timezone
import io
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd

from utils.history import (
    get_file_path,
    resolve_user_processed_dir,
    sanitize_filename,
)

# Supported export formats and their configuration contracts
SUPPORTED_EXPORT_FORMATS: Dict[str, Dict[str, str]] = {
    "csv": {
        "label": "CSV (.csv)",
        "extension": ".csv",
        "mime": "text/csv",
    },
    "excel": {
        "label": "Excel (.xlsx)",
        "extension": ".xlsx",
        "mime": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    },
    "json": {
        "label": "JSON (.json)",
        "extension": ".json",
        "mime": "application/json",
    },
    "parquet": {
        "label": "Parquet (.parquet)",
        "extension": ".parquet",
        "mime": "application/octet-stream",
    },
    "sqlite": {
        "label": "SQLite Database (.db)",
        "extension": ".db",
        "mime": "application/x-sqlite3",
    },
}

FORMAT_ALIASES: Dict[str, str] = {
    "csv": "csv",
    "excel": "excel",
    "xlsx": "excel",
    "xls": "excel",
    "json": "json",
    "parquet": "parquet",
    "sqlite": "sqlite",
    "sqlite3": "sqlite",
    "db": "sqlite",
}


def get_supported_export_formats() -> List[str]:
    """Returns list of canonical export format keys."""
    return list(SUPPORTED_EXPORT_FORMATS.keys())


def normalize_format(export_format: str) -> str:
    """
    Normalizes any format alias to canonical format key.
    
    Args:
        export_format: Format string, e.g. 'csv', 'xlsx', 'excel', 'db'.
        
    Returns:
        Canonical format key string.
        
    Raises:
        ValueError: If format is unsupported.
    """
    if not export_format or not isinstance(export_format, str):
        raise ValueError("Export format must be a non-empty string.")
    
    clean_fmt = export_format.strip().lower().lstrip(".")
    if clean_fmt not in FORMAT_ALIASES:
        supported = ", ".join(sorted(list(SUPPORTED_EXPORT_FORMATS.keys())))
        raise ValueError(
            f"Unsupported export format '{export_format}'. Supported formats: {supported}"
        )
    return FORMAT_ALIASES[clean_fmt]


def serialize_dataframe(
    df: pd.DataFrame,
    export_format: str,
    include_index: bool = False,
    table_name: str = "cleaned_data",
) -> Tuple[bytes, str, str]:
    """
    Serializes a pandas DataFrame into raw bytes in-memory.

    Args:
        df: The DataFrame to serialize.
        export_format: Target format ('csv', 'excel', 'json', 'parquet', 'sqlite').
        include_index: Whether to include the DataFrame index in output.
        table_name: Table name to use when exporting to SQLite.

    Returns:
        Tuple of (file_bytes, mime_type, file_extension).

    Raises:
        ValueError: If df is invalid or format is unsupported.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Expected a valid pandas DataFrame to serialize.")

    canonical_fmt = normalize_format(export_format)
    fmt_spec = SUPPORTED_EXPORT_FORMATS[canonical_fmt]
    mime_type = fmt_spec["mime"]
    ext = fmt_spec["extension"]

    if canonical_fmt == "csv":
        csv_str = df.to_csv(index=include_index)
        return csv_str.encode("utf-8"), mime_type, ext

    elif canonical_fmt == "excel":
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            raise ImportError("Exporting to Excel requires 'openpyxl'. Please install openpyxl.")
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            sheet = sanitize_filename(table_name or "Cleaned_Data").replace(".", "_")[:31]
            df.to_excel(writer, index=include_index, sheet_name=sheet or "Cleaned_Data")
        return buf.getvalue(), mime_type, ext

    elif canonical_fmt == "json":
        json_str = df.to_json(orient="records", indent=2, date_format="iso")
        return json_str.encode("utf-8"), mime_type, ext

    elif canonical_fmt == "parquet":
        buf = io.BytesIO()
        df.to_parquet(buf, engine="pyarrow", index=include_index)
        return buf.getvalue(), mime_type, ext

    elif canonical_fmt == "sqlite":
        # Write to temporary sqlite db safely on Windows and read back bytes
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp_path = tmp.name
        tmp.close()
        try:
            tbl = sanitize_filename(table_name or "cleaned_data").replace(".", "_")
            conn = sqlite3.connect(tmp_path)
            try:
                df.to_sql(tbl or "cleaned_data", conn, index=include_index, if_exists="replace")
                conn.commit()
            finally:
                conn.close()

            with open(tmp_path, "rb") as f:
                db_bytes = f.read()
            return db_bytes, mime_type, ext
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    raise ValueError(f"Unhandled export format '{canonical_fmt}'")


def generate_export_filename(
    original_filename: Optional[str],
    export_format: str,
    prefix: str = "cleaned",
) -> str:
    """
    Generates a standardized filename with timestamp and target extension.

    Args:
        original_filename: Source file name or base name.
        export_format: Target format key.
        prefix: Prefix tag (e.g. 'cleaned' or 'processed').

    Returns:
        Safe base filename string.
    """
    canonical_fmt = normalize_format(export_format)
    ext = SUPPORTED_EXPORT_FORMATS[canonical_fmt]["extension"]

    if original_filename:
        safe_base = Path(sanitize_filename(original_filename)).stem
    else:
        safe_base = "dataset"

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{safe_base}_{prefix}_{timestamp}{ext}"


def save_processed_dataset(
    df: pd.DataFrame,
    original_filename: Optional[str] = None,
    username: Optional[str] = None,
    export_format: str = "csv",
    include_index: bool = False,
    custom_name: Optional[str] = None,
    table_name: str = "cleaned_data",
) -> Tuple[Path, str]:
    """
    Saves a cleaned DataFrame into the user's isolated sandboxed processed directory.

    Args:
        df: Cleaned pandas DataFrame.
        original_filename: Original dataset filename.
        username: Target user name for sandboxing.
        export_format: Target format string.
        include_index: Whether to include index.
        custom_name: Optional custom filename.
        table_name: Table name for SQLite exports.

    Returns:
        Tuple of (saved_file_path, saved_filename).
    """
    canonical_fmt = normalize_format(export_format)
    ext = SUPPORTED_EXPORT_FORMATS[canonical_fmt]["extension"]

    if custom_name:
        safe_name = sanitize_filename(custom_name)
        if not safe_name.lower().endswith(ext):
            safe_name = f"{safe_name}{ext}"
    else:
        safe_name = generate_export_filename(original_filename, canonical_fmt)

    target_dir = resolve_user_processed_dir(username)
    target_path = target_dir / safe_name

    file_bytes, _, _ = serialize_dataframe(
        df=df,
        export_format=canonical_fmt,
        include_index=include_index,
        table_name=table_name,
    )

    with open(target_path, "wb") as f:
        f.write(file_bytes)

    return target_path, safe_name
