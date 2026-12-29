"""
Pure dataset summary KPI metric extraction helper for Agentic Data Analyst.
"""

from typing import Any, Dict, Optional
import pandas as pd
from utils.helpers import format_bytes


def extract_summary_metrics(
    df: Optional[pd.DataFrame] = None,
    audit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Extracts high-level dataset summary metrics from either an active DataFrame
    or a pre-computed audit dictionary from generate_dataset_audit().

    Returns:
        dict with rows, columns, total_cells, missing_cells, missing_pct,
        duplicates, duplicate_pct, memory.
    """
    default_return = {
        "rows": 0,
        "columns": 0,
        "total_cells": 0,
        "missing_cells": 0,
        "missing_pct": 0.0,
        "duplicates": 0,
        "duplicate_pct": 0.0,
        "memory": "0 B",
    }

    if (df is None or df.empty) and (audit is None or not audit):
        return default_return

    if audit is not None and isinstance(audit, dict):
        shape = audit.get("shape", {})
        rows = int(shape.get("rows", 0))
        columns = int(shape.get("columns", 0))
        total_cells = rows * columns

        missingness = audit.get("missingness", {})
        if isinstance(missingness, pd.DataFrame):
            if not missingness.empty and "Missing Count" in missingness.columns:
                missing_cells = int(missingness["Missing Count"].sum())
            else:
                missing_cells = 0
            missing_pct = round((missing_cells / total_cells) * 100.0, 2) if total_cells > 0 else 0.0
        elif isinstance(missingness, dict):
            missing_cells = int(missingness.get("total_missing_cells", 0))
            missing_pct = float(missingness.get("overall_missing_pct", 0.0))
        else:
            missing_cells = 0
            missing_pct = 0.0

        duplicates_info = audit.get("duplicates", {})
        if isinstance(duplicates_info, dict):
            duplicates = int(duplicates_info.get("duplicate_count", 0))
            duplicate_pct = float(duplicates_info.get("duplicate_pct", 0.0))
        else:
            duplicates = 0
            duplicate_pct = 0.0

        memory_info = audit.get("memory", {})
        if isinstance(memory_info, dict):
            memory_bytes = int(memory_info.get("bytes", 0))
            memory = str(memory_info.get("formatted", format_bytes(memory_bytes)))
        else:
            memory = "0 B"

        return {
            "rows": rows,
            "columns": columns,
            "total_cells": total_cells,
            "missing_cells": missing_cells,
            "missing_pct": missing_pct,
            "duplicates": duplicates,
            "duplicate_pct": duplicate_pct,
            "memory": memory,
        }

    if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
        rows = len(df)
        columns = len(df.columns)
        total_cells = rows * columns

        missing_cells = int(df.isna().sum().sum())
        missing_pct = round((missing_cells / total_cells) * 100.0, 2) if total_cells > 0 else 0.0

        duplicate_rows = int(df.duplicated().sum())
        duplicate_pct = round((duplicate_rows / rows) * 100.0, 2) if rows > 0 else 0.0

        memory_bytes = int(df.memory_usage(deep=True).sum())

        return {
            "rows": rows,
            "columns": columns,
            "total_cells": total_cells,
            "missing_cells": missing_cells,
            "missing_pct": missing_pct,
            "duplicates": duplicate_rows,
            "duplicate_pct": duplicate_pct,
            "memory": format_bytes(memory_bytes),
        }

    return default_return
