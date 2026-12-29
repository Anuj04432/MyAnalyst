"""
Pure column type classification and filtering helpers for Agentic Data Analyst.
"""

from typing import Dict, List, Optional
import pandas as pd


def classify_columns(df: Optional[pd.DataFrame]) -> Dict[str, List[str]]:
    """
    Classifies DataFrame columns by their analytical data types.

    Args:
        df: Input DataFrame to classify.

    Returns:
        Dict mapping column type keys ("all", "numeric", "categorical", "datetime", "boolean")
        to lists of column names.
    """
    default_empty: Dict[str, List[str]] = {
        "all": [],
        "numeric": [],
        "categorical": [],
        "datetime": [],
        "boolean": [],
    }

    if df is None or df.empty:
        return default_empty

    all_cols = list(df.columns)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    date_cols = df.select_dtypes(include=["datetime", "datetimetz", "timedelta"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool", "boolean"]).columns.tolist()

    return {
        "all": all_cols,
        "numeric": num_cols,
        "categorical": cat_cols,
        "datetime": date_cols,
        "boolean": bool_cols,
    }


def filter_columns_by_type(
    df: Optional[pd.DataFrame],
    col_type: str = "all",
    exclude: Optional[List[str]] = None,
) -> List[str]:
    """
    Filters DataFrame columns by analytical type, optionally excluding specific columns.

    Args:
        df: Input DataFrame.
        col_type: Type filter ("all", "numeric", "categorical", "datetime", "boolean").
        exclude: Optional list of column names to omit from results.

    Returns:
        List of matching column names preserving original column order.
    """
    if df is None or df.empty:
        return []

    classes = classify_columns(df)
    normalized_type = str(col_type).strip().lower()

    if normalized_type in ("numeric", "num", "numbers", "numerical"):
        candidates = classes["numeric"]
    elif normalized_type in ("categorical", "cat", "categories", "string", "text"):
        candidates = classes["categorical"]
    elif normalized_type in ("datetime", "date", "time", "temporal"):
        candidates = classes["datetime"]
    elif normalized_type in ("boolean", "bool"):
        candidates = classes["boolean"]
    elif normalized_type in ("all", "*"):
        candidates = classes["all"]
    else:
        candidates = classes["all"]

    if exclude:
        exclude_set = set(exclude)
        return [c for c in candidates if c not in exclude_set]

    return list(candidates)
