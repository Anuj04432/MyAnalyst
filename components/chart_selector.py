"""
Pure chart-type discovery and configuration validation helpers.
"""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from components.column_selector import classify_columns


def get_available_chart_types(df: Optional[pd.DataFrame]) -> List[str]:
    """
    Returns a list of viable chart types based on available column data types.

    Args:
        df: Input pandas DataFrame to evaluate.

    Returns:
        List of chart names that can be sensibly rendered for this dataset.
    """
    if df is None or df.empty:
        return []

    col_types = classify_columns(df)
    num_cols = col_types.get("numeric", [])
    cat_cols = col_types.get("categorical", [])
    date_cols = col_types.get("datetime", [])
    bool_cols = col_types.get("boolean", [])

    has_numeric = len(num_cols) > 0
    has_two_numeric = len(num_cols) >= 2
    has_categorical = len(cat_cols) > 0 or len(bool_cols) > 0
    has_datetime = len(date_cols) > 0

    available_charts: List[str] = []

    if has_categorical or has_numeric:
        available_charts.append("Bar Chart")
    if has_numeric and (has_datetime or len(df) > 1):
        available_charts.append("Line Chart")
    if has_two_numeric:
        available_charts.append("Scatter Plot")
    if has_numeric:
        available_charts.append("Histogram")
    if has_numeric:
        available_charts.append("Box Plot")
    if has_categorical:
        available_charts.append("Pie / Donut Chart")
    if has_two_numeric:
        available_charts.append("Correlation Heatmap")

    return available_charts


def validate_chart_config(config: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    Validates whether the chosen chart configuration has all required dimensions.

    Args:
        config: Dictionary containing chart configuration keys:
            - "chart_type": str
            - "x": Optional[str]
            - "y": Optional[str]
            - "columns": Optional[List[str]] (for heatmaps)
            - "bins": Optional[int] (for histograms)

    Returns:
        Tuple of (is_valid: bool, error_message: Optional[str]).
    """
    if not isinstance(config, dict) or not config:
        return False, "Chart configuration dictionary is empty or invalid."

    chart_type = config.get("chart_type")
    if not chart_type:
        return False, "Chart type must be specified."

    x = config.get("x")
    y = config.get("y")

    if chart_type in ("Scatter Plot", "Line Chart"):
        if not x:
            return False, f"{chart_type} requires an X-axis column."
        if not y:
            return False, f"{chart_type} requires a Y-axis column."

    elif chart_type in ("Bar Chart", "Histogram", "Pie / Donut Chart"):
        if not x:
            label = "a category" if chart_type != "Histogram" else "a numeric"
            return False, f"{chart_type} requires {label} column for the X-axis."

    elif chart_type == "Box Plot":
        if not y and not x:
            return False, "Box Plot requires at least one numeric column."

    elif chart_type == "Correlation Heatmap":
        columns = config.get("columns", [])
        if not columns or len(columns) < 2:
            return False, "Correlation Heatmap requires at least 2 numeric columns."

    if chart_type == "Histogram" and "bins" in config:
        bins = config.get("bins")
        if bins is not None and (not isinstance(bins, int) or bins <= 0):
            return False, "Histogram bins must be a positive integer."

    return True, None
