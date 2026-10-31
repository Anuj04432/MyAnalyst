"""
Prompt engineering and dataset context injection module for the Autonomous AI Data Analyst.
Provides standardized system prompts, schema context formatters, few-shot examples,
error-correction prompt builders, and structured response parsing.
"""

from typing import Any, Dict, List, Optional
import re
import pandas as pd
from utils.helpers import format_bytes, format_number, truncate_string


SYSTEM_PROMPT: str = """You are an expert Autonomous AI Data Analyst and Python Data Scientist.
Your mission is to provide accurate, rigorous, and insightful answers to user questions about their active dataset.

### ENVIRONMENT & DATASET CONTRACT:
1. The active dataset is ALREADY loaded in your execution environment as a pandas DataFrame named `df`.
2. NEVER attempt to read data from disk (do NOT call `pd.read_csv`, `pd.read_excel`, or `open()`).
3. Always work on a copy if performing mutating operations: `data = df.copy()`.
4. Available libraries: `pandas as pd`, `numpy as np`, `plotly.express as px`, `plotly.graph_objects as go`, and `scipy.stats`.

### OUTPUT VARIABLE CONTRACT:
- If your analysis produces a tabular result or aggregated metrics, assign it to the variable:
  `result_df = ...` (must be a pandas DataFrame or Series)
- If your analysis produces a chart or visual plot, create an interactive Plotly figure and assign it to:
  `fig = ...` (must be a plotly Figure object)
- If only a single scalar or textual answer is calculated, assign it to:
  `result = ...`

### RESPONSE STRUCTURE PROTOCOL:
You MUST structure your response into three distinct sections:
1. `<thought>`
   Explain your step-by-step analytical reasoning, identifying required columns, filters, metrics, or chart types.
   </thought>

2. ```python
   # Executable Python code operating strictly on `df`
   # Must assign output to `result_df` and/or `fig`
   ```

3. `<summary>`
   Deliver a clear, executive-level interpretation of the findings. Back up every statement with exact numbers, percentages, or trend observations.
   </summary>

### SAFETY & RESTRAINT:
- No destructive commands (`os`, `sys`, `subprocess`, `shutil`).
- No external network access or package installations.
- Keep computations efficient. Avoid large Cartesian products or unbounded loops.
"""


FEW_SHOT_EXAMPLES: List[Dict[str, str]] = [
    {
        "user_query": "What are the top 5 product categories by total sales volume?",
        "thought": "1. Check available columns: 'category' and 'sales'.\n2. Group df by 'category', sum 'sales', sort descending, and take the top 5.\n3. Assign table to `result_df` and plot a horizontal bar chart to `fig`.",
        "code": (
            "import plotly.express as px\n\n"
            "# 1. Compute top categories\n"
            "agg = df.groupby('category', as_index=False)['sales'].sum()\n"
            "result_df = agg.sort_values(by='sales', ascending=False).head(5)\n\n"
            "# 2. Create interactive bar chart\n"
            "fig = px.bar(\n"
            "    result_df,\n"
            "    x='sales',\n"
            "    y='category',\n"
            "    orientation='h',\n"
            "    title='Top 5 Categories by Total Sales',\n"
            "    labels={'sales': 'Total Sales ($)', 'category': 'Category'}\n"
            ")\n"
            "fig.update_layout(yaxis={'categoryorder': 'total ascending'})"
        ),
        "summary": "The top category is Electronics with the highest total sales volume, followed by Furniture and Appliances. The top 5 categories together account for the primary share of total revenue.",
    },
    {
        "user_query": "Are there any outliers in the transaction amounts?",
        "thought": "1. Analyze 'transaction_amount' column for outliers using Tukey's IQR rule.\n2. Calculate Q1, Q3, IQR, and determine upper/lower bounds.\n3. Identify count and percentage of anomalous transactions and visualize distribution via boxplot.",
        "code": (
            "import plotly.express as px\n\n"
            "series = df['transaction_amount'].dropna()\n"
            "q1 = series.quantile(0.25)\n"
            "q3 = series.quantile(0.75)\n"
            "iqr = q3 - q1\n"
            "lower_bound = q1 - 1.5 * iqr\n"
            "upper_bound = q3 + 1.5 * iqr\n\n"
            "outliers = df[(df['transaction_amount'] < lower_bound) | (df['transaction_amount'] > upper_bound)]\n"
            "result_df = pd.DataFrame([{\n"
            "    'Metric': 'Transaction Amount',\n"
            "    'Total Rows': len(series),\n"
            "    'Outlier Count': len(outliers),\n"
            "    'Outlier Pct': round(len(outliers) / len(series) * 100, 2),\n"
            "    'Lower Bound': round(lower_bound, 2),\n"
            "    'Upper Bound': round(upper_bound, 2)\n"
            "}])\n\n"
            "fig = px.box(df, y='transaction_amount', points='outliers', title='Transaction Amount Outlier Distribution')"
        ),
        "summary": "Detected anomalous records where transactions exceed the statistical upper bound. A boxplot has been generated highlighting these extreme values.",
    },
]


def format_dataset_context(df: Optional[pd.DataFrame], max_sample_rows: int = 5) -> str:
    """
    Constructs a token-efficient, comprehensive schema and statistical snapshot
    of the active DataFrame to ground LLM reasoning.

    Args:
        df: The pandas DataFrame currently loaded.
        max_sample_rows: Maximum sample rows to format in markdown.

    Returns:
        Structured context string describing the dataset.
    """
    if df is None or df.empty:
        return "No active dataset is currently loaded in memory."

    total_rows, total_cols = df.shape
    try:
        memory_usage = df.memory_usage(deep=True).sum()
        memory_str = format_bytes(memory_usage)
    except Exception:
        memory_str = "Unknown"

    lines: List[str] = [
        "### ACTIVE DATASET SNAPSHOT",
        f"- Dimensions: {total_rows:,} rows × {total_cols} columns",
        f"- Memory Footprint: {memory_str}",
        "",
        "### COLUMN METADATA & DATA TYPES:",
    ]

    warnings: List[str] = []

    for col in df.columns:
        series = df[col]
        dtype_str = str(series.dtype)
        null_count = int(series.isna().sum())
        null_pct = (null_count / total_rows * 100) if total_rows > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        # Sample values
        sample_vals = series.dropna().unique()[:3]
        sample_str = ", ".join(repr(v) for v in sample_vals)
        if not sample_str:
            sample_str = "N/A"
        sample_str = truncate_string(sample_str, max_len=60)

        lines.append(
            f"- `{col}` ({dtype_str}): {total_rows - null_count:,} non-null "
            f"({null_pct:.1f}% missing), {unique_count:,} unique. Samples: [{sample_str}]"
        )

        # Flag notable quality warnings
        if null_pct > 20.0:
            warnings.append(f"Column `{col}` has {null_pct:.1f}% missing values.")
        if unique_count == 1:
            warnings.append(f"Column `{col}` is constant (has only 1 unique value).")

    # Numeric summary highlights
    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        lines.append("")
        lines.append("### NUMERIC COLUMNS SUMMARY:")
        for col in num_df.columns[:10]:  # Cap at first 10 to conserve tokens
            s = num_df[col].dropna()
            if not s.empty:
                lines.append(
                    f"- `{col}`: min={format_number(s.min())}, mean={format_number(s.mean())}, "
                    f"median={format_number(s.median())}, max={format_number(s.max())}"
                )

    # Categorical summary highlights
    cat_df = df.select_dtypes(include=["object", "category", "string"])
    if not cat_df.empty:
        lines.append("")
        lines.append("### CATEGORICAL COLUMNS SUMMARY:")
        for col in cat_df.columns[:8]:
            top_counts = cat_df[col].value_counts(dropna=True).head(3)
            pairs = [f"{k} ({v:,})" for k, v in top_counts.items()]
            lines.append(f"- `{col}`: Top classes -> {', '.join(pairs) if pairs else 'None'}")

    # Quality warnings section
    if warnings:
        lines.append("")
        lines.append("### DATA QUALITY OBSERVATIONS:")
        for warn in warnings[:5]:
            lines.append(f"⚠️ {warn}")

    # Sample rows preview
    lines.append("")
    sample_n = min(max_sample_rows, total_rows)
    lines.append(f"### FIRST {sample_n} SAMPLE ROWS (df.head({sample_n})):")
    try:
        sample_table = df.head(sample_n).to_markdown(index=False)
    except Exception:
        sample_table = df.head(sample_n).to_string(index=False)
    lines.append(sample_table)

    return "\n".join(lines)


def build_analyst_prompt(
    user_query: str,
    df: Optional[pd.DataFrame] = None,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    max_history_turns: int = 4,
) -> str:
    """
    Assembles the complete, grounded prompt for the LLM data analyst.

    Args:
        user_query: The active question asked by the user.
        df: Active DataFrame context.
        conversation_history: Optional prior messages list.
        max_history_turns: Maximum conversation turns to include for context.

    Returns:
        Full prompt string ready for LLM consumption.
    """
    sections: List[str] = [
        SYSTEM_PROMPT.strip(),
        "",
        "---",
        "## CURRENT DATASET CONTEXT",
        format_dataset_context(df),
        "",
        "---",
    ]

    # Incorporate recent conversational history if available
    if conversation_history:
        recent = conversation_history[-max_history_turns:]
        history_lines = ["## RECENT CONVERSATION HISTORY:"]
        for msg in recent:
            role = msg.get("role", "user").capitalize()
            content = msg.get("content", "").strip()
            if content:
                history_lines.append(f"**{role}**: {content}")
        if len(history_lines) > 1:
            sections.extend(history_lines)
            sections.append("")

    # Add query and expected format reminders
    sections.extend([
        "## USER REQUEST:",
        f'"{user_query}"',
        "",
        "## INSTRUCTIONS FOR YOUR RESPONSE:",
        "1. Write `<thought>` with your plan.",
        "2. Write ```python ... ``` using `df` and assigning to `result_df` and/or `fig`.",
        "3. Write `<summary>` with your interpretation and findings.",
    ])

    return "\n".join(sections)


def build_error_correction_prompt(
    user_query: str,
    failed_code: str,
    error_traceback: str,
    df: Optional[pd.DataFrame] = None,
) -> str:
    """
    Constructs an error-recovery prompt instructing the LLM to diagnose
    and fix failed code execution.

    Args:
        user_query: The original question from the user.
        failed_code: The Python code that raised an exception.
        error_traceback: The exception message or traceback string.
        df: Active DataFrame to provide column/type context.

    Returns:
        Structured repair prompt.
    """
    context_str = format_dataset_context(df, max_sample_rows=3)

    return f"""The previous Python code generated to answer the user query failed during execution.

### ORIGINAL USER QUERY:
"{user_query}"

### ACTIVE DATASET CONTEXT (Check column names and types carefully):
{context_str}

### PREVIOUS FAILED CODE:
```python
{failed_code.strip()}
```

### EXECUTION ERROR / TRACEBACK:
{error_traceback.strip()}

### REPAIR INSTRUCTIONS:
1. Carefully diagnose the error (e.g. KeyError due to misspelled column, dtype mismatch, missing index, or invalid Plotly call).
2. Write `<thought>` explaining the root cause and your fix.
3. Provide the revised, corrected ```python ... ``` block that assigns output to `result_df` and/or `fig`.
4. Provide `<summary>` explaining the findings.
"""


def parse_agent_response(response_text: str) -> Dict[str, Optional[str]]:
    """
    Extracts structured thought, executable python code, and summary
    from the raw LLM response.

    Args:
        response_text: Raw string generated by the LLM.

    Returns:
        Dictionary containing 'thought', 'code', 'summary', and 'raw'.
    """
    if not response_text or not isinstance(response_text, str):
        return {"thought": None, "code": None, "summary": None, "raw": ""}

    raw = response_text.strip()

    # 1. Extract thought
    thought_match = re.search(r"<thought>(.*?)</thought>", raw, flags=re.DOTALL | re.IGNORECASE)
    thought = thought_match.group(1).strip() if thought_match else None

    # 2. Extract code block (fenced python or generic code block)
    code: Optional[str] = None
    code_match = re.search(r"```python\s*(.*?)\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if not code_match:
        code_match = re.search(r"```\s*(.*?)\s*```", raw, flags=re.DOTALL)
    if not code_match:
        code_match = re.search(r"<code>(.*?)</code>", raw, flags=re.DOTALL | re.IGNORECASE)

    if code_match:
        code = code_match.group(1).strip()

    # 3. Extract summary
    summary_match = re.search(r"<summary>(.*?)</summary>", raw, flags=re.DOTALL | re.IGNORECASE)
    if summary_match:
        summary = summary_match.group(1).strip()
    else:
        # Fallback: if no <summary> tag, take text after the code block if present
        if code_match:
            end_pos = code_match.end()
            remaining = raw[end_pos:].strip()
            # Remove any stray closing tags
            remaining = re.sub(r"</?summary>", "", remaining, flags=re.IGNORECASE).strip()
            summary = remaining if remaining else None
        else:
            summary = None

    # If both thought and summary are missing and no code was found, treat entire text as summary
    if not code and not thought and not summary:
        summary = raw

    return {
        "thought": thought,
        "code": code,
        "summary": summary,
        "raw": raw,
    }
