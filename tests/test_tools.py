"""
Unit tests for agent/tools.py.
Verifies safe code execution sandbox, AST safety analysis, forbidden imports/calls,
dataset immutability, timeout protection, stdout capture, and output contracts.
"""

import sys
from pathlib import Path
import time

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import pytest

from agent.tools import (
    CodeExecutionSandbox,
    ExecutionResult,
    clean_code_snippet,
    create_safe_environment,
    execute_code,
    validate_code_safety,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Fixture providing a typical analysis DataFrame."""
    return pd.DataFrame({
        "age": [25, 30, 35, 40, 45],
        "salary": [50000.0, 60000.0, 75000.0, 90000.0, 110000.0],
        "dept": ["IT", "HR", "IT", "Sales", "IT"],
        "is_active": [True, True, False, True, True],
    })


def test_clean_code_snippet_markdown_and_dedent():
    """Verifies that markdown code blocks and indentation are cleanly stripped."""
    raw = '''```python
        result_df = df[df['salary'] > 50000]
    ```'''
    cleaned = clean_code_snippet(raw)
    assert cleaned == "result_df = df[df['salary'] > 50000]"
    assert "```" not in cleaned


def test_execute_code_with_markdown_fences(sample_df):
    """Verifies execute_code executes even if code is wrapped in markdown fences."""
    fenced_code = """```python
    result_df = df[df['dept'] == 'IT']
    ```"""
    res = execute_code(fenced_code, df=sample_df)
    assert res.success
    assert res.result_df is not None
    assert len(res.result_df) == 3


def test_validate_code_safety_empty():
    """Verifies that empty or whitespace code is rejected."""
    is_safe, error = validate_code_safety("")
    assert not is_safe
    assert "empty" in error.lower()

    is_safe, error = validate_code_safety("   \n\t  ")
    assert not is_safe


def test_validate_code_safety_syntax_error():
    """Verifies that syntax errors are caught during AST parsing."""
    is_safe, error = validate_code_safety("def bad_function(:")
    assert not is_safe
    assert "SyntaxError" in error


def test_validate_code_safety_forbidden_imports():
    """Verifies that unauthorized or dangerous imports are blocked by AST inspection."""
    forbidden_snippets = [
        "import os",
        "import sys",
        "import subprocess",
        "from pathlib import Path",
        "from shutil import rmtree",
        "import socket",
        "import requests",
        "import importlib",
    ]

    for snippet in forbidden_snippets:
        is_safe, error = validate_code_safety(snippet)
        assert not is_safe, f"Expected {snippet} to be blocked"
        assert "Security Violation" in error


def test_validate_code_safety_forbidden_calls():
    """Verifies that dangerous builtins like open, eval, exec are blocked."""
    forbidden_calls = [
        "open('data.csv', 'r')",
        "eval('2 + 2')",
        "exec('a = 1')",
        "__import__('os')",
        "breakpoint()",
    ]

    for snippet in forbidden_calls:
        is_safe, error = validate_code_safety(snippet)
        assert not is_safe, f"Expected {snippet} to be blocked"
        assert "Security Violation" in error


def test_validate_code_safety_forbidden_attributes():
    """Verifies that dunder attribute accesses that could escape sandbox are blocked."""
    forbidden_attrs = [
        "x = ().__class__.__bases__[0].__subclasses__()",
        "d = df.__dict__",
        "c = func.__code__",
    ]

    for snippet in forbidden_attrs:
        is_safe, error = validate_code_safety(snippet)
        assert not is_safe, f"Expected {snippet} to be blocked"
        assert "Security Violation" in error


def test_validate_code_safety_allowed_code():
    """Verifies that valid data analysis code passes AST verification."""
    safe_code = """
import pandas as pd
import numpy as np
import plotly.express as px

agg = df.groupby('dept', as_index=False)['salary'].mean()
result_df = agg.sort_values(by='salary', ascending=False)
fig = px.bar(result_df, x='dept', y='salary')
result = float(result_df['salary'].max())
print('Summary calculated')
"""
    is_safe, error = validate_code_safety(safe_code)
    assert is_safe
    assert error is None


def test_execute_code_result_df(sample_df):
    """Verifies execution capturing a filtered DataFrame."""
    code = "result_df = df[df['salary'] >= 75000]"
    res = execute_code(code, df=sample_df)

    assert res.success
    assert res.result_df is not None
    assert len(res.result_df) == 3
    assert set(res.result_df["age"]) == {35, 40, 45}
    assert res.error is None


def test_execute_code_series_to_df(sample_df):
    """Verifies that a pd.Series assigned to result_df is converted to DataFrame."""
    code = "result_df = df.groupby('dept')['salary'].mean()"
    res = execute_code(code, df=sample_df)

    assert res.success
    assert isinstance(res.result_df, pd.DataFrame)
    assert "salary" in res.result_df.columns or "value" in res.result_df.columns
    assert len(res.result_df) == 3


def test_execute_code_plotly_figure(sample_df):
    """Verifies execution capturing a Plotly figure."""
    code = "fig = px.bar(df, x='dept', y='salary', title='Salary by Department')"
    res = execute_code(code, df=sample_df)

    assert res.success
    assert res.fig is not None
    assert isinstance(res.fig, go.Figure)
    assert res.fig.layout.title.text == "Salary by Department"


def test_execute_code_scalar_result(sample_df):
    """Verifies execution capturing a scalar answer in result."""
    code = "result = df['salary'].mean()"
    res = execute_code(code, df=sample_df)

    assert res.success
    assert res.result == pytest.approx(77000.0)


def test_execute_code_result_fallback_df(sample_df):
    """Verifies that if result_df is not set but result is a DataFrame, it gets promoted."""
    code = "result = df[['age', 'salary']].describe()"
    res = execute_code(code, df=sample_df)

    assert res.success
    assert isinstance(res.result_df, pd.DataFrame)
    assert res.result is None


def test_execute_code_stdout_capture(sample_df):
    """Verifies that stdout (print statements) is accurately captured."""
    code = (
        "print('Starting calculation...')\n"
        "total = df['salary'].sum()\n"
        "print(f'Total salary: {total}')\n"
    )
    res = execute_code(code, df=sample_df)

    assert res.success
    assert "Starting calculation..." in res.stdout
    assert "Total salary: 385000.0" in res.stdout


def test_execute_code_dataset_immutability(sample_df):
    """Verifies that mutating operations inside code do not modify caller's original DataFrame."""
    original_cols = list(sample_df.columns)
    code = (
        "df['temp_mutated_column'] = 9999\n"
        "result_df = df\n"
    )
    res = execute_code(code, df=sample_df)

    assert res.success
    assert "temp_mutated_column" not in sample_df.columns
    assert list(sample_df.columns) == original_cols


def test_execute_code_runtime_key_error(sample_df):
    """Verifies that runtime exceptions like KeyError are cleanly captured."""
    code = "res = df['non_existent_column'] + 10"
    res = execute_code(code, df=sample_df)

    assert not res.success
    assert "KeyError" in res.error
    assert res.traceback is not None
    assert "non_existent_column" in res.traceback


def test_execute_code_runtime_zero_division(sample_df):
    """Verifies that division by zero is cleanly caught."""
    code = "val = 100 / 0"
    res = execute_code(code, df=sample_df)

    assert not res.success
    assert "ZeroDivisionError" in res.error


def test_execute_code_security_blocked():
    """Verifies that execute_code halts on security violations without executing."""
    code = "import os\nos.listdir('.')"
    res = execute_code(code)

    assert not res.success
    assert "Security Violation" in res.error


def test_execute_code_timeout():
    """Verifies that code execution exceeding timeout limit returns timeout error."""
    # Use custom injected slow function to reliably test timeout without infinite CPU thread
    code = "slow_func()"
    res = execute_code(
        code=code,
        timeout=0.1,
        custom_globals={"slow_func": lambda: time.sleep(0.3)}
    )

    assert not res.success
    assert "ExecutionTimeout" in res.error
    assert "0.1 seconds" in res.error


def test_code_execution_sandbox_class(sample_df):
    """Verifies CodeExecutionSandbox class wrapper behaves identically."""
    sandbox = CodeExecutionSandbox(timeout=5.0)
    res = sandbox.execute("result = len(df)", df=sample_df)

    assert res.success
    assert res.result == 5


def test_execution_result_to_dict(sample_df):
    """Verifies to_dict serialization method."""
    code = (
        "result_df = df.head(2)\n"
        "fig = px.scatter(df, x='age', y='salary')\n"
        "print('Done')\n"
    )
    res = execute_code(code, df=sample_df)
    d = res.to_dict()

    assert d["success"] is True
    assert d["has_df"] is True
    assert d["df_shape"] == (2, 4)
    assert d["has_fig"] is True
    assert "Done" in d["stdout"]
    assert d["error"] is None
    assert "execution_time" in d
