"""
Unit tests for agent/prompts.py.
Verifies system prompts, dataset context formatting, prompt builders,
error-correction prompt generation, and response parsing.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import pytest

from agent.prompts import (
    FEW_SHOT_EXAMPLES,
    SYSTEM_PROMPT,
    build_analyst_prompt,
    build_error_correction_prompt,
    format_dataset_context,
    parse_agent_response,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Fixture providing a diverse DataFrame for testing prompt generation."""
    return pd.DataFrame({
        "age": [25, 30, 35, 40, np.nan],
        "salary": [50000.0, 60000.0, 75000.0, 90000.0, 110000.0],
        "department": ["IT", "HR", "IT", "Sales", "IT"],
        "is_active": [True, True, False, True, True],
        "constant_col": [1, 1, 1, 1, 1],
    })


def test_system_prompt_contract():
    """Verifies that the system prompt contains core variable and safety rules."""
    assert "df" in SYSTEM_PROMPT
    assert "result_df" in SYSTEM_PROMPT
    assert "fig" in SYSTEM_PROMPT
    assert "<thought>" in SYSTEM_PROMPT
    assert "<summary>" in SYSTEM_PROMPT
    assert "pd.read_csv" in SYSTEM_PROMPT  # Warned against


def test_few_shot_examples_structure():
    """Checks that few-shot examples have required keys and realistic code."""
    assert len(FEW_SHOT_EXAMPLES) >= 2
    for example in FEW_SHOT_EXAMPLES:
        assert "user_query" in example
        assert "thought" in example
        assert "code" in example
        assert "summary" in example
        assert "result_df" in example["code"] or "fig" in example["code"]


def test_format_dataset_context_none_and_empty():
    """Tests context formatting on None and empty DataFrames."""
    assert "No active dataset" in format_dataset_context(None)
    assert "No active dataset" in format_dataset_context(pd.DataFrame())


def test_format_dataset_context_standard(sample_df):
    """Tests that format_dataset_context captures columns, metrics, and warnings."""
    context = format_dataset_context(sample_df, max_sample_rows=3)

    assert "ACTIVE DATASET SNAPSHOT" in context
    assert "5 rows × 5 columns" in context
    assert "`age`" in context
    assert "`salary`" in context
    assert "`department`" in context
    assert "NUMERIC COLUMNS SUMMARY" in context
    assert "CATEGORICAL COLUMNS SUMMARY" in context
    assert "DATA QUALITY OBSERVATIONS" in context
    assert "is constant" in context  # constant_col flagged
    assert "Column `age` has 20.0% missing" in context or "missing" in context


def test_build_analyst_prompt(sample_df):
    """Tests the full analyst prompt assembler."""
    prompt = build_analyst_prompt(
        user_query="What is the average salary by department?",
        df=sample_df,
        conversation_history=[
            {"role": "user", "content": "Hello analyst"},
            {"role": "assistant", "content": "Ready to help!"},
        ],
    )

    assert "What is the average salary by department?" in prompt
    assert "CURRENT DATASET CONTEXT" in prompt
    assert "RECENT CONVERSATION HISTORY" in prompt
    assert "Hello analyst" in prompt
    assert "Ready to help!" in prompt
    assert "<thought>" in prompt
    assert "result_df" in prompt


def test_build_analyst_prompt_no_history():
    """Tests prompt construction when conversation history is omitted."""
    prompt = build_analyst_prompt(user_query="Summarize dataset", df=None)
    assert "Summarize dataset" in prompt
    assert "No active dataset" in prompt
    assert "RECENT CONVERSATION HISTORY" not in prompt


def test_build_error_correction_prompt(sample_df):
    """Tests the error-repair prompt generation."""
    prompt = build_error_correction_prompt(
        user_query="Plot salary against age",
        failed_code="fig = px.scatter(df, x='ages', y='salary')",
        error_traceback="KeyError: 'ages'",
        df=sample_df,
    )

    assert "KeyError: 'ages'" in prompt
    assert "fig = px.scatter(df, x='ages', y='salary')" in prompt
    assert "Plot salary against age" in prompt
    assert "REPAIR INSTRUCTIONS" in prompt
    assert "`age`" in prompt  # Shows correct column name in context


def test_parse_agent_response_complete():
    """Tests parsing a standard complete response with thought, code, and summary."""
    response = (
        "<thought>\n"
        "Need to calculate average salary.\n"
        "</thought>\n\n"
        "```python\n"
        "result_df = df.groupby('department')['salary'].mean().reset_index()\n"
        "```\n\n"
        "<summary>\n"
        "IT has the highest average salary.\n"
        "</summary>"
    )

    parsed = parse_agent_response(response)
    assert parsed["thought"] == "Need to calculate average salary."
    assert parsed["code"] == "result_df = df.groupby('department')['salary'].mean().reset_index()"
    assert parsed["summary"] == "IT has the highest average salary."
    assert parsed["raw"] == response.strip()


def test_parse_agent_response_fallback_summary():
    """Tests parsing when <summary> tag is omitted but text follows code."""
    response = (
        "<thought>Calculate max</thought>\n"
        "```python\n"
        "result = df['salary'].max()\n"
        "```\n"
        "The maximum salary observed is 110,000."
    )

    parsed = parse_agent_response(response)
    assert parsed["thought"] == "Calculate max"
    assert parsed["code"] == "result = df['salary'].max()"
    assert parsed["summary"] == "The maximum salary observed is 110,000."


def test_parse_agent_response_plain_text():
    """Tests parsing when response is pure text with no code."""
    response = "This dataset contains 5 rows representing employee information."
    parsed = parse_agent_response(response)
    assert parsed["thought"] is None
    assert parsed["code"] is None
    assert parsed["summary"] == response


def test_parse_agent_response_empty_and_none():
    """Tests parsing None or empty responses safely."""
    assert parse_agent_response("") == {"thought": None, "code": None, "summary": None, "raw": ""}
    assert parse_agent_response(None) == {"thought": None, "code": None, "summary": None, "raw": ""}
