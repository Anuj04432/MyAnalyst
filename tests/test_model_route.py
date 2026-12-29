"""
Unit tests for the task-aware multi-model router (agent/model_route.py).
Covers tier classification, alias normalization, env overrides, fallback chains,
decision-model routing, and graceful handling when providers fail or are missing.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from agent.model_route import (
    PROVIDER_ENV_KEYS,
    classify_task,
    decide_task_with_model,
    generate_text,
    get_available_providers,
    get_candidate_chain,
    get_route_table,
    normalize_task,
    select_model,
)


@pytest.fixture
def clean_env(monkeypatch):
    """Clears all LLM provider keys and tier overrides before each test."""
    for env_key in PROVIDER_ENV_KEYS.values():
        monkeypatch.delenv(env_key, raising=False)
    for ov in ("MODEL_SMALL", "MODEL_DECISION", "MODEL_HEAVY", "MODEL_FALLBACK"):
        monkeypatch.delenv(ov, raising=False)


def test_normalize_task_aliases():
    assert normalize_task("fast") == "small"
    assert normalize_task("summary") == "small"
    assert normalize_task("route") == "decision"
    assert normalize_task("classify") == "decision"
    assert normalize_task("code_repair") == "heavy"
    assert normalize_task("reasoning") == "heavy"
    assert normalize_task("backup") == "fallback"
    assert normalize_task("unknown_custom_task") == "heavy"


def test_classify_task_tiers():
    assert classify_task("Summarize the dataset briefly") == "small"
    assert classify_task("Which chart should I use for sales vs date?") == "decision"
    assert classify_task("Should we drop or impute missing values in age?") == "decision"
    assert classify_task("Run correlation analysis and plot a heatmap of numeric columns") == "heavy"
    assert classify_task("Fix the KeyError traceback in my python script") == "heavy"


def test_select_model_and_tier_override(clean_env, monkeypatch):
    assert get_available_providers() == []
    assert select_model("small") is None

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")

    small = select_model("small")
    decision = select_model("decision")
    heavy = select_model("heavy")
    assert small is not None and small.tier == "small"
    assert decision is not None and decision.temperature == 0.0
    assert heavy is not None and heavy.model == "gemini-2.5-pro"

    # Preferred provider promotion
    heavy_openai = select_model("heavy", preferred_provider="openai")
    assert heavy_openai is not None and heavy_openai.provider == "openai"

    # Env override takes highest priority
    monkeypatch.setenv("MODEL_HEAVY", "openai:gpt-4.1")
    heavy_override = select_model("heavy")
    assert heavy_override is not None
    assert heavy_override.provider == "openai"
    assert heavy_override.model == "gpt-4.1"


def test_generate_text_fallback_on_failure(clean_env, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")

    seen = []

    def fake_caller(cfg, prompt, system_prompt):
        seen.append((cfg.provider, cfg.model, cfg.tier))
        if cfg.provider == "gemini":
            return None, "429 rate limit exceeded"
        return "Recovered answer from OpenAI", None

    res = generate_text(
        prompt="Analyze revenue outliers",
        task="heavy",
        allow_fallback=True,
        caller=fake_caller,
    )
    assert res.success is True
    assert res.text == "Recovered answer from OpenAI"
    assert res.provider == "openai"
    assert res.used_fallback is True
    assert len(res.attempts) == 2
    assert seen[0][0] == "gemini"
    assert res.attempts[0]["success"] is False
    assert res.attempts[1]["success"] is True


def test_generate_text_no_fallback_stops_immediately(clean_env, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")

    res = generate_text(
        prompt="Quick summary",
        task="small",
        allow_fallback=False,
        caller=lambda cfg, p, s: (None, "boom"),
    )
    assert res.success is False
    assert len(res.attempts) == 1
    assert "boom" in (res.error or "")


def test_generate_text_without_configured_providers(clean_env):
    res = generate_text(prompt="hello", task="small")
    assert res.success is False
    assert "No LLM provider configured" in (res.error or "")


def test_decide_task_with_model_and_heuristic_fallback(clean_env, monkeypatch):
    # No providers configured -> heuristic
    out = decide_task_with_model("Run regression and plot residuals")
    assert out["task"] == "heavy"
    assert out["source"] == "heuristic"

    # Configured provider -> decision model overrides heuristic
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    out_llm = decide_task_with_model(
        "Tell me about revenue",
        caller=lambda cfg, p, s: ("decision", None),
    )
    assert out_llm["task"] == "decision"
    assert out_llm["source"] == "decision_model"
    assert out_llm["provider"] == "gemini"

    # Invalid output from decision model -> falls back to heuristic
    out_bad = decide_task_with_model(
        "Summarize the dataset",
        caller=lambda cfg, p, s: ("I am not sure!", None),
    )
    assert out_bad["task"] == "small"
    assert out_bad["source"] == "heuristic_fallback"


def test_route_table_contains_all_tiers(clean_env):
    table = get_route_table(only_configured=False)
    assert set(table.keys()) == {"small", "decision", "heavy", "fallback"}
    assert all(len(v) > 0 for v in table.values())
    assert len(get_candidate_chain("heavy", only_configured=True)) == 0
