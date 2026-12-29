"""
Agent module for Autonomous AI Data Analyst.
Provides prompt construction, safe execution sandbox, and orchestration.
"""

from agent.model_route import (
    DEFAULT_ROUTES,
    ModelConfig,
    RouteResult,
    classify_task,
    decide_task_with_model,
    generate_text,
    get_available_providers,
    get_candidate_chain,
    get_route_table,
    normalize_task,
    select_model,
)
from agent.prompts import (
    FEW_SHOT_EXAMPLES,
    SYSTEM_PROMPT,
    build_analyst_prompt,
    build_error_correction_prompt,
    format_dataset_context,
    parse_agent_response,
)
from agent.tools import (
    CodeExecutionSandbox,
    ExecutionResult,
    clean_code_snippet,
    create_safe_environment,
    execute_code,
    validate_code_safety,
)

__all__ = [
    "DEFAULT_ROUTES",
    "ModelConfig",
    "RouteResult",
    "classify_task",
    "decide_task_with_model",
    "generate_text",
    "get_available_providers",
    "get_candidate_chain",
    "get_route_table",
    "normalize_task",
    "select_model",
    "SYSTEM_PROMPT",
    "FEW_SHOT_EXAMPLES",
    "format_dataset_context",
    "build_analyst_prompt",
    "build_error_correction_prompt",
    "parse_agent_response",
    "CodeExecutionSandbox",
    "ExecutionResult",
    "clean_code_snippet",
    "create_safe_environment",
    "execute_code",
    "validate_code_safety",
]
