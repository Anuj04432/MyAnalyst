"""
Agent module for Autonomous AI Data Analyst.
Provides prompt construction, safe execution sandbox, and orchestration.
"""

from agent.prompts import (
    FEW_SHOT_EXAMPLES,
    SYSTEM_PROMPT,
    build_analyst_prompt,
    build_error_correction_prompt,
    format_dataset_context,
    parse_agent_response,
)

__all__ = [
    "SYSTEM_PROMPT",
    "FEW_SHOT_EXAMPLES",
    "format_dataset_context",
    "build_analyst_prompt",
    "build_error_correction_prompt",
    "parse_agent_response",
]
