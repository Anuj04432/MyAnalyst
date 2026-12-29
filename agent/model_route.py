"""
Task-Aware Multi-Model Router & Fallback Engine for Agentic Data Analyst.

Routes requests to the right model tier based on workload complexity:
- ``small``    : Fast, low-cost models (summaries, formatting, simple Q&A)
- ``decision`` : Deterministic, low-temperature models (intent routing, tool/chart selection)
- ``heavy``    : Strong reasoning models (complex analysis, code synthesis, error self-repair)
- ``fallback`` : Reliable backup models tried automatically when primary calls fail

Zero extra mandatory SDK dependencies: uses Python stdlib HTTPS REST calls so
it works out of the box with `.env` keys (Gemini, OpenAI, Anthropic, Groq, or
explicitly configured local Ollama).

Optional `.env` overrides per tier (format: ``provider:model_name``):
- ``MODEL_SMALL=openai:gpt-4o-mini``
- ``MODEL_DECISION=gemini:gemini-2.5-flash``
- ``MODEL_HEAVY=anthropic:claude-sonnet-4-20250514``
- ``MODEL_FALLBACK=gemini:gemini-2.5-flash``
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request


# Canonical tiers
VALID_TIERS: Tuple[str, ...] = ("small", "decision", "heavy", "fallback")

# Friendly task aliases -> canonical tier
TASK_ALIASES: Dict[str, str] = {
    # Small / fast tasks
    "small": "small",
    "fast": "small",
    "light": "small",
    "summary": "small",
    "summarize": "small",
    "format": "small",
    "caption": "small",
    "simple": "small",
    # Decision / classification / routing tasks
    "decision": "decision",
    "decide": "decision",
    "route": "decision",
    "router": "decision",
    "classify": "decision",
    "intent": "decision",
    "tool_select": "decision",
    "chart_select": "decision",
    # Heavy / reasoning / coding tasks
    "heavy": "heavy",
    "big": "heavy",
    "reasoning": "heavy",
    "reason": "heavy",
    "analysis": "heavy",
    "complex": "heavy",
    "code": "heavy",
    "code_gen": "heavy",
    "code_repair": "heavy",
    "repair": "heavy",
    "debug": "heavy",
    "sql": "heavy",
    # Explicit fallback tier
    "fallback": "fallback",
    "backup": "fallback",
}

PROVIDER_ENV_KEYS: Dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
    "ollama": "OLLAMA_BASE_URL",
}

TIER_OVERRIDE_ENV: Dict[str, str] = {
    "small": "MODEL_SMALL",
    "decision": "MODEL_DECISION",
    "heavy": "MODEL_HEAVY",
    "fallback": "MODEL_FALLBACK",
}


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a single provider + model candidate."""

    provider: str
    model: str
    tier: str
    temperature: float = 0.2
    timeout: int = 30
    max_tokens: Optional[int] = None

    @property
    def env_key(self) -> str:
        return PROVIDER_ENV_KEYS.get(self.provider, "")

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass
class RouteResult:
    """Structured outcome from a routed LLM generation attempt."""

    success: bool
    text: Optional[str]
    task: str
    provider: Optional[str] = None
    model: Optional[str] = None
    tier_used: Optional[str] = None
    used_fallback: bool = False
    error: Optional[str] = None
    attempts: List[Dict[str, Any]] = field(default_factory=list)


# Ordered preference chains per tier
DEFAULT_ROUTES: Dict[str, List[ModelConfig]] = {
    "small": [
        ModelConfig(provider="gemini", model="gemini-2.5-flash-lite", tier="small", temperature=0.2, timeout=20),
        ModelConfig(provider="groq", model="llama-3.1-8b-instant", tier="small", temperature=0.2, timeout=20),
        ModelConfig(provider="openai", model="gpt-4o-mini", tier="small", temperature=0.2, timeout=20),
        ModelConfig(provider="anthropic", model="claude-3-5-haiku-latest", tier="small", temperature=0.2, timeout=20),
        ModelConfig(provider="ollama", model="llama3.2:3b", tier="small", temperature=0.2, timeout=30),
    ],
    "decision": [
        ModelConfig(provider="gemini", model="gemini-2.5-flash", tier="decision", temperature=0.0, timeout=15, max_tokens=256),
        ModelConfig(provider="openai", model="gpt-4o-mini", tier="decision", temperature=0.0, timeout=15, max_tokens=256),
        ModelConfig(provider="groq", model="llama-3.3-70b-versatile", tier="decision", temperature=0.0, timeout=15, max_tokens=256),
        ModelConfig(provider="anthropic", model="claude-3-5-haiku-latest", tier="decision", temperature=0.0, timeout=15, max_tokens=256),
        ModelConfig(provider="ollama", model="llama3.1:8b", tier="decision", temperature=0.0, timeout=25, max_tokens=256),
    ],
    "heavy": [
        ModelConfig(provider="gemini", model="gemini-2.5-pro", tier="heavy", temperature=0.1, timeout=60),
        ModelConfig(provider="openai", model="gpt-4o", tier="heavy", temperature=0.1, timeout=60),
        ModelConfig(provider="anthropic", model="claude-sonnet-4-20250514", tier="heavy", temperature=0.1, timeout=60),
        ModelConfig(provider="groq", model="llama-3.3-70b-versatile", tier="heavy", temperature=0.1, timeout=45),
        ModelConfig(provider="ollama", model="qwen2.5-coder:14b", tier="heavy", temperature=0.1, timeout=90),
    ],
    "fallback": [
        ModelConfig(provider="gemini", model="gemini-2.5-flash", tier="fallback", temperature=0.2, timeout=30),
        ModelConfig(provider="openai", model="gpt-4o-mini", tier="fallback", temperature=0.2, timeout=30),
        ModelConfig(provider="groq", model="llama-3.3-70b-versatile", tier="fallback", temperature=0.2, timeout=30),
        ModelConfig(provider="anthropic", model="claude-3-5-haiku-latest", tier="fallback", temperature=0.2, timeout=30),
        ModelConfig(provider="ollama", model="llama3.1:8b", tier="fallback", temperature=0.2, timeout=45),
    ],
}

# Patterns used for fast, zero-token task classification
_HEAVY_PATTERNS = re.compile(
    r"\b("
    r"correlat\w*|regress\w*|forecast\w*|predict\w*|model\w*|cluster\w*|"
    r"outlier\w*|anomal\w*|hypothesis|p[- ]?value|anova|t[- ]?test|chi[- ]?square|"
    r"cohort|time[- ]?series|trend|seasonality|multivariate|pca|feature\s+importance|"
    r"pivot|merge|join|group\s+by|groupby|compare|breakdown|why\b|root\s+cause|"
    r"chart|plot|visuali[sz]e|graph|heatmap|scatter|boxplot|histogram|bar\s+chart|"
    r"python|code|script|debug|traceback|error|fix\b|refactor|sql"
    r")\b",
    re.IGNORECASE,
)

_DECISION_PATTERNS = re.compile(
    r"\b("
    r"which\s+(?:chart|plot|tool|model|column|strategy|method)|"
    r"should\s+(?:i|we)\s+(?:drop|impute|cap|remove|keep|use)|"
    r"classify|route|categorize|choose\s+between|recommend\s+the\s+best|"
    r"decide|yes\s+or\s+no|true\s+or\s+false|best\s+approach"
    r")\b",
    re.IGNORECASE,
)

_SMALL_PATTERNS = re.compile(
    r"\b("
    r"summari[sz]e|summary|rename|caption|title|describe|explain\s+briefly|"
    r"list\s+columns|how\s+many\s+rows|shape|column\s+names|dtypes|preview|head|"
    r"quick\s+overview|tldr|tl;dr|rewrite|format"
    r")\b",
    re.IGNORECASE,
)


def normalize_task(task: str) -> str:
    """Maps any task alias (e.g., 'fast', 'code_repair', 'route') to a canonical tier."""
    key = (task or "heavy").strip().lower().replace("-", "_").replace(" ", "_")
    return TASK_ALIASES.get(key, "heavy")


def is_provider_configured(provider: str) -> bool:
    """Returns True if the required environment variable for `provider` is set."""
    env_key = PROVIDER_ENV_KEYS.get((provider or "").strip().lower())
    if not env_key:
        return False
    return bool((os.getenv(env_key) or "").strip())


def get_available_providers() -> List[str]:
    """Lists providers that currently have credentials/endpoints configured in env."""
    return [provider for provider in PROVIDER_ENV_KEYS if is_provider_configured(provider)]


def _parse_override(tier: str) -> Optional[ModelConfig]:
    """Parses optional `MODEL_<TIER>=provider:model` env override."""
    env_name = TIER_OVERRIDE_ENV.get(tier)
    if not env_name:
        return None
    raw = (os.getenv(env_name) or "").strip()
    if not raw or ":" not in raw:
        return None
    provider, model = raw.split(":", 1)
    provider = provider.strip().lower()
    model = model.strip()
    if provider not in PROVIDER_ENV_KEYS or not model:
        return None
    base_temp = 0.0 if tier == "decision" else (0.1 if tier == "heavy" else 0.2)
    return ModelConfig(provider=provider, model=model, tier=tier, temperature=base_temp)


def get_candidate_chain(
    task: str = "heavy",
    preferred_provider: Optional[str] = None,
    include_fallback: bool = True,
    only_configured: bool = True,
) -> List[ModelConfig]:
    """
    Builds the ordered list of candidate models for a task tier, including
    env overrides, optional preferred-provider promotion, and fallback models.
    """
    tier = normalize_task(task)
    ordered: List[ModelConfig] = []

    override = _parse_override(tier)
    if override is not None:
        ordered.append(override)

    ordered.extend(DEFAULT_ROUTES.get(tier, DEFAULT_ROUTES["heavy"]))

    if include_fallback and tier != "fallback":
        fb_override = _parse_override("fallback")
        if fb_override is not None:
            ordered.append(fb_override)
        ordered.extend(DEFAULT_ROUTES["fallback"])

    # Deduplicate while preserving order (keyed by provider + model)
    deduped: List[ModelConfig] = []
    seen: set[Tuple[str, str]] = set()
    for cfg in ordered:
        key = (cfg.provider, cfg.model)
        if key not in seen:
            seen.add(key)
            deduped.append(cfg)

    # Filter to configured providers when requested
    if only_configured:
        deduped = [cfg for cfg in deduped if is_provider_configured(cfg.provider)]

    # Promote preferred provider to the front (keeping relative order)
    if preferred_provider:
        pref = preferred_provider.strip().lower()
        preferred = [cfg for cfg in deduped if cfg.provider == pref]
        others = [cfg for cfg in deduped if cfg.provider != pref]
        deduped = preferred + others

    return deduped


def select_model(
    task: str = "heavy",
    preferred_provider: Optional[str] = None,
    include_fallback: bool = True,
) -> Optional[ModelConfig]:
    """Returns the top-priority configured `ModelConfig` for `task`, or None."""
    chain = get_candidate_chain(
        task=task,
        preferred_provider=preferred_provider,
        include_fallback=include_fallback,
        only_configured=True,
    )
    return chain[0] if chain else None


def get_route_table(only_configured: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """Returns a JSON-serializable overview of all tier routing chains."""
    table: Dict[str, List[Dict[str, Any]]] = {}
    for tier in VALID_TIERS:
        chain = get_candidate_chain(
            task=tier,
            include_fallback=False,
            only_configured=only_configured,
        )
        table[tier] = [
            {
                "provider": cfg.provider,
                "model": cfg.model,
                "configured": is_provider_configured(cfg.provider),
                "temperature": cfg.temperature,
                "timeout": cfg.timeout,
            }
            for cfg in chain
        ]
    return table


def classify_task(user_query: str) -> str:
    """
    Fast, zero-token heuristic classifier mapping a user prompt to one of:
    ``"small"``, ``"decision"``, or ``"heavy"``.
    """
    text = (user_query or "").strip()
    if not text:
        return "small"

    if _DECISION_PATTERNS.search(text):
        return "decision"

    if _HEAVY_PATTERNS.search(text):
        return "heavy"

    words = text.split()
    if _SMALL_PATTERNS.search(text) and len(words) <= 22:
        return "small"

    if len(words) <= 10 and "?" in text:
        return "small"

    if len(words) >= 28 or "\n" in text:
        return "heavy"

    return "small" if len(words) <= 12 else "heavy"


# ==============================================================================
# PROVIDER HTTP CALLERS (STDLIB ONLY)
# ==============================================================================


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: int,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_provider(
    cfg: ModelConfig,
    prompt: str,
    system_prompt: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Dispatches a single REST call to the provider defined in `cfg`."""
    provider = cfg.provider
    try:
        if provider == "gemini":
            api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
            if not api_key:
                return None, "GEMINI_API_KEY is not configured."
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{cfg.model}:generateContent?key={api_key}"
            )
            gen_cfg: Dict[str, Any] = {"temperature": cfg.temperature}
            if cfg.max_tokens is not None:
                gen_cfg["maxOutputTokens"] = cfg.max_tokens
            payload: Dict[str, Any] = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": gen_cfg,
            }
            if system_prompt:
                payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
            data = _http_post_json(
                url,
                payload,
                {"Content-Type": "application/json"},
                cfg.timeout,
            )
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts if p.get("text"))
                if text.strip():
                    return text, None
            return None, "Gemini returned an empty response."

        if provider in ("openai", "groq"):
            env_name = "OPENAI_API_KEY" if provider == "openai" else "GROQ_API_KEY"
            api_key = (os.getenv(env_name) or "").strip()
            if not api_key:
                return None, f"{env_name} is not configured."
            url = (
                "https://api.openai.com/v1/chat/completions"
                if provider == "openai"
                else "https://api.groq.com/openai/v1/chat/completions"
            )
            messages: List[Dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            payload = {
                "model": cfg.model,
                "messages": messages,
                "temperature": cfg.temperature,
            }
            if cfg.max_tokens is not None:
                payload["max_tokens"] = cfg.max_tokens
            data = _http_post_json(
                url,
                payload,
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                cfg.timeout,
            )
            choices = data.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content", "")
                if content.strip():
                    return content, None
            return None, f"{provider} returned an empty response."

        if provider == "anthropic":
            api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
            if not api_key:
                return None, "ANTHROPIC_API_KEY is not configured."
            url = "https://api.anthropic.com/v1/messages"
            payload = {
                "model": cfg.model,
                "max_tokens": cfg.max_tokens or 2048,
                "temperature": cfg.temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system_prompt:
                payload["system"] = system_prompt
            data = _http_post_json(
                url,
                payload,
                {
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                cfg.timeout,
            )
            blocks = data.get("content", [])
            text = "\n".join(
                b.get("text", "") for b in blocks if b.get("type") == "text" and b.get("text")
            )
            if text.strip():
                return text, None
            return None, "Anthropic returned an empty response."

        if provider == "ollama":
            base_url = (os.getenv("OLLAMA_BASE_URL") or "").strip().rstrip("/")
            if not base_url:
                return None, "OLLAMA_BASE_URL is not configured."
            url = f"{base_url}/api/generate"
            full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
            payload = {
                "model": cfg.model,
                "prompt": full_prompt,
                "stream": False,
                "options": {"temperature": cfg.temperature},
            }
            data = _http_post_json(
                url,
                payload,
                {"Content-Type": "application/json"},
                cfg.timeout,
            )
            text = str(data.get("response") or "")
            if text.strip():
                return text, None
            return None, "Ollama returned an empty response."

        return None, f"Unsupported provider '{provider}'."

    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:240]
        return None, f"{provider} ({cfg.model}) HTTP {exc.code}: {detail}"
    except Exception as exc:
        return None, f"{provider} ({cfg.model}) request failed: {exc}"


# ==============================================================================
# PUBLIC ROUTING EXECUTION API
# ==============================================================================


def generate_text(
    prompt: str,
    task: str = "heavy",
    system_prompt: Optional[str] = None,
    preferred_provider: Optional[str] = None,
    allow_fallback: bool = True,
    caller: Optional[Callable[[ModelConfig, str, Optional[str]], Tuple[Optional[str], Optional[str]]]] = None,
) -> RouteResult:
    """
    Executes a prompt against the best configured model for `task`, trying
    remaining tier candidates and `fallback` models automatically on failure.

    Args:
        prompt: User or constructed prompt text.
        task: Workload type or alias (e.g., 'small', 'decision', 'heavy', 'code_repair').
        system_prompt: Optional system instruction.
        preferred_provider: Optional provider name to promote first.
        allow_fallback: Whether to try backup models when the primary candidate fails.
        caller: Optional custom transport callable (for unit testing or SDK adapters).

    Returns:
        Structured `RouteResult` including text, chosen provider/model, fallback flag,
        and per-attempt diagnostic log.
    """
    tier = normalize_task(task)
    candidates = get_candidate_chain(
        task=tier,
        preferred_provider=preferred_provider,
        include_fallback=allow_fallback,
        only_configured=True,
    )

    if not candidates:
        configured = ", ".join(PROVIDER_ENV_KEYS.values())
        return RouteResult(
            success=False,
            text=None,
            task=tier,
            error=(
                f"No LLM provider configured in .env (expected one of: {configured}). "
                "Switch to Python sandbox mode to run code directly against df."
            ),
        )

    transport = caller or _call_provider
    attempts: List[Dict[str, Any]] = []

    for idx, cfg in enumerate(candidates):
        text, err = transport(cfg, prompt, system_prompt)
        if text is not None and text.strip():
            used_fallback = idx > 0 or cfg.tier == "fallback"
            attempts.append(
                {
                    "provider": cfg.provider,
                    "model": cfg.model,
                    "tier": cfg.tier,
                    "success": True,
                    "error": None,
                }
            )
            return RouteResult(
                success=True,
                text=text,
                task=tier,
                provider=cfg.provider,
                model=cfg.model,
                tier_used=cfg.tier,
                used_fallback=used_fallback,
                attempts=attempts,
            )

        attempts.append(
            {
                "provider": cfg.provider,
                "model": cfg.model,
                "tier": cfg.tier,
                "success": False,
                "error": err or "Empty response",
            }
        )
        if not allow_fallback:
            break

    last_err = attempts[-1]["error"] if attempts else "All routed models failed."
    return RouteResult(
        success=False,
        text=None,
        task=tier,
        error=f"All {len(attempts)} routed model attempt(s) failed. Last error: {last_err}",
        attempts=attempts,
    )


def decide_task_with_model(
    user_query: str,
    allow_llm: bool = True,
    preferred_provider: Optional[str] = None,
    caller: Optional[Callable[[ModelConfig, str, Optional[str]], Tuple[Optional[str], Optional[str]]]] = None,
) -> Dict[str, Any]:
    """
    Uses the `decision` tier model to classify a user query into
    ``small``, ``decision``, or ``heavy`` — falling back cleanly to the
    zero-token `classify_task()` heuristic if no LLM is configured or fails.
    """
    heuristic = classify_task(user_query)
    if not allow_llm or not (user_query or "").strip():
        return {"task": heuristic, "source": "heuristic", "provider": None, "model": None}

    if not get_available_providers():
        return {"task": heuristic, "source": "heuristic", "provider": None, "model": None}

    decision_prompt = (
        "Classify the following data analysis user request into exactly ONE word:\n"
        "- small (simple summary, column info, quick lookup, formatting)\n"
        "- decision (choosing a strategy, chart type, tool, or yes/no recommendation)\n"
        "- heavy (complex analysis, statistics, plotting, multi-step reasoning, Python/SQL code)\n\n"
        f"Request: {user_query.strip()}\n"
        "Answer with only one word: small, decision, or heavy."
    )
    res = generate_text(
        prompt=decision_prompt,
        task="decision",
        preferred_provider=preferred_provider,
        allow_fallback=True,
        caller=caller,
    )
    if not res.success or not res.text:
        return {"task": heuristic, "source": "heuristic_fallback", "provider": None, "model": None}

    token = re.findall(r"\b(small|decision|heavy)\b", res.text.lower())
    chosen = token[0] if token else heuristic
    return {
        "task": chosen,
        "source": "decision_model" if token else "heuristic_fallback",
        "provider": res.provider,
        "model": res.model,
        "used_fallback": res.used_fallback,
    }


__all__ = [
    "DEFAULT_ROUTES",
    "ModelConfig",
    "PROVIDER_ENV_KEYS",
    "RouteResult",
    "TASK_ALIASES",
    "TIER_OVERRIDE_ENV",
    "VALID_TIERS",
    "classify_task",
    "decide_task_with_model",
    "generate_text",
    "get_available_providers",
    "get_candidate_chain",
    "get_route_table",
    "is_provider_configured",
    "normalize_task",
    "select_model",
]
