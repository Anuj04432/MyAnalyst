"""
Safe Code Execution Sandbox for the Autonomous AI Data Analyst.
Provides static AST security verification, sandboxed namespace creation,
stdout capture, execution timeout protection, and standardized variable capture.
"""

from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass
import ast
import contextlib
import io
import time
import threading
import traceback

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import scipy
from scipy import stats
import datetime
import math
import json
import re
import textwrap


def clean_code_snippet(code: str) -> str:
    """
    Cleans and normalizes code by dedenting common leading whitespace
    and stripping Markdown code fences (e.g. ```python ... ```) if present.
    """
    if not code or not isinstance(code, str) or not code.strip():
        return ""

    cleaned = code.strip()

    # Strip markdown code blocks if present
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    return textwrap.dedent(cleaned).strip()


# Modules strictly forbidden from import
FORBIDDEN_MODULES: Set[str] = {
    "os", "sys", "subprocess", "shutil", "socket", "requests",
    "urllib", "pathlib", "builtins", "__builtin__", "importlib",
    "pickle", "ctypes", "inspect", "posix", "nt", "winreg",
    "pty", "commands", "ptyprocess", "multiprocessing", "threading",
    "signal", "tempfile", "webbrowser", "http", "ftplib", "smtplib",
    "xmlrpc", "asyncio", "platform", "resource", "code", "codeop",
    "venv", "pip", "site", "gc"
}

# Modules explicitly allowed for analysis & plotting
ALLOWED_MODULES: Set[str] = {
    "pandas", "pd",
    "numpy", "np",
    "plotly", "px", "go",
    "scipy", "stats",
    "datetime", "date", "timedelta",
    "math", "json", "re",
    "collections", "itertools", "statistics"
}

# Builtin function / callable names forbidden in code
FORBIDDEN_CALLS: Set[str] = {
    "open", "eval", "exec", "compile", "__import__", "input",
    "breakpoint", "globals", "locals", "getattr", "setattr", "delattr",
    "memoryview", "classmethod", "staticmethod"
}

# Dunder / meta attributes that enable sandbox breakout or object tampering
FORBIDDEN_ATTRIBUTES: Set[str] = {
    "__subclasses__", "__bases__", "__mro__", "__globals__",
    "__code__", "__dict__", "__class__", "__builtins__",
    "__reduce__", "__reduce_ex__", "__getattribute__", "__qualname__"
}


def _safe_import(name: str, *args: Any, **kwargs: Any) -> Any:
    """
    Dynamic import interceptor ensuring imports are strictly constrained to allowed libraries.
    """
    root_module = name.split(".")[0].strip()
    if root_module in FORBIDDEN_MODULES or (root_module not in ALLOWED_MODULES and name not in ALLOWED_MODULES):
        raise ImportError(f"Security Violation: Import of module '{name}' is restricted.")
    return __import__(name, *args, **kwargs)


def _get_safe_builtins() -> Dict[str, Any]:
    """
    Constructs a hardened builtins dictionary containing only safe primitives and utilities.
    """
    return {
        # Primitives & types
        "abs": abs,
        "all": all,
        "any": any,
        "bin": bin,
        "bool": bool,
        "bytearray": bytearray,
        "bytes": bytes,
        "chr": chr,
        "complex": complex,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "format": format,
        "frozenset": frozenset,
        "hash": hash,
        "hex": hex,
        "int": int,
        "isinstance": isinstance,
        "issubclass": issubclass,
        "iter": iter,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "oct": oct,
        "ord": ord,
        "pow": pow,
        "print": print,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": type,
        "zip": zip,
        # Standard exceptions required for try/except blocks
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "AttributeError": AttributeError,
        "ZeroDivisionError": ZeroDivisionError,
        "StopIteration": StopIteration,
        "ArithmeticError": ArithmeticError,
        "ImportError": ImportError,
        "NameError": NameError,
        "LookupError": LookupError,
        "RuntimeError": RuntimeError,
        "Warning": Warning,
        # Safe dynamic import hook
        "__import__": _safe_import,
        "None": None,
        "True": True,
        "False": False,
    }


def validate_code_safety(code: str) -> Tuple[bool, Optional[str]]:
    """
    Inspects Python code via Abstract Syntax Tree (AST) for forbidden imports, calls, or attributes.
    Returns (True, None) if safe, or (False, error_reason) if a safety violation or syntax error is found.
    """
    cleaned_code = clean_code_snippet(code)
    if not cleaned_code:
        return False, "Code is empty."

    try:
        tree = ast.parse(cleaned_code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} at line {e.lineno}"

    for node in ast.walk(tree):
        # 1. Check direct imports: `import os`, `import sys`
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0].strip()
                if root_pkg in FORBIDDEN_MODULES:
                    return False, f"Security Violation: Import of module '{alias.name}' is strictly forbidden."
                if root_pkg not in ALLOWED_MODULES and alias.name not in ALLOWED_MODULES:
                    return False, f"Security Violation: Module '{alias.name}' is not in the allowed analysis modules."

        # 2. Check from imports: `from os import path`, `from subprocess import run`
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_pkg = node.module.split(".")[0].strip()
                if root_pkg in FORBIDDEN_MODULES:
                    return False, f"Security Violation: Import from module '{node.module}' is strictly forbidden."
                if root_pkg not in ALLOWED_MODULES and node.module not in ALLOWED_MODULES:
                    return False, f"Security Violation: Module '{node.module}' is not in the allowed analysis modules."

        # 3. Check forbidden function calls: `open(...)`, `eval(...)`, `exec(...)`
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_CALLS:
                    return False, f"Security Violation: Direct call to '{node.func.id}()' is strictly forbidden."

        # 4. Check forbidden dunder / reflection attributes: `__class__`, `__subclasses__`
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES:
                return False, f"Security Violation: Access to attribute '{node.attr}' is strictly forbidden."

    return True, None


@dataclass
class ExecutionResult:
    """
    Encapsulates the structured output from code execution.
    """
    success: bool
    result_df: Optional[pd.DataFrame] = None
    fig: Optional[go.Figure] = None
    result: Any = None
    stdout: str = ""
    error: Optional[str] = None
    traceback: Optional[str] = None
    execution_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Converts execution result into a clean dictionary."""
        return {
            "success": self.success,
            "has_df": self.result_df is not None,
            "df_shape": self.result_df.shape if self.result_df is not None else None,
            "has_fig": self.fig is not None,
            "result": self.result,
            "stdout": self.stdout,
            "error": self.error,
            "traceback": self.traceback,
            "execution_time": round(self.execution_time, 4),
        }


def create_safe_environment(
    df: Optional[pd.DataFrame] = None,
    custom_globals: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Builds the isolated execution environment containing safe pre-imported modules,
    a copy of the active DataFrame, and restricted builtins.
    """
    working_df = df.copy(deep=False) if isinstance(df, pd.DataFrame) else pd.DataFrame()

    env: Dict[str, Any] = {
        "__builtins__": _get_safe_builtins(),
        # Standard analytical libraries
        "pd": pd,
        "pandas": pd,
        "np": np,
        "numpy": np,
        "px": px,
        "go": go,
        "scipy": scipy,
        "stats": stats,
        # Utility libraries
        "datetime": datetime,
        "date": datetime.date,
        "timedelta": datetime.timedelta,
        "math": math,
        "json": json,
        "re": re,
        # Active DataFrame contract
        "df": working_df,
    }

    if custom_globals:
        # Prevent overriding critical security sandboxing
        for k, v in custom_globals.items():
            if k != "__builtins__":
                env[k] = v

    return env


def _extract_execution_outputs(env: Dict[str, Any]) -> Tuple[Optional[pd.DataFrame], Optional[go.Figure], Any]:
    """
    Extracts result_df, fig, and result variables from the execution environment.
    """
    extracted_df: Optional[pd.DataFrame] = None
    extracted_fig: Optional[go.Figure] = None
    extracted_result: Any = None

    # 1. Extract result_df
    if "result_df" in env:
        raw_df = env["result_df"]
        if isinstance(raw_df, pd.DataFrame):
            extracted_df = raw_df
        elif isinstance(raw_df, pd.Series):
            try:
                extracted_df = raw_df.reset_index()
            except Exception:
                extracted_df = raw_df.to_frame()
        elif raw_df is not None:
            # Fallback: if user assigned a scalar/dict/primitive to result_df, capture in extracted_result
            extracted_result = raw_df

    # 2. Extract fig (Plotly figure)
    if "fig" in env:
        raw_fig = env["fig"]
        if isinstance(raw_fig, go.Figure) or type(raw_fig).__name__ == "Figure":
            extracted_fig = raw_fig

    # 3. Extract result (scalar, dictionary, list, string)
    if "result" in env and extracted_result is None:
        raw_result = env["result"]
        # If result is a DataFrame/Series and result_df wasn't set, assign to extracted_df
        if extracted_df is None and isinstance(raw_result, (pd.DataFrame, pd.Series)):
            if isinstance(raw_result, pd.Series):
                try:
                    extracted_df = raw_result.reset_index()
                except Exception:
                    extracted_df = raw_result.to_frame()
            else:
                extracted_df = raw_result
        else:
            extracted_result = raw_result

    return extracted_df, extracted_fig, extracted_result


def execute_code(
    code: str,
    df: Optional[pd.DataFrame] = None,
    timeout: float = 15.0,
    custom_globals: Optional[Dict[str, Any]] = None
) -> ExecutionResult:
    """
    Executes Python code in a secure in-memory sandbox against the active DataFrame `df`.
    Captures stdout, result_df, fig, result, execution time, and any exceptions.
    Guarded by AST safety validation and cross-platform execution timeouts.
    """
    start_time = time.perf_counter()
    cleaned_code = clean_code_snippet(code)

    # 1. AST Safety Validation
    is_safe, security_error = validate_code_safety(cleaned_code)
    if not is_safe:
        elapsed = time.perf_counter() - start_time
        return ExecutionResult(
            success=False,
            error=security_error,
            execution_time=elapsed
        )

    # 2. Compilation check
    try:
        compiled_code = compile(cleaned_code, "<agent_sandbox>", "exec")
    except SyntaxError as e:
        elapsed = time.perf_counter() - start_time
        return ExecutionResult(
            success=False,
            error=f"SyntaxError: {e.msg} at line {e.lineno}",
            execution_time=elapsed
        )

    # 3. Prepare Environment
    env = create_safe_environment(df=df, custom_globals=custom_globals)

    # 4. Execution with robust stdout capture and threaded timeout protection
    stdout_buffer = io.StringIO()
    thread_error: List[Optional[Exception]] = [None]
    thread_tb: List[Optional[str]] = [None]

    def _custom_print(*args: Any, sep: str = " ", end: str = "\n", file: Any = None) -> None:
        """Custom print function writing directly to sandbox stdout buffer for thread-safe capture."""
        if file is None:
            stdout_buffer.write(sep.join(str(a) for a in args) + end)
        else:
            try:
                file.write(sep.join(str(a) for a in args) + end)
            except Exception:
                stdout_buffer.write(sep.join(str(a) for a in args) + end)

    env["print"] = _custom_print
    if isinstance(env.get("__builtins__"), dict):
        env["__builtins__"]["print"] = _custom_print

    def _target_runner() -> None:
        try:
            with contextlib.redirect_stdout(stdout_buffer):
                exec(compiled_code, env)
        except Exception as exc:
            thread_error[0] = exc
            thread_tb[0] = traceback.format_exc()

    worker_thread = threading.Thread(target=_target_runner, daemon=True)
    worker_thread.start()
    worker_thread.join(timeout=timeout)

    elapsed = time.perf_counter() - start_time
    stdout_output = stdout_buffer.getvalue()

    # 5. Check for Timeout
    if worker_thread.is_alive():
        return ExecutionResult(
            success=False,
            stdout=stdout_output,
            error=f"ExecutionTimeout: Code execution timed out after {timeout:.1f} seconds.",
            execution_time=elapsed
        )

    # 6. Check for Runtime Exceptions
    if thread_error[0] is not None:
        err = thread_error[0]
        tb = thread_tb[0]
        error_type = type(err).__name__
        return ExecutionResult(
            success=False,
            stdout=stdout_output,
            error=f"{error_type}: {str(err)}",
            traceback=tb,
            execution_time=elapsed
        )

    # 7. Extract Captured Output Variables
    extracted_df, extracted_fig, extracted_result = _extract_execution_outputs(env)

    return ExecutionResult(
        success=True,
        result_df=extracted_df,
        fig=extracted_fig,
        result=extracted_result,
        stdout=stdout_output,
        execution_time=elapsed
    )


class CodeExecutionSandbox:
    """
    Object-oriented wrapper for executing code queries in the agent pipeline.
    """
    def __init__(self, timeout: float = 15.0):
        self.timeout = timeout

    def execute(
        self,
        code: str,
        df: Optional[pd.DataFrame] = None,
        custom_globals: Optional[Dict[str, Any]] = None
    ) -> ExecutionResult:
        """Executes query code with the configured timeout."""
        return execute_code(
            code=code,
            df=df,
            timeout=self.timeout,
            custom_globals=custom_globals
        )
