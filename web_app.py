"""
Standalone Clean Web UI Server for Agentic Data Analyst (MyAnalyst).

Serves a custom, login-free ASGI web workbench powered by Starlette + Uvicorn
while delegating 100% of data loading, profiling, cleaning, visualization, export,
and sandboxed code execution to the existing untouched backend modules.
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request
import uuid

from dotenv import load_dotenv
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.offline as py_offline
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

# Untouched backend modules
from agent.prompts import (
    build_analyst_prompt,
    build_error_correction_prompt,
    format_dataset_context,
    parse_agent_response,
)
from agent.rag.documents import load_documents_from_source
from agent.tools import execute_code
from analysis.correlations import (
    calculate_correlation_matrix,
    get_correlation_overview,
    get_target_correlations,
    get_top_correlations,
)
from analysis.duplicates import drop_duplicates_clean, get_duplicate_summary
from analysis.missing_values import (
    get_missing_summary,
    get_missingness_overview,
    impute_missing_values,
)
from analysis.outliers import cap_outliers, drop_outliers, get_outliers_summary
from analysis.profiling import calculate_health_score, generate_dataset_audit
from analysis.statistics import (
    get_categorical_summary,
    get_distribution_stats,
    get_numeric_summary,
)
from components.chart_selector import get_available_chart_types, validate_chart_config
from components.column_selector import classify_columns
from components.data_preview import filter_preview_data, paginate_data
from components.dataset_summary import extract_summary_metrics
from utils.export_handler import (
    generate_export_filename,
    save_processed_dataset,
    serialize_dataframe,
)
from utils.file_handler import dataset_format
from utils.helpers import format_bytes
from utils.history import (
    get_file_path,
    get_sample_datasets,
    get_sample_file_path,
    get_user_processed,
    get_user_uploads,
    save_history,
)
from visualization.chart_recommender import recommend_charts
from visualization.charts import build_chart_from_config

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
STATIC_DIR = WEB_DIR / "static"
TEMPLATES_DIR = WEB_DIR / "templates"

WORKSPACE_COOKIE = "myanalyst_ws"
MAX_UNDO_STEPS = 15

# In-memory workspace store keyed by browser cookie ID (no login required)
_WORKSPACES: Dict[str, Dict[str, Any]] = {}
_PLOTLY_JS_CACHE: Optional[str] = None


class _UploadedFileAdapter:
    """Adapts raw uploaded bytes to the file-like contract expected by utils.history & utils.file_handler."""

    def __init__(self, filename: str, raw_bytes: bytes) -> None:
        self.name = filename
        self._raw = raw_bytes
        self._buf = io.BytesIO(raw_bytes)

    def getvalue(self) -> bytes:
        return self._raw

    def getbuffer(self) -> memoryview:
        return memoryview(self._raw)

    def read(self, *args: Any) -> bytes:
        return self._buf.read(*args)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._buf.seek(offset, whence)


def _get_workspace(request: Request) -> tuple[str, Dict[str, Any], bool]:
    """Resolves or initializes an isolated workspace session without authentication."""
    ws_id = request.cookies.get(WORKSPACE_COOKIE)
    is_new = False
    if not ws_id or not isinstance(ws_id, str) or len(ws_id) > 64:
        ws_id = uuid.uuid4().hex
        is_new = True
    if ws_id not in _WORKSPACES:
        _WORKSPACES[ws_id] = {
            "df": None,
            "original_df": None,
            "filename": None,
            "source_path": None,
            "table_name": None,
            "undo_stack": [],
            "timeline": [],
            "snapshots": [],
        }
    return ws_id, _WORKSPACES[ws_id], is_new


def _with_ws_cookie(response: Response, ws_id: str, is_new: bool) -> Response:
    """Attaches workspace session cookie when newly allocated."""
    if is_new:
        response.set_cookie(
            key=WORKSPACE_COOKIE,
            value=ws_id,
            httponly=True,
            samesite="lax",
        )
    return response


def _json_safe(val: Any) -> Any:
    """Recursively converts pandas/numpy types and NaN/Inf values into strict JSON-safe primitives."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if isinstance(val, (pd.Timestamp,)):
        return None if pd.isna(val) else val.isoformat()
    if hasattr(val, "isoformat"):
        try:
            return val.isoformat()
        except Exception:
            return str(val)
    if isinstance(val, (list, tuple)):
        return [_json_safe(item) for item in val]
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    try:
        if pd.isna(val):
            return None
    except Exception:
        pass
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return val if isinstance(val, str) else str(val)


def _df_to_payload(df: Optional[pd.DataFrame], max_rows: Optional[int] = None) -> Dict[str, Any]:
    """Serializes a DataFrame into {columns, rows} cleanly."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        cols = [str(c) for c in df.columns] if isinstance(df, pd.DataFrame) else []
        return {"columns": cols, "rows": []}

    target = df.head(max_rows) if max_rows is not None else df
    columns = [str(c) for c in target.columns]
    rows = [[_json_safe(cell) for cell in row] for row in target.itertuples(index=False, name=None)]
    return {"columns": columns, "rows": rows}


def _active_summary(ws: Dict[str, Any]) -> Dict[str, Any]:
    """Builds compact active dataset metadata for header/status sync."""
    df = ws.get("df")
    if df is None or not isinstance(df, pd.DataFrame):
        return {
            "loaded": False,
            "filename": None,
            "rows": 0,
            "cols": 0,
            "memory": "0 B",
            "can_undo": False,
            "can_reset": False,
            "timeline_steps": 0,
        }
    try:
        mem_bytes = int(df.memory_usage(deep=True).sum())
    except Exception:
        mem_bytes = 0
    return {
        "loaded": True,
        "filename": ws.get("filename") or "Active Dataset",
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "memory": format_bytes(mem_bytes),
        "can_undo": len(ws.get("undo_stack", [])) > 0,
        "can_reset": ws.get("original_df") is not None and len(ws.get("undo_stack", [])) > 0,
        "timeline_steps": len(ws.get("timeline", [])),
    }


def _compute_snapshot_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes compact, deterministic hygiene metrics for a dataset snapshot."""
    try:
        health = calculate_health_score(df)
        score = float(health.get("score", 0.0))
        grade = str(health.get("grade", "F"))
        deductions = _json_safe(health.get("deductions", {}))
    except Exception:
        score = 0.0
        grade = "F"
        deductions = {}

    missing_cells = int(df.isna().sum().sum()) if not df.empty else 0
    try:
        dup_rows = int(df.duplicated().sum()) if not df.empty else 0
    except Exception:
        dup_rows = 0

    return {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "missing_cells": missing_cells,
        "duplicates": dup_rows,
        "health_score": round(score, 1),
        "health_grade": grade,
        "deductions": deductions,
    }


def _init_timeline(ws: Dict[str, Any], df: pd.DataFrame, filename: str) -> None:
    """Resets undo stack, snapshots, and timeline for a newly loaded or reset dataset."""
    ws["undo_stack"] = []
    ws["snapshots"] = [df.copy(deep=True)]
    metrics = _compute_snapshot_metrics(df)
    ws["timeline"] = [
        {
            "index": 0,
            "action": "load",
            "label": f"Loaded original dataset '{filename}'.",
            "params": {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prev_health_score": None,
            "prev_health_grade": None,
            "health_delta": 0.0,
            **metrics,
        }
    ]


def _push_undo_and_update(
    ws: Dict[str, Any],
    new_df: pd.DataFrame,
    action: str = "clean",
    label: str = "Cleaned dataset",
    params: Optional[Dict[str, Any]] = None,
) -> None:
    """Stores a snapshot on the undo stack and appends a structured timeline entry."""
    prev_df = ws.get("df")
    prev_metrics = _compute_snapshot_metrics(prev_df) if isinstance(prev_df, pd.DataFrame) else None

    if isinstance(prev_df, pd.DataFrame):
        stack = ws.setdefault("undo_stack", [])
        stack.append(prev_df.copy(deep=True))
        if len(stack) > MAX_UNDO_STEPS:
            stack.pop(0)

    ws["df"] = new_df

    timeline = ws.setdefault("timeline", [])
    snapshots = ws.setdefault("snapshots", [])
    if not timeline and isinstance(prev_df, pd.DataFrame):
        _init_timeline(ws, prev_df, ws.get("filename") or "dataset")
        timeline = ws["timeline"]
        snapshots = ws["snapshots"]
        ws["undo_stack"].append(prev_df.copy(deep=True))

    next_metrics = _compute_snapshot_metrics(new_df)
    prev_score = prev_metrics["health_score"] if prev_metrics else next_metrics["health_score"]
    prev_grade = prev_metrics["health_grade"] if prev_metrics else next_metrics["health_grade"]
    health_delta = round(next_metrics["health_score"] - prev_score, 1)

    next_index = len(timeline)
    snapshots.append(new_df.copy(deep=True))
    timeline.append(
        {
            "index": next_index,
            "action": action,
            "label": label,
            "params": _json_safe(params or {}),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prev_health_score": prev_score,
            "prev_health_grade": prev_grade,
            "health_delta": health_delta,
            **next_metrics,
        }
    )

    max_entries = MAX_UNDO_STEPS + 1
    if len(timeline) > max_entries:
        timeline.pop(1)
        snapshots.pop(1)
        for idx, entry in enumerate(timeline):
            entry["index"] = idx


def _parse_sqlite_tables_error(err_msg: str) -> Optional[List[str]]:
    """Extracts available SQLite table names when dataset_format requests a table_name."""
    match = re.search(r"Available tables are\s+(\[.*\])", err_msg)
    if not match:
        return None
    try:
        parsed = ast.literal_eval(match.group(1))
        if isinstance(parsed, list):
            return [str(t) for t in parsed]
    except Exception:
        return None
    return None


def _fig_to_json_dict(fig: Any) -> Optional[Dict[str, Any]]:
    """Converts a Plotly Figure to a JSON dictionary compatible with Plotly.js."""
    if fig is None:
        return None
    try:
        return json.loads(fig.to_json())
    except Exception:
        return None


def _call_llm_text(prompt: str) -> tuple[Optional[str], Optional[str]]:
    """
    Calls Gemini or OpenAI via standard HTTPS REST if API keys exist in .env.
    Returns (response_text, error_message).
    """
    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()

    if gemini_key:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={gemini_key}"
        )
        body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts if p.get("text"))
                if text.strip():
                    return text, None
            return None, "Gemini returned an empty response."
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:240]
            return None, f"Gemini API error ({exc.code}): {detail}"
        except Exception as exc:
            return None, f"Gemini request failed: {exc}"

    if openai_key:
        url = "https://api.openai.com/v1/chat/completions"
        body = json.dumps(
            {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {openai_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content", "")
                if content.strip():
                    return content, None
            return None, "OpenAI returned an empty response."
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:240]
            return None, f"OpenAI API error ({exc.code}): {detail}"
        except Exception as exc:
            return None, f"OpenAI request failed: {exc}"

    return (
        None,
        "No GEMINI_API_KEY or OPENAI_API_KEY configured in .env. Switch to Python sandbox mode to run code directly against df.",
    )


# ==============================================================================
# ROUTE HANDLERS
# ==============================================================================


async def index_page(request: Request) -> Response:
    ws_id, _, is_new = _get_workspace(request)
    index_path = TEMPLATES_DIR / "index.html"
    return _with_ws_cookie(FileResponse(index_path, media_type="text/html"), ws_id, is_new)


async def vendor_plotly_js(request: Request) -> Response:
    global _PLOTLY_JS_CACHE
    if _PLOTLY_JS_CACHE is None:
        _PLOTLY_JS_CACHE = py_offline.get_plotlyjs()
    return Response(
        content=_PLOTLY_JS_CACHE,
        media_type="application/javascript",
        headers={"Cache-Control": "public, max-age=86400"},
    )


async def list_datasets_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    payload = {
        "samples": get_sample_datasets(),
        "uploaded": get_user_uploads(),
        "processed": get_user_processed(),
        "active": _active_summary(ws),
    }
    return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)


async def select_dataset_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

    source = str(body.get("source") or "").strip().lower()
    filename = str(body.get("filename") or "").strip()
    table_name = body.get("table_name")

    if not filename:
        return JSONResponse({"error": "Filename is required."}, status_code=400)

    try:
        path = get_sample_file_path(filename) if source == "sample" else get_file_path(filename)
        df = dataset_format(path, filename=filename, table_name=table_name)
        ws["df"] = df
        ws["original_df"] = df.copy(deep=True)
        ws["filename"] = filename
        ws["source_path"] = path
        ws["table_name"] = table_name
        _init_timeline(ws, df, filename)
        return _with_ws_cookie(JSONResponse({"active": _active_summary(ws)}), ws_id, is_new)
    except ValueError as exc:
        tables = _parse_sqlite_tables_error(str(exc))
        if tables is not None:
            return JSONResponse(
                {"error": str(exc), "needs_table": True, "tables": tables},
                status_code=409,
            )
        return JSONResponse({"error": str(exc)}, status_code=400)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": f"Failed to load '{filename}': {exc}"}, status_code=400)


async def upload_dataset_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    form = await request.form()
    upload = form.get("file")
    table_name = form.get("table_name")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "No file provided."}, status_code=400)

    filename = getattr(upload, "filename", None) or "uploaded_dataset.csv"
    raw_bytes = await upload.read()
    adapter = _UploadedFileAdapter(filename, raw_bytes)

    try:
        saved_path = save_history(adapter)
        adapter.seek(0)
        df = dataset_format(adapter, filename=filename, table_name=table_name or None)
        ws["df"] = df
        ws["original_df"] = df.copy(deep=True)
        ws["filename"] = filename
        ws["source_path"] = saved_path
        ws["table_name"] = table_name or None
        _init_timeline(ws, df, filename)
        return _with_ws_cookie(JSONResponse({"active": _active_summary(ws)}), ws_id, is_new)
    except ValueError as exc:
        tables = _parse_sqlite_tables_error(str(exc))
        if tables is not None:
            return JSONResponse(
                {"error": str(exc), "needs_table": True, "tables": tables},
                status_code=409,
            )
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"Failed to parse '{filename}': {exc}"}, status_code=400)


async def unload_dataset_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    ws["df"] = None
    ws["original_df"] = None
    ws["filename"] = None
    ws["source_path"] = None
    ws["table_name"] = None
    ws["undo_stack"] = []
    ws["timeline"] = []
    ws["snapshots"] = []
    return _with_ws_cookie(JSONResponse({"active": _active_summary(ws)}), ws_id, is_new)


async def undo_dataset_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    stack = ws.get("undo_stack", [])
    if not stack:
        return JSONResponse({"error": "Nothing to undo."}, status_code=400)
    ws["df"] = stack.pop()
    timeline = ws.get("timeline", [])
    snapshots = ws.get("snapshots", [])
    if len(timeline) > 1:
        timeline.pop()
    if len(snapshots) > 1:
        snapshots.pop()
    return _with_ws_cookie(JSONResponse({"active": _active_summary(ws)}), ws_id, is_new)


async def reset_dataset_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    orig = ws.get("original_df")
    if orig is None:
        return JSONResponse({"error": "No original dataset snapshot available."}, status_code=400)
    restored = orig.copy(deep=True)
    ws["df"] = restored
    _init_timeline(ws, restored, ws.get("filename") or "dataset")
    return _with_ws_cookie(JSONResponse({"active": _active_summary(ws)}), ws_id, is_new)


def _require_df(ws: Dict[str, Any]) -> Optional[pd.DataFrame]:
    df = ws.get("df")
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    return df


async def eda_overview_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    try:
        health = calculate_health_score(df)
        audit = generate_dataset_audit(df)
        kpis = extract_summary_metrics(df=df, audit=audit)
        col_types = classify_columns(df)

        total_rows = len(df)
        dictionary = []
        for col in df.columns:
            series = df[col]
            non_null = int(series.notna().sum())
            null_count = int(series.isna().sum())
            fill_rate = round((non_null / total_rows) * 100.0, 1) if total_rows > 0 else 0.0
            try:
                unique_count = int(series.nunique(dropna=True))
            except Exception:
                unique_count = 0

            if col in col_types.get("numeric", []):
                analytical_type = "Numeric"
            elif col in col_types.get("datetime", []):
                analytical_type = "Datetime"
            elif col in col_types.get("boolean", []):
                analytical_type = "Boolean"
            else:
                analytical_type = "Categorical"

            try:
                sample_vals = series.dropna().unique()[:3]
                sample_str = ", ".join(str(v) for v in sample_vals) if len(sample_vals) > 0 else "N/A"
            except Exception:
                sample_str = "Complex values"
            if len(sample_str) > 50:
                sample_str = sample_str[:47] + "..."

            dictionary.append(
                {
                    "column": str(col),
                    "analytical_type": analytical_type,
                    "dtype": str(series.dtype),
                    "non_null": non_null,
                    "missing": null_count,
                    "fill_rate": f"{fill_rate:.1f}%",
                    "unique": unique_count,
                    "samples": sample_str,
                }
            )

        missing_df = get_missing_summary(df)
        missing_overview = get_missingness_overview(df)
        dup_summary = get_duplicate_summary(df)
        num_summary = get_numeric_summary(df)
        cat_summary = get_categorical_summary(df)
        outliers_df = get_outliers_summary(df, method="iqr")

        payload = {
            "active": _active_summary(ws),
            "health": _json_safe(health),
            "kpis": _json_safe(kpis),
            "warnings": _json_safe(audit.get("warnings", [])),
            "column_types": _json_safe(col_types),
            "dictionary": dictionary,
            "missing": {
                **_df_to_payload(missing_df),
                "overview": _json_safe(missing_overview),
                "columns_with_missing": _json_safe(missing_overview.get("columns_with_missing", [])),
            },
            "duplicates": {
                "duplicate_count": int(dup_summary.get("duplicate_count", 0)),
                "duplicate_pct": float(dup_summary.get("duplicate_pct", 0.0)),
                "has_duplicates": bool(dup_summary.get("has_duplicates", False)),
                "sample_rows": _df_to_payload(dup_summary.get("duplicate_rows"), max_rows=50),
            },
            "statistics": {
                "numeric": _df_to_payload(num_summary),
                "categorical": _df_to_payload(cat_summary),
            },
            "outliers": _df_to_payload(outliers_df),
        }
        return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)
    except Exception as exc:
        return JSONResponse({"error": f"Failed to profile dataset: {exc}"}, status_code=400)


async def eda_preview_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    search = request.query_params.get("search", "")
    cols_param = request.query_params.get("cols", "")
    page_raw = request.query_params.get("page", "1")
    page_size_raw = request.query_params.get("page_size", "25")

    try:
        page = max(1, int(page_raw))
    except ValueError:
        page = 1

    page_size: Any = "All" if page_size_raw.lower() == "all" else page_size_raw
    selected_cols = [c for c in cols_param.split(",") if c] if cols_param else None

    filtered = filter_preview_data(df, search_term=search, selected_columns=selected_cols)
    sliced, info = paginate_data(filtered, page=page, page_size=page_size)

    payload = {
        **_df_to_payload(sliced),
        "all_columns": [str(c) for c in df.columns],
        "selected_columns": [str(c) for c in filtered.columns],
        "pagination": _json_safe(info),
    }
    return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)


async def eda_preview_csv_api(request: Request) -> Response:
    _, ws, _ = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    search = request.query_params.get("search", "")
    cols_param = request.query_params.get("cols", "")
    page_raw = request.query_params.get("page", "1")
    page_size_raw = request.query_params.get("page_size", "25")

    try:
        page = max(1, int(page_raw))
    except ValueError:
        page = 1

    page_size: Any = "All" if page_size_raw.lower() == "all" else page_size_raw
    selected_cols = [c for c in cols_param.split(",") if c] if cols_param else None

    filtered = filter_preview_data(df, search_term=search, selected_columns=selected_cols)
    sliced, _ = paginate_data(filtered, page=page, page_size=page_size)
    csv_bytes = sliced.to_csv(index=False).encode("utf-8")

    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="data_preview.csv"'},
    )


async def eda_distribution_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    column = request.query_params.get("column", "")
    if column not in df.columns:
        return JSONResponse({"error": f"Column '{column}' not found."}, status_code=400)

    stats = get_distribution_stats(df[column])
    return _with_ws_cookie(JSONResponse(_json_safe(stats)), ws_id, is_new)


async def eda_outliers_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    method = request.query_params.get("method", "iqr")
    outliers_df = get_outliers_summary(df, method=method)
    return _with_ws_cookie(JSONResponse(_df_to_payload(outliers_df)), ws_id, is_new)


async def eda_correlations_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    method = request.query_params.get("method", "pearson").lower()
    if method not in ("pearson", "spearman", "kendall"):
        method = "pearson"

    try:
        threshold = float(request.query_params.get("threshold", "0.4"))
    except ValueError:
        threshold = 0.4
    try:
        top_n = int(request.query_params.get("top_n", "15"))
    except ValueError:
        top_n = 15
    target = request.query_params.get("target", "")

    corr_matrix = calculate_correlation_matrix(df, method=method)
    overview = get_correlation_overview(df, threshold=0.85)
    top_pairs = get_top_correlations(df, threshold=threshold, top_n=top_n, method=method)
    target_pairs = (
        get_target_correlations(df, target_column=target, method=method)
        if target and target in df.columns
        else pd.DataFrame()
    )

    fig_dict = None
    if not corr_matrix.empty:
        fig = px.imshow(
            corr_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            template="plotly_white",
            labels=dict(color="Correlation"),
        )
        fig.update_layout(
            title=f"Correlation Heatmap ({method.capitalize()})",
            margin=dict(l=40, r=40, t=50, b=40),
            height=460,
        )
        fig_dict = _fig_to_json_dict(fig)

    payload = {
        "overview": _json_safe(overview),
        "top_pairs": _df_to_payload(top_pairs),
        "target_pairs": _df_to_payload(target_pairs),
        "figure": fig_dict,
    }
    return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)


async def eda_impute_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    body = await request.json()
    scope = str(body.get("scope") or "auto")
    column = body.get("column")
    strategy = str(body.get("strategy") or "median").lower()
    custom_value = body.get("custom_value")

    if scope == "numeric":
        clean_df = impute_missing_values(df, strategy=strategy if strategy in ("mean", "median") else "median")
        msg = f"Imputed numeric columns using {strategy}."
    elif scope == "auto":
        clean_df = impute_missing_values(df, strategy="auto")
        msg = "Applied automatic imputation (median for numeric, mode for categorical)."
    elif scope == "column":
        if not column or column not in df.columns:
            return JSONResponse({"error": f"Column '{column}' not found."}, status_code=400)
        clean_df = df.copy()
        is_num = pd.api.types.is_numeric_dtype(clean_df[column])
        if strategy == "mean" and is_num:
            clean_df[column] = clean_df[column].fillna(clean_df[column].mean())
        elif strategy == "median" and is_num:
            clean_df[column] = clean_df[column].fillna(clean_df[column].median())
        elif strategy == "mode":
            modes = clean_df[column].mode(dropna=True)
            if not modes.empty:
                clean_df[column] = clean_df[column].fillna(modes.iloc[0])
        elif strategy == "constant":
            fill_val: Any = custom_value
            if is_num:
                try:
                    fill_val = float(str(custom_value).strip())
                except (ValueError, TypeError):
                    return JSONResponse(
                        {"error": f"Replacement value '{custom_value}' is not valid for numeric column '{column}'."},
                        status_code=400,
                    )
            clean_df[column] = clean_df[column].fillna(fill_val)
        elif strategy == "drop_rows":
            clean_df = clean_df.dropna(subset=[column]).reset_index(drop=True)
        else:
            return JSONResponse({"error": f"Unsupported strategy '{strategy}'."}, status_code=400)
        msg = f"Applied '{strategy}' imputation to column '{column}'."
    else:
        return JSONResponse({"error": f"Unsupported scope '{scope}'."}, status_code=400)

    _push_undo_and_update(
        ws,
        clean_df,
        action="impute",
        label=msg,
        params={"scope": scope, "column": column, "strategy": strategy, "custom_value": custom_value},
    )
    return _with_ws_cookie(JSONResponse({"active": _active_summary(ws), "message": msg}), ws_id, is_new)


async def eda_deduplicate_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    body = await request.json()
    keep = str(body.get("keep") or "first")
    clean_df, removed = drop_duplicates_clean(df, keep=keep)
    msg = f"Removed {removed:,} duplicate row(s)."
    _push_undo_and_update(
        ws,
        clean_df,
        action="deduplicate",
        label=msg,
        params={"keep": keep, "removed": int(removed)},
    )
    return _with_ws_cookie(
        JSONResponse({"active": _active_summary(ws), "message": msg}),
        ws_id,
        is_new,
    )


async def eda_outliers_clean_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    body = await request.json()
    action = str(body.get("action") or "cap")
    column = body.get("column")
    try:
        factor = float(body.get("factor", 1.5))
    except (ValueError, TypeError):
        factor = 1.5

    if action == "cap":
        if not column or column not in df.columns:
            return JSONResponse({"error": f"Column '{column}' not found."}, status_code=400)
        clean_df, count = cap_outliers(df, column, factor=factor)
        msg = f"Capped {count:,} outlier value(s) in '{column}'."
    elif action == "drop_col":
        if not column or column not in df.columns:
            return JSONResponse({"error": f"Column '{column}' not found."}, status_code=400)
        clean_df, count = drop_outliers(df, columns=[column], factor=factor)
        msg = f"Dropped {count:,} outlier row(s) from '{column}'."
    elif action == "drop_all":
        clean_df, count = drop_outliers(df, factor=factor)
        msg = f"Dropped {count:,} outlier row(s) across all numeric columns."
    else:
        return JSONResponse({"error": f"Unsupported outlier action '{action}'."}, status_code=400)

    _push_undo_and_update(
        ws,
        clean_df,
        action="outliers",
        label=msg,
        params={"action": action, "column": column, "factor": factor, "affected": int(count)},
    )
    return _with_ws_cookie(JSONResponse({"active": _active_summary(ws), "message": msg}), ws_id, is_new)


async def export_download_api(request: Request) -> Response:
    _, ws, _ = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    fmt = request.query_params.get("format", "csv")
    include_index = request.query_params.get("include_index", "false").lower() == "true"
    custom_base = request.query_params.get("filename", "").strip()
    table_name = request.query_params.get("table_name", "cleaned_data").strip() or "cleaned_data"

    try:
        file_bytes, mime, ext = serialize_dataframe(
            df=df,
            export_format=fmt,
            include_index=include_index,
            table_name=table_name,
        )
        if custom_base:
            download_name = custom_base if custom_base.lower().endswith(ext) else f"{custom_base}{ext}"
        else:
            download_name = generate_export_filename(ws.get("filename"), fmt)
        return Response(
            content=file_bytes,
            media_type=mime,
            headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
        )
    except Exception as exc:
        return JSONResponse({"error": f"Export failed: {exc}"}, status_code=400)


async def export_save_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    body = await request.json()
    fmt = str(body.get("format") or "csv")
    include_index = bool(body.get("include_index", False))
    custom_name = (body.get("filename") or "").strip() or None
    table_name = (body.get("table_name") or "cleaned_data").strip()

    try:
        _, saved_name = save_processed_dataset(
            df=df,
            original_filename=ws.get("filename"),
            export_format=fmt,
            include_index=include_index,
            custom_name=custom_name,
            table_name=table_name,
        )
        return _with_ws_cookie(JSONResponse({"saved_filename": saved_name}), ws_id, is_new)
    except Exception as exc:
        return JSONResponse({"error": f"Failed to save dataset: {exc}"}, status_code=400)


async def viz_meta_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    payload = {
        "available_charts": get_available_chart_types(df),
        "column_types": _json_safe(classify_columns(df)),
        "recommendations": _json_safe(recommend_charts(df, max_recommendations=4)),
    }
    return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)


async def viz_build_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    config = await request.json()
    is_valid, err_msg = validate_chart_config(config)
    if not is_valid:
        return JSONResponse({"error": err_msg or "Invalid chart configuration."}, status_code=400)

    try:
        fig = build_chart_from_config(df, config)
        chart_type = config.get("chart_type")
        x = config.get("x")
        y = config.get("y")

        if chart_type == "Correlation Heatmap":
            plotted_records = len(df)
            metric_label = "Features analyzed"
            metric_value = str(len(config.get("columns", [])))
            excluded_nan = 0
        else:
            primary_col = x or y
            plotted_records = int(df[primary_col].dropna().shape[0]) if primary_col in df.columns else len(df)
            if y and y in df.columns and pd.api.types.is_numeric_dtype(df[y]):
                metric_label = f"Mean ({y})"
                metric_value = f"{df[y].mean():.2f}"
            elif x and x in df.columns and pd.api.types.is_numeric_dtype(df[x]):
                metric_label = f"Mean ({x})"
                metric_value = f"{df[x].mean():.2f}"
            else:
                metric_label = "Color group"
                metric_value = str(config.get("color") or "None")
            active_cols = [c for c in [x, y, config.get("color")] if c and c in df.columns]
            excluded_nan = int(df[active_cols].isna().any(axis=1).sum()) if active_cols else 0

        payload = {
            "figure": _fig_to_json_dict(fig),
            "scope": {
                "chart_type": chart_type,
                "plotted_records": plotted_records,
                "metric_label": metric_label,
                "metric_value": metric_value,
                "excluded_nan": excluded_nan,
            },
        }
        return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)
    except Exception as exc:
        return JSONResponse({"error": f"Unable to build chart: {exc}"}, status_code=400)


async def viz_export_html_api(request: Request) -> Response:
    _, ws, _ = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    config = await request.json()
    is_valid, err_msg = validate_chart_config(config)
    if not is_valid:
        return JSONResponse({"error": err_msg or "Invalid chart configuration."}, status_code=400)

    try:
        fig = build_chart_from_config(df, config)
        buf = io.StringIO()
        fig.write_html(buf, include_plotlyjs="cdn")
        return Response(content=buf.getvalue().encode("utf-8"), media_type="text/html")
    except Exception as exc:
        return JSONResponse({"error": f"HTML export failed: {exc}"}, status_code=400)


async def agent_context_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    has_gemini = bool((os.getenv("GEMINI_API_KEY") or "").strip())
    has_openai = bool((os.getenv("OPENAI_API_KEY") or "").strip())
    has_llm = has_gemini or has_openai

    if has_gemini:
        llm_status = "LLM ready (GEMINI_API_KEY configured in .env)"
    elif has_openai:
        llm_status = "LLM ready (OPENAI_API_KEY configured in .env)"
    else:
        llm_status = "No LLM API key active; Python sandbox mode runs offline."

    col_types = classify_columns(df)
    num_cols = col_types.get("numeric", [])
    cat_cols = col_types.get("categorical", [])

    starters: List[Dict[str, str]] = [
        {
            "label": "Summarize numeric distributions",
            "prompt": "Summarize the key statistics for all numeric columns in this dataset.",
            "code": "result_df = df.describe(include='all').T.reset_index().rename(columns={'index': 'column'})",
        }
    ]
    if num_cols and cat_cols:
        nc, cc = num_cols[0], cat_cols[0]
        starters.append(
            {
                "label": f"Top {cc} groups by mean {nc}",
                "prompt": f"Show the top 10 '{cc}' categories ranked by mean '{nc}' with a bar chart.",
                "code": (
                    "import plotly.express as px\n"
                    f"result_df = df.groupby({cc!r}, as_index=False)[{nc!r}].mean().sort_values(by={nc!r}, ascending=False).head(10)\n"
                    f"fig = px.bar(result_df, x={cc!r}, y={nc!r}, title='Top {cc} by Mean {nc}')"
                ),
            }
        )
    if num_cols:
        nc = num_cols[0]
        starters.append(
            {
                "label": f"Plot {nc} distribution",
                "prompt": f"Plot a histogram of '{nc}' and compute its mean and median.",
                "code": (
                    "import plotly.express as px\n"
                    f"fig = px.histogram(df, x={nc!r}, nbins=30, title='Distribution of {nc}')\n"
                    f"result = f'Mean: {{df[{nc!r}].mean():.2f}}, Median: {{df[{nc!r}].median():.2f}}'"
                ),
            }
        )

    payload = {
        "context": format_dataset_context(df),
        "has_llm": has_llm,
        "llm_status": llm_status,
        "starters": starters,
    }
    return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)


async def agent_run_api(request: Request) -> Response:
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    body = await request.json()
    mode = str(body.get("mode") or "code")

    if mode == "code":
        code = str(body.get("code") or "")
        res = execute_code(code, df=df)
        payload = {
            "success": res.success,
            "thought": None,
            "code": code,
            "summary": f"Executed in {res.execution_time:.3f}s." if res.success else None,
            "result_df": _df_to_payload(res.result_df, max_rows=200) if res.result_df is not None else None,
            "fig": _fig_to_json_dict(res.fig),
            "result": _json_safe(res.result),
            "stdout": res.stdout,
            "error": res.error,
        }
        return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)

    # Natural language mode using agent/prompts.py + agent/tools.py with self-repair loop
    user_query = str(body.get("prompt") or "").strip()
    history = body.get("history") or []
    if not user_query:
        return JSONResponse({"error": "Please enter a question."}, status_code=400)

    prompt = build_analyst_prompt(user_query=user_query, df=df, conversation_history=history)
    raw_text, llm_err = _call_llm_text(prompt)
    if llm_err or not raw_text:
        return JSONResponse({"error": llm_err or "LLM call failed."}, status_code=400)

    parsed = parse_agent_response(raw_text)
    code = parsed.get("code")
    thought = parsed.get("thought")
    summary = parsed.get("summary")

    if not code:
        payload = {
            "success": True,
            "thought": thought,
            "code": None,
            "summary": summary or raw_text,
            "result_df": None,
            "fig": None,
            "result": None,
            "stdout": "",
            "error": None,
        }
        return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)

    res = execute_code(code, df=df)
    retries = 0
    while not res.success and retries < 2:
        retries += 1
        repair_prompt = build_error_correction_prompt(
            user_query=user_query,
            failed_code=code,
            error_traceback=res.traceback or res.error or "Unknown error",
            df=df,
        )
        repaired_text, repair_err = _call_llm_text(repair_prompt)
        if repair_err or not repaired_text:
            break
        repaired_parsed = parse_agent_response(repaired_text)
        if not repaired_parsed.get("code"):
            break
        code = repaired_parsed["code"]
        thought = repaired_parsed.get("thought") or thought
        summary = repaired_parsed.get("summary") or summary
        res = execute_code(code, df=df)

    payload = {
        "success": res.success,
        "thought": thought,
        "code": code,
        "summary": summary,
        "result_df": _df_to_payload(res.result_df, max_rows=200) if res.result_df is not None else None,
        "fig": _fig_to_json_dict(res.fig),
        "result": _json_safe(res.result),
        "stdout": res.stdout,
        "error": res.error,
    }
    return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)


def get_workspace_documents(ws: Dict[str, Any], max_rows: Optional[int] = 500) -> List[Any]:
    """
    Loads LangChain Documents for whatever dataset or file is currently active
    in the Web UI workspace (CSV, Excel, SQLite, or cleaned in-memory DataFrame).
    """
    df = _require_df(ws)
    if df is None:
        return []
    return load_documents_from_source(
        source=ws.get("source_path"),
        df=df,
        source_name=ws.get("filename") or "active_dataset",
        table_name=ws.get("table_name"),
        max_rows=max_rows,
        is_modified=bool(ws.get("undo_stack")),
    )


async def rag_documents_api(request: Request) -> Response:
    """Returns RAG Documents loaded from the currently active web workspace dataset."""
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    try:
        max_rows = int(request.query_params.get("max_rows", "500"))
    except ValueError:
        max_rows = 500
    try:
        limit = max(1, min(50, int(request.query_params.get("limit", "10"))))
    except ValueError:
        limit = 10

    try:
        docs = get_workspace_documents(ws, max_rows=max_rows)
        schema_count = sum(1 for d in docs if d.metadata.get("doc_kind") == "schema")
        row_count = sum(1 for d in docs if d.metadata.get("doc_kind") == "row")
        sample_docs = [
            {
                "page_content": d.page_content,
                "metadata": _json_safe(d.metadata),
            }
            for d in docs[:limit]
        ]
        payload = {
            "filename": ws.get("filename"),
            "source_path": str(ws["source_path"]) if ws.get("source_path") else None,
            "is_modified": bool(ws.get("undo_stack")),
            "total_documents": len(docs),
            "schema_documents": schema_count,
            "row_documents": row_count,
            "sample_documents": sample_docs,
        }
        return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)
    except Exception as exc:
        return JSONResponse({"error": f"Failed to load RAG documents: {exc}"}, status_code=400)


async def datasets_timeline_api(request: Request) -> Response:
    """Returns the structured cleaning step timeline and current Health Score delta."""
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    timeline = ws.get("timeline", [])
    if not timeline:
        _init_timeline(ws, df, ws.get("filename") or "dataset")
        timeline = ws["timeline"]

    first = timeline[0]
    latest = timeline[-1]
    payload = {
        "filename": ws.get("filename"),
        "total_steps": len(timeline),
        "cleaning_steps": max(0, len(timeline) - 1),
        "can_undo": len(ws.get("undo_stack", [])) > 0,
        "can_reset": ws.get("original_df") is not None and len(ws.get("undo_stack", [])) > 0,
        "overall_health_delta": round(latest["health_score"] - first["health_score"], 1),
        "original_health_score": first["health_score"],
        "original_health_grade": first["health_grade"],
        "current_health_score": latest["health_score"],
        "current_health_grade": latest["health_grade"],
        "steps": _json_safe(timeline),
    }
    return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)


def _compute_numeric_column_diff(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    column: Optional[str] = None,
) -> tuple[List[Dict[str, Any]], Optional[str]]:
    """Computes summary stat deltas for shared numeric columns."""
    shared_cols = [
        c for c in before_df.columns
        if c in after_df.columns
        and pd.api.types.is_numeric_dtype(before_df[c])
        and pd.api.types.is_numeric_dtype(after_df[c])
    ]
    deltas: List[Dict[str, Any]] = []
    chosen_col = column if (column and column in shared_cols) else None

    for col in shared_cols:
        s_before = before_df[col].dropna()
        s_after = after_df[col].dropna()
        mean_b = float(s_before.mean()) if len(s_before) else None
        mean_a = float(s_after.mean()) if len(s_after) else None
        med_b = float(s_before.median()) if len(s_before) else None
        med_a = float(s_after.median()) if len(s_after) else None
        std_b = float(s_before.std()) if len(s_before) > 1 else None
        std_a = float(s_after.std()) if len(s_after) > 1 else None
        null_b = int(before_df[col].isna().sum())
        null_a = int(after_df[col].isna().sum())
        changed = (
            null_b != null_a
            or (mean_b is not None and mean_a is not None and abs(mean_a - mean_b) > 1e-9)
            or (std_b is not None and std_a is not None and abs(std_a - std_b) > 1e-9)
            or len(s_before) != len(s_after)
        )
        deltas.append(
            {
                "column": str(col),
                "changed": bool(changed),
                "missing_before": null_b,
                "missing_after": null_a,
                "missing_delta": null_a - null_b,
                "mean_before": round(mean_b, 4) if mean_b is not None else None,
                "mean_after": round(mean_a, 4) if mean_a is not None else None,
                "median_before": round(med_b, 4) if med_b is not None else None,
                "median_after": round(med_a, 4) if med_a is not None else None,
                "std_before": round(std_b, 4) if std_b is not None else None,
                "std_after": round(std_a, 4) if std_a is not None else None,
            }
        )
        if chosen_col is None and changed:
            chosen_col = str(col)

    if chosen_col is None and shared_cols:
        chosen_col = str(shared_cols[0])
    return deltas, chosen_col


async def datasets_diff_api(request: Request) -> Response:
    """Compares two timeline snapshots and returns hygiene, shape, and numeric distribution deltas."""
    ws_id, ws, is_new = _get_workspace(request)
    df = _require_df(ws)
    if df is None:
        return JSONResponse({"error": "No active dataset loaded."}, status_code=400)

    timeline = ws.get("timeline", [])
    snapshots = ws.get("snapshots", [])
    if not timeline or not snapshots:
        _init_timeline(ws, df, ws.get("filename") or "dataset")
        timeline = ws["timeline"]
        snapshots = ws["snapshots"]

    n = len(snapshots)
    try:
        from_idx = int(request.query_params.get("from", "0"))
    except ValueError:
        from_idx = 0
    try:
        to_idx = int(request.query_params.get("to", "-1"))
    except ValueError:
        to_idx = -1

    if from_idx < 0:
        from_idx = n + from_idx
    if to_idx < 0:
        to_idx = n + to_idx

    if not (0 <= from_idx < n) or not (0 <= to_idx < n):
        return JSONResponse(
            {"error": f"Invalid snapshot indices (valid range: 0..{n - 1})."},
            status_code=400,
        )

    before_df = snapshots[from_idx]
    after_df = snapshots[to_idx]
    before_meta = _compute_snapshot_metrics(before_df)
    after_meta = _compute_snapshot_metrics(after_df)

    req_col = request.query_params.get("column") or None
    column_deltas, chosen_col = _compute_numeric_column_diff(before_df, after_df, column=req_col)

    distribution = None
    if chosen_col and chosen_col in before_df.columns and chosen_col in after_df.columns:
        b_vals = before_df[chosen_col].dropna().to_numpy(dtype=float)
        a_vals = after_df[chosen_col].dropna().to_numpy(dtype=float)
        combined = np.concatenate([b_vals, a_vals]) if (len(b_vals) + len(a_vals)) > 0 else np.array([])
        if len(combined) > 0:
            bins = 15
            edges = np.linspace(float(combined.min()), float(combined.max()), bins + 1)
            if edges[0] == edges[-1]:
                edges = np.array([edges[0] - 0.5, edges[-1] + 0.5])
            b_hist, _ = np.histogram(b_vals, bins=edges)
            a_hist, _ = np.histogram(a_vals, bins=edges)
            labels = [f"{round(float(edges[i]), 2)}–{round(float(edges[i + 1]), 2)}" for i in range(len(edges) - 1)]
            distribution = {
                "column": chosen_col,
                "labels": labels,
                "before_counts": [int(x) for x in b_hist],
                "after_counts": [int(x) for x in a_hist],
            }

    payload = {
        "from_index": from_idx,
        "to_index": to_idx,
        "from_label": timeline[from_idx]["label"],
        "to_label": timeline[to_idx]["label"],
        "before": _json_safe(before_meta),
        "after": _json_safe(after_meta),
        "delta": {
            "rows": after_meta["rows"] - before_meta["rows"],
            "cols": after_meta["cols"] - before_meta["cols"],
            "missing_cells": after_meta["missing_cells"] - before_meta["missing_cells"],
            "duplicates": after_meta["duplicates"] - before_meta["duplicates"],
            "health_score": round(after_meta["health_score"] - before_meta["health_score"], 1),
        },
        "column_deltas": _json_safe(column_deltas),
        "changed_columns_count": sum(1 for c in column_deltas if c["changed"]),
        "distribution": _json_safe(distribution),
    }
    return _with_ws_cookie(JSONResponse(payload), ws_id, is_new)


routes = [
    Route("/", index_page, methods=["GET"]),
    Route("/vendor/plotly.min.js", vendor_plotly_js, methods=["GET"]),
    Route("/api/datasets", list_datasets_api, methods=["GET"]),
    Route("/api/datasets/select", select_dataset_api, methods=["POST"]),
    Route("/api/datasets/upload", upload_dataset_api, methods=["POST"]),
    Route("/api/datasets/unload", unload_dataset_api, methods=["POST"]),
    Route("/api/datasets/undo", undo_dataset_api, methods=["POST"]),
    Route("/api/datasets/reset", reset_dataset_api, methods=["POST"]),
    Route("/api/datasets/timeline", datasets_timeline_api, methods=["GET"]),
    Route("/api/datasets/diff", datasets_diff_api, methods=["GET"]),
    Route("/api/eda/overview", eda_overview_api, methods=["GET"]),
    Route("/api/eda/preview", eda_preview_api, methods=["GET"]),
    Route("/api/eda/preview_csv", eda_preview_csv_api, methods=["GET"]),
    Route("/api/eda/distribution", eda_distribution_api, methods=["GET"]),
    Route("/api/eda/outliers", eda_outliers_api, methods=["GET"]),
    Route("/api/eda/correlations", eda_correlations_api, methods=["GET"]),
    Route("/api/eda/clean/impute", eda_impute_api, methods=["POST"]),
    Route("/api/eda/clean/deduplicate", eda_deduplicate_api, methods=["POST"]),
    Route("/api/eda/clean/outliers", eda_outliers_clean_api, methods=["POST"]),
    Route("/api/export/download", export_download_api, methods=["GET"]),
    Route("/api/export/save", export_save_api, methods=["POST"]),
    Route("/api/viz/meta", viz_meta_api, methods=["GET"]),
    Route("/api/viz/build", viz_build_api, methods=["POST"]),
    Route("/api/viz/export_html", viz_export_html_api, methods=["POST"]),
    Route("/api/agent/context", agent_context_api, methods=["GET"]),
    Route("/api/agent/run", agent_run_api, methods=["POST"]),
    Route("/api/rag/documents", rag_documents_api, methods=["GET"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
