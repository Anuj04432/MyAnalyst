"""
Unit and integration tests for the login-free Starlette Web UI (web_app.py).
Verifies direct access without authentication, dataset loading, EDA endpoints,
cleaning/undo/reset flows, export endpoints, visualization JSON generation,
and sandbox execution.
"""

import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import web_app


def _asgi_call(
    method: str,
    path: str,
    query: Optional[Dict[str, str]] = None,
    json_body: Any = None,
    raw_body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
    cookies: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    """Invokes the Starlette ASGI app directly without requiring httpx."""
    req_headers: List[Tuple[bytes, bytes]] = []
    if headers:
        for k, v in headers.items():
            req_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))
    if cookies:
        cookie_str = "; ".join(f"{k}={v}" for k, v in cookies.items())
        req_headers.append((b"cookie", cookie_str.encode("latin-1")))

    body_bytes = b""
    if json_body is not None:
        body_bytes = json.dumps(json_body).encode("utf-8")
        req_headers.append((b"content-type", b"application/json"))
    elif raw_body is not None:
        body_bytes = raw_body

    query_string = urlencode(query or {}).encode("latin-1")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": query_string,
        "headers": req_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }

    sent = False
    status_code = 500
    resp_headers: Dict[str, str] = {}
    resp_chunks: List[bytes] = []

    async def receive() -> Dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: Dict[str, Any]) -> None:
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = message["status"]
            resp_headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))

    asyncio.run(web_app.app(scope, receive, send))
    return status_code, resp_headers, b"".join(resp_chunks)


def _extract_ws_cookie(headers: Dict[str, str]) -> Dict[str, str]:
    set_cookie = headers.get("set-cookie", "")
    if "myanalyst_ws=" in set_cookie:
        val = set_cookie.split("myanalyst_ws=", 1)[1].split(";", 1)[0]
        return {"myanalyst_ws": val}
    return {}


@pytest.fixture(autouse=True)
def clear_workspaces():
    web_app._WORKSPACES.clear()
    yield
    web_app._WORKSPACES.clear()


def test_index_renders_without_login():
    """Home page serves the workbench directly with no authentication gate."""
    status, headers, body = _asgi_call("GET", "/")
    assert status == 200
    html = body.decode("utf-8")
    assert "MyAnalyst" in html
    assert "Exploratory analysis" in html
    assert "Sign In" not in html
    assert "Create Account" not in html


def test_static_assets_and_plotly_bundle():
    """Static CSS, JS, SVG tiles, and offline Plotly bundle all resolve."""
    for path in (
        "/static/app.css",
        "/static/tokens.css",
        "/static/base.css",
        "/static/app.js",
        "/static/cotton.svg",
        "/static/felt.svg",
        "/vendor/plotly.min.js",
    ):
        status, _, body = _asgi_call("GET", path)
        assert status == 200, f"Expected 200 for {path}, got {status}"
        assert len(body) > 50


def test_list_and_select_sample_dataset():
    """Datasets endpoint lists samples and loads a sample dataset cleanly."""
    status, headers, body = _asgi_call("GET", "/api/datasets")
    assert status == 200
    cookies = _extract_ws_cookie(headers)
    data = json.loads(body)
    assert len(data["samples"]) > 0
    assert data["active"]["loaded"] is False

    sample_name = data["samples"][0]
    status, _, sel_body = _asgi_call(
        "POST",
        "/api/datasets/select",
        json_body={"source": "sample", "filename": sample_name},
        cookies=cookies,
    )
    assert status == 200
    sel_data = json.loads(sel_body)
    assert sel_data["active"]["loaded"] is True
    assert sel_data["active"]["filename"] == sample_name
    assert sel_data["active"]["rows"] > 0


def test_eda_overview_preview_cleaning_and_undo():
    """EDA profiling, preview search, auto imputation, and undo/reset work end-to-end."""
    # Load sample with known data
    status, headers, list_body = _asgi_call("GET", "/api/datasets")
    cookies = _extract_ws_cookie(headers)
    sample_name = json.loads(list_body)["samples"][0]

    _asgi_call(
        "POST",
        "/api/datasets/select",
        json_body={"source": "sample", "filename": sample_name},
        cookies=cookies,
    )

    # Overview
    status, _, ov_body = _asgi_call("GET", "/api/eda/overview", cookies=cookies)
    assert status == 200
    ov = json.loads(ov_body)
    assert "health" in ov and "kpis" in ov and "dictionary" in ov

    # Preview
    status, _, prev_body = _asgi_call(
        "GET",
        "/api/eda/preview",
        query={"page": "1", "page_size": "10"},
        cookies=cookies,
    )
    assert status == 200
    prev = json.loads(prev_body)
    assert len(prev["rows"]) <= 10

    # Auto imputation & Undo
    status, _, imp_body = _asgi_call(
        "POST",
        "/api/eda/clean/impute",
        json_body={"scope": "auto"},
        cookies=cookies,
    )
    assert status == 200
    assert json.loads(imp_body)["active"]["can_undo"] is True

    status, _, undo_body = _asgi_call("POST", "/api/datasets/undo", cookies=cookies)
    assert status == 200
    assert json.loads(undo_body)["active"]["can_undo"] is False


def test_viz_recommendations_and_chart_build():
    """Visualization metadata and Plotly JSON figure construction succeed."""
    status, headers, list_body = _asgi_call("GET", "/api/datasets")
    cookies = _extract_ws_cookie(headers)
    sample_name = json.loads(list_body)["samples"][0]

    _asgi_call(
        "POST",
        "/api/datasets/select",
        json_body={"source": "sample", "filename": sample_name},
        cookies=cookies,
    )

    status, _, meta_body = _asgi_call("GET", "/api/viz/meta", cookies=cookies)
    assert status == 200
    meta = json.loads(meta_body)
    assert len(meta["available_charts"]) > 0
    assert len(meta["recommendations"]) > 0

    first_rec = meta["recommendations"][0]
    status, _, chart_body = _asgi_call(
        "POST",
        "/api/viz/build",
        json_body=first_rec,
        cookies=cookies,
    )
    assert status == 200
    chart = json.loads(chart_body)
    assert "figure" in chart and "data" in chart["figure"]


def test_export_and_sandbox_execution():
    """CSV export and sandboxed Python code execution work against active df."""
    status, headers, list_body = _asgi_call("GET", "/api/datasets")
    cookies = _extract_ws_cookie(headers)
    sample_name = json.loads(list_body)["samples"][0]

    _asgi_call(
        "POST",
        "/api/datasets/select",
        json_body={"source": "sample", "filename": sample_name},
        cookies=cookies,
    )

    # CSV download
    status, dl_headers, dl_body = _asgi_call(
        "GET",
        "/api/export/download",
        query={"format": "csv"},
        cookies=cookies,
    )
    assert status == 200
    assert "text/csv" in dl_headers.get("content-type", "")
    assert len(dl_body) > 0

    # Sandbox valid execution
    status, _, run_body = _asgi_call(
        "POST",
        "/api/agent/run",
        json_body={"mode": "code", "code": "result_df = df.head(3)\nresult = len(df)"},
        cookies=cookies,
    )
    assert status == 200
    res = json.loads(run_body)
    assert res["success"] is True
    assert len(res["result_df"]["rows"]) == 3
    assert res["result"] > 0

    # Sandbox security block
    status, _, bad_body = _asgi_call(
        "POST",
        "/api/agent/run",
        json_body={"mode": "code", "code": "import os\nos.listdir('.')"},
        cookies=cookies,
    )
    assert status == 200
    bad = json.loads(bad_body)
    assert bad["success"] is False
    assert "Security Violation" in bad["error"]


def test_upload_correlations_and_nl_self_repair(tmp_path, monkeypatch):
    """Multipart upload, correlations endpoint, and NL self-repair loop work end-to-end."""
    # Redirect UPLOAD_DIR to tmp_path so tests don't pollute data/uploaded
    import utils.history as hist_mod
    monkeypatch.setattr(hist_mod, "UPLOAD_DIR", tmp_path)

    csv_content = b"x,y,category\n1,10,A\n2,20,B\n3,30,A\n4,40,B\n"
    boundary = "----TestBoundary123"
    multipart_body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="test_upload.csv"\r\n'
        "Content-Type: text/csv\r\n\r\n"
    ).encode("utf-8") + csv_content + f"\r\n--{boundary}--\r\n".encode("utf-8")

    status, headers, up_body = _asgi_call(
        "POST",
        "/api/datasets/upload",
        raw_body=multipart_body,
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
    )
    assert status == 200
    cookies = _extract_ws_cookie(headers)
    up_data = json.loads(up_body)
    assert up_data["active"]["filename"] == "test_upload.csv"
    assert up_data["active"]["rows"] == 4

    # Correlations endpoint
    status, _, corr_body = _asgi_call(
        "GET",
        "/api/eda/correlations",
        query={"method": "pearson", "threshold": "0.5", "top_n": "5", "target": "y"},
        cookies=cookies,
    )
    assert status == 200
    corr_data = json.loads(corr_body)
    assert corr_data["figure"] is not None
    assert len(corr_data["top_pairs"]["rows"]) == 1

    # Mock LLM responses: first response raises KeyError, second self-repairs
    responses = iter([
        (
            "<thought>Wrong column</thought>\n```python\nresult_df = df[['missing_col']]\n```\n<summary>Initial</summary>",
            None,
        ),
        (
            "<thought>Use valid column y</thought>\n```python\nresult = float(df['y'].mean())\n```\n<summary>Mean of y is 25.0</summary>",
            None,
        ),
    ])
    monkeypatch.setattr(web_app, "_call_llm_text", lambda prompt: next(responses))

    status, _, nl_body = _asgi_call(
        "POST",
        "/api/agent/run",
        json_body={"mode": "nl", "prompt": "What is the mean of y?", "history": []},
        cookies=cookies,
    )
    assert status == 200
    nl = json.loads(nl_body)
    assert nl["success"] is True
    assert nl["result"] == 25.0
    assert "Mean of y is 25.0" in nl["summary"]


def test_timeline_and_snapshot_diff_endpoints():
    """Cleaning timeline tracks actions, health score deltas, undo, and reset."""
    csv_bytes = (
        b"name,score,city\n"
        b"alice,10,NYC\n"
        b"bob,,LA\n"
        b"alice,10,NYC\n"
        b"carol,30,SF\n"
    )
    boundary = "----MyAnalystTimelineTest"
    multipart_body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="timeline_test.csv"\r\n'
        f"Content-Type: text/csv\r\n\r\n"
    ).encode("utf-8") + csv_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    status, headers, up_body = _asgi_call(
        "POST",
        "/api/datasets/upload",
        raw_body=multipart_body,
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
    )
    assert status == 200
    cookies = _extract_ws_cookie(headers)
    assert json.loads(up_body)["active"]["timeline_steps"] == 1

    # Step 1: auto impute
    status, _, _ = _asgi_call(
        "POST",
        "/api/eda/clean/impute",
        json_body={"scope": "auto"},
        cookies=cookies,
    )
    assert status == 200

    # Step 2: deduplicate
    status, _, _ = _asgi_call(
        "POST",
        "/api/eda/clean/deduplicate",
        json_body={"keep": "first"},
        cookies=cookies,
    )
    assert status == 200

    # Check timeline
    status, _, tl_body = _asgi_call("GET", "/api/datasets/timeline", cookies=cookies)
    assert status == 200
    tl = json.loads(tl_body)
    assert tl["total_steps"] == 3
    assert tl["cleaning_steps"] == 2
    assert [s["action"] for s in tl["steps"]] == ["load", "impute", "deduplicate"]
    assert tl["overall_health_delta"] >= 0

    # Check diff between original (0) and current (-1)
    status, _, diff_body = _asgi_call(
        "GET",
        "/api/datasets/diff",
        query={"from": "0", "to": "-1"},
        cookies=cookies,
    )
    assert status == 200
    diff = json.loads(diff_body)
    assert diff["from_index"] == 0
    assert diff["to_index"] == 2
    assert diff["delta"]["rows"] == -1
    assert diff["delta"]["missing_cells"] == -1
    assert diff["delta"]["duplicates"] == -1
    assert diff["distribution"] is not None
    assert diff["distribution"]["column"] == "score"

    # Undo pops one step
    status, _, undo_body = _asgi_call("POST", "/api/datasets/undo", cookies=cookies)
    assert status == 200
    assert json.loads(undo_body)["active"]["timeline_steps"] == 2

    # Reset restores baseline timeline
    status, _, reset_body = _asgi_call("POST", "/api/datasets/reset", cookies=cookies)
    assert status == 200
    assert json.loads(reset_body)["active"]["timeline_steps"] == 1

    # Invalid snapshot index returns 400
    status, _, _ = _asgi_call(
        "GET",
        "/api/datasets/diff",
        query={"from": "0", "to": "99"},
        cookies=cookies,
    )
    assert status == 400
