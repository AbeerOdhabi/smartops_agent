"""API endpoint tests for SmartOps Agent.

Calls FastAPI endpoint handler functions directly (without an HTTP transport)
to avoid compatibility issues between starlette 1.x and httpx 0.28.

Each test:
- Imports the backend.app module to get the endpoint functions and LOGGER.
- Uses monkeypatch to replace ask_smartops with a lightweight mock.
- Calls the async handler with asyncio.run() and inspects the JSONResponse.
"""

import asyncio
import os
import sys
from unittest.mock import MagicMock

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, repo_root)

import backend.app as api


def _run(coro):
    """Run a coroutine synchronously."""
    return asyncio.run(coro)


class _Req:
    """Minimal stub for QuestionRequest."""

    def __init__(self, text: str) -> None:
        self.text = text


# ---------------------------------------------------------------------------
# GET /  (home)
# ---------------------------------------------------------------------------


def test_home():
    result = api.home()
    assert result["status"] == "ok"
    assert "SmartOps" in result["message"]


# ---------------------------------------------------------------------------
# POST /analyze – success path
# ---------------------------------------------------------------------------


def test_analyze_success(monkeypatch):
    calls = []

    def mock_rag(question: str):
        calls.append(question)
        return {"answer": "Mock answer", "sources": ["doc1"]}

    monkeypatch.setattr(api, "ask_smartops", mock_rag)

    response = _run(api.analyze_text(_Req("  Test question  ")))
    assert response.status_code == 200
    assert response.body  # JSON body must be non-empty
    import json

    body = json.loads(response.body)
    assert body["answer"] == "Mock answer"
    assert calls == ["Test question"]


# ---------------------------------------------------------------------------
# POST /analyze – empty text must return 422
# ---------------------------------------------------------------------------


def test_analyze_empty_text(monkeypatch):
    def unexpected_call(question: str):
        raise AssertionError("RAG must not run for empty text")

    monkeypatch.setattr(api, "ask_smartops", unexpected_call)

    response = _run(api.analyze_text(_Req("   ")))
    assert response.status_code == 422
    import json

    body = json.loads(response.body)
    assert body["error"] == "Text is empty."


# ---------------------------------------------------------------------------
# POST /analyze – internal error must return 500 without leaking details
# ---------------------------------------------------------------------------


def test_analyze_internal_error(monkeypatch):
    def fail(question: str):
        raise RuntimeError("private internal details")

    mock_logger = MagicMock()
    monkeypatch.setattr(api, "ask_smartops", fail)
    monkeypatch.setattr(api, "LOGGER", mock_logger)

    response = _run(api.analyze_text(_Req("Test question")))
    assert response.status_code == 500
    import json

    body = json.loads(response.body)
    assert body == {"error": "Unable to process request."}
    # Logger must have been called (not silently swallowed)
    mock_logger.error.assert_called_once()
    # The raw exception message must NOT appear in the response body
    assert "private internal details" not in response.body.decode()
