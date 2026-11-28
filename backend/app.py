"""FastAPI application for SmartOps Local RAG API.

Exposes a /analyze endpoint that delegates to ask_smartops.
Empty text is rejected with HTTP 422; unhandled errors return HTTP 500
without leaking internal details.

``ask_smartops`` is imported at module level so tests can monkeypatch it via
``monkeypatch.setattr(api, "ask_smartops", mock_fn)``.
``LOGGER`` is imported at module level so tests can patch ``api.LOGGER.error``.
"""

import sys as _sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .logger import LOGGER
from .rag_core import ask_smartops  # noqa: F401 – exposed for monkeypatching

app = FastAPI(title="SmartOps Local RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    text: str


@app.get("/")
def home() -> dict:
    """Health-check endpoint."""
    return {"message": "SmartOps Local RAG API is running", "status": "ok"}


@app.post("/analyze")
async def analyze_text(request: QuestionRequest) -> JSONResponse:
    """Answer a question using the RAG backend.

    Returns HTTP 422 for empty text; HTTP 500 on unexpected errors.
    """
    # Resolve through module so tests can monkeypatch api.ask_smartops
    _this = _sys.modules[__name__]
    _ask = _this.ask_smartops

    question = request.text.strip()
    if not question:
        return JSONResponse(status_code=422, content={"error": "Text is empty."})

    try:
        result = _ask(question)
        return JSONResponse(status_code=200, content=result)
    except Exception as exc:  # noqa: BLE001
        LOGGER.error("Unhandled error in /analyze: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500, content={"error": "Unable to process request."}
        )
