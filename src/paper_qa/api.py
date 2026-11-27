"""Read-only HTTP API for the research-paper RAG pipeline.

Routes:
    GET  /health  Liveness. Never touches Chroma or the models.
    POST /query   Q&A or two-paper comparison. Requires the X-API-Key header.

The API is a thin HTTP layer: Pydantic validates input/output, FastAPI handles
routing and authentication dependencies, and ``run_query`` delegates the RAG
workflow to the application service.

Run locally:
    PAPER_QA_API_KEY=dev uv run uvicorn paper_qa.api:app --port 8000
"""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from paper_qa.bootstrap import run_query
from paper_qa.infrastructure.vectorstore import (
    get_embedding_model,
    get_vectorstore,
)

logger = logging.getLogger("paper_qa.api")

API_KEY_ENV = "PAPER_QA_API_KEY"


def _configured_api_key() -> str | None:
    """Return the server's API key, or ``None`` if it is unset or empty."""
    return os.getenv(API_KEY_ENV) or None


def warm_up() -> None:
    """Load the embedding model and open Chroma before serving traffic.

    Doing this once at startup avoids a slow first request and avoids two
    concurrent first requests both loading the model (the lazy singletons
    in vectorstore.py are not locked).
    """

    get_embedding_model().embed_query("warm-up")
    get_vectorstore()

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """Validate startup configuration and initialize models/storage once.

    FastAPI runs this context manager before accepting requests. If startup
    succeeds, ``yield`` allows the server to run; code after it would run
    during shutdown.
    """
    if _configured_api_key() is None:
        # Fail fast: a deployed API without its secret must not start.
        raise RuntimeError(f"{API_KEY_ENV} is not set")

    warm_up()
    logger.info("Warm-up complete")
    yield


app = FastAPI(
    title="Research Paper RAG API",
    version="0.1.0",
    lifespan=lifespan,
)


def require_api_key(
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """Reject requests without the configured ``X-API-Key`` header.

    FastAPI converts the ``x_api_key`` parameter to the HTTP header name
    ``X-API-Key``. The function is attached as a dependency to protected routes.
    """
    expected = _configured_api_key()

    if expected is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API key is not configured on the server.",
        )

    # compare_digest avoids leaking the key through response timing.
    if x_api_key is None or not secrets.compare_digest(
        x_api_key.encode(), expected.encode()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key.",
        )


class QueryRequest(BaseModel):
    """Validated JSON body accepted by ``POST /query``."""

    # Pydantic enforces length limits; query() separately rejects whitespace.
    question: str = Field(min_length=1, max_length=2000)
    papers: list[str] = Field(
        default_factory=list,
        max_length=2,
        description=(
            "Zero papers: automatic routing. One: single-paper Q&A. "
            "Two: comparison."
        ),
    )


class Source(BaseModel):
    """One retrieved evidence passage included with an answer."""

    paper: str
    page: int | str
    section: str | None = None
    text: str


class QueryResponse(BaseModel):
    """JSON result returned by ``POST /query``."""

    answer: str
    sources: list[Source]
    source_heading: str


class HealthResponse(BaseModel):
    """Small response schema for the liveness endpoint."""

    status: str


@app.get("/health")
def health() -> HealthResponse:
    """Report that the HTTP process is running without touching dependencies."""
    return HealthResponse(status="ok")


@app.post(
    "/query",
    dependencies=[Depends(require_api_key)],
)
def query(request: QueryRequest) -> QueryResponse:
    """Run Q&A/comparison and serialize the result as a validated response.

    Blank questions receive HTTP 422. Query failures are logged on the server
    and returned as HTTP 502 without exposing provider details.
    """
    # A sync handler: FastAPI runs it in a worker thread, so the blocking
    # embedding/LLM calls don't stall the event loop.
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Question must not be blank.",
        )

    try:
        # The application service handles automatic routing and paper selection.
        result = run_query(
            question=question,
            selected_papers=request.papers,
        )
    except Exception:
        # Keep provider details in server logs, not in the public HTTP response.
        logger.exception("Query failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The query could not be completed.",
        ) from None

    return QueryResponse(
        answer=result.answer,
        sources=[Source.model_validate(s) for s in result.sources],
        source_heading=result.source_heading,
    )
