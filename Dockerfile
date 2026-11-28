# Pin uv to the version that produced uv.lock.
FROM ghcr.io/astral-sh/uv:0.13.9 AS uv

# ---------------------------------------------------------------------------
# Builder: install locked deps, build the index, download the embedding model.
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS builder

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PAPER_QA_CHROMA_DIR=/app/data/chroma_db \
    PAPER_QA_MODEL_CACHE_DIR=/app/data/models \
    ANONYMIZED_TELEMETRY=False \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app


COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-default-groups --no-cache

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable --no-cache

COPY papers ./papers
RUN /app/.venv/bin/python -m paper_qa.ingest \
        --papers-dir papers --chunker naive --reset

# ---------------------------------------------------------------------------
# Runtime: slim image with only the venv and the data, as a non-root user.
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS runtime

RUN useradd --create-home --uid 10001 app

WORKDIR /app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=builder --chown=app:app /app/data /app/data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PAPER_QA_CHROMA_DIR=/app/data/chroma_db \
    PAPER_QA_MODEL_CACHE_DIR=/app/data/models \
    PAPER_QA_MODEL=openai:gpt-4.1-mini \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    ANONYMIZED_TELEMETRY=False

# Secrets (PAPER_QA_API_KEY, OPENAI_API_KEY) are supplied at runtime only.

USER app

EXPOSE 8000

# /health never touches Chroma or the models. start-period covers the warm-up.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# One worker: each extra worker would load its own copy of the model.
CMD ["uvicorn", "paper_qa.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
