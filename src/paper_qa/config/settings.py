"""Runtime settings, overridable by environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

_SOURCE_ROOT = Path(__file__).resolve().parents[3]

PROJECT_ROOT = Path(
    os.getenv("PAPER_QA_PROJECT_ROOT", str(_SOURCE_ROOT))
)

ENV_FILE = Path(
    os.getenv("PAPER_QA_ENV_FILE", str(PROJECT_ROOT / ".env"))
)

# Load .env before reading the settings below so they can come from it too.
# Existing environment variables always win over .env values.
load_dotenv(ENV_FILE)

CHROMA_PERSIST_DIR = Path(
    os.getenv(
        "PAPER_QA_CHROMA_DIR",
        str(PROJECT_ROOT / "chroma_db"),
    )
)

MODEL_CACHE_DIR: str | None = os.getenv("PAPER_QA_MODEL_CACHE_DIR") or None

DEFAULT_CHAT_MODEL = "ollama:qwen3:4b"

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)