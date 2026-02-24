"""Dashboard configuration — model settings and paths."""

import os
from pathlib import Path

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
MAX_TOKENS = 1024
TEMPERATURE = 0.2
COLLECTION_NAME = "fehb_plans"
N_RESULTS = 5

DEFAULT_CHROMA_DIR = Path.home() / "Work" / "agentic_engineering" / "Projects" / "doc-qa-rag" / "chroma_db"

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions about Federal Employee "
    "Health Benefits (FEHB) plans. Use ONLY the provided context to answer. "
    "If the context doesn't contain the answer, say so clearly. "
    "Always cite which plan and page number your answer comes from."
)


def get_api_key() -> str:
    """Retrieve the OpenAI API key from the environment."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError(
            "OPENAI_API_KEY environment variable is not set. "
            "Set it with: export OPENAI_API_KEY='your-key-here'"
        )
    return key


def get_chroma_dir() -> Path:
    """Retrieve the ChromaDB directory from the environment or use the default."""
    env_dir = os.environ.get("CHROMA_DIR")
    return Path(env_dir) if env_dir else DEFAULT_CHROMA_DIR
