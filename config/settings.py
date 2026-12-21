"""
Configuration Settings.
Credentials, the Qdrant endpoint and the abstention threshold come from the environment / the .env
file (Pydantic Settings). Everything else (models, chunk sizes, collection name, paths) is a plain
constant below, not an environment variable: a shared .env, for example the capstone's, can then
never change this project's results or point it at another project's Qdrant collection.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute path to the project root (one level up from the config folder)
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = BASE_DIR / ".env"

# --- Paths ---
DATA_DIR = BASE_DIR / "data"
CORPUS_DIR = DATA_DIR / "raw_markdown"
LOCAL_QDRANT_PATH = DATA_DIR / "db" / "qdrant_storage"  # embedded Qdrant, used when QDRANT_URL is unset
ANSWERS_PATH = BASE_DIR / "mp3_answers.md"  # the full answers behind each row of the eval table

# --- Models and vector store ---
COLLECTION_NAME = "mp3_sherlock"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
CHAT_MODEL = "gpt-4o-mini"
TEMPERATURE = 0.0

# --- Chunking ---
TARGET_CHUNK_SIZE = 500  # characters; a hard upper bound for a chunk
CHUNK_OVERLAP = 80  # characters repeated when a chunk breaks mid-paragraph
MIN_CHUNK_SIZE = TARGET_CHUNK_SIZE // 2  # a chunk this full may end at a paragraph boundary

# --- Batching ---
EMBED_BATCH_SIZE = 100
UPSERT_BATCH_SIZE = 64

# What the assistant says when the documents do not support an answer. The system prompt tells
# the model to reply with exactly this text, and answer() treats any reply containing it as an abstention.
ABSTAIN_MESSAGE = "I don't know based on the provided documents."


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = ""  # only needed when the key goes through a proxy
    QDRANT_URL: str = ""  # empty -> embedded on-disk Qdrant
    QDRANT_API_KEY: str = ""
    QDRANT_TIMEOUT: int = 60  # seconds; Qdrant Cloud free tier can take ~60s to wake from sleep

    # Abstain when the best retrieved chunk scores below this (cosine similarity). Tune it from
    # measured scores: `python mp3_grounded_qa.py sweep`, then set it here or in .env.
    RETRIEVAL_THRESHOLD: float = Field(default=0.30, ge=0.0, le=1.0)

    # How many chunks to retrieve for each question. More chunks give the model more to work with,
    # but the abstention gate only looks at the best score, so k does not change what is refused.
    RETRIEVAL_TOP_K: int = Field(default=3, ge=1, le=10)


settings = Settings()
RETRIEVAL_THRESHOLD = settings.RETRIEVAL_THRESHOLD
TOP_K = settings.RETRIEVAL_TOP_K
