"""
Embedding Model Wrappers.
A thin layer over OpenAI's embedding API. It batches inputs, keeps the output in input order, and
retries transient failures (rate limits, network errors, 5xx) with exponential backoff. It also
owns the shared OpenAI client, which the generator reuses for chat completions.

Functions:
- get_openai(): Returns the shared OpenAI client (key / base URL come from config.settings).
- with_retries(call): Runs an API call, retrying transient errors.
- embed_texts(texts): Returns a list of vectors, one per input string, in the same order.
- get_embedding(text): Returns the embedding vector for a single string.
"""

from __future__ import annotations

import time
from typing import Callable, TypeVar

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

from config.logging_config import setup_logger
from config.settings import EMBED_BATCH_SIZE, EMBEDDING_MODEL, settings

logger = setup_logger(__name__)

T = TypeVar("T")
_client: OpenAI | None = None


def get_openai() -> OpenAI:
    """Lazily build the OpenAI client, so importing this module needs no credentials."""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=settings.OPENAI_API_KEY or None,
            base_url=settings.OPENAI_BASE_URL or None,
        )
    return _client


def with_retries(call: Callable[[], T], attempts: int = 4, base_delay: float = 1.0) -> T:
    """Retry transient OpenAI failures (rate limit, network, 5xx) with exponential backoff."""
    for attempt in range(attempts):
        try:
            return call()
        except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as error:
            if attempt == attempts - 1:
                raise
            delay = base_delay * 2 ** attempt
            logger.warning("%s from OpenAI; retrying in %.0fs", type(error).__name__, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts. Returns 1536-dim float vectors in the same order as the inputs."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        response = with_retries(lambda: get_openai().embeddings.create(model=EMBEDDING_MODEL, input=batch))
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
    return vectors


def get_embedding(text: str) -> list[float]:
    return embed_texts([text])[0]
