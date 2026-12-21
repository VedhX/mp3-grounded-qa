"""
Core Retrieval Logic.
Takes a user query, embeds it, and fetches the most relevant chunks from the vector store using
dense (cosine) similarity search. It also owns the abstention gate: whether the best retrieved chunk
is relevant enough to ground an answer at all.

Functions:
- retrieve(query, k): Returns the top-k chunks for a query, best first, each with its score.
- should_abstain(chunks, threshold): True when there is no sufficiently-relevant chunk.
"""

from __future__ import annotations

from typing import Any

from config.settings import RETRIEVAL_THRESHOLD, TOP_K
from src.rag import embeddings, vector_store
from src.schemas.rag import RetrievalResult


def retrieve(query: str, k: int = TOP_K) -> list[RetrievalResult]:
    """Retrieve top-k chunks for a query. Each result is the chunk dict plus `score`."""
    vector_store.require_collection()
    return vector_store.search(embeddings.get_embedding(query), top_k=k)


def should_abstain(chunks: list[dict[str, Any]], threshold: float = RETRIEVAL_THRESHOLD) -> bool:
    """Abstain when there is no sufficiently-relevant chunk to ground an answer.

    True when nothing was retrieved, or when the best chunk scores below `threshold`. A chunk
    scoring exactly `threshold` is relevant enough to answer from."""
    if not chunks:
        return True
    return max(chunk.get("score", 0.0) for chunk in chunks) < threshold
