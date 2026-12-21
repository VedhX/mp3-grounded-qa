"""
Vector Database Interface.
Manages the Qdrant collection: connecting, (re)creating it, storing chunks with their vectors, and
searching. If QDRANT_URL is set, that server (Qdrant Cloud or Docker) is used; otherwise an
embedded on-disk Qdrant under data/db/qdrant_storage is used, with the same client API.

Functions:
- get_qdrant(): Returns the shared Qdrant client.
- setup_collection(): Creates the collection, dropping any previous version.
- add_documents(chunks, vectors): Upserts chunks with their embeddings.
- ingest_chunks(chunks): Embeds every chunk and stores it.
- require_collection(): Raises a helpful error if nothing has been ingested yet.
- search(query_vector, top_k): Returns the top_k most similar chunks, best first, with scores.
"""

from __future__ import annotations

import atexit
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from config.logging_config import setup_logger
from config.settings import (
    COLLECTION_NAME,
    EMBEDDING_DIM,
    LOCAL_QDRANT_PATH,
    UPSERT_BATCH_SIZE,
    settings,
)
from src.rag import embeddings
from src.schemas.rag import DocumentChunk, RetrievalResult

logger = setup_logger(__name__)

_client: QdrantClient | None = None


def get_qdrant() -> QdrantClient:
    """Lazily build the Qdrant client: a server if QDRANT_URL is set, else embedded on-disk."""
    global _client
    if _client is None:
        if settings.QDRANT_URL:
            _client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY or None,
                timeout=settings.QDRANT_TIMEOUT,
            )
        else:
            logger.info("QDRANT_URL not set - using embedded Qdrant at %s", LOCAL_QDRANT_PATH)
            _client = QdrantClient(path=str(LOCAL_QDRANT_PATH))
    return _client


def close_qdrant() -> None:
    # Closing explicitly avoids a noisy "Python is likely shutting down" traceback that the
    # embedded (on-disk) client otherwise prints from __del__ when the interpreter exits.
    if _client is not None:
        _client.close()


atexit.register(close_qdrant)


def setup_collection() -> None:
    """Create the collection, dropping any previous version so ingest is repeatable."""
    qdrant = get_qdrant()
    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )


def embedding_input(chunk: DocumentChunk) -> str:
    """What actually gets embedded: the chunk text with its story title and section on top."""
    return f"{chunk['title']} — {chunk['section']}\n{chunk['text']}"


def add_documents(chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
    """Upsert chunks with their vectors; the full chunk dict is stored as the payload.

    IDs are derived from (source, chunk_index), so re-adding the same chunk overwrites it."""
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk['source']}#{chunk['chunk_index']}")),
            vector=vector,
            payload=dict(chunk),
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        get_qdrant().upsert(
            collection_name=COLLECTION_NAME,
            points=points[start:start + UPSERT_BATCH_SIZE],
            wait=True,
        )


def ingest_chunks(chunks: list[DocumentChunk]) -> None:
    """Embed every chunk and upsert it into Qdrant."""
    vectors = embeddings.embed_texts([embedding_input(c) for c in chunks])
    add_documents(chunks, vectors)


def require_collection() -> None:
    if not get_qdrant().collection_exists(COLLECTION_NAME):
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' not found — run `python mp3_grounded_qa.py ingest` first."
        )


def search(query_vector: list[float], top_k: int = 3) -> list[RetrievalResult]:
    """Top-k chunks by cosine similarity, best first. Each result is the chunk dict plus `score`,
    rounded to 3 decimals so the score you see is the score the abstention gate compares."""
    hits = get_qdrant().query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    ).points
    return [{**hit.payload, "score": round(float(hit.score), 3)} for hit in hits]
