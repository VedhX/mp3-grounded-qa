"""Shared fakes for the offline tests. OpenAI is replaced by a deterministic bag-of-words hash
embedder plus a scriptable chat reply, and Qdrant runs in memory. These verify plumbing, not the
quality of real embeddings or answers: `python mp3_grounded_qa.py eval` is the real check.

An autouse guard keeps every test away from real services, even when a real .env (with a real key
and QDRANT_URL) sits next to the tests: no real OpenAI client can be built, and any Qdrant client a
test creates without the fixtures below is an embedded one in a temp directory."""
import hashlib
import math
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient

from config.settings import CORPUS_DIR, EMBEDDING_DIM
from src.rag import chunking, document_loader, embeddings, vector_store


def fake_vector(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    vec = [0.0] * dim
    for token in re.findall(r"[a-z']{3,}", text.lower()):
        vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class FakeOpenAI:
    """`chat_reply` is the model's text: a string, or a function of the chat messages."""

    def __init__(self, chat_reply="canned answer [1]"):
        self.chat_reply = chat_reply
        self.embed_calls: list[list[str]] = []
        self.chat_calls: list[dict] = []
        self.embeddings = SimpleNamespace(create=self._embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    def _embed(self, model, input):
        self.embed_calls.append(list(input))
        data = [SimpleNamespace(index=i, embedding=fake_vector(t)) for i, t in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)))  # out of order on purpose

    def _chat(self, **kwargs):
        self.chat_calls.append(kwargs)
        reply = self.chat_reply(kwargs["messages"]) if callable(self.chat_reply) else self.chat_reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


@pytest.fixture(autouse=True)
def isolate_from_real_services(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to build a real OpenAI client")

    monkeypatch.setattr(embeddings, "OpenAI", refuse)
    monkeypatch.setattr(embeddings, "_client", None)
    monkeypatch.setattr(vector_store.settings, "QDRANT_URL", "")
    monkeypatch.setattr(vector_store, "LOCAL_QDRANT_PATH", tmp_path / "qdrant")
    monkeypatch.setattr(vector_store, "_client", None)


@pytest.fixture
def fake_openai():
    fake = FakeOpenAI()
    with patch.object(embeddings, "get_openai", return_value=fake):
        yield fake


@pytest.fixture
def memory_qdrant():
    client = QdrantClient(":memory:")
    with patch.object(vector_store, "get_qdrant", return_value=client):
        yield client


@pytest.fixture
def ingested(fake_openai, memory_qdrant):
    chunks = real_chunks()
    vector_store.setup_collection()
    vector_store.ingest_chunks(chunks)
    return chunks


def real_chunks():
    return [c for doc in document_loader.load_corpus(CORPUS_DIR) for c in chunking.chunk_document(doc)]


def make_doc(text: str, title: str = "Test Story") -> dict:
    return {"source": "test.txt", "title": title, "text": f"{title}\n\n{text}"}


def make_chunk(source="01.txt", score=0.9, title="Story One", section="Section A", text="some text") -> dict:
    return {"source": source, "title": title, "section": section, "text": text, "score": score}
