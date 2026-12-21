"""
RAG Core Schemas.
Defines the data structures passed between loader, chunker, retriever, generator and evaluator.
They are TypedDicts, so they are plain dicts at runtime (JSON-friendly, and what Qdrant stores as
payload).

Classes:
- Document: One source file: filename, title, and full text.
- DocumentChunk: A single piece of a document with its story title and section.
- RetrievalResult: A chunk fetched from the vector store with a similarity score.
- Source: One numbered excerpt in the prompt; the [n] markers in an answer map to these.
- CitationCheck: Which [n] markers an answer used, and which ones were fabricated.
- GroundedAnswer: The answer with its citations, retrieval scores and abstention status.
- EvalRow / EvalSummary: One line of the evaluation table, and its four headline rates.
"""

from __future__ import annotations

from typing import TypedDict


class Document(TypedDict):
    source: str
    title: str
    text: str


class DocumentChunk(TypedDict):
    source: str
    title: str
    section: str
    text: str
    chunk_index: int


class RetrievalResult(DocumentChunk):
    score: float


class Source(TypedDict):
    n: int
    source: str
    title: str
    section: str
    score: float


class RetrievedSource(TypedDict):
    source: str
    section: str
    score: float


class CitationCheck(TypedDict):
    used: list[int]
    invalid: list[int]
    has_citation: bool


class GroundedAnswer(TypedDict):
    question: str
    answer: str
    citations: list[Source]
    retrieved_sources: list[RetrievedSource]
    abstained: bool
    abstain_reason: str | None  # "score_gate", "model", or None when the question was answered
    citation_check: CitationCheck
    latency_ms: int


class EvalRow(TypedDict):
    id: str
    type: str  # "answer" or "abstain"
    hit: bool | str
    abstained: bool
    grounded: bool | str
    ok: bool


class EvalSummary(TypedDict):
    n_answerable: int
    n_abstain: int
    retrieval_hit_rate: float | None
    grounded_rate: float | None
    abstention_accuracy: float | None
    hallucination_rate: float | None
