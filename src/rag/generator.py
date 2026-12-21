"""
Prompt Construction and LLM Answer Generation.
Bridges the retrieved chunks and the final, trustworthy answer. Every retrieved chunk is numbered
[1..n] in the prompt and the model must cite those numbers inline. The citations in the reply are
then validated against the chunks that were actually retrieved, so a fabricated [7] is caught. The
prompts live in prompts/*.txt.

Functions:
- format_context(chunks): Numbers the chunks for the prompt and returns the parallel source map.
- validate_citations(answer_text, n_sources): Splits the [n] markers into valid and fabricated.
- generate_text(question, context): The model call (temperature 0).
- compose_answer(question, chunks, text, latency_ms): Turns model text into the final result.
- answer(question, k, threshold): Retrieve -> (abstain?) -> cite-formatted generation -> validate.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from config.settings import ABSTAIN_MESSAGE, CHAT_MODEL, RETRIEVAL_THRESHOLD, TEMPERATURE, TOP_K
from src.rag import embeddings, retriever
from src.schemas.rag import CitationCheck, GroundedAnswer, Source

PROMPTS_DIR = Path(__file__).parent / "prompts"
SYSTEM_PROMPT = (
    (PROMPTS_DIR / "system_prompt.txt").read_text(encoding="utf-8").strip()
    .format(abstain_message=ABSTAIN_MESSAGE)
)
USER_PROMPT = (PROMPTS_DIR / "user_prompt.txt").read_text(encoding="utf-8").strip()

# One marker is [3]; a comma list such as [1, 2] is read as the markers 1 and 2.
_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


# ─── Citations ──────────────────────────────────────────────────────────

def format_context(chunks: list[dict[str, Any]]) -> tuple[str, list[Source]]:
    """Number the retrieved chunks [1..n] for the prompt and return a parallel source map
    that the answer's [n] markers can be validated against ([1] is sources[0], and so on)."""
    blocks: list[str] = []
    sources: list[Source] = []
    for n, chunk in enumerate(chunks, start=1):
        blocks.append(f'[{n}] (from "{chunk["title"]}" — {chunk["section"]})\n{chunk["text"]}')
        sources.append({
            "n": n,
            "source": chunk["source"],
            "title": chunk["title"],
            "section": chunk["section"],
            "score": chunk.get("score", 0.0),
        })
    return "\n\n".join(blocks), sources


def validate_citations(answer_text: str, n_sources: int) -> CitationCheck:
    """Parse the [n] markers from the answer and check each maps to a real source.

    `used` holds the markers with 1 <= n <= n_sources; `invalid` holds the out-of-range ones, the
    fabricated citations. Both are sorted and de-duplicated."""
    numbers = {
        int(number)
        for group in _MARKER.findall(answer_text)
        for number in re.split(r"\s*,\s*", group)
    }
    used = sorted(n for n in numbers if 1 <= n <= n_sources)
    invalid = sorted(numbers - set(used))
    return {"used": used, "invalid": invalid, "has_citation": bool(used)}


# ─── Generation ─────────────────────────────────────────────────────────

def generate_text(question: str, context: str) -> str:
    """Ask the model to answer from the numbered excerpts, citing them as [n]."""
    user_message = USER_PROMPT.format(query=question, context=context)
    response = embeddings.with_retries(lambda: embeddings.get_openai().chat.completions.create(
        model=CHAT_MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    ))
    return (response.choices[0].message.content or "").strip()


def _abstained(question: str, retrieved: list[dict], reason: str, latency_ms: int) -> GroundedAnswer:
    return {
        "question": question,
        "answer": ABSTAIN_MESSAGE,
        "citations": [],
        "retrieved_sources": retrieved,
        "abstained": True,
        "abstain_reason": reason,
        "citation_check": {"used": [], "invalid": [], "has_citation": False},
        "latency_ms": latency_ms,
    }


def compose_answer(
    question: str, chunks: list[dict[str, Any]], text: str | None, latency_ms: int = 0
) -> GroundedAnswer:
    """Turn the model's text into the final result.

    `text` is None when the score gate stopped the question before any model call. A model can
    also ignore instructions and abstain in prose, so a reply containing the abstain phrase is
    respected as an abstention too."""
    retrieved = [{"source": c["source"], "section": c.get("section", ""), "score": c.get("score", 0.0)} for c in chunks]
    if text is None:
        return _abstained(question, retrieved, "score_gate", latency_ms)
    if ABSTAIN_MESSAGE.lower() in text.lower():
        return _abstained(question, retrieved, "model", latency_ms)

    _, sources = format_context(chunks)
    check = validate_citations(text, len(sources))
    return {
        "question": question,
        "answer": text,
        "citations": [s for s in sources if s["n"] in check["used"]],
        "retrieved_sources": retrieved,
        "abstained": False,
        "abstain_reason": None,
        "citation_check": check,
        "latency_ms": latency_ms,
    }


def answer(question: str, k: int = TOP_K, threshold: float = RETRIEVAL_THRESHOLD) -> GroundedAnswer:
    """Retrieve → (abstain?) → cite-formatted generation → validate citations."""
    started = time.perf_counter()
    chunks = retriever.retrieve(question, k=k)
    text = None
    if not retriever.should_abstain(chunks, threshold):
        context, _ = format_context(chunks)
        text = generate_text(question, context)
    return compose_answer(question, chunks, text, round((time.perf_counter() - started) * 1000))
