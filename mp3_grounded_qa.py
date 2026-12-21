"""MP3 · Grounded Q&A — A Cited Document Assistant
=================================================

The MP2 Mini-RAG pipeline (load → chunk → embed → store → retrieve → answer) made *trustworthy*:

  1. CITATIONS  — the answer cites each claim inline with [n], and every [n] is validated
                  against an actually-retrieved chunk (a fabricated [7] is caught).
  2. ABSTENTION — when retrieval finds nothing relevant, the assistant says
                  "I don't know based on the provided documents" instead of guessing.
  3. EVALUATION — a harness measures retrieval hit rate, grounded rate, abstention accuracy and
                  hallucination rate over a question set and prints a table.

Run:
    pip install -r requirements.txt
    cp .env.example .env              # then put your OPENAI_API_KEY in it
    python mp3_grounded_qa.py selftest   # OFFLINE checks of the four functions (no keys, no network)
    python mp3_grounded_qa.py ingest     # build the collection (once)
    python mp3_grounded_qa.py ask        # interactive Q&A with citations + abstention
    python mp3_grounded_qa.py eval       # the evaluation table (also writes mp3_answers.md)
    python mp3_grounded_qa.py sweep [t …] # optional: how the abstention threshold trades off

Where the four functions this project adds live (this file is the CLI; the code is in src/):
    format_context       src/rag/generator.py     (citations)
    validate_citations   src/rag/generator.py     (citations)
    should_abstain       src/rag/retriever.py     (abstention)
    evaluate             src/eval/golden.py       (evaluation)
The MP2 pipeline functions (load_corpus, chunk_document, embed_texts, setup_collection,
ingest_chunks, retrieve) live in src/rag/, and answer() in src/rag/generator.py.

Qdrant: if QDRANT_URL is set that server is used (Qdrant Cloud or Docker); if not, an embedded
on-disk Qdrant under data/db/qdrant_storage is used - same client API, nothing to start.
"""
from __future__ import annotations

import sys
from typing import Any

from openai import OpenAIError

from config.settings import (
    ABSTAIN_MESSAGE,
    ANSWERS_PATH,
    CHAT_MODEL,
    CORPUS_DIR,
    DATA_DIR,
    EMBEDDING_MODEL,
    RETRIEVAL_THRESHOLD,
    TOP_K,
    settings,
)
from src.eval.golden import (
    evaluate,
    format_answers_markdown,
    format_eval_table,
    load_questions,
    validate_questions,
)
from src.eval.threshold_sweep import DEFAULT_THRESHOLDS, format_sweep_table, sweep_thresholds
from src.rag.chunking import chunk_document
from src.rag.document_loader import load_corpus
from src.rag.embeddings import embed_texts
from src.rag.generator import answer, format_context, generate_text, validate_citations
from src.rag.retriever import retrieve, should_abstain
from src.rag.vector_store import ingest_chunks, setup_collection

__all__ = [
    "load_corpus", "chunk_document", "embed_texts", "setup_collection", "ingest_chunks", "retrieve",
    "format_context", "validate_citations", "should_abstain", "evaluate", "answer",
]


# ─── Commands ───────────────────────────────────────────────────────────

def _require_openai_key() -> None:
    if not settings.OPENAI_API_KEY:
        sys.exit("This command needs OPENAI_API_KEY (in .env, or exported). "
                 "The `selftest` command needs no credentials.")


def _run_header() -> str:
    return f"Threshold {RETRIEVAL_THRESHOLD} · top-{TOP_K} retrieval · {EMBEDDING_MODEL} + {CHAT_MODEL}"


def _questions() -> list[dict[str, Any]]:
    questions = load_questions(DATA_DIR)
    validate_questions(questions, {path.name for path in CORPUS_DIR.glob("*.txt")})
    return questions


def cmd_ingest() -> None:
    _require_openai_key()
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        cs = chunk_document(doc)
        all_chunks.extend(cs)
        print(f"  {doc['source']}: {len(cs)} chunks")
    print(f"→ {len(all_chunks)} chunks · setting up collection · ingesting…")
    setup_collection()
    ingest_chunks(all_chunks)
    print("✓ Done. Try: python mp3_grounded_qa.py ask")


def _print_result(r: dict[str, Any]) -> None:
    print(f"\n{r['answer']}\n")
    if r["abstained"]:
        top = max((s["score"] for s in r["retrieved_sources"]), default=None)
        if r["abstain_reason"] == "score_gate":
            best = "nothing was retrieved" if top is None else f"best retrieved score {top} is below the {RETRIEVAL_THRESHOLD} threshold"
            print(f"  (abstained — {best})")
        else:
            print(f"  (abstained — the model found no answer in the excerpts; best retrieved score {top})")
        if r["retrieved_sources"]:
            print("  Retrieved:")
            for s in r["retrieved_sources"]:
                print(f"    {s['source']} — {s.get('section') or '?'}  (score {s['score']})")
    else:
        print("  Sources:")
        for c in r["citations"]:
            print(f"    [{c['n']}] {c['title']} — {c['section']}  (score {c['score']})")
        if r["citation_check"]["invalid"]:
            print(f"  ⚠ fabricated citation(s): {r['citation_check']['invalid']}")
    print(f"  Latency: {r['latency_ms']}ms\n")


def cmd_ask() -> None:
    _require_openai_key()
    print("Grounded Q&A over the Sherlock corpus. Empty line to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        _print_result(answer(q))


def cmd_eval() -> None:
    _require_openai_key()
    questions = _questions()
    records: list[dict[str, Any]] = []

    def recording_answer(question: str) -> dict[str, Any]:
        record = answer(question)
        records.append(record)
        return record

    result = evaluate(questions, recording_answer)
    header = _run_header()
    print(header)
    print(format_eval_table(result))
    ANSWERS_PATH.write_text(format_answers_markdown(questions, records, result, header), encoding="utf-8")
    print(f"Full answers written to {ANSWERS_PATH.name}", file=sys.stderr)


def cmd_sweep() -> None:
    _require_openai_key()
    try:
        thresholds = [float(arg) for arg in sys.argv[2:]] or DEFAULT_THRESHOLDS
    except ValueError:
        sys.exit("sweep thresholds must be numbers, e.g. `python mp3_grounded_qa.py sweep 0.3 0.4 0.5`")
    sweep = sweep_thresholds(
        _questions(), thresholds, retrieve, lambda question, chunks: generate_text(question, format_context(chunks)[0])
    )
    print(f"Threshold sweep · top-{TOP_K} retrieval · {EMBEDDING_MODEL} + {CHAT_MODEL}")
    print(format_sweep_table(sweep))


def cmd_selftest() -> None:
    """Offline checks of the MP3 logic — no OpenAI, no Qdrant, no keys."""
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'✓' if cond else '✗'} {name}")
        ok = ok and cond

    docs = load_corpus(CORPUS_DIR)
    check(f"load_corpus reads the corpus ({len(docs)} docs)", len(docs) >= 1)
    if docs:
        cs = chunk_document(docs[0])
        check(f"chunk_document splits doc 0 into chunks ({len(cs)})",
              len(cs) >= 1 and all({"source", "title", "section", "text"} <= c.keys() for c in cs))

    fake = [{"source": "a.txt", "title": "A", "section": "S1", "text": "alpha", "score": 0.9},
            {"source": "b.txt", "title": "B", "section": "S2", "text": "beta", "score": 0.5}]
    ctx, srcs = format_context(fake)
    check("format_context numbers chunks [1]/[2]", "[1]" in ctx and "[2]" in ctx and len(srcs) == 2)

    v_ok = validate_citations("The adder [1] came via the ventilator [2].", 2)
    v_bad = validate_citations("An outside fact [3].", 2)
    check("validate_citations accepts real markers", v_ok["used"] == [1, 2] and not v_ok["invalid"])
    check("validate_citations flags a fabricated marker", v_bad["invalid"] == [3])

    check("should_abstain: low score → abstain", should_abstain([{"score": 0.1}], 0.3) is True)
    check("should_abstain: good score → answer", should_abstain([{"score": 0.8}], 0.3) is False)
    check("should_abstain: no chunks → abstain", should_abstain([], 0.3) is True)

    # evaluate() with a deterministic mock answer_fn (no network)
    qs = [
        {"id": "ans_hit", "question": "q1", "expected_source": "01.txt"},
        {"id": "ans_miss", "question": "q2", "expected_source": "02.txt"},
        {"id": "abstain_ok", "question": "q3", "should_abstain": True},
    ]

    def mock(q):
        if q == "q1":  # correct source retrieved + cited
            return {"answer": "A [1]", "abstained": False, "retrieved_sources": [{"source": "01.txt", "score": 0.9}],
                    "citations": [{"source": "01.txt"}], "citation_check": {"used": [1], "invalid": [], "has_citation": True}}
        if q == "q2":  # wrong source retrieved → miss + not grounded
            return {"answer": "B [1]", "abstained": False, "retrieved_sources": [{"source": "99.txt", "score": 0.9}],
                    "citations": [{"source": "99.txt"}], "citation_check": {"used": [1], "invalid": [], "has_citation": True}}
        return {"answer": ABSTAIN_MESSAGE, "abstained": True, "retrieved_sources": [{"source": "x", "score": 0.1}],
                "citations": [], "citation_check": {"used": [], "invalid": [], "has_citation": False}}
    res = evaluate(qs, mock)
    s = res["summary"]
    check("evaluate: hit rate 1/2 answerable", s["retrieval_hit_rate"] == 0.5)
    check("evaluate: grounded rate 1/2 answerable", s["grounded_rate"] == 0.5)
    check("evaluate: abstention accuracy 1/1", s["abstention_accuracy"] == 1.0)
    check("evaluate: hallucination rate 0/1", s["hallucination_rate"] == 0.0)
    check("format_eval_table renders a table", "Retrieval hit rate" in format_eval_table(res))

    print("\n✓ selftest passed" if ok else "\n✗ selftest FAILED")
    sys.exit(0 if ok else 1)


def main() -> None:
    cmds = {"ingest": cmd_ingest, "ask": cmd_ask, "eval": cmd_eval, "sweep": cmd_sweep, "selftest": cmd_selftest}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__)
        sys.exit(0 if len(sys.argv) < 2 else 1)
    try:
        cmds[sys.argv[1]]()
    except RuntimeError as error:
        sys.exit(f"Error: {error}")
    except OpenAIError as error:
        sys.exit(f"OpenAI request failed: {error}")


if __name__ == "__main__":
    main()
