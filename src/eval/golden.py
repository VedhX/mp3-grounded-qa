"""
Golden Set Evaluation Logic.
Loads the question set and scores the assistant over it. Each question is either answerable (it
has an `expected_source`) or must-abstain (`should_abstain: true` or `expected_source: null`).
The four headline numbers demonstrate two production KPIs, grounded response rate and
hallucination rate:

- retrieval hit rate    : answerable questions whose expected source is among the retrieved chunks
- grounded & cited rate : answerable questions answered with a valid citation to the right source
- abstention accuracy   : must-abstain questions the assistant correctly refused
- hallucination rate    : must-abstain questions the assistant answered anyway (lower is better)

"Grounded" means cited and valid, not proven: it does not check that the cited chunk really
supports each claim.

Functions:
- load_questions(data_dir): Reads predefined_questions.jsonl plus the learner's own questions.
- validate_questions(questions, corpus_sources): Fails early on a typo'd expected_source.
- is_abstain_question(q): Whether a question is a must-abstain one.
- evaluate(questions, answer_fn): Computes the per-question rows and the four rates.
- format_eval_table(result): Renders the table that gets submitted.
- format_answers_markdown(...): The full answers behind each row, for reading and the reflection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from src.schemas.rag import EvalRow, EvalSummary


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_questions(data_dir: Path) -> list[dict[str, Any]]:
    """predefined_questions.jsonl, plus learner_questions.jsonl once its template is replaced."""
    questions = _read_jsonl(data_dir / "predefined_questions.jsonl")
    learner_path = data_dir / "learner_questions.jsonl"
    if learner_path.exists():
        learner = _read_jsonl(learner_path)
        if learner and not str(learner[0]["question"]).startswith("Replace this"):
            questions += learner
    return questions


def is_abstain_question(question: dict[str, Any]) -> bool:
    return bool(question.get("should_abstain")) or question.get("expected_source") in (None, "", "ABSTAIN")


def validate_questions(questions: list[dict[str, Any]], corpus_sources: set[str]) -> None:
    """Fail early when an answerable question names a file that is not in the corpus; otherwise a
    typo would silently show up as a retrieval miss on every run."""
    for question in questions:
        if not is_abstain_question(question) and question["expected_source"] not in corpus_sources:
            raise ValueError(
                f"Question {question.get('id', question['question'][:30])!r}: expected_source "
                f"{question['expected_source']!r} is not one of the corpus files {sorted(corpus_sources)}"
            )


def _rate(count: int, total: int) -> float | None:
    return round(count / total, 3) if total else None


def evaluate(
    questions: list[dict[str, Any]], answer_fn: Callable[[str], dict[str, Any]]
) -> dict[str, Any]:
    """Score an assistant over a question set; returns {"rows": [...], "summary": {...}}."""
    rows: list[EvalRow] = []
    hits = grounded_count = abstained_ok = hallucinated = 0
    n_answerable = n_abstain = 0

    for index, question in enumerate(questions, start=1):
        result = answer_fn(question["question"])
        question_id = question.get("id", f"q{index}")
        abstained = bool(result.get("abstained"))

        if is_abstain_question(question):
            n_abstain += 1
            if abstained:
                abstained_ok += 1
            else:
                hallucinated += 1
            rows.append({"id": question_id, "type": "abstain", "hit": "-", "abstained": abstained,
                         "grounded": "-", "ok": abstained})
            continue

        n_answerable += 1
        expected = question["expected_source"]
        retrieved = {s["source"] for s in result.get("retrieved_sources", [])}
        cited = {c["source"] for c in result.get("citations", [])}
        check = result.get("citation_check", {})
        hit = expected in retrieved
        is_grounded = (
            not abstained
            and bool(check.get("has_citation"))
            and not check.get("invalid")
            and expected in cited
        )
        hits += hit
        grounded_count += is_grounded
        rows.append({"id": question_id, "type": "answer", "hit": hit, "abstained": abstained,
                     "grounded": is_grounded, "ok": is_grounded})

    summary: EvalSummary = {
        "n_answerable": n_answerable,
        "n_abstain": n_abstain,
        "retrieval_hit_rate": _rate(hits, n_answerable),
        "grounded_rate": _rate(grounded_count, n_answerable),
        "abstention_accuracy": _rate(abstained_ok, n_abstain),
        "hallucination_rate": _rate(hallucinated, n_abstain),
    }
    return {"rows": rows, "summary": summary}


def format_eval_table(result: dict[str, Any]) -> str:
    """Render the evaluation as the submittable table."""
    def cell(v):
        return {True: "✓", False: "✗"}.get(v, str(v))

    def rate(v):
        return "n/a" if v is None else v

    lines = ["", "  id                              type     hit   abstained  grounded  ok",
             "  " + "-" * 74]
    for r in result["rows"]:
        lines.append(f"  {r['id']:<31} {r['type']:<8} {cell(r['hit']):<5} "
                     f"{cell(r['abstained']):<10} {cell(r['grounded']):<9} {cell(r['ok'])}")
    s = result["summary"]
    lines += [
        "  " + "-" * 74, "",
        f"  Retrieval hit rate    : {rate(s['retrieval_hit_rate'])}   "
        f"({s['n_answerable']} answerable questions)",
        f"  Grounded & cited rate : {rate(s['grounded_rate'])}   (KPI: grounded response rate)",
        f"  Abstention accuracy   : {rate(s['abstention_accuracy'])}   "
        f"({s['n_abstain']} should-abstain questions)",
        f"  Hallucination rate    : {rate(s['hallucination_rate'])}   (KPI: hallucination rate)",
        "",
    ]
    return "\n".join(lines)


def format_answers_markdown(
    questions: list[dict[str, Any]], records: list[dict[str, Any]], result: dict[str, Any], header: str
) -> str:
    """The full answer behind every row of the table, so each citation can be read against the
    excerpt it points to, and so a refusal can be traced to what was (or was not) retrieved."""
    lines = ["# MP3 — answers behind the evaluation table", "", header, ""]
    for question, record, row in zip(questions, records, result["rows"]):
        verdict = "OK" if row["ok"] else "NOT OK"
        lines += [f"## {row['id']} ({row['type']}) — {verdict}", "", f"**Question:** {question['question']}", "",
                  f"**Answer:** {record['answer']}", ""]
        top = max((s["score"] for s in record["retrieved_sources"]), default=None)
        top_text = "none retrieved" if top is None else f"{top:.3f}"
        if record["abstained"]:
            reason = {"score_gate": "the best score was below the threshold",
                      "model": "the model found no answer in the excerpts"}[record["abstain_reason"]]
            lines += [f"Abstained: {reason} (best retrieved score {top_text}).", ""]
        else:
            lines.append("**Cited excerpts:**")
            lines += [f"- [{c['n']}] {c['title']} — {c['section']} (score {c['score']})" for c in record["citations"]]
            if record["citation_check"]["invalid"]:
                lines.append(f"- fabricated markers: {record['citation_check']['invalid']}")
            lines += ["", f"Best retrieved score {top_text} · {record['latency_ms']} ms", ""]
        lines.append("**Retrieved (best first):**")
        lines += [f"- {s['source']} — {s.get('section') or '?'} ({s['score']})" for s in record["retrieved_sources"]] \
            or ["- nothing"]
        lines.append("")
    return "\n".join(lines)
