"""
Threshold Sweep.
Shows how the abstention threshold trades answering against refusing. Retrieval and the model call
do not depend on the threshold, so each question is retrieved once and sent to the model at most
once; every threshold is then scored from those cached results.

The window that separates the two kinds of question is read from the best retrieved score of each
question: the threshold must sit above every must-abstain question's best score, and at or below
every answerable question's best score.

The last column counts answerable questions that ended up refused, whether by the score gate or by
the model, so it can stay high at a low threshold when the model is the one refusing.

Functions:
- sweep_thresholds(questions, thresholds, retrieve_fn, generate_fn): Scores every threshold.
- format_sweep_table(sweep): Renders the per-question scores and the per-threshold table.
"""

from __future__ import annotations

from typing import Any, Callable

from config.settings import TOP_K
from src.eval.golden import evaluate, is_abstain_question
from src.rag.generator import compose_answer
from src.rag.retriever import should_abstain

DEFAULT_THRESHOLDS = [round(0.20 + 0.05 * i, 2) for i in range(9)]  # 0.20, 0.25, ... 0.60


def sweep_thresholds(
    questions: list[dict[str, Any]],
    thresholds: list[float],
    retrieve_fn: Callable[[str, int], list[dict[str, Any]]],
    generate_fn: Callable[[str, list[dict[str, Any]]], str],
    k: int = TOP_K,
) -> dict[str, Any]:
    """Score the assistant at each threshold. `retrieve_fn(query, k)` returns scored chunks and
    `generate_fn(question, chunks)` returns the model's text."""
    lowest = min(thresholds)
    cache: dict[str, tuple[list[dict[str, Any]], str | None]] = {}
    top_scores = []
    for question in questions:
        chunks = retrieve_fn(question["question"], k)
        # Any question the lowest threshold would refuse is refused at every higher one, so the
        # model is only called for questions that could be answered at some threshold.
        text = None if should_abstain(chunks, lowest) else generate_fn(question["question"], chunks)
        cache[question["question"]] = (chunks, text)
        top_scores.append({
            "id": question.get("id", question["question"][:30]),
            "type": "abstain" if is_abstain_question(question) else "answer",
            "top_score": max((c.get("score", 0.0) for c in chunks), default=None),
        })

    rows = []
    for threshold in thresholds:
        def answer_fn(text_of_question: str, threshold=threshold) -> dict[str, Any]:
            chunks, text = cache[text_of_question]
            return compose_answer(text_of_question, chunks, None if should_abstain(chunks, threshold) else text)

        result = evaluate(questions, answer_fn)
        rows.append({
            "threshold": threshold,
            **result["summary"],
            "wrongly_refused": sum(1 for r in result["rows"] if r["type"] == "answer" and r["abstained"]),
        })
    return {"top_scores": top_scores, "rows": rows}


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_sweep_table(sweep: dict[str, Any]) -> str:
    lines = ["", "  Best retrieved score per question", "",
             "  id                              type     best score", "  " + "-" * 52]
    for entry in sweep["top_scores"]:
        lines.append(f"  {entry['id']:<31} {entry['type']:<8} {_fmt(entry['top_score'])}")

    abstain_tops = [e["top_score"] for e in sweep["top_scores"] if e["type"] == "abstain" and e["top_score"] is not None]
    answer_tops = [e["top_score"] for e in sweep["top_scores"] if e["type"] == "answer" and e["top_score"] is not None]
    lines.append("")
    if abstain_tops and answer_tops:
        highest_abstain, lowest_answer = max(abstain_tops), min(answer_tops)
        if highest_abstain < lowest_answer:
            lines.append(f"  A threshold in ({highest_abstain:.3f}, {lowest_answer:.3f}] lets the score gate stop every "
                         "must-abstain question while passing every answerable one on to the model. (The model can "
                         "still refuse an answerable question; see the last column.)")
        else:
            lines.append(f"  No threshold separates them: the highest must-abstain score ({highest_abstain:.3f}) is not "
                         f"below the lowest answerable score ({lowest_answer:.3f}), so the score gate alone cannot "
                         "tell them apart and the prompt has to catch the rest.")

    lines += ["", "  threshold  hit rate  grounded  abstention  hallucination  answerable refused",
              "  " + "-" * 73]
    for row in sweep["rows"]:
        lines.append(f"  {row['threshold']:<10.2f} {_fmt(row['retrieval_hit_rate']):<9} {_fmt(row['grounded_rate']):<9} "
                     f"{_fmt(row['abstention_accuracy']):<11} {_fmt(row['hallucination_rate']):<14} "
                     f"{row['wrongly_refused']} of {row['n_answerable']}")
    lines.append("")
    return "\n".join(lines)
