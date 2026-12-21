"""evaluate() and the table: the four rates and how each question is scored."""
import json

import pytest

from config.settings import ABSTAIN_MESSAGE
from src.eval import golden
from src.eval.golden import (
    evaluate, format_answers_markdown, format_eval_table, is_abstain_question, load_questions, validate_questions,
)


def good(source):
    return {"answer": "A [1]", "abstained": False, "abstain_reason": None,
            "retrieved_sources": [{"source": source, "score": 0.9}],
            "citations": [{"n": 1, "source": source}],
            "citation_check": {"used": [1], "invalid": [], "has_citation": True}}


def refused(score=0.1):
    return {"answer": ABSTAIN_MESSAGE, "abstained": True, "abstain_reason": "score_gate",
            "retrieved_sources": [{"source": "x.txt", "score": score}], "citations": [],
            "citation_check": {"used": [], "invalid": [], "has_citation": False}}


def run(questions, results):
    return evaluate(questions, lambda q: results[q])


A = {"id": "a", "question": "qa", "expected_source": "01.txt"}
B = {"id": "b", "question": "qb", "expected_source": "02.txt"}
X = {"id": "x", "question": "qx", "should_abstain": True, "expected_source": None}


def test_a_perfect_run():
    result = run([A, B, X], {"qa": good("01.txt"), "qb": good("02.txt"), "qx": refused()})
    assert result["summary"] == {
        "n_answerable": 2, "n_abstain": 1, "retrieval_hit_rate": 1.0, "grounded_rate": 1.0,
        "abstention_accuracy": 1.0, "hallucination_rate": 0.0}
    assert all(row["ok"] for row in result["rows"])


def test_rows_have_the_keys_the_table_renders():
    result = run([A, X], {"qa": good("01.txt"), "qx": refused()})
    assert result["rows"] == [
        {"id": "a", "type": "answer", "hit": True, "abstained": False, "grounded": True, "ok": True},
        {"id": "x", "type": "abstain", "hit": "-", "abstained": True, "grounded": "-", "ok": True},
    ]


def test_retrieving_the_wrong_story_is_a_miss_and_not_grounded():
    result = run([A], {"qa": good("99.txt")})
    assert result["rows"][0]["hit"] is False and result["rows"][0]["grounded"] is False
    assert result["summary"]["retrieval_hit_rate"] == 0.0 and result["summary"]["grounded_rate"] == 0.0


def test_retrieving_the_right_story_but_citing_another_is_a_hit_but_not_grounded():
    answer = good("99.txt")
    answer["retrieved_sources"] = [{"source": "01.txt", "score": 0.8}, {"source": "99.txt", "score": 0.7}]
    row = run([A], {"qa": answer})["rows"][0]
    assert row["hit"] is True and row["grounded"] is False and row["ok"] is False


def test_a_fabricated_marker_makes_an_answer_not_grounded():
    answer = good("01.txt")
    answer["citation_check"] = {"used": [1], "invalid": [7], "has_citation": True}
    row = run([A], {"qa": answer})["rows"][0]
    assert row["hit"] is True and row["grounded"] is False


def test_an_uncited_answer_is_not_grounded():
    answer = good("01.txt")
    answer["citations"] = []
    answer["citation_check"] = {"used": [], "invalid": [], "has_citation": False}
    assert run([A], {"qa": answer})["rows"][0]["grounded"] is False


def test_refusing_an_answerable_question_is_not_grounded_even_if_retrieval_hit():
    answer = refused(0.2)
    answer["retrieved_sources"] = [{"source": "01.txt", "score": 0.2}]
    row = run([A], {"qa": answer})["rows"][0]
    assert row["hit"] is True and row["abstained"] is True and row["grounded"] is False and row["ok"] is False


def test_answering_a_must_abstain_question_is_a_hallucination():
    result = run([X], {"qx": good("01.txt")})
    assert result["rows"][0]["ok"] is False
    assert result["summary"]["hallucination_rate"] == 1.0 and result["summary"]["abstention_accuracy"] == 0.0


def test_rates_are_fractions_of_their_own_category():
    questions = [A, B, {"id": "c", "question": "qc", "expected_source": "03.txt"}, X,
                 {"id": "y", "question": "qy", "should_abstain": True}]
    results = {"qa": good("01.txt"), "qb": good("99.txt"), "qc": good("03.txt"), "qx": refused(), "qy": good("01.txt")}
    s = run(questions, results)["summary"]
    assert (s["n_answerable"], s["n_abstain"]) == (3, 2)
    assert s["retrieval_hit_rate"] == s["grounded_rate"] == 0.667
    assert s["abstention_accuracy"] == s["hallucination_rate"] == 0.5


@pytest.mark.parametrize("question", [
    {"question": "q", "should_abstain": True},
    {"question": "q", "expected_source": None},
    {"question": "q", "expected_source": ""},
    {"question": "q", "expected_source": "ABSTAIN"},
])
def test_every_way_of_marking_a_must_abstain_question(question):
    assert is_abstain_question(question) is True


def test_an_answerable_question_is_not_a_must_abstain_one():
    assert is_abstain_question({"question": "q", "expected_source": "01.txt"}) is False


def test_missing_categories_give_n_a_not_a_misleading_zero():
    only_answerable = run([A], {"qa": good("01.txt")})
    assert only_answerable["summary"]["abstention_accuracy"] is None
    assert only_answerable["summary"]["hallucination_rate"] is None
    table = format_eval_table(only_answerable)
    assert "Abstention accuracy   : n/a" in table and "Hallucination rate    : n/a" in table
    assert evaluate([], lambda q: {})["summary"]["retrieval_hit_rate"] is None


def test_a_question_without_an_id_gets_a_positional_one():
    assert run([{"question": "qa", "expected_source": "01.txt"}], {"qa": good("01.txt")})["rows"][0]["id"] == "q1"


def test_each_question_is_answered_exactly_once_in_order():
    seen = []
    evaluate([A, X, B], lambda q: seen.append(q) or good("01.txt"))
    assert seen == ["qa", "qx", "qb"]


def test_the_table_shows_one_line_per_question_and_the_four_rates():
    result = run([A, B, X], {"qa": good("01.txt"), "qb": good("99.txt"), "qx": refused()})
    table = format_eval_table(result)
    for question_id in ("a", "b", "x"):
        assert any(line.split()[:1] == [question_id] for line in table.splitlines())
    assert "Retrieval hit rate    : 0.5   (2 answerable questions)" in table
    assert "Grounded & cited rate : 0.5   (KPI: grounded response rate)" in table
    assert "Abstention accuracy   : 1.0   (1 should-abstain questions)" in table
    assert "Hallucination rate    : 0.0   (KPI: hallucination rate)" in table
    x_line = next(line for line in table.splitlines() if line.split()[:1] == ["x"])
    assert x_line.split() == ["x", "abstain", "-", "✓", "-", "✓"]
    b_line = next(line for line in table.splitlines() if line.split()[:1] == ["b"])
    assert b_line.split() == ["b", "answer", "✗", "✗", "✗", "✗"]


# ─── question files ─────────────────────────────────────────────────────


def write(path, *questions):
    path.write_text("\n".join(json.dumps(q) for q in questions))


def test_load_questions_appends_the_learners_own(tmp_path):
    write(tmp_path / "predefined_questions.jsonl", A)
    write(tmp_path / "learner_questions.jsonl", B, X)
    assert [q["id"] for q in load_questions(tmp_path)] == ["a", "b", "x"]


def test_load_questions_skips_the_unedited_template(tmp_path):
    write(tmp_path / "predefined_questions.jsonl", A)
    write(tmp_path / "learner_questions.jsonl", {"id": "t", "question": "Replace this with your own question.", "expected_source": "PICK_ONE_OF"})
    assert [q["id"] for q in load_questions(tmp_path)] == ["a"]


def test_load_questions_works_without_a_learner_file(tmp_path):
    write(tmp_path / "predefined_questions.jsonl", A)
    assert [q["id"] for q in load_questions(tmp_path)] == ["a"]


def test_validate_questions_names_a_typo_d_source():
    with pytest.raises(ValueError, match="'a'.*'01.txtt'"):
        validate_questions([{**A, "expected_source": "01.txtt"}], {"01.txt", "02.txt"})


def test_validate_questions_accepts_real_sources_and_abstain_questions():
    validate_questions([A, X], {"01.txt"})


# ─── answers file ───────────────────────────────────────────────────────


def test_answers_markdown_shows_each_answer_citation_and_abstention_reason():
    answered = good("01.txt")
    answered["citations"] = [{"n": 1, "source": "01.txt", "title": "T1", "section": "S1", "score": 0.9}]
    answered["citation_check"] = {"used": [1], "invalid": [7], "has_citation": True}
    answered["latency_ms"] = 1234
    gate = {**refused(0.21), "latency_ms": 5}
    model = {**refused(0.5), "abstain_reason": "model", "latency_ms": 6}
    questions = [A, X, {**X, "id": "z", "question": "qz"}]
    records = [answered, gate, model]
    result = evaluate(questions, lambda q: records[["qa", "qx", "qz"].index(q)])
    text = format_answers_markdown(questions, records, result, "Threshold 0.3 · demo")
    assert "Threshold 0.3 · demo" in text
    assert "## a (answer) — NOT OK" in text and "[1] T1 — S1 (score 0.9)" in text and "fabricated markers: [7]" in text
    assert "## x (abstain) — OK" in text and "the best score was below the threshold (best retrieved score 0.210)" in text
    assert "the model found no answer in the excerpts (best retrieved score 0.500)" in text
    assert text.count("**Retrieved (best first):**") == 3  # for every question, refusals included


def test_answers_markdown_names_the_retrieved_sections_so_a_refusal_can_be_traced():
    record = {**refused(0.547), "latency_ms": 5, "abstain_reason": "model", "retrieved_sources": [
        {"source": "02.txt", "section": "The Death of Julia Stoner", "score": 0.547},
        {"source": "01.txt", "section": "", "score": 0.4}]}
    question = {"id": "q2", "question": "qq", "expected_source": "02.txt"}
    result = evaluate([question], lambda q: record)
    text = format_answers_markdown([question], [record], result, "h")
    assert "- 02.txt — The Death of Julia Stoner (0.547)" in text and "- 01.txt — ? (0.4)" in text
    empty = {**refused(), "latency_ms": 1, "retrieved_sources": []}
    assert "- nothing" in format_answers_markdown([X], [empty], evaluate([X], lambda q: empty), "h")
