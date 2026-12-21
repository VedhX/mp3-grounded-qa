"""The threshold sweep: one retrieval and at most one model call per question, however many thresholds."""
from src.eval.threshold_sweep import DEFAULT_THRESHOLDS, format_sweep_table, sweep_thresholds
from tests.conftest import make_chunk

QUESTIONS = [
    {"id": "easy", "question": "easy?", "expected_source": "01.txt"},
    {"id": "hard", "question": "hard?", "expected_source": "02.txt"},
    {"id": "trap", "question": "trap?", "should_abstain": True},
    {"id": "off", "question": "off?", "should_abstain": True},
]
TOP = {"easy?": 0.60, "hard?": 0.35, "trap?": 0.28, "off?": 0.10}
SOURCE = {"easy?": "01.txt", "hard?": "02.txt", "trap?": "03.txt", "off?": "03.txt"}


class Counter:
    def __init__(self, top=TOP):
        self.top, self.retrieved, self.generated = top, [], []

    def retrieve(self, query, k):
        self.retrieved.append(query)
        return [make_chunk(SOURCE[query], self.top[query]), make_chunk(SOURCE[query], self.top[query] - 0.05)]

    def generate(self, question, chunks):
        self.generated.append(question)
        return "Answer [1]."


def sweep(thresholds, top=TOP):
    c = Counter(top)
    return sweep_thresholds(QUESTIONS, thresholds, c.retrieve, c.generate), c


def test_each_question_is_retrieved_once_however_many_thresholds():
    _, c = sweep([0.2, 0.3, 0.4, 0.5])
    assert sorted(c.retrieved) == sorted(TOP)


def test_the_model_is_only_called_for_questions_that_clear_the_lowest_threshold():
    _, c = sweep([0.3, 0.4, 0.5])
    assert sorted(c.generated) == ["easy?", "hard?"]  # trap 0.28 and off 0.10 never clear 0.30


def test_each_threshold_is_scored_from_the_cached_results():
    # best scores: easy 0.60, hard 0.35 (answerable); trap 0.28, off 0.10 (must abstain)
    result, _ = sweep([0.2, 0.3, 0.4, 0.7])
    by_threshold = {row["threshold"]: row for row in result["rows"]}
    low, mid, high, absurd = (by_threshold[t] for t in (0.2, 0.3, 0.4, 0.7))
    # 0.2: 'trap' (0.28) slips through the gate, 'off' (0.10) is still refused
    assert (low["hallucination_rate"], low["abstention_accuracy"], low["wrongly_refused"]) == (0.5, 0.5, 0)
    # 0.3: every must-abstain question is refused and both answerable ones are answered
    assert (mid["hallucination_rate"], mid["abstention_accuracy"], mid["grounded_rate"], mid["wrongly_refused"]) == (0.0, 1.0, 1.0, 0)
    # 0.4: 'hard' (0.35) is now refused too
    assert (high["hallucination_rate"], high["grounded_rate"], high["wrongly_refused"]) == (0.0, 0.5, 1)
    # 0.7: everything is refused
    assert (absurd["grounded_rate"], absurd["abstention_accuracy"], absurd["wrongly_refused"]) == (0.0, 1.0, 2)


def test_a_threshold_between_the_two_groups_is_perfect_and_the_table_says_so():
    result, _ = sweep([0.30, 0.34])
    best = next(row for row in result["rows"] if row["threshold"] == 0.30)
    assert (best["grounded_rate"], best["abstention_accuracy"], best["hallucination_rate"], best["wrongly_refused"]) == (1.0, 1.0, 0.0, 0)
    text = format_sweep_table(result)
    assert "A threshold in (0.280, 0.350] lets the score gate stop every must-abstain question while passing every answerable one on to the model." in text


def test_overlapping_scores_are_reported_as_not_separable():
    overlapping = {**TOP, "trap?": 0.40}
    result, _ = sweep([0.3, 0.5], overlapping)
    text = format_sweep_table(result)
    assert "No threshold separates them" in text and "highest must-abstain score (0.400)" in text


def test_top_scores_are_listed_per_question_with_their_type():
    result, _ = sweep([0.3])
    assert result["top_scores"] == [
        {"id": "easy", "type": "answer", "top_score": 0.6}, {"id": "hard", "type": "answer", "top_score": 0.35},
        {"id": "trap", "type": "abstain", "top_score": 0.28}, {"id": "off", "type": "abstain", "top_score": 0.1}]


def test_retrieval_hit_rate_does_not_depend_on_the_threshold():
    result, _ = sweep([0.2, 0.5, 0.9])
    assert {row["retrieval_hit_rate"] for row in result["rows"]} == {1.0}


def test_the_table_has_a_row_per_threshold():
    result, _ = sweep([0.3, 0.4])
    lines = format_sweep_table(result).splitlines()
    assert any(line.split()[:1] == ["0.30"] for line in lines) and any(line.split()[:1] == ["0.40"] for line in lines)
    assert "answerable refused" in format_sweep_table(result)


def test_nothing_retrieved_is_a_score_gate_refusal_at_every_threshold():
    result = sweep_thresholds(QUESTIONS[:1], [0.1, 0.9], lambda q, k: [], lambda q, c: "unused")
    assert [row["wrongly_refused"] for row in result["rows"]] == [1, 1]
    assert result["top_scores"][0]["top_score"] is None
    assert "n/a" in format_sweep_table(result)


def test_the_default_sweep_covers_0_20_to_0_60():
    assert DEFAULT_THRESHOLDS[0] == 0.20 and DEFAULT_THRESHOLDS[-1] == 0.60 and len(DEFAULT_THRESHOLDS) == 9
