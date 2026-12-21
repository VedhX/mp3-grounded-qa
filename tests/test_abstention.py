"""should_abstain: the score gate."""
import inspect

from config.settings import RETRIEVAL_THRESHOLD
from src.rag.retriever import should_abstain


def test_no_chunks_means_abstain():
    assert should_abstain([], 0.3) is True


def test_best_score_below_threshold_means_abstain():
    assert should_abstain([{"score": 0.1}], 0.3) is True
    assert should_abstain([{"score": 0.29}, {"score": 0.2}], 0.3) is True


def test_best_score_above_threshold_means_answer():
    assert should_abstain([{"score": 0.8}], 0.3) is False


def test_a_score_exactly_at_the_threshold_is_relevant_enough_to_answer():
    assert should_abstain([{"score": 0.3}], 0.3) is False


def test_the_best_chunk_decides_not_the_first_one():
    assert should_abstain([{"score": 0.1}, {"score": 0.9}], 0.3) is False
    assert should_abstain([{"score": 0.9}, {"score": 0.1}], 0.3) is False


def test_a_chunk_without_a_score_counts_as_zero():
    assert should_abstain([{"text": "no score"}], 0.3) is True


def test_threshold_zero_never_abstains_on_retrieved_chunks():
    assert should_abstain([{"score": 0.0}], 0.0) is False


def test_the_default_threshold_is_the_configured_one():
    assert inspect.signature(should_abstain).parameters["threshold"].default == RETRIEVAL_THRESHOLD
