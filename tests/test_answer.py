"""answer(): retrieve -> abstain gate -> cite-formatted generation -> validate citations."""
import pytest

from config.settings import ABSTAIN_MESSAGE, CHAT_MODEL
from src.rag import generator, retriever
from tests.conftest import make_chunk

CHUNKS = [
    make_chunk("02.txt", 0.62, "The Speckled Band", "The Explanation", "The swamp adder came through the ventilator."),
    make_chunk("02.txt", 0.55, "The Speckled Band", "The Vigil", "Holmes lashed at the bell-rope."),
    make_chunk("04.txt", 0.41, "The Engineer's Thumb", "Escape", "A wooden panel gave way."),
]


@pytest.fixture
def retrieving(monkeypatch):
    """Make retrieval return CHUNKS (and remember how it was called)."""
    calls = []

    def fake_retrieve(query, k=3):
        calls.append((query, k))
        return CHUNKS

    monkeypatch.setattr(retriever, "retrieve", fake_retrieve)
    return calls


def test_a_confident_retrieval_is_answered_with_validated_citations(retrieving, fake_openai):
    fake_openai.chat_reply = "The swamp adder [1] was sent through the ventilator [2]."
    result = generator.answer("What killed Julia Stoner?", threshold=0.30)
    assert result["abstained"] is False and result["abstain_reason"] is None
    assert result["answer"] == "The swamp adder [1] was sent through the ventilator [2]."
    assert result["citation_check"] == {"used": [1, 2], "invalid": [], "has_citation": True}
    assert [c["n"] for c in result["citations"]] == [1, 2]
    assert [(c["source"], c["section"]) for c in result["citations"]] == [
        ("02.txt", "The Explanation"), ("02.txt", "The Vigil")]
    assert result["retrieved_sources"] == [
        {"source": "02.txt", "section": "The Explanation", "score": 0.62},
        {"source": "02.txt", "section": "The Vigil", "score": 0.55},
        {"source": "04.txt", "section": "Escape", "score": 0.41}]
    assert isinstance(result["latency_ms"], int)


def test_only_the_cited_excerpts_are_returned_as_citations(retrieving, fake_openai):
    fake_openai.chat_reply = "Only the third excerpt matters [3]."
    result = generator.answer("q", threshold=0.30)
    assert [c["n"] for c in result["citations"]] == [3]
    assert result["retrieved_sources"][2]["source"] == "04.txt"


def test_a_fabricated_marker_is_flagged_and_not_turned_into_a_citation(retrieving, fake_openai):
    fake_openai.chat_reply = "True [1], but this one is invented [7]."
    result = generator.answer("q", threshold=0.30)
    assert result["citation_check"] == {"used": [1], "invalid": [7], "has_citation": True}
    assert [c["n"] for c in result["citations"]] == [1]


def test_an_answer_with_no_citation_is_reported_as_uncited(retrieving, fake_openai):
    fake_openai.chat_reply = "The snake did it."
    result = generator.answer("q", threshold=0.30)
    assert result["abstained"] is False
    assert result["citation_check"]["has_citation"] is False and result["citations"] == []


def test_a_weak_retrieval_abstains_without_calling_the_model(retrieving, fake_openai):
    result = generator.answer("Who is Professor Moriarty?", threshold=0.70)
    assert result["abstained"] is True and result["abstain_reason"] == "score_gate"
    assert result["answer"] == ABSTAIN_MESSAGE and result["citations"] == []
    assert result["citation_check"] == {"used": [], "invalid": [], "has_citation": False}
    assert fake_openai.chat_calls == []
    assert result["retrieved_sources"][0] == {"source": "02.txt", "section": "The Explanation", "score": 0.62}  # still reported, for tuning


def test_nothing_retrieved_abstains(monkeypatch, fake_openai):
    monkeypatch.setattr(retriever, "retrieve", lambda query, k=3: [])
    result = generator.answer("anything", threshold=0.30)
    assert result["abstained"] and result["abstain_reason"] == "score_gate"
    assert result["retrieved_sources"] == [] and fake_openai.chat_calls == []


def test_the_threshold_argument_decides(retrieving, fake_openai):
    assert generator.answer("q", threshold=0.60)["abstained"] is False  # best score is 0.62
    assert generator.answer("q", threshold=0.63)["abstained"] is True


@pytest.mark.parametrize("reply", [
    ABSTAIN_MESSAGE,
    "i don't know based on the provided documents.",
    "The excerpts are silent. I don't know based on the provided documents. Sorry!",
])
def test_the_model_abstaining_in_prose_is_respected(retrieving, fake_openai, reply):
    fake_openai.chat_reply = reply
    result = generator.answer("q", threshold=0.30)
    assert result["abstained"] is True and result["abstain_reason"] == "model"
    assert result["answer"] == ABSTAIN_MESSAGE and result["citations"] == []


def test_k_is_passed_to_retrieval(retrieving, fake_openai):
    generator.answer("my question", k=5, threshold=0.30)
    assert retrieving == [("my question", 5)]


def test_the_prompt_numbers_the_excerpts_and_the_model_runs_at_temperature_zero(retrieving, fake_openai):
    generator.answer("What killed Julia Stoner?", threshold=0.30)
    [call] = fake_openai.chat_calls
    assert call["model"] == CHAT_MODEL and call["temperature"] == 0.0
    system, user = call["messages"]
    assert system == {"role": "system", "content": generator.SYSTEM_PROMPT}
    assert user["role"] == "user"
    context, _ = generator.format_context(CHUNKS)
    assert user["content"] == f"Excerpts:\n{context}\n\nQuestion: What killed Julia Stoner?"
    assert '[3] (from "The Engineer\'s Thumb" — Escape)' in user["content"]


def test_the_system_prompt_asks_for_citations_and_the_exact_abstain_phrase():
    assert ABSTAIN_MESSAGE in generator.SYSTEM_PROMPT
    assert "{abstain_message}" not in generator.SYSTEM_PROMPT
    assert "ONLY the numbered excerpts" in generator.SYSTEM_PROMPT and "[1]" in generator.SYSTEM_PROMPT


def test_compose_answer_without_text_is_a_score_gate_abstention():
    result = generator.compose_answer("q", CHUNKS, None, latency_ms=12)
    assert result["abstained"] and result["abstain_reason"] == "score_gate" and result["latency_ms"] == 12


def test_whitespace_around_the_models_reply_is_trimmed(retrieving, fake_openai):
    fake_openai.chat_reply = "\n  Trimmed [1].  \n"
    assert generator.answer("q", threshold=0.30)["answer"] == "Trimmed [1]."
