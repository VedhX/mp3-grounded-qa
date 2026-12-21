"""The mp3_grounded_qa.py entry point: commands, friendly errors, and the question files."""
import json
import subprocess
import sys

import pytest
from openai import OpenAIError

import mp3_grounded_qa as cli
from config.settings import BASE_DIR, COLLECTION_NAME, CORPUS_DIR, DATA_DIR, RETRIEVAL_THRESHOLD, TOP_K
from src.rag import chunking, document_loader, generator, retriever, vector_store
from tests.conftest import make_chunk

NO_CREDENTIALS = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"}


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setattr(cli.settings, "OPENAI_API_KEY", "sk-test-not-real")


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["mp3_grounded_qa.py", *args])
    cli.main()


# ─── the offline gate a grader runs first ───────────────────────────────


def test_selftest_passes_offline_with_no_credentials_and_no_network():
    out = subprocess.run([sys.executable, "mp3_grounded_qa.py", "selftest"], cwd=BASE_DIR,
                         env=NO_CREDENTIALS, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "✓ selftest passed" in out.stdout and "✗" not in out.stdout


def test_importing_the_module_needs_no_credentials_or_servers():
    out = subprocess.run([sys.executable, "-c", "import mp3_grounded_qa"], cwd=BASE_DIR,
                         env=NO_CREDENTIALS, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_the_four_functions_and_the_pipeline_are_exposed_from_the_entry_point():
    for name in ("format_context", "validate_citations", "should_abstain", "evaluate", "answer",
                 "load_corpus", "chunk_document", "embed_texts", "setup_collection", "ingest_chunks", "retrieve"):
        assert callable(getattr(cli, name)), name


def test_no_arguments_prints_usage_and_exits_cleanly(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch)
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for command in ("selftest", "ingest", "ask", "eval", "sweep"):
        assert f"python mp3_grounded_qa.py {command}" in out


def test_unknown_command_exits_with_an_error(monkeypatch):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, "bogus")
    assert exit_info.value.code == 1


# ─── friendly failures ──────────────────────────────────────────────────


@pytest.mark.parametrize("command", ["ingest", "ask", "eval", "sweep"])
def test_commands_that_call_openai_explain_a_missing_key(monkeypatch, command):
    monkeypatch.setattr(cli.settings, "OPENAI_API_KEY", "")
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, command)
    assert "OPENAI_API_KEY" in str(exit_info.value) and "selftest" in str(exit_info.value)


def test_a_missing_collection_is_a_one_line_error_not_a_traceback(monkeypatch, with_key, fake_openai, memory_qdrant):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, "eval")
    assert str(exit_info.value) == "Error: Collection 'mp3_sherlock' not found — run `python mp3_grounded_qa.py ingest` first."


def test_an_openai_failure_is_a_one_line_error(monkeypatch, with_key):
    def broken(*args, **kwargs):
        raise OpenAIError("Insufficient budget available")

    monkeypatch.setattr(cli, "cmd_ingest", broken)
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, "ingest")
    assert str(exit_info.value) == "OpenAI request failed: Insufficient budget available"


# ─── ingest / ask / eval / sweep, end to end with fakes ─────────────────


def test_ingest_stores_every_chunk(monkeypatch, with_key, fake_openai, memory_qdrant, capsys):
    run_cli(monkeypatch, "ingest")
    expected = sum(len(chunking.chunk_document(d)) for d in document_loader.load_corpus(CORPUS_DIR))
    assert memory_qdrant.count(COLLECTION_NAME).count == expected
    assert "Done" in capsys.readouterr().out


def answered(chunks=None):
    return {"question": "q", "answer": "The adder [1].", "abstained": False, "abstain_reason": None,
            "citations": [{"n": 1, "source": "02.txt", "title": "The Speckled Band", "section": "The Explanation", "score": 0.62}],
            "retrieved_sources": [{"source": "02.txt", "score": 0.62}],
            "citation_check": {"used": [1], "invalid": [7], "has_citation": True}, "latency_ms": 40}


def abstained(reason, score=0.28):
    return {"question": "q", "answer": "I don't know based on the provided documents.", "abstained": True,
            "abstain_reason": reason, "citations": [], "retrieved_sources": [{"source": "03.txt", "score": score}],
            "citation_check": {"used": [], "invalid": [], "has_citation": False}, "latency_ms": 12}


def test_ask_prints_citations_a_fabricated_marker_warning_and_both_kinds_of_abstention(monkeypatch, with_key, capsys):
    replies = iter([answered(), abstained("score_gate"), abstained("model", 0.5)])
    monkeypatch.setattr(cli, "answer", lambda question: next(replies))
    typed = iter(["What killed Julia Stoner?", "Who is Moriarty?", "Who is Mycroft?", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))
    run_cli(monkeypatch, "ask")
    out = capsys.readouterr().out
    assert "[1] The Speckled Band — The Explanation  (score 0.62)" in out
    assert "⚠ fabricated citation(s): [7]" in out
    assert f"(abstained — best retrieved score 0.28 is below the {RETRIEVAL_THRESHOLD} threshold)" in out
    assert "(abstained — the model found no answer in the excerpts; best retrieved score 0.5)" in out
    assert out.count("Latency:") == 3
    assert "  Retrieved:\n    03.txt — ?  (score 0.28)" in out  # a refusal shows what was retrieved


def test_ask_says_so_when_nothing_was_retrieved(monkeypatch, with_key, capsys):
    gate = abstained("score_gate")
    gate["retrieved_sources"] = []
    cli._print_result(gate)
    out = capsys.readouterr().out
    assert "(abstained — nothing was retrieved)" in out and "Retrieved:" not in out


def test_a_refusal_lists_the_retrieved_sections_best_first(capsys):
    refusal = abstained("model", 0.55)
    refusal["retrieved_sources"] = [
        {"source": "02.txt", "section": "The Death of Julia Stoner", "score": 0.547},
        {"source": "01.txt", "section": "Holmes Investigates", "score": 0.4}]
    cli._print_result(refusal)
    out = capsys.readouterr().out
    assert out.index("02.txt — The Death of Julia Stoner  (score 0.547)") < out.index("01.txt — Holmes Investigates  (score 0.4)")


def test_ask_exits_on_ctrl_d(monkeypatch, with_key, capsys):
    def eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    run_cli(monkeypatch, "ask")  # returns instead of raising


def test_eval_prints_the_table_with_its_settings_and_writes_the_full_answers(monkeypatch, with_key, ingested, tmp_path, capsys):
    monkeypatch.setattr(cli, "ANSWERS_PATH", tmp_path / "answers.md")
    run_cli(monkeypatch, "eval")
    captured = capsys.readouterr()
    assert captured.out.splitlines()[0].startswith(f"Threshold {RETRIEVAL_THRESHOLD} · top-{TOP_K} retrieval")
    for question_id in ("q1_red_headed_league_assistant", "abstain_moriarty", "q5_blue_carbuncle_thief", "q7_abstain_mycroft"):
        assert question_id in captured.out
    assert captured.out.count("\n  q") + captured.out.count("\n  abstain") == 9
    assert "Retrieval hit rate" in captured.out and "Hallucination rate" in captured.out
    assert "answers.md" in captured.err and "answers.md" not in captured.out  # the saved table stays clean
    assert (tmp_path / "answers.md").read_text().count("\n## ") == 9


def test_sweep_prints_scores_and_a_row_per_threshold(monkeypatch, with_key, ingested, capsys):
    run_cli(monkeypatch, "sweep", "0.2", "0.5")
    out = capsys.readouterr().out
    assert "Best retrieved score per question" in out and "q7_abstain_mycroft" in out
    assert any(line.split()[:1] == ["0.20"] for line in out.splitlines())
    assert any(line.split()[:1] == ["0.50"] for line in out.splitlines())


def test_sweep_defaults_to_a_range_when_no_thresholds_are_given(monkeypatch, with_key, ingested, capsys):
    run_cli(monkeypatch, "sweep")
    out = capsys.readouterr().out
    assert sum(1 for line in out.splitlines() if line.split()[:1] and line.split()[0] in {"0.20", "0.40", "0.60"}) == 3


def test_sweep_rejects_a_non_numeric_threshold(monkeypatch, with_key):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, "sweep", "high")
    assert "must be numbers" in str(exit_info.value)


def test_a_typo_in_a_questions_expected_source_is_caught_before_any_spend(monkeypatch, with_key, fake_openai, memory_qdrant, tmp_path):
    for name in ("predefined_questions.jsonl", "learner_questions.jsonl"):
        (tmp_path / name).write_text((DATA_DIR / name).read_text())
    bad = (tmp_path / "learner_questions.jsonl").read_text().replace("03_blue_carbuncle.txt", "03_blue_carbunkle.txt")
    (tmp_path / "learner_questions.jsonl").write_text(bad)
    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="03_blue_carbunkle.txt"):
        run_cli(monkeypatch, "eval")
    assert fake_openai.embed_calls == [] and fake_openai.chat_calls == []


# ─── the question files ─────────────────────────────────────────────────

QUESTION_FILES = ["predefined_questions.jsonl", "learner_questions.jsonl"]


def questions(name):
    return [json.loads(line) for line in (DATA_DIR / name).read_text().splitlines() if line.strip()]


def corpus_text(source):
    return (CORPUS_DIR / source).read_text().lower()


@pytest.mark.parametrize("name", QUESTION_FILES)
def test_question_files_are_well_formed(name):
    sources = {p.name for p in CORPUS_DIR.glob("*.txt")}
    for q in questions(name):
        assert {"id", "question", "guidance"} <= q.keys()
        if q.get("should_abstain"):
            assert q["expected_source"] is None
        else:
            assert q["expected_source"] in sources and q["expected_facts"]


def test_the_predefined_set_is_four_answerable_and_two_that_must_abstain():
    qs = questions("predefined_questions.jsonl")
    assert sum(1 for q in qs if q.get("should_abstain")) == 2 and len(qs) == 6


def test_my_questions_are_two_answerable_from_different_stories_and_one_that_must_abstain():
    qs = questions("learner_questions.jsonl")
    answerable = [q for q in qs if not q.get("should_abstain")]
    assert len(qs) == 3 and len(answerable) == 2 and len(qs) - len(answerable) == 1
    assert len({q["expected_source"] for q in answerable}) == 2


def test_ids_fit_the_eval_table_column():
    for name in QUESTION_FILES:
        assert all(len(q["id"]) <= 31 for q in questions(name))


def test_every_expected_fact_really_is_in_the_story_the_question_cites():
    for name in QUESTION_FILES:
        for q in questions(name):
            for fact in q.get("expected_facts", []):
                assert fact.lower() in corpus_text(q["expected_source"]), f"{q['id']}: {fact!r}"


def test_the_multi_hop_question_needs_more_than_one_section_of_its_story():
    [q6] = [q for q in questions("learner_questions.jsonl") if q["id"] == "q6_engineers_thumb_escape"]
    [doc] = [d for d in document_loader.load_corpus(CORPUS_DIR) if d["source"] == q6["expected_source"]]
    chunks = chunking.chunk_document(doc)
    sections_with_facts = {c["section"] for c in chunks for fact in q6["expected_facts"] if fact.lower() in c["text"].lower()}
    assert len(sections_with_facts) >= 2


@pytest.mark.parametrize("question_id, terms", [
    ("abstain_moriarty", ["moriarty"]),
    ("abstain_out_of_domain", ["boiling", "celsius"]),
    ("q7_abstain_mycroft", ["mycroft"]),
])
def test_the_must_abstain_questions_are_really_not_answerable_from_the_corpus(question_id, terms):
    everything = " ".join(corpus_text(p.name) for p in CORPUS_DIR.glob("*.txt"))
    assert any(q["id"] == question_id for name in QUESTION_FILES for q in questions(name))
    for term in terms:
        assert term not in everything
