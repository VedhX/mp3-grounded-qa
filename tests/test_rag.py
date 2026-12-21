"""Unit tests for the carried-over pipeline: loading, chunking, embedding, vector store and
retrieval. All offline (see conftest.py)."""
import json
import re
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import APIConnectionError
from qdrant_client import QdrantClient

from config.settings import (
    CHUNK_OVERLAP, COLLECTION_NAME, CORPUS_DIR, DATA_DIR, TARGET_CHUNK_SIZE, Settings,
)
from pydantic import ValidationError
from src.rag import chunking, document_loader, embeddings, retriever, vector_store
from tests.conftest import fake_vector, make_doc, real_chunks

# ─── settings ───────────────────────────────────────────────────────────


def test_threshold_defaults_to_0_30_and_reads_the_environment(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_THRESHOLD", raising=False)
    assert Settings(_env_file=None).RETRIEVAL_THRESHOLD == 0.30
    monkeypatch.setenv("RETRIEVAL_THRESHOLD", "0.45")
    assert Settings(_env_file=None).RETRIEVAL_THRESHOLD == 0.45


def test_threshold_outside_0_to_1_is_rejected_with_a_clear_error(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_THRESHOLD", "30")
    with pytest.raises(ValidationError, match="RETRIEVAL_THRESHOLD"):
        Settings(_env_file=None)


def test_top_k_defaults_to_3_and_is_tunable_under_its_own_name(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_TOP_K", raising=False)
    assert Settings(_env_file=None).RETRIEVAL_TOP_K == 3
    monkeypatch.setenv("RETRIEVAL_TOP_K", "5")
    assert Settings(_env_file=None).RETRIEVAL_TOP_K == 5
    monkeypatch.setenv("RETRIEVAL_TOP_K", "0")
    with pytest.raises(ValidationError, match="RETRIEVAL_TOP_K"):
        Settings(_env_file=None)


def test_a_shared_env_file_cannot_change_pinned_settings(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=sk-x\nQDRANT_COLLECTION=capstone_docs\nTOP_K=9\nCHUNK_OVERLAP=1\nCOHERE_API_KEY=y\n")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    loaded = Settings(_env_file=env)
    assert loaded.OPENAI_API_KEY == "sk-x" and loaded.RETRIEVAL_TOP_K == 3  # the capstone's TOP_K=9 is ignored
    assert COLLECTION_NAME == "mp3_sherlock" and CHUNK_OVERLAP == 80


# ─── document_loader ────────────────────────────────────────────────────


def test_load_corpus_reads_all_five_stories_in_filename_order():
    docs = document_loader.load_corpus(CORPUS_DIR)
    assert [d["source"] for d in docs] == [
        "01_red_headed_league.txt", "02_speckled_band.txt", "03_blue_carbuncle.txt",
        "04_engineers_thumb.txt", "05_scandal_in_bohemia.txt",
    ]
    assert docs[0]["title"] == "The Red-Headed League"
    assert docs[4]["title"] == "A Scandal in Bohemia"
    assert all(d["text"] for d in docs)


def test_load_corpus_title_skips_leading_blank_lines(tmp_path):
    (tmp_path / "a.txt").write_text("\n\n  My Title  \n\nBody text here.\n")
    [doc] = document_loader.load_corpus(tmp_path)
    assert doc["title"] == "My Title"


def test_load_corpus_raises_when_no_txt_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        document_loader.load_corpus(tmp_path)


# ─── chunking ───────────────────────────────────────────────────────────


def test_chunks_have_required_keys_and_respect_size_limit():
    for chunk in real_chunks():
        assert {"source", "title", "section", "text", "chunk_index"} <= chunk.keys()
        assert chunk["text"].strip()
        assert len(chunk["text"]) <= TARGET_CHUNK_SIZE


def test_chunk_count_is_in_a_sane_range():
    assert 30 <= len(real_chunks()) <= 200


def test_section_headers_become_section_names_and_not_chunk_text():
    [doc] = [d for d in document_loader.load_corpus(CORPUS_DIR) if d["source"].startswith("01_")]
    chunks = chunking.chunk_document(doc)
    sections = {c["section"] for c in chunks}
    assert {"Introduction", "The Strange Work", "The Capture"} <= sections
    for header in sections - {"Introduction"}:
        assert not any(c["text"].startswith(header) for c in chunks)


def test_chunks_never_cross_a_section_boundary():
    [doc] = [d for d in document_loader.load_corpus(CORPUS_DIR) if d["source"].startswith("02_")]
    chunks = chunking.chunk_document(doc)
    holding_the_dummy_rope = [c for c in chunks if "bell-rope that connects to nothing" in c["text"]]
    assert [c["section"] for c in holding_the_dummy_rope] == ["Holmes Investigates"]


def test_no_sentence_of_the_corpus_is_lost():
    for doc in document_loader.load_corpus(CORPUS_DIR):
        flat = " ".join(" ".join(c["text"].split()) for c in chunking.chunk_document(doc))
        for paragraph in re.split(r"\n\s*\n", doc["text"])[1:]:
            if chunking._is_section_header(paragraph):
                continue
            for sentence in chunking._split_sentences(paragraph):
                assert " ".join(sentence.split()) in flat, sentence


def test_chunk_index_is_sequential_per_document():
    for doc in document_loader.load_corpus(CORPUS_DIR):
        chunks = chunking.chunk_document(doc)
        assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_long_paragraph_splits_on_sentence_boundaries_with_overlap():
    sentences = [f"Sentence number {i} says something rather ordinary about the case." for i in range(20)]
    chunks = chunking.chunk_document(make_doc(" ".join(sentences)))
    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        assert len(current["text"]) <= TARGET_CHUNK_SIZE
        opening = current["text"].removeprefix("… ")[:30]
        assert opening in previous["text"][-(CHUNK_OVERLAP + 5):], "next chunk should open with the end of the previous"


def test_paragraph_boundary_starts_a_fresh_chunk_without_overlap():
    first = " ".join(f"Alpha sentence {i} is here." for i in range(10))[:300].rsplit(".", 1)[0] + "."
    second = "Beta paragraph begins here. " + "It continues for a while. " * 8
    chunks = chunking.chunk_document(make_doc(f"{first}\n\n{second.strip()}"))
    assert len(chunks) == 2
    assert chunks[1]["text"].startswith("Beta paragraph begins here.")


def test_short_paragraphs_in_one_section_share_a_chunk():
    chunks = chunking.chunk_document(make_doc("First short paragraph.\n\nSecond short paragraph."))
    assert len(chunks) == 1
    assert chunks[0]["text"] == "First short paragraph.\n\nSecond short paragraph."


def test_oversized_sentence_is_wrapped_at_word_boundaries():
    giant = " ".join(["word"] * 400)  # one 1999-char sentence
    chunks = chunking.chunk_document(make_doc(giant))
    assert len(chunks) >= 4
    assert all(len(c["text"]) <= TARGET_CHUNK_SIZE for c in chunks)
    assert all(not c["text"].endswith("wor") for c in chunks)  # never splits mid-word


def test_document_without_headers_uses_introduction_section():
    [chunk] = chunking.chunk_document(make_doc("Just one paragraph with no header at all."))
    assert chunk["section"] == "Introduction"


# ─── embeddings ─────────────────────────────────────────────────────────


def test_embed_texts_batches_and_preserves_input_order(fake_openai):
    texts = [f"text number {i}" for i in range(250)]
    vectors = embeddings.embed_texts(texts)
    assert [len(batch) for batch in fake_openai.embed_calls] == [100, 100, 50]
    assert vectors == [fake_vector(t) for t in texts]


def test_embed_texts_empty_input_makes_no_api_call(fake_openai):
    assert embeddings.embed_texts([]) == []
    assert fake_openai.embed_calls == []


def test_get_embedding_returns_a_single_vector(fake_openai):
    assert embeddings.get_embedding("hello there") == fake_vector("hello there")


def connection_error():
    return APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))


def test_retry_recovers_from_transient_errors():
    outcomes = [connection_error(), connection_error(), "ok"]

    def flaky():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with patch.object(embeddings.time, "sleep") as sleep:
        assert embeddings.with_retries(flaky) == "ok"
    assert [c.args[0] for c in sleep.call_args_list] == [1.0, 2.0]


def test_retry_gives_up_after_the_last_attempt():
    def always_fails():
        raise connection_error()

    with patch.object(embeddings.time, "sleep"), pytest.raises(APIConnectionError):
        embeddings.with_retries(always_fails, attempts=3)


def test_retry_does_not_swallow_non_transient_errors():
    def bug():
        raise ValueError("not an API problem")

    with pytest.raises(ValueError):
        embeddings.with_retries(bug)


def test_openai_client_uses_key_and_base_url_from_settings(monkeypatch):
    built = MagicMock()
    monkeypatch.setattr(embeddings, "OpenAI", built)
    monkeypatch.setattr(embeddings.settings, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(embeddings.settings, "OPENAI_BASE_URL", "https://proxy.invalid/v1")
    embeddings.get_openai()
    built.assert_called_once_with(api_key="sk-test", base_url="https://proxy.invalid/v1")


def test_openai_client_leaves_unset_values_to_the_sdk_defaults(monkeypatch):
    built = MagicMock()
    monkeypatch.setattr(embeddings, "OpenAI", built)
    monkeypatch.setattr(embeddings.settings, "OPENAI_API_KEY", "")
    monkeypatch.setattr(embeddings.settings, "OPENAI_BASE_URL", "")
    embeddings.get_openai()
    built.assert_called_once_with(api_key=None, base_url=None)


# ─── vector_store ───────────────────────────────────────────────────────


def test_qdrant_uses_a_server_when_qdrant_url_is_set(monkeypatch):
    built = MagicMock()
    monkeypatch.setattr(vector_store, "QdrantClient", built)
    monkeypatch.setattr(vector_store.settings, "QDRANT_URL", "https://cluster.invalid:6333")
    monkeypatch.setattr(vector_store.settings, "QDRANT_API_KEY", "")
    monkeypatch.setattr(vector_store.settings, "QDRANT_TIMEOUT", 45)
    vector_store.get_qdrant()
    built.assert_called_once_with(url="https://cluster.invalid:6333", api_key=None, timeout=45)


def test_qdrant_falls_back_to_embedded_storage_when_url_is_unset(tmp_path):
    client = vector_store.get_qdrant()
    try:
        assert (tmp_path / "qdrant").exists()
        assert isinstance(client, QdrantClient)
    finally:
        client.close()


def test_setup_collection_starts_empty_each_time(fake_openai, memory_qdrant):
    vector_store.setup_collection()
    vector_store.ingest_chunks(chunking.chunk_document(make_doc("Some text to store.")))
    assert memory_qdrant.count(COLLECTION_NAME).count == 1
    vector_store.setup_collection()
    assert memory_qdrant.count(COLLECTION_NAME).count == 0


def test_ingest_stores_every_chunk_with_its_payload(ingested, memory_qdrant):
    assert memory_qdrant.count(COLLECTION_NAME).count == len(ingested)
    points, _ = memory_qdrant.scroll(COLLECTION_NAME, limit=1, with_payload=True)
    assert {"source", "title", "section", "text", "chunk_index"} <= points[0].payload.keys()


def test_ingest_embeds_title_and_section_with_the_chunk_text(fake_openai, memory_qdrant):
    vector_store.setup_collection()
    [chunk] = chunking.chunk_document(make_doc("He confesses everything."))
    vector_store.ingest_chunks([chunk])
    assert fake_openai.embed_calls[-1] == ["Test Story — Introduction\nHe confesses everything."]


def test_reingesting_is_idempotent(ingested, memory_qdrant):
    vector_store.setup_collection()
    vector_store.ingest_chunks(ingested)
    assert memory_qdrant.count(COLLECTION_NAME).count == len(ingested)


def test_upserting_the_same_chunk_twice_overwrites_it(fake_openai, memory_qdrant):
    vector_store.setup_collection()
    chunks = chunking.chunk_document(make_doc("Same chunk."))
    vector_store.ingest_chunks(chunks)
    vector_store.ingest_chunks(chunks)  # no setup_collection in between
    assert memory_qdrant.count(COLLECTION_NAME).count == 1


# ─── retriever ──────────────────────────────────────────────────────────


def test_retrieve_returns_k_chunks_best_first_with_scores(ingested):
    results = retriever.retrieve("Who was the assistant at Jabez Wilson's pawnshop?", k=3)
    assert len(results) == 3
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert {"source", "title", "section", "text", "score"} <= results[0].keys()


def test_scores_are_rounded_to_three_decimals_so_what_you_see_is_what_the_gate_compares(ingested):
    for result in retriever.retrieve("What killed Julia Stoner at Stoke Moran?", k=3):
        assert result["score"] == round(result["score"], 3)


def test_retrieve_plumbing_finds_the_answerable_questions_sources(ingested):
    # Lexical fake embeddings, so this proves wiring (right payloads, right ranking direction),
    # not real-embedding quality.
    answerable = [json.loads(line) for line in (DATA_DIR / "predefined_questions.jsonl").read_text().splitlines()]
    answerable = [q for q in answerable if q.get("expected_source")]
    assert len(answerable) == 4
    for q in answerable:
        sources = {r["source"] for r in retriever.retrieve(q["question"], k=3)}
        assert q["expected_source"] in sources, q["id"]


def test_retrieve_before_ingest_explains_what_to_do_and_spends_nothing(fake_openai, memory_qdrant):
    with pytest.raises(RuntimeError, match="mp3_grounded_qa.py ingest"):
        retriever.retrieve("anything")
    assert fake_openai.embed_calls == []
