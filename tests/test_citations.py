"""format_context and validate_citations: numbering the excerpts and checking the [n] markers."""
from src.rag.generator import format_context, validate_citations
from tests.conftest import make_chunk


def test_format_context_numbers_chunks_and_builds_a_parallel_source_map():
    chunks = [
        make_chunk("02.txt", 0.81, "The Speckled Band", "The Explanation", "The snake used the ventilator."),
        make_chunk("04.txt", 0.55, "The Engineer's Thumb", "Escape", "He fled through a panel."),
    ]
    context, sources = format_context(chunks)
    assert context == (
        '[1] (from "The Speckled Band" — The Explanation)\nThe snake used the ventilator.\n\n'
        '[2] (from "The Engineer\'s Thumb" — Escape)\nHe fled through a panel.'
    )
    assert sources == [
        {"n": 1, "source": "02.txt", "title": "The Speckled Band", "section": "The Explanation", "score": 0.81},
        {"n": 2, "source": "04.txt", "title": "The Engineer's Thumb", "section": "Escape", "score": 0.55},
    ]


def test_format_context_of_nothing_is_empty():
    assert format_context([]) == ("", [])


def test_format_context_numbering_matches_source_positions():
    chunks = [make_chunk(f"{i}.txt") for i in range(5)]
    context, sources = format_context(chunks)
    assert [s["n"] for s in sources] == [1, 2, 3, 4, 5]
    assert [s["source"] for s in sources] == [c["source"] for c in chunks]
    assert all(f"[{n}] (from" in context for n in range(1, 6))


def test_format_context_tolerates_a_chunk_without_a_score():
    chunk = make_chunk()
    del chunk["score"]
    _, [source] = format_context([chunk])
    assert source["score"] == 0.0


def test_validate_accepts_real_markers_and_flags_none_as_invalid():
    check = validate_citations("The adder [1] came via the ventilator [2].", 2)
    assert check == {"used": [1, 2], "invalid": [], "has_citation": True}


def test_validate_flags_a_fabricated_marker():
    check = validate_citations("An outside fact [3].", 2)
    assert check == {"used": [], "invalid": [3], "has_citation": False}


def test_validate_separates_real_from_fabricated_in_one_answer():
    check = validate_citations("True [1] but also [7], and [2].", 3)
    assert check["used"] == [1, 2] and check["invalid"] == [7] and check["has_citation"]


def test_validate_treats_zero_and_out_of_range_as_invalid():
    check = validate_citations("x [0] y [4]", 3)
    assert check == {"used": [], "invalid": [0, 4], "has_citation": False}


def test_every_marker_is_either_used_or_invalid_never_both_or_neither():
    text = "a [1] b [2] c [3] d [0] e [4] f [9] g [1, 8]"
    check = validate_citations(text, 3)
    assert set(check["used"]).isdisjoint(check["invalid"])
    assert set(check["used"]) | set(check["invalid"]) == {0, 1, 2, 3, 4, 8, 9}


def test_validate_deduplicates_and_sorts():
    check = validate_citations("a [2] b [1] c [2] d [9] e [9]", 2)
    assert check["used"] == [1, 2] and check["invalid"] == [9]


def test_validate_reads_adjacent_and_comma_separated_markers():
    assert validate_citations("claim [1][2]", 3)["used"] == [1, 2]
    assert validate_citations("claim [1, 3]", 3)["used"] == [1, 3]
    assert validate_citations("claim [1, 5]", 3) == {"used": [1], "invalid": [5], "has_citation": True}


def test_validate_ignores_brackets_that_are_not_markers():
    check = validate_citations("see [a] and [] and [1.5] and (3) and [2024-01]", 3)
    assert check == {"used": [], "invalid": [], "has_citation": False}


def test_validate_with_no_sources_makes_every_marker_fabricated():
    check = validate_citations("It was the butler [1].", 0)
    assert check == {"used": [], "invalid": [1], "has_citation": False}


def test_validate_on_an_uncited_answer():
    assert validate_citations("Plain text, no markers.", 3) == {"used": [], "invalid": [], "has_citation": False}
