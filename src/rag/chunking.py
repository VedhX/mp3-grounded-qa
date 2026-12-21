"""
Text Splitting and Chunking Strategies.
Breaks each document into small, self-contained chunks before embedding. The strategy is
section- and sentence-aware, tuned for narrative prose with short header lines:
- Short single lines with no sentence-ending punctuation become section names.
- Paragraphs are packed on sentence boundaries into chunks of at most TARGET_CHUNK_SIZE characters.
- A chunk never crosses a section boundary.
- A chunk that has to break mid-paragraph opens with the last ~CHUNK_OVERLAP characters of the
  previous one; a break at a paragraph boundary starts fresh.
- A single sentence longer than the limit is wrapped at word boundaries as a last resort.

Functions:
- chunk_document(doc): Returns the chunks of one document, each with its title and section.
"""

from __future__ import annotations

import re

from config.settings import CHUNK_OVERLAP, MIN_CHUNK_SIZE, TARGET_CHUNK_SIZE
from src.schemas.rag import Document, DocumentChunk

# A sentence ends at . ! or ? (optionally followed by a closing quote) and the next one starts
# with a capital letter or an opening quote.
_SENTENCE_BREAK = re.compile(r'(?:(?<=[.!?])|(?<=[.!?]["”’]))\s+(?=["“‘A-Z])')
_HEADER_MAX_LEN = 70


def _split_sentences(paragraph: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_BREAK.split(paragraph.strip()) if s.strip()]


def _wrap_words(text: str, limit: int) -> list[str]:
    """Last-resort split of an over-long sentence at word boundaries."""
    pieces: list[str] = []
    current = ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > limit:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def _is_section_header(paragraph: str) -> bool:
    """A short single line with no sentence-ending punctuation is a section header."""
    line = paragraph.strip()
    return (
        "\n" not in line
        and len(line) <= _HEADER_MAX_LEN
        and not line.endswith((".", "!", "?", ":", ";", ",", '"', "”"))
    )


def _join(parts: list[tuple[str, bool]]) -> str:
    """Render (sentence, starts_new_paragraph) parts back into chunk text."""
    text = ""
    for i, (sentence, starts_paragraph) in enumerate(parts):
        text += sentence if i == 0 else ("\n\n" if starts_paragraph else " ") + sentence
    return text


def _overlap_tail(text: str) -> str:
    """The last CHUNK_OVERLAP characters of a finished chunk, to open the next one with.

    Starts on a sentence boundary when the final sentence fits; otherwise starts at a word
    boundary and is marked with a leading ellipsis."""
    flat = " ".join(text.split())
    if len(flat) <= CHUNK_OVERLAP:
        return ""
    window = flat[-CHUNK_OVERLAP:]
    breaks = list(_SENTENCE_BREAK.finditer(window))
    if breaks:
        return window[breaks[-1].end():]
    start = 0 if flat[-CHUNK_OVERLAP - 1] == " " else window.find(" ") + 1
    return "… " + window[start:]


def _pack_section(paragraphs: list[str]) -> list[str]:
    """Pack a section's paragraphs into chunks of at most TARGET_CHUNK_SIZE characters."""
    units: list[tuple[str, bool]] = []
    for paragraph in paragraphs:
        starts_paragraph = True
        for sentence in _split_sentences(paragraph):
            pieces = _wrap_words(sentence, TARGET_CHUNK_SIZE) if len(sentence) > TARGET_CHUNK_SIZE else [sentence]
            for piece in pieces:
                units.append((piece, starts_paragraph))
                starts_paragraph = False

    chunks: list[str] = []
    current: list[tuple[str, bool]] = []
    for unit in units:
        piece, starts_paragraph = unit
        if current:
            overflow = len(_join(current + [unit])) > TARGET_CHUNK_SIZE
            paragraph_break = starts_paragraph and len(_join(current)) >= MIN_CHUNK_SIZE
            if overflow or paragraph_break:
                finished = _join(current)
                chunks.append(finished)
                current = []
                if overflow and not starts_paragraph:  # mid-paragraph break: carry a little context
                    tail = _overlap_tail(finished)
                    if tail and len(tail) + 1 + len(piece) <= TARGET_CHUNK_SIZE:
                        current = [(tail, False)]
        current.append((piece, starts_paragraph if current else False))
    if current:
        chunks.append(_join(current))
    return chunks


def chunk_document(doc: Document) -> list[DocumentChunk]:
    """Split a document into chunks, each a dict with: source, title, section, text, chunk_index.

    Section names come from short header lines; text before the first header is
    "Introduction".
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc["text"]) if p.strip()]
    if paragraphs and paragraphs[0] == doc["title"]:
        paragraphs = paragraphs[1:]

    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for paragraph in paragraphs:
        if _is_section_header(paragraph):
            sections.append((paragraph, []))
        else:
            sections[-1][1].append(paragraph)

    chunks: list[DocumentChunk] = []
    for section, section_paragraphs in sections:
        for text in _pack_section(section_paragraphs):
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": section,
                "text": text,
                "chunk_index": len(chunks),
            })
    return chunks
