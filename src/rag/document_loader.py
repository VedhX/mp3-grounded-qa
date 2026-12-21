"""
Document Loading.
Reads the source knowledge base from data/raw_markdown/ into plain dicts, ready for chunking.

Functions:
- load_corpus(corpus_dir): Reads every .txt file; the first non-empty line is the story title.
"""

from __future__ import annotations

from pathlib import Path

from config.logging_config import setup_logger
from src.schemas.rag import Document

logger = setup_logger(__name__)


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Read every .txt file in the corpus directory, sorted by filename.

    Returns a list of dicts, each with: source (filename), title (first non-empty line),
    and text (full content).
    """
    docs: list[Document] = []
    for path in sorted(Path(corpus_dir).glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        title = next((line.strip() for line in text.splitlines() if line.strip()), path.stem)
        docs.append({"source": path.name, "title": title, "text": text})
    if not docs:
        raise FileNotFoundError(f"No .txt files found in {corpus_dir}")
    logger.info("Loaded %d documents from %s", len(docs), corpus_dir)
    return docs
