"""Split documents into overlapping chunks."""
from __future__ import annotations

from dataclasses import dataclass

from .data import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into pieces of at most `size` characters, each overlapping the last by `overlap`.

    Prefers to end a piece at a sentence boundary when one is in the second half of the window.
    """
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    text = " ".join(text.split())
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut >= start + size // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_documents(docs: list[Document], size: int, overlap: int) -> list[Chunk]:
    return [
        Chunk(chunk_id=f"{d.doc_id}#{i}", doc_id=d.doc_id, text=piece)
        for d in docs
        for i, piece in enumerate(split_text(d.text, size, overlap))
    ]
