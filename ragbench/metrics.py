"""Retrieval metrics, computed at the document level.

A retrieved chunk counts as relevant when it comes from one of the question's relevant documents.

- hit_rate@k: share of questions where at least one relevant doc appears in the top k.
- mrr@k:      mean reciprocal rank: 1 if the first relevant result is #1, 0.5 if #2, ... 0 if none.
- recall@k:   share of each question's relevant docs found in the top k, averaged.
"""
from __future__ import annotations

from .chunking import Chunk


def unique_docs(results: list[Chunk]) -> list[str]:
    """Doc ids in rank order, duplicates removed (several chunks can come from one doc)."""
    seen, out = set(), []
    for c in results:
        if c.doc_id not in seen:
            seen.add(c.doc_id)
            out.append(c.doc_id)
    return out


def hit(results: list[Chunk], relevant: frozenset[str]) -> float:
    return float(any(c.doc_id in relevant for c in results))


def reciprocal_rank(results: list[Chunk], relevant: frozenset[str]) -> float:
    for rank, doc_id in enumerate(unique_docs(results), start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def recall(results: list[Chunk], relevant: frozenset[str]) -> float:
    found = set(unique_docs(results)) & relevant
    return len(found) / len(relevant)
