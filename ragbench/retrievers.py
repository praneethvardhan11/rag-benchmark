"""Three retrieval strategies behind one interface.

- BM25Retriever:  keyword search (the classic search-engine algorithm). No model needed.
- DenseRetriever: semantic search with embeddings (meaning, not exact words).
- HybridRetriever: combines both with Reciprocal Rank Fusion (RRF).

Every retriever has .index(chunks) and .search(query, k) -> list[Chunk], best first.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Protocol

import numpy as np

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in is it of on or that the this to was what when "
    "where which who why will with do does can i you".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class Retriever(Protocol):
    name: str

    def index(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, k: int) -> list[Chunk]: ...


class BM25Retriever:
    """Okapi BM25. k1 controls term-frequency saturation, b controls length normalisation."""

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.term_freqs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_len = (sum(self.lengths) / len(chunks)) if chunks else 0.0
        doc_freq = Counter(term for tf in self.term_freqs for term in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def scores(self, query: str) -> np.ndarray:
        q_terms = tokenize(query)
        out = np.zeros(len(self.chunks))
        for i, tf in enumerate(self.term_freqs):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1))
            for t in q_terms:
                f = tf.get(t)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return out

    def search(self, query: str, k: int) -> list[Chunk]:
        s = self.scores(query)
        return [self.chunks[i] for i in np.argsort(-s, kind="stable")[:k]]


EmbedFn = Callable[[list[str]], np.ndarray]


def sentence_transformer_embedder(model_name: str) -> EmbedFn:
    """Load a free local embedding model (downloads once, ~90MB for MiniLM)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return lambda texts: np.asarray(model.encode(texts, normalize_embeddings=True, batch_size=64))


class DenseRetriever:
    def __init__(self, embed: EmbedFn, name: str = "dense"):
        self.embed, self.name = embed, name

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.vectors = _normalise(self.embed([c.text for c in chunks]))

    def search(self, query: str, k: int) -> list[Chunk]:
        q = _normalise(self.embed([query]))[0]
        s = self.vectors @ q
        return [self.chunks[i] for i in np.argsort(-s, kind="stable")[:k]]


class HybridRetriever:
    """Reciprocal Rank Fusion: score = sum over retrievers of 1 / (rrf_k + rank)."""

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 50):
        self.retrievers, self.rrf_k, self.depth = retrievers, rrf_k, depth
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def index(self, chunks: list[Chunk]) -> None:
        for r in self.retrievers:
            r.index(chunks)

    def search(self, query: str, k: int) -> list[Chunk]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for r in self.retrievers:
            for rank, c in enumerate(r.search(query, self.depth), start=1):
                fused[c.chunk_id] = fused.get(c.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
                by_id[c.chunk_id] = c
        best = sorted(fused, key=lambda cid: -fused[cid])[:k]
        return [by_id[cid] for cid in best]


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(norms == 0, 1, norms)


ScoreFn = Callable[[str, list[str]], np.ndarray]


def cross_encoder_scorer(model_name: str) -> ScoreFn:
    """Load a free local cross-encoder (reads question + passage together, ~90MB)."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)
    return lambda query, texts: np.asarray(model.predict([(query, t) for t in texts]))


class RerankRetriever:
    """Fetch `depth` candidates from a base retriever, then re-sort them with a cross-encoder."""

    def __init__(self, base: Retriever, score: ScoreFn, depth: int = 30):
        self.base, self.score, self.depth = base, score, depth
        self.name = f"{base.name}+rerank"

    def index(self, chunks: list[Chunk]) -> None:
        self.base.index(chunks)

    def search(self, query: str, k: int) -> list[Chunk]:
        candidates = self.base.search(query, self.depth)
        if not candidates:
            return []
        scores = self.score(query, [c.text for c in candidates])
        order = np.argsort(-scores, kind="stable")[:k]
        return [candidates[i] for i in order]
