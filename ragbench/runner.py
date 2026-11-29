"""Run every combination of chunk size x retriever and measure quality and speed."""
from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass
from typing import Callable

from . import metrics
from .chunking import chunk_documents
from .data import Document, Question
from .retrievers import Retriever


@dataclass
class Result:
    retriever: str
    chunk_size: int
    overlap: int
    num_chunks: int
    hit_rate: float
    mrr: float
    recall: float
    index_seconds: float
    ms_per_query: float

    def as_dict(self) -> dict:
        return asdict(self)


def run_benchmark(
    docs: list[Document],
    questions: list[Question],
    chunk_settings: list[tuple[int, int]],
    retriever_factories: dict[str, Callable[[], Retriever]],
    k: int = 5,
    progress: Callable[[str], None] = print,
) -> list[Result]:
    """chunk_settings: [(size, overlap), ...]. retriever_factories: name -> function making a fresh retriever."""
    results = []
    for (size, overlap), (name, make) in itertools.product(chunk_settings, retriever_factories.items()):
        progress(f"  {name:<22} chunk={size:<5} overlap={overlap:<4} ...")
        chunks = chunk_documents(docs, size, overlap)
        retriever = make()

        t0 = time.perf_counter()
        retriever.index(chunks)
        index_s = time.perf_counter() - t0

        if questions:  # warm-up query so model loading isn't counted as search time
            retriever.search(questions[0].question, k)

        hits = rrs = recs = 0.0
        t0 = time.perf_counter()
        for q in questions:
            found = retriever.search(q.question, k)
            hits += metrics.hit(found, q.relevant_docs)
            rrs += metrics.reciprocal_rank(found, q.relevant_docs)
            recs += metrics.recall(found, q.relevant_docs)
        query_s = time.perf_counter() - t0

        n = len(questions)
        results.append(
            Result(
                retriever=name,
                chunk_size=size,
                overlap=overlap,
                num_chunks=len(chunks),
                hit_rate=hits / n,
                mrr=rrs / n,
                recall=recs / n,
                index_seconds=index_s,
                ms_per_query=1000 * query_s / n,
            )
        )
    return results
