"""Logic behind the live demo (no UI, no network): search comparison and the saved AI answers."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragbench.chunking import chunk_documents
from ragbench.data import Document, Question
from ragbench.metrics import unique_docs
from ragbench.retrievers import BM25Retriever, DenseRetriever, HybridRetriever

METHODS = {"keyword": "bm25", "meaning": "dense", "hybrid": "hybrid"}


@dataclass(frozen=True)
class Hit:
    doc_id: str
    title: str
    snippet: str
    is_gold: bool


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def gold_docs(claim: str, questions: list[Question]) -> frozenset[str]:
    """Answer-key docs for a SciFact claim (empty for a claim typed by a visitor)."""
    key = _norm(claim)
    for q in questions:
        if _norm(q.question) == key:
            return frozenset(q.relevant_docs)  # the answer key the retrieval benchmark grades against
    return frozenset()


def split_title(text: str) -> tuple[str, str]:
    """SciFact files are 'Title. Abstract'."""
    title, sep, body = text.partition(". ")
    return (title.strip(), body.strip()) if sep else ("", text.strip())


def chunk_vectors(docs: list[Document], embed, chunk_size: int = 2000) -> np.ndarray:
    """Embed the demo's chunks ahead of time (scripts/build_space.py), so the Space starts fast."""
    return np.asarray(embed([c.text for c in chunk_documents(docs, chunk_size, 0)]), dtype=np.float32)


class DemoSearch:
    def __init__(
        self,
        docs: list[Document],
        embed,
        questions: list[Question] | None = None,
        chunk_size: int = 2000,
        vectors: np.ndarray | None = None,
    ):
        self.docs = {d.doc_id: d for d in docs}
        self.questions = questions or []
        chunks = chunk_documents(docs, chunk_size, 0)
        keyword, hybrid_keyword, dense = BM25Retriever(), BM25Retriever(), DenseRetriever(embed)
        keyword.index(chunks)
        hybrid_keyword.index(chunks)
        if vectors is not None:  # precomputed: only queries get embedded
            if len(vectors) != len(chunks):
                raise ValueError(f"vectors has {len(vectors)} rows but there are {len(chunks)} chunks: rebuild the Space")
            dense.chunks = chunks
            dense.vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        else:
            dense.index(chunks)
        self.retrievers = {"keyword": keyword, "meaning": dense, "hybrid": HybridRetriever([hybrid_keyword, dense])}

    def has_answer_key(self, query: str) -> bool:
        return bool(gold_docs(query, self.questions))

    def hit(self, doc_id: str, gold: frozenset[str], snippet_chars: int = 320) -> Hit:
        doc = self.docs.get(doc_id)
        if doc is None:
            return Hit(doc_id, "", "", doc_id in gold)
        title, body = split_title(doc.text)
        snippet = body if len(body) <= snippet_chars else body[:snippet_chars].rsplit(" ", 1)[0] + "…"
        return Hit(doc_id, title, snippet, doc_id in gold)

    def search(self, query: str, k: int = 5) -> dict[str, list[Hit]]:
        if not query.strip():
            return {name: [] for name in self.retrievers}
        gold = gold_docs(query, self.questions)
        out = {}
        for name, retriever in self.retrievers.items():
            doc_ids = unique_docs(retriever.search(query, k * 3))[:k]
            out[name] = [self.hit(d, gold) for d in doc_ids]
        return out


def load_graded(path: str | Path, setup: str = "hybrid/2000") -> list[dict]:
    """Saved answers for one retrieval setup (a run can answer with several)."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r = dict(r)
            if r.get("setup", setup) != setup:
                continue
            r["correct"] = r["correct"] == "True"
            for key in ("cited_docs", "shown_docs", "gold_docs"):
                r[key] = r[key].split()
            rows.append(r)
    return rows


def _overconfident(r: dict) -> bool:
    return r["expected"] == "NOT_ENOUGH_INFO" and r["verdict"] in ("SUPPORT", "CONTRADICT")


def filter_graded(rows: list[dict], kind: str) -> list[dict]:
    keep = {
        "all": lambda r: True,
        "correct": lambda r: r["correct"],
        "wrong": lambda r: not r["correct"],
        "overconfident": _overconfident,
    }[kind]
    return [r for r in rows if keep(r)]


def headline(graded: list[dict], results_csv: str | Path) -> dict:
    graded = [r for r in graded if r["expected"]]  # the benchmark leaves out claims with conflicting evidence
    found = [r for r in graded if set(r["shown_docs"]) & set(r["gold_docs"])]
    with open(results_csv, newline="", encoding="utf-8") as f:
        retrieval = list(csv.DictReader(f))
    best = max(retrieval, key=lambda r: (float(r["mrr"]), float(r["hit_rate"])))
    return {
        "claims": len(graded),
        "verdict_accuracy": sum(r["correct"] for r in graded) / len(graded),
        "accuracy_when_found": sum(r["correct"] for r in found) / len(found) if found else float("nan"),
        "no_info_claims": sum(r["expected"] == "NOT_ENOUGH_INFO" and not r["gold_docs"] for r in graded),
        # Only claims no abstract settles (not retrieval misses), to match the README's "15 of 35".
        "overconfident": sum(_overconfident(r) and not r["gold_docs"] for r in graded),
        "best_retriever": best["retriever"],
        "best_hit_rate": float(best["hit_rate"]),
        "best_mrr": float(best["mrr"]),
    }
