"""Command line entry point.

    python -m ragbench --config configs/sample.yaml
"""
from __future__ import annotations

import argparse
import sys

import yaml

from .data import load_documents, load_questions
from .report import best, save, to_markdown
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankRetriever,
    cross_encoder_scorer,
    sentence_transformer_embedder,
)
from .runner import run_benchmark


def build_factories(names: list[str], embedding_model: str, reranker_model: str):
    embedder = None
    scorer = None

    def get_embedder():
        nonlocal embedder
        if embedder is None:
            print(f"Loading embedding model {embedding_model} (first time downloads it)...")
            embedder = sentence_transformer_embedder(embedding_model)
        return embedder

    def get_scorer():
        nonlocal scorer
        if scorer is None:
            print(f"Loading reranker {reranker_model} (first time downloads it)...")
            scorer = cross_encoder_scorer(reranker_model)
        return scorer

    available = {
        "bm25": lambda: BM25Retriever(),
        "dense": lambda: DenseRetriever(get_embedder()),
        "hybrid": lambda: HybridRetriever([BM25Retriever(), DenseRetriever(get_embedder())]),
        "hybrid+rerank": lambda: RerankRetriever(
            HybridRetriever([BM25Retriever(), DenseRetriever(get_embedder())]), get_scorer()
        ),
    }
    unknown = set(names) - set(available)
    if unknown:
        sys.exit(f"Unknown retriever(s): {', '.join(sorted(unknown))}. Choose from: {', '.join(available)}")
    return {n: available[n] for n in names}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ragbench", description="Benchmark RAG retrieval setups.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file")
    args = parser.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    docs = load_documents(cfg["documents"])
    questions = load_questions(cfg["questions"])
    k = cfg.get("k", 5)
    chunk_settings = [(c["size"], c["overlap"]) for c in cfg["chunking"]]
    factories = build_factories(
        cfg["retrievers"],
        cfg.get("embedding_model", "all-MiniLM-L6-v2"),
        cfg.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    )

    print(f"Loaded {len(docs)} documents and {len(questions)} questions.")
    print(f"Running {len(chunk_settings) * len(factories)} experiments:")
    results = run_benchmark(docs, questions, chunk_settings, factories, k=k)

    paths = save(results, cfg.get("output_dir", "results"), k)
    winner = best(results)
    print("\n" + to_markdown(results, k))
    print(f"\nBest setup: {winner.retriever} with chunk size {winner.chunk_size}")
    print("Saved: " + ", ".join(str(p) for p in paths.values()))


if __name__ == "__main__":
    main()
