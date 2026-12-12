"""Command line entry point.

    python -m ragbench --config configs/sample.yaml
"""
from __future__ import annotations

import argparse
import sys

import yaml

from .answering import run_answers
from .data import load_documents, load_questions
from .llm import CachedClient, ChatClient, DailyLimitReached, LLMError
from .report import answers_markdown, best, save, save_answers, to_markdown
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


def build_client(llm_cfg: dict, cache_dir: str) -> CachedClient:
    client = ChatClient(
        base_url=llm_cfg["base_url"],
        model=llm_cfg["model"],
        api_key_env=llm_cfg.get("api_key_env"),
        temperature=llm_cfg.get("temperature", 0.0),
        requests_per_minute=llm_cfg.get("requests_per_minute"),
    )
    key = (llm_cfg["base_url"].rstrip("/"), llm_cfg["model"], llm_cfg.get("temperature", 0.0))
    return CachedClient(client, cache_dir, key)


def answer_setups(answer_cfg: dict, cfg: dict) -> list[tuple[str, int, int]]:
    """Check each answer setup was also run in retrieval; return (retriever, size, overlap)."""
    overlaps = {c["size"]: c["overlap"] for c in cfg["chunking"]}
    setups = []
    for s in answer_cfg.get("setups", []):
        name, size = s["retriever"], s["chunk_size"]
        if name not in cfg["retrievers"] or size not in overlaps:
            sys.exit(
                f"answer.setups lists {name} with chunk size {size}, but the retrieval benchmark in this config "
                f"runs retrievers {cfg['retrievers']} with chunk sizes {sorted(overlaps)}. Add it there or remove it."
            )
        setups.append((name, size, overlaps[size]))
    if not setups:
        sys.exit("answer.setups is empty: list at least one {retriever, chunk_size} to answer with.")
    return setups


def run_answer_stage(cfg: dict, docs, questions, factories, setups) -> None:
    answer_cfg = cfg["answer"]
    llm_cfg = answer_cfg["llm"]
    max_q = answer_cfg.get("max_questions")
    subset = questions[:max_q] if max_q else questions
    try:
        client = build_client(llm_cfg, answer_cfg.get("cache_dir", ".cache/llm"))
        print(f"\nAnswer quality: {len(subset)} claims x {len(setups)} setups with {llm_cfg['model']}")
        scores, details = run_answers(docs, subset, setups, factories, client, answer_cfg.get("context_k", 5))
    except DailyLimitReached as e:
        print(f"\nStopped: {e}")
        sys.exit(2)
    except (LLMError, ValueError) as e:
        sys.exit(f"Answer stage failed: {e}")
    paths = save_answers(scores, details, cfg.get("output_dir", "results"), llm_cfg["model"])
    print("\n" + answers_markdown(scores, llm_cfg["model"]))
    print("Saved: " + ", ".join(str(p) for p in paths.values()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ragbench", description="Benchmark RAG retrieval setups.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file")
    args = parser.parse_args(argv)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Check the answer section before the (possibly long) retrieval run.
    setups = answer_setups(cfg["answer"], cfg) if cfg.get("answer") else None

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

    if cfg.get("answer"):
        run_answer_stage(cfg, docs, questions, factories, setups)


if __name__ == "__main__":
    main()
