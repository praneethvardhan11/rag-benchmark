# RAG Benchmark

**Find the best retrieval setup for your documents, with data instead of guesswork.**

![tests](https://github.com/praneethvardhan11/rag-benchmark/actions/workflows/tests.yml/badge.svg)

Every team building a RAG system asks the same questions: what chunk size? Keyword, semantic, or hybrid search? Most guess. `ragbench` runs every combination on your documents and test questions, then reports which setup finds the right information most often, and how fast.

New to the project? Start with **[GETTING_STARTED.md](GETTING_STARTED.md)**.

## Results

### SciFact benchmark (5,183 scientific abstracts, 300 questions, top 10 results)

![SciFact results](results/scifact/mrr_by_setup.png)

| Rank | Retriever | Chunk size | Hit rate@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|
| 1 | hybrid | 2000 | 85% | 0.664 | 12.7 |
| 2 | hybrid | 1000 | 84% | 0.650 | 24.6 |
| 3 | hybrid | 500 | 81% | 0.646 | 29.1 |
| 4 | dense | 500 | 80% | 0.636 | 13.9 |
| 5 | bm25 | 2000 | 80% | 0.628 | 5.0 |
| 9 | bm25 | 500 | 76% | 0.586 | 67.9 |

**Key findings**

- **The right setup improved ranking quality (MRR) by 13%:** 0.586 for the worst setup vs. 0.664 for the best, on the same data with the same model.
- **Hybrid search beat both single methods at every chunk size**, raising hit rate from 80% to 85%.
- **Each method prefers a different chunk size.** Keyword search does best with large chunks and semantic search with small ones. For short documents like abstracts, keeping each document whole worked best.
- **Trade-off:** hybrid took about 13 ms per query vs. 5 ms for the best keyword setup.

**Does a reranker help?** Not here. Adding a cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) to the best setup lowered MRR slightly (0.664 to 0.658) and made queries 18x slower (13 ms to 224 ms). The likely reason is a domain mismatch: the reranker was trained on web search queries, not scientific claims, and the hybrid search was already ranking well. Lesson: measure rerankers on your own data before adding the latency. Full table: [results/scifact-rerank/results.md](results/scifact-rerank/results.md).

### Sample data (10 documents, 30 questions, top 3 results)

Semantic search reached a 100% hit rate, vs. 97% for keyword search, which missed questions phrased differently from the documents ("get my money back" vs. "refund"). Full table: [results/sample/results.md](results/sample/results.md).

## How it works

```
documents ──► chunk (each size in config) ──► index with each retriever ──► search every test question
                                                                                     │
                       results table + chart ◄── score: hit rate, MRR, recall, speed ◄┘
```

| Retriever | Method | Strength |
|---|---|---|
| `bm25` | Keyword ranking (Okapi BM25, implemented from scratch) | Exact terms, names, numbers |
| `dense` | Embedding similarity (sentence-transformers) | Paraphrases and meaning |
| `hybrid` | Reciprocal Rank Fusion of both | Usually the best of both |

Scores are measured at the **document level**: a result counts if it comes from a document marked relevant for that question.

## Quick start

```bash
git clone https://github.com/praneethvardhan11/rag-benchmark
cd rag-benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                                # 14 tests
python3 -m ragbench --config configs/quickstart.yaml  # keyword only, 1 second
python3 -m ragbench --config configs/sample.yaml      # full comparison
```

Run on a real public benchmark (SciFact: 5,183 documents, 300 questions):

```bash
pip install datasets
python3 scripts/download_scifact.py
python3 -m ragbench --config configs/scifact.yaml
```

Or with Docker:

```bash
docker build -t ragbench .
docker run --rm -v "$PWD/results:/app/results" ragbench
```

## Use your own documents

1. Put `.md` or `.txt` files in a folder. The file name is the document id.
2. Write test questions in a `.jsonl` file, one per line:
   ```json
   {"question": "How long is the refund window?", "relevant_docs": ["refund_policy"]}
   ```
3. Copy `configs/sample.yaml`, point it at your files, and run it.

## Design decisions

- **BM25 written from scratch** (~40 lines) instead of a library, to keep dependencies small and the scoring transparent.
- **Document-level metrics** so different chunk sizes are compared fairly. Chunk-level metrics would reward small chunks just for producing more results.
- **One retriever interface** (`index`, `search`), so adding a new method like a reranker or a vector database is one new class.

## Roadmap

- [x] Run on SciFact and publish results
- [x] Fix latency measurement (add model warm-up)
- [x] Cross-encoder reranker
- [ ] More embedding models (BGE, E5)
- [ ] Answer-quality scoring with an LLM judge
- [ ] Vector database backends (FAISS, Pinecone)

## License

MIT
