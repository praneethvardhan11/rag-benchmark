# RAG Benchmark

**Find the best retrieval setup for your documents, with data instead of guesswork.**

![tests](https://github.com/praneethvardhan11/rag-benchmark/actions/workflows/tests.yml/badge.svg)

Every team building a RAG system asks the same questions: what chunk size? Keyword, semantic, or hybrid search? Most guess. `ragbench` runs every combination on your documents and test questions, then reports which setup finds the right information most often, and how fast.

New to the project? Start with **[GETTING_STARTED.md](GETTING_STARTED.md)**.

## Results

Sample data: 10 documents, 30 questions, top 3 results checked.

![Retrieval quality by setup](results/sample/mrr_by_setup.png)

| Rank | Retriever | Chunk size | Hit rate@3 | MRR@3 | ms/query |
|---|---|---|---|---|---|
| 1 | dense | 200 | 100% | 0.967 | ~5* |
| 2 | dense | 800 | 100% | 0.950 | 5.20 |
| 3 | hybrid | 800 | 97% | 0.950 | 5.06 |
| 7 | bm25 | 800 | 97% | 0.933 | 0.01 |

\*Measured 65 ms because the first run included model warm-up. Other dense runs show about 5 ms.

**Key finding:** Semantic search found the right document for every question, while keyword search missed one or two where the question used different words than the document ("get my money back" vs. "refund"). Keyword search was about 500x faster. Next: testing on SciFact (5,183 documents, 300 questions), where the gap between methods should be larger.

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

- [ ] Run on SciFact and publish results
- [ ] Fix latency measurement (add model warm-up)
- [ ] Cross-encoder reranker
- [ ] More embedding models (BGE, E5)
- [ ] Answer-quality scoring with an LLM judge
- [ ] Vector database backends (FAISS, Pinecone)

## License

MIT