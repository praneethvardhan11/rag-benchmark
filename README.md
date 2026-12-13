# RAG Benchmark

**Find the best retrieval setup for your documents, with data instead of guesswork.**

![tests](https://github.com/praneethvardhan11/rag-benchmark/actions/workflows/tests.yml/badge.svg)

Every team building a RAG system asks the same questions: what chunk size? Keyword, semantic, or hybrid search? Most guess. `ragbench` runs every combination on your documents and test questions, then reports which setup finds the right information most often, and how fast.

New to the project? Start with **[GETTING_STARTED.md](GETTING_STARTED.md)**.

**Live demo:** <!-- DEMO_LINK --> a browser demo (compare keyword, meaning and hybrid search on any science claim, and browse how an LLM answered 100 graded claims) is in [`space/`](space/); see [GETTING_STARTED.md, Part 7](GETTING_STARTED.md#part-7-put-a-live-demo-online-free-30-minutes) to deploy it free on Hugging Face Spaces.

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

### Answer quality: does better retrieval give better answers? (new)

Retrieval scores say whether the right abstract was found. This stage checks what an LLM does with it. For each SciFact claim, a free LLM reads the top 5 abstracts from a retrieval setup and answers **SUPPORT**, **CONTRADICT** or **NOT_ENOUGH_INFO**, citing the abstracts it used. ragbench grades every answer against SciFact's own gold labels, so no LLM judge is needed.

The grading is fair to the LLM: if the abstracts it was shown contain the gold evidence, the right answer is that evidence's label; if they don't, the right answer is NOT_ENOUGH_INFO, and anything else counts as a **hallucinated verdict**. About a third of SciFact's claims are "not enough info" claims that no abstract settles, so they test whether the LLM admits that even when the abstracts look related.

**Early results** (first 100 SciFact claims, hybrid search, top 5 abstracts, `openai/gpt-oss-120b` on Groq's free tier, December 2026; 100 claims means roughly ±8 points):

![Answer quality](results/scifact-answer/answers_by_setup.png)

| Claims | Evidence found | Verdict accuracy | Accuracy when found | No-info claims answered correctly | Citation precision | Citation recall | Invalid citations | Format failures |
|---|---|---|---|---|---|---|---|---|
| 100 | 91% | 76% | 92% (54 of 59) | 57% (20 of 35) | 63% | 95% | 0% | 0% |

**Key findings**

- **When retrieval found the evidence, the LLM was right 92% of the time.** Most remaining errors were not wrong verdicts on evidence it saw.
- **It struggled to say "not enough info".** On the 35 claims that SciFact's annotators say the cited abstracts don't settle, it gave a definite verdict 15 times (43%). Many of these are textbook facts ("A deficiency of vitamin B12 increases blood levels of homocysteine") where the model likely answered from what it already knows rather than from the abstracts. That is a grounding failure, not necessarily a false statement, and it is exactly what a RAG system over private documents must avoid.
- **Citations: it found the evidence (95% recall) but over-cited** (63% precision): it often listed related abstracts alongside the gold one. It never cited an abstract it wasn't shown, and every reply was valid JSON.
- **Retrieval misses were rare:** hybrid search missed the evidence for only 6 of 65 claims, too few to measure abstention on them reliably (it abstained on 2).

Full table: [results/scifact-answer/answers.md](results/scifact-answer/answers.md) · every claim, verdict and citation: [answers_detail.csv](results/scifact-answer/answers_detail.csv).

| Metric | What it means |
|---|---|
| Evidence found | Share of claims (that have evidence) where the shown abstracts include it |
| Verdict accuracy | Share of claims answered correctly |
| Accuracy when found | Verdict accuracy when the evidence was shown |
| Correct abstention | When evidence was missing, share answered NOT_ENOUGH_INFO |
| Hallucinated verdict | When evidence was missing, share answered SUPPORT or CONTRADICT anyway |
| No-info claims answered correctly | For claims no abstract settles, share answered NOT_ENOUGH_INFO |
| Citation precision / recall | Did it cite the gold abstracts, and all of the ones it was shown? |
| Invalid citations | Share of answers citing an abstract it was never shown |
| Format failures | Share of replies that weren't valid JSON with a known verdict |

The exact prompt (from [`ragbench/answering.py`](ragbench/answering.py)):

```text
You are checking a scientific claim against research abstracts.

Claim: {claim}

Abstracts:
{passages}

Decide using ONLY the abstracts above:
- SUPPORT if they show the claim is true
- CONTRADICT if they show the claim is false
- NOT_ENOUGH_INFO if they do not settle it

Cite only doc ids that appear above. Reply with JSON only, no other text:
{"verdict": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO", "cited_docs": ["<doc id>", ...]}
```

Run it (needs the labeled SciFact download and a free API key; see [GETTING_STARTED.md](GETTING_STARTED.md#part-6-answer-quality-with-a-free-llm-30-minutes-to-set-up-then-runs-over-several-days)):

```bash
python3 scripts/download_scifact.py
export GROQ_API_KEY=your-key
python3 -m ragbench --config configs/scifact-answer.yaml
```

Every LLM reply is cached in `.cache/llm/`: if a free-tier limit stops the run, rerun the same command and it continues. Switch provider (Groq, Gemini, Ollama, OpenAI) with two lines in the config: `base_url` and `model`.

**Known limitation:** evidence is judged per whole abstract, so the comparison uses chunk size 2000 (whole SciFact abstracts). A smaller chunk could hold part of a gold abstract without its key sentences.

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

pytest                                                # 74 tests, offline (2 demo UI tests skip without gradio)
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
- [x] Answer-quality scoring against gold labels (claim verification)
- [ ] Answer-quality scoring with an LLM judge, for your own documents
- [ ] Vector database backends (FAISS, Pinecone)

## License

MIT
