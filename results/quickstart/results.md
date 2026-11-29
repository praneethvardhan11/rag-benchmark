# Benchmark results

**Best setup:** bm25, chunk size 800 (MRR 0.933, hit rate 97%)

| Rank | Retriever | Chunk size | Overlap | Hit rate@3 | MRR@3 | Recall@3 | ms/query |
|---|---|---|---|---|---|---|---|
| 1 | bm25 | 800 | 0 | 97% | 0.933 | 95% | 0.01 |
| 2 | bm25 | 400 | 80 | 97% | 0.928 | 95% | 0.01 |
| 3 | bm25 | 200 | 40 | 93% | 0.917 | 92% | 0.04 |
