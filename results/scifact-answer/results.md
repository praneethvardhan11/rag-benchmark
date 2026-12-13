# Benchmark results

**Best setup:** hybrid, chunk size 2000 (MRR 0.664, hit rate 85%)

| Rank | Retriever | Chunk size | Overlap | Hit rate@10 | MRR@10 | Recall@10 | ms/query |
|---|---|---|---|---|---|---|---|
| 1 | hybrid | 2000 | 0 | 85% | 0.664 | 84% | 12.58 |
| 2 | bm25 | 2000 | 0 | 80% | 0.628 | 77% | 5.36 |
| 3 | dense | 2000 | 0 | 80% | 0.611 | 79% | 6.40 |
