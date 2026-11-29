# Benchmark results

**Best setup:** hybrid, chunk size 2000 (MRR 0.664, hit rate 85%)

| Rank | Retriever | Chunk size | Overlap | Hit rate@10 | MRR@10 | Recall@10 | ms/query |
|---|---|---|---|---|---|---|---|
| 1 | hybrid | 2000 | 0 | 85% | 0.664 | 84% | 12.71 |
| 2 | hybrid+rerank | 2000 | 0 | 83% | 0.658 | 82% | 223.96 |
