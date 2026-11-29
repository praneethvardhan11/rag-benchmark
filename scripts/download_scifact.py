"""Download the SciFact benchmark (from BEIR) and convert it to ragbench's format.

    pip install datasets
    python scripts/download_scifact.py

Writes data/scifact/docs/*.txt and data/scifact/questions.jsonl
"""
import json
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

out = Path("data/scifact")
docs_dir = out / "docs"
docs_dir.mkdir(parents=True, exist_ok=True)

corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
queries = load_dataset("BeIR/scifact", "queries", split="queries")
qrels = load_dataset("BeIR/scifact-qrels", split="test")

for row in corpus:
    (docs_dir / f"{row['_id']}.txt").write_text(f"{row['title']}. {row['text']}", encoding="utf-8")

relevant = defaultdict(list)
for row in qrels:
    if row["score"] > 0:
        relevant[str(row["query-id"])].append(str(row["corpus-id"]))

query_text = {str(q["_id"]): q["text"] for q in queries}
with (out / "questions.jsonl").open("w") as f:
    for qid, doc_ids in relevant.items():
        f.write(json.dumps({"question": query_text[qid], "relevant_docs": doc_ids}) + "\n")

print(f"Wrote {len(corpus)} documents and {len(relevant)} questions to {out}")
