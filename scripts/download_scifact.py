"""Download the SciFact benchmark (from BEIR) and convert it to ragbench's format.

    pip install datasets
    python scripts/download_scifact.py

Writes data/scifact/docs/*.txt and data/scifact/questions.jsonl

It also adds the gold labels used by the answer-quality stage: for each claim, whether its
evidence SUPPORTs or CONTRADICTs it, per evidence document. Those come from the original
SciFact release (allenai). BEIR's SciFact "test" claims are SciFact's dev claims, so the
script matches them by claim id and stops if they don't line up.
"""
import io
import json
import sys
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

SCIFACT_RELEASE = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
MIN_LABEL_MATCH = 0.95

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


def load_scifact_labels() -> dict[str, dict]:
    """claim id -> {"label": ..., "evidence_docs": {doc id: label}} from SciFact's dev claims."""
    print(f"Downloading SciFact labels from {SCIFACT_RELEASE} ...")
    with urllib.request.urlopen(SCIFACT_RELEASE, timeout=120) as resp:
        archive = tarfile.open(fileobj=io.BytesIO(resp.read()), mode="r:gz")
    member = next(m for m in archive.getmembers() if m.name.endswith("claims_dev.jsonl"))
    labels = {}
    for line in archive.extractfile(member).read().decode("utf-8").splitlines():
        claim = json.loads(line)
        per_doc = {
            str(doc_id): sets[0]["label"] for doc_id, sets in claim.get("evidence", {}).items() if sets
        }
        if not per_doc:
            continue  # "not enough info" claims have no evidence and are not in BEIR's qrels
        distinct = set(per_doc.values())
        labels[str(claim["id"])] = {
            "label": distinct.pop() if len(distinct) == 1 else "MIXED",
            "evidence_docs": per_doc,
        }
    return labels


labels = load_scifact_labels()
matched = sum(1 for qid in relevant if qid in labels)
print(f"Matched gold labels for {matched} of {len(relevant)} questions.")
if matched < MIN_LABEL_MATCH * len(relevant):
    sys.exit(
        f"Only {matched}/{len(relevant)} BEIR SciFact claims matched SciFact's labels by id. "
        "The answer-quality stage needs these labels; please open an issue with this message."
    )

query_text = {str(q["_id"]): q["text"] for q in queries}
with (out / "questions.jsonl").open("w") as f:
    for qid, doc_ids in relevant.items():
        row = {"question": query_text[qid], "relevant_docs": doc_ids}
        if qid in labels:
            row.update(labels[qid])
        f.write(json.dumps(row) + "\n")

print(f"Wrote {len(corpus)} documents and {len(relevant)} questions to {out}")
