"""Download the SciFact benchmark (from BEIR) and convert it to ragbench's format.

    pip install datasets
    python scripts/download_scifact.py

Writes data/scifact/docs/*.txt and data/scifact/questions.jsonl

It also adds the gold labels used by the answer-quality stage: for each claim, whether its
evidence SUPPORTs or CONTRADICTs it, per evidence document, or NOT_ENOUGH_INFO when no abstract
settles it. Those come from the original SciFact release (allenai). BEIR's SciFact "test" claims
are SciFact's dev claims; labels are attached only where claim id and claim text both match.
"""
import io
import json
import sys
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ragbench.llm import ssl_context  # noqa: E402
from ragbench.scifact import attach_labels, labels_from_claims  # noqa: E402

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


def download_release_claims() -> list[dict]:
    """SciFact's dev claims (BEIR's SciFact test set) from the official release archive."""
    print(f"Downloading SciFact labels from {SCIFACT_RELEASE} ...")
    with urllib.request.urlopen(SCIFACT_RELEASE, timeout=120, context=ssl_context()) as resp:
        archive = tarfile.open(fileobj=io.BytesIO(resp.read()), mode="r:gz")
    member = next((m for m in archive.getmembers() if m.name.endswith("claims_dev.jsonl")), None)
    if member is None:
        raise RuntimeError("claims_dev.jsonl not found in the SciFact release archive")
    return [json.loads(line) for line in archive.extractfile(member).read().decode("utf-8").splitlines() if line.strip()]


query_text = {str(q["_id"]): q["text"] for q in queries}
try:
    labels = labels_from_claims(download_release_claims())
except Exception as e:  # labels are only needed for the answer stage; retrieval must still work
    print(f"WARNING: could not download SciFact labels ({e}). Retrieval benchmarks work; the answer stage won't.")
    labels = {}

rows, matched = attach_labels(relevant, query_text, labels)
print(f"Matched gold labels for {matched} of {len(rows)} questions.")
if matched < MIN_LABEL_MATCH * len(rows):
    print(
        "WARNING: fewer than 95% of claims matched SciFact's labels by id and text. Retrieval benchmarks work; "
        "the answer stage will refuse unlabeled claims. Please open an issue with this message."
    )

with (out / "questions.jsonl").open("w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

print(f"Wrote {len(corpus)} documents and {len(relevant)} questions to {out}")
