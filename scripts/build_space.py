"""Assemble the Hugging Face Space for the live demo into space_build/.

    python scripts/build_space.py
    hf upload <your-username>/ragbench-demo space_build . --repo-type=space

Needs the SciFact download (scripts/download_scifact.py) and an answer-quality run
(configs/scifact-answer.yaml) first: the demo shows those saved results.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

GRADIO_VERSION = "6.33.0"

SPACE_README = """---
title: ragbench live demo
emoji: 🔎
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: {gradio}
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Compare RAG retrieval methods and LLM answers
---

# ragbench live demo

Compare keyword, meaning (embeddings) and hybrid search on 5,183 scientific abstracts, and browse how an
LLM verified 100 claims from the retrieved abstracts, graded against SciFact's answer key.

Code, method and full results: https://github.com/praneethvardhan11/rag-benchmark

Data: [SciFact](https://github.com/allenai/scifact) (Wadden et al., 2020), licensed CC BY-NC 2.0,
used here unmodified for a non-commercial demo. AI answers are saved results from a real run, not live calls.
"""

REQUIREMENTS = """gradio=={gradio}
numpy>=1.26
pyyaml>=6.0
sentence-transformers>=3.0
"""


def build(repo: Path, out: Path, embed=None) -> Path:
    """Copy the demo, the ragbench package and the data into `out`. With `embed`, also save
    data/vectors.npy so the Space starts in seconds instead of re-embedding every abstract."""
    repo, out = Path(repo), Path(out)
    needed = {
        repo / "data" / "scifact" / "docs": "run: python scripts/download_scifact.py",
        repo / "data" / "scifact" / "questions.jsonl": "run: python scripts/download_scifact.py",
        repo / "results" / "scifact-answer" / "answers_detail.csv": "run: python -m ragbench --config configs/scifact-answer.yaml",
        repo / "results" / "scifact-answer" / "results.csv": "run: python -m ragbench --config configs/scifact-answer.yaml",
    }
    missing = [f"{p.relative_to(repo)} ({how})" for p, how in needed.items() if not p.exists()]
    if missing:
        sys.exit("Can't build the demo, missing: " + "; ".join(missing))

    if out.exists():
        shutil.rmtree(out)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(repo / "space", out, ignore=ignore)
    shutil.copytree(repo / "ragbench", out / "ragbench", ignore=ignore)
    data = out / "data"
    shutil.copytree(repo / "data" / "scifact" / "docs", data / "docs")
    shutil.copy2(repo / "data" / "scifact" / "questions.jsonl", data / "questions.jsonl")
    shutil.copy2(repo / "results" / "scifact-answer" / "answers_detail.csv", data / "answers_detail.csv")
    shutil.copy2(repo / "results" / "scifact-answer" / "results.csv", data / "results.csv")
    if embed is not None:
        import numpy as np

        sys.path.insert(0, str(repo))
        sys.path.insert(0, str(out))
        from demo_core import chunk_vectors
        from ragbench.data import load_documents

        np.save(data / "vectors.npy", chunk_vectors(load_documents(data / "docs"), embed))
    (out / "README.md").write_text(SPACE_README.format(gradio=GRADIO_VERSION), encoding="utf-8")
    (out / "requirements.txt").write_text(REQUIREMENTS.format(gradio=GRADIO_VERSION), encoding="utf-8")
    return out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from ragbench.retrievers import sentence_transformer_embedder

    print("Embedding the abstracts once, so the Space starts fast (a minute or two)...")
    path = build(root, root / "space_build", embed=sentence_transformer_embedder("all-MiniLM-L6-v2"))
    print(f"Built the Space in {path}. Next: hf upload <your-username>/ragbench-demo space_build . --repo-type=space")
