"""Load documents and evaluation questions.

Documents: every .txt / .md file in a folder. The file name (without extension) is the doc id.
Questions: a .jsonl file, one per line:
    {"question": "How long is the refund window?", "relevant_docs": ["refund_policy"]}
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Question:
    question: str
    relevant_docs: frozenset[str]


def load_documents(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    docs = [
        Document(doc_id=p.stem, text=p.read_text(encoding="utf-8"))
        for p in sorted(folder.rglob("*"))
        if p.suffix.lower() in {".txt", ".md"}
    ]
    if not docs:
        raise ValueError(f"No .txt or .md files found in {folder}")
    return docs


def load_questions(path: str | Path) -> list[Question]:
    questions = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("relevant_docs"):
            raise ValueError(f"Line {n}: every question needs at least one relevant_docs entry")
        questions.append(Question(row["question"], frozenset(row["relevant_docs"])))
    return questions
