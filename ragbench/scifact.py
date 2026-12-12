"""Turn the SciFact release's claims into ragbench's gold labels (used by scripts/download_scifact.py).

SciFact labels evidence per document: SUPPORT or CONTRADICT. Claims with no evidence are
"not enough info" claims: no abstract settles them, so the right answer is always NOT_ENOUGH_INFO.
"""
from __future__ import annotations

from typing import Iterable


def labels_from_claims(claims: Iterable[dict]) -> dict[str, dict]:
    """claim id -> {"claim", "label", "evidence_docs"}; label is SUPPORT, CONTRADICT, NOT_ENOUGH_INFO or MIXED."""
    labels = {}
    for claim in claims:
        per_doc = {str(doc_id): sets[0]["label"] for doc_id, sets in (claim.get("evidence") or {}).items() if sets}
        distinct = set(per_doc.values())
        if not distinct:
            label = "NOT_ENOUGH_INFO"
        elif len(distinct) == 1:
            label = distinct.pop()
        else:
            label = "MIXED"
        labels[str(claim["id"])] = {"claim": claim["claim"], "label": label, "evidence_docs": per_doc}
    return labels


def _same_text(a: str, b: str) -> bool:
    return " ".join(a.split()).lower() == " ".join(b.split()).lower()


def attach_labels(
    relevant: dict[str, list[str]], query_text: dict[str, str], labels: dict[str, dict]
) -> tuple[list[dict], int]:
    """Build questions.jsonl rows. A label is attached only when both claim id and claim text match."""
    rows, matched = [], 0
    for qid, doc_ids in relevant.items():
        row = {"question": query_text[qid], "relevant_docs": doc_ids}
        gold = labels.get(qid)
        if gold and _same_text(gold["claim"], query_text[qid]):
            row.update(label=gold["label"], evidence_docs=gold["evidence_docs"])
            matched += 1
        rows.append(row)
    return rows, matched
