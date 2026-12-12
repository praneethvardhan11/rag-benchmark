import json

from ragbench.data import load_questions


def test_load_questions_with_and_without_labels(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(
        json.dumps({"question": "Claim A", "relevant_docs": ["1"], "label": "SUPPORT", "evidence_docs": {"1": "SUPPORT"}})
        + "\n"
        + json.dumps({"question": "Claim B", "relevant_docs": ["2"]})
        + "\n"
    )
    labeled, unlabeled = load_questions(path)
    assert labeled.label == "SUPPORT"
    assert labeled.evidence_docs == {"1": "SUPPORT"}
    assert unlabeled.label is None
    assert unlabeled.evidence_docs is None
