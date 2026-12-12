"""Tests for the final-review fixes: NoInfo claims, label building, early validation."""
import json

import pytest
import yaml

from ragbench import __main__ as cli
from ragbench.answering import ClaimResult, ParsedAnswer, expected_verdict, run_answers, score
from ragbench.data import Document, Question
from ragbench.retrievers import BM25Retriever
from ragbench.scifact import attach_labels, labels_from_claims

NEI = Question("Coffee cures colds", frozenset({"9"}), label="NOT_ENOUGH_INFO", evidence_docs={})
SUP = Question("Aspirin helps", frozenset({"1"}), label="SUPPORT", evidence_docs={"1": "SUPPORT"})


def test_nei_claim_always_expects_not_enough_info():
    assert expected_verdict(NEI, ["9", "1"]) == "NOT_ENOUGH_INFO"


def test_score_reports_nei_claims_separately():
    results = [
        ClaimResult(SUP, "NOT_ENOUGH_INFO", ParsedAnswer("NOT_ENOUGH_INFO", (), True), ("5",), ""),  # retrieval miss, abstained
        ClaimResult(NEI, "NOT_ENOUGH_INFO", ParsedAnswer("SUPPORT", ("9",), True), ("9",), ""),       # NEI, hallucinated
        ClaimResult(NEI, "NOT_ENOUGH_INFO", ParsedAnswer("NOT_ENOUGH_INFO", (), True), ("9",), ""),   # NEI, abstained
    ]
    s = score("x", results, 3, 0, 3.0)
    assert s.nei_claims == 2
    assert s.nei_correct == pytest.approx(0.5)
    assert s.correct_abstention == pytest.approx(1.0)      # only the evidence-bearing retrieval miss
    assert s.hallucinated_verdict == pytest.approx(0.0)
    assert s.evidence_found == pytest.approx(0.0)          # over evidence-bearing claims only
    assert s.verdict_accuracy == pytest.approx(2 / 3)      # NEI claims count in overall accuracy


def test_run_answers_accepts_nei_claims():
    docs = [Document("1", "Aspirin lowers heart attack risk."), Document("9", "Coffee and colds were studied.")]

    class Fake:
        calls = hits = 0

        def complete(self, prompt):
            return '{"verdict": "NOT_ENOUGH_INFO", "cited_docs": []}'

    scores, _ = run_answers(docs, [SUP, NEI], [("bm25", 2000, 0)], {"bm25": BM25Retriever}, Fake(), 1, progress=lambda m: None)
    assert scores[0].nei_claims == 1 and scores[0].nei_correct == 1.0


RELEASE = [
    {"id": 1, "claim": "Aspirin helps.", "evidence": {"10": [{"sentences": [0], "label": "SUPPORT"}]}},
    {"id": 2, "claim": "Coffee cures colds.", "evidence": {}},
    {"id": 3, "claim": "Mixed claim.", "evidence": {"11": [{"label": "SUPPORT"}], "12": [{"label": "CONTRADICT"}]}},
]


def test_labels_from_claims_keeps_noinfo_claims():
    labels = labels_from_claims(RELEASE)
    assert labels["1"] == {"claim": "Aspirin helps.", "label": "SUPPORT", "evidence_docs": {"10": "SUPPORT"}}
    assert labels["2"]["label"] == "NOT_ENOUGH_INFO" and labels["2"]["evidence_docs"] == {}
    assert labels["3"]["label"] == "MIXED"


def test_attach_labels_matches_on_id_and_text():
    labels = labels_from_claims(RELEASE)
    relevant = {"1": ["10"], "2": ["99"], "3": ["11"]}
    query_text = {"1": "Aspirin helps.", "2": "Coffee cures colds.", "3": "A different claim with id 3."}
    rows, matched = attach_labels(relevant, query_text, labels)
    assert matched == 2
    assert rows[0] == {"question": "Aspirin helps.", "relevant_docs": ["10"], "label": "SUPPORT", "evidence_docs": {"10": "SUPPORT"}}
    assert rows[1]["label"] == "NOT_ENOUGH_INFO"
    assert "label" not in rows[2]  # id matched but text did not: left unlabeled


def _cfg(tmp_path, questions, answer):
    cfg = yaml.safe_load(open("configs/quickstart.yaml"))
    cfg.update({"output_dir": str(tmp_path / "out"), "questions": str(questions), "answer": answer})
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


ANSWER = {"setups": [{"retriever": "bm25", "chunk_size": 800}], "llm": {"base_url": "http://x/v1", "model": "m"}}


def test_cli_checks_labels_before_retrieval(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_benchmark", lambda *a, **k: pytest.fail("retrieval must not run"))
    monkeypatch.setattr(cli, "build_client", lambda *a, **k: object())
    with pytest.raises(SystemExit, match="label"):
        cli.main(["--config", str(_cfg(tmp_path, "data/sample/questions.jsonl", ANSWER))])


def test_cli_checks_llm_config_before_retrieval(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_benchmark", lambda *a, **k: pytest.fail("retrieval must not run"))
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"question": "x", "relevant_docs": ["a"], "label": "SUPPORT", "evidence_docs": {"a": "SUPPORT"}}))
    bad = {"setups": ANSWER["setups"], "llm": {"model": "m"}}
    with pytest.raises(SystemExit, match="base_url"):
        cli.main(["--config", str(_cfg(tmp_path, q, bad))])


def test_cli_missing_api_key_fails_before_retrieval(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "run_benchmark", lambda *a, **k: pytest.fail("retrieval must not run"))
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"question": "x", "relevant_docs": ["a"], "label": "SUPPORT", "evidence_docs": {"a": "SUPPORT"}}))
    answer = {"setups": ANSWER["setups"], "llm": {"base_url": "http://x/v1", "model": "m", "api_key_env": "NO_SUCH_KEY"}}
    with pytest.raises(SystemExit, match="NO_SUCH_KEY"):
        cli.main(["--config", str(_cfg(tmp_path, q, answer))])
