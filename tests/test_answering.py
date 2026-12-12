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


# ---------- answering: prompt, parsing, expected verdict, scoring ----------

import math

import pytest

from ragbench.answering import ClaimResult, ParsedAnswer, build_prompt, expected_verdict, parse_reply, score
from ragbench.chunking import Chunk
from ragbench.data import Question


def test_build_prompt_lists_doc_ids():
    prompt = build_prompt("Aspirin helps.", [Chunk("12#0", "12", "Aspirin reduced risk."), Chunk("40#1", "40", "No effect.")])
    assert "Aspirin helps." in prompt
    assert "[doc 12] Aspirin reduced risk." in prompt
    assert "[doc 40] No effect." in prompt


def test_parse_clean_json():
    p = parse_reply('{"verdict": "SUPPORT", "cited_docs": ["12"]}')
    assert p == ParsedAnswer("SUPPORT", ("12",), True)


def test_parse_fenced_and_prose():
    assert parse_reply('```json\n{"verdict": "CONTRADICT", "cited_docs": ["4"]}\n```').verdict == "CONTRADICT"
    p = parse_reply('Sure! {"verdict": "NOT_ENOUGH_INFO", "cited_docs": []} hope this helps')
    assert p == ParsedAnswer("NOT_ENOUGH_INFO", (), True)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("SUPPORTS", "SUPPORT"),
        ("supported", "SUPPORT"),
        ("REFUTES", "CONTRADICT"),
        ("refuted", "CONTRADICT"),
        ("CONTRADICTS", "CONTRADICT"),
        ("NEI", "NOT_ENOUGH_INFO"),
        ("not enough info", "NOT_ENOUGH_INFO"),
    ],
)
def test_parse_verdict_synonyms(raw, expected):
    assert parse_reply(json.dumps({"verdict": raw, "cited_docs": []})).verdict == expected


@pytest.mark.parametrize("text", ["", "no idea", '{"verdict": "MAYBE", "cited_docs": []}', "{not json}"])
def test_parse_garbage_is_format_failure(text):
    p = parse_reply(text)
    assert p.format_ok is False
    assert p.verdict is None
    assert p.cited_docs == ()


def test_parse_normalizes_citations():
    assert parse_reply('{"verdict": "SUPPORT", "cited_docs": ["123#0", 45, "doc 7", "123"]}').cited_docs == ("123", "45", "7")


def _q(label, evidence):
    return Question("claim", frozenset(evidence), label=label, evidence_docs=evidence)


def test_expected_verdict():
    q = _q("SUPPORT", {"1": "SUPPORT", "2": "SUPPORT"})
    assert expected_verdict(q, ["9", "2"]) == "SUPPORT"
    assert expected_verdict(q, ["8", "9"]) == "NOT_ENOUGH_INFO"
    mixed = _q("MIXED", {"1": "SUPPORT", "2": "CONTRADICT"})
    assert expected_verdict(mixed, ["1", "2"]) is None
    assert expected_verdict(mixed, ["2"]) == "CONTRADICT"


def _result(q, shown, verdict, cited, ok=True):
    return ClaimResult(
        question=q,
        expected=expected_verdict(q, shown),
        parsed=ParsedAnswer(verdict, tuple(cited), ok),
        shown_docs=tuple(shown),
        reply="",
    )


def test_score_known_case():
    sup = _q("SUPPORT", {"1": "SUPPORT"})
    con = _q("CONTRADICT", {"2": "CONTRADICT", "3": "CONTRADICT"})
    results = [
        _result(sup, ["1", "5"], "SUPPORT", ["1"]),            # found, correct, precise citation
        _result(con, ["2", "6"], "SUPPORT", ["2", "6"]),       # found, wrong verdict, precision 0.5
        _result(sup, ["7", "8"], "NOT_ENOUGH_INFO", []),       # missed, correct abstention
        _result(con, ["7", "8"], "CONTRADICT", ["99"]),        # missed, hallucinated + invalid citation
        _result(sup, ["1"], None, [], ok=False),               # found, format failure
    ]
    s = score("hybrid/2000", results, llm_calls=3, cache_hits=2, seconds=10.0)
    assert s.n == 5
    assert s.mixed_excluded == 0
    assert s.evidence_found == pytest.approx(3 / 5)
    assert s.verdict_accuracy == pytest.approx(2 / 5)
    assert s.accuracy_when_found == pytest.approx(1 / 3)
    assert s.correct_abstention == pytest.approx(1 / 2)
    assert s.hallucinated_verdict == pytest.approx(1 / 2)
    assert s.citation_precision == pytest.approx((1 + 0.5 + 0) / 3)
    assert s.citation_recall == pytest.approx((1 + 1 + 0) / 3)
    assert s.invalid_citations == pytest.approx(1 / 5)
    assert s.format_failures == pytest.approx(1 / 5)
    assert (s.llm_calls, s.cache_hits) == (3, 2)
    assert s.seconds_per_claim == pytest.approx(2.0)


def test_score_empty_denominators_are_nan():
    sup = _q("SUPPORT", {"1": "SUPPORT"})
    s = score("bm25/2000", [_result(sup, ["1"], "SUPPORT", ["1"])], llm_calls=1, cache_hits=0, seconds=1.0)
    assert math.isnan(s.correct_abstention) and math.isnan(s.hallucinated_verdict)


# ---------- run loop and CLI ----------

import yaml

from ragbench import __main__ as cli
from ragbench.answering import run_answers
from ragbench.data import Document
from ragbench.retrievers import BM25Retriever

DOCS = [
    Document("1", "Aspirin lowers the risk of heart attack in adults."),
    Document("2", "Vitamin C does not prevent the common cold."),
    Document("3", "Bananas are rich in potassium."),
]


class ScriptedClient:
    def __init__(self, reply):
        self.reply, self.prompts, self.calls, self.hits = reply, [], 0, 0

    def complete(self, prompt):
        self.prompts.append(prompt)
        self.calls += 1
        return self.reply


def labeled_questions():
    return [
        Question("Aspirin lowers heart attack risk", frozenset({"1"}), label="SUPPORT", evidence_docs={"1": "SUPPORT"}),
        Question("Vitamin C prevents colds", frozenset({"2"}), label="CONTRADICT", evidence_docs={"2": "CONTRADICT"}),
    ]


def test_run_answers_end_to_end_fake_llm():
    client = ScriptedClient('{"verdict": "SUPPORT", "cited_docs": ["1"]}')
    scores, details = run_answers(
        DOCS, labeled_questions(), [("bm25", 2000, 0)], {"bm25": BM25Retriever}, client, context_k=1, progress=lambda m: None
    )
    assert len(scores) == 1 and len(details) == 2
    s = scores[0]
    assert s.setup == "bm25/2000"
    assert s.evidence_found == 1.0
    assert s.verdict_accuracy == 0.5  # SUPPORT is right for claim 1, wrong for claim 2
    assert s.llm_calls == 2
    assert details[0]["expected"] == "SUPPORT" and details[0]["correct"] is True
    assert "[doc 1]" in client.prompts[0]


def test_run_answers_requires_labels():
    unlabeled = [Question("Aspirin", frozenset({"1"}))]
    with pytest.raises(ValueError, match="label"):
        run_answers(DOCS, unlabeled, [("bm25", 2000, 0)], {"bm25": BM25Retriever}, ScriptedClient("{}"), 1)


def _write_config(tmp_path, extra=None):
    cfg = yaml.safe_load(open("configs/quickstart.yaml"))
    cfg["output_dir"] = str(tmp_path / "out")
    cfg.update(extra or {})
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_cli_without_answer_section_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "build_client", lambda *a, **k: pytest.fail("no LLM without an answer section"))
    cli.main(["--config", str(_write_config(tmp_path))])
    out = tmp_path / "out"
    assert (out / "results.csv").exists()
    assert not list(out.glob("answers*"))


def test_cli_rejects_unknown_answer_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "build_client", lambda *a, **k: pytest.fail("client must not be built"))
    answer = {"setups": [{"retriever": "dense", "chunk_size": 200}], "llm": {"base_url": "http://x/v1", "model": "m"}}
    with pytest.raises(SystemExit, match="dense"):
        cli.main(["--config", str(_write_config(tmp_path, {"answer": answer}))])


def test_cli_answer_section_runs_with_fake_llm(tmp_path, monkeypatch):
    qpath = tmp_path / "q.jsonl"
    qpath.write_text(
        "\n".join(
            json.dumps({"question": q, "relevant_docs": ["refund_policy"], "label": "SUPPORT", "evidence_docs": {"refund_policy": "SUPPORT"}})
            for q in ["Refunds take 30 days", "Refunds need a receipt", "Refunds exist"]
        )
    )
    fake = ScriptedClient('{"verdict": "SUPPORT", "cited_docs": ["refund_policy"]}')
    monkeypatch.setattr(cli, "build_client", lambda llm_cfg, cache_dir: fake)
    answer = {
        "setups": [{"retriever": "bm25", "chunk_size": 800}],
        "context_k": 3,
        "max_questions": 2,
        "llm": {"base_url": "http://x/v1", "model": "m"},
    }
    cli.main(["--config", str(_write_config(tmp_path, {"questions": str(qpath), "answer": answer}))])
    out = tmp_path / "out"
    for name in ["answers.csv", "answers_detail.csv", "answers.md", "answers_by_setup.png"]:
        assert (out / name).exists(), name
    assert len(fake.prompts) == 2  # max_questions applied
    assert "bm25/800" in (out / "answers.md").read_text()
