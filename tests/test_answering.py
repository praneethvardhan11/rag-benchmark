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
