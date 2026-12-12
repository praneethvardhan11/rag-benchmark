"""Answer-quality stage: an LLM verifies each claim from the retrieved passages, and we grade it.

For every claim, the LLM sees the top passages from one retrieval setup and must answer
SUPPORT, CONTRADICT or NOT_ENOUGH_INFO, citing the doc ids it used. Grading uses SciFact's
gold labels, so no LLM judge is needed:

- If the passages include at least one gold evidence doc, the expected verdict is that doc's label.
- If they include none, the expected verdict is NOT_ENOUGH_INFO: the LLM is never penalised for
  evidence it was not shown, and any other answer counts as a hallucinated verdict.
- SciFact's "not enough info" claims have no evidence anywhere, so their expected verdict is always
  NOT_ENOUGH_INFO. They are scored separately (nei_claims, nei_correct).
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass
from typing import Callable

from .chunking import Chunk, chunk_documents
from .data import Document, Question
from .retrievers import Retriever

VERDICTS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")

PROMPT_TEMPLATE = """You are checking a scientific claim against research abstracts.

Claim: {claim}

Abstracts:
{passages}

Decide using ONLY the abstracts above:
- SUPPORT if they show the claim is true
- CONTRADICT if they show the claim is false
- NOT_ENOUGH_INFO if they do not settle it

Cite only doc ids that appear above. Reply with JSON only, no other text:
{{"verdict": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO", "cited_docs": ["<doc id>", ...]}}"""

_SYNONYMS = {
    "SUPPORT": "SUPPORT",
    "SUPPORTS": "SUPPORT",
    "SUPPORTED": "SUPPORT",
    "TRUE": "SUPPORT",
    "CONTRADICT": "CONTRADICT",
    "CONTRADICTS": "CONTRADICT",
    "CONTRADICTED": "CONTRADICT",
    "REFUTE": "CONTRADICT",
    "REFUTES": "CONTRADICT",
    "REFUTED": "CONTRADICT",
    "FALSE": "CONTRADICT",
    "NOT_ENOUGH_INFO": "NOT_ENOUGH_INFO",
    "NOT_ENOUGH_INFORMATION": "NOT_ENOUGH_INFO",
    "NOTENOUGHINFO": "NOT_ENOUGH_INFO",
    "NEI": "NOT_ENOUGH_INFO",
    "INSUFFICIENT": "NOT_ENOUGH_INFO",
}


def build_prompt(claim: str, passages: list[Chunk]) -> str:
    shown = "\n\n".join(f"[doc {c.doc_id}] {c.text}" for c in passages)
    return PROMPT_TEMPLATE.format(claim=claim, passages=shown)


@dataclass(frozen=True)
class ParsedAnswer:
    verdict: str | None
    cited_docs: tuple[str, ...]
    format_ok: bool


_FAILED = ParsedAnswer(None, (), False)


def _first_json_object(text: str) -> dict | None:
    """Find the first {...} that parses as a JSON object (models wrap JSON in fences or prose)."""
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _normalise_doc_id(value) -> str | None:
    """'123#0' (a chunk id), 45, 'doc 7' -> '123', '45', '7'."""
    text = str(value).strip()
    text = re.sub(r"^\[?doc\s*", "", text, flags=re.IGNORECASE).rstrip("]").strip()
    text = text.split("#", 1)[0].strip()
    return text or None


def parse_reply(text: str) -> ParsedAnswer:
    obj = _first_json_object(text or "")
    if obj is None:
        return _FAILED
    raw = re.sub(r"[\s\-]+", "_", str(obj.get("verdict", "")).strip().upper())
    verdict = _SYNONYMS.get(raw) or _SYNONYMS.get(raw.replace("_", ""))
    if verdict is None:
        return _FAILED
    cited = obj.get("cited_docs") or []
    if not isinstance(cited, list):
        cited = [cited]
    docs: list[str] = []
    for value in cited:
        doc = _normalise_doc_id(value)
        if doc and doc not in docs:
            docs.append(doc)
    return ParsedAnswer(verdict, tuple(docs), True)


def expected_verdict(question: Question, shown_docs: list[str]) -> str | None:
    """The right answer given what was shown. None = retrieved gold docs disagree (excluded)."""
    evidence = question.evidence_docs or {}
    labels = {evidence[d] for d in shown_docs if d in evidence}
    if not labels:
        return "NOT_ENOUGH_INFO"
    return labels.pop() if len(labels) == 1 else None


@dataclass(frozen=True)
class ClaimResult:
    question: Question
    expected: str | None
    parsed: ParsedAnswer
    shown_docs: tuple[str, ...]
    reply: str

    @property
    def gold_shown(self) -> frozenset[str]:
        return frozenset(d for d in self.shown_docs if d in (self.question.evidence_docs or {}))


@dataclass
class AnswerScore:
    setup: str
    n: int
    mixed_excluded: int
    nei_claims: int
    nei_correct: float
    evidence_found: float
    verdict_accuracy: float
    accuracy_when_found: float
    correct_abstention: float
    hallucinated_verdict: float
    citation_precision: float
    citation_recall: float
    invalid_citations: float
    format_failures: float
    llm_calls: int
    cache_hits: int
    seconds_per_claim: float

    def as_dict(self) -> dict:
        return asdict(self)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def score(setup: str, results: list[ClaimResult], llm_calls: int, cache_hits: int, seconds: float) -> AnswerScore:
    graded = [r for r in results if r.expected is not None]
    nei = [r for r in graded if r.question.label == "NOT_ENOUGH_INFO"]
    with_evidence = [r for r in results if r.question.label != "NOT_ENOUGH_INFO"]
    found = [r for r in graded if r.gold_shown]
    missed = [r for r in graded if not r.gold_shown and r.question.label != "NOT_ENOUGH_INFO"]
    gold = lambda r: set(r.question.evidence_docs or {})  # noqa: E731
    with_citations = [r for r in results if r.parsed.cited_docs]

    return AnswerScore(
        setup=setup,
        n=len(results),
        mixed_excluded=len(results) - len(graded),
        nei_claims=len(nei),
        nei_correct=_mean([float(r.parsed.verdict == "NOT_ENOUGH_INFO") for r in nei]),
        evidence_found=_mean([float(bool(r.gold_shown)) for r in with_evidence]),
        verdict_accuracy=_mean([float(r.parsed.verdict == r.expected) for r in graded]),
        accuracy_when_found=_mean([float(r.parsed.verdict == r.expected) for r in found]),
        correct_abstention=_mean([float(r.parsed.verdict == "NOT_ENOUGH_INFO") for r in missed]),
        hallucinated_verdict=_mean([float(r.parsed.verdict in ("SUPPORT", "CONTRADICT")) for r in missed]),
        citation_precision=_mean(
            [len(set(r.parsed.cited_docs) & gold(r)) / len(r.parsed.cited_docs) for r in with_citations]
        ),
        citation_recall=_mean([len(set(r.parsed.cited_docs) & r.gold_shown) / len(r.gold_shown) for r in found]),
        invalid_citations=_mean([float(bool(set(r.parsed.cited_docs) - set(r.shown_docs))) for r in results]),
        format_failures=_mean([float(not r.parsed.format_ok) for r in results]),
        llm_calls=llm_calls,
        cache_hits=cache_hits,
        seconds_per_claim=seconds / len(results) if results else math.nan,
    )


def count_unlabeled(questions: list[Question]) -> int:
    """Claims the answer stage can't grade: no label, or a SUPPORT/CONTRADICT label with no evidence docs."""
    return sum(1 for q in questions if not q.label or (q.label != "NOT_ENOUGH_INFO" and not q.evidence_docs))


def run_answers(
    docs: list[Document],
    questions: list[Question],
    setups: list[tuple[str, int, int]],
    factories: dict[str, Callable[[], Retriever]],
    client,
    context_k: int,
    progress: Callable[[str], None] = print,
) -> tuple[list[AnswerScore], list[dict]]:
    """setups: [(retriever name, chunk size, overlap)]. `client` has .complete(prompt) and, if cached, .calls/.hits."""
    unlabeled = count_unlabeled(questions)
    if unlabeled:
        raise ValueError(
            f"{unlabeled} of {len(questions)} questions have no gold label/evidence_docs. The answer stage needs "
            "labeled claims: run scripts/download_scifact.py to create data/scifact/questions.jsonl with labels."
        )

    scores, details = [], []
    for name, size, overlap in setups:
        setup = f"{name}/{size}"
        progress(f"  answering with {setup} ({len(questions)} claims, top {context_k} passages)...")
        retriever = factories[name]()
        retriever.index(chunk_documents(docs, size, overlap))
        calls0, hits0 = getattr(client, "calls", 0), getattr(client, "hits", 0)
        t0 = time.perf_counter()
        results = []
        for q in questions:
            passages = retriever.search(q.question, context_k)
            reply = client.complete(build_prompt(q.question, passages))
            shown = tuple(dict.fromkeys(c.doc_id for c in passages))
            result = ClaimResult(q, expected_verdict(q, list(shown)), parse_reply(reply), shown, reply)
            results.append(result)
            details.append(
                {
                    "setup": setup,
                    "claim": q.question,
                    "expected": result.expected,
                    "verdict": result.parsed.verdict,
                    "correct": result.expected is not None and result.parsed.verdict == result.expected,
                    "cited_docs": " ".join(result.parsed.cited_docs),
                    "shown_docs": " ".join(shown),
                    "gold_docs": " ".join(sorted(q.evidence_docs or {})),
                    "format_ok": result.parsed.format_ok,
                    "reply": reply,
                }
            )
        scores.append(
            score(
                setup,
                results,
                llm_calls=getattr(client, "calls", 0) - calls0,
                cache_hits=getattr(client, "hits", 0) - hits0,
                seconds=time.perf_counter() - t0,
            )
        )
    return scores, details
