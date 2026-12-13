import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "space"))

from demo_core import DemoSearch, filter_graded, gold_docs, headline, load_graded  # noqa: E402

from ragbench.data import Document, Question  # noqa: E402

DOCS = [
    Document("1", "Aspirin and heart attacks. Aspirin lowers the risk of heart attack in adults."),
    Document("2", "Vitamin C and colds. Vitamin C does not prevent the common cold."),
    Document("3", "Bananas. Bananas are rich in potassium."),
]
QUESTIONS = [Question("Aspirin lowers heart attack risk", frozenset({"1"}), label="SUPPORT", evidence_docs={"1": "SUPPORT"})]


def fake_embed(texts):
    vocab = ["aspirin", "vitamin", "banana"]
    return np.array([[float(w in t.lower()) for w in vocab] + [0.01] for t in texts])


def test_search_returns_three_methods_with_gold_marks():
    core = DemoSearch(DOCS, fake_embed, questions=QUESTIONS)
    out = core.search("Aspirin lowers heart attack risk", k=2)
    assert set(out) == {"keyword", "meaning", "hybrid"}
    top = out["hybrid"][0]
    assert top.doc_id == "1" and top.is_gold
    assert top.title == "Aspirin and heart attacks"
    assert "lowers the risk" in top.snippet


def test_search_typed_claim_has_no_gold():
    core = DemoSearch(DOCS, fake_embed, questions=QUESTIONS)
    out = core.search("bananas potassium", k=1)
    assert out["keyword"][0].doc_id == "3"
    assert not any(h.is_gold for hits in out.values() for h in hits)


def test_search_empty_query_returns_nothing():
    core = DemoSearch(DOCS, fake_embed, questions=QUESTIONS)
    assert core.search("   ", k=3) == {"keyword": [], "meaning": [], "hybrid": []}


def test_gold_docs_matches_claim_text_loosely():
    assert gold_docs("  aspirin lowers HEART attack risk ", QUESTIONS) == frozenset({"1"})
    assert gold_docs("something else", QUESTIONS) == frozenset()


ROWS = [
    {"setup": "hybrid/2000", "claim": "A", "expected": "SUPPORT", "verdict": "SUPPORT", "correct": "True",
     "cited_docs": "1", "shown_docs": "1 2", "gold_docs": "1", "format_ok": "True", "reply": "{}"},
    {"setup": "hybrid/2000", "claim": "B", "expected": "NOT_ENOUGH_INFO", "verdict": "CONTRADICT", "correct": "False",
     "cited_docs": "999", "shown_docs": "2 3", "gold_docs": "", "format_ok": "True", "reply": "{}"},
    {"setup": "hybrid/2000", "claim": "C", "expected": "CONTRADICT", "verdict": "SUPPORT", "correct": "False",
     "cited_docs": "2", "shown_docs": "2", "gold_docs": "2", "format_ok": "True", "reply": "{}"},
]


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_load_and_filter_graded(tmp_path):
    p = tmp_path / "answers_detail.csv"
    _write_csv(p, ROWS)
    rows = load_graded(p)
    assert [r["claim"] for r in filter_graded(rows, "all")] == ["A", "B", "C"]
    assert [r["claim"] for r in filter_graded(rows, "correct")] == ["A"]
    assert [r["claim"] for r in filter_graded(rows, "wrong")] == ["B", "C"]
    assert [r["claim"] for r in filter_graded(rows, "overconfident")] == ["B"]
    assert filter_graded([r for r in rows if r["claim"] == "A"], "overconfident") == []
    assert rows[0]["correct"] is True and rows[1]["cited_docs"] == ["999"]


def test_headline_numbers_come_from_files(tmp_path):
    p = tmp_path / "answers_detail.csv"
    _write_csv(p, ROWS)
    res = tmp_path / "results.csv"
    _write_csv(res, [
        {"retriever": "hybrid", "chunk_size": "2000", "hit_rate": "0.85", "mrr": "0.664"},
        {"retriever": "bm25", "chunk_size": "2000", "hit_rate": "0.80", "mrr": "0.628"},
    ])
    rows = load_graded(p) + [dict(load_graded(p)[1], claim="D", gold_docs=["7"])]  # retrieval miss, not a no-info claim
    h = headline(rows, res)
    assert h["claims"] == 4
    assert h["verdict_accuracy"] == pytest.approx(1 / 4)
    assert h["accuracy_when_found"] == pytest.approx(1 / 2)   # A right, C wrong; B had no evidence
    assert h["overconfident"] == 1 and h["no_info_claims"] == 1
    assert h["best_retriever"] == "hybrid" and h["best_hit_rate"] == pytest.approx(0.85)


def test_app_builds_with_fake_data(tmp_path):
    gr = pytest.importorskip("gradio")
    from app import build_app, render_answer, render_search

    p = tmp_path / "answers_detail.csv"
    _write_csv(p, ROWS)
    core = DemoSearch(DOCS, fake_embed, questions=QUESTIONS)
    graded = load_graded(p)
    app = build_app(core, graded, {"claims": 3, "verdict_accuracy": 1 / 3, "accuracy_when_found": 0.5,
                                   "no_info_claims": 1, "overconfident": 1, "best_retriever": "hybrid",
                                   "best_hit_rate": 0.85, "best_mrr": 0.664})
    assert isinstance(app, gr.Blocks)
    html = render_search(core, "Aspirin lowers heart attack risk")
    assert "Hybrid" in html and "answer-key abstract" in html
    assert "Type a claim" in render_search(core, "")
    detail = render_answer(core, graded[1])
    assert "999" in detail and "NOT_ENOUGH_INFO" in detail and "❌" in detail


def _fake_repo(root):
    (root / "ragbench").mkdir()
    (root / "ragbench" / "__init__.py").write_text("")
    (root / "space").mkdir()
    for name in ["app.py", "demo_core.py"]:
        (root / "space" / name).write_text("# x")
    (root / "data" / "scifact" / "docs").mkdir(parents=True)
    (root / "data" / "scifact" / "docs" / "1.txt").write_text("T. body")
    (root / "data" / "scifact" / "questions.jsonl").write_text("{}\n")
    res = root / "results" / "scifact-answer"
    res.mkdir(parents=True)
    (res / "answers_detail.csv").write_text("a\n")
    (res / "results.csv").write_text("a\n")


def test_build_space_assembles_folder(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from build_space import build

    _fake_repo(tmp_path)
    out = build(tmp_path, tmp_path / "space_build")
    for rel in ["app.py", "demo_core.py", "requirements.txt", "README.md", "ragbench/__init__.py",
                "data/docs/1.txt", "data/questions.jsonl", "data/answers_detail.csv", "data/results.csv"]:
        assert (out / rel).exists(), rel
    readme = (out / "README.md").read_text()
    assert readme.startswith("---\n") and "sdk: gradio" in readme and "CC BY-NC" in readme


def test_build_space_fails_clearly_without_answers(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from build_space import build

    _fake_repo(tmp_path)
    (tmp_path / "results" / "scifact-answer" / "answers_detail.csv").unlink()
    with pytest.raises(SystemExit, match="answers_detail.csv"):
        build(tmp_path, tmp_path / "space_build")


# ---------- review fixes ----------


def test_space_short_description_fits_hub_limit():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import re as _re

    import build_space

    desc = _re.search(r"short_description: (.*)", build_space.SPACE_README).group(1)
    assert len(desc) <= 60
    assert "huggingface-cli" not in Path(build_space.__file__).read_text()


def test_search_note_distinguishes_scifact_claim_with_no_hit():
    pytest.importorskip("gradio")
    from app import render_search

    qs = QUESTIONS + [Question("Bananas cure everything", frozenset({"99"}), label="NOT_ENOUGH_INFO", evidence_docs={})]
    core = DemoSearch(DOCS, fake_embed, questions=qs)
    html = render_search(core, "Bananas cure everything")  # SciFact claim whose answer-key doc no search finds
    assert "Your own claim" not in html and "None of the three searches" in html
    html_typed = render_search(core, "Completely new claim about bananas")
    assert "Your own claim" in html_typed


def test_headline_skips_excluded_rows_and_filters_setup(tmp_path):
    rows = ROWS + [
        dict(ROWS[0], claim="M", expected="", verdict="SUPPORT", correct="False", gold_docs="1"),  # excluded (mixed)
        dict(ROWS[0], setup="bm25/2000", claim="A"),
    ]
    p = tmp_path / "answers_detail.csv"
    _write_csv(p, rows)
    graded = load_graded(p, setup="hybrid/2000")
    assert [r["claim"] for r in graded] == ["A", "B", "C", "M"]
    res = tmp_path / "results.csv"
    _write_csv(res, [{"retriever": "hybrid", "chunk_size": "2000", "hit_rate": "0.85", "mrr": "0.664"}])
    h = headline(graded, res)
    assert h["claims"] == 3  # M excluded like the benchmark does
    assert h["accuracy_when_found"] == pytest.approx(1 / 2)


def test_precomputed_vectors_give_same_results(tmp_path):
    from demo_core import chunk_vectors

    vecs = chunk_vectors(DOCS, fake_embed)
    a = DemoSearch(DOCS, fake_embed, questions=QUESTIONS)
    calls = []
    b = DemoSearch(DOCS, lambda t: calls.append(len(t)) or fake_embed(t), questions=QUESTIONS, vectors=vecs)
    assert calls == []  # nothing embedded at start-up
    q = "Aspirin lowers heart attack risk"
    assert [h.doc_id for h in a.search(q, 3)["meaning"]] == [h.doc_id for h in b.search(q, 3)["meaning"]]
    assert [h.doc_id for h in a.search(q, 3)["hybrid"]] == [h.doc_id for h in b.search(q, 3)["hybrid"]]


def test_build_space_saves_vectors(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from build_space import build

    _fake_repo(tmp_path)
    out = build(tmp_path, tmp_path / "space_build", embed=fake_embed)
    assert np.load(out / "data" / "vectors.npy").shape[0] == 1
