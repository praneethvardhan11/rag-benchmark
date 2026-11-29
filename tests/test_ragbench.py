import numpy as np
import pytest

from ragbench import metrics
from ragbench.chunking import Chunk, chunk_documents, split_text
from ragbench.data import Document, load_documents, load_questions
from ragbench.report import best, to_markdown
from ragbench.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, tokenize
from ragbench.runner import run_benchmark

# ---------- chunking ----------


def test_split_respects_size():
    pieces = split_text("Word. " * 500, size=200, overlap=50)
    assert len(pieces) > 1
    assert all(len(p) <= 200 for p in pieces)


def test_split_short_text_is_one_piece():
    assert split_text("Just one short sentence.", size=200, overlap=20) == ["Just one short sentence."]


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_split_rejects_bad_settings(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


def test_chunk_ids_point_to_their_document():
    chunks = chunk_documents([Document("a", "x " * 300)], size=100, overlap=10)
    assert all(c.doc_id == "a" and c.chunk_id.startswith("a#") for c in chunks)


# ---------- retrievers ----------

CHUNKS = [
    Chunk("refund#0", "refund", "Refunds are issued within 30 days of payment."),
    Chunk("gpu#0", "gpu", "A100 GPU instances cost 3.20 dollars per hour."),
    Chunk("mfa#0", "mfa", "Multi-factor authentication is required for administrators."),
]


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the GPU price?") == ["gpu", "price"]


def test_bm25_finds_keyword_match():
    r = BM25Retriever()
    r.index(CHUNKS)
    assert r.search("how much does a GPU cost", k=1)[0].doc_id == "gpu"


def fake_embedder(texts):
    """Deterministic toy embedding: one dimension per topic word."""
    vocab = ["refund", "gpu", "authentication"]
    return np.array([[float(w in t.lower()) for w in vocab] + [0.01] for t in texts])


def test_dense_ranks_by_similarity():
    r = DenseRetriever(fake_embedder)
    r.index(CHUNKS)
    assert r.search("authentication setup", k=1)[0].doc_id == "mfa"


def test_hybrid_combines_both():
    r = HybridRetriever([BM25Retriever(), DenseRetriever(fake_embedder)])
    r.index(CHUNKS)
    results = r.search("refund timing", k=2)
    assert results[0].doc_id == "refund"
    assert len({c.chunk_id for c in results}) == 2


# ---------- metrics ----------


def test_metrics_count_documents_not_chunks():
    results = [Chunk("b#0", "b", ""), Chunk("b#1", "b", ""), Chunk("a#0", "a", "")]
    relevant = frozenset({"a"})
    assert metrics.hit(results, relevant) == 1.0
    assert metrics.reciprocal_rank(results, relevant) == 0.5  # 'a' is the 2nd unique doc
    assert metrics.recall(results, frozenset({"a", "c"})) == 0.5


def test_metrics_zero_when_nothing_relevant():
    results = [Chunk("b#0", "b", "")]
    assert metrics.hit(results, frozenset({"a"})) == 0.0
    assert metrics.reciprocal_rank(results, frozenset({"a"})) == 0.0


# ---------- end to end on the bundled sample data ----------


def test_sample_data_loads():
    docs = load_documents("data/sample/docs")
    questions = load_questions("data/sample/questions.jsonl")
    doc_ids = {d.doc_id for d in docs}
    assert len(docs) == 10 and len(questions) == 30
    assert all(q.relevant_docs <= doc_ids for q in questions), "questions must point at real docs"


def test_benchmark_runs_and_reports(tmp_path):
    docs = load_documents("data/sample/docs")
    questions = load_questions("data/sample/questions.jsonl")
    results = run_benchmark(
        docs, questions, [(200, 40), (400, 80)], {"bm25": BM25Retriever}, k=3, progress=lambda _: None
    )
    assert len(results) == 2
    assert all(0 <= r.mrr <= r.hit_rate <= 1 for r in results)
    assert best(results).hit_rate > 0.5
    assert "| 1 | bm25 |" in to_markdown(results, k=3)


def test_rerank_reorders_candidates():
    from ragbench.retrievers import RerankRetriever

    def prefer_gpu(query, texts):
        return np.array([float("GPU" in t) for t in texts])

    r = RerankRetriever(BM25Retriever(), prefer_gpu, depth=3)
    r.index(CHUNKS)
    assert r.name == "bm25+rerank"
    assert r.search("refunds within 30 days", k=1)[0].doc_id == "gpu"
