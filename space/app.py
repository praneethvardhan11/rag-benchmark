"""ragbench live demo: compare retrieval methods on SciFact, and browse how an LLM answered.

Runs on Hugging Face Spaces (Gradio). No LLM calls and no API keys: the AI answers shown are the
saved results of a real benchmark run (results/scifact-answer/answers_detail.csv).
"""
from __future__ import annotations

import html
from pathlib import Path

import gradio as gr

from demo_core import DemoSearch, filter_graded, headline, load_graded

GITHUB = "https://github.com/praneethvardhan11/rag-benchmark"
LABELS = {"keyword": "Keyword (BM25)", "meaning": "Meaning (embeddings)", "hybrid": "Hybrid (both)"}
FILTERS = {
    "All graded claims": "all",
    "AI was right": "correct",
    "AI was wrong": "wrong",
    "AI answered when it shouldn't have": "overconfident",
}
CSS = """
.cols {display:grid; grid-template-columns:repeat(3,1fr); gap:12px}
.col h3 {margin:0 0 8px 0; font-size:1rem}
.card {border:1px solid var(--border-color-primary); border-radius:8px; padding:8px 10px; margin-bottom:8px}
.card.gold {border:2px solid #16a34a; background:rgba(22,163,74,.08)}
.card .t {font-weight:600; font-size:.9rem}
.card .s {font-size:.82rem; opacity:.85; margin-top:4px}
.tag {font-size:.72rem; color:#16a34a; font-weight:700}
@media (max-width: 800px) {.cols {grid-template-columns:1fr}}
"""


def _card(h, rank: int) -> str:
    gold = ' <span class="tag">✔ answer-key abstract</span>' if h.is_gold else ""
    title = html.escape(h.title or f"Document {h.doc_id}")
    return (
        f'<div class="card{" gold" if h.is_gold else ""}"><div class="t">{rank}. {title}{gold}</div>'
        f'<div class="s">{html.escape(h.snippet)}</div></div>'
    )


def render_search(core: DemoSearch, query: str) -> str:
    if not (query or "").strip():
        return "<p>Type a claim, or pick a SciFact claim from the list.</p>"
    results = core.search(query, k=5)
    cols = []
    for name, hits in results.items():
        found = any(h.is_gold for h in hits)
        cols.append(
            f'<div class="col"><h3>{LABELS[name]}{" ✅" if found else ""}</h3>'
            + "".join(_card(h, i) for i, h in enumerate(hits, 1))
            + "</div>"
        )
    if not core.has_answer_key(query):
        note = "<p>Your own claim: no answer key, so nothing is marked green.</p>"
    elif any(h.is_gold for hits in results.values() for h in hits):
        note = "<p>Green = the abstract SciFact's answer key links to this claim. ✅ = that search found it in the top 5.</p>"
    else:
        note = "<p>None of the three searches found this claim's answer-key abstract in the top 5: a retrieval miss.</p>"
    return note + '<div class="cols">' + "".join(cols) + "</div>"


def render_answer(core: DemoSearch, row: dict | None) -> str:
    if row is None:
        return "<p>No claims match this filter.</p>"
    mark = "✅ Correct" if row["correct"] else "❌ Wrong"
    shown = "".join(_card(core.hit(d, frozenset(row["gold_docs"])), i) for i, d in enumerate(row["shown_docs"], 1))
    cited = ", ".join(html.escape(d) for d in row["cited_docs"]) or "none"
    why = ""
    if row["expected"] == "NOT_ENOUGH_INFO" and not row["gold_docs"]:
        why = "<p><i>SciFact's experts say no abstract settles this claim, so the right answer is NOT_ENOUGH_INFO.</i></p>"
    elif row["expected"] == "NOT_ENOUGH_INFO":
        why = "<p><i>Search missed the evidence, so the AI couldn't know: the right answer is NOT_ENOUGH_INFO.</i></p>"
    return (
        f"<h3>{html.escape(row['claim'])}</h3>"
        f"<p><b>AI verdict:</b> {html.escape(row['verdict'] or 'unreadable reply')} &nbsp; "
        f"<b>Correct answer:</b> {html.escape(row['expected'] or 'excluded')} &nbsp; <b>{mark}</b></p>"
        f"<p><b>AI cited:</b> {cited}</p>{why}<p><b>Abstracts the AI read</b> (green = real evidence):</p>{shown}"
    )


def _choice(r: dict) -> str:
    return f"{'✅' if r['correct'] else '❌'} {r['claim']}"


def build_app(core: DemoSearch, graded: list[dict], numbers: dict) -> gr.Blocks:
    by_choice = {_choice(r): r for r in graded}
    claims = sorted(q.question for q in core.questions)
    with gr.Blocks(title="ragbench live demo") as app:
        gr.Markdown(
            f"# ragbench: which retrieval setup actually works for RAG?\n"
            f"On SciFact (5,183 science abstracts), **{numbers['best_retriever']} search found the right abstract "
            f"in its top 10 for {numbers['best_hit_rate']:.0%} of claims**. When the right abstract was among the 5 "
            f"an LLM read, it judged the claim correctly **{numbers['accuracy_when_found']:.0%}** of the time, but on "
            f"claims no abstract settles it still gave a verdict **{numbers['overconfident']} of "
            f"{numbers['no_info_claims']}** times. "
            f"[Code and full results on GitHub]({GITHUB})"
        )
        with gr.Tab("Try the search"):
            with gr.Row():
                pick = gr.Dropdown(claims, label="Pick a SciFact claim", value=None)
                typed = gr.Textbox(
                    label="…or type your own claim",
                    placeholder="e.g. Vitamin D reduces the risk of fractures",
                    max_length=500,
                )
            go = gr.Button("Search", variant="primary")
            out = gr.HTML(render_search(core, ""))
            pick.change(lambda c: render_search(core, c or ""), pick, out)
            typed.submit(lambda t: render_search(core, t), typed, out)
            go.click(lambda t: render_search(core, t), typed, out)
        with gr.Tab("See how the AI did"):
            gr.Markdown(
                f"{numbers['claims']} claims answered by an LLM from the top 5 hybrid-search abstracts, graded against "
                "SciFact's answer key. Saved results from a real run: no live AI calls."
            )
            kind = gr.Radio(list(FILTERS), value="All graded claims", label="Show")
            first = [_choice(r) for r in graded]
            claim = gr.Dropdown(first, value=first[0] if first else None, label="Claim")
            detail = gr.HTML(render_answer(core, graded[0] if graded else None))

            def on_filter(k):
                rows = filter_graded(graded, FILTERS[k])
                choices = [_choice(r) for r in rows]
                return gr.update(choices=choices, value=choices[0] if choices else None), render_answer(
                    core, rows[0] if rows else None
                )

            kind.change(on_filter, kind, [claim, detail])
            claim.change(lambda c: render_answer(core, by_choice.get(c)), claim, detail)
    return app


def main() -> None:
    from ragbench.data import load_documents, load_questions
    from ragbench.retrievers import sentence_transformer_embedder

    import numpy as np

    here = Path(__file__).resolve().parent / "data"
    vectors_file = here / "vectors.npy"
    vectors = np.load(vectors_file) if vectors_file.exists() else None
    if vectors is None:
        print("No precomputed vectors: embedding 5,183 abstracts (a few minutes on free CPU)...")
    core = DemoSearch(
        load_documents(here / "docs"),
        sentence_transformer_embedder("all-MiniLM-L6-v2"),
        questions=load_questions(here / "questions.jsonl"),
        vectors=vectors,
    )
    graded = load_graded(here / "answers_detail.csv")
    build_app(core, graded, headline(graded, here / "results.csv")).launch(css=CSS)


if __name__ == "__main__":
    main()
