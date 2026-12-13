# Live demo on Hugging Face Spaces: short design

Date: 2026-12-12 · Approved by owner ("DO THIS").

**Intent:** a recruiter or hiring manager clicks a link on the resume or LinkedIn and sees ragbench working in under a minute, with nothing to install.

**Goals**
- One-page Gradio app on a free Hugging Face Space, two tabs:
  1. **Try the search:** type any claim, or pick one of the 300 SciFact claims. Top 5 abstracts side by side for keyword (bm25), meaning (dense) and hybrid search. For SciFact claims, gold abstracts are marked.
  2. **See how the AI did:** pick one of the graded claims from the saved run. Shows claim, abstracts the AI read, its verdict and citations, the correct answer and a check or cross. Filter: all / correct / wrong / "answered when it shouldn't have".
- Header with headline numbers read from the saved results, links to GitHub.

**Non-goals:** live LLM calls (no key on the site, never runs out), uploading your own documents, multiple models.

**Anti-goals:** a demo that breaks when a quota runs out; exposing any API key; numbers on the page that differ from the README.

**Approaches**
| Approach | Trade-off | Decision |
|---|---|---|
| Gradio on HF Spaces | Standard for ML demos, free CPU, simple Python UI | **Chosen** (designer's call) |
| Streamlit on HF Spaces / Streamlit Cloud | Equally fine; slightly more boilerplate for tabs and tables | Not chosen |
| Static page with precomputed results only | Free anywhere, but no live search | Rejected: live search is the point |

**How it is built (designer's calls)**
- `space/demo_core.py`: pure functions (load data, search all retrievers, mark gold docs, filter graded answers, headline numbers), unit-tested offline with a fake embedder.
- `space/app.py`: Gradio UI only. Embeds the 5,183 abstracts once at startup (MiniLM, ~1–2 min on free CPU).
- `scripts/build_space.py`: assembles a deployable folder `space_build/` from `space/`, a copy of the `ragbench/` package, SciFact data (docs, labeled questions) and `results/scifact-answer/answers_detail.csv`. Run on the owner's Mac (has the data); output is git-ignored.
- Owner deploys with `huggingface-cli upload` (this workspace cannot push). Space README carries SciFact attribution (CC BY-NC 2.0; non-commercial demo).
- README gets a "Live demo" badge/link once the Space URL exists.
