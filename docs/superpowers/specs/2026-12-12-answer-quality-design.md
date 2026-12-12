# Answer-quality stage for ragbench: design

Date: 2026-12-12 · Status: draft for approval

## Intent and the why

ragbench today scores retrieval only: did the right abstract land in the top k? It does not score what an LLM *does* with those abstracts. The new stage closes that gap: for each SciFact claim, an LLM reads the retrieved abstracts, decides whether the claim is **supported**, **refuted**, or there is **not enough info**, and cites the abstracts it used. ragbench grades the verdict and the citations against SciFact's own labels.

Why the owner wants it:

- It completes "project 2" in his career plan, which asks for answer accuracy and citation correctness, not just retrieval scores.
- It answers the question a LinkedIn reader asked publicly: does better retrieval actually produce better answers, and how much does the model hallucinate when retrieval misses?
- It is portfolio work for entry-level AI Engineer roles, so the code must stay small, readable, tested, and explainable in an interview.

The headline it should make possible: "Hybrid search found the evidence X% of the time vs. Y% for keyword. That turned into Z% vs. W% correct verdicts, and when evidence was missing the model guessed instead of abstaining N% of the time."

## Goals

1. Grade LLM verdicts on SciFact claims against gold labels, with no LLM judge needed.
2. Grade citations: right abstracts cited, no invented citations.
3. Measure abstention: when retrieval missed all gold evidence, the right answer is "not enough info"; anything else counts as a hallucinated verdict.
4. Run on any OpenAI-compatible endpoint (Groq, Gemini, Ollama, OpenAI), switched by config. Default to a **free** provider.
5. Survive free-tier rate limits: cache every LLM reply on disk so an interrupted run resumes and re-scoring costs zero calls.
6. Report in the same style as today: CSV + Markdown table + one chart, in the run's `output_dir`.

## Non-goals

- General free-form Q&A on the user's own documents (needs an LLM judge; later roadmap item). v1 is SciFact-style claim verification only.
- Fine-tuning or the custom reranker (separate project, comes next).
- A web UI or live demo.
- Re-running all 9 retrieval setups through the LLM by default.

## Anti-goals (would make this a failure even if it works)

- **Breaking existing runs.** Every existing config, test, and the CI quickstart must behave exactly as today. The stage is opt-in.
- **CI needing an API key or network.** Tests must run offline with a fake LLM.
- **Heavy dependencies.** The repo's stated design value is small dependencies (BM25 from scratch). Adding LangChain or provider SDKs is out.
- **Hidden prompts.** The exact prompt must be readable in one place in the code and quoted in the README.
- **Overstated results.** Numbers must say which model and provider produced them; LLM output varies.

## Constraints

- Python ≥ 3.10, existing package layout (`ragbench/`), existing `Retriever` interface (`index`, `search`) and `Chunk`/`Question` dataclasses.
- Free-tier providers impose per-minute and per-day request limits that change over time; do not hard-code limits.
- API keys come from environment variables, never from config files or the repo.
- SciFact test claims in ragbench (`data/scifact/questions.jsonl`, 300 claims from BEIR's test qrels) only include claims that have evidence, so the gold verdict for every claim is SUPPORT or CONTRADICT.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| **A. One small client for the OpenAI-compatible chat API** | ~60 lines, standard library HTTP (or one light package); any provider by changing `base_url` + `model`; prompt fully visible | **Chosen** by the owner |
| B. LangChain chat models | Recruiter keyword, but a large dependency and the prompt/request become opaque; conflicts with repo's small-deps value | Rejected |
| C. Each provider's own SDK | More code and deps for the same result; every new provider = new code | Rejected |

## Decided by the owner

- Build the answer-quality stage first (before the fine-tuned reranker).
- Use a free model by default.
- Approach A.
- Run plan: the strongest free model, **100 claims first**, then grow to all 300. `max_questions` takes the first N claims in file order (deterministic), so raising it reuses every cached reply and only calls the LLM for the new claims. Results from 100 claims are reported as early results with their wider uncertainty (about ±8 points).

## The design

### Data: gold labels

The download script (`scripts/download_scifact.py`) is extended to also write, per claim, the gold label and gold evidence documents. Each line of `data/scifact/questions.jsonl` gains two optional fields:

```json
{"question": "...", "relevant_docs": ["123", "456"], "label": "SUPPORT", "evidence_docs": {"123": "SUPPORT", "456": "SUPPORT"}}
```

- `label`: the claim-level verdict, `SUPPORT` or `CONTRADICT`.
- `evidence_docs`: per-document label (SciFact labels evidence per document).
- Source: the original SciFact release (allenai). BEIR's SciFact "test" queries are believed to be the original SciFact **dev** claims (SciFact's own test labels are hidden). The builder must **verify this by matching claim ids and text** and fail loudly if fewer than ~95% of the 300 claims match. The Hugging Face `allenai/scifact` dataset is script-based (newer `datasets` versions refuse loading scripts), so prefer the official release archive or a Parquet conversion; the exact source is left to the builder as long as the id check passes.
- `load_questions` keeps working on files without these fields. `Question` gains optional `label` and `evidence_docs` (default `None`).

### Expected answer per claim and setup

For one claim and one retrieval setup, the LLM sees the top `context_k` retrieved passages. Let *G* be the gold evidence docs and *R* the docs among those passages.

- If R ∩ G is non-empty: **expected verdict** = the label of the retrieved gold docs. If the retrieved gold docs disagree (rare), mark the claim `mixed` and exclude it from verdict accuracy (count reported).
- If R ∩ G is empty: **expected verdict** = `NOT_ENOUGH_INFO`.

This makes the score fair to the LLM: it is never penalized for evidence it was not shown.

**Designer's call: evidence is judged at document level**, consistent with the rest of ragbench. A small chunk of a gold abstract may miss SciFact's rationale sentences, which would unfairly penalize small chunks. To keep the headline comparison fair, the default answer setups compare the three retrievers **at chunk size 2000** (whole abstracts for SciFact). A rationale-sentence check is a possible later refinement, noted as a known limitation in the README.

### The LLM call

- One prompt template in `ragbench/answering.py` (a module-level constant). It gives the claim and the passages, each labeled with its doc id, and asks for JSON only:
  `{"verdict": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO", "cited_docs": ["<doc id>", ...]}`
- Instructions in the prompt: decide only from the passages; cite only ids shown; use NOT_ENOUGH_INFO if the passages do not settle it.
- `temperature: 0`.
- Parsing is tolerant: extract the first JSON object from the reply (models sometimes wrap it in code fences or prose). Normalize verdict spelling (e.g. "SUPPORTS", "REFUTES", "NEI"). A reply that still cannot be parsed counts as a **format failure** (wrong verdict, no citations) and is reported.

### LLM client (`ragbench/llm.py`)

- `ChatClient(base_url, model, api_key_env, temperature=0, timeout_s=60)` with one method `complete(prompt: str) -> str`, POSTing to `{base_url}/chat/completions` (the OpenAI-compatible shape that Groq, Gemini, Ollama, and OpenAI all accept).
- Retries on HTTP 429 and 5xx with exponential backoff, honoring `Retry-After` when present; gives up after a configurable number of attempts and raises a clear error that says the cache keeps all finished calls, so rerunning resumes.
- **Designer's call: limits.** Optional client-side pacing (`requests_per_minute` in the `llm:` config) to avoid constant 429s. If a 429's `Retry-After` is longer than a few minutes (a daily limit), the client stops right away with a "daily limit reached; rerun later, finished calls are cached" message instead of sleeping for hours.
- Missing API key: clear error naming the env var (Ollama needs none; `api_key_env` may be omitted).
- **Disk cache** wrapper: key = SHA-256 of (base_url, model, temperature, prompt). One JSON file per reply under `cache_dir` (default `.cache/llm/`, added to `.gitignore`). Cache hit = no network call.
- Interface is a simple callable/protocol so tests inject a fake client.

### Config

An optional `answer:` section in the YAML config. Absent = today's behavior exactly.

```yaml
answer:
  setups:                     # which retrieval setups to answer with
    - {retriever: hybrid, chunk_size: 2000}
    - {retriever: dense,  chunk_size: 2000}
    - {retriever: bm25,   chunk_size: 2000}
  context_k: 5                # passages given to the LLM
  max_questions: 100          # owner's choice: start at 100, later raise to 300 (null = all)
  llm:
    base_url: https://api.groq.com/openai/v1
    model: llama-3.3-70b-versatile
    api_key_env: GROQ_API_KEY
    temperature: 0
  cache_dir: .cache/llm
```

- Default provider in the shipped SciFact config: **Groq** (free tier, fast, open model, so others can reproduce). Commented-out alternatives in the config for Gemini's OpenAI-compatible endpoint and local Ollama. Model names are examples; the builder confirms current free model names when writing docs.
- A new config `configs/scifact-answer.yaml` holds this; the existing `configs/scifact.yaml` is unchanged.
- If a listed setup is not among the retrieval setups in the same config, fail with a clear message.

### Metrics (per answered setup)

| Metric | Definition |
|---|---|
| Evidence found | share of claims where R ∩ G is non-empty (this is retrieval hit rate at `context_k`) |
| Verdict accuracy | share of claims where verdict = expected verdict (excluding `mixed`) |
| Accuracy when evidence found | verdict accuracy on claims with R ∩ G non-empty |
| Correct abstention | among claims with R ∩ G empty, share answered NOT_ENOUGH_INFO |
| Hallucinated verdict | among claims with R ∩ G empty, share answered SUPPORT or CONTRADICT |
| Citation precision | cited ∩ G / cited, averaged over claims with ≥1 citation |
| Citation recall | cited ∩ (R ∩ G) / (R ∩ G), averaged over claims with R ∩ G non-empty |
| Invalid citations | share of claims citing at least one id not among the passages shown |
| Format failures | share of replies that could not be parsed |
| LLM calls / cache hits, s per claim | cost and speed |

### Flow and code layout

1. Existing retrieval benchmark runs as today.
2. If `answer:` is present: for each listed setup, rebuild that retriever on the same chunks (or reuse it, builder's call), retrieve `context_k` passages per labeled claim, call the LLM through the cache, parse, score.
3. Write `answers.csv` (one row per setup with the metrics above), `answers_detail.csv` (one row per claim × setup: claim, expected, verdict, cited, correct, raw reply path), `answers.md`, and a chart `answers_by_setup.png` showing evidence found vs. verdict accuracy per setup.
4. Print a short summary to the console.

New/changed files: `ragbench/llm.py` (client + cache), `ragbench/answering.py` (prompt, parsing, expected verdict, scoring), changes in `ragbench/__main__.py`, `ragbench/data.py`, `ragbench/report.py`, `scripts/download_scifact.py`, new `configs/scifact-answer.yaml`, `.gitignore`.

### Tests (offline, run in CI)

Using a fake client that returns scripted replies:

- parsing: clean JSON, fenced JSON, prose around JSON, verdict synonyms, garbage → format failure;
- expected verdict: evidence retrieved, evidence missed, mixed labels;
- every metric on a tiny hand-made case with known answers;
- cache: second run makes zero calls; different model = different key;
- client retry on 429 honors Retry-After (fake HTTP layer, no network);
- config without `answer:` behaves exactly as before; quickstart CI step unchanged;
- `load_questions` accepts files with and without the new fields.

### Docs

- README: new "Answer quality" results section (after the real run), the prompt quoted, the model/provider/date named, the metric table explained in plain words, roadmap item ticked. Fix "14 tests" to the real count.
- GETTING_STARTED: how to get a free Groq key (and the Gemini / Ollama alternatives), set the env var on Mac/Windows, and run a 30-claim quick run first.

## Who runs what

**Designer's call:** the build workspace cannot reach SciFact's sources or any LLM provider. The build delivers code, offline tests, the extended download script, and docs with clearly marked placeholders for results, model and date, plus a short run checklist. The owner runs the download and the LLM run with his own free key, then the README results are filled in from the real output. If the label id-match check fails on his machine, that is debugged then.

## Left to the builder

- Exact source and download mechanics for SciFact labels, as long as the id-match check passes.
- Whether to reuse built retrievers or rebuild them for the answer stage.
- HTTP library: standard library `urllib` or one light package (`requests`/`httpx`); no provider SDKs, no LangChain.
- Retry counts, backoff timings, chart styling (match the existing chart).
- Exact wording of the prompt, within the rules above.
