# Answer-Quality Stage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in stage that has a free LLM verify SciFact claims from retrieved abstracts and grades verdicts and citations against gold labels.

**Architecture:** `ragbench/llm.py` (OpenAI-compatible client, retries, pacing, disk cache), `ragbench/answering.py` (prompt, parsing, expected verdict, per-setup scoring, run loop), report + CLI wiring behind an optional `answer:` config section.

**Tech Stack:** Python ≥3.10, standard library `urllib` for HTTP, numpy, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-12-answer-quality-design.md`

## Global Constraints

- Configs without `answer:` behave exactly as before; CI quickstart unchanged.
- Tests run offline; no API key, no network.
- No new dependencies (no LangChain, no provider SDKs, no requests/httpx).
- Prompt is one module-level constant `PROMPT_TEMPLATE` in `ragbench/answering.py`.
- Verdicts: `SUPPORT`, `CONTRADICT`, `NOT_ENOUGH_INFO`.
- API key read from env var named by `api_key_env`; never from config.
- Default `max_questions: 100`, first N claims in file order.

## Review Focus

1. Questions file without `label` used with `answer:` → clear error naming the file, not a KeyError.
2. LLM cites a chunk id (`123#0`) or an integer instead of a doc id → normalized to doc id `123`.
3. Empty reply / non-JSON reply / JSON with unknown verdict → format failure, run continues.
4. Daily-limit 429 (Retry-After > 300 s) → stops with a message saying finished calls are cached.
5. Setup listed in `answer.setups` that was not run in retrieval → clear error before any LLM call.

---

### Task 1: Labels in the data model and download script

**Files:** Modify `ragbench/data.py`, `scripts/download_scifact.py`; Test `tests/test_answering.py`

**Interfaces:**
- Produces: `Question(question: str, relevant_docs: frozenset[str], label: str | None = None, evidence_docs: dict[str, str] | None = None)` (evidence_docs stored as a tuple of pairs internally if needed for hashing; exposed as mapping via property is acceptable). `load_questions` reads optional `label`, `evidence_docs`.

- [ ] Test `test_load_questions_with_and_without_labels`: a jsonl with one labeled line and one unlabeled line loads; labeled has `label == "SUPPORT"` and `evidence_docs == {"1": "SUPPORT"}`; unlabeled has `label is None`.
- [ ] Run, see fail; implement; run full suite, see pass.
- [ ] Download script: fetch SciFact release `data.tar.gz` (official URL `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`), read `claims_dev.jsonl`, map claim id → label + per-doc labels (`evidence` dict: doc id → list of {label}); write `label`/`evidence_docs` into questions.jsonl lines whose BEIR query id matches; print match count and `sys.exit` with a clear message if matched < 95% of questions. Per-doc label = SciFact label of that doc's first evidence set; claim label = the per-doc labels if all equal, else `"MIXED"`.
- [ ] Commit.

### Task 2: Prompt, parsing, expected verdict, scoring

**Files:** Create `ragbench/answering.py`; Test `tests/test_answering.py`

**Interfaces:**
- Produces:
  - `PROMPT_TEMPLATE: str`; `build_prompt(claim: str, passages: list[Chunk]) -> str` (each passage shown as `[doc <doc_id>] <text>`).
  - `ParsedAnswer(verdict: str | None, cited_docs: tuple[str, ...], format_ok: bool)`; `parse_reply(text: str) -> ParsedAnswer`.
  - `expected_verdict(question: Question, shown_docs: list[str]) -> str | None` (None = mixed → excluded).
  - `ClaimResult(question, expected, parsed, shown_docs, gold_shown: frozenset[str], reply: str)`.
  - `AnswerScore` dataclass with fields `setup, n, mixed_excluded, evidence_found, verdict_accuracy, accuracy_when_found, correct_abstention, hallucinated_verdict, citation_precision, citation_recall, invalid_citations, format_failures, llm_calls, cache_hits, seconds_per_claim` + `as_dict()`.
  - `score(setup: str, results: list[ClaimResult], llm_calls: int, cache_hits: int, seconds: float) -> AnswerScore`. Rates over empty denominators = `float("nan")`.
- [ ] Tests: `test_parse_clean_json`, `test_parse_fenced_and_prose` (```json fence; "Sure! {...} hope this helps"), `test_parse_verdict_synonyms` (SUPPORTS→SUPPORT, REFUTES/REFUTED/CONTRADICTS→CONTRADICT, NEI/"not enough info"→NOT_ENOUGH_INFO), `test_parse_garbage_is_format_failure` ("", "no idea", `{"verdict":"MAYBE"}`), `test_parse_normalizes_citations` (`["123#0", 45]` → `("123","45")`), `test_expected_verdict` (found→gold label; missed→NOT_ENOUGH_INFO; retrieved gold docs disagree→None), `test_score_known_case` (4 claims hand-built: verify each metric's exact value), `test_build_prompt_lists_doc_ids`.
- [ ] Run fail → implement → pass → commit.

### Task 3: LLM client with retries, pacing, cache

**Files:** Create `ragbench/llm.py`; Test `tests/test_llm.py`

**Interfaces:**
- Produces:
  - `class LLMError(RuntimeError)`, `class DailyLimitReached(LLMError)`.
  - `ChatClient(base_url: str, model: str, api_key_env: str | None = None, temperature: float = 0.0, timeout_s: float = 60, max_retries: int = 5, requests_per_minute: float | None = None, transport=None, sleep=time.sleep)`; `.complete(prompt: str) -> str`. `transport(url, headers: dict, body: bytes, timeout) -> (status: int, headers: dict, body: bytes)`; default uses urllib. 429/5xx retried with backoff `min(2**attempt, 30)` or `Retry-After`; Retry-After > 300 → `DailyLimitReached`. Missing key env → `LLMError` naming the variable (checked at construction when `api_key_env` set).
  - `CachedClient(client, cache_dir: str | Path, key_parts: tuple)`; `.complete(prompt) -> str`; attributes `calls`, `hits`. Key = sha256 of json of `(*key_parts, prompt)`; one JSON file per key.
- [ ] Tests: `test_complete_sends_openai_shape` (fake transport captures url endswith `/chat/completions`, body has model, temperature, messages[0].content == prompt, Authorization header), `test_retry_honors_retry_after` (429 with Retry-After 2 then 200 → sleep called with 2), `test_daily_limit_raises` (Retry-After 3600), `test_missing_key_errors` (monkeypatch delenv), `test_cache_second_run_no_calls`, `test_cache_key_differs_by_model`.
- [ ] Run fail → implement → pass → commit.

### Task 4: Run loop, report, CLI, config

**Files:** Modify `ragbench/answering.py`, `ragbench/report.py`, `ragbench/__main__.py`, `.gitignore`; Create `configs/scifact-answer.yaml`; Test `tests/test_answering.py`

**Interfaces:**
- Consumes: Tasks 1–3; `chunk_documents`, retriever factories from `build_factories`.
- Produces:
  - `run_answers(docs, questions, setups: list[tuple[str, int, int]], factories, client, context_k: int, progress=print) -> tuple[list[AnswerScore], list[ClaimResult-row dicts]]`; setups are `(retriever, chunk_size, overlap)`; claims without `label` → `ValueError` naming the problem; `max_questions` applied by caller.
  - `report.save_answers(scores, details, out_dir) -> dict[str, Path]` writing `answers.csv`, `answers_detail.csv`, `answers.md`, `answers_by_setup.png` (grouped bars: evidence found vs verdict accuracy per setup).
  - `__main__`: if `answer` in cfg: validate setups ⊂ retrieval runs (match retriever name + chunk size; overlap taken from `chunking`), build `ChatClient` + `CachedClient(key_parts=(base_url, model, temperature))`, slice questions to `max_questions`, call `run_answers`, `save_answers`, print markdown. `DailyLimitReached` → print message and exit code 2 after retrieval results are saved.
- [ ] Tests: `test_run_answers_end_to_end_fake_llm` (3 tiny docs, 2 labeled claims, BM25, fake client returning fixed JSON; check scores and detail row count), `test_run_answers_requires_labels`, `test_cli_without_answer_section_unchanged` (run `main` on `configs/quickstart.yaml` in tmp output dir; no answers files), `test_cli_rejects_unknown_answer_setup` (SystemExit before client built).
- [ ] Run fail → implement → pass → full suite → quickstart run → commit.

### Task 5: Docs and run checklist

**Files:** Modify `README.md`, `GETTING_STARTED.md`

- [ ] README: "Answer quality (new)" section: what it measures (plain table of metrics), the prompt (quoted from code), how to run (`configs/scifact-answer.yaml`, env var), results placeholder clearly marked `<!-- fill after run -->`, known limitation (document-level evidence). Roadmap tick. Fix test count to actual.
- [ ] GETTING_STARTED: free Groq key steps, set `GROQ_API_KEY` on Mac/Linux and Windows, Gemini/Ollama alternatives, 100-claim run, raising to 300, what to do on daily limit.
- [ ] Commit.
