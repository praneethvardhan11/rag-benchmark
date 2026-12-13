# Getting started: from zero to a project on GitHub

This guide assumes you have never set up a Python project or used GitHub. Follow it in order. Total time: about 1–2 hours.

---

## Part 1: Install the tools (once, ~20 minutes)

You need three things:

| Tool | What it is | Get it |
|---|---|---|
| **Python 3.11+** | The programming language this project is written in | [python.org/downloads](https://www.python.org/downloads/) (Windows: tick **"Add Python to PATH"** during install) |
| **Git** | Tracks every change to your code | [git-scm.com/downloads](https://git-scm.com/downloads) |
| **VS Code** | A free code editor | [code.visualstudio.com](https://code.visualstudio.com/) |

Check they installed. Open a **terminal** (Mac: Terminal app. Windows: "Git Bash", installed with Git) and type:

```bash
python --version     # should say Python 3.11 or higher (on Mac try: python3 --version)
git --version
```

> **Mac note:** if `python` doesn't work, use `python3` everywhere this guide says `python`.

Tell Git who you are (use the email from your GitHub account):

```bash
git config --global user.name "Praneeth Vardhan"
git config --global user.email "you@example.com"
```

---

## Part 2: Run the project on your computer (~15 minutes)

**1. Unzip** `rag-benchmark.zip` somewhere easy, like your `Documents` folder.

**2. Open the folder in a terminal:**

```bash
cd ~/Documents/rag-benchmark
```

**3. Create a virtual environment.** This is a private box for this project's libraries, so they don't clash with other projects.

```bash
python -m venv .venv
source .venv/bin/activate        # Mac/Linux
source .venv/Scripts/activate    # Windows (Git Bash)
```

Your prompt now starts with `(.venv)`. You need to run the `activate` line each time you open a new terminal for this project.

**4. Install the libraries:**

```bash
pip install -r requirements.txt
```

This takes a few minutes the first time (it downloads PyTorch for the embedding model).

**5. Run the tests.** These check that the code works:

```bash
pytest
```

You should see `72 passed, 2 skipped` (the 2 skipped tests check the web demo and need gradio).

**6. Run your first benchmark** (keyword search only, takes one second):

```bash
python -m ragbench --config configs/quickstart.yaml
```

You'll see a results table. Files are saved in `results/quickstart/`.

**7. Run the full comparison** (keyword vs. semantic vs. hybrid search):

```bash
python -m ragbench --config configs/sample.yaml
```

The first time, it downloads a free embedding model (~90 MB). Open `results/sample/mrr_by_setup.png` to see the chart.

---

## Part 3: Understand what you just ran (~20 minutes)

**The problem.** A RAG app answers questions from documents. Step one is *retrieval*: finding the right pieces of text. If retrieval fails, the AI answers from the wrong text, no matter how good the model is. This project measures which retrieval setup works best.

**What gets tested:**

- **Chunk size:** documents are cut into pieces ("chunks") before searching. Small chunks are precise but can lose context. Large chunks keep context but add noise.
- **Retriever:**
  - `bm25`: keyword search, the algorithm classic search engines use. Matches exact words.
  - `dense`: semantic search with embeddings. Matches meaning ("get my money back" finds "refund").
  - `hybrid`: combines both rankings with Reciprocal Rank Fusion.

**The scores** (all between 0 and 1, higher is better):

- **Hit rate@k:** share of questions where the right document appeared in the top k results.
- **MRR@k:** rewards finding it *first*. 1.0 if it's result #1, 0.5 if #2, 0.33 if #3.
- **Recall@k:** for questions with several right documents, the share of them found.

**Where things live:**

```
ragbench/
  data.py        loads documents and questions
  chunking.py    cuts documents into chunks
  retrievers.py  the three search methods
  metrics.py     the scoring
  runner.py      runs every combination
  report.py      saves the table and chart
configs/         settings for each run (edit these!)
data/sample/     10 small documents + 30 test questions
tests/           automatic checks
```

**Try this:** open `configs/sample.yaml` in VS Code, add `- {size: 100, overlap: 20}` under `chunking`, and run it again. What happens to the scores?

---

## Part 4: Put it on GitHub (~20 minutes)

**1. Create a GitHub account** at [github.com](https://github.com) if you don't have one. Pick a professional username (e.g. `praneethvardhan11`), since recruiters will see it.

**2. Create an empty repository:** click **+** (top right) → **New repository**.

- Name: `rag-benchmark`
- Public
- **Don't** tick "Add a README" (you already have one)
- Click **Create repository**

**3. Upload your code.** In your terminal, inside the project folder:

```bash
git init
git add .
git commit -m "Initial version: BM25, dense and hybrid retrieval benchmark"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/rag-benchmark.git
git push -u origin main
```

GitHub will ask you to sign in. If it asks for a password, it means a **personal access token**, not your account password: GitHub → Settings → Developer settings → Personal access tokens → **Generate new token (classic)** → tick `repo` → copy it and paste it as the password. (Easier alternative: install [GitHub Desktop](https://desktop.github.com/) and use "Add existing repository".)

**4. Check it worked.** Refresh the GitHub page. You'll see your files and README. Click the **Actions** tab: GitHub is running your tests automatically. A green tick means they passed.

**5. Edit the README:** replace `YOUR-USERNAME` with your real one, and paste your results table from `results/sample/results.md`.

**6. Save and upload changes** (you'll repeat this every time you change something):

```bash
git add .
git commit -m "Add sample benchmark results to README"
git push
```

**7. Pin it:** on your GitHub profile page, click **Customize your pins** and select `rag-benchmark`.

---

## Part 5: Make it impressive (the next 2 weeks)

The sample data is small and easy, so every method scores high. The interesting results come from a real benchmark.

**Week 1: run on real data**

```bash
pip install datasets
python scripts/download_scifact.py
python -m ragbench --config configs/scifact.yaml
```

SciFact has 5,183 science abstracts and 300 test questions. Put the results table and chart in your README and write two sentences on what you found (for example, which method won and by how much).

**Week 2: add one improvement and measure it.** Pick one:

- A **reranker** (a second model that re-sorts the top 20 results), e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`
- A **different embedding model**, e.g. `BAAI/bge-small-en-v1.5`
- **Your own documents**: put `.md` files in a folder, write 30 questions in a `.jsonl` file, make a new config

**Then share it:** write a short LinkedIn post: what you built, the one most surprising result, the chart, and the GitHub link.

---

## Part 6: Answer quality with a free LLM (~30 minutes to set up, then runs over several days)

This checks whether better retrieval gives better *answers*: a free AI reads the retrieved abstracts and says whether each claim is supported, refuted, or not settled, and ragbench grades it against SciFact's answer key.

**1. Download SciFact with its labels** (rerun this even if you downloaded SciFact before, so the labels get added):

```bash
pip install datasets
python scripts/download_scifact.py
```

It should print `Matched gold labels for 300 of 300 questions` (or close). If it prints a WARNING instead, retrieval benchmarks still work, but copy the message and ask Claude before running the answer stage.

**2. Get a free Groq API key** (no credit card):

1. Go to [console.groq.com](https://console.groq.com) and sign up.
2. Open **API Keys** → **Create API Key**, and copy it. Treat it like a password: never put it in a file you commit.
3. Check the model is still offered: open **Settings → Limits** and look for `openai/gpt-oss-120b` and its daily limits. Groq changes models and free limits often. If it's gone, pick another listed model and put its name in `model:` in `configs/scifact-answer.yaml`.

**3. Put the key in your terminal** (do this in every new terminal window):

```bash
# Mac / Linux / Git Bash
export GROQ_API_KEY=paste-your-key-here

# Windows PowerShell
$env:GROQ_API_KEY="paste-your-key-here"
```

**4. Run it** on the first 100 claims:

```bash
python -m ragbench --config configs/scifact-answer.yaml
```

Results land in `results/scifact-answer/`: `answers.md` (the table), `answers_by_setup.png` (the chart), and `answers_detail.csv` (every claim, what the AI said, and whether it was right: great for finding examples for a post).

**How long it takes on a free tier.** Each claim sends about 2,000–2,500 tokens (5 abstracts). Free daily limits are often around 100,000–200,000 tokens, or a fixed number of requests, so expect roughly 40–80 answers a day:

| Run | AI calls | Rough time on a free tier |
|---|---|---|
| 1 setup (hybrid) × 100 claims | 100 | 1–3 days |
| 3 setups × 100 claims (the config's default) | 300 | 4–8 days |
| 3 setups × 300 claims | 900 | 2–3 weeks |

For the fastest first result, comment out the `dense` and `bm25` lines under `setups:` in the config, run hybrid first, then uncomment them: hybrid's answers stay cached.

**If it stops with "rate limit" or "daily limit":** that's the free tier's cap. Every finished answer is saved in `.cache/llm/`, so run the same command again later (or tomorrow) and it continues where it stopped. Free-tier limits change often; check your current ones at console.groq.com under **Settings → Limits**.

**5. Grow to all 300 claims:** in `configs/scifact-answer.yaml`, change `max_questions: 100` to `max_questions: null` and rerun. The first 100 answers come from the cache, so only the new 200 claims cost calls. Results from 100 claims are rougher (about ±8 points), so call them "early results" if you post before the full run.

**Other free options:** the config file has commented-out settings for Google Gemini's free tier and for a local model with [Ollama](https://ollama.com) (fully offline, no key). Switch by changing `base_url` and `model`, and `api_key_env` for Gemini.

---

## Part 7: Put a live demo online (free, ~30 minutes)

A free [Hugging Face Space](https://huggingface.co/spaces) runs the demo in `space/`: anyone can try the search comparison and browse the AI's answers, with no install. It makes no AI calls and holds no API key, so it never runs out.

**1. Create a Hugging Face account** at [huggingface.co/join](https://huggingface.co/join) (free). Pick a username you're happy to put on your resume.

**2. Create the Space:** click your profile picture → **New Space**.
- Space name: `ragbench-demo`
- License: MIT
- SDK: **Gradio**
- Hardware: **CPU basic (free)**
- Visibility: Public → **Create Space**

**3. Create an access token:** profile picture → **Settings → Access Tokens → Create new token** → type **Write** → copy it. Like your Groq key, keep it private.

**4. Build and upload** (in your project terminal, with `.venv` active):

```bash
pip install -U huggingface_hub
hf auth login                      # paste the token when asked
python scripts/build_space.py      # embeds the abstracts once and creates space_build/ (1-2 minutes)
hf upload YOUR-USERNAME/ragbench-demo space_build . --repo-type=space
```

(If `hf` isn't found, use `huggingface-cli login` and `huggingface-cli upload` with the same arguments.)

**5. Wait for it to start:** open `https://huggingface.co/spaces/YOUR-USERNAME/ragbench-demo`. The first start installs packages: about 3–5 minutes. Later starts take seconds to a minute. Then try a claim from the list.

**6. Share it:** put the link in your README, resume and LinkedIn. After a new benchmark run, repeat step 4 to update the demo.

---

## Stuck?

| Problem | Fix |
|---|---|
| `python: command not found` | Use `python3`, or reinstall Python with "Add to PATH" ticked |
| `No module named ragbench` | Run commands from inside the `rag-benchmark` folder |
| `No module named yaml` (or similar) | Activate the venv (Part 2, step 3), then `pip install -r requirements.txt` |
| `git push` rejected | Run `git pull origin main --rebase`, then `git push` again |
| `Environment variable GROQ_API_KEY is not set` | Do Part 6, step 3 in the same terminal window you run ragbench from |
| `HTTP 401` from the LLM | The API key is wrong or was deleted: create a new one |
| Space shows "Runtime error" | Open the Space's **Logs** tab, copy the last lines and ask Claude |
| Anything else | Copy the full error message and ask Claude |
