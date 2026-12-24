# semantic_duplication_101

A hands-on, from-scratch tour of **code-clone detection** in Python, built around
[Slopo](https://pypi.org/project/slopo/), the embedding-based duplication finder. We
plant a corpus of Python code whose duplicate relationships are **known by
construction**, then measure what each detector actually catches, broken out by
clone type. No claims, just numbers.

Everything runs CPU-only on a 2-CPU / 8 GB machine, with a **local, keyless**
embedding backend: no API key, no registration, and your code never leaves the box.

## The thesis

- **Exact and token detectors are what linters and classic clone tools use.** They
  catch exact copies (Type-1) and renames (Type-2), and go blind on restructured
  (Type-3) and semantic (Type-4) clones, the "slop" an agent writes that shares
  almost no tokens with the original. A clean token report is *not* a clone-free
  codebase.
- **Embeddings represent meaning,** not spelling, so they recover Type-3 and Type-4
  and link duplicates that sit far apart in the tree, the copies nobody remembered
  making.
- **But similarity is not equivalence.** A high cosine score means *similar*, not
  *identical*. Every hit is a **review decision** (reuse / consolidate /
  keep-separate, with evidence), never an automatic merge. The goal is less
  unnecessary code, not a smaller report.

## The headline result

Three from-scratch detectors scored against the planted truth, by clone type:

![Recall by clone type](outputs/figures/fig_03_arena.png)

| detector | Type-1 | Type-2 | Type-3 | Type-4 | recall | precision | traps caught |
|----------|:------:|:------:|:------:|:------:|:------:|:---------:|:------------:|
| exact (hash)        | 1.00 | 0.00 | 0.00 | 0.00 | 0.10 | **1.00** | 0 / 5 |
| token (winnowing)   | 1.00 | 1.00 | 0.00 | 0.00 | 0.30 | 0.59 | 2 / 5 |
| embedding (cosine)  | 1.00 | 1.00 | **0.80** | **0.60** | **0.77** | 0.39 | 5 / 5 |

The token detector drops to **zero** recall on Type-3 and Type-4. The embedding
detector recovers them, and links the 80 of 100 true pairs that sit in different
packages. It pays for that reach in precision: it flags all 5 planted look-alikes
too. Behavioral triage then keeps **all 5** of them separate, so the look-alikes
never ship as a bad merge.

![Token vs embedding similarity, per pair](outputs/figures/fig_03_token_vs_embedding.png)

## Quickstart

```bash
make setup      # install uv if missing, sync deps, register the Jupyter kernel
make corpus     # plant the known-truth corpus into data/
make dup        # run the arena (all detectors) and print the table
make test       # 40 behaviour tests
make notebooks  # execute the six teaching notebooks (under 4 min each)
make run        # the Streamlit app on :8501
```

`make ci` (sync + lint + guardrails + test) is the full gate; `make dev`
(lint + test) is the fast loop. Code is imported as `src.<module>` and run from the
repo root; the Makefile puts the repo root on `PYTHONPATH`.

## The teaching arc

Six notebooks. **Order is the argument; do not reorder.**

1. [`01_the_clones_your_linter_misses`](notebooks/01_the_clones_your_linter_misses.ipynb) -
   the taxonomy and the blind spot, measured.
2. [`02_how_slopo_sees_it`](notebooks/02_how_slopo_sees_it.ipynb) - the embedding
   idea from scratch, confirmed with a real local model, then the real tool.
3. [`03_the_arena`](notebooks/03_the_arena.ipynb) - the measured comparison (the
   showpiece).
4. [`04_similarity_is_not_equivalence`](notebooks/04_similarity_is_not_equivalence.ipynb) -
   the catch, and the triage decision that handles it.
5. [`05_in_the_workflow`](notebooks/05_in_the_workflow.ipynb) - slopo-pre-commit,
   scoping, the ignore file, privacy, CI.
6. [`06_what_to_actually_do`](notebooks/06_what_to_actually_do.ipynb) - the honest
   framework and the guardrail stack.

Every figure is saved as a PNG under [`outputs/figures/`](outputs/figures), paired
with the numbers behind it as JSON under [`outputs/data/`](outputs/data), so the
inputs travel with the picture.

## How it works

Three detectors, each scoring every pair of functions in `[0, 1]`:

- **exact** ([`src/detectors/exact.py`](src/detectors/exact.py)): a hash of the
  AST-normalized source. Catches Type-1 only.
- **token** ([`src/detectors/token.py`](src/detectors/token.py)): k-gram winnowing
  fingerprints (the MOSS idea) over an identifier-normalized token stream. Catches
  Type-1 and Type-2, by construction blind to the rest.
- **embedding** ([`src/detectors/embedding.py`](src/detectors/embedding.py)): a
  from-scratch code embedding (behavioural AST features) plus cosine
  nearest-neighbor. This is the Slopo mechanism, built by hand so the idea is
  visible. A real local `sentence-transformers` backend
  ([`src/embedding/local_backend.py`](src/embedding/local_backend.py)) plugs in
  unchanged.

The real [Slopo](https://pypi.org/project/slopo/) CLI is driven and parsed in
[`src/detectors/slopo_runner.py`](src/detectors/slopo_runner.py). Triage
([`src/triage/decide.py`](src/triage/decide.py)) settles each hit with behavioural
evidence: it runs both functions on sample inputs and compares outputs. Identical on
every probe is a candidate to consolidate; one difference keeps them separate; if a
function cannot be run, equivalence is unproven and the pair is **held**, never
merged (the WITHHOLD rule).

## The app

`make run` opens four views: a duplication **explorer** (two functions, their three
similarity scores, and the verdict), the **arena** (precision/recall by clone type),
the **embedding space** (a 2D projection with planted pairs linked, captioned that
scores live in full vector space), and a **triage queue** (a Slopo-style report with
decisions and an ignore-file preview).

## Privacy: local-only and keyless

API embeddings send your code to a provider. This project never does: it uses a
local CPU model (`all-MiniLM-L6-v2`), downloaded once to a local cache and run in
process. The rule is enforced mechanically: `make conventions` fails if any remote
embedding endpoint or API key is configured.

## Guardrails

Where duplication detection sits in the stack: linters and a type checker (ruff, ty)
+ Vulture (dead code) + convention checks (project rules, including
embeddings-local-only) + Slopo (duplication, with triage).

![The guardrail stack](outputs/figures/fig_06_stack.png)

- `make lint` - ruff format + ruff check + ty, zero errors.
- `make deadcode` - Vulture inventory to review (never auto-delete).
- `make conventions` - no em dashes, uv (never pip), notebooks 01-06,
  embeddings-local-only.
- `make guardrails` - deadcode + conventions.

## Repository layout

```
config/settings.yaml   model, thresholds, scan scope, seeds (typed in src/config.py)
src/corpus/            the four clone types and the planted-corpus generator
src/detectors/         exact, token, embedding, and the Slopo runner
src/embedding/         the local, keyless CPU backend
src/triage/            reuse / consolidate / keep-separate, with evidence; the ignore file
src/evaluation/        the arena (precision/recall by type) and detector comparison
src/visualisation.py   figures (saved as PNG + JSON)
app/streamlit_app.py   the app
notebooks/01..06       the teaching arc
tools/                 convention checks and the reviewed Vulture whitelist
tests/                 behaviour tests (40)
```

## Stack

Python 3.12+, [uv](https://docs.astral.sh/uv/) (never pip), numpy, pandas,
scikit-learn, sentence-transformers, slopo, pre-commit, matplotlib, plotly,
streamlit, pydantic. Dev: pytest, ruff, ty, vulture, jupyter.

## Companion projects

Part of the Dima806 "101" series (shared uv / Makefile / ruff / ty / pytest house
style). Descriptions are from each repo:

- [**vector_search_101**](https://github.com/Dima806/vector_search_101) - a hands-on
  introduction to approximate nearest-neighbor search, the engine inside every vector
  database, built from scratch on CPU. (The same vector-space mechanism this project
  applies to code health.)
- [**embeddings_101**](https://github.com/Dima806/embeddings_101) - a hands-on
  introduction to the representation underneath every modern language, search, and
  recommendation system, from word co-occurrences up to a trained-from-scratch
  word2vec and a modern sentence encoder, all on CPU.
- [**tsne_101**](https://github.com/Dima806/tsne_101) - a from-scratch build of the
  most beautiful and most misread plot in data science, the t-SNE embedding. (How to
  read an embedding-space projection honestly, the caveat behind notebook 03.)
- [**harness_101**](https://github.com/Dima806/harness_101) - a hands-on arena that
  builds an agent harness from scratch, the loop and plumbing that turn a language
  model into something that completes tasks. (Where the near-duplicate "slop" this
  project detects comes from.)
