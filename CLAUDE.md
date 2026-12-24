# Project: semantic_duplication_101

Project memory for Claude Code. Keep this file the single source of truth for how
to work in this repo. It is detailed on purpose: read it once, then work code-first.

## Identity

An educational "101" portfolio project for a data-science audience: a hands-on,
from-scratch tour of code-clone detection in Python, taught around **Slopo**, the
embedding-based duplication finder.

The spine is an **arena**: plant a corpus of Python code with duplicate
relationships that are known by construction, then score three detectors (exact,
token, embedding) plus Slopo against that planted ground truth, broken out by
clone type. Measured, not asserted.

Deliverables: 6 Jupyter notebooks, a `src/` library, a Slopo integration, and a
lightweight Streamlit app. Everything runs on a 2-CPU / 8 GB GitHub Codespace,
CPU-only, no GPU, with a local keyless embedding backend so no code leaves the box.

Part of the Dima806 "101" series (shared uv / Makefile / ruff / ty / pytest house
style). Companion projects: `vector_search_101` (embeddings and nearest-neighbor
search), `tsne_101` (reading an embedding-space projection honestly), `harness_101`
(why autonomous agents accumulate near-duplicate code).

### The teaching arc (notebook order is the argument, do not reorder)

1. The clones your linter misses
2. How Slopo sees it
3. The arena (the showpiece)
4. Similarity is not equivalence
5. In the workflow
6. What to actually do

### The thesis (do not dilute this)

- **Exact and token detectors are what linters and classic clone tools use.** They
  catch Type-1 (exact copies) and Type-2 (renamed) and **miss** Type-3
  (restructured) and Type-4 (semantic "slop").
- **Embeddings represent meaning**, so they recover Type-3 and Type-4, the
  meaning-level clones that agent-generated code produces by the bucketload. They
  also link duplicates that sit far apart in the tree, the copies nobody remembered
  making.
- **But similarity is not equivalence.** High cosine similarity means similar, not
  identical. Every hit is a **review decision** (reuse / consolidate / keep
  separate, with evidence), never an automatic merge. Consolidating look-alikes
  that behave differently ships a bug. The goal is less unnecessary code, not a
  smaller report.

## Key concepts (get these right)

- **Clone taxonomy** (Roy and Cordy):
  - Type-1 exact: identical up to whitespace and comments.
  - Type-2 renamed: same structure, renamed identifiers.
  - Type-3 restructured: reordered statements, extracted or inlined code, a loop
    turned into a comprehension.
  - Type-4 semantic: the same behaviour in genuinely different code (the "slop" an
    agent writes, sharing almost no tokens with the original).
  - Token tools reach Type-1 and Type-2 only, by construction.
- **Why token detectors are blind to Type-3/4:** they match surface form (sequences
  of tokens). The whole point of Type-3/4 clones is that the surface form differs,
  so a clean token report is not a clone-free codebase.
- **Why embeddings work:** a code embedding represents what a function does, not how
  it is spelled, so semantically similar functions land near each other in vector
  space. Same vector-space idea as semantic search (see `vector_search_101`),
  applied to code health.
- **similarity != equivalence:** the central caveat. Look-alike **distractors** are
  planted in the corpus precisely to expose it. They score high on similarity and
  must be kept separate on review.
- **Triage discipline** (what the tool cannot supply): for each hit, inspect the
  implementations and their callers, then record reuse / consolidate / keep-separate
  with evidence. Narrow, justified exceptions go in the ignore file; never whitelist
  the whole report.
- **Slopo workflow:** slopo-pre-commit. Configure the embedding backend, source-dir,
  and exclude. Slopo does **not** follow .gitignore, so scope with `--source-dir` /
  `--exclude`. Gitignore `.slopo/` and `.slopo-check-*/`. Failure conditions:
  unignored duplicates, a failed analysis stage, an unavailable embedding provider.
- **Privacy rule:** API embeddings send your code to a provider. For private repos,
  use a local-only backend. This project is **local-only and keyless by default**:
  no code leaves the box, no scraping, no key, no registration. A remote provider is
  never required.
- **Where Slopo fits in the guardrail stack:** linters and a type checker
  (foundation) + Vulture (dead code) + convention checks (project rules) + Slopo
  (duplication).

## Stack and environment

- Python **3.12+** (required by Slopo and slopo-pre-commit).
- Package manager: **uv**. Never pip (house rule, checked).
- Runtime deps: numpy, pandas, scikit-learn, sentence-transformers (local CPU
  embeddings), slopo, pre-commit, matplotlib, plotly, streamlit, pydantic,
  pydantic-settings, pyyaml.
- Dev deps: pytest, pytest-cov, ruff, ty, vulture, jupyter, ipykernel, nbconvert,
  nbclient.
- All open-source, CPU-only, sized for 2 CPU / 8 GB. No GPU. Embeddings are local
  and keyless.

## Repository layout

```
config/settings.yaml   embedding model + dimensions, thresholds, scan scope, seeds
src/config.py          typed settings (pydantic-settings), loads config/settings.yaml
src/corpus/
  clone_types.py       the four clone types (Type-1 exact / Type-2 renamed /
                       Type-3 restructured / Type-4 semantic "slop")
  generate.py          plant a corpus with KNOWN labeled pairs + look-alike
                       DISTRACTORS; writes to data/
src/detectors/
  exact.py             normalized-source hashing (Type-1)
  token.py             k-gram winnowing fingerprints (the MOSS idea), from scratch
  embedding.py         code embedding + cosine nearest-neighbor (the Slopo mechanism)
  slopo_runner.py      drive the real Slopo tool and parse its report
src/embedding/
  local_backend.py     small local CPU embedding model, keyless; no code leaves the box
src/triage/
  decide.py            reuse / consolidate / keep-separate, WITH EVIDENCE
  ignore.py            slopo.ignore.txt handling (narrow exceptions, never a blanket
                       whitelist of the whole report)
src/evaluation/
  arena.py             precision/recall by clone type vs the planted truth
  comparison.py        detector-vs-detector comparison
src/visualisation.py   figures
app/streamlit_app.py   the app (explorer, arena, embedding space, triage queue)
tools/check_conventions.py   house + project convention checks (see Guardrails)
tools/vulture_whitelist.py   reviewed dead-code false positives (hand-checked)
tests/                 behaviour tests (see Testing and acceptance)
notebooks/01..06       the teaching arc
outputs/figures/       exported figures
data/                  generated corpus (produced by `make corpus`)
```

Import convention: code is imported as `src.<module>` and run with
`python -m src.<module>` from the **repo root**. The project is not installed as a
wheel (`tool.uv.package = false`); the Makefile puts the repo root on `PYTHONPATH`
so `import src...` resolves in notebooks, the app, and tests.

## Commands (use the Makefile, it is the canonical interface)

- `make setup`      first-time setup: install uv if missing, `uv sync --all-extras`,
                    register the Jupyter kernel
- `make sync`       sync dependencies
- `make corpus`     generate the planted-clone corpus to data/
- `make dup`        run the duplication arena (all detectors) on the corpus
- `make lint`       ruff format + ruff check --fix + ty check
- `make deadcode`   Vulture inventory to REVIEW (never auto-delete)
- `make conventions`  house + project convention checks, incl. embeddings-local-only
- `make guardrails` deadcode + conventions
- `make test`       pytest
- `make test-cov`   pytest with coverage
- `make notebooks`  execute all notebooks (240s timeout each)
- `make run`        Streamlit app on :8501
- `make lab`        JupyterLab on :8888
- `make ci`         sync + lint + guardrails + test (the full gate)
- `make dev`        lint + test (fast loop)
- `make clean` / `make reset`   clean caches / full reset (removes .venv)

## Guardrails (mechanical, not prose)

Enforced by `tools/check_conventions.py` via `make conventions`:

- **No em dashes** anywhere (use colons, parentheses, commas, or hyphens). This file
  follows that rule too.
- **uv, never pip.**
- **Notebooks numbered 01 to 06**, in the teaching order above.
- **EMBEDDINGS-LOCAL-ONLY:** no remote embedding endpoint or API key may be
  configured; code must not leave the box. This is the privacy guarantee, and it is
  checked.

Plus:

- `make lint` must pass with zero errors (ruff + ty).
- `make deadcode` is an inventory to review. Add confirmed false positives to
  `tools/vulture_whitelist.py` by hand; never silence the real report.
- `make guardrails` = deadcode + conventions. `make ci` = lint + guardrails + test.

## Testing and acceptance

Tests verify **required behaviour, not implementation details**:

- the planted corpus labels every duplicate pair, and each clone type is valid and
  distinct;
- exact and token detectors catch Type-1/2 and **miss** Type-3/4 (asserted);
- the embedding detector recovers Type-3/4 and matches Slopo qualitatively
  (asserted);
- look-alike distractors are flagged by similarity but kept separate on review
  (asserted);
- the ignore file narrows scope correctly.

**WITHHOLD rule:** if equivalence for a hit cannot be established, HOLD (keep
separate). Do not consolidate. An unverifiable merge is not acceptable.

Reproducibility: seed the corpus and the embeddings; the arena's precision/recall by
clone type, the token-detector collapse on Type-3/4, and the embedding recovery are
all asserted against the planted truth.

## Notebooks

Six notebooks, each **under 4 minutes** on 2 CPU (nbconvert timeout is 240s). Order
is the argument; do not reorder or renumber.

1. `01_the_clones_your_linter_misses.ipynb`   taxonomy and the blind spot
2. `02_how_slopo_sees_it.ipynb`                the embedding idea, meet the real tool
3. `03_the_arena.ipynb`                        the measured comparison (showpiece)
4. `04_similarity_is_not_equivalence.ipynb`    the catch, the triage decision
5. `05_in_the_workflow.ipynb`                  slopo-pre-commit, scoping, privacy, CI
6. `06_what_to_actually_do.ipynb`              the honest framework and the stack

## Streamlit app

Four views: (1) duplication explorer (two functions, their exact/token/embedding
similarity and the verdict); (2) the arena (precision/recall by clone type); (3)
embedding space (2D projection with planted pairs linked, captioned that scores are
computed in full vector space, not read off the projection); (4) triage queue (a
Slopo-style report with reuse / consolidate / keep-separate decisions and an
ignore-file preview).

## Build status (as implemented, keep current)

This records what is built and the concrete numbers, so later work stays consistent.
`make ci` is green: ruff + ty clean, Vulture clean, all convention checks pass, 40
tests pass.

**Detectors and thresholds** (`config/settings.yaml`): exact 1.0, token 0.60,
embedding 0.80. The embedding detector (`src/detectors/embedding.py`) is a
from-scratch AST behavioural-feature embedding, not a trained model by default:
abstract behaviour flags are weighted above structural counts (`WEIGHT_ABSTRACT` 3.0,
`WEIGHT_COUNT` 0.5, counts sqrt-compressed). It deliberately does NOT encode
comparison direction or membership polarity, and that blind spot is exactly what the
planted look-alike distractors exploit (min vs max, count_positives vs
count_negatives, `in` vs `not in`, copy vs reverse, sum vs sum-of-abs). The real
`sentence-transformers` backend (`src/embedding/local_backend.py`) plugs in unchanged
and is used in notebook 02.

**Arena result (seeded, asserted by tests):** 55 units, 100 true pairs (80
cross-tree), 5 traps.

- exact: recall by type {1.0, 0, 0, 0}, overall 0.10, precision 1.00, traps 0/5.
- token: {1.0, 1.0, 0, 0}, overall 0.30, precision 0.59, traps 2/5.
- embedding: {1.0, 1.0, 0.8, 0.6}, overall 0.77, precision 0.39, traps 5/5.

All 5 traps the embedding flags are kept separate on behavioural triage; the 196
embedding hits triage to 78 consolidate / 65 keep-separate / 53 hold.

**Notebooks:** all six are written and execute clean under the 240s budget. Figures
save as PNG to `outputs/figures/` and their data as JSON to `outputs/data/` via
`src.visualisation` (each plot function also closes its figure). Total figures: 10
(the cap is 19). `make notebooks` runs nbconvert with `--inplace`, so committed
notebooks carry their rendered outputs and no `.nbconvert.ipynb` copies are left to
break the numbering check. The convention checker scans notebook SOURCE cells (not
outputs) for em dashes and pip, so keep both out of notebook source.

**README.md** is written for repo visitors: thesis, the arena table, quickstart, the
teaching arc, how it works, privacy, guardrails, and companion links (fetched via
`gh api`): vector_search_101, embeddings_101, tsne_101, harness_101.

## Working style (token rules)

- **Caveman mode: ON.** Code-first, minimal prose in working turns. See
  `.claude/skills/caveman.md`.
- **/compact at notebook boundaries.**
- Prefer small, verifiable changes. Run `make dev` after edits; run `make ci` before
  declaring anything done.
