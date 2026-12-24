# Makefile for semantic_duplication_101
# Canonical commands for the repo. Run `make help` for the list.
# Code is imported as `src.<module>` from the repo root, so put the repo root on
# PYTHONPATH for every recipe (notebooks, app, and scripts import `src...`).

export PYTHONPATH := $(CURDIR)

.PHONY: help setup sync lint format check typecheck test test-cov \
        deadcode conventions guardrails corpus dup notebooks run lab clean reset ci dev

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

setup: ## First-time setup
	@command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	uv sync --all-extras
	uv run python -m ipykernel install --user --name semantic-duplication-101
	@echo "\n✅ Ready. Run 'make corpus' then 'make test'."

sync: ## Sync deps
	uv sync --all-extras

lint: format check typecheck ## All linters
format: ## ruff format
	uv run ruff format src/ tests/ app/ tools/
check: ## ruff check
	uv run ruff check --fix src/ tests/ app/ tools/
typecheck: ## ty check
	uv run ty check src/

deadcode: ## Dead-code inventory (review, do not auto-delete)
	uv run vulture src app tools/vulture_whitelist.py --min-confidence 60 --sort-by-size
conventions: ## House + project convention checks (incl. embeddings-local-only)
	uv run python tools/check_conventions.py
guardrails: deadcode conventions ## All mechanical guardrails

test: ## pytest
	uv run pytest
test-cov: ## pytest with coverage
	uv run pytest --cov=src --cov-report=term-missing

corpus: ## Generate the planted-clone corpus to data/
	uv run python -m src.corpus.generate

dup: ## Run the duplication arena (all detectors) on the corpus
	uv run python -m src.evaluation.arena

notebooks: ## Execute all notebooks
	@for nb in notebooks/0*.ipynb; do \
		echo "▶ Executing $$nb ..."; \
		uv run jupyter nbconvert --to notebook --execute --inplace \
			--ExecutePreprocessor.timeout=240 "$$nb" || exit 1; \
	done
	@echo "\n✅ All notebooks executed."

run: ## Streamlit app
	uv run streamlit run app/streamlit_app.py --server.port 8501
lab: ## JupyterLab
	uv run jupyter lab --no-browser --port 8888

clean: ## Clean
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .mypy_cache htmlcov .coverage .pytest_cache .ruff_cache .slopo .slopo-check-*
	@echo "🧹 Cleaned."
reset: clean ## Full reset
	rm -rf .venv

ci: sync lint guardrails test ## CI
dev: lint test ## Fast loop
