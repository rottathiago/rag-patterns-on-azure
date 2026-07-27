# Convenience wrappers. Every target is a one-liner you could type yourself.
.PHONY: help install db-up db-down setup ingest ask compare eval test lint fmt clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:  ## Install dependencies with uv
	uv sync --all-extras

db-up:  ## Start the local pgvector Postgres container
	docker compose up -d
	@echo "waiting for postgres..."
	@until docker compose exec -T postgres pg_isready -U arag -d northwind >/dev/null 2>&1; do sleep 1; done
	@echo "postgres ready"

db-down:  ## Stop the container (keeps data)
	docker compose down

db-reset:  ## Stop the container and DELETE all data
	docker compose down -v

setup: db-up  ## Start the DB, create the schema, and ingest the corpus
	uv run arag init-db
	uv run arag ingest

ask:  ## Ask one question. Usage: make ask Q="what is the overdraft fee?" P=naive
	uv run arag ask "$(Q)" --pattern $(or $(P),agentic)

compare:  ## Run every pattern against the teaching questions
	uv run arag compare

eval:  ## Run the evaluation harness
	uv run arag eval

test:  ## Run the test suite (no Azure calls required)
	uv run pytest

lint:  ## Lint
	uv run ruff check src patterns tests eval

fmt:  ## Format
	uv run ruff format src patterns tests eval
	uv run ruff check --fix src patterns tests eval

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache .arag_cache
