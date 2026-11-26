# Convenience targets. Every target is a thin wrapper around a documented command.
.PHONY: install db migrate index api mcp ui worker jobs gc test test-unit test-integration test-ui lint typecheck eval demo

install:            ## install Python and frontend dependencies
	uv sync
	cd frontend && npm ci

db:                 ## start PostgreSQL + pgvector (loopback only)
	docker compose up -d db

migrate:
	uv run groundediq migrate

index:
	uv run groundediq index

api:
	uv run groundediq-api

mcp:
	uv run groundediq-mcp

ui:
	cd frontend && npm run dev

worker:             ## run the indexing worker (INDEX_WORKER_MODE=external)
	uv run groundediq worker

jobs:
	uv run groundediq jobs

gc:                 ## dry run; use `uv run groundediq gc --apply` to delete
	uv run groundediq gc

test-unit:
	uv run pytest tests/unit

test-integration:   ## needs TEST_DATABASE_URL (see .env.example)
	uv run pytest tests/integration

test-ui:
	cd frontend && npm test

test: test-unit test-integration test-ui

lint:
	uv run ruff check . && uv run ruff format --check .

typecheck:
	uv run mypy

eval:
	uv run groundediq eval --modes semantic --with-answers

demo:
	uv run python scripts/demo.py
