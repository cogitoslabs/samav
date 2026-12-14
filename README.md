# SAMAV — Emotion Regulation Support Agent

Reproducible Python 3.12 research and MLOps workspace for SAMAV Phase 1 (`R1.1`).

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (`>=0.11.25`)
- Python `3.12` (auto-selected via `.python-version`)
- Docker Engine (optional, for container parity verification)

## Quickstart

Create the locked virtual environment and install `samav` in editable mode:

```bash
uv sync --frozen
```

Run the automated quality gate (lint, type-check, and offline tests):

```bash
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
```

Run the Hydra + Pydantic v2 smoke check:

```bash
uv run python scripts/smoke_check.py
uv run python scripts/smoke_check.py experiment=smoke
uv run python scripts/smoke_check.py --dry-run --format json seed=123 experiment=smoke
```

## Container Verification

Use `scripts/docker_verify.py` to automatically resolve `SAMAV_GIT_SHA`, build `docker/Dockerfile.base`, and execute `pytest` and `smoke_check.py` inside the non-root container:

```bash
uv run python scripts/docker_verify.py --dry-run
uv run python scripts/docker_verify.py
```
