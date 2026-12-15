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

## Cloud Storage, DVC & MLflow Control Plane (`P1-S02`)

Verify MLflow tracking locally (SQLite, zero AWS credentials required):

```bash
uv run python scripts/verify_tracking.py --local --format json
```

Provision and manage the `dev` control plane (`t4g.medium` ARM64 + SSE-KMS S3 + DVC) with zero manual ID lookups:

```bash
uv run python scripts/control_plane.py bootstrap --region us-east-1
uv run python scripts/control_plane.py apply --env dev
uv run python scripts/control_plane.py sync-dvc --env dev
uv run python scripts/control_plane.py deploy-stack --env dev
uv run python scripts/control_plane.py tunnel --env dev
```

Stop and start the `dev` control plane overnight so EC2 never idles unnecessarily:

```bash
uv run python scripts/control_plane.py stop --env dev
uv run python scripts/control_plane.py start --env dev
uv run python scripts/control_plane.py status --env dev
```

Underlying AWS CLI equivalents (auto-invoked via `control_plane.py`):

```bash
aws ec2 stop-instances --instance-ids <ec2_instance_id> --region us-east-1
aws ec2 start-instances --instance-ids <ec2_instance_id> --region us-east-1
```

Once the SSM tunnel is active, verify remote MLflow + S3 artifact tracking:

```bash
uv run python scripts/verify_tracking.py --format json
```
