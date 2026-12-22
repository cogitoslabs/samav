---
title: "SAMAV Design Spec P1-S02: Day-0 Cloud Storage, Data Lineage & Tracking"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S02"
version: "1.1"
status: "Design Updated"
date: 2026-12-15
---

# Design Specification — P1-S02: Day-0 Cloud Storage, Data Lineage & Tracking

## 1. Overview & Design Goals

This document provides the concrete implementation design for **`P1-S02`** (`Day-0 Cloud Storage, Data Lineage & Tracking`), extending the `P1-S01` foundation with modular multi-environment **Terraform** IaC (`dev`, `qa`, `prod`), **DVC** data lineage over **SSE-KMS** encrypted **S3**, a stoppable **`t4g.medium` (ARM64)** **MLflow + PostgreSQL 18.7** control plane accessed exclusively over **AWS SSM**, a strictly typed **MLflow** tracking wrapper (`src/samav/tracking/mlflow_client.py`), and zero-manual-lookup operational CLIs (`scripts/control_plane.py`, `scripts/verify_tracking.py`).

### 1.1 Scope Summary

- **Modular Multi-Environment Terraform (`infra/`):** One-time `infra/bootstrap/` (remote S3 state bucket with native locking + shared read-only raw dataset bucket), reusable `infra/modules/storage/` and `infra/modules/control_plane/`, and isolated `infra/envs/{dev,qa,prod}/` stacks. Only `bootstrap` and `dev` are applied in Phase 1; `qa` and `prod` are CI-validated on every PR.
- **Stoppable Control Plane (`infra/control-plane/`):** `Dockerfile.mlflow` (`python:3.12-slim` multi-arch `arm64`/`amd64` with `mlflow==3.18.1`, `psycopg2-binary`, `boto3`), `docker-compose.yml` (`mlflow` + `postgres:18.7-alpine` bound strictly to `127.0.0.1:5000`), `.env.example`, and `backup_pg.sh` uploading compressed `pg_dump` archives with SSE-KMS to `s3://<bucket>/pg-backups/`.
- **DVC Data Lineage (`.dvc/config`):** `dvc>=3.67.1` and `dvc-s3` in `[dependency-groups] mlops`; tracked `.dvc/config` defines named remotes (`dev` default, `qa`, `prod`) with account-agnostic placeholder URLs (`url = s3://samav-mlops-<env>-placeholder/dvc-cache`) and `sse = aws:kms` so `uv run dvc config --list` passes in CI, while `.dvc/config.local` (gitignored) overrides account-specific bucket/KMS values programmatically via `scripts/control_plane.py sync-dvc`.
- **Unified Tracking Client (`src/samav/tracking/`):** `configs/tracking/mlflow.yaml`, strict Pydantic v2 `TrackingConfig`, `is_git_dirty()` in `samav.utils.provenance`, protocol-isolated `mlflow_run()` context manager and `set_model_alias()` helper supporting offline SQLite/tmp testing without AWS credentials.
- **Cloud-Provider Isolation (`src/samav/cloud/`):** Thin `ControlPlaneCloudPort` protocol in `ports.py` and `AwsControlPlaneAdapter` in `aws_adapter.py` (the sole `src/` module permitted to import `boto3`/`botocore`), enforced by AST boundary tests.
- **Zero-Manual-Lookup Automation (`scripts/`):** `scripts/control_plane.py` (bootstrap, apply, sync-dvc, deploy-stack, start, stop, status, tunnel) and `scripts/verify_tracking.py` (local/remote tracking smoke verification), both idempotent, cross-platform, with `--dry-run` and explicit CLI overrides.
- **CI/CD Extensions (`.github/workflows/ci.yml`):** Adds zero-credential multi-env Terraform formatting/validation and DVC + Docker Compose linting alongside the existing quality gate.

### 1.2 Architectural Decision Table

| ID | Area | Decision | Rationale & Cross-Story Impact |
| :--- | :--- | :--- | :--- |
| **DEC-01** | `SamavConfig` Backward Compatibility | Add `tracking: TrackingConfig \| None = None` to `SamavConfig` while adding `- tracking: mlflow` to `configs/config.yaml`. | Live `configs/config.yaml` always resolves a validated `TrackingConfig` (`cfg.tracking is not None`), while existing `P1-S01` offline YAML fixtures and `validate_config_mapping()` tests remain 100% backward-compatible. |
| **DEC-02** | Dependency Placement (`pyproject.toml`) | Add `mlflow>=3.18.0,<4.0` and `boto3>=1.35.0,<2.0` to `[project.dependencies]`; add `dvc>=3.67.1,<4.0` and `dvc-s3>=3.3.0,<4.0` to `[dependency-groups] mlops`; add `types-boto3[ec2,s3,ssm]>=1.35.0,<2.0` to `[dependency-groups] dev`. | `uv sync --frozen` installs `mlflow`, `boto3`, and `dev` tools (with `ec2`/`s3`/`ssm` service stubs so `mypy --strict` passes on `aws_adapter.py` without `# type: ignore`) so the verbatim quality gate (`uv run ruff check . && uv run mypy && uv run pytest`) passes out of the box without inflating `Dockerfile.base` with `dvc`. DVC CI checks use `uv sync --frozen --group mlops`. |
| **DEC-03** | Cloud SDK Isolation Boundary | Isolate all direct `boto3`/`botocore` imports to `src/samav/cloud/aws_adapter.py` behind `ControlPlaneCloudPort` (`src/samav/cloud/ports.py`). Update `tests/test_boundaries.py` accordingly. | Preserves cloud-provider independence (`design.md` rule) and prevents `boto3` from leaking into `samav.config`, `samav.utils`, `samav.tracking`, `samav.smoke`, or `scripts/`. |
| **DEC-04** | MLflow Strict Typing Without `# type: ignore` | Isolate all `mlflow` SDK calls inside `src/samav/tracking/_mlflow_adapter.py` implementing `TrackingBackend` (`typing.Protocol`), and add `[[tool.mypy.overrides]]` (`ignore_missing_imports = true`) for `mlflow` / `mlflow.*` in `pyproject.toml`. | `tests/test_boundaries.py` forbids `# type: ignore` across `src/`, `scripts/`, and `tests/`. Using a `Protocol` + targeted mypy override keeps `mypy --strict` 100% green and decouples core tracking logic from MLflow SDK internals. |
| **DEC-05** | Account-Agnostic Git & Remote State Backend | Omit hardcoded AWS Account IDs and bucket names from `infra/envs/*/main.tf` `backend "s3"` blocks and `.dvc/config`. Pass `-backend-config` in `scripts/control_plane.py apply` and write account-specific DVC URL/KMS into gitignored `.dvc/config.local`. | Keeps Git 100% portable across AWS accounts, lets `terraform init -backend=false && terraform validate` pass in CI with zero AWS credentials, and enforces the Zero-Manual-Lookup Rule. |
| **DEC-06** | PostgreSQL Password Security | Do **not** store `POSTGRES_PASSWORD` in Git or `terraform.tfstate`. `scripts/control_plane.py deploy-stack` idempotently generates a URL-safe, `$`-free 64-char hex secret (`secrets.token_hex(32)`, 256 bits of entropy) in KMS-encrypted AWS SSM Parameter Store (`/samav/<env>/mlflow/postgres_password`) if absent, and EC2 fetches it via least-privilege IAM `ssm:GetParameter`. | Eliminates plaintext secrets in Terraform state, eliminates manual `.env` editing on EC2, and prevents URI/Docker Compose interpolation breakage from special characters (`/`, `+`, `@`, `:`, `#`, `%`, `$`). |
| **DEC-07** | Custom Multi-Arch `Dockerfile.mlflow` & `--serve-artifacts` | Build `mlflow` from `infra/control-plane/Dockerfile.mlflow` (`python:3.12-slim`, `mlflow==3.18.1`, `psycopg2-binary==2.9.13`, `boto3==1.45.0`) and run with `--serve-artifacts --artifacts-destination s3://${MLOPS_S3_BUCKET}/mlflow-artifacts` + `MLFLOW_S3_UPLOAD_EXTRA_ARGS`. | Guarantees native `arm64` wheels for `t4g.medium`, guarantees PostgreSQL + S3 drivers are present, and ensures all artifact writes use the EC2 Instance Profile with mandatory SSE-KMS headers over the encrypted SSM tunnel. |
| **DEC-08** | PostgreSQL 18 Container Volume Path | Mount the Docker volume at `/var/lib/postgresql` (not `/var/lib/postgresql/data`). | Official `postgres:18` Docker images changed default `PGDATA` to `/var/lib/postgresql/18/docker` and require mounting `/var/lib/postgresql` for versioned persistence. |
| **DEC-09** | AWS Budgets Notification Target | Provision a KMS-encrypted `aws_sns_topic` in `infra/modules/control_plane/` as the default `aws_budgets_budget` notification target, with optional email subscriptions via `var.budget_alert_emails`. | `aws_budgets_budget` rejects empty `subscriber_email_addresses` unless `subscriber_sns_topic_arns` is set. An SNS topic allows zero-email `terraform apply` while supporting email alerts via `tfvars` or CLI override. |
| **DEC-10** | `qa` / `prod` Apply Safety Guard | `scripts/control_plane.py apply` defaults to `--env dev` and requires explicit `--confirm-non-dev` flag before applying `qa` or `prod`. | Enforces `P1-S02` scope boundary (§1.3: never accidentally provision `qa`/`prod` during Phase 1) while keeping the same script ready for Phases 3–4. |

---

## 2. Verified External Contracts & Provenance

All external versions, wheels, container tags, Terraform providers, and GitHub Actions were verified on **`2026-12-15`** against live PyPI JSON metadata, Terraform Registry API, Docker Hub v2 API, GitHub Releases API, and the local workstation toolchain:

| Dependency / Tool | Verified Version (2026-12-15) | Spec Constraint | Verified Contract & Provenance Notes |
| :--- | :--- | :--- | :--- |
| **Terraform** | Local `1.17.0`; upstream `1.17.3` | `>= 1.16.0` | Supports native S3 state locking via `use_lockfile = true` in `backend "s3"` (no DynamoDB lock table needed). |
| **`hashicorp/aws`** | `6.75.0` (Terraform Registry) | `~> 6.0` | Supports `aws_s3_bucket_*`, `aws_kms_key`, `aws_vpc_security_group_egress_rule`, `aws_instance` IMDSv2 `metadata_options`, `aws_budgets_budget`, `aws_ssm_parameter`. |
| **`hashicorp/setup-terraform`** | `v4.0.1` (GitHub Releases) | `@v4` | Used in `.github/workflows/ci.yml` with `terraform_version: "1.17.0"` and `terraform_wrapper: false`. |
| **`mlflow`** | `3.18.1` (PyPI) | `>= 3.18.0,<4.0` | `requires_python: >=3.10`. Verified `requires_dist`: `numpy<3`, `pandas<4`, `pyarrow<27,>=4.0.0`, `sqlalchemy<3,>=1.4.0` — fully compatible with `P1-S01` `pyproject.toml`. Supports Model Registry aliases (`set_registered_model_alias`) and `MlflowClient(tracking_uri=...)`. |
| **`dvc` / `dvc-s3`** | `3.67.1` / `3.3.0` (PyPI) | `>= 3.67.1,<4.0` / `>= 3.3.0,<4.0` | `requires_python: >=3.9`. `dvc 3.67.1` requires `hydra-core>=1.1`, `omegaconf` (compatible with existing `hydra-core>=1.3.8,<1.4` and `omegaconf>=2.3,<2.4`). Supports `sse = aws:kms` and `sse_kms_key_id`. |
| **`boto3` / `types-boto3`** | `1.45.0` / `1.44.23` (PyPI) | `>= 1.35.0,<2.0` (`types-boto3[ec2,s3,ssm]`) | `requires_python: >=3.10`. `types-boto3[ec2,s3,ssm]` provides PEP 561 service stubs for strict mypy checks on `aws_adapter.py`. |
| **`psycopg2-binary`** | `2.9.13` (PyPI) | Pinned in `Dockerfile.mlflow` | Verified `cp312` `manylinux_2_27_aarch64` wheel available for `t4g.medium` (ARM64) — zero C compilation during container build. |
| **`postgres` Docker image** | `postgres:18.7-alpine` (Docker Hub) | `18.7` | Verified multi-arch manifest includes `arm64` and `amd64`. Uses `/var/lib/postgresql` volume mount (PG 18 layout). |
| **AWS CLI** | Local `2.34.58` | Installed on dev host | Used by `scripts/control_plane.py tunnel` (`aws ssm start-session --document-name AWS-StartPortForwardingSession`). Requires AWS Session Manager Plugin for interactive port forwarding. |

> **Build-Time Spike Status:** Two minor runtime verifications are noted for the `build` step once `uv.lock` is updated:
> 1. Confirm `mlflow server --serve-artifacts --artifacts-destination ...`, `--workers 2`, and `--allowed-hosts` (e.g., `--allowed-hosts "127.0.0.1:*,localhost:*"` so custom `--local-port` SSM tunnels are not rejected with HTTP 403 by MLflow 3.x host-header validation) via `uv run mlflow server --help`. **Fallback:** If MLflow 3.18.1 renames `--artifacts-destination`, fall back to `--default-artifact-root s3://${MLOPS_S3_BUCKET}/mlflow-artifacts` with `MLFLOW_S3_UPLOAD_EXTRA_ARGS` propagated on both server and client.
> 2. Confirm whether `mlflow==3.18.1` `MlflowClient` / REST store accepts a per-client timeout option so `_mlflow_adapter.py` applies `http_request_timeout_seconds` without unsafely mutating global `os.environ`.

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

```text
samav/
├── .dvc/
│   ├── .gitignore                         # Ignores /config.local, /tmp, /cache
│   └── config                             # Tracked named remotes: dev (default), qa, prod (sse = aws:kms)
├── .github/
│   └── workflows/
│       └── ci.yml                         # Adds terraform-validate & dvc-and-compose-lint + tracking smoke
├── configs/
│   ├── config.yaml                        # Adds `- tracking: mlflow` to defaults list
│   └── tracking/
│       └── mlflow.yaml                    # Single source of tracking defaults (env-overridable)
├── infra/
│   ├── bootstrap/
│   │   ├── main.tf                        # One-time KMS + tfstate S3 bucket + shared raw S3 bucket
│   │   ├── variables.tf
│   │   └── outputs.tf
│   ├── modules/
│   │   ├── storage/
│   │   │   ├── main.tf                    # Reusable KMS key + SSE-KMS S3 bucket + TLS/KMS policy + lifecycle
│   │   │   ├── variables.tf
│   │   │   └── outputs.tf
│   │   └── control_plane/
│   │       ├── main.tf                    # Reusable IAM, zero-ingress SG, t4g.medium EC2, SNS + Budget
│   │       ├── variables.tf
│   │       └── outputs.tf
│   ├── envs/
│   │   ├── dev/                           # Active in Phase 1 (backend key: envs/dev/terraform.tfstate)
│   │   │   ├── main.tf
│   │   │   ├── variables.tf
│   │   │   ├── outputs.tf
│   │   │   └── terraform.tfvars
│   │   ├── qa/                            # CI-validated now; applied in Phases 3-4
│   │   │   ├── main.tf
│   │   │   ├── variables.tf
│   │   │   ├── outputs.tf
│   │   │   └── terraform.tfvars
│   │   └── prod/                          # CI-validated now; applied in Phase 4 (deletion protection on)
│   │       ├── main.tf
│   │       ├── variables.tf
│   │       ├── outputs.tf
│   │       └── terraform.tfvars
│   └── control-plane/
│       ├── Dockerfile.mlflow              # Non-root python:3.12-slim ARM64/AMD64 MLflow 3.18.1 + psycopg2 + boto3
│       ├── docker-compose.yml             # MLflow (>=3.18.0) + PostgreSQL 18.7-alpine (127.0.0.1:5000 only)
│       ├── .env.example                   # Control-plane env template (zero secrets)
│       └── backup_pg.sh                   # Atomic compressed pg_dump -> SSE-KMS S3 /pg-backups/
├── src/
│   └── samav/
│       ├── errors.py                      # Adds TrackingError, CloudInfraError
│       ├── config/
│       │   ├── __init__.py                # Exports TrackingConfig, SamavEnv, ModelAlias, ENV_DEFAULT_ALIAS
│       │   └── schema.py                  # Adds TrackingConfig + optional SamavConfig.tracking
│       ├── utils/
│       │   ├── __init__.py                # Exports is_git_dirty
│       │   └── provenance.py              # Adds is_git_dirty() alongside get_git_sha() & hash_config()
│       ├── tracking/
│       │   ├── __init__.py                # Public named exports (no direct boto3)
│       │   ├── _mlflow_adapter.py         # Thin MLflow SDK implementation of TrackingBackend Protocol
│       │   └── mlflow_client.py           # Pure RORO request/handle models + mlflow_run() + set_model_alias()
│       └── cloud/
│           ├── __init__.py                # Exports ControlPlaneCloudPort & DTOs (no boto3 import)
│           ├── ports.py                   # Vendor-agnostic Protocol + Pydantic models for EC2/SSM/Terraform
│           └── aws_adapter.py             # Thin boto3 adapter (ONLY src/ file allowed to import boto3)
├── scripts/
│   ├── control_plane.py                   # Zero-manual-lookup CLI: bootstrap, apply, sync-dvc, deploy-stack, start/stop/status, tunnel
│   └── verify_tracking.py                 # End-to-end MLflow + S3 (or --local) smoke verification CLI
├── tests/
│   ├── test_boundaries.py                 # Updated: boto3/botocore restricted strictly to src/samav/cloud/aws_adapter.py; DAG checks for tracking & cloud
│   ├── test_config_schema.py              # Extended: TrackingConfig validation, URI scheme/TLS guard, env parity
│   ├── test_repo_hygiene.py               # Extended: Terraform/DVC/.env ignore patterns + updated .env.example keys
│   ├── test_mlflow_client.py              # Offline unit/integration tests (local SQLite/tmp dir + fake backend)
│   └── test_control_plane.py              # Offline CLI/adapter tests (--dry-run, Terraform output parsing, safety guards)
├── .env.example                           # Adds SAMAV_ENV, SAMAV_MLFLOW_TRACKING_URI, SAMAV_MLFLOW_EXPERIMENT, SAMAV_MODEL_ALIAS, SAMAV_MLFLOW_TIMEOUT_SEC
├── .gitignore                             # Adds *.tfstate, *.tfstate.*, .terraform/, .dvc/config.local, .dvc/tmp/, .dvc/cache/, infra/control-plane/.env
├── .dockerignore                          # Adds infra/, .dvc/cache, .dvc/tmp, *.tfstate, .terraform
├── pyproject.toml                         # Adds mlflow, boto3, mlops group (dvc, dvc-s3), types-boto3, mypy overrides
└── README.md                              # Documents zero-manual-lookup control_plane.py & verify_tracking.py workflows
```

### 3.2 Package Layering & Boundary Enforcement (`tests/test_boundaries.py`)

```text
samav.errors  (leaf: stdlib only)
   ▲
   ├── samav.config.schema  (pydantic + errors; NEVER hydra/omegaconf/mlflow/boto3)
   │      ▲
   │      ├── samav.config.loader  (hydra + omegaconf + schema)
   │      ├── samav.utils.{seed,provenance}  (stdlib/numpy/omegaconf + schema; NEVER hydra/mlflow/boto3)
   │      ├── samav.cloud.ports  (pydantic + errors; NEVER boto3/mlflow/hydra)
   │      │      ▲
   │      │      └── samav.cloud.aws_adapter  (ONLY module permitted to import boto3/botocore)
   │      └── samav.tracking.mlflow_client  (pydantic + omegaconf + schema + provenance; NEVER hydra/boto3)
   │             ▲
   │             └── samav.tracking._mlflow_adapter  (ONLY module permitted to import mlflow)
   │
   └── scripts/{smoke_check,docker_verify,verify_tracking,control_plane}.py  (thin CLI entry points; NEVER direct boto3/mlflow)
```

**Boundary test updates in `tests/test_boundaries.py`:**
1. Replace `test_no_cloud_vendor_sdks_in_p1_s01()` with `test_cloud_vendor_sdks_isolated_to_cloud_adapter()`:
   - Every Python file in `src/`, `scripts/`, and `tests/` EXCEPT `src/samav/cloud/aws_adapter.py` MUST NOT import `boto3`, `botocore`, `s3fs`, `google.cloud`, or `azure` (even `tests/test_control_plane.py` uses fake `ControlPlaneCloudPort` / fake client doubles without importing `boto3`).
2. Add `test_mlflow_sdk_isolated_to_tracking_adapter()`:
   - Strictly ONLY `src/samav/tracking/_mlflow_adapter.py` across all of `src/`, `scripts/`, and `tests/` may import `mlflow`. Offline SQLite integration tests in `tests/test_mlflow_client.py` read back persisted runs strictly through `samav.tracking.get_tracked_run()` (backed by `TrackingBackend.get_run()`), keeping zero direct `mlflow` imports in `tests/`.
3. Extend `test_layer_dag_isolation_ast()` and `test_runtime_import_isolation_subprocesses()` to verify:
   - `samav.config.schema`, `samav.utils.*`, `samav.cloud.ports`, and `samav.tracking.mlflow_client` never load `hydra` or `boto3` at import time.
   - `samav.cloud.__init__` does not eagerly import `aws_adapter` (lazy factory or explicit import in CLI).

---

## 4. Explicit Data & Configuration Contracts

### 4.1 Tracking Configuration (`configs/tracking/mlflow.yaml` & `samav.config.schema`)

**`configs/tracking/mlflow.yaml`** (single source of truth for defaults; zero hardcoded defaults in Python):

```yaml
env: ${oc.env:SAMAV_ENV,dev}
tracking_uri: ${oc.env:SAMAV_MLFLOW_TRACKING_URI,http://127.0.0.1:5000}
experiment_name: ${oc.env:SAMAV_MLFLOW_EXPERIMENT,samav-phase1}
model_registry_alias: ${oc.env:SAMAV_MODEL_ALIAS,candidate}
http_request_timeout_seconds: ${oc.decode:${oc.env:SAMAV_MLFLOW_TIMEOUT_SEC,30}}
default_tags:
  story_id: "P1-S02"
  dataset: "synthetic"
```

**`configs/config.yaml`** adds `- tracking: mlflow` to `defaults:`.

**Strict Pydantic v2 Schema (`src/samav/config/schema.py`):**

| Symbol / Field | Type / Constraint | Validation Rules |
| :--- | :--- | :--- |
| `SamavEnv` | `Literal["dev", "qa", "prod"]` | Exact environment enum. |
| `ModelAlias` | `Literal["candidate", "staging", "champion"]` | MLflow 3.x Model Registry alias stored strictly without leading `@`. `normalize_model_alias(alias: str) -> ModelAlias` accepts an optional single leading `@` for CLI/helper ergonomics (`set_model_alias`). |
| `ENV_DEFAULT_ALIAS` | `Final[dict[SamavEnv, ModelAlias]]` | `{"dev": "candidate", "qa": "staging", "prod": "champion"}`. |
| `MAX_TRACKING_TAGS` | `Final[int] = 32` | Bounds tag dictionary cardinality. |
| `MAX_TAG_VALUE_LENGTH` | `Final[int] = 256` | Bounds individual tag value length. |
| `MAX_TRACKING_TIMEOUT_SECONDS` | `Final[int] = 300` | Upper bound for `http_request_timeout_seconds` (`ge=1, le=300`). |
| `TrackingConfig.env` | `SamavEnv` | Required (`dev`, `qa`, `prod`). |
| `TrackingConfig.tracking_uri` | `str` (`min_length=1, max_length=512`) | Rejects whitespace, null bytes, control chars, and credentials embedded in URL (`user:pass@`). Allowed schemes: `https://`, `sqlite:///`, `file://`, and `http://` **only** when `urlparse(uri).hostname` is in `{"127.0.0.1", "localhost", "::1"}` (note `urlparse("http://[::1]:5000").hostname == "::1"`) — enforcing TLS/SSM tunnel for any remote server. Helpers constructing `sqlite:///` URIs from local `Path`s (e.g., `verify_tracking.py --local` and tests) percent-encode spaces/special characters via `urllib.parse.quote(path.resolve().as_posix(), safe="/:")`. |
| `TrackingConfig.experiment_name` | `str` (`SAFE_IDENTIFIER_PATTERN`) | Safe identifier (`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`). |
| `TrackingConfig.model_registry_alias` | `ModelAlias` | One of `candidate`, `staging`, `champion`. |
| `TrackingConfig.http_request_timeout_seconds` | `int` (`ge=1, le=300`) | Passed into the `TrackingBackend` adapter (`MlflowTrackingBackend(tracking_uri=..., timeout_seconds=...)`) and applied without unsafely mutating global `os.environ` across concurrent runs (via per-client/store timeout configuration verified in the §2 build spike, or a `threading.Lock`-guarded per-call timeout scope if MLflow 3.18.1 only reads the env-backed setting). |
| `TrackingConfig.default_tags` | `dict[str, str]` | Max `32` entries; keys match `SAFE_IDENTIFIER_PATTERN`; values non-blank, `<= 256` chars, no control chars. |

**`.env.example` additions (1-to-1 parity enforced by `test_env_example_parity_with_configs` and `test_repo_hygiene.py`):**
- `SAMAV_ENV=dev`
- `SAMAV_MLFLOW_TRACKING_URI=http://127.0.0.1:5000`
- `SAMAV_MLFLOW_EXPERIMENT=samav-phase1`
- `SAMAV_MODEL_ALIAS=candidate`
- `SAMAV_MLFLOW_TIMEOUT_SEC=30`

### 4.2 Provenance Extension (`src/samav/utils/provenance.py`)

```python
def is_git_dirty(
    repo_path: Path | None = None,
    *,
    timeout_seconds: float = GIT_COMMAND_TIMEOUT_SECONDS,
) -> bool | None:
    """Return True if working tree has uncommitted changes, False if clean, None if unavailable."""
```

- Validates `timeout_seconds` (finite positive `int | float`, non-`bool`), raising `ProvenanceError` otherwise.
- Locates `.git` identically to `get_git_sha()`. Runs `git status --porcelain` with `timeout=timeout_seconds`.
- Returns `True` if `returncode == 0` and `stdout.strip() != ""`, `False` if `returncode == 0` and `stdout.strip() == ""`, and `None` on missing `.git`, missing `git` binary, non-zero exit, or timeout.

### 4.3 Unified Tracking Client (`src/samav/tracking/`)

**Public Models & Signatures (`src/samav/tracking/mlflow_client.py`):**

- `MAX_RUN_PARAMS: Final[int] = 128`
- `MAX_PARAM_VALUE_LENGTH: Final[int] = 500`
- `MAX_ARTIFACT_BYTES: Final[int] = 100 * 1024 * 1024` (100 MiB safety bound per single artifact upload in `mlflow_client.py`)
- `RESERVED_PROVENANCE_TAGS: Final[frozenset[str]] = frozenset({"env", "git_sha", "git_dirty", "config_hash", "phase", "release"})`

```python
class TrackedRunRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    tracking: TrackingConfig | None = None
    run_name: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)
    tags: dict[str, str] = Field(default_factory=dict)
    repo_path: StrictPath | None = None

class TrackedRunSummary(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    run_id: str
    experiment_id: str
    experiment_name: str
    tracking_uri: str
    env: SamavEnv
    git_sha: str
    git_dirty: bool | None
    config_hash: str
    status: Literal["RUNNING", "FINISHED", "FAILED"]

class TrackedRunRecord(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    run_id: str
    experiment_id: str
    status: str
    tags: dict[str, str]
    params: dict[str, str]
    metrics: dict[str, float]
    artifact_paths: tuple[str, ...]
```

**`TrackingBackend` Protocol (`src/samav/tracking/mlflow_client.py`):**

```python
class TrackingBackend(Protocol):
    def get_or_create_experiment(self, experiment_name: str) -> str: ...
    def start_run(
        self,
        experiment_id: str,
        *,
        run_name: str | None,
        tags: Mapping[str, str],
    ) -> str: ...
    def log_params(self, run_id: str, params: Mapping[str, str]) -> None: ...
    def log_metric(self, run_id: str, key: str, value: float, *, step: int | None = None) -> None: ...
    def log_artifact(self, run_id: str, local_path: Path, *, artifact_path: str | None = None) -> None: ...
    def set_terminated(self, run_id: str, status: Literal["FINISHED", "FAILED"]) -> None: ...
    def set_registered_model_alias(self, model_name: str, alias: str, version: str) -> None: ...
    def get_run(self, run_id: str) -> TrackedRunRecord: ...
```

**Context Manager Behavior (`mlflow_run`):**
1. Resolves `effective_tracking = request.tracking or request.config.tracking` (raising `TrackingError` if both are `None`). When `request.tracking` is supplied and differs from `request.config.tracking` (e.g., `verify_tracking.py --local`), canonically derives `effective_config = request.config.model_copy(update={"tracking": effective_tracking})` so `config_hash`, `config/resolved_config.yaml`, and `TrackedRunSummary.tracking_uri` never drift.
2. Validates **both** `effective_tracking.default_tags` and `request.tags` against `RESERVED_PROVENANCE_TAGS` (raising `TrackingError` on any collision).
3. Resolves `git_sha = get_git_sha(request.repo_path)`, `git_dirty = is_git_dirty(request.repo_path)`, and `config_hash = hash_config(effective_config)`.
4. If `git_dirty is True`, emits a `WARNING` log (`"Git working tree is dirty; logged results may not be reproducible"`).
5. Merges tags: `effective_tracking.default_tags` -> `request.tags` -> authoritative provenance tags (`env`, `git_sha`, `git_dirty` as `"true"|"false"|"unknown"`, `config_hash`, `phase`, `release`).
6. Flattens `effective_config.model_dump(mode="json")` into dot-separated scalar parameters (bounded to `MAX_RUN_PARAMS`, truncated/validated against `MAX_PARAM_VALUE_LENGTH`) and logs them.
7. Serializes `effective_config` to canonical YAML via `OmegaConf.to_yaml(effective_config.model_dump(mode="json"), sort_keys=True)` into a `tempfile.TemporaryDirectory()`, uploads it as `config/resolved_config.yaml`, and cleans up the temp directory immediately.
8. Yields `TrackedRunHandle` exposing `summary`, `log_metric()`, `log_metrics()`, `log_param()`, and `log_artifact()`:
   - `log_metric()` rejects `bool`, non-finite (`NaN`/`Inf`) floats, invalid keys, and negative steps (`TrackingError`).
   - `log_artifact()` rejects non-existent files, directories, symlinks escaping expectations, or files exceeding `MAX_ARTIFACT_BYTES` (`TrackingError`).
9. On clean exit, calls `set_terminated(run_id, "FINISHED")`; on any exception, calls `set_terminated(run_id, "FAILED")` (preserving the original exception).

**Read-Back & Model Alias Helpers:**
- `get_tracked_run(tracking_uri: str, run_id: str, *, timeout_seconds: int = 30, backend: TrackingBackend | None = None) -> TrackedRunRecord` delegates to `backend.get_run(run_id)` so callers and offline SQLite tests can inspect logged runs without importing `mlflow`.
- `resolve_alias_for_env(env: SamavEnv) -> ModelAlias` returns `ENV_DEFAULT_ALIAS[env]` (`candidate`, `staging`, `champion`).
- `normalize_model_alias(alias: str) -> ModelAlias` strips at most one leading `@` and validates membership in `ModelAlias` (raising `TrackingError` otherwise).
- `set_model_alias(tracking_uri: str, model_name: str, version: str, alias: str, *, timeout_seconds: int = 30, backend: TrackingBackend | None = None) -> ModelAlias` validates `model_name` (`SAFE_IDENTIFIER_PATTERN`), `version` (positive integer string `^[1-9][0-9]*$`), and `normalized = normalize_model_alias(alias)`, calls `backend.set_registered_model_alias(model_name, normalized, version)`, and returns `normalized`.

### 4.4 Cloud Control Plane Port (`src/samav/cloud/ports.py`)

**Constants & Strict Pydantic v2 DTOs:**
- `SSM_COMMAND_TIMEOUT_SECONDS: Final[int] = 300`
- `SSM_POLL_INTERVAL_SECONDS: Final[float] = 2.0`
- `SSM_MAX_POLL_ATTEMPTS: Final[int] = 150`
- `DEPLOY_STAGING_PREFIX: Final[str] = "control-plane-deploy"`

```python
class InstanceRef(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    instance_id: str = Field(pattern=r"^i-[a-f0-9]{8,17}$")
    region: str = Field(pattern=r"^[a-z]{2}-[a-z]+-[0-9]$")

class InstanceStatus(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    instance_id: str
    region: str
    state: Literal["pending", "running", "stopping", "stopped", "shutting-down", "terminated", "unknown"]

class DeployStagingUpload(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    bucket: str = Field(min_length=3, max_length=63)
    key: str = Field(min_length=1, max_length=512)
    kms_key_arn: str = Field(min_length=20, max_length=256)
    local_path: StrictPath
    region: str = Field(pattern=r"^[a-z]{2}-[a-z]+-[0-9]$")

class SsmCommandRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    instance: InstanceRef
    commands: tuple[str, ...] = Field(min_length=1, max_length=64)
    timeout_seconds: int = Field(default=SSM_COMMAND_TIMEOUT_SECONDS, ge=10, le=SSM_COMMAND_TIMEOUT_SECONDS)

class SsmCommandResult(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    command_id: str
    status: Literal["Success", "Failed", "TimedOut", "Cancelled"]
    exit_code: int
    stdout: str
    stderr: str
```

**`ControlPlaneCloudPort` Protocol:**
```python
class ControlPlaneCloudPort(Protocol):
    def get_instance_status(self, ref: InstanceRef) -> InstanceStatus: ...
    def start_instance(self, ref: InstanceRef) -> InstanceStatus: ...
    def stop_instance(self, ref: InstanceRef) -> InstanceStatus: ...
    def ensure_ssm_secure_string(self, *, region: str, name: str, kms_key_arn: str, value: str) -> bool: ...
    def upload_staging_object(self, upload: DeployStagingUpload) -> str: ...
    def run_ssm_shell_command(self, request: SsmCommandRequest) -> SsmCommandResult: ...
```

- **Mandatory SSE-KMS on Staging Uploads:** `AwsControlPlaneAdapter.upload_staging_object()` MUST pass `ExtraArgs={"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": upload.kms_key_arn}` so uploads under `control-plane-deploy/` satisfy the S3 bucket policy's `Deny` rules.
- **Bounded SSM Polling:** `run_ssm_shell_command()` polls `get_command_invocation` at `SSM_POLL_INTERVAL_SECONDS` up to `SSM_MAX_POLL_ATTEMPTS` (bounded by `request.timeout_seconds`) and raises `CloudInfraError` on timeout or non-zero exit.
- **Stopped-Instance Precondition:** Before executing `deploy-stack` or `tunnel`, `scripts/control_plane.py` calls `get_instance_status(ref)` and fails fast with `CloudInfraError` (exit code `1`, instructing the user to run `scripts/control_plane.py start --env <env>`) if `state != "running"`.

---

## 5. Infrastructure Design (`infra/`)

### 5.1 Terraform Modules & Environments

| Stack / Module | Key Resources | Mandatory Guards & Invariants |
| :--- | :--- | :--- |
| **`infra/bootstrap/`** | `aws_kms_key` (`enable_key_rotation = true`), `aws_s3_bucket` (`samav-tfstate-<acct>-<region>`), `aws_s3_bucket` (`samav-raw-shared-<acct>-<region>`), versioning, SSE-KMS, Public Access Block, TLS+KMS bucket policies | Run once manually via `scripts/control_plane.py bootstrap`. Shared raw bucket prevents $3\times$ public dataset duplication across `dev`/`qa`/`prod`. |
| **`infra/modules/storage/`** | Per-env `aws_kms_key` (with key policy allowing account root + `budgets.amazonaws.com` `kms:GenerateDataKey*` and `kms:Decrypt` scoped by `aws:SourceAccount`) + `aws_kms_alias`, `aws_s3_bucket` (`samav-mlops-<env>-<acct>-<region>`), versioning, SSE-KMS (`bucket_key_enabled = true`), Public Access Block (all 4 `true`), bucket policy (Deny non-TLS, Deny non-`aws:kms`, Deny wrong KMS key), lifecycle (abort multipart 7d, expire noncurrent versions) | `force_destroy = !var.enable_deletion_protection`. All resources tagged `Project = "samav"`, `Environment = var.env`, `ManagedBy = "terraform"`. KMS policy enables AWS Budgets to publish encrypted alerts to the control-plane SNS topic. |
| **`infra/modules/control_plane/`** | `aws_iam_role` + `aws_iam_instance_profile`, `AmazonSSMManagedInstanceCore`, least-privilege inline policy (`dev` S3 R/W, shared raw S3 R/O, env KMS R/W, bootstrap KMS Decrypt, SSM Parameter `/samav/<env>/mlflow/*` GetParameter), zero-ingress `aws_security_group` (explicit egress for HTTPS TCP 443 to `0.0.0.0/0`, DNS UDP 53 & TCP 53 to VPC CIDR / `0.0.0.0/0`, and NTP UDP 123 to `169.254.169.123/32`), optional `vpc_id` / `subnet_id` variables (defaulting to `null` -> default VPC), AL2023 ARM64 AMI SSM lookup, `aws_instance` (`t4g.medium`, IMDSv2 `http_tokens = "required"`, encrypted `gp3` EBS using env KMS key, `disable_api_termination = var.enable_deletion_protection`, idempotent `user_data` installing `docker` + Docker Compose v2 plugin + `/opt/samav/control-plane`), KMS-encrypted `aws_sns_topic` + `aws_sns_topic_policy` (allowing `budgets.amazonaws.com` `sns:Publish` scoped by `aws:SourceAccount`) + `aws_budgets_budget` | Zero public inbound ports (`port 5000` never exposed). DNS + HTTPS egress ensures SSM Agent registration, S3/KMS API calls, AL2023 `dnf`, and Docker image pulls succeed. `dev` budget = `$25/month` (80% actual, 100% forecasted). `prod` sets `enable_deletion_protection = true` (EBS `delete_on_termination = false`, EC2 termination protection on). |
| **`infra/envs/{dev,qa,prod}/`** | Calls `modules/storage` and `modules/control_plane`; configures `backend "s3" { key = "envs/<env>/terraform.tfstate"; encrypt = true; use_lockfile = true }`; declares account-agnostic input variables `shared_raw_bucket_arn`, `bootstrap_kms_key_arn`, `aws_region` (plus optional `vpc_id`, `subnet_id`, `budget_alert_emails`) | Account/bucket omitted from `backend "s3"` and `terraform.tfvars`; `scripts/control_plane.py apply` injects `-backend-config` and `-var shared_raw_bucket_arn=... -var bootstrap_kms_key_arn=... -var aws_region=...` from `infra/bootstrap` outputs. CI runs `terraform init -backend=false && terraform validate` on all 3 envs + `bootstrap`. |

### 5.2 Control Plane Docker Compose & Backup (`infra/control-plane/`)

- **`Dockerfile.mlflow`:** Multi-arch `python:3.12-slim`, non-root user `mlflow` (`uid 10001`), installs pinned `mlflow==3.18.1`, `psycopg2-binary==2.9.13`, `boto3==1.45.0`.
- **`docker-compose.yml`:**
  - `postgres`: `postgres:18.7-alpine`, volume `pgdata:/var/lib/postgresql`, `pg_isready` healthcheck, internal network only (zero host port mapping).
  - `mlflow`: builds `Dockerfile.mlflow`, depends on `postgres` (`service_healthy`), binds strictly `127.0.0.1:${MLFLOW_PORT:-5000}:5000`, sets `MLFLOW_S3_UPLOAD_EXTRA_ARGS='{"ServerSideEncryption":"aws:kms","SSEKMSKeyId":"${KMS_KEY_ARN}"}'`, runs `mlflow server --host 0.0.0.0 --port 5000 --workers 2 --backend-store-uri postgresql+psycopg2://${POSTGRES_USER}:${POSTGRES_PASSWORD}@postgres:5432/${POSTGRES_DB} --serve-artifacts --artifacts-destination s3://${MLOPS_S3_BUCKET}/mlflow-artifacts` (plus `--allowed-hosts "127.0.0.1:*,localhost:*"` if verified in the §2 build spike), Python stdlib `/health` healthcheck.
  - All required variables use `${VAR:?msg}` fail-fast interpolation; CI validates with explicit dummy non-secret env vars.
- **`backup_pg.sh`:**
  - `set -euo pipefail`, `umask 077`, sets deterministic `export PATH="/usr/local/bin:/usr/bin:/bin"`, `cd /opt/samav/control-plane`, sources `.env` (`set -a; source /opt/samav/control-plane/.env; set +a`), and installs a `trap` cleanup of the temp dump file.
  - Runs `docker compose exec -T postgres pg_dump -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" --format=custom --compress=9 > "${TMP_FILE}"`.
  - Verifies `[ -s "${TMP_FILE}" ]` before uploading with `aws s3 cp "${TMP_FILE}" "s3://${MLOPS_S3_BUCKET}/pg-backups/mlflow_${TS}.dump" --sse aws:kms --sse-kms-key-id "${KMS_KEY_ARN}"`.
  - Scheduled via native AL2023 `systemd` units (`samav-pg-backup.service` + `samav-pg-backup.timer` with `OnCalendar=*-*-* 02:00:00 UTC` and `Persistent=true`) installed and enabled idempotently on EC2 by `scripts/control_plane.py deploy-stack`.

---

## 6. Zero-Manual-Lookup Operational CLIs (`scripts/`)

### 6.1 `scripts/control_plane.py`

Cross-platform, idempotent CLI resolving all Terraform outputs, AWS SSM parameters, instance IDs, buckets, and KMS ARNs automatically:

| Subcommand | Auto-Resolved Inputs | Behavior & Idempotency |
| :--- | :--- | :--- |
| `bootstrap` | `--region` (default `us-east-1`) | Runs `terraform init` & `terraform apply` on `infra/bootstrap`. |
| `apply --env <env>` | Reads `infra/bootstrap` outputs (`tfstate_bucket_name`, `shared_raw_bucket_arn`, `bootstrap_kms_key_arn`, `aws_region`) | Runs `terraform init -backend-config=...` and `terraform apply -var shared_raw_bucket_arn=... -var bootstrap_kms_key_arn=... -var aws_region=...` on `infra/envs/<env>`. Blocks `qa`/`prod` unless `--confirm-non-dev` is passed. |
| `sync-dvc --env <env>` | Reads `infra/envs/<env>` outputs (`mlops_bucket_name`, `kms_key_arn`, `aws_region`) | Runs `dvc remote modify --local <env> url s3://<bucket>/dvc-cache` and `sse_kms_key_id <kms_key_arn>`. |
| `start` / `stop` / `status` | Reads `ec2_instance_id`, `aws_region` from Terraform outputs (overridable via `--instance-id`, `--region`) | Calls `ControlPlaneCloudPort` (`AwsControlPlaneAdapter`) to start, stop, or report state of `t4g.medium`. |
| `deploy-stack --env <env>` | Reads `ec2_instance_id`, `mlops_bucket_name`, `kms_key_arn`, `aws_region` | Verifies EC2 is `running` via `get_instance_status()` (fails fast with `CloudInfraError` otherwise). Idempotently ensures `/samav/<env>/mlflow/postgres_password` exists in KMS-encrypted SSM Parameter Store (`secrets.token_hex(32)`), uploads `infra/control-plane/` artifacts via `upload_staging_object()` (mandatory SSE-KMS under `control-plane-deploy/`), ensures Docker & Compose v2 are installed on AL2023, renders `/opt/samav/control-plane/.env` (`0600`) on EC2 by reading SSM Parameter Store locally on the host (secret never passes through local stdout), runs `docker compose up -d --build`, and installs/enables `samav-pg-backup.service` + `samav-pg-backup.timer` (`02:00 UTC`). |
| `tunnel --env <env>` | Reads `ec2_instance_id`, `aws_region` | Verifies EC2 is `running` via `get_instance_status()` (fails fast with `CloudInfraError` otherwise), then invokes `aws ssm start-session --document-name AWS-StartPortForwardingSession` mapping `127.0.0.1:<local_port>` -> `5000` (default `5000`, override `--local-port`). |

- Every subcommand supports `--dry-run` (validates inputs, resolves/prints planned commands without mutating AWS or local files), `--format text|json`, and explicit CLI overrides (`--instance-id`, `--bucket`, `--kms-key-arn`, `--region`).
- Exit codes: `0` success, `2` validation/usage error, `1` operational/cloud error.

### 6.2 `scripts/verify_tracking.py`

- Loads Hydra config via `load_config()`, resolves `TrackingConfig`.
- Flags: `--config-dir`, `--config-name`, `--local` (creates an isolated temp SQLite tracking URI + temp artifact dir for zero-AWS offline verification), `--dry-run`, `--format text|json`, and positional Hydra `overrides`.
- Executes a real `mlflow_run()` logging `smoke_metric=1.0` and a small synthetic text artifact, verifies the returned `TrackedRunSummary` (`run_id`, `env`, `git_sha`, `config_hash`, `status == "FINISHED"`), and prints the result.

---

## 7. Security, Concurrency & Hygiene Controls

- **Zero Secrets in Git / State / Logs:**
  - `.gitignore` blocks `*.tfstate`, `*.tfstate.*`, `.terraform/`, `.dvc/config.local`, `.dvc/tmp/`, `.dvc/cache/`, `infra/control-plane/.env`, `.env`, `.env.*` (with `!.env.example` and `!infra/control-plane/.env.example`).
  - `TrackingConfig` rejects embedded credentials (`user:pass@`) in `tracking_uri` and forbids plaintext `http://` for any non-loopback host.
  - `POSTGRES_PASSWORD` lives exclusively in KMS-encrypted AWS SSM Parameter Store and EC2's `0600` `/opt/samav/control-plane/.env`.
- **Concurrency & Idempotency:**
  - Terraform S3 remote state uses native `use_lockfile = true` per environment state key (`envs/<env>/terraform.tfstate`).
  - `mlflow_client.py` instantiates per-call `MlflowClient(tracking_uri=...)` instead of mutating global `mlflow.set_tracking_uri()`, preventing cross-run URI races.
  - `backup_pg.sh` uses `mktemp` + `trap` cleanup and timestamped UTC filenames (`mlflow_YYYYMMDDTHHMMSSZ.dump`) so concurrent or repeated runs never clobber prior backups.
- **Bounds & Defensive Validation:**
  - Tag count (`<= 32`), tag value length (`<= 256`), param count (`<= 128`), param value length (`<= 500`), HTTP timeout (`1..300 s`), artifact size (`<= 100 MiB`), and metric finiteness (`NaN`/`Inf` rejected) are enforced at every public entry point.

---

## 8. Offline Testing & Verification Plan

### 8.1 Offline Test Suites (Zero Live AWS / Network in CI)

| Test File | Coverage |
| :--- | :--- |
| **`tests/test_mlflow_client.py`** | 1. Real offline MLflow integration test using percent-encoded `sqlite:///<tmp_path>/mlflow.db` and `get_tracked_run()` read-back (zero direct `mlflow` imports; verifies `env`, `git_sha`, `git_dirty`, `config_hash`, `phase`, `release`, `story_id`, `dataset` tags, flattened params, `config/resolved_config.yaml` artifact, metric logging, canonical config override parity, and `FINISHED`/`FAILED` status transitions).<br>2. Dirty-tree warning assertion using an isolated `tmp_path` git repo.<br>3. Model Registry alias (`candidate`, `staging`, `champion`, plus `@`-prefix normalization) test via fake `TrackingBackend` and validation error tests (reserved tag overwrite in `default_tags` and `request.tags`, `NaN`/`Inf` metric, missing/oversized artifact, invalid model version/alias, non-loopback `http://` URI, loopback `http://[::1]:5000` acceptance, embedded credentials in URI).<br>4. `scripts/verify_tracking.py --local --format json` and `--dry-run` CLI tests. |
| **`tests/test_control_plane.py`** | 1. Offline tests for `scripts/control_plane.py` with fake `ControlPlaneCloudPort` and mocked Terraform output JSON fixtures.<br>2. `--dry-run` idempotency across `bootstrap`, `apply`, `sync-dvc`, `start`, `stop`, `status`, `deploy-stack`, `tunnel`.<br>3. Safety guard tests confirming `apply --env prod`/`qa` fail with exit code `2` without `--confirm-non-dev`, and `deploy-stack`/`tunnel` fail fast with exit code `1` when EC2 is not `running`.<br>4. Malformed Terraform output JSON & invalid override rejection tests. |
| **`tests/test_config_schema.py`** | Extended with `TrackingConfig` schema tests, `SAMAV_ENV`/`SAMAV_MLFLOW_*` env override tests, and `test_env_example_parity_with_configs()` covering the 5 new tracking env vars. |
| **`tests/test_boundaries.py`** | Updated to enforce `boto3`/`botocore` isolation strictly to `src/samav/cloud/aws_adapter.py`, `mlflow` isolation strictly to `src/samav/tracking/_mlflow_adapter.py`, DAG isolation, zero `# type: ignore`, and zero `pydantic.v1`. |
| **`tests/test_repo_hygiene.py`** | Extended with Terraform/DVC/control-plane `.gitignore` & `.dockerignore` guards, updated `.env.example` key allowlist, and `infra/control-plane/.env.example` secret-free check (cleanly calling `pytest.skip(...)` when `REPO_ROOT / "infra"` is absent inside `Dockerfile.base` container builds, while always executing on the host in `quality-and-tests`). |

### 8.2 Exact Quality Gate & CI Verification Commands

**Project Quality Gate (copied verbatim from `.sdlc/config.json`):**

```bash
uv run ruff check . && uv run mypy && uv run pytest
```

**Additional Zero-Credential CI Checks (`.github/workflows/ci.yml`):**

```bash
uv run ruff format --check .
uv run python scripts/verify_tracking.py --local --format json
uv run python scripts/control_plane.py status --env dev --dry-run
terraform fmt -check -recursive infra
for dir in infra/bootstrap infra/envs/dev infra/envs/qa infra/envs/prod; do
  terraform -chdir="$dir" init -backend=false -input=false
  terraform -chdir="$dir" validate
done
uv sync --frozen --group mlops
uv run dvc config --list
POSTGRES_DB=mlflow POSTGRES_USER=mlflow POSTGRES_PASSWORD=ci-dummy \
  MLOPS_S3_BUCKET=ci-dummy KMS_KEY_ARN=arn:aws:kms:us-east-1:000000000000:key/ci-dummy \
  AWS_REGION=us-east-1 \
  docker compose -f infra/control-plane/docker-compose.yml config -q
```
