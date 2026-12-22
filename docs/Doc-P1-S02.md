# P1-S02: Day-0 Cloud Storage, Data Lineage & Tracking

## Plain-Language Overview

`P1-S02` builds the cloud storage, dataset versioning, and experiment tracking spine on top of the `P1-S01` Python foundation. It defines three isolated AWS environments (`dev`, `qa`, `prod`) in Terraform, stores large datasets and model artifacts in KMS-encrypted Amazon S3 buckets tracked by DVC rather than Git, and runs a private, stoppable MLflow + PostgreSQL tracking server on an AWS Graviton (`t4g.medium`) instance reachable only through an encrypted AWS Systems Manager (SSM) tunnel. In Phase 1 (`R1.1`), only the shared bootstrap buckets and `dev` environment are provisioned, while `qa` and `prod` are validated in CI on every pull request.

### Glossary

| Term / Tool | Plain-Language Meaning |
| :--- | :--- |
| **Terraform (`>= 1.16.0`)** | Infrastructure-as-Code (IaC) tool managing AWS buckets, KMS keys, IAM roles, EC2 instances, and budgets across `infra/bootstrap`, `infra/modules/`, and `infra/envs/{dev,qa,prod}`. Uses native S3 state locking (`use_lockfile = true`). |
| **`hashicorp/aws` (`~> 6.0`)** | Official AWS Terraform provider (pinned to `6.75.0` in `.terraform.lock.hcl` files). |
| **Bootstrap Stack (`infra/bootstrap`)** | One-time shared AWS stack creating the KMS key (`alias/samav-bootstrap`), remote Terraform state bucket (`samav-tfstate-<account_id>-<region>`), and shared read-only raw dataset bucket (`samav-raw-shared-<account_id>-<region>`). |
| **DVC (`>= 3.67.1`, `dvc-s3`)** | Data Version Control tool configured in `.dvc/config` (and account-local `.dvc/config.local`) to store datasets and artifacts in SSE-KMS encrypted S3 outside Git. |
| **MLflow (`>= 3.18.0`)** | Experiment tracking server (`mlflow==3.18.1` in `Dockerfile.mlflow`) and Model Registry using MLflow 3.x aliases (`candidate`, `staging`, `champion`). |
| **PostgreSQL (`18.7-alpine`)** | Relational database container backing MLflow metadata, runs, parameters, and metrics, persisted on `/var/lib/postgresql`. |
| **AWS SSM (Systems Manager)** | Private AWS control channel used for shell deployment (`AWS-RunShellScript`), encrypted secret storage (`SecureString` parameters), and local port forwarding (`AWS-StartPortForwardingSession`) with zero open inbound ports. |
| **SSE-KMS** | Server-Side Encryption using AWS KMS customer-managed keys (`aws:kms`), enforced by S3 bucket policies alongside TLS-only (`aws:SecureTransport`) access. |
| **IMDSv2** | EC2 Instance Metadata Service v2 (`http_tokens = "required"`), preventing unauthenticated metadata SSRF access. |
| **Graviton (`t4g.medium`)** | ARM64 (`aarch64`) EC2 instance family hosting the stoppable `dev` MLflow + PostgreSQL Docker Compose stack. |
| **Control Plane Port (`ControlPlaneCloudPort`)** | Vendor-agnostic Python `Protocol` in `src/samav/cloud/ports.py` isolating all `boto3`/`botocore` calls inside `src/samav/cloud/aws_adapter.py`. |
| **Tracking Backend (`TrackingBackend`)** | Vendor-agnostic Python `Protocol` in `src/samav/tracking/mlflow_client.py` isolating all `mlflow` SDK calls inside `src/samav/tracking/_mlflow_adapter.py`. |

---

## Architecture & Implemented Components

### Package Layering & Boundary Enforcement (`tests/test_boundaries.py`)

`tests/test_boundaries.py` enforces strict import boundaries across `src/`, `scripts/`, and `tests/` via AST and isolated subprocess checks:

1. **Cloud SDK Isolation:** `boto3` and `botocore` may be imported **only** in `src/samav/cloud/aws_adapter.py` (`s3fs`, `google.cloud`, and `azure` are forbidden everywhere). Importing `samav.cloud` or `samav.cloud.ports` never loads `aws_adapter` or `boto3` eagerly.
2. **MLflow SDK Isolation:** `mlflow` may be imported **only** in `src/samav/tracking/_mlflow_adapter.py`. Importing `samav.tracking.mlflow_client` never loads `mlflow`, `hydra`, or `boto3`.
3. **Zero `# type: ignore` & Zero `pydantic.v1`:** Enforced across all Python files; `pyproject.toml` configures `[[tool.mypy.overrides]]` (`ignore_missing_imports = true`) for `mlflow` and `mlflow.*`, and uses `types-boto3[ec2,s3,ssm]` for strict mypy checks on `aws_adapter.py`.
4. **Module Inventory:**
   - `src/samav/errors.py` — Adds `TrackingError` and `CloudInfraError` to `SamavError`.
   - `src/samav/config/schema.py` & `src/samav/config/__init__.py` — Adds `SamavEnv`, `ModelAlias`, `ENV_DEFAULT_ALIAS`, `MAX_TRACKING_TAGS = 32`, `MAX_TAG_VALUE_LENGTH = 256`, `MAX_TRACKING_TIMEOUT_SECONDS = 300`, `TrackingConfig`, and optional `SamavConfig.tracking: TrackingConfig | None = None`.
   - `src/samav/utils/provenance.py` & `src/samav/utils/__init__.py` — Adds `is_git_dirty(repo_path=None, *, timeout_seconds=5.0) -> bool | None`.
   - `src/samav/tracking/mlflow_client.py`, `_mlflow_adapter.py`, `__init__.py` — Exports `TrackedRunRequest`, `TrackedRunSummary`, `TrackedRunRecord`, `TrackedRunHandle`, `TrackingBackend`, `mlflow_run`, `get_tracked_run`, `resolve_alias_for_env`, `normalize_model_alias`, and `set_model_alias`.
   - `src/samav/cloud/ports.py` & `src/samav/cloud/__init__.py` — Export `InstanceRef`, `InstanceStatus`, `InstanceState`, `DeployStagingUpload`, `SsmCommandRequest`, `SsmCommandResult`, `SsmCommandState`, and `ControlPlaneCloudPort` (never importing `aws_adapter` or `boto3`).
   - `src/samav/cloud/aws_adapter.py` — Exports `AwsControlPlaneAdapter` (the sole module in `src/` permitted to import `boto3` and `botocore`).
   - `scripts/control_plane.py` & `scripts/verify_tracking.py` — Zero-manual-lookup operational CLIs.

### Tracking Configuration & Validation Rules

- `configs/config.yaml` adds `- tracking: mlflow` to `defaults:`.
- `configs/tracking/mlflow.yaml` defines all tracking defaults (`env=dev`, `tracking_uri=http://127.0.0.1:5000`, `experiment_name=samav-phase1`, `model_registry_alias=candidate`, `http_request_timeout_seconds=30`, `default_tags={story_id: "P1-S02", dataset: "synthetic"}`).
- **`TrackingConfig` URI guard:** Accepts `https://`, `sqlite:///`, `file://`, and plaintext `http://` **only** when the parsed hostname is in `{"127.0.0.1", "localhost", "::1"}`; rejects whitespace, null bytes, control characters, and embedded `user:pass@` credentials.
- **`mlflow_run()` behavior:**
  - Rejects collisions against `RESERVED_PROVENANCE_TAGS = {"env", "git_sha", "git_dirty", "config_hash", "phase", "release"}` in both `default_tags` and `request.tags`, and caps combined user tags at `32`.
  - Resolves `git_sha`, `git_dirty` (logging a `WARNING` when `True`), and `config_hash`, flattens `effective_config` into up to `MAX_RUN_PARAMS = 128` parameters (truncating values over `MAX_PARAM_VALUE_LENGTH = 500`), and uploads `config/resolved_config.yaml` via a temporary directory.
  - Enforces finite numeric metrics (rejecting `bool`, `NaN`, `Inf`, and negative steps) and regular non-symlink artifact files up to `MAX_ARTIFACT_BYTES = 104_857_600` (`100 MiB`), setting run status to `"FINISHED"` on normal exit or `"FAILED"` on exception.
  - When `tracking_uri` uses `sqlite:///...` (outside `:memory:`), `MlflowTrackingBackend` places artifacts in a sibling `mlartifacts/` directory beside the SQLite file instead of polluting `./mlruns`.

### Infrastructure & Control Plane (`infra/`)

| Stack / Path | Resources & Defaults | Environment Differences |
| :--- | :--- | :--- |
| `infra/bootstrap/` | KMS key (`alias/samav-bootstrap`, 30-day deletion window, annual rotation), `samav-tfstate-<account_id>-<region>`, `samav-raw-shared-<account_id>-<region>` (versioning, SSE-KMS, Public Access Block, TLS + KMS bucket policies) | Shared across all environments; default `aws_region = "us-east-1"`. |
| `infra/modules/storage/` | Per-env KMS key (`alias/samav-<env>`, rotation enabled, allows `budgets.amazonaws.com` for SNS encryption) + `samav-mlops-<env>-<account_id>-<region>` (versioning, SSE-KMS, Public Access Block, TLS + KMS policies, lifecycle: abort multipart after `7` days, expire noncurrent versions after `90` days) | `enable_deletion_protection`: `false` (`dev`/`qa`, `force_destroy = true`, KMS deletion `7` days) vs `true` (`prod`, `force_destroy = false`, KMS deletion `30` days). |
| `infra/modules/control_plane/` | IAM role (`samav-<env>-control-plane-role`) with `AmazonSSMManagedInstanceCore` + least-privilege S3/KMS/SSM parameter (`/samav/<env>/mlflow/*`) inline policy, zero-ingress SG (egress TCP `443`, DNS UDP/TCP `53`, NTP UDP `123` to `169.254.169.123/32`), AL2023 ARM64 `t4g.medium` EC2 (IMDSv2 required, encrypted `gp3` EBS), KMS-encrypted SNS topic (`samav-<env>-budget-alerts`), AWS Budget (80% actual, 100% forecasted) | `dev`: `30` GiB EBS, `$25` USD/mo, `enable_deletion_protection = false`.<br>`qa`: `50` GiB EBS, `$75` USD/mo, `enable_deletion_protection = false`.<br>`prod`: `100` GiB EBS, `$200` USD/mo, `enable_deletion_protection = true` (EC2 termination protection + EBS retained). |
| `infra/control-plane/` | `Dockerfile.mlflow` (`python:3.12-slim`, UID/GID `10001`, `mlflow==3.18.1`, `psycopg2-binary==2.9.13`, `boto3==1.43.117`), `docker-compose.yml` (`postgres:18.7-alpine` + `mlflow` bound to `127.0.0.1:${MLFLOW_PORT:-5000}:5000` with `--workers 2 --allowed-hosts "127.0.0.1:*,localhost:*" --serve-artifacts`), `backup_pg.sh` (runs `pg_dump --format=custom --compress=9` and uploads SSE-KMS dump to `s3://${MLOPS_S3_BUCKET}/pg-backups/mlflow_<UTC>.dump`) | Deployed to `/opt/samav/control-plane` on EC2; `systemd` timer `samav-pg-backup.timer` triggers `samav-pg-backup.service` daily at `02:00:00 UTC`. |

### Environment Variables

The five `P1-S02` tracking variables in root `.env.example` (`SAMAV_ENV`, `SAMAV_MLFLOW_TRACKING_URI`, `SAMAV_MLFLOW_EXPERIMENT`, `SAMAV_MODEL_ALIAS`, `SAMAV_MLFLOW_TIMEOUT_SEC`) are optional overrides alongside the `P1-S01` variables in root `.env.example` (`SAMAV_PROJECT_NAME`, `SAMAV_SEED`, `SAMAV_LOG_LEVEL`, `SAMAV_ROOT_DIR`, `SAMAV_DATA_DIR`, `SAMAV_OUTPUT_DIR`, `SAMAV_GIT_SHA`); none are auto-loaded from `.env`, so export them in your shell when overriding defaults. Container variables (`POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `MLFLOW_PORT`, `MLOPS_S3_BUCKET`, `KMS_KEY_ARN`, `AWS_REGION`) are templated separately in `infra/control-plane/.env.example`.

| Exact Variable Name | Default / Fallback | Scope (Local / Container / CI) | Notes |
| :--- | :--- | :--- | :--- |
| `SAMAV_ENV` | `dev` | Local runs & `quality-and-tests` CI (`configs/tracking/mlflow.yaml`) | Must be `dev`, `qa`, or `prod`. |
| `SAMAV_MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` | Local runs & `quality-and-tests` CI (`configs/tracking/mlflow.yaml`) | Allows `https://`, `sqlite:///`, `file://`, or loopback `http://`. |
| `SAMAV_MLFLOW_EXPERIMENT` | `samav-phase1` | Local runs & `quality-and-tests` CI (`configs/tracking/mlflow.yaml`) | Must match `SAFE_IDENTIFIER_PATTERN`. |
| `SAMAV_MODEL_ALIAS` | `candidate` | Local runs & `quality-and-tests` CI (`configs/tracking/mlflow.yaml`) | Must be `candidate`, `staging`, or `champion`. |
| `SAMAV_MLFLOW_TIMEOUT_SEC` | `30` | Local runs & `quality-and-tests` CI (`configs/tracking/mlflow.yaml`) | Integer in `[1, 300]` decoded via `oc.decode`. |
| `MLFLOW_HTTP_REQUEST_TIMEOUT` | Set transiently to `http_request_timeout_seconds` (`30` default) | Local Python process (`_mlflow_adapter.py` only) | Scoped and restored under `threading.Lock` around `MlflowClient` calls. |
| `POSTGRES_DB` | `mlflow` | EC2 `/opt/samav/control-plane/.env` -> `postgres`, `mlflow`, `backup_pg.sh`; CI `dvc-and-compose-lint` | Required by `docker-compose.yml` (`${POSTGRES_DB:?...}`). |
| `POSTGRES_USER` | `mlflow` | EC2 `/opt/samav/control-plane/.env` -> `postgres`, `mlflow`, `backup_pg.sh`; CI `dvc-and-compose-lint` | Required by `docker-compose.yml`. |
| `POSTGRES_PASSWORD` | Empty in `infra/control-plane/.env.example`; auto-generated `secrets.token_hex(32)` in SSM `/samav/<env>/mlflow/postgres_password` | EC2 `/opt/samav/control-plane/.env` -> `postgres` & `mlflow`; CI `dvc-and-compose-lint` (dummy) | Never committed or printed to local stdout; fetched directly on EC2 by `deploy-stack`. |
| `MLFLOW_PORT` | `5000` | EC2 `/opt/samav/control-plane/.env` -> `mlflow` host port binding | Maps `127.0.0.1:${MLFLOW_PORT:-5000}:5000`. |
| `MLOPS_S3_BUCKET` | Empty in `infra/control-plane/.env.example`; auto-resolved from Terraform `mlops_bucket_name` | EC2 `/opt/samav/control-plane/.env` -> `mlflow` (`--artifacts-destination`) & `backup_pg.sh`; CI `dvc-and-compose-lint` (dummy) | Required by `docker-compose.yml` (`${MLOPS_S3_BUCKET:?...}`). |
| `KMS_KEY_ARN` | Empty in `infra/control-plane/.env.example`; auto-resolved from Terraform `kms_key_arn` | EC2 `/opt/samav/control-plane/.env` -> `mlflow` (`MLFLOW_S3_UPLOAD_EXTRA_ARGS`) & `backup_pg.sh`; CI `dvc-and-compose-lint` (dummy) | Required by `docker-compose.yml`. |
| `AWS_REGION` | `us-east-1` | EC2 `/opt/samav/control-plane/.env` -> `mlflow` & `backup_pg.sh`; CI `dvc-and-compose-lint` | Also forwarded as `AWS_DEFAULT_REGION` inside the `mlflow` container. |
| `AWS_DEFAULT_REGION` | `${AWS_REGION:-us-east-1}` | `mlflow` service in `docker-compose.yml` | Set automatically by `docker-compose.yml` from `AWS_REGION`. |
| `MLFLOW_S3_UPLOAD_EXTRA_ARGS` | `{"ServerSideEncryption":"aws:kms","SSEKMSKeyId":"${KMS_KEY_ARN}"}` | `mlflow` service in `docker-compose.yml` | Enforces SSE-KMS headers on MLflow artifact uploads to S3. |
| `PYTHONUNBUFFERED`, `PYTHONDONTWRITEBYTECODE`, `PIP_NO_CACHE_DIR` | `1` | `mlflow` image (`infra/control-plane/Dockerfile.mlflow`) | Container runtime/build settings. |
| `PATH` | `/usr/local/bin:/usr/bin:/bin` | `backup_pg.sh` & SSM remote deploy commands on EC2 | Ensures `docker` and `aws` CLI resolve deterministically under `systemd`/SSM. |

### CLI Exit Codes & Output Schemas (No Web/Desktop UI in `P1-S02`)

MLflow provides a web UI served at `http://127.0.0.1:5000` over the SSM tunnel (not modified by SAMAV code). SAMAV's own interfaces in `P1-S02` are CLI scripts:

- **`scripts/verify_tracking.py`**:
  - Exit `0`: Validation and tracking verification (or `--dry-run`) succeeded.
  - Exit `2`: CLI parse failure, Pydantic `ValidationError`, or `ConfigValidationError` (`Validation error: ...` on `stderr`).
  - Exit `1`: `TrackingError`, other `SamavError`, or `OSError` (`Operational error: ...` on `stderr`).
  - `--format text` (default) lines: `run_id=...`, `experiment_name=...`, `tracking_uri=...`, `env=...`, `git_sha=...`, `config_hash=...`, `status=DRY_RUN|FINISHED`, `local_mode=true|false`, `dry_run=true|false`.
  - `--format json`: Single-line JSON matching `VerifyTrackingResult`.
- **`scripts/control_plane.py`**:
  - Exit `0`: Operation (or `--dry-run`) succeeded.
  - Exit `2`: CLI parse failure, Pydantic `ValidationError`, invalid override/port/env, or `apply` targeting `qa`/`prod` without `--confirm-non-dev` (`Validation error: ...` on `stderr`).
  - Exit `1`: `CloudInfraError`, missing Terraform outputs, non-`running` EC2 on `deploy-stack`/`tunnel`, or `OSError` (`Operational error: ...` on `stderr`).
  - `--format text` (default) lines: `action=...`, `env=...`, `dry_run=true|false`, sorted `<detail_key>=<value>`, and `command_1=...` for recorded commands.
  - `--format json`: Single-line JSON matching `ControlPlaneActionResult`.

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Parameter | Purpose | Why It Cannot Be Auto-Set | Where to Set / Update It |
| :--- | :--- | :--- | :--- |
| **`uv` (`>= 0.11.25`) & Python `3.12`** | Installs locked `.venv` packages (`mlflow`, `boto3`, and `--group mlops` `dvc`/`dvc-s3`). | Local toolchain binaries must exist before `uv sync --frozen` runs. | Local workstation (`PATH`); installed in CI via `astral-sh/setup-uv@v10`. |
| **Terraform (`>= 1.16.0`)** | Validates, initializes, and applies `infra/bootstrap` and `infra/envs/{dev,qa,prod}`. | External IaC CLI binary managed outside the Python `.venv`. | Local workstation (`PATH`); installed in CI via `hashicorp/setup-terraform@v4` (`1.17.0`). |
| **AWS CLI (`aws`) + AWS Session Manager Plugin + IAM Credentials** | Authenticates `control_plane.py` (`boto3`/Terraform/DVC) and opens interactive `aws ssm start-session` port-forwarding tunnels. | Account credentials and OS-level AWS CLI/SSM plugins cannot be provisioned by repository scripts. | Local AWS CLI profile/environment (`aws configure` or SSO/STS env vars) and Session Manager Plugin on `PATH`. |
| **Docker Engine / Compose v2 (Optional Locally)** | Validates `infra/control-plane/docker-compose.yml` locally (EC2 installs Docker automatically during provisioning/`deploy-stack`). | Local Docker daemon cannot be installed or started by repo scripts. | Local workstation Docker Desktop / Engine (pre-installed in CI `ubuntu-latest`). |
| **Optional `budget_alert_emails` / `vpc_id` / `subnet_id`** | Subscribes email addresses to AWS Budget SNS alerts or targets a custom VPC/subnet instead of the default VPC. | Account networking topology and recipient email addresses are user/org decisions. | `infra/envs/<env>/terraform.tfvars` (only when customizing away from `[]` / default VPC). |
| **Optional Tracking Runtime Overrides (`SAMAV_ENV`, `SAMAV_MLFLOW_TRACKING_URI`, `SAMAV_MLFLOW_EXPERIMENT`, `SAMAV_MODEL_ALIAS`, `SAMAV_MLFLOW_TIMEOUT_SEC`)** | Overrides `configs/tracking/mlflow.yaml` values per shell session. | `.env` is gitignored and not auto-loaded by `samav`. | Export in active shell session (use root `.env.example` as reference) or pass Hydra CLI overrides. |

### 1. Local Setup, Quality Gate & Zero-Credential Checks

Sync dependencies (add `--group mlops` when running DVC commands), run the quality gate, and run the zero-credential tracking and control-plane dry-run checks:

```bash
uv sync --frozen --group mlops
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
uv run python scripts/verify_tracking.py --local --format json
uv run python scripts/control_plane.py status --env dev --dry-run
```

Run the same Terraform and DVC/Compose validation checks that CI runs (requires `terraform` and `docker` locally):

- **Linux / macOS (`bash`/`zsh`):**
  ```bash
  terraform fmt -check -recursive infra
  for dir in infra/bootstrap infra/envs/dev infra/envs/qa infra/envs/prod; do
    terraform -chdir="$dir" init -backend=false -input=false
    terraform -chdir="$dir" validate
  done
  uv run --frozen --group mlops dvc config --list
  POSTGRES_DB=mlflow POSTGRES_USER=mlflow POSTGRES_PASSWORD=ci-dummy \
    MLOPS_S3_BUCKET=ci-dummy KMS_KEY_ARN=arn:aws:kms:us-east-1:000000000000:key/ci-dummy \
    AWS_REGION=us-east-1 \
    docker compose -f infra/control-plane/docker-compose.yml config -q
  ```
- **Windows (PowerShell 5.1):**
  ```powershell
  terraform fmt -check -recursive infra
  foreach ($dir in @("infra/bootstrap", "infra/envs/dev", "infra/envs/qa", "infra/envs/prod")) {
    terraform -chdir="$dir" init -backend=false -input=false
    terraform -chdir="$dir" validate
  }
  uv run --frozen --group mlops dvc config --list
  $env:POSTGRES_DB = "mlflow"; $env:POSTGRES_USER = "mlflow"; $env:POSTGRES_PASSWORD = "ci-dummy"
  $env:MLOPS_S3_BUCKET = "ci-dummy"; $env:KMS_KEY_ARN = "arn:aws:kms:us-east-1:000000000000:key/ci-dummy"; $env:AWS_REGION = "us-east-1"
  docker compose -f infra/control-plane/docker-compose.yml config -q
  ```

To override tracking settings (`SAMAV_ENV`, `SAMAV_MLFLOW_TRACKING_URI`, `SAMAV_MLFLOW_EXPERIMENT`, `SAMAV_MODEL_ALIAS`, `SAMAV_MLFLOW_TIMEOUT_SEC`) in a shell session before running `verify_tracking.py`:

- **Linux / macOS (`bash`/`zsh`):**
  ```bash
  SAMAV_ENV=dev SAMAV_MLFLOW_EXPERIMENT=samav-phase1 uv run python scripts/verify_tracking.py --local --format json
  ```
- **Windows (PowerShell 5.1):**
  ```powershell
  $env:SAMAV_ENV = "dev"; $env:SAMAV_MLFLOW_EXPERIMENT = "samav-phase1"; uv run python scripts/verify_tracking.py --local --format json
  ```

### 2. Automated Cloud Provisioning, DVC Sync & Stack Deployment (`dev`)

`scripts/control_plane.py` resolves all Terraform outputs, bucket names, KMS ARNs, instance IDs, and SSM secrets automatically. Preview any subcommand first with `--dry-run`:

```bash
# 1. One-time bootstrap (remote Terraform state bucket + shared raw bucket)
uv run python scripts/control_plane.py bootstrap --region us-east-1 --dry-run
uv run python scripts/control_plane.py bootstrap --region us-east-1

# 2. Provision dev storage, KMS, IAM, zero-ingress SG, EC2 t4g.medium, and $25/mo budget
uv run python scripts/control_plane.py apply --env dev --dry-run
uv run python scripts/control_plane.py apply --env dev

# 3. Configure gitignored .dvc/config.local from Terraform outputs
uv run python scripts/control_plane.py sync-dvc --env dev

# 4. Deploy MLflow + PostgreSQL 18.7 + nightly backup timer via SSM (EC2 must be running)
uv run python scripts/control_plane.py deploy-stack --env dev
```

*(Note: `apply` blocks `qa` and `prod` unless `--confirm-non-dev` is explicitly passed. Do not provision `qa` or `prod` in Phase 1.)*

### 3. Daily Tunnel, Remote Tracking Verification & Cost Guardrails

Open an encrypted SSM tunnel to MLflow (binds `127.0.0.1:5000` locally; runs in the foreground):

```bash
uv run python scripts/control_plane.py tunnel --env dev
```

In a second terminal, verify end-to-end MLflow + S3 tracking against the tunneled server, and manage EC2 stop/start lifecycle so `dev` never idles overnight:

```bash
uv run python scripts/verify_tracking.py --format json
uv run python scripts/control_plane.py status --env dev
uv run python scripts/control_plane.py stop --env dev
uv run python scripts/control_plane.py start --env dev
```

To verify DVC push/pull round-trip integrity against the `dev` S3 bucket after `sync-dvc`:

```bash
uv run --frozen --group mlops dvc status
uv run --frozen --group mlops dvc push
uv run --frozen --group mlops dvc pull
```

---

## Verification Results

Recorded from `.sdlc/test_results/P1-S02.md`:

- **`uv run ruff format --check .`**: **PASS** (`30 files already formatted`, exit code `0`).
- **`uv run ruff check . && uv run mypy && uv run pytest`**: **PASS** (exit code `0`):
  - `uv run ruff check .`: `All checks passed!`
  - `uv run mypy`: `Success: no issues found in 27 source files` (`strict = true`, `pydantic.mypy`)
  - `uv run pytest`: **107 passed**, **0 failed**, **1 warning** (upstream MLflow `SADeprecationWarning` in `mlflow/store/tracking/sqlalchemy_store.py:357`).
- **`uv run pytest --cov=samav --cov-report=term-missing`**: **97% total** across `src/samav` (`1094` statements, `38` missed; `aws_adapter.py` `100%`, `ports.py` `100%`, `schema.py` `100%`, `_mlflow_adapter.py` `94%`, `mlflow_client.py` `96%`; **107 passed**).
- **Zero-Credential CI & Infra Checks:**
  - `terraform fmt -check -recursive infra`: **PASS** (exit code `0`).
  - `terraform -chdir=<dir> init -backend=false -input=false && terraform -chdir=<dir> validate` across `infra/bootstrap`, `infra/envs/dev`, `infra/envs/qa`, `infra/envs/prod`: **PASS** (`Success! The configuration is valid.` for all 4 stacks, `hashicorp/aws v6.75.0`).
  - `uv run --no-sync dvc config --list`: **PASS** (exit code `0`).
  - `docker compose -f infra/control-plane/docker-compose.yml config -q`: **PASS** (exit code `0`).
  - `uv run python scripts/verify_tracking.py --local --format json`: **PASS** (exit code `0`).
  - `uv run python scripts/control_plane.py status --env dev --dry-run`: **PASS** (exit code `0`).

---

## Files Added / Changed in `P1-S02`

Verified against `git diff --name-status main...HEAD` (excluding `.sdlc/` governance artifacts):

- **Repo Config, Packaging & CI:** `.dockerignore`, `.env.example`, `.gitignore`, `.github/workflows/ci.yml`, `README.md`, `pyproject.toml`, `uv.lock`
- **DVC & Hydra Configs:** `.dvc/.gitignore`, `.dvc/config`, `configs/config.yaml`, `configs/tracking/mlflow.yaml`
- **Terraform IaC (`infra/`):**
  - `infra/bootstrap/{.terraform.lock.hcl,main.tf,outputs.tf,variables.tf}`
  - `infra/modules/storage/{main.tf,outputs.tf,variables.tf}`
  - `infra/modules/control_plane/{main.tf,outputs.tf,variables.tf}`
  - `infra/envs/{dev,qa,prod}/{.terraform.lock.hcl,main.tf,outputs.tf,terraform.tfvars,variables.tf}`
- **Control Plane Container & Backup (`infra/control-plane/`):** `infra/control-plane/.env.example`, `infra/control-plane/Dockerfile.mlflow`, `infra/control-plane/docker-compose.yml`, `infra/control-plane/backup_pg.sh`
- **Source Package (`src/samav/`):** `src/samav/__init__.py`, `src/samav/errors.py`, `src/samav/config/{__init__.py,schema.py}`, `src/samav/utils/{__init__.py,provenance.py}`, `src/samav/tracking/{__init__.py,_mlflow_adapter.py,mlflow_client.py}`, `src/samav/cloud/{__init__.py,aws_adapter.py,ports.py}`
- **CLI Scripts (`scripts/`):** `scripts/control_plane.py`, `scripts/verify_tracking.py`
- **Tests (`tests/`):** `tests/test_boundaries.py`, `tests/test_config_schema.py`, `tests/test_control_plane.py`, `tests/test_mlflow_client.py`, `tests/test_repo_hygiene.py`
- **Specs, Docs & Logs:** `docs/Doc-P1-S02.md` (created in this step), `.specs/current-feature.md`, `.specs/features/FS/FS-P1-S02.md`, `.specs/features/TS/TS-P1-S02.md`, `.guidelines/changes.md`

---

## Limitations & Known Issues

1. **Live AWS Execution Not Run in Offline CI/Verification:** Live `terraform apply`, AWS S3 `dvc push`/`pull`, EC2 `t4g.medium` Docker Compose startup, live SSM `verify_tracking.py`, and `backup_pg.sh` S3 uploads require live AWS credentials and were not executed in the offline test environment; they are verified offline via `terraform validate`, `docker compose config`, fake `ControlPlaneCloudPort` / `boto3` client doubles, and SQLite MLflow integration tests.
2. **Thread-Safety of `MLFLOW_HTTP_REQUEST_TIMEOUT`:** `MlflowTrackingBackend` isolates `MLFLOW_HTTP_REQUEST_TIMEOUT` mutations under a module-level `threading.Lock`, which prevents races across concurrent calls using `MlflowTrackingBackend`, though external callers directly mutating `os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"]` outside the adapter are not coordinated.
3. **Host-Side Prerequisites for SSM Tunneling:** `scripts/control_plane.py tunnel` delegates to `aws ssm start-session`, which requires both the AWS CLI (`aws`) and the AWS Session Manager Plugin to be installed on the operator's host `PATH`.
4. **Deferred Multi-Environment & Phase 1+ Scope:** Provisioning `qa` and `prod` stacks (Phases 3–4), DEAP raw dataset ingestion (`P1-S03`), Spot GPU workers via SkyPilot (`P1-S07`), Prefect retraining DAGs (`R3.3`), and Evidently AI drift monitoring (`R4.2`) are intentionally deferred from `P1-S02`.
