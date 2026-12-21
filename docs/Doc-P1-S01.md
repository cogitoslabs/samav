# P1-S01: Repository & Reproducible Environment

## Plain-Language Overview

`P1-S01` establishes the Day-0 engineering foundation for **SAMAV** (Emotion Regulation Support Agent). It gives contributors and Continuous Integration (CI) runners a single, reproducible Python 3.12 workspace where dependencies are locked, YAML configurations are strictly validated before any experiment runs, random number generators are seeded consistently, raw biosignal data and secrets are blocked from Git and Docker images, and every pull request is checked automatically.

### Glossary

| Term / Tool | Plain-Language Meaning |
| :--- | :--- |
| **`uv`** | Fast Python package and environment manager used to pin Python `3.12` and freeze exact package versions in `uv.lock`. |
| **Hydra** | Configuration framework (`hydra-core`) that composes modular YAML files under `configs/` and applies command-line `key=value` overrides. |
| **OmegaConf** | Underlying YAML/object configuration library used by Hydra; resolves `${oc.env:...}` and `${oc.decode:...}` variable interpolations. |
| **Pydantic v2** | Strict runtime schema validation library (`pydantic >= 2.14`) enforcing exact types, bounds, and forbidden extra keys on `SamavConfig` (with `pydantic.v1` strictly banned). |
| **StrictPath / `BeforeValidator`** | Custom Pydantic type (`StrictPath`) that validates filesystem paths from `str` or `Path` while rejecting booleans, numbers, whitespace-only strings, null bytes (`\x00`), and ASCII control characters. |
| **RORO** | "Receive an Object, Return an Object" — architectural pattern used by `load_config`, `run_smoke_check`, and `run_docker_verify`, taking a frozen Pydantic request model and returning a frozen Pydantic result model. |
| **Ruff** | Fast Python linter and code formatter enforcing style, modern Python 3.12 idioms, and security checks. |
| **Mypy** | Static type checker configured in `strict = true` mode with the `pydantic.mypy` plugin. |
| **Hatchling** | PEP 517 build backend packaging `src/samav` from the `src/` layout. |
| **PEP 561 (`py.typed`)** | Marker file (`src/samav/py.typed`) advertising that `samav` ships inline type annotations for downstream type checkers. |
| **`PYTHONHASHSEED`** | CPython environment variable controlling hash randomization for child processes spawned after `set_global_seed()` runs. |
| **Git SHA / SHA-256** | 40-character hexadecimal Git commit identifier (`get_git_sha()`) and 64-character canonical configuration digest (`hash_config()`). |
| **Docker (`python:3.12-slim`)** | Lightweight Debian-based Python 3.12 container image (`docker/Dockerfile.base`) running as non-root user `samav` (`UID 10001`, `GID 10001`). |

---

## Architecture & Implemented Components

### Package Layering (Enforced by AST & Subprocess Tests)

`tests/test_boundaries.py` enforces an acyclic dependency DAG across `src/`, `scripts/`, and `tests/`, bans `pydantic.v1`, bans `# type: ignore` comments, bans deferred cloud SDKs (`boto3`, `botocore`, `s3fs`, `google.cloud`, `azure`), and verifies via isolated subprocesses that importing `samav`, `samav.config.schema`, or `samav.utils.*` never loads `hydra` transitively (`samav.config.schema` also keeps `omegaconf` out of `sys.modules`):

1. `src/samav/errors.py` — Custom exception hierarchy (`SamavError`, `ConfigValidationError`, `SeedValidationError`, `ProvenanceError`) depending only on Python stdlib.
2. `src/samav/config/schema.py` & `src/samav/config/__init__.py` — Domain constants (`SCHEMA_VERSION = "1.0"`, `MIN_SEED = 0`, `MAX_SEED = 4_294_967_295`, `MAX_CONFIG_YAML_BYTES = 1_048_576`, `MAX_CONFIG_FILES = 64`, `MAX_CONFIG_DEPTH = 16`, `MAX_CLI_OVERRIDES = 64`, `MAX_OVERRIDE_LENGTH = 1_024`, `SAFE_IDENTIFIER_PATTERN`), `StrictPath`, `LogLevel`, `PathsConfig`, `ExperimentConfig`, and `SamavConfig` (all `ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)`).
3. `src/samav/utils/seed.py` & `src/samav/utils/provenance.py` — `set_global_seed()`, `create_numpy_rng()`, `SeedReport`, `get_git_sha()`, and `hash_config()`.
4. `src/samav/config/loader.py` — `ConfigLoadRequest`, `validate_config_mapping()`, and `load_config()` using Hydra `initialize_config_dir` + `compose` (`version_base="1.3"`) with `GlobalHydra.instance().clear()` in a `try`/`finally` block (avoiding `@hydra.main` side-effect `outputs/` directories).
5. `src/samav/smoke.py` — `SmokeCheckRequest`, `SmokeCheckResult`, `run_smoke_check()`, and `format_smoke_result()`.
6. `scripts/smoke_check.py` & `scripts/docker_verify.py` — Thin CLI entry points (`scripts/docker_verify.py` defines `DockerVerifyError`, `DockerVerifyRequest`, `DockerVerifyResult`, `validate_docker_request()`, `build_docker_commands()`, `run_docker_verify()`, `format_docker_result()`, and `main()`).

### Configuration & Bounds Summary

Runtime defaults live exclusively in `configs/` (Pydantic models define no field defaults on `SamavConfig`):

- `configs/config.yaml`: composes `paths: local`, `experiment: smoke`, and `_self_`; sets `schema_version: "1.0"`, `project_name`, `seed`, and `log_level`.
- `configs/paths/local.yaml`: sets `root_dir`, `data_dir`, and `output_dir`.
- `configs/experiment/smoke.yaml`: sets `name: "smoke"`, `phase: "phase1"`, `release: "R1.1"`, `description: "Minimal Day-0 smoke verification experiment"`, and `dry_run_check: true`.

Pre-load and runtime guardrails:
- Config directory scan allows at most `64` `.yaml`/`.yml` files, each between `1` and `1_048_576` bytes (`1 MiB`).
- CLI overrides allow at most `64` items, each `<= 1_024` characters, with no empty strings, null bytes, `\n`/`\r`, leading `-`, `${` interpolations, or `hydra` / `hydra.*` / `hydra/` targets.
- `hash_config()` validates `SamavConfig`, `DictConfig`, or `Mapping[str, object]` into `SamavConfig`, rejects nesting depth `> 16`, non-`str` keys, non-finite floats (`NaN`/`Inf`), and non-JSON types, normalizes `PurePath` via `.as_posix()`, and hashes UTF-8 JSON with `sort_keys=True`.
- `get_git_sha()` validates `timeout_seconds` (finite positive float, default `5.0`), checks `SAMAV_GIT_SHA` then `GITHUB_SHA` against `^[0-9a-fA-F]{7,40}$` (raising `ProvenanceError` if malformed), then runs `git rev-parse HEAD` rooted at the `samav` repo (or `repo_path`) without falling back to unrelated `cwd` repositories, returning `"unknown"` if `.git`, `git`, or a timeout prevents resolution.

### Environment Variables

All `SAMAV_*` variables are optional overrides documented in `.env.example` (parity-tested against `configs/**/*.yaml` plus `SAMAV_GIT_SHA` by `tests/test_config_schema.py`). Note that `samav` does **not** auto-load `.env` files; variables must be exported in the process environment when overriding defaults.

| Exact Variable Name | Default / Fallback | Scope (Local / Container / CI) | Notes |
| :--- | :--- | :--- | :--- |
| `SAMAV_PROJECT_NAME` | `samav` | Local runs, `quality-and-tests` CI job, and manual `docker run -e` | Identifier matching `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`. |
| `SAMAV_SEED` | `42` | Local runs, `quality-and-tests` CI job, and manual `docker run -e` | Base-10 integer in `[0, 4294967295]` decoded via OmegaConf `oc.decode`. |
| `SAMAV_LOG_LEVEL` | `INFO` | Local runs, `quality-and-tests` CI job, and manual `docker run -e` | Exact uppercase literal: `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. |
| `SAMAV_ROOT_DIR` | `.` | Local runs, `quality-and-tests` CI job, and manual `docker run -e` | Non-empty filesystem path (no `\x00` or control chars). |
| `SAMAV_DATA_DIR` | `${paths.root_dir}/data` (`./data` in `.env.example`) | Local runs, `quality-and-tests` CI job, and manual `docker run -e` | Non-empty filesystem path. |
| `SAMAV_OUTPUT_DIR` | `${paths.root_dir}/outputs` (`./outputs` in `.env.example`) | Local runs, `quality-and-tests` CI job, and manual `docker run -e` | Non-empty filesystem path. |
| `SAMAV_GIT_SHA` | Empty in `.env.example`; falls back to `GITHUB_SHA` -> `git rev-parse HEAD` -> `"unknown"` | Local runs, `docker/Dockerfile.base` (`ARG SAMAV_GIT_SHA=""` -> `ENV SAMAV_GIT_SHA`), and `scripts/docker_verify.py` (`--build-arg` when valid hex SHA) | Must match `^[0-9a-fA-F]{7,40}$` if set to a non-empty value; otherwise raises `ProvenanceError`. |
| `GITHUB_SHA` | Unset locally; provided by GitHub Actions | Local runs (if set), `quality-and-tests`, and `container-check` CI jobs (`docker_verify.py` reads it via `get_git_sha()` and forwards as `SAMAV_GIT_SHA`) | Checked after `SAMAV_GIT_SHA`; must match `^[0-9a-fA-F]{7,40}$` if non-empty. |
| `PYTHONHASHSEED` | Set at runtime to `str(config.seed)` (`42` default) when `set_global_seed()` runs | Local runs and in-container Python execution (`smoke_check.py` without `--dry-run`) | Not set in `docker/Dockerfile.base`; affects child subprocesses spawned after `set_global_seed()`. |
| `PYTHONUNBUFFERED` | `1` | Container only (`docker/Dockerfile.base`) | Unbuffered stdout/stderr in container. |
| `PYTHONDONTWRITEBYTECODE` | `1` | Container only (`docker/Dockerfile.base`) | Disables `.pyc` writes in container. |
| `UV_COMPILE_BYTECODE` | `1` | Container build only (`docker/Dockerfile.base`) | Pre-compiles bytecode during `uv sync`. |
| `UV_LINK_MODE` | `copy` | Container build only (`docker/Dockerfile.base`) | Avoids hardlink warnings across container filesystem layers. |
| `PATH` | `/app/.venv/bin:${PATH}` | Container only (`docker/Dockerfile.base`) | Activates `/app/.venv` binaries (`python`, `pytest`) directly. |
| `HOME` | `/home/samav` | Container only (`docker/Dockerfile.base`) | Home directory for non-root user `10001:10001`. |

*(Note: `scripts/docker_verify.py` invokes `docker run --rm <image_tag> ...` without `-e` passthrough for `SAMAV_PROJECT_NAME`, `SAMAV_SEED`, `SAMAV_LOG_LEVEL`, `SAMAV_ROOT_DIR`, `SAMAV_DATA_DIR`, or `SAMAV_OUTPUT_DIR`; container verification uses the defaults from `configs/`.)*

### CLI Exit Codes, Output Schemas & UI

`P1-S01` provides CLI tools only (no web or desktop UI components).

- **`scripts/smoke_check.py`**:
  - Exit `0`: Validation and smoke check succeeded.
  - Exit `2`: CLI parse failure, Pydantic `ValidationError`, `ConfigValidationError`, or `SeedValidationError` (prints `Validation error: ...` to `stderr`).
  - Exit `1`: `ProvenanceError` or other `SamavError` / `OSError` (prints `Operational error: ...` to `stderr`).
  - `--format text` (default) stdout lines: `project_name=...`, `experiment_name=...`, `seed=...`, `config_hash=...`, `git_sha=...`, `dry_run=true|false`.
  - `--format json` stdout: single-line JSON matching `SmokeCheckResult`.
- **`scripts/docker_verify.py`**:
  - Exit `0`: Validation and Docker build/run checks (or `--dry-run`) succeeded.
  - Exit `2`: CLI parse failure, Pydantic `ValidationError`, or `ConfigValidationError` (prints `Validation error: ...` to `stderr`).
  - Exit `1`: `DockerVerifyError`, `ProvenanceError`, other `SamavError`, or `OSError` (prints `Docker verification error: ...` to `stderr`).
  - `--format text` (default) stdout lines: `image_tag=...`, `git_sha=...`, `dry_run=true|false`, `command_1=...`, `command_2=...`, `command_3=...`.
  - `--format json` stdout: single-line JSON matching `DockerVerifyResult`.

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Parameter | Purpose | Why It Cannot Be Auto-Set | Where to Set / Update It |
| :--- | :--- | :--- | :--- |
| **`uv` (`>=0.11.25`) & Python `3.12`** | Creates and runs the locked `.venv` specified by `.python-version` and `pyproject.toml`. | Host-level toolchain prerequisites must exist before `uv sync --frozen` can run. | Install `uv` on the local workstation (already installed in `.github/workflows/ci.yml` via `astral-sh/setup-uv@v10` and in `docker/Dockerfile.base` via `ghcr.io/astral-sh/uv:0.13.15`). |
| **Docker Engine / Daemon** | Builds `docker/Dockerfile.base` and executes `docker run` container checks. | System daemon/service that scripts cannot install or start automatically if absent or stopped. | Local host Docker Desktop / Docker Engine service (pre-installed on GitHub Actions `ubuntu-latest` for `container-check`). |
| **Optional `SAMAV_*` Overrides (`SAMAV_PROJECT_NAME`, `SAMAV_SEED`, `SAMAV_LOG_LEVEL`, `SAMAV_ROOT_DIR`, `SAMAV_DATA_DIR`, `SAMAV_OUTPUT_DIR`, `SAMAV_GIT_SHA`)** | Overrides default values from `configs/config.yaml` and `configs/paths/local.yaml` without editing tracked YAML files. | Custom per-machine paths, experiment seeds, or manual SHA overrides depend on local environment intent, and `.env` is intentionally gitignored and not auto-loaded. | Export in your active shell session for local runs (copy `.env.example` as a reference), or pass `-e VAR=VALUE` to manual `docker run` calls. |

### 1. Local Environment Setup & Quality Gate

Sync the locked Python 3.12 environment, verify formatting, and run the automated quality gate (`ruff`, `mypy`, and `pytest`):

```bash
uv sync --frozen
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
```

Optional coverage run (disabled by default in `pyproject.toml` so container runs do not emit `.coverage`):

```bash
uv run pytest -v --cov=samav --cov=scripts --cov-report=term-missing
```

### 2. Running the Smoke Check CLI

`scripts/smoke_check.py` resolves `configs/` relative to its own file path (independent of current working directory), validates inputs before `--dry-run` branching, and supports text or JSON output:

```bash
# Default smoke run (uses configs/config.yaml with paths=local, experiment=smoke)
uv run python scripts/smoke_check.py

# Explicit Hydra experiment override
uv run python scripts/smoke_check.py experiment=smoke

# Non-mutating dry-run with JSON output and seed override
uv run python scripts/smoke_check.py --dry-run --format json seed=123 experiment=smoke
```

To override `SAMAV_*` values from your shell before running:

- **Linux / macOS (`bash`/`zsh`):**
  ```bash
  SAMAV_SEED=123 SAMAV_LOG_LEVEL=DEBUG uv run python scripts/smoke_check.py
  ```
- **Windows (PowerShell 5.1):**
  ```powershell
  $env:SAMAV_SEED = "123"; $env:SAMAV_LOG_LEVEL = "DEBUG"; uv run python scripts/smoke_check.py
  ```

### 3. Automated Container Build & Parity Verification

Use `scripts/docker_verify.py` instead of manually looking up and substituting `git rev-parse HEAD` into `docker build --build-arg`. It auto-resolves `--dockerfile` (`docker/Dockerfile.base`), `--context-dir` (repository root), and `--git-sha` via `get_git_sha()`, then runs `docker build` (unless `--skip-build`), `docker run --rm samav-base pytest`, and `docker run --rm samav-base python scripts/smoke_check.py experiment=smoke`:

```bash
# Preview resolved git_sha and exact docker commands without invoking Docker
uv run python scripts/docker_verify.py --dry-run

# JSON dry-run preview
uv run python scripts/docker_verify.py --dry-run --format json

# Build samav-base and run in-container pytest + smoke_check.py
uv run python scripts/docker_verify.py

# Re-run container checks against an already-built image tag
uv run python scripts/docker_verify.py --skip-build --image-tag samav-base
```

When running the built container directly outside `docker_verify.py`:

```bash
docker run --rm samav-base
docker run --rm samav-base pytest
```

### 4. CI Pipeline (`.github/workflows/ci.yml`)

Triggered on `push` to `main` and every `pull_request` (with `permissions: contents: read` and PR concurrency cancellation):

- **`quality-and-tests`** (`ubuntu-latest`, `timeout-minutes: 10`): runs `uv sync --frozen`, `uv run ruff format --check .`, `uv run ruff check . && uv run mypy && uv run pytest`, and all three `scripts/smoke_check.py` invocations.
- **`container-check`** (`ubuntu-latest`, `timeout-minutes: 15`): runs `uv sync --frozen` and `uv run python scripts/docker_verify.py`.

---

## Verification Results

Recorded from `.sdlc/test_results/P1-S01.md`:

- `uv sync --frozen`: **PASS** (`Checked 29 packages`, exit code `0`).
- `uv run ruff format --check .`: **PASS** (`19 files already formatted`, exit code `0`).
- `uv run ruff check . && uv run mypy && uv run pytest`: **PASS** (exit code `0`):
  - `uv run ruff check .`: `All checks passed!`
  - `uv run mypy`: `Success: no issues found in 17 source files` (`strict = true`, `pydantic.mypy`)
  - `uv run pytest`: **73 passed**, **0 failed**, **0 warnings** across `tests/test_boundaries.py`, `tests/test_config_schema.py`, `tests/test_seed.py`, `tests/test_smoke_check.py`, `tests/test_docker_verify.py`, and `tests/test_repo_hygiene.py`.
- `uv run pytest -v --cov=samav --cov=scripts --cov-report=term-missing`: **97% total** (`547` statements, `18` missed across `src/samav` and `scripts`, `73 passed`).
- `uv run python scripts/smoke_check.py`, `uv run python scripts/smoke_check.py experiment=smoke`, `uv run python scripts/smoke_check.py --dry-run --format json experiment=smoke`: **PASS** (exit code `0`).
- `uv run python scripts/docker_verify.py --dry-run`: **PASS** (exit code `0`).

---

## Files Added / Changed in `P1-S01`

Verified against `git diff --name-status main..HEAD` (excluding `.sdlc/` governance artifacts):

- **Packaging, Tooling & Repo Hygiene:** `.dockerignore`, `.env.example`, `.gitignore`, `.python-version`, `README.md`, `pyproject.toml`, `uv.lock`, `data/.gitkeep`
- **CI & Container:** `.github/workflows/ci.yml`, `docker/Dockerfile.base`
- **Hydra Configs:** `configs/config.yaml`, `configs/paths/local.yaml`, `configs/experiment/smoke.yaml`
- **Source Package (`src/samav/`):** `src/samav/__init__.py`, `src/samav/py.typed`, `src/samav/errors.py`, `src/samav/smoke.py`, `src/samav/config/__init__.py`, `src/samav/config/schema.py`, `src/samav/config/loader.py`, `src/samav/utils/__init__.py`, `src/samav/utils/seed.py`, `src/samav/utils/provenance.py`
- **CLI Scripts (`scripts/`):** `scripts/smoke_check.py`, `scripts/docker_verify.py`
- **Tests & Fixtures (`tests/`):** `tests/test_boundaries.py`, `tests/test_config_schema.py`, `tests/test_seed.py`, `tests/test_smoke_check.py`, `tests/test_docker_verify.py`, `tests/test_repo_hygiene.py`, and `tests/fixtures/configs/` (`valid/` + 9 malformed config fixtures: `blank_description`, `bool_seed`, `extra_key`, `invalid_log_level`, `missing_key`, `negative_seed`, `oversized_seed`, `unresolved_missing`, `wrong_schema_version`)
- **Specs, Documentation & Logs:** `docs/Doc-P1-S01.md` (created in this step), `.specs/current-feature.md`, `.specs/features/design/P1-S01.md`, `.specs/changes.md`, `.guidelines/changes.md`

---

## Limitations & Known Issues

1. **Local Docker Daemon Unavailable During Session Verification:** On the Windows verification host, the Docker Desktop engine pipe (`//./pipe/dockerDesktopLinuxEngine`) was not running, so live `docker build` and `docker run` execution could not be verified locally. Container orchestration is verified offline via `scripts/docker_verify.py --dry-run` and mocked subprocess tests in `tests/test_docker_verify.py`, and runs live in GitHub Actions `container-check` (or any host with a running Docker daemon).
2. **`PYTHONHASHSEED` Startup Semantics:** CPython initializes `builtins.hash()` randomization only at interpreter startup; `set_global_seed()` updates `os.environ["PYTHONHASHSEED"]` for spawned worker subprocesses rather than altering hashing in the already-running process.
3. **Git SHA Availability Inside `python:3.12-slim`:** `python:3.12-slim` does not include `git` and `.dockerignore` excludes `.git`. Inside containers built without `SAMAV_GIT_SHA` (or `GITHUB_SHA`), `get_git_sha()` returns `"unknown"`. Using `scripts/docker_verify.py` injects `SAMAV_GIT_SHA` automatically whenever a valid repository SHA is available.
4. **No Automatic `.env` File Parsing:** `samav` intentionally keeps Day-0 dependencies minimal (`python-dotenv` is not installed). Variables defined in a local `.env` file must be exported into the shell or container environment to take effect.
5. **Deferred Phase 1 Scope:** Cloud storage and experiment tracking (`DVC`/S3/`MLflow` in `P1-S02`), DEAP dataset ingestion (`P1-S03`), split leakage gates (`P1-S04`), and GPU Docker / SkyPilot definitions (`P1-S07`) are intentionally excluded from `P1-S01`.
