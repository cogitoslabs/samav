---
title: "SAMAV Design Spec P1-S01: Repository & Reproducible Environment"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S01"
version: "1.1"
status: "Design Updated"
date: 2026-12-14
---

# Design Specification — P1-S01: Repository & Reproducible Environment

## 1. Overview & Design Goals

This document provides the concrete implementation design for **`P1-S01`** (`Repository & Reproducible Environment`), the Day-0 foundational story of **SAMAV Phase 1 (`R1.1`)**.

### 1.1 Scope Summary
- **Installable `src`-layout package (`samav`)** targeting **Python 3.12** (`>=3.12,<3.13`), locked with **`uv`** (`uv.lock`) and `.python-version`.
- **Composable Hydra configuration (`configs/`)** validated at load time by **strict Pydantic v2** (`>=2.14`) schemas with zero duplicated defaults across layers.
- **Deterministic seeding (`samav.utils.seed`) and provenance (`samav.utils.provenance`)** providing reproducible RNG initialization and cross-platform SHA-256 config hashing + Git commit lookup.
- **Idempotent, cross-platform verification CLIs (`scripts/smoke_check.py`, `scripts/docker_verify.py`)** supporting `--dry-run`, explicit overrides, and zero manual SHA/path lookup.
- **Non-root CPU base container (`docker/Dockerfile.base` + `.dockerignore`)** built on `python:3.12-slim` using `uv sync --frozen`.
- **Data/secret hygiene (`.gitignore`, `.dockerignore`, `.env.example`)** and **GitHub Actions CI (`.github/workflows/ci.yml`)** aligned verbatim with the project quality gate in `.sdlc/config.json`.

### 1.2 Architectural Decision Table

| ID | Area | Decision | Rationale & Cross-Story Impact |
| :--- | :--- | :--- | :--- |
| **DEC-01** | Quality Gate & Static Typing | Add `mypy>=2.4,<3.0` (with `pydantic.mypy` plugin) to `[dependency-groups] dev`, add `src/samav/py.typed`, scope Ruff/Mypy/Pytest to SAMAV code (excluding `.sdlc/`, `.agents/`, `.claude/`), and run `mypy` in CI alongside `ruff` and `pytest`. | `.sdlc/config.json` mandates `"test_cmd": "uv run ruff check . && uv run mypy && uv run pytest"`, whereas `P1-S01.md` FR-1 only listed `pytest`, `pytest-cov`, and `ruff`. Scoping tool exclusions prevents unrelated `.sdlc/` runner scripts from breaking the first green build while aligning local dev, `.sdlc` gates, Docker, and GitHub Actions verbatim. |
| **DEC-02** | `omegaconf` Version Bound | Constrain `omegaconf>=2.3,<2.4` in `pyproject.toml`. | Verified live against PyPI (`hydra-core==1.3.8`): `hydra-core 1.3.8` declares `omegaconf<2.4,>=2.2`, while PyPI's latest `omegaconf` is `2.4.0`. Bounding `<2.4` locks cleanly to `omegaconf 2.3.1` (`py3-none-any.whl`). |
| **DEC-03** | Coding Standards Scope | Apply functional/RORO, guard-clause, strict Pydantic v2, and zero-hardcoding rules from `.specs/coding-standards.md`; omit FastAPI/SQLAlchemy dependencies. | `Solution Specificaiton.md` v0.4.1 locks SAMAV to offline R&D + 100% on-device inference (zero cloud API fleet), and `P1-S01.md` FR-1 restricts Day-0 dependencies to minimal core packages. |
| **DEC-04** | Hydra Composition API | Use Hydra's `initialize_config_dir` + `compose` API (`version_base="1.3"`) inside `samav.config.loader` instead of `@hydra.main`. | Avoids writing side-effect `outputs/YYYY-MM-DD/HH-MM-SS/` directories during CLI runs and tests, prevents `sys.argv` hijacking so `--dry-run` and `--config-dir` work cleanly alongside `key=value` Hydra overrides, and guarantees idempotent re-entrancy. |
| **DEC-05** | Python 3.12 Pin & Container Context | Add `.python-version` (`3.12`) and `.dockerignore`. | Ensures `uv` automatically selects Python `3.12.x` on developer hosts whose default system `python` is `3.13+`, and prevents `.env`, `*.pem`, `data/*`, `.git/`, `.venv/`, `.sdlc/`, `.specs/`, and `.guidelines/` from leaking into Docker build contexts. |
| **DEC-06** | `PYTHONHASHSEED` Semantics | `set_global_seed(seed)` sets `os.environ["PYTHONHASHSEED"] = str(seed)` for child processes and documents CPython startup semantics; `Dockerfile.base` does **not** hardcode `ENV PYTHONHASHSEED`. | In CPython 3.12, `builtins.hash()` salt is initialized at interpreter startup only. Setting `os.environ["PYTHONHASHSEED"]` propagates deterministic hash seeds from the single-source config (`configs/config.yaml`) to spawned worker subprocesses without duplicating the default seed in `Dockerfile.base`. |
| **DEC-07** | Git Provenance Fallback & Zero-Manual-Lookup Docker CLI | `get_git_sha()` resolves validated `SAMAV_GIT_SHA` -> `GITHUB_SHA` -> `git rev-parse HEAD` (rooted at the SAMAV repo, 5 s timeout) -> `"unknown"`. Provide `scripts/docker_verify.py` to auto-resolve `SAMAV_GIT_SHA`, build, and test the container. | `python:3.12-slim` omits `git` and `.dockerignore` excludes `.git/`. `scripts/docker_verify.py` eliminates manual `--build-arg SAMAV_GIT_SHA=$(git rev-parse HEAD)` substitution (non-portable to PowerShell), while the `"unknown"` fallback still lets bare `docker build && docker run` (DoD #4) pass cleanly. |
| **DEC-08** | Cross-Story Hand-offs & Unconditional CI Container Check | Reserve optional dependency extras and config sub-trees (`dvc`/`mlflow` in `P1-S02`, `splits` in `P1-S04`, `skypilot`/GPU Dockerfile in `P1-S07`) without pre-creating unused placeholders. Run `container-check` on every PR and push to `main`. | Prevents Day-0 over-engineering (`P1-S01.md` §7) while keeping `SamavConfig` and `.github/workflows/ci.yml` extensible. Running `container-check` unconditionally avoids GitHub Actions workflow-level `paths:` deadlocks on required checks and third-party path-filter actions. |

---

## 2. Verified External Contracts & Provenance

All external package versions, dependency constraints, container bases, and GitHub Actions interfaces were verified on **`2026-12-14`** against live PyPI JSON metadata (`https://pypi.org/pypi/<pkg>/json`), GitHub Releases APIs, and the local workstation toolchain:

| Dependency / Tool | Verified Version (2026-12-14) | Spec Constraint | Verified Contract & Provenance Notes |
| :--- | :--- | :--- | :--- |
| **Python** | `3.12.13` (`uv python list`) | `>=3.12,<3.13` | Security support through Oct 2028; host default is `3.13.9`, so `.python-version` (`3.12`) is required for automatic `uv` selection. |
| **`uv`** | Local `0.11.25`; upstream `0.13.15` | `>=0.11.25` | `uv.lock` schema v1 compatible across `0.11.25` and `ghcr.io/astral-sh/uv:0.13.15`. |
| **`hydra-core`** | `1.3.8` (PyPI) | `>=1.3.8,<1.4` | PyPI `requires_dist`: `omegaconf<2.4,>=2.2`, `antlr4-python3-runtime==4.9.*`, `packaging`. Supports `version_base="1.3"`, `initialize_config_dir`, and `compose`. |
| **`omegaconf`** | `2.3.1` (`2.4.0` incompatible with Hydra 1.3.8) | `>=2.3,<2.4` | Pure-Python wheel (`omegaconf-2.3.1-py3-none-any.whl`). Built-in resolvers `${oc.env:VAR,default}` (returns `str`) and `${oc.decode:...}` (YAML-parses scalar types). |
| **`pydantic`** | `2.14.4` (PyPI) | `>=2.14,<3.0` | Ships `py.typed` and `pydantic.mypy` plugin (`pydantic-core==2.50.5`). Under `ConfigDict(strict=True)`, `model_validate(dict)` rejects `bool` for `int` and requires explicit `BeforeValidator` to convert `str` paths to `pathlib.Path`. `pydantic.v1` namespace is forbidden. |
| **`numpy`** | `2.5.5` (PyPI) | `>=2.1,<3.0` | Ships `py.typed`. `np.random.seed(seed)` and `np.random.default_rng(seed)` accept `0 <= seed <= 2**32 - 1` (`4_294_967_295`). |
| **`pandas`** | `3.1.2` (PyPI) | `>=2.2,<4.0` | Pre-built wheels for Python 3.12 (`win_amd64`, `manylinux` `x86_64` & `aarch64`). |
| **`pyarrow`** | `26.0.1` (PyPI) | `>=18.0,<27.0` | Pre-built wheels for Python 3.12 (`win_amd64`, `manylinux` `x86_64` & `aarch64` for `P1-S02` Graviton `t4g.medium` parity). |
| **`pytest` / `pytest-cov`** | `9.2.0` / `7.1.0` (PyPI) | `>=8.0` / `>=6.0` | `pytest` ships `py.typed`; supports `[tool.pytest.ini_options]` in `pyproject.toml`. |
| **`ruff`** | `0.17.7` (PyPI) | `>=0.11` | Supports `target-version = "py312"`, `ruff check .`, and `ruff format --check .`. |
| **`mypy`** | `2.4.1` (PyPI) | `>=2.4,<3.0` | Supports `python_version = "3.12"`, `strict = true`, and `plugins = ["pydantic.mypy"]`. |
| **`hatchling`** | `1.33.0` (PyPI) | `>=1.25` | PEP 517 build backend supporting `src/samav` editable and non-editable installs. |
| **GitHub Actions** | `actions/checkout@v7` (`v7.0.1`), `astral-sh/setup-uv@v10` (`v10.4.2`) | Pinned major tags | Verified `setup-uv` `v10.4.2` `action.yml`: supports `python-version: "3.12"`, `enable-cache: true`, and reads `[tool.uv] required-version` from `pyproject.toml`. |
| **Docker Base** | `python:3.12-slim` + `ghcr.io/astral-sh/uv:0.13.15` | Debian slim Python 3.12 | Verified local Docker Engine `29.10.1`. Does not ship `git` by default; degraded fallback for `get_git_sha()` is `"unknown"` unless `SAMAV_GIT_SHA` is injected. |

> **Build-Time Spike Status:** Zero unverified external contracts remain for `P1-S01`. All PyPI versions, `requires_dist` trees, and action inputs above were confirmed directly against upstream metadata.

---

## 3. Repository Layout & Module Boundaries

### 3.1 File Tree

```text
samav/
├── .github/
│   └── workflows/
│       └── ci.yml                 # GitHub Actions CI (lint, typecheck, pytest, smoke, container)
├── configs/
│   ├── config.yaml                # Root Hydra config (single source of runtime defaults)
│   ├── paths/
│   │   └── local.yaml             # Local workspace path settings
│   └── experiment/
│       └── smoke.yaml             # Minimal Day-0 smoke experiment config
├── docker/
│   └── Dockerfile.base            # Non-root Python 3.12-slim + uv frozen container
├── src/
│   └── samav/
│       ├── __init__.py            # Package version & hydra-free core exports (errors + schema)
│       ├── py.typed               # PEP 561 typed-package marker
│       ├── errors.py              # Custom exception hierarchy (SamavError subclasses)
│       ├── smoke.py               # Pure orchestration for run_smoke_check() (RORO)
│       ├── config/
│       │   ├── __init__.py        # Hydra-free exports from schema.py ONLY (never imports loader)
│       │   ├── schema.py          # Strict Pydantic v2 models & domain bounds constants
│       │   └── loader.py          # Safe YAML size check + Hydra compose -> SamavConfig
│       └── utils/
│           ├── __init__.py        # Named exports for seed & provenance helpers
│           ├── seed.py            # set_global_seed() with optional Protocol-typed torch hook
│           └── provenance.py      # get_git_sha() and cross-platform canonical hash_config()
├── scripts/
│   ├── smoke_check.py             # Thin CLI entry point (--dry-run, --format, Hydra overrides)
│   └── docker_verify.py           # Zero-manual-lookup Docker build + in-container verification CLI
├── tests/
│   ├── fixtures/
│   │   └── configs/               # Real-shaped valid & malformed offline Hydra YAML fixtures
│   ├── test_boundaries.py         # AST + subprocess runtime layer isolation, no-pydantic-v1, no-type-ignore gate
│   ├── test_config_schema.py      # Hydra + strict Pydantic v2 + env/.env.example drift tests
│   ├── test_seed.py               # RNG determinism (stdlib, NumPy, mocked torch) & provenance tests
│   ├── test_smoke_check.py        # CLI argument validation, --dry-run idempotency, exit codes
│   ├── test_docker_verify.py      # Offline CLI validation, --dry-run, SHA resolution & subprocess tests
│   └── test_repo_hygiene.py       # .gitignore/.dockerignore/.env.example secret & biosignal guards
├── data/
│   └── .gitkeep                   # Tracked placeholder; raw/processed data strictly ignored
├── .dockerignore                  # Excludes .git, .venv, data/*, secrets, .sdlc from Docker context
├── .env.example                   # Documented SAMAV_* env placeholders (zero real secrets)
├── .gitignore                     # Blocks biosignals, weights, logs, and credentials
├── .python-version                # Pins Python 3.12 for uv
├── pyproject.toml                 # Metadata, dependencies, Ruff, Mypy, Pytest, & uv settings
├── uv.lock                        # Frozen cross-platform dependency lockfile
└── README.md                      # Reproducible local & Docker setup and verification commands
```

### 3.2 Package Layering & Boundary Enforcement (`tests/test_boundaries.py`)

Strict acyclic dependency rules apply across all Python files and are enforced automatically in `tests/test_boundaries.py` via Python `ast` parsing **and** isolated subprocess runtime checks:

1. **`samav.errors`** -> depends only on Python stdlib.
2. **`samav.config.schema` & `samav.config.__init__`** -> depend only on Python stdlib, `pydantic` (v2 only), and `samav.errors`. **Must never** import `hydra`, `omegaconf`, `samav.config.loader`, `samav.utils.*`, `samav.smoke`, `scripts.*`, or `tests.*`. Keeping `samav/config/__init__.py` (and `samav/__init__.py`) free of `loader`/`smoke` imports prevents transitive `hydra` loading when `samav.utils.*` imports `samav.config.schema`. Callers needing `load_config` import directly from `samav.config.loader`.
3. **`samav.utils.seed` & `samav.utils.provenance`** -> depend only on Python stdlib, `numpy`, `omegaconf`, `pydantic`, `samav.errors`, and constants/models from `samav.config.schema`. **Must never** import `hydra`, `samav.config.loader`, `samav.smoke`, `scripts.*`, or `tests.*`.
4. **`samav.config.loader`** -> depends on Python stdlib, `hydra`, `omegaconf`, `pydantic`, `samav.errors`, and `samav.config.schema`.
5. **`samav.smoke`** -> orchestrates `samav.config.loader`, `samav.utils.seed`, and `samav.utils.provenance`.
6. **`scripts/smoke_check.py` & `scripts/docker_verify.py`** -> thin CLI wrappers importing from `samav.*`. **No module under `src/samav/` may import from `scripts`, `smoke_check`, `docker_verify`, or `tests`.**
7. **Runtime Isolation Assertion (`sys.modules`)**: `tests/test_boundaries.py` runs isolated `sys.executable -c ...` subprocesses asserting:
   - `import samav.config.schema` leaves both `"hydra"` and `"omegaconf"` out of `sys.modules`.
   - `import samav.utils.seed, samav.utils.provenance` leaves `"hydra"` out of `sys.modules`.
8. **Global AST Bans (`src/`, `scripts/`, `tests/`)**:
   - Zero imports from `pydantic.v1` or `from pydantic import v1`.
   - Zero `# type: ignore` comments (types must be narrowed via `Protocol`, `TypeGuard`, or `isinstance`).
   - Zero cloud vendor SDK imports (`boto3`, `botocore`, `s3fs`, `google.cloud`, `azure`) in `P1-S01`.

### 3.3 `pyproject.toml` Packaging & Tool Configuration Contract

To eliminate guesswork during build and prevent quality-gate collisions with `.sdlc/` runner scripts, `pyproject.toml` MUST define the following exact sections:

| TOML Section | Required Keys & Values | Rationale |
| :--- | :--- | :--- |
| **`[build-system]`** | `requires = ["hatchling>=1.25"]`, `build-backend = "hatchling.build"` | PEP 517 build backend for `src/samav`. |
| **`[tool.hatch.build.targets.wheel]`** | `packages = ["src/samav"]` | Explicit wheel root for `src` layout. |
| **`[project]`** | `name = "samav"`, `version = "0.1.0"`, `description = "..."`, `readme = "README.md"`, `requires-python = ">=3.12,<3.13"`, `dependencies = ["hydra-core>=1.3.8,<1.4", "numpy>=2.1,<3.0", "omegaconf>=2.3,<2.4", "pandas>=2.2,<4.0", "pyarrow>=18.0,<27.0", "pydantic>=2.14,<3.0"]` | Matches §2 verified bounds and `P1-S01.md` FR-1. |
| **`[dependency-groups]`** | `dev = ["mypy>=2.4,<3.0", "pytest>=8.0", "pytest-cov>=6.0", "ruff>=0.11"]` | PEP 735 dev group synced by `uv sync --frozen`. |
| **`[tool.uv]`** | `required-version = ">=0.11.25"` | Read by `astral-sh/setup-uv` and local `uv` CLI (§2). |
| **`[tool.ruff]`** | `target-version = "py312"`, `line-length = 100`, `extend-exclude = [".sdlc", ".agents", ".claude", "data", "outputs", "multirun", "mlruns"]` | Scopes `ruff check .` and `ruff format --check .` to SAMAV code; excludes `.sdlc/` runner scripts and generated/data dirs. |
| **`[tool.ruff.lint]`** | `select = ["E", "F", "W", "I", "UP", "B", "SIM", "RUF", "BLE", "FURB", "S"]`, `ignore = ["S603", "S607"]`, `per-file-ignores = {"tests/**/*.py" = ["S101"]}` | Enforces modern Python 3.12 + security lint rules without false positives on `assert` in tests or safe `shell=False` static-argv `subprocess.run` calls. |
| **`[tool.mypy]`** | `python_version = "3.12"`, `strict = true`, `plugins = ["pydantic.mypy"]`, `files = ["src", "scripts", "tests"]`, `mypy_path = ["src", "scripts"]` | Bare `uv run mypy` checks only SAMAV directories (never `.sdlc/`), and resolves top-level CLI modules under `scripts/` (`smoke_check`, `docker_verify`) in `tests/` with zero `# type: ignore`. |
| **`[tool.pydantic-mypy]`** | `init_forbid_extra = true`, `init_typed = true`, `warn_required_dynamic_aliases = true` | Aligns static typing with runtime `ConfigDict(strict=True, extra="forbid")`. |
| **`[tool.pytest.ini_options]`** | `testpaths = ["tests"]`, `pythonpath = ["scripts"]`, `addopts = ["-q"]` | Scopes test discovery to `tests/`, allows `tests/test_smoke_check.py` and `tests/test_docker_verify.py` to `import smoke_check` / `import docker_verify` cleanly without turning `scripts/` into an importable package for `src/`, and intentionally omits `--cov` from default `addopts` so in-container `pytest` never writes `.coverage` files (coverage remains opt-in via `uv run pytest --cov=samav`). |

---

## 4. Explicit Data Contracts & Public Signatures

### 4.1 Custom Error Hierarchy (`src/samav/errors.py`)

```python
class SamavError(Exception):
    """Base exception for all expected SAMAV domain and operational errors."""

class ConfigValidationError(SamavError):
    """Raised when configuration loading, CLI overrides, or Pydantic validation fails."""

class SeedValidationError(SamavError):
    """Raised when a random seed is non-integer, boolean, or outside [0, 2**32 - 1]."""

class ProvenanceError(SamavError):
    """Raised when provenance inputs (explicit git SHA env or config payload) are malformed."""
```

### 4.2 Domain Constants & Strict Pydantic v2 Configuration Schema (`src/samav/config/schema.py`)

**Single Source of Truth Rule:**
- **Bounds & limits** are defined once in `src/samav/config/schema.py` and imported everywhere else:
  - `SCHEMA_VERSION: Final[str] = "1.0"`
  - `MIN_SEED: Final[int] = 0`
  - `MAX_SEED: Final[int] = 4_294_967_295` (`2**32 - 1`, exact upper bound shared by CPython `PYTHONHASHSEED` and NumPy `SeedSequence`/`np.random.seed`)
  - `MAX_CONFIG_YAML_BYTES: Final[int] = 1_048_576` (`1 MiB` per YAML file)
  - `MAX_CONFIG_FILES: Final[int] = 64`
  - `MAX_CONFIG_DEPTH: Final[int] = 16`
  - `MAX_CLI_OVERRIDES: Final[int] = 64`
  - `MAX_OVERRIDE_LENGTH: Final[int] = 1_024`
  - `SAFE_IDENTIFIER_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"`
  - `LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]`
- **Runtime defaults** exist **only** in `configs/*.yaml` (`SamavConfig` fields have **no default values** in Python so missing YAML keys fail fast per FR-3).

#### Strict Path Validator
Because Pydantic v2 `ConfigDict(strict=True)` rejects `str` values for `pathlib.Path` fields during `model_validate(dict)`, path fields use `StrictPath = Annotated[Path, BeforeValidator(_parse_strict_path)]`:
- Accepts **only** `str` or `Path` (rejects `int`, `float`, `bool`, `None`, `list`, `dict`).
- Rejects empty/whitespace-only strings, null bytes (`\x00`), and control characters (`ord(c) < 32`).
- Preserves relative or absolute `Path` semantics without resolving symlinks against the host filesystem at schema validation time.

#### Persisted / Loaded Config Models

| Model | Field | Type | Constraints / Units | Nullability | Semantics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`PathsConfig`** | `root_dir` | `StrictPath` | Non-empty, no `\x00` / control chars | Non-null | Workspace base directory (default `.`). |
| **`PathsConfig`** | `data_dir` | `StrictPath` | Non-empty, no `\x00` / control chars | Non-null | Local dataset directory (default `${paths.root_dir}/data`). |
| **`PathsConfig`** | `output_dir` | `StrictPath` | Non-empty, no `\x00` / control chars | Non-null | Local run artifact directory (default `${paths.root_dir}/outputs`). |
| **`ExperimentConfig`** | `name` | `str` | `pattern=SAFE_IDENTIFIER_PATTERN` (`1..64` chars) | Non-null | Canonical experiment identifier (e.g., `"smoke"`). |
| **`ExperimentConfig`** | `phase` | `str` | `pattern=SAFE_IDENTIFIER_PATTERN` | Non-null | Project phase tag (e.g., `"phase1"`). |
| **`ExperimentConfig`** | `release` | `str` | `pattern=SAFE_IDENTIFIER_PATTERN` | Non-null | Release milestone tag (e.g., `"R1.1"`). |
| **`ExperimentConfig`** | `description` | `str` | `min_length=1, max_length=256`, explicit `@field_validator("description")` strips whitespace and rejects empty/whitespace-only strings | Non-null | Human-readable summary of the experiment. |
| **`ExperimentConfig`** | `dry_run_check` | `bool` | Strict `bool` | Non-null | Marks lightweight smoke verification configs. |
| **`SamavConfig`** | `project_name` | `str` | `pattern=SAFE_IDENTIFIER_PATTERN` | Non-null | Project identifier (default `"samav"`). |
| **`SamavConfig`** | `schema_version` | `Literal["1.0"]` | Exact match `"1.0"` | Non-null | Schema contract version guard. |
| **`SamavConfig`** | `seed` | `int` | Strict `int` (rejects `bool`), `ge=0, le=4_294_967_295` | Non-null | Master deterministic PRNG seed. |
| **`SamavConfig`** | `log_level` | `LogLevel` | `DEBUG \| INFO \| WARNING \| ERROR \| CRITICAL` | Non-null | Standard Python logging level name. |
| **`SamavConfig`** | `paths` | `PathsConfig` | Nested strict model | Non-null | Resolved filesystem path configuration. |
| **`SamavConfig`** | `experiment` | `ExperimentConfig` | Nested strict model | Non-null | Active experiment metadata block. |

All three models configure:
```python
model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)
```

### 4.3 Hydra Config Files (`configs/`) & Environment Variable Contract

#### `configs/config.yaml`
```yaml
defaults:
  - paths: local
  - experiment: smoke
  - _self_

project_name: ${oc.env:SAMAV_PROJECT_NAME,samav}
schema_version: "1.0"
seed: ${oc.decode:${oc.env:SAMAV_SEED,42}}
log_level: ${oc.env:SAMAV_LOG_LEVEL,INFO}
```

#### `configs/paths/local.yaml`
```yaml
root_dir: ${oc.env:SAMAV_ROOT_DIR,.}
data_dir: ${oc.env:SAMAV_DATA_DIR,${paths.root_dir}/data}
output_dir: ${oc.env:SAMAV_OUTPUT_DIR,${paths.root_dir}/outputs}
```

#### `configs/experiment/smoke.yaml`
```yaml
name: "smoke"
phase: "phase1"
release: "R1.1"
description: "Minimal Day-0 smoke verification experiment"
dry_run_check: true
```

#### Environment Variables & `.env.example` Contract
All environment variables are optional scalar strings (or YAML-decoded scalar integers via `oc.decode`) that degrade cleanly to the `configs/*.yaml` defaults when unset:

| Env Variable | Format / Allowed Values | Fallback in `configs/` (or `provenance.py`) | Required Secret? |
| :--- | :--- | :--- | :--- |
| `SAMAV_PROJECT_NAME` | Identifier matching `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` | `samav` | No |
| `SAMAV_SEED` | Base-10 integer string in `[0, 4294967295]` (decoded via OmegaConf `oc.decode`, which follows YAML scalar integer syntax—so YAML numeric underscores such as `1_000` decode to `1000`, whereas hex like `0x10`, padded strings like `" 5"`, floats, and booleans like `true` fail strict `int` validation) | `42` | No |
| `SAMAV_LOG_LEVEL` | Exact uppercase literal: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` | `INFO` | No |
| `SAMAV_ROOT_DIR` | Relative or absolute filesystem path string (no `\x00`) | `.` | No |
| `SAMAV_DATA_DIR` | Relative or absolute filesystem path string (no `\x00`) | `${paths.root_dir}/data` | No |
| `SAMAV_OUTPUT_DIR` | Relative or absolute filesystem path string (no `\x00`) | `${paths.root_dir}/outputs` | No |
| `SAMAV_GIT_SHA` | 7-to-40 character hexadecimal Git commit SHA (`^[0-9a-fA-F]{7,40}$`) | Falls back to `GITHUB_SHA` -> `git rev-parse HEAD` -> `"unknown"` | No |

> **Drift Protection Test:** `tests/test_config_schema.py` parses all `${oc.env:VAR,...}` tokens across `configs/**/*.yaml` plus `SAMAV_GIT_SHA` and asserts exact 1-to-1 key parity with `.env.example`.

### 4.4 Config Loader Signatures (`src/samav/config/loader.py`)

```python
class ConfigLoadRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config_dir: StrictPath
    config_name: str = Field(default="config", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    overrides: tuple[str, ...] = Field(default=(), max_length=MAX_CLI_OVERRIDES)

def validate_config_mapping(raw_config: Mapping[str, object]) -> SamavConfig: ...
def load_config(request: ConfigLoadRequest) -> SamavConfig: ...
```

**Pre-Load Defensive Checks in `load_config`:**
1. Under `ConfigDict(strict=True)`, `request.overrides` accepts only `tuple[str, ...]` (rejecting `list[str]`); callers must pass a `tuple`.
2. Verify `config_dir` exists and is a directory; verify `(config_dir / f"{config_name}.yaml").is_file()`.
3. Scan `*.yaml` / `*.yml` files under `config_dir` (bounded to `MAX_CONFIG_FILES = 64`; fail with `ConfigValidationError` if count exceeds `64` or any file size is `0` bytes or exceeds `MAX_CONFIG_YAML_BYTES = 1_048_576` bytes).
4. Validate each string in `request.overrides`:
   - Non-empty, `len(item) <= MAX_OVERRIDE_LENGTH`, no `\x00` or newline characters, and does not start with `"-"` (preventing unparsed CLI flags from masquerading as Hydra overrides).
   - Reject `hydra.*` keys (stripping leading Hydra override prefixes `+`, `++`, `~` before checking `key.startswith("hydra.")`) so CLI overrides cannot mutate Hydra runtime/output settings.
   - Reject any override containing `"${"` so untrusted CLI overrides cannot inject arbitrary `${oc.env:...}` interpolations into resolved configs or digests.
5. Clear `GlobalHydra.instance()` before and after `initialize_config_dir(version_base="1.3", config_dir=str(resolved_dir))` inside a `try / finally` block so sequential calls are 100% idempotent.
6. Compose `DictConfig`, resolve via `OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)`, verify the root container is a `dict[str, object]`, and return `validate_config_mapping(container)`. Wrap any `HydraException`, `OmegaConfBaseException`, or `pydantic.ValidationError` into `ConfigValidationError` with field-path diagnostics.

### 4.5 Determinism Helpers (`src/samav/utils/seed.py`)

```python
class SeedReport(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    python_hash_seed: str
    numpy_seeded: bool
    torch_seeded: bool
    cuda_seeded: bool

def set_global_seed(seed: int) -> SeedReport: ...
def create_numpy_rng(seed: int) -> np.random.Generator: ...
```

**Contract & Guardrails:**
- Re-validates `seed` on entry: explicitly rejects `isinstance(seed, bool)` and non-`int` types, and enforces `MIN_SEED <= seed <= MAX_SEED`, raising `SeedValidationError`.
- Sets `os.environ["PYTHONHASHSEED"] = str(seed)`, calls `random.seed(seed)` and `np.random.seed(seed)`.
- Checks `importlib.util.find_spec("torch")`: if present, imports `torch` dynamically via `importlib.import_module("torch")` typed against a structural `typing.Protocol` (passing `mypy --strict` without `torch` installed and with zero `# type: ignore`), calls `torch.manual_seed(seed)`, and if `torch.cuda.is_available()`, calls `torch.cuda.manual_seed_all(seed)` and sets `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`.

### 4.6 Provenance Helpers (`src/samav/utils/provenance.py`)

```python
GIT_COMMAND_TIMEOUT_SECONDS: Final[float] = 5.0
GIT_SHA_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F]{7,40}$")
UNKNOWN_GIT_SHA: Final[str] = "unknown"

def get_git_sha(
    repo_path: Path | None = None,
    *,
    short: bool = False,
    env: Mapping[str, str] | None = None,
    timeout_seconds: float = GIT_COMMAND_TIMEOUT_SECONDS,
) -> str: ...

def hash_config(cfg: SamavConfig | DictConfig | Mapping[str, object]) -> str: ...
```

**`get_git_sha` Resolution & Validation Rules:**
1. Inspect `active_env` (`env` if provided, else `os.environ`): check `SAMAV_GIT_SHA`, then `GITHUB_SHA`.
   - If set and non-empty after `.strip()`: validate against `GIT_SHA_PATTERN`. If invalid, **raise `ProvenanceError`** (never propagate malformed/injected strings). Normalize to lowercase; slice `[:7]` if `short=True`.
2. Resolve `target_dir`:
   - If `repo_path is not None`: use `repo_path`.
   - If `repo_path is None`: derive the SAMAV repo root from the installed source location (`Path(__file__).resolve().parents[3]`, since `src/samav/utils/provenance.py` sits 3 levels below repo root) and verify `(candidate / ".git").exists()` (handles both `.git` directories and worktree `.git` files). If `(candidate / ".git").exists()` is `False` (e.g., non-editable wheel install inside a slim container), **do not** fall back to `Path.cwd()` (which could return an unrelated repository's SHA); return `"unknown"` immediately.
3. Run `subprocess.run(["git", "rev-parse", "HEAD"], cwd=target_dir, capture_output=True, text=True, check=False, timeout=timeout_seconds)` (`shell=False`).
   - If returncode is `0` and stdout stripped matches `^[0-9a-fA-F]{40}$`: normalize to lowercase and return `sha[:7]` if `short=True` else `sha`.
   - On non-zero exit, `FileNotFoundError` (`git` binary absent in `python:3.12-slim`), or `subprocess.TimeoutExpired`: return `"unknown"`.

**`hash_config` Cross-Platform Canonicalization Rules:**
1. Reject non-mapping/non-model inputs (`None`, `str`, `int`, `list`, `bool`) and nesting depths exceeding `MAX_CONFIG_DEPTH = 16` with `ProvenanceError`.
2. Normalize **all** accepted inputs (`SamavConfig`, `DictConfig`, `Mapping[str, object]`) into a single canonical validated `SamavConfig` before hashing (preserving layer isolation by calling `SamavConfig.model_validate(...)` directly from `samav.config.schema` without importing `samav.config.loader`):
   - `SamavConfig`: use directly.
   - `DictConfig`: resolve via `OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)`, verify it is a `Mapping`, check depth `<= MAX_CONFIG_DEPTH`, and validate with `SamavConfig.model_validate(...)`.
   - `Mapping`: check depth `<= MAX_CONFIG_DEPTH` and validate with `SamavConfig.model_validate(...)`.
   - Wrap any `ValidationError` or `OmegaConfBaseException` into `ProvenanceError`.
   - Because `"./data"` and `Path("data")` both normalize to `Path("data")` -> `"data"` via `StrictPath` + `as_posix()`, `hash_config(samav_cfg) == hash_config(dict_cfg) == hash_config(raw_mapping)` is guaranteed across all entry paths.
3. Dump via `canonical_cfg.model_dump(mode="python")` and recursively canonicalize values with an explicit type whitelist:
   - `PurePath` -> `value.as_posix()` (guarantees identical SHA-256 digests on Windows `\` and Linux `/`).
   - `Mapping` -> `{str_key: canonicalize(val)}` requiring `isinstance(key, str)` (sorted lexicographically via `sort_keys=True`).
   - `list` / `tuple` -> `[canonicalize(item) for item in value]` (preserving sequence order).
   - `None` / `bool` / `int` / `str` -> pass through as-is.
   - `float` -> reject `math.isnan(v)` or `math.isinf(v)` with `ProvenanceError` (`allow_nan=False`).
   - **Any other type** (`bytes`, `set`, arbitrary objects) -> **raise `ProvenanceError`** (never leak `TypeError` from `json.dumps`).
4. Serialize with `json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)` encoded as `utf-8`, and return `hashlib.sha256(payload).hexdigest()` (64-char lowercase hex).

### 4.7 Smoke Orchestration & CLI Entry Point (`src/samav/smoke.py` & `scripts/smoke_check.py`)

```python
OutputFormat = Literal["text", "json"]

class SmokeCheckRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config_dir: StrictPath
    config_name: str = Field(default="config", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    overrides: tuple[str, ...] = Field(default=(), max_length=MAX_CLI_OVERRIDES)
    dry_run: bool = False

class SmokeCheckResult(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    project_name: str
    experiment_name: str
    seed: int
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    git_sha: str
    dry_run: bool

def run_smoke_check(request: SmokeCheckRequest) -> SmokeCheckResult: ...
```

**CLI Contract (`scripts/smoke_check.py`):**
- Default `--config-dir` is resolved programmatically via `Path(__file__).resolve().parents[1] / "configs"` (zero manual path lookup, cwd-independent).
- Explicitly converts parsed positional override `list[str]` to `tuple[str, ...]` before constructing `SmokeCheckRequest` (required under `ConfigDict(strict=True)`).
- Supports:
  - `uv run python scripts/smoke_check.py`
  - `uv run python scripts/smoke_check.py experiment=smoke`
  - `uv run python scripts/smoke_check.py --dry-run --format json seed=123 experiment=smoke`
  - `--config-dir <path>`, `--config-name <name>`, `--dry-run`, `--format {text,json}`, and positional `key=value` Hydra overrides.
- **Argument validation precedes `--dry-run` branching:** CLI flag parsing, `SmokeCheckRequest` validation, Hydra composition, strict `SamavConfig` validation, `hash_config`, and `get_git_sha` all run **before** checking `request.dry_run`. When `dry_run=True`, `set_global_seed()` is skipped so process RNG and `os.environ["PYTHONHASHSEED"]` remain untouched.
- **Deterministic stdout schemas:**
  - `--format text` (default, fixed field order):
    ```text
    project_name=samav
    experiment_name=smoke
    seed=42
    config_hash=<64-char-sha256>
    git_sha=<40-char-sha-or-unknown>
    dry_run=false
    ```
  - `--format json`: single-line `SmokeCheckResult.model_dump_json()`.
- **Exit codes:**
  - `0`: Validation and smoke check succeeded.
  - `2`: Invalid CLI arguments or `ConfigValidationError` / `SeedValidationError`.
  - `1`: `ProvenanceError` or unexpected operational failure.

### 4.8 Container Verification CLI (`scripts/docker_verify.py`)

Satisfies the **Zero-Manual-Lookup** rule for DoD #4 and CI container verification across Windows (PowerShell), macOS, and Linux:

```python
DOCKER_BUILD_TIMEOUT_SECONDS: Final[float] = 600.0
DOCKER_RUN_TIMEOUT_SECONDS: Final[float] = 300.0
IMAGE_TAG_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$"

class DockerVerifyRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    image_tag: str = Field(default="samav-base", pattern=IMAGE_TAG_PATTERN)
    dockerfile: StrictPath
    context_dir: StrictPath
    git_sha: str
    skip_build: bool = False
    dry_run: bool = False

class DockerVerifyResult(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    image_tag: str
    git_sha: str
    commands: tuple[tuple[str, ...], ...]
    dry_run: bool

def build_docker_commands(request: DockerVerifyRequest) -> tuple[tuple[str, ...], ...]: ...
def run_docker_verify(request: DockerVerifyRequest) -> DockerVerifyResult: ...
def main(argv: Sequence[str] | None = None) -> int: ...
```

**CLI Contract (`scripts/docker_verify.py`):**
- Programmatic defaults (zero manual substitution):
  - `--dockerfile`: `Path(__file__).resolve().parents[1] / "docker" / "Dockerfile.base"`
  - `--context-dir`: `Path(__file__).resolve().parents[1]`
  - `--image-tag`: `"samav-base"`
  - `--git-sha`: resolved automatically via `samav.utils.provenance.get_git_sha(repo_path=context_dir)` (may be explicitly overridden with `--git-sha <hex>`).
- **Validation precedes `--dry-run` branching:** validates `image_tag`, `dockerfile.is_file()`, `context_dir.is_dir()`, and `git_sha` (either `"unknown"` or matching `GIT_SHA_PATTERN`) *before* checking `dry_run`.
- **Commands executed (in order, `shell=False`):**
  1. (Unless `--skip-build`) `["docker", "build", "-f", str(dockerfile), "--build-arg", f"SAMAV_GIT_SHA={git_sha}", "-t", image_tag, str(context_dir)]` (`timeout = DOCKER_BUILD_TIMEOUT_SECONDS`).
  2. `["docker", "run", "--rm", image_tag, "pytest"]` (`timeout = DOCKER_RUN_TIMEOUT_SECONDS`).
  3. `["docker", "run", "--rm", image_tag, "python", "scripts/smoke_check.py", "experiment=smoke"]` (`timeout = DOCKER_RUN_TIMEOUT_SECONDS`).
- Supports `--dry-run` (prints resolved commands and metadata without invoking `docker`) and `--format {text,json}`.
- **Exit codes:** `0` success; `2` invalid CLI args / missing Dockerfile or context dir / malformed `--git-sha`; `1` missing `docker` binary, non-zero Docker exit code, or subprocess timeout.

---

## 5. Container, Data Hygiene, Bounds & CI Design

### 5.1 Base Container (`docker/Dockerfile.base` & `.dockerignore`)

- **`.dockerignore`** excludes: `.git`, `.gitignore` is **kept** (`!.gitignore` so `test_repo_hygiene.py` runs inside the container!), `.venv`, `__pycache__`, `*.pyc`, `.mypy_cache`, `.pytest_cache`, `.ruff_cache`, `.sdlc`, `.agents`, `.claude`, `.specs`, `.guidelines`, `outputs`, `multirun`, `mlruns`, `.env`, `.env.*` (with `!.env.example`), `*.pem`, `*.key`, `.aws`, `data/*` (with `!data/.gitkeep`), `*.bdf`, `*.edf`, `*.dat`, `*.mat`, `*.npz`, `*.parquet`, `*.pkl`, `*.pt`, `*.onnx`.
- **`docker/Dockerfile.base`**:
  - Base image: `FROM python:3.12-slim`.
  - Copies pinned `uv` binary: `COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv`.
  - Creates unprivileged group/user `samav` (`UID 10001`, `GID 10001`, `/home/samav`) and `/app` owned by `samav:samav`.
  - Sets `ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:${PATH}" HOME="/home/samav"` (no duplicated `PYTHONHASHSEED` default; `set_global_seed()` sets it from single-source `configs/config.yaml` at runtime).
  - Accepts optional `ARG SAMAV_GIT_SHA=""` -> `ENV SAMAV_GIT_SHA=${SAMAV_GIT_SHA}`.
  - Two-step cached sync:
    1. Copy `pyproject.toml`, `uv.lock`, `.python-version`, `README.md` -> `uv sync --frozen --no-install-project --no-cache`.
    2. Copy `src/`, `configs/`, `scripts/`, `tests/`, `data/`, `.gitignore`, `.dockerignore`, `.env.example` with `--chown=samav:samav` -> `uv sync --frozen --no-editable --no-cache`.
  - Drops privileges via `USER samav` (`10001:10001`).
  - Default `CMD ["python", "scripts/smoke_check.py"]` — allows both `docker run --rm samav-base` and `docker run --rm samav-base pytest` (DoD #4) to execute directly without root access or network fetches.

### 5.2 Data Privacy & Secret Hygiene (`.gitignore` & `.env.example`)

`.gitignore` enforces FR-5 while keeping tracked templates and future DVC pointers intact:
- **Biosignals & tabular data:** `*.bdf`, `*.edf`, `*.dat`, `*.mat`, `*.npz`, `*.parquet`, `*.pkl`, `data/*.csv`, `data/**/*.csv`, `!data/.gitkeep`.
- **Model weights & tracking outputs:** `*.pt`, `*.pth`, `*.onnx`, `mlruns/`, `outputs/`, `multirun/`.
- **Secrets & credentials:** `.env`, `.env.*`, `!.env.example`, `*.pem`, `*.key`, `.aws/`.
- **Python & tool caches:** `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `.coverage`, `htmlcov/`, `dist/`, `build/`, `*.egg-info/`.

### 5.3 Resource, Concurrency & Timeout Reconciliation

| Boundary / Layer | Bound / Limit | Behavior on Violation |
| :--- | :--- | :--- |
| Config YAML scan (`load_config`) | `<= 64` YAML files; `1..1,048,576` bytes (`1 MiB`) per file | Rejects before YAML parsing with `ConfigValidationError`. |
| Config nesting depth (`hash_config`) | `<= 16` nested levels | Fails fast with `ProvenanceError`. |
| CLI overrides (`smoke_check.py`) | `<= 64` overrides; `<= 1,024` chars each | Fails fast with exit code `2` before Hydra composition. |
| Git subprocess (`get_git_sha`) | `timeout = 5.0 s`, `shell=False` | Catches `TimeoutExpired` and returns `"unknown"`. |
| Docker CLI (`scripts/docker_verify.py`) | `build = 600.0 s`, `run = 300.0 s`, `shell=False` | Catches `TimeoutExpired` / `FileNotFoundError` / non-zero exit and returns exit code `1`. |
| `GlobalHydra` singleton (`load_config`) | Cleared in `try / finally` on every call | Prevents state leakage across repeated calls; `smoke_check.py` performs zero disk writes. |
| GitHub Actions `quality-and-tests` job | `timeout-minutes: 10`, workflow `concurrency` cancel-in-progress on PRs | Terminates runaway CI jobs well inside `.sdlc/config.json`'s `900 s` (`15 min`) budget. |
| GitHub Actions `container-check` job | `timeout-minutes: 15`, workflow `permissions: contents: read` | Bounded container build + in-container `pytest` & `smoke_check.py` verification via `scripts/docker_verify.py`. |

### 5.4 GitHub Actions CI Workflow (`.github/workflows/ci.yml`)

Workflow-level triggers and hardening:
- **Triggers:** `push` to `main` and `pull_request` (no workflow-level `paths:` filter so required checks never stay pending).
- **Workflow-level `permissions`:** `contents: read` (applies least-privilege read-only token to all jobs).
- **Workflow-level `concurrency`:**
  ```yaml
  concurrency:
    group: ${{ github.workflow }}-${{ github.ref }}
    cancel-in-progress: ${{ github.event_name == 'pull_request' }}
  ```

Jobs:
1. **`quality-and-tests` (`ubuntu-latest`, `timeout-minutes: 10`):**
   - `actions/checkout@v7`
   - `astral-sh/setup-uv@v10` with `python-version: "3.12"` and `enable-cache: true`
   - `uv sync --frozen`
   - `uv run ruff format --check .`
   - Verbatim `.sdlc/config.json` gate: `uv run ruff check . && uv run mypy && uv run pytest`
   - Smoke checks:
     - `uv run python scripts/smoke_check.py`
     - `uv run python scripts/smoke_check.py experiment=smoke`
     - `uv run python scripts/smoke_check.py --dry-run --format json experiment=smoke`
2. **`container-check` (`ubuntu-latest`, `timeout-minutes: 15`):**
   - Runs unconditionally on every push to `main` and every pull request (superseding `P1-S01.md` §4.1 step 5 path-scoping without third-party filter actions or pending-check deadlocks; see DEC-08).
   - `actions/checkout@v7`
   - `astral-sh/setup-uv@v10` with `python-version: "3.12"` and `enable-cache: true`
   - `uv sync --frozen`
   - `uv run python scripts/docker_verify.py` (automatically resolves `GITHUB_SHA` via `get_git_sha()`, builds `docker/Dockerfile.base`, and executes `pytest` + `smoke_check.py experiment=smoke` inside the container).

### 5.5 UI State Lifecycle
**Not Applicable:** `P1-S01` introduces no web, desktop, or mobile UI components (CLI-only entry point via `scripts/smoke_check.py`).

---

## 6. Offline Testing & Verification Plan

All automated tests under `tests/` execute **100% offline** with zero network calls, zero mutation of the live repository working tree, and deterministic inputs via `tmp_path` and `monkeypatch`.

### 6.1 Test Suite Matrix

| Test Module | Key Scenarios & Rework-Prone Edge Cases Covered |
| :--- | :--- |
| **`tests/test_boundaries.py`** | AST scan over `src/`, `scripts/`, `tests/`: enforces layer DAG (§3.2), forbids `pydantic.v1` imports, forbids `# type: ignore` comments, forbids `src/samav` importing `scripts`/`smoke_check`/`docker_verify`/`tests`, forbids cloud vendor SDKs in `P1-S01`, and runs isolated `sys.executable -c` subprocess checks proving `import samav.config.schema` leaves `hydra` and `omegaconf` out of `sys.modules` and `import samav.utils.seed, samav.utils.provenance` leaves `hydra` out of `sys.modules`. |
| **`tests/test_config_schema.py`** | Loads live `configs/config.yaml` and `experiment=smoke`; replays offline YAML fixtures under `tests/fixtures/configs/` covering missing required keys, extra unknown keys (`extra="forbid"`), boolean-as-seed (`seed: true`), negative and `> 2**32 - 1` seeds, invalid `log_level`, wrong `schema_version`, whitespace-only `experiment.description` (`"   "`), null-byte paths, unresolved `???` OmegaConf placeholders, empty/`> 1 MiB` YAML file rejection, `ConfigLoadRequest` rejecting `list` for `overrides` under strict mode, CLI override rejection of `hydra.*` keys and `${...}` interpolations, `SAMAV_SEED` resolver edge cases (`1_000` accepted; `0x10`, `" 5"`, `true` rejected), `SAMAV_*` env overrides, and 1-to-1 `.env.example` <-> `configs/` env variable parity. |
| **`tests/test_seed.py`** | Verifies identical stdlib `random` and `numpy` arrays across repeated `set_global_seed(seed)` calls and distinct sequences across distinct seeds; verifies `PYTHONHASHSEED` assignment; verifies mocked `torch` (CPU + CUDA) seeding via `monkeypatch.setitem(sys.modules, "torch", fake_torch)` and `torch`-absent fallback; rejects `True`/`False`, `-1`, `2**32`, floats, and strings; verifies `hash_config` canonical digest equality across `SamavConfig`, `DictConfig`, and `Mapping` inputs (including `"./data"` vs `Path("data")` and `WindowsPath` vs `PosixPath`), key-order invariance, `ProvenanceError` on `NaN`/`Inf`/`bytes`/`set`/arbitrary objects/depth `> 16`; and verifies `get_git_sha` resolution order (`SAMAV_GIT_SHA` -> `GITHUB_SHA` -> repo-rooted `git` CLI -> `"unknown"`), cwd-independence (ignoring an unrelated git repo in `monkeypatch.chdir`), `"unknown"` when package root has no `.git`, missing-binary/timeout fallback, and `ProvenanceError` on malformed SHA. |
| **`tests/test_smoke_check.py`** | End-to-end offline invocation of `run_smoke_check` and `smoke_check.main(argv)` (imported via `[tool.pytest.ini_options] pythonpath = ["scripts"]`): asserts exact `text` and `json` stdout formatting, verifies `SmokeCheckRequest` rejects `list` for `overrides` while CLI converts `argv` lists to `tuple`, verifies `--dry-run` validates bad overrides/configs *before* branching (returning exit code `2` on `seed=-1`, `hydra.run.dir=/tmp`, or `project_name=${oc.env:PATH}` even with `--dry-run`) while leaving `os.environ["PYTHONHASHSEED"]` untouched on valid `--dry-run`, rejects unknown `--flags`, enforces override count/length bounds, and confirms zero files/directories are created under `outputs/`. |
| **`tests/test_docker_verify.py`** | 100% offline tests for `docker_verify.main(argv)` and `build_docker_commands` / `run_docker_verify` using `monkeypatch` on `subprocess.run` and `get_git_sha`: verifies automatic SHA resolution, `--git-sha` override, `--skip-build`, `--dry-run` (`text` and `json` output with zero `subprocess.run` calls), validation before `--dry-run` (missing Dockerfile, invalid image tag, malformed `--git-sha` -> exit code `2`), and exit code `1` on missing `docker` binary, non-zero exit code, or `TimeoutExpired`. |
| **`tests/test_repo_hygiene.py`** | Static verification of `.gitignore` and `.dockerignore` against all FR-5 biosignal, weight, log, secret, and `.specs`/`.sdlc` patterns (runs identically inside `python:3.12-slim` Docker where `git` is absent), verifies `.env.example` contains only safe empty/placeholder values and zero real keys/tokens, and (when `git` CLI is on `PATH`) initializes an isolated `git init` sandbox in `tmp_path` with the repo's `.gitignore`, `.env.example`, `data/.gitkeep`, and dummy `.bdf`, `.edf`, `.dat`, `.mat`, `.npz`, `.parquet`, `.pkl`, `data/sub/trial.csv`, `.pt`, `.onnx`, `.env`, `id.pem`, `api.key`, `.aws/credentials` files, asserting `git status --porcelain --untracked-files=all` reports only `.gitignore`, `.env.example`, and `data/.gitkeep`, and asserting `git check-ignore -v` matches every dummy ignored path while returning non-zero (not ignored) for `.env.example` and `data/.gitkeep`. |

### 6.2 Quality Gate & Verification Commands

Primary automated quality gate (copied verbatim from `.sdlc/config.json` `test_cmd`):
```bash
uv run ruff check . && uv run mypy && uv run pytest
```

Additional `P1-S01` acceptance verification commands (referenced in `README.md`):
```bash
uv sync --frozen
uv run ruff format --check .
uv run python scripts/smoke_check.py
uv run python scripts/smoke_check.py experiment=smoke
uv run python scripts/docker_verify.py --dry-run
uv run python scripts/docker_verify.py
```
