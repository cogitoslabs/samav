---
title: "SAMAV Feature Spec P1-S01: Repository & Reproducible Environment"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S01"
version: "0.2"
status: Revised (Python 3.12 & 2026 Tech-Aligned)
date: 2026-11-30
tags:
  - SAMAV
  - phase-1
  - R1-1
  - feature-spec
  - P1-S01
  - MLOps
  - CI-CD
aliases:
  - P1-S01 Spec
  - SAMAV P1-S01 Repository Setup
---

# Feature Spec P1-S01: Repository & Reproducible Environment

> [!abstract] Feature Summary
> This specification defines **P1-S01**, the first foundational story of **SAMAV Phase 1 (`R1.1`)**. It sets up a clean **Git** repository, a locked **Python 3.12** environment, modular **Hydra** configuration, a base **Docker** container, and Day-0 **CI/CD** test hooks. It keeps the setup simple while giving later stories clear places to plug in.

| Field               | Value                                                                                           |
| :------------------ | :---------------------------------------------------------------------------------------------- |
| **Story ID**        | `P1-S01`                                                                                        |
| **Phase / Release** | Phase 1 / `R1.1` (Classical Baseline & Day-0 MLOps Spine)                                       |
| **Dependencies**    | None (Day-0 starting story)                                                                     |
| **Unblocks**        | `P1-S02` (Cloud Storage & MLflow), `P1-S04` (Split Engine & CI Gate), `P1-S07` (Spot GPU Setup) |

---

## 1. Objective and Scope

### 1.1 Objective

Create a single, reproducible engineering workspace for **SAMAV**. Any contributor or **CI** runner must be able to clone the repo, build the exact same Python 3.12 environment, load validated configs, and run automated tests with one command.

### 1.2 In Scope (`P1-S01`)

- Initialize the `samav` Git repository with a clean, modular folder layout.
- Lock **Python 3.12** dependencies using **`uv`** and `pyproject.toml`.
- Build a lean **CPU**-based **Docker** image (`python:3.12-slim`) for consistent local and CI execution.
- Set up **Hydra** ($\ge 1.3.8$) configuration files backed by strict **Pydantic** ($\ge 2.14$) v2 schema validation.
- Add a shared determinism utility for random seeds and Git **SHA** metadata lookup.
- Enforce `.gitignore` rules so raw biosignals and secrets never enter Git history.
- Configure a **GitHub Actions** CI workflow running linting, config validation, and **Pytest** checks on every pull request (**PR**).

### 1.3 Out of Scope (Deferred to Later Stories)

- **AWS** **S3** buckets, **DVC** remotes, and `t4g.medium` **MLflow** / **PostgreSQL 18.7** servers (`P1-S02`).
- **DEAP** data download and canonicalization scripts (`P1-S03`).
- Leak-free split engines and `assert_no_leakage` gates (`P1-S04`).
- **GPU** Docker layers and **SkyPilot** (`g6.xlarge`/`g6e.xlarge`) job definitions (`P1-S07`).
- Mobile app code or **ONNX Runtime** tooling (Phases 3–4).

---

## 2. Repository Structure

The repository separates configuration, source code, tests, and local data pointers cleanly. Folders for later phases are omitted until needed.

```text
samav/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Day-0 GitHub Actions CI pipeline
├── configs/
│   ├── config.yaml                # Root Hydra config composing defaults
│   ├── paths/
│   │   └── local.yaml             # Local workspace path settings
│   └── experiment/
│       └── smoke.yaml             # Minimal smoke-test experiment config
├── docker/
│   └── Dockerfile.base            # Lean Python 3.12 + uv CPU container
├── src/
│   └── samav/
│       ├── __init__.py
│       ├── config/
│       │   └── schema.py          # Strict Pydantic v2 config validation models
│       └── utils/
│           ├── seed.py            # Global deterministic seed helper
│           └── provenance.py      # Git SHA and config hash helpers
├── scripts/
│   └── smoke_check.py             # Hydra + Pydantic + seed entry-point check
├── tests/
│   ├── test_config_schema.py      # Validates Hydra configs against Pydantic v2
│   ├── test_seed.py               # Verifies deterministic output across runs
│   └── test_repo_hygiene.py       # Verifies data/secret ignore rules
├── data/
│   └── .gitkeep                   # Local data root (raw files gitignored)
├── .env.example                   # Template of env variable names (no secrets)
├── .gitignore                     # Blocks raw signals, artifacts, and secrets
├── pyproject.toml                 # Package metadata, deps, Ruff & Pytest config
├── uv.lock                        # Frozen dependency lockfile
└── README.md                      # Quickstart commands for local setup & tests
```

| Directory / File     | Responsibility                                                                         |
| :------------------- | :------------------------------------------------------------------------------------- |
| `.github/workflows/` | Automated **CI/CD** checks triggered on pushes and pull requests.                      |
| `configs/`           | Composable **YAML** files managed by **Hydra**.                                        |
| `docker/`            | Reproducible container definitions shared across local machines and CI.                |
| `src/samav/`         | Core installable Python package (`src` layout prevents accidental import bugs).        |
| `scripts/`           | Thin command-line entry points that invoke `src/samav/` modules.                       |
| `tests/`             | Fast **Pytest** unit tests executed locally and in CI.                                 |
| `data/`              | Placeholder for local datasets and future **DVC** pointers (raw data never committed). |

---

## 3. Functional Requirements

### FR-1: Locked Python 3.12 Environment (`uv`)

- Standardize on **Python 3.12** (`requires-python = ">=3.12,<3.13"`) across local dev, Docker, and GitHub Actions. Python 3.12 provides security updates through October 2028 while maintaining smooth compatibility with academic **BCI** libraries.
- Declare all packages in `pyproject.toml` and commit `uv.lock` to Git.
- Keep the Day-0 dependency list minimal:
  - **Core group:** `hydra-core>=1.3.8`, `omegaconf>=2.3`, `pydantic>=2.14`, `numpy`, `pandas`, `pyarrow`.
  - **Dev group:** `pytest>=8.0`, `pytest-cov`, `ruff`.
- Downstream dependencies will be added as optional groups in their respective stories (`dvc>=3.67.1` and `mlflow>=3.18.0` in `P1-S02`; `neurokit2>=0.3.0`, `mne`, `pyriemann>=0.12`, and `lightgbm` in `P1-S03`/`P1-S06`; `torch>=2.15.0` and `pytorch-lightning>=2.6.6` in `P1-S08`/`P1-S11`).

### FR-2: Reproducible Base Container (`Docker`)

- Create `docker/Dockerfile.base` based on `python:3.12-slim`.
- Install dependencies directly from `pyproject.toml` and `uv.lock` using `uv sync --frozen`.
- Run as a non-root user and set `PYTHONUNBUFFERED=1`.
- Keep container builds lightweight so CI validates the base image quickly.

### FR-3: Config Management (`Hydra` + Strict `Pydantic` v2)

- Define `configs/config.yaml` as the single entry point for run settings (project name, seed, paths, and experiment name).
- Implement `src/samav/config/schema.py` using strict **Pydantic** ($\ge 2.14$) v2 syntax (`BaseModel`, `ConfigDict`). Never import the deprecated `pydantic.v1` namespace (which reached **EOL** in October 2026).
- Fail fast with a clear error message if a required field is missing, mistyped, or out of range (for example, a negative seed).

### FR-4: Determinism and Provenance Helpers

- Implement `set_global_seed(seed: int)` in `src/samav/utils/seed.py`.
- Set seeds for Python's `random`, `PYTHONHASHSEED`, and `numpy` (and `torch` automatically once installed in later stories).
- Implement `get_git_sha()` and `hash_config(cfg)` in `src/samav/utils/provenance.py` so every future **MLflow** run (`P1-S02`) records exact code and config versions.

### FR-5: Data Privacy and Secret Hygiene

- Configure `.gitignore` to strictly exclude:
  - Raw and processed biosignal files (`*.bdf`, `*.edf`, `*.dat`, `*.mat`, `*.npz`, `*.parquet`, `*.pkl`, `*.csv` under `data/`).
  - Model artifacts and logs (`*.pt`, `*.onnx`, `mlruns/`, `outputs/`, `multirun/`).
  - Secrets and credentials (`.env`, `*.pem`, `*.key`, `.aws/`).
- Keep `.env.example` with placeholder keys only and zero real credentials.

---

## 4. Foundational MLOps and CI/CD Hooks

`P1-S01` installs the first layer of SAMAV's automated **MLOps** spine via `.github/workflows/ci.yml`.

### 4.1 CI Triggers and Pipeline Steps

The workflow runs automatically on every **PR** and every push to `main`:

1. **Checkout & Environment:** Check out code, install `uv`, and restore cached **Python 3.12** dependencies with `uv sync --frozen`.
2. **Code Quality (`Ruff`):** Run `ruff check` and `ruff format --check` to enforce clean, consistent Python code.
3. **Unit & Config Tests (`Pytest`):** Run `pytest` to verify Pydantic v2 config schemas, deterministic seeding, and repo ignore rules.
4. **Smoke Run:** Execute `uv run python scripts/smoke_check.py experiment=smoke` to confirm Hydra composition runs end-to-end.
5. **Container Check:** Build `docker/Dockerfile.base` on PRs touching `docker/`, `pyproject.toml`, or `uv.lock`.

### 4.2 Planned Incremental Extension Points

Future stories plug directly into this workflow without rewriting it:

- `P1-S04` adds the `assert_no_leakage` split test job.
- `P1-S17` adds the automated **Gate 1** verification check.
- Phase 2–4 stories add parameter-budget, **ONNX** parity, and native signal-processing checks.

---

## 5. Technology Stack (Scoped to `P1-S01`)

| Tool / Library     | Target Version                   | Role in `P1-S01`                                                       |
| :----------------- | :------------------------------- | :--------------------------------------------------------------------- |
| **Python**         | `3.12.x` (EOL Oct 2028)          | Core programming language for offline **R&D** and MLOps pipelines.     |
| **`uv`**           | Latest stable                    | Fast package manager and lockfile generator (`uv.lock`).               |
| **Docker**         | `python:3.12-slim` base          | Reproducible **OS** and Python runtime across local machines and CI.   |
| **Hydra**          | `>= 1.3.8`                       | Modular **YAML** configuration composition and command-line overrides. |
| **Pydantic**       | `>= 2.14` (strict v2)            | Strict runtime validation for configuration schemas.                   |
| **Pytest**         | `>= 8.x`                         | Automated unit test runner for local checks and CI gates.              |
| **Ruff**           | Latest stable                    | Fast Python linter and code formatter.                                 |
| **GitHub Actions** | Managed runner (`ubuntu-latest`) | Automated **CI/CD** execution on every pull request.                   |

---

## 6. Verification and Acceptance Criteria (Definition of Done)

`P1-S01` is complete when **all** six criteria below pass:

- [ ] **Clean Local Setup:** On a fresh clone, `uv sync --frozen` completes on Python 3.12 with zero errors.
- [ ] **Passing Smoke Run:** `uv run python scripts/smoke_check.py` resolves `configs/config.yaml`, passes Pydantic v2 validation, and prints the seed, config hash, and Git **SHA**.
- [ ] **Determinism Verified:** `tests/test_seed.py` confirms identical NumPy arrays across repeated calls with the same seed.
- [ ] **Container Parity:** `docker build -f docker/Dockerfile.base -t samav-base .` succeeds and `docker run --rm samav-base pytest` passes $100\%$.
- [ ] **Data & Secret Guard:** Creating dummy `.dat`, `.parquet`, and `.env` files inside `data/` or root does not appear as untracked in `git status`.
- [ ] **CI Enforcement Verified:** GitHub Actions runs green on a clean PR and fails visibly when a test or lint rule is intentionally broken.

---

## 7. Technical Risks and Guardrails

| Risk                               | Impact                                                         | Guardrail in `P1-S01`                                                                   |
| :--------------------------------- | :------------------------------------------------------------- | :-------------------------------------------------------------------------------------- |
| **Dependency Drift**               | Code works locally but breaks on **EC2** or CI runners.        | Commit `uv.lock`, pin Python `3.12.x`, and enforce `uv sync --frozen` in Docker and CI. |
| **Accidental Data or Secret Leak** | Licensed biosignals or **AWS** keys get pushed to Git history. | Strict `.gitignore` rules plus `tests/test_repo_hygiene.py`.                            |
| **Over-Engineering Day 0**         | Slows down `R1.1` with unused libraries and folders.           | Install only core Day-0 packages; add ML/cloud tools in later stories.                  |
| **Deprecated Schema APIs**         | Legacy Pydantic v1 code breaks under late-2026 packages.       | Enforce Pydantic `>= 2.14` strict v2 models from Day 0.                                 |

---

## 8. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition                                                                                    |
| :------------- | :---------------------------------------------------------------------------------------------------------- |
| **AWS**        | **Amazon Web Services** — cloud platform used for SAMAV's offline storage and compute.                      |
| **BCI**        | **Brain-Computer Interface** — system that measures and interprets brain signals (such as EEG).             |
| **CI**         | **Continuous Integration** — automated linting and testing on every code change.                            |
| **CI/CD**      | **Continuous Integration / Continuous Delivery** — automated code testing, validation gates, and packaging. |
| **CPU**        | **Central Processing Unit** — standard computer processor used for lightweight setup and tests.             |
| **DEAP**       | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset.         |
| **DoD**        | **Definition of Done** — checklist of required criteria to close a feature story.                           |
| **DVC**        | **Data Version Control** — tool used to version datasets and embeddings outside Git.                        |
| **EC2**        | **Elastic Compute Cloud** — virtual server instances on AWS used for tracking and training.                 |
| **EOL**        | **End of Life** — date when a software version stops receiving official security updates.                   |
| **FR**         | **Functional Requirement** — specific capability or behavior a feature must deliver.                           |
| **GPU**        | **Graphics Processing Unit** — specialized processor used for deep learning in later stories.               |
| **ML**         | **Machine Learning** — statistical algorithms that learn predictive patterns from data.                     |
| **MLOps**      | **Machine Learning Operations** — automated practices for versioning, testing, and tracking ML systems.     |
| **ONNX**       | **Open Neural Network Exchange** — portable model format used for on-device runtime in later phases.        |
| **OS**         | **Operating System** — underlying system software (such as Linux) inside a container or host.               |
| **PR**         | **Pull Request** — proposed code change reviewed and tested by CI before merging into `main`.               |
| **R&D**        | **Research and Development** — offline scientific modeling and validation work.                             |
| **S3**         | **Simple Storage Service** — AWS object storage hosting versioned datasets and artifacts.                   |
| **SAMAV**      | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system.       |
| **SHA**        | **Secure Hash Algorithm** — unique commit identifier string produced by Git (e.g., `a1b2c3d`).              |
| **YAML**       | **YAML Ain't Markup Language** — human-readable configuration file format used by Hydra and GitHub Actions. |
