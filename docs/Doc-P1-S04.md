# P1-S04: Leak-Free Split Engine & CI Leakage Gate

## Plain-Language Overview

`P1-S04` guarantees that no model in SAMAV ever cheats via data leakage across subjects, video stimuli, or overlapping signal windows. It reads any canonical `manifest.parquet` (such as DEAP from `P1-S03` or future `MAHNOB-HCI` from `P1-S14`) and deterministically generates immutable, long-format Parquet split manifests for three **LibEER-compatible** evaluation protocols: **LOSO** (unseen subjects), **LSO** (unseen stimuli), and **Bi-Disjoint** (simultaneously unseen subjects and stimuli, with an explicit cross-strip `excluded` buffer).

Every fold carves a strictly disjoint inner validation (`val`) split inside the training pool so downstream checkpoint selection (`V_K`) never peeks at `test`. An automated leakage gate (`assert_no_leakage`) validates window disjointness, trial integrity, protocol disjointness, non-empty roles, binary class balance, and canonical row-sorted **SHA-256** reproducibility digests before atomically persisting outputs, logging optional summaries to `dev` MLflow, and surfacing interactive heatmaps on **SAMAV Workbench Page 2** (`02_split_auditor.py`).

### Glossary

| Term / Tool | Plain-Language Meaning |
| :--- | :--- |
| **LOSO (`loso.parquet`)** | **Leave-One-Subject-Out** (subject-disjoint) $k$-fold split (`k=5` default, `loso_folds=32` supported). Zero `subject_id` overlap across `train`, `val`, and `test`. |
| **LSO (`lso.parquet`)** | **Leave-Stimulus-Out** (stimulus-disjoint) $k$-fold split (`k=5` default). Zero `stimulus_id` overlap across `train`, `val`, and `test`. |
| **Bi-Disjoint (`bi_disjoint.parquet`)** | Simultaneous **Subject + Stimulus** disjoint split (`diagonal` mode emits $K$ folds; `full_grid` mode emits $K^2$ folds). Rows sharing either a `test`/`val` subject or stimulus are labeled `excluded` so active roles never overlap. |
| **Inner `val` Split** | A disjoint validation group (`(f + 1) mod k`) carved strictly from non-test entities so checkpoint selection (`V_K`) never touches `test`. |
| **`assert_no_leakage`** | Hard Python verification gate in `src/samav/splits/verifier.py` that raises `LeakageError` if any window, trial, subject, stimulus, coverage, empty-role, or class-balance invariant fails. |
| **Canonical `split_sha256`** | Deterministic SHA-256 hex digest computed over rows sorted by `(protocol, fold_id, window_id)` as UTF-8 lines (`protocol,fold_id,window_id,role\n`), guaranteeing bit-identical reproducibility across OSes and Parquet writers. |
| **`split_audit.json`** | Pydantic v2 (`SplitAuditReport`) JSON summary recording manifest/split SHA-256 digests, leak counts, per-fold class/quadrant distributions, DVC status, and git/config provenance. |
| **Audit-Column Isolation** | Structural safeguard ensuring `generator.py` reads only `("window_id", "subject_id", "stimulus_id", "trial_idx")` and `verifier.py` reads only non-audit columns—never touching `audit_*` peer-concordance fields. |
| **Split Auditor (`02_split_auditor.py`)** | Page 2 of the **SAMAV Workbench** (`samav ui`) displaying green/red leakage gate cards, an interactive Subject × Stimulus Plotly heatmap, and fold class-balance proportions. |

---

## Architecture & Implemented Components

### Package Layering & Boundary Enforcement (`tests/test_boundaries.py`)

`tests/test_boundaries.py` enforces AST and subprocess runtime import isolation across the new modules:

1. **Shared Utility Layer (`src/samav/utils/locking.py`):**
   - Extracts cross-platform `O_CREAT | O_EXCL` file locking (`pipeline_lock`, `try_recover_stale_lock`, `is_same_host_pid_alive`) with bounded timeout and stale-lock TTL / dead same-host PID recovery. Allowed imports: stdlib and `samav.errors` only. Refactored `src/samav/data/pipeline.py` to reuse it.
2. **Core Split Layer (`src/samav/splits/schemas.py`, `generator.py`, `verifier.py`):**
   - Pure NumPy (`2.5.5`) + PyArrow (`26.0.1`) + Pydantic v2 (`2.14.4`) implementation—no `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `pandas`, `sklearn`, `streamlit`, `plotly`, or `typer` imports.
   - `assert_no_leakage()` additionally accepts duck-typed `pandas.DataFrame` inputs via `pyarrow.Table.from_pandas(..., preserve_index=False)`.
3. **Orchestrator Layer (`src/samav/splits/pipeline.py`):**
   - Acquires a true sibling lockfile (`.<dataset>.splits.lock` outside `splits_dir`), validates `manifest.parquet`, generates and verifies all configured protocols in a sibling staging directory (`.<dataset>.staging-<uuid>/`), atomically swaps the whole `splits_dir` via sibling backup rename, checks `dvc status` post-swap (unless `--skip-dvc`), and optionally logs tags/metrics/artifact to MLflow via `samav.tracking.mlflow_client`.
4. **Module Inventory:**
   - `configs/config.yaml` & `configs/splits/default.yaml` — Adds `- splits: default` and `SplitsConfig` defaults (`seed: ${seed}`, `k_folds: 5`, `bi_disjoint_mode: diagonal`, `protocols: [loso, lso, bi_disjoint]`, `require_both_classes: true`).
   - `src/samav/errors.py` — Adds `SplitGenerationError(SamavError)` and `LeakageError(SamavError)`.
   - `src/samav/config/schema.py` — Adds `SplitProtocol`, `BiDisjointMode`, `SplitsConfig`, and optional `SamavConfig.splits: SplitsConfig | None = None`.
   - `src/samav/splits/__init__.py` & `schemas.py` — Exports public API and defines `SPLIT_ARROW_SCHEMA` (`protocol: string`, `fold_id: int32`, `window_id: int64`, `role: string`, zstd-compressed) plus strict Pydantic v2 audit/UI models (`SplitRow`, `RoleClassStats`, `FoldAuditSummary`, `ProtocolAuditSummary`, `SplitAuditReport`, `FoldHeatmapData`).
   - `src/samav/splits/generator.py` — `partition_groups()` (`np.random.SeedSequence(seed).spawn(2)` for independent subject/stimulus permutations) and `generate_protocol_split()`.
   - `src/samav/splits/verifier.py` — `assert_no_leakage()`, `compute_split_sha256()`, `load_manifest_for_splits()`, `verify_splits_dir()`, `build_fold_heatmap_data()`, `compute_fold_class_balance()`, and `build_fold_inspection_view()`.
   - `src/samav/splits/pipeline.py` — `SplitsPipelineRequest`, `SplitsPipelineResult`, `resolve_splits_config()`, `resolve_split_roots()`, and `run_splits_pipeline()`.
   - `src/samav/cli/main.py` — Registers `samav splits generate <dataset>` and `samav splits verify <dataset>`.
   - `src/samav/ui/app.py` & `src/samav/ui/pages/02_split_auditor.py` — Updates Workbench home prompt and implements Page 2 (`Leak-Free Split Auditor`).
   - `dvc.yaml`, `.gitignore`, & `.github/workflows/ci.yml` — Adds the `splits` DVC stage, gitignores `data/splits/`, and runs synthetic `samav splits generate` / `verify` in CI.

### Security, Bounds & Defensive Validation

- **Strict `k` Bounds (No Silent Clamping):** `partition_groups()` enforces `3 <= k <= N_entities` and raises `SplitGenerationError` on shortfalls (e.g., running default `k=5` on a 4-subject synthetic manifest requires `--k-folds 4`).
- **Symlink & Path-Traversal Guards:** `dataset` is validated against `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`. `manifest.parquet`, `<protocol>.parquet`, `split_audit.json`, `processed_dir`, and `splits_dir` reject symlinks. `splits_subdir` (`splits`) and `synthetic_splits_subdir` (`synthetic/splits`) must be distinct safe relative POSIX paths.
- **Byte Caps & Stale-File Rejection:** `SplitsConfig` bounds `max_split_parquet_bytes` (`5242880` bytes / 5 MiB), `max_manifest_bytes` (`2097152` bytes / 2 MiB; overridden by `DatasetConfig.max_manifest_bytes` when `config.dataset` is present), and `max_audit_json_bytes` (`2097152` bytes). `verify_splits_dir()` rejects unexpected `*.parquet` files in `splits_dir` and flags hash tampering against `split_audit.json` or upstream `manifest.parquet` SHA-256 drift.

### Environment Variables & Concrete Default Paths

Default local paths relative to `SAMAV_DATA_DIR` (`./data`) for `dataset="deap"`:
- Real processed input manifest: `data/processed/deap/manifest.parquet`
- Real split outputs directory: `data/splits/deap/` (`loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`, `split_audit.json`)
- Synthetic processed input manifest: `data/synthetic/processed/deap/manifest.parquet`
- Synthetic split outputs directory: `data/synthetic/splits/deap/` (`loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`, `split_audit.json`)
- Sibling pipeline lockfile: `data/splits/.deap.splits.lock` (real) or `data/synthetic/splits/.deap.splits.lock` (synthetic)

`P1-S04` introduces no new `.env.example` keys; split generation and optional MLflow pre-registration use the existing root/paths/tracking variables below:

| Exact Variable Name | Default / Fallback | Scope (Local / Container / CI) | Notes |
| :--- | :--- | :--- | :--- |
| `SAMAV_DATA_DIR` | `./data` (`${paths.root_dir}/data`) | Local CLI, UI & CI (`configs/paths/local.yaml`) | Base directory for `processed/`, `splits/`, and `synthetic/splits/`. |
| `SAMAV_ROOT_DIR` | `.` | Local CLI, UI & CI (`configs/paths/local.yaml`) | Fallback parent when `SAMAV_DATA_DIR` is unset. |
| `SAMAV_SEED` | `42` | Local CLI, UI & CI (`configs/config.yaml`) | Single source of truth inherited by `configs/splits/default.yaml` via `seed: ${seed}`. |
| `SAMAV_GIT_SHA` | Empty in `.env.example` / `docker/Dockerfile.base` (`ARG SAMAV_GIT_SHA=""`) | Local CLI, UI, Container (`docker/Dockerfile.base`) & CI (`GITHUB_SHA` fallback in `src/samav/utils/provenance.py`) | Optional explicit 7–40 char hex git SHA override recorded in `split_audit.json`. |
| `SAMAV_ENV` | `dev` | Local CLI, UI (`02_split_auditor.py` Real scope without Skip Cloud), Container & CI (`load_config()`) | Tracking environment tag in `configs/tracking/mlflow.yaml`, validated on config load. |
| `SAMAV_MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` | Local CLI, UI (`02_split_auditor.py` Real scope without Skip Cloud), Container & CI (`load_config()`) | MLflow server URI for logging `splits-<dataset>` runs. |
| `SAMAV_MLFLOW_EXPERIMENT` | `samav-phase1` | Local CLI, UI (`02_split_auditor.py` Real scope without Skip Cloud), Container & CI (`load_config()`) | Target MLflow experiment name. |
| `SAMAV_MODEL_ALIAS` | `candidate` | Local CLI, UI, Container & CI (`load_config()` / `configs/tracking/mlflow.yaml`) | Tracking config alias validated on config load. |
| `SAMAV_MLFLOW_TIMEOUT_SEC` | `30` | Local CLI, UI, Container & CI (`load_config()` / `configs/tracking/mlflow.yaml`) | HTTP request timeout (`1`–`300` s) for MLflow API calls, validated on config load. |

### CLI Exit Codes & SAMAV Workbench UI Contract

- **`samav splits generate <dataset>`** / **`samav splits verify <dataset>`**:
  - Exit `0`: All configured protocols passed `assert_no_leakage` (`audit_report.passed == True`), or `--dry-run` validated the manifest and fold counts cleanly.
  - Exit `1`: Invalid `dataset` identifier, `SamavError` (`SplitGenerationError`, `LeakageError`, `ConfigValidationError`, `TrackingError`), or `audit_report.passed == False`.
- **SAMAV Workbench (`src/samav/ui/app.py` & `src/samav/ui/pages/02_split_auditor.py`)**:
  - Home page (`app.py`): Title `"SAMAV Workbench"`; info banner: `Select **01 DEAP Inspector** or **02 Split Auditor** from the sidebar to inspect canonical DEAP data and leak-free evaluation splits.`
  - Page 2 (`02_split_auditor.py`): Browser title `"Split Auditor — SAMAV Workbench"`; page heading `"Leak-Free Split Auditor"`.
  - Sidebar `"Split controls"`:
    - `"Dataset"` selectbox: auto-discovered from `data/processed/*` and `data/synthetic/processed/*` (`"deap"` ordered first, falling back to `["deap"]`).
    - `"Scope"` radio: `("Synthetic", "Real")`, default `"Synthetic"`.
    - `"Fold count (k)"` number input: `min_value=3`; when a manifest exists with `available_subjects >= 3`, `max_value=min(64, available_subjects)` and initialized to `min(splits_cfg.k_folds, available_subjects)` (shows info banner `"Detected <N> subjects (< default k=<k_folds>); fold count initialized to k=<default_k>."` when `available_subjects < splits_cfg.k_folds`); otherwise falls back to `max_value=64` and `splits_cfg.k_folds` (`5`).
    - `"Skip Cloud (MLflow)"` checkbox: default `True` for `"Synthetic"`, `False` for `"Real"`.
    - `"Generate & Verify Splits"` primary button.
  - Main Panel:
    - Three leakage gate cards (`"LOSO"`, `"LSO"`, `"BI_DISJOINT"`): green `PASS (<num_folds> folds)` or red `FAIL (<N> errors)`, `"Window / Trial leaks"`, `"Subject / Stimulus leaks"`, `DVC status` + `Size`, and `"Canonical SHA-256"` code block.
    - `"Protocol"` and `"Fold ID"` selectboxes driving the discrete 5-state Plotly heatmap (`"Absent"`, `"Excluded"`, `"Train"`, `"Val"`, `"Test"`) and `"Class Balance Proportions"` grouped bar chart (`"Valence=1"`, `"Arousal=1"`, `"HAHV"`, `"HALV"`, `"LAHV"`, `"LALV"` across `Train`, `Val`, `Test`).

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Parameter | Purpose | Why It Cannot Be Auto-Set | Where to Set / Update It |
| :--- | :--- | :--- | :--- |
| **Canonical `manifest.parquet` (`P1-S03`)** | Source window/subject/stimulus/label index read by `samav splits generate` and `verify`. | Split generation consumes an already-canonicalized dataset (`data/synthetic/processed/<dataset>/manifest.parquet` or `data/processed/<dataset>/manifest.parquet`). | Generate synthetic DEAP (`uv run samav data run deap --synthetic --subjects 4 --skip-cloud`) or real DEAP (`docs/Doc-P1-S03.md`). |
| **Active MLflow Tracking Server (`SAMAV_MLFLOW_TRACKING_URI`)** | Logs real split hashes, fold metrics, and `split_audit.json` to `samav-phase1` when `--skip-cloud` and `--synthetic` are omitted. | Requires a running MLflow server on `http://127.0.0.1:5000` (or `SAMAV_MLFLOW_TRACKING_URI`); otherwise fails with `Connection refused`. | Open the SSM tunnel via `uv run python scripts/control_plane.py tunnel --env dev`, start a local MLflow server, or pass `--skip-cloud`. |
| **AWS Credentials & `infra/bootstrap` / `dev` Terraform State (DVC Push Only)** | Required to push `data/splits/deap/` to the `dev` encrypted S3 DVC remote (`dvc push -r dev`). | Account IAM credentials and remote Terraform state are external to local split generation. | Local AWS CLI/env credentials; `scripts/control_plane.py sync-dvc --env dev` auto-resolves bucket/KMS outputs into `.dvc/config.local`. |
| **Optional `[ui]` and `[mlops]` Dependency Groups** | Installs `streamlit`/`plotly` for `samav ui` and `dvc`/`dvc-s3` for `dvc` commands. | Kept optional so headless training/CI environments remain minimal. | Install via `uv sync --frozen --group ui --group mlops`. |

### Option 1: Offline Quality Gate & Synthetic Split Smoke Check (Zero Credentials)

1. **Sync dependencies** (including `ui` for the Workbench and `mlops` for DVC validation):
   ```bash
   uv sync --frozen --group ui --group mlops
   ```
2. **Run formatting, lint, strict type-check, and the full test suite:**
   - **Linux / macOS (`bash`/`zsh`):**
     ```bash
     uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest
     ```
   - **Windows (PowerShell 5.1):**
     ```powershell
     uv run ruff format --check .
     if ($LASTEXITCODE -eq 0) { uv run ruff check . }
     if ($LASTEXITCODE -eq 0) { uv run mypy }
     if ($LASTEXITCODE -eq 0) { uv run pytest }
     ```
3. **Create a 4-subject synthetic DEAP manifest** (if not already present under `data/synthetic/processed/deap/`):
   ```bash
   uv run samav data run deap --synthetic --subjects 4 --skip-cloud
   ```
4. **Generate and verify leak-free synthetic splits (`k=4`):**
   ```bash
   uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
   uv run samav splits verify deap --synthetic --skip-dvc
   uv run samav splits verify deap --synthetic --skip-dvc --format json
   ```
5. **(Optional) Inspect splits visually in the SAMAV Workbench** (`http://127.0.0.1:8501`, select **02 Split Auditor** in the sidebar):
   ```bash
   uv run samav ui
   ```

### Option 2: Real DEAP — Offline Split Generation & Verification

Once `data/processed/deap/manifest.parquet` exists (`32` subjects, `5,120` windows from `P1-S03`):

1. **Preview validation without writing files (`--dry-run`):**
   ```bash
   uv run samav splits generate deap --skip-cloud --dry-run
   ```
2. **Generate `loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`, and `split_audit.json` under `data/splits/deap/`:**
   ```bash
   uv run samav splits generate deap --skip-cloud
   ```
   - To generate 32-fold leave-one-subject-out or 25-fold full-grid Bi-Disjoint splits via Hydra overrides:
     ```bash
     uv run samav splits generate deap -o splits.loso_folds=32 -o splits.bi_disjoint_mode=full_grid --skip-cloud
     ```
3. **Run read-only verification:**
   ```bash
   uv run samav splits verify deap
   ```

### Option 3: Real DEAP — Automated Cloud Workflow (DVC `dev` S3 Push + MLflow Pre-Registration)

Use `scripts/control_plane.py` for zero-manual-lookup DVC remote configuration and SSM tunneling (never look up or copy-paste bucket names or KMS ARNs manually):

1. **Preview and sync the `dev` DVC S3 remote** (reads `mlops_s3_bucket_name` and `kms_key_arn` from `infra/envs/dev` Terraform outputs into `.dvc/config.local`):
   ```bash
   uv run python scripts/control_plane.py sync-dvc --env dev --dry-run
   uv run python scripts/control_plane.py sync-dvc --env dev
   ```
2. **Start the `dev` control plane EC2 instance (if stopped) and open the MLflow SSM tunnel in Terminal 1:**
   ```bash
   uv run python scripts/control_plane.py start --env dev
   uv run python scripts/control_plane.py tunnel --env dev
   ```
3. **Terminal 2 — Generate splits with MLflow logging (`splits-deap` run in `samav-phase1`):**
   ```bash
   uv run samav splits generate deap
   ```
4. **Terminal 2 — Commit `splits` DVC state and push `data/splits/deap/` to the `dev` S3 remote** (`samav splits generate deap` ran outside `dvc repro` and already logged `split_audit.json` to MLflow, so `dvc commit splits` records `dvc.lock` and `.dvc/cache` without re-running `splits` or overwriting `split_audit.json`):
   ```bash
   uv run --frozen --group mlops dvc commit splits
   uv run --frozen --group mlops dvc status
   uv run --frozen --group mlops dvc push -r dev
   ```
5. **Stop the `dev` control plane EC2 instance when finished:**
   ```bash
   uv run python scripts/control_plane.py stop --env dev
   ```

### Option 4: Offline Reproducible DVC Pipeline (`dvc.yaml`)

Once `data/processed/deap/manifest.parquet` exists, validate or reproduce the `splits` stage offline (`uv run samav splits generate deap --skip-cloud --skip-dvc`; use `-s` to avoid re-running upstream `canonicalize_deap` if `data/processed/deap/` was generated outside DVC):

```bash
uv run --frozen --group mlops dvc dag
uv run --frozen --group mlops dvc stage list
uv run --frozen --group mlops dvc status
uv run --frozen --group mlops dvc repro -s splits
```

---

## Verification Results

Recorded from `.sdlc/test_results/P1-S04.md`:

- **`uv run ruff check . && uv run mypy && uv run pytest`**: **PASS** (exit code `0`):
  - `uv run ruff check .`: **All checks passed!**
  - `uv run mypy`: **Success: no issues found in 57 source files** (`strict = true`, `pydantic.mypy`)
  - `uv run pytest`: **159 passed, 0 failed, 1 warning** (single `SADeprecationWarning` from `mlflow` SQLAlchemy store in `tests/test_mlflow_client.py`; **20/20** verification matrix rows `T-1`..`T-20` passing, 100% offline with mocked MLflow `TrackingBackend` and `streamlit.testing.v1.AppTest`).

---

## Files Added / Changed in `P1-S04`

Verified against `git diff --name-only a1f9bde..HEAD` (excluding `.sdlc/` governance logs/state):

- **Config, DVC, CI & Hygiene:** `.github/workflows/ci.yml`, `.gitignore`, `configs/config.yaml`, `configs/splits/default.yaml`, `dvc.yaml`
- **Errors, Config Schema & Shared Locking:** `src/samav/errors.py`, `src/samav/config/schema.py`, `src/samav/utils/locking.py`, `src/samav/data/pipeline.py`
- **Split Engine, Leakage Gate & Orchestrator (`src/samav/splits/`):** `src/samav/splits/__init__.py`, `schemas.py`, `generator.py`, `verifier.py`, `pipeline.py`
- **CLI & SAMAV Workbench UI:** `src/samav/cli/main.py`, `src/samav/ui/app.py`, `src/samav/ui/pages/02_split_auditor.py`
- **Tests (`tests/`):** `tests/test_boundaries.py`, `tests/test_config_schema.py`, `tests/test_leakage_gate.py`, `tests/test_repo_hygiene.py`, `tests/test_splits_generator.py`, `tests/test_ui_split_auditor.py`
- **Specs, Docs & Change Log:** `docs/Doc-P1-S04.md`, `.specs/current-feature.md`, `.specs/features/FS/FS-P1-S04.md`, `.specs/features/TS/TS-P1-S04.md`, `.guidelines/changes.md`

---

## Limitations & Known Issues

1. **Real DEAP `manifest.parquet` Required for Real Splits:** `data/splits/deap/` and the `splits` stage in `dvc.yaml` depend on `data/processed/deap/manifest.parquet` (`P1-S03`), which is not bundled in Git due to the DEAP EULA; CI and offline developer checks run against `--synthetic --k-folds 4`.
2. **Minimum Entity Count (`k >= 3`) and No Silent Clamping:** Every fold requires at least 3 disjoint groups (`train`, `val`, `test`). Running default `k_folds: 5` on a 4-subject synthetic dataset intentionally raises `SplitGenerationError` unless `--k-folds 4` (or `-o splits.k_folds=4`) is passed explicitly.
3. **Strict Binary Class Balance (`require_both_classes: true`):** If a small dataset or unlucky partition produces a fold role missing class `0` or `1` for `valence_bin` or `arousal_bin`, `assert_no_leakage` fails loudly with `LeakageError` rather than mutating the locked seed; remediation requires adjusting `splits.seed`, reducing `k`, or setting `-o splits.require_both_classes=false` for non-standard ablations.
4. **DVC Directory Hash vs. Canonical `split_sha256`:** Because `data/splits/<dataset>/split_audit.json` stores volatile operational metadata (`generated_at_utc`, `git_sha`, `dvc_status`), regenerating splits changes the DVC directory hash; per-protocol `split_sha256` inside `split_audit.json` is the authoritative reproducibility digest.
5. **Deferred Phase 1 Scope:** Track A (leaky) vs. Track B (bi-disjoint) baseline comparisons (`P1-S05`), fold-local feature scaling and classical model training (`P1-S06`, `P1-S10`), pooled out-of-fold bootstrap CIs (`P1-S12`), and the `MAHNOB-HCI` adapter (`P1-S14`) are deferred to subsequent stories.
