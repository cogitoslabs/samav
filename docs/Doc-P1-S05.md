# P1-S05: Track A vs. Track B Leakage Verification

## Plain-Language Overview

`P1-S05` empirically proves two things in one command: (1) SAMAV's automated leakage gate (`assert_no_leakage` from `P1-S04`) immediately catches and blocks segment-level data leakage, and (2) allowing overlapping windows from the same trial to leak across train and test sets artificially inflates accuracy.

To demonstrate this without waiting for heavy downstream feature pipelines (`P1-S06`), `P1-S05` runs a fast, deterministic pure-NumPy **CPU probe** (`StandardScaler` fit on train only + `LogisticRegression`) side by side on two evaluation protocols for both **Valence** and **Arousal**:
- **Track A (Leaky Segment Split):** A strictly quarantined, in-memory $k=5$ `StratifiedKFold` split over `window_id` rows that ignores `subject_id`, `stimulus_id`, and `trial_idx`—reproducing the leaky protocol common in published DEAP papers.
- **Track B (Bi-Disjoint Split):** The frozen, leak-free `bi_disjoint.parquet` split from `P1-S04` where test folds contain simultaneously unseen subjects and unseen stimuli.

The pipeline persists a Pydantic-validated `track_ab_report.json` with gate verdicts, side-by-side metrics, and the **Leakage Inflation Gap** ($\Delta \text{Acc}$, $\Delta \text{AUROC}$), logs optional runs to `dev` MLflow (`samav-leakage-audit`), provides read-only verification via `samav audit verify`, and visualizes results on **SAMAV Workbench Page 3** (`03_leakage_audit.py`).

### Glossary

| Term / Tool | Plain-Language Meaning |
| :--- | :--- |
| **Track A (Leaky Split)** | Quarantined in-memory random window-level `StratifiedKFold` ($k=5$, stratified on `valence_bin`) generated in `src/samav/audit/leaky_split.py`. Deliberately ignores `subject_id`, `stimulus_id`, and `trial_idx` and is never written to `data/splits/`. |
| **Track B (Bi-Disjoint Split)** | Clean evaluation split read from `data/splits/<dataset>/bi_disjoint.parquet` (`P1-S04`), where `train`, `val`, and `test` have zero overlapping subjects, stimuli, trials, or windows. |
| **CPU Probe (`probe.py`)** | Fast, pure-NumPy feature extractor computing $2C$ features per window (per-channel log-variance + per-channel mean absolute first difference; $68$ features for DEAP's $34$ channels), evaluated with fold-local `StandardScaler` and `LogisticRegression`. |
| **Leakage Inflation Gap ($\Delta \text{Acc}$, $\Delta \text{AUROC}$)** | Difference between leaky Track A and clean Track B out-of-fold scores ($\text{Track A} - \text{Track B}$). `leakage_inflation_detected` is `true` when $\Delta \text{Acc} > \text{min\_inflation\_delta\_acc}$ (`0.05` default) on Valence or Arousal. |
| **`track_ab_report.json`** | Strict Pydantic v2 (`TrackABReport`) JSON report recording provenance, `manifest_sha256`, `bi_disjoint_split_sha256`, gate verdicts, side-by-side metrics, and self-consistent deltas. |
| **`assert_no_leakage`** | `P1-S04` verification gate in `src/samav/splits/verifier.py` expected to raise `LeakageError` on Track A (`track_a_gate_caught_leak == true`) and pass on Track B (`track_b_gate_passed == true`). |
| **Leakage Audit UI (`03_leakage_audit.py`)** | Page 3 of the **SAMAV Workbench** (`samav ui`) displaying Track A/B gate verdict banners, 4 inflation KPI cards, and grouped Plotly comparison bar charts. |

---

## Architecture & Implemented Components

### Package Layering, Hard Quarantine & Boundary Enforcement (`tests/test_boundaries.py`)

`tests/test_boundaries.py` enforces AST and subprocess runtime import isolation across the `audit` package:

1. **Hard Quarantine (`src/samav/audit/leaky_split.py`):**
   - Across all Python files in `src/` and `scripts/`, `samav.audit.leaky_split` may **only** be imported by `src/samav/audit/pipeline.py`.
   - `src/samav/audit/__init__.py` never exports `leaky_split`; `src/samav/splits/` is forbidden from importing `samav.audit`; Track A splits live strictly in memory and are never written to `data/splits/`.
2. **Audit Layer Isolation (`src/samav/audit/*.py`):**
   - `src/samav/audit/schemas.py`: allowed imports are stdlib, `pydantic`, and `samav.config.schema` only (verified via `audit_schemas_probe` subprocess isolation test).
   - `leaky_split.py`, `probe.py`, and `pipeline.py`: forbidden imports are `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow` (must use `samav.tracking.mlflow_client`), `streamlit`, `plotly`, `typer`, `pandas`, `scripts`, and `tests`.
3. **Module Inventory:**
   - `pyproject.toml` & `uv.lock` — Declares `"scikit-learn>=1.6,<2.0"` in `[project].dependencies` and adds `"sklearn"`, `"sklearn.*"` to `[[tool.mypy.overrides]]`.
   - `configs/config.yaml` & `configs/audit/leakage.yaml` — Adds `- audit: leakage` to Hydra defaults with `AuditConfig` defaults (`seed: ${seed}`, `track_a_folds: 5`, `probe_max_iter: 500`, `probe_log_var_epsilon: 1.0e-8`, `min_inflation_delta_acc: 0.05`, `audits_subdir: audits`, `synthetic_audits_subdir: synthetic/audits`, `mlflow_experiment_name: samav-leakage-audit`).
   - `src/samav/errors.py` & `src/samav/config/schema.py` — Adds `AuditError(SamavError)`, `AuditConfig`, and optional `SamavConfig.audit: AuditConfig | None = None`.
   - `src/samav/data/adapters/deap_synthetic.py` — Adds deterministic subject-specific EEG channel valence modulation, per-trial EEG channel gain, and multiplicative per-trial EDA phasic scaling so offline CI reproduces Track A trial memorization ($\Delta \text{Acc}_{\text{valence}} > 0.05$).
   - `src/samav/audit/__init__.py` & `schemas.py` — Exports public API (lazy-loading pipeline symbols via `__getattr__`) and defines strict Pydantic v2 models (`TrackMetrics`, `TargetTrackComparison`, `TrackABReport`, `AuditVerificationResult`).
   - `src/samav/audit/leaky_split.py` — `generate_leaky_track_a_split()` partitioning `window_id` rows into $k$ stratified buckets (`test = B_f`, `val = B_{(f+1) mod k}`, `train = remaining`).
   - `src/samav/audit/probe.py` — `extract_probe_dataset()` ($2C$ pure-NumPy features from canonical `signals/*.npz`) and `evaluate_track_probe()` (fold-local `StandardScaler` + `LogisticRegression` pooled across test folds).
   - `src/samav/audit/pipeline.py` — `AuditPipelineRequest`, `AuditPipelineResult`, `resolve_audit_config()`, `resolve_audit_roots()`, `run_track_ab_audit_pipeline()`, and `verify_track_ab_report()`.
   - `src/samav/cli/main.py` — Registers `samav audit leakage <dataset>` and `samav audit verify <dataset>`.
   - `src/samav/ui/app.py` & `src/samav/ui/pages/03_leakage_audit.py` — Updates Workbench home info banner and implements Page 3 (`Track A vs. Track B Leakage Audit`).
   - `.gitignore` & `.github/workflows/ci.yml` — Gitignores `data/audits/` and adds synthetic `samav audit leakage` + `samav audit verify` smoke checks to CI.

### Security, Bounds & Defensive Validation

- **Symlink & Path-Traversal Guards:** Rejects symlinks on `processed_dir`, `splits_dir`, `audits_dir`, `signals/`, individual `.npz` files, `bi_disjoint.parquet`, and `track_ab_report.json`. Enforces `signal_path` regex `^signals/[A-Za-z0-9._-]+\.npz$` and `resolved.is_relative_to(processed_dir.resolve())`.
- **Safe Deserialization & Byte Caps:** Loads `.npz` files with `np.load(..., allow_pickle=False)` and enforces `max_windows` (`500000`), `max_npz_bytes` (`268435456` / 256 MiB), `max_report_json_bytes` (`1048576` / 1 MiB), `max_manifest_bytes`, and `max_split_parquet_bytes`.
- **Concurrency, Atomicity & Tamper Detection:** Acquires sibling lock `.<dataset>.audit.lock` via `pipeline_lock`, writes `track_ab_report.json` atomically via sibling temp file + `os.replace`, and validates delta arithmetic, `leakage_inflation_detected`, `passed`, and live `bi_disjoint.parquet` SHA-256 on `samav audit verify`.

### Environment Variables & Concrete Default Paths

Default local paths relative to `SAMAV_DATA_DIR` (`./data`) for `dataset="deap"`:
- Real processed input: `data/processed/deap/manifest.parquet` & `data/processed/deap/signals/*.npz`
- Real split input: `data/splits/deap/bi_disjoint.parquet`
- Real audit output: `data/audits/deap/track_ab_report.json`
- Synthetic processed input: `data/synthetic/processed/deap/manifest.parquet` & `data/synthetic/processed/deap/signals/*.npz`
- Synthetic split input: `data/synthetic/splits/deap/bi_disjoint.parquet`
- Synthetic audit output: `data/synthetic/audits/deap/track_ab_report.json`
- Sibling pipeline lockfile: `data/audits/.deap.audit.lock` (real) or `data/synthetic/audits/.deap.audit.lock` (synthetic)

`P1-S05` introduces no new `.env.example` keys; it reuses the existing root/paths/tracking variables below:

| Exact Variable Name | Default / Fallback | Scope (Local / Container / CI) | Notes |
| :--- | :--- | :--- | :--- |
| `SAMAV_DATA_DIR` | `./data` (`${paths.root_dir}/data`) | Local CLI, UI & CI (`configs/paths/local.yaml`) | Base directory for `processed/`, `splits/`, `audits/`, and `synthetic/`. |
| `SAMAV_ROOT_DIR` | `.` | Local CLI, UI & CI (`configs/paths/local.yaml`) | Fallback parent when `SAMAV_DATA_DIR` is unset. |
| `SAMAV_SEED` | `42` | Local CLI, UI & CI (`configs/config.yaml`) | Single source of truth inherited by `configs/audit/leakage.yaml` via `seed: ${seed}`. |
| `SAMAV_GIT_SHA` | Empty in `.env.example` / `docker/Dockerfile.base` (`ARG SAMAV_GIT_SHA=""`) | Local CLI, UI, Container (`docker/Dockerfile.base`) & CI (`GITHUB_SHA` fallback) | Optional 7–40 char hex git SHA override recorded in `track_ab_report.json`. |
| `SAMAV_ENV` | `dev` | Local CLI, UI (`03_leakage_audit.py` Real scope without Skip Cloud), Container & CI | Tracking environment tag in `configs/tracking/mlflow.yaml`, validated on config load. |
| `SAMAV_MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` | Local CLI, UI (`03_leakage_audit.py` Real scope without Skip Cloud), Container & CI | MLflow tracking server URI for logging `audit-track-ab-<dataset>` runs. |
| `SAMAV_MLFLOW_EXPERIMENT` | `samav-phase1` | Local CLI, UI, Container & CI (`configs/tracking/mlflow.yaml`) | Global tracking default; `audit/pipeline.py` overrides `experiment_name` per run to `audit.mlflow_experiment_name` (`samav-leakage-audit`). |
| `SAMAV_MODEL_ALIAS` | `candidate` | Local CLI, UI, Container & CI (`load_config()`) | Tracking config alias validated on config load. |
| `SAMAV_MLFLOW_TIMEOUT_SEC` | `30` | Local CLI, UI, Container & CI (`load_config()`) | HTTP request timeout (`1`–`300` s) for MLflow API calls. |

### CLI Exit Codes & SAMAV Workbench UI Contract

- **`samav audit leakage <dataset>`** / **`samav audit verify <dataset>`**:
  - Exit `0`: `report.passed == True` (`track_a_gate_caught_leak == True`, `track_b_gate_passed == True`, `leakage_inflation_detected == True`, zero errors), or `--dry-run` validated paths/manifest/split cleanly.
  - Exit `1`: Invalid `dataset` identifier, `SamavError` (`AuditError`, `LeakageError`, `ConfigValidationError`, `TrackingError`), `report.passed == False`, or `verify_track_ab_report()` failure.
- **SAMAV Workbench (`src/samav/ui/app.py` & `src/samav/ui/pages/03_leakage_audit.py`)**:
  - Home page (`app.py`): Title `"SAMAV Workbench"`; info banner: `Select **01 DEAP Inspector**, **02 Split Auditor**, or **03 Leakage Audit** from the sidebar to inspect canonical DEAP data, leak-free evaluation splits, and Track A vs. Track B leakage verification.`
  - Page 3 (`03_leakage_audit.py`): Browser title `"Leakage Audit — SAMAV Workbench"`; page heading `"Track A vs. Track B Leakage Audit"`.
  - Sidebar `"Audit Controls"`:
    - `"Dataset"` selectbox: `["deap"]` (key `audit_dataset`).
    - `"Scope"` radio: `("Synthetic", "Real")`, defaults to `"Synthetic"` (key `audit_scope`).
    - `"Skip Cloud (MLflow)"` checkbox: defaults to `True` and `disabled=True` when `Scope == "Synthetic"` (`"Synthetic runs never log to MLflow."`), defaults to `False` when `Scope == "Real"` (key `audit_skip_cloud`).
    - `"Run Track A vs. Track B Audit"` primary button (key `audit_run_btn`).
  - Main Panel:
    - Gate Verdict Banner (2 columns): Track A card (`"Track A (Leaky Segment Split) — BLOCKED"` / `"Track A (Leaky Segment Split) — GATE MISSED"`) and Track B card (`"Track B (Bi-Disjoint Split) — PASS"` / `"Track B (Bi-Disjoint Split) — FAIL"` + `"Frozen Bi-Disjoint Split SHA-256"` code block).
    - Inflation Gap KPI Cards (4 columns): `"Valence Δ Accuracy"`, `"Valence Δ AUROC"`, `"Arousal Δ Accuracy"`, `"Arousal Δ AUROC"` (displays `"Artificial Inflation"` when $\Delta \text{Acc} > \text{min\_inflation\_delta\_acc}$, else `"Within Threshold"`).
    - Side-by-Side Comparison Charts (2 columns): Grouped Plotly bar charts for `"Valence: Track A vs. Track B"` and `"Arousal: Track A vs. Track B"` across `Accuracy`, `Macro-F1`, and `AUROC`.

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Parameter | Purpose | Why It Cannot Be Auto-Set | Where to Set / Update It |
| :--- | :--- | :--- | :--- |
| **Canonical `manifest.parquet` & `signals/*.npz` (`P1-S03`)** | Source windows, signal arrays, and binary labels (`valence_bin`, `arousal_bin`) read by `probe.py`. | Audit execution consumes an already-canonicalized dataset (`data/synthetic/processed/<dataset>/` or `data/processed/<dataset>/`). | Generate synthetic DEAP (`uv run samav data run deap --synthetic --subjects 4 --skip-cloud`) or real DEAP (`docs/Doc-P1-S03.md`). |
| **Frozen `bi_disjoint.parquet` (`P1-S04`)** | Track B evaluation split read from `data/splits/<dataset>/bi_disjoint.parquet` (or `data/synthetic/splits/<dataset>/bi_disjoint.parquet`). | `P1-S05` audits the frozen `P1-S04` split rather than generating splits itself. | Run `uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc` (or real splits per `docs/Doc-P1-S04.md`). |
| **Active MLflow Tracking Server (`SAMAV_MLFLOW_TRACKING_URI`)** | Logs real Track A vs. Track B metrics (`16` keys), tags, and `track_ab_report.json` to `samav-leakage-audit` when `--skip-cloud` and `--synthetic` are omitted. | Requires a running MLflow server on `http://127.0.0.1:5000` (or `SAMAV_MLFLOW_TRACKING_URI`); otherwise fails with `Connection refused`. | Open the SSM tunnel via `uv run python scripts/control_plane.py tunnel --env dev`, start a local MLflow server, or pass `--skip-cloud`. |
| **Optional `[ui]` Dependency Group** | Installs `streamlit` and `plotly` required for `uv run samav ui` (`03_leakage_audit.py`). | Kept optional so headless training/CI environments remain minimal. | Install via `uv sync --frozen --group ui`. |

### Option 1: Offline Quality Gate & Synthetic Leakage Audit (Zero Credentials)

1. **Sync dependencies** (including `ui` for the Workbench and `03_leakage_audit.py` `AppTest` suite):
   ```bash
   uv sync --frozen --group ui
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
3. **Ensure 4-subject synthetic DEAP data and splits exist** (skip if already generated):
   ```bash
   uv run samav data run deap --synthetic --subjects 4 --skip-cloud
   uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
   ```
4. **Run and verify the synthetic Track A vs. Track B leakage audit:**
   ```bash
   uv run samav audit leakage deap --synthetic --skip-cloud
   uv run samav audit verify deap --synthetic
   uv run samav audit verify deap --synthetic --format json
   ```
5. **(Optional) Inspect results visually in the SAMAV Workbench** (`http://127.0.0.1:8501`, select **03 Leakage Audit** in the sidebar):
   ```bash
   uv run samav ui
   ```

### Option 2: Real DEAP — Offline Leakage Audit & Verification

Once `data/processed/deap/manifest.parquet` (`P1-S03`) and `data/splits/deap/bi_disjoint.parquet` (`P1-S04`) exist:

1. **Preview validation without running the probe or writing files (`--dry-run`):**
   ```bash
   uv run samav audit leakage deap --skip-cloud --dry-run
   ```
2. **Run Track A vs. Track B audit and write `data/audits/deap/track_ab_report.json`:**
   ```bash
   uv run samav audit leakage deap --skip-cloud
   ```
   - Optionally override Hydra config values (e.g., fold count or inflation threshold):
     ```bash
     uv run samav audit leakage deap -o audit.track_a_folds=5 -o audit.min_inflation_delta_acc=0.05 --skip-cloud
     ```
3. **Run read-only verification against schema, delta math, and live `bi_disjoint.parquet` SHA-256:**
   ```bash
   uv run samav audit verify deap
   ```

### Option 3: Real DEAP — Automated Cloud Workflow (MLflow Logging to `dev`)

Use `scripts/control_plane.py` for zero-manual-lookup SSM tunneling to the `dev` MLflow tracking server:

1. **Start the `dev` control plane EC2 instance (if stopped) and open the MLflow SSM tunnel in Terminal 1:**
   ```bash
   uv run python scripts/control_plane.py start --env dev
   uv run python scripts/control_plane.py tunnel --env dev
   ```
2. **Terminal 2 — Run the audit with MLflow logging (`audit-track-ab-deap` run in `samav-leakage-audit`):**
   ```bash
   uv run samav audit leakage deap
   uv run samav audit verify deap
   ```
3. **Stop the `dev` control plane EC2 instance when finished:**
   ```bash
   uv run python scripts/control_plane.py stop --env dev
   ```

---

## Verification Results

Recorded from `.sdlc/test_results/P1-S05.md`:

- **`uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest`**: **PASS** (exit code `0`):
  - `uv run ruff format --check .`: **60 files already formatted**
  - `uv run ruff check .`: **All checks passed**
  - `uv run mypy`: **Success: no issues found in 65 source files** (`strict = true`, `pydantic.mypy`)
  - `uv run pytest`: **166 passed, 1 skipped, 1 warning** (targeted `P1-S05` suite: **4 passed, 1 skipped** across `tests/test_track_ab_audit.py` and `tests/test_ui_leakage_audit.py`; the single skip at `tests/test_track_ab_audit.py:349` occurs only on Windows without elevated symlink privileges after assertions 1–4 in `test_negative_tampering_oversize_and_symlink_guards` pass; 100% offline with synthetic DEAP fixtures, `_FakeTrackingBackend`, and `streamlit.testing.v1.AppTest`).

---

## Files Added / Changed in `P1-S05`

Verified against `git diff --name-only ca483ca..HEAD` (excluding `.sdlc/` governance logs/state):

- **Dependencies, Config, CI & Hygiene:** `pyproject.toml`, `uv.lock`, `.gitignore`, `.github/workflows/ci.yml`, `configs/config.yaml`, `configs/audit/leakage.yaml`
- **Errors, Config Schema & Synthetic Signal Autocorrelation:** `src/samav/errors.py`, `src/samav/config/schema.py`, `src/samav/data/adapters/deap_synthetic.py`
- **Leakage Audit Package (`src/samav/audit/`):** `src/samav/audit/__init__.py`, `schemas.py`, `leaky_split.py`, `probe.py`, `pipeline.py`
- **CLI & SAMAV Workbench UI:** `src/samav/cli/main.py`, `src/samav/ui/app.py`, `src/samav/ui/pages/03_leakage_audit.py`
- **Tests (`tests/`):** `tests/test_boundaries.py`, `tests/test_repo_hygiene.py`, `tests/test_track_ab_audit.py`, `tests/test_ui_leakage_audit.py`
- **Specs, Docs & Change Log:** `docs/Doc-P1-S05.md`, `.specs/current-feature.md`, `.specs/features/FS/FS-P1-S05.md`, `.specs/features/TS/TS-P1-S05.md`, `.guidelines/changes.md`

---

## Limitations & Known Issues

1. **Real DEAP Artifacts Required for Non-Synthetic Audits:** Running `samav audit leakage deap` without `--synthetic` requires `data/processed/deap/` (`P1-S03`) and `data/splits/deap/bi_disjoint.parquet` (`P1-S04`), which are not bundled in Git due to the DEAP EULA.
2. **Minimum Fold & Class Requirements:** Track A requires `track_a_folds >= 3` and at least `track_a_folds` windows in each binary `valence_bin` class (`{0, 1}`), while `evaluate_track_probe()` requires both classes (`0` and `1`) in every training fold and in pooled test predictions to compute AUROC.
3. **Standalone `track_ab_report.json` Verification Warning:** When `bi_disjoint.parquet` is absent during `samav audit verify`, verification succeeds with a warning (`verified report standalone without live split SHA check`) instead of failing, unless `bi_disjoint.parquet` is present and its SHA-256 differs from the report.
4. **Windows Symlink Test Skip:** The symlink `.npz` sub-case in `tests/test_track_ab_audit.py` is skipped on Windows hosts lacking developer/admin symlink privileges; full symlink guard coverage runs on Linux CI.
5. **Deferred Phase 1 Scope:** Full classical baselines (**rPSD**, **DE**, Riemannian covariance, **NeuroKit2** HRV/EDA, and **LightGBM**) (`P1-S06`), paired subject-level bootstrap 95% confidence intervals (`P1-S12`), and the **MAHNOB-HCI** cross-dataset audit (`P1-S14`) are deferred to subsequent stories.
