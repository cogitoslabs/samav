# P1-S06: Classical EEG & Peripheral Baselines

## Plain-Language Overview

`P1-S06` is the final story of **SAMAV Release R1.1**. It establishes an honest, reproducible classical machine learning yardstick on **DEAP** across all three leak-free evaluation protocols (**LOSO**, **LSO**, and **Bi-Disjoint**) and all three binary targets (**Valence**, **Arousal**, and **Stress**). Every downstream deep foundation model in Releases **R1.2** and **R1.3** must statistically outperform these frozen baselines to pass **Gate 1**.

To make multi-protocol evaluation fast without introducing cross-window data leakage, `P1-S06` splits execution into two clean stages:
1. **Window-Local Feature Cache (`src/samav/features/`):** Computes strictly within-window EEG spectral features (**MNE-Python** bandpass + Welch PSD), EEG covariance matrices (**pyRiemann** Ledoit-Wolf SPD), and peripheral **PPG**/**EDA** features (**NeuroKit2**) **once** per `(manifest_sha256, feature_config_hash)` and caches them under `data/features/<dataset>/`.
2. **Fold-Local Training & Frozen OOF Predictions (`src/samav/baselines/`):** Loads the frozen `P1-S04` splits, verifies zero leakage via `assert_no_leakage`, and fits all cross-window transforms (`SimpleImputer`, `StandardScaler`, `TangentSpace`, and `LGBMClassifier`) **strictly inside each `role == "train"` fold** via `sklearn.pipeline.Pipeline` + `FeatureUnion`. Pooled out-of-fold test predictions are saved to `oof_predictions.parquet` (ready for `P1-S12` paired subject-level bootstrap 95% CI tests), metrics are summarized in `baseline_summary.json`, runs are logged to **MLflow** as a parent run with 27 nested child runs, and results are visualized on **SAMAV Workbench Page 4** (`04_classical_baselines.py`).

### Glossary

| Term / Library | Plain-Language Meaning |
| :--- | :--- |
| **rPSD (Relative Power Spectral Density)** | Fraction of total EEG band power ($1\text{--}45\text{ Hz}$) falling in each of 5 canonical bands ($\delta, \theta, \alpha, \beta, \gamma$) across 32 channels ($160$ features). |
| **DE (Differential Entropy)** | Log-variance spectral complexity $\frac{1}{2}\ln(2\pi e \sigma^2_{\text{band}})$ per channel and band ($160$ features; combined with rPSD for $320$ EEG spectral features). |
| **SPD / Ledoit-Wolf (`lwf`)** | $32 \times 32$ Symmetric Positive Definite EEG covariance matrices computed per window using `pyriemann.estimation.Covariances(estimator="lwf")`, with diagonal jitter (`cov_jitter_epsilon`) fallback if rank-deficient. |
| **Riemannian `TangentSpace`** | `pyriemann.tangentspace.TangentSpace(metric="riemann")` projects $32 \times 32$ SPD matrices into Euclidean tangent space using a reference geometric mean fit **strictly on `role == "train"`**. |
| **Peripheral Features (`NeuroKit2`)** | 8 per-window physiological features: 4 PPG HRV metrics (`HR_Mean`, `RMSSD`, `SDNN`, `pNN50`) and 4 EDA metrics (`SCL_Mean`, `SCL_Std`, `SCR_Peaks_N`, `SCR_Amplitude_Mean`), falling back to `NaN` on noisy/flat windows. |
| **LightGBM (`LGBMClassifier`)** | Gradient-boosted decision tree classifier (`class_weight="balanced"`, `n_jobs=1`) trained fold-locally for `eeg_classical`, `peripheral_classical`, and `multimodal_classical`. |
| **Stress Target (`HALV`)** | Binary target derived from the `manifest.parquet` `quadrant` column (`1` if `quadrant == "HALV"`, else `0`). |
| **OOF Predictions (`oof_predictions.parquet`)** | Pooled out-of-fold test predictions across all 27 `(protocol, model_name, target)` combinations, keyed by `window_id` and `subject_id` for `P1-S12` bootstrap significance testing. |
| **SAMAV Workbench Page 4** | Interactive Streamlit dashboard (`src/samav/ui/pages/04_classical_baselines.py`) displaying the R1.1 leaderboard, modality comparison bar chart, confusion matrix heatmap, and per-subject Balanced Accuracy boxplot. |

---

## Architecture & Implemented Components

### Dependency Group & Boundary Isolation

- **PEP 735 `biosignal` Dependency Group (`pyproject.toml`):**
  Declares `biosignal = ["lightgbm>=4.5,<5.0", "mne>=1.8,<2.0", "neurokit2>=0.3.0,<1.0", "pyriemann>=0.12,<1.0"]` under `[dependency-groups]`, keeping core `uv sync --frozen` lightweight while allowing `uv sync --frozen --group ui --group biosignal` for local/CI biosignal runs.
- **Layer & Import Isolation (`tests/test_boundaries.py`):**
  - `src/samav/features/schemas.py` and `src/samav/baselines/schemas.py` allow only stdlib, `pydantic`, and `samav.config.schema` / `samav.data.schemas` (verified via `baselines_schemas_probe` subprocess isolation test).
  - `src/samav/features/__init__.py` and `src/samav/baselines/__init__.py` use PEP 562 lazy `__getattr__` exports so importing schemas or the CLI never eagerly loads `mne`, `pyriemann`, `neurokit2`, `lightgbm`, `streamlit`, `plotly`, `boto3`, or `mlflow`.
  - `src/samav/features/*.py` and `src/samav/baselines/*.py` are forbidden from importing `streamlit`, `plotly`, `typer`, `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow` (must use `samav.tracking.mlflow_client`), `samav.audit`, `samav.audit.leaky_split`, `scripts`, or `tests`.

### Module Inventory

- `configs/config.yaml` & `configs/baselines/classical.yaml` — Adds `- baselines: classical` to Hydra defaults and locks `BaselinesConfig` (`27` fields, keeping total flattened `SamavConfig` params within MLflow's `MAX_RUN_PARAMS = 128` limit).
- `src/samav/errors.py` & `src/samav/config/schema.py` — Adds `FeatureExtractionError(SamavError)`, `BaselineError(SamavError)`, `FrequencyBandSpec`, `BaselinesConfig`, and `SamavConfig.baselines: BaselinesConfig | None = None`.
- `src/samav/tracking/mlflow_client.py` — Adds optional `parent_run_id` to `TrackedRunRequest` (injecting `"mlflow.parentRunId"` into `RESERVED_PROVENANCE_TAGS`) and exposes a read-only `backend` property on `TrackedRunHandle` so `pipeline.py` can log 1 parent run + 27 nested child runs over a single backend session.
- `src/samav/features/`:
  - `schemas.py` — Strict Pydantic v2 `FeatureCacheMetadata`.
  - `eeg_spectral.py` — Zero-phase $1\text{--}45\text{ Hz}$ FIR bandpass + Welch PSD (`mne`) emitting 160 rPSD + 160 DE features using `np.trapezoid` and `float64` casts.
  - `eeg_riemann.py` — `pyriemann.estimation.Covariances(estimator="lwf")` SPD extractor with `cov_jitter_epsilon` fallback and `eigvalsh(cov).min() > 0` validation.
  - `peripheral.py` — `neurokit2` `ppg_process`, `hrv_time`, and `eda_process` extractor emitting 8 features (`PERIPHERAL_FEATURE_COLUMNS`) with narrow-exception `NaN` fallback on flat/noisy windows.
  - `cache.py` — Window-local batch extractor, deterministic `feature_config_hash`, sibling `.tmp` + `os.replace` atomic writer, and `.<dataset>.features.lock` file lock.
- `src/samav/baselines/`:
  - `schemas.py` — Strict Pydantic v2 `OofPrediction`, `ConfusionMatrixCounts`, `BaselineMetricEntry`, `BaselineSummary`, `BaselineVerificationResult`, and `SubjectModelScore`.
  - `trainer.py` — Immutable `_FoldFeatureBundle` + `sklearn.pipeline.Pipeline` / `FeatureUnion` fitting `SimpleImputer(strategy="median", keep_empty_features=True)`, `StandardScaler`, `TangentSpace(metric="riemann")`, and `LGBMClassifier` strictly on `role == "train"`. Includes deterministic single-class fold predictor fallback.
  - `verifier.py` — Read-only verification of `baseline_summary.json` and `oof_predictions.parquet` (`OOF_COLUMNS`, 0 nulls, SHA-256 tamper detection, live split SHA-256 match) plus pure `compute_per_subject_scores()` helper for UI boxplots.
  - `pipeline.py` — Orchestrates `.<dataset>.baselines.lock` acquisition, feature cache load/extract, `assert_no_leakage` gate across `loso`/`lso`/`bi_disjoint`, 27-combination training, atomic writes, post-write verification, and MLflow parent/child logging.
- `src/samav/cli/main.py` — Registers `samav baselines run <dataset>` and `samav baselines verify <dataset>`.
- `dvc.yaml` — Adds `features` (`--extract-only --skip-cloud --skip-dvc`) and `baselines` (`--require-cached-features --skip-cloud --skip-dvc`) stages.
- `src/samav/ui/app.py` & `src/samav/ui/pages/04_classical_baselines.py` — Updates Workbench home info banner and implements Page 4 (`Classical EEG & Peripheral Baselines (R1.1)`).
- `.gitignore` & `.github/workflows/ci.yml` — Gitignores `data/features/`, `data/baselines/`, and `*.npy`; installs `--group ui --group biosignal` and runs synthetic `samav baselines run` + `samav baselines verify` in CI.

### Environment Variables & Concrete Default Paths

Default local paths relative to `SAMAV_DATA_DIR` (`./data`) for `dataset="deap"`:
- Real feature cache: `data/features/deap/classical_features.parquet`, `data/features/deap/eeg_covariances.npy`, `data/features/deap/feature_cache_meta.json`
- Real baseline outputs: `data/baselines/deap/oof_predictions.parquet`, `data/baselines/deap/baseline_summary.json`
- Synthetic feature cache: `data/synthetic/features/deap/{classical_features.parquet,eeg_covariances.npy,feature_cache_meta.json}`
- Synthetic baseline outputs: `data/synthetic/baselines/deap/{oof_predictions.parquet,baseline_summary.json}`
- Sibling pipeline lockfiles: `data/features/.deap.features.lock` and `data/baselines/.deap.baselines.lock` (or under `data/synthetic/...` for `--synthetic`)

`P1-S06` introduces no new `.env.example` keys; it uses the existing root/paths/tracking variables below:

| Exact Variable Name | Default / Fallback | Scope (Local / Container / CI) | Notes |
| :--- | :--- | :--- | :--- |
| `SAMAV_DATA_DIR` | `./data` (`${paths.root_dir}/data`) | Local CLI, UI & CI (`configs/paths/local.yaml`) | Base directory for `processed/`, `splits/`, `features/`, `baselines/`, and `synthetic/`. |
| `SAMAV_ROOT_DIR` | `.` | Local CLI, UI & CI (`configs/paths/local.yaml`) | Fallback parent when `SAMAV_DATA_DIR` is unset. |
| `SAMAV_SEED` | `42` | Local CLI, UI & CI (`configs/config.yaml`) | Root seed inherited by `configs/baselines/classical.yaml` via `seed: ${seed}`. |
| `SAMAV_GIT_SHA` | Empty in `.env.example` / `docker/Dockerfile.base` | Local CLI, UI, Container & CI (`GITHUB_SHA` fallback) | Optional 7–40 char hex git SHA override recorded in `feature_cache_meta.json` and `baseline_summary.json`. |
| `SAMAV_ENV` | `dev` | Local CLI, UI (`Real` scope without Skip Cloud), Container & CI | Tracking environment tag validated on config load. |
| `SAMAV_MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` | Local CLI, UI (`Real` scope without Skip Cloud), Container & CI | MLflow tracking server URI for logging `r1.1-classical-baselines` and 27 child runs. |
| `SAMAV_MLFLOW_EXPERIMENT` | `samav-phase1` | Local CLI, UI, Container & CI (`configs/tracking/mlflow.yaml`) | Global default; `baselines/pipeline.py` overrides per run to `baselines.mlflow_experiment_name` (`samav-classical-baselines`). |
| `SAMAV_MODEL_ALIAS` | `candidate` | Local CLI, UI, Container & CI (`load_config()`) | Tracking config alias validated on config load. |
| `SAMAV_MLFLOW_TIMEOUT_SEC` | `30` | Local CLI, UI, Container & CI (`load_config()`) | HTTP request timeout (`1`–`300` s) for MLflow API calls. |

### CLI Exit Codes & SAMAV Workbench UI Contract

- **`samav baselines run <dataset>`**:
  - Options: `--synthetic`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--features-dir`, `--baselines-dir`, `--config-dir`, `-o/--override`, `--extract-only`, `--force-extract`, `--require-cached-features`, `--skip-cloud`, `--skip-dvc`, `--dry-run`.
  - Exit `0`: Dry-run validation succeeded, `--extract-only` cached features cleanly, or all 27 baseline runs trained, saved, and passed verification.
  - Exit `1`: Invalid `dataset` identifier, `SamavError` (`FeatureExtractionError`, `BaselineError`, `LeakageError`, `ConfigValidationError`, `TrackingError`), or `ValueError`.
- **`samav baselines verify <dataset>`**:
  - Options: `--synthetic`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--baselines-dir`, `--config-dir`, `--skip-dvc`, `--format text|json`.
  - Exit `0`: `result.passed == True` (`entry_count == 27`, valid `oof_predictions.parquet` with 0 nulls and exact `OOF_COLUMNS`, matching `oof_sha256` and `split_sha256_by_protocol`).
  - Exit `1`: Verification failed, tampered artifacts detected, or `SamavError` raised.
- **SAMAV Workbench (`src/samav/ui/app.py` & `src/samav/ui/pages/04_classical_baselines.py`)**:
  - Home page (`app.py`): Title `"SAMAV Workbench"`; info banner lists `01 DEAP Inspector`, `02 Split Auditor`, `03 Leakage Audit`, and `04 Classical Baselines`.
  - Page 4 (`04_classical_baselines.py`): Browser title `"Classical Baselines — SAMAV Workbench"`; page heading `"Classical EEG & Peripheral Baselines (R1.1)"`.
  - Sidebar `"Baseline Controls"`:
    - `"Dataset"` selectbox: `["deap"]` (key `baselines_dataset`).
    - `"Scope"` radio: `["Synthetic", "Real"]`, defaults to `"Synthetic"` (key `baselines_scope`).
    - `"Skip Cloud (MLflow)"` checkbox: defaults to `True` and `disabled=True` when `Scope == "Synthetic"`, defaults to `False` when `Scope == "Real"` (key `baselines_skip_cloud`).
    - `"Force Re-extract Features"` checkbox: defaults to `False` (key `baselines_force_extract`).
    - `"Run Classical Baselines"` primary button (key `baselines_run_btn`).
  - Main Panel:
    - Subheader `"R1.1 Classical Baselines Leaderboard"` with `"Filter Protocol"` (`["all", "loso", "lso", "bi_disjoint"]`) and `"Filter Target"` (`["all", "valence", "arousal", "stress"]`).
    - Subheader `"Modality Comparison"` with `"Chart Protocol"` and `"Metric"` (`["balanced_accuracy", "macro_f1", "auroc"]`) driving `"Modality Comparison (<PROTOCOL> — <metric>)"`.
    - Subheader `"Confusion Matrix & Per-Subject Distribution"` with `"Target"` and `"Confusion Matrix Model"` (defaults to `"multimodal_classical"`) driving `"Confusion Matrix (<protocol> / <model_name> / <target>)"` and `"Per-Subject Balanced Accuracy (<PROTOCOL> / <target>)"`.

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Parameter | Purpose | Why It Cannot Be Auto-Set | Where to Set / Update It |
| :--- | :--- | :--- | :--- |
| `SAMAV_MLFLOW_TRACKING_URI` | MLflow tracking server URI for logging `Real` baseline parent/child runs | Points to your local or remote `dev` MLflow control-plane endpoint; cannot be inferred for offline/remote hosts | `.env` or shell environment (CLI & UI `Real` scope without `--skip-cloud`) |
| `SAMAV_ENV` | Environment label (`dev`, `qa`, `prod`) attached to MLflow runs | Reflects operator deployment target rather than code state | `.env` or shell environment (CLI & UI `Real` scope) |
| `SAMAV_DATA_DIR` | Root directory containing `processed/`, `splits/`, `features/`, and `baselines/` | Depends on local disk or mounted volume layout when overriding `./data` | `.env`, shell environment, or `--data-dir` CLI flag |
| `SAMAV_SEED` | Global RNG seed (`42` default) for LightGBM and pipeline reproducibility | Operator-chosen experiment seed override | `.env`, shell environment, or `-o seed=<int>` CLI override |

### Step 1: Install `biosignal` and `ui` Dependencies

```powershell
uv sync --frozen --group ui --group biosignal
```

### Step 2: Run the Automated Synthetic End-to-End Verification

Generate synthetic DEAP data and splits (if not already present), then run and verify the classical baselines offline:

```powershell
uv run samav data run deap --synthetic --subjects 4 --skip-cloud
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav baselines run deap --synthetic --skip-cloud --skip-dvc
uv run samav baselines verify deap --synthetic --skip-dvc --format json
```

### Step 3: Run Real DEAP Baselines via CLI or Automated DVC Pipeline

Using the unified CLI directly (with dry-run validation first):

```powershell
uv run samav baselines run deap --dry-run
uv run samav baselines run deap
uv run samav baselines verify deap
```

Or via the two-stage automated DVC pipeline (`dvc.yaml` stages `features` and `baselines`):

```powershell
uv run dvc repro baselines
```

### Step 4: Launch SAMAV Workbench Page 4

```powershell
uv run samav ui
```

Open **04 Classical Baselines** in the sidebar to inspect the R1.1 leaderboard, modality comparison bar chart, confusion matrices, and per-subject Balanced Accuracy boxplots.

### Verification & Test Counts

Recorded in `.sdlc/test_results/P1-S06.md`:
- `uv run ruff format --check .` — `77 files already formatted` (exit code `0`)
- `uv run ruff check .` — `All checks passed!` (exit code `0`)
- `uv run mypy` — `Success: no issues found in 81 source files` (exit code `0`)
- `uv run pytest` — `175 passed, 1 skipped` (the single skip is the pre-existing Windows symlink privilege guard in `test_track_ab_audit.py`); targeted `P1-S06` suites (`tests/test_classical_features.py`, `tests/test_classical_baselines.py`, `tests/test_ui_classical_baselines.py`) passed `9 passed`.

---

## Limitations & Known Issues

- **Prerequisite Artifacts:** `samav baselines run` requires canonical `manifest.parquet` + `signals/*.npz` (`P1-S03`) and frozen splits `loso.parquet`, `lso.parquet`, `bi_disjoint.parquet` (`P1-S04`) to exist beforehand.
- **Noisy/Flat Peripheral Windows:** If `neurokit2` fails peak detection on a flat or heavily corrupted PPG/EDA window, `peripheral.py` emits `NaN` for that window's features (imputed fold-locally by `SimpleImputer(strategy="median")`) rather than failing the batch.
- **Single-Class Fold & Subject Edge Cases:** On small synthetic cohorts, an individual training fold or test subject may contain only one ground-truth class for `stress` (`HALV`). Fold training falls back to a deterministic constant predictor with a warning; per-subject UI boxplots fall back to single-class accuracy (`single_class=True`).
- **Deferred Scope:** Foundation model embeddings (`P1-S08`, `P1-S09`, `P1-S13`), per-subject resting-state centroid subtraction (`P1-S10`), and paired subject-level bootstrap 95% CI significance tests (`P1-S12`, which consumes `oof_predictions.parquet`) remain out of scope for `P1-S06`.
