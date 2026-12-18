---
title: "SAMAV Design Spec P1-S06: Classical EEG & Peripheral Baselines"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S06"
version: "1.0"
status: "Design Completed"
date: 2026-12-17
---

# Design Specification — P1-S06: Classical EEG & Peripheral Baselines

## 1. Overview & Design Goals

This document defines the detailed implementation design for **`P1-S06`** (`Classical EEG & Peripheral Baselines`), the final story of **Release `R1.1`**. It builds directly on `P1-S01` (Hydra + strict Pydantic v2 config, provenance, CI gates), `P1-S02` (protocol-isolated MLflow tracking & DVC remote), `P1-S03` (canonical `manifest.parquet` & `signals/*.npz`, synthetic DEAP fixture, unified `samav` CLI, SAMAV Workbench), `P1-S04` (frozen `loso.parquet`, `lso.parquet`, `bi_disjoint.parquet` and hard `assert_no_leakage` gate), and `P1-S05` (Track A vs. Track B leakage audit & UI patterns).

`P1-S06` delivers:
1. **Strictly Window-Local Feature Extractors (`src/samav/features/`):**
   - **EEG Spectral (`eeg_spectral.py`):** Per-window zero-phase FIR bandpass ($1\text{--}45\text{ Hz}$) and Welch PSD via **MNE-Python**, emitting $160$ **rPSD** and $160$ **DE** features across $5$ canonical bands ($\delta, \theta, \alpha, \beta, \gamma$) for all $32$ EEG channels ($320$ features total).
   - **EEG Riemannian (`eeg_riemann.py`):** Per-window regularized $32 \times 32$ Symmetric Positive Definite (**SPD**) Ledoit-Wolf (`lwf`) covariance matrices via **pyRiemann**, cached as `eeg_covariances.npy` (`float64`, shape `(N, 32, 32)`).
   - **Peripheral (`peripheral.py`):** Per-window **NeuroKit2** **PPG** (`HR_Mean`, `RMSSD`, `SDNN`, `pNN50`) and **EDA** (`SCL_Mean`, `SCL_Std`, `SCR_Peaks_N`, `SCR_Amplitude_Mean`) features with safe narrow-exception fallback to `NaN` on noisy/flat windows.
2. **Idempotent Feature Cache (`data/features/<dataset>/`):**
   - Computes window-local features once per `(manifest_sha256, feature_config_hash)` into `classical_features.parquet`, `eeg_covariances.npy`, and `feature_cache_meta.json`, written atomically under cross-platform file locking. Subsequent runs skip extraction automatically when the cache matches.
3. **Leak-Free Fold-Local Training & Frozen OOF Predictions (`src/samav/baselines/`):**
   - Runs `assert_no_leakage` on every frozen `P1-S04` split (`loso`, `lso`, `bi_disjoint`) before training.
   - Fits `SimpleImputer(strategy="median", keep_empty_features=True)`, `StandardScaler()`, `pyriemann.tangentspace.TangentSpace(metric="riemann")` (for EEG/Multimodal), and `LGBMClassifier(random_state=seed, class_weight="balanced", n_jobs=1, verbose=-1)` **strictly inside `role == "train"`** via `sklearn.pipeline.Pipeline` + `FeatureUnion`.
   - Evaluates all $27$ combinations ($3$ protocols $\times$ $3$ models $\times$ $3$ targets: `valence`, `arousal`, `stress`), persisting `oof_predictions.parquet` (consumed directly by `P1-S12` paired subject-level bootstrap CI) and `baseline_summary.json`.
4. **Unified CLI, DVC Pipeline, MLflow Parent/Child Runs & Workbench Page 4:**
   - Adds `samav baselines run <dataset>` (with `--extract-only`, `--force-extract`, `--require-cached-features`, `--synthetic`, `--skip-cloud`, `--skip-dvc`, `--dry-run`) and `samav baselines verify <dataset>` (`--format text|json`).
   - Adds `features` and `baselines` stages to `dvc.yaml`.
   - Logs a parent MLflow run (`r1.1-classical-baselines`) with $27$ nested child runs (one per `(protocol, model_name, target)`) via `samav.tracking.mlflow_client`.
   - Adds **SAMAV Workbench Page 4** (`src/samav/ui/pages/04_classical_baselines.py`) with filterable R1.1 leaderboard, modality comparison grouped bar chart, confusion matrix heatmap, and per-subject Balanced Accuracy boxplot.

### 1.1 Architectural Decision Table

| ID | Area | Decision | Rationale & Cross-Story Impact |
| :--- | :--- | :--- | :--- |
| **DEC-01** | `SamavConfig` Backward Compatibility & MLflow Param Budget | Add `baselines: BaselinesConfig \| None = None` to `SamavConfig`, add `configs/baselines/classical.yaml`, and add `- baselines: classical` to `configs/config.yaml`. Model `eeg_bands` as `tuple[FrequencyBandSpec, ...]` (matching `DatasetConfig.channels`). Lock `BaselinesConfig` to **`27` fields** by consolidating artifact file caps into `max_artifact_file_bytes` and reusing `lock_timeout_seconds`, `stale_lock_ttl_seconds`, `dvc_status_timeout_seconds`, `max_manifest_bytes`, and `max_split_parquet_bytes` from `SplitsConfig` (with `DatasetConfig` fallback for lock timeouts during `--extract-only`). | Keeps all existing offline YAML fixtures 100% backward-compatible. Currently `SamavConfig` flattens to `88 / 128` MLflow params (`MAX_RUN_PARAMS = 128`). Storing `eeg_bands` as a tuple serializes as `1` JSON param; locking `BaselinesConfig` at exactly `27` fields keeps total flattened params at **`115 <= 128`** with `13` params of headroom for `P1-S07..P1-S13`. Uses `${seed}` interpolation so root `seed` remains the single source of truth. |
| **DEC-02** | PEP 735 `[dependency-groups]` for `biosignal` | Declare `biosignal = ["lightgbm>=4.5,<5.0", "mne>=1.8,<2.0", "neurokit2>=0.3.0,<1.0", "pyriemann>=0.12,<1.0"]` under `[dependency-groups]` in `pyproject.toml` (instead of `[project.optional-dependencies]`), add mypy overrides for `mne`, `pyriemann`, `neurokit2`, `lightgbm`, and update CI `quality-and-tests` to run `uv sync --frozen --group ui --group biosignal`. | Aligns with `pyproject.toml`'s established PEP 735 `[dependency-groups]` convention (`dev`, `mlops`, `ui`) and `uv sync --group ...` workflow. Keeps core `uv sync --frozen` (and slim container checks) lightweight without pulling heavy biosignal stacks unless requested. Lazy imports inside `samav.features` / `samav.baselines` emit a clear `BaselineError` instructing `uv sync --group biosignal` if missing. |
| **DEC-03** | Zero-Leakage Tabular + Riemannian `Pipeline` via `FeatureUnion` | Wrap per-fold inputs in an immutable `_FoldFeatureBundle(tabular, covariances)` (containing ONLY `role == "train"` rows during `fit()` and ONLY `role == "test"` rows during `predict_proba()`) and pass it through a `sklearn.pipeline.Pipeline` whose feature step is a `FeatureUnion` of `("tabular", Pipeline([_SelectTabular, SimpleImputer, StandardScaler]))` and `("riemann", Pipeline([_SelectCovariances, TangentSpace(metric="riemann"), StandardScaler]))`, followed by `("clf", LGBMClassifier(...))`. | Guarantees test-fold tabular statistics and test-fold Riemannian geometric means are structurally unreachable during `fit()`. Reuses a single uniform `Pipeline` architecture across `eeg_classical`, `peripheral_classical` (tabular branch only), and `multimodal_classical` with zero manual transform-fit boilerplate. |
| **DEC-04** | MLflow Parent/Child Runs Without Breaking `TrackingBackend` | Add optional `parent_run_id: str \| None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)` to `TrackedRunRequest` and expose a read-only `backend` property on `TrackedRunHandle` in `src/samav/tracking/mlflow_client.py`. When `parent_run_id` is set, `mlflow_run()` injects `"mlflow.parentRunId": request.parent_run_id` into `merged_tags` (and adds `"mlflow.parentRunId"` to `RESERVED_PROVENANCE_TAGS`). `pipeline.py` opens the parent `mlflow_run(...)` first and reuses `parent_handle.backend` across all $27$ nested child runs inside the parent context. | Enables native MLflow parent (`r1.1-classical-baselines`) + $27$ nested child runs using a single `TrackingBackend` lifecycle (avoiding 28 redundant client open/close cycles), automatically marks the parent `FAILED` if any child run fails, preserves 100% compatibility with existing tests and `_FakeTrackingBackend` doubles, and keeps `mlflow` SDK strictly isolated in `_mlflow_adapter.py`. |
| **DEC-05** | Feature Cache Sidecar (`feature_cache_meta.json`) & Alignment Hash | Persist `feature_cache_meta.json` alongside `classical_features.parquet` and `eeg_covariances.npy` recording `manifest_sha256`, `feature_config_hash`, `window_count`, `eeg_channel_count`, `window_ids_sha256`, and ordered feature column lists. | Guarantees `eeg_covariances.npy` row `i` is cryptographically verified to match `classical_features.parquet` row `i` (`window_id` sorted ascending) and lets `samav baselines run` skip extraction deterministically when config and manifest are unchanged. |
| **DEC-06** | Two-Stage DVC Support via `--extract-only` & `--require-cached-features` | Keep the CLI surface strictly to the two spec commands (`samav baselines run <dataset>` and `samav baselines verify <dataset>`) and add `--extract-only`, `--force-extract`, and `--require-cached-features` options to `samav baselines run`. Wire `dvc.yaml` stage `features` to `uv run samav baselines run deap --extract-only --skip-cloud --skip-dvc` and stage `baselines` to `uv run samav baselines run deap --require-cached-features --skip-cloud --skip-dvc`. | Avoids inventing extra CLI subcommands while cleanly separating DVC's `features` (`data/features/deap`) and `baselines` (`data/baselines/deap`) DAG stages. Passing `--require-cached-features` in the `baselines` stage guarantees read-only feature-cache loading so `dvc repro` never mutates its upstream `data/features/deap` dependency if cache validation fails. |
| **DEC-07** | Isolated Synthetic Roots & `.gitignore` Guards | Persist real artifacts under `data/features/<dataset>/` and `data/baselines/<dataset>/`, and synthetic artifacts under `data/synthetic/features/<dataset>/` and `data/synthetic/baselines/<dataset>/`. Add `data/features/`, `data/baselines/`, and `*.npy` to `.gitignore` and `tests/test_repo_hygiene.py`. | Matches `P1-S03`/`P1-S04`/`P1-S05` synthetic isolation so CI/dev runs never overwrite real DEAP features or frozen R1.1 OOF predictions. |
| **DEC-08** | Custom Exceptions (`FeatureExtractionError`, `BaselineError`) | Add `FeatureExtractionError(SamavError)` and `BaselineError(SamavError)` to `src/samav/errors.py`. | Keeps `errors.py` a pure leaf module, lets CLI catch `SamavError` uniformly, and separates signal-processing failures from model training/verification failures. |
| **DEC-09** | Precomputed Confusion Matrix Counts & Pure Subject-Score Helper | Store `ConfusionMatrixCounts(tn, fp, fn, tp)` in `BaselineMetricEntry` inside `baseline_summary.json`, and expose a pure `compute_per_subject_scores(oof_path, ...)` helper in `src/samav/baselines/verifier.py`. | Keeps UI Page 4 (`04_classical_baselines.py`) 100% free of ML/metric calculation logic while supporting confusion matrices, modality comparisons, and per-subject Balanced Accuracy boxplots cleanly. |
| **DEC-10** | Single-Class Edge-Case Guard (Fold Train, Pooled OOF, Per-Subject) | (1) If a fold's `role == "train"` slice has only 1 class (possible on small synthetic cohorts for `stress`), fit a deterministic constant predictor returning that class's probability (`0.0` or `1.0`) and append a structured warning rather than crashing `LGBMClassifier`. (2) If pooled OOF `y_true` for a `(protocol, target)` has only 1 class, raise a clean `BaselineError` before `roc_auc_score` instead of an unhandled `ValueError`. (3) In `compute_per_subject_scores` (UI Page 4), if an individual subject has only 1 ground-truth class, compute single-class accuracy/recall (`float(np.mean(y_pred == y_true))`) without calling `balanced_accuracy_score` (avoiding `UserWarning`) and set `single_class=True` on `SubjectModelScore`. | Prevents sporadic crashes and sklearn warnings on small synthetic or imbalanced cohorts while keeping pooled OOF AUROC mathematically valid and deterministic. |
| **DEC-11** | NumPy 2.x Integration (`np.trapezoid`) & `float64` MNE Cast | Use `np.trapezoid` (never deprecated/removed `np.trapz`) for Welch PSD band integration, and cast canonical `float32` signals from `signals/*.npz` to C-contiguous `float64` before calling MNE-Python and pyRiemann. | Live `.venv` runs `numpy 2.5.5` where `np.trapz` is removed, and MNE's `filter_data` requires `float64` arrays. |

---

## 2. Verified External Contracts & Provenance

Verified on **`2026-12-17`** against the local `.venv` toolchain and `pyproject.toml`:

| Dependency / Contract | Verified Status (2026-12-17) | Target Constraint | Verified Contract & Provenance Notes |
| :--- | :--- | :--- | :--- |
| **`numpy`** | Installed `2.5.5` (`py.typed = True`) | `>=2.1,<3.0` | `np.load(..., allow_pickle=False)`, `np.save`, `np.trapezoid`, `np.linalg.eigvalsh`, `np.isfinite`. |
| **`scipy`** | Installed `1.18.1` | Transitive | Transitive dependency of `scikit-learn` / `mne` / `neurokit2`. |
| **`pandas`** | Installed `3.1.2` | `>=2.2,<4.0` | Used in UI Page 4 `st.dataframe` display; core `features/` and `baselines/` use `pyarrow` + `numpy` directly (no `pandas` dependency in core modules except reading NeuroKit2's returned DataFrame inside `peripheral.py`). |
| **`pyarrow`** | Installed `26.0.1` (`py.typed = False`) | `>=18.0,<27.0` | `pa.Table`, `pq.read_table`, `pq.write_table` for `classical_features.parquet` and `oof_predictions.parquet`. Already in `[[tool.mypy.overrides]]`. |
| **`scikit-learn`** | Installed `1.10.0` (`py.typed = False`) | `>=1.6,<2.0` | `Pipeline`, `FeatureUnion`, `BaseEstimator`, `TransformerMixin`, `SimpleImputer(strategy="median", keep_empty_features=True)`, `StandardScaler`, `balanced_accuracy_score`, `f1_score(..., average="macro", zero_division=0)`, `roc_auc_score`, `confusion_matrix(..., labels=[0, 1])`. |
| **`pydantic` & `hydra-core`** | Installed `2.14.4` / `1.3.8` | `>=2.14,<3.0` / `>=1.3.8,<1.4` | Strict Pydantic v2 models (`ConfigDict(strict=True, extra="forbid", frozen=True)`); Hydra composition of `configs/baselines/classical.yaml`. |
| **`mlflow`** | Installed `3.18.1` | `>=3.18.0,<4.0` | Isolated in `src/samav/tracking/_mlflow_adapter.py`; supports nested child runs via `"mlflow.parentRunId"` tag on `create_run`. |
| **`typer` & `rich`** | Installed `0.29.3` / `15.0.0` | `>=0.15,<1.0` / `>=14.0,<16.0` | `samav baselines run` / `verify`, `rich.table.Table`, `typer.testing.CliRunner`. |
| **`streamlit` & `plotly`** | Installed `1.68.0` / `7.2.0` (`ui` group) | `>=1.40,<2.0` / `>=5.24,<8.0` | `pages/04_classical_baselines.py`, `st.dataframe(..., width="stretch", hide_index=True)`, `st.plotly_chart(..., width="stretch", alt=...)`, `go.Bar`, `go.Heatmap`, `go.Box`, `streamlit.testing.v1.AppTest`. |
| **`mne`** | **Not installed in `.venv` — build-time spike required** | `>=1.8,<2.0` (`biosignal` group) | Target APIs: `mne.filter.filter_data(data, sfreq, l_freq, h_freq, method="fir", phase="zero", verbose="ERROR")` and `mne.time_frequency.psd_array_welch(x, sfreq, fmin, fmax, n_fft, n_per_seg, average="mean", verbose="ERROR")`. Verify exact parameter names & warning behavior on 32-ch `128 Hz` `30 s` window during build step 1. Degraded fallback: none for EEG spectral (required dependency); fail cleanly with `FeatureExtractionError` if `mne` is absent. |
| **`pyriemann`** | **Not installed in `.venv` — build-time spike required** | `>=0.12,<1.0` (`biosignal` group) | Target APIs: `pyriemann.estimation.Covariances(estimator="lwf").transform(X_3d)` and `pyriemann.tangentspace.TangentSpace(metric="riemann")` (`fit` / `transform`). Verify compatibility with `numpy 2.5.5` & `scikit-learn 1.10.0` during build step 1. Degraded fallback: if a single window produces a non-SPD matrix, add diagonal jitter `cov_jitter_epsilon * I` and re-verify `eigvalsh(cov).min() > 0`. |
| **`neurokit2`** | **Not installed in `.venv` — build-time spike required** | `>=0.3.0,<1.0` (`biosignal` group) | Target APIs: `nk.ppg_process(ppg_signal, sampling_rate=sr)`, `nk.hrv_time(peaks, sampling_rate=sr, show=False)`, `nk.eda_process(eda_signal, sampling_rate=sr)`. Verify exact output DataFrame column names (`PPG_Rate`, `HRV_RMSSD`, `HRV_SDNN`, `HRV_pNN50`, `EDA_Tonic`, `SCR_Peaks`, `SCR_Amplitude`) and exception types on flat/noisy synthetic windows during build step 1. Degraded fallback: emit `float("nan")` for failed window features (imputed fold-locally by `SimpleImputer`). |
| **`lightgbm`** | **Not installed in `.venv` — build-time spike required** | `>=4.5,<5.0` (`biosignal` group) | Target API: `lightgbm.LGBMClassifier(n_estimators=..., learning_rate=..., num_leaves=..., min_child_samples=..., subsample=..., colsample_bytree=..., class_weight="balanced", random_state=seed, n_jobs=1, verbose=-1)`. Verify compatibility with `scikit-learn 1.10.0` `Pipeline` (`fit`, `predict_proba`) and zero feature-name warnings on NumPy arrays during build step 1. |
| **Canonical `signals/*.npz` (`P1-S03`)** | Live `src/samav/data/pipeline.py` | Schema v1.0 | Keys: `"signals"` (`float32`, shape `(n_trials, 34, n_samples)`), `"channel_names"` (`32` EEG + `EDA` + `PPG`), `"channel_modalities"` (`"eeg"`, `"eda"`, `"ppg"`), `"sample_rate_hz"`, `"baseline_end_sample"`. |
| **`manifest.parquet` (`P1-S03`)** | Live `src/samav/data/schemas.py` | Schema v1.0 | Non-audit columns read: `window_id`, `subject_id`, `stimulus_id`, `trial_idx`, `signal_path`, `start_sample`, `end_sample`, `sample_rate_hz`, `valence_bin`, `arousal_bin`, `quadrant`. Never reads `audit_*` columns. |
| **Frozen Splits (`P1-S04`)** | Live `src/samav/splits/schemas.py` | Schema v1.0 | `loso.parquet`, `lso.parquet`, `bi_disjoint.parquet` with columns `("protocol", "fold_id", "window_id", "role")`. Verified via `samav.splits.verifier.assert_no_leakage`. |

> **Build-Time Spike Checklist (Execute First During `build`):**
> 1. Run `uv lock` and `uv sync --frozen --group ui --group biosignal` to confirm `mne`, `pyriemann>=0.12`, `neurokit2>=0.3.0`, and `lightgbm` resolve cleanly on Python `3.12` + `numpy 2.5.5` + `scikit-learn 1.10.0`.
> 2. Run a 5-line verification script against a synthetic DEAP `30 s` (`128 Hz`) window to confirm: (a) `mne` `filter_data` + `psd_array_welch` output shapes, (b) `pyriemann` `Covariances(estimator="lwf")` + `TangentSpace(metric="riemann")` inside `sklearn.pipeline.Pipeline`, (c) exact `neurokit2` `ppg_process`/`hrv_time`/`eda_process` DataFrame keys and exception types on flatlines, and (d) `LGBMClassifier` clean execution with zero warnings.
> 3. Measure end-to-end wall-clock time on 4-subject synthetic DEAP (`sr=128 Hz`, `window_sec=30`) to confirm CI stays well under the 10-minute job timeout (target `< 45 s`).

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

```text
samav/
├── pyproject.toml                                 # Adds `biosignal` dependency group & mypy overrides
├── uv.lock                                        # Updated via `uv lock`
├── .gitignore                                     # Adds `data/features/`, `data/baselines/`, `*.npy`
├── dvc.yaml                                       # Adds `features` and `baselines` stages
├── .github/workflows/ci.yml                       # Installs `--group biosignal` & runs synthetic baselines run/verify smoke check
├── configs/
│   ├── config.yaml                                # Adds `- baselines: classical` to defaults
│   └── baselines/
│       └── classical.yaml                         # Single source of truth for bands, Welch, cov, LightGBM, bounds
├── src/samav/
│   ├── errors.py                                  # Adds `FeatureExtractionError(SamavError)` & `BaselineError(SamavError)`
│   ├── config/
│   │   └── schema.py                              # Adds `FrequencyBandSpec`, `BaselinesConfig`, `SamavConfig.baselines`
│   ├── tracking/
│   │   └── mlflow_client.py                       # Adds optional `parent_run_id` to `TrackedRunRequest`
│   ├── features/
│   │   ├── __init__.py                            # PEP 562 lazy `__getattr__` exports (zero eager heavy imports)
│   │   ├── schemas.py                             # Strict Pydantic v2 `FeatureCacheMetadata` (lightweight, zero biosignal imports)
│   │   ├── eeg_spectral.py                        # MNE-Python 1-45 Hz FIR bandpass + Welch rPSD & DE (320 cols)
│   │   ├── eeg_riemann.py                         # pyRiemann LWF SPD covariance extractor + SPD validation
│   │   ├── peripheral.py                          # NeuroKit2 PPG (HRV) & EDA extractor with safe NaN fallback
│   │   └── cache.py                               # Window-local batch extractor, atomic cache writer/loader & config hash
│   ├── baselines/
│   │   ├── __init__.py                            # PEP 562 lazy `__getattr__` exports (zero eager heavy imports)
│   │   ├── schemas.py                             # Strict Pydantic v2 `OofPrediction`, `ConfusionMatrixCounts`, `BaselineMetricEntry`, `BaselineSummary`, `BaselineVerificationResult`
│   │   ├── trainer.py                             # Fold-local `Pipeline` + `FeatureUnion` (`SimpleImputer`, `StandardScaler`, `TangentSpace`, `LGBMClassifier`)
│   │   ├── verifier.py                            # Read-only OOF & summary verifier + pure per-subject score helper for UI
│   │   └── pipeline.py                            # Orchestrator: lock -> extract/cache -> assert_no_leakage -> train 27 combos -> atomic save -> verify -> MLflow parent/child
│   ├── cli/
│   │   └── main.py                                # Extends `samav` CLI with `samav baselines run` and `samav baselines verify`
│   └── ui/
│       ├── app.py                                 # Updates welcome info to mention Page 4 (Classical Baselines)
│       └── pages/
│           └── 04_classical_baselines.py          # Page 4: R1.1 Leaderboard, Modality Bar Chart, Confusion Matrix, Per-Subject Boxplot
└── tests/
    ├── test_boundaries.py                         # Adds AST & subprocess isolation rules for `src/samav/features/` and `src/samav/baselines/`
    ├── test_repo_hygiene.py                       # Adds `data/features/`, `data/baselines/`, `*.npy` gitignore checks
    ├── test_classical_features.py                 # Offline tests for 320-col EEG rPSD/DE, SPD covs, NeuroKit2 fallback, cache idempotency
    ├── test_classical_baselines.py                # Offline tests for fold-local training, 27 OOF combos, CLI run/verify, MLflow parent/child mock
    └── test_ui_classical_baselines.py             # Offline `AppTest` tests for `04_classical_baselines.py`
```

**Concrete `dvc.yaml` Additions (appended under `stages:`):**

```yaml
  features:
    cmd: uv run samav baselines run deap --extract-only --skip-cloud --skip-dvc
    deps:
      - configs/baselines/classical.yaml
      - src/samav/features
      - data/processed/deap/manifest.parquet
    outs:
      - data/features/deap
  baselines:
    cmd: uv run samav baselines run deap --require-cached-features --skip-cloud --skip-dvc
    deps:
      - configs/baselines/classical.yaml
      - src/samav/baselines
      - data/features/deap
      - data/splits/deap
    outs:
      - data/baselines/deap
```

The `baselines` stage passes `--require-cached-features`, instructing `cache.py` to validate and load `data/features/deap` strictly read-only (raising `FeatureExtractionError` on cache miss/staleness instead of mutating its upstream DVC dependency).

### 3.2 Layer & Import Isolation Rules (`tests/test_boundaries.py`)

- **Core Schema Isolation (lightweight, zero heavy ML/biosignal imports):**
  - `src/samav/features/schemas.py` and `src/samav/baselines/schemas.py`: allowed imports are stdlib, `pydantic`, and `samav.config.schema` / `samav.data.schemas` only. **Forbidden:** `numpy`, `pyarrow`, `pandas`, `sklearn`, `mne`, `pyriemann`, `neurokit2`, `lightgbm`, `hydra`, `omegaconf`, `mlflow`, `streamlit`, `plotly`, `typer`.
  - `src/samav/features/__init__.py` and `src/samav/baselines/__init__.py` MUST use PEP 562 lazy `__getattr__` exports (matching `src/samav/audit/__init__.py`) so importing `samav.features.schemas` or `samav.baselines.schemas` never eagerly imports heavy biosignal or ML packages.
- **Feature & Baseline Package Isolation:**
  - `src/samav/features/*.py`: forbidden imports are `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`, `samav.baselines`, `samav.audit`, `samav.splits`, `scripts`, `tests`.
  - `src/samav/baselines/*.py`: forbidden imports are `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow` (must use `samav.tracking.mlflow_client`), `streamlit`, `plotly`, `typer`, `samav.audit`, `scripts`, `tests`.
  - Add `src/samav/features/` and `src/samav/baselines/` to the `non_ui_file` check forbidding `streamlit` and `plotly`.
  - `src/samav/features/` and `src/samav/baselines/` must NEVER import `samav.audit.leaky_split` (already enforced by the existing hard quarantine test).
- **Subprocess Runtime Isolation Probes:**
  - Add `baselines_schemas_probe` verifying that importing `samav.features.schemas`, `samav.baselines.schemas`, and `samav.cli.main` never eagerly loads `mne`, `pyriemann`, `neurokit2`, `lightgbm`, `streamlit`, `plotly`, `boto3`, or `mlflow`.
- **Strict Typing (`mypy --strict`, zero `# type: ignore`):**
  - Add `[[tool.mypy.overrides]]` entry in `pyproject.toml`:
    ```toml
    [[tool.mypy.overrides]]
    module = ["mne", "mne.*", "pyriemann", "pyriemann.*", "neurokit2", "neurokit2.*", "lightgbm", "lightgbm.*"]
    ignore_missing_imports = true
    ```
  - All functions in `src/samav/features/` and `src/samav/baselines/` use explicit type annotations (`NDArray[np.float64]`, Pydantic models, typed protocols) and pass `mypy --strict` with zero `# type: ignore` comments.

---

## 4. Configuration & Explicit Data Contracts

### 4.1 Hydra Config (`configs/baselines/classical.yaml`)

Single source of truth for all frequency bands, Welch/covariance parameters, LightGBM hyperparameters, paths, and operational bounds:

```yaml
seed: ${seed}
bandpass_low_hz: 1.0
bandpass_high_hz: 45.0
welch_n_fft: 512
welch_n_per_seg: 512
psd_epsilon: 1.0e-12
cov_estimator: lwf
cov_jitter_epsilon: 1.0e-6
riemann_metric: riemann
eeg_bands:
  - { name: delta, low_hz: 1.0, high_hz: 4.0 }
  - { name: theta, low_hz: 4.0, high_hz: 8.0 }
  - { name: alpha, low_hz: 8.0, high_hz: 13.0 }
  - { name: beta, low_hz: 13.0, high_hz: 30.0 }
  - { name: gamma, low_hz: 30.0, high_hz: 45.0 }
lgbm_n_estimators: 200
lgbm_learning_rate: 0.05
lgbm_num_leaves: 31
lgbm_min_child_samples: 20
lgbm_subsample: 0.8
lgbm_colsample_bytree: 0.8
features_subdir: features
synthetic_features_subdir: synthetic/features
baselines_subdir: baselines
synthetic_baselines_subdir: synthetic/baselines
mlflow_experiment_name: samav-classical-baselines
mlflow_parent_run_name: r1.1-classical-baselines
max_artifact_file_bytes: 536870912
max_summary_json_bytes: 4194304
max_npz_bytes: 268435456
max_windows: 500000
ui_cache_entries: 32
```

> **Canonical MLflow Param Count:** `BaselinesConfig` has exactly **`27` fields** (with `eeg_bands` serialized as 1 JSON param). Combined with the `88` existing flattened `SamavConfig` params, total flattened params are **`115 <= 128`** (`MAX_RUN_PARAMS`), preserving `13` params of headroom for `P1-S07..P1-S13` (enforced by a dedicated contract test in `tests/test_classical_baselines.py`). Lock timeouts (`lock_timeout_seconds`, `stale_lock_ttl_seconds`), `dvc_status_timeout_seconds`, `max_manifest_bytes`, and `max_split_parquet_bytes` are reused from `SplitsConfig` (with `DatasetConfig` fallback for lock timeouts when running `--extract-only`).

### 4.2 Pydantic Configuration Schema (`src/samav/config/schema.py`)

```python
BaselineModelName = Literal["eeg_classical", "peripheral_classical", "multimodal_classical"]
BaselineTarget = Literal["valence", "arousal", "stress"]
CovEstimator = Literal["lwf", "oas", "scm"]
RiemannMetric = Literal["riemann", "euclid", "logeuclid"]

class FrequencyBandSpec(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)
    name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    low_hz: float = Field(gt=0.0)
    high_hz: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "FrequencyBandSpec":
        if self.low_hz >= self.high_hz:
            raise ValueError("low_hz must be strictly less than high_hz")
        return self
```

`BaselinesConfig(BaseModel)` enforces:
- `bandpass_low_hz > 0.0`, `bandpass_high_hz > bandpass_low_hz`
- `welch_n_per_seg <= welch_n_fft`, both `>= 16`
- `eeg_bands` non-empty, unique band names, every band within `[bandpass_low_hz, bandpass_high_hz]`
- `lgbm_n_estimators` in `[1, 2000]`, `lgbm_learning_rate` in `(0.0, 1.0]`, `lgbm_num_leaves` in `[2, 256]`, `lgbm_min_child_samples >= 1`, `lgbm_subsample` & `lgbm_colsample_bytree` in `(0.0, 1.0]`
- Safe relative POSIX subdirs (`features_subdir != synthetic_features_subdir`, `baselines_subdir != synthetic_baselines_subdir`)
- `max_artifact_file_bytes >= 1024`, `max_summary_json_bytes >= 1024`, `max_npz_bytes >= 1024`, `max_windows >= 1`, `ui_cache_entries` in `[1, 256]`
- `SamavConfig` adds `baselines: BaselinesConfig | None = None`.

### 4.3 Feature Cache Data Contracts (`data/features/<dataset>/`)

1. **`classical_features.parquet`** (strict Arrow schema):
   - `window_id`: `pa.int64()` (sorted ascending, unique, non-null, exact 1:1 match with `manifest.parquet`)
   - $160$ EEG rPSD columns: `eeg_{channel_name}_{band_name}_rpsd` (`pa.float64()`, finite, $\in [0.0, 1.0]$)
   - $160$ EEG DE columns: `eeg_{channel_name}_{band_name}_de` (`pa.float64()`, finite)
   - $8$ Peripheral columns (`pa.float64()`, finite or `NaN` when NeuroKit2 fails on a noisy window; never `±Inf`):
     - `ppg_hr_mean`, `ppg_rmssd`, `ppg_sdnn`, `ppg_pnn50`
     - `eda_scl_mean`, `eda_scl_std`, `eda_scr_peaks_n`, `eda_scr_amplitude_mean`
2. **`eeg_covariances.npy`**:
   - NumPy `.npy` (`allow_pickle=False`), `dtype=float64`, shape `(N, C_eeg, C_eeg)` where `N == num_rows(classical_features.parquet)` and `C_eeg == 32` for DEAP.
   - Row `i` corresponds strictly to `window_id[i]` in `classical_features.parquet`.
   - Every matrix `C[i]` is symmetric (`np.allclose(C[i], C[i].T, atol=1e-8)`), finite, and SPD (`eigvalsh(C[i]).min() > 0`).
3. **`feature_cache_meta.json`** (`FeatureCacheMetadata` Pydantic v2):
   - `schema_version: Literal["1.0"]`
   - `dataset: str`, `is_synthetic: bool`
   - `generated_at_utc: str`, `git_sha: str`
   - `manifest_sha256: str` (64-char hex)
   - `feature_config_hash: str` (SHA-256 of canonical feature-extraction-only parameters: `bandpass_*`, `welch_*`, `psd_epsilon`, `cov_*`, `eeg_bands`, `sample_rate_hz` — so tweaking LightGBM params does **NOT** invalidate the feature cache!)
   - `window_ids_sha256: str` (SHA-256 of sorted `window_id` list)
   - `window_count: int`, `eeg_channel_count: int`
   - `eeg_feature_columns: tuple[str, ...]`
   - `peripheral_feature_columns: tuple[str, ...]`
   - `peripheral_nan_window_count: int`

### 4.4 Frozen OOF Predictions Contract (`data/baselines/<dataset>/oof_predictions.parquet`)

Consumed directly by **`P1-S12`** (paired subject-level bootstrap 95% CI):

| Column | Arrow Type | Pydantic Type (`OofPrediction`) | Constraints |
| :--- | :--- | :--- | :--- |
| `protocol` | `pa.string()` | `SplitProtocol` | `"loso"`, `"lso"`, or `"bi_disjoint"` |
| `model_name` | `pa.string()` | `BaselineModelName` | `"eeg_classical"`, `"peripheral_classical"`, or `"multimodal_classical"` |
| `target` | `pa.string()` | `BaselineTarget` | `"valence"`, `"arousal"`, or `"stress"` |
| `fold_id` | `pa.int64()` | `int` (`ge=0`) | Contiguous fold index from `P1-S04` |
| `window_id` | `pa.int64()` | `int` (`ge=0`) | Foreign key to `manifest.parquet` |
| `subject_id` | `pa.string()` | `str` (`pattern=SUBJECT_ID_PATTERN`) | Subject ID for subject-level bootstrap in `P1-S12` |
| `y_true` | `pa.int64()` | `Literal[0, 1]` | Ground-truth binary label (`valence_bin`, `arousal_bin`, or `int(quadrant == "HALV")`) |
| `y_prob` | `pa.float64()` | `float` (`ge=0.0, le=1.0`, finite) | Positive-class probability from fold-local `Pipeline.predict_proba` |
| `y_pred` | `pa.int64()` | `Literal[0, 1]` | Predicted class (`1 if y_prob >= 0.5 else 0`) |

- Deterministic row sort order: `(protocol, model_name, target, fold_id, window_id)` ascending.
- Zero nulls, zero `NaN`/`Inf`, zero duplicate `(protocol, model_name, target, fold_id, window_id)` rows.
- All $27$ `(protocol, model_name, target)` combinations MUST be present.
- Exact split & manifest alignment: for every `(protocol, model_name, target)`, the set of `(fold_id, window_id)` pairs MUST exactly match `role == "test"` in the corresponding frozen `P1-S04` split Parquet; `subject_id` and `y_true` MUST match `manifest.parquet` for every `window_id`; and `y_pred` MUST equal `1 if y_prob >= 0.5 else 0`.

### 4.5 Baseline Summary Contract (`data/baselines/<dataset>/baseline_summary.json`)

```python
class ConfusionMatrixCounts(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    tn: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    tp: int = Field(ge=0)

class BaselineMetricEntry(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    protocol: SplitProtocol
    model_name: BaselineModelName
    target: BaselineTarget
    num_folds: int = Field(ge=3)
    n_test_samples: int = Field(ge=1)
    n_subjects: int = Field(ge=1)
    balanced_accuracy: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    auroc: float = Field(ge=0.0, le=1.0)
    confusion_matrix: ConfusionMatrixCounts

class BaselineSummary(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    generated_at_utc: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    feature_config_hash: str = Field(min_length=1)
    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_sha256_by_protocol: dict[SplitProtocol, str]
    oof_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entries: tuple[BaselineMetricEntry, ...]  # Exact length 27, sorted by (protocol, model_name, target)
    dvc_status: DvcStatus
    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
```

---

## 5. Module-by-Module Design

### 5.1 Window-Local Feature Extractors (`src/samav/features/`)

1. **`eeg_spectral.py`**:
   - `extract_eeg_spectral_window(eeg_window: NDArray[np.float64], sample_rate_hz: int, cfg: BaselinesConfig) -> tuple[NDArray[np.float64], NDArray[np.float64]]`:
     - Guard: `eeg_window.ndim == 2`, finite values, `cfg.bandpass_high_hz < sample_rate_hz / 2.0`.
     - Zero-phase FIR bandpass via `mne.filter.filter_data(np.ascontiguousarray(eeg_window, dtype=np.float64), sfreq=float(sample_rate_hz), l_freq=cfg.bandpass_low_hz, h_freq=cfg.bandpass_high_hz, method="fir", phase="zero", verbose="ERROR")`.
     - Welch segment/FFT clamping for `n_samples = eeg_window.shape[1]`: `eff_n_per_seg = min(cfg.welch_n_per_seg, n_samples)` and `eff_n_fft = max(min(cfg.welch_n_fft, n_samples), eff_n_per_seg)` (guaranteeing `eff_n_per_seg <= eff_n_fft <= n_samples`), passed to `mne.time_frequency.psd_array_welch(filtered, sfreq=float(sample_rate_hz), fmin=cfg.bandpass_low_hz, fmax=cfg.bandpass_high_hz, n_fft=eff_n_fft, n_per_seg=eff_n_per_seg, average="mean", verbose="ERROR")`.
     - Band power via inclusive frequency bin slicing `mask = (freqs >= band.low_hz) & (freqs <= band.high_hz)` (raising `FeatureExtractionError` if fewer than `2` bins fall in any band) integrated with `np.trapezoid(psd[:, mask], freqs[mask], axis=-1)`; `total_power = sum(band_powers) + cfg.psd_epsilon`; `rpsd = np.clip(band_power / total_power, 0.0, 1.0)`; `de = 0.5 * np.log(2.0 * np.pi * np.e * np.maximum(band_power, cfg.psd_epsilon))`.
     - Returns `(filtered_eeg, features_1d)` so `eeg_riemann.py` reuses the exact same `1–45 Hz` filtered EEG window without double-filtering!
2. **`eeg_riemann.py`**:
   - `extract_eeg_covariance_window(filtered_eeg: NDArray[np.float64], cfg: BaselinesConfig) -> NDArray[np.float64]`:
     - Computes `Covariances(estimator=cfg.cov_estimator).transform(filtered_eeg[np.newaxis, :, :])[0]`.
     - Enforces symmetry `cov = 0.5 * (cov + cov.T)`.
     - Checks `np.all(np.isfinite(cov))` and `np.linalg.eigvalsh(cov).min() > 0.0`. If not SPD, adds `cfg.cov_jitter_epsilon * np.eye(n_ch)` (escalating up to `1e-3 * np.eye(n_ch)`), raising `FeatureExtractionError` if still non-SPD.
3. **`peripheral.py`**:
   - `PERIPHERAL_FEATURE_COLUMNS: Final[tuple[str, ...]] = ("ppg_hr_mean", "ppg_rmssd", "ppg_sdnn", "ppg_pnn50", "eda_scl_mean", "eda_scl_std", "eda_scr_peaks_n", "eda_scr_amplitude_mean")`.
   - `extract_peripheral_window(ppg_window: NDArray[np.float64], eda_window: NDArray[np.float64], sample_rate_hz: int) -> tuple[NDArray[np.float64], bool]`:
     - Processes PPG and EDA independently in narrow `try ... except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, FloatingPointError, ArithmeticError, RuntimeError)` blocks (no blind `except Exception`, passing Ruff `BLE001`).
     - Replaces any `±Inf` with `float("nan")`.
     - Returns `(values_8, had_nan_fallback)`.
4. **`cache.py`**:
   - `compute_feature_config_hash(cfg: BaselinesConfig, sample_rate_hz: int) -> str`: deterministic SHA-256 over extraction-only parameters.
   - `_validate_npz_path(processed_dir, signal_path, *, max_npz_bytes) -> Path`: enforces exact `^signals/[A-Za-z0-9._-]+\.npz$` regex match, rejects symlinks on `processed_dir`, `processed_dir / "signals"`, and the `.npz` file, verifies `npz_path.resolve().is_relative_to(processed_dir.resolve())`, and checks `stat().st_size <= max_npz_bytes` (matching `src/samav/audit/probe.py::_validate_npz_path`).
   - `extract_or_load_classical_features(processed_dir, features_dir, cfg, *, dataset, is_synthetic, force_extract=False, require_cache=False, max_manifest_bytes=..., lock_timeout_seconds=..., stale_lock_ttl_seconds=..., clock=None) -> FeatureCacheBundle`:
     - Checks symlink safety and file size caps (`max_manifest_bytes`, `max_artifact_file_bytes`, `max_summary_json_bytes`) before reading.
     - If `not force_extract` and cache metadata + `manifest_sha256` + `feature_config_hash` + `window_ids_sha256` + `eeg_covariances.npy` shape match, loads and returns cached bundle (`cache_hit=True`) without acquiring any write lock.
     - If `require_cache` is `True` and the cache is missing or mismatched, raises `FeatureExtractionError` without writing or mutating `features_dir`.
     - Otherwise acquires a dedicated `pipeline_lock` on `features_dir.parent / f".{dataset}.features.lock"`, re-checks the cache under lock, streams subject `.npz` files one subject at a time via `_validate_npz_path` (bounded memory: never loads all subjects simultaneously), extracts window-local features in ascending `window_id` order, and writes `classical_features.parquet`, `eeg_covariances.npy`, and `feature_cache_meta.json` atomically via `.tmp` + `os.replace`.

### 5.2 Fold-Local Training & Verification (`src/samav/baselines/`)

1. **`trainer.py`**:
   - `_FoldFeatureBundle(tabular: NDArray[np.float64], covariances: NDArray[np.float64] | None)`
   - `_SelectTabular(BaseEstimator, TransformerMixin)` and `_SelectCovariances(BaseEstimator, TransformerMixin)`
   - `build_baseline_pipeline(model_name: BaselineModelName, cfg: BaselinesConfig) -> Pipeline`:
     - All three models accept `_FoldFeatureBundle` uniformly:
       - `peripheral_classical`: `Pipeline([("select", _SelectTabular()), ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler()), ("clf", LGBMClassifier(...))])`
       - `eeg_classical` / `multimodal_classical`: `Pipeline([("features", FeatureUnion([("tabular", tab_pipe), ("riemann", riemann_pipe)])), ("clf", LGBMClassifier(...))])`
   - `train_evaluate_combination(protocol, model_name, target, split_table, feature_bundle, manifest_map, cfg) -> tuple[list[OofPrediction], BaselineMetricEntry, list[str]]`:
     - Iterates over sorted `fold_id` values.
     - Slices strictly `train_idx` (`role == "train"`) and `test_idx` (`role == "test"`). Never touches `val` or `excluded` during fit, and never exposes `test` rows to `pipe.fit()`.
     - Handles single-class `y_train` guard (DEC-10).
     - Verifies pooled OOF `y_true` contains both classes (`0` and `1`), raising `BaselineError` if degenerate (DEC-10), then computes pooled OOF `balanced_accuracy`, `macro_f1`, `auroc`, and `confusion_matrix` across all test predictions in the protocol.
2. **`verifier.py`**:
   - `verify_baselines_dir(processed_dir, splits_dir, baselines_dir, baselines_cfg, splits_cfg, *, dataset, is_synthetic, check_dvc=True) -> BaselineVerificationResult`:
     - Read-only verification: symlink checks, byte-size caps (`max_manifest_bytes`, `max_split_parquet_bytes`, `max_artifact_file_bytes`, `max_summary_json_bytes`), Pydantic validation of `baseline_summary.json`, PyArrow load + full validation of `oof_predictions.parquet` (exact schema, zero nulls/NaNs, `y_prob in [0, 1]`, `y_pred == (1 if y_prob >= 0.5 else 0)`, all 27 combinations present, `oof_sha256` matches summary, live split SHA-256 matches summary, metric recomputation matches summary within `1e-9`).
     - Cross-checks every `(protocol, model_name, target)` slice against `manifest.parquet` and the corresponding frozen `P1-S04` split Parquet: exact `(fold_id, window_id)` set equality with `role == "test"` (rejects missing folds or leaked non-test rows), exact `subject_id` match, and exact `y_true` match against manifest labels (`valence_bin`, `arousal_bin`, `int(quadrant == "HALV")`).
   - `compute_per_subject_scores(oof_path: Path, *, protocol: SplitProtocol, target: BaselineTarget, max_bytes: int) -> list[SubjectModelScore]`:
     - Pure helper for UI Page 4 computing per-subject `balanced_accuracy` for each `model_name`. If an individual subject has only 1 ground-truth class in `y_true`, computes single-class accuracy/recall (`float(np.mean(y_pred == y_true))`) without invoking `balanced_accuracy_score` (zero warnings) and sets `single_class=True` on `SubjectModelScore`.
3. **`pipeline.py`**:
   - `BaselinesPipelineRequest` / `BaselinesPipelineResult` (strict Pydantic v2; rejects `require_cached_features=True` combined with `extract_only=True` or `force_extract=True`).
   - `resolve_baselines_roots(...)` resolving real vs. synthetic `processed_dir`, `splits_dir`, `features_dir`, `baselines_dir`.
   - `run_baselines_pipeline(request, *, tracking_backend=None, clock=None) -> BaselinesPipelineResult`:
     - Runs `dry_run` early return if requested (validates config, manifest, and split presence without acquiring locks or writing files).
     - Calls `extract_or_load_classical_features(...)` (which manages its own dedicated `features_dir.parent / f".{dataset}.features.lock"` only on cache write, leaving `baselines_dir.parent` untouched during `--extract-only`). If `request.extract_only`, returns immediately.
     - Acquires `pipeline_lock` on `baselines_dir.parent / f".{dataset}.baselines.lock"` (using `splits_cfg.lock_timeout_seconds` / `stale_lock_ttl_seconds`) for baseline training, atomic writes, and verification.
     - Loads all 3 frozen split Parquets (`loso`, `lso`, `bi_disjoint`) and calls `assert_no_leakage(...)` on each **before** any model training begins.
     - Runs all $27$ `(protocol, model_name, target)` combinations deterministically.
     - Atomically writes `oof_predictions.parquet` and `baseline_summary.json`.
     - Runs `verify_baselines_dir(...)` to self-verify outputs locally before any cloud call (local-first: a subsequent MLflow failure never corrupts or deletes verified local artifacts).
     - If `not request.skip_cloud and not request.synthetic and config.tracking is not None`: opens the parent `mlflow_run(parent_request, backend=tracking_backend) as parent_handle` (`run_name=baselines_cfg.mlflow_parent_run_name`), uploads `baseline_summary.json` and `oof_predictions.parquet`, and inside the parent context opens all $27$ nested child runs reusing `backend=parent_handle.backend` (single `TrackingBackend` instance across all 28 runs; child failures propagate and mark the parent `FAILED`). Each child uses `run_name=f"{entry.protocol}-{entry.model_name}-{entry.target}"` (max 40 chars, `SAFE_IDENTIFIER_PATTERN`), `parent_run_id=parent_handle.summary.run_id`, tags `{"dataset", "protocol", "model_name", "target", "split_sha256", "feature_config_hash"}`, and logs `balanced_accuracy`, `macro_f1`, `auroc`, `num_folds`, `n_test_samples`, and `n_subjects`.

### 5.3 CLI (`src/samav/cli/main.py`) & UI (`src/samav/ui/pages/04_classical_baselines.py`)

- **CLI (`baselines_app` mounted as `samav baselines`):**
  - `samav baselines run <dataset>` (`--synthetic`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--features-dir`, `--baselines-dir`, `--config-dir`, `-o/--override`, `--extract-only`, `--force-extract`, `--require-cached-features`, `--skip-cloud`, `--skip-dvc`, `--dry-run`): prints a Rich R1.1 leaderboard table (Protocol, Model, Target, Balanced Acc, Macro-F1, AUROC) + cache hit/miss status + MLflow parent run ID.
  - `samav baselines verify <dataset>` (`--synthetic`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--baselines-dir`, `--config-dir`, `--skip-dvc`, `--format text|json`): exits `0` on pass, `1` on fail.
- **UI Page 4 (`04_classical_baselines.py`):**
  - **Sidebar:** Dataset (`deap`), Scope (`Synthetic` / `Real`), `Skip Cloud (MLflow)` (auto-checked & disabled for Synthetic), `Force Re-extract Features` checkbox, `Run Classical Baselines` button.
  - **State Lifecycle:** Separate durable `st.session_state` keys (`baselines_last_error`, `baselines_last_banner`, `baselines_last_context`). Reset stale error/banner on dataset/scope switch and before executing actions. Process button click before reading cached verification results; call `st.cache_data.clear()` on run completion.
  - **Views:**
    1. **R1.1 Baseline Leaderboard:** Filterable by protocol & target (`st.dataframe(..., width="stretch", hide_index=True)`).
    2. **Modality Comparison Chart (Plotly `go.Bar`):** Grouped bar comparing `eeg_classical` vs `peripheral_classical` vs `multimodal_classical` across `valence`, `arousal`, and `stress` for selected protocol & metric.
    3. **Confusion Matrix (Plotly `go.Heatmap`):** Precomputed `[[tn, fp], [fn, tp]]` for selected `(protocol, model_name, target)`.
    4. **Per-Subject Variance Boxplot (Plotly `go.Box`):** Per-subject Balanced Accuracy distribution across the 3 models for selected `(protocol, target)` via `compute_per_subject_scores`.

---

## 6. Security, Concurrency, Bounds & Zero-Manual-Lookup

- **Symlink & Path Safety:** Every input/output directory and file (`manifest.parquet`, split Parquets, `signals/*.npz`, `classical_features.parquet`, `eeg_covariances.npy`, `feature_cache_meta.json`, `oof_predictions.parquet`, `baseline_summary.json`) is checked with `.is_symlink()` before reading or writing. Dataset identifier is validated against `SAFE_IDENTIFIER_PATTERN`. In `cache.py`, every `signal_path` from `manifest.parquet` is validated via `_validate_npz_path` (matching `src/samav/audit/probe.py`): strict `^signals/[A-Za-z0-9._-]+\.npz$` regex, symlink rejection on `processed_dir`, `signals/`, and the `.npz` archive, and `resolved.is_relative_to(processed_dir.resolve())` containment verification.
- **Atomic Writes & Concurrency:** Feature extraction/caching acquires a dedicated `samav.utils.locking.pipeline_lock` on `features_dir.parent / f".{dataset}.features.lock"`; baseline training/writes acquire a separate `pipeline_lock` on `baselines_dir.parent / f".{dataset}.baselines.lock"` (both using `SplitsConfig` lock timeout/stale TTL, with `DatasetConfig` fallback during `--extract-only`). All files are written atomically via `.tmp` + `os.replace`.
- **Bounds:** File sizes checked against `SplitsConfig` (`max_manifest_bytes`, `max_split_parquet_bytes`) and `BaselinesConfig` (`max_npz_bytes`, `max_artifact_file_bytes`, `max_summary_json_bytes`); window counts bounded by `max_windows`; `np.load(..., allow_pickle=False)` enforced everywhere; UI cache bounded by `ui_cache_entries`.
- **Zero-Manual-Lookup:** No new cloud infrastructure or manual credential lookup is required. MLflow tracking URI and DVC remote resolve automatically from existing `configs/tracking/mlflow.yaml`, `.dvc/config`, and `scripts/control_plane.py` (`P1-S02`).

---

## 7. Testability & Verification Plan

### 7.1 Offline Test Suites (Zero Live Network, Zero AWS Credentials)

1. **`tests/test_classical_features.py`:**
   - Exact $320$-column EEG spectral output (`160` rPSD in `[0, 1]` + `160` finite DE) on synthetic `128 Hz` `30 s` windows; verifies `rPSD` sums to `1.0` per channel.
   - Valid symmetric SPD `32 x 32` covariances (`eigvalsh > 0`), plus jitter fallback test on a degenerate/constant channel.
   - NeuroKit2 PPG & EDA extraction on realistic synthetic signals, plus flatline/noisy fallback test confirming `NaN` emission without crashing.
   - Feature cache idempotency test: second call with identical config hits cache without re-running extractors; changing `lgbm_n_estimators` still hits cache; changing `welch_n_fft` or `--force-extract` invalidates cache.
2. **`tests/test_classical_baselines.py`:**
   - End-to-end offline pipeline on 4-subject synthetic DEAP (`sr=128 Hz`, `window_sec=30`): runs `samav baselines run deap --synthetic --skip-cloud --skip-dvc` and `samav baselines verify deap --synthetic --skip-dvc` via `CliRunner`, asserting exit code `0`, all $27$ `(protocol, model_name, target)` combinations present, zero NaNs, valid `[0, 1]` probabilities, and exact `oof_predictions.parquet` schema for `P1-S12`.
   - Zero-leakage verification: confirms `assert_no_leakage` is invoked before training and rejects tampered splits (`LeakageError` -> exit code `1`); confirms `TangentSpace` and `StandardScaler` are fit strictly on `train` fold rows.
   - Tamper detection: corrupting `oof_predictions.parquet` or `baseline_summary.json` causes `samav baselines verify` to fail with exit code `1`.
   - MLflow parent/child logging test with `_FakeTrackingBackend`: asserts 1 parent run (`r1.1-classical-baselines`) + 27 child runs carrying `mlflow.parentRunId == parent_run_id`, `split_sha256`, and metrics.
   - Config param-count contract test: asserts `len(_flatten_mapping(cfg.model_dump(mode="json"))) <= MAX_RUN_PARAMS`.
3. **`tests/test_ui_classical_baselines.py`:**
   - Offline `AppTest` rendering `04_classical_baselines.py` on synthetic DEAP baselines: verifies leaderboard dataframe, modality comparison bar chart, confusion matrix heatmap, per-subject boxplot, 1-click button execution, and clean state reset on scope switch.
4. **Updated `tests/test_boundaries.py` & `tests/test_repo_hygiene.py`:**
   - AST isolation, subprocess import probes, and `.gitignore` coverage for `data/features/`, `data/baselines/`, `*.npy`.

### 7.2 Exact Quality-Gate & CI Verification Commands

Copied verbatim from `.github/workflows/ci.yml`:

```bash
uv sync --frozen --group ui --group biosignal
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
```

And offline synthetic CLI smoke chain (added to `.github/workflows/ci.yml`):

```bash
uv run samav data run deap --synthetic --subjects 4 --skip-cloud
uv run samav data verify deap --synthetic
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav splits verify deap --synthetic --skip-dvc
uv run samav baselines run deap --synthetic --skip-cloud --skip-dvc
uv run samav baselines verify deap --synthetic --skip-dvc
```
