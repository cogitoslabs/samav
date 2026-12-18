title: "SAMAV Feature Spec P1-S06: Classical EEG & Peripheral Baselines"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S06"
version: "0.1"
status: Ready for Implementation
date: 2026-12-16
tags:

* SAMAV

* phase-1

* R1-1

* feature-spec

* P1-S06

* baselines

* EEG

* PPG

* EDA

* MLOps

* streamlit
  aliases:

* P1-S06 Spec

* SAMAV P1-S06 Classical Baselines

# Feature Spec P1-S06: Classical EEG & Peripheral Baselines

> \[!abstract\] Feature Summary
> This specification defines **P1-S06**, the final story of **SAMAV Release R1.1**. It builds modular, leak-free classical baselines for **EEG** (**MNE-Python** + **pyRiemann**), **Peripheral** signals (**NeuroKit2** **PPG**/**EDA**), and **Multimodal** fusion (**LightGBM**) on **DEAP**. It caches window-level features once, fits all scalers and Riemannian tangent projections strictly inside training folds, freezes pooled out-of-fold predictions for `P1-S12` bootstrap tests, and adds **Page 4 (`04_classical_baselines.py`)** to the **SAMAV Workbench** (**Streamlit** + **Plotly**).

| Field | Value | 
| ----- | ----- | 
| **Story ID** | `P1-S06` | 
| **Phase / Release** | Phase 1 / R1.1 (Classical Baseline & Day-0 MLOps Spine) | 
| **Dependencies** | `P1-S02` (DVC & MLflow), `P1-S03` (DEAP Canonicalization), `P1-S04` (Frozen Splits) | 
| **Unblocks** | `P1-S11` (Teacher Training — frozen R1.1 yardstick), `P1-S12` (Paired Subject-Level Bootstrap CI), **R1.1 Gate Sign-Off** | 

## 1. Objective and Scope

### 1.1 Objective

Establish an honest, reproducible classical **ML** yardstick on **DEAP** across **LOSO**, **LSO**, and **Bi-Disjoint** splits. Every downstream deep foundation model in Releases **R1.2** and **R1.3** must statistically beat these frozen baselines to pass **Gate 1**.

### 1.2 Design Validation (Two Key Decisions)

> \[!tip\] Architecture Decisions
> 1. **Cache Window Features Once, Fit Transforms Per Fold:** Computing **MNE-Python** spectral power and **NeuroKit2** **HRV**/**EDA** features on $5{,}120$ windows takes several minutes. Computing them **once** per `window_id` into `features.parquet` (using strictly within-window math, zero cross-window stats) lets you run **LOSO**, **LSO**, and **Bi-Disjoint** in seconds. Any cross-window transform—`StandardScaler`, `SimpleImputer`, and `pyRiemann` **TangentSpace** reference mean—is fit **strictly inside each training fold** via `sklearn.pipeline.Pipeline`.
> 2. **Save Pooled Out-of-Fold Predictions Now:** `P1-S12` requires paired subject-level bootstrap 95% confidence intervals against these baselines. Saving `oof_predictions.parquet` keyed by `window_id` right now means `P1-S12` can compare the Phase 1 Teacher against `P1-S06` instantly without ever re-running classical training.

### 1.3 In Scope (P1-S06)

* **Modular Feature Extractors (`src/samav/features/`):**

  * **EEG Spectral (`eeg_spectral.py`):** Per-window relative Power Spectral Density (**rPSD**) and Differential Entropy (**DE**) across $5$ standard frequency bands ($\delta, \theta, \alpha, \beta, \gamma$) for all $32$ EEG channels ($320$ features).

  * **EEG Riemannian (`eeg_riemann.py`):** Per-window $32 \times 32$ regularized covariance matrices (cached as `.npy`), projected via `pyRiemann` `TangentSpace(metric="riemann")` **strictly inside each training fold**.

  * **Peripheral (`peripheral.py`):** **NeuroKit2** **PPG** (**HRV**: `HR_Mean`, `RMSSD`, `SDNN`, `pNN50`) and **EDA** (`SCL_Mean`, `SCL_Std`, `SCR_Peaks_N`, `SCR_Amplitude_Mean`) features with safe fallback NaN handling for noisy windows.

* **Three Classical Baseline Models (`src/samav/baselines/`):**

  1. `eeg_classical`: EEG spectral (`rPSD` + `DE`) + fold-local Riemannian tangent features $\rightarrow$ **LightGBM**.

  2. `peripheral_classical`: **NeuroKit2** PPG + EDA features $\rightarrow$ **LightGBM**.

  3. `multimodal_classical`: Concatenated EEG + Peripheral features $\rightarrow$ **LightGBM**.

* **Three Separate Targets Across Three Frozen Splits:** Report **Valence**, **Arousal**, and **Stress** (`HALV` quadrant vs. rest) separately across `loso.parquet`, `lso.parquet`, and `bi_disjoint.parquet` from `P1-S04`.

* **Unified CLI Extension (`samav baselines ...`):** One-command `samav baselines run deap` and `samav baselines verify deap`.

* **SAMAV Workbench Page 4 (`04_classical_baselines.py`):** Interactive leaderboard table, modality comparison bar charts, confusion matrices, and per-subject score distributions.

* **DVC, MLflow & CI Integration:** Tracks cached classical features and `oof_predictions.parquet` in **DVC**, logs all baseline runs and locked configs to `dev` **MLflow**, and runs an offline synthetic smoke test in **GitHub Actions CI**.

### 1.4 Out of Scope (Deferred to Later Stories)

* Frozen foundation model embeddings (`LUNA`, `REVE`, `NormWear-2`, `EDAMAME`) (`P1-S08`, `P1-S09`, `P1-S13`).

* Per-subject resting-state baseline centroid subtraction (`P1-S10`).

* Paired subject-level bootstrap 95% **CI** statistical significance testing (`P1-S12`, which consumes `oof_predictions.parquet` produced here).

## 2. Modular Architecture and Repository Additions

### 2.1 High-Level Data Flow

```
  data/processed/<dataset>/signals/*.npz + manifest.parquet  (P1-S03)
  data/splits/<dataset>/{loso,lso,bi_disjoint}.parquet       (P1-S04)
                        |
                        v  (Step 1: Window-Only Feature Cache, Run Once)
      src/samav/features/
         ├── eeg_spectral.py   -> rPSD + DE (320 cols)
         ├── eeg_riemann.py    -> (N, 32, 32) SPD Covariances
         └── peripheral.py     -> NeuroKit2 PPG HRV + EDA
                        |
                        v
      data/features/<dataset>/
         ├── classical_features.parquet
         └── eeg_covariances.npy
                        |
                        v  (Step 2: Fold-Local Sklearn Pipelines)
      src/samav/baselines/trainer.py
         [SimpleImputer -> StandardScaler / TangentSpace -> LightGBM]
         Fit strictly on train; tune/check on val; score untouched test
                        |
                        v
      data/baselines/<dataset>/
         ├── oof_predictions.parquet   (Consumed by P1-S12 Bootstrap CI)
         └── baseline_summary.json     (Balanced Acc, Macro-F1, AUROC)
                        |
            +-----------+-----------+
            v                       v
  CLI: samav baselines verify   UI: samav ui (04_classical_baselines.py)
            |
            v
  GitHub Actions CI + DVC (dev S3) + MLflow (dev)

```

### 2.2 New Files Added to `samav/`

```
samav/
├── configs/
│   └── baselines/
│       └── classical.yaml                 # Band ranges, LightGBM params, seed=42
├── src/
│   └── samav/
│       ├── cli/
│       │   └── main.py                    # Extended with `samav baselines run/verify`
│       ├── features/
│       │   ├── __init__.py
│       │   ├── eeg_spectral.py            # MNE-Python Welch rPSD & DE (5 bands)
│       │   ├── eeg_riemann.py             # Shrinkage SPD covariance extractor
│       │   └── peripheral.py              # NeuroKit2 PPG (HRV) & EDA extractor
│       ├── baselines/
│       │   ├── __init__.py
│       │   ├── schemas.py                 # Pydantic v2 OofPrediction & BaselineSummary
│       │   ├── trainer.py                 # Fold-local Pipeline runner (zero leakage)
│       │   └── pipeline.py                # Orchestrator: extract -> train -> verify -> MLflow
│       └── ui/
│           └── pages/
│               └── 04_classical_baselines.py  # Page 4: Classical Leaderboard & Per-Subject UI
├── tests/
│   ├── test_classical_features.py         # Tests EEG rPSD/DE, SPD covariances, NeuroKit2
│   └── test_classical_baselines.py        # Tests fold-local training & OOF schema on synthetic
├── dvc.yaml                               # Adds `features` and `baselines` stages
└── data/
    ├── features/deap/                     # Gitignored cached features (DVC-tracked)
    └── baselines/deap/                    # Gitignored OOF predictions & JSON summary

```

## 3. Functional Requirements

### FR-1: Window-Local Classical Feature Extraction (`src/samav/features/`)

All feature extractors operate **strictly within a single** $30\text{ s}$ **window** (`[start_sample:end_sample]`) with zero cross-window statistics:

* **EEG Spectral (`eeg_spectral.py`):**

  * Apply zero-phase bandpass filter ($1\text{--}45\text{ Hz}$) per window using **MNE-Python**.

  * Compute Welch Power Spectral Density across $5$ canonical bands: $\delta$ ($1\text{--}4\text{ Hz}$), $\theta$ ($4\text{--}8\text{ Hz}$), $\alpha$ ($8\text{--}13\text{ Hz}$), $\beta$ ($13\text{--}30\text{ Hz}$), and $\gamma$ ($30\text{--}45\text{ Hz}$).

  * Output $160$ **rPSD** features (band power / total power) and $160$ **DE** features ($\frac{1}{2}\ln(2\pi e \sigma^2_{\text{band}})$).

* **EEG Covariance (`eeg_riemann.py`):**

  * Compute regularized $32 \times 32$ Symmetric Positive Definite (**SPD**) covariance matrices (`pyriemann.estimation.Covariances(estimator="lwf")`) per window and save to `eeg_covariances.npy`.

* **Peripheral (`peripheral.py`):**

  * Process $30\text{ s}$ **PPG** ($128\text{ Hz}$) with **NeuroKit2** (`nk.ppg_process`) to extract `HR_Mean`, `RMSSD`, `SDNN`, and `pNN50`.

  * Process $30\text{ s}$ **EDA** ($128\text{ Hz}$) with **NeuroKit2** (`nk.eda_process`) to extract `SCL_Mean`, `SCL_Std`, `SCR_Peaks_N`, and `SCR_Amplitude_Mean`.

  * Wrap each window in safe exception handling: if a noisy window fails peak detection, emit `NaN` for that feature (imputed fold-locally during training) rather than crashing the batch.

### FR-2: Strictly Fold-Local Training & Evaluation (`trainer.py`)

* Load frozen splits (`loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`) from `P1-S04` and call `assert_no_leakage` before training begins.

* For each `(protocol, model_name, target, fold_id)`:

  * Fit `SimpleImputer(strategy="median")`, `StandardScaler()`, `pyRiemann.TangentSpace(metric="riemann")` (for EEG models), and `LGBMClassifier(random_state=42, class_weight="balanced")` **strictly on `role == "train"`**.

  * Score untouched `role == "test"` windows and collect probabilities (`y_prob`) and predictions (`y_pred`).

* **Three Separate Targets:**

  * `valence`: `valence_bin` ($0/1$).

  * `arousal`: `arousal_bin` ($0/1$).

  * `stress`: Binary indicator `quadrant == "HALV"` ($1$ = Fear/Anxiety/Stress, $0$ = all other quadrants).

* **Pooled Out-of-Fold Metrics:** Compute **Balanced Accuracy**, **Macro-F1**, and **AUROC** on the pooled out-of-fold test predictions for every `(protocol, model_name, target)` combination.

### FR-3: Frozen Out-of-Fold Prediction Contract (`oof_predictions.parquet`)

Save `data/baselines/<dataset>/oof_predictions.parquet` validated by **Pydantic v2** so `P1-S12` can run paired subject-level bootstrap tests without re-running `P1-S06`:

| Column | Type | Description | 
| ----- | ----- | ----- | 
| `protocol` | `str` | `"loso"`, `"lso"`, or `"bi_disjoint"` | 
| `model_name` | `str` | `"eeg_classical"`, `"peripheral_classical"`, or `"multimodal_classical"` | 
| `target` | `str` | `"valence"`, `"arousal"`, or `"stress"` | 
| `fold_id` | `int` | Fold index from `P1-S04` | 
| `window_id` | `int` | Foreign key to `manifest.parquet` | 
| `subject_id` | `str` | Subject identifier (required for subject-level bootstrap in `P1-S12`) | 
| `y_true` | `int` | Ground-truth binary label (`0/1`) | 
| `y_prob` | `float` | Predicted positive-class probability $\in [0.0, 1.0]$ | 
| `y_pred` | `int` | Predicted binary class (`0/1`) | 

### FR-4: Unified CLI Extension (`samav baselines ...`)

Extend `src/samav/cli/main.py` with two intuitive commands:

1. **`uv run samav baselines run deap`**

   * Extracts and caches classical features (skips extraction automatically if `classical_features.parquet` already matches the current config hash).

   * Trains all $3$ models across all $3$ protocols and $3$ targets ($27$ combinations), writes `oof_predictions.parquet` and `baseline_summary.json`, logs all runs to `dev` **MLflow** (supports `--skip-cloud`), and prints a **Rich** leaderboard table.

2. **`uv run samav baselines verify deap`**

   * Read-only verification command. Validates `oof_predictions.parquet` and `baseline_summary.json`, checks that all $27$ `(protocol, model_name, target)` combinations exist with zero NaNs and valid probability bounds $[0, 1]$, and exits with code `0` (pass) or `1` (fail).

### FR-5: SAMAV Workbench UI — Page 4 (`04_classical_baselines.py`)

Drop `src/samav/ui/pages/04_classical_baselines.py` into the **Streamlit** Workbench (zero business logic in UI code):

1. **R1.1 Baseline Leaderboard:** Filterable table showing **Balanced Accuracy**, **Macro-F1**, and **AUROC** across `eeg_classical`, `peripheral_classical`, and `multimodal_classical` for `LOSO`, `LSO`, and `Bi-Disjoint`.

2. **1-Click Trigger (Sidebar):** Select dataset (`deap`) and click **Run Classical Baselines** to execute or refresh cached results.

3. **Modality Comparison Chart (Plotly):** Grouped bar chart comparing EEG-only vs. Peripheral-only vs. Multimodal across Valence, Arousal, and Stress.

4. **Per-Subject Variance Boxplot (Plotly):** Shows per-subject Balanced Accuracy distribution so users immediately see inter-subject variability before `P1-S10` baseline normalization.

## 4. Foundational MLOps and CI/CD Hooks

* **Optional Dependency Group (`[biosignal]`):** Add `mne`, `pyriemann>=0.12`, `neurokit2>=0.3.0`, and `lightgbm` under `[project.optional-dependencies]` in `pyproject.toml` so core utilities stay lightweight.

* **DVC Pipeline (`dvc.yaml`):** Adds two reproducible stages—`features` (`data/features/deap/`) and `baselines` (`data/baselines/deap/`)—synced to the `dev` encrypted S3 remote.

* **MLflow Logging:** Logs a parent run (`r1.1-classical-baselines`) with child runs per `(protocol, model_name, target)` storing locked Hydra configs, `split_sha256` from `P1-S04`, Git **SHA**, **Balanced Accuracy**, **Macro-F1**, **AUROC**, `baseline_summary.json`, and `oof_predictions.parquet`.

* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds two fast offline tests using the 4-subject synthetic DEAP fixture:

  1. `test_classical_features.py`: Verifies exact $320$-column EEG spectral shape, valid **SPD** covariance matrices, and graceful NeuroKit2 feature extraction.

  2. `test_classical_baselines.py`: Runs `samav baselines run deap --skip-cloud` and `samav baselines verify deap` on synthetic DEAP and asserts exit code `0` and all $27$ OOF combinations present.

## 5. Technology Stack (Scoped to P1-S06)

| Tool / Library | Target Version | Dependency Group | Role in P1-S06 | 
| ----- | ----- | ----- | ----- | 
| **MNE-Python** | Latest stable | `biosignal` | EEG bandpass filtering and Welch **rPSD** / **DE** extraction. | 
| **pyRiemann** | `>= 0.12` | `biosignal` | Regularized **SPD** covariances and fold-local Riemannian Tangent Space. | 
| **NeuroKit2** | `>= 0.3.0` | `biosignal` | **PPG** (**HRV**) and **EDA** (tonic/phasic) classical feature extraction. | 
| **LightGBM & scikit-learn** | Latest stable | `biosignal` / Core | Fold-local `Pipeline` (`SimpleImputer`, `StandardScaler`, `LGBMClassifier`). | 
| **Pydantic & Hydra** | `>= 2.14` / `>= 1.3.8` | Core | Schema validation and locked baseline hyperparameter configs. | 
| **Typer & Rich** | Latest stable | Core | Extends `samav` CLI with `baselines run` and `baselines verify`. | 
| **DVC & MLflow** | `>= 3.67.1` / `>= 3.18.0` | `mlops` | Versions cached features/OOF predictions and freezes R1.1 baseline runs. | 
| **Streamlit & Plotly** | `>= 1.40` / `>= 5.24` | `ui` (optional) | Renders `04_classical_baselines.py` leaderboard and subject boxplots. | 

## 6. Verification and Acceptance Criteria (Definition of Done)

`P1-S06` is complete (and **Release R1.1 Gate** is satisfied) when **all** seven criteria below pass:

* \[ \] **One-Command Run & Verify:** `uv run samav baselines run deap --skip-cloud` and `uv run samav baselines verify deap` complete cleanly with exit code `0`.

* \[ \] **Zero Leakage Enforced:** All scalers, imputers, and `pyRiemann` `TangentSpace` projections are fit strictly inside `role == "train"` via `sklearn.pipeline.Pipeline` after `assert_no_leakage` passes.

* \[ \] **All 27 Combinations Frozen:** `oof_predictions.parquet` contains valid, NaN-free predictions for all $3$ models $\times$ $3$ protocols $\times$ $3$ targets (`valence`, `arousal`, `stress`).

* \[ \] **Feature Cache Idempotency:** Re-running `samav baselines run deap` reuses cached `classical_features.parquet` without recomputing MNE/NeuroKit2 features.

* \[ \] **DVC & MLflow Synced:** `data/features/deap/` and `data/baselines/deap/` are pushed to `dev` S3 via DVC, and all $27$ baseline scores + configs are logged in `dev` **MLflow**.

* \[ \] **Workbench UI Verified:** `uv run samav ui` opens `04_classical_baselines.py`, displaying the R1.1 leaderboard, modality comparison chart, and per-subject accuracy boxplots.

* \[ \] **CI Green:** GitHub Actions passes `test_classical_features.py` and `test_classical_baselines.py` offline with zero AWS credentials.

## 7. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S06 | 
| ----- | ----- | ----- | 
| **Riemannian Mean Leakage** | Fitting `TangentSpace` across all windows leaks test-subject geometry into training. | Cache raw per-window SPD covariances only; fit `TangentSpace` strictly inside each fold's `train` Pipeline. | 
| **NeuroKit2 Crash on Noisy Windows** | A single flat or noisy PPG/EDA window aborts the entire 5,120-window extraction. | Wrap per-window extraction in safe exception handling emitting `NaN`, imputed fold-locally with `SimpleImputer`. | 
| **Missing OOF Predictions for `P1-S12`** | Forces re-running classical models during Gate 1 bootstrap testing. | Persist `oof_predictions.parquet` keyed by `window_id` and `subject_id` in DVC and MLflow now. | 
| **Slow Iteration Loop** | Re-extracting MNE/NeuroKit2 features on every hyperparameter tweak wastes time. | Cache window-local features once in `classical_features.parquet` keyed by config hash. | 

## 8. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition | 
| ----- | ----- | 
| **AUROC** | **Area Under the Receiver Operating Characteristic Curve** — threshold-free classification score ($0.5$ = random, $1.0$ = perfect). | 
| **AWS** | **Amazon Web Services** — cloud platform hosting SAMAV's encrypted S3 storage and MLflow tracking. | 
| **Bi-Disjoint** | Clean evaluation split where test folds contain **both** unseen subjects and unseen stimuli simultaneously. | 
| **CI** | **Continuous Integration** (or **Confidence Interval** in statistics) — automated PR checks / statistical uncertainty bounds. | 
| **CLI** | **Command-Line Interface** — terminal commands (`samav baselines ...`) used to run and verify baselines. | 
| **DE** | **Differential Entropy** — classical EEG frequency-band complexity feature. | 
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset. | 
| **DoD** | **Definition of Done** — checklist of testable criteria required to close a feature story. | 
| **DVC** | **Data Version Control** — tool that versions cached features and predictions in S3 outside Git. | 
| **EDA** | **Electrodermal Activity** — skin electrical conductivity changes driven by sweat gland activity. | 
| **EEG** | **Electroencephalography** — scalp sensors measuring electrical brainwave activity. | 
| **FR** | **Functional Requirement** — specific capability or behavior a feature must deliver. | 
| **HALV** | **High-Arousal Low-Valence** — SAMAV's primary Stress / Fear / Anxiety target quadrant. | 
| **HRV** | **Heart Rate Variability** — beat-to-beat timing variation in heart rate (`RMSSD`, `SDNN`, `pNN50`). | 
| **JSON** | **JavaScript Object Notation** — structured text format used for `baseline_summary.json`. | 
| **LOSO** | **Leave-One-Subject-Out** — subject-disjoint evaluation testing generalization to unseen people. | 
| **LSO** | **Leave-Stimulus-Out** — evaluation protocol testing generalization to unseen video clips. | 
| **ML** | **Machine Learning** — statistical models trained to detect patterns in physiological data. | 
| **MLOps** | **Machine Learning Operations** — automated practices for data lineage, tracking, and validation gates. | 
| **NaN** | **Not a Number** — missing/invalid floating-point value handled safely via fold-local imputation. | 
| **OOF** | **Out-of-Fold** — test-set predictions collected across all cross-validation folds without leakage. | 
| **PPG** | **Photoplethysmography** — optical light sensor measuring blood volume pulse. | 
| **RMSSD** | **Root Mean Square of Successive Differences** — standard short-term HRV metric. | 
| **rPSD** | **Relative Power Spectral Density** — proportion of EEG power within a given frequency band. | 
| **S3** | **Simple Storage Service** — AWS object storage hosting versioned datasets and artifacts. | 
| **SAMAV** | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system. | 
| **SCL / SCR** | **Skin Conductance Level** (slow tonic baseline) / **Skin Conductance Response** (fast phasic sweat peaks). | 
| **SDNN** | **Standard Deviation of NN Intervals** — overall heart rate variability metric. | 
| **SHA** | **Secure Hash Algorithm** — cryptographic fingerprint identifying Git commits and frozen splits. | 
| **SPD** | **Symmetric Positive Definite** — mathematical matrix property required for Riemannian EEG covariance geometry. | 
| **UI** | **User Interface** — browser-based SAMAV Workbench built with Streamlit and Plotly. | 
