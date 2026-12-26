---
title: "SAMAV Feature Spec P1-S10: Per-Subject Baseline Normalization"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S10"
version: "0.2"
status: "Ready for Implementation"
date: 2026-12-25
tags:
  - SAMAV
  - phase-1
  - R1-2
  - feature-spec
  - P1-S10
  - normalization
  - baseline-subtraction
  - leakage-free
  - MLOps
  - streamlit
aliases:
  - P1-S10 Spec
  - SAMAV P1-S10 Baseline Normalization
---

# Feature Spec P1-S10: Per-Subject Baseline Normalization

> [!abstract] Feature Summary
> This specification defines **P1-S10 (v0.2)**, the fourth story of **SAMAV Release R1.2**. It removes individual physiological trait bias and cross-modality scale drift from frozen foundation embeddings (**P1-S08** EEG and **P1-S09** PPG, and pre-wired for **P1-S13** EDA) with **zero data leakage**: (1) per-subject unlabeled $120\text{ s}$ pre-trial resting centroid subtraction for **EEG** (and optional Hydra ablation for **PPG**/**EDA**), followed by `all_train` post-centering fold-local standardization to remove $30\text{ s}$-vs-$3\text{ s}$ duration offsets and equalize modality variance entering **P1-S11** fusion; and (2) strictly `train`-only calm/neutral (`low_arousal_or_neutral_train`, with deterministic small-fold fallback) fold-local standardization across **P1-S04**'s **LOSO**, **LSO**, and **Bi-Disjoint** splits for peripheral embeddings. It runs in seconds on CPU ($100\%$ torch/scipy-free), quantifies subject-cluster suppression before vs. after normalization, versions outputs in **DVC**/**MLflow**, and adds **Page 8 (`08_baseline_normalization.py`)** to the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S10` |
| **Version** | `0.2` (Spec-reviewed & human-approved: locked per-modality `ModalityNormalizationConfig` defaults, calm/neutral peripheral calibration subset with `min_calibration_windows=32` fallback, post-centering EEG fold z-score, unconditional `fold_stats.parquet` + conditional centering artifacts, live `P1-S04`/`P1-S08`/`P1-S09` PyArrow/hash contracts, ISVR math, DVC multi-out layout, and security bounds) |
| **Phase / Release** | Phase 1 / R1.2 (Frozen Foundation Multimodal Teacher — DEAP) |
| **Dependencies** | `P1-S04` (Leak-Free Split Engine), `P1-S08` (EEG FM Cache), `P1-S09` (PPG FM Cache) |
| **Unblocks** | `P1-S11` (Multimodal Teacher Training), `P1-S13` (EDA FM Integration), `P1-S16` (Subject-Identity Linear Probe Audit) |

---

## 1. Solution Validation & Design Decisions

### 1.1 Locked Per-Modality Defaults & Artifact Contract (`SPEC-1`, `SPEC-2` Resolved)

Per human review and empirical verification against live cached DEAP artifacts (`data/embeddings/deap/{eeg/luna,eeg/reve,ppg/normwear2}` and `data/splits/deap/*.parquet`), `configs/normalization/default.yaml` locks the following orthogonal per-modality defaults (`eda` is pre-wired identically to `ppg` so `P1-S13` requires zero schema refactoring):

| Config Field / Emitted Artifact | EEG (`luna` / `reve` / `mock`) | PPG (`normwear2` / `mock`) & Future EDA (`P1-S13`) |
| :--- | :--- | :--- |
| `apply_subject_baseline_centering` | `true` (default; $120\text{ s}$ unlabeled pre-trial centroid) | `false` (default; `true` via Hydra override for ablation) |
| `apply_fold_local_zscore` | `true` (default, post-centering; `false` for ablation) | `true` (default; `false` for ablation) |
| `fold_calibration_subset` | `"all_train"` (resting origin already removed) | `"low_arousal_or_neutral_train"` (`"all_train"` override) |
| `min_calibration_windows` | `32` (fallback to `"all_train"` + audit flag) | `32` (fallback to `"all_train"` + audit flag) |
| `subject_centroids.parquet` & `window_embeddings_centered.parquet` | Emitted & verified (Gates 1, 2, 3, 5) | Emitted **only** when `apply_subject_baseline_centering: true` (asserted absent & stale files unlinked when `false`) |
| `fold_stats.parquet` | **Always emitted & verified** (Gates 1, 2, 3, 4) | **Always emitted & verified** (Gates 1, 2, 3, 4) |
| `normalization_audit.json` | **Always emitted** (records active flags, fallback folds & `emitted_artifacts`) | **Always emitted** (records active flags, fallback folds & `emitted_artifacts`) |

### 1.2 Validated Architectural Decisions

1. **Calm/Neutral Fold-Local Peripheral Calibration (`low_arousal_or_neutral_train`, Honoring Solution Spec §3.2 & Phase 4 Parity):**
   * `Solution Specificaiton.md` §3.2 requires normalizing $30\text{ s}$ peripheral embeddings using fold-local low-arousal/neutral windows offline to mirror Phase 4 Day-0 calm stationary resting calibration (§3.5).
   * Filtering strictly inside `role == "train"` via the dataset-agnostic manifest predicate `(arousal_bin == 0) | is_neutral_arousal` (equivalent to `arousal_raw <= 5.5` on DEAP while automatically adapting to `P1-S14` MAHNOB-HCI cutoffs, and intentionally ignoring `valence_bin` so calm-positive and low-arousal-sadness remain unbiased) anchors $\mathbf{0}$ at resting autonomic physiology, avoids compressing emotional deviations by between-class arousal swings, and touches zero `val`/`test`/`excluded` labels.
   * On real DEAP ($k=5$ / live splits), every fold retains $\ge 632$ calm/neutral training windows (`88–96` on the 4-subject synthetic CI fixture). For tiny unit-test micro-fixtures where a fold has `< min_calibration_windows` (`32`) calm/neutral training rows, `fold_scaler.py` deterministically falls back to `all_train` for that fold and records `(protocol, fold_id)` in `normalization_audit.json` (`calibration_fallback_folds`). Keeping `fold_calibration_subset: "all_train"` as a 1-line Hydra override preserves on-demand comparability with `P1-S06`'s `StandardScaler`.
2. **Post-Centering `all_train` Fold-Local Z-Score for EEG (Scale Parity & Duration-Offset Removal):**
   * Per-subject pre-trial baseline subtraction ($\tilde{z}_{s,w} = z^{\text{window}}_{s,w} - \bar{z}^{\text{baseline}}_s$) removes individual resting offsets using only subject $s$'s own unlabeled $3\text{ s}$ snippets ($100\%$ split-agnostic and leak-free), but leaves two empirical artifacts measured on cached DEAP embeddings:
     1. **Cross-Modality Variance Mismatch:** Centered LUNA ($D=256$, median $\sigma \approx 0.142$, total variance $\approx 5.2$) and REVE ($D=512$, median $\sigma \approx 0.413$) remain far smaller in total activation variance than unit-standardized NormWear-2 PPG ($D=768$, total variance $= 768.0$).
     2. **$30\text{ s}$-vs-$3\text{ s}$ Duration Offset:** Pooling $30\text{ s}$ windows vs. $3\text{ s}$ baselines induces a global constant shift across subjects ($\|\mathbb{E}[z^{30\text{s}} - \bar{z}^{3\text{s}}_s]\|_2 \approx 2.02$ on LUNA and $\approx 58.57$ on REVE).
   * Applying a post-centering `all_train` fold-local z-score to EEG (`eeg.apply_fold_local_zscore = True`) removes the $30\text{ s}$-vs-$3\text{ s}$ duration offset completely and places EEG and PPG on matched unit-variance coordinates entering `P1-S11` Teacher fusion, using `all_train` (rather than calm-only) because the per-subject resting origin is already removed.
3. **Compact, Unconditional `fold_stats.parquet` & Strictly Conditional Centroid Artifacts:**
   * Rather than duplicating $5{,}120 \times D$ matrices across $15$ `(protocol, fold_id)` combinations ($\sim 15\times$ storage bloat), `P1-S10` materializes `window_embeddings_centered.parquet` + `subject_centroids.parquet` **strictly when `apply_subject_baseline_centering == True`** (unlinking any stale copies on `--force` re-runs when `False`), and **always emits compact `fold_stats.parquet`** (`< 100 KB`, storing `mean_0..D-1` and `std_0..D-1` per `(protocol, fold_id)`).
   * Always emitting `fold_stats.parquet` guarantees a single uniform `apply_fold_zscore()` code path in `P1-S11` (gated by `normalization_audit.json.apply_fold_local_zscore`), unconditional Gate 2 & Gate 4 verification in `verifier.py`, and consistent Fold-Scale Audit Tables on Workbench Page 8 even during `apply_fold_local_zscore: false` ablations.
4. **Window-Weighted Subject-Suppression Diagnostics (Exact Law of Total Variance):**
   * Compute deterministic `float64` diagnostics inside `normalization_audit.json`:
     * **Inter-Subject Variance Ratio ($\text{ISVR}$):** Ratio of window-count-weighted between-subject trial-window centroid variance to total window embedding variance (`ddof=0`), guaranteed to satisfy $0 \le \text{ISVR} \le 1$ even on unequal-window datasets (`MAHNOB-HCI` in `P1-S14`). Because centering subtracts the *independent pre-trial resting centroid* $\bar{z}^{\text{baseline}}_s$ (never the trial-window mean $\bar{z}^{\text{win}}_s$), $\text{ISVR}_{\text{after}}$ empirically measures resting-baseline trait removal without tautological zeroing.
     * **Mean Subject Centroid Distance:** Window-weighted average L2 distance of per-subject trial-window means from the global trial-window mean before vs. after centering.
5. **Pure CPU / PyArrow-First / Torch- & SciPy-Free Execution (`< 2 s` Runtime):**
   * Build `src/samav/normalization/` using functional/RORO patterns strictly on `numpy`, `pyarrow` (accepting `pyarrow.Table` or `pandas.DataFrame` in `apply_fold_zscore()`), and `pydantic`—zero `torch`, `scipy`, `sklearn`, `braindecode`, or cloud/MLflow SDK imports inside core modules (`PCA` lives exclusively in `src/samav/ui/normalization_helpers.py`).
6. **Strict `--synthetic` Isolation & Live Upstream Hash Chaining:**
   * Write real outputs to `data/normalized/<dataset>/<modality>/<encoder>/` and synthetic outputs to `data/synthetic/normalized/<dataset>/<modality>/<encoder>/`.
   * Align provenance fields with live `P1-S04` and `P1-S08`/`P1-S09` contracts: stamp and verify `manifest_sha256`, `window_ids_sha256`, `encoder_config_hash` (from `EmbeddingAuditReport`), `window_embeddings_sha256`, `baseline_embeddings_sha256` (when `apply_subject_baseline_centering == True`), and `split_sha256_by_protocol: dict[SplitProtocol, str]` (matching `compute_split_sha256(split_table)` and `SplitAuditReport.protocols[p].split_sha256`).

---

## 2. Objective and Scope

### 2.1 Objective
Eliminate inter-subject resting-state trait bias, $30\text{ s}$-vs-$3\text{ s}$ duration offsets, and cross-modality/cross-fold scale drift from cached **EEG** and **PPG** foundation embeddings with mathematically verified zero test-fold leakage, producing clean, versioned inputs ready for **P1-S11** Multimodal Teacher training and extensible to **P1-S13** **EDA** embeddings without pipeline refactoring.

### 2.2 In Scope (P1-S10)
* **Configuration & Domain Error Extensions (`src/samav/config/schema.py`, `src/samav/errors.py`, `configs/normalization/`):**
  * `NormalizationError(SamavError)` in `src/samav/errors.py` (keeping `errors.py` $100\%$ stdlib-only).
  * `FoldCalibrationSubset = Literal["all_train", "low_arousal_or_neutral_train"]`, `ModalityNormalizationConfig` (`apply_subject_baseline_centering: bool`, `apply_fold_local_zscore: bool`, `fold_calibration_subset: FoldCalibrationSubset`), and `NormalizationConfig` in `src/samav/config/schema.py` (composed into `SamavConfig.normalization: NormalizationConfig | None = None` via `- normalization: default` in `configs/config.yaml`, staying well within MLflow's `MAX_RUN_PARAMS = 256` budget).
  * Locked Hydra config `configs/normalization/default.yaml` with zero hardcoded parameters in Python code:
    * `eeg`: `{apply_subject_baseline_centering: true, apply_fold_local_zscore: true, fold_calibration_subset: all_train}`
    * `ppg`: `{apply_subject_baseline_centering: false, apply_fold_local_zscore: true, fold_calibration_subset: low_arousal_or_neutral_train}`
    * `eda`: `{apply_subject_baseline_centering: false, apply_fold_local_zscore: true, fold_calibration_subset: low_arousal_or_neutral_train}` (ready for `P1-S13`)
    * Shared numerical & calibration bounds: `min_calibration_windows` (`32`), `min_train_windows_per_fold` (`2`, with invariant `min_calibration_windows >= min_train_windows_per_fold >= 2`), `min_baselines_per_subject` (`1`), `zscore_eps` (`1e-6`), `fold_verify_atol` (`1e-5`), `min_median_dim_std` (`1e-4`), `subject_collapse_std_eps` (`1e-6`).
    * Subdirectories & tracking: `normalized_subdir` (`"normalized"`), `synthetic_normalized_subdir` (`"synthetic/normalized"`), `mlflow_experiment_name` (`"samav-normalization"`).
    * Security & I/O bounds: `max_parquet_bytes`, `max_manifest_bytes`, `max_split_parquet_bytes`, `max_audit_json_bytes`, `max_windows`, `lock_timeout_seconds`, `stale_lock_ttl_seconds`, `dvc_status_timeout_seconds`, `ui_cache_entries`.
* **Modular Normalization Engine (`src/samav/normalization/`):**
  * `schemas.py`: Pure **Pydantic v2** (`strict=True, extra="forbid", frozen=True`) contracts (`CalibrationFallbackFold`, `SubjectSuppressionMetrics`, `FoldScaleSummary`, `NormalizationAuditReport`, `NormalizationVerificationResult`) with zero tabular/ML library imports.
  * `centroid.py`: Per-subject unlabeled pre-trial centroid computation (`subject_centroids.parquet`) and window subtraction (`window_embeddings_centered.parquet`) with `min_baselines_per_subject` and exact subject-set equality guards.
  * `fold_scaler.py`: Leak-free `role == "train"` population `mean`/`std` (`ddof=0`) computation across configured `SplitsConfig.protocols` (`loso`, `lso`, `bi_disjoint`) supporting `"all_train"` and `"low_arousal_or_neutral_train"` (with `< min_calibration_windows` fallback tracking) to produce `fold_stats.parquet`, plus `extract_fold_zscore_params()` and type-preserving `apply_fold_zscore()` (`pa.Table | pd.DataFrame`) for `P1-S11`.
  * `pipeline.py`: `.norm.lock`-guarded, idempotent orchestrator validating upstream `embedding_audit.json` and `split_audit.json` (`passed == True` + live `assert_no_leakage`), running conditional centroid subtraction + unconditional fold-local scaling, computing `SubjectSuppressionMetrics`, stage-verifying before atomic `os.replace()` (and cleaning stale conditional centering files when `apply_subject_baseline_centering == False`), and logging to `dev` **MLflow**.
  * `verifier.py`: Read-only 5-gate integrity, artifact-presence parity, provenance, anti-collapse, and mathematical zero-leakage + fallback verifier.
* **Unified CLI Extension (`samav norm ...`):** `samav norm run <dataset>` and `samav norm verify <dataset>` supporting `--modality eeg|ppg|all`, `--eeg-encoder luna|reve|mock`, `--ppg-encoder normwear2|mock`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, directory overrides (`--data-dir`, `--processed-dir`, `--splits-dir`, `--embeddings-dir`, `--normalized-dir`, `--config-dir`), `-o/--override`, and `--format text|json`.
* **SAMAV Workbench UI — Page 8 (`08_baseline_normalization.py`, `normalization_helpers.py`, `src/samav/ui/app.py`):** Zero-leakage & suppression KPI cards, 1-click CPU normalization trigger (`norm_*` session keys), `@st.cache_data` + `lstat()`-invalidated side-by-side 2D **PCA** projection colored by `subject_id`, `quadrant`, `arousal_bin`, or `valence_bin`, and fold-local scale audit table.
* **DVC, MLflow, Layer Boundary & Offline CI:** Adds `normalize_deap` stage to `dvc.yaml` with non-overlapping encoder outputs (`data/normalized/deap/eeg/luna`, `data/normalized/deap/ppg/normwear2`), logs suppression metrics + `normalization_audit.json` to `dev` **MLflow**, extends `tests/test_boundaries.py`, and adds offline CI checks and unit tests (`test_normalization.py`, `test_normalization_verifier.py`, `test_ui_normalization.py`).

### 2.3 Out of Scope (Deferred to Later Stories)
* Training the Multimodal Teacher fusion network (`P1-S11`).
* **EDA** (**EDAMAME**) embedding extraction and normalization execution (`P1-S13` — `src/samav/normalization/` schemas, `NormalizationConfig.eda`, and pipeline already accept `modality="eda"` so `P1-S13` only adds `"edamame"` to `EncoderName` and `MODALITY_ALLOWED_ENCODERS`).
* Full linear-probe subject-identity classifier audit on trained Teacher latents $L_T$ (`P1-S16`).
* On-device Day-0 encrypted `BaselineStore` mobile runtime (`Phase 4 / R4.1`).

---

## 3. Modular Architecture and Repository Additions

### 3.1 High-Level Data Flow

```text
  data/[synthetic/]processed/<dataset>/manifest.parquet  (P1-S03: window_id, arousal_bin, is_neutral_arousal)
                 +
  data/[synthetic/]embeddings/<dataset>/{eeg,ppg}/<encoder>/
    ├── window_embeddings.parquet     (P1-S08 / P1-S09)
    ├── baseline_embeddings.parquet   (P1-S08 / P1-S09; read when apply_subject_baseline_centering == True)
    └── embedding_audit.json          (verified passed == True, encoder_config_hash)
                 +
  data/[synthetic/]splits/<dataset>/
    ├── loso.parquet, lso.parquet, bi_disjoint.parquet   (P1-S04)
    └── split_audit.json              (verified passed == True, split_sha256 per protocol)
                        |
                        v  (Hydra: configs/normalization/default.yaml)
        src/samav/normalization/pipeline.py  (Pure CPU / NumPy + PyArrow — < 2s)
           ├── centroid.py:    Unlabeled 120s pre-trial centroid subtraction (EEG default; PPG ablation)
           └── fold_scaler.py: Strictly train-only mean/std (ddof=0) per (protocol, fold_id)
                                 • EEG: post-centering on all_train
                                 • PPG: on low_arousal_or_neutral_train (>=32 guard -> all_train fallback)
                        |
                        v
        data/[synthetic/]normalized/<dataset>/<modality>/<encoder>/
           ├── window_embeddings_centered.parquet   (emitted strictly when apply_subject_baseline_centering == True)
           ├── subject_centroids.parquet            (emitted strictly when apply_subject_baseline_centering == True)
           ├── fold_stats.parquet                   (always emitted & verified)
           └── normalization_audit.json             (NormalizationAuditReport — flags, emitted_artifacts, fallbacks)
                        |
            +-----------+-----------+
            v                       v
  CLI: samav norm verify      UI: 08_baseline_normalization.py
            |
            v
  DVC (dev S3: per-encoder outs) + MLflow (dev: suppression metrics + normalization_audit.json)
```

### 3.2 Files Added or Updated in `samav/`

```text
samav/
├── .gitignore                                   # Updated: adds `data/embeddings/` and `data/normalized/`
├── configs/
│   ├── config.yaml                              # Updated: adds `- normalization: default` to defaults (no new env tokens)
│   └── normalization/
│       └── default.yaml                         # Locked per-modality configs, min_calibration_windows & bounds
├── dvc.yaml                                     # Updated: adds `normalize_deap` stage
├── .github/workflows/ci.yml                     # Updated: adds offline synthetic `samav norm run/verify` step
├── src/
│   └── samav/
│       ├── errors.py                            # Updated: adds NormalizationError(SamavError)
│       ├── config/
│       │   └── schema.py                        # Updated: adds ModalityNormalizationConfig & NormalizationConfig
│       ├── cli/
│       │   ├── main.py                          # Updated: registers `norm_app` (`samav norm ...`)
│       │   └── norm.py                          # New: `samav norm run` & `samav norm verify` commands
│       ├── normalization/
│       │   ├── __init__.py
│       │   ├── schemas.py                       # Pure Pydantic v2 audit, fallback, suppression & verify schemas
│       │   ├── centroid.py                      # Per-subject unlabeled pre-trial centroid subtraction
│       │   ├── fold_scaler.py                   # Strictly train-only fold-local z-score stats & apply helper
│       │   ├── pipeline.py                      # `.norm.lock`-guarded orchestrator + suppression diagnostics
│       │   └── verifier.py                      # 5-gate integrity, artifact-parity & zero-leakage verifier
│       └── ui/
│           ├── app.py                           # Updated: adds Page 8 navigation callout
│           ├── normalization_helpers.py         # Pure helpers for Page 8 (before/after PCA, tables, CLI cmd)
│           └── pages/
│               └── 08_baseline_normalization.py # Page 8: Baseline Normalization & Suppression Inspector
└── tests/
    ├── test_boundaries.py                       # Updated: enforces torch/scipy/sklearn/cloud-free isolation
    ├── test_repo_hygiene.py                     # Updated: requires `data/embeddings/` & `data/normalized/` in .gitignore
    ├── test_normalization.py                    # Tests centroid math, calm/all_train fold stats, fallback & CLI
    ├── test_normalization_verifier.py           # Proves verifier catches leakage, stale files, NaNs & hash drift
    └── test_ui_normalization.py                 # Offline tests for Page 8 helpers, PCA & empty states
```

---

## 4. Functional Requirements

### FR-1: Conditional Per-Subject Unlabeled Pre-Trial Centroid Subtraction (`centroid.py`)
1. **Conditional Activation & Stale-Artifact Hygiene:**
   * Execute `centroid.py` strictly when `modality_cfg.apply_subject_baseline_centering == True` (default `True` for `eeg`, `False` for `ppg` and `eda`).
   * When `apply_subject_baseline_centering == False`: do **not** emit `subject_centroids.parquet` or `window_embeddings_centered.parquet`, record `centered_artifacts_emitted = False` in `normalization_audit.json`, and unlink any pre-existing `subject_centroids.parquet` or `window_embeddings_centered.parquet` inside the target output directory during `.norm.lock`-guarded promotion so downstream consumers (`P1-S11`) can never read stale centered files from a prior ablation run.
2. **Preconditions & Strict Baseline-Only Centroid Computation (When Active):**
   * Guard inputs early (raising `NormalizationError`): verify `window_embeddings.parquet` and `baseline_embeddings.parquet` conform to `P1-S08`/`P1-S09` Arrow schemas with matching `embedding_dim` $D$, finite values, and valid `SAFE_IDENTIFIER_PATTERN` `subject_id` strings.
   * Let $S_{\text{win}}$ be the set of distinct `subject_id`s in `window_embeddings.parquet` and $S_{\text{base}}$ be the set of distinct `subject_id`s in `baseline_embeddings.parquet`. Raise `NormalizationError` if $S_{\text{win}} \neq S_{\text{base}}$ (rejecting both missing subject baselines and orphan baseline subjects) or if any $s \in S_{\text{win}}$ has $N_s < \text{min\_baselines\_per\_subject}$ (additionally requiring $N_s == \text{dataset\_cfg.expected\_trials\_per\_subject}$ when `strict_full or not is_synthetic`).
   * Group `baseline_embeddings.parquet` strictly by `subject_id`, compute each subject's resting centroid in `float64` for numerical stability, and cast to `float32`:
     $$\bar{z}^{\text{baseline}}_s = \operatorname{float32}\!\left(\frac{1}{N_s} \sum_{t=1}^{N_s} \operatorname{float64}\!\left(z^{\text{baseline}}_{s,t}\right)\right)$$
   * Build `subject_centroids.parquet` sorted ascending by `subject_id` with exact non-nullable PyArrow schema:
     * `subject_id`: `pa.string()`, `n_baselines`: `pa.int64()`, `emb_0` .. `emb_{D-1}`: `pa.float32()`.
3. **Window Centering:**
   * For every row $(w, s)$ in `window_embeddings.parquet`, compute $\tilde{z}_{s,w} = \operatorname{float32}(\operatorname{float64}(z^{\text{window}}_{s,w}) - \operatorname{float64}(\bar{z}^{\text{baseline}}_s))$, preserving exact non-nullable key columns `("window_id": int64, "subject_id": string, "trial_idx": int64, "window_idx": int64)` and ascending `window_id` sort order.
   * Stage to `.staging_subject_centroids.parquet` and `.staging_window_embeddings_centered.parquet` (`zstd` compression) and promote atomically via `os.replace()` only after verification passes.

### FR-2: Leak-Free Fold-Local Standardization & Calm-Subset Fallback (`fold_scaler.py`)
1. **Unconditional `fold_stats.parquet` Emission, Calm-Subset Selection & Small-Fold Guardrail:**
   * Load configured protocol tables (`SplitsConfig.protocols`: `loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`) from `data/[synthetic/]splits/<dataset>/`, running `assert_no_leakage()` against `manifest.parquet` before fitting.
   * Select the target embedding table: `window_embeddings_centered.parquet` when `apply_subject_baseline_centering == True`, or raw `window_embeddings.parquet` when `apply_subject_baseline_centering == False`.
   * Always compute and emit `fold_stats.parquet` (`fold_stats_emitted = True`), stamping `apply_fold_local_zscore: bool` in `normalization_audit.json` so `P1-S11` uses one uniform contract across all modalities while still honoring `apply_fold_local_zscore == False` ablations.
   * For each `(protocol, fold_id)` sorted ascending by `(protocol, fold_id)`:
     * Filter split rows **strictly** to `role == "train"` (`all_train_wids`, never reading `val`, `test`, or `excluded` rows). Assert every `window_id` exists in the target embedding table and `len(all_train_wids) >= min_train_windows_per_fold` (`2`), raising `NormalizationError` otherwise.
     * Select calibration `window_id`s (`selected_wids`) according to `modality_cfg.fold_calibration_subset`:
       * `"all_train"`: `selected_wids = all_train_wids`.
       * `"low_arousal_or_neutral_train"`: filter `all_train_wids` using projected non-audit `manifest.parquet` columns (`arousal_bin in {0, 1}`, `is_neutral_arousal: bool` — strictly forbidding any `audit_*` column projection inside `src/samav/normalization/`) satisfying `(arousal_bin == 0) | is_neutral_arousal` (`calm_wids`, valence-agnostic). If `len(calm_wids) >= norm_cfg.min_calibration_windows` (`32`), set `selected_wids = calm_wids`; otherwise deterministically fall back to `selected_wids = all_train_wids` for that fold, append `CalibrationFallbackFold(protocol=protocol, fold_id=fold_id, calm_window_count=len(calm_wids), all_train_window_count=len(all_train_wids))` to `calibration_fallback_folds` in `normalization_audit.json`, and emit an audit warning.
     * Let $n_{\text{train}} = |\text{selected\_wids}|$. Compute per-dimension population mean and standard deviation (`ddof=0`) in `float64` over the $n_{\text{train}}$ selected rows, clamping standard deviation before casting to `float32`:
       $$\mu_{p,f,d} = \operatorname{float32}\!\left(\frac{1}{n_{\text{train}}} \sum_{i=1}^{n_{\text{train}}} x_{i,d}\right), \qquad \sigma_{p,f,d} = \operatorname{float32}\!\left(\max\!\left(\sqrt{\frac{1}{n_{\text{train}}} \sum_{i=1}^{n_{\text{train}}} \left(x_{i,d} - \mu^{(64)}_{p,f,d}\right)^2},\; \text{zscore\_eps}\right)\right)$$
   * Persist `fold_stats.parquet` (`zstd` compression) sorted ascending by `(protocol, fold_id)` with exact non-nullable PyArrow schema:
     * `protocol`: `pa.string()`, `fold_id`: `pa.int32()` (matching `P1-S04` `SPLIT_ARROW_SCHEMA`), `n_train_windows`: `pa.int64()` (exact count $n_{\text{train}}$ of calibration windows fitted for that fold), `mean_0` .. `mean_{D-1}`: `pa.float32()`, `std_0` .. `std_{D-1}`: `pa.float32()`.
2. **Reusable Inference Helpers for `P1-S11`:**
   * Expose `extract_fold_zscore_params(fold_stats, protocol, fold_id, *, embedding_dim: int | None = None) -> tuple[NDArray[np.float32], NDArray[np.float32]]` and `apply_fold_zscore(embeddings, fold_stats, protocol, fold_id) -> pa.Table | pd.DataFrame`.
   * Accept either `pyarrow.Table` or `pandas.DataFrame` for both `embeddings` and `fold_stats`, returning the same tabular type as `embeddings` with all leading metadata columns preserved in exact order and `emb_0..emb_{D-1}` transformed as `float32((float64(X) - float64(mean)) / float64(std))`.
   * Raise `NormalizationError` via guard clauses if `(protocol, fold_id)` is missing or duplicated in `fold_stats`, if `embedding_dim` mismatches, if any `std_d <= 0`, or if inputs/outputs contain `NaN` or `Inf`.

### FR-3: Subject-Suppression Diagnostics & Five-Gate Verifier (`verifier.py`)
1. **Window-Weighted Subject-Suppression Metrics (`SubjectSuppressionMetrics`):**
   * Given an $(N, D)$ window embedding matrix $Z$ (`float64`) with subject partition $\{W_s\}_{s \in S}$ ($N_s = |W_s|$, $\sum_s N_s = N$), global mean $\bar{z} = \frac{1}{N}\sum_{i=1}^N z_i$, and per-subject window means $\bar{z}^{\text{win}}_s = \frac{1}{N_s}\sum_{i \in W_s} z_i$:
     $$\text{Var}_{\text{between}}(Z) = \frac{1}{N} \sum_{s \in S} N_s \left\|\bar{z}^{\text{win}}_s - \bar{z}\right\|_2^2, \qquad \text{Var}_{\text{total}}(Z) = \frac{1}{N} \sum_{i=1}^{N} \left\|z_i - \bar{z}\right\|_2^2$$
     $$\text{ISVR}(Z) = \begin{cases} \dfrac{\text{Var}_{\text{between}}(Z)}{\text{Var}_{\text{total}}(Z)} \in [0, 1] & \text{if } \text{Var}_{\text{total}}(Z) > 10^{-12} \\ 0.0 & \text{otherwise} \end{cases}, \qquad \text{CentroidDist}(Z) = \frac{1}{N} \sum_{s \in S} N_s \left\|\bar{z}^{\text{win}}_s - \bar{z}\right\|_2$$
   * When `apply_subject_baseline_centering == True`: compute `isvr_before`, `centroid_dist_before` on raw `window_embeddings.parquet` and `isvr_after`, `centroid_dist_after` on `window_embeddings_centered.parquet`, with `isvr_reduction_pct = 100.0 * (isvr_before - isvr_after) / isvr_before` when `isvr_before > 1e-12` else `0.0` (note: `isvr_reduction_pct` is an unconstrained finite `float` in Pydantic because uncorrelated mock noise baselines or nonlinear per-window channel z-scoring can yield modest or slightly negative values, whereas correlated synthetic subject-offset signals yield $> 90\%$ positive reduction).
   * When `apply_subject_baseline_centering == False` (`fold_local_zscore`-only mode): record `isvr_before` and `centroid_dist_before` on raw `window_embeddings.parquet`, set `isvr_after = isvr_before`, `isvr_reduction_pct = 0.0`, and `centroid_dist_after = centroid_dist_before`.
   * In both modes, uniformly compute `fold_train_isvr_mean: float` as the arithmetic mean of $\text{ISVR}(Z_{\text{train}, p, f})$ across all `(protocol, fold_id)` `role == "train"` splits (`all_train_wids`, transformed via `apply_fold_zscore()` when `apply_fold_local_zscore == True`, else evaluated on the active target embedding table).
2. **Five-Gate Verification (`verify_normalization()`):**
   All reads enforce non-symlink regular-file checks, zero `audit_*` column access on `manifest.parquet`, and configured byte caps (`max_parquet_bytes`, `max_manifest_bytes`, `max_split_parquet_bytes`, `max_audit_json_bytes`):
   * **Gate 1 — Provenance, Schema & Artifact-Presence Completeness:** Verify `normalization_audit.json` conforms to `NormalizationAuditReport`, `centered_artifacts_emitted == apply_subject_baseline_centering`, `fold_stats_emitted == True`, and `emitted_artifacts` exactly matches the expected filename tuple (`("window_embeddings_centered.parquet", "subject_centroids.parquet", "fold_stats.parquet", "normalization_audit.json")` when centering is active; `("fold_stats.parquet", "normalization_audit.json")` when disabled). Assert every declared artifact exists on disk **and** assert `window_embeddings_centered.parquet` and `subject_centroids.parquet` are **absent** on disk when `centered_artifacts_emitted == False`. Verify exact PyArrow column names, order, non-null counts, and dtypes (`int64`/`int32`/`string`/`float32`); $100\%$ ascending `window_id` and `(subject_id, trial_idx, window_idx)` alignment with `manifest.parquet` (normalizing `manifest.parquet` `int32` `trial_idx`/`window_idx` against `window_embeddings` `int64` keys); upstream `embedding_audit.json` (`passed == True`, matching `dataset`, `modality`, `encoder_name`, `is_synthetic`, plus `encoder_config_hash == compute_encoder_config_hash(cfg.embeddings)` and `embedding_dim == cfg.embeddings.embedding_dim` whenever `cfg.embeddings` matches `(modality, encoder_name)`) and `split_audit.json` (`passed == True`); and exact match of `manifest_sha256`, `window_ids_sha256`, `encoder_config_hash`, `window_embeddings_sha256`, `baseline_embeddings_sha256` (when centering active), and `split_sha256_by_protocol` against live upstream artifacts.
   * **Gate 2 — Numerical Hygiene (Unconditional on `fold_stats.parquet` + Conditional Centered Tables):** Zero `NaN` or `Inf` values across all emitted Parquet tables, plus strictly finite `std_0..D-1 >= float32(zscore_eps)` and `n_train_windows >= min_train_windows_per_fold` for every row in `fold_stats.parquet`.
   * **Gate 3 — Anti-Collapse Check:** Unconditionally verify `median(std_0..D-1) > min_median_dim_std` (`1e-4`) across every fold in `fold_stats.parquet`; additionally, when `centered_artifacts_emitted == True`, verify median per-dimension std (`ddof=0`) of `window_embeddings_centered.parquet` $> \text{min\_median\_dim\_std}$ (`1e-4`) and zero constant-vector subjects (`max_d std_d > subject_collapse_std_eps` = `1e-6` for every subject).
   * **Gate 4 — Mathematical Zero-Leakage & Fallback Proof (Unconditional):** Independently reload `splits/<dataset>/{loso,lso,bi_disjoint}.parquet` and `manifest.parquet`, run `assert_no_leakage()`, apply the exact `fold_calibration_subset` (`"all_train"` vs. `(arousal_bin == 0) | is_neutral_arousal` with `< min_calibration_windows` fallback to `"all_train"`) strictly inside `role == "train"`, assert exact equality between recomputed fallback folds and `normalization_audit.json.calibration_fallback_folds`, recompute `float64 -> float32` `mean` and `std` (`ddof=0`, clamped at `zscore_eps`) on `window_embeddings_centered.parquet` (if `centered_artifacts_emitted`) or `window_embeddings.parquet` (otherwise), assert exact `(protocol, fold_id)` and `n_train_windows` match, and assert `max_abs_diff <= fold_verify_atol` (`1e-5`) on both `mean` and `std` (proving zero `val`/`test`/`excluded` contamination).
   * **Gate 5 — Subject-Centroid Integrity (Conditional on `centered_artifacts_emitted == True`):** When `centered_artifacts_emitted == True`, verify `subject_centroids.parquet` matches the exact sorted subject set of `window_embeddings.parquet`, every subject has `n_baselines >= min_baselines_per_subject` (and `== expected_trials_per_subject` under `strict_full or not is_synthetic`), and independently recomputed `subject_centroids` and `window_embeddings_centered` match persisted values within `1e-5`. When `centered_artifacts_emitted == False`, Gate 5 passes cleanly as not-applicable after Gate 1 confirms no stale centroid files exist.

### FR-4: Unified Intuitive CLI (`samav norm ...`)
Register `norm_app` in `src/samav/cli/main.py` (`src/samav/cli/norm.py`):
1. **`uv run samav norm run <dataset> [--modality eeg|ppg|all] [--eeg-encoder luna|reve|mock] [--ppg-encoder normwear2|mock] [--synthetic] [--strict-full] [--force] [--dry-run] [--skip-cloud] [--skip-dvc] [--data-dir PATH] [--processed-dir PATH] [--splits-dir PATH] [--embeddings-dir PATH] [--normalized-dir PATH] [--config-dir PATH] [-o/--override KEY=VAL]`**
   * Validates `<dataset>` and encoder names against `SAFE_IDENTIFIER_PATTERN` and `MODALITY_ALLOWED_ENCODERS` (defaulting `--modality` to `"all"`, `--eeg-encoder` to `"luna"`, and `--ppg-encoder` to `"normwear2"`), and composes a dedicated per-target `SamavConfig` via `ov_list = [f"dataset={dataset}", f"embeddings={modality}_{encoder}", *user_overrides]` so each `(modality, encoder)` target binds its exact `EmbeddingsConfig`, `encoder_config_hash`, and MLflow `config_hash`. Note: `--embeddings-dir`, `--normalized-dir`, and `-o embeddings=...` overrides are accepted only for single-modality invocations (`--modality eeg` or `--modality ppg`), rejecting ambiguous `--modality all` single-target overrides cleanly with exit code `1`.
   * **`--dry-run`:** Validates config, symlink safety, and existence of `manifest.parquet`, split Parquet files, and upstream embedding caches without acquiring locks or writing files.
   * **Normal Execution:** Acquires per-target `.norm.lock`, short-circuits cleanly (`cache_hit=True`) when `--force` is `False` and existing outputs pass `verify_normalization()` with matching modality config and upstream SHA-256 hashes, otherwise executes normalization + self-verification + atomic promotion (and stale conditional-artifact cleanup), logs one provenance-tagged MLflow run per normalized `(modality, encoder)` target (unless `resolve_skip_cloud(skip_cloud)`), prints a **Rich** before-vs-after summary table, and exits `0` (all targets pass) or `1` (any target fails).
2. **`uv run samav norm verify <dataset> [--modality eeg|ppg|all] [--eeg-encoder ...] [--ppg-encoder ...] [--synthetic] [--strict-full] [--skip-dvc] [--data-dir PATH] [--processed-dir PATH] [--splits-dir PATH] [--embeddings-dir PATH] [--normalized-dir PATH] [--config-dir PATH] [-o/--override KEY=VAL] [--format text|json]`**
   * Read-only verification running all five FR-3 gates across the selected modality target(s), outputting a **Rich** table or deterministic JSON (`NormalizationVerificationResult` for single modality, or keyed multi-modality JSON envelope when `--modality all`), and exiting `0` (pass) or `1` (fail).

### FR-5: SAMAV Workbench UI — Page 8 (`08_baseline_normalization.py`)
Add `src/samav/ui/pages/08_baseline_normalization.py`, `src/samav/ui/normalization_helpers.py`, and update `src/samav/ui/app.py` (strictly thin UI presentation; zero normalization math in UI files other than 2D PCA display):
1. **Zero-Leakage & Suppression KPI Cards:** Overall Gate (`PASS`/`FAIL`), Zero Fold Leakage (`PASS` + `max_abs_diff` + active `fold_calibration_subset` / fallback count), Inter-Subject Variance Ratio Before $\rightarrow$ After (`%` reduction when `centered_artifacts_emitted`, or `Fold-ZScore Only` badge when disabled), Numerical Hygiene (`0 NaN/Inf`), and Upstream Hash Provenance (`manifest`, `encoder_config`, `splits`), plus actionable empty-state CLI guidance when upstream caches or normalized outputs are missing.
2. **1-Click Normalization Trigger (Sidebar, Namespaced `norm_*` Session Keys):** Select dataset (`deap`), mode (`Synthetic` / `Real`), modality (`eeg` / `ppg` / `all`), EEG encoder (`luna` / `reve` / `mock`), PPG encoder (`normwear2` / `mock`), `Force recompute`, and `Skip cloud`, and click **Run & Verify Normalization** (executes fast in-process on CPU in $< 2\text{ s}$ with zero GPU libraries required).
3. **Side-by-Side Before vs. After 2D PCA Plot (Plotly):** `@st.cache_data(max_entries=norm_cfg.ui_cache_entries)`-cached (invalidated via `lstat()` `StatToken` tuples over raw embeddings, normalized files, `normalization_audit.json`, and `manifest.parquet`) deterministic `PCA(n_components=2, random_state=cfg.seed)` side-by-side scatter plots joined on `window_id` with `manifest.parquet` (`subject_id`, `quadrant`, `arousal_bin`, `valence_bin`).
   * When `centered_artifacts_emitted == True` (EEG default): compares **Raw Window Embeddings** vs. **Subject-Baseline-Centered Window Embeddings** (with an optional toggle to apply the selected `(protocol, fold_id)` post-centering fold z-score via `apply_fold_zscore`).
   * When `centered_artifacts_emitted == False` (PPG default): compares **Raw Window Embeddings** vs. **Selected `(protocol, fold_id)` Train-Standardized Window Embeddings** (`apply_fold_zscore`), clearly labeling train/val/test roles.
   * Color points by `subject_id` (default, visually inspecting subject clustering), `quadrant`, `arousal_bin`, or `valence_bin`.
4. **Fold-Local Scale Audit Table:** Unconditional interactive protocol filter (`loso`, `lso`, `bi_disjoint`) over `fold_stats.parquet` displaying `fold_id`, `n_train_windows`, fallback status, min/median/max `mean_d`, min/median/max `std_d`, and count of dimensions clamped at `zscore_eps`.

---

## 5. Foundational MLOps, Layer Isolation, and CI/CD Hooks

* **Repository Hygiene & `.gitignore` Guard (`.gitignore`, `tests/test_repo_hygiene.py`):** Adds `data/embeddings/` and `data/normalized/` to `.gitignore` and `REQUIRED_GITIGNORE_PATTERNS` (preserving `!data/**/*.dvc`) so non-default encoder outputs (such as `data/normalized/deap/eeg/reve/normalization_audit.json`) and pre-commit `normalization_audit.json` / `.norm.lock` files are never staged by `git add -A`, and introduces zero new `${oc.env:...}` tokens in `configs/normalization/default.yaml` (preserving `test_env_example_parity_with_configs()`).
* **DVC Stage (`dvc.yaml`):** Adds `normalize_deap` listing specific per-encoder output directories (so alternative encoders such as `eeg/reve` and future `P1-S13` `eda/edamame` never collide with parent-directory DVC locks, and `check_dvc_status()` resolves cleanly per target directory):
  * `cmd`: `uv run samav norm run deap --modality all --eeg-encoder luna --ppg-encoder normwear2 --skip-cloud --skip-dvc`
  * `deps`: `configs/normalization/default.yaml`, `src/samav/normalization`, `data/processed/deap/manifest.parquet`, `data/embeddings/deap/eeg/luna`, `data/embeddings/deap/ppg/normwear2`, `data/splits/deap`
  * `outs`: `data/normalized/deap/eeg/luna`, `data/normalized/deap/ppg/normwear2`
* **MLflow Lineage & `MAX_RUN_PARAMS` Guard:** Logs run name `norm-<dataset>-<modality>-<encoder>`, tags (`story_id="P1-S10"`, `dataset`, `modality`, `encoder_name`, `synthetic`, `apply_centering`, `apply_fold_local_zscore`, `calibration_subset`), compact params (`norm_manifest_sha256`, `norm_encoder_config_hash`, `norm_split_loso_sha256`, `norm_split_lso_sha256`, `norm_split_bi_disjoint_sha256` — verified within `MAX_RUN_PARAMS = 256` alongside flattened `SamavConfig`, currently `193 + 28 = 221` config params), suppression & runtime scalar metrics (`isvr_before`, `isvr_after`, `isvr_reduction_pct`, `fold_train_isvr_mean`, `centroid_dist_before`, `centroid_dist_after`, `fold_max_abs_diff`, `fallback_fold_count`, `elapsed_sec`), and `normalization_audit.json` (`artifact_path="normalization"`) to `dev` **MLflow** under `samav-normalization`.
* **AST & Subprocess Boundary Tests (`tests/test_boundaries.py`):**
  * `src/samav/normalization/schemas.py` forbids `numpy`, `pyarrow`, `pandas`, `sklearn`, `torch`, `scipy`, `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, and `typer`.
  * All `src/samav/normalization/*.py` files forbid `torch`, `pytorch_lightning`, `lightning`, `scipy`, `braindecode`, `huggingface_hub`, `safetensors`, `transformers`, `mne`, `pyriemann`, `neurokit2`, `lightgbm`, `sklearn`, `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`, `samav.audit`, `samav.baselines`, `scripts`, and `tests`.
  * Subprocess runtime probes verify importing `samav.normalization.{schemas,centroid,fold_scaler,pipeline,verifier}` and `samav.cli.norm` never loads `torch`, `scipy`, `sklearn`, `mlflow`, `boto3`, `streamlit`, or `plotly`.
* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds fast, zero-cost PR checks immediately after the synthetic EEG and PPG embedding steps:
  1. `uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc`
  2. `uv run samav norm verify deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc`
  3. Unit suites `tests/test_normalization.py`, `tests/test_normalization_verifier.py`, and `tests/test_ui_normalization.py`.

---

## 6. Technology Stack (Scoped to P1-S10)

| Tool / Library | Target Version | Dependency Location in `pyproject.toml` | Role in P1-S10 |
| :--- | :--- | :--- | :--- |
| **NumPy & PyArrow (+ Pandas compat)** | `numpy >= 2.1`, `pyarrow >= 18.0`, `pandas >= 2.2` | `[project].dependencies` (Core) | Fast pure-CPU centroid subtraction, `train`-only fold stats (`ddof=0`), `apply_fold_zscore()`, and atomic `zstd` Parquet I/O. |
| **scikit-learn** | `>= 1.6, < 2.0` | `[project].dependencies` (Core — UI helper only) | Deterministic 2D **PCA** for Before vs. After plots in `src/samav/ui/normalization_helpers.py`. |
| **Pydantic & Hydra** | `>= 2.14, < 3.0` / `>= 1.3.8, < 1.4` | `[project].dependencies` (Core) | Validates `ModalityNormalizationConfig`, `NormalizationConfig`, `NormalizationAuditReport`, and `NormalizationVerificationResult`. |
| **Typer & Rich** | `>= 0.15, < 1.0` / `>= 14.0, < 16.0` | `[project].dependencies` (Core) | Extends `samav` CLI with `norm run` and `norm verify`. |
| **DVC & MLflow** | `>= 3.67.1, < 4.0` / `>= 3.18.0, < 4.0` | `mlops` group / Core | Versions `data/normalized/deap/{eeg/luna,ppg/normwear2}` in `dev` S3 and logs suppression metrics. |
| **Streamlit & Plotly** | `>= 1.40, < 2.0` / `>= 5.24, < 8.0` | `ui` dependency group | Renders `08_baseline_normalization.py` KPIs, side-by-side 2D PCA plots, and fold scale tables. |

---

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S10 is complete when **all** eight criteria below pass:

- [ ] **One-Command Synthetic Run, Idempotency & Verify Pass:** `uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc` and `uv run samav norm verify deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc` exit with code `0` in $< 5\text{ s}$ on CPU; re-running without `--force` hits the verified cache cleanly, and `--dry-run` writes zero files.
- [ ] **Real DEAP Normalization & Conditional Artifact Contract Verified:** Running `samav norm run deap --modality all` on cached `luna` (EEG: emits `window_embeddings_centered.parquet` [$5{,}120$ rows], `subject_centroids.parquet` [$32$ rows], `fold_stats.parquet` [`all_train` post-centering], and `normalization_audit.json`) and `normwear2` (PPG: emits `fold_stats.parquet` [`low_arousal_or_neutral_train`] and `normalization_audit.json`, with zero centered Parquet copies emitted) passes `samav norm verify deap --modality all --strict-full`.
- [ ] **Subject-Cluster Suppression Measured:** `normalization_audit.json` records `isvr_before`, `isvr_after`, `isvr_reduction_pct`, `centroid_dist_before`, and `centroid_dist_after`; unit tests confirm synthetic subject-offset embeddings achieve $> 90\%$ ISVR reduction after pre-trial centroid subtraction while uncorrelated mock noise or modest real-backbone reductions never trigger `ValidationError`.
- [ ] **Zero Fold Leakage, Calm-Subset Fallback & Stale-File Hygiene Proven:** `test_normalization_verifier.py` proves `verifier.py` passes on clean `all_train` and `low_arousal_or_neutral_train` `fold_stats.parquet` (`ddof=0`), deterministically verifies `< min_calibration_windows` (`32`) fallback to `all_train` (`calibration_fallback_folds`), and fails loudly (exit code `1`) if `val`/`test`/`excluded` rows or high-arousal rows (above fallback threshold) contaminate `fold_stats.parquet`, if stale centered Parquet files remain when `centered_artifacts_emitted == False`, or if upstream hashes drift.
- [ ] **Reusable `apply_fold_zscore()` Verified on Both PyArrow & Pandas:** Unit tests confirm transforming selected calibration `train` rows yields per-dimension mean $\approx 0$ (`|mean| <= 1e-5`) and non-constant std $\approx 1$ (`|std - 1| <= 1e-5`), transforming `val`/`test` rows uses strictly `train` statistics with zero `NaN`/`Inf` (even on constant zero-variance columns clamped to `zscore_eps`), and both `pa.Table` and `pd.DataFrame` inputs preserve exact column order and types.
- [ ] **DVC & MLflow Synced Within `MAX_RUN_PARAMS`:** `uv run dvc dag` validates `normalize_deap` (`data/normalized/deap/eeg/luna`, `data/normalized/deap/ppg/normwear2`), flattened `SamavConfig` + run params remain $\le 256$ (`MAX_RUN_PARAMS`), and `normalization_audit.json` + suppression metrics log cleanly to **MLflow**.
- [ ] **Workbench Page 8 Verified:** `uv run samav ui` opens `08_baseline_normalization.py` with namespaced `norm_*` keys, zero-leakage gate cards, ISVR reduction KPIs, unconditional fold scale table, and side-by-side Before vs. After 2D **PCA** plots colored by `subject_id`, `quadrant`, `arousal_bin`, and `valence_bin`, covered by `tests/test_ui_normalization.py`.
- [ ] **Quality Gates & CI Green:** `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`, `uv run pytest` (including `test_boundaries.py`), and GitHub Actions CI pass offline with zero GPU or cloud credentials.

---

## 8. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S10 |
| :--- | :--- | :--- |
| **Test-Fold or High-Arousal Leakage Into `fold_stats.parquet`** | Silently inflates `P1-S11` Teacher scores or shifts peripheral resting origin. | Run `assert_no_leakage()` on split tables, fit strictly on `role == "train"` rows matching `fold_calibration_subset` (`ddof=0`), and independently recompute + assert `max_abs_diff <= 1e-5` and `calibration_fallback_folds` parity inside `verifier.py` Gate 4. |
| **Tiny Synthetic Unit-Test Fold Empty Under Calm Filter** | Breaks unit tests on micro-fixtures with $< 32$ windows per fold. | Enforce `min_calibration_windows = 32` (`>= min_train_windows_per_fold = 2`) with deterministic fallback to `all_train`, recorded in `calibration_fallback_folds` and verified by Gate 4. |
| **Stale Centered Artifacts After Toggling `apply_subject_baseline_centering`** | `P1-S11` could accidentally load leftover `window_embeddings_centered.parquet` after a `--force` uncentered re-run. | Unlink stale centered Parquet files under `.norm.lock` when `apply_subject_baseline_centering == False`, record explicit `emitted_artifacts`, and assert centered files are absent on disk in Gate 1. |
| **Missing or Orphan Pre-Trial Baselines for a Subject** | Causes `NaN` rows, silent uncentered fallback, or unverified subjects. | Assert exact subject-set equality ($S_{\text{win}} == S_{\text{base}}$) and `n_baselines >= min_baselines_per_subject` (`== 40` on full DEAP) in `centroid.py` and Gate 5, raising `NormalizationError` otherwise. |
| **Zero-Variance Dimension or Tiny Training Fold** | Emits `Inf`/`NaN` during fold-local z-score scaling. | Enforce `n_train_windows >= min_train_windows_per_fold` (`2`), clamp denominator with `max(std, zscore_eps)` (`1e-6`), and assert zero `NaN`/`Inf` in Gate 2 and `apply_fold_zscore()`. |
| **Upstream Cache or Split Drift** | Normalizing stale embeddings against updated splits corrupts `P1-S11`. | Require upstream `embedding_audit.json` and `split_audit.json` `passed == True`, and cross-check `manifest_sha256`, `window_ids_sha256`, `encoder_config_hash`, `window_embeddings_sha256`, and `split_sha256_by_protocol` in Gate 1. |
| **DVC Output Directory Collision With Multi-Encoder / EDA Runs** | Tracking parent `data/normalized/deap` blocks `eeg/reve` and `P1-S13` `eda/edamame`. | Declare leaf encoder directories (`data/normalized/deap/eeg/luna`, `data/normalized/deap/ppg/normwear2`) in `dvc.yaml` `normalize_deap` `outs:`. |

---

## 9. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition |
| :--- | :--- |
| **ANOVA** | **Analysis of Variance** — variance decomposition ($\text{Var}_{\text{total}} = \text{Var}_{\text{between}} + \text{Var}_{\text{within}}$) underlying ISVR. |
| **AST** | **Abstract Syntax Tree** — static code analysis used in `tests/test_boundaries.py` to enforce layer import isolation. |
| **CI** | **Continuous Integration** — automated linting and testing run on every pull request in GitHub Actions. |
| **CLI** | **Command-Line Interface** — terminal commands (`samav norm ...`) used to run and verify normalization. |
| **CPU** | **Central Processing Unit** — standard processor on which P1-S10 runs in $< 2\text{ s}$ without needing a GPU. |
| **ddof** | **Delta Degrees of Freedom** — divisor offset in variance/std calculations (`ddof=0` denotes population std $1/N$, matching `StandardScaler`). |
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset ($32$ subjects, $40$ trials). |
| **DVC** | **Data Version Control** — tool that versions normalized Parquet outputs in S3 outside Git. |
| **EDA / EEG / PPG** | **Electrodermal Activity / Electroencephalography / Photoplethysmography** — SAMAV's three physiological modalities. |
| **FM** | **Foundation Model** — pre-trained neural network whose frozen embeddings are normalized in P1-S10. |
| **FR** | **Functional Requirement** — specific capability or behavior a feature story must deliver. |
| **ISVR** | **Inter-Subject Variance Ratio** — window-weighted ratio of between-subject trial-window centroid variance to total embedding variance ($\in [0, 1]$). |
| **JSON** | **JavaScript Object Notation** — structured text format used for `normalization_audit.json`. |
| **LOSO / LSO** | **Leave-One-Subject-Out / Leave-Stimulus-Out** — leak-free cross-validation split protocols from `P1-S04`. |
| **MLOps** | **Machine Learning Operations** — automated practices for data lineage, experiment tracking, and validation gates. |
| **NaN / Inf** | **Not a Number / Infinity** — invalid floating-point values blocked by `verifier.py`. |
| **PCA** | **Principal Component Analysis** — linear dimensionality reduction used for Before vs. After 2D plots in the Workbench UI. |
| **PR** | **Pull Request** — proposed code change verified by CI before merging. |
| **RORO** | **Receive an Object, Return an Object** — functional design pattern passing validated Pydantic request/result models. |
| **S3** | **Simple Storage Service** — AWS object storage hosting DVC caches and MLflow artifacts. |
| **SAM** | **Self-Assessment Manikin** — $1\text{--}9$ rating scale used in DEAP for Valence and Arousal self-reports. |
| **SAMAV** | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system. |
| **SHA** | **Secure Hash Algorithm** — cryptographic hash pinning manifests, splits, embeddings, and configs for lineage verification. |
| **UI** | **User Interface** — browser-based SAMAV Workbench built with Streamlit and Plotly. |
| **YAML** | **YAML Ain't Markup Language** — human-readable configuration format used by Hydra and DVC. |
