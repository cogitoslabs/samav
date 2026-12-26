---
title: "SAMAV Technical Design Spec P1-S10: Per-Subject Baseline Normalization"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S10"
version: "1.1"
status: "Design Updated"
date: 2026-12-25
tags:
  - SAMAV
  - phase-1
  - R1-2
  - technical-spec
  - P1-S10
  - normalization
  - baseline-subtraction
  - leakage-free
  - streamlit
---

# Design Specification — P1-S10: Per-Subject Baseline Normalization

## 1. Overview & Design Goals

**P1-S10** removes inter-subject physiological trait bias, $30\text{ s}$-vs-$3\text{ s}$ duration offsets, and cross-modality/cross-fold scale drift from frozen foundation embeddings (**P1-S08** EEG and **P1-S09** PPG, and pre-wired for **P1-S13** EDA) with **mathematically verified zero data leakage**. It executes in $< 2\text{ s}$ on CPU with zero GPU/ML SDK dependencies inside `src/samav/normalization/`, versions normalized outputs via **DVC** and **MLflow**, exposes `samav norm run|verify`, and adds **Page 8 (`08_baseline_normalization.py`)** to the **SAMAV Workbench**.

Key design goals:
1. **Locked Orthogonal Per-Modality Normalization:**
   - **EEG (`luna` / `reve` / `mock`):** Unlabeled per-subject $120\text{ s}$ pre-trial resting centroid subtraction (`apply_subject_baseline_centering: true`), followed by post-centering `all_train` fold-local z-score (`apply_fold_local_zscore: true`, `fold_calibration_subset: all_train`) to remove the $30\text{ s}$-vs-$3\text{ s}$ pooling offset and match unit-variance scale entering **P1-S11** Teacher fusion.
   - **PPG (`normwear2` / `mock`) & Pre-Wired EDA (`P1-S13`):** No pre-trial centering by default (`apply_subject_baseline_centering: false`; toggleable via Hydra override for ablation), with strictly `role == "train"` calm/neutral fold-local standardization (`apply_fold_local_zscore: true`, `fold_calibration_subset: low_arousal_or_neutral_train`, `min_calibration_windows: 32` deterministic fallback to `all_train`).
2. **Compact Storage & Stale-Artifact Hygiene:** Always emit compact `fold_stats.parquet` (`< 100 KB`) and `normalization_audit.json`; emit `window_embeddings_centered.parquet` and `subject_centroids.parquet` **strictly** when `apply_subject_baseline_centering == True`, and unlink any pre-existing stale centered Parquet files under `.norm.lock` when `False`.
3. **Mathematical Zero-Leakage & Provenance Proof:** Independently validate upstream `embedding_audit.json` (`passed == True`), `split_audit.json` (`passed == True`), `assert_no_leakage()` on every split protocol, upstream SHA-256 hash chaining, calm-subset fallback parity, and `max_abs_diff <= fold_verify_atol` (`1e-5`) across all folds in `verifier.py`.
4. **Pure CPU / Torch-, SciPy- & Sklearn-Free Core:** `src/samav/normalization/` depends solely on `numpy`, `pyarrow`, `pydantic`, and existing SAMAV stdlib/domain helpers (`utils/locking.py`, `utils/provenance.py`, `splits/verifier.py`, `embeddings/verifier.py`, `compute/runtime.py`). `apply_fold_zscore()` supports both `pyarrow.Table` and `pandas.DataFrame` via duck-typed Arrow conversion with zero top-level `pandas` import.
5. **EDA (`P1-S13`) & Teacher (`P1-S11`) Readiness:** Schemas (`NormalizationAuditReport.modality: Modality`), `NormalizationConfig.eda`, and `apply_fold_zscore()` / `extract_fold_zscore_params()` require zero refactoring when `P1-S11` consumes normalized embeddings or `P1-S13` adds `"edamame"`.

### 1.1 Architectural Decision Table

| # | Decision / Deviation | Rationale | Cross-Story Impact / Trade-off |
| :--- | :--- | :--- | :--- |
| D-1 | **Duck-typed `pa.Table \| pd.DataFrame` support in `apply_fold_zscore()` without top-level `pandas` import** | Mirrors `src/samav/splits/verifier.py:_to_arrow_table()` (`mod == "pandas" or mod.startswith("pandas.")`) and uses `typing.overload` guarded by `if TYPE_CHECKING: import pandas as pd`. Preserves strict `mypy` return-type narrowing (`pa.Table -> pa.Table`, `pd.DataFrame -> pd.DataFrame`) while keeping `samav.normalization` free of eager `pandas` import overhead. | `P1-S11` Teacher loaders can pass either `pa.Table` or `pd.DataFrame` seamlessly; `schemas.py` remains 100% free of `numpy`/`pyarrow`/`pandas`. |
| D-2 | **Reuse existing SAMAV primitives instead of duplicating helpers** | Live codebase already provides `pipeline_lock()` (`samav.utils.locking`), `get_git_sha()`/`hash_config()`/`is_git_dirty()` (`samav.utils.provenance`), `read_bounded_json()`/`atomic_write_json()`/`utc_now_iso()` (`samav.compute.runtime`), `check_dvc_status()` (`samav.data.verifier`), `assert_no_leakage()`/`compute_split_sha256()` (`samav.splits.verifier`), `atomic_write_parquet()` (`samav.embeddings._shards`), and `compute_file_sha256()`/`compute_window_ids_sha256()`/`read_bounded_parquet()`/`extract_embedding_matrix()`/`validate_embedding_table_schema()` (`samav.embeddings.verifier`). | Wrap `EmbeddingError`/`ComputeError`/`LeakageError` into `NormalizationError` at `normalization/` boundaries so callers catch a single domain exception. Zero duplicated I/O or lock logic. |
| D-3 | **Normalize `manifest.parquet` `int32` keys vs. `window_embeddings.parquet` `int64` keys on join** | Live inspection of `data/processed/deap/manifest.parquet` confirmed `trial_idx` and `window_idx` are `int32` (and `valence_bin`/`arousal_bin` are `int8`), whereas `data/embeddings/deap/*/*/window_embeddings.parquet` stores `trial_idx` and `window_idx` as `int64`. | Align keys in Python `int` during manifest/embedding verification while keeping `window_embeddings_centered.parquet` strictly `int64` to match `build_window_arrow_schema()`. |
| D-4 | **Forbid `audit_*` column reads via explicit manifest column allowlist** | `manifest.parquet` includes `audit_consensus_*` and `audit_is_concordant` columns (`P1-S03`). Normalization must never read or depend on audit/consensus columns. | Project only `("window_id", "subject_id", "stimulus_id", "trial_idx", "window_idx", "valence_bin", "arousal_bin", "quadrant", "is_neutral_arousal")` via `pq.read_table(path, columns=...)` with an explicit guard rejecting any `audit_*` column name. |
| D-5 | **Stay comfortably within `MAX_RUN_PARAMS = 256` across all existing & new tests** | Verified live flattened `SamavConfig` = `193` params. Adding `NormalizationConfig` adds exactly `29` flattened params (`193 + 29 = 222`). `test_ppg_embeddings.py` asserts `len(flattened) + 6 <= 256` (`228 <= 256`), and `P1-S10` MLflow runs log `5` extra provenance params (`222 + 5 = 227 <= 256`). | `28` params of headroom remain; add a dedicated `MAX_RUN_PARAMS` drift guard test in `tests/test_normalization.py`. |
| D-6 | **Leaf per-encoder `outs:` in `dvc.yaml` (`normalize_deap`) + `.gitignore` guards** | Tracking parent `data/normalized/deap` would conflict with `eeg/reve` ablations and future `P1-S13` `eda/edamame` runs. Adding `data/embeddings/` and `data/normalized/` to `.gitignore` (preserving `!data/**/*.dvc`) prevents accidental Git staging of non-DVC audit JSONs or `.norm.lock`. | `dvc.yaml` declares `outs: [data/normalized/deap/eeg/luna, data/normalized/deap/ppg/normwear2]`; `tests/test_repo_hygiene.py` enforces both `.gitignore` entries. |
| D-7 | **Multi-modality CLI config composition & single-target override guard** | When `--modality all` is passed to `samav norm run/verify`, each target `(modality, encoder)` loads its own `SamavConfig` via `overrides=(f"dataset={dataset}", f"embeddings={modality}_{encoder}", *user_overrides)` so `encoder_config_hash` and MLflow `config_hash` bind accurately to that target. | Reject ambiguous single-target overrides (`--embeddings-dir`, `--normalized-dir`, or `-o embeddings=...`) when `--modality all` is active, exiting with code `1` and an actionable error message. |
| D-8 | **Zero build-time spikes required (100% deterministic CPU math verified against live DEAP caches)** | All upstream DEAP caches (`eeg/luna`, `eeg/reve`, `ppg/normwear2`), splits (`loso`, `lso`, `bi_disjoint`), and `manifest.parquet` are present and inspected locally. | No external network APIs or GPU runtimes are involved; all contracts are verified directly from live artifacts. |
| D-9 | **Label-free per-subject calibration for EEG pre-trial centering (transductive across held-out subjects)** | EEG centering subtracts each subject's own unlabeled $120\text{ s}$ pre-trial resting baseline centroid, including for held-out LOSO/Bi-Disjoint test subjects. It uses zero labels and zero cross-subject statistics, so it is leak-free, though it is a deliberate deviation from a strictly `train`-only fit. | `splits/verifier.py:assert_no_leakage()` checks split disjointness only and does not cover per-subject baseline calibration (independently verified by Gate 5). Deployment contract: at inference time (Phase 4), every new subject must provide an unlabeled $120\text{ s}$ resting baseline recording before EEG centering is applied. |

---

## 2. External & Live Repo Contracts (Verified `2026-12-25`)

| Contract | Provenance (Live Inspection `2026-12-25`) | Verified Details |
| :--- | :--- | :--- |
| **`manifest.parquet` (`P1-S03`)** | `data/processed/deap/manifest.parquet` | `5,120` rows, `26` cols, all non-nullable: `window_id: int64`, `subject_id: string`, `stimulus_id: int32`, `trial_idx: int32`, `window_idx: int32`, `valence_bin: int8`, `arousal_bin: int8`, `quadrant: string`, `is_neutral_valence: bool`, `is_neutral_arousal: bool` (+ `audit_*` cols forbidden in normalization). |
| **Split Parquet & Audit (`P1-S04`)** | `data/splits/deap/{loso,lso,bi_disjoint}.parquet`, `split_audit.json`, `src/samav/splits/{schemas,verifier}.py` | `SPLIT_ARROW_SCHEMA`: `protocol: string`, `fold_id: int32`, `window_id: int64`, `role: string` (all non-nullable; `20,480` rows for $k=5$). `SplitAuditReport.passed == True`, `protocols[p].split_sha256 == compute_split_sha256(split_table)`. |
| **EEG & PPG Embedding Caches (`P1-S08`, `P1-S09`)** | `data/embeddings/deap/{eeg/luna,ppg/normwear2}/`, `src/samav/embeddings/{base,verifier}.py` | `window_embeddings.parquet`: `5,120` rows, `window_id: int64`, `subject_id: string`, `trial_idx: int64`, `window_idx: int64`, `emb_0..emb_{D-1}: float32` ($D=256$ LUNA, $D=512$ REVE, $D=768$ NormWear-2, $D=64$ mock). `baseline_embeddings.parquet`: `1,280` rows, `subject_id: string`, `trial_idx: int64`, `emb_0..emb_{D-1}: float32`. `embedding_audit.json` conforms to `EmbeddingAuditReport` (`passed == True`, `encoder_config_hash`). |
| **Tracking & Config Budget (`P1-S01`, `P1-S02`)** | `src/samav/tracking/mlflow_client.py`, live `load_config()` | `MAX_RUN_PARAMS = 256`; live flattened `SamavConfig` = `193` params; `MAX_TRACKING_TAGS = 32`; `RESERVED_PROVENANCE_TAGS` must not be overridden; `test_env_example_parity_with_configs()` forbids undeclared `${oc.env:...}` tokens. |
| **Repo Quality, Typing & Boundary Gates** | `pyproject.toml`, `tests/test_boundaries.py`, `.github/workflows/ci.yml` | `mypy --strict` (`pydantic.mypy`), **zero `# type: ignore` comments** in `src/`, `scripts/`, `tests/`; `ruff format --check .` & `ruff check .` (incl. Bandit `S`); CI installs `uv sync --frozen --group ui --group biosignal` (CPU-only, no `[gpu]`). |

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

| Path | Action | Responsibility |
| :--- | :--- | :--- |
| `.gitignore` | Update | Add `data/embeddings/` and `data/normalized/` (preserving `!data/**/*.dvc`). |
| `configs/normalization/default.yaml` | Create | Locked per-modality normalization defaults (`eeg`, `ppg`, `eda`), numerical/calibration bounds, subdirs, MLflow experiment, and security/I/O caps. Zero `${oc.env:...}` tokens. |
| `configs/config.yaml` | Update | Add `- normalization: default` to `defaults:` list. |
| `src/samav/errors.py` | Update | Add `NormalizationError(SamavError)` (100% stdlib-only). |
| `src/samav/config/schema.py` | Update | Add `FoldCalibrationSubset`, `ModalityNormalizationConfig`, `NormalizationConfig`, and `SamavConfig.normalization: NormalizationConfig | None = None`. |
| `src/samav/normalization/__init__.py` | Create | Export public normalization schemas, request/result types, `compute_subject_centroids`, `center_window_embeddings`, `compute_fold_stats`, `extract_fold_zscore_params`, `apply_fold_zscore`, `run_normalization_pipeline`, `verify_normalization`. |
| `src/samav/normalization/schemas.py` | Create | Pure Pydantic v2 contracts (`CalibrationFallbackFold`, `SubjectSuppressionMetrics`, `FoldScaleSummary`, `NormalizationAuditReport`, `NormalizationVerificationResult`, `MultiModalityNormalizationVerificationResult`) and filename/pattern constants. Zero `numpy`/`pyarrow`/`pandas`/`sklearn`/ML/cloud imports. |
| `src/samav/normalization/centroid.py` | Create | Per-subject unlabeled pre-trial resting centroid computation (`subject_centroids.parquet`) and window subtraction (`window_embeddings_centered.parquet`) with `float64 -> float32` precision, exact subject-set equality, and `min_baselines_per_subject` / `expected_trials_per_subject` guards. |
| `src/samav/normalization/fold_scaler.py` | Create | Strictly `role == "train"` fold-local `mean`/`std` (`ddof=0`, clamped at `zscore_eps`) computation across configured `SplitsConfig.protocols` supporting `"all_train"` and `"low_arousal_or_neutral_train"` (with `< min_calibration_windows` fallback tracking), `fold_stats.parquet` Arrow schema builder, and reusable `extract_fold_zscore_params()` + `apply_fold_zscore()` (`pa.Table \| pd.DataFrame`). |
| `src/samav/normalization/pipeline.py` | Create | `.norm.lock`-guarded, idempotent orchestrator (`NormalizationPipelineRequest`, `run_normalization_pipeline()`) validating upstream audits/splits, running conditional centering + unconditional fold stats, computing window-weighted `SubjectSuppressionMetrics`, stage-verifying before atomic `os.replace()` + stale centered-file unlinking, and logging to `dev` MLflow. |
| `src/samav/normalization/verifier.py` | Create | Read-only 5-gate verifier (`evaluate_normalization()`, `verify_normalization()`) enforcing artifact-presence parity, schema/key alignment, upstream SHA-256 lineage, numerical hygiene, anti-collapse, mathematical zero-leakage + fallback recomputation (`<= fold_verify_atol`), and conditional centroid recomputation. |
| `src/samav/cli/norm.py` | Create | Typer + Rich sub-app `norm_app` with `samav norm run <dataset>` and `samav norm verify <dataset>` (`--modality eeg\|ppg\|all`, encoder flags, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, dir overrides, `-o/--override`, `--format text\|json`). |
| `src/samav/cli/main.py` | Update | Register `app.add_typer(norm_app, name="norm")`. |
| `src/samav/ui/normalization_helpers.py` | Create | Pure Page 8 helpers: `lstat()` `StatToken` cache keys, manifest + split + before/after embedding loading, `apply_fold_zscore()` display projection, deterministic 2D PCA (`sklearn.decomposition.PCA`), fold scale table formatting, CLI command builder, and empty-state guidance. |
| `src/samav/ui/pages/08_baseline_normalization.py` | Create | Page 8: Zero-leakage & suppression KPI cards, 1-click CPU normalization trigger (namespaced `norm_*` session keys), `@st.cache_data`-cached side-by-side Before vs. After 2D PCA Plotly plots (`subject_id`, `quadrant`, `arousal_bin`, `valence_bin`), and interactive Fold-Local Scale Audit Table. |
| `src/samav/ui/app.py` | Update | Add **08 Baseline Normalization** to the Workbench landing info callout. |
| `dvc.yaml` | Update | Add `normalize_deap` stage with leaf `outs: [data/normalized/deap/eeg/luna, data/normalized/deap/ppg/normwear2]`. |
| `.github/workflows/ci.yml` | Update | Add offline synthetic `samav norm run/verify` step right after synthetic PPG embedding checks. |
| `tests/test_boundaries.py` | Update | Add AST and subprocess import-isolation assertions for `src/samav/normalization/*.py` and `samav.cli.norm`. |
| `tests/test_repo_hygiene.py` | Update | Add `data/embeddings/` and `data/normalized/` to `REQUIRED_GITIGNORE_PATTERNS` and sandbox ignore checks. |
| `tests/test_normalization.py` | Create | Offline unit & integration tests for `NormalizationConfig`, `centroid.py`, `fold_scaler.py`, `apply_fold_zscore()` (`pa.Table` & `pd.DataFrame`), `SubjectSuppressionMetrics` (`>90%` ISVR drop on subject-offset fixture + safe mock-noise handling), idempotency, stale-file cleanup, `pipeline.py`, MLflow logging, `MAX_RUN_PARAMS` guard, CLI `run`/`verify`, and `dvc.yaml` DAG check. |
| `tests/test_normalization_verifier.py` | Create | Adversarial verifier tests proving all 5 gates catch test/val/excluded leakage, high-arousal contamination, missing/extra fallback folds, stale centered files when disabled, NaN/Inf, collapsed dimensions/subjects, missing/orphan baseline subjects, and upstream hash drift. |
| `tests/test_ui_normalization.py` | Create | Offline helper & `streamlit.testing.v1.AppTest` tests for Page 8 (`norm_*` session keys, empty states, Before vs. After PCA, fold scale table, and PPG uncentered mode). |

### 3.2 Layer & Import Isolation Rules (`tests/test_boundaries.py`)

- **`src/samav/normalization/schemas.py` (AST):** Forbids `numpy`, `pyarrow`, `pandas`, `sklearn`, `torch`, `scipy`, `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`.
- **All `src/samav/normalization/*.py` (AST):** Forbids `torch`, `pytorch_lightning`, `lightning`, `scipy`, `braindecode`, `huggingface_hub`, `safetensors`, `transformers`, `mne`, `pyriemann`, `neurokit2`, `lightgbm`, `sklearn`, `hydra`, `omegaconf`, `boto3`, `botocore`, `s3fs`, `google.cloud`, `azure`, `mlflow`, `streamlit`, `plotly`, `typer`, `samav.audit`, `samav.baselines`, `scripts`, `tests`.
- **Subprocess runtime isolation probe:** Importing `samav.normalization.schemas`, `samav.normalization.centroid`, `samav.normalization.fold_scaler`, `samav.normalization.pipeline`, `samav.normalization.verifier`, and `samav.cli.norm` must never load `torch`, `scipy`, `sklearn`, `mlflow`, `boto3`, `streamlit`, or `plotly` into `sys.modules`.

---

## 4. Configuration & Data Contracts

### 4.1 Hydra Config (`configs/normalization/default.yaml`) & Pydantic Schema (`src/samav/config/schema.py`)

Single source of truth for all defaults and bounds (zero hardcoded parameters in Python):

```yaml
eeg:
  apply_subject_baseline_centering: true
  apply_fold_local_zscore: true
  fold_calibration_subset: all_train
ppg:
  apply_subject_baseline_centering: false
  apply_fold_local_zscore: true
  fold_calibration_subset: low_arousal_or_neutral_train
eda:
  apply_subject_baseline_centering: false
  apply_fold_local_zscore: true
  fold_calibration_subset: low_arousal_or_neutral_train

min_calibration_windows: 32
min_train_windows_per_fold: 2
min_baselines_per_subject: 1
zscore_eps: 1.0e-6
max_abs_zscore_output: 100.0
fold_verify_atol: 1.0e-5
min_median_dim_std: 1.0e-4
subject_collapse_std_eps: 1.0e-6

normalized_subdir: normalized
synthetic_normalized_subdir: synthetic/normalized
mlflow_experiment_name: samav-normalization

max_parquet_bytes: 268435456
max_manifest_bytes: 2097152
max_split_parquet_bytes: 5242880
max_audit_json_bytes: 2097152
max_windows: 65536
lock_timeout_seconds: 30
stale_lock_ttl_seconds: 3600
dvc_status_timeout_seconds: 15
ui_cache_entries: 8
```

Pydantic v2 models added to `src/samav/config/schema.py` (`strict=True, extra="forbid", frozen=True, validate_default=True`):
- `FoldCalibrationSubset = Literal["all_train", "low_arousal_or_neutral_train"]`
- `ModalityNormalizationConfig`: `apply_subject_baseline_centering: bool`, `apply_fold_local_zscore: bool`, `fold_calibration_subset: FoldCalibrationSubset`.
- `NormalizationConfig`: fields matching `default.yaml` above with `Field` bounds (`min_calibration_windows >= 2`, `min_train_windows_per_fold >= 2`, `min_baselines_per_subject >= 1`, `0 < zscore_eps <= 1`, `max_abs_zscore_output > 0`, `0 < fold_verify_atol <= 1`, `0 < min_median_dim_std <= 1`, `0 < subject_collapse_std_eps <= 1`, `max_*_bytes >= 1024`, `max_windows >= 1`, `lock_timeout_seconds >= 1`, `stale_lock_ttl_seconds >= 1`, `dvc_status_timeout_seconds >= 1`, `1 <= ui_cache_entries <= 256`).
  - `@model_validator(mode="after")` enforces:
    1. `min_calibration_windows >= min_train_windows_per_fold`
    2. `stale_lock_ttl_seconds >= lock_timeout_seconds`
    3. `_validate_safe_rel_posix_path()` on `normalized_subdir` and `synthetic_normalized_subdir`, and `normalized_subdir != synthetic_normalized_subdir`.
  - Method `for_modality(self, modality: Modality) -> ModalityNormalizationConfig` returns `self.eeg`, `self.ppg`, or `self.eda`.
- `SamavConfig.normalization: NormalizationConfig | None = None`.

### 4.2 Persisted PyArrow Parquet Schemas (All Non-Nullable, `zstd` Compression)

1. **`subject_centroids.parquet`** *(emitted strictly when `apply_subject_baseline_centering == True`; sorted ascending by `subject_id`)*:
   - `subject_id`: `pa.string()` (`nullable=False`, matches `SAFE_IDENTIFIER_PATTERN`)
   - `n_baselines`: `pa.int64()` (`nullable=False`, `>= min_baselines_per_subject`)
   - `emb_0` .. `emb_{D-1}`: `pa.float32()` (`nullable=False`, finite)
2. **`window_embeddings_centered.parquet`** *(emitted strictly when `apply_subject_baseline_centering == True`; sorted ascending by `window_id`)*:
   - Exact schema parity with `build_window_arrow_schema(D)`:
     `window_id: pa.int64()`, `subject_id: pa.string()`, `trial_idx: pa.int64()`, `window_idx: pa.int64()`, `emb_0` .. `emb_{D-1}: pa.float32()` (all `nullable=False`).
3. **`fold_stats.parquet`** *(always emitted; sorted ascending by `(protocol, fold_id)`)*:
   - `protocol`: `pa.string()` (`nullable=False`, value in `SplitsConfig.protocols`)
   - `fold_id`: `pa.int32()` (`nullable=False`, matches `SPLIT_ARROW_SCHEMA`, contiguous `0..k-1`)
   - `n_train_windows`: `pa.int64()` (`nullable=False`, `>= min_train_windows_per_fold`, exact count of calibration windows fitted)
   - `mean_0` .. `mean_{D-1}`: `pa.float32()` (`nullable=False`, finite)
   - `std_0` .. `std_{D-1}`: `pa.float32()` (`nullable=False`, finite and `>= float32(zscore_eps)`)

### 4.3 Pydantic Audit & Verification Schemas (`src/samav/normalization/schemas.py`)

All models use `ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)`.

- Constants:
  - `WINDOW_EMBEDDINGS_CENTERED_FILENAME = "window_embeddings_centered.parquet"`
  - `SUBJECT_CENTROIDS_FILENAME = "subject_centroids.parquet"`
  - `FOLD_STATS_FILENAME = "fold_stats.parquet"`
  - `NORMALIZATION_AUDIT_FILENAME = "normalization_audit.json"`
  - `NORM_LOCK_FILENAME = ".norm.lock"`
  - `SHA256_HEX_PATTERN = r"^[0-9a-f]{64}$"`
  - `CENTERED_EMITTED_ARTIFACTS = (WINDOW_EMBEDDINGS_CENTERED_FILENAME, SUBJECT_CENTROIDS_FILENAME, FOLD_STATS_FILENAME, NORMALIZATION_AUDIT_FILENAME)`
  - `UNCENTERED_EMITTED_ARTIFACTS = (FOLD_STATS_FILENAME, NORMALIZATION_AUDIT_FILENAME)`
- `CalibrationFallbackFold`: `protocol: SplitProtocol`, `fold_id: int (ge=0)`, `calm_window_count: int (ge=0)`, `all_train_window_count: int (ge=2)`.
- `SubjectSuppressionMetrics`: `isvr_before: float (0..1)`, `isvr_after: float (0..1)`, `isvr_reduction_pct: float` (finite, unconstrained sign), `centroid_dist_before: float (ge=0)`, `centroid_dist_after: float (ge=0)`, `fold_train_isvr_mean: float (0..1)`. All floats validated with `math.isfinite`.
- `FoldScaleSummary`: `protocol: SplitProtocol`, `fold_id: int (ge=0)`, `n_train_windows: int (ge=2)`, `used_fallback: bool`, `mean_min: float`, `mean_median: float`, `mean_max: float`, `std_min: float (gt=0)`, `std_median: float (gt=0)`, `std_max: float (gt=0)`, `clamped_dim_count: int (ge=0)`.
- `NormalizationAuditReport`:
  - Identity & provenance: `schema_version: Literal["1.0"] = "1.0"`, `dataset`, `modality: Modality`, `encoder_name: EncoderName`, `is_synthetic: bool`, `generated_at_utc`, `git_sha`, `config_hash`, `encoder_config_hash`, `manifest_sha256`, `window_ids_sha256`, `window_embeddings_sha256`, `baseline_embeddings_sha256: str | None`, `split_sha256_by_protocol: dict[SplitProtocol, str]`, `embedding_dim: int (ge=1)`.
  - Config & artifact flags: `apply_subject_baseline_centering: bool`, `apply_fold_local_zscore: bool`, `fold_calibration_subset: FoldCalibrationSubset`, `min_calibration_windows: int (ge=2)`, `centered_artifacts_emitted: bool`, `fold_stats_emitted: Literal[True] = True`, `emitted_artifacts: tuple[str, ...]`.
  - Counts & diagnostics: `n_subjects`, `n_windows`, `n_baselines`, `n_fold_stats_rows`, `calibration_fallback_folds: tuple[CalibrationFallbackFold, ...]`, `suppression: SubjectSuppressionMetrics`, `fold_scale_summaries: tuple[FoldScaleSummary, ...]`, `fold_max_abs_diff_mean: float (ge=0)`, `fold_max_abs_diff_std: float (ge=0)`, `centered_max_abs_diff: float | None`, `centered_median_dim_std: float | None`, `fold_min_median_dim_std: float (ge=0)`, `nan_inf_count: int (ge=0)`, `collapsed_subjects: tuple[str, ...]`.
  - Operational: `cache_hit: bool = False`, `elapsed_sec: float (gt=0)`, `dvc_status: DvcStatus`, `mlflow_run_id: str | None = None`, `passed: bool`, `errors: tuple[str, ...] = ()`, `warnings: tuple[str, ...] = ()`.
  - `@model_validator(mode="after")` enforces:
    - `centered_artifacts_emitted == apply_subject_baseline_centering`
    - `(baseline_embeddings_sha256 is not None) == apply_subject_baseline_centering`
    - `emitted_artifacts == (CENTERED_EMITTED_ARTIFACTS if centered_artifacts_emitted else UNCENTERED_EMITTED_ARTIFACTS)`
    - every digest in `split_sha256_by_protocol` matches `SHA256_HEX_PATTERN` and `split_sha256_by_protocol` is non-empty.
- `NormalizationVerificationResult`: `passed: bool`, `normalized_dir: StrictPath`, `audit_report: NormalizationAuditReport | None = None`, `errors: tuple[str, ...] = ()`, `warnings: tuple[str, ...] = ()`.
- `MultiModalityNormalizationVerificationResult`: `passed: bool`, `dataset: str`, `is_synthetic: bool`, `results: dict[Modality, NormalizationVerificationResult]` (used for deterministic JSON output when `samav norm verify --modality all --format json`).

---

## 5. Core Engine Design (`src/samav/normalization/`)

### 5.1 Per-Subject Resting Centroid Subtraction (`centroid.py`)

Public functions (pure, deterministic, functional/RORO):
- `build_subject_centroids_arrow_schema(embedding_dim: int) -> pa.Schema`
- `validate_subject_centroids_schema(table: pa.Table, *, embedding_dim: int) -> list[str]`
- `compute_subject_centroids(baseline_table: pa.Table, *, embedding_dim: int, min_baselines_per_subject: int, expected_baselines_per_subject: int | None = None) -> pa.Table`
  - Guard clauses (raising `NormalizationError`): validate `baseline_table` against `build_baseline_arrow_schema(embedding_dim)`, reject non-finite values, reject invalid `subject_id` (not matching `SAFE_IDENTIFIER_PATTERN`), reject duplicate `(subject_id, trial_idx)` keys, reject `n_baselines < min_baselines_per_subject`, and when `expected_baselines_per_subject is not None` (`strict_full or not is_synthetic`) reject `n_baselines != expected_baselines_per_subject`.
  - Compute per-subject arithmetic mean in `float64` across each subject's baseline rows and cast to `float32`; return `pa.Table` sorted ascending by `subject_id`.
- `center_window_embeddings(window_table: pa.Table, centroids_table: pa.Table, *, embedding_dim: int) -> pa.Table`
  - Guard clauses (raising `NormalizationError`): validate both table schemas, verify finite values, assert exact subject-set equality $S_{\text{win}} == S_{\text{base}}$ (rejecting both missing subject baselines and orphan baseline subjects).
  - Subtract `float64(centroid[s])` from each window row `float64(z[w])`, cast to `float32`, verify zero `NaN`/`Inf`, and return `pa.Table` sorted ascending by `window_id` with exact `build_window_arrow_schema(embedding_dim)`.

### 5.2 Leak-Free Fold-Local Standardization (`fold_scaler.py`)

Public functions:
- `build_fold_stats_arrow_schema(embedding_dim: int) -> pa.Schema`
- `validate_fold_stats_schema(table: pa.Table, *, embedding_dim: int) -> list[str]`
- `select_fold_calibration_window_ids(*, train_window_ids: Sequence[int], calm_window_id_set: frozenset[int], subset: FoldCalibrationSubset, min_calibration_windows: int, min_train_windows_per_fold: int, protocol: SplitProtocol, fold_id: int) -> tuple[tuple[int, ...], CalibrationFallbackFold | None]`
  - Raises `NormalizationError` if `len(train_window_ids) < min_train_windows_per_fold`.
  - If `subset == "all_train"`, returns `(tuple(train_window_ids), None)`.
  - If `subset == "low_arousal_or_neutral_train"`, computes `calm_wids = tuple(wid for wid in train_window_ids if wid in calm_window_id_set)`. If `len(calm_wids) >= min_calibration_windows`, returns `(calm_wids, None)`; else returns `(tuple(train_window_ids), CalibrationFallbackFold(protocol=protocol, fold_id=fold_id, calm_window_count=len(calm_wids), all_train_window_count=len(train_window_ids)))`.
- `compute_fold_stats(*, target_embeddings: pa.Table, split_tables_by_protocol: Mapping[SplitProtocol, pa.Table], manifest_table: pa.Table, embedding_dim: int, subset: FoldCalibrationSubset, min_calibration_windows: int, min_train_windows_per_fold: int, zscore_eps: float) -> tuple[pa.Table, tuple[CalibrationFallbackFold, ...], tuple[FoldScaleSummary, ...]]`
  - Pre-builds `calm_window_id_set` from `manifest_table` columns `("window_id", "arousal_bin", "is_neutral_arousal")` using `(arousal_bin == 0) | is_neutral_arousal` (strictly valence-agnostic; zero `audit_*` access).
  - Builds `wid -> row_idx` lookup over `target_embeddings`.
  - Iterates `(protocol, fold_id)` sorted ascending by `(protocol, fold_id)`:
    - Filters split rows strictly to `role == "train"`.
    - Verifies every `train` `window_id` exists in `target_embeddings`.
    - Resolves calibration `window_id`s via `select_fold_calibration_window_ids()`.
    - Computes `mean64 = np.mean(X64, axis=0)` and `std64 = np.std(X64, axis=0, ddof=0)`, clamps `clamped_std64 = np.maximum(std64, zscore_eps)`, counts `clamped_dim_count = int(np.count_nonzero(std64 < zscore_eps))`, casts `mean` and `std` to `float32`, and records `FoldScaleSummary`.
  - Returns `(fold_stats_table, tuple(fallbacks), tuple(summaries))` sorted ascending by `(protocol, fold_id)`.
- `extract_fold_zscore_params(fold_stats: pa.Table | pd.DataFrame, protocol: SplitProtocol, fold_id: int, *, embedding_dim: int | None = None) -> tuple[NDArray[np.float32], NDArray[np.float32]]`
  - Re-validates inputs: accepts `pa.Table` or duck-typed `pd.DataFrame`, filters `(protocol, fold_id)`, raises `NormalizationError` if missing or duplicated, infers/validates `embedding_dim`, verifies finite values and `std > 0`, and returns `(mean, std)` as 1D contiguous `float32` arrays of shape `(D,)`.
- `apply_fold_zscore(embeddings: TTable, fold_stats: pa.Table | pd.DataFrame, protocol: SplitProtocol, fold_id: int) -> TTable`
  - Overloaded for `pa.Table -> pa.Table` and `pd.DataFrame -> pd.DataFrame` (under `if TYPE_CHECKING: import pandas as pd`).
  - Preserves all leading metadata columns in exact order and dtype; identifies `emb_0..emb_{D-1}`, verifies finite inputs, extracts `(mean, std)` via `extract_fold_zscore_params(..., embedding_dim=D)`, computes `float32((float64(X) - float64(mean)) / float64(std))`, asserts finite output, and returns the exact input tabular type.

### 5.3 Subject-Suppression Diagnostics & Five-Gate Verifier (`verifier.py`)

- **Window-Weighted Suppression Math (`compute_subject_suppression_metrics()`):**
  - Given `(N, D)` `float64` matrix $Z$ and `subject_ids`:
    - $\bar{z} = \frac{1}{N}\sum_{i=1}^N z_i$, $\text{Var}_{\text{total}} = \frac{1}{N}\sum_{i=1}^N \|z_i - \bar{z}\|_2^2$.
    - For each subject $s$ with $N_s$ windows and subject mean $\bar{z}_s^{\text{win}}$:
      $\text{Var}_{\text{between}} = \frac{1}{N}\sum_s N_s \|\bar{z}_s^{\text{win}} - \bar{z}\|_2^2$,
      $\text{CentroidDist} = \frac{1}{N}\sum_s N_s \|\bar{z}_s^{\text{win}} - \bar{z}\|_2$.
    - $\text{ISVR} = \min(1.0, \max(0.0, \text{Var}_{\text{between}} / \text{Var}_{\text{total}}))$ if $\text{Var}_{\text{total}} > 10^{-12}$ else `0.0`.
  - When `apply_subject_baseline_centering == True`: evaluates before on raw `window_embeddings` and after on `window_embeddings_centered`, with `isvr_reduction_pct = 100.0 * (isvr_before - isvr_after) / isvr_before` if `isvr_before > 1e-12` else `0.0`.
  - When `apply_subject_baseline_centering == False`: sets `isvr_after = isvr_before`, `isvr_reduction_pct = 0.0`, `centroid_dist_after = centroid_dist_before`.
  - `fold_train_isvr_mean`: arithmetic mean of $\text{ISVR}(Z_{\text{train}, p, f})$ across all `(protocol, fold_id)` `role == "train"` splits (`all_train_wids`), transformed via `apply_fold_zscore()` when `apply_fold_local_zscore == True`, else evaluated on the active target embedding table.
- **Five-Gate Read-Only Verification (`evaluate_normalization()` & `verify_normalization()`):**
  - Core signature:
    `evaluate_normalization(*, normalized_dir: Path, processed_dir: Path, splits_dir: Path, embeddings_dir: Path, dataset_cfg: DatasetConfig, splits_cfg: SplitsConfig, norm_cfg: NormalizationConfig, embeddings_cfg: EmbeddingsConfig | None, modality: Modality, encoder_name: EncoderName, is_synthetic: bool, strict_full: bool = False, candidate_report: NormalizationAuditReport | None = None, artifact_paths: Mapping[str, Path] | None = None) -> NormalizationVerificationResult`
  - **Two execution modes (non-circular pre-promotion vs. read-only post-promotion):**
    - *Pre-promotion staging mode* (`candidate_report` and `artifact_paths` provided by `pipeline.py`): Gate 1 validates the in-memory `candidate_report` (built with `passed=False`, `errors=()`, and computed provenance SHA-256s / suppression metrics / fold summaries) instead of reading `normalization_audit.json` from disk, resolves each declared Parquet artifact via `artifact_paths` (mapping logical filenames such as `fold_stats.parquet` to `.staging_*` paths), and skips the `normalization_audit.json` on-disk existence check and stale-live-file absence check (since stale live files are unlinked during promotion in §5.4 step 8). Gate recomputation metrics (`fold_max_abs_diff_mean`, `fold_max_abs_diff_std`, `centered_max_abs_diff`, `centered_median_dim_std`, `fold_min_median_dim_std`, `nan_inf_count`, `collapsed_subjects`) and any gate warnings (including `max_abs_zscore_output` clamp warnings) are returned in the updated `audit_report` via `candidate_report.model_copy(update=...)`.
    - *Post-promotion read-only mode* (`verify_normalization()`, calling `evaluate_normalization(..., candidate_report=None, artifact_paths=None)`): reads `normalization_audit.json` from `normalized_dir`, resolves all artifacts at their canonical live paths inside `normalized_dir`, and enforces stale-file absence when `centered_artifacts_emitted == False`. If `normalization_audit.json` is absent (e.g., never normalized or interrupted mid-promotion), `verify_normalization()` returns `NormalizationVerificationResult(passed=False, normalized_dir=normalized_dir, audit_report=None, errors=("Normalization audit not found (directory not normalized): ...",))` without raising an unhandled exception.
  - Enforces non-symlink regular-file checks, zero `audit_*` column reads on `manifest.parquet`, and configured byte caps (`max_parquet_bytes`, `max_manifest_bytes`, `max_split_parquet_bytes`, `max_audit_json_bytes`).
  - **Gate 1 (Provenance, Schema & Artifact-Presence Completeness):** Validates `normalization_audit.json` (or `candidate_report` in staging mode) against `NormalizationAuditReport`; asserts `centered_artifacts_emitted == modality_cfg.apply_subject_baseline_centering`, `apply_fold_local_zscore == modality_cfg.apply_fold_local_zscore`, `fold_calibration_subset == modality_cfg.fold_calibration_subset`, `min_calibration_windows == norm_cfg.min_calibration_windows`, `fold_stats_emitted == True`, and exact `emitted_artifacts` tuple; asserts every declared Parquet artifact exists at its resolved path (via `artifact_paths` in staging mode or canonical `normalized_dir` path in read-only mode) **and**, in read-only mode, asserts `normalization_audit.json` exists and `window_embeddings_centered.parquet` & `subject_centroids.parquet` are **absent** on disk when `centered_artifacts_emitted == False`; validates exact Arrow schemas and non-null columns; checks $100\%$ ascending `window_id` and `(subject_id, trial_idx, window_idx)` alignment with `manifest.parquet`; validates upstream `embedding_audit.json` (`passed == True`, matching `(dataset, modality, encoder_name, is_synthetic)`, and matching `encoder_config_hash == compute_encoder_config_hash(embeddings_cfg)` + `embedding_dim` when `embeddings_cfg` matches `(modality, encoder_name)`) and `split_audit.json` (`passed == True`); checks exact SHA-256 match for `manifest_sha256`, `window_ids_sha256`, `encoder_config_hash`, `window_embeddings_sha256`, `baseline_embeddings_sha256` (when centering active), and `split_sha256_by_protocol`.
  - **Gate 2 (Numerical Hygiene & Extreme-Output Warning):** Zero `NaN`/`Inf` across all emitted Parquet tables; every `fold_stats.parquet` row has `std_d >= float32(zscore_eps)` and `n_train_windows >= min_train_windows_per_fold`. Additionally, when `apply_fold_local_zscore == True`, checks standardized outputs across all windows for each `(protocol, fold_id)`: if any fold has `clamped_dim_count > 0` or `max(|z_out|) > norm_cfg.max_abs_zscore_output`, appends a structured non-fatal warning to `warnings` naming `(protocol, fold_id)`, `clamped_dim_count`, and the observed `max_abs_output` (so constant-train / varying-test explosions are surfaced in `normalization_audit.json` and Page 8 UI without breaking valid constant-feature fixtures).
  - **Gate 3 (Anti-Collapse):** Unconditionally verifies `median(std_0..D-1) > min_median_dim_std` for every row in `fold_stats.parquet`; when `centered_artifacts_emitted == True`, also verifies `median(std(window_embeddings_centered, axis=0, ddof=0)) > min_median_dim_std` and zero constant-vector subjects (`max_d std_d > subject_collapse_std_eps` for every subject).
  - **Gate 4 (Mathematical Zero-Leakage & Fallback Proof):** Reloads `splits/<dataset>/<protocol>.parquet` and `manifest.parquet`, runs `assert_no_leakage()`, independently recomputes `fold_stats` + `calibration_fallback_folds` via `compute_fold_stats()` strictly on `role == "train"`, asserts exact equality of `calibration_fallback_folds`, exact `(protocol, fold_id)` and `n_train_windows` match, and `max_abs_diff <= fold_verify_atol` (`1e-5`) on both `mean` and `std`.
  - **Gate 5 (Conditional Subject-Centroid Integrity):** When `centered_artifacts_emitted == True`, independently recomputes `subject_centroids` and `window_embeddings_centered` from raw upstream Parquet files, checks exact sorted subject-set equality, `n_baselines >= min_baselines_per_subject` (and `== expected_trials_per_subject` under `strict_full or not is_synthetic`), and `max_abs_diff <= fold_verify_atol` (`1e-5`). When `centered_artifacts_emitted == False`, Gate 5 passes as not-applicable after Gate 1 confirms no stale centered files exist.

### 5.4 Lock-Guarded Idempotent Orchestrator (`pipeline.py`)

- `NormalizationPipelineRequest(BaseModel)` (`strict=True, extra="forbid", frozen=True`):
  - `config: SamavConfig`, `dataset: str`, `modality: Modality`, `encoder_name: EncoderName`, `synthetic: bool = False`, `strict_full: bool = False`, `force: bool = False`, `dry_run: bool = False`, `skip_cloud: bool = False`, `skip_dvc: bool = False`, `data_dir: StrictPath | None = None`, `processed_dir: StrictPath | None = None`, `splits_dir: StrictPath | None = None`, `embeddings_dir: StrictPath | None = None`, `normalized_dir: StrictPath | None = None`, `repo_root: StrictPath | None = None`.
- Path resolvers (reusing existing upstream resolvers for real vs. `--synthetic` and `--*-dir` overrides):
  - `processed_dir`: reuse `resolve_processed_dir(data_dir=..., dataset_cfg=..., synthetic=request.synthetic, override_dir=request.processed_dir)` from `samav.embeddings.eeg_pipeline` (`data/[synthetic/]processed/<dataset>`).
  - `splits_dir`: reuse `resolve_split_roots(config=cfg, splits_cfg=splits_cfg, dataset=request.dataset, synthetic=request.synthetic, data_dir=data_dir, processed_dir=processed_dir, splits_dir=request.splits_dir)[1]` from `samav.splits.pipeline` (`data/[synthetic/]splits/<dataset>`).
  - `embeddings_dir`: reuse `resolve_embeddings_dir(data_dir=..., dataset_cfg=..., embeddings_cfg=emb_cfg, synthetic=request.synthetic, override_dir=request.embeddings_dir)` from `samav.embeddings.eeg_pipeline` (`data/[synthetic/]embeddings/<dataset>/<modality>/<encoder>`).
  - `normalized_dir`: new `resolve_normalized_dir(data_dir, dataset, modality, encoder_name, norm_cfg, synthetic, override_dir=None) -> Path` returning `data/[synthetic/]normalized/<dataset>/<modality>/<encoder>/` (or `override_dir.resolve()`).
  - All upstream files (`manifest.parquet`, `split_audit.json` + `<protocol>.parquet`, `embedding_audit.json` + `window_embeddings.parquet` / `baseline_embeddings.parquet`) are read strictly from those resolved directories (under `data/synthetic/...` when `--synthetic` is set). Under `--synthetic` without `--strict-full`, `centroid.py` enforces `n_baselines >= min_baselines_per_subject` (`1`) rather than `expected_trials_per_subject`; `min_calibration_windows=32` applies uniformly to real and synthetic splits (4-subject CI synthetic DEAP has `88–96` calm/neutral train windows per fold and passes without fallback, while smaller micro-folds with `< 32` calm/neutral train windows deterministically exercise the `all_train` fallback path in unit tests).
- Execution flow (`run_normalization_pipeline(request, *, tracking_backend=None) -> NormalizationAuditReport`):
  1. Validate `config.dataset`, `config.splits`, `config.normalization`, symlink safety on target dirs, and `manifest.parquet` / `splits/` / `embeddings/` presence.
  2. If `dry_run`: validate upstream `embedding_audit.json` (`passed == True`), `split_audit.json` (`passed == True`), and required files without acquiring `.norm.lock` or writing any files; raise `NormalizationError` if missing/invalid, otherwise return a validated dry-run summary or dedicated `NormalizationDryRunPlan` (pipeline helper `plan_normalization_dry_run()`).
  3. Acquire `pipeline_lock(normalized_dir / NORM_LOCK_FILENAME, timeout_seconds=norm_cfg.lock_timeout_seconds, stale_ttl_seconds=norm_cfg.stale_lock_ttl_seconds, warnings=lock_warnings, error_cls=NormalizationError)`. Following the `P1-S08`/`P1-S09` precedent (`EMBED_LOCK_FILENAME` inside leaf `outs:` dirs), `pipeline_lock()` removes `.norm.lock` on context exit, and all `.staging_*` files are unconditionally unlinked in `finally:` so clean or failed runs leave zero lock/staging files in DVC-tracked output directories.
  4. **Idempotency fast path:** If `not request.force` and `(normalized_dir / NORMALIZATION_AUDIT_FILENAME).is_file()`, run `verify_normalization(...)`; if `passed == True`, return `audit_report.model_copy(update={"cache_hit": True})`.
  5. Load upstream `manifest.parquet` (non-audit columns only), `splits/<protocol>.parquet` (with `assert_no_leakage()`), `window_embeddings.parquet`, and (when `apply_subject_baseline_centering == True`) `baseline_embeddings.parquet`. Resolve `dvc_status: DvcStatus = "skipped"`; when `not request.skip_dvc and not request.synthetic`, call `check_dvc_status(normalized_dir, timeout_seconds=norm_cfg.dvc_status_timeout_seconds)` (passing the leaf per-encoder `normalized_dir` matching the DVC `outs:` entry) and append any returned warning.
  6. Inside a `try: ... finally:` block that unlinks all `.staging_*` paths, stage outputs to sibling `.staging_*` files (`atomic_write_parquet()` with `zstd`):
     - If `apply_subject_baseline_centering == True`: compute `subject_centroids` and `window_embeddings_centered`, write `.staging_subject_centroids.parquet` and `.staging_window_embeddings_centered.parquet`.
     - Unconditionally compute `fold_stats`, write `.staging_fold_stats.parquet`.
  7. Build `candidate_report` in memory with `passed=False`, `errors=()`, computed provenance SHA-256s, `suppression`, `fold_scale_summaries`, `dvc_status`, and `emitted_artifacts`, and run 5-gate `evaluate_normalization(..., candidate_report=candidate_report, artifact_paths=staging_artifact_paths)`. Construct `final_report` via `candidate_report.model_copy(update=...)` from the gate evaluation (`passed`, `errors`, `warnings`, recomputed diff/collapse metrics); if `not final_report.passed`, raise `NormalizationError` (cleaning up `.staging_*` in `finally:` without touching live files).
  8. **Commit-marker-ordered promotion + stale-file hygiene:** Refuse symlink targets on `normalization_audit.json`, `fold_stats.parquet`, `subject_centroids.parquet`, and `window_embeddings_centered.parquet`. First **invalidate the commit marker** by unlinking any pre-existing `normalization_audit.json` (`audit_path.unlink(missing_ok=True)`) so concurrent lock-free readers (Page 8 UI or `samav norm verify`) never observe new Parquet data paired with an old-generation audit. Next promote `.staging_fold_stats.parquet -> fold_stats.parquet` via `os.replace()`. If `apply_subject_baseline_centering == True`, promote `.staging_subject_centroids.parquet` and `.staging_window_embeddings_centered.parquet` via `os.replace()`; else unlink any pre-existing `subject_centroids.parquet` and `window_embeddings_centered.parquet`. Finally **write the commit marker last** via `atomic_write_json(audit_path, final_report)`.
  9. If `not request.skip_cloud`: log to `dev` MLflow via `mlflow_run()` (`experiment_name=norm_cfg.mlflow_experiment_name`, `run_name=f"norm-{dataset}-{modality}-{encoder_name}"`, tags `story_id="P1-S10"`, `dataset`, `modality`, `encoder_name`, `synthetic`, `apply_centering`, `apply_fold_local_zscore`, `calibration_subset`; params `norm_manifest_sha256`, `norm_encoder_config_hash`, `norm_split_loso_sha256`, `norm_split_lso_sha256`, `norm_split_bi_disjoint_sha256`; metrics `isvr_before`, `isvr_after`, `isvr_reduction_pct`, `fold_train_isvr_mean`, `centroid_dist_before`, `centroid_dist_after`, `fold_max_abs_diff`, `fallback_fold_count`, `elapsed_sec`; artifact `normalization_audit.json` under `artifact_path="normalization"`), update `mlflow_run_id` in `normalization_audit.json`.

---

## 6. CLI & Workbench UI Design

### 6.1 Unified CLI (`src/samav/cli/norm.py`, registered in `src/samav/cli/main.py`)

- `samav norm run <dataset>`:
  - Options: `--modality eeg|ppg|all` (default `"all"`), `--eeg-encoder luna|reve|mock` (default `"luna"`), `--ppg-encoder normwear2|mock` (default `"normwear2"`), `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--embeddings-dir`, `--normalized-dir`, `--config-dir`, `-o/--override` (repeatable).
  - Validation: rejects invalid `<dataset>` / encoder pairs; rejects `--embeddings-dir`, `--normalized-dir`, or `-o embeddings=...` when `--modality all` (exit `1`).
  - Per-target config: loads `load_config(ConfigLoadRequest(config_dir=..., overrides=(f"dataset={dataset}", f"embeddings={modality}_{encoder}", *extra_overrides)))`.
  - Output: Rich summary table showing Modality, Encoder, Centering, Fold Z-Score, Calibration Subset, ISVR Before $\rightarrow$ After (`%`), Fallback Folds, Cache Hit, DVC, MLflow Run ID, and Status (`PASS`/`FAIL`). Exits `0` if all targets pass, `1` otherwise.
- `samav norm verify <dataset>`:
  - Options: same target/dir/override options as `run` (minus `--force`, `--dry-run`, `--skip-cloud`), plus `--format text|json` (default `"text"`).
  - Output: Rich verification table (text) or deterministic JSON (`NormalizationVerificationResult` for single modality, `MultiModalityNormalizationVerificationResult` for `--modality all`). Exits `0` if all targets pass, `1` otherwise.

### 6.2 SAMAV Workbench Page 8 (`08_baseline_normalization.py` & `normalization_helpers.py`)

- **UI State Lifecycle:**
  - Initialize namespaced session keys before reading: `norm_last_context`, `norm_last_error`, `norm_last_banner`.
  - Clear stale `norm_last_error` and `norm_last_banner` whenever `(dataset, synthetic, modality, eeg_encoder, ppg_encoder)` changes or when the **Run & Verify Normalization** button is clicked.
  - Process the button action *before* calling `@st.cache_data` verification/PCA loaders so newly normalized outputs render immediately on the same rerun.
- **Caching & Bounds:**
  - `@st.cache_data(max_entries=norm_cfg.ui_cache_entries, ttl=60, show_spinner=False)` keyed on `lstat()` `StatToken` tuples covering raw `window_embeddings.parquet`, `baseline_embeddings.parquet`, `window_embeddings_centered.parquet`, `subject_centroids.parquet`, `fold_stats.parquet`, `normalization_audit.json`, `manifest.parquet`, and active split Parquet file.
- **Sections:**
  1. **Zero-Leakage & Suppression KPI Cards:** Overall Gate (`PASS`/`FAIL`), Zero Fold Leakage (`PASS` + `max_abs_diff` + `fold_calibration_subset` / fallback count), ISVR Before $\rightarrow$ After (`%` reduction when `centered_artifacts_emitted`, else `Fold-ZScore Only` badge), Numerical Hygiene (`0 NaN/Inf` + total/max `clamped_dim_count`), Upstream Hash Provenance (`manifest`, `encoder_config`, `splits`). When `normalization_audit.json` is absent (including mid-promotion or unnormalized targets), treat the target cleanly as "not normalized" and render actionable empty-state CLI guidance rather than an error traceback.
  2. **Side-by-Side Before vs. After 2D PCA (Plotly):** Deterministic `PCA(n_components=2, random_state=cfg.seed)` joined on `window_id` with `manifest.parquet` (`subject_id`, `quadrant`, `arousal_bin`, `valence_bin`).
     - When `centered_artifacts_emitted == True` (EEG default): compares **Raw** vs. **Subject-Baseline-Centered** (with optional checkbox to apply the selected `(protocol, fold_id)` post-centering `apply_fold_zscore`).
     - When `centered_artifacts_emitted == False` (PPG default): compares **Raw** vs. **Selected `(protocol, fold_id)` Train-Standardized** (`apply_fold_zscore`), labeling train/val/test roles in hover text.
  3. **Fold-Local Scale Audit Table:** Unconditional protocol selector (`loso`, `lso`, `bi_disjoint`) displaying `fold_id`, `n_train_windows`, `used_fallback`, `mean` (min/median/max), `std` (min/median/max), and `clamped_dim_count`.

---

## 7. MLOps, DVC, CI/CD & Zero-Manual-Lookup Verification

- **DVC Stage (`dvc.yaml`):** Lists only the leaf per-encoder output directories (never `.norm.lock` or `.staging_*`):
  ```yaml
  normalize_deap:
    cmd: uv run samav norm run deap --modality all --eeg-encoder luna --ppg-encoder normwear2 --skip-cloud --skip-dvc
    deps:
      - configs/normalization/default.yaml
      - src/samav/normalization
      - data/processed/deap/manifest.parquet
      - data/embeddings/deap/eeg/luna
      - data/embeddings/deap/ppg/normwear2
      - data/splits/deap
    outs:
      - data/normalized/deap/eeg/luna
      - data/normalized/deap/ppg/normwear2
  ```
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Add immediately after `Run synthetic PPG embedding & remote dry-run smoke checks`:
  ```yaml
      - name: Run synthetic baseline normalization & verification smoke checks
        run: |
          uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc
          uv run samav norm verify deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc
  ```
- **Zero-Manual-Lookup Check:** P1-S10 introduces no new cloud infrastructure, secrets, buckets, endpoints, or remote `.env` configuration. All paths resolve from `SamavConfig` / Hydra defaults with CLI overrides, and `--skip-cloud` supports 100% offline runs.

---

## 8. Testability & Quality-Gate Verification Plan

All tests run 100% offline with deterministic seeded fixtures (no network, no GPU, no live AWS/MLflow).

### 8.1 Test Suites
1. **`tests/test_normalization.py`:**
   - `NormalizationConfig` invariants (valid defaults, `min_calibration_windows < min_train_windows_per_fold` rejected, colliding subdirs rejected, bad TTL rejected, zero new env tokens).
   - `centroid.py` exact math (`float64 -> float32`), subject-set mismatch/orphan rejection, `min_baselines_per_subject` / `strict_full` rejection.
   - `fold_scaler.py` `all_train` vs. `low_arousal_or_neutral_train` (`(arousal_bin == 0) | is_neutral_arousal`, valence-agnostic), `< min_calibration_windows` fallback tracking, zero-variance `zscore_eps` clamping.
   - `apply_fold_zscore()` on both `pa.Table` and `pd.DataFrame` (preserving exact column order/types, calibration-train `|mean| <= 1e-5` & non-constant `|std - 1| <= 1e-5`, zero `NaN`/`Inf` on constant columns, `val`/`test` using train stats only), plus a constant-train / varying-test dimension fixture asserting `clamped_dim_count >= 1`, finite output, and a `max_abs_zscore_output` audit warning in `normalization_audit.json.warnings`.
   - `SubjectSuppressionMetrics`: synthetic subject-offset embeddings achieve `> 90%` `isvr_reduction_pct`; uncorrelated mock noise or negative reduction never raises `ValidationError`.
   - `pipeline.py`: EEG (centered + fold z-score) and PPG (uncentered + calm fold z-score), idempotent cache hit, `--force` toggling `apply_subject_baseline_centering` from `true -> false` unlinks stale centered Parquet files, `--dry-run` writes zero files, clean-run and failed-run assertions proving `normalized_dir` contains only declared `emitted_artifacts` (no leftover `.norm.lock` or `.staging_*`), injected mid-promotion failure (failing second `os.replace`) proving `normalization_audit.json` is absent afterward and verifier/UI treat the directory as not normalized, stub `TrackingBackend` MLflow logging + `MAX_RUN_PARAMS` (`<= 256`) drift guard, CLI `samav norm run/verify` (single & `--modality all`, `--format json`, rejecting ambiguous `--modality all` single-target overrides), and `dvc.yaml` `normalize_deap` validation.
2. **`tests/test_normalization_verifier.py`:**
   - Proves Gate 1 catches missing artifacts, unexpected stale centered files when `centered_artifacts_emitted == False`, schema/null violations, upstream `embedding_audit.json`/`split_audit.json` `passed == False`, and SHA-256 drift (`manifest`, `window_ids`, `encoder_config`, `window_embeddings`, `baseline_embeddings`, `splits`).
   - Proves Gate 2 catches `NaN`/`Inf` and `std < zscore_eps` or `n_train_windows < min_train_windows_per_fold`.
   - Proves Gate 3 catches collapsed `fold_stats` dimensions and collapsed subjects in centered embeddings.
   - Proves Gate 4 catches `val`/`test`/`excluded` contamination in `fold_stats.parquet`, high-arousal contamination under `low_arousal_or_neutral_train`, and `calibration_fallback_folds` mismatch.
   - Proves Gate 5 catches tampered `subject_centroids.parquet` or `window_embeddings_centered.parquet`.
3. **`tests/test_ui_normalization.py`:**
   - Helper tests (`stat_token`, `cache_tokens_for_normalization`, Before vs. After PCA for both centered EEG and uncentered PPG modes, fold scale table rows, CLI command formatting, empty-state messages) + `streamlit.testing.v1.AppTest` render check on `08_baseline_normalization.py`.
4. **`tests/test_boundaries.py` & `tests/test_repo_hygiene.py`:**
   - AST + subprocess isolation for `src/samav/normalization/*` and `samav.cli.norm`; `.gitignore` enforcement for `data/embeddings/` and `data/normalized/`.

### 8.2 Verbatim Quality-Gate Commands (from `.github/workflows/ci.yml`)

```bash
uv lock --check
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
uv run dvc dag && uv run dvc stage list
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc
uv run samav norm verify deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc
```

Real DEAP verification (local CPU against cached `luna` & `normwear2`):
```bash
uv run samav norm run deap --modality all --skip-cloud --skip-dvc
uv run samav norm verify deap --modality all --strict-full --skip-dvc
```
