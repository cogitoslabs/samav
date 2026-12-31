---
title: "SAMAV Technical Design Spec TS-P1-S15: Cross-Dataset Teacher Validation (DENS)"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S15"
version: "1.1"
status: "Ready for Design Rework Verify"
date: 2026-12-31
fs_ref: ".specs/features/FS/FS-P1-S15.md (v0.3)"
---

# Technical Design Spec — P1-S15: Cross-Dataset Teacher Validation (DENS)

## 1. Overview & Architecture

**P1-S15** validates SAMAV's Multimodal Teacher ($L_T$) beyond DEAP on the canonicalized **DENS (`ds003751@1.0.6`)** cohort from P1-S14 (`27` retained subjects, `159` trials, `636` overlapping `30 s` windows at `128 Hz`, `32` CAR EEG channels + `1` chest `ECG` mapped to `"ppg"`, `0` EDA) via two complementary, zero-leakage tracks:

- **Track A — Native DENS Validation:** Extends `src/samav/features/` and `src/samav/baselines/` for `cardiac_source == "chest_ecg"` (`neurokit2.ecg_process`) and `0`-EDA datasets (4-column cardiac feature table) while preserving DEAP's `feature_config_hash` and 8-column cache bit-identically; auto-composes `dataset=<dataset>` and `splits=<dataset>` across `baselines`, `norm`, `teacher`, and `eval` CLIs; and adds a fail-fast `TeacherError` guard if `mode == "full_multimodal"` is requested on a `0`-EDA dataset.
- **Track B — Zero-Shot Cross-Dataset Transfer (`DEAP -> DENS`):** Adds a $100\%$ `torch`/`safetensors`/`scipy`/`sklearn`/`pandas`-free pure-NumPy checkpoint inference and transfer evaluation engine (`src/samav/eval/_safetensors_infer.py`, `src/samav/eval/transfer.py`) that evaluates frozen source DEAP `.safetensors` checkpoints (`vk` and `final`) across `("loso", "lso", "bi_disjoint")` on unlabeled-resting-centered DENS EEG and raw DENS cardiac embeddings standardized strictly with source DEAP `fold_stats.parquet` (reading zero DENS split files and zero DENS labels during scaling), ensembles source folds in `float64`, and reuses `paired_subject_bootstrap_with_candidate_ci()` and `compute_concordance_slice()`.

```text
  TRACK A (Native DENS — auto-composes dataset=dens, splits=dens; zero DEAP dependency)
  data/[synthetic/]processed/dens/
    -> samav splits generate dens
    -> samav baselines run dens   (nk.ecg_process on 30 s @ 128 Hz, 4-col CARDIAC_FEATURE_COLUMNS, 0-EDA)
    -> samav embed {eeg,ppg} dens
    -> samav norm run dens --modality all
    -> samav teacher train dens --mode all   (fails fast on --mode full_multimodal)
    -> samav eval run dens                   -> data/[synthetic/]eval/dens/multimodal/

  TRACK B (Zero-Shot DEAP -> DENS — pure-NumPy CPU, zero DENS splits/labels in scaling)
  Source: data/[synthetic/]teacher/<src>/{multimodal,eeg_only}/ (teacher_audit.json + .safetensors)
        + data/[synthetic/]normalized/<src>/{eeg,ppg}/<enc>/    (normalization_audit.json + fold_stats.parquet)
  Target: data/[synthetic/]processed/<tgt>/manifest.parquet
        + data/[synthetic/]embeddings/<tgt>/{eeg,ppg}/<enc>/    (embedding_audit.json + window/baseline Parquets)
    -> samav eval transfer --source deap --target dens
    -> data/[synthetic/]eval/transfer/deap_to_dens/
         ├── transfer_predictions.parquet  (TRANSFER_PREDICTIONS_ARROW_SCHEMA, zstd)
         ├── transfer_bootstrap_ci.parquet (TRANSFER_BOOTSTRAP_ARROW_SCHEMA, zstd)
         ├── transfer_concordance.parquet  (CONCORDANCE_ARROW_SCHEMA, zstd)
         └── transfer_audit.json           (TransferAuditReport, written last)
    -> samav eval verify-transfer --source deap --target dens
    -> Workbench Page 13 (13_cross_dataset_validation.py + transfer_helpers.py)
```

---

## 2. Decision Table (Verified Live Contracts & Spec Clarifications)

| ID | Topic | Decision | Rationale / Live-Code Provenance |
| :--- | :--- | :--- | :--- |
| **TD-1** | Target `embedding_audit.json` SHA-256 verification | Verify `embedding_audit.json` fields (`passed`, `dataset`, `modality`, `is_synthetic`, `manifest_sha256`, `window_ids_sha256`, `encoder_name`, `embedding_dim`, `encoder_config_hash`, `actual_subjects`, `actual_windows`, `actual_baselines`) and compute `target_window_embeddings_sha256` + `target_baseline_embeddings_sha256` live from target Parquet bytes, recording them in `TransferModalityParityRecord` | Live `src/samav/embeddings/base.py` (`EmbeddingAuditReport`) does **not** store `window_embeddings_sha256` or `baseline_embeddings_sha256` (those are computed live in `normalization/pipeline.py`). Computing them live and stamping them in `TransferModalityParityRecord` lets `verify_transfer()` Gate 1 catch any post-hoc tampering of target embedding Parquets. |
| **TD-2** | Self-contained `Upstream*` readers in `src/samav/eval/schemas.py` | Define `UpstreamTransferTeacherProvenance`, `UpstreamNormProvenance`, and `UpstreamEmbeddingProvenance` in `src/samav/eval/schemas.py` (`extra="ignore"`) rather than importing `samav.teacher`, `samav.normalization`, or `samav.embeddings` | Preserves `tests/test_boundaries.py` strict isolation (`samav.eval` forbids `samav.teacher`) and matches existing `UpstreamTeacherProvenance` / `UpstreamBaselineProvenance` pattern in `src/samav/eval/schemas.py`. Contract-drift tests assert required fields in both directions (see §3.2.4 & §4.1). |
| **TD-3** | Shared `compose_dataset_split_overrides()` helper | Extract `compose_dataset_split_overrides(config_dir, dataset, extra_overrides)` into `src/samav/config/loader.py` and call it from `cli/main.py` (`splits`, `baselines`), `cli/norm.py`, `cli/teacher.py`, and UI `04_classical_baselines.py`; add optional `config_dir: Path \| None = None` to `build_eval_config_overrides()` in `eval/_io.py` (using stdlib `Path.is_file()` only) | Eliminates duplicated override logic across 5 call sites while keeping `eval/_io.py` 100% Hydra-free and boundary-test-clean. Explicit `-o dataset=` / `-o splits=` always win, no duplicate keys are emitted, and DEAP invocations (no `configs/splits/deap.yaml`) stay byte-identical. |
| **TD-4** | `candidate_ci_low` / `candidate_ci_high` API in `eval/bootstrap.py` | Keep `paired_subject_bootstrap()` signature and 16-column P1-S12 output **100% unchanged**; extract internal `_run_paired_bootstrap_core()` in `src/samav/eval/bootstrap.py` and expose `paired_subject_bootstrap_with_candidate_ci()` returning `tuple[tuple[BootstrapComparisonResult, float, float], ...]` | Single deterministic API shared by `transfer.py` and `verify_transfer()` Gate 4 recomputation without risking P1-S12 regressions (covered by bit-identity regression test). |
| **TD-5** | Option 1A Rollup & Exit Policy | `samav eval run dens` and `samav eval transfer` exit `0` by default on 4-gate `report.passed == True` (`--fail-on-gate` default `False` exits `1` if `transfer_overall_passed == False`). `transfer_overall_passed = transfer_vs_chance_passed and (not transfer_require_vs_eeg_only or transfer_vs_eeg_only_passed) and (not transfer_require_concordance or transfer_concordance_passed)` | Locked in FS-P1-S15 §1.2 and consistent with P1-S13 Option 2A (`src/samav/cli/eval.py`). |
| **TD-6** | Pure-NumPy `.safetensors` reader in `eval/_safetensors_infer.py` | Implement self-contained bounded F32 `.safetensors` reader + `TeacherFusionNet` eval forward pass (`exact_erf` GELU for `trainer=="torch"`, `tanh_approx` GELU for `trainer=="mock"`) in `src/samav/eval/_safetensors_infer.py` raising `EvaluationError`, validated against a checked-in golden fixture in CPU-only CI | Cannot import `samav.teacher._safetensors_io` because `tests/test_boundaries.py` forbids `samav.eval` from importing `samav.teacher`. Live `teacher/model.py` (`LayerNorm(eps=1e-5)`, `fusion.{0,1,4,5}`) and `teacher/trainer_mock.py` (`_forward_mock`) were verified directly; checked-in golden fixture (`< 8 KB`) guarantees `exact_erf` parity runs in CI without `torch`. |
| **TD-7** | DEAP Cache & Hash Preservation | Gate new `cardiac_source`/`eda_features_present` keys in `compute_feature_config_hash()` on non-default values (`cardiac_source != "ppg" or not eda_features_present`), exclude all `transfer_*` fields from `compute_eval_config_hash()`, and define a dedicated `compute_transfer_config_hash()` for Track B | Guarantees existing on-disk `data/features/deap/` and `data/eval/deap/*` caches stay 100% bit-identical while every transfer policy change (`transfer_pred_threshold`, `transfer_modes`, `transfer_target_caveats`, etc.) invalidates Track B cache and Gate 1. |
| **TD-8** | Synthetic DENS Discordance Injection (`dens_synthetic.py`) | Update `_generate_subject_ratings()` in `src/samav/data/adapters/dens_synthetic.py` (bumping `_SYNTHETIC_SET_FORMAT` comment/version tag to `samav_synthetic_fdt_v2`) to inject deterministic minority-subject quadrant discordance; strictly isolated to synthetic DENS | Live `tests/test_dens_ingest.py` does not pin synthetic concordant counts or synthetic manifest hashes; existing local `data/synthetic/*/dens/` caches are regenerated via `samav data run dens --synthetic --force` + downstream synthetic stages. Zero effect on DEAP or real DENS (`dens.py`). On real DENS (`27` subjects, `636` windows), empirical `audit_is_concordant` comes from real human ratings (FS-P1-S15 §1.1 verified `99.6%–100%` valid replicates); if real DENS concordance legitimately fails `> +5 pp`, `transfer_concordance_passed` records `False` transparently without failing CLI/CI. |

---

## 3. Detailed Module Specifications

### 3.1 Track A — Classical Features & Baselines (`src/samav/features/`, `src/samav/baselines/`)

1. **`src/samav/features/peripheral.py`:**
   - Export constants:
     - `CARDIAC_FEATURE_COLUMNS: Final[tuple[str, ...]] = ("ppg_hr_mean", "ppg_rmssd", "ppg_sdnn", "ppg_pnn50")`
     - `EDA_FEATURE_COLUMNS: Final[tuple[str, ...]] = ("eda_scl_mean", "eda_scl_std", "eda_scr_peaks_n", "eda_scr_amplitude_mean")`
     - `PERIPHERAL_FEATURE_COLUMNS: Final[tuple[str, ...]] = (*CARDIAC_FEATURE_COLUMNS, *EDA_FEATURE_COLUMNS)`
   - Add `_extract_ecg_features(ecg_window: NDArray[np.float64], sample_rate_hz: int) -> tuple[float, float, float, float]`:
     - Canonical DENS windows (`configs/dataset/dens.yaml`) are **`30 s`** (`window_sec=30, step_sec=10, trial_sec=60` $\rightarrow$ `4` overlapping `30 s` windows per `60 s` trial, `3,840` samples at `sample_rate_hz=128`).
     - Physiological minimum-length guard: `min_samples = max(16, 2 * sample_rate_hz)` (`>= 2.0 s`, i.e., `256` samples at `128 Hz`, ensuring sufficient duration for `>= 2` R-peaks). If `ndim != 1 or size < min_samples or not np.all(np.isfinite(...))` or `np.std(...) <= 1e-12`, return 4 `NaN`s.
     - Calls `nk.ecg_process(np.ascontiguousarray(ecg_window, dtype=np.float64), sampling_rate=sample_rate_hz)`.
     - Extracts `hr_mean` from `ecg_df["ECG_Rate"]` via `_safe_nan_mean`, peaks from `ecg_info.get("ECG_R_Peaks")`, and `(rmssd, sdnn, pnn50)` via `nk.hrv_time(peaks, sampling_rate=sample_rate_hz, show=False)` if `peaks is not None and len(peaks) >= 2`. Catches `_NK_RECOVERABLE_ERRORS`.
   - **NaN-Handling Policy:** Noisy or `< 2`-beat windows emit `NaN` cleanly in the 4-column cardiac table and increment `peripheral_nan_window_count`. In `src/samav/baselines/trainer.py`, `SimpleImputer(strategy="median", keep_empty_features=True)` imputes fold-local training medians strictly inside each fold (zero test leakage). P1-S10 normalization operates strictly on frozen FM embeddings (`data/embeddings/`) and never reads classical tabular features (`data/features/`). **Build-time spike:** verify `nk.ecg_process` NaN rate (`< 5%`) on synthetic and real-shaped `30 s @ 128 Hz` DENS ECG windows (`dens_synthetic._synthesize_recording` and, when present locally, `data/processed/dens/signals/s01.npz`).
   - Update `extract_peripheral_window`:
     ```python
     def extract_peripheral_window(
         ppg_window: NDArray[np.float64],
         eda_window: NDArray[np.float64] | None,
         sample_rate_hz: int,
         *,
         cardiac_source: Literal["ppg", "chest_ecg"] = "ppg",
     ) -> tuple[NDArray[np.float64], bool]:
     ```
     - Dispatches `_extract_ecg_features` when `cardiac_source == "chest_ecg"`, else `_extract_ppg_features`.
     - When `eda_window is None`, emits a 4-element `float64` array (`[*cardiac_vals]`); otherwise emits the 8-element array (`[*cardiac_vals, *eda_vals]`).
     - Replaces non-finite entries with `NaN` and returns `(combined, bool(np.any(np.isnan(combined))))`.

2. **`src/samav/features/schemas.py`:**
   - Extend `FeatureCacheMetadata` with backward-compatible defaults:
     - `cardiac_source: Literal["ppg", "chest_ecg"] = "ppg"`
     - `eda_features_present: bool = True`

3. **`src/samav/features/cache.py`:**
   - Update `compute_feature_config_hash(cfg: BaselinesConfig, sample_rate_hz: int, *, cardiac_source: Literal["ppg", "chest_ecg"] = "ppg", eda_features_present: bool = True) -> str`:
     - Adds `"cardiac_source"` and `"eda_features_present"` to the JSON payload **only** when `cardiac_source != "ppg" or not eda_features_present`, preserving DEAP's exact SHA-256 hash.
   - Update `_extract_all_windows()`, `_try_load_cached_bundle()`, and `extract_or_load_classical_features()`:
     - Accept `cardiac_source: Literal["ppg", "chest_ecg"] = "ppg"` and `eda_features_present: bool = True`.
     - Allow `len(ppg_indices) == 1` and `len(eda_indices) == (1 if eda_features_present else 0)` uniformly across all `.npz` archives.
     - Expected peripheral columns = `PERIPHERAL_FEATURE_COLUMNS` if `eda_features_present` else `CARDIAC_FEATURE_COLUMNS`.
     - Validate `meta.cardiac_source == cardiac_source`, `meta.eda_features_present == eda_features_present`, and `meta.peripheral_feature_columns == expected_periph_cols` on cache hit.

4. **`src/samav/baselines/pipeline.py`:**
   - Derive `cardiac_source = dataset_cfg.cardiac_source` and `eda_features_present = any(ch.modality == "eda" for ch in dataset_cfg.channels)` and pass both to `extract_or_load_classical_features()`.

5. **`src/samav/data/adapters/dens_synthetic.py` (see TD-8):**
   - Bump `_SYNTHETIC_SET_FORMAT` to `"samav_synthetic_fdt_v2"` (backward-compatible reader in `dens.py` accepts `samav_synthetic_fdt_v1` and `v2`).
   - Update `_generate_subject_ratings()` to inject deterministic minority-subject quadrant discordance without breaking balanced 4-quadrant split classes:
     - When `(subj_idx % 4) == 3`, flip both axes across `5.0` (`base_v = 10.0 - base_v`, `base_a = 10.0 - base_a`) — an antipodal quadrant-preserving bijection keeping 3/4 subjects concordant and 1/4 subjects discordant while preserving balanced `valence`/`arousal` classes across all `bi_disjoint` folds.
     - Verified in unit tests across `--subjects 4` and `--subjects 8` for `loso`, `lso`, and `bi_disjoint` across `("valence", "arousal", "stress")`: both `audit_is_concordant == True` and `False` subsets retain both binary classes `{0, 1}`, and `splits` `require_both_classes=True` passes cleanly.

6. **CLI Dataset/Splits Auto-Composition & 0-EDA Guard (see TD-3):**
   - Add `compose_dataset_split_overrides(config_dir: Path, dataset: str, extra_overrides: Sequence[str] = ()) -> tuple[str, ...]` to `src/samav/config/loader.py`:
     - Inspects normalized keys (`ov.lstrip("+~ ").split("=", 1)[0].strip()`): prepends `f"dataset={dataset}"` only if `"dataset"` is absent and `(config_dir / "dataset" / f"{dataset}.yaml").is_file()`; prepends `f"splits={dataset}"` only if `"splits"` is absent and `(config_dir / "splits" / f"{dataset}.yaml").is_file()`.
     - Idempotent, emits zero duplicate keys, leaves explicit user overrides in winning position, and leaves DEAP (where `configs/splits/deap.yaml` does not exist) byte-identical.
   - Use it in `cli/main.py` (`splits generate/verify`, `baselines run/verify`), `cli/norm.py` (`_load_target_config`), `cli/teacher.py` (`_load_teacher_config`), and `ui/pages/04_classical_baselines.py`.
   - Update `build_eval_config_overrides()` in `src/samav/eval/_io.py` to accept optional `config_dir: Path | None = None`: uses stdlib `Path.is_file()` only (zero Hydra/OmegaConf import, boundary-test-clean) to prepend `f"splits={dataset}"` when `(config_dir / "splits" / f"{dataset}.yaml").is_file()` and no `splits=` override is present. Pass `config_dir=resolved_dir` from `cli/eval.py` and `10_gate1_evaluation.py`.
   - In `src/samav/cli/teacher.py` (`_load_teacher_config`) **and** `src/samav/teacher/pipeline.py` (`plan_teacher_dry_run` / `run_teacher_pipeline`): fail fast with `TeacherError` if `"eda"` is in `teacher_cfg.modalities` and `not any(ch.modality == "eda" for ch in dataset_cfg.channels)`.

---

### 3.2 Configuration & Schemas (`src/samav/config/schema.py`, `configs/eval/transfer.yaml`, `src/samav/eval/schemas.py`)

1. **`src/samav/config/schema.py`:**
   - Extend `EvalModelName`:
     ```python
     EvalModelName = Literal[
         "multimodal_teacher",
         "full_multimodal_teacher",
         "eeg_only_teacher",
         "multimodal_classical",
         "eeg_classical",
         "peripheral_classical",
         "chance_baseline",
     ]
     ```
   - Add `TransferMode = Literal["multimodal", "eeg_only"]` and `TransferModesChoice = Literal["all", "multimodal", "eeg_only"]`.
   - Add 11 bounded defaulted `transfer_*` fields to `EvalConfig` (all floats `allow_inf_nan=False`; live-measured flattened `SamavConfig` param count is `301 + 11 = 312 <= 384 = MAX_RUN_PARAMS`, leaving `72` params of headroom, verified by unit test):
     ```python
     transfer_subdir: str = "eval/transfer"
     synthetic_transfer_subdir: str = "synthetic/eval/transfer"
     transfer_modes: Annotated[
         tuple[TransferMode, ...],
         BeforeValidator(_strict_sequence_to_tuple),
     ] = ("multimodal", "eeg_only")
     transfer_pred_threshold: float = Field(default=0.5, gt=0.0, lt=1.0, allow_inf_nan=False)
     transfer_require_vs_eeg_only: bool = False
     transfer_require_concordance: bool = False
     transfer_target_caveats: Annotated[
         tuple[str, ...],
         BeforeValidator(_strict_sequence_to_tuple),
     ] = (
         "no_eda_channel",
         "cardiac_chest_ecg_to_ppg_slot",
         "upstream_fdt_truncation_recovered_27_of_34_subjects",
     )
     transfer_max_checkpoint_bytes: int = Field(default=67_108_864, ge=1024)
     transfer_max_windows: int = Field(default=100_000, ge=2)
     transfer_max_subjects: int = Field(default=1_000, ge=2)
     transfer_max_source_folds: int = Field(default=64, ge=1, le=256)
     ```
   - Validate in `EvalConfig._validate_invariants()`:
     - `transfer_subdir` and `synthetic_transfer_subdir` pass `_validate_safe_rel_posix_path()` and differ.
     - `transfer_modes` is non-empty with unique entries.
     - Each caveat in `transfer_target_caveats` matches `SAFE_IDENTIFIER_PATTERN`, unique, `len <= 16`.

2. **`configs/eval/transfer.yaml`:**
   ```yaml
   defaults:
     - /eval/default@_here_
     - _self_

   transfer_subdir: eval/transfer
   synthetic_transfer_subdir: synthetic/eval/transfer
   transfer_modes: [multimodal, eeg_only]
   transfer_pred_threshold: 0.5
   transfer_require_vs_eeg_only: false
   transfer_require_concordance: false
   transfer_target_caveats:
     - no_eda_channel
     - cardiac_chest_ecg_to_ppg_slot
     - upstream_fdt_truncation_recovered_27_of_34_subjects
   transfer_max_checkpoint_bytes: 67108864
   transfer_max_windows: 100000
   transfer_max_subjects: 1000
   transfer_max_source_folds: 64
   ```

3. **`src/samav/eval/verifier.py`:**
   - Update `compute_eval_config_hash(eval_cfg: EvalConfig) -> str` to exclude keys starting with `"transfer_"` (`{k: v for k, v in eval_cfg.model_dump(mode="json").items() if not k.startswith("transfer_")}`), preserving existing `data/eval/deap/*` hashes bit-identically.

4. **`src/samav/eval/schemas.py`:**
   - Constants:
     - `TRANSFER_PREDICTIONS_FILENAME: Final[str] = "transfer_predictions.parquet"`
     - `TRANSFER_BOOTSTRAP_FILENAME: Final[str] = "transfer_bootstrap_ci.parquet"`
     - `TRANSFER_CONCORDANCE_FILENAME: Final[str] = "transfer_concordance.parquet"`
     - `TRANSFER_AUDIT_FILENAME: Final[str] = "transfer_audit.json"`
     - `TRANSFER_EXPECTED_FILES: Final[frozenset[str]] = frozenset({TRANSFER_PREDICTIONS_FILENAME, TRANSFER_BOOTSTRAP_FILENAME, TRANSFER_CONCORDANCE_FILENAME, TRANSFER_AUDIT_FILENAME})`
     - `transfer_lock_path(transfer_dir: Path, source_dataset: str, target_dataset: str) -> Path` returning `transfer_dir.parent / f".{source_dataset}_to_{target_dataset}.transfer.lock"`.
   - Self-contained upstream readers (`strict=True, extra="ignore", frozen=True`), verified field-for-field against live source models:
     - `UpstreamTransferModalityProvenance` (matches live `ModalityInputProvenance` in `src/samav/teacher/schemas.py` L74–85; `fold_calibration_subset` is intentionally unused because Track B applies pre-computed frozen source `fold_stats.parquet` and never calibrates on target DENS labels): `modality`, `encoder_name`, `embedding_dim`, `encoder_config_hash`, `input_parquet_sha256`, `fold_stats_sha256`, `norm_audit_config_hash`, `apply_subject_baseline_centering`, `apply_fold_local_zscore`.
     - `UpstreamTransferFoldRecord` (matches live `FoldTrainingRecord` in `src/samav/teacher/schemas.py` L91–109): `protocol`, `fold_id`, `vk_checkpoint_rel_path`, `vk_checkpoint_sha256`, `final_checkpoint_rel_path`, `final_checkpoint_sha256`.
     - `UpstreamTransferTeacherProvenance` (matches live `TeacherAuditReport` in `src/samav/teacher/schemas.py` L149–188): `dataset`, `mode`, `model_name`, `trainer`, `modalities`, `modality_provenance`, `latent_dim`, `proj_dim`, `param_count`, `is_synthetic`, `manifest_sha256`, `fold_records`, `passed`.
     - `UpstreamNormProvenance` (matches live `NormalizationAuditReport` in `src/samav/normalization/schemas.py` L118–145): `dataset`, `modality`, `encoder_name`, `is_synthetic`, `config_hash`, `encoder_config_hash`, `embedding_dim`, `apply_subject_baseline_centering`, `apply_fold_local_zscore`, `passed`.
     - `UpstreamEmbeddingProvenance` (matches live `EmbeddingAuditReport` in `src/samav/embeddings/base.py` L166–215): `dataset`, `modality`, `is_synthetic`, `encoder_name`, `encoder_config_hash`, `manifest_sha256`, `window_ids_sha256`, `embedding_dim`, `actual_subjects`, `actual_windows`, `actual_baselines`, `passed`.
   - Persisted & runtime models (`strict=True, extra="forbid", frozen=True, validate_default=True`):
     - `TransferModalityParityRecord`: `modality`, `encoder_name`, `embedding_dim`, `encoder_config_hash`, `apply_subject_baseline_centering`, `apply_fold_local_zscore`, `source_fold_stats_sha256`, `source_norm_audit_sha256`, `target_embedding_audit_sha256`, `target_window_embeddings_sha256`, `target_baseline_embeddings_sha256: str | None`.
     - `TransferPredictionRow`: `source_protocol`, `model_name`, `checkpoint_type`, `target`, `window_id`, `subject_id`, `n_source_folds`, `y_true`, `y_prob`, `y_pred`.
     - `TransferBootstrapResult`: `source_protocol`, `checkpoint_type`, `candidate_model`, `reference_model`, `target`, `metric`, `n_subjects`, `n_windows`, `candidate_score`, `candidate_ci_low`, `candidate_ci_high`, `reference_score`, `delta_obs`, `ci_low`, `ci_high`, `p_value_one_sided`, `valid_replicates`, `passed`. (Validates `candidate_ci_low <= candidate_ci_high + 1e-12` and `ci_low <= ci_high + 1e-12`.)
     - `TransferGateSummary`: `vs_chance_checks_passed`, `vs_chance_checks_total`, `vs_eeg_only_checks_passed`, `vs_eeg_only_checks_total`, `concordance_checks_passed`, `concordance_checks_total`, `failed_vs_chance_slices`, `failed_vs_eeg_only_slices`, `failed_concordance_slices`, `min_vs_chance_ci_low`, `min_vs_eeg_only_ci_low`, `min_concordance_delta`.
     - `TransferAuditReport`: exact fields from FS-P1-S15 FR-3 (`source_dataset`, `target_dataset`, `evaluated_modes`, `trainer`, `modality_parity`, `is_synthetic`, `target_n_subjects`, `target_n_windows`, `target_dataset_caveats`, `n_bootstrap`, `ci_level`, `primary_metric`, `bootstrap_gating_targets`, `gating_checkpoints`, `concordance_enabled`, `concordance_metric`, `concordance_min_delta`, `concordance_gating_targets`, `concordance_aggregation`, `concordance_require_ci_low_positive`, `transfer_pred_threshold`, `transfer_require_vs_eeg_only`, `transfer_require_concordance`, `seed`, `generated_at_utc`, `git_sha`, `config_hash`, `transfer_config_hash`, `source_manifest_sha256`, `target_manifest_sha256`, `source_teacher_audit_sha256_by_mode`, `target_embedding_audit_sha256_by_modality`, `predictions_parquet_sha256`, `bootstrap_parquet_sha256`, `concordance_parquet_sha256`, `predictions_row_count`, `bootstrap_row_count`, `concordance_row_count`, `gate_summary`, `transfer_vs_chance_passed`, `transfer_vs_eeg_only_passed`, `transfer_concordance_passed`, `transfer_overall_passed`, `cache_hit`, `elapsed_sec`, `dvc_status`, `mlflow_run_id`, `passed`, `errors`, `warnings`).
     - `TransferDryRunPlan`: side-effect-free pre-flight plan (datasets, `evaluated_modes`, `trainer`, `modality_parity`, `is_synthetic`, `target_n_subjects`, `target_n_windows`, `source_folds_by_protocol`, `n_bootstrap`, `expected_prediction_rows`, `expected_bootstrap_rows`, `expected_concordance_rows`, resolved paths, `warnings`).
     - `TransferVerificationResult`: `source_dataset`, `target_dataset`, `is_synthetic`, `transfer_dir`, `passed`, `predictions_row_count`, `bootstrap_row_count`, `concordance_row_count`, `transfer_overall_passed: bool | None`, `dvc_status`, `audit_report: TransferAuditReport | None`, `errors`, `warnings`.

---

### 3.3 Pure-NumPy Checkpoint Inference (`src/samav/eval/_safetensors_infer.py`)

Zero `torch`, `safetensors`, `scipy`, `sklearn`, `pandas`, or `samav.teacher` imports. All errors raise `EvaluationError`.

- **Live Architecture Verification:** Confirmed against `src/samav/teacher/model.py` (`TeacherFusionNet`: `nn.LayerNorm(proj_dim)` & `nn.LayerNorm(latent_dim)` use PyTorch default `eps=1e-5`; `fusion` `nn.Sequential` indices are `0=Linear, 1=LayerNorm, 2=GELU, 3=Dropout, 4=Linear, 5=LayerNorm`; `Dropout` is identity in `.eval()`) and `src/samav/teacher/trainer_mock.py` (`_forward_mock` uses `_layer_norm_f32(..., eps=1e-5)` and `_gelu_f32` `tanh` approximation).
- `expected_teacher_tensor_shapes(modalities, modality_dims, *, proj_dim, latent_dim) -> dict[str, tuple[int, ...]]`:
  - Matches `TeacherFusionNet` state_dict keys (`projectors.<m>.{0,1}.{weight,bias}`, `fusion.{0,1,4,5}.{weight,bias}`, `head_valence.{weight,bias}`, `head_arousal.{weight,bias}`).
- `read_verified_f32_safetensors(path: Path, *, expected_sha256: str, max_bytes: int, expected_shapes: Mapping[str, tuple[int, ...]]) -> dict[str, NDArray[np.float32]]`:
  - `max_bytes` is passed from `eval_cfg.transfer_max_checkpoint_bytes` (zero hardcoded limits).
  - Rejects symlinks (file and parents), missing files, `< 9` bytes, `> max_bytes`, legacy pickle (`0x80`) or ZIP (`PK`) magic bytes.
  - Reads bytes once, verifies `hashlib.sha256(raw).hexdigest() == expected_sha256`.
  - Parses 8-byte little-endian `uint64` header length (`1 <= header_len <= 1_048_576`, `8 + header_len <= len(raw)`), validates UTF-8 JSON object, checks `dtype == "F32"`, non-bool int shapes, contiguous non-overlapping `data_offsets` covering exact `data_region_bytes`, exact key & shape match against `expected_shapes`, and finite `float32` values (rejecting `NaN`/`Inf`).
- `forward_teacher_numpy(inputs: Mapping[Modality, NDArray[np.float32]], state: Mapping[str, NDArray[np.float32]], *, modalities: tuple[Modality, ...], gelu_mode: Literal["exact_erf", "tanh_approx"]) -> tuple[NDArray[np.float64], NDArray[np.float64]]`:
  - `LayerNorm(eps=1e-5)` in `float64 -> float32`.
  - `gelu_mode == "exact_erf"` (`trainer == "torch"`): `0.5 * x * (1 + erf(x / sqrt(2)))` via `math.erf` on `float64` -> `float32`.
  - `gelu_mode == "tanh_approx"` (`trainer == "mock"`): `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` matching `trainer_mock._gelu_f32`.
  - Returns `(logit_valence_f64, logit_arousal_f64)` (`1D float64`); caller computes `p_val = sigmoid_f64(logit_v)`, `p_aro = sigmoid_f64(logit_a)`, `p_stress = np.clip((1.0 - p_val) * p_aro, 0.0, 1.0)`.
- **Unconditional CPU CI Parity (`D-4`, build-time spike):** Check in a tiny deterministic golden fixture (`tests/fixtures/teacher_torch_golden.safetensors` + `tests/fixtures/teacher_torch_golden_expected.json`, `< 8 KB`, generated once via PyTorch `TeacherFusionNet.eval()` during build; if `torch` is absent in the build environment, generate via verified `math.erf` reference and note provenance) so `exact_erf` `< 1e-6` parity runs unconditionally in CPU-only CI without `torch`, alongside live `trainer_mock._forward_mock()` parity and conditional live `TeacherFusionNet.eval()` parity when `torch` is installed.

---

### 3.4 Zero-Shot Transfer Orchestrator & 4-Gate Verifier (`src/samav/eval/transfer.py`)

1. **Arrow Schemas (non-nullable `zstd`) & `compute_transfer_config_hash()`:**
   - `TRANSFER_PREDICTIONS_ARROW_SCHEMA`: `source_protocol (string)`, `model_name (string)`, `checkpoint_type (string)`, `target (string)`, `window_id (int64)`, `subject_id (string)`, `n_source_folds (int64)`, `y_true (int64)`, `y_prob (float64)`, `y_pred (int64)`. Canonical sort: `(source_protocol, model_name, checkpoint_type, target, window_id)`.
   - `TRANSFER_BOOTSTRAP_ARROW_SCHEMA`: `source_protocol (string)`, `checkpoint_type (string)`, `candidate_model (string)`, `reference_model (string)`, `target (string)`, `metric (string)`, `n_subjects (int64)`, `n_windows (int64)`, `candidate_score (float64)`, `candidate_ci_low (float64)`, `candidate_ci_high (float64)`, `reference_score (float64)`, `delta_obs (float64)`, `ci_low (float64)`, `ci_high (float64)`, `p_value_one_sided (float64)`, `valid_replicates (int64)`, `passed (bool)`. Canonical sort: `(source_protocol, checkpoint_type, candidate_model, reference_model, target, metric)`.
   - `transfer_concordance.parquet`: reuses `CONCORDANCE_ARROW_SCHEMA` (`protocol = source_protocol`), sorted by `(protocol, model_name, checkpoint_type, target, metric)`.
   - **`compute_transfer_config_hash()`:** Deterministic SHA-256 over canonical JSON (`sort_keys=True, separators=(",", ":")`) containing:
     - All `transfer_*` fields from `eval_cfg` (`transfer_modes`, `transfer_pred_threshold`, `transfer_require_vs_eeg_only`, `transfer_require_concordance`, `transfer_target_caveats`, `transfer_max_*`).
     - All non-`transfer_*` bootstrap & concordance policy fields from `eval_cfg` (`n_bootstrap`, `ci_level`, `min_valid_replicate_ratio`, `primary_metric`, `reported_metrics`, `bootstrap_gating_targets`, `gating_checkpoints`, `concordance_enabled`, `concordance_min_delta`, `concordance_metric`, `concordance_reported_metrics`, `concordance_gating_targets`, `concordance_aggregation`, `concordance_require_ci_low_positive`, `metric_verify_atol`).
     - Runtime transfer scope: `seed`, `source_dataset`, `target_dataset`, `evaluated_modes`, `trainer`, and `source_folds_by_protocol` (`dict[SplitProtocol, list[int]]`).

2. **Path Containment, Bounds & Upstream Validation (`load_transfer_inputs()`):**
   - `TransferPipelineRequest` accepts optional `source_data_dir: Path | None = None` and `target_data_dir: Path | None = None` (both defaulting to `data_dir` / `config.paths.data_dir`) so hermetic CI runs can read synthetic DEAP from `data/` and synthetic DENS from `${SMOKE_TMP_DIR}` without duplicating DEAP artifacts.
   - Validates `source_dataset != target_dataset`, both match `SAFE_IDENTIFIER_PATTERN`, zero symlinks across source/target directories and files.
   - Enforces config-driven bounds: `target_n_windows <= eval_cfg.transfer_max_windows`, `target_n_subjects <= eval_cfg.transfer_max_subjects`, `len(fold_ids) <= eval_cfg.transfer_max_source_folds` per protocol, and checkpoint size `<= eval_cfg.transfer_max_checkpoint_bytes`.
   - Loads source `teacher_audit.json` for each mode in `evaluated_modes`. Enforces `passed == True`, `dataset == source_dataset`, `is_synthetic == synthetic`, uniform `trainer` across modes (matching optional `expected_trainer`), identical shared-modality `modality_provenance` across modes, and safe relative checkpoint paths (`_validate_safe_rel_posix_path` + `resolved.is_relative_to(source_teacher_dir.resolve())`).
   - Resolves active `(modality, encoder_name)` directly from `source_teacher_audit.modality_provenance` (verifying optional `--eeg-encoder` / `--ppg-encoder` CLI assertions if supplied).
   - For each active modality `m`:
     - Loads source `normalization_audit.json` + `fold_stats.parquet` under `source_data_dir/[synthetic/]normalized/<source>/<m>/<enc>/`; verifies `norm_audit.passed == True`, `norm_audit.config_hash == source_prov.norm_audit_config_hash`, live `fold_stats_sha256 == source_prov.fold_stats_sha256`, and finite `mean_0..D-1` / strictly positive `std_0..D-1` for every `(source_protocol, fold_id)`.
     - Loads target `manifest.parquet` (`EVAL_MANIFEST_COLUMNS` only; never `audit_*`) and target `embedding_audit.json` + `window_embeddings.parquet` (plus `baseline_embeddings.parquet` iff `source_prov.apply_subject_baseline_centering == True`) under `target_data_dir/[synthetic/]embeddings/<target>/<m>/<enc>/`.
     - Verifies exact parity: `target_emb_audit.passed == True`, `dataset == target_dataset`, `is_synthetic == synthetic`, `manifest_sha256 == live_target_manifest_sha256`, `window_ids_sha256 == live_target_window_ids_sha256`, `encoder_name == source_prov.encoder_name`, `embedding_dim == source_prov.embedding_dim`, `encoder_config_hash == source_prov.encoder_config_hash`.
   - **Zero-Leakage Guarantee:** Never constructs, opens, or stats `target_data_dir/[synthetic/]splits/<target>/` or `target_data_dir/[synthetic/]normalized/<target>/`. Source DEAP `fold_calibration_subset` never touches target DENS data or labels.

3. **Zero-Shot Scaling, Memory-Bounded Ensembling, Bootstrap, Concordance & Deterministic Rollup:**
   - Unlabeled target centering: for each active modality `m` where `source_prov.apply_subject_baseline_centering == True`, computes per-subject centroid `mean(baseline_embeddings[subject_id], axis=0)` in `float64 -> float32` and subtracts `window_embeddings - subject_centroid` in `float64 -> float32`. For uncentered modalities (`ppg`), uses raw `float32` target `window_embeddings`.
   - Memory-bounded source-fold ensembling: for each `(source_protocol, mode, checkpoint_type)`, allocates only `(3, N_win)` `float64` probability accumulators (`~2.4 MB` at `100,000` windows), streams one source fold checkpoint at a time (`read_verified_f32_safetensors()` $\rightarrow$ `forward_teacher_numpy()`), accumulates `(p_val, p_aro, p_stress)`, divides by `n_source_folds = K`, and thresholds `y_pred = (y_prob >= eval_cfg.transfer_pred_threshold).astype(np.int64)`.
   - Bootstrap via `paired_subject_bootstrap_with_candidate_ci()` (`src/samav/eval/bootstrap.py`, `TD-4`):
     - Builds deterministic per-`source_protocol` subject weight matrix `W (B, N_subj)` once (`seed = cfg.seed`, `fold_ids = np.zeros(N_win, dtype=np.int64)`).
     - `chance_baseline` reference arrays (`D-9`): `ref_y_prob = np.full(N_win, 0.5, dtype=np.float64)` and `ref_y_pred = np.zeros(N_win, dtype=np.int64)` (constant all-negative predictor: exact `AUROC = 0.50`, exact `balanced_accuracy = 0.50`, deterministic negative-class `macro_f1`; primary gating metric is `auroc`).
     - Emits `(multimodal_teacher vs. eeg_only_teacher)` when `evaluated_modes == ("multimodal", "eeg_only")` (`54` rows) plus `(each evaluated teacher vs. chance_baseline)` (`54` rows per mode).
   - Concordance: reuses `load_concordance_manifest()` and `compute_concordance_slice()` (`src/samav/eval/concordance.py`).
   - **Exact Expected Row Counts & Deterministic Rollup Rule (`D-2`):**
     - `primary_candidate_model`: `"multimodal_teacher"` if `"multimodal"` in `evaluated_modes`, else `"eeg_only_teacher"`.
     - Dual-mode (`evaluated_modes == ("multimodal", "eeg_only")`): `36 * N_win` prediction rows, `162` bootstrap rows, `72` concordance rows (`0` if `not concordance_enabled`).
     - Single-mode (`("multimodal",)` or `("eeg_only",)`): `18 * N_win` prediction rows, `54` bootstrap rows, `36` concordance rows (`0` if `not concordance_enabled`).
     - `transfer_vs_chance_passed`: `True` iff all `12` (`3 protocols x 2 gating_checkpoints x 2 bootstrap_gating_targets`) primary-metric rows for `(primary_candidate_model vs. chance_baseline)` have `ci_low > 0.0`.
     - `transfer_vs_eeg_only_passed`: when `evaluated_modes == ("multimodal", "eeg_only")`, `True` iff all `12` primary-metric rows for `(multimodal_teacher vs. eeg_only_teacher)` have `ci_low > 0.0`; when single-mode (`len(evaluated_modes) == 1`), `False` with `vs_eeg_only_checks_passed = 0, vs_eeg_only_checks_total = 0`.
     - `transfer_concordance_passed`: `True` when `not concordance_enabled`; otherwise `True` iff all `6` (`target_mean`) or `12` (`per_slice`) gating concordance checks on `primary_candidate_model` pass `> concordance_min_delta` (and `ci_low > 0.0` if `concordance_require_ci_low_positive`).
     - `transfer_overall_passed = transfer_vs_chance_passed and (not eval_cfg.transfer_require_vs_eeg_only or transfer_vs_eeg_only_passed) and (not eval_cfg.transfer_require_concordance or transfer_concordance_passed)`.

4. **Concurrency, Atomic Staging/Rollback & Cache Hit:**
   - Acquires sibling lock `transfer_lock_path(transfer_dir, source, target)` via `pipeline_lock(..., warnings=warnings)`.
   - Cache hit: if `not force`, runs `verify_transfer()` in read-only mode; if `passed` and `transfer_config_hash`, `source_teacher_audit_sha256_by_mode`, `target_manifest_sha256`, `target_embedding_audit_sha256_by_modality`, and `evaluated_modes` all match, returns `report.model_copy(update={"cache_hit": True})`.
   - Staging & verification before promotion: writes all 3 Parquets + candidate `TransferAuditReport` to `.staging.<uuid>/`, runs `evaluate_transfer_dir(candidate_report, artifact_paths)` across all 4 gates, backs up existing `transfer_dir` to `.backup.<uuid>/`, promotes staged files with `transfer_audit.json` written/swapped **last** as commit marker, rolls back on any `OSError`, and cleans staging/backup in `finally:`.
   - MLflow logging (skipped when `skip_cloud` or `synthetic`): logs run `transfer-<source>-to-<target>` to `eval_cfg.mlflow_experiment_name` with tags (`story="P1-S15"`, `source_dataset`, `target_dataset`, `trainer`, `synthetic`, `transfer_overall`), compact `<= 64`-char metrics (`xds.*`, `xb.*`, `xc.*`), and `transfer_audit.json` artifact.

5. **4-Gate `verify_transfer()`:**
   - **Gate 1:** Orphan-free `transfer_dir` (`TRANSFER_EXPECTED_FILES`), non-symlink bounded files, `TransferAuditReport` schema + `passed == True`, SHA-256 parity of all 3 Parquets + upstream source/target audits & target embedding Parquets, `transfer_config_hash` parity.
   - **Gate 2:** Exact Arrow schemas, zero nulls, canonical sort order, exact expected key sets & row counts for the configured `evaluated_modes` (single-mode `54/36` or dual-mode `162/72`), and target `manifest.parquet` `(window_id, subject_id, y_true)` alignment.
   - **Gate 3:** Valid probabilities `[0, 1]`, thresholded `y_pred == (y_prob >= threshold)` consistency, `ci_low <= ci_high`, `candidate_ci_low <= candidate_ci_high`, `valid_replicates` bounds, and tampered `passed` flag detection.
   - **Gate 4:** Deterministic seeded recomputation of `transfer_bootstrap_ci.parquet` (via `paired_subject_bootstrap_with_candidate_ci()`) and `transfer_concordance.parquet` from `transfer_predictions.parquet` + target `manifest.parquet` (`atol = eval_cfg.metric_verify_atol = 1e-9`) and rollup verdict parity.

---

### 3.5 CLI, UI, DVC & CI Integration

1. **`src/samav/cli/eval.py`:**
   - Add `transfer` command (`--source`, `--target`, `--modes all|multimodal|eeg_only`, `--expected-trainer torch|mock`, `--eeg-encoder`, `--ppg-encoder`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--fail-on-gate`, `--skip-cloud`, `--skip-dvc`, `--data-dir`, `--source-data-dir`, `--target-data-dir`, `--transfer-dir`, `--config-dir`, `-o/--override`, `--format text|json`).
   - Add `verify-transfer` command (`--source`, `--target`, `--modes`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--source-data-dir`, `--target-data-dir`, `--transfer-dir`, `--config-dir`, `-o/--override`, `--format text|json`).
   - Preset & override semantics (`D-14`): loads `eval=transfer` by default unless `-o eval=...` is passed; composes `dataset=<target>` and `splits=<target>` when present; if `-o eval=fast_ci` is passed, `transfer_*` fields fall back cleanly to `EvalConfig` defaults; if `-o eval=full_multimodal` (or `eval.candidate_mode=full_multimodal`) is explicitly passed on a `0`-EDA target dataset, fails fast with `EvaluationError`. Never emits fabricated reports on `--dry-run` (returns `TransferDryRunPlan`).

2. **Workbench UI (`src/samav/ui/transfer_helpers.py`, `src/samav/ui/pages/13_cross_dataset_validation.py`, `04_classical_baselines.py`, `10_gate1_evaluation.py`, `app.py`):**
   - `transfer_helpers.py`: pure `StatToken`-cached loader (`load_transfer_artifacts` returning `("missing" | "error" | "ok", report, boot_rows, conc_rows, err_msg)` with strict symlink/size/SHA-256/schema/context parity checks), `cache_tokens_for_transfer()`, `format_transfer_cli_command()`, `build_transfer_forest_figure()`, `build_transfer_concordance_figure()`. Zero `cli`/`hydra`/`boto3`/`mlflow`/`torch`/`safetensors` imports.
   - `13_cross_dataset_validation.py` (`D-12`): namespaced `xds_*` session-state keys; clears `xds_last_error` and `xds_last_banner` on context switch `(xds_synthetic, xds_modes)` without resetting unrelated toggles (`xds_n_bootstrap`, `xds_force`, `xds_skip_cloud`); displays DENS `target_dataset_caveats` banner; renders Track A (Native DENS via `load_eval_artifacts`) and Track B (Zero-Shot `DEAP -> DENS` via `load_transfer_artifacts`) independently (`st.info` only when absent; `st.error` on corrupt/symlinked artifacts). The 1-click pure-CPU `run_transfer_pipeline()` trigger runs in-process (no subprocess spawn), bounded by `transfer_max_*` and `n_bootstrap <= 50_000`, uses the same sibling `pipeline_lock`, and catches lock-contention `SamavError` to render an `st.warning` busy banner without crashing.
   - `04_classical_baselines.py`: add `"dens"` to dataset selector and compose `dataset=<ds>` + `splits=<ds>` when loading config.
   - `10_gate1_evaluation.py`: add `"dens"` to dataset selector; restrict `candidate_mode` options to `["multimodal"]` on `0`-EDA datasets (resetting `eval_candidate_mode` to `"multimodal"` if previously `"full_multimodal"`).
   - `app.py`: mention **13 Cross-Dataset Validation** in the landing info box.

3. **`dvc.yaml` (`D-11`) & `.github/workflows/ci.yml` (`D-13`):**
   - Add 11 disjoint DVC stages (all with `--skip-cloud --skip-dvc`, acyclic DAG, `outs:` covered by `.gitignore`):
     - Track A (Native DENS, zero DEAP dependency): `splits_dens` (`outs: [data/splits/dens]`), `features_dens` (`outs: [data/features/dens]`), `baselines_dens` (`outs: [data/baselines/dens]`), `embed_dens_eeg_luna` (`outs: [data/embeddings/dens/eeg/luna]`), `embed_dens_eeg_reve` (`outs: [data/embeddings/dens/eeg/reve]`), `embed_dens_ppg_normwear2` (`outs: [data/embeddings/dens/ppg/normwear2]`), `normalize_dens` (`outs: [data/normalized/dens/eeg/luna, data/normalized/dens/ppg/normwear2]`), `train_teacher_dens_multimodal` (`outs: [data/teacher/dens/multimodal]`), `train_teacher_dens_eeg_only` (`outs: [data/teacher/dens/eeg_only]`), `eval_dens_native` (`outs: [data/eval/dens/multimodal]`).
     - Track B (Zero-Shot `DEAP -> DENS`, zero DENS splits/norm dependency, disjoint `outs:`): `eval_transfer_deap_to_dens` (`cmd: uv run samav eval transfer --source deap --target dens --modes all --expected-trainer torch --skip-cloud --skip-dvc`; `deps: [configs/eval/default.yaml, configs/eval/transfer.yaml, src/samav/eval, data/teacher/deap/multimodal, data/teacher/deap/eeg_only, data/normalized/deap/eeg/luna, data/normalized/deap/ppg/normwear2, data/processed/dens/manifest.parquet, data/embeddings/dens/eeg/luna, data/embeddings/dens/ppg/normwear2]`; `outs: [data/eval/transfer/deap_to_dens]`).
   - Extend `.github/workflows/ci.yml` synthetic DENS smoke job using the existing hermetic `--data-dir "${SMOKE_TMP_DIR}"` convention:
     - `baselines run/verify dens --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc`
     - `teacher train/verify dens --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc`
     - Negative fail-fast assertion for `teacher train dens --mode full_multimodal ...`
     - `eval run/verify dens --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc -o eval=fast_ci`
     - `eval transfer --source deap --target dens --modes all --expected-trainer mock --synthetic --source-data-dir data --target-data-dir "${SMOKE_TMP_DIR}" --transfer-dir "${SMOKE_TMP_DIR}/synthetic/eval/transfer/deap_to_dens" --dry-run --skip-cloud --skip-dvc -o eval.n_bootstrap=200` (followed by actual `eval transfer` and `eval verify-transfer`).

---

## 4. Verification & Test Plan

1. **New Unit & Integration Tests:**
   - `tests/test_cross_dataset_transfer.py`:
     - Chest-ECG `nk.ecg_process` (`30 s @ 128 Hz`, `< 5%` NaN rate on synthetic ECG, graceful `NaN` fallback on `< 2 s` / flatline) + `0`-EDA 4-column feature cache extraction & DEAP `feature_config_hash` bit-identity test.
     - Synthetic DENS concordance/discordance coverage across `loso`, `lso`, `bi_disjoint` (`--subjects 4` and `--subjects 8`).
     - Override regression tests for `compose_dataset_split_overrides()` and `build_eval_config_overrides()`: explicit `splits=`/`dataset=` wins, zero duplicate keys, idempotency, and DEAP byte-identical output.
     - Pure-NumPy `.safetensors` reader security (pickle/ZIP/symlink/oversized/corrupt offsets/NaN/SHA mismatch) + unconditional CPU CI `< 1e-6` `exact_erf` parity against checked-in golden fixture (`tests/fixtures/teacher_torch_golden.safetensors`) + `< 1e-6` `tanh_approx` parity against `trainer_mock._forward_mock()` + conditional live `TeacherFusionNet.eval()` parity when `torch` is installed.
     - Bidirectional contract-drift tests verifying `UpstreamTransferTeacherProvenance`, `UpstreamNormProvenance`, and `UpstreamEmbeddingProvenance` required fields are subsets of live `TeacherAuditReport`, `NormalizationAuditReport`, and `EmbeddingAuditReport` fields and live serialized dumps validate cleanly.
     - P1-S12 regression test proving `paired_subject_bootstrap()` 16-column output is bit-identical and `verify_transfer()` Gate 4 calls `paired_subject_bootstrap_with_candidate_ci()`.
     - Flattened `SamavConfig` param count assertion (`<= MAX_RUN_PARAMS = 384`).
     - End-to-end synthetic `DEAP -> DENS` zero-shot transfer: `--dry-run`, dual-mode (`162/72` rows) and single-mode (`54/36` rows), cache hit, `transfer_pred_threshold` change forcing cache miss & Gate 1 failure (`transfer_config_hash`), tamper detection on all 4 gates, zero-leakage assertion proving `splits/dens/` and `normalized/dens/` are never read, encoder-hash mismatch rejection, `--fail-on-gate` exit codes, `-o eval=fast_ci` default fallback, `-o eval=full_multimodal` rejection on `0`-EDA target, and `compute_eval_config_hash` DEAP invariance.
     - `teacher train dens --mode full_multimodal` fail-fast `TeacherError` test.
   - `tests/test_ui_cross_dataset.py`:
     - Helper unit tests (`load_transfer_artifacts` missing/corrupt/symlink/ok, Plotly figures, CLI formatting) and Streamlit `AppTest` covering missing, corrupt (`st.error`), populated, context-switch banner clearing, and lock-contention busy warning (`D-12`) on Page 13, plus `"dens"` selector parity on Pages 4 & 10.
   - `tests/test_boundaries.py`:
     - Add `samav.eval._safetensors_infer` and `samav.eval.transfer` to `eval_probe` subprocess isolation check and `samav.ui.transfer_helpers` to UI isolation probe.

2. **Exact CI Quality Gate Commands (copied verbatim from `.github/workflows/ci.yml`):**
   - `quality-and-tests` job:
     ```bash
     uv run ruff format --check .
     uv run ruff check . && uv run mypy && uv run pytest
     ```
   - `dvc-and-compose-lint` job:
     ```bash
     uv run dvc dag
     uv run dvc stage list
     ```
