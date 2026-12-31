---
title: "SAMAV Technical Design Spec P1-S16: Subject-Identity Linear Probe Audit"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S16"
version: "1.0"
status: "Ready for Implementation"
date: 2026-12-31
source_fs: ".specs/features/FS/FS-P1-S16.md"
tags:
  - SAMAV
  - phase-1
  - R1-3
  - technical-spec
  - P1-S16
  - identity-probe
  - linear-probe
  - representation-audit
---

# Technical Design Spec P1-S16: Subject-Identity Linear Probe Audit

> [!abstract] Design Summary
> Implements **P1-S16** (`FS-P1-S16` v0.3) as a 100% pure-NumPy/PyArrow, `torch`/`safetensors`/`scipy`/`sklearn`/`pandas`-free **Trial-Disjoint Closed-Form L2-Ridge Linear Probe** inside `src/samav/eval/identity_probe.py`. Evaluates `subject_id` decodability across three representation stages — **Stage 1: Raw Foundation Embeddings** (`raw_eeg`, `raw_ppg`, `raw_eda`), **Stage 2: Subject-Baseline-Centered Embeddings** (`norm_eeg`, whenever `centered_artifacts_emitted == True`), and **Stage 3: Teacher Latents ($L_T$)** (`eeg_only`, `multimodal`, `full_multimodal` across `vk` and `final` checkpoints) — on identical per-protocol `role == "test"` window subsets (`loso`, `lso`, `bi_disjoint`), with strict `(subject_id, trial_idx)` fold isolation, 4-gate cryptographic verification (`atol = 1e-9`), locked **Option 1A** checkpoint-deconfounded `lso` relative-suppression gating, CLI subcommands (`samav eval identity-probe` / `verify-identity-probe`), DVC stages, MLflow tracking, and **SAMAV Workbench Page 14 (`14_identity_probe.py`)**.

---

## 1. Empirically Verified Upstream Contracts & Provenance

All external and upstream contracts were verified directly against live workspace artifacts (`2026-12-31`):

| Contract / Artifact | Verified Live Schema / Value | Provenance / Bound |
| :--- | :--- | :--- |
| `teacher_latents.parquet` | 136 non-nullable columns: `protocol: string`, `fold_id: int64`, `checkpoint_type: string`, `role: string`, `window_id: int64`, `subject_id: string`, `logit_valence: float32`, `logit_arousal: float32`, `lt_0..lt_127: float32` | Live DEAP (`46.8 MB`) & DENS; safely `< eval_cfg.max_parquet_bytes` (`64 MiB`) |
| `window_embeddings.parquet` & `window_embeddings_centered.parquet` | Non-nullable columns: `window_id: int64`, `subject_id: string`, `trial_idx: int64`, `window_idx: int64`, `emb_0..emb_{D-1}: float32` | Live DEAP `reve` (`512`-D, `13.6 MB`), `normwear2` (`768`-D, `19.8 MB`), `edamame` (`64`-D, `1.1 MB`), `luna` (`256`-D, `6.7 MB`); all `< 64 MiB` |
| `splits/<protocol>.parquet` | 4 non-nullable columns: `protocol: string`, `fold_id: int32`, `window_id: int64`, `role: string` | Verified via `assert_no_leakage()` and `compute_split_sha256()` |
| `teacher_audit.json` | Contains `dataset`, `mode`, `model_name`, `trainer`, `modalities`, `modality_provenance`, `latent_dim`, `is_synthetic`, `n_subjects`, `n_windows`, `manifest_sha256`, `split_sha256_by_protocol`, `latents_sha256`, `passed` | Live `data/teacher/deap/multimodal/teacher_audit.json` |
| `normalization_audit.json` | Contains `dataset`, `modality`, `encoder_name`, `encoder_config_hash`, `embedding_dim`, `is_synthetic`, `config_hash`, `manifest_sha256`, `split_sha256_by_protocol`, `window_embeddings_sha256`, `centered_artifacts_emitted`, `passed` | Verified `norm_audit.window_embeddings_sha256 == sha256(raw window_embeddings.parquet)` for both `eeg` and `ppg`; `centered_artifacts_emitted == True` for `eeg`, `False` for `ppg`/`eda` |
| `embedding_audit.json` | Contains `dataset`, `modality`, `encoder_name`, `encoder_config_hash`, `embedding_dim`, `is_synthetic`, `manifest_sha256`, `window_ids_sha256`, `actual_subjects`, `actual_windows`, `passed` | Does **not** contain `window_embeddings_sha256`; raw Parquet SHA-256 is verified against `norm_audit.window_embeddings_sha256` (and `teacher_mod_prov.input_parquet_sha256` when uncentered) |
| Teacher input Parquet SHA-256 chain | When `centered_artifacts_emitted == True`: `teacher_mod_prov.input_parquet_sha256 == sha256(window_embeddings_centered.parquet)`. When `False`: `teacher_mod_prov.input_parquet_sha256 == sha256(window_embeddings.parquet)`. | Verified `True` on live DEAP `eeg/reve` and `ppg/normwear2` |
| MLflow `MAX_RUN_PARAMS` budget | `MAX_RUN_PARAMS = 384`; current flattened `SamavConfig` = `312` keys. Verified `_flatten_mapping` serializes tuples/lists (including `probe_gating_protocols`) as a single JSON-string param (`1` key regardless of length), so adding 9 `probe_*` keys yields `321 / 384` (`63` slots headroom). | Verified via `samav.tracking.mlflow_client._flatten_mapping` |

**No build-time spikes required:** All upstream formats, library APIs (NumPy, PyArrow, Pydantic v2, Typer, Rich, Streamlit, Plotly), and live DEAP/DENS artifacts are verified.

---

## 2. Design Decision Table

| # | Decision | Rationale & Reuse | Cross-Story Impact |
| :--- | :--- | :--- | :--- |
| D1 | **Single cohesive engine module `src/samav/eval/identity_probe.py`** (reusing `src/samav/eval/_io.py` helpers) | Matches `FS-P1-S16` §4.2, avoids unnecessary file fragmentation while reusing `check_regular_bounded_file`, `read_bounded_eval_parquet_and_sha256`, `check_not_symlink_dir`, `validate_arrow_schema_strict`, `assert_arrow_*_column`, `_validate_manifest_counts`. | Automatically covered by `tests/test_boundaries.py` `eval/*.py` AST loop. |
| D2 | **Raw embedding SHA-256 verified via `norm_audit.window_embeddings_sha256`** (not `embedding_audit.json`) | Live `embedding_audit.json` stores `manifest_sha256` & `window_ids_sha256`, while `normalization_audit.json` stores `window_embeddings_sha256` (raw) and `teacher_audit.json` stores `input_parquet_sha256` (centered if emitted, else raw). | Closes full cryptographic chain `manifest -> raw -> centered -> teacher_latents` with zero upstream schema changes. |
| D3 | **Extend `compute_eval_config_hash()` to exclude `("transfer_", "probe_")`** | Guarantees 100% bit-identical cache hashes for all existing `data/eval/{deap,dens}/*` and `data/eval/transfer/*` artifacts (`P1-S12`/`P1-S13`/`P1-S15`). | Zero cache invalidation for prior stories; tested via regression hash test. |
| D4 | **Self-contained upstream provenance readers in `src/samav/eval/schemas.py`** | Preserves strict `samav.eval` isolation (zero imports from `samav.teacher`, `samav.normalization`, or `samav.embeddings`). Reuses existing `UpstreamTransferModalityProvenance` and `UpstreamEmbeddingProvenance`; adds `UpstreamLatentTeacherProvenance` and `UpstreamProbeNormProvenance`. | Ready for `P1-S17` Gate 1 aggregator to consume `IdentityProbeAuditReport` cleanly. |
| D5 | **Locked Option 1A gating policy** (`probe_gating_protocols=("lso",)`, `probe_min_suppression_delta=0.0`, `probe_max_latent_balanced_acc=0.35`, `probe_require_below_cap=False`) | `lso` is the sole checkpoint-deconfounded OOF protocol when every eligible subject spans `>= 2` fold MLPs. All 3 protocols + both checkpoints (`vk`, `final`) are computed, persisted, and stamped with `has_cross_fold_ckpt_confound: bool` (`True` if *any* eligible subject has `< 2` distinct Teacher `fold_id`s), plus `min/median_distinct_teacher_folds_by_protocol` in the audit JSON and a runtime warning if any gating protocol has `< 2` folds/subject. | `P1-S17` reads `identity_probe_overall_passed`, `suppression_vs_raw_passed`, `latent_id_below_cap_passed`, and fold-diversity diagnostics from `identity_probe_audit.json`. |
| D6 | **Deterministic per-(protocol, subject) PCG64 seed derivation + seeded fold offset** | Avoids Python hash randomization (`PYTHONHASHSEED`), balances low-trial subjects (e.g., DENS 2–3 trial subjects) evenly across all `0..K-1` folds via `(rank + offset) % K`, and guarantees exact 4-gate recomputation parity (`atol = 1e-9`). | Deterministic, balanced CI across Linux/Windows. |
| D7 | **Fixed `probe_ridge_alpha` (default `10.0`) across representations (64–768-D vs 128-D)** | Preserves `FS-P1-S16` v0.3 simplicity, zero extra schema columns, and deterministic 4-gate recomputation. *Known limitation:* fixed L2 penalty on z-scored features penalizes high-D raw (`512–768`-D) and low-D $L_T$ (`128`-D) differently on low-`N` DENS; operators can run sensitivity sweeps via `-o eval.probe_ridge_alpha=<v>` or the Page 14 sidebar without code changes. | Documented caveat for `P1-S17` review; inner-CV alpha selection deferred unless sensitivity sweeps warrant it. |

---

## 3. Configuration & Schema Specifications

### 3.1 `src/samav/config/schema.py` Extensions

Add two new type aliases alongside existing `TransferModesChoice`:
```python
IdentityProbeModesChoice = Literal["all", "multimodal", "eeg_only", "full_multimodal"]
IdentityProbeStage = Literal["raw", "normalized", "teacher_latent"]
```

Add 9 bounded defaulted fields to `EvalConfig` (`strict=True, extra="forbid", frozen=True, validate_default=True`):

| Field | Type & Bounds | Default |
| :--- | :--- | :--- |
| `probe_subdir` | `str` (`_validate_safe_rel_posix_path`) | `"eval/identity_probe"` |
| `synthetic_probe_subdir` | `str` (`_validate_safe_rel_posix_path`, `!= probe_subdir`) | `"synthetic/eval/identity_probe"` |
| `probe_n_folds` | `int = Field(default=5, ge=2, le=32)` | `5` |
| `probe_ridge_alpha` | `float = Field(default=10.0, gt=0.0, le=1_000_000.0, allow_inf_nan=False)` | `10.0` |
| `probe_zscore_eps` | `float = Field(default=1e-6, gt=0.0, le=1.0, allow_inf_nan=False)` | `1e-6` |
| `probe_min_suppression_delta` | `float = Field(default=0.0, ge=-1.0, lt=1.0, allow_inf_nan=False)` | `0.0` |
| `probe_max_latent_balanced_acc` | `float = Field(default=0.35, gt=0.0, le=1.0, allow_inf_nan=False)` | `0.35` |
| `probe_gating_protocols` | `Annotated[tuple[SplitProtocol, ...], BeforeValidator(_strict_sequence_to_tuple)]` (non-empty, unique) | `("lso",)` |
| `probe_require_below_cap` | `bool` | `False` |

In `EvalConfig._validate_invariants()`:
- Validate `probe_subdir` and `synthetic_probe_subdir` via `_validate_safe_rel_posix_path()` and assert `probe_norm != synth_probe_norm`.
- Validate `probe_gating_protocols` is non-empty and contains unique entries.

### 3.2 `configs/eval/identity_probe.yaml`

```yaml
defaults:
  - /eval/default@_here_
  - _self_

probe_subdir: eval/identity_probe
synthetic_probe_subdir: synthetic/eval/identity_probe
probe_n_folds: 5
probe_ridge_alpha: 10.0
probe_zscore_eps: 1.0e-6
probe_min_suppression_delta: 0.0
probe_max_latent_balanced_acc: 0.35
probe_gating_protocols: [lso]
probe_require_below_cap: false
```

### 3.3 Config Hashing (`src/samav/eval/verifier.py` & `identity_probe.py`)

- Update `compute_eval_config_hash(eval_cfg: EvalConfig) -> str` in `src/samav/eval/verifier.py`:
  ```python
  payload_dict = {
      k: v
      for k, v in eval_cfg.model_dump(mode="json").items()
      if not k.startswith(("transfer_", "probe_"))
  }
  ```
- Define `compute_probe_config_hash(*, eval_cfg: EvalConfig, seed: int, dataset: str, evaluated_modes: tuple[TeacherMode, ...]) -> str` in `src/samav/eval/identity_probe.py`:
  Canonical SHA-256 of JSON (`sort_keys=True, separators=(",", ":")`) over:
  - `dataset`, `seed`, `evaluated_modes`
  - `probe_n_folds`, `probe_ridge_alpha`, `probe_zscore_eps`, `probe_min_suppression_delta`, `probe_max_latent_balanced_acc`, `probe_gating_protocols`, `probe_require_below_cap`
  - `gating_checkpoints`, `metric_verify_atol`

### 3.4 Pydantic v2 & PyArrow Output Schemas (`src/samav/eval/schemas.py` & `identity_probe.py`)

#### Constants & Lock Path (`src/samav/eval/schemas.py`)
```python
PROBE_METRICS_FILENAME: Final[str] = "probe_metrics.parquet"
PER_SUBJECT_RECALL_FILENAME: Final[str] = "per_subject_recall.parquet"
IDENTITY_PROBE_AUDIT_FILENAME: Final[str] = "identity_probe_audit.json"
IDENTITY_PROBE_EXPECTED_FILES: Final[frozenset[str]] = frozenset(
    {PROBE_METRICS_FILENAME, PER_SUBJECT_RECALL_FILENAME, IDENTITY_PROBE_AUDIT_FILENAME}
)
PROBE_STAGE_ORDER: Final[dict[IdentityProbeStage, int]] = {
    "raw": 0,
    "normalized": 1,
    "teacher_latent": 2,
}

def identity_probe_lock_path(probe_dir: Path, dataset: str) -> Path:
    """Return sibling lockfile path outside probe_dir so probe_dir stays orphan-free."""
    return probe_dir.parent / f".{dataset}.idprobe.lock"
```

#### Self-Contained Upstream Provenance Models (`src/samav/eval/schemas.py`)
- Reuse `UpstreamTransferModalityProvenance` and `UpstreamEmbeddingProvenance`.
- Add `UpstreamLatentTeacherProvenance` (`strict=True, extra="ignore", frozen=True`):
  - `dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
  - `mode: TeacherMode`
  - `model_name: str = Field(min_length=1)`
  - `trainer: Literal["torch", "mock"]`
  - `modalities: tuple[Modality, ...]`
  - `modality_provenance: dict[Modality, UpstreamTransferModalityProvenance]`
  - `latent_dim: int = Field(ge=4, le=1024)`
  - `is_synthetic: bool`
  - `n_subjects: int = Field(ge=2)`
  - `n_windows: int = Field(ge=2)`
  - `manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)`
  - `split_sha256_by_protocol: dict[SplitProtocol, str]` (validated 64-char hex per entry)
  - `latents_sha256: str = Field(pattern=SHA256_HEX_PATTERN)`
  - `passed: bool`
- Add `UpstreamProbeNormProvenance` (`strict=True, extra="ignore", frozen=True`):
  - `dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
  - `modality: Modality`
  - `encoder_name: str = Field(min_length=1)`
  - `is_synthetic: bool`
  - `config_hash: str = Field(pattern=SHA256_HEX_PATTERN)`
  - `encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)`
  - `embedding_dim: int = Field(ge=1)`
  - `manifest_sha256: str = Field(pattern=SHA256_HEX_PATTERN)`
  - `window_embeddings_sha256: str = Field(pattern=SHA256_HEX_PATTERN)`
  - `centered_artifacts_emitted: bool`
  - `apply_subject_baseline_centering: bool`
  - `passed: bool`

#### Persisted Output Models (`src/samav/eval/schemas.py`, all `strict=True, extra="forbid", frozen=True, validate_default=True`)
1. **`IdentityProbeModalityProvenance`:**
   - `modality: Modality`
   - `encoder_name: str = Field(min_length=1)`
   - `embedding_dim: int = Field(ge=1)`
   - `encoder_config_hash: str = Field(pattern=SHA256_HEX_PATTERN)`
   - `raw_window_embeddings_sha256: str = Field(pattern=SHA256_HEX_PATTERN)`
   - `embedding_audit_sha256: str = Field(pattern=SHA256_HEX_PATTERN)`
   - `centered_artifacts_emitted: bool`
   - `centered_window_embeddings_sha256: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)`
   - `normalization_audit_sha256: str = Field(pattern=SHA256_HEX_PATTERN)`
   - Invariant: `centered_window_embeddings_sha256 is not None` iff `centered_artifacts_emitted is True`.

2. **`IdentityProbeMetricRow` (16 fields matching `PROBE_METRICS_ARROW_SCHEMA`):**
   - `protocol: SplitProtocol`
   - `stage: IdentityProbeStage`
   - `representation: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `checkpoint_type: EvalCheckpointType` (`"none"` for Stages 1–2; `"vk" | "final"` for Stage 3)
   - `feature_dim: int = Field(ge=1)`
   - `n_subjects: int = Field(ge=2)`
   - `n_skipped_subjects: int = Field(ge=0)`
   - `n_trials: int = Field(ge=4)`
   - `n_windows: int = Field(ge=4)`
   - `effective_n_folds: int = Field(ge=2)`
   - `has_cross_fold_ckpt_confound: bool`
   - `top1_acc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)`
   - `balanced_acc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)`
   - `chance_acc: float = Field(gt=0.0, le=0.5, allow_inf_nan=False)`
   - `chance_ratio: float = Field(ge=0.0, allow_inf_nan=False)`
   - `suppression_vs_raw_eeg: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)`
   - Invariants: `checkpoint_type == "none"` iff `stage in ("raw", "normalized")`; `has_cross_fold_ckpt_confound == False` when `stage != "teacher_latent"`.

3. **`PerSubjectRecallRow` (11 fields matching `PER_SUBJECT_RECALL_ARROW_SCHEMA`):**
   - `protocol: SplitProtocol`, `stage: IdentityProbeStage`, `representation: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`, `checkpoint_type: EvalCheckpointType`
   - `subject_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `n_trials: int = Field(ge=2)`, `n_windows: int = Field(ge=2)`, `n_correct: int = Field(ge=0)`
   - `recall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)`
   - `top_confused_subject_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)` (`"none"` iff `n_correct == n_windows`)
   - `top_confused_count: int = Field(ge=0)` (`0` iff `n_correct == n_windows`, else `1 <= top_confused_count <= n_windows - n_correct`)
   - Invariants: `n_correct <= n_windows`; `abs(recall - n_correct / n_windows) <= 1e-12`; when `n_correct == n_windows`, `top_confused_subject_id == "none"` and `top_confused_count == 0`; otherwise `top_confused_subject_id != "none"` and `top_confused_subject_id != subject_id` and `top_confused_count >= 1`.

4. **`IdentityProbeSummary`:**
   - `suppression_checks_passed: int = Field(ge=0)`, `suppression_checks_total: int = Field(ge=1)`
   - `below_cap_checks_passed: int = Field(ge=0)`, `below_cap_checks_total: int = Field(ge=1)`
   - `failed_suppression_slices: tuple[str, ...] = ()`
   - `failed_below_cap_slices: tuple[str, ...] = ()`
   - `best_gated_balanced_acc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)`
   - `worst_gated_balanced_acc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)`
   - `best_gated_suppression_vs_raw_eeg: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)`
   - `worst_gated_suppression_vs_raw_eeg: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)`

5. **`IdentityProbeAuditReport`:**
   - Exact fields per `FS-P1-S16` §4.4 (`schema_version: Literal["1.0"] = "1.0"`, `dataset`, `evaluated_modes: tuple[TeacherMode, ...]`, `gating_modes: tuple[TeacherMode, ...]`, `trainer: Literal["torch", "mock"]`, `is_synthetic`, `modality_provenance`, `probe_n_folds`, `probe_ridge_alpha`, `probe_zscore_eps`, `probe_min_suppression_delta`, `probe_max_latent_balanced_acc`, `probe_gating_protocols`, `probe_require_below_cap`, `gating_checkpoints`, `seed`, `eligible_subjects_by_protocol`, `eligible_windows_by_protocol`, `effective_folds_by_protocol`, `skipped_low_trial_subjects_by_protocol`, `min_distinct_teacher_folds_by_protocol: dict[SplitProtocol, int]`, `median_distinct_teacher_folds_by_protocol: dict[SplitProtocol, float]`, `generated_at_utc`, `git_sha`, `config_hash`, `probe_config_hash`, `manifest_sha256`, `split_sha256_by_protocol`, `teacher_audit_sha256_by_mode`, `teacher_latents_sha256_by_mode`, `probe_metrics_sha256`, `per_subject_recall_sha256`, `probe_metrics_row_count`, `per_subject_recall_row_count`, `summary`, `suppression_vs_raw_passed`, `latent_id_below_cap_passed`, `identity_probe_overall_passed`, `cache_hit`, `elapsed_sec`, `dvc_status`, `mlflow_run_id`, `passed`, `errors`, `warnings`).
   - Model validator verifies all SHA-256 digest maps are non-empty and match `SHA256_HEX_PATTERN`, `evaluated_modes` and `gating_modes` are non-empty, `set(gating_modes) <= set(evaluated_modes)`, and `identity_probe_overall_passed == (suppression_vs_raw_passed and (not probe_require_below_cap or latent_id_below_cap_passed))`.

6. **`IdentityProbeDryRunPlan`:**
   - Dedicated side-effect-free plan model returned by `plan_identity_probe_dry_run()`: `dataset`, `evaluated_modes`, `gating_modes`, `trainer`, `is_synthetic`, `modality_provenance`, `probe_n_folds`, `probe_ridge_alpha`, `probe_gating_protocols`, `eligible_subjects_by_protocol`, `eligible_windows_by_protocol`, `effective_folds_by_protocol`, `skipped_low_trial_subjects_by_protocol`, `expected_metrics_rows`, `expected_recall_rows`, `processed_dir`, `splits_dir`, `teacher_root`, `probe_dir`, `manifest_sha256`, `warnings`.

7. **`IdentityProbeVerificationResult`:**
   - `dataset`, `evaluated_modes`, `is_synthetic`, `probe_dir`, `passed`, `probe_metrics_row_count`, `per_subject_recall_row_count`, `identity_probe_overall_passed: bool | None`, `dvc_status`, `audit_report: IdentityProbeAuditReport | None`, `errors`, `warnings`.

#### PyArrow Schemas (`src/samav/eval/identity_probe.py`)
- `PROBE_METRICS_ARROW_SCHEMA`: 16 `nullable=False` fields (`string`, `int64`, `bool_`, `float64`) matching `IdentityProbeMetricRow` in exact order; written with `compression="zstd"`, sorted by `(protocol, PROBE_STAGE_ORDER[stage], representation, checkpoint_type)`.
- `PER_SUBJECT_RECALL_ARROW_SCHEMA`: 11 `nullable=False` fields (`string`, `int64`, `float64`) matching `PerSubjectRecallRow` in exact order; written with `compression="zstd"`, sorted by `(protocol, PROBE_STAGE_ORDER[stage], representation, checkpoint_type, subject_id)`.

---

## 4. Core Engine Architecture (`src/samav/eval/identity_probe.py`)

### 4.1 Public Request & API Signatures (Strict Mypy, Zero `# type: ignore`)

```python
@dataclass(frozen=True, slots=True)
class IdentityProbeRequest:
    config: SamavConfig
    dataset: str
    modes: IdentityProbeModesChoice = "all"
    expected_trainer: Literal["torch", "mock"] | None = None
    eeg_encoder: EncoderName | None = None
    ppg_encoder: EncoderName | None = None
    eda_encoder: EncoderName | None = None
    synthetic: bool = False
    strict_full: bool = False
    force: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    data_dir: Path | None = None
    probe_dir: Path | None = None

@dataclass(frozen=True, slots=True)
class IdentityProbeArtifactPaths:
    metrics_path: Path
    recall_path: Path
    audit_path: Path | None = None
```

Exported functions:
- `resolve_identity_probe_modes(*, dataset_cfg: DatasetConfig, modes: IdentityProbeModesChoice) -> tuple[TeacherMode, ...]`
- `resolve_identity_probe_paths(*, config: SamavConfig, dataset: str, synthetic: bool, data_dir: Path | None = None, probe_dir: Path | None = None) -> IdentityProbePaths`
- `compute_probe_config_hash(*, eval_cfg: EvalConfig, seed: int, dataset: str, evaluated_modes: tuple[TeacherMode, ...]) -> str`
- `build_trial_disjoint_folds(*, window_ids: NDArray[np.int64], subject_ids: tuple[str, ...], trial_idxs: NDArray[np.int64], protocol: SplitProtocol, probe_n_folds: int, seed: int) -> TrialDisjointFoldPlan`
- `run_ridge_linear_probe(*, x: NDArray[np.float64], fold_plan: TrialDisjointFoldPlan, ridge_alpha: float, zscore_eps: float) -> RidgeProbeOutput`
- `plan_identity_probe_dry_run(request: IdentityProbeRequest) -> IdentityProbeDryRunPlan`
- `run_identity_probe_pipeline(request: IdentityProbeRequest, *, tracking_backend: TrackingBackend | None = None) -> IdentityProbeAuditReport`
- `evaluate_identity_probe_dir(*, request: IdentityProbeRequest, inputs: LoadedIdentityProbeInputs | None = None, candidate_report: IdentityProbeAuditReport | None = None, artifact_paths: IdentityProbeArtifactPaths | None = None, run_recomputation: bool = True, check_dvc: bool = True) -> IdentityProbeVerificationResult`
- `verify_identity_probe(request: IdentityProbeRequest, *, check_dvc: bool = True) -> IdentityProbeVerificationResult`

### 4.2 Mode Resolution & 0-EDA Dataset Support
- Inspect `dataset_has_eda = any(ch.modality == "eda" for ch in config.dataset.channels)`.
- When `modes == "all"`:
  - If `dataset_has_eda`: return `("multimodal", "eeg_only", "full_multimodal")`.
  - Else (`dens`): return `("multimodal", "eeg_only")`.
- When `modes == "full_multimodal"` and `not dataset_has_eda`: fail fast with `EvaluationError("Dataset '<dataset>' has no EDA channels; mode 'full_multimodal' is unsupported")`.
- Gating modes rollup:
  - `gating_modes = tuple(m for m in evaluated_modes if m in ("multimodal", "full_multimodal"))` (preserving canonical order `("multimodal", "full_multimodal")`); if empty (i.e., `evaluated_modes == ("eeg_only",)`), `gating_modes = ("eeg_only",)`.

### 4.3 Upstream Input Loading & Provenance Validation (`_load_identity_probe_inputs`)
1. Validate `dataset` against `SAFE_IDENTIFIER_PATTERN`; verify `config.dataset.name == dataset`; reject symlinks on all input/output directories.
2. Read `manifest.parquet` with **only** `columns=("window_id", "subject_id", "trial_idx")` (never `audit_is_concordant`), validate Arrow types (`assert_arrow_int_column` on `window_id` and `trial_idx`, `assert_arrow_string_column` on `subject_id`), validate `SAFE_IDENTIFIER_PATTERN` on all `subject_id`s, check unique `window_id`s, and call `_validate_manifest_counts()`.
3. For each `protocol` in `EVAL_PROTOCOLS` (`("loso", "lso", "bi_disjoint")`):
   - Call `assert_no_leakage(split_path, manifest_path)` and `compute_split_sha256(split_path)`.
   - Extract `role == "test"` `(fold_id, window_id)` pairs; verify each `window_id` appears at most once in `role == "test"` per protocol and exists in `manifest.parquet`.
4. For each `mode` in `evaluated_modes`:
   - Read `teacher_audit.json` via `read_bounded_json(..., UpstreamLatentTeacherProvenance, max_bytes=eval_cfg.max_audit_json_bytes)` and compute `teacher_audit_sha256`.
   - Enforce `passed == True`, `dataset == request.dataset`, `mode == mode`, `is_synthetic == request.synthetic`, `manifest_sha256 == manifest_sha256`, `split_sha256_by_protocol == split_sha256_by_protocol`.
   - Enforce identical `trainer` across all `evaluated_modes` (and match `request.expected_trainer` if provided).
   - Enforce controlled-ablation parity across all shared modalities of `evaluated_modes`: identical `(encoder_name, embedding_dim, encoder_config_hash, input_parquet_sha256, fold_stats_sha256, norm_audit_config_hash)`.
   - Enforce optional CLI encoder assertions (`--eeg-encoder`, `--ppg-encoder`, `--eda-encoder`) against active `modality_provenance` (failing fast if an asserted encoder disagrees).
   - Read `teacher_latents.parquet` via `read_bounded_eval_parquet_and_sha256(..., max_bytes=eval_cfg.max_parquet_bytes)` and assert `latents_sha == teacher_audit.latents_sha256`.
   - Filter `role == "test"`, validate exact columns (`protocol`, `fold_id`, `checkpoint_type`, `role`, `window_id`, `subject_id`, `lt_0..lt_{latent_dim-1}`) and dtypes, assert all `lt_*` values are finite, and assert exact `(fold_id, window_id)` membership parity with `splits/<proto>.parquet` (`role == "test"`) for every `(protocol, checkpoint_type)`.
5. For each active `(mod, prov)` across the union of `modality_provenance` (sorted in canonical order `("eeg", "ppg", "eda")`):
   - Load `embedding_audit.json` (`UpstreamEmbeddingProvenance`) and `normalization_audit.json` (`UpstreamProbeNormProvenance`); verify `passed == True`, `dataset`, `modality`, `encoder_name`, `is_synthetic`, `manifest_sha256`, `encoder_config_hash`, `embedding_dim`, and `norm_audit.config_hash == prov.norm_audit_config_hash`.
   - Load Stage 1 `embeddings/<dataset>/<mod>/<enc>/window_embeddings.parquet`, assert `raw_sha == norm_audit.window_embeddings_sha256`, validate `window_id`/`subject_id`/`emb_0..emb_{D-1}` columns, finite floats, and exact `window_id` coverage of manifest. `manifest.parquet` is the authoritative source of `trial_idx`; when `trial_idx` is present in raw or centered embedding Parquets, assert exact `(window_id, trial_idx)` equality against the manifest.
   - If `norm_audit.centered_artifacts_emitted`:
     - Load Stage 2 `normalized/<dataset>/<mod>/<enc>/window_embeddings_centered.parquet`, assert `centered_sha == prov.input_parquet_sha256`, validate schema/finiteness/coverage.
   - Else:
     - Assert `raw_sha == prov.input_parquet_sha256` (no `window_embeddings_centered.parquet` expected or read).

### 4.4 Deterministic Trial-Disjoint Fold Assignment (`build_trial_disjoint_folds`)
Given a protocol's `role == "test"` windows sorted by `window_id`:
1. Group windows by `subject_id` -> sorted distinct `trial_idx` tuple.
2. Partition subjects into:
   - `skipped_low_trial_subjects`: sorted `subject_id`s with `len(trials) < 2` (warning emitted if non-empty).
   - `eligible_subjects`: sorted `subject_id`s with `len(trials) >= 2`. Raise `EvaluationError` if `len(eligible_subjects) < 2`.
3. Filter to windows belonging to `eligible_subjects`.
4. Compute `effective_n_folds = min(eval_cfg.probe_n_folds, max(len(trials[s]) for s in eligible_subjects))` (guaranteed `>= 2`).
5. For each `subject_id` in `eligible_subjects`:
   - Derive a deterministic 64-bit seed: `sub_seed = int.from_bytes(hashlib.sha256(f"{seed}:{protocol}:{subject_id}".encode("utf-8")).digest()[:8], "little")`.
   - Create `rng = np.random.default_rng(sub_seed)`, permute the subject's sorted `trial_idx` array via `rng.permutation(trials)`, and draw a per-subject fold offset `offset = int(rng.integers(0, effective_n_folds))`.
   - Assign the `rank`-th permuted trial to `fold_k = (rank + offset) % effective_n_folds`, and map every window of `(subject_id, trial_idx)` to `fold_k`. This spreads low-trial subjects (e.g., DENS 2–3 trial subjects) evenly across all `0..effective_n_folds - 1` folds instead of clustering them in folds `0..t-1`, while preserving the guarantee that distinct trials for `rank < effective_n_folds` land in distinct folds.
6. **Zero-Leakage & Fold-Validity Assertions (always executed):**
   - For every `k in range(effective_n_folds)`:
     - `test_mask = (window_fold == k)`, `train_mask = ~test_mask`.
     - `test_pairs = {(subj[i], trial[i]) for i where test_mask[i]}` and `train_pairs = {(subj[i], trial[i]) for i where train_mask[i]}` have **empty intersection** (`test_pairs.isdisjoint(train_pairs)`).
     - `int(test_mask.sum()) >= 1`.
     - Every `subject_id` in `eligible_subjects` has at least `1` trial in `train_mask` (guaranteed mathematically because every eligible subject has `>= 2` distinct trials and `rank % effective_n_folds` puts distinct trials in distinct folds for `rank < effective_n_folds`).

### 4.5 Closed-Form `float64` L2-Ridge Linear Probe (`run_ridge_linear_probe`)
Given `x: NDArray[np.float64]` of shape `(N, D)` (already aligned to `fold_plan.window_ids`) and `y_true: NDArray[np.int64]` of shape `(N,)` in `0..C-1` (`C = len(eligible_subjects)`):
1. Assert `x.ndim == 2`, `x.shape[0] == N`, `x.shape[1] >= 1`, and `np.all(np.isfinite(x))`.
2. Allocate `y_pred = np.full(N, -1, dtype=np.int64)`.
3. For each `k in range(effective_n_folds)`:
   - `tr = (fold_plan.window_folds != k)`, `te = ~tr`.
   - `x_tr = x[tr]`, `x_te = x[te]`.
   - `mu = x_tr.mean(axis=0)` and `sd = np.maximum(x_tr.std(axis=0, ddof=0), zscore_eps)`.
   - `z_tr = (x_tr - mu) / sd`, `z_te = (x_te - mu) / sd`.
   - Append trailing `1.0` bias column: `z_tr_aug = np.hstack([z_tr, np.ones((z_tr.shape[0], 1))])`, `z_te_aug = np.hstack([z_te, np.ones((z_te.shape[0], 1))])`.
   - Build one-hot target matrix `y_oh` of shape `(n_tr, C)` in `float64`.
   - Build `gram = z_tr_aug.T @ z_tr_aug` (`(D+1, D+1)`), add `ridge_alpha` to diagonal entries `0..D-1` (**leaving `gram[D, D]` unpenalized**).
   - `rhs = z_tr_aug.T @ y_oh`.
   - Solve `w = np.linalg.solve(gram, rhs)` (with `np.linalg.lstsq(gram, rhs, rcond=None)[0]` fallback only on `np.linalg.LinAlgError`).
   - Compute `scores = z_te_aug @ w`, assert `np.all(np.isfinite(scores))`, and set `y_pred[te] = np.argmax(scores, axis=1)` (deterministic lowest class index on exact ties).
4. Assert `np.all(y_pred >= 0)`.
5. Compute metrics:
   - `top1_acc = float(np.mean(y_pred == y_true))`
   - For each class `c, subj_id in enumerate(eligible_subjects)`:
     - `mask_c = (y_true == c)`, `n_win_c = int(mask_c.sum())`, `n_corr_c = int(np.sum(y_pred[mask_c] == c))`, `recall_c = n_corr_c / n_win_c`.
     - If `n_corr_c == n_win_c`: `top_confused_subject_id = "none"`, `top_confused_count = 0`.
     - Else: count mispredicted class indices `y_pred[mask_c & (y_pred != c)]`, pick the class with highest count, breaking ties by lowest class index (which corresponds to lexicographically smallest `subject_id`).
   - `balanced_acc = float(np.mean([r.recall for r in per_subject_rows]))`
   - `chance_acc = 1.0 / float(C)`
   - `chance_ratio = balanced_acc / chance_acc`
6. Cross-fold checkpoint confound flag (`has_cross_fold_ckpt_confound`) & fold-diversity diagnostics:
   - `False` for Stages 1–2.
   - For Stage 3 (`teacher_latent`), inspect `distinct_folds[s] = len(set(fold_ids_for_subject[s]))` across all `eligible_subjects`:
     - Record `min_distinct_teacher_folds_by_protocol[protocol] = min(distinct_folds.values())` and `median_distinct_teacher_folds_by_protocol[protocol] = float(np.median(list(distinct_folds.values())))` in `IdentityProbeAuditReport`.
     - Set `has_cross_fold_ckpt_confound = (min_distinct_folds < 2)` (catching both full single-fold confounds like `loso`/`bi_disjoint` AND partial confounds where any eligible subject originates from only 1 fold MLP).
     - Runtime gating precondition: for every `protocol in eval_cfg.probe_gating_protocols`, if `min_distinct_folds < 2`, append an explicit warning to `report.warnings` flagging partial/full checkpoint confound on the gating protocol.
7. Suppression delta:
   - For each `protocol`, capture `raw_eeg_bal = metrics_row[(protocol, "raw", "raw_eeg", "none")].balanced_acc`.
   - Set `suppression_vs_raw_eeg = raw_eeg_bal - row.balanced_acc` (`0.0` on `raw_eeg`).

### 4.6 Gating Rollup (Locked Option 1A)
- Gated rows: all Stage 3 rows where `representation in gating_modes`, `protocol in eval_cfg.probe_gating_protocols`, and `checkpoint_type in eval_cfg.gating_checkpoints`, sorted by `(protocol, representation, checkpoint_type)`.
- **Guard clause:** If `not gated_rows`, raise `EvaluationError(f"No Stage 3 identity probe rows matched gating criteria (modes={gating_modes}, protocols={eval_cfg.probe_gating_protocols}, checkpoints={eval_cfg.gating_checkpoints})")` rather than allowing a Pydantic `ValidationError` on `IdentityProbeSummary.*_total >= 1`.
- For each gated row (slice label `f"{r.protocol}/{r.representation}/{r.checkpoint_type}"`):
  - Suppression check passes iff `r.suppression_vs_raw_eeg > eval_cfg.probe_min_suppression_delta`.
  - Below-cap check passes iff `r.balanced_acc <= eval_cfg.probe_max_latent_balanced_acc`.
- Rollups:
  - `suppression_vs_raw_passed = (supp_passed == total and total > 0)`
  - `latent_id_below_cap_passed = (cap_passed == total and total > 0)`
  - `identity_probe_overall_passed = suppression_vs_raw_passed and (not eval_cfg.probe_require_below_cap or latent_id_below_cap_passed)`

### 4.7 Concurrency, Staging, Atomic Swap, Cache Hit & 4-Gate Verification
Follows the exact `src/samav/eval/transfer.py` pattern:
- **Locking:** `pipeline_lock(identity_probe_lock_path(probe_dir, dataset), timeout_seconds=splits_cfg.lock_timeout_seconds, stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds, warnings=lock_warnings, error_cls=EvaluationError)`.
- **Cache Hit:** When `not request.force` and live `identity_probe_audit.json` exists (non-symlink), run `evaluate_identity_probe_dir(..., run_recomputation=False, check_dvc=False)`. Return `cache_hit=True` iff `cached.passed` and `probe_config_hash`, `seed`, `evaluated_modes`, `manifest_sha256`, `split_sha256_by_protocol`, `teacher_audit_sha256_by_mode`, `teacher_latents_sha256_by_mode`, and `modality_provenance` all match live upstream inputs.
- **Staging & Rollback Swap:** Write `probe_metrics.parquet` and `per_subject_recall.parquet` to sibling `.staging_<uuid>_*` files; build `candidate_report` (`passed=False`); run `evaluate_identity_probe_dir(..., candidate_report=candidate_report, artifact_paths=IdentityProbeArtifactPaths(...), run_recomputation=False, check_dvc=False)`. Only if staged verification passes, promote atomically via `_promote_identity_probe_with_rollback()` with sibling `.backup_<uuid>`, writing `identity_probe_audit.json` **last** as commit marker; clean up all temp/staging files in `finally:`.
- **Post-Swap DVC & MLflow:**
  - When `not request.skip_dvc and not request.synthetic`: call `check_dvc_status(probe_dir, timeout_seconds=splits_cfg.dvc_status_timeout_seconds)` and update `identity_probe_audit.json`.
  - When `not request.skip_cloud and not request.synthetic`: call `_log_identity_probe_to_mlflow()` (non-fatal warning on `SamavError`), logging compact `<= 64`-char `SAFE_IDENTIFIER_PATTERN` metrics (`idp.overall_passed`, `idp.suppression_passed`, `idp.below_cap_passed`, `idp.<proto>.raw_eeg.bal_acc`, `idp.<proto>.norm_eeg.bal_acc`, `idp.<proto>.<mode_short>.<ckpt>.bal_acc`, `idp.<proto>.<mode_short>.<ckpt>.supp`) and `identity_probe_audit.json` under `artifact_path="identity_probe"`, then update `mlflow_run_id` in `identity_probe_audit.json`.
- **Read-Only 4-Gate Verifier (`evaluate_identity_probe_dir`):**
  - **Gate 1 (Filesystem & Schema):** Symlink hierarchy checks, exact file set (`IDENTITY_PROBE_EXPECTED_FILES`, zero orphan/missing files when live), bounded file sizes, exact Arrow schema & non-nullability on both Parquets, strict Pydantic v2 validation of all rows and `IdentityProbeAuditReport`.
  - **Gate 2 (Cryptographic Provenance):** Verify `probe_metrics_sha256`, `per_subject_recall_sha256`, row counts, `probe_config_hash`, `manifest_sha256`, `split_sha256_by_protocol`, `teacher_audit_sha256_by_mode`, `teacher_latents_sha256_by_mode`, `modality_provenance`, `is_synthetic`, `evaluated_modes`, `gating_modes`.
  - **Gate 3 (Metric & Zero-Leakage Invariants):** Verify canonical sort order of both Parquets, `balanced_acc == mean(per_subject_recall)` (`atol=1e-9`), `chance_acc == 1/n_subjects`, `chance_ratio == balanced_acc/chance_acc`, `suppression_vs_raw_eeg == raw_eeg_bal - balanced_acc`, `"none"`/`0` invariant on 100%-recall rows, and gating rollup parity with `summary` and boolean verdicts.
  - **Gate 4 (Exact Seeded Recomputation, when `run_recomputation=True`):** Re-run trial-disjoint fold construction and closed-form Ridge probing from verified upstream artifacts and assert every metric (`top1_acc`, `balanced_acc`, `suppression_vs_raw_eeg`) and every per-subject `n_correct`/`recall`/`top_confused_subject_id`/`top_confused_count` matches persisted Parquets within `eval_cfg.metric_verify_atol` (`1e-9`).

---

## 5. CLI, DVC & CI Specifications

### 5.1 CLI Subcommands (`src/samav/cli/eval.py`)
Add `_load_identity_probe_config(dataset, config_dir, overrides)` which auto-composes `dataset=<dataset>`, `splits=<dataset>` (when `configs/splits/<dataset>.yaml` exists), and `eval=identity_probe` (when no explicit `eval=` override is passed).

1. **`samav eval identity-probe <dataset>`**
   - Options: `--modes` (`IdentityProbeModesChoice = "all"`), `--expected-trainer` (`Literal["torch", "mock"] | None = None`), `--eeg-encoder`, `--ppg-encoder`, `--eda-encoder` (`EncoderName | None = None`), `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--fail-on-gate` (`default=False`), `--skip-cloud`, `--skip-dvc`, `--data-dir`, `--probe-dir`, `--config-dir`, `-o/--override` (e.g., `-o eval.probe_ridge_alpha=10.0`), `--format` (`text|json`).
   - Rich text output: Summary banner (dataset, modes, encoders, 4-Gate Integrity PASS/FAIL, Option 1A Suppression Gate PASS/FAIL, diagnostic `< 0.35` count, cache_hit, DVC, MLflow), per-protocol Suppression Trajectory table (flagging `has_cross_fold_ckpt_confound` with `[ckpt-confound]` badge on `loso`/`bi_disjoint` and noting skipped `< 2`-trial subjects when non-empty).
   - Exit code: `0` if `report.passed` (unless `--fail-on-gate` and `not report.identity_probe_overall_passed`, in which case exit `1`); `1` on `SamavError` or `not report.passed`.

2. **`samav eval verify-identity-probe <dataset>`**
   - Options: `--modes`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--probe-dir`, `--config-dir`, `-o/--override`, `--format` (`text|json`).
   - Runs `verify_identity_probe(req, check_dvc=not skip_dvc)`; exits `0` iff `result.passed`.

### 5.2 DVC Stages (`dvc.yaml`)
Add two disjoint stages (both covered by `.gitignore` `data/eval/`). Their `deps:` match the canonical active encoders declared by `train_teacher_{deap,dens}_*` in `dvc.yaml` (`luna`, `normwear2`, and `edamame` on DEAP; `luna` and `normwear2` on DENS) so `dvc dag` stays acyclic with zero overlapping parent-directory outputs; if a `train_teacher_*` stage is switched to `reve`, update its corresponding `deps:` entry in lockstep (at runtime, the CLI auto-resolves the active encoder directly from `teacher_audit.json`):
- **`eval_identity_probe_deap`**:
  - `cmd: uv run samav eval identity-probe deap --modes all --skip-cloud --skip-dvc`
  - `deps`: `configs/eval/default.yaml`, `configs/eval/identity_probe.yaml`, `src/samav/eval`, `data/processed/deap/manifest.parquet`, `data/splits/deap`, `data/embeddings/deap/eeg/luna`, `data/embeddings/deap/ppg/normwear2`, `data/embeddings/deap/eda/edamame`, `data/normalized/deap/eeg/luna`, `data/normalized/deap/ppg/normwear2`, `data/normalized/deap/eda/edamame`, `data/teacher/deap/eeg_only`, `data/teacher/deap/multimodal`, `data/teacher/deap/full_multimodal`
  - `outs: [data/eval/identity_probe/deap]`
- **`eval_identity_probe_dens`**:
  - `cmd: uv run samav eval identity-probe dens --modes all --skip-cloud --skip-dvc`
  - `deps`: `configs/dataset/dens.yaml`, `configs/splits/dens.yaml`, `configs/eval/default.yaml`, `configs/eval/identity_probe.yaml`, `src/samav/eval`, `data/processed/dens/manifest.parquet`, `data/splits/dens`, `data/embeddings/dens/eeg/luna`, `data/embeddings/dens/ppg/normwear2`, `data/normalized/dens/eeg/luna`, `data/normalized/dens/ppg/normwear2`, `data/teacher/dens/eeg_only`, `data/teacher/dens/multimodal`
  - `outs: [data/eval/identity_probe/dens]`

### 5.3 Offline CI Smoke Checks (`.github/workflows/ci.yml`)
1. After the DEAP `full_multimodal` smoke step, add:
   ```bash
   uv run samav eval identity-probe deap --modes all --synthetic --dry-run --skip-cloud --skip-dvc
   uv run samav eval identity-probe deap --modes all --synthetic --skip-cloud --skip-dvc
   uv run samav eval verify-identity-probe deap --modes all --synthetic --skip-dvc --format json
   ```
2. Inside the hermetic `SMOKE_TMP_DIR` DENS smoke step, add:
   ```bash
   uv run samav eval identity-probe dens --modes all --synthetic --data-dir "${SMOKE_TMP_DIR}" --dry-run --skip-cloud --skip-dvc
   uv run samav eval identity-probe dens --modes all --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc
   uv run samav eval verify-identity-probe dens --modes all --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-dvc --format json
   if uv run samav eval identity-probe dens --modes full_multimodal --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc; then
     echo "ERROR: expected samav eval identity-probe dens --modes full_multimodal to fail fast on 0-EDA dataset"
     exit 1
   fi
   ```

---

## 6. SAMAV Workbench UI — Page 14 (`14_identity_probe.py` & `identity_probe_helpers.py`)

### 6.1 Pure Helper Module (`src/samav/ui/identity_probe_helpers.py`)
Zero `streamlit` imports; exports:
- `cache_tokens_for_identity_probe(*, probe_dir: Path) -> tuple[StatToken, ...]` (lstat tokens for `identity_probe_audit.json`, `probe_metrics.parquet`, `per_subject_recall.parquet`)
- `format_identity_probe_cli_command(*, dataset, modes, synthetic, ridge_alpha, force, skip_cloud) -> str` (emits `-o eval.probe_ridge_alpha=<ridge_alpha>` whenever `ridge_alpha is not None`, matching `format_transfer_cli_command`'s `-o eval.n_bootstrap=...` pattern so CLI and UI produce identical `probe_config_hash`).
- `load_identity_probe_artifacts(probe_dir: Path, *, max_audit_json_bytes, max_parquet_bytes, expected_dataset, expected_is_synthetic) -> tuple[Literal["ok", "missing", "error"], IdentityProbeAuditReport | None, tuple[IdentityProbeMetricRow, ...], tuple[PerSubjectRecallRow, ...], str | None]`
  - Checks parent/target symlink hierarchy, rejects symlinked audit file (`"error"`), returns `"missing"` only when `identity_probe_audit.json` does not exist, verifies `report.passed == True`, `dataset`/`is_synthetic` parity, Parquet SHA-256 parity, strict Arrow schemas, and Pydantic row validation (returning `"error"` on any corruption).
- `build_suppression_trajectory_figure(*, rows, protocol, checkpoint_type, max_latent_cap) -> go.Figure` (Plotly bar chart ordered Stage 1 `raw_*` -> Stage 2 `norm_*` -> Stage 3 `eeg_only`/`multimodal`/`full_multimodal`, color-coded by stage, with horizontal dashed `Chance (1/N)` and `Diagnostic Cap` lines).
- `build_per_subject_recall_figure(*, rows, protocol, representation, checkpoint_type, chance_acc) -> go.Figure` (Plotly bar chart of per-subject recall sorted ascending or by `subject_id` with hover showing `n_trials`, `n_windows`, `top_confused_subject_id`, `top_confused_count`).

### 6.2 Streamlit Page (`src/samav/ui/pages/14_identity_probe.py`) & `app.py`
- **Session State Namespace (`idp_*`):** `idp_dataset` (`"deap"`), `idp_synthetic` (`True`), `idp_modes` (`"all"`), `idp_protocol` (`"lso"`), `idp_checkpoint` (`"final"`), `idp_ridge_alpha` (`10.0`), `idp_force` (`False`), `idp_skip_cloud` (`True`), `idp_last_error`, `idp_last_warning`, `idp_last_banner`, `idp_prev_context`.
- **Context Switch Hygiene:** On `(dataset, synthetic, modes)` change, clear `idp_last_error`, `idp_last_warning`, and `idp_last_banner` without resetting view toggles (`idp_protocol`, `idp_checkpoint`, `idp_ridge_alpha`). When `dataset == "dens"`, hide `"full_multimodal"` from `modes` options (and reset `idp_modes` to `"all"` if it was `"full_multimodal"`).
- **Config Composition & Hash Parity:** Page 14 loads `SamavConfig` via `load_config(ConfigLoadRequest(config_dir=config_dir, overrides=(f"dataset={dataset}", ..., "eval=identity_probe", f"eval.probe_ridge_alpha={ridge_alpha}")))` — the exact same override mechanism emitted by `format_identity_probe_cli_command()`, ensuring UI-run and CLI-run produce bit-identical `probe_config_hash` and `config_hash`.
- **Caching:** `@st.cache_data(max_entries=eval_cfg.ui_cache_entries)` keyed on `(str(probe_dir), cache_tokens_for_identity_probe(probe_dir=probe_dir), dataset, synthetic)`.
- **State Rendering & Table Bounds:**
  - `"missing"` -> `st.info(...)` + copyable `st.code(format_identity_probe_cli_command(...), language="bash")`.
  - `"error"` -> `st.error(err_msg)` (never silently swallowed as missing).
  - `"ok"` -> KPI cards (4-Gate Integrity, Option 1A Suppression Gate, Best Selected-Protocol $L_T$ Balanced Acc vs Chance / `chance_ratio`, Suppression $\Delta_{\text{ID}}$ vs Raw EEG), explicit `st.warning` callout when viewing a protocol with `has_cross_fold_ckpt_confound == True` (`loso`/`bi_disjoint` or partial confound) or skipped `< 2`-trial subjects, Suppression Trajectory Plotly chart, Per-Subject Recall selector + Plotly chart + sortable table (capped at `200` displayed rows with a truncation caption if exceeded; DEAP=`32`, DENS=`24`).
- **In-Process CPU Runner & Bounds:** Button wraps `run_identity_probe_pipeline(IdentityProbeRequest(...))` inside `with st.spinner("Running trial-disjoint identity probe..."):` (typical CPU runtime `< 2 s` on DEAP `5,120` windows / `32` subjects and `< 0.5 s` on DENS `624` windows / `24` subjects; bounded upstream by `eval_cfg.max_parquet_bytes`, `eval_cfg.transfer_max_windows`, and `eval_cfg.transfer_max_subjects`), sets `idp_last_banner` / `idp_last_error`, and calls `st.rerun()`.
- **Landing Guide (`src/samav/ui/app.py`):** Add **14 Identity Probe Audit** to the Workbench `st.info(...)` directory text.

---

## 7. Security, Boundaries & Zero-Manual-Lookup Verification

- **Boundary Tests (`tests/test_boundaries.py`):**
  - Existing `eval/*.py` loop already enforces zero `torch`, `safetensors`, `scipy`, `sklearn`, `pandas`, `mlflow`, `boto3`, `streamlit`, `plotly`, `typer`, `hydra`, `samav.teacher`, `samav.audit` imports in `src/samav/eval/identity_probe.py`.
  - Existing `audit_is_concordant` token quarantine already forbids any reference in `identity_probe.py`, `identity_probe_helpers.py`, and `14_identity_probe.py`.
  - Existing `ui/**/*.py` loop already forbids `samav.cli`, `typer`, `hydra`, `mlflow`, `boto3`, `torch`, `safetensors` in `identity_probe_helpers.py` and `14_identity_probe.py`.
  - Add explicit file-presence + zero-forbidden-import assertions for `identity_probe.py`, `identity_probe_helpers.py`, and `14_identity_probe.py` (including zero `streamlit` in `identity_probe_helpers.py`).
- **Zero-Manual-Lookup Compliance:** All upstream paths, split protocols, dataset modalities, and active encoders resolve automatically from Hydra configs and `teacher_audit.json` (`modality_provenance`), with optional CLI overrides and `--dry-run`.

---

## 8. Test & Verification Plan

### 8.1 Unit & Integration Tests (`tests/test_identity_probe.py`)
1. **Config & Hash Invariants:** `EvalConfig` bounds validation (`probe_n_folds`, `probe_ridge_alpha`, `allow_inf_nan=False`, duplicate/empty `probe_gating_protocols`, identical `probe_subdir`/`synthetic_probe_subdir`), `compute_eval_config_hash()` bit-identical before/after `probe_*` mutations, flattened `SamavConfig` param count `<= MAX_RUN_PARAMS` (`384`).
2. **Trial-Disjoint Fold, Balance & Confound Truth-Table Tests:**
   - Synthetic DEAP & variable-trial DENS fixtures (including a subject with only 1 test trial) verify `0` `(subject_id, trial_idx)` overlap across all folds, clean `skipped_low_trial_subjects_by_protocol`, balanced fold-size spread across folds `0..K-1` (seeded offset prevents clustering low-trial subjects in folds `0..t-1`), deterministic seed reproducibility, and failure when `< 2` eligible subjects remain.
   - `has_cross_fold_ckpt_confound` truth table: all subjects 1-fold -> `True`; mixed 1-fold and multi-fold subjects -> `True` + gating warning; all subjects `>= 2` folds -> `False`; `min_distinct_teacher_folds_by_protocol` and `median_distinct_teacher_folds_by_protocol` verified.
3. **Closed-Form Ridge Math & Stage-2 Conditional Tests:**
   - Separable synthetic data -> `balanced_acc == 1.0`, `top_confused_subject_id == "none"`, `top_confused_count == 0`; random/permuted features -> near `1/N` chance; unequal class priors verify unpenalized bias preserves class priors; constant feature column handled via `probe_zscore_eps`.
   - Stage 2 (`normalized`) absent when `centered_artifacts_emitted == False` (verifying uncentered modalities never read `window_embeddings_centered.parquet`, and zero-gated-rows guard raises `EvaluationError`).
4. **Schema/Constant Drift & Contract Tests:**
   - Exact field name/order/type parity between `PROBE_METRICS_ARROW_SCHEMA` and `IdentityProbeMetricRow.model_fields`.
   - Exact field name/order/type parity between `PER_SUBJECT_RECALL_ARROW_SCHEMA` and `PerSubjectRecallRow.model_fields`.
   - Key parity between `PROBE_STAGE_ORDER` and `typing.get_args(IdentityProbeStage)`.
   - All generated MLflow metric keys satisfy `len(k) <= 64` and `SAFE_IDENTIFIER_PATTERN`.
5. **End-to-End Pipeline, Cache Hit, Dry-Run & 4-Gate Tampering Tests:**
   - Run full synthetic DEAP (`3` modes) & synthetic DENS (`2` modes, `0`-EDA) pipelines; verify `probe_metrics.parquet`, `per_subject_recall.parquet`, and `identity_probe_audit.json`; confirm `cache_hit=True` on second run and `cache_hit=False` on `--force`.
   - Confirm `--dry-run` creates zero files and returns `IdentityProbeDryRunPlan`.
   - Confirm 4-gate verifier catches: byte tampering in `probe_metrics.parquet` / `per_subject_recall.parquet`, orphan file in `probe_dir`, symlinked `probe_dir` / `identity_probe_audit.json`, `is_synthetic` mismatch, encoder mismatch across modes, `trial_idx` mismatch between embedding Parquet and manifest, and `full_multimodal` requested on `0`-EDA DENS.
   - Confirm `--fail-on-gate` exit code behavior (`0` default vs `1` when `identity_probe_overall_passed == False` and `--fail-on-gate` is set).
6. **CLI & Mocked MLflow Tests:** Typer `CliRunner` tests for `identity-probe` and `verify-identity-probe` (`text` & `json` formats); fake `TrackingBackend` verifies `<= 64`-char `SAFE_IDENTIFIER_PATTERN` metric keys and `identity_probe_audit.json` artifact upload.

### 8.2 Offline UI Tests (`tests/test_ui_identity_probe.py`)
- Helper unit tests: `load_identity_probe_artifacts` on missing dir (`"missing"`), valid synthetic dir (`"ok"`), corrupt JSON/SHA mismatch/symlink (`"error"`), `build_suppression_trajectory_figure`, `build_per_subject_recall_figure`, `format_identity_probe_cli_command` (verifying `-o eval.probe_ridge_alpha=<v>` emission and `probe_config_hash` parity between UI-composed and CLI-composed configs for non-default `ridge_alpha`).
- Streamlit `AppTest` smoke tests rendering `14_identity_probe.py` across missing, corrupt, synthetic DEAP, and synthetic DENS states (verifying `0`-EDA `full_multimodal` hiding and in-process CPU runner).

### 8.3 Exact CI Quality Gate Commands (Verbatim From `.github/workflows/ci.yml`)
```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
uv run dvc dag
uv run dvc stage list
```
