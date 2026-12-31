---
title: "SAMAV Technical Specification P1-S17: Automated Gate 1 Check & @champion Teacher Freeze"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S17"
version: "1.1"
status: "Design Updated"
date: 2026-12-31
source_fs: ".specs/features/FS/FS-P1-S17.md (v0.3)"
---

# Technical Specification: P1-S17 — Automated Gate 1 Check & `@champion` Teacher Freeze

## 1. Overview & Verified External Contracts

P1-S17 closes **Phase 1 (Release R1.3)** by introducing a pure-Python/NumPy/PyArrow (`torch`/`safetensors`/`scipy`/`sklearn`/`pandas`/`mlflow`-free) **Gate 1 Go/No-Go & Lineage Verification Engine** (`src/samav/eval/gate1.py`), a protocol-isolated **MLflow 3.x Model Registry `@champion` promotion adapter** (`src/samav/tracking/_mlflow_adapter.py`, `src/samav/tracking/mlflow_client.py`), Typer CLI subcommands (`samav eval gate1` and `samav eval verify-gate1`), **Workbench Page 15** (`src/samav/ui/pages/15_gate1_freeze.py`, `src/samav/ui/gate1_helpers.py`), DVC stage `gate1_freeze`, `.gitignore` hygiene (`data/registry/`), and offline CI smoke coverage.

### 1.1 Live Contract Verification Record (Zero Unverified Spikes Required)

All external and internal contracts were verified directly against the live workspace on `2026-12-31`:

| Contract / Dependency | Verified Live Source | Confirmed Signature / Behavior |
| :--- | :--- | :--- |
| **MLflow 3.x Model Registry** | `uv run python` inspect (`mlflow 3.18.1`) | `MlflowClient.create_registered_model(self, name, tags=None, description=None, deployment_job_id=None) -> RegisteredModel`; `MlflowClient.create_model_version(self, name, source, run_id=None, tags=None, run_link=None, description=None, await_creation_for=300, model_id=None) -> ModelVersion`; `MlflowClient.set_registered_model_alias(self, name, alias, version) -> None`. |
| **Flattened `SamavConfig` Params** | Live `load_config()` + `_flatten_mapping()` | Currently **`321 / 384`** (`MAX_RUN_PARAMS = 384`). Adding 12 `gate1_*` fields on `EvalConfig` brings total to **`333 / 384`** (`51` slots headroom). |
| **Upstream Audit Schemas** | `src/samav/eval/schemas.py`, `src/samav/teacher/schemas.py` | `EvalAuditReport` has no `trainer` field (links via `candidate_teacher_audit_sha256`, `candidate_oof_sha256`, `reference_teacher_audit_sha256_by_mode`, `reference_teacher_oof_sha256_by_mode`). `TransferAuditReport` has no `split_sha256_by_protocol` and only `TransferMode = Literal["multimodal", "eeg_only"]` in `source_teacher_audit_sha256_by_mode`. `TeacherAuditReport` stores fold checkpoint paths relative to `teacher_dir` (`checkpoints/<protocol>/fold_<k>/best_val.safetensors`). |
| **Pure-NumPy `.safetensors` Reader** | `src/samav/eval/_safetensors_infer.py` | `expected_teacher_tensor_shapes(modalities, modality_dims, *, proj_dim, latent_dim)` and `read_verified_f32_safetensors(path, *, expected_sha256, max_bytes, expected_shapes, trusted_root=None)` reject symlinks, pickle (`\x80`) / ZIP (`PK`) magic bytes, non-F32 dtypes, non-contiguous offsets, and non-finite values. |
| **Cross-Platform Pipeline Lock** | `src/samav/utils/locking.py` | `pipeline_lock(lock_path, *, timeout_seconds, stale_ttl_seconds, warnings, error_cls=DataIngestionError) -> Iterator[Path]`. |
| **Hygiene & Boundary Rules** | `tests/test_repo_hygiene.py`, `tests/test_boundaries.py` | Every `dvc.yaml` `outs:` under `data/<subdir>/` must appear in `.gitignore` and `REQUIRED_GITIGNORE_PATTERNS`, and all `dvc.yaml` commands must include `--skip-cloud --skip-dvc`. `mlflow` is permitted ONLY in `src/samav/tracking/_mlflow_adapter.py`. `# type: ignore` is forbidden repo-wide (`test_no_type_ignore_comments`). |

---

## 2. Architecture & Design Decision Table

### 2.1 Decision Table

| ID | Topic | Decision | Rationale / Traceability |
| :--- | :--- | :--- | :--- |
| **DT-1** | `full_multimodal` DEAP Primary Comparison | Evaluate `deap_primary_eval` for both `multimodal` and `full_multimodal` on the **identical 24 R1.2 reference slices** (`vs eeg_only_teacher` & `vs multimodal_classical` across `loso`/`lso`/`bi_disjoint` × `vk`/`final` × `valence`/`arousal` from verified `bootstrap_comparisons.parquet`) + `gate1_concordance_passed`; report `vs multimodal_teacher` (`12` head-to-head slices) as `marginal_eda_lift_summary`. Controlled by `gate1_deap_use_r12_equiv_for_full_mm: true`. | Locked **Option 1A** (`FS-P1-S17` §2); matches `Phase 1 Implementation Plan.md` §3.3 without penalizing `full_multimodal` when EDA is neutral on `valence`. |
| **DT-2** | Deterministic `"auto"` Candidate Selection | Rank available DEAP candidates by `(deap_primary_eval_passed: bool, mean_gated_primary_metric: float)` where `mean_gated_primary_metric` is the unweighted mean of unique `(protocol, checkpoint_type, target)` `candidate_score` (`auroc`) across the 12 gated cells. Select `full_multimodal` iff its tuple strictly beats `multimodal` by `> metric_verify_atol` (`1e-9`), preferring parsimonious 2-modality `multimodal` on ties or when `full_multimodal` dir is absent. If `full_multimodal` dir exists on disk but is corrupt/symlinked/`passed == False`, **fail fast** with `EvaluationError`. | Locked **Option 1A** (`FS-P1-S17` §2); deterministic, parsimonious, and tamper-safe. |
| **DT-3** | Gate 1 Checklist Defaults (`dens_native_eval`) | Defaults in `configs/eval/gate1.yaml`: `gate1_require_deap_eval=true`, `gate1_require_transfer=true`, `gate1_require_identity_probe=true`, `gate1_require_dens_native=false`, `gate1_audit_dens_native=true`. `cross_story_lineage_parity` is always `required=True`. | Locked **Option 1A** (`FS-P1-S17` §2); still enforces Native DENS `passed == True` integrity and DENS lineage parity while preventing the underpowered `148`-window DENS `bi_disjoint` split from blocking Gate 1. |
| **DT-4** | Local Bundle Materialization & `--freeze` Guardrails | Always write both `champion_manifest.json` and `gate1_report.json` under `registry_dir` on non-`--dry-run` runs. Stamp `status = "champion"` iff `gate1_overall_passed and not is_synthetic and passed`; else `status = "diagnostic_only"`. Without `--freeze` (including DVC stage `gate1_freeze`): local bundle + optional non-fatal MLflow tracking run (no Model Registry). With `--freeze`: fails (`exit 1`) if `not gate1_overall_passed` unless `--allow-diagnostic-freeze` is passed; registers `samav-teacher-deap` and binds `@champion` **only** when `status == "champion"` and `not skip_cloud`. If `--freeze` is combined with `skip_cloud=True` on real data, emit a prominent warning in `report.warnings` and CLI output (`--freeze requested with skip_cloud=True; local bundle written without MLflow @champion registration`) and display `MLflow @champion: not registered` on Page 15. | Locked **Option 2A** (`FS-P1-S17` §2) + `D-6`; prevents silent misunderstanding when `--freeze` is run offline while keeping DVC/CI deterministic. |
| **DT-5** | One-Way Cryptographic Hash DAG & Anchored POSIX Paths | Enforce 1-way DAG: `upstream files` → `champion_manifest.json` → `gate1_report.json` (`champion_manifest_sha256`). Normalize every `*_rel_path` in `ChampionTeacherManifest` to a traversal-free POSIX relative path anchored to `deap_data_dir`, validated via shared `validate_safe_rel_posix_path()` from `samav.config.schema`. | Prevents circular SHA-256 cycles, eliminates duplicate path validators (`D-10`), and enables Phase 2 distillation to locate every frozen artifact relative to a single `data_dir` root. |
| **DT-6** | Three-Phase Commit-Before-Alias MLflow 3.x Registration | Extend `TrackingBackend` / `MlflowTrackingBackend` with `register_run_model_version(...) -> str`. Execute in strict order: **(1)** stage, 4-gate-verify, and atomically swap local bundle into `registry_dir`; **(2)** open `mlflow_run`, upload committed `champion_manifest.json` under `artifact_path="champion_bundle"`, and create the model version **without** alias; **(3)** bind `@champion` alias **last**, then atomically rewrite `gate1_report.json` (`os.replace` + 4-gate re-verify) and upload it to `champion_bundle`. | Resolves `D-1`: `@champion` can **never** point to an uncommitted or unverified local bundle; alias-bind failure leaves a valid local bundle retryable via cached `--freeze`. |
| **DT-7** | Config Hash Isolation | Update `compute_eval_config_hash()` in `src/samav/eval/verifier.py` to exclude `("transfer_", "probe_", "gate1_")`. Add `compute_gate1_config_hash(eval_cfg)` in `src/samav/eval/gate1.py`. | Preserves 100% bit-identical `eval_config_hash` across all existing `P1-S12`/`P1-S13`/`P1-S15`/`P1-S16` caches. |
| **DT-8** | Hermetic Multi-Root Path Overrides | Support `--data-dir` plus optional `--deap-data-dir`, `--dens-data-dir`, `--transfer-dir`, and `--registry-dir` on `samav eval gate1` and `samav eval verify-gate1`. | Matches `.github/workflows/ci.yml` where synthetic DEAP lives under `data/synthetic/` and synthetic DENS/transfer live under `${SMOKE_TMP_DIR}/synthetic/`. |
| **DT-9** | Scope of "Frozen" Guarantee (Manifest Pointer Freeze) | `champion_manifest.json` (and the MLflow `champion_bundle` artifact) freezes **cryptographic SHA-256 pointers and F32 tensor-shape metadata**—not copies of `.safetensors` checkpoints or `teacher_latents.parquet`—to keep registry artifacts under `MAX_ARTIFACT_BYTES` and avoid duplicating DVC-tracked blobs. Immutable archival of the underlying blobs relies on DVC (`dvc push` + Git release tag), and Phase 2 distillation must run `verify_gate1()` (or verify `champion_manifest.json` digests) before training so any mutation/deletion of `data/teacher/deap/<mode>/` is detected immediately. | Resolves `D-2`: explicitly documents what "frozen" guarantees and avoids registry bloat. |
| **DT-10** | Cross-Dataset Caveat When `full_multimodal` Is Selected | Because DENS has `0` EDA channels (`TransferMode = Literal["multimodal", "eeg_only"]`), whenever `selected_champion_mode == "full_multimodal"`, Gate 1 appends a mandatory caveat (`"dens_has_no_eda_channel_validates_multimodal_bridge_only"`) to `deap_to_dens_transfer`, `dens_native_eval`, and `dens_identity_probe` `Gate1CheckItem.caveats` and surfaces it prominently on Page 15. | Resolves `D-3`: makes the `0`-EDA cross-dataset coverage scope explicit in both JSON and UI. |

### 2.2 File Layout & Module Boundaries

| File | Action | Layer / Allowed Imports |
| :--- | :--- | :--- |
| `.gitignore` | Update | Add `data/registry/` |
| `configs/eval/gate1.yaml` | Create | Hydra config inheriting `/eval/default@_here_` |
| `dvc.yaml` | Update | Add `gate1_freeze` stage (`outs: [data/registry/teacher_champion]`) |
| `.github/workflows/ci.yml` | Update | Add synthetic `gate1` dry-run, run, and `verify-gate1` smoke steps |
| `src/samav/config/schema.py` | Update | Add `Gate1CandidateModeChoice` + 12 `gate1_*` fields & invariant checks on `EvalConfig` |
| `src/samav/eval/schemas.py` | Update | Add Gate 1 constants, `gate1_lock_path`, and Pydantic v2 models (pure stdlib + pydantic + `samav.config.schema` + `samav.data.schemas`) |
| `src/samav/eval/verifier.py` | Update | Exclude `"gate1_"` prefix in `compute_eval_config_hash()` |
| `src/samav/eval/gate1.py` | Create | Pure-Python/NumPy/PyArrow aggregator, lineage verifier, freeze writer & 4-gate verifier. **Zero** `torch`, `safetensors`, `scipy`, `sklearn`, `pandas`, `mlflow`, `boto3`, `streamlit`, `plotly`, `hydra`, `omegaconf`, `typer`, `samav.teacher`, `samav.normalization`, `samav.embeddings`. |
| `src/samav/tracking/_mlflow_adapter.py` | Update | Add `register_run_model_version()` via `MlflowClient` (sole `mlflow` importer) |
| `src/samav/tracking/mlflow_client.py` | Update | Extend `TrackingBackend` protocol; add `ChampionRegistrationResult` & `register_champion_teacher()` |
| `src/samav/tracking/__init__.py` | Update | Export `ChampionRegistrationResult` & `register_champion_teacher` |
| `src/samav/cli/eval.py` | Update | Add `gate1` and `verify-gate1` subcommands + Rich renderers |
| `src/samav/ui/gate1_helpers.py` | Create | Pure UI helper module (`StatToken` caching, 3-state loader, upstream readiness matrix, CLI command formatter). **Zero** `streamlit`, `torch`, `safetensors`, `typer`, `hydra`, `mlflow`, `boto3`. |
| `src/samav/ui/pages/15_gate1_freeze.py` | Create | Thin Streamlit Page 15 scorecard & safe offline-default local runner. **Zero** `torch`, `safetensors`, `typer`, `hydra`, `mlflow`, `boto3`. |
| `src/samav/ui/app.py` | Update | Add **15 Gate 1 Freeze** to landing page directory |
| `tests/test_gate1_freeze.py` | Create | Offline unit, tamper, lineage, SQLite MLflow `@champion`, and CLI tests |
| `tests/test_ui_gate1_freeze.py` | Create | `AppTest` offline UI tests (`missing`, `error`, `champion`, `diagnostic_only`, context switch) |
| `tests/test_boundaries.py` | Update | AST + subprocess `sys.modules` probes for `gate1.py`, `gate1_helpers.py`, `15_gate1_freeze.py` + `audit_is_concordant` token quarantine |
| `tests/test_repo_hygiene.py` | Update | Add `data/registry/` to `REQUIRED_GITIGNORE_PATTERNS` and `dummy_ignored_paths` |

> **Reuse Note:** `src/samav/eval/gate1.py` reuses existing helpers directly—`read_bounded_json` (`samav.compute.runtime`), `check_regular_bounded_file`, `check_not_symlink_dir`, `read_bounded_eval_parquet_and_sha256`, `validate_arrow_schema_strict`, `BOOTSTRAP_ARROW_SCHEMA` (`samav.eval._io`), `read_verified_f32_safetensors`, `expected_teacher_tensor_shapes` (`samav.eval._safetensors_infer`), `compute_file_sha256` (`samav.splits.verifier`), `pipeline_lock` (`samav.utils.locking`), `get_git_sha`, `hash_config` (`samav.utils.provenance`), `check_dvc_status` (`samav.data.verifier`), and `mlflow_run`, `register_champion_teacher` (`samav.tracking.mlflow_client`). No duplicate I/O or hashing utilities are introduced.

---

## 3. Configuration & Data Contracts

### 3.1 `EvalConfig` Extensions (`src/samav/config/schema.py`) & `configs/eval/gate1.yaml`

Add type alias:
```python
Gate1CandidateModeChoice = Literal["auto", "multimodal", "full_multimodal"]
```

Add 12 defaulted fields to `EvalConfig` (preserving backwards compatibility with all existing `configs/eval/*.yaml` presets):

```python
gate1_subdir: str = "registry/teacher_champion"
synthetic_gate1_subdir: str = "synthetic/registry/teacher_champion"
gate1_candidate_mode: Gate1CandidateModeChoice = "auto"
gate1_deap_use_r12_equiv_for_full_mm: bool = True
gate1_require_deap_eval: bool = True
gate1_require_dens_native: bool = False
gate1_audit_dens_native: bool = True
gate1_require_transfer: bool = True
gate1_require_identity_probe: bool = True
gate1_mlflow_model_name: str = Field(
    default="samav-teacher-deap",
    pattern=SAFE_IDENTIFIER_PATTERN,
)
gate1_max_manifest_json_bytes: int = Field(default=1_048_576, ge=1024, le=16_777_216)
gate1_max_referenced_checkpoints: int = Field(default=128, ge=1, le=512)
```

Invariants added to `EvalConfig._validate_invariants()`:
1. `_validate_safe_rel_posix_path(self.gate1_subdir, field_name="gate1_subdir")` and `_validate_safe_rel_posix_path(self.synthetic_gate1_subdir, field_name="synthetic_gate1_subdir")` must pass and be distinct (`gate1_norm != synth_gate1_norm`).
2. If `self.gate1_require_dens_native` is `True` and `self.gate1_audit_dens_native` is `False`, raise `ValueError("gate1_require_dens_native=True requires gate1_audit_dens_native=True")`.

`configs/eval/gate1.yaml`:
```yaml
defaults:
  - /eval/default@_here_
  - _self_

gate1_subdir: registry/teacher_champion
synthetic_gate1_subdir: synthetic/registry/teacher_champion
gate1_candidate_mode: auto
gate1_deap_use_r12_equiv_for_full_mm: true
gate1_require_deap_eval: true
gate1_require_dens_native: false
gate1_audit_dens_native: true
gate1_require_transfer: true
gate1_require_identity_probe: true
gate1_mlflow_model_name: samav-teacher-deap
gate1_max_manifest_json_bytes: 1048576
gate1_max_referenced_checkpoints: 128
```

#### Config Hashing Contract
- `compute_eval_config_hash(eval_cfg)` in `src/samav/eval/verifier.py`:
  - Filter keys with `if not k.startswith(("transfer_", "probe_", "gate1_"))`.
  - Contract test verifies `compute_eval_config_hash` is invariant to mutating any `gate1_*` field.
- `compute_gate1_config_hash(eval_cfg: EvalConfig) -> str` in `src/samav/eval/gate1.py`:
  - Canonical SHA-256 over sorted JSON (`separators=(",", ":")`) of all `gate1_*` fields plus `("primary_metric", "bootstrap_gating_targets", "gating_checkpoints", "concordance_enabled", "concordance_metric", "concordance_min_delta", "concordance_gating_targets", "concordance_aggregation", "concordance_require_ci_low_positive", "metric_verify_atol")`.

### 3.2 Pydantic v2 Schemas (`src/samav/eval/schemas.py`)

Constants & lock helper:
```python
CHAMPION_MANIFEST_FILENAME: Final[str] = "champion_manifest.json"
GATE1_REPORT_FILENAME: Final[str] = "gate1_report.json"
GATE1_EXPECTED_FILES: Final[frozenset[str]] = frozenset(
    {CHAMPION_MANIFEST_FILENAME, GATE1_REPORT_FILENAME}
)

Gate1CheckName = Literal[
    "deap_primary_eval",
    "dens_native_eval",
    "deap_to_dens_transfer",
    "deap_identity_probe",
    "dens_identity_probe",
    "cross_story_lineage_parity",
]
GATE1_CHECK_ORDER: Final[tuple[Gate1CheckName, ...]] = (
    "deap_primary_eval",
    "dens_native_eval",
    "deap_to_dens_transfer",
    "deap_identity_probe",
    "dens_identity_probe",
    "cross_story_lineage_parity",
)
FreezeBundleStatus = Literal["champion", "diagnostic_only"]


def gate1_lock_path(registry_dir: Path) -> Path:
    """Return sibling lockfile path outside registry_dir so registry_dir stays orphan-free."""
    return registry_dir.parent / f".{registry_dir.name}.gate1.lock"
```

Safe relative POSIX path validation: promote `_validate_safe_rel_posix_path` in `src/samav/config/schema.py` to public `validate_safe_rel_posix_path(value: str, *, field_name: str) -> str` (adding `max_length=256`, drive-colon `":"`, and `"."` segment rejection) and import/reuse it in `src/samav/eval/schemas.py` (single source of truth; no duplicate validator).

#### Self-Contained Upstream Teacher Readers (`extra="ignore"`, no `samav.teacher` import)
- **`UpstreamChampionModalityProvenance`**: `modality: Modality`, `encoder_name: EncoderName`, `embedding_dim: int = Field(ge=1)`, `norm_audit_config_hash: str` (SHA-256), `encoder_config_hash: str` (SHA-256), `input_parquet_sha256: str` (SHA-256), `fold_stats_sha256: str` (SHA-256), `apply_subject_baseline_centering: bool`, `apply_fold_local_zscore: bool`, `fold_calibration_subset: FoldCalibrationSubset`.
- **`UpstreamChampionFoldRecord`**: `protocol: SplitProtocol`, `fold_id: int = Field(ge=0)`, `fold_seed: int = Field(ge=0)`, `n_train_windows: int = Field(ge=1)`, `n_val_windows: int = Field(ge=1)`, `n_test_windows: int = Field(ge=1)`, `vk_epoch: int = Field(ge=1)`, `final_epoch: int = Field(ge=1)`, `vk_checkpoint_rel_path: str`, `vk_checkpoint_sha256: str`, `final_checkpoint_rel_path: str`, `final_checkpoint_sha256: str`, `pos_weight_valence: float = Field(gt=0.0, allow_inf_nan=False)`, `pos_weight_arousal: float = Field(gt=0.0, allow_inf_nan=False)`.
- **`UpstreamChampionTeacherAudit`**: `dataset: str`, `mode: TeacherMode`, `model_name: TeacherModelName`, `trainer: TeacherTrainerName`, `modalities: tuple[Modality, ...]`, `modality_provenance: dict[Modality, UpstreamChampionModalityProvenance]`, `latent_dim: int = Field(ge=4, le=1024)`, `proj_dim: int = Field(ge=4, le=1024)`, `param_count: int = Field(ge=1)`, `seed: int = Field(ge=0)`, `is_synthetic: bool`, `n_subjects: int = Field(ge=1)`, `n_windows: int = Field(ge=1)`, `teacher_config_hash: str`, `manifest_sha256: str`, `window_ids_sha256: str`, `split_sha256_by_protocol: dict[SplitProtocol, str]`, `oof_sha256: str`, `latents_sha256: str`, `fold_records: tuple[UpstreamChampionFoldRecord, ...]`, `passed: bool`.
  - *Contract/Drift Test:* `test_gate1_freeze.py` validates a live `TeacherAuditReport` (from synthetic pipeline) through `UpstreamChampionTeacherAudit.model_validate(report.model_dump(mode="json"))` so any upstream field drift is caught immediately.

#### Persisted Freeze Bundle Schemas (`strict=True, extra="forbid", frozen=True, validate_default=True`)

1. **`FrozenModalityRecord`**:
   - `modality: Modality`
   - `encoder_name: EncoderName`
   - `embedding_dim: int = Field(ge=1, le=4096)`
   - `encoder_config_hash: str` (`SHA256_HEX_PATTERN`)
   - `norm_audit_config_hash: str` (`SHA256_HEX_PATTERN`)
   - `apply_subject_baseline_centering: bool`
   - `apply_fold_local_zscore: bool`
   - `fold_calibration_subset: FoldCalibrationSubset`
   - `input_parquet_rel_path: str` (safe POSIX relative path anchored to `deap_data_dir`)
   - `input_parquet_sha256: str` (`SHA256_HEX_PATTERN`)
   - `fold_stats_rel_path: str`
   - `fold_stats_sha256: str` (`SHA256_HEX_PATTERN`)
   - `normalization_audit_rel_path: str`
   - `normalization_audit_sha256: str` (`SHA256_HEX_PATTERN`)

2. **`FrozenFoldCheckpointRecord`**:
   - `protocol: SplitProtocol`, `fold_id: int = Field(ge=0)`, `fold_seed: int = Field(ge=0)`
   - `n_train_windows: int = Field(ge=1)`, `n_val_windows: int = Field(ge=1)`, `n_test_windows: int = Field(ge=1)`
   - `vk_epoch: int = Field(ge=1)`, `final_epoch: int = Field(ge=1)` (validator: `vk_epoch <= final_epoch`)
   - `pos_weight_valence: float = Field(gt=0.0, allow_inf_nan=False)`
   - `pos_weight_arousal: float = Field(gt=0.0, allow_inf_nan=False)`
   - `vk_checkpoint_rel_path: str` (must end with `".safetensors"`)
   - `vk_checkpoint_sha256: str` (`SHA256_HEX_PATTERN`)
   - `final_checkpoint_rel_path: str` (must end with `".safetensors"`)
   - `final_checkpoint_sha256: str` (`SHA256_HEX_PATTERN`)

3. **`ChampionTeacherManifest`** (`champion_manifest.json` — **zero** reference to `gate1_report.json`):
   - `schema_version: Literal["1.0"] = "1.0"`
   - `dataset: Literal["deap"] = "deap"`
   - `champion_mode: EvalCandidateMode`
   - `model_name: TeacherModelName`
   - `trainer: TeacherTrainerName`
   - `is_synthetic: bool`
   - `status: FreezeBundleStatus`
   - `selection_mode_requested: Gate1CandidateModeChoice`
   - `selection_reason: str = Field(min_length=1, max_length=512)`
   - `modalities: tuple[Modality, ...]`
   - `latent_dim: int = Field(ge=4, le=1024)`
   - `proj_dim: int = Field(ge=4, le=1024)`
   - `param_count: int = Field(ge=1)`
   - `n_subjects: int = Field(ge=2)`
   - `n_windows: int = Field(ge=2)`
   - `seed: int = Field(ge=0)`
   - `teacher_config_hash: str` (`SHA256_HEX_PATTERN`)
   - `window_ids_sha256: str` (`SHA256_HEX_PATTERN`)
   - `manifest_rel_path: str`, `manifest_sha256: str`
   - `split_rel_paths_by_protocol: dict[SplitProtocol, str]`, `split_sha256_by_protocol: dict[SplitProtocol, str]`
   - `teacher_audit_rel_path: str`, `teacher_audit_sha256: str`
   - `oof_predictions_rel_path: str`, `oof_predictions_sha256: str`
   - `teacher_latents_rel_path: str`, `teacher_latents_sha256: str`
   - `modality_records: dict[Modality, FrozenModalityRecord]`
   - `fold_checkpoints: tuple[FrozenFoldCheckpointRecord, ...]` (sorted canonically by `(protocol, fold_id)`, unique keys)
   - `generated_at_utc: str = Field(min_length=1, max_length=64)`
   - `git_sha: str = Field(min_length=1, max_length=64)`
   - `config_hash: str` (`SHA256_HEX_PATTERN`)
   - `gate1_config_hash: str` (`SHA256_HEX_PATTERN`)
   - *Model validators:*
     - `set(self.modality_records.keys()) == set(self.modalities)`
     - `self.champion_mode == "multimodal"` implies `self.modalities == ("eeg", "ppg")` and `self.model_name == "multimodal_teacher"`; `"full_multimodal"` implies `("eeg", "ppg", "eda")` and `"full_multimodal_teacher"`.
     - `set(self.split_rel_paths_by_protocol.keys()) == set(EVAL_PROTOCOLS)` and `set(self.split_sha256_by_protocol.keys()) == set(EVAL_PROTOCOLS)`.
     - `self.is_synthetic == True` forbids `self.status == "champion"`.
     - Every `*_rel_path` passes `validate_safe_rel_posix_path`.
     - `fold_checkpoints` is non-empty and strictly sorted by `(r.protocol, r.fold_id)`.

4. **`Gate1CheckItem`**:
   - `name: Gate1CheckName`
   - `required: bool`
   - `evaluated: bool`
   - `integrity_passed: bool`
   - `passed: bool`
   - `summary_metric: float | None = Field(default=None, allow_inf_nan=False)`
   - `detail: str = Field(min_length=1, max_length=512)`
   - `caveats: tuple[str, ...] = Field(default=(), max_length=16)` (each caveat `1..256` chars)
   - `source_audit_rel_path: str | None = Field(default=None, max_length=256)`
   - `source_audit_sha256: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)`

5. **`Gate1Report`** (`gate1_report.json` — commit marker written last):
   - `schema_version: Literal["1.0"] = "1.0"`
   - `selection_mode_requested: Gate1CandidateModeChoice`
   - `selected_champion_mode: EvalCandidateMode`
   - `selection_reason: str = Field(min_length=1, max_length=512)`
   - `candidate_mean_primary_metric_by_mode: dict[EvalCandidateMode, float]` (all finite floats in `[0.0, 1.0]`)
   - `candidate_deap_gate_passed_by_mode: dict[EvalCandidateMode, bool]`
   - `marginal_eda_lift_summary: str | None = Field(default=None, max_length=512)`
   - `is_synthetic: bool`
   - `trainer: TeacherTrainerName`
   - `status: FreezeBundleStatus`
   - `checks: tuple[Gate1CheckItem, ...]` (exact 6 items in `GATE1_CHECK_ORDER`)
   - `required_checks_passed: int = Field(ge=0, le=6)`
   - `required_checks_total: int = Field(ge=1, le=6)`
   - `gate1_overall_passed: bool`
   - `lineage_parity_passed: bool`
   - `lineage_errors: tuple[str, ...] = Field(default=(), max_length=64)` (bounded; if more than 63 errors occur, retain first 63 plus `"... (+N more lineage errors)"`)
   - `champion_manifest_sha256: str` (`SHA256_HEX_PATTERN`)
   - `deap_manifest_sha256: str` (`SHA256_HEX_PATTERN`)
   - `dens_manifest_sha256: str | None = Field(default=None, pattern=SHA256_HEX_PATTERN)`
   - `generated_at_utc: str = Field(min_length=1, max_length=64)`
   - `git_sha: str = Field(min_length=1, max_length=64)`
   - `config_hash: str` (`SHA256_HEX_PATTERN`)
   - `gate1_config_hash: str` (`SHA256_HEX_PATTERN`)
   - `cache_hit: bool = False`
   - `elapsed_sec: float = Field(gt=0.0, allow_inf_nan=False)`
   - `dvc_status: DvcStatus`
   - `mlflow_run_id: str | None = Field(default=None, max_length=128)`
   - `mlflow_model_name: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)`
   - `mlflow_model_version: str | None = Field(default=None, pattern=r"^[1-9][0-9]*$")`
   - `mlflow_alias: ModelAlias | None = None`
   - `passed: bool`
   - `errors: tuple[str, ...] = ()`
   - `warnings: tuple[str, ...] = ()`
   - *Model validators:*
     - `tuple(c.name for c in self.checks) == GATE1_CHECK_ORDER`.
     - `required_checks_total == sum(1 for c in self.checks if c.required)` and `required_checks_passed == sum(1 for c in self.checks if c.required and c.passed)`.
     - `gate1_overall_passed == (self.lineage_parity_passed and self.required_checks_passed == self.required_checks_total)`.
     - `expected_status: FreezeBundleStatus = "champion" if (self.gate1_overall_passed and not self.is_synthetic and self.passed) else "diagnostic_only"`; assert `self.status == expected_status`.
     - If `self.mlflow_alias == "champion"` and `self.status != "champion"`, raise `ValueError("mlflow_alias='champion' is forbidden unless status == 'champion'")`.
     - `selected_champion_mode` must be in both `candidate_mean_primary_metric_by_mode` and `candidate_deap_gate_passed_by_mode`.

6. **`Gate1DryRunPlan`** & **`Gate1VerificationResult`**:
   - `Gate1DryRunPlan`: `selection_mode_requested`, `selected_champion_mode`, `selection_reason`, `is_synthetic`, `trainer`, `deap_data_dir: StrictPath`, `dens_data_dir: StrictPath`, `transfer_dir: StrictPath`, `registry_dir: StrictPath`, `upstream_audits_found: dict[str, bool]`, `expected_frozen_checkpoints: int = Field(ge=1)`, `would_pass_gate1: bool`, `would_freeze_status: FreezeBundleStatus`, `would_register_mlflow_champion: bool`, `warnings: tuple[str, ...] = ()`.
   - `Gate1VerificationResult`: `passed: bool`, `registry_dir: StrictPath`, `is_synthetic: bool`, `selected_champion_mode: EvalCandidateMode | None = None`, `status: FreezeBundleStatus | None = None`, `gate1_overall_passed: bool | None = None`, `verified_checkpoint_count: int = Field(ge=0)`, `verified_artifact_count: int = Field(ge=0)`, `dvc_status: DvcStatus`, `report: Gate1Report | None = None`, `manifest: ChampionTeacherManifest | None = None`, `errors: tuple[str, ...] = ()`, `warnings: tuple[str, ...] = ()`.

---

## 4. Core Engine Design (`src/samav/eval/gate1.py`)

### 4.1 Public API & Signatures (Strict `mypy` Compliant)

```python
class Gate1PipelineRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    config: SamavConfig
    candidate_mode: Gate1CandidateModeChoice | None = None
    expected_trainer: TeacherTrainerName | None = None
    freeze: bool = False
    allow_diagnostic_freeze: bool = False
    synthetic: bool = False
    strict_full: bool = False
    force: bool = False
    skip_cloud: bool = False
    skip_dvc: bool = False
    data_dir: StrictPath | None = None
    deap_data_dir: StrictPath | None = None
    dens_data_dir: StrictPath | None = None
    transfer_dir: StrictPath | None = None
    registry_dir: StrictPath | None = None
    repo_path: StrictPath | None = None


@dataclass(frozen=True, slots=True)
class Gate1Paths:
    deap_data_dir: Path
    dens_data_dir: Path
    deap_processed_dir: Path
    deap_splits_dir: Path
    deap_normalized_root: Path
    deap_teacher_root: Path
    deap_eval_multimodal_dir: Path
    deap_eval_full_multimodal_dir: Path
    deap_identity_probe_dir: Path
    dens_eval_multimodal_dir: Path
    dens_identity_probe_dir: Path
    transfer_dir: Path
    registry_dir: Path

    @property
    def manifest_path(self) -> Path:
        return self.registry_dir / CHAMPION_MANIFEST_FILENAME

    @property
    def report_path(self) -> Path:
        return self.registry_dir / GATE1_REPORT_FILENAME


@dataclass(frozen=True, slots=True)
class Gate1ArtifactPaths:
    manifest_path: Path
    report_path: Path | None = None


def resolve_gate1_paths(
    *,
    config: SamavConfig,
    synthetic: bool = False,
    data_dir: Path | None = None,
    deap_data_dir: Path | None = None,
    dens_data_dir: Path | None = None,
    transfer_dir: Path | None = None,
    registry_dir: Path | None = None,
) -> Gate1Paths: ...

def compute_gate1_config_hash(eval_cfg: EvalConfig) -> str: ...
def plan_gate1_dry_run(request: Gate1PipelineRequest) -> Gate1DryRunPlan: ...
def run_gate1_pipeline(
    request: Gate1PipelineRequest,
    *,
    tracking_backend: TrackingBackend | None = None,
) -> Gate1Report: ...
def evaluate_gate1_dir(
    *,
    paths: Gate1Paths,
    config: SamavConfig,
    candidate_mode: Gate1CandidateModeChoice | None = None,
    expected_trainer: TeacherTrainerName | None = None,
    synthetic: bool = False,
    strict_full: bool = False,
    check_dvc: bool = True,
    candidate_report: Gate1Report | None = None,
    candidate_manifest: ChampionTeacherManifest | None = None,
    artifact_paths: Gate1ArtifactPaths | None = None,
) -> Gate1VerificationResult: ...
def verify_gate1(
    *,
    config: SamavConfig,
    candidate_mode: Gate1CandidateModeChoice | None = None,
    expected_trainer: TeacherTrainerName | None = None,
    synthetic: bool = False,
    strict_full: bool = False,
    check_dvc: bool = True,
    data_dir: Path | None = None,
    deap_data_dir: Path | None = None,
    dens_data_dir: Path | None = None,
    transfer_dir: Path | None = None,
    registry_dir: Path | None = None,
) -> Gate1VerificationResult: ...
```

### 4.2 Candidate Selection & DEAP Primary Evaluation (Option 1A)

For each candidate mode `m` evaluated (`"multimodal"` always required when `candidate_mode in ("auto", "multimodal")`; `"full_multimodal"` required when `candidate_mode == "full_multimodal"`, and loaded when `candidate_mode == "auto"` iff `deap_eval_full_multimodal_dir.exists()`):

1. **Tamper-Safe Presence Check (`"auto"` mode):**
   - If `deap_eval_full_multimodal_dir.is_symlink()`, raise `EvaluationError` immediately.
   - If `deap_eval_full_multimodal_dir.exists()`: read and strictly validate `eval_audit.json` (`passed == True`, `dataset == "deap"`, `candidate_mode == "full_multimodal"`, `is_synthetic == request.synthetic`) and `bootstrap_comparisons.parquet` (SHA-256 == `report.bootstrap_parquet_sha256`, exact `BOOTSTRAP_ARROW_SCHEMA`, row count match). Any failure raises `EvaluationError` (never silently falls back).
   - If `not deap_eval_full_multimodal_dir.exists()`: record `selection_reason` noting fallback to `"multimodal"` because `full_multimodal` eval directory is absent.
2. **R1.2-Parity DEAP Gate Evaluation (`gate1_deap_use_r12_equiv_for_full_mm == True`):**
   - *Verified Concordance Semantic (`D-4`):* Live `evaluate_gate1_concordance()` (`src/samav/eval/concordance.py:690-697`) evaluates concordance strictly on the candidate model (`row.model_name == eval_cfg.candidate_model_name`, i.e., concordant vs. discordant trials for that model alone—no reference-model coupling), and `configs/eval/full_multimodal.yaml` inherits all concordance settings from `/eval/default@_here_`. Before accepting `eval_report.gate1_concordance_passed`, `gate1.py` verifies parity between `eval_report` and active `eval_cfg` on `(primary_metric, bootstrap_gating_targets, gating_checkpoints, concordance_enabled, concordance_metric, concordance_min_delta, concordance_gating_targets, concordance_aggregation, concordance_require_ci_low_positive)`.
   - Compute expected counts dynamically from config (never hardcoded):
     - `expected_cells = len(EVAL_PROTOCOLS) * len(eval_cfg.gating_checkpoints) * len(eval_cfg.bootstrap_gating_targets)` (default `3 × 2 × 2 = 12`).
     - `r12_ref_models = {"eeg_only_teacher", eval_cfg.reference_classical_model}` (`2` references).
     - `expected_r12_slices = expected_cells * len(r12_ref_models)` (default `24`).
   - For `"multimodal"`: `deap_gate_passed = eval_report.gate1_overall_passed`.
   - For `"full_multimodal"`:
     - Filter `bootstrap_comparisons.parquet` rows where `candidate_model == "full_multimodal_teacher"`, `metric == eval_cfg.primary_metric`, `checkpoint_type in eval_cfg.gating_checkpoints`, `target in eval_cfg.bootstrap_gating_targets`, and `reference_model in r12_ref_models`.
     - Assert exact `expected_r12_slices` rows (raising `EvaluationError` on count mismatch).
     - `r12_boot_passed = all(row.passed for row in r12_rows)`.
     - `deap_gate_passed = (r12_boot_passed and eval_report.gate1_concordance_passed)` when `gate1_deap_use_r12_equiv_for_full_mm` is `True`, else `eval_report.gate1_overall_passed`.
     - Extract the `expected_cells` head-to-head rows where `reference_model == "multimodal_teacher"` to format `marginal_eda_lift_summary` (e.g., `"vs multimodal: 4/12 CI>0, mean delta=+0.0142, arousal mean=+0.0231, valence mean=+0.0053"`).
3. **`mean_gated_primary_metric` Calculation (`expected_cells` unique cells):**
   - Group candidate rows by `(protocol, checkpoint_type, target)` for `metric == eval_cfg.primary_metric`, `checkpoint_type in eval_cfg.gating_checkpoints`, `target in eval_cfg.bootstrap_gating_targets`.
   - Assert exact `expected_cells` unique cells and verify all duplicate reference rows for each cell agree on `candidate_score` within `eval_cfg.metric_verify_atol`.
   - Take the unweighted arithmetic mean across the `expected_cells` unique cells.
4. **Deterministic `"auto"` Tie-Breaker:**
   - Compare `full_mm_rank = (full_mm_passed, full_mm_mean)` vs. `mm_rank = (mm_passed, mm_mean)`.
   - Select `"full_multimodal"` iff:
     - `full_mm_passed and not mm_passed`, OR
     - `full_mm_passed == mm_passed and (full_mm_mean - mm_mean) > eval_cfg.metric_verify_atol`.
   - Otherwise select `"multimodal"` (preferring parsimonious 2-modality on exact/within-`atol` ties).

### 4.3 Cross-Story Cryptographic Lineage & Frozen File Verification

All lineage discrepancies are appended to `lineage_errors: list[str]` (never silently ignored), causing `cross_story_lineage_parity.passed = False` and `lineage_parity_passed = False`:

1. **Environment & Trainer Parity:**
   - All loaded audits must satisfy `passed == True` and `is_synthetic == request.synthetic`.
   - `deap_teacher_champion.trainer == deap_teacher_multimodal.trainer == deap_teacher_eeg_only.trainer == deap_id_probe.trainer`, plus `== transfer_audit.trainer` (when audited), `== dens_id_probe.trainer` (when audited), and `== expected_trainer` (when supplied).
2. **DEAP Intra-Dataset Lineage:**
   - `manifest_sha256` identical across `deap_teacher_champion`, `deap_teacher_multimodal`, `deap_teacher_eeg_only`, `deap_eval`, `deap_id_probe`, and `transfer_audit.source_manifest_sha256` (when audited).
   - `split_sha256_by_protocol` identical across `deap_teacher_champion`, `deap_teacher_multimodal`, `deap_teacher_eeg_only`, `deap_eval`, and `deap_id_probe`.
   - `teacher_audit.json` file SHA-256 parity:
     - `sha256(deap/<champion_mode>/teacher_audit.json) == deap_eval.candidate_teacher_audit_sha256 == deap_id_probe.teacher_audit_sha256_by_mode[champion_mode]`.
     - `sha256(deap/eeg_only/teacher_audit.json) == deap_eval.reference_teacher_audit_sha256_by_mode["eeg_only"] == deap_id_probe.teacher_audit_sha256_by_mode["eeg_only"]`.
     - If `champion_mode == "full_multimodal"`: `sha256(deap/multimodal/teacher_audit.json) == deap_eval.reference_teacher_audit_sha256_by_mode["multimodal"] == deap_id_probe.teacher_audit_sha256_by_mode["multimodal"]`, and for `m in ("eeg", "ppg")`, `deap_teacher_champion.modality_provenance[m]` matches `deap_teacher_multimodal.modality_provenance[m]` on `(encoder_name, embedding_dim, encoder_config_hash, input_parquet_sha256, fold_stats_sha256, norm_audit_config_hash)`.
   - `oof_sha256` & `latents_sha256` parity against disk files and `deap_eval.candidate_oof_sha256` / `deap_id_probe.teacher_latents_sha256_by_mode[champion_mode]`.
3. **DEAP → DENS Transfer Bridge Parity (when transfer is required or audited):**
   - `transfer_audit.source_dataset == "deap"` and `transfer_audit.target_dataset == "dens"`.
   - `transfer_audit.source_teacher_audit_sha256_by_mode["multimodal"] == sha256(deap/multimodal/teacher_audit.json)` and `transfer_audit.source_teacher_audit_sha256_by_mode["eeg_only"] == sha256(deap/eeg_only/teacher_audit.json)`.
   - For `m in ("eeg", "ppg")`: `transfer_audit.modality_parity[m]` matches `deap_teacher_champion.modality_provenance[m]` on `(encoder_name, embedding_dim, encoder_config_hash)` and `source_fold_stats_sha256 == fold_stats_sha256`.
4. **DENS Cross-Story Parity (when ≥2 DENS artifacts are audited):**
   - `dens_manifest_sha256` identical across audited `{dens_eval.manifest_sha256, dens_id_probe.manifest_sha256, transfer_audit.target_manifest_sha256}`.
   - When both `dens_eval` and `dens_id_probe` are audited: identical `split_sha256_by_protocol`, `dens_eval.candidate_teacher_audit_sha256 == dens_id_probe.teacher_audit_sha256_by_mode["multimodal"]`, and `dens_eval.reference_teacher_audit_sha256_by_mode["eeg_only"] == dens_id_probe.teacher_audit_sha256_by_mode["eeg_only"]`.
   - When both `transfer_audit` and `dens_id_probe` are audited and share `(m, encoder_name)`: `transfer_audit.target_embedding_audit_sha256_by_modality[m] == dens_id_probe.modality_provenance[m].embedding_audit_sha256`.
5. **Deep Frozen Artifact & `.safetensors` Verification (Champion Bundle):**
   - Check `len(fold_records) * 2 <= eval_cfg.gate1_max_referenced_checkpoints`.
   - Track cumulative bytes hashed across all referenced artifacts and enforce a hard ceiling (`gate1_max_referenced_checkpoints * transfer_max_checkpoint_bytes + 8 * max_parquet_bytes`) to bound memory/I/O (`< 0.5 s` on synthetic, `< 3 s` on full DEAP+DENS real artifacts).
   - Verify SHA-256 on disk for: `manifest.parquet`, `splits/{loso,lso,bi_disjoint}.parquet`, `teacher_audit.json`, `oof_predictions.parquet`, `teacher_latents.parquet`, per-modality input Parquet (`window_embeddings[_centered].parquet`), `fold_stats.parquet`, and `normalization_audit.json`.
   - Compute `expected_shapes = expected_teacher_tensor_shapes(champion.modalities, modality_dims, proj_dim=champion.proj_dim, latent_dim=champion.latent_dim)`.
   - For every fold checkpoint (`vk` and `final`): assert `.safetensors` suffix, path containment inside `deap_data_dir`, non-symlink chain, and invoke `read_verified_f32_safetensors(ckpt_path, expected_sha256=..., max_bytes=eval_cfg.transfer_max_checkpoint_bytes, expected_shapes=expected_shapes, trusted_root=paths.deap_data_dir)`.
   - Normalize every path to `path.resolve().relative_to(paths.deap_data_dir.resolve()).as_posix()`.
   - When `selected_champion_mode != "multimodal"`, append mandatory caveat `"dens_has_no_eda_channel_validates_multimodal_bridge_only"` to `deap_to_dens_transfer`, `dens_native_eval`, and `dens_identity_probe` `Gate1CheckItem.caveats` (`D-3`).

### 4.4 Concurrency, Crash-Residue Sweep, 3-Phase Commit-Before-Alias & 4-Gate Verifier

1. **Locking & Stale Crash-Residue Sweep (`D-8`):**
   - Acquire `pipeline_lock(gate1_lock_path(paths.registry_dir), timeout_seconds=lock_timeout, stale_ttl_seconds=stale_lock_ttl, warnings=warnings, error_cls=EvaluationError)` where `lock_timeout` and `stale_lock_ttl` reuse `config.normalization.lock_timeout_seconds` / `stale_lock_ttl_seconds` (fallback `30` / `600` if `config.normalization` is None).
   - Immediately upon acquiring the lock, sweep any orphaned `.tmp_gate1_*` or `.bak_gate1_*` sibling directories in `paths.registry_dir.parent` whose `mtime` is older than `stale_lock_ttl` seconds (non-symlink check before `shutil.rmtree`, recording recovered directories in `warnings`).
2. **Staleness-Proof Cache Hit & Idempotent Cached-Bundle Promotion (`D-5`):**
   - If `not request.force` and `paths.report_path.is_file()` and `paths.manifest_path.is_file()`:
     - Run `evaluate_gate1_dir(..., check_dvc=False)`.
     - Cache hits iff `ver.passed`, `ver.report.gate1_config_hash == expected_gate1_config_hash`, `ver.report.selection_mode_requested == effective_candidate_mode`, and every upstream audit SHA-256 matches live disk.
     - If `request.freeze and request.skip_cloud and not request.synthetic`: append prominent warning (`--freeze requested with skip_cloud=True; local bundle written without MLflow @champion registration`).
     - If `request.freeze and ver.report.status == "champion" and ver.report.mlflow_alias != "champion" and not request.skip_cloud and not request.synthetic`:
       1. Open a new `mlflow_run` (`run_name=f"gate1-promote-{ver.report.selected_champion_mode}"`), log `g1.*` metrics, and upload the committed `paths.manifest_path` to `artifact_path="champion_bundle"`.
       2. Call `register_champion_teacher(...)` to register `samav-teacher-deap` and bind `@champion`.
       3. Write updated `Gate1Report` (with `mlflow_run_id`, `mlflow_model_name`, `mlflow_model_version`, `mlflow_alias="champion"`, `cache_hit=True`) to a sibling temp file `paths.registry_dir.parent / f".tmp_gate1_report_{os.getpid()}_{time.time_ns()}.json"`, atomically replace `os.replace(tmp_report, paths.report_path)` (cleaning up `tmp_report` in `finally:`), re-run 4-gate `evaluate_gate1_dir(..., check_dvc=False)` to confirm post-rewrite integrity, and upload committed `paths.report_path` to `champion_bundle` before closing the run.
     - If `ver.report.mlflow_alias == "champion"` already, return immediately as a cache hit (**no double registration** on repeated `--freeze`).
3. **Three-Phase Commit-Before-Alias Flow (`D-1`):**
   - **Phase 1 — Local Stage, 4-Gate Verify & Atomic Swap (Zero MLflow Mutation):**
     - Create temp staging dir `paths.registry_dir.parent / f".tmp_gate1_{os.getpid()}_{time.time_ns()}"`.
     - Write `staged_manifest = staging_dir / CHAMPION_MANIFEST_FILENAME` and compute `champion_manifest_sha256`.
     - If `request.freeze and request.skip_cloud and not request.synthetic`: append prominent warning (`--freeze requested with skip_cloud=True; local bundle written without MLflow @champion registration`).
     - Build initial `candidate_report` (`mlflow_run_id=None`, `mlflow_model_name=None`, `mlflow_model_version=None`, `mlflow_alias=None`) and write `staged_report = staging_dir / GATE1_REPORT_FILENAME`.
     - Run 4-gate `evaluate_gate1_dir(..., candidate_report=candidate_report, candidate_manifest=candidate_manifest, artifact_paths=Gate1ArtifactPaths(manifest_path=staged_manifest, report_path=staged_report), check_dvc=False)` **before** swapping. If `not ver.passed`, raise `EvaluationError` without touching live `registry_dir` or MLflow.
     - Atomic backup/swap of `paths.registry_dir`: back up existing `registry_dir` to `.bak_gate1_*`, move `staging_dir` into `registry_dir` (`champion_manifest.json` present alongside `gate1_report.json`), restore backup on failure, and delete backup + staging in `finally:`.
   - **Phase 2 — MLflow Tracking Run & Version Creation (No Alias Yet):**
     - When `not request.skip_cloud`:
       - Open `mlflow_run(TrackedRunRequest(...), backend=tracking_backend)` (`experiment_name = eval_cfg.mlflow_experiment_name`, `run_name = f"gate1-{selected_champion_mode}"`, tags `{"stage": "gate1_freeze", "champion_mode": selected_champion_mode, "is_synthetic": str(request.synthetic).lower()}`).
       - Log bounded `g1.*` metrics (`g1.overall_passed`, `g1.lineage_passed`, `g1.req_passed`, `g1.req_total`, `g1.deap_auroc_mean`, `g1.frozen_ckpts`).
       - Upload committed `paths.manifest_path` to `artifact_path="champion_bundle"`.
       - If `request.freeze and status == "champion"`: call `register_run_model_version(...)` to create `mlflow_model_version` **without** binding `@champion` yet.
   - **Phase 3 — Bind `@champion` Alias Last & Atomic Report Rewrite:**
     - If `request.freeze and status == "champion"` and Phase 2 succeeded:
       - Call `register_champion_teacher(...)` / `set_registered_model_alias(model_name, "champion", version)` as the **final irreversible step**.
       - *Alias-Bind Failure Policy:* If alias binding raises `TrackingError`, the committed local bundle remains valid on disk with `mlflow_alias=None`; the error propagates loudly (`exit 1`), and re-running `samav eval gate1 --freeze` hits the cached-bundle promotion path (§4.4 step 2) to retry cleanly.
     - Atomically rewrite `paths.report_path` (temp file + `os.replace`) with the finalized `mlflow_run_id`, `mlflow_model_name`, `mlflow_model_version`, `mlflow_alias`, and any non-fatal tracking `warnings`, re-verify via 4-gate `evaluate_gate1_dir(..., check_dvc=False)`, and upload committed `paths.report_path` to `artifact_path="champion_bundle"` before closing the MLflow run.
     - *Error Policy:* When `request.freeze` is `True` and `status == "champion"`, any MLflow failure in Phase 2/3 raises `TrackingError` (`exit 1`). When `not request.freeze` (or `status == "diagnostic_only"`), unreachable MLflow server errors are downgraded to `warnings.append(...)` and persisted in `gate1_report.json` (consistent with P1-S12–P1-S16).
   - Run post-commit `check_dvc_status(paths.registry_dir, ...)` when `not request.skip_dvc`.
4. **4-Gate Read-Only Verifier (`evaluate_gate1_dir` / `verify_gate1`):**
   - **Gate 1 (Structure, Hygiene & Schema):** No symlink hierarchy on `registry_dir` or parents; exact file set `GATE1_EXPECTED_FILES` (zero orphans on live dir); bounded JSON reads (`gate1_max_manifest_json_bytes`) into `ChampionTeacherManifest` and `Gate1Report`; `report.champion_manifest_sha256 == sha256(champion_manifest.json)`; `report.passed == True` on live dir.
   - **Gate 2 (Config, Selection & Verdict Parity):** Re-runs upstream audit loading, candidate selection, and 6-item Gate 1 checklist rollup; verifies `selected_champion_mode`, `gate1_config_hash`, `checks`, `gate1_overall_passed`, `status`, and `mlflow_alias` guardrail parity.
   - **Gate 3 (Cross-Story Lineage Parity):** Re-verifies full DEAP + DENS cross-story SHA-256 lineage graph (§4.3) against live upstream audits.
   - **Gate 4 (Frozen Phase 2 Bundle Integrity):** Re-verifies every `*_rel_path` in `champion_manifest.json` against disk SHA-256 digests and every `.safetensors` fold checkpoint via `read_verified_f32_safetensors` + `expected_teacher_tensor_shapes`, plus optional `check_dvc_status`.

---

## 5. MLflow 3.x `@champion` Registry Adapter (`src/samav/tracking/`)

### 5.1 Protocol & Adapter Extension

In `src/samav/tracking/mlflow_client.py` (`TrackingBackend`):
```python
def register_run_model_version(
    self,
    model_name: str,
    run_id: str,
    artifact_subpath: str,
    *,
    tags: Mapping[str, str] | None = None,
    description: str | None = None,
) -> str: ...
```

In `src/samav/tracking/_mlflow_adapter.py` (`MlflowTrackingBackend`):
- Inside `_scoped_http_timeout(self._timeout_seconds)`:
  1. Ensure registered model exists: try `self._client.get_registered_model(model_name)`; on `MlflowException` with `exc.error_code == "RESOURCE_DOES_NOT_EXIST"`, call `self._client.create_registered_model(name=model_name, description=description)` and treat `RESOURCE_ALREADY_EXISTS` as success (race-safe concurrent registration, `D-8`).
  2. Fetch `run = self._client.get_run(run_id)`.
  3. Construct `source = f"{str(run.info.artifact_uri).rstrip('/')}/{artifact_subpath.lstrip('/')}"`.
  4. Call `mv = self._client.create_model_version(name=model_name, source=source, run_id=run_id, tags=dict(tags) if tags else None, description=description)`.
  5. Return `str(mv.version)` (wrapping any `MlflowException` into `TrackingError`).

### 5.2 Guarded Champion Promotion Helper (`src/samav/tracking/mlflow_client.py`)

```python
class ChampionRegistrationResult(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=128)
    model_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    version: str = Field(pattern=MODEL_VERSION_PATTERN)
    alias: ModelAlias


def register_champion_teacher(
    *,
    handle: TrackedRunHandle,
    model_name: str,
    artifact_subpath: str,
    is_synthetic: bool,
    gate1_overall_passed: bool,
    bundle_status: Literal["champion", "diagnostic_only"],
    tags: Mapping[str, str] | None = None,
    description: str | None = None,
) -> ChampionRegistrationResult: ...
```

Hard guardrails inside `register_champion_teacher()`:
1. Reject if `os.environ.get("SAMAV_SKIP_CLOUD", "").strip().lower() in {"1", "true", "yes"}` → `TrackingError`.
2. Reject if `is_synthetic` → `TrackingError("Refusing @champion promotion on synthetic data")`.
3. Reject if `not gate1_overall_passed or bundle_status != "champion"` → `TrackingError("Refusing @champion promotion when Gate 1 has not passed")`.
4. Validate `model_name` via `_validate_identifier`, `artifact_subpath` (non-blank, no `..`/leading slash/control chars), and `tags` via `_validate_user_tags`.
5. Call `version = handle.backend.register_run_model_version(model_name, handle.summary.run_id, artifact_subpath, tags=validated_tags, description=description)`.
6. Validate `version` against `_MODEL_VERSION_REGEX`.
7. Call `handle.backend.set_registered_model_alias(model_name, "champion", version)`.
8. Return `ChampionRegistrationResult(run_id=handle.summary.run_id, model_name=model_name, version=version, alias="champion")`.

---

## 6. CLI Contract (`src/samav/cli/eval.py`) — Zero-Manual-Lookup

Auto-composes `eval=gate1` (unless `-o eval=...` is supplied) and resolves `tracking_uri`, `data_dir`, and `configs/` automatically from Hydra + `.env`:

1. **`uv run samav eval gate1`**:
   - Options:
     - `--candidate-mode [auto|multimodal|full_multimodal]` (default `None` → uses `cfg.eval.gate1_candidate_mode`)
     - `--expected-trainer [torch|mock]` (default `None`)
     - `--freeze` (default `False`): enforces Gate 1 pass (exits `1` if `gate1_overall_passed == False` unless `--allow-diagnostic-freeze`) and promotes `@champion` in MLflow when `status == "champion"` and `not skip_cloud`
     - `--allow-diagnostic-freeze` (default `False`): allows `--freeze` to exit `0` with `status = "diagnostic_only"` when Gate 1 fails (never registers `@champion`)
     - `--fail-on-gate` (default `False`): exits `1` when `gate1_overall_passed == False`
     - `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`
     - `--data-dir`, `--deap-data-dir`, `--dens-data-dir`, `--transfer-dir`, `--registry-dir`, `--config-dir`
     - `-o / --override` (repeatable), `--format [text|json]`
   - Exit code rules:
     - `--dry-run`: prints `Gate1DryRunPlan` (Rich table or JSON) and exits `0`.
     - `not report.passed`: exits `1`.
     - `fail_on_gate and not report.gate1_overall_passed`: exits `1`.
     - `freeze and not report.gate1_overall_passed and not allow_diagnostic_freeze`: exits `1` (after writing local `diagnostic_only` bundle so diagnostics are inspectable).
     - Otherwise exits `0`.

2. **`uv run samav eval verify-gate1`**:
   - Options: `--candidate-mode`, `--expected-trainer`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--deap-data-dir`, `--dens-data-dir`, `--transfer-dir`, `--registry-dir`, `--config-dir`, `-o / --override`, `--format [text|json]`.
   - Calls `verify_gate1(...)`, renders Rich verification table or JSON, exits `0` iff `result.passed`.

---

## 7. SAMAV Workbench UI — Page 15 (`15_gate1_freeze.py` & `gate1_helpers.py`)

### 7.1 `src/samav/ui/gate1_helpers.py` (Pure, Streamlit-Free)
- `cache_tokens_for_gate1(paths: Gate1Paths) -> tuple[StatToken, ...]`: returns `lstat()` `StatToken`s for `champion_manifest.json`, `gate1_report.json`, and the **6** upstream audit JSONs (`deap/multimodal`, `deap/full_multimodal`, `dens/multimodal`, `transfer/deap_to_dens`, `identity_probe/deap`, `identity_probe/dens`) (`D-9`).
- `probe_upstream_readiness(paths: Gate1Paths, *, max_audit_json_bytes: int = 4_194_304) -> tuple[dict[str, object], ...]`: read-only summary rows (`Audit`, `Path`, `Present`, `Integrity`, `Gate Verdict`, `Detail`) used both when `registry_dir` is `"missing"` and inside the diagnostics expander.
- `load_gate1_artifacts(registry_dir: Path, *, max_manifest_json_bytes: int = 1_048_576, expected_is_synthetic: bool | None = None) -> tuple[Literal["ok", "missing", "error"], Gate1Report | None, ChampionTeacherManifest | None, str | None]`:
  - Rejects symlinked `registry_dir`, parent, or JSON files (`"error"`).
  - Returns `"missing"` **only** when neither `gate1_report.json` nor `champion_manifest.json` exists.
  - Returns `"error"` on partial files, schema validation error, SHA-256 mismatch (`report.champion_manifest_sha256 != sha256(champion_manifest.json)`), `report.passed == False`, or `is_synthetic` mismatch.
- `format_gate1_cli_command(*, candidate_mode: Gate1CandidateModeChoice = "auto", synthetic: bool = True, freeze: bool = False, skip_cloud: bool = True, force: bool = False) -> str`.

### 7.2 `src/samav/ui/pages/15_gate1_freeze.py` (State Lifecycle)
- Namespaced `g1_*` session state keys: `g1_synthetic` (`True`), `g1_candidate_mode` (`"auto"`), `g1_force` (`False`), `g1_skip_cloud` (`True`), `g1_promote_champion` (`False`), `g1_is_running` (`False`), `g1_last_error`, `g1_last_warning`, `g1_last_banner`, `g1_prev_context`.
- Context key `(synthetic, candidate_mode)`: on change, clear `g1_last_error`, `g1_last_warning`, `g1_last_banner` without resetting unrelated user toggles (`g1_force`, `g1_skip_cloud`).
- `@st.cache_data(max_entries=...)` keyed strictly on `(str(paths.registry_dir), tokens, expected_is_synthetic)`.
- Three-state rendering:
  - `"missing"` → `st.info` with copyable CLI command + live **Upstream Audit Readiness Table**.
  - `"error"` → `st.error` with exact corruption/symlink/SHA error message.
  - `"ok"` → Executive banner (`st.success` for `status == "champion"`, `st.warning` / `st.error` for `status == "diagnostic_only"`), 5 KPI cards (`Champion Mode`, `Required Checks`, `DEAP Mean AUROC`, `Bundle Status`, `MLflow @champion` — explicitly showing `"not registered"` when `mlflow_alias is None`, `D-6`), 6-row Traffic-Light Checklist table (prominently displaying `Caveats`, including the `0`-EDA bridge caveat when `selected_champion_mode == "full_multimodal"`, `D-3`), Cross-Story Lineage SHA-256 Parity section, and expandable Frozen Phase 2 Bundle Digest table (modalities + fold `.safetensors` checkpoints).
- Sidebar 1-click local runner: defaults to `Skip Cloud = True`; MLflow `@champion` promotion checkbox is disabled whenever `synthetic == True` or `skip_cloud == True`; execution runs inside `st.spinner("Running Gate 1 verification...")` with the Run button disabled via `g1_is_running` (`D-9`, expected runtime `< 0.5 s` synthetic / `< 3 s` real).

---

## 8. DVC, `.gitignore`, CI & Verification Plan

### 8.1 `.gitignore` & `dvc.yaml`
- Add `data/registry/` to `.gitignore` and `tests/test_repo_hygiene.py` (`REQUIRED_GITIGNORE_PATTERNS` + `dummy_ignored_paths` entry `"data/registry/teacher_champion/champion_manifest.json"`).
- Add `gate1_freeze` stage to `dvc.yaml`:
  ```yaml
  gate1_freeze:
    cmd: uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --skip-cloud --skip-dvc
    deps:
      - configs/eval/default.yaml
      - configs/eval/gate1.yaml
      - src/samav/eval
      - data/processed/deap/manifest.parquet
      - data/splits/deap
      - data/embeddings/deap/eeg/luna
      - data/embeddings/deap/ppg/normwear2
      - data/embeddings/deap/eda/edamame
      - data/normalized/deap/eeg/luna
      - data/normalized/deap/ppg/normwear2
      - data/normalized/deap/eda/edamame
      - data/teacher/deap/eeg_only
      - data/teacher/deap/multimodal
      - data/teacher/deap/full_multimodal
      - data/eval/deap/multimodal
      - data/eval/deap/full_multimodal
      - data/eval/dens/multimodal
      - data/eval/transfer/deap_to_dens
      - data/eval/identity_probe/deap
      - data/eval/identity_probe/dens
    outs:
      - data/registry/teacher_champion
  ```
  - *DVC Encoder Alignment Note (`D-7`):* Confirmed against live `dvc.yaml` that `eval_dens_native` outputs `data/eval/dens/multimodal` and that the active default DVC pipeline uses `luna` + `normwear2` + `edamame` (matching `train_teacher_deap_*` and `eval_identity_probe_deap`). Depending on leaf stage output directories avoids DVC parent-dir/child-out overlap errors; if the default DVC EEG encoder is switched to `reve`, the teacher, identity-probe, and `gate1_freeze` DVC deps must be updated together.

### 8.2 Offline Test Suite
1. **`tests/test_gate1_freeze.py`**:
   - **Config, Schema & Drift Contract Tests (`D-10`):**
     - `EvalConfig` `gate1_*` defaults & invariants, flattened param count `<= MAX_RUN_PARAMS`, `compute_eval_config_hash` invariance to `gate1_*`.
     - Named drift tests: `test_gate1_check_order_matches_literal` (`set(GATE1_CHECK_ORDER) == set(get_args(Gate1CheckName))`), `test_freeze_bundle_status_validator_parity`, `test_split_protocol_keys_match_eval_protocols`, and live `TeacherAuditReport` -> `UpstreamChampionTeacherAudit` round-trip validation.
     - Overridden config test (`D-4`): override `bootstrap_gating_targets=("valence",)` / `gating_checkpoints=("final",)` and verify dynamic cell/slice counts (`3` cells / `6` R1.2 slices) succeed without hardcoded 12/24 assumptions.
   - **End-to-End Synthetic Stack & Selection Tests:**
     - `plan_gate1_dry_run()` is side-effect-free (creates no `registry_dir`).
     - `run_gate1_pipeline()` materializes `champion_manifest.json` & `gate1_report.json` with `status="diagnostic_only"` on synthetic data and passes `verify_gate1()`.
     - `"auto"` selection tie-breaker (`multimodal` vs. `full_multimodal`, absent `full_multimodal` fallback on `auto`, **absent `full_multimodal` fail-fast on `--candidate-mode full_multimodal`**, corrupt `full_multimodal` fail-fast on `auto`, mandatory `0`-EDA caveat on `dens_*` checks when `full_multimodal` is selected).
     - Cache hit reuse, `--force` recomputation, and stale `.tmp_gate1_*`/`.bak_gate1_*` crash-residue sweep under lock (`D-8`).
   - **Cross-Story Lineage Truth-Table & Tamper Tests (`D-10`):**
     - Parametrized truth table asserting exact `lineage_errors` entries for each mismatch: (1) DEAP `manifest_sha256` drift, (2) DEAP `split_sha256_by_protocol` drift, (3) `teacher_audit.json` SHA drift, (4) `oof_sha256` / `latents_sha256` drift, (5) `trainer` mismatch, (6) `is_synthetic` mismatch, (7) `deap_to_dens` transfer source-audit/modality-parity drift, (8) DENS `manifest_sha256` / `split_sha256` / `teacher_audit` parity drift.
     - Tampered `.safetensors` byte/pickle magic, orphan file in `registry_dir`, symlinked `registry_dir` / checkpoint → all fail loudly.
   - **MLflow 3.x `@champion` 3-Phase Commit, Fault-Injection & Idempotency Tests (`D-1`, `D-5`, `D-6`, `D-8`):**
     - Fake `TrackingBackend` and real local SQLite `MlflowTrackingBackend` (`sqlite:///{tmp_path}/mlflow.db`) verifying `register_champion_teacher()` creates `samav-teacher-deap` v1 and binds `@champion`, plus `RESOURCE_ALREADY_EXISTS` race handling in `_mlflow_adapter.py`.
     - Fault-injection tests: (a) verification failure before swap leaves MLflow untouched (zero version/alias created); (b) model-version creation failure leaves local bundle committed with `mlflow_alias=None`; (c) alias-bind failure leaves local bundle committed with `mlflow_alias=None`, and retrying `--freeze` promotes via cached-bundle path; (d) repeating `--freeze` on an already-promoted bundle is a no-op cache hit (no double registration).
     - Hard-refusal tests: `SAMAV_SKIP_CLOUD=1`, `is_synthetic=True`, and `gate1_overall_passed=False` all refuse `@champion`; `--freeze --skip-cloud` on real data emits prominent warning with `mlflow_alias=None`.
   - **CLI Tests (`CliRunner`):** `samav eval gate1 --dry-run --format json`, `samav eval gate1`, `samav eval verify-gate1 --format json`, `--fail-on-gate` exit `1`, `--freeze` without `--allow-diagnostic-freeze` exit `1` on failed gate.
2. **`tests/test_ui_gate1_freeze.py`**:
   - `AppTest` smoke for `"missing"` (shows `st.info` + upstream readiness), `"error"` (corrupt JSON → `st.error`), `"ok"` (`"diagnostic_only"` and mocked `"champion"` banners), and context switch clearing `g1_last_*`.
3. **`tests/test_boundaries.py`**:
   - Add `test_gate1_files_and_boundaries()` checking AST imports for `gate1.py`, `gate1_helpers.py`, `15_gate1_freeze.py`, `audit_is_concordant` token quarantine, and subprocess `sys.modules` probes in `test_lazy_runtime_imports_subprocess()`.
4. **`.github/workflows/ci.yml`**:
   - Append to the synthetic DENS + cross-dataset smoke step (before `SMOKE_TMP_DIR` cleanup):
     ```bash
     uv run samav eval gate1 --candidate-mode auto --expected-trainer mock --synthetic \
       --deap-data-dir data --dens-data-dir "${SMOKE_TMP_DIR}" \
       --transfer-dir "${SMOKE_TMP_DIR}/synthetic/eval/transfer/deap_to_dens" \
       --registry-dir "${SMOKE_TMP_DIR}/synthetic/registry/teacher_champion" \
       --dry-run --skip-cloud --skip-dvc --format json
     uv run samav eval gate1 --candidate-mode auto --expected-trainer mock --synthetic \
       --deap-data-dir data --dens-data-dir "${SMOKE_TMP_DIR}" \
       --transfer-dir "${SMOKE_TMP_DIR}/synthetic/eval/transfer/deap_to_dens" \
       --registry-dir "${SMOKE_TMP_DIR}/synthetic/registry/teacher_champion" \
       --skip-cloud --skip-dvc
     uv run samav eval verify-gate1 --expected-trainer mock --synthetic \
       --deap-data-dir data --dens-data-dir "${SMOKE_TMP_DIR}" \
       --transfer-dir "${SMOKE_TMP_DIR}/synthetic/eval/transfer/deap_to_dens" \
       --registry-dir "${SMOKE_TMP_DIR}/synthetic/registry/teacher_champion" \
       --skip-dvc --format json
     ```

### 8.3 Verbatim CI Quality-Gate Verification Commands

Copied verbatim from `.github/workflows/ci.yml`:
```bash
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
uv run dvc dag
uv run dvc stage list
```
