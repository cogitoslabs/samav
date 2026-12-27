---
title: "SAMAV Technical Design Spec P1-S11: Multimodal Teacher Training & Dual Checkpoints"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S11"
version: "1.0"
status: "Design Completed"
date: 2026-12-27
tags:
  - SAMAV
  - phase-1
  - R1-2
  - technical-spec
  - P1-S11
  - teacher-model
  - multimodal-fusion
  - dual-checkpoints
  - safetensors
  - MLOps
  - streamlit
---

# Design Specification — P1-S11: Multimodal Teacher Training & Dual Checkpoints

## 1. Overview & Design Goals

**P1-S11** trains, verifies, and versions the compact **Multimodal Teacher** ($L_T$, `eeg + ppg`, pre-wired for `P1-S13` `eda` under `full_multimodal`) and the **EEG-Only Teacher** ablation (`eeg`) across **P1-S04**'s leak-free **LOSO**, **LSO**, and **Bi-Disjoint** splits. It consumes **P1-S10** normalized embedding caches without refitting any scalers, enforces strict **dual-checkpoint reporting** ($V_K$ selected strictly on `role == "val"` vs. Fixed Final Epoch), persists pickle-free `.safetensors` checkpoints (including a pure-Python wire-compatible writer/header-verifier for CPU CI), exports **P1-S06**-aligned out-of-fold predictions (`oof_predictions.parquet`) for **P1-S12** and fold-matched active-role Teacher latents + logits (`teacher_latents.parquet`) for **P1-S16** and **Phase 2**, runs across **Local**, **Colab Pro** (CLI & 1-cell Colab Web `.ipynb`), and **AWS Spot** via **P1-S07**, and adds **Page 9 (`09_teacher_training.py`)** to the **SAMAV Workbench**.

Key design goals:
1. **Zero Test-Fold Peeking & Strict Dual-Checkpoint Hygiene:** Select `best_val.safetensors` ($V_K$) strictly by maximizing mean `role == "val"` AUROC across Valence and Arousal (tie-broken on lower `val_loss`, then earlier epoch), always save `final_epoch.safetensors`, reload both from disk for post-training inference, and score `role == "test"` exclusively after training completes.
2. **Exact Downstream Parity (`P1-S12`, `P1-S16`, `Phase 2`):** Match `P1-S06` (`OOF_ARROW_SCHEMA`) non-nullable Arrow dtypes in `oof_predictions.parquet` (deriving `stress` = `HALV` via $(1 - P(V=1)) \cdot P(A=1)$), and emit active fold roles `role in {"train", "val", "test"}` + `logit_valence`/`logit_arousal` + `lt_0..lt_{d_L-1}` in `teacher_latents.parquet` with string-only PyArrow dictionary encoding (`~66 MB` on 5-fold DEAP).
3. **Pickle-Free & Torch-Lazy CPU CI:** Forbid `torch.save`, `torch.load`, `weights_only=False`, and `pickle` across `src/samav/teacher/`. Provide pure-Python `_safetensors_io.py` + pure-NumPy `trainer_mock.py` so the full pipeline, verifier, CLI, and Page 9 run offline in lean CPU CI with zero `torch`/`safetensors` imports.
4. **Atomic, Staleness-Proof, Bounded Execution:** Enforce pre-flight active-latent byte-budget checks (locally against `max_parquet_bytes` and remotely against `profile.max_bundle_bytes`), staleness-proof cache hits (`trainer`, `seed`, `teacher_config_hash`, and encoder parity), `.teacher.lock` locking, and cross-platform two-step atomic `checkpoints/` directory swaps with rollback.
5. **Strict Config/MLflow Budget & Layer Isolation:** Keep `TeacherConfig` flat at `22` fields (`222 + 22 = 244 <= 256` `MAX_RUN_PARAMS`, `+ 7` non-colliding `teacher_*` `RunBundle` params $= 251 \le 256$), keep `src/samav/teacher/` 100% `pandas`-free and SDK-isolated, and split `dvc.yaml` into independent `train_teacher_deap_multimodal` and `train_teacher_deap_eeg_only` stages.

### 1.1 Architectural Decision Table

| # | Decision / Deviation | Rationale | Cross-Story Impact / Trade-off |
| :--- | :--- | :--- | :--- |
| D-1 | **Active-roles (`train`/`val`/`test`) + logits in `teacher_latents.parquet` with string-only dictionary encoding (`SPEC-1` Option 1B)** | Enables 100% cache-first fold-matched Phase 2 distillation ($\mathcal{L}_{\text{contrastive}} + \mathcal{L}_{\text{KL}}$ + `R2.2` BioKD gating) and torch-free single-fold `P1-S16` subject-identity probes. Passing `use_dictionary=["protocol", "checkpoint_type", "role", "subject_id"]` cuts 5-fold DEAP Parquet size from `~102.3 MB` to `~66.2 MB` with zero precision loss. | Requires raising `ComputeConfig.max_bundle_bytes` schema ceiling to `256 MiB` and setting GPU profiles to `128 MiB`, plus a pre-flight byte-budget guard so high-`k_folds` overrides fail fast before GPU spend. |
| D-2 | **Mode-keyed canonical dirs (`data/[synthetic/]teacher/<dataset>/<mode>/`) & split DVC stages (`SPEC-2` Option 2A)** | Keeps `P1-S12`, `P1-S16`, Page 9, and Phase 2 lookups encoder-agnostic while locking cryptographic encoder provenance in `teacher_audit.json`. Independent `dvc.yaml` stages (`train_teacher_deap_multimodal`, `train_teacher_deap_eeg_only`) ensure remote `_resolve_registered_dvc_target()` passes per mode and PPG edits do not invalidate `eeg_only`. | Reserves mode slug `"full_multimodal"` for `P1-S13` (`eeg + ppg + eda`) so `R1.3` never overwrites `R1.2`'s `multimodal` (`eeg + ppg`) benchmark. `--mode all` loops sequentially at CLI layer only. |
| D-3 | **Pure-PyTorch fold trainer (`trainer_torch.py`) without `pytorch-lightning` (`SPEC-3` Option 3A)** | Eliminates Lightning `Trainer` / `.ckpt` pickle overhead across 15+ cached-embedding folds while keeping deterministic `AdamW` + `CosineAnnealingLR` + `safetensors.torch.save_file()` minimal and auditable. | Zero `pytorch_lightning` import in `src/samav/teacher/`; aligns with `Solution Specificaiton.md` §6.1. |
| D-4 | **Reuse `SamavConfig.seed` & `SplitsConfig`/`DatasetConfig` lock/DVC bounds (no duplicate fields in `TeacherConfig`)** | Live `SamavConfig` flattens to exactly `222` params across all 4 embedding presets (`eeg_luna`, `eeg_reve`, `ppg_normwear2`, `ppg_mock`). Capping `TeacherConfig` at `22` flat fields yields `244` params (`+ 7` `teacher_*` bundle params = `251 <= 256`), keeping all existing `MAX_RUN_PARAMS` drift guards green (`test_eeg_embeddings.py`, `test_ppg_embeddings.py`, `test_normalization.py`). | Reuses `cfg.seed`, `splits_cfg.lock_timeout_seconds`, `splits_cfg.stale_lock_ttl_seconds`, `splits_cfg.dvc_status_timeout_seconds`, `splits_cfg.max_split_parquet_bytes`, and `dataset_cfg.max_manifest_bytes`. |
| D-5 | **Pure-Python wire-compatible `_safetensors_io.py` for CPU CI** | `safetensors` is in optional `[gpu]` group and absent in GitHub Actions CPU CI. Implementing a 100-line bounded F32 writer & header verifier (`8-byte LE uint64 header_len + UTF-8 JSON + contiguous F32 bytes`) lets `trainer_mock.py` and `verifier.py` emit and validate real `.safetensors` files with zero `torch`/`safetensors` imports. | Cross-validated in `tests/test_teacher_pipeline.py` (when `torch`/`safetensors` are installed) via `safetensors.torch.load_file()` round-trip. |
| D-6 | **Cross-platform two-step atomic `checkpoints/` directory swap & audit-last commit marker** | `os.replace(src_dir, dst_dir)` fails with `OSError` / `PermissionError` on Windows and Linux when `dst_dir` is a non-empty directory. Unlinking old `teacher_audit.json` first, moving existing `checkpoints` -> `checkpoints.old_<uuid>`, promoting `checkpoints.staging_<uuid>` -> `checkpoints`, then promoting Parquet files, and writing `teacher_audit.json` **last** as the commit marker prevents lock-free readers from ever seeing mixed generations; rollback restores `checkpoints.old_<uuid>` and leaves `teacher_audit.json` absent. | Staging directory lives as a sibling under `teacher_dir` (`checkpoints.staging_<uuid>`, not nested inside `checkpoints/`) so renaming `checkpoints` never moves its own staging child. A missing `teacher_audit.json` means "not trained / incomplete" for Page 9 UI and `passed=False` for `verify_teacher()`. |
| D-7 | **Per-fold + pooled OOF `role == "test"` anti-collapse gate & single-fold default PCA on Page 9** | Constant per-fold $L_T$ vectors of opposite signs across folds can false-pass a pooled-only std check, and pooling independently trained fold latent bases distorts 2D PCA geometry. | Gate 4 asserts `> anti_collapse_min_median_std` on **both** `pooled_median_dim_std` and `min_fold_median_dim_std`; Page 9 PCA defaults to `fold_id = 0` with an optional `"pooled_test"` toggle displaying a basis-rotation note. |
| D-8 | **Zero build-time spikes required (all upstream contracts verified live)** | Live `P1-S03`, `P1-S04`, `P1-S06`, `P1-S07`, `P1-S08`, `P1-S09`, and `P1-S10` modules, schemas, and `SamavConfig` param counts were inspected directly on `2026-12-27`. | `torch`/`safetensors` unit tests use `pytest.importorskip("torch")` / `pytest.importorskip("safetensors")` for graceful skip in CPU-only CI while running in full `[gpu]` environments. |

---

## 2. External & Live Repo Contracts (Verified `2026-12-27`)

| Contract | Provenance (Live Inspection `2026-12-27`) | Verified Details |
| :--- | :--- | :--- |
| **`manifest.parquet` (`P1-S03` & `P1-S04`)** | `src/samav/splits/verifier.py:MANIFEST_VERIFY_COLUMNS` | Project strictly `("window_id", "subject_id", "stimulus_id", "trial_idx", "valence_bin", "arousal_bin", "quadrant")` — zero `audit_*` columns read. `window_id: int64`, `subject_id: string`, `valence_bin/arousal_bin: int8`, `quadrant: string`. |
| **Split Tables & Leakage Gate (`P1-S04`)** | `src/samav/splits/verifier.py` | `assert_no_leakage()`, `compute_file_sha256()`, `compute_split_sha256()` operate on `pa.Table` with columns `protocol: string`, `fold_id: int32`, `window_id: int64`, `role: string` (`"train" | "val" | "test" | "excluded"`). |
| **Classical OOF Parity (`P1-S06`)** | `src/samav/baselines/verifier.py:OOF_ARROW_SCHEMA`, `src/samav/baselines/trainer.py:target_label_from_manifest_row`, `src/samav/data/labels.py`, `src/samav/baselines/schemas.py:ConfusionMatrixCounts` | `OOF_ARROW_SCHEMA`: `protocol: string`, `model_name: string`, `target: string`, `fold_id: int64`, `window_id: int64`, `subject_id: string`, `y_true: int64`, `y_prob: float64`, `y_pred: int64` (all `nullable=False`). Teacher adds `checkpoint_type: string` (`nullable=False`) after `model_name` and preserves identical types for all shared columns. Per `src/samav/data/labels.py` (`P1-S03`), `quadrant == "HALV"` iff `valence_bin == 0 and arousal_bin == 1` (low-valence, high-arousal), and `target_label_from_manifest_row()` (`P1-S06`) defines `stress` = `1 if quadrant == "HALV" else 0`. |
| **Normalization Outputs & Fold Scaler (`P1-S10`)** | `src/samav/normalization/schemas.py`, `src/samav/normalization/fold_scaler.py` | `NormalizationAuditReport` (`passed`, `dataset`, `modality`, `encoder_name`, `is_synthetic`, `config_hash`, `encoder_config_hash`, `manifest_sha256`, `window_ids_sha256`, `window_embeddings_sha256`, `split_sha256_by_protocol`, `embedding_dim`, `apply_subject_baseline_centering`, `apply_fold_local_zscore`, `fold_calibration_subset`, `centered_artifacts_emitted`). `apply_fold_zscore(embeddings: pa.Table, fold_stats: pa.Table, protocol, fold_id) -> pa.Table` applies `(x - mean) / std` in `float64 -> float32`. |
| **Remote Compute, Notebook Export & RunBundle (`P1-S07`)** | `src/samav/compute/{base,runtime,sync,colab_notebook}.py` | `ComputeJobSpec` (`MAX_BUNDLE_ARTIFACTS = 64`, `MAX_BUNDLE_DVC_TARGETS = 16`), `RunBundle` (`MAX_BUNDLE_PARAMS = 64`, `MAX_BUNDLE_METRICS = 128`, `run_name` must equal `job_name` or start with `f"{job_name}-"`), `export_colab_notebook(spec, *, config, repo_root, out_dir, gdrive_jobs_dir, gdrive_root, sync_mode, rclone_remote, output_mode, embed_source, auto_disconnect, dry_run)`, `resolve_amp_dtype()`, `probe_hardware_telemetry()`, `load_optional_torch()`, `atomic_write_json()`, `read_bounded_json()`, `utc_now_iso()`. `safe_extract_tarball` enforces `max_file_bytes = max_bundle_bytes` and `max_total_bytes = 2 * max_bundle_bytes`. |
| **Tracking & Config Param Budget (`P1-S01`, `P1-S02`)** | `src/samav/tracking/mlflow_client.py`, live `load_config()` | `MAX_RUN_PARAMS = 256`. Verified live flattened `SamavConfig` = `222` params across `eeg_luna`, `eeg_reve`, `ppg_normwear2`, `ppg_mock`. `_flatten_mapping` serializes `list`/`tuple` as 1 JSON string param. Adding `22` flat `TeacherConfig` fields = `244` params; `+ 7` `teacher_*` `RunBundle` params = `251 <= 256`. |
| **Safetensors Wire Format** | HuggingFace `safetensors` binary spec | `[8-byte LE uint64 N][N-byte UTF-8 JSON header][contiguous raw tensor bytes]`. Header maps tensor name -> `{"dtype": "F32", "shape": [...], "data_offsets": [start, end]}` and optional `"__metadata__": {str: str}`. Offsets are relative to byte `8 + N`, contiguous/non-overlapping, and `end - start == 4 * prod(shape)`. |
| **Repo Quality, Typing & CI Gates** | `pyproject.toml`, `.github/workflows/ci.yml`, `tests/test_boundaries.py` | `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy` (`strict = true`, `pydantic.mypy`, **zero `# type: ignore` comments**), `uv run pytest`. CI installs `uv sync --frozen --group ui --group biosignal` (CPU-only, no `[gpu]`). |

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

| Path | Action | Responsibility |
| :--- | :--- | :--- |
| `.gitignore` | Update | Add `data/teacher/` and `*.safetensors` (preserving `!data/**/*.dvc`). |
| `.dockerignore` | Update | Add `*.safetensors`. |
| `configs/config.yaml` | Update | Add `- teacher: default` to `defaults:`. |
| `configs/compute/{colab_gpu,spot_gpu,heavy_gpu}.yaml` | Update | Raise `max_bundle_bytes` from `52428800` (`50 MiB`) to `134217728` (`128 MiB`), raising `safe_extract_tarball` total cap (`2 * max_bundle_bytes`) to `256 MiB` for GPU profiles and `colab_notebook.py` archive sync. |
| `tests/test_compute_backends.py`, `tests/test_compute_smoke_local.py`, `tests/test_colab_notebook.py` | Verify / Update | Verify existing compute/Colab/sync tests pass with the raised `ComputeConfig.max_bundle_bytes` ceiling (`256 MiB`) and GPU profile `128 MiB` default (updating any hard-coded `50 MiB` / `100 MiB` bound assertions if present). |
| `configs/teacher/default.yaml` | Create | Locked Multimodal Teacher defaults (`mode: multimodal`, `modalities: [eeg, ppg]`, `latent_dim: 128`, `proj_dim: 128`, `max_epochs: 40`, etc.). Zero `${oc.env:...}` tokens. |
| `configs/teacher/eeg_only.yaml` | Create | Locked EEG-Only Teacher ablation (`mode: eeg_only`, `modalities: [eeg]`, `max_epochs: 40`). |
| `configs/teacher/mock.yaml` | Create | Fast deterministic CI override (`mode: multimodal`, `modalities: [eeg, ppg]`, `max_epochs: 6`, `latent_dim: 32`, `proj_dim: 32`). |
| `src/samav/errors.py` | Update | Add `TeacherError(SamavError)` (100% stdlib-only). |
| `src/samav/config/schema.py` | Update | Raise `ComputeConfig.max_bundle_bytes` upper bound to `268_435_456` (`256 MiB`); add `TeacherMode`, `TeacherTrainerName`, `CheckpointType`, `TeacherModelName`, `TeacherLatentRole`, `TeacherConfig` (22 flat fields + `@model_validator`), and `SamavConfig.teacher: TeacherConfig | None = None`. |
| `src/samav/teacher/__init__.py` | Create | Export torch-free public schemas, dry-run/pipeline/verifier entry points, and `build_remote_teacher_job_spec`. |
| `src/samav/teacher/schemas.py` | Create | Pure Pydantic v2 contracts (`ModalityInputProvenance`, `FoldTrainingRecord`, `CheckpointMetricSummary`, `TeacherAuditReport`, `TeacherDryRunPlan`, `TeacherVerificationResult`, `MultiModeTeacherVerificationResult`) and filename/constant definitions. |
| `src/samav/teacher/_safetensors_io.py` | Create | Pure-Python + NumPy F32 `.safetensors` writer (`write_f32_safetensors`) and bounded header/offset/shape validator (`inspect_safetensors_header`, `read_f32_safetensors`). |
| `src/samav/teacher/data_loader.py` | Create | Dataset-scoped directory resolver with 4-tree `$SAMAV_COLAB_CACHE_RO` read-only fallback, `--strict-full` guard, pre-flight active-latent byte-budget estimator, upstream manifest/split/normalization provenance checker, and per-`(protocol, fold_id)` `apply_fold_zscore()` data assembler. |
| `src/samav/teacher/model.py` | Create | Lazy-torch `TeacherFusionNet`, `expected_checkpoint_tensor_shapes()`, `save_teacher_checkpoint()`, and `load_teacher_checkpoint()` via `safetensors.torch`. |
| `src/samav/teacher/trainer_torch.py` | Create | Deterministic pure-PyTorch fold trainer (`train_fold_torch()`): `AdamW` + `CosineAnnealingLR`, clamped train-only `pos_weight`, smoothed `float32` BCE with AMP forward autocast, deterministic $V_K$ selection & dual `.safetensors` persistence/reload. |
| `src/samav/teacher/trainer_mock.py` | Create | Pure-NumPy deterministic fold trainer (`train_fold_mock()`) emitting real wire-compatible `.safetensors` checkpoints via `_safetensors_io.py` and identical output contracts for CPU CI. |
| `src/samav/teacher/job_spec.py` | Create | Torch-free `build_remote_teacher_job_spec()` for `colab` and `aws_spot` (single-mode scoping, `mount_gdrive_ro=True` on `colab`, pre-flight `profile.max_bundle_bytes` check, directory-level `checkpoints` packaging, complete `dvc_pull_targets`, `--synthetic`/`--trainer mock` guards). |
| `src/samav/teacher/pipeline.py` | Create | `plan_teacher_dry_run()` and `.teacher.lock`-guarded `run_teacher_pipeline()` with staleness-proof cache hit, staged training + 5-gate verification, cross-platform two-step atomic `checkpoints/` swap + rollback, string-only dictionary Parquet writer, `RunBundle` emission, and `dev` MLflow logging. |
| `src/samav/teacher/verifier.py` | Create | Read-only 5-gate `verify_teacher()` & `evaluate_teacher_dir()` (provenance/bounds/schema, dual-checkpoint `.safetensors` & active-role coverage, numerical hygiene, per-fold + pooled anti-collapse, metric & sequential `vk_epoch` scan recomputation). |
| `src/samav/cli/teacher.py` | Create | Typer + Rich `teacher_app` with `samav teacher train` & `samav teacher verify` (`--mode multimodal|eeg_only|all`, `--export-notebook`, remote submit + `mlflow_run_id` backfill + local `verify_teacher()`, hidden `--emit-bundle` worker flags). |
| `src/samav/cli/main.py` | Update | Register `app.add_typer(teacher_app, name="teacher")`. |
| `src/samav/ui/teacher_helpers.py` | Create | Pure Page 9 helpers: `lstat()` `StatToken` cache keys, dual-checkpoint KPI extraction, classical baseline comparison join, per-fold training curve framing, single-fold & pooled-test OOF 2D PCA, CLI command formatting, and degraded-state banners. |
| `src/samav/ui/pages/09_teacher_training.py` | Create | Page 9: Dual-checkpoint KPI cards, 1-click sidebar trigger (`teacher_*` session keys), Multimodal vs. EEG-Only vs. Classical Plotly bar chart, per-fold training/val curves with `vk_epoch` marker, and `lstat()`-cached 2D PCA scatter plot of OOF $L_T$. |
| `src/samav/ui/app.py` | Update | Add **09 Teacher Training** to the Workbench landing info callout. |
| `dvc.yaml` | Update | Add `train_teacher_deap_multimodal` and `train_teacher_deap_eeg_only` stages. |
| `.github/workflows/ci.yml` | Update | Add offline synthetic `samav teacher train/verify --mode all` and remote `colab` (incl. `--export-notebook --dry-run`) & `aws_spot` `--dry-run` checks. |
| `tests/test_repo_hygiene.py` | Update | Add `data/teacher/` and `*.safetensors` guards to `REQUIRED_GITIGNORE_PATTERNS`, `REQUIRED_DOCKERIGNORE_PATTERNS`, and sandbox checks. |
| `tests/test_boundaries.py` | Update | Add AST + subprocess import-isolation assertions for `src/samav/teacher/*.py` and `samav.cli.teacher` (including AST-level `pickle` ban), plus forbidden-text checks (`torch.load`, `torch.save`, `weights_only=False`). |
| `tests/test_teacher_pipeline.py` | Create | Offline unit & integration tests for `TeacherConfig`, `_safetensors_io.py`, `data_loader.py`, `trainer_mock.py`, `trainer_torch.py` + `safetensors.torch` interop (`importorskip`), cache-hit staleness, atomic `checkpoints/` swap & rollback, `job_spec.py`, `RunBundle` + `sync_run_bundle()` param budget, CLI `train`/`verify` (`--mode all`, `--export-notebook`), and `dvc.yaml` DAG. |
| `tests/test_teacher_verifier.py` | Create | Adversarial 5-gate verifier tests proving every failure mode returns `passed=False` and CLI exit code `1`. |
| `tests/test_ui_teacher.py` | Create | Offline tests for `teacher_helpers.py` and `AppTest` rendering of `09_teacher_training.py` (including missing `eeg_only` / `P1-S06` artifacts and missing-`torch` banner). |

### 3.2 Layer & Import Isolation Rules (`tests/test_boundaries.py`)

- **`src/samav/teacher/schemas.py` (AST):** Forbids `numpy`, `pyarrow`, `pandas`, `sklearn`, `torch`, `safetensors`, `pytorch_lightning`, `lightning`, `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`.
- **Torch- & safetensors-free teacher modules (AST + subprocess):** `__init__.py`, `schemas.py`, `_safetensors_io.py`, `data_loader.py`, `trainer_mock.py`, `job_spec.py`, `pipeline.py`, `verifier.py`, and `src/samav/cli/teacher.py` must never statically import `torch`, `safetensors`, `pytorch_lightning`, or `lightning` (note: `pipeline.py` lazy-imports `samav.teacher.trainer_torch` via `importlib.import_module` only when `trainer == "torch"`, so neither AST nor subprocess import loads `torch`).
- **All `src/samav/teacher/*.py` (AST + text scan):**
  - Forbid imports (AST, including `importlib.import_module(...)` and call names): `pandas`, `pytorch_lightning`, `lightning`, `hydra`, `omegaconf`, `boto3`, `botocore`, `s3fs`, `google.cloud`, `azure`, `mlflow`, `streamlit`, `plotly`, `typer`, `samav.audit`, `samav.baselines`, `pickle`, `_pickle`, `dill`, `cloudpickle`, `joblib`, `scripts`, `tests`.
  - Forbid raw text tokens: `"torch.load"`, `"torch.save"`, `"weights_only=False"` (note: `"pickle"` is enforced via AST imports/calls rather than raw substring scan so `_safetensors_io.py` and `verifier.py` header-rejection logic/docstrings do not self-trip; error messages describe `"legacy-serialization or ZIP header"`).
- **Subprocess runtime probe:** Importing `samav.teacher`, `samav.teacher.schemas`, `samav.teacher._safetensors_io`, `samav.teacher.data_loader`, `samav.teacher.trainer_mock`, `samav.teacher.job_spec`, `samav.teacher.pipeline`, `samav.teacher.verifier`, and `samav.cli.teacher` must never load `torch`, `safetensors`, `pandas`, `mlflow`, `boto3`, `streamlit`, or `plotly` into `sys.modules`.

---

## 4. Configuration & Domain Error Contracts

### 4.1 `src/samav/errors.py`
Add:
```python
class TeacherError(SamavError):
    """Raised when multimodal/EEG-only teacher training, loading, or verification fails."""
```

### 4.2 `src/samav/config/schema.py` Extensions
1. **Raise `ComputeConfig.max_bundle_bytes` ceiling & checkpoint/archive sizing:**
   ```python
   max_bundle_bytes: int = Field(ge=1024, le=268_435_456)  # raised from 104_857_600 -> 256 MiB
   ```
   Update `configs/compute/{colab_gpu,spot_gpu,heavy_gpu}.yaml` to `max_bundle_bytes: 134217728` (`128 MiB`). Because `safe_extract_tarball()` in `aws_spot.py`, `colab.py`, and `colab_notebook.py` sets `max_file_bytes = max_bundle_bytes` and `max_total_bytes = 2 * max_bundle_bytes`, GPU profiles gain a `128 MiB` per-file cap and a `256 MiB` total archive cap (re-checked for Colab/GDrive `rclone` sync and `colab_notebook.py`'s `max_archive_bytes = max_bundle_bytes * 2`). Sizing reconciliation: with `max_param_count = 1_000_000`, any single F32 `.safetensors` checkpoint is `<= 4 MiB` (`max_param_count * 4` bytes + header, well below `max_checkpoint_bytes = 32 MiB`); default `TeacherFusionNet` (`~0.18–0.40M` params) produces `~0.7–1.6 MiB` per file, so **all 30 checkpoints combined per mode** (`3 protocols × 5 folds × 2 checkpoint_types`) total `~10–27 MiB` (up to `~48 MiB` for larger encoders), and together with `teacher_latents.parquet` (`~66.2 MiB` zstd-compressed), the entire per-mode remote tarball (`~80–115 MiB`) fits comfortably inside the `256 MiB` total archive cap.
2. **New Type Literals:**
   ```python
   TeacherMode = Literal["multimodal", "eeg_only"]  # "full_multimodal" reserved for P1-S13
   TeacherTrainerName = Literal["torch", "mock"]
   CheckpointType = Literal["vk", "final"]
   TeacherModelName = Literal["multimodal_teacher", "eeg_only_teacher"]
   TeacherLatentRole = Literal["train", "val", "test"]
   ```
3. **`TeacherConfig` (22 flat fields, `strict=True, extra="forbid", frozen=True, validate_default=True`):**
   - `mode: TeacherMode`
   - `modalities: Annotated[tuple[Modality, ...], BeforeValidator(_strict_sequence_to_tuple)]`
   - `latent_dim: int = Field(ge=4, le=1024)`
   - `proj_dim: int = Field(ge=4, le=1024)`
   - `dropout: float = Field(ge=0.0, lt=1.0, allow_inf_nan=False)`
   - `lr: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)`
   - `weight_decay: float = Field(ge=0.0, le=10.0, allow_inf_nan=False)`
   - `batch_size: int = Field(ge=1, le=4096)`
   - `max_epochs: int = Field(ge=1, le=500)`
   - `grad_clip_norm: float = Field(gt=0.0, le=100.0, allow_inf_nan=False)`
   - `label_smoothing: float = Field(ge=0.0, le=0.2, allow_inf_nan=False)`
   - `pos_weight_max: float = Field(ge=1.0, le=100.0, allow_inf_nan=False)`
   - `pred_threshold: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)`
   - `anti_collapse_min_median_std: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)`
   - `max_param_count: int = Field(ge=16, le=5_000_000)`
   - `teacher_subdir: str`
   - `synthetic_teacher_subdir: str`
   - `mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `max_parquet_bytes: int = Field(ge=1024)`
   - `max_checkpoint_bytes: int = Field(ge=1024)`
   - `max_audit_json_bytes: int = Field(ge=1024)`
   - `ui_cache_entries: int = Field(ge=1, le=256)`
   - **Cross-field `@model_validator(mode="after")`:**
     - If `"eda"` in `self.modalities`: raise `ValueError("EDA modality is reserved for P1-S13 (mode='full_multimodal'); R1.2 supports 'eeg' and 'ppg' only.")`.
     - If `len(set(self.modalities)) != len(self.modalities)`: raise `ValueError("modalities must be unique")`.
     - If `self.mode == "eeg_only"` and `self.modalities != ("eeg",)`: raise `ValueError("mode='eeg_only' requires modalities=('eeg',)")`.
     - If `self.mode == "multimodal"` and `self.modalities != ("eeg", "ppg")`: raise `ValueError("mode='multimodal' requires canonical modalities=('eeg', 'ppg')")`.
     - Validate `teacher_subdir` and `synthetic_teacher_subdir` via `_validate_safe_rel_posix_path()` and require them to be distinct.
   - **Helper property:** `model_name -> TeacherModelName`: `"multimodal_teacher"` if `self.mode == "multimodal"` else `"eeg_only_teacher"`.
4. **`SamavConfig`:** Add `teacher: TeacherConfig | None = None`.

### 4.3 Hydra Config Presets (`configs/teacher/*.yaml`)
All three files contain zero `${oc.env:...}` tokens:
- `configs/teacher/default.yaml`: `mode: multimodal`, `modalities: [eeg, ppg]`, `latent_dim: 128`, `proj_dim: 128`, `dropout: 0.3`, `lr: 0.001`, `weight_decay: 0.01`, `batch_size: 64`, `max_epochs: 40`, `grad_clip_norm: 1.0`, `label_smoothing: 0.0`, `pos_weight_max: 10.0`, `pred_threshold: 0.5`, `anti_collapse_min_median_std: 0.0001`, `max_param_count: 1000000`, `teacher_subdir: teacher`, `synthetic_teacher_subdir: synthetic/teacher`, `mlflow_experiment_name: samav-teacher`, `max_parquet_bytes: 268435456`, `max_checkpoint_bytes: 33554432`, `max_audit_json_bytes: 4194304`, `ui_cache_entries: 16`.
- `configs/teacher/eeg_only.yaml`: Identical bounds/hyperparameters with `mode: eeg_only`, `modalities: [eeg]`.
- `configs/teacher/mock.yaml`: `mode: multimodal`, `modalities: [eeg, ppg]`, `latent_dim: 32`, `proj_dim: 32`, `max_epochs: 6`, `batch_size: 64`, identical remaining fields (used for direct `-o teacher=mock` Hydra composition in unit tests).
- **CLI `--trainer mock` config selection:** When `samav teacher train` is invoked with `--trainer mock` (whether `--mode multimodal`, `--mode eeg_only`, or `--mode all`), `cli/teacher.py` prepends `["teacher.latent_dim=32", "teacher.proj_dim=32", "teacher.max_epochs=6"]` as base overrides *before* any user `-o` overrides (unless the caller already passed `-o teacher=mock`). Explicit user `-o teacher.latent_dim=...` / `teacher.proj_dim=...` / `teacher.max_epochs=...` overrides always win. This keeps `default.yaml` and `eeg_only.yaml` locked at production settings (`128` / `40` epochs) while guaranteeing CI's `--mode all --trainer mock` runs both modes at `latent_dim=32, proj_dim=32, max_epochs=6` in `< 10s` on 4-subject synthetic DEAP.

---

## 5. Explicit Data Contracts

### 5.1 PyArrow Parquet Schemas (`compression="zstd"`, all fields `nullable=False`)

1. **`oof_predictions.parquet`** (strictly `role == "test"`, sorted by `("protocol", "checkpoint_type", "target", "fold_id", "window_id")`):

| Column | Arrow Type | Semantics |
| :--- | :--- | :--- |
| `protocol` | `pa.string()` | `"loso"`, `"lso"`, or `"bi_disjoint"` |
| `model_name` | `pa.string()` | `"multimodal_teacher"` or `"eeg_only_teacher"` |
| `checkpoint_type` | `pa.string()` | `"vk"` or `"final"` |
| `target` | `pa.string()` | `"valence"`, `"arousal"`, or `"stress"` |
| `fold_id` | `pa.int64()` | Fold index `>= 0` (matches `P1-S06` `OOF_ARROW_SCHEMA`) |
| `window_id` | `pa.int64()` | Canonical `manifest.parquet` window ID |
| `subject_id` | `pa.string()` | Canonical subject ID (e.g. `s01`) |
| `y_true` | `pa.int64()` | Binary ground truth `{0, 1}` (`stress` = `1 if quadrant == "HALV" else 0`) |
| `y_prob` | `pa.float64()` | Finite probability in `[0.0, 1.0]` |
| `y_pred` | `pa.int64()` | `1 if y_prob >= pred_threshold else 0` |

2. **`teacher_latents.parquet`** (active roles `role in {"train", "val", "test"}`, **zero `"excluded"` rows**, sorted by `("protocol", "checkpoint_type", "fold_id", "role", "window_id")`, written with `use_dictionary=["protocol", "checkpoint_type", "role", "subject_id"]`):

| Column | Arrow Type | Semantics |
| :--- | :--- | :--- |
| `protocol` | `pa.string()` | `"loso"`, `"lso"`, or `"bi_disjoint"` |
| `fold_id` | `pa.int64()` | Fold index `>= 0` |
| `checkpoint_type` | `pa.string()` | `"vk"` or `"final"` |
| `role` | `pa.string()` | `"train"`, `"val"`, or `"test"` |
| `window_id` | `pa.int64()` | Canonical window ID |
| `subject_id` | `pa.string()` | Canonical subject ID |
| `logit_valence` | `pa.float32()` | Raw pre-sigmoid Valence head logit |
| `logit_arousal` | `pa.float32()` | Raw pre-sigmoid Arousal head logit |
| `lt_0 .. lt_{d_L-1}` | `pa.float32()` | Shared Teacher latent vector $L_T \in \mathbb{R}^{d_L}$ |

3. **`training_history.parquet`** (sorted by `("protocol", "fold_id", "epoch")`):

| Column | Arrow Type | Semantics |
| :--- | :--- | :--- |
| `protocol` | `pa.string()` | `"loso"`, `"lso"`, or `"bi_disjoint"` |
| `fold_id` | `pa.int64()` | Fold index `>= 0` |
| `epoch` | `pa.int32()` | 1-indexed contiguous epoch `1..max_epochs` |
| `train_loss` | `pa.float64()` | Finite mean training BCE loss |
| `val_loss` | `pa.float64()` | Finite mean validation BCE loss |
| `val_auroc_valence` | `pa.float64()` | Validation Valence AUROC in `[0.0, 1.0]` (`0.5` if single-class) |
| `val_auroc_arousal` | `pa.float64()` | Validation Arousal AUROC in `[0.0, 1.0]` (`0.5` if single-class) |
| `val_auroc_mean` | `pa.float64()` | `0.5 * (val_auroc_valence + val_auroc_arousal)` |

### 5.2 Checkpoint `.safetensors` Tensor Keys & Shapes Contract
Both `trainer_torch.py` and `trainer_mock.py` persist checkpoints at `checkpoints/<protocol>/fold_<f>/best_val.safetensors` and `checkpoints/<protocol>/fold_<f>/final_epoch.safetensors` with identical `F32` state-dict tensor keys and shapes (where `M = len(modalities)`, `P = proj_dim`, `L = latent_dim`, `D_m = modality_dims[m]`):

- For each $m \in \text{modalities}$:
  - `projectors.{m}.0.weight`: `(P, D_m)`
  - `projectors.{m}.0.bias`: `(P,)`
  - `projectors.{m}.1.weight`: `(P,)` (LayerNorm weight)
  - `projectors.{m}.1.bias`: `(P,)` (LayerNorm bias)
- Fusion trunk:
  - `fusion.0.weight`: `(L, M * P)`
  - `fusion.0.bias`: `(L,)`
  - `fusion.1.weight`: `(L,)` (LayerNorm weight)
  - `fusion.1.bias`: `(L,)` (LayerNorm bias)
  - `fusion.4.weight`: `(L, L)`
  - `fusion.4.bias`: `(L,)`
  - `fusion.5.weight`: `(L,)` (LayerNorm weight)
  - `fusion.5.bias`: `(L,)` (LayerNorm bias)
- Frozen-ready classification heads:
  - `head_valence.weight`: `(1, L)`, `head_valence.bias`: `(1,)`
  - `head_arousal.weight`: `(1, L)`, `head_arousal.bias`: `(1,)`
- `__metadata__` (string-to-string): `{"schema_version": "1.0", "mode": ..., "protocol": ..., "fold_id": ..., "checkpoint_type": ..., "epoch": ..., "trainer": ...}`.

### 5.3 Pydantic v2 Schemas (`src/samav/teacher/schemas.py`)
All models use `ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)` and finite-float validators:
- Constants: `OOF_FILENAME = "oof_predictions.parquet"`, `LATENTS_FILENAME = "teacher_latents.parquet"`, `HISTORY_FILENAME = "training_history.parquet"`, `TEACHER_AUDIT_FILENAME = "teacher_audit.json"`, `TEACHER_LOCK_FILENAME = ".teacher.lock"`, `CHECKPOINTS_DIRNAME = "checkpoints"`, `VK_CHECKPOINT_FILENAME = "best_val.safetensors"`, `FINAL_CHECKPOINT_FILENAME = "final_epoch.safetensors"`, `TEACHER_TARGETS: Final[tuple[BaselineTarget, ...]] = ("valence", "arousal", "stress")`, `CHECKPOINT_TYPES: Final[tuple[CheckpointType, ...]] = ("vk", "final")`.
- `TeacherConfusionMatrixCounts`: `tn: int`, `fp: int`, `fn: int`, `tp: int` (all `ge=0`; mirrors `P1-S06` without importing `samav.baselines` to keep `src/samav/teacher/` independent of `samav.baselines`).
- `ModalityInputProvenance`: `modality: Modality`, `encoder_name: EncoderName`, `embedding_dim: int`, `norm_audit_config_hash: str` (64-hex), `encoder_config_hash: str` (64-hex), `input_parquet_sha256: str` (64-hex), `fold_stats_sha256: str` (64-hex), `apply_subject_baseline_centering: bool`, `apply_fold_local_zscore: bool`, `fold_calibration_subset: FoldCalibrationSubset`.
- `FoldTrainingRecord`: `protocol: SplitProtocol`, `fold_id: int`, `fold_seed: int`, `n_train_windows: int`, `n_val_windows: int`, `n_test_windows: int`, `n_excluded_windows: int`, `vk_epoch: int`, `vk_val_auroc_mean: float`, `vk_val_loss: float`, `final_epoch: int`, `final_val_auroc_mean: float`, `final_val_loss: float`, `vk_checkpoint_rel_path: str`, `vk_checkpoint_sha256: str`, `final_checkpoint_rel_path: str`, `final_checkpoint_sha256: str`, `pos_weight_valence: float`, `pos_weight_arousal: float`.
- `CheckpointMetricSummary`: `protocol: SplitProtocol`, `checkpoint_type: CheckpointType`, `target: BaselineTarget`, `num_folds: int`, `n_test_samples: int`, `n_subjects: int`, `balanced_accuracy: float`, `macro_f1: float`, `auroc: float`, `confusion_matrix: TeacherConfusionMatrixCounts`.
- `TeacherAuditReport`: All fields specified in `FS-P1-S11` §4 FR-3, including `teacher_config_hash` (SHA-256 of canonical `TeacherConfig` JSON), `oof_sha256`, `latents_sha256`, `history_sha256`, `fold_records`, `metrics` (18 entries), `latent_median_std_by_checkpoint`, `latent_min_fold_median_std_by_checkpoint`, `hardware: HardwareTelemetry`, `cache_hit`, `elapsed_sec`, `dvc_status`, `mlflow_run_id`, `passed`, `errors`, `warnings`.
- `TeacherDryRunPlan`: Read-only dry-run plan returned by `plan_teacher_dry_run()` (`dataset`, `mode`, `model_name`, `trainer`, `modalities`, `encoders_by_modality`, `is_synthetic`, `processed_dir`, `splits_dir`, `embeddings_root`, `normalized_root`, `teacher_dir`, `manifest_sha256`, `window_ids_sha256`, `split_sha256_by_protocol`, `estimated_latents_bytes`, `max_parquet_bytes`, `n_subjects`, `n_windows`, `total_folds`).
- `TeacherVerificationResult`: `passed: bool`, `teacher_dir: StrictPath`, `mode: TeacherMode`, `audit_report: TeacherAuditReport | None = None`, `errors: tuple[str, ...] = ()`, `warnings: tuple[str, ...] = ()`.
- `MultiModeTeacherVerificationResult`: `passed: bool`, `dataset: str`, `is_synthetic: bool`, `results: dict[TeacherMode, TeacherVerificationResult]`.

---

## 6. Detailed Component Design

### 6.1 `_safetensors_io.py` (Pure-Python F32 Writer & Bounded Header Verifier)
- `write_f32_safetensors(path: Path, tensors: Mapping[str, NDArray[np.float32]], *, metadata: Mapping[str, str] | None = None) -> Path`:
  - Rejects symlinks on `path` and `path.parent`.
  - Validates every array is finite `np.float32` (casts/copies to C-contiguous little-endian `<f4`), builds sorted header dict with `"__metadata__"` (if provided) and `{"dtype": "F32", "shape": list(arr.shape), "data_offsets": [start, end]}`.
  - Encodes header JSON as UTF-8 (`separators=(",", ":")`), writes `struct.pack("<Q", len(header_bytes)) + header_bytes + raw_bytes` to sibling `.tmp` and `os.replace()`s to `path`.
- `inspect_safetensors_header(path: Path, *, max_bytes: int, max_header_bytes: int = 1_048_576, expected_shapes: Mapping[str, tuple[int, ...]] | None = None) -> dict[str, tuple[int, ...]]`:
  - Rejects symlinks, missing files, files `< 9` bytes or `> max_bytes`.
  - Reads first 8 bytes as `<Q` (`header_len`); rejects `header_len == 0`, `header_len > max_header_bytes`, or `8 + header_len > file_size`.
  - Rejects legacy-serialization or ZIP headers (e.g. `header_bytes[:2]` starting with `\x80` or ZIP `PK\x03\x04`).
  - Parses UTF-8 JSON object; checks every tensor entry (excluding `"__metadata__"`) has `dtype == "F32"`, non-negative int `shape`, valid `[start, end]` offsets with `0 <= start <= end`, `end - start == 4 * prod(shape)`, non-overlapping sorted offset intervals covering exactly `file_size - (8 + header_len)` bytes.
  - If `expected_shapes` is provided, asserts exact key-set and shape equality.
- `read_f32_safetensors(path: Path, *, max_bytes: int) -> dict[str, NDArray[np.float32]]`:
  - Calls `inspect_safetensors_header()` first, reads raw tensor bytes, reconstructs `np.frombuffer(..., dtype="<f4").reshape(shape).copy()`, and rejects any non-finite (`NaN`/`Inf`) tensor element.

### 6.2 `model.py` (`TeacherFusionNet` & `safetensors.torch` I/O)
- Uses lazy `torch` / `safetensors.torch` imports inside `model.py` (only imported when `trainer == "torch"`).
- `expected_checkpoint_tensor_shapes(modalities: tuple[Modality, ...], modality_dims: Mapping[Modality, int], *, proj_dim: int, latent_dim: int) -> dict[str, tuple[int, ...]]` (pure-Python helper, also importable by `verifier.py` and `trainer_mock.py` — wait: to keep `verifier.py` and `trainer_mock.py` 100% `torch`-free, place `expected_checkpoint_tensor_shapes()` and `expected_param_count()` in `_safetensors_io.py` or `schemas.py`! Placing them in `_safetensors_io.py` keeps `model.py` strictly lazy-torch!).
- `TeacherFusionNet(nn.Module)`:
  - `self.modalities = modalities`
  - `self.projectors = nn.ModuleDict({m: nn.Sequential(nn.Linear(modality_dims[m], proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(dropout)) for m in modalities})`
  - `self.fusion = nn.Sequential(nn.Linear(len(modalities) * proj_dim, latent_dim), nn.LayerNorm(latent_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(latent_dim, latent_dim), nn.LayerNorm(latent_dim))`
  - `self.head_valence = nn.Linear(latent_dim, 1)`
  - `self.head_arousal = nn.Linear(latent_dim, 1)`
  - `forward(inputs: Mapping[Modality, Tensor]) -> tuple[Tensor, Tensor, Tensor]`: concatenates projected tensors in `self.modalities` order, produces `lt` `(B, L)`, `logit_v = self.head_valence(lt).squeeze(-1)` `(B,)`, `logit_a = self.head_arousal(lt).squeeze(-1)` `(B,)`.
  - `param_count() -> int`: sum of `p.numel()` across all parameters; constructor raises `TeacherError` if `param_count() > max_param_count`.
- `save_teacher_checkpoint(model, path, *, metadata)` converts state dict tensors to contiguous CPU `float32`, writes to sibling `.tmp` via `safetensors.torch.save_file()`, and `os.replace()`s to `path`.
- `load_teacher_checkpoint(model, path, *, max_bytes)` runs `inspect_safetensors_header()` first, then calls `safetensors.torch.load_file(str(path), device="cpu")` and `model.load_state_dict(state, strict=True)`.

### 6.3 `data_loader.py` (4-Tree Resolver, Byte-Budget Guard & Fold Assembler)
- **Dataset-Scoped Directory Resolution (`resolve_teacher_dirs()`):**
  - Resolves `processed_dir`, `splits_dir`, `embeddings_root`, `normalized_root`, and `teacher_dir`.
  - Rejects symlinks at every root and resolved modality leaf (`<embeddings_root>/<m>/<enc>`, `<normalized_root>/<m>/<enc>`).
  - When `not synthetic` and `os.environ.get("SAMAV_COLAB_CACHE_RO", "").strip()` is set, for any of the 4 upstream trees lacking an explicit `--*-dir` override, checks if the local `<data_dir>` path has the required sentinel (`manifest.parquet`, `<first_protocol>.parquet`, or `<m>/<enc>/normalization_audit.json` / `window_embeddings.parquet`); if absent locally and present under `<SAMAV_COLAB_CACHE_RO>/<stage_subdir>/[<dataset>]`, resolves to the read-only Colab cache tree.
- **Pre-Flight Active-Latent Byte-Budget Estimator (`estimate_teacher_latents_bytes()`):**
  - Computes `total_active_split_rows = sum(count(role != "excluded") across all protocols & folds)` — counting **one row per `(protocol, fold_id, window_id)`** with `role != "excluded"` *before* the `× 2` factor for `checkpoint_type in {"vk", "final"}`.
  - Formula (from FS §4 FR-2): `estimated_bytes = total_active_split_rows * 2 * (cfg.latent_dim + 2) * 4 + total_active_split_rows * 48`.
  - **Worked default 5-fold DEAP verification:** `5,120` windows (`32 subjects × 40 trials × 4 windows`) yield `25,600` active split rows (`loso`) + `25,600` (`lso`) + `~17,408` (`bi_disjoint` diagonal, ~`68%` active) `= 68,608` `total_active_split_rows` (`137,216` rows in `teacher_latents.parquet` across `vk` + `final`). At default `latent_dim = 128`: `68,608 × 2 × 130 × 4 + 68,608 × 48 = 74,645,504` bytes (`71.19 MiB`) — leaving `56.8 MiB` (`44%`) headroom below `profile.max_bundle_bytes = 128 MiB` (`134,217,728` bytes), while the actual zstd-compressed Parquet is `~66.2 MB`.
  - Raises `TeacherError` before training if `estimated_bytes > max_allowed_bytes` (locally `cfg.max_parquet_bytes`; remotely in `job_spec.py`, `min(cfg.max_parquet_bytes, profile.max_bundle_bytes)`).
- **Upstream Loading & Provenance Validation (`load_teacher_inputs()`):**
  - Reads `manifest.parquet` projecting **only** `MANIFEST_VERIFY_COLUMNS` (no `audit_*` columns); enforces `--strict-full` (or `not synthetic`) subject & window counts; computes `manifest_sha256` and `window_ids_sha256`.
  - Loads all splits in `splits_cfg.protocols`, verifies `assert_no_leakage()` against `manifest.parquet`, computes `split_sha256_by_protocol`.
  - For each active `(m, enc)`:
    - Reads `<normalized_root>/<m>/<enc>/normalization_audit.json` via `read_bounded_json(..., NormalizationAuditReport)`; asserts `passed == True`, matching `dataset`, `modality`, `encoder_name`, `is_synthetic`, `manifest_sha256`, `window_ids_sha256`, and `split_sha256_by_protocol`.
    - Loads `fold_stats.parquet` and computes `fold_stats_sha256`.
    - If `norm_audit.centered_artifacts_emitted`: loads `<normalized_root>/<m>/<enc>/window_embeddings_centered.parquet`; else loads `<embeddings_root>/<m>/<enc>/window_embeddings.parquet` and asserts `compute_file_sha256() == norm_audit.window_embeddings_sha256`.
    - Verifies exact sorted `window_id` alignment with `manifest.parquet`.
- **Per-Fold Assembly (`assemble_fold_matrices()`):**
  - For a given `(protocol, fold_id)`, applies `apply_fold_zscore(base_table, fold_stats_table, protocol, fold_id)` for each modality where `norm_audit.apply_fold_local_zscore == True`, extracts contiguous `float32` matrices for `role == "train"`, `role == "val"`, and `role == "test"` (ignoring `"excluded"`), and builds aligned binary labels `y_valence`, `y_arousal`, and `y_stress` (`1 if quadrant == "HALV" else 0`).

### 6.4 `trainer_torch.py` & `trainer_mock.py`
- **Deterministic Fold Seeding:**
  - `_PROTOCOL_SEED_OFFSET = {"loso": 0, "lso": 10_000, "bi_disjoint": 20_000}`.
  - `fold_seed = (seed + _PROTOCOL_SEED_OFFSET[protocol] + fold_id) % (MAX_SEED + 1)`.
  - Calls `set_global_seed(fold_seed)`.
- **Clamped Train-Only `pos_weight`:**
  - On `role == "train"` only: if `n_pos > 0 and n_neg > 0`: `clip(n_neg / n_pos, 1.0 / pos_weight_max, pos_weight_max)`; else emit warning and set `1.0`.
- **Training Loop (`trainer_torch.py`):**
  - Isolated `torch.Generator().manual_seed(fold_seed)` shuffling `train` indices (`drop_last=False`).
  - `AdamW(lr=cfg.lr, weight_decay=cfg.weight_decay)` + `CosineAnnealingLR(T_max=cfg.max_epochs)` + `clip_grad_norm_(..., cfg.grad_clip_norm)`.
  - Forward pass under `torch.autocast(device_type="cuda", dtype=amp_dtype)` when CUDA is active; logits cast to `float32` before smoothed `BCEWithLogitsLoss`.
  - Validation after each epoch strictly on `role == "val"` in `eval()` + `torch.inference_mode()`: single-class AUROC falls back to `0.5` with a warning.
  - Deterministic $V_K$ selection (sequential scan, not `argmax`): epoch 1 initializes `best_val.safetensors` (`vk_epoch = 1`, `best_auroc`, `best_loss`); each subsequent epoch `e = 2..max_epochs` updates `best_val.safetensors` iff `val_auroc_mean > best_auroc + 1e-12` or (`abs(val_auroc_mean - best_auroc) <= 1e-12` and `val_loss < best_loss - 1e-12`).
  - At `epoch == max_epochs`, writes `final_epoch.safetensors`.
  - Reloads both `best_val.safetensors` and `final_epoch.safetensors` from disk in `eval()` mode (`float32`), emits active-role `train`/`val`/`test` `(logit_valence, logit_arousal, lt)` in `float32`, and computes `role == "test"` OOF `y_prob` by **casting `float32` logits to `float64` first**, computing numerically stable sigmoid `p_v = sigmoid_f64(float64(logit_valence))` and `p_a = sigmoid_f64(float64(logit_arousal))` in `float64`, and deriving `p_stress = np.clip((1.0 - p_v) * p_a, 0.0, 1.0)` in `float64` (matching `P1-S03`'s `src/samav/data/labels.py` definition `quadrant == "HALV"` $\iff$ `valence_bin == 0 and arousal_bin == 1` and `P1-S06`'s `target_label_from_manifest_row()`, under conditional independence given $L_T$).
- **Pure-NumPy Mock Trainer (`trainer_mock.py`):**
  - Uses `create_numpy_rng(fold_seed)` to initialize projector and fusion weights matching exact `TeacherFusionNet` tensor shapes (`LayerNorm` + `GELU` in NumPy `float32`), computes deterministic latent representations $L_T \in \mathbb{R}^{d_L}$, and solves closed-form L2-regularized ridge linear heads over a deterministic `1..max_epochs` regularization schedule (`lambda_e = weight_decay * (0.85 ** (e - 1))`) strictly on `role == "train"`, evaluating `role == "val"` each epoch for identical $V_K$ vs. `final` selection, writing both `.safetensors` files via `_safetensors_io.write_f32_safetensors()`, reloading via `read_f32_safetensors()`, and emitting exact matching outputs.

### 6.5 `job_spec.py` (Remote Colab & AWS Spot Job Spec Builder)
- `build_remote_teacher_job_spec(*, cfg, dataset_cfg, teacher_cfg, eeg_encoder, ppg_encoder, trainer, backend, gpu_type, synthetic, force, strict_full, skip_cloud, skip_dvc, estimated_latents_bytes=None) -> ComputeJobSpec`:
  - Rejects `backend not in {"colab", "aws_spot"}`, `synthetic=True`, and `trainer == "mock"` (prevents idle remote GPU spend).
  - Resolves `profile = resolve_compute_profile(cfg, backend=backend, gpu_type=gpu_type)`.
  - On `colab`: requires `profile.gdrive_cache_dir is not None` and sets `profile = profile.model_copy(update={"mount_gdrive_ro": True})`.
  - If `estimated_latents_bytes is not None`, enforces `estimated_latents_bytes <= min(teacher_cfg.max_parquet_bytes, profile.max_bundle_bytes)`.
  - `rel_root = f"{teacher_cfg.teacher_subdir}/{dataset_cfg.name}/{teacher_cfg.mode}"`.
  - `output_rel_paths = (f"{rel_root}/{CHECKPOINTS_DIRNAME}", f"{rel_root}/{OOF_FILENAME}", f"{rel_root}/{LATENTS_FILENAME}", f"{rel_root}/{HISTORY_FILENAME}", f"{rel_root}/{TEACHER_AUDIT_FILENAME}")` (5 entries `<< MAX_BUNDLE_ARTIFACTS = 64`; directory-level `checkpoints` packages all fold `.safetensors` cleanly).
  - `dvc_targets`: registered only when `not skip_dvc` and encoders match DVC defaults (`("eeg", "luna")` for `eeg_only`; `("eeg", "luna")` + `("ppg", "normwear2")` for `multimodal`) -> `(f"data/teacher/{dataset_cfg.name}/{teacher_cfg.mode}",)`.
  - `dvc_pull_targets` (on `aws_spot`): `data/processed/<dataset>`, `data/splits/<dataset>`, `data/normalized/<dataset>/eeg/<eeg_encoder>`, plus (when `mode == "multimodal"`) `data/normalized/<dataset>/ppg/<ppg_encoder>` and `data/embeddings/<dataset>/ppg/<ppg_encoder>` (so uncentered PPG embeddings are always pulled).
  - Command string invokes `uv run --frozen --extra gpu samav teacher train <dataset> --mode <mode> --trainer torch --eeg-encoder <eeg_enc> [--ppg-encoder <ppg_enc>] --backend local --skip-cloud --skip-dvc --emit-bundle --reported-backend <backend> --reported-profile <profile_name> [--bundle-dvc-target ...] [--strict-full] [--force]`.

### 6.6 `pipeline.py` (Locking, Staleness-Proof Cache Hit, Atomic Swap & RunBundle)
- **`plan_teacher_dry_run(request)`:** Zero-lock, zero-write validator that resolves dirs, runs `load_teacher_inputs()` (checking symlinks, `--strict-full`, upstream SHA parity, and pre-flight byte-budget), and returns `TeacherDryRunPlan`.
- **`run_teacher_pipeline(request, *, tracking_backend=None)`:**
  - Initializes `lock_warnings: list[str] = []` and acquires `pipeline_lock(teacher_dir / TEACHER_LOCK_FILENAME, timeout_seconds=splits_cfg.lock_timeout_seconds, stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds, warnings=lock_warnings, error_cls=TeacherError)`, merging `lock_warnings` into `TeacherAuditReport.warnings`. The lockfile is unlinked automatically on context exit.
  - **Staleness-Proof Cache Hit:** When `not request.force` and `(teacher_dir / TEACHER_AUDIT_FILENAME).is_file()`, runs `verify_teacher(..., check_dvc=False)`. If `passed == True` AND existing `audit.trainer == request.trainer` AND `audit.seed == cfg.seed` AND `audit.teacher_config_hash == current_teacher_config_hash` AND every modality's `encoder_name` matches request: returns cached result with `cache_hit=True` (still emitting `RunBundle` if `request.emit_run_bundle` is `True`).
  - **Staged Training, Pre-Promotion 5-Gate Verification & Audit-Last Atomic Promotion:**
    - Stages Parquet files as `.staging_<uuid>_*.parquet` and checkpoints in sibling `teacher_dir / f"checkpoints.staging_{run_uuid}"`.
    - Writes `teacher_latents.parquet` with `pq.write_table(..., compression="zstd", use_dictionary=["protocol", "checkpoint_type", "role", "subject_id"])`.
    - Builds an in-memory `candidate_report = TeacherAuditReport(..., passed=False, errors=(), warnings=tuple(all_warnings))` with the staged artifact SHA-256s and evaluates all 5 verifier gates via `evaluate_teacher_dir(..., candidate_report=candidate_report, artifact_paths=staged_paths)` (passing a frozen `TeacherArtifactPaths` mapping `checkpoints_dir=staged_ckpt`, `oof_path`, `latents_path`, `history_path`, `audit_path=None` so Gate 2 resolves checkpoint relative paths under `staged_ckpt` rather than live `checkpoints/`). If `not staged_res.passed`, raises `TeacherError` without mutating any live file; otherwise finalizes `final_report = candidate_report.model_copy(update={"passed": True, "warnings": staged_res.warnings})`.
    - Promotes atomically (audit-last commit marker, matching `P1-S10`):
      1. Unlink live `teacher_audit.json` first (`audit_path.unlink(missing_ok=True)`) so lock-free readers never observe new checkpoints/Parquets paired with a stale old audit.
      2. If live `checkpoints/` exists, `os.replace(live_ckpt, backup_ckpt)` (`checkpoints.old_<uuid>`).
      3. `os.replace(staged_ckpt, live_ckpt)`.
      4. `os.replace(staged_parquet, live_parquet)` for `oof`, `latents`, `history`.
      5. `atomic_write_json(teacher_dir / TEACHER_AUDIT_FILENAME, final_report)` **last** as the commit marker.
      6. On any exception during steps 2–5: if `backup_ckpt.exists()`, remove any partial `live_ckpt` and restore `os.replace(backup_ckpt, live_ckpt)`; leave `teacher_audit.json` absent (audit-last commit marker is sufficient — both Page 9 UI and `verify_teacher()` treat a missing `teacher_audit.json` as "not trained / incomplete" rather than reading partially promoted files), clean up staging paths, and raise `TeacherError`.
      7. In `finally`: `shutil.rmtree(backup_ckpt, ignore_errors=True)`, `shutil.rmtree(staged_ckpt, ignore_errors=True)`, and unlink any leftover `.staging_<uuid>_*.parquet` files so a clean run leaves **only** the 5 declared artifacts (`checkpoints/`, `oof_predictions.parquet`, `teacher_latents.parquet`, `training_history.parquet`, `teacher_audit.json`) inside `teacher_dir` (and zero `.teacher.lock` or staging leftovers inside the DVC `outs:` directory).
  - **Deferred `RunBundle` Emission (`--emit-bundle`):**
    - Writes `data/compute/runs/<bundle_id>/run_bundle.json` with:
      - `job_name = f"teacher-{dataset}-{mode}"`, `run_name = f"teacher-{dataset}-{mode}-{trainer}"`.
      - Non-colliding `params` (6–7 flat keys): `teacher_mode`, `teacher_model_name`, `teacher_trainer`, `teacher_param_count`, `teacher_manifest_sha256`, `teacher_eeg_encoder`, and (when `multimodal`) `teacher_ppg_encoder`.
      - `metrics`: all 18 `(protocol, checkpoint_type, target)` balanced accuracy / macro-F1 / AUROC (`54` keys) + 4 latent std metrics (`58 <= MAX_BUNDLE_METRICS = 128`).
      - `artifact_rel_paths = (f"{rel_root}/{TEACHER_AUDIT_FILENAME}",)` (strictly `teacher_audit.json`, never Parquet/checkpoints).
      - `dvc_targets = request.bundle_dvc_targets`.
  - **Local `dev` MLflow Logging:** When `not request.skip_cloud` and `not request.emit_run_bundle`, logs via `mlflow_run()` under `teacher_cfg.mlflow_experiment_name` (`"samav-teacher"`), logging the same `teacher_*` params, 58 metrics, and `teacher_audit.json`, then backfills `mlflow_run_id` into `teacher_audit.json`.

### 6.7 `verifier.py` (Read-Only Five-Gate Verification)
Defines frozen `TeacherArtifactPaths(checkpoints_dir: Path, oof_path: Path, latents_path: Path, history_path: Path, audit_path: Path | None = None)` and internal `evaluate_teacher_dir(..., *, candidate_report: TeacherAuditReport, artifact_paths: TeacherArtifactPaths) -> TeacherVerificationResult`, which runs all 5 read-only gates against `candidate_report` and `artifact_paths` (resolving fold checkpoint relative paths under `artifact_paths.checkpoints_dir` so staged runs and live runs share the exact same verification code path). `verify_teacher(...) -> TeacherVerificationResult` is a thin read-only wrapper that enforces symlink/size bounds on live `teacher_dir / TEACHER_AUDIT_FILENAME`, returns `passed=False` if `teacher_audit.json` is missing or unparseable, parses `TeacherAuditReport`, and delegates to `evaluate_teacher_dir()` with live `TeacherArtifactPaths`. All 5 gates run in order:
1. **Gate 1 — Provenance, Bounds, `--strict-full` & Schema Completeness:** Symlink & size checks (`max_parquet_bytes`, `max_checkpoint_bytes`, `max_audit_json_bytes`), `TeacherAuditReport` Pydantic parse (or live `audit_path` presence check), exact PyArrow schemas/non-nullability, `--strict-full` (or non-synthetic) expected counts, `oof_sha256`/`latents_sha256`/`history_sha256`, and live upstream SHA parity (`manifest_sha256`, `window_ids_sha256`, `split_sha256_by_protocol`, and per-modality `NormalizationAuditReport` `passed`, `config_hash`, `encoder_config_hash`, `input_parquet_sha256`, `fold_stats_sha256`).
2. **Gate 2 — Dual-Checkpoint Disk & Split Coverage Completeness:** Inspects every `<checkpoints_dir>/<protocol>/fold_<f>/{best_val,final_epoch}.safetensors` via `inspect_safetensors_header(..., expected_shapes=...)` + SHA-256 parity against `fold_records` + rejects any orphan files under `artifact_paths.checkpoints_dir`; checks `training_history.parquet` contiguous `1..max_epochs`; checks `oof_predictions.parquet` 100% coverage of `role == "test"` across `vk`/`final` and 3 targets with zero duplicates; checks `teacher_latents.parquet` 100% coverage of `role in {"train", "val", "test"}` (zero `"excluded"` rows) across `vk`/`final`, exact `manifest.parquet` label/subject parity, and `y_prob` parity against `float64`-cast `sigmoid_f64(float64(logit_valence))`, `sigmoid_f64(float64(logit_arousal))`, and `clip((1.0 - p_v) * p_a, 0.0, 1.0)` within `1e-6` on `role == "test"`.
3. **Gate 3 — Numerical Hygiene:** Zero `NaN`/`Inf` across OOF, latents, logits, history, and checkpoint tensors (`read_f32_safetensors`); `y_prob in [0.0, 1.0]`; `y_pred == (1 if y_prob >= pred_threshold else 0)`.
4. **Gate 4 — Per-Fold & Pooled Anti-Collapse Gate on OOF $L_T$:** Filters `teacher_latents.parquet` to `role == "test"`, computes `pooled_median_dim_std` and `min_fold_median_dim_std` (`ddof=0` in `float64`) for both `vk` and `final`, asserts both `> teacher_cfg.anti_collapse_min_median_std` (`1e-4`), and asserts parity with `teacher_audit.json` within `1e-9`.
5. **Gate 5 — Dual-Checkpoint Metric Recomputation & `vk_epoch` Selection Parity:** Replays the exact sequential `vk_epoch` scan (`epoch 1` initial best; update iff `val_auroc_mean > best_auroc + 1e-12` or `abs(val_auroc_mean - best_auroc) <= 1e-12 and val_loss < best_loss - 1e-12`) over `training_history.parquet` for every fold, checks both classes `{0, 1}` when `splits.require_both_classes == True`, and recomputes all 18 `(protocol, checkpoint_type, target)` Balanced Accuracy, Macro-F1, AUROC, and `TeacherConfusionMatrixCounts` within `1e-9` of `candidate_report`.

---

## 7. Unified CLI Design (`src/samav/cli/teacher.py`)

- Registered in `src/samav/cli/main.py` as `app.add_typer(teacher_app, name="teacher")`.
- **Commands:**
  1. `samav teacher train <dataset>` with all options from FS §4 FR-4 (`--mode multimodal|eeg_only|all`, `--trainer torch|mock`, `--backend local|colab|aws_spot`, `--gpu`, `--export-notebook`, notebook export flags `--out-dir`, `--gdrive-root`, `--sync-mode`, `--rclone-remote`, `--output-mode`, `--embed-source/--no-embed-source`, `--no-auto-disconnect`, `--eeg-encoder`, `--ppg-encoder`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, path overrides `--data-dir`, `--processed-dir`, `--splits-dir`, `--embeddings-dir`, `--normalized-dir`, `--teacher-dir`, `--config-dir`, `-o/--override`, plus hidden `--emit-bundle`, `--reported-backend`, `--reported-profile`, `--bundle-dvc-target`).
     - `--mode all` rejects `--teacher-dir`, `-o teacher=...` group overrides, `--export-notebook`, and `--emit-bundle`, and loops sequentially over `("multimodal", "eeg_only")` loading `teacher=default` then `teacher=eeg_only`.
     - When `--trainer mock` is set (and `-o teacher=mock` was not explicitly passed), `cli/teacher.py` prepends `["teacher.latent_dim=32", "teacher.proj_dim=32", "teacher.max_epochs=6"]` before user `-o` overrides so both single-mode and `--mode all` mock runs stay fast (`< 10s` in CI) while respecting explicit user `-o` overrides.
     - `--export-notebook` requires `--backend colab` and delegates directly to `export_colab_notebook(spec, ...)`.
     - Remote submit (`colab`/`aws_spot` without `--export-notebook`): on non-dry-run `exit_code == 0`, backfills `submit_res.mlflow_run_id` into `teacher_audit.json` under `.teacher.lock` (when non-None) and runs local `verify_teacher()` before exiting `0`.
  2. `samav teacher verify <dataset>` (`--mode multimodal|eeg_only|all`, `--eeg-encoder`, `--ppg-encoder`, `--synthetic`, `--strict-full`, `--skip-dvc`, path overrides, `--config-dir`, `-o/--override`, `--format text|json`).
     - `--mode all` rejects `--teacher-dir` and `-o teacher=...` and outputs `MultiModeTeacherVerificationResult` (or Rich summary tables per mode), exiting `0` iff all modes pass.

---

## 8. SAMAV Workbench UI — Page 9 (`09_teacher_training.py` & `teacher_helpers.py`)

- **State Lifecycle & Isolation:**
  - All sidebar widgets and action state use `teacher_*` keys (`teacher_dataset`, `teacher_synthetic`, `teacher_mode`, `teacher_eeg_encoder`, `teacher_ppg_encoder`, `teacher_trainer`, `teacher_backend`, `teacher_dry_run`, `teacher_last_error`, `teacher_last_banner`).
  - Initialize state keys before reading; process button clicks before rendering KPI/charts; clear stale error/status banners when dataset, synthetic mode, teacher mode, or backend changes.
  - Lock `Dry-run` default to `True` whenever `backend in {"colab", "aws_spot"}` (reusing `default_dry_run_for_backend()`).
  - If `trainer == "torch"` and `backend == "local"` and `not dry_run` and `load_optional_torch() is None`: display an actionable `st.warning(...)` banner with the exact `uv run --frozen --extra gpu samav teacher train ...` command and do not raise a traceback.
  - Missing `teacher_audit.json` (including during an interrupted promotion) is treated as "not trained" and renders the empty-state prompt rather than reading unverified Parquets.
- **Caching (`@st.cache_data`):**
  - `max_entries = teacher_cfg.ui_cache_entries` (`16`), invalidated via `lstat()` `StatToken` tuples (`teacher_audit.json`, `oof_predictions.parquet`, `teacher_latents.parquet`, `training_history.parquet`, `manifest.parquet`, `<protocol>.parquet`, plus optional `eeg_only` audit & `P1-S06` `baseline_summary.json`).
- **Visualizations (Plotly):**
  1. **Dual-Checkpoint KPI Cards:** 5-Gate Status, Bi-Disjoint & LOSO AUROC / Macro-F1 ($V_K$ vs. Final), $V_K$-vs-Final optimism delta badge ($\Delta = \text{AUROC}_{V_K} - \text{AUROC}_{\text{Final}}$), OOF latent median $\sigma$ (pooled & min-fold), and `param_count`.
  2. **Leaderboard & Classical Comparison Chart:** Grouped bar chart comparing Multimodal Teacher ($V_K$, Final), EEG-Only Teacher ($V_K$, Final), and `P1-S06` Classical Baselines (`eeg_classical`, `peripheral_classical`, `multimodal_classical`) across `valence`, `arousal`, `stress` for the selected protocol; gracefully degrades with an informational callout if `eeg_only` or `P1-S06` artifacts are absent.
  3. **Per-Fold Training Curves:** `train_loss`, `val_loss`, and `val_auroc_mean` across epochs with a vertical dashed marker at `vk_epoch`.
  4. **2D PCA of OOF (`role == "test"`) $L_T$:** Reuses `compute_pca_2d()` from `eeg_embeddings_helpers.py`; selectable by `checkpoint_type`, `protocol`, `fold_scope` (defaulting to single-fold `fold_id = 0` for coherent basis alignment, with an optional `"pooled_test"` toggle displaying a cross-fold basis-rotation note), and color (`quadrant`, `subject_id`, `valence_bin`, `arousal_bin`).

---

## 9. MLOps, DVC, Repo Hygiene & Offline CI

- **`.gitignore` & `.dockerignore`:** Add `data/teacher/` and `*.safetensors` to `.gitignore`; add `*.safetensors` to `.dockerignore`; mirror in `tests/test_repo_hygiene.py`.
- **`dvc.yaml`:**
  ```yaml
  train_teacher_deap_multimodal:
    cmd: uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend local --skip-cloud --skip-dvc
    deps:
      - configs/teacher/default.yaml
      - src/samav/teacher
      - data/processed/deap/manifest.parquet
      - data/splits/deap
      - data/normalized/deap/eeg/luna
      - data/normalized/deap/ppg/normwear2
      - data/embeddings/deap/ppg/normwear2
    outs:
      - data/teacher/deap/multimodal
  train_teacher_deap_eeg_only:
    cmd: uv run samav teacher train deap --mode eeg_only --trainer torch --eeg-encoder luna --backend local --skip-cloud --skip-dvc
    deps:
      - configs/teacher/eeg_only.yaml
      - src/samav/teacher
      - data/processed/deap/manifest.parquet
      - data/splits/deap
      - data/normalized/deap/eeg/luna
    outs:
      - data/teacher/deap/eeg_only
  ```
  *(Note: `dvc.yaml` declares only `data/teacher/deap/<mode>`; `.teacher.lock` is released on exit and all staging directories/files are removed in `finally`, so neither lockfiles nor staging artifacts are ever tracked by DVC.)*
- **`.github/workflows/ci.yml`:** Append after the synthetic `samav norm` step (bounded runtime `< 10s` because `--trainer mock` applies base overrides `teacher.latent_dim=32, teacher.proj_dim=32, teacher.max_epochs=6`):
  ```yaml
  - name: Run synthetic teacher training, verification & remote dry-run smoke checks
    run: |
      uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc
      uv run samav teacher verify deap --mode all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc
      SMOKE_TMP_DIR="$(mktemp -d)"
      uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --dry-run --data-dir "${SMOKE_TMP_DIR}" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
      uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --export-notebook --dry-run --data-dir "${SMOKE_TMP_DIR}" --out-dir "${SMOKE_TMP_DIR}/nb" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
      uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend aws_spot --dry-run --data-dir "${SMOKE_TMP_DIR}"
      uv run samav teacher train deap --mode eeg_only --trainer torch --eeg-encoder luna --backend colab --dry-run --data-dir "${SMOKE_TMP_DIR}" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
      uv run samav teacher train deap --mode eeg_only --trainer torch --eeg-encoder luna --backend aws_spot --dry-run --data-dir "${SMOKE_TMP_DIR}"
      rm -rf "${SMOKE_TMP_DIR}"
  ```

---

## 10. Testability & Verification Plan

All tests run 100% offline with zero network calls or cloud credentials using real-shaped synthetic fixtures (`deap_synthetic` -> splits -> mock embeddings -> normalization -> teacher):
- **`tests/test_teacher_pipeline.py`:**
  - `TeacherConfig` invariants (`eeg_only` vs. `multimodal`, `"eda"` rejection with `P1-S13` message, duplicate/out-of-order modalities, `MAX_RUN_PARAMS` drift guard `len(flat) + 7 <= 256` across all presets).
  - `_safetensors_io.py`: round-trip F32 serialization, pickle/ZIP/oversize/corrupt-offset rejection.
  - `data_loader.py`: 4-tree `$SAMAV_COLAB_CACHE_RO` fallback, `--strict-full` failure on 4-subject synthetic data, pre-flight byte-budget failure, default 5-fold DEAP byte-budget margin check (`71.19 MiB <= 128 MiB` `profile.max_bundle_bytes`), uncentered PPG raw-embedding SHA check.
  - End-to-end `trainer_mock.py` + `pipeline.py` for `multimodal` and `eeg_only`: cache-hit idempotency, staleness invalidation on `trainer`/`seed`/`teacher_config_hash`/encoder change, stale-lock recovery with `error_cls=TeacherError` (warning recorded in `TeacherAuditReport.warnings`), `--force` two-step atomic `checkpoints/` swap + audit-last promotion with mid-promotion failure injection (proving `teacher_audit.json` stays absent, `checkpoints/` rolls back, and `verify_teacher()` returns `passed=False`), clean-directory check proving zero `.teacher.lock` or staging leftovers inside `teacher_dir`, and string-only dictionary encoding on `teacher_latents.parquet`.
  - `trainer_torch.py` + `model.py` (`pytest.importorskip("torch")`, `pytest.importorskip("safetensors")`): deterministic dual-checkpoint training, `param_count <= max_param_count`, `safetensors.torch.load_file()` interop on both torch-written and `_safetensors_io.py`-written checkpoints.
  - `job_spec.py` & `RunBundle`: `colab` `mount_gdrive_ro=True` & `gdrive_cache_dir` enforcement, `aws_spot` `dvc_pull_targets` (including uncentered PPG embeddings), `--synthetic`/`--trainer mock` rejection, pre-flight `profile.max_bundle_bytes` check, `sync_run_bundle()` replay under default `SamavConfig` with zero param collisions, and `--export-notebook --dry-run`.
  - CLI `samav teacher train/verify` (`--mode all`, `--dry-run`, `--format json`, `--mode all` rejection of `--teacher-dir` / `-o teacher=...`).
  - `dvc.yaml` stage declaration check (`train_teacher_deap_multimodal`, `train_teacher_deap_eeg_only`).
- **`tests/test_teacher_verifier.py`:**
  - Adversarial tests proving all 5 gates fail loudly (`passed=False`, CLI exit `1`) on: missing/corrupt/legacy-header/orphan `.safetensors`, missing `vk` or `final`, missing `train`/`val`/`test` latent rows, leaked `"excluded"` latent rows, logit-to-`y_prob` mismatch, `NaN`/`Inf`, metric/`vk_epoch` sequential-scan tampering, single-fold opposite-sign collapsed $L_T$ (caught by `min_fold_median_dim_std`), pooled collapsed $L_T$, and upstream manifest/split/normalization hash drift.
- **`tests/test_ui_teacher.py`:**
  - Pure helper tests (`teacher_helpers.py`) + `streamlit.testing.v1.AppTest` tests for Page 9 (`teacher_*` session keys, dual-checkpoint KPI cards, classical comparison graceful degradation, single-fold vs. pooled-test PCA, missing-`torch` banner).
- **Exact Quality-Gate Commands (verbatim from `.github/workflows/ci.yml`):**
  ```bash
  uv run ruff format --check .
  uv run ruff check . && uv run mypy && uv run pytest
  ```
