---
title: "SAMAV Feature Spec P1-S11: Multimodal Teacher Training & Dual Checkpoints"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S11"
version: "0.3"
status: "Ready for Implementation"
date: 2026-12-27
tags:
  - SAMAV
  - phase-1
  - R1-2
  - feature-spec
  - P1-S11
  - teacher-model
  - multimodal-fusion
  - dual-checkpoints
  - MLOps
  - streamlit
aliases:
  - P1-S11 Spec
  - SAMAV P1-S11 Multimodal Teacher
---

# Feature Spec P1-S11: Multimodal Teacher Training & Dual Checkpoints

> [!abstract] Feature Summary
> This specification defines **P1-S11 (v0.3)**, the fifth story of **SAMAV Release R1.2**. It trains the compact **Multimodal Teacher** ($L_T$) on normalized cached foundation embeddings (**P1-S10**: **EEG** + **PPG**, pre-wired for **P1-S13** **EDA**) across **P1-S04**'s **LOSO**, **LSO**, and **Bi-Disjoint** splits, plus the **EEG-Only Teacher** ablation required for **Gate 1**. It enforces strict **dual-checkpoint reporting** ($V_K$ selected strictly on `role == "val"` vs. Fixed Final Epoch), persists pickle-free `.safetensors` checkpoints (including a zero-torch pure-Python `.safetensors` writer/header-verifier for CPU CI), exports pooled out-of-fold predictions (`oof_predictions.parquet`) aligned with **P1-S06** and active-role Teacher latents + logits (`teacher_latents.parquet`) for **P1-S12**, **P1-S16**, and **Phase 2**, runs across **Local**, **Colab Pro** (CLI and 1-cell Colab Web `.ipynb`), or **AWS Spot** via **P1-S07**, and adds **Page 9 (`09_teacher_training.py`)** to the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S11` |
| **Version** | `0.3` (Spec-reviewed & aligned with live `P1-S04`, `P1-S06`, `P1-S07`, and `P1-S10` contracts: active-role + logit `teacher_latents.parquet` with string-only PyArrow dictionary encoding, pre-flight byte-budget checks & `128 MiB` `max_bundle_bytes`, split `multimodal` & `eeg_only` DVC stages + CLI `--mode all` loop with `full_multimodal` reserved for `P1-S13`, dataset-scoped `--embeddings-dir`/`--normalized-dir` roots + 4-tree `$SAMAV_COLAB_CACHE_RO` & `--export-notebook` parity, staleness-proof cache hits + cross-platform atomic `checkpoints/` swap, pure-PyTorch `trainer_torch.py` + wire-compatible pure-Python `.safetensors`, and 5-gate verification with per-fold + pooled anti-collapse guards) |
| **Phase / Release** | Phase 1 / R1.2 (Frozen Foundation Multimodal Teacher — DEAP) |
| **Dependencies** | `P1-S04` (Leak-Free Splits), `P1-S06` (Frozen Classical Yardstick), `P1-S07` (Hybrid GPU Compute), `P1-S10` (Baseline Normalization & `apply_fold_zscore`) |
| **Unblocks** | `P1-S12` (Paired Subject-Level Bootstrap CI & Gate 1), `P1-S13` (EDA Modality Extension), `P1-S16` (Subject-Identity Linear Probe Audit), `Phase 2` (Frozen Teacher Distillation) |

---

## 1. Solution Validation & Design Decisions

### 1.1 Locked Architectural Resolutions & Cross-Phase Contracts (`SPEC-1`, `SPEC-2`, `SPEC-3` Resolved)

Per human review and empirical verification against live `P1-S04`–`P1-S10` code and PyArrow benchmarks, `P1-S11` locks three cross-phase contracts:

1. **Active-Roles + Logits `teacher_latents.parquet` Cache & Remote Tarball Budget (`SPEC-1` — Option 1B Approved):**
   * `teacher_latents.parquet` emits all active fold roles `role in {"train", "val", "test"}` (excluding `"excluded"`) across `checkpoint_type in {"vk", "final"}` alongside `logit_valence` (`float32`) and `logit_arousal` (`float32`). This enables **$100\%$ cache-first, fold-matched Phase 2 distillation** ($\mathcal{L}_{\text{contrastive}}(L_S, L_T) + \mathcal{L}_{\text{KL}}(P_S, P_T)$ plus `R2.2` BioKD confidence gating strictly on each fold's `train`/`val` windows) and **torch-free single-fold `P1-S16` subject-identity linear probes**, while `role == "test"` filtering recovers the exact OOF slice for Gate 4 anti-collapse checks and Page 9 2D PCA.
   * **PyArrow Dictionary-Bloat Guard, Pre-Flight Size Guard & Remote `max_bundle_bytes` Alignment:** Default PyArrow `use_dictionary=True` builds dictionary pages on high-cardinality `float32` latent columns (`~102.3 MB` on `137,216` 5-fold DEAP rows). `pipeline.py` passes `use_dictionary=["protocol", "checkpoint_type", "role", "subject_id"]` when writing `teacher_latents.parquet`, cutting file size to `~66.2 MB` with zero precision loss. To ensure `teacher_latents.parquet` (`~66 MB`) + `30` `.safetensors` checkpoints (`~10–27 MB`) transfer cleanly across remote `colab` and `aws_spot` tarballs (`safe_extract_tarball` enforces `max_file_bytes = max_bundle_bytes` and `max_total_bytes = 2 * max_bundle_bytes`), `ComputeConfig.max_bundle_bytes` upper bound in `src/samav/config/schema.py` is raised to `268_435_456` (`256 MiB`, matching `max_parquet_bytes`), `configs/compute/{colab_gpu,spot_gpu,heavy_gpu}.yaml` set `max_bundle_bytes: 134217728` (`128 MiB`), `data_loader.py` / `job_spec.py` enforce a pre-flight estimated byte-budget check against `max_parquet_bytes` (and remote `profile.max_bundle_bytes`) so high-`k_folds` overrides fail fast before GPU spend, and `RunBundle.artifact_rel_paths` is restricted strictly to `teacher_audit.json` (versioning Parquet and checkpoints via DVC rather than MLflow run artifacts).
2. **Mode-Keyed Canonical Directories, Split DVC Stages & `P1-S13` Mode Reservation (`SPEC-2` — Option 2A Approved):**
   * Teacher outputs live at canonical encoder-agnostic paths `data/[synthetic/]teacher/<dataset>/<mode>/` (`mode in {"multimodal", "eeg_only"}` in `R1.2`), keeping `P1-S12`, `P1-S16`, Page 9, and Phase 2 path lookups deterministic across real (`luna` + `normwear2`) and CI (`mock`) encoders while locking cryptographic per-modality encoder provenance in `teacher_audit.json` (ad-hoc encoder ablations such as `--eeg-encoder reve` use `--teacher-dir`).
   * **Preserving `R1.2` for `R1.3` Comparison:** `P1-S13` (`R1.3`, `eeg + ppg + eda`) is pre-reserved the distinct mode slug `full_multimodal` (`data/[synthetic/]teacher/<dataset>/full_multimodal/`) so adding EDA never overwrites `R1.2`'s `data/teacher/deap/multimodal` (`eeg + ppg`) benchmark.
   * **Independent DVC Stages & CLI `--mode all` Loop:** `dvc.yaml` registers two separate stages—`train_teacher_deap_multimodal` and `train_teacher_deap_eeg_only`—so remote Colab/Spot runs for either mode pass `_resolve_registered_dvc_target()` independently and PPG edits do not invalidate `eeg_only`. `TeacherConfig.mode` remains strictly `Literal["multimodal", "eeg_only"]` in `R1.2`, while `samav teacher train/verify --mode all` loops sequentially over `("multimodal", "eeg_only")` at the CLI layer (mirroring `samav norm run --modality all`).
3. **Pure-PyTorch Fold Trainer & Pickle-Free `.safetensors` (`SPEC-3` — Option 3A Approved):**
   * `src/samav/teacher/trainer_torch.py` implements a deterministic pure-PyTorch `AdamW` + `CosineAnnealingLR` loop saving directly via `safetensors.torch.save_file()` without `pytorch-lightning` `Trainer` / `.ckpt` pickle overhead across 15+ cached-embedding folds, aligned with `Solution Specificaiton.md` §6.1.
4. **Conditional Independence of Derived `stress` (`HALV`) Probability:**
   * Because **Phase 2** freezes strictly two shared linear classification heads (`head_valence`, `head_arousal`), `P1-S11` derives $P(\text{stress} = 1) = P(\text{HALV}) = (1 - P(V = 1)) \cdot P(A = 1)$ assuming conditional independence of binary Valence and Arousal given $L_T$. Both `y_true` (`1 if quadrant == "HALV" else 0`) and `y_pred` (`1 if y_prob >= pred_threshold else 0`) match `P1-S06` (`target_label_from_manifest_row()`).

### 1.2 Core Engineering Decisions

1. **Modular Modality-List Fusion Architecture (`TeacherFusionNet`):**
   * Build a compact PyTorch fusion network (`src/samav/teacher/model.py`, capped at `max_param_count = 1_000_000`, default $\sim 0.25\text{--}0.40\text{M}$ parameters) accepting an ordered `modality_dims: dict[Modality, int]` mapping (sorted canonically by `modalities: tuple[Modality, ...]`):
     * **Per-Modality Projection Tower:** For each modality $m \in \text{modalities}$ (`eeg`, `ppg`, and `P1-S13` `eda`): `Linear(D_m, proj_dim) -> LayerNorm(proj_dim) -> GELU -> Dropout(dropout)`.
     * **Shared Latent Space ($L_T$):** Concatenated projections (`len(modalities) * proj_dim`) map via `Linear(len(modalities) * proj_dim, latent_dim) -> LayerNorm(latent_dim) -> GELU -> Dropout(dropout) -> Linear(latent_dim, latent_dim) -> LayerNorm(latent_dim)` to produce normalized shared latent $L_T \in \mathbb{R}^{d_L}$ (default $d_L = 128$).
     * **Separate Frozen-Ready Decision Heads:** `head_valence: Linear(latent_dim, 1)` and `head_arousal: Linear(latent_dim, 1)`—matching **Phase 2**'s exact shared-head distillation contract.
   * Passing `modalities=("eeg", "ppg")` trains the **Multimodal Teacher** (`model_name="multimodal_teacher"`); passing `modalities=("eeg",)` trains the **EEG-Only Teacher** (`model_name="eeg_only_teacher"`); passing `modalities=("eeg", "ppg", "eda")` in `P1-S13` (`full_multimodal`) requires zero model code changes.
2. **Derived `stress` (HALV) Probability & Exact `P1-S06` / `P1-S12` OOF Schema Parity:**
   * Train `head_valence` and `head_arousal` jointly with class-balanced `BCEWithLogitsLoss` in `float32`, and compute $P(\text{stress}) = \text{clip}((1.0 - \sigma(\text{logit}_V)) \cdot \sigma(\text{logit}_A), 0.0, 1.0)$ deterministically at inference.
   * `oof_predictions.parquet` includes `"model_name"` (`"multimodal_teacher"` or `"eeg_only_teacher"`) alongside `"checkpoint_type"` (`"vk"` or `"final"`) and uses the exact non-nullable Arrow dtypes (`int64` IDs/labels, `float64` `y_prob`) of `P1-S06` (`OOF_ARROW_SCHEMA`) so `P1-S12` joins classical and Teacher OOF predictions without type coercion.
3. **Strict Dual-Checkpoint Reporting ($V_K$ vs. Fixed Final Epoch) in Wire-Compatible `.safetensors`:**
   * For every `(protocol, fold_id)`, train for a locked `max_epochs` schedule and persist **both** checkpoints in pickle-free `.safetensors` format (strictly forbidding `torch.save`, `torch.load`, and `pickle` across `src/samav/teacher/`):
     * **`vk` (`best_val.safetensors`):** Epoch in `[1, max_epochs]` maximizing mean `role == "val"` AUROC across Valence and Arousal (with deterministic tie-breaking on lower `val_loss`, then earlier epoch; strictly never touching `role == "test"`).
     * **`final` (`final_epoch.safetensors`):** Deterministic final epoch (`max_epochs`).
   * Because `safetensors` lives in the optional `gpu` dependency group (uninstalled in GitHub Actions CPU CI), `src/samav/teacher/_safetensors_io.py` implements a bounded, pure-Python + NumPy `.safetensors` binary writer and header validator (`8-byte LE uint64 header_len + UTF-8 JSON header + contiguous F32 tensor bytes`, $100\%$ wire-compatible with `safetensors.torch.load_file()`). Both `trainer_mock.py` and `verifier.py` work completely without `torch` or `safetensors` installed.
4. **Exact Consumption of Live `P1-S10` Normalization Artifacts (Dataset-Scoped Modality Roots, 4-Tree `$SAMAV_COLAB_CACHE_RO` Fallback & Zero Re-Scaling Drift):**
   * Resolve upstream directories consistently across single- and multi-modality modes: `--processed-dir`, `--splits-dir`, `--embeddings-dir`, and `--normalized-dir` all resolve to **dataset-scoped roots** (`<data_dir>/[synthetic/]<stage>/<dataset>` by default, with `$SAMAV_COLAB_CACHE_RO` read-only fallback across all four trees when `not synthetic` and no explicit `--*-dir` override is provided), under which each active `(m, enc)` resolves at `<embeddings_root>/<m>/<enc>/` and `<normalized_root>/<m>/<enc>/`.
   * For each active modality `(m, enc)`:
     * Validate `<normalized_root>/<m>/<enc>/normalization_audit.json` (`passed == True`, matching `manifest_sha256`, `window_ids_sha256`, and `split_sha256_by_protocol`, plus `assert_no_leakage()` on live `P1-S04` splits without reading any `audit_*` manifest columns).
     * Load base window embeddings from `<normalized_root>/<m>/<enc>/window_embeddings_centered.parquet` when `normalization_audit.centered_artifacts_emitted == True` (default for `eeg`), or from `<embeddings_root>/<m>/<enc>/window_embeddings.parquet` (verifying `compute_file_sha256() == normalization_audit.window_embeddings_sha256`) when `centered_artifacts_emitted == False` (default for `ppg` and `eda`).
     * Inside each `(protocol, fold_id)`, apply `P1-S10`'s `apply_fold_zscore()` against `<normalized_root>/<m>/<enc>/fold_stats.parquet` iff `normalization_audit.apply_fold_local_zscore == True`, fitting zero additional scalers on `train`, `val`, or `test`.
5. **Torch-Lazy & Pandas-Free Boundary Isolation + MLflow `MAX_RUN_PARAMS` & Deferred-Sync Safety:**
   * Keep `__init__.py`, `schemas.py`, `_safetensors_io.py`, `data_loader.py`, `trainer_mock.py`, `job_spec.py`, `pipeline.py`, `verifier.py`, and `cli/teacher.py` $100\%$ `torch`- and `safetensors`-free (`pipeline.py` lazy-imports `trainer_torch` strictly when `trainer == "torch"`), and keep all `src/samav/teacher/*.py` PyArrow-first (`pandas`-free).
   * Keep `TeacherConfig` flat and $\le 22$ fields so `SamavConfig` (currently `222` flattened params) stays $\le 244$, and prefix all `RunBundle.params` keys with non-dotted `teacher_*` identifiers ($\le 7$ keys, total $\le 251 \le \text{MAX\_RUN\_PARAMS} = 256$) so deferred `samav compute sync` under default `SamavConfig` never hits `_compute_extra_bundle_params()` key collisions across `multimodal` vs. `eeg_only` bundles.

---

## 2. Objective and Scope

### 2.1 Objective
Train, verify, and version the **DEAP Multimodal Teacher** ($L_T$) and **EEG-Only Teacher** across **LOSO**, **LSO**, and **Bi-Disjoint** splits under strict dual-checkpoint hygiene ($V_K$ vs. Fixed Final Epoch), producing pickle-free `.safetensors` checkpoints, pooled out-of-fold predictions for **P1-S12**, and fold-matched active-role Teacher latents + logits for **P1-S16** and **Phase 2**.

### 2.2 In Scope (P1-S11)
* **Configuration, Compute Archive Ceiling & Domain Error Extensions (`src/samav/config/schema.py`, `src/samav/errors.py`, `configs/teacher/`, `configs/compute/`):**
  * `TeacherError(SamavError)` in `src/samav/errors.py` ($100\%$ stdlib-only).
  * Raise `ComputeConfig.max_bundle_bytes` upper bound in `src/samav/config/schema.py` from `104_857_600` (`100 MiB`) to `268_435_456` (`256 MiB`) and update `max_bundle_bytes: 134217728` (`128 MiB`) in `configs/compute/{colab_gpu,spot_gpu,heavy_gpu}.yaml` so active-role `teacher_latents.parquet` + multi-fold `.safetensors` tarballs transfer within configured remote bounds.
  * Type literals `TeacherMode = Literal["multimodal", "eeg_only"]` (`"full_multimodal"` reserved for `P1-S13`), `TeacherTrainerName = Literal["torch", "mock"]`, `CheckpointType = Literal["vk", "final"]`, `TeacherModelName = Literal["multimodal_teacher", "eeg_only_teacher"]`, `TeacherLatentRole = Literal["train", "val", "test"]`, and `TeacherConfig` in `src/samav/config/schema.py` (composed into `SamavConfig.teacher: TeacherConfig | None = None` via `- teacher: default` in `configs/config.yaml`, $\le 22$ flat fields total):
    * Architecture & optimization: `mode` (`"multimodal"` | `"eeg_only"`), `modalities` (`tuple[Modality, ...]`, non-empty unique), `latent_dim` (`128`, `ge=4, le=1024`), `proj_dim` (`128`, `ge=4, le=1024`), `dropout` (`0.3`, `ge=0.0, lt=1.0, allow_inf_nan=False`), `lr` (`1e-3`, `gt=0.0, le=1.0, allow_inf_nan=False`), `weight_decay` (`1e-2`, `ge=0.0, le=10.0, allow_inf_nan=False`), `batch_size` (`64`, `ge=1, le=4096`), `max_epochs` (`40` in `default.yaml`/`eeg_only.yaml`; `6` in `mock.yaml`; `ge=1, le=500`), `grad_clip_norm` (`1.0`, `gt=0.0, le=100.0, allow_inf_nan=False`), `label_smoothing` (`0.0`, `ge=0.0, le=0.2, allow_inf_nan=False`), `pos_weight_max` (`10.0`, `ge=1.0, le=100.0, allow_inf_nan=False`, with reciprocal lower clamp `1.0 / pos_weight_max`), `pred_threshold` (`0.5`, `gt=0.0, lt=1.0, allow_inf_nan=False`), `anti_collapse_min_median_std` (`1e-4`, `gt=0.0, le=1.0, allow_inf_nan=False`), `max_param_count` (`1_000_000`, `ge=16, le=5_000_000`).
    * Paths, tracking & security bounds: `teacher_subdir` (`"teacher"`), `synthetic_teacher_subdir` (`"synthetic/teacher"`), `mlflow_experiment_name` (`"samav-teacher"`), `max_parquet_bytes` (`268_435_456`, `ge=1024`), `max_checkpoint_bytes` (`33_554_432`, `ge=1024`), `max_audit_json_bytes` (`4_194_304`, `ge=1024`), `ui_cache_entries` (`16`, `ge=1, le=256`). (Lock/DVC/manifest/split bounds reuse `SplitsConfig` and `DatasetConfig` to stay well inside `MAX_RUN_PARAMS = 256`.)
    * Cross-field `@model_validator(mode="after")` invariants on `TeacherConfig`: enforces `mode == "eeg_only"` $\iff$ `modalities == ("eeg",)` and `mode == "multimodal"` $\iff$ `modalities == ("eeg", "ppg")` in `R1.2` (rejecting `"eda"` with an actionable `P1-S13` error until `full_multimodal` lands, and rejecting duplicate or out-of-order entries), plus distinct `_validate_safe_rel_posix_path()` validation on `teacher_subdir` and `synthetic_teacher_subdir`.
  * Locked Hydra configs: `configs/teacher/default.yaml` (`mode: multimodal`, `modalities: [eeg, ppg]`), `configs/teacher/eeg_only.yaml` (`mode: eeg_only`, `modalities: [eeg]`), and `configs/teacher/mock.yaml` (fast deterministic CI override profile).
* **Modular Teacher Engine (`src/samav/teacher/`):**
  * `schemas.py`: Pure **Pydantic v2** (`strict=True, extra="forbid", frozen=True`) contracts (`ModalityInputProvenance`, `FoldTrainingRecord`, `CheckpointMetricSummary`, `TeacherAuditReport`, `TeacherDryRunPlan`, `TeacherVerificationResult`, `MultiModeTeacherVerificationResult`).
  * `_safetensors_io.py`: Pure-Python + NumPy `.safetensors` F32 serializer and bounded header/byte-length verifier (zero `torch`/`safetensors` imports; $100\%$ wire-compatible with `safetensors.torch`).
  * `data_loader.py`: Dataset-scoped directory resolver (with 4-tree `$SAMAV_COLAB_CACHE_RO` read-only fallback), `--strict-full` subject/window count checker, pre-flight active-latent byte-budget validator, upstream provenance validator (`P1-S03` manifest without `audit_*` columns, `P1-S04` splits + `assert_no_leakage()`, `P1-S08`/`P1-S09` raw embeddings when uncentered, `P1-S10` `normalization_audit.json` + `fold_stats.parquet`), and per-`(protocol, fold_id)` `apply_fold_zscore()` data assembler.
  * `model.py`: Lazy-torch `TeacherFusionNet` + `safetensors.torch.save_file` / `load_file` helpers and `param_count() <= max_param_count` guard.
  * `trainer_torch.py`: Deterministic pure-PyTorch fold trainer (`set_global_seed`, `resolve_amp_dtype()` with `float32` loss/metric accumulation, `AdamW` + `CosineAnnealingLR`, clamped class-weighted smoothed BCE, single-class `val` AUROC guard, deterministic $V_K$ tie-breaking, dual `.safetensors` persistence).
  * `trainer_mock.py`: Pure-NumPy deterministic ridge/linear-projection fold trainer producing real `.safetensors` checkpoints via `_safetensors_io.py` and identical schemas for zero-torch CPU CI.
  * `job_spec.py`: Torch-free `ComputeJobSpec` builder for `colab` and `aws_spot` (single-mode job scoping, `colab` `gdrive_cache_dir` + `mount_gdrive_ro=True` enforcement, pre-flight `profile.max_bundle_bytes` budget check, directory-level `checkpoints` packaging to stay within `MAX_BUNDLE_ARTIFACTS = 64`, complete `dvc_pull_targets` including uncentered raw embeddings, and `--synthetic`/`--trainer mock` remote guards).
  * `pipeline.py`: `plan_teacher_dry_run()` (zero-lock/zero-write local dry-run validator) and `.teacher.lock`-guarded orchestrator with staleness-proof cache-hit idempotency (`verify_teacher()` + `trainer`, `seed`, `teacher_config_hash`, and encoder parity), cross-platform two-step atomic `checkpoints/` directory swap + atomic Parquet staging, string-only PyArrow dictionary encoding on `teacher_latents.parquet`, post-write 5-gate verification, `RunBundle` emission (`--emit-bundle`, non-colliding `teacher_*` params, `artifact_rel_paths` restricted strictly to `teacher_audit.json`), and `dev` **MLflow** logging.
  * `verifier.py`: Read-only 5-gate provenance, dual-checkpoint & active-role coverage completeness (including pure-Python `.safetensors` header & tensor-shape checks), OOF metric recomputation parity, numerical hygiene, and per-fold + pooled OOF `role == "test"` $L_T$ anti-collapse verifier.
* **Unified CLI Extension (`samav teacher ...`):** `samav teacher train <dataset>` and `samav teacher verify <dataset>` supporting `--mode multimodal|eeg_only|all` (CLI-level sequential loop for `all`), Colab Web `--export-notebook` (delegating to `P1-S07`'s `export_colab_notebook()`), post-submit remote verification & `mlflow_run_id` backfill, full path-override, `--strict-full`, `--gpu`, `-o/--override`, and remote `RunBundle` flag parity.
* **SAMAV Workbench UI — Page 9 (`09_teacher_training.py`, `teacher_helpers.py`, `src/samav/ui/app.py`):** Dual-checkpoint ($V_K$ vs. Fixed Final Epoch) KPI cards, Multimodal vs. EEG-Only vs. `P1-S06` Classical comparison chart (with graceful missing-series and missing-`torch` banners), per-fold training/validation curves marking `vk_epoch`, and `lstat()`-invalidated `@st.cache_data` 2D **PCA** of OOF (`role == "test"`) $L_T$ with a single-fold default selector (`fold_id = 0` for coherent latent-basis alignment, plus optional pooled-test view).
* **DVC, MLflow, Repo Hygiene, Layer Boundary & Offline CI:** Updates `.gitignore`, `.dockerignore`, and `tests/test_repo_hygiene.py` (`data/teacher/`, `*.safetensors`), registers `train_teacher_deap_multimodal` and `train_teacher_deap_eeg_only` in `dvc.yaml`, extends `tests/test_boundaries.py` (AST + subprocess probes), and adds offline CI checks and unit suites (`test_teacher_pipeline.py`, `test_teacher_verifier.py`, `test_ui_teacher.py`).

### 2.3 Out of Scope (Deferred to Later Stories)
* Formal paired subject-level bootstrap $95\%$ confidence intervals, DEAP Concordance delta testing, and **Gate 1** sign-off (`P1-S12`).
* Adding **EDA** (**EDAMAME**) to the Teacher under mode `full_multimodal` (`P1-S13` — plugs directly into `TeacherConfig.modalities`).
* **MAHNOB-HCI** cross-dataset Teacher validation (`P1-S14`, `P1-S15`).
* Subject-identity linear probe audit on $L_T$ (`P1-S16`) and final Gate 1 Teacher freeze (`P1-S17`).

---

## 3. Modular Architecture and Repository Additions

### 3.1 High-Level Data Flow

```text
  data/[synthetic/]normalized/<dataset>/{eeg,ppg}/<encoder>/   (P1-S10: normalization_audit.json, fold_stats.parquet,
                 +                                              [window_embeddings_centered.parquet if centered])
  data/[synthetic/]embeddings/<dataset>/{eeg,ppg}/<encoder>/   (P1-S08/S09: window_embeddings.parquet if uncentered)
                 +
  data/[synthetic/]splits/<dataset>/{loso,lso,bi_disjoint}.parquet  (P1-S04: assert_no_leakage verified)
                 +
  data/[synthetic/]processed/<dataset>/manifest.parquet             (P1-S03: non-audit columns ONLY)
                        |
                        v  (Hydra: configs/teacher/{default,eeg_only,mock}.yaml)
        src/samav/teacher/pipeline.py  (Local CPU/GPU | Colab Pro CLI/Web | AWS Spot via P1-S07)
           ├── Calls P1-S10 apply_fold_zscore() per (protocol, fold_id)
           ├── Trains TeacherFusionNet -> Latent L_T + head_valence + head_arousal
           └── Saves BOTH checkpoints per fold: best_val.safetensors (V_K) & final_epoch.safetensors
                        |
                        v
        data/[synthetic/]teacher/<dataset>/<mode>/   (mode in {"multimodal", "eeg_only"}; "full_multimodal" reserved for P1-S13)
           ├── checkpoints/<protocol>/fold_<f>/{best_val,final_epoch}.safetensors
           ├── oof_predictions.parquet       (protocol, model_name, checkpoint_type, target, fold_id, window_id, subject_id, y_true, y_prob, y_pred)
           ├── teacher_latents.parquet       (protocol, fold_id, checkpoint_type, role, window_id, subject_id, logit_valence, logit_arousal, lt_0..d_L-1)
           ├── training_history.parquet      (protocol, fold_id, epoch, train_loss, val_loss, val_auroc_valence, val_auroc_arousal, val_auroc_mean)
           └── teacher_audit.json            (TeacherAuditReport — Pydantic v2 Validated)
                        |
            +-----------+-----------+
            v                       v
  CLI: samav teacher verify   UI: 09_teacher_training.py
            |
            v
  DVC (dev S3: multimodal & eeg_only) + MLflow (dev: V_K & Final metrics + teacher_audit.json)
```

### 3.2 Files Added or Updated in `samav/`

```text
samav/
├── .gitignore                                 # Updated: adds `data/teacher/` and `*.safetensors`
├── .dockerignore                              # Updated: adds `*.safetensors`
├── configs/
│   ├── config.yaml                            # Updated: adds `- teacher: default` to defaults
│   ├── compute/
│   │   ├── colab_gpu.yaml                     # Updated: max_bundle_bytes 52428800 -> 134217728 (128 MiB)
│   │   ├── spot_gpu.yaml                      # Updated: max_bundle_bytes 52428800 -> 134217728 (128 MiB)
│   │   └── heavy_gpu.yaml                     # Updated: max_bundle_bytes 52428800 -> 134217728 (128 MiB)
│   └── teacher/
│       ├── default.yaml                       # Multimodal Teacher (eeg + ppg, d_L=128, max_epochs=40)
│       ├── eeg_only.yaml                      # EEG-Only Teacher ablation (eeg, d_L=128, max_epochs=40)
│       └── mock.yaml                          # Pure-NumPy deterministic CI profile (max_epochs=6)
├── dvc.yaml                                   # Updated: adds `train_teacher_deap_multimodal` & `train_teacher_deap_eeg_only`
├── .github/workflows/ci.yml                   # Updated: adds offline synthetic `samav teacher train/verify` & remote dry-runs
├── src/
│   └── samav/
│       ├── errors.py                          # Updated: adds TeacherError(SamavError)
│       ├── config/
│       │   └── schema.py                      # Updated: adds TeacherConfig, SamavConfig.teacher & ComputeConfig max_bundle_bytes<=256 MiB
│       ├── cli/
│       │   ├── main.py                        # Updated: registers `teacher_app` (`samav teacher ...`)
│       │   └── teacher.py                     # New: `samav teacher train` & `samav teacher verify` (--mode all & --export-notebook)
│       ├── teacher/
│       │   ├── __init__.py
│       │   ├── schemas.py                     # Pure Pydantic v2 audit, dry-run, history & verification schemas
│       │   ├── _safetensors_io.py             # Pure-Python/NumPy F32 safetensors writer & header validator
│       │   ├── data_loader.py                 # 4-tree path resolver, byte-budget check, provenance checker & fold assembler
│       │   ├── model.py                       # Lazy-torch TeacherFusionNet + safetensors.torch I/O
│       │   ├── trainer_torch.py               # Deterministic pure-PyTorch dual-checkpoint fold trainer
│       │   ├── trainer_mock.py                # Pure-NumPy deterministic mock trainer for lean CPU CI
│       │   ├── job_spec.py                    # Remote ComputeJobSpec builder (Colab CLI/Web / AWS Spot)
│       │   ├── pipeline.py                    # `.teacher.lock`-guarded orchestrator, atomic swap + RunBundle
│       │   └── verifier.py                    # 5-gate integrity, dual-checkpoint & per-fold/pooled anti-collapse verifier
│       └── ui/
│           ├── app.py                         # Updated: adds Page 9 navigation callout
│           ├── teacher_helpers.py             # Pure helpers for Page 9 (V_K vs Final, classical join, single-fold/pooled PCA)
│           └── pages/
│               └── 09_teacher_training.py     # Page 9: Multimodal Teacher & Dual-Checkpoint Inspector
└── tests/
    ├── test_repo_hygiene.py                   # Updated: adds `data/teacher/` & `*.safetensors` guards
    ├── test_boundaries.py                     # Updated: enforces torch/pandas/SDK isolation for teacher modules
    ├── test_teacher_pipeline.py               # Tests mock pipeline, cache-hit staleness, atomic swap, torch/safetensors & job_spec
    ├── test_teacher_verifier.py               # Proves verifier catches missing/corrupt V_K/final, NaNs, fold collapse & hash drift
    └── test_ui_teacher.py                     # Offline tests for Page 9 helpers, PCA fold basis, cache tokens & degraded states
```

---

## 4. Functional Requirements

### FR-1: Modular `TeacherFusionNet` & Wire-Compatible `.safetensors` Checkpointing (`model.py`, `_safetensors_io.py`)
1. **Architecture (Modality-List Agnostic, Parameter-Capped):**
   * Accepts ordered `modalities: tuple[Modality, ...]` and `modality_dims: Mapping[Modality, int]` (e.g., `{"eeg": 256, "ppg": 768}` for DEAP LUNA + NormWear-2 `multimodal`; `{"eeg": 512, "ppg": 768}` for REVE + NormWear-2; `{"eeg": 256}` for `eeg_only`).
   * Per-modality tower `projectors[m]` ($m \in \text{modalities}$):
     `Linear(D_m, proj_dim) -> LayerNorm(proj_dim) -> GELU -> Dropout(dropout)`.
   * Shared fusion trunk (`fusion`):
     `Linear(len(modalities) * proj_dim, latent_dim) -> LayerNorm(latent_dim) -> GELU -> Dropout(dropout) -> Linear(latent_dim, latent_dim) -> LayerNorm(latent_dim)` producing $L_T \in \mathbb{R}^{d_L}$.
   * Separate frozen-ready decision heads: `head_valence: Linear(latent_dim, 1)` and `head_arousal: Linear(latent_dim, 1)`.
   * Exposes `forward(inputs: Mapping[Modality, Tensor]) -> tuple[Tensor, Tensor, Tensor]` returning `(lt, logit_valence, logit_arousal)` (shapes `(B, d_L)`, `(B,)`, `(B,)`) and `param_count() -> int`, raising `TeacherError` if `param_count() > cfg.max_param_count`.
2. **Safe, Pickle-Free Serialization (`safetensors` + Pure-Python Fallback):**
   * `trainer_torch.py` persists contiguous `float32` CPU state dicts strictly via `safetensors.torch.save_file(..., metadata=...)` and reloads via `safetensors.torch.load_file()`. `torch.save`, `torch.load`, `weights_only=False`, and `pickle` are strictly forbidden across `src/samav/teacher/`.
   * `_safetensors_io.py` provides pure-Python + NumPy `write_f32_safetensors(path, tensors, metadata)` and `inspect_safetensors_header(path, *, max_bytes, max_header_bytes=1_048_576)` validating regular non-symlink file, non-pickle magic bytes, bounded UTF-8 JSON header, monotonic non-overlapping `data_offsets`, exact file size `8 + header_len + total_data_bytes`, and expected `F32` tensor shapes so `trainer_mock.py` and `verifier.py` execute in lean CPU CI without `safetensors` or `torch` installed.

### FR-2: Leak-Free Upstream Loading & Dual-Checkpoint Training (`data_loader.py`, `trainer_torch.py`, `trainer_mock.py`)
1. **Dataset-Scoped Directory Resolution, 4-Tree `$SAMAV_COLAB_CACHE_RO` Fallback, Pre-Flight Budget Guard & `P1-S10` Consumption:**
   * **Directory Depth & Colab Read-Only Cache Contract:**
     * Resolve `processed_dir` (`data/[synthetic/]processed/<dataset>`), `splits_dir` (`data/[synthetic/]splits/<dataset>`), `embeddings_root` (`data/[synthetic/]embeddings/<dataset>`), `normalized_root` (`data/[synthetic/]normalized/<dataset>`), and `teacher_dir` (`data/[synthetic/]teacher/<dataset>/<mode>`), rejecting symlinks at every root and leaf directory.
     * Each active `(m, enc)` resolves deterministically under `<embeddings_root>/<m>/<enc>/` and `<normalized_root>/<m>/<enc>/`, so explicit `--embeddings-dir` and `--normalized-dir` overrides work identically across `multimodal`, `eeg_only`, and `--mode all`.
     * When `not synthetic` and `$SAMAV_COLAB_CACHE_RO` is set to a non-empty directory, any of `processed_dir`, `splits_dir`, `embeddings_root`, or `normalized_root` without an explicit `--*-dir` CLI override falls back to `<SAMAV_COLAB_CACHE_RO>/<stage_subdir>/[<dataset>]` if the local `<data_dir>` path does not contain the required artifact (`manifest.parquet`, `<protocol>.parquet`, or `<m>/<enc>/normalization_audit.json` / `window_embeddings.parquet`).
   * **Manifest, `--strict-full`, Split Leakage & Pre-Flight Byte-Budget Checks:**
     * Project **only** `MANIFEST_VERIFY_COLUMNS = ("window_id", "subject_id", "stimulus_id", "trial_idx", "valence_bin", "arousal_bin", "quadrant")` from `manifest.parquet` (explicitly forbidding any `audit_*` column access).
     * When `strict_full == True` or `is_synthetic == False`, assert `n_subjects == dataset_cfg.expected_subjects` and `n_windows == dataset_cfg.expected_subjects * dataset_cfg.expected_trials_per_subject * ((dataset_cfg.trial_sec - dataset_cfg.window_sec) // dataset_cfg.step_sec + 1)`.
     * Load configured split tables (`SplitsConfig.protocols`: `loso`, `lso`, `bi_disjoint`), run `assert_no_leakage()` on every split against `manifest.parquet`, compute `manifest_sha256`, `window_ids_sha256`, and `split_sha256_by_protocol`, and check the pre-flight estimated active-latent size (`total_active_split_rows * 2 * (cfg.latent_dim + 2) * 4 + total_active_split_rows * 48 <= max_allowed_bytes`, against `cfg.max_parquet_bytes` locally and `min(cfg.max_parquet_bytes, profile.max_bundle_bytes)` in `job_spec.py`), raising an actionable `TeacherError` before training if exceeded.
   * **Per-Modality `P1-S10` Provenance & Fold-Local `apply_fold_zscore()`:**
     * For every active modality `(m, enc)`:
       * Read and validate `<normalized_root>/<m>/<enc>/normalization_audit.json` via `read_bounded_json(..., NormalizationAuditReport)`, asserting `passed == True`, `dataset == request.dataset`, `modality == m`, `encoder_name == enc`, `is_synthetic == request.synthetic`, `manifest_sha256 == live_manifest_sha`, `window_ids_sha256 == live_window_ids_sha`, and `split_sha256_by_protocol == live_split_shas`.
       * Resolve base window embeddings: if `centered_artifacts_emitted == True`, read `<normalized_root>/<m>/<enc>/window_embeddings_centered.parquet`; otherwise read `<embeddings_root>/<m>/<enc>/window_embeddings.parquet` and assert `compute_file_sha256() == normalization_audit.window_embeddings_sha256`.
       * Verify all active modalities share the exact same sorted `window_id` sequence matching `manifest.parquet`.
       * Inside each `(protocol, fold_id)`, apply `P1-S10`'s `apply_fold_zscore(base_table, fold_stats_table, protocol, fold_id)` when `normalization_audit.apply_fold_local_zscore == True`, then slice `role == "train"`, `role == "val"`, and `role == "test"` matrices (ignoring `role == "excluded"` during training, validation, OOF scoring, and latent caching).
2. **Deterministic Fold Seeding, Numerical Hygiene & Dual-Checkpoint Selection:**
   * Compute deterministic fold seed: `fold_seed = (cfg.seed + _PROTOCOL_SEED_OFFSET[protocol] + fold_id) % (MAX_SEED + 1)` (`loso: 0`, `lso: 10_000`, `bi_disjoint: 20_000`), call `set_global_seed(fold_seed)`, and use an isolated `torch.Generator().manual_seed(fold_seed)` (`num_workers=0`) for training mini-batch shuffling (`drop_last=False`).
   * **Clamped Train-Only `pos_weight` & Smoothed `float32` BCE Loss:**
     * For each head $t \in \{\text{valence}, \text{arousal}\}$ strictly on `role == "train"`: if $N_{\text{pos}, t} > 0$ and $N_{\text{neg}, t} > 0$, set $w_{\text{pos}, t} = \text{clip}(N_{\text{neg}, t} / N_{\text{pos}, t},\; 1.0 / \text{pos\_weight\_max},\; \text{pos\_weight\_max})$; if single-class on `train`, emit a structured warning and set $w_{\text{pos}, t} = 1.0$.
     * Apply label smoothing $\varepsilon = \text{cfg.label\_smoothing} \in [0.0, 0.2]$: $\tilde{y}_t = y_t (1 - \varepsilon) + 0.5 \varepsilon$. Forward pass uses `resolve_amp_dtype()` autocast when CUDA is active, while logits are cast to `float32` before computing $\mathcal{L} = 0.5 \cdot (\mathcal{L}_{\text{BCE}}(\text{logit}_V, \tilde{y}_V; w_{\text{pos}, V}) + \mathcal{L}_{\text{BCE}}(\text{logit}_A, \tilde{y}_A; w_{\text{pos}, A}))$.
   * **Optimizer, Schedule & Deterministic $V_K$ Tie-Breaking:**
     * Train for `epoch` in `1..max_epochs` using `AdamW(lr=cfg.lr, weight_decay=cfg.weight_decay)`, gradient norm clipping (`cfg.grad_clip_norm`), and `CosineAnnealingLR(T_max=cfg.max_epochs)`.
     * After each epoch, evaluate `model.eval()` strictly on `role == "val"` (`val_loss` and per-target AUROC; if a target has only 1 ground-truth class in `role == "val"`, emit a fold warning and record `0.5` for that target's Val AUROC).
     * Epoch `1` initializes `best_val.safetensors` (`vk_epoch = 1`). Subsequent epoch $e$ updates `best_val.safetensors` iff `val_auroc_mean > best_val_auroc_mean + 1e-12`, or (`abs(val_auroc_mean - best_val_auroc_mean) <= 1e-12` and `val_loss < best_val_loss - 1e-12`).
     * At `epoch == max_epochs`, save `final_epoch.safetensors`.
   * **Post-Training Dual-Checkpoint Evaluation, Active-Role Latent Caching & Derived `stress` (`HALV`):**
     * Reload `best_val.safetensors` (`vk`) and `final_epoch.safetensors` (`final`) from disk in `eval()` mode (`float32` output):
       * Emit `teacher_latents.parquet` rows (`logit_valence`, `logit_arousal`, `lt_0 .. lt_{d_L-1}`) across all active fold windows `role in {"train", "val", "test"}` (excluding `"excluded"`).
       * Score untouched `role == "test"` windows for `oof_predictions.parquet`:
         $P(V=1) = \sigma(\text{logit}_V)$, $P(A=1) = \sigma(\text{logit}_A)$, $P(\text{stress}=1) = \text{clip}((1.0 - P(V=1)) \cdot P(A=1), 0.0, 1.0)$, and `y_pred = 1 if y_prob >= cfg.pred_threshold else 0`.
3. **Pure-NumPy `mock` Trainer (`trainer_mock.py`):**
   * Uses `create_numpy_rng(fold_seed)` to initialize deterministic per-modality projections into $L_T \in \mathbb{R}^{d_L}$ (with layer normalization) and fits closed-form L2-regularized linear heads across a deterministic `1..max_epochs` regularization/step schedule on `role == "train"`, selecting `vk` strictly on `role == "val"`, emitting active-role latents/logits + OOF test predictions, and writing real `.safetensors` files via `_safetensors_io.py`.

### FR-3: Explicit PyArrow Output Contracts & Five-Gate Verifier (`schemas.py`, `verifier.py`)
1. **Non-Nullable PyArrow Parquet Schemas (`compression="zstd"`):**
   * **`oof_predictions.parquet`** (strictly `role == "test"`, sorted by `(protocol, checkpoint_type, target, fold_id, window_id)`):
     * `protocol: string`, `model_name: string` (`"multimodal_teacher"` | `"eeg_only_teacher"`), `checkpoint_type: string` (`"vk"` | `"final"`), `target: string` (`"valence"` | `"arousal"` | `"stress"`), `fold_id: int64`, `window_id: int64`, `subject_id: string`, `y_true: int64`, `y_prob: float64`, `y_pred: int64` (all `nullable=False`).
   * **`teacher_latents.parquet`** (active fold roles `role in {"train", "val", "test"}`, sorted by `(protocol, checkpoint_type, fold_id, role, window_id)`, written with `use_dictionary=["protocol", "checkpoint_type", "role", "subject_id"]` to prevent float32 dictionary bloat):
     * `protocol: string`, `fold_id: int64`, `checkpoint_type: string` (`"vk"` | `"final"`), `role: string` (`"train"` | `"val"` | `"test"`), `window_id: int64`, `subject_id: string`, `logit_valence: float32`, `logit_arousal: float32`, `lt_0 .. lt_{d_L-1}: float32` (all `nullable=False`).
   * **`training_history.parquet`** (sorted by `(protocol, fold_id, epoch)`):
     * `protocol: string`, `fold_id: int64`, `epoch: int32`, `train_loss: float64`, `val_loss: float64`, `val_auroc_valence: float64`, `val_auroc_arousal: float64`, `val_auroc_mean: float64` (all `nullable=False`).
   * **`teacher_audit.json` (`TeacherAuditReport`):** Stamps `schema_version="1.0"`, `dataset`, `mode`, `model_name`, `trainer`, `backend` (`reported_backend or backend`), `modalities`, `modality_provenance: dict[Modality, ModalityInputProvenance]` (recording `encoder_name`, `embedding_dim`, `norm_audit_config_hash`, `encoder_config_hash`, `input_parquet_sha256`, `fold_stats_sha256`, `apply_subject_baseline_centering`, `apply_fold_local_zscore`, `fold_calibration_subset`), `latent_dim`, `proj_dim`, `param_count`, `max_epochs`, `seed`, `is_synthetic`, `n_subjects`, `n_windows`, `git_sha`, `config_hash`, `teacher_config_hash` (`SHA-256` of canonical `TeacherConfig` JSON), `manifest_sha256`, `window_ids_sha256`, `split_sha256_by_protocol`, `oof_sha256`, `latents_sha256`, `history_sha256`, `fold_records: tuple[FoldTrainingRecord, ...]`, `metrics: tuple[CheckpointMetricSummary, ...]` ($3 \text{ protocols} \times 2 \text{ checkpoint\_types} \times 3 \text{ targets} = 18$ entries with `ConfusionMatrixCounts`), `latent_median_std_by_checkpoint: dict[CheckpointType, float]`, `latent_min_fold_median_std_by_checkpoint: dict[CheckpointType, float]`, `hardware: HardwareTelemetry`, `cache_hit`, `elapsed_sec`, `dvc_status`, `mlflow_run_id`, `passed`, `errors`, `warnings`.
2. **Five-Gate Read-Only Verification (`verify_teacher()`):**
   * **Gate 1 — Provenance, Symlink/Size Bounds, `--strict-full` & Schema Completeness:** Rejects symlinks and oversized files (`max_parquet_bytes`, `max_checkpoint_bytes`, `max_audit_json_bytes`), validates `teacher_audit.json`, exact PyArrow schemas/non-nullability, `--strict-full` (or non-synthetic) expected subject/window counts, `oof_sha256`/`latents_sha256`/`history_sha256` file digests, and live upstream hash parity (`manifest_sha256`, `window_ids_sha256`, `split_sha256_by_protocol`, and each modality's `NormalizationAuditReport` `passed == True`, `config_hash`, `encoder_config_hash`, `input_parquet_sha256`, and `fold_stats_sha256`).
   * **Gate 2 — Dual-Checkpoint Disk & Split Coverage Completeness:** Inspects every `checkpoints/<protocol>/fold_<f>/{best_val,final_epoch}.safetensors` via `inspect_safetensors_header()` (confirming valid F32 tensor keys/shapes matching `modality_dims`, `proj_dim`, `latent_dim` and zero extra orphan checkpoint files), verifies `training_history.parquet` has contiguous epochs `1..max_epochs` per fold, asserts `oof_predictions.parquet` covers $100\%$ of `role == "test"` `(fold_id, window_id)` rows across both `vk` and `final` with zero duplicates, and asserts `teacher_latents.parquet` covers $100\%$ of active `role in {"train", "val", "test"}` `(fold_id, role, window_id)` rows (strictly zero `"excluded"` rows) across both `vk` and `final` with exact `manifest.parquet` label/subject parity and `y_prob` parity against $\sigma(\text{logit}_V), \sigma(\text{logit}_A)$ on `role == "test"` within `1e-6`.
   * **Gate 3 — Numerical Hygiene:** Asserts zero `NaN` or `Inf` across predictions, latents, logits, history, and checkpoint tensors; all `y_prob in [0.0, 1.0]`; and `y_pred == (1 if y_prob >= pred_threshold else 0)`.
   * **Gate 4 — Per-Fold & Pooled Anti-Collapse Gate on OOF $L_T$:** Filters `teacher_latents.parquet` to `role == "test"` rows and computes both **pooled** median per-dimension standard deviation (`ddof=0` in `float64`) and the **minimum across all `(protocol, fold_id)` test slices** of per-fold median per-dimension standard deviation for both `vk` and `final`, asserting **both** `pooled_median_dim_std > cfg.anti_collapse_min_median_std` (`1e-4`) and `min_fold_median_dim_std > cfg.anti_collapse_min_median_std` (preventing opposite-sign constant-fold collapse from false-passing pooled std) and matching `latent_median_std_by_checkpoint` and `latent_min_fold_median_std_by_checkpoint` within `1e-9`.
   * **Gate 5 — Dual-Checkpoint Metric Recomputation & Selection Parity:** Verifies `vk_epoch in [1, max_epochs]` matches the deterministic argmax rule on `training_history.parquet` for every fold, asserts pooled OOF `y_true` contains both classes `{0, 1}` when `splits.require_both_classes == True`, and recomputes pooled OOF Balanced Accuracy, Macro-F1, AUROC, and `ConfusionMatrixCounts` for all 18 `(protocol, checkpoint_type, target)` entries within `1e-9` of `teacher_audit.json`.

### FR-4: Unified Intuitive CLI (`samav teacher ...`)
1. **`uv run samav teacher train <dataset> [--mode multimodal|eeg_only|all] [--trainer torch|mock] [--backend local|colab|aws_spot] [--gpu CPU|T4|L4|A10G|A100|L40S] [--export-notebook] [--out-dir ...] [--gdrive-root ...] [--sync-mode auto|mount|rclone|none] [--rclone-remote ...] [--output-mode download|drive] [--embed-source/--no-embed-source] [--no-auto-disconnect] [--eeg-encoder luna|reve|mock] [--ppg-encoder normwear2|mock] [--synthetic] [--strict-full] [--force] [--dry-run] [--skip-cloud] [--skip-dvc] [--data-dir ...] [--processed-dir ...] [--splits-dir ...] [--embeddings-dir ...] [--normalized-dir ...] [--teacher-dir ...] [--config-dir ...] [-o KEY=VAL]`** (plus hidden remote-worker flags `--emit-bundle`, `--reported-backend`, `--reported-profile`, `--bundle-dvc-target`):
   * Validates encoder-modality membership against `MODALITY_ALLOWED_ENCODERS`.
   * When `--mode all` is selected, `cli/teacher.py` rejects `--teacher-dir`, `-o teacher=...` group overrides, `--export-notebook`, and `--emit-bundle`, and iterates sequentially over `("multimodal", "eeg_only")` as two isolated single-mode runs (`teacher=default`, then `teacher=eeg_only`).
   * `--backend local --dry-run`: calls `plan_teacher_dry_run()` (`TeacherDryRunPlan`), validating upstream paths, symlink guards, upstream SHA parity, and pre-flight latent byte-budget without acquiring `.teacher.lock`, writing files, or contacting MLflow/DVC, and renders a **Rich** dry-run plan table.
   * `--backend local` (live): acquires `.teacher.lock`, short-circuits on a **staleness-proof verified cache hit** (`not force` and `verify_teacher(..., check_dvc=False).passed == True` and existing `teacher_audit.json` matches `trainer`, `seed`, `teacher_config_hash`, and per-modality `encoder_name`; still emitting `RunBundle` if `--emit-bundle` is set), otherwise trains all folds into `.staging_*` Parquet files + `checkpoints/.staging_<uuid>`, runs `verify_teacher()` against staged outputs, performs a cross-platform two-step atomic swap on `checkpoints/` (`checkpoints` -> `checkpoints.old_<uuid>`, `os.replace(staged_checkpoints, checkpoints)`, `os.replace` on Parquet files, `atomic_write_json` on `teacher_audit.json`, rollback on failure, `rmtree` backup in `finally`), emits `RunBundle` when `--emit-bundle` is active (using non-colliding `teacher_*` params and `artifact_rel_paths == ("<rel_root>/teacher_audit.json",)`), logs pooled OOF metrics (`vk` and `final`) + `teacher_audit.json` to `dev` **MLflow** (unless `--skip-cloud`), and renders a **Rich** dual-checkpoint leaderboard table.
   * `--backend colab` or `aws_spot`: builds a single-mode `ComputeJobSpec` via `job_spec.py` (rejecting `--synthetic` and `--trainer mock` on remote GPU backends, enforcing `profile.gdrive_cache_dir is not None` and `mount_gdrive_ro=True` on `colab`, checking pre-flight latent byte-budget against `profile.max_bundle_bytes`, pulling `processed`, `splits`, `normalized`, and uncentered `embeddings` DVC targets on `aws_spot`, registering `data/teacher/<dataset>/<mode>` in `dvc_targets` for default DVC-registered encoders, and packaging `checkpoints` as a single directory entry in `output_rel_paths`). When `--export-notebook` is passed (requires `--backend colab`), delegates directly to `P1-S07`'s `export_colab_notebook(spec, ...)`. Otherwise submits via `P1-S07` `ComputeBackend.submit()`, and on non-dry-run `exit_code == 0`, backfills `submit_res.mlflow_run_id` into `teacher_audit.json` (when non-None) and runs local `verify_teacher()` before exiting `0`.
2. **`uv run samav teacher verify <dataset> [--mode multimodal|eeg_only|all] [--eeg-encoder ...] [--ppg-encoder ...] [--synthetic] [--strict-full] [--skip-dvc] [--data-dir ...] [--processed-dir ...] [--splits-dir ...] [--embeddings-dir ...] [--normalized-dir ...] [--teacher-dir ...] [--config-dir ...] [-o KEY=VAL] [--format text|json]`**
   * Read-only 5-gate verification (iterating `("multimodal", "eeg_only")` into `MultiModeTeacherVerificationResult` when `--mode all` is passed and rejecting `--teacher-dir` / `-o teacher=...` under `--mode all`) printing a **Rich** summary table (or deterministic JSON) and exiting `0` (pass) or `1` (fail).

### FR-5: SAMAV Workbench UI — Page 9 (`09_teacher_training.py` & `teacher_helpers.py`)
Add `src/samav/ui/pages/09_teacher_training.py`, pure helper module `src/samav/ui/teacher_helpers.py`, and update `src/samav/ui/app.py`:
1. **Dual-Checkpoint KPI Cards:** Overall 5-Gate Status (`PASS`/`FAIL`), Pooled Bi-Disjoint & LOSO AUROC / Macro-F1 for **$V_K$** vs. **Fixed Final Epoch**, $V_K$-vs-Final optimism delta badge ($\Delta = \text{AUROC}_{V_K} - \text{AUROC}_{\text{Final}}$), OOF latent median $\sigma$ (pooled and min-fold), and `param_count`.
2. **1-Click Trigger (Sidebar, Namespaced `teacher_*` Session Keys):** Dataset (`deap`), mode (`Synthetic` / `Real`), Teacher variant (`multimodal` / `eeg_only` / `all`), EEG/PPG encoder selectors, trainer (`mock` / `torch`), and backend (`local` / `colab` / `aws_spot`), with `Dry-run` locked to `True` by default whenever a remote backend is selected, and an actionable UI warning banner (without traceback) if `trainer == "torch"` + `backend == "local"` (`not dry_run`) is triggered in a lean environment where `load_optional_torch() is None`.
3. **Leaderboard & Classical Comparison Chart (Plotly):** Grouped bar chart comparing **Multimodal Teacher ($V_K$ & Final)** vs. **EEG-Only Teacher ($V_K$ & Final)** vs. **P1-S06 Classical Baselines (`eeg_classical`, `peripheral_classical`, `multimodal_classical`)** across `valence`, `arousal`, and `stress` for the selected protocol, degrading gracefully with an informational callout if `eeg_only` or `P1-S06` artifacts are not yet present on disk.
4. **Per-Fold Training Curves & Basis-Aligned `lstat()`-Cached 2D PCA of OOF $L_T$ (Plotly):** Per-fold `train_loss`, `val_loss`, and `val_auroc_mean` curves with a vertical marker at `vk_epoch`, plus a `@st.cache_data`-cached (invalidated via `StatToken` `(exists, mtime_ns, size_bytes)` tuples) 2D **PCA** scatter plot of `role == "test"` rows from `teacher_latents.parquet`, selectable by `checkpoint_type` (`vk` / `final`), `protocol`, **`fold_scope`** (defaulting to single-fold `fold_id = 0` so all projected $L_T$ vectors share one coherent trained neural latent basis, with an optional `"pooled_test"` toggle displaying a cross-fold basis-rotation note), and color grouping (`quadrant`, `subject_id`, `valence_bin`, `arousal_bin`).

---

## 5. Foundational MLOps, Layer Isolation, and CI/CD Hooks

* **Repository Hygiene (`.gitignore`, `.dockerignore`, `tests/test_repo_hygiene.py`):** Adds `data/teacher/` to `.gitignore` + `REQUIRED_GITIGNORE_PATTERNS`, adds `*.safetensors` to `.gitignore`, `.dockerignore`, `REQUIRED_GITIGNORE_PATTERNS`, and `REQUIRED_DOCKERIGNORE_PATTERNS`, and adds sandbox ignore assertions in `test_repo_hygiene.py`. Keeps `configs/teacher/*.yaml` free of unmapped `${oc.env:...}` variables.
* **DVC Stages (`dvc.yaml`):** Registers two independent stages so each mode tracks its exact upstream dependencies and supports single-mode remote `RunBundle` DVC pushes (`P1-S13` will add `train_teacher_deap_full_multimodal` outputting `data/teacher/deap/full_multimodal`):
  * `train_teacher_deap_multimodal`: runs `uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend local --skip-cloud --skip-dvc`, depending on `configs/teacher/default.yaml`, `src/samav/teacher`, `data/processed/deap/manifest.parquet`, `data/splits/deap`, `data/normalized/deap/eeg/luna`, `data/normalized/deap/ppg/normwear2`, and `data/embeddings/deap/ppg/normwear2`, outputting `data/teacher/deap/multimodal`.
  * `train_teacher_deap_eeg_only`: runs `uv run samav teacher train deap --mode eeg_only --trainer torch --eeg-encoder luna --backend local --skip-cloud --skip-dvc`, depending on `configs/teacher/eeg_only.yaml`, `src/samav/teacher`, `data/processed/deap/manifest.parquet`, `data/splits/deap`, and `data/normalized/deap/eeg/luna` (omitting PPG dependencies), outputting `data/teacher/deap/eeg_only`.
* **MLflow Lineage & Parameter Budget (`MAX_RUN_PARAMS = 256`):** Logs non-colliding `teacher_*` params (`teacher_mode`, `teacher_model_name`, `teacher_trainer`, `teacher_param_count`, `teacher_manifest_sha256`, `teacher_eeg_encoder`, and optional `teacher_ppg_encoder`), pooled OOF Balanced Accuracy / Macro-F1 / AUROC for all 18 `(protocol, checkpoint_type, target)` combinations (safe identifier keys e.g. `bi_disjoint.vk.valence.auroc`), and `teacher_audit.json` under `samav-teacher`, asserting flattened `SamavConfig` param count $\le 244$ (`+ 7` bundle params $= 251 \le 256$).
* **AST & Subprocess Boundary Tests (`tests/test_boundaries.py`):**
  * `src/samav/teacher/schemas.py`: $100\%$ pure Pydantic v2 (forbids `numpy`, `pyarrow`, `pandas`, `sklearn`, `torch`, `safetensors`, `hydra`, `mlflow`, `boto3`, `streamlit`, `plotly`, `typer`).
  * `__init__.py`, `_safetensors_io.py`, `data_loader.py`, `trainer_mock.py`, `job_spec.py`, `pipeline.py`, `verifier.py`, and `cli/teacher.py`: $100\%$ `torch`- and `safetensors`-free, verified by both static AST checks and a subprocess `sys.modules` probe.
  * All `src/samav/teacher/*.py`: forbid `pandas`, `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`, `samav.audit`, `samav.baselines`, `"torch.load"`, `"torch.save"`, `"weights_only=False"`, and `"pickle"`.
* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds zero-cost PR checks after the synthetic `samav norm` step:
  1. `uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc`
  2. `uv run samav teacher verify deap --mode all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc`
  3. Remote `colab` (including `--export-notebook --dry-run`) and `aws_spot` `--dry-run` checks for both `multimodal` and `eeg_only` using an isolated `SMOKE_TMP_DIR` (`--data-dir "${SMOKE_TMP_DIR}"`).

---

## 6. Technology Stack (Scoped to P1-S11)

| Tool / Library | Target Version | Dependency Group | Role in P1-S11 |
| :--- | :--- | :--- | :--- |
| **PyTorch & Safetensors** | `torch >= 2.15.0, < 3.0` / `safetensors >= 0.5, < 1.0` | `gpu` (optional) | Pure-PyTorch `TeacherFusionNet` training (`--trainer torch`) and pickle-free checkpoint serialization (paired with pure-Python `_safetensors_io.py` in CPU CI). |
| **NumPy & PyArrow** | `numpy >= 2.1, < 3.0` / `pyarrow >= 18.0, < 27.0` | Core | Pure-NumPy `mock` trainer, fold scaling via `P1-S10`, and non-nullable `zstd` Parquet I/O with string-only dictionary encoding (zero `pandas` in `src/samav/teacher/`). |
| **scikit-learn** | `>= 1.6, < 2.0` | Core | Balanced Accuracy, Macro-F1, AUROC, confusion matrices, and Page 9 2D PCA of OOF $L_T$. |
| **Pydantic & Hydra** | `>= 2.14, < 3.0` / `>= 1.3.8, < 1.4` | Core | Strict validation for `TeacherConfig`, `TeacherAuditReport`, and CLI config composition. |
| **Typer & Rich** | `>= 0.15, < 1.0` / `>= 14.0, < 16.0` | Core | Extends `samav` CLI with `teacher train` and `teacher verify` (including `--mode all` and `--export-notebook`). |
| **DVC & MLflow** | `>= 3.67.1, < 4.0` / `>= 3.18.0, < 4.0` | `mlops` / Core | Versions `data/teacher/deap/{multimodal,eeg_only}` in `dev` S3 and logs dual-checkpoint metrics & audit report. |
| **Streamlit & Plotly** | `>= 1.40, < 2.0` / `>= 5.24, < 8.0` | `ui` (optional) | Renders `09_teacher_training.py` dual-checkpoint leaderboards, training curves, and OOF $L_T$ PCA plots. |

---

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S11 is complete when **all** eight criteria below pass:

- [ ] **Offline Torch-Free Mock Pipeline, Cache-Hit Guard & Verifier Pass (`multimodal`, `eeg_only` & `all`):** `samav teacher train` (including `--dry-run`, cache-hit idempotency, staleness invalidation on trainer/config/seed change, and `--force` atomic `checkpoints/` re-swap) and `samav teacher verify` (`--mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc`) exit `0` without `torch` or `safetensors` installed, emitting valid `.safetensors` checkpoints verified by `_safetensors_io.py`.
- [ ] **PyTorch Dual-Checkpoint Training & `safetensors.torch` Interop Verified:** Unit tests (`pytest.importorskip("torch")`) prove `TeacherFusionNet` (`param_count <= 1_000_000`) trains deterministically across seeds, saves both `best_val.safetensors` (`vk`) and `final_epoch.safetensors` (`final`), reloads identically via `safetensors.torch.load_file()`, and loads `_safetensors_io.py`-written mock checkpoints without error.
- [ ] **Real DEAP Multimodal & EEG-Only Teachers Trained & Verified:** Running `samav teacher train deap --mode all` (`--trainer torch`) on `P1-S10` normalized caches passes all 5 verifier gates for both `multimodal` and `eeg_only` with zero NaNs and non-collapsed per-fold and pooled OOF $L_T$.
- [ ] **Exact `P1-S12` OOF & `P1-S16` / `Phase 2` Active-Role Latent Parity:** `oof_predictions.parquet` matches `P1-S06` Arrow column types across all 18 `(protocol, checkpoint_type, target)` combinations, and `teacher_latents.parquet` emits non-nullable `role in {"train", "val", "test"}` + `logit_valence`, `logit_arousal`, and `lt_0..d_L-1` (`float32`) with string-only dictionary encoding (`<= 75 MB` on 5-fold DEAP).
- [ ] **Verifier Catches All Failure Modes:** `test_teacher_verifier.py` proves `verify_teacher()` fails loudly (exit code `1`) on missing/corrupt/pickle/orphan `.safetensors` files, missing `vk`/`final` or missing `train`/`val`/`test` latent rows, leaked `"excluded"` latent rows, logit-to-`y_prob` mismatch, `NaN`/`Inf` probabilities, metric/argmax tampering, single-fold or pooled collapsed OOF $L_T$, or upstream manifest/split/normalization hash drift.
- [ ] **DVC, MLflow, Remote JobSpec/Notebook Export & `MAX_RUN_PARAMS` Budget Verified:** `uv run dvc dag` validates both `train_teacher_deap_multimodal` (including uncentered `data/embeddings/deap/ppg/normwear2` dependency) and `train_teacher_deap_eeg_only` (EEG-only dependencies), `job_spec.py` enforces `mount_gdrive_ro=True` on `colab` + `--export-notebook` parity + pre-flight byte-budget validation, `RunBundle` replays cleanly via `sync_run_bundle()` under default `SamavConfig` without param collisions (`<= 251 <= MAX_RUN_PARAMS`), and dual-checkpoint metrics + `teacher_audit.json` log cleanly to `dev` **MLflow**.
- [ ] **Workbench Page 9 Verified:** `uv run samav ui` renders `09_teacher_training.py` with $V_K$ vs. Fixed Final Epoch cards, classical baseline comparison (including graceful missing-artifact and missing-`torch` empty states), training curves, and `lstat()`-cached single-fold/pooled 2D PCA of OOF (`role == "test"`) $L_T$, covered by `tests/test_ui_teacher.py`.
- [ ] **Quality Gates, Repo Hygiene & CI Green:** `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`, `uv run pytest` (including `test_boundaries.py` and `test_repo_hygiene.py`), and GitHub Actions CI pass offline with zero cloud credentials or GPU spend.

---

## 8. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S11 |
| :--- | :--- | :--- |
| **Test-Fold Peeking During $V_K$ Selection** | Inflates reported Teacher AUROC/F1 by $6\text{--}10\%$ and invalidates Gate 1. | Select `best_val.safetensors` strictly on `role == "val"` with deterministic tie-breaking, score `role == "test"` only post-training, verify `vk_epoch` against `training_history.parquet` in Gate 5, and always report Fixed Final Epoch alongside $V_K$. |
| **PyArrow Float32 Dictionary Bloat, High-`k_folds` Overflow & Remote `max_bundle_bytes` Limit** | Default PyArrow dictionary encoding bloats `137,216`-row active-role `teacher_latents.parquet` to `~102 MB`, and unguarded `k_folds > 16` overrides could exceed `max_parquet_bytes` after hours of training. | Write `teacher_latents.parquet` with `use_dictionary=["protocol", "checkpoint_type", "role", "subject_id"]` (`~66 MB`), check estimated active-latent bytes pre-flight in `data_loader.py` and `job_spec.py`, restrict `RunBundle.artifact_rel_paths` strictly to `teacher_audit.json`, and raise `max_bundle_bytes` to `128 MiB` (`<= 256 MiB` schema ceiling). |
| **Uncentered Peripheral Embedding or Colab Cache Lookup Failure** | `P1-S10` omits centered Parquet when `centered_artifacts_emitted == False` (PPG default), and `colab_gpu.yaml` defaults `mount_gdrive_ro: false`. | `data_loader.py` resolves dataset-scoped `--embeddings-dir`/`--normalized-dir` roots with 4-tree `$SAMAV_COLAB_CACHE_RO` fallback, `job_spec.py` sets `mount_gdrive_ro=True` on `colab`, and `dvc.yaml` + `aws_spot` pull `data/embeddings/<dataset>/ppg/<encoder>`. |
| **Stale Cache Hit or Non-Empty Directory `os.replace()` Failure** | Switching `--trainer mock` -> `torch` or `-o teacher.lr=...` returns stale mock artifacts; `os.replace()` onto an existing non-empty `checkpoints/` directory raises `OSError` on Windows/Linux. | Stamp `teacher_config_hash` in `teacher_audit.json` and require `trainer`, `seed`, `teacher_config_hash`, and encoder parity on cache hits; promote `checkpoints/` via two-step backup/swap (`checkpoints.old_<uuid>`). |
| **Opposite-Sign Per-Fold Latent Collapse & Cross-Fold PCA Basis Mixing** | Constant per-fold $L_T$ vectors of opposite signs across folds can false-pass a pooled-only std gate, and pooling unaligned neural fold bases distorts 2D PCA geometry. | Gate 4 enforces `> 1e-4` on **both** `min_fold_median_dim_std` and `pooled_median_dim_std`; Page 9 PCA defaults to single-fold (`fold_id = 0`) with an explicit toggle for pooled test inspection. |
| **Remote Tarball Cap (`MAX_BUNDLE_ARTIFACTS = 64`) & Deferred `RunBundle` Param Collisions** | Multi-fold checkpoints exceed 64 individual file entries, and dotted `teacher.*` bundle params collide when replaying `eeg_only` bundles under default `multimodal` config. | Package `checkpoints` as a single directory entry in `ComputeJobSpec.output_rel_paths`, cap `TeacherConfig` at $\le 22$ flat fields, and use $\le 7$ flat `teacher_*` `RunBundle.params` keys (`<= 251 <= MAX_RUN_PARAMS`). |
| **Pickle Deserialization & Supply-Chain Risk** | `torch.load(..., weights_only=False)` executes arbitrary code. | Forbid `torch.load`, `torch.save`, and `pickle` across `src/samav/teacher/` via AST boundary tests; use `.safetensors` exclusively with bounded header validation (`<= 1 MB`). |

---

## 9. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition |
| :--- | :--- |
| **AMP** | **Automatic Mixed Precision** — CUDA `bfloat16`/`float16` forward autocast via `P1-S07`'s `resolve_amp_dtype()`, paired with `float32` loss computation. |
| **AST** | **Abstract Syntax Tree** — static Python code inspection used in `tests/test_boundaries.py` to enforce import and security rules. |
| **AUROC** | **Area Under the Receiver Operating Characteristic Curve** — threshold-independent binary ranking metric. |
| **BCE** | **Binary Cross-Entropy** — classification loss used to train `head_valence` and `head_arousal`. |
| **CI** | **Continuous Integration** (automated GitHub Actions checks) or **Confidence Interval** (statistical bootstrap interval in `P1-S12`). |
| **CLI** | **Command-Line Interface** — terminal commands (`samav teacher ...`) used to train and verify the Teacher. |
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary 32-subject multimodal dataset. |
| **DVC** | **Data Version Control** — tool that versions Teacher checkpoints and Parquet outputs in S3 outside Git. |
| **EDA / EEG / PPG** | **Electrodermal Activity / Electroencephalography / Photoplethysmography** — SAMAV's three physiological modalities. |
| **FR** | **Functional Requirement** — specific capability or behavior a feature story must deliver. |
| **HALV** | **High-Arousal Low-Valence** — Fear/Anxiety/Stress quadrant (`valence_bin == 0` and `arousal_bin == 1`), modeled as target `stress`. |
| **LOSO / LSO** | **Leave-One-Subject-Out / Leave-Stimulus-Out** — leak-free cross-validation split protocols from `P1-S04`. |
| **MLP** | **Multi-Layer Perceptron** — compact feedforward neural network used for multimodal latent fusion. |
| **OOF** | **Out-of-Fold** — held-out `role == "test"` predictions pooled across folds for `P1-S12` paired bootstrap testing. |
| **PCA** | **Principal Component Analysis** — linear dimensionality reduction used to visualize OOF Teacher latents $L_T$ in 2D on Page 9. |
| **RORO** | **Receive an Object, Return an Object** — functional design pattern passing validated Pydantic models into and out of functions. |
| **Safetensors** | Zero-copy, pickle-free tensor serialization format (`8-byte length + JSON header + raw bytes`) used for all Teacher checkpoints. |
| **$L_T$** | **Teacher Latent Representation** — compressed multimodal emotion embedding learned in `P1-S11` and distilled into the wearable Student in Phase 2. |
| **$V_K$** | **Validation-Selected Checkpoint** — best epoch selected strictly on `role == "val"`, reported alongside Fixed Final Epoch. |
