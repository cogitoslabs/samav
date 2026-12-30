---
title: "SAMAV Feature Spec P1-S13: Frozen EDA Foundation Model Integration"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S13"
version: "0.4"
status: "Ready for Implementation"
date: 2026-12-29
tags:
  - SAMAV
  - phase-1
  - R1-3
  - feature-spec
  - P1-S13
  - EDA
  - EDAMAME
  - UME
  - embeddings
  - full-multimodal-teacher
  - MLOps
  - streamlit
aliases:
  - P1-S13 Spec
  - SAMAV P1-S13 EDA Integration
---

# Feature Spec P1-S13: Frozen EDA Foundation Model Integration

> [!abstract] Feature Summary
> This specification defines **P1-S13 (v0.4)**, the first story of **SAMAV Release R1.3**. It generalizes **P1-S08/P1-S09**'s shared embedding engine to `modality: "eda"`, extracting and caching frozen **EDA** (Electrodermal Activity) foundation model embeddings (`encoder="edamame"` backed by **UME** `PCC-Lab-USI/UME-eda-foundation-model`, MIT license, $D=64$ @ $4\text{ Hz}$, plus a deterministic pure-NumPy **Mock** encoder, $D=64$, for offline CPU CI) for all $5{,}120$ **DEAP** trial windows and $1{,}280$ pre-trial resting baselines (and isolated `--synthetic` fixtures). It wires `eda` into **P1-S10**'s calm/neutral fold-local normalization, activates the 3-modality `full_multimodal` Teacher (`("eeg", "ppg", "eda")`, `model_name="full_multimodal_teacher"`) in **P1-S11**, and reuses **P1-S12**'s paired subject-level cluster bootstrap engine (with **zero edits** to `src/samav/eval/`) via `configs/eval/full_multimodal.yaml` to quantify EDA lift over the 2-modality (`eeg` + `ppg`) Teacher, `eeg_only` Teacher, and `R1.1` classical baseline. It runs across **Local**, **Colab Pro** (CLI or 1-cell Colab Web `.ipynb` + `rclone`), or **AWS Spot** via **P1-S07**, versions disjoint leaf artifacts in **DVC** / **MLflow** within `MAX_RUN_PARAMS = 384`, and adds **Page 11 (`11_eda_integration.py`)** to the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S13` |
| **Version** | `0.4` (Pass-2 spec-reviewed & live-contract-hardened: preserves human-approved Option 1A conductance-aligned DEAP Geneva `s01–s22` polarity inversion + amplitude-preserving `0.05 Hz` Butterworth 3-channel `(mixed, phasic, tonic)` split + unpadded `AdaptiveAvgPool1d` and Option 2A zero-edit `P1-S12` diagnostic EDA lift evaluation, plus `SPEC-3`–`SPEC-16` live schema, verifier, Colab RO sentinel, remote DVC target, config-driven Geneva bound, and CLI `--format` parity fixes) |
| **Phase / Release** | Phase 1 / R1.3 (Multi-Sensor & Cross-Dataset Teacher — DEAP + MAHNOB-HCI) |
| **Dependencies** | `P1-S03` (DEAP Canonical `.npz` + `manifest.parquet`), `P1-S07` (Hybrid GPU Compute), `P1-S08`/`P1-S09` (Shared Embedding Engine), `P1-S10` (Baseline Normalization), `P1-S11` (Multimodal Teacher Training), `P1-S12` (Paired Bootstrap CI & Concordance Audit) |
| **Unblocks** | `P1-S15` (Cross-Dataset Teacher Validation), `P1-S16` (Subject-Identity Linear Probe Audit), `P1-S17` (Automated Gate 1 Check & Teacher Freeze), Phase 2 Profile 2 (`PPG + EDA + Motion`) Distillation |

---

## 1. Solution Validation & Design Decisions

### 1.1 Core Engineering Decisions

Five architectural decisions are validated against SAMAV's *"start simple, modular, zero-leakage"* principles and live `P1-S07`–`P1-S12` code:

1. **Generalize Shared `P1-S08`/`P1-S09` Engine to `modality="eda"` — Zero Pipeline Duplication & Zero Breaking Hash Drift:**
   - *Validation:* Live `src/samav/embeddings/eeg_pipeline.py` (`_run_embedding_pipeline`), `job_spec.py` (`build_remote_embedding_job_spec`), and `verifier.py` (`evaluate_embeddings`, `verify_embeddings`) are already parameterized by `EmbeddingsConfig.modality`, and `ppg_pipeline.py` is a 36-line typed facade. Re-implementing `.embed.lock`, dual shards, staging promotion, MLflow tracking, and `RunBundle` writing inside `eda_pipeline.py` would duplicate 700+ lines of battle-tested code. Furthermore, persisted `P1-S08` (`eeg`) and `P1-S09` (`ppg`) caches on disk stamp `encoder_config_hash` and `EmbeddingAuditReport` JSONs without `flatline_*` fields.
   - *Decision:*
     - Expand `EmbeddingModality = Literal["eeg", "ppg", "eda"]` and `EncoderName = Literal["luna", "reve", "normwear2", "edamame", "mock"]` (`MODALITY_ALLOWED_ENCODERS["eda"] = frozenset({"edamame", "mock"})`), and update `EmbeddingsConfig.resolved_expected_channels` to return `self.expected_channels` for `self.modality in {"ppg", "eda"}` (`1` on DEAP).
     - Select EDA channels dynamically from canonical `signals/<subject_id>.npz` via `channel_modalities == "eda"` (`1` channel named `"EDA"` at canonical index `32` @ $128\text{ Hz}$ on DEAP; dataset-agnostic for `P1-S14` **MAHNOB-HCI**).
     - Implement `src/samav/embeddings/eda_pipeline.py` (`EdaEmbeddingRequest`, `run_eda_embedding_pipeline`) as a thin torch-free facade delegating to `_run_embedding_pipeline()`, and append `edamame` / `eda_*` config fields to `compute_encoder_config_hash()` **only** when `cfg.modality == "eda"` so existing `P1-S08` EEG and `P1-S09` PPG `encoder_config_hash` SHA-256 digests remain **100% bit-identical**.

2. **Audited Pure-PyTorch `EfficientNetContrastive` Backbone (`_edamame_backbone.py`) + SHA-Pinned `.safetensors` (Zero `ume-eda` / `transformers` / `trust_remote_code`):**
   - *Validation:* Upstream **UME** (`PCC-Lab-USI/UME-eda-foundation-model`, MIT license, public/ungated, commit SHA `6ee5a174525487ef8824b35d250f93bd923c74b2`) distributes `model.safetensors` (`366` tensors) for a compact 1D `EfficientNetContrastive` encoder (`stem_conv` + `16` `MBConv1D` blocks with Squeeze-and-Excitation + `head_conv` + `AdaptiveAvgPool1d(1)` + `Linear(248, 64)`), while the PyPI `ume-eda` wrapper pulls `matplotlib`, `tqdm`, `pandas`, and `scikit-learn` and includes `.ckpt` (`weights_only=False`) paths forbidden by `tests/test_boundaries.py`.
   - *Decision:* Mirror `P1-S09`'s `_normwear2_backbone.py` pattern: implement an audited, MIT-attributed pure-PyTorch module `src/samav/embeddings/_edamame_backbone.py` (using `TYPE_CHECKING` `_ModuleBase` stubs like `_normwear2_backbone.py`, imported lazily only inside `eda_edamame.py` and direct backbone tests) parameterized strictly from `EmbeddingsConfig`, validate exact expected state-dict keys via `expected_edamame_encoder_keys(cfg)`, download only `model.safetensors` at the pinned 40-char commit SHA via `huggingface_hub.hf_hub_download`, load via `load_safetensors_backbone()`, and run frozen inference under `model.eval()`, `requires_grad_(False)`, `torch.inference_mode()`, and `resolve_amp_dtype()`. Keep `eda_mock.py` ($D=64$, domain-separated seed `0x5A4D4544`) $100\%$ pure-NumPy (`torch`- and `scipy`-free).

3. **EDA Signal Physics, Read-Only Verifier Flatline Preservation & Gate 4 L2-Norm Compatibility:**
   - *Validation:* Unlike EEG or PPG, electrodermal activity is ultra-low-frequency ($< 2\text{ Hz}$), decomposes into slow tonic skin conductance level ($< 0.05\text{ Hz}$) and rapid phasic skin conductance responses ($> 0.05\text{ Hz}$), and is prone to detached-electrode flatlines (`std <= zscore_eps`). Emitting an all-zero embedding vector `[0, ..., 0]` on a flatline window would **fail** `verifier.py` Gate 4 (`min_l2 > min_l2_norm_eps = 1e-6`). Moreover, because `samav embed verify` re-evaluates merged Parquet tables without re-scanning raw `.npz` waveforms (and remote tarballs exclude `shards/`), `verify_embeddings()` must forward and validate persisted flatline counts rather than resetting them to `0`.
   - *Decision:*
     - Measure raw segment flatlines (`np.all(np.std(segment.astype(np.float64), axis=-1) <= embeddings_cfg.zscore_eps)`) per subject before preprocessing, persist `flatline_window_count: int = 0` and `flatline_baseline_count: int = 0` inside `ShardCheckpointMeta` (`shards/<sid>.meta.json`) so shard-cached resume runs (`skipped_subjects > 0`) preserve exact dataset-wide flatline totals, and record `flatline_window_count`, `flatline_baseline_count`, `flatline_ratio`, and `flatline_baseline_ratio` in `EmbeddingAuditReport` (with defaults `0` / `0.0` so `P1-S08`/`P1-S09` JSON audits remain readable).
     - Forward `persisted.flatline_window_count` and `persisted.flatline_baseline_count` inside `verify_embeddings()` into `evaluate_embeddings()`, verify exact ratio parity (`atol=1e-9`) against `persisted.flatline_ratio` / `persisted.flatline_baseline_ratio`, enforce `flatline_ratio <= embeddings_cfg.max_flatline_ratio` (`0.50`), deduplicate merged warnings via `tuple(dict.fromkeys(...))`, and log all 4 flatline metrics in both `_emit_mlflow_tracking()` and `_emit_run_bundle_file()` (`RunBundle.metrics`).
     - Clamp waveform `std` with `zscore_eps = 1e-6` so flatline inputs preprocess to finite zero waveforms `(0.0)` without `NaN`/`Inf`, allowing `EfficientNetContrastive` (via learned `BatchNorm1d` and `embedding.bias` parameters) and `MockEDAEncoder` (via a deterministic non-zero bias vector) to emit finite, non-zero baseline embeddings (`L2 norm > min_l2_norm_eps`).

4. **Non-Breaking R1.2 Downstream Reuse (`P1-S10`, `P1-S11`, `P1-S12`):**
   - *Validation:* Live `NormalizationConfig.eda` (`configs/normalization/default.yaml`: `apply_subject_baseline_centering=False`, `apply_fold_local_zscore=True`, `fold_calibration_subset="low_arousal_or_neutral_train"`), `NormalizationConfig.for_modality("eda")`, `configs/eval/full_multimodal.yaml` (`candidate_mode: full_multimodal`, `reference_teacher_modes: [eeg_only, multimodal]`), and `src/samav/eval/` (`TEACHER_MODE_TO_MODEL_NAME["full_multimodal"] = "full_multimodal_teacher"`) **already exist** in the live codebase. At the same time, live `dvc.yaml` (`normalize_deap`), `tests/test_normalization.py`, and `tests/test_teacher_pipeline.py` invoke `samav norm run/verify --modality all` and `samav teacher train/verify --mode all` on R1.2 (`eeg` + `ppg`) workspaces without `--eda-encoder`.
   - *Decision:*
     - **`samav norm` (`P1-S10`):** Add `--modality eda` and `--eda-encoder: EncoderName | None = None` (defaulting to `"edamame"` when `--modality eda`). When `--modality all` is invoked without `--eda-encoder`, normalize `("eeg", "ppg")` (preserving `100%` backward compatibility with `dvc.yaml`'s `normalize_deap` stage and `tests/test_normalization.py`); when `--modality all --eda-encoder <enc>` is passed, normalize `("eeg", "ppg", "eda")`.
     - **`samav teacher` (`P1-S11`):** Expand `TeacherMode` to `Literal["multimodal", "eeg_only", "full_multimodal"]` and `TeacherModelName` to include `"full_multimodal_teacher"`; enforce `mode == "full_multimodal"` $\iff$ canonical ordered `modalities == ("eeg", "ppg", "eda")`; add `configs/teacher/full_multimodal.yaml`; register `"full_multimodal": (("eeg", "luna"), ("ppg", "normwear2"), ("eda", "edamame"))` in `DVC_REGISTERED_TEACHER_PAIRS`; stage **both** `normalized/<dataset>/eda/<enc>` and uncentered `embeddings/<dataset>/eda/<enc>` in `teacher/job_spec.py` and `dvc.yaml` (because `eda` has `centered_artifacts_emitted == False`); harden `_has_embeddings_sentinel()` and `_load_single_modality_input()` in `teacher/data_loader.py` so multi-uncentered-modality (`ppg` + `eda`) `$SAMAV_COLAB_CACHE_RO` fallback checks **`all(...)`** uncentered modalities (plus per-modality RO fallback); log `teacher_eda_encoder` as the 8th `RunBundle.params` key (`270 + 12 + 8 = 290 <= MAX_RUN_PARAMS = 384`); and keep `--mode all` defaulting to `R1_2_TEACHER_MODES = ("multimodal", "eeg_only")` unless `--eda-encoder` is explicitly supplied (`ALL_TEACHER_MODES = ("multimodal", "eeg_only", "full_multimodal")`).
     - **`samav eval` (`P1-S12`):** Run `samav eval run deap --candidate-mode full_multimodal` with **zero edits** to `src/samav/eval/`, reading and verifying `bootstrap_comparisons.parquet` (`162` rows), `concordance_audit.parquet` (`126` rows), and `eval_audit.json` under `data/[synthetic/]eval/deap/full_multimodal/`.

### 1.2 Locked EDA Physics & Lift Evaluation Policy (`SPEC-1` & `SPEC-2` Resolved)

Per human review (`2026-12-29`) and empirical verification against `PCC-Lab-USI/UME-eda-foundation-model` and live DEAP `signals/s01..s32.npz`, **Option 1A** and **Option 2A** are locked:

| Decision Area | Locked Choice | Rationale & Empirical Verification |
| :--- | :--- | :--- |
| **Upstream Encoder & Alias (`SPEC-1`)** | `encoder_name = "edamame"` $\rightarrow$ `PCC-Lab-USI/UME-eda-foundation-model` (`6ee5a174525487ef8824b35d250f93bd923c74b2`, $D=64$, $4\text{ Hz}$) | **UME** is the MIT-licensed 1D `EfficientNetContrastive` foundation encoder trained on the 25,000-hour **EDAMAME** wearable EDA archive (`stem_conv` expects 3 ordered channels: `[mixed, phasic, tonic]`). |
| **DEAP Geneva Polarity Harmonization (`SPEC-1`, `SPEC-15`)** | `eda_deap_invert_geneva_resistance = True`, `eda_deap_geneva_max_subject_idx = 22` (negates `-x` on `s01`–`s22` when `dataset == "deap"` and `not is_synthetic`) | Live DEAP `s01`–`s22` (Geneva, `68.75%` of subjects) store mean-centered skin resistance in Ohms (downward SCR drops), while `s23`–`s32` (Twente) store skin conductance in nS (upward SCR peaks) and synthetic DEAP (`deap_synthetic.py`) generates upward SCR bumps (`+2.0e4`). Config-driven on-the-fly `-x` aligns first-order conductance perturbations with UME's $\mu\text{S}$ pretraining without altering `P1-S03` `.npz` files or `manifest_sha256`. |
| **3-Channel Split & Unpadded Pooling (`SPEC-1`, `SPEC-12`)** | Amplitude-preserving `0.05 Hz` order-2 Butterworth SOS on window-z-scored `z` (`< 20 s` short-baseline `tonic = mean(z)` fallback) + direct `(B, 3, T)` `Conv1d(3, 64)` + unpadded `AdaptiveAvgPool1d(1)` | Preserves calm-vs-aroused phasic-to-tonic amplitude ratios (avoiding unit-variance noise inflation on quiet windows), prevents sub-cycle IIR ringing on $3\text{ s}$ (`12`-sample) baselines, and pools $30\text{ s}$ (`120`-sample) / $3\text{ s}$ (`12`-sample) sequences natively without $50\%\text{--}95\%$ padding dilution. |
| **`P1-S13` EDA Lift Gating Role (`SPEC-2`)** | Zero-edit `src/samav/eval/` (`eval=full_multimodal`); `P1-S13` DoD gates on 4-gate `report.passed == True` (`--fail-on-gate` default `False`); `@champion` freeze rule deferred to `P1-S17` | Quantifies marginal EDA lift (`full_multimodal - multimodal`, `eeg_only`, `multimodal_classical` across `162` bootstrap / `126` concordance rows) without treating physiologically expected neutral valence lift (`ci_low <= 0`) as a software failure; `P1-S17` combines DEAP, `MAHNOB-HCI` (`P1-S15`), and identity-probe (`P1-S16`) evidence for final `@champion` selection. |
| **`dvc.yaml` Canonical EEG Encoder (`SPEC-2`)** | Keep `--eeg-encoder luna` in `dvc.yaml` (`train_teacher_deap_full_multimodal`, `eval_deap_r1_3`); support `--eeg-encoder reve` on CLI, Colab export, and Page 11 | Preserves `100%` DAG consistency with `normalize_deap` and `train_teacher_deap_{multimodal,eeg_only}` while allowing immediate controlled-ablation runs against local `reve`-trained Teacher artifacts. |

---

## 2. Objective and Scope

### 2.1 Objective
Integrate frozen **EDA** foundation embeddings (**EDAMAME / UME**) into SAMAV's DEAP pipeline, train the 3-modality `full_multimodal` Teacher (`eeg` + `ppg` + `eda`), and verify via **P1-S12**'s paired subject-level cluster bootstrap 95% CIs and DEAP concordance audit how adding EDA affects arousal, valence, and stress prediction relative to the R1.2 `multimodal` (`eeg` + `ppg`) Teacher, `eeg_only` Teacher, and `R1.1` classical baseline.

### 2.2 In Scope (P1-S13)
- **Configuration & Schema Extensions (`src/samav/config/schema.py`, `configs/`):**
  - Expand `EmbeddingModality` to `Literal["eeg", "ppg", "eda"]`, `EncoderName` to `Literal["luna", "reve", "normwear2", "edamame", "mock"]`, `MODALITY_ALLOWED_ENCODERS["eda"] = frozenset({"edamame", "mock"})`, `TeacherMode` to `Literal["multimodal", "eeg_only", "full_multimodal"]`, and `TeacherModelName` to `Literal["multimodal_teacher", "eeg_only_teacher", "full_multimodal_teacher"]`.
  - Add 12 bounded, `allow_inf_nan=False`-validated optional/defaulted fields to `EmbeddingsConfig` for `EfficientNetContrastive` and EDA physics (`model_in_channels`, `model_stem_channels`, `model_head_channels`, `model_kernel_size`, `model_stride`, `model_expand_ratio`, `model_se_ratio`, `model_dropout`, `eda_tonic_cutoff_hz`, `eda_deap_invert_geneva_resistance`, `eda_deap_geneva_max_subject_idx`, `max_flatline_ratio`) with cross-field invariants for `encoder_name == "edamame"`, keeping flattened `SamavConfig` + `RunBundle.params` at `290 / 384` (`94` slots of headroom).
  - Add `configs/embeddings/_eda_base.yaml`, `configs/embeddings/eda_edamame.yaml` (`repo_id: PCC-Lab-USI/UME-eda-foundation-model`, `checkpoint_revision: "6ee5a174525487ef8824b35d250f93bd923c74b2"`, `checkpoint_filename: model.safetensors`, `embedding_dim: 64`, `target_sample_rate_hz: 4`, `expected_channels: 1`), and `configs/embeddings/eda_mock.yaml` ($D=64$, `128 Hz`, pure NumPy).
  - Add `configs/teacher/full_multimodal.yaml` (`mode: full_multimodal`, `modalities: [eeg, ppg, eda]`, matching `configs/teacher/default.yaml` optimization/security bounds).
- **Modular EDA Embedding Engine (`src/samav/embeddings/`):**
  - `base.py`: Add torch-free `EDAEncoder` protocol, `create_eda_encoder()`, `SignalEncoder = EEGEncoder | PPGEncoder | EDAEncoder`, backward-compatible `flatline_*` fields on `ShardCheckpointMeta` and `EmbeddingAuditReport`, and `modality == "eda"` hash extension in `compute_encoder_config_hash()`.
  - `_adapter_utils.py`, `_edamame_backbone.py` & `eda_edamame.py`: Audited MIT-attributed pure-PyTorch `EfficientNetContrastive` backbone (`expected_edamame_encoder_keys(cfg)` verifying all `366` `model.safetensors` tensors) and frozen **EDAMAME/UME** adapter (`.safetensors`-only via `load_safetensors_backbone()`, lazy `torch`/`scipy`/`safetensors`/`huggingface_hub` imports inside `eda_edamame.py`, polyphase resampling $128 \rightarrow 4\text{ Hz}$, flatline-safe z-scoring, 3-channel `(mixed, phasic, tonic)` `(B, 3, T)` SOS Butterworth decomposition, dedicated `(B, 3, T)` `encode_batch()` validator, and `resolve_amp_dtype()`).
  - `eda_mock.py`: Pure-NumPy deterministic zero-weight CPU mock encoder ($D=64$, domain-separated seed `0x5A4D4544`, non-zero deterministic bias vector for flatline L2-norm safety, zero `torch`/`scipy`/network imports).
  - `eda_pipeline.py`, `eeg_pipeline.py`, `_shards.py`, `job_spec.py`, `verifier.py`: Thin `EdaEmbeddingRequest` / `run_eda_embedding_pipeline` facade delegating to `_run_embedding_pipeline()`; `is_synthetic` propagation and config-driven DEAP Geneva `1..eda_deap_geneva_max_subject_idx` negation in `_extract_subject_shards()`; per-subject shard flatline persistence; `DVC_REGISTERED_MODALITY_ENCODERS` updated with `("eda", "edamame")`; flatline metrics logged in both `_emit_mlflow_tracking()` and `_emit_run_bundle_file()` (`data/compute/runs/<bundle_id>/run_bundle.json`); and read-only flatline forwarding, ratio parity checks, warning deduplication, and `max_flatline_ratio` enforcement in `verifier.py`.
- **Downstream R1.2 Pipeline & CLI Wiring (`src/samav/cli/`, `src/samav/teacher/`):**
  - `src/samav/cli/embed.py`: Add `samav embed eda <dataset>` with full CLI flag parity to `embed eeg`/`embed ppg` (including `--gpu`, `--export-notebook` + `rclone`/Drive flags, `--emit-bundle`, `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, path overrides, `-o`, and `--format text|json` across `_run_embed_command`), render flatline counts/ratios in `_render_audit_table()`, and extend `samav embed verify --modality eeg|ppg|eda` (`_DEFAULT_ENCODER_BY_MODALITY["eda"] = "edamame"`).
  - `src/samav/cli/norm.py`: Enable `--modality eda`, `--eda-encoder`, and `--format text|json` on `samav norm run` and `samav norm verify` while keeping `--modality all` without `--eda-encoder` scoped to `("eeg", "ppg")`.
  - `src/samav/teacher/{data_loader,job_spec,pipeline,schemas,verifier}.py` & `src/samav/cli/teacher.py`: Enable `mode="full_multimodal"` (`_TEACHER_PRESET_BY_MODE["full_multimodal"] = "full_multimodal"`), `--eda-encoder`, and `--format text|json` across local training, 5-gate verification, multi-uncentered-modality (`all(...)` + per-modality) `$SAMAV_COLAB_CACHE_RO` fallback, `DVC_REGISTERED_TEACHER_PAIRS["full_multimodal"]`, Colab CLI / 1-cell Colab Web `--export-notebook`, AWS Spot staging (`normalized` + uncentered `embeddings`), and `RunBundle` sync (`R1_2_TEACHER_MODES` vs. `ALL_TEACHER_MODES`).
  - Verify `samav eval run deap --candidate-mode full_multimodal` and `samav eval verify deap --candidate-mode full_multimodal` (**P1-S12**) execute cleanly end-to-end with **zero edits** to `src/samav/eval/`.
- **SAMAV Workbench UI — Page 11 (`11_eda_integration.py`, `eda_helpers.py`) + Minimal Pages 8/9 Selector Parity:**
  - Add `src/samav/ui/pages/11_eda_integration.py` and `src/samav/ui/eda_helpers.py` (`lstat()` `StatToken` `@st.cache_data` invalidation, namespaced `eda_int_*` session keys, local `mock`-only in-process extraction guard, step-by-step or 1-click local `mock` end-to-end trigger, EDA cache & flatline KPI cards, 2D PCA / L2 norm / dim-std diagnostics, and an **EDA Lift Scorecard** reading `eval_audit.json`, `bootstrap_comparisons.parquet`, and `concordance_audit.parquet` from `data/[synthetic/]eval/<dataset>/full_multimodal/`).
  - Minimally extend Page 8 (`08_baseline_normalization.py`) and Page 9 (`09_teacher_training.py`) selectors so `"eda"` normalized caches and `"full_multimodal"` Teacher artifacts can also be inspected there without errors.
- **DVC, MLflow, Boundary Tests & Offline CI:**
  - Add disjoint stages `embed_eda_edamame`, `normalize_deap_eda`, `train_teacher_deap_full_multimodal`, and `eval_deap_r1_3` (all with `--skip-cloud --skip-dvc`) to `dvc.yaml`.
  - Log EDA extraction metrics (including `flatline_window_count`, `flatline_baseline_count`, `flatline_ratio`, & `flatline_baseline_ratio`) and `full_multimodal` Teacher runs to `dev` **MLflow** and `RunBundle`.
  - Extend `tests/test_boundaries.py` and `.github/workflows/ci.yml` with zero-cost synthetic CPU tests and hermetic remote `--dry-run` checks.

### 2.3 Out of Scope (Deferred to Later Stories)
- Modifying canonical `P1-S03` `data/processed/deap/` `.npz` files or `manifest.parquet` (`manifest_sha256` remains immutable across Phase 1).
- Editing `src/samav/eval/` (**P1-S12** already supports `candidate_mode="full_multimodal"` and `reference_teacher_modes=("eeg_only", "multimodal")` natively).
- **MAHNOB-HCI** EDA canonicalization and cross-dataset validation (`P1-S14`, `P1-S15`).
- Subject-identity linear probe audit on $L_T$ (`P1-S16`).
- Final automated Gate 1 `@champion` Teacher selection and freeze (`P1-S17`).
- Profile 2 (`PPG + EDA + Motion`) Student distillation (`Phase 2 / R2.3`).

---

## 3. Modular Architecture and Repository Additions

### 3.1 High-Level Data Flow

```text
  data/[synthetic/]processed/deap/signals/s01..s32.npz (channel_modalities == "eda" -> "EDA" @ 128 Hz)
                 + manifest.parquet (P1-S03; or $SAMAV_COLAB_CACHE_RO)
                        |
                        v  (CLI: samav embed eda deap --encoder edamame|mock)
        src/samav/embeddings/eda_pipeline.py -> _run_embedding_pipeline() (Local / Colab / AWS Spot)
           ├── _edamame_backbone.py + eda_edamame.py (safetensors, 128->4 Hz, (B,3,T) SOS split, AMP)
           └── eda_mock.py                           (Pure-NumPy CPU, D=64, flatline-safe bias)
                        |
                        v  (Lock: data/[synthetic/]embeddings/deap/eda/<encoder>/.embed.lock)
        data/[synthetic/]embeddings/deap/eda/<encoder>/
           ├── shards/<sid>_{windows,baselines}.parquet + <sid>.meta.json (excluded from remote tar)
           ├── window_embeddings.parquet     (5,120 x [window_id, subject_id, trial_idx, window_idx, emb_0..63])
           ├── baseline_embeddings.parquet   (1,280 x [subject_id, trial_idx, emb_0..63])
           └── embedding_audit.json          (includes flatline_window_count, flatline_ratio & collapse checks)
        (+ data/compute/runs/<bundle_id>/run_bundle.json when --emit-bundle is set on remote workers)
                        |
                        v  (P1-S10 Reuse: samav norm run deap --modality eda --eda-encoder <encoder>)
        data/[synthetic/]normalized/deap/eda/<encoder>/
           ├── fold_stats.parquet            (calm/neutral train-only z-score; >=32 fallback to all_train)
           └── normalization_audit.json      (centered_artifacts_emitted=False)
                        |
                        v  (P1-S11 Reuse: samav teacher train deap --mode full_multimodal)
        data/[synthetic/]teacher/deap/full_multimodal/
           ├── checkpoints/{loso,lso,bi_disjoint}/fold_*/{best_val,final_epoch}.safetensors
           ├── oof_predictions.parquet       (model_name="full_multimodal_teacher")
           ├── teacher_latents.parquet       (active roles train/val/test + logits + lt_0..127)
           ├── training_history.parquet
           └── teacher_audit.json
                        |
                        v  (P1-S12 Reuse — ZERO EDITS: samav eval run deap --candidate-mode full_multimodal)
        data/[synthetic/]eval/deap/full_multimodal/
           ├── bootstrap_comparisons.parquet (162 rows: vs. eeg_only_teacher, multimodal_teacher, multimodal_classical)
           ├── concordance_audit.parquet     (126 rows: candidate + 2 ref teachers + classical)
           └── eval_audit.json               (EvalAuditReport — controlled ablation parity on {"eeg", "ppg"})
                        |
            +-----------+-----------+
            v                       v
  CLI: samav embed/norm/teacher/eval   UI: Page 11 (11_eda_integration.py)
```

### 3.2 New & Updated Files

```text
samav/
├── configs/
│   ├── embeddings/
│   │   ├── _eda_base.yaml                     # New: shared EDA modality defaults, tonic cutoff, Geneva bound & security bounds
│   │   ├── eda_edamame.yaml                   # New: pinned PCC-Lab-USI/UME-eda-foundation-model SHA, 4 Hz, D=64
│   │   └── eda_mock.yaml                      # New: pure-NumPy mock EDA encoder (D=64, 128 Hz)
│   └── teacher/
│       └── full_multimodal.yaml               # New: mode=full_multimodal, modalities=[eeg, ppg, eda]
├── dvc.yaml                                   # Updated: embed_eda_edamame, normalize_deap_eda, train_teacher_deap_full_multimodal, eval_deap_r1_3
├── .github/workflows/ci.yml                   # Updated: synthetic mock EDA -> norm -> full_multimodal -> eval + remote dry-runs
├── src/samav/
│   ├── config/
│   │   └── schema.py                          # Updated: EmbeddingModality="eda", EncoderName="edamame", TeacherMode="full_multimodal", UME/EDA bounds
│   ├── embeddings/
│   │   ├── base.py                            # Updated: EDAEncoder, create_eda_encoder, flatline fields, modality="eda" hash
│   │   ├── _adapter_utils.py                  # Updated: lowpass SOS (mixed, phasic, tonic) helper + expected_edamame_encoder_keys()
│   │   ├── _edamame_backbone.py               # New: audited MIT pure-PyTorch UME EfficientNetContrastive backbone (lazy-loaded by eda_edamame.py)
│   │   ├── eda_edamame.py                     # New: frozen EDAMAME/UME adapter (safetensors-only, lazy torch/scipy, (B,3,T) validator)
│   │   ├── eda_mock.py                        # New: deterministic pure-NumPy mock EDA encoder (flatline-safe bias)
│   │   ├── eda_pipeline.py                    # New: typed torch-free EDA facade delegating to _run_embedding_pipeline
│   │   ├── eeg_pipeline.py                    # Updated: is_synthetic Geneva negation, flatline counting, shard resume, MLflow & RunBundle metrics
│   │   ├── _shards.py                         # Updated: returns & validates ShardCheckpointMeta with flatline counts
│   │   ├── job_spec.py                        # Updated: registers ("eda", "edamame") in DVC_REGISTERED_MODALITY_ENCODERS
│   │   └── verifier.py                        # Updated: forwards persisted flatline counts, checks ratio parity <= max_flatline_ratio, dedups warnings
│   ├── teacher/
│   │   ├── schemas.py                         # Updated: supports mode="full_multimodal" / "full_multimodal_teacher" (R1_2_TEACHER_MODES vs ALL_TEACHER_MODES)
│   │   ├── data_loader.py                     # Updated: resolve_encoders_for_mode(..., eda_encoder=...) & all-uncentered/per-modality Colab RO fallback
│   │   ├── job_spec.py                        # Updated: registers full_multimodal in DVC_REGISTERED_TEACHER_PAIRS; stages normalized + raw embeddings for eda
│   │   ├── pipeline.py                        # Updated: passes eda_encoder; logs teacher_eda_encoder in RunBundle/MLflow
│   │   └── verifier.py                        # Updated: accepts eda_encoder in verify_teacher()
│   ├── cli/
│   │   ├── embed.py                           # Updated: adds `samav embed eda`, `--format text|json`, flatline rows, & verify `--modality eda`
│   │   ├── norm.py                            # Updated: adds `--modality eda`, `--eda-encoder`, & `--format text|json` (preserving R1.2 `--modality all`)
│   │   └── teacher.py                         # Updated: adds `--mode full_multimodal`, `--eda-encoder`, `_TEACHER_PRESET_BY_MODE`, & `--format text|json`
│   └── ui/
│       ├── app.py                             # Updated: adds Page 11 navigation callout
│       ├── normalization_helpers.py           # Updated: optional eda_encoder formatting support for Page 8
│       ├── teacher_helpers.py                 # Updated: optional eda_encoder / full_multimodal support for Page 9
│       ├── eda_helpers.py                     # New: pure helpers for Page 11 (StatToken, PCA, flatline KPIs, EDA Lift forest plot)
│       └── pages/
│           ├── 08_baseline_normalization.py   # Updated: adds "eda" single-modality inspection option
│           ├── 09_teacher_training.py         # Updated: adds "full_multimodal" variant & EDA encoder selector
│           └── 11_eda_integration.py          # New: Page 11 EDA Audit, Step/1-Click Runner & EDA Lift Scorecard
└── tests/
    ├── test_boundaries.py                     # Updated: AST + subprocess torch/scipy/UI isolation for eda_* and Page 11
    ├── test_teacher_pipeline.py               # Updated: replaces R1.2 EDA-ban test with full_multimodal invariant & param-budget tests
    ├── test_eda_embeddings.py                 # New: mock extraction, synthetic safetensors UME backbone, flatline guard/verify, shard resume, CLI
    ├── test_full_multimodal_teacher.py        # New: 3-modality mock Teacher, multi-modality Colab RO fallback, + zero-edit P1-S12 lift evaluation
    └── test_ui_eda_integration.py             # New: offline helper tests + Streamlit AppTest empty/populated/error checks for Page 11
```

---

## 4. Functional Requirements

### FR-1: Frozen `EDAEncoder` Contract, Audited `UME` Backbone & Segment-Local EDA Preprocessing
1. **Torch-Free Protocol & Canonical `.npz` Modality Selection:**
   - Define `EDAEncoder(Protocol)` in `src/samav/embeddings/base.py` matching `EEGEncoder` and `PPGEncoder`, plus `create_eda_encoder(cfg: EmbeddingsConfig) -> EDAEncoder` and `create_encoder()` dispatch for `cfg.modality == "eda"`.
   - Select channels dynamically from canonical `signals/<subject_id>.npz` where `channel_modalities == "eda"` (for DEAP: `1` channel named `"EDA"` at canonical index `32`, `128 Hz`), enforcing symlink rejection, path containment inside `processed_dir`, `max_npz_bytes` (`200 MiB`), `resolved_expected_channels == 1`, and zero `NaN`/`Inf` in raw waveforms.
2. **Pre-Preprocessing Raw Flatline Counting, Shard Persistence, & Read-Only Verifier Parity (`SPEC-4`, `SPEC-13`):**
   - Before resampling or z-scoring each subject's trial windows (`[start_sample:end_sample]`) and deduplicated pre-trial baselines (`[0:baseline_end_sample]`), count flatline segments where `np.all(np.std(segment.astype(np.float64), axis=-1) <= embeddings_cfg.zscore_eps)`.
   - Persist `flatline_window_count: int = Field(default=0, ge=0)` and `flatline_baseline_count: int = Field(default=0, ge=0)` in `ShardCheckpointMeta` (`shards/<subject_id>.meta.json`) and return `ShardCheckpointMeta` alongside `(win_tbl, base_tbl)` from `load_valid_subject_shards()` so cached subject shard loads (`skipped_subjects > 0`) aggregate exact dataset-wide flatline totals without re-reading `.npz` files.
   - Record `flatline_window_count`, `flatline_baseline_count`, `flatline_ratio = flatline_window_count / actual_windows` (`0.0` if empty), and `flatline_baseline_ratio = flatline_baseline_count / actual_baselines` (`0.0` if empty) in `EmbeddingAuditReport` (and log all 4 metrics in both `_emit_mlflow_tracking()` and `_emit_run_bundle_file()`), emit a structured warning when `flatline_window_count > 0` or `flatline_baseline_count > 0`, and fail verification if `flatline_window_count > actual_windows`, `flatline_baseline_count > actual_baselines`, or `flatline_ratio > embeddings_cfg.max_flatline_ratio` (`0.50`).
   - In read-only `verify_embeddings()` (`src/samav/embeddings/verifier.py`), forward `persisted.flatline_window_count` and `persisted.flatline_baseline_count` into `evaluate_embeddings()`, verify `abs(persisted.flatline_ratio - live_report.flatline_ratio) <= 1e-9` and `abs(persisted.flatline_baseline_ratio - live_report.flatline_baseline_ratio) <= 1e-9`, enforce `live_report.flatline_ratio <= embeddings_cfg.max_flatline_ratio`, and deduplicate merged warnings via `tuple(dict.fromkeys((*persisted.warnings, *live_report.warnings)))`.
3. **Audited `PCC-Lab-USI/UME-eda-foundation-model` Backbone & Segment-Local `(B, 3, T)` Preprocessing (`SPEC-1` Option 1A, `SPEC-12`, `SPEC-15`):**
   - Lock `configs/embeddings/_eda_base.yaml` and `configs/embeddings/eda_edamame.yaml` to `repo_id: PCC-Lab-USI/UME-eda-foundation-model` (MIT, `requires_hf_token: false`), `checkpoint_revision: "6ee5a174525487ef8824b35d250f93bd923c74b2"`, `checkpoint_filename: model.safetensors`, `embedding_dim: 64`, `target_sample_rate_hz: 4`, `patch_size: 1`, `model_in_channels: 3`, `model_stem_channels: 64`, `model_embed_dim: 64` (`mbconv_channels`), `model_depth: 16` (`num_mbconv_blocks`), `model_head_channels: 248`, `model_kernel_size: 3`, `model_stride: 2`, `model_expand_ratio: 4`, `model_se_ratio: 0.25`, `model_dropout: 0.1`, `eda_tonic_cutoff_hz: 0.05`, `eda_deap_invert_geneva_resistance: true`, `eda_deap_geneva_max_subject_idx: 22`, and `max_flatline_ratio: 0.50`.
   - Enforce `EmbeddingsConfig` cross-field invariants when `encoder_name == "edamame"`: require all UME architecture fields and `eda_tonic_cutoff_hz` to be non-`None`, `model_in_channels == 3`, `resolved_expected_channels == 1`, and `0.0 < eda_tonic_cutoff_hz < 0.5 * target_sample_rate_hz`; validate the loaded `model.safetensors` state-dict against `expected_edamame_encoder_keys(cfg)` (`366` tensors) via `load_safetensors_backbone()`.
   - Pass `is_synthetic=request.synthetic` explicitly into `_extract_subject_shards()`. When `embeddings_cfg.modality == "eda"`, `embeddings_cfg.eda_deap_invert_geneva_resistance == True`, `dataset_cfg.name == "deap"`, and `not is_synthetic`, negate raw channel `"EDA"` (`-x`) for Geneva subjects whose `s<NN>` integer index lies in `1..embeddings_cfg.eda_deap_geneva_max_subject_idx` (`s01`–`s22`) prior to `encoder.preprocess()` so skin resistance drops align with upward skin conductance SCR peaks without inverting synthetic fixtures.
   - Inside `EdamameEncoder.preprocess()` (strictly segment-local, zero cross-window leakage):
     1. Validate raw input `(B, 1, T_raw)` against `channel_names` (`len(channel_names) == 1`) via `validate_signal_batch(..., modality_label="EDA")`.
     2. Resample $128\text{ Hz} \rightarrow 4\text{ Hz}$ via `resample_poly_batch` (`3,840 -> 120` samples for $30\text{ s}$ windows; `384 -> 12` samples for $3\text{ s}$ baselines), asserting resampled length $T \ge 8$.
     3. Apply flatline-safe z-scoring `z = segment_local_zscore(arr, zscore_eps=1e-6)` (`(B, 1, T)`).
     4. Decompose `z` into 3 ordered channels `[mixed, phasic, tonic]` of shape `(B, 3, T)`: when `T >= ceil(target_sample_rate_hz / eda_tonic_cutoff_hz)` ($\ge 80$ samples $= 20\text{ s}$ @ $4\text{ Hz}$), compute `tonic` via order-2 Butterworth low-pass SOS `sosfiltfilt` at `eda_tonic_cutoff_hz` (`0.05 Hz`, with `padlen` clamping) and `phasic = z - tonic`; for shorter segments (such as $3\text{ s}$ = $12$-sample baselines where a $20\text{ s}$-period filter is sub-cycle), set `tonic = np.broadcast_to(np.mean(z, axis=-1, keepdims=True), z.shape)` and `phasic = z - tonic`, returning contiguous `float32` `(B, 3, T)`.
   - Inside `EdamameEncoder.encode_batch(preprocessed_batch, channel_names)`: validate `len(channel_names) == 1` and validate 3D `preprocessed_batch` directly against `(B, self._cfg.model_in_channels, T)` (`shape[1] == 3`, `T >= 8`, finite `float32` — **not** `validate_signal_batch`, which would compare `len(channel_names) == 1` against expanded channel dim `3`), feed `(B, 3, T)` directly into `_edamame_backbone.py`'s `Conv1d(3, 64)` stem (`stem_conv` $\rightarrow$ `16` `MBConv1D` blocks $\rightarrow$ `head_conv` $\rightarrow$ `AdaptiveAvgPool1d(1)` $\rightarrow$ `Linear(248, 64)`) under `torch.inference_mode()` + `resolve_amp_dtype()`, cast to contiguous `float32` `(B, 64)`, and assert finiteness. Never zero out flatline output embeddings so Gate 4 (`min_l2 > 1e-6`) holds even when isolated flatline windows occur.
4. **Pure-NumPy `MockEDAEncoder` (`eda_mock.py`):**
   - Zero `torch`, `scipy`, `safetensors`, or `huggingface_hub` imports; domain-separated projection seed `_EDA_MOCK_PROJECTION_SEED = 0x5A4D4544`; applies `segment_local_zscore(zscore_eps=1e-6)`, projects `_extract_channel_summary_features(arr)` to `(B, D)` ($D=64$), and adds a small deterministic unit-scaled bias vector (`norm = 0.1`, seeded from `_EDA_MOCK_PROJECTION_SEED ^ 0xB1A5`) so even an all-zero flatline input produces a deterministic, finite, non-zero vector (`L2 norm > min_l2_norm_eps`) while non-flatline windows remain non-collapsed (`median_dim_std >> 1e-4`).

### FR-2: Seamless `P1-S10` Normalization, `P1-S11` `full_multimodal` Teacher, & Zero-Edit `P1-S12` Lift Wiring
1. **Normalization (`P1-S10` Reuse):**
   - `samav norm run deap --modality eda [--eda-encoder edamame|mock]` reuses `NormalizationConfig.eda` (`apply_subject_baseline_centering=False`, `apply_fold_local_zscore=True`, `fold_calibration_subset="low_arousal_or_neutral_train"`, `min_calibration_windows=32` fallback to `all_train`), emitting `fold_stats.parquet` and `normalization_audit.json` under `data/[synthetic/]normalized/deap/eda/<enc>/`.
   - `--modality all` preserves `("eeg", "ppg")` when `--eda-encoder` is omitted (keeping `dvc.yaml`'s `normalize_deap` stage and `tests/test_normalization.py` unbroken) and normalizes `("eeg", "ppg", "eda")` when `--eda-encoder <enc>` is explicitly passed.
2. **Full-Multimodal Teacher (`P1-S11` Reuse, `SPEC-14`, `SPEC-16`):**
   - `configs/teacher/full_multimodal.yaml` locks `mode: full_multimodal` and `modalities: [eeg, ppg, eda]`, with `TeacherConfig.model_name == "full_multimodal_teacher"` and `_TEACHER_PRESET_BY_MODE = {"multimodal": "default", "eeg_only": "eeg_only", "full_multimodal": "full_multimodal"}`.
   - `samav teacher train deap --mode full_multimodal --trainer torch|mock --eeg-encoder <e> --ppg-encoder <p> --eda-encoder <d>` projects `[eeg, ppg, eda]` into `TeacherFusionNet` (`3 * proj_dim -> latent_dim`, `239,746` params $\ll 1\text{M}$ cap) and writes dual `.safetensors` checkpoints (`best_val.safetensors`, `final_epoch.safetensors`), `oof_predictions.parquet` (`model_name="full_multimodal_teacher"`), `teacher_latents.parquet` (`train`/`val`/`test` active roles + logits), `training_history.parquet`, and `teacher_audit.json` under `data/[synthetic/]teacher/deap/full_multimodal/`.
   - `teacher/job_spec.py` registers `"full_multimodal": (("eeg", "luna"), ("ppg", "normwear2"), ("eda", "edamame"))` in `DVC_REGISTERED_TEACHER_PAIRS`, stages both `normalized/<dataset>/eda/<d>` and uncentered `embeddings/<dataset>/eda/<d>` (`dvc_pull_targets` on `aws_spot`, `cache_rel_paths` on `colab`), forwards `--eda-encoder <d>`, and logs `teacher_eda_encoder` in `RunBundle.params` / MLflow (`290 <= 384` total params).
   - `teacher/data_loader.py` updates `_has_embeddings_sentinel()` to require **`all(...)`** over uncentered modalities (`not norm_cfg.for_modality(m).apply_subject_baseline_centering`) and falls back per-modality to `$SAMAV_COLAB_CACHE_RO` inside `_load_single_modality_input()` when uncentered `ppg` and `eda` caches span local `data_dir` and `$SAMAV_COLAB_CACHE_RO`.
   - `--mode all` preserves `R1_2_TEACHER_MODES = ("multimodal", "eeg_only")` when `--eda-encoder` is omitted and trains/verifies `ALL_TEACHER_MODES = ("multimodal", "eeg_only", "full_multimodal")` when `--eda-encoder <d>` is explicitly passed.
3. **Paired Bootstrap Lift & Concordance Evaluation (`P1-S12` Zero-Edit Reuse):**
   - `samav eval run deap --candidate-mode full_multimodal` automatically injects `eval=full_multimodal` (`reference_teacher_modes: [eeg_only, multimodal]`), enforces `_validate_controlled_ablation_parity()` across `trainer` and shared `{"eeg", "ppg"}` `modality_provenance` digests (`encoder_name`, `input_parquet_sha256`, `fold_stats_sha256`, `norm_audit_config_hash`), and writes `bootstrap_comparisons.parquet` (`162` rows), `concordance_audit.parquet` (`126` rows), and `eval_audit.json` under `data/[synthetic/]eval/deap/full_multimodal/` with **zero edits** to `src/samav/eval/`.

### FR-3: Unified Intuitive CLI (`samav embed`, `samav norm`, `samav teacher`, `samav eval`)
All execution and verification subcommands (`samav embed {eeg,ppg,eda,verify}`, `samav norm {run,verify}`, `samav teacher {train,verify}`, `samav eval {run,verify}`) support `--synthetic`, `--strict-full`, `--skip-dvc`, directory overrides, and `--format text|json` (plus `--dry-run`, `--force`, `--skip-cloud`, and `-o/--override` on execution subcommands), exiting `0` on pass and `1` on domain/verification error (`2` on invalid CLI flag choices):

```bash
# 1. Extract & verify frozen EDA embeddings (Local / Colab CLI / Colab Web .ipynb / AWS Spot)
uv run samav embed eda deap --encoder edamame --backend colab \
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache --dry-run
uv run samav embed eda deap --encoder edamame --backend colab \
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav embed verify deap --modality eda --encoder edamame

# 2. Normalize EDA embeddings (P1-S10 calm/neutral train-only fold scaling)
uv run samav norm run deap --modality eda --eda-encoder edamame
uv run samav norm verify deap --modality eda --eda-encoder edamame

# 3. Train & verify 3-modality Full-Multimodal Teacher (match EEG/PPG encoders to R1.2 Teacher!)
uv run samav teacher train deap --mode full_multimodal --trainer torch \
  --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --backend colab \
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav teacher verify deap --mode full_multimodal \
  --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame

# 4. Quantify EDA Lift via Paired Subject-Level Bootstrap CI (P1-S12 zero-edit reuse)
uv run samav eval run deap --candidate-mode full_multimodal
uv run samav eval verify deap --candidate-mode full_multimodal
```

### FR-4: SAMAV Workbench UI — Page 11 (`11_eda_integration.py`, `eda_helpers.py`)
Add `src/samav/ui/pages/11_eda_integration.py`, `src/samav/ui/eda_helpers.py`, and update `src/samav/ui/app.py` (plus minimal `"eda"` / `"full_multimodal"` option parity on Pages 8 and 9). All UI files remain $100\%$ free of `samav.cli`, `typer`, `hydra`, `omegaconf`, `boto3`, `mlflow`, `torch`, `safetensors`, `braindecode`, and `transformers`:
1. **EDA Cache, Flatline & Sensor Health Banner:** KPI cards for **EDA Embedding Gate (`PASS`/`FAIL`)**, **Windows & Baselines Cached**, **Flatline Windows (`count` & `%`)**, **Anti-Collapse (`window_median_dim_std` & `0` collapsed subjects)**, and **Normalization / Full-Multimodal Teacher / Eval Status**, backed by `lstat()` `StatToken` `@st.cache_data` invalidation across all 4 stage directories and distinguishing missing outputs (`st.info` with copyable CLI commands) from corrupt/symlinked/hash-drifted artifacts (`st.error`, never swallowed).
2. **Step & 1-Click Pipeline Runner (Sidebar, Namespaced `eda_int_*` Session Keys):**
   - Controls: `Dataset` (`deap`), `Mode` (`Synthetic` / `Real`), `Step Scope` (`End-to-End Local (Embed -> Norm -> Full-Multimodal Teacher -> Lift Eval)` or individual steps `1. Extract EDA Embeddings`, `2. Normalize EDA`, `3. Train Full-Multimodal Teacher`, `4. Run EDA Lift Eval`), `EDA Encoder` (`mock` / `edamame`), `EEG Encoder` (`mock` / `luna` / `reve`), `PPG Encoder` (`mock` / `normwear2`), `Trainer` (`mock` / `torch`), `Backend` (`local` / `colab` / `aws_spot`), `Bootstrap Replicates (B)` (default `200` in Synthetic, `2000` in Real), `Dry-run`, `Force`, and `Skip cloud` (locked `True` in Synthetic or when `SAMAV_SKIP_CLOUD=1`).
   - Safety policies: restricts in-process local EDA extraction to `eda_encoder == "mock"` (probing `("torch", "huggingface_hub", "safetensors", "scipy")` via `importlib.util.find_spec` without importing them and displaying the exact CLI/remote command for `edamame`), guards local `trainer == "torch"` via `check_local_torch_availability()`, and blocks the chained 4-step scope when `backend in {"colab", "aws_spot"}` with clear step-by-step remote/local guidance.
3. **EDA Embedding Diagnostics (Plotly):** Interactive 2D **PCA** scatter plot joined with `manifest.parquet` (`subject_id`, `arousal_bin`, `quadrant`), plus per-subject L2 norm box plot and per-dimension standard deviation histogram vs. `min_median_dim_std`.
4. **EDA Lift Scorecard (`full_multimodal_teacher` vs. `multimodal_teacher`, `eeg_only_teacher`, & `multimodal_classical`):** Loads `eval_audit.json`, `bootstrap_comparisons.parquet`, and `concordance_audit.parquet` from `data/[synthetic/]eval/<dataset>/full_multimodal/` via `load_eval_artifacts()` (`src/samav/ui/eval_helpers.py`) to render:
   - Dedicated **Marginal EDA Lift KPI Cards** ($\Delta_{\text{AUROC}} = \text{full\_multimodal} - \text{multimodal}$ and 95% CIs on `arousal`, `valence`, and `stress` across `loso`, `lso`, and `bi_disjoint`), alongside Gate 1 comparisons vs. `eeg_only_teacher` and `multimodal_classical`.
   - Interactive **Paired Bootstrap 95% CI Forest Plot** (defaulting Reference Model to `multimodal_teacher` so marginal EDA lift under $V_K$ and Fixed Final Epoch is immediately visible against the `0.0` vertical dashed reference line) and filterable comparison/concordance tables.

---

## 5. Foundational MLOps, Layer Isolation, and CI/CD Hooks

- **Disjoint DVC Stages (`dvc.yaml`, `--skip-cloud --skip-dvc` enforced by `tests/test_repo_hygiene.py`):**
  1. `embed_eda_edamame`: `uv run samav embed eda deap --encoder edamame --backend local --skip-cloud --skip-dvc` (`deps`: `configs/embeddings/_eda_base.yaml`, `configs/embeddings/eda_edamame.yaml`, `src/samav/embeddings`, `data/processed/deap/manifest.parquet`, `data/processed/deap/signals`; `outs`: `data/embeddings/deap/eda/edamame`).
  2. `normalize_deap_eda`: `uv run samav norm run deap --modality eda --eda-encoder edamame --skip-cloud --skip-dvc` (`deps`: `configs/normalization/default.yaml`, `src/samav/normalization`, `data/processed/deap/manifest.parquet`, `data/embeddings/deap/eda/edamame`, `data/splits/deap`; `outs`: `data/normalized/deap/eda/edamame`).
  3. `train_teacher_deap_full_multimodal`: `uv run samav teacher train deap --mode full_multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --backend local --skip-cloud --skip-dvc` (`deps`: `configs/teacher/full_multimodal.yaml`, `src/samav/teacher`, `data/processed/deap/manifest.parquet`, `data/splits/deap`, `data/normalized/deap/eeg/luna`, `data/normalized/deap/ppg/normwear2`, `data/embeddings/deap/ppg/normwear2`, `data/normalized/deap/eda/edamame`, `data/embeddings/deap/eda/edamame`; `outs`: `data/teacher/deap/full_multimodal`).
  4. `eval_deap_r1_3`: `uv run samav eval run deap --candidate-mode full_multimodal --skip-cloud --skip-dvc` (`deps`: `configs/eval/default.yaml`, `configs/eval/full_multimodal.yaml`, `src/samav/eval`, `data/processed/deap/manifest.parquet`, `data/splits/deap`, `data/baselines/deap`, `data/teacher/deap/full_multimodal`, `data/teacher/deap/multimodal`, `data/teacher/deap/eeg_only`; `outs`: `data/eval/deap/full_multimodal`).
- **MLflow Lineage & Parameter Budget:** Logs `flatline_window_count`, `flatline_baseline_count`, `flatline_ratio`, and `flatline_baseline_ratio` metrics in both direct MLflow runs and `RunBundle.metrics` for `embed-eda-<dataset>-<encoder>` (`samav-embeddings`), `teacher_eda_encoder` param in `teacher-<dataset>-full_multimodal-<trainer>` (`samav-teacher`), and compact `<= 64`-char `SAFE_IDENTIFIER_PATTERN` Gate 1 metrics in `samav-eval`, keeping `len(flat_samav_config) + 8 <= MAX_RUN_PARAMS` (`290 <= 384`).
- **AST & Subprocess Boundary Isolation (`tests/test_boundaries.py`):**
  - `eda_mock.py`, `eda_pipeline.py`, `base.py`, `_shards.py`, `job_spec.py`, and `verifier.py` must remain $100\%$ `torch`-, `scipy`-, `safetensors`-, and `huggingface_hub`-free (verified via static AST + subprocess `sys.modules` probes).
  - `eda_edamame.py` and `_adapter_utils.py` lazy-import `[gpu]` libraries (`torch`, `scipy`, `safetensors`, `huggingface_hub`, and `_edamame_backbone`) strictly inside functions/methods (mirroring `ppg_normwear2.py` and `_normwear2_backbone.py`), and no file in `src/samav/embeddings/` ever references `trust_remote_code`, `transformers`, `torch.load`, `torch.save`, `weights_only=False`, or `pickle`.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Extends the zero-cost synthetic CPU workflow with:
  1. `uv run samav embed eda deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc` + `samav embed verify deap --modality eda --encoder mock --synthetic --skip-dvc`
  2. Hermetic `--data-dir "${SMOKE_TMP_DIR}"` `colab` (including `--export-notebook --dry-run`) and `aws_spot` `--dry-run` checks for `samav embed eda deap --encoder edamame` and `samav teacher train deap --mode full_multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame`
  3. `uv run samav norm run deap --modality eda --eda-encoder mock --synthetic --skip-cloud --skip-dvc` + `samav norm verify`
  4. `uv run samav teacher train deap --mode full_multimodal --trainer mock --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --backend local --skip-cloud --skip-dvc` + `samav teacher verify`
  5. `uv run samav eval run deap --candidate-mode full_multimodal --synthetic --skip-cloud --skip-dvc -o eval.n_bootstrap=200` + `samav eval verify`

---

## 6. Technology Stack (Scoped to P1-S13)

| Tool / Library | Target Version | Dependency Location in `pyproject.toml` | Role in P1-S13 |
| :--- | :--- | :--- | :--- |
| **Python** | `>= 3.12, < 3.13` | Core (`requires-python`) | Locked runtime environment via `uv`. |
| **NumPy & PyArrow** | `>= 2.1` / `>= 18.0` | `[project].dependencies` (Core) | Pure-CPU `eda_mock.py`, flatline checks, and non-nullable `zstd` Parquet I/O. |
| **Pydantic & Hydra** | `>= 2.14` / `>= 1.3.8` | `[project].dependencies` (Core) | Strict v2 config/audit validation (`allow_inf_nan=False`) and locked EDA/Teacher presets. |
| **scikit-learn** | `>= 1.6, < 2.0` | `[project].dependencies` (Core) | Deterministic 2D **PCA** display helper in `src/samav/ui/eda_helpers.py` (never imported in `src/samav/eval/`). |
| **PyTorch, Safetensors & HF Hub** | `torch >= 2.15.0`, `safetensors >= 0.5`, `huggingface-hub >= 0.28` | `[project.optional-dependencies].gpu` | Audited local **UME** `EfficientNetContrastive` inference and `full_multimodal` `TeacherFusionNet` training. |
| **SciPy** | `>= 1.14, < 2.0` | `[project.optional-dependencies].gpu` (lazy) | Polyphase resampling (`128 -> 4 Hz`) and zero-phase Butterworth SOS tonic/phasic decomposition. |
| **Typer & Rich** | `>= 0.15` / `>= 14.0` | `[project].dependencies` (Core) | Extends `samav embed`, `samav norm`, and `samav teacher` CLI subcommands (`--format text\|json`). |
| **DVC & MLflow** | `>= 3.67.1` / `>= 3.18.0` | `mlops` group / Core | Versions disjoint leaf EDA/`full_multimodal`/eval directories in `dev` S3 and logs lineage. |
| **Streamlit & Plotly** | `>= 1.40` / `>= 5.24` | `ui` dependency group | Renders Page 11 (`11_eda_integration.py`) health cards, 2D PCA, and EDA Lift Scorecard. |
| **Pytest, Ruff & Mypy** | `pytest >= 8.0`, `ruff >= 0.11`, `mypy >= 2.4` | `dev` dependency group | Enforces strict typing, lint/security checks, AST boundaries, and offline synthetic CI tests. |

---

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S13 is complete when **all** criteria below pass:

- [ ] **EDA Extraction, Flatline Audit & 5-Gate Verification:** `uv run samav embed eda deap --encoder edamame` (and `--encoder mock --synthetic`) and `uv run samav embed verify deap --modality eda` pass all 5 integrity gates + `max_flatline_ratio` check with exit code `0`, zero `NaN`/`Inf`, `L2 norm > min_l2_norm_eps` even on flatline test inputs, shard-resume-invariant and read-only-verify-preserved `flatline_window_count` / `flatline_ratio` in `embedding_audit.json` (and `RunBundle.metrics`), and zero `encoder_config_hash` or schema regressions on existing `P1-S08` (`eeg`) and `P1-S09` (`ppg`) caches.
- [ ] **Zero-Leakage Normalization & R1.2 `--modality all` Compatibility:** `uv run samav norm run deap --modality eda --eda-encoder edamame` (and `mock --synthetic`) and `samav norm verify` pass all 5 normalization gates using calm/neutral train-only calibration, while `samav norm run/verify --modality all` without `--eda-encoder` preserves R1.2 `("eeg", "ppg")` behavior.
- [ ] **Full-Multimodal Teacher Training & Remote Staging Parity:** `uv run samav teacher train deap --mode full_multimodal` produces valid dual `.safetensors` checkpoints (`best_val.safetensors`, `final_epoch.safetensors`), `oof_predictions.parquet` (`model_name="full_multimodal_teacher"`), `teacher_latents.parquet`, `training_history.parquet`, and `teacher_audit.json`, passing `samav teacher verify`, registering `data/teacher/deap/full_multimodal` in `DVC_REGISTERED_TEACHER_PAIRS`, and staging/resolving both `normalized` and uncentered `embeddings` (`ppg` + `eda`) paths on Colab (`$SAMAV_COLAB_CACHE_RO`) / Colab Web `--export-notebook` / AWS Spot.
- [ ] **Zero-Edit P1-S12 Controlled-Ablation Lift Evaluation:** `uv run samav eval run deap --candidate-mode full_multimodal` and `uv run samav eval verify deap --candidate-mode full_multimodal` pass all 4 evaluation verification gates (`report.passed == True`, zero edits to `src/samav/eval/`), enforcing shared `{"eeg", "ppg"}` provenance parity and persisting `bootstrap_comparisons.parquet` (`162` rows), `concordance_audit.parquet` (`126` rows), and `eval_audit.json`.
- [ ] **Workbench UI Page 11 (& Pages 8/9 Parity):** `uv run samav ui` renders `11_eda_integration.py` with `lstat()`-cached EDA health & flatline cards, 2D PCA / L2 norm / dim-std plots, `mock`-guarded step/1-click runner, missing-vs-corrupt artifact banners, and the **EDA Lift Scorecard** forest plot.
- [ ] **DVC & MLflow Lineage:** `dvc.yaml` validates cleanly (`dvc dag`, `test_repo_hygiene.py`) across `embed_eda_edamame`, `normalize_deap_eda`, `train_teacher_deap_full_multimodal`, and `eval_deap_r1_3`, and MLflow parameter count (`SamavConfig` + 8 `RunBundle.params`) stays $\le 384$ (`290 / 384`).
- [ ] **Quality Gate & Offline CI Green:** `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`, `uv run pytest` (`test_eda_embeddings.py`, `test_full_multimodal_teacher.py`, `test_ui_eda_integration.py`, `test_boundaries.py`, `test_repo_hygiene.py`), and `.github/workflows/ci.yml` synthetic + remote `--dry-run` checks all pass with zero GPU or AWS credentials.

---

## 8. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S13 |
| :--- | :--- | :--- |
| **GSR Electrode Flatlines vs. Gate 4 `min_l2_norm_eps` & Read-Only Verify** | Division by zero produces `NaN`/`Inf`, emitting all-zero vectors fails Gate 4 (`min_l2 > 1e-6`), and read-only `verify_embeddings()` without raw `.npz` access could erase flatline counts. | Clamp waveform `std` with `zscore_eps = 1e-6` so preprocessed inputs are finite zeros while learned `BatchNorm1d`/`Linear` biases (`EdamameEncoder`) and deterministic mock bias (`MockEDAEncoder`) emit finite non-zero baseline embeddings; persist `flatline_*` in `ShardCheckpointMeta` & `EmbeddingAuditReport`, forward & validate ratio parity inside `verify_embeddings()`, and enforce `flatline_ratio <= max_flatline_ratio` (`0.50`). |
| **`(B, 1, T)` $\rightarrow$ `(B, 3, T)` Channel Expansion vs. `validate_signal_batch`** | `EdamameEncoder.preprocess()` expands 1 raw `"EDA"` channel into 3 `(mixed, phasic, tonic)` channels while `_encode_segments_in_batches()` passes `channel_names = ("EDA",)` (`len == 1`) to `encode_batch()`. | Validate raw `(B, 1, T_raw)` against `channel_names` in `preprocess()`, and validate `(B, model_in_channels=3, T >= 8)` with `len(channel_names) == 1` in `encode_batch()` (`SPEC-12`). |
| **DEAP Geneva (`s01–s22`) Resistance vs. Conductance & Synthetic Polarity** | 22/32 real DEAP subjects have inverted negative SCR drops in Ohms, whereas Twente (`s23–s32`) and synthetic DEAP (`deap_synthetic.py`) have positive upward SCR bumps. | Config-driven `eda_deap_invert_geneva_resistance: true` + `eda_deap_geneva_max_subject_idx: 22` (`SPEC-1`, `SPEC-15`) negates `s01–s22` (`-x`) on the fly strictly when `dataset == "deap"` and `not is_synthetic` without altering `P1-S03` `.npz` SHA-256 digests. |
| **Unsafe Weight Loading or Dependency Bloat (`ume-eda`, `pickle`, `trust_remote_code`)** | Arbitrary code execution or dragging `matplotlib`/`tqdm`/`pandas` into `[gpu]` worker builds. | Audited local pure-PyTorch `_edamame_backbone.py` + `expected_edamame_encoder_keys()` + `safetensors.torch.load_file` pinned to 40-char SHA `6ee5a174525487ef8824b35d250f93bd923c74b2`, backed by AST bans in `tests/test_boundaries.py`. |
| **Missing Raw `window_embeddings.parquet` or Partial Colab RO Cache on `full_multimodal` Runs** | Because both `ppg` and `eda` disable centering (`centered_artifacts_emitted=False`), staging only `normalized` omits `window_embeddings.parquet` and an `any(...)` sentinel fails when `ppg` and `eda` span local + `$SAMAV_COLAB_CACHE_RO` trees. | `teacher/job_spec.py` registers `full_multimodal` in `DVC_REGISTERED_TEACHER_PAIRS` and stages **both** `normalized` and `embeddings` for `eda`, while `teacher/data_loader.py` requires `all(...)` uncentered modalities in `_has_embeddings_sentinel()` plus per-modality RO fallback (`SPEC-14`). |
| **Uncontrolled Ablation Mismatch (`luna` vs. `reve` R1.2 Teacher)** | Comparing `full_multimodal` trained with `luna` against a `multimodal` Teacher trained with `reve` confounds EDA lift. | `P1-S12` `_validate_controlled_ablation_parity()` hard-enforces identical `trainer` and shared `{"eeg", "ppg"}` `modality_provenance` hashes before computing bootstrap CIs (`SPEC-2`). |
| **SciPy / Torch Leakage Into Core CPU Env or UI** | Breaks headless CI or freezes Streamlit UI threads. | Lazy-import `torch`/`scipy`/`safetensors`/`huggingface_hub`/`_edamame_backbone` strictly inside `eda_edamame.py` and `_adapter_utils.py`, restrict in-process UI extraction to `mock`, and enforce via AST + subprocess `sys.modules` probes. |

---

## 9. Glossary

| Acronym / Term | Definition |
| :--- | :--- |
| **AMP** | Automatic Mixed Precision (hardware-agnostic `bfloat16`/`float16` execution via `resolve_amp_dtype()`). |
| **AST** | Abstract Syntax Tree (used in `test_boundaries.py` to enforce import and security isolation). |
| **AUROC** | Area Under the Receiver Operating Characteristic Curve. |
| **CI** | Confidence Interval (statistical) or Continuous Integration (GitHub Actions). |
| **CLI** | Command-Line Interface (`samav` via Typer + Rich). |
| **DEAP** | Database for Emotion Analysis using Physiological Signals (32-subject paired EEG + PPG + EDA dataset). |
| **DVC** | Data Version Control (tracks large datasets and model artifacts in S3). |
| **EDA** | Electrodermal Activity (skin conductance / galvanic skin response). |
| **EDAMAME** | *EDA Multi-dataset Archive for Model training and Evaluation* (USI Lugano wearable EDA pretraining archive; used in SAMAV as the config/CLI alias for the **UME** EDA foundation encoder). |
| **EEG** | Electroencephalography (scalp brainwave signals). |
| **GSR** | Galvanic Skin Response (DEAP raw channel 36 / canonical channel `"EDA"` at index 32). |
| **HF** | HuggingFace Hub (`PCC-Lab-USI/UME-eda-foundation-model`). |
| **LOSO** | Leave-One-Subject-Out (cross-validation protocol testing unseen subjects). |
| **LSO** | Leave-Stimulus-Out (cross-validation protocol testing unseen video stimuli). |
| **$L_T$** | Multimodal Teacher latent representation ($D_L = 128$). |
| **MBConv1D** | 1D Mobile Inverted Bottleneck Convolution with Squeeze-and-Excitation used in **UME**. |
| **MLflow** | Open-source experiment tracking and model registry platform. |
| **OOF** | Out-of-Fold (pooled test-fold predictions across cross-validation splits). |
| **PCA** | Principal Component Analysis (2D visual diagnostic in the SAMAV Workbench). |
| **PPG** | Photoplethysmography (optical blood volume pulse / cardiac signal). |
| **S3** | Amazon Simple Storage Service. |
| **SAMAV** | Emotion Regulation Support Agent project. |
| **SCL / SCR** | Skin Conductance Level (slow tonic $< 0.05\text{ Hz}$ component) / Skin Conductance Response (fast phasic $> 0.05\text{ Hz}$ sweat peaks). |
| **SHA-256** | Secure Hash Algorithm 256-bit (cryptographic provenance and cache validation). |
| **SOS** | Second-Order Sections (numerically stable cascaded biquad representation for Butterworth IIR filters). |
| **UI** | User Interface (the Streamlit + Plotly SAMAV Workbench). |
| **UME** | USI Lugano's 1D `EfficientNetContrastive` foundation model for wearable EDA trained on the **EDAMAME** archive (`PCC-Lab-USI/UME-eda-foundation-model`). |
| **$V_K$** | Validation-selected checkpoint (`best_val.safetensors` chosen strictly on `role == "val"`). |
