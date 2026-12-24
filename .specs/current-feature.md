---
title: "SAMAV Feature Spec P1-S09: Frozen PPG Foundation Embedding Caching"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S09"
version: "0.2"
status: "Ready for Implementation"
date: 2026-12-23
tags:
  - SAMAV
  - phase-1
  - R1-2
  - feature-spec
  - P1-S09
  - PPG
  - foundation-model
  - NormWear-2
  - MLOps
  - streamlit
aliases:
  - P1-S09 Spec
  - SAMAV P1-S09 PPG Embedding Cache
---

# Feature Spec P1-S09: Frozen PPG Foundation Embedding Caching

> [!abstract] Feature Summary
> This specification defines **P1-S09 (v0.2)**, the third story of **SAMAV Release R1.2**. It generalizes the modular embedding engine built in **P1-S08 (v0.2)** across signal modalities (`modality: "eeg" | "ppg"`) while preserving 100% backward compatibility with all live `P1-S08` public contracts, extracting and caching frozen **PPG** (Photoplethysmography / Blood Volume Pulse) foundation model embeddings (**NormWear-2** default via `mosaic-laboratory/normwear2`, $D=768$, plus a pure-NumPy deterministic **Mock** encoder, $D=64$, for offline CPU CI) once for all $5{,}120$ **DEAP** trial windows and all $1{,}280$ pre-trial resting baselines ($32$ subjects $\times$ $40$ trials), as well as isolated synthetic fixtures (`--synthetic`). It reuses **P1-S07**'s hybrid **Colab Pro** / **AWS Spot** / **Local** compute layer, loads SHA-pinned `model.safetensors` weights into an audited local pure-PyTorch **NormWear-2** encoder backbone with zero `transformers` dependency and zero `trust_remote_code`, versions outputs in **DVC**/**MLflow**, and adds **Page 7 (`07_ppg_embeddings.py`)** to the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S09` |
| **Version** | `0.2` (Spec-reviewed: aligned with live `mosaic-laboratory/normwear2` `safetensors` architecture, `EmbeddingsConfig` / `base.py` modality contracts, `sosfiltfilt` short-segment guards, `samav embed` CLI parity, and CI `--dry-run` flags) |
| **Phase / Release** | Phase 1 / R1.2 (Frozen Foundation Multimodal Teacher — DEAP) |
| **Dependencies** | `P1-S03` (DEAP Canonical `.npz` & `manifest.parquet`), `P1-S07` (Hybrid GPU Compute Layer), `P1-S08` (Embedding Engine & Verifier) |
| **Unblocks** | `P1-S10` (Per-Subject Baseline Normalization), `P1-S11` (Multimodal Teacher Training), `P1-S14` (MAHNOB-HCI Cardiac Cache), `Phase 2` (Wearable Student Profile 1) |

---

## 1. Solution Validation & Design Decisions

Before detailing the implementation, five architectural decisions were validated against SAMAV's *"start simple, modular, minimal coupling"* principles, live `P1-S08` code, and upstream `mosaic-laboratory/normwear2` contracts:

1. **Generalize `P1-S08` Core Engine by `modality` — Zero Pipeline Duplication & Zero Breaking Changes:**
   * *Why:* Duplicating `eeg_pipeline.py`, `job_spec.py`, and `verifier.py` for PPG (and later EDA in `P1-S13`) creates maintenance drift across `.embed.lock` concurrency, dual-shard checkpointing, `EmbeddingAuditReport`, and `RunBundle` sync, while renaming live `P1-S08` functions in place would break existing tests and Page 6.
   * *Decision:* Parameterize the shared pipeline runner, remote `ComputeJobSpec` builder, and 5-gate verifier in `src/samav/embeddings/` by `EmbeddingsConfig.modality` (`"eeg" | "ppg"`), keeping live `P1-S08` entry points (`EegEmbeddingRequest`, `run_eeg_embedding_pipeline`, `verify_eeg_embeddings`, `evaluate_eeg_embeddings`, `build_remote_eeg_job_spec`) intact as thin delegates. Add only the PPG encoder adapters (`_normwear2_backbone.py`, `ppg_normwear2.py`, `ppg_mock.py`), thin PPG entry points (`ppg_pipeline.py`), and locked Hydra configs (`configs/embeddings/_ppg_base.yaml`, `ppg_normwear2.yaml`, `ppg_mock.yaml`).
2. **Audited Local Pure-PyTorch `NormWear-2` Encoder Backbone + SHA-Pinned `safetensors` (Zero `trust_remote_code`):**
   * *Why:* Upstream `mosaic-laboratory/normwear2` (Apache-2.0, public/ungated, commit `3d1281c9994140056edfbbdedab57f2e6493dfaa`) integrates with HuggingFace `transformers` via `auto_map` (`trust_remote_code=True`), which executes remote Python code and is strictly forbidden by `FR-1.3` and `tests/test_boundaries.py`. At the same time, its underlying encoder architecture is pure PyTorch (`Conv1d` patch embedding, `tAPE` positional encoding, and 12 `EncoderLayer` blocks with `RMSNorm`, causal `scaled_dot_product_attention`, `SwiGLU_Mlp`, and cross-variate `cls_fusion` blocks) with weights serialized in `model.safetensors` at root state-dict keys (`patch_embed.*`, `pos_embed.*`, `encoder_blocks.0..11.*`).
   * *Decision:* Implement an audited, Apache-2.0-attributed pure-PyTorch encoder-only module (`src/samav/embeddings/_normwear2_backbone.py`) parameterized strictly from `EmbeddingsConfig` (zero `transformers` dependency, zero dynamic Python downloads, zero `trust_remote_code=True`, zero `weights_only=False`). Download only `model.safetensors` at the pinned 40-char commit SHA via `huggingface_hub.hf_hub_download` and load weights via `safetensors.torch.load_file` while rejecting any missing or unexpected encoder keys (ignoring only MAE `decoder_*` and `mask_token` pretraining tensors).
3. **Dynamic Cardiac Channel Selection (`channel_modalities == "ppg"`):**
   * *Why:* Hard-coding DEAP's raw channel index `38` (or canonical index `33`) breaks when onboarding **MAHNOB-HCI** (`P1-S14`, chest ECG) or **WESAD** (`Phase 4`, wrist PPG), and instantiating raw `DeapAdapter` fails on remote GPU workers where only `processed/<dataset>/` is staged.
   * *Decision:* Select channels dynamically from canonical `signals/<subject_id>.npz` archives where `channel_modalities == embeddings_cfg.modality` (`1` channel named `"PPG"` @ `128 Hz` on DEAP), validate against `expected_channels` (`1` for DEAP PPG), and assert finite waveforms before preprocessing.
4. **Cache Both $30\text{ s}$ Trial Windows AND $3\text{ s}$ Pre-Trial Baselines with Segment-Local Cardiac Preprocessing:**
   * *Why:* Caching `baseline_embeddings.parquet` alongside `window_embeddings.parquet` keeps the dual-table Parquet schema $100\%$ identical to `P1-S08`, enables peripheral resting-baseline ablations alongside fold-local calibration normalization in `P1-S10` without extra GPU passes, and reuses `verifier.py` unchanged. Cardiac waveforms also require DC drift and high-frequency noise removal without cross-window leakage or short-segment IIR filter crashes on $3\text{ s}$ (`192`-sample @ `64 Hz`) baselines.
   * *Decision:* Apply strictly segment-local preprocessing inside `NormWear2Encoder.preprocess()`: deterministic polyphase resampling (`128 Hz -> 64 Hz` via `scipy.signal.resample_poly`), optional zero-phase Butterworth cardiac bandpass filtering (`0.5–8.0 Hz`, `order=2` via `scipy.signal.butter(..., output="sos")` + `sosfiltfilt` with an explicit short-segment `padlen` guard), segment-local z-score normalization (`zscore_eps = 1e-6`), right-padding to `patch_size=16`, and valid-patch temporal `mean` pooling into $D=768$ (`float32`).
5. **Torch/SciPy-Lazy Boundary Isolation & Strict `--synthetic` Separation:**
   * *Why:* GitHub Actions CPU CI runs without `--extra gpu`, `tests/test_boundaries.py` forbids top-level `torch`, `huggingface_hub`, `safetensors`, and `scipy` imports in torch-free modules, and synthetic CI runs must never collide with real DEAP embeddings.
   * *Decision:* Keep `base.py`, `ppg_mock.py` ($D=64$, pure NumPy), `ppg_pipeline.py`, `job_spec.py`, and `verifier.py` 100% free of `torch`, `scipy`, `safetensors`, and `huggingface_hub`; lazy-import `[gpu]` libraries strictly inside `_normwear2_backbone.py`, `ppg_normwear2.py`, and `_adapter_utils.py` functions; and isolate `--synthetic` outputs under `data/synthetic/embeddings/<dataset>/ppg/<encoder>/`.

---

## 2. Objective and Scope

### 2.1 Objective
Turn canonical **DEAP** **PPG** waveforms into compact, verified, versioned foundation embeddings once—powering both the **Phase 1** Multimodal Teacher ($L_T$) and the **Phase 2** Wearable Student ($L_S$, Profile 1) with a single CLI command or UI click across **Colab Pro**, **AWS Spot**, or **Local** execution.

### 2.2 In Scope (P1-S09)
* **Configuration Schema & Hydra Configs (`src/samav/config/schema.py`, `configs/embeddings/`):**
  * Expand `EncoderName` to `Literal["luna", "reve", "normwear2", "mock"]` and `EmbeddingsConfig.modality` to `Literal["eeg", "ppg"] = "eeg"`, enforcing valid `(modality, encoder_name)` pairs (`eeg -> {luna, reve, mock}`, `ppg -> {normwear2, mock}`).
  * Add modality-general channel count validation (`expected_channels: int | None`, preserving `expected_eeg_channels` compatibility for `P1-S08` configs/tests), optional cardiac Butterworth bandpass fields (`bandpass_low_hz: float | None = None`, `bandpass_high_hz: float | None = None`, `bandpass_order: int = 2`) with strict Nyquist validation (`0 < bandpass_low_hz < bandpass_high_hz < 0.5 * target_sample_rate_hz`), and `normwear2` architecture parameters (`model_num_heads`, `model_mlp_ratio`, `model_fuse_freq`, `model_max_in_length`, `model_trainable_pe`, `model_token_level_fuse`, `model_use_causal`, `model_use_cls`) with zero hardcoded hyperparameters in Python code.
  * Locked Hydra configs: `configs/embeddings/_ppg_base.yaml`, `configs/embeddings/ppg_normwear2.yaml` (`mosaic-laboratory/normwear2`, SHA `3d1281c9994140056edfbbdedab57f2e6493dfaa`, `model.safetensors`, `64 Hz`, `patch_size: 16`, `0.5–8.0 Hz` order-2 bandpass, `D=768`), and `configs/embeddings/ppg_mock.yaml` ($D=64$, `128 Hz`, no bandpass, pure NumPy).
* **Shared Modality Engine & PPG Adapters (`src/samav/embeddings/`):**
  * `base.py`: Update `EncoderMetadata.modality` and `EmbeddingAuditReport.modality` to `Literal["eeg", "ppg"]`, include bandpass and `normwear2` architecture fields in `compute_encoder_config_hash()`, and add `PPGEncoder` (matching the NumPy-boundary protocol) + `create_ppg_encoder()`.
  * `_normwear2_backbone.py` & `ppg_normwear2.py`: Audited pure-PyTorch **NormWear-2** encoder backbone and frozen adapter (`model.eval()`, `requires_grad_(False)`, `torch.inference_mode()`, `resolve_amp_dtype()`, segment-local resampling + SOS bandpass + z-score + patch padding/valid-patch masking + temporal `mean` pooling).
  * `ppg_mock.py`: Pure-NumPy deterministic zero-weight PPG mock encoder (`encoder_name="mock"`, $D=64$) requiring zero `torch`, `scipy`, or network access.
  * `ppg_pipeline.py`, `eeg_pipeline.py`, `job_spec.py`, `verifier.py`: Shared modality-parameterized subject-idempotent extraction, `.embed.lock` locking, dual atomic shards (`shards/<sid>_{windows,baselines}.parquet` + `<sid>.meta.json`), 5-gate verification, remote `ComputeJobSpec` builder (`DVC_REGISTERED_MODALITY_ENCODERS` including `("ppg", "normwear2")`), MLflow tracking, and `RunBundle` emission while preserving all `P1-S08` public symbols.
* **Unified CLI Extension (`src/samav/cli/embed.py`):**
  * Add `uv run samav embed ppg <dataset>` with full option parity to `samav embed eeg` (`--encoder normwear2|mock`, `--backend local|colab|aws_spot`, `--gpu`, `--export-notebook` + rclone/Drive flags, `--synthetic`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--strict-full`, `--emit-bundle`, `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, path overrides, and `-o/--override`).
  * Update `uv run samav embed verify <dataset> --modality eeg|ppg [--encoder ...]` to honor `--modality` dynamically with modality-appropriate default encoder (`luna` for `eeg`, `normwear2` for `ppg`).
* **SAMAV Workbench UI — Page 7 (`src/samav/ui/pages/07_ppg_embeddings.py`, `src/samav/ui/ppg_embeddings_helpers.py`, `src/samav/ui/app.py`):**
  * Cache health & provenance cards, 1-click extraction/dry-run trigger (Colab / AWS Spot / Local with in-process execution restricted to `mock`), per-subject L2 norm & per-dimension std diagnostics, and `@st.cache_data`-backed interactive 2D **PCA** scatter plot joined with `manifest.parquet` and colored by `subject_id`, `arousal_bin`, or `quadrant`.
* **DVC, MLflow, Boundary Tests & Offline CI:**
  * Add `embed_ppg_normwear2` stage to `dvc.yaml` (`outs: [data/embeddings/deap/ppg/normwear2]`), log extraction telemetry + `embedding_audit.json` to `dev` **MLflow** (`samav-embeddings`), extend `tests/test_boundaries.py`, update `.github/workflows/ci.yml`, and add comprehensive offline test suites (`tests/test_ppg_embeddings.py`, `tests/test_ui_ppg_embeddings.py`).

### 2.3 Out of Scope (Deferred to Later Stories)
* Frozen **EDA** (**EDAMAME**) embedding caching (`P1-S13`).
* Per-subject resting-state centroid subtraction and fold-local peripheral calibration normalization (`P1-S10`).
* Fine-tuning **NormWear-2** weights (encoder remains strictly frozen in R1.2).
* **MAHNOB-HCI** cardiac (ECG $\leftrightarrow$ PPG) embedding caching (`P1-S14`) and **WESAD** wrist motion gating (`Phase 4 / R4.1`).

---

## 3. Modular Architecture and Repository Additions

### 3.1 High-Level Data Flow

```text
  data/processed/<dataset>/  (or data/synthetic/processed/<dataset>/ or $SAMAV_COLAB_CACHE_RO)
    ├── manifest.parquet     (window_id, subject_id, trial_idx, window_idx, arousal_bin, quadrant,
    │                         signal_path, start_sample, end_sample, baseline_end_sample, sample_rate_hz)
    └── signals/s01.npz ..   (slice channel_modalities == "ppg" -> 1 ch "PPG" @ 128 Hz)
                        |
                        v  (Hydra: configs/embeddings/ppg_{normwear2,mock}.yaml)
        src/samav/embeddings/  (Shared Modality Pipeline + PPG Adapters)
           ├── Runs via P1-S07 ComputeBackend (colab | aws_spot | local)
           ├── Uses resolve_amp_dtype() (bf16 on L4/A100/L40S | fp16 on T4 | fp32 on CPU)
           └── Idempotent dual per-subject shards (shards/<sid>_{windows,baselines}.parquet)
                        |
                        v
        data/[synthetic/]embeddings/<dataset>/ppg/<encoder_name>/
           ├── window_embeddings.parquet     (N_win x [window_id, subject_id, trial_idx, window_idx, emb_0..D-1])
           ├── baseline_embeddings.parquet   (N_base x [subject_id, trial_idx, emb_0..D-1])
           └── embedding_audit.json          (EmbeddingAuditReport — Pydantic v2, modality="ppg")
                        |
            +-----------+-----------+
            v                       v
  CLI: samav embed verify     UI: 07_ppg_embeddings.py
       --modality ppg
            |
            v
  DVC (dev S3: Parquet cache) + MLflow (dev: metrics/params + embedding_audit.json) via P1-S07 sync
```

### 3.2 Files Added or Updated in `samav/`

```text
samav/
├── configs/
│   └── embeddings/
│       ├── _ppg_base.yaml                   # Shared PPG modality defaults, bandpass & security bounds
│       ├── ppg_normwear2.yaml               # Locked mosaic-laboratory/normwear2 SHA, 64 Hz, D=768, arch
│       └── ppg_mock.yaml                    # Deterministic 64-d pure-NumPy CPU mock encoder for CI/dev
├── dvc.yaml                                 # Updated: adds `embed_ppg_normwear2` stage
├── .github/workflows/ci.yml                 # Updated: adds offline synthetic PPG + remote dry-run checks
├── src/
│   └── samav/
│       ├── config/
│       │   └── schema.py                    # Updated: modality="eeg"|"ppg", normwear2, bandpass & channel invariants
│       ├── cli/
│       │   └── embed.py                     # Updated: adds `samav embed ppg` & modality-aware `samav embed verify`
│       ├── embeddings/
│       │   ├── base.py                      # Updated: modality="eeg"|"ppg", PPGEncoder, hash & factory
│       │   ├── _adapter_utils.py            # Updated: adds segment-local SOS bandpass helper with padlen guard
│       │   ├── _normwear2_backbone.py       # Audited Apache-2.0 pure-PyTorch NormWear-2 encoder backbone
│       │   ├── ppg_normwear2.py             # Frozen NormWear-2 PPG adapter (lazy torch/safetensors/scipy)
│       │   ├── ppg_mock.py                  # Pure-NumPy deterministic zero-weight PPG mock encoder
│       │   ├── eeg_pipeline.py              # Generalized internally by modality while preserving P1-S08 API
│       │   ├── ppg_pipeline.py              # Typed PPG pipeline request & runner delegating to shared engine
│       │   ├── job_spec.py                  # Updated: generalized remote ComputeJobSpec builder for eeg & ppg
│       │   └── verifier.py                  # Updated: verifies modality="eeg"|"ppg" & preserves P1-S08 aliases
│       └── ui/
│           ├── app.py                       # Updated: adds Page 7 navigation callout
│           ├── ppg_embeddings_helpers.py    # Pure helpers for Page 7 (arousal_bin join, PCA, CLI formatting)
│           └── pages/
│               └── 07_ppg_embeddings.py     # Page 7: PPG Embedding Cache & PCA Inspector
└── tests/
    ├── test_boundaries.py                   # Updated: enforces torch/scipy-free isolation for PPG modules
    ├── test_ppg_embeddings.py               # Offline mock, bandpass, synthetic safetensors backbone, CLI & DVC tests
    └── test_ui_ppg_embeddings.py            # Offline tests for Page 7 helpers, arousal_bin PCA & session policy
```

---

## 4. Functional Requirements

### FR-1: Frozen `PPGEncoder` Contract, Architecture & Segment-Local Cardiac Preprocessing
1. **Canonical `.npz` Modality Selection & Input Bounds:**
   * Read `signals` (`float32[N_trials, N_channels, N_samples]`), `channel_names`, `channel_modalities`, and `sample_rate_hz` directly from each canonical `signals/<subject_id>.npz` archive while rejecting symlinks, path traversal outside `processed_dir`, or files exceeding `max_npz_bytes` (`200 MiB`).
   * Select strictly those channel indices where `channel_modalities == "ppg"` (for DEAP: `1` channel named `"PPG"` @ `128 Hz`). Raise `EmbeddingError` immediately if zero `"ppg"` channels exist, if channel count disagrees with configured `expected_channels` (`1`), or if selected waveforms contain any `NaN` or `Inf` values.
2. **Segment-Local Cardiac Preprocessing (Zero Cross-Window Leakage):**
   * All preprocessing inside `PPGEncoder.preprocess(ppg_signals, sample_rate_hz, channel_names)` MUST operate strictly within each individual segment (`30 s` window `[start_sample:end_sample]` or `3 s` pre-trial baseline `[0:baseline_end_sample]`):
     * **Polyphase Resampling:** When `target_sample_rate_hz != sample_rate_hz`, resample deterministically via `scipy.signal.resample_poly` with reduced `gcd` integer factors (`128 Hz -> 64 Hz` for **NormWear-2**, producing $1{,}920$ samples per $30\text{ s}$ window and $192$ samples per $3\text{ s}$ baseline; `128 Hz -> 128 Hz` no-op for **Mock**).
     * **Optional Zero-Phase Cardiac Bandpass (`NormWear-2`):** When `bandpass_low_hz` and `bandpass_high_hz` are configured (`0.5–8.0 Hz`, `bandpass_order: 2` in `ppg_normwear2.yaml`; `null` in `ppg_mock.yaml`), design a Butterworth bandpass filter in second-order sections (`scipy.signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=target_sample_rate_hz, output="sos")`) and apply `scipy.signal.sosfiltfilt` along the time axis in `float64` before casting back to `float32`.
       * **Short-Segment `padlen` Guard:** Compute SciPy's default pad length `default_padlen = 3 * (2 * n_sections + 1)`. If a segment has `n_samples < 4`, skip IIR filtering; if `4 <= n_samples <= default_padlen`, clamp `padlen = n_samples - 2` so short segments never raise `ValueError` and never emit `NaN`/`Inf`. (At `64 Hz`, a `3 s` DEAP baseline has `192` samples $> 15$, so full default zero-phase padding applies.)
     * **Segment-Local Z-Score Normalization:** When `channel_norm == "zscore"`, normalize each channel strictly within each segment as `(x - mean_t) / max(std_t, zscore_eps)` (`zscore_eps = 1e-6`) so flatline or clipped finger-PPG segments never produce `NaN`/`Inf`.
     * **Patch Alignment & Valid-Patch Temporal Mean Pooling:** Right-pad `T` with `0.0` to an exact multiple of `patch_size` (`16` for **NormWear-2**: $1{,}920 \rightarrow 120$ valid patches; $192 \rightarrow 12$ valid patches; `32` for **Mock**). Enforce `valid_patches <= model_max_in_length` (`256` patches $= 4{,}096$ samples @ `64 Hz`, raising `EmbeddingError` if exceeded), slice encoder patch tokens strictly to `[:, :, :valid_patches, :]` before `mean` pooling across patches, and flatten `(B, n_channels, model_embed_dim)` into `(B, embedding_dim)` (`1 * 768 = 768`, `float32`). Because `NormWear-2`'s `variate_encoder` uses causal self-attention (`use_casual=True`), right-padded trailing tokens never influence earlier valid patch representations even on non-divisible segment lengths.
3. **Locked `mosaic-laboratory/normwear2` Backbone & Supply-Chain Safety:**
   * Pin `repo_id: mosaic-laboratory/normwear2` (Apache-2.0, `requires_hf_token: false`), `checkpoint_revision: "3d1281c9994140056edfbbdedab57f2e6493dfaa"`, and `checkpoint_filename: model.safetensors` in `configs/embeddings/ppg_normwear2.yaml`.
   * Mirror the exact upstream encoder architecture in `src/samav/embeddings/_normwear2_backbone.py` driven by config (`patch_size=16`, `model_embed_dim=768`, `model_depth=12`, `model_num_heads=12`, `model_mlp_ratio=4.0`, `model_fuse_freq=2` with cross-channel `cls_fusion` on layer indices `i % fuse_freq == 0` plus the terminal layer where upstream `curr_layer == depth` satisfies `depth % fuse_freq == 0`, i.e., blocks `(0, 2, 4, 6, 8, 10, 11)`, `model_max_in_length=256`, `model_trainable_pe=True`, `model_token_level_fuse=True`, `model_use_causal=True`, `model_use_cls=False`).
   * Load `model.safetensors` via `load_safetensors_backbone()` ignoring only pretraining decoder/mask keys (`decoder_blocks.*`, `decoder_embed.*`, `decoder_out.*`, `decoder_pos_embed.*`, `mask_token`) while raising `EmbeddingError` on any missing or unexpected encoder key.
   * Lazy-import `torch`, `safetensors`, `huggingface_hub`, and `scipy` strictly inside adapter/helper calls; enforce `model.eval()`, `param.requires_grad_(False)`, `torch.inference_mode()`, and `resolve_amp_dtype()` (`bfloat16` on L4/A100/L40S, `float16` on T4, `float32` on CPU); strictly forbid `trust_remote_code=True` and `weights_only=False`.

### FR-2: Dual Output Cache Schema, Atomic Checkpointing & Provenance
Reuse the exact schema, locking, and atomic dual-shard protocol from `P1-S08` under `data/[synthetic/]embeddings/<dataset>/ppg/<encoder_name>/`:

| Output File | Rows (Full DEAP / $N_s$-Subj Synthetic) | Key Columns (Exact Types & Sort Order) | Embedding Columns |
| :--- | :--- | :--- | :--- |
| **`window_embeddings.parquet`** | $5{,}120$ / $160 \times N_s$ | `window_id` (`int64`, PK, asc), `subject_id` (`string`), `trial_idx` (`int64`), `window_idx` (`int64`) | `emb_0` .. `emb_{D-1}` (`float32`, $D=768$ `normwear2`, $D=64$ `mock`) |
| **`baseline_embeddings.parquet`** | $1{,}280$ / $40 \times N_s$ | `subject_id` (`string`, asc), `trial_idx` (`int64`, asc) — deduplicated 1 row per unique `(subject_id, trial_idx)` | `emb_0` .. `emb_{D-1}` (`float32`, $D=768$ `normwear2`, $D=64$ `mock`) |

* Acquire `.embed.lock` via `pipeline_lock`, validate `SAFE_IDENTIFIER_PATTERN` on `subject_id`, atomically write `shards/<subject_id>_windows.parquet`, `shards/<subject_id>_baselines.parquet`, and `shards/<subject_id>.meta.json` (`zstd` Parquet compression, sibling `.tmp` + `os.replace()`), and skip any subject whose dual shards and `.meta.json` match `dataset`, `encoder_name`, `encoder_config_hash` (including `modality`, bandpass, and `normwear2` architecture fields), `manifest_sha256`, `embedding_dim`, and expected key sets unless `--force` is set.
* Stage merged Parquet tables to `.staging_window_embeddings.parquet` and `.staging_baseline_embeddings.parquet`, run all five FR-3 verification gates before promoting via `os.replace()`, and atomically write `embedding_audit.json` with `modality="ppg"`.

### FR-3: Shared Five-Gate Verifier (`verifier.py`)
Generalize `verifier.py` (`verify_embeddings` / `evaluate_embeddings`, keeping `verify_eeg_embeddings` / `evaluate_eeg_embeddings` aliases) to validate `modality="ppg"` under bounded, non-symlink reads (`max_parquet_bytes`, `max_manifest_bytes`, `max_audit_json_bytes`):
1. **Row, Key, Schema & Provenance Completeness:** Exact Arrow schemas (`int64` keys, `string` `subject_id`, non-null `float32` `emb_0..emb_{D-1}`), $100\%$ ascending `window_id` and `(subject_id, trial_idx, window_idx)` alignment with `manifest.parquet`, $100\%$ deduplicated ascending `(subject_id, trial_idx)` baseline alignment, full DEAP row-count enforcement ($32$ subjects, $5{,}120$ windows, $1{,}280$ baselines) when `not is_synthetic or strict_full`, and exact match between persisted `embedding_audit.json` provenance (`modality`, `encoder_name`, `repo_id`, `checkpoint_revision`, `embedding_dim`, `target_sample_rate_hz`, `pooling_mode`, `encoder_config_hash`, `manifest_sha256`, `window_ids_sha256`) and live config/manifest.
2. **Numerical Hygiene:** `window_nan_inf_count == 0` and `baseline_nan_inf_count == 0`.
3. **Anti-Collapse Gate:** Both `window_median_dim_std > min_median_dim_std` (`1e-4`) and `baseline_median_dim_std > min_median_dim_std` (`1e-4`), plus `constant_subject_count == 0` (`max(dim_std) > subject_collapse_std_eps` = `1e-6` across both windows and baselines for every subject).
4. **Norm Sanity:** Finite L2 norms $> \text{min\_l2\_norm\_eps}$ (`1e-6`) across all windows and baselines, plus per-subject `SubjectNormSummary` diagnostics (`window_l2_norm_mean`, `baseline_l2_norm_mean`, `baseline_window_centroid_cosine`, `baseline_window_norm_ratio`).
5. **Hardware & Speed Telemetry:** Records `backend`, `hardware_telemetry` (`HardwareTelemetry`), `total_subjects == computed_subjects + skipped_subjects`, `elapsed_sec > 0`, and `windows_per_sec >= 0`.

### FR-4: Unified Intuitive CLI & Remote `ComputeBackend` Delegation (`samav embed ...`)
1. **`uv run samav embed ppg <dataset> [--encoder normwear2|mock] [--backend local|colab|aws_spot] [--gpu GPU] [--export-notebook ...] [--synthetic] [--force] [--dry-run] [--skip-cloud] [--skip-dvc] [--strict-full] [--emit-bundle] [--bundle-dvc-target PATH] [--reported-backend ...] [--reported-profile ...] [--data-dir PATH] [--processed-dir PATH] [--embeddings-dir PATH] [--config-dir PATH] [-o/--override KEY=VAL]`**
   * **`--backend local`:** Loads `dataset=<dataset>` and `embeddings=ppg_<encoder>`, runs `--dry-run` pre-flight validation (checking symlink safety and `manifest.parquet` existence without writing files) or executes `run_ppg_embedding_pipeline()` in-process, logs to `dev` MLflow unless `skip_cloud`, and prints a **Rich** audit table.
   * **`--backend colab` or `aws_spot`:** Rejects `--synthetic` fast (guiding to `--backend local --synthetic` to prevent idle GPU provisioning), resolves `colab_gpu` (requiring `compute.gdrive_cache_dir` and setting `mount_gdrive_ro=True` for `$SAMAV_COLAB_CACHE_RO` auto-discovery) or `spot_gpu`/`heavy_gpu` (setting `dvc_pull_targets=("data/processed/<dataset>",)`), builds a shard-free `ComputeJobSpec` (`job_name="embed-ppg-<dataset>-<encoder>"`, inner command `uv run --frozen --extra gpu samav embed ppg <dataset> --encoder <encoder> --backend local --skip-cloud --skip-dvc --emit-bundle ...`), supports `--export-notebook` on Colab Web, downloads only `window_embeddings.parquet`, `baseline_embeddings.parquet`, and `embedding_audit.json`, and replays `RunBundle` (`embedding_audit.json` artifact $\ll 50\text{ MiB}$ + `dvc_targets=("data/embeddings/<dataset>/ppg/normwear2",)` when `encoder == "normwear2"` and `not skip_dvc`) after GPU teardown.
2. **`uv run samav embed verify <dataset> [--modality eeg|ppg] [--encoder ...] [--synthetic] [--strict-full] [--skip-dvc] [--data-dir PATH] [--processed-dir PATH] [--embeddings-dir PATH] [--config-dir PATH] [--format text|json]`**
   * Defaults `--modality` to `"eeg"` (preserving existing `P1-S08` CLI invocations) and resolves the default `--encoder` dynamically when omitted (`"luna"` for `eeg`, `"normwear2"` for `ppg`). Rejects invalid `(modality, encoder)` combinations cleanly with exit code `1`, runs the 5-gate verifier, outputs a **Rich** table or JSON, and exits `0` (pass) or `1` (fail).

### FR-5: SAMAV Workbench UI — Page 7 (`07_ppg_embeddings.py`)
Add `src/samav/ui/pages/07_ppg_embeddings.py`, `src/samav/ui/ppg_embeddings_helpers.py`, and update `src/samav/ui/app.py` (strictly thin UI presentation; all extraction/verification logic lives in `src/samav/embeddings/`):
1. **Cache Health & Provenance Cards:** Status metrics for Overall Gate (`PASS`/`FAIL`), Windows Cached, Baselines Cached, Numerical Hygiene (`0 NaN/Inf`), Anti-Collapse Gate (`window_median_dim_std` & `0` collapsed subjects), Encoder/Revision SHA, Device/AMP telemetry, and DVC/MLflow sync status, plus an actionable empty-state message with reproducible CLI command when cache files are absent.
2. **1-Click Extraction Trigger (Sidebar, Namespaced `ppg_embed_*` Session Keys):** Select dataset (`deap`), mode (`Synthetic` / `Real`), encoder (`normwear2` / `mock`), compute backend (`colab` / `aws_spot` / `local`), `Dry-run` toggle (default `True` for remote backends, `False` for `local`), `Force recompute`, and `Skip cloud`. Mirrors Page 6 safety policy: allows in-process UI local extraction only for `mock` (guiding users to the CLI or remote backends for `normwear2` and probing `("torch", "huggingface_hub", "safetensors", "scipy")` via `importlib.util.find_spec` without importing them).
3. **Embedding Norm & Variance Diagnostics (Plotly):** Per-subject L2 norm box plot (highlighting flat or motion-corrupted finger-PPG recordings) and per-dimension standard deviation histogram vs. `min_median_dim_std`.
4. **Interactive 2D PCA Sanity Plot (Plotly):** `@st.cache_data`-cached (invalidated via `lstat()` tokens on `window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json`, and `manifest.parquet`) deterministic `PCA(n_components=2, random_state=cfg.seed)` scatter plot joined on `window_id` with `manifest.parquet` (`subject_id`, `arousal_bin`, `quadrant`), with a radio toggle to color points by `subject_id`, `arousal_bin` (formatted clearly for low `0` vs. high `1` autonomic arousal), or `quadrant` (`HAHV`, `HALV`, `LAHV`, `LALV`).

---

## 5. Foundational MLOps, Layer Isolation, and CI/CD Hooks

* **DVC Stage (`dvc.yaml`):** Adds `embed_ppg_normwear2` matching existing `embed_eeg_*` stages and `read_dvc_declared_outputs()`:
  * `cmd`: `uv run samav embed ppg deap --encoder normwear2 --backend local --skip-cloud --skip-dvc`
  * `deps`: `configs/embeddings/_ppg_base.yaml`, `configs/embeddings/ppg_normwear2.yaml`, `src/samav/embeddings`, `data/processed/deap/manifest.parquet`, `data/processed/deap/signals`
  * `outs`: `data/embeddings/deap/ppg/normwear2`
* **MLflow Lineage & `MAX_RUN_PARAMS` Guard:** Logs run name `embed-ppg-<dataset>-<encoder>`, tags (`modality="ppg"`, `encoder_name`, `dataset`, `synthetic`, `backend`), summary params (`emb_encoder`, `emb_dim`, `emb_target_sr_hz`, `emb_pooling`, `emb_bandpass_hz`, `emb_manifest_sha256` — verified within `MAX_RUN_PARAMS = 256` alongside flattened `SamavConfig`), throughput/norm/collapse scalar metrics, and `embedding_audit.json` to `dev` **MLflow** (`samav-embeddings`).
* **AST & Subprocess Boundary Tests (`tests/test_boundaries.py`):**
  * All `src/samav/embeddings/*.py` files remain forbidden from referencing `trust_remote_code` or `weights_only=False` and forbidden from importing `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`, `samav.splits`, `samav.audit`, or `samav.baselines`.
  * Extends static AST and subprocess runtime probes to verify importing `samav.embeddings.ppg_mock`, `samav.embeddings.ppg_pipeline`, `samav.embeddings.job_spec`, `samav.embeddings.verifier`, and `samav.cli.main` never loads `torch`, `braindecode`, `huggingface_hub`, `safetensors`, `scipy`, `mlflow`, `boto3`, `streamlit`, or `plotly`.
* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds fast, zero-cost PR checks after synthetic DEAP canonicalization:
  1. `uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc`
  2. `uv run samav embed verify deap --modality ppg --encoder mock --synthetic --skip-dvc`
  3. `uv run samav embed ppg deap --encoder normwear2 --backend colab --dry-run --data-dir "${SMOKE_TMP_DIR}" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache`
  4. `uv run samav embed ppg deap --encoder normwear2 --backend aws_spot --dry-run --data-dir "${SMOKE_TMP_DIR}"`
  5. Unit suites `tests/test_ppg_embeddings.py` and `tests/test_ui_ppg_embeddings.py`.

---

## 6. Technology Stack (Scoped to P1-S09)

| Tool / Library | Target Version | Dependency Location in `pyproject.toml` | Role in P1-S09 |
| :--- | :--- | :--- | :--- |
| **PyTorch** | `>= 2.15.0, < 3.0` | `[project.optional-dependencies].gpu` | Audited local **NormWear-2** backbone inference with `torch.inference_mode()` + `resolve_amp_dtype()`. |
| **HuggingFace Hub & Safetensors** | `huggingface-hub >= 0.28, < 3.0` / `safetensors >= 0.5, < 1.0` | `[project.optional-dependencies].gpu` | Downloads SHA-pinned `model.safetensors` weights safely with zero remote code or pickle execution. |
| **SciPy** | `>= 1.14, < 2.0` | `[project.optional-dependencies].gpu` (lazily imported) | Deterministic polyphase resampling (`resample_poly`) and zero-phase Butterworth SOS bandpass (`sosfiltfilt`). |
| **NumPy, Pandas, PyArrow** | `numpy >= 2.1`, `pandas >= 2.2`, `pyarrow >= 18.0` | `[project].dependencies` (Core) | Canonical `.npz` reading, pure-NumPy `ppg_mock`, atomic `zstd` shards, and `float32` Parquet caches. |
| **scikit-learn** | `>= 1.6, < 2.0` | `[project].dependencies` (Core) | Deterministic 2D **PCA** projection for `07_ppg_embeddings.py`. |
| **Pydantic & Hydra** | `>= 2.14, < 3.0` / `>= 1.3.8, < 1.4` | `[project].dependencies` (Core) | Validates `EmbeddingsConfig` (40-char SHAs, Nyquist bandpass bounds, modality pairs) and `EmbeddingAuditReport`. |
| **Typer & Rich** | `>= 0.15, < 1.0` / `>= 14.0, < 16.0` | `[project].dependencies` (Core) | Extends `samav embed` CLI with `ppg` and modality-aware `verify`. |
| **DVC & MLflow** | `>= 3.67.1, < 4.0` / `>= 3.18.0, < 4.0` | `mlops` group / Core | Versions cached PPG embeddings in `dev` S3 and logs extraction telemetry + `embedding_audit.json`. |
| **Streamlit & Plotly** | `>= 1.40, < 2.0` / `>= 5.24, < 8.0` | `ui` dependency group | Renders `07_ppg_embeddings.py` health cards, L2 norm diagnostics, and `arousal_bin`-colored 2D PCA plot. |

---

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S09 is complete when **all** nine criteria below pass:

- [ ] **Offline Torch/SciPy-Free Mock Pipeline & Verifier Pass:** `uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc` and `uv run samav embed verify deap --modality ppg --encoder mock --synthetic --skip-dvc` exit with code `0` without `torch` installed, while all existing `P1-S08` EEG tests and commands continue passing unchanged.
- [ ] **Audited Zero-`trust_remote_code` `NormWear-2` Backbone Verified Offline:** Unit tests using synthetic `safetensors` checkpoints (`pytest.importorskip("torch")`) verify `_normwear2_backbone.py` and `NormWear2Encoder` load valid encoder state dicts, reject missing/unexpected encoder keys, enforce causal valid-patch masking across non-divisible segment lengths, and emit finite `float32` `(B, D)` vectors.
- [ ] **Remote Compute Dry-Run & Live Frozen PPG Extraction Verified:** `--backend colab --dry-run -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache` and `--backend aws_spot --dry-run` render valid shard-free `ComputeJobSpec` plans offline; running live extraction on `mosaic-laboratory/normwear2` (`3d1281c9994140056edfbbdedab57f2e6493dfaa`) caches all $5{,}120$ trial windows and $1{,}280$ pre-trial baselines ($D=768$), auto-stops the GPU, and passes `samav embed verify deap --modality ppg --encoder normwear2 --strict-full`.
- [ ] **Dual-Shard Subject-Level Idempotency & Config-Hash Invalidation Proven:** Re-running `samav embed ppg` skips completed subject shards (`skipped_subjects == total_subjects`), and changing `bandpass_low_hz`, `bandpass_high_hz`, `target_sample_rate_hz`, or `--force` invalidates stale shards and recomputes cleanly.
- [ ] **Uniform Schema with P1-S08 Verified:** `window_embeddings.parquet` and `baseline_embeddings.parquet` match the exact key columns, ascending sort order, non-null `float32` dtypes, and `EmbeddingAuditReport` contract (`modality="ppg"`) expected by `P1-S10` and `P1-S11`.
- [ ] **Segment-Local Cardiac Preprocessing & Edge Cases Verified:** Unit tests confirm `128 Hz -> 64 Hz` polyphase resampling, `0.5–8.0 Hz` zero-phase SOS bandpass filtering (including short-segment `padlen` clamping on `< 16`-sample inputs), and `zscore_eps`-guarded normalization operate strictly per segment with zero cross-window leakage and zero `NaN`/`Inf` on flatline inputs.
- [ ] **DVC & MLflow Synced Safely:** `uv run dvc dag` validates `embed_ppg_normwear2` (`data/embeddings/deap/ppg/normwear2`), flattened config + bundle params remain $\le 256$ (`MAX_RUN_PARAMS`), and `RunBundle` logs only `embedding_audit.json` + scalar metrics/params to `dev` **MLflow**.
- [ ] **Workbench Page 7 Verified:** `uv run samav ui` renders `07_ppg_embeddings.py` with namespaced `ppg_embed_*` state, health cards, L2 norm & variance charts, and `@st.cache_data`-backed 2D **PCA** colored by `subject_id`, `arousal_bin`, and `quadrant`, covered by `tests/test_ui_ppg_embeddings.py`.
- [ ] **Quality Gates & CI Green:** `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`, `uv run pytest` (including `test_boundaries.py`), and GitHub Actions CI pass offline with zero cloud credentials, HuggingFace network calls, or GPU spend.

---

## 8. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S09 |
| :--- | :--- | :--- |
| **Upstream `AutoModel` Requiring `trust_remote_code=True`** | `transformers.AutoModel` executes remote Python files from HuggingFace and adds an unapproved heavy dependency. | Vendor an audited, Apache-2.0-attributed pure-PyTorch encoder backbone (`_normwear2_backbone.py`) and load only SHA-pinned `model.safetensors` via `safetensors.torch.load_file`; enforce `"trust_remote_code" not in text` in `test_boundaries.py`. |
| **Short-Segment Bandpass Edge Failure or Nyquist Misconfiguration** | IIR `sosfiltfilt` raises `ValueError` when `n_samples <= padlen` or unstable SOS coefficients if `bandpass_high_hz >= Nyquist`. | Validate `0 < bandpass_low_hz < bandpass_high_hz < 0.5 * target_sample_rate_hz` in `EmbeddingsConfig`, use low-order (`order=2`) SOS filtering, clamp `padlen` on ultra-short segments (`< 16` samples), and assert finite outputs. |
| **Noisy or Flat Finger-PPG Recordings** | Flatline optical contact produces division-by-zero `NaN` during z-score normalization. | Enforce `max(std_t, zscore_eps)` (`1e-6`) in segment-local normalization and surface per-subject L2 norms in `07_ppg_embeddings.py`. |
| **Breaking Live `P1-S08` Callers During Engine Generalization** | Changing `EmbeddingsConfig`, `base.py`, `eeg_pipeline.py`, or `samav embed verify` signatures carelessly could break Page 6 or EEG CI tests. | Keep defaults backward-compatible (`modality="eeg"`), preserve all `P1-S08` function/class entry points as thin delegates, and namespace Page 7 Streamlit session keys under `ppg_embed_*`. |
| **Torch/SciPy Eager Import Breaking Lean CPU CI** | Top-level `import torch` or `import scipy` in shared modules breaks `test_boundaries.py` and CPU CI without `--extra gpu`. | Keep `base.py`, `ppg_mock.py`, `ppg_pipeline.py`, `job_spec.py`, and `verifier.py` 100% free of `torch`/`scipy`/`safetensors`/`huggingface_hub`, enforced via AST and subprocess probes in `tests/test_boundaries.py`. |

---

## 9. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition |
| :--- | :--- |
| **AMP** | **Automatic Mixed Precision** — running GPU inference in `bfloat16`/`float16` for speed and lower memory usage. |
| **AST** | **Abstract Syntax Tree** — static code analysis used in `tests/test_boundaries.py` to enforce layer import isolation. |
| **AWS** | **Amazon Web Services** — cloud platform hosting SAMAV's encrypted S3 storage, MLflow, and Spot GPUs. |
| **BVP** | **Blood Volume Pulse** — optical pulse waveform recorded by a PPG sensor. |
| **CI** | **Continuous Integration** — automated linting and testing run on every pull request in GitHub Actions. |
| **CLI** | **Command-Line Interface** — terminal commands (`samav embed ...`) used to run and verify embedding extraction. |
| **DC** | **Direct Current** — low-frequency baseline offset removed by cardiac bandpass filtering. |
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset ($32$ subjects, $40$ trials). |
| **DVC** | **Data Version Control** — tool that versions cached embedding Parquet files in S3 outside Git. |
| **ECG** | **Electrocardiography** — electrical heart rhythm recording (used in `MAHNOB-HCI` in `P1-S14`). |
| **EDA** | **Electrodermal Activity** — skin conductance signal (cached in `P1-S13`). |
| **EEG** | **Electroencephalography** — 32-channel scalp brainwave recordings (cached in `P1-S08`). |
| **FM** | **Foundation Model** — large pre-trained neural network (e.g., NormWear-2) used as a frozen feature extractor. |
| **FR** | **Functional Requirement** — specific capability or behavior a feature story must deliver. |
| **GPU** | **Graphics Processing Unit** — hardware accelerator (Colab L4/T4/A100 or AWS `g6.xlarge`) used for fast FM inference. |
| **IIR / SOS** | **Infinite Impulse Response / Second-Order Sections** — numerically stable digital filter format used by `scipy.signal.sosfiltfilt`. |
| **JSON** | **JavaScript Object Notation** — structured text format used for `embedding_audit.json` and `run_bundle.json`. |
| **MAE** | **Masked Autoencoder** — self-supervised pre-training architecture used by NormWear-2 (`encoder_blocks` + pre-training `decoder_*`). |
| **MAHNOB-HCI** | **Multimodal Database for Affect Recognition** — SAMAV's secondary paired dataset (`P1-S14`). |
| **MLOps** | **Machine Learning Operations** — automated practices for data lineage, experiment tracking, and validation gates. |
| **NaN / Inf** | **Not a Number / Infinity** — invalid floating-point values blocked by `verifier.py`. |
| **NormWear-2** | Pre-trained wearable physiological foundation model (`mosaic-laboratory/normwear2`, $D=768$) used as SAMAV's frozen **PPG** encoder. |
| **PCA** | **Principal Component Analysis** — linear dimensionality reduction used to visualize embeddings in 2D in the Workbench UI. |
| **PK** | **Primary Key** — unique row identifier (`window_id`) linking embeddings back to `manifest.parquet`. |
| **PPG** | **Photoplethysmography** — optical light sensor measuring blood volume pulse. |
| **PR** | **Pull Request** — proposed code change verified by CI before merging. |
| **RO** | **Read-Only** — access mode used for the Google Drive dataset cache (`SAMAV_COLAB_CACHE_RO`) on Colab Pro. |
| **S3** | **Simple Storage Service** — AWS object storage hosting DVC caches and MLflow artifacts. |
| **Safetensors** | Zero-copy, pickle-free tensor serialization format preventing arbitrary code execution when loading pre-trained weights. |
| **SAMAV** | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system. |
| **SHA** | **Secure Hash Algorithm** — cryptographic commit/file hash pinning Git code, manifests, and HuggingFace model revisions. |
| **tAPE** | **Time Absolute Position Encoding** — sinusoidal + trainable patch positional encoding used inside NormWear-2. |
| **UI** | **User Interface** — browser-based SAMAV Workbench built with Streamlit and Plotly. |
| **WESAD** | **Wearable Stress and Affect Detection** — public wearable dataset used in Phase 4 calibration. |
| **YAML** | **YAML Ain't Markup Language** — human-readable configuration format used by Hydra and DVC. |
