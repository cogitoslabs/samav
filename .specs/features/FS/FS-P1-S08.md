---
title: "SAMAV Feature Spec P1-S08: Frozen EEG Foundation Embedding Caching"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S08"
version: "0.2"
status: "Ready for Implementation"
date: 2026-12-22
tags:
  - SAMAV
  - phase-1
  - R1-2
  - feature-spec
  - P1-S08
  - EEG
  - foundation-model
  - LUNA
  - REVE
  - MLOps
  - streamlit
aliases:
  - P1-S08 Spec
  - SAMAV P1-S08 EEG Embedding Cache
---

# Feature Spec P1-S08: Frozen EEG Foundation Embedding Caching

> [!abstract] Feature Summary
> This specification defines **P1-S08 (v0.2)**, the second story of **SAMAV Release R1.2**. It extracts and caches frozen **EEG** foundation model embeddings (**LUNA** default via `PulpBio/LUNA`, **REVE** swappable via `brain-bzh/reve-base`, plus deterministic CPU **Mock** for offline CI) once for all $5{,}120$ **DEAP** trial windows and all $1{,}280$ pre-trial resting baselines ($32$ subjects $\times$ $40$ trials), as well as isolated synthetic fixtures (`--synthetic`). It runs seamlessly across **Colab Pro** (default dev GPU), **AWS Spot**, or **Local** via **P1-S07**, checkpoints idempotently per subject across both window and baseline shards, enforces zero-`trust_remote_code` `safetensors` weight loading via **Braindecode**, versions outputs in **DVC**/**MLflow**, and adds **Page 6 (`06_eeg_embeddings.py`)** to the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S08` |
| **Version** | `0.2` (Spec-reviewed: aligned with live `P1-S03`/`P1-S07` contracts, `safetensors`/Braindecode loader, `--synthetic` isolation, and remote bundle limits) |
| **Phase / Release** | Phase 1 / R1.2 (Frozen Foundation Multimodal Teacher — DEAP) |
| **Dependencies** | `P1-S03` (DEAP Canonical `.npz` & `manifest.parquet`), `P1-S07` (Hybrid GPU Compute Layer) |
| **Unblocks** | `P1-S10` (Baseline Centroid Subtraction), `P1-S11` (Multimodal Teacher Training), `P1-S14` (MAHNOB-HCI EEG Cache) |

---

## 1. Solution Validation & Design Decisions

Before detailing the implementation, five architectural decisions were validated against SAMAV's *"start simple, modular, zero-manual-steps"* principles and live repository contracts:

1. **Thin, Torch-Lazy `EEGEncoder` Adapter Protocol (`luna` | `reve` | `mock`):**
   * *Why:* Hard-coding one foundation model's preprocessing or checkpoint loader makes comparing **LUNA** vs. **REVE** messy, and eagerly importing `torch` at module import time breaks SAMAV's lean CPU CI (`uv sync --frozen --group ui --group biosignal`, where `[gpu]` is optional).
   * *Decision:* Define a minimal NumPy-boundary `EEGEncoder` protocol (`src/samav/embeddings/base.py`) with `metadata() -> EncoderMetadata`, `load_weights() -> None`, `preprocess(eeg_signals: NDArray[np.float32], sample_rate_hz: int, channel_names: tuple[str, ...]) -> NDArray[np.float32]`, and `encode_batch(preprocessed_batch: NDArray[np.float32], channel_names: tuple[str, ...]) -> NDArray[np.float32]`. Ship `LunaEncoder` (default, $D=256$), `ReveEncoder` (plug-in, $D=512$), and a pure-NumPy deterministic zero-weight `MockEEGEncoder` (`--encoder mock`, $D=64$) that requires zero `torch` or network access for instant offline CPU/CI verification.
2. **Safe Weight Loading via `braindecode` + `safetensors` (Zero `trust_remote_code`):**
   * *Why:* `PulpBio/LUNA` distributes `LUNA_base.safetensors` weights for the LUNA architecture rather than a native `transformers.AutoModel` config, while loading `brain-bzh/reve-base` via `transformers.AutoModel(..., trust_remote_code=True)` would execute remote Python code from HuggingFace Hub.
   * *Decision:* Add `braindecode`, `huggingface-hub`, `safetensors`, and `scipy` strictly to `[project.optional-dependencies].gpu` in `pyproject.toml`. Load pinned 40-char commit SHA revisions using `braindecode.models.LUNA` and `braindecode.models.REVE` backed by `safetensors` (`trust_remote_code=True` and `torch.load(..., weights_only=False)` are strictly forbidden).
3. **Cache Both Trial Windows AND Pre-Trial Baselines in One Pass:**
   * *Why:* **P1-S10** requires pooling each subject's $40$ unlabeled $3\text{ s}$ pre-trial EEG snippets ($120\text{ s}$ total) to compute their resting-state latent centroid ($\bar{z}^{\text{baseline}}_s$) and subtracting it from $30\text{ s}$ window embeddings ($z^{\text{window}}_{s,w}$). Extracting only the $30\text{ s}$ windows now would force a second GPU pass later, and disparate preprocessing or dimensions between windows and baselines would invalidate subtraction.
   * *Decision:* Extract and cache two aligned `float32` Parquet tables in a single GPU pass per subject using identical segment-local preprocessing and temporal mean pooling into dimension $D$:
     * `window_embeddings.parquet` ($5{,}120$ rows on full DEAP; $160 \times N_{\text{subj}}$ on synthetic, keyed by `window_id`).
     * `baseline_embeddings.parquet` ($1{,}280$ rows $= 32 \times 40$ on full DEAP; $40 \times N_{\text{subj}}$ on synthetic, keyed by `(subject_id, trial_idx)`).
4. **Dual Subject-Level Idempotent Checkpointing (`shards/<subject_id>_windows.parquet` & `shards/<subject_id>_baselines.parquet`):**
   * *Why:* Long local runs or Spot/Colab jobs can be interrupted mid-extraction, and checkpointing only window shards would lose baseline progress on resume.
   * *Decision:* Process one subject `.npz` archive at a time, atomically write `<subject_id>_windows.parquet`, `<subject_id>_baselines.parquet`, and `<subject_id>.meta.json` (stamping `config_hash` and `manifest_sha256`) under `shards/`, and skip any subject whose dual shards + metadata match the active `config_hash` and `manifest_sha256` unless `--force` is passed. Deterministically merge all subject shards into the final Parquet tables once complete, and exclude intermediate `shards/` from remote download tarballs so remote bundles remain compact.
5. **Zero-Leakage, Split-Agnostic Extraction & Strict Synthetic Isolation:**
   * *Why:* Frozen foundation encoders are pre-trained and must never fit on DEAP labels, cross-window statistics, or cross-subject statistics; similarly, synthetic CI runs must never collide with real DEAP embeddings.
   * *Decision:* Keep **P1-S08** 100% split-agnostic (segment-local preprocessing only; all subject-level centering and fold-local scaling happen downstream in **P1-S10** and **P1-S11**), and mirror `P1-S03`–`P1-S06` by isolating `--synthetic` outputs under `data/synthetic/embeddings/<dataset>/eeg/<encoder>/` vs. real outputs under `data/embeddings/<dataset>/eeg/<encoder>/`.

---

## 2. Objective and Scope

### 2.1 Objective
Turn canonical multi-channel **DEAP** **EEG** waveforms into compact, verified, versioned foundation embeddings once—cutting downstream Teacher training and ablation compute by $\sim 300\times$ with a single CLI command or UI click across **Colab Pro**, **AWS Spot**, or **Local** execution.

### 2.2 In Scope (P1-S08)
* **Configuration & Domain Error Extensions (`src/samav/config/schema.py`, `src/samav/errors.py`, `configs/embeddings/`):**
  * `EmbeddingError(SamavError)` in `src/samav/errors.py`.
  * `EmbeddingsConfig` in `src/samav/config/schema.py` (composed into `SamavConfig` via `embeddings: eeg_luna` default in `configs/config.yaml`) enforcing strict bounds, distinct `embeddings_subdir` vs. `synthetic_embeddings_subdir`, and 40-char lowercase hex HuggingFace `revision` SHAs (`^[0-9a-f]{40}$`) for non-mock encoders.
  * Locked Hydra encoder configs (`configs/embeddings/eeg_luna.yaml`, `eeg_reve.yaml`, `eeg_mock.yaml`) with zero hardcoded model hyperparameters in Python code.
* **Modular Embedding Engine (`src/samav/embeddings/`):**
  * `base.py`: Torch-free `EEGEncoder` protocol + strict **Pydantic v2** schemas (`EncoderMetadata`, `ShardCheckpointMeta`, `EmbeddingAuditReport`, `EmbeddingVerificationResult`).
  * `eeg_luna.py`: Frozen **LUNA** (`PulpBio/LUNA`, `LUNA_base.safetensors`, $D=256$) adapter via `braindecode.models.LUNA(..., return_features=True)`, polyphase resampling to `256 Hz`, 10–20 channel validation, segment-local z-score normalization, patch padding/masking, temporal `mean` pooling, and `resolve_amp_dtype()` from `P1-S07`.
  * `eeg_reve.py`: Frozen **REVE** (`brain-bzh/reve-base` + `brain-bzh/reve-positions`, $D=512$, gated via `HF_TOKEN`) adapter via `braindecode.models.REVE(..., return_features=True)`, polyphase resampling to `200 Hz`, 3D coordinate lookup, and temporal/spatial `mean` pooling.
  * `eeg_mock.py`: Pure-NumPy deterministic CPU encoder (`encoder=mock`, $D=64$) requiring zero `torch`, HuggingFace downloads, or GPU hardware.
  * `eeg_pipeline.py`: `.embed.lock`-guarded, subject-idempotent extraction reading canonical `.npz` + `manifest.parquet` (supporting `SAMAV_COLAB_CACHE_RO` read-only cache resolution on Colab), extracting `[start_sample:end_sample]` windows and deduplicated `[0:baseline_end_sample]` pre-trial baselines, and atomically writing `window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json`, and `RunBundle` (`run_bundle.json`).
  * `verifier.py`: Read-only integrity, provenance, key-alignment, and representation-collapse gate.
* **Unified CLI Extension (`samav embed ...`):** Intuitive `samav embed eeg <dataset>` and `samav embed verify <dataset>` commands supporting `--encoder`, `--backend colab|aws_spot|local`, `--synthetic`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--strict-full`, and `--format text|json`.
* **SAMAV Workbench UI — Page 6 (`06_eeg_embeddings.py` & `src/samav/ui/app.py`):** Cache health/collapse verification cards, 1-click extraction & dry-run trigger (Colab / AWS Spot / Local), L2 norm & per-dimension variance diagnostics, and `@st.cache_data`-backed interactive 2D **PCA** projection colored by `subject_id` or `quadrant`.
* **DVC, MLflow, Layer Boundary & Offline CI:** Tracks `data/embeddings/deap/eeg/luna` in `dvc.yaml`, logs extraction telemetry + `embedding_audit.json` to `dev` **MLflow**, extends `tests/test_boundaries.py` AST/runtime import isolation rules, and runs offline CI tests (`test_eeg_embeddings.py`, `test_eeg_verifier.py`, `test_ui_eeg_embeddings.py`) on the 4-subject synthetic DEAP fixture with `--encoder mock`.

### 2.3 Out of Scope (Deferred to Later Stories)
* Frozen **PPG** (**NormWear-2**) and **EDA** (**EDAMAME**) embedding caching (`P1-S09`, `P1-S13`).
* Per-subject resting-state centroid subtraction (`P1-S10`).
* Fine-tuning EEG foundation model weights (encoders remain strictly frozen in R1.2).
* **MAHNOB-HCI** EEG embedding extraction (`P1-S14` — reuses `src/samav/embeddings/` with dataset config overrides and zero pipeline code changes).

---

## 3. Modular Architecture and Repository Additions

### 3.1 High-Level Data Flow

```text
  data/processed/<dataset>/  (or data/synthetic/processed/<dataset>/ or $SAMAV_COLAB_CACHE_RO)
    ├── manifest.parquet     (window_id, subject_id, trial_idx, window_idx,
    │                         signal_path, start_sample, end_sample, baseline_end_sample, sample_rate_hz)
    └── signals/s01.npz ..   (signals[T, C, N], channel_names, channel_modalities, sample_rate_hz)
                        |
                        v  (Hydra: configs/embeddings/eeg_{luna,reve,mock}.yaml)
        src/samav/embeddings/eeg_pipeline.py
           ├── Runs via P1-S07 ComputeBackend (colab | aws_spot | local)
           ├── Uses resolve_amp_dtype() (bf16 on L4/A100/L40S | fp16 on T4 | fp32 on CPU)
           └── Idempotent dual per-subject shards (shards/<sid>_{windows,baselines}.parquet)
                        |
                        v
        data/[synthetic/]embeddings/<dataset>/eeg/<encoder_name>/
           ├── window_embeddings.parquet     (N_win x [window_id, subject_id, trial_idx, window_idx, emb_0..D-1])
           ├── baseline_embeddings.parquet   (N_base x [subject_id, trial_idx, emb_0..D-1])
           └── embedding_audit.json          (EmbeddingAuditReport — Pydantic v2 Validated)
                        |
            +-----------+-----------+
            v                       v
  CLI: samav embed verify     UI: 06_eeg_embeddings.py
            |
            v
  DVC (dev S3: Parquet cache) + MLflow (dev: metrics/params + embedding_audit.json) via P1-S07 sync
```

### 3.2 Files Added or Updated in `samav/`

```text
samav/
├── configs/
│   ├── config.yaml                        # Updated: adds `- embeddings: eeg_luna` to defaults
│   └── embeddings/
│       ├── eeg_luna.yaml                  # Locked PulpBio/LUNA 40-char SHA, 256 Hz, D=256, bounds
│       ├── eeg_reve.yaml                  # Locked brain-bzh/reve-base + reve-positions SHAs, 200 Hz, D=512
│       └── eeg_mock.yaml                  # Deterministic 64-d pure-NumPy CPU mock encoder for CI/dev
├── pyproject.toml                         # Updated: adds braindecode, huggingface-hub, safetensors, scipy to [gpu]
├── dvc.yaml                               # Updated: adds `embed_eeg` stage outputting data/embeddings/deap/eeg/luna
├── .github/workflows/ci.yml               # Updated: adds offline synthetic `samav embed eeg/verify` smoke step
├── src/
│   └── samav/
│       ├── errors.py                      # Updated: adds EmbeddingError(SamavError)
│       ├── config/
│       │   └── schema.py                  # Updated: adds EmbeddingsConfig & SamavConfig.embeddings
│       ├── cli/
│       │   └── main.py                    # Updated: registers `samav embed eeg` & `samav embed verify`
│       ├── embeddings/
│       │   ├── __init__.py
│       │   ├── base.py                    # Torch-free EEGEncoder protocol + Pydantic v2 schemas
│       │   ├── eeg_luna.py                # Frozen LUNA encoder adapter (lazy torch/braindecode import)
│       │   ├── eeg_reve.py                # Frozen REVE encoder adapter (lazy torch/braindecode + HF_TOKEN check)
│       │   ├── eeg_mock.py                # Pure-NumPy deterministic zero-weight mock encoder
│       │   ├── eeg_pipeline.py            # Subject-idempotent extraction, locking, atomic merge & RunBundle
│       │   └── verifier.py                # Integrity, provenance, alignment & anti-collapse verification gate
│       └── ui/
│           ├── app.py                     # Updated: adds Page 6 navigation callout
│           └── pages/
│               └── 06_eeg_embeddings.py   # Page 6: EEG Embedding Cache & PCA Inspector
└── tests/
    ├── test_boundaries.py                 # Updated: enforces samav.embeddings AST & subprocess torch-lazy isolation
    ├── test_eeg_embeddings.py             # Tests mock extraction, dual-shard idempotent resume, remoteComputeJobSpec
    ├── test_eeg_verifier.py               # Proves verifier catches NaNs, missing keys, hash drift & collapse
    └── test_ui_eeg_embeddings.py          # Offline tests for Page 6 health cards, PCA helpers & empty states
```

---

## 4. Functional Requirements

### FR-1: Frozen `EEGEncoder` Contract, Channel Selection & Segment-Local Preprocessing
1. **Canonical `.npz` Modality Selection (No Raw-Data Coupling):**
   * Read `signals` (`float32[N_trials, N_channels, N_samples]`), `channel_names`, `channel_modalities`, `sample_rate_hz`, and `baseline_end_sample` directly from each canonical `signals/<subject_id>.npz` archive produced by `P1-S03` (never instantiating raw `DeapAdapter(raw_dir=...)`, which is unavailable on remote Colab/Spot workers where only `processed/<dataset>/` is staged).
   * Select strictly those channel indices where `channel_modalities == "eeg"` (for DEAP: channels `0..31`, matching the 32-channel international 10–20 montage `Fp1..O2`), assert non-empty EEG channel count matching `EmbeddingsConfig.expected_eeg_channels` (when set) and finite input waveforms (`NaN`/`Inf` in `.npz` raises `EmbeddingError` immediately).
   * Pass the ordered EEG `channel_names: tuple[str, ...]` into `EEGEncoder.preprocess()` and `EEGEncoder.encode_batch()` so **LUNA** and **REVE** resolve 3D electrode coordinates dynamically for any canonical dataset (ready for **MAHNOB-HCI** in `P1-S14`).
2. **Segment-Local Preprocessing & Variable-Length Window/Baseline Handling:**
   * All preprocessing in `EEGEncoder.preprocess()` MUST operate strictly within each individual segment (`30 s` window or `3 s` baseline) with zero cross-window, cross-trial, or cross-subject statistics:
     * **Resampling:** When `target_sample_rate_hz != sample_rate_hz`, apply deterministic polyphase resampling (`scipy.signal.resample_poly` with reduced integer `up`/`down` factors; `128 Hz -> 256 Hz` for **LUNA**, `128 Hz -> 200 Hz` for **REVE**, `128 Hz -> 128 Hz` no-op for **Mock**).
     * **Channel-Wise Normalization:** When `channel_norm == "zscore"`, normalize each channel within the segment as `(x - mean_t) / max(std_t, zscore_eps)` (`zscore_eps = 1e-6` from config) so flatline or low-amplitude segments never emit `NaN`/`Inf`.
     * **Patch Alignment / Sub-Window Pooling:** Both $30\text{ s}$ trial windows (`[start_sample:end_sample]`) and $3\text{ s}$ pre-trial baselines (`[0:baseline_end_sample]`, derived dynamically from `manifest.parquet` rather than hardcoded `384`) MUST map to the exact same output dimensionality $D$ (`256` for `luna` Base, `512` for `reve` Base, `64` for `mock`) via configured temporal `pooling_mode` (`"mean"`). When a resampled segment length is not an exact multiple of the model's `patch_size` (e.g., $3\text{ s}$ @ $256\text{ Hz} = 768$ samples with LUNA `patch_size=40`), right-pad deterministically to the next patch boundary (or use `braindecode`'s `on_non_divisible="pad"`) and pool across valid temporal patches (or configured `subwindow_sec` chunks) so baseline and window vectors lie in the identical feature space for `P1-S10` subtraction.
3. **Frozen Inference, Mixed Precision & Security Rules:**
   * Lazy-load `torch` and `braindecode` strictly inside `eeg_luna.py` and `eeg_reve.py` (`base.py`, `eeg_mock.py`, `eeg_pipeline.py`, and `verifier.py` must import and run with `encoder=mock` when `torch` is uninstalled).
   * Enforce `model.eval()`, `param.requires_grad_(False)`, and `torch.inference_mode()` across all batches; never compute gradients.
   * Use `resolve_amp_dtype()` from `src/samav/compute/runtime.py` (`bfloat16` on compute capability $\ge 8.0$ such as L4/A100/L40S, `float16` on T4, `float32` on CPU) under `torch.autocast`, and cast final pooled embeddings to contiguous `np.float32` before saving.
   * **Supply-Chain & Token Guardrails:** Never pass `trust_remote_code=True` or `weights_only=False`. Pin HuggingFace `revision` (and `positions_revision` for `reve`) to 40-char commit SHAs in `configs/embeddings/eeg_*.yaml`. When `requires_hf_token: true` (`reve`), check `os.environ.get("HF_TOKEN")` pre-flight (raising an actionable `EmbeddingError` explaining HuggingFace gated access acceptance + `HF_TOKEN` export if unset), forward `HF_TOKEN` strictly via in-memory subprocess environment / runtime env passthrough, and NEVER write `HF_TOKEN` to disk configs, SkyPilot YAML files, logs, `run_bundle.json`, or MLflow params/tags.

### FR-2: Dual Output Cache Schema, Atomic Checkpointing & Provenance
1. **Parquet Schemas (`window_embeddings.parquet` & `baseline_embeddings.parquet`):**
   Store compact, flat Parquet tables sorted deterministically in ascending key order:

   | Output File | Rows (Full DEAP / $N_s$-Subj Synthetic) | Key Columns (Exact Types & Sort Order) | Embedding Columns |
   | :--- | :--- | :--- | :--- |
   | **`window_embeddings.parquet`** | $5{,}120$ / $160 \times N_s$ | `window_id` (`int64`, PK, asc), `subject_id` (`string`), `trial_idx` (`int64`), `window_idx` (`int64`) | `emb_0` .. `emb_{D-1}` (`float32`) |
   | **`baseline_embeddings.parquet`** | $1{,}280$ / $40 \times N_s$ | `subject_id` (`string`, asc), `trial_idx` (`int64`, asc) — deduplicated 1 row per unique `(subject_id, trial_idx)` | `emb_0` .. `emb_{D-1}` (`float32`) |

2. **Concurrency Lock & Dual Per-Subject Atomic Shards:**
   * Acquire `.embed.lock` inside the target output directory via `pipeline_lock` (`src/samav/utils/locking.py`) using `lock_timeout_seconds` and `stale_lock_ttl_seconds` from `EmbeddingsConfig`.
   * For each sorted `subject_id`, check `shards/<subject_id>_windows.parquet`, `shards/<subject_id>_baselines.parquet`, and `shards/<subject_id>.meta.json`. If all three exist, are non-symlinks within `max_parquet_bytes`, and `<subject_id>.meta.json` matches the current `encoder_config_hash` and `manifest_sha256` (and `force=False`), skip GPU inference for that subject and increment `skipped_subjects` / `resumed_from_shards`.
   * Otherwise, extract all trial windows and unique trial baselines (`[0:baseline_end_sample]`) for that subject in bounded batches (`batch_size` from config), write each shard and `.meta.json` via sibling `.tmp` + `os.replace()`, and after all subjects succeed, deterministically concatenate, sort, and atomically write `window_embeddings.parquet`, `baseline_embeddings.parquet`, and `embedding_audit.json`.
3. **Provenance Stamping (`embedding_audit.json`):**
   * Stamp `schema_version` (`"1.0"`), `dataset`, `modality` (`"eeg"`), `is_synthetic`, `encoder_name`, `repo_id`, `checkpoint_revision`, `positions_repo_id`, `positions_revision`, `embedding_dim`, `target_sample_rate_hz`, `pooling_mode`, `git_sha`, `config_hash`, `encoder_config_hash`, `manifest_sha256`, `window_ids_sha256`, `dvc_status`, `mlflow_run_id`, and all five FR-3 verification metrics inside `embedding_audit.json` so downstream stages (`P1-S10`, `P1-S11`) verify exact lineage before reading embeddings.

### FR-3: Representation Integrity & Collapse Verifier (`verifier.py`)
`verify_eeg_embeddings()` must enforce non-symlink/bounded-size file reads (`max_parquet_bytes`, `max_manifest_bytes`, `max_audit_json_bytes`) and validate five strict gates in `EmbeddingAuditReport` (**Pydantic v2**, `strict=True, extra="forbid", frozen=True`):
1. **Row, Key & Schema Completeness:**
   * `window_embeddings.parquet` has exact columns `("window_id", "subject_id", "trial_idx", "window_idx", "emb_0", ..., f"emb_{D-1}")` with `float32` embedding dtypes, zero duplicate `window_id` values, and $100\%$ set/order equality with `manifest.parquet` `window_id` keys (plus `subject_id == expected_subjects` and `actual_windows == expected_windows` when `is_synthetic=False` or `strict_full=True`).
   * `baseline_embeddings.parquet` has exact columns `("subject_id", "trial_idx", "emb_0", ..., f"emb_{D-1}")` with identical dimension $D$ (`float32`), zero duplicate `(subject_id, trial_idx)` pairs, and $100\%$ equality with the unique `(subject_id, trial_idx)` set in `manifest.parquet` ($40$ rows per subject on DEAP: $1{,}280$ full / $160$ 4-subject synthetic).
   * `manifest_sha256` and `window_ids_sha256` in `embedding_audit.json` match the live `manifest.parquet`.
2. **Numerical Hygiene:** Zero `NaN` or `Inf` values across all `emb_0..emb_{D-1}` columns in both `window_embeddings.parquet` and `baseline_embeddings.parquet`.
3. **Anti-Collapse Gate:**
   * Compute per-dimension standard deviation across rows in `window_embeddings.parquet` and `baseline_embeddings.parquet`: median per-dimension std must satisfy `median_dim_std > min_median_dim_std` (default `1e-4` in config).
   * Zero constant-vector subjects (`constant_subject_count == 0`), where a subject is flagged as collapsed if the maximum per-dimension standard deviation across that subject's windows is $\le \text{subject\_collapse\_std\_eps}$ (default `1e-6` in config).
4. **Norm Sanity:** Compute L2 norm $\|z\|_2$ for every window and baseline row; assert all norms are finite and strictly positive (`min_l2_norm > 0.0`), and record `window_l2_norm_mean`, `window_l2_norm_std`, `baseline_l2_norm_mean`, and `baseline_l2_norm_std` (plus per-subject L2 norm summary stats for UI diagnostics).
5. **Hardware & Speed Telemetry:** Validate and record `backend`, `hardware_telemetry` (`HardwareTelemetry` from `P1-S07`: `device`, `gpu_model`, `amp_dtype`, `vram_gb`), `total_subjects`, `computed_subjects`, `skipped_subjects`, `elapsed_sec` ($> 0$), and `windows_per_sec` ($\ge 0$).

### FR-4: Unified Intuitive CLI & Remote `ComputeBackend` Delegation (`samav embed ...`)
Extend `src/samav/cli/main.py` with `embed_app` offering two commands consistent with existing `samav` subcommands:
1. **`uv run samav embed eeg <dataset> [--encoder luna|reve|mock] [--backend local|colab|aws_spot] [--synthetic] [--force] [--dry-run] [--skip-cloud] [--skip-dvc] [--data-dir PATH] [--processed-dir PATH] [--embeddings-dir PATH] [--config-dir PATH] [-o/--override KEY=VAL]`**
   * **`--backend local`:** Runs `run_eeg_embedding_pipeline()` directly in-process (or prints a validated dry-run summary table without writing files when `--dry-run` is set), logs directly to MLflow when `not skip_cloud`, and prints a **Rich** summary table.
   * **`--backend colab` or `aws_spot`:** Builds a `ComputeJobSpec` and delegates to `P1-S07`'s `ComputeBackend.submit(..., dry_run=dry_run)`:
     * Safe inner command: `uv run --frozen --extra gpu samav embed eeg <dataset> --encoder <encoder> --backend local --skip-cloud --skip-dvc [--synthetic] [--force]` (compatible with `tokenize_safe_job_command()`).
     * **Input Resolution:** On `colab` (non-synthetic), enables `mount_gdrive_ro=True` on the resolved `colab_gpu` profile so `eeg_pipeline.py` automatically resolves canonical inputs from `$SAMAV_COLAB_CACHE_RO/processed/<dataset>` (falling back to `$SAMAV_COLAB_CACHE_RO/<dataset>` or `data/processed/<dataset>`). On `aws_spot` (non-synthetic), populates `dvc_pull_targets=(f"data/processed/{dataset}",)`. On `--synthetic`, invokes synthetic data generation or fails fast if neither local nor remote synthetic data is staged.
     * **Bounded Remote Outputs & Post-Flight Sync:** Sets `output_rel_paths` strictly to the final merged artifacts (`window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json` under `[synthetic/]embeddings/<dataset>/eeg/<encoder>/`, omitting intermediate `shards/`), records only compact `embedding_audit.json` in `RunBundle.artifact_rel_paths` (staying well below `max_bundle_bytes = 50 MiB`), and sets `dvc_targets=(f"data/embeddings/{dataset}/eeg/{encoder}",)` when `not synthetic and not skip_dvc` so post-flight `ComputeBackend.submit()` replays metrics/params/audit JSON into `dev` **MLflow** and pushes Parquet caches to `dev` **DVC** S3 after GPU auto-teardown.
2. **`uv run samav embed verify <dataset> [--modality eeg] [--encoder luna|reve|mock] [--synthetic] [--strict-full] [--skip-dvc] [--data-dir PATH] [--processed-dir PATH] [--embeddings-dir PATH] [--config-dir PATH] [--format text|json]`**
   * Read-only verification command. Runs all five FR-3 checks in `verifier.py`, prints a **Rich** summary table (or canonical JSON when `--format json`), and exits with code `0` (pass) or `1` (fail).

### FR-5: SAMAV Workbench UI — Page 6 (`06_eeg_embeddings.py`)
Add `src/samav/ui/pages/06_eeg_embeddings.py` and update `src/samav/ui/app.py` (strictly thin UI presentation; all business/verification logic lives in `src/samav/embeddings/`):
1. **Cache Health & Provenance Cards:** Status indicators for Overall Gate (`PASS`/`FAIL`), Windows Cached (`actual/expected`), Baselines Cached (`actual/expected`), Numerical Hygiene (`0 NaN/Inf`), Anti-Collapse Gate (`median_dim_std` & `0` collapsed subjects), Encoder/Revision SHA, Hardware/AMP telemetry, and DVC/MLflow sync status. Gracefully renders an informative empty-state banner when embeddings have not yet been extracted for the selected `(dataset, encoder, synthetic)` combination.
2. **1-Click Extraction Trigger (Sidebar):** Select dataset (`deap`), mode (`Real` vs. `Synthetic`), encoder (`luna` / `reve` / `mock`), compute backend (`colab` / `aws_spot` / `local`), `Dry-run (render spec / check inputs)` toggle (default `True` for remote backends matching Page 5 cost safety), `Force recompute`, and `Skip cloud`, then click **Extract & Verify EEG Embeddings**.
3. **Embedding Norm & Variance Diagnostics (Plotly):** Subject-grouped L2 norm distribution (box/histogram across `subject_id` to immediately spot anomalous subject recordings) and per-dimension standard deviation distribution against the anti-collapse threshold.
4. **Interactive 2D PCA Sanity Plot (Plotly):** `@st.cache_data`-cached (invalidated via file `lstat()` `(is_symlink, mtime_ns, size)` tokens on `window_embeddings.parquet`, `baseline_embeddings.parquet`, and `manifest.parquet`) deterministic `PCA(n_components=2, random_state=seed)` scatter plot of cached window embeddings joined on `window_id` with `manifest.parquet`, featuring a toggle to color points by `subject_id` (demonstrating inter-subject clustering prior to `P1-S10` centroid subtraction) or `quadrant` (`HAHV`, `HALV`, `LAHV`, `LALV`), with explained-variance ratios displayed on axes.

---

## 5. Foundational MLOps, Layer Isolation, and CI/CD Hooks

* **DVC Stage (`dvc.yaml`):** Adds `embed_eeg` following the exact convention of existing stages:
  * `cmd`: `uv run samav embed eeg deap --encoder luna --backend local --skip-cloud --skip-dvc`
  * `deps`: `configs/embeddings/eeg_luna.yaml`, `src/samav/embeddings`, `data/processed/deap/manifest.parquet`, `data/processed/deap/signals`
  * `outs`: `data/embeddings/deap/eeg/luna`
  *(Note: When extracted remotely via `--backend colab` or `--backend aws_spot`, downloaded outputs populate `data/embeddings/deap/eeg/luna` and `RunBundle` sync pushes directly to the `dev` KMS-encrypted S3 DVC remote matching `read_dvc_declared_outputs()` in `src/samav/compute/sync.py`.)*
* **MLflow Lineage:** Logs `encoder_name`, `repo_id`, `checkpoint_revision`, `embedding_dim`, `target_sample_rate_hz`, `pooling_mode`, `manifest_sha256`, `windows_per_sec`, `elapsed_sec`, `window_l2_norm_mean`, `median_dim_std`, and `embedding_audit.json` (never the bulk Parquet files) to `dev` **MLflow** under `EmbeddingsConfig.mlflow_experiment_name` (`samav-embeddings`).
* **AST & Subprocess Boundary Tests (`tests/test_boundaries.py`):**
  * `samav/embeddings/base.py` must remain pure schema/protocol code (forbidden imports: `torch`, `braindecode`, `huggingface_hub`, `safetensors`, `scipy`, `numpy` runtime heavy libs aside from `numpy.typing` or light typing, `hydra`, `omegaconf`, `boto3`, `mlflow`, `streamlit`, `plotly`, `typer`).
  * No module under `src/samav/embeddings/` may import `boto3`, `botocore`, `mlflow`, `hydra`, `omegaconf`, `streamlit`, `plotly`, `typer`, `samav.splits`, `samav.audit`, or `samav.baselines` (reinforcing 100% split-agnostic isolation).
  * Subprocess probe verifies `import samav.embeddings.base, samav.embeddings.eeg_mock, samav.embeddings.verifier, samav.cli.main` never loads `torch`, `braindecode`, `huggingface_hub`, `mlflow`, `boto3`, or `streamlit`.
* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds fast, zero-cost PR verification after the existing synthetic DEAP canonicalization step (without installing `[gpu]` packages, downloading HuggingFace weights, or using cloud credentials):
  1. `uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc`
  2. `uv run samav embed verify deap --modality eeg --encoder mock --synthetic --skip-dvc`
  3. `uv run samav embed eeg deap --encoder luna --backend colab --dry-run` (verifies remote `ComputeJobSpec` rendering offline)
  4. Unit suites `tests/test_eeg_embeddings.py`, `tests/test_eeg_verifier.py`, and `tests/test_ui_eeg_embeddings.py`.

---

## 6. Technology Stack (Scoped to P1-S08)

| Tool / Library | Target Version | Dependency Location in `pyproject.toml` | Role in P1-S08 |
| :--- | :--- | :--- | :--- |
| **PyTorch** | `>= 2.15.0, < 3.0` | `[project.optional-dependencies].gpu` | Frozen EEG foundation model inference with `torch.inference_mode()` + `resolve_amp_dtype()`. |
| **Braindecode** | `>= 1.4.0, < 2.0` | `[project.optional-dependencies].gpu` | Native, audited `LUNA` (`PulpBio/LUNA`) and `REVE` (`brain-bzh/reve-base`) architectures with `return_features=True` (zero `trust_remote_code`). |
| **HuggingFace Hub & Safetensors** | `huggingface-hub >= 0.28, < 2.0` / `safetensors >= 0.5, < 1.0` | `[project.optional-dependencies].gpu` | Downloads SHA-pinned `safetensors` weights safely with zero arbitrary pickle execution. |
| **SciPy** | `>= 1.14, < 2.0` | `[project.optional-dependencies].gpu` (and transitively via `biosignal`/`scikit-learn`) | Deterministic polyphase resampling (`scipy.signal.resample_poly`) to `256 Hz` (LUNA) / `200 Hz` (REVE). |
| **NumPy, Pandas, PyArrow** | `numpy >= 2.1`, `pandas >= 2.2`, `pyarrow >= 18.0` | `[project].dependencies` (Core) | Canonical `.npz` reading, pure-NumPy `mock` encoder, atomic subject shard I/O, and `float32` Parquet tables. |
| **scikit-learn** | `>= 1.6, < 2.0` | `[project].dependencies` (Core) | Deterministic 2D **PCA** projection for `06_eeg_embeddings.py` diagnostics. |
| **Pydantic & Hydra** | `>= 2.14` / `>= 1.3.8` | `[project].dependencies` (Core) | Validates `EmbeddingsConfig` (40-char revision SHAs) and `EmbeddingAuditReport`. |
| **Typer & Rich** | `>= 0.15` / `>= 14.0` | `[project].dependencies` (Core) | Extends `samav` CLI with `embed eeg` and `embed verify`. |
| **DVC & MLflow** | `>= 3.67.1` / `>= 3.18.0` | `mlops` group / Core | Versions cached embedding directories in `dev` S3 and logs extraction lineage + audit JSON. |
| **Streamlit & Plotly** | `>= 1.40` / `>= 5.24` | `ui` dependency group | Renders `06_eeg_embeddings.py` health cards, L2 norm diagnostics, and interactive 2D PCA plot. |

---

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S08 is complete when **all** eight criteria below pass:

- [ ] **Offline Torch-Free Mock Pipeline & Verifier Pass:** `uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc` and `uv run samav embed verify deap --modality eeg --encoder mock --synthetic --skip-dvc` exit with code `0` without `torch` or `braindecode` installed.
- [ ] **Remote Compute Dry-Run & Live Frozen EEG Extraction Verified:** `--backend colab --dry-run` and `--backend aws_spot --dry-run` render valid `ComputeJobSpec` plans offline; running `uv run samav embed eeg deap --encoder luna --backend colab` on live GPU extracts all $5{,}120$ trial windows and $1{,}280$ pre-trial baselines ($D=256$), auto-stops the GPU, and passes `samav embed verify deap --modality eeg --encoder luna --strict-full` with zero NaNs and zero collapsed subjects/dimensions.
- [ ] **Dual-Shard Subject-Level Idempotency Proven:** Re-running `samav embed eeg` skips already-completed subject window + baseline shards (`skipped_subjects == total_subjects`) when `encoder_config_hash` and `manifest_sha256` match, and recomputes cleanly when `--force` is passed or config changes.
- [ ] **Baseline Embeddings Ready for P1-S10:** `baseline_embeddings.parquet` contains exactly 1 deduplicated row per unique `(subject_id, trial_idx)` (`[0:baseline_end_sample]` pre-trial snippets; $40$ rows/subject on DEAP) with identical embedding dimension $D$ (`float32`) and preprocessing contract to `window_embeddings.parquet`.
- [ ] **Verifier Catches All Failure Modes:** `test_eeg_verifier.py` proves `verifier.py` fails loudly (exit code `1`) on injected `NaN`/`Inf`, missing or extra `window_id` or `(subject_id, trial_idx)` keys, `manifest_sha256` drift, low median feature std, or a constant-vector collapsed subject.
- [ ] **DVC & MLflow Synced Safely:** `dvc dag` validates the `embed_eeg` stage (`data/embeddings/deap/eeg/luna`), `RunBundle` logs only `embedding_audit.json` + scalar metrics/params to `dev` **MLflow** (staying under `max_bundle_bytes`), and `HF_TOKEN` never appears in any persisted config, log, bundle, or MLflow artifact.
- [ ] **Workbench UI Verified:** `uv run samav ui` opens `06_eeg_embeddings.py`, showing health/provenance cards, L2 norm & variance charts, and the cached interactive 2D **PCA** plot colored by `subject_id` and `quadrant`, covered by `tests/test_ui_eeg_embeddings.py`.
- [ ] **Quality Gates & CI Green:** `uv run ruff check .`, `uv run mypy`, `uv run pytest` (including `test_boundaries.py`), and GitHub Actions CI pass offline with zero cloud credentials, HuggingFace downloads, or GPU spend.

---

## 8. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S08 |
| :--- | :--- | :--- |
| **Interruption Mid-Extraction** | Loses progress if all subjects are buffered in RAM before writing. | Save atomic window + baseline Parquet shards + `.meta.json` per subject and skip completed shards on resume; exclude intermediate `shards/` from remote download tarballs after merge. |
| **Channel-Order / Raw-Adapter Coupling** | Hardcoding `0:32` or instantiating `DeapAdapter(raw_dir)` fails on remote workers without `raw/` or on MAHNOB-HCI. | Slice channels dynamically where `channel_modalities == "eeg"` inside canonical `.npz` archives and pass explicit `channel_names` to `EEGEncoder`. |
| **Upstream HuggingFace Drift or Remote Code Execution** | Mutable `main` branches alter weights silently; `trust_remote_code=True` executes untrusted code. | Enforce 40-char hex `revision` SHAs in `EmbeddingsConfig`, load `safetensors` weights via `braindecode`, and forbid `trust_remote_code=True` and `weights_only=False`. |
| **Gated Checkpoint (`REVE`) Token Leak or Cryptic Remote 401** | Missing `HF_TOKEN` fails mid-GPU-boot; logging env vars leaks secrets. | Pre-flight validate `HF_TOKEN` locally when `requires_hf_token=True`, pass strictly in-memory at runtime, and scrub/exclude from configs, logs, `RunBundle`, and MLflow. |
| **30 s Window vs. 3 s Baseline Dimension / Patch Mismatch** | Non-divisible resampled baseline length (`768` samples @ `256 Hz` vs. `patch_size=40`) crashes or skews `P1-S10` subtraction. | Pad deterministically to patch boundary and apply identical segment-local normalization + valid-patch temporal `mean` pooling into fixed dimension $D$. |
| **Torch Import Breaking Lean CPU CI** | Eager `import torch` crashes GitHub Actions CPU jobs that omit `--extra gpu`. | Keep `base.py`, `eeg_mock.py`, `eeg_pipeline.py`, and `verifier.py` torch-free; enforce via `tests/test_boundaries.py` subprocess probe. |
| **Silent Representation Collapse** | Broken weight mapping outputs near-constant vectors that fail downstream in `P1-S11`. | Enforce global median per-dimension std ($> 10^{-4}$) and zero constant-vector subjects in `verifier.py` for both windows and baselines. |

---

## 9. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition |
| :--- | :--- |
| **AMP** | **Automatic Mixed Precision** — running GPU inference in `bfloat16`/`float16` for speed and lower memory usage. |
| **AWS** | **Amazon Web Services** — cloud platform hosting SAMAV's encrypted S3 storage, MLflow, and Spot GPUs. |
| **Braindecode** | Open-source PyTorch EEG deep-learning library providing audited `LUNA` and `REVE` model architectures without remote code execution. |
| **CI** | **Continuous Integration** — automated linting and testing run on every pull request in GitHub Actions. |
| **CLI** | **Command-Line Interface** — terminal commands (`samav embed ...`) used to run and verify embedding extraction. |
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset ($32$ subjects, $40$ trials). |
| **DVC** | **Data Version Control** — tool that versions cached embedding Parquet files in S3 outside Git. |
| **EDA** | **Electrodermal Activity** — skin conductance signal (cached in `P1-S13`). |
| **EEG** | **Electroencephalography** — 32-channel scalp brainwave recordings used to build the Multimodal Teacher. |
| **FM** | **Foundation Model** — large pre-trained neural network (e.g., LUNA, REVE) used as a frozen feature extractor. |
| **FR** | **Functional Requirement** — specific capability or behavior a feature story must deliver. |
| **GPU** | **Graphics Processing Unit** — hardware accelerator (Colab L4/T4/A100 or AWS `g6.xlarge`) used for fast FM inference. |
| **JSON** | **JavaScript Object Notation** — structured text format used for `embedding_audit.json` and `run_bundle.json`. |
| **LUNA / REVE** | Pre-trained, montage-agnostic **EEG** foundation models (`PulpBio/LUNA`, `brain-bzh/reve-base`) supported behind SAMAV's `EEGEncoder` interface. |
| **MAHNOB-HCI** | **Multimodal Database for Affect Recognition** — SAMAV's secondary dataset integrated in `P1-S14`. |
| **MLOps** | **Machine Learning Operations** — automated practices for data lineage, experiment tracking, and validation gates. |
| **NaN / Inf** | **Not a Number / Infinity** — invalid floating-point values blocked by `verifier.py`. |
| **PCA** | **Principal Component Analysis** — linear dimensionality reduction used to visualize embeddings in 2D in the Workbench UI. |
| **PK** | **Primary Key** — unique row identifier (`window_id`) linking embeddings back to `manifest.parquet`. |
| **PPG** | **Photoplethysmography** — optical pulse waveform (cached in `P1-S09`). |
| **PR** | **Pull Request** — proposed code change verified by CI before merging. |
| **RO** | **Read-Only** — access mode used for the Google Drive dataset cache (`SAMAV_COLAB_CACHE_RO`) on Colab Pro. |
| **RoPE** | **Rotary Positional Embedding** — relative temporal position mechanism enabling variable-length window and baseline encoding in LUNA. |
| **S3** | **Simple Storage Service** — AWS object storage hosting DVC caches and MLflow artifacts. |
| **Safetensors** | Zero-copy, pickle-free tensor serialization format preventing arbitrary code execution when loading pre-trained weights. |
| **SAMAV** | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system. |
| **SHA** | **Secure Hash Algorithm** — cryptographic commit/file hash pinning Git code, manifests, and HuggingFace model revisions. |
| **UI** | **User Interface** — browser-based SAMAV Workbench built with Streamlit and Plotly. |
| **YAML** | **YAML Ain't Markup Language** — human-readable configuration format used by Hydra and DVC. |
