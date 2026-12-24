---
title: "SAMAV Technical Design Spec P1-S09: Frozen PPG Foundation Embedding Caching"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S09"
version: "1.0"
status: "Design Completed"
date: 2026-12-23
tags:
  - SAMAV
  - phase-1
  - R1-2
  - technical-spec
  - P1-S09
  - PPG
  - NormWear-2
  - embeddings
---

# Design Specification — P1-S09: Frozen PPG Foundation Embedding Caching

## 1. Overview & Design Goals

**P1-S09** generalizes the modular frozen embedding engine delivered in **P1-S08** across signal modalities (`modality: "eeg" | "ppg"`) with zero breaking changes to live `P1-S08` public APIs, CLI commands, or cached EEG artifacts. It extracts, verifies, versions, and visualizes frozen **PPG** (Photoplethysmography / Blood Volume Pulse) foundation embeddings (**NormWear-2**, $D=768$, plus pure-NumPy **Mock**, $D=64$, for offline CPU CI) for all $5{,}120$ **DEAP** trial windows and all $1{,}280$ pre-trial resting baselines ($32$ subjects $\times$ $40$ trials), as well as isolated synthetic datasets (`--synthetic`).

Key design goals:
1. **Zero Pipeline Duplication & 100% P1-S08 Backward Compatibility:** Parameterize `eeg_pipeline.py`, `job_spec.py`, and `verifier.py` internally by `EmbeddingsConfig.modality`, preserving all existing `P1-S08` public symbols (`EegEmbeddingRequest`, `run_eeg_embedding_pipeline`, `verify_eeg_embeddings`, `evaluate_eeg_embeddings`, `build_remote_eeg_job_spec`) and keeping `compute_encoder_config_hash()` identical for existing `eeg_{luna,reve,mock}.yaml` configs so live `P1-S08` caches remain valid.
2. **Audited Pure-PyTorch `NormWear-2` Encoder Backbone (Zero `trust_remote_code`, Zero `transformers`):** Implement an Apache-2.0-attributed pure-PyTorch encoder-only module (`src/samav/embeddings/_normwear2_backbone.py`) mirroring the exact verified `mosaic-laboratory/normwear2` checkpoint (`3d1281c9994140056edfbbdedab57f2e6493dfaa`), loading only SHA-pinned `model.safetensors` via `safetensors.torch.load_file` and rejecting any missing or unexpected encoder tensor key.
3. **Segment-Local Cardiac Preprocessing with Short-Segment Safety:** Perform deterministic polyphase resampling (`128 Hz -> 64 Hz`), optional zero-phase Butterworth SOS bandpass filtering (`0.5–8.0 Hz`, `order=2`) with an explicit `padlen` guard for short segments, segment-local `zscore_eps`-guarded normalization, right-padding to `patch_size=16`, and causal valid-patch temporal `mean` pooling strictly per segment (zero cross-window leakage).
4. **Torch/SciPy-Lazy Boundary Isolation:** Keep `base.py`, `ppg_mock.py`, `ppg_pipeline.py`, `eeg_pipeline.py`, `job_spec.py`, `verifier.py`, and `samav.cli.main` 100% free of top-level `torch`, `braindecode`, `huggingface_hub`, `safetensors`, and `scipy` imports so CPU CI (`uv sync --frozen --group ui --group biosignal`) runs without `[gpu]` extras.
5. **Uniform Schema & Workbench Parity:** Produce identical `window_embeddings.parquet`, `baseline_embeddings.parquet`, and `embedding_audit.json` contracts to `P1-S08` (for `P1-S10` and `P1-S11`), add `embed_ppg_normwear2` to `dvc.yaml`, extend `samav embed`, and add **Page 7 (`07_ppg_embeddings.py`)** with `arousal_bin`-colored 2D PCA inspection.

### 1.1 Architectural Decision Table

| # | Decision / Deviation | Rationale | Cross-Story Impact / Trade-off |
| :--- | :--- | :--- | :--- |
| D-1 | **Exact upstream norm layer parity in `_normwear2_backbone.py`: `nn.RMSNorm` for `variate_encoder`, `nn.LayerNorm` for `cls_fusion`** | Live inspection of `mosaic-laboratory/normwear2` (`3d1281c9...`) `normwear2.py`, `layers.py`, and `model.safetensors` header on `2026-12-23` revealed that `EncoderLayer.__init__` passes `norm_layer=nn.RMSNorm` to `self.variate_encoder`, but omits `norm_layer` when constructing `self.cls_fusion = Block(...)`, which defaults to `nn.LayerNorm(dim, eps=1e-6)` and therefore stores both `.weight` and `.bias` in `model.safetensors` (`encoder_blocks.{0,2,4,6,8,10,11}.cls_fusion.norm{1,2}.{weight,bias}`). | Guarantees exact `246`-tensor encoder state-dict parity (`missing=[]`, `unexpected=[]` after filtering `31` MAE decoder/mask tensors) and architectural alignment with upstream `NormWear2`; numerical parity (`max_abs_diff <= 1e-5` in `float32`) is verified against the upstream reference in Spike S-1. |
| D-2 | **Backward-compatible `compute_encoder_config_hash(cfg)` for existing `P1-S08` EEG caches** | Live `P1-S08` real DEAP `luna` and `reve` caches already persist `encoder_config_hash` computed over the 16 original fields. Unconditionally adding `None`-valued bandpass/NormWear-2 keys to the hashed JSON dict would invalidate existing `P1-S08` caches on `samav embed verify --modality eeg`. | Keep the 16 original keys unconditionally and append new bandpass fields (only when `bandpass_low_hz is not None or bandpass_high_hz is not None`) and NormWear-2 architecture fields (only when non-`None`). Existing `P1-S08` hashes are 100% unchanged; any PPG config hashes all bandpass and NormWear-2 fields deterministically. |
| D-3 | **Add `expected_channels: int \| None` while preserving live `expected_eeg_channels` default (`32`)** | Live `schema.py` L899 defines `expected_eeg_channels: int \| None = Field(default=32, ge=1, le=512)` (used by `_eeg_base.yaml`, `eeg_luna.py`, and `eeg_reve.py`), whereas PPG (DEAP: `1` channel) and future EDA (`P1-S13`) / ECG (`P1-S14`) need a modality-neutral field without breaking Python-constructed EEG configs or colliding with PPG configs that omit `expected_eeg_channels`. | Keep `expected_eeg_channels` default at `32` unchanged; add `expected_channels: int \| None = None`. Enforce conflict validation (`expected_channels != expected_eeg_channels`) only when `modality == "eeg"` and both are set. `resolved_expected_channels` returns `expected_channels` when `modality == "ppg"` (never falling back to legacy EEG `32`), and `expected_channels if expected_channels is not None else expected_eeg_channels` when `modality == "eeg"`. Zero changes required to `_eeg_base.yaml` or `P1-S08` tests. |
| D-4 | **Generalize `eeg_pipeline.py` internally; expose thin `ppg_pipeline.py` facade** | Keeps `.embed.lock` locking, dual atomic shards, `SAMAV_COLAB_CACHE_RO` auto-discovery, 5-gate staging verification, MLflow tracking, and `RunBundle` emission in one single source of truth while matching FS §3.2's exact file layout. | `eeg_pipeline.py` exposes internal `_run_embedding_pipeline(request, ...)` parameterized by `emb_cfg.modality` (`"eeg" \| "ppg"`), keeping `run_eeg_embedding_pipeline(EegEmbeddingRequest)` intact; `ppg_pipeline.py` defines `PpgEmbeddingRequest` and `run_ppg_embedding_pipeline()` delegating directly to it. |
| D-5 | **Modality-parameterized `build_remote_embedding_job_spec()` + `DVC_REGISTERED_MODALITY_ENCODERS`** | Replaces EEG-only `DVC_REGISTERED_ENCODERS` check with `DVC_REGISTERED_MODALITY_ENCODERS = frozenset({("eeg", "luna"), ("eeg", "reve"), ("ppg", "normwear2")})` and formats `samav embed {modality}` + `data/embeddings/{dataset}/{modality}/{encoder}`. | Preserves `build_remote_eeg_job_spec` as a thin alias/wrapper (and keeps `DVC_REGISTERED_ENCODERS` exported for backward compatibility) while enabling `colab` and `aws_spot` remote PPG extraction with zero code duplication. |
| D-6 | **Modality-aware `samav embed verify` with dynamic default `--encoder`** | Live `samav embed verify` hardcoded `modality: Literal["eeg"] = "eeg"` and `encoder: EncoderName = "luna"`. | Expand `--modality` to `Literal["eeg", "ppg"] = "eeg"` and `--encoder` to `EncoderName | None = None`, resolving omitted `--encoder` to `"luna"` for `eeg` and `"normwear2"` for `ppg`, and rejecting mismatched `(modality, encoder)` pairs cleanly with exit code `1`. |
| D-7 | **Reuse pure-NumPy signal validation and summary features without duplicating `eeg_mock.py`** | Both `MockEEGEncoder` and `MockPPGEncoder` need 3D `(B, C, T)` finiteness/channel validation and deterministic 8-feature-per-channel summary extraction (stats + 4 FFT log-bands). | Add modality-neutral `validate_signal_batch(..., modality_label="signal")` (keeping `validate_eeg_batch` delegating to it) in `_adapter_utils.py`, and use a distinct PPG projection seed (`_PPG_MOCK_PROJECTION_SEED = 0x5A4D5050`) in `ppg_mock.py` so PPG mock embeddings are deterministic and distinct from EEG mock embeddings. |
| D-8 | **Zero-`scipy` `pyproject.toml` impact & `MAX_RUN_PARAMS = 256` headroom** | Verified live `pyproject.toml` already includes `torch>=2.15.0,<3.0`, `huggingface-hub>=0.28,<3.0`, `safetensors>=0.5,<1.0`, and `scipy>=1.14,<2.0` under `[project.optional-dependencies].gpu` and in `[[tool.mypy.overrides]]`. Verified live flattened `SamavConfig` param count is `181` (`75` headroom below `MAX_RUN_PARAMS = 256`). | Adding 12 optional `EmbeddingsConfig` fields + `emb_bandpass_hz` bundle param brings total to `199 <= 256` (`57` headroom), verified by a dedicated drift guard test in `tests/test_ppg_embeddings.py`. |
| D-9 | **Cross-story hand-off to `P1-S10`, `P1-S11`, `P1-S13`, `P1-S14`** | `P1-S10` consumes `data/embeddings/deap/ppg/normwear2/{window,baseline}_embeddings.parquet` alongside EEG caches using identical PKs (`window_id` and `(subject_id, trial_idx)`). `P1-S13` (EDA/EDAMAME) and `P1-S14` (MAHNOB-HCI ECG/PPG) plug directly into the generalized modality engine. | `EmbeddingsConfig.modality` expands cleanly to `"eda"` in `P1-S13` by adding `eda_edamame.yaml` and one adapter module. |
| D-10 | **Identical `0.5–8.0 Hz` order-2 `sosfiltfilt` bandpass on `3 s` baselines and `30 s` windows (accepted edge-transient trade-off)** | On `3 s` DEAP baselines (`192` samples @ `64 Hz`), a `0.5 Hz` high-pass filter has a ~`0.3 s` time constant at each boundary, so edge transients affect a noticeable fraction of the segment (`padlen` guards against `ValueError`, not transient distortion). | Accepted limitation: filtering baselines and trial windows with identical spectral parameters preserves distribution consistency for `P1-S10` baseline-vs-window subtraction without cross-window leakage. |
| D-11 | **Upstream-checkpoint-pinned constants & mock domain-separation seed kept as module constants** | `RMSNorm`/`LayerNorm` `eps=1e-6` and the `cls_fusion` placement rule (`curr_layer % fuse_freq == 0` with terminal `curr_layer = depth`) are fixed invariants of the frozen `mosaic-laboratory/normwear2` (`3d1281c9...`) checkpoint; `_PPG_MOCK_PROJECTION_SEED = 0x5A4D5050` is a deterministic domain-separation constant for the offline CI mock (mirroring `_MOCK_PROJECTION_SEED` in `eeg_mock.py`). | Kept as documented module constants rather than tunable `EmbeddingsConfig` fields so they cannot accidentally drift from the pinned checkpoint or inflate `MAX_RUN_PARAMS`. |

---

## 2. External Contracts, Provenance & Build-Time Spikes

### 2.1 Verified External & Live Repo Contracts

| Contract | Provenance (Verified `2026-12-23`) | Verified Details |
| :--- | :--- | :--- |
| **`mosaic-laboratory/normwear2` repo metadata** | `GET https://huggingface.co/api/models/mosaic-laboratory/normwear2` | Commit SHA: `3d1281c9994140056edfbbdedab57f2e6493dfaa`, `gated: false`, Apache-2.0, weight file: `model.safetensors`. |
| **`mosaic-laboratory/normwear2` `config.json`** | `GET .../raw/3d1281c9994140056edfbbdedab57f2e6493dfaa/config.json` | `patch_size=16`, `embed_dim=768`, `depth=12`, `num_heads=12`, `mlp_ratio=4.0`, `fuse_freq=2`, `drop_p=0.0`, `max_in_length=256`, `trainable_pe=true`, `token_level_fuse=true`, `use_casual=true`, `use_cls=false`, `jepa=false`. |
| **`mosaic-laboratory/normwear2` `model.safetensors` tensor layout** | HTTP Range `0..65535` safetensors header read on `2026-12-23` | `277` total tensors: **`246` encoder tensors** (`patch_embed.0.{weight,bias}`, `pos_embed.{pe,trainable_pe}`, 12 `encoder_blocks.i.variate_encoder.*` using `RMSNorm`, 7 `encoder_blocks.{0,2,4,6,8,10,11}.cls_fusion.*` using `LayerNorm`) + **`31` pretraining-only tensors** (`decoder_blocks.{0,1}.*` [18], `decoder_embed.{weight,bias}` [2], `decoder_out.{0,2,5,7}.{weight,bias}` [8], `decoder_pos_embed.{pe,trainable_pe}` [2], `mask_token` [1]). |
| **Upstream `NormWear2.get_embedding()`** | `GET .../raw/3d1281c9.../normwear2.py` & `layers.py` | Input `(B, nvar, L)` -> `Conv1d(1, 768, k=16, s=16)` -> `tAPE` (`pe[:, :L_p, :] + trainable_pe[:, :L_p, :]`) -> 12 `EncoderLayer` blocks (`variate_encoder` with causal SDPA + `SwiGLU_Mlp(fc1, fc2, fc3)`, plus token-level cross-variate `cls_fusion` with non-causal SDPA on blocks `(0, 2, 4, 6, 8, 10, 11)`) -> reshape `(B, nvar, P, 768)` -> `mean(dim=2)` -> `flatten(start_dim=1)` -> `(B, nvar * 768)`. |
| **Canonical `.npz` archives (`P1-S03`)** | Live `src/samav/data/adapters/deap.py` & `deap_synthetic.py` | Keys: `signals` (`float32[N_trials, N_channels, N_samples]`), `channel_names`, `channel_modalities`, `sample_rate_hz` (`128`). Filtering `channel_modalities == "ppg"` selects `1` channel (`"PPG"`). |
| **Canonical `manifest.parquet` (`P1-S03`)** | Live `src/samav/data/schemas.py` L61-L106 | Includes `window_id` (`int64`), `subject_id` (`str`), `trial_idx` (`int64`), `window_idx` (`int64`), `signal_path` (`str`), `start_sample` (`int64`), `end_sample` (`int64`), `baseline_end_sample` (`int64`), `sample_rate_hz` (`int64`), `arousal_bin` (`Literal[0, 1]`), and `quadrant` (`"HAHV" \| "HALV" \| "LAHV" \| "LALV"`). |
| **Hybrid Compute & DVC Sync (`P1-S07`)** | Live `src/samav/compute/{base,runtime,sync,colab_notebook}.py` | `read_dvc_declared_outputs()` parses top-level `dvc.yaml` `stages.*.outs`; `sync_run_bundle()` enforces `MAX_RUN_PARAMS=256` and `max_bundle_bytes=50 MiB`; `resolve_amp_dtype()` returns `"bfloat16" \| "float16" \| "float32"`. |
| **Repo Lint / Type / Boundary Gates** | Live `pyproject.toml`, `tests/test_boundaries.py`, `.github/workflows/ci.yml` | `mypy --strict` (`pydantic.mypy`), **zero `# type: ignore` comments** in `src/`, `scripts/`, `tests/`; `ruff format --check .` & `ruff check .` (incl. Bandit `S`); CI runs `uv sync --frozen --group ui --group biosignal` (no `[gpu]`). |

### 2.2 Build-Time Spike Required (GPU-Only Live Checkpoint Verification)

Because local dev/CI runs on CPU without `[gpu]` extras installed, one GPU-only verification spike is required before closing `P1-S09`:

* **Spike S-1 — Live `mosaic-laboratory/normwear2` (`3d1281c9994140056edfbbdedab57f2e6493dfaa`) Parity, Extraction & Verification on Colab Pro / AWS Spot GPU:**
  * *What to verify during `build` / live GPU run:*
    1. `NormWear2Encoder.load_weights()` downloads `model.safetensors` at commit `3d1281c9994140056edfbbdedab57f2e6493dfaa`, loads all `246` encoder tensors with `missing=[]` and `unexpected=[]` (after ignoring the `31` pretraining decoder/mask keys), and runs in `bfloat16` (L4/A100/L40S) or `float16` (T4) under `torch.inference_mode()`.
    2. **One-off numerical parity check:** In an isolated scratch environment only (never committed under `src/`), run the upstream `mosaic-laboratory/normwear2` reference `normwear2.py` at pinned commit `3d1281c9994140056edfbbdedab57f2e6493dfaa` and `NormWear2Backbone` on the same fixed seeded inputs `(2, 1, 1920)` (`30 s` @ `64 Hz`) and `(2, 1, 192)` (`3 s` @ `64 Hz`) in `float32`, verifying `(B, 768)` `max_abs_diff <= 1e-5` (recording the observed max abs diff in §1.1; optionally saving a tiny golden vector fixture for regression checks).
    3. Full DEAP PPG extraction (`32` subjects, `5,120` windows, `1,280` baselines, $D=768$) completes, auto-stops the remote GPU, syncs `RunBundle` + DVC (`data/embeddings/deap/ppg/normwear2`), and passes `uv run samav embed verify deap --modality ppg --encoder normwear2 --strict-full` with `0` NaN/Inf, `0` collapsed subjects, and `window_median_dim_std > 1e-4`.
  * *Offline Fallback / Degraded Verification in CI:* All unit and CI tests execute offline using `MockPPGEncoder` ($D=64$, pure NumPy) plus a **reduced-config** synthetic `model.safetensors` checkpoint (`pytest.importorskip("torch")` / `pytest.importorskip("safetensors")`, e.g., `model_embed_dim=16`, `model_depth=4`, `model_num_heads=4`, `model_fuse_freq=2`, `model_max_in_length=16`, `embedding_dim=16`) whose expected encoder key set is derived dynamically via a shared helper `expected_normwear2_encoder_keys(cfg)` (plus representative MAE decoder/mask keys). Production-scale key count (`len(expected_normwear2_encoder_keys(prod_cfg)) == 246`) is asserted purely from config metadata without allocating production-sized tensors, while full live `246`/`31` tensor loading and numerical parity are verified in Spike S-1. Record verified live GPU telemetry and parity `max_abs_diff` in §1.1 upon completion of the GPU run.

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

| Path | Action | Responsibility |
| :--- | :--- | :--- |
| `configs/embeddings/_ppg_base.yaml` | Create | Shared PPG `EmbeddingsConfig` defaults (`modality: ppg`, `expected_channels: 1`, `bandpass_low_hz: null`, `bandpass_high_hz: null`, `bandpass_order: 2`, security bounds, lock/timeout/UI caps). |
| `configs/embeddings/ppg_normwear2.yaml` | Create | Inherits `_ppg_base`; pins `mosaic-laboratory/normwear2`, SHA `3d1281c9994140056edfbbdedab57f2e6493dfaa`, `model.safetensors`, `64 Hz`, `patch_size: 16`, `0.5–8.0 Hz` order-2 bandpass, `D=768`, and all NormWear-2 architecture hyperparameters. |
| `configs/embeddings/ppg_mock.yaml` | Create | Inherits `_ppg_base`; deterministic pure-NumPy mock PPG encoder (`encoder_name: mock`, `D=64`, `128 Hz`, `patch_size: 32`, `batch_size: 64`, no bandpass). |
| `src/samav/config/schema.py` | Update | Expand `EncoderName` to include `"normwear2"`, `EmbeddingsConfig.modality` to `Literal["eeg", "ppg"] = "eeg"`, add `expected_channels`, bandpass fields (`bandpass_low_hz`, `bandpass_high_hz`, `bandpass_order`), NormWear-2 architecture fields, and strict `(modality, encoder_name)` + Nyquist invariants. |
| `src/samav/embeddings/base.py` | Update | Update `EncoderMetadata.modality` & `EmbeddingAuditReport.modality` to `Literal["eeg", "ppg"]`, add `EmbeddingModality = Literal["eeg", "ppg"]`, `SignalEncoder` / `PPGEncoder` Protocol, `create_ppg_encoder()` / `create_encoder()`, and backward-compatible `compute_encoder_config_hash()`. |
| `src/samav/embeddings/_adapter_utils.py` | Update | Add modality-neutral `validate_signal_batch()` (keeping `validate_eeg_batch` as delegate), `bandpass_sos_batch()` with short-segment `padlen` guard, and `allowed_unexpected_prefixes` support on `load_safetensors_backbone()`. |
| `src/samav/embeddings/_normwear2_backbone.py` | Create | Audited Apache-2.0 pure-PyTorch `NormWear2Backbone` (lazy `torch` import inside factory/module methods or guarded by runtime import from `ppg_normwear2.py`), mirroring `Conv1d` patch embedding, `tAPE`, and 12 `EncoderLayer` blocks (`RMSNorm` variate encoder + `LayerNorm` `cls_fusion` on blocks `(0, 2, 4, 6, 8, 10, 11)`). |
| `src/samav/embeddings/ppg_normwear2.py` | Create | Frozen `NormWear2Encoder` adapter (lazy `torch`/`huggingface_hub`/`safetensors`/`scipy`), segment-local preprocessing (`resample_poly` + `bandpass_sos_batch` + `segment_local_zscore` + `pad_to_patch_boundary`), causal valid-patch `mean` pooling, and `resolve_amp_dtype()`. |
| `src/samav/embeddings/ppg_mock.py` | Create | Pure-NumPy deterministic zero-weight `MockPPGEncoder` ($D=64$) requiring zero `torch`, `scipy`, or network access. |
| `src/samav/embeddings/eeg_pipeline.py` | Update | Generalize channel selection (`ch_mod == emb_cfg.modality`), encoder factory (`create_encoder`), run/bundle naming (`embed-{modality}-{dataset}-{encoder}`), and MLflow/RunBundle params (`emb_bandpass_hz` when configured); keep `EegEmbeddingRequest` and `run_eeg_embedding_pipeline` intact. |
| `src/samav/embeddings/ppg_pipeline.py` | Create | Typed `PpgEmbeddingRequest` and `run_ppg_embedding_pipeline()` delegating to the shared modality-parameterized engine in `eeg_pipeline.py`. |
| `src/samav/embeddings/job_spec.py` | Update | Generalize `build_remote_embedding_job_spec()` with `DVC_REGISTERED_MODALITY_ENCODERS` (`("ppg", "normwear2")` included); preserve `build_remote_eeg_job_spec` and `DVC_REGISTERED_ENCODERS`. |
| `src/samav/embeddings/verifier.py` | Update | Add modality-neutral aliases `evaluate_embeddings` and `verify_embeddings` while keeping `evaluate_eeg_embeddings` and `verify_eeg_embeddings` intact (already reads `embeddings_cfg.modality`). |
| `src/samav/embeddings/__init__.py` | Update | Export torch-free PPG public symbols (`PPGEncoder`, `MockPPGEncoder`, `PpgEmbeddingRequest`, `create_ppg_encoder`, `create_encoder`, `run_ppg_embedding_pipeline`, `verify_embeddings`) alongside all existing `P1-S08` exports. |
| `src/samav/cli/embed.py` | Update | Add `samav embed ppg <dataset>` with full option parity to `samav embed eeg`; update `samav embed verify <dataset> --modality eeg\|ppg [--encoder ...]` with dynamic modality default encoder and strict `(modality, encoder)` validation. |
| `src/samav/ui/ppg_embeddings_helpers.py` | Create | Pure helpers for Page 7: `arousal_bin` + `quadrant` manifest join, `format_arousal_label()`, `format_ppg_cli_command()`, `check_ppg_local_execution_policy()` (probing `("torch", "huggingface_hub", "safetensors", "scipy")` via `find_spec`), `format_ppg_empty_state_message()`, reusing `compute_pca_2d`, `cache_tokens_for_embeddings`, and `build_subject_norm_rows`. |
| `src/samav/ui/pages/07_ppg_embeddings.py` | Create | Page 7: PPG cache health & provenance cards, 1-click extraction/dry-run trigger (namespaced `ppg_embed_*` session keys), L2 norm & per-dim std Plotly charts, and `@st.cache_data`-backed 2D PCA colored by `subject_id`, `arousal_bin`, or `quadrant`. |
| `src/samav/ui/app.py` | Update | Add **07 PPG Embeddings** to the Workbench landing info callout. |
| `dvc.yaml` | Update | Add `embed_ppg_normwear2` stage (`outs: [data/embeddings/deap/ppg/normwear2]`). |
| `.github/workflows/ci.yml` | Update | Add offline synthetic `samav embed ppg` + `samav embed verify --modality ppg` (`--encoder mock`) and hermetic `--backend colab`/`aws_spot` `--dry-run` checks for `normwear2`. |
| `tests/test_boundaries.py` | Update | Extend AST and subprocess isolation checks to cover `ppg_mock.py`, `ppg_pipeline.py`, `job_spec.py`, `verifier.py`, and `samav.cli.main`. |
| `tests/test_ppg_embeddings.py` | Create | Offline unit & integration tests covering config invariants, hash backward compatibility, SOS bandpass + short-segment `padlen` guard, synthetic `safetensors` NormWear-2 backbone/adapter, mock pipeline + dual-shard idempotency, verifier, remote `ComputeJobSpec`, CLI, DVC DAG, and `MAX_RUN_PARAMS` guard. |
| `tests/test_ui_ppg_embeddings.py` | Create | Offline unit tests for Page 7 helpers (`arousal_bin` join/formatting, PCA, local execution policy, CLI formatting, empty-state message, `lstat` cache tokens). |

### 3.2 Layer & Import Isolation Rules (`tests/test_boundaries.py`)

* **All `src/samav/embeddings/*.py`** (automatically enforced by existing glob loop):
  * Forbidden imports: `hydra`, `omegaconf`, `boto3`, `botocore`, `s3fs`, `google.cloud`, `azure`, `mlflow`, `streamlit`, `plotly`, `typer`, `samav.splits`, `samav.audit`, `samav.baselines`, `scripts`, `tests`.
  * Forbidden string references: `"trust_remote_code"`, `"weights_only=False"`.
  * Also forbid `transformers` across all `src/samav/embeddings/*.py`.
* **Torch/SciPy-free modules** (add `ppg_mock.py` and `ppg_pipeline.py` to the existing AST tuple):
  * `embeddings/__init__.py`, `base.py`, `_shards.py`, `job_spec.py`, `eeg_mock.py`, `eeg_pipeline.py`, `ppg_mock.py`, `ppg_pipeline.py`, `verifier.py` must NOT import `torch`, `braindecode`, `huggingface_hub`, `safetensors`, or `scipy`.
* **Subprocess runtime isolation probe**:
  * Extend `embeddings_probe` to also import `samav.embeddings.ppg_mock` and `samav.embeddings.ppg_pipeline` and assert `torch`, `braindecode`, `huggingface_hub`, `safetensors`, `scipy`, `transformers`, `mlflow`, `boto3`, `streamlit`, and `plotly` are absent from `sys.modules`.

---

## 4. Explicit Data Contracts & Schemas

### 4.1 `EmbeddingsConfig` (`src/samav/config/schema.py`)

```python
EncoderName = Literal["luna", "reve", "normwear2", "mock"]
EmbeddingModality = Literal["eeg", "ppg"]

MODALITY_ALLOWED_ENCODERS: Final[dict[EmbeddingModality, frozenset[EncoderName]]] = {
    "eeg": frozenset({"luna", "reve", "mock"}),
    "ppg": frozenset({"normwear2", "mock"}),
}
```

Fields added to `EmbeddingsConfig` (all existing `P1-S08` fields preserved with identical types/bounds):

| Field | Type | Default | Bounds / Validation |
| :--- | :--- | :--- | :--- |
| `modality` | `EmbeddingModality` | `"eeg"` | Must pair with allowed `encoder_name` in `MODALITY_ALLOWED_ENCODERS`. |
| `expected_channels` | `int \| None` | `None` | `ge=1, le=512`. When `modality == "eeg"` and both `expected_channels` and `expected_eeg_channels` are non-`None` and differ, raise `ValueError`. Property `resolved_expected_channels -> int \| None` returns `expected_channels` for `modality == "ppg"`, and `expected_channels if expected_channels is not None else expected_eeg_channels` for `modality == "eeg"`. |
| `expected_eeg_channels` | `int \| None` | `32` | Preserved unchanged from live `schema.py` L899 for `P1-S08` backward compatibility (`_eeg_base.yaml` sets `32`; `_ppg_base.yaml` sets `null`; ignored by `resolved_expected_channels` and conflict checks when `modality == "ppg"`). |
| `bandpass_low_hz` | `float \| None` | `None` | `gt=0.0`. Must be set iff `bandpass_high_hz` is set. |
| `bandpass_high_hz` | `float \| None` | `None` | `gt=0.0`. When set: `0 < bandpass_low_hz < bandpass_high_hz < 0.5 * target_sample_rate_hz`. |
| `bandpass_order` | `int` | `2` | `ge=1, le=8`. Butterworth filter order for `scipy.signal.butter(..., output="sos")`. |
| `model_num_heads` | `int \| None` | `None` | `ge=1, le=64`. Required for `normwear2`; must divide `model_embed_dim`. |
| `model_mlp_ratio` | `float \| None` | `None` | `gt=0.0, le=16.0`. Required for `normwear2`. |
| `model_fuse_freq` | `int \| None` | `None` | `ge=1, le=64`. Required for `normwear2`. |
| `model_max_in_length` | `int \| None` | `None` | `ge=1, le=4096`. Required for `normwear2` (max valid patches). |
| `model_trainable_pe` | `bool \| None` | `None` | Required for `normwear2`. |
| `model_token_level_fuse` | `bool \| None` | `None` | Required for `normwear2`. |
| `model_use_causal` | `bool \| None` | `None` | Required for `normwear2`. |
| `model_use_cls` | `bool \| None` | `None` | Required for `normwear2`. |

Additional `normwear2` model validator invariants:
* `repo_id` matches `HF_REPO_ID_PATTERN`, `checkpoint_revision` matches `HF_COMMIT_SHA_PATTERN`, `checkpoint_filename` is a safe `.safetensors` basename.
* `model_embed_dim`, `model_depth`, `model_num_heads`, `model_mlp_ratio`, `model_fuse_freq`, `model_max_in_length`, `model_trainable_pe`, `model_token_level_fuse`, `model_use_causal`, `model_use_cls` must all be non-`None`.
* `model_embed_dim % model_num_heads == 0`.
* When `resolved_expected_channels is not None`: `model_embed_dim * resolved_expected_channels == embedding_dim` (for DEAP PPG: `768 * 1 == 768`).
* `mock` encoder forbids non-`None` `repo_id`/`checkpoint_*`/`positions_*` and requires `requires_hf_token=False` (unchanged from `P1-S08`).

### 4.2 Locked Hydra Configs (`configs/embeddings/`)

* **`configs/embeddings/_ppg_base.yaml`:**
  ```yaml
  modality: ppg
  positions_repo_id: null
  positions_revision: null
  requires_hf_token: false
  model_embed_dim: null
  model_num_queries: null
  model_depth: null
  model_num_heads: null
  model_mlp_ratio: null
  model_fuse_freq: null
  model_max_in_length: null
  model_trainable_pe: null
  model_token_level_fuse: null
  model_use_causal: null
  model_use_cls: null
  bandpass_low_hz: null
  bandpass_high_hz: null
  bandpass_order: 2
  pooling_mode: mean
  channel_norm: zscore
  zscore_eps: 1.0e-6
  expected_channels: 1
  expected_eeg_channels: null
  embeddings_subdir: embeddings
  synthetic_embeddings_subdir: synthetic/embeddings
  mlflow_experiment_name: samav-embeddings
  min_median_dim_std: 1.0e-4
  subject_collapse_std_eps: 1.0e-6
  min_l2_norm_eps: 1.0e-6
  max_parquet_bytes: 268435456
  max_manifest_bytes: 2097152
  max_audit_json_bytes: 1048576
  max_npz_bytes: 209715200
  max_windows: 65536
  lock_timeout_seconds: 30
  stale_lock_ttl_seconds: 3600
  dvc_status_timeout_seconds: 15
  ui_cache_entries: 8
  ```
* **`configs/embeddings/ppg_normwear2.yaml`:**
  ```yaml
  defaults:
    - _ppg_base
    - _self_

  encoder_name: normwear2
  repo_id: mosaic-laboratory/normwear2
  checkpoint_revision: "3d1281c9994140056edfbbdedab57f2e6493dfaa"
  checkpoint_filename: model.safetensors
  embedding_dim: 768
  target_sample_rate_hz: 64
  patch_size: 16
  bandpass_low_hz: 0.5
  bandpass_high_hz: 8.0
  bandpass_order: 2
  model_embed_dim: 768
  model_depth: 12
  model_num_heads: 12
  model_mlp_ratio: 4.0
  model_fuse_freq: 2
  model_max_in_length: 256
  model_trainable_pe: true
  model_token_level_fuse: true
  model_use_causal: true
  model_use_cls: false
  batch_size: 32
  ```
* **`configs/embeddings/ppg_mock.yaml`:**
  ```yaml
  defaults:
    - _ppg_base
    - _self_

  encoder_name: mock
  repo_id: null
  checkpoint_revision: null
  checkpoint_filename: null
  embedding_dim: 64
  target_sample_rate_hz: 128
  patch_size: 32
  batch_size: 64
  ```

### 4.3 Encoder Protocols, Factory & Hash (`src/samav/embeddings/base.py`)

* Update `EncoderMetadata.modality: EmbeddingModality = "eeg"` and `EmbeddingAuditReport.modality: EmbeddingModality = "eeg"`.
* Define `PPGEncoder(Protocol)` matching the exact NumPy-boundary contract of `EEGEncoder`:
  ```python
  class PPGEncoder(Protocol):
      """Thin NumPy-boundary protocol implemented by NormWear-2 and Mock PPG encoders."""

      def metadata(self) -> EncoderMetadata: ...
      def load_weights(self) -> None: ...
      def preprocess(
          self,
          ppg_signals: NDArray[np.float32],
          sample_rate_hz: int,
          channel_names: tuple[str, ...],
      ) -> NDArray[np.float32]: ...
      def encode_batch(
          self,
          preprocessed_batch: NDArray[np.float32],
          channel_names: tuple[str, ...],
      ) -> NDArray[np.float32]: ...
  ```
  (Because `EEGEncoder` and `PPGEncoder` are structural `Protocol`s with positional-compatible `preprocess(signals, sample_rate_hz, channel_names)` and `encode_batch(preprocessed_batch, channel_names)` methods, define `SignalEncoder = EEGEncoder | PPGEncoder` for the shared pipeline without requiring any `# type: ignore`.)
* `create_ppg_encoder(cfg: EmbeddingsConfig) -> PPGEncoder`:
  * Validates `cfg.modality == "ppg"`.
  * Lazy-imports `MockPPGEncoder` (`ppg_mock.py`) for `"mock"` and `NormWear2Encoder` (`ppg_normwear2.py`) for `"normwear2"`.
* `create_encoder(cfg: EmbeddingsConfig) -> SignalEncoder`:
  * Dispatches to `create_eeg_encoder(cfg)` when `cfg.modality == "eeg"` and `create_ppg_encoder(cfg)` when `cfg.modality == "ppg"`.
* `compute_encoder_config_hash(cfg: EmbeddingsConfig) -> str`:
  * Starts with the exact 16 keys from `P1-S08` so existing EEG hashes never drift.
  * Conditionally adds `"bandpass_low_hz"`, `"bandpass_high_hz"`, `"bandpass_order"` when `cfg.bandpass_low_hz is not None or cfg.bandpass_high_hz is not None`.
  * Conditionally adds each non-`None` NormWear-2 architecture field (`"model_num_heads"`, `"model_mlp_ratio"`, `"model_fuse_freq"`, `"model_max_in_length"`, `"model_trainable_pe"`, `"model_token_level_fuse"`, `"model_use_causal"`, `"model_use_cls"`).

### 4.4 Parquet Output & Shard Contracts (Identical to `P1-S08`)

Located under `data/[synthetic/]embeddings/<dataset>/ppg/<encoder_name>/`:
* **`window_embeddings.parquet`**: `window_id: int64` (non-null, unique, ascending), `subject_id: string` (non-null), `trial_idx: int64` (non-null), `window_idx: int64` (non-null), `emb_0 .. emb_{D-1}: float32` (non-null, finite). Row count: `5,120` (full DEAP) / `160 * N_subj` (synthetic).
* **`baseline_embeddings.parquet`**: `subject_id: string` (non-null), `trial_idx: int64` (non-null), `emb_0 .. emb_{D-1}: float32` (non-null, finite), deduplicated and sorted ascending by `(subject_id, trial_idx)`. Row count: `1,280` (full DEAP) / `40 * N_subj` (synthetic).
* **`shards/<subject_id>_{windows,baselines}.parquet` + `<subject_id>.meta.json`**: Atomic `zstd` Parquet + `ShardCheckpointMeta` (`schema_version="1.0"`). Excluded from remote download tarballs.
* **`embedding_audit.json`**: `EmbeddingAuditReport` with `modality="ppg"`.

---

## 5. Cardiac Preprocessing & Audited `NormWear-2` Architecture

### 5.1 Segment-Local SOS Bandpass (`src/samav/embeddings/_adapter_utils.py`)

```python
def bandpass_sos_batch(
    arr: NDArray[np.float32],
    *,
    sample_rate_hz: int,
    low_hz: float,
    high_hz: float,
    order: int = 2,
) -> NDArray[np.float32]:
```
* **Validation:** Enforce `sample_rate_hz > 0`, `0 < low_hz < high_hz < 0.5 * sample_rate_hz`, `order >= 1`, and finite 3D input `(B, C, T)`. Raise `EmbeddingError` on invalid bounds.
* **Short-Segment `padlen` Guard:**
  * Lazy-import `butter` and `sosfiltfilt` from `scipy.signal`.
  * Compute `sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=float(sample_rate_hz), output="sos")`.
  * Compute `n_samples = int(arr.shape[-1])`. If `n_samples < 4`, return `np.ascontiguousarray(arr, dtype=np.float32)` unchanged (too short for zero-phase IIR filtering).
  * Compute SciPy's default pad length: `default_padlen = 3 * (2 * int(sos.shape[0]) + 1)`.
  * Set `padlen = min(default_padlen, n_samples - 2)` when `n_samples <= default_padlen`, else `None` (SciPy default).
  * Run `filtered = sosfiltfilt(sos, arr.astype(np.float64, copy=False), axis=-1, padlen=padlen)` and cast back to `np.ascontiguousarray(filtered, dtype=np.float32)`.
  * Assert `np.all(np.isfinite(out))`; raise `EmbeddingError` if non-finite.
  * *(Note: per Decision D-10, `3 s` baselines and `30 s` windows are filtered identically for `P1-S10` subtraction consistency, accepting edge transients on `3 s` segments.)*

### 5.2 Audited Pure-PyTorch `NormWear2Backbone` (`src/samav/embeddings/_normwear2_backbone.py`)

* Header carries Apache-2.0 attribution to `mosaic-laboratory/normwear2` (commit `3d1281c9994140056edfbbdedab57f2e6493dfaa`).
* **Zero `transformers` dependency.** Built strictly with `torch` and `torch.nn` (imported inside `build_normwear2_backbone(cfg: EmbeddingsConfig)` or at module level since `_normwear2_backbone.py` is only lazily imported by `ppg_normwear2.py` inside `load_weights()`). Also exposes a pure-Python, torch-free helper `expected_normwear2_encoder_keys(cfg: EmbeddingsConfig) -> frozenset[str]` (or placed in `_adapter_utils.py`) that computes the exact expected encoder state-dict key set from `cfg` (`model_depth`, `model_fuse_freq`, `model_trainable_pe`, `model_use_cls`) for config-driven testing and Spike S-1 verification.
* **Upstream-checkpoint-pinned constants (Decision D-11):** `RMSNorm` / `LayerNorm` `eps=1e-6` and the `cls_fusion` placement rule (`curr_layer % fuse_freq == 0` with terminal `curr_layer = depth`) are pinned to the frozen `3d1281c9...` checkpoint and intentionally kept as module constants.
* **Exact Submodule Hierarchy (matching `model.safetensors` keys 1:1):**
  1. `patch_embed`: `nn.Sequential(nn.Conv1d(1, embed_dim, kernel_size=patch_size, stride=patch_size))` -> produces keys `patch_embed.0.weight` `(768, 1, 16)` and `patch_embed.0.bias` `(768,)`.
  2. `pos_embed`: `_TimeAbsolutePositionalEncoding(d_model=embed_dim, max_len=max_in_length, trainable=trainable_pe)` -> registers buffer `pe` `(1, 256, 768)` and parameter `trainable_pe` `(1, 256, 768)`. In `forward(x)` (always `eval` mode, no dropout): slices `pe[:, :P, :]` and `trainable_pe[:, :P, :]` (rejecting `P > max_in_length` with `EmbeddingError`).
  3. `encoder_blocks`: `nn.ModuleList` of `depth` (`12`) `_NormWear2EncoderLayer` instances:
     * Layer `idx` for `idx in range(depth - 1)` has `curr_layer = idx`; terminal layer `depth - 1` has `curr_layer = depth` (matching upstream `normwear2.py` L230-L246 so block `11` has `curr_layer = 12`, enabling `cls_fusion` on indices `(0, 2, 4, 6, 8, 10, 11)`).
     * `variate_encoder`: `_TransformerBlock(..., norm_layer=nn.RMSNorm, use_causal=model_use_causal)` with `norm1`, `norm2` (`nn.RMSNorm(dim, eps=1e-6)`), `attn` (`qkv` with `bias=True`, `proj` with `bias=True`, `F.scaled_dot_product_attention(..., is_causal=use_causal)`), and `mlp` (`_SwiGLUMlp`: `fc1`, `fc2`, `fc3` all `nn.Linear(..., bias=True)`, `hidden = int(dim * mlp_ratio)`).
     * `cls_fusion` (present iff `curr_layer % fuse_freq == 0`): `_TransformerBlock(..., norm_layer=nn.LayerNorm, use_causal=False)` with `norm1`, `norm2` (`nn.LayerNorm(dim, eps=1e-6)`), `attn`, and `mlp` (`_SwiGLUMlp`).
     * In `_NormWear2EncoderLayer.forward(x, nvar)`: runs `variate_encoder(x)` on `(B * nvar, P, E)`, then if `cls_fusion` is present and `token_level_fuse=True`, permutes to `(B * P, nvar, E)`, runs `cls_fusion`, and reshapes back to `(B * nvar, P, E)`.
  4. Optional `cls_token`: only created if `model_use_cls=True` (`False` in `ppg_normwear2.yaml`).
  5. `forward_features(x)`: takes `x: Tensor` of shape `(B, nvar, L)` (`L % patch_size == 0`, `P = L // patch_size <= max_in_length`), embeds patches -> adds `pos_embed` -> runs all `encoder_blocks` -> reshapes to `(B, nvar, P, E)` and returns it.

### 5.3 Frozen `NormWear2Encoder` Adapter (`src/samav/embeddings/ppg_normwear2.py`)

* **`_NORMWEAR2_IGNORED_PREFIXES`:** `("decoder_blocks.", "decoder_embed.", "decoder_out.", "decoder_pos_embed.")` and **`_NORMWEAR2_IGNORED_KEYS`:** `frozenset({"mask_token"})`.
* **`load_weights()`:**
  * Calls `validate_hf_token_if_required(self._cfg)`.
  * Downloads `model.safetensors` at pinned `checkpoint_revision` via `huggingface_hub.hf_hub_download(...)`.
  * Instantiates `build_normwear2_backbone(self._cfg)` and loads weights via `load_safetensors_backbone(model, weights_path, encoder_name="normwear2", allowed_unexpected_keys=_NORMWEAR2_IGNORED_KEYS, allowed_unexpected_prefixes=_NORMWEAR2_IGNORED_PREFIXES)`. Any missing encoder key or non-decoder unexpected key raises `EmbeddingError`.
  * Resolves device & AMP dtype via `resolve_torch_device_and_amp(torch)`, calls `model.eval()`, sets `param.requires_grad_(False)`, and moves to `device`.
* **`preprocess(ppg_signals, sample_rate_hz, channel_names)`:**
  1. `validate_signal_batch(ppg_signals, channel_names, modality_label="PPG")`.
  2. `resample_poly_batch(arr, source_sr=sample_rate_hz, target_sr=self._cfg.target_sample_rate_hz)` (`128 Hz -> 64 Hz`).
  3. If `bandpass_low_hz is not None and bandpass_high_hz is not None`: `bandpass_sos_batch(arr, sample_rate_hz=self._cfg.target_sample_rate_hz, low_hz=..., high_hz=..., order=self._cfg.bandpass_order)`.
  4. If `channel_norm == "zscore"`: `segment_local_zscore(arr, zscore_eps=self._cfg.zscore_eps)`.
  5. `padded, valid_patches = pad_to_patch_boundary(arr, patch_size=self._cfg.patch_size)`.
     * **Partial last-patch & short-segment rule:** Matches `P1-S08` `pad_to_patch_boundary` (`valid_patches = math.ceil(T / patch_size)`). Because `validate_signal_batch` enforces `T >= 2`, `valid_patches >= 1` is always guaranteed (preventing 0-patch division by zero / `NaN` even when `2 <= T < patch_size`). Any non-divisible trailing segment is right-padded with `0.0` to `valid_patches * patch_size` and included as the final valid patch; on DEAP `64 Hz` segments (`1920 = 120 * 16` windows, `192 = 12 * 16` baselines), `pad_len == 0` with no partial patch.
  6. Enforce `valid_patches <= self._cfg.model_max_in_length`; raise `EmbeddingError` if exceeded.
  7. Store `self._last_valid_patches = valid_patches` (also re-derived safely from `padded.shape[-1] // patch_size` in `encode_batch` when `padded` is already an exact multiple of `patch_size`, matching `LunaEncoder`).
* **`encode_batch(preprocessed_batch, channel_names)`:**
  * Validates `self._model is not None`, `validate_signal_batch`, `L % patch_size == 0`, and `n_patches <= model_max_in_length`.
  * Runs under `torch.inference_mode()` + `torch.autocast(device_type=self._device_type, dtype=self._amp_dtype, enabled=(self._device_type == "cuda"))`:
    * `features = self._model.forward_features(x_tensor)` -> `(B, nvar, P, E)`.
    * Slices `features[:, :, :valid_patches, :]`, casts `.float()`, mean-pools over patch axis `dim=2` -> `(B, nvar, E)`, flattens `start_dim=1` -> `(B, nvar * E)`.
  * Converts to contiguous `np.float32`, asserts shape `(B, self._cfg.embedding_dim)` and `np.all(np.isfinite(out))`.

### 5.4 Pure-NumPy `MockPPGEncoder` (`src/samav/embeddings/ppg_mock.py`)

* Mirrors `MockEEGEncoder` with zero `torch`, `scipy`, or network imports.
* Validates `cfg.modality == "ppg"` and `cfg.encoder_name == "mock"`.
* `preprocess()`: validates `(B, C, T)` finiteness and applies `segment_local_zscore` when `channel_norm == "zscore"`.
* `encode_batch()`: extracts 8 deterministic segment-local features per channel (mean, std, RMS, lag-1 autocorrelation, 4 FFT log-band energies) and projects via cached deterministic Gaussian matrix (`seed = 0x5A4D5050 + input_dim`) into contiguous finite `float32 (B, D)`.

---

## 6. Pipeline, CLI, UI, DVC & MLflow Integration

### 6.1 Shared Pipeline & `ppg_pipeline.py`

* In `src/samav/embeddings/eeg_pipeline.py`:
  * Generalize `_load_subject_eeg_npz` -> `_load_subject_signal_npz(..., modality=emb_cfg.modality, expected_channels=emb_cfg.resolved_expected_channels)` selecting `idx for idx, mod in enumerate(ch_mods) if mod == modality`.
  * Generalize MLflow run name and `RunBundle` `job_name`/`run_name` to `f"embed-{report.modality}-{report.dataset}-{report.encoder_name}"`.
  * When `emb_cfg.bandpass_low_hz is not None and emb_cfg.bandpass_high_hz is not None`, add `"emb_bandpass_hz": f"{emb_cfg.bandpass_low_hz}-{emb_cfg.bandpass_high_hz}"` to `RunBundle.params` and MLflow params.
  * Replace `create_eeg_encoder(emb_cfg)` inside the shared runner with `create_encoder(emb_cfg)`.
* In `src/samav/embeddings/ppg_pipeline.py`:
  * Define `PpgEmbeddingRequest` (same strict Pydantic v2 fields as `EegEmbeddingRequest`) and `run_ppg_embedding_pipeline(request: PpgEmbeddingRequest, *, encoder: PPGEncoder | None = None, tracking_backend: TrackingBackend | None = None) -> EmbeddingAuditReport` enforcing `request.config.embeddings.modality == "ppg"` and delegating to the shared runner.

### 6.2 CLI (`src/samav/cli/embed.py`)

* Update `embed_app` help text to `"Frozen EEG & PPG foundation model embedding extraction and verification."`.
* Extract a shared internal helper `_run_embed_command(modality: EmbeddingModality, ...)` used by both `embed_eeg_cmd` and `embed_ppg_cmd` so option validation (including symmetric `encoder in MODALITY_ALLOWED_ENCODERS[modality]` checks), remote `ComputeJobSpec` / `--export-notebook` / `runner.submit()`, local `--dry-run`, pipeline invocation, and Rich table rendering share one code path.
* **`samav embed eeg <dataset>`**:
  * Preserves all `P1-S08` options and default `--encoder luna`; rejects non-EEG encoders (`"normwear2"`) via `MODALITY_ALLOWED_ENCODERS["eeg"]` with exit code `1`.
* **`samav embed ppg <dataset>`**:
  * `--encoder` defaults to `"normwear2"`, accepts `"normwear2" | "mock"` (rejects `"luna"` / `"reve"` via `MODALITY_ALLOWED_ENCODERS["ppg"]` with exit code `1`).
  * Full option parity with `samav embed eeg`: `--backend`, `--gpu`, `--export-notebook`, `--out-dir`, `--gdrive-root`, `--sync-mode`, `--rclone-remote`, `--output-mode`, `--embed-source/--no-embed-source`, `--no-auto-disconnect`, `--synthetic`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--strict-full`, `--emit-bundle`, `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `-o/--override`.
* **`samav embed verify <dataset>`**:
  * `--modality`: `Literal["eeg", "ppg"] = "eeg"`.
  * `--encoder`: `EncoderName | None = None` (resolves to `"luna"` if `modality == "eeg"`, `"normwear2"` if `modality == "ppg"`).
  * Validates `encoder in MODALITY_ALLOWED_ENCODERS[modality]`, loads `embeddings={modality}_{encoder}`, runs `verify_embeddings()`, outputs Rich table or JSON, and exits `0` / `1`.

### 6.3 SAMAV Workbench Page 7 (`src/samav/ui/pages/07_ppg_embeddings.py` & `ppg_embeddings_helpers.py`)

* **Session State Lifecycle (Namespaced `ppg_embed_*` keys):**
  * Durable keys initialized via `_init_session_state()`: `ppg_embed_last_context`, `ppg_embed_last_error`, `ppg_embed_last_banner`, `ppg_embed_last_dry_run_spec`.
  * Widget keys: `ppg_embed_dataset`, `ppg_embed_mode`, `ppg_embed_encoder`, `ppg_embed_backend`, `ppg_embed_dry_run`, `ppg_embed_force`, `ppg_embed_skip_cloud`, `ppg_embed_run_btn`, `ppg_embed_pca_color_by`.
  * Context switch (`(dataset, synthetic, encoder, backend)`) clears stale error/banner/dry-run spec and resets `ppg_embed_dry_run = default_dry_run_for_backend(backend)` (`True` for `colab`/`aws_spot`, `False` for `local`) and `ppg_embed_skip_cloud = synthetic`.
* **Local Execution Safety Policy (`check_ppg_local_execution_policy`):**
  * Allows in-process UI extraction only for `encoder == "mock"`.
  * For `encoder == "normwear2"`, probes `("torch", "huggingface_hub", "safetensors", "scipy")` via `importlib.util.find_spec` (never importing them) and returns actionable CLI / remote backend guidance.
* **Interactive 2D PCA with `arousal_bin` Join (`load_ppg_window_embeddings_with_manifest`):**
  * Joins `window_embeddings.parquet` with `manifest.parquet` on `window_id` to attach `subject_id`, `arousal_bin` (formatted as `"High Arousal (1)"` / `"Low Arousal (0)"` via `format_arousal_label()`), and `quadrant`.
  * Radio toggle `Color points by` supports `("subject_id", "arousal_bin", "quadrant")`.
  * `@st.cache_data(max_entries=_resolve_ui_cache_entries(), ttl=60, show_spinner=False)` invalidated via `cache_tokens_for_embeddings(embeddings_dir, processed_dir)`.

### 6.4 DVC Stage & CI Updates

* **`dvc.yaml`:**
  ```yaml
    embed_ppg_normwear2:
      cmd: uv run samav embed ppg deap --encoder normwear2 --backend local --skip-cloud --skip-dvc
      deps:
        - configs/embeddings/_ppg_base.yaml
        - configs/embeddings/ppg_normwear2.yaml
        - src/samav/embeddings
        - data/processed/deap/manifest.parquet
        - data/processed/deap/signals
      outs:
        - data/embeddings/deap/ppg/normwear2
  ```
* **`.github/workflows/ci.yml`** (added right after the EEG smoke step):
  ```yaml
        - name: Run synthetic PPG embedding & remote dry-run smoke checks
          run: |
            uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
            uv run samav embed verify deap --modality ppg --encoder mock --synthetic --skip-dvc
            SMOKE_TMP_DIR="$(mktemp -d)"
            uv run samav embed ppg deap --encoder normwear2 --backend colab --dry-run --data-dir "${SMOKE_TMP_DIR}" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
            uv run samav embed ppg deap --encoder normwear2 --backend aws_spot --dry-run --data-dir "${SMOKE_TMP_DIR}"
            rm -rf "${SMOKE_TMP_DIR}"
  ```

---

## 7. Security, Concurrency, Bounds & Zero-Manual-Lookup Check

* **Supply-Chain & Weight Safety:** Zero `transformers`, zero `trust_remote_code`, zero `weights_only=False`; SHA-pinned `model.safetensors` loaded via `safetensors.torch.load_file` with strict encoder key verification.
* **Path & Size Bounds:** Symlink refusal on `embeddings_dir`, `shards_dir`, `.npz` archives, Parquet files, and atomic `.tmp` targets; `resolved_file.is_relative_to(processed_dir.resolve())`; `max_npz_bytes` (`200 MiB`), `max_parquet_bytes` (`256 MiB`), `max_manifest_bytes` (`2 MiB`), `max_audit_json_bytes` (`1 MiB`), `max_windows` (`65,536`).
* **Concurrency & Idempotency:** `.embed.lock` via `pipeline_lock`, atomic sibling `.tmp` + `os.replace()` for dual shards and merged Parquet tables, staged verification before live promotion.
* **Numeric Safety:** `0 < bandpass_low_hz < bandpass_high_hz < 0.5 * target_sample_rate_hz`, short-segment `padlen` clamping on `sosfiltfilt`, `max(std, zscore_eps)` on flatline PPG inputs, and finiteness assertions before and after encoding.
* **Zero-Manual-Lookup Check:** No manual AWS ID, ARN, bucket, or remote `.env` lookup is introduced; `samav embed ppg` delegates to `P1-S07` compute profiles and `--export-notebook` / `rclone` automation.

---

## 8. Test Plan & Verification Gates

### 8.1 Offline Unit & Integration Tests

1. **`tests/test_ppg_embeddings.py`:**
   * Config validation: valid `ppg_normwear2.yaml` & `ppg_mock.yaml` Hydra loading; rejection of invalid `(modality, encoder_name)` pairs (`ppg`+`luna`, `eeg`+`normwear2`), invalid Nyquist bandpass (`high_hz >= 0.5 * target_sr`, `low_hz >= high_hz`, half-specified bandpass), non-40-char SHA, and conflicting `expected_channels` vs `expected_eeg_channels` on `modality="eeg"` while confirming PPG configs omitting `expected_eeg_channels` (default `32`) resolve `resolved_expected_channels == 1` without conflict.
   * Hash stability: `compute_encoder_config_hash()` returns unchanged SHA-256 for `eeg_luna`/`eeg_reve`/`eeg_mock` and changes when `bandpass_low_hz`, `bandpass_high_hz`, `bandpass_order`, or `model_num_heads` changes on PPG.
   * Segment-local cardiac preprocessing: `bandpass_sos_batch()` (mocked or `pytest.importorskip("scipy")`) preserves shape/finiteness on `30 s` (`1920` samples @ `64 Hz`), `3 s` (`192` samples @ `64 Hz`), ultra-short (`10` samples `< default_padlen`), and `< 4`-sample segments; flatline segments produce zero `NaN`/`Inf`; zero cross-window leakage (mutating window `i` leaves window `j` bit-identical).
   * Audited `NormWear2Backbone` & `NormWear2Encoder` (`pytest.importorskip("torch")`, `pytest.importorskip("safetensors")`): uses a reduced-config `EmbeddingsConfig` (e.g., `model_embed_dim=16`, `model_depth=4`, `model_num_heads=4`, `model_fuse_freq=2`, `model_max_in_length=16`, `embedding_dim=16`) to build an in-memory synthetic `model.safetensors` containing all `expected_normwear2_encoder_keys(cfg)` plus representative MAE decoder/mask keys (`decoder_blocks.0.*`, `decoder_embed.*`, `decoder_out.*`, `decoder_pos_embed.*`, `mask_token`); verifies clean loading, rejection of missing encoder keys and unexpected non-decoder keys, `model.eval()` and `requires_grad=False`, causal valid-patch masking on non-divisible lengths, short-segment `2 <= T < patch_size` handling (`valid_patches == 1`, finite `(B, D)` output), and asserts `len(expected_normwear2_encoder_keys(prod_cfg)) == 246` on `ppg_normwear2.yaml` metadata without allocating production-sized tensors.
   * Full mock pipeline & verifier: `run_ppg_embedding_pipeline` produces exact `window_embeddings.parquet`, `baseline_embeddings.parquet`, and `embedding_audit.json` (`modality="ppg"`), passes `verify_embeddings()`, skips all subjects on second run (`skipped_subjects == total_subjects`), recomputes on `--force` or bandpass/config-hash change, and rejects `NaN`/collapsed/missing-channel inputs.
   * Remote `ComputeJobSpec` & CLI: `build_remote_embedding_job_spec` for `colab` and `aws_spot` (`normwear2`) renders shard-free `output_rel_paths`, `dvc_targets=("data/embeddings/deap/ppg/normwear2",)`, and rejects `--synthetic`; CLI tests cover `samav embed ppg`, `samav embed verify --modality ppg` (defaulting to `normwear2`), symmetric cross-modality rejection (`samav embed eeg deap --encoder normwear2` and `samav embed ppg deap --encoder luna`/`reve` both exit `1`), and `--format json`.
   * DVC & `MAX_RUN_PARAMS`: `read_dvc_declared_outputs()` includes `data/embeddings/deap/ppg/normwear2`; flattened `SamavConfig` + `RunBundle` params `<= MAX_RUN_PARAMS (256)` for both `ppg_normwear2` and `ppg_mock`.
2. **`tests/test_ui_ppg_embeddings.py`:**
   * `load_ppg_window_embeddings_with_manifest()` joins `arousal_bin` + `quadrant` accurately; `format_arousal_label()` maps `0`/`1` cleanly; `compute_pca_2d()` deterministic; `check_ppg_local_execution_policy()` allows `mock` and blocks `normwear2` with actionable CLI/remote guidance (both with and without `[gpu]` installed); `format_ppg_cli_command()` and `format_ppg_empty_state_message()` accurate.
3. **`tests/test_boundaries.py`:**
   * Static AST and subprocess runtime isolation probes pass with `ppg_mock.py` and `ppg_pipeline.py` included.

### 8.2 Exact Quality-Gate Commands (Copied Verbatim from `.github/workflows/ci.yml`)

```bash
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed verify deap --modality ppg --encoder mock --synthetic --skip-dvc
uv run dvc dag
```
