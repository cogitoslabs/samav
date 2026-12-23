---
title: "SAMAV Technical Design Spec P1-S08: Frozen EEG Foundation Embedding Caching"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S08"
version: "1.0"
status: "Design Completed"
date: 2026-12-22
tags:
  - SAMAV
  - phase-1
  - R1-2
  - technical-spec
  - P1-S08
  - EEG
  - LUNA
  - REVE
  - embeddings
---

# Design Specification — P1-S08: Frozen EEG Foundation Embedding Caching

## 1. Overview & Design Goals

**P1-S08** extracts, verifies, versions, and visualizes frozen **EEG** foundation model embeddings for all canonical trial windows (`5,120` rows on full DEAP; `160 * N_subj` on synthetic) and all pre-trial resting baselines (`1,280` rows on full DEAP; `40 * N_subj` on synthetic) in a single pass per subject. It reuses **P1-S03** canonical `.npz` + `manifest.parquet` artifacts and **P1-S07**'s hybrid compute layer (`colab` | `aws_spot` | `local`) so downstream **P1-S10** (per-subject baseline centroid subtraction), **P1-S11** (Multimodal Teacher training), and **P1-S14** (MAHNOB-HCI EEG cache) consume verified, aligned `float32` Parquet caches without touching raw waveforms or GPU encoders.

Key design goals:
1. **Torch-Lazy, Thin `EEGEncoder` Adapter Boundary:** Keep `src/samav/embeddings/base.py`, `eeg_mock.py`, `eeg_pipeline.py`, and `verifier.py` 100% free of `torch`, `braindecode`, `huggingface_hub`, and `safetensors` imports so lean CPU CI (`uv sync --frozen --group ui --group biosignal`) runs without `[gpu]` packages.
2. **Safe Weight Loading (Zero `trust_remote_code`):** Load SHA-pinned `.safetensors` weights via `braindecode.models.LUNA` / `braindecode.models.REVE` and `huggingface_hub` / `safetensors`. Never call `trust_remote_code=True` or `torch.load(..., weights_only=False)`.
3. **Single-Pass Window + Baseline Extraction with Dual Subject Shards:** Extract both `[start_sample:end_sample]` windows and deduplicated `[0:baseline_end_sample]` pre-trial baselines per subject under identical segment-local preprocessing, checkpointing atomic per-subject shards (`shards/<sid>_windows.parquet`, `shards/<sid>_baselines.parquet`, `shards/<sid>.meta.json`) for crash-safe idempotent resume.
4. **Zero-Leakage & Strict Synthetic Isolation:** Keep `src/samav/embeddings/` 100% split-agnostic (segment-local normalization only) and isolate `--synthetic` outputs under `data/synthetic/embeddings/<dataset>/eeg/<encoder>/` vs. real outputs under `data/embeddings/<dataset>/eeg/<encoder>/`.
5. **Bounded Remote Bundles & Post-Flight Sync:** Omit intermediate `shards/` from remote download tarballs (`output_rel_paths` lists only merged Parquet tables + `embedding_audit.json`) and attach only compact `embedding_audit.json` to `RunBundle.artifact_rel_paths` (well below `max_bundle_bytes = 50 MiB`), while pushing the Parquet directory to `dev` S3 via `dvc.yaml`-verified `RunBundle.dvc_targets`.

### 1.1 Architectural Decision Table

| # | Decision / Deviation | Rationale | Cross-Story Impact / Trade-off |
| :--- | :--- | :--- | :--- |
| D-1 | **Modular CLI file `src/samav/cli/embed.py`** registered as `app.add_typer(embed_app, name="embed")` in `src/samav/cli/main.py` | Mirrors `src/samav/cli/compute.py` and `src/samav/cli/control_plane.py`; avoids bloating `main.py` (already 1,105 lines). | `samav embed eeg` and `samav embed verify` CLI surface is unchanged; `test_boundaries.py` already scans all `src/samav/cli/*.py`. |
| D-2 | **Broaden `[gpu]` upper bounds for `braindecode` (`>=1.4.0,<3.0`) and `huggingface-hub` (`>=0.28,<3.0`)** | Verified live PyPI on `2026-12-22`: `braindecode==2.1.0` and `huggingface-hub==2.8.0` are current releases; `<2.0` in FS §6 would force legacy 1.x/0.x pins. | Keeps `uv lock` compatible with current `braindecode` 2.x and `huggingface-hub` 2.x while preserving `safetensors>=0.5,<1.0` (`0.8.0` on PyPI) and `scipy>=1.14,<2.0`. |
| D-3 | **Pin verified 40-char HuggingFace commit SHAs in `configs/embeddings/eeg_{luna,reve}.yaml`** | Queried HuggingFace Hub API on `2026-12-22`: `PulpBio/LUNA` (`999c1af0...`), `brain-bzh/reve-base` (`33841986...`), `brain-bzh/reve-positions` (`befa5b57...`). | Guarantees immutable weight provenance; also observed `brain-bzh/reve-base` is currently `gated: false`, so `eeg_reve.yaml` sets `requires_hf_token: false` by default while preserving the full `requires_hf_token: true` pre-flight check + secret-free env passthrough for any gated checkpoint override. |
| D-4 | **Add optional `passthrough_env_vars: tuple[str, ...] = ()` to `ComputeJobSpec`** (allowlisted to `{"HF_TOKEN"}`) | Required so `--backend aws_spot` can forward `HF_TOKEN` via `sky jobs launch --env HF_TOKEN` in-memory without writing the token value to `task.yaml`, logs, or `run_bundle.json`. | Minimal additive change to `src/samav/compute/base.py` and `aws_spot.py`; default `()` keeps all existing `P1-S07` callers/tests unchanged. |
| D-5 | **Remote `RunBundle` emission via `--emit-bundle` + `--bundle-dvc-target`** on `samav embed eeg --backend local` | Remote workers run with `--skip-cloud --skip-dvc` (no MLflow/DVC network access on GPU), yet post-flight `sync_run_bundle()` needs the embedding metrics, `embedding_audit.json` artifact path, and declared `dvc_targets` inside `data/compute/runs/<bundle_id>/run_bundle.json`. | Keeps `eeg_pipeline.py` decoupled from remote orchestration while giving `ColabBackend` and `AwsSpotBackend` a complete `RunBundle` instead of falling back to the generic `bootstrap.log` bundle. |
| D-6 | **Expose `EmbeddingsConfig.mlflow_experiment_name` (`samav-embeddings`) and guard against `MAX_RUN_PARAMS = 256` drift** | Verified live repo: `SamavConfig` currently flattens to `146` params (`MAX_RUN_PARAMS = 256`). Adding `EmbeddingsConfig` (~29 fields) + ~10 bundle summary params stays at ~185 (`< 256`); enforced by a dedicated unit test in `tests/test_eeg_embeddings.py`. | Prevents `_compute_extra_bundle_params()` overflow errors during `RunBundle` replay if future fields are added. |
| D-7 | **Cross-story hand-off to `P1-S10` and `P1-S14`** | `baseline_embeddings.parquet` keys on `(subject_id, trial_idx)` with identical `emb_0..emb_{D-1}` (`float32`) columns to `window_embeddings.parquet`; `eeg_pipeline.py` reads `channel_modalities == "eeg"` and `channel_names` dynamically from canonical `.npz`. | `P1-S10` can subtract subject-level baseline centroids directly without re-running GPU inference; `P1-S14` (MAHNOB-HCI) reuses `src/samav/embeddings/` via Hydra dataset config only. |
| D-8 | **Segment-local z-scoring risk & P1-S10 validation hook** | Windows (`30 s`, `7680` samples @ 256 Hz) and baselines (`3 s`, `768 -> 800` padded samples @ 256 Hz) are z-scored independently per segment to preserve strict zero-leakage and single-pass independence. **Risk:** segment-local z-scoring removes DC/amplitude differences between resting baselines and trial windows, and LUNA processes different sequence lengths, which may shift the two embedding distributions before P1-S10 centroid subtraction. | Record `baseline_window_centroid_cosine_mean` and `baseline_window_norm_ratio_mean` (plus per-subject values) in `embedding_audit.json`; validate segment-local vs. shared per-subject baseline statistics empirically in **P1-S10**. |
| D-9 | **Explicit per-encoder `dvc.yaml` stages (`embed_eeg_luna`, `embed_eeg_reve`)** | Verified live `src/samav/compute/sync.py::read_dvc_declared_outputs()` reads top-level `stages.*.outs` directly and does not expand DVC `foreach`/`do:` templates. Declaring explicit `embed_eeg_luna` and `embed_eeg_reve` stages keeps both encoders DVC-registered for `RunBundle` push without altering `sync.py`; `--encoder mock` is CI/dev-only and never emits a DVC target. | Both `luna` and `reve` remote runs pass `sync_run_bundle()` output validation cleanly; covered by a unit test. |
| D-10 | **Verified Spike S-1 & DoD #2 live NVIDIA L4 (`23034 MiB`, `bfloat16`) results for `braindecode==2.1.0` (`2026-12-22`)** | Executed via self-contained / `rclone` Colab Web L4 runner (`colab / cuda:0 / bfloat16`). **LUNA (`999c1af`, `D=256 @ 256 Hz`):** `PulpBio/LUNA/LUNA_base.safetensors` is a self-supervised reconstruction checkpoint (`n_outputs=0`, instantiates `decoder_head.*` and `channel_emb.embeddings.weight`; `missing=[]`, `unexpected=[]` with `n_outputs=0`) and non-deprecated `forward(..., pos=pos_tensor, return_features=True)`. Verified `--strict-full` `PASS`: `32/32` subjects, `5,120/5,120` windows, `1,280/1,280` baselines, `0/0` NaN/Inf, `0` collapsed, median dim std `1.5449e-01 / 2.0207e-01`, L2 norm `14.0329 / 13.9556`, base-win cosine/ratio `0.9779 / 0.9945`, `79.81s` (`64.2 win/s`), MLflow `83efabb646c344e194f0d02ac542ef91`. **REVE (`3384198`, `D=512 @ 200 Hz`):** `brain-bzh/reve-base/model.safetensors` loads with `missing=[]` and exact single unexpected key `cls_query_token` (attention-pooling classification token, unused by `return_features=True`; allowlisted via exact `allowed_unexpected_keys=frozenset({"cls_query_token"})`). Uses overlapping patches (`patch_overlap=20`, stride `180`); passed explicit `on_non_divisible="crop"` (silences `FutureWarning`, avoids zero-padded trailing patches) and `valid_patches=None`. Verified `--strict-full` `PASS`: `32/32` subjects, `5,120/5,120` windows, `1,280/1,280` baselines, `0/0` NaN/Inf, `0` collapsed, median dim std `4.3073e-01 / 5.4179e-01`, L2 norm `47.9530 / 66.3077`, base-win cosine/ratio `0.4890 / 1.3836`, `110.82s` (`46.2 win/s`), MLflow `ce7c34c3daf840959e3684039e06d9cc`. **Provenance fix:** `render_colab_bootstrap_script()` now exports `env["SAMAV_BUNDLE_ID"] = FALLBACK_BUNDLE_ID` so `export_manifest.json` and `run_bundle.json` share the exact same `bundle_id`. | Closes Spike S-1, DoD #2, and Build Review `B-1`. |

---

## 2. External Contracts, Provenance & Build-Time Spikes

### 2.1 Verified External & Live Repo Contracts

| Contract | Provenance (Verified `2026-12-22`) | Verified Details |
| :--- | :--- | :--- |
| **`PulpBio/LUNA`** | `GET https://huggingface.co/api/models/PulpBio/LUNA` | Commit SHA: `999c1af0fd6fbfb43ed47169c61fe9faa49cfe9f`, `gated: false`, weight file: `LUNA_base.safetensors` (`embed_dim=64`, `num_queries=4`, `depth=8`, `patch_size=40`, pooled latent dim $D = 64 \times 4 = 256$, `256 Hz`). |
| **`brain-bzh/reve-base`** | `GET https://huggingface.co/api/models/brain-bzh/reve-base` | Commit SHA: `33841986f6cc1438d9dcdbca5a2137d60f6007d9`, `gated: false`, weight file: `model.safetensors`, `config.json` ($D=512$, `200 Hz`). |
| **`brain-bzh/reve-positions`** | `GET https://huggingface.co/api/models/brain-bzh/reve-positions` | Commit SHA: `befa5b57a455b77cf302daf610c2e9ed8140bace`, `gated: false`, files: `positions.json`, `model.safetensors`, `config.json`. |
| **PyPI `[gpu]` packages** | `GET https://pypi.org/pypi/{pkg}/json` | `braindecode==2.1.0` (`>=3.11`), `huggingface-hub==2.8.0` (`>=3.10`), `safetensors==0.8.0` (`>=3.10`). |
| **Canonical `.npz` archives (`P1-S03`)** | Live `src/samav/data/pipeline.py` L355-L362 | Keys: `signals` (`float32[N_trials, N_channels, N_samples]`), `channel_names` (`str[N_channels]`), `channel_modalities` (`str[N_channels]`), `sample_rate_hz` (`int`), `baseline_end_sample` (`int`). |
| **Canonical `manifest.parquet` (`P1-S03`)** | Live `src/samav/data/schemas.py` L61-L106 | Required columns for P1-S08: `window_id` (`int64`), `subject_id` (`str`), `trial_idx` (`int64`), `window_idx` (`int64`), `signal_path` (`str`, `signals/sXX.npz`), `start_sample` (`int64`), `end_sample` (`int64`), `baseline_end_sample` (`int64`), `sample_rate_hz` (`int64`). |
| **Hybrid Compute & Sync (`P1-S07`)** | Live `src/samav/compute/{base,runtime,sync,colab,aws_spot}.py` | `resolve_amp_dtype()` returns `"bfloat16" | "float16" | "float32"`; `probe_hardware_telemetry()` returns `HardwareTelemetry`; `tokenize_safe_job_command()` accepts `uv run --frozen --extra gpu samav ...`; `sync_run_bundle()` enforces `MAX_RUN_PARAMS=256`, `max_bundle_bytes=50 MiB`, and `dvc.yaml` `stages.*.outs` membership. |
| **Repo Lint / Type / Boundary Gates** | Live `pyproject.toml`, `tests/test_boundaries.py`, `.github/workflows/ci.yml` | `mypy --strict` with `pydantic.mypy`, **zero `# type: ignore` comments allowed** anywhere in `src/`, `scripts/`, `tests/`; `ruff check .` with `S` (bandit) rules; CI runs `uv sync --frozen --group ui --group biosignal` (no `[gpu]`). |

### 2.2 Build-Time Spikes Required (GPU-Only Runtime Details)

Because local dev/CI runs on CPU without `[gpu]` installed, the following two live GPU runtime contracts are marked **build-time spike required** with explicit degraded/fallback implementations:

1. **Spike S-1 — `braindecode` 2.x `LUNA` & `REVE` `from_pretrained` / `forward(..., return_features=True)` Exact Signature & Variable-Length Patch Padding (GATED GPU Smoke Step):**
   * *What to verify during GPU build/smoke:* Confirm whether `braindecode.models.LUNA.from_pretrained("PulpBio/LUNA", filename="LUNA_base.safetensors", revision=...)` and `braindecode.models.REVE.from_pretrained(...)` accept `revision=<40-char-sha>` directly, confirm exact `return_features=True` dict keys (`"embedding"` vs. `"features"`), confirm whether `LUNA` accepts `n_times` dynamically for both `7680` (`30 s @ 256 Hz`) and `768 -> 800` (`3 s @ 256 Hz` padded to `patch_size=40`), and confirm `chs_info` / 3D channel coordinate format for DEAP's 32 standard 10–20 EEG channels (`Fp1..O2`).
   * *Fallback / Degraded Mode & Strict Acceptance Criteria:*
     * **Strict Backbone Key Check:** Download the pinned `.safetensors` file via `huggingface_hub.hf_hub_download(repo_id=..., filename=..., revision=...)` (with `token=os.environ.get("HF_TOKEN")` if `requires_hf_token`), instantiate `braindecode.models.LUNA(...)` / `REVE(...)` with explicit architecture parameters from `EmbeddingsConfig`, and load weights via `safetensors.torch.load_file(...)` + `model.load_state_dict(..., strict=False)`. Filter `missing_keys` / `unexpected_keys` strictly against the known classification-head prefixes (e.g. `head.*`, `final_layer.*`, `classifier.*`); **raise `EmbeddingError` on any missing or unexpected encoder backbone key** (never silently ignore an incomplete backbone).
     * **Channel Coordinates (`chs_info` & `positions.json`):** For LUNA, map canonical `.npz` `channel_names` to standard 10–20 3D coordinates (static 32-channel DEAP 10–20 coordinate table in `eeg_luna.py` with case-insensitive lookup; raise `EmbeddingError` on unmapped channels) to build `chs_info`. For REVE, download `positions.json` from the pinned `brain-bzh/reve-positions` repo (`positions_revision`), look up each canonical `channel_names` entry case-insensitively (raising `EmbeddingError` if any channel is missing), and pass the resulting `(B, C, 3)` float32 position tensor to REVE.
     * **Valid-Patch Mean Pooling:** Deterministically right-pad resampled signals to `ceil(T_out / patch_size) * patch_size` with `valid_patches = ceil(T_out / patch_size)`. If `forward(..., return_features=True)` exposes patch-level tokens `(B, P, D)` (or `(B, C, P, D)`), mask padded patches `>= valid_patches` before mean pooling into `(B, D)`. If `forward` returns only an already-pooled `(B, D)` tensor, verify during the GPU smoke step whether `LUNA`/`REVE` accepts an explicit padding mask or unpadded `T_out` and document the exact pooling path.
     * **Gated GPU Smoke Gate & Build-Phase Recording:** Execute `uv run --frozen --extra gpu samav embed eeg deap --encoder luna --synthetic --backend local --skip-cloud --skip-dvc` and the equivalent `--encoder reve` command on a GPU host during the `build` phase, and **record the verified Spike S-1 results (exact API signatures, head-key prefixes, coordinate format, and pooling path) in the Decision Table (§1.1)** before marking `P1-S08` complete.
2. **Spike S-2 — `HF_TOKEN` Remote Passthrough on Google Colab Pro (`google-colab-cli`):**
   * *What to verify if a gated checkpoint is ever used on Colab:* Confirm whether `colab exec` supports runtime env injection without persisting the token to disk or bootstrap scripts.
   * *Fallback / Degraded Mode:* `PulpBio/LUNA` and `brain-bzh/reve-base` are both currently un-gated (`gated: false`), so neither requires `HF_TOKEN` today. If a user configures a gated checkpoint (`requires_hf_token: true`) with `--backend colab`, fail fast with an actionable `EmbeddingError` directing the user to `--backend aws_spot` (which passes `--env HF_TOKEN` in-memory via SkyPilot) or `--backend local`.

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

| Path | Action | Responsibility |
| :--- | :--- | :--- |
| `pyproject.toml` | Update | Add `braindecode>=1.4.0,<3.0`, `huggingface-hub>=0.28,<3.0`, `safetensors>=0.5,<1.0`, `scipy>=1.14,<2.0` to `[project.optional-dependencies].gpu`; add `braindecode`, `huggingface_hub`, `safetensors`, `scipy` to `[[tool.mypy.overrides]]` (`ignore_missing_imports = true`). |
| `configs/config.yaml` | Update | Add `- embeddings: eeg_luna` to `defaults`. |
| `configs/embeddings/_eeg_base.yaml` | Create | Shared `EmbeddingsConfig` defaults (modality, normalization, bounds, thresholds, lock/timeout/UI caps) inherited via Hydra `defaults` to prevent config drift across encoders. |
| `configs/embeddings/eeg_luna.yaml` | Create | Inherits `_eeg_base`; overrides LUNA-specific fields (`PulpBio/LUNA`, SHA `999c1af0...`, `256 Hz`, $D=256$, `patch_size=40`, `batch_size=32`). |
| `configs/embeddings/eeg_reve.yaml` | Create | Inherits `_eeg_base`; overrides REVE-specific fields (`brain-bzh/reve-base` SHA `33841986...` + `brain-bzh/reve-positions` SHA `befa5b57...`, `200 Hz`, $D=512$, `patch_size=200`, `batch_size=16`). |
| `configs/embeddings/eeg_mock.yaml` | Create | Inherits `_eeg_base`; overrides deterministic pure-NumPy mock encoder fields (`128 Hz`, $D=64$, `patch_size=32`, `batch_size=64`, zero `torch`/network). |
| `src/samav/errors.py` | Update | Add `EmbeddingError(SamavError)`. |
| `src/samav/config/schema.py` | Update | Add `EncoderName`, `PoolingMode`, `ChannelNormMode`, `EmbeddingsConfig`, and `SamavConfig.embeddings: EmbeddingsConfig | None = None`. |
| `src/samav/compute/base.py` | Update | Add `passthrough_env_vars: tuple[str, ...] = ()` (allowlisted `{"HF_TOKEN"}`) to `ComputeJobSpec`. |
| `src/samav/compute/aws_spot.py` | Update | Forward allowlisted `spec.passthrough_env_vars` via `--env <VAR>` CLI flag (never writing secret values to `task.yaml` or logs). |
| `src/samav/embeddings/__init__.py` | Create | Re-export torch-free public symbols (`EEGEncoder`, `EncoderMetadata`, `EmbeddingAuditReport`, `EmbeddingVerificationResult`, `MockEEGEncoder`, `run_eeg_embedding_pipeline`, `verify_eeg_embeddings`). |
| `src/samav/embeddings/base.py` | Create | Torch-free `EEGEncoder` Protocol, `EEGEncoderFactory` helper (lazy-imports `eeg_luna`/`eeg_reve` only when requested), and strict Pydantic v2 schemas. |
| `src/samav/embeddings/eeg_mock.py` | Create | Pure-NumPy deterministic zero-weight `MockEEGEncoder` ($D=64$). |
| `src/samav/embeddings/eeg_luna.py` | Create | Frozen `LunaEncoder` adapter (`PulpBio/LUNA`, $D=256$, lazy `torch`/`braindecode`/`safetensors`/`scipy`). |
| `src/samav/embeddings/eeg_reve.py` | Create | Frozen `ReveEncoder` adapter (`brain-bzh/reve-base` + `reve-positions`, $D=512$, lazy imports + `HF_TOKEN` pre-flight). |
| `src/samav/embeddings/eeg_pipeline.py` | Create | `.embed.lock`-guarded, dual-shard subject-idempotent extraction (with shard schema/key-set resume validation), `SAMAV_COLAB_CACHE_RO` resolution, atomic merge, `embedding_audit.json`, local tracking via `samav.tracking.mlflow_client` (`mlflow_run`, `TrackedRunRequest`, `TrackingBackend`, matching `data/pipeline.py`), and remote `RunBundle` emission via `samav.compute.sync.write_run_bundle` + `samav.compute.runtime`. |
| `src/samav/embeddings/verifier.py` | Create | Read-only 5-gate integrity, provenance, key-alignment, and anti-collapse verifier. |
| `src/samav/cli/embed.py` | Create | `embed_app` Typer CLI (`samav embed eeg` and `samav embed verify`) with Rich tables & remote `ComputeJobSpec` delegation. |
| `src/samav/cli/main.py` | Update | Register `app.add_typer(embed_app, name="embed")`. |
| `src/samav/ui/app.py` | Update | Add **06 EEG Embeddings** to the Workbench landing info callout. |
| `src/samav/ui/pages/06_eeg_embeddings.py` | Create | Page 6: Cache Health/Provenance cards, 1-click extraction/dry-run trigger, L2 norm & per-dim variance Plotly diagnostics, and `@st.cache_data`-cached 2D PCA plot. |
| `dvc.yaml` | Update | Add explicit `embed_eeg_luna` (`data/embeddings/deap/eeg/luna`) and `embed_eeg_reve` (`data/embeddings/deap/eeg/reve`) stages so `sync.py::read_dvc_declared_outputs()` registers both encoders. |
| `.github/workflows/ci.yml` | Update | Add offline synthetic `samav embed eeg/verify` (`--encoder mock`) and hermetic `--data-dir "${SMOKE_TMP_DIR}"` `--backend colab`/`aws_spot` `--dry-run` smoke steps. |
| `tests/test_boundaries.py` | Update | Add AST & subprocess runtime isolation assertions for `samav.embeddings`. |
| `tests/test_eeg_embeddings.py` | Create | Offline tests for mock extraction, dual-shard idempotent resume, `--force`, config-hash invalidation, `SAMAV_COLAB_CACHE_RO`, locking, and remote `ComputeJobSpec` rendering. |
| `tests/test_eeg_verifier.py` | Create | Offline tests proving `verifier.py` catches NaN/Inf, missing/extra keys, duplicate keys, dtype/dim mismatch, `manifest_sha256` drift, low `median_dim_std`, and collapsed subjects. |
| `tests/test_ui_eeg_embeddings.py` | Create | Offline unit tests for Page 6 pure helpers (PCA projection, norm/variance aggregation, `lstat` cache tokens, empty-state handling, remote dry-run defaults). |

### 3.2 Layer & Import Isolation Rules (`tests/test_boundaries.py`)

Add the following static AST and subprocess checks to `tests/test_boundaries.py`:
1. **`src/samav/embeddings/base.py` (Pure Schema/Protocol):**
   * Forbidden imports: `torch`, `braindecode`, `huggingface_hub`, `safetensors`, `scipy`, `pyarrow`, `pandas`, `sklearn`, `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`.
   * *Note:* `numpy` / `numpy.typing` is allowed **only** inside `if TYPE_CHECKING:` (or `from __future__ import annotations` + `TYPE_CHECKING`) so `base.py` has zero runtime NumPy import overhead while keeping strict `NDArray[np.float32]` protocol typing.
2. **All `src/samav/embeddings/*.py` (Split-Agnostic, SDK-Isolated Core):**
   * Forbidden imports: `hydra`, `omegaconf`, `boto3`, `botocore`, `s3fs`, `google.cloud`, `azure`, `mlflow` (raw SDK is isolated solely to `samav.tracking._mlflow_adapter`), `streamlit`, `plotly`, `typer`, `samav.splits`, `samav.audit`, `samav.baselines`, `scripts`, `tests`.
   * Allowed internal facades: `samav.embeddings` (specifically `eeg_pipeline.py` / `verifier.py` / `eeg_{luna,reve}.py`) is explicitly allowed to import `samav.tracking.mlflow_client` (protocol-isolated tracking wrapper, matching `src/samav/data/pipeline.py` and `src/samav/compute/sync.py`) and `samav.compute.{base,runtime,sync}` (for `HardwareTelemetry`, `resolve_amp_dtype`, `write_run_bundle`, and atomic JSON helpers). This aligns with existing `samav.data` and `samav.compute` boundary rules in `tests/test_boundaries.py`.
3. **Torch-Free Core (`base.py`, `eeg_mock.py`, `eeg_pipeline.py`, `verifier.py`, `__init__.py`):**
   * Forbidden imports: `torch`, `braindecode`, `huggingface_hub`, `safetensors`, `scipy`.
4. **No Unsafe Deserialization / Remote Code Execution (`src/samav/embeddings/*.py`):**
   * Static AST/text check asserting `trust_remote_code` and `weights_only=False` never appear in `src/samav/embeddings/`.
5. **Subprocess Runtime Isolation Probe:**
   * Verify `import sys, samav.embeddings.base, samav.embeddings.eeg_mock, samav.embeddings.eeg_pipeline, samav.embeddings.verifier, samav.cli.main` leaves `torch`, `braindecode`, `huggingface_hub`, `safetensors`, `scipy`, `mlflow`, `boto3`, `streamlit`, and `plotly` absent from `sys.modules`.

---

## 4. Configuration & Explicit Data Contracts

### 4.1 Hydra Encoder Configs (`configs/embeddings/`)

Shared defaults live in `configs/embeddings/_eeg_base.yaml` and are inherited via Hydra `defaults` by each encoder file so the shared bounds/thresholds cannot drift across encoders.

#### `configs/embeddings/_eeg_base.yaml`
```yaml
modality: eeg
positions_repo_id: null
positions_revision: null
requires_hf_token: false
model_embed_dim: null
model_num_queries: null
model_depth: null
pooling_mode: mean
channel_norm: zscore
zscore_eps: 1.0e-6
expected_eeg_channels: 32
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

#### `configs/embeddings/eeg_luna.yaml`
```yaml
defaults:
  - _eeg_base
  - _self_

encoder_name: luna
repo_id: PulpBio/LUNA
checkpoint_revision: "999c1af0fd6fbfb43ed47169c61fe9faa49cfe9f"
checkpoint_filename: LUNA_base.safetensors
embedding_dim: 256
target_sample_rate_hz: 256
patch_size: 40
model_embed_dim: 64
model_num_queries: 4
model_depth: 8
batch_size: 32
```

#### `configs/embeddings/eeg_reve.yaml`
```yaml
defaults:
  - _eeg_base
  - _self_

encoder_name: reve
repo_id: brain-bzh/reve-base
checkpoint_revision: "33841986f6cc1438d9dcdbca5a2137d60f6007d9"
checkpoint_filename: model.safetensors
positions_repo_id: brain-bzh/reve-positions
positions_revision: "befa5b57a455b77cf302daf610c2e9ed8140bace"
embedding_dim: 512
target_sample_rate_hz: 200
patch_size: 200
model_embed_dim: 512
batch_size: 16
```

#### `configs/embeddings/eeg_mock.yaml`
```yaml
defaults:
  - _eeg_base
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

### 4.2 Pydantic Configuration Schema (`src/samav/config/schema.py`)

Add type aliases and `EmbeddingsConfig` (with `strict=True, extra="forbid", frozen=True, validate_default=True`):
* `EncoderName = Literal["luna", "reve", "mock"]`
* `PoolingMode = Literal["mean"]`
* `ChannelNormMode = Literal["zscore", "none"]`
* `HF_COMMIT_SHA_PATTERN: Final[str] = r"^[0-9a-f]{40}$"`
* `HF_REPO_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"`
* `EmbeddingsConfig` invariants (`@model_validator(mode="after")`):
  1. `stale_lock_ttl_seconds >= lock_timeout_seconds`.
  2. `_validate_safe_rel_posix_path()` on `embeddings_subdir` and `synthetic_embeddings_subdir`; both must be distinct.
  3. If `encoder_name == "mock"`: `repo_id`, `checkpoint_revision`, `checkpoint_filename`, `positions_repo_id`, `positions_revision` must all be `None`, and `requires_hf_token` must be `False`.
  4. If `encoder_name in {"luna", "reve"}`: `repo_id` must match `HF_REPO_ID_PATTERN`, `checkpoint_revision` must match `HF_COMMIT_SHA_PATTERN` (strict 40-char lowercase hex), and `checkpoint_filename` must be a safe basename (`SAFE_IDENTIFIER_PATTERN`, ending with `.safetensors`).
  5. If `encoder_name == "reve"`: `positions_repo_id` must match `HF_REPO_ID_PATTERN` and `positions_revision` must match `HF_COMMIT_SHA_PATTERN`.
  6. If `encoder_name == "luna"`: `model_embed_dim`, `model_num_queries`, and `model_depth` must be positive ints, and `model_embed_dim * model_num_queries == embedding_dim`.
* Add `embeddings: EmbeddingsConfig | None = None` to `SamavConfig`.

### 4.3 Protocol & Persisted Artifact Schemas (`src/samav/embeddings/base.py`)

1. **`EncoderMetadata` (Pydantic v2, `strict=True, extra="forbid", frozen=True`):**
   * `encoder_name: EncoderName`, `modality: Literal["eeg"] = "eeg"`, `repo_id: str | None`, `checkpoint_revision: str | None`, `positions_repo_id: str | None`, `positions_revision: str | None`, `embedding_dim: int = Field(ge=1)`, `target_sample_rate_hz: int = Field(ge=1)`, `patch_size: int = Field(ge=1)`, `pooling_mode: PoolingMode`, `channel_norm: ChannelNormMode`.
2. **`EEGEncoder(Protocol)`:**
   ```python
   class EEGEncoder(Protocol):
       def metadata(self) -> EncoderMetadata: ...
       def load_weights(self) -> None: ...
       def preprocess(
           self,
           eeg_signals: NDArray[np.float32],
           sample_rate_hz: int,
           channel_names: tuple[str, ...],
       ) -> NDArray[np.float32]: ...
       def encode_batch(
           self,
           preprocessed_batch: NDArray[np.float32],
           channel_names: tuple[str, ...],
       ) -> NDArray[np.float32]: ...
   ```
   * Shape contract: `eeg_signals` has shape `(B, C, T_in)` (`float32`), `preprocess()` returns `(B, C, T_out)` (`float32`), `encode_batch()` returns `(B, D)` (`float32`, C-contiguous, finite).
3. **`ShardCheckpointMeta` (`shards/<subject_id>.meta.json`):**
   * `schema_version: Literal["1.0"] = "1.0"`, `dataset: str`, `subject_id: str`, `encoder_name: EncoderName`, `encoder_config_hash: str` (64-char hex), `manifest_sha256: str` (64-char hex), `embedding_dim: int`, `window_count: int`, `baseline_count: int`, `generated_at_utc: str`.
4. **`SubjectNormSummary`:**
   * `subject_id: str`, `window_count: int`, `baseline_count: int`, `window_l2_norm_mean: float`, `window_l2_norm_std: float`, `baseline_l2_norm_mean: float`, `window_max_dim_std: float`, `baseline_max_dim_std: float`, `baseline_window_centroid_cosine: float`, `baseline_window_norm_ratio: float`.
5. **`EmbeddingAuditReport` (`embedding_audit.json`):**
   * Provenance: `schema_version: Literal["1.0"] = "1.0"`, `dataset: str`, `modality: Literal["eeg"] = "eeg"`, `is_synthetic: bool`, `generated_at_utc: str`, `git_sha: str`, `config_hash: str`, `encoder_config_hash: str`, `manifest_sha256: str`, `window_ids_sha256: str`.
   * Encoder metadata: `encoder_name: EncoderName`, `repo_id: str | None`, `checkpoint_revision: str | None`, `positions_repo_id: str | None`, `positions_revision: str | None`, `embedding_dim: int`, `target_sample_rate_hz: int`, `pooling_mode: PoolingMode`.
   * Completeness & Hygiene: `expected_subjects: int`, `actual_subjects: int`, `expected_windows: int`, `actual_windows: int`, `expected_baselines: int`, `actual_baselines: int`, `window_nan_inf_count: int`, `baseline_nan_inf_count: int`.
   * Anti-collapse, Norm Sanity & P1-S10 Distribution Diagnostics: `window_median_dim_std: float`, `baseline_median_dim_std: float`, `min_median_dim_std: float`, `constant_subject_count: int`, `collapsed_subjects: tuple[str, ...]`, `window_min_l2_norm: float`, `window_l2_norm_mean: float`, `window_l2_norm_std: float`, `baseline_min_l2_norm: float`, `baseline_l2_norm_mean: float`, `baseline_l2_norm_std: float`, `baseline_window_centroid_cosine_mean: float`, `baseline_window_norm_ratio_mean: float`, `subject_summaries: tuple[SubjectNormSummary, ...]`.
   * Telemetry & Lineage: `backend: ComputeBackendName`, `hardware_telemetry: HardwareTelemetry`, `total_subjects: int`, `computed_subjects: int`, `skipped_subjects: int`, `elapsed_sec: float`, `windows_per_sec: float`, `dvc_status: DvcStatus`, `mlflow_run_id: str | None = None`.
   * Verdict: `passed: bool`, `errors: tuple[str, ...] = ()`, `warnings: tuple[str, ...] = ()`.
6. **`EmbeddingVerificationResult`:**
   * `passed: bool`, `embeddings_dir: StrictPath`, `audit_report: EmbeddingAuditReport | None = None`, `errors: tuple[str, ...] = ()`, `warnings: tuple[str, ...] = ()`.

### 4.4 Parquet Output Schemas (Exact Column Order, Types & Sort Order)

1. **`window_embeddings.parquet`**
   * Columns: `window_id` (`pa.int64()`, non-null, unique PK), `subject_id` (`pa.string()`, non-null), `trial_idx` (`pa.int64()`, non-null), `window_idx` (`pa.int64()`, non-null), `emb_0` .. `emb_{D-1}` (`pa.float32()`, non-null, finite).
   * Deterministic sort order: `window_id` ascending.
   * Row count: exact match to `manifest.parquet` (`5,120` full DEAP; `160 * N_subj` synthetic).
2. **`baseline_embeddings.parquet`**
   * Columns: `subject_id` (`pa.string()`, non-null), `trial_idx` (`pa.int64()`, non-null), `emb_0` .. `emb_{D-1}` (`pa.float32()`, non-null, finite).
   * Deterministic sort order: `(subject_id, trial_idx)` ascending.
   * Row count: exact match to unique `(subject_id, trial_idx)` pairs in `manifest.parquet` (`1,280` full DEAP; `40 * N_subj` synthetic).

---

## 5. Module-by-Module Design

### 5.1 Deterministic Pure-NumPy Mock Encoder (`src/samav/embeddings/eeg_mock.py`)

* Zero `torch`, `scipy`, or network imports.
* `preprocess()`: validates finite 3D `float32` array `(B, C, T)` with `len(channel_names) == C`; applies segment-local channel z-scoring `(x - mean_t) / max(std_t, zscore_eps)` when `channel_norm == "zscore"`.
* `encode_batch()`: computes a deterministic, fixed-seed (`np.random.default_rng(0x5A4D4156)`) linear projection of segment-local per-channel summary statistics (channel mean, std, RMS, lag-1 autocorrelation, and 4 deterministic FFT log-band energies computed via `np.fft.rfft`) into `float32[B, D]`.
  * *Why:* Produces realistic, non-collapsed, subject-separable embeddings for both `30 s` windows and `3 s` baselines of identical dimension `D=64`, passes all FR-3 anti-collapse and L2 norm gates on synthetic DEAP, and is 100% deterministic across OS/CPU architectures.

### 5.2 Frozen Foundation Adapters (`eeg_luna.py` & `eeg_reve.py`)

* **Lazy Imports:** `torch`, `braindecode`, `huggingface_hub`, `safetensors`, and `scipy.signal` are imported exclusively inside `load_weights()`, `preprocess()`, and `encode_batch()`.
* **Resampling (`preprocess()`):** When `sample_rate_hz != cfg.target_sample_rate_hz`, compute `g = math.gcd(target_sr, sample_rate_hz)`, `up = target_sr // g`, `down = sample_rate_hz // g`, and apply `scipy.signal.resample_poly(x, up=up, down=down, axis=-1)` on `float64` then cast back to `float32`. Then apply segment-local channel z-scoring `(x - mean_t) / max(std_t, zscore_eps)`.
* **Patch Alignment:** If `T_out % patch_size != 0`, deterministically right-pad with zeros to `ceil(T_out / patch_size) * patch_size`, tracking `valid_patches = ceil(T_out / patch_size)` so temporal `mean` pooling averages strictly over valid patches (zero dilution from padding).
* **Safe Weight Loading & Frozen Inference:**
  * Pre-flight check: if `cfg.requires_hf_token` and not `os.environ.get("HF_TOKEN", "").strip()`, raise `EmbeddingError` with clear instructions to accept HuggingFace gated repo access and export `HF_TOKEN`. Never log or persist `HF_TOKEN`.
  * Load weights strictly via `safetensors` (`braindecode.models.LUNA` / `REVE` + `huggingface_hub.hf_hub_download(..., revision=cfg.checkpoint_revision)`). Never use `trust_remote_code=True` or `weights_only=False`.
  * Immediately call `model.eval()`, `for p in model.parameters(): p.requires_grad_(False)`, and move to `cuda:0` if available else `cpu`.
  * Run `encode_batch()` inside `torch.inference_mode()` and `torch.autocast(device_type=device_type, dtype=amp_torch_dtype, enabled=(device_type == "cuda"))`, using `resolve_amp_dtype()` from `src/samav/compute/runtime.py`. Cast final pooled tensor to contiguous `np.float32` on CPU and verify `np.all(np.isfinite(out))`.

### 5.3 Subject-Idempotent Extraction Pipeline (`src/samav/embeddings/eeg_pipeline.py`)

1. **Input Resolution (`resolve_processed_dir()`):**
   * Precedence: explicit `request.processed_dir` > `SAMAV_COLAB_CACHE_RO` (when non-synthetic and env var is set: check `$SAMAV_COLAB_CACHE_RO/processed/<dataset>`, then `$SAMAV_COLAB_CACHE_RO/<dataset>`) > `data_dir / (synthetic_processed_subdir if synthetic else processed_subdir)`.
   * Validate non-symlink, bounded `manifest.parquet` (`max_manifest_bytes`), compute `manifest_sha256` and `window_ids_sha256`.
2. **Output Directory & Locking:**
   * Output dir: `embeddings_dir or (data_dir / (synthetic_embeddings_subdir if synthetic else embeddings_subdir) / dataset / "eeg" / encoder_name)`.
   * Acquire `.embed.lock` via `pipeline_lock(..., error_cls=EmbeddingError)`.
3. **`encoder_config_hash` (Idempotency Key):**
   * Deterministic SHA-256 over encoder-affecting fields: `modality`, `encoder_name`, `repo_id`, `checkpoint_revision`, `checkpoint_filename`, `positions_repo_id`, `positions_revision`, `embedding_dim`, `target_sample_rate_hz`, `patch_size`, `model_embed_dim`, `model_num_queries`, `model_depth`, `pooling_mode`, `channel_norm`, `zscore_eps`.
4. **Per-Subject Dual-Shard Loop (Sorted by `subject_id`):**
   * Check `shards/<sid>_windows.parquet`, `shards/<sid>_baselines.parquet`, and `shards/<sid>.meta.json`.
   * If `not force` and all 3 exist, are non-symlinks within `max_parquet_bytes`/`max_audit_json_bytes`, and:
     1. `meta.encoder_config_hash == encoder_config_hash`, `meta.manifest_sha256 == manifest_sha256`, and `meta.embedding_dim == cfg.embedding_dim`;
     2. Both shard Parquet files pass schema validation (exact `emb_0..emb_{D-1}` column names and `pa.float32()` dtype, matching `cfg.embedding_dim`); and
     3. Shard key sets match the live manifest for `<sid>` (exact `window_id` set with zero duplicates for `<sid>_windows.parquet`, and exact `(subject_id, trial_idx)` set with zero duplicates for `<sid>_baselines.parquet`):
     skip inference (`skipped_subjects += 1`).
   * On any metadata, schema, key-set, or read mismatch (e.g. a corrupted-but-correct-length shard), log a warning and recompute only `<sid>` rather than failing the merge.
   * Otherwise:
     * Lazily call `encoder.load_weights()` once on the first subject that actually needs computation (so a 100% cache-hit resume never loads model weights or hits HuggingFace!).
     * Validate and load `signals/<sid>.npz` (non-symlink, `<= max_npz_bytes`, path containment inside `processed_dir`).
     * Select channels where `channel_modalities == "eeg"`; assert non-empty, matches `expected_eeg_channels` (if set), and all EEG values are finite.
     * Slice all trial windows `[trial_idx, eeg_idx, start_sample:end_sample]` and all unique `(subject_id, trial_idx)` pre-trial baselines `[trial_idx, eeg_idx, 0:baseline_end_sample]` (validating `baseline_end_sample > 0` and slice bounds against `signals.shape[2]`).
     * Process windows and baselines in bounded batches of `cfg.batch_size` through `encoder.preprocess()` -> `encoder.encode_batch()`.
     * Atomically write `shards/<sid>_windows.parquet`, `shards/<sid>_baselines.parquet`, and `shards/<sid>.meta.json` via `.tmp` + `os.replace()`.
5. **Deterministic Merge, Verification, MLflow & `RunBundle`:**
   * Concatenate all subject shards, sort windows by `window_id` asc and baselines by `(subject_id, trial_idx)` asc, and atomically write `window_embeddings.parquet` and `baseline_embeddings.parquet`.
   * Run `verify_eeg_embeddings()` in-memory / on merged outputs to populate `EmbeddingAuditReport` (including `hardware_telemetry`, `elapsed_sec`, `windows_per_sec`, `dvc_status`). Atomically write `embedding_audit.json`. Fail with `EmbeddingError` if `not report.passed`.
   * If `not skip_cloud` (local run): log params, scalar metrics, and `embedding_audit.json` (never Parquet files) to `dev` MLflow exclusively via `samav.tracking.mlflow_client.mlflow_run(TrackedRunRequest(...))` under `embeddings_cfg.mlflow_experiment_name` (`samav-embeddings`) — never importing the raw `mlflow` SDK — and atomically backfill `mlflow_run_id` into `embedding_audit.json`.
   * If `request.emit_run_bundle`: atomically write `data/compute/runs/<bundle_id>/run_bundle.json` via `samav.compute.sync.write_run_bundle()` (using `SAMAV_BUNDLE_ID` or generated safe ID) with `mlflow_experiment_name = embeddings_cfg.mlflow_experiment_name`, `artifact_rel_paths = (rel_audit_json,)`, `dvc_targets = request.bundle_dvc_targets`, and bounded scalar params/metrics.

### 5.4 Integrity & Anti-Collapse Verifier (`src/samav/embeddings/verifier.py`)

`verify_eeg_embeddings()` is strictly read-only and checks all 5 FR-3 gates:
1. **File Safety & Bounds:** Reject symlinks and oversize files (`max_parquet_bytes`, `max_manifest_bytes`, `max_audit_json_bytes`) for `manifest.parquet`, `window_embeddings.parquet`, `baseline_embeddings.parquet`, and `embedding_audit.json`.
2. **Schema, Dtype, Key & Provenance Completeness:**
   * Exact column names & `pa.float32()` types for `emb_0..emb_{D-1}` in both Parquet files.
   * Zero duplicate `window_id` values; exact 1:1 set + sort-order match with `manifest.parquet` `window_id`s.
   * Zero duplicate `(subject_id, trial_idx)` pairs in `baseline_embeddings.parquet`; exact 1:1 set + sort-order match with unique `(subject_id, trial_idx)` pairs in `manifest.parquet`.
   * `manifest_sha256` and `window_ids_sha256` in `embedding_audit.json` match live `manifest.parquet`.
   * When `strict_full=True` or `not is_synthetic`: assert `actual_subjects == dataset_cfg.expected_subjects`, `actual_windows == expected_windows`, and `actual_baselines == expected_subjects * expected_trials_per_subject`.
3. **Numerical Hygiene:** Zero `NaN`/`Inf` values in both window and baseline embedding matrices.
4. **Anti-Collapse Gate:**
   * `window_median_dim_std > cfg.min_median_dim_std` and `baseline_median_dim_std > cfg.min_median_dim_std`.
   * For every `subject_id`, compute both `window_max_dim_std = float(np.max(np.std(subj_windows, axis=0)))` and `baseline_max_dim_std = float(np.max(np.std(subj_baselines, axis=0)))`; require **both** `> cfg.subject_collapse_std_eps` (`constant_subject_count == 0`, recording any subject collapsed in either windows or baselines in `collapsed_subjects`).
5. **Norm Sanity, Distribution Diagnostics & Telemetry:**
   * Every row's L2 norm $\|z\|_2$ is finite and strictly `> cfg.min_l2_norm_eps` (`1.0e-6`) for both windows and baselines.
   * Compute per-subject `baseline_window_centroid_cosine` (cosine similarity between subject's mean baseline embedding and mean window embedding) and `baseline_window_norm_ratio` (`baseline_l2_norm_mean / window_l2_norm_mean`) plus dataset-level means on `EmbeddingAuditReport` as diagnostic inputs for **P1-S10** (see Decision D-8).
   * `elapsed_sec > 0.0`, `windows_per_sec >= 0.0`, valid `HardwareTelemetry`.

### 5.5 Unified CLI (`src/samav/cli/embed.py` & `src/samav/cli/main.py`)

1. **`samav embed eeg <dataset>`:**
   * Options: `--encoder luna|reve|mock`, `--backend local|colab|aws_spot`, `--synthetic`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `-o/--override`.
   * Loads Hydra config with `embeddings=eeg_<encoder>` + `dataset=<dataset>` + user overrides.
   * Pre-flight validates `HF_TOKEN` when `embeddings_cfg.requires_hf_token=True` (before spinning up any remote GPU!).
   * **`--backend local`:** Runs `run_eeg_embedding_pipeline()` (or prints a validated dry-run summary table without writing files when `--dry-run=True`) and prints a Rich summary table.
   * **`--backend colab` or `aws_spot`:**
     * Resolves profile via `resolve_compute_profile(cfg, backend=backend)`. On `colab` (non-synthetic), sets `mount_gdrive_ro=True` on the profile (validating `gdrive_cache_dir` is set; defaults to `/content/drive/MyDrive/samav_cache` in `configs/compute/colab_gpu.yaml`). Both `--backend colab --dry-run` and `--backend aws_spot --dry-run` execute 100% offline without cloud credentials or Terraform outputs (`AwsSpotBackend` uses built-in dry-run bucket/KMS placeholders).
     * Builds inner safe command:
       `uv run --frozen --extra gpu samav embed eeg <dataset> --encoder <encoder> --backend local --skip-cloud --skip-dvc --emit-bundle [--bundle-dvc-target data/embeddings/<dataset>/eeg/<encoder>] [--synthetic] [--force]`
     * Sets `output_rel_paths` strictly to the 3 merged files under `[synthetic/]embeddings/<dataset>/eeg/<encoder>/` (`window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json` — **never** `shards/`).
     * Sets `dvc_pull_targets=(f"data/processed/{dataset}",)` on `aws_spot` (non-synthetic); sets `--bundle-dvc-target` / `dvc_targets=(f"data/embeddings/{dataset}/eeg/{encoder}",)` **only** when `not synthetic and not skip_dvc and encoder in {"luna", "reve"}` (matching the explicit `embed_eeg_luna` and `embed_eeg_reve` `dvc.yaml` stages; `--encoder mock` is CI/dev-only and never emits a DVC target).
     * Sets `passthrough_env_vars=("HF_TOKEN",)` iff `embeddings_cfg.requires_hf_token=True` (for `aws_spot`; fails fast on `colab` per Spike S-2).
     * Submits via `ComputeBackend.submit(spec, dry_run=dry_run)`.
2. **`samav embed verify <dataset>`:**
   * Options: `--modality eeg`, `--encoder luna|reve|mock`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `--format text|json`.
   * Runs `verify_eeg_embeddings()`, renders Rich table or canonical JSON, exits `0` (pass) or `1` (fail).

### 5.6 SAMAV Workbench UI — Page 6 (`src/samav/ui/pages/06_eeg_embeddings.py`)

* **UI State Lifecycle:**
  * Initialize `st.session_state` keys (`embed_last_context`, `embed_last_error`, `embed_last_banner`, `embed_last_dry_run_spec`) before reading.
  * Context key = `(dataset, synthetic, encoder_name, backend)`. On any context switch, clear `embed_last_error`, `embed_last_banner`, and `embed_last_dry_run_spec` so stale messages never bleed across encoders or modes.
  * Process button clicks (**Extract & Verify EEG Embeddings**) *before* rendering health cards and charts so fresh outputs appear immediately on the same rerun.
  * Default `Dry-run` checkbox to `True` whenever `backend in {"colab", "aws_spot"}` (matching Page 5 cost safety) and `False` for `local`.
* **Bounded Local Execution & `[gpu]`-Free UI Guarantee:**
  * Page 6 imports only torch-free `samav.embeddings` public APIs and runs cleanly in CPU-only / lean UI environments without `[gpu]` installed.
  * When `backend == "local"`: in-process UI extraction (`run_eeg_embedding_pipeline()`) is restricted exclusively to `encoder_name == "mock"` (fast, bounded CPU run) so a heavyweight GPU encoder load never freezes the Streamlit session.
  * When `backend == "local"` and `encoder_name in {"luna", "reve"}`: block in-process execution and display an actionable error/callout showing the exact CLI command (`uv run --frozen --extra gpu samav embed eeg <dataset> --encoder <encoder> --backend local ...`). Probe `importlib.util.find_spec("torch")` / `find_spec("braindecode")` (without importing them) so if `[gpu]` extras are absent, the message explicitly advises installing `[gpu]` for local CLI runs or switching the UI backend selector to `colab` / `aws_spot`.
* **Cached Data Loaders (`@st.cache_data(max_entries=8, ttl=60, show_spinner=False)`):**
  * Cache verification results and 2D PCA projections keyed by `lstat()` tokens `(is_symlink, mtime_ns, size)` on `window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json`, and `manifest.parquet`.
  * Deterministic `PCA(n_components=2, random_state=cfg.seed)` fit on window embeddings joined with `manifest.parquet` on `window_id`; return `(pc1, pc2, subject_id, quadrant, explained_variance_ratio)`.
* **Visualizations & Empty States:**
  * Missing cache renders an informative `st.info(...)` empty-state banner with the exact CLI command and sidebar trigger hint.
  * Health & Provenance KPI cards: Overall Gate, Windows Cached, Baselines Cached, Numerical Hygiene, Anti-Collapse (`window_median_dim_std` / `constant_subject_count`), Encoder + 7-char Revision SHA, Hardware/AMP dtype, and DVC/MLflow sync status.
  * Plotly charts: (1) Subject-grouped L2 norm box/bar chart across `subject_id`, (2) Per-dimension std histogram with vertical threshold line at `min_median_dim_std`, (3) Interactive 2D PCA scatter plot with radio toggle (`subject_id` vs. `quadrant`) and axis labels showing `PC1 (xx.x%)` / `PC2 (xx.x%)`.
  * Escape any untrusted strings in UI text/banners (no `unsafe_allow_html=True`).

---

## 6. Security, Concurrency, Bounds & Zero-Manual-Lookup

* **Supply-Chain & Deserialization Safety:** Pin 40-char lowercase hex HuggingFace commit SHAs in YAML; load `.safetensors` exclusively; forbid `trust_remote_code=True` and `weights_only=False` (enforced by AST test).
* **Secret Hygiene (`HF_TOKEN`):** Pre-flight checked in memory; forwarded only via in-memory process env (`--env HF_TOKEN` on SkyPilot); never written to Hydra configs, SkyPilot YAML, bootstrap scripts, logs, `run_bundle.json`, `embedding_audit.json`, or MLflow params/tags.
* **Path & Symlink Defenses:** Reject symlinks and path traversals (`..`, absolute paths) on `processed_dir`, `manifest.parquet`, `signals/*.npz`, `embeddings_dir`, `shards/*`, and `embedding_audit.json`. Enforce `max_parquet_bytes`, `max_manifest_bytes`, `max_audit_json_bytes`, `max_npz_bytes`, and `max_windows` before reading into memory.
* **Concurrency & Atomic Writes:** Exclusive `.embed.lock` via `pipeline_lock()` with stale-lock recovery (`lock_timeout_seconds`, `stale_lock_ttl_seconds`); all Parquet shards, `.meta.json`, merged Parquet tables, `embedding_audit.json`, and `run_bundle.json` written via sibling `.tmp` + `os.replace()`.
* **Zero-Manual-Lookup Check:** No new manual cloud lookups or remote `.env` edits are introduced. Remote `aws_spot` execution reuses `P1-S07`'s Terraform-output auto-resolution (`read_terraform_outputs()`); `colab` auto-resolves `$SAMAV_COLAB_CACHE_RO` inside `eeg_pipeline.py`; `dvc.yaml` declaratively registers `embed_eeg_luna` (`data/embeddings/deap/eeg/luna`) and `embed_eeg_reve` (`data/embeddings/deap/eeg/reve`) for automatic `RunBundle` DVC push.

---

## 7. Testability & Verification Plan

### 7.1 Offline Test Suites (Zero Live Network, Zero Cloud Credentials, Zero GPU Spend)

1. **`tests/test_eeg_embeddings.py`:**
   * End-to-end synthetic 4-subject DEAP extraction with `MockEEGEncoder`: verifies `window_embeddings.parquet` (`640` rows, `float32`, `D=64`, sorted `window_id`), `baseline_embeddings.parquet` (`160` rows, deduplicated `(subject_id, trial_idx)`), and `embedding_audit.json`.
   * Dual-shard idempotent resume: second run skips all 4 subjects (`skipped_subjects == 4, computed_subjects == 0`) without invoking `load_weights()` or `encode_batch()`.
   * Partial crash recovery: deleting 1 subject's baseline shard causes only that 1 subject to recompute (`computed_subjects == 1, skipped_subjects == 3`); corrupting 1 subject's shard schema (wrong dtype/dim) or `window_id` key set while keeping the same row count also triggers recomputation of only that 1 subject on resume.
   * `--force` and config-hash change both trigger full recomputation.
   * `SAMAV_COLAB_CACHE_RO` read-only cache resolution fallback.
   * `.embed.lock` contention raises `EmbeddingError`.
   * Remote `ComputeJobSpec` rendering for `--backend colab --dry-run` and `--backend aws_spot --dry-run` (verifying `output_rel_paths` excludes `shards/`, `mount_gdrive_ro=True` on Colab non-synthetic, `dvc_pull_targets` on AWS Spot, `HF_TOKEN` pre-flight check + zero secret leakage into rendered YAML, and that `read_dvc_declared_outputs()` registers both `data/embeddings/deap/eeg/luna` and `data/embeddings/deap/eeg/reve` while `--encoder mock` emits no undeclared DVC target).
   * `MAX_RUN_PARAMS` drift guard: loads `SamavConfig` with each encoder config (`eeg_luna`, `eeg_reve`, `eeg_mock`), flattens via `_flatten_mapping()` plus bundle summary params, and asserts total count `<= MAX_RUN_PARAMS` (`256`).
   * `EmbeddingsConfig` validation tests: rejects non-40-char SHA, non-`.safetensors` filename, colliding `embeddings_subdir` vs. `synthetic_embeddings_subdir`, and `stale_lock_ttl_seconds < lock_timeout_seconds`.
2. **`tests/test_eeg_verifier.py`:**
   * Valid synthetic cache passes (`passed=True`, exit code `0`) and populates `baseline_window_centroid_cosine_mean` / `baseline_window_norm_ratio_mean`.
   * Proves `verifier.py` fails (`passed=False`, exit code `1`) on: injected `NaN` in windows, injected `Inf` in baselines, missing `window_id`, extra `window_id`, duplicate `window_id`, missing `(subject_id, trial_idx)` baseline, wrong embedding dtype (`float64`), wrong embedding dim, `manifest_sha256` drift, low `median_dim_std`, constant-vector collapsed window subject, constant-vector collapsed baseline subject, sub-epsilon L2 norm row (`<= min_l2_norm_eps`), and symlinked Parquet file.
3. **`tests/test_ui_eeg_embeddings.py`:**
   * Pure helper unit tests for `06_eeg_embeddings.py`: 2D PCA projection determinism & explained-variance ratios, `lstat` cache token invalidation, subject norm/variance aggregation, remote dry-run default (`True` for `colab`/`aws_spot`, `False` for `local`), local `luna`/`reve` in-process execution guard with actionable CLI + missing-`[gpu]` message, and empty-state rendering when cache is absent.
4. **`tests/test_boundaries.py`:**
   * AST isolation rules for `samav.embeddings` + subprocess runtime probe confirming zero `torch`/`braindecode`/`huggingface_hub`/`safetensors`/`scipy`/`mlflow`/`boto3`/`streamlit` import on core + CLI load.

### 7.2 Exact Quality-Gate & CI Verification Commands

Copied verbatim from `.github/workflows/ci.yml`:

```bash
# Lockfile & dependency sync (CPU CI — no [gpu])
uv lock --check
uv sync --frozen --group ui --group biosignal

# Formatting, linting, strict typing & full test suite
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest

# Offline synthetic P1-S08 CI smoke checks (added to .github/workflows/ci.yml)
# Both remote --dry-run commands run 100% offline (zero cloud credentials, zero Terraform outputs)
# and isolate outputs inside SMOKE_TMP_DIR (matching P1-S07 ci.yml L77-83).
uv run samav data run deap --synthetic --subjects 4 --skip-cloud
uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed verify deap --modality eeg --encoder mock --synthetic --skip-dvc
SMOKE_TMP_DIR="$(mktemp -d)"
uv run samav embed eeg deap --encoder luna --backend colab --dry-run --data-dir "${SMOKE_TMP_DIR}" -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav embed eeg deap --encoder luna --backend aws_spot --dry-run --data-dir "${SMOKE_TMP_DIR}"
rm -rf "${SMOKE_TMP_DIR}"

# DVC DAG lint (with mlops group)
uv run dvc dag
uv run dvc stage list
```
