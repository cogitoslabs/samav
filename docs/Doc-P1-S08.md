# P1-S08: Frozen EEG Foundation Embedding Caching

## Overview

`P1-S08` turns raw-to-canonical **DEAP** brainwave recordings (**EEG**) into compact, reusable numerical summaries (**embeddings**) produced once by pre-trained, frozen foundation models (**LUNA** by default, **REVE** as a swappable alternative, or a fast CPU-only **Mock** for offline testing). Instead of re-running heavy neural networks on every experiment, downstream stories — **P1-S10** (resting-state baseline subtraction), **P1-S11** (Multimodal Teacher training), and **P1-S14** (MAHNOB-HCI) — read these verified Parquet caches directly.

For every recording, `P1-S08` extracts two aligned tables in a single pass:
- **`window_embeddings.parquet`**: one vector per `30 s` trial window (`5,120` rows on full DEAP; `160 * N_subj` on synthetic).
- **`baseline_embeddings.parquet`**: one deduplicated vector per `3 s` pre-trial resting snippet (`1,280` rows on full DEAP; `40 * N_subj` on synthetic).

Key guarantees:
- **Crash-safe resume:** Writes per-subject checkpoint files under `shards/` and skips valid, matching subjects on re-run.
- **Zero-leakage preprocessing:** Reads canonical `.npz` channels where `channel_modalities == "eeg"`, normalizes strictly within each segment, and isolates `--synthetic` outputs from real data.
- **Torch-lazy & supply-chain safe:** Core pipeline, verifier, `mock` encoder, CLI, and UI run without `torch` or `braindecode`. Non-mock weights are SHA-pinned `.safetensors` loaded via `braindecode` with zero `trust_remote_code` or `weights_only=False`.

### Plain-Language Glossary

| Term | Plain-English Meaning |
| :--- | :--- |
| **Embedding** | A compact list of numbers summarizing an EEG recording window so downstream models can learn from it quickly without re-reading raw waveforms. |
| **Frozen foundation model** | A large neural network already pre-trained on EEG data whose weights are locked (never updated) during feature extraction. |
| **LUNA / REVE / Mock** | The three plug-in EEG encoders: **LUNA** (default, 256-d), **REVE** (swappable, 512-d), and **Mock** (64-d pure-NumPy test encoder with no neural network or GPU required). |
| **Pre-trial baseline** | The short `3 s` resting-state segment before each trial starts, cached separately so **P1-S10** can subtract each person's resting pattern. |
| **Shard** | A per-subject checkpoint file saved under `shards/` so an interrupted run can pick up where it stopped without losing completed subjects. |
| **Anti-collapse check** | A safety check confirming the encoder outputs meaningfully varied vectors rather than near-identical constants. |
| **Dry-run (`--dry-run`)** | A free, offline preview mode that validates config and prints the execution plan without launching a GPU or writing embedding files. |
| **Safetensors** | A safe weight file format that stores tensor numbers only, preventing arbitrary code execution when loading pre-trained models. |
| **RunBundle** | A small JSON summary (`run_bundle.json`) downloaded from a remote GPU run so metrics and audit JSON can be replayed into MLflow/DVC from your laptop. |
| **DVC / MLflow** | **DVC** versions large Parquet embedding directories in S3; **MLflow** records run parameters, metrics, tags, and small audit reports. |

### Encoder Comparison

| Encoder | Config Profile | Repo / Pinned SHA | Dim (`D`) / Rate | Patch / Batch | `HF_TOKEN` | DVC Stage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`luna`** (default) | `configs/embeddings/eeg_luna.yaml` | `PulpBio/LUNA` (`999c1af...`, `LUNA_base.safetensors`) | `256` / `256 Hz` | `40` / `32` | Not required (`gated: false`) | `embed_eeg_luna` |
| **`reve`** | `configs/embeddings/eeg_reve.yaml` | `brain-bzh/reve-base` (`3384198...`, `model.safetensors`) + `brain-bzh/reve-positions` (`befa5b5...`, `positions.json`) | `512` / `200 Hz` | `200` / `16` | Not required (`gated: false`) | `embed_eeg_reve` |
| **`mock`** | `configs/embeddings/eeg_mock.yaml` | Pure-NumPy deterministic projection (no download) | `64` / `128 Hz` | `32` / `64` | Not applicable | None (CI/dev only) |

### Execution Backend Comparison

| Backend | OS Support | Input Resolution (Non-Synthetic) | Remote `--synthetic` | `HF_TOKEN` Forwarding | Output Sync |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`colab`** | Windows, WSL2, Linux, macOS | Auto-mounts Drive RO (`mount_gdrive_ro=true`, staged read-only copy capped at `4 GiB` in `/tmp/samav_cache_ro`); resolves `$SAMAV_COLAB_CACHE_RO/processed/<dataset>` then `$SAMAV_COLAB_CACHE_RO/<dataset>` | Rejected (run locally) | Blocked if `requires_hf_token=true` (use `aws_spot` or `local`) | Downloads merged files only (no `shards/`) plus `data/compute/`; replays `RunBundle` to MLflow + DVC |
| **`aws_spot`** | WSL2, Linux, macOS (live runs; `--dry-run` works on Windows PowerShell) | `dvc pull -- data/processed/<dataset>` on worker | Rejected (run locally) | Passed via `sky ... --secret HF_TOKEN` (`task.yaml` `secrets:`) — value never persisted | Downloads merged files from S3 plus `data/compute/`; replays `RunBundle` to MLflow + DVC |
| **`local`** | All OSes | `data/processed/<dataset>` (or `--processed-dir` / `$SAMAV_COLAB_CACHE_RO`) | Allowed | Reads `HF_TOKEN` directly from shell env | Direct MLflow logging (unless `--skip-cloud`); `RunBundle` optional via `--emit-bundle` |

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

No manual lookup or copy-paste of dynamic cloud IDs, ARNs, buckets, or endpoints is required. Only these external prerequisites cannot be set automatically:

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **Colab OAuth2 login** *(Colab only)* | Requires interactive browser consent tied to your Google account. | `uv tool install google-colab-cli && colab usage` |
| **Interactive terminal for Drive OAuth** *(Colab non-synthetic)* | Non-synthetic Colab runs force `mount_gdrive_ro=true`, and Colab requests Drive OAuth approval per new VM session (`ColabBackend` raises `ComputeError` if `stdin` is non-interactive). | Run live `samav embed eeg ... --backend colab` from an interactive terminal. |
| **AWS CLI / SSO credentials** *(AWS Spot only)* | User/account IAM identity cannot be stored in the repo. | `aws configure` or `aws sso login` inside WSL2 Ubuntu / POSIX shell. |
| **`skypilot-v1` `iam:PassRole` policy** *(AWS Spot `managed_job` only)* | External controller role created by SkyPilot on first managed-job launch; no automated `scripts/` helper attaches `spot_worker_passrole_policy_arn` yet. | Attach Terraform output `spot_worker_passrole_policy_arn`, **or** pass `-o compute.skypilot_mode=ephemeral_cluster` to skip the controller. |
| **`SAMAV_MLFLOW_TRACKING_URI` / MLflow tunnel** *(Optional live sync)* | Depends on whether the `dev` MLflow tunnel is open on port `5000`; `.env` is not auto-loaded. | Open `samav control-plane tunnel --env dev` (default `http://127.0.0.1:5000`), export `SAMAV_MLFLOW_TRACKING_URI`, or pass `--skip-cloud`. |
| **`HF_TOKEN`** *(Only if overriding to a gated checkpoint)* | Requires accepting the model license on HuggingFace Hub and generating a personal read token. Both default `PulpBio/LUNA` and `brain-bzh/reve-base` are currently `gated: false`. | Export `HF_TOKEN` in your local shell environment (`aws_spot` forwards it in memory via `--secret HF_TOKEN`; never write it to YAML, `.env`, or logs). |
| **`compute.gdrive_cache_dir`** *(Colab, only if non-default)* | Google Drive folder layout is user-specific (defaults to `/content/drive/MyDrive/samav_cache` in `configs/compute/colab_gpu.yaml`). | Pass `-o compute.gdrive_cache_dir=/content/drive/MyDrive/<dir>` if your Drive cache lives elsewhere. |

### 1. Initial Setup

> **Offline quick path:** You can extract, verify, and inspect embeddings in Page 6 right away using `--encoder mock --synthetic` with zero `[gpu]` packages, cloud credentials, or HuggingFace downloads.

#### Core / Offline Setup (All OSes)

`uv sync --frozen` performs an **exact** sync by default — it uninstalls any optional group or extra not listed in that command. Install all groups you need in a **single command** (or pass `--inexact` when adding one incrementally):

```powershell
# Core CLI only (no CUDA/PyTorch wheels)
uv sync --frozen

# Recommended offline setup: core + Workbench UI + DVC/MLOps in one command
uv sync --frozen --group ui --group mlops
```

Mutually exclusive single-group alternatives (run only one without `--inexact`, or add `--inexact` to keep previously installed groups):

```powershell
# UI only (removes mlops/gpu unless --inexact is passed)
uv sync --frozen --group ui

# MLOps/DVC only (removes ui/gpu unless --inexact is passed)
uv sync --frozen --group mlops
```

#### Local GPU Setup (Optional — Only for `--backend local` with `luna`/`reve` or `dvc repro`)

```bash
# Combine with --group mlops if you plan to run `dvc repro`
uv sync --frozen --extra gpu --group mlops

# Or include UI too in one command:
uv sync --frozen --extra gpu --group ui --group mlops
```

> `[gpu]` installs `torch>=2.15.0,<3.0`, `pytorch-lightning>=2.6.6,<3.0`, `braindecode>=1.4.0,<3.0`, `huggingface-hub>=0.28,<3.0`, `safetensors>=0.5,<1.0`, `scipy>=1.14,<2.0`, and (non-Windows only) `skypilot[aws]>=0.15.0,<1.0`.

#### Remote GPU Prerequisites (Colab Pro / AWS Spot)

Complete **Section 1** of [Doc-P1-S07.md](file:///E:/dev/samav/docs/Doc-P1-S07.md) once for your chosen backend:
- **Colab Pro:** `google-colab-cli` authenticated (`colab usage`) and canonical DEAP data synced to Google Drive (`compute.gdrive_cache_dir`, default `/content/drive/MyDrive/samav_cache`).
- **AWS Spot (live runs):** Run from **WSL2 Ubuntu** (`wsl -d Ubuntu`, never bare `wsl` if `docker-desktop` is default) with `UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"` so Linux and Windows do not overwrite `.venv/` or `.terraform/` on the same checkout. Authenticate AWS and apply the `dev` control plane once so `AwsSpotBackend` auto-resolves Terraform outputs.
- **MLflow sync (optional for live runs):** Commands below without `--skip-cloud` replay results to `http://127.0.0.1:5000` immediately after remote completion (`.env` is not auto-loaded). Either keep `samav control-plane tunnel --env dev` open in another terminal, or pass `--skip-cloud` (if the tunnel is closed, replay warns and queues locally).

### 2. Offline Mock Smoke Test (CI / Local CPU)

Generate the 4-subject synthetic DEAP fixture (if not already present), extract deterministic 64-d `mock` embeddings, and verify all 5 gates with zero network or GPU usage:

```powershell
# 1. Generate synthetic canonical DEAP (640 windows, 160 trial baselines)
uv run samav data run deap --synthetic --subjects 4 --skip-cloud

# 2. Validate local extraction plan without writing files
uv run samav embed eeg deap --encoder mock --synthetic --backend local --dry-run

# 3. Extract & verify embeddings (creates data/synthetic/embeddings/deap/eeg/mock/)
uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc

# 4. Run read-only verifier (text table or JSON)
uv run samav embed verify deap --modality eeg --encoder mock --synthetic --skip-dvc
uv run samav embed verify deap --modality eeg --encoder mock --synthetic --skip-dvc --format json
```

Re-running step 3 skips all 4 subjects (`4 (0/4)` under `Subjects (comp/skip)`) because dual subject shards match the active `encoder_config_hash` and `manifest_sha256`. Pass `--force` to recompute all shards.

### 3. Extracting Frozen EEG Embeddings on Colab Pro

Always render the dry-run job spec first (works 100% offline with no cloud credentials or GPU spend):

```powershell
# Dry-run: inspects remote command, Drive RO mount, and shard-free output paths
uv run samav embed eeg deap --encoder luna --backend colab --dry-run

# Override Drive cache folder if different from /content/drive/MyDrive/samav_cache
uv run samav embed eeg deap --encoder luna --backend colab --dry-run -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
```

Run live extraction on Colab Pro from an **interactive terminal** (required for per-session Google Drive OAuth approval). Keep the `dev` MLflow tunnel open, or append `--skip-cloud`:

```powershell
# With MLflow tunnel open (replays metrics, params, tags, resolved_config.yaml, and audit JSON)
uv run samav embed eeg deap --encoder luna --backend colab

# Without MLflow tunnel
uv run samav embed eeg deap --encoder luna --backend colab --skip-cloud
```

Swap `--encoder luna` for `--encoder reve` to cache 512-d REVE embeddings.

What happens automatically:
1. Sets `mount_gdrive_ro=True` so `ColabBackend` stages a read-only (`0o444`/`0o555`, capped at `4 GiB`) copy of `gdrive_cache_dir` at `/tmp/samav_cache_ro` and sets `SAMAV_COLAB_CACHE_RO`. The worker resolves `processed/deap` from there.
2. Runs `uv run --frozen --extra gpu samav embed eeg deap --encoder luna --backend local --skip-cloud --skip-dvc --emit-bundle --reported-backend colab --reported-profile colab_gpu --bundle-dvc-target data/embeddings/deap/eeg/luna`.
3. Downloads **only** `window_embeddings.parquet`, `baseline_embeddings.parquet`, and `embedding_audit.json` (intermediate `shards/` are excluded) plus `data/compute/` (`run_bundle.json`, `bootstrap.log`).
4. Auto-stops the Colab GPU, replays scalar metrics, params (`emb_encoder`, `emb_dim`, `emb_target_sr_hz`, `emb_pooling`, `emb_manifest_sha256`), tags, `resolved_config.yaml` (under artifact path `config`), and `embedding_audit.json` to `dev` MLflow (`samav-embeddings`), and pushes `data/embeddings/deap/eeg/luna` to the `dev` DVC S3 remote (unless `--skip-dvc`).

> **Note:** `--backend colab --synthetic` is intentionally rejected so you do not provision a GPU for synthetic data. If you override `embeddings.requires_hf_token=true`, Colab also fails fast — use `--backend aws_spot` or `--backend local`.

### 4. Extracting Frozen EEG Embeddings on AWS Spot

**Dry-run (all OSes, including native Windows PowerShell):** `--dry-run` runs 100% offline without `sky` or Terraform outputs (using built-in placeholder bucket/KMS values when Terraform outputs are absent):

```powershell
# Prints SkyPilot config + task YAML (verifies shards/ excluded & dvc pull target)
uv run samav embed eeg deap --encoder luna --backend aws_spot --dry-run
```

**Live run (WSL2 Ubuntu, Linux, or macOS only — requires `sky` and AWS auth):** Keep the `dev` MLflow tunnel open, or append `--skip-cloud`:

```bash
# Ephemeral cluster mode (recommended — no skypilot-v1 iam:PassRole setup required)
uv run samav embed eeg deap --encoder luna --backend aws_spot -o compute.skypilot_mode=ephemeral_cluster
uv run samav embed eeg deap --encoder reve --backend aws_spot -o compute.skypilot_mode=ephemeral_cluster

# Default managed_job mode (requires spot_worker_passrole_policy_arn attached to skypilot-v1)
uv run samav embed eeg deap --encoder luna --backend aws_spot
```

What happens automatically:
- Worker pulls canonical inputs via `uv run --frozen --group mlops dvc pull -- data/processed/deap`.
- Uploads merged outputs (never `shards/`) plus `data/compute/` (`run_bundle.json`, `bootstrap.log`) to the KMS-encrypted S3 bucket, tears down Spot resources on exit (`autostop: 10 min`, `down: true`), downloads locally, replays MLflow (`samav-embeddings`: metrics, params, tags, `resolved_config.yaml` under `config`, and `embedding_audit.json`), and pushes to DVC S3.
- If a custom config sets `requires_hf_token=true`, the CLI (`src/samav/cli/embed.py`) runs `validate_hf_token_if_required()` **even during `--dry-run`**, and `AwsSpotBackend.submit()` also validates `spec.passthrough_env_vars` before live launch. The token is forwarded in memory via SkyPilot `secrets:` / `--secret HF_TOKEN` without writing the value to `task.yaml`, logs, or `run_bundle.json`.

### 5. Extracting Locally with `[gpu]` Extras (and DVC Repro)

If your workstation has `[gpu]` installed (CUDA GPU recommended; CPU works for smoke checks):

```bash
# Direct CLI extraction (logs directly to MLflow unless --skip-cloud)
uv run --frozen --extra gpu samav embed eeg deap --encoder luna --backend local --skip-dvc

# Force recompute of all subject shards (ignoring cached shards/)
uv run --frozen --extra gpu samav embed eeg deap --encoder luna --backend local --force --skip-dvc
```

#### DVC Pipeline Stages (`dvc.yaml`)

Explicit stages are declared for both real encoders so `RunBundle` sync (`read_dvc_declared_outputs()`) validates both targets without template expansion. Note that `dvc.yaml` invokes `uv run samav embed eeg ...` **without** `--extra gpu` (relying on `uv run`'s default inexact sync to preserve already-installed extras). If you ran exact `uv sync --frozen --group mlops` earlier, `[gpu]` was removed — install both together first:

```bash
# Ensure both [gpu] and mlops are present before `dvc repro`
uv sync --frozen --extra gpu --group mlops

# Inspect DAG and stages (requires --group mlops)
uv run --no-sync dvc dag
uv run --no-sync dvc stage list

# Reproduce a single encoder stage locally (requires --extra gpu + --group mlops)
uv run --no-sync dvc repro embed_eeg_luna
uv run --no-sync dvc repro embed_eeg_reve
```

### 6. Verifying Cached Embeddings

`samav embed verify` is strictly read-only and exits `0` on pass or `1` on fail. Run `--strict-full` after real DEAP extraction to enforce full `32`-subject / `5,120`-window / `1,280`-baseline counts:

```powershell
# Real full DEAP verification
uv run samav embed verify deap --modality eeg --encoder luna --strict-full
uv run samav embed verify deap --modality eeg --encoder reve --strict-full

# Synthetic CI/local verification (skip DVC status check)
uv run samav embed verify deap --modality eeg --encoder mock --synthetic --skip-dvc --format json
```

All 5 gates checked by `verifier.py`:
1. **File safety & bounds:** Rejects symlinks and files exceeding `max_parquet_bytes`, `max_manifest_bytes`, or `max_audit_json_bytes`.
2. **Schema, keys & provenance:** Exact column names/order, `float32` embedding dtypes, zero nulls, zero duplicates, ascending sort order (`window_id` for windows; `(subject_id, trial_idx)` for baselines), exact match to `manifest.parquet` including row-level `(subject_id, trial_idx, window_idx)` agreement, and equality for all persisted provenance fields (`dataset`, `modality`, `is_synthetic`, `encoder_name`, `repo_id`, `checkpoint_revision`, `positions_repo_id`, `positions_revision`, `embedding_dim`, `target_sample_rate_hz`, `pooling_mode`, `encoder_config_hash`, `manifest_sha256`, `window_ids_sha256`).
3. **Numerical hygiene:** Zero `NaN` or `Inf` in both window and baseline embedding matrices.
4. **Anti-collapse gate:** Both `window_median_dim_std` and `baseline_median_dim_std` must exceed `min_median_dim_std` (`1.0e-4`), and every subject must exceed `subject_collapse_std_eps` (`1.0e-6`) on both windows and baselines (`constant_subject_count == 0`).
5. **Norm sanity & diagnostics:** All row L2 norms finite and `> min_l2_norm_eps` (`1.0e-6`); records per-subject L2 norms plus `baseline_window_centroid_cosine_mean` and `baseline_window_norm_ratio_mean` (for downstream **P1-S10** validation).

### 7. Using the Workbench UI (Page 6: `06 EEG Embeddings`)

Ensure the `ui` group is installed (e.g., `uv sync --frozen --group ui --group mlops`), then launch the Workbench:

```powershell
uv run samav ui
# Optional custom port:
uv run samav ui --port 8502
```

Select **06 EEG Embeddings** in the sidebar.

#### Sidebar Controls & Defaults

| Control | Options | Default | Notes |
| :--- | :--- | :--- | :--- |
| **Dataset** | `deap` | `deap` | Matches `configs/dataset/<name>.yaml`. |
| **Mode** | `Synthetic`, `Real` | `Synthetic` | Isolates `data/synthetic/embeddings/...` vs. `data/embeddings/...`. |
| **Encoder** | `luna`, `reve`, `mock` | `mock` | Switching context clears stale banners/errors and dry-run YAML. |
| **Backend** | `colab`, `aws_spot`, `local` | `local` | Switching backend resets `Dry-run` to its safe default. |
| **Dry-run (render spec / check inputs)** | Checkbox | `True` for `colab`/`aws_spot`; `False` for `local` | Cost-safety guard for remote GPU backends. |
| **Force recompute** | Checkbox | `False` | Ignores valid subject shards and recomputes all. |
| **Skip cloud (MLflow/DVC)** | Checkbox | `True` for `Synthetic`; `False` for `Real` | Skips MLflow logging and DVC targets when checked. |
| **Extract & Verify EEG Embeddings** | Primary button | — | Triggers dry-run or live run; clears Streamlit caches on local completion. |

> **Local UI Execution Policy:** In-process execution for `backend=local` is restricted to `encoder=mock` so loading heavyweight PyTorch encoders never freezes the Streamlit session. Selecting `local` + `luna` or `reve` displays the exact CLI command (and notes if `[gpu]` extras are missing) or advises switching Backend to `colab` or `aws_spot`.

#### Main Panels & Diagnostics

- **Empty state:** When `embedding_audit.json` is absent for the selected `(dataset, encoder, mode)`, shows an info banner with the exact CLI command to populate it.
- **Health & Provenance KPI cards (2 rows × 4 cards):**
  - Row 1: **Overall Gate** (`PASS`/`FAIL`), **Windows Cached**, **Baselines Cached**, **Numerical Hygiene** (`0 NaN/Inf`).
  - Row 2: **Anti-Collapse (W median std)** (hover shows collapsed subject count), **Encoder / Rev** (7-char SHA or `local-mock`), **Device / AMP**, **DVC / MLflow**.
- **Norm & Variance Diagnostics (Plotly, shown only when verification passes):**
  - **Window L2 Norm Distribution by Subject:** Box plot grouped by `subject_id` (outliers shown) to spot anomalous subject recordings.
  - **Per-Dimension Standard Deviation vs. Anti-Collapse Threshold:** Histogram with dashed red threshold line at `min_median_dim_std`.
- **Interactive 2D PCA Projection (Plotly):** Deterministic `PCA(n_components=2, random_state=seed)` fit on window embeddings joined with `manifest.parquet` (`PC1 (xx.x%)` / `PC2 (xx.x%)`), with radio toggle **`Color points by`**: `subject_id` (shows inter-subject clustering prior to **P1-S10** centering) or `quadrant`. Cached via `@st.cache_data` (TTL `60s`, invalidated by `StatToken` `(label, is_symlink, mtime_ns, size)` across 4 files: `window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json`, and `manifest.parquet`).
- **Per-Subject Norm & Baseline/Window Diagnostics (expander):** Tabular view of `window_count`, `baseline_count`, `window_l2_norm_mean`, `window_l2_norm_std`, `baseline_l2_norm_mean`, `baseline_window_centroid_cosine`, and `baseline_window_norm_ratio`.

#### CLI-Only Capabilities

Page 6 does not expose `--strict-full`, `--format json`, `--emit-bundle` / `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, standalone `--skip-dvc` (Page 6 sets `skip_dvc = skip_cloud or synthetic`), path overrides (`--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`), or Hydra `-o` overrides — use `samav embed eeg` / `samav embed verify` for those workflows.

### 8. Common Operations & Troubleshooting

#### Day-2 Operations

- **Resume after interruption:** Re-run the exact same `samav embed eeg ...` command without `--force`. Completed subjects whose dual shards + `.meta.json` pass metadata, schema, and key checks are skipped; corrupted or partial subjects are automatically recomputed.
- **Inspect remote dry-run / bundle hygiene:** Verify `window_embeddings.parquet`, `baseline_embeddings.parquet`, and `embedding_audit.json` are listed in rendered remote outputs and `shards/` is absent.
- **Hydra config overrides:** Pass `-o key=val` on `samav embed eeg`, e.g., `-o embeddings.batch_size=16`.

#### Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `UI dependencies not installed. Run: uv sync --group ui` | Exact `uv sync --frozen --group mlops` or `uv sync --frozen` uninstalled `ui`. | Run `uv sync --frozen --group ui --group mlops` (or add `--inexact`). |
| `Synthetic EEG embedding extraction is not staged on remote 'colab'/'aws_spot' workers` | `--synthetic` combined with `--backend colab` or `aws_spot`. | Run `--backend local --synthetic` (no GPU needed). |
| `Encoder 'luna' has requires_hf_token=True... not yet supported... on Colab Pro` | Custom config enables `requires_hf_token=true` with `--backend colab`. | Use `--backend aws_spot` (passes `--secret HF_TOKEN` in memory) or `--backend local`. |
| `Encoder '...' requires HF_TOKEN` | Custom gated repo configured without `HF_TOKEN` exported (checked even on `--dry-run` in the CLI). | Accept license on HuggingFace Hub and export `HF_TOKEN` in your shell before running. |
| `mount_gdrive_ro=true requires an interactive terminal` | Live non-synthetic Colab run launched with non-interactive `stdin`. | Run directly in an interactive terminal so you can approve Drive OAuth. |
| `Colab non-synthetic EEG extraction requires compute.gdrive_cache_dir` | `compute.gdrive_cache_dir` overridden to `null`. | Pass `-o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache`. |
| `In-process local extraction is disabled for encoder 'luna'` (Page 6) | `[gpu]` extras are not installed **and** Streamlit blocks in-process GPU loads. | Install `--extra gpu` and run the printed CLI command, or switch Backend to `colab`/`aws_spot`. |
| `In-process local extraction is restricted to 'mock' in the Workbench UI.` (Page 6) | `[gpu]` extras **are** installed, but Streamlit intentionally restricts local in-process extraction to `mock`. | Run the printed `uv run --frozen --extra gpu samav embed eeg ...` command in a terminal, or switch Backend to `colab`/`aws_spot`. |
| `Canonical manifest.parquet not found` (local `--dry-run`) | Canonical DEAP data not generated/staged at the resolved path. | Run `uv run samav data run deap --synthetic --subjects 4 --skip-cloud` (synthetic) or sync/pull `data/processed/deap` (real), or pass `--processed-dir`. |
| `Recomputing invalid shard for sXX` (warning log) | A subject's shard had corrupted Parquet bytes, wrong dtype/dim, or mismatched keys/metadata. | Expected self-healing behavior — only that subject is recomputed and overwritten atomically. |
| `manifest_sha256 drift` or `window_ids_sha256 drift` (`embed verify`) | `manifest.parquet` changed after embeddings were cached. | Re-run `samav embed eeg <dataset> --encoder <encoder> --force` to rebuild against the live manifest. |
| `Collapsed constant-vector subject(s) detected` or low `median_dim_std` | Flatline signal input, broken weight mapping, or incompatible encoder output. | Inspect per-subject summaries in `embedding_audit.json` / Page 6 and verify input `.npz` signals and pinned checkpoint revision. |
| `checkpoint backbone mismatch: missing=...` (`luna`/`reve`) | Downloaded `.safetensors` keys do not match Braindecode architecture (outside allowed head prefixes `head.`, `final_layer.`, `classifier.`, `fc.`). | Verify pinned `checkpoint_revision` and Braindecode compatibility (see Limitations). |
| `channel coordinate lookup failed for unmapped channels` / `positions.json missing coordinates` | Dataset EEG channel names do not match standard 10–20 lookup table (`luna`) or `positions.json` (`reve`). | Check `channel_names` in canonical `.npz` (case-insensitive matching is used). |
| `DVC status` reports `skipped` or `unavailable` | Expected when `--skip-dvc` or `--synthetic` is set, or `dvc` CLI is not installed (`--group mlops`). | Install `--group mlops` if checking real cache DVC status. |
| Active `.embed.lock` error | Another extraction process is running in the same output directory (or stale lock not yet expired). | Wait for the active job to finish; stale locks expire automatically after `stale_lock_ttl_seconds` (`3600s`). |
| `test_verifier_rejects_symlinked_parquet` skipped on Windows | Unprivileged Windows hosts disallow symlink creation. | Expected on Windows; symlink guards execute in Linux CI (`ubuntu-latest`). |
| Remote GPU step seems quiet for several minutes | `uv sync --frozen --extra gpu` and HuggingFace safetensors download buffer on remote worker startup. | Wait for remote log streaming; check `samav compute status` if exceeding `provision_timeout_seconds`. |

---

## Appendix: Architecture & Reference

### Config Profiles (`configs/embeddings/`)

Composed into `configs/config.yaml` via `defaults: [..., embeddings: eeg_luna]`:
- `_eeg_base.yaml` — Shared defaults: `modality: eeg`, `pooling_mode: mean`, `channel_norm: zscore`, `zscore_eps: 1.0e-6`, `expected_eeg_channels: 32`, `embeddings_subdir: embeddings`, `synthetic_embeddings_subdir: synthetic/embeddings`, `mlflow_experiment_name: samav-embeddings`, `min_median_dim_std: 1.0e-4`, `subject_collapse_std_eps: 1.0e-6`, `min_l2_norm_eps: 1.0e-6`, `max_parquet_bytes: 268435456`, `max_manifest_bytes: 2097152`, `max_audit_json_bytes: 1048576`, `max_npz_bytes: 209715200`, `max_windows: 65536`, `lock_timeout_seconds: 30`, `stale_lock_ttl_seconds: 3600`, `dvc_status_timeout_seconds: 15`, `ui_cache_entries: 8`.
- `eeg_luna.yaml`, `eeg_reve.yaml`, `eeg_mock.yaml` — Inherit `_eeg_base` and override encoder identifiers, 40-char lowercase hex commit SHAs, target sampling rate, patch size, architecture dimensions, and `batch_size`.

### Key Output Paths & Environment Variables

| Path / Env Var | Purpose |
| :--- | :--- |
| `data/embeddings/<dataset>/eeg/<encoder>/` | Real embedding cache (`window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json`, `shards/`, `.embed.lock`). |
| `data/synthetic/embeddings/<dataset>/eeg/<encoder>/` | Isolated synthetic embedding cache (same file layout). |
| `data/compute/runs/<bundle_id>/run_bundle.json` | Remote replay bundle emitted with `--emit-bundle` (references only `embedding_audit.json`, never bulk Parquet). |
| `SAMAV_COLAB_CACHE_RO` | Read-only staging directory (`/tmp/samav_cache_ro`) holding an OS-enforced read-only (`0o444`/`0o555`) copy of `gdrive_cache_dir` capped at `4 GiB`. Checked by `resolve_processed_dir()` for non-synthetic runs (`<root>/processed/<dataset>` then `<root>/<dataset>`). |
| `SAMAV_BUNDLE_ID` | Optional bundle ID used by `_emit_run_bundle_file()`. `AwsSpotBackend` sets it in `task.yaml` `envs:`; `ColabBackend` leaves it unset, so `eeg_pipeline.py` auto-generates `embed-eeg-<encoder>-<hex>`. |
| `SAMAV_SKIP_CLOUD` | When truthy (`1`, `true`, `yes`), disables MLflow logging and cloud sync via `resolve_skip_cloud()` and `mlflow_run()`. Honored on local CLI/UI runs and forced to `1` on remote Colab and AWS Spot workers so replay runs locally. |
| `SAMAV_MLFLOW_TRACKING_URI` | MLflow tracking URI (`configs/tracking/mlflow.yaml`, default `http://127.0.0.1:5000`; `.env` is not auto-loaded). |
| `SAMAV_ENV` | Active environment name (`configs/tracking/mlflow.yaml`, default `dev`; exported in AWS Spot `task.yaml` `envs:`). |
| `SAMAV_MLFLOW_EXPERIMENT` | Default MLflow experiment name (`configs/tracking/mlflow.yaml`, default `samav-phase1`; overridden to `samav-embeddings` by `eeg_pipeline.py` during embedding runs). |
| `SAMAV_ROOT_DIR` / `SAMAV_DATA_DIR` | Optional root and data directory overrides (`configs/paths/local.yaml`, defaults `.` and `${paths.root_dir}/data`). |
| `SAMAV_GIT_SHA` | Optional Git commit SHA override (`GITHUB_SHA` fallback in `src/samav/utils/provenance.py`). Exported on Colab and AWS Spot workers when valid. |
| `HF_TOKEN` | Only allowlisted secret in `ALLOWED_PASSTHROUGH_ENV_VARS`; validated in memory (including CLI `--dry-run`) and forwarded via SkyPilot `--secret HF_TOKEN` only when `requires_hf_token=true`. |

### Parquet Output Schemas

| File | Exact Columns & Types | Sort Order | Row Count (Full DEAP / 4-Subj Synthetic) |
| :--- | :--- | :--- | :--- |
| `window_embeddings.parquet` | `window_id` (`int64`), `subject_id` (`string`), `trial_idx` (`int64`), `window_idx` (`int64`), `emb_0`..`emb_{D-1}` (`float32`), all non-null | `window_id` asc | `5,120` / `640` |
| `baseline_embeddings.parquet` | `subject_id` (`string`), `trial_idx` (`int64`), `emb_0`..`emb_{D-1}` (`float32`), all non-null | `(subject_id, trial_idx)` asc | `1,280` / `160` |

### CLI Subcommands & Exit Codes

| Command | Key Flags | Exit Codes |
| :--- | :--- | :--- |
| `uv run samav embed eeg <dataset>` | `--encoder luna\|reve\|mock`, `--backend local\|colab\|aws_spot`, `--synthetic`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--strict-full`, `--emit-bundle`, `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `-o/--override` | `0`: pass / dry-run OK; `1`: validation, config, lock, extraction, or remote job error |
| `uv run samav embed verify <dataset>` | `--modality eeg`, `--encoder luna\|reve\|mock`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `--format text\|json` | `0`: all 5 gates passed; `1`: missing/invalid cache, gate failure, or error |

### Changed Files & Test Evidence (`feat/P1-S08`)

- **Core engine (`src/samav/embeddings/`):** `__init__.py`, `base.py` (torch-free protocol & Pydantic v2 schemas), `eeg_mock.py` (pure-NumPy encoder), `_adapter_utils.py` (resampling, segment-local z-score, patch padding, safetensors loader, AMP/pooling helpers), `eeg_luna.py` & `eeg_reve.py` (lazy GPU adapters), `_shards.py` (atomic dual-shard checkpointing & merge), `eeg_pipeline.py` (locking, extraction, MLflow & `RunBundle`), `job_spec.py` (remote `ComputeJobSpec` builder), `verifier.py` (5-gate read-only verifier).
- **CLI & UI:** `src/samav/cli/embed.py`, `src/samav/cli/main.py`, `src/samav/ui/eeg_embeddings_helpers.py`, `src/samav/ui/pages/06_eeg_embeddings.py`, `src/samav/ui/app.py`.
- **Compute / Config / Packaging / Lineage / CI:** `src/samav/config/schema.py` (`EmbeddingsConfig`), `src/samav/errors.py` (`EmbeddingError`), `src/samav/compute/base.py` (`ALLOWED_PASSTHROUGH_ENV_VARS`), `src/samav/compute/aws_spot.py` (`--secret` passthrough), `configs/config.yaml`, `configs/embeddings/{_eeg_base,eeg_luna,eeg_reve,eeg_mock}.yaml`, `pyproject.toml` (`[gpu]` extras), `uv.lock`, `dvc.yaml` (`embed_eeg_luna`, `embed_eeg_reve`), `.github/workflows/ci.yml`.
- **Tests & results:** `tests/conftest.py`, `tests/test_eeg_embeddings.py`, `tests/test_eeg_verifier.py`, `tests/test_ui_eeg_embeddings.py`, `tests/test_boundaries.py`. Latest offline test results: [P1-S08.md](file:///E:/dev/samav/.sdlc/test_results/P1-S08.md) (`263 passed, 2 skipped`, `mypy` clean across `114` files, `ruff check .` clean).

---

## Limitations & Known Issues

- **Live full-DEAP extraction pending (DoD #2 / open `B-1`):** Offline verification covers `mock` extraction, remote dry-runs, `dvc dag` / `dvc stage list`, and torch-free adapter helpers. Full live GPU extraction of DEAP (`5,120` windows / `1,280` baselines) passing `samav embed verify deap --modality eeg --encoder luna --strict-full` has **not** yet been run (matching open `B-1` in [build_review/P1-S08.md](file:///E:/dev/samav/.sdlc/build_review/P1-S08.md)).
- **Live GPU runtime spike (Spike S-1):** `eeg_luna.py` and `eeg_reve.py` load weights via `hf_hub_download` + Braindecode constructor + `load_safetensors_backbone()` (not `from_pretrained`), bind `channel_locations=` (`luna`) and `pos=` (`reve`), and allow only `ALLOWED_HEAD_PREFIXES` (`head.`, `final_layer.`, `classifier.`, `fc.`). Live CUDA execution confirming exact Braindecode constructor/`forward` kwargs, `return_features=True` dict keys, variable-length `3 s` baseline padding, and checkpoint head prefixes has not yet been executed on a GPU host.
- **Colab gated token passthrough (Spike S-2):** Forwarding `HF_TOKEN` into Colab workers without writing it to disk is not implemented; use `--backend aws_spot` or `--backend local` if overriding to a gated checkpoint.
- **Segment-local z-scoring shift:** Windows (`30 s`) and baselines (`3 s`) are z-scored independently to prevent leakage. **P1-S10** should inspect `baseline_window_centroid_cosine_mean` and `baseline_window_norm_ratio_mean` before/after centroid subtraction.
- **Deferred stories:** PPG (`P1-S09`) and EDA (`P1-S13`) embedding caches, per-subject resting-state centroid subtraction (`P1-S10`), Multimodal Teacher training (`P1-S11`), and MAHNOB-HCI EEG extraction (`P1-S14`).
