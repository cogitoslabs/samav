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
- **Colab Pro:** `google-colab-cli` authenticated (`colab usage`) and canonical DEAP data uploaded to Google Drive (see **Google Drive Cache Upload** below).
- **AWS Spot (live runs):** Run from **WSL2 Ubuntu** (`wsl -d Ubuntu`, never bare `wsl` if `docker-desktop` is default) with `UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"` so Linux and Windows do not overwrite `.venv/` or `.terraform/` on the same checkout. Authenticate AWS and apply the `dev` control plane once so `AwsSpotBackend` auto-resolves Terraform outputs.
- **MLflow sync (optional for live runs):** Commands below without `--skip-cloud` replay results to `http://127.0.0.1:5000` immediately after remote completion (`.env` is not auto-loaded). Either keep `samav control-plane tunnel --env dev` open in another terminal, or pass `--skip-cloud` (if the tunnel is closed, replay warns and queues locally).

#### Google Drive Cache Upload (Colab Pro, Non-Synthetic)

Run the idempotent cross-platform helper script [sync_gdrive_cache.py](file:///E:/dev/samav/scripts/sync_gdrive_cache.py) (auto-detects Google Drive for Desktop `My Drive`, falls back to `rclone`, excludes `.staging-*` / `*.tmp`, verifies SHA-256 on repeat runs, and enforces the `4 GiB` Colab staging cap):

```powershell
# Preview exact source, destination, file count, and size (no writes)
uv run python scripts/sync_gdrive_cache.py --dry-run

# Sync canonical DEAP cache (~1.22 GiB) into MyDrive/samav_cache/processed/deap/
uv run python scripts/sync_gdrive_cache.py
```

*(If Google Drive for Desktop is not mounted — **or is signed into a different Google account than Colab** — pass `--mode rclone --rclone-remote colab_gdrive:` using a dedicated `rclone` remote authenticated to your Colab account; see [Doc-P1-S07.md](Doc-P1-S07.md#web-ui-fallback-no-colab-cli) for one-time `rclone` OAuth setup. If Drive for Desktop is used, wait for it to finish uploading in the background before launching Colab. If you use a non-default Drive folder, pass `--gdrive-cache-dir /content/drive/MyDrive/<parent>` and matching `-o compute.gdrive_cache_dir=...`.)*

Expected layout on Google Drive:

```text
MyDrive/samav_cache/processed/deap/
├── manifest.parquet
├── audit_report.json
└── signals/
    ├── s01.npz
    └── ... (through s32.npz)
```

*(Alternatively, `MyDrive/samav_cache/deap/` is also accepted. If `gdrive_cache_dir` is missing or empty on Colab, `ColabBackend` fails fast before running `uv sync --frozen --extra gpu`.)*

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

### 3. End-to-End Runbook (a): Google Colab

> **Prerequisites (one-time):** Canonical DEAP data (`data/processed/deap/`, 34 files, `~1.22 GiB`) staged on your **Colab** account's Google Drive at `MyDrive/samav_cache/processed/deap/` (see **Google Drive Cache Upload** above — use `--mode rclone --rclone-remote colab_gdrive:` if Drive for Desktop uses a different Google account).
>
> **Important:** `--backend colab --synthetic` is intentionally rejected so you do not provision a GPU for synthetic data. If you override `embeddings.requires_hf_token=true`, Colab also fails fast — use `--backend aws_spot` or `--backend local`.

#### Path (a-1): Colab Web UI via `rclone` *(Recommended when `colab new --gpu L4` returns HTTP 503)*

1. **One-time `rclone` setup:** Create a dedicated remote named `colab_gdrive:` signed into your **Colab** Google account with your own Desktop OAuth Client ID (see [Doc-P1-S07.md](Doc-P1-S07.md#web-ui-fallback-no-colab-cli)). Verify with `rclone lsd colab_gdrive:`.
2. **Start the MLflow SSM tunnel** *(in a separate WSL2 Ubuntu terminal; optional if you pass `--skip-cloud`)*:
   ```bash
   uv run samav control-plane tunnel --env dev
   ```
3. **Export & upload the clean job folder** *(Windows PowerShell or POSIX; swaps `luna` ↔ `reve`)*:
   ```powershell
   uv run samav embed eeg deap --encoder luna --backend colab --gpu L4 --export-notebook --rclone-remote colab_gdrive:
   ```
   Uploads `run_<job_id>.ipynb`, `samav_bootstrap.py`, `samav_src.tar.gz`, and `export_manifest.json` to `colab_gdrive:samav_jobs/<job_id>/` (implies `--sync-mode rclone`, `--output-mode drive`, `--no-embed-source`, and `AUTO_DISCONNECT=True`).
4. **Run on `colab.google.com`:**
   - Open `run_<job_id>.ipynb` from Google Drive (signed into your Colab account).
   - **Runtime → Change runtime type → L4 GPU**, then **Run All**.
   - Reads `processed/deap/` read-only from `MyDrive/samav_cache/`, writes `samav_out.tar.gz` to `MyDrive/samav_jobs/<job_id>/` (even on failure), flushes Drive, and disconnects automatically.
5. **Pull, extract, and replay into MLflow** *(omit `--job-id` to auto-select the latest export, or pass an 8-char suffix like `--job-id dc0ac171`)*:
   ```powershell
   uv run samav compute import-bundle --rclone-remote colab_gdrive:
   ```
   *(If the MLflow tunnel was closed, the bundle stays queued locally — open the tunnel and run `uv run samav compute sync`.)*
6. **Verify full DEAP counts & all 5 gates (strict read-only):**
   ```powershell
   uv run samav embed verify deap --modality eeg --encoder luna --strict-full
   ```
7. **Lock & push the new embeddings to DVC S3** *(do **NOT** run `dvc pull --force` — that deletes unsaved local embeddings!)*:
   ```powershell
   # Pass -f to skip interactive confirmation after stage deps changed; hashes 1.28 GiB signals/ so allow ~1-2 min
   uv run --no-sync dvc commit -f embed_eeg_luna
   uv run --no-sync dvc push -- data/embeddings/deap/eeg/luna
   ```
   *(When both `luna` and `reve` are done, run `dvc commit -f embed_eeg_luna embed_eeg_reve` and `dvc push -- data/embeddings/deap/eeg/luna data/embeddings/deap/eeg/reve`, then commit the updated `dvc.lock` in git.)*

*(No-`rclone` fallback: omit `--rclone-remote`, upload the self-contained `.ipynb` in the browser, right-click `/content/samav_out.tar.gz` in the left **Files** sidebar → **Download**, press Enter to disconnect, and run `uv run samav compute import-bundle <path-to-samav_out.tar.gz> --manifest data/compute/exports/<job_id>/export_manifest.json`.)*

#### Path (a-2): Direct `google-colab-cli` *(when `colab new --gpu L4` or `T4` has capacity)*

1. **Pre-flight & dry-run (0 CUs):**
   ```powershell
   uv run samav compute check --backend colab
   uv run samav embed eeg deap --encoder luna --backend colab --dry-run
   ```
2. **Start the MLflow SSM tunnel** *(optional; or append `--skip-cloud`)*:
   ```bash
   uv run samav control-plane tunnel --env dev
   ```
3. **Run live extraction from an interactive terminal** *(required for per-session Drive OAuth consent)*:
   ```powershell
   uv run samav embed eeg deap --encoder luna --backend colab
   # Swap --encoder luna for --encoder reve, or add --gpu T4 if L4 returns HTTP 503
   ```
   Automatically stages Drive RO (`4 GiB` cap at `/tmp/samav_cache_ro`), downloads merged Parquet + `embedding_audit.json` (never `shards/`), stops the Colab VM, and replays metrics/params/audit JSON into MLflow (`samav-embeddings`).
4. **Verify, commit to `dvc.lock`, and push to S3:**
   ```powershell
   uv run samav embed verify deap --modality eeg --encoder luna --strict-full
   uv run --no-sync dvc commit -f embed_eeg_luna
   uv run --no-sync dvc push -- data/embeddings/deap/eeg/luna
   ```

---

### 4. End-to-End Runbooks (b) & (c): AWS Spot

**Dry-run (all OSes, including native Windows PowerShell, `$0` spent):**

```powershell
uv run samav embed eeg deap --encoder luna --backend aws_spot --dry-run
```

> **Live runs MUST execute from WSL2 Ubuntu / Linux / macOS** (`wsl -d Ubuntu`, with `UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"` in `~/.bashrc` so WSL never touches Windows `.venv/`). Always invoke SkyPilot via **`uv run sky`** on Ubuntu (bare `sky` can launch `/usr/games/sky` from `beneath-a-steel-sky`).
>
> **Worker `dvc pull` prerequisites:** `data/processed/deap` must already be pushed to your `dev` DVC S3 remote (`dvc.lock` holds its MD5 hash). `AwsSpotBackend` bundles `dvc.lock`, sets `dvc config --local core.no_scm true`, points the local remote to `s3://${SAMAV_MLOPS_BUCKET}/dvc-cache` (with `sse=aws:kms` and `sse_kms_key_id="${SAMAV_KMS_KEY_ARN}"`), and pulls `data/processed/deap` automatically.

#### Runbook (b): AWS Spot with `ephemeral_cluster` *(Recommended for short jobs)*

No controller VM cost, no `skypilot-v1` `PassRole` hop, faster startup, and direct live logs.

1. **One-time host checks (WSL2 Ubuntu):**
   ```bash
   aws sts get-caller-identity
   uv run samav compute check --backend aws_spot --env dev
   # Confirm zero lingering active Spot requests consuming your 4.0-vCPU L-3819A6DF quota:
   aws ec2 describe-spot-instance-requests --region us-east-1 --filters Name=state,Values=open,active --output table
   ```
2. **Start the MLflow SSM tunnel** *(separate WSL2 terminal; optional if you pass `--skip-cloud`)*:
   ```bash
   uv run samav control-plane tunnel --env dev
   ```
3. **Run live extraction (`spot_gpu.yaml` cap: `$1.00/hr`, tries `L4` / `A10G` / `T4`):**
   ```bash
   uv run samav embed eeg deap --encoder luna --backend aws_spot -o compute.skypilot_mode=ephemeral_cluster
   # Swap --encoder luna for --encoder reve
   ```
   Downloads merged outputs (never `shards/`) + `data/compute/` (`run_bundle.json`, `bootstrap.log`) from KMS-encrypted S3, tears down the Spot VM (`autostop: 10 min`, `down: true`), and replays MLflow (`samav-embeddings`).
   *(If a run fails mid-way, tear down immediately with `uv run sky down -y <cluster-name>` or `uv run samav compute down --backend aws_spot --all`.)*
4. **Verify, commit to `dvc.lock`, and push to S3:**
   ```bash
   uv run samav embed verify deap --modality eeg --encoder luna --strict-full
   uv run --no-sync dvc commit -f embed_eeg_luna
   uv run --no-sync dvc push -- data/embeddings/deap/eeg/luna
   ```
   *(If MLflow tunnel was closed during step 3, open it and run `uv run samav compute sync`.)*
5. **Confirm zero active cloud resources:**
   ```bash
   uv run sky status
   aws ec2 describe-spot-instance-requests --region us-east-1 --filters Name=state,Values=open,active --output table
   ```

#### Runbook (c): AWS Spot with `managed_job` *(Multi-hour runs with preemption recovery)*

Uses a lightweight On-Demand `m6i.xlarge` controller (`sky-jobs-controller-*`) that retries across AZs/instance types automatically.

1. **One-time IAM setup (WSL2 Ubuntu):** Attach Terraform's PassRole policy to `skypilot-v1` and verify with `iam:PassedToService=ec2.amazonaws.com` (see [Doc-P1-S07.md](Doc-P1-S07.md#one-time-managed_job-iam-setup-skypilot-v1-controller-role)):
   ```bash
   POLICY_ARN=$(terraform -chdir=infra/envs/dev output -raw spot_worker_passrole_policy_arn)
   aws iam attach-role-policy --role-name skypilot-v1 --policy-arn "$POLICY_ARN"
   ```
2. **Check Spot quota (`L-3819A6DF`):** Default is **`4.0` vCPUs** (`1x` `g4dn`/`g5`/`g6.xlarge`). Cancel any stale `active` Spot requests first — or request an increase to `8+` vCPUs in AWS Service Quotas so retries do not stall in `PENDING` with `MaxSpotInstanceCountExceeded`.
   ```bash
   aws service-quotas get-service-quota --region us-east-1 --service-code ec2 --quota-code L-3819A6DF --query Quota.[QuotaName,Value] --output text
   aws ec2 describe-spot-instance-requests --region us-east-1 --filters Name=state,Values=open,active --output table
   ```
3. **Start the MLflow SSM tunnel** *(separate WSL2 terminal; optional if you pass `--skip-cloud`)*:
   ```bash
   uv run samav control-plane tunnel --env dev
   ```
4. **Launch the managed job** *(no `-o` needed — `managed_job` is the default in `spot_gpu.yaml`; `AwsSpotBackend` auto-stages temp files under `~/.cache/samav/tmp` to prevent WSL2 `EXDEV`)*:
   ```bash
   uv run samav embed eeg deap --encoder luna --backend aws_spot
   ```
5. **Monitor if needed (separate WSL2 terminal):**
   ```bash
   uv run sky jobs queue
   uv run sky jobs logs --no-follow 1               # worker output
   uv run sky jobs logs --controller --no-follow 1  # provisioning / retry errors
   ```
   *(If stuck in `PENDING`, cancel & tear down the controller to stop billing: `uv run sky jobs cancel -y 1 && uv run sky down -y <controller-name>`.)*
6. **Verify, commit to `dvc.lock`, and push to S3:**
   ```bash
   uv run samav embed verify deap --modality eeg --encoder luna --strict-full
   uv run --no-sync dvc commit -f embed_eeg_luna
   uv run --no-sync dvc push -- data/embeddings/deap/eeg/luna
   ```
7. **Confirm controller & Spot requests are clean:**
   ```bash
   uv run sky jobs queue
   uv run sky status
   ```

> **Gated checkpoints (`requires_hf_token=true`):** Both default models are currently `gated: false`. If you override to a gated repo, export `HF_TOKEN` locally — `src/samav/cli/embed.py` validates it even during `--dry-run`, and `AwsSpotBackend` forwards it in memory via SkyPilot `secrets:` / `--secret HF_TOKEN` without writing the value to `task.yaml`, logs, or `run_bundle.json`.

**Manual local `dvc pull` (fresh machine only — NEVER overwrite unsaved local embeddings):**

```bash
# Fetch already-locked data/embeddings from S3 (requires --group mlops and .dvc/config.local)
uv run --no-sync dvc pull -- data/processed/deap
uv run --no-sync dvc pull -- data/embeddings/deap/eeg/luna
```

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
| `Google Drive cache directory not found or invalid` / `is empty` | `gdrive_cache_dir` does not exist on Drive, is a symlink, or contains zero files (checked before `uv sync --extra gpu`). | Upload `data/processed/deap/` (excluding `.staging-*`) to `MyDrive/samav_cache/processed/deap/` or override `-o compute.gdrive_cache_dir=/content/drive/MyDrive/<dir>`. |
| `In-process local extraction is disabled for encoder 'luna'` (Page 6) | `[gpu]` extras are not installed **and** Streamlit blocks in-process GPU loads. | Install `--extra gpu` and run the printed CLI command, or switch Backend to `colab`/`aws_spot`. |
| `In-process local extraction is restricted to 'mock' in the Workbench UI.` (Page 6) | `[gpu]` extras **are** installed, but Streamlit intentionally restricts local in-process extraction to `mock`. | Run the printed `uv run --frozen --extra gpu samav embed eeg ...` command in a terminal, or switch Backend to `colab`/`aws_spot`. |
| `Canonical manifest.parquet not found` (local `--dry-run`) | Canonical DEAP data not generated/staged at the resolved path. | Run `uv run samav data run deap --synthetic --subjects 4 --skip-cloud` (synthetic) or sync/pull `data/processed/deap` (real), or pass `--processed-dir`. |
| `Recomputing invalid shard for sXX` (warning log) | A subject's shard had corrupted Parquet bytes, wrong dtype/dim, or mismatched keys/metadata. | Expected self-healing behavior — only that subject is recomputed and overwritten atomically. |
| `manifest_sha256 drift` or `window_ids_sha256 drift` (`embed verify`) | `manifest.parquet` changed after embeddings were cached. | Re-run `samav embed eeg <dataset> --encoder <encoder> --force` to rebuild against the live manifest. |
| `Collapsed constant-vector subject(s) detected` or low `median_dim_std` | Flatline signal input, broken weight mapping, or incompatible encoder output. | Inspect per-subject summaries in `embedding_audit.json` / Page 6 and verify input `.npz` signals and pinned checkpoint revision. |
| `checkpoint backbone mismatch: missing=...` (`luna`/`reve`) | Downloaded `.safetensors` keys do not match Braindecode architecture (outside allowed head prefixes `head.`, `final_layer.`, `classifier.`, `fc.`). | Verify pinned `checkpoint_revision` and Braindecode compatibility (see Limitations). |
| `channel coordinate lookup failed for unmapped channels` / `positions.json missing coordinates` | Dataset EEG channel names do not match standard 10–20 lookup table (`luna`) or `positions.json` (`reve`). | Check `channel_names` in canonical `.npz` (case-insensitive matching is used). |
| `DVC status` reports `skipped` or `unavailable` | Expected when `--skip-dvc` or `--synthetic` is set, or `dvc` CLI is not installed (`--group mlops`). | Install `--group mlops` if checking real cache DVC status. |
| `Can't remove the following unsaved files` (`dvc pull`) | Local embeddings exist on disk but haven't been committed into `dvc.lock` / pushed yet. | **Do NOT run `dvc pull --force`** (deletes your embeddings!). Run `uv run --no-sync dvc commit -f embed_eeg_luna` then `uv run --no-sync dvc push -- data/embeddings/deap/eeg/luna`. |
| `dvc commit` hangs or says `Unable to acquire lock` | Still hashing `1.28 GiB` `data/processed/deap/signals/` deps (takes 1–2 min on Windows), or waiting at an interactive `[y/n]` confirmation prompt. | Answer `y` if prompted (or pass `-f` next time) and wait for hashing to complete; never kill it mid-write unless confirmed stuck. |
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
| `SAMAV_BUNDLE_ID` | Exported by **both** `AwsSpotBackend` (`task.yaml` `envs:`) and `ColabBackend` (`env["SAMAV_BUNDLE_ID"] = FALLBACK_BUNDLE_ID` in `render_colab_bootstrap_script()`) so `export_manifest.json` and `run_bundle.json` correlate 1:1. |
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
| `uv run samav embed eeg <dataset>` | `--encoder luna\|reve\|mock`, `--backend local\|colab\|aws_spot`, `--gpu T4\|L4\|A100\|L40S`, `--export-notebook`, `--rclone-remote`, `--sync-mode`, `--output-mode`, `--embed-source/--no-embed-source`, `--no-auto-disconnect`, `--synthetic`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--strict-full`, `--emit-bundle`, `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `-o/--override` | `0`: pass / dry-run OK; `1`: validation, config, lock, extraction, or remote job error |
| `uv run samav embed verify <dataset>` | `--modality eeg`, `--encoder luna\|reve\|mock`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `--format text\|json` | `0`: all 5 gates passed; `1`: missing/invalid cache, gate failure, or error |

### Changed Files & Test Evidence (`feat/P1-S08`)

- **Core engine (`src/samav/embeddings/`):** `__init__.py`, `base.py` (torch-free protocol & Pydantic v2 schemas), `eeg_mock.py` (pure-NumPy encoder), `_adapter_utils.py` (resampling, segment-local z-score, patch padding, safetensors loader, AMP/pooling helpers), `eeg_luna.py` & `eeg_reve.py` (lazy GPU adapters), `_shards.py` (atomic dual-shard checkpointing & merge), `eeg_pipeline.py` (locking, extraction, MLflow & `RunBundle`), `job_spec.py` (remote `ComputeJobSpec` builder), `verifier.py` (5-gate read-only verifier).
- **CLI & UI:** `src/samav/cli/embed.py`, `src/samav/cli/main.py`, `src/samav/ui/eeg_embeddings_helpers.py`, `src/samav/ui/pages/06_eeg_embeddings.py`, `src/samav/ui/app.py`.
- **Compute / Config / Packaging / Lineage / CI:** `src/samav/config/schema.py` (`EmbeddingsConfig`), `src/samav/errors.py` (`EmbeddingError`), `src/samav/compute/base.py` (`ALLOWED_PASSTHROUGH_ENV_VARS`), `src/samav/compute/aws_spot.py` (`--secret` passthrough), `configs/config.yaml`, `configs/embeddings/{_eeg_base,eeg_luna,eeg_reve,eeg_mock}.yaml`, `pyproject.toml` (`[gpu]` extras), `uv.lock`, `dvc.yaml` (`embed_eeg_luna`, `embed_eeg_reve`), `.github/workflows/ci.yml`.
- **Tests & results:** `tests/conftest.py`, `tests/test_eeg_embeddings.py`, `tests/test_eeg_verifier.py`, `tests/test_ui_eeg_embeddings.py`, `tests/test_boundaries.py`. Latest offline test results: [P1-S08.md](file:///E:/dev/samav/.sdlc/test_results/P1-S08.md) (`263 passed, 2 skipped`, `mypy` clean across `114` files, `ruff check .` clean).

---

## Limitations & Known Issues

- **Live GPU Spike S-1 & DoD #2 verified (`2026-12-22`, `TS-P1-S08.md` `D-10`, `B-1` closed):** Full live NVIDIA L4 (`23034 MiB`, `bfloat16`) DEAP extraction (`32/32` subjects, `5,120/5,120` windows, `1,280/1,280` baselines, `0/0` NaN/Inf, `0` collapsed) passed `samav embed verify --strict-full` for **both** encoders:
  - **`luna` (`999c1af`):** `n_outputs=0` (loads self-supervised `decoder_head.*` + `channel_emb.embeddings.weight` with `missing=[]`, `unexpected=[]`), `forward(..., pos=pos_tensor, return_features=True)`, `79.81s` (`64.2 win/s`), MLflow `83efabb646c344e194f0d02ac542ef91`.
  - **`reve` (`3384198`):** `missing=[]` with exact allowlist `cls_query_token`, `on_non_divisible="crop"` (overlapping patches: `patch_overlap=20`, stride `180`), `valid_patches=None`, `110.82s` (`46.2 win/s`), MLflow `ce7c34c3daf840959e3684039e06d9cc`.
- **Colab gated token passthrough (Spike S-2):** Forwarding `HF_TOKEN` into Colab workers without writing it to disk is not implemented; use `--backend aws_spot` or `--backend local` if overriding to a gated checkpoint.
- **DVC locking step after extraction:** `sync_run_bundle()` replays MLflow metrics/audit JSON automatically, while locking new embedding hashes into `dvc.lock` requires explicit `dvc commit -f embed_eeg_{luna,reve}` followed by `dvc push -- ...` (and committing `dvc.lock` in git).
- **Segment-local z-scoring shift:** Windows (`30 s`) and baselines (`3 s`) are z-scored independently to prevent leakage. **P1-S10** should inspect `baseline_window_centroid_cosine_mean` and `baseline_window_norm_ratio_mean` before/after centroid subtraction.
- **Deferred stories:** PPG (`P1-S09`) and EDA (`P1-S13`) embedding caches, per-subject resting-state centroid subtraction (`P1-S10`), Multimodal Teacher training (`P1-S11`), and MAHNOB-HCI EEG extraction (`P1-S14`).
