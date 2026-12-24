# P1-S09: Frozen PPG Foundation Embedding Caching

## Overview

`P1-S09` generalizes the modular embedding engine from **P1-S08** across signal modalities (`modality: "eeg" | "ppg"`) and caches frozen **PPG** (Photoplethysmography / Blood Volume Pulse) foundation embeddings once for **DEAP** — using **NormWear-2** (`mosaic-laboratory/normwear2`, `D=768`) by default, or a fast pure-NumPy **Mock** (`D=64`) for offline CPU testing and CI. Downstream stories — **P1-S10** (per-subject baseline normalization), **P1-S11** (Multimodal Teacher training), **P1-S14** (MAHNOB-HCI), and Phase 2 (Wearable Student Profile 1) — read these verified Parquet caches directly without re-running heavy neural networks.

For every recording, `P1-S09` extracts two aligned tables in one pass (matching the exact schema of `P1-S08`):
- **`window_embeddings.parquet`**: one vector per `30 s` trial window (`5,120` rows on full DEAP; `160 * N_subj` on synthetic).
- **`baseline_embeddings.parquet`**: one deduplicated vector per `3 s` pre-trial resting snippet (`1,280` rows on full DEAP; `40 * N_subj` on synthetic).

Key guarantees:
- **Zero pipeline duplication & P1-S08 backward compatibility:** Shares the subject-idempotent shard engine, `.embed.lock`, remote `ComputeJobSpec` builder, and 5-gate verifier while keeping all `P1-S08` APIs, CLI commands, and EEG `encoder_config_hash` values unchanged.
- **No `transformers` / zero `trust_remote_code`:** Loads SHA-pinned `model.safetensors` weights into an audited, Apache-2.0-attributed pure-PyTorch encoder backbone (`src/samav/embeddings/_normwear2_backbone.py`) and rejects any missing or unexpected encoder key (ignoring only pretraining MAE decoder/mask tensors).
- **Segment-local cardiac preprocessing:** Applies polyphase resampling (`128 Hz -> 64 Hz`), zero-phase Butterworth SOS bandpass filtering (`0.5–8.0 Hz`, order `2`, with short-segment `padlen` clamping), `zscore_eps`-guarded z-scoring, right-padding to `patch_size=16`, and causal valid-patch `mean` pooling strictly within each segment.
- **Torch-lazy isolation (and SciPy-free core/CLI):** Core embedding pipeline, verifier, `mock` encoder, and `samav.cli.embed` run without `torch`, `safetensors`, `huggingface_hub`, or `scipy`. The UI (`samav.ui.ppg_embeddings_helpers`) and `samav.cli.main` transitively import `scipy` via `scikit-learn` (used for PCA), while remaining free of `torch`, `safetensors`, `huggingface_hub`, `braindecode`, and `transformers`.

### Plain-Language Glossary

| Term | Plain-English Meaning |
| :--- | :--- |
| **PPG / BVP** | Photoplethysmography / Blood Volume Pulse — optical pulse waveform recorded from a finger or wrist sensor. |
| **Embedding** | A compact list of numbers summarizing a PPG segment so downstream models can learn quickly without re-reading raw waveforms. |
| **NormWear-2** | Pre-trained wearable physiological foundation model (`mosaic-laboratory/normwear2`, `D=768`, Apache-2.0) used as SAMAV's frozen PPG encoder. |
| **Bandpass filter (SOS)** | A digital filter (`0.5–8.0 Hz`, order `2`, second-order sections) that removes slow DC drift and high-frequency noise while keeping cardiac pulse shapes. |
| **Pre-trial baseline** | The `3 s` resting-state snippet before each trial starts, cached separately so **P1-S10** can evaluate resting-state subtraction. |
| **Shard** | A per-subject checkpoint file under `shards/` so an interrupted run resumes where it stopped without losing finished subjects. |
| **Anti-collapse check** | A safety check verifying the encoder outputs meaningfully varied vectors instead of near-identical constants. |
| **Dry-run (`--dry-run`)** | A free, offline preview mode that validates config and prints the execution plan without launching a GPU or writing embedding files. |
| **Safetensors** | A tensor-only weight format that prevents arbitrary code execution when loading pre-trained checkpoints. |
| **RunBundle** | A small JSON summary (`run_bundle.json`) downloaded from a remote GPU run so metrics and audit JSON can be replayed into MLflow/DVC locally. |

### Encoder Comparison

| Encoder | Config Profile | Repo / Pinned SHA | Dim (`D`) / Rate | Bandpass (`Hz`) / Order | Patch / Batch | `HF_TOKEN` | DVC Stage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`normwear2`** (default) | `configs/embeddings/ppg_normwear2.yaml` | `mosaic-laboratory/normwear2` (`3d1281c...`, `model.safetensors`) | `768` / `64 Hz` | `0.5–8.0` / `2` | `16` / `32` | Not required (`gated: false`) | `embed_ppg_normwear2` |
| **`mock`** | `configs/embeddings/ppg_mock.yaml` | Pure-NumPy deterministic projection (no download) | `64` / `128 Hz` | None (`null`) | `32` / `64` | Not applicable | None (CI/dev only) |

### Execution Backend Comparison

| Backend | OS Support | Input Resolution (Non-Synthetic) | Remote `--synthetic` | `HF_TOKEN` Forwarding | Output Sync |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`colab`** | Windows, WSL2, Linux, macOS | Auto-mounts Drive RO (`mount_gdrive_ro=true`, staged read-only copy capped at `4 GiB` in `/tmp/samav_cache_ro`); resolves `$SAMAV_COLAB_CACHE_RO/processed/<dataset>` then `$SAMAV_COLAB_CACHE_RO/<dataset>` | Rejected (run locally) | Blocked if `requires_hf_token=true` (use `aws_spot` or `local`) | Downloads merged files only (no `shards/`) plus `data/compute/`; replays `RunBundle` to MLflow (`compute/` artifact path). Unless `--skip-dvc` is passed, Phase B runs `uv run --frozen --group mlops dvc push` automatically before `dvc.lock` is updated (exact sync may drop `ui`/`[gpu]`). |
| **`aws_spot`** | WSL2, Linux, macOS (live runs; `--dry-run` works on Windows PowerShell) | `dvc pull -- data/processed/<dataset>` on worker | Rejected (run locally) | Passed via `sky ... --secret HF_TOKEN` (`task.yaml` `secrets:`) — value never persisted | Downloads merged files from S3 plus `data/compute/`; replays `RunBundle` to MLflow (`compute/` artifact path). Unless `--skip-dvc` is passed, Phase B runs `uv run --frozen --group mlops dvc push` automatically before `dvc.lock` is updated (exact sync may drop `ui`/`[gpu]`). |
| **`local`** | All OSes | `data/processed/<dataset>` (or `--processed-dir` / `$SAMAV_COLAB_CACHE_RO`) | Allowed | Reads `HF_TOKEN` directly from shell env | Direct MLflow logging (unless `--skip-cloud`); `RunBundle` optional via `--emit-bundle` |

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

No manual lookup or copy-paste of dynamic cloud IDs, ARNs, buckets, or endpoints is required. Only these external prerequisites cannot be set automatically:

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **Colab OAuth2 login** *(Colab only)* | Requires interactive browser consent tied to your Google account. | `uv tool install google-colab-cli && colab usage` |
| **Interactive terminal for Drive OAuth** *(Colab non-synthetic)* | Non-synthetic Colab runs force `mount_gdrive_ro=true`, and Colab asks for Drive OAuth approval per new VM session. | Run live `samav embed ppg ... --backend colab` from an interactive terminal. |
| **AWS CLI / SSO credentials** *(AWS Spot only)* | User/account IAM identity cannot be stored in the repo. | `aws configure` or `aws sso login` inside WSL2 Ubuntu / POSIX shell. |
| **`skypilot-v1` `iam:PassRole` policy** *(AWS Spot `managed_job` only)* | External controller role created by SkyPilot on first managed-job launch. | Attach Terraform output `spot_worker_passrole_policy_arn`, **or** pass `-o compute.skypilot_mode=ephemeral_cluster`. |
| **`SAMAV_MLFLOW_TRACKING_URI` / MLflow tunnel** *(Optional live sync)* | Depends on whether the `dev` MLflow tunnel is open on port `5000`; `.env` is not auto-loaded. | Open `uv run samav control-plane tunnel --env dev` (default `http://127.0.0.1:5000`), export `SAMAV_MLFLOW_TRACKING_URI`, or pass `--skip-cloud`. |
| **`HF_TOKEN`** *(Only if overriding to a gated checkpoint)* | Requires accepting the model license on HuggingFace Hub. Default `mosaic-laboratory/normwear2` is `gated: false`. Validated even during `--dry-run` (`src/samav/cli/embed.py:257`) and on Page 7 remote triggers (`src/samav/ui/pages/07_ppg_embeddings.py:271`). | Export `HF_TOKEN` in your local shell (`aws_spot` forwards it in memory via `--secret HF_TOKEN`; never store in YAML, `.env`, or logs). Note: `--backend colab` (including `--export-notebook`) blocks `requires_hf_token=true` at `src/samav/embeddings/job_spec.py:60`. |
| **`compute.gdrive_cache_dir`** *(Colab, only if non-default)* | Google Drive folder layout is user-specific (defaults to `/content/drive/MyDrive/samav_cache`). | Pass `-o compute.gdrive_cache_dir=/content/drive/MyDrive/<dir>` if your Drive cache lives elsewhere. |

> **Offline quick path:** You can extract, verify, and inspect PPG embeddings in Page 7 right away using `--encoder mock --synthetic` with zero `[gpu]` packages, cloud credentials, or HuggingFace downloads.

### Core / Offline Setup (All OSes)

`uv sync --frozen` performs an **exact** sync by default and removes any optional group/extra omitted from the command. Install all groups you need in one command (or pass `--inexact`):

```powershell
# Core CLI only (no PyTorch/CUDA wheels)
uv sync --frozen

# Recommended offline setup: core + Workbench UI + DVC/MLOps
uv sync --frozen --group ui --group mlops
```

### Local GPU Setup (Optional — Only for `--backend local` with `normwear2` or `dvc repro`)

```bash
# Combine with --group mlops for `dvc repro` (add --group ui to include Workbench)
uv sync --frozen --extra gpu --group ui --group mlops
```

> `[gpu]` installs `torch>=2.15.0,<3.0`, `pytorch-lightning>=2.6.6,<3.0`, `braindecode>=1.4.0,<3.0`, `huggingface-hub>=0.28,<3.0`, `safetensors>=0.5,<1.0`, `scipy>=1.14,<2.0`, and (non-Windows only) `skypilot[aws]>=0.15.0,<1.0`.

### Remote GPU Prerequisites (Colab Pro / AWS Spot)

Complete **Section 1** of [Doc-P1-S07.md](Doc-P1-S07.md) once for your chosen backend:
- **Colab Pro:** `google-colab-cli` authenticated (`colab usage`) and canonical DEAP data synced to Google Drive using [sync_gdrive_cache.py](../scripts/sync_gdrive_cache.py):
  ```powershell
  # Preview source, destination, file count, and size (no writes)
  uv run python scripts/sync_gdrive_cache.py --dry-run

  # Upload canonical DEAP (~1.20 GiB / 1.28 GB) to MyDrive/samav_cache/processed/deap/
  uv run python scripts/sync_gdrive_cache.py
  ```
  *(If Drive for Desktop is unmounted or signed into a different Google account than Colab, pass `--mode rclone --rclone-remote colab_gdrive:`. See [Doc-P1-S07.md](Doc-P1-S07.md#web-ui-fallback-no-colab-cli) for one-time `rclone` setup.)*
- **AWS Spot (live runs):** Run from **WSL2 Ubuntu** (`wsl -d Ubuntu`, never bare `wsl` if Docker Desktop is default) with `UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"` so Linux and Windows never share `.venv/` or `.terraform/` on the same checkout.

---

## 2. Offline Mock Smoke Test (CI / Local CPU)

Generate the 4-subject synthetic DEAP fixture (if missing), extract deterministic `64-d` `mock` PPG embeddings, and run all 5 verification gates offline:

```powershell
# 1. Generate synthetic canonical DEAP (640 windows, 160 pre-trial baselines)
uv run samav data run deap --synthetic --subjects 4 --skip-cloud

# 2. Validate local extraction plan without writing files
uv run samav embed ppg deap --encoder mock --synthetic --backend local --dry-run

# 3. Extract & verify embeddings (writes data/synthetic/embeddings/deap/ppg/mock/)
uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc

# 4. Run read-only verifier (text table or JSON)
uv run samav embed verify deap --modality ppg --encoder mock --synthetic --skip-dvc
uv run samav embed verify deap --modality ppg --encoder mock --synthetic --skip-dvc --format json
```

Re-running step 3 skips all 4 subjects (`4 (0/4)` under `Subjects (comp/skip)`) because dual subject shards match `encoder_config_hash` and `manifest_sha256`. Pass `--force` to recompute all shards.

*(Omitting `--encoder` in `samav embed verify deap --modality ppg` defaults to `normwear2`; omitting `--modality` defaults to `eeg` / `luna` for backward compatibility with **P1-S08**.)*

---

## 3. End-to-End Runbook (a): Google Colab

Preview the Colab job spec offline first (`0` CUs):

```powershell
uv run samav embed ppg deap --encoder normwear2 --backend colab --dry-run
```

> **Note:** `--backend colab --synthetic` is rejected so you do not provision a GPU for synthetic data. If you override `embeddings.requires_hf_token=true`, Colab also fails fast — use `--backend aws_spot` or `--backend local`.

### Path (a-1): Colab Web UI via `rclone` *(Recommended when `colab new --gpu L4` returns HTTP 503)*

1. **Terminal 1 (WSL2 Ubuntu — optional MLflow SSM tunnel; skip if passing `--skip-cloud`):**
   ```bash
   uv run samav control-plane tunnel --env dev
   ```
2. **Terminal 2 (Windows PowerShell or POSIX — export & upload job folder):**
   ```powershell
   uv run samav embed ppg deap --encoder normwear2 --backend colab --gpu L4 --export-notebook --rclone-remote colab_gdrive:
   ```
   Uploads `run_<job_id>.ipynb`, `samav_bootstrap.py`, `samav_src.tar.gz`, and `export_manifest.json` to `colab_gdrive:samav_jobs/<job_id>/` (implies `--sync-mode rclone`, `--output-mode drive`, `--no-embed-source`, and `AUTO_DISCONNECT=True`).
3. **Run on `colab.google.com`:** Open `run_<job_id>.ipynb` from Google Drive (under your Colab account), set **Runtime → Change runtime type → L4 GPU**, and click **Run All**. It reads `processed/deap/` read-only from `MyDrive/samav_cache/`, writes `samav_out.tar.gz`, flushes Drive, and disconnects automatically.
4. **Terminal 2 — pull, extract, and replay into MLflow** *(omit `--job-id` for latest export, or pass an 8-char suffix; pass `--skip-dvc` when locking manually in step 5)*:
   ```powershell
   uv run samav compute import-bundle --rclone-remote colab_gdrive: --skip-dvc
   ```
   *(Omitting `--skip-dvc` triggers Phase B `uv run --frozen --group mlops dvc push` automatically before `dvc.lock` is updated, which risks a failed push / `sync_state="pending"` warning and exact-sync removal of `ui` / `[gpu]` from `.venv`. If the MLflow tunnel was closed, the bundle stays queued locally — open the tunnel and run `uv run samav compute sync --skip-dvc`.)*
5. **Terminal 2 — verify full DEAP counts, commit to `dvc.lock`, and push to S3:**
   ```powershell
   uv run samav embed verify deap --modality ppg --encoder normwear2 --strict-full
   # Do NOT run `dvc pull --force` (it deletes unsaved local embeddings).
   uv run --no-sync dvc commit -f embed_ppg_normwear2
   uv run --no-sync dvc push -- data/embeddings/deap/ppg/normwear2
   ```
   *(Remember to commit the updated `dvc.lock` in git.)*

*(No-`rclone` fallback: omit `--rclone-remote`, upload the `.ipynb` manually, download `/content/samav_out.tar.gz`, press Enter to disconnect, and run `uv run samav compute import-bundle <path-to-samav_out.tar.gz> --manifest data/compute/exports/<job_id>/export_manifest.json`.)*

### Path (a-2): Direct `google-colab-cli` *(when `colab new --gpu L4` or `T4` has capacity)*

1. **Terminal 1 (WSL2 Ubuntu — optional MLflow tunnel; or append `--skip-cloud`):**
   ```bash
   uv run samav control-plane tunnel --env dev
   ```
2. **Terminal 2 (interactive terminal required for per-session Drive OAuth):**
   ```powershell
   uv run samav compute check --backend colab
   uv run samav embed ppg deap --encoder normwear2 --backend colab --dry-run
   uv run samav embed ppg deap --encoder normwear2 --backend colab --skip-dvc
   # Pass --skip-dvc when locking manually below so Phase B does not run `dvc push` before `dvc.lock` is updated.
   # Add --gpu T4 if L4 returns HTTP 503
   ```
3. **Terminal 2 — verify, commit to `dvc.lock`, and push to S3:**
   ```powershell
   uv run samav embed verify deap --modality ppg --encoder normwear2 --strict-full
   uv run --no-sync dvc commit -f embed_ppg_normwear2
   uv run --no-sync dvc push -- data/embeddings/deap/ppg/normwear2
   ```
   *(Remember to commit the updated `dvc.lock` in git.)*

---

## 4. End-to-End Runbooks (b) & (c): AWS Spot

**Dry-run (all OSes, including Windows PowerShell, `$0` spent):**

```powershell
uv run samav embed ppg deap --encoder normwear2 --backend aws_spot --dry-run
```

> **Live runs MUST execute from WSL2 Ubuntu / Linux / macOS** (`wsl -d Ubuntu`, with `UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"`). Always invoke SkyPilot as **`uv run sky`** on Ubuntu. Ensure `data/processed/deap` is already pushed to your `dev` DVC S3 remote so the worker can `dvc pull` it automatically.

### Runbook (b): `ephemeral_cluster` *(Recommended for short PPG runs)*

1. **Terminal 1 (WSL2 Ubuntu — optional MLflow tunnel; or pass `--skip-cloud`):**
   ```bash
   uv run samav control-plane tunnel --env dev
   ```
2. **Terminal 2 (WSL2 Ubuntu — host check, run, verify, commit, push, cleanup check):**
   ```bash
   aws sts get-caller-identity
   uv run samav compute check --backend aws_spot --env dev
   uv run samav embed ppg deap --encoder normwear2 --backend aws_spot -o compute.skypilot_mode=ephemeral_cluster --skip-dvc
   uv run samav embed verify deap --modality ppg --encoder normwear2 --strict-full
   uv run --no-sync dvc commit -f embed_ppg_normwear2
   uv run --no-sync dvc push -- data/embeddings/deap/ppg/normwear2
   # Commit the updated dvc.lock in git.
   uv run sky status
   aws ec2 describe-spot-instance-requests --region us-east-1 --filters Name=state,Values=open,active --output table
   ```
   *(Note: `--region us-east-1` checks only the primary region; `configs/compute/spot_gpu.yaml` also configures `fallback_regions: [ap-south-1, us-east-1, eu-west-1]`.)*

### Runbook (c): `managed_job` *(Multi-hour runs with preemption recovery)*

1. **One-time IAM & quota check (WSL2 Ubuntu):**
   ```bash
   POLICY_ARN=$(terraform -chdir=infra/envs/dev output -raw spot_worker_passrole_policy_arn)
   aws iam attach-role-policy --role-name skypilot-v1 --policy-arn "$POLICY_ARN"
   aws service-quotas get-service-quota --region us-east-1 --service-code ec2 --quota-code L-3819A6DF --query Quota.[QuotaName,Value] --output text
   ```
2. **Terminal 1 (WSL2 Ubuntu — optional MLflow tunnel):**
   ```bash
   uv run samav control-plane tunnel --env dev
   ```
3. **Terminal 2 (WSL2 Ubuntu — launch default `managed_job` profile):**
   ```bash
   # Pass --skip-dvc when locking manually in step 5 (prevents premature Phase B `dvc push`)
   uv run samav embed ppg deap --encoder normwear2 --backend aws_spot --skip-dvc
   ```
4. **Terminal 3 (WSL2 Ubuntu — monitor if needed):**
   ```bash
   uv run sky jobs queue
   uv run sky jobs logs --no-follow 1
   uv run sky jobs logs --controller --no-follow 1
   ```
   *(If stuck in `PENDING`, cancel & tear down to stop billing: `uv run sky jobs cancel -y 1 && uv run sky down -y <controller-name>`.)*
5. **Terminal 2 — verify, commit, push, and confirm clean teardown:**
   ```bash
   uv run samav embed verify deap --modality ppg --encoder normwear2 --strict-full
   uv run --no-sync dvc commit -f embed_ppg_normwear2
   uv run --no-sync dvc push -- data/embeddings/deap/ppg/normwear2
   # Commit the updated dvc.lock in git.
   uv run sky jobs queue
   uv run sky status
   ```

---

## 5. Extracting Locally with `[gpu]` Extras (and DVC Repro)

If your workstation has `[gpu]` installed (CUDA GPU recommended; CPU works for smoke checks):

```bash
# Direct CLI extraction (logs to MLflow unless --skip-cloud)
uv run --frozen --extra gpu samav embed ppg deap --encoder normwear2 --backend local --skip-dvc

# Force recompute of all subject shards (ignoring cached shards/)
uv run --frozen --extra gpu samav embed ppg deap --encoder normwear2 --backend local --force --skip-dvc
```

### DVC Pipeline Stage (`dvc.yaml`)

`dvc.yaml` defines `embed_ppg_normwear2` invoking `uv run samav embed ppg deap --encoder normwear2 --backend local --skip-cloud --skip-dvc` (without `--extra gpu`), so install both `[gpu]` and `mlops` together before running `dvc repro`:

```bash
uv sync --frozen --extra gpu --group mlops
uv run --no-sync dvc dag
uv run --no-sync dvc stage list
uv run --no-sync dvc repro embed_ppg_normwear2
```

---

## 6. Verifying Cached Embeddings

`samav embed verify` is strictly read-only and exits `0` on pass or `1` on fail. Pass `--strict-full` after real DEAP extraction to enforce full `32`-subject / `5,120`-window / `1,280`-baseline counts:

```powershell
# Real full DEAP verification (--encoder defaults to normwear2 when --modality ppg)
uv run samav embed verify deap --modality ppg --strict-full
uv run samav embed verify deap --modality ppg --encoder normwear2 --strict-full

# Synthetic CI/local verification (JSON output)
uv run samav embed verify deap --modality ppg --encoder mock --synthetic --skip-dvc --format json
```

All 5 gates checked by `src/samav/embeddings/verifier.py`:
1. **File safety & bounds:** Rejects symlinks and files exceeding `max_parquet_bytes`, `max_manifest_bytes`, or `max_audit_json_bytes`.
2. **Schema, keys & provenance:** Exact Arrow column names/order, non-null `float32` embeddings, ascending unique keys (`window_id` for windows; `(subject_id, trial_idx)` for baselines), exact alignment with `manifest.parquet`, and exact match on persisted provenance (`dataset`, `modality="ppg"`, `is_synthetic`, `encoder_name`, `repo_id`, `checkpoint_revision`, `embedding_dim`, `target_sample_rate_hz`, `pooling_mode`, `encoder_config_hash`, `manifest_sha256`, `window_ids_sha256`).
3. **Numerical hygiene:** `window_nan_inf_count == 0` and `baseline_nan_inf_count == 0`.
4. **Anti-collapse gate:** Both `window_median_dim_std` and `baseline_median_dim_std` must exceed `min_median_dim_std` (`1.0e-4`), and every subject must exceed `subject_collapse_std_eps` (`1.0e-6`) on both windows and baselines (`constant_subject_count == 0`).
5. **Norm sanity & diagnostics:** All row L2 norms finite and `> min_l2_norm_eps` (`1.0e-6`); records per-subject L2 norms plus `baseline_window_centroid_cosine_mean` and `baseline_window_norm_ratio_mean`.

---

## 7. Using the Workbench UI (Page 7: `07 PPG Embeddings`)

Ensure the `ui` group is installed (`uv sync --frozen --group ui --group mlops`), then launch the Workbench:

```powershell
uv run samav ui
# Optional custom port:
uv run samav ui --port 8502
```

Select **07 PPG Embeddings** in the sidebar.

### Sidebar Controls & Defaults

All session keys are namespaced under `ppg_embed_*` so Page 7 never collides with Page 6 (`06 EEG Embeddings`).

| Control | Options | Default | Notes |
| :--- | :--- | :--- | :--- |
| **Dataset** | `deap` | `deap` | Matches `configs/dataset/<name>.yaml`. |
| **Mode** | `Synthetic`, `Real` | `Synthetic` | Isolates `data/synthetic/embeddings/...` vs. `data/embeddings/...`. |
| **Encoder** | `normwear2`, `mock` | `mock` | Switching `(dataset, mode, encoder, backend)` clears stale errors, banners, and rendered specs. |
| **Backend** | `colab`, `aws_spot`, `local` | `local` | Switching backend resets `Dry-run` to its safe default. |
| **Dry-run (render spec / check inputs)** | Checkbox | `True` for `colab`/`aws_spot`; `False` for `local` | Cost-safety guard for remote GPU backends. |
| **Force recompute** | Checkbox | `False` | Ignores valid subject shards and recomputes all. |
| **Skip cloud (MLflow/DVC)** | Checkbox | `True` for `Synthetic`; `False` for `Real` | Skips MLflow logging and DVC targets when checked. |
| **Extract & verify PPG embeddings** | Primary button | — | Triggers dry-run or live run; clears Streamlit caches on local completion. |

> **Local UI Execution Policy:** In-process execution for `backend=local` is restricted to `encoder=mock` so loading PyTorch/NormWear-2 never freezes Streamlit. Selecting `local` + `normwear2` probes `("torch", "huggingface_hub", "safetensors", "scipy")` via `importlib.util.find_spec` (without importing them) and displays the exact CLI command or advises switching Backend to `colab` or `aws_spot`.

### Main Panels & Diagnostics

- **Empty state:** When `embedding_audit.json` is absent, displays an info banner with the reproducible CLI command (local `--synthetic` for synthetic mode, or Colab `-o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache` for real `normwear2`).
- **Health & Provenance KPI cards (2 rows × 4 cards):**
  - Row 1: **Overall gate** (`PASS`/`FAIL`), **Windows cached**, **Baselines cached**, **Numerical hygiene** (`0 NaN/Inf`).
  - Row 2: **Anti-collapse (W median std)** (tooltip shows collapsed subject count), **Encoder / rev** (7-char SHA or `local-mock`), **Device / AMP**, **DVC / MLflow**.
- **Norm & variance diagnostics (Plotly, shown only when verification passes):**
  - **PPG window L2 norm distribution by subject:** Box plot grouped by `subject_id` to spot anomalous or flat finger-PPG recordings.
  - **Per-dimension standard deviation vs. anti-collapse threshold:** Histogram with threshold marker at `min_median_dim_std`.
- **Interactive 2D PCA projection (Plotly):** Deterministic `PCA(n_components=2, random_state=seed)` joined with `manifest.parquet` on `window_id`, with radio toggle **`Color points by`**: `subject_id`, `arousal_bin` (formatted as `High Arousal (1)` / `Low Arousal (0)` / `Unknown`), or `quadrant` (`HAHV`, `HALV`, `LAHV`, `LALV`). Cached via `@st.cache_data` (TTL `60s`, invalidated by `lstat` `StatToken` across `window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json`, and `manifest.parquet`).
- **Per-subject norm & baseline/window diagnostics (expander):** Table of `subject_id`, `window_count`, `baseline_count`, `window_l2_norm_mean`, `window_l2_norm_std`, `baseline_l2_norm_mean`, `baseline_window_centroid_cosine`, and `baseline_window_norm_ratio`.

### CLI-Only Capabilities

Page 7 does not expose `--gpu`, `--out-dir`, `--gdrive-root`, `--sync-mode`, `--output-mode`, `--embed-source/--no-embed-source`, `--no-auto-disconnect`, `--strict-full`, `--format json`, `--emit-bundle` / `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, `--export-notebook` / `--rclone-remote`, standalone `--skip-dvc` (Page 7 sets `skip_dvc = skip_cloud or synthetic`), path overrides (`--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`), or Hydra `-o` overrides — use `samav embed ppg` / `samav embed verify` for those workflows.

---

## 8. Common Operations & Troubleshooting

### Day-2 Operations

- **Resume after interruption:** Re-run the same `samav embed ppg ...` command without `--force`. Matching valid subject shards are skipped; corrupted or partial shards are recomputed atomically.
- **Invalidate after preprocessing changes:** Changing `bandpass_low_hz`, `bandpass_high_hz`, `bandpass_order`, `target_sample_rate_hz`, or NormWear-2 architecture params changes `encoder_config_hash` and automatically recomputes all subject shards.
- **Pull cached embeddings on a fresh machine** *(never overwrite unsaved local embeddings)*:
  ```bash
  uv run --no-sync dvc pull -- data/processed/deap
  uv run --no-sync dvc pull -- data/embeddings/deap/ppg/normwear2
  ```

### Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `Encoder 'luna' is not supported for modality 'ppg'` (or `'normwear2'` for `'eeg'`) | Cross-modality `--encoder` passed (exit `1`). | Use `--encoder normwear2\|mock` with `embed ppg`, or `--encoder luna\|reve\|mock` with `embed eeg`. |
| `Loaded embeddings config modality 'eeg' does not match command modality 'ppg'` | `-o embeddings=...` overrode to the wrong modality config. | Remove or correct the `-o embeddings=` override to `ppg_normwear2` or `ppg_mock`. |
| `Bandpass filtering is not supported for encoder ...` | `bandpass_low_hz`/`bandpass_high_hz` set on `mock`, `luna`, or `reve`. | Only `normwear2` is in `BANDPASS_SUPPORTED_ENCODERS`; keep bandpass `null` on other encoders. |
| `Invalid bandpass bounds (...) Hz for target_sample_rate_hz=...` / `sample_rate_hz=...` | Violated `0 < bandpass_low_hz < bandpass_high_hz < 0.5 * target_sample_rate_hz`. Config validation (`src/samav/config/schema.py:981`) emits `target_sample_rate_hz=...`; `bandpass_sos_batch()` (`src/samav/embeddings/_adapter_utils.py:136`) emits `sample_rate_hz=...`. | Set bounds strictly below Nyquist (`32 Hz` at `target_sample_rate_hz: 64`). |
| `normwear2 checkpoint backbone mismatch: missing=..., unexpected=...` | Downloaded `.safetensors` keys disagree with the audited encoder graph (outside ignored MAE `decoder_*` / `mask_token` and head prefixes). | Verify pinned `checkpoint_revision` (`3d1281c9994140056edfbbdedab57f2e6493dfaa`). |
| `Segment patch count (...) exceeds model_max_in_length (256)` | Input segment exceeds `256` patches (`4,096` samples = `64 s` @ `64 Hz`). | Split longer windows upstream before running `NormWear2Encoder`. |
| `Synthetic PPG embedding extraction is not staged on remote '...' workers` | `--synthetic` combined with `--backend colab` or `aws_spot`. | Run `--backend local --synthetic` (no GPU needed). |
| `In-process local extraction is disabled for encoder 'normwear2' ...` *(no `[gpu]`)* / `In-process local extraction is restricted to 'mock' in the Workbench UI.` *(`[gpu]` installed)* | Streamlit blocks in-process local `normwear2` extraction (`src/samav/ui/ppg_embeddings_helpers.py:123-130`). | Run the printed `uv run --frozen --extra gpu samav embed ppg ...` command in a terminal, or switch Backend to `colab` / `aws_spot`. |
| `Can't remove the following unsaved files` (`dvc pull`) | Local embeddings exist on disk but are not yet committed to `dvc.lock`. | **Do NOT run `dvc pull --force`.** Run `uv run --no-sync dvc commit -f embed_ppg_normwear2` then `uv run --no-sync dvc push -- data/embeddings/deap/ppg/normwear2`. |
| `dvc commit` appears quiet/hung for 1–2 min | Hashing `~1.20 GiB (1.28 GB)` `data/processed/deap/signals/` deps (expected on Windows). | Wait for hashing to finish; pass `-f` to avoid interactive confirmation prompts. |
| Active `.embed.lock` error | Another extraction process is running in the same output directory. | Wait for the active job to finish; stale locks expire after `stale_lock_ttl_seconds` (`3600s`). |
| `Recomputing invalid shard for sXX` (warning log) | Corrupted or mismatched subject shard detected. | Expected self-healing behavior — only that subject is recomputed atomically. |
| `test_normwear2_backbone_safetensors_offline` skipped | `torch` / `safetensors` are not installed in CPU CI env. | Expected on CPU environments; run with `--extra gpu` (or during live GPU Spike S-1) to execute it. |
| Remote GPU step seems quiet for several minutes | `uv sync --frozen --extra gpu` and HuggingFace safetensors download buffer on worker startup. | Wait for log streaming; check `uv run samav compute status` if exceeding `provision_timeout_seconds`. |

---

## Appendix: Architecture & Reference

### Config Profiles (`configs/embeddings/`)

- `_ppg_base.yaml` — Shared PPG defaults: `modality: ppg`, `expected_channels: 1`, `expected_eeg_channels: null`, `bandpass_low_hz: null`, `bandpass_high_hz: null`, `bandpass_order: 2`, `pooling_mode: mean`, `channel_norm: zscore`, `zscore_eps: 1.0e-6`, `embeddings_subdir: embeddings`, `synthetic_embeddings_subdir: synthetic/embeddings`, `mlflow_experiment_name: samav-embeddings`, `min_median_dim_std: 1.0e-4`, `subject_collapse_std_eps: 1.0e-6`, `min_l2_norm_eps: 1.0e-6`, `max_parquet_bytes: 268435456`, `max_manifest_bytes: 2097152`, `max_audit_json_bytes: 1048576`, `max_npz_bytes: 209715200`, `max_windows: 65536`, `lock_timeout_seconds: 30`, `stale_lock_ttl_seconds: 3600`, `dvc_status_timeout_seconds: 15`, `ui_cache_entries: 8`.
- `ppg_normwear2.yaml` — Inherits `_ppg_base`; pins `mosaic-laboratory/normwear2` @ `3d1281c9994140056edfbbdedab57f2e6493dfaa` (`model.safetensors`), `embedding_dim: 768`, `target_sample_rate_hz: 64`, `patch_size: 16`, `bandpass_low_hz: 0.5`, `bandpass_high_hz: 8.0`, `bandpass_order: 2`, `model_embed_dim: 768`, `model_depth: 12`, `model_num_heads: 12`, `model_mlp_ratio: 4.0`, `model_fuse_freq: 2`, `model_max_in_length: 256`, `model_trainable_pe: true`, `model_token_level_fuse: true`, `model_use_causal: true`, `model_use_cls: false`, `batch_size: 32`.
- `ppg_mock.yaml` — Inherits `_ppg_base`; `encoder_name: mock`, `embedding_dim: 64`, `target_sample_rate_hz: 128`, `patch_size: 32`, `batch_size: 64`, no bandpass.

### Key Output Paths & Environment Variables

| Path / Env Var | Purpose |
| :--- | :--- |
| `data/embeddings/<dataset>/ppg/<encoder>/` | Real PPG embedding cache (`window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json`, `shards/`, `.embed.lock`). |
| `data/synthetic/embeddings/<dataset>/ppg/<encoder>/` | Isolated synthetic PPG embedding cache (same file layout). |
| `data/compute/runs/<bundle_id>/run_bundle.json` | Remote replay bundle emitted with `--emit-bundle` (logs `emb_bandpass_hz` when configured; references only `embedding_audit.json`, never bulk Parquet). |
| `SAMAV_COLAB_CACHE_RO` | Read-only Colab staging directory (`/tmp/samav_cache_ro`, `4 GiB` cap) checked by `resolve_processed_dir()` for non-synthetic runs. |
| `SAMAV_BUNDLE_ID` | Correlates `export_manifest.json` and `run_bundle.json` 1:1 on remote runs. Set by `AwsSpotBackend` in `task.yaml` `envs:` (`src/samav/compute/aws_spot.py:373`), by `ColabBackend` in the bootstrap environment (`src/samav/compute/colab.py:383`), and auto-generated as `embed-{modality}-{encoder}-{hex8}` for local `--emit-bundle` runs when unset (`src/samav/embeddings/eeg_pipeline.py:458`). |
| `SAMAV_SKIP_CLOUD` | When truthy (`1`, `true`, `yes`), disables MLflow logging and cloud sync via `resolve_skip_cloud()`. |
| `SAMAV_MLFLOW_TRACKING_URI` | MLflow tracking URI (default `http://127.0.0.1:5000`; `.env` is not auto-loaded). |
| `SAMAV_ENV` | Active environment name (default `dev`). |
| `SAMAV_MLFLOW_EXPERIMENT` | Default MLflow experiment (overridden to `samav-embeddings` by embedding runs). |
| `SAMAV_MODEL_ALIAS` | MLflow model registry alias (default `candidate`; `configs/tracking/mlflow.yaml`). |
| `SAMAV_MLFLOW_TIMEOUT_SEC` | MLflow HTTP request timeout in seconds (default `30`; `configs/tracking/mlflow.yaml`). |
| `SAMAV_ROOT_DIR` / `SAMAV_DATA_DIR` / `SAMAV_OUTPUT_DIR` | Optional root, data, and output directory overrides (defaults `.`, `${paths.root_dir}/data`, and `${paths.root_dir}/outputs`; `configs/paths/local.yaml`). |
| `SAMAV_GIT_SHA` | Optional Git commit SHA override (`GITHUB_SHA` fallback). |
| `SAMAV_MLOPS_BUCKET` / `SAMAV_KMS_KEY_ARN` / `SAMAV_AWS_REGION` | Exported onto `AwsSpotBackend` workers (`src/samav/compute/aws_spot.py:322-324`) for KMS-encrypted S3 artifact uploads. |
| `HF_TOKEN` | Only allowlisted secret in `ALLOWED_PASSTHROUGH_ENV_VARS`; validated even during `--dry-run` when `requires_hf_token=true` (`src/samav/cli/embed.py:257`) and on Page 7 remote triggers (`src/samav/ui/pages/07_ppg_embeddings.py:271`), and forwarded on `aws_spot` via SkyPilot `--secret HF_TOKEN`. |

### Parquet Output Schemas

| File | Exact Columns & Types | Sort Order | Row Count (Full DEAP / 4-Subj Synthetic) |
| :--- | :--- | :--- | :--- |
| `window_embeddings.parquet` | `window_id` (`int64`), `subject_id` (`string`), `trial_idx` (`int64`), `window_idx` (`int64`), `emb_0`..`emb_{D-1}` (`float32`), all non-null | `window_id` asc | `5,120` / `640` |
| `baseline_embeddings.parquet` | `subject_id` (`string`), `trial_idx` (`int64`), `emb_0`..`emb_{D-1}` (`float32`), all non-null | `(subject_id, trial_idx)` asc | `1,280` / `160` |

### CLI Subcommands & Exit Codes

| Command | Key Flags | Exit Codes |
| :--- | :--- | :--- |
| `uv run samav embed ppg <dataset>` | `--encoder normwear2\|mock`, `--backend local\|colab\|aws_spot`, `--gpu T4\|L4\|A100\|L40S`, `--export-notebook`, `--out-dir`, `--gdrive-root`, `--sync-mode`, `--rclone-remote`, `--output-mode`, `--embed-source/--no-embed-source`, `--no-auto-disconnect`, `--synthetic`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--strict-full`, `--emit-bundle`, `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `-o/--override` | `0`: pass / dry-run OK; `1`: validation, config, lock, extraction, or remote job error |
| `uv run samav embed verify <dataset>` | `--modality eeg\|ppg`, `--encoder` (defaults to `luna` for `eeg`, `normwear2` for `ppg`), `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `--format text\|json` | `0`: all 5 gates passed; `1`: missing/invalid cache, gate failure, or error |

### Module Pointers, Changed Files & Test Evidence

- **Core engine (`src/samav/embeddings/`):** `__init__.py`, `base.py` (`PPGEncoder`, `SignalEncoder`, `create_ppg_encoder`, `create_encoder`, backward-compatible `compute_encoder_config_hash`), `_adapter_utils.py` (`validate_signal_batch`, `bandpass_sos_batch`, `expected_normwear2_encoder_keys`, `load_safetensors_backbone`), `_normwear2_backbone.py` (audited pure-PyTorch NormWear-2 encoder graph: `RMSNorm` variate encoder + `LayerNorm` `cls_fusion` on blocks `(0, 2, 4, 6, 8, 10, 11)`), `_shards.py`, `ppg_normwear2.py` (lazy frozen adapter), `ppg_mock.py` (pure-NumPy mock, seed `0x5A4D5050 + input_dim`), `eeg_pipeline.py` (shared modality-parameterized engine), `ppg_pipeline.py` (`PpgEmbeddingRequest`, `run_ppg_embedding_pipeline`), `job_spec.py` (`build_remote_embedding_job_spec`, `DVC_REGISTERED_MODALITY_ENCODERS`), `verifier.py` (`verify_embeddings` / `evaluate_embeddings` + `P1-S08` aliases).
- **Config, CLI, UI, DVC, CI:** `src/samav/config/schema.py` (`MODALITY_ALLOWED_ENCODERS`, `BANDPASS_SUPPORTED_ENCODERS`, `resolved_expected_channels`), `src/samav/cli/embed.py`, `src/samav/ui/eeg_embeddings_helpers.py`, `src/samav/ui/ppg_embeddings_helpers.py`, `src/samav/ui/pages/06_eeg_embeddings.py`, `src/samav/ui/pages/07_ppg_embeddings.py`, `src/samav/ui/app.py`, `configs/embeddings/{_ppg_base,ppg_normwear2,ppg_mock}.yaml`, `dvc.yaml` (`embed_ppg_normwear2`), `.github/workflows/ci.yml`.
- **Tests & results:** `tests/test_ppg_embeddings.py`, `tests/test_ui_ppg_embeddings.py`, `tests/test_ui_classical_baselines.py` (`default_timeout=300`), `tests/test_boundaries.py`. Latest offline test results: [P1-S09.md](../.sdlc/test_results/P1-S09.md) (`291 passed, 3 skipped`, `mypy` clean across `127` files, `ruff check .` clean, `ruff format --check .` clean on `127` files post-doc vs. `126` pre-doc in test results, all 5 CI smoke commands exit `0`).

---

## Limitations & Known Issues

- **Live GPU Spike S-1 pending:** Full live GPU extraction and numerical parity (`max_abs_diff <= 1e-5` in `float32` vs. upstream `mosaic-laboratory/normwear2` @ `3d1281c9...`) were not executed in the offline CPU test pass; run Section 3 or Section 4 once to populate `data/embeddings/deap/ppg/normwear2` and verify `--strict-full`.
- **3 s baseline bandpass edge transients:** Both `3 s` baselines (`192` samples @ `64 Hz`) and `30 s` windows (`1,920` samples) use the identical `0.5–8.0 Hz` order-2 `sosfiltfilt` filter to preserve distribution consistency for **P1-S10** subtraction; `padlen` guards prevent crashes, not edge transients on short segments.
- **Colab gated token passthrough:** While Web notebooks generated by `src/samav/compute/colab_notebook.py:267` include logic to read `HF_TOKEN` from Colab Secrets into memory, `src/samav/embeddings/job_spec.py:60` blocks `--backend colab` (including `--export-notebook`) whenever `requires_hf_token=true`. Use `--backend aws_spot` or `--backend local` if overriding to a gated checkpoint.
- **Automatic `dvc push` in `sync_run_bundle()` & MLflow artifact path split:** When `bundle.dvc_targets` is non-empty and `skip_dvc=False` (the default for `import-bundle` and remote `submit()`), `sync_run_bundle()` Phase B (`src/samav/compute/sync.py:421-460`) automatically executes `uv run --frozen --group mlops dvc push -- data/embeddings/deap/ppg/normwear2`. This runs before `dvc commit -f embed_ppg_normwear2` updates `dvc.lock` (risking a failed push / `sync_state="pending"` warning) and performs an exact sync that can uninstall `ui` or `[gpu]` from `.venv`. Pass `--skip-dvc` on `import-bundle` / remote `samav embed ppg` when locking manually, then run `uv run --no-sync dvc commit -f embed_ppg_normwear2`, `uv run --no-sync dvc push -- data/embeddings/deap/ppg/normwear2`, and commit `dvc.lock` in git. Also note the MLflow artifact path split: direct local runs log `embedding_audit.json` under `embeddings` (`src/samav/embeddings/eeg_pipeline.py:439`), whereas `sync_run_bundle()` logs `embedding_audit.json` and `run_bundle.json` under `compute` (`src/samav/compute/sync.py:385, 396`).
- **Deferred stories:** Frozen EDA (**EDAMAME**) embedding caching (`P1-S13`), per-subject resting-state centroid subtraction (`P1-S10`), Multimodal Teacher training (`P1-S11`), **MAHNOB-HCI** cardiac cache (`P1-S14`), and **WESAD** wrist motion gating (`Phase 4 / R4.1`).
