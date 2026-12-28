# P1-S11: Multimodal Teacher Training & Dual Checkpoints

## Overview

`P1-S11` trains, verifies, and versions the compact **Multimodal Teacher** ($L_T$, `eeg + ppg`, pre-wired for `P1-S13` `eda` under `full_multimodal`) and the **EEG-Only Teacher** ablation (`eeg`) across **P1-S04**'s leak-free **LOSO**, **LSO**, and **Bi-Disjoint** splits. It consumes **P1-S10** normalized embedding caches without refitting any scalers, enforces strict **dual-checkpoint reporting** ($V_K$ selected strictly on `role == "val"` vs. Fixed Final Epoch), saves pickle-free `.safetensors` checkpoints, exports **P1-S06**-aligned out-of-fold predictions (`oof_predictions.parquet`) for **P1-S12** and fold-matched active-role Teacher latents + logits (`teacher_latents.parquet`) for **P1-S16** and **Phase 2**, runs across **Local**, **Colab Pro** (CLI and 1-cell `.ipynb`), or **AWS Spot**, and adds **Page 9 (`09 Teacher Training`)** to the **SAMAV Workbench**.

### Plain-Language Glossary

| Term | Meaning |
| :--- | :--- |
| **$L_T$** | Shared compact Teacher latent embedding (`default d_L = 128`) learned from frozen foundation embeddings and distilled into the wearable Student in Phase 2. |
| **$V_K$ (`best_val.safetensors`)** | Epoch in `1..max_epochs` maximizing mean `role == "val"` AUROC across Valence and Arousal (tie-broken on lower `val_loss`, then earlier epoch). Never reads `role == "test"`. |
| **Fixed Final (`final_epoch.safetensors`)** | Deterministic checkpoint saved at `epoch == max_epochs`, always reported alongside $V_K$ so optimism gaps ($\Delta = \text{AUROC}_{V_K} - \text{AUROC}_{\text{Final}}$) remain visible. |
| **HALV (`stress`)** | High-Arousal Low-Valence quadrant (`valence_bin == 0` and `arousal_bin == 1`). Derived as $P(\text{stress}) = \text{clip}((1 - P(V=1)) \cdot P(A=1), 0, 1)$ in `float64`. |
| **Active roles** | `role in {"train", "val", "test"}` exported in `teacher_latents.parquet` (excluding `"excluded"` rows) for fold-matched Phase 2 distillation and `P1-S16` linear probes. |
| **Safetensors** | Pickle-free binary tensor format (`8-byte LE uint64 header_len + UTF-8 JSON header + contiguous F32 bytes`). CPU CI uses a pure-Python wire-compatible writer/validator (`_safetensors_io.py`). |

### Mode & Backend Comparison

| Dimension | `multimodal` (`eeg + ppg`) | `eeg_only` (`eeg`) | `local` (`mock` / `torch`) | `colab` (`--backend colab`) | `aws_spot` (`--backend aws_spot`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Output path (real)** | `data/teacher/deap/multimodal/` | `data/teacher/deap/eeg_only/` | Local disk | Synced back via `P1-S07` | Synced back via `P1-S07` |
| **Output path (synthetic)** | `data/synthetic/teacher/deap/multimodal/` | `data/synthetic/teacher/deap/eeg_only/` | Supported | **Rejected** (no idle GPU spend) | **Rejected** (no idle GPU spend) |
| **DVC stage** | `train_teacher_deap_multimodal` *(incl. `data/embeddings/deap/ppg/<ppg_encoder>` whenever `"ppg"` is in `encoders_by_mod`)* | `train_teacher_deap_eeg_only` *(EEG deps only)* | Manual `dvc repro` / `dvc push` | Registered for default encoders (`luna` / `normwear2`) | Pulls config-derived `processed`, `splits`, `normalized`, and (when `"ppg"` is in `encoders_by_mod`) raw `ppg` embeddings |
| **Trainer** | `torch` (default) or `mock` | `torch` (default) or `mock` | Both (`torch` needs `--extra gpu`) | `torch` only (`mock` **rejected**) | `torch` only (`mock` **rejected**) |
| **Default GPU profile** | — | — | CPU or local CUDA | `colab_gpu` (`T4`, `max_bundle_bytes=128 MiB`, `mount_gdrive_ro=True`) | `spot_gpu` (`L4`, or `heavy_gpu` for `--gpu L40S`, `128 MiB`) |
| **Byte-budget guard** | Checked pre-flight | Checked pre-flight | `<= max_parquet_bytes` (`256 MiB`) | `<= min(max_parquet_bytes, 128 MiB)` | `<= min(max_parquet_bytes, 128 MiB)` |
| **MLflow / RunBundle** | Experiment `samav-teacher` | Experiment `samav-teacher` | Direct MLflow (unless `--skip-cloud`) | `--emit-bundle` -> `sync_run_bundle()` + backfill `mlflow_run_id` | `--emit-bundle` -> `sync_run_bundle()` + backfill `mlflow_run_id` |

> **Pre-reserved `P1-S13` mode:** `eda` is rejected in `R1.2` with a `P1-S13` validation error. `P1-S13` will add `mode="full_multimodal"` (`data/teacher/deap/full_multimodal/`) so `R1.2` `multimodal` (`eeg + ppg`) benchmarks are never overwritten.

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

`P1-S11` introduces no new cloud buckets, Terraform resources, or `.env` keys. Only these external settings cannot be auto-set:

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **`SAMAV_MLFLOW_TRACKING_URI` / MLflow tunnel** *(optional live logging)* | Depends on whether the `dev` MLflow tunnel is running on your host. Already defaults to `http://127.0.0.1:5000` in `configs/tracking/mlflow.yaml`. | Start `uv run samav control-plane tunnel --env dev` in a separate terminal, set `SAMAV_MLFLOW_TRACKING_URI` only for non-default URIs, or pass `--skip-cloud`. |
| **AWS CLI / SSO credentials** *(optional DVC push & `aws_spot`)* | IAM user/SSO identity cannot be stored in the repo. | Run `aws configure` or `aws sso login` (or pass `--skip-dvc`). |
| **`compute.gdrive_cache_dir`** *(required for `--backend colab`)* | User-specific Google Drive mount path. Already defaults to `/content/drive/MyDrive/samav_cache` in `configs/compute/colab_gpu.yaml`. | Override with `-o compute.gdrive_cache_dir=...` when using a custom Drive path. |
| **Upstream cached artifacts** | `P1-S11` consumes existing `P1-S03` manifest, `P1-S04` splits, `P1-S08`/`P1-S09` embeddings (raw PPG when uncentered), and `P1-S10` normalized caches. | Generate or pull matching synthetic or real artifacts before training. |

> **Offline quick path:** You can train, verify, and inspect both `multimodal` and `eeg_only` teachers immediately on CPU using `--trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc` — no GPU packages, no cloud credentials, no Colab Drive, and no MLflow tunnel required.

### Prerequisites (OS & Dependency Groups)

`uv sync --frozen` performs an **exact** sync and removes omitted groups. Install the groups you need in one command. On Windows with WSL2, always invoke `wsl -d Ubuntu` (not bare `wsl` if Docker Desktop is the default distro) and isolate Linux venvs with `UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"` so Windows and Linux never share `.venv/` or `.terraform/` on the same checkout.

```powershell
# Windows PowerShell — lean CPU (CLI + Workbench UI + DVC/MLOps; supports --trainer mock)
uv sync --frozen --group ui --group mlops

# Windows PowerShell — add PyTorch + safetensors for local --trainer torch runs
uv sync --frozen --group ui --group mlops --extra gpu
```

```bash
# WSL2 Ubuntu / Linux / macOS — keep venv isolated from any Windows checkout
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"
uv sync --frozen --group ui --group mlops
# Add `--extra gpu` when running `--trainer torch` locally
```

---

## 2. Offline Synthetic Smoke Test (CI & Local CPU)

This matches `.github/workflows/ci.yml` and runs entirely offline without `torch` or `safetensors`. When `--trainer mock` is used (without `-o teacher=...`), the CLI automatically applies `teacher.latent_dim=32`, `teacher.proj_dim=32`, and `teacher.max_epochs=6` so both modes finish in seconds.

```powershell
# Windows PowerShell
# 1. Generate synthetic upstream prerequisites (skip any step already present)
uv run samav data run deap --synthetic --subjects 4 --skip-cloud
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc

# 2. Dry-run first (zero locks, zero writes; validates hashes and byte budget)
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --dry-run

# 3. Train & stage-verify both multimodal and eeg_only (writes data/synthetic/teacher/deap/{multimodal,eeg_only}/)
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc

# 4. Confirm staleness-proof cache hit (re-run without --force -> Cache Hit: True)
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc

# 5. Read-only 5-gate verification (text table or JSON envelope)
uv run samav teacher verify deap --mode all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc
uv run samav teacher verify deap --mode all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc --format json
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX shell — identical commands)
uv run samav data run deap --synthetic --subjects 4 --skip-cloud
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc

uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --dry-run
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc
# 4. Confirm staleness-proof cache hit (re-run without --force -> Cache Hit: True)
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav teacher verify deap --mode all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc
uv run samav teacher verify deap --mode all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc --format json
```

Expected exit code is `0`. All 5 gates verify provenance, dual `.safetensors` checkpoints, numerical hygiene, per-fold and pooled OOF $L_T$ anti-collapse (`> 1e-4`), and exact metric + `vk_epoch` recomputation.

---

## 3. Training Real DEAP Teachers Locally (PyTorch)

Requires the `[gpu]` extra (`torch` + `safetensors`) and cached real `P1-S10` normalized DEAP artifacts (`eeg/luna` and `ppg/normwear2`, plus raw `data/embeddings/deap/ppg/normwear2/` when PPG is uncentered).

```powershell
# Windows PowerShell (same flags on WSL2 / Linux / macOS)
# 1. Dry-run check (validates full dataset provenance, upstream SHAs, and estimated latent bytes)
uv run --frozen --extra gpu samav teacher train deap --mode all --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend local --dry-run

# 2. Train both Multimodal and EEG-Only Teachers offline
uv run --frozen --extra gpu samav teacher train deap --mode all --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend local --strict-full --skip-cloud --skip-dvc

# 3. Strict-full read-only verification
uv run samav teacher verify deap --mode all --eeg-encoder luna --ppg-encoder normwear2 --strict-full --skip-dvc
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX shell)
uv run --frozen --extra gpu samav teacher train deap --mode all --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend local --dry-run
uv run --frozen --extra gpu samav teacher train deap --mode all --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend local --strict-full --skip-cloud --skip-dvc
uv run samav teacher verify deap --mode all --eeg-encoder luna --ppg-encoder normwear2 --strict-full --skip-dvc
```

### Common Variations & Encoder Ablations

* **Single mode only:** pass `--mode multimodal` or `--mode eeg_only`.
* **Ad-hoc encoder ablation (e.g., REVE EEG):** pass `--teacher-dir` so you do not overwrite canonical `data/teacher/deap/multimodal/`. (`--teacher-dir`, `-o teacher=...`, `--export-notebook`, and `--emit-bundle` are rejected with `--mode all`.)
* **Hyperparameter override:** use repeatable `-o KEY=VAL` (for example `-o teacher.lr=0.0005 -o teacher.max_epochs=60`). Changing `teacher.*` or `seed` automatically invalidates any cached run.

```powershell
# Windows PowerShell (same flags on WSL2 / Linux / macOS)
uv run --frozen --extra gpu samav teacher train deap --mode multimodal --trainer torch --eeg-encoder reve --ppg-encoder normwear2 --teacher-dir data/teacher/deap/multimodal_reve --skip-cloud --skip-dvc
```

---

## 4. Remote GPU Training (Colab Pro CLI, Colab Web `.ipynb`, and AWS Spot)

Remote backends allow `--mode all --backend colab|aws_spot` (looping sequentially to submit two single-mode jobs) and reject `--mode all` only when combined with `--export-notebook`, `--emit-bundle`, `--teacher-dir`, or `-o teacher=...`. They reject `--synthetic` and `--trainer mock`, and validate estimated active-role `teacher_latents.parquet` bytes against `min(max_parquet_bytes, profile.max_bundle_bytes)` (`128 MiB` on `colab_gpu`, `spot_gpu`, and `heavy_gpu`). Always run `--dry-run` before provisioning a GPU.

### Colab Pro — CLI & 1-Cell Web Notebook Export

`colab` enforces `mount_gdrive_ro=True` and resolves upstream trees from `$SAMAV_COLAB_CACHE_RO` when `not synthetic`, no explicit `--*-dir` override is passed, and local `<data_dir>` lacks them.

For Colab Web notebook export, use **`--rclone-remote colab_gdrive:` by default** so the job folder is uploaded directly to your Colab Google Drive (`colab_gdrive:samav_jobs/<job_id>/`). Passing `--rclone-remote colab_gdrive:` implies `--sync-mode rclone`, `--output-mode drive`, `--no-embed-source`, and `AUTO_DISCONNECT=True`. (See [Doc-P1-S07.md](Doc-P1-S07.md#web-ui-fallback-no-colab-cli) for one-time `rclone` setup.)

```powershell
# Windows PowerShell (dry-runs and --export-notebook work on Windows; same flags on WSL2 / Linux / macOS)
# 1. Preview Colab CLI job spec
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --dry-run -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache

# 2. Preview or export & upload a 1-cell Colab Web .ipynb notebook via rclone (recommended default; requires single mode + --backend colab)
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --export-notebook --rclone-remote colab_gdrive: --dry-run --out-dir data/compute/notebooks -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --export-notebook --rclone-remote colab_gdrive: --out-dir data/compute/notebooks -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache

# 3. After running run_<job_id>.ipynb on colab.google.com, pull & import results via rclone
uv run samav compute import-bundle --rclone-remote colab_gdrive: --confirm-stopped
```

```bash
# WSL2 Ubuntu / Linux / macOS (dry-runs work without GPU or Colab auth)
# 1. Preview Colab CLI job spec
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --dry-run -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache

# 2. Preview or export & upload a 1-cell Colab Web .ipynb notebook via rclone (recommended default; requires single mode + --backend colab)
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --export-notebook --rclone-remote colab_gdrive: --dry-run --out-dir data/compute/notebooks -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --export-notebook --rclone-remote colab_gdrive: --out-dir data/compute/notebooks -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache

# 3. After running run_<job_id>.ipynb on colab.google.com, pull & import results via rclone
uv run samav compute import-bundle --rclone-remote colab_gdrive: --confirm-stopped

# 4. Live Colab CLI submit (repeat with --mode eeg_only; verifies locally & backfills mlflow_run_id on exit 0)
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
```

*(No-`rclone` fallback: omit `--rclone-remote` to export locally only with `--sync-mode none`, `--output-mode download`, and source embedded in the `.ipynb`, then upload manually to `colab.google.com` and download `/content/samav_out.tar.gz` via the **Files** sidebar.)*

Other notebook-export flags: `--gdrive-root`, `--sync-mode auto|mount|rclone|none`, `--output-mode download|drive`, `--embed-source/--no-embed-source`, and `--no-auto-disconnect`. *(Note: `-o compute.gdrive_cache_dir=...` only configures the in-Colab read-only cache mount path and does not trigger upload; omitting both `--rclone-remote` and `--sync-mode` currently defaults to `--sync-mode none` in the CLI.)*

### AWS Spot (`spot_gpu` / `heavy_gpu`)

`aws_spot` derives all pull and DVC target prefixes from config subdirs (`processed_subdir`, `splits_subdir`, `normalized_subdir`, `embeddings_subdir`, `teacher_subdir`), automatically including `data/<processed_subdir>`, `data/<splits_subdir>/<dataset>`, `data/<normalized_subdir>/<dataset>/eeg/<eeg_encoder>`, and—unconditionally whenever `"ppg"` is in `encoders_by_mod`—`data/<normalized_subdir>/<dataset>/ppg/<ppg_encoder>` plus `data/<embeddings_subdir>/<dataset>/ppg/<ppg_encoder>` in `dvc_pull_targets`. Passing `--gpu L40S` switches the default compute profile from `spot_gpu` to `heavy_gpu`.

> **Platform constraint:** `--backend aws_spot --dry-run` works on Windows PowerShell, but **live `--backend aws_spot` submission requires WSL2 Ubuntu, Linux, or macOS** because `skypilot[aws]` is gated on `sys_platform != 'win32'` in `pyproject.toml`.

```powershell
# Windows PowerShell — dry-run only (live submit requires WSL2 Ubuntu / Linux / macOS)
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend aws_spot --dry-run
uv run samav teacher train deap --mode eeg_only --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend aws_spot --dry-run
```

```bash
# WSL2 Ubuntu / Linux / macOS
# 1. Dry-run first (no cloud provisioning)
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend aws_spot --dry-run
uv run samav teacher train deap --mode eeg_only --trainer torch --eeg-encoder luna --backend aws_spot --dry-run

# 2. Live submit (repeat with --mode eeg_only; runs local verify_teacher() on exit 0)
uv run samav teacher train deap --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend aws_spot
uv run samav teacher train deap --mode eeg_only --trainer torch --eeg-encoder luna --backend aws_spot
```

> **Note:** On remote backends, `--backend colab` / `aws_spot` passes safe non-`compute.*` `-o` overrides (such as `-o teacher.lr=...`) to the remote worker automatically and rejects malformed overrides.

---

## 5. Logging to MLflow & Syncing with DVC

To log dual-checkpoint metrics (58 metrics) and `teacher_audit.json` to `dev` **MLflow** (`samav-teacher` experiment), keep the tunnel open in a dedicated terminal:

```powershell
# Terminal 1 — Windows PowerShell (identical command on WSL2 Ubuntu / Linux / macOS; leave running while logging)
uv run samav control-plane tunnel --env dev
```

```powershell
# Terminal 2 — Windows PowerShell (omit --skip-cloud; --force re-runs & logs even if cached)
$env:SAMAV_MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"  # optional when using default URI
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --force --skip-dvc
```

```bash
# Terminal 2 — WSL2 Ubuntu / Linux / macOS (POSIX shell)
export SAMAV_MLFLOW_TRACKING_URI="http://127.0.0.1:5000"  # optional when using default URI
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --force --skip-dvc
```

`dvc.yaml` registers two independent stages so PPG edits never invalidate `eeg_only`: `train_teacher_deap_multimodal` and `train_teacher_deap_eeg_only`.

```powershell
# Windows PowerShell (same commands on WSL2 / Linux / macOS)
uv run dvc dag
uv run dvc stage list
uv run dvc status train_teacher_deap_multimodal train_teacher_deap_eeg_only
uv run dvc repro train_teacher_deap_multimodal
uv run dvc repro train_teacher_deap_eeg_only

# Push tracked outputs to S3 remote (requires AWS CLI/SSO auth)
uv run samav control-plane sync-dvc --env dev
uv run dvc push
```

---

## 6. Using the SAMAV Workbench UI (Page 9: `09 Teacher Training`)

Requires the `ui` dependency group (`uv sync --frozen --group ui --group mlops`).

```powershell
# Windows PowerShell (same command on WSL2 / Linux / macOS)
uv run samav ui --host 127.0.0.1 --port 8501
```

Open `http://127.0.0.1:8501` and select **09 Teacher Training** from the sidebar. *(The page heading renders `09 — Multimodal teacher training & dual checkpoints`.)* Stop the server with `Ctrl+C`.

### Sidebar Controls & Defaults

All widgets use namespaced `teacher_*` session-state keys. Changing `(dataset, synthetic, mode, backend)` clears stale banners and resets `Dry-run` to `True` for remote backends (`colab` / `aws_spot`) and `False` for `local`.

| Control | Options / Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| **Dataset** (`teacher_dataset`) | `deap` | `deap` | Matches `configs/dataset/`. |
| **Synthetic mode** (`teacher_synthetic`) | Toggle | `true` | Switches between `data/synthetic/...` and real `data/...`. Encoder dropdowns do **not** auto-reset when toggling this. |
| **Teacher variant** (`teacher_mode`) | `multimodal`, `eeg_only`, `all` | `multimodal` | Selecting `all` trains both modes sequentially; KPI/curve/PCA panels inspect `multimodal`. |
| **EEG encoder** (`teacher_eeg_encoder`) | `mock`, `luna`, `reve` | `mock` | Switch manually to `luna` / `reve` for real runs. |
| **PPG encoder** (`teacher_ppg_encoder`) | `mock`, `normwear2` | `mock` | Switch manually to `normwear2` for real runs. |
| **Trainer** (`teacher_trainer`) | `mock`, `torch` | `mock` | After clicking **`Train & verify teacher`** with `torch` + `local` and `Dry-run` off in a lean CPU venv, displays an actionable warning banner (`uv sync --extra gpu`) without a traceback. |
| **Backend** (`teacher_backend`) | `local`, `colab`, `aws_spot` | `local` | Remote backends lock `Dry-run` to `true` on switch. |
| **Dry-run** (`teacher_dry_run`) | Checkbox | `false` (`local`) / `true` (remote) | Validates plans without writing artifacts or provisioning GPUs. |
| **Force retrain** (`teacher_force`) | Checkbox | `false` | Bypasses staleness-proof cache hit. |
| **Train & verify teacher** (`teacher_run_btn`) | Button | — | Runs immediately (no confirmation dialog; both local and remote runs on Page 9 always pass `skip_cloud=True, skip_dvc=True, strict_full=False`). |

### Main Panels, KPIs & Interactive Charts

* **Empty / incomplete state:** When `teacher_audit.json` is absent (including after an interrupted promotion), Page 9 shows an info callout with the exact reproducible `samav teacher train ...` command rather than reading unverified Parquets.
* **KPI row (5 metrics):** `5-gate status` (`PASS`/`FAIL`), `Bi-Disjoint AUROC (V_K)` (delta vs. Final), `LOSO AUROC (V_K)` (delta vs. Final), `OOF L_T std (pooled / min-fold)`, and `Parameters`.
* **Dual-checkpoint leaderboard vs. P1-S06 classical baselines:** Grouped Plotly bar chart comparing `Multimodal Teacher (VK/FINAL)`, `EEG-Only Teacher (VK/FINAL)`, and `P1-S06` classical baselines across `valence`, `arousal`, and `stress`. Selectors: **Evaluation protocol** (defaults to `bi_disjoint`) and **Metric** (`auroc`, `macro_f1`, `balanced_accuracy`). Missing `eeg_only` or `P1-S06` artifacts show graceful informational callouts.
* **Per-fold training & validation curves:** Plotly dual-axis chart of `train_loss`, `val_loss`, and `val_auroc_mean` with a dashed vertical marker at `V_K (epoch <k>)`, filtered by **Fold ID**.
* **OOF Teacher latent space (2D PCA of $L_T$):** `@st.cache_data`-cached (invalidated via `lstat()` `StatToken` tuples) scatter plot of `role == "test"` rows from `teacher_latents.parquet`. Selectors: **Checkpoint** (`vk`, `final`), **Fold basis scope** (defaults to `0` so all vectors share one fold's trained latent basis; optional `pooled_test` shows a cross-fold rotation caption), and **Color by** (`quadrant`, `subject_id`, `valence_bin`, `arousal_bin`).

### CLI-Only Capabilities

Use `samav teacher train|verify` for `--export-notebook`, `--strict-full`, `--gpu`, `--format json`, path overrides (`--data-dir`, `--processed-dir`, `--splits-dir`, `--embeddings-dir`, `--normalized-dir`, `--teacher-dir`, `--config-dir`), live MLflow/DVC logging, and custom Hydra `-o KEY=VAL` overrides.

---

## Common Operations & Troubleshooting

### Day-2 Commands

```powershell
# Windows PowerShell (same commands on WSL2 / Linux / macOS)
# Force retrain and re-verify both modes locally
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --force --skip-cloud --skip-dvc

# Machine-readable verification for CI / P1-S12 gating
uv run samav teacher verify deap --mode all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc --format json

# Check DVC status for both independent stages
uv run dvc status train_teacher_deap_multimodal train_teacher_deap_eeg_only
```

### Troubleshooting Table

| Symptom / Error | Cause | Fix |
| :--- | :--- | :--- |
| `PyTorch/safetensors '[gpu]' extras are required for --trainer torch` | Running `--trainer torch` locally in a CPU-only venv. | Run `uv sync --frozen --group ui --group mlops --extra gpu`, use `--trainer mock` (synthetic), or use `--backend colab` / `aws_spot`. |
| `EDA modality is reserved for P1-S13 (mode='full_multimodal')` | Passed `eda` in `TeacherConfig.modalities`. | `R1.2` supports `eeg` and `ppg` only; wait for `P1-S13`. |
| `--teacher-dir cannot be combined with --mode all` *(or `-o teacher=...`, `--export-notebook`, `--emit-bundle`)* | Single-mode option passed with `--mode all`. | Pass `--mode multimodal` or `--mode eeg_only`, or remove the single-mode flag. |
| `Pre-flight active-role teacher_latents.parquet byte budget exceeded` | High `k_folds` or `latent_dim` exceeds `max_parquet_bytes` (`256 MiB`) or remote `profile.max_bundle_bytes` (`128 MiB`). | Reduce `k_folds` or `teacher.latent_dim`, or raise `teacher.max_parquet_bytes` / `compute.max_bundle_bytes` (schema max `256 MiB`). |
| `Synthetic teacher training is not staged on remote ...` / `Mock teacher trainer is not allowed on remote ...` | Guard blocking idle remote GPU spend. | Run `--synthetic` / `--trainer mock` with `--backend local`, or use real data + `--trainer torch` remotely. |
| `Colab non-synthetic teacher training requires compute.gdrive_cache_dir` | `compute.gdrive_cache_dir` was set to `null`. | Pass `-o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache`. |
| `SHA-256 drift` on raw PPG `window_embeddings.parquet` | Uncentered PPG embeddings changed after `P1-S10` normalization. | Re-run `samav norm run deap --modality ppg --force`, then re-run `samav teacher train`. |
| `per-fold oof l_t collapsed` / `pooled oof l_t collapsed` *(Gate 4 fail)* | OOF `role == "test"` latent median per-dim std `<= anti_collapse_min_median_std` (`1e-4`). | Inspect learning rate, dropout, weight decay, and normalized input variance; re-run with `--force`. |
| `legacy-serialization or ZIP header` / `Orphan file(s) detected under checkpoints/` *(Gate 2 fail)* | Corrupt, non-safetensors, or unexpected extra file in `checkpoints/`. | Re-run `samav teacher train ... --force` to rebuild and atomically swap `checkpoints/`. |
| `Atomic promotion of teacher artifacts failed (rolled back=complete)` *(or `rolled back=partial; backup preserved`)* | OS error during swap (e.g., locked file handle). On `complete`, the prior healthy cache is restored and `.backup_<uuid>` is removed; on `partial; backup preserved`, `.backup_<uuid>` is kept for manual recovery. | Close any process holding Parquet/checkpoint handles, recover from `.backup_<uuid>` if `partial`, and re-run `samav teacher train ... --force`. |
| `MLflow tracking skipped/failed` *(non-fatal warning)* | MLflow tunnel is down (wrapped `TrackingError`/HTTP `connection refused`) or restarting (empty reply). | Start `uv run samav control-plane tunnel --env dev` in Terminal 1, or pass `--skip-cloud`. |
| `Recovered stale pipeline lock: <path>` *(non-fatal warning)* | Previous crashed run left `.teacher.lock` past `stale_lock_ttl_seconds`. | Automatic recovery occurs; no manual deletion required. |
| `Invalid manifest valence_bin/arousal_bin` | Non-`{0, 1}` integer or bool label in `manifest.parquet`. | Re-run `samav data verify deap` / `samav data run deap`. |
| Slow/quiet training step on CPU or GPU | Pure-PyTorch fold training buffers stdout across 15+ folds (especially with `max_epochs=40`). | Expected behavior; run `--dry-run` first to verify fold count and estimated bytes, or check GPU utilization (`nvidia-smi`). |

---

## Appendix: Architecture & Reference

### Configuration Profiles (`configs/teacher/*.yaml`)

Composed into `configs/config.yaml` via `- teacher: default` (zero `${oc.env:...}` tokens). `TeacherConfig` has **22 flat fields** (`222 + 22 = 244 <= 256` `MAX_RUN_PARAMS`; `+ 7` `teacher_*` `RunBundle` params `= 251 <= 256`).

| Key | `default.yaml` | `eeg_only.yaml` | `mock.yaml` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `mode` / `modalities` | `multimodal` / `[eeg, ppg]` | `eeg_only` / `[eeg]` | `multimodal` / `[eeg, ppg]` | `full_multimodal` reserved for `P1-S13` |
| `latent_dim` / `proj_dim` | `128` / `128` | `128` / `128` | `32` / `32` | Auto-overridden to `32` by CLI `--trainer mock` |
| `max_epochs` / `batch_size` | `40` / `64` | `40` / `64` | `6` / `64` | Auto-overridden to `6` by CLI `--trainer mock` |
| `lr` / `weight_decay` / `dropout` | `0.001` / `0.01` / `0.3` | same | same | `AdamW` + `CosineAnnealingLR` |
| `grad_clip_norm` / `label_smoothing` / `pos_weight_max` | `1.0` / `0.0` / `10.0` | same | same | `pos_weight` clamped `[1/max, max]` on `train` only |
| `pred_threshold` / `anti_collapse_min_median_std` | `0.5` / `0.0001` | same | same | Gate 3 threshold & Gate 4 std floor |
| `max_param_count` | `1000000` | same | same | Hard parameter cap on `TeacherFusionNet` |
| `teacher_subdir` / `synthetic_teacher_subdir` | `teacher` / `synthetic/teacher` | same | same | Distinct safe relative paths |
| `mlflow_experiment_name` | `samav-teacher` | same | same | MLflow experiment name |
| `max_parquet_bytes` / `max_checkpoint_bytes` / `max_audit_json_bytes` | `268435456` / `33554432` / `4194304` | same | same | `256 MiB` / `32 MiB` / `4 MiB` |
| `ui_cache_entries` | `16` | same | same | Page 9 `@st.cache_data` limit |

Compute profile update (`configs/compute/{colab_gpu,spot_gpu,heavy_gpu}.yaml`): `max_bundle_bytes` raised from `52428800` (`50 MiB`) to `134217728` (`128 MiB`); `ComputeConfig.max_bundle_bytes` schema ceiling raised to `268_435_456` (`256 MiB`).

### Persisted Outputs (`data/[synthetic/]teacher/<dataset>/<mode>/`)

Only these 5 declared artifacts remain after a clean run (`.teacher.lock` and staging files are cleaned in `finally`; `.backup_<uuid>` is removed after `teacher_audit.json` succeeds, and is kept only on the rare `rolled back=partial; backup preserved` failure outcome):

* **`checkpoints/<protocol>/fold_<f>/{best_val,final_epoch}.safetensors`**: `F32` state-dict tensors (`projectors.{m}.{0,1}.{weight,bias}`, `fusion.{0,1,4,5}.{weight,bias}`, `head_valence.{weight,bias}`, `head_arousal.{weight,bias}`) + `__metadata__`.
* **`oof_predictions.parquet`** *(strictly `role == "test"`, non-nullable `zstd`, `P1-S06`-aligned)*: `protocol: string`, `model_name: string`, `checkpoint_type: string`, `target: string`, `fold_id: int64`, `window_id: int64`, `subject_id: string`, `y_true: int64`, `y_prob: float64`, `y_pred: int64`.
* **`teacher_latents.parquet`** *(active `role in {"train", "val", "test"}`, non-nullable `zstd`, `use_dictionary=["protocol", "checkpoint_type", "role", "subject_id"]`)*: `protocol: string`, `fold_id: int64`, `checkpoint_type: string`, `role: string`, `window_id: int64`, `subject_id: string`, `logit_valence: float32`, `logit_arousal: float32`, `lt_0..lt_{d_L-1}: float32`.
* **`training_history.parquet`** *(non-nullable `zstd`)*: `protocol: string`, `fold_id: int64`, `epoch: int32`, `train_loss: float64`, `val_loss: float64`, `val_auroc_valence: float64`, `val_auroc_arousal: float64`, `val_auroc_mean: float64`.
* **`teacher_audit.json`** *(commit marker written last)*: Pydantic v2 `TeacherAuditReport` (`schema_version="1.0"`).

### MLflow / `RunBundle` Params (Non-Colliding `teacher_*` Keys)

`teacher_mode`, `teacher_model_name`, `teacher_trainer`, `teacher_param_count`, `teacher_manifest_sha256`, `teacher_eeg_encoder`, and (for `multimodal`) `teacher_ppg_encoder`. Metrics: 54 pooled OOF metrics (`<protocol>.<ckpt>.<target>.{balanced_accuracy,macro_f1,auroc}`) + 4 latent std metrics (`latent.<ckpt>.{pooled_median_std,min_fold_median_std}`). `RunBundle.artifact_rel_paths` stores the `data_dir`-relative POSIX path to `teacher_audit.json` (e.g., `teacher/deap/multimodal/teacher_audit.json`).

### Exact Environment Variables

| Variable | Effect & Scope |
| :--- | :--- |
| `SAMAV_COLAB_CACHE_RO` | Read-only upstream cache root fallback across `processed`, `splits`, `embeddings`, and `normalized` trees when `not synthetic` and no explicit `--*-dir` override is passed. Auto-populated by remote Colab workers (`colab.py`); not a user `.env` or container var in `.env.example` / `infra/control-plane/docker-compose.yml`. |
| `SAMAV_BUNDLE_ID` | Optional override for the emitted `RunBundle` ID when running remote workers (`--emit-bundle`). Auto-populated by remote workers (`colab.py`, `aws_spot.py`); not a user `.env` or container var in `.env.example` / `infra/control-plane/docker-compose.yml`. |
| `SAMAV_SKIP_CLOUD` | Accepted truthy values: `1`, `true`, `yes` (case-insensitive) force `skip_cloud=True` in local CLI commands. Auto-injected as `"1"` inside remote workers (`colab.py`, `aws_spot.py`); absent from `.env.example` and `infra/control-plane/docker-compose.yml`. |
| `SAMAV_MLFLOW_TRACKING_URI` | Local client setting overriding the MLflow URI (defaults to `http://127.0.0.1:5000` in `configs/tracking/mlflow.yaml`). Present in `.env.example`; not forwarded by `infra/control-plane/docker-compose.yml`. |
| `UV_PROJECT_ENVIRONMENT` | Local shell only; isolates Linux/WSL2 venv from Windows `.venv/`. |

### CLI Subcommands & Exit Codes

* **`samav teacher train <dataset>`**: `--mode multimodal|eeg_only|all` (`multimodal`), `--trainer torch|mock` (`torch`), `--backend local|colab|aws_spot` (`local`), `--gpu CPU|T4|L4|A10G|A100|L40S`, `--export-notebook`, `--out-dir`, `--gdrive-root`, `--sync-mode auto|mount|rclone|none`, `--rclone-remote`, `--output-mode download|drive`, `--embed-source/--no-embed-source`, `--no-auto-disconnect`, `--eeg-encoder luna|reve|mock` (`luna`), `--ppg-encoder normwear2|mock` (`normwear2`), `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--embeddings-dir`, `--normalized-dir`, `--teacher-dir`, `--config-dir`, `-o/--override` *(plus hidden remote-worker flags `--emit-bundle`, `--reported-backend`, `--reported-profile`, `--bundle-dvc-target`)*.
* **`samav teacher verify <dataset>`**: `--mode multimodal|eeg_only|all` (`multimodal`), `--eeg-encoder luna|reve|mock` (`luna`), `--ppg-encoder normwear2|mock` (`normwear2`), `--synthetic`, `--strict-full`, `--skip-dvc`, path overrides, `--config-dir`, `-o/--override`, `--format text|json` (`text`).
* **Exit codes:** `0` = success (all gates passed / dry-run valid); `1` = validation, provenance, guard, or verification failure (including passing a valid `EncoderName` for the wrong modality, e.g., `--eeg-encoder normwear2`, because both encoder options are typed as `EncoderName` and fail inside `resolve_encoders_for_mode()` with `TeacherError`); `2` = invalid CLI option or unknown choice rejected by Typer.

### Key Modules & Test Results

* Core engine (`pandas`-free, pickle-free; lazy-torch isolated strictly to `model.py` and `trainer_torch.py`): `src/samav/teacher/{__init__,schemas,_safetensors_io,_metrics,data_loader,model,trainer_torch,trainer_mock,job_spec,pipeline,verifier}.py`
* Errors, config, CLI & UI: `src/samav/errors.py` (`TeacherError`), `src/samav/config/schema.py` (`TeacherConfig`, `ComputeConfig.max_bundle_bytes <= 256 MiB`), `src/samav/cli/main.py` (`teacher_app`), `src/samav/cli/teacher.py`, `src/samav/ui/app.py`, `src/samav/ui/teacher_helpers.py`, `src/samav/ui/pages/09_teacher_training.py`
* Repo & CI wiring: `configs/teacher/{default,eeg_only,mock}.yaml`, `configs/config.yaml`, `configs/compute/{colab_gpu,spot_gpu,heavy_gpu}.yaml`, `dvc.yaml`, `.gitignore`, `.dockerignore`, `.github/workflows/ci.yml`
* Tests: `tests/test_teacher_pipeline.py`, `tests/test_teacher_verifier.py`, `tests/test_ui_teacher.py`, `tests/test_boundaries.py`, `tests/test_repo_hygiene.py`
* Verified test report (27/27 checks passing; `334 passed, 4 skipped, 1 warning` run locally in a CPU-only Windows PowerShell test environment): [../.sdlc/test_results/P1-S11.md](../.sdlc/test_results/P1-S11.md)

---

## Limitations & Known Issues

* **Real DEAP `--trainer torch` run requires `[gpu]` extra:** In lean CPU environments where `torch` and `safetensors` are absent, `test_torch_trainer_and_safetensors_interop` skips cleanly and real DEAP training must run in a `[gpu]` environment, Colab Pro, or AWS Spot.
* **Live `--backend aws_spot` requires WSL2 / Linux / macOS:** `skypilot[aws]` is gated on `sys_platform != 'win32'` in `pyproject.toml`; Windows PowerShell supports `--dry-run` only.
* **Page 9 encoder dropdowns & title casing:** Toggling `Synthetic mode` in Page 9 does not auto-reset `teacher_eeg_encoder` / `teacher_ppg_encoder`; both local and remote runs on Page 9 always pass `skip_cloud=True, skip_dvc=True, strict_full=False`; and the sidebar label (`09 Teacher Training` in `src/samav/ui/app.py`) uses shorter title casing than the page heading (`09 — Multimodal teacher training & dual checkpoints` in `src/samav/ui/pages/09_teacher_training.py`).
* **Deferred to later stories:** paired subject-level bootstrap CIs & Gate 1 (`P1-S12`), EDA modality under `full_multimodal` (`P1-S13`), MAHNOB-HCI validation (`P1-S14`, `P1-S15`), subject-identity linear probe audit on $L_T$ (`P1-S16`), and Teacher freeze (`P1-S17`).
