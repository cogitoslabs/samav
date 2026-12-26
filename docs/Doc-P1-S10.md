# P1-S10: Per-Subject Baseline Normalization

## Overview

`P1-S10` removes individual physiological resting-state trait bias, `30 s`-vs-`3 s` duration offsets, and cross-modality/cross-fold scale drift from cached frozen foundation embeddings (**P1-S08** EEG and **P1-S09** PPG, pre-wired for **P1-S13** EDA) with mathematically verified zero data leakage. It runs in seconds on CPU using only **NumPy**, **PyArrow**, and **Pydantic** (no `torch`, `scipy`, or `sklearn` in core modules), versions outputs with **DVC** and **MLflow**, exposes `samav norm run` / `samav norm verify`, and adds **Page 8 (`08 Baseline normalization`)** to the **SAMAV Workbench**.

### Plain-Language Glossary

| Term | Meaning |
| :--- | :--- |
| **ISVR** | Inter-Subject Variance Ratio (`0..1`): window-weighted fraction of total embedding variance explained by differences between subjects' trial-window centroids. |
| **Pre-trial baseline centroid** | Per-subject average vector over that subject's unlabeled `3 s` pre-trial resting snippets (`40` trials = `120 s` on full DEAP). |
| **Fold-local z-score** | Per-dimension `(x - mean) / std` using population statistics (`ddof=0`, clamped at `zscore_eps = 1e-6`) fitted strictly on `role == "train"` rows of each `(protocol, fold_id)`. |
| **Calm calibration fallback** | Automatic per-fold fallback from `low_arousal_or_neutral_train` to `all_train` when a fold has fewer than `min_calibration_windows` (`32`) calm/neutral training windows. Logged in `calibration_fallback_folds`. |
| **Stale artifact hygiene** | When centering is disabled (`false`), pre-existing `window_embeddings_centered.parquet` and `subject_centroids.parquet` are unlinked under `.norm.lock` and Gate 1 fails if they remain on disk. |

### Locked Per-Modality Normalization Comparison

| Modality (Default Encoder) | Allowed Encoders | Baseline Centering (`120 s` pre-trial) | Fold-Local Z-Score (`ddof=0`) | Calibration Subset | Emitted Artifacts | Output Path (Real) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`eeg`** (`luna`) | `luna`, `reve`, `mock` | **Yes** (`true`) | **Yes** (`true`, post-centering) | `all_train` | `window_embeddings_centered.parquet`, `subject_centroids.parquet`, `fold_stats.parquet`, `normalization_audit.json` | `data/normalized/deap/eeg/<encoder>/` |
| **`ppg`** (`normwear2`) | `normwear2`, `mock` | **No** (`false`; Hydra ablation optional) | **Yes** (`true`) | `low_arousal_or_neutral_train` (`>= 32`, else `all_train` fallback) | `fold_stats.parquet`, `normalization_audit.json` *(stale centered files unlinked)* | `data/normalized/deap/ppg/<encoder>/` |
| **`eda`** *(pre-wired for `P1-S13`)* | — | **No** (`false`) | **Yes** (`true`) | `low_arousal_or_neutral_train` | `fold_stats.parquet`, `normalization_audit.json` | Not yet active in CLI (`P1-S13`) |

> **Why EEG and PPG differ:** EEG subtracts each subject's unlabeled pre-trial resting centroid, then applies an `all_train` post-centering z-score to remove the `30 s`-vs-`3 s` duration shift and match unit-variance scale with PPG entering `P1-S11` fusion. PPG leaves raw windows uncentered by default and anchors zero using strictly `role == "train"` calm/neutral windows (`(arousal_bin == 0) | is_neutral_arousal`, valence-agnostic). Synthetic runs write under `data/synthetic/normalized/<dataset>/<modality>/<encoder>/` so real and synthetic caches never mix.

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

`P1-S10` introduces no new cloud infrastructure, secrets, buckets, or `.env` keys. Only these external settings cannot be auto-set:

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **`SAMAV_MLFLOW_TRACKING_URI` / MLflow tunnel** *(optional live logging)* | Depends on whether the `dev` MLflow tunnel is running on your host; `.env` is not auto-loaded. Already defaults to `http://127.0.0.1:5000` in `configs/tracking/mlflow.yaml` — override only for non-default URIs. | Open `uv run samav control-plane tunnel --env dev`, set `SAMAV_MLFLOW_TRACKING_URI` if non-default, or pass `--skip-cloud`. |
| **AWS CLI / SSO credentials** *(optional DVC push)* | User/account IAM identity cannot be stored in the repository. | Run `aws configure` or `aws sso login` before `dvc push` (or pass `--skip-dvc`). |
| **Upstream cached inputs** | `P1-S10` normalizes already-canonicalized manifests, splits, and embeddings. | Ensure `P1-S03` (`manifest.parquet`), `P1-S04` (`splits/<dataset>/`), `P1-S08` (EEG embeddings), and `P1-S09` (PPG embeddings) exist for your target mode (synthetic or real). |

> **Offline quick path:** You can run, verify, and inspect normalization right away using `--synthetic --eeg-encoder mock --ppg-encoder mock --skip-cloud --skip-dvc` with no GPU packages, no cloud credentials, and no MLflow tunnel.

### Prerequisites (Core, UI, and MLOps)

`uv sync --frozen` performs an **exact** sync by default and removes omitted groups. Install the groups you need in a single command (on Linux/WSL2, run inside `wsl -d Ubuntu` — never bare `wsl` if Docker Desktop is default — and set `UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"` so Linux and Windows never share `.venv/` or `.terraform/` on the same checkout):

```powershell
# Recommended offline setup: core CLI + Workbench UI + DVC/MLOps
uv sync --frozen --group ui --group mlops
```

```bash
# WSL2 Ubuntu / POSIX shell (keep venv isolated from Windows checkout)
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"
uv sync --frozen --group ui --group mlops
```

---

## 2. Offline Synthetic Smoke Test (CI & Local CPU)

This workflow mirrors `.github/workflows/ci.yml` and verifies both EEG (centered + `all_train` z-score) and PPG (uncentered + calm/neutral z-score) on pure CPU.

```powershell
# Windows PowerShell
# 1. Generate synthetic upstream prerequisites (skip any step already present)
uv run samav data run deap --synthetic --subjects 4 --skip-cloud
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc

# 2. Preview plan and validate upstream hashes/schemas (no locks or writes)
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --dry-run

# 3. Run normalization & 5-gate staging verification (writes data/synthetic/normalized/deap/...)
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc

# 4. Confirm idempotent cache hit (re-run without --force -> Cache Hit = yes)
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc

# 5. Read-only verification (text table or machine-readable JSON)
uv run samav norm verify deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc
uv run samav norm verify deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc --format json
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX shell — identical commands)
uv run samav data run deap --synthetic --subjects 4 --skip-cloud
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc

uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --dry-run
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc
uv run samav norm verify deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc
uv run samav norm verify deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc --format json
```

All commands exit `0` when every gate passes. On the 4-subject synthetic fixture (`k=4`), every fold retains `>= 88` calm/neutral train windows, so `Fallbacks` is `0`.

---

## 3. Normalizing Real DEAP Foundation Embeddings

With real canonical DEAP (`data/processed/deap/manifest.parquet`), splits (`data/splits/deap/`), and cached `luna` / `normwear2` embeddings (`data/embeddings/deap/{eeg/luna,ppg/normwear2}/`) already present locally:

```powershell
# Windows PowerShell
# 1. Dry-run check (verifies upstream audits, split leakage checks, and SHA-256 chains; writes nothing)
uv run samav norm run deap --modality all --dry-run

# 2. Normalize default targets (eeg/luna + ppg/normwear2) offline
uv run samav norm run deap --modality all --skip-cloud --skip-dvc

# 3. Strict-full read-only verification (enforces expected_trials_per_subject = 40 per subject)
uv run samav norm verify deap --modality all --strict-full --skip-dvc
uv run samav norm verify deap --modality all --strict-full --skip-dvc --format json
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX shell — identical commands)
uv run samav norm run deap --modality all --dry-run
uv run samav norm run deap --modality all --skip-cloud --skip-dvc
uv run samav norm verify deap --modality all --strict-full --skip-dvc
uv run samav norm verify deap --modality all --strict-full --skip-dvc --format json
```

### Common Variations & Ablations

Single-modality overrides (`--embeddings-dir`, `--normalized-dir`, and `-o embeddings=...`) require `--modality eeg` or `--modality ppg` (passing them with `--modality all` exits `1` to prevent ambiguous routing).

```powershell
# Windows PowerShell (same flags on WSL2 / Linux / macOS)
# Normalize alternative EEG encoder (REVE, D=512)
uv run samav norm run deap --modality eeg --eeg-encoder reve --skip-cloud --skip-dvc

# Ablation: enable pre-trial centering on PPG (emits centered Parquet files)
uv run samav norm run deap --modality ppg --ppg-encoder normwear2 --force --skip-cloud --skip-dvc -o normalization.ppg.apply_subject_baseline_centering=true

# Revert PPG back to uncentered default (unlinks stale centered Parquet files under .norm.lock)
uv run samav norm run deap --modality ppg --ppg-encoder normwear2 --force --skip-cloud --skip-dvc

# Ablation: switch PPG calibration subset to all_train
uv run samav norm run deap --modality ppg --ppg-encoder normwear2 --force --skip-cloud --skip-dvc -o normalization.ppg.fold_calibration_subset=all_train

# Ablation: disable post-centering fold z-score flag (fold_stats.parquet is still emitted & verified)
uv run samav norm run deap --modality eeg --eeg-encoder luna --force --skip-cloud --skip-dvc -o normalization.eeg.apply_fold_local_zscore=false
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX shell)
uv run samav norm run deap --modality eeg --eeg-encoder reve --skip-cloud --skip-dvc
uv run samav norm run deap --modality ppg --ppg-encoder normwear2 --force --skip-cloud --skip-dvc -o normalization.ppg.apply_subject_baseline_centering=true
uv run samav norm run deap --modality ppg --ppg-encoder normwear2 --force --skip-cloud --skip-dvc
uv run samav norm run deap --modality ppg --ppg-encoder normwear2 --force --skip-cloud --skip-dvc -o normalization.ppg.fold_calibration_subset=all_train
uv run samav norm run deap --modality eeg --eeg-encoder luna --force --skip-cloud --skip-dvc -o normalization.eeg.apply_fold_local_zscore=false
```

---

## 4. Logging to MLflow & Syncing with DVC

To record `normalization_audit.json`, suppression metrics, and lineage hashes in `dev` **MLflow** (`samav-normalization` experiment), keep the tunnel running in a dedicated terminal (`SAMAV_MLFLOW_TRACKING_URI` defaults to `http://127.0.0.1:5000` in `configs/tracking/mlflow.yaml`; set it only when overriding to a non-default URI):

```powershell
# Terminal 1 — Windows PowerShell (leave running while logging)
uv run samav control-plane tunnel --env dev
```

```powershell
# Terminal 2 — Windows PowerShell (run normalization without --skip-cloud; --force re-logs even if cached)
$env:SAMAV_MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"  # optional when using default URI
uv run samav norm run deap --modality all --force --skip-dvc
```

```bash
# Terminal 2 — WSL2 Ubuntu / Linux / macOS (POSIX shell)
export SAMAV_MLFLOW_TRACKING_URI="http://127.0.0.1:5000"  # optional when using default URI
uv run samav norm run deap --modality all --force --skip-dvc
```

To reproduce, inspect, and push the `normalize_deap` stage in `dvc.yaml` (leaf per-encoder outputs: `data/normalized/deap/eeg/luna` and `data/normalized/deap/ppg/normwear2`):

```powershell
# Windows PowerShell
# Inspect DAG, stages, and drift
uv run dvc dag
uv run dvc stage list
uv run dvc status normalize_deap

# Reproduce the pipeline stage locally
uv run dvc repro normalize_deap

# Configure DVC remote from Terraform outputs (only if not yet configured; supports --dry-run)
uv run samav control-plane sync-dvc --env dev

# Push tracked outputs to the configured remote (requires AWS CLI/SSO auth)
uv run dvc push
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX shell — identical commands)
uv run dvc dag
uv run dvc stage list
uv run dvc status normalize_deap
uv run dvc repro normalize_deap
uv run samav control-plane sync-dvc --env dev
uv run dvc push
```

---

## 5. Using Normalized Outputs in Downstream Code (`P1-S11`)

Always read `normalization_audit.json` to check `centered_artifacts_emitted` and `apply_fold_local_zscore`, then apply fold statistics via the reusable helpers in `samav.normalization.fold_scaler`. Both `pyarrow.Table` and `pandas.DataFrame` are accepted and returned with identical column order and dtypes (with zero top-level `pandas` import in `samav.normalization`).

```python
import json
from pathlib import Path
import pyarrow.parquet as pq
from samav.normalization.fold_scaler import apply_fold_zscore, extract_fold_zscore_params

norm_dir = Path("data/normalized/deap/eeg/luna")
raw_emb_dir = Path("data/embeddings/deap/eeg/luna")
audit = json.loads((norm_dir / "normalization_audit.json").read_text(encoding="utf-8"))

src_path = (
    norm_dir / "window_embeddings_centered.parquet"
    if audit["centered_artifacts_emitted"]
    else raw_emb_dir / "window_embeddings.parquet"
)
embeddings = pq.read_table(src_path)  # or pd.read_parquet(src_path)
fold_stats = pq.read_table(norm_dir / "fold_stats.parquet")

if audit["apply_fold_local_zscore"]:
    standardized = apply_fold_zscore(embeddings, fold_stats, protocol="loso", fold_id=0)
    mean_vec, std_vec = extract_fold_zscore_params(fold_stats, "loso", 0)
```

---

## 6. SAMAV Workbench UI — Page 8 (`08 Baseline normalization`)

### Launch

Requires `--group ui` (`streamlit` + `plotly`). Runs identically on Windows, WSL2, Linux, and macOS as a local CPU web app:

```powershell
# Windows PowerShell
uv run samav ui --host 127.0.0.1 --port 8501
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX shell)
uv run samav ui --host 127.0.0.1 --port 8501
```

Open `http://127.0.0.1:8501` and select **08 Baseline normalization** in the sidebar. *(Note: the Workbench landing page callout at `src/samav/ui/app.py:19` labels it **08 Baseline Normalization**, while Page 8 itself renders `08 Baseline normalization` at `src/samav/ui/pages/08_baseline_normalization.py:204`.)* (If the server is running, stop it with `Ctrl+C`.)

### Sidebar Controls & Defaults

All widgets use namespaced `norm_*` session-state keys. Changing `(dataset, mode, modality, eeg_encoder, ppg_encoder)` clears stale success/error banners automatically.

| Control | Options / Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| **Dataset** (`norm_dataset`) | `deap` | `deap` | Matches `configs/dataset/`. |
| **Mode** (`norm_mode`) | `Synthetic`, `Real` | `Synthetic` | Switching mode automatically resets `Skip cloud (MLflow/DVC)` to match (`true` for Synthetic, `false` for Real). |
| **Modality** (`norm_modality`) | `eeg`, `ppg`, `all` | `eeg` | Selecting `all` adds an **Inspect modality** segmented control (`eeg` / `ppg`) in the main area. |
| **EEG encoder** (`norm_eeg_encoder`) | `luna`, `reve`, `mock` | `mock` *(on initial `Synthetic` load; unchanged after switching `Mode`)* | Keyed widget is **not** reset in `st.session_state` when `Mode` changes (unlike `norm_skip_cloud`). Switching `Mode` from `Synthetic` to `Real` leaves it on `mock` — select `luna` (or `reve`) manually for real runs. |
| **PPG encoder** (`norm_ppg_encoder`) | `normwear2`, `mock` | `mock` *(on initial `Synthetic` load; unchanged after switching `Mode`)* | Keyed widget is **not** reset in `st.session_state` when `Mode` changes (unlike `norm_skip_cloud`). Switching `Mode` from `Synthetic` to `Real` leaves it on `mock` — select `normwear2` manually for real runs. |
| **Force recompute** (`norm_force`) | Checkbox | `false` | Bypasses the verified-cache fast path. |
| **Skip cloud (MLflow/DVC)** (`norm_skip_cloud`) | Checkbox | `true` (Synthetic) / `false` (Real) | Also passes `skip_dvc = skip_cloud or synthetic`. |
| **Run & verify normalization** (`norm_run_btn`) | Primary button | — | Executes in-process on CPU in `< 2 s` and clears `@st.cache_data` immediately. No confirmation dialog is needed because runs are idempotent, lock-guarded, and stage-verified before atomic promotion. If multi-modality runs fail on the second target, the error banner reports `Already promoted: ...`. |

### Main Panels, KPIs & Interactive Views

* **Empty / unnormalized state:** If `normalization_audit.json` is absent (including after an interrupted run), Page 8 displays an info callout with the exact `uv run samav norm run ...` CLI command matching your selection.
* **KPI Row (5 metrics):**
  1. **Overall gate** (`PASS` / `FAIL`)
  2. **Zero fold leakage** (`PASS`/`FAIL` + max `mean`/`std` diff; hover help shows `fold_calibration_subset` and fallback count)
  3. **ISVR before -> after** (shows `before -> after` and `%` reduction tooltip when centered, or `Fold-zscore only` badge when uncentered)
  4. **Numerical hygiene** (`NaN/Inf` count; hover help shows total/max `clamped_dim_count`)
  5. **Provenance SHA-256** (truncated `manifest` and `encoder_config_hash`; hover help includes per-protocol split hashes)
* **Before vs. after 2D PCA projection** *(rendered only when verification passes; `@st.cache_data`-cached with `lstat()` invalidation and `ttl=60`)*:
  * **Color points by** (`norm_pca_color_by`): `subject_id` (default), `quadrant`, `arousal_bin`, `valence_bin`.
  * **Fold ID** (`norm_fold_id`): picks which fold's stats and `train`/`val`/`test` roles appear in hover tooltips.
  * **Apply selected fold post-centering z-score** (`norm_apply_fold_zscore_view`, shown when `centered_artifacts_emitted` is `true`): toggles between `Subject-baseline-centered` and `Centered + <protocol> fold <id> z-score`. When centering is disabled (default PPG), the right chart always shows `<protocol> fold <id> train-standardized` with an explanatory caption.
* **Fold-local scale audit table:** Filtered by **Split protocol** (`loso`, `lso`, `bi_disjoint`), showing `fold_id`, `n_train_windows`, `used_fallback` (`yes (all_train)` / `no`), `mean_min`/`mean_median`/`mean_max`, `std_min`/`std_median`/`std_max`, and `clamped_dim_count`.

### CLI-Only Capabilities

Page 8 intentionally omits `--dry-run`, `--strict-full`, `--format json`, directory overrides (`--data-dir`, `--processed-dir`, `--splits-dir`, `--embeddings-dir`, `--normalized-dir`, `--config-dir`), and arbitrary Hydra `-o/--override` flags. Use `samav norm run|verify` for those workflows.

---

## Common Operations & Troubleshooting

### Day-2 Commands

```powershell
# Windows PowerShell
# Force full recompute without touching MLflow or DVC
uv run samav norm run deap --modality all --force --skip-cloud --skip-dvc

# Verify JSON output in scripts/CI
uv run samav norm verify deap --modality ppg --ppg-encoder normwear2 --strict-full --format json

# Inspect DVC state for normalized outputs
uv run dvc status normalize_deap
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX shell — identical commands)
uv run samav norm run deap --modality all --force --skip-cloud --skip-dvc
uv run samav norm verify deap --modality ppg --ppg-encoder normwear2 --strict-full --format json
uv run dvc status normalize_deap
```

### Troubleshooting Table

| Symptom / Message | Cause | Fix |
| :--- | :--- | :--- |
| `--embeddings-dir cannot be used with --modality all` (or `--normalized-dir` / `-o embeddings=...`) | Single-target override supplied with multi-modality invocation. | Pass `--modality eeg` or `--modality ppg`, or remove the single-target override. |
| `Encoder '...' is not supported for modality '...'` | Mismatched encoder flag (e.g., `--eeg-encoder normwear2`). | Use `luna`/`reve`/`mock` for EEG and `normwear2`/`mock` for PPG. |
| `Gate 1 stale artifact present while centered_artifacts_emitted=False` | Leftover `window_embeddings_centered.parquet` or `subject_centroids.parquet` from an earlier centering-enabled run (or manual copy). | Re-run `uv run samav norm run <dataset> --modality <mod> --force --skip-cloud --skip-dvc` to unlink stale files cleanly under `.norm.lock`. |
| `Gate 1 ... drift vs live upstream artifact` / `Upstream embedding_audit did not pass` / `split_audit.json did not pass` | Upstream manifest, splits, or embedding caches were regenerated or modified after normalization. | Re-run upstream verification (`samav splits verify`, `samav embed verify`), then re-run `samav norm run ... --force`. |
| `Gate 2 extreme/clamped z-score warning ...` *(non-fatal yellow `WARN`)* | One or more dimensions had constant `train` values (std clamped to `zscore_eps = 1e-6`) or standardized output exceeded `max_abs_zscore_output` (`100.0`). | Expected on sparse/constant synthetic features; inspect `clamped_dim_count` in Page 8 or `fold_scale_summaries` before `P1-S11` training. **Not** a failure if overall status is `PASS`. |
| `Calm calibration fallback to all_train ...` *(non-fatal yellow `WARN`)* | Fewer than `min_calibration_windows` (`32`) calm/neutral training windows existed in that fold. | Expected on tiny micro-fixtures; verify full datasets have enough calm windows or adjust `-o normalization.min_calibration_windows=<N>` if intended. |
| `Gate 4 ... possible leakage` / `calibration_fallback_folds mismatch` / `suppression.* mismatch` | `fold_stats.parquet` or `normalization_audit.json` was tampered with or generated with mismatched settings. | Re-run `samav norm run ... --force` to regenerate and re-verify cleanly. |
| `Subject '...' has N baseline(s), expected 40` | Real mode or `--strict-full` enforces `expected_trials_per_subject` baselines per subject. | Verify upstream `baseline_embeddings.parquet` is complete, or drop `--strict-full` only when inspecting partial `--synthetic` fixtures. |
| `Exact subject-set mismatch between window_embeddings and subject_centroids` | Missing pre-trial baselines for a window subject, or orphan baseline subjects. | Re-extract upstream embeddings (`samav embed ... --force`) so window and baseline subject sets match. |
| `Normalization audit not found (directory not normalized)` | Directory was never normalized, or a previous promotion crashed before writing `normalization_audit.json` (commit marker is unlinked first and written last). | Re-run `samav norm run ...` (no manual cleanup needed; `.staging_*` and `.norm.lock` are cleared automatically). |
| `Refusing symlink ...` / `exceeds max_*_bytes` / `exceeds max_windows` | Security guard rejected a symlinked input/output, oversized file, or manifest exceeding `max_windows` (`src/samav/normalization/pipeline.py:259`, `src/samav/normalization/verifier.py:572`). | Replace symlinks with regular files/directories, or override the matching Hydra key at runtime without editing `configs/normalization/default.yaml` (e.g., `-o normalization.max_parquet_bytes=<N>` or `-o normalization.max_windows=<N>`). |
| MLflow connection refused / timeout on `127.0.0.1:5000` | `dev` MLflow tunnel is not running (connection refused) or restarting (empty reply). | Start `uv run samav control-plane tunnel --env dev` in Terminal 1, or pass `--skip-cloud` (or set `SAMAV_SKIP_CLOUD=1`). |
| `UI dependencies not installed. Run: uv sync --group ui` | Workbench launched from a core-only venv. | Run `uv sync --frozen --group ui --group mlops`. |
| `NOTE: Already promoted target(s): eeg/mock` on exit `1` | Multi-modality `--modality all` promoted the first target before failing on the second. | Fix the reported error for the second target and re-run `samav norm run`; the first target will hit cache automatically. |

---

## Appendix: Architecture & Reference

### Configuration Profile (`configs/normalization/default.yaml`)

Composed into `configs/config.yaml` via `- normalization: default` (zero `${oc.env:...}` tokens). Total flattened `SamavConfig` = `222` params; with `5` P1-S10 MLflow provenance params = `227 <= MAX_RUN_PARAMS (256)`.

| Key | Default | Purpose |
| :--- | :--- | :--- |
| `eeg` | `centering=true, fold_zscore=true, subset=all_train` | Locked EEG policy |
| `ppg`, `eda` | `centering=false, fold_zscore=true, subset=low_arousal_or_neutral_train` | Locked peripheral policy (`eda` ready for `P1-S13`) |
| `min_calibration_windows` / `min_train_windows_per_fold` | `32` / `2` | Calm-subset fallback threshold & hard minimum train rows |
| `min_baselines_per_subject` | `1` | Minimum resting baselines (exact `expected_trials_per_subject` on real/`--strict-full`) |
| `zscore_eps` / `max_abs_zscore_output` | `1.0e-6` / `100.0` | Std clamp floor & non-fatal Gate 2 warning threshold |
| `fold_verify_atol` | `1.0e-5` | Max abs diff allowed in Gate 4 & Gate 5 recomputation |
| `min_median_dim_std` / `subject_collapse_std_eps` | `1.0e-4` / `1.0e-6` | Gate 3 anti-collapse thresholds |
| `normalized_subdir` / `synthetic_normalized_subdir` | `normalized` / `synthetic/normalized` | Distinct safe relative output roots under `data_dir` |
| `mlflow_experiment_name` | `samav-normalization` | MLflow experiment name |
| `max_parquet_bytes` / `max_manifest_bytes` / `max_split_parquet_bytes` / `max_audit_json_bytes` | `268435456` / `2097152` / `5242880` / `2097152` | Read size caps |
| `max_windows` | `65536` | Upper bound on manifest windows |
| `lock_timeout_seconds` / `stale_lock_ttl_seconds` | `30` / `3600` | `.norm.lock` acquisition & stale recovery |
| `dvc_status_timeout_seconds` / `ui_cache_entries` | `15` / `8` | DVC probe timeout & Page 8 `@st.cache_data` limit |

### Persisted Parquet Schemas (Non-Nullable, `zstd`)

* **`subject_centroids.parquet`** *(conditional on centering; sorted by `subject_id`)*: `subject_id: string`, `n_baselines: int64`, `emb_0..emb_{D-1}: float32`.
* **`window_embeddings_centered.parquet`** *(conditional on centering; sorted by `window_id`)*: `window_id: int64`, `subject_id: string`, `trial_idx: int64`, `window_idx: int64`, `emb_0..emb_{D-1}: float32`.
* **`fold_stats.parquet`** *(always emitted; sorted by `(protocol, fold_id)`)*: `protocol: string`, `fold_id: int32`, `n_train_windows: int64`, `mean_0..mean_{D-1}: float32`, `std_0..std_{D-1}: float32`.
* **`normalization_audit.json`** *(always emitted; written last as commit marker)*: validated `NormalizationAuditReport` (`schema_version="1.0"`).

### Exact Environment Variables

| Variable | Effect |
| :--- | :--- |
| `SAMAV_SKIP_CLOUD` | Truthy values (`1`, `true`, `yes`) force `skip_cloud=True` in local CLI commands only (`src/samav/config/loader.py:161`). Not listed in `.env.example` and not forwarded by `infra/control-plane/docker-compose.yml`. |
| `SAMAV_MLFLOW_TRACKING_URI` | MLflow tracking server URI when logging live; already defaults to `http://127.0.0.1:5000` in `configs/tracking/mlflow.yaml` (override only for non-default URIs). |
| `SAMAV_UI_HOST` | Set automatically by `samav ui --host` when launching Streamlit. |
| `UV_PROJECT_ENVIRONMENT` | Isolates Linux/WSL2 venv (e.g., `$HOME/.venvs/samav`) from Windows `.venv/`. |

### CLI Subcommands & Exit Codes

* `samav norm run <dataset>`: `--modality eeg|ppg|all` (`all`), `--eeg-encoder luna|reve|mock` (`luna`), `--ppg-encoder normwear2|mock` (`normwear2`), `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--embeddings-dir`, `--normalized-dir`, `--config-dir`, `-o/--override`.
* `samav norm verify <dataset>`: same selector/dir/override flags (minus `--force`, `--dry-run`, `--skip-cloud`), plus `--format text|json` (`text`). Note: `--skip-dvc` is accepted for CLI consistency and is currently a no-op on `verify`.
* **Exit codes:** `0` = all selected targets passed (or dry-run validated cleanly); `1` = validation error, override mismatch, missing/stale/drifted artifacts, or failed verification gate; `2` = invalid CLI arguments or option choices rejected by Typer (e.g., bad `--modality` or `--format`).

### Key Modules & Test Results

* Core engine (strictly free of `torch`, `scipy`, `sklearn`, `mlflow`, `boto3`, `streamlit`, `plotly`, and `audit_*` column reads): `src/samav/normalization/{__init__,schemas,centroid,fold_scaler,pipeline,verifier}.py`
* Errors, config schema & CLI/UI wiring: `src/samav/errors.py` (`NormalizationError`), `src/samav/config/schema.py` (`ModalityNormalizationConfig`, `NormalizationConfig`), `src/samav/cli/main.py` (`norm_app` registration), `src/samav/cli/norm.py`, `src/samav/ui/app.py` (Page 8 callout), `src/samav/ui/normalization_helpers.py`, `src/samav/ui/pages/08_baseline_normalization.py`
* Repository & toolchain wiring: `configs/normalization/default.yaml`, `configs/config.yaml`, `pyproject.toml` (`pandas` mypy override), `dvc.yaml` (`normalize_deap`), `.gitignore` (`data/embeddings/`, `data/normalized/`), `.github/workflows/ci.yml`
* Tests & fixtures: `tests/conftest.py` (`norm_workspace_factory`), `tests/test_boundaries.py`, `tests/test_repo_hygiene.py`, `tests/test_normalization.py`, `tests/test_normalization_verifier.py`, `tests/test_ui_normalization.py`
* Verified test report (all 28 checks passing, including real DEAP `eeg/luna` & `ppg/normwear2` strict-full verification): [../.sdlc/test_results/P1-S10.md](../.sdlc/test_results/P1-S10.md)

---

## Limitations & Known Issues

* **Page 8 encoder dropdowns do not auto-switch on `Mode` change:** Switching `Mode` from `Synthetic` to `Real` leaves `norm_eeg_encoder` and `norm_ppg_encoder` on `mock` until changed manually (only `norm_skip_cloud` resets on mode change).
* **Harmless Streamlit session-state warning on `norm_skip_cloud`:** Updating `st.session_state["norm_skip_cloud"]` when `Mode` toggles alongside a keyed checkbox triggers a benign Streamlit runtime warning; functionality is unaffected.
* **Landing-page vs. Page 8 title casing:** `src/samav/ui/app.py:19` labels Page 8 `08 Baseline Normalization`, whereas `src/samav/ui/pages/08_baseline_normalization.py:204` renders `08 Baseline normalization`.
* **Multimodal Teacher training (`P1-S11`):** consumes these outputs; not included in `P1-S10`.
* **EDA normalization (`P1-S13`):** `NormalizationConfig.eda` and core schemas are pre-wired, but CLI/UI/encoder support arrives with `P1-S13` (`edamame`).
* **Subject-identity linear probe (`P1-S16`):** audits trained Teacher latents rather than frozen embeddings.
* **Transductive unlabeled baseline contract:** EEG centering uses each subject's own unlabeled `120 s` pre-trial resting baseline (zero labels, zero cross-subject data); at Phase 4 mobile deployment, every new user must provide a resting baseline calibration before EEG centering applies.
* **No GPU runtime required:** All steps run strictly on CPU; `.norm.lock` and `.staging_*` files are transient and always removed in `finally:`.
