# P1-S13 — Frozen EDA Foundation Model Integration

## Overview & Glossary

**P1-S13** (Release **R1.3**) adds frozen **Electrodermal Activity (EDA)** foundation model embeddings to SAMAV so the 3-modality **`full_multimodal` Teacher** (`eeg` + `ppg` + `eda`) can be trained and compared against the R1.2 `multimodal` (`eeg` + `ppg`) Teacher, `eeg_only` Teacher, and classical baseline.

What it delivers:
- **Reused embedding engine (`modality="eda"`):** Thin facade delegating to the shared P1-S08/P1-S09 pipeline (`.embed.lock`, per-subject shards, atomic staging promotion, 5-gate verifier, MLflow, and `RunBundle` output) with **bit-identical** `encoder_config_hash` digests preserved for existing `eeg` and `ppg` caches.
- **Audited pure-PyTorch UME backbone (`encoder="edamame"`):** Reproduces `PCC-Lab-USI/UME-eda-foundation-model` (MIT, ungated, pinned commit + SHA-256) in pure PyTorch with `.safetensors`-only loading (no `ume-eda`, `transformers`, or `trust_remote_code`), plus a pure-NumPy **`mock`** encoder ($D = 64$) for offline CPU CI.
- **EDA-aware signal handling & flatline guard:** On-the-fly polarity inversion (`-x`) for real DEAP Geneva subjects (`s01–s22`), amplitude-preserving `0.05 Hz` 3-channel `[mixed, phasic, tonic]` Butterworth decomposition (`mean(z)` fallback for short 3 s baselines), pre-preprocessing raw flatline counting persisted across shard resume and read-only verification, and non-zero flatline-safe embeddings (`L2 norm > min_l2_norm_eps`).
- **Non-breaking R1.2 downstream reuse:** Adds `--modality eda` / `--eda-encoder` to `samav norm`, activates `--mode full_multimodal` (`model_name="full_multimodal_teacher"`) in `samav teacher` with multi-uncentered-modality `$SAMAV_COLAB_CACHE_RO` fallback, and runs `samav eval run/verify --candidate-mode full_multimodal` with **zero edits** to `src/samav/eval/` or `src/samav/normalization/`.
- **Workbench UI & automation:** Adds **Page 11 (`11_eda_integration.py`)**, minimal `"eda"` / `"full_multimodal"` selector parity on Pages 08 and 09, four disjoint `dvc.yaml` stages, and the polarity audit CLI [`scripts/audit_deap_eda_polarity.py`](../scripts/audit_deap_eda_polarity.py).

### Glossary

| Term | Plain-Language Meaning |
| :--- | :--- |
| **EDA / GSR** | Electrodermal Activity (skin conductance / galvanic skin response); canonical DEAP channel `"EDA"` (index 32, 128 Hz). |
| **EDAMAME / UME** | `edamame` is SAMAV's config/CLI alias for USI Lugano's 1D `EfficientNetContrastive` foundation model (`PCC-Lab-USI/UME-eda-foundation-model`, MIT), pretrained on the 25,000-hour EDAMAME archive ($D = 64$ @ 4 Hz). |
| **Tonic (SCL) / Phasic (SCR)** | Slow skin conductance baseline level ($< 0.05\text{ Hz}$) vs. rapid sweat-response peaks ($> 0.05\text{ Hz}$). |
| **Geneva polarity (`s01–s22`)** | Real DEAP subjects `s01–s22` store mean-centered skin **resistance** (downward SCR drops), whereas `s23–s32` and synthetic fixtures store upward skin **conductance** peaks. |
| **Flatline segment** | A window or pre-trial baseline whose raw per-channel `float64` standard deviation is `<= zscore_eps` (`1e-6`), e.g., detached electrode. |
| **`full_multimodal` Teacher** | 3-modality Teacher fusing `("eeg", "ppg", "eda")` (`model_name="full_multimodal_teacher"`). |
| **Marginal EDA lift** | Paired subject-level cluster bootstrap difference `full_multimodal_teacher - multimodal_teacher` with 95% confidence interval (`P1-S12`). |
| **$V_K$ / Final** | Validation-selected checkpoint (`best_val.safetensors`) vs. final-epoch checkpoint (`final_epoch.safetensors`). |

### Encoder & Execution Backend Comparison

| Option | Purpose | Output / Rate | Dependencies & Hardware | Cost / Access |
| :--- | :--- | :--- | :--- | :--- |
| **`edamame` (UME)** | Real EDA foundation embeddings (`PCC-Lab-USI/UME-eda-foundation-model`) | $D = 64$ @ 4 Hz (`(B, 3, T)` input) | `--extra gpu` (`torch`, `safetensors`, `huggingface-hub`, `scipy`); GPU recommended | Ungated MIT (`requires_hf_token: false`); weights downloaded once & SHA-256 verified |
| **`mock`** | Deterministic offline smoke tests, CI, and UI development | $D = 64$ @ 128 Hz | Core CPU only (pure NumPy; zero `torch`/`scipy`) | Zero cost, zero network |
| **`--backend local`** | CPU mock runs or local GPU extraction/training | Local `data/[synthetic/]...` | Core (mock) or `--extra gpu` (real `edamame`/`torch`) | Local machine |
| **`--backend colab`** | Remote GPU via Colab CLI or `--export-notebook` (1-cell Colab Web `.ipynb`) | `RunBundle` + `samav_out.tar.gz` | `compute.gdrive_cache_dir` override or `--rclone-remote` | Ephemeral Colab Pro GPU |
| **`--backend aws_spot`** | Remote GPU via P1-S07 Spot runner + DVC S3 staging | `RunBundle` + S3/DVC artifacts | Configured AWS Spot profile + DVC remote | Ephemeral Spot GPU (`spot_gpu` / `heavy_gpu` for `L40S`) |

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **Google Drive cache path** (`compute.gdrive_cache_dir`) | Personal Google Drive folder path on the user's Colab account. | Pass `-o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache` on `--backend colab` commands. |
| **rclone remote name** (`--rclone-remote`) | Requires a user-authenticated OAuth remote for the Colab Google account. | Configure via `rclone config`, then pass `--rclone-remote <remote>:` with `--export-notebook`. |
| **HuggingFace license / `HF_TOKEN`** *(EEG `luna`/`reve` only — not EDA)* | `edamame` (UME) is public/ungated (`requires_hf_token: false`), so EDA extraction does **not** need `HF_TOKEN`. You only need `HF_TOKEN` if running gated upstream EEG encoders (`luna`/`reve`). | Export `HF_TOKEN` in your shell before running gated EEG commands (never stored in configs or `.env`). |
| **Offline mode (`SAMAV_SKIP_CLOUD=1`)** | Opt-in operator policy to disable MLflow/cloud tracking across commands without passing `--skip-cloud` every time. | Set in shell environment (or pass `--skip-cloud` per command). |
| **Controlled-ablation EEG encoder choice (`luna` vs. `reve`)** | `dvc.yaml` uses canonical `--eeg-encoder luna`, while `P1-S12` enforces exact provenance parity on shared `{"eeg", "ppg"}` inputs against your existing R1.2 `multimodal` Teacher. | Match `--eeg-encoder` / `--ppg-encoder` to your existing R1.2 `multimodal` Teacher artifacts. |

### OS & Shell Prerequisites

- **Python:** `>= 3.12, < 3.13` managed by `uv >= 0.11.25`.
- **Single-command locked sync** (always combine all needed `--group`/`--extra` flags in **one** command so `uv sync --frozen` does not uninstall previously synced optional groups):
  - **CPU CI / mock + UI + MLOps:**

    ```powershell
    # PowerShell 5.1 (Windows)
    uv sync --frozen --group dev --group ui --group mlops --group biosignal
    ```

    ```bash
    # bash (Linux / macOS / WSL2)
    uv sync --frozen --group dev --group ui --group mlops --group biosignal
    ```

  - **Local GPU extraction / training** (adds `torch`, `pytorch-lightning`, `braindecode`, `huggingface-hub`, `safetensors`, `scipy`; `skypilot[aws]` installs on non-Windows only):

    ```powershell
    # PowerShell 5.1 (Windows)
    uv sync --frozen --extra gpu --group dev --group ui --group mlops --group biosignal
    ```

    ```bash
    # bash (Linux / macOS / WSL2)
    uv sync --frozen --extra gpu --group dev --group ui --group mlops --group biosignal
    ```

- **Do not share `.venv/` or `.terraform/` across Windows and WSL2/Linux** — use separate virtual environments per OS.
- **Note on PowerShell 5.1:** Do not use `&&` or `||`; separate commands with `;` and check `$LASTEXITCODE`.
- **Note on Windows symlinks:** Developer/elevated symlink privileges are only needed for the symlink-based HF cache unit test (`test_edamame_load_weights_handles_symlinked_hf_snapshot`); normal `edamame` runs on Windows work without symlinks.

### Workflow 1: Synthetic End-to-End Smoke Run (Offline CPU, Zero Cost)

Always confirm inputs with `--dry-run` before live runs.

```powershell
# PowerShell 5.1
uv run samav embed eda deap --encoder mock --synthetic --backend local --dry-run
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed eda deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed verify deap --modality eda --encoder mock --synthetic --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv run samav norm run deap --modality eda --eda-encoder mock --synthetic --dry-run
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav norm run deap --modality eda --eda-encoder mock --synthetic --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav norm verify deap --modality eda --eda-encoder mock --synthetic --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv run samav teacher train deap --mode full_multimodal --trainer mock `
  --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --backend local --dry-run
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav teacher train deap --mode full_multimodal --trainer mock `
  --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --backend local --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav teacher verify deap --mode full_multimodal `
  --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv run samav eval run deap --candidate-mode full_multimodal --synthetic --skip-cloud --skip-dvc -o eval.n_bootstrap=200
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav eval verify deap --candidate-mode full_multimodal --synthetic --skip-dvc -o eval.n_bootstrap=200
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav embed eda deap --encoder mock --synthetic --backend local --dry-run && \
uv run samav embed eda deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav embed verify deap --modality eda --encoder mock --synthetic --skip-dvc && \
uv run samav norm run deap --modality eda --eda-encoder mock --synthetic --dry-run && \
uv run samav norm run deap --modality eda --eda-encoder mock --synthetic --skip-cloud --skip-dvc && \
uv run samav norm verify deap --modality eda --eda-encoder mock --synthetic --skip-dvc && \
uv run samav teacher train deap --mode full_multimodal --trainer mock \
  --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --backend local --dry-run && \
uv run samav teacher train deap --mode full_multimodal --trainer mock \
  --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav teacher verify deap --mode full_multimodal \
  --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --skip-dvc && \
uv run samav eval run deap --candidate-mode full_multimodal --synthetic --skip-cloud --skip-dvc -o eval.n_bootstrap=200 && \
uv run samav eval verify deap --candidate-mode full_multimodal --synthetic --skip-dvc -o eval.n_bootstrap=200
```

> **Prerequisite for `eval run --candidate-mode full_multimodal`:** Synthetic R1.1 baselines (`data/synthetic/baselines/deap`) and R1.2 reference teachers (`eeg_only`, `multimodal`) trained with matching `--eeg-encoder mock --ppg-encoder mock` must already exist.

### Workflow 2: Audit DEAP Geneva Polarity (`s01–s22`)

Verify per-subject derivative skewness and tail asymmetry across canonical DEAP `signals/s*.npz` files without mutating processed data:

```bash
# Dry-run plan first
uv run python scripts/audit_deap_eda_polarity.py --data-dir data/processed/deap --max-subject-idx 22 --dry-run
# Full table or machine-readable JSON
uv run python scripts/audit_deap_eda_polarity.py --data-dir data/processed/deap --max-subject-idx 22
uv run python scripts/audit_deap_eda_polarity.py --data-dir data/processed/deap --max-subject-idx 22 --format json
```

### Workflow 3: Extract & Verify Real EDA Embeddings (`edamame` / UME)

First-time runs download `model.safetensors` from `PCC-Lab-USI/UME-eda-foundation-model` at pinned revision `6ee5a174525487ef8824b35d250f93bd923c74b2` and verify SHA-256 `b0907096c896bfb1a4d7a3dfee14f156ce6b59e07a757b071ff7f707a71fa4f9`.

**Option A — Colab CLI (`--backend colab`):**

```powershell
# PowerShell 5.1
uv run samav embed eda deap --encoder edamame --backend colab `
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache --dry-run
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed eda deap --encoder edamame --backend colab `
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed verify deap --modality eda --encoder edamame
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav embed eda deap --encoder edamame --backend colab \
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache --dry-run
uv run samav embed eda deap --encoder edamame --backend colab \
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
uv run samav embed verify deap --modality eda --encoder edamame
```

**Option B — 1-Cell Colab Web Notebook (`--export-notebook`):**

*(Replace `colab_gdrive:` with your own configured rclone `<remote>:`. Omitting `--rclone-remote` auto-selects `--output-mode download`.)*

```powershell
# PowerShell 5.1 — plan first (no writes or uploads)
uv run samav embed eda deap --encoder edamame --backend colab --export-notebook --dry-run `
  --rclone-remote colab_gdrive: `
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Export & upload (omit --rclone-remote for browser-download mode)
uv run samav embed eda deap --encoder edamame --backend colab --export-notebook `
  --rclone-remote colab_gdrive: `
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
```

```bash
# bash (Linux / macOS / WSL2) — plan first (no writes or uploads)
uv run samav embed eda deap --encoder edamame --backend colab --export-notebook --dry-run \
  --rclone-remote colab_gdrive: \
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache

# Export & upload (omit --rclone-remote for browser-download mode)
uv run samav embed eda deap --encoder edamame --backend colab --export-notebook \
  --rclone-remote colab_gdrive: \
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
```

After Colab finishes, import the returned bundle using the exact `samav compute import-bundle ...` command printed by the export step, then run `uv run samav embed verify deap --modality eda --encoder edamame`.

**Option C — AWS Spot (`--backend aws_spot`) or Local GPU (`--backend local`):**

```bash
# AWS Spot
uv run samav embed eda deap --encoder edamame --backend aws_spot --dry-run
uv run samav embed eda deap --encoder edamame --backend aws_spot
uv run samav embed verify deap --modality eda --encoder edamame

# Local GPU (requires --extra gpu)
uv run samav embed eda deap --encoder edamame --backend local --dry-run
uv run samav embed eda deap --encoder edamame --backend local
uv run samav embed verify deap --modality eda --encoder edamame
```

### Workflow 4: Normalize EDA (`P1-S10` Calm/Neutral Fold-Local Scaling)

```bash
uv run samav norm run deap --modality eda --eda-encoder edamame --dry-run
uv run samav norm run deap --modality eda --eda-encoder edamame
uv run samav norm verify deap --modality eda --eda-encoder edamame
```

Backward-compatibility behavior for `--modality all`:
- Without `--eda-encoder`: normalizes/verifies `("eeg", "ppg")` only (preserves R1.2 `normalize_deap` stage).
- With `--eda-encoder edamame` (or `mock`): normalizes/verifies `("eeg", "ppg", "eda")`.

### Workflow 5: Train & Verify the 3-Modality `full_multimodal` Teacher

Match `--eeg-encoder` and `--ppg-encoder` to your existing R1.2 `multimodal` Teacher (`luna` in `dvc.yaml`, or `reve` for controlled ablation against a `reve`-trained R1.2 Teacher).

```powershell
# PowerShell 5.1 — dry-run first (Colab example; swap --backend local|aws_spot or add --export-notebook as needed)
uv run samav teacher train deap --mode full_multimodal --trainer torch `
  --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --backend colab `
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache --dry-run
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Live train + automatic post-submit 5-gate verification
uv run samav teacher train deap --mode full_multimodal --trainer torch `
  --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --backend colab `
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Standalone read-only verification
uv run samav teacher verify deap --mode full_multimodal `
  --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame
```

```bash
# bash (Linux / macOS / WSL2) — dry-run first (Colab example; swap --backend local|aws_spot or add --export-notebook as needed)
uv run samav teacher train deap --mode full_multimodal --trainer torch \
  --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --backend colab \
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache --dry-run

# Live train + automatic post-submit 5-gate verification
uv run samav teacher train deap --mode full_multimodal --trainer torch \
  --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --backend colab \
  -o compute.gdrive_cache_dir=/content/drive/MyDrive/samav_cache

# Standalone read-only verification
uv run samav teacher verify deap --mode full_multimodal \
  --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame
```

Backward-compatibility behavior for `--mode all`:
- Without `--eda-encoder`: runs/verifies `("multimodal", "eeg_only")`.
- With `--eda-encoder <enc>`: runs/verifies `("multimodal", "eeg_only", "full_multimodal")`.

### Workflow 6: Quantify Marginal EDA Lift (`P1-S12` Zero-Edit Reuse)

```bash
uv run samav eval run deap --candidate-mode full_multimodal --dry-run
uv run samav eval run deap --candidate-mode full_multimodal
uv run samav eval verify deap --candidate-mode full_multimodal
```

This writes `bootstrap_comparisons.parquet` (`162` rows), `concordance_audit.parquet` (`126` rows), and `eval_audit.json` under `data/[synthetic/]eval/deap/full_multimodal/`. Exit code `0` means all 4 **artifact/integrity** verification gates passed (`--fail-on-gate` defaults to `False`; scientific lift gating for `@champion` selection is deferred to `P1-S17`).

---

## SAMAV Workbench UI — Page 11

### Launch Command

```bash
uv run samav ui                      # Default: http://127.0.0.1:8501
uv run samav ui --host 127.0.0.1 --port 8502
```

Requires `--group ui` (`streamlit`, `plotly`). Select **11 EDA Integration** (`11_eda_integration.py`) from the sidebar.

### Mode & Execution Limits

- **Local in-process EDA extraction is `mock`-only:** Selecting `EDA encoder = edamame` with `Backend = local` and `Step scope` set to `End-to-End Local` or `1. Extract EDA Embeddings` is blocked in-process; the UI displays the exact `uv run --frozen --extra gpu samav embed eda ...` command or directs you to switch `Backend` to `colab` or `aws_spot`.
- **Remote end-to-end scope blocked:** `End-to-End Local` is blocked when `Backend` is `colab` or `aws_spot`. Run steps 1 (`Extract EDA Embeddings`) and 3 (`Train Full-Multimodal Teacher`) on remote GPUs, and steps 2 and 4 locally.
- **Local `torch` guard:** In-process `Trainer = torch` is gated by `check_local_torch_availability()`.
- **Locked `Skip cloud (MLflow/DVC)`:** Forced `True` and disabled whenever `Mode = Synthetic` or `SAMAV_SKIP_CLOUD` is truthy (`1`/`true`/`yes`).

### Sidebar Controls & Session-State Defaults

| Sidebar Control | Session Key | Options / Default | Post-Switch Behavior |
| :--- | :--- | :--- | :--- |
| **Dataset** | `eda_int_dataset` | `["deap"]` (`"deap"`) | Part of `cur_ctx`; changing resets stale banner/error and `eda_int_dry_run` via `default_dry_run_for_backend(backend)`. |
| **Mode** | `eda_int_mode_radio` / `eda_int_synthetic` | `Synthetic` / `Real` (`True`) | Part of `cur_ctx`; switching updates `eda_int_n_bootstrap` (`200` for Synthetic, `2000` for Real), locks/unlocks `eda_int_skip_cloud`, and resets stale banner/error and `eda_int_dry_run`. |
| **Step scope** | `eda_int_step_scope` | `End-to-End Local (Embed -> Norm -> Full-Multimodal Teacher -> Lift Eval)`, `1. Extract EDA Embeddings`, `2. Normalize EDA`, `3. Train Full-Multimodal Teacher`, `4. Run EDA Lift Eval` | Part of `cur_ctx`; changing resets stale banner/error and `eda_int_dry_run`. |
| **EDA encoder** | `eda_int_eda_encoder` | `["mock", "edamame"]` (`"mock"`) | Part of `cur_ctx`; changing resets stale banner/error and `eda_int_dry_run`. |
| **EEG encoder** | `eda_int_eeg_encoder` | `["mock", "luna", "reve"]` (`"mock"`) | Used for Teacher & downstream paths (not in `cur_ctx`; changing does not clear stale banners/errors or reset `eda_int_dry_run`). |
| **PPG encoder** | `eda_int_ppg_encoder` | `["mock", "normwear2"]` (`"mock"`) | Used for Teacher & downstream paths (not in `cur_ctx`; changing does not clear stale banners/errors or reset `eda_int_dry_run`). |
| **Trainer** | `eda_int_trainer` | `["mock", "torch"]` (`"mock"`) | Selects mock (`latent_dim=32, proj_dim=32, max_epochs=6`) vs. real Teacher config (not in `cur_ctx`; changing does not clear stale banners/errors or reset `eda_int_dry_run`). |
| **Backend** | `eda_int_backend` | `["local", "colab", "aws_spot"]` (`"local"`) | Part of `cur_ctx`; changing resets stale banner/error and `eda_int_dry_run` via `default_dry_run_for_backend(backend)`. |
| **Bootstrap replicates (B)** | `eda_int_n_bootstrap` | `100`–`50000`, step `100` (`200` Synthetic / `2000` Real) | Auto-adjusted on Synthetic ↔ Real toggle. |
| **Dry-run** | `eda_int_dry_run` | Checkbox (`False`) | Reset via `default_dry_run_for_backend(backend)` whenever any `cur_ctx` item (`Dataset`, `Mode`, `Step scope`, `EDA encoder`, or `Backend`) changes. |
| **Force recompute** | `eda_int_force` | Checkbox (`False`) | Forces recomputation ignoring valid caches/shards. |
| **Skip cloud (MLflow/DVC)** | `eda_int_skip_cloud` | Checkbox (`True`) | Disabled & forced `True` in Synthetic or `SAMAV_SKIP_CLOUD=1`. |

### KPIs, Charts & Action Trigger

- **Action trigger:** Primary sidebar button **`Run selected step`** (`key="eda_int_run"`). Validates local execution policy & `torch` availability before running `execute_eda_step()`, storing status in `eda_int_last_banner` / `eda_int_last_error`.
- **Health banner (5 KPI cards):** `EDA embedding gate` (`PASS` / `FAIL` / `ERROR` / `MISSING`), `Windows / baselines`, `Flatline windows` (count + %, baseline count + % in tooltip), `Anti-collapse (median std)` (delta: collapsed subject count), and `Downstream stages` (`READY` / `PARTIAL`, tooltip lists `Norm`, `Teacher`, and `Eval` states). Missing artifacts render `st.info` with copyable CLI commands; symlinked, corrupt, or hash-drifted artifacts render `st.error` (never swallowed).
- **EDA embedding diagnostics (Plotly):** Shown when `eda_status == "ok"` and `eda_report.passed == True`.
  - 2D **PCA** scatter plot with **`Color PCA by`** segmented control (`subject_id`, `arousal_bin`, `quadrant`).
  - `EDA Window L2 Norm by Subject` box plot.
  - `EDA Per-Dimension Std vs. Floor` histogram against `min_median_dim_std`.
- **EDA lift scorecard:** Selectors for `Protocol`, `Metric` (`auroc`, `balanced_accuracy`, `macro_f1`), and `Reference model` (defaults to `multimodal_teacher`), rendering:
  - Marginal EDA lift KPI cards (always computed for `checkpoint_type="vk"` and `reference_model="multimodal_teacher"` across `arousal`, `valence`, and `stress` with 95% CI; the `Reference model` dropdown updates only the forest plot).
  - Paired Bootstrap 95% CI Forest Plot.
  - Expandable `Paired bootstrap comparison table` and `DEAP concordance audit table`.
- **Pages 08 & 09 selector parity:**
  - Page 08 (`08_baseline_normalization.py`): adds `"eda"` to Modality options and a conditional **`EDA encoder`** selector (`edamame`, `mock`; disabled when Modality != `"eda"`). `"all"` stays scoped to EEG + PPG.
  - Page 09 (`09_teacher_training.py`): adds `"full_multimodal"` to Teacher variant options and a conditional **`EDA encoder`** selector (`mock`, `edamame`; disabled when variant != `"full_multimodal"`). Changing any encoder clears stale banners/errors without resetting `dry_run`. Note that selecting `full_multimodal` displays its KPIs, per-fold curves, and OOF `L_T` PCA, while the dual-checkpoint comparison bar chart (`build_comparison_rows`) still compares `multimodal`, `eeg_only`, and classical baselines only (use Page 11 for `full_multimodal` lift comparisons).

### CLI-Only Flags (Not Exposed in Workbench UI)

`--export-notebook`, `--out-dir`, `--gdrive-root`, `--sync-mode`, `--rclone-remote`, `--output-mode`, `--embed-source/--no-embed-source`, `--no-auto-disconnect`, `--strict-full`, `--skip-dvc`, `--format json`, `--emit-bundle`, `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, `--force` (`eval`), `--fail-on-gate` (`eval`), `--data-dir` / `--processed-dir` / `--splits-dir` / `--baselines-dir` / `--embeddings-dir` / `--normalized-dir` / `--teacher-dir` / `--teacher-root` / `--eval-dir` / `--config-dir`, `-o/--override`, and combining `--eda-encoder` with `norm --modality all` or `teacher --mode all`.

---

## Common Operations & Troubleshooting

### Day-2 Commands

```bash
# Inspect DVC DAG & P1-S13 stages (all run with --skip-cloud --skip-dvc)
uv run --group mlops dvc stage list
uv run --group mlops dvc dag eval_deap_r1_3

# Re-run individual DVC stages locally
uv run --group mlops dvc repro embed_eda_edamame
uv run --group mlops dvc repro normalize_deap_eda
uv run --group mlops dvc repro train_teacher_deap_full_multimodal
uv run --group mlops dvc repro eval_deap_r1_3

# JSON-formatted verification (for automation / CI scripts)
uv run samav embed verify deap --modality eda --encoder edamame --format json
uv run samav norm verify deap --modality eda --eda-encoder edamame --format json
uv run samav teacher verify deap --mode full_multimodal --eeg-encoder luna --ppg-encoder normwear2 --eda-encoder edamame --format json
uv run samav eval verify deap --candidate-mode full_multimodal --format json
```

### Troubleshooting

| Symptom / Exact Error or Warning String | Likely Cause | Fix |
| :--- | :--- | :--- |
| `edamame model.safetensors SHA-256 mismatch: actual=..., expected=b0907096...` | Downloaded or cached `model.safetensors` does not match the pinned content hash. | Clear the HuggingFace cache entry for `PCC-Lab-USI/UME-eda-foundation-model` and re-run to re-fetch revision `6ee5a174525487ef8824b35d250f93bd923c74b2`. |
| `edamame checkpoint key inventory mismatch: missing=..., unexpected=...` or `edamame checkpoint tensor '...' mismatch: got shape=..., dtype=...` | Mismatched weights file or overridden UME architecture fields. | Remove conflicting `-o embeddings.model_*=...` overrides and ensure `configs/embeddings/eda_edamame.yaml` matches the pinned revision. |
| `EDA flatline_ratio (...) exceeds max_flatline_ratio (0.5000)` or `EDA flatline_baseline_ratio (...) exceeds max_flatline_ratio (0.5000)` | More than 50% of raw EDA windows or 3 s baselines have `std <= zscore_eps` (`1e-6`). | Inspect raw sensor quality or confirm correct DEAP subject archives; adjust `-o embeddings.max_flatline_ratio=<val>` only if intentionally analyzing noisy subsets. |
| `WARN: Raw flatline segments detected (EDA): windows=.../..., baselines=.../...` | Isolated detached-electrode windows/baselines encountered (non-fatal below `max_flatline_ratio`). | Expected for real wearable/GSR dropouts; flatline-safe biases keep `L2 norm > min_l2_norm_eps` so Gate 4 still passes. |
| `flatline_ratio mismatch: audit=..., recomputed=...` (or `flatline_baseline_ratio mismatch`) | `embedding_audit.json` was manually modified or became out of sync with counts. | Do not edit audit JSON files; re-run `samav embed eda deap --encoder <enc> --force`. |
| `WARN: Loaded legacy shard(s) without raw flatline counts (flatline_counted=False): [...]` | Pre-P1-S13 `eeg`/`ppg` shard metadata lacks flatline fields (EDA shards auto-recompute when `flatline_counted=False`). | Informational only for `eeg`/`ppg`; pass `--force` if you want flatline counts backfilled on legacy `eeg`/`ppg` caches. |
| `Refusing symlink ...` (embeddings dir, shards dir, signal archive, audit file, or `SAMAV_COLAB_CACHE_RO`) | Input/output path or `$SAMAV_COLAB_CACHE_RO` parent directory is a symlink. | Replace the symlink with a real directory/file (HF Hub snapshot blobs are resolved safely inside `EdamameEncoder.load_weights()`). |
| `Uncentered raw embeddings SHA-256 drift for eda/<enc>: live=... != norm=...` | EDA embeddings were regenerated after `samav norm run` without re-normalizing. | Re-run `uv run samav norm run deap --modality eda --eda-encoder <enc>` before training the Teacher. |
| `In-process local extraction is disabled for 'edamame', and required extras (torch, huggingface_hub, safetensors, scipy) are missing.` | Tried to run `edamame` inside Workbench UI without `--extra gpu` (and local `edamame` is UI-blocked even with GPU extras). | Install GPU extras (keeping any other needed groups, e.g. `uv sync --frozen --extra gpu --group dev --group ui --group mlops --group biosignal`) and run `uv run --frozen --extra gpu samav embed eda ...`, or switch UI Backend to `colab` / `aws_spot`. |
| `End-to-end 4-step execution is blocked on remote backend '...'` | Selected `End-to-End Local` scope in Page 11 with `colab` or `aws_spot`. | Run steps 1 and 3 individually on the remote GPU backend, then run steps 2 and 4 locally. |
| `Unsupported EDA encoder ...; expected one of ['edamame', 'mock']` | Invalid or missing `--eda-encoder` for `full_multimodal`. | Pass `--eda-encoder edamame` (real) or `--eda-encoder mock` (synthetic). |
| `mode='full_multimodal' requires canonical modalities=('eeg', 'ppg', 'eda'), got ...` | Custom `-o teacher.modalities=...` override broke the mode-modality bijection. | Use `teacher=full_multimodal` preset or pass exact `[eeg, ppg, eda]` order. |
| **Quiet blocking steps:** first `edamame` run or full `uv run pytest` | First `edamame` run lazily imports `torch`/`scipy` and downloads `model.safetensors`; full `uv run pytest` takes **~35 min** (varies by host CPU/cache; see test report for run timing). | Let the download/suite complete; for fast targeted checks run `uv run pytest tests/test_eda_embeddings.py tests/test_full_multimodal_teacher.py tests/test_ui_eda_integration.py`. |

---

## Appendix: Architecture & Reference

### Key Config Profiles & Artifact Paths

| Config / Artifact | Path | Key Values / Notes |
| :--- | :--- | :--- |
| EDA base config | [`configs/embeddings/_eda_base.yaml`](../configs/embeddings/_eda_base.yaml) | `modality: eda`, `expected_channels: 1`, `eda_tonic_cutoff_hz: 0.05`, `eda_deap_invert_geneva_resistance: true`, `eda_deap_geneva_max_subject_idx: 22`, `max_flatline_ratio: 0.50`, `zscore_eps: 1.0e-6`, `min_median_dim_std: 1.0e-4` |
| `edamame` preset | [`configs/embeddings/eda_edamame.yaml`](../configs/embeddings/eda_edamame.yaml) | `repo_id: PCC-Lab-USI/UME-eda-foundation-model`, `checkpoint_revision: "6ee5a174525487ef8824b35d250f93bd923c74b2"`, `weights_sha256: "b0907096c896bfb1a4d7a3dfee14f156ce6b59e07a757b071ff7f707a71fa4f9"`, `embedding_dim: 64`, `target_sample_rate_hz: 4`, `model_in_channels: 3`, `model_stem_channels: 64`, `model_embed_dim: 64`, `model_depth: 16`, `model_head_channels: 248`, `model_kernel_size: 3`, `model_stride: 2`, `model_expand_ratio: 4`, `model_se_ratio: 0.25`, `model_dropout: 0.1` |
| `mock` EDA preset | [`configs/embeddings/eda_mock.yaml`](../configs/embeddings/eda_mock.yaml) | `encoder_name: mock`, `embedding_dim: 64`, `target_sample_rate_hz: 128`, `patch_size: 32`, `batch_size: 64` |
| `full_multimodal` Teacher | [`configs/teacher/full_multimodal.yaml`](../configs/teacher/full_multimodal.yaml) | `mode: full_multimodal`, `modalities: [eeg, ppg, eda]`, `latent_dim: 128`, `proj_dim: 128`, `max_epochs: 40`, `max_param_count: 1000000` (`239,746` real / `10,786` mock params) |
| `full_multimodal` Eval | [`configs/eval/full_multimodal.yaml`](../configs/eval/full_multimodal.yaml) | `candidate_mode: full_multimodal`, `reference_teacher_modes: [eeg_only, multimodal]` (existing, zero edits) |
| EDA embeddings output | `data/[synthetic/]embeddings/deap/eda/<enc>/` | `window_embeddings.parquet`, `baseline_embeddings.parquet`, `embedding_audit.json`, `shards/<sid>_{windows,baselines}.parquet` + `<sid>.meta.json` |
| Normalized EDA output | `data/[synthetic/]normalized/deap/eda/<enc>/` | `fold_stats.parquet`, `normalization_audit.json` (`centered_artifacts_emitted: false`) |
| Full-multimodal Teacher output | `data/[synthetic/]teacher/deap/full_multimodal/` | `checkpoints/{loso,lso,bi_disjoint}/fold_*/{best_val,final_epoch}.safetensors`, `oof_predictions.parquet`, `teacher_latents.parquet`, `training_history.parquet`, `teacher_audit.json` |
| Eval output | `data/[synthetic/]eval/deap/full_multimodal/` | `bootstrap_comparisons.parquet` (`162` rows), `concordance_audit.parquet` (`126` rows), `eval_audit.json` |
| Golden parity fixture | [`tests/fixtures/edamame_golden_output.json`](../tests/fixtures/edamame_golden_output.json) | Seed `5590341`, input shape `[2, 3, 240]`, `tensor_count: 366`, `parity_max_abs_diff: 0.0` vs. pinned UME `model.safetensors` |

### Environment Variables

> **No `.env` auto-loading:** SAMAV does **not** load `.env` files automatically (`python-dotenv` is not used). Export variables directly in your shell, CI secret store, or remote worker runtime.

| Variable | Local | CI | Container / Remote Worker | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| `SAMAV_SKIP_CLOUD` | Optional | Optional | Auto-set (`1`) | Truthy (`1`, `true`, `yes`) disables MLflow/cloud tracking and locks Page 11's `Skip cloud (MLflow/DVC)` checkbox. Both `colab.py` and `aws_spot.py` unconditionally set `SAMAV_SKIP_CLOUD=1` on remote workers. |
| `SAMAV_COLAB_CACHE_RO` | Read if set (non-synthetic) | Not used | Auto-set (Colab) | Read-only Google Drive cache root auto-set by `colab.py` and read whenever `not synthetic` in `eeg_pipeline.py` and `teacher/data_loader.py` (even locally if exported; requires `all(...)` uncentered modalities for sentinel hit, with per-modality RO fallback). Ignored when `--synthetic`. |
| `SAMAV_BUNDLE_ID` | Not used | Not used | Auto-set (Colab / AWS Spot) | Auto-set by both `colab.py` and `aws_spot.py` (not user-set) to stamp `RunBundle` ID when `--emit-bundle` is passed on remote `embed`/`teacher` runs. |
| `HF_TOKEN` | Gated EEG only | Not used | Gated EEG only (`aws_spot` / `--export-notebook`) | Read-only HuggingFace token validated in memory when `cfg.requires_hf_token` is `True`. `embeddings/job_spec.py` blocks `requires_hf_token=True` on Colab CLI (`--backend colab`), whereas `--export-notebook` loads `HF_TOKEN` from Colab Secrets (`userdata.get("HF_TOKEN")`). **Not required** for ungated `edamame` (UME). |
| `SAMAV_UI_HOST` | Set by `samav ui` | Not used | Not used | Host string forwarded to the Streamlit child process by `samav ui --host`. |

### Architecture & Safety Notes

- **UME `EfficientNetContrastive` (`src/samav/embeddings/_edamame_backbone.py`):** `stem_conv (Conv1d(3, 64, k=3, stride=2, pad=1))` → `stem_bn` → `_Swish` → `16` `_MBConv1D` blocks (block `0` downsamples with `stride=2, use_skip=False`; blocks `1–15` use `stride=1, use_skip=True`; SE squeeze ratio `0.25`) → `head_conv (Conv1d(64, 248, 1))` → `head_bn` → `_Swish` → `AdaptiveAvgPool1d(1)` → `Linear(248, 64)`. Exact `366`-tensor key/shape/dtype inventory checked via `expected_edamame_encoder_specs(cfg)`.
- **Segment-local 3-channel decomposition (`decompose_eda_tonic_phasic`):** Applies order-2 Butterworth low-pass SOS (`0.05 Hz`) on segment-local z-scored `z` when `T >= ceil(sample_rate_hz / tonic_cutoff_hz)` (80 samples = 20 s @ 4 Hz), falling back to `tonic = mean(z)` on shorter segments (e.g., 3 s = 12-sample baselines), returning contiguous `float32` `(B, 3, T)` in exact `[mixed, phasic, tonic]` order.
- **Hash & backward compatibility:** `compute_encoder_config_hash(cfg)` appends EDA/UME fields **only** when `cfg.modality == "eda"`. Legacy `ShardCheckpointMeta` records (`flatline_counted=False`) automatically recompute for `eda` while staying cache-valid (with warning) for `eeg`/`ppg`.
- **MLflow & `RunBundle` budget:** Flattened `SamavConfig` (`eda_edamame` + `full_multimodal`) = `283` params + `8` `RunBundle.params` (including `teacher_eda_encoder`) = **`291 / 384`** (`MAX_RUN_PARAMS`), leaving `93` slots of headroom. `embed` logs `flatline_window_count`, `flatline_baseline_count`, `flatline_ratio`, and `flatline_baseline_ratio` in both MLflow and `RunBundle.metrics`.
- **Remote Teacher staging:** `DVC_REGISTERED_TEACHER_PAIRS["full_multimodal"] = (("eeg", "luna"), ("ppg", "normwear2"), ("eda", "edamame"))`; stages **both** `normalized/deap/eda/<enc>` and uncentered `embeddings/deap/eda/<enc>` (and forwards `--eda-encoder <enc>`).
- **DVC stages added (`dvc.yaml`):** `embed_eda_edamame`, `normalize_deap_eda`, `train_teacher_deap_full_multimodal`, and `eval_deap_r1_3` (all disjoint leaf outputs, `--skip-cloud --skip-dvc`).

### CLI Flags & Exit Codes

All commands exit **`0`** on pass, **`1`** on domain/verification error, and **`2`** on invalid Typer/CLI argument choices. With `--format json`, `SamavError` emits `{"passed": false, "errors": [...]}` on `samav embed {eeg,ppg,eda,verify}`, `samav norm run`, and `samav teacher train`; **`samav eval run`, `samav eval verify`, `samav norm verify`, and `samav teacher verify` emit Rich text `ERROR: ...` instead of JSON on `SamavError`**.

| Command | P1-S13 Key Flags | Default |
| :--- | :--- | :--- |
| `samav embed eda <dataset>` | `--encoder [edamame\|mock]`, `--backend [local\|colab\|aws_spot]`, `--gpu`, `--export-notebook`, `--out-dir`, `--gdrive-root`, `--sync-mode`, `--rclone-remote`, `--output-mode`, `--embed-source/--no-embed-source`, `--no-auto-disconnect`, `--synthetic`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--strict-full`, `--emit-bundle`, `--bundle-dvc-target`, `--reported-backend`, `--reported-profile`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `-o/--override`, `--format [text\|json]` | `--encoder edamame`, `--backend local`, `--format text` |
| `samav embed verify <dataset>` | `--modality [eeg\|ppg\|eda]`, `--encoder`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--embeddings-dir`, `--config-dir`, `--format [text\|json]` | `--modality eeg` (defaults encoder to `edamame` when `--modality eda`) |
| `samav norm run <dataset>` | `--modality [eeg\|ppg\|eda\|all]`, `--eeg-encoder`, `--ppg-encoder`, `--eda-encoder`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, path overrides, `--config-dir`, `-o/--override`, `--format [text\|json]` | `--modality all` (`eeg`+`ppg` unless `--eda-encoder` passed; `--eda-encoder` defaults to `edamame` when `--modality eda`) |
| `samav norm verify <dataset>` | Same as `norm run` (minus `--force`, `--dry-run`, `--skip-cloud`) | `--modality all` |
| `samav teacher train <dataset>` | `--mode [multimodal\|eeg_only\|full_multimodal\|all]`, `--trainer [torch\|mock]`, `--backend`, `--gpu`, `--export-notebook` + notebook flags, `--eeg-encoder`, `--ppg-encoder`, `--eda-encoder`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, path overrides, `--config-dir`, `-o/--override`, `--format [text\|json]` (hidden worker flags: `--emit-bundle`, `--reported-backend`, `--reported-profile`, `--bundle-dvc-target`) | `--mode multimodal`, `--trainer torch`, `--backend local` (`--mode all` includes `full_multimodal` only when `--eda-encoder` passed; `--eda-encoder` defaults to `edamame` when omitted for `--mode full_multimodal`) |
| `samav teacher verify <dataset>` | `--mode [multimodal\|eeg_only\|full_multimodal\|all]`, `--eeg-encoder`, `--ppg-encoder`, `--eda-encoder`, `--synthetic`, `--strict-full`, `--skip-dvc`, path overrides, `--config-dir`, `-o/--override`, `--format [text\|json]` | `--mode multimodal` |
| `samav eval run <dataset>` | `--candidate-mode [multimodal\|full_multimodal]`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--fail-on-gate`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--baselines-dir`, `--teacher-root`, `--eval-dir`, `--config-dir`, `-o/--override`, `--format [text\|json]` (unchanged P1-S12 CLI) | `--fail-on-gate` is `False` |
| `samav eval verify <dataset>` | `--candidate-mode [multimodal\|full_multimodal]`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--baselines-dir`, `--teacher-root`, `--eval-dir`, `--config-dir`, `-o/--override`, `--format [text\|json]` (unchanged P1-S12 CLI) | Exit `0` when 4 integrity gates pass |
| `python scripts/audit_deap_eda_polarity.py` | `--data-dir`, `--max-subject-idx`, `--dry-run`, `--format [text\|json]` (errors emit plain stderr text, or a `ValueError` traceback on malformed `.npz`, even with `--format json`) | `data/processed/deap`, `22`, `text` |

*(Note: `--format text|json` was also added to `samav embed eeg` and `samav embed ppg` for parity.)*

### Test Results

See [`.sdlc/test_results/P1-S13.md`](../.sdlc/test_results/P1-S13.md) for the full offline verification report (`16/16` test rows passing; `ruff check`, `mypy` across 181 files, `pytest`: `379 passed, 5 skipped, 1 warning`).

### Changed Files (`git diff --name-only main...HEAD`)

- **Configs & MLOps:**
  - `configs/embeddings/_eda_base.yaml`, `configs/embeddings/eda_edamame.yaml`, `configs/embeddings/eda_mock.yaml`, `configs/teacher/full_multimodal.yaml`
  - `dvc.yaml`, `.github/workflows/ci.yml`
- **Scripts:**
  - `scripts/audit_deap_eda_polarity.py`
- **Core Schema & Embeddings (`src/samav/`):**
  - `src/samav/config/schema.py` — expanded literals, 13 EDA/UME fields, cross-field validators, `TeacherConfig` bijection
  - `src/samav/embeddings/base.py` — `EDAEncoder`, `create_eda_encoder`, flatline fields, `modality="eda"` hash extension
  - `src/samav/embeddings/_adapter_utils.py` — `decompose_eda_tonic_phasic`, `expected_edamame_encoder_specs`, `expected_edamame_encoder_keys`
  - `src/samav/embeddings/_edamame_backbone.py` — audited pure-PyTorch `EfficientNetContrastive`
  - `src/samav/embeddings/eda_edamame.py` — frozen UME adapter (SHA-256 + HF symlink blob resolution + `(B, 3, T)` validator)
  - `src/samav/embeddings/eda_mock.py` — pure-NumPy flatline-safe mock EDA encoder
  - `src/samav/embeddings/eda_pipeline.py` — thin torch-free facade delegating to `_run_embedding_pipeline()`
  - `src/samav/embeddings/eeg_pipeline.py` — DEAP Geneva `-x` negation, raw flatline counting, shard aggregation, MLflow & `RunBundle` metrics
  - `src/samav/embeddings/_shards.py` — returns `ShardCheckpointMeta`; auto-recomputes uncounted `eda` shards
  - `src/samav/embeddings/job_spec.py` — registers `("eda", "edamame")`
  - `src/samav/embeddings/verifier.py` — forwards persisted flatline counts, ratio parity checks, EDA `max_flatline_ratio` gate, warning deduplication
- **Teacher (`src/samav/teacher/`):**
  - `src/samav/teacher/schemas.py` — `R1_2_TEACHER_MODES`, `ALL_TEACHER_MODES`
  - `src/samav/teacher/data_loader.py` — `eda_encoder` resolution, `all(...)` uncentered sentinel & per-modality `$SAMAV_COLAB_CACHE_RO` fallback
  - `src/samav/teacher/job_spec.py` — registers `full_multimodal`, stages `normalized` + `embeddings` for `eda`, forwards `--eda-encoder`
  - `src/samav/teacher/pipeline.py` — `eda_encoder` field, logs `teacher_eda_encoder`
  - `src/samav/teacher/verifier.py` — accepts `eda_encoder`
- **CLI (`src/samav/cli/`):**
  - `src/samav/cli/embed.py`, `src/samav/cli/norm.py`, `src/samav/cli/teacher.py`
- **Workbench UI (`src/samav/ui/`):**
  - `src/samav/ui/eda_helpers.py`, `src/samav/ui/pages/11_eda_integration.py`, `src/samav/ui/app.py`
  - `src/samav/ui/normalization_helpers.py`, `src/samav/ui/pages/08_baseline_normalization.py`
  - `src/samav/ui/teacher_helpers.py`, `src/samav/ui/pages/09_teacher_training.py`
- **Tests & Fixtures:**
  - `tests/fixtures/edamame_golden_output.json`
  - `tests/test_eda_embeddings.py`, `tests/test_full_multimodal_teacher.py`, `tests/test_ui_eda_integration.py`
  - `tests/test_boundaries.py`, `tests/test_teacher_pipeline.py`, `tests/test_ui_eval.py`, `tests/test_ui_teacher.py`
- **Docs, Specs, Logs & Project Tracking:**
  - `docs/Doc-P1-S13.md`
  - `.guidelines/changes.md`, `.specs/Solution Specificaiton.md`, `.specs/current-feature.md`, `.specs/features/FS/FS-P1-S13.md`, `.specs/features/TS/TS-P1-S13.md`, `.specs/features/backlog/P1-S13.md`
  - `.sdlc/spec_review/P1-S13.md`, `.sdlc/design_review/P1-S13.md`, `.sdlc/build_review/P1-S13.md`, `.sdlc/test_results/P1-S13.md`, `.sdlc/state/P1-S13/state.json`, `.sdlc/logs/P1-S13/*`

---

## Limitations & Known Issues

- **120-sample IIR boundary attenuation (accepted):** On 30 s DEAP windows (120 samples @ 4 Hz), the order-2 `0.05 Hz` Butterworth `sosfiltfilt` has a 20 s time constant with clamped `padlen` (~9 samples = 2.25 s), causing mild edge attenuation on non-stationary ramps/steps. Kept strictly segment-local to preserve zero cross-window leakage.
- **No scientific lift gate in P1-S13:** `eval run/verify --candidate-mode full_multimodal` enforces 4 artifact/integrity gates only (`--fail-on-gate` defaults to `False`). Final `@champion` Teacher selection combining DEAP, **MAHNOB-HCI** (`P1-S15`), and subject-identity linear probe (`P1-S16`) evidence is deferred to **`P1-S17`**.
- **Deferred scope:** **MAHNOB-HCI** EDA canonicalization/validation (`P1-S14`, `P1-S15`), subject-identity linear probe on $L_T$ (`P1-S16`), automated Gate 1 `@champion` freeze (`P1-S17`), and Phase 2 Profile 2 (`PPG + EDA + Motion`) Student distillation.
- **Windows host test skip:** `test_edamame_load_weights_handles_symlinked_hf_snapshot` skips on Windows hosts without symlink creation privileges.
- **Pre-existing MLflow warning:** Full `pytest` emits one pre-existing SQLAlchemy `SADeprecationWarning` from `mlflow` in `test_mlflow_client.py::test_sqlite_mlflow_run_integration_and_readback`.
- **Single-dataset UI scope:** Page 11 currently targets `deap` only; `mahnob` support arrives in `P1-S14`/`P1-S15`.
