# P1-S15 — Cross-Dataset Teacher Validation (DENS)

## Overview & Glossary

**P1-S15** (Release **R1.3**) validates SAMAV's Multimodal Teacher ($L_T$) beyond **DEAP** on the canonicalized **DENS (`ds003751@1.0.6`)** cohort from P1-S14 (`27` retained subjects, `159` complete `60 s` trials, `636` overlapping `30 s` windows at `128 Hz`, `32` CAR-referenced DEAP-ordered 10–20 EEG channels, `1` chest `ECG` mapped to the `"ppg"` cardiac slot, and `0` EDA channels).

It delivers two complementary, zero-leakage validation tracks:

- **Track A — Native DENS Validation:** Adapts classical feature extraction (`src/samav/features/`) for `cardiac_source == "chest_ecg"` (`neurokit2.ecg_process`) and `0`-EDA datasets (4-column cardiac table) while keeping DEAP's `feature_config_hash` and 8-column cache bit-identical; auto-composes `dataset=<name>` and `splits=<name>` across `baselines`, `norm`, `teacher`, and `eval` CLIs; and fails fast if `mode == "full_multimodal"` is requested on a `0`-EDA dataset.
- **Track B — Zero-Shot Cross-Dataset Transfer (`DEAP -> DENS`):** Adds a pure-NumPy, `torch`/`safetensors`/`scipy`/`sklearn`/`pandas`-free F32 `.safetensors` inference and evaluation engine (`src/samav/eval/_safetensors_infer.py`, `src/samav/eval/transfer.py`, `_transfer_io.py`, `_transfer_verifier.py`). It scores frozen **DEAP** Teacher checkpoints (`vk` and `final`) across `loso`, `lso`, and `bi_disjoint` directly on unlabeled-resting-centered DENS EEG and raw DENS cardiac embeddings standardized strictly with **source DEAP** `fold_stats.parquet` — reading zero DENS split files and zero DENS labels during scaling. Results are verified via a 4-gate read-only verifier (`samav eval verify-transfer`) and surfaced in **SAMAV Workbench Page 13 (`13_cross_dataset_validation.py`)**.

### Glossary

| Term | Plain-Language Meaning |
| :--- | :--- |
| **Track A (Native DENS)** | Trains and evaluates the Teacher directly on DENS (`splits=dens`: `5`-fold `LOSO`/`LSO`, `4`-fold `Bi-Disjoint`) to test pipeline and architecture generalization. |
| **Track B (Zero-Shot Transfer)** | Applies frozen source-dataset (`deap`) Teacher checkpoints directly to target-dataset (`dens`) embeddings with zero fine-tuning and zero target-split/label scaling. |
| **Chest-ECG (`"ppg"` slot)** | DENS records chest electrical `ECG` stored in SAMAV's canonical `"ppg"` channel slot (`cardiac_source: "chest_ecg"`). Classical baselines dispatch `neurokit2.ecg_process` instead of `ppg_process`. |
| **`exact_erf` / `tanh_approx` GELU** | Pure-NumPy activation dispatch matching PyTorch's exact `math.erf` GELU (`trainer == "torch"`) or `trainer_mock.py`'s `tanh` approximation (`trainer == "mock"`). |
| **`chance_baseline`** | Constant all-negative reference predictor (`y_prob = 0.5`, `y_pred = 0`), yielding exact `AUROC = 0.50` and `balanced_accuracy = 0.50` for above-chance paired bootstrap gating. |
| **Option 1A Exit & Rollup Policy** | CLI exits `0` by default when 4-gate integrity passes (`report.passed == True`); opt-in `--fail-on-gate` exits `1` if `transfer_overall_passed` (or `gate1_overall_passed`) is `False`. By default, `transfer_overall_passed` tracks `transfer_vs_chance_passed` (`12/12` slices), while `transfer_vs_eeg_only_passed` and `transfer_concordance_passed` are recorded as explicit sub-verdicts. |
| **Zero-Manual-Lookup** | All dataset, split, encoder, checkpoint, normalized, embedding, and transfer paths resolve automatically from Hydra configs and source `teacher_audit.json` provenance. |

### Track & Mode Comparison

| Track / Command | Dependencies | Reads Target Splits / Labels for Scaling? | Primary Output Directory | Default CLI Exit Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Track A: Native DENS (`samav eval run dens`)** | `--group biosignal` for real baselines; `[gpu]` extra for `torch` training; core CPU for eval | Yes (uses DENS's own leak-free folds) | `data/[synthetic/]eval/dens/multimodal/` | 4-gate integrity (`--fail-on-gate` checks `gate1_overall_passed`) |
| **Track B: Zero-Shot (`samav eval transfer`)** | Core CPU only (zero `torch`/`safetensors`/`scipy`/`sklearn`/`pandas`) | **No** (source `fold_stats.parquet` + unlabeled target resting centroids only) | `data/[synthetic/]eval/transfer/<src>_to_<tgt>/` | 4-gate integrity (`--fail-on-gate` checks `transfer_overall_passed`) |
| **Synthetic CI Mode (`--synthetic`)** | Core CPU (`--group biosignal` for classical baselines) | Same zero-leakage rules per track | `data/synthetic/...` (isolated from real outputs) | Same 4-gate integrity; never uploads to MLflow/S3 |

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **Remote GPU environment (real `torch` training & FM embedding)** | Requires external Colab Pro or AWS Spot GPU session for `luna` / `reve` / `normwear2` embeddings and `torch` Teacher training (Track A). | **Recommended (Colab Web UI via `rclone`):** Complete one-time `colab_gdrive:` setup per [Doc-P1-S07.md](Doc-P1-S07.md#web-ui-fallback-no-colab-cli), stage `processed/dens/` via `scripts/sync_gdrive_cache.py --dataset dens --mode rclone --rclone-remote colab_gdrive:`, export/upload notebooks with `--backend colab --export-notebook --rclone-remote colab_gdrive:`, and pull outputs with `samav compute import-bundle --rclone-remote colab_gdrive:` (`compute.gdrive_cache_dir` defaults to `/content/drive/MyDrive/samav_cache`). Track B evaluation itself runs 100% locally on CPU. |
| **AWS credentials / SSO session** *(optional, real MLflow logging only)* | User-specific IAM identity; only needed when logging non-synthetic transfer runs to remote MLflow. | Authenticate via `aws sso login` (or IAM env vars) before omitting `--skip-cloud`. Use `--skip-cloud` or `SAMAV_SKIP_CLOUD=1` for offline runs. |
| **Offline policy** (`SAMAV_SKIP_CLOUD`) | Opt-in operator preference to skip remote MLflow logging without passing `--skip-cloud` per command. | Export `SAMAV_SKIP_CLOUD=1` in your shell, or pass `--skip-cloud`. |

### OS & Shell Prerequisites

- **Python:** `>= 3.12, < 3.13` managed by `uv >= 0.11.25`.
- **Single-command locked sync** (always combine all required `--group` / `--extra` flags in **one** command so exact `uv sync --frozen` never uninstalls previously synced optional groups):
  - **Offline evaluation, UI, MLOps, and tests (no real ECG feature extraction or PyTorch):**

    ```powershell
    # PowerShell 5.1 (Windows)
    uv sync --frozen --group dev --group ui --group mlops
    ```

    ```bash
    # bash (Linux / macOS / WSL2)
    uv sync --frozen --group dev --group ui --group mlops
    ```

  - **Full local workflow including real/synthetic DENS chest-ECG classical baselines (`biosignal` installs `neurokit2`, `mne`, `pyriemann`, `lightgbm`):**

    ```powershell
    # PowerShell 5.1 (Windows)
    uv sync --frozen --group dev --group ui --group mlops --group biosignal
    ```

    ```bash
    # bash (Linux / macOS / WSL2)
    uv sync --frozen --group dev --group ui --group mlops --group biosignal
    ```

- **Do not share `.venv/` or `.terraform/` across Windows and WSL2/Linux** — keep separate environments per OS.
- **PowerShell 5.1 note:** Do not use `&&` or `||`. For interactive terminals, run commands one per line as shown below (do **not** append `exit $LASTEXITCODE`, which closes your terminal tab on error). Only add `if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }` inside a standalone `.ps1` script file.
- **Windows symlink note:** Symlink-rejection sub-checks in `tests/test_cross_dataset_transfer.py` and `tests/test_ui_cross_dataset.py` skip cleanly on unprivileged Windows hosts; all mocked symlink, traversal, and path-escape checks run everywhere.

### Workflow 1: Synthetic Offline End-to-End Smoke (Track A + Track B, Zero Cost)

Requires synthetic DEAP artifacts in `data/synthetic/` (generated by P1-S03–P1-S11) and synthetic DENS artifacts (generated below). Lead with `--dry-run` before writing outputs.

```powershell
# PowerShell 5.1 (run one command per line; omit `exit` in interactive shells)
# 1. Synthetic DEAP prerequisites (if not already present under data/synthetic/)
uv run samav data run deap --synthetic --subjects 4 --skip-cloud --skip-dvc
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc

# 2. Track A — Native synthetic DENS (auto-composes dataset=dens, splits=dens)
uv run samav data run dens --synthetic --subjects 4 --skip-cloud --skip-dvc
uv run samav splits generate dens --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav baselines run dens --synthetic --skip-cloud --skip-dvc
uv run samav baselines verify dens --synthetic --skip-dvc
uv run samav embed eeg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed ppg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav norm run dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc
uv run samav teacher train dens --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav eval run dens --synthetic --skip-cloud --skip-dvc -o eval=fast_ci
uv run samav eval verify dens --synthetic --skip-dvc -o eval=fast_ci

# 3. Track B — Zero-shot DEAP -> DENS transfer (dry-run, run, verify)
uv run samav eval transfer --source deap --target dens --modes all --expected-trainer mock --synthetic --dry-run --skip-cloud --skip-dvc -o eval.n_bootstrap=200
uv run samav eval transfer --source deap --target dens --modes all --expected-trainer mock --synthetic --skip-cloud --skip-dvc -o eval.n_bootstrap=200
uv run samav eval verify-transfer --source deap --target dens --modes all --synthetic --skip-dvc -o eval.n_bootstrap=200 --format json
```

```bash
# bash (Linux / macOS / WSL2)
# 1. Synthetic DEAP prerequisites (if not already present under data/synthetic/)
uv run samav data run deap --synthetic --subjects 4 --skip-cloud --skip-dvc && \
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc && \
uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc && \
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
# 2. Track A — Native synthetic DENS (auto-composes dataset=dens, splits=dens)
uv run samav data run dens --synthetic --subjects 4 --skip-cloud --skip-dvc && \
uv run samav splits generate dens --synthetic --k-folds 4 --skip-cloud --skip-dvc && \
uv run samav baselines run dens --synthetic --skip-cloud --skip-dvc && \
uv run samav baselines verify dens --synthetic --skip-dvc && \
uv run samav embed eeg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav embed ppg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav norm run dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc && \
uv run samav teacher train dens --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav eval run dens --synthetic --skip-cloud --skip-dvc -o eval=fast_ci && \
uv run samav eval verify dens --synthetic --skip-dvc -o eval=fast_ci && \
# 3. Track B — Zero-shot DEAP -> DENS transfer (dry-run, run, verify)
uv run samav eval transfer --source deap --target dens --modes all --expected-trainer mock --synthetic --dry-run --skip-cloud --skip-dvc -o eval.n_bootstrap=200 && \
uv run samav eval transfer --source deap --target dens --modes all --expected-trainer mock --synthetic --skip-cloud --skip-dvc -o eval.n_bootstrap=200 && \
uv run samav eval verify-transfer --source deap --target dens --modes all --synthetic --skip-dvc -o eval.n_bootstrap=200 --format json
```

### Workflow 2: Track A — Real Native DENS Pipeline (Colab Web UI via `rclone`)

Assumes `data/processed/dens/` (`27` subjects, `636` windows) is already canonicalized via P1-S14, the `--group biosignal` sync block is installed for `samav baselines run dens`, and a dedicated `rclone` remote `colab_gdrive:` bound to your Colab Google account is configured (one-time setup: [Doc-P1-S07.md](Doc-P1-S07.md#web-ui-fallback-no-colab-cli); verify with `rclone lsd colab_gdrive:`). `dataset=dens` and `splits=dens` are auto-composed by `splits`, `baselines`, `norm`, `teacher`, and `eval`. `compute.gdrive_cache_dir` defaults to `/content/drive/MyDrive/samav_cache` in `configs/compute/colab_gpu.yaml` (override via `-o compute.gdrive_cache_dir=<path>` only to customize).

> **Note:** `--export-notebook` cannot be combined with `--mode all` on `samav teacher train` — export `multimodal` and `eeg_only` separately. Passing `--rclone-remote colab_gdrive:` implies `--sync-mode rclone`, `--output-mode drive`, `--no-embed-source`, and `AUTO_DISCONNECT=True`. *(If you omit `--export-notebook --rclone-remote`, `samav` uses the direct `google-colab-cli` submit path instead; omitting only `--rclone-remote` falls back to manual browser upload/download.)*

```powershell
# PowerShell 5.1 (run step-by-step; wait for each Colab notebook run before importing)
# 1. Local splits & chest-ECG classical baselines
uv run samav splits generate dens --skip-cloud --skip-dvc
uv run samav baselines run dens --skip-cloud --skip-dvc
uv run samav baselines verify dens --skip-dvc

# 2. Stage canonical processed/dens/ to Google Drive via rclone (dry-run first)
uv run python scripts/sync_gdrive_cache.py --dataset dens --mode rclone --rclone-remote colab_gdrive: --dry-run
uv run python scripts/sync_gdrive_cache.py --dataset dens --mode rclone --rclone-remote colab_gdrive:

# 3. Export & upload Colab Web notebooks for EEG (luna) and ECG/PPG (normwear2) embeddings
#    (Optional: swap `--encoder luna` -> `--encoder reve` to match reve-trained DEAP Teachers)
uv run samav embed eeg dens --encoder luna --backend colab --gpu L4 --export-notebook --rclone-remote colab_gdrive:
uv run samav embed ppg dens --encoder normwear2 --backend colab --gpu L4 --export-notebook --rclone-remote colab_gdrive:
# -> Open each run_<job_id>.ipynb from Google Drive on colab.google.com, select L4 GPU, Run All.
# -> Pull & import each finished bundle (pass --job-id <id> when importing a specific job):
uv run samav compute import-bundle --job-id <eeg_job_id> --rclone-remote colab_gdrive: --confirm-stopped
uv run samav compute import-bundle --job-id <ppg_job_id> --rclone-remote colab_gdrive: --confirm-stopped
uv run samav embed verify dens --modality eeg --encoder luna --strict-full
uv run samav embed verify dens --modality ppg --encoder normwear2 --strict-full

# 4. Local baseline normalization
uv run samav norm run dens --modality all --eeg-encoder luna --ppg-encoder normwear2

# 5. Stage Teacher inputs to Google Drive via rclone (required by teacher train --backend colab)
rclone copy data/splits/dens colab_gdrive:samav_cache/splits/dens
rclone copy data/normalized/dens/eeg/luna colab_gdrive:samav_cache/normalized/dens/eeg/luna
rclone copy data/normalized/dens/ppg/normwear2 colab_gdrive:samav_cache/normalized/dens/ppg/normwear2
rclone copy data/embeddings/dens/ppg/normwear2 colab_gdrive:samav_cache/embeddings/dens/ppg/normwear2

# 6. Export & upload Colab Web notebooks for Teacher training (one mode at a time; no --mode all)
uv run samav teacher train dens --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --export-notebook --rclone-remote colab_gdrive: --out-dir data/compute/notebooks
uv run samav teacher train dens --mode eeg_only --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --export-notebook --rclone-remote colab_gdrive: --out-dir data/compute/notebooks
# -> Open each run_<job_id>.ipynb from Google Drive on colab.google.com, select GPU, Run All.
# -> Pull & import each finished bundle:
uv run samav compute import-bundle --job-id <mm_job_id> --rclone-remote colab_gdrive: --confirm-stopped
uv run samav compute import-bundle --job-id <eeg_only_job_id> --rclone-remote colab_gdrive: --confirm-stopped
uv run samav teacher verify dens --mode all --eeg-encoder luna --ppg-encoder normwear2 --strict-full

# 7. Local CPU Gate 1 evaluation on Native DENS
uv run samav eval run dens --dry-run
uv run samav eval run dens
uv run samav eval verify dens
```

```bash
# bash (Linux / macOS / WSL2 — run each phase around the Colab Web executions)
# 1. Local splits & chest-ECG classical baselines
uv run samav splits generate dens --skip-cloud --skip-dvc && \
uv run samav baselines run dens --skip-cloud --skip-dvc && \
uv run samav baselines verify dens --skip-dvc && \
# 2. Stage canonical processed/dens/ to Google Drive via rclone (dry-run first)
uv run python scripts/sync_gdrive_cache.py --dataset dens --mode rclone --rclone-remote colab_gdrive: --dry-run && \
uv run python scripts/sync_gdrive_cache.py --dataset dens --mode rclone --rclone-remote colab_gdrive: && \
# 3. Export & upload Colab Web notebooks for EEG (luna) and ECG/PPG (normwear2) embeddings
uv run samav embed eeg dens --encoder luna --backend colab --gpu L4 --export-notebook --rclone-remote colab_gdrive: && \
uv run samav embed ppg dens --encoder normwear2 --backend colab --gpu L4 --export-notebook --rclone-remote colab_gdrive:
# -> Run both run_<job_id>.ipynb notebooks on colab.google.com (L4 GPU, Run All), then:
uv run samav compute import-bundle --job-id <eeg_job_id> --rclone-remote colab_gdrive: --confirm-stopped && \
uv run samav compute import-bundle --job-id <ppg_job_id> --rclone-remote colab_gdrive: --confirm-stopped && \
uv run samav embed verify dens --modality eeg --encoder luna --strict-full && \
uv run samav embed verify dens --modality ppg --encoder normwear2 --strict-full && \
# 4. Local baseline normalization
uv run samav norm run dens --modality all --eeg-encoder luna --ppg-encoder normwear2 && \
# 5. Stage Teacher inputs to Google Drive via rclone
rclone copy data/splits/dens colab_gdrive:samav_cache/splits/dens && \
rclone copy data/normalized/dens/eeg/luna colab_gdrive:samav_cache/normalized/dens/eeg/luna && \
rclone copy data/normalized/dens/ppg/normwear2 colab_gdrive:samav_cache/normalized/dens/ppg/normwear2 && \
rclone copy data/embeddings/dens/ppg/normwear2 colab_gdrive:samav_cache/embeddings/dens/ppg/normwear2 && \
# 6. Export & upload Colab Web notebooks for Teacher training (one mode at a time)
uv run samav teacher train dens --mode multimodal --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --export-notebook --rclone-remote colab_gdrive: --out-dir data/compute/notebooks && \
uv run samav teacher train dens --mode eeg_only --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab --export-notebook --rclone-remote colab_gdrive: --out-dir data/compute/notebooks
# -> Run both run_<job_id>.ipynb notebooks on colab.google.com (GPU, Run All), then:
uv run samav compute import-bundle --job-id <mm_job_id> --rclone-remote colab_gdrive: --confirm-stopped && \
uv run samav compute import-bundle --job-id <eeg_only_job_id> --rclone-remote colab_gdrive: --confirm-stopped && \
uv run samav teacher verify dens --mode all --eeg-encoder luna --ppg-encoder normwear2 --strict-full && \
# 7. Local CPU Gate 1 evaluation on Native DENS
uv run samav eval run dens --dry-run && \
uv run samav eval run dens && \
uv run samav eval verify dens
```

Pass `--skip-cloud --skip-dvc` on local steps if running offline without MLflow/DVC. *(Direct `google-colab-cli` alternative: replace steps 3 and 6's `--export-notebook --rclone-remote colab_gdrive:` flags with plain `--backend colab`.)*

### Workflow 3: Track B — Real Zero-Shot `DEAP -> DENS` Transfer

Active `(modality, encoder_name)` pairs resolve automatically from source `teacher_audit.json` (`modality_provenance`). Pass `--eeg-encoder` / `--ppg-encoder` only to assert a specific encoder pair.

```powershell
# PowerShell 5.1 (run one command per line; omit `exit` in interactive shells)
uv run samav eval transfer --source deap --target dens --modes all --dry-run
uv run samav eval transfer --source deap --target dens --modes all --expected-trainer torch
uv run samav eval verify-transfer --source deap --target dens --modes all --format text
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav eval transfer --source deap --target dens --modes all --dry-run && \
uv run samav eval transfer --source deap --target dens --modes all --expected-trainer torch && \
uv run samav eval verify-transfer --source deap --target dens --modes all --format text
```

Use `--fail-on-gate` on CI/gate checks that should exit `1` when `transfer_overall_passed` is `False` (or pass `-o eval.transfer_require_vs_eeg_only=true -o eval.transfer_require_concordance=true` to tighten the rollup).

### SAMAV Workbench UI — Page 13 (`13_cross_dataset_validation.py`)

**Launch command:**

```powershell
# PowerShell 5.1
uv run streamlit run src/samav/ui/app.py
```

```bash
# bash (Linux / macOS / WSL2)
uv run streamlit run src/samav/ui/app.py
```

Open **13 Cross-Dataset Validation** in the sidebar. Pages **04 Classical Baselines** and **10 Gate 1 Evaluation** also include `"dens"` in their dataset selectors (Page 10 restricts `Candidate teacher mode` to `["multimodal"]` on `0`-EDA datasets and resets `eval_candidate_mode` from `"full_multimodal"` to `"multimodal"`).

- **OS / Mode Limits:** Pure-CPU in-process runner (zero `torch`, `safetensors`, `scipy`, `sklearn`, `boto3`, or `mlflow` imports in `transfer_helpers.py`). `n_bootstrap` is bounded to `100..50,000`.
- **Sidebar Controls (`xds_*` session-state keys):**
  - `Synthetic mode` (`xds_synthetic`, default `True`)
  - `Transfer modes` (`xds_modes`, options `["all", "multimodal", "eeg_only"]`, default `"all"`)
  - `Bootstrap replicates (B)` (`xds_n_bootstrap`, default `2000`, step `100`)
  - `Force recompute` (`xds_force`, default `False`)
  - `Skip MLflow cloud logging` (`xds_skip_cloud`, default `True`; locked `True` whenever `Synthetic mode` is on or `SAMAV_SKIP_CLOUD` is truthy)
  - **Context-switch reset behavior:** Changing `(xds_synthetic, xds_modes)` clears `xds_last_error`, `xds_last_warning`, and `xds_last_banner` while preserving `xds_n_bootstrap`, `xds_force`, and `xds_skip_cloud`.
- **KPIs, Banner & Charts:**
  - Top 5 KPI cards: `Native DENS Gate 1`, `Zero-Shot Overall`, `Zero-Shot vs Chance 0.50`, `Zero-Shot vs EEG-Only`, and `DENS Concordance (>5 pp)`.
  - Informational caveat banner listing `transfer_target_caveats` (`no_eda_channel`, `cardiac_chest_ecg_to_ppg_slot`, `upstream_fdt_truncation_recovered_27_of_34_subjects`).
  - **Tab 1 — Native DENS Scorecard:** Reuses Page 10 forest and concordance figures for `data/[synthetic/]eval/dens/multimodal/` with `Protocol`, `Metric`, `Reference model`, and `Concordance checkpoint` selectors.
  - **Tab 2 — Zero-Shot DEAP -> DENS Transfer:** Shows `Source protocol`, `Metric`, `Candidate model`, `Reference model`, and `Checkpoint` selectors, absolute target score cards with 95% CIs (`[candidate_ci_low, candidate_ci_high]`), paired bootstrap forest plot (`vs. chance_baseline` and `vs. eeg_only_teacher`), DENS concordant vs. discordant grouped bar chart, and an expandable reproducible CLI command block.
  - Both tabs render independently: missing artifacts show `st.info` with the exact CLI command; corrupt, hash-mismatched, or symlinked artifacts show `st.error`.
- **Action Trigger & Concurrency:** Clicking **Run Zero-Shot DEAP -> DENS Transfer** executes `run_transfer_pipeline()` in-process under the sibling file lock (`.<source>_to_<target>.transfer.lock`). If another CLI/UI process holds the lock, Page 13 displays an `st.warning` (`Transfer runner busy: ...`) without crashing.
- **CLI-Only Flags (`samav eval transfer`; not exposed in Page 13, which hardcodes `source="deap"` and `target="dens"`):** `--source`, `--target`, `--expected-trainer`, `--eeg-encoder`, `--ppg-encoder`, `--strict-full`, `--dry-run`, `--fail-on-gate`, `--skip-dvc`, `--data-dir`, `--source-data-dir`, `--target-data-dir`, `--transfer-dir`, `--config-dir`, `-o/--override`, and `--format`. (`samav eval verify-transfer` exposes the read-only subset listed in the Appendix.)

---

## Common Operations & Troubleshooting

### Day-2 Commands

| Task | Command |
| :--- | :--- |
| Force full transfer recomputation | `uv run samav eval transfer --source deap --target dens --modes all --force` |
| Verify single-mode (`multimodal` only) transfer | `uv run samav eval verify-transfer --source deap --target dens --modes multimodal --format json` |
| Run transfer using custom split data roots (e.g., hermetic CI) | `uv run samav eval transfer --source deap --target dens --source-data-dir data --target-data-dir <tmp> --transfer-dir <out> --synthetic --skip-cloud --skip-dvc` |
| Inspect DVC pipeline graph (27 stages) | `uv run dvc dag` / `uv run dvc stage list` |
| Re-run Track B DVC stage | `uv run dvc repro eval_transfer_deap_to_dens` |

### Troubleshooting Table

| Symptom / Exact Error or Warning | Cause | Fix |
| :--- | :--- | :--- |
| `neurokit2 is required for peripheral feature extraction. Install biosignal dependencies via \`uv sync --group biosignal\`.` | Running `samav baselines run dens` without the `biosignal` dependency group. | Sync all needed groups in one command: `uv sync --frozen --group dev --group ui --group mlops --group biosignal`. |
| `Teacher mode 'full_multimodal' requires modality 'eda', but dataset 'dens' has 0 EDA channels.` | Requested 3-modality `full_multimodal` Teacher on DENS (which has `0` EDA channels). | Use `--mode all`, `--mode multimodal`, or `--mode eeg_only` on DENS. |
| `full_multimodal is not supported on 0-EDA target dataset 'dens'` | Passed `-o eval=full_multimodal` (or `eval.candidate_mode=full_multimodal`) to `samav eval transfer`. | Remove that override or use default `eval=transfer`. |
| `Cross-dataset encoder parity mismatch for '<mod>': source=(...) vs target=(...)` | Source DEAP and target DENS embedding caches differ in `encoder_name`, `embedding_dim`, or `encoder_config_hash`. | Re-embed DENS with the exact encoder name and config used by the source DEAP `teacher_audit.json`, or pass matching source Teachers. |
| `Source teacher encoder assertion failed for '<mod>': provenance=... != asserted=...` | `--eeg-encoder` or `--ppg-encoder` does not match the encoder recorded in source `teacher_audit.json`. | Omit the assertion flag to auto-resolve from source provenance, or point at the matching Teacher checkpoint directory. |
| `Gate 1 parity mismatch for transfer_config_hash` | Persisted transfer artifacts were created with different `eval.*` / `transfer_*` policy (e.g., `transfer_pred_threshold` or `n_bootstrap`) or seed. | Re-run `samav eval transfer ... --force` with the intended config, or verify using the matching `-o` overrides. |
| `Gate 1 unexpected orphan files in transfer_dir: [...]` | Extra files placed inside `data/[synthetic/]eval/transfer/<src>_to_<tgt>/`. | Remove extra files; only `transfer_predictions.parquet`, `transfer_bootstrap_ci.parquet`, `transfer_concordance.parquet`, and `transfer_audit.json` are permitted. |
| `Refusing legacy pickle/ZIP checkpoint format: <path>` | Checkpoint starts with pickle (`0x80`) or ZIP (`PK`) magic bytes instead of valid F32 `.safetensors`. | Use genuine `.safetensors` checkpoints produced by `samav teacher train`. |
| `Refusing symlink checkpoint path component: <path>` | Checkpoint or parent directory is a symlink (checked before `.resolve()`). | Replace symlinks with regular files/directories inside `source_teacher_dir`. |
| `Pipeline is locked by another process (<lock_path>). Wait for it to finish or remove the stale lockfile.` | Concurrent CLI or Page 13 transfer run holds the sibling lock (blocks up to `splits.lock_timeout_seconds` quietly before failing). | Wait for the active process to finish; stale locks from dead same-host PIDs or older than `splits.stale_lock_ttl_seconds` recover automatically. |
| `Corrupt or unreadable transfer artifacts: is_synthetic mismatch: ...` | Page 13 `Synthetic mode` toggle disagrees with persisted `transfer_audit.json` in the target directory. | Toggle `Synthetic mode` to match or re-run transfer for the selected scope. |

---

## Appendix: Architecture & Reference

### Configuration Profiles & Paths

- **New Hydra profile:** `configs/eval/transfer.yaml` (inherits `/eval/default@_here_`).
- **Key `EvalConfig` `transfer_*` fields (`src/samav/config/schema.py`, flattened `SamavConfig` = `312 / 384` `MAX_RUN_PARAMS`):**
  - `transfer_subdir`: `"eval/transfer"`
  - `synthetic_transfer_subdir`: `"synthetic/eval/transfer"`
  - `transfer_modes`: `("multimodal", "eeg_only")`
  - `transfer_pred_threshold`: `0.5` (`(0, 1)`)
  - `transfer_require_vs_eeg_only`: `false`
  - `transfer_require_concordance`: `false`
  - `transfer_target_caveats`: `("no_eda_channel", "cardiac_chest_ecg_to_ppg_slot", "upstream_fdt_truncation_recovered_27_of_34_subjects")`
  - `transfer_max_checkpoint_bytes`: `67108864` (64 MiB)
  - `transfer_max_windows`: `100000`
  - `transfer_max_subjects`: `1000`
  - `transfer_max_source_folds`: `64` (`[1, 256]`)
- **Hash preservation:**
  - `compute_feature_config_hash()` adds `cardiac_source` and `eda_features_present` only when non-default (`cardiac_source != "ppg" or not eda_features_present`), keeping DEAP's `data/features/deap/` cache bit-identical.
  - `compute_eval_config_hash()` excludes all `transfer_*` keys, keeping DEAP's `data/eval/deap/*` caches bit-identical.
  - `compute_transfer_config_hash()` hashes non-path `transfer_*` fields (excluding `transfer_subdir` and `synthetic_transfer_subdir`), policy bootstrap/concordance fields (excluding operational fields such as `bootstrap_chunk_size` and `concordance_include_references`), `seed`, datasets, `evaluated_modes`, `trainer`, and `source_folds_by_protocol`.
- **Persisted Track B artifact layout** (`data/[synthetic/]eval/transfer/<source>_to_<target>/`, locked via sibling `.<source>_to_<target>.transfer.lock`):
  - `transfer_predictions.parquet` (`TRANSFER_PREDICTIONS_ARROW_SCHEMA`, non-nullable `zstd`, `36 * N_win` rows dual-mode / `18 * N_win` single-mode)
  - `transfer_bootstrap_ci.parquet` (`TRANSFER_BOOTSTRAP_ARROW_SCHEMA`, non-nullable `zstd`, `162` rows dual-mode / `54` single-mode)
  - `transfer_concordance.parquet` (`CONCORDANCE_ARROW_SCHEMA`, non-nullable `zstd`, `72` rows dual-mode / `36` single-mode; `0` if `concordance_enabled == False`)
  - `transfer_audit.json` (`TransferAuditReport`, committed last via staging + backup/rollback)
- **Classical feature columns (Track A, `0`-EDA):** `CARDIAC_FEATURE_COLUMNS = ("ppg_hr_mean", "ppg_rmssd", "ppg_sdnn", "ppg_pnn50")`.
- **MLflow tracking (non-synthetic, non-`--skip-cloud` only):** Logs run `transfer-<source>-to-<target>` to `eval.mlflow_experiment_name` (`samav-eval`) with tags `story="P1-S15"`, `source_dataset`, `target_dataset`, `trainer`, `synthetic`, `transfer_overall`, compact `<= 64`-char metrics (`xds.*`, `xb.*`, `xc.*`), and `transfer_audit.json` artifact under `transfer/`.

### Environment Variables

No new environment variables are introduced by P1-S15. `.env` files are **not** auto-loaded.

| Variable | Scope (Local / CI / Container / Remote Worker) | Effect |
| :--- | :--- | :--- |
| `SAMAV_SKIP_CLOUD` | Local & CI (read via `resolve_skip_cloud()`, `mlflow_run()`, `smoke.py`, and `eda_helpers.py`); container only when explicitly passed (e.g., `-e SAMAV_SKIP_CLOUD=1` — neither `Dockerfile.base` nor `docker-compose.yml` declares or forwards it); injected as `"1"` on remote workers (`aws_spot.py`, `colab.py`) | Truthy (`1`, `true`, `yes`) skips remote MLflow logging identically to `--skip-cloud`, locks Page 13's `Skip MLflow cloud logging` checkbox on, and causes `mlflow_run()` to raise `TrackingError` if invoked directly. |

### CLI Flags & Exit Codes (`samav eval transfer` / `samav eval verify-transfer`)

**`samav eval transfer`:** `--source` (`"deap"`), `--target` (`"dens"`), `--modes` (`all|multimodal|eeg_only`, default `all`), `--expected-trainer` (`torch|mock`), `--eeg-encoder`, `--ppg-encoder`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--fail-on-gate`, `--skip-cloud`, `--skip-dvc`, `--data-dir`, `--source-data-dir`, `--target-data-dir`, `--transfer-dir`, `--config-dir`, `-o/--override` (repeatable), `--format` (`text|json`).

**`samav eval verify-transfer`:** `--source` (`"deap"`), `--target` (`"dens"`), `--modes` (`all|multimodal|eeg_only`, default `all`), `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--source-data-dir`, `--target-data-dir`, `--transfer-dir`, `--config-dir`, `-o/--override` (repeatable), `--format` (`text|json`).

| Exit Code | Meaning |
| :--- | :--- |
| `0` | Success: 4-gate integrity passed (`report.passed == True` / `result.passed == True`), or `--dry-run` completed cleanly. |
| `1` | Error or gate failure: `SamavError` (missing/corrupt/unaligned artifacts, lock timeout, `0`-EDA rejection), 4-gate integrity failure, or `--fail-on-gate` with `transfer_overall_passed == False` (or `gate1_overall_passed == False` on `eval run`). |
| `2` | CLI argument/option parse error (Typer/Click invalid flag or choice). |

### DVC Pipeline Stages Added (`dvc.yaml`, 11 Disjoint Stages)

All stages pass `--skip-cloud --skip-dvc` with disjoint `outs:` covered by `.gitignore`:
- **Track A:** `splits_dens`, `features_dens`, `baselines_dens`, `embed_dens_eeg_luna`, `embed_dens_eeg_reve`, `embed_dens_ppg_normwear2`, `normalize_dens`, `train_teacher_dens_multimodal`, `train_teacher_dens_eeg_only`, `eval_dens_native`.
- **Track B:** `eval_transfer_deap_to_dens` (outputs `data/eval/transfer/deap_to_dens`; depends on `configs/dataset/dens.yaml`, `configs/splits/dens.yaml` (auto-composed into `SamavConfig` by `_load_transfer_config()` for config/lock settings only — `data/splits/dens/` is never read), `configs/eval/{default,transfer}.yaml`, `src/samav/eval`, source DEAP `teacher/{multimodal,eeg_only}` + `normalized/{eeg/luna,ppg/normwear2}`, and target DENS `manifest.parquet` + `embeddings/{eeg/luna,ppg/normwear2}`).

### Complete Changed-Files List (`git diff --name-only b12c2d8..HEAD`)

- **Config, CI & Repo Hygiene:**
  - `configs/eval/transfer.yaml` — new transfer Hydra preset inheriting `/eval/default@_here_`
  - `dvc.yaml` — 11 new disjoint DENS native + transfer stages
  - `.github/workflows/ci.yml` — synthetic DENS baselines, teacher, `0`-EDA fail-fast, native eval, and `DEAP -> DENS` transfer smoke steps
  - `.gitignore` — unignores `tests/fixtures/teacher_torch_golden.safetensors`
  - `.guidelines/changes.md` — P1-S15 status tracking
- **Track A (Chest-ECG, `0`-EDA, Auto-Composition, Synthetic DENS):**
  - `src/samav/features/peripheral.py` — `CARDIAC_FEATURE_COLUMNS`, `nk.ecg_process` dispatch, optional `eda_window=None`
  - `src/samav/features/schemas.py` — defaulted `cardiac_source` & `eda_features_present` on `FeatureCacheMetadata`
  - `src/samav/features/cache.py` — `0`-EDA extraction & DEAP-preserving `feature_config_hash`
  - `src/samav/baselines/pipeline.py` — passes `cardiac_source` & `eda_features_present`
  - `src/samav/data/adapters/dens_synthetic.py` — emits `samav_synthetic_fdt_v2` with deterministic minority-subject quadrant discordance
  - `src/samav/data/adapters/dens.py` — adds backward-compatible reading of both `samav_synthetic_fdt_v1` and `v2`
  - `src/samav/config/loader.py` — shared `compose_dataset_split_overrides()`
  - `src/samav/cli/main.py`, `src/samav/cli/norm.py`, `src/samav/cli/teacher.py`, `src/samav/teacher/data_loader.py` — auto-compose `dataset`/`splits` + `0`-EDA `full_multimodal` `TeacherError` guard
- **Track B (Pure-NumPy Transfer Engine, Schemas, Verifier & CLI):**
  - `src/samav/config/schema.py` — `EvalModelName += "chance_baseline"`, `TransferMode`, `TransferModesChoice`, 11 `transfer_*` fields on `EvalConfig`
  - `src/samav/eval/schemas.py` — `Transfer*` & `Upstream*` Pydantic v2 schemas and filename/lock constants
  - `src/samav/eval/_io.py` — `config_dir` auto-`splits` composition in `build_eval_config_overrides()` and `validate_arrow_schema_strict()`
  - `src/samav/eval/verifier.py` — excludes `transfer_*` from `compute_eval_config_hash()`
  - `src/samav/eval/bootstrap.py` — internal `_run_paired_bootstrap_core()` + `paired_subject_bootstrap_with_candidate_ci()`
  - `src/samav/eval/concordance.py` — shared `compute_joint_concordance_ci_low()`
  - `src/samav/eval/_safetensors_infer.py` — pure-NumPy F32 `.safetensors` reader & `TeacherFusionNet` eval forward (`exact_erf` / `tanh_approx`)
  - `src/samav/eval/_transfer_io.py` — Arrow schemas, `compute_transfer_config_hash()`, symlink-safe loaders & writers
  - `src/samav/eval/_transfer_verifier.py` — bootstrap/concordance rollup, Option 1A sub-verdicts, 4-gate `evaluate_transfer_dir()`
  - `src/samav/eval/transfer.py` — fold-streaming transfer orchestrator, atomic staging/rollback, MLflow logging, public API
  - `src/samav/cli/eval.py` — `eval transfer` and `eval verify-transfer` subcommands
- **UI (Workbench Page 13 + Pages 4/10 `"dens"` Parity):**
  - `src/samav/ui/app.py` — registers Page 13 in landing info banner
  - `src/samav/ui/transfer_helpers.py` — `StatToken`-cached loaders & Plotly builders for Page 13
  - `src/samav/ui/pages/13_cross_dataset_validation.py` — Page 13 side-by-side Native DENS & Zero-Shot Transfer scorecard
  - `src/samav/ui/pages/04_classical_baselines.py` — adds `"dens"` dataset selector with auto-composition
  - `src/samav/ui/pages/10_gate1_evaluation.py` — adds `"dens"` dataset selector & `0`-EDA `candidate_mode` filter
  - `src/samav/ui/eval_helpers.py` — shared helper adjustment for Page 13 reuse
- **Tests & Fixtures:**
  - `tests/fixtures/teacher_torch_golden.safetensors` & `tests/fixtures/teacher_torch_golden_expected.json` — checked-in golden PyTorch parity fixture (`3,248` bytes)
  - `tests/test_cross_dataset_transfer.py` — ECG/`0`-EDA baselines, pure-NumPy parity & security, override/contract-drift, transfer, 4-gate tamper, MLflow, and CLI tests
  - `tests/test_ui_cross_dataset.py` — Page 13 helpers, `AppTest` states (missing/corrupt/populated/lock warning), Pages 4/10 `"dens"` parity
  - `tests/test_boundaries.py` — AST/subprocess isolation checks for split `eval/*.py` and `ui/transfer_helpers.py`
  - `tests/test_dens_adapter.py` — updated synthetic DENS compatibility coverage
- **Docs, Specs & SDLC Records:** `docs/Doc-P1-S15.md` (this guide), `.specs/current-feature.md`, `.specs/features/FS/FS-P1-S15.md`, `.specs/features/TS/TS-P1-S15.md`, `.sdlc/spec_review/P1-S15.md`, `.sdlc/design_review/P1-S15.md`, `.sdlc/build_review/P1-S15.md`, `.sdlc/test_results/P1-S15.md`, `.sdlc/state/P1-S15/state.json`, and `.sdlc/logs/P1-S15/*`.

### Verification Results

See the full offline test report and quality-gate log summary in [`.sdlc/test_results/P1-S15.md`](../.sdlc/test_results/P1-S15.md) (`20/20` passed; `ruff`, `mypy`, `pytest` `415 passed, 8 skipped`, `dvc dag`, and `dvc stage list` green).

---

## Limitations & Known Issues

- **No fine-tuning or domain adaptation on DENS:** Track B evaluates frozen DEAP weights and DEAP `fold_stats.parquet` scalers directly; target calibration, temperature scaling, and fine-tuning are out of scope.
- **No `full_multimodal` (`+ EDA`) on DENS:** DENS omits EDA channels; 3-modality training and transfer remain DEAP-only.
- **Finger PPG $\rightarrow$ Chest ECG domain shift:** Track B feeds chest electrical `ECG` embeddings (`NormWear2`) through weights and scalers trained on finger optical `BVP`/`PPG`. If `transfer_vs_eeg_only_passed` or `transfer_concordance_passed` evaluates `False` on real DENS, the sub-verdict is surfaced transparently without failing the default Option 1A CLI exit (`transfer_overall_passed` defaults to above-chance transfer only).
- **Upstream DENS `.fdt` truncation caveat:** Real DENS retains `27` of `34` rated subjects (`159` trials / `636` windows); this is stamped in `target_dataset_caveats` and surfaced on Page 13.
- **Deferred stories:** Subject-identity linear probe auditing on $L_T$ is deferred to **P1-S16**; automated Gate 1 pass/fail sign-off and `@champion` MLflow Model Registry promotion are deferred to **P1-S17**.
- **Unprivileged Windows symlinks:** Real OS symlink creation tests skip gracefully via `OSError` on unprivileged Windows hosts; mocked symlink-before-resolve guards still run on Windows.
- **Pre-existing pytest warning:** One pre-existing SQLAlchemy `SADeprecationWarning` remains in `tests/test_mlflow_client.py`.
