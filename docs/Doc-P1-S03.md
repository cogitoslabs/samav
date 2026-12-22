# P1-S03: DEAP Canonicalization & Label Mapping

## Plain-Language Overview

`P1-S03` turns raw DEAP physiological recordings into a clean, validated, and versioned dataset that downstream Phase 1 stories can load without duplicating signal data or leaking test labels. Each subject's 40 trials are stored once as a compressed `float32` NumPy archive (`signals/s01.npz`–`s32.npz`, keeping the 3-second pre-trial baseline intact alongside the 60-second stimulus trial), while sliding-window pointers, locked Self-Assessment Manikin (SAM) labels, non-destructive neutral-band masks, and evaluation-only peer concordance fields live in a compact `manifest.parquet` (`<= 2 MiB`).

To keep development unblocked without waiting for DEAP End-User License Agreement (EULA) credentials or AWS access, `P1-S03` ships a unified `samav` CLI (`samav data run deap`, `samav data verify deap`, `samav ui`), an isolated `--synthetic` generator mode, and the first interactive page of the **SAMAV Workbench** (`01_deap_inspector.py`).

### Glossary

| Term / Tool | Plain-Language Meaning |
| :--- | :--- |
| **DEAP** | Database for Emotion Analysis using Physiological Signals (`32` subjects `s01`–`s32`, `40` trials per subject, `8064` samples at `128 Hz` = `3 s` baseline + `60 s` stimulus). |
| **Canonical `.npz` Store** | Per-subject compressed NumPy archive (`signals/s01.npz`–`s32.npz`) containing shape `(40, 34, 8064)` `float32` arrays (`32` EEG + `1` EDA + `1` PPG) with zero window-overlap duplication. |
| **`manifest.parquet`** | PyArrow-validated Parquet index (`5,120` rows for `32` subjects × `40` trials × `4` windows at `30 s` window / `10 s` step) linking `window_id` to `(signal_path, start_sample, end_sample)` and SAM labels. |
| **SAM (Self-Assessment Manikin)** | Continuous `1.0–9.0` emotion ratings (`Valence`, `Arousal`, `Dominance`, `Liking`), binarized at `sam_cutoff: 5.0` (`>= 5.0` → `1`, `< 5.0` → `0`) into quadrants `HAHV`, `HALV`, `LAHV`, `LALV`. |
| **Neutral-Band Masks** | Non-destructive booleans (`is_neutral_valence`, `is_neutral_arousal`) marking ratings in `[4.5, 5.5]` without dropping rows from `manifest.parquet`. |
| **LOSO Concordance (`audit_*`)** | Evaluation-only leave-one-subject-out median peer Valence/Arousal across the other `N - 1` subjects per `stimulus_id`, prefixed with `audit_` and tagged `evaluation_only: true`, `subset_dependent: true` in `ManifestRow` so training loaders never filter folds on test-subject ratings. |
| **`DatasetAdapter` Protocol** | Minimal dataset-agnostic interface in `src/samav/data/base.py` (`onboard`, `load_subject`, `channel_metadata`) so `P1-S14` (`MAHNOB-HCI`) only adds one new adapter. |
| **`ObjectStoragePort`** | Cloud-agnostic S3 upload/head port in `src/samav/cloud/ports.py` implemented by `AwsObjectStorageAdapter` in `src/samav/cloud/aws_adapter.py` (the only module allowed to import `boto3`/`botocore`). |
| **SAMAV Workbench (`samav ui`)** | Multi-page Streamlit + Plotly inspection app (`src/samav/ui/app.py` and `src/samav/ui/pages/01_deap_inspector.py`) installed via optional dependency group `ui`. |

---

## Architecture & Implemented Components

### Package Layering & Boundary Enforcement (`tests/test_boundaries.py`)

`tests/test_boundaries.py` enforces strict import isolation across `src/`, `scripts/`, and `tests/`:

1. **Dataset Core Purity:** `src/samav/data/` (outside `pipeline.py` if needed) never imports `boto3`, `botocore`, `mlflow`, `streamlit`, or `plotly`; `samav.data.base`, `windowing`, `labels`, `concordance`, `verifier`, and `schemas` remain dataset-agnostic.
2. **Cloud & Tracking Isolation:** `boto3`/`botocore` are confined to `src/samav/cloud/aws_adapter.py`, and `mlflow` is confined to `src/samav/tracking/_mlflow_adapter.py`.
3. **UI Isolation:** `streamlit` and `plotly` are optional (`[dependency-groups].ui` in `pyproject.toml`) and imported only inside `src/samav/ui/`.
4. **Module Inventory:**
   - `configs/dataset/deap.yaml` & `src/samav/config/schema.py` — `DatasetConfig` (`name: deap`, `version: v1`, `sample_rate_hz: 128`, `expected_subjects: 32`, `window_sec: 30`, `step_sec: 10`, `sam_cutoff: 5.0`, `neutral_band_low: 4.5`, `neutral_band_high: 5.5`, `34` channel mappings).
   - `src/samav/data/schemas.py` — Strict Pydantic v2 contracts (`ChannelMetadata`, `TrialRating`, `SubjectRecord`, `ManifestRow`, `ProvenanceManifest`, `DatasetAuditReport`).
   - `src/samav/data/base.py` — `DatasetAdapter` protocol.
   - `src/samav/data/adapters/deap.py` — Restricted pickle unpickler (`load_deap_dat_file`), Zip Slip / Zip Bomb-guarded archive validator & extractor (`validate_deap_zip`, `extract_deap_zip`), HTTPS Basic Auth + allowlisted-redirect downloader (`download_deap_archive`), `resolve_s3_config_from_env_or_terraform()`, idempotent SSE-KMS S3 sync, `provenance.json` writer, and `DeapAdapter`.
   - `src/samav/data/adapters/deap_synthetic.py` — Deterministic synthetic DEAP `.dat` + `participant_ratings.csv` generator (`generate_synthetic_deap_raw`).
   - `src/samav/data/windowing.py`, `labels.py`, `concordance.py` — Dataset-agnostic integer-indexed window slicer, `float32`-consistent SAM binarizer/quadrant mapper, and LOSO median concordance calculator.
   - `src/samav/data/verifier.py` — PyArrow schema contract (`MANIFEST_ARROW_SCHEMA`), path-traversal guard, shape/NaN/Inf/flatline/stimulus-bijection/DVC verifier (`verify_dataset`), and `audit_report.json` I/O.
   - `src/samav/data/pipeline.py` — End-to-end streaming orchestrator (`run_deap_pipeline`) with cross-platform `.pipeline.lock` + stale-lock TTL recovery, source-type overwrite protection, staging-directory atomic swap, and MLflow audit logging.
   - `src/samav/cli/main.py` — Unified Typer + Rich CLI registered as `samav = "samav.cli.main:app"`.
   - `src/samav/ui/app.py` & `src/samav/ui/pages/01_deap_inspector.py` — Multi-page Streamlit + Plotly Workbench.
   - `dvc.yaml` — Reproducible `canonicalize_deap` stage (`uv run samav data run deap --raw-dir data/raw/deap --skip-cloud`).

### Security, Integrity & Idempotency Rules

- **Archive & Pickle Hardening:** `extract_deap_zip` rejects path traversal (`../`), symlinks, member counts above `max_zip_members` (`64`), member sizes above `max_zip_member_bytes` (`209,715,200` bytes), and total uncompressed size above `max_zip_total_bytes` (`4,294,967,296` bytes). `load_deap_dat_file` uses a restricted `pickle.Unpickler` allowing only `numpy` and `builtins` array/scalar primitives.
- **Download Hardening:** `download_deap_archive` requires `https://`, rejects embedded `user:pass@` URLs, enforces `allowed_download_hosts` (`www.eecs.qmul.ac.uk`, `eecs.qmul.ac.uk`) on both initial URL and HTTP redirects, sends `DEAP_USER` / `DEAP_PASS` via Basic Auth, and caps streamed bytes at `max_zip_total_bytes`.
- **Source-Type & Healthy-Output Guards:** `run_deap_pipeline` writes into a temporary staging directory and verifies outputs before swapping into the target `processed_dir`, preserving any existing healthy output if verification fails. Switching `source_type` (`local_zip` ↔ `auth_url` ↔ `synthetic`) requires `--allow-source-type-change` when `processed_dir` already exists.
- **Zero-Manual-Lookup S3 Resolution:** When `--skip-cloud` and `--synthetic` are not set, `resolve_s3_config_from_env_or_terraform()` resolves `(bucket, kms_key_arn, region)` in order: CLI flags (`--raw-bucket`, `--kms-key-arn`, `--region`) → environment variables (`SAMAV_RAW_S3_BUCKET`, `SAMAV_RAW_KMS_KEY_ARN`, `SAMAV_AWS_REGION`) → `terraform -chdir=infra/bootstrap output -json` (`shared_raw_bucket_name`, `bootstrap_kms_key_arn`, `aws_region`).

### Environment Variables & Concrete Default Paths

Default local paths relative to `SAMAV_DATA_DIR` (`./data`):
- Real raw directory: `data/raw/deap`
- Real processed directory: `data/processed/deap`
- Synthetic raw directory: `data/synthetic/raw/deap`
- Synthetic processed directory: `data/synthetic/processed/deap`

| Exact Variable Name | Default / Fallback | Scope (Local / Container / CI) | Notes |
| :--- | :--- | :--- | :--- |
| `DEAP_USER` | Empty in `.env.example` | Local CLI (`samav data run deap --source-url ...`) | Required only when downloading DEAP via HTTPS `--source-url`. |
| `DEAP_PASS` | Empty in `.env.example` | Local CLI (`samav data run deap --source-url ...`) | Required only when downloading DEAP via HTTPS `--source-url`. |
| `SAMAV_RAW_S3_BUCKET` | Empty in `.env.example` (auto-resolved from `infra/bootstrap` Terraform output `shared_raw_bucket_name`) | Local CLI (`samav data run deap` without `--skip-cloud`/`--synthetic`) | Optional override for raw S3 bucket name (`--raw-bucket` takes precedence). |
| `SAMAV_RAW_KMS_KEY_ARN` | Empty in `.env.example` (auto-resolved from `infra/bootstrap` Terraform output `bootstrap_kms_key_arn`) | Local CLI (`samav data run deap` without `--skip-cloud`/`--synthetic`) | Optional override for SSE-KMS key ARN (`--kms-key-arn` takes precedence). |
| `SAMAV_AWS_REGION` | `us-east-1` in `.env.example` (or `infra/bootstrap` Terraform output `aws_region`) | Local CLI (`samav data run deap` without `--skip-cloud`/`--synthetic`) | Optional override for AWS region (`--region` takes precedence). |
| `SAMAV_UI_HOST` | `127.0.0.1` | Local Streamlit process (`samav ui` → `01_deap_inspector.py`) | Set by `samav ui --host ...`; non-loopback hosts disable the local `.zip` path input in the UI. |
| `SAMAV_DATA_DIR` | `./data` | Local CLI, UI & `quality-and-tests` CI (`configs/paths/local.yaml`) | Base directory for `raw/deap`, `processed/deap`, and `synthetic/...`. |
| `SAMAV_SEED` | `42` | Local CLI, UI & `quality-and-tests` CI (`configs/config.yaml`) | Deterministic seed for `--synthetic` generation. |

### CLI Exit Codes & SAMAV Workbench UI Contract

- **`samav data run deap`** / **`samav data verify deap`**:
  - Exit `0`: Pipeline/verification passed (or `--dry-run` succeeded).
  - Exit `1`: Validation/ingestion/verification failure (`SamavError`), mutually exclusive flags (`--source` + `--source-url`, or `--synthetic` + `--source`/`--source-url`), or `audit_report.passed == False`.
- **`samav ui`**:
  - Exit `0`: Streamlit exited cleanly.
  - Exit `1`: `streamlit` is not installed (`ERROR: UI dependencies not installed. Run: uv sync --group ui`), or Streamlit exited non-zero.
- **SAMAV Workbench (`src/samav/ui/app.py` & `src/samav/ui/pages/01_deap_inspector.py`)**:
  - Home page title: `"SAMAV Workbench"` (`st.set_page_config(page_title="SAMAV Workbench", ...)`), info prompt: `Select **01 DEAP Inspector** from the sidebar to inspect canonical DEAP data.`
  - Inspector page title: `"DEAP Canonicalization & Label Inspector"` (`page_title="DEAP Inspector — SAMAV Workbench"`).
  - Sidebar `"Pipeline Controls"`:
    - `"Dataset Scope"` radio: `("Synthetic DEAP", "Real DEAP")`, default `"Synthetic DEAP"`.
    - `"Synthetic Subjects"` slider: `2`–`32`, default `4` (disabled when `"Real DEAP"` is selected).
    - `"Local DEAP .zip path (workspace-confined)"` text input (shown only on loopback `SAMAV_UI_HOST` when `"Real DEAP"` is selected; default `""`, placeholder `"data/raw/deap/data_preprocessed_python.zip"`). Non-loopback hosts display `"Local path input disabled on non-loopback host."`.
    - `"Skip Cloud (S3 / MLflow)"` checkbox: default `True` when `"Synthetic DEAP"` is selected, `False` when `"Real DEAP"` is selected.
    - `"Run Canonicalization"` primary button.
  - Tabs:
    - `"Label & Concordance Audit"`: checkbox `"Preview excluding neutral-band rows (non-destructive)"` (default `False`), scatter plot `"SAM Valence-Arousal Distribution (locked 5.0 cutoff, shaded [4.5, 5.5] band)"`, bar chart `"4-Quadrant Class Balance"`, and subheader `"Concordant vs. Discordant Breakdown by stimulus_id (evaluation-only)"`.
    - `"Waveform Sanity Inspector"`: `"Subject"`, `"Stimulus ID"`, and `"Window Index"` selectboxes plotting `("Fp1", "Fp2", "Cz", "PPG", "EDA")` with the `3 s` baseline (`[-3, 0)` s) and selected `30 s` window.

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Parameter | Purpose | Why It Cannot Be Auto-Set | Where to Set / Update It |
| :--- | :--- | :--- | :--- |
| **DEAP EULA Raw Archive (`data_preprocessed_python.zip`) or `DEAP_USER` / `DEAP_PASS`** | Provides licensed raw DEAP `.dat` files and `participant_ratings.csv` for real dataset canonicalization. | DEAP requires an approved Queen Mary EULA and personal credentials; not needed for `--synthetic` mode. | Local `.zip` passed to `--source`, or `DEAP_USER` / `DEAP_PASS` exported in the active shell for `--source-url`. |
| **AWS Credentials & `infra/bootstrap` Stack (Real Cloud Sync Only)** | Allows `samav data run deap` (without `--skip-cloud`) to upload raw DEAP files to `samav-raw-shared-*` with SSE-KMS and log to MLflow. | Account IAM credentials and bootstrap S3/KMS provisioning are external to `P1-S03` (see `docs/Doc-P1-S02.md`). | Local AWS CLI/env credentials; `infra/bootstrap` Terraform state (or override via `SAMAV_RAW_S3_BUCKET`, `SAMAV_RAW_KMS_KEY_ARN`, `SAMAV_AWS_REGION`). |
| **Active MLflow Tracking Server (`SAMAV_MLFLOW_TRACKING_URI`)** | Logs the `samav data run deap` audit run to experiment `samav-phase1` when running **without** `--skip-cloud`. | Requires an active server listening at `http://127.0.0.1:5000` (default) or `SAMAV_MLFLOW_TRACKING_URI`; otherwise the run fails with `Connection refused` (`WinError 10061`). | Open the SSM tunnel to EC2 MLflow (`docs/Doc-P1-S02.md`), run a local `mlflow server` on port `5000`, set `SAMAV_MLFLOW_TRACKING_URI`, or pass `--skip-cloud`. |
| **Optional `[ui]` Dependency Group** | Installs `streamlit` and `plotly` for `samav ui`. | Kept optional so headless training/CI environments remain lightweight. | Local environment via `uv sync --frozen --group ui` (or `--all-groups`). |

### Option 1: Offline Synthetic Smoke Check (Zero Credentials, Zero External Data)

1. **Sync dependencies** (add `--group ui` for the Workbench and `--group mlops` for DVC):
   ```bash
   uv sync --frozen --group ui --group mlops
   ```
2. **Run the quality gate:**
   - **Linux / macOS (`bash`/`zsh`):**
     ```bash
     uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest
     ```
   - **Windows (PowerShell 5.1):**
     ```powershell
     uv run ruff format --check .; uv run ruff check .; uv run mypy; uv run pytest
     ```
3. **Generate & canonicalize synthetic DEAP data** (isolated under `data/synthetic/`):
   ```bash
   uv run samav data run deap --synthetic --subjects 4 --skip-cloud
   ```
4. **Verify the synthetic processed dataset:**
   ```bash
   uv run samav data verify deap --synthetic --format json
   ```
5. **(Optional) Launch the SAMAV Workbench** on `http://127.0.0.1:8501`:
   ```bash
   uv run samav ui
   ```

### Option 2: Real DEAP — Offline Local `.zip` (No AWS or MLflow Server Required)

1. **Run canonicalization** from your local `data_preprocessed_python.zip` (unpacks to `data/raw/deap/`, writes canonical `signals/*.npz` and `manifest.parquet` to `data/processed/deap/`, skips S3 & MLflow):
   ```bash
   uv run samav data run deap --source data/raw/deap/data_preprocessed_python.zip --skip-cloud
   ```
2. **Verify the full 32-subject processed dataset:**
   ```bash
   uv run samav data verify deap --strict-full
   ```
3. **(Optional) Inspect in the SAMAV Workbench:**
   ```bash
   uv run samav ui
   ```

### Option 3: Real DEAP — End-to-End Cloud Workflow (Control Plane + Tunnel + S3 + MLflow + DVC)

Use this workflow when syncing raw DEAP data to S3 (`SSE-KMS`), logging the canonicalization audit run to MLflow (`samav-phase1`), and pushing DVC-tracked processed outputs:

1. **One-time infra & DVC setup** (skip if already provisioned per `docs/Doc-P1-S02.md`):
   ```bash
   uv run python scripts/control_plane.py bootstrap --region us-east-1
   uv run python scripts/control_plane.py apply --env dev
   uv run python scripts/control_plane.py sync-dvc --env dev
   uv run python scripts/control_plane.py deploy-stack --env dev
   ```
2. **Start the `dev` control plane EC2 instance** (if stopped) and confirm it is running:
   ```bash
   uv run python scripts/control_plane.py start --env dev
   uv run python scripts/control_plane.py status --env dev
   ```
3. **Terminal 1 — Open the encrypted SSM tunnel to MLflow** (binds `127.0.0.1:5000`; keep running in the foreground):
   ```bash
   uv run python scripts/control_plane.py tunnel --env dev
   ```
4. **Terminal 2 — Preview and run DEAP onboarding + S3 raw sync + MLflow audit logging** (automatically resolves `shared_raw_bucket_name`, `bootstrap_kms_key_arn`, and `aws_region` from `infra/bootstrap` Terraform outputs; uploads **raw** `.dat`/CSV/`provenance.json` files to `deap/raw/v1/` with SSE-KMS and writes **processed** outputs locally to `data/processed/deap/`):
   - **From a local `.zip`:**
     ```bash
     uv run samav data run deap --source data/raw/deap/data_preprocessed_python.zip --dry-run
     uv run samav data run deap --source data/raw/deap/data_preprocessed_python.zip
     ```
   - **Or from a credentialed HTTPS mirror (`--source-url`):**
     - **Linux / macOS (`bash`/`zsh`):**
       ```bash
       export DEAP_USER="your-deap-username"
       export DEAP_PASS="your-deap-password"
       uv run samav data run deap --source-url https://your-mirror/data_preprocessed_python.zip
       ```
     - **Windows (PowerShell 5.1):**
       ```powershell
       $env:DEAP_USER = "your-deap-username"
       $env:DEAP_PASS = "your-deap-password"
       uv run samav data run deap --source-url https://your-mirror/data_preprocessed_python.zip
       ```
5. **Terminal 2 — Verify the processed dataset locally** (standalone `verify` reports `S3 Raw Sync: skipped` because it only inspects `data/processed/deap/`, and `DVC Status: modified` until `dvc commit` is run in Step 6):
   ```bash
   uv run samav data verify deap --strict-full
   ```
6. **Terminal 2 — Commit DVC state and push processed outputs (`data/processed/deap`) to the `dev` S3 DVC remote** (`samav data run deap` ran outside `dvc repro`, so `dvc commit` is required to sync `dvc.lock` and `.dvc/cache` without re-running the pipeline):
   ```bash
   uv run --frozen --group mlops dvc commit
   uv run --frozen --group mlops dvc status
   uv run --frozen --group mlops dvc push
   ```
7. **Stop the `dev` control plane EC2 instance when finished** (prevents overnight idle charges):
   ```bash
   uv run python scripts/control_plane.py stop --env dev
   ```

### Option 4: Reproducible DVC Pipeline (`dvc.yaml`)

Once `data/raw/deap/` is populated, validate or reproduce the `canonicalize_deap` stage (`uv run samav data run deap --raw-dir data/raw/deap --skip-cloud`):

```bash
uv run --frozen --group mlops dvc dag
uv run --frozen --group mlops dvc stage list
uv run --frozen --group mlops dvc status
uv run --frozen --group mlops dvc repro
```

---

## Verification Results

Recorded from `.sdlc/test_results/P1-S03.md`:

- **`uv run ruff check . && uv run mypy && uv run pytest`**: **PASS** (exit code `0`):
  - `uv run ruff check .`: `All checks passed!`
  - `uv run mypy`: `Success: no issues found in 47 source files` (`strict = true`, `pydantic.mypy`)
  - `uv run pytest`: **139 passed, 0 failed, 1 warning** (100% offline; S3 SSE-KMS sync verified via `moto.mock_aws()`, HTTPS Basic Auth + redirect allowlisting via fake `OpenerDirector` / `_AllowlistedRedirectHandler`, Terraform resolution via monkeypatched `subprocess.run`, MLflow audit logging via `_FakeTrackingBackend`, and `01_deap_inspector.py` rendering via `streamlit.testing.v1.AppTest`).

---

## Files Added / Changed in `P1-S03`

Verified against `git diff --name-only` (excluding `.sdlc/` governance logs/state):

- **Config, DVC, Packaging & CI:** `.env.example`, `.gitignore`, `.github/workflows/ci.yml`, `configs/config.yaml`, `configs/dataset/deap.yaml`, `dvc.yaml`, `pyproject.toml`, `uv.lock`
- **Core Errors, Config & Cloud/Tracking Adapters:** `src/samav/errors.py`, `src/samav/config/schema.py`, `src/samav/cloud/__init__.py`, `src/samav/cloud/ports.py`, `src/samav/cloud/aws_adapter.py`, `src/samav/tracking/mlflow_client.py`
- **Data Canonicalization & Verifier (`src/samav/data/`):**
  - `src/samav/data/__init__.py`, `base.py`, `schemas.py`, `windowing.py`, `labels.py`, `concordance.py`, `verifier.py`, `pipeline.py`
  - `src/samav/data/adapters/__init__.py`, `deap.py`, `deap_synthetic.py`
- **CLI & UI:** `src/samav/cli/__init__.py`, `src/samav/cli/main.py`, `src/samav/ui/__init__.py`, `src/samav/ui/app.py`, `src/samav/ui/pages/01_deap_inspector.py`
- **Tests (`tests/`):** `tests/test_boundaries.py`, `tests/test_config_schema.py`, `tests/test_deap_ingest.py`, `tests/test_deap_canonical.py`, `tests/test_cli_verify.py`, `tests/test_ui_inspector.py`, `tests/test_repo_hygiene.py`
- **Specs, Docs & Change Log:** `docs/Doc-P1-S03.md` (created in this step), `.specs/current-feature.md`, `.specs/features/FS/FS-P1-S03.md`, `.specs/features/TS/TS-P1-S03.md`, `.guidelines/changes.md`

---

## Limitations & Known Issues

1. **Real DEAP Archive Not Bundled:** The licensed `data_preprocessed_python.zip` (~`2.8 GB`) is governed by the Queen Mary DEAP EULA and is not committed or fetched in CI; offline CI and developer smoke checks exercise `--synthetic` mode (`4` subjects, `640` windows) and `moto.mock_aws()` S3 tests.
2. **Optional UI Group Required for `samav ui`:** Running `samav ui` requires `uv sync --frozen --group ui`; without it, `samav ui` exits with code `1` and prints `ERROR: UI dependencies not installed. Run: uv sync --group ui`.
3. **Loopback Restriction on UI Local `.zip` Input:** When `SAMAV_UI_HOST` is not in `{"127.0.0.1", "localhost", "::1"}`, the `"Local DEAP .zip path (workspace-confined)"` text input is disabled (`"Local path input disabled on non-loopback host."`), and any local `.zip` path must resolve inside `cfg.paths.root_dir` or `cfg.paths.data_dir`.
4. **Deferred Phase 1 Scope:** Leak-free split generation and `assert_no_leakage` gates (`P1-S04`), signal filtering/feature extraction/fold-local normalization (`P1-S06`, `P1-S10`), foundation model embedding caches (`P1-S08`, `P1-S09`, `P1-S13`), and the `MAHNOB-HCI` adapter (`P1-S14`) are intentionally deferred to subsequent stories.
