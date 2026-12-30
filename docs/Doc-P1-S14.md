# P1-S14 — DENS (`ds003751`) Onboarding, Canonicalization & Alignment

## Overview & Glossary

**P1-S14** (Release **R1.3**) onboards and canonicalizes **DENS** (*Dataset on Emotion with Naturalistic Stimuli*, OpenNeuro `ds003751`, pinned snapshot `v1.0.6`) as SAMAV's second Phase 1 emotion dataset under the **P1-S03** `DatasetAdapter` contract. It replaces the EULA-blocked MAHNOB-HCI portal so cross-dataset Teacher generalization (**P1-S15**) can be evaluated without rewriting downstream split, embedding, or normalization pipelines.

What it delivers:
- **Automated Step 0 onboarding (`DensAdapter.onboard`):** Accepts a local BIDS folder (`--source`), an allowlisted stdlib HTTPS OpenNeuro fetch (`--fetch-openneuro`), or a pure-NumPy synthetic fixture (`--synthetic`), enforcing symlink/traversal/byte-cap guards, recording full provenance in `provenance.json`, and syncing raw files idempotently to encrypted S3 (`SSE-KMS`) with automatic bucket/KMS/region resolution.
- **Exact DEAP spatial & temporal alignment:** Reconstructs non-zero `Cz` from online vertex reference `E129` (`VREF`) via whole-recording Common-Average Re-Referencing (CAR) across `E1`–`E129`, applies continuous-recording `0.5 Hz` Butterworth SOS high-pass conditioning in microvolts (`uV`), resamples `250 -> 128 Hz`, maps 32 EGI-129 electrodes into DEAP's exact `0..31` 10–20 EEG order, places chest `ECG` at index `32` (`modality: "ppg"`, `0` EDA channels), and slices non-overlapping `3 s` (`384`-sample) resting baselines from the `80 s` `base..bend` block.
- **Variable-trial retention & zero-rewrite downstream reuse:** Retains the `27` recoverable rated subjects (`1–11` trials/subject, `159` complete `60 s` trials / `636` windows across `19` stimuli with `min_subjects_per_stimulus: 2`) after trimming OpenNeuro `ds003751@1.0.6` truncated `.fdt` prefixes and dropping `sub-mit076` rare stimulus `28` + `sub-mit123` flatlined ECG trials `1` & `5` via `scripts/recover_dens_truncated.py`, excludes `13` unrated/unrecoverable subjects (`6` lacking `beh/` + `7` with `< 2.5%` signal and no baseline), and ships `configs/splits/dens.yaml` (`loso_folds: 5`, `lso_folds: 5`, `bi_disjoint_folds: 4`), auto-composed by `samav splits`.
- **Offline CPU CI & fail-fast 0-EDA guard:** Pure-NumPy + stdlib `dens_synthetic.py` runs `data run/verify dens --synthetic` and downstream `splits -> embed {eeg,ppg} -> norm` smokes with zero `mne` or `scipy` imports, while `samav embed eda dens` fails fast because DENS omits `"eda"`.
- **Workbench UI & DVC lineage:** Adds **Page 12 (`12_dens_inspector.py`)** with DEAP parity cards, label/concordance plots, and `Fp1`/`Fp2`/`Cz`/`ECG` waveforms, plus the disjoint `canonicalize_dens` stage in `dvc.yaml`.

### Glossary

| Term | Plain-Language Meaning |
| :--- | :--- |
| **BIDS** | Brain Imaging Data Structure — standardized directory layout and sidecar metadata format used by OpenNeuro. |
| **CAR** | Common-Average Reference — subtracts the instantaneous mean of `E1`–`E129` from each EEG channel, recovering non-zero `Cz` on online reference `E129` (`VREF`). |
| **DENS (`ds003751`)** | Open naturalistic emotion dataset (`v1.0.6`, `CC0-1.0_ODbL-1.0`): 40 upstream BIDS folders; recovered local cohort retains `27` valid rated subjects (`159` trials / `636` windows across `19` stimuli), 129-ch EGI EEG + 1-ch chest ECG + 2 unused EMG @ `250 Hz`. |
| **EGI-129 / `VREF`** | HydroCel 128-channel EEG net (`E1`–`E128`) plus online vertex reference `E129` (`VREF`/`Cz`), stored as identically `0.0` in raw `.fdt` files before CAR. |
| **Cardiac (`"ppg"`) slot** | SAMAV's canonical cardiac modality label. DENS stores chest `ECG` at channel index `32` with `modality: "ppg"` and records `cardiac_source: "chest_ecg"` in `provenance.json`. |
| **`stimulus_id` stem map** | Maps canonical DENS stimulus stems (`events.tsv` `label.rsplit("_", 1)[0]` matched to `beh.tsv` `stimuliName.rsplit(".", 1)[0]`) to integer IDs `1..M` in `provenance.json`. |
| **LOSO concordance** | Leave-One-Subject-Out peer agreement columns (`audit_*`) stored in `manifest.parquet` for evaluation only (never model inputs). |
| **Zero-Manual-Lookup** | CLI automatically resolves `(bucket, kms_key_arn, region)` from CLI flags → `SAMAV_RAW_S3_BUCKET`, `SAMAV_RAW_KMS_KEY_ARN`, `SAMAV_AWS_REGION` env vars → `terraform -chdir=infra/bootstrap output -json`. |

### Input Mode Comparison

| Mode | Flag | Dependencies | Network / AWS | Typical Use |
| :--- | :--- | :--- | :--- | :--- |
| **Synthetic** | `--synthetic [--subjects N]` | Core CPU only (pure NumPy + stdlib; zero `mne`/`scipy`) | None (never uploads to S3 or logs to MLflow) | CI, offline development, UI previews (`4..27` subjects, default `4`) |
| **Local BIDS** | `--source <path>` *(or default when no flag given)* | `--group biosignal` (`mne`, `scipy`) for real `.set`/`.fdt` | Optional S3/MLflow (bypass with `--skip-cloud`) | Pre-downloaded `ds003751` folder (defaults to `data/raw/dens/` if omitted) or DVC `canonicalize_dens` |
| **OpenNeuro HTTPS** | `--fetch-openneuro` | `--group biosignal` (`mne`, `scipy`) for real `.set`/`.fdt` | Public HTTPS (`openneuro.org`, `s3.amazonaws.com`) + optional S3/MLflow | Automated snapshot download of `ds003751@1.0.6` |

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **AWS credentials / SSO session** | User-specific IAM identity; only needed when syncing raw DENS files to S3 or logging to remote MLflow. | Authenticate via `aws sso login` (or IAM env vars) before omitting `--skip-cloud`. Use `--skip-cloud` (or `SAMAV_SKIP_CLOUD=1`) for offline runs. |
| **Local DENS BIDS path** (`--source`) | Optional operator choice when bypassing `--fetch-openneuro` with a pre-downloaded `ds003751` directory. | Pass `--source <local_bids_dir>` to `samav data run dens` (or enter a workspace-confined path in Page 12 on loopback). |
| **Bootstrap S3/KMS overrides** *(only if `terraform` is not on `PATH`)* | Normally auto-resolved from `terraform -chdir=infra/bootstrap output -json`; manual values are only required on machines without Terraform state access. | Pass `--raw-bucket`, `--kms-key-arn`, `--region` or set `SAMAV_RAW_S3_BUCKET`, `SAMAV_RAW_KMS_KEY_ARN`, `SAMAV_AWS_REGION`. |
| **Offline policy** (`SAMAV_SKIP_CLOUD`) | Opt-in operator preference to disable S3 sync and MLflow logging without passing `--skip-cloud` per command. | Export `SAMAV_SKIP_CLOUD=1` in your shell, or pass `--skip-cloud`. |

### OS & Shell Prerequisites

- **Python:** `>= 3.12, < 3.13` managed by `uv >= 0.11.25`.
- **Single-command locked sync** (always combine all needed `--group`/`--extra` flags in **one** command so exact `uv sync --frozen` does not uninstall previously synced optional groups):
  - **Synthetic / CI / UI / MLOps only (no real `.set`/`.fdt` reading):**

    ```powershell
    # PowerShell 5.1 (Windows)
    uv sync --frozen --group dev --group ui --group mlops
    ```

    ```bash
    # bash (Linux / macOS / WSL2)
    uv sync --frozen --group dev --group ui --group mlops
    ```

  - **Real DENS `.set`/`.fdt` ingestion + UI + MLOps (`biosignal` adds `mne`, `neurokit2`, `pyriemann`, `lightgbm`, and transitive `scipy`):**

    ```powershell
    # PowerShell 5.1 (Windows)
    uv sync --frozen --group dev --group ui --group mlops --group biosignal
    ```

    ```bash
    # bash (Linux / macOS / WSL2)
    uv sync --frozen --group dev --group ui --group mlops --group biosignal
    ```

- **Do not share `.venv/` or `.terraform/` across Windows and WSL2/Linux** — maintain separate virtual environments per OS.
- **PowerShell 5.1 note:** Do not use `&&` or `||`; separate commands with `;` and check `$LASTEXITCODE`.
- **Windows symlink note:** `test_datfile_traversal_and_symlink_rejected` skips its symlink sub-check on unprivileged Windows hosts; all traversal and separator checks run everywhere.

### Workflow 1: Synthetic Offline Smoke & Downstream Verification (Zero Cost)

Lead with `--dry-run` to confirm planned counts and paths without writing canonical artifacts. The measured `< 5 s` warm CPU target applies specifically to `samav data run dens --synthetic --subjects 4 --skip-cloud --skip-dvc` (`4.60–4.77 s` warm; `5.43 s` cold) and `verify` (`2.23–2.32 s` warm), not to the full chained downstream smoke sequence below.

```powershell
# PowerShell 5.1
uv run samav data run dens --synthetic --subjects 4 --dry-run --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav data run dens --synthetic --subjects 4 --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav data verify dens --synthetic --skip-dvc --format json
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Downstream zero-rewrite smoke (configs/splits/dens.yaml auto-composed: bi_disjoint_folds=4)
uv run samav splits generate dens --synthetic --k-folds 4 --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav splits verify dens --synthetic --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed eeg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed ppg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed verify dens --modality eeg --encoder mock --synthetic --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed verify dens --modality ppg --encoder mock --synthetic --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav norm run dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav norm verify dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav data run dens --synthetic --subjects 4 --dry-run --skip-cloud --skip-dvc && \
uv run samav data run dens --synthetic --subjects 4 --skip-cloud --skip-dvc && \
uv run samav data verify dens --synthetic --skip-dvc --format json && \
uv run samav splits generate dens --synthetic --k-folds 4 --skip-cloud --skip-dvc && \
uv run samav splits verify dens --synthetic --skip-dvc && \
uv run samav embed eeg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav embed ppg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav embed verify dens --modality eeg --encoder mock --synthetic --skip-dvc && \
uv run samav embed verify dens --modality ppg --encoder mock --synthetic --skip-dvc && \
uv run samav norm run dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc && \
uv run samav norm verify dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-dvc
```

To confirm the fail-fast 0-EDA guard (expected exit code `1`):

```powershell
# PowerShell 5.1
uv run samav embed eda dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
Write-Host "Exit code: $LASTEXITCODE (expected 1)"
```

```bash
# bash (Linux / macOS / WSL2)
if uv run samav embed eda dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc; then
  echo "ERROR: expected non-zero exit" && exit 1
fi
```

### Workflow 2: Real DENS Onboarding via OpenNeuro (`ds003751@1.0.6`)

Requires `--group biosignal`. Dry-run validates the OpenNeuro HTTPS URL and resolves S3/KMS config without downloading or writing outputs. Note that full real download/ingestion (~4.3 GB raw) runs silently between subject writes.

```powershell
# PowerShell 5.1
uv run samav data run dens --fetch-openneuro --dry-run
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav data run dens --fetch-openneuro
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav data verify dens --strict-full --format json
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav data run dens --fetch-openneuro --dry-run && \
uv run samav data run dens --fetch-openneuro && \
uv run samav data verify dens --strict-full --format json
```

Add `--skip-cloud --skip-dvc` for local-only canonicalization without S3 upload or MLflow logging. Existing local files whose size (and recorded SHA-256) already match are skipped on re-run; remote S3 objects with matching SHA-256 metadata are also skipped.

### Workflow 3: Real DENS Canonicalization from the Local BIDS Directory (`data/raw/dens`)

For a fresh OpenNeuro `ds003751` (`v1.0.6`) download, OpenNeuro serves truncated `.fdt` files for 31/40 subjects. Run the recovery CLI once on `data/raw/dens` before canonicalizing (and remove the 7 unrecoverable subject folders listed in the JSON report if keeping only valid raw folders):

```powershell
# PowerShell 5.1 (dry-run first, then apply)
uv run python scripts/recover_dens_truncated.py --raw-dir data\raw\dens --drop-trial sub-mit123:1 --drop-trial sub-mit123:5 --dry-run
uv run python scripts/recover_dens_truncated.py --raw-dir data\raw\dens --drop-trial sub-mit123:1 --drop-trial sub-mit123:5
```

Then canonicalize and verify (pass `--source <other_dir>` only if reading from a separate BIDS directory outside `data/raw/dens`; `--source` is not mutated and `provenance.json` is written under `data/raw/dens/`):

```powershell
# PowerShell 5.1
uv run samav data run dens --source data\raw\dens --dry-run --skip-cloud --skip-dvc
uv run samav data run dens --source data\raw\dens --skip-cloud --skip-dvc
uv run samav data verify dens --strict-full --skip-dvc --format text
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav data run dens --source data/raw/dens --dry-run --skip-cloud --skip-dvc && \
uv run samav data run dens --source data/raw/dens --skip-cloud --skip-dvc && \
uv run samav data verify dens --strict-full --skip-dvc --format text
```

### Workflow 4: Real DENS Splits (Auto-Composed `splits=dens`)

Because `configs/splits/dens.yaml` exists (`loso_folds: 5`, `lso_folds: 5`, `bi_disjoint_folds: 4`), omit `--k-folds` to use the locked DENS fold geometry:

```powershell
# PowerShell 5.1
uv run samav splits generate dens --dry-run --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav splits generate dens --skip-cloud --skip-dvc
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav splits verify dens --skip-dvc --format json
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav splits generate dens --dry-run --skip-cloud --skip-dvc && \
uv run samav splits generate dens --skip-cloud --skip-dvc && \
uv run samav splits verify dens --skip-dvc --format json
```

### SAMAV Workbench UI — Page 12 (`12_dens_inspector.py`)

Requires `--group ui`. Launch the Workbench from a shell (runs in the foreground until Ctrl+C):

```powershell
# PowerShell 5.1
uv run samav ui --host 127.0.0.1 --port 8501
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav ui --host 127.0.0.1 --port 8501
```

Select **12 DENS Inspector** in the sidebar.

- **OS / host limits:** The **Local DENS BIDS dir (workspace-confined)** input is enabled **only** when `SAMAV_UI_HOST` is loopback (`127.0.0.1`, `localhost`, or `::1`) and rejects symlinks or paths outside the repo root / `data_dir`. On non-loopback hosts, when `Real DENS` scope is selected, the page displays `"Local path input disabled on non-loopback host."`
- **Sidebar controls & post-switch defaults (`dens_*` keys):**
  - **Dataset Scope** (`dens_scope`): `Synthetic DENS` / `Real DENS`. Switching scope clears `dens_last_error` and `dens_last_banner`, and sets `dens_skip_cloud` to `True` for `Synthetic DENS` or `False` for `Real DENS` (preserving `dens_exclude_neutral`).
  - **Synthetic Subjects** (`dens_synth_subjects`): Slider `4..27` (default `4`), disabled on `Real DENS`.
  - **Local DENS BIDS dir** (`dens_local_bids_dir`): Optional workspace-confined directory path (loopback + `Real DENS` only). Leaving it blank under `Real DENS` defaults to `source_type="local_bids"` reading `data/raw/dens/` (does not fetch from OpenNeuro).
  - **Skip Cloud (S3 / MLflow)** (`dens_skip_cloud`): Defaults to `True` on `Synthetic DENS`, `False` on `Real DENS`.
  - **Run DENS Canonicalization** (`dens_run_btn`): Runs `run_dens_pipeline(...)` synchronously inside `st.status(...)` and clears `st.cache_data` on completion.
- **Artifact states:** Missing `audit_report.json` shows `st.info` with the synthetic CLI command. Corrupt, oversized, or symlinked `audit_report.json` or `provenance.json` shows `st.error` without a `PASSED` banner.
- **KPIs & parity cards:**
  - Row 1: `Subjects` (`actual/expected (excl: N)`), `Windows`, `NaN/Inf | Flatlines`, `Dropped Trials`, `DVC / S3` (live `check_dvc_status`).
  - Row 2: `Schema Parity vs DEAP` (`PASS`/`FAIL`), `Modality Profile` (`32 EEG + 1 ECG [ppg], 0 EDA`), `Stimulus Density` (`<N> stim | min <M> subj/stim`), `Trials / Subject` (`min..max`).
- **Tabs & charts:**
  - **Label & Concordance Audit:** Non-destructive `Preview excluding neutral-band rows (non-destructive)` checkbox (`dens_exclude_neutral`), Valence–Arousal scatter (`5.0` cutoffs, `[4.5, 5.5]` shaded neutral band), 4-quadrant bar chart, and Concordant vs. Discordant table by `stimulus_id` (showing canonical `stimulus_stem` from `provenance.json` when present).
  - **Waveform Sanity Inspector:** `Subject` (`dens_subject_id`), `Stimulus ID` (`dens_stimulus_id`), and `Window Index` (`dens_window_idx`) selectors plotting `-3..0 s` resting baseline vs. `30 s` stimulus window (`Fp1`, `Fp2`, `Cz`, `ECG`).
- **CLI-only flags (not exposed on Page 12):** `--fetch-openneuro`, `--dry-run`, `--skip-dvc`, `--allow-source-type-change`, `--allow-invalid-windows`, `--strict-full`, `--raw-dir`, `--processed-dir`, `--data-dir`, `--config-dir`, `-o/--override`, `--raw-bucket`, `--kms-key-arn`, `--region`, `--format text|json` (default `text`).

---

## Common Operations & Troubleshooting

### Day-2 Commands

| Task | Command |
| :--- | :--- |
| Run DVC canonicalization stage (after placing `data/raw/dens/`) | `uv run dvc repro canonicalize_dens` |
| Inspect DVC DAG / stage list | `uv run dvc dag` ; `uv run dvc stage list` |
| Verify real DENS outputs strictly (rejects synthetic) | `uv run samav data verify dens --strict-full --format json` |
| Re-run after switching between synthetic & real in same `--processed-dir` | Add `--allow-source-type-change` |
| Override Hydra dataset/splits parameters | Add repeatable `-o key=value` (e.g., `-o dataset.highpass_hz=1.0`) |
| Run DENS test suite & boundary probes | `uv run pytest tests/test_dens_ingest.py tests/test_dens_adapter.py tests/test_ui_dens_inspector.py tests/test_boundaries.py` |

> **Quiet blocking steps:** Real `samav data run dens --fetch-openneuro` streams up to ~4.3 GB over HTTPS and loads/filters the 27 retained subjects one-by-one without a progress bar. `uv run pytest` across the full suite takes ~13–14 min on Windows CPU.

### Troubleshooting

| Symptom / Exact Error or Warning | Likely Cause | Fix |
| :--- | :--- | :--- |
| `Specify at most one of --source, --fetch-openneuro, or --synthetic.` | Combined two or more mutually exclusive input flags. | Pass only one of `--source`, `--fetch-openneuro`, or `--synthetic`. |
| `Real DENS EEGLAB .set/.fdt ingestion requires the optional 'biosignal' group (mne, scipy). Install with: uv sync --group biosignal` | Ran real BIDS ingestion without `mne`/`scipy` installed. | Re-sync in one command including all needed groups (e.g., `uv sync --frozen --group dev --group ui --group mlops --group biosignal`). |
| `Could not resolve raw S3 bucket/KMS config: terraform binary not found on PATH. Set SAMAV_RAW_S3_BUCKET, SAMAV_RAW_KMS_KEY_ARN, SAMAV_AWS_REGION or pass --skip-cloud.` | Omitted `--skip-cloud` on a host without `terraform` or `SAMAV_RAW_S3_BUCKET`, `SAMAV_RAW_KMS_KEY_ARN`, `SAMAV_AWS_REGION` env vars. | Pass `--skip-cloud` for offline runs, install/initialize Terraform, or set the three env vars / CLI overrides. |
| `OpenNeuro GraphQL query failed for ds003751@1.0.6: ... Use --source <local_bids_dir> if OpenNeuro is unreachable.` | Network/proxy blocked `openneuro.org`, timeout, or upstream outage. | Retry when reachable or download manually and pass `--source <local_bids_dir>`. |
| `Event onset <N> out of recording bounds [0, <total>) in ... (onsets must be in 250 Hz samples)` | Custom/edited `_events.tsv` contains seconds or out-of-range sample indices. | Ensure `_events.tsv` `onset` uses `250 Hz` sample indices in `[0, total_samples)`. |
| `Missing or invalid base/bend resting baseline markers` or `Resting baseline too short` | `_events.tsv` lacks `base`/`bend` or `bend - base < 35.0 * 250` samples. | Verify `base`/`bend` markers cover at least `35.0 s` (`8,750` samples @ `250 Hz`). |
| `Expected 27 rated DENS subjects ... found <N>` | Unrecovered/subset directory passed as `--source`, or extra subjects missing `beh/` / files. | Use the recovered `data/raw/dens/` directory (`27` valid subjects) or run `scripts/recover_dens_truncated.py` first and exclude the `13` unrated/unrecoverable subjects. |
| `Unsafe EEGLAB datfile reference` / `Refusing symlink` / `Path escapes raw root` | Symlinked BIDS files or `.set` `datfile` containing `/`, `\`, or `..`. | Use regular non-symlink files confined inside each subject's `eeg/` directory. |
| `No channels with modality='eda' found in ...` | Ran `samav embed eda dens` (expected fail-fast guard). | DENS has no EDA channel (`32 EEG + 1 ECG [ppg], 0 EDA`). Use `deap` for EDA or `eeg`/`ppg` for DENS. |
| `strict_full verification rejected existing synthetic audit_report.json` | Ran `samav data verify dens --strict-full` against synthetic outputs. | Omit `--strict-full` when verifying `--synthetic` outputs, or run real DENS ingestion first. |
| `Refusing to overwrite ... containing source_type='...' with source_type='...'. Pass --allow-source-type-change to override.` | Mixing synthetic and real runs inside the same `--processed-dir`. | Use separate `--processed-dir` paths (default isolation) or pass `--allow-source-type-change`. |
| `min_subjects_per_stimulus (<N>) must be >= 2 for LOSO concordance` | Custom subset leaves a stimulus with only 1 subject. | Retain enough subjects/trials so every stimulus appears on `>= 2` subjects. |
| `Local path must reside within workspace roots:` | Page 12 local BIDS dir input points outside repo root / `data_dir`. | Move or point inside the repository or configured `data_dir`, or use the CLI `--source` flag. |
| `UI dependencies not installed. Run: uv sync --group ui` | Ran `samav ui` without `--group ui`. | Re-sync including `--group ui` in your combined `uv sync --frozen` command. |

---

## Appendix: Architecture & Reference

### Data Flow & Channel Alignment

```text
OpenNeuro ds003751@1.0.6 (allowlisted HTTPS)  OR  Local BIDS (--source)
              OR  dens_synthetic.py (--synthetic, pure NumPy)
                              │
                              ▼  DensAdapter.onboard()
  data/[synthetic/]raw/dens/provenance.json
  + optional SSE-KMS S3 sync: s3://<shared-raw-bucket>/dens/raw/1.0.6/
                              │
                              ▼  DensAdapter.load_subject()
  1. Load .set/.fdt (lazy mne -> uV, pick E1..E129+ECG before load_data(); synthetic float32)
  2. Whole-recording CAR across E1..E129 (reconstructs non-zero Cz on E129/VREF)
  3. Extract 32 DEAP-ordered 10-20 EEG + ECG ("ppg") & release 129-ch buffer
  4. High-pass 0.5 Hz SOS + polyphase 250 -> 128 Hz (synthetic: DC detrend + rfft/irfft)
  5. Slice non-overlapping 3s (384-sample) baselines from base..bend + 60s (7680-sample) trials
  6. 128 Hz bounds re-check -> LOSO concordance -> verify_dataset() -> atomic swap (.staging-*)
                              │
                              ▼
  data/[synthetic/]processed/dens/
    ├── signals/s01..sNN.npz   (signals: (n_trials, 33, 8064) float32 @ 128 Hz)
    ├── manifest.parquet       (exact MANIFEST_ARROW_SCHEMA, 26 non-nullable cols, zstd)
    └── audit_report.json      (integrity, concordance, stimulus density, exclusion/drop counts)
```

- **EEG order (`0..31`, DEAP parity):** `Fp1(E22)`, `AF3(E23)`, `F3(E24)`, `F7(E33)`, `FC5(E28)`, `FC1(E13)`, `C3(E36)`, `T7(E45)`, `CP5(E47)`, `CP1(E37)`, `P3(E52)`, `P7(E58)`, `PO3(E67)`, `O1(E70)`, `Oz(E75)`, `Pz(E62)`, `Fp2(E9)`, `AF4(E3)`, `Fz(E11)`, `F4(E124)`, `F8(E122)`, `FC6(E117)`, `FC2(E112)`, `Cz(E129)`, `C4(E104)`, `T8(E108)`, `CP6(E98)`, `CP2(E87)`, `P4(E92)`, `P8(E96)`, `PO4(E77)`, `O2(E83)`.
- **Cardiac (`32`):** `ECG(ECG)` with `modality: ppg` (`cardiac_source: chest_ecg`).
- **Windows per trial:** `4` (`30 s` window, `10 s` step): `[384, 4224)`, `[1664, 5504)`, `[2944, 6784)`, `[4224, 8064)`.

### Configuration Profiles & Paths

- **`configs/dataset/dens.yaml`:** `version: "1.0.6"`, `openneuro_dataset_id: ds003751`, `license: CC0-1.0_ODbL-1.0`, `raw_sample_rate_hz: 250`, `sample_rate_hz: 128`, `expected_subjects: 27`, `min_synthetic_subjects: 4`, `max_synthetic_subjects: 27`, `allow_variable_trials_per_subject: true`, `min_trials_per_subject: 1`, `max_trials_per_subject: 11`, `expected_total_trials: 159`, `expected_unique_stimuli: 19`, `require_stimulus_bijection: false`, `synthetic_stimulus_pool_size: 12`, `expected_samples_per_trial: 8064`, `apply_eeg_car: true`, `highpass_hz: 0.5`, `resting_baseline_min_sec: 35.0`, `cardiac_source: chest_ecg`, `raw_s3_prefix: dens/raw/1.0.6`, `allowed_download_hosts: [openneuro.org, s3.amazonaws.com]`, `excluded_subjects: [sub-mit054, sub-mit067, sub-mit072, sub-mit074, sub-mit079, sub-mit080, sub-mit104, sub-mit106, sub-mit107, sub-mit111, sub-mit113, sub-mit114, sub-mit116]`, `max_raw_files: 384`, `max_raw_file_bytes: 536870912` (512 MiB), `max_raw_total_bytes: 8589934592` (8 GiB), `max_manifest_bytes: 2097152`, `download_timeout_seconds: 120`, `ui_waveform_cache_entries: 4`.
- **`configs/splits/dens.yaml`:** `loso_folds: 5`, `lso_folds: 5`, `bi_disjoint_folds: 4`, `bi_disjoint_mode: diagonal`, `require_both_classes: true` (auto-composed by `samav splits generate/verify dens`).
- **Default artifact paths:**
  - Real raw / processed: `data/raw/dens/` (includes `provenance.json`) and `data/processed/dens/`.
  - Synthetic raw / processed: `data/synthetic/raw/dens/` and `data/synthetic/processed/dens/`.
  - Lock file: `<processed_dir>/.pipeline.lock`.
- **MLflow lineage (non-synthetic runs with cloud enabled):** Run name `dens-canon-<source_type>`, tags `dataset_name`, `dataset_version`, `dataset_source_type`, `dataset_license`, `cardiac_source`; metrics include integrity/quadrant counts, ratios (`neutral_valence_ratio`, `neutral_arousal_ratio`, `concordant_ratio`), `unique_stimuli`, `min_subjects_per_stimulus`, `min_trials_per_subject`, `max_trials_per_subject`, and (logged only when `> 0`) `excluded_subjects_count` and `dropped_trials_count`; artifacts `audit/audit_report.json` and `audit/provenance.json` (preserving full `channel_map` without 500-char param truncation).
- **DEAP `config_hash` stability:** `hash_config()` strips the 18 new `DatasetConfig` fields and `DatasetChannelSpec.raw_name` whenever they hold DEAP-preserving defaults so existing DEAP digests remain unchanged.
- **DVC stage (`dvc.yaml`):** `canonicalize_dens` (`cmd: uv run samav data run dens --source data/raw/dens --skip-cloud --skip-dvc`, `outs: [data/processed/dens]`).

### Environment Variables

`.env` files are **not** auto-loaded by `samav`; export variables in your shell or orchestrator environment.

| Variable | Scope | Purpose |
| :--- | :--- | :--- |
| `SAMAV_RAW_S3_BUCKET` | Local / CI (`samav data run`) | Optional override for the shared encrypted raw S3 bucket (normally auto-resolved from Terraform outputs). Not forwarded by remote workers (`aws_spot.py`, `colab.py`) or `docker-compose.yml`. |
| `SAMAV_RAW_KMS_KEY_ARN` | Local / CI (`samav data run`) | Optional override for the SSE-KMS key ARN used on raw S3 uploads. Not forwarded by remote workers (`aws_spot.py`, `colab.py`) or `docker-compose.yml`. |
| `SAMAV_AWS_REGION` | Local / CI / AWS Spot worker | Optional override for the AWS region used by raw S3 sync; also exported by `aws_spot.py` for Spot storage operations and read by `samav compute` for `--backend aws_spot`. |
| `SAMAV_SKIP_CLOUD` | Local / CI / worker | Accepted values `1`, `true`, `yes` (case-insensitive, stripped) force `--skip-cloud` across `samav` commands. Not forwarded by `infra/control-plane/docker-compose.yml`. |
| `SAMAV_UI_HOST` | Local UI server | Set automatically by `samav ui --host <addr>`; Page 12 enables the local BIDS path input only for `127.0.0.1`, `localhost`, or `::1`. |
| `SAMAV_COLAB_CACHE_RO` | Remote Colab worker | Read-only cached canonical dataset root used by downstream `samav embed` and `src/samav/teacher/data_loader.py` when non-synthetic. |

### CLI Reference & Exit Codes

#### `uv run samav data run dens`
- Input modes (at most one; omitting all three defaults to `source_type="local_bids"` reading `raw_dir`, i.e., `data/raw/dens/`): `--source PATH`, `--fetch-openneuro`, `--synthetic` (`--subjects INT`, default `4`, valid range `4..27`; validated in `DensPipelineRequest` / `run_dens_pipeline`, not as a Typer `min`/`max` bound).
- Paths & config: `--raw-dir PATH`, `--processed-dir PATH`, `--data-dir PATH`, `--config-dir PATH`, `-o/--override TEXT` (repeatable).
- Behavior: `--allow-source-type-change`, `--allow-invalid-windows`, `--skip-cloud`, `--skip-dvc`, `--dry-run` (returns `DensDryRunPlan`; enters `pipeline_lock()`, which creates `processed_dir` if missing and creates/unlinks `<processed_dir>/.pipeline.lock`, writing no canonical artifacts or `provenance.json`).
- Cloud overrides: `--raw-bucket TEXT`, `--kms-key-arn TEXT`, `--region TEXT`.
- Output: `--format text|json` (default `text`).

#### `uv run samav data verify dens`
- Paths & config: `--data-dir PATH`, `--processed-dir PATH`, `--synthetic`, `--config-dir PATH`, `-o/--override TEXT` (repeatable).
- Gates: `--strict-full` (requires `27` subjects / `159` trials / `19` stimuli and rejects synthetic), `--allow-invalid-windows`, `--skip-dvc`.
- Output: `--format text|json` (default `text`).

#### `uv run samav splits generate|verify dens`
- Both auto-prepend `dataset=dens` and `splits=dens` when matching YAML files exist and are not explicitly overridden via `-o/--override`. `verify` also accepts `-o/--override`.

#### Exit Codes
- **`0`:** Command succeeded (including passing verification or `--dry-run`).
- **`1`:** `SamavError` (ingestion, validation, cloud, config, or missing `biosignal`/`ui` extras), mutually exclusive flag conflict, failed verification gate (`report.passed == False`), or out-of-range `--subjects` on `samav data run dens` (uncaught Pydantic `ValidationError` for `< 2` or `> 34`; `DataIngestionError` for `2`, `3`, or `28..34`).
- **`2`:** Typer/Click CLI argument/option syntax error (unknown flag, invalid choice, or out-of-range integer on bounds-checked options such as `splits generate --k-folds` or `samav ui --port`).

### Changed Files (`git diff --name-only main...HEAD`)

Core implementation, config, CI, and tests:
- **Configs & pipelines:** `configs/dataset/dens.yaml`, `configs/splits/dens.yaml`, `dvc.yaml`, `.github/workflows/ci.yml`
- **Adapter & data pipeline:** `src/samav/data/adapters/__init__.py`, `src/samav/data/adapters/deap.py`, `src/samav/data/adapters/dens.py`, `src/samav/data/adapters/dens_synthetic.py`, `src/samav/data/pipeline.py`, `src/samav/data/schemas.py`, `src/samav/data/verifier.py`
- **Config & provenance:** `src/samav/config/schema.py`, `src/samav/utils/provenance.py`
- **Downstream variable-trial compatibility:** `src/samav/embeddings/verifier.py`, `src/samav/normalization/pipeline.py`, `src/samav/normalization/verifier.py`, `src/samav/teacher/data_loader.py`, `src/samav/eval/_io.py`
- **CLI & UI:** `src/samav/cli/main.py`, `src/samav/ui/app.py`, `src/samav/ui/_stat_token.py`, `src/samav/ui/eeg_embeddings_helpers.py`, `src/samav/ui/dens_inspector_helpers.py`, `src/samav/ui/pages/12_dens_inspector.py`
- **Tests:** `tests/test_boundaries.py`, `tests/test_dens_adapter.py`, `tests/test_dens_ingest.py`, `tests/test_ui_dens_inspector.py`

Non-code doc/spec/SDLC tracking files also modified or added on this branch: `docs/Doc-P1-S14.md`, `.agents/skills/feature/actions/retest.md`, `.guidelines/changes.md`, `.sdlc/*`, `.specs/*`.

### Verification Results

See the full test log and timing measurements in [`.sdlc/test_results/P1-S14.md`](../.sdlc/test_results/P1-S14.md) (`400 passed, 6 skipped, 1 warning`; `18/18` P1-S14 test rows passing; synthetic `run` ~`4.6–4.8 s` warm, `verify` ~`2.2–2.3 s` warm on Windows CPU).

---

## Limitations & Known Issues

- **No EDA modality in DENS:** DENS contains `EEG + chest ECG` (plus 2 unused EMG channels) and **no EDA sensor**. Cross-dataset evaluation in **P1-S15** covers `eeg_only` and 2-modality `multimodal` (`EEG + Cardiac`); **DEAP** anchors 3-modality `full_multimodal` (`EEG + PPG + EDA`).
- **Deferred to P1-S15–P1-S17:** Classical baseline adaptation (`nk.ecg_process` for chest ECG + 0-EDA), zero-shot `DEAP -> DENS` transfer and native DENS Teacher training (**P1-S15**), subject-identity linear probe (**P1-S16**), and final Gate 1 `@champion` Teacher freeze (**P1-S17**).
- **Offline OpenNeuro test coverage:** Automated tests mock the OpenNeuro GraphQL endpoint via `_FakeOpener` (`urllib.request.OpenerDirector`). The live `ds003751@1.0.6` GraphQL tree-walk was spike-verified on `2026-12-30` (`48` root entries, URLs strictly on `openneuro.org` and `s3.amazonaws.com`); real end-to-end download of all ~4.3 GB still depends on upstream OpenNeuro availability.
- **Cold-start synthetic CLI timing:** On Windows CPU, the first cold `uv run samav data run dens --synthetic --subjects 4 --skip-cloud --skip-dvc` immediately after other tooling was measured at `5.43 s` (warm runs: `4.60–4.77 s`).
- **Windows unprivileged symlink test:** The symlink sub-check inside `test_datfile_traversal_and_symlink_rejected` is skipped when the Windows account lacks symlink creation privileges (non-symlink traversal/separator guards still run).
- **Pre-existing warning:** Full `pytest` reports one pre-existing SQLAlchemy `SADeprecationWarning` in `tests/test_mlflow_client.py` (unrelated to P1-S14).
