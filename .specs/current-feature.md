---
title: "SAMAV Feature Spec P1-S03: DEAP Canonicalization & Label Mapping"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S03"
version: "0.3"
status: Ready for Implementation
date: 2026-12-15
tags:
  - SAMAV
  - phase-1
  - R1-1
  - feature-spec
  - P1-S03
  - DEAP
  - data-engineering
  - MLOps
  - streamlit
aliases:
  - P1-S03 Spec
  - SAMAV P1-S03 DEAP Canonicalization
---

# Feature Spec P1-S03: DEAP Canonicalization & Label Mapping

> [!abstract] Feature Summary
> This specification defines **P1-S03**, the third foundational story of **SAMAV Phase 1 (R1.1)**. It converts raw **DEAP** recordings into a clean, reusable canonical format: per-subject signal archives (`.npz`, zero overlap duplication) paired with a lightweight tabular `manifest.parquet`. It introduces a thin dataset adapter contract (ready for **MAHNOB-HCI** in P1-S14), a one-command `samav` **CLI**, a synthetic fixture mode for instant testing, and the first page of the **SAMAV Workbench** (**Streamlit** + **Plotly**) for visual verification.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S03` |
| **Phase / Release** | Phase 1 / R1.1 (Classical Baseline & Day-0 MLOps Spine) |
| **Dependencies** | `P1-S01` (Repo & Env), `P1-S02` (Multi-Env Terraform S3, DVC & MLflow) |
| **Unblocks** | `P1-S04` (Leak-Free Split Engine), `P1-S06` (Classical Baselines), `P1-S08` (EEG FM Cache), `P1-S09` (PPG FM Cache), `P1-S13` (EDA FM), `P1-S14` (MAHNOB-HCI Adapter) |

---

## 1. Objective and Scope

### 1.1 Objective
Eliminate manual data-wrangling steps and turn raw **DEAP** files into a strictly validated, leak-free, versioned dataset. Any contributor must be able to onboard, canonicalize, and verify DEAP—both from the **CLI** and visually in a browser **UI**—with a single command.

### 1.2 Design Principles Applied
* **Start simple, extend cleanly:** Separate dataset-agnostic core logic from a thin DEAP adapter so future datasets (`MAHNOB-HCI`, `WESAD`) plug in with minimal code.
* **Zero signal duplication:** Store each subject's canonical waveform once in `.npz` and keep sliding-window indexes inside a tiny `< 2 MB` `manifest.parquet`.
* **No premature scaling:** Preserve raw physical units in P1-S03. All normalization happens strictly inside training folds in later stories (`P1-S06`, `P1-S10`).
* **Zero-block development:** Provide a `--synthetic` mode so developers and **CI** runners can test the entire CLI, **DVC**, **MLflow**, and **Streamlit** workflow without waiting for **DEAP EULA** credentials.

### 1.3 In Scope (P1-S03)
* **Step 0 — Auditable Raw Onboarding:** Accept a local EULA-downloaded `data_preprocessed_python.zip` (or env-authenticated **URL** using `DEAP_USER` / `DEAP_PASS`), verify all $32/32$ subject files (`s01.dat`–`s32.dat`), compute **SHA-256** checksums, write `provenance.json`, and idempotently upload to the shared **SSE-KMS** raw **S3** bucket (`s3://<raw-bucket>/deap/raw/v1/`).
* **Decoupled Canonical Storage:** Extract the $34$ target channels ($32$ **EEG** + $1$ **EDA** + $1$ **PPG**) into per-subject `float32` `.npz` files (`signals/s01.npz`–`s32.npz`), keeping the $3\text{ s}$ pre-trial baseline (`[0:384]`) intact alongside the $60\text{ s}$ trial (`[384:8064]`).
* **Windowing & Label Mapping:** Generate `manifest.parquet` with integer `window_id` ($5{,}120$ rows for $30\text{ s}$ window / $10\text{ s}$ step), explicit `stimulus_id` ($1\text{--}40$), locked **SAM** binary cutoffs ($\ge 5.0$), non-destructive neutral-band masks ($[4.5, 5.5]$), 4 emotion quadrants, and evaluation-only leave-one-subject-out median **Concordance** fields (`audit_*`).
* **Unified `samav` CLI:** Installable **Typer** + **Rich** CLI (`samav data run deap`, `samav data verify deap`, `samav ui`).
* **SAMAV Workbench UI:** Modular multi-page **Streamlit** + **Plotly** app (`01_deap_inspector.py`) under an optional `[ui]` dependency group.
* **Lineage, Tracking & CI:** Wire `dvc.yaml` to the `dev` S3 remote, log dataset audit summaries to `dev` **MLflow**, and validate everything offline in **GitHub Actions** using synthetic fixtures and `moto`-mocked S3.

### 1.4 Out of Scope (Deferred to Later Stories)
* Train/validation/test split generation and `assert_no_leakage` gates (`P1-S04`).
* Signal filtering, feature extraction, or fold-local normalization (`P1-S06`, `P1-S10`).
* Foundation model embedding extraction (`P1-S08`, `P1-S09`, `P1-S13`).
* `MAHNOB-HCI` ingestion (`P1-S14`, which will reuse the adapter contract built here).

---

## 2. Modular Architecture and Repository Additions

### 2.1 High-Level Data Flow
```text
[Local DEAP .zip OR Env Auth URL OR --synthetic]
                      |
                      v  (Step 0: Idempotent Onboarding)
     SHA-256 Check + provenance.json --> Shared KMS Raw S3 (skip if synced)
                      |
                      v  (Step 1: Thin DEAP Adapter)
     Slice 34 Channels (EEG 0:32, EDA 36, PPG 38) @ 128 Hz
                      |
          +-----------+-----------+
          |                       |
          v                       v
  signals/s01..s32.npz     manifest.parquet (< 2 MB)
  (40, 34, 8064) float32   5,120 rows, SAM labels,
  [0:384]=3s baseline      neutral masks, audit_* concordance
  [384:8064]=60s trial
          |                       |
          +-----------+-----------+
                      |
                      v  (Step 2: Shared Verifier & MLOps)
     audit_report.json --> DVC (dev S3) + MLflow (dev)
                      |
          +-----------+-----------+
          v                       v
  CLI: samav data verify    UI: samav ui (01_deap_inspector.py)
```

### 2.2 New Files Added to `samav/`
```text
samav/
├── configs/
│   └── dataset/
│       └── deap.yaml                      # Locked SAM cutoff, window/step, channel map
├── src/
│   └── samav/
│       ├── cli/
│       │   ├── __init__.py
│       │   └── main.py                    # Unified Typer CLI (`samav data ...`, `samav ui`)
│       ├── data/
│       │   ├── __init__.py
│       │   ├── schemas.py                 # Strict Pydantic v2 manifest & audit contracts
│       │   ├── base.py                    # Thin DatasetAdapter protocol (reused in P1-S14)
│       │   ├── windowing.py               # Dataset-agnostic integer-indexed window slicer
│       │   ├── labels.py                  # Locked SAM binarization, neutral masks, quadrants
│       │   ├── concordance.py             # Evaluation-only LOSO median consensus calculator
│       │   ├── verifier.py                # Schema, NaN/flatline, shape & count audit engine
│       │   ├── pipeline.py                # End-to-end orchestrator (onboard -> build -> verify)
│       │   └── adapters/
│       │       ├── __init__.py
│       │       ├── deap.py                # DEAP .dat parser, channel slicer & S3 onboarder
│       │       └── deap_synthetic.py      # Realistic synthetic DEAP generator for dev & CI
│       └── ui/
│           ├── __init__.py
│           ├── app.py                     # SAMAV Workbench multi-page Streamlit entry point
│           └── pages/
│               └── 01_deap_inspector.py   # P1-S03 Health, Controls, Labels & Waveform UI
├── tests/
│   ├── test_deap_ingest.py                # Tests onboarding, checksums & moto-mocked S3
│   ├── test_deap_canonical.py             # Tests shapes, windowing, labels & concordance
│   └── test_cli_verify.py                 # Tests `samav data run/verify --synthetic`
├── dvc.yaml                               # Reproducible DVC stage for DEAP canonicalization
└── data/
    ├── raw/                               # Gitignored local cache + deap.dvc pointer
    └── processed/
        └── deap/                          # signals/*.npz, manifest.parquet, audit_report.json
```

---

## 3. Functional Requirements

### FR-1: Thin Dataset Adapter Contract (`base.py`)
* Define a minimal `DatasetAdapter` Python protocol in `src/samav/data/base.py` with three methods:
  1. `onboard(source_path, s3_uri, dry_run)` — validates raw files, writes `provenance.json`, syncs to raw S3.
  2. `load_subject(subject_id)` — returns canonical `(trials, channels, samples)` `float32` signal array and raw trial ratings.
  3. `channel_metadata()` — returns ordered channel names, modality tags (`eeg`, `eda`, `ppg`), and sampling rate ($128\text{ Hz}$).
* Keep `windowing.py`, `labels.py`, `concordance.py`, and `verifier.py` 100% dataset-agnostic so `P1-S14` (**MAHNOB-HCI**) only implements one new adapter file.

### FR-2: Auditable Raw Onboarding (`adapters/deap.py`)
* **Never commit credentials:** Read `DEAP_USER` and `DEAP_PASS` strictly from environment variables if downloading from the official Queen Mary **URL**. Support `--source /path/to/data_preprocessed_python.zip` as the primary zero-credential path.
* **Completeness & Checksums:** Verify all $32$ files (`s01.dat` through `s32.dat`) exist and are non-empty. Compute **SHA-256** checksums for every file.
* **Provenance Log:** Write `provenance.json` containing dataset name, version (`v1`), onboarding **UTC** timestamp, source type (`local_zip` | `auth_url` | `synthetic`), file count, and SHA-256 map.
* **Idempotent S3 Sync:** Upload raw files and `provenance.json` to `s3://<raw-bucket>/deap/raw/v1/` with **SSE-KMS** encryption. Skip uploading any file whose remote checksum already matches.

### FR-3: Decoupled Canonical Signal Store (`signals/s01.npz`–`s32.npz`)
* Each raw DEAP `.dat` pickle contains `data` of shape `(40, 40, 8064)` at $128\text{ Hz}$ and `labels` of shape `(40, 4)` (`Valence`, `Arousal`, `Dominance`, `Liking`).
* Slice strictly the $34$ target channels and cast to `float32`:
  * Indices `0:32` $\rightarrow$ 32-channel **EEG** (10–20 international montage).
  * Index `36` $\rightarrow$ **EDA** (**GSR**).
  * Index `38` $\rightarrow$ **PPG** (**BVP**).
  * Drop EOG, EMG, respiration, and temperature channels (`32:36`, `37`, `39`).
* Save one compressed `.npz` per subject (`signals/s01.npz`–`s32.npz`) with shape `(40, 34, 8064)`:
  * Samples `[0:384]` preserve the $3\text{ s}$ pre-trial resting baseline intact for `P1-S10`.
  * Samples `[384:8064]` hold the $60\text{ s}$ stimulus trial.
* **Zero overlap duplication:** Waveforms are stored once ($\sim 1.3\text{ GB}$ total). Changing window size or stride never rewrites `.npz` files.

### FR-4: Windowing, Labels & Evaluation-Only Concordance (`manifest.parquet`)
* **Integer-Indexed Windowing:** Slice the $60\text{ s}$ trial region (`[384:8064]`, $7{,}680$ samples) using locked **Hydra** defaults: `window_sec: 30` ($3{,}840$ samples) and `step_sec: 10` ($1{,}280$ samples).
  * Yields exactly $4$ windows per trial (sample ranges `[384:4224]`, `[1664:5504]`, `[2944:6784]`, `[4224:8064]`).
  * Total dataset size: $32 \text{ subjects} \times 40 \text{ trials} \times 4 \text{ windows} = 5{,}120$ rows.
* **Explicit Stimulus Identity:** In DEAP `data_preprocessed_python`, the $40$ trials are already ordered by canonical `Experiment_id` ($1\text{--}40$). Store both `trial_idx` ($0\text{--}39$) and `stimulus_id` ($1\text{--}40$) explicitly so `P1-S04` (**LSO** splits) never confuses stimulus identity with presentation order.
* **Locked SAM Cutoffs (`configs/dataset/deap.yaml`):**
  * `cutoff: 5.0`, `high_inclusive: true` ($\ge 5.0 \rightarrow 1$ High/Positive; $< 5.0 \rightarrow 0$ Low/Negative).
  * **Non-Destructive Neutral Masks:** Keep all $5{,}120$ rows and add boolean columns `is_neutral_valence` and `is_neutral_arousal` for ratings in $[4.5, 5.5]$.
  * **4 Emotion Quadrants:** Map `(valence_bin, arousal_bin)` to `HALV` (Fear/Anxiety/Stress), `LALV` (Sadness/Lethargy), `HAHV` (Joy/Excitement), and `LAHV` (Calm/Relaxed).
* **Evaluation-Only Concordance (`audit_*`):**
  * For each `(subject_id, stimulus_id)`, compute the leave-one-subject-out **median** Valence and Arousal across the other $31$ subjects (avoids 4-way majority-vote ties).
  * Apply the locked `5.0` cutoff to get `audit_consensus_quadrant`.
  * Set `audit_is_concordant = (quadrant == audit_consensus_quadrant)` and store `audit_consensus_agreement_ratio` $\in [0.0, 1.0]$.
  * Prefix all concordance fields with `audit_` and document them as **evaluation-only** in Pydantic so no training loader ever filters training folds using test-subject ratings.

| Column Group | Key Columns in `manifest.parquet` |
| :--- | :--- |
| **Identifiers** | `window_id` (int, PK), `dataset` (`"deap"`), `subject_id` (`"s01"`–`"s32"`), `stimulus_id` (`1`–`40`), `trial_idx` (`0`–`39`), `window_idx` (`0`–`3`) |
| **Signal Pointers** | `signal_path` (`"signals/s01.npz"`), `start_sample` (int), `end_sample` (int), `baseline_end_sample` (`384`), `sample_rate_hz` (`128`) |
| **Raw & Binary Labels** | `valence_raw`, `arousal_raw`, `dominance_raw`, `liking_raw`, `valence_bin` (`0/1`), `arousal_bin` (`0/1`), `quadrant` (`HALV/LALV/HAHV/LAHV`) |
| **Non-Destructive Masks** | `is_neutral_valence` (bool), `is_neutral_arousal` (bool), `is_valid_signal` (bool) |
| **Evaluation-Only Audit** | `audit_consensus_valence`, `audit_consensus_arousal`, `audit_consensus_quadrant`, `audit_is_concordant` (bool), `audit_consensus_agreement_ratio` (float) |

### FR-5: Unified Intuitive CLI (`samav`)
Register `samav = "samav.cli.main:app"` under `[project.scripts]` in `pyproject.toml`. Provide three simple commands:
1. **`uv run samav data run deap --source ./data_preprocessed_python.zip`**
   * Runs the full idempotent pipeline: onboard $\rightarrow$ S3 sync $\rightarrow$ canonical `.npz` + `manifest.parquet` $\rightarrow$ integrity verifier $\rightarrow$ writes `audit_report.json` $\rightarrow$ logs audit summary to `dev` MLflow.
   * Supports `--synthetic` to generate a realistic local synthetic DEAP dataset (32 subjects, or `--subjects 4` for fast smoke tests) with zero internet or AWS access.
   * Supports `--skip-cloud` for offline local iteration.
2. **`uv run samav data verify deap`**
   * Read-only verification command. Validates Pydantic schema, $32/32$ subjects, $5{,}120$ windows, `.npz` shapes, zero **NaN**/Inf/flatline channels, label bounds, and DVC sync status.
   * Prints a clean **Rich** summary table and exits with code `0` (pass) or `1` (fail).
3. **`uv run samav ui`**
   * Launches the **SAMAV Workbench** (**Streamlit**) in the default browser on `http://localhost:8501`.

### FR-6: Extensible SAMAV Workbench UI (`01_deap_inspector.py`)
* Add `streamlit>=1.40` and `plotly>=5.24` under an optional `[ui]` dependency group in `pyproject.toml` so `Dockerfile.base` and headless CI stay lean.
* **Zero business logic in UI code:** `01_deap_inspector.py` reads `manifest.parquet`, `audit_report.json`, and `signals/*.npz` using the exact same `samav.data` functions as the CLI.
* **Page Layout (`01_deap_inspector.py`):**
  1. **Status Banner & Health Cards:** Green/Red indicators for Subjects ($32/32$), Windows ($5{,}120$), Schema Validity, Zero NaNs/Flatlines, and DVC/S3 Sync.
  2. **1-Click Pipeline Trigger (Sidebar):** Select local `.zip` path or toggle **Synthetic Mode**, then click **Run Canonicalization** with live progress feedback.
  3. **Label & Concordance Audit Tabs:**
     * Interactive **Plotly** Valence–Arousal scatter plot showing the locked `5.0` cutoffs and shaded `[4.5, 5.5]` neutral band.
     * 4-Quadrant class-balance bar chart (with a toggle to preview excluding neutral-band rows).
     * Concordant vs. Discordant breakdown table by `stimulus_id`.
  4. **Waveform Sanity Inspector:** Dropdowns for `subject_id`, `stimulus_id`, and `window_idx` plotting the $3\text{ s}$ pre-trial baseline alongside the selected $30\text{ s}$ window for sample **EEG** channels (`Fp1`, `Fp2`, `Cz`), **PPG**, and **EDA**.

---

## 4. Foundational MLOps and CI/CD Hooks

* **DVC Pipeline (`dvc.yaml`):** Tracks `data/processed/deap/` (`.npz` signals, `manifest.parquet`, `audit_report.json`) against the `dev` encrypted S3 remote configured in `P1-S02`.
* **MLflow Audit Logging:** Every real `samav data run deap` logs dataset version, config hash, Git **SHA**, total windows, quadrant counts, neutral-band percentages, concordant ratio, and `audit_report.json` as an artifact in `dev` **MLflow**.
* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds fast, zero-credential tests on every **PR**:
  1. `test_deap_ingest.py`: Tests `.zip` unpacking, SHA-256 verification, `provenance.json`, and idempotent S3 upload using `moto`-mocked S3.
  2. `test_deap_canonical.py`: Runs the full canonicalizer on a 4-subject synthetic DEAP fixture and asserts exact `.npz` shapes, $3\text{ s}$ baseline bounds, integer `window_id` uniqueness, locked SAM cutoffs, neutral masks, and LOSO median concordance math.
  3. `test_cli_verify.py`: Runs `samav data run deap --synthetic --subjects 4 --skip-cloud` followed by `samav data verify deap` and asserts exit code `0`.

---

## 5. Technology Stack (Scoped to P1-S03)

| Tool / Library | Target Version | Dependency Group | Role in P1-S03 |
| :--- | :--- | :--- | :--- |
| **Python** | `3.12.x` | Core | Runtime environment locked via `uv`. |
| **NumPy & PyArrow** | Latest stable | Core | Fast `float32` `.npz` signal archives and `manifest.parquet` I/O. |
| **Pydantic** | `>= 2.14` (strict v2) | Core | Validates manifest rows, `provenance.json`, and `audit_report.json`. |
| **Hydra** | `>= 1.3.8` | Core | Locks SAM cutoffs, window/step lengths, and channel indices in YAML. |
| **Typer & Rich** | Latest stable | Core | Intuitive `samav` CLI with structured terminal verification tables. |
| **DVC & MLflow** | `>= 3.67.1` / `>= 3.18.0` | `mlops` | Versions canonical outputs in `dev` S3 and logs dataset audit runs. |
| **Streamlit & Plotly** | `>= 1.40` / `>= 5.24` | `ui` (optional) | Extensible SAMAV Workbench UI for visual inspection and audits. |
| **Pytest & moto** | `>= 8.x` / `>= 5.x` | `dev` | Offline unit tests and mocked S3 onboarding verification in CI. |

---

## 6. Verification and Acceptance Criteria (Definition of Done)

`P1-S03` is complete when **all** eight criteria below pass:

- [ ] **Zero-Block Synthetic Run:** `uv run samav data run deap --synthetic --skip-cloud` completes cleanly and `uv run samav data verify deap` exits with code `0`.
- [ ] **Real DEAP Onboarding Verified:** Running `samav data run deap --source <deap.zip>` verifies $32/32$ `.dat` files, writes `provenance.json` with SHA-256 checksums, and idempotently syncs raw files to the shared **SSE-KMS** S3 bucket.
- [ ] **Decoupled Storage Verified:** `signals/s01.npz`–`s32.npz` each have shape `(40, 34, 8064)` (`float32`), and `manifest.parquet` has exactly $5{,}120$ unique integer `window_id` rows (`< 2 MB`).
- [ ] **Scientific Guardrails Verified:** `baseline_end_sample == 384` for all rows, `stimulus_id` spans `1..40` per subject, neutral-band rows are masked (not dropped), and all concordance columns carry the `audit_` prefix.
- [ ] **DVC & MLflow Synced:** `dvc push` syncs `data/processed/deap/` to the `dev` S3 remote, and the audit summary appears in `dev` MLflow with Git **SHA** and config hash.
- [ ] **Workbench UI Verified:** `uv run samav ui` opens `01_deap_inspector.py`, displays green health cards, renders the V–A scatter plot and concordance table, and plots clean $3\text{ s}$ baseline vs. $30\text{ s}$ EEG/PPG/EDA waveforms.
- [ ] **Zero Data Leak in Git:** `git status` confirms no `.dat`, `.npz`, `.parquet`, or credential files are tracked.
- [ ] **CI Green:** GitHub Actions passes `test_deap_ingest.py`, `test_deap_canonical.py`, and `test_cli_verify.py` with zero live AWS credentials or internet downloads.

---

## 7. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S03 |
| :--- | :--- | :--- |
| **Window-Overlap Storage Bloat** | Storing overlapping waveforms in Parquet wastes gigabytes and slows tuning. | Store signals once in per-subject `.npz` files and index windows in `manifest.parquet`. |
| **Concordance Training Leakage** | Filtering training folds with peer ratings leaks test-subject information. | Prefix all concordance columns with `audit_` and enforce evaluation-only usage in schema docs. |
| **Stimulus vs. Order Confusion** | Breaks Leave-Stimulus-Out (**LSO**) splits in `P1-S04`. | Persist canonical `stimulus_id` ($1\text{--}40$) explicitly alongside `trial_idx`. |
| **DEAP EULA Delay Blocking Dev** | Team cannot build or test `P1-S03`/`P1-S04` while awaiting approval. | Ship `--synthetic` fixture generator that mirrors exact DEAP shapes and label distributions. |
| **UI Bloat in Core Container** | Slows CI and cloud training Docker builds. | Isolate `streamlit` and `plotly` inside the optional `[ui]` dependency group. |

---

## 8. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition |
| :--- | :--- |
| **AWS** | **Amazon Web Services** — cloud platform hosting SAMAV's encrypted S3 storage and MLflow tracking. |
| **BVP** | **Blood Volume Pulse** — optical pulse waveform recorded by a PPG sensor. |
| **CI** | **Continuous Integration** — automated linting and testing executed on every pull request. |
| **CI/CD** | **Continuous Integration / Continuous Delivery** — automated code testing, validation gates, and packaging. |
| **CLI** | **Command-Line Interface** — terminal commands (`samav data ...`) used to run and verify pipelines. |
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset ($32$ subjects, 32-ch EEG, PPG, EDA). |
| **DoD** | **Definition of Done** — checklist of testable criteria required to close a feature story. |
| **DVC** | **Data Version Control** — tool that versions datasets and artifacts in S3 outside Git. |
| **EDA** | **Electrodermal Activity** — skin electrical conductivity changes driven by sweat gland activity. |
| **EEG** | **Electroencephalography** — scalp sensors measuring electrical brainwave activity. |
| **EULA** | **End User License Agreement** — signed academic license required to download raw DEAP files. |
| **FM** | **Foundation Model** — large neural network pre-trained on biosignal datasets. |
| **FR** | **Functional Requirement** — specific capability or behavior a feature must deliver. |
| **GSR** | **Galvanic Skin Response** — legacy synonym for Electrodermal Activity (EDA). |
| **HAHV / HALV** | **High-Arousal High-Valence** (Joy/Excitement) / **High-Arousal Low-Valence** (Fear/Anxiety/Stress). |
| **JSON** | **JavaScript Object Notation** — structured text format used for `provenance.json` and `audit_report.json`. |
| **KMS** | **Key Management Service** — AWS encryption service protecting stored datasets in S3. |
| **LAHV / LALV** | **Low-Arousal High-Valence** (Calm/Relaxed) / **Low-Arousal Low-Valence** (Sadness/Lethargy). |
| **LOSO** | **Leave-One-Subject-Out** — evaluation or consensus method computed across all subjects except the target subject. |
| **LSO** | **Leave-Stimulus-Out** — evaluation split testing generalization to unseen video stimuli. |
| **MAHNOB-HCI** | **Multimodal Database for Affect Recognition** — SAMAV's secondary paired dataset (integrated in P1-S14). |
| **MB** | **Megabyte** — unit of digital storage size. |
| **ML** | **Machine Learning** — statistical algorithms that learn predictive patterns from data. |
| **MLOps** | **Machine Learning Operations** — automated practices for data versioning, training, validation gates, and monitoring. |
| **NaN** | **Not a Number** — invalid/missing floating-point value checked and blocked by the verifier. |
| **NPZ** | **NumPy Zipped Archive** — compact binary file format storing per-subject canonical signal arrays. |
| **PK** | **Primary Key** — unique row identifier (`window_id`) in `manifest.parquet`. |
| **PPG** | **Photoplethysmography** — optical light sensor measuring blood volume pulse. |
| **PR** | **Pull Request** — proposed code change reviewed and tested by CI before merging. |
| **S3** | **Simple Storage Service** — AWS object storage hosting raw datasets, DVC cache, and MLflow artifacts. |
| **SAM** | **Self-Assessment Manikin** — $1\text{--}9$ pictorial self-report rating scale used in DEAP for Valence and Arousal. |
| **SAMAV** | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system. |
| **SHA / SHA-256** | **Secure Hash Algorithm** — cryptographic fingerprint verifying Git commits and file integrity. |
| **SSE-KMS** | **Server-Side Encryption with AWS KMS** — automatic encryption of S3 objects at rest. |
| **UI** | **User Interface** — browser-based SAMAV Workbench built with Streamlit and Plotly. |
| **URL** | **Uniform Resource Locator** — web address used for authenticated dataset download. |
| **UTC** | **Coordinated Universal Time** — global timestamp standard used in `provenance.json`. |
| **YAML** | **YAML Ain't Markup Language** — human-readable configuration format used by Hydra and DVC. |
