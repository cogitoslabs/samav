title: "SAMAV Feature Spec P1-S04: Leak-Free Split Engine & CI Leakage Gate"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S04"
version: "0.1"
status: Ready for Implementation
date: 2026-12-15
tags:

* SAMAV

* phase-1

* R1-1

* feature-spec

* P1-S04

* splits

* leakage-gate

* MLOps

* streamlit
  aliases:

* P1-S04 Spec

* SAMAV P1-S04 Leak-Free Split Engine

# Feature Spec P1-S04: Leak-Free Split Engine & CI Leakage Gate

> \[!abstract\] Feature Summary
> This specification defines **P1-S04**, the fourth foundational story of **SAMAV Phase 1 (R1.1)**. It builds a **dataset-agnostic**, deterministic split engine that reads any canonical `manifest.parquet` (from `P1-S03` or future `P1-S14` **MAHNOB-HCI**) and generates immutable **LOSO**, **LSO**, and **Bi-Disjoint** fold manifests. It enforces an automated `assert_no_leakage` gate in **CLI** and **GitHub Actions CI**, and adds the **Split Auditor** page (`02_split_auditor.py`) to the **SAMAV Workbench** (**Streamlit** + **Plotly**) for instant visual verification.

| Field | Value | 
| ----- | ----- | 
| **Story ID** | `P1-S04` | 
| **Phase / Release** | Phase 1 / R1.1 (Classical Baseline & Day-0 MLOps Spine) | 
| **Dependencies** | `P1-S01` (Repo & Env), `P1-S03` (DEAP Canonicalization & `manifest.parquet`) | 
| **Unblocks** | `P1-S05` (Track A vs. Track B Verification), `P1-S06` (Classical Baselines), `P1-S10` (Baseline Normalization), `P1-S12` (Bootstrap CI), `P1-S14` (MAHNOB-HCI) | 

## 1. Objective and Scope

### 1.1 Objective

Guarantee that **no model in SAMAV ever cheats via data leakage**. Every train, validation, and test fold must be generated deterministically from `manifest.parquet`, verified mathematically by `assert_no_leakage`, versioned in **DVC**, and visually inspectable in one click.

### 1.2 Design Validation (Why Pure Python Over Heavy `LibEER` Coupling)

> \[!tip\] Architecture Decision
> Rather than coupling SAMAV's split engine to the full **LibEER** codebase (which pulls heavy PyTorch dependencies and rigid folder layouts), `P1-S04` implements **LibEER-compatible** split protocols directly in pure **NumPy** / **scikit-learn** on top of `manifest.parquet`. This keeps `src/samav/splits/` lightweight, zero-coupling, 100% deterministic, and instantly reusable for **MAHNOB-HCI** (`P1-S14`) and **WESAD** (`Phase 4`) with zero code changes.

### 1.3 In Scope (P1-S04)

* **Dataset-Agnostic Split Engine:** Consumes any `manifest.parquet` containing `window_id`, `subject_id`, `stimulus_id`, and `trial_idx`.

* **Three Leak-Free Protocols:**

  1. **LOSO (Leave-One-Subject-Out / Subject-Disjoint):** Zero `subject_id` overlap across `train`, `val`, and `test`.

  2. **LSO (Leave-Stimulus-Out):** Zero `stimulus_id` overlap across `train`, `val`, and `test`.

  3. **Bi-Disjoint ($k=5$):** Simultaneous zero `subject_id` AND zero `stimulus_id` overlap across `train`, `val`, and `test`, with explicit `excluded` buffer rows so no cross-strip leaks.

* **Leak-Free Inner Validation Split:** Carves a disjoint `val` split strictly inside the training pool for every fold so `V_K` checkpoint selection (`P1-S11`) never peeks at `test`.

* **Hard Leakage Gate (`assert_no_leakage`):** Standalone verifier checking window uniqueness, trial integrity, protocol disjointness, and deterministic hash reproducibility.

* **Unified CLI Extension (`samav splits ...`):** One-command `samav splits generate deap` and `samav splits verify deap`.

* **SAMAV Workbench Page 2 (`02_split_auditor.py`):** Interactive **Subject $\times$ Stimulus** fold heatmap (**Plotly**), class-balance charts, and green/red leakage gate cards.

* **DVC, MLflow & CI Integration:** Tracks `data/splits/` in **DVC**, logs split hashes and fold stats to `dev` **MLflow**, and runs `assert_no_leakage` on every **PR** in **GitHub Actions**.

### 1.4 Out of Scope (Deferred to Later Stories)

* Running the Track A (leaky) vs. Track B (bi-disjoint) model comparison (`P1-S05`).

* Feature extraction, fold-local scaler fitting, and classical model training (`P1-S06`).

* Pooled out-of-fold paired subject-level bootstrap **CI** calculation (`P1-S12`).

## 2. Modular Architecture and Repository Additions

### 2.1 High-Level Data Flow

```
  data/processed/<dataset>/manifest.parquet  (from P1-S03 or P1-S14)
                        |
                        v  (Hydra Config: configs/splits/default.yaml)
        src/samav/splits/generator.py  (Dataset-Agnostic Engine)
           ├── LOSO (Subject-Disjoint)
           ├── LSO  (Stimulus-Disjoint)
           └── Bi-Disjoint (Subject + Stimulus Disjoint)
                        |
                        v
        data/splits/<dataset>/
           ├── loso.parquet
           ├── lso.parquet
           ├── bi_disjoint.parquet
           └── split_audit.json
                        |
                        v
        src/samav/splits/verifier.py  (assert_no_leakage Gate)
                        |
            +-----------+-----------+
            v                       v
    CLI: samav splits verify   UI: samav ui (02_split_auditor.py)
            |
            v
    GitHub Actions CI + DVC (dev S3) + MLflow (dev)

```

### 2.2 New Files Added to `samav/`

```
samav/
├── configs/
│   └── splits/
│       └── default.yaml                   # Locked seeds, k=5 folds, val_ratio, protocols
├── src/
│   └── samav/
│       ├── cli/
│       │   └── main.py                    # Extended with `samav splits generate/verify`
│       ├── splits/
│       │   ├── __init__.py
│       │   ├── schemas.py                 # Pydantic v2 SplitRow & SplitAuditReport
│       │   ├── generator.py               # Pure NumPy/sklearn LOSO, LSO, Bi-Disjoint engine
│       │   ├── verifier.py                # `assert_no_leakage()` & reproducibility checker
│       │   └── pipeline.py                # Orchestrator: generate -> verify -> DVC/MLflow
│       └── ui/
│           └── pages/
│               └── 02_split_auditor.py    # Page 2: Subject x Stimulus Heatmap & Gate UI
├── tests/
│   ├── test_splits_generator.py           # Tests LOSO, LSO, Bi-Disjoint shapes & determinism
│   └── test_leakage_gate.py               # Proves `assert_no_leakage` catches injected leaks
├── dvc.yaml                               # Adds `splits` stage depending on `manifest.parquet`
└── data/
    └── splits/
        └── deap/                          # Gitignored Parquet outputs tracked by DVC

```

## 3. Functional Requirements

### FR-1: Immutable Split Manifest Schema (`schemas.py`)

* Every generated split file (`loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`) stores a compact long-format table validated by **Pydantic v2**:

| Column | Type | Description | 
| ----- | ----- | ----- | 
| `protocol` | `str` | `"loso"`, `"lso"`, or `"bi_disjoint"` | 
| `fold_id` | `int` | Zero-indexed fold identifier (`0..k-1`) | 
| `window_id` | `int` | Foreign key matching `manifest.parquet` | 
| `role` | `str` | `"train"`, `"val"`, `"test"`, or `"excluded"` (Bi-Disjoint buffer) | 

* **Zero copy of signals or labels:** Split files store only integer `window_id` pointers (`< 500 KB` each) and join cleanly with `manifest.parquet` at load time.

* **Audit-Only Isolation:** The split engine must **never** read `audit_*` concordance columns when assigning folds.

### FR-2: Deterministic Leak-Free Split Protocols (`generator.py`)

All protocols use the locked global seed from `configs/splits/default.yaml` (`seed: 42`) and guarantee that windows from the same `(subject_id, trial_idx)` stay together.

1. **LOSO (`loso.parquet`):**

   * Default: $k=5$ Subject-Disjoint folds (with Hydra toggle `loso_folds: 32` for full 32-fold leave-one-out).

   * For each fold, $1$ subject group is `test`, $1$ disjoint subject group from the remaining pool is `val`, and the rest are `train`.

2. **LSO (`lso.parquet`):**

   * Default: $k=5$ Stimulus-Disjoint folds grouped by canonical `stimulus_id` ($8$ unseen clips per test fold on DEAP).

   * For each fold, $1$ stimulus group is `test`, $1$ disjoint stimulus group from the remaining pool is `val`, and the rest are `train`.

3. **Bi-Disjoint (`bi_disjoint.parquet`):**

   * Partitions subjects into $k=5$ disjoint groups $S_0 \dots S_{k-1}$ and stimuli into $k=5$ disjoint groups $M_0 \dots M_{k-1}$.

   * For each fold $f \in \{0 \dots k-1\}$:

     * **`test`:** $(s \in S_f) \land (m \in M_f)$ ($\sim 4\%$ of trials per fold; pooled across $5$ folds for Gate 1 bootstrap).

     * **`excluded`:** $(s \in S_f) \oplus (m \in M_f)$ (cross-strip buffer that shares either a test subject or a test stimulus—strictly excluded from training and validation).

     * **`val`:** $(s \in S_{(f+1)\bmod k}) \land (m \in M_{(f+1)\bmod k})$ (strictly disjoint from both `train` and `test`).

     * **`train`:** All remaining subjects and stimuli disjoint from both `test` and `val`.

   * Optional Hydra flag `bi_disjoint_mode: "full_grid"` supports all $k \times k = 25$ pairs when $100\%$ out-of-fold coverage is desired.

### FR-3: Automated Leakage Gate (`verifier.py` — `assert_no_leakage`)

Implement `assert_no_leakage(manifest_df, split_df, protocol)` which raises a descriptive `LeakageError` if **any** invariant fails:

1. **Window Disjointness:** No `window_id` appears in more than one active role (`train`, `val`, `test`) within a fold.

2. **Trial Integrity:** No `(subject_id, trial_idx)` pair crosses `train`, `val`, or `test`.

3. **Protocol Disjointness:**

   * `loso`: `set(train.subject_id) ∩ set(test.subject_id) == ∅` (and same for `val` vs `test`, `train` vs `val`).

   * `lso`: `set(train.stimulus_id) ∩ set(test.stimulus_id) == ∅` (and same for `val` vs `test`, `train` vs `val`).

   * `bi_disjoint`: Both `subject_id` AND `stimulus_id` intersections across `train`, `val`, and `test` are strictly `∅`.

4. **Non-Empty Folds:** Every fold has non-empty `train`, `val`, and `test` sets containing both binary classes (`0` and `1`) for Valence and Arousal.

5. **Reproducibility Hash:** Computes a deterministic **SHA-256** digest of the sorted split table and records it in `split_audit.json`.

### FR-4: Unified CLI Extension (`samav splits ...`)

Extend `src/samav/cli/main.py` with two intuitive commands:

1. **`uv run samav splits generate deap`**

   * Reads `data/processed/deap/manifest.parquet`, generates `loso.parquet`, `lso.parquet`, and `bi_disjoint.parquet`, runs `assert_no_leakage` on every protocol, writes `split_audit.json`, and logs split hashes and fold stats to `dev` **MLflow** (supports `--skip-cloud` for offline runs).

2. **`uv run samav splits verify deap`**

   * Read-only verification command. Runs `assert_no_leakage` across all split files, prints a **Rich** summary table (protocol, fold count, train/val/test window counts, overlap count = `0`, SHA-256 hash), and exits with code `0` (pass) or `1` (fail).

### FR-5: SAMAV Workbench UI — Page 2 (`02_split_auditor.py`)

Drop `src/samav/ui/pages/02_split_auditor.py` into the **Streamlit** Workbench created in `P1-S03` (zero business logic in UI code):

1. **Leakage Gate Banner:** Green/Red status cards for `LOSO`, `LSO`, and `Bi-Disjoint` showing `0` Window Leaks, `0` Trial Leaks, `0` Subject/Stimulus Leaks, and the deterministic **SHA-256** hash.

2. **1-Click Trigger (Sidebar):** Select dataset (`deap`, etc.) and click **Generate & Verify Splits** to refresh artifacts live.

3. **Interactive Subject $\times$ Stimulus Heatmap (Plotly):** Select protocol and `fold_id` to render a $32 \times 40$ grid colored by role (`Train`, `Val`, `Test`, `Excluded`). Users can visually confirm at a glance that no row (subject) or column (stimulus) crosses into `Test`.

4. **Class-Balance Audit Chart:** Grouped bar chart comparing Valence, Arousal, and 4-Quadrant proportions across `train`, `val`, and `test` for the selected fold.

## 4. Foundational MLOps and CI/CD Hooks

* **DVC Stage (`dvc.yaml`):** Adds a `splits` stage taking `data/processed/deap/manifest.parquet` and `configs/splits/default.yaml` as dependencies and outputting `data/splits/deap/` to the `dev` encrypted S3 remote.

* **MLflow Pre-Registration:** Logs `split_sha256`, `protocol`, `k_folds`, `seed`, and `split_audit.json` to `dev` **MLflow** so every downstream model (`P1-S06`, `P1-S11`) links directly to its exact frozen split hash.

* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds two mandatory PR gate tests using the 4-subject synthetic fixture from `P1-S03`:

  1. `test_splits_generator.py`: Runs `samav splits generate` + `samav splits verify` on synthetic DEAP and asserts exit code `0` and identical hashes across two repeated runs.

  2. `test_leakage_gate.py`: Intentionally injects (a) a shared `window_id`, (b) a split trial, (c) a leaked `subject_id` in LOSO/Bi-Disjoint, and (d) a leaked `stimulus_id` in LSO/Bi-Disjoint—and asserts `assert_no_leakage` **fails loudly** (`LeakageError`) in all four cases.

## 5. Technology Stack (Scoped to P1-S04)

| Tool / Library | Target Version | Dependency Group | Role in P1-S04 | 
| ----- | ----- | ----- | ----- | 
| **NumPy, Pandas, PyArrow** | Latest stable | Core | Fast deterministic fold assignment and `< 500 KB` Parquet I/O. | 
| **scikit-learn** | Latest stable | Core | Group-based fold partitioning (`GroupKFold`). | 
| **Pydantic** | `>= 2.14` (strict v2) | Core | Validates split schemas and `split_audit.json`. | 
| **Hydra** | `>= 1.3.8` | Core | Locks split seed, fold count (`k=5`), and protocol settings. | 
| **Typer & Rich** | Latest stable | Core | Extends `samav` CLI with `splits generate` and `splits verify`. | 
| **Streamlit & Plotly** | `>= 1.40` / `>= 5.24` | `ui` (optional) | Renders `02_split_auditor.py` Subject $\times$ Stimulus heatmaps. | 
| **Pytest** | `>= 8.x` | `dev` | Runs positive and negative leakage-injection tests in CI. | 

## 6. Verification and Acceptance Criteria (Definition of Done)

`P1-S04` is complete when **all** seven criteria below pass:

* \[ \] **One-Command Generation & Verification:** `uv run samav splits generate deap --skip-cloud` and `uv run samav splits verify deap` complete cleanly with exit code `0`.

* \[ \] **Zero Leakage Proven:** `assert_no_leakage` passes $100\%$ on `loso.parquet`, `lso.parquet`, and `bi_disjoint.parquet`.

* \[ \] **Negative Tests Catch Cheating:** `tests/test_leakage_gate.py` proves that injected window, trial, subject, and stimulus leaks each trigger `LeakageError`.

* \[ \] **Deterministic Reproducibility:** Running `samav splits generate deap` twice produces identical **SHA-256** hashes in `split_audit.json`.

* \[ \] **DVC & MLflow Logged:** `data/splits/deap/` is tracked in `dvc.yaml`, pushed to `dev` S3, and its split hashes are logged in `dev` **MLflow**.

* \[ \] **Workbench UI Verified:** `uv run samav ui` displays `02_split_auditor.py` with green gate cards, an interactive Subject $\times$ Stimulus heatmap showing clean disjoint blocks, and balanced fold charts.

* \[ \] **CI Green:** GitHub Actions passes `test_splits_generator.py` and `test_leakage_gate.py` on every **PR** with zero AWS credentials.

## 7. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S04 | 
| ----- | ----- | ----- | 
| **Validation Peeking (`V_K` Leakage)** | Selecting checkpoints on the test set inflates scores by $6\text{--}10\%$. | Every fold carves a strictly disjoint `val` split from the training pool, never touching `test`. | 
| **Bi-Disjoint Cross-Strip Leakage** | Leaving subjects or stimuli from the test block inside `train` breaks Bi-Disjoint validity. | Explicitly label cross-strip rows as `excluded` and assert zero intersection in `assert_no_leakage`. | 
| **Split Drift Across Models** | Classical baselines (`P1-S06`) and Teacher (`P1-S11`) evaluated on different folds invalidate Gate 1. | Freeze split Parquet files in **DVC** and log their **SHA-256** hashes in **MLflow**. | 
| **Heavy External Coupling** | Pulling full `LibEER` repo breaks lightweight CI and couples splits to PyTorch. | Implement LibEER-compatible protocols in pure NumPy/scikit-learn over `manifest.parquet`. | 

## 8. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition | 
| ----- | ----- | 
| **AWS** | **Amazon Web Services** — cloud platform hosting SAMAV's encrypted S3 storage and MLflow tracking. | 
| **Bi-Disjoint** | Evaluation split where test folds contain **both** unseen subjects and unseen stimuli simultaneously. | 
| **CI** | **Continuous Integration** — automated linting and testing run on every pull request. | 
| **CLI** | **Command-Line Interface** — terminal commands (`samav splits ...`) used to generate and verify splits. | 
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset. | 
| **DoD** | **Definition of Done** — checklist of testable criteria required to close a feature story. | 
| **DVC** | **Data Version Control** — tool that versions split manifests in S3 outside Git. | 
| **FR** | **Functional Requirement** — specific capability or behavior a feature must deliver. | 
| **JSON** | **JavaScript Object Notation** — structured text format used for `split_audit.json`. | 
| **KB** | **Kilobyte** — unit of digital storage size. | 
| **LibEER** | Open-source EEG benchmark standard whose leak-free split protocols SAMAV implements cleanly. | 
| **LOSO** | **Leave-One-Subject-Out** — subject-disjoint evaluation testing generalization to unseen people. | 
| **LSO** | **Leave-Stimulus-Out** — evaluation protocol testing generalization to unseen video clips. | 
| **MAHNOB-HCI** | **Multimodal Database for Affect Recognition** — SAMAV's secondary paired dataset (`P1-S14`). | 
| **MLOps** | **Machine Learning Operations** — automated practices for data lineage, tracking, and validation gates. | 
| **PR** | **Pull Request** — proposed code change reviewed and tested by CI before merging. | 
| **S3** | **Simple Storage Service** — AWS object storage hosting versioned datasets and split manifests. | 
| **SAMAV** | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system. | 
| **SHA-256** | **Secure Hash Algorithm (256-bit)** — cryptographic fingerprint verifying exact split reproducibility. | 
| **UI** | **User Interface** — browser-based SAMAV Workbench built with Streamlit and Plotly. | 
| **WESAD** | **Wearable Stress and Affect Detection** — public wearable dataset used in Phase 4 calibration. | 
| **YAML** | **YAML Ain't Markup Language** — human-readable configuration format used by Hydra and DVC. | 
| $V_K$ | **Validation-Selected Checkpoint** — best epoch selected strictly on the disjoint `val` split. | 
