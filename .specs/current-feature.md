---
title: "SAMAV Feature Spec P1-S05: Track A vs. Track B Leakage Verification"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S05"
version: "0.1"
status: Ready for Implementation
date: 2026-12-16
tags:
  - SAMAV
  - phase-1
  - R1-1
  - feature-spec
  - P1-S05
  - leakage-audit
  - MLOps
  - streamlit
aliases:
  - P1-S05 Spec
  - SAMAV P1-S05 Track A vs Track B
---

# Feature Spec P1-S05: Track A vs. Track B Leakage Verification

> [!abstract] Feature Summary
> This specification defines **P1-S05**, the fifth story of **SAMAV Phase 1 (R1.1)**. It runs a fast, side-by-side audit comparing a **leaky segment-level split (Track A)**—common in published **DEAP** papers—against **P1-S04's clean Bi-Disjoint split (Track B)**. It proves two things automatically: (1) SAMAV's `assert_no_leakage` gate catches Track A immediately, and (2) Track A artificially inflates accuracy via trial memorization. Results are verifiable in one command via the `samav` **CLI** and visually on Page 3 of the **SAMAV Workbench** (**Streamlit** + **Plotly**).

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S05` |
| **Phase / Release** | Phase 1 / R1.1 (Classical Baseline & Day-0 MLOps Spine) |
| **Dependencies** | `P1-S03` (DEAP Canonicalization), `P1-S04` (Leak-Free Split Engine & `assert_no_leakage`) |
| **Unblocks** | `P1-S06` (Classical Baselines — establishes empirical proof of leak-free harness before baseline freezing) |

---

## 1. Objective and Scope

### 1.1 Objective
Prove empirically that SAMAV's evaluation harness detects and blocks segment-level data leakage. Show clearly how much accuracy is artificially inflated when overlapping windows from the same trial leak across train and test sets.

### 1.2 Design Validation (Fast CPU Probe, Zero Coupling)
> [!tip] Architecture Decision
> `P1-S05` does **not** wait for heavy **MNE-Python** or **pyRiemann** feature pipelines (those belong in `P1-S06`). Instead, it uses a tiny, deterministic **CPU probe** (per-channel log-variance & spectral band-power summary + `StandardScaler` fit on train only + `LogisticRegression`). This runs end-to-end in **under 30 seconds** on a laptop or **CI** runner, keeping `src/samav/audit/` completely decoupled from downstream modeling code.

### 1.3 In Scope (P1-S05)
* **Isolated Track A Generator (Audit-Only):** A quarantined random segment-level `StratifiedKFold` ($k=5$) splitter that ignores `subject_id` and `trial_idx`, mimicking the leaky protocol found in $87\%$ of DEAP papers.
* **Track B Consumer:** Reads the frozen `data/splits/deap/bi_disjoint.parquet` directly from `P1-S04`.
* **Fast CPU Probe Evaluator:** Runs the exact same lightweight feature extractor and classifier on Track A and Track B for both **Valence** and **Arousal**.
* **Automated Gate + Inflation Audit:**
  1. Verifies `assert_no_leakage` **fails loudly** on Track A and **passes** on Track B.
  2. Measures the **Leakage Inflation Gap**:
     $$\Delta \text{Acc} = \text{Acc}_{\text{Track A}} - \text{Acc}_{\text{Track B}}, \qquad \Delta \text{AUROC} = \text{AUROC}_{\text{Track A}} - \text{AUROC}_{\text{Track B}}$$
* **Unified CLI Extension (`samav audit ...`):** One-command `samav audit leakage deap` and `samav audit verify deap`.
* **SAMAV Workbench Page 3 (`03_leakage_audit.py`):** Side-by-side Track A vs. Track B metric charts, inflation gap cards, and red/green gate verdicts.
* **MLflow & CI Integration:** Logs `track_ab_report.json` and inflation deltas to `dev` **MLflow**, and runs an offline synthetic audit in **GitHub Actions CI**.

### 1.4 Out of Scope (Deferred to Later Stories)
* Full classical baselines (**rPSD**, **DE**, Riemannian covariance, **NeuroKit2** HRV/EDA features, and **LightGBM**) (`P1-S06`).
* Paired subject-level bootstrap 95% confidence intervals (`P1-S12`).
* Cross-dataset auditing on **MAHNOB-HCI** (`P1-S14`, though the audit engine will accept any canonical dataset automatically).

---

## 2. Modular Architecture and Repository Additions

### 2.1 High-Level Data Flow
```
  data/processed/<dataset>/signals/*.npz + manifest.parquet (P1-S03)
  data/splits/<dataset>/bi_disjoint.parquet                 (P1-S04)
                        |
                        v  (Hydra Config: configs/audit/leakage.yaml)
        src/samav/audit/probe.py (Fast CPU Log-Var Feature Probe)
                        |
          +-------------+-------------+
          v                           v
    Track A (Quarantined)       Track B (Frozen P1-S04)
    Random Window Split         Bi-Disjoint Split
    -> assert_no_leakage: FAIL  -> assert_no_leakage: PASS
    -> Inflated Acc / AUROC     -> Honest Generalization Acc / AUROC
          |                           |
          +-------------+-------------+
                        v
        data/audits/<dataset>/track_ab_report.json
                        |
          +-------------+-------------+
          v                           v
  CLI: samav audit verify      UI: samav ui (03_leakage_audit.py)
          |
          v
  GitHub Actions CI + MLflow (dev)
```

### 2.2 New Files Added to `samav/`
```
samav/
├── configs/
│   └── audit/
│       └── leakage.yaml                   # Probe settings, k=5, seed=42, min inflation checks
├── src/
│   └── samav/
│       ├── cli/
│       │   └── main.py                    # Extended with `samav audit leakage/verify`
│       ├── audit/
│       │   ├── __init__.py
│       │   ├── schemas.py                 # Pydantic v2 TrackMetrics & TrackABReport
│       │   ├── leaky_split.py             # Quarantined Track A splitter (NEVER used in training)
│       │   ├── probe.py                   # Fast CPU feature extractor & fold-local classifier
│       │   └── pipeline.py                # Orchestrator: run Track A & B -> verify -> MLflow
│       └── ui/
│           └── pages/
│               └── 03_leakage_audit.py    # Page 3: Track A vs. Track B Comparison UI
├── tests/
│   └── test_track_ab_audit.py             # Offline synthetic test verifying gate & inflation gap
└── data/
    └── audits/
        └── deap/                          # Gitignored JSON audit reports (logged to MLflow)
```

---

## 3. Functional Requirements

### FR-1: Quarantined Track A Splitter (`leaky_split.py`)
* Generate a $k=5$ random window-level split (`StratifiedKFold` on `valence_bin`, `shuffle=True`, `random_state=42`) directly over `window_id` rows, deliberately ignoring `subject_id`, `stimulus_id`, and `trial_idx`.
* **Hard Quarantine Rule:** Never write Track A splits into `data/splits/` and never expose Track A inside `src/samav/splits/`. Keep it strictly in memory inside `src/samav/audit/leaky_split.py` so no training script can accidentally consume it.

### FR-2: Fast, Leak-Clean CPU Probe (`probe.py`)
* Extract compact, deterministic features per `window_id` from `signals/*.npz` (`[start_sample:end_sample]`):
  * Per-channel log-variance ($34$ features: $32$ EEG + $1$ EDA + $1$ PPG).
  * Per-channel mean absolute first difference ($34$ features).
  * Total: $68$ lightweight numerical features per window, computed in seconds with pure **NumPy**.
* Fit `StandardScaler` and `LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)` strictly on each fold's `train` set and score on `test` for both `valence_bin` and `arousal_bin`.
* Compute **Accuracy**, **Macro-F1**, and **AUROC** pooled across all test folds for both Track A and Track B.

### FR-3: Dual Verification Contract (`pipeline.py` & `schemas.py`)
Write `data/audits/<dataset>/track_ab_report.json` validated by **Pydantic v2** containing:
1. **Gate Verdict:**
   * `track_a_gate_caught_leak: bool` — must be `True` (`assert_no_leakage` raises `LeakageError` on Track A).
   * `track_b_gate_passed: bool` — must be `True` (`assert_no_leakage` passes cleanly on Track B).
2. **Side-by-Side Metrics (Valence & Arousal):**
   * `track_a`: `accuracy`, `macro_f1`, `auroc`, `n_test_windows`.
   * `track_b`: `accuracy`, `macro_f1`, `auroc`, `n_test_windows`.
3. **Leakage Inflation Gap:**
   * `delta_accuracy_valence`, `delta_auroc_valence`, `delta_accuracy_arousal`, `delta_auroc_arousal`.
   * `leakage_inflation_detected: bool` — `True` when $\Delta \text{Acc} > 0.05$ on at least one target.

### FR-4: Unified CLI Extension (`samav audit ...`)
Extend `src/samav/cli/main.py` with two simple commands:
1. **`uv run samav audit leakage deap`**
   * Runs Track A and Track B side by side, verifies `assert_no_leakage` verdicts, writes `data/audits/deap/track_ab_report.json`, logs all metrics and the JSON artifact to `dev` **MLflow** (supports `--skip-cloud`), and prints a **Rich** comparison table.
2. **`uv run samav audit verify deap`**
   * Read-only verification command. Validates `track_ab_report.json` against Pydantic, asserts `track_a_gate_caught_leak == True`, `track_b_gate_passed == True`, and `leakage_inflation_detected == True`, and exits with code `0` (pass) or `1` (fail).

### FR-5: SAMAV Workbench UI — Page 3 (`03_leakage_audit.py`)
Drop `src/samav/ui/pages/03_leakage_audit.py` into the **Streamlit** Workbench (zero business logic in UI code):
1. **Gate Verdict Banner:**
   * Red badge for **Track A (Leaky Segment Split)** showing the exact `LeakageError` reason caught by `assert_no_leakage`.
   * Green badge for **Track B (Bi-Disjoint Split)** confirming `0` subject, stimulus, or trial leaks.
2. **1-Click Trigger (Sidebar):** Select dataset (`deap`, etc.) and click **Run Track A vs. Track B Audit** to execute live.
3. **Inflation Gap KPI Cards:** Highlight $\Delta \text{Acc}$ and $\Delta \text{AUROC}$ for Valence and Arousal (e.g., `+24.3% Artificial Leakage Inflation`).
4. **Side-by-Side Comparison Charts (Plotly):** Grouped bar charts comparing Track A vs. Track B across **Accuracy**, **Macro-F1**, and **AUROC** for Valence and Arousal.

---

## 4. Foundational MLOps and CI/CD Hooks

* **MLflow Logging:** Logs `track_a_*`, `track_b_*`, `delta_*` metrics, `bi_disjoint` split **SHA-256** hash, Git **SHA**, and `track_ab_report.json` to `dev` **MLflow** under experiment `samav-leakage-audit`.
* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds `tests/test_track_ab_audit.py`:
  * Uses the 4-subject synthetic DEAP fixture (where windows within the same trial share a trial-specific signal offset, mimicking real physiological autocorrelation).
  * Runs `samav audit leakage deap --skip-cloud` and `samav audit verify deap`.
  * Asserts exit code `0`, `track_a_gate_caught_leak == True`, `track_b_gate_passed == True`, and `delta_accuracy_valence > 0.05`.

---

## 5. Technology Stack (Scoped to P1-S05)

| Tool / Library | Target Version | Dependency Group | Role in P1-S05 |
| :--- | :--- | :--- | :--- |
| **NumPy & scikit-learn** | Latest stable | Core | Fast CPU log-variance probe, `StandardScaler`, and `LogisticRegression`. |
| **Pydantic** | `>= 2.14` (strict v2) | Core | Validates `track_ab_report.json` audit schema. |
| **Hydra** | `>= 1.3.8` | Core | Locks probe seed, fold count, and inflation thresholds. |
| **Typer & Rich** | Latest stable | Core | Extends `samav` CLI with `audit leakage` and `audit verify`. |
| **MLflow** | `>= 3.18.0` | `mlops` | Logs Track A vs. Track B comparison runs and JSON reports. |
| **Streamlit & Plotly** | `>= 1.40` / `>= 5.24` | `ui` (optional) | Renders `03_leakage_audit.py` comparison charts and gate verdicts. |
| **Pytest** | `>= 8.x` | `dev` | Runs offline synthetic Track A/B verification in CI. |

---

## 6. Verification and Acceptance Criteria (Definition of Done)

`P1-S05` is complete when **all** six criteria below pass:

* [ ] **One-Command Audit & Verify:** `uv run samav audit leakage deap --skip-cloud` and `uv run samav audit verify deap` complete cleanly with exit code `0`.
* [ ] **Gate Catches Track A, Passes Track B:** `track_ab_report.json` confirms `track_a_gate_caught_leak == True` and `track_b_gate_passed == True`.
* [ ] **Empirical Inflation Proven:** Track A significantly outperforms Track B ($\Delta \text{Acc} > 0.05$) on both real DEAP and the autocorrelated synthetic fixture, proving segment leakage inflates scores.
* [ ] **Strict Quarantine Verified:** No Track A split files exist under `data/splits/`, and `src/samav/splits/` has zero references to `leaky_split.py`.
* [ ] **MLflow & Workbench UI Verified:** Audit metrics appear in `dev` **MLflow**, and `uv run samav ui` renders `03_leakage_audit.py` with gate badges, inflation KPI cards, and side-by-side Plotly charts.
* [ ] **CI Green:** GitHub Actions passes `tests/test_track_ab_audit.py` offline with zero AWS credentials.

---

## 7. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S05 |
| :--- | :--- | :--- |
| **Accidental Use of Track A in Training** | Reintroduces the exact $87\%$ DEAP leakage bug into SAMAV models. | Quarantine `leaky_split.py` inside `src/samav/audit/` and never write Track A splits to `data/splits/`. |
| **Slow Audit Execution** | Heavy feature extraction slows down CI and developer iteration. | Use a pure-NumPy 68-feature CPU probe that runs in $< 30\text{ s}$. |
| **Synthetic Fixture Lacks Autocorrelation** | Pure white-noise synthetic data wouldn't show an inflation gap in CI. | Ensure `deap_synthetic.py` embeds a realistic per-trial signal signature so Track A memorizes trials in CI just like real DEAP. |

---

## 8. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition |
| :--- | :--- |
| **AUROC** | **Area Under the Receiver Operating Characteristic Curve** — threshold-free classification score ($0.5$ = random, $1.0$ = perfect). |
| **AWS** | **Amazon Web Services** — cloud platform hosting SAMAV's encrypted S3 storage and MLflow tracking. |
| **Bi-Disjoint** | Clean evaluation split where test folds contain **both** unseen subjects and unseen stimuli simultaneously. |
| **CI** | **Continuous Integration** — automated linting and testing executed on every pull request. |
| **CLI** | **Command-Line Interface** — terminal commands (`samav audit ...`) used to run and verify audits. |
| **CPU** | **Central Processing Unit** — standard computer processor used for fast, zero-GPU audit probes. |
| **DE** | **Differential Entropy** — classical EEG frequency-band feature (implemented in `P1-S06`). |
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset. |
| **DoD** | **Definition of Done** — checklist of testable criteria required to close a feature story. |
| **EDA** | **Electrodermal Activity** — skin electrical conductivity changes driven by sweat gland activity. |
| **EEG** | **Electroencephalography** — scalp sensors measuring electrical brainwave activity. |
| **FR** | **Functional Requirement** — specific capability or behavior a feature must deliver. |
| **HRV** | **Heart Rate Variability** — beat-to-beat timing variation in heart rate. |
| **JSON** | **JavaScript Object Notation** — structured text format used for `track_ab_report.json`. |
| **KPI** | **Key Performance Indicator** — headline metric card displayed in the Workbench UI. |
| **MAHNOB-HCI** | **Multimodal Database for Affect Recognition** — SAMAV's secondary paired dataset (`P1-S14`). |
| **MLOps** | **Machine Learning Operations** — automated practices for data lineage, tracking, and validation gates. |
| **PPG** | **Photoplethysmography** — optical light sensor measuring blood volume pulse. |
| **rPSD** | **Relative Power Spectral Density** — classical EEG frequency-band power feature (implemented in `P1-S06`). |
| **SAMAV** | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system. |
| **SHA / SHA-256** | **Secure Hash Algorithm** — cryptographic fingerprint verifying Git commits and split reproducibility. |
| **Track A / Track B** | Side-by-side audit comparing a leaky segment-level split (Track A) against a clean Bi-Disjoint split (Track B). |
| **UI** | **User Interface** — browser-based SAMAV Workbench built with Streamlit and Plotly. |