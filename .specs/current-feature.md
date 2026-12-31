---
title: "SAMAV Feature Spec P1-S16: Subject-Identity Linear Probe Audit"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S16"
version: "0.3"
status: "Ready for Implementation"
date: 2026-12-31
tags:
  - SAMAV
  - phase-1
  - R1-3
  - feature-spec
  - P1-S16
  - identity-probe
  - linear-probe
  - privacy-audit
  - representation-audit
  - MLOps
  - streamlit
aliases:
  - P1-S16 Spec
  - FS-P1-S16
  - SAMAV P1-S16 Identity Probe Audit
---

# Feature Spec P1-S16: Subject-Identity Linear Probe Audit

> [!abstract] Feature Summary
> This specification defines **P1-S16 (v0.3)**, the fourth story of **SAMAV Release R1.3**. It audits whether the Multimodal Teacher's shared latent representation ($L_T$, exported in `teacher_latents.parquet` by **P1-S11** / **P1-S13** / **P1-S15**) suppresses personal anatomical fingerprints relative to upstream foundation embeddings. Using a $100\%$ pure-NumPy, `torch`/`safetensors`/`scipy`/`sklearn`/`pandas`-free **Trial-Disjoint Closed-Form L2-Ridge Linear Probe** (`src/samav/eval/identity_probe.py`), it decodes `subject_id` across three representation stages on identical protocol-specific out-of-fold `role == "test"` window subsets—**Stage 1: Raw Foundation Embeddings** (`raw_eeg`, `raw_ppg`, `raw_eda`) $\rightarrow$ **Stage 2: Subject-Baseline-Centered Embeddings** (`norm_eeg`, whenever `centered_artifacts_emitted == True`) $\rightarrow$ **Stage 3: Teacher Latents ($L_T$)** (`eeg_only`, `multimodal`, `full_multimodal` across `vk` and `final` checkpoints)—grouping probe folds strictly by `(subject_id, trial_idx)` so zero trials ever cross probe-train and probe-test. Consistent with **P1-S13 (Option 2A)** and **P1-S15 (Option 1A)**, `samav eval identity-probe` exits `0` by default on 4-gate artifact, provenance, zero-leakage, and seeded-recomputation integrity (`report.passed == True`, `--fail-on-gate` default `False`) while stamping explicit representation-hygiene verdicts in `identity_probe_audit.json` for **P1-S17**. It is verifiable via `samav eval identity-probe` / `samav eval verify-identity-probe` and **Page 14 (`14_identity_probe.py`)** in the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S16` |
| **Version** | `0.3` (Spec-reviewed & approved against live `P1-S08`–`P1-S15` schemas & on-disk DEAP/DENS artifacts: locked **Option 1A** checkpoint-deconfounded `lso` relative-suppression gating + diagnostic `0.35` cap + all 3 protocols audited; `SPEC-1`–`SPEC-9` closed) |
| **Phase / Release** | Phase 1 / R1.3 (Multi-Sensor & Cross-Dataset Teacher — DEAP + DENS) |
| **Dependencies** | `P1-S08`/`P1-S09`/`P1-S13` (Raw Embeddings), `P1-S10` (Baseline Normalization), `P1-S11`/`P1-S13`/`P1-S15` (`teacher_latents.parquet` on DEAP & DENS), `P1-S12` (`src/samav/eval/` Layer Isolation & Conventions) |
| **Unblocks** | `P1-S17` (Automated Gate 1 Check & `@champion` Teacher Freeze) |

---

## 1. Solution Validation & Design Decisions

### 1.1 Core Engineering Decisions

Five architectural choices were validated against SAMAV's *"start simple, modular, zero-leakage"* philosophy and live **P1-S08**–**P1-S15** contracts:

1. **Trial-Disjoint Linear Probe CV on Per-Protocol `role == "test"` Subsets (Why LOSO Cannot Be Used for Subject-ID Probing):**
   - *Validation:* A subject-identity classifier cannot be trained on a **LOSO** split because held-out test subjects never appear in the probe's training set (yielding $0\%$ recall on unseen class IDs). Conversely, a random window-level split allows overlapping $30\text{ s}$ windows (`step_sec = 15`) from the *same* $60\text{ s}$ trial to appear in both probe-train and probe-test, inflating accuracy via trivial temporal-overlap memorization. Furthermore, diagonal `bi_disjoint` evaluates a strictly smaller `role == "test"` subset (`1,280` windows across `32` subjects on DEAP; `148` windows across `21` test subjects / `9` $\ge 2$-trial eligible subjects on DENS) than `loso` and `lso` (`5,120` windows on DEAP; `636` windows / `24` $\ge 2$-trial eligible subjects on DENS).
   - *Decision:* Within **each** evaluation protocol (`loso`, `lso`, `bi_disjoint`), extract the exact `role == "test"` `(window_id, subject_id, trial_idx)` pool (verified against `splits/<protocol>.parquet` via `assert_no_leakage`), exclude subjects with `< 2` distinct test trials in that protocol (recording `skipped_low_trial_subjects_by_protocol[protocol]`), build a deterministic seeded **Trial-Disjoint $K_{\text{eff}}$-Fold CV** partition (`K_eff = min(probe_n_folds, max_eligible_trials_in_protocol)`), and reuse **those exact trial-disjoint folds** across Stage 1 (Raw), Stage 2 (Normalized), and Stage 3 (Teacher $L_T$) for that protocol.

2. **$100\%$ Pure-NumPy Closed-Form L2-Ridge Linear Probe (Preserving `src/samav/eval/` Isolation):**
   - *Validation:* Live `tests/test_boundaries.py` and `Solution Specificaiton.md` §6.1 strictly forbid importing `torch`, `safetensors`, `scipy`, `sklearn`, `pandas`, or `samav.teacher` anywhere inside `src/samav/eval/` or `src/samav/cli/eval.py`.
   - *Decision:* Implement a deterministic, closed-form **L2-Regularized Multi-Class Ridge Linear Probe** in `float64` inside `src/samav/eval/identity_probe.py`: within each probe fold $k$, compute probe-train feature mean/std (`ddof=0`, `std = np.maximum(raw_std, probe_zscore_eps)`), append an **unpenalized** `1.0` bias column (`reg[-1, -1] = 0.0` so unequal per-subject trial counts on DENS retain unbiased class priors and `Z_aug^T Z_aug + reg` is strictly positive definite for all `alpha > 0`), solve `(Z_aug^T Z_aug + reg) W = Z_aug^T Y_onehot` via `np.linalg.solve`, and assemble pooled out-of-fold probe-test predictions across all $K_{\text{eff}}$ folds. Runs in $< 1\text{ s}$ on CPU with zero external ML dependencies.

3. **Three-Stage Suppression Trajectory Grounded in Live P1-S10 & P1-S11/13/15 Artifact Contracts:**
   - *Validation:* Live `configs/normalization/default.yaml` and `src/samav/normalization/schemas.py` emit `window_embeddings_centered.parquet` **only** when `apply_subject_baseline_centering == True` (`centered_artifacts_emitted == True`, i.e., `eeg` resting-baseline centroid subtraction), whereas peripheral modalities (`ppg`, `eda`) set `apply_subject_baseline_centering == False` and emit only `fold_stats.parquet` + `normalization_audit.json` (and per-fold diagonal affine scaling prior to the probe's own per-fold z-scoring is mathematically invariant). In addition, live on-disk DEAP Teachers use `eeg_encoder="reve"` while DENS Teachers and `dvc.yaml` use `eeg_encoder="luna"`.
   - *Decision:*
     - Auto-resolve active `(modality, encoder_name)` pairs directly from `teacher_audit.json` (`modality_provenance`) of the evaluated Teacher modes (enforcing controlled-ablation encoder & SHA-256 parity across all modes evaluated in a single run, with optional `--eeg-encoder`, `--ppg-encoder`, `--eda-encoder` CLI assertion flags).
     - **Stage 1 (`stage = "raw"`):** Probe `window_embeddings.parquet` (`emb_0..emb_{D-1}`) for **every active modality** across the evaluated modes (`representation` $\in$ `{"raw_eeg", "raw_ppg", "raw_eda"}`, `checkpoint_type = "none"`).
     - **Stage 2 (`stage = "normalized"`):** Probe `window_embeddings_centered.parquet` (`emb_0..emb_{D-1}`) for every active modality with `norm_audit.centered_artifacts_emitted == True` (`representation = "norm_eeg"`, `checkpoint_type = "none"`), without ever assuming `window_embeddings_centered.parquet` exists for uncentered `ppg` or `eda`.
     - **Stage 3 (`stage = "teacher_latent"`):** Probe `teacher_latents.parquet` (`role == "test"`, `lt_0..lt_{D_L-1}`) for each evaluated Teacher mode (`"eeg_only"`, `"multimodal"`, `"full_multimodal"` on DEAP; `"eeg_only"`, `"multimodal"` on `0`-EDA DENS) $\times$ `checkpoint_type` $\in$ `("vk", "final")`.

4. **Cross-Fold Checkpoint Rotation Confound Transparency (`lso` vs. `loso` / `bi_disjoint`):**
   - *Validation:* Empirical verification on live `data/teacher/deap/*` and `data/teacher/dens/*` revealed a structural property of pooled `role == "test"` OOF latents:
     - Under **`loso`** and diagonal **`bi_disjoint`**, every test window of subject $s$ is generated by **one single fold checkpoint $M_{f(s)}$** (`fold_id` is deterministic from `subject_id`), whereas independently trained fold MLPs $M_0, \dots, M_{K-1}$ do not share an aligned internal $128$-D coordinate basis (`lt_0..lt_127`). Pooling `role == "test"` latents across folds therefore injects a $K$-way fold-checkpoint signature collinear with `subject_id` (on DENS: `loso` $L_T$ `0.8489–0.9433` vs. `raw_eeg` `0.8017`, whereas checkpoint-deconfounded **`lso`** $L_T$ drops to **`0.3040–0.3455`**, a **$+45.6\text{ to }+49.8\text{ pp}$** reduction!).
     - Under **`lso`**, stimuli are held out rather than subjects, so **every subject's test trials span all $K$ fold checkpoints**, eliminating subject-to-checkpoint collinearity while keeping $100\%$ out-of-fold test evaluation (on DEAP `lso`: `raw_eeg = 1.0000` $\rightarrow$ `eeg_only/final = 0.7850` $\rightarrow$ `multimodal/final = 0.7521` $\rightarrow$ `full_multimodal/final = 0.6320`, up to **$+36.80\text{ pp}$** suppression!).
   - *Decision:* Persist all three protocols (`loso`, `lso`, `bi_disjoint`) in `probe_metrics.parquet` and `per_subject_recall.parquet`, stamp each `teacher_latent` row with `has_cross_fold_ckpt_confound: bool` (`True` when each eligible subject's OOF test windows originate from a single `fold_id`, `False` when subjects span multiple `fold_id`s as in `lso`), and surface this distinction explicitly in CLI tables and Page 14 (with `identity_probe_overall_passed` gated on checkpoint-deconfounded `lso` relative suppression per locked **Option 1A** in §2).

5. **Diagnostic Integrity-First CLI Exit Policy (Consistent With P1-S13 Option 2A & P1-S15 Option 1A):**
   - *Decision:* `samav eval identity-probe` exits `0` by default when 4-gate artifact, provenance, zero-leakage, and recomputation integrity passes (`report.passed == True`), with opt-in `--fail-on-gate` (`default = False`) exiting `1` if `report.identity_probe_overall_passed` is `False`.

---

## 2. Locked Gating Policy & Empirical Rationale (`SPEC-1` / `OQ-1` Resolved)

Per spec review (`2026-12-31`) and empirical verification against live `data/teacher/{deap,dens}/*` artifacts, `Phase 1 Implementation Plan.md` §3.3, and `P1-S13` (`Option 2A`) / `P1-S15` (`Option 1A`) conventions, **Option 1A** is locked:

| Decision Area | Locked Choice (Option 1A) | Rationale & Empirical Verification |
| :--- | :--- | :--- |
| **Audited Protocol & Checkpoint Scope** | Compute and persist **all 3 protocols** (`loso`, `lso`, `bi_disjoint`) and **both checkpoints** (`vk`, `final`) in `probe_metrics.parquet` and `per_subject_recall.parquet`, stamping each Stage 3 row with `has_cross_fold_ckpt_confound: bool`. | Preserves full scientific visibility across all evaluation splits while flagging single-fold checkpoint collinearity (`loso`, diagonal `bi_disjoint`) explicitly in artifacts, CLI output, and Page 14. |
| **Default Gating Protocol (`probe_gating_protocols`)** | Default `probe_gating_protocols: ["lso"]` in `configs/eval/identity_probe.yaml` (`EvalConfig.probe_gating_protocols = ("lso",)`). | Under `loso` and diagonal `bi_disjoint`, every test window of subject $s$ comes from a single independently trained fold MLP $M_{f(s)}$ whose $128$-D basis is unaligned across folds (injecting fold-checkpoint collinearity that inflates DENS `loso` $L_T$ to `0.8489–0.9433` vs. `raw_eeg = 0.8017`). Under **`lso`**, every subject's test trials span all $K$ fold checkpoints, making `lso` the sole checkpoint-deconfounded OOF protocol. |
| **Primary Gating Rollup vs. Diagnostic Cap (`identity_probe_overall_passed`)** | Default `probe_min_suppression_delta: 0.0`, `probe_max_latent_balanced_acc: 0.35`, and `probe_require_below_cap: false`. Evaluate gating slices across candidate multimodal Teacher modes in `evaluated_modes` (`("multimodal", "full_multimodal")` when present; `("eeg_only",)` only when `evaluated_modes == ("eeg_only",)`) $\times$ `probe_gating_protocols` $\times$ `gating_checkpoints`:<br>- `suppression_vs_raw_passed`: all gated slices satisfy `suppression_vs_raw_eeg > probe_min_suppression_delta`<br>- `latent_id_below_cap_passed`: all gated slices satisfy `balanced_acc <= probe_max_latent_balanced_acc` (diagnostic)<br>- `identity_probe_overall_passed = suppression_vs_raw_passed and (not probe_require_below_cap or latent_id_below_cap_passed)` | Directly matches `Phase 1 Implementation Plan.md` §3.3 (*"confirms baseline normalization reduces subject-ID accuracy in $L_T$ without hurting emotion scores"*). Without out-of-scope adversarial subject-unlearning (§3.3), live DEAP `lso` $L_T$ achieves `+9.86 to +36.80 pp` relative suppression (`1.0000 -> 0.6320–0.9014`, passing relative suppression while `0/6` slices fall `<= 0.35`) and live DENS `lso` $L_T$ achieves `+45.62 to +49.77 pp` suppression (`0.8017 -> 0.3040–0.3455`, passing both relative suppression and `<= 0.35`). Keeping `probe_gating_protocols` and `probe_require_below_cap` configurable in `EvalConfig` allows stricter overrides without schema churn. |
| **CLI / CI Exit Policy** | `samav eval identity-probe` exits `0` by default on 4-gate artifact/provenance/zero-leakage/recomputation integrity (`report.passed == True`), with opt-in `--fail-on-gate` (`default = False`) exiting `1` if `identity_probe_overall_passed == False`. | Consistent with `P1-S13` (`Option 2A`) and `P1-S15` (`Option 1A`); prevents synthetic `--subjects 4` (`chance = 0.25`) CI smokes from failing as software errors while enabling strict Gate 1 enforcement in `P1-S17`. |

**Empirical Evidence From Live Workspace Artifacts (`data/teacher/{deap,dens}/*`):**

| Dataset (Active Encoders) | Protocol (`role=="test"`) | Eligible Subj / Win (Chance $1/N$) | Stage 1: Raw (`eeg` / `ppg` / `eda`) | Stage 2: Centered `norm_eeg` | Stage 3: Teacher $L_T$ `vk` (`eeg` / `mm` / `fmm`) | Stage 3: Teacher $L_T$ `final` (`eeg` / `mm` / `fmm`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DEAP** (`reve`, `normwear2`, `edamame`) | `lso` *(deconfounded — gated)* | `32` / `5,120` (`3.13%`) | `1.0000` / `0.9369` / `0.2055` | `1.0000` | `0.8885` / `0.9014` / `0.8260` | **`0.7850` / `0.7521` / `0.6320`** (`+21.5` to `+36.8 pp` vs. Raw EEG) |
| **DEAP** (`reve`, `normwear2`, `edamame`) | `loso` *(1 fold/subj — audited)* | `32` / `5,120` (`3.13%`) | `1.0000` / `0.9369` / `0.2055` | `1.0000` | `0.9783` / `0.9859` / `0.9742` | `0.9824` / `0.9797` / `0.9467` (`+1.8` to `+5.3 pp` vs. Raw EEG) |
| **DEAP** (`reve`, `normwear2`, `edamame`) | `bi_disjoint` *(1 fold/subj — audited)* | `32` / `1,280` (`3.13%`) | `1.0000` / `0.9414` / `0.2336` | `1.0000` | `0.9703` / `0.9859` / `0.9695` | `0.9680` / `0.9781` / `0.9344` (`+2.2` to `+6.6 pp` vs. Raw EEG) |
| **DENS** (`luna`, `normwear2`) | `lso` *(deconfounded — gated)* | `24` / `624` (`4.17%`) | `0.8017` / `0.9259` / `—` | `0.9370` | **`0.3399` / `0.3455` / `—`** | **`0.3352` / `0.3040` / `—`** (`+45.6` to `+49.8 pp` vs. Raw EEG; `< 0.35`) |
| **DENS** (`luna`, `normwear2`) | `loso` *(1 fold/subj — audited)* | `24` / `624` (`4.17%`) | `0.8017` / `0.9259` / `—` | `0.9370` | `0.9312` / `0.8836` / `—` | `0.9433` / `0.8489` / `—` (`-14.2` to `-4.7 pp` vs. Raw EEG) |
| **DENS** (`luna`, `normwear2`) | `bi_disjoint` *(1 fold/subj — audited)* | `9` / `100` (`11.11%`) | `0.8565` / `0.9306` / `—` | `0.9259` | `0.9444` / `0.9583` / `—` | `0.9074` / `0.9676` / `—` (`-11.1` to `-5.1 pp` vs. Raw EEG) |

---

## 3. Objective and Scope

### 3.1 Objective
Quantify subject-identity decodability in SAMAV's Multimodal Teacher latent space ($L_T$) relative to upstream raw and resting-centered foundation embeddings using a leak-free, trial-disjoint pure-NumPy linear probe across DEAP and DENS, producing cryptographically verified representation-hygiene artifacts for **P1-S17 (Gate 1 Freeze)**.

### 3.2 In Scope (P1-S16)
- **Configuration & Schema Extensions (`src/samav/config/schema.py`, `configs/eval/identity_probe.yaml`, `src/samav/eval/schemas.py`):**
  - Add bounded defaulted `probe_*` fields to `EvalConfig` (`probe_subdir: "eval/identity_probe"`, `synthetic_probe_subdir: "synthetic/eval/identity_probe"`, `probe_n_folds: 5`, `probe_ridge_alpha: 10.0`, `probe_zscore_eps: 1e-6`, `probe_min_suppression_delta: 0.0`, `probe_max_latent_balanced_acc: 0.35`, `probe_gating_protocols: ("lso",)`, `probe_require_below_cap: False`; keeping flattened `SamavConfig` at `321 / 384` `MAX_RUN_PARAMS` with `63` slots of headroom).
  - Exclude both `transfer_*` and `probe_*` in `compute_eval_config_hash()` (`src/samav/eval/verifier.py`) so all existing `data/eval/{deap,dens}/*` and `data/eval/transfer/*` caches stay $100\%$ bit-identical, and compute a dedicated `compute_probe_config_hash()`.
  - Add `configs/eval/identity_probe.yaml` inheriting `defaults: [/eval/default@_here_, _self_]`.
  - Add `IdentityProbeStage`, `IdentityProbeModesChoice`, `IdentityProbeModalityProvenance`, `IdentityProbeMetricRow`, `PerSubjectRecallRow`, `IdentityProbeSummary`, `IdentityProbeAuditReport`, `IdentityProbeDryRunPlan`, and `IdentityProbeVerificationResult` to `src/samav/eval/schemas.py`.
- **Pure-NumPy Trial-Disjoint Linear Probe Engine & 4-Gate Verifier (`src/samav/eval/identity_probe.py`):**
  - Auto-resolves dataset-supported Teacher modes (`("multimodal", "eeg_only", "full_multimodal")` on datasets with `"eda"`; `("multimodal", "eeg_only")` on `0`-EDA datasets when `--modes all`, failing fast with `EvaluationError` if `full_multimodal` is explicitly requested on a `0`-EDA dataset) and auto-resolves active `(modality, encoder_name)` from `teacher_audit.json` (`modality_provenance`) with controlled-ablation parity checks across modes.
  - Verifies upstream `manifest.parquet`, `splits/{loso,lso,bi_disjoint}.parquet` (`assert_no_leakage`), `embedding_audit.json`, `normalization_audit.json`, and `teacher_audit.json` (`passed == True`, `latents_sha256 == sha256(teacher_latents.parquet)`).
  - Builds seeded deterministic trial-disjoint folds per `(protocol, subject_id)` over `role == "test"` windows, skipping `< 2`-trial subjects cleanly per protocol (`skipped_low_trial_subjects_by_protocol`).
  - Solves closed-form `float64` L2-Ridge linear probes (unpenalized intercept, train-only z-scoring) across Stage 1 (`raw_*`), Stage 2 (`norm_eeg`), and Stage 3 (`teacher_latent`), writing `probe_metrics.parquet`, `per_subject_recall.parquet`, and `identity_probe_audit.json` atomically under sibling lock `.<dataset>.idprobe.lock`.
  - Implements read-only 4-gate `verify_identity_probe()` checking filesystem/orphan/symlink bounds, strict schemas & upstream SHA-256 digests, metric/zero-overlap invariants, and exact seeded recomputation parity (`atol = eval_cfg.metric_verify_atol = 1e-9`).
- **Unified CLI Extension (`src/samav/cli/eval.py`):**
  - `uv run samav eval identity-probe <dataset> [--modes all|multimodal|eeg_only|full_multimodal] [--expected-trainer torch|mock] [--eeg-encoder ...] [--ppg-encoder ...] [--eda-encoder ...] [--synthetic] [--strict-full] [--force] [--dry-run] [--fail-on-gate] [--skip-cloud] [--skip-dvc] [--format text|json] [-o ...]`
  - `uv run samav eval verify-identity-probe <dataset> [--modes all|multimodal|eeg_only|full_multimodal] [--synthetic] [--strict-full] [--skip-dvc] [--format text|json] [-o ...]`
- **SAMAV Workbench UI — Page 14 (`14_identity_probe.py`, `identity_probe_helpers.py`, `src/samav/ui/app.py`):**
  - Thin Streamlit page (`lstat()` `StatToken` caching, `idp_*` session keys, `"missing"` vs. `"error"` state handling) with Representation Hygiene KPI Cards, Raw $\rightarrow$ Normalized $\rightarrow$ Teacher $L_T$ Suppression Trajectory Bar Chart (Plotly), Per-Subject Recall & Top-Confused Subject Table/Chart, cross-fold checkpoint-confound callout badge on `loso`/`bi_disjoint`, and a 1-click in-process CPU runner for both `deap` and `dens`.
- **DVC, MLflow, Boundary Tests & Offline CI:**
  - Add disjoint `eval_identity_probe_deap` (`outs: [data/eval/identity_probe/deap]`) and `eval_identity_probe_dens` (`outs: [data/eval/identity_probe/dens]`) stages to `dvc.yaml` (`--skip-cloud --skip-dvc`).
  - Log compact `<= 64`-char `SAFE_IDENTIFIER_PATTERN` metrics (`idp.*`) and `identity_probe_audit.json` to **MLflow** (`samav-eval`).
  - Add `tests/test_identity_probe.py` and `tests/test_ui_identity_probe.py`, extend `tests/test_boundaries.py`, and add synthetic DEAP + DENS identity-probe smoke checks (including `0`-EDA `full_multimodal` fail-fast check) to `.github/workflows/ci.yml`.

### 3.3 Out of Scope (Deferred to Later Stories)
- Nonlinear / MLP adversary probes or adversarial gradient-reversal subject-unlearning training loops (Phase 1 audits the frozen-FM + baseline-normalized Teacher via standard linear probing).
- Final automated Gate 1 sign-off and `@champion` MLflow Model Registry promotion (`P1-S17`).
- Student latent ($L_S$) identity probing (`Phase 2`).

---

## 4. Modular Architecture and Data Contracts

### 4.1 High-Level Data Flow

```text
  Upstream Verified Artifacts (per <dataset> in {deap, dens}):
    ├── data/[synthetic/]processed/<dataset>/manifest.parquet             (window_id, subject_id, trial_idx)
    ├── data/[synthetic/]splits/<dataset>/{loso,lso,bi_disjoint}.parquet  (assert_no_leakage + role=="test" pool)
    ├── data/[synthetic/]embeddings/<dataset>/<mod>/<enc>/                (Stage 1: window_embeddings.parquet + audit)
    ├── data/[synthetic/]normalized/<dataset>/<mod>/<enc>/                (Stage 2: window_embeddings_centered.parquet when centered_artifacts_emitted)
    └── data/[synthetic/]teacher/<dataset>/<mode>/                        (Stage 3: teacher_latents.parquet [role=="test"] + teacher_audit.json)
                        |
                        v  (CLI: samav eval identity-probe <dataset> --modes all)
        src/samav/eval/identity_probe.py  (100% pure-NumPy/PyArrow CPU, zero torch/scipy/sklearn/pandas)
           ├── Auto-resolve supported modes & active encoders from teacher_audit.modality_provenance
           ├── Verify upstream passed==True, controlled-ablation encoder parity & SHA-256 digests
           ├── Per protocol: filter role=="test", drop <2-trial subjects, build seeded Trial-Disjoint K_eff folds
           ├── Fit closed-form float64 L2-Ridge probe (unpenalized bias, train-only z-score) across Stages 1->2->3
           └── Verify 4 gates in staging dir -> atomic backup/rollback swap -> post-swap DVC check -> MLflow log
                        |
                        v  (Sibling lock outside DVC dir: data/[synthetic/]eval/identity_probe/.<dataset>.idprobe.lock)
        data/[synthetic/]eval/identity_probe/<dataset>/
           ├── probe_metrics.parquet         (canonically sorted Stage 1/2/3 metrics across protocols & ckpts)
           ├── per_subject_recall.parquet    (canonically sorted per-subject recall & top_confused_subject_id)
           └── identity_probe_audit.json     (IdentityProbeAuditReport + provenance + suppression verdicts)
                        |
            +-----------+-----------+
            v                       v
  CLI: samav eval verify-identity-probe   UI: Page 14 (14_identity_probe.py)
```

### 4.2 New & Updated Files

```text
samav/
├── configs/
│   └── eval/
│       └── identity_probe.yaml              # New: inherits /eval/default@_here_, sets probe_* defaults
├── dvc.yaml                                 # Updated: adds eval_identity_probe_deap & eval_identity_probe_dens
├── .github/workflows/ci.yml                 # Updated: adds synthetic DEAP & DENS identity-probe smoke checks
├── src/samav/
│   ├── config/
│   │   └── schema.py                        # Updated: adds IdentityProbeModesChoice & bounded probe_* fields on EvalConfig
│   ├── eval/
│   │   ├── identity_probe.py                # New: pure-NumPy trial-disjoint Ridge probe, dry-run planner & 4-gate verifier
│   │   ├── schemas.py                       # Updated: adds IdentityProbe* Pydantic v2 schemas & constants
│   │   └── verifier.py                      # Updated: excludes ("transfer_", "probe_") in compute_eval_config_hash()
│   ├── cli/
│   │   └── eval.py                          # Updated: adds `identity-probe` & `verify-identity-probe` subcommands
│   └── ui/
│       ├── app.py                           # Updated: lists Page 14 in Workbench landing guide
│       ├── identity_probe_helpers.py        # New: StatToken-cached loaders, CLI formatter & Plotly builders
│       └── pages/
│           └── 14_identity_probe.py         # New: Page 14 Subject-Identity Probe Audit Dashboard
└── tests/
    ├── test_identity_probe.py               # New: trial-disjoint zero-leakage, Ridge math, tampering, CLI & DENS low-trial tests
    ├── test_ui_identity_probe.py            # New: offline AppTest smoke, missing/corrupt state & 0-EDA mode filter tests
    └── test_boundaries.py                   # Updated: asserts torch/scipy/sklearn/pandas-free identity_probe modules
```

### 4.3 Configuration Schema (`EvalConfig` & `configs/eval/identity_probe.yaml`)

Add the following bounded defaulted fields to `EvalConfig` (`src/samav/config/schema.py`, `strict=True`, `extra="forbid"`, `frozen=True`):
- `IdentityProbeModesChoice = Literal["all", "multimodal", "eeg_only", "full_multimodal"]`
- `IdentityProbeStage = Literal["raw", "normalized", "teacher_latent"]`
- `probe_subdir: str = "eval/identity_probe"` and `synthetic_probe_subdir: str = "synthetic/eval/identity_probe"` (validated via `_validate_safe_rel_posix_path()` and required to differ).
- `probe_n_folds: int = Field(default=5, ge=2, le=32)`
- `probe_ridge_alpha: float = Field(default=10.0, gt=0.0, le=1_000_000.0, allow_inf_nan=False)`
- `probe_zscore_eps: float = Field(default=1e-6, gt=0.0, le=1.0, allow_inf_nan=False)`
- `probe_min_suppression_delta: float = Field(default=0.0, ge=-1.0, lt=1.0, allow_inf_nan=False)`
- `probe_max_latent_balanced_acc: float = Field(default=0.35, gt=0.0, le=1.0, allow_inf_nan=False)`
- `probe_gating_protocols: Annotated[tuple[SplitProtocol, ...], BeforeValidator(_strict_sequence_to_tuple)] = ("lso",)` (non-empty, unique entries)
- `probe_require_below_cap: bool = False`

**Hash & Param Budget Invariants:**
- Flattened `SamavConfig` parameter count increases by `9` keys (`312 -> 321 / 384` `MAX_RUN_PARAMS`, leaving `63` slots of headroom).
- `compute_eval_config_hash(eval_cfg)` in `src/samav/eval/verifier.py` filters `if not k.startswith(("transfer_", "probe_"))` so existing `eval_audit.json` digests remain unchanged; `compute_transfer_config_hash()` already whitelists `transfer_*` keys explicitly; `compute_probe_config_hash()` hashes the canonical JSON of `probe_*` fields + `metric_verify_atol` + `gating_checkpoints` + `seed` + `dataset` + `evaluated_modes`.

### 4.4 Canonical PyArrow & Pydantic v2 Output Schemas

All Parquet outputs are written with `compression="zstd"`, `nullable=False` on every column, zero `NaN`/`Inf` floats, and deterministic row ordering:

1. **`probe_metrics.parquet` (`PROBE_METRICS_ARROW_SCHEMA`, 16 non-nullable columns):**
   - Sort key: `(protocol, stage_order, representation, checkpoint_type)` where `stage_order` maps `"raw" -> 0`, `"normalized" -> 1`, `"teacher_latent" -> 2`.
   - Columns:
     - `protocol` (`string`): `"bi_disjoint" | "loso" | "lso"`
     - `stage` (`string`): `"raw" | "normalized" | "teacher_latent"`
     - `representation` (`string`): `"raw_eeg" | "raw_ppg" | "raw_eda"` for Stage 1; `"norm_eeg"` (or `"norm_<mod>"` whenever `centered_artifacts_emitted == True`) for Stage 2; `"eeg_only" | "multimodal" | "full_multimodal"` for Stage 3
     - `checkpoint_type` (`string`): `"none"` for Stages 1–2; `"vk" | "final"` for Stage 3
     - `feature_dim` (`int64`, `>= 1`): embedding/latent dimensionality $D$ (`256`/`512`/`768`/`64` for Stages 1–2; `latent_dim = 128` for Stage 3)
     - `n_subjects` (`int64`, `>= 2`): count of eligible ($\ge 2$-trial) subjects in this protocol
     - `n_skipped_subjects` (`int64`, `>= 0`): count of `< 2`-trial test subjects skipped in this protocol
     - `n_trials` (`int64`, `>= 4`): total distinct `(subject_id, trial_idx)` pairs evaluated
     - `n_windows` (`int64`, `>= 4`): total `role == "test"` windows across eligible subjects
     - `effective_n_folds` (`int64`, `>= 2`): `min(probe_n_folds, max_eligible_trials_in_protocol)`
     - `has_cross_fold_ckpt_confound` (`bool`): `False` for Stages 1–2; for Stage 3, `True` iff every eligible subject's OOF test windows originate from a single Teacher `fold_id` (e.g., `loso`, diagonal `bi_disjoint`) and `False` otherwise (`lso`)
     - `top1_acc` (`float64`, `[0.0, 1.0]`): pooled OOF window-level top-1 accuracy
     - `balanced_acc` (`float64`, `[0.0, 1.0]`): arithmetic mean of per-subject recalls across the `n_subjects` eligible subjects
     - `chance_acc` (`float64`, `(0.0, 0.5]`): `1.0 / n_subjects`
     - `chance_ratio` (`float64`, `>= 0.0`): `balanced_acc / chance_acc`
     - `suppression_vs_raw_eeg` (`float64`, `[-1.0, 1.0]`): `raw_eeg_balanced_acc[protocol] - balanced_acc` (`0.0` on the `raw_eeg` row itself; `> 0.0` indicates reduced subject identifiability relative to Raw EEG)

2. **`per_subject_recall.parquet` (`PER_SUBJECT_RECALL_ARROW_SCHEMA`, 11 non-nullable columns):**
   - Sort key: `(protocol, stage_order, representation, checkpoint_type, subject_id)`.
   - Columns:
     - `protocol` (`string`), `stage` (`string`), `representation` (`string`), `checkpoint_type` (`string`)
     - `subject_id` (`string`, matching `SAFE_IDENTIFIER_PATTERN`)
     - `n_trials` (`int64`, `>= 2`)
     - `n_windows` (`int64`, `>= 2`)
     - `n_correct` (`int64`, `0 <= n_correct <= n_windows`)
     - `recall` (`float64`, `[0.0, 1.0]`): `n_correct / n_windows`
     - `top_confused_subject_id` (`string`): most frequent erroneous predicted `subject_id` among windows with `y_pred != y_true` (ties broken lexicographically by `subject_id`); `"none"` when `n_correct == n_windows` (`100%` recall, e.g., DEAP `raw_eeg`)
     - `top_confused_count` (`int64`, `>= 0`): count of windows misclassified as `top_confused_subject_id` (`0` when `n_correct == n_windows`)

3. **`identity_probe_audit.json` (`IdentityProbeAuditReport`, strict Pydantic v2, `extra="forbid"`):**
   - Records `schema_version: Literal["1.0"] = "1.0"`, `dataset`, `evaluated_modes: tuple[TeacherMode, ...]`, `gating_modes: tuple[TeacherMode, ...]`, `trainer: TeacherTrainerName`, `is_synthetic`, `modality_provenance: dict[Modality, IdentityProbeModalityProvenance]` (recording `encoder_name`, `embedding_dim`, `encoder_config_hash`, `raw_window_embeddings_sha256`, `embedding_audit_sha256`, `centered_artifacts_emitted`, `centered_window_embeddings_sha256: str | None`, `normalization_audit_sha256`), `probe_n_folds`, `probe_ridge_alpha`, `probe_zscore_eps`, `probe_min_suppression_delta`, `probe_max_latent_balanced_acc`, `probe_gating_protocols`, `probe_require_below_cap`, `gating_checkpoints`, `seed`, `eligible_subjects_by_protocol: dict[SplitProtocol, int]`, `eligible_windows_by_protocol: dict[SplitProtocol, int]`, `effective_folds_by_protocol: dict[SplitProtocol, int]`, `skipped_low_trial_subjects_by_protocol: dict[SplitProtocol, tuple[str, ...]]`, `generated_at_utc`, `git_sha`, `config_hash`, `probe_config_hash`, `manifest_sha256`, `split_sha256_by_protocol`, `teacher_audit_sha256_by_mode`, `teacher_latents_sha256_by_mode`, `probe_metrics_sha256`, `per_subject_recall_sha256`, `probe_metrics_row_count`, `per_subject_recall_row_count`, `summary: IdentityProbeSummary` (check counts, failing slice labels, best/worst gated $L_T$ `balanced_acc` and `suppression_vs_raw_eeg`), `suppression_vs_raw_passed: bool`, `latent_id_below_cap_passed: bool`, `identity_probe_overall_passed: bool`, `cache_hit: bool`, `elapsed_sec: float`, `dvc_status: DvcStatus`, `mlflow_run_id: str | None`, `passed: bool`, `errors: tuple[str, ...]`, and `warnings: tuple[str, ...]`.

---

## 5. Functional Requirements

### FR-1: Trial-Disjoint Pure-NumPy L2-Ridge Linear Probe (`src/samav/eval/identity_probe.py`)
- **Upstream Provenance & Controlled-Ablation Parity:**
  - Read `manifest.parquet` (`window_id`, `subject_id`, `trial_idx` only — never `audit_is_concordant`, preserving `tests/test_boundaries.py` token quarantine) and validate dataset counts (`_validate_manifest_counts()` honoring `strict_full` / `is_synthetic`).
  - Verify all 3 split files (`loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`) via `assert_no_leakage()`.
  - Load `teacher_audit.json` (via a self-contained `UpstreamLatentTeacherProvenance` model in `src/samav/eval/schemas.py` including `latents_sha256` and `latent_dim`, with zero `samav.teacher` imports) and `teacher_latents.parquet` for each requested mode; enforce `passed == True`, `manifest_sha256` parity, `split_sha256_by_protocol` parity, `latents_sha256 == sha256(teacher_latents.parquet)`, and identical `(encoder_name, embedding_dim, encoder_config_hash, input_parquet_sha256, fold_stats_sha256, norm_audit_config_hash)` across all shared modalities of the evaluated modes.
  - Verify upstream `embedding_audit.json` (`window_embeddings.parquet` SHA-256 parity) and `normalization_audit.json` (`window_embeddings_centered.parquet` SHA-256 == `modality_provenance[mod].input_parquet_sha256` whenever `centered_artifacts_emitted == True`).
- **Deterministic Seeded Trial-Disjoint Fold Assignment:**
  - For each `protocol` in `("loso", "lso", "bi_disjoint")`, collect the unique `role == "test"` `window_id` set from `splits/<protocol>.parquet` and assert exact `(fold_id, window_id)` membership parity with `teacher_latents.parquet` (`role == "test"`) for both `vk` and `final` checkpoints.
  - Group `role == "test"` windows by `subject_id` $\rightarrow$ distinct `trial_idx` values. Exclude subjects with `< 2` distinct test trials into `skipped_low_trial_subjects_by_protocol[protocol]` (sorted lexicographically; emit a warning when non-empty). Raise `EvaluationError` if `< 2` eligible subjects remain.
  - Set `effective_n_folds = min(eval_cfg.probe_n_folds, max(len(trials[s]) for s in eligible_subjects))`. Using a deterministic protocol+subject-derived `np.random.Generator(np.random.PCG64(...))` seeded from `config.seed`, permute each eligible subject's sorted `trial_idx` tuple and assign the `rank`-th trial to `fold_k = rank % effective_n_folds`. Assert zero `(subject_id, trial_idx)` overlap between probe-train and probe-test on every fold `0..effective_n_folds - 1`, `len(X_te) >= 1` on every fold, and `>= 1` training trial for every eligible subject on every fold.
- **Closed-Form `float64` L2-Ridge Solver:**
  - Map `eligible_subjects` (sorted lexicographically) to `0..C-1`.
  - On each fold `k`, compute `mu = X_tr.mean(axis=0)` and `sd = np.maximum(X_tr.std(axis=0, ddof=0), eval_cfg.probe_zscore_eps)` strictly on probe-train, standardize `Z_tr = (X_tr - mu) / sd` and `Z_te = (X_te - mu) / sd`, append a trailing `1.0` bias column (`D + 1` columns), build `reg = alpha * np.eye(D + 1)` with `reg[D, D] = 0.0` (unpenalized intercept), solve `(Z_tr_aug.T @ Z_tr_aug + reg) W = Z_tr_aug.T @ Y_onehot` via `np.linalg.solve` (with `np.linalg.lstsq` fallback only on `LinAlgError`), assert finite weights/scores, and record `y_pred[te] = np.argmax(Z_te_aug @ W, axis=1)` (deterministic lowest class index on exact ties).
- **Atomic Persistence, Cache Hit & 4-Gate Verification:**
  - Acquire sibling lock `data/[synthetic/]eval/identity_probe/.<dataset>.idprobe.lock` outside `probe_dir`.
  - Return `cache_hit = True` when `not force` and `verify_identity_probe()` passes with matching `probe_config_hash`, `seed`, `evaluated_modes`, and upstream SHA-256 digests.
  - Stage outputs in sibling `.staging-<dataset>-<uuid>`, run full 4-gate verification (`evaluate_identity_probe_dir()`) on staged artifacts before atomic backup/rollback promotion (`identity_probe_audit.json` written last, post-swap `check_dvc_status()`), and clean up temporary directories in `finally`.

### FR-2: Unified Intuitive CLI (`src/samav/cli/eval.py`)
Auto-composes `dataset=<dataset>`, `splits=<dataset>` (when `configs/splits/<dataset>.yaml` exists), and `eval=identity_probe` (when no explicit `eval=` override is passed):

```bash
# 1. Pre-flight dry-run, full run & 4-gate verification on DEAP (3 modes: eeg_only, multimodal, full_multimodal)
uv run samav eval identity-probe deap --modes all --dry-run
uv run samav eval identity-probe deap --modes all
uv run samav eval verify-identity-probe deap --modes all --format text

# 2. Run & verify on DENS (0-EDA auto-resolves --modes all -> multimodal, eeg_only; skips 1-trial subjects cleanly)
uv run samav eval identity-probe dens --modes all
uv run samav eval verify-identity-probe dens --modes all --format text

# 3. Offline Synthetic CI Smoke (CPU, < 2 s, zero GPU / AWS / MLflow network calls)
uv run samav eval identity-probe deap --modes all --synthetic --skip-cloud --skip-dvc
uv run samav eval verify-identity-probe deap --modes all --synthetic --skip-dvc --format json
```

### FR-3: MLflow Tracking & DVC Pipeline Integration
- **MLflow (`samav-eval`):** When `not skip_cloud` (`SAMAV_SKIP_CLOUD != 1`), open run `idprobe-<dataset>` with tags `{"story": "P1-S16", "dataset": dataset, "synthetic": "true"|"false", "idprobe_overall": "pass"|"fail"}`, log compact `<= 64`-char `SAFE_IDENTIFIER_PATTERN` metrics (`idp.overall_passed`, `idp.suppression_passed`, `idp.below_cap_passed`, `idp.<proto>.raw_eeg.bal_acc`, `idp.<proto>.norm_eeg.bal_acc`, `idp.<proto>.<mode_short>.<ckpt>.bal_acc`, `idp.<proto>.<mode_short>.<ckpt>.supp`), and upload `identity_probe_audit.json` under `artifact_path="identity_probe"` (non-fatal warning on `SamavError` when tracking server is unreachable).
- **DVC (`dvc.yaml`):** Add `eval_identity_probe_deap` (`outs: [data/eval/identity_probe/deap]`) and `eval_identity_probe_dens` (`outs: [data/eval/identity_probe/dens]`), both invoking `--modes all --skip-cloud --skip-dvc` with disjoint `.gitignore`-covered outputs (`data/eval/`).

### FR-4: SAMAV Workbench UI — Page 14 (`14_identity_probe.py` & `identity_probe_helpers.py`)
Thin Streamlit page (`lstat()` `StatToken` caching across `identity_probe_audit.json`, `probe_metrics.parquet`, and `per_subject_recall.parquet`; `idp_*` session keys with context-switch banner reset; zero `torch`/`safetensors`/`typer`/`hydra`/`mlflow`/`boto3` imports):
1. **Sidebar Controls & 1-Click CPU Runner:** Select `Dataset` (`deap` / `dens`), `Synthetic mode` toggle, `Teacher modes` (auto-hiding `full_multimodal` when `dataset == "dens"`), `Protocol view` (`lso` default, `loso`, `bi_disjoint`), `Checkpoint` (`final` / `vk`), `Ridge alpha`, `Force recompute`, and **Run Identity Probe Audit** (invoking `run_identity_probe_pipeline()` directly in-process on CPU).
2. **Missing vs. Error State Hygiene:** Renders `st.info` + copyable `format_identity_probe_cli_command()` when artifacts are not yet generated, vs. `st.error` on corrupt, tampered, or symlinked files.
3. **Representation Hygiene KPI Cards & Cross-Fold Confound Callout:** Displays 4-Gate Integrity (`PASS`/`FAIL`), Best Selected-Protocol $L_T$ Balanced Accuracy vs. Chance ($1/N$, `chance_ratio`), Suppression vs. Raw EEG ($\Delta_{\text{ID}}$), and `suppression_vs_raw_passed` / `latent_id_below_cap_passed` / `identity_probe_overall_passed` badges, plus an explicit warning banner whenever viewing a protocol with `has_cross_fold_ckpt_confound == True` (`loso` / `bi_disjoint`) or skipped `< 2`-trial subjects (DENS).
4. **Suppression Trajectory Bar Chart & Per-Subject Identifiability View (Plotly):**
   - Grouped/stage bar chart comparing Stage 1 (`raw_eeg`, `raw_ppg`, `raw_eda`) $\rightarrow$ Stage 2 (`norm_eeg`) $\rightarrow$ Stage 3 (`eeg_only`, `multimodal`, `full_multimodal` $L_T$) with horizontal dashed `Chance (1/N)` and `probe_max_latent_balanced_acc` reference lines.
   - Interactive per-subject recall bar chart and sortable table showing `n_trials`, `n_windows`, `recall`, and `top_confused_subject_id` (`top_confused_count`).

---

## 6. Security, Bounds & Zero-Manual-Lookup Compliance

- **Symlink, Traversal & Size Guards:** Reject symlinks on all input/output directories and files (`check_not_symlink_dir`, `check_regular_bounded_file`); validate dataset names against `SAFE_IDENTIFIER_PATTERN`; bound all Parquet/JSON reads by `eval_cfg.max_parquet_bytes` (`64 MiB`) and `eval_cfg.max_audit_json_bytes` (`4 MiB`).
- **Layer & Token Quarantine (`tests/test_boundaries.py`):** Zero `torch`, `safetensors`, `scipy`, `sklearn`, `pandas`, `samav.teacher`, `mlflow`, `boto3`, `streamlit`, `plotly`, `hydra`, or `typer` imports in `src/samav/eval/identity_probe.py`; zero `audit_is_concordant` references anywhere in `identity_probe.py` or Page 14.
- **Zero-Manual-Lookup Compliance:** All dataset schemas, split protocols, active modality encoders, paths, and MLflow endpoints resolve automatically from Hydra configs and upstream `teacher_audit.json` provenance with CLI overrides and `--dry-run`.

---

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S16 is complete when **all** criteria below pass:

- [ ] **Trial-Disjoint Zero-Leakage & Pure-NumPy Isolation:** `samav eval identity-probe {deap,dens} --modes all` and `samav eval verify-identity-probe {deap,dens} --modes all` pass 4-gate verification (`atol = 1e-9`) with exit code `0`, zero `(subject_id, trial_idx)` probe-train/test overlap on every fold, clean per-protocol `< 2`-trial subject skipping on DENS, and zero forbidden imports in `tests/test_boundaries.py`.
- [ ] **Three-Stage Suppression Trajectory & Provenance Parity:** `probe_metrics.parquet`, `per_subject_recall.parquet`, and `identity_probe_audit.json` match their strict non-nullable Arrow / Pydantic v2 schemas, auto-resolve active encoders (`reve` or `luna`, `normwear2`, `edamame`) from `teacher_audit.json`, record `"none"` / `0` cleanly for `top_confused_subject_id` on `100%`-recall rows, and fail verification on any byte/digest/row tampering or orphan file.
- [ ] **Existing Cache Digest Preservation:** Adding `probe_*` to `EvalConfig` leaves existing `compute_eval_config_hash()` (`data/eval/{deap,dens}/*`) and `compute_transfer_config_hash()` (`data/eval/transfer/deap_to_dens/*`) digests $100\%$ unchanged and keeps flattened `SamavConfig` params $\le 384$ (`MAX_RUN_PARAMS`).
- [ ] **Workbench Page 14:** `uv run samav ui` and offline `tests/test_ui_identity_probe.py` (`AppTest`) render `14_identity_probe.py` cleanly across missing, corrupt, synthetic DEAP, and synthetic DENS states, including in-process CPU execution.
- [ ] **Offline CI, DVC & Repo Hygiene Green:** `ruff format --check .`, `ruff check .`, `mypy`, `pytest` (`test_identity_probe.py`, `test_ui_identity_probe.py`, `test_boundaries.py`, `test_repo_hygiene.py`), `dvc dag`, and `.github/workflows/ci.yml` pass $100\%$ offline with zero GPU or AWS credentials.

---

## 8. Glossary

| Acronym / Term | Definition |
| :--- | :--- |
| **AST** | Abstract Syntax Tree (used in `tests/test_boundaries.py` to enforce import and token isolation). |
| **CI** | Continuous Integration (GitHub Actions). |
| **CLI** | Command-Line Interface (`samav` via Typer + Rich). |
| **Cross-Fold Checkpoint Confound** | Structural collinearity between `subject_id` and `fold_id` in pooled `loso` / diagonal `bi_disjoint` OOF latents where each subject's test windows come from a single independently trained fold MLP $M_{f(s)}$ (`False` under `lso`). |
| **CV** | Cross-Validation. |
| **DEAP** | Database for Emotion Analysis using Physiological Signals (`32` subjects, `40` trials/subject; chance subject-ID accuracy $= 3.125\%$). |
| **DENS** | Dataset on Emotion with Naturalistic Stimuli (`ds003751@1.0.6`; `27` canonicalized subjects, `24` with $\ge 2$ trials in `loso`/`lso`, `9` with $\ge 2$ test trials in diagonal `bi_disjoint`). |
| **DVC** | Data Version Control. |
| **EDA / EEG / PPG** | Electrodermal Activity / Electroencephalography / Photoplethysmography (with DENS chest `ECG` mapped to the `"ppg"` cardiac slot). |
| **L2-Ridge** | L2-regularized linear classification solved in closed form via `(Z_aug^T Z_aug + diag(alpha, ..., alpha, 0)) W = Z_aug^T Y_onehot`. |
| **LOSO / LSO / Bi-Disjoint** | Leave-One-Subject-Out / Leave-Stimulus-Out / Subject-and-Stimulus-Disjoint cross-validation protocols. |
| **$L_T$** | Multimodal Teacher shared latent representation (`lt_0..lt_127`). |
| **MLflow** | Open-source experiment tracking and model registry platform. |
| **OOF** | Out-of-Fold test predictions/latents pooled across disjoint evaluation folds. |
| **UI** | User Interface (Streamlit + Plotly SAMAV Workbench). |
| **$V_K$** | Validation-selected checkpoint (`best_val.safetensors`). |
