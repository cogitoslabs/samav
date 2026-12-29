---
title: "SAMAV Feature Spec P1-S12: Paired Subject-Level Bootstrap CI & DEAP Concordance Audit"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S12"
version: "0.4"
status: "Ready for Implementation"
date: 2026-12-28
tags:
  - SAMAV
  - phase-1
  - R1-2
  - feature-spec
  - P1-S12
  - evaluation
  - bootstrap-ci
  - concordance-audit
  - gate-1
  - MLOps
  - streamlit
aliases:
  - P1-S12 Spec
  - SAMAV P1-S12 Bootstrap CI & Concordance
---

# Feature Spec P1-S12: Paired Subject-Level Bootstrap CI & DEAP Concordance Audit

> [!abstract] Feature Summary
> This specification defines **P1-S12 (v0.4)**, the sixth and final story of **SAMAV Release R1.2**. It builds a reusable, pure-CPU, $100\%$ `torch`/`pandas`/`scipy`/`sklearn`-free statistical evaluation engine (`src/samav/eval/`) that pools out-of-fold test predictions from **P1-S06** (`multimodal_classical`) and **P1-S11** (`multimodal_teacher`, `eeg_only_teacher`; forward-compatible with **P1-S13** `full_multimodal_teacher`) across **LOSO**, **LSO**, and **Bi-Disjoint** splits under **both** $V_K$ and Fixed Final Epoch checkpoints. It computes **paired subject-level cluster bootstrap $95\%$ confidence intervals** ($\Delta_{\text{CI\_low}} > 0$) and runs the **DEAP Consensus Concordance Audit** (concordant vs. discordant balanced-accuracy gap $> 5$ percentage points) using **P1-S03**'s evaluation-only `audit_is_concordant` labels. It runs on CPU (`~10–40 s` for full DEAP at `B=2,000`; `< 5 s` for synthetic `fast_ci` at `B=200`), versions results in **DVC**/**MLflow**, and adds **Page 10 (`10_gate1_evaluation.py`)** to the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S12` |
| **Version** | `0.4` (Spec-reviewed & human-approved: locked Option 1A Gate 1 policy with `primary_metric="auroc"`, trained-head `("valence", "arousal")` gating scope, `gating_checkpoints=("vk", "final")`, `concordance_metric="balanced_accuracy"`, and `concordance_aggregation="target_mean"`, plus `SPEC-10`–`SPEC-12` transitive-import, controlled-ablation provenance, and MLflow 64-char metric-key hardening) |
| **Phase / Release** | Phase 1 / R1.2 (Frozen Foundation Multimodal Teacher — DEAP) |
| **Dependencies** | `P1-S03` (DEAP `manifest.parquet` `audit_*` Concordance), `P1-S04` (Leak-Free Splits & Hashes), `P1-S06` (Classical OOF Predictions), `P1-S11` (Multimodal & EEG-Only Teacher OOF Predictions) |
| **Unblocks** | `R1.2` Release Gate, `P1-S13` (`full_multimodal` EDA Lift Check), `P1-S15` (MAHNOB-HCI Cross-Dataset Validation), `P1-S17` (Automated Gate 1 Check & Teacher Freeze), `Phase 3` (`Gate 3` Student vs. Direct Baseline Reuse) |

---

## 1. Solution Validation & Design Decisions

### 1.1 Core Engineering Decisions

Five architectural decisions are locked against SAMAV's *"start simple, modular, zero-leakage"* principles, `.specs/coding-standards.md`, and live `P1-S03`–`P1-S11` schemas:

1. **Paired Subject-Level Cluster Bootstrap (Never Window-Level Resampling):**
   * *Why:* Windows from the same subject are strongly correlated; window-level bootstrapping or McNemar's test artificially shrinks standard errors and produces false-positive significance.
   * *Decision:* Validate that OOF `(fold_id, window_id)` pairs equal the split table's `role == "test"` pairs (casting split `fold_id: int32` to `int64`; OOF files contain only test-fold predictions and have no `role` column), inner-join strictly on `(fold_id, window_id)` (asserting unique `window_id` per `(protocol, target)` and $100\%$ set/subject/label parity), group aligned `(window_id, y_true, y_prob_A, y_pred_A, y_prob_B, y_pred_B)` records by sorted `subject_id`, and resample **subjects with replacement** ($B = 2{,}000$ deterministic replicates by default; configurable in Hydra) using identical subject draws for Model A and Model B on every replicate $b \in \{1 \dots B\}$. Compute the paired metric difference $\Delta_b = M(A_b) - M(B_b)$ across valid 2-class replicates and take the linear percentile $95\%$ CI $[\text{P}_{2.5}(\Delta), \text{P}_{97.5}(\Delta)]$ alongside the pooled point estimate $\Delta_{\text{obs}}$.
2. **Generic, Reusable Comparison Engine (Ready for `P1-S13`, `P1-S15`, `P1-S17` & `Phase 3`):**
   * *Why:* Hard-coding `multimodal_teacher` vs. `multimodal_classical` would force rewrites when comparing `full_multimodal` (`P1-S13`), **MAHNOB-HCI** (`P1-S15`), or **Distilled Student vs. Direct Wearable Baseline** (`Phase 3 / Gate 3`).
   * *Decision:* Implement `paired_subject_bootstrap(request: PairedBootstrapRequest) -> tuple[BootstrapComparisonResult, ...]` in `src/samav/eval/bootstrap.py` as a pure, model-agnostic function operating on PyArrow/NumPy arrays keyed on `(fold_id, window_id, subject_id)`. `P1-S12` wires the default `R1.2` comparison pairs (`multimodal_teacher` vs. `multimodal_classical`, and `multimodal_teacher` vs. `eeg_only_teacher`) via `configs/eval/default.yaml`, pairing Teacher models by matching `checkpoint_type in ("vk", "final")` and pairing checkpoint-free classical baselines against **each** candidate `checkpoint_type in ("vk", "final")`.
3. **Evaluation-Only Consumption of `audit_is_concordant` (DEAP Concordance Audit):**
   * *Why:* `P1-S03`–`P1-S11` strictly forbid reading `audit_*` columns during split generation, feature extraction, normalization, or training to prevent peer-rating leakage. `src/samav/eval/concordance.py` is the **only** authorized evaluation-time consumer of `audit_is_concordant` (enforced via `tests/test_boundaries.py`).
   * *Decision:* Join `oof_predictions.parquet` with `manifest.parquet` (`window_id`, `subject_id`, `audit_is_concordant`) on `window_id`. Compute `balanced_accuracy` and `accuracy` separately on **Concordant** (`audit_is_concordant == True`) vs. **Discordant** (`audit_is_concordant == False`) windows across each `(protocol, model_name, checkpoint_type, target)`, calculate $\Delta_{\text{conc}} = \text{Score}_{\text{concordant}} - \text{Score}_{\text{discordant}}$ plus its paired subject-level bootstrap $95\%$ CI, and evaluate against the locked threshold (`concordance_min_delta: 0.05`, i.e., $> 5$ percentage points). When `concordance_include_references: true` (default), reference models (`eeg_only_teacher` under `vk`/`final` and `multimodal_classical` under `checkpoint_type="none"`) are audited side-by-side for diagnostic context while `gate1_concordance_passed` evaluates strictly the candidate model.
4. **Strict Upstream Provenance, Controlled-Ablation Parity & Split-Leakage Cross-Check Before Comparing Models:**
   * *Why:* Comparing a Teacher trained on a regenerated split or manifest against a stale `P1-S06` classical baseline—or comparing a `torch`/`reve` Multimodal Teacher against a `mock`/`luna` EEG-Only Teacher—silently confounds or invalidates Gate 1.
   * *Decision:* Pre-flight validate `manifest.parquet` (`--strict-full` / non-synthetic expected subject & window counts), run `assert_no_leakage()` and `compute_split_sha256()` on live `P1-S04` splits (`loso`, `lso`, `bi_disjoint`), and verify via self-contained pure-Pydantic schemas (`UpstreamBaselineProvenance` / `BaselineSummary` and forward-compatible `UpstreamTeacherProvenance`) that `baseline_summary.json` (`P1-S06`) and `teacher_audit.json` (`P1-S11` / `P1-S13` for both `candidate_mode` and `reference_teacher_modes`) all have `passed == True`, matching `dataset`, matching `is_synthetic`, matching `manifest_sha256`, matching `split_sha256_by_protocol`, and live `oof_sha256 == compute_file_sha256(oof_predictions.parquet)`. Furthermore, enforce **controlled Teacher ablation parity** across `candidate_mode` and every `reference_teacher_mode`: identical `trainer` (`"torch"` vs. `"mock"`) and identical `modality_provenance[mod]` (`encoder_name`, `input_parquet_sha256`, `fold_stats_sha256`, `norm_audit_config_hash`) for every shared modality `mod in set(candidate.modalities) & set(ref.modalities)` (e.g., `"eeg"` in `R1.2`, and `{"eeg", "ppg"}` for `full_multimodal` vs. `multimodal` in `P1-S13`).
5. **Pure-NumPy / PyArrow-First / Zero-`scipy` & Zero-`sklearn` Execution + `MAX_RUN_PARAMS` Headroom:**
   * *Why:* Importing `scikit-learn` transitively loads `scipy` into `sys.modules` (violating `scipy`-free runtime isolation, `P1-S09:TEST-2`) and `~288,000` Python-loop calls to `sklearn.metrics` across $B=2{,}000$ replicates are $>30\times$ slower than vectorized NumPy and emit single-class `UserWarning`s. Meanwhile, live `SamavConfig` already flattens to `244 / 256` MLflow params (`244 + 7 = 251` with `P1-S11` `RunBundle.params`).
   * *Decision:* Implement tie-aware Mann-Whitney `auroc` (`mergesort` average-rank formula) and matrix-multiplied per-subject `(TP, FP, TN, FN)` confusion aggregation (`accuracy`, `balanced_accuracy`, 2-class `macro_f1`) in pure `numpy` (`src/samav/eval/_metrics.py`, unit-tested to `< 1e-12` parity against `sklearn.metrics`), and raise `MAX_RUN_PARAMS` in `src/samav/tracking/mlflow_client.py` from `256` to `384` so `EvalConfig` (`26` flat fields; `244 + 26 + 7 = 277 <= 384`) and upcoming `R1.3` stories (`P1-S13`–`P1-S17`) fit with $> 100$ parameters of headroom.

### 1.2 Locked Gate 1 Aggregation & Concordance Policy (`SPEC-1` Resolved)

Per human review and empirical verification against live DEAP artifacts (`data/processed/deap/manifest.parquet`, `data/splits/deap/split_audit.json`, `data/baselines/deap/oof_predictions.parquet`, and `data/teacher/deap/multimodal/oof_predictions.parquet`), **Option 1A** (with explicit `gating_checkpoints` and `concordance_aggregation = "target_mean"`) is locked in `configs/eval/default.yaml`:

| `EvalConfig` Field | Locked Default | Rationale & Empirical Verification |
| :--- | :--- | :--- |
| `primary_metric` | `"auroc"` | Matches `P1-S11`'s $V_K$ validation selection metric (`val_auroc_mean`) and evaluates $L_T$ ranking quality threshold-invariantly without confounding fold-specific `pos_weight` logit shifts (`0.52–1.05`) at an uncalibrated `0.5` cutoff prior to Phase 2 `R2.2` calibration. |
| `bootstrap_gating_targets` | `("valence", "arousal")` | Gates directly on the two trained `TeacherFusionNet` heads (`head_valence`, `head_arousal`) frozen for Phase 2 (`Solution Specification` §7 `R2.1`), avoiding false rejections from untrained derived `stress` (`HALV = (1 - P(V)) * P(A)`, `23.1%` prevalence, dropping to `36` windows / `9` trials across `8` test subjects in live 4-fold `bi_disjoint` fold 0; `1,280` pooled windows on live 4-fold DVC splits or `1,024` under `k_folds=5`) vs. `P1-S06`'s dedicated direct `stress` LightGBM. |
| `gating_checkpoints` | `("vk", "final")` | Honors `Solution Specification` §7 Gate 1 (*"under both $V_K$ and Fixed Final Epoch"*), requiring `24 / 24` candidate bootstrap slices (`3 protocols × 2 checkpoints × 2 references × 2 targets`) to achieve `ci_low > 0.0` while keeping single-checkpoint ablation configurable in YAML. |
| `concordance_metric` | `"balanced_accuracy"` | Live `manifest.parquet` (`2,524` concordant vs. `2,596` discordant windows) exhibits severe base-rate skew: `arousal` is `78.0%` positive on concordant windows vs. `40.4%` on discordant windows (giving a zero-signal majority dummy `+37.6 pp` raw `accuracy` gap — a false pass!), while `stress` is `31.1%` vs. `15.4%` positive (`-15.7 pp` raw `accuracy` inversion). `balanced_accuracy` yields `0.0 pp` on any constant dummy. |
| `concordance_gating_targets` | `("valence", "arousal")` | Matches the two trained heads (`head_valence`, `head_arousal`) while reporting all `3` targets in `concordance_audit.parquet` and on Page 10. |
| `concordance_aggregation` | `"target_mean"` | `audit_is_concordant` is a 4-quadrant match flag; among discordant trials (`False`), single-axis `valence_bin` still matches consensus `51.0%` of the time (`arousal_bin` `30.7%`), artificially halving single-axis `valence` gaps. Gating on the mean `(valence, arousal)` `balanced_accuracy` gap `> 0.05` per `(protocol, checkpoint_type)` (`6 / 6` checks; `"per_slice"` `12 / 12` retained as a 1-line config option) aligns the 2D quadrant concordance flag with the 2D `(valence, arousal)` head pair. |
| `concordance_require_ci_low_positive` | `false` | Evaluates `Solution Specification` §7's locked point-gap threshold (`> 0.05`, i.e., `> 5 pp`) while still computing, persisting, and plotting paired subject-bootstrap $95\%$ CIs on every concordance row. |

*Full Diagnostic Transparency Preserved:* All `108` paired bootstrap rows (`valence`, `arousal`, `stress` × `auroc`, `balanced_accuracy`, `macro_f1`) and all `90` concordance rows (`valence`, `arousal`, `stress` × `balanced_accuracy`, `accuracy` across candidate + references) are **always computed, persisted, verified, logged to MLflow, and plotted on Page 10**.

---

## 2. Objective and Scope

### 2.1 Objective
Automate statistically rigorous, reproducible **Release R1.2 / Gate 1** evaluation—proving whether the **Multimodal Teacher** ($L_T$) achieves a paired subject-level bootstrap $95\%$ CI $> 0$ over both the `R1.1` classical baseline and the `EEG-only` Teacher across **LOSO**, **LSO**, and **Bi-Disjoint** splits (under both $V_K$ and Fixed Final Epoch), and confirming **signal-to-label target validity** (higher decoding accuracy on unambiguous consensus-concordant emotional episodes than on noisy/idiosyncratic discordant self-reports—which, paired with unseen-stimulus **LSO** and **Bi-Disjoint** splits, rules out video-clip memorization) via the **DEAP Concordance Audit**.

### 2.2 In Scope (P1-S12)
* **Configuration, Tracking Headroom & Domain Error Extensions (`src/samav/config/schema.py`, `src/samav/tracking/mlflow_client.py`, `src/samav/errors.py`, `configs/eval/`):**
  * `EvaluationError(SamavError)` in `src/samav/errors.py` ($100\%$ stdlib-only).
  * Raise `MAX_RUN_PARAMS` in `src/samav/tracking/mlflow_client.py` from `256` to `384` (and update `tests/test_teacher_pipeline.py`'s pre-`P1-S12` `len(flat) <= 244` ceiling assertion to `len(flat) + 7 <= MAX_RUN_PARAMS` plus a dedicated `EvalConfig` budget test) so `SamavConfig` + `EvalConfig` + `RunBundle.params` (`244 + 26 + 7 = 277 <= 384`) fit cleanly with `107` params of `R1.3` headroom.
  * Type literals in `src/samav/config/schema.py`:
    * `EvalMetricName = Literal["auroc", "balanced_accuracy", "macro_f1"]`
    * `ConcordanceMetricName = Literal["balanced_accuracy", "accuracy"]`
    * `ConcordanceAggregationMode = Literal["target_mean", "per_slice"]`
    * `EvalCandidateMode = Literal["multimodal", "full_multimodal"]`
    * `EvalReferenceTeacherMode = Literal["eeg_only", "multimodal"]`
    * `EvalCheckpointType = Literal["vk", "final", "none"]`
    * `EvalModelName = Literal["multimodal_teacher", "full_multimodal_teacher", "eeg_only_teacher", "multimodal_classical", "eeg_classical", "peripheral_classical"]`
  * `EvalConfig` in `src/samav/config/schema.py` (composed into `SamavConfig.eval: EvalConfig | None = None` via `- eval: default` in `configs/config.yaml`, `26` flat fields):
    * Bootstrap & CI controls: `n_bootstrap` (`2000`, `ge=100, le=50000`), `bootstrap_chunk_size` (`256`, `ge=16, le=4096`), `ci_level` (`0.95`, `gt=0.5, lt=1.0, allow_inf_nan=False`), `min_valid_replicate_ratio` (`0.85`, `gt=0.0, le=1.0, allow_inf_nan=False`), `primary_metric` (`EvalMetricName = "auroc"`), `reported_metrics` (`tuple[EvalMetricName, ...]`, non-empty unique, default `("auroc", "balanced_accuracy", "macro_f1")`), `bootstrap_gating_targets` (`tuple[BaselineTarget, ...]`, non-empty unique, default `("valence", "arousal")`), `gating_checkpoints` (`tuple[CheckpointType, ...]`, non-empty unique, default `("vk", "final")`).
    * Concordance controls: `concordance_enabled` (`True`), `concordance_min_delta` (`0.05`, `ge=0.0, lt=1.0, allow_inf_nan=False`), `concordance_metric` (`ConcordanceMetricName = "balanced_accuracy"`), `concordance_reported_metrics` (`tuple[ConcordanceMetricName, ...]`, non-empty unique, default `("balanced_accuracy", "accuracy")`), `concordance_gating_targets` (`tuple[BaselineTarget, ...]`, non-empty unique, default `("valence", "arousal")`), `concordance_aggregation` (`ConcordanceAggregationMode = "target_mean"`), `concordance_require_ci_low_positive` (`False`), `concordance_include_references` (`True`).
    * Model pairing, paths & security bounds: `candidate_mode` (`EvalCandidateMode = "multimodal"`), `reference_teacher_modes` (`tuple[EvalReferenceTeacherMode, ...] = ("eeg_only",)`), `reference_classical_model` (`BaselineModelName = "multimodal_classical"`), `eval_subdir` (`"eval"`), `synthetic_eval_subdir` (`"synthetic/eval"`), `mlflow_experiment_name` (`"samav-eval"`), `metric_verify_atol` (`1e-9`, `gt=0.0, le=1e-4, allow_inf_nan=False`), `max_parquet_bytes` (`67_108_864`, `ge=1024`), `max_audit_json_bytes` (`4_194_304`, `ge=1024`), `ui_cache_entries` (`16`, `ge=1, le=256`). (Lock/DVC/manifest/split bounds reuse `SplitsConfig` and `DatasetConfig`.)
    * `@model_validator(mode="after")` invariants on `EvalConfig`: enforces `primary_metric in reported_metrics`, `concordance_metric in concordance_reported_metrics`, `candidate_mode not in reference_teacher_modes`, non-empty unique tuples across all sequence fields, and distinct `_validate_safe_rel_posix_path()` on `eval_subdir` and `synthetic_eval_subdir`.
  * Locked Hydra configs: `configs/eval/default.yaml` (`n_bootstrap: 2000`) and `configs/eval/fast_ci.yaml` (`defaults: [/eval/default@_here_, _self_]` with `n_bootstrap: 200` for fast offline CI).
* **Modular Evaluation Engine (`src/samav/eval/`):**
  * `schemas.py`: Pure **Pydantic v2** (`strict=True, extra="forbid", frozen=True, validate_default=True`) contracts (`UpstreamModalityProvenance`, `UpstreamTeacherProvenance`, `BootstrapComparisonResult`, `ConcordanceAuditResult`, `Gate1CheckSummary`, `EvalAuditReport`, `EvalDryRunPlan`, `EvalVerificationResult`) with zero imports from `samav.teacher` or `samav.baselines.trainer` (preventing transitive `sklearn`/`scipy` package-init loads).
  * `_metrics.py`: Pure-NumPy (`float64`, zero `sklearn`/`scipy`) tie-aware Mann-Whitney `auroc` (`mergesort` average-rank formula) and matrix-multiplied per-subject `(TP, FP, TN, FN)` confusion-count metrics (`accuracy`, `balanced_accuracy`, 2-class `macro_f1`).
  * `bootstrap.py`: Deterministic, order-independent paired subject-level cluster bootstrap engine (`PairedBootstrapRequest` $\rightarrow$ `tuple[BootstrapComparisonResult, ...]`) computing pooled `candidate_score`, `reference_score`, `delta_obs`, `ci_low`, `ci_high`, `p_value_one_sided`, `n_subjects`, `n_windows`, `valid_replicates`, and `passed = bool(ci_low > 0.0)`.
  * `concordance.py`: Joins OOF predictions with `manifest.parquet` (`window_id`, `subject_id`, `audit_is_concordant`) to compute Concordant vs. Discordant scores, `delta_concordance`, paired subject-level bootstrap $95\%$ CI (`ci_low`, `ci_high`), `p_value_one_sided`, `valid_replicates`, and pass/fail against `concordance_min_delta`.
  * `pipeline.py`: `plan_eval_dry_run()` (side-effect-free local dry-run validator) and sibling-lock-guarded (`eval_dir.parent / f".{candidate_mode}.eval.lock"`) orchestrator with staleness-proof cache hits (`eval_config_hash` + `seed` + upstream SHA parity), pre-flight `P1-S03`/`P1-S04`/`P1-S06`/`P1-S11` provenance & `assert_no_leakage()` checks, staged 4-gate verification, backup/atomic `os.replace()` promotion (`eval_audit.json` committed last), post-swap `check_dvc_status()`, and `dev` **MLflow** logging.
  * `verifier.py`: Read-only 4-gate integrity, provenance, schema/orphan-file, numerical hygiene, and deterministic seeded-recomputation & Gate 1 verdict verifier.
* **Unified CLI Extension (`samav eval ...`):** `samav eval run <dataset>` and `samav eval verify <dataset>` supporting `--candidate-mode multimodal|full_multimodal`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--fail-on-gate` (exits `1` if `gate1_overall_passed == False`, default `False` during R&D exploration and `True` for `P1-S17` release gating), `--format text|json`, full directory overrides (`--data-dir`, `--processed-dir`, `--splits-dir`, `--baselines-dir`, `--teacher-root`, `--eval-dir`, `--config-dir`), and `-o/--override`.
* **SAMAV Workbench UI — Page 10 (`10_gate1_evaluation.py`, `eval_helpers.py`, `src/samav/ui/app.py`):** Gate 1 Scorecard banner, interactive **Forest Plot** of paired bootstrap $95\%$ CIs (showing `0.0` reference line and $V_K$ vs. Fixed Final Epoch side-by-side), **DEAP Concordance Bar Chart** (Concordant vs. Discordant with $+5\text{ pp}$ threshold callout), filterable comparison tables, `lstat()` `StatToken` cache invalidation, and clean missing-vs-corrupt artifact banners.
* **DVC, MLflow, Repo Hygiene, Layer Boundary & Offline CI:** Adds `data/eval/` to `.gitignore` and `tests/test_repo_hygiene.py`, registers `eval_deap_r1_2` in `dvc.yaml`, logs Gate 1 summary + `eval_audit.json` to `dev` **MLflow**, extends `tests/test_boundaries.py` (including AST/token quarantine restricting `audit_is_concordant` strictly to `data/`, `eval/concordance.py`, and Page 1 UI), and adds offline CI checks (`test_eval_bootstrap.py`, `test_eval_concordance.py`, `test_eval_verifier.py`, `test_ui_eval.py`).

### 2.3 Out of Scope (Deferred to Later Stories)
* **EDA** (`full_multimodal`) Teacher training (`P1-S13` — once trained, `samav eval run deap --candidate-mode full_multimodal` evaluates it with zero edits to `src/samav/eval/`).
* **MAHNOB-HCI** cross-dataset evaluation (`P1-S15`).
* Subject-identity linear probe audit on $L_T$ (`P1-S16`).
* Final automated Gate 1 freeze and MLflow `@champion` Teacher registration (`P1-S17`).

---

## 3. Modular Architecture and Repository Additions

### 3.1 High-Level Data Flow

```text
  data/[synthetic/]baselines/<dataset>/{baseline_summary.json, oof_predictions.parquet}   (P1-S06)
                 +
  data/[synthetic/]teacher/<dataset>/<candidate_mode>/{teacher_audit.json, oof_predictions.parquet} (P1-S11/S13)
                 +
  data/[synthetic/]teacher/<dataset>/eeg_only/{teacher_audit.json, oof_predictions.parquet}         (P1-S11)
                 +
  data/[synthetic/]splits/<dataset>/{loso,lso,bi_disjoint}.parquet                        (P1-S04: assert_no_leakage)
                 +
  data/[synthetic/]processed/<dataset>/manifest.parquet                                   (P1-S03: audit_is_concordant)
                        |
                        v  (Hydra: configs/eval/{default,fast_ci}.yaml)
        src/samav/eval/pipeline.py  (Pure CPU / NumPy + PyArrow — zero torch/scipy/sklearn/pandas)
           ├── Provenance & leakage check: manifest_sha256, split_sha256_by_protocol & oof_sha256 parity
           ├── bootstrap.py:   Paired subject-level cluster bootstrap (B=2,000, 108 rows)
           └── concordance.py: DEAP Concordant vs. Discordant accuracy audit (> 5 pp, 90 rows)
                        |
                        v  (Sibling lock: data/[synthetic/]eval/<dataset>/.<candidate_mode>.eval.lock)
        data/[synthetic/]eval/<dataset>/<candidate_mode>/
           ├── bootstrap_comparisons.parquet   (16 non-nullable columns, zstd)
           ├── concordance_audit.parquet       (17 non-nullable columns, zstd)
           └── eval_audit.json                 (EvalAuditReport — Pydantic v2 Validated + Gate 1 Verdict)
                        |
            +-----------+-----------+
            v                       v
  CLI: samav eval verify      UI: 10_gate1_evaluation.py
            |
            v
  DVC (dev S3: data/eval/deap/multimodal) + MLflow (dev: Gate 1 CIs, concordance gaps & eval_audit.json)
```

### 3.2 Files Added or Updated in `samav/`

```text
samav/
├── .gitignore                                 # Updated: adds `data/eval/`
├── configs/
│   ├── config.yaml                            # Updated: adds `- eval: default` to defaults
│   └── eval/
│       ├── default.yaml                       # Locked B=2,000, ci_level=0.95, concordance_min_delta=0.05
│       └── fast_ci.yaml                       # Fast B=200 override preset for offline CI smoke checks
├── dvc.yaml                                   # Updated: adds `eval_deap_r1_2` stage (--skip-cloud --skip-dvc)
├── .github/workflows/ci.yml                   # Updated: adds offline synthetic `samav eval run/verify` & dry-run
├── src/
│   └── samav/
│       ├── errors.py                          # Updated: adds EvaluationError(SamavError)
│       ├── config/
│       │   └── schema.py                      # Updated: adds EvalConfig & SamavConfig.eval
│       ├── tracking/
│       │   └── mlflow_client.py               # Updated: raises MAX_RUN_PARAMS 256 -> 384 for R1.2/R1.3 headroom
│       ├── cli/
│       │   ├── main.py                        # Updated: registers `eval_app` (`samav eval ...`)
│       │   └── eval.py                        # New: `samav eval run` & `samav eval verify`
│       ├── eval/
│       │   ├── __init__.py
│       │   ├── schemas.py                     # Pure Pydantic v2 bootstrap, concordance, dry-run & Gate 1 schemas
│       │   ├── _metrics.py                    # Pure-NumPy tie-aware Mann-Whitney AUROC & confusion-matrix metrics
│       │   ├── bootstrap.py                   # Generic paired subject-level cluster bootstrap engine
│       │   ├── concordance.py                 # DEAP Concordant vs. Discordant accuracy audit (audit_is_concordant)
│       │   ├── pipeline.py                    # Sibling-lock orchestrator, staging swap, cache hit & MLflow logging
│       │   └── verifier.py                    # 4-gate integrity, provenance, recomputation & verdict verifier
│       └── ui/
│           ├── app.py                         # Updated: adds Page 10 navigation callout
│           ├── eval_helpers.py                # Pure helpers for Page 10 (forest plot, concordance chart, tokens)
│           └── pages/
│               └── 10_gate1_evaluation.py     # Page 10: Gate 1 Bootstrap CI & Concordance Scorecard
└── tests/
    ├── test_repo_hygiene.py                   # Updated: adds `data/eval/` ignore & sandbox guard
    ├── test_boundaries.py                     # Updated: enforces torch/pandas/scipy/sklearn & audit_* isolation
    ├── test_teacher_pipeline.py               # Updated: aligns SamavConfig param assertion with MAX_RUN_PARAMS=384
    ├── test_eval_bootstrap.py                 # Tests paired subject bootstrap math, sklearn parity & determinism
    ├── test_eval_concordance.py               # Tests concordant vs. discordant split, single-class & >5 pp gate
    ├── test_eval_verifier.py                  # Proves verifier catches hash drift, NaNs, orphans & verdict tampering
    └── test_ui_eval.py                        # Offline tests + Streamlit AppTest for Page 10 helpers & states
```

---

## 4. Functional Requirements

### FR-1: Pure-NumPy Paired Subject-Level Cluster Bootstrap Engine (`_metrics.py`, `bootstrap.py`)
1. **Strict `(fold_id, window_id)` Alignment & Ground-Truth Cross-Check:**
   * Given `candidate_slice` (e.g., `multimodal_teacher` for a fixed `(protocol, checkpoint_type, target)`) and `reference_slice` (`eeg_only_teacher` filtered to matching `(protocol, checkpoint_type, target)`, or checkpoint-free `multimodal_classical` filtered to `(protocol, model_name == reference_classical_model, target)`):
   * Assert non-empty tables, zero duplicate `window_id`s within each slice (recall every `P1-S04` protocol assigns each `window_id` to `role == "test"` at most once across folds), exact `(fold_id, window_id)` set equality (`len(joined) == len(candidate) == len(reference)` matching the `role == "test"` pairs of `<splits_dir>/<protocol>.parquet`), identical `subject_id`, and identical `y_true` matching `manifest.parquet` (`valence_bin` for `"valence"`, `arousal_bin` for `"arousal"`, and `int(quadrant == "HALV")` for `"stress"`, derived directly inside `src/samav/eval/` without importing `samav.baselines.trainer`); raise `EvaluationError` on any mismatch.
   * Validate all `y_true in {0, 1}`, `y_pred in {0, 1}`, and finite `y_prob in [0.0, 1.0]`.
2. **Order-Independent Deterministic Cluster Resampling by `subject_id`:**
   * Partition aligned rows by sorted unique `subject_id` ($S = (s_0, \dots, s_{M-1})$, requiring $M \ge 2$; $M = 32$ on full DEAP, $M = 4$ on synthetic CI).
   * Derive `protocol_seed = (base_seed + _PROTOCOL_SEED_OFFSET[protocol]) % (MAX_SEED + 1)` (`loso: 0`, `lso: 10_000`, `bi_disjoint: 20_000`) and draw `subject_draws = np.random.default_rng(protocol_seed).integers(0, M, size=(n_bootstrap, M))` once per `protocol`. This makes every comparison order-independent **and** pairs the exact same $B \times M$ subject draws across all metrics (`auroc`, `balanced_accuracy`, `macro_f1`), checkpoints, references, and concordance subsets.
   * Convert `subject_draws` (`(B, M)`) into subject multiplicity matrix `W` (`(B, M)`, `int64`, where `W[b, m]` is the count of subject `s_m` in replicate `b`, $\sum_m W_{b,m} = M$).
   * For each metric $m \in \text{reported\_metrics}$ (`"auroc"`, `"balanced_accuracy"`, `"macro_f1"`):
     * **Pooled Point Estimates:** Assert pooled `y_true` contains both classes `{0, 1}` (`n_pos > 0 and n_neg > 0`); compute `candidate_score`, `reference_score`, and `delta_obs = candidate_score - reference_score` in `float64`.
     * **Valid-Replicate Rule:** Replicate $b$ is valid iff resampled `y_true` contains both classes (`n_pos_b > 0 and n_neg_b > 0`). Skip single-class replicates (`valid_replicates = count(valid)`), and raise `EvaluationError` if `valid_replicates < math.ceil(cfg.min_valid_replicate_ratio * cfg.n_bootstrap)`.
     * **Vectorized Replicate Scoring:**
       * For `balanced_accuracy` and `macro_f1`: aggregate per-subject confusion vectors `(TP_s, FP_s, TN_s, FN_s)` via `W @ C_model` (`(B, 4)`) in `O(B * M)` without expanding window arrays, computing $\text{BalAcc} = 0.5 \cdot (\frac{TP}{TP + FN} + \frac{TN}{TN + FP})$ and 2-class $\text{MacroF1} = 0.5 \cdot (F1_1 + F1_0)$ over valid 2-class replicates.
       * For `auroc`: concatenate pre-sliced subject arrays `(y_true_s, y_cand_s, y_ref_s)` for each valid replicate $b$ and compute exact tie-aware Mann-Whitney AUROC via `mergesort` average ranks (`< 1e-12` parity with `sklearn.metrics.roc_auc_score`).
     * **Percentile CI & Empirical One-Sided $p$-Value:**
       * Over the `valid_replicates` differences `deltas = score_cand_valid - score_ref_valid` (`float64`):
         * `alpha_half = 50.0 * (1.0 - cfg.ci_level)` (`2.5` for `0.95`)
         * `ci_low = float(np.percentile(deltas, alpha_half, method="linear"))`
         * `ci_high = float(np.percentile(deltas, 100.0 - alpha_half, method="linear"))`
         * `p_value_one_sided = float(np.mean(deltas <= 0.0))`
         * `passed = bool(ci_low > 0.0)`

### FR-2: DEAP Consensus Concordance Audit (`concordance.py`)
1. **Evaluation-Only Manifest Projection:**
   * Read **only** `("window_id", "subject_id", "valence_bin", "arousal_bin", "quadrant", "audit_is_concordant")` from `manifest.parquet` via `read_bounded_parquet()`.
   * Validate non-null `bool` dtype on `audit_is_concordant`, unique `window_id`, and exact `(subject_id, y_true)` alignment when joined on `window_id` with each evaluated model slice:
     * Always audit `(candidate_model_name, "vk")` and `(candidate_model_name, "final")`.
     * When `cfg.concordance_include_references == True` (default), also audit each `(ref_teacher_model_name, "vk")`, `(ref_teacher_model_name, "final")`, and `(cfg.reference_classical_model, "none")`.
2. **Concordant vs. Discordant Gap & Paired Subject-Level Bootstrap CI:**
   * Partition joined OOF rows into `concordant` (`audit_is_concordant == True`, count `n_concordant`) and `discordant` (`audit_is_concordant == False`, count `n_discordant`). Assert `n_concordant > 0` and `n_discordant > 0` on every `(protocol, target)` slice (and assert both groups contain `{0, 1}` when `balanced_accuracy` is evaluated on the pooled data); raise `EvaluationError` if violated.
   * For each `metric` in `cfg.concordance_reported_metrics` (`"balanced_accuracy"`, `"accuracy"`):
     * Compute pooled `score_concordant`, `score_discordant`, and `delta_concordance = score_concordant - score_discordant`.
     * Using the exact same deterministic per-protocol subject multiplicity matrix `W` (`(B, M)` from `protocol_seed`), aggregate per-subject concordant counts `(TP_c, FP_c, TN_c, FN_c)` and per-subject discordant counts `(TP_d, FP_d, TN_d, FN_d)` via `W @ C_conc` and `W @ C_disc`:
       * For `"accuracy"`: replicate $b$ is valid iff `N_conc_b > 0 and N_disc_b > 0`.
       * For `"balanced_accuracy"`: replicate $b$ is valid iff `P_conc_b > 0 and Neg_conc_b > 0 and P_disc_b > 0 and Neg_disc_b > 0`.
       * Enforce `valid_replicates >= math.ceil(cfg.min_valid_replicate_ratio * cfg.n_bootstrap)`; compute `deltas = score_conc_valid - score_disc_valid`, `ci_low`, `ci_high`, `p_value_one_sided = float(np.mean(deltas <= 0.0))`, and row-level `passed = bool(delta_concordance > cfg.concordance_min_delta and (not cfg.concordance_require_ci_low_positive or ci_low > 0.0))`.

### FR-3: Gate 1 Aggregation, Explicit PyArrow Output Contracts & Four-Gate Verifier (`schemas.py`, `verifier.py`)
1. **Non-Nullable PyArrow Parquet Outputs (`compression="zstd"`):**
   * **`bootstrap_comparisons.parquet`** (sorted canonically by `(protocol, checkpoint_type, reference_model, target, metric)` — `108` rows under `configs/eval/default.yaml`):
     * `protocol: string`, `checkpoint_type: string` (`"vk"` | `"final"`), `candidate_model: string`, `reference_model: string`, `target: string` (`"valence"` | `"arousal"` | `"stress"`), `metric: string` (`"auroc"` | `"balanced_accuracy"` | `"macro_f1"`), `n_subjects: int64`, `n_windows: int64`, `candidate_score: float64`, `reference_score: float64`, `delta_obs: float64`, `ci_low: float64`, `ci_high: float64`, `p_value_one_sided: float64`, `valid_replicates: int64`, `passed: bool` (all `nullable=False`).
   * **`concordance_audit.parquet`** (sorted canonically by `(protocol, model_name, checkpoint_type, target, metric)` — `90` rows under `configs/eval/default.yaml`, empty 0-row schema-valid table iff `concordance_enabled == False`):
     * `protocol: string`, `model_name: string`, `checkpoint_type: string` (`"vk"` | `"final"` | `"none"`), `target: string` (`"valence"` | `"arousal"` | `"stress"`), `metric: string` (`"balanced_accuracy"` | `"accuracy"`), `n_subjects: int64`, `n_windows: int64`, `n_concordant: int64`, `n_discordant: int64`, `score_concordant: float64`, `score_discordant: float64`, `delta_concordance: float64`, `ci_low: float64`, `ci_high: float64`, `p_value_one_sided: float64`, `valid_replicates: int64`, `passed: bool` (all `nullable=False`).
   * **`eval_audit.json` (`EvalAuditReport`):** Stamps `schema_version="1.0"`, `dataset`, `candidate_mode`, `candidate_model`, `reference_teacher_modes`, `reference_classical_model`, `is_synthetic`, `n_subjects`, `n_windows`, `n_bootstrap`, `ci_level`, `primary_metric`, `bootstrap_gating_targets`, `gating_checkpoints`, `concordance_enabled`, `concordance_metric`, `concordance_min_delta`, `concordance_gating_targets`, `concordance_aggregation`, `concordance_require_ci_low_positive`, `seed`, `generated_at_utc`, `git_sha`, `config_hash`, `eval_config_hash` (`SHA-256` of canonical `EvalConfig` JSON), `manifest_sha256`, `split_sha256_by_protocol`, `candidate_oof_sha256`, `candidate_teacher_audit_sha256`, `reference_teacher_oof_sha256_by_mode: dict[EvalReferenceTeacherMode, str]`, `reference_teacher_audit_sha256_by_mode: dict[EvalReferenceTeacherMode, str]`, `reference_classical_oof_sha256`, `reference_classical_summary_sha256`, `bootstrap_parquet_sha256`, `concordance_parquet_sha256`, `bootstrap_row_count`, `concordance_row_count`, `gate1_summary: Gate1CheckSummary` (recording `bootstrap_checks_passed`, `bootstrap_checks_total`, `concordance_checks_passed`, `concordance_checks_total`, `failed_bootstrap_slices: tuple[str, ...]`, `failed_concordance_slices: tuple[str, ...]`, `min_bootstrap_ci_low: float`, `min_concordance_delta: float`), `gate1_bootstrap_passed`, `gate1_concordance_passed`, `gate1_overall_passed`, `cache_hit`, `elapsed_sec`, `dvc_status`, `mlflow_run_id`, `passed`, `errors`, `warnings`.
   * **Exact Gate 1 Boolean Roll-Up Rules (`gate1_bootstrap_passed`, `gate1_concordance_passed`, `gate1_overall_passed`):**
     * **`gate1_bootstrap_passed`:** Filter `bootstrap_comparisons.parquet` to `candidate_model == expected_candidate_model`, `metric == cfg.primary_metric`, `checkpoint_type in cfg.gating_checkpoints`, and `target in cfg.bootstrap_gating_targets` (`3 × 2 × 2 × 2 = 24` checks under default config). Each row passes iff `row.ci_low > 0.0` (`row.passed == True`); failed slices are recorded in canonical order as `f"{protocol}/{checkpoint_type}/vs_{reference_model}/{target}"`, `min_bootstrap_ci_low` is the minimum `ci_low` across gated slices, and `gate1_bootstrap_passed == (bootstrap_checks_passed == bootstrap_checks_total)`.
     * **`gate1_concordance_passed`:** If `not cfg.concordance_enabled`, `concordance_checks_passed = 0`, `concordance_checks_total = 0`, `min_concordance_delta = 0.0`, and `gate1_concordance_passed = True`. Otherwise, filter candidate rows to `model_name == expected_candidate_model`, `checkpoint_type in cfg.gating_checkpoints`, `metric == cfg.concordance_metric`, and `target in cfg.concordance_gating_targets`:
       * When `cfg.concordance_aggregation == "target_mean"` (default): group by `(protocol, checkpoint_type)` (`3 × 2 = 6` checks under default config), compute $\bar{\Delta}_{\text{conc}}(p, c) = \frac{1}{|T_{\text{gate}}|} \sum_{t \in T_{\text{gate}}} \Delta_{\text{conc}}(p, c, t)$ (and, if `cfg.concordance_require_ci_low_positive == True`, compute the paired target-mean subject-bootstrap `ci_low_mean` over joint valid replicates using `protocol_seed`'s subject multiplicity matrix `W`, requiring `valid_joint_replicates >= math.ceil(cfg.min_valid_replicate_ratio * cfg.n_bootstrap)`). Each `(p, c)` group passes iff $\bar{\Delta}_{\text{conc}}(p, c) > \text{cfg.concordance\_min\_delta}$ (and `ci_low_mean > 0.0` when `concordance_require_ci_low_positive == True`); failed groups record `f"{protocol}/{checkpoint_type}/mean({'+'.join(cfg.concordance_gating_targets)})"`, and `min_concordance_delta` is $\min_{p,c} \bar{\Delta}_{\text{conc}}(p, c)$.
       * When `cfg.concordance_aggregation == "per_slice"`: evaluate each `(protocol, checkpoint_type, target)` row individually (`3 × 2 × 2 = 12` checks) using `row.passed`, recording failures as `f"{protocol}/{checkpoint_type}/{target}"` and `min_concordance_delta` across gated rows.
       * `gate1_concordance_passed == (concordance_checks_passed == concordance_checks_total)`, and `gate1_overall_passed == (gate1_bootstrap_passed and gate1_concordance_passed)`.
2. **Four-Gate Read-Only Verification (`verify_eval()`):**
   * **Gate 1 — Provenance, Symlink/Size Bounds, Zero-Orphan Directory & Schema Completeness:** Rejects symlinks and oversized files (`max_parquet_bytes`, `max_audit_json_bytes`), asserts `eval_dir` contains strictly `{"bootstrap_comparisons.parquet", "concordance_audit.parquet", "eval_audit.json"}` (zero leftover `.staging_*`, `.backup_*`, or lock files), validates `eval_audit.json`, exact PyArrow schemas/non-nullability, `--strict-full` (or non-synthetic) expected subject/window counts, `eval_config_hash`, `bootstrap_parquet_sha256` / `concordance_parquet_sha256` digests, live upstream hash + `passed == True` parity against `manifest.parquet`, `P1-S04` splits (`assert_no_leakage()`), `P1-S06` `baseline_summary.json` + `oof_predictions.parquet`, and `P1-S11`/`P1-S13` `teacher_audit.json` + `oof_predictions.parquet` (`candidate_mode` and `reference_teacher_modes`), and controlled Teacher ablation parity (`trainer` and shared-modality `modality_provenance` equality between candidate and reference Teachers).
   * **Gate 2 — Comparison & Concordance Coverage Completeness:** Asserts canonical sort order, zero duplicate keys, exact expected `(protocol, checkpoint_type, candidate_model, reference_model, target, metric)` key set in `bootstrap_comparisons.parquet` (`len(protocols) * 2 * (len(reference_teacher_modes) + 1) * 3 * len(reported_metrics) = 108` under default config), and exact expected `(protocol, model_name, checkpoint_type, target, metric)` key set in `concordance_audit.parquet` (`len(protocols) * (2 + (2 * len(reference_teacher_modes) + 1 if concordance_include_references else 0)) * 3 * len(concordance_reported_metrics) = 90` under default config), plus `n_concordant + n_discordant == n_windows` matching each protocol's live `role == "test"` count.
   * **Gate 3 — Numerical Hygiene & Interval Monotonicity:** Asserts zero `NaN` or `Inf` across all numeric columns, `candidate_score, reference_score, score_concordant, score_discordant in [0.0, 1.0]`, `delta_obs, delta_concordance, ci_low, ci_high in [-1.0, 1.0]`, `ci_low <= ci_high + 1e-12`, `0.0 <= p_value_one_sided <= 1.0`, and `math.ceil(min_valid_replicate_ratio * n_bootstrap) <= valid_replicates <= n_bootstrap` (emitting a structured warning — rather than a false error — if finite-sample cluster-bootstrap bias places `delta_obs` or `delta_concordance` outside `[ci_low, ci_high]`).
   * **Gate 4 — Deterministic Seeded Recomputation & Verdict Consistency:** Re-executes the seeded bootstrap and concordance engines against live upstream Parquet inputs and asserts all persisted numeric columns agree within `cfg.metric_verify_atol` (`1e-9`), every row-level `passed` boolean matches its formula, and `gate1_summary`, `gate1_bootstrap_passed`, `gate1_concordance_passed`, and `gate1_overall_passed` match `eval_audit.json` $100\%$.

### FR-4: Unified Intuitive CLI (`samav eval ...`)
1. **`uv run samav eval run <dataset> [--candidate-mode multimodal|full_multimodal] [--synthetic] [--strict-full] [--force] [--dry-run] [--skip-cloud] [--skip-dvc] [--fail-on-gate] [--format text|json] [--data-dir ...] [--processed-dir ...] [--splits-dir ...] [--baselines-dir ...] [--teacher-root ...] [--eval-dir ...] [--config-dir ...] [-o KEY=VAL]`**
   * `--dry-run`: calls `plan_eval_dry_run()` (`EvalDryRunPlan`), validating upstream paths, symlink guards, `assert_no_leakage()`, and upstream SHA-256 parity without acquiring the lock, writing files, or contacting MLflow/DVC, rendering a **Rich** dry-run plan table (or JSON).
   * Live run: acquires sibling lock `eval_dir.parent / f".{candidate_mode}.eval.lock"`, short-circuits on a staleness-proof verified cache hit when `not force`, stages outputs to `.staging_<uuid>_*`, verifies staged artifacts across Gates 1–4, atomically promotes via backup/swap (`eval_audit.json` committed last), checks `dvc status` post-swap, logs summary params/metrics + `eval_audit.json` to `dev` **MLflow** (unless `--skip-cloud`), and prints a **Rich** Gate 1 Scorecard table (or JSON).
   * Exits `0` if pipeline + 4-gate verifier succeed (`report.passed == True`), or exits `1` if `--fail-on-gate` is passed and `report.gate1_overall_passed == False` (or on any `EvaluationError`).
2. **`uv run samav eval verify <dataset> [--candidate-mode multimodal|full_multimodal] [--synthetic] [--strict-full] [--skip-dvc] [--format text|json] [--data-dir ...] [--processed-dir ...] [--splits-dir ...] [--baselines-dir ...] [--teacher-root ...] [--eval-dir ...] [--config-dir ...] [-o KEY=VAL]`**
   * Read-only 4-gate verification printing a **Rich** summary table (or JSON) and exiting `0` (`passed == True`) or `1` (`passed == False`).

### FR-5: SAMAV Workbench UI — Page 10 (`10_gate1_evaluation.py`)
Add `src/samav/ui/pages/10_gate1_evaluation.py`, `src/samav/ui/eval_helpers.py`, and update `src/samav/ui/app.py`:
1. **Gate 1 Scorecard Banner:** Clear status cards for **Overall Gate 1 Verdict**, **Bootstrap Lift vs. Classical (`ci_low > 0`)**, **Bootstrap Lift vs. EEG-Only (`ci_low > 0`)**, and **DEAP Concordance Gap (`> 5 pp`)** across **LOSO**, **LSO**, and **Bi-Disjoint** (showing pass counts e.g. `24/24` bootstrap slices and `6/6` target-mean concordance checks — or `12/12` under `per_slice` — alongside `dvc_status` and `cache_hit`).
2. **1-Click Evaluation Trigger (Sidebar, Namespaced `eval_*` Keys):** Select dataset (`deap`), mode (`Synthetic` / `Real`), candidate mode (`multimodal` / `full_multimodal`), `n_bootstrap`, `force`, and `skip_cloud` (auto-locked `True` when `Synthetic` or `SAMAV_SKIP_CLOUD=1`), and click **Run Gate 1 Evaluation** (invoking `run_eval_pipeline()` directly inside `st.spinner(...)` without importing `samav.cli`).
3. **Interactive Bootstrap CI Forest Plot (Plotly):** Filterable by `protocol`, `metric` (defaulting to `primary_metric`), and `reference_model`; renders horizontal error-bar forest plots of $\Delta_{\text{obs}}$ with $95\%$ CI whiskers (`[ci_low, ci_high]`) and a bold vertical reference line at `0.0`, comparing **$V_K$** vs. **Fixed Final Epoch** across `valence`, `arousal`, and `stress`.
4. **DEAP Concordance Bar Chart & Filterable Audit Tables (Plotly):** Grouped bar chart of Concordant vs. Discordant accuracy (`score_concordant` vs. `score_discordant`, plus $\Delta_{\text{conc}}$ $95\%$ CI hover tooltips) with an annotated $+5\text{ pp}$ threshold callout, paired with filterable bootstrap and concordance tables, `lstat()` `StatToken` `@st.cache_data` invalidation across all local + upstream files, clean `st.info` empty-state CLI instructions when artifacts are not yet generated, and explicit `st.error` rendering (never swallowed) when an artifact is corrupt, oversized, or symlinked.

---

## 5. Foundational MLOps, Layer Isolation, and CI/CD Hooks

* **Repository Hygiene (`.gitignore` & `tests/test_repo_hygiene.py`):** Adds `data/eval/` to `.gitignore`, `REQUIRED_GITIGNORE_PATTERNS`, and `dummy_ignored_paths` in `test_gitignore_sandbox_blocks_biosignals_artifacts_and_secrets`.
* **DVC Stage (`dvc.yaml`):** Adds `eval_deap_r1_2` with `--skip-cloud --skip-dvc` (satisfying `test_repo_hygiene.py` DVC stage guards and linking upstream stage directory outputs cleanly in `dvc dag`):
  ```yaml
  eval_deap_r1_2:
    cmd: uv run samav eval run deap --candidate-mode multimodal --skip-cloud --skip-dvc
    deps:
      - configs/eval/default.yaml
      - src/samav/eval
      - data/processed/deap/manifest.parquet
      - data/splits/deap
      - data/baselines/deap
      - data/teacher/deap/multimodal
      - data/teacher/deap/eeg_only
    outs:
      - data/eval/deap/multimodal
  ```
* **MLflow Lineage (`samav-eval`):** Logs flat non-colliding `eval_*` summary params (`eval_candidate_mode`, `eval_candidate_model`, `eval_n_bootstrap`, `eval_primary_metric`, `eval_concordance_metric`, `eval_manifest_sha256`), compact `SAFE_IDENTIFIER_PATTERN`-compliant (`<= 64`-char, dot-separated, slash-free) numeric Gate 1 metrics (`gate1.overall_passed`, `gate1.bootstrap_passed`, `gate1.concordance_passed` as `1.0`/`0.0`, `gate1.min_bootstrap_ci_low`, `gate1.min_concordance_delta`, primary-metric bootstrap slices `b.{protocol}.{checkpoint_type}.{reference_model}.{target}.{delta|ci_low}` $\le 58$ chars, and candidate concordance slices `c.{protocol}.{checkpoint_type}.{target}.{delta|ci_low}` $\le 34$ chars), and `eval_audit.json` (`artifact_path="eval"`), isolating unreachable tracking server `SamavError`s as logged warnings (`mlflow_run_id=None`) identically to `P1-S11`.
* **AST & Subprocess Boundary Tests (`tests/test_boundaries.py`):**
  * `src/samav/eval/schemas.py` must be $100\%$ pure Pydantic v2 (forbidding `numpy`, `pyarrow`, `pandas`, `sklearn`, `scipy`, `torch`, `safetensors`, `hydra`, `omegaconf`, `boto3`, `mlflow`, `streamlit`, `plotly`, `typer`, `samav.teacher`, `samav.baselines`).
  * All `src/samav/eval/*.py` and `src/samav/cli/eval.py` must never import `torch`, `safetensors`, `pytorch_lightning`, `lightning`, `pandas`, `scipy`, `sklearn`, `mne`, `pyriemann`, `neurokit2`, `lightgbm`, `braindecode`, `huggingface_hub`, `transformers`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `samav.teacher`, `samav.features`, `samav.baselines.trainer`, `samav.baselines.pipeline`, or `samav.baselines.verifier` (preventing transitive `sklearn`/`scipy` loads from `samav.teacher.__init__` or `samav.baselines.trainer`; `src/samav/eval/*.py` additionally forbids `hydra`, `omegaconf`, `typer`, `samav.audit`, `scripts`, `tests`), verified by both static AST inspection and a subprocess `sys.modules` probe (`assert 'scipy' not in sys.modules; assert 'sklearn' not in sys.modules; assert 'torch' not in sys.modules`).
  * **Evaluation-Only `audit_is_concordant` Quarantine:** Static AST/token check in `tests/test_boundaries.py` asserts that across `src/samav/`, the identifier `audit_is_concordant` appears **only** in `src/samav/data/*`, `src/samav/eval/concordance.py`, and `src/samav/ui/pages/01_deap_inspector.py` (never in `splits/`, `features/`, `baselines/`, `embeddings/`, `normalization/`, `teacher/`, `eval/_io.py`, or Page 10).
* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds zero-cost PR checks immediately after the synthetic `samav teacher` step:
  1. `uv run samav eval run deap --synthetic --dry-run --skip-cloud --skip-dvc -o eval=fast_ci`
  2. `uv run samav eval run deap --synthetic --skip-cloud --skip-dvc -o eval=fast_ci`
  3. `uv run samav eval verify deap --synthetic --skip-dvc -o eval=fast_ci`
  4. Unit suites `tests/test_eval_bootstrap.py`, `tests/test_eval_concordance.py`, `tests/test_eval_verifier.py`, and `tests/test_ui_eval.py`.

---

## 6. Technology Stack (Scoped to P1-S12)

| Tool / Library | Target Version | Dependency Group | Role in P1-S12 |
| :--- | :--- | :--- | :--- |
| **NumPy & PyArrow** | `numpy >= 2.1`, `pyarrow >= 18.0` | Core | Vectorized subject-level cluster bootstrap, tie-aware Mann-Whitney AUROC, confusion-count metrics, and `zstd` Parquet I/O (`100%` `scipy`/`sklearn`/`pandas`-free). |
| **Pydantic & Hydra** | `>= 2.14` / `>= 1.3.8` | Core | Validates `EvalConfig`, `EvalAuditReport`, and CLI config composition (`default.yaml`, `fast_ci.yaml`). |
| **Typer & Rich** | `>= 0.15` / `>= 14.0` | Core | Extends `samav` CLI with `eval run` and `eval verify`. |
| **DVC & MLflow** | `>= 3.67.1` / `>= 3.18.0` | `mlops` / Core | Versions `data/eval/deap/multimodal` in `dev` S3 and logs Gate 1 metrics & `eval_audit.json` (`MAX_RUN_PARAMS = 384`). |
| **Streamlit & Plotly** | `>= 1.40` / `>= 5.24` | `ui` (optional) | Renders `10_gate1_evaluation.py` Gate 1 scorecard, forest plots, and concordance charts. |

---

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S12 is complete (and **Release R1.2** is feature-complete) when **all** seven criteria below pass:

- [ ] **One-Command Synthetic Dry-Run, Run & Verify Pass:** `uv run samav eval run deap --synthetic --dry-run --skip-cloud --skip-dvc -o eval=fast_ci`, `uv run samav eval run deap --synthetic --skip-cloud --skip-dvc -o eval=fast_ci`, and `uv run samav eval verify deap --synthetic --skip-dvc -o eval=fast_ci` exit with code `0` in `< 5 s` on CPU (plus cheap cache-hit idempotency and `--fail-on-gate` exit-code `1` coverage when a synthetic mock model fails Gate 1).
- [ ] **Paired Subject-Level Bootstrap & Pure-NumPy Metric Parity Verified:** `test_eval_bootstrap.py` proves `< 1e-12` parity between `_metrics.py` (`auroc`, `balanced_accuracy`, `macro_f1`, `accuracy`) and `sklearn.metrics` across continuous and tied predictions, identical subject draws paired across models, bitwise-identical seeded CIs independent of comparison call order, `ci_low > 0` (`passed == True`) on a synthetic superior model, `delta_obs == 0.0` (`passed == False`) on identical models, and graceful single-class replicate skipping + `< min_valid_replicate_ratio` failure.
- [ ] **DEAP Concordance Audit Verified:** `test_eval_concordance.py` proves accurate computation of Concordant vs. Discordant `balanced_accuracy` and `accuracy` + subject-bootstrap CIs using `audit_is_concordant`, single-class subset replicate handling, reference-model (`checkpoint_type="none"`) auditing, and pass/fail evaluation at `concordance_min_delta` (`0.05`).
- [ ] **Real DEAP R1.2 Evaluation Executed:** Running `samav eval run deap` on real `P1-S06` + `P1-S11` OOF predictions produces all `108` paired bootstrap rows and `90` concordance audit rows within the measured CPU budget (`~10–40 s`), passing `samav eval verify deap --strict-full`.
- [ ] **Verifier Catches Tampering, Orphans & Hash Drift:** `test_eval_verifier.py` proves `verify_eval()` fails loudly (`1`) on upstream `manifest_sha256` / `split_sha256` / `oof_sha256` drift, symlinked or oversized files, orphan files inside `eval_dir`, missing/duplicate comparison rows, `NaN`/`Inf` or inverted `ci_low > ci_high`, seeded recomputation drift, or tampered `passed` / `gate1_overall_passed` verdicts.
- [ ] **DVC, MLflow & Workbench Page 10 Verified:** `uv run --group mlops dvc dag` validates `eval_deap_r1_2`, `eval_audit.json` logs to `dev` **MLflow** within `MAX_RUN_PARAMS = 384`, and `tests/test_ui_eval.py` verifies `10_gate1_evaluation.py` (empty state, corrupt-audit error banner, and populated Gate 1 Scorecard, Forest Plot, and Concordance Chart via `AppTest`).
- [ ] **Quality Gates & CI Green:** `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`, `uv run pytest` (including `test_boundaries.py` with `scipy`/`sklearn`/`audit_is_concordant` isolation and `test_repo_hygiene.py`), and GitHub Actions CI pass offline with zero GPU or cloud credentials.

---

## 8. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S12 |
| :--- | :--- | :--- |
| **Window-Level Resampling Inflation** | Resampling windows instead of subjects produces artificially narrow CIs and false Gate 1 passes. | Group aligned OOF rows strictly by `subject_id` and resample whole subject clusters (`M` subjects with replacement). |
| **Evaluating Stale, Misaligned, or Confounded OOF Files** | Comparing Teacher and Classical models trained on different splits/manifests—or comparing a `torch`/`reve` Multimodal Teacher against a `mock`/`luna` EEG-Only Teacher—invalidates Gate 1. | Assert `passed == True`, exact `manifest_sha256`, `split_sha256_by_protocol`, `oof_sha256`, `(fold_id, window_id)`, `subject_id`, and `y_true` parity, plus `trainer` and shared-modality `modality_provenance` parity across Teachers pre-flight. |
| **Single-Class Bootstrap Draw Invalidating Metrics** | On 4-subject synthetic `bi_disjoint` (`s01` has `0` positive `stress` windows), ~`0.4%`–`6.3%` of draws lack a class in `y_true` or in `concordant`/`discordant` subsets. | Require both classes (`n_pos > 0 and n_neg > 0`) for valid `auroc`, `balanced_accuracy`, and `macro_f1` replicates, record `valid_replicates`, and fail loudly only below configurable `min_valid_replicate_ratio` (`0.85`). |
| **Finite-Sample Cluster-Bootstrap Bias False-Failing Gate 3** | Non-linear ratio/rank metrics (`AUROC`, `Macro-F1`) under cluster resampling can occasionally place $\Delta_{\text{obs}}$ slightly outside $[\text{P}_{2.5}(\Delta^*), \text{P}_{97.5}(\Delta^*)]$. | Enforce `ci_low <= ci_high` + exact seeded recomputation parity (`atol = 1e-9`) in Gate 4, emitting a structured bias warning rather than a false Gate 3 error if $\Delta_{\text{obs}} \notin [\text{ci\_low}, \text{ci\_high}]$. |
| **MLflow `MAX_RUN_PARAMS` Ceiling Overflow** | Pre-`P1-S12` `SamavConfig` + `RunBundle` already used `251 / 256` params, blocking `EvalConfig` and `R1.3`. | Raise `MAX_RUN_PARAMS` to `384` in `mlflow_client.py` and keep `EvalConfig` flat (`<= 26` fields; `276 / 384` total) with drift-guard tests. |
| **Concordance Audit Leakage** | Accidentally feeding `audit_is_concordant` back into splits, normalization, or training. | Enforce via AST/token scan in `tests/test_boundaries.py` that `audit_is_concordant` never appears outside `data/`, `eval/concordance.py`, and `ui/`. |

---

## 9. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition |
| :--- | :--- |
| **AST** | **Abstract Syntax Tree** — static code inspection used in `tests/test_boundaries.py` to enforce layer isolation. |
| **AUROC** | **Area Under the Receiver Operating Characteristic Curve** — threshold-independent binary ranking metric. |
| **CI** | **Confidence Interval** (95% bootstrap interval) or **Continuous Integration** (GitHub Actions PR checks). |
| **CLI** | **Command-Line Interface** — terminal commands (`samav eval ...`) used to run and verify Gate 1 evaluation. |
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary 32-subject multimodal dataset. |
| **DVC** | **Data Version Control** — tool that versions evaluation Parquet outputs in S3 outside Git. |
| **EDA / EEG / PPG** | **Electrodermal Activity / Electroencephalography / Photoplethysmography** — SAMAV's three physiological modalities. |
| **FR** | **Functional Requirement** — specific capability or behavior a feature story must deliver. |
| **HALV** | **High Arousal / Low Valence** — negative high-energy emotional quadrant corresponding to SAMAV's derived `stress` target. |
| **JSON** | **JavaScript Object Notation** — structured text format used for `eval_audit.json`. |
| **LOSO / LSO** | **Leave-One-Subject-Out / Leave-Stimulus-Out** — leak-free cross-validation split protocols from `P1-S04`. |
| **MLOps** | **Machine Learning Operations** — automated practices for data lineage, experiment tracking, and validation gates. |
| **OOF** | **Out-of-Fold** — held-out `role == "test"` predictions pooled across folds from `P1-S06` and `P1-S11`. |
| **pp** | **Percentage Points** — absolute difference between two accuracy proportions (e.g., $> 5\text{ pp}$ = $> 0.05$). |
| **RORO** | **Receive an Object, Return an Object** — functional design pattern passing typed Pydantic/dataclass request and response objects. |
| **S3** | **Simple Storage Service** — AWS object storage hosting DVC caches and MLflow artifacts. |
| **SAMAV** | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system. |
| **SHA-256** | **Secure Hash Algorithm (256-bit)** — cryptographic digest verifying upstream manifest, split, and OOF lineage. |
| **UI** | **User Interface** — browser-based SAMAV Workbench built with Streamlit and Plotly. |
| **$L_T$** | **Teacher Latent Representation** — compressed multimodal emotion embedding learned in `P1-S11`. |
| **$V_K$** | **Validation-Selected Checkpoint** — best epoch selected strictly on `role == "val"`, always evaluated alongside Fixed Final Epoch. |
