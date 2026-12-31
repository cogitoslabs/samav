---
title: "SAMAV Feature Spec P1-S17: Automated Gate 1 Check & @champion Teacher Freeze"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S17"
version: "0.3"
status: "Ready for Implementation"
date: 2026-12-31
tags:
  - SAMAV
  - phase-1
  - R1-3
  - feature-spec
  - P1-S17
  - gate-1
  - champion-freeze
  - mlflow-registry
  - MLOps
  - streamlit
aliases:
  - P1-S17 Spec
  - FS-P1-S17
  - SAMAV P1-S17 Gate 1 Freeze
---

# Feature Spec P1-S17: Automated Gate 1 Check & `@champion` Teacher Freeze

> [!abstract] Feature Summary
> This specification defines **P1-S17 (v0.3)**, the final story of **SAMAV Phase 1 (Release R1.3)**. It unifies all Phase 1 scientific and integrity evidence—**DEAP** paired bootstrap CI & concordance (**P1-S12** / **P1-S13**), **DENS** native & zero-shot `DEAP -> DENS` cross-dataset transfer (**P1-S15**), and **DEAP/DENS** trial-disjoint subject-identity suppression (**P1-S16**)—into a single $100\%$ pure-Python/NumPy, `torch`/`safetensors`/`scipy`/`sklearn`/`pandas`/`mlflow`-free **Gate 1 Go/No-Go & Lineage Verification Engine** (`src/samav/eval/gate1.py`). It materializes a cryptographically verified **Phase 1 Teacher Freeze Bundle** (`data/[synthetic/]registry/teacher_champion/`) containing `champion_manifest.json` and `gate1_report.json` (pinning every `.safetensors` checkpoint, `teacher_latents.parquet`, `oof_predictions.parquet`, `fold_stats.parquet`, input embedding Parquet, and `encoder_config_hash` needed by **Phase 2 Student Distillation**), and—when Gate 1 passes on real data with `--freeze` and `not skip_cloud`—registers the bundle under `samav-teacher-deap` and assigns the **`@champion`** alias in the **MLflow 3.x Model Registry** via `src/samav/tracking/mlflow_client.py`. It is verifiable via `samav eval gate1` / `samav eval verify-gate1` and **Page 15 (`15_gate1_freeze.py`)** in the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S17` |
| **Version** | `0.3` (Spec-reviewed & approved against live `P1-S11`–`P1-S16` schemas, `mlflow 3.18.1` Registry API, `.gitignore`/`dvc.yaml`/`.github/workflows/ci.yml` hygiene, and live on-disk `data/` audits: locked **Option 1A** R1.2-parity `full_multimodal` comparison + 12-cell `"auto"` tie-breaker + diagnostic Native DENS and **Option 2A** always-write local freeze bundle + `--freeze`/`--allow-diagnostic-freeze` guardrails; `SPEC-1`–`SPEC-11` closed) |
| **Phase / Release** | Phase 1 / R1.3 (Multi-Sensor & Cross-Dataset Teacher — Final Phase 1 Exit Gate) |
| **Dependencies** | `P1-S11` (Multimodal Teacher), `P1-S12` (DEAP Bootstrap CI & Concordance), `P1-S13` (Full-Multimodal + EDA), `P1-S15` (DENS Native & Zero-Shot Transfer), `P1-S16` (Subject-Identity Linear Probe Audit) |
| **Unblocks** | **Phase 2 (`R2.1`–`R2.3` — BioX-Bridge Student Distillation from Frozen `@champion` $L_T$, Logits & Decision Heads)** |

---

## 1. Solution Validation & Design Decisions

### 1.1 Core Engineering Decisions

Five architectural choices were validated against SAMAV's *"start simple, modular, zero-leakage"* philosophy and the live **P1-S11**–**P1-S16** codebase contracts:

1. **Pure Read-Only Aggregator + Exact Field-Level Cross-Story Lineage Graph (Zero Statistical Recomputation):**
   - *Validation:* **P1-S12**, **P1-S13**, **P1-S15**, and **P1-S16** already persist strict, 4-gate-verified audit reports (`eval_audit.json`, `transfer_audit.json`, `identity_probe_audit.json`, `teacher_audit.json`) and Parquet summaries (`bootstrap_comparisons.parquet`, `concordance_audit.parquet`). Re-running $B = 2{,}000$ bootstrap replicates or Ridge linear probes inside Gate 1 would duplicate logic and slow down CI.
   - *Live Contract Alignment (`SPEC-3`):* Inspection of live `src/samav/eval/schemas.py` confirmed:
     - `EvalAuditReport` does **not** carry a `trainer` field (it links to `TeacherAuditReport` via `candidate_teacher_audit_sha256`, `candidate_oof_sha256`, `reference_teacher_audit_sha256_by_mode`, and `reference_teacher_oof_sha256_by_mode`).
     - `TransferAuditReport` does **not** carry `split_sha256_by_protocol` (zero-shot transfer reads no target splits), and because DENS has `0` EDA channels (`TransferMode = Literal["multimodal", "eeg_only"]`), `source_teacher_audit_sha256_by_mode` never contains `"full_multimodal"`. When `champion_mode == "full_multimodal"`, DEAP-to-Transfer lineage bridges cryptographically via `deap_full_eval.reference_teacher_audit_sha256_by_mode["multimodal" | "eeg_only"] == transfer_audit.source_teacher_audit_sha256_by_mode["multimodal" | "eeg_only"]` plus shared `("eeg", "ppg")` `modality_provenance` (`encoder_name`, `embedding_dim`, `encoder_config_hash`, `input_parquet_sha256`, `fold_stats_sha256`).
   - *Decision:* `src/samav/eval/gate1.py` is a $100\%$ pure-Python/NumPy/PyArrow (`torch`/`safetensors`/`scipy`/`sklearn`/`pandas`/`mlflow`-free) aggregator that reads upstream audit JSONs (and DEAP `bootstrap_comparisons.parquet` for candidate scoring), verifies `passed == True` on every upstream audit, enforces both **DEAP** and **DENS** cross-story SHA-256 lineage parity, and evaluates the unified Gate 1 checklist in $< 0.5\text{ s}$ on CPU.

2. **One-Way Cryptographic Hash DAG & `data_dir`-Anchored Safe POSIX Paths (`SPEC-4`):**
   - *Validation:* Putting `gate1_report_sha256` inside `champion_manifest.json` while putting `champion_manifest_sha256` inside `gate1_report.json` creates an impossible circular SHA-256 cycle. Furthermore, `TeacherAuditReport.fold_records` stores checkpoint paths relative to `teacher_dir` (`checkpoints/<protocol>/fold_<k>/best_val.safetensors`), whereas Phase 2 distillation also needs `manifest.parquet`, `splits/<protocol>.parquet`, `fold_stats.parquet`, and frozen input embedding Parquets across sibling directories under `data_dir`.
   - *Decision:*
     - Enforce a strict **1-way cryptographic DAG**: `upstream frozen files (.safetensors, parquets, audits)` $\rightarrow$ `champion_manifest.json` $\rightarrow$ `gate1_report.json` (`gate1_report.json` pins `champion_manifest_sha256`; `champion_manifest.json` has zero circular reference back to `gate1_report.json`).
     - Normalize **every** `*_rel_path` in `ChampionTeacherManifest` to a traversal-free POSIX relative path anchored to `deap_data_dir` (e.g., `"teacher/deap/full_multimodal/checkpoints/loso/fold_0/best_val.safetensors"` on real runs or `"synthetic/teacher/deap/..."` on `--synthetic` runs), verified on disk against its pinned SHA-256 digest and F32 `.safetensors` tensor-shape header (`expected_teacher_tensor_shapes`).

3. **Explicit Candidate Selection (`multimodal` vs. `full_multimodal` vs. `auto`) With Config-Driven Rollup:**
   - *Decision:* Support `gate1_candidate_mode: Literal["auto", "multimodal", "full_multimodal"] = "auto"` in `EvalConfig` / `configs/eval/gate1.yaml` using the locked **Option 1A** R1.2-parity comparison and 12-cell `"auto"` tie-breaker in **§2**. In `"auto"` mode, an absent `full_multimodal` directory falls back cleanly to `multimodal` with an explicit `selection_reason`, whereas an on-disk `full_multimodal` directory that is corrupt, symlinked, or has `passed == False` **fails fast** with `EvaluationError` rather than silently masking tampering.

4. **Protocol-Isolated Single-Run MLflow 3.x `@champion` Registration (`SPEC-6`):**
   - *Validation:* `tests/test_boundaries.py` (`test_mlflow_sdk_isolated_to_tracking_adapter`) permits importing `mlflow` **only** inside `src/samav/tracking/_mlflow_adapter.py`, while `src/samav/eval/{transfer,identity_probe}.py` consume `samav.tracking.mlflow_client` (`TrackingBackend` protocol). Live `mlflow 3.18.1` supports `MlflowClient.create_registered_model`, `create_model_version`, and `set_registered_model_alias` across both SQLite and PostgreSQL + S3 backends.
   - *Decision:* Extend `TrackingBackend` (`mlflow_client.py`) and `MlflowTrackingBackend` (`_mlflow_adapter.py`) with `register_run_model_version(...) -> str`. During `run_gate1_pipeline()`, open a single `mlflow_run` (when `not skip_cloud`), upload `champion_manifest.json` under `artifact_path="champion_bundle"`, conditionally register `samav-teacher-deap` and bind `@champion` (strictly blocked whenever `is_synthetic == True` or `gate1_overall_passed == False`), persist the resulting `mlflow_run_id`, `mlflow_model_name`, `mlflow_model_version`, and `mlflow_alias` directly inside `gate1_report.json`, and upload `gate1_report.json` to the same `champion_bundle` artifact directory before closing the run.

5. **Hermetic Multi-Root Path Resolution & `.gitignore` / DVC Hygiene (`SPEC-5`):**
   - *Validation:* In `.github/workflows/ci.yml`, synthetic DEAP artifacts reside in `data/synthetic/...` while synthetic DENS, `deap_to_dens` transfer, and DENS identity-probe artifacts reside in ephemeral `${SMOKE_TMP_DIR}/synthetic/...`. Meanwhile, `tests/test_repo_hygiene.py` enforces that every `dvc.yaml` output root `data/<subdir>/` appears in `.gitignore` (`REQUIRED_GITIGNORE_PATTERNS`).
   - *Decision:* Add `data/registry/` to `.gitignore` and `tests/test_repo_hygiene.py`, and support `--data-dir` plus per-root `--deap-data-dir`, `--dens-data-dir`, `--transfer-dir`, and `--registry-dir` overrides on `samav eval gate1` and `samav eval verify-gate1`.

---

## 2. Locked Gating, Selection & Freeze Policies (`SPEC-1` / `OQ-1` & `SPEC-2` / `OQ-2` Resolved)

Per spec review (`2026-12-31`) and empirical verification against live workspace artifacts (`data/eval/**`, `data/teacher/**`), `Phase 1 Implementation Plan.md` §3.3, and `P1-S13`–`P1-S16` conventions, **Option 1A** and **Option 2A** are locked:

| Decision Area | Locked Choice | Rationale & Empirical Verification |
| :--- | :--- | :--- |
| **`full_multimodal` DEAP Primary Comparison (`SPEC-1` — Option 1A)** | Set `gate1_deap_use_r12_equiv_for_full_mm: true`. Evaluate `deap_primary_eval` for both `multimodal` and `full_multimodal` on the **identical 24 R1.2 reference slices** (`vs eeg_only_teacher` & `vs multimodal_classical` across `loso`/`lso`/`bi_disjoint` $\times$ `vk`/`final` $\times$ `valence`/`arousal` from verified `bootstrap_comparisons.parquet`) + `gate1_concordance_passed`, while reporting `full_multimodal` vs. `multimodal` (`12` head-to-head slices) as marginal EDA lift. | Directly matches `Phase 1 Implementation Plan.md` §3.3 (*"meets or improves upon all R1.2 statistical superiority and Concordance gates on DEAP"*) without penalizing `full_multimodal` when EDA is neutral on `valence`. |
| **Deterministic `"auto"` Candidate Tie-Breaking (`SPEC-1` — Option 1A)** | Rank candidates by `(deap_primary_eval_passed: bool, mean_gated_primary_metric: float)` where `mean_gated_primary_metric` is the unweighted mean `candidate_score` (`auroc`) across the `12` unique gated `(protocol, checkpoint_type, target)` cells. Select `full_multimodal` iff its tuple exceeds `multimodal`'s by `> metric_verify_atol` (`1e-9`), preferring parsimonious 2-modality `multimodal` on ties or when `full_multimodal` is absent (failing fast with `EvaluationError` if `full_multimodal` is present on disk with `passed == False`). | Deterministic, parsimonious on ties, and tamper-safe (never silently masks a corrupt `full_multimodal` directory). |
| **Gate 1 Checklist Defaults & `dens_native_eval` Weight (`SPEC-1` — Option 1A)** | In `configs/eval/gate1.yaml`, default `gate1_require_deap_eval: true`, `gate1_require_transfer: true` (`12/12` `DEAP -> DENS` above-chance transfer), `gate1_require_identity_probe: true` (DEAP & DENS `lso` relative suppression), `cross_story_lineage_parity: required=True` (always required), and **`gate1_require_dens_native: false`** (`gate1_audit_dens_native: true`). | Still verifies Native DENS `passed == True` integrity and DENS cross-story lineage parity while preventing the underpowered `27`-subject / `148`-window truncated DENS `bi_disjoint` split from blocking Gate 1; all `gate1_require_*` flags remain configurable in YAML. |
| **Local Bundle Materialization & `--freeze` / `--allow-diagnostic-freeze` (`SPEC-2` — Option 2A)** | Always materialize both `champion_manifest.json` and `gate1_report.json` under `data/[synthetic/]registry/teacher_champion/` on non-`--dry-run` runs. Stamp `status = "champion"` **iff** `gate1_overall_passed == True and not is_synthetic and passed`; otherwise stamp `status = "diagnostic_only"`.<br>- Without `--freeze`: evaluates Gate 1, writes local bundle, logs optional non-fatal MLflow tracking run (`samav-eval`, **no** Model Registry version/alias) when `not skip_cloud`, and exits `0` on integrity `passed == True` (or `1` if `--fail-on-gate` and `gate1_overall_passed == False`).<br>- With `--freeze`: requires `gate1_overall_passed == True` (exiting `1` if `False` unless `--allow-diagnostic-freeze` is explicitly passed). Registers `samav-teacher-deap` and binds **`@champion`** **only** when `status == "champion"` and `not skip_cloud`; `--allow-diagnostic-freeze` writes `status = "diagnostic_only"` and **never** registers `@champion`. | Keeps `dvc repro gate1_freeze`, synthetic CI, `verify-gate1`, and Page 15 deterministic with a fixed 2-file output contract while making `@champion` in MLflow and `status="champion"` on disk impossible to forge on synthetic or failed-gate runs. |

### Empirical Snapshot of Live Workspace Artifacts (`data/` as of `2026-12-31`)

| Upstream Audit Artifact | On-Disk Status | Integrity (`passed`) | Current Scientific Gate Field | Live Details & Context |
| :--- | :--- | :--- | :--- | :--- |
| **DEAP `multimodal` (`P1-S12`)** (`data/eval/deap/multimodal/eval_audit.json`) | Present (`reve` + `normwear2`) | `True` | `gate1_overall_passed = False` | Bootstrap `0/24` (`min_ci_low = -0.1739`); Concordance `0/6` (`min_delta = +0.0228` vs. `+0.05` bar). |
| **DEAP `full_multimodal` (`P1-S13`)** (`data/eval/deap/full_multimodal/eval_audit.json`) | Present (`reve` + `normwear2` + `edamame`) | `True` | `gate1_overall_passed = False` | Bootstrap `0/36` (36-slice audit includes `vs multimodal`); Concordance `1/6` (`min_delta = +0.0122`). |
| **DENS Native `multimodal` (`P1-S15` Track A)** (`data/eval/dens/multimodal/eval_audit.json`) | Present (`luna` + `normwear2`, `27` subj / `636` win) | `True` | `gate1_overall_passed = False` | Bootstrap `4/24` (`min_ci_low = -0.2731`); Concordance `1/6` (`min_delta = -0.0805`); `5` low-replicate warnings on `148`-window `bi_disjoint` split. |
| **Zero-Shot `DEAP -> DENS` (`P1-S15` Track B)** (`data/eval/transfer/deap_to_dens/transfer_audit.json`) | **Not yet run on disk** | — | — | Live DEAP Teachers used `eeg_encoder="reve"` (`D=512`), whereas live `data/embeddings/dens/eeg/` currently has `luna` (`D=256`); `dvc.yaml` defines `embed_dens_eeg_reve` and `luna`-based DEAP Teachers. |
| **DEAP Identity Probe (`P1-S16`)** (`data/eval/identity_probe/deap/identity_probe_audit.json`) | Present (`reve` + `normwear2` + `edamame`) | `True` | `suppression_vs_raw_passed = True` (`4/4`, `+12.8` to `+40.8 pp`) | On-disk JSON was generated with non-default override `probe_require_below_cap=True` (`probe_ridge_alpha=100.0`), yielding `identity_probe_overall_passed=False`; re-running with locked `configs/eval/identity_probe.yaml` (`probe_require_below_cap=False`) yields `True`. |
| **DENS Identity Probe (`P1-S16`)** (`data/eval/identity_probe/dens/identity_probe_audit.json`) | Present (`luna` + `normwear2`) | `True` | `identity_probe_overall_passed = True` (`2/2`) | `lso` relative suppression `+44.4` to `+51.3 pp` (`balanced_acc = 0.2842–0.3535`). |

---

## 3. Objective and Scope

### 3.1 Objective
Automate the Phase 1 **Gate 1 Go/No-Go** check and cross-story cryptographic lineage audit across DEAP, DENS, zero-shot `DEAP -> DENS` transfer, and subject-identity linear probes, materialize an immutable Phase 2 Teacher handoff manifest (`champion_manifest.json` + `gate1_report.json`), and promote verified real-data Teachers to **`@champion`** in the **MLflow 3.x Model Registry**.

### 3.2 In Scope (P1-S17)
- **Configuration & Schema Extensions (`src/samav/config/schema.py`, `configs/eval/gate1.yaml`, `src/samav/eval/schemas.py`, `src/samav/eval/verifier.py`):**
  - Add 12 bounded defaulted `gate1_*` fields to `EvalConfig` (keeping flattened `SamavConfig` at `333 / 384` `MAX_RUN_PARAMS` — `51` slots of headroom).
  - Exclude `("transfer_", "probe_", "gate1_")` in `compute_eval_config_hash()` (`src/samav/eval/verifier.py`) so all existing `data/eval/{deap,dens}/*`, `data/eval/transfer/*`, and `data/eval/identity_probe/*` caches remain $100\%$ bit-identical, and define `compute_gate1_config_hash()`.
  - Add `configs/eval/gate1.yaml` inheriting `defaults: [/eval/default@_here_, _self_]`.
  - Add `Gate1CandidateModeChoice`, `Gate1CheckName`, `FreezeBundleStatus`, `UpstreamChampionTeacherAudit`, `Gate1CheckItem`, `Gate1LineageSummary`, `FrozenModalityRecord`, `FrozenFoldCheckpointRecord`, `ChampionTeacherManifest`, `Gate1Report`, `Gate1DryRunPlan`, and `Gate1VerificationResult` Pydantic v2 schemas (`strict=True, extra="forbid", frozen=True`) to `src/samav/eval/schemas.py`.
- **Gate 1 Aggregator, Deep Lineage Verifier & Freeze Writer (`src/samav/eval/gate1.py`):**
  - Reads and validates upstream integrity (`passed == True`, non-symlinked, bounded size) across DEAP eval (`multimodal` and/or `full_multimodal`), DENS native eval, `DEAP -> DENS` zero-shot transfer, DEAP & DENS identity probes, and DEAP/DENS `teacher_audit.json`.
  - Enforces exact field-level **DEAP + DENS Cross-Story SHA-256 Lineage Parity** (§4.3), including controlled-ablation bridge parity when `champion_mode == "full_multimodal"`.
  - Verifies every frozen artifact referenced by `ChampionTeacherManifest` (`manifest.parquet`, `splits/{loso,lso,bi_disjoint}.parquet`, `oof_predictions.parquet`, `teacher_latents.parquet`, per-modality input embedding Parquets & `fold_stats.parquet`, and every fold's `best_val.safetensors` & `final_epoch.safetensors` SHA-256 + F32 `.safetensors` header tensor shapes).
  - Atomically writes `champion_manifest.json` and `gate1_report.json` under `data/[synthetic/]registry/teacher_champion/` guarded by sibling lock `data/[synthetic/]registry/.teacher_champion.gate1.lock`.
  - Implements read-only 4-gate `verify_gate1()` (`evaluate_gate1_dir()`).
- **MLflow 3.x `@champion` Registry Extension (`src/samav/tracking/_mlflow_adapter.py`, `src/samav/tracking/mlflow_client.py`):**
  - Extends `TrackingBackend` and `MlflowTrackingBackend` with `register_run_model_version(...) -> str` (keeping `mlflow` strictly isolated inside `_mlflow_adapter.py`).
  - Adds `ChampionRegistrationResult` and `register_champion_teacher(...)` in `mlflow_client.py` with hard guards blocking `@champion` on `is_synthetic`, `skip_cloud` / `SAMAV_SKIP_CLOUD=1`, or `gate1_overall_passed == False`.
- **Unified CLI Extension (`src/samav/cli/eval.py`):**
  - `uv run samav eval gate1 [--candidate-mode auto|multimodal|full_multimodal] [--expected-trainer torch|mock] [--freeze] [--allow-diagnostic-freeze] [--fail-on-gate] [--synthetic] [--strict-full] [--force] [--dry-run] [--skip-cloud] [--skip-dvc] [--data-dir ...] [--deap-data-dir ...] [--dens-data-dir ...] [--transfer-dir ...] [--registry-dir ...] [--config-dir ...] [-o ...] [--format text|json]`
  - `uv run samav eval verify-gate1 [--candidate-mode auto|multimodal|full_multimodal] [--expected-trainer torch|mock] [--synthetic] [--strict-full] [--skip-dvc] [--data-dir ...] [--deap-data-dir ...] [--dens-data-dir ...] [--transfer-dir ...] [--registry-dir ...] [--config-dir ...] [-o ...] [--format text|json]`
- **SAMAV Workbench UI — Page 15 (`src/samav/ui/pages/15_gate1_freeze.py`, `src/samav/ui/gate1_helpers.py`, `src/samav/ui/app.py`):**
  - Executive **Phase 1 Gate 1 Scorecard** (`lstat()` `StatToken` caching, `g1_*` session keys, `"ok"` / `"missing"` / `"error"` state separation, upstream readiness matrix, traffic-light checklist, lineage SHA-256 parity inspector, frozen `.safetensors` / latent digest table, and safe local-by-default 1-click runner).
- **Repository Hygiene, DVC, Boundary Tests & Offline CI:**
  - Add `data/registry/` to `.gitignore` and `REQUIRED_GITIGNORE_PATTERNS` / sandbox paths in `tests/test_repo_hygiene.py`.
  - Add final Phase 1 DVC stage `gate1_freeze` (`outs: [data/registry/teacher_champion]`, `--skip-cloud --skip-dvc`) to `dvc.yaml`.
  - Extend `tests/test_boundaries.py` (`torch`/`safetensors`/`scipy`/`sklearn`/`pandas`/`mlflow`-free `gate1.py`, `audit_is_concordant` token quarantine, UI isolation).
  - Add `tests/test_gate1_freeze.py` and `tests/test_ui_gate1_freeze.py`, and add synthetic `gate1` (`--dry-run`, run, `verify-gate1`, and `--fail-on-gate` / tamper unit checks) to `.github/workflows/ci.yml`.

### 3.3 Out of Scope (Deferred to Phase 2+)
- Retraining Foundation Models or altering Phase 1 Teacher architectures (`P1-S11` / `P1-S13` / `P1-S15`).
- Training the wearable Student (`BioX-Bridge`, Profile 1 `PPG` in `R2.1`, Profile 2 `PPG + EDA` in `R2.3`) — consumes `champion_manifest.json` in **Phase 2**.
- Exporting mobile ONNX runtime bundles (`Phase 3 / R3.3`).

---

## 4. Modular Architecture and Data Contracts

### 4.1 High-Level Data Flow

```text
  Verified Phase 1 Upstream Artifacts (Read-Only):
    ├── DEAP Eval (P1-S12/13):       <deap_data_dir>/[synthetic/]eval/deap/{multimodal,full_multimodal}/
    │                                  ├── eval_audit.json & bootstrap_comparisons.parquet
    ├── DEAP Teachers (P1-S11/13):   <deap_data_dir>/[synthetic/]teacher/deap/{eeg_only,multimodal[,full_multimodal]}/
    │                                  ├── teacher_audit.json, oof_predictions.parquet, teacher_latents.parquet
    │                                  └── checkpoints/{loso,lso,bi_disjoint}/fold_<k>/{best_val,final_epoch}.safetensors
    ├── DEAP Norm & Embeddings:      <deap_data_dir>/[synthetic/]{normalized,embeddings,processed,splits}/deap/...
    ├── DENS Native Eval (P1-S15 A): <dens_data_dir>/[synthetic/]eval/dens/multimodal/eval_audit.json
    ├── Zero-Shot Transfer (P1-S15 B): <transfer_dir>/transfer_audit.json
    └── Identity Probes (P1-S16):    <deap_data_dir>/[synthetic/]eval/identity_probe/deap/identity_probe_audit.json
                                     <dens_data_dir>/[synthetic/]eval/identity_probe/dens/identity_probe_audit.json
                        |
                        v  (CLI: samav eval gate1 [--freeze])
        src/samav/eval/gate1.py  (100% pure-Python/NumPy/PyArrow; zero torch/scipy/sklearn/pandas/mlflow)
           ├── 1. Validate upstream audits (passed == True, non-symlink, size-bounded)
           ├── 2. Verify DEAP & DENS Cross-Story SHA-256 Lineage Parity + frozen file digests/.safetensors headers
           ├── 3. Select champion_mode (auto | full_multimodal | multimodal) & evaluate 6-item Gate 1 checklist
           ├── 4. Stage champion_manifest.json -> optional single-run MLflow tracking + @champion registration
           └── 5. Stage gate1_report.json (pinning champion_manifest_sha256 & mlflow_model_version) -> 4-gate verify & atomic swap
                        |
                        v  (guarded by sibling lock: <registry_dir>.parent / ".teacher_champion.gate1.lock")
        <registry_dir>/  (default: data/[synthetic/]registry/teacher_champion/)
           ├── champion_manifest.json    (ChampionTeacherManifest: data_dir-relative paths & SHA-256s for Phase 2)
           └── gate1_report.json         (Gate1Report: 6-check scorecard, lineage summary,champion_manifest_sha256, MLflow ref)
                        |
            +-----------+-----------+---------------------------------------------+
            v                       v                                             v
  CLI: samav eval verify-gate1   UI: Page 15 (15_gate1_freeze.py)    MLflow 3.x Model Registry
  (4-gate deep SHA/header check) (Executive Scorecard & Local Runner) (samav-teacher-deap@champion)
```

### 4.2 New & Updated Files

```text
samav/
├── .gitignore                               # Updated: adds `data/registry/`
├── configs/
│   └── eval/
│       └── gate1.yaml                       # New: Gate 1 rollup policy, candidate mode, MLflow model name
├── dvc.yaml                                 # Updated: adds final Phase 1 `gate1_freeze` stage
├── .github/workflows/ci.yml                 # Updated: adds synthetic `gate1` & `verify-gate1` CI smoke
├── src/samav/
│   ├── config/
│   │   └── schema.py                        # Updated: adds `Gate1CandidateModeChoice` & 12 `gate1_*` fields on EvalConfig
│   ├── eval/
│   │   ├── gate1.py                         # New: pure Gate 1 aggregator, lineage verifier, freeze writer & 4-gate verifier
│   │   ├── schemas.py                       # Updated: adds Gate1Report, ChampionTeacherManifest, Gate1CheckItem, etc.
│   │   └── verifier.py                      # Updated: excludes `("transfer_", "probe_", "gate1_")` in compute_eval_config_hash()
│   ├── tracking/
│   │   ├── _mlflow_adapter.py               # Updated: adds `register_run_model_version()` via MlflowClient
│   │   └── mlflow_client.py                 # Updated: extends TrackingBackend & adds `register_champion_teacher()`
│   ├── cli/
│   │   └── eval.py                          # Updated: adds `gate1` & `verify-gate1` subcommands
│   └── ui/
│       ├── app.py                           # Updated: registers Page 15 (15 Gate 1 Freeze)
│       ├── gate1_helpers.py                 # New: StatToken-cached Gate 1 loaders, readiness matrix & summary builders
│       └── pages/
│           └── 15_gate1_freeze.py           # New: Page 15 Gate 1 Go/No-Go Scorecard & Freeze Trigger
└── tests/
    ├── test_gate1_freeze.py                 # New: Gate 1 rollup, lineage/checkpoint tamper, mocked MLflow @champion, CLI
    ├── test_ui_gate1_freeze.py              # New: AppTest smoke, missing/error & pass/blocked banner checks
    ├── test_boundaries.py                   # Updated: verifies torch/mlflow-free gate1.py, concordance quarantine & UI isolation
    └── test_repo_hygiene.py                 # Updated: adds `data/registry/` to REQUIRED_GITIGNORE_PATTERNS & sandbox checks
```

### 4.3 Configuration Contract (`EvalConfig` & `configs/eval/gate1.yaml`)

Add `Gate1CandidateModeChoice = Literal["auto", "multimodal", "full_multimodal"]` to `src/samav/config/schema.py` and extend `EvalConfig` with 12 bounded defaulted `gate1_*` fields (all validated in `EvalConfig._validate_invariants()`, keeping total flattened `SamavConfig` parameters at **`333 / 384`**, well below `MAX_RUN_PARAMS = 384`):

```yaml
# configs/eval/gate1.yaml
defaults:
  - /eval/default@_here_
  - _self_

gate1_subdir: registry/teacher_champion
synthetic_gate1_subdir: synthetic/registry/teacher_champion
gate1_candidate_mode: auto
gate1_deap_use_r12_equiv_for_full_mm: true
gate1_require_deap_eval: true
gate1_require_dens_native: false
gate1_audit_dens_native: true
gate1_require_transfer: true
gate1_require_identity_probe: true
gate1_mlflow_model_name: samav-teacher-deap
gate1_max_manifest_json_bytes: 1048576       # 1 MiB ceiling for gate1_report.json & champion_manifest.json
gate1_max_referenced_checkpoints: 128        # >= 2 * (5 + 5 + 4) = 28 DEAP checkpoints, bounded DoS guard
```

- **Config Hash Isolation (`SPEC-7`):**
  - Update `compute_eval_config_hash(eval_cfg)` in `src/samav/eval/verifier.py` to filter `if not k.startswith(("transfer_", "probe_", "gate1_"))`, preserving existing `eval_config_hash` digests on disk bit-identically (existing `compute_transfer_config_hash()` and `compute_probe_config_hash()` already use explicit field allow-lists and remain unaffected).
  - Define `compute_gate1_config_hash(eval_cfg: EvalConfig) -> str` hashing the canonical sorted JSON of all `gate1_*` fields plus `(primary_metric, bootstrap_gating_targets, gating_checkpoints, concordance_enabled, concordance_metric, concordance_min_delta, concordance_gating_targets, concordance_aggregation, concordance_require_ci_low_positive, metric_verify_atol)`.

### 4.4 Cross-Story Cryptographic Lineage Graph (`SPEC-3`)

`src/samav/eval/gate1.py` must enforce the following exact field-level parity checks across live schemas (collecting all drift diagnostics into `lineage_errors: list[str]` so `cross_story_lineage_parity` fails loudly with exact drifted field names and SHA-256 prefixes):

1. **Global Environment & Trainer Parity:**
   - Every loaded upstream audit (`deap_eval`, `deap_teacher_champion`, `deap_teacher_multimodal`, `deap_teacher_eeg_only`, `deap_id_probe`, plus `dens_eval`, `dens_id_probe`, `transfer_audit` when audited/required) must have `passed == True` and `is_synthetic == request.synthetic`.
   - `deap_teacher_champion.trainer == deap_teacher_multimodal.trainer == deap_teacher_eeg_only.trainer == deap_id_probe.trainer` (and, when transfer/DENS probe are enabled, `== transfer_audit.trainer == dens_id_probe.trainer`, and `== request.expected_trainer` when `--expected-trainer` is supplied).
2. **DEAP Intra-Dataset Lineage Parity:**
   - `deap_manifest_sha256`: identical across `deap_teacher_champion.manifest_sha256`, `deap_teacher_multimodal.manifest_sha256`, `deap_teacher_eeg_only.manifest_sha256`, `deap_eval.manifest_sha256`, `deap_id_probe.manifest_sha256`, and (when transfer is enabled) `transfer_audit.source_manifest_sha256`.
   - `deap_split_sha256_by_protocol`: identical `{"loso", "lso", "bi_disjoint"}` mapping across `deap_teacher_champion`, `deap_teacher_multimodal`, `deap_teacher_eeg_only`, `deap_eval`, and `deap_id_probe`.
   - `teacher_audit.json` file SHA-256 parity:
     - `sha256(deap/<champion_mode>/teacher_audit.json) == deap_eval.candidate_teacher_audit_sha256 == deap_id_probe.teacher_audit_sha256_by_mode[champion_mode]`.
     - `sha256(deap/eeg_only/teacher_audit.json) == deap_eval.reference_teacher_audit_sha256_by_mode["eeg_only"] == deap_id_probe.teacher_audit_sha256_by_mode["eeg_only"]`.
     - When `champion_mode == "full_multimodal"`: `sha256(deap/multimodal/teacher_audit.json) == deap_eval.reference_teacher_audit_sha256_by_mode["multimodal"] == deap_id_probe.teacher_audit_sha256_by_mode["multimodal"]`, and for each shared modality `m in ("eeg", "ppg")`, `deap_teacher_champion.modality_provenance[m]` matches `deap_teacher_multimodal.modality_provenance[m]` on `(encoder_name, embedding_dim, encoder_config_hash, input_parquet_sha256, fold_stats_sha256, norm_audit_config_hash)`.
   - `oof_sha256` & `latents_sha256` parity:
     - `deap_teacher_champion.oof_sha256 == deap_eval.candidate_oof_sha256 == sha256(oof_predictions.parquet)`.
     - `deap_teacher_champion.latents_sha256 == deap_id_probe.teacher_latents_sha256_by_mode[champion_mode] == sha256(teacher_latents.parquet)`.
3. **DEAP $\rightarrow$ DENS Zero-Shot Transfer Bridge Parity (when `gate1_require_transfer` or transfer dir is audited):**
   - `transfer_audit.source_dataset == "deap"` and `transfer_audit.target_dataset == "dens"`.
   - `transfer_audit.source_teacher_audit_sha256_by_mode["multimodal"] == sha256(deap/multimodal/teacher_audit.json)` and `transfer_audit.source_teacher_audit_sha256_by_mode["eeg_only"] == sha256(deap/eeg_only/teacher_audit.json)`.
   - For each `m in ("eeg", "ppg")`: `transfer_audit.modality_parity[m]` matches `deap_teacher_champion.modality_provenance[m]` on `(encoder_name, embedding_dim, encoder_config_hash)` and `source_fold_stats_sha256 == fold_stats_sha256`.
4. **DENS Cross-Story Lineage Parity (across audited DENS artifacts):**
   - `dens_manifest_sha256`: identical across `dens_eval.manifest_sha256` (when audited), `dens_id_probe.manifest_sha256` (when audited), and `transfer_audit.target_manifest_sha256` (when audited).
   - When both `dens_eval` and `dens_id_probe` are audited: identical `split_sha256_by_protocol`, `dens_eval.candidate_teacher_audit_sha256 == dens_id_probe.teacher_audit_sha256_by_mode["multimodal"]`, and `dens_eval.reference_teacher_audit_sha256_by_mode["eeg_only"] == dens_id_probe.teacher_audit_sha256_by_mode["eeg_only"]`.
   - When both `transfer_audit` and `dens_id_probe` are audited and share the same DENS `(modality, encoder_name)`: `transfer_audit.target_embedding_audit_sha256_by_modality[m] == dens_id_probe.modality_provenance[m].embedding_audit_sha256`.

### 4.5 Pydantic v2 Schemas (`src/samav/eval/schemas.py`)

All new models in `src/samav/eval/schemas.py` remain $100\%$ free of `numpy`, `pyarrow`, `pandas`, `torch`, `safetensors`, `mlflow`, `hydra`, `typer`, and `samav.teacher`:

- **Constants & Lock Path:**
  - `CHAMPION_MANIFEST_FILENAME: Final[str] = "champion_manifest.json"`
  - `GATE1_REPORT_FILENAME: Final[str] = "gate1_report.json"`
  - `GATE1_EXPECTED_FILES: Final[frozenset[str]] = frozenset({CHAMPION_MANIFEST_FILENAME, GATE1_REPORT_FILENAME})`
  - `Gate1CheckName = Literal["deap_primary_eval", "dens_native_eval", "deap_to_dens_transfer", "deap_identity_probe", "dens_identity_probe", "cross_story_lineage_parity"]`
  - `FreezeBundleStatus = Literal["champion", "diagnostic_only"]`
  - `gate1_lock_path(registry_dir: Path) -> Path`: returns `registry_dir.parent / f".{registry_dir.name}.gate1.lock"` (outside DVC-tracked `registry_dir` so `registry_dir` stays orphan-free).
- **`FrozenModalityRecord`:** Pins `modality: Modality`, `encoder_name: EncoderName`, `embedding_dim: int`, `encoder_config_hash: str`, `norm_audit_config_hash: str`, `apply_subject_baseline_centering: bool`, `apply_fold_local_zscore: bool`, `fold_calibration_subset: FoldCalibrationSubset`, `input_parquet_rel_path: str`, `input_parquet_sha256: str`, `fold_stats_rel_path: str`, `fold_stats_sha256: str`, `normalization_audit_rel_path: str`, `normalization_audit_sha256: str`.
- **`FrozenFoldCheckpointRecord`:** Pins `protocol: SplitProtocol`, `fold_id: int`, `fold_seed: int`, `n_train_windows: int`, `n_val_windows: int`, `n_test_windows: int`, `vk_epoch: int`, `final_epoch: int`, `pos_weight_valence: float`, `pos_weight_arousal: float`, `vk_checkpoint_rel_path: str`, `vk_checkpoint_sha256: str`, `final_checkpoint_rel_path: str`, `final_checkpoint_sha256: str` (sorted canonically by `(protocol, fold_id)`).
- **`ChampionTeacherManifest` (`champion_manifest.json`):**
  - `schema_version: Literal["1.0"] = "1.0"`, `dataset: Literal["deap"] = "deap"`, `champion_mode: EvalCandidateMode`, `model_name: TeacherModelName`, `trainer: TeacherTrainerName`, `is_synthetic: bool`, `status: FreezeBundleStatus`, `selection_mode_requested: Gate1CandidateModeChoice`, `selection_reason: str`
  - Architecture & dataset pins for Phase 2: `modalities: tuple[Modality, ...]`, `latent_dim: int`, `proj_dim: int`, `param_count: int`, `n_subjects: int`, `n_windows: int`, `seed: int`, `teacher_config_hash: str`, `window_ids_sha256: str`
  - All `deap_data_dir`-anchored relative paths + SHA-256 digests: `manifest_rel_path` + `manifest_sha256`, `split_rel_paths_by_protocol` + `split_sha256_by_protocol`, `teacher_audit_rel_path` + `teacher_audit_sha256`, `oof_predictions_rel_path` + `oof_predictions_sha256`, `teacher_latents_rel_path` + `teacher_latents_sha256`, `modality_records: dict[Modality, FrozenModalityRecord]`, `fold_checkpoints: tuple[FrozenFoldCheckpointRecord, ...]`
  - Provenance: `generated_at_utc: str`, `git_sha: str`, `config_hash: str`, `gate1_config_hash: str`.
- **`Gate1CheckItem`:** `name: Gate1CheckName`, `required: bool`, `evaluated: bool`, `integrity_passed: bool`, `passed: bool`, `summary_metric: float | None = None`, `detail: str`, `caveats: tuple[str, ...] = ()`, `source_audit_rel_path: str | None = None`, `source_audit_sha256: str | None = None`.
- **`Gate1Report` (`gate1_report.json`):**
  - `schema_version: Literal["1.0"] = "1.0"`, `selection_mode_requested: Gate1CandidateModeChoice`, `selected_champion_mode: EvalCandidateMode`, `selection_reason: str`, `candidate_mean_primary_metric_by_mode: dict[EvalCandidateMode, float]`, `candidate_deap_gate_passed_by_mode: dict[EvalCandidateMode, bool]`, `marginal_eda_lift_summary: str | None = None`
  - `is_synthetic: bool`, `trainer: TeacherTrainerName`, `status: FreezeBundleStatus`, `checks: tuple[Gate1CheckItem, ...]` (exact 6 canonical items in fixed order), `required_checks_passed: int`, `required_checks_total: int`, `gate1_overall_passed: bool`, `lineage_parity_passed: bool`, `lineage_errors: tuple[str, ...] = ()`
  - `champion_manifest_sha256: str` (1-way cryptographic pointer to `champion_manifest.json`), `deap_manifest_sha256: str`, `dens_manifest_sha256: str | None = None`
  - Provenance & MLOps fields: `generated_at_utc: str`, `git_sha: str`, `config_hash: str`, `gate1_config_hash: str`, `cache_hit: bool = False`, `elapsed_sec: float`, `dvc_status: DvcStatus`, `mlflow_run_id: str | None = None`, `mlflow_model_name: str | None = None`, `mlflow_model_version: str | None = None`, `mlflow_alias: ModelAlias | None = None`, `passed: bool`, `errors: tuple[str, ...] = ()`, `warnings: tuple[str, ...] = ()`.
  - Model validator enforcing: `status == "champion"` **iff** `(gate1_overall_passed and not is_synthetic and passed)`, and `mlflow_alias != "champion"` whenever `status != "champion"`.
- **`Gate1DryRunPlan` & `Gate1VerificationResult`:** Side-effect-free pre-flight summary and read-only 4-gate verification outcome (`passed`, `registry_dir`, `selected_champion_mode`, `status`, `gate1_overall_passed`, `verified_checkpoint_count`, `verified_artifact_count`, `dvc_status`, `report`, `manifest`, `errors`, `warnings`).

---

## 5. Functional Requirements

### FR-1: Automated Gate 1 Aggregator, Candidate Selector & Deep Verifier (`src/samav/eval/gate1.py`)
- Validate all input paths for non-symlink hierarchy, path containment, regular-file status, and byte ceilings (`max_audit_json_bytes`, `max_parquet_bytes`, `transfer_max_checkpoint_bytes`, `gate1_max_manifest_json_bytes`).
- Resolve `selected_champion_mode` (`"multimodal"` or `"full_multimodal"`) per `gate1_candidate_mode` (`"auto"` | `"multimodal"` | `"full_multimodal"`), recording `candidate_mean_primary_metric_by_mode`, `candidate_deap_gate_passed_by_mode`, `marginal_eda_lift_summary`, and `selection_reason` (per locked Option 1A in §2).
- Verify every frozen file referenced in `ChampionTeacherManifest`:
  - Exact SHA-256 parity on `manifest.parquet`, `splits/{loso,lso,bi_disjoint}.parquet`, `teacher_audit.json`, `oof_predictions.parquet`, `teacher_latents.parquet`, per-modality `window_embeddings[_centered].parquet`, and `fold_stats.parquet`.
  - Exact SHA-256 parity **and** pure-NumPy F32 `.safetensors` header/shape verification (`read_verified_f32_safetensors` + `expected_teacher_tensor_shapes` from `src/samav/eval/_safetensors_infer.py`, rejecting `.pt`/`.pth`/`.pkl` extensions and pickle magic bytes) on all $2 \times \sum_p K_p$ fold checkpoints (`best_val.safetensors` and `final_epoch.safetensors`).
- Emit all 6 canonical `Gate1CheckItem` records (`deap_primary_eval`, `dens_native_eval`, `deap_to_dens_transfer`, `deap_identity_probe`, `dens_identity_probe`, `cross_story_lineage_parity`) and compute `gate1_overall_passed = lineage_parity_passed and all(c.passed for c in checks if c.required)`.
- Execute 4-gate `evaluate_gate1_dir()` on staged outputs before atomic backup/rollback promotion (`champion_manifest.json` written first, `gate1_report.json` written last under `gate1_lock_path(registry_dir)`), followed by post-swap `check_dvc_status()`.
- **Staleness-Proof Cache Hit:** Reuse existing `registry_dir` when `not force`, `verify_gate1()` passes all 4 gates, and `gate1_config_hash` + all upstream audit SHA-256s match; if `--freeze` is requested on a cached `status == "champion"` bundle whose `mlflow_alias != "champion"` and `not skip_cloud and not is_synthetic`, perform MLflow `@champion` registration and atomically update `gate1_report.json`.

### FR-2: MLflow 3.x `@champion` Model Registry Promotion (`_mlflow_adapter.py` & `mlflow_client.py`)
- In `MlflowTrackingBackend.register_run_model_version(model_name, run_id, artifact_subpath, *, tags=None, description=None) -> str`:
  - Under `_scoped_http_timeout(self._timeout_seconds)`, ensure registered model `model_name` exists (`get_registered_model` with `RESOURCE_DOES_NOT_EXIST` fallback to `create_registered_model`), resolve `run = self._client.get_run(run_id)`, call `self._client.create_model_version(name=model_name, source=f"{run.info.artifact_uri.rstrip('/')}/{artifact_subpath}", run_id=run_id, tags=dict(tags or {}), description=description)`, and return `str(mv.version)` (translating `MlflowException` into `TrackingError`).
- In `mlflow_client.py`:
  - Validate `model_name` (`SAFE_IDENTIFIER_PATTERN`), user tags (`_validate_user_tags`), and `<= 64`-char `g1.*` metric keys (`g1.overall_passed`, `g1.lineage_passed`, `g1.req_passed`, `g1.req_total`, `g1.deap_auroc_mean`, `g1.frozen_ckpts`).
  - Hard-refuse `alias="champion"` with `TrackingError` if `is_synthetic == True`, `gate1_overall_passed == False`, or `status != "champion"`.
  - When `not freeze` (and `not skip_cloud`), log a non-fatal MLflow tracking run (`samav-eval`) with `g1.*` metrics and artifacts (downgrading unreachable MLflow server errors to `report.warnings`, consistent with `P1-S12`–`P1-S16`); when `--freeze` is explicitly passed without `--skip-cloud`, surface `TrackingError` loudly (`exit 1`) if `@champion` Model Registry promotion fails.

### FR-3: Unified Intuitive CLI (`src/samav/cli/eval.py`)
Auto-composes `eval=gate1` (unless `-o eval=...` is supplied) and zero-manual-lookup tracking settings from Hydra + `.env`:

```bash
# 1. Side-effect-free pre-flight dry-run (text or JSON)
uv run samav eval gate1 --candidate-mode auto --dry-run
uv run samav eval gate1 --candidate-mode auto --dry-run --format json

# 2. Real Phase 1 Gate 1 evaluation, freeze & MLflow @champion promotion
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --freeze --fail-on-gate
uv run samav eval verify-gate1 --expected-trainer torch --format text

# 3. Offline Synthetic CI Smoke (CPU, < 1 s, multi-root hermetic path support, zero network calls)
uv run samav eval gate1 --candidate-mode auto --expected-trainer mock --synthetic \
  --deap-data-dir data --dens-data-dir "${SMOKE_TMP_DIR}" \
  --transfer-dir "${SMOKE_TMP_DIR}/synthetic/eval/transfer/deap_to_dens" \
  --registry-dir "${SMOKE_TMP_DIR}/synthetic/registry/teacher_champion" \
  --skip-cloud --skip-dvc
uv run samav eval verify-gate1 --expected-trainer mock --synthetic \
  --deap-data-dir data --dens-data-dir "${SMOKE_TMP_DIR}" \
  --transfer-dir "${SMOKE_TMP_DIR}/synthetic/eval/transfer/deap_to_dens" \
  --registry-dir "${SMOKE_TMP_DIR}/synthetic/registry/teacher_champion" \
  --skip-dvc --format json
```

### FR-4: SAMAV Workbench UI — Page 15 (`15_gate1_freeze.py` & `gate1_helpers.py`)
Thin Streamlit page (`g1_*` session-state keys, `StatToken` `lstat()` caching over `registry_dir` and the 5 upstream audit JSONs, zero `torch`/`mlflow`/`hydra`/`typer` imports):
1. **Three-State Resilient Loader (`"ok"` | `"missing"` | `"error"`):**
   - `"missing"`: Clean `st.info` banner with copyable `uv run samav eval gate1 ...` CLI command **plus** a live **Upstream Audit Readiness Table** showing which of the 5 Phase 1 upstream audits (`DEAP Eval`, `DENS Native Eval`, `DEAP -> DENS Transfer`, `DEAP Identity Probe`, `DENS Identity Probe`) are already present on disk.
   - `"error"`: Explicit `st.error` banner surfacing schema, SHA-256, or symlink failures without crashing Streamlit.
2. **Executive Gate 1 Banner & 6-Item Traffic-Light Checklist (`"ok"`):**
   - Displays `GATE 1 PASSED — @CHAMPION FROZEN FOR PHASE 2` (green `st.success` when `status == "champion"`) or `GATE 1 BLOCKED — DIAGNOSTIC ONLY` (red/warning banner when `gate1_overall_passed == False` or `is_synthetic == True`), KPI cards (`Selected Champion Mode`, `Required Checks Passed`, `DEAP Mean Gated AUROC`, `Bundle Status`, `MLflow @champion Version`), and the 6-row checklist table with `Required`, `Integrity`, `Gate Verdict`, `Metric`, `Caveats`, and `Audit SHA-256` columns.
3. **Cross-Story Lineage & Frozen Phase 2 Bundle Inspector:**
   - Displays DEAP & DENS `manifest_sha256` / `split_sha256` parity status, active encoders & `encoder_config_hash` prefixes, `git_sha`, and an expandable table of all frozen `.safetensors` fold checkpoints, `teacher_latents.parquet`, and `fold_stats.parquet` paths + SHA-256 digests.
4. **Safe 1-Click Local Gate 1 Runner (Sidebar):**
   - Controls: `Dataset Mode` (`Synthetic` / `Real`), `Candidate Mode` (`auto` / `full_multimodal` / `multimodal`), `Force Recompute`, and `Skip Cloud (Offline Local Freeze)` (default `True`; MLflow `@champion` promotion checkbox is disabled on `Synthetic` and requires explicit opt-in on `Real`). Context switches clear stale `g1_last_run_*` banners automatically.

---

## 6. Foundational MLOps, Hygiene, Layer Isolation, and CI/CD Hooks

- **`.gitignore` & `tests/test_repo_hygiene.py` (`SPEC-5`):** Add `data/registry/` to `.gitignore`, `REQUIRED_GITIGNORE_PATTERNS`, and `dummy_ignored_paths` so `outs: [data/registry/teacher_champion]` satisfies DVC/Git hygiene checks.
- **DVC Stage (`dvc.yaml`):** Add `gate1_freeze`:
  - `cmd: uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --skip-cloud --skip-dvc`
  - `deps:` `configs/eval/default.yaml`, `configs/eval/gate1.yaml`, `src/samav/eval`, `data/processed/deap/manifest.parquet`, `data/splits/deap`, `data/embeddings/deap/eeg/luna`, `data/embeddings/deap/ppg/normwear2`, `data/embeddings/deap/eda/edamame`, `data/normalized/deap/eeg/luna`, `data/normalized/deap/ppg/normwear2`, `data/normalized/deap/eda/edamame`, `data/teacher/deap/eeg_only`, `data/teacher/deap/multimodal`, `data/teacher/deap/full_multimodal`, `data/eval/deap/multimodal`, `data/eval/deap/full_multimodal`, `data/eval/dens/multimodal`, `data/eval/transfer/deap_to_dens`, `data/eval/identity_probe/deap`, `data/eval/identity_probe/dens`
  - `outs:` `[data/registry/teacher_champion]`
- **Layer Isolation & Token Quarantine (`tests/test_boundaries.py`, `SPEC-9`):**
  - Assert `src/samav/eval/gate1.py` imports zero `torch`, `safetensors`, `scipy`, `sklearn`, `pandas`, `mlflow`, `boto3`, `streamlit`, `plotly`, `hydra`, `omegaconf`, `typer`, or `samav.teacher`.
  - Keep `audit_is_concordant` identifier/string quarantine intact (zero occurrences in `gate1.py`, `gate1_helpers.py`, or `15_gate1_freeze.py`).
  - Confirm `mlflow` remains imported **only** in `src/samav/tracking/_mlflow_adapter.py`, and add subprocess `sys.modules` probes verifying `samav.eval.gate1` and `samav.ui.gate1_helpers` load with zero `torch`/`scipy`/`mlflow`.
- **GitHub Actions CI (`.github/workflows/ci.yml`):**
  - At the end of the synthetic DENS + cross-dataset step (while `${SMOKE_TMP_DIR}` holds synthetic DENS eval, `deap_to_dens` transfer, and DENS identity probe alongside `data/synthetic/` DEAP artifacts), run `samav eval gate1 --dry-run`, `samav eval gate1`, and `samav eval verify-gate1 --format json`.

---

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S17 is complete (and **Phase 1 / Release R1.3** is closed) when **all** criteria below pass:

- [x] **Human Contention Sign-Off:** `OQ-1` (Option 1A) and `OQ-2` (Option 2A) are approved and locked in `FS-P1-S17.md` (`v0.3`) with zero open `decision deferred to human` items.
- [ ] **Automated Gate 1 Check & Cross-Story Lineage Parity:** `uv run samav eval gate1` and `uv run samav eval verify-gate1` pass 4-gate verification (`exit 0`), validating DEAP + DENS cross-story SHA-256 lineage parity (`full_multimodal` and `multimodal` modes) and failing loudly (`exit 1`) on any tampered audit hash, drifted split/manifest digest, missing/corrupt `.safetensors` checkpoint, or symlinked path.
- [ ] **Immutable Phase 2 Freeze Manifest:** `data/[synthetic/]registry/teacher_champion/champion_manifest.json` pins `deap_data_dir`-anchored relative paths and verified SHA-256 digests for `manifest.parquet`, `splits/*.parquet`, `oof_predictions.parquet`, `teacher_latents.parquet`, per-modality input Parquets + `fold_stats.parquet`, and every fold's `best_val.safetensors` & `final_epoch.safetensors` (with verified F32 tensor shapes, `proj_dim`, `latent_dim`, and `status`).
- [ ] **MLflow 3.x `@champion` Promotion & Hard Guards:** `register_champion_teacher()` registers `samav-teacher-deap` and binds `@champion` via `_mlflow_adapter.py` on passing real runs (verified against real local SQLite `MlflowTrackingBackend` and fake `TrackingBackend` in `tests/test_gate1_freeze.py`), while hard-blocking `@champion` on `is_synthetic == True`, `skip_cloud == True`, or `gate1_overall_passed == False` (and testing `--fail-on-gate` exit code `1`).
- [ ] **Workbench Page 15:** `uv run samav ui` renders `15_gate1_freeze.py` (registered in `src/samav/ui/app.py`) with `"missing"` (readiness table + CLI command), `"error"`, `"champion"` (green), and `"diagnostic_only"` / blocked banners, verified offline via `AppTest` in `tests/test_ui_gate1_freeze.py`.
- [ ] **Offline CI, Hygiene, DVC & Boundaries Green:** `uv run ruff format --check .`, `uv run ruff check .`, `uv run mypy`, `uv run pytest` (`test_gate1_freeze.py`, `test_ui_gate1_freeze.py`, `test_boundaries.py`, `test_repo_hygiene.py`), and `uv run dvc dag` all pass offline with zero GPU or AWS credentials.

---

## 8. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S17 |
| :--- | :--- | :--- |
| **Schema Field Mismatch or `full_multimodal` `0`-EDA KeyError in Lineage Check** | Assuming `EvalAuditReport.trainer`, `TransferAuditReport.split_sha256_by_protocol`, or `source_teacher_audit_sha256_by_mode["full_multimodal"]` crashes Gate 1 at runtime. | Lock exact live Pydantic v2 field graph (§4.4), bridging `full_multimodal` to `0`-EDA DENS transfer via `reference_teacher_audit_sha256_by_mode["multimodal" \| "eeg_only"]` and shared `("eeg", "ppg")` `modality_provenance`. |
| **Circular SHA-256 Cycle Between `gate1_report.json` & `champion_manifest.json`** | Mutual hash references make verification impossible. | Enforce a strict 1-way hash DAG: `upstream files` $\rightarrow$ `champion_manifest.json` $\rightarrow$ `gate1_report.json` (`champion_manifest_sha256`). |
| **Accidental `@champion` Promotion on Failed or Synthetic Runs** | Pollutes MLflow Model Registry or misleads Phase 2 into distilling from an unapproved or synthetic Teacher. | Enforce `status == "champion"` iff `(gate1_overall_passed and not is_synthetic and passed)` in `Gate1Report` model validators and hard-block `alias="champion"` in `mlflow_client.py`. |
| **Silent Fallback Past Corrupt `full_multimodal` Audit in `"auto"` Mode** | Masks tampered or broken `full_multimodal` outputs by falling back to `multimodal`. | Only fall back when `full_multimodal` directory is absent; any present-but-invalid/symlinked/`passed==False` audit raises `EvaluationError` immediately. |
| **Missing `data/registry/` in `.gitignore` or Coupling `mlflow` Into `eval/`** | Breaks `test_repo_hygiene.py` and `test_boundaries.py`. | Add `data/registry/` to `.gitignore` + `test_repo_hygiene.py`; keep `mlflow` SDK strictly inside `src/samav/tracking/_mlflow_adapter.py`. |

---

## 9. Glossary

| Acronym / Term | Definition |
| :--- | :--- |
| **`@champion`** | MLflow 3.x Model Registry alias pointing to the single verified, frozen Phase 1 Teacher bundle approved for Phase 2 Student distillation. |
| **AUROC** | Area Under the Receiver Operating Characteristic Curve (primary Phase 1 bootstrap gating metric on `Valence` and `Arousal`). |
| **CI** | Continuous Integration (GitHub Actions) or Confidence Interval ($95\%$ subject-level cluster bootstrap CI). |
| **CLI** | Command-Line Interface (`samav` via Typer + Rich). |
| **DAG** | Directed Acyclic Graph (used for 1-way cryptographic hashes, layer imports, and DVC stages). |
| **DEAP** | Database for Emotion Analysis using Physiological Signals ($32$ subjects, EEG + PPG + EDA; primary Phase 1 dataset). |
| **DENS** | Dataset on Emotion with Naturalistic Stimuli (`ds003751@1.0.6`, $27$ retained subjects / $636$ windows, EEG + chest ECG; secondary Phase 1 cross-dataset). |
| **DVC** | Data Version Control. |
| **Gate 1** | Phase 1 exit gate verifying Multimodal Teacher statistical superiority, concordance, cross-dataset generalization, subject-identity suppression, and cryptographic lineage parity. |
| **$L_T$** | Multimodal Teacher shared $128$-D latent representation frozen for Phase 2 `BioX-Bridge` Student distillation. |
| **LSO** | Leave-Stimuli-Out split protocol (sole checkpoint-deconfounded OOF protocol for subject-identity linear probing in `P1-S16`). |
| **MLflow** | Open-source experiment tracking and Model Registry platform ($\ge 3.18.0$). |
| **OOF** | Out-of-Fold test predictions/latents pooled across all cross-validation folds prior to statistical evaluation. |
| **SHA-256** | Secure Hash Algorithm 256-bit cryptographic provenance and integrity digest. |
| **UI** | User Interface (Streamlit + Plotly SAMAV Workbench). |
