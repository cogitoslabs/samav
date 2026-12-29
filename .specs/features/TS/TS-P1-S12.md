---
title: "SAMAV Technical Design Spec P1-S12: Paired Subject-Level Bootstrap CI & DEAP Concordance Audit"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S12"
version: "1.0"
status: "Design Completed"
date: 2026-12-28
tags:
  - SAMAV
  - phase-1
  - R1-2
  - technical-spec
  - P1-S12
  - evaluation
  - bootstrap-ci
  - concordance-audit
  - gate-1
  - MLOps
  - streamlit
---

# Design Specification — P1-S12: Paired Subject-Level Bootstrap CI & DEAP Concordance Audit

## 1. Overview & Design Goals

**P1-S12** is the sixth and final story of **Release R1.2**. It implements a reusable, pure-CPU, `100%` `torch`/`pandas`/`scipy`/`sklearn`-free statistical evaluation engine (`src/samav/eval/`) that validates and pools test-fold out-of-fold predictions from **P1-S06** (`multimodal_classical`) and **P1-S11** (`multimodal_teacher`, `eeg_only_teacher`; forward-compatible with **P1-S13** `full_multimodal_teacher`) across **LOSO**, **LSO**, and **Bi-Disjoint** splits under **both** $V_K$ and Fixed Final Epoch checkpoints. It computes **paired subject-level cluster bootstrap $95\%$ confidence intervals** ($\Delta_{\text{CI\_low}} > 0$) and runs the **DEAP Consensus Concordance Audit** (concordant vs. discordant balanced-accuracy gap $> 5$ percentage points) using **P1-S03**'s evaluation-only `audit_is_concordant` labels. Results are verified across 4 deterministic gates, versioned in **DVC**, logged to `dev` **MLflow**, and visualized on **Page 10 (`10_gate1_evaluation.py`)** of the **SAMAV Workbench**.

Key design goals:
1. **Paired Subject-Level Cluster Resampling (Never Window-Level):** Validate that OOF `(fold_id, window_id)` pairs equal the split table's `role == "test"` pairs (casting split `fold_id: int32` to `int64`; OOF files contain only test-fold predictions and have no `role` column), group by sorted `subject_id`, and resample whole subjects with replacement ($B = 2{,}000$ default, deterministic per-protocol seed) using identical subject multiplicity weights `W` (`(B, M)`) across Model A and Model B, across metrics, and across concordant/discordant subsets.
2. **Pure-NumPy Vectorized Metrics (Measured CPU Budget, Zero `scipy`/`sklearn`):** Implement tie-aware Mann-Whitney AUROC (`mergesort` average-rank formula with per-slice sort/tie-group reuse and shared classical reference scoring) and matrix-multiplied per-subject `(TP, FP, TN, FN)` confusion metrics (`accuracy`, `balanced_accuracy`, 2-class `macro_f1`) in `float64` with `< 1e-12` parity against `sklearn.metrics`, avoiding transitive `scipy` imports and single-class `UserWarning`s. Measured CPU budgets: `~10–40 s` for full DEAP (`B=2,000`, `N=5,120`, `M=32`, 45 distinct AUROC passes) and `< 5 s` for synthetic `fast_ci` (`B=200`, `M=4`).
3. **Strict Upstream Provenance, Controlled-Ablation Parity & Evaluation-Only `audit_is_concordant`:** Pre-flight verify `manifest.parquet`, live `P1-S04` splits (`assert_no_leakage()`, `compute_split_sha256()`), `P1-S06` `baseline_summary.json` + `oof_predictions.parquet`, and `P1-S11`/`P1-S13` `teacher_audit.json` + `oof_predictions.parquet` (`passed == True`, matching `dataset`, `is_synthetic`, `manifest_sha256`, `split_sha256_by_protocol`, live `oof_sha256`, plus identical `trainer` and shared-modality `modality_provenance` across candidate and reference Teachers). Quarantine `audit_is_concordant` via static AST/token boundary tests strictly to `src/samav/data/`, `src/samav/eval/concordance.py`, and `src/samav/ui/pages/01_deap_inspector.py` only.
4. **Locked Option 1A Gate 1 Policy with Full Diagnostic Transparency:** Gate on `primary_metric="auroc"`, `bootstrap_gating_targets=("valence", "arousal")`, `gating_checkpoints=("vk", "final")` (`24 / 24` checks), `concordance_metric="balanced_accuracy"`, `concordance_gating_targets=("valence", "arousal")`, `concordance_aggregation="target_mean"` (`6 / 6` checks, `> 0.05` threshold), while always computing, persisting, verifying, and plotting all `108` bootstrap rows and `90` concordance rows.
5. **Sibling-Lock Atomic Swap, `MAX_RUN_PARAMS` Headroom & Forward Compatibility:** Use sibling lock `eval_dir.parent / f".{candidate_mode}.eval.lock"`, stage-verify before atomic backup/swap with `eval_audit.json` written last, raise `MAX_RUN_PARAMS` from `256` to `384` (`244 + 26 + 7 = 277 <= 384`), and support `P1-S13` (`full_multimodal`) via `configs/eval/full_multimodal.yaml` (`-o eval=full_multimodal`) with zero edits to `src/samav/eval/`.

### 1.1 Architectural Decision Table

| # | Decision / Deviation | Rationale | Cross-Story Impact / Trade-off |
| :--- | :--- | :--- | :--- |
| D-1 | **Self-contained upstream provenance reader schemas (`extra="ignore"`) in `src/samav/eval/schemas.py`** | Importing `samav.teacher` or `samav.baselines.verifier`/`trainer` pulls `sklearn.metrics` (and transitively `scipy`) into `sys.modules`, violating zero-`scipy`/zero-`sklearn` isolation. Self-contained `UpstreamModalityProvenance`, `UpstreamTeacherProvenance`, and `UpstreamBaselineProvenance` (with `extra="ignore"`) also stay forward-compatible with `P1-S13` (`full_multimodal_teacher`, `eda` encoders). | Contract drift tests in `tests/test_eval_verifier.py` verify that live `TeacherAuditReport` and `BaselineSummary` JSON payloads round-trip cleanly through `UpstreamTeacherProvenance` and `UpstreamBaselineProvenance`. |
| D-2 | **Per-protocol deterministic subject multiplicity matrix `W` (`(B, M)`)** | Deriving `protocol_seed = (base_seed + _PROTOCOL_SEED_OFFSET[protocol]) % (MAX_SEED + 1)` (`loso: 0`, `lso: 10_000`, `bi_disjoint: 20_000`) and drawing `subject_draws = rng.integers(0, M, size=(B, M))` once per `protocol` makes results order-independent **and** pairs the exact same subject draws across `auroc`/`balanced_accuracy`/`macro_f1`, across `vk`/`final`, across references, and across concordant/discordant subsets. | Changing `n_bootstrap` or `seed` invalidates cache hits via `eval_config_hash` and `seed` parity. |
| D-3 | **Raise `MAX_RUN_PARAMS` `256 -> 384` in `src/samav/tracking/mlflow_client.py`** | Live `SamavConfig` flattens to `244` params (`+ 7` `RunBundle` params = `251 / 256`). Adding `26` flat `EvalConfig` fields produces `270` (`+ 7 = 277 <= 384`), leaving `107` params of headroom for `R1.3` (`P1-S13`–`P1-S17`). | Updates `tests/test_teacher_pipeline.py`'s hard-coded `len(flat) <= 244` check to `len(flat) + 7 <= MAX_RUN_PARAMS` plus a dedicated `EvalConfig` budget test; all other existing tests already reference `MAX_RUN_PARAMS`. |
| D-4 | **Sibling lockfile `eval_dir.parent / f".{candidate_mode}.eval.lock"` outside `eval_dir`** | Keeps `eval_dir` (`data/[synthetic/]eval/<dataset>/<candidate_mode>/`) strictly clean for Gate 1's zero-orphan check (`{"bootstrap_comparisons.parquet", "concordance_audit.parquet", "eval_audit.json"}`) and DVC directory tracking, while allowing `multimodal` and `full_multimodal` evaluations to run concurrently without blocking each other. | Staging/backup files use `eval_dir.parent / f".staging_{candidate_mode}_{run_uuid}_*"` and `eval_dir.parent / f".backup_{candidate_mode}_{run_uuid}"` on the same filesystem so `os.replace()` stays atomic and `eval_dir` never holds temp files. |
| D-5 | **Local `_read_bounded_parquet(..., columns=...)` helper in `src/samav/eval/_io.py`** | Live `samav.embeddings.verifier.read_bounded_parquet()` does not accept `columns=...` and raises `EmbeddingError`. A thin `_read_bounded_parquet()` in `src/samav/eval/_io.py` enforces symlink + `max_bytes` checks, supports PyArrow column projection (so `concordance.py` projects only the 6 required `manifest.parquet` columns), and raises `EvaluationError`. | Reuses `compute_file_sha256`, `compute_split_sha256`, `assert_no_leakage` from `samav.splits.verifier`, `read_bounded_json`/`atomic_write_json`/`utc_now_iso` from `samav.compute.runtime`, `check_dvc_status` from `samav.data.verifier`, and `pipeline_lock` from `samav.utils.locking`. |
| D-6 | **Compact `<= 64`-char dot-separated MLflow metric keys (`SAFE_IDENTIFIER_PATTERN`)** | `mlflow_client.py` enforces `SAFE_IDENTIFIER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"` on all metric/param keys (forbidding `/` and `> 64` chars). Using `gate1.*`, `b.<proto>.<ckpt>.<ref>.<target>.<delta|ci_low>` (max `58` chars), and `c.<proto>.<ckpt>.<target>.<delta|ci_low>` (max `34` chars) stays well within `64` chars even for `full_multimodal_teacher` / `multimodal_classical`. | Verified by explicit key-length & regex unit tests in `tests/test_eval_verifier.py`. |
| D-7 | **Live upstream & synthetic DEAP contracts verified (`2026-12-28`)** | Live `P1-S03`, `P1-S04`, `P1-S06`, `P1-S11` artifacts, schemas, `SamavConfig` param count (`244`), `audit_is_concordant` references, and synthetic CI counts (`--subjects 4 --k-folds 4`, `seed=42`, `B=200`) were inspected and executed directly on `2026-12-28`. | No external APIs or GPU dependencies exist in `P1-S12`. |

---

## 2. External & Live Repo Contracts (Verified `2026-12-28`)

| Contract | Provenance (Live Inspection `2026-12-28`) | Verified Details |
| :--- | :--- | :--- |
| **`manifest.parquet` (`P1-S03`)** | `data/processed/deap/manifest.parquet` (`53,414` B), `src/samav/data/verifier.py`, `src/samav/splits/verifier.py` | Required columns for eval: `window_id: int64`, `subject_id: string`, `valence_bin: int8`, `arousal_bin: int8`, `quadrant: string`, `audit_is_concordant: bool` (all `nullable=False`). `stress` ground truth = `int(quadrant == "HALV")` (`valence_bin == 0 and arousal_bin == 1`). Live `audit_is_concordant` references in `src/samav/` exist only in `src/samav/data/{concordance,pipeline,schemas,verifier}.py`. |
| **Split Tables & Leakage Gate (`P1-S04`)** | `src/samav/splits/verifier.py` | `assert_no_leakage(manifest_df, split_df, protocol, *, require_both_classes=True, file_bytes=0) -> ProtocolAuditSummary`, `compute_file_sha256(path) -> str`, `compute_split_sha256(split_table) -> str`. Split tables store `fold_id: int32` (cast to `int64` when comparing `(fold_id, window_id)` against OOF `fold_id: int64`). `samav.splits.verifier` is verified `scipy`/`sklearn`/`pandas`/`torch`-free. |
| **Synthetic DEAP CI Shape (`--subjects 4 --k-folds 4`, `seed=42`, `B=200`)** | Verified live via `generate_synthetic_deap_raw` + `compute_loso_concordance` + `generate_protocol_split` (`2026-12-28`) | Total `N=640` windows (`M=4` subjects, `428` concordant, `212` discordant). `loso`/`lso`: `N=640, M=4, conc=428, disc=212` (valid replicates at `B=200`: `valence` `200/200`, `arousal` `200/200`, `stress` `200/200` boot / `199/200` conc `balanced_accuracy`). `bi_disjoint`: `N=160, M=4, conc=100, disc=60` (valid replicates at `B=200`: `valence` `200/200`, `arousal` `200/200`, `stress` `198/200` boot / `194/200` conc `balanced_accuracy`). All slices are `>= 97.0%` valid (`>= 194/200 > ceil(0.85 * 200) = 170`). |
| **Classical Baselines (`P1-S06`)** | `data/baselines/deap/{baseline_summary.json, oof_predictions.parquet}` (`12,687` B / `1,062,921` B), `src/samav/baselines/schemas.py`, `src/samav/baselines/verifier.py` | `OOF_ARROW_SCHEMA`: `protocol: string`, `model_name: string`, `target: string`, `fold_id: int64`, `window_id: int64`, `subject_id: string`, `y_true: int64`, `y_prob: float64`, `y_pred: int64` (all `nullable=False`). `baseline_summary.json` stamps `dataset`, `is_synthetic`, `manifest_sha256`, `split_sha256_by_protocol`, `oof_sha256`, `passed`. Note: `samav.baselines.verifier` imports `sklearn.metrics`, so `samav.eval` MUST NOT import it. |
| **Multimodal & EEG-Only Teacher (`P1-S11`)** | `data/teacher/deap/{multimodal,eeg_only}/{teacher_audit.json, oof_predictions.parquet}` (`~21 KB` / `~696 KB`), `src/samav/teacher/schemas.py`, `src/samav/teacher/verifier.py` | Teacher `oof_predictions.parquet` has identical non-nullable Arrow types as `P1-S06` plus `checkpoint_type: string` (`"vk"` \| `"final"`) after `model_name`. `teacher_audit.json` stamps `dataset`, `mode`, `model_name`, `trainer`, `modalities`, `modality_provenance` (`modality`, `encoder_name`, `norm_audit_config_hash`, `input_parquet_sha256`, `fold_stats_sha256`), `is_synthetic`, `n_subjects`, `n_windows`, `manifest_sha256`, `split_sha256_by_protocol`, `oof_sha256`, `passed`. Note: `samav.teacher.__init__` transitively imports `samav.teacher._metrics` (`sklearn.metrics`), so `samav.eval` MUST NOT import `samav.teacher`. |
| **Locking, JSON I/O, Provenance & Tracking** | `src/samav/utils/locking.py`, `src/samav/compute/runtime.py`, `src/samav/tracking/mlflow_client.py`, `src/samav/data/verifier.py` | `pipeline_lock(lock_path, *, timeout_seconds, stale_ttl_seconds, warnings, error_cls)`, `read_bounded_json(path, model_cls, *, max_bytes)`, `atomic_write_json(path, model)`, `utc_now_iso()`, `check_dvc_status(path, *, timeout_seconds)`. `mlflow_run(TrackedRunRequest(...), backend=...)` uses `SAFE_IDENTIFIER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"`. Live `SamavConfig` flattens to `244` params (`MAX_RUN_PARAMS = 256` -> raised to `384`). |
| **Repo Quality, Typing & CI Gates** | `pyproject.toml`, `.github/workflows/ci.yml`, `tests/test_boundaries.py`, `tests/test_repo_hygiene.py` | Exact CI quality gate: `uv run ruff format --check .`, `uv run ruff check . && uv run mypy && uv run pytest`. `mypy` runs `strict = true` with `pydantic.mypy` and **zero `# type: ignore` comments** (enforced by `test_no_type_ignore_comments`). |

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

| Path | Action | Responsibility |
| :--- | :--- | :--- |
| `.gitignore` | Update | Add `data/eval/`. |
| `configs/config.yaml` | Update | Add `- eval: default` to `defaults:`. |
| `configs/eval/default.yaml` | Create | Locked Gate 1 Option 1A config (`n_bootstrap: 2000`, `bootstrap_chunk_size: 256`, `ci_level: 0.95`, `primary_metric: auroc`, `concordance_min_delta: 0.05`, etc.). Zero `${oc.env:...}` tokens. |
| `configs/eval/fast_ci.yaml` | Create | Fast CI preset (`defaults: [/eval/default@_here_, _self_]`, `n_bootstrap: 200`). |
| `configs/eval/full_multimodal.yaml` | Create | `P1-S13` forward-compatible preset (`defaults: [/eval/default@_here_, _self_]`, `candidate_mode: full_multimodal`, `reference_teacher_modes: [eeg_only, multimodal]`). |
| `dvc.yaml` | Update | Add `eval_deap_r1_2` stage (`cmd: uv run samav eval run deap --candidate-mode multimodal --skip-cloud --skip-dvc`, `deps: [configs/eval/default.yaml, src/samav/eval, data/processed/deap/manifest.parquet, data/splits/deap, data/baselines/deap, data/teacher/deap/multimodal, data/teacher/deap/eeg_only]`, `outs: [data/eval/deap/multimodal]`). |
| `.github/workflows/ci.yml` | Update | Add synthetic `samav eval run --dry-run`, `samav eval run`, and `samav eval verify` (`-o eval=fast_ci`) immediately after synthetic `samav teacher` checks. |
| `src/samav/errors.py` | Update | Add `EvaluationError(SamavError)` (100% stdlib-only). |
| `src/samav/tracking/mlflow_client.py` | Update | Raise `MAX_RUN_PARAMS: Final[int] = 384`. |
| `src/samav/config/schema.py` | Update | Add eval Literal types, `EvalConfig` (26 flat fields + `@model_validator`), and `SamavConfig.eval: EvalConfig | None = None`. |
| `src/samav/eval/__init__.py` | Create | Export public schemas, bootstrap/concordance functions, pipeline (`plan_eval_dry_run`, `run_eval_pipeline`), and `verify_eval`. |
| `src/samav/eval/schemas.py` | Create | Pure Pydantic v2 contracts (`UpstreamModalityProvenance`, `UpstreamTeacherProvenance`, `UpstreamBaselineProvenance`, `BootstrapComparisonResult`, `ConcordanceAuditResult`, `Gate1CheckSummary`, `EvalAuditReport`, `EvalDryRunPlan`, `EvalVerificationResult`) + constants. |
| `src/samav/eval/_io.py` | Create | Pure-PyArrow/stdlib bounded Parquet reader (`read_bounded_eval_parquet`), canonical Arrow schemas (`BOOTSTRAP_ARROW_SCHEMA`, `CONCORDANCE_ARROW_SCHEMA`), directory resolver (`resolve_eval_context`, mapping `<teacher_root>/<mode>/`), and pre-flight upstream provenance + leakage loader (`load_eval_inputs`, projecting only non-audit manifest columns and passing `manifest_path` to `concordance.py`). |
| `src/samav/eval/_metrics.py` | Create | Pure-NumPy (`float64`, zero `scipy`/`sklearn`) tie-aware Mann-Whitney AUROC (`auroc_f64`), per-subject `(TP, FP, TN, FN)` confusion matrix helper, and vectorized confusion-count metrics (`accuracy`, `balanced_accuracy`, 2-class `macro_f1`). |
| `src/samav/eval/bootstrap.py` | Create | Generic, model-agnostic paired subject-level cluster bootstrap engine (`PairedBootstrapRequest`, `build_subject_weight_matrix`, `paired_subject_bootstrap`). |
| `src/samav/eval/concordance.py` | Create | DEAP Consensus Concordance Audit (`ConcordanceAuditRequest`, `compute_concordance_audit`, `evaluate_gate1_concordance`) — sole evaluation-time consumer of `audit_is_concordant`. |
| `src/samav/eval/verifier.py` | Create | Read-only 4-gate `verify_eval()` and `evaluate_eval_dir()` (supports both live and staged verification via `(candidate_report, artifact_paths)`). |
| `src/samav/eval/pipeline.py` | Create | `plan_eval_dry_run()` and sibling-lock-guarded `run_eval_pipeline()` with staleness-proof cache hit, staged 4-gate verification, backup/atomic `os.replace()` promotion (`eval_audit.json` last), post-swap DVC check, and `dev` MLflow logging. |
| `src/samav/cli/eval.py` | Create | Typer + Rich `eval_app` implementing `samav eval run` and `samav eval verify` (`--fail-on-gate`, `--format text|json`, full dir overrides). |
| `src/samav/cli/main.py` | Update | Register `app.add_typer(eval_app, name="eval")`. |
| `src/samav/ui/eval_helpers.py` | Create | Pure Page 10 helpers: `lstat()` `StatToken` invalidation, optional audit/Parquet loaders (distinguishing absent vs. corrupt/symlinked), Gate 1 KPI formatting, Plotly Bootstrap CI Forest Plot builder, Plotly Concordance Bar Chart builder, CLI command formatter. |
| `src/samav/ui/pages/10_gate1_evaluation.py` | Create | Page 10: Gate 1 Scorecard Banner, 1-click evaluation sidebar (`eval_*` keys), Forest Plot, Concordance Bar Chart, and filterable comparison tables. |
| `src/samav/ui/app.py` | Update | Add **10 Gate 1 Evaluation** to the Workbench landing info callout. |
| `tests/test_repo_hygiene.py` | Update | Add `data/eval/` to `REQUIRED_GITIGNORE_PATTERNS` and sandbox ignore tests. |
| `tests/test_boundaries.py` | Update | Add AST + subprocess import isolation for `src/samav/eval/` & `src/samav/cli/eval.py` (zero `scipy`/`sklearn`/`torch`/`pandas`) + repo-wide `audit_is_concordant` quarantine check. |
| `tests/test_teacher_pipeline.py` | Update | Update pre-`P1-S12` `len(flat) <= 244` assertion to `len(flat) + 7 <= MAX_RUN_PARAMS` (`384`). |
| `tests/test_eval_bootstrap.py` | Create | Pure-NumPy `< 1e-12` parity with `sklearn.metrics`, paired subject resampling, order-independence, single-class replicate skipping, `< min_valid_replicate_ratio` failure, and `EvalConfig` invariants + `MAX_RUN_PARAMS` budget test. |
| `tests/test_eval_concordance.py` | Create | Concordant vs. discordant split math, base-rate immunity of `balanced_accuracy` vs. raw `accuracy`, single-class subset replicate handling, `target_mean` vs. `per_slice` aggregation, reference model (`checkpoint_type="none"`) auditing, and `> 0.05` threshold boundary. |
| `tests/test_eval_verifier.py` | Create | End-to-end synthetic dry-run/run/verify/cache-hit/fail-on-gate, upstream provenance drift & controlled-ablation mismatch rejection, orphan/symlink/size/NaN/inversion/recomputation/verdict tampering, upstream schema drift tests, and MLflow metric-key `<= 64`-char regex check. |
| `tests/test_ui_eval.py` | Create | Offline helper tests + Streamlit `AppTest` for Page 10 (empty state `st.info`, corrupt/symlinked `st.error`, populated scorecard + forest plot + concordance chart, context-switch error clearing). |

### 3.2 Module Boundary Rules (`tests/test_boundaries.py`)

1. **`src/samav/eval/schemas.py` (Pure Pydantic v2):** Forbids `numpy`, `pyarrow`, `pandas`, `sklearn`, `scipy`, `torch`, `safetensors`, `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`, `samav.teacher`, `samav.baselines`.
2. **All `src/samav/eval/*.py` & `src/samav/cli/eval.py`:** Forbids `torch`, `safetensors`, `pytorch_lightning`, `lightning`, `pandas`, `scipy`, `sklearn`, `mne`, `pyriemann`, `neurokit2`, `lightgbm`, `braindecode`, `huggingface_hub`, `transformers`, `boto3`, `botocore`, `s3fs`, `google.cloud`, `azure`, `mlflow`, `streamlit`, `plotly`, `samav.teacher`, `samav.features`, `samav.baselines.trainer`, `samav.baselines.pipeline`, `samav.baselines.verifier`. `src/samav/eval/*.py` additionally forbids `hydra`, `omegaconf`, `typer`, `samav.audit`, `scripts`, `tests`.
3. **Subprocess Runtime Import Probe:** Importing `samav.eval`, `samav.eval.schemas`, `samav.eval._metrics`, `samav.eval.bootstrap`, `samav.eval.concordance`, `samav.eval.pipeline`, `samav.eval.verifier`, and `samav.cli.eval` in a fresh Python subprocess must satisfy:
   `assert "scipy" not in sys.modules and "sklearn" not in sys.modules and "torch" not in sys.modules and "pandas" not in sys.modules and "mlflow" not in sys.modules and "boto3" not in sys.modules`.
4. **Evaluation-Only `audit_is_concordant` Quarantine:** Across all `src/samav/**/*.py`, tokenize/AST-check that the identifier or string literal `audit_is_concordant` appears **strictly** in the following allowlist:
   * `src/samav/data/` (currently `concordance.py`, `pipeline.py`, `schemas.py`, `verifier.py`),
   * `src/samav/eval/concordance.py`, and
   * `src/samav/ui/pages/01_deap_inspector.py`.
   * `_io.py` must load only non-audit manifest columns (`("window_id", "subject_id", "valence_bin", "arousal_bin", "quadrant")`), pass `manifest_path: Path` into `concordance.py`, and never mention `audit_is_concordant`. `concordance.py` reads `audit_is_concordant` via `_io.read_bounded_eval_parquet(manifest_path, columns=(..., "audit_is_concordant"), ...)`. Page 10 (`10_gate1_evaluation.py`) and `eval_helpers.py` consume **only** the persisted `score_concordant`/`score_discordant`/`delta_concordance` columns from `concordance_audit.parquet` and never reference `audit_is_concordant`.

---

## 4. Configuration & Data Contracts

### 4.1 `EvalConfig` (`src/samav/config/schema.py`, 26 flat fields)

New type aliases in `src/samav/config/schema.py`:
```python
EvalMetricName = Literal["auroc", "balanced_accuracy", "macro_f1"]
ConcordanceMetricName = Literal["balanced_accuracy", "accuracy"]
ConcordanceAggregationMode = Literal["target_mean", "per_slice"]
EvalCandidateMode = Literal["multimodal", "full_multimodal"]
EvalReferenceTeacherMode = Literal["eeg_only", "multimodal"]
EvalCheckpointType = Literal["vk", "final", "none"]  # used by ConcordanceAuditResult.checkpoint_type
EvalModelName = Literal[
    "multimodal_teacher",
    "full_multimodal_teacher",
    "eeg_only_teacher",
    "multimodal_classical",
    "eeg_classical",
    "peripheral_classical",
]
```

`EvalConfig` (`strict=True, extra="forbid", frozen=True, validate_default=True`):
* `n_bootstrap: int = Field(ge=100, le=50_000)`
* `bootstrap_chunk_size: int = Field(ge=16, le=4096)`
* `ci_level: float = Field(gt=0.5, lt=1.0, allow_inf_nan=False)`
* `min_valid_replicate_ratio: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)`
* `primary_metric: EvalMetricName`
* `reported_metrics: Annotated[tuple[EvalMetricName, ...], BeforeValidator(_strict_sequence_to_tuple)]`
* `bootstrap_gating_targets: Annotated[tuple[BaselineTarget, ...], BeforeValidator(_strict_sequence_to_tuple)]`
* `gating_checkpoints: Annotated[tuple[CheckpointType, ...], BeforeValidator(_strict_sequence_to_tuple)]`
* `concordance_enabled: bool`
* `concordance_min_delta: float = Field(ge=0.0, lt=1.0, allow_inf_nan=False)`
* `concordance_metric: ConcordanceMetricName`
* `concordance_reported_metrics: Annotated[tuple[ConcordanceMetricName, ...], BeforeValidator(_strict_sequence_to_tuple)]`
* `concordance_gating_targets: Annotated[tuple[BaselineTarget, ...], BeforeValidator(_strict_sequence_to_tuple)]`
* `concordance_aggregation: ConcordanceAggregationMode`
* `concordance_require_ci_low_positive: bool`
* `concordance_include_references: bool`
* `candidate_mode: EvalCandidateMode`
* `reference_teacher_modes: Annotated[tuple[EvalReferenceTeacherMode, ...], BeforeValidator(_strict_sequence_to_tuple)]`
* `reference_classical_model: BaselineModelName`
* `eval_subdir: str`
* `synthetic_eval_subdir: str`
* `mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
* `metric_verify_atol: float = Field(gt=0.0, le=1e-4, allow_inf_nan=False)`
* `max_parquet_bytes: int = Field(ge=1024)`
* `max_audit_json_bytes: int = Field(ge=1024)`
* `ui_cache_entries: int = Field(ge=1, le=256)`

`@model_validator(mode="after")` on `EvalConfig`:
* Non-empty unique tuples for `reported_metrics`, `bootstrap_gating_targets`, `gating_checkpoints`, `concordance_reported_metrics`, `concordance_gating_targets`, and `reference_teacher_modes`.
* `primary_metric in reported_metrics` and `concordance_metric in concordance_reported_metrics`.
* `candidate_mode not in reference_teacher_modes`.
* `_validate_safe_rel_posix_path()` on `eval_subdir` and `synthetic_eval_subdir`, asserting `norm_eval != norm_synth`.
* Property `candidate_model_name -> EvalModelName`: `"multimodal_teacher"` for `"multimodal"`, `"full_multimodal_teacher"` for `"full_multimodal"`.
* Teacher mode-to-model mapping (`TEACHER_MODE_TO_MODEL_NAME` in `src/samav/eval/schemas.py`): `"multimodal" -> "multimodal_teacher"`, `"eeg_only" -> "eeg_only_teacher"`, `"full_multimodal" -> "full_multimodal_teacher"`. Under `--teacher-root` (default `<data_dir>/[synthetic/]teacher/<dataset>`), each mode's artifacts resolve to `<teacher_root>/<mode>/{teacher_audit.json, oof_predictions.parquet}`.

**Hydra YAML defaults (`configs/eval/default.yaml`):**
```yaml
n_bootstrap: 2000
bootstrap_chunk_size: 256
ci_level: 0.95
min_valid_replicate_ratio: 0.85
primary_metric: auroc
reported_metrics: [auroc, balanced_accuracy, macro_f1]
bootstrap_gating_targets: [valence, arousal]
gating_checkpoints: [vk, final]
concordance_enabled: true
concordance_min_delta: 0.05
concordance_metric: balanced_accuracy
concordance_reported_metrics: [balanced_accuracy, accuracy]
concordance_gating_targets: [valence, arousal]
concordance_aggregation: target_mean
concordance_require_ci_low_positive: false
concordance_include_references: true
candidate_mode: multimodal
reference_teacher_modes: [eeg_only]
reference_classical_model: multimodal_classical
eval_subdir: eval
synthetic_eval_subdir: synthetic/eval
mlflow_experiment_name: samav-eval
metric_verify_atol: 1.0e-9
max_parquet_bytes: 67108864
max_audit_json_bytes: 4194304
ui_cache_entries: 16
```

**Fast CI preset (`configs/eval/fast_ci.yaml`):**
```yaml
defaults:
  - /eval/default@_here_
  - _self_

n_bootstrap: 200
```

**`P1-S13` Full-Multimodal preset (`configs/eval/full_multimodal.yaml`):**
```yaml
defaults:
  - /eval/default@_here_
  - _self_

candidate_mode: full_multimodal
reference_teacher_modes: [eeg_only, multimodal]
```

**Param Budget Verification:** `244` (existing `SamavConfig`) `+ 26` (`EvalConfig`) `= 270` (`+ 7` `RunBundle` params `= 277 <= 384` `MAX_RUN_PARAMS`, leaving `107` params of `R1.3` headroom).

### 4.2 Persisted Output Schemas (`src/samav/eval/schemas.py` & `_io.py`)

All Parquet files use `compression="zstd"` with explicit `nullable=False` PyArrow schemas:

1. **`bootstrap_comparisons.parquet`** (canonical sort: `(protocol, checkpoint_type, reference_model, target, metric)` — `108` rows under default config):
   | Column | Arrow Type | Bounds / Semantics |
   | :--- | :--- | :--- |
   | `protocol` | `string` | `"loso"` \| `"lso"` \| `"bi_disjoint"` |
   | `checkpoint_type` | `string` | `"vk"` \| `"final"` |
   | `candidate_model` | `string` | `"multimodal_teacher"` \| `"full_multimodal_teacher"` |
   | `reference_model` | `string` | `"eeg_only_teacher"` \| `"multimodal_teacher"` \| `"multimodal_classical"` \| ... |
   | `target` | `string` | `"valence"` \| `"arousal"` \| `"stress"` |
   | `metric` | `string` | `"auroc"` \| `"balanced_accuracy"` \| `"macro_f1"` |
   | `n_subjects` | `int64` | `>= 2` (exact unique subject count in pooled test OOF) |
   | `n_windows` | `int64` | `>= 2` (exact test-fold window count matching `role == "test"` in `<splits_dir>/<protocol>.parquet`) |
   | `candidate_score` | `float64` | finite, `[0.0, 1.0]` |
   | `reference_score` | `float64` | finite, `[0.0, 1.0]` |
   | `delta_obs` | `float64` | `candidate_score - reference_score`, finite, `[-1.0, 1.0]` |
   | `ci_low` | `float64` | finite, `[-1.0, 1.0]`, `ci_low <= ci_high + 1e-12` |
   | `ci_high` | `float64` | finite, `[-1.0, 1.0]` |
   | `p_value_one_sided` | `float64` | `mean(deltas <= 0.0)`, finite, `[0.0, 1.0]` |
   | `valid_replicates` | `int64` | `1 <= valid_replicates <= n_bootstrap` (and `>= ceil(min_valid_replicate_ratio * n_bootstrap)` on gated slices; diagnostic-only slices below ratio emit a structured warning) |
   | `passed` | `bool` | `ci_low > 0.0` |

2. **`concordance_audit.parquet`** (canonical sort: `(protocol, model_name, checkpoint_type, target, metric)` — `90` rows under default config; 0-row schema-valid table iff `concordance_enabled == False`):
   | Column | Arrow Type | Bounds / Semantics |
   | :--- | :--- | :--- |
   | `protocol` | `string` | `"loso"` \| `"lso"` \| `"bi_disjoint"` |
   | `model_name` | `string` | `EvalModelName` |
   | `checkpoint_type` | `string` | `"vk"` \| `"final"` \| `"none"` (`"none"` for classical baselines) |
   | `target` | `string` | `"valence"` \| `"arousal"` \| `"stress"` |
   | `metric` | `string` | `"balanced_accuracy"` \| `"accuracy"` |
   | `n_subjects` | `int64` | `>= 2` |
   | `n_windows` | `int64` | `== n_concordant + n_discordant` |
   | `n_concordant` | `int64` | `>= 1` |
   | `n_discordant` | `int64` | `>= 1` |
   | `score_concordant` | `float64` | finite, `[0.0, 1.0]` |
   | `score_discordant` | `float64` | finite, `[0.0, 1.0]` |
   | `delta_concordance` | `float64` | `score_concordant - score_discordant`, finite, `[-1.0, 1.0]` |
   | `ci_low` | `float64` | finite, `[-1.0, 1.0]`, `ci_low <= ci_high + 1e-12` |
   | `ci_high` | `float64` | finite, `[-1.0, 1.0]` |
   | `p_value_one_sided` | `float64` | `mean(deltas <= 0.0)`, finite, `[0.0, 1.0]` |
   | `valid_replicates` | `int64` | `1 <= valid_replicates <= n_bootstrap` (and `>= ceil(min_valid_replicate_ratio * n_bootstrap)` on gated slices; diagnostic-only slices below ratio emit a structured warning) |
   | `passed` | `bool` | `delta_concordance > concordance_min_delta and (not concordance_require_ci_low_positive or ci_low > 0.0)` |

3. **`eval_audit.json` (`EvalAuditReport`):** Strict Pydantic v2 (`strict=True, extra="forbid", frozen=True, validate_default=True`) matching every field in `FS-P1-S12` §4 FR-3, with finite float validators (`allow_inf_nan=False`), `SHA256_HEX_PATTERN` on all SHA fields, and `Gate1CheckSummary` (`bootstrap_checks_passed`, `bootstrap_checks_total`, `concordance_checks_passed`, `concordance_checks_total`, `failed_bootstrap_slices`, `failed_concordance_slices`, `min_bootstrap_ci_low`, `min_concordance_delta`).

4. **`EvalDryRunPlan` & `EvalVerificationResult`:** Dedicated Pydantic v2 models (`strict=True, extra="forbid", frozen=True`). `--dry-run` **always** returns `EvalDryRunPlan` (never a fabricated `EvalAuditReport`).

---

## 5. Core Algorithms & Mathematical Specifications

### 5.1 Pure-NumPy Metrics (`src/samav/eval/_metrics.py`)

All computations use `float64` and reject `bool`-as-`int` / non-finite / out-of-range inputs at boundaries:

1. **Tie-Aware Mann-Whitney AUROC (`auroc_f64(y_true, y_score) -> float`):**
   * Precondition: `y_true` has length `N >= 2` with `n_pos > 0` and `n_neg > 0`.
   * Sort `y_score` stably via `order = np.argsort(y_score, kind="mergesort")`, `sorted_scores = y_score[order]`, `sorted_y = y_true[order]`.
   * Compute 1-based average ranks for ties without Python loops over `N`:
     * Find tie group boundaries via `change = np.empty(N + 1, dtype=np.bool_); change[0] = True; change[-1] = True; change[1:-1] = sorted_scores[1:] != sorted_scores[:-1]`.
     * `idx = np.flatnonzero(change)` gives group starts `idx[:-1]` and ends `idx[1:]`.
     * Group average 1-based rank for group `[s, e)` is `0.5 * (s + 1 + e)`; broadcast with `np.repeat(avg_ranks, idx[1:] - idx[:-1])`.
   * `sum_pos_ranks = float(ranks[sorted_y == 1].sum())`
   * `auroc = (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)` (clamped to `[0.0, 1.0]` only for `1e-15` float rounding).
   * Exact `< 1e-12` parity with `sklearn.metrics.roc_auc_score` on continuous, partially tied, and all-constant scores.

2. **Per-Subject Confusion-Vector Aggregation (`confusion_counts_per_subject` + `metrics_from_confusion`):**
   * For each subject `m in 0..M-1`, precompute `C[m] = [tp_m, fp_m, tn_m, fn_m]` (`(M, 4)`, `int64`).
   * Given subject multiplicity matrix `W` (`(B, M)`, `int64`), `agg = W @ C` (`(B, 4)`, `int64`) computes all `B` replicates in one BLAS call (`< 1 ms` for `B = 2,000, M = 32`):
     * `tp, fp, tn, fn = agg[:, 0], agg[:, 1], agg[:, 2], agg[:, 3]`
     * `pos = tp + fn`, `neg = tn + fp`, `total = pos + neg`
     * `accuracy = (tp + tn) / total` (valid iff `total > 0`)
     * `balanced_accuracy = 0.5 * (tp / pos + tn / neg)` (valid iff `pos > 0 and neg > 0`)
     * `macro_f1`: `f1_pos = np.where((2*tp + fp + fn) > 0, 2*tp / (2*tp + fp + fn), 0.0)`, `f1_neg = np.where((2*tn + fp + fn) > 0, 2*tn / (2*tn + fp + fn), 0.0)`, `macro_f1 = 0.5 * (f1_pos + f1_neg)` (valid iff `pos > 0 and neg > 0`, matching `sklearn.metrics.f1_score(..., average="macro", zero_division=0)`).

### 5.2 Paired Subject-Level Cluster Bootstrap (`src/samav/eval/bootstrap.py`)

```python
_PROTOCOL_SEED_OFFSET: Final[dict[SplitProtocol, int]] = {
    "loso": 0,
    "lso": 10_000,
    "bi_disjoint": 20_000,
}
```
* **Deterministic Subject Weight Matrix (`build_subject_weight_matrix(n_subjects, n_bootstrap, *, seed, protocol)`):**
  * `protocol_seed = (seed + _PROTOCOL_SEED_OFFSET[protocol]) % (MAX_SEED + 1)`
  * `draws = np.random.default_rng(protocol_seed).integers(0, n_subjects, size=(n_bootstrap, n_subjects))`
  * Build `W` (`(B, M)`, `int64`) via vectorized `np.add.at(W, (np.arange(B)[:, None], draws), 1)`.
  * Return `(draws, W)`.
* **Re-Validation on Public Entry Point (`paired_subject_bootstrap(request: PairedBootstrapRequest)`):**
  * Validates equal array lengths (`>= 2`), unique `window_id`, exact `(fold_id, window_id)` (matching the split table's `role == "test"` pairs with split `fold_id: int32` cast to `int64`; no OOF `role` column filtering occurs), `subject_id` & `y_true` alignment between candidate and reference, `y_true in {0, 1}`, `y_pred in {0, 1}`, finite `y_prob in [0.0, 1.0]`, pooled `n_pos > 0 and n_neg > 0`, and `M >= 2` unique sorted subjects.
  * For `balanced_accuracy` and `macro_f1`: uses `W @ C_cand` and `W @ C_ref`; valid mask is `(pos_b > 0) & (neg_b > 0)`.
  * **Normative Weighted Tie-Group Mann-Whitney AUROC (`auroc`):**
    * *Inputs:* `y_true` (`(N,)`, `int64` in `{0, 1}`), `y_score` (`(N,)`, `float64`), `subj_idx` (`(N,)`, `int64` in `0..M-1`), subject multiplicity matrix `W` (`(B, M)`, `int64`), `valid_mask` (`(B,)`, `bool` from `(W @ pos_per_subj > 0) & (W @ neg_per_subj > 0)`), and `chunk_size = eval_cfg.bootstrap_chunk_size` (default `256`, keeping peak RAM `< 20 MB`).
    * *Once-per-slice precompute* (computed once per `(protocol, model, target, checkpoint)`, and shared across candidate checkpoints for classical references so default config runs `45` distinct AUROC passes rather than `72`):
      1. `order = np.argsort(y_score, kind="mergesort")`
      2. `sorted_scores = y_score[order]`, `subj_sorted = subj_idx[order]`, `y_sorted = y_true[order]`
      3. Tie-group boundaries: `change = np.empty(N, dtype=np.bool_); change[0] = True; change[1:] = sorted_scores[1:] != sorted_scores[:-1]; group_starts = np.flatnonzero(change)` (`G = len(group_starts)`).
      4. `n_pos_valid = (W[valid_mask] @ pos_per_subj).astype(np.float64)` and `n_neg_valid = (W[valid_mask] @ neg_per_subj).astype(np.float64)`.
    * *Per-chunk scoring* over `W_valid = W[valid_mask]` in slices of `chunk_size` rows (`k <= chunk_size`):
      1. Gather window weights: `w = W_chunk[:, subj_sorted].astype(np.float64)` (`(k, N)`).
      2. Compute per-tie-group total and positive weights (`(k, G)`) via `T = np.add.reduceat(w, group_starts, axis=1)` and `P = np.add.reduceat(w * y_sorted, group_starts, axis=1)`.
      3. Preceding cumulative weight: `cum_prev = np.cumsum(T, axis=1) - T`.
      4. `sum_pos_ranks = np.sum(P * (cum_prev + 0.5 * (T + 1.0)), axis=1)`.
      5. `auroc_chunk = np.clip((sum_pos_ranks - 0.5 * n_pos_c * (n_pos_c + 1.0)) / (n_pos_c * n_neg_c), 0.0, 1.0)`.
    * *Pairing & Reuse:* Candidate and reference models are scored with independent sort orders (`order_cand`, `order_ref`) on the shared `W` and shared `valid_mask`. Classical reference replicate vectors are cached per `(protocol, target)` and reused across both `vk` and `final` candidate checkpoints.
    * *Worked Unit-Test Vectors (exact to `< 1e-13` with naive subject concatenation):*
      * Tied scores: item `a` (`y=1`, weight `2`) and item `b` (`y=0`, weight `1`) with `score(a) == score(b)` -> `T_0 = 3`, `P_0 = 2`, `cum_prev_0 = 0`, `sum_pos_ranks = 2 * (0 + 0.5 * 4) = 4.0`, `auroc = (4.0 - 3.0) / 2.0 = 0.5`.
      * Ordered scores: `score(a) > score(b)` -> group 0 (`T_0=1, P_0=0`), group 1 (`T_1=2, P_1=2, cum_prev_1=1`), `sum_pos_ranks = 2 * (1 + 0.5 * 3) = 5.0`, `auroc = (5.0 - 3.0) / 2.0 = 1.0`.
  * **Fatal vs. Diagnostic Valid-Replicate Policy:** Always require `valid_replicates >= 1` (raise `EvaluationError` if `0`). If `valid_replicates < math.ceil(min_valid_replicate_ratio * n_bootstrap)`: raise `EvaluationError` on **gated** slices (`metric == primary_metric`, `checkpoint_type in gating_checkpoints`, `target in bootstrap_gating_targets`); on **diagnostic-only** slices (`stress`, non-primary metrics, non-gating checkpoints), record a structured warning in `EvalAuditReport.warnings` instead of aborting the run.
  * Compute `alpha_half = 50.0 * (1.0 - ci_level)`, `ci_low = float(np.percentile(deltas, alpha_half, method="linear"))`, `ci_high = float(np.percentile(deltas, 100.0 - alpha_half, method="linear"))`, `p_value_one_sided = float(np.mean(deltas <= 0.0))`, `passed = bool(ci_low > 0.0)`.

### 5.3 DEAP Consensus Concordance Audit (`src/samav/eval/concordance.py`)

* Sole evaluation-time reader of `audit_is_concordant` from `manifest.parquet`: receives `manifest_path: Path` from `_io.py` and projects `("window_id", "subject_id", "valence_bin", "arousal_bin", "quadrant", "audit_is_concordant")` directly via `_io.read_bounded_eval_parquet(...)`.
* Joins each `(protocol, model_name, checkpoint_type, target)` OOF slice on `window_id`, asserting `subject_id` and `y_true` match `manifest.parquet`.
* Partitions rows into `concordant` (`audit_is_concordant == True`) and `discordant` (`audit_is_concordant == False`), asserting `n_concordant > 0` and `n_discordant > 0` (and both classes present in both subsets on pooled data when `balanced_accuracy` is requested).
* Reuses the exact same per-protocol subject weight matrix `W` (`(B, M)`):
  * `agg_conc = W @ C_conc`, `agg_disc = W @ C_disc`.
  * For `"accuracy"`: valid iff `total_conc_b > 0 and total_disc_b > 0`.
  * For `"balanced_accuracy"`: valid iff `pos_conc_b > 0 and neg_conc_b > 0 and pos_disc_b > 0 and neg_disc_b > 0`.
  * **Fatal vs. Diagnostic Valid-Replicate Policy:** Always require `valid_replicates >= 1` (raise `EvaluationError` if `0`). If `valid_replicates < math.ceil(min_valid_replicate_ratio * n_bootstrap)`: raise `EvaluationError` on **gated** slices (`model_name == candidate_model`, `metric == concordance_metric`, `checkpoint_type in gating_checkpoints`, `target in concordance_gating_targets`); on **diagnostic-only** slices (`stress`, non-gating metrics/checkpoints, or reference models), record a structured warning in `EvalAuditReport.warnings` instead of aborting the run.
  * Compute `delta_concordance = score_concordant - score_discordant`, `ci_low`, `ci_high`, `p_value_one_sided = float(np.mean(deltas <= 0.0))`, and row `passed`.
* **Gate 1 Concordance Roll-Up (`evaluate_gate1_concordance`):**
  * If `not cfg.concordance_enabled`: `passed=True`, `0/0` checks, `min_concordance_delta=0.0`.
  * If `cfg.concordance_aggregation == "target_mean"` (default): for each `(protocol, checkpoint_type)` where `checkpoint_type in cfg.gating_checkpoints`, average `delta_concordance` across `cfg.concordance_gating_targets`; if `concordance_require_ci_low_positive == True`, also compute paired target-mean `ci_low_mean` over joint valid replicates across `cfg.concordance_gating_targets` using `W` (requiring `valid_joint >= ceil(min_valid_replicate_ratio * n_bootstrap)`). Passes iff `mean_delta > cfg.concordance_min_delta` (and `ci_low_mean > 0.0` when required). Failure label: `f"{protocol}/{checkpoint_type}/mean({'+'.join(cfg.concordance_gating_targets)})"`.
  * If `cfg.concordance_aggregation == "per_slice"`: evaluate each `(protocol, checkpoint_type, target)` row individually; failure label: `f"{protocol}/{checkpoint_type}/{target}"`.

---

## 6. Concurrency, Idempotency, Four-Gate Verifier & Tracking

### 6.1 Orchestration & Atomic Promotion (`src/samav/eval/pipeline.py`)

1. **`plan_eval_dry_run(request: EvalPipelineRequest) -> EvalDryRunPlan`:**
   * Zero-lock, zero-write, zero-cloud pre-flight validator. Resolves paths, checks non-symlink/size bounds, loads `manifest.parquet` (`--strict-full` or non-synthetic expected subject/window count check), runs `assert_no_leakage()` and `compute_split_sha256()` on all `3` protocols, validates `baseline_summary.json` and `teacher_audit.json` (`candidate_mode` + `reference_teacher_modes`) for `passed == True`, `dataset`, `is_synthetic`, `manifest_sha256`, `split_sha256_by_protocol`, live `oof_sha256`, and controlled Teacher ablation parity (`trainer` + shared-modality `modality_provenance`), and returns `EvalDryRunPlan`.
2. **`run_eval_pipeline(request: EvalPipelineRequest, *, tracking_backend: TrackingBackend | None = None) -> EvalAuditReport`:**
   * Acquires sibling lock `eval_dir.parent / f".{eval_cfg.candidate_mode}.eval.lock"` via `pipeline_lock(..., timeout_seconds=splits_cfg.lock_timeout_seconds, stale_ttl_seconds=splits_cfg.stale_lock_ttl_seconds, warnings=lock_warnings, error_cls=EvaluationError)`.
   * **Cheap Staleness-Proof Cache Hit (`not request.force`):** Runs `evaluate_eval_dir(..., run_recomputation=False, check_dvc=False)` (checking `eval_audit.json` bounds/schema/`passed == True`, `existing.seed == cfg.seed`, `existing.eval_config_hash == eval_config_hash`, zero-orphan directory, live upstream SHA + ablation parity, and output Parquet SHA-256 digests — skipping Gate 4 recomputation so cache hits complete in `< 0.5 s`). If valid, returns `existing.model_copy(update={"cache_hit": True})`.
   * **Staged Execution & Pre-Promotion Verification:** Writes staged Parquet files in `eval_dir.parent`:
     * `.staging_{candidate_mode}_{run_uuid}_bootstrap_comparisons.parquet`
     * `.staging_{candidate_mode}_{run_uuid}_concordance_audit.parquet`
     Builds `candidate_report` (`passed=False`) and calls `evaluate_eval_dir(..., candidate_report=candidate_report, artifact_paths=EvalArtifactPaths(bootstrap_path=staged_boot, concordance_path=staged_conc, audit_path=None), run_recomputation=False, check_dvc=False)` (verifying Gates 1–3 + digest/verdict consistency without running the bootstrap engine twice on a fresh run; Gate 4 full recomputation runs on explicit `samav eval verify` / `verify_eval()`). Raises `EvaluationError` if staged verification fails.
   * **Transactional Backup & Audit-Last Promotion:** Rejects symlink targets, backs up existing live outputs (`eval_audit.json` moved first so lock-free readers never see mixed generations) into `eval_dir.parent / f".backup_{candidate_mode}_{run_uuid}"`, `os.replace()`s both Parquet files into `eval_dir`, writes `eval_audit.json` **last** via `atomic_write_json()`, rolls back cleanly on any failure, and cleans up staging/backup files in `finally:`.
   * **Post-Promotion DVC & MLflow:** Runs `check_dvc_status(eval_dir, timeout_seconds=splits_cfg.dvc_status_timeout_seconds)` when `not skip_dvc and not synthetic`, logs `eval_*` params, compact `<= 64`-char numeric Gate 1 metrics (`gate1.*`, `b.*`, `c.*`), and `eval_audit.json` (`artifact_path="eval"`) to `dev` MLflow (`samav-eval`) when `not skip_cloud` (catching `SamavError` as warning with `mlflow_run_id=None`), and updates `eval_audit.json` atomically.

### 6.2 Four-Gate Read-Only Verifier (`src/samav/eval/verifier.py`)

`verify_eval(...) -> EvalVerificationResult` (and internal `evaluate_eval_dir(...)` reused for staging):
* **Gate 1 (Provenance, Bounds, Zero-Orphan & Schema):** Rejects symlinks and oversized files (`max_parquet_bytes`, `max_audit_json_bytes`), asserts `eval_dir` contains strictly `{"bootstrap_comparisons.parquet", "concordance_audit.parquet", "eval_audit.json"}` (when checking live `eval_dir`), validates `EvalAuditReport`, exact `BOOTSTRAP_ARROW_SCHEMA` / `CONCORDANCE_ARROW_SCHEMA` (`nullable=False`, 0 nulls), `--strict-full` / non-synthetic expected counts, `eval_config_hash`, `bootstrap_parquet_sha256` / `concordance_parquet_sha256`, live upstream SHA + `passed == True` + `assert_no_leakage()` parity, and controlled Teacher ablation parity (`trainer` + shared-modality `modality_provenance`).
* **Gate 2 (Coverage & Canonical Order):** Asserts canonical sort order, zero duplicate keys, exact expected key sets (`108` bootstrap rows, `90` concordance rows under default config), and `n_concordant + n_discordant == n_windows == live_test_count(protocol)`.
* **Gate 3 (Numerical Hygiene & Interval Monotonicity):** Asserts zero `NaN`/`Inf`, scores in `[0.0, 1.0]`, deltas & CIs in `[-1.0, 1.0]`, `ci_low <= ci_high + 1e-12`, `0.0 <= p_value_one_sided <= 1.0`, `1 <= valid_replicates <= n_bootstrap` on all rows, and `valid_replicates >= ceil(min_valid_replicate_ratio * n_bootstrap)` on gated rows (emitting a structured warning on diagnostic-only rows below the threshold). Emits a structured warning (not an error) if finite-sample cluster-bootstrap bias places `delta_obs` or `delta_concordance` outside `[ci_low, ci_high]`.
* **Gate 4 (Seeded Recomputation & Verdict Consistency — run by `verify_eval()`, skipped when `run_recomputation=False` on cache-hit/staging):** Re-runs `paired_subject_bootstrap` and `compute_concordance_audit` with `report.seed` against live upstream Parquets, asserting every numeric column matches within `eval_cfg.metric_verify_atol` (`1e-9`), every row `passed` flag matches its formula, and `gate1_summary`, `gate1_bootstrap_passed`, `gate1_concordance_passed`, and `gate1_overall_passed` match `eval_audit.json` 100%.

---

## 7. CLI & Workbench Page 10 Design

### 7.1 CLI (`src/samav/cli/eval.py`)

* `samav eval run <dataset>`: Options `--candidate-mode multimodal|full_multimodal`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--fail-on-gate`, `--format text|json`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--baselines-dir`, `--teacher-root`, `--eval-dir`, `--config-dir`, `-o/--override`.
  * Validates `dataset` against `SAFE_IDENTIFIER_PATTERN`. Applies `eval.candidate_mode=<candidate_mode>` override when `--candidate-mode` is passed (unless already overridden via `-o`).
  * `--dry-run` invokes `plan_eval_dry_run()` and prints a Rich dry-run plan table or JSON.
  * Live run invokes `run_eval_pipeline()`, prints Rich Gate 1 Scorecard + Bootstrap & Concordance summary tables (or JSON), and exits `1` if `not report.passed` OR (`fail_on_gate and not report.gate1_overall_passed`).
* `samav eval verify <dataset>`: Same path/mode/override flags (without `--force`, `--dry-run`, `--skip-cloud`, `--fail-on-gate`), runs `verify_eval()`, prints Rich summary or JSON, exits `0` (`passed == True`) or `1` (`passed == False`).

### 7.2 SAMAV Workbench Page 10 (`10_gate1_evaluation.py` & `eval_helpers.py`)

* **Namespaced Session State (`eval_*`):** `eval_dataset`, `eval_synthetic`, `eval_candidate_mode`, `eval_n_bootstrap`, `eval_force`, `eval_skip_cloud`, `eval_last_error`, `eval_last_banner`, `eval_prev_context`. Switching `(dataset, synthetic, candidate_mode)` clears `eval_last_error` and `eval_last_banner` without resetting unrelated user toggles (`eval_n_bootstrap`, `eval_force`).
* **Cloud Safety:** `skip_cloud` is locked `True` whenever `synthetic=True` or `SAMAV_SKIP_CLOUD` is truthy (`resolve_skip_cloud()`).
* **Cache Invalidation (`@st.cache_data`):** Keyed on `cache_tokens_for_eval(...) -> tuple[StatToken, ...]` covering `lstat()` tokens for `eval_audit.json`, `bootstrap_comparisons.parquet`, `concordance_audit.parquet`, `manifest.parquet`, all `3` split Parquets, `baseline_summary.json`, and candidate/reference `teacher_audit.json` files (`max_entries=eval_cfg.ui_cache_entries`).
* **Missing vs. Corrupt Handling:**
  * Absent `eval_audit.json` -> renders `st.info` with the exact copy-pasteable `uv run samav eval run ...` CLI command.
  * Corrupt, oversized, or symlinked `eval_audit.json` or Parquet -> renders `st.error` (never swallowed as empty state).
* **1-Click Trigger & Data Boundary:** Sidebar **Run Gate 1 Evaluation** button executes `run_eval_pipeline()` inside `st.spinner(...)` (no `< 1 s` claim; default `B=2,000` takes `~10–40 s` on CPU). Page 10 and `eval_helpers.py` consume only the persisted `score_concordant`/`score_discordant`/`delta_concordance` columns from `concordance_audit.parquet` and never reference `audit_is_concordant`.
* **Visualizations (Plotly):**
  * **Gate 1 Scorecard Banner:** 4 `st.metric` cards (Overall Gate 1 `PASS`/`FAIL`, Bootstrap Lift vs. Classical, Bootstrap Lift vs. EEG-Only, DEAP Concordance Gap `> 5 pp`) + `dvc_status` & `cache_hit` caption.
  * **Bootstrap CI Forest Plot:** Horizontal error bars (`delta_obs` with `[ci_low, ci_high]` whiskers) comparing `vk` vs. `final` across `valence`, `arousal`, `stress` with a vertical `x = 0.0` dashed reference line, filterable by `protocol`, `metric` (default `primary_metric`), and `reference_model`.
  * **DEAP Concordance Grouped Bar Chart:** Concordant vs. Discordant accuracy (`score_concordant` vs. `score_discordant`, hover showing `delta_concordance` and 95% CI) with an annotated `+5 pp` threshold callout, paired with filterable bootstrap and concordance tables.

---

## 8. Testability, Verification & CI Plan

### 8.1 Offline Automated Test Suite

| Test File | Key Assertions |
| :--- | :--- |
| `tests/test_eval_bootstrap.py` | `< 1e-12` parity between `_metrics.py` (`auroc`, `balanced_accuracy`, `macro_f1`, `accuracy`) and `sklearn.metrics` across continuous, tied, and constant scores; weighted Mann-Whitney exact parity with naive subject-concatenation bootstrap (including the two worked tie-group test vectors); order-independent seeded determinism; `ci_low > 0` (`passed=True`) on deterministic synthetic superior model; `delta_obs == 0.0` (`passed=False`) on identical models; single-class replicate skipping & `< min_valid_replicate_ratio` fatal on gated slice vs. warning on diagnostic slice; `fast_ci` (`B=200`) timing guard (`< 5 s`); `EvalConfig` invariants and `SamavConfig + RunBundle <= MAX_RUN_PARAMS (384)` budget check. |
| `tests/test_eval_concordance.py` | Accurate Concordant vs. Discordant `balanced_accuracy` & `accuracy` + subject-bootstrap CIs using `audit_is_concordant` on deterministic fixtures guaranteeing both concordance groups and both classes; base-rate-skewed constant dummy produces `0.0 pp` `balanced_accuracy` gap (proving immunity to raw-accuracy false pass); single-class subset replicate handling (fatal on gated slice, warning on diagnostic slice); `target_mean` (`6/6`) vs. `per_slice` (`12/12`) aggregation + `concordance_require_ci_low_positive=True`; reference model (`checkpoint_type="none"`) auditing; `> 0.05` threshold pass/fail boundary. |
| `tests/test_eval_verifier.py` | End-to-end synthetic pipeline (`run_deap_pipeline` -> `run_splits_pipeline` -> `run_baselines_pipeline` -> `run_eeg/ppg_embedding_pipeline` -> `run_normalization_pipeline` -> `run_teacher_pipeline` -> `plan_eval_dry_run` -> `run_eval_pipeline` -> `verify_eval`); cheap cache-hit idempotency (confirming Gate 4 recomputation is not invoked on cache hit); `--fail-on-gate` exit code `1` on synthetic mock; Gate 2 key counts with two reference teacher modes (`configs/eval/full_multimodal.yaml`: `162` bootstrap rows, `126` concordance rows); upstream `manifest_sha256` / `split_sha256` / `oof_sha256` drift; controlled-ablation mismatch (`trainer` or `encoder_name` mismatch between candidate & reference Teacher); symlink/size/orphan file rejection; missing/duplicate rows; `NaN`/`Inf` & `ci_low > ci_high` inversion; seeded recomputation drift & tampered `passed`/`gate1_overall_passed`; upstream `TeacherAuditReport` & `BaselineSummary` contract drift check; MLflow `<= 64`-char `SAFE_IDENTIFIER_PATTERN` metric-key validation. |
| `tests/test_ui_eval.py` | Pure helper tests (`cache_tokens_for_eval`, `build_bootstrap_forest_figure`, `build_concordance_bar_figure`, `format_eval_cli_command`, absent vs. corrupt loader distinction) + Streamlit `AppTest` covering empty `st.info`, corrupt/symlinked `st.error`, populated Gate 1 scorecard/charts, and context-switch error clearing. |
| `tests/test_boundaries.py` & `tests/test_repo_hygiene.py` | AST & subprocess zero-`scipy`/`sklearn`/`torch`/`pandas` isolation for `src/samav/eval/` & `src/samav/cli/eval.py`; repo-wide `audit_is_concordant` quarantine (strictly `src/samav/data/`, `src/samav/eval/concordance.py`, `src/samav/ui/pages/01_deap_inspector.py`); `data/eval/` `.gitignore` & `dvc.yaml` disjoint-outs + `--skip-cloud --skip-dvc` + existing repo `deps` guard. |

### 8.2 Exact Verification & CI Commands

```bash
# 1. Quality gates (exact CI commands from .github/workflows/ci.yml)
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest

# 2. Hermetic synthetic CI smoke (runs in < 5s on CPU after synthetic teacher step)
uv run samav eval run deap --synthetic --dry-run --skip-cloud --skip-dvc -o eval=fast_ci
uv run samav eval run deap --synthetic --skip-cloud --skip-dvc -o eval=fast_ci
uv run samav eval verify deap --synthetic --skip-dvc -o eval=fast_ci

# 3. DVC DAG validation
uv run --group mlops dvc dag
uv run --group mlops dvc stage list

# 4. Real DEAP R1.2 evaluation (post-build, ~10-40s on CPU)
uv run samav eval run deap
uv run samav eval verify deap --strict-full
```
