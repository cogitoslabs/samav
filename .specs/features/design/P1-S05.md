---
title: "SAMAV Design Spec P1-S05: Track A vs. Track B Leakage Verification"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S05"
version: "1.0"
status: "Design Completed"
date: 2026-12-16
---

# Design Specification — P1-S05: Track A vs. Track B Leakage Verification

## 1. Overview & Design Goals

This document defines the detailed implementation design for **`P1-S05`** (`Track A vs. Track B Leakage Verification`), building directly on `P1-S01` (Hydra + strict Pydantic v2 config, provenance, CI gates), `P1-S02` (protocol-isolated MLflow tracking), `P1-S03` (canonical `manifest.parquet` & `signals/*.npz`, synthetic DEAP fixture, unified `samav` CLI, SAMAV Workbench), and `P1-S04` (frozen `bi_disjoint.parquet` and hard `assert_no_leakage` gate).

`P1-S05` delivers:
1. A **strictly quarantined Track A generator** (`src/samav/audit/leaky_split.py`) producing an in-memory random window-level stratified $k$-fold split that deliberately ignores `subject_id`, `stimulus_id`, and `trial_idx`, never writes to `data/splits/`, and is statically blocked from import outside `src/samav/audit/`.
2. A **fast, deterministic, dataset-agnostic CPU probe** (`src/samav/audit/probe.py`) extracting $2C$ pure-NumPy features per window (per-channel log-variance + per-channel mean absolute first difference; $68$ features for DEAP's $34$ canonical channels) and evaluating fold-local `StandardScaler` + `LogisticRegression` on both `valence_bin` and `arousal_bin` across Track A and frozen `P1-S04` Track B (`bi_disjoint.parquet`).
3. An **orchestrated audit pipeline & read-only verifier** (`src/samav/audit/pipeline.py` & `src/samav/audit/schemas.py`) that executes `assert_no_leakage` against both tracks, computes the Leakage Inflation Gap ($\Delta \text{Acc}$, $\Delta \text{AUROC}$), atomically persists a Pydantic-validated `track_ab_report.json` under cross-platform locking, and optionally logs metrics/artifacts to `dev` MLflow under experiment `samav-leakage-audit`.
4. A **realistic per-trial autocorrelation signature** in `src/samav/data/adapters/deap_synthetic.py` so offline CI reproduces trial memorization under Track A and honest generalization under Track B ($\Delta \text{Acc}_{\text{valence}} > 0.05$).
5. **Unified CLI commands** (`samav audit leakage <dataset>` and `samav audit verify <dataset>`), **SAMAV Workbench Page 3** (`src/samav/ui/pages/03_leakage_audit.py`), and offline CI + `AppTest` UI verification suites.

### 1.1 Architectural Decision Table

| ID | Area | Decision | Rationale & Cross-Story Impact |
| :--- | :--- | :--- | :--- |
| **DEC-01** | `SamavConfig` Backward Compatibility | Add `audit: AuditConfig \| None = None` to `SamavConfig` in `src/samav/config/schema.py`, add `configs/audit/leakage.yaml`, and add `- audit: leakage` to `configs/config.yaml`. | Mirrors `P1-S02` (`tracking`), `P1-S03` (`dataset`), and `P1-S04` (`splits`). All existing offline YAML fixtures remain 100% backward-compatible. Keeps `AuditConfig` compact (14 scalar fields; total flattened MLflow params `88 <= 128` `MAX_RUN_PARAMS` limit). Uses `${seed}` interpolation so root `seed` remains the single source of truth. |
| **DEC-02** | Track A 3-Role Partition for Clean `assert_no_leakage` Diagnostics | Partition `window_id` rows into $k$ stratified buckets $B_0, \dots, B_{k-1}$ using `StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)` on `valence_bin`. For each fold $f \in [0, k-1]$, assign `test = B_f`, `val = B_{(f+1) \bmod k}`, and `train = \bigcup_{j \notin \{f, (f+1)\bmod k\}} B_j$. | `P1-S04`'s `assert_no_leakage` enforces non-empty `train`, `val`, and `test` roles with `k >= 3`. Assigning a disjoint `val` bucket prevents a spurious `"role=val is empty"` error, guaranteeing `assert_no_leakage` fails **specifically** on `trial_leaks`, `subject_leaks`, and `stimulus_leaks` (producing a clean `LeakageError` reason for UI Page 3) while every `window_id` is still evaluated in `test` exactly once across the $k$ folds. |
| **DEC-03** | Explicit `scikit-learn` Core Dependency & Mypy Override | Add `"scikit-learn>=1.6,<2.0"` to `[project].dependencies` in `pyproject.toml` and add `"sklearn", "sklearn.*"` to `[[tool.mypy.overrides]]` (`ignore_missing_imports = true`). | Verified against `.venv`: `scikit-learn 1.10.0` is currently only a transitive dependency of `mlflow` and does not ship `py.typed`. Declaring it explicitly prevents breakages if `mlflow` changes transitive deps and satisfies `mypy --strict` without `# type: ignore` comments (which `test_boundaries.py` forbids). |
| **DEC-04** | Non-Deprecated `LogisticRegression` Parameters | Construct `LogisticRegression(max_iter=audit_cfg.probe_max_iter, class_weight="balanced", random_state=audit_cfg.seed)` without passing `C=...`. | Verified against installed `scikit-learn 1.10.0`: `C` is marked `'deprecated'` in `LogisticRegression.__init__` in favor of `alpha=1.0`. Omitting `C` uses the default L2 regularization cleanly with zero deprecation warnings. |
| **DEC-05** | Realistic Subject-Specific & Per-Trial Autocorrelation in `deap_synthetic.py` | In `src/samav/data/adapters/deap_synthetic.py`, apply (1) a deterministic subject-specific EEG channel valence modulation on channel `c = (subj_num - 1) % 32` with alternating subject polarity `sign_s = +1 if (subj_num - 1) % 2 == 0 else -1` (multiplying channel `c` by `1.0 + 0.35 * sign_s * (1 if v >= 5.0 else -1)`), (2) a mild per-trial EEG channel gain `rng.uniform(0.85, 1.15, size=(32, 1))`, and (3) a multiplicative per-trial EDA phasic scale `rng.uniform(0.8, 1.25)` (no shift-invariant additive tonic offset). | Current `deap_synthetic.py` has identical noise variance across trials and zero valence-correlated variance structure. Purely random per-trial gains exceed a 68-feature linear classifier's capacity at `--subjects 32` (1,280 trials), whereas subject-specific alternating-polarity channel modulation models realistic inter-subject EEG topographic heterogeneity: Track A (same subjects in train/test) achieves high accuracy across all subject counts (`4..32`), while Track B (unseen test subjects) stays near chance, reliably reproducing `delta_accuracy_valence > 0.05` while preserving physiological ranges, non-flatline invariants, and all `P1-S03`/`P1-S04` tests. |
| **DEC-06** | Isolated Synthetic Audit Root & `.gitignore` Guard | Persist real audit reports to `data/audits/<dataset>/track_ab_report.json` and synthetic audit reports to `data/synthetic/audits/<dataset>/track_ab_report.json`. Add `data/audits/` to `.gitignore` and `tests/test_repo_hygiene.py`. | Prevents synthetic CI/dev runs from overwriting real DEAP audit reports (matching `P1-S03` and `P1-S04` synthetic isolation) and keeps generated JSON reports gitignored while logged to MLflow. |
| **DEC-07** | Custom Exception `AuditError` & Public Verifier Reuse | Add `AuditError(SamavError)` to `src/samav/errors.py`. Reuse `samav.splits.verifier.assert_no_leakage`, `compute_file_sha256`, `compute_split_sha256`, and `load_manifest_for_splits` (public APIs only — no private `_` imports across packages). | Keeps `errors.py` a pure leaf module, lets CLI catch `SamavError` uniformly, and avoids duplicating Parquet/manifest validation or leakage-checking logic. |
| **DEC-08** | Dataset-Agnostic Feature Count & CLI Argument | `probe.py` infers channel count $C$ directly from `signals/*.npz` (`shape == (n_trials, C, n_samples)`) and emits $2C$ features (68 for DEAP). CLI uses validated positional `<dataset>` (`samav audit leakage <dataset>` / `samav audit verify <dataset>`). | Satisfies DEAP (`deap`, 34 channels $\to$ 68 features) and unblocks `P1-S14` (`mahnob`) automatically without code changes. |
| **DEC-09** | MLflow Experiment Override via `TrackedRunRequest.tracking` | Log Track A vs. Track B audits via `samav.tracking.mlflow_client.mlflow_run` passing `tracking=config.tracking.model_copy(update={"experiment_name": audit_cfg.mlflow_experiment_name})` (default `samav-leakage-audit`). | Honors FR-4 / Section 4 (`samav-leakage-audit` experiment) without mutating global `configs/tracking/mlflow.yaml` (`samav-phase1`) and keeps all MLflow SDK usage strictly isolated inside `samav.tracking._mlflow_adapter`. |
| **DEC-10** | Zero Business Logic in UI Page 3 | All report validation, root resolution, and audit execution live in `src/samav/audit/pipeline.py`; `03_leakage_audit.py` only calls pipeline/verifier functions and renders native Streamlit + Plotly components. | Keeps business logic unit-testable without Streamlit, honors FR-5, and keeps `src/samav/audit/` strictly free of `streamlit`/`plotly` imports. |

---

## 2. Verified External Contracts & Provenance

Verified on **`2026-12-16`** against the local `.venv` toolchain and `pyproject.toml`:

| Dependency / Contract | Verified Version (2026-12-16) | Target Constraint | Verified Contract & Provenance Notes |
| :--- | :--- | :--- | :--- |
| **`numpy`** | Installed `2.5.5` (`py.typed = True`) | `>=2.1,<3.0` | `np.load(..., allow_pickle=False)`, `np.var(..., axis=-1)`, `np.diff(..., axis=-1)`, `np.log`, `np.isfinite`. |
| **`scikit-learn`** | Installed `1.10.0` (`py.typed = False`) | `>=1.6,<2.0` (add to `pyproject.toml`) | Verified signatures: `StratifiedKFold(n_splits=5, *, shuffle=False, random_state=None)`, `StandardScaler()`, `LogisticRegression(*, alpha=1.0, class_weight=None, random_state=None, max_iter=100, ...)`, `accuracy_score`, `f1_score(..., average="macro", zero_division=0)`, `roc_auc_score(y_true, y_score)`. Add `sklearn` / `sklearn.*` to `[[tool.mypy.overrides]]`. |
| **`pyarrow`** | Installed `26.0.1` (`py.typed = False`) | `>=18.0,<27.0` | `pa.Table`, `pq.read_table`, `SPLIT_ARROW_SCHEMA` (`protocol`, `fold_id`, `window_id`, `role`). Already in `[[tool.mypy.overrides]]`. |
| **`pydantic`** | Installed `2.14.4` | `>=2.14,<3.0` | Strict v2 `BaseModel` with `ConfigDict(strict=True, extra="forbid", frozen=True)`. |
| **`hydra-core`** | Installed `1.3.8` | `>=1.3.8,<1.4` | Composes `configs/audit/leakage.yaml` via `configs/config.yaml` defaults list. |
| **`typer` & `rich`** | Installed `0.29.3` / `15.0.0` | `>=0.15,<1.0` / `>=14.0,<16.0` | `samav audit leakage` / `verify` subcommands, `rich.table.Table`, `typer.testing.CliRunner`. |
| **`streamlit` & `plotly`** | Installed `1.68.0` / `7.2.0` (`ui` group) | `>=1.40,<2.0` / `>=5.24,<8.0` | Multi-page `pages/03_leakage_audit.py`, `st.metric`, `st.error`/`st.success` with `title=`, `st.plotly_chart(..., width="stretch", alt=...)`, `go.Bar`, `streamlit.testing.v1.AppTest`. |
| **Canonical `signals/*.npz` (`P1-S03`)** | Live `src/samav/data/pipeline.py` | Schema v1.0 | Saved via `np.savez_compressed` with key `"signals"` of shape `(n_trials, n_channels, n_samples)` (`float32`), plus `channel_names`, `channel_modalities`, `sample_rate_hz`, `baseline_end_sample`. |
| **`manifest.parquet` (`P1-S03`)** | Live `src/samav/data/schemas.py` | Schema v1.0 | Non-audit columns used by probe: `window_id`, `subject_id`, `stimulus_id`, `trial_idx`, `signal_path`, `start_sample`, `end_sample`, `valence_bin`, `arousal_bin`, `quadrant`. |
| **`bi_disjoint.parquet` (`P1-S04`)** | Live `src/samav/splits/schemas.py` | Schema v1.0 | Columns `("protocol", "fold_id", "window_id", "role")` with `protocol == "bi_disjoint"`, contiguous `fold_id` `0..k-1` (`k >= 3`), roles in `{"train", "val", "test", "excluded"}`. |

> **Build-Time Verification Notes:**
> 1. **Synthetic Inflation Margin Verification:** During build, run `samav data run deap --synthetic --subjects N --skip-cloud`, `samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc`, and `samav audit leakage deap --synthetic --skip-cloud` at **both** `N = 4` (CI fast path) and `N = 32` (CLI default), and confirm `delta_accuracy_valence > 0.05` (target margin $\ge 0.20$ for CI robustness) at both scales and end-to-end runtime $< 10\text{ s}$ on CPU for `N = 4`.
> 2. **Existing Suite Regression Check:** Confirm the per-trial gain addition in `deap_synthetic.py` causes zero regressions across `tests/test_deap_canonical.py`, `tests/test_deap_ingest.py`, `tests/test_splits_generator.py`, `tests/test_leakage_gate.py`, and `tests/test_ui_*.py`.

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

```text
samav/
├── pyproject.toml                             # Adds `scikit-learn>=1.6,<2.0` dependency & `sklearn.*` mypy override
├── uv.lock                                    # Updated via `uv lock` so `uv sync --frozen` in CI succeeds
├── .gitignore                                 # Adds `data/audits/`
├── .github/workflows/ci.yml                   # Adds synthetic `samav audit leakage` + `samav audit verify` smoke check
├── configs/
│   ├── config.yaml                            # Adds `- audit: leakage` to defaults
│   └── audit/
│       └── leakage.yaml                       # Single source of truth for probe seed, folds, thresholds, bounds
├── src/samav/
│   ├── errors.py                              # Adds `AuditError(SamavError)`
│   ├── config/
│   │   └── schema.py                          # Adds `AuditConfig` and `SamavConfig.audit: AuditConfig | None = None`
│   ├── data/
│   │   └── adapters/
│   │       └── deap_synthetic.py              # Adds subject-specific EEG valence modulation, per-trial gain & EDA phasic scale
│   ├── audit/
│   │   ├── __init__.py                        # Public exports (`TrackMetrics`, `TargetTrackComparison`, `TrackABReport`, `AuditVerificationResult`, `run_track_ab_audit_pipeline`, `verify_track_ab_report`) — NEVER exports `leaky_split`
│   │   ├── schemas.py                         # Strict Pydantic v2 models (`TrackMetrics`, `TargetTrackComparison`, `TrackABReport`, `AuditVerificationResult`)
│   │   ├── leaky_split.py                     # Quarantined in-memory Track A splitter (NEVER writes files, NEVER imported outside `samav.audit`)
│   │   ├── probe.py                           # Pure-NumPy 2C feature extractor & fold-local StandardScaler + LogisticRegression evaluator
│   │   └── pipeline.py                        # Orchestrator: lock -> Track A & B -> assert_no_leakage -> probe -> atomic JSON -> MLflow; read-only verifier
│   ├── cli/
│   │   └── main.py                            # Extends `samav` CLI with `samav audit leakage` and `samav audit verify`
│   └── ui/
│       ├── app.py                             # Updates welcome info to mention Page 3 (Leakage Audit)
│       └── pages/
│           └── 03_leakage_audit.py            # Page 3: Gate Verdict banners, Inflation KPI cards, Plotly Track A vs. Track B charts
└── tests/
    ├── test_boundaries.py                     # Adds hard quarantine + layer isolation AST & subprocess assertions for `src/samav/audit/`
    ├── test_repo_hygiene.py                   # Adds `data/audits/` gitignore assertions
    ├── test_track_ab_audit.py                 # Offline end-to-end Track A/B gate, inflation gap, quarantine, tamper, CLI, and MLflow mock tests
    └── test_ui_leakage_audit.py               # Offline `AppTest` tests for `03_leakage_audit.py`
```

### 3.2 Layer & Import Isolation Rules (`tests/test_boundaries.py`)

- **Hard Quarantine Rule (`leaky_split.py`):**
  - Across ALL Python files in `src/` and `scripts/`, `samav.audit.leaky_split` may ONLY be imported by `src/samav/audit/pipeline.py` (never exported in `src/samav/audit/__init__.py`, never imported by `src/samav/splits/`, `src/samav/data/`, `src/samav/cli/`, or `src/samav/ui/`).
  - Across ALL files in `src/samav/splits/`, `samav.audit` is strictly forbidden.
- **Audit Package Isolation (`src/samav/audit/*.py`):**
  - `src/samav/audit/schemas.py`: allowed imports are stdlib, `pydantic`, and `samav.config.schema` only (zero `numpy`, `pyarrow`, `sklearn`, `hydra`, `mlflow`, `streamlit`, `plotly`, `typer`).
  - `src/samav/audit/leaky_split.py`, `probe.py`, `pipeline.py`: forbidden imports are `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow` (must use `samav.tracking.mlflow_client`), `streamlit`, `plotly`, `typer`, `pandas`, `scripts`, `tests`.
  - Add `src/samav/audit/` to the `non_ui_file` check forbidding `streamlit` and `plotly`.
- **Subprocess Runtime Isolation Probe:**
  - Add `audit_schemas_probe` to `test_runtime_import_isolation_subprocesses()` asserting importing `samav.audit.schemas` never loads `hydra`, `boto3`, `mlflow`, `streamlit`, `plotly`, `pandas`, or `sklearn`.

---

## 4. Configuration & Explicit Data Contracts

### 4.1 Hydra Config (`configs/audit/leakage.yaml`)

```yaml
seed: ${seed}
track_a_folds: 5
probe_max_iter: 500
probe_log_var_epsilon: 1.0e-8
min_inflation_delta_acc: 0.05
audits_subdir: audits
synthetic_audits_subdir: synthetic/audits
mlflow_experiment_name: samav-leakage-audit
max_report_json_bytes: 1048576
max_npz_bytes: 268435456
max_windows: 500000
ui_cache_entries: 32
lock_timeout_seconds: 10
stale_lock_ttl_seconds: 3600
```

### 4.2 Strict Pydantic Config (`AuditConfig` in `src/samav/config/schema.py`)

```python
class AuditConfig(BaseModel):
    """Track A vs. Track B leakage audit probe, threshold, and security bounds configuration."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )

    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    track_a_folds: int = Field(ge=3, le=64)
    probe_max_iter: int = Field(ge=50, le=5000)
    probe_log_var_epsilon: float = Field(gt=0.0, le=1.0)
    min_inflation_delta_acc: float = Field(gt=0.0, lt=1.0)
    audits_subdir: str
    synthetic_audits_subdir: str
    mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    max_report_json_bytes: int = Field(ge=1024)
    max_npz_bytes: int = Field(ge=1024)
    max_windows: int = Field(ge=1)
    ui_cache_entries: int = Field(ge=1, le=256)
    lock_timeout_seconds: int = Field(ge=1)
    stale_lock_ttl_seconds: int = Field(ge=1)
```

Invariants enforced in `@model_validator(mode="after")`:
- `stale_lock_ttl_seconds >= lock_timeout_seconds`.
- Both `audits_subdir` and `synthetic_audits_subdir` pass `_validate_safe_rel_posix_path(...)` and their normalized forms must differ.

### 4.3 Persisted Report Schema (`src/samav/audit/schemas.py` -> `track_ab_report.json`)

```python
class TrackMetrics(BaseModel):
    """Pooled out-of-fold classification metrics for one track and one binary target."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    accuracy: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    auroc: float = Field(ge=0.0, le=1.0)
    n_test_windows: int = Field(ge=1)


class TargetTrackComparison(BaseModel):
    """Side-by-side Track A (leaky) vs. Track B (bi-disjoint) metrics for a single target."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    track_a: TrackMetrics
    track_b: TrackMetrics


class TrackABReport(BaseModel):
    """Persisted JSON contract for data/audits/<dataset>/track_ab_report.json."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    is_synthetic: bool
    generated_at_utc: str = Field(min_length=1)
    git_sha: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    seed: int = Field(ge=MIN_SEED, le=MAX_SEED)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bi_disjoint_split_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    track_a_num_folds: int = Field(ge=3)
    track_b_num_folds: int = Field(ge=0)
    n_features: int = Field(ge=2)
    track_a_gate_caught_leak: bool
    track_a_gate_reason: str | None = None
    track_b_gate_passed: bool
    track_b_gate_reason: str | None = None
    valence: TargetTrackComparison
    arousal: TargetTrackComparison
    delta_accuracy_valence: float
    delta_auroc_valence: float
    delta_accuracy_arousal: float
    delta_auroc_arousal: float
    min_inflation_delta_acc: float = Field(gt=0.0, lt=1.0)
    leakage_inflation_detected: bool
    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


class AuditVerificationResult(BaseModel):
    """Read-only verification result returned by verify_track_ab_report."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    report_path: Path
    bi_disjoint_path: Path
    passed: bool
    report: TrackABReport | None = None
    live_bi_disjoint_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
```

Self-consistency invariants enforced in `TrackABReport`'s `@model_validator(mode="after")` (catches tampered JSON during `samav audit verify`):
- All metric and delta floats are finite (`math.isfinite`).
- `abs(delta_accuracy_valence - (valence.track_a.accuracy - valence.track_b.accuracy)) <= 1e-9` (and identically for `delta_auroc_valence`, `delta_accuracy_arousal`, `delta_auroc_arousal`).
- `leakage_inflation_detected == (delta_accuracy_valence > min_inflation_delta_acc or delta_accuracy_arousal > min_inflation_delta_acc)`.
- `passed == (track_a_gate_caught_leak and track_b_gate_passed and leakage_inflation_detected and not errors)`.

---

## 5. Core Algorithms & Component Specifications

### 5.1 Quarantined Track A Splitter (`src/samav/audit/leaky_split.py`)

```python
def generate_leaky_track_a_split(
    manifest_table: pa.Table,
    *,
    num_folds: int = 5,
    seed: int = 42,
) -> pa.Table: ...
```

- **Preconditions:** Validates `num_folds >= 3`, `window_id` and `valence_bin` columns exist with zero nulls, no duplicate `window_id`s, and each binary class in `valence_bin` has count $\ge \text{num\_folds}$ (otherwise raises `AuditError`).
- **Algorithm:**
  1. Sort rows deterministically by `window_id` ascending so input row order never perturbs fold assignment.
  2. Run `StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed).split(window_ids, valence_bins)` to collect $k$ disjoint test-index buckets $B_0, \dots, B_{k-1}$.
  3. For each `fold_id` in `0..k-1`:
     - `test` = $B_{\text{fold\_id}}$
     - `val` = $B_{(\text{fold\_id} + 1) \bmod k}$
     - `train` = all remaining indices
  4. Return a `pyarrow.Table` conforming to `SPLIT_ARROW_SCHEMA` (`protocol="bi_disjoint"`, `fold_id`, `window_id`, `role`).
- **Hard Quarantine:** Purely in-memory; never touches the filesystem.

### 5.2 Fast CPU Probe (`src/samav/audit/probe.py`)

Public constants & signatures:

```python
PROBE_MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "window_id",
    "subject_id",
    "stimulus_id",
    "trial_idx",
    "signal_path",
    "start_sample",
    "end_sample",
    "valence_bin",
    "arousal_bin",
    "quadrant",
)

@dataclass(frozen=True, slots=True)
class ProbeDataset:
    window_ids: NDArray[np.int64]
    window_id_to_index: dict[int, int]
    features: NDArray[np.float64]       # shape (N_windows, 2 * C)
    valence_bin: NDArray[np.int64]      # shape (N_windows,)
    arousal_bin: NDArray[np.int64]      # shape (N_windows,)
    n_features: int

def extract_probe_dataset(
    processed_dir: Path,
    manifest_table: pa.Table,
    audit_cfg: AuditConfig,
) -> ProbeDataset: ...

def evaluate_track_probe(
    dataset: ProbeDataset,
    split_table: pa.Table,
    *,
    target: Literal["valence_bin", "arousal_bin"],
    audit_cfg: AuditConfig,
) -> TrackMetrics: ...
```

- **Feature Extraction (`extract_probe_dataset`):**
  1. Enforce `manifest_table.num_rows <= audit_cfg.max_windows` and `> 0`.
  2. Group manifest rows by `signal_path` (sorted for deterministic I/O order) so each `signals/<subject_id>.npz` is opened **once**.
  3. For each `signal_path`:
     - Validate relative path matches `^signals/[A-Za-z0-9._-]+\.npz$` (no `..`, no absolute path, no backslash).
     - Resolve under `processed_dir`, reject symlinks on `processed_dir`, `processed_dir / "signals"`, and the `.npz` file, and confirm `resolved.is_relative_to(processed_dir.resolve())`.
     - Enforce `file_bytes <= audit_cfg.max_npz_bytes`.
     - Open via `with np.load(npz_path, allow_pickle=False) as archive:`: validate `"signals"` exists, is 3D `(n_trials, n_channels, n_samples)`, and `n_channels` matches across all subjects.
     - For each window belonging to that subject: validate `0 <= trial_idx < n_trials` and `0 <= start_sample < end_sample <= n_samples` with `end_sample - start_sample >= 2`. Slice `seg = signals[trial_idx, :, start_sample:end_sample].astype(np.float64, copy=False)` and compute:
       - `log_var = np.log(np.var(seg, axis=-1) + audit_cfg.probe_log_var_epsilon)`
       - `mean_abs_diff = np.mean(np.abs(np.diff(seg, axis=-1)), axis=-1)`
       - Write `np.concatenate([log_var, mean_abs_diff])` into preallocated `features[row_idx]`.
  4. Assert `np.all(np.isfinite(features))`; raise `AuditError` if any NaN/Inf occurs.
- **Fold-Local Evaluation (`evaluate_track_probe`):**
  1. Validate `split_table` contains required columns (`fold_id`, `window_id`, `role`), parse into per-fold sorted `train` and `test` `window_id` lists (ignoring `val` and `excluded`), and verify at least one fold exists and every `window_id` in `train`/`test` exists in `dataset.window_id_to_index` (raising `AuditError`, never `KeyError`).
  2. For each `fold_id` in `sorted(folds)`:
     - Require non-empty `train` and `test` and at least 2 classes in `y_train` (otherwise raise `AuditError`).
     - Fit `StandardScaler()` strictly on `X_train`; transform `X_train` and `X_test`.
     - Fit `LogisticRegression(max_iter=audit_cfg.probe_max_iter, class_weight="balanced", random_state=audit_cfg.seed)` on `(X_train_s, y_train)`.
     - Compute `y_pred = clf.predict(X_test_s)` and positive-class probability `y_prob = clf.predict_proba(X_test_s)[:, pos_idx]` where `pos_idx` is located via `list(clf.classes_).index(1)`.
     - Append `(y_test, y_pred, y_prob)` to pooled arrays.
  3. Require both classes present in pooled `y_true` before calling `roc_auc_score` (raise `AuditError` if single-class).
  4. Return `TrackMetrics(accuracy=..., macro_f1=..., auroc=..., n_test_windows=len(pooled_y_true))`.

### 5.3 Orchestrator & Verifier (`src/samav/audit/pipeline.py`)

```python
class AuditPipelineRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    config: SamavConfig
    dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
    data_dir: Path | None = None
    processed_dir: Path | None = None
    splits_dir: Path | None = None
    audits_dir: Path | None = None
    synthetic: bool = False
    skip_cloud: bool = False
    dry_run: bool = False

class AuditPipelineResult(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    processed_dir: Path
    splits_dir: Path
    audits_dir: Path
    report_path: Path
    report: TrackABReport | None = None
    dry_run: bool = False
    mlflow_run_id: str | None = None


def verify_track_ab_report(
    *,
    config: SamavConfig,
    dataset: str,
    data_dir: Path | None = None,
    splits_dir: Path | None = None,
    audits_dir: Path | None = None,
    synthetic: bool = False,
) -> AuditVerificationResult: ...
```

- **Root Resolution (`resolve_audit_roots`):**
  - `processed_dir` and `splits_dir` reuse `resolve_split_roots(...)` from `samav.splits.pipeline`.
  - `audits_dir`: explicit override, else `base_data_dir / (audit_cfg.synthetic_audits_subdir if synthetic else audit_cfg.audits_subdir) / dataset`.
- **Execution Flow (`run_track_ab_audit_pipeline`):**
  1. Reject symlinks on `processed_dir`, `splits_dir`, `audits_dir`, and `bi_disjoint.parquet`.
  2. Acquire `pipeline_lock(audits_dir.parent / f".{dataset}.audit.lock", ..., error_cls=AuditError)`.
  3. Load non-audit manifest columns via `load_manifest_for_splits(processed_dir, columns=PROBE_MANIFEST_COLUMNS, max_manifest_bytes=...)`.
  4. Validate `bi_disjoint.parquet` exists, is not a symlink, and is within `splits_cfg.max_split_parquet_bytes`; read via `pq.read_table`. Perform structural validation on `track_b_table`: require all `SPLIT_COLUMNS` (`protocol`, `fold_id`, `window_id`, `role`), zero nulls in required columns, non-empty rows, every `window_id` present in `manifest_table`, and at least one fold with non-empty `train` and `test` roles — fail fast with `AuditError` if structurally invalid. Compute `track_b_num_folds = len(set(track_b_table.column("fold_id").to_pylist()))` from the validated table so it is always defined even if the leakage gate fails.
  5. If `request.dry_run`: return `AuditPipelineResult(processed_dir=..., splits_dir=..., audits_dir=..., report_path=audits_dir / "track_ab_report.json", report=None, dry_run=True, mlflow_run_id=None)` without running the probe or writing files.
  6. Generate Track A in memory via `generate_leaky_track_a_split(manifest_table, num_folds=audit_cfg.track_a_folds, seed=audit_cfg.seed)`.
  7. **Gate Verdict Check:**
     - Run `assert_no_leakage(manifest_table, track_a_table, "bi_disjoint", require_both_classes=False)` so class-balance errors on `arousal_bin` (Track A stratifies on `valence_bin`) cannot cause false positives. Expect `LeakageError` whose message explicitly reports leakage (`"trial integrity violated"`, `"leak"`, or `"duplicate window_id"`): set `track_a_gate_caught_leak = True` and `track_a_gate_reason = str(exc)`. If `LeakageError` is raised for a non-leak structural error, raise `AuditError`. If no error is raised, set `track_a_gate_caught_leak = False` and append an error.
     - Run `assert_no_leakage(manifest_table, track_b_table, "bi_disjoint", require_both_classes=splits_cfg.require_both_classes)`. On success, set `track_b_gate_passed = True`, capture `bi_disjoint_split_sha256 = summary.split_sha256` and `track_b_num_folds = summary.num_folds`. On `LeakageError` (structurally valid split failing leakage or class-balance checks), set `track_b_gate_passed = False`, `track_b_gate_reason = str(exc)`, compute `bi_disjoint_split_sha256 = compute_split_sha256(track_b_table)` (safe because Step 4 validated `SPLIT_COLUMNS`), and retain `track_b_num_folds` from Step 4.
  8. Extract probe features once via `extract_probe_dataset(processed_dir, manifest_table, audit_cfg)`.
  9. Run `evaluate_track_probe` for `(Track A, valence_bin)`, `(Track B, valence_bin)`, `(Track A, arousal_bin)`, `(Track B, arousal_bin)`.
  10. Compute deltas, `leakage_inflation_detected`, and `passed`. Build `TrackABReport`.
  11. Atomically write `audits_dir / "track_ab_report.json"` (temp file + `os.replace`, enforcing `max_report_json_bytes`).
  12. If `not request.skip_cloud and not request.synthetic and request.config.tracking is not None`: log via `mlflow_run` with:
      - `tracking`: `request.config.tracking.model_copy(update={"experiment_name": audit_cfg.mlflow_experiment_name})` (default `"samav-leakage-audit"`)
      - `run_name`: `f"audit-track-ab-{request.dataset}"`
      - `tags`: `{"story_id": "P1-S05", "dataset": request.dataset, "bi_disjoint_split_sha256": report.bi_disjoint_split_sha256, "manifest_sha256": report.manifest_sha256, "passed": str(report.passed).lower()}`
      - `metrics` (exact 16 keys):
        - `track_a_valence_accuracy`, `track_a_valence_macro_f1`, `track_a_valence_auroc`
        - `track_b_valence_accuracy`, `track_b_valence_macro_f1`, `track_b_valence_auroc`
        - `track_a_arousal_accuracy`, `track_a_arousal_macro_f1`, `track_a_arousal_auroc`
        - `track_b_arousal_accuracy`, `track_b_arousal_macro_f1`, `track_b_arousal_auroc`
        - `delta_accuracy_valence`, `delta_auroc_valence`, `delta_accuracy_arousal`, `delta_auroc_arousal`
      - artifact: `log_artifact(report_path, artifact_path="audit")`.
- **Read-Only Verifier (`verify_track_ab_report`):**
  - Resolves `splits_dir` and `audits_dir` via `resolve_audit_roots(...)`; returns `AuditVerificationResult` (never raises unhandled `ValidationError` on corrupt JSON).
  - Checks `audits_dir` and `report_path` are not symlinks, `report_path` exists, and `<= audit_cfg.max_report_json_bytes` (records explicit error otherwise).
  - Parses `report_path` via `TrackABReport.model_validate_json(...)` (enforces schema, delta consistency, and `leakage_inflation_detected` math); on `ValidationError` or decode failure, records explicit error and returns `AuditVerificationResult(..., passed=False, report=None, errors=...)`.
  - Evaluates `bi_disjoint_path = splits_dir / "bi_disjoint.parquet"`:
    - If `splits_dir.is_symlink()` or `bi_disjoint_path.is_symlink()`: records explicit symlink error (never silently skips).
    - Else if `bi_disjoint_path.is_file()`: enforces `file_bytes <= splits_cfg.max_split_parquet_bytes` (records explicit oversized error if exceeded, never silently skips), reads via `pq.read_table`, validates `SPLIT_COLUMNS`, computes `live_bi_disjoint_sha256 = compute_split_sha256(table)`, and records error if `live_bi_disjoint_sha256 != report.bi_disjoint_split_sha256`.
    - Else (missing `bi_disjoint.parquet`): records a warning (report verified standalone without live split file).
  - Checks `report.track_a_gate_caught_leak`, `report.track_b_gate_passed`, `report.leakage_inflation_detected`, `report.passed`, and `not report.errors` (appending failures to `errors`).
  - Returns `AuditVerificationResult(..., passed=(report is not None and not errors), errors=tuple(errors), warnings=tuple(warnings))`.

---

## 6. CLI & SAMAV Workbench UI Design

### 6.1 Unified CLI (`src/samav/cli/main.py`)

Add `audit_app = typer.Typer(help="Track A vs. Track B leakage verification commands.")` mounted at `samav audit`:
1. `uv run samav audit leakage <dataset>`:
   - Options: `--synthetic`, `--data-dir`, `--processed-dir`, `--splits-dir`, `--audits-dir`, `--config-dir`, `-o/--override`, `--skip-cloud`, `--dry-run`.
   - When `result.dry_run` is `True` (`result.report is None`): prints a concise Rich dry-run summary showing validated `processed_dir`, `splits_dir`, target `report_path`, and `DRY RUN — no probe executed, no files written`, then exits `0`.
   - Otherwise renders a **Rich** comparison table with columns: `Target`, `Metric`, `Track A (Leaky)`, `Track B (Bi-Disjoint)`, `Delta (A - B)`, plus Gate Verdict summary (`Track A Gate: CAUGHT LEAK`, `Track B Gate: PASS`, `Inflation Detected: YES/NO`) and MLflow Run ID if logged; exits `0` if `result.report.passed`, `1` otherwise.
2. `uv run samav audit verify <dataset>`:
   - Options: `--synthetic`, `--data-dir`, `--splits-dir`, `--audits-dir`, `--config-dir`, `--format text|json`.
   - Calls `verify_track_ab_report(...)` returning `AuditVerificationResult`; prints `result.model_dump_json(indent=2)` (`--format json`) or Rich verification table (`--format text`); exits `0` if `result.passed`, `1` otherwise.

### 6.2 SAMAV Workbench Page 3 (`src/samav/ui/pages/03_leakage_audit.py`)

- **UI State Lifecycle:**
  - Initialize `audit_last_error`, `audit_last_banner`, `audit_last_context` via `st.session_state.setdefault(...)` before reading.
  - Sidebar controls: `Dataset` (`st.selectbox`, key `audit_dataset`), `Scope` (`st.radio(("Synthetic", "Real"))`, key `audit_scope`), `Skip Cloud (MLflow)` (`st.checkbox`, value `True` when `is_synthetic` else `False`, `disabled=is_synthetic`, `help="Synthetic runs never log to MLflow."`, key `audit_skip_cloud`), and 1-click primary button `Run Track A vs. Track B Audit` (`icon=":material/security:"`, `width="stretch"`, key `audit_run_btn`).
  - On `(selected_dataset, scope)` context change: clear `audit_last_error`, `audit_last_banner`, and pop `audit_skip_cloud` so defaults reset cleanly.
  - Process button click *before* rendering dependent report/charts; clear `st.cache_data` on completion so fresh report loads immediately.
- **Caching:** `@st.cache_data(max_entries=audit_cfg.ui_cache_entries, ttl=30, show_spinner=False)` keyed by `(report_path_str, splits_dir_str, report_stat_token, split_stat_token)` so external CLI reruns invalidate UI cache automatically.
- **Main Layout:**
  1. **Gate Verdict Banner (`st.columns(2)` with `st.container(border=True)`):**
     - Left card (Track A): `st.error(track_a_reason, title="Track A (Leaky Segment Split) — BLOCKED")` when `track_a_gate_caught_leak` is `True` (or warning/error if gate failed to catch leak).
     - Right card (Track B): `st.success("0 window, trial, subject, or stimulus leaks verified.", title="Track B (Bi-Disjoint Split) — PASS")` with `bi_disjoint_split_sha256` code block.
  2. **Inflation Gap KPI Cards (`st.columns(4)`):**
     - `Valence Δ Accuracy` (`f"{report.delta_accuracy_valence:+.1%}"`, `delta="Artificial Inflation"` / `"Within Threshold"`), `Valence Δ AUROC`, `Arousal Δ Accuracy`, `Arousal Δ AUROC`, each with `border=True`.
  3. **Side-by-Side Comparison Charts (`st.columns(2)` with Plotly `go.Bar`):**
     - Grouped bar chart for **Valence** (Accuracy, Macro-F1, AUROC: Track A in `#dc2626` vs. Track B in `#16a34a`, `yaxis range [0, 1]`), rendered with `st.plotly_chart(fig, width="stretch", alt=...)`.
     - Grouped bar chart for **Arousal** (same layout, `width="stretch"`, descriptive `alt=`).

---

## 7. Security, Concurrency & Operational Bounds

- **Zero-Manual-Lookup:** No new cloud resources, buckets, or `.env` keys are introduced. MLflow logging reuses `P1-S02`'s `TrackingConfig` and `scripts/control_plane.py`; `--skip-cloud` degrades cleanly offline with zero credentials.
- **Symlink & Traversal Guards:** Reject symlinks on `processed_dir`, `splits_dir`, `audits_dir`, `manifest.parquet`, `bi_disjoint.parquet`, `signals/`, individual `.npz` files, and `track_ab_report.json`. Enforce `signal_path` regex and `is_relative_to(processed_dir.resolve())`.
- **Safe Deserialization:** Always load `.npz` archives with `np.load(..., allow_pickle=False)`.
- **Bounded Resources:** Enforce `max_windows`, `max_npz_bytes`, `max_manifest_bytes`, `max_split_parquet_bytes`, and `max_report_json_bytes` from config before reading or writing.
- **Concurrency & Atomicity:** Acquire `pipeline_lock` before running; write `track_ab_report.json` via sibling temp file + `os.replace`.
- **No Untrusted HTML Injection:** UI Page 3 uses only native Streamlit widgets and Plotly traces (zero `unsafe_allow_html=True`).

---

## 8. Testability & Verification Plan

### 8.1 Offline Test Suites

1. **`tests/test_track_ab_audit.py`:**
   - End-to-end offline synthetic pipeline: 4-subject synthetic DEAP (`P1-S03`) $\to$ 4-fold splits (`P1-S04`) $\to$ `samav audit leakage deap --synthetic --skip-cloud` $\to$ `samav audit verify deap --synthetic`.
   - Asserts exit code `0`, `track_a_gate_caught_leak is True`, `track_b_gate_passed is True`, `leakage_inflation_detected is True`, and `delta_accuracy_valence > 0.05`.
   - Asserts **Hard Quarantine**: zero Track A files written under `splits_dir`.
   - Asserts determinism: two runs with identical inputs produce identical metrics and deltas (injecting `clock` for deterministic timestamps).
   - Negative tests: tampered delta in `track_ab_report.json` rejected by Pydantic; tampered `bi_disjoint.parquet` fails `verify_track_ab_report`; symlink `.npz` or oversize JSON rejected; `audit_*` column mutation does not change probe features or metrics.
   - Mock `TrackingBackend` test: verifies `samav-leakage-audit` experiment name, `run_name="audit-track-ab-deap"`, required tags (`story_id="P1-S05"`, `dataset="deap"`, `bi_disjoint_split_sha256`, `manifest_sha256`, `passed`), all 16 enumerated metrics (`track_a_*`, `track_b_*`, `delta_*`), and `track_ab_report.json` upload under `artifact_path="audit"`.
2. **`tests/test_ui_leakage_audit.py`:**
   - Offline `streamlit.testing.v1.AppTest` verifying Page 3 renders red Track A verdict, green Track B verdict, 4 KPI metrics, 2 Plotly charts, 1-click button execution + cache invalidation, and stale banner/error clearing when switching `Synthetic` $\leftrightarrow$ `Real`.
3. **`tests/test_boundaries.py` & `tests/test_repo_hygiene.py`:**
   - AST quarantine assertions for `leaky_split.py` and `src/samav/splits/`, `audit` layer isolation, subprocess `audit_schemas_probe`, and `data/audits/` `.gitignore` sandbox verification.

### 8.2 CI & Quality-Gate Commands (Verbatim from `.github/workflows/ci.yml`)

```bash
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
```

Plus CI smoke step added to `.github/workflows/ci.yml`:

```bash
uv run samav audit leakage deap --synthetic --skip-cloud
uv run samav audit verify deap --synthetic
```
