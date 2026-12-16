---
title: "SAMAV Design Spec P1-S04: Leak-Free Split Engine & CI Leakage Gate"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S04"
version: "1.1"
status: "Design Updated"
date: 2026-12-16
---

# Design Specification — P1-S04: Leak-Free Split Engine & CI Leakage Gate

## 1. Overview & Design Goals

This document defines the detailed implementation design for **`P1-S04`** (`Leak-Free Split Engine & CI Leakage Gate`), building directly on `P1-S01` (Hydra + strict Pydantic v2 config, provenance, CI gates), `P1-S02` (DVC, protocol-isolated MLflow tracking), and `P1-S03` (canonical `manifest.parquet`, unified `samav` Typer CLI, SAMAV Workbench Streamlit UI).

`P1-S04` delivers:
1. A **dataset-agnostic, pure NumPy + PyArrow split engine** (`src/samav/splits/generator.py`) consuming any canonical `manifest.parquet` with `(window_id, subject_id, stimulus_id, trial_idx)` and emitting compact long-format Parquet split manifests (`loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`) with **zero signal/label duplication** and **zero access to `audit_*` columns**.
2. Three deterministic, LibEER-compatible leak-free protocols (**LOSO**, **LSO**, and **Bi-Disjoint** with diagonal and optional `full_grid` modes), each carving a strictly disjoint inner validation (`val`) split inside the training pool so downstream $V_K$ checkpoint selection (`P1-S11`) never peeks at `test`.
3. A hard automated leakage gate (`assert_no_leakage` in `src/samav/splits/verifier.py`) raising `LeakageError` on any window overlap, trial split, protocol subject/stimulus overlap, missing coverage, empty role, or missing binary class balance, plus canonical row-sorted **SHA-256** reproducibility digests recorded in `split_audit.json`.
4. An orchestrated pipeline (`src/samav/splits/pipeline.py`) with cross-platform locking, sibling staging-directory atomic swaps, isolated synthetic split roots, `dvc.yaml` integration, and optional `dev` MLflow logging through `samav.tracking.mlflow_client`.
5. Unified CLI commands (`samav splits generate <dataset>` and `samav splits verify <dataset>`), **SAMAV Workbench Page 2** (`src/samav/ui/pages/02_split_auditor.py`) with Subject × Stimulus Plotly heatmaps and class-balance charts, and offline CI positive + negative leakage-injection tests.

### 1.1 Architectural Decision Table

| ID | Area | Decision | Rationale & Cross-Story Impact |
| :--- | :--- | :--- | :--- |
| **DEC-01** | `SamavConfig` Backward Compatibility | Add `splits: SplitsConfig \| None = None` to `SamavConfig` in `src/samav/config/schema.py`, add `configs/splits/default.yaml`, and add `- splits: default` to `configs/config.yaml`. | Mirrors `P1-S02` (`tracking`) and `P1-S03` (`dataset`). Live `configs/config.yaml` always resolves a validated `SplitsConfig`, while all existing offline YAML fixtures remain 100% backward-compatible. Uses `${seed}` interpolation so root `seed` remains the single source of truth without adding new `.env.example` keys. |
| **DEC-02** | Pure NumPy Group Partitioning & PyArrow-Native I/O | Implement deterministic group partitioning with `np.random.SeedSequence(seed).spawn(2)` → `default_rng` + `permutation` + `array_split`, and read/write Parquet via explicit `pyarrow.Schema` (no direct `scikit-learn` or `pandas` imports in `src/samav/splits/`). Support duck-typed `pandas.DataFrame` inputs on `assert_no_leakage()` via `pa.Table.from_pandas(..., preserve_index=False)`. | `scikit-learn` is not a direct dependency in `pyproject.toml` and neither `scikit-learn` nor `pandas` ships `py.typed` stubs (`mypy --strict` verified). Pure NumPy + PyArrow avoids new dependencies/mypy overrides, guarantees cross-version determinism, ensures identical subject/stimulus partitions between LOSO/LSO and Bi-Disjoint, and matches `P1-S03` `DEC-07`. |
| **DEC-03** | Strict `k >= 3` and `k <= N` (No Silent Clamping) | `generator.py` enforces `3 <= k <= N_entities` strictly and raises `SplitGenerationError` on shortfalls (e.g., `k=5` on a 4-subject synthetic dataset). Expose explicit `--k-folds` CLI flag (`k_folds_override`, which uniformly overrides all enabled protocols for that run) and per-protocol Hydra overrides (`splits.loso_folds=32`, etc.); in UI Page 2, bound the widget default to `min(cfg.splits.k_folds, n_subjects)` with an explicit info notice when `n_subjects < cfg.splits.k_folds`. | Every fold requires at least 3 disjoint groups (`train`, `val`, `test`). Silently clamping `k` in the core engine would mask corrupted manifests on real datasets; explicit `--k-folds 4` cleanly supports the 4-subject synthetic CI fixture from `P1-S03`. |
| **DEC-04** | Canonical Content SHA-256 Digest & Reproducibility Signal | Compute `split_sha256` by sorting rows strictly by `(protocol, fold_id, window_id)` and streaming UTF-8 lines (`protocol,fold_id,window_id,role\n`) into `hashlib.sha256()` rather than hashing raw Parquet container bytes. Also record `manifest_sha256` (raw bytes of input `manifest.parquet`) in `split_audit.json`. | Parquet file bytes can vary across PyArrow/zstd versions or footer metadata; canonical content hashing guarantees 100% bit-identical `split_sha256` across OSes and repeated runs while `manifest_sha256` detects upstream manifest drift. Because `split_audit.json` contains volatile operational metadata (`generated_at_utc`, `git_sha`, `dvc_status`) inside the DVC-tracked directory `data/splits/<dataset>/`, **per-protocol `split_sha256` (not the DVC directory hash) is the authoritative reproducibility signal**. |
| **DEC-05** | Structural Audit-Column Isolation | `generator.py` reads/projects **only** `("window_id", "subject_id", "stimulus_id", "trial_idx")` from `manifest.parquet`; `verifier.py` reads/projects **only** `("window_id", "subject_id", "stimulus_id", "trial_idx", "valence_bin", "arousal_bin", "quadrant")`. Neither module ever reads any `audit_*` column. | Enforces FR-1 Audit-Only Isolation by construction (not just convention) and is proven by unit tests that mutate or drop `audit_*` columns and assert identical split hashes. |
| **DEC-06** | Shared Locking, Isolated Synthetic Roots & Whole-Dir Atomic Swap | Store real splits under `data/splits/<dataset>/` (gitignored, DVC-tracked) and synthetic splits under `data/synthetic/splits/<dataset>/` (gitignored, never DVC-tracked). Extract the cross-platform `O_CREAT \| O_EXCL` lock helper from `src/samav/data/pipeline.py` into a shared neutral module `src/samav/utils/locking.py` and refactor `data/pipeline.py` to use it. Place lockfile (`<splits_parent>/.<dataset>.splits.lock`) and staging dir (`<splits_parent>/.<dataset>.staging-<uuid>/`) as true siblings *outside* `splits_dir` (ensuring `splits_dir.parent.mkdir(parents=True, exist_ok=True)`), run `assert_no_leakage` on every protocol before atomically swapping the whole directory via sibling backup rename. | Prevents synthetic runs from polluting real `data/splits/deap/` or DVC `outs`, keeps lock/staging artifacts out of DVC-hashed output directories, eliminates mixed-generation or stale leftover `.parquet` files on crash or protocol removal, and avoids cross-module private imports or copy-pasted locking logic. |
| **DEC-07** | Dataset-Agnostic CLI Argument | Define `samav splits generate <dataset>` and `samav splits verify <dataset>` with a validated positional `dataset` argument (`SAFE_IDENTIFIER_PATTERN`), rather than hardcoding a `deap`-only subcommand. | Immediately satisfies `samav splits generate deap` / `samav splits verify deap` and unblocks `P1-S14` (`mahnob`) with zero CLI changes. |
| **DEC-08** | Custom Exceptions in `samav.errors` | Add `LeakageError(SamavError)` and `SplitGenerationError(SamavError)` to `src/samav/errors.py` and re-export `LeakageError` from `samav.splits.verifier` and `samav.splits`. | Preserves `errors.py` as a leaf module with zero internal/third-party imports, lets CLI catch `SamavError` uniformly, and gives callers/tests the exact `LeakageError` contract required by FR-3. |
| **DEC-09** | Zero Business Logic in UI Page 2 | Place heatmap matrix assembly (`build_fold_heatmap_data`) and fold class-balance aggregation (`compute_fold_class_balance`) as pure, typed functions in `src/samav/splits/verifier.py`; `02_split_auditor.py` only calls pipeline/verifier helpers and renders Plotly/Streamlit components. | Keeps business logic unit-testable without Streamlit, honors FR-5 ("zero business logic in UI code"), and keeps `src/samav/splits/` strictly free of `streamlit`/`plotly` imports. |
| **DEC-10** | Bi-Disjoint `excluded` Buffer Covers Both `test` and `val` Cross-Strips | Deliberately refine FR-2's `excluded` formula (`(s ∈ S_f) ⊕ (m ∈ M_f)`) so `excluded` captures **all** rows outside `test`, `val`, and `train`—including `val` cross-strips and the `(S_f, M_v)` / `(S_v, M_f)` corner cells. | Required to guarantee simultaneous pairwise subject and stimulus disjointness across all three active roles (`train`, `val`, `test`). Resulting per-fold proportions: `test` $\approx (1/K)^2$ (`~4%` at $K=5$), `val` $\approx (1/K)^2$ (`~4%`), `train` $\approx ((K-2)/K)^2$ (`~36%` at $K=5$, `~25%` at $K=4$), and `excluded` $\approx (4K-6)/K^2$ (`~56%` at $K=5$). |
| **DEC-11** | DVC `dev` S3 Push via Existing `P1-S02` Zero-Manual-Lookup Flow | Reuse `scripts/control_plane.py sync-dvc --env dev` + `uv run dvc repro splits` + `uv run dvc push -r dev` to push `data/splits/deap/` to `dev` S3 (no new push script or manual bucket/KMS lookup). | Satisfies DoD DVC remote push with zero manual lookup while keeping CI and offline tests 100% credential-free; live `dev` S3 push is executed once real DEAP is canonicalized. |

---

## 2. Verified External Contracts & Provenance

Verified on **`2026-12-16`** against the local `.venv` toolchain and `pyproject.toml`:

| Dependency / Contract | Verified Version (2026-12-16) | Target Constraint | Verified Contract & Provenance Notes |
| :--- | :--- | :--- | :--- |
| **`numpy`** | Installed `2.5.5` (`py.typed = True`) | `>=2.1,<3.0` | `np.random.SeedSequence`, `np.random.default_rng`, `permutation`, `array_split`. Typed natively under `mypy --strict`. |
| **`pyarrow`** | Installed `26.0.1` (`py.typed = False`) | `>=18.0,<27.0` | Explicit `pa.schema(...)`, `pq.write_table(..., compression="zstd")`, `pq.read_table(..., columns=...)`, `pa.Table.from_pandas`. Already in `[[tool.mypy.overrides]]`. |
| **`pydantic`** | Installed `2.14.4` | `>=2.14,<3.0` | Strict v2 `BaseModel` with `ConfigDict(strict=True, extra="forbid", frozen=True)`. |
| **`hydra-core`** | Installed `1.3.8` | `>=1.3.8,<1.4` | Composes `configs/splits/default.yaml` via `configs/config.yaml` defaults list. |
| **`typer` & `rich`** | Installed `0.29.3` / `15.0.0` | `>=0.15,<1.0` / `>=14.0,<16.0` | `samav splits generate` / `verify` subcommands, `rich.table.Table`, `typer.testing.CliRunner`. |
| **`streamlit` & `plotly`** | Installed `1.68.0` / `7.2.0` (`ui` group) | `>=1.40,<2.0` / `>=5.24,<8.0` | Multi-page `pages/02_split_auditor.py`, `go.Heatmap`, `go.Bar`, `width="stretch"`, `streamlit.testing.v1.AppTest`. |
| **`manifest.parquet` (`P1-S03`)** | Live `src/samav/data/verifier.py` (`MANIFEST_ARROW_SCHEMA`) | Schema v1.0 | Non-null columns: `window_id: int64`, `subject_id: string` (`^s[0-9]{2}$`), `stimulus_id: int32` (`>= 1`), `trial_idx: int32` (`>= 0`), `valence_bin: int8` (`0 \| 1`), `arousal_bin: int8` (`0 \| 1`), `quadrant: string` (`HAHV \| HALV \| LAHV \| LALV`). |

> **Build-Time Verification Notes:**
> 1. **DVC Sub-Path Dependency (`dvc.yaml`):** Verify `uv run dvc dag` and `uv run dvc stage list` accept `data/processed/deap/manifest.parquet` as a `dep` of the `splits` stage when `canonicalize_deap` declares `outs: [data/processed/deap]`. **Fallback:** If DVC flags an overlapping output/dependency path, declare `data/processed/deap` as the `dep` in `dvc.yaml` while `pipeline.py` still reads `manifest.parquet` directly.
> 2. **4-Subject Synthetic Bi-Disjoint Class Balance:** Verify during build that the deterministic `P1-S03` 4-subject synthetic fixture (`subjects=4`, `seed=42`) satisfies `require_both_classes=True` for `k=4` across all three protocols (`loso`, `lso`, `bi_disjoint`, matching the CI smoke command `--k-folds 4`).
> 3. **DEAP-Scale Parquet Size Spike:** Measure actual zstd-compressed split Parquet sizes on a 32-subject × 40-trial synthetic DEAP-scale manifest for 5-fold `diagonal`, 25-fold `full_grid`, and 32-fold `loso`, and calibrate `max_split_parquet_bytes` in `configs/splits/default.yaml` if any valid mode approaches or exceeds the default `5242880` (5 MB) ceiling.

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

```text
samav/
├── configs/
│   ├── config.yaml                            # Adds `- splits: default` to defaults
│   └── splits/
│       └── default.yaml                       # Single source of truth for split seed, folds, protocols, bounds
├── .gitignore                                 # Adds `data/splits/`
├── dvc.yaml                                   # Adds `splits` stage depending on `manifest.parquet` & `configs/splits/default.yaml`
├── .github/workflows/ci.yml                   # Adds synthetic `samav splits generate` + `samav splits verify` smoke check
├── src/samav/
│   ├── errors.py                              # Adds `LeakageError` and `SplitGenerationError`
│   ├── utils/
│   │   └── locking.py                         # Extracted shared cross-platform `pipeline_lock` (O_CREAT|O_EXCL + stale recovery)
│   ├── config/
│   │   └── schema.py                          # Adds `SplitsConfig` and `SamavConfig.splits: SplitsConfig | None = None`
│   ├── data/
│   │   └── pipeline.py                        # Refactored to use `samav.utils.locking.pipeline_lock`
│   ├── splits/
│   │   ├── __init__.py                        # Public exports (`LeakageError`, `assert_no_leakage`, `generate_protocol_split`, `run_splits_pipeline`)
│   │   ├── schemas.py                         # Strict Pydantic v2 models (`SplitRow`, `FoldStats`, `ProtocolAuditSummary`, `SplitAuditReport`) & Arrow schema
│   │   ├── generator.py                       # Pure NumPy/PyArrow LOSO, LSO, Bi-Disjoint fold assignment
│   │   ├── verifier.py                        # `assert_no_leakage`, canonical SHA-256, `verify_splits_dir`, UI data helpers
│   │   └── pipeline.py                        # Orchestrator: lock -> generate -> verify -> atomic swap -> optional MLflow
│   ├── cli/
│   │   └── main.py                            # Extends `samav` CLI with `samav splits generate` and `samav splits verify`
│   └── ui/
│       ├── app.py                             # Updates welcome info to mention Page 2 (Split Auditor)
│       └── pages/
│           └── 02_split_auditor.py            # Page 2: Leakage Gate cards, Subject x Stimulus Heatmap, Class-Balance Chart
└── tests/
    ├── test_boundaries.py                     # Adds AST & subprocess isolation assertions for `src/samav/splits/`
    ├── test_repo_hygiene.py                   # Adds `data/splits/` gitignore assertions
    ├── test_splits_generator.py               # Tests LOSO, LSO, Bi-Disjoint (diagonal & full_grid), determinism, audit isolation, CLI, MLflow mock
    ├── test_leakage_gate.py                   # Negative leakage-injection tests (window, trial, subject, stimulus, empty, single-class, tamper)
    └── test_ui_split_auditor.py               # Offline `AppTest` tests for `02_split_auditor.py`
```

### 3.2 Layer & Import Isolation Rules (`tests/test_boundaries.py`)

- **`src/samav/utils/locking.py` (Shared Utility Layer):**
  - **Allowed imports:** stdlib and `samav.errors` only. Added to the `util_file` AST check in `tests/test_boundaries.py` (forbidden: `hydra`, `samav.config.loader`, `samav.smoke`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`, `scripts`, `tests`).
- **`src/samav/splits/schemas.py`, `generator.py`, `verifier.py` (Core Split Layer):**
  - **Allowed imports:** stdlib, `numpy`, `pyarrow`, `pydantic`, `samav.errors`, `samav.config.schema` (already verified in `tests/test_boundaries.py` `hydra_free_file` and `schema_probe` to import only stdlib + `pydantic`), and `samav.data.verifier` (specifically `check_dvc_status` and `utc_now_iso`, which are pure stdlib helpers in `data_core_files`). Manifest reading in `splits/verifier.py` uses its own `load_manifest_for_splits(...)` helper with symlink rejection, configurable `max_manifest_bytes` bound, and non-audit column projection.
  - **Forbidden imports:** `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`, `pandas`, `sklearn`, `scripts`, `tests`.
- **`src/samav/splits/pipeline.py` (Orchestrator Layer):**
  - **Allowed cross-module helpers:** `samav.utils.locking.pipeline_lock`, `samav.tracking.mlflow_client`, `samav.utils.provenance`, `samav.splits.*`.
  - **Forbidden imports:** `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow` (must use `samav.tracking.mlflow_client` only), `streamlit`, `plotly`, `typer`, `pandas`, `sklearn`, `scripts`, `tests`.
- **Subprocess Runtime Isolation Probe:** Add `splits_core_probe` to `test_runtime_import_isolation_subprocesses()` asserting that importing `samav.splits.schemas`, `samav.splits.generator`, `samav.splits.verifier`, and `samav.utils.locking` never loads `hydra`, `boto3`, `mlflow`, `streamlit`, `plotly`, `pandas`, or `sklearn`.

---

## 4. Configuration & Explicit Data Contracts

### 4.1 `configs/splits/default.yaml` & `SplitsConfig`

```yaml
# configs/splits/default.yaml
seed: ${seed}
k_folds: 5
loso_folds: ${.k_folds}
lso_folds: ${.k_folds}
bi_disjoint_folds: ${.k_folds}
bi_disjoint_mode: diagonal
protocols:
  - loso
  - lso
  - bi_disjoint
splits_subdir: splits
synthetic_splits_subdir: synthetic/splits
require_both_classes: true
max_split_parquet_bytes: 5242880
max_manifest_bytes: 2097152
max_audit_json_bytes: 2097152
ui_heatmap_cache_entries: 32
lock_timeout_seconds: 10
stale_lock_ttl_seconds: 3600
dvc_status_timeout_seconds: 15
```

Pydantic v2 `SplitsConfig` in `src/samav/config/schema.py` (`ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)`):
- `SplitProtocol = Literal["loso", "lso", "bi_disjoint"]`
- `BiDisjointMode = Literal["diagonal", "full_grid"]`
- `seed: int = Field(ge=MIN_SEED, le=MAX_SEED)`
- `k_folds: int = Field(ge=3, le=64)` — canonical default fold count inherited by per-protocol fold fields when omitted (`None`) or interpolated via `${.k_folds}`
- `loso_folds: int | None = Field(default=None, ge=3, le=64)`
- `lso_folds: int | None = Field(default=None, ge=3, le=64)`
- `bi_disjoint_folds: int | None = Field(default=None, ge=3, le=64)`
- Method `folds_for_protocol(self, protocol: SplitProtocol, override: int | None = None) -> int`: returns `override` if provided (uniformly overriding all protocols), else the protocol-specific field if not `None`, else `self.k_folds`.
- `bi_disjoint_mode: BiDisjointMode`
- `protocols: Annotated[tuple[SplitProtocol, ...], BeforeValidator(_strict_sequence_to_tuple)]` — non-empty, unique entries
- `splits_subdir: str`, `synthetic_splits_subdir: str` — validated via `_validate_safe_rel_posix_path`, must differ
- `require_both_classes: bool`
- `max_split_parquet_bytes: int = Field(ge=1024)`
- `max_manifest_bytes: int = Field(ge=1024)` (reuses `config.dataset.max_manifest_bytes` when `config.dataset` is present; falls back to `splits_cfg.max_manifest_bytes` for dataset-agnostic calls)
- `max_audit_json_bytes: int = Field(ge=1024)`
- `ui_heatmap_cache_entries: int = Field(ge=1)`
- `lock_timeout_seconds: int = Field(ge=1)`
- `stale_lock_ttl_seconds: int = Field(ge=1)` — invariant `stale_lock_ttl_seconds >= lock_timeout_seconds`
- `dvc_status_timeout_seconds: int = Field(ge=1)`

### 4.2 Split Parquet Schema (`src/samav/splits/schemas.py`)

Each protocol file (`loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`) uses zstd-compressed PyArrow Parquet with exact non-nullable schema `SPLIT_ARROW_SCHEMA`:

| Column | Arrow Type | Pydantic Type | Constraints / Semantics |
| :--- | :--- | :--- | :--- |
| `protocol` | `pa.string()` | `Literal["loso", "lso", "bi_disjoint"]` | Matches filename protocol |
| `fold_id` | `pa.int32()` | `int` (`ge=0`) | Contiguous `0..num_folds-1` |
| `window_id` | `pa.int64()` | `int` (`ge=0`) | Foreign key to `manifest.parquet.window_id` |
| `role` | `pa.string()` | `Literal["train", "val", "test", "excluded"]` | `"excluded"` allowed only for `bi_disjoint` |

- **Canonical Sort Order:** Rows are written sorted by `(protocol, fold_id, window_id)` ascending.
- **Size Bound:** Each file is verified `<= splits_cfg.max_split_parquet_bytes` (configurable safety ceiling, default `5 MB` to accommodate 5-fold `diagonal`, 25-fold `full_grid`, and 32-fold `loso`; calibrated during build via §2 Note 3).

### 4.3 `split_audit.json` Schema (`SplitAuditReport`)

Strict Pydantic v2 models (`ConfigDict(strict=True, extra="forbid", frozen=True)`):

- **`RoleClassStats`**:
  - `window_count: int` (`ge=0`)
  - `subject_count: int` (`ge=0`)
  - `stimulus_count: int` (`ge=0`)
  - `valence_pos_count: int` (`ge=0`)
  - `valence_neg_count: int` (`ge=0`)
  - `arousal_pos_count: int` (`ge=0`)
  - `arousal_neg_count: int` (`ge=0`)
  - `quadrant_counts: dict[Quadrant, int]` (all 4 keys `"HAHV"`, `"HALV"`, `"LAHV"`, `"LALV"`)
- **`FoldAuditSummary`**:
  - `fold_id: int` (`ge=0`)
  - `train: RoleClassStats`
  - `val: RoleClassStats`
  - `test: RoleClassStats`
  - `excluded_window_count: int` (`ge=0`)
- **`ProtocolAuditSummary`**:
  - `protocol: SplitProtocol`
  - `filename: str` (e.g., `"bi_disjoint.parquet"`)
  - `file_bytes: int` (`ge=0`)
  - `num_folds: int` (`ge=3`)
  - `split_sha256: str` (64 lowercase hex chars)
  - `window_leaks: int` (`ge=0`)
  - `trial_leaks: int` (`ge=0`)
  - `subject_leaks: int` (`ge=0`)
  - `stimulus_leaks: int` (`ge=0`)
  - `passed: bool`
  - `errors: tuple[str, ...]`
  - `folds: tuple[FoldAuditSummary, ...]`
- **`SplitAuditReport`** (serialized as `split_audit.json` with `indent=2, sort_keys=True`):
  - `schema_version: Literal["1.0"] = "1.0"`
  - `dataset: str` (`pattern=SAFE_IDENTIFIER_PATTERN`)
  - `is_synthetic: bool`
  - `generated_at_utc: str`
  - `git_sha: str`
  - `config_hash: str`
  - `seed: int`
  - `bi_disjoint_mode: BiDisjointMode`
  - `manifest_sha256: str` (64 lowercase hex chars)
  - `manifest_window_count: int` (`ge=0`)
  - `manifest_subject_count: int` (`ge=0`)
  - `manifest_stimulus_count: int` (`ge=0`)
  - `protocols: dict[SplitProtocol, ProtocolAuditSummary]`
  - `dvc_status: DvcStatus`
  - `passed: bool`
  - `errors: tuple[str, ...]`
  - `warnings: tuple[str, ...]`

---

## 5. Deterministic Split Algorithms (`src/samav/splits/generator.py`)

### 5.1 Input Projection & Entity Partitioning

1. **Audit-Free Projection:** Extract only `window_id`, `subject_id`, `stimulus_id`, `trial_idx` from the manifest table. Reject empty manifests, nulls, or duplicate `window_id`s with `SplitGenerationError`.
2. **Trial Consistency Guard:** Verify every `(subject_id, trial_idx)` maps to a single `stimulus_id`; if violated, raise `SplitGenerationError`.
3. **Deterministic Entity Partitioning:**
   - Sort unique `subject_id`s lexicographically; sort unique `stimulus_id`s ascending.
   - Spawn two independent RNG streams from `seed`:
     ```python
     seed_seq = np.random.SeedSequence(seed)
     subj_seed, stim_seed = seed_seq.spawn(2)
     rng_subj = np.random.default_rng(subj_seed)
     rng_stim = np.random.default_rng(stim_seed)
     ```
   - `partition_groups(items, k, rng)`:
     - Validate `k >= 3` and `len(items) >= k` (else raise `SplitGenerationError` with exact counts).
     - `perm = rng.permutation(len(items))` → reorder `items` → split into `k` contiguous non-empty slices via `np.array_split(ordered, k)` (sizes differ by at most 1).

### 5.2 Protocol Role Assignment Rules

For every protocol, **every** `window_id` in `manifest.parquet` appears **exactly once** per fold, and windows sharing `(subject_id, trial_idx)` always receive identical roles because role assignment depends solely on `subject_id` and/or `stimulus_id` (and every trial has one `(subject_id, stimulus_id)`).

1. **LOSO (`loso`, $K = \text{loso\_folds}$, `fold_id` $\in \{0 \dots K-1\}$):**
   - Partition subjects into $S_0 \dots S_{K-1}$.
   - For fold $f$, let $v = (f + 1) \bmod K$:
     - `test`: $s \in S_f$
     - `val`: $s \in S_v$
     - `train`: $s \notin (S_f \cup S_v)$
2. **LSO (`lso`, $K = \text{lso\_folds}$, `fold_id` $\in \{0 \dots K-1\}$):**
   - Partition stimuli into $M_0 \dots M_{K-1}$.
   - For fold $f$, let $v = (f + 1) \bmod K$:
     - `test`: $m \in M_f$
     - `val`: $m \in M_v$
     - `train`: $m \notin (M_f \cup M_v)$
3. **Bi-Disjoint (`bi_disjoint`, $K = \text{bi\_disjoint\_folds}$):**
   - Partition subjects into $S_0 \dots S_{K-1}$ and stimuli into $M_0 \dots M_{K-1}$.
   - **Diagonal mode (`bi_disjoint_mode == "diagonal"`, default, $K$ folds):**
     - For $f \in \{0 \dots K-1\}$, let $v = (f + 1) \bmod K$:
       - `test`: $(s \in S_f) \land (m \in M_f)$
       - `val`: $(s \in S_v) \land (m \in M_v)$
       - `train`: $(s \notin S_f \cup S_v) \land (m \notin M_f \cup M_v)$
       - `excluded`: all remaining rows (cross-strips sharing a subject or stimulus with `test` or `val`).
   - **Full-Grid mode (`bi_disjoint_mode == "full_grid"`, $K^2$ folds):**
     - For $(i, j) \in \{0 \dots K-1\}^2$ with `fold_id = i * K + j`, let $v_i = (i + 1) \bmod K$, $v_j = (j + 1) \bmod K$:
       - `test`: $(s \in S_i) \land (m \in M_j)$
       - `val`: $(s \in S_{v_i}) \land (m \in M_{v_j})$
       - `train`: $(s \notin S_i \cup S_{v_i}) \land (m \notin M_j \cup M_{v_j})$
       - `excluded`: all remaining rows.

### 5.3 Public Function Signatures (`generator.py`)

```python
def generate_protocol_split(
    manifest_table: pa.Table,
    *,
    protocol: SplitProtocol,
    num_folds: int,
    seed: int,
    bi_disjoint_mode: BiDisjointMode = "diagonal",
) -> pa.Table: ...
```

---

## 6. Leakage Gate & Verification (`src/samav/splits/verifier.py`)

### 6.1 `assert_no_leakage` Contract

```python
def assert_no_leakage(
    manifest_df: object,
    split_df: object,
    protocol: SplitProtocol,
    *,
    require_both_classes: bool = True,
    file_bytes: int = 0,
) -> ProtocolAuditSummary: ...
```

**Checks performed (raising `LeakageError` if any fail):**
1. **Tabular Normalization & Schema Integrity:**
   - Accepts `pa.Table` or duck-typed `pandas.DataFrame` (converted via `pa.Table.from_pandas(..., preserve_index=False)`). Rejects unsupported types with `LeakageError`.
   - Validates required manifest columns `("window_id", "subject_id", "stimulus_id", "trial_idx", "valence_bin", "arousal_bin", "quadrant")` (zero nulls, unique `window_id`s; never touches `audit_*`).
   - Validates exact split columns `("protocol", "fold_id", "window_id", "role")` (non-empty, zero nulls, all `protocol == expected`, valid roles, `"excluded"` forbidden for `loso`/`lso`, contiguous `fold_id` `0..num_folds-1` with `num_folds >= 3`).
   - Validates foreign-key membership: every `split.window_id` exists in `manifest.window_id`.
2. **Window Disjointness & Coverage (per fold):**
   - No `window_id` appears more than once in a fold (`window_leaks` incremented on duplicates across or within roles).
   - Every `manifest.window_id` is assigned in every fold (rejects missing/dropped windows).
3. **Trial Integrity (per fold):**
   - Map each `(subject_id, trial_idx)` across active roles `("train", "val", "test")` and `"excluded"`.
   - No `(subject_id, trial_idx)` may appear in more than one role (`trial_leaks` incremented for each split trial).
4. **Protocol Disjointness (per fold):**
   - `loso`: `subject_id` pairwise intersections across `(train, val)`, `(train, test)`, `(val, test)` must be `∅` (`subject_leaks`).
   - `lso`: `stimulus_id` pairwise intersections across `(train, val)`, `(train, test)`, `(val, test)` must be `∅` (`stimulus_leaks`).
   - `bi_disjoint`: Both `subject_id` AND `stimulus_id` pairwise intersections across `(train, val)`, `(train, test)`, `(val, test)` must be `∅`.
5. **Non-Empty Folds & Binary Class Balance (per fold):**
   - Each of `train`, `val`, and `test` must have `window_count > 0`.
   - When `require_both_classes=True`, each of `train`, `val`, and `test` must contain both `0` and `1` for `valence_bin` and both `0` and `1` for `arousal_bin`.
   - **Deterministic Failure & Remediation Policy:** On violation, raise `LeakageError` with a structured message naming the exact `protocol`, `fold_id`, `role`, and missing binary label/class (e.g., `protocol=bi_disjoint fold_id=2 role=val missing arousal_bin class 1`), plus the remediation hint that changing `splits.seed` or reducing `k` (or explicitly setting `splits.require_both_classes=false` for non-standard ablations) is the only supported fix. The engine **never** silently retries or mutates the locked seed.
6. **Canonical SHA-256 Digest:**
   - Computes `compute_split_sha256(split_table)` from rows sorted by `(protocol, fold_id, window_id)`.

### 6.2 Directory Verifier (`verify_splits_dir`) & UI Helpers

- `load_manifest_for_splits(processed_dir, *, columns, max_manifest_bytes) -> tuple[pa.Table, str]`:
  - Rejects symlinked or missing `manifest.parquet`, enforces `file_bytes <= max_manifest_bytes`, projects only the requested non-audit `columns`, and returns `(table, manifest_sha256)`.
- `verify_splits_dir(processed_dir, splits_dir, splits_cfg, *, dataset, is_synthetic, max_manifest_bytes=None, check_dvc=True, git_sha=None, config_hash=None, now_utc=None) -> SplitAuditReport`:
  - Rejects symlinks and oversized files (`> splits_cfg.max_split_parquet_bytes` for split Parquets, `> splits_cfg.max_audit_json_bytes` for `split_audit.json`, `> effective_max_manifest_bytes` for `manifest.parquet`).
  - Rejects unexpected `*.parquet` files in `splits_dir` not matching `{f"{p}.parquet" for p in splits_cfg.protocols}` as a verification error, preventing stale leftover protocol reads.
  - Loads `manifest.parquet` via `load_manifest_for_splits(...)` (projecting only non-audit columns) and computes `manifest_sha256`.
  - Runs `assert_no_leakage` on every configured protocol file (`loso.parquet`, `lso.parquet`, `bi_disjoint.parquet`), catching `LeakageError` into `passed=False` + structured `errors` so `verify` reports all protocols cleanly before exiting with code `1`.
  - If `split_audit.json` exists in `splits_dir`, validates its JSON schema and verifies that every protocol's live `split_sha256` matches the recorded hash (flagging tampering/drift if mismatched) and warns if `manifest_sha256` drifted.
  - Checks live DVC status via `check_dvc_status(splits_dir, timeout_seconds=splits_cfg.dvc_status_timeout_seconds)` when `check_dvc=True`.
- **Pure UI Data Helpers (in `verifier.py`, zero Streamlit/Plotly imports):**
  - `build_fold_heatmap_data(manifest_table, split_table, fold_id) -> FoldHeatmapData`: returns sorted `subject_ids`, sorted `stimulus_ids`, 2D integer role-code matrix (`-1=Absent, 0=Excluded, 1=Train, 2=Val, 3=Test`), and 2D window-count matrix (`0` for absent `(subject_id, stimulus_id)` pairs). Raises `LeakageError` if any `(subject_id, stimulus_id)` cell contains conflicting roles within `fold_id`.
  - `compute_fold_class_balance(manifest_table, split_table, fold_id) -> dict[str, RoleClassStats]`: returns per-role (`train`, `val`, `test`) Valence/Arousal/4-Quadrant counts and proportions.

---

## 7. Orchestration Pipeline, Concurrency, DVC & MLflow (`src/samav/splits/pipeline.py`)

### 7.1 Request / Result Contracts

- `SplitsPipelineRequest(BaseModel)` (`strict=True, extra="forbid", frozen=True`):
  - `config: SamavConfig`
  - `dataset: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
  - `data_dir: Path | None = None`
  - `processed_dir: Path | None = None`
  - `splits_dir: Path | None = None`
  - `synthetic: bool = False`
  - `k_folds_override: int | None = Field(default=None, ge=3, le=64)` (when set, uniformly overrides all protocols in `splits_cfg.protocols`)
  - `skip_cloud: bool = False`
  - `skip_dvc: bool = False`
  - `dry_run: bool = False`
- `SplitsPipelineResult(BaseModel)` (`strict=True, extra="forbid", frozen=True`):
  - `processed_dir: Path`
  - `splits_dir: Path`
  - `audit_report: SplitAuditReport`
  - `mlflow_run_id: str | None = None`

### 7.2 Execution Flow, Locking & Atomic Swap

1. **Resolve Directories:**
   - Default `processed_dir`: `base_data_dir / ("synthetic/processed" if synthetic else "processed") / dataset` (or `dataset_cfg.synthetic_processed_subdir` / `processed_subdir` when `config.dataset.name == dataset`).
   - Default `splits_dir`: `base_data_dir / (splits_cfg.synthetic_splits_subdir if synthetic else splits_cfg.splits_subdir) / dataset`.
2. **Cross-Platform Lock:** Ensure `splits_dir.parent.mkdir(parents=True, exist_ok=True)` and acquire the true sibling lockfile `splits_dir.parent / f".{dataset}.splits.lock"` via `samav.utils.locking.pipeline_lock(..., error_cls=SplitGenerationError)` (`O_CREAT | O_EXCL` with PID/host/timestamp JSON payload, bounded wait `lock_timeout_seconds`, stale-lock recovery via `stale_lock_ttl_seconds` or dead same-host PID). Keeping the lock outside `splits_dir` guarantees it is never hashed by DVC and works cleanly on first run before `splits_dir` exists.
3. **Dry-Run Mode (`dry_run=True`):** Validates `manifest.parquet` presence, entity counts vs configured `k`, and returns a validated `SplitAuditReport` with zero disk writes and zero MLflow calls.
4. **Stage → Generate → Verify → Whole-Directory Atomic Swap:**
   - Create a true sibling staging dir `splits_dir.parent / f".{dataset}.staging-{uuid4().hex}"` (outside `splits_dir`).
   - For each configured protocol in `splits_cfg.protocols`:
     - Resolve `num_folds = splits_cfg.folds_for_protocol(protocol, override=request.k_folds_override)`.
     - Generate split table via `generate_protocol_split(...)`.
     - Write `<staging_dir>/<protocol>.parquet` (`compression="zstd"`), verify `file_bytes <= splits_cfg.max_split_parquet_bytes`.
     - Immediately run `assert_no_leakage(manifest_table, split_table, protocol, require_both_classes=splits_cfg.require_both_classes, file_bytes=file_bytes)`.
   - Write `<staging_dir>/split_audit.json` (`indent=2, sort_keys=True`) and verify `<= splits_cfg.max_audit_json_bytes`.
   - Only if **all** protocols pass `assert_no_leakage`: swap the **whole directory** atomically under the lock:
     1. If `splits_dir` already exists, rename it to sibling backup `splits_dir.parent / f".{dataset}.old-{uuid4().hex}"`.
     2. Rename `<staging_dir>` to `splits_dir` (on failure, restore the backup back to `splits_dir` before re-raising).
     3. Delete the `.old-<uuid>` backup directory and any leftover `<staging_dir>` in `finally`.
   - This eliminates both mixed-generation states on crash and stale leftover `.parquet` files when protocols or modes change.
5. **Optional MLflow Logging:**
   - When `audit_report.passed`, `not request.skip_cloud`, `not request.synthetic`, and `config.tracking is not None`:
   - Open `mlflow_run(TrackedRunRequest(config=config, run_name=f"splits-{dataset}", tags={...}), backend=tracking_backend)`.
   - Log tags (`story_id="P1-S04"`, `dataset_name`, `splits_seed`, `bi_disjoint_mode`, `manifest_sha256`, `split_sha256_<protocol>`), fold summary metrics (`<protocol>_num_folds`, `<protocol>_mean_train_windows`, `<protocol>_mean_val_windows`, `<protocol>_mean_test_windows`, `<protocol>_total_leaks`), and `split_audit.json` artifact under `artifact_path="splits"`.

### 7.3 DVC Stage (`dvc.yaml`) & `dev` Remote Push Workflow

```yaml
  splits:
    cmd: uv run samav splits generate deap --skip-cloud --skip-dvc
    deps:
      - configs/splits/default.yaml
      - src/samav/splits
      - data/processed/deap/manifest.parquet
    outs:
      - data/splits/deap
```

- **Why `--skip-dvc` in `dvc.yaml`:** During `dvc repro`, DVC holds the repository lock; passing `--skip-dvc` prevents `pipeline.py` from invoking `check_dvc_status` (`dvc status`) re-entrantly and deadlocking or failing against DVC's active lock.
- **Reproducibility Signal:** Because `split_audit.json` lives inside `data/splits/deap` and includes volatile operational fields (`generated_at_utc`, `git_sha`, `dvc_status`), regenerating splits changes the DVC directory hash. Per-protocol canonical `split_sha256` (not the DVC directory hash) is the authoritative reproducibility signal.
- **Zero-Manual-Lookup Push to `dev` S3 (DoD):** Once real DEAP is canonicalized, operators track and push `data/splits/deap/` to the `dev` S3 remote using the existing `P1-S02` control-plane CLI (zero manual bucket/KMS lookup):
  ```bash
  uv run python scripts/control_plane.py sync-dvc --env dev
  uv run dvc repro splits
  uv run dvc push -r dev
  ```

---

## 8. CLI & SAMAV Workbench UI Design

### 8.1 Unified CLI (`src/samav/cli/main.py`)

Add `splits_app = typer.Typer(help="Leak-free split generation and verification commands.")` attached via `app.add_typer(splits_app, name="splits")`:

1. **`samav splits generate <dataset>`**
   - Options: `--synthetic`, `--processed-dir`, `--splits-dir`, `--data-dir`, `--config-dir`, `--k-folds`, `-o/--override` (repeatable Hydra override), `--skip-cloud`, `--skip-dvc`, `--dry-run`.
   - Prints Rich summary table (Protocol, Folds, Train/Val/Test/Excluded mean windows, Total Leaks, SHA-256 prefix, Status) and optional MLflow Run ID. Exits `0` on pass, `1` on `SamavError` or failed audit.
2. **`samav splits verify <dataset>`**
   - Options: `--synthetic`, `--processed-dir`, `--splits-dir`, `--data-dir`, `--config-dir`, `--skip-dvc`, `--format [text|json]`.
   - Read-only verification running `verify_splits_dir(...)`. Prints Rich summary table (or canonical JSON) and exits `0` (pass) or `1` (fail).

### 8.2 Workbench Page 2 (`src/samav/ui/pages/02_split_auditor.py`)

- **State Lifecycle:**
  - Initialize `st.session_state.setdefault(...)` for `splits_last_error`, `splits_last_banner`, `splits_last_context` before reading.
  - Clear stale `splits_last_error` / `splits_last_banner` whenever `(dataset, scope)` changes or before executing **Generate & Verify Splits**.
  - Execute the **Generate & Verify Splits** button action *before* loading/rendering status cards and charts; call `st.cache_data.clear()` after generation.
- **Sidebar:**
  - Dataset selector (discovered from `data/processed/*` & `data/synthetic/processed/*`, defaulting to `"deap"`).
  - Scope radio (`"Synthetic"` vs `"Real"`).
  - Fold count (`k`) selector (initialized to `min(splits_cfg.k_folds, available_subjects)` when manifest exists, with an explicit info caption if `available_subjects < splits_cfg.k_folds`).
  - `Skip Cloud (MLflow)` checkbox (default `True` for Synthetic).
  - **Generate & Verify Splits** primary button.
- **Main Panel:**
  1. **Leakage Gate Banner:** 3 columns (`LOSO`, `LSO`, `Bi-Disjoint`) with green (`st.success`) / red (`st.error`) status, showing `0` Window / Trial / Subject / Stimulus leaks, fold count, live DVC status, and full deterministic `SHA-256` hash.
  2. **Subject × Stimulus Fold Heatmap (Plotly):** Selectbox for `protocol` and `fold_id` (always renders only the single selected fold on demand, even for 25-fold `full_grid` or 32-fold `loso`, with `@st.cache_data(max_entries=splits_cfg.ui_heatmap_cache_entries)` bounding cached fold payloads); renders a discrete 5-state `go.Heatmap` (`-1=Absent`, `0=Excluded`, `1=Train`, `2=Val`, `3=Test`) with hover tooltips (`subject_id`, `stimulus_id`, `role`, `windows`).
  3. **Class-Balance Audit Chart (Plotly):** Grouped `go.Bar` chart comparing `Valence=1`, `Arousal=1`, and `HAHV`/`HALV`/`LAHV`/`LALV` proportions across `train`, `val`, and `test` for the selected fold.

---

## 9. Security, Bounds & Defensive Validation

- **Path Traversal & Symlinks:** Validate `dataset` against `SAFE_IDENTIFIER_PATTERN`; reject symlinks on `manifest.parquet`, `<protocol>.parquet`, and `split_audit.json`; validate `splits_subdir` / `synthetic_splits_subdir` via `_validate_safe_rel_posix_path`.
- **Payload & Memory Bounds:** Enforce configurable bounds from `SplitsConfig` (zero hardcoded byte literals): `max_split_parquet_bytes` (default `5 MB`), `max_audit_json_bytes` (default `2 MB`), and `max_manifest_bytes` (reusing `DatasetConfig.max_manifest_bytes` when available, default `2 MB`); project only needed non-audit columns from `manifest.parquet`; never load raw `.npz` waveforms.
- **Zero-Manual-Lookup:** No cloud secrets, bucket names, or ARNs are required; optional MLflow tracking resolves automatically from `configs/tracking/mlflow.yaml` / env vars and degrades cleanly via `--skip-cloud`.
- **Secret & Leakage Hygiene:** `data/splits/` is added to `.gitignore` and verified by `tests/test_repo_hygiene.py`.

---

## 10. Testability & Verification Plan

All tests are **100% offline** (zero live network or AWS credentials), inject deterministic `clock` and `seed`, and use synthetic fixtures:

1. **`tests/test_splits_generator.py`:**
   - Generates LOSO, LSO, Bi-Disjoint (`diagonal` and `full_grid`), and 32-subject full LOSO (`loso_folds=32`) on synthetic manifests; verifies shapes, fold counts, non-empty roles, and zero leaks.
   - Verifies **deterministic reproducibility**: two consecutive runs produce identical `split_sha256` hashes for every protocol.
   - Verifies **audit-column isolation**: mutating or dropping `audit_*` columns produces identical splits and hashes.
   - Verifies **strict `k` validation**: `k < 3` or `k > N_subjects` raises `SplitGenerationError` (no silent clamping).
   - Verifies **CLI end-to-end** via `CliRunner` (`samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc` and `samav splits verify deap --synthetic --skip-dvc --format json`) and **mocked MLflow logging** via `TrackingBackend` stub.
2. **`tests/test_leakage_gate.py`:**
   - Proves `assert_no_leakage` raises `LeakageError` on every injected failure mode:
     - (a) shared `window_id` across `train`/`test` (and `train`/`val`),
     - (b) split trial `(subject_id, trial_idx)` crossing roles,
     - (c) leaked `subject_id` in LOSO and Bi-Disjoint,
     - (d) leaked `stimulus_id` in LSO and Bi-Disjoint,
     - (e) missing/dropped windows or unknown foreign-key `window_id`,
     - (f) empty `val`/`test` role or single-class binary label collapse (asserting the `LeakageError` message names `protocol`, `fold_id`, `role`, and missing label `valence_bin`/`arousal_bin`),
     - (g) `"excluded"` role injected into LOSO/LSO,
     - (h) tampered split Parquet file or unexpected stale `*.parquet` file caught by `verify_splits_dir`,
     - (i) `pandas.DataFrame` interop on `assert_no_leakage`,
     - (j) `build_fold_heatmap_data` absent `(subject_id, stimulus_id)` cells (`-1` / `0` windows) and conflicting-role cell raising `LeakageError`.
3. **`tests/test_ui_split_auditor.py`:**
   - Offline `streamlit.testing.v1.AppTest` rendering `02_split_auditor.py` against a generated synthetic split directory, verifying zero exceptions, green gate cards, and interactive generation button state reset.
4. **Updated Existing Suites:**
   - `tests/test_boundaries.py`: AST + subprocess isolation for `src/samav/splits/`.
   - `tests/test_repo_hygiene.py`: `data/splits/` gitignore enforcement.
   - `tests/test_config_schema.py`: `SplitsConfig` validation and invariants.

### 10.1 Verbatim Quality-Gate Commands (from `.github/workflows/ci.yml`)

```bash
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
```

Plus CI smoke commands added to `.github/workflows/ci.yml`:

```bash
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav splits verify deap --synthetic --skip-dvc
```
