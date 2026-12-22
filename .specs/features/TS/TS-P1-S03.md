---
title: "SAMAV Design Spec P1-S03: DEAP Canonicalization & Label Mapping"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S03"
version: "1.1"
status: "Design Updated"
date: 2026-12-15
---

# Design Specification — P1-S03: DEAP Canonicalization & Label Mapping

## 1. Overview & Design Goals

This document provides the concrete implementation design for **`P1-S03`** (`DEAP Canonicalization & Label Mapping`), building on `P1-S01` (Hydra/Pydantic config, provenance, quality gates) and `P1-S02` (multi-env S3/KMS, DVC, protocol-isolated MLflow & AWS cloud adapters).

`P1-S03` delivers:
1. A thin, dataset-agnostic adapter contract (`DatasetAdapter` protocol) ready for `MAHNOB-HCI` (`P1-S14`).
2. Auditable, idempotent DEAP raw onboarding (local `.zip`, env-authenticated HTTPS URL, or `--synthetic` fixture mode) with SHA-256 checksums, `provenance.json`, and SSE-KMS S3 sync behind `ObjectStoragePort`.
3. Decoupled canonical storage: per-subject compressed `float32` signal archives (`signals/s01.npz`–`s32.npz`, shape `(40, 34, 8064)`, preserving the `3 s` pre-trial baseline `[0:384]` and `60 s` trial `[384:8064]` with zero overlap duplication and raw physical units intact) paired with a lightweight tabular `manifest.parquet` (`< 2 MB`, `5,120` rows).
4. Dataset-agnostic windowing, locked SAM binary label mapping (`>= 5.0`), non-destructive neutral-band masks (`[4.5, 5.5]`), 4-quadrant mapping, and evaluation-only leave-one-subject-out (LOSO) median concordance fields (`audit_*`).
5. An installable `samav` Typer + Rich CLI (`samav data run deap`, `samav data verify deap`, `samav ui`), `dvc.yaml` lineage stage, `dev` MLflow audit logging, and the first page of the **SAMAV Workbench** (`Streamlit` + `Plotly`, optional `[ui]` dependency group).

### 1.1 Architectural Decision Table

| ID | Area | Decision | Rationale & Cross-Story Impact |
| :--- | :--- | :--- | :--- |
| **DEC-01** | `SamavConfig` Backward Compatibility | Add `dataset: DatasetConfig \| None = None` to `SamavConfig` in `src/samav/config/schema.py` and add `- dataset: deap` to `configs/config.yaml`. | Live `configs/config.yaml` always resolves a validated `DatasetConfig`, while all `P1-S01`/`P1-S02` offline YAML test fixtures remain 100% backward-compatible (mirrors `P1-S02` `DEC-01` for `tracking`). |
| **DEC-02** | Cloud SDK Isolation (`ObjectStoragePort`) | Extend `src/samav/cloud/ports.py` with `ObjectStoragePort` (`head_object_sha256`, `upload_object_kms`) and implement `AwsObjectStorageAdapter` in `src/samav/cloud/aws_adapter.py`. `src/samav/data/adapters/deap.py` depends strictly on `ObjectStoragePort`. | Preserves `tests/test_boundaries.py` rule that `aws_adapter.py` is the **sole** module in `src/` and `scripts/` permitted to import `boto3`/`botocore`. Keeps data adapters cloud-provider independent. |
| **DEC-03** | Boundary Test Update for `moto` | Allow `boto3` import exclusively in `tests/test_deap_ingest.py` (for `moto.mock_aws()` bucket creation) while keeping `src/` and `scripts/` strictly locked to `src/samav/cloud/aws_adapter.py`. | Enables genuine end-to-end testing of `AwsObjectStorageAdapter` against `moto`-mocked S3 in CI without adding test-only bucket-creation methods to production code. |
| **DEC-04** | Zero-Manual-Lookup Cloud Resolution | Resolve `raw_bucket`, `kms_key_arn`, and `region` automatically via priority chain: CLI flags → env vars (`SAMAV_RAW_S3_BUCKET`, `SAMAV_RAW_KMS_KEY_ARN`, `SAMAV_AWS_REGION`) → bounded subprocess `terraform -chdir=infra/bootstrap output -json` (`timeout=dataset_cfg.terraform_timeout_seconds`, reading `shared_raw_bucket_name`, `bootstrap_kms_key_arn`, `aws_region`). Missing binary, timeout, uninitialized state, invalid JSON, or missing keys raise actionable `DataIngestionError`. | Enforces the Zero-Manual-Lookup Rule; developers never copy-paste bucket names or KMS ARNs. `--skip-cloud` and `--synthetic` (by default) bypass cloud resolution completely. |
| **DEC-05** | Restricted Unpickler & Safe Read Paths | Parse DEAP Python 2 `.dat` pickles via `_RestrictedDeapUnpickler(fp, encoding="latin1")` allowlisting only NumPy array/dtype reconstruction callables and rejecting arbitrary globals. On read, validate `signal_path` against `^signals/s[0-9]{2}\.npz$` confined to `processed_dir` (no symlinks) and enforce `np.load(..., allow_pickle=False)`. | Raw DEAP `.dat` files are pickles; unrestricted `pickle.load` is a critical RCE vector. Explicit `encoding="latin1"`, `allow_pickle=False`, and path confinement protect both ingestion and downstream reads. |
| **DEC-06** | Dependency Groups & Strict Mypy | Add `typer>=0.15,<1.0` and `rich>=14.0,<16.0` to `[project.dependencies]`; add `moto[s3]>=5.0,<6.0` to `[dependency-groups] dev`; add `ui = ["streamlit>=1.40,<2.0", "plotly>=5.24,<8.0"]` to `[dependency-groups]`. Add `[[tool.mypy.overrides]]` (`ignore_missing_imports = true`) for `pyarrow`, `streamlit`, `plotly`, and `moto`. | Keeps `Dockerfile.base` and headless CI lean (`uv sync --frozen`) while ensuring `uv run ruff check .` and `uv run mypy` (`strict = true`, zero `# type: ignore`) cover `src/samav/ui` in CI (with UI third-party imports stubbed via overrides when `--group ui` is not installed, and full UI type-checking available via `uv sync --group ui`). |
| **DEC-07** | PyArrow-Native Parquet I/O | Read/write `manifest.parquet` directly via `pyarrow` with an explicit `pa.Schema` (no implicit pandas dtype inference). | Guarantees exact column types (`int64`, `int32`, `int8`, `float32`, `bool_`, `string`), avoids pandas nullable/object dtype drift, and keeps manifest size under `dataset_cfg.max_manifest_bytes`. |
| **DEC-08** | Isolated Synthetic Roots & Self-Contained Verification | Isolate synthetic DEAP artifacts under `data/synthetic/raw/deap/` and `data/synthetic/processed/deap/` (separate from real DEAP `data/raw/deap/` and `data/processed/deap/`). Refuse overwriting a directory containing a different `source_type` unless `--allow-source-type-change` is passed. `verify_dataset()` reads `source_type` and `expected_subjects`/`file_count` from `audit_report.json` in `processed_dir` (never requiring `raw_dir/provenance.json`). | Prevents synthetic runs from overwriting or mixing with real DEAP data or DVC `outs`, and ensures `samav data verify deap` works on a fresh clone after `dvc pull` of processed-only outputs. |
| **DEC-09** | Streaming Build, Staging-Dir Atomic Swap & Cross-Platform Locking | Process one subject at a time (bounded single-subject RAM: ~103 MB float64 `.dat` + ~44 MB float32 slice + buffers, vs. `> 4 GB` for all 32 subjects; exact peak measured in build). Write all outputs into a sibling staging dir (`<processed_dir>/.staging-<uuid>/`), atomically swap into `<processed_dir>` (`manifest.parquet` and `audit_report.json` last), then remove stale `signals/s*.npz`. Guard writes with a cross-platform `O_CREAT \| O_EXCL` lockfile (`.pipeline.lock` with PID/timestamp, bounded wait timeout, and stale-lock TTL recovery). | Eliminates mixed-state crashes/reads between `.npz`, `manifest.parquet`, and `audit_report.json`, works identically on Windows (no `fcntl`) and Linux, and gives CLI/UI deterministic locked-state handling. |
| **DEC-10** | Concordance Tie-Free Math & `audit_` Guardrail | Compute LOSO median `valence_raw` and `arousal_raw` (from `float32`-cast values) across the other $N-1$ subjects ($N \ge 2$) for each `(subject_id, stimulus_id)`, apply the locked `5.0` cutoff to derive `audit_consensus_quadrant`, and compute `audit_consensus_agreement_ratio` as the fraction of those $N-1$ peers whose own quadrant matches `audit_consensus_quadrant`. | Eliminates 4-way majority-vote ties while preserving exact peer agreement visibility. All five fields carry the `audit_` prefix and `evaluation_only` metadata to block training leakage in `P1-S04`/`P1-S06`/`P1-S11`. |
| **DEC-11** | Explicit Stimulus Mapping (`participant_ratings.csv`) | Do not assume `.dat` trial order equals canonical `Experiment_id` (`1..40`). Ingest `participant_ratings.csv` (bundled in zip, in `raw_dir`, or via `--ratings-csv`) into onboarding & `provenance.json`, map `(subject_id, trial_idx) -> stimulus_id` explicitly, enforce a strict bijection over `1..40` per subject, and cross-check SAM ratings against `.dat["labels"]` within `ratings_match_atol`. Fail fast if missing (when `require_stimulus_mapping=true`) or non-bijective. | Prevents silent corruption of `stimulus_id`, LOSO concordance, and `P1-S04` leave-stimulus-out splits if DEAP `.dat` files are in per-participant presentation order. Confirmed by EULA-time spike; exercised end-to-end in CI via shuffled synthetic permutations. |

---

## 2. Verified External Contracts & Provenance

Verified on **`2026-12-15`** against live PyPI JSON metadata and the local `.venv` toolchain:

| Dependency / Contract | Verified Version (2026-12-15) | Target Constraint | Verified Contract & Provenance Notes |
| :--- | :--- | :--- | :--- |
| **`pydantic`** | Installed `2.14.4` | `>=2.14,<3.0` | Strict v2 `BaseModel` with `ConfigDict(strict=True, extra="forbid", frozen=True)`. |
| **`numpy`** | Installed `2.5.5` (`py.typed = True`) | `>=2.1,<3.0` | `np.savez_compressed`, `np.load`, `float32` slicing, typed natively under `mypy --strict`. |
| **`pyarrow`** | Installed `26.0.1` (`py.typed = False`) | `>=18.0,<27.0` | Explicit `pa.schema(...)`, `pyarrow.parquet.write_table` / `read_table` with `compression="zstd"`. Requires mypy override. |
| **`typer`** | PyPI `0.29.3` (`py >=3.11`) | `>=0.15,<1.0` | Subcommand groups (`samav data run`, `samav data verify`, `samav ui`), `typer.testing.CliRunner` for offline CLI tests. |
| **`rich`** | PyPI `15.0.0` (`py >=3.9`) | `>=14.0,<16.0` | `rich.console.Console` and `rich.table.Table` for structured verification output. |
| **`streamlit`** | PyPI `1.68.0` (`py >=3.11`) | `>=1.40,<2.0` (`ui` group) | Multi-page app (`app.py` + `pages/01_deap_inspector.py`), `@st.cache_data`, `st.plotly_chart`, `st.session_state`. |
| **`plotly`** | PyPI `7.2.0` (`py >=3.10`) | `>=5.24,<8.0` (`ui` group) | `plotly.graph_objects` for V–A scatter, 4-quadrant bar chart, and multi-channel baseline/window waveform plots. |
| **`moto[s3]`** | PyPI `5.2.7` (`py >=3.10`) | `>=5.0,<6.0` (`dev` group) | `moto.mock_aws()` intercepts `boto3.client("s3")` offline with zero AWS credentials or network calls. |
| **DEAP Preprocessed `.dat`** | Official QMUL DEAP v1.0 | 32 files (`s01.dat`–`s32.dat`) + `participant_ratings.csv` | Python 2 pickle (`encoding="latin1"`) dict with `data`: `(40, 40, 8064)` `float64` @ `128 Hz` (~103 MB/file uncompressed) and `labels`: `(40, 4)` `float64` (`Valence, Arousal, Dominance, Liking` in `[1, 9]`). Channels: `0..31` = 32-ch 10–20 EEG ($\mu\text{V}$), `36` = EDA/GSR ($\Omega$), `38` = PPG/BVP (ADC units). **Trial ordering:** Per-participant presentation order is not assumed to equal canonical `Experiment_id` (`1..40`); `stimulus_id` is resolved explicitly from `participant_ratings.csv` (`Participant_id`, `Trial` → `Experiment_id`) per `DEC-11`. |

> **Build-Time / EULA-Time Spikes Required:**
> 1. **QMUL HTTP Basic Auth Download (`--source-url`):** Live download from `https://www.eecs.qmul.ac.uk/mmv/datasets/deap/` requires signed EULA credentials (`DEAP_USER` / `DEAP_PASS`) and cannot be exercised in offline CI. **Fallback:** Primary onboarding path is `--source /path/to/data_preprocessed_python.zip` (zero-credential local zip), and zero-block dev/CI path is `--synthetic`. The HTTP download path is fully unit-tested offline using a mocked/loopback HTTP handler covering Basic Auth headers, TLS-only/allowlisted-host enforcement, userinfo credential rejection, off-domain redirect rejection, and byte-limit enforcement.
> 2. **DEAP Trial Ordering & Restricted-Unpickler Allowlist Spike (EULA-Time):** Once the official EULA-gated DEAP archive (`data_preprocessed_python.zip` + `participant_ratings.csv` + `readme.html`) is downloaded, verify: (a) whether `.dat` axis 0 is in presentation order (`Trial`) vs. canonical `Experiment_id` order by matching `.dat["labels"]` against `participant_ratings.csv`, and (b) that `_RestrictedDeapUnpickler`'s global allowlist deserializes real QMUL Python 2 `.dat` files without missing globals. Until confirmed, `DEC-11` requires explicit `participant_ratings.csv` mapping with bijection + rating-match validation.
> 3. **Streamlit `1.68.0` API Check:** Once `uv sync --group ui` installs Streamlit `>=1.57`, verify the bundled `streamlit/.agents/skills/developing-with-streamlit/SKILL.md` references (e.g., `width="stretch"` vs deprecated `use_container_width`) during `build` before finalizing `01_deap_inspector.py`.

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

```text
samav/
├── configs/
│   ├── config.yaml                            # Adds `- dataset: deap` to defaults
│   └── dataset/
│       └── deap.yaml                          # Single source of truth for DEAP channels, SAM cutoff, window/step
├── dvc.yaml                                   # Reproducible `canonicalize_deap` DVC stage
├── .gitignore                                 # Adds `data/raw/`, `data/processed/`, `data/synthetic/`, `*.zip` (keeps `!data/.gitkeep`, `!data/**/*.dvc`)
├── .env.example                               # Adds optional empty placeholders: DEAP_USER, DEAP_PASS, SAMAV_RAW_S3_BUCKET, SAMAV_RAW_KMS_KEY_ARN, SAMAV_AWS_REGION
├── pyproject.toml                             # Adds `samav` script entry point, typer/rich, dev moto[s3], [dependency-groups] ui, mypy overrides
├── .github/workflows/ci.yml                   # Adds `samav data run/verify --synthetic` smoke check + `dvc dag` lint
├── src/samav/
│   ├── errors.py                              # Adds DataIngestionError, DataVerificationError
│   ├── config/
│   │   └── schema.py                          # Adds DatasetChannelSpec, DatasetConfig, `dataset: DatasetConfig | None = None` on SamavConfig
│   ├── cloud/
│   │   ├── __init__.py                        # Re-exports ObjectStoragePort, S3ObjectUploadRequest, ObjectChecksum
│   │   ├── ports.py                           # Adds ObjectStoragePort protocol & S3ObjectUploadRequest DTO
│   │   └── aws_adapter.py                     # Adds AwsObjectStorageAdapter (sole boto3/botocore S3 implementation)
│   ├── cli/
│   │   ├── __init__.py
│   │   └── main.py                            # Unified Typer CLI (`samav data run`, `samav data verify`, `samav ui`)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── schemas.py                         # Strict Pydantic v2 contracts (ManifestRow, ProvenanceManifest, DatasetAuditReport, ChannelMetadata, SubjectRecord, PipelineResult)
│   │   ├── base.py                            # Thin DatasetAdapter protocol (reused by MAHNOB-HCI in P1-S14)
│   │   ├── windowing.py                       # Dataset-agnostic integer-indexed window slicer
│   │   ├── labels.py                          # Locked SAM binarization, neutral masks, 4-quadrant mapping
│   │   ├── concordance.py                     # Evaluation-only LOSO median consensus calculator
│   │   ├── verifier.py                        # Schema, NaN/Inf/flatline, shape, count & DVC audit engine
│   │   ├── pipeline.py                        # End-to-end orchestrator (onboard -> build -> verify -> MLflow)
│   │   └── adapters/
│   │       ├── __init__.py
│   │       ├── deap.py                        # DEAP .zip/.dat restricted parser, channel slicer, S3 onboarder
│   │       └── deap_synthetic.py              # Deterministic realistic synthetic DEAP generator (dev & CI)
│   └── ui/
│       ├── __init__.py
│       ├── app.py                             # SAMAV Workbench Streamlit entry point
│       └── pages/
│           └── 01_deap_inspector.py           # P1-S03 Health, Pipeline Trigger, Labels/Concordance & Waveform UI
└── tests/
    ├── test_boundaries.py                     # Extends layer DAG & runtime isolation checks for `samav.data`, `samav.cli`, `samav.ui`
    ├── test_repo_hygiene.py                   # Updates `.env.example` keys & `.gitignore` sandbox assertions
    ├── test_deap_ingest.py                    # Zip/checksum/provenance/security/moto-S3 idempotent onboarding tests
    ├── test_deap_canonical.py                 # 4-subject synthetic canonicalization, windowing, labels, concordance, verifier tests
    └── test_cli_verify.py                     # End-to-end CLI tests (`samav data run/verify --synthetic`)
```

### 3.2 Layer Dependency DAG (Enforced by `tests/test_boundaries.py`)

```text
samav.errors  (stdlib only)
    ↑
samav.config.schema  (pydantic, stdlib — NO hydra, NO boto3, NO mlflow, NO pyarrow)
    ↑
samav.data.schemas, samav.data.base, samav.data.windowing, samav.data.labels, samav.data.concordance
    ↑                    (pydantic, numpy, stdlib — NO hydra, NO boto3, NO mlflow, NO streamlit)
samav.data.verifier, samav.data.adapters.deap_synthetic, samav.data.adapters.deap
    ↑                    (adds pyarrow, samav.cloud.ports — NO boto3, NO mlflow, NO streamlit)
samav.data.pipeline
    ↑                    (orchestrates adapters + verifier + samav.tracking.mlflow_client + lazy AwsObjectStorageAdapter)
samav.cli.main           (typer, rich, samav.config.loader, samav.data.pipeline, samav.data.verifier)
samav.ui.*               (streamlit, plotly, samav.config.loader, samav.data.* — NEVER imported by core or CLI top-level)
```

Boundary-test updates in `tests/test_boundaries.py`:
- `samav.data.schemas`, `samav.data.base`, `samav.data.windowing`, `samav.data.labels`, `samav.data.concordance`, `samav.data.verifier`, and `samav.data.adapters.*` MUST NOT import `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`, `scripts`, or `tests`.
- `samav.data.*` and `samav.cli.*` MUST NOT import `streamlit` or `plotly`.
- `src/` and `scripts/` still permit `boto3`/`botocore` **only** in `src/samav/cloud/aws_adapter.py`; `tests/test_deap_ingest.py` is explicitly allowlisted solely for `moto` bucket setup.
- Subprocess runtime isolation probe confirms `import samav.data.schemas, samav.data.base, samav.data.windowing, samav.data.labels, samav.data.concordance` never loads `hydra`, `boto3`, `mlflow`, `streamlit`, or `plotly`.

---

## 4. Configuration & Explicit Data Contracts

### 4.1 Hydra Dataset Configuration (`configs/dataset/deap.yaml`)

Single source of truth for all DEAP parameters, paths, and operational/security bounds (no hardcoded limits in Python):

```yaml
name: deap
version: v1
sample_rate_hz: 128
expected_subjects: 32
min_synthetic_subjects: 2
max_synthetic_subjects: 32
expected_trials_per_subject: 40
expected_samples_per_trial: 8064
baseline_sec: 3
trial_sec: 60
window_sec: 30
step_sec: 10
sam_min: 1.0
sam_max: 9.0
sam_cutoff: 5.0
sam_high_inclusive: true
neutral_band_low: 4.5
neutral_band_high: 5.5
flatline_std_epsilon: 1.0e-12
require_stimulus_mapping: true
ratings_match_atol: 1.0e-4
raw_subdir: raw/deap
processed_subdir: processed/deap
synthetic_raw_subdir: synthetic/raw/deap
synthetic_processed_subdir: synthetic/processed/deap
raw_s3_prefix: deap/raw/v1
max_zip_members: 64
max_zip_member_bytes: 209715200       # 200 MiB (each .dat is ~103 MB float64)
max_zip_total_bytes: 4294967296       # 4 GiB total uncompressed / upload cap
max_manifest_bytes: 2097152           # 2 MiB parquet size cap
download_timeout_seconds: 60
dvc_status_timeout_seconds: 15
terraform_timeout_seconds: 30
lock_timeout_seconds: 10
stale_lock_ttl_seconds: 3600
ui_waveform_cache_entries: 4
allowed_download_hosts:
  - www.eecs.qmul.ac.uk
  - eecs.qmul.ac.uk
channels:
  - { raw_index: 0, name: Fp1, modality: eeg }
  - { raw_index: 1, name: AF3, modality: eeg }
  - { raw_index: 2, name: F3, modality: eeg }
  - { raw_index: 3, name: F7, modality: eeg }
  - { raw_index: 4, name: FC5, modality: eeg }
  - { raw_index: 5, name: FC1, modality: eeg }
  - { raw_index: 6, name: C3, modality: eeg }
  - { raw_index: 7, name: T7, modality: eeg }
  - { raw_index: 8, name: CP5, modality: eeg }
  - { raw_index: 9, name: CP1, modality: eeg }
  - { raw_index: 10, name: P3, modality: eeg }
  - { raw_index: 11, name: P7, modality: eeg }
  - { raw_index: 12, name: PO3, modality: eeg }
  - { raw_index: 13, name: O1, modality: eeg }
  - { raw_index: 14, name: Oz, modality: eeg }
  - { raw_index: 15, name: Pz, modality: eeg }
  - { raw_index: 16, name: Fp2, modality: eeg }
  - { raw_index: 17, name: AF4, modality: eeg }
  - { raw_index: 18, name: Fz, modality: eeg }
  - { raw_index: 19, name: F4, modality: eeg }
  - { raw_index: 20, name: F8, modality: eeg }
  - { raw_index: 21, name: FC6, modality: eeg }
  - { raw_index: 22, name: FC2, modality: eeg }
  - { raw_index: 23, name: Cz, modality: eeg }
  - { raw_index: 24, name: C4, modality: eeg }
  - { raw_index: 25, name: T8, modality: eeg }
  - { raw_index: 26, name: CP6, modality: eeg }
  - { raw_index: 27, name: CP2, modality: eeg }
  - { raw_index: 28, name: P4, modality: eeg }
  - { raw_index: 29, name: P8, modality: eeg }
  - { raw_index: 30, name: PO4, modality: eeg }
  - { raw_index: 31, name: O2, modality: eeg }
  - { raw_index: 36, name: EDA, modality: eda }
  - { raw_index: 38, name: PPG, modality: ppg }
```

`DatasetConfig` in `src/samav/config/schema.py` validates:
- Strict Pydantic v2 (`strict=True`, `extra="forbid"`, `frozen=True`).
- **OmegaConf `list` → immutable `tuple` compatibility:** `OmegaConf.to_container()` produces Python `list` instances, which Pydantic v2 `strict=True` rejects for bare `tuple` annotations. `channels` and `allowed_download_hosts` use an explicit `Annotated[tuple[...], BeforeValidator(_strict_sequence_to_tuple)]` that accepts only `list` or `tuple` (rejecting strings/mappings) and converts to an immutable `tuple`, verified end-to-end via `load_config()`.
- `baseline_sec + trial_sec == expected_samples_per_trial // sample_rate_hz` and `expected_samples_per_trial % sample_rate_hz == 0`.
- `window_sec <= trial_sec`, `step_sec >= 1`, `(trial_sec - window_sec) % step_sec == 0`.
- `2 <= min_synthetic_subjects <= max_synthetic_subjects <= expected_subjects`.
- `sam_min < neutral_band_low <= sam_cutoff <= neutral_band_high < sam_max`; `ratings_match_atol > 0`.
- Positive bounded operational limits: `max_zip_members >= 1`, `max_zip_member_bytes >= 1`, `max_zip_total_bytes >= max_zip_member_bytes`, `max_manifest_bytes >= 1024`, timeouts `>= 1`, `stale_lock_ttl_seconds >= lock_timeout_seconds`, `ui_waveform_cache_entries >= 1`.
- `raw_subdir`, `processed_subdir`, `synthetic_raw_subdir`, `synthetic_processed_subdir`, and `raw_s3_prefix`: safe relative POSIX paths (no leading `/`, no `..`, no control chars), with synthetic subdirs distinct from real subdirs.
- `channels`: non-empty, unique `raw_index`, unique `name`, `modality in {"eeg", "eda", "ppg"}`.
- `allowed_download_hosts`: non-empty lowercase hostnames without scheme/path/whitespace.

### 4.2 Canonical Signal Archive (`signals/s01.npz`–`s32.npz`)

| Key | Dtype | Shape | Semantics |
| :--- | :--- | :--- | :--- |
| `signals` | `float32` | `(40, 34, 8064)` | Raw physical units (no scaling). Axis 0: `trial_idx` (`0..39`, matching raw `.dat` trial order; `manifest.parquet` maps `(subject_id, trial_idx) -> stimulus_id` via `participant_ratings.csv`). Axis 1: 34 channels (`0..31` EEG $\mu\text{V}$, `32` EDA $\Omega$, `33` PPG ADC). Axis 2: `[0:384]` = 3 s pre-trial baseline, `[384:8064]` = 60 s stimulus trial. |
| `channel_names` | `<U16` | `(34,)` | Ordered channel names matching `deap.yaml`. |
| `channel_modalities` | `<U8` | `(34,)` | Ordered modality tags (`"eeg"`, `"eda"`, `"ppg"`). |
| `sample_rate_hz` | `int32` | `()` | `128`. |
| `baseline_end_sample` | `int32` | `()` | `384`. |

### 4.3 Tabular Manifest (`manifest.parquet`)

Deterministic row ordering: sorted ascending by `(subject_id, trial_idx, window_idx)`.
`window_id` is assigned contiguously `0 .. (N - 1)`. For full DEAP (`32 × 40 × 4`), `N = 5,120` rows; compressed with `zstd`, size is `< 200 KB` (well under the `< 2 MB` cap).

| # | Column | PyArrow Type | Nullable | Domain / Semantics |
| :-: | :--- | :--- | :-: | :--- |
| 1 | `window_id` | `int64` | No | Unique primary key `0 .. N-1`. |
| 2 | `dataset` | `string` | No | `"deap"`. |
| 3 | `subject_id` | `string` | No | `"s01"`–`"s32"` (`^s[0-9]{2}$`). |
| 4 | `stimulus_id` | `int32` | No | Canonical DEAP `Experiment_id` (`1`–`40`). |
| 5 | `trial_idx` | `int32` | No | Zero-based index into `.npz` axis 0 (`0`–`39`). |
| 6 | `window_idx` | `int32` | No | Zero-based window index within trial (`0`–`3`). |
| 7 | `signal_path` | `string` | No | POSIX relative path from dataset root (e.g., `"signals/s01.npz"`). |
| 8 | `start_sample` | `int32` | No | Inclusive start sample (`384, 1664, 2944, 4224`). |
| 9 | `end_sample` | `int32` | No | Exclusive end sample (`4224, 5504, 6784, 8064`). |
| 10 | `baseline_end_sample` | `int32` | No | Exclusive end of 3 s pre-trial baseline (`384`). |
| 11 | `sample_rate_hz` | `int32` | No | `128`. |
| 12 | `valence_raw` | `float32` | No | Raw SAM Valence rating in `[1.0, 9.0]`. |
| 13 | `arousal_raw` | `float32` | No | Raw SAM Arousal rating in `[1.0, 9.0]`. |
| 14 | `dominance_raw` | `float32` | No | Raw SAM Dominance rating in `[1.0, 9.0]`. |
| 15 | `liking_raw` | `float32` | No | Raw SAM Liking rating in `[1.0, 9.0]`. |
| 16 | `valence_bin` | `int8` | No | `1` if `valence_raw >= 5.0` (when `sam_high_inclusive=True`) else `0`. |
| 17 | `arousal_bin` | `int8` | No | `1` if `arousal_raw >= 5.0` (when `sam_high_inclusive=True`) else `0`. |
| 18 | `quadrant` | `string` | No | `"HAHV"` (`1,1`), `"HALV"` (`0,1`), `"LAHV"` (`1,0`), `"LALV"` (`0,0`). |
| 19 | `is_neutral_valence` | `bool_` | No | `4.5 <= valence_raw <= 5.5` (non-destructive mask). |
| 20 | `is_neutral_arousal` | `bool_` | No | `4.5 <= arousal_raw <= 5.5` (non-destructive mask). |
| 21 | `is_valid_signal` | `bool_` | No | `True` iff baseline `[0:384]` and window `[start:end]` have 0 NaN/Inf and 0 flatline channels. |
| 22 | `audit_consensus_valence` | `float32` | No | **Evaluation-only (subset-dependent):** LOSO median of `float32` `valence_raw` over the other $N-1$ subjects for `stimulus_id`. |
| 23 | `audit_consensus_arousal` | `float32` | No | **Evaluation-only (subset-dependent):** LOSO median of `float32` `arousal_raw` over the other $N-1$ subjects for `stimulus_id`. |
| 24 | `audit_consensus_quadrant` | `string` | No | **Evaluation-only (subset-dependent):** Quadrant derived by applying locked `5.0` cutoff to `(audit_consensus_valence, audit_consensus_arousal)`. |
| 25 | `audit_is_concordant` | `bool_` | No | **Evaluation-only (subset-dependent):** `quadrant == audit_consensus_quadrant`. |
| 26 | `audit_consensus_agreement_ratio` | `float32` | No | **Evaluation-only (subset-dependent):** Fraction in `[0.0, 1.0]` of the other $N-1$ subjects whose individual `quadrant == audit_consensus_quadrant`. |

**Precision & subset-dependence invariants:**
- `valence_raw`, `arousal_raw`, `dominance_raw`, and `liking_raw` are cast to `np.float32` **before** computing `valence_bin`, `arousal_bin`, `quadrant`, `is_neutral_*`, and `audit_*` fields, eliminating float64→float32 boundary drift (e.g., `4.9999999` rounding to `5.0`).
- All five `audit_*` fields are computed over the active subject set ($N$ subjects) and carry `evaluation_only` + `subset_dependent` field metadata in `ManifestRow` (values for `--subjects 4` intentionally differ from full 32-subject runs).
- Every column in `MANIFEST_ARROW_SCHEMA` is mirrored in `ManifestRow` (Pydantic v2) and guarded by a contract drift test verifying exact column names, order, and `audit_` prefix coverage.

### 4.4 `provenance.json` & `audit_report.json` Schemas

- **`ProvenanceManifest`** (`data/raw/deap/provenance.json` for real DEAP; `data/synthetic/raw/deap/provenance.json` for synthetic):
  - `schema_version: Literal["1.0"]`
  - `dataset: str`, `version: str`
  - `onboarded_at_utc: str` (ISO-8601 UTC, injectable clock for deterministic tests)
  - `source_type: Literal["local_zip", "auth_url", "synthetic"]`
  - `source_label: str` (sanitized filename or host+path — never credentials)
  - `stimulus_mapping_mode: Literal["ratings_csv", "identity_override"]`
  - `file_count: int` (count of `.dat` subject files; `2 <= file_count <= 32`)
  - `files: dict[str, str]` (sorted `{filename: sha256_hex}`, including `s01.dat`..`sNN.dat` and `participant_ratings.csv` when present)
  - `s3_uri: str | None`
- **`DatasetAuditReport`** (`data/processed/deap/audit_report.json` for real DEAP; `data/synthetic/processed/deap/audit_report.json` for synthetic):
  - `schema_version: Literal["1.0"]`
  - `dataset: str`, `version: str`, `source_type: Literal["local_zip", "auth_url", "synthetic"]`
  - `generated_at_utc: str`, `git_sha: str`, `config_hash: str` (reused from `samav.utils.provenance`)
  - `expected_subjects: int`, `actual_subjects: int`
  - `expected_windows: int`, `actual_windows: int`
  - `manifest_bytes: int`, `schema_valid: bool`
  - `nan_inf_count: int`, `flatline_channel_count: int`, `invalid_signal_windows: int`
  - `quadrant_counts: dict[Quadrant, int]`
  - `neutral_valence_count: int`, `neutral_arousal_count: int`
  - `neutral_valence_ratio: float`, `neutral_arousal_ratio: float`
  - `concordant_window_count: int`, `concordant_ratio: float`
  - `dvc_status: Literal["synced", "modified", "untracked", "unavailable", "skipped"]`
  - `s3_raw_sync_status: Literal["synced", "skipped", "dry_run"]`
  - `passed: bool`
  - `errors: tuple[str, ...]`, `warnings: tuple[str, ...]`
    - `warnings` records non-fatal advisories (e.g., synthetic mode active, stale lock recovered, `dvc` unavailable/skipped, or invalid signal windows tolerated under `allow_invalid_windows=True`).

---

## 5. Module Signatures & Core Algorithms

### 5.1 Thin Dataset Adapter Contract (`src/samav/data/base.py`)

```python
class DatasetAdapter(Protocol):
    """Dataset-agnostic ingestion & loading boundary (reused by MAHNOB-HCI in P1-S14)."""

    def onboard(
        self,
        source_path: Path | None,
        s3_uri: str | None,
        *,
        dry_run: bool = False,
    ) -> ProvenanceManifest: ...

    def load_subject(self, subject_id: str) -> SubjectRecord: ...

    def channel_metadata(self) -> ChannelMetadata: ...
```

- `SubjectRecord` (strict dataclass/container holding `subject_id: str`, `signals: NDArray[np.float32]` of shape `(trials, channels, samples)`, `ratings: tuple[TrialRating, ...]` where `TrialRating` is a Pydantic v2 model with `trial_idx`, `stimulus_id`, `valence`, `arousal`, `dominance`, `liking`).
- `ChannelMetadata` (strict Pydantic v2 model holding `names: tuple[str, ...]`, `modalities: tuple[Modality, ...]`, `sample_rate_hz: int`, `baseline_end_sample: int`).

### 5.2 Dataset-Agnostic Core Modules (`src/samav/data/`)

- **`windowing.py`**:
  - `compute_window_slices(total_samples: int, baseline_end_sample: int, sample_rate_hz: int, window_sec: int, step_sec: int) -> tuple[WindowSlice, ...]`
  - Pure function; validates bounds (`total_samples > baseline_end_sample`, `window_samples <= trial_samples`, positive `step_samples`) and returns `(window_idx, start_sample, end_sample)` tuples. For DEAP: `(0, 384, 4224)`, `(1, 1664, 5504)`, `(2, 2944, 6784)`, `(3, 4224, 8064)`.
- **`labels.py`**:
  - `map_sam_labels(valence: float, arousal: float, *, cutoff: float, high_inclusive: bool, neutral_low: float, neutral_high: float, sam_min: float, sam_max: float) -> MappedSamLabels`
  - Rejects non-finite or out-of-range `[sam_min, sam_max]` ratings (`DataVerificationError`).
  - Casts `valence` and `arousal` to `np.float32` **before** applying `cutoff`, `high_inclusive`, and `[neutral_low, neutral_high]` so stored `float32` columns and derived fields (`valence_bin`, `arousal_bin`, `quadrant`, `is_neutral_valence`, `is_neutral_arousal`) never drift at rounding boundaries (e.g., `4.9999999` → `5.0`).
- **`concordance.py`**:
  - `compute_loso_concordance(trial_rows: Sequence[TrialLabelInput], *, cutoff: float, high_inclusive: bool) -> dict[tuple[str, int], ConcordanceMetrics]`
  - Requires at least 2 distinct subjects per `stimulus_id` (`DataVerificationError` otherwise).
  - Groups by `stimulus_id`; for each `(subject_id, stimulus_id)`, computes `np.median` over the other $N-1$ subjects' `float32` `valence_raw` and `arousal_raw`, applies `cutoff` + `high_inclusive` to obtain `audit_consensus_quadrant`, and computes `audit_consensus_agreement_ratio` = `(count of peers with peer.quadrant == consensus_quadrant) / (N - 1)`.
- **`verifier.py`**:
  - `verify_dataset(processed_dir: Path, dataset_cfg: DatasetConfig, *, strict_full: bool = False, allow_invalid_windows: bool = False, check_dvc: bool = True, git_sha: str | None = None, config_hash: str | None = None, now_utc: Callable[[], str] | None = None) -> DatasetAuditReport`
  - Read-only, self-contained verification (no dependency on `raw_dir/provenance.json`, so fresh clones after `dvc pull` of processed-only outputs succeed):
    1. Reads `manifest.parquet` via `pyarrow.parquet`, checks exact schema (`MANIFEST_ARROW_SCHEMA`) and file size `<= dataset_cfg.max_manifest_bytes`.
    2. Reads `source_type` and `expected_subjects` from existing `audit_report.json` in `processed_dir` (falling back to `"local_zip"` / `dataset_cfg.expected_subjects` if absent or when `strict_full=True`). Enforces `32/32` subjects for real DEAP or `strict_full=True`, and `expected_subjects` in `[min_synthetic_subjects, max_synthetic_subjects]` for `source_type == "synthetic"`.
    3. Validates every row against `ManifestRow` (strict Pydantic v2), checks contiguous unique `window_id`, `baseline_end_sample == 384`, `stimulus_id` bijection `1..40` per subject, non-destructive row count (`actual_subjects * 40 * 4`), and **recomputes** derived SAM label fields (`valence_bin`, `arousal_bin`, `quadrant`, `is_neutral_*`) from stored `float32` ratings to confirm zero drift.
    4. Validates every `signal_path` against `^signals/s[0-9]{2}\.npz$`, rejects symlinks, and confirms `(processed_dir / signal_path).resolve().is_relative_to(processed_dir.resolve())`. Loads each `.npz` with `np.load(..., allow_pickle=False)` and checks shape `(40, 34, 8064)`, dtype `float32`, NaN/Inf count, flatline channel count (`std <= flatline_std_epsilon`), and exact agreement with `is_valid_signal`.
    5. **Invalid-window semantics:** Counts `invalid_signal_windows`, `nan_inf_count`, and `flatline_channel_count`. Any `is_valid_signal` mismatch always fails `passed=False`. By default (`allow_invalid_windows=False`), `invalid_signal_windows > 0` records an error and fails `passed=False`; when `allow_invalid_windows=True`, non-destructive masked windows emit a `warnings` entry and remain `passed=True` if all `is_valid_signal` flags are accurate.
    6. Optionally checks DVC status via bounded subprocess `dvc status` (`timeout=dataset_cfg.dvc_status_timeout_seconds`; gracefully reports `"unavailable"` with a warning when `dvc` is not installed in headless/core environments or `"skipped"` when `check_dvc=False`).
    7. Reuses `get_git_sha` from `samav.utils.provenance` when `git_sha` is not supplied.
- **`adapters/deap.py`**:
  - Implements `DatasetAdapter`.
  - **Zip Extraction Security:** Validates every `ZipInfo` member before extraction using `dataset_cfg` bounds: rejects absolute paths, `..` traversal, symlinks, unexpected extensions (only `.dat` and `participant_ratings.csv`), member count `> dataset_cfg.max_zip_members`, uncompressed member size `> dataset_cfg.max_zip_member_bytes`, and total uncompressed size `> dataset_cfg.max_zip_total_bytes`. Matches `s01.dat`–`s32.dat` (and optional `participant_ratings.csv`) whether flat or inside a single top-level directory (`data_preprocessed_python/s01.dat`).
  - **Stimulus Mapping (`DEC-11`):** Ingests `participant_ratings.csv` (from zip, `raw_dir`, or explicit `--ratings-csv`), computes its SHA-256 into `provenance.json`, maps `(subject_id, trial_idx) -> stimulus_id` (`Experiment_id`), verifies a strict bijection over `1..40` per subject, and cross-checks SAM ratings against `.dat["labels"]` within `dataset_cfg.ratings_match_atol`. Raises `DataIngestionError` if missing (when `dataset_cfg.require_stimulus_mapping=True`) or non-bijective/mismatched.
  - **Authenticated URL Download Security:** Enforces `https://` scheme, rejects embedded userinfo credentials (`parsed.username is not None or parsed.password is not None or "@" in parsed.netloc`), and checks `hostname in dataset_cfg.allowed_download_hosts`; uses a custom `urllib.request.HTTPRedirectHandler` that re-validates every redirect target against `https://`, no userinfo, and `allowed_download_hosts`; reads `DEAP_USER` / `DEAP_PASS` from env (never CLI args, never logged); enforces `timeout=dataset_cfg.download_timeout_seconds` and `max_bytes=dataset_cfg.max_zip_total_bytes` streaming cap.
  - **Restricted Pickle Loader:** `_RestrictedDeapUnpickler(fp, encoding="latin1")` subclassing `pickle.Unpickler` allowlists only `("numpy.core.multiarray", "_reconstruct")`, `("numpy._core.multiarray", "_reconstruct")`, `("numpy", "ndarray")`, `("numpy", "dtype")`, `("_codecs", "encode")`, `("builtins", "bytearray")`, `("builtins", "bytes")`. Rejects any other global with `DataIngestionError`.
  - **Idempotent S3 Sync:** For each `.dat` file, `participant_ratings.csv` (if present), and `provenance.json`, calls `storage_port.head_object_sha256(bucket, key, region=region)`. Skips upload if remote `sha256` metadata equals local SHA-256; otherwise calls `storage_port.upload_object_kms(...)` (implemented in `AwsObjectStorageAdapter` via boto3 managed `upload_file` for automatic multipart upload of ~103 MB files / ~3 GB total, enforcing `max_zip_total_bytes` size cap, `ServerSideEncryption="aws:kms"`, `SSEKMSKeyId=kms_key_arn`, and `Metadata={"sha256": digest}`).
- **`adapters/deap_synthetic.py`**:
  - Deterministic generator seeded from `SamavConfig.seed` (`np.random.default_rng(seed)`).
  - Generates `N` subjects (`min_synthetic_subjects <= N <= max_synthetic_subjects`, default `32`, or `--subjects 4` for fast CI smoke tests) with realistic physiological frequency profiles:
    - 32-ch EEG: alpha (10 Hz) + beta (20 Hz) + pink-like noise in `[-50, +50]` $\mu\text{V}$ (distinct baseline vs stimulus modulation).
    - EDA: slow tonic drift + phasic SCR bumps in `[1e4, 5e5]` $\Omega$.
    - PPG: ~1.1 Hz (66 bpm) pulsatile waveform with dicrotic notch + small noise.
  - Generates continuous SAM ratings in `[1.0, 9.0]` spanning all 4 quadrants (`HAHV`, `HALV`, `LAHV`, `LALV`), including realistic neutral-band `[4.5, 5.5]` trials, concordant and discordant subject-stimulus pairs, and a deterministic per-subject shuffled `Experiment_id` (`1..40`) presentation order.
  - Writes real-shaped `.dat` pickles (`protocol=2` compatible) + matching `participant_ratings.csv` into the isolated synthetic raw root (`data/synthetic/raw/deap/`, with `provenance.json` `source_type="synthetic"`), exercising the exact same onboarding, stimulus mapping, and canonicalization path as real DEAP without touching `data/raw/deap/` or `data/processed/deap/`.
- **`pipeline.py`**:
  - `run_deap_pipeline(request: DeapPipelineRequest, *, storage_port: ObjectStoragePort | None = None, tracking_backend: TrackingBackend | None = None, clock: Callable[[], str] | None = None) -> DeapPipelineResult`
  - Steps:
    1. **Cross-platform lock & source-type guard:** Acquire `<processed_dir>/.pipeline.lock` using atomic `os.open(..., os.O_CREAT | os.O_EXCL | os.O_WRONLY)` writing `{pid, created_at_utc, host}`. Retry with backoff up to `dataset_cfg.lock_timeout_seconds`; recover stale lock only if older than `dataset_cfg.stale_lock_ttl_seconds` (or dead same-host PID) with a warning; otherwise raise `DataIngestionError`. Check existing `audit_report.json` / `provenance.json` and refuse overwriting a different `source_type` unless `request.allow_source_type_change=True`.
    2. **Provenance reuse (`samav.utils.provenance`):** Resolve `git_sha = get_git_sha()`, `config_hash = hash_config(config)` (and `is_git_dirty()`). Never reimplement git or config hashing.
    3. **Step 0 — Onboard:** (`synthetic` → `data/synthetic/raw/deap`, or `local_zip` / `auth_url` / `raw_dir` → `data/raw/deap`) → `provenance.json` + optional idempotent SSE-KMS S3 sync (cloud resolution via bounded `terraform output -json` subprocess with `timeout=dataset_cfg.terraform_timeout_seconds`).
    4. **Step 1 — Streaming Build into Staging Dir:** Create sibling staging dir `<processed_dir>/.staging-<uuid>/signals/`. Stream subjects `s01..sNN` one at a time (load `.dat` → map `stimulus_id` → slice 34 ch → cast `float32` → validate NaN/Inf/flatline → write staging `signals/sXX.npz` → free array).
    5. **Step 2 — Manifest & Staging Verification:** Compute windows, `float32`-derived SAM labels, neutral masks, and LOSO median concordance → write staging `manifest.parquet` via PyArrow → run `verify_dataset(...)` on staging dir → write staging `audit_report.json` (recording `git_sha`, `config_hash`, `source_type`, `expected_subjects`).
    6. **Step 3 — Atomic Swap & Post-Swap Cleanup:** Atomically `os.replace` staged `signals/sXX.npz` into `<processed_dir>/signals/`, then atomically `os.replace` `manifest.parquet` and `audit_report.json` **last** (so concurrent readers never see a manifest pointing to missing `.npz` files). Remove stale `signals/s*.npz` outside the active subject set **after** the swap, and remove the staging directory + lockfile in `finally`.
    7. **Step 4 — MLflow Audit Logging:** If `not skip_cloud` and `config.tracking is not None`: call `samav.tracking.mlflow_client.mlflow_run(...)` using non-reserved tags (`dataset_name`, `dataset_version`, `dataset_source_type` — avoiding `RESERVED_PROVENANCE_TAGS = {"env", "git_sha", "git_dirty", "config_hash", "phase", "release"}` in `mlflow_client.py` L36). Log window/quadrant/neutral/concordance metrics and `audit_report.json` artifact. *(Build note: extend `_flatten_mapping` in `mlflow_client.py` to deterministically serialize list/tuple config fields—such as `dataset.channels` and `dataset.allowed_download_hosts`—so `mlflow_run` handles `DatasetConfig` cleanly.)*

### 5.3 Unified `samav` CLI (`src/samav/cli/main.py`)

Registered in `pyproject.toml`:
```toml
[project.scripts]
samav = "samav.cli.main:app"
```

Commands:
1. **`samav data run deap`**
   - Options: `--source PATH` (local `.zip`), `--source-url URL` (uses `DEAP_USER`/`DEAP_PASS` env), `--raw-dir PATH` (default: `<data_dir>/<dataset.raw_subdir>`, i.e., `data/raw/deap`, when no other source flag is set), `--ratings-csv PATH` (optional explicit `participant_ratings.csv`), `--synthetic` (bool; switches default roots to `<data_dir>/<dataset.synthetic_raw_subdir>` and `<data_dir>/<dataset.synthetic_processed_subdir>`), `--subjects INT` (default `32`, validated against `[dataset.min_synthetic_subjects, dataset.max_synthetic_subjects]`, only with `--synthetic`), `--allow-source-type-change` (bool), `--allow-invalid-windows` (bool), `--skip-cloud` (bool), `--dry-run` (bool), `--raw-bucket STR`, `--kms-key-arn STR`, `--region STR`, `--config-dir PATH`, `--data-dir PATH`.
   - Prints structured Rich progress & summary table; exits `0` on pass, `1` on `SamavError` (including locked pipeline) or failed verification.
2. **`samav data verify deap`**
   - Options: `--data-dir PATH`, `--processed-dir PATH` (explicit override), `--synthetic` (bool; targets `<data_dir>/<dataset.synthetic_processed_subdir>`), `--config-dir PATH`, `--strict-full` (bool, force 32/32 even on synthetic), `--allow-invalid-windows` (bool), `--skip-dvc` (bool), `--format text|json`.
   - Read-only; prints Rich verification table (or JSON); exits `0` if `report.passed`, `1` otherwise.
3. **`samav ui`**
   - Options: `--port INT` (default `8501`), `--host STR` (default `127.0.0.1`, loopback-only by default).
   - Checks `importlib.util.find_spec("streamlit")`; if missing, prints clear message (`UI dependencies not installed. Run: uv sync --group ui`) and exits `1`.
   - Sets `SAMAV_UI_HOST=<host>` in the child environment and launches `sys.executable -m streamlit run <path/to/src/samav/ui/app.py> --server.address <host> --server.port <port>`.

### 5.4 SAMAV Workbench UI (`src/samav/ui/app.py` & `pages/01_deap_inspector.py`)

- **Zero business logic:** Reads `manifest.parquet`, `audit_report.json`, and `signals/sXX.npz` exclusively via `samav.data` helpers (`load_manifest_table`, `load_audit_report`, `load_subject_signals`, `run_deap_pipeline`), which enforce `signal_path` regex/containment and `np.load(..., allow_pickle=False)`.
- **Local-path & locked-state security:**
  - The local `.zip` path text input is enabled **only** when `SAMAV_UI_HOST` is a loopback address (`127.0.0.1`, `localhost`, `::1`) and validates that resolved paths stay within the configured workspace/data root (`paths.root_dir` / `paths.data_dir`); when bound to a non-loopback host, arbitrary local path input is disabled.
  - If `run_deap_pipeline(...)` raises a locked `DataIngestionError`, the UI displays a clear `st.warning` banner without crashing and continues rendering the last committed `manifest.parquet` / `audit_report.json`.
- **UI State Lifecycle:**
  1. **Initialize durable state** before reading: `st.session_state.setdefault("deap_last_error", None)`, `st.session_state.setdefault("deap_last_banner", None)`.
  2. **Process sidebar actions first** (before rendering main body): Dataset scope selector (`Real DEAP` vs `Synthetic DEAP`), local `.zip` path input (loopback-only) OR `Synthetic Mode` (`subjects` slider `[min_synthetic_subjects, max_synthetic_subjects]`) + `Skip Cloud` toggle (default `True` in synthetic mode) + **Run Canonicalization** button. Clicking the button clears `deap_last_error`, executes `run_deap_pipeline(...)` inside `st.status(...)`, clears `@st.cache_data` caches, and updates `deap_last_banner` or `deap_last_error`.
  3. **Render main content:**
     - **Status Banner & 5 Health Cards:** Subjects (`actual/expected`), Windows (`actual/expected`), Schema Valid, Zero NaNs/Flatlines, DVC/S3 Sync.
     - **Tab 1 — Label & Concordance Audit:**
       - Interactive Plotly Valence–Arousal scatter plot with locked `5.0` cutoff lines and shaded `[4.5, 5.5]` neutral band.
       - 4-Quadrant class-balance bar chart with an interactive toggle: *"Preview excluding neutral-band rows"* (non-destructive view filter).
       - Concordant vs. Discordant breakdown table aggregated by `stimulus_id` (`1..40`).
     - **Tab 2 — Waveform Sanity Inspector:**
       - Selectors for `subject_id`, `stimulus_id`, and `window_idx` (`0..3`).
       - Cached loader (`@st.cache_data(max_entries=dataset_cfg.ui_waveform_cache_entries)`) reads ONLY the selected subject's `.npz`.
       - Plots 3 s pre-trial baseline (`[0:384]`, shaded) alongside the selected 30 s trial window (`[start:end]`) for `Fp1`, `Fp2`, `Cz`, `PPG`, and `EDA`.
- **XSS / Escaping Safety:** Never pass untrusted paths, errors, or dataset strings into `unsafe_allow_html=True`; use native Streamlit text/error/metric/dataframe widgets.

---

## 6. MLOps Integration (`dvc.yaml`, MLflow, Hygiene & CI)

- **`dvc.yaml`:**
  ```yaml
  stages:
    canonicalize_deap:
      cmd: uv run samav data run deap --raw-dir data/raw/deap --skip-cloud
      deps:
        - configs/dataset/deap.yaml
        - src/samav/data
        - data/raw/deap
      outs:
        - data/processed/deap
  ```
- **`.gitignore` additions** (preserving all existing `REQUIRED_GITIGNORE_PATTERNS` in `tests/test_repo_hygiene.py`):
  - `data/raw/`
  - `data/processed/`
  - `data/synthetic/`
  - `*.zip`
  - `!data/**/*.dvc`
- **`.env.example` additions** (empty safe placeholders only; mirrored in `tests/test_repo_hygiene.py`):
  - `DEAP_USER=`
  - `DEAP_PASS=`
  - `SAMAV_RAW_S3_BUCKET=`
  - `SAMAV_RAW_KMS_KEY_ARN=`
  - `SAMAV_AWS_REGION=us-east-1`
- **`.github/workflows/ci.yml` additions** (landed in the same `P1-S03` change):
  - In `quality-and-tests` (**after** `uv sync --frozen`, which installs the `samav` console script): add offline synthetic CLI smoke step (isolated under `data/synthetic/`):
    ```yaml
    - name: Run synthetic DEAP canonicalization & verification smoke check
      run: |
        uv run samav data run deap --synthetic --subjects 4 --skip-cloud
        uv run samav data verify deap --synthetic
    ```
  - Note on UI lint/type-checking: `uv run ruff check .` and `uv run mypy` in `quality-and-tests` check `src/samav/ui` (with mypy overrides for optional `streamlit`/`plotly` imports per `DEC-06`); full UI type-checking against installed Streamlit/Plotly packages is run locally with `uv sync --group ui && uv run mypy src/samav/ui`.
  - In `dvc-and-compose-lint`: add `uv run dvc dag` and `uv run dvc status --json` (or `dvc stage list`) to validate `dvc.yaml` stage definitions and dependencies.

---

## 7. Testability & Verification Plan

All tests run 100% offline with zero live AWS credentials or internet access:

1. **`tests/test_deap_ingest.py`:**
   - Unpacking valid local `.zip` (flat and nested directory layouts) with `participant_ratings.csv`, SHA-256 checksum computation, `provenance.json` schema validation with injected deterministic UTC clock.
   - Stimulus mapping negative tests: missing `participant_ratings.csv` (fails when `require_stimulus_mapping=True`), non-bijective `Experiment_id` (duplicate or missing ID), and rating mismatch vs `.dat["labels"]`.
   - Security negative tests: Zip Slip (`../evil.dat`), Zip Bomb (oversized member), malicious pickle payload (`os.system` rejected by `_RestrictedDeapUnpickler`), real-shaped Python 2-style pickle (`protocol=2`, `encoding="latin1"`) round-trip test, non-HTTPS / off-domain / userinfo-credential download URL and off-domain redirect rejection, missing `DEAP_USER`/`DEAP_PASS` clean error without credential leak.
   - Idempotent S3 sync via `moto.mock_aws()` exercising `AwsObjectStorageAdapter` (`upload_file` multipart path): verifies SSE-KMS headers (`aws:kms` + `SSEKMSKeyId`), `sha256` object metadata, size cap enforcement, and zero re-uploads on second identical sync.
   - Zero-Manual-Lookup Terraform output resolution: mocked `terraform output -json` subprocess + CLI override precedence + failure cases (missing binary, timeout, non-zero exit/uninitialized state, invalid JSON, missing output keys).
2. **`tests/test_deap_canonical.py`:**
   - `load_config()` end-to-end test validating `configs/dataset/deap.yaml` (confirming OmegaConf `list` → strict Pydantic `tuple` conversion).
   - 4-subject deterministic synthetic DEAP end-to-end build (under isolated synthetic root with shuffled presentation order): asserts `.npz` shape `(40, 34, 8064)`, dtype `float32`, `baseline_end_sample == 384`, `manifest.parquet` exact PyArrow schema and row count (`4 * 40 * 4 = 640`), contiguous unique `window_id`, `stimulus_id` bijection `1..40` per subject, locked SAM `5.0` cutoff (`4.99 -> 0`, `5.0 -> 1`, and `4.9999999` float32 boundary consistency), neutral-band `[4.5, 5.5]` non-destructive masking, exact LOSO median concordance math and `audit_consensus_agreement_ratio`, and contract-drift test between `MANIFEST_ARROW_SCHEMA` and `ManifestRow`.
   - Atomicity, locking & isolation tests: synthetic vs real root isolation, source-type overwrite refusal without `--allow-source-type-change`, active lock contention error + stale-lock TTL recovery, staging-dir atomic swap + post-swap stale `.npz` cleanup.
   - Negative verification tests: injected `NaN`, `Inf`, flatline channel (strict fail by default vs warn+count under `allow_invalid_windows=True`, plus `is_valid_signal` mismatch always failing), unsafe `signal_path` traversal/symlink rejection, missing subject on real DEAP (`31/32` fails), and processed-only verification without `raw_dir/provenance.json`.
   - Offline MLflow audit logging test using a fake `TrackingBackend` asserting `run_summary.git_sha == audit_report.git_sha`, `run_summary.config_hash == audit_report.config_hash`, non-reserved dataset tags, window/quadrant/concordance metrics, and `audit_report.json` artifact upload.
3. **`tests/test_cli_verify.py`:**
   - Runs `samav data run deap --synthetic --subjects 4 --skip-cloud` followed by `samav data verify deap --synthetic` in an isolated `tmp_path` and asserts exit code `0`, JSON output parsing, and exit code `1` on corrupted manifest/signal or locked pipeline.
   - Tests `samav ui` clean error message when `streamlit` is unavailable (monkeypatched `find_spec`).

### Verbatim Quality Gate Commands (from `.github/workflows/ci.yml` after `P1-S03` CI updates)

```bash
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
uv run samav data run deap --synthetic --subjects 4 --skip-cloud
uv run samav data verify deap --synthetic
```
