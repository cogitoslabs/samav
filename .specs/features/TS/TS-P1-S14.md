---
title: "SAMAV Technical Spec P1-S14: DENS (ds003751) Onboarding, Canonicalization & Alignment"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S14"
version: "1.0"
status: "Design Completed"
date: 2026-12-30
source_fs: ".specs/features/FS/FS-P1-S14.md"
---

# Technical Specification: P1-S14 — DENS (`ds003751`) Onboarding, Canonicalization & Alignment

## 1. Executive Summary & Architectural Fit

This technical specification defines the implementation of **P1-S14**, onboarding and canonicalizing the open **DENS** (*Dataset on Emotion with Naturalistic Stimuli*, OpenNeuro `ds003751`, pinned snapshot `v1.0.6`) under SAMAV's **P1-S03** `DatasetAdapter` protocol and canonical `.npz` + `manifest.parquet` contract.

Key engineering goals verified against the live repository:
- **Zero-rewrite downstream compatibility** across `samav.splits` (`P1-S04`), `samav.embeddings` (`P1-S08`/`P1-S09`), `samav.normalization` (`P1-S10`), `samav.teacher` (`P1-S11`), and `samav.eval` (`P1-S12`), achieved via backward-compatible variable-trial bounds on `DatasetConfig` (`resolved_expected_total_trials`) and `configs/splits/dens.yaml` (`bi_disjoint_folds: 4`).
- **Exact DEAP EEG spatial & temporal alignment**: Whole-recording Common-Average Re-Referencing (CAR) across all `129` EGI HydroCel channels (`E1`–`E129`) to reconstruct non-zero `Cz` from online reference `E129` (`VREF`), continuous-recording `0.5 Hz` order-2 Butterworth SOS high-pass in microvolts (`uV`), anti-aliased `250 -> 128 Hz` polyphase resampling (`up=64, down=125`), exact DEAP `0..31` 10–20 EEG channel ordering (`Luu & Ferree 2005`) + index `32` chest `ECG` (`modality: "ppg"`, `0` EDA channels), and non-overlapping `3 s` (`384`-sample) resting baselines sliced from the `80 s` `base..bend` block.
- **Zero-block offline CPU execution**: Pure-NumPy + stdlib `dens_synthetic.py` generates realistic BIDS fixtures (`E129 = 0.0`, `250 Hz` sample-unit `events.tsv`, stem-matched `beh.tsv`, `80 s` resting baseline) with zero `mne` or `scipy` imports, passing full `data -> splits -> embed {eeg,ppg} -> norm` smoke checks in `< 5 s`.
- **Zero-Manual-Lookup cloud onboarding**: Reuses `resolve_s3_config_from_env_or_terraform()` and `ObjectStoragePort` (`SSE-KMS`) to sync raw BIDS files and `provenance.json` idempotently to `s3://<shared-raw-bucket>/dens/raw/1.0.6/`.

---

## 2. Decision Table (Intentional Deviations, Scope & Cross-Story Hand-Offs)

| ID | Topic | Decision | Rationale / Downstream Impact |
| :--- | :--- | :--- | :--- |
| `DEC-14-01` | Upstream snapshot & subject retention (Locked Option 1A, Updated v0.5) | Pin OpenNeuro `ds003751` `v1.0.6` (`CC0-1.0_ODbL-1.0`); after `scripts/recover_dens_truncated.py` recovers truncated upstream `.fdt` prefixes and drops `sub-mit076:28` + `sub-mit123:1,5` (flatlined ECG), retain **`27` rated subjects** (`1–11` trials/subject, `159` trials / `636` windows across `19` stimuli) and exclude `13` (`6` unrated + `7` unrecoverable). | Verified against live `data/raw/dens` recovered from `ds003751@1.0.6`; guarantees `>= 2` subjects on all `19` stimuli for `compute_loso_concordance()`. |
| `DEC-14-02` | Dedicated `--dry-run` plan model (`DensDryRunPlan`) | `run_dens_pipeline(..., dry_run=True)` returns `DensPipelineResult(dry_run_plan=DensDryRunPlan(...), audit_report=None)` instead of fabricating an empty `DatasetAuditReport`. | Intentional improvement over legacy `DeapPipelineResult` dry-run pattern; matches P1-S08–P1-S13 dry-run discipline. |
| `DEC-14-03` | Pure-NumPy synthetic `.set`/`.fdt` & FFT resampling | `dens_synthetic.py` writes JSON `.set` metadata + raw little-endian `float32` `.fdt` (`132 x N_samples`, `E129 = 0.0`); synthetic runs use pure-NumPy DC detrend + `rfft/irfft` `250 -> 128 Hz` resampling. | Keeps core CPU & CI environments (`uv sync --frozen`) 100% free of `mne`/`scipy` while exercising CAR `Cz` reconstruction, `events.tsv` sample-index parsing, `beh.tsv` stem matching, and baseline slicing. |
| `DEC-14-04` | `splits=dens` & `dataset=<name>` auto-composition in `samav splits` | `splits_generate_cmd` and `splits_verify_cmd` prepend `dataset=<dataset>` and `splits=<dataset>` when matching config files exist and the user did not supply explicit `dataset=` / `splits=` overrides. | Brings `samav splits` into parity with `embed`/`norm`/`teacher`/`eval` (which already compose `dataset=<dataset>`); allows `uv run samav splits generate dens` to use `configs/splits/dens.yaml` (`bi_disjoint_folds=4`) automatically without breaking `deap` (`configs/splits/deap.yaml` does not exist, so `default` remains active). |
| `DEC-14-05` | OpenNeuro GraphQL tree-walk spike & exit gate | Mark live OpenNeuro GraphQL `snapshot(datasetId, tag) { files(tree) }` pagination/URL format as **build-time spike verified (2026-12-30)**. Verified live against `https://openneuro.org/crn/graphql` for `ds003751@1.0.6` (48 root entries and nested `tree` listings with URLs strictly on `openneuro.org` and `s3.amazonaws.com`); `--fetch-openneuro` ships enabled against this contract, while automated tests stay offline using mocked `opener`. | Resolves the build-time GraphQL schema check while preserving offline unit-test determinism via injectable `urllib.request.OpenerDirector`. |
| `DEC-14-06` | `P1-S15` cross-story hand-off | DENS omits `"eda"` from `channel_modalities` and maps chest `ECG` to `"ppg"` (`cardiac_source: "chest_ecg"` in `provenance.json`). Classical baseline adaptation (`nk.ecg_process` + 0-EDA) and cross-dataset Teacher transfer are deferred to `P1-S15`. | Guarantees `samav embed eda dens` fails fast via live `_load_subject_signal_npz()` (`EmbeddingError`). |
| `DEC-14-07` | Zero DEAP `config_hash` drift (`hash_config`) | In `src/samav/utils/provenance.py`, omit the 19 newly added P1-S14 fields on `DatasetConfig` (`18` fields) and `DatasetChannelSpec` (`raw_name`) from the serialized dict inside `hash_config()` whenever they hold their DEAP-preserving default values. | Preserves bit-for-bit identical DEAP `config_hash` digests across `audit`, `baselines`, `compute`, `data`, `embeddings`, `eval`, `normalization`, `splits`, `teacher`, and `tracking` (FS §2.2), while still hashing any non-default DENS field value. |

---

## 3. External Contracts & Provenance Verification

| External System / Format | Verified Contract | Provenance / Status |
| :--- | :--- | :--- |
| **OpenNeuro `ds003751` (`v1.0.6`) BIDS Tree** | `40` `sub-mit*` folders upstream; `6` lack `beh/` (`sub-mit074`, `079`, `080`, `104`, `106`, `107`); `31/40` `.fdt` files are truncated upstream across `v1.0.0`–`v1.0.6` (`7` unrecoverable `< 2.5%` files: `sub-mit054`, `067`, `072`, `111`, `113`, `114`, `116`); `sub-mit123` has `2` flatlined chest-ECG trials (`1`, `5`). After `scripts/recover_dens_truncated.py` + rare-stimulus drop (`sub-mit076:28`), local recovered cohort has **`27` subjects**, `1–11` trials/subject (`159` trials / `636` windows across `19` stimuli); mixed-case tokens (`_task-Emotion_beh.tsv`, `_task-Emotion_eeg.{set,fdt}` vs. `_task-emotion_eeg.json`, `_task-emotion_events.tsv`). | Verified empirically on live OpenNeuro `ds003751` `v1.0.0`–`v1.0.6` GraphQL/S3 HEAD + `samav data verify dens --strict-full`. |
| **DENS EEGLAB `.set` / `.fdt` (`250 Hz`)** | `132` channels (`E1`–`E128`, `E129` `VREF` identically `0.0` `std == 0.0`, `ECG`, `EMG`, `EMG_2`); `mne.io.read_raw_eeglab(..., preload=True, verbose="ERROR")` loads EEG/ECG in Volts (`* 1e6 -> uV`). | Verified on live `sub-mit003_task-Emotion_eeg.{set,fdt}` (`FS-P1-S14` §1.1). |
| **DENS `_events.tsv` & `_beh.tsv`** | `_events.tsv` stores `onset` in **`250 Hz` sample indices** (not seconds); `base` $\rightarrow$ `bend` $\approx 20,000$ samples (`80.0 s`); `trial_type == "stm"` has `label` whose stem (`label.rsplit("_", 1)[0]`) matches `_beh.tsv` `stimuliName.rsplit(".", 1)[0]`; `_beh.tsv` carries `valence`, `arousal`, `dominance` (`1–9`), `liking` (`1–5`). | Verified on live `ds003751` `v1.0.6` (`FS-P1-S14` §1.1, FR-1). |
| **OpenNeuro GraphQL API (`https://openneuro.org/crn/graphql`)** | Public HTTPS GraphQL query for `snapshot(datasetId, tag)` file tree & signed/public S3 URLs on `openneuro.org` / `s3.amazonaws.com`. | **Verified at build time (2026-12-30, `DEC-14-05`)**: live `ds003751@1.0.6` query returned 48 root entries and nested `tree` listings with URLs strictly on `openneuro.org` and `s3.amazonaws.com`. Automated test suites remain offline using mocked `opener`. |
| **Live SAMAV `.npz` & `MANIFEST_ARROW_SCHEMA`** | `.npz` keys `("signals", "channel_names", "channel_modalities", "sample_rate_hz", "baseline_end_sample")`; `signals` contiguous `float32` `(n_trials, 33, 8064)`; `MANIFEST_ARROW_SCHEMA` 26 non-nullable columns, `zstd` Parquet. | Verified against live `src/samav/data/verifier.py` and `src/samav/embeddings/eeg_pipeline.py`. |
| **MLflow Parameter Budget (`MAX_RUN_PARAMS = 384`)** | `_flatten_mapping()` serializes lists/tuples (`channels`, `excluded_subjects`) as 1 JSON param each, truncated at `MAX_PARAM_VALUE_LENGTH = 500` chars. Enforce headroom via contract test on `dataset=dens`, and persist the full DENS channel map (`raw_name -> name`) in `provenance.json` (logged as an MLflow artifact) so param truncation never hides channel provenance. | Verified against live `src/samav/tracking/mlflow_client.py` (`_flatten_mapping`, `_format_param_scalar`). |

---

## 4. Configuration & Schema Contracts

### 4.1 `src/samav/config/schema.py` Extensions (Backward-Compatible)

1. **`DatasetChannelSpec`**:
   - Add optional field `raw_name: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)` so DENS can map `E22 -> Fp1`, ..., `E129 -> Cz`, `ECG -> ECG` explicitly while `deap.yaml` remains unchanged.
2. **`DatasetConfig`** (all new fields have DEAP-preserving defaults; `allow_inf_nan=False` on all new floats):
   - `raw_sample_rate_hz: int | None = Field(default=None, ge=1)` — raw input rate (`250` for DENS; `None` means equals `sample_rate_hz`).
   - `openneuro_dataset_id: str | None = Field(default=None, pattern=r"^ds[0-9]{6}$")` — `"ds003751"` for DENS.
   - `license: str | None = Field(default=None, pattern=SAFE_IDENTIFIER_PATTERN)` — `"CC0-1.0_ODbL-1.0"` for DENS.
   - `cardiac_source: Literal["ppg", "chest_ecg"] = "ppg"` — `"chest_ecg"` for DENS.
   - `apply_eeg_car: bool = False` — `True` for DENS.
   - `highpass_hz: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)` — `0.5` for DENS.
   - `resting_baseline_min_sec: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)` — `35.0` for DENS (ensures `11 * 3 s = 33 s` fits with margin).
   - `excluded_subjects: Annotated[tuple[str, ...], BeforeValidator(_strict_sequence_to_tuple)] = ()` — validated against `SAFE_IDENTIFIER_PATTERN`, unique.
   - `allow_variable_trials_per_subject: bool = False` — `True` for DENS.
   - `min_trials_per_subject: int | None = Field(default=None, ge=1)` — `1` for recovered DENS.
   - `max_trials_per_subject: int | None = Field(default=None, ge=1)` — `11` for DENS.
   - `expected_total_trials: int | None = Field(default=None, ge=1)` — `159` for recovered DENS.
   - `expected_unique_stimuli: int | None = Field(default=None, ge=1)` — `19` for recovered DENS.
   - `require_stimulus_bijection: bool = True` — `False` for DENS.
   - `synthetic_stimulus_pool_size: int | None = Field(default=None, ge=4)` — `12` for DENS (ensures balanced $\ge 2$ subjects/stimulus and 4-fold `bi_disjoint` feasibility with `--subjects 4`).
   - `max_raw_files: int = Field(default=512, ge=1, le=2048)` — `384` for DENS.
   - `max_raw_file_bytes: int = Field(default=536_870_912, ge=1024)` — `512 MiB` cap per `.fdt` file.
   - `max_raw_total_bytes: int = Field(default=8_589_934_592, ge=1024)` — `8 GiB` cap across BIDS tree.
3. **New Invariants in `DatasetConfig._validate_invariants()`**:
   - If `highpass_hz is not None`: must satisfy `highpass_hz < (raw_sample_rate_hz or sample_rate_hz) / 2.0`.
   - If `allow_variable_trials_per_subject` is `True`:
     - `min_trials_per_subject`, `max_trials_per_subject`, and `expected_total_trials` must all be non-`None`.
     - Must satisfy `1 <= min_trials_per_subject <= max_trials_per_subject <= expected_trials_per_subject`.
     - Must satisfy `expected_subjects * min_trials_per_subject <= expected_total_trials <= expected_subjects * max_trials_per_subject`.
   - If `max_raw_total_bytes < max_raw_file_bytes`: raise `ValueError`.
   - If `resting_baseline_min_sec is not None`: must satisfy `resting_baseline_min_sec >= (max_trials_per_subject or expected_trials_per_subject) * baseline_sec`.
   - Reject duplicate `raw_name` across `channels` (when non-`None`).
   - Reject duplicate or unsafe `excluded_subjects` entries.
4. **Helper Property on `DatasetConfig`**:
   ```python
   @property
   def resolved_expected_total_trials(self) -> int:
       if self.expected_total_trials is not None:
           return self.expected_total_trials
       return self.expected_subjects * self.expected_trials_per_subject
   ```
5. **DEAP `config_hash` Stability (`src/samav/utils/provenance.py`, `DEC-14-07`)**:
   - In `hash_config()`, after `canonical_cfg.model_dump(mode="python")`, strip the 18 new P1-S14 `DatasetConfig` keys and `DatasetChannelSpec.raw_name` whenever their values equal their DEAP-preserving defaults. Any non-default value (e.g., all DENS-specific settings) remains included in the hash payload. This guarantees zero cache-key or golden-hash drift for DEAP.

### 4.2 `configs/dataset/dens.yaml` & `configs/splits/dens.yaml`

- **`configs/dataset/dens.yaml`**:
  - `name: dens`, `version: "1.0.6"`, `openneuro_dataset_id: ds003751`, `license: CC0-1.0_ODbL-1.0`
  - `raw_sample_rate_hz: 250`, `sample_rate_hz: 128`, `baseline_sec: 3`, `trial_sec: 60`, `expected_samples_per_trial: 8064`, `window_sec: 30`, `step_sec: 10`
  - `expected_subjects: 27`, `min_synthetic_subjects: 4`, `max_synthetic_subjects: 27`, `expected_trials_per_subject: 11`, `allow_variable_trials_per_subject: true`, `min_trials_per_subject: 1`, `max_trials_per_subject: 11`, `expected_total_trials: 159`, `expected_unique_stimuli: 19`, `require_stimulus_bijection: false`, `synthetic_stimulus_pool_size: 12`
  - `apply_eeg_car: true`, `highpass_hz: 0.5`, `resting_baseline_min_sec: 35.0`, `cardiac_source: chest_ecg`
  - `sam_min: 1.0`, `sam_max: 9.0`, `sam_cutoff: 5.0`, `sam_high_inclusive: true`, `neutral_band_low: 4.5`, `neutral_band_high: 5.5`, `flatline_std_epsilon: 1.0e-12`, `require_stimulus_mapping: true`, `ratings_match_atol: 1.0e-4`
  - `raw_subdir: raw/dens`, `processed_subdir: processed/dens`, `synthetic_raw_subdir: synthetic/raw/dens`, `synthetic_processed_subdir: synthetic/processed/dens`, `raw_s3_prefix: dens/raw/1.0.6`
  - `excluded_subjects: [sub-mit054, sub-mit067, sub-mit072, sub-mit074, sub-mit079, sub-mit080, sub-mit104, sub-mit106, sub-mit107, sub-mit111, sub-mit113, sub-mit114, sub-mit116]`
  - `allowed_download_hosts: [openneuro.org, s3.amazonaws.com]`
  - `max_zip_members: 64`, `max_zip_member_bytes: 209715200`, `max_zip_total_bytes: 4294967296`, `max_raw_files: 384`, `max_raw_file_bytes: 536870912`, `max_raw_total_bytes: 8589934592`, `max_manifest_bytes: 2097152`, `download_timeout_seconds: 120`, `dvc_status_timeout_seconds: 15`, `terraform_timeout_seconds: 30`, `lock_timeout_seconds: 10`, `stale_lock_ttl_seconds: 3600`, `ui_waveform_cache_entries: 4`
  - `channels`: Exact 32 DEAP-ordered 10–20 EEG channels (`raw_index: 0..31`, `raw_name: E22..E83`, `modality: eeg`) + index `32` (`raw_index: 32`, `raw_name: ECG`, `name: ECG`, `modality: ppg`).
- **`configs/splits/dens.yaml`**:
  - Identical to `configs/splits/default.yaml` except `loso_folds: 5`, `lso_folds: 5`, `bi_disjoint_folds: 4` (with `require_both_classes: true`, `bi_disjoint_mode: diagonal`).

### 4.3 `src/samav/data/schemas.py` Extensions (Backward-Compatible)

- `SourceType = Literal["local_zip", "auth_url", "local_bids", "openneuro", "synthetic"]`
- `StimulusMappingMode = Literal["ratings_csv", "identity_override", "bids_events_beh"]`
- `DroppedTrialRecord(BaseModel)` (`strict=True, extra="forbid", frozen=True`):
  - `bids_subject_id: str`, `event_index: int = Field(ge=0)`, `label: str`, `reason: str`
- `ProvenanceManifest`:
  - Relax `file_count: int = Field(ge=2, le=512)`.
  - Add defaulted fields:
    - `snapshot_tag: str | None = None`
    - `license: str | None = None`
    - `cardiac_source: Literal["ppg", "chest_ecg"] | None = None`
    - `channel_map: dict[str, str] = Field(default_factory=dict)` (`raw_name -> canonical name`, persisted so MLflow 500-char param truncation never hides DENS channel provenance)
    - `excluded_subjects: dict[str, str] = Field(default_factory=dict)` (BIDS subject ID $\rightarrow$ exclusion reason)
    - `dropped_trials: tuple[DroppedTrialRecord, ...] = ()`
    - `subject_id_map: dict[str, str] = Field(default_factory=dict)` (`s01..sNN` $\rightarrow$ `sub-mit*`)
    - `stimulus_id_map: dict[str, int] = Field(default_factory=dict)` (canonical stem $\rightarrow$ `1..M`)
- `DatasetAuditReport`:
  - Add defaulted fields:
    - `unique_stimuli: int | None = Field(default=None, ge=0)`
    - `min_subjects_per_stimulus: int | None = Field(default=None, ge=0)`
    - `min_trials_per_subject: int | None = Field(default=None, ge=0)`
    - `max_trials_per_subject: int | None = Field(default=None, ge=0)`
    - `excluded_subjects_count: int = Field(default=0, ge=0)`
    - `dropped_trials_count: int = Field(default=0, ge=0)`
- `DensDryRunPlan(BaseModel)` (`strict=True, extra="forbid", frozen=True`):
  - `schema_version: Literal["1.0"] = "1.0"`
  - `dataset: str`, `version: str`, `source_type: SourceType`
  - `raw_dir: str`, `processed_dir: str`
  - `s3_uri: str | None = None`, `s3_raw_sync_status: S3SyncStatus`
  - `expected_subjects: int = Field(ge=2)`, `expected_total_trials: int = Field(ge=1)`, `expected_windows: int = Field(ge=1)`
  - `excluded_subjects: dict[str, str] = Field(default_factory=dict)`
  - `dropped_trials_count: int = Field(default=0, ge=0)`
  - `apply_eeg_car: bool`, `highpass_hz: float | None = Field(default=None, allow_inf_nan=False)`
  - `raw_sample_rate_hz: int = Field(ge=1)`, `sample_rate_hz: int = Field(ge=1)`
  - `warnings: tuple[str, ...] = ()`

---

## 5. Module Design & Exact Signatures

### 5.1 `src/samav/data/adapters/dens_synthetic.py` (Pure-NumPy + Stdlib)

- **Zero imports** of `mne`, `scipy`, `torch`, `hydra`, `boto3`, `mlflow`, `streamlit`, `plotly`, `typer`.
- **Public API**:
  ```python
  def generate_synthetic_dens_raw(
      raw_dir: Path,
      dataset_cfg: DatasetConfig,
      *,
      num_subjects: int,
      seed: int = 42,
  ) -> list[Path]:
  ```
- **Behavior**:
  - Validates `min_synthetic_subjects <= num_subjects <= max_synthetic_subjects` (else `DataIngestionError`).
  - Cleans stale `sub-*` directories from prior synthetic runs.
  - Writes root `dataset_description.json` (`"Name": "DENS Synthetic"`, `"License": "CC0"`), `participants.tsv`, and `num_subjects` BIDS folders `sub-syn001..sub-synNNN`. (Unrated/missing-`beh/` and `excluded_subjects` filtering code paths are exercised explicitly in `tests/test_dens_ingest.py` using `sub-mit074`-style BIDS fixtures.)
  - **Deterministic stimulus assignment rule (`_effective_synthetic_min_trials`)**: Uses `np.random.default_rng(seed)` over `pool_size = dataset_cfg.synthetic_stimulus_pool_size or 12` canonical stimuli (`1..pool_size`) with balanced 4-quadrant SAM base profiles + neutral-band coverage. When `allow_variable_trials_per_subject` is `True` and `max_trials - min_trials > 2` (as in recovered DENS `1..11`), `_effective_synthetic_min_trials()` lifts the synthetic floor to `max(min_trials, max_trials - 2)` (`9`) so offline fixtures remain richly populated (`10` for even subjects, `11` for odd subjects; for `num_subjects == 4`: core `1..9` on all 4 subjects + stimuli `10, 11, 12` each on 2 subjects $\rightarrow$ `42` total trials, `12` unique stimuli, `min_subjects_per_stimulus == 2`, guaranteeing `loso`, `lso`, and `bi_disjoint` `k=4` all pass `require_both_classes=True`).
  - For each subject, writes:
    - `eeg/sub-synNNN_task-emotion_eeg.json` (`SamplingFrequency: 250`, `EEGChannelCount: 129`, `ECGChannelCount: 1`)
    - `eeg/sub-synNNN_task-Emotion_eeg.set` (JSON sidecar with `{"format": "samav_synthetic_fdt_v1", "datfile": "sub-synNNN_task-Emotion_eeg.fdt", "srate": 250, "nbchan": 132, "pnts": total_samples, "chanlocs": [...]}`)
    - `eeg/sub-synNNN_task-Emotion_eeg.fdt` (contiguous little-endian `float32` array of shape `(132, total_samples)` in `uV`: `E1`–`E128` carry `~-4000 uV` DC offset + alpha/beta waves + noise, **`E129` (`VREF`) is identically `0.0`**, `ECG` carries `~1.1 Hz` QRS pulsatile waveform, `EMG`/`EMG_2` carry low-amplitude noise).
    - `eeg/sub-synNNN_task-emotion_events.tsv` (tab-separated `onset`, `duration`, `trial_type`, `label` with `onset` in **`250 Hz` sample indices**: `base` at `500`, `bend` at `20500` = `80.0 s`, then `stm` events spaced by `16000` samples = `64.0 s` with `label = f"{stem}_Click"`).
    - `beh/sub-synNNN_task-Emotion_beh.tsv` (tab-separated `stimuliName`, `valence`, `arousal`, `dominance`, `liking`, with `stimuliName = f"{stem}.mp4"`).

### 5.2 `src/samav/data/adapters/dens.py` (`DatasetAdapter` Implementation)

- **Boundary discipline**: Zero top-level `mne` or `scipy` imports. Lazy-import `mne` and `scipy.signal` strictly inside `_load_real_eeglab_recording()` and `_condition_and_resample_real()`.
- **Reusable shared helpers**: Reuse `compute_sha256`, `_validate_https_download_url`, `_AllowlistedRedirectHandler`, `_parse_s3_uri`, and `resolve_s3_config_from_env_or_terraform` from `samav.data.adapters.deap` (zero duplication).
- **Security & BIDS Discovery Helpers**:
  - `_assert_confined_non_symlink(path: Path, root: Path, *, label: str) -> Path`: Rejects symlinks on `path` and every parent up to `root`, verifies `path.resolve().is_relative_to(root.resolve())`.
  - `_find_bids_file_ci(directory: Path, suffix_lower: str) -> Path | None`: Case-insensitive suffix lookup inside a single BIDS subfolder (`_beh.tsv`, `_eeg.set`, `_eeg.fdt`, `_eeg.json`, `_events.tsv`), rejecting symlinks and failing fast if `> 1` ambiguous match exists.
  - `_validate_set_datfile_reference(set_path: Path, datfile: str) -> Path`: Rejects path separators (`/`, `\`), `..`, null bytes, or symlinks; verifies `datfile` resolves to a regular file in `set_path.parent` within `max_raw_file_bytes`.
- **OpenNeuro Fetch Helper (`fetch_openneuro_snapshot`)**:
  - Queries `https://openneuro.org/crn/graphql` (validating URL via `_validate_https_download_url` + `_AllowlistedRedirectHandler` against `dataset_cfg.allowed_download_hosts`), walks snapshot directory tree up to `max_depth = 8`, enforces `max_raw_files`, `max_raw_file_bytes`, and `max_raw_total_bytes` before/during streaming download to `.part` temp files + `os.replace`, and skips existing non-symlink files whose size already matches (and SHA-256 matches if already in `provenance.json`).
  - Supports injectable `opener: urllib.request.OpenerDirector | None = None` for 100% offline unit testing.
- **Events & Behavior Alignment (`parse_dens_subject_trials`)**:
  - Parses `_events.tsv` (`onset` as float/int `250 Hz` sample index, validated finite and `0 <= onset < total_samples`).
  - Locates `base` and `bend` events; verifies `bend > base` and `(bend - base) >= resting_baseline_min_sec * raw_sr`.
  - Parses `_beh.tsv` (normalizing column names case-insensitively: `stimuliName` / `stimulus`, `valence`, `arousal`, `dominance`, `liking`; validating finite floats within `[sam_min, sam_max]` and `liking` in `[1.0, 9.0]`, rejecting `bool`-as-`int` / `NaN` / `Inf`).
  - Matches each `trial_type == "stm"` event to `_beh.tsv` by canonical stem (`label.rsplit("_", 1)[0] == stimuliName.rsplit(".", 1)[0]`, deduplicated per subject).
  - Drops and records `DroppedTrialRecord` for:
    1. `stm` event with no matching `_beh.tsv` row (`reason="missing_beh_rating"`),
    2. `stm` event with `< trial_sec * raw_sr` (`15,000`) samples remaining before `total_samples` (`reason="truncated_trial"`),
    3. duplicate stimulus within the same subject (`reason="duplicate_stimulus"`).
  - Validates remaining subject trial count is within `[min_trials_per_subject, max_trials_per_subject]` (if `allow_variable_trials_per_subject`), else equals `expected_trials_per_subject`.
- **Signal Conditioning & Resampling (`DensAdapter.load_subject`)**:
  1. **Memory-bounded loading (`<= 1.2 GiB` peak RSS per subject for `max_raw_file_bytes = 512 MiB`)**:
     - If `source_type == "synthetic"` (or `.set` JSON header `format == "samav_synthetic_fdt_v1"`): pure-NumPy read of `.fdt` (`np.fromfile(..., dtype="<f4").reshape(nbchan, pnts)`).
     - Else: lazy `import mne` $\rightarrow$ `mne.io.read_raw_eeglab(str(set_path), preload=False, verbose="ERROR")`, verify `abs(raw.info["sfreq"] - raw_sr) <= 1e-3` and presence of all `129` EGI EEG channels (`E1`–`E129`) + `ECG`, call `raw.pick(egi_129_plus_ecg)` to drop unused auxiliary channels (`EMG`, `EMG_2`, etc.) **before** `raw.load_data()`, extract `data = raw.get_data() * 1e6` (`float64`), and immediately `del raw` (raising `DataIngestionError` with `uv sync --group biosignal` hint if `mne` is not installed).
  2. Verify all `129` EGI EEG channels (`E1`–`E129`) and `ECG` exist in `ch_names`.
  3. **Whole-recording CAR** (when `dataset_cfg.apply_eeg_car` is `True`):
     - `eeg_129 = data[egi_indices, :]` (`shape = (129, N_raw)`)
     - `eeg_129 -= np.mean(eeg_129, axis=0, keepdims=True)` in-place (reconstructs non-zero CAR `Cz` on `E129`).
  4. **Extract 33 target channels & release 129-ch buffer**: select exact `dataset_cfg.channels` order (`32` 10–20 EEG + `1` `ECG`) into `selected_33` and immediately `del data, eeg_129` (reducing memory `~4x` before filtering/resampling).
  5. **Whole-recording high-pass / DC conditioning & `250 -> 128 Hz` resampling**:
     - Real mode: lazy `from scipy.signal import butter, resample_poly, sosfiltfilt`; apply `sos = butter(2, highpass_hz, btype="highpass", fs=raw_sr, output="sos")`, `conditioned = sosfiltfilt(sos, selected_33, axis=-1)`, then `resampled = resample_poly(conditioned, up=64, down=125, axis=-1).astype(np.float32, copy=False)`.
     - Synthetic mode: pure-NumPy mean-detrend per channel + band-limited FFT resampling (`rfft` $\rightarrow$ truncate/zero-pad to `n_out // 2 + 1` $\rightarrow$ `irfft(n=n_out) * (n_out / n_raw)` where `n_out = round(n_raw * sample_rate_hz / raw_sr)`), cast to `float32`.
  6. **Slice resting baselines & `60 s` stimulus trials (with 128 Hz bounds guard)**:
     - Let `n_out = resampled.shape[-1]`, `baseline_samples_128 = baseline_sec * sample_rate_hz` (`384`), and `trial_samples_128 = trial_sec * sample_rate_hz` (`7680`).
     - Convert `base` and each candidate `stm` onset to `128 Hz` indices: `idx_128 = round(onset_250 * sample_rate_hz / raw_sr)`.
     - **128 Hz bounds re-check**: for each candidate trial, verify `0 <= stm_128` and `stm_128 + trial_samples_128 <= n_out`; if rounding causes a trial to land short of `n_out`, drop it and append `DroppedTrialRecord(..., reason="truncated_trial")`. Re-verify remaining `n_trials` is within `[min_trials_per_subject, max_trials_per_subject]` and `0 <= base_128` with `base_128 + n_trials * baseline_samples_128 <= n_out`.
     - For each retained trial `t in 0 .. n_trials - 1`:
       - Baseline: `resampled[:, base_128 + t * 384 : base_128 + (t + 1) * 384]` (`384` samples = `3 s`)
       - Stimulus: `resampled[:, stm_128 : stm_128 + 7680]` (`7,680` samples = `60 s`)
       - Concatenate along time axis $\rightarrow$ `signals[t]` of shape `(33, 8064)` contiguous `float32`.
  7. Return `SubjectRecord(subject_id=canonical_sid, signals=signals, ratings=tuple(trial_ratings))`.

### 5.3 `src/samav/data/pipeline.py` Extensions

- **`DensPipelineRequest(BaseModel)`** (`strict=True, extra="forbid", frozen=True`):
  - Mirrors `DeapPipelineRequest`, replacing `source_url` / `ratings_csv_path` with `fetch_openneuro: bool = False`, and setting `subjects: int = Field(default=4, ge=2, le=34)` (note: `dens.yaml` caps `max_synthetic_subjects: 27`, so `28..34` raise `DataIngestionError` inside `generate_synthetic_dens_raw()`).
- **`DensPipelineResult(BaseModel)`** (`strict=True, extra="forbid", frozen=True`):
  - `raw_dir: Path`, `processed_dir: Path`, `provenance: ProvenanceManifest`
  - `audit_report: DatasetAuditReport | None = None`
  - `dry_run_plan: DensDryRunPlan | None = None`
  - `mlflow_run_id: str | None = None`
  - `@model_validator(mode="after")`: enforces `(audit_report is None) != (dry_run_plan is None)`.
- **`run_dens_pipeline(request, *, storage_port=None, tracking_backend=None, opener=None, clock=None) -> DensPipelineResult`**:
  - Acquires `pipeline_lock(processed_dir / ".pipeline.lock", timeout_seconds=..., stale_ttl_seconds=..., warnings=warnings, error_cls=DataIngestionError)`.
  - Enforces `_check_source_type_guard()` against overwriting `real` with `synthetic` (or vice versa) unless `allow_source_type_change=True`.
  - Resolves S3 config via `resolve_s3_config_from_env_or_terraform()` when `not skip_cloud and not synthetic`.
  - Runs `adapter.onboard(...)`; if `request.dry_run`, returns `DensPipelineResult(dry_run_plan=DensDryRunPlan(...), audit_report=None)` without mutating `processed_dir`.
  - Streams each subject into `processed_dir / f".staging-{uuid.uuid4().hex}"`, computes `compute_loso_concordance()`, writes `manifest.parquet`, runs `verify_dataset(staging_dir, ...)` BEFORE promotion, attaches provenance counts (`excluded_subjects_count`, `dropped_trials_count`, `s3_raw_sync_status`), writes `audit_report.json` LAST during atomic promotion (`os.replace`), cleans stale `s*.npz`, and removes `staging_dir` in `finally:`.
  - Logs MLflow run `dens-canon-<source_type>` with tags (`dataset_name="dens"`, `dataset_version`, `dataset_source_type`, `dataset_license`, `cardiac_source="chest_ecg"`), integrity + stimulus-density metrics (`unique_stimuli`, `min_subjects_per_stimulus`, `min_trials_per_subject`, `max_trials_per_subject`, `excluded_subjects_count`, `dropped_trials_count`), and `audit_report.json` + `provenance.json` artifacts (preserving full `channel_map` without 500-char param truncation).

### 5.4 Verifier & Downstream Variable-Trial Updates

| File | Exact Change (DEAP-Preserving) |
| :--- | :--- |
| `src/samav/data/verifier.py` | Support `allow_variable_trials_per_subject` and `require_stimulus_bijection=False` per the Synthetic vs. Full gate table below; validate `trial_idx in [0, n_subj_trials)` and per-subject `.npz` shape `(n_subj_trials, n_channels, expected_samples_per_trial)`. Populate `unique_stimuli`, `min_subjects_per_stimulus`, `min_trials_per_subject`, `max_trials_per_subject` on `DatasetAuditReport`. On `strict_full=True`, fail if existing `audit_report.json` has `source_type == "synthetic"`. |
| `src/samav/embeddings/verifier.py` | Replace `expected_subjects * dataset_cfg.expected_trials_per_subject` with `dataset_cfg.resolved_expected_total_trials` when computing `expected_baselines` and `expected_windows` in full/strict mode. |
| `src/samav/normalization/pipeline.py` & `verifier.py` | When `dataset_cfg.allow_variable_trials_per_subject` is `True`, pass `expected_baselines_per_subject=None` to `compute_subject_centroids()` (retaining `min_baselines_per_subject`) and in full/strict mode assert each subject's `n_baselines` is in `[min_trials_per_subject, max_trials_per_subject]` and total baselines equal `dataset_cfg.resolved_expected_total_trials`. |
| `src/samav/teacher/data_loader.py` | Replace `dataset_cfg.expected_subjects * dataset_cfg.expected_trials_per_subject` with `dataset_cfg.resolved_expected_total_trials`. |
| `src/samav/eval/_io.py` | Replace `dataset_cfg.expected_subjects * dataset_cfg.expected_trials_per_subject` with `dataset_cfg.resolved_expected_total_trials`. |

#### Variable-Trial Verifier Gate Semantics (Full vs. Synthetic)

| Gate / Check | Full / Real (`strict_full=True` or non-synthetic) | Synthetic (`source_type == "synthetic"` and `not strict_full`) |
| :--- | :--- | :--- |
| `expected_subjects` | `== dataset_cfg.expected_subjects` (`27`) | `in [min_synthetic_subjects, max_synthetic_subjects]` (`4..27`) |
| Per-subject trial count (`n_subj_trials`) | `in [min_trials_per_subject, max_trials_per_subject]` (`1..11`) | `in [min_trials_per_subject, max_trials_per_subject]` (`1..11`; generator emits `9..11` via `_effective_synthetic_min_trials`) |
| Total trials & `expected_windows` | `actual_trials == resolved_expected_total_trials` (`159`); `actual_windows == 159 * windows_per_trial` (`636`) | `actual_trials in [actual_subjects * min_trials_per_subject, actual_subjects * max_trials_per_subject]`; `actual_windows == actual_trials * windows_per_trial` |
| Per-subject `stimulus_id` (`require_stimulus_bijection=False`) | Unique per subject (`len == n_subj_trials`), every ID in `1..expected_unique_stimuli` (`1..19`) | Unique per subject (`len == n_subj_trials`), every ID in `1..(synthetic_stimulus_pool_size or expected_unique_stimuli)` (`1..12`) |
| Global `unique_stimuli` | `== dataset_cfg.expected_unique_stimuli` (`19`) | `in [min_trials_per_subject, synthetic_stimulus_pool_size or expected_unique_stimuli]` (`1..12`; `== 19` check skipped) |
| `min_subjects_per_stimulus` | `>= 2` | `>= 2` |
| `strict_full=True` synthetic guard | Fails if `source_type == "synthetic"` (including existing `audit_report.json`) | N/A (`strict_full=False`) |

#### Confirmed Downstream `stimulus_id` Consumers (`1..19` Compatibility)

Verified against live codebase (`stimulus_id > expected_trials_per_subject` is accepted without modification):
- **`MANIFEST_ARROW_SCHEMA`** (`src/samav/data/verifier.py:41`): `pa.field("stimulus_id", pa.int32(), nullable=False)` (no upper-bound constraint).
- **`ManifestRow` / `TrialRating`** (`src/samav/data/schemas.py:47,71`): `stimulus_id: int = Field(ge=1)`.
- **`compute_loso_concordance`** (`src/samav/data/concordance.py:51-60`): groups by arbitrary positive `stimulus_id` (`>= 2` subjects per stimulus).
- **`samav.splits`** (`generator.py:96,164`, `verifier.py:151,752-779`): validates `stimulus_id >= 1`, builds `sorted(set(stimulus_ids))` and dense `stim_to_idx` mapping for `bi_disjoint` / heatmap matrices.
- **`samav.audit.probe`, `samav.normalization.verifier`, `samav.eval._io`**: treat `stimulus_id` as an opaque integer key.
- **UI heatmaps & tables** (`01_deap_inspector.py:195,231`, `02_split_auditor.py:221-255`): iterate over `sorted(set(...))` and `heatmap.stimulus_ids`.

### 5.5 Unified CLI (`src/samav/cli/main.py`)

- **`@run_app.command("dens")`** (`samav data run dens`):
  - Mutually exclusive input flags: `--source PATH`, `--fetch-openneuro`, `--synthetic` (with `--subjects INT` default `4`).
  - Supports `--raw-dir`, `--processed-dir`, `--data-dir`, `--config-dir`, `-o/--override`, `--allow-source-type-change`, `--allow-invalid-windows`, `--skip-cloud`, `--skip-dvc`, `--dry-run`, `--raw-bucket`, `--kms-key-arn`, `--region`, `--format text|json`.
  - Loads config with `overrides=("dataset=dens", *tuple(override or ()))`.
  - Renders `DensDryRunPlan` cleanly on `--dry-run` (JSON or Rich table) and `DatasetAuditReport` on normal runs.
- **`@verify_app.command("dens")`** (`samav data verify dens`):
  - Supports `--data-dir`, `--processed-dir`, `--synthetic`, `--config-dir`, `-o/--override`, `--strict-full`, `--allow-invalid-windows`, `--skip-dvc`, `--format text|json`.
  - Loads config with `overrides=("dataset=dens", *tuple(override or ()))`.
- **`splits_generate_cmd` & `splits_verify_cmd`**:
  - Add helper `_compose_dataset_split_overrides(config_dir, dataset, user_overrides)`: prepends `f"dataset={dataset}"` if `configs/dataset/{dataset}.yaml` exists and user didn't pass `dataset=`, and prepends `f"splits={dataset}"` if `configs/splits/{dataset}.yaml` exists and user didn't pass `splits=`. (Verified: `embed`, `norm`, `teacher`, and `eval` CLI commands already compose `dataset=<dataset>`; this brings `splits` into parity while keeping `deap` unchanged.)
  - Add `-o/--override` option to `splits_verify_cmd` for symmetry.

### 5.6 SAMAV Workbench UI — Page 12 (`dens_inspector_helpers.py` & `12_dens_inspector.py`)

- **`src/samav/ui/dens_inspector_helpers.py`** (Pure helper module; zero top-level Streamlit widgets, zero `cli`/`hydra`/`boto3`/`mlflow`/`torch`/`mne`/`scipy` imports):
  - Reuses `StatToken` and `stat_token` from `samav.ui.eeg_embeddings_helpers`.
  - `load_dens_audit_and_provenance(processed_dir, raw_dir, *, max_audit_bytes)` -> distinguishes **absent** (`status="missing"`) from **corrupt/symlinked** (`status="corrupt"`, error message) so Page 12 renders `st.info` vs `st.error` accurately.
  - `compute_deap_parity_summary(processed_dir, deap_cfg, dens_cfg) -> DeapParitySummary`: verifies `MANIFEST_ARROW_SCHEMA` match, `sample_rate_hz == 128`, `baseline_end_sample == 384`, exact 32-channel 10–20 EEG name sequence match vs. `deap_cfg.channels[:32]`, `cardiac_source == "chest_ecg"` mapped to `"ppg"`, and `0` EDA channels.
  - `build_va_scatter_figure(rows, dens_cfg)`, `build_quadrant_bar_figure(rows)`, `build_concordance_table(rows, stimulus_id_map)`, `build_waveform_figure(signals, channel_names, trial_idx, start_sample, end_sample, baseline_end_sample, sample_rate_hz)` for `("Fp1", "Fp2", "Cz", "ECG")`.
  - `validate_workspace_bids_dir(raw_path, *, allowed_roots)` (rejects symlinks and paths outside workspace roots).
- **`src/samav/ui/pages/12_dens_inspector.py`**:
  - All widget/session keys namespaced with `dens_*` (`dens_scope`, `dens_synth_subjects`, `dens_local_bids_dir`, `dens_skip_cloud`, `dens_exclude_neutral`, `dens_subject_id`, `dens_trial_idx`, `dens_window_idx`, `dens_last_scope`, `dens_last_banner`, `dens_last_error`).
  - Context-switch handler: when `dens_scope != dens_last_scope`, clears `dens_last_banner` and `dens_last_error` without resetting `dens_exclude_neutral` or `dens_skip_cloud`.
  - `@st.cache_data(max_entries=...)` keyed on `(str(path), stat_token(path))` for audit, manifest, provenance, and subject `.npz` waveforms.
  - Loopback-only guard (`SAMAV_UI_HOST` in `{"127.0.0.1", "localhost", "::1"}`) for the local BIDS folder input.
  - Update `src/samav/ui/app.py` to include **12 DENS Inspector**.

---

## 6. MLOps, DVC, CI & Boundary Updates

1. **`dvc.yaml`**: Add disjoint stage `canonicalize_dens`:
   ```yaml
   canonicalize_dens:
     cmd: uv run samav data run dens --source data/raw/dens --skip-cloud --skip-dvc
     deps:
       - configs/dataset/dens.yaml
       - src/samav/data
       - data/raw/dens
     outs:
       - data/processed/dens
   ```
   (`.gitignore` already covers `data/raw/` and `data/processed/`.)
2. **`.github/workflows/ci.yml`**: Add a hermetic synthetic DENS smoke step using `SMOKE_TMP_DIR="$(mktemp -d)"` (`--data-dir "${SMOKE_TMP_DIR}"`):
   - `uv run samav data run dens --synthetic --subjects 4 --dry-run --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc`
   - `uv run samav data run dens --synthetic --subjects 4 --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc`
   - `uv run samav data verify dens --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-dvc --format json`
   - `uv run samav splits generate dens --synthetic --k-folds 4 --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc`
   - `uv run samav splits verify dens --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-dvc`
   - `uv run samav embed eeg dens --encoder mock --synthetic --backend local --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc`
   - `uv run samav embed ppg dens --encoder mock --synthetic --backend local --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc`
   - `uv run samav embed verify dens --modality eeg --encoder mock --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-dvc`
   - `uv run samav embed verify dens --modality ppg --encoder mock --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-dvc`
   - `uv run samav norm run dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc`
   - `uv run samav norm verify dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --data-dir "${SMOKE_TMP_DIR}" --skip-dvc`
   - Assert `uv run samav embed eda dens --encoder mock --synthetic --backend local --data-dir "${SMOKE_TMP_DIR}" --skip-cloud --skip-dvc` exits non-zero (fail-fast 0-EDA guard).
3. **`tests/test_boundaries.py`**:
   - Extend `ALLOWED_BOTO_TEST_FILES` (`test_deap_ingest.py`, `test_dens_ingest.py`).
   - Add `src/samav/data/adapters/dens.py` and `src/samav/data/adapters/dens_synthetic.py` to `data_core_files`.
   - Assert `dens_synthetic.py`, `pipeline.py`, `dens_inspector_helpers.py`, and `12_dens_inspector.py` have **zero** `mne`, `scipy`, or `torch` imports; assert `dens.py` has **zero top-level** `mne` or `scipy` imports (AST body check + subprocess `sys.modules` probe).
   - Add `dens_inspector_helpers.py` and `12_dens_inspector.py` to `allowed_audit_files` for `audit_is_concordant`.

---

## 7. Verification Plan & Test Matrix

| Test File | Coverage |
| :--- | :--- |
| `tests/test_dens_ingest.py` | Local BIDS validation, mixed-case BIDS filename discovery, unrated/missing-`beh/` & `excluded_subjects` filtering (`sub-mit074`-style fixtures checking `provenance.excluded_subjects`, `subject_id_map`, and `audit_report.excluded_subjects_count`), `events.tsv` `250 Hz` sample-onset bounds, `128 Hz` resampled-index off-by-one boundary test (`sub-mit108`-style drop as `truncated_trial`), `beh.tsv` stem matching & truncated/unrated trial dropping, symlink & traversal rejection, `.set` `datfile` escape rejection, OpenNeuro mocked HTTPS fetch + `_AllowlistedRedirectHandler` + byte/file caps, `moto` SSE-KMS idempotent S3 upload + skip-on-rerun, `DensDryRunPlan` non-mutation, `MAX_RUN_PARAMS` headroom contract test (`dataset=dens`) + `provenance.json` `channel_map` artifact check, and DEAP `hash_config` zero-drift regression test. |
| `scripts/recover_dens_truncated.py` | Idempotent recovery CLI for upstream-truncated OpenNeuro `ds003751@1.0.6` BIDS folders: trims `.fdt`, `.set` header (`pnts`, `xmax`, `times`, `event`, `urevent`), and `_events.tsv` atomically via `os.replace` to complete `float32` frames (`avail_t`), supports `--dry-run`, `--min-subjects-per-stimulus`, repeatable `--drop-trial <subject>:<stem>` (used for flatlined ECG `sub-mit123:1,5`), and `--report-json`. |
| `tests/test_dens_adapter.py` | Synthetic BIDS generation (`E129 == 0.0` raw $\rightarrow$ non-zero CAR `Cz` reconstructed), `32` DEAP-ordered EEG names + `ECG` (`"ppg"`) parity, `MANIFEST_ARROW_SCHEMA` exact match, non-overlapping `3 s` (`384`-sample) resting baseline slicing, `strict_full` rejection of synthetic artifacts, variable-trial verification (`resolved_expected_total_trials == 159`; full vs. synthetic gate matrix across `data`, `embeddings`, `normalization`, `teacher`, `eval`), `stimulus_id > expected_trials_per_subject` (`12..19`) regression test across `verify_dataset` / `compute_loso_concordance` / `samav.splits` / UI helpers, real-path `0.5 Hz` Butterworth SOS + `resample_poly` test (`@pytest.mark.biosignal` / `pytest.importorskip("scipy")`), `_compose_dataset_split_overrides` unit test (verifying `dens` + unchanged `deap`), `splits generate dens` test **without** `--k-folds` (with `--subjects 5` to exercise `configs/splits/dens.yaml` `bi_disjoint_folds=4`), and end-to-end synthetic `data -> splits -> embed {eeg,ppg} -> norm` smoke + fail-fast `embed eda dens` assertion. |
| `tests/test_ui_dens_inspector.py` | Pure helper unit tests (`compute_deap_parity_summary`, Plotly figures, `StatToken` cache invalidation, workspace path guard, missing vs. corrupt/symlinked audit status) + Streamlit `AppTest` smoke covering empty state (`st.info`), corrupt/symlink state (`st.error`), populated synthetic state, and scope-switch banner clearing. |
| `tests/test_boundaries.py` | AST + subprocess `sys.modules` probes verifying zero top-level `mne`/`scipy` in `dens.py` and zero `mne`/`scipy` in `dens_synthetic.py`, `pipeline.py`, and UI modules. |

### Exact CI Quality-Gate Commands
```bash
uv lock --check
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
uv run dvc dag && uv run dvc stage list
```
