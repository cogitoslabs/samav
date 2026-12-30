---
title: "SAMAV Feature Spec P1-S14: DENS (ds003751) Onboarding, Canonicalization & Alignment"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S14"
version: "0.4"
status: "Ready for Implementation"
date: 2026-12-30
tags:
  - SAMAV
  - phase-1
  - R1-3
  - feature-spec
  - P1-S14
  - DENS
  - OpenNeuro
  - ds003751
  - canonicalization
  - dataset-adapter
  - MLOps
  - streamlit
aliases:
  - P1-S14 Spec
  - FS-P1-S14
  - SAMAV P1-S14 DENS Canonicalization
---

# Feature Spec P1-S14: DENS (`ds003751`) Onboarding, Canonicalization & Alignment

> [!abstract] Feature Summary
> This specification defines **P1-S14 (v0.3)**, the second story of **SAMAV Release R1.3**. Replacing the EULA-blocked MAHNOB-HCI portal, it implements `DensAdapter` (`src/samav/data/adapters/dens.py`) under **P1-S03**'s `DatasetAdapter` protocol to onboard, validate, re-reference, map, resample, and canonicalize the open **DENS** (*Dataset on Emotion with Naturalistic Stimuli*, OpenNeuro `ds003751` / NEMAR `on003751`: $40$ raw BIDS subject directories, $129$-ch EGI HydroCel EEG `E1`–`E129` + $1$-ch chest `ECG` + $2$-ch `EMG` @ $250\text{ Hz}$, $60\text{ s}$ naturalistic clips, $80\text{ s}$ resting baseline, $1\text{--}9$ SAM ratings) into SAMAV's exact per-subject `.npz` (`signals`, `channel_names`, `channel_modalities`, `sample_rate_hz`, `baseline_end_sample`) + `manifest.parquet` (`MANIFEST_ARROW_SCHEMA`) contract. It automates **Step 0: Raw Onboarding** to encrypted shared S3 with Zero-Manual-Lookup bucket/KMS resolution, maps CAR-referenced EGI-129 electrodes to DEAP's exact 32-channel 10–20 EEG order, aligns chest `ECG` to the canonical cardiac (`"ppg"`) modality slot for **NormWear-2**, slices the $80\text{ s}$ resting block into per-trial baselines for **P1-S08/P1-S10**, and ships a pure-NumPy `mne`/`scipy`-free `--synthetic` fixture for offline CI. It is verifiable via `samav data run/verify dens` and **Page 12 (`12_dens_inspector.py`)** in the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S14` |
| **Version** | `0.5` (Updated post-ingestion for upstream OpenNeuro `ds003751@1.0.6` `.fdt` truncation recovery: `27` retained subjects / `159` trials / `636` windows / `19` stimuli / `1–11` trials/subject; `13` excluded = `6` unrated + `7` unrecoverable; dropped `sub-mit076:28` rare stimulus & `sub-mit123:1,5` flatlined ECG; `bi_disjoint_folds=4` verified `min_test_win=20`) |
| **Phase / Release** | Phase 1 / R1.3 (Multi-Sensor & Cross-Dataset Teacher — DEAP + DENS) |
| **Dependencies** | `P1-S02` (S3/DVC/MLflow), `P1-S03` (`DatasetAdapter` Protocol & Canonical Schema), `P1-S04` (Leak-Free Split Engine), `P1-S08`/`P1-S09`/`P1-S10`/`P1-S13` (Modality-Driven Embedding & Normalization Engines) |
| **Unblocks** | `P1-S15` (Cross-Dataset Teacher Validation on DENS), `P1-S16` (Identity Probe), `P1-S17` (Automated Gate 1 Check & Teacher Freeze) |

---

## 1. Solution Validation & Design Decisions

### 1.1 Core Engineering Decisions

Five architectural decisions were validated against SAMAV's *"start simple, modular, zero-leakage"* philosophy, live **P1-S03**–**P1-S13** contracts, and live upstream OpenNeuro `ds003751` (`v1.0.3`–`v1.0.6`) BIDS artifacts:

1. **Pivot from MAHNOB-HCI to DENS (`ds003751` / `on003751`) With Clear Modality Scope:**
   - *Validation:* The official MAHNOB-HCI portal is offline/EULA-gated, whereas **DENS** is openly downloadable (~$4.3\text{ GB}$ via OpenNeuro public HTTPS/S3) with $60\text{ s}$ emotional video clips, $1\text{--}9$ SAM Valence/Arousal/Dominance ratings (plus $1\text{--}5$ Liking), an $80\text{ s}$ resting-state baseline (`base` $\rightarrow$ `bend`), and $40$ raw BIDS participant folders (`sub-mit*`).
   - *Trade-Off & Decision:* DENS provides **EEG + chest ECG** (plus 2 unused EMG channels, and **no EDA channel**). Therefore, in **P1-S15**, DENS validates cross-dataset generalization for `eeg_only` (`EEG`) and 2-modality `multimodal` (`EEG + Cardiac`), while **DEAP** anchors 3-modality `full_multimodal` (`EEG + PPG + EDA`) proofs. Omitting `"eda"` from `channel_modalities` (`("eeg",) * 32 + ("ppg",)`) ensures `samav embed eda dens` fails fast via live `_load_subject_signal_npz()` with `EmbeddingError("No channels with modality='eda' found ...")`.

2. **Step 0: Stdlib HTTPS OpenNeuro Onboarding + Zero-Manual-Lookup Idempotent S3 Sync:**
   - *Validation:* CI enforces `uv lock --check` and strict boundary rules (`boto3` isolated to `src/samav/cloud/aws_adapter.py`). OpenNeuro exposes pinned snapshot file trees and raw objects directly over public HTTPS (`openneuro.org` and `s3.amazonaws.com`) with zero authentication or external CLI dependencies.
   - *Decision:* Implement `DensAdapter.onboard(source_path, s3_uri, dry_run)` in `src/samav/data/adapters/dens.py`:
     - Accepts either a local BIDS directory (`--source data/raw/dens`, or another pre-downloaded path after running `scripts/recover_dens_truncated.py`) or an automated stdlib `urllib.request` fetch (`--fetch-openneuro` guarded by `_AllowlistedRedirectHandler` against `allowed_download_hosts: ["openneuro.org", "s3.amazonaws.com"]`, enforcing `https://`, no userinfo, atomic `.part` writes, local SHA-256 skip-on-rerun, and `max_raw_file_bytes` / `max_raw_total_bytes` caps).
     - Resolves `(bucket, kms_key_arn, region)` automatically via `resolve_s3_config_from_env_or_terraform()` (CLI override $\rightarrow$ `SAMAV_RAW_*` env $\rightarrow$ `terraform -chdir=infra/bootstrap output -json`, Zero-Manual-Lookup rule) and syncs raw BIDS files idempotently via `ObjectStoragePort` (`SSE-KMS`) to `s3://<shared-raw-bucket>/dens/raw/<snapshot_tag>/` (skipped when `--skip-cloud` or `--synthetic` is set).
     - Writes backward-compatible `provenance.json` (`ProvenanceManifest`) recording `snapshot_tag`, `license`, `cardiac_source: "chest_ecg"`, `excluded_subjects`, `dropped_trials`, `subject_id_map` (`s01..sNN` $\rightarrow$ `sub-mit*`), `stimulus_id_map` (`<stem>` $\rightarrow$ `1..M`), and relative-path SHA-256 digests.

3. **Live Upstream `ds003751` Signal & BIDS Conditioning (`E129` `Cz` CAR, Sample-Unit `events.tsv`, Stem Alignment):**
   - *Live Verification Findings:*
     - Raw DENS `.set`/`.fdt` files contain `132` channels (`E1`–`E128`, `E129` `VREF`, `ECG`, `EMG`, `EMG_2`) at `250 Hz`. There is **no** channel labeled `"Cz"`; `Cz` is the online vertex reference stored at `E129` (`description: "VREF"`) as **identically `0.0` (`std == 0.0`)**, while `E1`–`E128` carry large unfiltered DC offsets (e.g., `-8,113 uV`). Extracting `E129` without Common-Average Re-Referencing (CAR) would fail `100%` of windows in `inspect_window_health()` (`flatline_std_epsilon = 1e-12`) and mismatch DEAP's CAR reference.
     - DENS `_task-emotion_events.tsv` stores `onset` in **`250 Hz` sample indices** (EEGLAB `EEG.event.latency`), **not** seconds (`bend - base` $\approx 20,000$ samples $= 80.0\text{ s}$; `vlnc - stm` $\approx 15,125$ samples $= 60.5\text{ s}$).
     - Subject subfolders mix uppercase and lowercase BIDS task tokens (`_task-Emotion_beh.tsv`, `_task-Emotion_eeg.{set,fdt}` vs. `_task-emotion_eeg.json`, `_task-emotion_events.tsv`), requiring case-insensitive BIDS suffix discovery on Linux/S3.
     - Out of `40` `sub-*` directories in `v1.0.6` (`v1.0.3` additionally lacks `.set`/`.fdt` for `sub-mit081` and `sub-mit108`), `6` subjects (`sub-mit074`, `sub-mit079`, `sub-mit080`, `sub-mit104`, `sub-mit106`, `sub-mit107`) have **no `beh/` directory or SAM ratings**, and empirical `.fdt` byte auditing revealed that **`31/40` `.fdt` files are truncated upstream** across `v1.0.0`–`v1.0.6` (`7` unrecoverable with `< 2.5%` signal and no baseline: `sub-mit054`, `sub-mit067`, `sub-mit072`, `sub-mit111`, `sub-mit113`, `sub-mit114`, `sub-mit116`). After trimming the `18` recoverable truncated prefixes to complete `float32` frames via `scripts/recover_dens_truncated.py` and dropping rare stimulus `sub-mit076:28` plus flatlined chest-ECG trials `sub-mit123:1,5`, the recovered cohort retains **`27` valid subjects** with `1–11` complete `60 s` trials (**`159` trials / `636` windows across `19` stimuli**, all `19` stimuli having $\ge 2$ subjects).
   - *Decision (Human-Approved Options 1A & 2A, Updated for Cleanup):*
     - Pin `snapshot_tag: "1.0.6"`, retain the `27` recoverable rated subjects / `159` complete `60 s` trials via stem-matched `stm` $\leftrightarrow$ `beh.tsv` alignment and opt-in variable-trial verification (`allow_variable_trials_per_subject: true`, `min_trials_per_subject: 1`, `expected_total_trials: 159`, `expected_unique_stimuli: 19`), and provide `configs/splits/dens.yaml` (`loso_folds: 5`, `lso_folds: 5`, `bi_disjoint_folds: 4`).
     - Apply whole-recording CAR across `E1`–`E129` (recovering non-zero CAR `Cz` at `E129`) and continuous-recording DC/drift conditioning in microvolts (`uV`) prior to anti-aliased `250 -> 128 Hz` polyphase resampling, map the 32 channels in exact DEAP `0..31` 10–20 order (`Luu & Ferree 2005` EGI-129 equivalence) + index `32` `ECG` (`modality: "ppg"`), and slice non-overlapping `3 s` (`384`-sample) resting baselines `[t * 384 : (t + 1) * 384]` from `base..bend`.

4. **Exact Live Hydra & Canonical Schema Parity (`configs/dataset/dens.yaml` & `signals/*.npz`):**
   - *Validation:* Live `samav embed`, `samav norm`, `samav teacher`, and `samav eval` compose Hydra overrides as `f"dataset={dataset}"` (`configs/dataset/<name>.yaml`), and live `verifier.py` / `eeg_pipeline.py` load `.npz` archives strictly using keys `("signals", "channel_names", "channel_modalities", "sample_rate_hz", "baseline_end_sample")` with `SUBJECT_ID_PATTERN = r"^s[0-9]{2}$"`.
   - *Decision:* Place DENS config at `configs/dataset/dens.yaml`, map retained sorted BIDS `sub-mit*` participants deterministically to `s01..s27` (recording the bijection in `provenance.json`), map sorted canonical stimulus stems to `1..19`, and emit exact `MANIFEST_ARROW_SCHEMA` Parquet + `signals/sXX.npz` archives.

5. **Zero-Block Pure-NumPy `--synthetic` Mode & Lazy `mne`/`scipy` Isolation:**
   - *Validation:* Core CPU environments (`uv sync --frozen` container check) install neither `mne` nor `scipy`, while `tests/test_boundaries.py` enforces strict AST and subprocess `sys.modules` isolation.
   - *Decision:* Keep `mne` and `scipy` strictly lazy-imported inside real-data methods of `src/samav/data/adapters/dens.py` (never top-level, and never imported during `--synthetic` runs). Ship pure-NumPy + stdlib `src/samav/data/adapters/dens_synthetic.py` generating deterministic multi-subject BIDS fixtures with balanced stimulus overlap ($\ge 2$ subjects/stimulus across all 4 SAM quadrants) so `samav data run/verify dens --synthetic`, `samav splits generate/verify dens --synthetic --k-folds 4`, `samav embed {eeg,ppg} dens --encoder mock --synthetic`, and `samav norm run/verify dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic` pass offline in $< 5\text{ s}$ without `mne` or `scipy`.

### 1.2 Locked DENS Snapshot, Variable-Trial & Signal-Conditioning Policy (`SPEC-1` & `SPEC-2` Resolved)

Per human review (`2026-12-30`) and empirical verification against live `OpenNeuroDatasets/ds003751` (`v1.0.3`–`v1.0.6`), `sub-mit003_task-Emotion_eeg.{set,fdt}`, and live `samav.splits` / verifiers, **Option 1A** and **Option 2A** are locked:

| Decision Area | Locked Choice | Rationale & Empirical Verification |
| :--- | :--- | :--- |
| **Upstream Snapshot & License Pin (`SPEC-1` — Option 1A)** | `version = "1.0.6"`, `license = "CC0-1.0_ODbL-1.0"` | `1.0.3` and `1.0.6` share identical `dataset_description.json` (`"License": "CC0"`), `README` (`ODbL`), and `LICENSE` MD5 (`70050bcd6964eb2a5e0149891fde89b3`), while `1.0.3` lacks `eeg/{.set,.fdt,.json}` for `sub-mit081` and `sub-mit108` (added in `1.0.4`). |
| **Variable-Trial Subject Retention (`SPEC-1` — Option 1A, Updated v0.5)** | Retain all **`27` recoverable rated subjects / `159` complete `>= 60.0 s` trials (`636` windows across `19` stimuli)** via `allow_variable_trials_per_subject = True` (`min_trials_per_subject = 1`, `max_trials_per_subject = 11`, `expected_total_trials = 159`) across `data`, `embeddings`, `normalization`, `teacher`, and `eval` verifiers | Six `sub-*` folders (`sub-mit074`, `079`, `080`, `104`, `106`, `107`) lack `beh/` ratings, and seven more (`sub-mit054`, `067`, `072`, `111`, `113`, `114`, `116`) are unrecoverably truncated upstream (`< 2.5%` of `.fdt`, no baseline). Recovering `18` truncated prefixes via `scripts/recover_dens_truncated.py` and dropping `sub-mit076:28` + `sub-mit123:1,5` (flatlined ECG) retains `27` subjects (`159` trials) with $\ge 2$ subjects on all `19` stimuli (`DEAP` remains strict `32 x 40`). |
| **`Bi-Disjoint` Split Fold Sizing (`SPEC-1` — Option 1A, Updated v0.5)** | `configs/splits/dens.yaml`: `loso_folds = 5`, `lso_folds = 5`, `bi_disjoint_folds = 4` (`require_both_classes = True`) | Live `samav.splits` (`seed=42`, `require_both_classes=True`) on the recovered `27 x 19` DENS manifest passes `loso` (`k=5`, `76–172` test windows), `lso` (`k=5`, `80–172` test windows), and `bi_disjoint` (`k=4`, `20–48` test windows; `min_test_win = 20` on fold 1 with `5` trials, `V=4/16`). |
| **EGI-129 `Cz` CAR & Continuous `0.5 Hz` High-Pass (`SPEC-2` — Option 2A)** | Restore `uV` (`* 1e6`), apply whole-recording CAR across `E1`–`E129` (`apply_eeg_car = True`), apply continuous zero-phase `0.5 Hz` order-2 Butterworth SOS high-pass before `250 -> 128 Hz` polyphase resampling, and map `Luu & Ferree (2005)` 32 channels in exact DEAP `0..31` order + `ECG` (`"ppg"`) | Raw DENS `.set`/`.fdt` records online reference `E129` (`VREF` / `Cz`) as identically `0.0` (`std == 0.0`) and `E1`–`E128` with unfiltered DC offsets (`~-8,113 uV`). Whole-recording CAR reconstructs non-zero CAR `Cz` matching DEAP's CAR spatial reference, and continuous-recording high-pass prevents slice-edge DC ringing. |
| **`80 s` Resting Baseline Slicing (`SPEC-2` — Option 2A)** | `baseline_sec = 3` (`baseline_end_sample = 384`, `expected_samples_per_trial = 8064`), non-overlapping `[t * 384 : (t + 1) * 384]` slices from `base..bend` | Eleven non-overlapping `3 s` slices (`33 s <= 80 s`) fit cleanly inside `base..bend` and preserve exact `(n_trials, 33, 8064)` geometry and FM patch-count parity with DEAP for `P1-S15` zero-shot `DEAP -> DENS` transfer. |

---

## 2. Objective and Scope

### 2.1 Objective
Build and verify `DensAdapter` to onboard **DENS (`ds003751`)** to shared encrypted S3 and canonicalize its EEG + chest ECG recordings into SAMAV's **P1-S03** format with full **P1-S04** / **P1-S08** / **P1-S09** / **P1-S10** compatibility, unblocking cross-dataset Teacher validation in **P1-S15**.

### 2.2 In Scope (P1-S14)
- **Hydra Configurations (`configs/dataset/dens.yaml` & `configs/splits/dens.yaml`):**
  - `configs/dataset/dens.yaml`: Pins `name: "dens"`, `version: "1.0.6"`, `openneuro_dataset_id: "ds003751"`, `license: "CC0-1.0_ODbL-1.0"`, `raw_sample_rate_hz: 250`, `sample_rate_hz: 128`, `window_sec: 30`, `step_sec: 10`, `baseline_sec: 3`, `trial_sec: 60`, `expected_samples_per_trial: 8064`, `highpass_hz: 0.5`, `apply_eeg_car: true`, `cardiac_source: "chest_ecg"`, `channels` (32 EGI-129 $\rightarrow$ DEAP-ordered 10–20 EEG channels + `ECG` mapped to `modality: ppg`), `excluded_subjects`, variable-trial bounds (`allow_variable_trials_per_subject`, `min_trials_per_subject`, `max_trials_per_subject`, `expected_total_trials`, `expected_unique_stimuli`, `require_stimulus_bijection: false`), `sam_cutoff: 5.0`, neutral band `[4.5, 5.5]`, `allowed_download_hosts: ["openneuro.org", "s3.amazonaws.com"]`, and operational/byte ceilings.
  - `configs/splits/dens.yaml`: Inherits/mirrors `configs/splits/default.yaml` with `loso_folds: 5`, `lso_folds: 5`, `bi_disjoint_folds: 4` (auto-selected when `dataset == "dens"` unless overridden via `--k-folds` or `-o splits=...`).
- **Schema & Verifier Extensions (Backward-Compatible With DEAP):**
  - `src/samav/config/schema.py`: Extend `DatasetChannelSpec` with optional `raw_name: str | None = None` and `DatasetConfig` with defaulted DENS/BIDS fields (`raw_sample_rate_hz`, `openneuro_dataset_id`, `license`, `cardiac_source`, `apply_eeg_car`, `highpass_hz`, `resting_baseline_min_sec`, `excluded_subjects`, `allow_variable_trials_per_subject`, `min_trials_per_subject`, `max_trials_per_subject`, `expected_total_trials`, `expected_unique_stimuli`, `require_stimulus_bijection`, `synthetic_stimulus_pool_size`, `max_raw_files`, `max_raw_file_bytes`, `max_raw_total_bytes`).
  - `src/samav/data/schemas.py`: Extend `SourceType` (`"local_bids"`, `"openneuro"`), `StimulusMappingMode` (`"bids_events_beh"`), `ProvenanceManifest` (relax `file_count` upper bound `le=512`; add optional defaulted `snapshot_tag`, `license`, `cardiac_source`, `excluded_subjects`, `dropped_trials`, `subject_id_map`, `stimulus_id_map`), and `DatasetAuditReport` (add optional defaulted `unique_stimuli`, `min_subjects_per_stimulus`, `min_trials_per_subject`, `max_trials_per_subject`, `excluded_subjects_count`, `dropped_trials_count`).
  - Update strict full-dataset window/baseline count helpers in `src/samav/data/verifier.py`, `src/samav/embeddings/verifier.py`, `src/samav/normalization/{pipeline,verifier}.py`, `src/samav/teacher/data_loader.py`, and `src/samav/eval/_io.py` to honor `DatasetConfig.resolved_expected_total_trials` and `allow_variable_trials_per_subject` without altering any existing DEAP behavior or cache hashes.
- **Modular Adapter & Pipeline (`src/samav/data/`):**
  - `src/samav/data/adapters/dens.py`: Implements `DatasetAdapter` (`DensAdapter`), providing `onboard()` (local BIDS validation or stdlib HTTPS OpenNeuro snapshot fetch, traversal/symlink/size guards, SHA-256 digests, `provenance.json`, idempotent SSE-KMS S3 upload), lazy `mne` EEGLAB `.set`/`.fdt` loading (`* 1e6 -> uV`) + pure-NumPy synthetic `.fdt` reader, whole-recording CAR (`E1..E129`) + DC/high-pass conditioning, anti-aliased `250 -> 128 Hz` resampling, `base..bend` $80\text{ s}$ resting block extraction, stem-matched `60 s` trial slicing, and `SubjectRecord` emission.
  - `src/samav/data/adapters/dens_synthetic.py`: Pure-NumPy + stdlib deterministic synthetic BIDS **DENS** generator (`generate_synthetic_dens_raw`).
  - `src/samav/data/pipeline.py`: Adds `DensPipelineRequest`, `DensPipelineResult`, and `run_dens_pipeline()` sharing staging, LOSO concordance, verification, atomic swap, and MLflow logging with `run_deap_pipeline()`.
- **Unified CLI Support (`src/samav/cli/main.py`):**
  - `uv run samav data run dens --source data/raw/dens [--skip-cloud] [--skip-dvc] [--dry-run] [--format text|json]`
  - `uv run samav data run dens --fetch-openneuro [--skip-cloud] [--skip-dvc] [--dry-run] [--format text|json]`
  - `uv run samav data run dens --synthetic [--subjects 4] [--skip-cloud] [--skip-dvc] [--dry-run] [--format text|json]`
  - `uv run samav data verify dens [--synthetic] [--strict-full] [--skip-dvc] [--format text|json]`
  - Auto-select `splits=dens` in `samav splits generate/verify dens` when no explicit `splits=` override is supplied.
- **SAMAV Workbench UI — Page 12 (`src/samav/ui/dens_inspector_helpers.py` & `src/samav/ui/pages/12_dens_inspector.py`):**
  - Pure helper module `dens_inspector_helpers.py` (`lstat()` `StatToken` caching, DEAP vs. DENS schema/modality/split-density parity summary, Plotly Valence–Arousal scatter, 4-quadrant bar, concordance table, and baseline vs. $30\text{ s}$ window waveform figure for `Fp1`, `Fp2`, `Cz`, `ECG`) rendered by `12_dens_inspector.py` and listed in `src/samav/ui/app.py`.
- **DVC, MLflow, Boundary Tests & Offline CI:**
  - Add `canonicalize_dens` stage to `dvc.yaml` (disjoint `outs: [data/processed/dens]`, `--skip-cloud --skip-dvc`).
  - Log DENS provenance tags (`dataset_name`, `dataset_version`, `dataset_source_type`, `dataset_license`, `cardiac_source`), stimulus-density metrics, and `audit_report.json` to dev **MLflow** (staying well within `MAX_RUN_PARAMS = 384`).
  - Update `tests/test_boundaries.py` (`ALLOWED_BOTO_TEST_FILES`, `allowed_audit_files`, `data_core_files`, lazy `mne`/`scipy` AST + subprocess `sys.modules` probes) and add `tests/test_dens_ingest.py`, `tests/test_dens_adapter.py`, `tests/test_ui_dens_inspector.py`, and synthetic DENS CLI smoke steps in `.github/workflows/ci.yml`.

### 2.3 Out of Scope (Deferred to Later Stories)
- Running full **DENS** cross-dataset Teacher evaluation (`DEAP` $\rightarrow$ `DENS` zero-shot transfer, native **DENS** Teacher training, and adapting `src/samav/features/` classical baselines for 0-EDA + `nk.ecg_process` chest ECG — deferred to `P1-S15`).
- Adding EDA channels to DENS (DENS has no EDA sensor; DEAP anchors 3-modality `full_multimodal`).
- Subject-identity linear probe audit (`P1-S16`) and final `@champion` Teacher freeze (`P1-S17`).

---

## 3. Modular Architecture and Repository Additions

### 3.1 High-Level Data Flow

```text
  OpenNeuro ds003751 (pinned v1.0.6 via stdlib HTTPS) OR Local BIDS Folder
        OR  dens_synthetic.py (--synthetic, pure NumPy + stdlib, zero mne/scipy)
                        |
                        v  (Step 0: DensAdapter.onboard() -> Zero-Manual-Lookup S3 sync)
        s3://samav-raw-shared-<account-id>/dens/raw/1.0.6/
           + data/[synthetic/]raw/dens/provenance.json
             (snapshot_tag, license, cardiac_source="chest_ecg",
              excluded_subjects, dropped_trials, subject_id_map, stimulus_id_map, SHA-256s)
                        |
                        v  (CLI: samav data run dens)
        src/samav/data/adapters/dens.py  (DatasetAdapter protocol)
           ├── Filter unrated/excluded subjects & align stm (250 Hz sample onset) <-> beh.tsv by stem
           ├── Read .set/.fdt (lazy mne -> uV; pure-NumPy .fdt in --synthetic)
           ├── Whole-recording CAR across E1..E129 (recovers non-zero Cz on E129) + 0.5 Hz HP/DC cond.
           ├── Extract 32 DEAP-ordered 10-20 EEG channels + 1 chest ECG ("ppg") & resample 250 -> 128 Hz
           ├── Slice non-overlapping 3s (384-sample) baselines from 80s base..bend + 60s (7680-sample) trials
           └── Compute LOSO peer-concordance (audit_*) & run 100% schema-identical verifier
                        |
                        v  (Atomic sibling .staging-<uuid> swap under .pipeline.lock)
        data/[synthetic/]processed/dens/
           ├── signals/s01..sNN.npz   (signals: (n_trials, 33, 8064) float32 @ 128 Hz,
           │                           channel_names, channel_modalities, sample_rate_hz=128,
           │                           baseline_end_sample=384)
           ├── manifest.parquet       (exact MANIFEST_ARROW_SCHEMA parity with DEAP P1-S03)
           └── audit_report.json      (includes unique_stimuli, min_subjects_per_stimulus, trial bounds)
                        |
            +-----------+-----------+
            v                       v
  CLI: samav data verify dens     UI: Page 12 (12_dens_inspector.py + dens_inspector_helpers.py)
            |
            v
  Zero-rewrite P1-S04 splits (splits=dens) -> P1-S08/09 embed (eeg/ppg) -> P1-S10 norm -> P1-S15 eval
```

### 3.2 New & Updated Files

```text
samav/
├── configs/
│   ├── dataset/
│   │   └── dens.yaml                      # New: pinned ds003751 v1.0.6, EGI-129->10-20 map, bounds
│   └── splits/
│       └── dens.yaml                      # New: loso=5, lso=5, bi_disjoint=4 for sparse 34x20 matrix
├── dvc.yaml                               # Updated: adds disjoint canonicalize_dens stage
├── .github/workflows/ci.yml               # Updated: adds synthetic dens data/splits/embed/norm smoke
├── src/samav/
│   ├── config/
│   │   └── schema.py                      # Updated: backward-compatible DENS/BIDS DatasetConfig fields
│   ├── data/
│   │   ├── adapters/
│   │   │   ├── __init__.py                # Updated: exports DeapAdapter & DensAdapter
│   │   │   ├── dens.py                    # New: DatasetAdapter impl (stdlib HTTPS + lazy mne/scipy)
│   │   │   └── dens_synthetic.py          # New: pure-NumPy + stdlib synthetic BIDS DENS generator
│   │   ├── schemas.py                     # Updated: backward-compatible BIDS Provenance & Audit fields
│   │   ├── pipeline.py                    # Updated: adds DensPipelineRequest/Result & run_dens_pipeline
│   │   └── verifier.py                    # Updated: supports variable trials/subject & density metrics
│   ├── embeddings/
│   │   └── verifier.py                    # Updated: uses DatasetConfig.resolved_expected_total_trials
│   ├── normalization/
│   │   ├── pipeline.py                    # Updated: variable-trial baseline centroid count guard
│   │   └── verifier.py                    # Updated: variable-trial Gate 5 centroid count guard
│   ├── teacher/
│   │   └── data_loader.py                 # Updated: uses DatasetConfig.resolved_expected_total_trials
│   ├── eval/
│   │   └── _io.py                         # Updated: uses DatasetConfig.resolved_expected_total_trials
│   ├── cli/
│   │   └── main.py                        # Updated: adds `samav data run/verify dens` & `splits=dens`
│   └── ui/
│       ├── app.py                         # Updated: lists Page 12 DENS Inspector
│       ├── dens_inspector_helpers.py      # New: pure StatToken-cached DENS & DEAP-parity UI helpers
│       └── pages/
│           └── 12_dens_inspector.py       # New: Page 12 DENS Inspector & DEAP Parity Card
└── tests/
    ├── test_dens_ingest.py                # New: moto S3 onboarding, HTTPS guards, BIDS edge cases
    ├── test_dens_adapter.py               # New: CAR/E129, resampling, schema parity, downstream smoke
    ├── test_ui_dens_inspector.py          # New: helper unit tests + AppTest smoke/empty/corrupt states
    └── test_boundaries.py                 # Updated: lazy mne/scipy probes, boto test & audit allowlists
```

---

## 4. Functional Requirements

### FR-1: Step 0 Automated Raw BIDS Onboarding & Idempotent S3 Sync (`DensAdapter.onboard`)
- **Input Modes (Mutually Exclusive):**
  1. `--source <local_bids_dir>`: Validates an existing local BIDS directory (`dataset_description.json`, `participants.tsv`, `sub-*/eeg/*_eeg.{set,fdt,json}`, `sub-*/eeg/*_events.tsv`, and optional `sub-*/beh/*_beh.tsv` using case-insensitive BIDS suffix matching).
  2. `--fetch-openneuro`: Queries OpenNeuro's pinned snapshot manifest for `openneuro_dataset_id` (`"ds003751"`) and `version` (`"1.0.6"`) over HTTPS using stdlib `urllib.request` + `_AllowlistedRedirectHandler` (`allowed_download_hosts: ("openneuro.org", "s3.amazonaws.com")`), downloading files atomically via `.part` temp files into `data/raw/dens/` and skipping any existing non-symlink file whose size/SHA-256 already matches.
  3. `--synthetic`: Generates deterministic synthetic BIDS files under `data/synthetic/raw/dens/` via `generate_synthetic_dens_raw()` (`--subjects` in `[min_synthetic_subjects, max_synthetic_subjects]`, default `4`).
- **Security & Resource Guards:**
  - Reject symlinks anywhere in the BIDS directory tree, reject relative path escapes (`not resolved.is_relative_to(raw_root)`), and validate EEGLAB `.set` `datfile` references as bare filenames confined to the same `sub-*/eeg/` directory before loading.
  - Enforce `max_raw_files`, `max_raw_file_bytes`, `max_raw_total_bytes`, and `download_timeout_seconds` from `DatasetConfig`.
- **Subject QA Filtering & Trial Alignment Audit:**
  - Deterministically exclude configured `excluded_subjects` plus any `sub-*` directory missing `beh/*_beh.tsv` (`13` total excluded: `6` unrated `sub-mit074`, `079`, `080`, `104`, `106`, `107` + `7` unrecoverable truncated `sub-mit054`, `067`, `072`, `111`, `113`, `114`, `116`), recording every excluded BIDS ID and reason in `provenance.json`.
  - Parse `_events.tsv` with `onset` interpreted in **`raw_sample_rate_hz` (`250 Hz`) samples** (verifying `0 <= onset_sample < total_recording_samples` and `bend - base >= resting_baseline_min_sec * raw_sample_rate_hz`).
  - Match each `trial_type == "stm"` event to `_beh.tsv` by canonical stimulus stem (`label.rsplit("_", 1)[0] == stimuliName.rsplit(".", 1)[0]`), dropping and logging in `provenance.json` (`dropped_trials`) any `stm` event lacking a matching `_beh.tsv` row or having `< trial_sec * raw_sample_rate_hz` (`15,000` samples = `60.0 s`) remaining before end-of-recording (e.g., `sub-mit108` trial 11 `29.89 s`). During upstream truncation recovery (`scripts/recover_dens_truncated.py`), rare stimulus `sub-mit076:28` and flatlined chest-ECG trials `sub-mit123:1,5` are also removed from `_events.tsv`.
  - Map retained sorted BIDS subject IDs (`sub-mit003`, ...) to `s01..s27` (`subject_id_map`) and sorted unique retained stimulus stems (`1`, `12`, ..., `neutral_2`) to `1..19` (`stimulus_id_map`).
- **Zero-Manual-Lookup Encrypted S3 Sync:**
  - When `not skip_cloud and not synthetic`, resolve `(bucket, kms_key_arn, aws_region)` via `resolve_s3_config_from_env_or_terraform()` and upload raw BIDS files + `provenance.json` idempotently via `ObjectStoragePort` (`SSE-KMS`) to `s3://<bucket>/dens/raw/<version>/<rel_posix_path>` (skipping upload when remote object already exists with matching digest/size; returning `s3_raw_sync_status = "dry_run"` on `--dry-run`).

### FR-2: Signal Conditioning, EGI-129 $\rightarrow$ 32-Ch 10–20 Mapping & Canonical Schema Parity
- **EEG & Cardiac Conditioning (`DensAdapter.load_subject`):**
  - On real BIDS runs (`source_type in {"local_bids", "openneuro"}`), lazy-import `mne` (`mne.io.read_raw_eeglab(..., preload=True, verbose="ERROR")`) and `scipy.signal.resample_poly` / `butter` / `sosfiltfilt` (raising `DataIngestionError` with `uv sync --group biosignal` guidance if `mne` is absent). Scale `mne` EEG/ECG Volts by `1e6` to microvolts (`uV`).
  - Verify presence of all `129` EGI EEG channels (`E1`–`E129`) and `ECG` (ignoring `EMG` / `EMG_2`).
  - When `dataset_cfg.apply_eeg_car` is `True`, apply whole-recording Common-Average Re-Referencing across all `129` EGI EEG channels (`eeg_129 -= np.mean(eeg_129, axis=0, keepdims=True)`), reconstructing non-zero CAR `Cz` on `E129` (`VREF`).
  - Apply zero-phase whole-recording high-pass conditioning (`dataset_cfg.highpass_hz = 0.5 Hz`, order-2 Butterworth SOS, or mean-detrend in pure-NumPy synthetic mode) across the continuous recording **before** anti-aliased resampling (`250 Hz -> 128 Hz`, polyphase `up=64, down=125`) and trial slicing so window boundaries contain zero DC-step ringing.
  - Extract the locked 32-channel EGI-129 $\rightarrow$ 10–20 subset in exact DEAP channel order (`Fp1: E22`, `AF3: E23`, `F3: E24`, `F7: E33`, `FC5: E28`, `FC1: E13`, `C3: E36`, `T7: E45`, `CP5: E47`, `CP1: E37`, `P3: E52`, `P7: E58`, `PO3: E67`, `O1: E70`, `Oz: E75`, `Pz: E62`, `Fp2: E9`, `AF4: E3`, `Fz: E11`, `F4: E124`, `F8: E122`, `FC6: E117`, `FC2: E112`, `Cz: E129`, `C4: E104`, `T8: E108`, `CP6: E98`, `CP2: E87`, `P4: E92`, `P8: E96`, `PO4: E77`, `O2: E83`) followed by channel `32`: `ECG` (`modality: "ppg"`).
- **Exact Canonical `.npz` & `manifest.parquet` Contract (`P1-S03` Parity):**
  - Every `signals/<subject_id>.npz` (`allow_pickle=False`) must contain exact keys:
    - `signals`: contiguous `float32` array `(n_trials_subject, 33, 8064)` at `128 Hz` (`384` baseline samples + `7,680` stimulus samples).
    - `channel_names`: `<U16` array of the 32 10–20 EEG names + `"ECG"`.
    - `channel_modalities`: `<U8` array `["eeg"] * 32 + ["ppg"]`.
    - `sample_rate_hz`: `int32(128)`.
    - `baseline_end_sample`: `int32(384)`.
  - `manifest.parquet` must match `MANIFEST_ARROW_SCHEMA` (all 26 non-nullable columns, zstd-compressed, `window_id` contiguous `0..N-1` ordered by `(subject_id, trial_idx, window_idx)`), with SAM `valence_raw` and `arousal_raw` binarized via `map_sam_labels()` (`cutoff=5.0`, `high_inclusive=True`, neutral band `[4.5, 5.5]`), `dominance_raw` (`1–9`) and `liking_raw` (`1–5`) validated finite `float32`, and evaluation-only `audit_*` columns populated via `compute_loso_concordance()`.

### FR-3: 80-Second Resting Baseline Slicing & Subject $\times$ Stimulus Density Audit
- Slice each subject's resampled `80 s` (`~10,240`-sample @ `128 Hz`) resting-state block (`base` $\rightarrow$ `bend`) into deterministic non-overlapping `3 s` (`384`-sample) segments `[t * 384 : (t + 1) * 384]` for trial `t = 0 .. n_trials_subject - 1` (`max 11 * 384 = 4,224 <= 10,240` samples) and prepend each segment to its resampled `60 s` (`7,680`-sample) stimulus trial so `signals[t, :, :384]` is resting baseline and `signals[t, :, 384:8064]` is the stimulus clip (`4` windows of `30 s` at `10 s` step: `[384, 4224)`, `[1664, 5504)`, `[2944, 6784)`, `[4224, 8064)`).
- Record `unique_stimuli`, `min_subjects_per_stimulus` (enforcing `>= 2` so LOSO peer-concordance is well-defined on every stimulus), `min_trials_per_subject`, `max_trials_per_subject`, `excluded_subjects_count`, and `dropped_trials_count` in `DatasetAuditReport` (`audit_report.json`) and MLflow metrics.

### FR-4: Unified CLI Verification & Downstream Pipeline Compatibility
```bash
# 1. Synthetic mode (CI / offline laptops, zero mne/scipy required, < 5 s)
uv run samav data run dens --synthetic --subjects 4 --skip-cloud --skip-dvc
uv run samav data verify dens --synthetic --format text

# 2. Downstream zero-rewrite smoke on synthetic DENS
uv run samav splits generate dens --synthetic --k-folds 4 --skip-cloud --skip-dvc
uv run samav splits verify dens --synthetic --skip-dvc
uv run samav embed eeg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav embed ppg dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav norm run dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc

# 3. Real DENS dataset (automated OpenNeuro fetch or local BIDS folder)
uv run samav data run dens --fetch-openneuro
uv run samav data run dens --source data/raw/dens
uv run samav data verify dens --format json
```
- All `samav data run/verify dens` commands support `--format text|json`, `-o/--override`, `--dry-run` (on `run`), and exit non-zero on any `SamavError` or failed verification gate.

### FR-5: SAMAV Workbench UI — Page 12 (`12_dens_inspector.py` & `dens_inspector_helpers.py`)
- Pure data/plotting logic lives in `src/samav/ui/dens_inspector_helpers.py` (`StatToken` `lstat()` cache keys, zero top-level `streamlit` widget calls, zero `cli`/`hydra`/`boto3`/`mlflow`/`torch`/`mne` imports) and is rendered by `src/samav/ui/pages/12_dens_inspector.py` (`dens_*` session-state keys):
  1. **Health, Provenance & DEAP Parity Cards:** Displays `PASS`/`FAIL` banner, subjects (`actual/expected` + excluded count), total windows, `NaN/Inf | Flatlines`, `DVC / S3` status, **Schema Parity vs. DEAP (`PASS`/`FAIL` on `MANIFEST_ARROW_SCHEMA`, `128 Hz`, `384`-sample baseline, 32 identical 10–20 EEG names)**, **Modality Profile (`32 EEG + 1 ECG [ppg], 0 EDA`)**, and **Split-Density Audit (`unique_stimuli`, `min_subjects_per_stimulus`, `min..max trials/subject`)**.
  2. **Sidebar Pipeline Controls:** Scope toggle (`Synthetic DENS` / `Real DENS`), synthetic subject slider (`2..max_synthetic_subjects`, default `4`), loopback-only workspace-confined local BIDS folder path input (`SAMAV_UI_HOST` loopback guard), `Skip Cloud (S3 / MLflow)` checkbox, and **Run DENS Canonicalization** button. Distinguishes missing artifacts (`st.info`) from corrupt/symlinked artifacts (`st.error`).
  3. **Label & Concordance Audit Tab (Plotly):** Non-destructive neutral-band preview toggle, Valence–Arousal scatter (`5.0` cutoffs, `[4.5, 5.5]` shaded band), 4-quadrant balance bar chart, and Concordant vs. Discordant breakdown table by `stimulus_id` (displaying canonical stimulus stem from `provenance.json` when available).
  4. **Waveform Sanity Inspector Tab (Plotly):** Select `subject_id`, `stimulus_id` (`trial_idx`), and `window_idx` to plot `-3..0 s` resting baseline vs. `30 s` stimulus window waveforms (`uV`) across `Fp1`, `Fp2`, `Cz` (verifying non-zero CAR reconstruction), and `ECG`.

---

## 5. Foundational MLOps, Layer Isolation, and CI/CD Hooks

- **Disjoint DVC Stage (`dvc.yaml`):** Adds `canonicalize_dens` (`cmd: uv run samav data run dens --source data/raw/dens --skip-cloud --skip-dvc`, `deps: [configs/dataset/dens.yaml, src/samav/data, data/raw/dens]`, `outs: [data/processed/dens]`), completely disjoint from `canonicalize_deap` and covered by `.gitignore` (`data/raw/`, `data/processed/`).
- **MLflow Lineage (`MAX_RUN_PARAMS = 384` Guarded):** Logs run `dens-canon-<source_type>` with tags (`dataset_name="dens"`, `dataset_version`, `dataset_source_type`, `dataset_license`, `cardiac_source="chest_ecg"`), integrity/quadrant/neutral/concordance/stimulus-density metrics, and `audit_report.json` artifact (`< 220` flattened params, well below `MAX_RUN_PARAMS = 384`).
- **Boundary Isolation (`tests/test_boundaries.py`):**
  - Adds `src/samav/data/adapters/dens.py` and `dens_synthetic.py` to `data_core_files` (no `hydra`, `omegaconf`, `boto3`, `mlflow`, `streamlit`, `plotly`, `typer`).
  - Asserts `dens_synthetic.py`, `pipeline.py`, `dens_inspector_helpers.py`, and `12_dens_inspector.py` have **zero** `mne`, `scipy`, or `torch` imports, and `dens.py` has **zero top-level** `mne` or `scipy` imports (verified via AST body scan and subprocess `sys.modules` probe).
  - Adds `tests/test_dens_ingest.py` to `ALLOWED_BOTO_TEST_FILES` and `dens_inspector_helpers.py` / `12_dens_inspector.py` to `allowed_audit_files` for `audit_is_concordant`.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Runs `pytest` (`test_dens_ingest.py`, `test_dens_adapter.py`, `test_ui_dens_inspector.py`, `test_boundaries.py`), `dvc dag` validation, and an end-to-end synthetic DENS CLI smoke step (`data run/verify dens` $\rightarrow$ `splits generate/verify dens --k-folds 4` $\rightarrow$ `embed eeg/ppg dens --encoder mock` $\rightarrow$ `norm run/verify dens --modality all`, plus asserting `samav embed eda dens --encoder mock --synthetic` exits non-zero).

---

## 6. Technology Stack (Scoped to P1-S14)

| Tool / Library | Target Version | Dependency Group | Role in P1-S14 |
| :--- | :--- | :--- | :--- |
| **Python** | `3.12.x` | Core | Locked runtime environment via `uv` (`urllib.request` HTTPS OpenNeuro onboarding). |
| **NumPy & PyArrow** | `>= 2.1` / `>= 18.0` | Core | Pure-CPU `dens_synthetic.py`, `.npz` archives, and `manifest.parquet` I/O. |
| **Pydantic & Hydra** | `>= 2.14` / `>= 1.3.8` | Core | Strict v2 schema validation and config-driven `configs/dataset/dens.yaml` + `configs/splits/dens.yaml`. |
| **MNE-Python & SciPy** | `>= 1.8` / `>= 1.14` | `biosignal` (optional, lazy) | Lazy-loaded strictly on real BIDS `.set`/`.fdt` runs for EEGLAB reading, `0.5 Hz` SOS filtering, and `250 -> 128 Hz` polyphase resampling. |
| **Typer & Rich** | `>= 0.15` / `>= 14.0` | Core | Extends `samav data run/verify` and `samav splits` CLI for `dens`. |
| **DVC & MLflow** | `>= 3.67.1` / `>= 3.18.0` | `mlops` / Core | Versions canonical `data/processed/dens/` and logs provenance/density metrics. |
| **Streamlit & Plotly** | `>= 1.40` / `>= 5.24` | `ui` (optional) | Renders Page 12 (`12_dens_inspector.py`) via `dens_inspector_helpers.py`. |
| **Pytest & moto** | `>= 8.0` / `>= 5.0` | `dev` | Runs offline synthetic, BIDS edge-case, UI `AppTest`, and mocked S3 SSE-KMS onboarding tests. |

---

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S14 is complete when **all** criteria below pass:

- [ ] **Step 0 Onboarding, Security & Provenance:** `DensAdapter.onboard()` validates local or HTTPS-fetched BIDS directories, enforces host-allowlist/symlink/traversal/byte-cap guards, writes `provenance.json` with pinned `version`, `license`, `cardiac_source`, `excluded_subjects`, `dropped_trials`, `subject_id_map`, and `stimulus_id_map`, and passes `moto`-mocked SSE-KMS idempotent S3 upload tests (`tests/test_dens_ingest.py`).
- [ ] **Signal Conditioning & Canonical Schema Parity:** `dens` `manifest.parquet` (`MANIFEST_ARROW_SCHEMA`) and `signals/sXX.npz` (`signals`, `channel_names`, `channel_modalities`, `sample_rate_hz=128`, `baseline_end_sample=384`) pass `verify_dataset()` with 33 channels (32 CAR-referenced DEAP-ordered 10–20 EEG channels including non-zero `Cz` reconstructed from `E129` + 1 `ECG` mapped to `"ppg"`) and zero `NaN`/Inf/flatlines.
- [ ] **One-Command Pure-CPU Synthetic Run & Verify:** `uv run samav data run dens --synthetic --subjects 4 --skip-cloud --skip-dvc` and `uv run samav data verify dens --synthetic --format json` exit `0` in $< 5\text{ s}$ on CPU with neither `mne` nor `scipy` imported.
- [ ] **Zero-Rewrite Downstream Smoke:** Synthetic `dens` passes `samav splits generate/verify dens --synthetic --k-folds 4 --skip-cloud --skip-dvc`, `samav embed {eeg,ppg} dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc`, `samav embed verify dens --modality {eeg,ppg} --encoder mock --synthetic --skip-dvc`, and `samav norm run/verify dens --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc`, while `samav embed eda dens --encoder mock --synthetic --backend local --skip-cloud --skip-dvc` fails cleanly with `EmbeddingError`.
- [ ] **Workbench Page 12:** `12_dens_inspector.py` + `dens_inspector_helpers.py` render health/provenance cards, DEAP parity & split-density checks, Valence–Arousal/quadrant/concordance plots, and baseline-vs-window waveforms (`Fp1`, `Fp2`, `Cz`, `ECG`), covered by `tests/test_ui_dens_inspector.py`.
- [ ] **CI, DVC & Layer Isolation Green:** `ruff format --check .`, `ruff check .`, `mypy`, `pytest`, `dvc dag`, and `.github/workflows/ci.yml` all pass offline with zero AWS credentials and zero `mne`/`scipy` leakage into core CPU/UI paths.

---

## 8. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S14 |
| :--- | :--- | :--- |
| **`E129` (`Cz` VREF) All-Zero Flatline in Raw DENS `.fdt`** | Raw EGI NetStation records online reference `E129` (`Cz`) as `0.0`, which would fail `100%` of windows in `inspect_window_health()` and mismatch DEAP's CAR reference. | Apply whole-recording Common-Average Re-Referencing across `E1..E129` before 32-ch extraction, recovering true non-zero CAR `Cz` (`-mean(E1..E129)`), and verify `std(Cz) > flatline_std_epsilon`. |
| **DENS `events.tsv` `onset` Stored in `250 Hz` Samples (Not Seconds)** | Treating `onset` (`~101,163`) as seconds overflows the `~2,696 s` recording on trial 1. | Parse `events.tsv` `onset` explicitly as `250 Hz` samples, cross-check `bend - base` against `resting_baseline_min_sec`, and bound-check every trial slice against `total_samples`. |
| **Mixed-Case BIDS Filenames (`task-Emotion` vs. `task-emotion`)** | Hardcoded case fails on case-sensitive Linux filesystems and S3 keys. | Discover per-subject BIDS files via case-insensitive suffix matching (`_beh.tsv`, `_eeg.set`, `_eeg.fdt`, `_eeg.json`, `_events.tsv`) while preserving exact filenames in `provenance.json` and S3 keys. |
| **Missing `beh/` Folders (6 Subjects) & Variable Trials (`1–11`)** | Rectangular `40 x 11` assumption crashes onboarding and downstream verifiers; rare stimulus `28.mp4` ends up with `1` subject after truncation recovery (`compute_loso_concordance` failure). | Deterministically exclude unrated/unrecoverable subjects (`13` total) and rare/truncated/flatline trials with audit logging; support `allow_variable_trials_per_subject` + `expected_total_trials: 159` across verifiers (locked **Option 1A**, updated v0.5). |
| **Upstream OpenNeuro `ds003751` `.fdt` Truncation (`31/40` Files)** | OpenNeuro serves truncated `.fdt` files across `v1.0.0`–`v1.0.6` (`7` unrecoverable `< 2.5%` files; `18` keep early trials only, introducing session-position bias and `1`-trial subjects `sub-mit082`, `097`, `099`); `sub-mit123` also has `2` flatlined chest-ECG trials (`1`, `5`). | Recover complete `float32` prefix frames and valid `base..bend`/`stm` trials atomically via `scripts/recover_dens_truncated.py` (removing `sub-mit076:28` and `sub-mit123:1,5`), document limitation for `P1-S15`, and contact Dr. Mishra for untruncated upstream files so the cohort can be re-run cleanly if restored. |
| **Sparse `27 x 19` Subject $\times$ Stimulus Matrix on `Bi-Disjoint`** | Diagonal cells at `k=4` are small/skewed (`min_test_win = 20` on fold 1, `5` trials, `V=4/16`). | Ship `configs/splits/dens.yaml` with `loso_folds: 5`, `lso_folds: 5`, `bi_disjoint_folds: 4` (`require_both_classes: true`), and evaluate pooled out-of-fold metrics in `P1-S15`. |
| **Missing EDA Channel Confusion** | Attempting `samav embed eda dens` or `full_multimodal` on DENS could fail opaquely. | Omit `"eda"` from `channel_modalities` so `samav embed eda dens` fails fast with `EmbeddingError`; display explicit `0 EDA` badge on Page 12. |

---

## 9. Glossary

| Acronym / Term | Definition |
| :--- | :--- |
| **BIDS** | Brain Imaging Data Structure (standardized folder/metadata format used by OpenNeuro). |
| **CAR** | Common-Average Reference (spatial EEG re-referencing across `E1`–`E129` that reconstructs non-zero `Cz` from online reference `E129`/`VREF`). |
| **CC0 / ODbL** | Creative Commons Zero (public domain) / Open Database License. |
| **CI** | Continuous Integration (GitHub Actions). |
| **CLI** | Command-Line Interface (`samav` via Typer + Rich). |
| **DEAP** | Database for Emotion Analysis using Physiological Signals (primary Phase 1 3-modality dataset). |
| **DENS** | Dataset on Emotion with Naturalistic Stimuli (OpenNeuro `ds003751` / NEMAR `on003751`, secondary Phase 1 2-modality `EEG + ECG` cross-dataset). |
| **DVC** | Data Version Control. |
| **ECG** | Electrocardiography (electrical heart activity; mapped to the canonical cardiac `"ppg"` modality slot for NormWear-2). |
| **EDA** | Electrodermal Activity (absent in DENS; covered by DEAP). |
| **EEG** | Electroencephalography (brainwave signals). |
| **EGI-129** | Electrical Geodesics Inc. 128-channel HydroCel high-density EEG sensor net (`E1`–`E128`) plus online vertex reference `E129` (`VREF` / `Cz`). |
| **LOSO / LSO** | Leave-One-Subject-Out / Leave-Stimulus-Out cross-validation protocols. |
| **MLflow** | Open-source experiment tracking and model registry platform. |
| **NEMAR** | Neuroelectromagnetic Data Archive and Tools Resource (EEG-focused mirror of OpenNeuro). |
| **PPG** | Photoplethysmography (optical blood volume pulse; SAMAV's canonical cardiac modality label). |
| **SAM** | Self-Assessment Manikin ($1\text{--}9$ pictorial self-report rating scale). |
| **SHA-256** | Secure Hash Algorithm 256-bit (cryptographic integrity checksum). |
| **SSE-KMS** | Server-Side Encryption with AWS Key Management Service. |
| **UI** | User Interface (Streamlit + Plotly SAMAV Workbench). |
