---
title: "SAMAV Feature Spec P1-S15: Cross-Dataset Teacher Validation (DENS)"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.3"
story_id: "P1-S15"
version: "0.3"
status: "Ready for Implementation"
date: 2026-12-31
tags:
  - SAMAV
  - phase-1
  - R1-3
  - feature-spec
  - P1-S15
  - DENS
  - cross-dataset
  - zero-shot-transfer
  - evaluation
  - MLOps
  - streamlit
aliases:
  - P1-S15 Spec
  - FS-P1-S15
  - SAMAV P1-S15 Cross-Dataset Validation
---

# Feature Spec P1-S15: Cross-Dataset Teacher Validation (DENS)

> [!abstract] Feature Summary
> This specification defines **P1-S15 (v0.3)**, the third story of **SAMAV Release R1.3**. It validates SAMAV's Multimodal Teacher ($L_T$) beyond **DEAP** using the canonicalized **DENS (`ds003751@1.0.6`)** cohort from **P1-S14 (v0.5)** (`27` retained subjects, `159` complete `60 s` trials, `636` windows across `19` stimuli, `32` CAR-referenced DEAP-ordered 10–20 EEG channels + `1` chest `ECG` mapped to `"ppg"`, `0` EDA). It delivers two complementary, leak-free cross-dataset proofs: **(1) Track A — Native DENS Validation**, adapting **P1-S06** (`src/samav/features/`) for `cardiac_source == "chest_ecg"` (`neurokit2.ecg_process`) and `0`-EDA datasets while reusing **P1-S04**, **P1-S08/09**, **P1-S10**, **P1-S11**, and **P1-S12** (`splits=dens`: `5`-fold `LOSO`/`LSO`, `4`-fold `Bi-Disjoint`) with zero pipeline duplication; and **(2) Track B — Zero-Shot Cross-Dataset Transfer (`DEAP -> DENS`)**, evaluating frozen **DEAP** `.safetensors` Teacher checkpoints (`best_val.safetensors` and `final_epoch.safetensors`) via a $100\%$ `torch`/`scipy`/`sklearn`-free pure-NumPy inference & bootstrap engine (`src/samav/eval/transfer.py`) directly on unlabeled-resting-centered DENS EEG and raw DENS cardiac embeddings standardized strictly with **source DEAP** `fold_stats.parquet` (touching zero DENS split files and zero DENS labels during scaling). It is verifiable via `samav eval transfer` / `samav eval verify-transfer` and **Page 13 (`13_cross_dataset_validation.py`)** in the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S15` |
| **Version** | `0.3` (Spec-reviewed & approved against live `P1-S06`–`P1-S14 v0.5` contracts: locked **Option 1A** above-chance zero-shot transfer rollup + 3 explicit sub-verdicts + 4-gate integrity CLI/CI exit policy consistent with `P1-S13` Option 2A; `SPEC-1`–`SPEC-10` closed) |
| **Phase / Release** | Phase 1 / R1.3 (Multi-Sensor & Cross-Dataset Teacher — DEAP + DENS) |
| **Dependencies** | `P1-S06` (Classical Baselines), `P1-S07` (Hybrid GPU Compute), `P1-S08`/`P1-S09` (EEG & PPG FM Caches), `P1-S10` (Baseline Normalization), `P1-S11` (Multimodal Teacher Training), `P1-S12` (Paired Subject-Level Bootstrap CI & Concordance), `P1-S13` (3-Modality DEAP Reference & `R1.3` Eval Conventions), `P1-S14` (DENS `v0.5` Canonicalization & `splits=dens`) |
| **Unblocks** | `P1-S17` (Automated Gate 1 Check & `@champion` Teacher Freeze) |

---

## 1. Solution Validation & Design Decisions

### 1.1 Core Engineering Decisions

Five architectural decisions were validated against SAMAV's *"start simple, modular, zero-leakage"* philosophy and live **P1-S06**–**P1-S14 (v0.5)** contracts:

1. **Two Complementary Cross-Dataset Proofs (Track A Native DENS + Track B Zero-Shot `DEAP -> DENS`):**
   - *Validation:* Native DENS training proves the frozen-FM fusion architecture generalizes to EGI-129 $\rightarrow$ 10–20 EEG and chest ECG (`nk.ecg_process` reference), whereas zero-shot `DEAP -> DENS` transfer tests whether the *learned DEAP representation and decision heads* transfer across labs, demographics, EEG amplifiers (BioSemi-32 vs. EGI-129), and cardiac sensors (finger optical BVP/PPG vs. chest electrical ECG) with zero target fine-tuning.
   - *Decision:*
     - **Track A (Native DENS):** Auto-compose `dataset=dens` and `splits=dens` (`loso=5`, `lso=5`, `bi_disjoint=4`) across `samav splits`, `samav baselines`, `samav embed {eeg,ppg}`, `samav norm`, `samav teacher`, and `samav eval run dens` with zero pipeline duplication, and fail fast with a clear `TeacherError` if `mode="full_multimodal"` is requested on a `0`-EDA dataset.
     - **Track B (Zero-Shot `DEAP -> DENS`):** Add `src/samav/eval/transfer.py` + `src/samav/eval/_safetensors_infer.py` to load frozen source (`deap`) `.safetensors` checkpoints across `("loso", "lso", "bi_disjoint")` $\times$ `("vk", "final")`, apply source-DEAP fold z-score stats to target (`dens`) embeddings, ensemble fold probabilities in `float64`, and compute paired subject-level bootstrap $95\%$ CIs ($B = 2{,}000$) and DENS consensus concordance across all `27` DENS subjects (`636` windows).

2. **$100\%$ `torch`/`safetensors`/`scipy`-Free Pure-NumPy Checkpoint Inference Preserving `src/samav/eval/` Layer Isolation:**
   - *Validation:* Live `tests/test_boundaries.py` and `Solution Specificaiton.md` §6.1 enforce that **every** module under `src/samav/eval/` and `src/samav/cli/eval.py` is $100\%$ free of `torch`, `safetensors`, `scipy`, `sklearn`, `pandas`, and `samav.teacher` so base CPU containers (`uv sync --frozen`) can run evaluation and verification without `[gpu]` packages. Both `trainer_torch.py` and `trainer_mock.py` save wire-identical F32 `.safetensors` files (`best_val.safetensors`, `final_epoch.safetensors`) for `TeacherFusionNet` (a 2-layer MLP with `LayerNorm(eps=1e-5)` and `GELU`; `Dropout` is identity in `.eval()`).
   - *Decision:* Implement a bounded, pure-Python/NumPy F32 `.safetensors` reader and `TeacherFusionNet` inference helper (`src/samav/eval/_safetensors_infer.py`) that validates binary headers/shapes/SHA-256 digests and dispatches exact `erf`-based GELU ($0.5 x (1 + \operatorname{erf}(x / \sqrt{2}))$) when `source_audit.trainer == "torch"` (`< 1e-6` numerical parity with PyTorch `TeacherFusionNet.eval()`) and `tanh`-approximation GELU when `source_audit.trainer == "mock"`. Zero `torch` or `safetensors` imports enter `src/samav/eval/`, and Page 13 can execute zero-shot transfer in-process on CPU for both `mock` and `torch` checkpoints.

3. **File-Boundary Zero-Leakage Normalization & Source-Driven Encoder Auto-Resolution for Zero-Shot Transfer:**
   - *Validation:* Requiring `data/normalized/dens/` (`target_norm_audit`) during zero-shot transfer unnecessarily couples Track B to DENS split manifests and DENS label-calibrated `fold_stats.parquet`. Furthermore, live on-disk DEAP Teacher artifacts (`data/teacher/deap/{multimodal,eeg_only}/teacher_audit.json`) may use `eeg_encoder="reve"` while `dvc.yaml` defaults to `eeg_encoder="luna"`.
   - *Decision:*
     - Track B reads **only** target `data/[synthetic/]processed/<target>/manifest.parquet` and target `data/[synthetic/]embeddings/<target>/<mod>/<enc>/` (`embedding_audit.json`, `window_embeddings.parquet`, plus unlabeled resting-block `baseline_embeddings.parquet` whenever `source_modality_provenance[mod].apply_subject_baseline_centering == True`), computing unlabeled per-subject resting centroid subtraction (`x_win - mean(x_base_subject)`) directly in `float64 -> float32` and standardizing strictly with **source DEAP** fold $k$'s `fold_stats.parquet` (`data/[synthetic/]normalized/<source>/<mod>/<enc>/fold_stats.parquet`). Track B **never** reads `data/splits/<target>/` or `data/normalized/<target>/fold_stats.parquet`.
     - Active `(modality, encoder_name)` pairs resolve automatically from `source_teacher_audit.modality_provenance` (with optional `--eeg-encoder` / `--ppg-encoder` CLI assertion flags), enforcing exact `encoder_name`, `embedding_dim`, **and `encoder_config_hash`** parity between source and target caches.

4. **Non-Breaking Chest-ECG & `0`-EDA Classical Feature Adaptation (`src/samav/features/`):**
   - *Validation:* Live `src/samav/features/cache.py` hard-requires `len(ppg_indices) == 1 and len(eda_indices) == 1` and persisted `feature_cache_meta.json` (`FeatureCacheMetadata`, `extra="forbid"`), while live `data/features/deap/` already exists on disk. Live verification of `neurokit2.ecg_process()` on `data/processed/dens/signals/s01.npz` (`channel 32 = "ECG"`, `128 Hz`) confirms clean physiological R-peak HRV extraction (`ECG_Rate`, `ECG_R_Peaks` $\rightarrow$ `nk.hrv_time()`).
   - *Decision:*
     - Dispatch `nk.ecg_process()` when `cardiac_source == "chest_ecg"` vs. `nk.ppg_process()` when `cardiac_source == "ppg"`.
     - When `len(eda_indices) == 0`, emit the 4-column `CARDIAC_FEATURE_COLUMNS = ("ppg_hr_mean", "ppg_rmssd", "ppg_sdnn", "ppg_pnn50")` (so `had_nan_fallback` counts only true cardiac NaN fallbacks rather than flagging $100\%$ of `0`-EDA windows), add backward-compatible defaulted `cardiac_source: Literal["ppg", "chest_ecg"] = "ppg"` and `eda_features_present: bool = True` to `FeatureCacheMetadata`, and include `(cardiac_source, eda_features_present)` in `compute_feature_config_hash()` **only when non-default** so existing DEAP `feature_config_hash` digests stay **100% bit-identical**.

5. **Transparent DENS Truncation Caveats & Realistic Synthetic Discordance Coverage (`dens_synthetic.py`):**
   - *Validation:* Live empirical testing against `data/processed/dens/` (`27` subjects, `636` windows) and `data/splits/dens/` verified `100%` (`2000/2000`) valid 2-class bootstrap replicates across `loso`, `lso`, and `bi_disjoint` and `99.6%–100%` valid concordance replicates on gating targets `("valence", "arousal")`, while revealing that `src/samav/data/adapters/dens_synthetic.py` currently generates `0` discordant windows (`100%` concordant), which crashes `compute_concordance_slice()` on `--synthetic` runs.
   - *Decision:* Stamp `target_dataset_caveats` (`("no_eda_channel", "cardiac_chest_ecg_to_ppg_slot", "upstream_fdt_truncation_recovered_27_of_34_subjects")`) in `configs/eval/transfer.yaml` and `TransferAuditReport`, and update `_generate_subject_ratings()` in `dens_synthetic.py` to inject deterministic minority-subject quadrant discordance so both concordant and discordant subsets contain both binary classes (`0` and `1`) across `loso`, `lso`, and `bi_disjoint` (`--subjects 4..27`).

### 1.2 Locked Zero-Shot Transfer Rollup & CLI/CI Exit Policy (`SPEC-1` / `OQ-1` Resolved)

Per spec review (`2026-12-31`) and empirical verification against the recovered `P1-S14 (v0.5)` `27`-subject / `636`-window DENS cohort and `P1-S13` (`Option 2A`) CLI conventions, **Option 1A** is locked:

| Decision Area | Locked Choice | Rationale & Empirical Verification |
| :--- | :--- | :--- |
| **`P1-S15` CLI/CI Exit Policy (`SPEC-1` — Option 1A)** | `samav eval run dens` and `samav eval transfer --source deap --target dens` exit `0` by default on **4-gate artifact/provenance/zero-leakage integrity** (`report.passed == True`), with opt-in `--fail-on-gate` (`default = False`) exiting `1` when `gate1_overall_passed` / `transfer_overall_passed` is `False`; final combined `@champion` sign-off is deferred to **`P1-S17`** | Matches live `src/samav/cli/eval.py` and human-approved `P1-S13` (`Option 2A`). Prevents offline synthetic `--trainer mock` CI smokes and exploratory `27`-subject (`148` pooled `bi_disjoint` test windows across `21` subjects, `min_test_win = 20`) scientific measurements from failing as software errors while preserving strict `--fail-on-gate` enforcement for `P1-S17`. |
| **Zero-Shot `DEAP -> DENS` Sub-Verdicts & `transfer_overall_passed` Rollup (`SPEC-1` — Option 1A)** | Record three explicit boolean sub-verdicts in `TransferAuditReport` and Page 13 — `transfer_vs_chance_passed` (`12/12` slices: `multimodal_teacher` vs. `chance_baseline = 0.50` AUROC $95\%$ `ci_low > 0.0` across `("valence", "arousal")` $\times$ `("vk", "final")` $\times$ `("loso", "lso", "bi_disjoint")`), `transfer_vs_eeg_only_passed` (`12/12` slices vs. `eeg_only_teacher`; `False` when `eeg_only` is not in `evaluated_modes`), and `transfer_concordance_passed` (`6/6` `target_mean` DENS concordance slices `> +5 pp`) — with `configs/eval/transfer.yaml` defaults `transfer_require_vs_eeg_only: false` and `transfer_require_concordance: false` | In Track B, frozen DEAP cardiac scalers ($\mu_{\text{DEAP-PPG}}, \sigma_{\text{DEAP-PPG}}$) and weights trained on uncentered **finger optical BVP/PPG** are applied zero-shot to **chest electrical ECG** (`0.5–8.0 Hz` bandpassed in `NormWear2Encoder`). Computing `transfer_overall_passed = transfer_vs_chance_passed and (not transfer_require_vs_eeg_only or transfer_vs_eeg_only_passed) and (not transfer_require_concordance or transfer_concordance_passed)` gates default zero-shot rollup on **above-chance cross-dataset transfer** (`12/12` slices) while surfacing `PPG -> ECG` modality lift and DENS concordance transparently alongside Track A Native DENS `gate1_overall_passed`. |

---

## 2. Objective and Scope

### 2.1 Objective
Quantify both **Track A — Native DENS** Teacher performance (`multimodal` vs. `eeg_only` and `multimodal_classical` across leak-free `5`-fold `LOSO`/`LSO` and `4`-fold `Bi-Disjoint` splits) and **Track B — Zero-Shot `DEAP -> DENS`** cross-dataset transfer, proving that SAMAV's multimodal representation generalizes beyond DEAP before freezing `@champion` in **P1-S17**.

### 2.2 In Scope (P1-S15)
- **Classical Baseline Chest-ECG & `0`-EDA Adaptation (`src/samav/features/`, `src/samav/baselines/`, `src/samav/cli/main.py`):**
  - Extend `src/samav/features/peripheral.py` with `CARDIAC_FEATURE_COLUMNS = ("ppg_hr_mean", "ppg_rmssd", "ppg_sdnn", "ppg_pnn50")`, `_extract_ecg_features()` (`neurokit2.ecg_process` $\rightarrow$ `"ECG_Rate"`, `"ECG_R_Peaks"` $\rightarrow$ `nk.hrv_time`), and `extract_peripheral_window(..., cardiac_source="ppg", eda_window=...)` supporting `eda_window=None`.
  - Extend `src/samav/features/schemas.py` (`FeatureCacheMetadata`) with defaulted `cardiac_source: Literal["ppg", "chest_ecg"] = "ppg"` and `eda_features_present: bool = True`, and update `src/samav/features/cache.py` + `src/samav/baselines/pipeline.py` to accept `0` or `1` `"eda"` channel while keeping DEAP's `feature_config_hash` and 8-column `classical_features.parquet` **100% bit-identical**.
  - Update `samav baselines run/verify`, `samav norm run/verify`, `samav teacher train/verify`, and `samav eval run/verify` CLIs to auto-compose `dataset=<dataset>` and `splits=<dataset>` (when `configs/splits/<dataset>.yaml` exists and no explicit `splits=` override is passed), and fail fast in `samav teacher` when `mode == "full_multimodal"` is requested on a `0`-EDA dataset.
- **Synthetic DENS Concordance/Discordance Realism (`src/samav/data/adapters/dens_synthetic.py`):**
  - Update `_generate_subject_ratings()` so synthetic DENS fixtures include deterministic minority-subject quadrant discordance (`n_concordant > 0` and `n_discordant > 0` with both binary classes `0` and `1` across `valence`, `arousal`, and `stress` on `loso`, `lso`, and `bi_disjoint` for `--subjects 4..27`).
- **Configuration & Schema Extensions (`src/samav/config/schema.py`, `configs/eval/transfer.yaml`, `src/samav/eval/schemas.py`):**
  - Extend `EvalModelName` with `"chance_baseline"` and add 7 bounded defaulted `transfer_*` fields to `EvalConfig` (`transfer_subdir`, `synthetic_transfer_subdir`, `transfer_modes`, `transfer_pred_threshold`, `transfer_require_vs_eeg_only`, `transfer_require_concordance`, `transfer_target_caveats`, keeping flattened `SamavConfig` at `308 / 384` MLflow params and excluding `transfer_*` from `compute_eval_config_hash()` so existing `data/eval/deap/*` caches remain valid).
  - Add `configs/eval/transfer.yaml` inheriting `/eval/default@_here_`.
  - Add `TransferMode`, `TransferPredictionRow`, `TransferBootstrapResult`, `TransferGateSummary`, `TransferModalityParityRecord`, `TransferAuditReport`, `TransferDryRunPlan`, and `TransferVerificationResult` to `src/samav/eval/schemas.py`.
- **Pure-NumPy Zero-Shot Cross-Dataset Transfer Engine & 4-Gate Verifier (`src/samav/eval/_safetensors_infer.py`, `src/samav/eval/transfer.py`):**
  - Bounded `torch`-free F32 `.safetensors` reader & `TeacherFusionNet` inference (`erf`-GELU for `torch` checkpoints, `tanh`-GELU for `mock` checkpoints).
  - Source/target provenance & `encoder_config_hash` parity checks, unlabeled target EEG resting-block centering + source DEAP `fold_stats.parquet` z-scoring (zero target splits/labels touched), source-fold probability ensembling, paired subject-level bootstrap $95\%$ CIs (`vs. eeg_only_teacher` and `vs. chance_baseline`), DENS concordance (`eval/concordance.py` reuse), atomic sibling-locked staging/rollback promotion, MLflow tracking, and 4-gate `verify_transfer()` recomputation parity.
- **Unified CLI Extension (`src/samav/cli/eval.py`):**
  - `uv run samav eval transfer --source deap --target dens [--modes all|multimodal|eeg_only] [--expected-trainer torch|mock] [--eeg-encoder ...] [--ppg-encoder ...] [--synthetic] [--strict-full] [--force] [--dry-run] [--fail-on-gate] [--skip-cloud] [--skip-dvc] [--format text|json]`
  - `uv run samav eval verify-transfer --source deap --target dens [--modes all|multimodal|eeg_only] [--synthetic] [--strict-full] [--skip-dvc] [--format text|json]`
- **SAMAV Workbench UI — Page 13 (`13_cross_dataset_validation.py`, `transfer_helpers.py`) + Minimal Pages 4/10 `"dens"` Selector Parity:**
  - Side-by-side **Native DENS Scorecard** (reusing `load_eval_artifacts()` on `data/[synthetic/]eval/dens/multimodal/`) and **Zero-Shot `DEAP -> DENS` Transfer Scorecard** (`transfer_audit.json`, `transfer_bootstrap_ci.parquet`, `transfer_concordance.parquet`, `transfer_predictions.parquet`), DENS caveat banner, paired bootstrap forest plots, concordance bars, independent missing/error handling per track, and in-process CPU execution trigger.
  - Enable `"dens"` in dataset selectors on Page 4 (`04_classical_baselines.py`) and Page 10 (`10_gate1_evaluation.py`, restricting `candidate_mode` to `["multimodal"]` on `0`-EDA datasets), and register Page 13 in `src/samav/ui/app.py`.
- **DVC, MLflow, Boundary Tests & Offline CI:**
  - Add 11 disjoint DVC stages (`splits_dens`, `features_dens`, `baselines_dens`, `embed_dens_eeg_luna`, `embed_dens_eeg_reve`, `embed_dens_ppg_normwear2`, `normalize_dens`, `train_teacher_dens_multimodal`, `train_teacher_dens_eeg_only`, `eval_dens_native`, `eval_transfer_deap_to_dens`) to `dvc.yaml` (all with `--skip-cloud --skip-dvc`).
  - Add `tests/test_cross_dataset_transfer.py` and `tests/test_ui_cross_dataset.py`, extend `tests/test_boundaries.py` (`transfer_helpers.py`, `_safetensors_infer.py`, `transfer.py` zero-`torch`/`scipy`/`sklearn` checks), and add end-to-end synthetic DEAP + DENS native & zero-shot transfer smoke steps in `.github/workflows/ci.yml`.

### 2.3 Out of Scope (Deferred to Later Stories)
- Fine-tuning, temperature-calibrating, or domain-adapting DEAP checkpoints on DENS labels or DENS target distributions.
- 3-modality `full_multimodal` (`+ EDA`) training or transfer on DENS (DENS has `0` EDA channels).
- Subject-identity linear probe audit on $L_T$ (`P1-S16`).
- Final automated Gate 1 pass/fail sign-off and `@champion` MLflow Model Registry promotion (`P1-S17`).

---

## 3. Modular Architecture and Repository Additions

### 3.1 High-Level Data Flow

```text
  TRACK A: NATIVE DENS VALIDATION (Auto-composes dataset=dens, splits=dens: loso=5, lso=5, bi_disjoint=4)
  data/[synthetic/]processed/dens/ (P1-S14 v0.5: 27 subj, 159 trials, 636 win, 32 EEG + 1 ECG["ppg"], 0 EDA)
        ├──> samav splits generate dens            -> data/[synthetic/]splits/dens/
        ├──> samav baselines run dens (ECG, 0-EDA) -> data/[synthetic/]features/dens/ + baselines/dens/
        ├──> samav embed {eeg,ppg} dens            -> data/[synthetic/]embeddings/dens/{eeg,ppg}/<enc>/
        ├──> samav norm run dens --modality all    -> data/[synthetic/]normalized/dens/{eeg,ppg}/<enc>/
        ├──> samav teacher train dens --mode all   -> data/[synthetic/]teacher/dens/{multimodal,eeg_only}/
        └──> samav eval run dens                   -> data/[synthetic/]eval/dens/multimodal/

  TRACK B: ZERO-SHOT CROSS-DATASET TRANSFER (DEAP -> DENS; ZERO DENS SPLITS OR DENS LABELS IN SCALING)
  Source DEAP: data/[synthetic/]teacher/deap/{multimodal,eeg_only}/ (teacher_audit.json + .safetensors)
             + data/[synthetic/]normalized/deap/{eeg,ppg}/<enc>/ (normalization_audit.json + fold_stats.parquet)
  Target DENS: data/[synthetic/]processed/dens/manifest.parquet
             + data/[synthetic/]embeddings/dens/{eeg,ppg}/<enc>/ (embedding_audit.json + window/baseline Parquets)
                        |
                        v  (CLI: samav eval transfer --source deap --target dens)
        src/samav/eval/transfer.py + _safetensors_infer.py (100% pure-NumPy CPU, zero torch/scipy/sklearn)
           ├── Verify source/target audit passed, is_synthetic parity & exact encoder_config_hash parity
           ├── Unlabeled DENS 80s resting-block EEG centroid subtraction; raw DENS cardiac ("ppg") embeddings
           ├── Standardize per source DEAP (protocol, fold_id) via DEAP fold_stats.parquet & ensemble probs
           └── Reuse bootstrap.py (vs eeg_only_teacher & chance_baseline) + concordance.py (DENS audit_is_concordant)
                        |
                        v  (Sibling lock: .deap_to_dens.transfer.lock + atomic staging/rollback swap)
        data/[synthetic/]eval/transfer/deap_to_dens/
           ├── transfer_predictions.parquet    (TRANSFER_PREDICTIONS_ARROW_SCHEMA, zstd)
           ├── transfer_bootstrap_ci.parquet   (TRANSFER_BOOTSTRAP_ARROW_SCHEMA, zstd)
           ├── transfer_concordance.parquet    (CONCORDANCE_ARROW_SCHEMA, zstd)
           └── transfer_audit.json             (TransferAuditReport, committed last)
                        |
            +-----------+-----------+
            v                       v
  CLI: samav eval verify-transfer   UI: Page 13 (13_cross_dataset_validation.py + transfer_helpers.py)
```

### 3.2 New & Updated Files

```text
samav/
├── configs/
│   └── eval/
│       └── transfer.yaml                      # New: inherits /eval/default@_here_ + transfer_* policy
├── dvc.yaml                                   # Updated: adds 11 disjoint DENS native + transfer stages
├── .github/workflows/ci.yml                   # Updated: adds synthetic DENS baselines/teacher/eval/transfer
├── src/samav/
│   ├── config/
│   │   └── schema.py                          # Updated: EvalModelName+="chance_baseline", EvalConfig transfer_*
│   ├── data/
│   │   └── adapters/
│   │       └── dens_synthetic.py              # Updated: deterministic minority-subject quadrant discordance
│   ├── features/
│   │   ├── peripheral.py                      # Updated: nk.ecg_process for chest_ecg + 0-EDA 4-col support
│   │   ├── schemas.py                         # Updated: defaulted cardiac_source & eda_features_present
│   │   └── cache.py                           # Updated: 0-EDA extraction & DEAP-preserving feature_config_hash
│   ├── baselines/
│   │   └── pipeline.py                        # Updated: passes dataset_cfg.cardiac_source to feature cache
│   ├── eval/
│   │   ├── _safetensors_infer.py              # New: pure-NumPy F32 .safetensors reader & TeacherFusionNet eval
│   │   ├── transfer.py                        # New: zero-shot transfer orchestrator & 4-gate verifier
│   │   ├── verifier.py                        # Updated: excludes transfer_* from compute_eval_config_hash
│   │   └── schemas.py                         # Updated: Transfer* Pydantic v2 schemas & constants
│   ├── cli/
│   │   ├── main.py                            # Updated: auto dataset/splits overrides in baselines run/verify
│   │   ├── norm.py                            # Updated: auto splits=<dataset> composition when present
│   │   ├── teacher.py                         # Updated: auto splits=<dataset> + 0-EDA full_multimodal guard
│   │   └── eval.py                            # Updated: auto splits=<dataset> + `transfer` & `verify-transfer`
│   └── ui/
│       ├── app.py                             # Updated: registers Page 13
│       ├── transfer_helpers.py                # New: pure StatToken-cached helpers for Page 13
│       └── pages/
│           ├── 04_classical_baselines.py      # Updated: adds "dens" to dataset selector + config overrides
│           ├── 10_gate1_evaluation.py         # Updated: adds "dens" to dataset selector (0-EDA mode filter)
│           └── 13_cross_dataset_validation.py # New: Page 13 Native DENS + Zero-Shot Transfer Scorecard
└── tests/
    ├── test_cross_dataset_transfer.py         # New: ECG/0-EDA baseline, pure-NumPy safetensors parity, transfer
    ├── test_ui_cross_dataset.py               # New: helper unit tests + AppTest missing/error/populated states
    └── test_boundaries.py                     # Updated: verifies transfer_helpers.py & torch-free eval/*.py
```

---

## 4. Functional Requirements

### FR-1: Chest-ECG & `0`-EDA Classical Baseline Support (`src/samav/features/`, `src/samav/baselines/`)
- **Cardiac Dispatch (`src/samav/features/peripheral.py`):**
  - Define `CARDIAC_FEATURE_COLUMNS: Final[tuple[str, ...]] = ("ppg_hr_mean", "ppg_rmssd", "ppg_sdnn", "ppg_pnn50")` and `EDA_FEATURE_COLUMNS: Final[tuple[str, ...]] = ("eda_scl_mean", "eda_scl_std", "eda_scr_peaks_n", "eda_scr_amplitude_mean")` (`PERIPHERAL_FEATURE_COLUMNS = (*CARDIAC_FEATURE_COLUMNS, *EDA_FEATURE_COLUMNS)`).
  - When `cardiac_source == "chest_ecg"`, call `nk.ecg_process(ecg_window, sampling_rate=sample_rate_hz)`, compute `hr_mean` from `"ECG_Rate"` and `(rmssd, sdnn, pnn50)` via `nk.hrv_time(ecg_info.get("ECG_R_Peaks"), sampling_rate=sample_rate_hz, show=False)` with the same finite/`len(peaks) >= 2` and `_NK_RECOVERABLE_ERRORS` `NaN` fallback guards as `_extract_ppg_features()`.
  - When `eda_window is None` (`0` `"eda"` channels in `channel_modalities`), skip `nk.eda_process()`, return a 4-element `float64` cardiac vector, and compute `had_nan_fallback = bool(np.any(np.isnan(cardiac_vec)))`.
- **Backward-Compatible Feature Cache (`src/samav/features/schemas.py`, `src/samav/features/cache.py`):**
  - Add `cardiac_source: Literal["ppg", "chest_ecg"] = "ppg"` and `eda_features_present: bool = True` to `FeatureCacheMetadata`.
  - Allow `len(ppg_indices) == 1` and `len(eda_indices) in {0, 1}` across all `.npz` archives in a dataset (enforcing uniform `len(eda_indices)` across subjects).
  - Include `cardiac_source` and `eda_features_present` in `compute_feature_config_hash()` **only** when `cardiac_source != "ppg"` or `not eda_features_present`, preserving DEAP's `feature_config_hash` and `data/features/deap/` cache bit-identically.
- **Dataset/Splits Auto-Composition:**
  - `samav baselines run/verify`, `samav norm run/verify`, `samav teacher train/verify`, and `samav eval run/verify` must auto-prepend `dataset=<dataset>` and `splits=<dataset>` whenever `configs/{dataset,splits}/<dataset>.yaml` exists and no explicit `dataset=` / `splits=` override was passed.
  - `samav teacher train/verify` must raise `TeacherError` immediately if `"eda"` is in `teacher_cfg.modalities` (`mode == "full_multimodal"`) when the configured dataset has `0` `"eda"` channels.

### FR-2: Pure-NumPy Zero-Shot Cross-Dataset Transfer Engine (`src/samav/eval/_safetensors_infer.py`, `src/samav/eval/transfer.py`)
- **Strict Upstream Provenance, Security & Encoder Parity:**
  - Reject `source == target`, invalid `SAFE_IDENTIFIER_PATTERN` dataset names, symlinked directories/files, path escapes in `fold_records[*].*_checkpoint_rel_path`, oversized JSON/Parquet/checkpoint files, or legacy pickle (`0x80`) / ZIP (`PK`) headers in `.safetensors` files.
  - Verify `source_teacher_audit.passed == True` for every requested mode (`("multimodal", "eeg_only")` when `--modes all`, or single mode), `source_teacher_audit.is_synthetic == synthetic`, identical `trainer` (`"torch"` or `"mock"`, plus matching optional `--expected-trainer`) and identical shared-modality `modality_provenance` across requested source modes, `source_norm_audit.passed == True` (with live `fold_stats_sha256` match), and `target_embedding_audit.passed == True` (with live `window_embeddings_sha256`, `baseline_embeddings_sha256` when centered, `manifest_sha256`, and `window_ids_sha256` matches).
  - Verify exact cross-dataset parity on every active modality: `source_prov.encoder_name == target_emb_audit.encoder_name`, `source_prov.embedding_dim == target_emb_audit.embedding_dim`, and `source_prov.encoder_config_hash == target_emb_audit.encoder_config_hash`.
- **Zero-Leakage Target Scaling & Pure-NumPy Source-Fold Ensembling:**
  - Never read `data/[synthetic/]splits/<target>/` or `data/[synthetic/]normalized/<target>/fold_stats.parquet`.
  - For each active modality `m`:
    - If `source_prov[m].apply_subject_baseline_centering` is `True` (`eeg`): compute per-subject resting-state centroids from target `baseline_embeddings.parquet` (`float64` mean per `subject_id` -> `float32`) and subtract from target `window_embeddings.parquet` (`float64` diff -> `float32`).
    - Otherwise (`ppg` / cardiac): use target raw `window_embeddings.parquet` (`float32`).
  - For each `source_protocol in ("loso", "lso", "bi_disjoint")`, `mode`, `checkpoint_type in ("vk", "final")`, and source fold record `(source_protocol, fold_id)`:
    - Standardize each active modality matrix using **source** `fold_stats.parquet` for `(source_protocol, fold_id)`: `z32 = ((x32.astype(float64) - mean32.astype(float64)) / std32.astype(float64)).astype(float32)`.
    - Load and SHA-256-verify the frozen source `.safetensors` checkpoint and run pure-NumPy `TeacherFusionNet` eval inference (`erf`-GELU if `trainer == "torch"`, `tanh`-GELU if `trainer == "mock"`) to obtain `logit_valence`, `logit_arousal`, `p_val = sigmoid_f64(logit_valence)`, `p_aro = sigmoid_f64(logit_arousal)`, and `p_stress = clip((1.0 - p_val) * p_aro, 0.0, 1.0)`.
    - Average `(p_val, p_aro, p_stress)` in `float64` across all $K$ source folds of `source_protocol` (`n_source_folds = K`) and threshold `y_pred = int(y_prob >= eval_cfg.transfer_pred_threshold)` (`0.5`) to produce one deterministic zero-shot prediction per `(source_protocol, model_name, checkpoint_type, target, window_id)`.
- **Paired Subject-Level Bootstrap & Target Concordance Reuse:**
  - Reuse `paired_subject_bootstrap()` (`src/samav/eval/bootstrap.py`, `seed = cfg.seed`, per-protocol deterministic subject weight matrix `W` across all `N_subj` target subjects, `fold_ids = zeros(N_win)`) to compute:
    1. `multimodal_teacher` vs. `eeg_only_teacher` (emitted whenever both modes are evaluated: `3 x 2 x 1 x 3 x 3 = 54` rows).
    2. Each evaluated Teacher (`multimodal_teacher`, `eeg_only_teacher`) vs. `"chance_baseline"` (`ref_y_prob = full(0.5)`, `ref_y_pred = zeros(0)`: `54` rows per mode = `108` rows when both modes run; `162` total rows).
    3. Record each candidate model's subject-level bootstrap $95\%$ CI (`candidate_ci_low`, `candidate_ci_high`) alongside paired `delta_obs`, `[ci_low, ci_high]`, and `p_value_one_sided`.
  - Reuse `load_concordance_manifest()` and `compute_concordance_slice()` (`src/samav/eval/concordance.py` — keeping `audit_is_concordant` strictly quarantined inside `concordance.py`) to emit `transfer_concordance.parquet` (`3 x n_modes x 2 x 3 x 2` rows = `72` rows when both modes run).

### FR-3: Exact Output Artifact Schemas & 4-Gate `verify-transfer` Contract
Persisted atomically under `data/[synthetic/]eval/transfer/<source>_to_<target>/` (guarded by sibling lockfile `.<source>_to_<target>.transfer.lock`, zero orphan files allowed, `transfer_audit.json` committed last with full backup/rollback):
1. **`transfer_predictions.parquet` (`TRANSFER_PREDICTIONS_ARROW_SCHEMA`, non-nullable `zstd`):**
   - Columns: `source_protocol` (`string`), `model_name` (`string`), `checkpoint_type` (`string`), `target` (`string`), `window_id` (`int64`), `subject_id` (`string`), `n_source_folds` (`int64`), `y_true` (`int64`), `y_prob` (`float64`), `y_pred` (`int64`).
   - Canonical sort key: `(source_protocol, model_name, checkpoint_type, target, window_id)`.
2. **`transfer_bootstrap_ci.parquet` (`TRANSFER_BOOTSTRAP_ARROW_SCHEMA`, non-nullable `zstd`):**
   - Columns: `source_protocol` (`string`), `checkpoint_type` (`string`), `candidate_model` (`string`), `reference_model` (`string`), `target` (`string`), `metric` (`string`), `n_subjects` (`int64`), `n_windows` (`int64`), `candidate_score` (`float64`), `candidate_ci_low` (`float64`), `candidate_ci_high` (`float64`), `reference_score` (`float64`), `delta_obs` (`float64`), `ci_low` (`float64`), `ci_high` (`float64`), `p_value_one_sided` (`float64`), `valid_replicates` (`int64`), `passed` (`bool`).
   - Canonical sort key: `(source_protocol, checkpoint_type, candidate_model, reference_model, target, metric)`.
3. **`transfer_concordance.parquet` (`CONCORDANCE_ARROW_SCHEMA`, non-nullable `zstd`):**
   - Exact 17-column `CONCORDANCE_ARROW_SCHEMA` from `src/samav/eval/_io.py` (`protocol` = `source_protocol`), sorted by `(protocol, model_name, checkpoint_type, target, metric)`.
4. **`transfer_audit.json` (`TransferAuditReport`, `strict=True, extra="forbid", frozen=True`):**
   - Stamps `source_dataset`, `target_dataset`, `evaluated_modes`, `trainer`, `modality_parity` (`dict[Modality, TransferModalityParityRecord]`), `is_synthetic`, `target_n_subjects`, `target_n_windows`, `target_dataset_caveats`, `n_bootstrap`, `ci_level`, `primary_metric`, `bootstrap_gating_targets`, `gating_checkpoints`, `concordance_*` policy, `transfer_require_vs_eeg_only`, `transfer_require_concordance`, `seed`, `git_sha`, `config_hash`, `transfer_config_hash`, `source_manifest_sha256`, `target_manifest_sha256`, `source_teacher_audit_sha256_by_mode`, `target_embedding_audit_sha256_by_modality`, `predictions_parquet_sha256`, `bootstrap_parquet_sha256`, `concordance_parquet_sha256`, row counts, `gate_summary` (`TransferGateSummary`), `transfer_vs_chance_passed`, `transfer_vs_eeg_only_passed`, `transfer_concordance_passed`, `transfer_overall_passed` (`transfer_vs_chance_passed and (not transfer_require_vs_eeg_only or transfer_vs_eeg_only_passed) and (not transfer_require_concordance or transfer_concordance_passed)`), `cache_hit`, `elapsed_sec`, `dvc_status`, `mlflow_run_id`, `passed`, `errors`, `warnings`.
5. **4-Gate Read-Only `verify_transfer()`:**
   - **Gate 1:** Orphan-free directory, non-symlink bounded files, `TransferAuditReport` schema + `passed == True`, SHA-256 digest & upstream provenance/encoder-hash parity.
   - **Gate 2:** Exact Arrow schemas, zero nulls, canonical sort order, exact expected key sets & row counts, and target `manifest.parquet` `(window_id, subject_id, y_true)` alignment.
   - **Gate 3:** Valid probabilities `[0, 1]`, thresholded `y_pred` consistency, `ci_low <= ci_high`, `valid_replicates` bounds, and tampered `passed` flag detection.
   - **Gate 4:** Deterministic seeded recomputation of bootstrap CIs and concordance rows from `transfer_predictions.parquet` + target `manifest.parquet` (`atol = eval_cfg.metric_verify_atol = 1e-9`) and rollup verdict parity.

### FR-4: Unified Intuitive CLI (`samav eval ...`)
```bash
# 1. Track A — Native DENS Pipeline (auto-composes dataset=dens, splits=dens)
uv run samav splits generate dens --skip-cloud --skip-dvc
uv run samav baselines run dens --skip-cloud --skip-dvc
uv run samav baselines verify dens --skip-dvc
uv run samav embed eeg dens --encoder luna --backend colab
uv run samav embed ppg dens --encoder normwear2 --backend colab
uv run samav norm run dens --modality all --eeg-encoder luna --ppg-encoder normwear2
uv run samav teacher train dens --mode all --trainer torch --eeg-encoder luna --ppg-encoder normwear2 --backend colab
uv run samav eval run dens
uv run samav eval verify dens

# 2. Track B — Zero-Shot Cross-Dataset Transfer (DEAP -> DENS; auto-resolves source encoders)
uv run samav eval transfer --source deap --target dens --modes all --dry-run
uv run samav eval transfer --source deap --target dens --modes all --expected-trainer torch
uv run samav eval verify-transfer --source deap --target dens --format text

# 3. Offline Synthetic CI Smoke (100% CPU, torch/scipy-free eval, < 5 s)
uv run samav eval transfer --source deap --target dens --modes all --expected-trainer mock --synthetic --skip-cloud --skip-dvc -o eval.n_bootstrap=200
uv run samav eval verify-transfer --source deap --target dens --synthetic --skip-dvc -o eval.n_bootstrap=200 --format json
```

### FR-5: SAMAV Workbench UI — Page 13 (`13_cross_dataset_validation.py` & `transfer_helpers.py`)
Thin Streamlit page backed by `src/samav/ui/transfer_helpers.py` (`lstat()` `StatToken` caching, `xds_*` session-state keys, zero `cli`/`hydra`/`boto3`/`mlflow`/`torch`/`safetensors` imports):
1. **Cross-Dataset KPI Header & DENS Caveat Banner:** Displays Native DENS Integrity & Gate 1 status, Zero-Shot `DEAP -> DENS` Integrity & Transfer sub-verdicts (`vs. Chance 0.50`, `vs. EEG-Only`, `DENS Concordance`), encoder pair badge (`eeg=<enc>, ppg=<enc>`), subject/window counts (`27` subjects / `636` windows on real DENS), and an informational `st.info` caveat banner listing `target_dataset_caveats` (`0 EDA`, `chest ECG -> ppg slot`, recovered upstream `.fdt` truncation).
2. **Independent Track Rendering & Side-by-Side Comparison Tabs (Plotly):**
   - Renders cleanly even when only one of Track A or Track B has been generated (`st.info` with exact reproducible CLI command for any missing track; `st.error` never swallowed if either track's directory is corrupt, symlinked, or hash-mismatched).
   - **Tab 1 — Native DENS Scorecard (`data/[synthetic/]eval/dens/multimodal/`):** Reuses `load_eval_artifacts()`, `build_bootstrap_forest_figure()`, and `build_concordance_bar_figure()` across `loso`, `lso`, and `bi_disjoint` (`multimodal_teacher` vs. `eeg_only_teacher` and `multimodal_classical`).
   - **Tab 2 — Zero-Shot `DEAP -> DENS` Transfer (`data/[synthetic/]eval/transfer/deap_to_dens/`):** Displays absolute `AUROC` / `Balanced Accuracy` / `Macro-F1` with `[candidate_ci_low, candidate_ci_high]` cards, paired bootstrap $95\%$ CI forest plot (`vs. chance_baseline` and `vs. eeg_only_teacher`), and DENS Concordant vs. Discordant grouped bar chart across `valence`, `arousal`, and `stress`.
3. **Sidebar Controls & 1-Click Pure-CPU Runner:** Scope toggle (`Synthetic` / `Real`), `modes` selector (`all`, `multimodal`, `eeg_only`), `n_bootstrap` input (`100..50,000`), `Force recompute`, `Skip MLflow cloud logging` (locked `True` on `Synthetic`), and **Run Zero-Shot `DEAP -> DENS` Transfer** button invoking `run_transfer_pipeline()` directly in-process on CPU (plus reproducible CLI command preview).

---

## 5. Foundational MLOps, Layer Isolation, and CI/CD Hooks

- **Disjoint DVC Stages (`dvc.yaml`):** Adds `splits_dens` (`outs: [data/splits/dens]`), `features_dens` (`--extract-only`, `outs: [data/features/dens]`), `baselines_dens` (`--require-cached-features`, `outs: [data/baselines/dens]`), `embed_dens_eeg_luna` (`outs: [data/embeddings/dens/eeg/luna]`), `embed_dens_eeg_reve` (`outs: [data/embeddings/dens/eeg/reve]`), `embed_dens_ppg_normwear2` (`outs: [data/embeddings/dens/ppg/normwear2]`), `normalize_dens` (`outs: [data/normalized/dens/eeg/luna, data/normalized/dens/ppg/normwear2]`), `train_teacher_dens_multimodal` (`outs: [data/teacher/dens/multimodal]`), `train_teacher_dens_eeg_only` (`outs: [data/teacher/dens/eeg_only]`), `eval_dens_native` (`outs: [data/eval/dens/multimodal]`), and `eval_transfer_deap_to_dens` (`outs: [data/eval/transfer/deap_to_dens]`) — all with `--skip-cloud --skip-dvc`, completely disjoint `outs:`, and covered by existing `.gitignore` entries (`tests/test_repo_hygiene.py`).
- **MLflow Tracking (`MAX_RUN_PARAMS = 384` & `SAFE_IDENTIFIER_PATTERN <= 64` Chars):** Logs run `transfer-<source>-to-<target>` to `samav-eval` with tags (`story="P1-S15"`, `source_dataset`, `target_dataset`, `trainer`, `synthetic`, `transfer_overall`), compact `<= 64`-char dot-separated metrics (`xds.{overall_passed,vs_chance_passed,vs_eeg_passed,conc_passed}`, `xb.<proto>.<ckpt>.<cand>.<ref>.<tgt>.{score|delta|ci_low}`, `xc.<proto>.<ckpt>.<model>.<tgt>.{delta|ci_low}`), and `transfer_audit.json` artifact (`SamavConfig` flattened params = `308 <= 384`).
- **Zero-Manual-Lookup Compliance:** All dataset, checkpoint, normalized, embedding, and evaluation paths resolve automatically from Hydra configuration (`configs/`), source `teacher_audit.json` provenance, and existing control-plane tracking configuration with zero manual ID/ARN/path lookups.
- **Layer Isolation (`tests/test_boundaries.py`):** Preserves $100\%$ `torch`/`safetensors`/`scipy`/`sklearn`/`pandas`/`samav.teacher`-free AST and subprocess `sys.modules` checks on `src/samav/eval/*.py` (including `_safetensors_infer.py` and `transfer.py`) and `src/samav/cli/eval.py`, keeps `audit_is_concordant` strictly inside `src/samav/eval/concordance.py`, and adds `src/samav/ui/transfer_helpers.py` to subprocess UI isolation probes.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Extends the synthetic DENS smoke job to run `baselines run/verify dens`, `teacher train/verify dens --mode all --trainer mock`, negative `teacher train dens --mode full_multimodal` fail-fast assertion, `eval run/verify dens -o eval=fast_ci`, and `eval transfer` / `eval verify-transfer --source deap --target dens --synthetic -o eval.n_bootstrap=200` (including `--dry-run`).

---

## 6. Verification and Acceptance Criteria (Definition of Done)

P1-S15 is complete when **all** criteria below pass (with **Option 1A** locked per §1.2: CLI/CI exits `0` by default on 4-gate `report.passed == True` with `--fail-on-gate` default `False`, while `transfer_overall_passed` defaults to `12/12` above-chance transfer and records `transfer_vs_eeg_only_passed` and `transfer_concordance_passed` sub-verdicts for `P1-S17`):

- [ ] **DENS Chest-ECG & `0`-EDA Classical Baselines Pass (`FR-1`):** `uv run samav baselines run dens` and `uv run samav baselines verify dens` pass on `--synthetic` and real DENS using `nk.ecg_process` and 4-column `CARDIAC_FEATURE_COLUMNS` while keeping DEAP's `feature_config_hash` and 8-column feature outputs 100% bit-identical.
- [ ] **Native DENS Teacher & Evaluation Pass (`Track A`):** `samav teacher train dens --mode all`, `samav eval run dens`, and `samav eval verify dens` pass 4-gate verification on `--synthetic` and real DENS (`splits=dens`: `5`-fold `LOSO`/`LSO`, `4`-fold `Bi-Disjoint`), while `samav teacher train dens --mode full_multimodal` fails fast with `TeacherError`.
- [ ] **Pure-NumPy Zero-Shot `DEAP -> DENS` Transfer & 4-Gate Verifier Pass (`Track B`, `FR-2`–`FR-4`):** `samav eval transfer --source deap --target dens` and `samav eval verify-transfer --source deap --target dens` exit `0` with zero `torch`/`scipy`/`sklearn` imports, `< 1e-6` logit/probability parity against PyTorch `TeacherFusionNet.eval()` (verified in unit tests when `torch` is installed), strict `encoder_config_hash` parity, and zero reads of target DENS splits or target `fold_stats.parquet`.
- [ ] **Workbench Page 13 & Pages 4/10 Selector Parity (`FR-5`):** `13_cross_dataset_validation.py` + `transfer_helpers.py` render Native DENS and Zero-Shot Transfer scorecards, forest plots, concordance bars, and DENS truncation/0-EDA caveat badges (handling missing vs. corrupt artifacts cleanly), and Pages 4 and 10 allow inspecting `"dens"` artifacts.
- [ ] **Offline CI, DVC Hygiene & Boundaries Green (§5):** `ruff format --check .`, `ruff check .`, `mypy`, `pytest` (`test_cross_dataset_transfer.py`, `test_ui_cross_dataset.py`, `test_boundaries.py`, `test_repo_hygiene.py`), `dvc dag`, and `.github/workflows/ci.yml` all pass offline on synthetic DEAP + synthetic DENS with zero GPU or AWS credentials.

---

## 7. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S15 |
| :--- | :--- | :--- |
| **`torch` vs. `mock` GELU Formula Difference (`erf` vs. `tanh`)** | Evaluating a `torch`-trained `.safetensors` checkpoint with `trainer_mock.py`'s `tanh`-GELU introduces `~1e-4` logit drift across two layers. | Dispatch exact `math.erf`-based GELU when `source_audit.trainer == "torch"` and `tanh`-GELU when `source_audit.trainer == "mock"` in `_safetensors_infer.py`, verified against `TeacherFusionNet.eval()` to `< 1e-6`. |
| **Missing Dataset/Splits Hydra Overrides in `baselines` / `norm` / `teacher` / `eval` CLIs** | Running `samav baselines run dens` without `dataset=dens` + `splits=dens` silently loads DEAP's `cardiac_source="ppg"` and 5-fold `splits/default.yaml`. | Auto-compose `dataset=<dataset>` and `splits=<dataset>` across `baselines`, `norm`, `teacher`, and `eval` CLIs whenever `configs/{dataset,splits}/<dataset>.yaml` exists. |
| **Live DEAP `reve` Checkpoints vs. `dvc.yaml` `luna` Default** | Hardcoding `luna` in `transfer.py` fails against on-disk `reve`-trained DEAP Teachers (or vice versa). | Resolve `(modality, encoder_name)` dynamically from `source_teacher_audit.modality_provenance` and enforce `encoder_config_hash` parity against target `embedding_audit.json`. |
| **Synthetic DENS `100%` Concordant Ratings (`n_discordant == 0`)** | Crashes `compute_concordance_slice()` during `--synthetic` CI runs of `eval run dens` and `eval transfer`. | Inject deterministic minority-subject quadrant discordance in `dens_synthetic.py` so both concordant and discordant subsets retain both binary classes across all protocols. |
| **DEAP Cache Invalidation from Schema Extensions** | Altering `compute_feature_config_hash()` or `compute_eval_config_hash()` on DEAP defaults invalidates existing `data/features/deap/` and `data/eval/deap/` caches. | Gate new hash fields on non-default values (`cardiac_source != "ppg" or not eda_features_present`) and use a separate `compute_transfer_config_hash()` excluding `transfer_*` from `compute_eval_config_hash()`. |

---

## 8. Glossary

| Acronym / Term | Definition |
| :--- | :--- |
| **AUROC** | Area Under the Receiver Operating Characteristic Curve (primary threshold-free ranking metric). |
| **BVP** | Blood Volume Pulse (finger optical PPG sensor recorded on DEAP). |
| **CAR** | Common-Average Reference (spatial EEG re-referencing across `E1`–`E129` on DENS matching DEAP). |
| **CI** | Confidence Interval (statistical, e.g., $95\%$ subject-cluster bootstrap) or Continuous Integration (GitHub Actions). |
| **CLI** | Command-Line Interface (`samav` via Typer + Rich). |
| **DEAP** | Database for Emotion Analysis using Physiological Signals (`32` subjects, `5,120` windows, EEG + PPG + EDA; primary Phase 1 source dataset). |
| **DENS** | Dataset on Emotion with Naturalistic Stimuli (`ds003751@1.0.6`, `27` retained subjects, `636` windows, 32-ch CAR EEG + chest ECG, `0` EDA; secondary Phase 1 target dataset). |
| **DVC** | Data Version Control. |
| **ECG** | Electrocardiography (chest heart signal mapped to `"ppg"` on DENS and processed via `nk.ecg_process` for classical baselines). |
| **EDA** | Electrodermal Activity (present on DEAP; absent on DENS). |
| **EEG** | Electroencephalography. |
| **HRV** | Heart Rate Variability (`HR_Mean`, `RMSSD`, `SDNN`, `pNN50`). |
| **LOSO / LSO** | Leave-One-Subject-Out / Leave-Stimulus-Out cross-validation protocols (`5` folds on DEAP and DENS; `Bi-Disjoint` uses `4` folds on DENS). |
| **$L_T$** | Multimodal Teacher shared latent representation. |
| **MLflow** | Open-source experiment tracking and model registry platform. |
| **OOF** | Out-of-Fold test predictions pooled across disjoint folds before cluster-bootstrap evaluation. |
| **PPG** | Photoplethysmography (canonical `"ppg"` cardiac modality slot). |
| **RORO** | Receive an Object, Return an Object functional design pattern. |
| **UI** | User Interface (Streamlit + Plotly SAMAV Workbench). |
| **$V_K$** | Validation-selected checkpoint (`best_val.safetensors`, paired with `final_epoch.safetensors`). |
