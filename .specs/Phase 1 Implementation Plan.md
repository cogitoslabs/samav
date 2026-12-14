---
title: SAMAV Phase 1 Implementation Plan
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
version: "0.1"
status: Draft
date: 2026-11-30
tags:
  - SAMAV
  - phase-1
  - implementation-plan
  - MLOps
  - EEG
  - DEAP
  - MAHNOB-HCI
aliases:
  - SAMAV Phase 1 Plan
  - Phase 1 Implementation Plan
---

# SAMAV Phase 1 Implementation Plan

> [!abstract] Document Purpose
> This document defines the **Phase 1** implementation plan for **SAMAV**. Phase 1 proves **Hypothesis 1**: a multimodal Teacher ($L_T$) predicts target emotional states accurately on unseen people (**LOSO**) and unseen stimuli (**LSO**). This plan lists high-level feature stories, dependencies, and release gates. Detailed designs will live in separate Feature Specs for each story.

> [!info] Delivery Philosophy
> Phase 1 follows a **start-simple, iterative** approach across three releases (`R1.1` to `R1.3`). Foundational **MLOps** starts on Day 0 in `R1.1`. New modeling and MLOps capabilities are added only when a release requires them.

---

## 1. Phase 1 Scope and Release Structure

Phase 1 uses **DEAP** as the primary multimodal dataset and **MAHNOB-HCI** as the secondary cross-dataset check.

- **Release `R1.1` (Foundation & Baselines):** Stand up the Day-0 MLOps spine, verify leak-free DEAP splits, and freeze classical baselines.
- **Release `R1.2` (DEAP Multimodal Teacher):** Cache frozen **FM** embeddings on Spot **GPUs**, normalize user baselines, and validate the DEAP Multimodal Teacher ($L_T$).
- **Release `R1.3` (Full-Sensor & Cross-Dataset Sign-Off):** Add **EDA** embeddings, validate generalization on MAHNOB-HCI, audit identity leakage, and freeze Teacher artifacts for Phase 2.

---

## 2. Phase 1 Feature Stories

Each story below will have its own Feature Spec before implementation starts.

### 2.1 Release `R1.1` — Classical Baseline & Day-0 MLOps Spine (DEAP)

| Story ID   | Feature Story                                | Description                                                                                                                                           | Dependencies       |
| :--------- | :------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------- |
| **P1-S01** | Repository & Reproducible Environment        | Create the project repository with containerized Python environments, config management, and basic **CI/CD** test hooks.                              | None               |
| **P1-S02** | Day-0 Cloud Storage, Data Lineage & Tracking | Provision encrypted **S3** storage, **DVC** remote versioning, and a stoppable **EC2** **MLflow** tracking server backed by PostgreSQL.               | `P1-S01`           |
| **P1-S03** | DEAP Canonicalization & Label Mapping        | Convert raw DEAP recordings into standardized windowed Parquet manifests with locked **SAM** cutoffs and consensus concordance labels.                | `P1-S02`           |
| **P1-S04** | Leak-Free Split Engine & CI Leakage Gate     | Build **LOSO**, **LSO**, and Bi-Disjoint split generators backed by **LibEER**, plus an automated **CI** gate blocking trial or subject leakage.      | `P1-S01`, `P1-S03` |
| **P1-S05** | Track A vs. Track B Leakage Verification     | Run a side-by-side comparison of published DEAP splits against Bi-Disjoint splits to prove the harness detects segment leakage.                       | `P1-S04`           |
| **P1-S06** | Classical EEG & Peripheral Baselines         | Train classical **EEG** (**rPSD**, **DE**, Riemannian) and peripheral (**PPG**, **EDA**) baselines on DEAP with fold-only scaling and MLflow logging. | `P1-S02`, `P1-S04` |

### 2.2 Release `R1.2` — Frozen Foundation Multimodal Teacher (DEAP)

| Story ID   | Feature Story                           | Description                                                                                                                      | Dependencies                 |
| :--------- | :-------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------- | :--------------------------- |
| **P1-S07** | Ephemeral Spot GPU Compute Setup        | Configure on-demand **AWS** Spot GPU jobs via **SkyPilot** to run heavy feature extraction and training runs cost-effectively.   | `P1-S01`, `P1-S02`           |
| **P1-S08** | Frozen EEG Foundation Embedding Caching | Extract and cache frozen EEG embeddings (**LUNA** or **REVE**) for all DEAP windows into DVC-tracked S3 shards.                  | `P1-S03`, `P1-S07`           |
| **P1-S09** | Frozen PPG Foundation Embedding Caching | Extract and cache frozen cardiac embeddings (**NormWear-2**) for all DEAP PPG windows into DVC-tracked S3 shards.                | `P1-S03`, `P1-S07`           |
| **P1-S10** | Per-Subject Baseline Normalization      | Apply pooled pre-trial resting centroid subtraction for EEG and fold-local calibration normalization for peripheral embeddings.  | `P1-S04`, `P1-S08`, `P1-S09` |
| **P1-S11** | Multimodal & EEG-Only Teacher Training  | Train the DEAP Multimodal Teacher ($L_T$) and an EEG-only Teacher baseline under dual checkpoints ($V_K$ and Fixed Final Epoch). | `P1-S06`, `P1-S10`           |
| **P1-S12** | Bootstrap CI & DEAP Concordance Audit   | Automate pooled out-of-fold paired subject-level bootstrap **CI** evaluation and DEAP consensus Concordance testing.             | `P1-S04`, `P1-S11`           |

### 2.3 Release `R1.3` — Multi-Sensor & Cross-Dataset Teacher (DEAP + MAHNOB-HCI)

| Story ID   | Feature Story                           | Description                                                                                                                            | Dependencies                 |
| :--------- | :-------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------- |
| **P1-S13** | Frozen EDA Foundation Model Integration | Extract and cache frozen **EDAMAME** embeddings for DEAP and integrate EDA into the Multimodal Teacher ($L_T$).                        | `P1-S07`, `P1-S10`, `P1-S11` |
| **P1-S14** | MAHNOB-HCI Canonicalization & Alignment | Canonicalize MAHNOB-HCI into the standard Parquet schema, align **ECG** timing with PPG windows, and cache frozen FM embeddings.       | `P1-S02`, `P1-S04`, `P1-S07` |
| **P1-S15** | Cross-Dataset Teacher Validation        | Evaluate the full-sensor Multimodal Teacher on MAHNOB-HCI under leak-free splits to verify generalization beyond DEAP.                 | `P1-S12`, `P1-S13`, `P1-S14` |
| **P1-S16** | Subject-Identity Linear Probe Audit     | Run a subject-identity classifier on $L_T$ embeddings to verify that baseline normalization suppresses personal identity leakage.      | `P1-S11`, `P1-S13`           |
| **P1-S17** | Automated Gate 1 Check & Teacher Freeze | Run the full automated Gate 1 verification suite and freeze the approved Teacher checkpoints, heads, and $L_T$ embeddings for Phase 2. | `P1-S12`, `P1-S15`, `P1-S16` |

---

## 3. Release-Level Gating Criteria

Each release must pass all of its gate criteria before the team starts the next release. **Arousal**, **Valence**, and **Stress** are always reported separately.

### 3.1 Release `R1.1` Gate — Foundation, Split Hygiene & Baseline Freeze

- **MLOps Readiness:** Encrypted S3 buckets (**KMS**), DVC remote sync, MLflow tracking, and GitHub Actions CI run reliably end-to-end.
- **Zero Leakage:** The `assert_no_leakage` CI gate passes $100\%$ on LOSO, LSO, and Bi-Disjoint DEAP splits with fold-local scaling only.
- **Leakage Detection Proof:** Track A vs. Track B results confirm the harness exposes inflated accuracy caused by segment-level DEAP leakage.
- **Frozen Baselines:** Classical EEG and peripheral baseline scores (balanced accuracy, macro-F1) and locked configs are logged in MLflow.

### 3.2 Release `R1.2` Gate — DEAP Multimodal Teacher Proof

- **Cache & Normalization Hygiene:** Frozen EEG and PPG embeddings are versioned in DVC with zero test-fold leakage in centroid normalization.
- **Dual-Checkpoint Discipline:** Both $V_K$ and Fixed Final Epoch checkpoints are evaluated on untouched test folds for all models.
- **Statistical Superiority (DEAP):** Pooled out-of-fold paired subject-level bootstrap $95\%$ CI $> 0$ over both the `R1.1` classical baseline and the EEG-only Teacher on LOSO, LSO, and Bi-Disjoint splits.
- **Target Validity (Concordance):** DEAP consensus-concordant trial accuracy exceeds discordant trial accuracy by $> 5$ percentage points.

### 3.3 Release `R1.3` Gate (Phase 1 Exit Gate / Gate 1) — Teacher Sign-Off

- **Full-Sensor Teacher Pass:** Adding frozen EDA embeddings meets or improves upon all `R1.2` statistical superiority and Concordance gates on DEAP.
- **Cross-Dataset Generalization:** The Multimodal Teacher outperforms classical baselines on MAHNOB-HCI under leak-free splits.
- **Identity Protection Pass:** Subject-identity linear probe audit confirms baseline normalization reduces subject-ID accuracy in $L_T$ without hurting emotion scores.
- **Phase 2 Handoff Complete:** Approved Teacher checkpoints, frozen Arousal/Valence heads, and cached $L_T$ embeddings are registered in MLflow and locked in DVC.

---

## 4. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition                                                                                                              |
| :------------- | :------------------------------------------------------------------------------------------------------------------------------------ |
| **AWS**        | **Amazon Web Services** — cloud platform hosting SAMAV's offline storage and compute infrastructure.                                  |
| **CI**         | **Confidence Interval** (in statistics, e.g., $95\%$ bootstrap CI) or **Continuous Integration** (in software automation).            |
| **CI/CD**      | **Continuous Integration / Continuous Delivery** — automated code testing and validation checks on every change.                      |
| **DE**         | **Differential Entropy** — classical frequency-band EEG feature measuring brainwave complexity.                                       |
| **DEAP**       | **Database for Emotion Analysis using Physiological Signals** — primary paired multimodal dataset ($32$ subjects, EEG, PPG, EDA).     |
| **DVC**        | **Data Version Control** — open-source tool that versions datasets, split manifests, and cached embeddings.                           |
| **EC2**        | **Elastic Compute Cloud** — virtual servers on AWS used for tracking servers and training jobs.                                       |
| **ECG**        | **Electrocardiography** — electrical heart-rhythm sensor used in MAHNOB-HCI.                                                          |
| **EDA**        | **Electrodermal Activity** — skin electrical conductivity changes driven by microscopic sweat gland activity.                         |
| **EDAMAME**    | Pre-trained wearable Foundation Model specialized for electrodermal activity (EDA) signals.                                           |
| **EEG**        | **Electroencephalography** — scalp sensors measuring electrical brainwave activity.                                                   |
| **FM**         | **Foundation Model** — large neural network pre-trained on massive biosignal datasets.                                                |
| **GPU**        | **Graphics Processing Unit** — specialized hardware accelerating deep learning and embedding extraction.                              |
| **KMS**        | **Key Management Service** — AWS encryption service protecting stored datasets and artifacts.                                         |
| **LibEER**     | Open-source benchmark library standardizing EEG emotion preprocessing and split generation.                                           |
| **LOSO**       | **Leave-One-Subject-Out** — subject-disjoint evaluation testing generalization to unseen people.                                      |
| **LSO**        | **Leave-Stimulus-Out** — evaluation protocol testing generalization to unseen video clips or tasks.                                   |
| **LUNA**       | Montage-invariant EEG Foundation Model pre-trained on $>21,000\text{ hours}$ of brain recordings.                                     |
| **MAHNOB-HCI** | **Multimodal Database for Affect Recognition (Human-Computer Interaction)** — secondary paired EEG/ECG/EDA validation dataset.        |
| **ML**         | **Machine Learning** — statistical algorithms that learn predictive patterns from data.                                               |
| **MLD**        | **Multimodal Latent Distillation** — transferring emotional representations from a multimodal Teacher ($L_T$) to a wearable Student.  |
| **MLOps**      | **Machine Learning Operations** — automated practices for data lineage, experiment tracking, and validation gates.                    |
| **NormWear-2** | Pre-trained wearable Foundation Model for cardiac (PPG/ECG) and motion signals.                                                       |
| **PPG**        | **Photoplethysmography** — optical pulse sensor used in DEAP and consumer wearables.                                                  |
| **REVE**       | Montage-invariant EEG Foundation Model pre-trained across $25,000$ subjects.                                                          |
| **rPSD**       | **Relative Power Spectral Density** — classical EEG feature summarizing power across brainwave frequency bands.                       |
| **S3**         | **Simple Storage Service** — AWS object storage hosting encrypted datasets, embeddings, and MLflow artifacts.                         |
| **SAM**        | **Self-Assessment Manikin** — $1\text{--}9$ rating scale used in DEAP for subjective Valence and Arousal labels.                      |
| **SAMAV**      | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system.                                 |
| $L_T$          | **Teacher Latent Representation** — compressed emotional feature vector produced by the Multimodal Teacher.                           |
| $V_K$          | **Validation-Selected Checkpoint** — best training epoch chosen by validation score, always reported alongside the fixed final epoch. |
