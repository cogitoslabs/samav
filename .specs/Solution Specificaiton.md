---
title: SAMAV Solution Specification
project: SAMAV (Emotion Regulation Support Agent)
version: "0.4.3"
status: Revised (On-Device, Iterative & 2026 Tech-Aligned)
date: 2026-12-30
tags:
  - SAMAV
  - affective-computing
  - EEG
  - wearables
  - knowledge-distillation
  - MLOps
  - on-device-ai
  - solution-specification
aliases:
  - SAMAV Spec v0.4
  - SAMAV Solution Specification
---

# SAMAV Solution Specification

> [!abstract] Document Purpose
> This document defines the product scope, architecture, technology stack, incremental **MLOps** foundation, and 4-phase delivery plan for **SAMAV**. SAMAV is an on-device wellness agent powered by **Multimodal Latent Distillation (MLD)**. Detailed database schemas, interface contracts, and class designs belong in a separate **Design Specification** document.

> [!info] Summary of Updates in v0.4.1–v0.4.3
>
> - **100% On-Device Inference Locked:** All live inference runs locally on the smartphone via **ONNX Runtime**. No cloud serving fleet is used. Raw biosignals never leave the phone.
> - **Late-2026 Version & Hybrid Compute Alignment:** Standardized on **Python 3.12**, **PostgreSQL 18.7**, **Terraform** ($\ge 1.15.0$, AWS provider `~> 6.0`), **ONNX** opset $18\text{--}20$ (**ONNX Runtime** $\ge 1.32.0$), **EC2** `t4g.medium` (**ARM**) control plane, a 3-backend hybrid GPU runner (**Local**, **Colab Pro** CLI / 1-cell `.ipynb` + `rclone`, and **SkyPilot** `g6.xlarge`/`g6e.xlarge` **AWS Spot GPUs**), SHA-pinned `.safetensors` backbones, and current Python package floors (**Pydantic** $\ge 2.14$, **MLflow** $\ge 3.18$, **NeuroKit2** $\ge 0.3.0$, **PyTorch** $\ge 2.15$, **Evidently AI** $\ge 0.7.23$).
> - **DEAP Baseline, GSR Polarity & Label Rules Fixed:** Pools $3\text{ s}$ pre-trial **EEG** snippets ($120\text{ s}$ total) for EEG centroids (followed by fold-local standardization), uses fold-local calm/neutral calibration windows for $30\text{ s}$ peripheral normalization, harmonizes DEAP Geneva (`s01–s22`) skin-resistance vs. Twente (`s23–s32`) skin-conductance polarity, and clarifies **UME** (trained on the **EDAMAME** archive; config alias `edamame`) as the frozen EDA foundation encoder.
> - **Secondary Cross-Dataset Pivot (MAHNOB-HCI $\rightarrow$ OpenNeuro DENS `ds003751` `v1.0.6`):** Replaces the offline/EULA-gated **MAHNOB-HCI** portal with openly downloadable **DENS** (*Dataset on Emotion with Naturalistic Stimuli*, OpenNeuro `ds003751` `v1.0.6` / NEMAR `on003751`: $34$ rated of $40$ raw BIDS subjects across $9\text{--}11$ clips = $364$ `60 s` trials / $1{,}456$ windows across $20$ stimuli, $129$-ch EGI EEG `E1`–`E129` CAR-re-referenced and mapped to DEAP-ordered $32$-ch 10–20 + $1$-ch chest **ECG** @ $250 \rightarrow 128\text{ Hz}$, $80\text{ s}$ resting block sliced into $3\text{ s}$ baselines, $1\text{--}9$ **SAM** ratings, `bi_disjoint_folds=4`). Because DENS has no EDA channel, **DEAP** anchors 3-modality (`EEG + PPG + EDA`) and Profile 2 (`PPG + EDA`) proofs while **DENS** validates cross-dataset generalization for `eeg_only` and 2-modality `multimodal` / Profile 1 (`EEG + Cardiac`).
> - **Locked Gate 1 Protocol & Bi-Disjoint Leakage Checks:** Pools out-of-fold predictions across folds for paired subject-level bootstrap **CI** tests (`AUROC`, trained `Valence`/`Arousal` heads, dual $V_K$ & Fixed Final Epoch checkpoints, $B = 2{,}000$) and target-mean `Balanced Accuracy` Concordance ($> 5\text{ pp}$). Adds a **Track A vs. Track B** leakage check in `R1.1`.
> - **Runtime JSON & SLM Alignment:** Enforces `null` valence fields whenever SAMAV abstains. Aligns the optional `R4.3` paraphraser strictly to quantized `Qwen3.5-0.8B` (**GGUF**) with deterministic output verification.
> - **Controlled Phase 4 Pilot:** Defines volunteer size, duration, a within-subject randomized control arm, and user consent/deletion rules.

---

## 1. Problem Statement and Product Scope

### 1.1 Core Objective and Trade-offs

**SAMAV** is a private, on-device emotion regulation agent. It detects negative emotional states from everyday wearable signals and suggests timely contemplative or breathwork exercises. Building SAMAV requires balancing three engineering trade-offs:

- **Accuracy vs. Convenience:** Lab scalp **EEG** combined with peripheral body sensors (**ECG**, **PPG**, **HRV**, **EDA**) gives strong emotion detection. Everyday wearables only capture non-EEG peripheral signals.
- **Arousal vs. Valence Detection:** Peripheral body sensors reliably detect **Arousal** (energy intensity, such as calm vs. stressed). They struggle to separate **Valence** (pleasant vs. unpleasant feeling, such as excitement vs. anxiety).
- **Privacy and Latency vs. Model Size:** Cloud models offer large capacity, but they create privacy risks (**HIPAA**/**GDPR**) and network delays. Local smartphone models protect privacy and work offline, but they have strict memory and battery limits.

SAMAV resolves these trade-offs in two steps. First, it trains a **Multimodal Teacher Model ($L_T$)** offline using paired lab EEG and peripheral data. Second, it distills that knowledge into a compact **Wearable Student Model ($L_S$)** that runs $100\%$ locally on a smartphone without EEG hardware.

### 1.2 Target Emotional States

SAMAV maps emotions along two axes: **Valence** (positive to negative) and **Arousal** (high energy to low energy).

- **In Scope (Priority):** Negative valence states. Specifically, **Fear / Anxiety / Stress** (Negative Valence, High Arousal) and **Sadness / Lethargy** (Negative Valence, Low Arousal).
- **Out of Scope (Low Priority):** Positive valence states. Specifically, **Excitement** (Positive Valence, High Arousal) and **Contentment** (Positive Valence, Low Arousal).

### 1.3 Core Validation Hypotheses (1 Hypothesis = 1 Phase)

SAMAV must pass four validation hypotheses. Each hypothesis governs one project phase:

1. **Hypothesis 1 — Teacher Validity (Phase 1):** A multimodal Teacher ($L_T$) predicts target emotional states accurately on unseen people (**LOSO**) and unseen stimuli (**LSO**). Its accuracy reflects felt emotion rather than video clip memorization.
2. **Hypothesis 2 — Distillation Fidelity & Safe Abstention (Phase 2):** A compact non-EEG Student ($L_S$) replicates the Teacher's predictions using only wearable signals. It reliably abstains on noisy, **OOD**, or valence-ambiguous inputs.
3. **Hypothesis 3 — Distillation Advantage (Phase 3):** The distilled Student ($L_S$) statistically beats a standalone baseline model trained directly on the exact same wearable signals without a Teacher.
4. **Hypothesis 4 — Intervention Efficacy (Phase 4):** Contemplative and breathwork practices triggered by SAMAV measurably improve physiological recovery and user-reported mood in daily life compared to silent observation.

### 1.4 Non-Goals, Clinical Boundaries, and Situational Safety

- SAMAV is a **self-regulation and wellness tool**. It is not a medical diagnostic device or a clinical therapy replacement.
- SAMAV never outputs medical diagnoses, psychiatric labels, or clinical advice (for example, _"You have clinical depression"_).
- When sensor quality is poor or valence variance ($\sigma^2_{\text{valence}}$) is high, SAMAV abstains rather than guessing.
- **Situational Safety:** SAMAV suppresses eyes-closed breathwork prompts during active movement (walking, running, or driving). It also displays a non-diagnostic support notice if a user repeatedly logs severe distress.

---

## 2. System Architecture and Core Components

### 2.1 End-to-End 100% On-Device Workflow

SAMAV splits heavy offline training from lightweight, $100\%$ local smartphone execution:

1. **Offline Teacher Training (Phase 1):** Extract embeddings from paired lab data (**EEG + PPG + EDA**) using frozen **FMs**. Cache embeddings once per data split to cut compute by roughly $300\times$. Apply per-subject baseline normalization, then train the Teacher fusion network ($L_T$) and split Arousal/Valence heads.
2. **Offline Student Distillation (Phases 2–3):** Freeze the Teacher representations ($L_T$) and Teacher classification heads. Train a compact wearable Student ($L_S$) with the **BioX-Bridge** adapter and a per-anchor **Reliability-Gated Hybrid Loss**. Benchmark against a direct wearable baseline on identical splits.
3. **100% Local Smartphone Runtime (Phase 4):** A wearable streams peripheral data to the smartphone over **BLE**. A native mobile **DSP** module checks signal quality and computes biomarkers. **ONNX Runtime** runs the Student model locally using the phone's encrypted **BaselineStore**. A deterministic **Regulation Advisor** selects a practice, stays silent, or sends a 1-tap **EMA** prompt.
4. **Optional Pilot Telemetry Review (Phase 4):** With user consent, anonymized batched **JSON** summaries (never raw waveforms) are reviewed offline for drift and recovery analysis.

```text
+-----------------------------------------------------------------------------+
| 1. OFFLINE R&D AND DISTILLATION (EC2 t4g.medium + Local / Colab / Spot GPU) |
|                                                                             |
|  Paired Lab Data (DEAP Primary; DENS ds003751 Secondary)                    |
|        |                                                                    |
|        v                                                                    |
|  Frozen Foundation Encoders (LUNA/REVE + NormWear-2 + UME/EDAMAME)          |
|        |  --> Extract once & cache to S3/DVC (Parquet)                      |
|        v                                                                    |
|  Per-Subject Baseline Normalization (EEG 120s pool / Fold-local Periph)     |
|        |                                                                    |
|        +-----------------------------------------+                          |
|        v                                         v                          |
|  Multimodal Teacher (L_T)               Matching Wearable-Only Windows      |
|   + Trained Arousal/Valence Heads                |                          |
|        | (Freeze L_T & Heads)                    v                          |
|        |                              Wearable Student + BioX-Bridge (L_S)  |
|        |                                 + Heteroscedastic Variance Head    |
|        +-------------------+---------------------+                          |
|                            v                                                |
|            Per-Anchor Reliability-Gated Hybrid Loss                         |
|                            |                                                |
|                            v                                                |
|            Automated Gates 1-3 & Calibration Audit                          |
|                            |                                                |
|                            v  (Export ONNX Opset 18+ / OOD / Thresholds)    |
+----------------------------|------------------------------------------------+
                             |  Bundled into Mobile App (Zero Cloud Serving)
                             v
+-----------------------------------------------------------------------------+
| 2. 100% ON-DEVICE RUNTIME (Zero-EEG, Offline-First Smartphone)              |
|                                                                             |
|  [Node 1: Wearable Sensor] --(BLE: Raw or 30s Batches)--> [Node 2: Phone]   |
|                                                                |            |
|    Native Signal-Quality & Motion Gate ------------------------+            |
|        | (If "poor": skip inference, no action)                             |
|        v                                                                    |
|    Native Mobile DSP (HRV RMSSD, EDA SCR peaks)                             |
|        |                                                                    |
|        v                                                                    |
|    ONNX Runtime Student + Local Encrypted BaselineStore + OOD Guard         |
|        |                                                                    |
|        v                                                                    |
|    Native-Validated Biomarker JSON (null valence when abstained)            |
|        |                                                                    |
|        v                                                                    |
|    Deterministic Regulation Advisor (Persistence + Cooldown Rules)          |
|        |                                                                    |
|        +--> Breathwork / Grounding Template | Silent | 1-Tap EMA Check-in   |
|                                                                             |
|    (Phase 4 Opt-In: Anonymized JSON Telemetry --> Evidently AI Review)      |
+-----------------------------------------------------------------------------+
```

### 2.2 Core Solution Components

#### Component 1: Multimodal Teacher — Offline Reference ($L_T$)

- **Purpose:** Learn a clean, subject-normalized emotional representation ($L_T$) from paired lab signals (**EEG + PPG + EDA**).
- **Architecture:** Pairs frozen montage-invariant EEG encoders (**LUNA** or **REVE**) with frozen wearable encoders (**NormWear-2** for cardiac signals and **UME**—trained on the **EDAMAME** archive, config alias `edamame`—for 3-channel `[mixed, phasic, tonic]` skin conductance @ $4\text{ Hz}$). Benchmarked against a classical **MNE-Python** + **pyRiemann** (**rPSD**, **DE**, Riemannian covariance) + **NeuroKit2** / **LightGBM** baseline (dispatching `nk.ppg_process` + EDA on DEAP and `nk.ecg_process` R-peak HRV with `NaN`/cardiac-only absent-EDA handling on 2-modality DENS chest `ECG`).
- **Two Shared Heads & Derived Stress Target:** Trains two binary linear classification heads (`head_valence`, `head_arousal`) on $L_T$—matching Phase 2's shared frozen-head distillation contract—and deterministically derives high-arousal/low-valence stress probability as $P(\text{stress}) = (1 - P(V=1)) \cdot P(A=1)$ at inference. Checkpoints persist strictly in pickle-free `.safetensors` format.
- **Scope Limit:** Scratch-built graph or state-space networks are excluded to avoid sensor layout rigidity and overfitting on small lab datasets.

#### Component 2: Distilled Wearable Student — On-Device Emotion Estimation ($L_S$)

- **Purpose:** Estimate Arousal, Valence, and Valence uncertainty from non-EEG wearable signals over $30\text{--}60\text{ s}$ windows.
- **Shared Frozen Heads:** The Student copies and freezes the Teacher's classification heads (`head_arousal`, `head_valence`). Sharing decision boundaries stops $L_S$ from drifting away from $L_T$.
- **BioX-Bridge & Reliability-Gated Loss:** Uses a low-rank **BioX-Bridge** adapter (cutting trainable bridge parameters by $88\text{--}99\%$) capped at $\le 5\text{M}$ trainable parameters. Trains with a per-anchor **Reliability-Gated Hybrid Loss**:
  $$\mathcal{L}_{\text{Student}} = \frac{1}{B}\sum_{i=1}^{B} w_{\text{gate}, i} \cdot \left( \alpha \mathcal{L}_{\text{contrastive}, i}(L_S, L_T) + \beta \mathcal{L}_{\text{KL}, i}(P_S, P_T) \right) + \gamma \mathcal{L}_{\text{task}}(P_S, Y)$$
  The per-window confidence gate $w_{\text{gate}, i} \in [0, 1]$ (**BioKD**) weights each training anchor individually inside both the contrastive and **KL** terms.
- **Uncertainty & OOD Guard:** A heteroscedastic variance head predicts $\sigma^2_{\text{valence}}$, trained inside $\mathcal{L}_{\text{task}}$ via variance-attenuated cross-entropy. Paired with a Mahalanobis **OOD** distance check in latent space, high uncertainty sets `"abstain_valence": true`.
- **On-Device Backbone Budget Strategy:** Offline training caches frozen wearable embeddings, but live smartphone inference must process raw sensor streams inside strict mobile limits ($\le 150\text{ MB}$ peak **RAM**, $\le 250\text{ ms}$ latency per window, $\le 5\%$ extra hourly battery drain). Before Phase 4 export, SAMAV locks one of two paths:
  - **Path A:** Quantized (**INT8**/**FP16**) `NormWear-2` (+ `EDAMAME`) + `BioX-Bridge` exported as a single **ONNX** graph (opset $18$ or $20$), if device benchmarks meet all budgets.
  - **Path B:** End-to-end distillation of the wearable pipeline into one compact raw-signal Student ($\le 5\text{M}$ total parameters end-to-end) for **ONNX Runtime**.

#### Component 3: Signal Processing and Structured Biomarker JSON

- **Offline vs. Mobile Code Split:** Python tools (**NeuroKit2** $\ge 0.3.0$ and **Pydantic** $\ge 2.14$) run strictly offline for **R&D** and **CI/CD** golden-vector tests. The phone executes lightweight native **DSP** (Swift, Kotlin, or C++) and native schema validation (`Codable` or `kotlinx.serialization`). No Python runtime is shipped on the phone.
- **Safe Nulling on Abstention:** Whenever `"abstain_valence": true` or `"signal_quality": "poor"`, both `"valence_estimate"` and `"valence_confidence"` **must be `null`** (never `0.0`). This prevents downstream screens from mistaking abstention for neutral mood.

Example runtime payload (abstained valence):

```json
{
  "schema_version": "0.4",
  "timestamp_utc": "2026-11-30T10:30:00Z",
  "observation_window_seconds": 30,
  "signal_quality": "acceptable",
  "motion_state": "stationary",
  "arousal_estimate": 0.72,
  "arousal_confidence": 0.89,
  "valence_estimate": null,
  "valence_confidence": null,
  "valence_variance": 0.21,
  "abstain_valence": true,
  "biomarkers": {
    "hrv_rmssd_ms": 19.4,
    "eda_scr_peaks_per_min": 8.5
  }
}
```

> [!important] Runtime Boundary
> Offline training metrics such as `latent_teacher_similarity` are logged in **MLflow** only. They are excluded from user-facing runtime **JSON** because the Teacher does not run on the phone.

#### Component 4: Deterministic Regulation Advisor

- **Purpose:** Consume the validated Biomarker JSON, apply persistence and safety rules, and choose a verified practice, remain silent, or send a 1-tap **EMA** prompt.
- **Deterministic Default:** Uses verified local text and audio breathwork scripts with zero hallucination risk.
- **Deferred SLM Upgrade (`R4.3` Only):** An optional local **SLM** paraphraser—quantized `Qwen3.5-0.8B` (**GGUF** via **Llama.cpp**), distilled from `Qwen3.8-27B` and guarded by a deterministic verifier (`verify_paraphrase`)—is strictly deferred until `R4.2` proves core intervention efficacy.

---

## 3. Dataset Strategy, Label Rules, and Signal Processing

### 3.1 Unified Dataset Spine (DEAP-First Strategy)

Using **DEAP** as the single primary dataset across Phases 1–3 guarantees that Hypotheses 1, 2, and 3 are proven on identical subjects, stimuli, and $30\text{ s}$ window splits.

| Dataset                                      | Modalities                                                                                                   | Scale                                                                                                                    | Role in SAMAV                                                                                                                                                                |
| :------------------------------------------- | :----------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **DEAP** _(Primary)_                         | 32-ch EEG, Finger PPG (**BVP**), EDA (**GSR**), $3\text{ s}$ Pre-Trial Baseline                              | $32$ subjects $\times$ $40$ clips ($1{,}280$ `60 s` trials / $5{,}120$ windows)                                          | **Core 3-modality proof dataset across Phases 1–3 (`Rx.1`–`Rx.3`)** for Hypotheses 1, 2, and 3 (including `full_multimodal` and Profile 2 `+ EDA`).                          |
| **DENS (`ds003751` `v1.0.6`)** _(Secondary)_ | 129-ch EGI EEG (`E1`–`E129` CAR $\rightarrow$ 32-ch 10–20), 1-ch Chest ECG (No EDA), $80\text{ s}$ Resting Block | $34$ rated subjects ($6$ of $40$ unrated excluded) $\times$ $9\text{--}11$ clips ($364$ `60 s` trials / $1{,}456$ windows across $20$ stimuli) | **Cross-dataset generalization check in `R1.3`, `R2.3`, `R3.1`** (`eeg_only` & 2-modality `EEG + Cardiac` / Profile 1; chest ECG mapped to `"ppg"` slot for **NormWear-2**). |
| **WESAD & PPG-DaLiA** _(Wearable-only)_      | Wrist PPG, EDA, 3-axis **ACC** (No EEG)                                                                      | $15$ subjects each (Empatica E4)                                                                                         | **Phase 4 (`R4.1`) pre-pilot calibration only**—tunes wrist motion gates and mobile DSP parity.                                                                              |

> [!note] Scope Discipline & Sensor Caveat
> **MAHNOB-HCI** (portal offline/EULA-blocked) is replaced by openly downloadable **DENS** (OpenNeuro `ds003751` / NEMAR `on003751`) for `EEG + Cardiac` cross-dataset checks while **DEAP** anchors 3-modality (`+ EDA`) proofs; **AMIGOS** and **DREAMER** remain excluded to avoid 14-channel consumer EEG overhead. Because DEAP and DENS use seated lab sensors with no wrist accelerometer, 3-axis motion is isolated strictly to the runtime Signal-Quality Gate and calibrated using **WESAD** and **PPG-DaLiA**.

### 3.2 DEAP & DENS Baseline Alignment, Signal Conditioning, Label Mapping, and Split Rules

Explicit empirical rules eliminate hidden dataset and BIDS traps across **DEAP** and **DENS (`ds003751` `v1.0.6`)**:

- **DEAP $3\text{ s}$ Baseline vs. $30\text{ s}$ Window Rule:** A single $3\text{ s}$ pre-trial snippet cannot compute $30\text{ s}$ **RMSSD** or feed a $30\text{ s}$ wearable encoder.
  - _EEG Baseline:_ Pool all unlabeled $3\text{ s}$ resting EEG baseline slices per subject ($40 \times 3\text{ s} = 120\text{ s}$ on DEAP; $9\text{--}11 \times 3\text{ s}$ on DENS) to compute each subject's resting-state EEG latent centroid, followed by `all_train` fold-local z-score standardization to remove residual $30\text{ s}$-vs-$3\text{ s}$ activation offsets.
  - _Peripheral Baseline:_ Normalize $30\text{ s}$ PPG/ECG/EDA embeddings strictly using fold-local low-arousal/neutral calibration windows during offline training (`(arousal_bin == 0) | is_neutral_arousal`, with deterministic fallback to `all_train` below `32` windows), and using Day-0 stationary resting collection during Phase 4 runtime.
- **DEAP Site-Specific GSR Polarity Harmonization (`s01–s22` Resistance vs. `s23–s32` Conductance):** In DEAP's official `data_preprocessed_python` files, Geneva subjects (`s01`–`s22`) store mean-centered skin resistance in Ohms (sympathetic SCR sweat bursts appear as downward drops), whereas Twente subjects (`s23`–`s32`) store skin conductance in nanoSiemens (upward SCR peaks). Conductance-pretrained foundation encoders (**UME/EDAMAME**) and wearable EDA pipelines apply sign negation (`-x`) on the fly for `s01`–`s22` (without modifying canonical `.npz` archives) so all 32 subjects share upward conductance-aligned SCR polarity.
- **DENS EGI-129 Online `Cz` Reference (`E129 = VREF` Flatline), CAR Conditioning & $3\text{ s}$ Resting Slices:** Raw DENS `.set`/`.fdt` files record `129` EGI HydroCel EEG channels (`E1`–`E128` + online vertex reference `E129` `VREF`, stored as identically `0.0` with unfiltered DC offsets in $\mu\text{V}$) plus chest `ECG` at $250\text{ Hz}$. SAMAV restores $\mu\text{V}$ (`* 1e6`), applies whole-recording Common-Average Re-Referencing (CAR) across `E1`–`E129` (reconstructing non-zero CAR `Cz` on `E129` to match DEAP's CAR spatial reference) and continuous-recording zero-phase $0.5\text{ Hz}$ order-2 Butterworth high-pass conditioning before $250 \rightarrow 128\text{ Hz}$ polyphase resampling, extracts the locked 32-channel `Luu & Ferree (2005)` map in exact DEAP `0..31` 10–20 order + index `32` `ECG` (`"ppg"`), and slices non-overlapping $3\text{ s}$ (`384`-sample) baselines from each subject's $80\text{ s}$ (`base` $\rightarrow$ `bend`) resting block for exact `(n_trials, 33, 8064)` patch parity with DEAP.
- **DENS BIDS `events.tsv` Sample-Latency, Variable-Trial & `4`-Fold `Bi-Disjoint` Rules:** DENS `_task-emotion_events.tsv` stores `onset` in $250\text{ Hz}$ sample indices (`EEG.event.latency`, not seconds) across mixed-case `task-Emotion`/`task-emotion` filenames. Six unrated `sub-*` folders lacking `beh/` ratings (`sub-mit074`, `sub-mit079`, `sub-mit080`, `sub-mit104`, `sub-mit106`, `sub-mit107`) and truncated/unrated stimulus triggers are deterministically excluded in `provenance.json`, retaining all $34$ rated subjects ($9\text{--}11$ complete `60 s` trials/subject = $364$ trials / $1{,}456$ windows across $20$ stimuli, all $\ge 2$ subjects/stimulus). Because DENS's $34 \times 20$ subject $\times$ stimulus matrix is sparse ($364 / 680$ cells), DENS uses `loso_folds=5`, `lso_folds=5`, and `bi_disjoint_folds=4` (`configs/splits/dens.yaml`) so every diagonal `val`/`test` cell retains both binary classes (`require_both_classes=True`).
- **Continuous SAM Label Mapping & Peer-Concordance Audit:** Both DEAP and DENS use $1\text{--}9$ **SAM** ratings with a locked binary cutoff in **Hydra** configuration prior to training (midpoint at $5.0$, optional neutral-band $[4.5, 5.5]$ exclusion tested in ablation; participant self-reports always take priority). Each stimulus clip's intended quadrant is computed as the **leave-one-subject-out consensus quadrant** across all other subjects who rated that stimulus; a trial is _concordant_ if the participant's self-reported quadrant matches that consensus, and _discordant_ otherwise.

### 3.3 Target Wearable Profiles and Phase 4 Pilot Hardware

Mainstream smartwatches often block continuous raw **PPG**/**EDA** streaming over **BLE**. SAMAV targets two profiles with concrete Phase 4 pilot devices:

- **Profile 1 (Cardiac + Motion):** Optical PPG (**HR**, **IBI**, **HRV**) + 3-axis **ACC**.
  - _Pilot Reference Device:_ **Polar Verity Sense** (optical PPG + ACC via Polar BLE **SDK**) or **Polar H10** (chest IBI reference).
- **Profile 2 (Cardiac + EDA + Motion):** Optical PPG + EDA + 3-axis ACC.
  - _Pilot Reference Device:_ **Wear OS smartwatch** with Health Sensor **SDK** (raw/batched PPG, EDA, **IMU**) or **Empatica EmbracePlus**.
- **BLE Power Strategy:** Prefer on-wearable $30\text{ s}$ packet batching where supported; use continuous BLE streaming only during structured sessions.

### 3.4 Windowing, Signal Quality Gate, and Native DSP Parity

- **Timescale Alignment:** Both Teacher and Student align on $30\text{--}60\text{ s}$ **sliding windows** with $5\text{--}10\text{ s}$ **step increments**, indexed by integer window IDs (never floating-point timestamps). Short $4\text{ s}$ EEG embeddings are mean- and standard-deviation pooled across each window.
- **Signal-Quality Gate:** Checks 3-axis ACC **RMS** motion magnitude, optical contact flatlines, and physiological range bounds (valid pulse peaks and $1.0 < \text{RMSSD} < 300.0\text{ ms}$). Poor windows set `"signal_quality": "poor"` and skip inference.
- **Native DSP Parity:** Every mobile **DSP** release must pass **CI/CD** golden-vector tests comparing native `hrv_rmssd_ms` and `eda_scr_peaks_per_min` outputs against offline **NeuroKit2** ($\ge 0.3.0$) vectors.

### 3.5 Personalization and Day-0 Cold-Start UX

- **Local Encrypted BaselineStore:** The smartphone stores each user's resting latent centroid locally in encrypted storage. Raw signals never leave the phone.
- **Day-0 Cold-Start UX:** New users start in a silent **15-minute baseline collection mode** during calm stationary wear ($3\text{--}5$ clean windows) before SAMAV activates interventions.
- **Few-Shot Personalization:** Evaluated at $0$, $2$, $5$, and $15\text{ minutes}$ of user calibration in `R2.3` and updated via local 1-tap **EMA** labels in `R4.3`. EEG-only adapters (such as **FACE**) are never assumed to work on peripheral signals without validation.

---

## 4. Intervention Logic and User Experience Guardrails

### 4.1 State-to-Intervention Mapping

| Detected State                  | Arousal | Valence                          | Uncertainty / Gate                               | Advisor Action                                                                                                       |
| :------------------------------ | :------ | :------------------------------- | :----------------------------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| **Acute Stress / Fear**         | High    | Negative                         | Low $\sigma^2_{\text{valence}}$, In-Distribution | **Down-regulating:** Extended-exhale breathing, _Nadi Shodhana_ (alternate nostril), or _Bhramari_ (humming breath). |
| **Sadness / Lethargy**          | Low     | Negative                         | Low $\sigma^2_{\text{valence}}$, In-Distribution | **Up-regulating / Grounding:** Gentle activating breathwork, posture shift, or grounding audio cue.                  |
| **Ambiguous High Energy**       | High    | `null` (`abstain_valence: true`) | High $\sigma^2_{\text{valence}}$ or OOD          | **Trigger 1-Tap EMA Check-in:** Ask user before recommending a practice.                                             |
| **Ambiguous Low Energy**        | Low     | `null` (`abstain_valence: true`) | High $\sigma^2_{\text{valence}}$ or OOD          | **No Action:** Stay silent to avoid nagging during rest or focus.                                                    |
| **Calm / Neutral / Positive**   | Low–Mod | Neutral / Positive               | High Confidence                                  | **No Action:** Stay silent to prevent notification fatigue.                                                          |
| **Poor Signal / Active Motion** | Any     | `null`                           | `signal_quality: "poor"` or Active Motion        | **Skip / Suppress:** No inference or eyes-closed practice triggered.                                                 |

### 4.2 Temporal Persistence, Cooldowns, and Fatigue Controls

Sliding windows update every $5\text{--}10\text{ seconds}$, so the Advisor enforces three debouncing rules:

- **Persistence Filter:** A target state must hold across consecutive valid windows for at least $60\text{ seconds}$ before triggering a prompt.
- **Post-Action Cooldown:** Enforce a **30–60 minute cooldown** after any completed exercise, dismissed prompt, or answered EMA check-in.
- **Daily EMA Cap:** Limit unsolicited EMA check-ins to **4–6 prompts per day**.

### 4.3 Ambiguity Handling (EMA) and Recovery Tracking

- **1-Tap EMA Flow:** On sustained high arousal with `"abstain_valence": true`, SAMAV asks: _"Notice your energy is up—feeling stressed or just energized?"_ Tapping **Stressed** starts a calming practice; tapping **Energized** logs a local personalization label and stays silent.
- **Recovery Tracking:** SAMAV tracks `hrv_rmssd_ms` and `eda_scr_peaks_per_min` for $2\text{--}5\text{ minutes}$ after each practice, paired with an optional 1-tap rating (_"Did that help? Yes / No"_).

---

## 5. Technology Stack (Late-2026 Aligned)

SAMAV uses an open-source, portable stack with one clear default and explicit minimum version floors per layer:

| Architecture Layer           | Selected Technologies & Target Versions                                                                                                                                   | Phase Introduced                           | Purpose & Rationale                                                                                          |
| :--------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :----------------------------------------- | :----------------------------------------------------------------------------------------------------------- |
| **Core Runtime & Packaging** | **Python** `3.12.x` (**EOL** Oct 2028), **`uv`** (latest), **Docker** (`python:3.12-slim`), **Ruff**                                                                      | Phase 1 (`R1.1`)                           | Long support runway with full pre-built wheels across core ML and academic BCI libraries.                    |
| **Data Storage & Lineage**   | **Amazon S3** (**KMS**-encrypted), **DVC** ($\ge 3.67.1$), **Parquet**                                                                                                    | Phase 1 (`R1.1`)                           | Immutable versioning for datasets, split manifests, and cached embeddings.                                   |
| **Biosignal & Classical ML** | **MNE-Python**, **pyRiemann** ($\ge 0.12$), **NeuroKit2** ($\ge 0.3.0$), **LibEER**, **scikit-learn**, **LightGBM**                                                       | Phase 1 (`R1.1`)                           | Standardized preprocessing, leak-free splits, golden DSP vectors, and classical baselines.                   |
| **Deep Learning & FMs**      | **PyTorch** ($\ge 2.15.0$, pure-PyTorch loop), **Safetensors** ($\ge 0.5$), **Hydra** ($\ge 1.3.8$), **LUNA / REVE**, **NormWear-2**, **UME (EDAMAME)**                   | Phase 1 (`R1.2`–`R1.3`)                    | Config-locked training and 40-char SHA-pinned `.safetensors` frozen encoders for cache-first distillation.    |
| **Experiment Tracking & UI** | **MLflow** ($\ge 3.18.0$, aliases `@candidate`/`@champion`), **PostgreSQL** `18.7`, **GitHub Actions**, **Pytest** ($\ge 8.x$), **Pydantic** ($\ge 2.14$), **Streamlit** + **Plotly** | Phase 1 (`R1.1`–`R1.3`)                    | Tracks configs, dual checkpoints ($V_K$ vs. fixed final epoch), Gate 1–4 checks, and offline **SAMAV Workbench** (`samav ui`). |
| **Hybrid Training Compute**  | Stoppable **AWS EC2** (`t4g.medium` **ARM** control plane), **Local** / **Colab Pro** (CLI or 1-cell `.ipynb` + `rclone`) / **SkyPilot** **AWS Spot GPUs** (`g6`/`g6e`; `g5` fallback) | Phase 1 (`R1.1` / `R1.2`)                  | Unified 3-backend ephemeral GPU execution with `$SAMAV_COLAB_CACHE_RO` and air-gapped `RunBundle` replay.     |
| **100% On-Device Runtime**   | **ONNX Runtime** ($\ge 1.32.0$, **ONNX** opset $18$ or $20$), Native Mobile **DSP** (Swift / Kotlin / C++), Native JSON Validation, Encrypted Local Store                 | Phase 3 (`R3.3`) / Phase 4 (`R4.1`)        | Zero-cloud local inference, fast signal gating, and private local baseline storage.                          |
| **Automation & Pilot Ops**   | **Terraform** ($\ge 1.15.0$, `hashicorp/aws ~> 6.0`), **Prefect** ($\ge 3.6$), **Evidently AI** ($\ge 0.7.23$), **Llama.cpp (GGUF)** + `Qwen3.5-0.8B` _(optional `R4.3`)_ | Phase 3 (`R3.3`) / Phase 4 (`R4.2`–`R4.3`) | Infrastructure as code, scheduled retraining **DAGs**, offline pilot drift checks, and optional guarded SLM. |

---

## 6. Foundational MLOps Strategy (Incremental by Phase)

**MLOps is a Day-0 invariant, not an afterthought.** Core data lineage, split-leakage checks, and experiment tracking start in `R1.1`. Heavier capabilities are added strictly when a phase needs them.

### 6.1 Day-0 Invariants (Active From `R1.1` Onward)

- **Immutable Lineage:** Every dataset, split manifest, and cached embedding shard is versioned in **S3** (**KMS**-encrypted) via **DVC** ($\ge 3.67.1$).
- **Leak-Free Split Enforcement:** CI runs `assert_no_leakage` on every pull request. Windows from the same recording trial never cross train, validation, and test folds. All scalers fit strictly inside each training fold.
- **Dual-Checkpoint Reporting ($V_K$ vs. Fixed Final Epoch) & Supply-Chain Hardening:** The deterministic pure-**PyTorch** trainer evaluates both the validation-selected checkpoint ($V_K$) and the fixed final training epoch on the untouched test split, persisting pickle-free `.safetensors` checkpoints (`best_val.safetensors` and `final_epoch.safetensors`). All frozen **FM** weights enforce 40-char HuggingFace commit SHA pinning and `.safetensors`-only audited backbones (zero `trust_remote_code`, `torch.load`, or `pickle`), while CPU verification and CI pipelines run $100\%$ `torch`- and `scipy`-free.
- **Pooled Out-of-Fold Statistical Testing:** Under **Bi-Disjoint** splits on DEAP, single folds hold small test subsets, so Gates 1–3 pool out-of-fold test predictions across all folds before computing **paired subject-level cluster bootstrap $95\%$ CIs** ($B = 2{,}000$ deterministic subject draws, primary gating metric `AUROC` on the two trained shared heads `Valence` and `Arousal` across both $V_K$ and Fixed Final Epoch; derived `Stress` = `HALV` reported diagnostically). **LOSO**, **LSO**, and **Bi-Disjoint** metrics are always logged separately alongside **Arousal**, **Valence**, and **Stress**.
- **Pre-Registration Freeze:** Split manifests, **Hydra** configs, random seeds, SAM cutoffs, and gate thresholds are locked in **MLflow** ($\ge 3.18.0$) before each training cycle.

### 6.2 Incremental MLOps Growth Across Phases

| Phase                        | New MLOps Capabilities Added in This Phase                                                                                                                                                                                                                                                                         |
| :--------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Phase 1 (H1 — Teacher)**   | Encrypted S3 + DVC storage; stoppable `t4g.medium` EC2 MLflow + PostgreSQL `18.7`; GitHub Actions `assert_no_leakage` + Track A/B leakage check; 3-backend (`local` / `colab` / `aws_spot`) GPU embedding caching & active-role `teacher_latents.parquet` cache; automated Gate 1 bootstrap CI & Concordance audit; multi-page offline **SAMAV Workbench** (`samav ui`). |
| **Phase 2 (H2 — Student)**   | CI trainable parameter cap ($\le 5\text{M}$ params); automated validation quantile calibration for $\sigma^2_{\text{valence}}$; Mahalanobis OOD statistics bundling; automated Gate 2 noise/shuffled-label abstention & coverage-floor checks.                                                                     |
| **Phase 3 (H3 — Advantage)** | Automated Gate 3 head-to-head comparison against direct wearable baselines; MLflow 3.x Model Registry promotion (`@candidate` $\rightarrow$ `@champion`); automated **ONNX** (opset $18\text{--}20$) export + numerical parity checks; **Terraform** ($\ge 1.15.0$) + **Prefect** ($\ge 3.6$) retraining **DAGs**. |
| **Phase 4 (H4 — Pilot)**     | CI native mobile **DSP** golden-vector parity tests (`NeuroKit2 >= 0.3.0`); mobile RAM/latency/battery budget gates; **Evidently AI** ($\ge 0.7.23$) offline batch drift & abstention-rate monitoring; CI `verify_paraphrase` hallucination checks (if `R4.3` SLM is enabled).                                     |

---

## 7. Iterative 4-Phase Delivery Plan (1 Hypothesis = 1 Phase)

Each phase proves one hypothesis and progresses through three incremental releases (**Simple** $\rightarrow$ **Capability-Rich**). A phase cannot promote its model downstream until its automated Exit Gate passes.

### Phase 1: Hypothesis 1 — Multimodal Teacher Validity ($L_T$)

_Goal: Prove a multimodal Teacher decodes real emotional state accurately on unseen subjects and unseen stimuli._

- **`R1.1` — Classical Baseline + Day-0 MLOps Spine (DEAP):**
  - Stand up encrypted S3, DVC, stoppable `t4g.medium` EC2 MLflow (PostgreSQL `18.7`), and GitHub Actions CI on **Python 3.12**.
  - Run a **Track A (Published Split) vs. Track B (De-Confounded Bi-Disjoint Split)** verification to confirm the harness catches segment-level DEAP leakage.
  - Train classical baselines (**MNE-Python** + **pyRiemann** for EEG; **NeuroKit2** + **LightGBM** for PPG/EDA) on **DEAP** with fold-only scaling.
- **`R1.2` — Frozen Foundation Multimodal Teacher (DEAP):**
  - Extract and cache frozen **LUNA** (or **REVE**) EEG embeddings and **NormWear-2** PPG embeddings via the 3-backend GPU runner (**Local**, **Colab Pro**, or **SkyPilot** `g6.xlarge`/`g6e.xlarge` **AWS Spot GPUs**).
  - Apply $120\text{ s}$ pooled pre-trial EEG centroid subtraction (+ fold-local standardization) and fold-local calm/neutral peripheral normalization.
  - Train the Teacher fusion network ($L_T$, `mode="multimodal"`) and split Arousal/Valence heads under dual checkpoints ($V_K$ vs. Fixed Final Epoch).
- **`R1.3` — Multi-Sensor & Cross-Dataset Teacher (DEAP + DENS):**
  - Add frozen **UME** (trained on **EDAMAME**; config alias `edamame`) EDA embeddings on **DEAP** in a side-by-side `full_multimodal` (`eeg + ppg + eda`) mode, quantify controlled-ablation marginal EDA lift over `R1.2` `multimodal` (primarily an autonomic arousal signal), onboard/canonicalize **DENS (`ds003751` `v1.0.6`)** ($34$ rated subjects / $364$ `60 s` trials, whole-recording `E1`–`E129` CAR $\rightarrow$ DEAP-ordered 32-ch 10–20 EEG + $0.5\text{ Hz}$ high-pass, chest **ECG** mapped to the `"ppg"` cardiac slot @ $128\text{ Hz}$, and $3\text{ s}$ non-overlapping slices from the $80\text{ s}$ resting block), and validate cross-dataset generalization on **DENS** (`eeg_only` and 2-modality `multimodal` `EEG + Cardiac` against classical `MNE`/`pyRiemann` + `NeuroKit2` `nk.ecg_process` baselines across `5`-fold LOSO/LSO and `4`-fold Bi-Disjoint splits).
  - Run subject-identity linear probe audits to confirm $L_T$ prioritizes emotion over personal identity, then select and freeze the `@champion` Teacher (`full_multimodal` vs. `multimodal`) for Phase 2.
- **Phase 1 Exit Gate (Gate 1):**
  1. Pooled out-of-fold paired **subject-level cluster bootstrap $95\%$ CI** ($B = 2{,}000$, primary metric `AUROC` on trained `Valence` and `Arousal` heads) $> 0$ over both the `R1.1` classical baseline and an EEG-only Teacher across **LOSO**, **LSO**, and **Bi-Disjoint** splits (under both $V_K$ and Fixed Final Epoch).
  2. **DEAP Concordance Audit:** Target-mean `(Valence, Arousal)` `Balanced Accuracy` on consensus-concordant trials exceeds discordant trials by $> 5$ percentage points (`> 0.05`).

### Phase 2: Hypothesis 2 — Distillation Fidelity & Safe Abstention ($L_S \approx L_T$)

_Goal: Prove a compact non-EEG Student replicates the Teacher and safely abstains on noise or ambiguity._

- **`R2.1` — Minimal Latent Bridge (Profile 1: PPG Only on DEAP):**
  - Freeze fold-matched $L_T$, Teacher logits, and Teacher decision heads (`head_valence`, `head_arousal`) from Phase 1 (distilling each fold's Student strictly against that exact fold's frozen Teacher on `train`/`val` windows).
  - Train a compact **BioX-Bridge** Student ($\le 5\text{M}$ params) on DEAP Profile 1 windows using contrastive + **KL** loss.
- **`R2.2` — Reliability Gating, Heteroscedastic Uncertainty & OOD Guard:**
  - Add per-anchor **BioKD** teacher gating ($w_{\text{gate}, i}$), the heteroscedastic $\sigma^2_{\text{valence}}$ head, validation quantile threshold calibration, and Mahalanobis **OOD** latent checks.
- **`R2.3` — Profile 2 (PPG + EDA) & Personalization Curves:**
  - Add **UME/EDAMAME** (EDA) Student branches on **DEAP**, cross-check Profile 1 cardiac distillation on **DENS (`ds003751`)**, and evaluate few-shot calibration at $0$, $2$, $5$, and $15\text{ minutes}$.
- **Phase 2 Exit Gate (Gate 2):**
  1. Trainable parameters $\le 5\text{M}$ verified in CI.
  2. Gaussian noise triggers $\ge 95\%$ valence abstention; trial-shuffled labels collapse to chance ($50\% \pm 5\%$) with $\ge 90\%$ abstention.
  3. **Anti-Gaming Coverage Floor:** Retains $\ge 50\%$ non-abstention coverage on clean held-out validation windows.

### Phase 3: Hypothesis 3 — Distillation Advantage Over Direct Wearable Models

_Goal: Prove EEG distillation delivers real lift over a standalone wearable model and lock the mobile ONNX bundle._

- **`R3.1` — Apples-to-Apples Direct Wearable Baselines:**
  - Train direct-supervised wearable models (classical **NeuroKit2**—`nk.ppg_process` + EDA on DEAP, `nk.ecg_process` R-peak HRV with absent-EDA handling on DENS—plus direct `NormWear-2`/`UME (EDAMAME)` neural networks) on the **exact same DEAP and DENS splits, windows, and parameter cap** used in Phase 2.
- **`R3.2` — Head-to-Head Ablation & Error Breakdown:**
  - Benchmark Distilled Student vs. Direct Baseline separately on **Arousal/Stress**, **Fear/Anxiety**, and **Sadness/Lethargy** across LOSO, LSO, and Bi-Disjoint splits.
- **`R3.3` — Mobile Footprint Lock, ONNX Export & Retraining Ops:**
  - Benchmark and lock Mobile Path A or Path B (§2.2) against mobile RAM ($\le 150\text{ MB}$), latency ($\le 250\text{ ms}$), and battery ($\le 5\%$/hr) budgets.
  - Export `@champion` bundle (`student.onnx` at opset $18$ or $20$, `ood_stats.npz`, calibrated thresholds) with **ONNX Runtime** ($\ge 1.32.0$) numerical parity checks. Codify **Terraform** ($\ge 1.15.0$) and **Prefect** ($\ge 3.6$) retraining pipelines.
- **Phase 3 Exit Gate (Gate 3):**
  - Distilled Student achieves pooled out-of-fold **subject-level bootstrap $95\%$ CI** $> 0$ over the direct wearable baseline on identical wearable inputs, promoting the bundle to `@champion` in MLflow.
  - _Pragmatic Fallback:_ If distillation lift holds for Profile 2 or high-arousal stress but plateaus on wrist-only Sadness/Lethargy, SAMAV still advances to Phase 4 using EMA-assisted valence resolution.

### Phase 4: Hypothesis 4 — Real-World Intervention Efficacy (100% On-Device)

_Goal: Prove SAMAV's on-device interventions measurably improve real-world emotion regulation._

_(Execution Note: Mobile BLE plumbing, native DSP, and Advisor UI from `R4.1` can be built in parallel with Phases 2–3 using stubbed Biomarker JSON payloads.)_

- **`R4.1` — 100% On-Device Mobile Loop & Pre-Pilot Motion Calibration:**
  - Calibrate the 3-axis ACC Motion Gate and native mobile **DSP** golden-vector parity (`NeuroKit2 >= 0.3.0`) using **WESAD** and **PPG-DaLiA**.
  - Integrate `@champion` **ONNX Runtime** bundle, encrypted local `BaselineStore`, $15\text{-minute}$ Day-0 cold-start onboarding, $60\text{ s}$ persistence + $30\text{--}60\text{ min}$ cooldown Advisor, verified Yogic breathwork templates, and 1-tap **EMA** check-ins with a Profile 1 wearable (**Polar Verity Sense**).
- **`R4.2` — Controlled Human Pilot & Physiological Recovery:**
  - Run a $14\text{-day}$ ambulatory pilot with $15\text{--}25$ informed-consent volunteers (supporting one-tap local and cloud data deletion).
  - Use a **within-subject randomized control arm** ($70\%$ active breathwork prompts vs. $30\%$ silent observation on detected stress episodes) to separate real intervention efficacy from natural autonomic decay.
  - Monitor opt-in anonymized **JSON** telemetry offline in **Evidently AI** ($\ge 0.7.23$) for baseline drift and abstention rates.
- **`R4.3` — Capability-Rich Expansion (Evidence-Driven):**
  - Add Profile 2 (EDA) wearable support, online local **EMA** few-shot personalization, and optionally the local quantized `Qwen3.5-0.8B` (**GGUF**) paraphraser guarded by `verify_paraphrase`.
- **Phase 4 Exit Gate (Gate 4 / Pilot Gate):**
  1. $100\%$ native JSON schema compliance (`null` valence on abstention), native DSP parity pass, and mobile budget compliance.
  2. Active breathwork arm outperforms the $30\%$ silent control arm on $2\text{--}5\text{ minute}$ post-event `hrv_rmssd_ms` / `eda_scr_peaks_per_min` recovery and self-reported stress relief, with EMA/notification rates within UX fatigue limits.

---

## 8. Technical Risks and Guardrails

| Risk Area                               | Failure Mode                                                                                        | Active Guardrail in SAMAV                                                                                                          |
| :-------------------------------------- | :-------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------- |
| **Latent Collapse & Drift**             | Naive **MSE** loss averages out emotion; separate Student heads drift across Teacher boundaries.    | Freeze Teacher classification heads; train with per-anchor **BioKD** Reliability-Gated Hybrid Loss (Contrastive + KL + Task).      |
| **Dataset Leakage & Clip Memorization** | Splitting trials across folds inflates DEAP scores; models memorize movie clips instead of emotion. | `assert_no_leakage` CI gate, Track A vs. Track B check in `R1.1`, Bi-Disjoint splits, and DEAP consensus Concordance audit.        |
| **The Identity Trap**                   | Frozen foundation models encode subject identity rather than emotional state.                       | Subject baseline centroid subtraction ($120\text{ s}$ EEG pool / fold-local peripheral) + subject-identity linear probe audit.     |
| **Mobile Backbone Bloat**               | Frozen wearable FMs exceed smartphone memory or battery budgets at runtime.                         | Mandatory Path A vs. Path B benchmark gate in `R3.3` ($\le 150\text{ MB}$ RAM, $\le 250\text{ ms}$ latency, $\le 5\%$/hr battery). |
| **Natural Recovery Confound**           | Stress decays naturally over $2\text{--}5\text{ min}$ even without breathwork.                      | Within-subject $70\% / 30\%$ randomized active-vs-silent control arm in `R4.2`.                                                    |

---

## 9. Glossary of Terms and Acronyms

| Term / Acronym  | Plain-English Definition                                                                                                                               |
| :-------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **ACC**         | **Accelerometer** — a 3-axis motion sensor measuring physical movement and posture.                                                                    |
| **AI**          | **Artificial Intelligence** — software systems that learn patterns and support decisions.                                                              |
| **AMIGOS**      | A public multimodal dataset of EEG and peripheral signals (excluded from v0.4 scope).                                                                  |
| **ARM**         | **Advanced RISC Machine** — energy-efficient processor architecture used by AWS Graviton (`t4g`) instances.                                            |
| **Arousal**     | Physical intensity or energy level of an emotion, from calm/lethargic to alert/stressed.                                                               |
| **AWS**         | **Amazon Web Services** — cloud platform hosting SAMAV's offline storage and training infrastructure.                                                  |
| **BCI**         | **Brain-Computer Interface** — system that measures and interprets brain signals (such as EEG).                                                        |
| **BioKD**       | **Reliability-Aware Distillation** — confidence gating ($w_{\text{gate}}$) that down-weights noisy Teacher windows.                                    |
| **BioX-Bridge** | Lightweight low-rank neural adapter mapping wearable embeddings into the Teacher latent space while cutting trainable parameters by $88\text{--}99\%$. |
| **BLE**         | **Bluetooth Low Energy** — low-power wireless protocol transferring wearable sensor data to a smartphone.                                              |
| **BVP**         | **Blood Volume Pulse** — raw optical pulse waveform recorded by a PPG sensor.                                                                          |
| **CI**          | **Confidence Interval** (in statistics, e.g., $95\%$ bootstrap CI) or **Continuous Integration** (in software automation).                             |
| **CI/CD**       | **Continuous Integration / Continuous Delivery** — automated code testing, validation gates, and packaging.                                            |
| **DAG**         | **Directed Acyclic Graph** — ordered workflow graph used by Prefect to schedule reproducible pipelines.                                                |
| **DE**          | **Differential Entropy** — classical frequency-band EEG feature measuring signal complexity.                                                           |
| **DEAP**        | **Database for Emotion Analysis using Physiological Signals** — primary paired dataset ($32$ subjects, 32-ch EEG, PPG, EDA).                           |
| **DENS**        | **Dataset on Emotion with Naturalistic Stimuli** (OpenNeuro `ds003751` `v1.0.6` / NEMAR `on003751`) — open secondary paired validation dataset ($34$ rated of $40$ subjects, $364$ `60 s` trials across $20$ stimuli, 129-ch EGI EEG CAR $\rightarrow$ 32-ch 10–20 + chest ECG, $80\text{ s}$ resting block, $1\text{--}9$ SAM; no EDA). |
| **DREAMER**     | A public 14-channel EEG and ECG emotion dataset (excluded from v0.4 scope).                                                                            |
| **DSP**         | **Digital Signal Processing** — mathematical filtering and peak detection on raw physiological waves.                                                  |
| **DVC**         | **Data Version Control** — open-source tool tracking datasets, splits, and cached embeddings like Git tracks code.                                     |
| **EC2**         | **Elastic Compute Cloud** — virtual server instances on AWS used for offline MLflow tracking and GPU jobs.                                             |
| **ECG**         | **Electrocardiography** — electrical heart-rhythm sensor providing gold-standard heartbeat timing.                                                     |
| **EDA**         | **Electrodermal Activity** — skin electrical conductivity changes driven by microscopic sweat gland activity.                                          |
| **EDAMAME**     | **EDA Multi-dataset Archive for Model training and Evaluation** — USI Lugano wearable EDA pretraining archive (used in SAMAV as the config/CLI alias `edamame` for the **UME** EDA foundation encoder). |
| **EEG**         | **Electroencephalography** — scalp sensors measuring electrical brainwave activity.                                                                    |
| **EMA**         | **Ecological Momentary Assessment** — brief 1-tap smartphone check-in asking how the user feels in the moment.                                         |
| **EOL**         | **End of Life** — date when a software version stops receiving official security updates.                                                              |
| **FACE**        | An EEG-specific few-shot personalization adapter (not assumed to transfer to wrist sensors without testing).                                           |
| **FM**          | **Foundation Model** — large neural network pre-trained on massive unlabeled biosignal datasets.                                                       |
| **FP16**        | **16-Bit Floating Point** — half-precision number format used to shrink neural networks for mobile devices.                                            |
| **GDPR**        | **General Data Protection Regulation** — European Union privacy and personal data protection law.                                                      |
| **GGUF**        | **GPT-Generated Unified Format** — quantized model file format used by Llama.cpp for local SLM execution.                                              |
| **GPU**         | **Graphics Processing Unit** — specialized processor accelerating deep learning training and FM extraction.                                            |
| **GSR**         | **Galvanic Skin Response** — legacy synonym for Electrodermal Activity (EDA).                                                                          |
| **HIPAA**       | **Health Insurance Portability and Accountability Act** — United States healthcare data privacy law.                                                   |
| **HR**          | **Heart Rate** — number of heartbeats per minute.                                                                                                      |
| **HRV**         | **Heart Rate Variability** — beat-to-beat timing variation between heartbeats; key marker of stress recovery.                                          |
| **IBI**         | **Inter-Beat Interval** — exact time duration in milliseconds between two consecutive heartbeats.                                                      |
| **ID**          | **Identifier** — unique key assigned to a subject, stimulus, trial, or time window.                                                                    |
| **IMU**         | **Inertial Measurement Unit** — wearable motion sensor combining accelerometer and gyroscope readings.                                                 |
| **INT8**        | **8-Bit Integer Quantization** — compact model compression format for fast, low-memory mobile inference.                                               |
| **JSON**        | **JavaScript Object Notation** — lightweight structured text format used for SAMAV's Biomarker contract.                                               |
| **KL**          | **Kullback-Leibler Divergence** — loss metric aligning Student output probabilities to Teacher probabilities.                                          |
| **KMS**         | **Key Management Service** — AWS encryption service protecting stored datasets and pilot telemetry.                                                    |
| **LibEER**      | Open-source benchmark library standardizing EEG emotion preprocessing and split evaluation.                                                            |
| **LOSO**        | **Leave-One-Subject-Out** — subject-disjoint evaluation testing generalization to unseen people.                                                       |
| **LSO**         | **Leave-Stimulus-Out** — evaluation protocol testing generalization to unseen videos or tasks.                                                         |
| **LUNA**        | Montage-invariant EEG Foundation Model pre-trained on $>21,000\text{ hours}$ of brain recordings.                                                      |
| **MAHNOB-HCI**  | **Multimodal Database for Affect Recognition (Human-Computer Interaction)** — legacy paired dataset replaced by open **DENS (`ds003751`)** due to offline/EULA-gated portal access. |
| **MB**          | **Megabyte** — unit of digital memory used to specify smartphone RAM budgets.                                                                          |
| **ML**          | **Machine Learning** — statistical algorithms that learn predictive patterns from data.                                                                |
| **MLD**         | **Multimodal Latent Distillation** — aligning a compact wearable Student latent space ($L_S$) to an offline Multimodal Teacher ($L_T$).                |
| **MLOps**       | **Machine Learning Operations** — automated practices for data versioning, training, validation gates, and monitoring.                                 |
| **MSE**         | **Mean Squared Error** — simple point-by-point distance loss avoided in SAMAV to prevent blurry latent collapse.                                       |
| **NormWear-2**  | Pre-trained wearable Foundation Model for ambulatory PPG, ECG, and motion signals.                                                                     |
| **ONNX**        | **Open Neural Network Exchange** — portable model format executed locally on smartphones via **ONNX Runtime**.                                         |
| **OOD**         | **Out-of-Distribution** — live input signals that fall far outside the training data distribution, triggering abstention.                              |
| **PPG**         | **Photoplethysmography** — optical light sensor in wrist wearables and rings measuring blood volume pulse.                                             |
| **PPG-DaLiA**   | **PPG Dataset for Daily Life Activities** — public wrist PPG + ACC dataset used to calibrate SAMAV's Motion Gate.                                      |
| **R&D**         | **Research and Development** — offline scientific modeling, ablation testing, and validation phases.                                                   |
| **RAM**         | **Random Access Memory** — active working memory available to apps on a smartphone.                                                                    |
| **REVE**        | Montage-invariant EEG Foundation Model pre-trained across $25,000$ subjects.                                                                           |
| **RMS**         | **Root Mean Square** — signal magnitude metric used on 3-axis accelerometer data to detect active movement.                                            |
| **RMSSD**       | **Root Mean Square of Successive Differences** — short-window HRV metric (in ms) reflecting vagal recovery.                                            |
| **rPSD**        | **Relative Power Spectral Density** — classical EEG feature summarizing brainwave power across frequency bands.                                        |
| **S3**          | **Simple Storage Service** — AWS object storage hosting versioned datasets, cached embeddings, and MLflow artifacts.                                   |
| **SAM**         | **Self-Assessment Manikin** — $1\text{--}9$ pictorial self-report rating scale used in DEAP and DENS for Valence and Arousal.                          |
| **SAMAV**       | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system.                                                  |
| **SCR**         | **Skin Conductance Response** — rapid phasic sweat peaks per minute measured via EDA during sympathetic arousal.                                       |
| **SDK**         | **Software Development Kit** — vendor toolkit (such as Polar BLE SDK) enabling raw sensor access from wearables.                                       |
| **SLM**         | **Small Language Model** — compact local language model ($\le 1\text{B}$ parameters) optionally used for paraphrasing in `R4.3`.                       |
| **UI**          | **User Interface** — mobile app screens presented to end users, plus the offline **Streamlit + Plotly SAMAV Workbench** (`samav ui`) for R&D visual auditing. |
| **UME**         | USI Lugano's MIT-licensed 1D `EfficientNetContrastive` Foundation Model for wearable EDA ($D=64$ @ $4\text{ Hz}$, 3-channel `[mixed, phasic, tonic]`), pretrained on **EDAMAME** (`PCC-Lab-USI/UME-eda-foundation-model`). |
| **UTC**         | **Coordinated Universal Time** — global timestamp standard used across all sensor windows and telemetry logs.                                          |
| **UX**          | **User Experience** — design of alerts, onboarding, cooldowns, and 1-tap check-ins for daily usability.                                                |
| **WESAD**       | **Wearable Stress and Affect Detection** — public wrist/chest dataset (no EEG) used for Phase 4 motion and DSP calibration.                            |
| $L_S$           | **Student Latent Representation** — compact emotional feature vector produced by the Wearable Student model.                                           |
| $L_T$           | **Teacher Latent Representation** — reference emotional feature vector produced by the Multimodal Teacher model.                                       |
| $V_K$           | **Validation-Selected Checkpoint** — best epoch chosen by validation score, always reported alongside the fixed final epoch.                           |
