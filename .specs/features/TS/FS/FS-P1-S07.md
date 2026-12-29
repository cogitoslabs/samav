---
title: "SAMAV Feature Spec P1-S07: Hybrid Ephemeral GPU Compute Setup (Colab + AWS Spot)"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S07"
version: "0.2"
status: "Ready for Implementation"
date: 2026-12-21
tags:
  - SAMAV
  - phase-1
  - R1-2
  - feature-spec
  - P1-S07
  - Colab
  - SkyPilot
  - Spot-GPU
  - MLOps
  - Terraform
  - streamlit
aliases:
  - P1-S07 Spec
  - SAMAV P1-S07 Hybrid GPU Setup
---

# Feature Spec P1-S07: Hybrid Ephemeral GPU Compute Setup (Colab + AWS Spot)

> [!abstract] Feature Summary
> This specification defines **P1-S07 (v0.2)**, the first story of **SAMAV Release R1.2**. It establishes a modular, backend-agnostic GPU compute layer (`ComputeBackend`) supporting **Google Colab Pro** (200 Compute Units/month via `google-colab-cli` in **WSL2**, default for Phase 1–3 dev), **AWS** Spot **GPU** (**SkyPilot Managed Jobs** on `g6.xlarge` / `g6e.xlarge`, scale-out and `qa`/`prod`), and **Local** execution (zero-cost CI and dev). It keeps **P1-S02**'s zero-public-port **MLflow** and **KMS**-encrypted **S3** security model 100% intact via local-orchestrated sync, isolates GPU dependencies in an optional `[gpu]` group, and adds **Page 5 (`05_compute_launcher.py`)** to the **SAMAV Workbench**.

| Field | Value |
| :--- | :--- |
| **Story ID** | `P1-S07` |
| **Version** | `0.2` (Added Google Colab Pro backend + Read-Only Google Drive cache) |
| **Phase / Release** | Phase 1 / R1.2 (Frozen Foundation Multimodal Teacher — DEAP) |
| **Dependencies** | `P1-S01` (Repo & Env), `P1-S02` (Multi-Env Terraform S3, DVC & MLflow) |
| **Unblocks** | `P1-S08` (EEG FM Cache), `P1-S09` (PPG FM Cache), `P1-S11` (Teacher Training), `P1-S13` (EDA FM), `P1-S14` (MAHNOB-HCI) |

## 1. Solution Validation & Design Decisions

Before detailing the implementation, five architectural decisions were validated against SAMAV's *"start simple, modular, zero-manual-steps"* principles:

1. **Thin `ComputeBackend` Protocol (`local` | `colab` | `aws_spot`):**
   * *Why:* Hard-coding either Colab or SkyPilot into `P1-S08`–`P1-S14` creates vendor lock-in and duplicates orchestration logic.
   * *Decision:* Mirror `P1-S03`'s `DatasetAdapter` pattern with a minimal `ComputeBackend` protocol (`src/samav/compute/base.py`). Downstream stories emit plain `samav` CLI commands; switching between **Colab Pro** (default dev), **AWS Spot** (scale-out/overflow), and **Local** (CI) is a single `--backend` flag or **Streamlit** dropdown.

2. **Automate Colab Pro via `google-colab-cli` on WSL2 (Zero Browser Clicks):**
   * *Why:* Opening `.ipynb` notebooks manually in a browser violates zero-manual-steps and risks leaving an L4 GPU idling and draining the 200 CU/month budget.
   * *Decision:* Use `google-colab-cli` inside **Windows WSL2** (installed via `uv tool install google-colab-cli`, authenticated once via OAuth2). `ColabBackend` wraps every run in `colab run --gpu L4` with mandatory `try/finally -> colab stop` auto-teardown and tracks remaining CUs via `colab usage`.

3. **Local-Orchestrated Sync + Read-Only Google Drive Cache (Zero AWS Keys on Colab):**
   * *Why:* `P1-S02`'s `dev` **MLflow** server has zero public inbound ports (SSM tunnel only) and **S3** uses IAM roles with zero static keys. Pasting AWS keys into Colab or opening public EC2 ports compromises security.
   * *Decision:* `ColabBackend` keeps all AWS/DVC/MLflow credentials strictly on the local WSL2 machine:
     * **Pre-Flight:** Pulls inputs locally via `dvc pull` if needed; mounts a **read-only Google Drive cache folder** (e.g., `/content/drive/MyDrive/samav_cache/deap/`) so the $\sim 1.3\text{ GB}$ DEAP `.npz` files are staged once instead of re-uploaded on every run.
     * **Remote Execution:** Colab installs exact **Python 3.12 + locked deps** via `uv`, runs the target `samav` command with `--skip-cloud`, and writes outputs plus a structured `run_bundle.json` (metrics, params, Git **SHA**, Hydra config hash).
     * **Post-Flight (`samav compute sync`):** Downloads outputs via `colab download`, pushes artifacts to KMS-encrypted `dev` S3 via `dvc push`, and replays `run_bundle.json` into `dev` **MLflow** over the existing SSM tunnel.

4. **SkyPilot Managed Jobs + Deep Learning AMI + `uv.lock` for `aws_spot`:**
   * *Why:* When jobs exceed Colab limits (e.g., long unattended Optuna sweeps in R1.3, `qa`/`prod` reproducibility, or CU exhaustion), AWS Spot GPUs must be equally safe and zero-touch.
   * *Decision:* Use **SkyPilot Managed Jobs** (`g6.xlarge` L4 primary, `g5.xlarge` A10G fallback, `g6e.xlarge` L40S heavy profile) with automatic Spot recovery, `autostop: {idle_minutes: 10, down: true}`, **AWS Deep Learning AMI + `uv.lock`** (deferring heavy ECR Docker builds), and a Terraform-managed least-privilege **IAM** role (`infra/modules/compute_iam/`).

5. **Hardware-Agnostic Precision & Idempotent Checkpointing Guardrails:**
   * *Why:* Colab L4/A100 and AWS `g6.xlarge` support `bfloat16`, whereas Colab T4 only supports `float16`. Colab runtimes can also disconnect during long runs.
   * *Decision:* Provide a shared `resolve_amp_dtype()` helper in `src/samav/compute/runtime.py` and enforce subject/fold-level idempotent resume across all GPU jobs (`P1-S08+`).

## 2. Objective and Scope

### 2.1 Objective
Give every SAMAV contributor a one-command, cost-safe way to run heavy **PyTorch** GPU workloads (embedding extraction and Teacher training) on either **Google Colab Pro** (free 200 CUs/month) or **AWS Spot GPUs**—with exact Python 3.12 reproducibility, automatic **DVC**/**MLflow** sync, and guaranteed auto-teardown.

### 2.2 In Scope (P1-S07)
* **Optional `[gpu]` Dependency Group:** Add `torch >= 2.15.0`, `pytorch-lightning >= 2.6.6`, and `skypilot[aws]` under `[project.optional-dependencies]` in `pyproject.toml` (plus `google-colab-cli` setup check) so `Dockerfile.base` and CPU CI stay fast and lean.
* **Modular `ComputeBackend` Layer (`src/samav/compute/`):**
  * `base.py`: `ComputeBackend` protocol + `ComputeJobSpec` / `GpuSmokeReport` / `RunBundle` **Pydantic** (`>= 2.14`) schemas.
  * `colab.py`: `ColabBackend` wrapping `google-colab-cli`, read-only Google Drive cache mounting, `uv` Python 3.12 bootstrap, mandatory `colab stop` teardown, and post-flight DVC/MLflow sync.
  * `aws_spot.py`: `AwsSpotBackend` rendering **SkyPilot** Managed Job YAMLs from **Hydra** configs with Spot fallbacks and hard cost caps.
  * `local.py`: `LocalBackend` for zero-cost `--backend local` dev and CI execution.
  * `runtime.py`: Shared `resolve_amp_dtype()` (`bf16` on L4/A100/L40S, `fp16` on T4, `fp32` on CPU) and hardware telemetry helper.
* **Terraform Spot Worker IAM (`infra/modules/compute_iam/`):** Least-privilege IAM role and instance profile for `dev` AWS Spot GPU workers (CI-validated across `dev`, `qa`, `prod`; applied to `dev` only).
* **End-to-End GPU Smoke Test (`src/samav/compute/smoke.py`):** Verifies CUDA availability, AMP precision, $4096 \times 4096$ matmul speed, read-only cache / S3 access, `gpu_smoke_report.json` generation, and `dev` **MLflow** logging.
* **Unified CLI Extension (`samav compute ...`):** Intuitive commands (`check`, `smoke`, `verify`, `submit`, `sync`, `status`, `down`) with `--backend colab|aws_spot|local`.
* **SAMAV Workbench UI — Page 5 (`05_compute_launcher.py`):** Backend selector, Colab CU balance + AWS cost guardrail cards, 1-click smoke test trigger, verification summary, and job status/teardown controls.
* **Offline CI Validation:** Validates Terraform IAM, Pydantic schemas, Colab/SkyPilot job specs, `resolve_amp_dtype()`, and `--backend local` / `--dry-run` flows in **GitHub Actions** with zero cloud credentials or spend.

### 2.3 Out of Scope (Deferred to Later Stories)
* Foundation model weights download and EEG/PPG embedding extraction (`P1-S08`, `P1-S09`).
* Multi-node distributed training (single-GPU L4/L40S/A100 easily handles DEAP and MAHNOB-HCI).
* **Prefect** scheduled orchestration (`Phase 3 / R3.3`).
* Provisioning `qa` or `prod` AWS GPU IAM stacks (CI-validated only until Phases 3–4).

## 3. Modular Architecture and Repository Additions

### 3.1 High-Level Execution Flow

```text
[User CLI: samav compute smoke/submit]  OR  [UI: 05_compute_launcher.py]
                      |
                      v  (Hydra Config: configs/compute/{colab_gpu,spot_gpu,heavy_gpu}.yaml)
        src/samav/compute/router.py  (Selects ComputeBackend)
                      |
      +---------------+------------------+--------------------+
      | (--backend local)                | (--backend colab)  | (--backend aws_spot)
      v                                  v                    v
LocalBackend                     ColabBackend (WSL2)   AwsSpotBackend (SkyPilot)
(Zero Cost / CI)                 ├── Mount GDrive RO   ├── IAM Instance Profile
                                 ├── uv py3.12 + lock  ├── uv sync --extra gpu
                                 ├── Run target cmd    ├── Run target cmd
                                 ├── Auto colab stop   ├── Push S3/DVC + MLflow
                                 └── Download + local  └── Auto-Terminate (0 idle)
                                     DVC/MLflow sync
                      |
                      v
        data/compute/gpu_smoke_report.json  (Pydantic v2 Validated)
                      |
         +------------+------------+
         v                         v
  CLI: samav compute verify   UI: 05_compute_launcher.py
```

### 3.2 New Files Added to `samav/`

```text
samav/
├── configs/
│   └── compute/
│       ├── colab_gpu.yaml                 # Default dev profile: Colab Pro L4 (T4/A100 options) + GDrive RO cache
│       ├── spot_gpu.yaml                  # AWS Spot profile: g6.xlarge (L4) -> g5.xlarge (A10G) fallback
│       └── heavy_gpu.yaml                 # AWS Spot heavy profile: g6e.xlarge (L40S, 48 GB VRAM)
├── infra/
│   └── modules/
│       └── compute_iam/                   # Least-privilege IAM role for AWS Spot workers
│           ├── main.tf
│           ├── variables.tf
│           └── outputs.tf
├── src/
│   └── samav/
│       ├── cli/
│       │   └── main.py                    # Extended with `samav compute ...`
│       ├── compute/
│       │   ├── __init__.py
│       │   ├── base.py                    # ComputeBackend protocol + Pydantic schemas
│       │   ├── runtime.py                 # resolve_amp_dtype() + CUDA/GPU telemetry helper
│       │   ├── local.py                   # LocalBackend (CPU/local GPU + CI)
│       │   ├── colab.py                   # ColabBackend (google-colab-cli + GDrive RO + local sync)
│       │   ├── aws_spot.py                # AwsSpotBackend (SkyPilot Managed Jobs)
│       │   ├── router.py                  # Factory resolving backend from Hydra/CLI
│       │   └── smoke.py                   # End-to-end GPU + storage + MLflow smoke payload
│       └── ui/
│           └── pages/
│               └── 05_compute_launcher.py # Page 5: Hybrid Compute Launcher & Verifier
└── tests/
    ├── test_compute_backends.py           # Validates Colab/SkyPilot specs, guardrails, resolve_amp_dtype()
    └── test_compute_smoke_local.py        # Runs `samav compute smoke --backend local` & verify
```

## 4. Functional Requirements

### FR-1: Hydra Compute Profiles & Guardrails (`configs/compute/`)
Define extendable compute profiles validated strictly by **Pydantic** (`>= 2.14`) (`ComputeJobSpec`):
* **`colab_gpu.yaml` (Default Dev GPU):**
  * `backend: colab`, `gpu_type: L4` (supports `T4`, `L4`, `A100`).
  * `gdrive_cache_dir: "/content/drive/MyDrive/samav_cache"` (mounted **read-only** for canonical `.npz` inputs).
  * `auto_stop_on_exit: true` (mandatory; Pydantic rejects `false`).
  * `max_runtime_minutes: 120` (CU budget guardrail).
* **`spot_gpu.yaml` (AWS Spot Scale-Out):**
  * `backend: aws_spot`, `cloud: aws`, `accelerators: "L4:1"` (`g6.xlarge`), `use_spot: true`.
  * `any_of` fallback: `g6.xlarge` $\rightarrow$ `g5.xlarge` (A10G).
  * `max_hourly_cost_usd: 0.60`, `autostop_idle_minutes: 10`, `down: true` (mandatory).
* **`heavy_gpu.yaml` (AWS Spot Heavy):**
  * Targets `g6e.xlarge` (L40S, 48 GB VRAM) with `max_hourly_cost_usd: 1.50`.

### FR-2: `ComputeBackend` Protocol & `ColabBackend` Local-Orchestrated Sync
Keep all modeling stories (`P1-S08+`) 100% decoupled from cloud/Colab internals:
* Every backend implements `check()`, `submit(spec, dry_run=False)`, `status()`, `down(all_jobs=False)`, and `sync(run_bundle_path)`.
* **`ColabBackend` Lifecycle (WSL2):**
  1. Verifies `google-colab-cli` auth and checks remaining CUs via `colab usage`.
  2. Executes remote bootstrap script via `colab run --gpu <gpu_type>`: mounts Google Drive read-only (if enabled), installs `uv` + **Python 3.12** + `uv sync --frozen --extra gpu`, runs the target `samav` command with `--skip-cloud`, and writes outputs + `run_bundle.json`.
  3. Always executes `colab stop` in a `finally` block so exceptions never burn idle Compute Units.
  4. Downloads outputs + `run_bundle.json` locally and triggers post-flight sync (`dvc push` to `dev` S3 + `mlflow_client.py` replay to `dev` MLflow). If the `dev` MLflow EC2 host is stopped, `run_bundle.json` is queued locally for later `samav compute sync`.

### FR-3: End-to-End GPU Smoke Test (`src/samav/compute/smoke.py`)
A fast ($< 60\text{ s}$) payload verifying the entire compute stack before running foundation models:
1. Detects device (`cuda` vs. `cpu`), GPU model, VRAM (GB), **PyTorch** / **CUDA** versions, and `resolve_amp_dtype()` (`bfloat16` / `float16` / `float32`).
2. Runs a deterministic $4096 \times 4096$ matrix multiplication benchmark and records latency (ms).
3. Verifies read access to the configured data source (Google Drive read-only cache on `colab`, `dev` S3/DVC on `aws_spot`, or skipped cleanly with `--skip-cloud`).
4. Writes `gpu_smoke_report.json` and `run_bundle.json` (Pydantic v2 validated) and logs the `gpu_smoke_test` run (backend, GPU model, latency, Git **SHA**) to `dev` **MLflow** (directly on `aws_spot` or via local post-flight sync on `colab`).

### FR-4: Unified Intuitive CLI (`samav compute ...`)
Extend `src/samav/cli/main.py` with six simple, self-documenting commands:
1. **`uv run samav compute check [--backend colab|aws_spot|all]`**
   * Checks WSL2 `google-colab-cli` OAuth status + remaining monthly Compute Units (`colab usage`), AWS credentials, SkyPilot install, `dev` IAM profile, and current AWS Spot pricing.
2. **`uv run samav compute smoke [--backend colab|aws_spot|local] [--gpu L4] [--dry-run] [--skip-cloud]`**
   * Runs the end-to-end GPU smoke test on the chosen backend (defaults to `colab` with `L4`).
3. **`uv run samav compute verify [--allow-cpu]`**
   * Read-only verification command. Validates `data/compute/gpu_smoke_report.json` against Pydantic, checks `status == "pass"` (and `cuda_available == True` unless `--allow-cpu`), prints a **Rich** summary table, and exits with code `0` or `1`.
4. **`uv run samav compute submit --name <job> --cmd "<command>" [--backend colab|aws_spot|local] [--profile colab_gpu]`**
   * Generic one-command launcher reused by `P1-S08`, `P1-S09`, and `P1-S11`.
5. **`uv run samav compute sync [--bundle <path>]`**
   * Replays any locally queued `run_bundle.json` into `dev` **MLflow** and runs `dvc push` (handy when `dev` MLflow EC2 was stopped during a Colab run).
6. **`uv run samav compute status` / `uv run samav compute down [--all]`**
   * Displays active/recent Colab runtimes and SkyPilot jobs, and provides a 1-command emergency teardown across both backends.

### FR-5: SAMAV Workbench UI — Page 5 (`05_compute_launcher.py`)
Drop `src/samav/ui/pages/05_compute_launcher.py` into the **Streamlit** Workbench (zero business logic in UI code):
1. **Backend & Guardrail KPI Cards:** Shows selected backend (`Colab Pro` / `AWS Spot` / `Local`), remaining Colab Compute Units, active auto-teardown status (`ON`), AWS hourly cap, and last smoke-test verdict (Green/Red).
2. **1-Click Smoke Test & Dry-Run (Sidebar):** Choose backend (`colab` / `aws_spot` / `local`), GPU type (`L4` / `T4` / `A100` / `L40S`), toggle `Dry-Run`, and click **Run GPU Smoke Test**.
3. **Smoke Verification Summary:** Displays backend, GPU model, VRAM, AMP dtype (`bfloat16`/`float16`), matmul latency (ms), Google Drive / S3 read check, and clickable `dev` **MLflow** run ID.
4. **Job Status & Sync Controls:** Lists active Colab/SkyPilot jobs with **Refresh**, **Sync Queued Bundles to MLflow/DVC**, and emergency **Terminate All Runtimes** buttons.

## 5. Foundational MLOps and CI/CD Hooks

* **Terraform CI (`infra/`):** Existing `terraform fmt -check` and `terraform validate` in `.github/workflows/ci.yml` automatically validate `infra/modules/compute_iam/` across `dev`, `qa`, and `prod`.
* **GitHub Actions CI (`.github/workflows/ci.yml`):** Adds two fast, zero-cost PR checks (no Colab OAuth, AWS credentials, or GPU required):
  1. `test_compute_backends.py`: Validates `colab_gpu.yaml`, `spot_gpu.yaml`, and `heavy_gpu.yaml`; asserts Pydantic rejects configs missing auto-teardown or exceeding cost caps; verifies `resolve_amp_dtype()` mapping and `--dry-run` rendering for both `colab` and `aws_spot`.
  2. `test_compute_smoke_local.py`: Runs `samav compute smoke --backend local --skip-cloud` followed by `samav compute verify --allow-cpu` and asserts exit code `0`.

## 6. Technology Stack (Scoped to P1-S07)

| Tool / Library | Target Version | Dependency Group | Role in P1-S07 |
| :--- | :--- | :--- | :--- |
| **`google-colab-cli`** | Latest stable (Apache 2.0) | WSL2 CLI tool (`uv tool`) | Automated Colab Pro GPU execution, file transfer, CU usage check, and auto-teardown. |
| **SkyPilot (`skypilot[aws]`)** | Latest stable | `gpu` (optional) | Ephemeral AWS Spot GPU orchestration, auto-recovery, and auto-teardown. |
| **PyTorch** | `>= 2.15.0` | `gpu` (optional) | CUDA runtime, AMP dtype detection, and GPU smoke-test benchmark. |
| **PyTorch Lightning** | `>= 2.6.6` | `gpu` (optional) | Installed and verified in `[gpu]` env ready for `P1-S11`. |
| **Terraform** | `>= 1.16.0` (`aws ~> 6.0`) | Infra | Provisions least-privilege `dev` AWS Spot Worker IAM role. |
| **Hydra & Pydantic** | `>= 1.3.8` / `>= 2.14` | Core | Locks compute profiles, guardrails, and validates `gpu_smoke_report.json` & `run_bundle.json`. |
| **Typer & Rich** | Latest stable | Core | Extends `samav` CLI with `compute check/smoke/verify/submit/sync/status/down`. |
| **MLflow & DVC** | `>= 3.18.0` / `>= 3.67.1` | `mlops` | Logs GPU smoke-test telemetry and versions artifacts in `dev` S3. |
| **Streamlit & Plotly** | `>= 1.40` / `>= 5.24` | `ui` (optional) | Renders `05_compute_launcher.py` backend selector, CU/cost cards, and smoke results. |

## 7. Verification and Acceptance Criteria (Definition of Done)

P1-S07 is complete when **all** eight criteria below pass:

* [ ] **Offline Dry-Run & Local Smoke Pass:** `uv run samav compute smoke --backend colab --dry-run`, `uv run samav compute smoke --backend aws_spot --dry-run`, and `uv run samav compute smoke --backend local --skip-cloud` complete cleanly, and `uv run samav compute verify --allow-cpu` exits with code `0`.
* [ ] **Live Colab Pro GPU Smoke Verified (WSL2):** `uv run samav compute smoke --backend colab --gpu L4` provisions an L4 runtime, confirms `cuda_available == True` and `bfloat16`, verifies read-only Google Drive cache access, writes `gpu_smoke_report.json`, auto-stops the runtime (`0` active runtimes), and syncs the run to `dev` **MLflow**.
* [ ] **Zero AWS Credentials on Colab Verified:** Confirmed that no AWS keys, `.env` files, or IAM secrets are uploaded to Colab or Google Drive; all DVC/MLflow writes execute locally via `ColabBackend` post-flight sync.
* [ ] **Terraform IAM Validated & Applied (`dev`):** `infra/modules/compute_iam/` passes `terraform validate` for `dev`, `qa`, and `prod`, and is applied cleanly to `dev`.
* [ ] **AWS Spot Backend Verified:** `uv run samav compute smoke --backend aws_spot` (or dry-run + IAM verification when deferring AWS spend) renders a valid SkyPilot Managed Job with `use_spot: true`, `autostop: 10 min / down: true`, and `0` idle nodes after exit.
* [ ] **Generic Job Submission Works:** `uv run samav compute submit --name echo-test --cmd "echo samav-ok" --backend colab --dry-run` (and `--backend aws_spot --dry-run`) succeed cleanly, ready for `P1-S08` and `P1-S09`.
* [ ] **Workbench UI Verified:** `uv run samav ui` opens `05_compute_launcher.py`, displays backend selector, Colab CU balance, green smoke-test cards, GPU/CUDA telemetry, and job status.
* [ ] **CI Green:** GitHub Actions passes `test_compute_backends.py` and `test_compute_smoke_local.py` with zero cloud credentials or GPU spend.

## 8. Technical Risks and Guardrails

| Risk | Impact | Guardrail in P1-S07 |
| :--- | :--- | :--- |
| **Idle GPU Draining Colab CUs or AWS Budget** | Exhausts 200 CUs/month or causes unexpected AWS bill. | Enforce `auto_stop_on_exit: true` (`try/finally -> colab stop`) on Colab and `autostop: 10 min / down: true` on SkyPilot in Pydantic schemas. |
| **Colab Runtime Disconnection Mid-Job** | Loses progress on long embedding extraction runs. | Downstream jobs (`P1-S08+`) checkpoint per subject/fold idempotently; heavy unattended sweeps can flip to `--backend aws_spot`. |
| **Colab Python / Package Drift** | Colab's base OS Python diverges from SAMAV's Python 3.12 lockfile. | `ColabBackend` bootstraps `uv` on the remote VM to fetch exact **Python 3.12** and sync `uv.lock`. |
| **Leaked AWS Keys on External VMs** | Security exposure if keys are placed in Colab Secrets or Drive. | Local-orchestrated sync keeps all AWS/DVC/MLflow credentials strictly on WSL2; AWS Spot uses Terraform **IAM** instance profiles. |
| **T4 vs. L4 Precision Mismatch** | `bfloat16` crashes on older T4 GPUs. | Standardize on `resolve_amp_dtype()` (`bf16` on L4/A100/L40S, `fp16` on T4). |

## 9. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition |
| :--- | :--- |
| **AMI** | **Amazon Machine Image** — pre-configured virtual machine template (e.g., AWS Deep Learning Base with Nvidia drivers). |
| **AMP** | **Automatic Mixed Precision** — training/inference using lower-precision floats (`bfloat16` or `float16`) for speed and lower VRAM. |
| **AWS** | **Amazon Web Services** — cloud platform hosting SAMAV's encrypted S3 storage, MLflow server, and scale-out Spot GPUs. |
| **CI / CI/CD** | **Continuous Integration / Continuous Delivery** — automated linting, validation, and testing on every pull request. |
| **CLI** | **Command-Line Interface** — terminal commands (`samav compute ...`) used to launch, sync, and verify GPU jobs. |
| **CU** | **Compute Unit** — Google Colab's monthly GPU usage allowance (e.g., 200 CUs/month on Gemini Pro plan). |
| **CUDA** | **Compute Unified Device Architecture** — Nvidia's parallel computing platform used by PyTorch on GPUs. |
| **DEAP** | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset. |
| **DVC** | **Data Version Control** — tool that versions datasets and cached embeddings in S3 outside Git. |
| **ECR** | **Elastic Container Registry** — AWS managed Docker image registry (deferred in P1-S07 in favor of `uv.lock`). |
| **EDA / EEG / PPG** | **Electrodermal Activity / Electroencephalography / Photoplethysmography** — SAMAV's three core physiological signal modalities. |
| **FM** | **Foundation Model** — large pre-trained neural network (e.g., LUNA, REVE, NormWear-2) run on GPUs in `P1-S08`–`P1-S09`. |
| **FR** | **Functional Requirement** — specific capability or behavior a feature story must deliver. |
| **GPU** | **Graphics Processing Unit** — specialized hardware accelerator (e.g., Nvidia L4, T4, A100, L40S) for deep learning workloads. |
| **IAM** | **Identity and Access Management** — AWS service controlling least-privilege permissions for Spot GPU workers. |
| **JSON** | **JavaScript Object Notation** — structured text format used for `gpu_smoke_report.json` and `run_bundle.json`. |
| **KMS** | **Key Management Service** — AWS encryption service protecting S3 buckets at rest. |
| **MLOps** | **Machine Learning Operations** — automated practices for reproducible compute, data lineage, and experiment tracking. |
| **OAuth2** | **Open Authorization 2.0** — secure token-based login flow used once by `google-colab-cli`. |
| **PR** | **Pull Request** — proposed code change verified by GitHub Actions CI before merging. |
| **RO** | **Read-Only** — access mode used for the Google Drive dataset cache so remote jobs cannot mutate canonical inputs. |
| **S3** | **Simple Storage Service** — AWS object storage hosting raw datasets, DVC caches, and MLflow artifacts. |
| **SAMAV** | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system. |
| **SHA** | **Secure Hash Algorithm** — Git commit fingerprint logged with every MLflow smoke-test run. |
| **SSM** | **AWS Systems Manager** — secure, port-free remote access mechanism for private AWS hosts. |
| **UI** | **User Interface** — browser-based SAMAV Workbench built with Streamlit and Plotly. |
| **VRAM** | **Video Random Access Memory** — dedicated high-speed memory on a GPU (e.g., 24 GB on L4, 48 GB on L40S). |
| **WSL2** | **Windows Subsystem for Linux 2** — Linux environment on Windows used to run `uv` and `google-colab-cli` natively. |
| **YAML** | **YAML Ain't Markup Language** — human-readable configuration format used by Hydra and SkyPilot. |