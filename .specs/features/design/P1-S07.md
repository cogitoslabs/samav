---
title: "SAMAV Design Spec P1-S07: Hybrid Ephemeral GPU Compute Setup (Colab + AWS Spot)"
project: "SAMAV (Emotion Regulation Support Agent)"
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.2"
story_id: "P1-S07"
version: "1.1"
status: "Design Updated"
date: 2026-12-21
---

# Design Specification — P1-S07: Hybrid Ephemeral GPU Compute Setup (Colab + AWS Spot)

## 1. Overview & Design Goals

This document defines the detailed implementation design for **`P1-S07`** (*Hybrid Ephemeral GPU Compute Setup — Colab + AWS Spot*), the opening story of **Release `R1.2`** (*Frozen Foundation Multimodal Teacher — DEAP*). It builds directly on `P1-S01` (Hydra + strict Pydantic v2 config, provenance, CI gates, slim base container), `P1-S02` (multi-env Terraform S3/KMS, zero-ingress EC2 + SSM control plane, protocol-isolated MLflow client, DVC S3 remote), and `P1-S03`–`P1-S06` (canonical DEAP data, unified `samav` Typer/Rich CLI, cross-platform `pipeline_lock`, and SAMAV Workbench Pages 1–4).

`P1-S07` delivers:
1. **Optional `[gpu]` Dependency Extra (`pyproject.toml`):** Isolates `torch>=2.15.0,<3.0`, `pytorch-lightning>=2.6.6,<3.0`, and `skypilot[aws]>=0.15.0,<1.0; sys_platform != 'win32'` under `[project.optional-dependencies]` so CPU CI (`quality-and-tests`) and `docker/Dockerfile.base` stay fast and lean while remote GPU VMs install exact locked dependencies via `uv sync --frozen --extra gpu`.
2. **Backend-Agnostic `ComputeBackend` Layer (`src/samav/compute/`):**
   - `base.py`: `ComputeBackend` protocol and strict Pydantic v2 data contracts (`ComputeJobSpec`, `HardwareTelemetry`, `GpuSmokeReport`, `GpuSmokeVerificationResult`, `RunBundle`, `BackendCheckReport`, `ComputeCheckSummary`, `RuntimeJobRecord`, `ComputeStatusSummary`, `TeardownResult`, `SyncResult`).
   - `runtime.py`: Hardware-agnostic `resolve_amp_dtype()` (`"bfloat16"` on SM $\ge 8.0$ such as L4/A10G/A100/L40S, `"float16"` on SM $< 8.0$ such as T4, `"float32"` on CPU) and CUDA/CPU telemetry probe with zero top-level `torch` import requirement.
   - `local.py`: `LocalBackend` executing deterministic local CPU/GPU workloads for zero-cost development and GitHub Actions CI.
   - `colab.py`: `ColabBackend` automating **Google Colab Pro** via `google-colab-cli` (Linux/macOS directly, or via `wsl -- colab ...` on Windows), mounting Google Drive with convention-enforced read-only access + `chmod -R a-w` `/tmp/samav_cache_ro` input staging, uploading an allowlist-only secret-free code bundle, bootstrapping Python `3.12` + `uv.lock`, enforcing `try ... finally -> colab stop -s <session_id>` with post-teardown report finalization, and running local post-flight DVC/MLflow sync.
   - `aws_spot.py`: `AwsSpotBackend` rendering and launching **SkyPilot** Spot GPU jobs (`managed_job` default with controller autostop accounting, plus `ephemeral_cluster` `sky launch --down` fallback; `g6.xlarge` $\rightarrow$ `g5.xlarge` Spot fallback for `spot_gpu`, `g6e.xlarge` for `heavy_gpu`) using the same secret-free allowlist source archive (forbidding SkyPilot `workdir`), `autostop: {idle_minutes: 10, down: true}`, pre-flight Spot hourly cost cap + `iam:PassRole` verification, and least-privilege IAM worker role binding (`aws.remote_identity`) so static AWS credentials are never uploaded to worker VMs.
   - `smoke.py`, `sync.py`, & `router.py`: End-to-end $< 60\text{ s}$ GPU + storage + MLflow smoke payload, idempotent `RunBundle` local replay/queue sync, and Hydra/CLI profile router.
3. **Least-Privilege Spot Worker IAM (`infra/modules/compute_iam/`):** Terraform module wired into `infra/envs/{dev,qa,prod}` (CI-validated across all three environments; applied to `dev` via existing `scripts/control_plane.py apply --env dev` with zero manual lookups).
4. **Unified CLI (`samav compute ...`) & SAMAV Workbench Page 5 (`05_compute_launcher.py`):** Adds `check`, `smoke`, `verify`, `submit`, `sync`, `status`, and `down` subcommands plus interactive Workbench Page 5 for 1-click smoke testing, dry-run spec inspection, CU/cost guardrail monitoring, queued bundle syncing, and emergency teardown.

### 1.1 Architectural Decision Table

| ID | Area | Decision | Rationale & Cross-Story Impact |
| :--- | :--- | :--- | :--- |
| **DEC-01** | `[project.optional-dependencies]` `[gpu]` Extra & Platform Marker | Add `gpu = ["torch>=2.15.0,<3.0", "pytorch-lightning>=2.6.6,<3.0", "skypilot[aws]>=0.15.0,<1.0; sys_platform != 'win32'"]` under `[project.optional-dependencies]` in `pyproject.toml`, and add `torch`, `pytorch_lightning`, `lightning`, `sky`, `yaml` to `[[tool.mypy.overrides]]` (plus `pyyaml>=6.0,<7.0` in `dependencies` and `iam` in `types-boto3[ec2,iam,s3,ssm]`). Keep CPU CI (`uv sync --frozen --group ui --group biosignal`) and `Dockerfile.base` free of `--extra gpu`, and gate lock integrity in CI with `uv lock --check`. | Matches `current-feature.md` §2.2 & FR-2 (`uv sync --frozen --extra gpu`). SkyPilot `0.15.0` requires Linux/macOS (WSL2 on Windows); the `sys_platform != 'win32'` marker avoids native-Windows install failures. Build-time spike measures universal `uv.lock` size and CPU CI sync latency for `torch`/`nvidia-*`/`triton` metadata (configuring `[tool.uv.sources]`/PyTorch index if needed). |
| **DEC-02** | `SamavConfig.compute` Single-Source Operational Bounds & MLflow `MAX_RUN_PARAMS` (`256`) | Add `compute: ComputeConfig \| None = None` (`28` fields including all operational timeouts, byte/tar/queue caps, and executable allowlist; tuple fields serialize as 1 JSON param each) to `SamavConfig`, add `configs/compute/{colab_gpu,spot_gpu,heavy_gpu}.yaml`, add `- compute: colab_gpu` to `configs/config.yaml`, and raise `MAX_RUN_PARAMS` in `src/samav/tracking/mlflow_client.py` from `128` to `256`. | Eliminates hardcoded Python defaults per `.specs/coding-standards.md`. Existing `SamavConfig` flattens to `115` params (`P1-S01`–`P1-S06`); adding `28` `ComputeConfig` fields yields `143` params, leaving `113` params of headroom (with `RunBundle.params` capped at `64` -> `<= 207 <= 256` and room for `P1-S08`–`P1-S17`). `_mlflow_adapter.py` already chunks `log_batch` by `100`. Keeps offline config fixtures backward-compatible (`compute=None`). |
| **DEC-03** | Explicit Colab Session Lifecycle, Convention-Enforced GDrive Access + `chmod a-w` Staging, & Post-Teardown Report Finalization | Implement `ColabBackend.submit` via explicit session commands (`colab new -s <sid> --gpu <gpu>` $\rightarrow$ `colab drivemount` $\rightarrow$ `colab upload` $\rightarrow$ `colab exec` $\rightarrow$ `colab download`) wrapped in `try ... finally: colab stop -s <sid>` + `colab sessions` verification, then atomically finalize local `gpu_smoke_report.json` (`auto_teardown_verified`). Because Colab FUSE mounts `/content/drive` read-write, enforce input immutability via convention (bootstrap never opens `/content/drive` with write flags) PLUS staging/copying cached inputs into `/tmp/samav_cache_ro` with `chmod -R a-w`. Defer populating `samav_cache/deap/` to `P1-S08`. | One-shot `colab run` terminates the VM before `colab download` can fetch outputs, and `google-colab-cli` is POSIX-only (invoked directly or via `wsl -- colab ...`). Explicit sessions + post-`finally` local report rewrite ensure `auto_teardown_verified` reflects actual observed teardown rather than an optimistic pre-stop guess, while `/tmp/samav_cache_ro` (`a-w`) gives an OS-enforceable write-rejection check without overstating Colab FUSE guarantees. |
| **DEC-04** | Unified S3/Local `RunBundle` Sync & `SAMAV_SKIP_CLOUD=1` Remote Contract | Remote jobs on both `ColabBackend` and `AwsSpotBackend` run with `SAMAV_SKIP_CLOUD=1` exported in the worker environment (never blindly appending `--skip-cloud` to arbitrary `samav` subcommands), emit a bounded `run_bundle.json`, pull outputs locally (via `colab download` or SSE-KMS S3 `compute-runs/<bundle_id>/` via `ObjectStoragePort`), and replay metrics/params/artifacts into `dev` MLflow locally via `sync_run_bundle()` (queuing as `sync_state="pending"` if `dev` MLflow EC2/SSM is offline). | Preserves `P1-S02`'s zero-ingress `samav-dev-control-plane-sg` (`127.0.0.1:5000` over SSM only) and prevents Typer exit-code `2` crashes on subcommands lacking `--skip-cloud`. `mlflow_client.mlflow_run()` also checks `SAMAV_SKIP_CLOUD=1` as a hard guard so `P1-S08+` commands cannot accidentally attempt remote MLflow connections from worker VMs. |
| **DEC-05** | SkyPilot Identity Split, Controller Autostop/Cost Accounting, `PassRole` Verification, & Ephemeral Cluster Fallback | Support `skypilot_mode: "managed_job"` (default in `spot_gpu`/`heavy_gpu`, emitting `SKYPILOT_CONFIG` with `"sky-jobs-controller-*: SERVICE_ACCOUNT"`, `"*: samav-<env>-spot-worker"`, and `jobs.controller.autostop: {idle_minutes: <N>, down: true}`) alongside `skypilot_mode: "ephemeral_cluster"` (`sky launch --retry-until-up --idle-minutes-to-autostop <N> --down` with flat `remote_identity: samav-<env>-spot-worker` and zero controller VM). Export an optional customer-managed `iam:PassRole` policy from `infra/modules/compute_iam/` and verify `PassRole` feasibility in `AwsSpotBackend.check()`. | SkyPilot's default `LOCAL_CREDENTIALS` uploads `~/.aws/credentials`, whereas Managed Jobs spin up a persistent CPU `sky-jobs-controller-*` VM whose role must hold `iam:PassRole` for `samav-<env>-spot-worker`. Explicit controller `autostop`, `down --all` controller cleanup (`sky jobs cancel` + `sky down`), `iam:SimulatePrincipalPolicy` pre-flight checks, and the zero-controller `ephemeral_cluster` fallback eliminate hidden controller spend and IAM surprises. |
| **DEC-06** | Least-Privilege Spot Worker IAM (No `s3:DeleteObject`, Raw Read-Only) | Grant `samav-${var.env}-spot-worker` RW (`GetObject`, `PutObject`, `AbortMultipartUpload`, `ListBucket` — **no `DeleteObject`**) on `mlops_bucket_arn`, read-only (`GetObject`, `ListBucket`) on `shared_raw_bucket_arn`, `kms:Decrypt/Encrypt/GenerateDataKey*/DescribeKey` on `kms_key_arn`, `kms:Decrypt/DescribeKey` on `bootstrap_kms_key_arn`, and `AmazonSSMManagedInstanceCore`. | Prevents runaway or buggy worker jobs from deleting historical DVC cache shards or MLflow artifacts in `samav-mlops-<env>` while allowing high-speed `dvc pull` (via `--group mlops` on the worker) and SSE-KMS artifact staging. |
| **DEC-07** | Shared Allowlist-Only Code Tarball & Secret Guard Across Both Remote Backends | Reuse `build_clean_source_archive()` + `_assert_archive_secret_free()` (in `src/samav/compute/runtime.py`) for **both** `ColabBackend` and `AwsSpotBackend`. Pack ONLY allowlisted paths (`pyproject.toml`, `uv.lock`, `.python-version`, `README.md`, `dvc.yaml`, `.dvc/config`, `configs/**/*.yaml`, `src/samav/**`, `scripts/*.py`), reject `.env*`, `.aws*`, `*.pem`, `*.key`, `*tfstate*`, `.dvc/config.local`, `.git/*`, and `infra/*`, and **forbid SkyPilot `workdir:`** (mounting only `/tmp/samav_src.tar.gz` in `file_mounts`). | Closes the `workdir: .` secret-exposure gap on `aws_spot` (where `.gitignore`/`.skyignore` alone could leak `.dvc/config.local`, `.env*`, or `infra/`) while guaranteeing Acceptance Criterion #3 on `colab`. Including `.dvc/config` (non-secret remote name/URL, never `.dvc/config.local`) enables IAM-authenticated `dvc pull` on `aws_spot` workers. |
| **DEC-08** | Torch-Optional CPU Fallback in `runtime.py` & `smoke.py` | Load `torch` lazily via `importlib.import_module("torch")`. When `torch` is installed, run CUDA/CPU `torch.matmul` (with `torch.autocast` and `torch.cuda.synchronize()`). When `torch` is absent (lean CPU CI without `--extra gpu`), fall back cleanly on `--backend local` to deterministic `numpy.matmul` (`float32`, timed via `time.perf_counter_ns()`) with `cuda_available=False`, `amp_dtype="float32"`, `torch_version=None`. | Keeps PR CI (`quality-and-tests`) and `Dockerfile.base` fast without downloading a $\sim 2.5\text{ GB}$ CUDA PyTorch wheel, while exercising the full `smoke` $\rightarrow$ `gpu_smoke_report.json` $\rightarrow$ `run_bundle.json` $\rightarrow$ `verify --allow-cpu` pipeline (`-o compute.matmul_size=512` in CI for sub-second execution). On `colab` or `aws_spot` (or `verify` without `--allow-cpu`), missing `torch` or `cuda_available=False` fails hard with exit code `1`. |
| **DEC-09** | Reconciled Token-Aware Command Guard (Accidental Shell-Chaining Prevention) | Parse `samav compute submit --cmd` with quote-aware POSIX `shlex` (`punctuation_chars=";&|<>()"`): reject control chars, unquoted command substitution (`` ` ``, `$(`), and standalone shell operator tokens (`;`, `|`, `||`, `&`, `&&`, `<`, `<<`, `>`, `>>`, `(`, `)`) while **allowing quoted punctuation** (e.g., `-o "threshold=>0.5"`). Enforce `ComputeConfig.allowed_executables` on both `argv[0]` and `uv run ...` inner executables, forbid `python -c` inline code, and execute `argv` with `shell=False`. | Reconciles command rules into a single table-driven check. Threat model: callers already hold local repo execution rights; this guard prevents accidental shell chaining/redirection and `uv run <unlisted_bin>` bypasses rather than claiming to sandbox arbitrary repo Python code. |
| **DEC-10** | Cloud Boundary Extensions (`SpotPricingPort` & `ObjectStoragePort.download_object`) | Add `S3ObjectDownloadRequest` + `ObjectStoragePort.download_object`, `SpotPriceQuote`, `SpotIamCheckResult`, and `SpotPricingPort` (`get_latest_spot_prices`, `verify_spot_iam_readiness`) to `src/samav/cloud/ports.py` and implement in `src/samav/cloud/aws_adapter.py`. | Preserves `tests/test_boundaries.py`'s strict rule that `boto3`/`botocore` are imported ONLY in `aws_adapter.py`, covering S3 bundle downloads, pre-flight Spot cost checks, and `iam:SimulatePrincipalPolicy` `PassRole` verification. |
| **DEC-11** | Custom Exception `ComputeError(SamavError)` & `.gitignore` Hygiene | Add `ComputeError(SamavError)` to `src/samav/errors.py`, persist live compute artifacts under `data/compute/` (while `--dry-run` uses an auto-cleaned `TemporaryDirectory` and never touches `data/compute/`), and add `data/compute/` to `.gitignore` and `tests/test_repo_hygiene.py`. | Keeps `errors.py` a pure leaf module, prevents `--dry-run` side effects in CI/working trees, and ensures local smoke reports and queued run bundles are never committed to Git. |

---

## 2. External Contracts, Provenance & Build-Time Spikes

Checked on **`2026-12-21`** against PyPI JSON metadata, upstream CLI reference docs, live Terraform modules, and the local `.venv` (`Python 3.12`, `uv >= 0.11.25`, `pydantic 2.14.4`, `hydra-core 1.3.8`, `mlflow 3.18.1`, `typer 0.29.3`, `rich 15.0.0`, `streamlit 1.68.0`, `plotly 7.2.0`, `numpy 2.5.5`). Items requiring live build-time measurement are explicitly marked **Spike Required** (not claimed as pre-verified):

| Dependency / Tool | Checked Live (2026-12-21) | Target Constraint / Location | Contract & Unverified Spike Scope |
| :--- | :--- | :--- | :--- |
| **`torch`** | PyPI `2.16.0` metadata (`requires_python >= 3.11`) | `>=2.15.0,<3.0` (`[gpu]` extra) | **API contract:** `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`, `torch.cuda.get_device_name(0)`, `torch.cuda.get_device_properties(0).total_memory`, `torch.cuda.get_device_capability(0)`, `torch.autocast("cuda", dtype=...)`, `torch.matmul`, `torch.cuda.synchronize()`. **Spike Required:** (a) universal `uv.lock` size & CPU CI `uv sync --frozen` resolution latency impact from Linux `nvidia-*`/`triton` wheels; (b) Colab L4 host NVIDIA driver compatibility with locked `cu12x` wheel. |
| **`pytorch-lightning`** | PyPI `2.6.6` metadata (`requires_python >= 3.10`) | `>=2.6.6,<3.0` (`[gpu]` extra) | Verified PyPI `2.6.6` metadata requires `torch>=2.1.0`, `numpy>2.1.0` (on Python $\ge 3.12$), `PyYAML>5.4`. Locked in `[gpu]` ready for `P1-S11`. |
| **`skypilot[aws]`** | PyPI `0.15.0` metadata (`py3-none-any.whl`) & CLI docs | `>=0.15.0,<1.0; sys_platform != 'win32'` (`[gpu]` extra) | Docs confirm Windows requires WSL2; metadata constrains `click<8.2.0,>=7.0` and `uvicorn[standard]<0.36.0,>=0.33.0`. **Spike Required:** (a) run `uv lock` + `uv lock --check` against locked `typer 0.29.3`, `streamlit 1.68.0`, and `mlflow 3.18.1` (fallback: isolated `uv tool install "skypilot[aws]>=0.15.0,<1.0"`); (b) verify `sky-jobs-controller-*: SERVICE_ACCOUNT` + `*: samav-dev-spot-worker` `iam:PassRole` hop (fallback: `skypilot_mode: ephemeral_cluster` via `sky launch --down`). Invoked strictly via `sky` CLI subprocess, never imported in Python. |
| **`google-colab-cli`** | PyPI `0.8.1` metadata & Command Index (`googlecolab/google-colab-cli`, Apache-2.0) | WSL2 / Linux / macOS tool (`uv tool install google-colab-cli`) | **Platform contract:** Linux/macOS only (direct `colab` or `wsl -- colab ...` from Windows). Documented subcommands: `colab version`, `colab usage`, `colab sessions`, `colab status [-s NAME]`, `colab new [-s NAME] [--gpu GPU] [--high-mem]`, `colab drivemount [-s NAME] [PATH]`, `colab upload [-s NAME] LOCAL REMOTE`, `colab exec [-s NAME] [-f FILE]`, `colab download [-s NAME] REMOTE LOCAL`, `colab stop [-s NAME]`. **Spike Required:** (a) `colab usage` / `colab sessions` exact stdout format; (b) `colab drivemount` interactive OAuth consent behavior in headless CLI; (c) `colab exec` stdout/stderr size/streaming behavior (bootstrap writes full log to `/tmp/samav_work/data/compute/bootstrap.log` inside `samav_out.tar.gz` so console truncation never loses diagnostics). |
| **Terraform & AWS Provider** | Verified live repo `infra/modules/{storage,control_plane}` (`1.17.0` / `aws ~> 6.0`) | `infra/modules/compute_iam/` & `infra/envs/{dev,qa,prod}` | Verified live: `storage` KMS policy grants `arn:aws:iam::${var.account_id}:root`, allowing same-account IAM policies on `samav-${var.env}-spot-worker` to use `var.kms_key_arn`; `mlops` bucket policy enforces `s3:x-amz-server-side-encryption == "aws:kms"` and exact `kms_key_arn` on `s3:PutObject`. |
| **Streamlit & Plotly** | Verified installed `.venv` `1.68.0` / `7.2.0` (`ui` group) | `src/samav/ui/pages/05_compute_launcher.py` | Verified bundled Streamlit `1.68` docs: use `width="stretch"` (never `use_container_width`), `st.container(border=True)`, keyword-only `alt=` on `st.dataframe` / `st.plotly_chart`, `title=` on alerts, real widget labels, `st.session_state.setdefault(...)`, and `streamlit.testing.v1.AppTest`. |

> **Build-Time Spike Checklist (Execute First During `build`):**
> 1. **Lockfile & CPU Sync Overhead (`DEC-01`):** Add `[project.optional-dependencies] gpu = [...]`, run `uv lock` and `uv lock --check`, and time `uv sync --frozen --group ui --group biosignal`. If Linux CUDA wheel metadata (`nvidia-*`, `triton`) noticeably bloats `uv.lock` or slows CPU CI sync, configure `[tool.uv.sources]` / explicit PyTorch wheel index or platform markers; if `skypilot[aws]`'s `click<8.2.0` pin conflicts with any group, isolate SkyPilot via `uv tool install "skypilot[aws]>=0.15.0,<1.0"` (checked by `AwsSpotBackend.check()`).
> 2. **Colab Headless `drivemount`, `exec` Output, & L4 `cu12x` Driver (`DEC-03`):** In WSL2, test `colab usage`, `colab sessions`, non-interactive `colab drivemount`, `colab exec` streaming/output buffering, and `torch.cuda.is_available()` on Colab L4. Ensure `colab drivemount` enforces `teardown_timeout_seconds` and, if interactive OAuth Drive consent is missing or fails, stops the session in `finally:` and raises `ComputeError` with remediation (`"Run interactive one-time Drive consent in WSL2 or pass -o compute.mount_gdrive_ro=false"`).
> 3. **SkyPilot Controller vs. Ephemeral Cluster IAM (`DEC-05`):** Verify `terraform fmt -check -recursive infra` and `terraform validate` across `infra/bootstrap` and `infra/envs/{dev,qa,prod}`, check `iam:SimulatePrincipalPolicy` for `iam:PassRole` on `samav-dev-spot-worker`, and verify `skypilot_mode: ephemeral_cluster` (`sky launch --down`) works seamlessly if controller `SERVICE_ACCOUNT` `PassRole` is unattached.

---

## 3. Repository Layout & Module Boundaries

### 3.1 New & Updated Files

```text
samav/
├── pyproject.toml                                 # Adds [project.optional-dependencies] gpu, pyyaml, types-boto3[iam], & mypy overrides
├── uv.lock                                        # Updated lockfile (verified via `uv lock --check` in CI)
├── .gitignore                                     # Adds data/compute/
├── .github/workflows/ci.yml                       # Adds `uv lock --check` + isolated temp-dir compute dry-run & local smoke/verify CI step
├── configs/
│   ├── config.yaml                                # Adds `- compute: colab_gpu` to defaults
│   └── compute/
│       ├── colab_gpu.yaml                         # Default dev GPU profile: Colab Pro L4 + convention RO / chmod a-w cache
│       ├── spot_gpu.yaml                          # AWS Spot scale-out: g6.xlarge (L4) -> g5.xlarge (A10G), $0.60/hr cap
│       └── heavy_gpu.yaml                         # AWS Spot heavy: g6e.xlarge (L40S, 48 GB VRAM), $1.50/hr cap
├── infra/
│   ├── modules/
│   │   └── compute_iam/
│   │       ├── main.tf                            # Least-privilege Spot worker IAM role, instance profile, & PassRole policy
│   │       ├── variables.tf                       # env, account_id, aws_region, mlops_bucket_arn, kms_key_arn, shared_raw_bucket_arn, bootstrap_kms_key_arn
│   │       └── outputs.tf                         # spot_worker_role_name, spot_worker_role_arn, spot_worker_instance_profile_arn, spot_worker_passrole_policy_arn
│   └── envs/
│       ├── dev/                                   # main.tf & outputs.tf wire module "compute_iam"
│       ├── qa/                                    # main.tf & outputs.tf wire module "compute_iam" (CI-validated only)
│       └── prod/                                  # main.tf & outputs.tf wire module "compute_iam" (CI-validated only)
├── src/samav/
│   ├── errors.py                                  # Adds ComputeError(SamavError)
│   ├── config/
│   │   ├── loader.py                              # Adds resolve_skip_cloud() honoring SAMAV_SKIP_CLOUD=1
│   │   └── schema.py                              # Adds ComputeFallbackSpec, ComputeConfig (28 fields), SamavConfig.compute
│   ├── cloud/
│   │   ├── ports.py                               # Adds S3ObjectDownloadRequest, ObjectStoragePort.download_object, SpotPriceQuote, SpotIamCheckResult, SpotPricingPort
│   │   └── aws_adapter.py                         # Implements download_object, describe_spot_price_history, & iam PassRole simulation
│   ├── tracking/
│   │   └── mlflow_client.py                       # Updates MAX_RUN_PARAMS = 256 & enforces SAMAV_SKIP_CLOUD=1 guard
│   ├── compute/
│   │   ├── __init__.py                            # PEP 562 lazy __getattr__ exports (zero eager heavy imports)
│   │   ├── base.py                                # ComputeBackend protocol + strict bounded Pydantic v2 DTOs/schemas
│   │   ├── runtime.py                             # resolve_amp_dtype(), telemetry, quote-aware command guard, shared secret-free archive & tar extractor
│   │   ├── sync.py                                # Idempotent RunBundle writer, bounded local MLflow replay & dvc.yaml-verified DVC push queue
│   │   ├── local.py                               # LocalBackend (CPU/local CUDA + offline CI; auto_teardown_verified=True)
│   │   ├── colab.py                               # ColabBackend (WSL2/POSIX colab CLI, shared allowlist tarball, chmod a-w staging, finally stop + report finalize)
│   │   ├── aws_spot.py                            # AwsSpotBackend (SkyPilot managed_job/ephemeral_cluster, secret-free file_mounts, PassRole/cost checks, S3 sync)
│   │   ├── router.py                              # Profile & backend factory resolving Hydra ComputeConfig + drift-free --gpu overrides
│   │   └── smoke.py                               # End-to-end GPU matmul + storage check + post-teardown report finalizer & verifier
│   ├── cli/
│   │   └── main.py                                # Mounts `compute_app` (`samav compute check|smoke|verify|submit|sync|status|down`)
│   └── ui/
│       ├── app.py                                 # Updates welcome overview to include Page 5 (05 Compute Launcher)
│       └── pages/
│           └── 05_compute_launcher.py             # Page 5: Backend/CU/Cost KPI cards, 1-click smoke & dry-run, job status/sync/down
└── tests/
    ├── test_boundaries.py                         # Adds AST & subprocess isolation probes for src/samav/compute/
    ├── test_repo_hygiene.py                       # Adds data/compute/ gitignore hygiene assertions
    ├── test_compute_backends.py                   # Tests Hydra profiles, guardrail rejections, resolve_amp_dtype(), Colab/SkyPilot dry-run & teardown
    ├── test_compute_smoke_local.py                # Tests `samav compute smoke --backend local --skip-cloud`, `verify`, `submit`, and `sync`
    └── test_ui_compute_launcher.py                # Offline Streamlit AppTest suite for 05_compute_launcher.py
```

### 3.2 Layer & Import Isolation Rules (`tests/test_boundaries.py`)

- **Core Schema Isolation (`src/samav/compute/base.py`):**
  - Allowed imports: Python stdlib, `pydantic`, and `samav.config.schema` only.
  - **Forbidden imports:** `torch`, `pytorch_lightning`, `lightning`, `sky`, `numpy`, `pyarrow`, `pandas`, `sklearn`, `hydra`, `omegaconf`, `boto3`, `botocore`, `mlflow`, `streamlit`, `plotly`, `typer`.
  - `src/samav/compute/__init__.py` MUST use PEP 562 lazy `__getattr__` so importing `samav.compute.base` or `samav.cli.main` never triggers heavy runtime imports.
- **Compute Package Isolation (`src/samav/compute/*.py`):**
  - **Forbidden imports across all `src/samav/compute/*.py`:** `hydra`, `omegaconf`, `boto3`, `botocore`, `s3fs`, `google.cloud`, `azure`, `mlflow`, `sky`, `streamlit`, `plotly`, `typer`, `samav.audit`, `scripts`, `tests`.
  - AWS S3 staging uploads/downloads and EC2 Spot price lookups MUST cross `samav.cloud.ports` (`ObjectStoragePort`, `SpotPricingPort`) via lazy factories so `boto3` stays 100% isolated to `src/samav/cloud/aws_adapter.py`.
  - MLflow replay MUST go strictly through `samav.tracking.mlflow_client` (`TrackedRunRequest`, `mlflow_run`) so `mlflow` stays 100% isolated to `src/samav/tracking/_mlflow_adapter.py`.
- **Subprocess Runtime Isolation Probe:**
  - Add `compute_schemas_probe` in `tests/test_boundaries.py` verifying in a clean Python subprocess that `import samav.compute.base, samav.compute.runtime, samav.cli.main` leaves `torch`, `sky`, `boto3`, `mlflow`, `streamlit`, and `plotly` unloaded from `sys.modules`.
- **Strict Typing (`mypy --strict`, zero `# type: ignore`):**
  - Extend `[[tool.mypy.overrides]]` in `pyproject.toml` with `"torch"`, `"torch.*"`, `"pytorch_lightning"`, `"pytorch_lightning.*"`, `"lightning"`, `"lightning.*"`, `"sky"`, `"sky.*"`, `"yaml"`, `"yaml.*"`, add `pyyaml>=6.0,<7.0` to `[project.dependencies]`, and add `iam` to `types-boto3[ec2,iam,s3,ssm]>=1.35.0,<2.0` in `[dependency-groups] dev`.
  - In `runtime.py` and `smoke.py`, access optional `torch` dynamically via `importlib.import_module("torch")` wrapped behind typed helper functions returning strict primitives/DTOs—requiring zero `# type: ignore` comments anywhere.

---

## 4. Configuration & Explicit Data Contracts

### 4.1 Hydra Compute Profiles (`configs/compute/`)

`configs/config.yaml` adds `- compute: colab_gpu` before `- _self_` in `defaults:`. All operational limits, timeouts, and executable allowlists live in `ComputeConfig` (`28` fields; zero hardcoded operational defaults in Python, redundant `accelerators` field eliminated in favor of derived `primary_accelerator`, and `gdrive_cache_dir` set to `null` on non-Colab profiles):

**1. `configs/compute/colab_gpu.yaml` (Default Dev GPU):**
```yaml
profile_name: colab_gpu
backend: colab
gpu_type: L4
gdrive_cache_dir: /content/drive/MyDrive/samav_cache
mount_gdrive_ro: true
auto_stop_on_exit: true
max_runtime_minutes: 120
cloud: colab
skypilot_mode: null
aws_region: null
use_spot: false
any_of: []
max_hourly_cost_usd: 0.0
autostop_idle_minutes: 10
down: true
matmul_size: 4096
compute_subdir: compute
mlflow_experiment_name: samav-compute
max_bundle_bytes: 52428800
max_report_bytes: 1048576
max_tar_members: 2048
max_queued_bundles: 256
allowed_executables: [samav, uv, python, python3, echo]
cli_probe_timeout_seconds: 30
teardown_timeout_seconds: 60
exec_grace_timeout_seconds: 120
lock_timeout_seconds: 30
stale_lock_ttl_seconds: 300
```

**2. `configs/compute/spot_gpu.yaml` (AWS Spot Scale-Out):**
```yaml
profile_name: spot_gpu
backend: aws_spot
gpu_type: L4
gdrive_cache_dir: null
mount_gdrive_ro: false
auto_stop_on_exit: true
max_runtime_minutes: 240
cloud: aws
skypilot_mode: managed_job
aws_region: us-east-1
use_spot: true
any_of:
  - { instance_type: g6.xlarge, accelerators: "L4:1", use_spot: true }
  - { instance_type: g5.xlarge, accelerators: "A10G:1", use_spot: true }
max_hourly_cost_usd: 0.60
autostop_idle_minutes: 10
down: true
matmul_size: 4096
compute_subdir: compute
mlflow_experiment_name: samav-compute
max_bundle_bytes: 52428800
max_report_bytes: 1048576
max_tar_members: 2048
max_queued_bundles: 256
allowed_executables: [samav, uv, python, python3, echo]
cli_probe_timeout_seconds: 30
teardown_timeout_seconds: 60
exec_grace_timeout_seconds: 120
lock_timeout_seconds: 30
stale_lock_ttl_seconds: 300
```

**3. `configs/compute/heavy_gpu.yaml` (AWS Spot Heavy — 48 GB VRAM):**
```yaml
profile_name: heavy_gpu
backend: aws_spot
gpu_type: L40S
gdrive_cache_dir: null
mount_gdrive_ro: false
auto_stop_on_exit: true
max_runtime_minutes: 360
cloud: aws
skypilot_mode: managed_job
aws_region: us-east-1
use_spot: true
any_of:
  - { instance_type: g6e.xlarge, accelerators: "L40S:1", use_spot: true }
max_hourly_cost_usd: 1.50
autostop_idle_minutes: 10
down: true
matmul_size: 4096
compute_subdir: compute
mlflow_experiment_name: samav-compute
max_bundle_bytes: 52428800
max_report_bytes: 1048576
max_tar_members: 2048
max_queued_bundles: 256
allowed_executables: [samav, uv, python, python3, echo]
cli_probe_timeout_seconds: 30
teardown_timeout_seconds: 60
exec_grace_timeout_seconds: 120
lock_timeout_seconds: 30
stale_lock_ttl_seconds: 300
```

### 4.2 Pydantic Configuration Schema (`src/samav/config/schema.py`)

```python
ComputeBackendName = Literal["local", "colab", "aws_spot"]
GpuType = Literal["CPU", "T4", "L4", "A10G", "A100", "L40S"]
AmpDtype = Literal["bfloat16", "float16", "float32"]
SkyPilotMode = Literal["managed_job", "ephemeral_cluster"]
AWS_REGION_PATTERN: Final[str] = r"^[a-z]{2}-[a-z]+-[0-9]$"
INSTANCE_TYPE_PATTERN: Final[str] = r"^[a-z][a-z0-9]{1,15}\.[a-z0-9]{1,16}$"
ACCELERATOR_SPEC_PATTERN: Final[str] = r"^(?:T4|L4|A10G|A100|L40S):1$"

class ComputeFallbackSpec(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

    instance_type: str = Field(pattern=INSTANCE_TYPE_PATTERN)
    accelerators: str = Field(pattern=ACCELERATOR_SPEC_PATTERN)
    use_spot: Literal[True] = True
```

`ComputeConfig(BaseModel)` exposes derived `@property def primary_accelerator(self) -> str` (`"CPU:0"` when `gpu_type == "CPU"` else `f"{self.gpu_type}:1"`) and enforces via `@model_validator(mode="after")`:
- `auto_stop_on_exit: Literal[True]` and `down: Literal[True]` (Pydantic hard-rejects `False`).
- Numeric operational bounds: `autostop_idle_minutes` in `[1, 15]`, `max_runtime_minutes` in `[1, 720]`, `matmul_size` in `[256, 8192]`, `max_bundle_bytes` in `[1024, 104_857_600]`, `max_report_bytes` in `[1024, 10_485_760]`, `max_tar_members` in `[1, 16384]`, `max_queued_bundles` in `[1, 1024]`, `cli_probe_timeout_seconds` in `[1, 300]`, `teardown_timeout_seconds` in `[1, 600]`, `exec_grace_timeout_seconds` in `[1, 900]`, `lock_timeout_seconds >= 1`, and `stale_lock_ttl_seconds >= lock_timeout_seconds`.
- `allowed_executables`: non-empty tuple (`1..16` items) of bare executable names matching `SAFE_IDENTIFIER_PATTERN` (no path separators).
- `gdrive_cache_dir`: `None` when `backend != "colab"`; required non-`None` ($\le 256$ chars, no null/control bytes, no backslashes, starts with `"/content/drive/"`, zero `".."` segments) when `backend == "colab"` and `mount_gdrive_ro is True`.
- `aws_region`: `None` or matches `AWS_REGION_PATTERN`; required non-`None` when `backend == "aws_spot"`.
- `compute_subdir`: validated via `_validate_safe_rel_posix_path`.
- Backend-specific & anti-drift GPU invariants:
  - When `backend == "colab"`: `cloud == "colab"`, `gpu_type in {"T4", "L4", "A100"}`, `any_of == ()`, `skypilot_mode is None`, `aws_region is None`, `max_runtime_minutes <= 240`, `max_hourly_cost_usd == 0.0`.
  - When `backend == "aws_spot"`: `cloud == "aws"`, `gpu_type in {"L4", "A10G", "L40S"}`, `skypilot_mode is not None`, `use_spot is True`, `len(any_of) >= 1`, **`any_of[0].accelerators == f"{gpu_type}:1"`** (eliminating `gpu_type` vs. `any_of` drift!), `0.0 < max_hourly_cost_usd <= 2.0`, `mount_gdrive_ro is False`, `gdrive_cache_dir is None`.
  - When `backend == "local"`: `cloud == "local"`, `gpu_type in {"CPU", "T4", "L4", "A10G", "A100", "L40S"}`, `any_of == ()`, `skypilot_mode is None`, `mount_gdrive_ro is False`, `gdrive_cache_dir is None`, `max_hourly_cost_usd == 0.0`.
- **Deterministic `--gpu` Override Rewriting (`src/samav/compute/router.py`):** When CLI `--gpu <G>` or UI GPU selection overrides `gpu_type` on `aws_spot`, `resolve_compute_profile()` reorders `any_of` so the `<G>:1` entry is placed at index `0` (or substitutes canonical fallback `{"L4": ("g6.xlarge", "L4:1"), "A10G": ("g5.xlarge", "A10G:1"), "L40S": ("g6e.xlarge", "L40S:1")}[G]` if `<G>:1` was not in the base profile's `any_of`) before validating `ComputeConfig`.

### 4.3 Persisted Artifact & Protocol Schemas (`src/samav/compute/base.py`)

All models use `ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)`. All timestamps are UTC ISO-8601 strings (`datetime.now(tz=UTC).isoformat()`).

1. **`HardwareTelemetry`**:
   - `device: str` (`"cuda:0"` or `"cpu"`)
   - `cuda_available: bool`
   - `gpu_model: str | None` (`None` when on CPU)
   - `vram_gb: float | None` (`ge=0.0`, rounded to 3 decimals; `None` on CPU)
   - `compute_capability: tuple[int, int] | None` (e.g., `(8, 9)` on L4/L40S, `(7, 5)` on T4; `None` on CPU)
   - `amp_dtype: AmpDtype` (`"bfloat16"`, `"float16"`, or `"float32"`)
   - `torch_version: str | None` (`None` only when running `--backend local` in a lean CPU environment without `[gpu]`)
   - `cuda_version: str | None`
   - `python_version: str` (e.g., `"3.12.9"`)

2. **`GpuSmokeReport`** (`data/compute/gpu_smoke_report.json`, max `ComputeConfig.max_report_bytes`):
   - `schema_version: Literal["1.0"] = "1.0"`
   - `bundle_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `generated_at_utc: str = Field(min_length=1)`
   - `backend: ComputeBackendName`
   - `profile_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `requested_gpu_type: GpuType`
   - `git_sha: str = Field(min_length=1)`
   - `config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")`
   - `telemetry: HardwareTelemetry`
   - `matmul_size: int = Field(ge=256, le=8192)`
   - `matmul_latency_ms: float = Field(gt=0.0)` (finite duration in milliseconds measured via `time.perf_counter_ns()`)
   - `matmul_checksum: float` (finite deterministic trace/mean scalar confirming computation ran without NaN/Inf)
   - `storage_source: Literal["gdrive_ro", "s3_mlops", "local_data", "skipped"]`
   - `storage_check_status: Literal["pass", "fail", "skipped"]`
   - `storage_detail: str = Field(min_length=1, max_length=512)`
   - `auto_teardown_verified: bool` (**Two-phase lifecycle:** `True` by definition on `backend == "local"` where no remote VM is provisioned; written as `False` initially inside the remote VM by `run_smoke_payload()`, then atomically updated locally under `pipeline_lock` by `finalize_smoke_report_teardown()` *after* `ColabBackend` confirms session stop via `colab sessions` or `AwsSpotBackend` confirms worker termination via `sky jobs queue`/`sky status`.)
   - `mlflow_run_id: str | None = None`
   - `status: Literal["pass", "fail"]`
   - `errors: tuple[str, ...] = ()`
   - `warnings: tuple[str, ...] = ()`

3. **`GpuSmokeVerificationResult`** (returned by `verify_smoke_report` / `samav compute verify`):
   - `passed: bool`
   - `allow_cpu: bool`
   - `report_path: StrictPath`
   - `report: GpuSmokeReport | None = None`
   - `errors: tuple[str, ...] = ()`
   - `warnings: tuple[str, ...] = ()`

4. **`RunBundle`** (`data/compute/runs/<bundle_id>/run_bundle.json`, max `ComputeConfig.max_report_bytes`):
   - `schema_version: Literal["1.0"] = "1.0"`
   - `bundle_id: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `job_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `backend: ComputeBackendName`
   - `profile_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `created_at_utc: str = Field(min_length=1)`
   - `git_sha: str = Field(min_length=1)`
   - `git_dirty: bool | None = None`
   - `config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")`
   - `mlflow_experiment_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `run_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)`
   - `tags: dict[str, str] = Field(default_factory=dict, max_length=16)`
   - `params: dict[str, str] = Field(default_factory=dict, max_length=64)`
   - `metrics: dict[str, float] = Field(default_factory=dict, max_length=128)`
   - `artifact_rel_paths: tuple[str, ...] = Field(default=(), max_length=64)`
   - `dvc_targets: tuple[str, ...] = Field(default=(), max_length=16)`
   - `sync_state: Literal["pending", "synced", "skipped"] = "pending"`
   - `mlflow_run_id: str | None = None`
   - `dvc_pushed: bool = False`
   - `synced_at_utc: str | None = None`
   - `last_sync_error: str | None = None`
   - **Untrusted Remote Payload Validation (`RunBundle._validate_invariants`):**
     - `run_name == job_name or run_name.startswith(f"{job_name}-")` (enforces `job_name`/`run_name` consistency).
     - `tags`: max `16` items; every key matches `SAFE_IDENTIFIER_PATTERN` ($\le 64$ chars), must NOT start with `"mlflow."` (blocks MLflow system-tag injection), and must NOT collide with `RESERVED_PROVENANCE_TAGS`; every value is non-blank, control-char-free (`ord(ch) >= 32`), and $\le 256$ chars (`MAX_TAG_VALUE_LENGTH`).
     - `params`: max `64` items (`MAX_BUNDLE_PARAMS = 64`, keeping `143` flattened config params `+ 64 <= 207 <= MAX_RUN_PARAMS = 256`); every key matches `SAFE_IDENTIFIER_PATTERN` ($\le 64$ chars); every value is control-char-free and $\le 500$ chars (`MAX_PARAM_VALUE_LENGTH`).
     - `metrics`: max `128` items (`MAX_BUNDLE_METRICS = 128`); every key matches `SAFE_IDENTIFIER_PATTERN` ($\le 64$ chars); every value is a finite `float` (rejecting `bool`, `NaN`, and `Inf` via `math.isfinite`).
     - `artifact_rel_paths` & `dvc_targets`: unique tuples of safe relative POSIX paths (`_validate_safe_rel_posix_path`), rejecting leading `"-"` so no element can be interpreted as a CLI flag by `dvc push`.

5. **`ComputeJobSpec` & Backend Protocol (`ComputeBackend`)**:
   ```python
   class ComputeJobSpec(BaseModel):
       model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)

       job_name: str = Field(pattern=SAFE_IDENTIFIER_PATTERN)
       command: str = Field(min_length=1, max_length=2048)
       profile: ComputeConfig
       env: SamavEnv = "dev"
       aws_region: str | None = Field(default=None, pattern=AWS_REGION_PATTERN)
       output_rel_paths: tuple[str, ...] = Field(default=(), max_length=64)
       dvc_targets: tuple[str, ...] = Field(default=(), max_length=16)
       dvc_pull_targets: tuple[str, ...] = Field(default=(), max_length=16)
       skip_cloud: bool = False
       skip_dvc: bool = False

   class ComputeBackend(Protocol):
       @property
       def name(self) -> ComputeBackendName: ...

       def check(self, *, dry_run: bool = False) -> BackendCheckReport: ...

       def submit(self, spec: ComputeJobSpec, *, dry_run: bool = False) -> ComputeSubmitResult: ...

       def status(self) -> tuple[RuntimeJobRecord, ...]: ...

       def down(self, *, all_jobs: bool = False, session_id: str | None = None, dry_run: bool = False) -> TeardownResult: ...

       def sync(self, bundle_path: Path | None = None, *, skip_dvc: bool = False, dry_run: bool = False) -> SyncResult: ...
   ```
   Where `ComputeSubmitResult` contains `job_name`, `backend`, `profile_name`, `dry_run`, `exit_code`, `rendered_spec` (the exact Colab bootstrap preview or SkyPilot YAML), `bundle_path: StrictPath | None`, `smoke_report_path: StrictPath | None`, `mlflow_run_id: str | None`, `auto_stopped: bool`, and `warnings: tuple[str, ...]`. Notice `ComputeJobSpec.aws_region` has **no hardcoded `"us-east-1"` Python default**: `AwsSpotBackend` resolves region in priority order `spec.aws_region` (CLI `--region`) $\rightarrow$ `read_terraform_outputs(infra/envs/<env>)["aws_region"]` $\rightarrow$ `spec.profile.aws_region`.

---

## 5. Module-by-Module & Infrastructure Design

### 5.1 Terraform Spot Worker IAM (`infra/modules/compute_iam/` & `infra/envs/*`)

**`infra/modules/compute_iam/variables.tf`:**
- `env` (`"dev" | "qa" | "prod"` validated via Terraform `validation` block), `account_id`, `aws_region`, `mlops_bucket_arn`, `kms_key_arn`, `shared_raw_bucket_arn`, `bootstrap_kms_key_arn`.

**`infra/modules/compute_iam/main.tf`:**
- `terraform { required_version = ">= 1.16.0"; required_providers { aws = { source = "hashicorp/aws", version = "~> 6.0" } } }`
- `aws_iam_role.spot_worker`: `name = "samav-${var.env}-spot-worker"`, `assume_role_policy` granting `sts:AssumeRole` strictly to `Service = ["ec2.amazonaws.com"]`.
- `aws_iam_role_policy_attachment.ssm_core`: attaches `arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore`.
- `aws_iam_role_policy.spot_worker_least_privilege` (`name = "samav-${var.env}-spot-worker-policy"`):
  - `EnvBucketList`: `["s3:ListBucket", "s3:GetBucketLocation"]` on `[var.mlops_bucket_arn]`.
  - `EnvBucketObjectRW`: `["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"]` on `["${var.mlops_bucket_arn}/*"]` (**no `s3:DeleteObject`**).
  - `SharedRawBucketList`: `["s3:ListBucket", "s3:GetBucketLocation"]` on `[var.shared_raw_bucket_arn]`.
  - `SharedRawBucketReadOnly`: `["s3:GetObject"]` on `["${var.shared_raw_bucket_arn}/*"]`.
  - `EnvKmsUse`: `["kms:Decrypt", "kms:Encrypt", "kms:GenerateDataKey*", "kms:DescribeKey"]` on `[var.kms_key_arn]`.
  - `BootstrapKmsDecrypt`: `["kms:Decrypt", "kms:DescribeKey"]` on `[var.bootstrap_kms_key_arn]`.
- `aws_iam_instance_profile.spot_worker`: `name = "samav-${var.env}-spot-worker"` (identical name to the IAM role so SkyPilot `aws.remote_identity: samav-${env}-spot-worker` resolves seamlessly), `role = aws_iam_role.spot_worker.name`.
- `aws_iam_policy.spot_worker_passrole` (`name = "samav-${var.env}-spot-worker-passrole"`): customer-managed policy granting `iam:PassRole` on `aws_iam_role.spot_worker.arn` (conditioned on `iam:PassedToService == "ec2.amazonaws.com"`) plus `iam:GetRole` and `iam:GetInstanceProfile` on the worker role/profile, attachable to a SkyPilot `skypilot-v1` controller role or non-admin developer principal without manual ARN lookups.

**`infra/modules/compute_iam/outputs.tf` & `infra/envs/{dev,qa,prod}`:**
- Exports `spot_worker_role_name`, `spot_worker_role_arn`, `spot_worker_instance_profile_arn`, and `spot_worker_passrole_policy_arn`.
- Wired into `infra/envs/dev/main.tf`, `infra/envs/qa/main.tf`, and `infra/envs/prod/main.tf` (passing existing `module.storage.*` outputs and `var.shared_raw_bucket_arn` / `var.bootstrap_kms_key_arn`—zero new required Terraform input variables, so `scripts/control_plane.py apply --env dev` works unchanged with zero manual lookups!).

### 5.2 Hardware Runtime, Shared Archive & Command Guard (`src/samav/compute/runtime.py`)

- **`resolve_amp_dtype(*, cuda_available: bool | None = None, compute_capability: tuple[int, int] | None = None, gpu_name: str | None = None) -> AmpDtype`:**
  - If `cuda_available` is `None`, queries live optional `torch` (`False` if `torch` is uninstalled or `not torch.cuda.is_available()`).
  - If `not cuda_available`: returns `"float32"`.
  - If `compute_capability is not None`: returns `"bfloat16"` when `compute_capability[0] >= 8` (Ampere/Ada/Hopper: A100 `(8, 0)`, A10G `(8, 6)`, L4 `(8, 9)`, L40S `(8, 9)`, H100 `(9, 0)`), else `"float16"` (Turing/Volta: T4 `(7, 5)`, V100 `(7, 0)`).
  - Fallback when `compute_capability is None` and `gpu_name` is provided (for offline config/dry-run tests): matches uppercase tokens `("L4", "L40", "A100", "A10", "H100", "RTX 30", "RTX 40")` $\rightarrow$ `"bfloat16"`, `("T4", "V100", "P100")` $\rightarrow$ `"float16"`, default `"float16"`.
- **`probe_hardware_telemetry() -> HardwareTelemetry`:**
  - Collects Python version, checks optional `torch` via `importlib.import_module("torch")`, extracts device name, VRAM in GiB (`total_memory / (1024**3)`), compute capability, CUDA version, and resolved `amp_dtype`.
- **`tokenize_safe_job_command(command: str, *, allowed_executables: tuple[str, ...]) -> tuple[str, ...]`:**
  - **Threat Model:** Callers already hold local repo execution authority; this guard prevents accidental shell chaining, redirection, command substitution, and `uv run <unlisted_bin>` bypasses when forwarding `argv` to remote `subprocess.run(..., shell=False)`.
  - **Single Table-Driven Token Rule:**
    1. Reject blank strings and any raw control characters (`ord(ch) < 32`, including `\x00`, `\n`, `\r`, `\t`).
    2. Scan quote state (`'...'` vs `"..."` vs unquoted) to reject unquoted/double-quoted command substitution (`` ` `` and `$(`) while preserving literal characters inside single/double quotes.
    3. Tokenize via `shlex.shlex(command, posix=True, punctuation_chars=";&|<>()")` (`whitespace_split = False`), catching `ValueError` (unclosed quotes) as `ComputeError`, and reject any standalone operator token in `FORBIDDEN_OPERATOR_TOKENS = frozenset({";", "|", "||", "&", "&&", "<", "<<", ">", ">>", "(", ")"})`. Quoted operators inside arguments (e.g., `-o "threshold=>0.5"`) remain regular string tokens and are **permitted**.
    4. Assert `argv[0]` is a bare executable name in `allowed_executables` (from `ComputeConfig.allowed_executables`).
    5. **Wrapper & Inline-Code Check:** If `argv[0] == "uv"`, require `argv[1] == "run"`, advance past allowed `uv run` options (`--frozen`, `--no-sync`, `--extra <v>`, `--group <v>`, `--python <v>`), and verify the inner target executable is ALSO in `allowed_executables`. If the target executable (direct or inner) is `python` or `python3`, reject `-c` inline code snippets and require `-m samav...` or `scripts/<name>.py`.
- **Shared Secret-Free Archive & Tar Extraction (`build_clean_source_archive`, `_safe_extract_tarball`):**
  - `build_clean_source_archive(repo_root, dest_tar_gz, *, max_bytes)` (reused by **both** `ColabBackend` and `AwsSpotBackend`): packs ONLY allowlisted paths (`pyproject.toml`, `uv.lock`, `.python-version`, `README.md`, `dvc.yaml`, `.dvc/config`, `configs/**/*.yaml`, `src/samav/**`, `scripts/*.py`), zeroes uid/gid/uname/gname metadata, rejects symlinks, and runs `_assert_archive_secret_free()` rejecting `.env*`, `.aws*`, `*.pem`, `*.key`, `*tfstate*`, `.dvc/config.local`, `.git/*`, `infra/*`, or archives `> max_bytes`.
  - `_safe_extract_tarball(tar_path, dest_dir, *, max_members, max_file_bytes, max_total_bytes)`: validates all members before extraction using `ComputeConfig.max_tar_members` and `max_bundle_bytes` (rejecting symlinks/hardlinks/devices, `..`, leading `/`, any single member `> max_file_bytes`, or total uncompressed bytes `> max_total_bytes`).

### 5.3 End-to-End GPU Smoke Payload & Verifier (`src/samav/compute/smoke.py`)

- **`run_smoke_payload(...) -> tuple[GpuSmokeReport, RunBundle]`:**
  1. Probes `HardwareTelemetry` via `probe_hardware_telemetry()`. On `backend in {"colab", "aws_spot"}`, missing `torch` or `not telemetry.cuda_available` sets `status = "fail"` and appends an explicit error.
  2. Executes deterministic `N x N` (`N = compute_cfg.matmul_size`) matrix multiplication timed with integer nanoseconds (`time.perf_counter_ns()`, `matmul_latency_ms = max(elapsed_ns / 1_000_000.0, 1e-6)`):
     - When `torch` is installed: seeds `torch.manual_seed(seed)`, allocates two `(N, N)` tensors on `device`, runs 1 warm-up matmul + `torch.cuda.synchronize()` (on CUDA), times 1 benchmark matmul inside `torch.autocast(device_type="cuda", dtype=torch_amp_dtype)` (on CUDA) + `torch.cuda.synchronize()`, and computes `matmul_checksum = float(out.float().mean().item())`.
     - When `torch` is absent (`--backend local` in lean CPU CI): uses `np.random.default_rng(seed)` to generate two `(N, N)` `float32` matrices, times `np.matmul(a, b)`, and computes `matmul_checksum = float(np.mean(out, dtype=np.float64))`.
     - Verifies `math.isfinite(matmul_checksum)` and `matmul_latency_ms > 0.0`.
  3. Storage read & immutability check:
     - If `skip_cloud` (or `SAMAV_SKIP_CLOUD=1` when `backend == "local"`): `storage_source = "skipped"`, `storage_check_status = "skipped"`.
     - Else if `backend == "colab"` and `mount_gdrive_ro`: verifies `/content/drive` is mounted & readable (convention-enforced: never opens `/content/drive` with write flags), verifies `/tmp/samav_cache_ro` exists with `a-w` mode (`0o555`/`0o444`) and **asserts opening `/tmp/samav_cache_ro/.write_probe` for writing raises `PermissionError`**, and checks whether `gdrive_cache_dir` exists on Drive (recording `storage_check_status = "pass"` with a non-fatal warning noting DEAP cache population is deferred to `P1-S08` if `gdrive_cache_dir` does not yet exist, or `"fail"` if `/content/drive` is missing/unreadable or `/tmp/samav_cache_ro` permits writes).
     - Else if `backend == "aws_spot"`: verifies authenticated read/head access against `mlops_bucket_name` via `ObjectStoragePort.head_object_sha256(bucket, "compute-runs/_probe", region=region)` (`None` 404 proves authenticated S3 access without mutating S3; `CloudInfraError` sets `storage_check_status = "fail"`).
     - Else (`local`): checks `data_dir` readability (`storage_source = "local_data"`).
  4. Sets initial `auto_teardown_verified = (backend == "local")` (`True` on `local` by definition; `False` inside remote VMs prior to teardown) and atomically writes `gpu_smoke_report.json` and `runs/<bundle_id>/run_bundle.json` under `pipeline_lock` (`lock_timeout_seconds = compute_cfg.lock_timeout_seconds`, `stale_lock_ttl_seconds = compute_cfg.stale_lock_ttl_seconds`).
- **`finalize_smoke_report_teardown(report_path, *, auto_teardown_verified: bool, compute_cfg: ComputeConfig) -> GpuSmokeReport`:**
  - Invoked locally by `ColabBackend` and `AwsSpotBackend` *after* their teardown + session/cluster verification step completes: acquires `pipeline_lock`, validates `report_path`, sets `auto_teardown_verified`, flips `status = "fail"` with an explicit teardown error if `not auto_teardown_verified`, and atomically rewrites `gpu_smoke_report.json`.
- **`verify_smoke_report(report_path: Path, *, compute_cfg: ComputeConfig, allow_cpu: bool = False) -> GpuSmokeVerificationResult`:**
  - Read-only check: rejects missing file, symlinks, or file size `> compute_cfg.max_report_bytes`; validates JSON against strict `GpuSmokeReport`; checks `status == "pass"`, `not errors`, `storage_check_status != "fail"`, `auto_teardown_verified is True`, and (unless `allow_cpu=True`) `telemetry.cuda_available is True`, `telemetry.device.startswith("cuda")`, `telemetry.torch_version is not None`, and `telemetry.amp_dtype in ("bfloat16", "float16")`.

### 5.4 Idempotent Post-Flight Sync & `SAMAV_SKIP_CLOUD=1` Contract (`src/samav/compute/sync.py`)

- **`SAMAV_SKIP_CLOUD=1` Environment Contract (`loader.py` & `mlflow_client.py`):**
  - `resolve_skip_cloud(cli_flag: bool) -> bool` returns `True` when `cli_flag` is `True` or `os.environ.get("SAMAV_SKIP_CLOUD", "").strip().lower() in {"1", "true", "yes"}`, wired into existing CLI commands (`data run`, `splits generate`, `baselines run`, `compute smoke/submit`).
  - Defense-in-depth guard: `mlflow_client.mlflow_run()` raises `TrackingError` immediately if `SAMAV_SKIP_CLOUD=1` is set in the process environment, guaranteeing future `P1-S08+` commands running on Colab or Spot workers can never silently connect to MLflow directly instead of emitting a `RunBundle`.
- **`sync_run_bundle(bundle_path, *, config, repo_root, skip_dvc=False, dry_run=False, tracking_backend=None, runner=None) -> SyncResult`:**
  - Acquires `pipeline_lock` on `compute_dir / ".compute_sync.lock"` using `compute_cfg.lock_timeout_seconds`, `compute_cfg.stale_lock_ttl_seconds`, and `error_cls = ComputeError`.
  - Validates `bundle_path` (no symlinks, size $\le$ `compute_cfg.max_report_bytes`, strict `RunBundle`).
  - Early return if `bundle.sync_state == "synced"` (idempotent no-op).
  - **Phase A (Bounded MLflow Replay):** If `bundle.mlflow_run_id is None`:
    - Computes flattened `effective_cfg` parameter keys and filters/checks `bundle.params`: rejects colliding keys with differing values, skips identical config keys, and asserts `len(flattened_cfg_params) + len(extra_bundle_params) <= MAX_RUN_PARAMS` (`256`) before opening the run.
    - Opens `mlflow_run(TrackedRunRequest(config=effective_cfg, run_name=bundle.run_name, tags=bundle.tags), backend=tracking_backend)`, logs `extra_bundle_params` and `bundle.metrics`, validates each `rel_path` in `bundle.artifact_rel_paths` (must resolve inside `data_dir.resolve()`, regular file, no symlink, size $\le$ `compute_cfg.max_bundle_bytes`), uploads artifacts + `bundle_path`, and atomically persists `mlflow_run_id` into `run_bundle.json` before Phase B.
  - **Phase B (Verified DVC Push):** If `bundle.dvc_targets` is non-empty and `not bundle.dvc_pushed` and `not skip_dvc`:
    - Validates every target resolves inside `data_dir.resolve()` (no symlinks) AND matches either a declared stage output in `repo_root / "dvc.yaml"` (`stages.*.outs`, parsed via `yaml.safe_load`) or an existing tracked `<target>.dvc` file under `data_dir` (rejecting arbitrary unregistered paths with `ComputeError`).
    - Runs `("uv", "run", "--frozen", "--group", "mlops", "dvc", "push", "--", *bundle.dvc_targets)` via `runner`.
  - Updates `sync_state = "synced"`, `synced_at_utc`, `last_sync_error = None` atomically on `run_bundle.json`, and back-fills `mlflow_run_id` onto `data/compute/gpu_smoke_report.json` when `gpu_smoke_report.bundle_id == bundle.bundle_id`.
- **`sync_pending_bundles(compute_dir, ...)`:** Scans up to `compute_cfg.max_queued_bundles` bundles under `compute_dir / "runs"`, sorted ascending by `(created_at_utc, bundle_id)`, replaying all `"pending"` bundles.

### 5.5 `LocalBackend`, `ColabBackend`, & `AwsSpotBackend`

1. **`LocalBackend` (`src/samav/compute/local.py`):**
   - `check()`: reports local Python `3.12`, optional `torch`/CUDA availability, and `$0.00/hr` cost.
   - `submit(spec, dry_run)`: tokenizes `spec.command` via `tokenize_safe_job_command(..., allowed_executables=spec.profile.allowed_executables)`. In `dry_run`, renders preview inside an auto-cleaned `TemporaryDirectory` without touching `data/compute/`. Otherwise runs in-process (for `smoke`) or via `CommandRunner` (`shell=False`, timeout `spec.profile.max_runtime_minutes * 60`), emits `auto_teardown_verified=True` on `GpuSmokeReport`, writes `run_bundle.json`, and runs `sync_run_bundle()` when `not resolve_skip_cloud(spec.skip_cloud)`.
   - `status()` / `down()`: returns `()` / clean no-op `TeardownResult`.

2. **`ColabBackend` (`src/samav/compute/colab.py`):**
   - **Cross-Platform CLI Resolution:** Direct `("colab", ...)` on Linux/macOS; `("wsl", "--", "colab", ...)` on Windows when native `colab` is absent, translating local paths via pure `windows_to_wsl_path(path: Path) -> str` (e.g., `E:\dev\samav\tmp\a.tar.gz` $\rightarrow$ `/mnt/e/dev/samav/tmp/a.tar.gz`).
   - **`check(dry_run)`:** Runs `colab version` and `colab usage` (timeout `profile.cli_probe_timeout_seconds`), extracting CU balance via best-effort regex while preserving trimmed raw summary text (`cu_balance=None` when format is unparseable, never crashing); degrades cleanly to `status="unconfigured"` with remediation `"Run in WSL2: uv tool install google-colab-cli && colab usage"` if `colab` or OAuth is absent.
   - **`submit(spec, dry_run)`:**
     - Validates `spec` and builds deterministic remote Python bootstrap script (`render_colab_bootstrap_script(spec)`): unpacks `/tmp/samav_src.tar.gz` into `/tmp/samav_work`, prepares `/tmp/samav_cache_ro` when `mount_gdrive_ro=True` (staging any requested cached files from `spec.profile.gdrive_cache_dir` and applying `chmod -R a-w /tmp/samav_cache_ro` while never opening `/content/drive` with write flags), installs `uv` if absent, runs `uv python install 3.12` and `uv sync --frozen --extra gpu --python 3.12`, executes tokenized `argv` (`shell=False`) with `SAMAV_SKIP_CLOUD=1` in `env` (never mutating `argv` flags!) while teeing output to `data/compute/bootstrap.log`, writes `run_bundle.json` if the command didn't emit one, and packs outputs (`data/compute/**` + `spec.output_rel_paths`) into `/tmp/samav_out.tar.gz`.
     - If `dry_run`: builds and validates the source archive inside an auto-cleaned `TemporaryDirectory` (never touching `data/compute/`!) and returns `rendered_spec` + planned `colab` command sequence without invoking `colab`.
     - Live execution (`not dry_run`):
       - Generates `session_id = f"samav-{spec.job_name[:24]}-{uuid_hex[:8]}"`.
       - Runs `colab new -s <session_id> --gpu <spec.profile.gpu_type>`.
       - Inside `try:`:
         - When `mount_gdrive_ro`: runs `colab drivemount -s <session_id> /content/drive` with timeout `spec.profile.teardown_timeout_seconds`; if non-interactive OAuth consent fails or times out, raises `ComputeError` with remediation (`"One-time Google Drive OAuth consent required in WSL2 (`colab drivemount`), or pass -o compute.mount_gdrive_ro=false"`).
         - Runs `colab upload` (shared `build_clean_source_archive` tarball & bootstrap) $\rightarrow$ `colab exec -s <session_id> -f <bootstrap.py>` (timeout `spec.profile.max_runtime_minutes * 60 + spec.profile.exec_grace_timeout_seconds`) $\rightarrow$ `colab download -s <session_id> /tmp/samav_out.tar.gz <local_out.tar.gz>`.
       - Inside `finally:`: **ALWAYS** executes `colab stop -s <session_id>` (timeout `spec.profile.teardown_timeout_seconds`) and inspects `colab sessions` (timeout `spec.profile.cli_probe_timeout_seconds`) to set `observed_stopped = (<session_id> not active)`.
       - Extracts `<local_out.tar.gz>` via `_safe_extract_tarball`, moves artifacts into `data_dir`, calls **`finalize_smoke_report_teardown(..., auto_teardown_verified=observed_stopped)`** if `gpu_smoke_report.json` was produced, and calls `sync_run_bundle()` when `not resolve_skip_cloud(spec.skip_cloud)` (leaving `sync_state="pending"` with a warning if `dev` MLflow EC2 is stopped).

3. **`AwsSpotBackend` (`src/samav/compute/aws_spot.py`):**
   - **Zero-Manual-Lookup Infra Resolution:** Resolves `mlops_bucket_name`, `kms_key_arn`, `aws_region`, `spot_worker_role_name`, and `spot_worker_role_arn` from `read_terraform_outputs(repo_root / "infra" / "envs" / spec.env, allow_empty_in_dry_run=dry_run)` (falling back to `spec.profile.aws_region` and dry-run placeholders only when `dry_run=True`).
   - **`check(dry_run)`:** Verifies `sky` CLI availability, Terraform `spot_worker_role_name` output, **`SpotPricingPort.verify_spot_iam_readiness(...)`** (confirming the `samav-<env>-spot-worker` instance profile exists and simulating `iam:PassRole` + `ec2:RunInstances` for the caller — and `skypilot-v1` controller role when `skypilot_mode == "managed_job"`, advising `spot_worker_passrole_policy_arn` attachment or `-o compute.skypilot_mode=ephemeral_cluster` if controller `PassRole` is missing), and live Spot prices via `SpotPricingPort.get_latest_spot_prices(region, instance_types)` against `profile.max_hourly_cost_usd` (noting controller CPU VM overhead when `skypilot_mode == "managed_job"`).
   - **`render_skypilot_job_yaml(spec, *, archive_local_path, spot_worker_role_name, mlops_bucket_name, kms_key_arn, aws_region, git_sha)`:**
     - **Secret-Free Code Delivery:** **Never emits `workdir:`** and never mounts `.aws`, `.env`, or the raw repo directory. Mounts ONLY `file_mounts: {"/tmp/samav_src.tar.gz": "<archive_local_path>"}` produced by shared `build_clean_source_archive()`.
     - **`sky_config_yaml`:** When `skypilot_mode == "managed_job"`, maps `aws.remote_identity` to `{"sky-jobs-controller-*": "SERVICE_ACCOUNT", "*": spot_worker_role_name}` and sets `jobs.controller.autostop: {idle_minutes: spec.profile.autostop_idle_minutes, down: true}`. When `skypilot_mode == "ephemeral_cluster"`, sets flat `aws.remote_identity: <spot_worker_role_name>` (zero controller VM).
     - **`task_yaml`:** Sets `resources: {cloud: aws, region: <aws_region>, use_spot: true, autostop: {idle_minutes: spec.profile.autostop_idle_minutes, down: true}, any_of: [...]}`. `setup:` unpacks `/tmp/samav_src.tar.gz` into `/tmp/samav_work`, installs `uv`, and runs **`uv sync --frozen --extra gpu --group mlops --python 3.12`** (including `--group mlops` so `dvc` + `dvc-s3` are available on the worker). `run:` optionally executes `uv run --frozen --group mlops dvc pull -- <spec.dvc_pull_targets>` via the worker IAM role (empty for `smoke`; used by `P1-S08+` for canonical DEAP inputs), runs tokenized `argv` (`shell=False`) with `SAMAV_SKIP_CLOUD=1`, and uploads `gpu_smoke_report.json`, `run_bundle.json`, and `out.tar.gz` to `s3://<mlops_bucket>/compute-runs/<bundle_id>/` via `ObjectStoragePort.upload_object_kms`.
   - **`submit(spec, dry_run)`:**
     - Re-validates Spot guardrails (`use_spot is True`, `down is True`, `0 < max_hourly_cost_usd <= 2.0`).
     - Builds clean source archive inside a `0700` auto-cleaned `TemporaryDirectory` (never mutating `data/compute/` in `dry_run`). In `dry_run`, returns combined `sky_config_yaml` + `task_yaml` as `rendered_spec` without calling AWS or `sky`.
     - Live execution: enforces Spot price `<= spec.profile.max_hourly_cost_usd` and IAM readiness pre-flight checks, launches either `sky jobs launch -n <job_id> -y <task.yaml>` (`managed_job`) or `sky launch -c <cluster_id> -y --retry-until-up --idle-minutes-to-autostop <N> --down <task.yaml>` (`ephemeral_cluster`) with `SKYPILOT_CONFIG=<sky_config.yaml>`, checks `sky jobs queue` + `sky status` to verify 0 active GPU worker nodes remain (`observed_worker_stopped`), downloads staged artifacts via `ObjectStoragePort.download_object`, calls **`finalize_smoke_report_teardown(..., auto_teardown_verified=observed_worker_stopped)`**, and calls `sync_run_bundle()`.
   - **`status()` & `down()`:** `status()` queries both `sky jobs queue` and `sky status` (explicitly labeling any `sky-jobs-controller-*` node and its autostop window so controller cost is never hidden). `down()` cancels Managed Jobs (`sky jobs cancel -y [-a]`) AND tears down active clusters including `sky-jobs-controller-*` (`sky down -y [-a]`).

### 5.6 Unified CLI (`src/samav/cli/main.py`)

Mounts `compute_app = typer.Typer(help="Hybrid ephemeral GPU compute (Colab Pro, AWS Spot, Local).")` via `app.add_typer(compute_app, name="compute")`:
1. `samav compute check [--backend colab|aws_spot|local|all] [--env dev|qa|prod] [--config-dir PATH] [--dry-run] [--format text|json]`
2. `samav compute smoke [--backend colab|aws_spot|local] [--gpu T4|L4|A10G|A100|L40S|CPU] [--profile colab_gpu|spot_gpu|heavy_gpu] [--dry-run] [--skip-cloud] [--skip-dvc] [--data-dir PATH] [--config-dir PATH] [-o/--override TEXT] [--format text|json]` (defaults to `--backend colab --gpu L4`)
3. `samav compute verify [--allow-cpu] [--report PATH] [--data-dir PATH] [--config-dir PATH] [--format text|json]` (exits `0` on pass, `1` on fail)
4. `samav compute submit --name <job> --cmd "<command>" [--backend colab|aws_spot|local] [--profile colab_gpu|spot_gpu|heavy_gpu] [--gpu ...] [--region AWS_REGION] [--output-path REL_PATH] [--dvc-target REL_PATH] [--dvc-pull REL_PATH] [--skip-cloud] [--skip-dvc] [--dry-run] [--data-dir PATH] [--config-dir PATH] [-o/--override TEXT] [--format text|json]`
5. `samav compute sync [--bundle PATH] [--data-dir PATH] [--config-dir PATH] [--skip-dvc] [--dry-run] [--format text|json]`
6. `samav compute status [--backend colab|aws_spot|all] [--data-dir PATH] [--config-dir PATH] [--format text|json]`
7. `samav compute down [--backend colab|aws_spot|all] [--session NAME] [--all] [--dry-run] [--format text|json]`

### 5.7 SAMAV Workbench UI — Page 5 (`src/samav/ui/pages/05_compute_launcher.py`)

Follows Streamlit `1.68` standards (`width="stretch"`, keyword-only `alt=` on `st.dataframe` / `st.plotly_chart`, `title=` on alerts, `st.container(border=True)`, real widget labels, Material icons `:material/...:`, zero custom HTML/CSS, and zero business logic in UI):
- **State Lifecycle (`st.session_state`):**
  - Initializes `compute_last_context`, `compute_last_error`, `compute_last_banner`, and `compute_last_dry_run_spec` at script start using `st.session_state.setdefault(...)`.
  - Context key `f"{selected_backend}:{selected_gpu}:{dry_run}"`: changing backend, GPU, or dry-run mode immediately clears stale `compute_last_error`, `compute_last_banner`, and `compute_last_dry_run_spec` before rendering outputs.
  - Server-side input validation: re-validates `selected_backend` and `selected_gpu` against `ComputeBackendName` / `GpuType` allowlists before constructing `ComputeConfig` / `ComputeJobSpec`.
  - Action buttons (**Run GPU Smoke Test**, **Refresh Status**, **Sync Queued Bundles to MLflow/DVC**, **Terminate All Runtimes**) execute **before** reading `@st.cache_data` verification/status helpers and invoke `st.cache_data.clear()` after mutating disk/runtime state.
- **Layout & Views:**
  1. **Sidebar Controls:** Backend selector (`colab`, `aws_spot`, `local`), backend-valid GPU selector (`L4`/`T4`/`A100` for `colab`; `L4`/`A10G`/`L40S` for `aws_spot`; `CPU` for `local`), `Dry-run (render spec only)` toggle, `Skip cloud sync (MLflow/DVC)` checkbox, and primary `:material/rocket_launch: Run GPU Smoke Test` button (`width="stretch"`).
  2. **Backend & Guardrail KPI Cards (`st.columns(4)` inside `st.container(border=True)`):**
     - Selected Backend & Profile (`Colab Pro / colab_gpu`, `AWS Spot / spot_gpu`, `Local`)
     - Budget / CU Guardrail (Colab remaining CUs or `Unconfigured` + `120 min` cap; AWS `$0.60/hr` or `$1.50/hr` worker cap + controller autostop note in `managed_job` mode; Local `$0.00/hr`)
     - Auto-Teardown Status (`ON (finally: colab stop)` / `ON (worker + controller 10m idle -> down)`)
     - Last Smoke Verdict (`PASS (CUDA bfloat16)` / `PASS (CPU local)` / `FAIL` / `NOT RUN` — explicit text, never color-only).
  3. **Dry-Run Spec Preview:** Expands automatically with `st.code(spec_text, language="yaml")` when a dry-run smoke test is triggered.
  4. **Smoke Verification Summary:** Cached via `@st.cache_data(max_entries=16, ttl=30, show_spinner=False)` keyed on `_stat_token("smoke", report_path)`: renders `st.dataframe(..., width="stretch", hide_index=True, alt="Latest GPU smoke test hardware telemetry, AMP precision, matmul latency, storage check, and MLflow run ID")` plus a Plotly latency/VRAM summary bar or metric row and MLflow Run ID (rendered as a link only when `tracking_uri` uses `http://` or `https://`, and plain escaped code text otherwise).
  5. **Job Status, Sync & Emergency Teardown Controls:** Three aligned buttons (`:material/refresh: Refresh Status`, `:material/sync: Sync Queued Bundles to MLflow/DVC`, `:material/power_settings_new: Terminate All Runtimes`, all `width="stretch"`), active Colab/SkyPilot runtime table (`st.dataframe(..., alt="Active and recent Colab and SkyPilot compute runtimes")`), and locally queued `run_bundle.json` table (`st.dataframe(..., alt="Locally queued compute run bundles awaiting MLflow or DVC sync")`).

---

## 6. Security, Concurrency, Bounds & Zero-Manual-Lookup

- **Zero Secrets on Remote VMs (Both Colab & AWS Spot):**
  - **Shared Allowlist Packaging:** Both `ColabBackend` and `AwsSpotBackend` deliver code strictly via `build_clean_source_archive()` + `_assert_archive_secret_free()`, forbidding SkyPilot `workdir:` and `.aws`/`.env`/`.dvc/config.local`/`infra/` mounts so zero static keys, `.env` files, or local DVC credentials ever reach Colab, Google Drive, or EC2 Spot VMs.
  - **Colab Drive Input Guard:** Because Colab FUSE mounts `/content/drive` read-write, `ColabBackend` treats Drive access as convention-enforced read-only (never opening `/content/drive` with write flags) AND stages cached inputs into `/tmp/samav_cache_ro` with `chmod -R a-w` (verified by a write-rejection probe in `run_smoke_payload()`).
  - **AWS Spot IAM & Zero-Ingress Control Plane:** `AwsSpotBackend` binds worker instances strictly to Terraform's `samav-<env>-spot-worker` IAM profile (`aws.remote_identity`) and verifies `iam:PassRole` readiness via `SpotPricingPort.verify_spot_iam_readiness`. `P1-S02`'s zero-ingress `samav-dev-control-plane-sg` remains 100% untouched, and `SAMAV_SKIP_CLOUD=1` prevents remote workers from attempting direct MLflow connections.
- **Command, Bundle & Archive Defensive Validation:**
  - `tokenize_safe_job_command()` prevents accidental shell chaining/redirection via quote-aware POSIX `shlex` operator rejection, enforces `ComputeConfig.allowed_executables` on both outer commands and `uv run` inner executables, forbids `python -c`, and executes `argv` with `shell=False`.
  - `RunBundle` bounds untrusted remote metadata (`tags <= 16` without `mlflow.*` or reserved keys, `params <= 64` checked against `MAX_RUN_PARAMS = 256`, finite `metrics <= 128`, `artifact_rel_paths <= 64`, `dvc_targets <= 16` restricted to `dvc.yaml` `outs:` / `.dvc` files under `data_dir`).
  - `_safe_extract_tarball()` validates every downloaded tar entry *before* extracting against `ComputeConfig.max_tar_members` and `ComputeConfig.max_bundle_bytes` (rejecting symlinks, hardlinks, FIFOs, devices, absolute paths, `..`, oversized single members `> max_bundle_bytes`, or cumulative bytes `> 2 * max_bundle_bytes`).
  - Every local JSON/artifact read or write (`gpu_smoke_report.json`, `run_bundle.json`, `artifact_rel_paths`) rejects symlinks (`.is_symlink()`), checks `resolved.is_relative_to(data_dir.resolve())`, and enforces `ComputeConfig.max_report_bytes` / `max_bundle_bytes` before parsing.
  - All `--dry-run` paths use an auto-cleaned `TemporaryDirectory` and never create or mutate `data/compute/`.
- **Concurrency, Idempotency & Single-Source Config Timeouts:**
  - Local report Writes, post-teardown `finalize_smoke_report_teardown()`, and `sync_run_bundle()` acquire `samav.utils.locking.pipeline_lock` (`data/compute/.compute.lock` and `data/compute/.compute_sync.lock`) using `ComputeConfig.lock_timeout_seconds` / `stale_lock_ttl_seconds` and commit atomically via `.tmp` + `os.replace`.
  - `sync_run_bundle()` persists `mlflow_run_id` atomically before executing `dvc push -- <targets>`, making retries 100% idempotent without duplicate MLflow runs.
  - All timeouts and caps come from config (`ComputeConfig.cli_probe_timeout_seconds`, `teardown_timeout_seconds`, `exec_grace_timeout_seconds`, `max_queued_bundles`, `TrackingConfig.http_request_timeout_seconds`) with zero hardcoded magic numbers in Python.
- **Zero-Manual-Lookup Compliance:**
  - `infra/envs/dev` wires `module "compute_iam"` using existing environment inputs (`scripts/control_plane.py apply --env dev [--dry-run]`), and `AwsSpotBackend` resolves `spot_worker_role_name`, `mlops_bucket_name`, `kms_key_arn`, and `aws_region` programmatically via `read_terraform_outputs()` with CLI/config overrides and `--dry-run` fallbacks.

---

## 7. Testability & Verification Plan

### 7.1 Offline Test Suites (Zero Live Network, Zero Cloud Credentials, Zero GPU Spend)

1. **`tests/test_compute_backends.py`:**
   - Loads live `configs/config.yaml` with `compute=colab_gpu`, `compute=spot_gpu`, and `compute=heavy_gpu`; asserts exact `ComputeConfig` fields (`28` fields, `gdrive_cache_dir is None` on AWS profiles) and confirms `len(_flatten_mapping(cfg.model_dump(mode="json"))) <= MAX_RUN_PARAMS` (`143 <= 256`).
   - Guardrail & GPU-drift negative tests: asserts `ValidationError` / `ConfigValidationError` when `auto_stop_on_exit=False`, `down=False`, `use_spot=False` on `aws_spot`, `autostop_idle_minutes > 15`, `max_hourly_cost_usd > 2.0`, `gdrive_cache_dir` contains `..` or is outside `/content/drive/`, or `gpu_type="A10G"` disagrees with `any_of[0].accelerators="L4:1"`; verifies `--gpu A10G` in `router.py` rewrites `any_of[0]` to `g5.xlarge` / `A10G:1`.
   - `resolve_amp_dtype()` matrix: verifies `(8, 9)` L4/L40S $\rightarrow$ `"bfloat16"`, `(8, 0)` A100 $\rightarrow$ `"bfloat16"`, `(8, 6)` A10G $\rightarrow$ `"bfloat16"`, `(7, 5)` T4 $\rightarrow$ `"float16"`, and `cuda_available=False` $\rightarrow$ `"float32"`.
   - `ColabBackend`: tests `--dry-run` rendering (confirming `data/compute/` is untouched!), Windows-to-WSL path translation, `check()` graceful degradation when `colab usage` output is unparseable (`cu_balance=None` + preserved raw summary), secret-free archive packaging (excluding `.env`, `.aws/credentials`, `.dvc/config.local`, `infra/`, `id.pem`), tar extraction rejection on zip-slip/symlinks/oversized single member (`> max_bundle_bytes`), mandatory `colab stop -s <sid>` in `finally:` on `colab exec` or `colab drivemount` timeout/failure, and post-teardown `finalize_smoke_report_teardown()` setting `auto_teardown_verified=False` (`status="fail"`) when `colab sessions` still reports `<sid>` active!
   - `AwsSpotBackend`: tests `--dry-run` SkyPilot YAML + `SKYPILOT_CONFIG` rendering for both `managed_job` and `ephemeral_cluster` modes, **asserts rendered `task_yaml` contains no `workdir` key and no `.aws`/`.env` `file_mounts`** (only `/tmp/samav_src.tar.gz`), verifies `--group mlops` in worker `uv sync`, verifies `down(all_jobs=True)` runs both `sky jobs cancel` and `sky down` (cleaning up `sky-jobs-controller-*`), and verifies pre-flight abort on Spot price `> max_hourly_cost_usd` or failed `iam:PassRole` check.
   - `tokenize_safe_job_command()` parametrized suite: verifies positive cases (`"echo samav-ok"`, `"samav compute smoke --backend local"`, `'samav baselines run deap -o "filter=val>0.5"'` with quoted `>`, `"uv run --frozen samav baselines run deap"`, `"python -m samav.cli.main compute smoke"`) and negative cases (`"echo ok; rm -rf /"`, `"echo a && echo b"`, `"echo a || echo b"`, `"echo a | cat"`, `"echo a > /tmp/x"`, `"echo $(whoami)"`, ``"echo `whoami`"``, `"uv run bash -c id"`, `"python -c '1'"`, `"uv run python -c '1'"`).

2. **`tests/test_compute_smoke_local.py`:**
   - Invokes CLI via `CliRunner` against isolated `tmp_path` (`--data-dir`):
     - `samav compute smoke --backend colab --dry-run` and `--backend aws_spot --dry-run` (exit `0`, zero files created in `data_dir`)
     - `samav compute submit --name echo-test --cmd "echo samav-ok" --backend colab --dry-run` and `--backend aws_spot --dry-run` (exit `0`)
     - `samav compute smoke --backend local --skip-cloud -o compute.matmul_size=512` (exit `0`, writes valid `gpu_smoke_report.json` with `auto_teardown_verified=True` and `run_bundle.json`)
     - `samav compute verify --allow-cpu` (exit `0`) vs `samav compute verify` without `--allow-cpu` on CPU report (exit `1`)
     - `samav compute verify` negative cases: report with `auto_teardown_verified=False` (exit `1`), symlinked report path (exit `1`), and oversized report `> max_report_bytes` (exit `1`).
   - Tests `SAMAV_SKIP_CLOUD=1` guard: verifies `mlflow_run()` raises `TrackingError` when `SAMAV_SKIP_CLOUD=1` is set, and remote bootstrap does not append `--skip-cloud` to commands lacking that flag.
   - Tests offline `samav compute sync` queue replay & bounds:
     - Valid replay via `_FakeTrackingBackend` + fake DVC `CommandRunner` (`"pending"` $\rightarrow$ `"synced"`, `mlflow_run_id` back-filled into `gpu_smoke_report.json`, second `sync` call is an idempotent no-op).
     - Untrusted `RunBundle` rejections: `mlflow.*` tag prefix, `NaN`/`Inf` metric, $> 64$ params or `MAX_RUN_PARAMS` overflow, and `dvc_targets` pointing to an unregistered path not in `dvc.yaml`/`.dvc`.
     - Concurrency & locking: concurrent `sync_run_bundle` lock contention raises `ComputeError` after bounded `lock_timeout_seconds`, and expired stale `.compute_sync.lock` (`> stale_lock_ttl_seconds`) recovers cleanly.

3. **`tests/test_ui_compute_launcher.py`:**
   - Offline `streamlit.testing.v1.AppTest` against `05_compute_launcher.py`: verifies initial KPI cards, dry-run spec preview, 1-click `--backend local` smoke test execution & green `PASS` summary dataframe, stale banner clearing on backend/GPU switch, and queued bundle sync / emergency teardown button handlers.

4. **Updated `tests/test_boundaries.py` & `tests/test_repo_hygiene.py`:**
   - Enforces AST & subprocess runtime import isolation for `src/samav/compute/` and `.gitignore` coverage for `data/compute/`.

### 7.2 Exact Quality-Gate & CI Verification Commands

Copied from `.github/workflows/ci.yml` (adding `uv lock --check` to enforce lockfile consistency with `[gpu]`):

```bash
uv lock --check
uv sync --frozen --group ui --group biosignal
uv run ruff format --check .
uv run ruff check . && uv run mypy && uv run pytest
```

Terraform CI gate (verbatim from `.github/workflows/ci.yml` `terraform-validate` job):

```bash
terraform fmt -check -recursive infra
for dir in infra/bootstrap infra/envs/dev infra/envs/qa infra/envs/prod; do
  echo "Validating ${dir}"
  terraform -chdir="${dir}" init -backend=false -input=false
  terraform -chdir="${dir}" validate
done
```

And offline compute CLI smoke chain (added to `.github/workflows/ci.yml` `quality-and-tests`, using an isolated temp `--data-dir` and `compute.matmul_size=512` so the repo working tree stays clean and shared CI runners finish in $< 2\text{ s}$):

```bash
SMOKE_TMP_DIR="$(mktemp -d)"
uv run samav compute smoke --backend colab --dry-run --data-dir "${SMOKE_TMP_DIR}"
uv run samav compute smoke --backend aws_spot --dry-run --data-dir "${SMOKE_TMP_DIR}"
uv run samav compute submit --name echo-test --cmd "echo samav-ok" --backend colab --dry-run --data-dir "${SMOKE_TMP_DIR}"
uv run samav compute submit --name echo-test --cmd "echo samav-ok" --backend aws_spot --dry-run --data-dir "${SMOKE_TMP_DIR}"
uv run samav compute smoke --backend local --skip-cloud --data-dir "${SMOKE_TMP_DIR}" -o compute.matmul_size=512
uv run samav compute verify --allow-cpu --data-dir "${SMOKE_TMP_DIR}"
rm -rf "${SMOKE_TMP_DIR}"
```

### 7.3 Acceptance Criteria Clarifications (`current-feature.md` §7 Alignment)

- **AC #2 (Colab Google Drive Immutability & Cache Population):** Because Colab FUSE (`colab drivemount`) mounts `/content/drive` read-write at the OS layer, input immutability is **convention-enforced on `/content/drive`** (the bootstrap never opens `/content/drive` paths with write flags) AND **OS-enforced on staged inputs** via `/tmp/samav_cache_ro` (`chmod -R a-w`, actively verified by a write-rejection probe in `run_smoke_payload()`). Populating `samav_cache/deap/` with canonical DEAP `.npz` tensors is deferred to `P1-S08` (`smoke` degrades missing `samav_cache/` to a non-fatal warning).
- **AC #5 (AWS Spot "0 Idle Nodes After Exit"):** Under `skypilot_mode: managed_job`, `0` GPU worker nodes remain immediately upon job exit, while SkyPilot's lightweight CPU `sky-jobs-controller-*` VM terminates automatically after `jobs.controller.autostop` (`10 min`) or immediately upon `samav compute down --all`. Under `skypilot_mode: ephemeral_cluster` (`sky launch --down`), `0` EC2 nodes (worker or controller) remain immediately upon job exit.
- **AC #8 (Lockfile & Offline CI Gate):** Includes `uv lock --check` alongside the isolated `SMOKE_TMP_DIR` (`-o compute.matmul_size=512`) offline CLI smoke/verify chain.
