---
title: "SAMAV Feature Spec P1-S02: Day-0 Cloud Storage, Data Lineage & Tracking"
project: SAMAV (Emotion Regulation Support Agent)
phase: "Phase 1 — Multimodal Teacher Validity"
release: "R1.1"
story_id: "P1-S02"
version: "0.3"
status: Revised (Multi-Environment Terraform IaC)
date: 2026-11-30
tags:
  - SAMAV
  - phase-1
  - R1-1
  - feature-spec
  - P1-S02
  - MLOps
  - AWS
  - Terraform
  - DVC
  - MLflow
aliases:
  - P1-S02 Spec
  - SAMAV P1-S02 Storage and Tracking
---

# Feature Spec P1-S02: Day-0 Cloud Storage, Data Lineage & Tracking

> [!abstract] Feature Summary
> This specification defines **P1-S02**, the second foundational story of **SAMAV Phase 1 (`R1.1`)**. It structures **Terraform** ($\ge 1.16.0$) into reusable modules with separate `dev`, `qa`, and `prod` environment definitions. In Phase 1, only `dev` is provisioned and used for daily work, while `qa` and `prod` stay validated in **CI** and ready for later phases.

| Field               | Value                                                                                                              |
| :------------------ | :----------------------------------------------------------------------------------------------------------------- |
| **Story ID**        | `P1-S02`                                                                                                           |
| **Phase / Release** | Phase 1 / `R1.1` (Classical Baseline & Day-0 MLOps Spine)                                                          |
| **Dependencies**    | `P1-S01` (Repository & Reproducible Environment)                                                                   |
| **Unblocks**        | `P1-S03` (DEAP Canonicalization), `P1-S06` (Classical Baselines), `P1-S07` (Spot GPU Setup), `P1-S14` (MAHNOB-HCI) |

---

## 1. Objective and Scope

### 1.1 Objective

Build a repeatable, secure, multi-environment cloud foundation for SAMAV using **IaC**. Every bucket, encryption key, permission rule, dataset, and experiment run must be isolated by environment (`dev`, `qa`, `prod`) and versioned in **Git** without manual **AWS** Console clicks.

### 1.2 In Scope (`P1-S02`)

- Structure **Terraform** ($\ge 1.16.0$, `hashicorp/aws ~> 6.0`) into shared `infra/modules/` and isolated `infra/envs/{dev,qa,prod}/` stacks with separate **S3** state keys.
- Provision the **shared read-only raw dataset bucket** (once, to avoid $3\times$ public dataset storage cost) and the **`dev` environment** only:
  - Remote Terraform state backend (**S3** with native state locking).
  - **KMS** encryption key with automatic annual rotation.
  - Private, **SSE-KMS** encrypted **S3** bucket (`samav-mlops-dev-...`) with versioning and public access blocked.
  - Least-privilege **IAM** role and instance profile for **EC2** and **SSM** access.
  - Restrictive Security Group blocking all public inbound traffic to **MLflow**.
  - One stoppable **EC2** `t4g.medium` (**ARM**) host with an encrypted **EBS** volume.
- Run **MLflow** ($\ge 3.18.0$) and **PostgreSQL 18.7** on the `dev` `t4g.medium` host via **Docker Compose**.
- Initialize **DVC** ($\ge 3.67.1$) in the `samav` repo and point the default remote to the `dev` encrypted S3 bucket.
- Build `src/samav/tracking/mlflow_client.py` to log environment (`env`), Git **SHA**, **Hydra** configs, and metrics automatically.
- Add **GitHub Actions** **CI** checks validating `terraform fmt` and `terraform validate` across **all three** environments (`dev`, `qa`, `prod`), plus offline tracking tests.

### 1.3 Out of Scope (Deferred to Later Stories / Phases)

- Running `terraform apply` for `qa` or `prod` AWS resources (provisioned on demand in Phases 3–4).
- **DEAP** raw data ingestion and Parquet conversion (`P1-S03`).
- **SkyPilot** `g6.xlarge`/`g6e.xlarge` Spot **GPU** workers (`P1-S07`).
- Managed **RDS** PostgreSQL clusters, **ALB** load balancers, or **ASG** serving fleets (not needed for 100% on-device runtime).
- **Prefect** ($\ge 3.6$) retraining **DAGs** (Phase 3 / `R3.3`) and **Evidently AI** drift monitoring (Phase 4 / `R4.2`).

---

## 2. Multi-Environment Model and Repository Additions

### 2.1 Environment Lifecycle (`dev` $\rightarrow$ `qa` $\rightarrow$ `prod`)

All three environments are defined in Terraform on Day 0, but only `dev` runs live during Phase 1:

| Environment | Status in `P1-S02`              | State Key & Resources                                                                          | MLflow Alias |
| :---------- | :------------------------------ | :--------------------------------------------------------------------------------------------- | :----------- |
| **`dev`**   | **Provisioned & Active**        | `envs/dev/terraform.tfstate`; `dev` S3/KMS + stoppable `t4g.medium` EC2                        | `@candidate` |
| **`qa`**    | **Defined & CI-Validated Only** | `envs/qa/terraform.tfstate`; provisioned in Phase 3–4 for release gates                        | `@staging`   |
| **`prod`**  | **Defined & CI-Validated Only** | `envs/prod/terraform.tfstate`; strict IAM, deletion protection, live pilot telemetry (Phase 4) | `@champion`  |

### 2.2 Day-0 `dev` Control Plane Topology

```text
+-----------------------------------------------------------------------+
| LOCAL DEV MACHINE / FUTURE SPOT GPU WORKER                            |
|                                                                       |
|  0. terraform apply (envs/dev) ---> Provisions dev KMS, S3, IAM, EC2  |
|  1. dvc push / dvc pull        ------------------------+              |
|  2. mlflow.log_metric()        ---+                    |              |
+-----------------------------------|--------------------|--------------+
                                    | (SSM / SSH Tunnel) | (IAM / TLS)
                                    v                    v
+----------------------------------------+   +--------------------------+
| AWS EC2 (dev): t4g.medium (ARM)        |   | AMAZON S3 (KMS Encrypted)|
|  Docker Compose Stack:                 |   |  samav-raw-shared-...     |
|   - MLflow Server (>= 3.18.0) ---------+-->|  samav-mlops-dev-...      |
|   - PostgreSQL 18.7 (Encrypted EBS)    |   |   /dvc-cache/            |
|   - Nightly pg_dump --> S3 /backups/ --+-->|   /mlflow-artifacts/     |
+----------------------------------------+   |   /pg-backups/           |
                                             +--------------------------+
```

### 2.3 New Files Added to `samav/`

```text
samav/
├── .dvc/
│   └── config                             # Points to dev encrypted S3 DVC remote
├── configs/
│   └── tracking/
│       └── mlflow.yaml                    # env, tracking URI, experiment name, tags
├── infra/
│   ├── bootstrap/
│   │   └── main.tf                        # One-time S3 state bucket + shared raw bucket
│   ├── modules/
│   │   ├── storage/                       # Reusable KMS key + encrypted S3 module
│   │   └── control_plane/                 # Reusable IAM, SG, EBS, t4g.medium EC2 module
│   ├── envs/
│   │   ├── dev/                           # Active in Phase 1 (backend key: dev)
│   │   │   ├── main.tf
│   │   │   ├── variables.tf
│   │   │   ├── outputs.tf
│   │   │   └── terraform.tfvars
│   │   ├── qa/                            # CI-validated now; applied in Phase 3-4
│   │   │   ├── main.tf
│   │   │   └── terraform.tfvars
│   │   └── prod/                          # CI-validated now; applied in Phase 4
│   │       ├── main.tf
│   │       └── terraform.tfvars
│   └── control-plane/
│       ├── docker-compose.yml             # MLflow >= 3.18.0 + PostgreSQL 18.7
│       ├── .env.example                   # Control-plane env template (no secrets)
│       └── backup_pg.sh                   # Compresses & uploads pg_dump to S3
├── src/
│   └── samav/
│       └── tracking/
│           ├── __init__.py
│           └── mlflow_client.py           # Unified run wrapper + env/provenance logger
├── scripts/
│   └── verify_tracking.py                 # End-to-end dev MLflow + S3 smoke script
└── tests/
    └── test_mlflow_client.py              # Unit tests using local SQLite/tmp dir
```

---

## 3. Functional Requirements

### FR-1: Modular Multi-Environment Terraform (`infra/`)

- Pin `required_version = ">= 1.16.0"` and `hashicorp/aws ~> 6.0` across all modules and environments.
- Run `infra/bootstrap/main.tf` once to create:
  - The encrypted, versioned **S3** bucket for Terraform state (`use_lockfile = true`).
  - A shared read-only encrypted **S3** bucket (`samav-raw-shared-<account-id>`) for public datasets (DEAP, MAHNOB-HCI) so raw data is never duplicated across `dev`, `qa`, and `prod`.
- Tag every resource with `Project = "samav"`, `Environment = var.env`, and `ManagedBy = "terraform"`.
- Provision `infra/envs/dev` with:
  - **KMS Key:** Enabled with automatic annual rotation.
  - **S3 Bucket (`samav-mlops-dev-<account-id>-<region>`):** Enforces **SSE-KMS**, versioning, and **Block All Public Access**.
  - **IAM Role & Instance Profile:** Least-privilege access to `dev` S3, shared raw S3 (read-only), KMS, and **AWS SSM**.
  - **Security Group:** Zero public inbound traffic (`port 5000` never exposed to `0.0.0.0/0`).
  - **EC2 Control Plane:** Stoppable `t4g.medium` (**ARM**) host with encrypted **EBS** and **IMDSv2** required.
- Keep `infra/envs/qa` and `infra/envs/prod` defined with stricter defaults (e.g., `prod` enables S3/EBS deletion protection), validated in CI without deploying them in Phase 1.

### FR-2: DVC Data Lineage Setup

- Add `dvc>=3.67.1` and `dvc-s3` to the `mlops` dependency group in `pyproject.toml` and update `uv.lock`.
- Initialize **DVC** and configure named remotes (`dev` as default, plus `qa` and `prod` placeholders).
- Enforce **SSE-KMS** encryption on all DVC uploads.
- Verify `dvc push` and `dvc pull` round-trip integrity against the `dev` S3 bucket using a small synthetic test file.

### FR-3: Stoppable `dev` Control Plane (`MLflow` + `PostgreSQL 18.7`)

- Run **MLflow** ($\ge 3.18.0$) and **PostgreSQL 18.7** via `infra/control-plane/docker-compose.yml` on the `dev` `t4g.medium` host.
- Point MLflow `--backend-store-uri` to PostgreSQL and `--default-artifact-root` to `s3://<dev-bucket>/mlflow-artifacts`.
- Bind MLflow to `127.0.0.1:5000`; developers connect privately over **AWS SSM** port forwarding.
- Schedule `backup_pg.sh` to upload a daily compressed `pg_dump` to `s3://<dev-bucket>/pg-backups/`.

### FR-4: Unified Tracking Helper (`mlflow_client.py`)

- Add `mlflow>=3.18.0` and `boto3` to `pyproject.toml`.
- Implement a context manager in `src/samav/tracking/mlflow_client.py` that logs:
  - Target environment (`env: dev | qa | prod`).
  - Git **SHA** and dirty-tree warning (from `P1-S01` `provenance.py`).
  - Resolved **Hydra** config **YAML** and config hash.
  - Standard tags (`phase`, `release`, `story_id`, `dataset`).
- Use **MLflow 3.x** Model Registry aliases (`@candidate`, `@staging`, `@champion`).
- Support a local temporary tracking directory during **CI** unit tests so tests never need live AWS credentials.

### FR-5: Cost and Security Guardrails

- Provision an **AWS** monthly budget alert ($\$25\text{/month}$ for `dev` in `R1.1`) in Terraform.
- Document `aws ec2 start-instances` / `stop-instances` commands in `README.md` so `dev` never idles overnight.
- Keep all secrets out of Git; never commit `terraform.tfstate` or `.env` files.

---

## 4. Foundational MLOps and CI/CD Hooks

`P1-S02` extends `.github/workflows/ci.yml` from `P1-S01` with three zero-credential checks:

1. **Multi-Env Terraform Validation:** Runs `terraform fmt -check -recursive` and loops `terraform init -backend=false && terraform validate` across `infra/envs/dev`, `infra/envs/qa`, and `infra/envs/prod`.
2. **Offline Tracking Tests:** Runs `pytest tests/test_mlflow_client.py` against a temporary local tracking directory.
3. **DVC & Compose Lint:** Validates `.dvc/config` syntax and runs `docker compose -f infra/control-plane/docker-compose.yml config -q`.

---

## 5. Technology Stack (Scoped to `P1-S02`)

| Tool / Service     | Target Version                       | Role in `P1-S02`                                                                            |
| :----------------- | :----------------------------------- | :------------------------------------------------------------------------------------------ |
| **Terraform**      | `>= 1.16.0` (`hashicorp/aws ~> 6.0`) | Modular **IaC** defining `dev`, `qa`, and `prod` stacks cleanly.                            |
| **Amazon S3**      | Managed (**SSE-KMS**)                | Encrypted storage for state, shared raw datasets, DVC cache, MLflow artifacts, and backups. |
| **AWS EC2**        | `t4g.medium` (**ARM**)               | Low-cost stoppable `dev` control plane hosting MLflow and PostgreSQL.                       |
| **DVC**            | `>= 3.67.1` (`dvc-s3`)               | Versions datasets, split manifests, and embeddings outside Git.                             |
| **MLflow**         | `>= 3.18.0`                          | Experiment tracking and Model Registry (`@candidate`, `@staging`, `@champion`).             |
| **PostgreSQL**     | `18.7` (Docker)                      | Relational backend store for MLflow runs, metrics, and parameters.                          |
| **Docker Compose** | `v2.x`                               | Runs the two-container MLflow + PostgreSQL stack on EC2.                                    |
| **AWS SSM**        | Managed                              | Private port-forwarding tunnel to MLflow with zero public ports open.                       |

---

## 6. Verification and Acceptance Criteria (Definition of Done)

`P1-S02` is complete when **all** seven criteria below pass:

- [ ] **Multi-Env Terraform Clean:** `terraform validate` passes for `dev`, `qa`, and `prod`; `terraform apply` succeeds for `bootstrap` and `envs/dev` with zero manual AWS Console edits.
- [ ] **Encrypted S3 Active:** Both shared raw and `dev` S3 buckets enforce **SSE-KMS**, versioning, and Block All Public Access.
- [ ] **DVC Round-Trip Verified:** `dvc add`, `dvc push`, local delete, and `dvc pull` restore a synthetic test file identically from the `dev` S3 bucket.
- [ ] **Control Plane Running:** `docker compose up -d` starts MLflow ($\ge 3.18.0$) and PostgreSQL `18.7` on `dev` `t4g.medium` with port `5000` bound to `127.0.0.1` only.
- [ ] **End-to-End Tracking Smoke Pass:** `uv run python scripts/verify_tracking.py` logs a test run with `env=dev`, Git **SHA**, Hydra config, and artifact to S3, visible in the MLflow **UI** over **SSM**.
- [ ] **Backup Verified:** `backup_pg.sh` uploads a non-empty compressed dump to `s3://<dev-bucket>/pg-backups/`.
- [ ] **CI Green:** GitHub Actions passes multi-env Terraform validation, `test_mlflow_client.py`, DVC checks, and Docker Compose validation on a clean **PR**.

---

## 7. Technical Risks and Guardrails

| Risk                                         | Impact                                                               | Guardrail in `P1-S02`                                                                               |
| :------------------------------------------- | :------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------- |
| **Environment Drift or Cross-Contamination** | Dev experiments overwrite QA/Prod artifacts or leak into pilot data. | Separate Terraform state keys, separate S3/KMS resources per environment, and strict `env` tagging. |
| **3× Cloud Cost Too Early**                  | Running QA and Prod EC2 hosts in Phase 1 wastes budget.              | Define `qa`/`prod` in Terraform and validate in CI, but apply only `dev` until Phases 3–4.          |
| **Public MLflow Exposure**                   | Leaks experiment metadata or allows unauthorized writes.             | Security Group blocks public inbound traffic; bind MLflow to `127.0.0.1` and require **SSM**.       |
| **Lost Tracking Metadata**                   | Accidental EC2 termination wipes PostgreSQL history.                 | Run `backup_pg.sh` to S3 `pg-backups/` and keep EBS volume persistent.                              |

---

## 8. Glossary of Terms and Acronyms

| Term / Acronym | Plain-English Definition                                                                                      |
| :------------- | :------------------------------------------------------------------------------------------------------------ |
| **ALB**        | **Application Load Balancer** — AWS traffic router (not needed for 100% on-device runtime).                   |
| **ARM**        | **Advanced RISC Machine** — energy-efficient processor architecture used by AWS Graviton (`t4g`) instances.   |
| **ASG**        | **Auto Scaling Group** — AWS EC2 fleet manager (not needed for 100% on-device runtime).                       |
| **AWS**        | **Amazon Web Services** — cloud platform hosting SAMAV's offline storage and tracking infrastructure.         |
| **CI**         | **Continuous Integration** — automated linting, validation, and testing run on every code change.             |
| **DAG**        | **Directed Acyclic Graph** — ordered workflow graph used by Prefect in later phases.                          |
| **DEAP**       | **Database for Emotion Analysis using Physiological Signals** — SAMAV's primary multimodal dataset.           |
| **DVC**        | **Data Version Control** — open-source tool tracking datasets and artifacts outside Git.                      |
| **EBS**        | **Elastic Block Store** — persistent virtual disk attached to an AWS EC2 instance.                            |
| **EC2**        | **Elastic Compute Cloud** — virtual server instances on AWS.                                                  |
| **GPU**        | **Graphics Processing Unit** — specialized processor used for deep learning in later stories.                 |
| **IaC**        | **Infrastructure as Code** — managing cloud resources through versioned configuration files (Terraform).      |
| **IAM**        | **Identity and Access Management** — AWS permission system enforcing least-privilege access.                  |
| **IMDSv2**     | **Instance Metadata Service Version 2** — hardened AWS EC2 metadata protocol preventing credential theft.     |
| **KMS**        | **Key Management Service** — AWS encryption service managing keys for S3 and EBS.                             |
| **MAHNOB-HCI** | **Multimodal Database for Affect Recognition** — SAMAV's secondary paired validation dataset.                 |
| **MLOps**      | **Machine Learning Operations** — automated practices for data lineage, tracking, and validation.             |
| **PR**         | **Pull Request** — proposed code change reviewed and tested by CI before merging.                             |
| **QA**         | **Quality Assurance** — staging environment used to verify release candidates before production.              |
| **R&D**        | **Research and Development** — offline scientific modeling and validation work.                               |
| **RDS**        | **Relational Database Service** — managed AWS database service (deferred to keep Phase 1 costs low).          |
| **S3**         | **Simple Storage Service** — AWS object storage hosting Terraform state, datasets, DVC cache, and artifacts.  |
| **SAMAV**      | **Emotion Regulation Support Agent** — project name for this on-device physiological wellness system.         |
| **SG**         | **Security Group** — AWS virtual firewall controlling inbound and outbound traffic for EC2.                   |
| **SHA**        | **Secure Hash Algorithm** — unique commit identifier string produced by Git (e.g., `a1b2c3d`).                |
| **SQLite**     | Lightweight file-based SQL database used for fast local/CI unit tests.                                        |
| **SSE-KMS**    | **Server-Side Encryption with AWS KMS** — automatic encryption of S3 objects at rest.                         |
| **SSH**        | **Secure Shell** — encrypted network protocol for remote server access.                                       |
| **SSM**        | **AWS Systems Manager** — secure AWS service for private shell access and port forwarding without open ports. |
| **TLS**        | **Transport Layer Security** — encryption protocol protecting data moving over the network.                   |
| **UI**         | **User Interface** — web dashboard provided by MLflow to inspect runs and metrics.                            |
| **URI**        | **Uniform Resource Identifier** — connection string pointing MLflow to its tracking server or database.       |
| **YAML**       | **YAML Ain't Markup Language** — human-readable configuration file format used by Hydra and Docker Compose.   |
