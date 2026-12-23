# P1-S07: Hybrid Ephemeral GPU Compute (Colab + AWS Spot)

## Overview

`P1-S07` provides one CLI (`uv run samav compute ...`) and UI page (**05 Compute Launcher**) to run GPU workloads without locking code to a single provider or leaving idle cloud VMs running.

No AWS keys, `.env` files, or IAM secrets are ever uploaded to remote workers. Remote jobs run with `SAMAV_SKIP_CLOUD=1`, write bounded outputs under `data/compute/`, and replay MLflow/DVC updates strictly from your local machine.

| Backend | OS Support | GPUs | Auth / Infra | Cost Guardrail | Auto-Teardown |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`colab`** (default) | Windows, WSL2, Linux, macOS | `L4`, `T4`, `A100` | `google-colab-cli` OAuth2 (`colab usage`) | Compute Unit (CU) balance; `120 min` default max | `finally: colab stop` + `colab sessions` check |
| **`aws_spot`** | WSL2, Linux, macOS (`sky` CLI has no WSL2 fallback) | `T4`, `L4`, `A10G`, `L40S` | AWS CLI/SSO + `infra/modules/compute_iam/` | `$1.00/hr` (`spot_gpu`), `$1.50/hr` (`heavy_gpu`); Spot pre-flight cap | `autostop: 10 min`, `down: true` |
| **`local`** | All OSes | `CPU` (or local CUDA if `[gpu]` installed) | None | Zero cost (NumPy fallback if PyTorch absent) | In-process (no VM) |

---

## 1. Initial Setup

> **Colab-only quick path:** If you only want to run Colab workloads right now, complete **Google Colab Pro Setup** below and jump straight to **Section 2** — AWS Spot and the MLflow tunnel are optional.

### Offline / Local Setup (All OSes)

```powershell
# Core CLI (lightweight, no CUDA wheels)
uv sync --frozen

# Optional: needed only to launch SAMAV Workbench Page 5
uv sync --frozen --group ui
```

Run a quick offline sanity check (no cloud credentials or GPU spend):

```powershell
uv run samav compute check --dry-run
uv run samav compute smoke --backend local --skip-cloud -o compute.matmul_size=512
uv run samav compute verify --allow-cpu
```

### Google Colab Pro Setup (Windows, WSL2, Linux, macOS)

`ColabBackend` calls `colab` directly if it is on `PATH`, or falls back to `wsl -- colab` on Windows.

```bash
uv tool install google-colab-cli
colab usage
uv run samav compute check --backend colab
```

Confirm `colab usage` prints your Compute Unit balance and `Active assignments: 0`. Disconnect any browser Colab tabs before CLI runs so they do not compete for GPU assignments.

### AWS Spot Setup (WSL2, Linux, macOS)

> **Windows users — enter WSL2 first:** `skypilot[aws]` does not install on native Windows, and `AwsSpotBackend` has no WSL2 fallback.
>
> ```powershell
> # Check existing distros (install Ubuntu once if missing: wsl --install -d Ubuntu)
> wsl --list --verbose
>
> # Open Ubuntu explicitly (bare `wsl` may enter `docker-desktop` if it is marked default `*`)
> wsl -d Ubuntu
> # Optional: make Ubuntu your default distro so bare `wsl` opens it
> # wsl --set-default Ubuntu
> ```
>
> If your prompt shows `/mnt/host/...#` or `-sh`, you are inside `docker-desktop`, not `Ubuntu` — run `exit` and re-enter with `wsl -d Ubuntu`.
>
> Inside Ubuntu, stay on your **single checkout** (`/mnt/<drive>/<path-to-samav>`) and isolate your Linux venv in `~/.bashrc` so WSL2 never overwrites your Windows `.venv/`:
>
> ```bash
> # One-time: add to ~/.bashrc so every Ubuntu shell uses a Linux-only venv
> echo 'export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"' >> ~/.bashrc
> source ~/.bashrc
>
> cd /mnt/<drive>/<path-to-samav>
> ```
>
> **Single-checkout rule:** Run **all** `terraform`, `samav control-plane`, and `aws_spot` commands inside **WSL2 Ubuntu** (where `uv`, `aws`, and `terraform` must be on `PATH`). Do not run `terraform` or `samav control-plane` from Windows PowerShell against this same folder, or `.terraform/` will flip between `linux_amd64` and `windows_386`.

1. Authenticate with AWS (`aws configure` or `aws sso login`) inside this shell.
2. Apply the least-privilege Spot worker IAM module (`infra/modules/compute_iam/`) to `dev`:

   ```bash
   uv run samav control-plane apply --env dev --dry-run
   uv run samav control-plane apply --env dev
   ```

   `AwsSpotBackend` resolves `aws_region`, `mlops_bucket_name`, `kms_key_arn`, and `spot_worker_role_name` automatically from Terraform outputs (no manual copy-pasting).

3. Install SkyPilot (either the full `[gpu]` extra or the standalone CLI):

   ```bash
   uv sync --frozen --extra gpu
   # Or isolated CLI only:
   # uv tool install 'skypilot[aws]'
   ```

4. Check readiness:

   ```bash
   uv run samav compute check --backend aws_spot --env dev
   ```

   > **Expected `WARN` before first managed job:** Seeing `WARN` with `Controller role 'skypilot-v1' not found` is normal. It means `sky`, Terraform outputs, and `samav-dev-spot-worker` are all ready — `check` always inspects the default `managed_job` profile, and SkyPilot only creates `skypilot-v1` on first managed-job launch. (If Terraform or the instance profile were missing, status would be `UNCONFIGURED`.) Proceed with `ephemeral_cluster` mode below unless you specifically need `managed_job`.

> **Choosing `ephemeral_cluster` vs. `managed_job` (one-time decision):**
> Default profiles use `skypilot_mode: managed_job`, which starts a lightweight `sky-jobs-controller-*` CPU VM whose IAM role (`skypilot-v1`) must have `iam:PassRole` on `samav-dev-spot-worker` (output `spot_worker_passrole_policy_arn`). There is no automated helper script to attach that policy yet. Pass `-o compute.skypilot_mode=ephemeral_cluster` to launch zero-controller `sky launch --down` jobs with no `skypilot-v1` policy setup required.

### Manual One-Time Settings Summary

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| Colab OAuth2 login | Interactive browser consent tied to your Google account | `uv tool install google-colab-cli && colab usage` |
| AWS CLI / SSO credentials | User/account IAM identity cannot be stored in repo | `aws configure` or `aws sso login` |
| `SAMAV_MLFLOW_TRACKING_URI` | Depends on whether the `dev` MLflow tunnel is running on port `5000` | Shell env or `uv run --env-file .env` (default `http://127.0.0.1:5000`; `.env` is not auto-loaded) |
| `skypilot-v1` `iam:PassRole` (optional) | External controller role created by SkyPilot on first launch | Attach Terraform output `spot_worker_passrole_policy_arn`, or use `-o compute.skypilot_mode=ephemeral_cluster` |
| Google Drive OAuth (optional) | Colab requires interactive Drive consent **per new VM session** | Off by default (`mount_gdrive_ro: false`); only pass `-o compute.mount_gdrive_ro=true` from an interactive terminal |

### Optional: MLflow Tunnel for Immediate Sync

Skip this if you pass `--skip-cloud`. If you want smoke tests and jobs to replay directly into MLflow when they finish, keep the tunnel open in a separate **WSL2 Ubuntu** terminal (on Linux/macOS, run directly):

```bash
# Terminal 1 — WSL2 Ubuntu (keep open; restart if the idle SSM session times out)
uv run samav control-plane start --env dev
uv run samav control-plane tunnel --env dev

# Terminal 2 — verify MLflow is serving before running without --skip-cloud
curl http://127.0.0.1:5000/health
```

*(One-time WSL2/Ubuntu prerequisite if `control-plane tunnel` reports `SessionManagerPlugin is not found`:)*

```bash
curl -fsSL "https://s3.amazonaws.com/session-manager-downloads/plugin/latest/ubuntu_64bit/session-manager-plugin.deb" -o /tmp/session-manager-plugin.deb
sudo dpkg -i /tmp/session-manager-plugin.deb
rm /tmp/session-manager-plugin.deb
```

If you omit `--skip-cloud` while the tunnel is closed, runs still succeed and queue locally under `data/compute/runs/<bundle_id>/run_bundle.json` for later replay with `uv run samav compute sync`.

---

## 2. Smoke Test: Colab Workloads

Run from Windows PowerShell, WSL2, Linux, or macOS.

1. **Preview the execution spec (dry-run, zero CUs):**

   ```bash
   uv run samav compute smoke --backend colab --dry-run
   ```

2. **Run the live smoke test and verify the report:**

   ```bash
   # Option A: Smoke test only (no MLflow tunnel required)
   uv run samav compute smoke --backend colab --gpu L4 --skip-cloud
   uv run samav compute verify

   # Option B: Smoke test + immediate MLflow sync (Terminal 1 tunnel must be open)
   uv run samav compute smoke --backend colab --gpu L4
   uv run samav compute verify
   ```

3. **Common variations:**
   - **HTTP 503 / `L4` capacity unavailable:** retry later or verify on `T4`:

     ```bash
     uv run samav compute smoke --backend colab --gpu T4 --skip-cloud
     uv run samav compute verify
     ```

   - **Optional read-only Google Drive cache check (interactive terminal only):**

     ```bash
     uv run samav compute smoke --backend colab --gpu T4 -o compute.mount_gdrive_ro=true --skip-cloud
     ```

     If run without a TTY, `samav` exits before calling `colab new` (0 CUs spent). In Windows Git Bash, if running `colab drivemount` manually, omit `/content/drive` or prefix `MSYS_NO_PATHCONV=1`.

> **Quiet terminal during `colab exec`:** Unlike `drivemount` (which streams interactively), `upload` and `colab exec` buffer output until completion. A quiet terminal for a few minutes after `Mounted at /content/drive` (while Python 3.12 + `[gpu]` install) is normal — check `colab sessions` or `colab usage` in another terminal if curious.

### Web UI Fallback (No `colab` CLI)

If `colab new --gpu L4` returns HTTP 503 while `colab.google.com` grants L4 runtimes in the browser, export a **self-contained** 1-cell notebook (never touches Google Drive for Desktop so accounts cannot mix).

**Recommended: `rclone` bound to your Colab account (zero manual uploads/downloads):**

One-time setup (keeps your Colab account completely separate from Google Drive for Desktop):
1. Install `rclone` (`winget install Rclone.Rclone` on Windows) and reopen your terminal.
2. Create your own Google Cloud OAuth **Desktop app** Client ID under your Colab account (avoids Google's `Error 403: rate_limit_exceeded` on rclone's shared client ID):
   - Enable **Google Drive API** on a project in Google Cloud Console.
   - Configure the OAuth consent screen (**Internal** for Workspace, or **External** + add your Colab email under **Audience → Test users** to avoid `Error 403: access_denied`).
   - Create an **OAuth client ID** of type **Desktop app** and copy the Client ID and Client Secret.
3. Run `rclone config` → `n` → name `colab_gdrive` → storage `drive` → paste your Client ID & Secret → scope `1` → sign in with your **Colab** Google account → `n` (Shared Drive) → `y` → `q`. Verify with `rclone lsd colab_gdrive:`.

```bash
# 1. Export & upload clean launcher .ipynb + samav_bootstrap.py + samav_src.tar.gz + export_manifest.json
#    (implies --sync-mode rclone, --output-mode drive, and --no-embed-source)
uv run samav compute export-notebook --name gpu-smoke --cmd "uv run --frozen --no-sync samav compute smoke --in-worker --backend colab --gpu L4 --profile colab_gpu --skip-cloud" --gpu L4 --rclone-remote colab_gdrive:

# 2. On colab.google.com: open run_<job_id>.ipynb from Google Drive, select L4 GPU, Run All.
#    Writes samav_out.tar.gz to MyDrive/samav_jobs/<job_id>/, flushes Drive, and disconnects automatically.

# 3. Pull via rclone (omit --job-id to auto-select the latest export, or pass an 8-char suffix),
#    confirm disconnected, and replay MLflow/DVC
uv run samav compute import-bundle --rclone-remote colab_gdrive: --confirm-stopped
```

**No-`rclone` fallback (manual browser upload + Files sidebar download):**

```bash
# Omit --rclone-remote (defaults to --sync-mode none, --output-mode download)
uv run samav compute export-notebook --name gpu-smoke --cmd "uv run --frozen --no-sync samav compute smoke --in-worker --backend colab --gpu L4 --profile colab_gpu --skip-cloud" --gpu L4
uv run samav compute import-bundle <path-to-samav_out.tar.gz> --manifest data/compute/exports/<job_id>/export_manifest.json --confirm-stopped
```

---

## 3. Smoke Test: AWS Spot Workloads

Run from **WSL2, Linux, or macOS** (native Windows without `sky` on `PATH` reports `unconfigured`).

### One-Time `managed_job` IAM Setup (`skypilot-v1` Controller Role)

Skip this if you only use `-o compute.skypilot_mode=ephemeral_cluster` (recommended for short dev/embedding jobs — zero controller VM, faster startup, and fewer moving parts). For multi-hour `managed_job` runs, attach the Terraform-managed PassRole policy to `skypilot-v1` once in WSL2:

```bash
POLICY_ARN=$(terraform -chdir=infra/envs/dev output -raw spot_worker_passrole_policy_arn)
aws iam attach-role-policy --role-name skypilot-v1 --policy-arn "$POLICY_ARN"

# Verify with iam:PassedToService context (the policy is least-privilege scoped to EC2)
aws iam simulate-principal-policy \
  --policy-source-arn "arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):role/skypilot-v1" \
  --action-names iam:PassRole \
  --resource-arns "$(terraform -chdir=infra/envs/dev output -raw spot_worker_role_arn)" \
  --context-entries ContextKeyName=iam:PassedToService,ContextKeyValues=ec2.amazonaws.com,ContextKeyType=string \
  --query "EvaluationResults[].EvalDecision" --output text
```

### `ephemeral_cluster` vs. `managed_job`

| Mode | Best For | Trade-off |
| :--- | :--- | :--- |
| `ephemeral_cluster` | Short jobs (1–5 min, e.g., DEAP `luna`/`reve`) | No controller VM cost/boot delay, direct logs, no `skypilot-v1` `PassRole` hop |
| `managed_job` (default) | Multi-hour training runs | Adds an On-Demand `m6i.xlarge` controller VM + automatic preemption recovery; requires `skypilot-v1` `PassRole` and benefits from bumping `L-3819A6DF` Spot quota above `4.0` vCPUs |

1. **Preview the SkyPilot config and task YAML (dry-run, zero spend):**

   ```bash
   uv run samav compute smoke --backend aws_spot --env dev --dry-run
   ```

2. **Run the live smoke test and verify the report:**

   ```bash
   # Zero-controller mode (recommended if skypilot-v1 PassRole is not attached)
   uv run samav compute smoke --backend aws_spot --env dev --gpu L4 -o compute.skypilot_mode=ephemeral_cluster --skip-cloud
   uv run samav compute verify

   # Managed-job mode (default; requires skypilot-v1 PassRole on samav-dev-spot-worker)
   uv run samav compute smoke --backend aws_spot --env dev --gpu L4
   uv run samav compute verify
   ```

   To test another GPU, pass `--gpu T4` (`g4dn.xlarge`, cheaper/wider Spot availability), `--gpu A10G` (`g5.xlarge` fallback), or `--gpu L40S` (automatically selects `heavy_gpu`, `$1.50/hr` cap). Remove `--skip-cloud` once the MLflow tunnel is open to sync immediately.

---

## 4. Submit a Simple Job: Colab

1. **Preview first (dry-run):**

   ```bash
   uv run samav compute submit --name echo-test --cmd "echo samav-ok" --backend colab --dry-run
   ```

2. **Run live:**

   ```bash
   uv run samav compute submit --name echo-test --cmd "echo samav-ok" --backend colab --skip-cloud
   ```

   Example invoking the `samav` CLI (output is captured in `data/compute/bootstrap.log`; pass `--gpu T4` if `L4` returns HTTP 503, and add `--output-path <rel-path>` when your job writes files under `data/<rel-path>/`):

   ```bash
   uv run samav compute submit \
     --name my-job \
     --cmd "uv run --frozen --no-sync samav --help" \
     --backend colab \
     --gpu L4 \
     --skip-cloud
   ```

**What to expect on Colab:**
- **Packaged source:** Allowlisted files only (`pyproject.toml`, `uv.lock`, `.python-version`, `README.md`, `dvc.yaml`, `dvc.lock`, `.dvc/config`, `configs/**/*.yaml`, `src/samav/**`, `scripts/*.py`). `data/`, `.env`, `.aws/`, `.git/`, `infra/`, and `.venv/` are excluded, so commands need self-contained or freshly generated inputs (or worker `dvc pull` on AWS Spot).
- **Command safety rules:** Allowed executables are `samav`, `uv`, `python`, `python3`, and `echo` (for `python`/`python3`, only `-m samav...` or `scripts/<name>.py`). Inline `python -c`, backticks, `$(...)`, and unquoted shell operators (`; | & < > ( )`) are rejected.
- **Returned outputs:** `data/compute/bootstrap.log`, any `--output-path` entries relative to `data/`, and any emitted `data/compute/runs/*/run_bundle.json`. If your command does not emit a `run_bundle.json`, `ColabBackend` synthesizes a fallback bundle containing `bootstrap.log` and `exit_code`.

---

## 5. Submit a Simple Job: AWS Spot

Run from **WSL2, Linux, or macOS**.

1. **Preview first (dry-run):**

   ```bash
   uv run samav compute submit --name echo-test --cmd "echo samav-ok" --backend aws_spot --env dev --dry-run
   ```

2. **Run live:**

   ```bash
   # Zero-controller mode (no skypilot-v1 PassRole required; swap --gpu L4 for --gpu T4 if Spot capacity is tight)
   uv run samav compute submit \
     --name echo-test \
     --cmd "echo samav-ok" \
     --backend aws_spot \
     --env dev \
     --gpu L4 \
     -o compute.skypilot_mode=ephemeral_cluster \
     --skip-cloud

   # Managed-job mode (default; requires skypilot-v1 PassRole)
   uv run samav compute submit \
     --name echo-test \
     --cmd "echo samav-ok" \
     --backend aws_spot \
     --env dev \
     --gpu L4 \
     --skip-cloud
   ```

**Useful options for AWS Spot jobs:**

| Flag | Purpose |
| :--- | :--- |
| `--profile heavy_gpu` / `--gpu L40S` | Select `g6e.xlarge` (`L40S`, `$1.50/hr` cap) instead of default `spot_gpu` (`L4`/`A10G`/`T4`, `$1.00/hr` cap) |
| `--region <aws-region>` | Pin a single AWS compute region (skips automatic `fallback_regions` probing). S3 SSE-KMS uploads and downloads stay pinned to your Terraform `aws_region` (`ap-south-1`). |
| `--output-path <rel-path>` | Repeatable; relative path under remote `data/` to include in `out.tar.gz` and download locally |
| `--dvc-pull <target>` | Repeatable; DVC target pulled on the worker before running `--cmd` (`aws_spot` installs `--group mlops`) |
| `--dvc-target <target>` | Repeatable; DVC target declared for local post-flight `dvc push` during `sync` |
| `--skip-dvc` | Skip DVC push during local post-flight `sync` |

**How AWS Spot differs from Colab:**
- Same secret-free source archive and safe command rules apply (no `workdir:`, no `data/`, no inline `python -c`).
- Outputs are tarred and uploaded with SSE-KMS to `s3://<mlops_bucket>/compute-runs/<bundle_id>/out.tar.gz`, then downloaded and safely extracted into your local `data/` directory (including `data/compute/bootstrap.log`).
- Unlike `ColabBackend`, `AwsSpotBackend` does **not** synthesize a fallback `run_bundle.json`. MLflow replay runs only if your job writes a `run_bundle.json` under `data/compute/runs/<bundle_id>/`.

---

## 6. Use the UI (`05 Compute Launcher`)

Page 5 of the SAMAV Workbench lets you preview specs, run smoke tests, monitor active runtimes, replay queued bundles to MLflow/DVC, and trigger emergency teardown from the browser. *(Generic custom commands via `submit` remain CLI-only — see Sections 4 and 5.)*

### Launch

```powershell
# One-time UI dependency install
uv sync --frozen --group ui

# Start the Workbench (opens in your browser)
uv run samav ui
```

Select **05 Compute Launcher** from the left navigation sidebar.

> **OS note:** Launching `samav ui` on Windows supports **Colab Pro** and **Local**. To run live **AWS Spot** actions or view live `sky` status/teardown in the UI, launch `uv run samav ui` inside **WSL2 Ubuntu** (where `sky` is on `PATH`). Note that the UI uses the profile's default `skypilot_mode: managed_job`; use the CLI (Section 3) with `-o compute.skypilot_mode=ephemeral_cluster` if `skypilot-v1` `iam:PassRole` is not attached yet.

### Quick Walkthrough

1. **Choose backend & options in the sidebar (`Smoke Test Controls`):**
   - **Compute Backend:** `Colab Pro`, `AWS Spot`, or `Local`.
   - **GPU Type:** `L4` / `T4` / `A100` (Colab), `L4` / `T4` / `A10G` / `L40S` (AWS Spot; `L40S` auto-selects `heavy_gpu`), or `CPU` (Local).
   - **Dry-run (render spec only):** On by default so clicks are zero-cost. Leave **ON** to preview generated specs and teardown commands; turn **OFF** to run live smoke tests, probe live remote runtimes, or perform live teardown.
   - **Skip cloud sync (MLflow/DVC):** Defaults to checked for `Local` and unchecked for remote backends. Check it if the MLflow tunnel (Section 1) is not running.
2. **Preview or run a smoke test:** Click **Run GPU Smoke Test**.
   - With **Dry-run ON**, the **Dry-Run Execution Spec Preview** expander opens showing the exact Colab bootstrap script or SkyPilot YAML.
   - With **Dry-run OFF**, the smoke test executes and updates the report and verdict automatically.
3. **Read the dashboard panels:**
   - **KPI cards:** `Backend / Profile`, `Budget / CU Guardrail` (Colab CU balance, AWS Spot hourly cap, or `$0.00/hr` local), `Auto-Teardown`, and `Last Smoke Verdict` (`NOT RUN`, `PASS (CUDA <amp_dtype>)`, `PASS (CPU <backend>)`, or `FAIL`).
   - **Smoke Verification Summary:** Hardware telemetry table (GPU model, VRAM, AMP dtype, matmul latency, storage check, auto-teardown verification, MLflow Run ID with a clickable link when available) plus the **Smoke Benchmark & Hardware Snapshot** chart. *(A **Backend Mismatch** warning appears if the last saved `gpu_smoke_report.json` came from a different backend.)*
   - **Active Runtimes & Queued Bundles:** Top table lists live Colab/SkyPilot runtimes (queried only when **Dry-run** is **OFF**; shows `IDLE` otherwise). Bottom table lists all local `run_bundle.json` entries with their `Sync State` and `MLflow Run ID`.
4. **Use the 3 action buttons above the KPI cards:**
   - **Refresh Status:** Clears the 30-second cache and reloads the backend check, smoke report, and runtime list.
   - **Sync Queued Bundles to MLflow/DVC:** Replays pending local bundles into MLflow/DVC (ensure the MLflow tunnel is open first).
   - **Terminate All Runtimes:** With **Dry-run ON**, prints the planned stop commands without executing. With **Dry-run OFF**, check **Confirm terminate all runtimes** first (otherwise a warning blocks accidental teardown).

---

## Common Operations & Troubleshooting

### Sync Queued Bundles to MLflow / DVC

```bash
# Terminal 1 — WSL2 Ubuntu (keep open)
uv run samav control-plane start --env dev
uv run samav control-plane tunnel --env dev

# Terminal 2 — WSL2 Ubuntu (or any shell if localhost:5000 is forwarded)
uv run samav compute sync
uv run samav compute status
```

### Monitor & Emergency Teardown

```bash
# Live Colab inspection
colab sessions
colab usage

# SAMAV status across backends
uv run samav compute status
```

```powershell
# Native Windows (Colab only; --all warns/exits 1 without sky on PATH)
uv run samav compute down --backend colab --all --dry-run
uv run samav compute down --backend colab --all
```

```bash
# WSL2 / Linux / macOS (Colab and AWS Spot)
uv run samav compute down --all --dry-run
uv run samav compute down --all
```

### Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `WARN: ... 127.0.0.1:5000 ... Connection refused` / `[WinError 10061]` | MLflow tunnel is not running (or the idle SSM session timed out) during post-flight sync; the job still succeeded and queued its bundle locally. | Pass `--skip-cloud`, or restart `uv run samav control-plane tunnel --env dev` in WSL2 Ubuntu and run `uv run samav compute sync`. |
| `RemoteDisconnected` / `curl: (52) Empty reply from server` on `127.0.0.1:5000` | The SSM tunnel is connected, but the MLflow/PostgreSQL stack on EC2 is not running or not yet deployed. | In WSL2 Ubuntu, run `uv run samav control-plane deploy-stack --env dev`, ensure the tunnel is open, verify `curl http://127.0.0.1:5000/health`, and run `uv run samav compute sync`. |
| `Backend returned HTTP 503 while allocating L4` | Transient Colab capacity limit or competing browser session. | Disconnect browser Colab tabs, retry later, or pass `--gpu T4`. |
| `timed out after ... seconds` during `colab new` | Allocation exceeded `provision_timeout_seconds` (`300s`). Best-effort `colab stop` is attempted. | Verify zero active VMs via `colab sessions` / `colab usage`; override with `-o compute.provision_timeout_seconds=600`. |
| `mount_gdrive_ro=true requires an interactive terminal` | `drive.mount()` prompts per new VM session. | Leave `mount_gdrive_ro: false` for unattended runs, or run interactively. |
| `ValueError: Mountpoint must be in a directory that exists` | Manual `colab drivemount -s <id> /content/drive` in Windows Git Bash rewrote the path via MSYS. | Omit `/content/drive` or prefix `MSYS_NO_PATHCONV=1`. |
| `Download failed: ... /tmp/samav_out.tar.gz` | Remote bootstrap script failed before writing the output tarball. | Check `~/.config/colab-cli/history/<session>.jsonl` (Windows: `%USERPROFILE%\.config\colab-cli\history\`) and `colab.log`. |
| `Backend initialization required` / `Backend configuration block has changed` | Windows and WSL2 both ran `terraform` / `samav control-plane` against the same checkout, overwriting `infra/envs/dev/.terraform/`. | Run all `terraform` and `samav control-plane` commands from **WSL2 Ubuntu** only. Re-run `uv run samav control-plane apply --env dev` (or `terraform init -reconfigure`) inside WSL2 Ubuntu to restore `.terraform/`. |
| `InsufficientInstanceCapacity` on AWS Spot | No spare Spot GPU capacity in the current region/AZs (`$0` spent; S3 `404` and missing report are follow-on effects). | Try `--gpu T4` (`g4dn.xlarge`), retry off-peak, or pass `-o compute.spot_retry_until_up=true`. Check `L-3819A6DF` G/VT Spot quota before requesting another region. |
| `Drive credentials could not be propagated (HTTP 400)` | Browser approved Drive OAuth under a different Google account than `colab whoami`, or left granular Drive scopes unchecked. | Confirm `colab whoami`, open the printed OAuth URL in a browser signed into that exact account, and allow all requested Drive scopes. |
| `failed to remove file ...\.venv\lib64: Access is denied` (Windows) | `uv` ran in WSL2 without `UV_PROJECT_ENVIRONMENT` set, leaving a WSL symlink inside Windows `.venv/`. | Ensure `UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"` is in WSL2 `~/.bashrc`, then run `wsl -d Ubuntu -- rm -rf /mnt/<drive>/<path>/.venv` and `uv sync --frozen` on Windows. |
| `sky status` returns `BrokenProcessPool` | Stale/broken SkyPilot local API server process pool (e.g., after an earlier server inherited a deleted temp config path). | Run `uv run sky api stop && uv run sky status` in WSL2 Ubuntu (`AwsSpotBackend` now passes `--config` instead of `SKYPILOT_CONFIG` to prevent this). |
| Bare `sky` launches *Beneath a Steel Sky* game (Ubuntu) | `/usr/games/sky` from Debian package `beneath-a-steel-sky` shadows SkyPilot outside the venv. | Always run `uv run sky ...`, or remove the game: `sudo apt remove --purge -y beneath-a-steel-sky && hash -r`. |
| `OSError: [Errno 18] Invalid cross-device link` (`managed_job` on WSL2) | SkyPilot staged local `file_mounts` across `/tmp` (`tmpfs`) and `~/.sky` (`ext4`). | Fixed automatically in `AwsSpotBackend` (stages under `~/.cache/samav/tmp` and sets `sky_env["TMPDIR"]`). |
| `Controller role 'skypilot-v1' lacks iam:PassRole` (even after attaching policy) | `simulate_principal_policy` returned `implicitDeny` without `iam:PassedToService=ec2.amazonaws.com` context. | Fixed in `src/samav/cloud/aws_adapter.py`; confirm with the `--context-entries` command in Section 3 above. |
| `MaxSpotInstanceCountExceeded` on AWS Spot | Account G/VT Spot quota (`L-3819A6DF`) is `4.0` vCPUs (`1x` `g4dn`/`g5`/`g6.xlarge`), or a terminated worker left an `active` Spot request. | Check `aws ec2 describe-spot-instance-requests --region <r> --filters Name=state,Values=open,active`, cancel stale requests with `aws ec2 cancel-spot-instance-requests`, or request a quota increase to `8+` vCPUs. |
| `ERROR: /tmp/samav_work is not a git repository` during worker `dvc pull` | Clean source tarball excludes `.git/` and `.dvc/config.local` (placeholder bucket in `.dvc/config`). | Fixed in `runtime.py` (`dvc.lock` allowlisted) and `aws_spot.py` (sets `core.no_scm true`, `core.remote`, `url`, `sse`, `sse_kms_key_id` locally from `SAMAV_MLOPS_BUCKET` / `SAMAV_KMS_KEY_ARN`). |
| `rclone` OAuth `Error 403: rate_limit_exceeded` / `access_denied` | Shared default rclone OAuth app is rate-limited, or custom External app lacks your Colab email under Test users. | Create a Desktop OAuth Client ID under your Colab account, enable Google Drive API, and add your Colab email under **Audience → Test users** (see Section 2 Web UI Fallback). |

---

## Appendix: Architecture & Reference

### Compute Profiles (`configs/compute/`)

| Profile | `backend` | `gpu_type` | `skypilot_mode` | `any_of` Instances | `max_hourly_cost_usd` | `max_runtime_minutes` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `colab_gpu.yaml` (default) | `colab` | `L4` | `null` | `[]` | `0.0` | `120` |
| `spot_gpu.yaml` | `aws_spot` | `L4` | `managed_job` | `g6.xlarge` (`L4:1`), `g5.xlarge` (`A10G:1`), `g4dn.xlarge` (`T4:1`) | `1.00` | `240` |
| `heavy_gpu.yaml` | `aws_spot` | `L40S` | `managed_job` | `g6e.xlarge` (`L40S:1`) | `1.50` | `360` |

Both AWS Spot profiles probe `fallback_regions: [ap-south-1, us-east-1, eu-west-1]` automatically using EC2 Spot placement scores (picking the highest-scoring price-eligible region, breaking ties in that order). In `ephemeral_cluster` mode, `InsufficientInstanceCapacity` automatically retries the next ranked region. Pass `--region <aws-region>` on `check`, `smoke`, or `submit` to pin a single compute region; S3/KMS reads and writes always stay pinned to Terraform `aws_region`.

Shared bounds: `auto_stop_on_exit: true`, `autostop_idle_minutes: 10`, `down: true`, `matmul_size: 4096`, `compute_subdir: compute`, `mlflow_experiment_name: samav-compute`, `max_bundle_bytes: 52428800`, `max_report_bytes: 1048576`, `max_tar_members: 2048`, `max_queued_bundles: 256`, `allowed_executables: [samav, uv, python, python3, echo]`, `provision_timeout_seconds: 300`, `teardown_timeout_seconds: 60`, `exec_grace_timeout_seconds: 120`.

### Key Paths & Environment Variables

- Local artifacts (under `SAMAV_DATA_DIR`, default `./data`): `data/compute/gpu_smoke_report.json`, `data/compute/runs/<bundle_id>/run_bundle.json`, `data/compute/bootstrap.log`, lockfiles `.compute.lock` and `.compute_sync.lock`.
- Remote worker scratch paths: `/tmp/samav_src.tar.gz`, `/tmp/samav_work`, `/tmp/samav_out.tar.gz` (plus `/tmp/samav_bootstrap.py` and `/tmp/samav_cache_ro` on Colab).
- AWS Spot S3 keys: `compute-runs/<bundle_id>/out.tar.gz` and HEAD probe `compute-runs/_probe`.
- Key env vars:
  - `SAMAV_SKIP_CLOUD` (`1`/`true`/`yes`): skips cloud/MLflow sync and hard-blocks `mlflow_run()`. Always set to `"1"` on remote workers.
  - `SAMAV_MLFLOW_TRACKING_URI` (default `http://127.0.0.1:5000`), `SAMAV_DATA_DIR` (default `./data`), `SAMAV_SEED` (default `42`), `SAMAV_GIT_SHA` (auto-exported to remote workers if valid hex SHA), `SAMAV_ENV` (default `dev`; `--env` CLI flag defaults to `"dev"` independently).
  - Worker-only exports: `SAMAV_COLAB_CACHE_RO` (`/tmp/samav_cache_ro` on Colab); `SAMAV_MLOPS_BUCKET`, `SAMAV_KMS_KEY_ARN`, `SAMAV_AWS_REGION`, and `SAMAV_BUNDLE_ID` (on AWS Spot).

### CLI Subcommands (`uv run samav compute`)

| Subcommand | Purpose | Exit Code `0` | Exit Code `1` |
| :--- | :--- | :--- | :--- |
| `check` | Check backend CLI, OAuth/IAM, CU balance, Spot prices | Report rendered | `SamavError` |
| `smoke` | Run GPU/local smoke benchmark | Dry-run or passing smoke | Failure or `SamavError` |
| `verify` | Read-only validation of `gpu_smoke_report.json` | Passed (CUDA required unless `--allow-cpu`) | Failed or `SamavError` |
| `submit` | Run an allowlisted command on a backend | Dry-run or exit `0` | Non-zero exit or error |
| `sync` | Replay pending `RunBundle`s to MLflow / DVC | Zero failed bundles | Any failed bundle or `SamavError` |
| `status` | List active runtimes and pending local bundles | Report rendered | `SamavError` |
| `down` | Stop Colab sessions / SkyPilot jobs & clusters | Dry-run or clean teardown | Remaining IDs, warnings, or `SamavError` |

All subcommands support `--format text|json`.

### Key Modules & Verification

- **Compute package:** `src/samav/compute/{base,runtime,sync,local,colab,aws_spot,router,smoke}.py` (isolated from `hydra`, `boto3`, `mlflow`, `sky`, `streamlit`, `plotly`, and `typer`; optional `torch` is loaded lazily).
- **CLI & UI:** `src/samav/cli/compute.py`, `src/samav/ui/pages/05_compute_launcher.py`.
- **Infrastructure:** `infra/modules/compute_iam/` wired into `infra/envs/{dev,qa,prod}/`.
- **Test & verification record:** See [`.sdlc/test_results/P1-S07.md`](../.sdlc/test_results/P1-S07.md) (offline suites; live cloud execution is manual).

### Known Limitations

- **Per-session Drive OAuth:** `google-colab-cli` requires interactive Google Drive consent per new VM, so `mount_gdrive_ro` defaults to `false`. Unattended datasets (`P1-S08+`) should use `colab upload` or presigned URLs.
- **Colab Drive read-only semantics:** `/content/drive` mounts read-write via FUSE; immutability is enforced by convention plus `chmod 0o555/0o444` staging in `/tmp/samav_cache_ro` (up to `4 GiB`). As `uid=0`, `CAP_DAC_OVERRIDE` bypasses write-rejection probes, so the smoke check verifies zero write mode bits and emits a warning.
- **No WSL2 fallback for `sky`:** `AwsSpotBackend` requires `sky` on `PATH` (WSL2, Linux, or macOS).
- **Deferred scope:** Dataset caching (`P1-S08`), foundation model embeddings (`P1-S08`/`P1-S09`/`P1-S13`), multi-node training, scheduled orchestration, and applying `qa`/`prod` IAM stacks.
