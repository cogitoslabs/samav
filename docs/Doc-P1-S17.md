# P1-S17 — Automated Gate 1 Check & `@champion` Teacher Freeze

## Overview & Glossary

**P1-S17** (Release **R1.3**) is the final exit gate of **SAMAV Phase 1**. Instead of recomputing bootstrap replicates or linear probes, it runs a pure-Python/NumPy/PyArrow aggregator (`src/samav/eval/gate1.py` and `src/samav/eval/_gate1_lineage.py`) with zero imports from `torch`, `safetensors`, `scipy`, `sklearn`, `pandas`, or `mlflow`.

It collects the verified Phase 1 evidence across **DEAP** paired bootstrap CI & concordance (**P1-S12** / **P1-S13**), **DENS** native evaluation (**P1-S15** Track A), zero-shot `DEAP -> DENS` cross-dataset transfer (**P1-S15** Track B), and trial-disjoint subject-identity linear probe audits (**P1-S16**), enforces exact **DEAP + DENS cross-story SHA-256 lineage parity**, verifies every referenced `.safetensors` fold checkpoint header/shape and Parquet digest, and writes a two-file **Teacher Freeze Bundle** under `data/[synthetic/]registry/teacher_champion/`:

1. **`champion_manifest.json`** — Immutable Phase 2 handoff manifest (`ChampionTeacherManifest`) pinning `deap_data_dir`-relative POSIX paths, SHA-256 digests, model dimensions, and encoder provenance for every artifact required by Phase 2 Student distillation.
2. **`gate1_report.json`** — Unified 6-item Gate 1 Go/No-Go report (`Gate1Report`) pinning `champion_manifest_sha256` (a strict 1-way hash DAG with no circular reference), lineage parity diagnostics, bundle status, and optional MLflow Model Registry metadata.

When Gate 1 passes on real data with `--freeze` and remote tracking enabled (no `--skip-cloud`), P1-S17 registers the bundle under **`samav-teacher-deap`** and binds the **`@champion`** alias in the **MLflow 3.x Model Registry** using a 3-phase commit-before-alias protocol. Results are inspected via `samav eval gate1` / `samav eval verify-gate1` and **SAMAV Workbench Page 15 (`15_gate1_freeze.py`)**.

### Glossary

| Term | Plain-Language Meaning |
| :--- | :--- |
| **`@champion`** | MLflow 3.x Model Registry alias assigned exclusively to a verified, passing, non-synthetic Phase 1 Teacher bundle approved for Phase 2 Student distillation. |
| **1-Way Hash DAG** | Cryptographic reference chain `upstream files -> champion_manifest.json -> gate1_report.json`. `gate1_report.json` records `champion_manifest_sha256`; `champion_manifest.json` never points back to `gate1_report.json`. |
| **Manifest Pointer Freeze** | `champion_manifest.json` freezes SHA-256 digests, safe relative paths, and F32 `.safetensors` tensor-shape metadata rather than duplicating checkpoint or latent blobs. Blob archival relies on DVC (`dvc push` + Git release tag). |
| **R1.2-Parity Comparison** | Evaluates both `multimodal` and `full_multimodal` on the identical 24 R1.2 reference bootstrap slices (`vs eeg_only_teacher` and `vs multimodal_classical`) plus candidate concordance; the 12 `full_multimodal vs multimodal_teacher` slices are reported as `marginal_eda_lift_summary`. |
| **`auto` Candidate Selection** | Ranks available DEAP candidates by `(deap_primary_eval_passed, mean_gated_primary_metric)` across the unique gated `(protocol, checkpoint_type, target)` cells. Selects `full_multimodal` only when it strictly beats `multimodal` by `> metric_verify_atol` (`1e-9`), preferring `multimodal` on ties or when `full_multimodal` is absent. A present-but-corrupt `full_multimodal` directory fails fast. |
| **`status="champion"` vs `"diagnostic_only"`** | Bundles are stamped `"champion"` **only** when `gate1_overall_passed == True`, `is_synthetic == False`, and `passed == True`. All synthetic or failed-gate runs are stamped `"diagnostic_only"` and can never receive `@champion`. |
| **3-Phase Commit-Before-Alias** | (1) Stage, 4-gate-verify, and atomically swap local bundle into `registry_dir`; (2) open MLflow run, upload `champion_manifest.json` to `champion_bundle`, and create the model version; (3) bind `@champion` alias last, atomically rewrite `gate1_report.json`, re-verify all 4 gates, and upload `gate1_report.json`. |
| **Zero-Manual-Lookup** | Upstream paths, config hashes, lineage digests, encoder IDs, and MLflow tracking settings resolve automatically from Hydra configs, upstream audit JSONs, and overrides. |

### Mode & Run-Type Comparison

| Run Mode | `data/` Root Default | Bundle `status` Allowed | MLflow Behavior | Default Exit Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Check only (no `--freeze`)** | `data/registry/teacher_champion/` | `"champion"` if real + passing; else `"diagnostic_only"` | Non-fatal tracking run (`samav-eval`, **no** Model Registry version/alias) unless `--skip-cloud` | `0` when 4-gate integrity passes (`--fail-on-gate` exits `1` if `gate1_overall_passed == False`) |
| **Live Freeze (`--freeze`)** | `data/registry/teacher_champion/` | `"champion"` for `@champion` promotion (on a failing real gate, Phase 1 still writes a local `status="diagnostic_only"` bundle before exiting `1` unless `--allow-diagnostic-freeze`) | Registers `samav-teacher-deap` and binds `@champion` (fails `exit 1` on tracking error); skipped with warning if `--skip-cloud` | `0` only if integrity **and** `gate1_overall_passed` pass (`1` otherwise, unless `--allow-diagnostic-freeze`) |
| **Synthetic CI (`--synthetic`)** | `data/synthetic/registry/teacher_champion/` | Always `"diagnostic_only"` | `@champion` hard-blocked; optional non-fatal tracking skipped via `--skip-cloud` | `0` when 4-gate integrity passes (`--fail-on-gate` exits `1` if `gate1_overall_passed == False`) |
| **DVC Stage (`gate1_freeze`)** | `data/registry/teacher_champion/` | Same as Check only | Always runs `--skip-cloud --skip-dvc` | Same as Check only |

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **Upstream Phase 1 artifacts** | P1-S17 is a read-only aggregator consuming verified outputs from `P1-S11`–`P1-S16` (DEAP eval, DEAP Teacher audits/checkpoints, DENS native eval, `DEAP -> DENS` transfer, and DEAP/DENS identity probes). | Run the upstream stages locally or via `dvc repro` (see [Doc-P1-S15.md](Doc-P1-S15.md) and [Doc-P1-S16.md](Doc-P1-S16.md)), or run the synthetic smoke prerequisites in `.github/workflows/ci.yml`. |
| **AWS credentials / SSO session** *(real MLflow promotion only)* | User-specific IAM identity; only needed when logging or promoting `@champion` to a remote MLflow server. | Authenticate via `aws sso login` (or IAM env vars) before omitting `--skip-cloud`. Use `--skip-cloud` or `SAMAV_SKIP_CLOUD=1` for offline runs. |
| **MLflow tracking URI / server** *(real MLflow promotion only)* | Environment-specific remote endpoint or local SQLite URI. | Configured via Hydra `tracking.*` config (`configs/tracking/mlflow.yaml`, env vars below) or CLI override `-o tracking.tracking_uri=...`. |
| **Offline policy** (`SAMAV_SKIP_CLOUD`) | Operator choice to disable all remote MLflow calls globally without passing `--skip-cloud` per command. | Export `SAMAV_SKIP_CLOUD=1` in your shell, or pass `--skip-cloud`. |

### OS & Shell Prerequisites

- **Python:** `>= 3.12, < 3.13` managed by `uv >= 0.11.25`.
- **Single-command locked sync** (combine every required `--group` flag in **one** command so exact `uv sync --frozen` never uninstalls previously synced groups):

  ```powershell
  # PowerShell 5.1 (Windows) — add --group biosignal if also running ECG baselines
  uv sync --frozen --group dev --group ui --group mlops
  ```

  ```bash
  # bash (Linux / macOS / WSL2)
  uv sync --frozen --group dev --group ui --group mlops
  ```

- **Do not share `.venv/` or `.terraform/` across Windows and WSL2/Linux** — keep separate environments per OS.
- **PowerShell 5.1 note:** Do not use `&&` or `||`. In interactive shells, run commands one per line without appending `exit $LASTEXITCODE` (which closes your terminal tab on failure). Only check `if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }` inside standalone `.ps1` scripts.
- **Windows symlink note:** Earlier repository suites (`test_cross_dataset_transfer.py`, `test_eval_verifier.py`, etc.) call `pytest.skip(...)` cleanly for real OS symlink tests on unprivileged Windows hosts, whereas P1-S17's `tests/test_gate1_freeze.py::test_symlink_registry_dir_rejected` mocks `Path.is_symlink` and runs deterministically on all OSes without skipping. Runtime symlink guards remain enforced on every read, lock, and write path.

### Workflow 1: Pre-Flight Dry-Run, Real Gate 1 Freeze & MLflow `@champion` Promotion

Always start with `--dry-run` (validates upstream audits, trainer parity, lineage, and expected checkpoint count without creating `registry_dir`).

```powershell
# PowerShell 5.1 (interactive: one command per line)
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --dry-run
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --dry-run --format json

# Evaluate, freeze locally, and promote @champion in MLflow (requires passing Gate 1 + reachable MLflow)
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --freeze --fail-on-gate

# Read-only 4-gate verification (re-checks SHA-256 digests, F32 .safetensors headers, and lineage parity)
uv run samav eval verify-gate1 --expected-trainer torch --format text
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --dry-run && \
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --dry-run --format json && \
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --freeze --fail-on-gate && \
uv run samav eval verify-gate1 --expected-trainer torch --format text
```

To materialize a local diagnostic bundle when Gate 1 has not yet passed (never registers `@champion`):

```powershell
# PowerShell 5.1
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --freeze --allow-diagnostic-freeze --skip-cloud --skip-dvc
```

```bash
# bash
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --freeze --allow-diagnostic-freeze --skip-cloud --skip-dvc
```

### Workflow 2: Offline Synthetic Multi-Root Smoke (Zero GPU / AWS / MLflow)

Matches `.github/workflows/ci.yml`, where synthetic DEAP artifacts reside under `data/synthetic/` and synthetic DENS, `deap_to_dens` transfer, and DENS identity-probe artifacts live under a separate temp directory (`SMOKE_TMP_DIR`). Generate the full synthetic upstream prerequisite chain first (see `.github/workflows/ci.yml` lines 57–191 for both DEAP and DENS steps; note that [Doc-P1-S16.md](Doc-P1-S16.md#workflow-2-offline-synthetic-smoke-zero-gpu--aws--mlflow) writes synthetic DENS artifacts under `data/synthetic/` rather than `$SMOKE_TMP_DIR` and omits `deap_to_dens` transfer, so using it requires passing `--dens-data-dir data` and running synthetic `samav eval transfer` first).

```powershell
# PowerShell 5.1
$SMOKE_TMP_DIR = Join-Path $env:TEMP "samav-gate1-smoke"
uv run samav eval gate1 --candidate-mode auto --expected-trainer mock --synthetic --deap-data-dir data --dens-data-dir $SMOKE_TMP_DIR --transfer-dir "$SMOKE_TMP_DIR/synthetic/eval/transfer/deap_to_dens" --registry-dir "$SMOKE_TMP_DIR/synthetic/registry/teacher_champion" --dry-run --skip-cloud --skip-dvc --format json
uv run samav eval gate1 --candidate-mode auto --expected-trainer mock --synthetic --deap-data-dir data --dens-data-dir $SMOKE_TMP_DIR --transfer-dir "$SMOKE_TMP_DIR/synthetic/eval/transfer/deap_to_dens" --registry-dir "$SMOKE_TMP_DIR/synthetic/registry/teacher_champion" --skip-cloud --skip-dvc
uv run samav eval verify-gate1 --expected-trainer mock --synthetic --deap-data-dir data --dens-data-dir $SMOKE_TMP_DIR --transfer-dir "$SMOKE_TMP_DIR/synthetic/eval/transfer/deap_to_dens" --registry-dir "$SMOKE_TMP_DIR/synthetic/registry/teacher_champion" --skip-dvc --format json
```

```bash
# bash (Linux / macOS / WSL2)
SMOKE_TMP_DIR="$(mktemp -d)"
uv run samav eval gate1 --candidate-mode auto --expected-trainer mock --synthetic \
  --deap-data-dir data --dens-data-dir "${SMOKE_TMP_DIR}" \
  --transfer-dir "${SMOKE_TMP_DIR}/synthetic/eval/transfer/deap_to_dens" \
  --registry-dir "${SMOKE_TMP_DIR}/synthetic/registry/teacher_champion" \
  --dry-run --skip-cloud --skip-dvc --format json && \
uv run samav eval gate1 --candidate-mode auto --expected-trainer mock --synthetic \
  --deap-data-dir data --dens-data-dir "${SMOKE_TMP_DIR}" \
  --transfer-dir "${SMOKE_TMP_DIR}/synthetic/eval/transfer/deap_to_dens" \
  --registry-dir "${SMOKE_TMP_DIR}/synthetic/registry/teacher_champion" \
  --skip-cloud --skip-dvc && \
uv run samav eval verify-gate1 --expected-trainer mock --synthetic \
  --deap-data-dir data --dens-data-dir "${SMOKE_TMP_DIR}" \
  --transfer-dir "${SMOKE_TMP_DIR}/synthetic/eval/transfer/deap_to_dens" \
  --registry-dir "${SMOKE_TMP_DIR}/synthetic/registry/teacher_champion" \
  --skip-dvc --format json
```

### Workflow 3: DVC Stage (`gate1_freeze`)

The final Phase 1 stage in `dvc.yaml` runs `uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --skip-cloud --skip-dvc` and tracks `outs: [data/registry/teacher_champion]`.

```powershell
# PowerShell 5.1
uv run dvc dag
uv run dvc repro gate1_freeze
```

```bash
# bash
uv run dvc dag && uv run dvc repro gate1_freeze
```

### SAMAV Workbench UI — Page 15 (`15_gate1_freeze.py`)

**Launch** (blocks the terminal in the foreground; press `Ctrl+C` to stop):

```powershell
# Terminal 1 (PowerShell 5.1)
uv run samav ui
```

```bash
# Terminal 1 (bash)
uv run samav ui
```

Select **15 Gate 1 Freeze** in the left navigation bar.

- **OS / Mode Limits:** Runs locally with zero `torch`, `safetensors`, `mlflow`, `hydra`, or `typer` imports in the helper module; uses `lstat()`-based `StatToken` caching (`max_entries=16`) over `champion_manifest.json`, `gate1_report.json`, and the 6 upstream audit JSONs. Uses the repo's default `data_dir` (multi-root `--deap-data-dir` / `--dens-data-dir` / `--transfer-dir` / `--registry-dir` overrides are CLI-only).
- **Sidebar Controls (`g1_*` session-state keys):**
  - **Synthetic mode** (`g1_synthetic`, default `True`) — Switches between `data/synthetic/registry/teacher_champion` and `data/registry/teacher_champion`.
  - **Candidate mode** (`g1_candidate_mode`, default `"auto"`, options: `["auto", "full_multimodal", "multimodal"]`).
  - **Context-switch reset:** Changing `(Synthetic mode, Candidate mode)` automatically clears stale `g1_last_error`, `g1_last_warning`, and `g1_last_banner` messages.
  - **Force recompute** (`g1_force`, default `False`) — Bypasses cache hit on run.
  - **Skip cloud (offline local freeze)** (`g1_skip_cloud`, default `True`) — Forced `True` and disabled when `Synthetic mode` is on or `SAMAV_SKIP_CLOUD=1`.
  - **Register `@champion` in MLflow** (`g1_promote_champion`, default `False`) — Disabled whenever `Synthetic mode` or `Skip cloud` is active; resets to `False` automatically when locked.
  - **Run Gate 1 Check** (`g1_run_btn`, primary button) — Calls `run_gate1_pipeline(..., allow_diagnostic_freeze=not promote_champion, skip_dvc=True)`. Disabled while `g1_is_running` is `True`.
- **View States, KPIs & Tables:**
  - **`"missing"`:** Info banner with copyable `uv run samav eval gate1 ...` command and live **Upstream Phase 1 audit readiness** table covering all 6 upstream audits (`DEAP Eval (multimodal)`, `DEAP Eval (full_multimodal)`, `DENS Native Eval (multimodal)`, `DEAP -> DENS Transfer`, `DEAP Identity Probe`, `DENS Identity Probe`).
  - **`"error"`:** Explicit `st.error` banner surfacing corrupt JSON, symlinked paths, incomplete 1-file bundles, `champion_manifest_sha256` mismatch, `is_synthetic` mismatch, or `passed=False`, plus the copyable CLI command.
  - **`"ok"`:**
    - Top banner: green `GATE 1 PASSED — @CHAMPION FROZEN FOR PHASE 2` (`status == "champion"`), yellow `GATE 1 PASSED (SYNTHETIC) — DIAGNOSTIC ONLY (NOT PROMOTED TO @CHAMPION)`, or red `GATE 1 BLOCKED — DIAGNOSTIC ONLY`.
    - 5 KPI cards: **Champion Mode**, **Required Checks**, **DEAP Mean AUROC**, **Bundle Status**, and **MLflow `@champion`** (`v<N> @champion` or `not registered`).
    - **Gate 1 checklist** table (`Check`, `Required`, `Integrity`, `Gate Verdict`, `Metric`, `Detail`, `Caveats`, `Audit SHA-256`).
    - **Cross-story lineage SHA-256 parity** metrics (`Lineage Parity`, `DEAP manifest SHA-256`, `DENS manifest SHA-256`) plus individual `st.error` lines if any `lineage_errors` exist.
    - Collapsible **Frozen Phase 2 bundle digests & checkpoints** expander (`git_sha`, `trainer`, `latent_dim/proj_dim`, `param_count`, `champion_manifest.json` and `teacher_latents.parquet` SHA-256 digests, **Modalities** table, and **Fold checkpoints** table).
    - Collapsible **Upstream audit readiness** expander.
- **CLI-only flags (not exposed in Page 15):** `--expected-trainer`, `--allow-diagnostic-freeze`, `--fail-on-gate`, `--dry-run`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--deap-data-dir`, `--dens-data-dir`, `--transfer-dir`, `--registry-dir`, `--config-dir`, `-o/--override`, and `--format`.

---

## Common Operations & Troubleshooting

### Day-2 Commands

```powershell
# PowerShell 5.1
# Re-verify an existing bundle without recomputing or querying DVC
uv run samav eval verify-gate1 --expected-trainer torch --skip-dvc --format json

# Retry MLflow @champion promotion on an already-passing local real bundle (no duplicate version if already @champion)
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --freeze

# Force full regeneration bypassing cache hit
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --force --skip-cloud --skip-dvc

# Tighten DENS native evaluation into a required gate via Hydra override
uv run samav eval gate1 --candidate-mode auto --dry-run -o eval.gate1_require_dens_native=true
```

```bash
# bash
uv run samav eval verify-gate1 --expected-trainer torch --skip-dvc --format json
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --freeze
uv run samav eval gate1 --candidate-mode auto --expected-trainer torch --force --skip-cloud --skip-dvc
uv run samav eval gate1 --candidate-mode auto --dry-run -o eval.gate1_require_dens_native=true
```

### Troubleshooting

| Symptom / Exact Source String | Cause | Fix |
| :--- | :--- | :--- |
| `WARN: --freeze requested with skip_cloud=True; local bundle written without MLflow @champion registration` | `--freeze` was combined with `--skip-cloud` (or `SAMAV_SKIP_CLOUD=1`) on real data. | Re-run with `--freeze` and remote MLflow reachable (without `--skip-cloud` and unset `SAMAV_SKIP_CLOUD`); the cached passing bundle promotes cleanly and clears this stale warning. |
| `Refusing @champion promotion because SAMAV_SKIP_CLOUD=1 is set in the environment` | `SAMAV_SKIP_CLOUD` is truthy (`1`/`true`/`yes`) when `register_champion_teacher()` is called. | Unset `SAMAV_SKIP_CLOUD` in your shell before running live `--freeze`. |
| `Refusing @champion promotion on synthetic data` or `Synthetic bundles are forbidden from carrying status='champion'` | Attempted `@champion` promotion or `status="champion"` with `--synthetic`. | Only real, non-synthetic passing bundles can carry `status="champion"` or `@champion`. |
| `Refusing @champion promotion when Gate 1 has not passed` or `mlflow_alias='champion' is forbidden unless status == 'champion'` | One or more required checks or lineage parity checks failed. | Inspect the **Gate 1 Checklist** and `lineage_errors`; resolve failing upstream audits before retrying `--freeze`. |
| `Missing required DEAP multimodal eval directory: ...` / `Missing required DENS native eval audit: ...` / `Missing required DEAP -> DENS transfer audit: ...` | Upstream P1-S12/S13/S15/S16 audit has not been run yet (or wrong root passed). | Run the missing upstream stage (or pass `--deap-data-dir`, `--dens-data-dir`, `--transfer-dir`). On Page 15, check the **Upstream Phase 1 audit readiness** table. |
| `No DEAP candidate eval artifacts found (neither multimodal nor full_multimodal)` | Neither DEAP eval directory exists under `<deap_data_dir>/[synthetic/]eval/deap/`. | Run `samav eval run deap` first (or verify `--deap-data-dir` and `--synthetic`). |
| `deap/full_multimodal eval integrity check failed (passed=False): ...` (even under `--candidate-mode auto`) | `full_multimodal` exists on disk but failed integrity or was tampered with; `"auto"` never silently falls back past a corrupt directory. | Re-run `samav eval run deap --candidate-mode full_multimodal` (or remove the stale corrupt directory only after confirming it is obsolete). |
| `Trainer mismatch for deap/<mode>: expected 'torch', got 'mock'` | `--expected-trainer` does not match upstream `teacher_audit.json`. | Use `--expected-trainer mock` for synthetic/mock runs, or retrain real teachers with `--trainer torch`. |
| `<N> lineage mismatch(es): ...` (`lineage_parity_passed=False`) | Drifted `manifest_sha256`, `split_sha256_by_protocol`, `teacher_audit.json` SHA-256, `oof_sha256`, `latents_sha256`, `trainer`, or DENS `embedding_audit_sha256` across stories. | Re-run downstream audits that point at older upstream artifacts so all audits share one consistent DAG (note `lineage_errors` is capped at 64 entries with `"... (+N more lineage errors)"`). |
| `Frozen artifact SHA-256 mismatch for <label> (...): expected ..., got ...` | Referenced Parquet, audit JSON, or `.safetensors` file changed or was truncated after Teacher training. | Restore the original artifact via `dvc checkout` / `dvc pull`, or retrain and re-run upstream audits cleanly. |
| `Refusing non-.safetensors checkpoint for ...` | Checkpoint path does not end with `.safetensors` (`.pt`/`.pth`/`.pkl` rejected). | Only safetensors F32 checkpoints written by SAMAV Teacher training are permitted. |
| `Cumulative Gate 1 verification byte budget exceeded at <label>: ... > ... bytes` | Total bytes hashed across all referenced parquets, audits, and checkpoints exceeded `gate1_max_referenced_checkpoints * transfer_max_checkpoint_bytes + n_parquets * max_parquet_bytes + n_audits * max_audit_json_bytes`. | Raise `-o eval.gate1_max_referenced_checkpoints=...` or `-o eval.transfer_max_checkpoint_bytes=...` only if legitimate model sizes grew. |
| `Gate 1 unexpected orphan files in registry_dir: [...]` | Extra file placed inside `data/[synthetic/]registry/teacher_champion/`. | Remove unexpected files (only `champion_manifest.json` and `gate1_report.json` are allowed) and re-run `verify-gate1`. |
| `Refusing symlink directory for ...` / `Refusing symlink for ...` | Symlink detected in `registry_dir`, its parent, or any upstream input path. | Replace symlink with a real directory/file under the trusted data root. |
| `MLflow tracking skipped/failed (non-fatal): ...` | `freeze=False` run could not reach MLflow; local bundle was still written and verified. | Expected when offline without `--skip-cloud`. Start/reach MLflow or pass `--skip-cloud` to silence the warning. |
| Quiet waiting on lock / `Removed stale Gate 1 crash-residue entry: .tmp_gate1_*` | Another Gate 1 process holds sibling lock `.<registry_dir_name>.gate1.lock`, or a prior crash left a `.tmp_gate1_*` / `.bak_gate1_*` dir. | Wait for the active process to finish (defaults from `configs/normalization/default.yaml`: lock timeout `30 s`, stale TTL `3600 s`; falls back to `configs/splits/default.yaml` `10 s` / `3600 s`, or `30 s` / `600 s` only if both sections are `None`). Stale crash residue older than TTL is swept automatically on next lock acquisition. |

---

## Appendix: Architecture & Reference

### Configuration Profile (`configs/eval/gate1.yaml`)

Inherits `/eval/default@_here_` (`mlflow_experiment_name: samav-eval`, `primary_metric: auroc`, `metric_verify_atol: 1.0e-9`, `max_parquet_bytes: 67108864`, `max_audit_json_bytes: 4194304`). All 12 `gate1_*` fields on `EvalConfig` (`src/samav/config/schema.py`) are excluded from `compute_eval_config_hash()` so existing `P1-S12`–`P1-S16` cache hashes remain bit-identical, and hashed separately by `compute_gate1_config_hash()`.

| Field | Default | Bounds / Rule |
| :--- | :--- | :--- |
| `gate1_subdir` | `registry/teacher_champion` | Safe relative POSIX path; must differ from `synthetic_gate1_subdir` |
| `synthetic_gate1_subdir` | `synthetic/registry/teacher_champion` | Safe relative POSIX path |
| `gate1_candidate_mode` | `auto` | `auto \| multimodal \| full_multimodal` |
| `gate1_deap_use_r12_equiv_for_full_mm` | `true` | Evaluate `full_multimodal` on 24 R1.2 slices; report EDA lift separately |
| `gate1_require_deap_eval` | `true` | Required Gate 1 check (`deap_primary_eval`) |
| `gate1_require_dens_native` | `false` | Optional Gate 1 check (`dens_native_eval`); requires `gate1_audit_dens_native=true` if `true` |
| `gate1_audit_dens_native` | `true` | Still validates DENS native integrity & lineage when present |
| `gate1_require_transfer` | `true` | Required Gate 1 check (`deap_to_dens_transfer`) |
| `gate1_require_identity_probe` | `true` | Required checks (`deap_identity_probe`, `dens_identity_probe`) |
| `gate1_mlflow_model_name` | `samav-teacher-deap` | Matches `SAFE_IDENTIFIER_PATTERN` |
| `gate1_max_manifest_json_bytes` | `1048576` (1 MiB) | `1024..16777216` |
| `gate1_max_referenced_checkpoints` | `128` | `1..512` (covers DEAP default `2 × (5 + 5 + 5) = 30` fold checkpoints per `configs/splits/default.yaml` and live workspace DEAP `2 × (4 + 4 + 4) = 24`; note `5 + 5 + 4` belongs to DENS `configs/splits/dens.yaml`) |

### Persisted Paths & Canonical Check Order

- **Real bundle:** `data/registry/teacher_champion/{champion_manifest.json, gate1_report.json}` (gitignored via `data/registry/` in `.gitignore`; DVC-tracked via `gate1_freeze`).
- **Synthetic bundle:** `data/synthetic/registry/teacher_champion/{champion_manifest.json, gate1_report.json}`.
- **Sibling lockfile:** `<registry_dir.parent>/.<registry_dir.name>.gate1.lock` (outside `registry_dir` so `registry_dir` stays orphan-free).
- **MLflow artifact path:** `champion_bundle/champion_manifest.json` and `champion_bundle/gate1_report.json` under experiment `samav-eval`.
- **Canonical `GATE1_CHECK_ORDER`:** `("deap_primary_eval", "dens_native_eval", "deap_to_dens_transfer", "deap_identity_probe", "dens_identity_probe", "cross_story_lineage_parity")`.

### Environment Variables

`.env` files are **not** auto-loaded by the CLI or `samav.config.loader`; export variables explicitly in your shell, CI environment, or container definition.

| Variable | Scope | Effect |
| :--- | :--- | :--- |
| `SAMAV_SKIP_CLOUD` | Local CLI, UI, CI, app runtime containers *(not the `infra/control-plane/docker-compose.yml` Postgres/MLflow server stack)* | Truthy values (`1`, `true`, `yes`) force offline mode (`resolve_skip_cloud()`), disable Page 15 cloud/promotion checkboxes, and make `register_champion_teacher()` refuse `@champion` promotion. |
| `SAMAV_ENV` | Local CLI, UI, CI, app runtime containers (`configs/tracking/mlflow.yaml`) | Environment tag (default `dev`). |
| `SAMAV_MLFLOW_TRACKING_URI` | Local CLI, UI, CI, app runtime containers (`configs/tracking/mlflow.yaml`) | MLflow tracking server URI (default `http://127.0.0.1:5000`). |
| `SAMAV_MLFLOW_EXPERIMENT` | Local CLI, UI, CI, app runtime containers (`configs/tracking/mlflow.yaml`) | Base experiment name (default `samav-phase1`); overridden to `eval.mlflow_experiment_name` (`samav-eval`) by `_tracking_override_for_eval()` in `src/samav/eval/gate1.py`. |
| `SAMAV_MODEL_ALIAS` | Local CLI, UI, CI, app runtime containers (`configs/tracking/mlflow.yaml`) | Default tracking alias (default `candidate`); **unused** by Gate 1 promotion, which hardcodes `"champion"` in `register_champion_teacher()`. |
| `SAMAV_MLFLOW_TIMEOUT_SEC` | Local CLI, UI, CI, app runtime containers (`configs/tracking/mlflow.yaml`) | MLflow HTTP timeout in seconds (default `30`), forwarded to `MLFLOW_HTTP_REQUEST_TIMEOUT` via `_scoped_http_timeout()`. |
| `MLFLOW_HTTP_REQUEST_TIMEOUT` | Managed internally by `_mlflow_adapter.py` | Temporarily set under a thread lock inside `_scoped_http_timeout()` during MLflow SDK calls and restored on exit. Not expected to be set manually. |

### CLI Flags & Exit Codes

Both subcommands auto-compose `eval=gate1` unless `-o eval=...` is passed (`_load_gate1_config()` matches `ov.lstrip("+~ ").startswith("eval=")` in `src/samav/cli/eval.py` — no whitespace around `=`).

**`samav eval gate1`:**
- `--candidate-mode <auto|multimodal|full_multimodal>`
- `--expected-trainer <torch|mock>`
- `--freeze` (enforce `gate1_overall_passed` and register `@champion` on real passing runs)
- `--allow-diagnostic-freeze` (allow `--freeze` to exit `0` with `status="diagnostic_only"` when Gate 1 fails)
- `--fail-on-gate` (exit `1` when `gate1_overall_passed == False`)
- `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`
- `--data-dir <path>`, `--deap-data-dir <path>`, `--dens-data-dir <path>`, `--transfer-dir <path>`, `--registry-dir <path>`
- `--config-dir <path>`, `-o / --override <expr>` (repeatable), `--format <text|json>`

**`samav eval verify-gate1`:**
- `--candidate-mode`, `--expected-trainer`, `--synthetic`, `--strict-full`, `--skip-dvc`
- `--data-dir`, `--deap-data-dir`, `--dens-data-dir`, `--transfer-dir`, `--registry-dir`
- `--config-dir`, `-o / --override`, `--format <text|json>`

**Exit codes:**
- **`0`:** Dry-run succeeded, verification passed, or `gate1` passed integrity (and passed Gate 1 when `--fail-on-gate` or `--freeze` without `--allow-diagnostic-freeze` is set).
- **`1`:** Any `SamavError` (`EvaluationError`, `TrackingError`, `ConfigValidationError`), failed 4-gate verification (`report.passed == False` or `result.passed == False`), `--fail-on-gate` with `gate1_overall_passed == False`, or `--freeze` with `gate1_overall_passed == False` and no `--allow-diagnostic-freeze`.
- **`2`:** Invalid CLI flag syntax or value rejected by Typer/Click before execution.

### Complete Changed-Files List (`git diff --name-only 77f0f20..HEAD`)

| Area | Files | Role |
| :--- | :--- | :--- |
| **Config & Pipeline** | `configs/eval/gate1.yaml`, `dvc.yaml`, `.gitignore`, `.github/workflows/ci.yml` | Gate 1 defaults, `gate1_freeze` DVC stage, `data/registry/` ignore rule, synthetic CI smoke |
| **Config & Eval Engine** | `src/samav/config/schema.py`, `src/samav/eval/schemas.py`, `src/samav/eval/verifier.py`, `src/samav/eval/_gate1_lineage.py`, `src/samav/eval/gate1.py` | `EvalConfig` `gate1_*` fields + `validate_safe_rel_posix_path`, Pydantic v2 freeze schemas, hash isolation, lineage/bundle verifier, 3-phase freeze engine |
| **MLflow Tracking** | `src/samav/tracking/_mlflow_adapter.py`, `src/samav/tracking/mlflow_client.py`, `src/samav/tracking/__init__.py` | Race-safe `register_run_model_version()`, guarded `register_champion_teacher()`, `ChampionRegistrationResult` |
| **CLI & UI** | `src/samav/cli/eval.py`, `src/samav/ui/app.py`, `src/samav/ui/gate1_helpers.py`, `src/samav/ui/pages/15_gate1_freeze.py` | `samav eval gate1` / `verify-gate1`, Page 15 directory entry, pure `StatToken` helpers, Workbench Page 15 |
| **Tests** | `tests/test_gate1_freeze.py`, `tests/test_ui_gate1_freeze.py`, `tests/test_boundaries.py`, `tests/test_repo_hygiene.py`, plus `tests/test_classical_baselines.py`, `tests/test_compute_smoke_local.py`, `tests/test_cross_dataset_transfer.py`, `tests/test_deap_canonical.py`, `tests/test_dens_ingest.py`, `tests/test_eeg_embeddings.py`, `tests/test_eval_verifier.py`, `tests/test_identity_probe.py`, `tests/test_mlflow_client.py`, `tests/test_normalization.py`, `tests/test_ppg_embeddings.py`, `tests/test_splits_generator.py`, `tests/test_track_ab_audit.py` | Unit, lineage/tamper, SQLite MLflow `@champion`, CLI, `AppTest` UI, boundary/subprocess isolation, hygiene, and shared test updates |
| **Documentation** | `docs/Doc-P1-S17.md` | Task-first user and operator documentation for P1-S17 |
| **Specs & Records** | `.guidelines/changes.md`, `.specs/current-feature.md`, `.specs/features/backlog/P1-S17.md`, `.specs/features/FS/FS-P1-S17.md`, `.specs/features/TS/TS-P1-S17.md`, `.sdlc/spec_review/P1-S17.md`, `.sdlc/design_review/P1-S17.md`, `.sdlc/build_review/P1-S17.md`, `.sdlc/test_results/P1-S17.md`, `.sdlc/state/P1-S17/state.json`, `.sdlc/logs/P1-S17/*` | Lifecycle specs, reviews, test results, and run logs |

**Test results:** See [../.sdlc/test_results/P1-S17.md](../.sdlc/test_results/P1-S17.md) (456 passed, 10 skipped, 0 failed in latest retest log; `ruff check .` and `mypy` clean across 211 source files; prior `dvc dag` / `ruff format --check .` clean).

---

## Limitations & Known Issues

- **Manifest pointer freeze (not blob copy):** `champion_manifest.json` and the MLflow `champion_bundle` artifact store cryptographic SHA-256 pointers and tensor-shape metadata rather than duplicating `.safetensors` weights or `teacher_latents.parquet`. Run `dvc push` + Git release tagging to archive the underlying blobs immutably, and always run `verify_gate1()` before Phase 2 Student distillation.
- **`0`-EDA DENS cross-dataset coverage:** DENS contains no EDA channel (`TransferMode = Literal["multimodal", "eeg_only"]`). Whenever `full_multimodal` is selected as champion, `gate1.py` attaches caveat `dens_has_no_eda_channel_validates_multimodal_bridge_only` to `deap_to_dens_transfer`, `dens_native_eval`, and `dens_identity_probe` to make explicit that DENS validates only the shared `("eeg", "ppg")` bridge.
- **Live workspace scientific status (`2026-12-31` snapshot):** Real on-disk DEAP/DENS artifacts have not yet cleared scientific Gate 1 (`deap_to_dens` transfer has not been executed yet due to EEG encoder mismatch between live DEAP `reve` and DENS `luna`, DEAP identity probe on disk was generated with non-default `probe_require_below_cap=True`, and DEAP/DENS bootstrap/concordance gates remain below threshold). Running `samav eval gate1` today requires matching encoder transfer artifacts first and will stamp `diagnostic_only` until all scientific gates pass.
- **Strict-full flag parity:** `--strict-full` is accepted on `samav eval gate1` and `verify-gate1` for CLI contract parity; Gate 1 always enforces strict upstream integrity regardless of this flag.
- **Upstream SQLAlchemy deprecation warning:** `test_mlflow_sqlite_end_to_end_champion_registration` emits one upstream `mlflow` SQLAlchemy `SADeprecationWarning` on `noload` (non-blocking; no SAMAV code changes needed).
- **Phase 2+ deferred scope:** Student distillation (`BioX-Bridge`, `R2.1`–`R2.3`), Teacher retraining, and mobile ONNX export (`R3.3`) are outside P1-S17.
