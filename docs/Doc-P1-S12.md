# P1-S12: Paired Subject-Level Bootstrap CI & DEAP Concordance Audit

## Overview

`P1-S12` completes **Release R1.2** by providing a reusable, pure-CPU statistical evaluation engine (`src/samav/eval/`) with zero runtime imports from `torch`, `pandas`, `scipy`, or `scikit-learn`. It validates and pools held-out `role == "test"` out-of-fold predictions from **P1-S06** (`multimodal_classical`) and **P1-S11** (`multimodal_teacher`, `eeg_only_teacher`; forward-compatible with **P1-S13** `full_multimodal_teacher`) across **LOSO**, **LSO**, and **Bi-Disjoint** splits under **both** $V_K$ and Fixed Final Epoch checkpoints. It computes **paired subject-level cluster bootstrap 95% confidence intervals** ($\Delta_{\text{CI\_low}} > 0$), runs the **DEAP Consensus Concordance Audit** (concordant vs. discordant `balanced_accuracy` gap $> 5$ percentage points) using **P1-S03**'s evaluation-only `audit_is_concordant` column, verifies outputs across 4 read-only gates, versions results in **DVC**/**MLflow**, and adds **Page 10 (`10 Gate 1 Evaluation`)** to the **SAMAV Workbench**.

### Plain-Language Glossary

| Term | Meaning |
| :--- | :--- |
| **Paired subject-level cluster bootstrap** | Resamples entire subjects (with replacement, `B = 2,000` by default) rather than individual windows, using the exact same subject draws for candidate and reference models so within-subject correlation never inflates significance. |
| **AUROC** | Area Under the Receiver Operating Characteristic curve (`primary_metric`), implemented in pure NumPy using tie-aware Mann-Whitney average ranks (`< 1e-12` parity with `sklearn.metrics.roc_auc_score`). |
| **$V_K$ vs. Fixed Final (`vk` / `final`)** | $V_K$ is the validation-selected checkpoint from `P1-S11`; Fixed Final is the last-epoch checkpoint. Gate 1 evaluates both to expose any validation-selection optimism gap. |
| **HALV (`stress`)** | High-Arousal Low-Valence quadrant (`valence_bin == 0` and `arousal_bin == 1`). Reported in full alongside `valence` and `arousal`; excluded from Gate 1 pass/fail under the locked Option 1A policy. |
| **DEAP Concordance Audit** | Evaluation-only comparison of model accuracy on consensus-concordant windows (`audit_is_concordant == True`) versus discordant windows (`False`). Uses `balanced_accuracy` by default to prevent class base-rate skew from causing false passes. |
| **`target_mean` vs. `per_slice`** | Default `target_mean` averages the concordance gap across `("valence", "arousal")` per `(protocol, checkpoint_type)` (`6` checks). `per_slice` gates each target individually (`12` checks). |
| **pp (percentage points)** | Absolute difference between two accuracy proportions (e.g., `> 0.05` = `> 5.0 pp`). |
| **Controlled ablation parity** | Pre-flight check ensuring candidate and reference Teachers share the same `trainer` (`torch` vs. `mock`) and identical `modality_provenance` (`encoder_name`, `input_parquet_sha256`, `fold_stats_sha256`, `norm_audit_config_hash`) for every shared modality. |
| **Option 1A (locked Gate 1 policy)** | Gates on `primary_metric="auroc"`, `bootstrap_gating_targets=("valence", "arousal")`, `gating_checkpoints=("vk", "final")` (`24` checks), and `concordance_metric="balanced_accuracy"`, `concordance_gating_targets=("valence", "arousal")`, `concordance_aggregation="target_mean"` (`6` checks, `> 0.05`), while still persisting all `108` bootstrap and `90` concordance diagnostic rows. |

### Config Preset Comparison

| Setting | `default.yaml` (`R1.2`) | `fast_ci.yaml` (Offline CI) | `full_multimodal.yaml` (`P1-S13`) |
| :--- | :--- | :--- | :--- |
| **`candidate_mode`** | `multimodal` (`multimodal_teacher`) | `multimodal` | `full_multimodal` (`full_multimodal_teacher`) |
| **`reference_teacher_modes`** | `[eeg_only]` | `[eeg_only]` | `[eeg_only, multimodal]` |
| **`reference_classical_model`** | `multimodal_classical` | `multimodal_classical` | `multimodal_classical` |
| **`n_bootstrap` (`B`)** | `2000` | `200` | `2000` |
| **Bootstrap rows (`bootstrap_comparisons.parquet`)** | `108` (`24` gated) | `108` (`24` gated) | `162` (`36` gated) |
| **Concordance rows (`concordance_audit.parquet`)** | `90` (`6` gated) | `90` (`6` gated) | `126` (`6` gated) |
| **Output directory (real)** | `data/eval/deap/multimodal/` | `data/eval/deap/multimodal/` | `data/eval/deap/full_multimodal/` |
| **Output directory (synthetic)** | `data/synthetic/eval/deap/multimodal/` | `data/synthetic/eval/deap/multimodal/` | `data/synthetic/eval/deap/full_multimodal/` |
| **Typical CPU runtime** | `~10–40 s` (`17.87 s` on real DEAP) | `< 5 s` | `~20–60 s` |

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

`P1-S12` requires no new Terraform resources, S3 buckets, or `.env` keys. Only these external prerequisites cannot be auto-set:

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **Upstream `P1-S03`/`P1-S04`/`P1-S06`/`P1-S11` artifacts** | `P1-S12` evaluates existing manifest, split, classical baseline, and teacher OOF outputs (does not train models). | Generate synthetic prerequisites (Workflow 1 below) or pull/produce matching real artifacts before running `samav eval`. |
| **`SAMAV_MLFLOW_TRACKING_URI` / MLflow tunnel** *(optional live logging)* | Depends on whether the `dev` MLflow tunnel is running on your host. Already defaults to `http://127.0.0.1:5000` in `configs/tracking/mlflow.yaml`. | Start `uv run samav control-plane tunnel --env dev` in a separate terminal, set `SAMAV_MLFLOW_TRACKING_URI` only for non-default URIs, or pass `--skip-cloud`. |
| **AWS CLI / SSO credentials** *(optional DVC push/status)* | IAM identity cannot be stored in the repository. | Run `aws configure` or `aws sso login` (or pass `--skip-dvc`). |

> **Offline quick path:** Use `--synthetic --skip-cloud --skip-dvc -o eval=fast_ci` to validate the full evaluation pipeline and 4-gate verifier on CPU in `< 5 s` with zero GPU packages, cloud credentials, or tunnels.

### Prerequisites (OS & Dependency Groups)

`uv sync --frozen` performs an **exact** sync and removes any omitted dependency group. Install the groups you need in one command. On Windows with WSL2, always invoke `wsl -d Ubuntu` (not bare `wsl` if Docker Desktop is the default distro) and isolate Linux venvs with `UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"` so Windows and Linux never share `.venv/` or `.terraform/` on the same checkout.

```powershell
# Windows PowerShell — lean CPU (CLI + Workbench UI + DVC/MLOps; no GPU required)
uv sync --frozen --group ui --group mlops
```

```bash
# WSL2 Ubuntu / Linux / macOS — keep venv isolated from any Windows checkout
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/samav"
uv sync --frozen --group ui --group mlops
```

---

### 1. Offline Synthetic Smoke Test (CI & Local CPU)

Matches `.github/workflows/ci.yml`. Prerequisite steps (`data`, `splits`, `baselines`, `embed`, `norm`, `teacher`) can be skipped if matching synthetic artifacts already exist under `data/synthetic/`.

```powershell
# Windows PowerShell 5.1 (no `&&`; inspect $LASTEXITCODE)
# Optional: regenerate synthetic upstream artifacts if missing or stale
uv run samav data run deap --synthetic --subjects 4 --skip-cloud; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav baselines run deap --synthetic --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 1. Dry-run first (zero locks, zero writes; validates hashes, leakage & ablation parity)
uv run samav eval run deap --synthetic --dry-run --skip-cloud --skip-dvc -o eval=fast_ci; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 2. Live synthetic run (writes data/synthetic/eval/deap/multimodal/)
uv run samav eval run deap --synthetic --skip-cloud --skip-dvc -o eval=fast_ci; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 3. Verify staleness-proof cache hit (re-run without --force -> cache_hit=True)
uv run samav eval run deap --synthetic --skip-cloud --skip-dvc -o eval=fast_ci; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 4. Read-only 4-gate verification (including Gate 4 seeded recomputation)
uv run samav eval verify deap --synthetic --skip-dvc -o eval=fast_ci; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav eval verify deap --synthetic --skip-dvc -o eval=fast_ci --format json; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX bash)
# Optional: regenerate synthetic upstream artifacts if missing or stale
uv run samav data run deap --synthetic --subjects 4 --skip-cloud \
  && uv run samav splits generate deap --synthetic --k-folds 4 --skip-cloud --skip-dvc \
  && uv run samav baselines run deap --synthetic --skip-cloud --skip-dvc \
  && uv run samav embed eeg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc \
  && uv run samav embed ppg deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc \
  && uv run samav norm run deap --modality all --eeg-encoder mock --ppg-encoder mock --synthetic --skip-cloud --skip-dvc \
  && uv run samav teacher train deap --mode all --trainer mock --eeg-encoder mock --ppg-encoder mock --synthetic --backend local --skip-cloud --skip-dvc

# 1. Dry-run first
uv run samav eval run deap --synthetic --dry-run --skip-cloud --skip-dvc -o eval=fast_ci \
  && uv run samav eval run deap --synthetic --skip-cloud --skip-dvc -o eval=fast_ci \
  && uv run samav eval run deap --synthetic --skip-cloud --skip-dvc -o eval=fast_ci \
  && uv run samav eval verify deap --synthetic --skip-dvc -o eval=fast_ci \
  && uv run samav eval verify deap --synthetic --skip-dvc -o eval=fast_ci --format json
```

Expected exit code is `0` (`passed: true`, `108` bootstrap rows, `90` concordance rows).

---

### 2. Real DEAP R1.2 Evaluation (`B = 2,000`)

Evaluates real `P1-S06` (`data/baselines/deap/`) and `P1-S11` (`data/teacher/deap/{multimodal,eeg_only}/`) outputs against `data/processed/deap/manifest.parquet` and `data/splits/deap/`.

```powershell
# Windows PowerShell 5.1
# 1. Pre-flight dry-run (checks manifest counts, split leakage, hashes & ablation parity)
uv run samav eval run deap --dry-run --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 2. Run Gate 1 evaluation (~10-40 s on CPU; pass --skip-cloud --skip-dvc for local-only runs)
uv run samav eval run deap --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 3. Full 4-gate read-only verification including expected DEAP counts (32 subjects / 5,120 windows)
uv run samav eval verify deap --strict-full --skip-dvc --format json; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

```bash
# WSL2 Ubuntu / Linux / macOS (POSIX bash)
uv run samav eval run deap --dry-run --skip-cloud --skip-dvc \
  && uv run samav eval run deap --skip-cloud --skip-dvc \
  && uv run samav eval verify deap --strict-full --skip-dvc --format json
```

> **Release-gate exit behavior (`--fail-on-gate`):** By default, `samav eval run` exits `0` whenever the pipeline and 4-gate verification pass (`report.passed == True`), even if the statistical Gate 1 verdict is `FAIL` (`gate1_overall_passed == False`). Add `--fail-on-gate` (e.g., in `P1-S17` release gating) to exit `1` when `gate1_overall_passed == False`.

---

### 3. Forward-Compatible `P1-S13` (`full_multimodal`) Evaluation

Once `data/teacher/deap/full_multimodal/` exists from `P1-S13`, pass `--candidate-mode full_multimodal` (which automatically selects `eval=full_multimodal`, pairing `full_multimodal_teacher` against `eeg_only_teacher`, `multimodal_teacher`, and `multimodal_classical` for `162` bootstrap rows and `126` concordance rows):

```powershell
# Windows PowerShell 5.1 (identical flags on POSIX bash)
uv run samav eval run deap --candidate-mode full_multimodal --dry-run --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav eval run deap --candidate-mode full_multimodal --skip-cloud --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run samav eval verify deap --candidate-mode full_multimodal --strict-full --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

---

### 4. Logging to MLflow & Syncing with DVC

Keep the blocking MLflow tunnel open in `# Terminal 1` while running the evaluation command in `# Terminal 2`:

```powershell
# Terminal 1 — Windows PowerShell 5.1 (identical command on WSL2 Ubuntu / Linux / macOS; leave running)
uv run samav control-plane tunnel --env dev
```

```powershell
# Terminal 2 — Windows PowerShell 5.1 (omit --skip-cloud; --force logs even if cached)
$env:SAMAV_MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"  # optional when using default URI
uv run samav eval run deap --force --skip-dvc; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

```bash
# Terminal 2 — WSL2 Ubuntu / Linux / macOS (POSIX bash)
export SAMAV_MLFLOW_TRACKING_URI="http://127.0.0.1:5000"  # optional when using default URI
uv run samav eval run deap --force --skip-dvc
```

`dvc.yaml` registers the `eval_deap_r1_2` stage (`--skip-cloud --skip-dvc`), linking upstream manifest, splits, baselines, `multimodal`, and `eeg_only` outputs to `data/eval/deap/multimodal`. Note that `eval_deap_r1_2` is not yet locked in `dvc.lock` (which currently ends at `normalize_deap`), so `uv run dvc status eval_deap_r1_2` will report the stage as unlocked/changed until `uv run dvc repro eval_deap_r1_2` runs to record its outputs before `uv run dvc push`:

```powershell
# Windows PowerShell 5.1 (same commands on WSL2 Ubuntu / Linux / macOS)
uv run dvc dag
uv run dvc stage list
uv run dvc status eval_deap_r1_2
uv run dvc repro eval_deap_r1_2

# Push tracked outputs to S3 remote (requires AWS CLI/SSO auth and locked dvc.lock entry)
uv run samav control-plane sync-dvc --env dev
uv run dvc push
```

---

### 5. Using the SAMAV Workbench UI (Page 10: `10 Gate 1 Evaluation`)

Requires the `ui` dependency group (`uv sync --frozen --group ui --group mlops`). Runs on Windows, Linux, and macOS (pure CPU; no GPU needed).

```powershell
# Windows PowerShell 5.1 (same command on WSL2 / Linux / macOS)
uv run samav ui --host 127.0.0.1 --port 8501
```

Open `http://127.0.0.1:8501` and select **10 Gate 1 Evaluation** from the sidebar. *(The page heading renders `10 — Gate 1 evaluation: bootstrap CI & DEAP concordance`.)* Stop the server with `Ctrl+C`.

#### Sidebar Controls & Session-State Defaults

All controls use namespaced `eval_*` session-state keys. Switching `(dataset, synthetic, candidate_mode)` clears stale `eval_last_error` and `eval_last_banner` messages without resetting `eval_n_bootstrap` or `eval_force`.

| Control | Options / Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| **Dataset** (`eval_dataset`) | `deap` | `deap` | Matches `configs/dataset/`. |
| **Synthetic mode** (`eval_synthetic`) | Toggle | `true` | Switches between `data/synthetic/eval/...` and real `data/eval/...`. |
| **Candidate teacher mode** (`eval_candidate_mode`) | `multimodal`, `full_multimodal` | `multimodal` | Automatically loads `eval=full_multimodal` preset when `full_multimodal` is selected. |
| **Bootstrap replicates (B)** (`eval_n_bootstrap`) | Integer (`100..50000`, step `100`) | `2000` | Passed as `eval.n_bootstrap=<B>`. |
| **Force recompute** (`eval_force`) | Checkbox | `false` | Bypasses staleness-proof cache hit. |
| **Skip MLflow cloud logging** (`eval_skip_cloud`) | Checkbox | `true` | Locked `true` (disabled) whenever `Synthetic mode` is on or `SAMAV_SKIP_CLOUD` is truthy (`1`, `true`, `yes`). |
| **Run Gate 1 evaluation** (`eval_run_btn`) | Button | — | Runs `run_eval_pipeline()` immediately inside a quiet `st.spinner(...)` (no confirmation dialog; always passes `skip_dvc=synthetic` and `strict_full=False`). |

#### Main Panels, KPIs, Charts & Cache Invalidation

* **Empty vs. corrupt states:** Missing `eval_audit.json` shows an `st.info` callout with the exact copy-pasteable `uv run samav eval run ...` command. Corrupt, oversized, symlinked, SHA-mismatched, or context-mismatched artifacts render an explicit `st.error` banner (never swallowed).
* **Scorecard KPI row (4 `st.metric` cards):** `Overall Gate 1` (`PASS`/`FAIL`), `vs. <reference_classical_model>`, `vs. <reference_teacher_model>` (or `vs. ref teachers (eeg_only, multimodal)` when multiple reference teachers are configured), and `DEAP Concordance (><threshold> pp)`. A caption line displays `Mode`, `Synthetic`, `DVC`, `Cache Hit`, and `MLflow Run`.
* **Paired subject-level bootstrap 95% CI forest plot (Plotly):** Horizontal `[ci_low, ci_high]` segments with `delta_obs` markers comparing `V_K (Best Val)` vs. `Fixed Final Epoch` across `valence`, `arousal`, and `stress`, plus a dashed vertical `x = 0.0` reference line. Selectors: **Protocol**, **Metric** (defaults to `primary_metric`), and **Reference model**. Expandable **Bootstrap comparisons table** sits below.
* **DEAP consensus concordance audit (Plotly):** Grouped bar chart comparing **Concordant** vs. **Discordant** scores with hover tooltips (`Gap`, `95% CI`, `Row Gate`) and a `+5.0 pp` threshold annotation. Selectors: **Protocol**, **Model** (defaults to `candidate_model`), **Checkpoint**, and **Metric** (defaults to `concordance_metric`). Expandable **Concordance audit table** sits below.
* **Cache invalidation:** `@st.cache_data(max_entries=eval_cfg.ui_cache_entries)` is keyed on `lstat()` `StatToken` tuples covering `eval_audit.json`, both output Parquets, `manifest.parquet`, all `3` split Parquets, `baseline_summary.json`, and candidate/reference `teacher_audit.json` files.

#### CLI-Only Capabilities

Page 10 does not expose `--dry-run`, `--strict-full`, `--fail-on-gate`, `--skip-dvc`, `--format json`, directory overrides (`--data-dir`, `--processed-dir`, `--splits-dir`, `--baselines-dir`, `--teacher-root`, `--eval-dir`, `--config-dir`), or arbitrary Hydra `-o/--override` flags. Use `samav eval run|verify` for those workflows.

---

## Common Operations & Troubleshooting

### Day-2 Commands

```powershell
# Windows PowerShell 5.1 (identical on WSL2 Ubuntu / Linux / macOS)
# Force recompute and ignore cache hit
uv run samav eval run deap --force --skip-cloud --skip-dvc

# Machine-readable Gate 1 verification (e.g., CI / P1-S17 release gating)
uv run samav eval verify deap --strict-full --skip-dvc --format json

# Inspect DVC stage status
uv run dvc status eval_deap_r1_2

# Run targeted offline P1-S12 unit & UI tests
uv run pytest tests/test_eval_bootstrap.py tests/test_eval_concordance.py tests/test_eval_verifier.py tests/test_ui_eval.py
```

### Troubleshooting Table

| Symptom / Error | Cause | Fix |
| :--- | :--- | :--- |
| `Invalid dataset identifier ...: must match ...` | `dataset` contains slashes, spaces, or disallowed characters. | Use a safe identifier matching `SAFE_IDENTIFIER_PATTERN` (e.g., `deap`). |
| `Conflicting candidate_mode='multimodal' with override 'eval=full_multimodal'; pass --candidate-mode full_multimodal or remove -o eval=full_multimodal` | Contradictory CLI flag and Hydra preset override. | Pass `--candidate-mode full_multimodal` alone or remove `-o eval=full_multimodal`. |
| `Upstream <label> has passed=False` | Upstream `baseline_summary.json` or `teacher_audit.json` failed its own verifier. | Re-run and verify the failing upstream stage (`baselines` or `teacher`). |
| `Upstream <label> manifest_sha256 drift detected` / `split_sha256_by_protocol drift detected` / `oof_sha256 drift detected against live oof_predictions.parquet` | Upstream manifest, splits, or OOF predictions were regenerated after the baseline or teacher run. | Re-run the stale upstream `baselines` and/or `teacher` stage so all SHA-256 digests match. |
| `Controlled ablation mismatch: candidate trainer=... != reference(...) trainer=...` | Candidate and reference Teachers used different trainers (e.g., `torch` vs. `mock`). | Re-train both modes with the same `--trainer` flag. |
| `Controlled ablation mismatch on shared modality '<mod>' field '<field>' between candidate(...) and reference(...)` | Shared modality (e.g., `eeg`) used a different `encoder_name`, input Parquet, fold stats, or normalization config hash. | Re-train candidate and reference Teachers from the same normalized embeddings and config. |
| `Split leakage check failed for '<proto>': ...` | Live split file failed `assert_no_leakage()`. | Regenerate splits with `samav splits generate deap` and re-run downstream stages. |
| `Low valid bootstrap replicates (.../... < ...) for ...` / `Low valid concordance replicates (.../... < ...) for ...` | A **gating** slice had fewer than `ceil(min_valid_replicate_ratio * n_bootstrap)` valid 2-class replicates (default `0.85`). | Check test-fold class balance / subject count (diagnostic-only slices like `stress` emit warnings instead of aborting). |
| `Gate 1 unexpected orphan files in eval_dir: [...]` | Extra file (e.g., temp or leftover artifact) exists inside `data/[synthetic/]eval/<dataset>/<candidate_mode>/`. | Remove the unexpected file(s) manually (`samav eval run ... --force` only backs up and replaces the 3 known output files and does not delete orphans, so `samav eval verify` will keep failing until removed). |
| `Refusing symlink for <label>` / `Refusing symlink directory for <label>` / `Refusing symlinked audit file: <path>` | Security guard rejected a symlinked input, output, audit file (Page 10 `eval_helpers.py`), or parent directory. | Replace symlinks with regular files/directories. |
| `Staged evaluation verification failed: ...` | Staged Parquets failed Gates 1–3 before promotion; live directory was untouched. | Inspect the appended error detail and upstream inputs; fix root cause before re-running. |
| `Rollback incomplete for <eval_dir> (...); preserving backup directory <backup_dir>` | OS error prevented restoring a prior healthy file during a failed promotion swap. | Close processes holding file handles, restore files from the preserved `.backup_<candidate_mode>_<uuid>` folder, and re-run `--force`. |
| `MLflow tracking skipped/failed for eval-<dataset>-<mode>: ...` *(non-fatal warning)* | MLflow tunnel is down or unreachable (`mlflow_run_id` stays `null`). | Start `uv run samav control-plane tunnel --env dev` in Terminal 1, or pass `--skip-cloud`. |
| `Corrupt or unreadable Gate 1 artifacts: ...` *(Page 10 `st.error`)* | Invalid JSON, schema/nullability mismatch, Parquet SHA-256 mismatch, or context mismatch. | Re-run `samav eval run <dataset> --force` (matching selected `synthetic` / `candidate_mode`). |
| Quiet CLI or Page 10 spinner (`~10–40 s` for `run`; `~21 s` for `verify`) | Pure-NumPy bootstrap (`B = 2,000`, `45` distinct AUROC passes) and Gate 4 recomputation run silently without per-replicate progress bars. | Expected CPU behavior; run `--dry-run` first to pre-check inputs, or use `-o eval=fast_ci` (`B = 200`, `< 5 s`) for quick checks. |

---

## Appendix: Architecture & Reference

### Configuration Profiles (`configs/eval/*.yaml`)

Composed into `configs/config.yaml` via `- eval: default` (zero `${oc.env:...}` tokens). `EvalConfig` has **26 flat fields**; raising `MAX_RUN_PARAMS` from `256` to `384` in `src/samav/tracking/mlflow_client.py` leaves `107` params of `R1.3` headroom: `P1-S11` logs `244` existing + `26` `EvalConfig` + `7` `RunBundle` = `277 <= 384` (checked in `tests/test_teacher_pipeline.py`), and `P1-S12` logs `270` flattened `SamavConfig` params + `7` `eval_*` params = `277 <= 384`.

| Field | `default.yaml` | Bounds / Type | Notes |
| :--- | :--- | :--- | :--- |
| `n_bootstrap` / `bootstrap_chunk_size` | `2000` / `256` | `100..50000` / `16..4096` | `fast_ci.yaml` sets `n_bootstrap: 200` |
| `ci_level` / `min_valid_replicate_ratio` | `0.95` / `0.85` | `(0.5, 1.0)` / `(0.0, 1.0]` | Fatal on gated slices; warning on diagnostic slices |
| `primary_metric` | `auroc` | `auroc\|balanced_accuracy\|macro_f1` | Must belong to `reported_metrics` |
| `reported_metrics` | `[auroc, balanced_accuracy, macro_f1]` | Non-empty unique tuple | All metrics always persisted |
| `bootstrap_gating_targets` | `[valence, arousal]` | Non-empty unique tuple | `stress` always reported diagnostically |
| `gating_checkpoints` | `[vk, final]` | Non-empty unique tuple | Dual-checkpoint Gate 1 requirement |
| `concordance_enabled` | `true` | `bool` | `false` writes 0-row schema-valid Parquet |
| `concordance_min_delta` | `0.05` | `[0.0, 1.0)` | Strict `>` threshold (`+5.0 pp`) |
| `concordance_metric` | `balanced_accuracy` | `balanced_accuracy\|accuracy` | Must belong to `concordance_reported_metrics` |
| `concordance_reported_metrics` | `[balanced_accuracy, accuracy]` | Non-empty unique tuple | Both persisted |
| `concordance_gating_targets` | `[valence, arousal]` | Non-empty unique tuple | Matches trained teacher heads |
| `concordance_aggregation` | `target_mean` | `target_mean\|per_slice` | `6` checks (`target_mean`) vs. `12` (`per_slice`) |
| `concordance_require_ci_low_positive` | `false` | `bool` | Point-gap gate with CIs always computed |
| `concordance_include_references` | `true` | `bool` | Adds reference teachers & classical `none` |
| `candidate_mode` | `multimodal` | `multimodal\|full_multimodal` | Must not appear in `reference_teacher_modes` |
| `reference_teacher_modes` | `[eeg_only]` | Non-empty unique tuple | `full_multimodal.yaml`: `[eeg_only, multimodal]` |
| `reference_classical_model` | `multimodal_classical` | `BaselineModelName` | Paired against both `vk` and `final` |
| `eval_subdir` / `synthetic_eval_subdir` | `eval` / `synthetic/eval` | Distinct safe relative paths | Real vs. synthetic isolation |
| `mlflow_experiment_name` | `samav-eval` | `SAFE_IDENTIFIER_PATTERN` | MLflow tracking experiment |
| `metric_verify_atol` | `1.0e-9` | `(0.0, 1e-4]` | Gate 4 recomputation tolerance |
| `max_parquet_bytes` / `max_audit_json_bytes` | `67108864` / `4194304` | `>= 1024` | `64 MiB` / `4 MiB` security bounds |
| `ui_cache_entries` | `16` | `1..256` | Page 10 `@st.cache_data` limit |

### Persisted Outputs & Concurrency Paths

* Output dir (`data/[synthetic/]eval/<dataset>/<candidate_mode>/`) must contain strictly these **3 files** (sibling lock `eval_dir.parent / .<candidate_mode>.eval.lock`, staging `.staging_<mode>_<uuid>_*`, and backup `.backup_<mode>_<uuid>` live outside `eval_dir`):
  * **`bootstrap_comparisons.parquet`** (`zstd`, `16` non-nullable columns, canonically sorted by `(protocol, checkpoint_type, reference_model, target, metric)`).
  * **`concordance_audit.parquet`** (`zstd`, `17` non-nullable columns, canonically sorted by `(protocol, model_name, checkpoint_type, target, metric)`).
  * **`eval_audit.json`** (`EvalAuditReport`, `schema_version="1.0"`, atomic commit marker written last).

### MLflow Params & Metric Keys (`samav-eval`)

All keys satisfy `SAFE_IDENTIFIER_PATTERN` (`<= 64` chars, dot-separated, slash-free):

* **Params:** `eval_dataset`, `eval_candidate_mode`, `eval_candidate_model`, `eval_n_bootstrap`, `eval_primary_metric`, `eval_concordance_metric`, `eval_concordance_agg`.
* **Metrics:**
  * Summary: `gate1.overall_passed`, `gate1.bootstrap_passed`, `gate1.concordance_passed` (`1.0`/`0.0`), `gate1.bootstrap_checks_passed`, `gate1.bootstrap_checks_total`, `gate1.concordance_checks_passed`, `gate1.concordance_checks_total`, `gate1.min_bootstrap_ci_low`, `gate1.min_concordance_delta`.
  * Primary-metric bootstrap slices: `b.<proto>.<ckpt>.<ref>.<target>.<delta|ci_low>` (where `<proto>` = `loso|lso|bi_disj`, `<ckpt>` = `vk|fin`, `<ref>` = `mm_t|fmm_t|eeg_t|mm_c|eeg_c|per_c`, `<target>` = `v|a|s`).
  * Candidate concordance slices: `c.<proto>.<ckpt>.<target>.<delta|ci_low>`.
* **Artifact:** `eval_audit.json` under `artifact_path="eval"`.

### Exact Environment Variables

`src/samav/eval/` and `src/samav/cli/eval.py` do **not** read environment variables directly and do **not** auto-load `.env`. Because `samav eval run`, `samav eval verify`, and Page 10 compose `configs/config.yaml`, `configs/paths/local.yaml`, and `configs/tracking/mlflow.yaml` and call `get_git_sha()`, these existing repo variables affect `P1-S12` execution, provenance, or `config_hash`:

| Variable | Scope & Effect |
| :--- | :--- |
| `SAMAV_SKIP_CLOUD` | Local CLI, Page 10 UI & MLflow client: accepted truthy values `1`, `true`, `yes` (case-insensitive) force `skip_cloud=True`, lock the Page 10 checkbox, and cause `mlflow_run()` in `src/samav/tracking/mlflow_client.py` to raise `TrackingError`. Absent from `.env.example` and `infra/control-plane/docker-compose.yml`; remote workers auto-inject `"1"`. |
| `SAMAV_MLFLOW_TRACKING_URI` | Local CLI & Page 10 UI: overrides MLflow tracking URI (defaults to `http://127.0.0.1:5000` in `configs/tracking/mlflow.yaml`). Present in `.env.example`; not forwarded by `docker-compose.yml`. |
| `SAMAV_MLFLOW_TIMEOUT_SEC` | Local CLI & Page 10 UI: sets `tracking.http_request_timeout_seconds` (defaults to `30` in `configs/tracking/mlflow.yaml`). |
| `SAMAV_ENV` | Local config composition: selects environment tag (`dev` default in `configs/tracking/mlflow.yaml`). Present in `.env.example`; not read directly by `samav.eval`. |
| `SAMAV_SEED` | Local config composition: sets `seed` (defaults to `42` in `configs/config.yaml`), affecting bootstrap RNG streams and the staleness-proof cache-hit key. |
| `SAMAV_DATA_DIR`, `SAMAV_ROOT_DIR` | Local config composition: resolves default `paths.data_dir` when `--data-dir` is omitted (`configs/paths/local.yaml`). |
| `SAMAV_GIT_SHA`, `GITHUB_SHA` | Provenance: overrides `git_sha` recorded in `eval_audit.json` and MLflow tags via `get_git_sha()` (`src/samav/utils/provenance.py`). |
| `SAMAV_PROJECT_NAME`, `SAMAV_LOG_LEVEL`, `SAMAV_MLFLOW_EXPERIMENT`, `SAMAV_MODEL_ALIAS` | Local config composition: populate `SamavConfig` fields that affect `config_hash` and logged params (note `eval.mlflow_experiment_name` overrides the eval run's MLflow experiment). |
| `UV_PROJECT_ENVIRONMENT` | Local shell only: isolates Linux/WSL2 virtual environment from Windows `.venv/`. |

### CLI Subcommands & Exit Codes

Verified against `uv run samav eval --help`, `run --help`, and `verify --help`:

* **`samav eval run <dataset>`**: `--candidate-mode multimodal|full_multimodal`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--skip-cloud`, `--skip-dvc`, `--fail-on-gate`, `--format text|json` (`text`), `--data-dir`, `--processed-dir`, `--splits-dir`, `--baselines-dir`, `--teacher-root`, `--eval-dir`, `--config-dir`, `-o/--override` (repeatable).
* **`samav eval verify <dataset>`**: `--candidate-mode multimodal|full_multimodal`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--format text|json` (`text`), `--data-dir`, `--processed-dir`, `--splits-dir`, `--baselines-dir`, `--teacher-root`, `--eval-dir`, `--config-dir`, `-o/--override` (repeatable).
* **Exit codes:**
  * `0` — Dry-run valid, `run` completed with `report.passed == True` (without `--fail-on-gate` failing), or `verify` passed all 4 gates.
  * `1` — Validation/provenance/leakage/ablation/IO error (`EvaluationError` / `SamavError`), `verify` failed any gate, or `run --fail-on-gate` with `gate1_overall_passed == False`.
  * `2` — Invalid CLI option or unknown choice rejected by Typer.

### Changed Files (Code, Config, CI, DVC & Tests vs. `8af1f84`)

* **Configs, CI & Hygiene:** `.gitignore` (`data/eval/`), `.github/workflows/ci.yml`, `configs/config.yaml`, `configs/eval/{default,fast_ci,full_multimodal}.yaml`, `dvc.yaml` (`eval_deap_r1_2`).
* **Core Engine (`src/samav/eval/` — `torch`/`pandas`/`scipy`/`sklearn`-free; `audit_is_concordant` quarantined to `concordance.py`):** `__init__.py`, `schemas.py`, `_io.py`, `_metrics.py`, `bootstrap.py`, `concordance.py`, `pipeline.py`, `verifier.py`.
* **Errors, Config, Tracking & CLI:** `src/samav/errors.py` (`EvaluationError`), `src/samav/config/schema.py` (`EvalConfig`, `SamavConfig.eval`), `src/samav/tracking/mlflow_client.py` (`MAX_RUN_PARAMS = 384`), `src/samav/cli/main.py` (`eval_app`), `src/samav/cli/eval.py`.
* **UI (Page 10):** `src/samav/ui/app.py`, `src/samav/ui/eval_helpers.py`, `src/samav/ui/pages/10_gate1_evaluation.py`.
* **Minor Unrelated / Compatibility Fixes Included in Diff:** `src/samav/embeddings/_normwear2_backbone.py` (explicit `typing.cast` annotations for `torch==2.16.0` mypy compliance), `src/samav/ui/pages/09_teacher_training.py` (adds a loaded-artifact `st.caption` showing mode/dir/encoders/trainer/timestamp and an `"Encoder mismatch"` `st.warning` banner when selected encoders differ from the loaded artifact), `tests/test_ui_teacher.py` (adds assertions covering that caption and `"Encoder mismatch"` warning).
* **Tests:** `tests/test_boundaries.py`, `tests/test_repo_hygiene.py`, `tests/test_teacher_pipeline.py`, `tests/test_eval_bootstrap.py`, `tests/test_eval_concordance.py`, `tests/test_eval_verifier.py`, `tests/test_ui_eval.py`.
* **Docs & Logs:** `docs/Doc-P1-S12.md`, `.guidelines/changes.md`.
* **Test Results Report:** [../.sdlc/test_results/P1-S12.md](../.sdlc/test_results/P1-S12.md) (`17/17` checks passing; full suite `363 passed, 4 skipped, 1 warning`).

---

## Limitations & Known Issues

* **Current real DEAP Gate 1 empirical result:** Pipeline execution and 4-gate verification pass (`passed: true`, `108` bootstrap rows, `90` concordance rows, `elapsed_sec = 17.87 s`), while the statistical Gate 1 verdict on the current DEAP checkpoints is `FAIL` (`gate1_overall_passed: false`: `0/24` bootstrap slices with `ci_low > 0`, `min_bootstrap_ci_low = -0.1739`; `0/6` target-mean concordance checks `> 0.05`, `min_concordance_delta = +0.0228`). This reflects current model performance, not an evaluation-engine defect.
* **Page 10 `skip_dvc` and strict-count limits:** Runs triggered from Page 10 always pass `skip_dvc=synthetic` and `strict_full=False`, and do not expose `--fail-on-gate` or `--dry-run`. Use the CLI for release gating and dry-run plans.
* **Windows unprivileged symlink test skip:** `test_symlinked_eval_audit_rejected` skips cleanly on Windows hosts where unprivileged symlink creation is disabled.
* **Deferred to later stories:** `eda` modality and `full_multimodal` Teacher training (`P1-S13`), MAHNOB-HCI cross-dataset evaluation (`P1-S14`, `P1-S15`), subject-identity linear probe audit on $L_T$ (`P1-S16`), and automated Gate 1 release freeze / MLflow `@champion` Teacher registration (`P1-S17`).
