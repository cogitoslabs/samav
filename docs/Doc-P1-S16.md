# P1-S16 — Subject-Identity Linear Probe Audit

## Overview & Glossary

**P1-S16** (Release **R1.3**) audits whether SAMAV's Multimodal Teacher shared latent space ($L_T$, exported in `teacher_latents.parquet` by P1-S11/P1-S13/P1-S15) suppresses personal anatomical fingerprints relative to upstream foundation embeddings on **DEAP** and **DENS**.

It runs a 100% pure-NumPy/PyArrow, `torch`/`safetensors`/`scipy`/`sklearn`/`pandas`-free **Trial-Disjoint Closed-Form L2-Ridge Linear Probe** (`src/samav/eval/identity_probe.py`, `_identity_probe_io.py`, `_identity_probe_verifier.py`) on identical per-protocol `role == "test"` window subsets (`loso`, `lso`, `bi_disjoint`) across three stages:

1. **Stage 1 (`raw`):** Raw foundation embeddings (`raw_eeg`, `raw_ppg`, `raw_eda`).
2. **Stage 2 (`normalized`):** Resting-baseline-centered embeddings (`norm_eeg`, emitted whenever `normalization_audit.centered_artifacts_emitted == True`; uncentered `ppg` and `eda` are omitted rather than assumed to exist).
3. **Stage 3 (`teacher_latent`):** Teacher latent vectors ($L_T$, `lt_0..lt_{D_L-1}`) across each evaluated mode (`eeg_only`, `multimodal`, `full_multimodal` on DEAP; `eeg_only`, `multimodal` on `0`-EDA DENS) and checkpoint (`vk`, `final`).

Results are verified read-only by a 4-gate verifier (`samav eval verify-identity-probe`, exact seeded recomputation within `atol = 1e-9`) and visualized in **SAMAV Workbench Page 14 (`14_identity_probe.py`)**.

### Glossary

| Term | Plain-Language Meaning |
| :--- | :--- |
| **Trial-Disjoint CV** | Probe folds are grouped strictly by `(subject_id, trial_idx)` so overlapping `30 s` windows from the same `60 s` trial never cross probe-train and probe-test. Subjects with `< 2` test trials in a protocol are skipped and logged (`skipped_low_trial_subjects_by_protocol`). |
| **Closed-Form L2-Ridge** | Multi-class linear probe solved in `float64` via `(Z_tr_aug^T Z_tr_aug + diag(alpha, ..., alpha, 0)) W = Z_tr_aug^T Y_onehot`, with train-only z-scoring (`ddof=0`, `std >= probe_zscore_eps`) and an unpenalized intercept column so unequal class counts (e.g., DENS) preserve unbiased priors. |
| **Cross-Fold Checkpoint Confound** | Structural collinearity between `subject_id` and Teacher `fold_id` when any eligible subject's OOF test windows originate from only `1` fold MLP (`has_cross_fold_ckpt_confound == True`, e.g., `loso` and diagonal `bi_disjoint`). Under **`lso`**, live **DEAP** is fully deconfounded (`min=4`, `False`), whereas live **DENS** has a partial confound (`min=1`, median `4.0`, `True`) because at least one eligible subject's test trials all fall in a single `lso` fold. |
| **`suppression_vs_raw_eeg`** | `raw_eeg_balanced_acc[protocol] - balanced_acc`. Positive values indicate reduced subject identifiability relative to raw EEG; `0.0` on the `raw_eeg` row itself. |
| **Option 1A Exit & Gating Policy** | `samav eval identity-probe` exits `0` by default when 4-gate integrity passes (`report.passed == True`); opt-in `--fail-on-gate` exits `1` if `identity_probe_overall_passed == False`. By default, `identity_probe_overall_passed` gates on relative suppression (`suppression_vs_raw_eeg > 0.0`) on `probe_gating_protocols = ("lso",)` across multimodal modes (`multimodal`, `full_multimodal`), while `balanced_acc <= 0.35` is reported diagnostically (`probe_require_below_cap: false`). |
| **`V_K` / `final` Checkpoints** | `vk` = validation-selected checkpoint (`best_val.safetensors`); `final` = final-epoch checkpoint. Both are audited in Stage 3. |
| **Zero-Manual-Lookup** | Dataset schemas, split protocols, active modality encoders, and SHA-256 provenance chains resolve automatically from Hydra configs and upstream `teacher_audit.json` (`modality_provenance`). |

### Mode & Protocol Comparison

| Mode / Run Type | Supported Datasets | Gating Protocols (Default) | Default CLI Exit Gate | Output Directory |
| :--- | :--- | :--- | :--- | :--- |
| **Real (`--modes all`)** | `deap` (`eeg_only`, `multimodal`, `full_multimodal`); `dens` (`eeg_only`, `multimodal`) | `lso` (`loso` & `bi_disjoint` audited + flagged `[ckpt-confound]`) | 4-gate integrity (`--fail-on-gate` enforces `identity_probe_overall_passed`) | `data/eval/identity_probe/<dataset>/` |
| **Synthetic (`--synthetic`)** | `deap` & `dens` (isolated from real artifacts) | Same (`lso`) | Same 4-gate integrity; skips DVC & MLflow | `data/synthetic/eval/identity_probe/<dataset>/` |
| **Single Mode (`--modes multimodal \| eeg_only \| full_multimodal`)** | `full_multimodal` fails fast on `0`-EDA `dens` | Same (`lso`; `eeg_only` only if requested alone) | Same | Same |

---

## How to Use

### Parameters That Cannot Be Set Automatically (Configure First)

| Setting | Why It Cannot Be Auto-Set | Where to Set / Run |
| :--- | :--- | :--- |
| **Upstream verified Teacher artifacts** | P1-S16 is a read-only audit consumer of `manifest.parquet`, `splits/{loso,lso,bi_disjoint}.parquet`, `embeddings/`, `normalized/`, and `teacher/<mode>/teacher_latents.parquet`. | Generate synthetic prerequisites locally (Workflow 1 below) or pull real outputs produced by P1-S08–P1-S15 (see [Doc-P1-S15.md](Doc-P1-S15.md)). |
| **AWS credentials / SSO session** *(optional, real MLflow logging only)* | User-specific IAM identity; only needed when logging non-synthetic runs to remote MLflow. | Authenticate via `aws sso login` (or IAM env vars) before omitting `--skip-cloud`. Use `--skip-cloud` or `SAMAV_SKIP_CLOUD=1` for offline runs. |
| **Offline policy** (`SAMAV_SKIP_CLOUD`) | Operator preference to disable remote MLflow calls globally without passing `--skip-cloud` per command. | Export `SAMAV_SKIP_CLOUD=1` in your shell, or pass `--skip-cloud`. |

### OS & Shell Prerequisites

- **Python:** `>= 3.12, < 3.13` managed by `uv >= 0.11.25`.
- **Single-command locked sync** (combine all needed `--group` flags in **one** command so exact `uv sync --frozen` never uninstalls previously synced groups):

  ```powershell
  # PowerShell 5.1 (Windows) — core CPU probe, tests, UI, and MLOps (add --group biosignal if generating real/synthetic ECG baselines)
  uv sync --frozen --group dev --group ui --group mlops
  ```

  ```bash
  # bash (Linux / macOS / WSL2)
  uv sync --frozen --group dev --group ui --group mlops
  ```

- **Do not share `.venv/` or `.terraform/` across Windows and WSL2/Linux** — keep separate environments per OS.
- **PowerShell 5.1 note:** Do not use `&&` or `||`. In interactive shells, run commands one per line as shown below (do **not** append `exit $LASTEXITCODE`, which closes your terminal tab on error). Only add `if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }` inside standalone `.ps1` scripts.
- **Windows symlink note:** Real OS symlink creation tests (`test_identity_probe_symlink_rejection` and the symlink sub-check in `test_ui_identity_probe.py`) call `pytest.skip(...)` cleanly on unprivileged Windows hosts; all path/directory/file symlink checks remain active at runtime.

### Workflow 1: Pre-Flight Dry-Run, Live Audit & 4-Gate Verification (DEAP & DENS)

Always lead with `--dry-run` (validates upstream provenance, encoder parity, and eligible trial counts without creating any files).

```powershell
# PowerShell 5.1 (interactive: one command per line)
# DEAP (3 modes: multimodal, eeg_only, full_multimodal)
uv run samav eval identity-probe deap --modes all --dry-run
uv run samav eval identity-probe deap --modes all
uv run samav eval verify-identity-probe deap --modes all --format text

# DENS (0-EDA: --modes all auto-resolves to multimodal, eeg_only; skips <2-trial subjects cleanly)
uv run samav eval identity-probe dens --modes all --dry-run
uv run samav eval identity-probe dens --modes all
uv run samav eval verify-identity-probe dens --modes all --format text
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav eval identity-probe deap --modes all --dry-run && \
uv run samav eval identity-probe deap --modes all && \
uv run samav eval verify-identity-probe deap --modes all --format text && \
uv run samav eval identity-probe dens --modes all --dry-run && \
uv run samav eval identity-probe dens --modes all && \
uv run samav eval verify-identity-probe dens --modes all --format text
```

### Workflow 2: Offline Synthetic Smoke (Zero GPU / AWS / MLflow)

Assumes synthetic DEAP (`eeg_only`, `multimodal`) and DENS Teacher stacks exist under `data/synthetic/` (see [Doc-P1-S15.md](Doc-P1-S15.md#workflow-1-synthetic-offline-end-to-end-smoke-track-a--track-b-zero-cost)). Because Doc-P1-S15 Workflow 1 runs DEAP `teacher train --mode all` without `--eda-encoder`, run the three synthetic DEAP EDA / `full_multimodal` steps below first before passing `--modes all` (otherwise pass `--modes multimodal` or `--modes eeg_only`):

```powershell
# PowerShell 5.1
# Synthetic DEAP EDA / full_multimodal prerequisite (needed for DEAP --modes all)
uv run samav embed eda deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc
uv run samav norm run deap --modality eda --eda-encoder mock --synthetic --skip-cloud --skip-dvc
uv run samav teacher train deap --mode full_multimodal --trainer mock --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --backend local --skip-cloud --skip-dvc

uv run samav eval identity-probe deap --modes all --synthetic --dry-run --skip-cloud --skip-dvc
uv run samav eval identity-probe deap --modes all --synthetic --skip-cloud --skip-dvc
uv run samav eval verify-identity-probe deap --modes all --synthetic --skip-dvc --format json

uv run samav eval identity-probe dens --modes all --synthetic --dry-run --skip-cloud --skip-dvc
uv run samav eval identity-probe dens --modes all --synthetic --skip-cloud --skip-dvc
uv run samav eval verify-identity-probe dens --modes all --synthetic --skip-dvc --format json
```

```bash
# bash (Linux / macOS / WSL2)
# Synthetic DEAP EDA / full_multimodal prerequisite (needed for DEAP --modes all)
uv run samav embed eda deap --encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav norm run deap --modality eda --eda-encoder mock --synthetic --skip-cloud --skip-dvc && \
uv run samav teacher train deap --mode full_multimodal --trainer mock --eeg-encoder mock --ppg-encoder mock --eda-encoder mock --synthetic --backend local --skip-cloud --skip-dvc && \
uv run samav eval identity-probe deap --modes all --synthetic --dry-run --skip-cloud --skip-dvc && \
uv run samav eval identity-probe deap --modes all --synthetic --skip-cloud --skip-dvc && \
uv run samav eval verify-identity-probe deap --modes all --synthetic --skip-dvc --format json && \
uv run samav eval identity-probe dens --modes all --synthetic --dry-run --skip-cloud --skip-dvc && \
uv run samav eval identity-probe dens --modes all --synthetic --skip-cloud --skip-dvc && \
uv run samav eval verify-identity-probe dens --modes all --synthetic --skip-dvc --format json
```

### Workflow 3: Strict Gate Enforcement & Alpha Sensitivity Sweep

Use Hydra `-o` overrides to sweep `probe_ridge_alpha` or enforce the diagnostic `0.35` cap without editing YAML files:

```powershell
# PowerShell 5.1
# Strict exit 1 when identity_probe_overall_passed is False (useful for P1-S17 / CI gates)
uv run samav eval identity-probe deap --modes all --fail-on-gate --skip-cloud --skip-dvc

# Alpha sensitivity sweep with strict cap enabled
uv run samav eval identity-probe deap --modes all --force --fail-on-gate --skip-cloud --skip-dvc -o eval.probe_ridge_alpha=100.0 -o eval.probe_require_below_cap=true
```

```bash
# bash (Linux / macOS / WSL2)
uv run samav eval identity-probe deap --modes all --fail-on-gate --skip-cloud --skip-dvc
uv run samav eval identity-probe deap --modes all --force --fail-on-gate --skip-cloud --skip-dvc -o eval.probe_ridge_alpha=100.0 -o eval.probe_require_below_cap=true
```

### SAMAV Workbench UI — Page 14 (`14_identity_probe.py`)

- **Launch command** (runs as a blocking foreground server — stop with `Ctrl+C`):

  ```bash
  uv run samav ui
  # Optional: uv run samav ui --host 127.0.0.1 --port 8501
  ```

  Open **14 Identity Probe Audit** in the sidebar.
- **Mode / OS limits:** In-process runner executes 100% locally on CPU (no GPU/AWS required). Symlink rejection applies on all OSes; unprivileged Windows hosts simply skip real symlink creation tests.
- **Sidebar controls & session-state defaults (`idp_*`):**
  - `Dataset` (`idp_dataset`, default `"deap"`, options `["deap", "dens"]`)
  - `Synthetic mode` (`idp_synthetic`, default `True`)
  - `Teacher modes` (`idp_modes`, default `"all"`; hides `"full_multimodal"` automatically when `dataset == "dens"` and resets `idp_modes` to `"all"` if switching from DEAP `full_multimodal`)
  - `Protocol view` (`idp_protocol`, default `"lso"`, options `["lso", "loso", "bi_disjoint"]`)
  - `Stage 3 checkpoint` (`idp_checkpoint`, default `"final"`, options `["final", "vk"]`)
  - `Ridge alpha` (`idp_ridge_alpha`, default `10.0`, bounds `[1e-6, 1_000_000.0]`)
  - `Force recompute` (`idp_force`, default `False`)
  - `Skip MLflow cloud logging` (`idp_skip_cloud`, default `True`; locked on & disabled when `synthetic` or `SAMAV_SKIP_CLOUD` is truthy)
  - `Run Identity Probe Audit` button (`idp_run_btn`, runs `run_identity_probe_pipeline()` in-process with spinner `"Running trial-disjoint identity probe..."`)
- **Post-switch session-state behavior:** Changing `(dataset, synthetic, modes, ridge_alpha)` clears `idp_last_error`, `idp_last_warning`, and `idp_last_banner`; `idp_protocol` and `idp_checkpoint` are preserved across all context changes, and `idp_ridge_alpha` is preserved when switching `(dataset, synthetic, modes)`. When cached artifacts on disk were generated with different `modes` or `probe_ridge_alpha`, an `st.info` stale-selection banner prompts you to re-run. If the previously selected `idp_recall_slice` is absent under the new protocol/mode, it resets to the last available slice.
- **Missing vs. error state:** Missing `identity_probe_audit.json` renders `st.info` with a copyable CLI command (`-o eval.probe_ridge_alpha=<val>`); corrupt, tampered, `passed=False`, dataset/`is_synthetic`-mismatched, row-count-mismatched, or symlinked artifacts render `st.error`.
- **KPIs, warnings & charts:**
  - 4 KPI cards: `4-Gate Integrity` (`PASS`/`FAIL`), `Option 1A Suppression Gate` (`PASS`/`FAIL`, `supp` & `cap` counts), `Best L_T Bal Acc (<rep>, <proto>/<ckpt>)` vs. chance & `chance_ratio`, and `Suppression vs Raw EEG (<rep>)`.
  - Explicit `st.warning` banners when viewing a protocol with `has_cross_fold_ckpt_confound == True` (`loso`/`bi_disjoint` or partial confound) or skipped `< 2`-trial subjects (DENS).
  - **Suppression Trajectory Plotly chart:** Stage 1 (`raw_*`, red) → Stage 2 (`norm_*`, orange) → Stage 3 (`teacher_latent`, blue) with dashed `Chance (1/N)` and dotted `Diagnostic cap` reference lines.
  - **Per-subject identifiability section:** `Representation slice` selector (`idp_recall_slice`), per-subject recall Plotly bar chart (hover shows `n_trials`, `n_windows`, `n_correct`, `top_confused_subject_id`, `top_confused_count`), and sortable dataframe capped at `_MAX_TABLE_ROWS = 200` rows (truncation caption shown if exceeded).
  - Expanders: `Protocol summary & diagnostics` (JSON) and `Reproducible CLI command` (copyable bash command with bit-identical `probe_config_hash` parity to the UI; note `format_identity_probe_cli_command()` omits `--skip-dvc` even when `synthetic=True`, whereas Page 14's runner passes `skip_dvc=synthetic`).
- **CLI-only flags (not exposed in Page 14):** `--dry-run`, `--fail-on-gate`, `--expected-trainer`, `--eeg-encoder`, `--ppg-encoder`, `--eda-encoder`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--probe-dir`, `--config-dir`, `-o/--override` (other than `eval.probe_ridge_alpha`), and `--format json`.

---

## Common Operations & Troubleshooting

### Day-2 Commands

```powershell
# PowerShell 5.1 — cache hit check (returns cache_hit=True immediately if upstream & config unchanged)
uv run samav eval identity-probe deap --modes all --skip-cloud --skip-dvc --format json

# Assert specific encoders or trainer provenance
uv run samav eval identity-probe deap --modes all --expected-trainer torch --eeg-encoder reve --ppg-encoder normwear2 --eda-encoder edamame --skip-cloud --skip-dvc

# Verify DVC DAG and stage list
uv run dvc dag
uv run dvc stage list
```

### Troubleshooting Table

| Symptom / Exact Error or Warning | Cause | Fix |
| :--- | :--- | :--- |
| `Dataset 'dens' has no EDA channels; mode 'full_multimodal' is unsupported` | Explicit `--modes full_multimodal` requested on a `0`-EDA dataset. | Pass `--modes all` (auto-resolves to `multimodal`, `eeg_only`), `--modes multimodal`, or `--modes eeg_only`. |
| `Encoder assertion failed for modality '<mod>': teacher_audit uses '<actual>', expected '<expected>'` | `--eeg-encoder` / `--ppg-encoder` / `--eda-encoder` disagrees with `teacher_audit.json` (`modality_provenance`). | Remove the assertion flag to auto-resolve, or point to Teacher artifacts trained with the expected encoder. |
| `Controlled ablation mismatch on modality '<mod>' field '<field>' in teacher(<mode>)` | Evaluated Teacher modes (`eeg_only`, `multimodal`, `full_multimodal`) were trained on different encoders or normalized Parquet digests. | Retrain the mismatched mode so all shared modalities share identical encoder/normalization provenance. |
| `Protocol <proto>: skipped <N> subject(s) with < 2 test trials: ...` *(warning)* | Some test subjects (e.g., DENS) have only `1` distinct test trial in that protocol and cannot enter trial-disjoint CV. | Expected on DENS; skipped subjects are recorded in `skipped_low_trial_subjects_by_protocol`. |
| `Protocol '<proto>' has only <N> eligible subjects with >= 2 test trials (need >= 2; skipped=[...])` | Too few multi-trial test subjects to fit a subject-ID probe. | Check split generation (`--k-folds`) or dataset coverage (`--subjects` on synthetic runs). |
| `Gating protocol '<proto>' has cross-fold checkpoint confound (min_distinct_teacher_folds=<k> < 2)` *(warning)* | Either (1) an override set `probe_gating_protocols` to a single-fold protocol (`loso`, `bi_disjoint`), or (2) under default `lso`, at least one eligible subject's test trials all fall in a single fold MLP (as on live DENS `lso`: `min=1`, median `4.0`; live DEAP `lso` has `min=4`). | Use default `-o eval.probe_gating_protocols=[lso]` to avoid full protocol-wide confounding; treat live DENS `lso` as partially confounded and inspect `min`/`median_distinct_teacher_folds_by_protocol` in `identity_probe_audit.json`. |
| `No Stage 3 identity probe rows matched gating criteria (modes=..., protocols=..., checkpoints=...)` | Config override excluded all evaluated `(mode, protocol, checkpoint)` slices from gating. | Align `eval.probe_gating_protocols`, `eval.gating_checkpoints`, and `--modes`. |
| `probe_metrics.parquet SHA-256 mismatch against audit report` / `per_subject_recall.parquet SHA-256 mismatch against audit report` / `Unexpected orphan file(s) in probe_dir: [...]` | Tampered Parquet file or stray file placed inside `data/[synthetic/]eval/identity_probe/<dataset>/`. | Delete stray files or re-run `samav eval identity-probe <dataset> --force`. |
| `probe_config_hash mismatch against current config/seed/modes/trainer` | Persisted audit was generated with a different `probe_*` setting, `seed`, `modes`, or `trainer`. | Pass matching `-o eval.probe_*=...` overrides, or re-run with `--force`. |
| `Recomputed <field> mismatch at <proto>/<rep>/<ckpt>` | Gate 4 detected silent numeric drift between persisted Parquet and exact seeded Ridge recomputation (`atol = 1e-9`). | Re-run with `--force` and check for disk/artifact corruption. |
| `Raw window_embeddings SHA-256 mismatch vs normalization_audit` / `Centered window_embeddings SHA-256 drift vs teacher_audit` | Upstream embedding or normalization Parquet changed after Teacher training. | Re-run downstream `norm` / `teacher` stages before re-running the identity probe. |
| `Pipeline is locked by another process (<lock_path>).` *(CLI error / Page 14 warning)* | Another run holds `.<dataset>.idprobe.lock` in the parent directory. | Wait for the active run to finish (quiet blocking step up to `splits.lock_timeout_seconds`); stale locks expire after `splits.stale_lock_ttl_seconds`. |
| `UI dependencies not installed. Run: uv sync --group ui` | `streamlit` is missing from `.venv/`. | Run `uv sync --frozen --group dev --group ui --group mlops`. |

---

## Appendix: Architecture & Reference

### Configuration Profiles & Paths

- **New Hydra profile:** `configs/eval/identity_probe.yaml` (inherits `/eval/default@_here_`).
- **New `EvalConfig` `probe_*` fields (`src/samav/config/schema.py`, flattened `SamavConfig` = `321 / 384` `MAX_RUN_PARAMS`, `63` slots headroom):**
  - `probe_subdir`: `"eval/identity_probe"` (must differ from `synthetic_probe_subdir`)
  - `synthetic_probe_subdir`: `"synthetic/eval/identity_probe"`
  - `probe_n_folds`: `5` (`[2, 32]`)
  - `probe_ridge_alpha`: `10.0` (`(0.0, 1_000_000.0]`)
  - `probe_zscore_eps`: `1.0e-6` (`(0.0, 1.0]`)
  - `probe_min_suppression_delta`: `0.0` (`[-1.0, 1.0)`)
  - `probe_max_latent_balanced_acc`: `0.35` (`(0.0, 1.0]`)
  - `probe_gating_protocols`: `("lso",)` (non-empty, unique `SplitProtocol` entries)
  - `probe_require_below_cap`: `false`
- **Shared `configs/eval/default.yaml` bounds/settings used by P1-S16:** `gating_checkpoints: [vk, final]`, `mlflow_experiment_name: samav-eval`, `metric_verify_atol: 1.0e-9`, `max_parquet_bytes: 67108864` (64 MiB), `max_audit_json_bytes: 4194304` (4 MiB), `ui_cache_entries: 16`. Manifest reads are bounded by `dataset_cfg.max_manifest_bytes`.
- **Hash preservation (`src/samav/eval/verifier.py`):**
  - `compute_eval_config_hash()` excludes `("transfer_", "probe_")`, leaving all existing `data/eval/{deap,dens}/*` and `data/eval/transfer/*` caches bit-identical.
  - `compute_probe_config_hash()` hashes canonical JSON over `dataset`, `evaluated_modes`, `trainer`, `seed`, `gating_checkpoints`, `metric_verify_atol`, and all 7 policy `probe_*` fields (excluding `probe_subdir` and `synthetic_probe_subdir`).
- **Persisted artifact layout** (`data/[synthetic/]eval/identity_probe/<dataset>/`, sibling lock `.<dataset>.idprobe.lock` outside output dir):
  - `probe_metrics.parquet` (`PROBE_METRICS_ARROW_SCHEMA`, 16 non-nullable `zstd` columns, sorted by `(protocol, stage_order, representation, checkpoint_type)`)
  - `per_subject_recall.parquet` (`PER_SUBJECT_RECALL_ARROW_SCHEMA`, 11 non-nullable `zstd` columns, sorted by `(protocol, stage_order, representation, checkpoint_type, subject_id)`)
  - `identity_probe_audit.json` (`IdentityProbeAuditReport`, strict Pydantic v2 `extra="forbid"`, committed last via staging + backup/rollback)
- **MLflow tracking (non-synthetic, non-`--skip-cloud` only):** Logs run `idprobe-<dataset>` to `eval.mlflow_experiment_name` (`samav-eval`) with tags `story="P1-S16"`, `dataset`, `synthetic`, `idprobe_overall`; `<= 64`-char `SAFE_IDENTIFIER_PATTERN` metrics (`idp.overall_passed`, `idp.suppression_passed`, `idp.below_cap_passed`, `idp.<proto>.raw_eeg.bal_acc`, `idp.<proto>.norm_eeg.bal_acc`, `idp.<proto>.<mode_short>.<ckpt>.bal_acc`, `idp.<proto>.<mode_short>.<ckpt>.supp` with `<proto> ∈ {loso, lso, bi_disj}`, `<mode_short> ∈ {eeg, mm, fmm}`, `<ckpt> ∈ {vk, fin}`); and `identity_probe_audit.json` under `artifact_path="identity_probe"`. Non-fatal warning on `SamavError`.

### Environment Variables

No new environment variables are introduced by P1-S16. `.env` files are **not** auto-loaded.

| Variable | Scope (Local / CI / Container / Remote Worker) | Effect |
| :--- | :--- | :--- |
| `SAMAV_SKIP_CLOUD` | Local & CI (via `resolve_skip_cloud()` and `mlflow_run()`); container only when explicitly passed (e.g., `-e SAMAV_SKIP_CLOUD=1`); injected as `"1"` on remote workers (`aws_spot.py`, `colab.py`) | Truthy (`1`, `true`, `yes`) skips remote MLflow logging identically to `--skip-cloud`, locks Page 14's `Skip MLflow cloud logging` checkbox on, and blocks direct `mlflow_run()` calls with `TrackingError`. |
| `SAMAV_UI_HOST` | Local CLI (`samav ui --host ...`) | Set on the spawned Streamlit subprocess environment by `ui_cmd` (`src/samav/cli/main.py`). |

### CLI Flags & Exit Codes (`samav eval identity-probe` / `samav eval verify-identity-probe`)

**`samav eval identity-probe <dataset>`:** `--modes` (`all|multimodal|eeg_only|full_multimodal`, default `all`), `--expected-trainer` (`torch|mock`), `--eeg-encoder`, `--ppg-encoder`, `--eda-encoder`, `--synthetic`, `--strict-full`, `--force`, `--dry-run`, `--fail-on-gate` (default `False`), `--skip-cloud`, `--skip-dvc`, `--data-dir`, `--probe-dir`, `--config-dir`, `-o/--override` (repeatable), `--format` (`text|json`).

**`samav eval verify-identity-probe <dataset>`:** `--modes`, `--synthetic`, `--strict-full`, `--skip-dvc`, `--data-dir`, `--probe-dir`, `--config-dir`, `-o/--override` (repeatable), `--format` (`text|json`).

| Exit Code | Meaning |
| :--- | :--- |
| `0` | Success: 4-gate integrity passed (`report.passed == True` / `result.passed == True`), or `--dry-run` completed cleanly. |
| `1` | Error or gate failure: `SamavError` (missing/corrupt/unaligned artifacts, lock timeout, `0`-EDA `full_multimodal` rejection), 4-gate integrity failure, or `--fail-on-gate` with `identity_probe_overall_passed == False`. |
| `2` | CLI argument/option parse error (Typer/Click invalid flag or choice). |

### DVC Pipeline Stages Added (`dvc.yaml`, 2 Disjoint Stages)

- **`eval_identity_probe_deap`:** `uv run samav eval identity-probe deap --modes all --skip-cloud --skip-dvc` → `outs: [data/eval/identity_probe/deap]`.
- **`eval_identity_probe_dens`:** `uv run samav eval identity-probe dens --modes all --skip-cloud --skip-dvc` → `outs: [data/eval/identity_probe/dens]`.

Both outputs are `.gitignore`-covered (`data/eval/`). The DAG has `29` stages total.

### Complete Changed-Files List (`git diff --name-only fe801d0..HEAD` + this doc)

- **Config, DVC & CI:**
  - `configs/eval/identity_probe.yaml` — new Hydra preset inheriting `/eval/default@_here_`
  - `dvc.yaml` — adds `eval_identity_probe_deap` and `eval_identity_probe_dens`
  - `.github/workflows/ci.yml` — synthetic DEAP/DENS identity-probe smoke checks + `0`-EDA `full_multimodal` fail-fast check
- **Core Engine, Schemas & CLI:**
  - `src/samav/config/schema.py` — `IdentityProbeModesChoice`, `IdentityProbeStage`, 9 bounded `probe_*` fields on `EvalConfig`
  - `src/samav/eval/schemas.py` — `PROBE_METRICS_FILENAME`, `PER_SUBJECT_RECALL_FILENAME`, `IDENTITY_PROBE_AUDIT_FILENAME`, `IDENTITY_PROBE_EXPECTED_FILES`, `PROBE_STAGE_ORDER`, `identity_probe_lock_path()`, `UpstreamLatentTeacherProvenance`, `UpstreamProbeNormProvenance`, `IdentityProbe*`, `PerSubjectRecallRow`
  - `src/samav/eval/verifier.py` — excludes `("transfer_", "probe_")` from `compute_eval_config_hash()`
  - `src/samav/eval/_identity_probe_io.py` — Arrow schemas, `IdentityProbeRequest`, `TrialDisjointFoldPlan`, `compute_probe_config_hash()`, `build_trial_disjoint_folds()`, provenance loaders, Parquet writers
  - `src/samav/eval/_identity_probe_verifier.py` — `run_ridge_linear_probe()`, `compute_all_probe_rows()`, `evaluate_gating_rollup()`, 4-gate `evaluate_identity_probe_dir()`
  - `src/samav/eval/identity_probe.py` — `plan_identity_probe_dry_run()`, atomic swap/rollback, MLflow logging, `run_identity_probe_pipeline()`, `verify_identity_probe()`
  - `src/samav/cli/eval.py` — `identity-probe` and `verify-identity-probe` subcommands
- **SAMAV Workbench UI:**
  - `src/samav/ui/app.py` — registers **14 Identity Probe Audit** in landing guide
  - `src/samav/ui/identity_probe_helpers.py` — `StatToken`-cached loaders, CLI command formatter, Plotly builders
  - `src/samav/ui/pages/14_identity_probe.py` — Page 14 dashboard & in-process CPU runner
- **Tests:**
  - `tests/test_identity_probe.py` — config/hash invariance, schema parity, trial-disjoint folds & balance, confound truth table, Ridge math, end-to-end DEAP/DENS, 4-gate tamper/drift/symlink, CLI & mocked MLflow tests
  - `tests/test_ui_identity_probe.py` — helper state/hash-parity/figure tests & `AppTest` smoke/runner tests
  - `tests/test_boundaries.py` — AST/subprocess isolation across `_identity_probe_io.py`, `_identity_probe_verifier.py`, `identity_probe.py`, `identity_probe_helpers.py`, `14_identity_probe.py`
- **Docs, Specs & SDLC Records:** `docs/Doc-P1-S16.md` (this guide), `.guidelines/changes.md`, `.specs/current-feature.md`, `.specs/features/backlog/P1-S16.md`, `.specs/features/FS/FS-P1-S16.md`, `.specs/features/TS/TS-P1-S16.md`, `.sdlc/spec_review/P1-S16.md`, `.sdlc/design_review/P1-S16.md`, `.sdlc/build_review/P1-S16.md`, `.sdlc/test_results/P1-S16.md`, `.sdlc/state/P1-S16/state.json`, and `.sdlc/logs/P1-S16/*`.

### Verification Results

See the full offline test report and quality-gate log summary in [`.sdlc/test_results/P1-S16.md`](../.sdlc/test_results/P1-S16.md) (`15/15` passed; `ruff format --check .`, `ruff check .`, `mypy` on `205` source files, `dvc dag`/`dvc stage list` across `29` stages, and `pytest` `427 passed, 10 skipped, 1 warning`).

---

## Limitations & Known Issues

- **Fixed `probe_ridge_alpha` across feature dimensions:** Default `alpha = 10.0` is applied uniformly to z-scored features across 64–768-D raw/normalized embeddings and 128-D Teacher latents ($L_T$), which penalizes dimensions differently on small-`N` DENS. Inner-CV alpha selection is deferred; use `-o eval.probe_ridge_alpha=<val>` or Page 14's sidebar for sensitivity sweeps.
- **Cross-fold checkpoint confound on `loso`, diagonal `bi_disjoint`, and partially on live DENS `lso`:** Independently trained fold MLPs do not share an aligned 128-D coordinate basis, so pooled `loso`/`bi_disjoint` Stage 3 rows correlate `subject_id` with `fold_id`. Under default `lso` gating, live **DEAP** is fully deconfounded (`min=4`, `has_cross_fold_ckpt_confound=False`), whereas live **DENS** still carries a partial confound (`min=1`, median `4.0`, `has_cross_fold_ckpt_confound=True`) because at least one eligible subject's test trials all fall in a single fold MLP.
- **DEAP DVC encoder deps vs. runtime auto-resolution:** `eval_identity_probe_deap` in `dvc.yaml` declares `luna`, `normwear2`, and `edamame` to match `train_teacher_deap_*` in `dvc.yaml`; if `train_teacher_deap_*` is switched to `reve` (as in current live workspace artifacts), update the corresponding `dvc.yaml` `deps:` entries in lockstep (the CLI itself auto-resolves encoders from `teacher_audit.json`).
- **Linear probe only (no adversarial unlearning):** Nonlinear/MLP adversary probes and gradient-reversal subject-unlearning training loops are out of scope for Phase 1.
- **Deferred stories:** Automated Gate 1 pass/fail aggregation and `@champion` MLflow Model Registry promotion are deferred to **P1-S17**; Student latent ($L_S$) probing is deferred to **Phase 2**.
- **Unprivileged Windows symlinks:** Real OS symlink creation tests skip explicitly via `pytest.skip(...)` on unprivileged Windows hosts.
- **Pre-existing pytest warning:** One pre-existing SQLAlchemy `SADeprecationWarning` remains in `tests/test_mlflow_client.py`.
